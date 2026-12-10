"""Shared harness for the solver-algorithm bake-off.

Every algorithm family is scored the same way here, against the same
baselines, so results are comparable across families.

Contract for a solver:
    fn(img_srgb, setup, lines) -> paths
      img_srgb: square grey sRGB image in [0, 1] (testset.load)
      setup:    sart.solver.Setup (board tone, threads, nails, thread width, ...)
      lines:    the budget: at most this many chords in total, all threads
      paths:    list, one nail sequence per thread (bottom thread first; one
                for a single-thread set-up). Each is ONE continuous thread:
                consecutive nails are a chord. Chords must join nails at
                least setup.min_gap apart around the ring. Repeats allowed.
Physical scoring (`score`) is the truth: occlusion render at 0.1 mm, eye
model at 1, 2 and 4 m, L* RMSE (dL, lower is better) and MS-SSIM.

    from common import *                         # from experiments/bakeoff/
    rows = run_method(my_solver, 'my_method', DEV, (1000, 2000, 4000), 'classic', jobs=1)
    print(compare(rows))

Baselines (results/bakeoff/baselines.json, built by `python common.py`):
  app          the app's worker (exact port), its own settings, capped at the budget
  greedy       the current recommended solver (joint greedy, physical model, L*)
  greedy_stop  the same, stopped where the real piece (sart/occlusion.py), seen
               through the eye model on the working grid, is best
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ROOT)
from sart import baseline, geometry, layers, metrics, occlusion, perceptual, physics, solver, testset  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'bakeoff')
BUDGETS = (1000, 2000, 4000)
DEV = ['astronaut', 'cat', 'horse', 'coins']                 # for development runs
FULL = testset.NAMES + list(testset.HELD_OUT)               # 11 test images + held-out portrait
DISTANCES = (1000.0, 2000.0, 4000.0)
SETUPS = {'classic': solver.PRESETS['classic'],             # black on white, 0.2 mm, 240 nails
          'two-tone': solver.PRESETS['two-tone'],           # black + white on mid grey
          'two-tone-wk': solver.PRESETS['two-tone-wk']}     # white under black on mid grey
CHECK_EVERY = 100


# ── buildability ─────────────────────────────────────────────────────────
def validate(paths, setup, lines):
    """Raise ValueError unless paths is buildable within the budget."""
    if len(paths) != len(setup.threads):
        raise ValueError(f'need {len(setup.threads)} paths, got {len(paths)}')
    total = 0
    for p in paths:
        p = np.asarray(p, np.int64)
        if p.ndim != 1 or len(p) < 1:
            raise ValueError('each path is a 1-D nail sequence')
        if p.min() < 0 or p.max() >= setup.nails:
            raise ValueError('nail index out of range')
        if len(p) > 1:
            gaps = np.abs(p[1:] - p[:-1])
            gaps = np.minimum(gaps, setup.nails - gaps)
            if gaps.min() < setup.min_gap:
                raise ValueError(f'chord shorter than min_gap ({gaps.min()} < {setup.min_gap})')
        total += len(p) - 1
    if total > lines:
        raise ValueError(f'{total} chords > budget {lines}')
    return total


# ── scoring ──────────────────────────────────────────────────────────────
_TARGETS: dict = {}


def _target_views(name, setup):
    key = (name, setup.board, setup.diameter_mm)
    if key not in _TARGETS:
        phys = setup.physical()
        t = testset.frame(name, phys.eval_px)[..., None].copy()
        n = t.shape[0]
        c = (n - 1) / 2
        yy, xx = np.mgrid[0:n, 0:n]
        t[(xx - c) ** 2 + (yy - c) ** 2 > c * c] = physics.linear_to_srgb(np.array([setup.board]))
        lin = physics.srgb_to_linear(t)
        _TARGETS.clear()
        _TARGETS[key] = {d: layers.view(lin, phys, d, board=[setup.board])[..., 0] for d in DISTANCES}
    return _TARGETS[key]


def score(paths, setup, name):
    """Physical likeness and cost of a result."""
    phys = setup.physical()
    lin = layers.simulate(paths, setup.nails, [[t] for t in setup.threads], [setup.board], phys,
                          offset=setup.offset, angles=setup.angles())
    vts = _target_views(name, setup)
    mask = physics.board_mask(phys.eval_px)
    out = {}
    for d in DISTANCES:
        vr = layers.view(lin, phys, d, board=[setup.board])[..., 0]
        tag = f'{d / 1000:g}m'
        out[f'dL_{tag}'] = float(np.sqrt(np.mean(((vr - vts[d])[mask] * 100) ** 2)))
        if d == 2000.0:
            out['ms_ssim_2m'] = metrics.likeness(vr, vts[d], mask, phys.eval_mm)['ms_ssim']
    c = metrics.cost(list(paths), setup.nails, setup.diameter_mm, offset=setup.offset,
                     angles=setup.angles())
    out.update({k: c[k] for k in ('lines', 'thread_m', 'max_wraps')})
    return out


# ── helpers a solver may use ─────────────────────────────────────────────
def problem(img, setup):
    """The working-grid layered problem (chord cache, coverage, target)."""
    return solver._problem(img, setup)


def replay(lp, paths):
    """Transmission (K, S*S) of a result on the working grid."""
    T = lp.new_T()
    for k, p in enumerate(paths):
        for a, b in zip(p[:-1], p[1:]):
            e = geometry.edge_id(int(a), int(b), lp.nails)
            sl = slice(lp.off[e], lp.off[e + 1])
            T[k, lp.idx[sl]] *= 1.0 - lp.cov[sl]
    return T


def percept_curve(img, setup, plan, every=CHECK_EVERY):
    """Eye-blurred error estimate (sart/perceptual.py) at every `every`
    chords of a plan's solve order: (lines array, dL-estimate array)."""
    lp = problem(img, setup)
    obj = perceptual.Perceptual(lp)
    T = lp.new_T()
    ks, ds = [0], [obj.dL(layers.composite(lp, T)[:, 0])]
    at = [int(p[0]) for p in plan.paths]
    pos = [0] * len(plan.paths)
    for m, k in enumerate(plan.order, start=1):
        pos[k] += 1
        b = int(plan.paths[k][pos[k]])
        e = geometry.edge_id(at[k], b, lp.nails)
        sl = slice(lp.off[e], lp.off[e + 1])
        T[k, lp.idx[sl]] *= 1.0 - lp.cov[sl]
        at[k] = b
        if m % every == 0 or m == len(plan.order):
            ks.append(m)
            ds.append(obj.dL(layers.composite(lp, T)[:, 0]))
    return np.array(ks), np.array(ds)


# ── baselines ────────────────────────────────────────────────────────────
def app_solver(img, setup, lines, name=None):
    """The app's worker at its own settings (500 px, alpha 0.10, 240 nails,
    min gap 8), single black thread on white only. Baseline only: unlike the
    contract it needs the image `name` (to build the app's 8-bit target),
    which `_run_one` passes."""
    if name is None:
        raise ValueError('app_solver needs the image name')
    t500 = (np.round(testset.frame(name, 500) * 255) / 255).astype(np.float32)
    return [baseline.solve(t500, baseline.BaselineConfig(lines=lines)).path]


def greedy_solver(img, setup, lines):
    return solver.solve(img, setup, lines, engine='model', stop=False).paths


def real_curve(img, setup, plan, every=CHECK_EVERY):
    """Like percept_curve, but for the *real* piece (sart/occlusion.py: opaque
    thread rendered at 0.1 mm, read back on the working grid) seen through
    the eye model. Its minimum is the physically best stop (E11)."""
    lp = problem(img, setup)
    obj = perceptual.Perceptual(lp)
    rp = occlusion.RealPiece(lp)
    ks, ds = [0], [obj.dL(rp.reflectance())]
    at = [int(p[0]) for p in plan.paths]
    pos = [0] * len(plan.paths)
    for m, k in enumerate(plan.order, start=1):
        pos[k] += 1
        b = int(plan.paths[k][pos[k]])
        rp.add(k, at[k], b)
        at[k] = b
        if m % every == 0 or m == len(plan.order):
            ks.append(m)
            ds.append(obj.dL(rp.reflectance()))
    return np.array(ks), np.array(ds)


def real_curve_paths(img, setup, paths, every=CHECK_EVERY):
    """real_curve for bare paths (any solver's output): prefixes grow all
    threads in proportion to their length (exact for one thread). Returns
    (total lines, dL estimate, per-thread counts) arrays."""
    lp = problem(img, setup)
    obj = perceptual.Perceptual(lp)
    rp = occlusion.RealPiece(lp)
    lens = np.array([len(p) - 1 for p in paths])
    total = int(lens.sum())
    ks, ds, cs = [0], [obj.dL(rp.reflectance())], [np.zeros(len(paths), np.int64)]
    done = np.zeros(len(paths), np.int64)
    for m in list(range(every, total, every)) + [total]:
        want = np.minimum(np.round(lens * m / max(total, 1)).astype(np.int64), lens)
        for k, p in enumerate(paths):
            if want[k] > done[k]:
                rp.add_path(k, p[done[k]:want[k] + 1])
                done[k] = want[k]
        ks.append(int(done.sum()))
        ds.append(obj.dL(rp.reflectance()))
        cs.append(done.copy())
    return np.array(ks), np.array(ds), np.array(cs)


def stop_paths(img, setup, paths, every=CHECK_EVERY):
    """The shared stopping rule for any solver: the prefix of `paths` where
    the real piece, seen by the eye model, is best."""
    ks, ds, cs = real_curve_paths(img, setup, paths, every)
    c = cs[int(np.argmin(ds))]
    return [np.asarray(p)[:c[k] + 1] for k, p in enumerate(paths)]


def greedy_stop_solver(img, setup, lines):
    """Greedy, then the prefix where the real piece, seen by the eye model,
    is best (checked every CHECK_EVERY chords)."""
    plan = solver.solve(img, setup, lines, engine='model', stop=False)
    ks, ds = real_curve(img, setup, plan)
    return plan.at(int(ks[int(np.argmin(ds))]))


# ── running a method ─────────────────────────────────────────────────────
def _run_one(args):
    fn, tag, name, budget, setup_key = args
    setup = SETUPS[setup_key]
    img = testset.load(name)
    t0 = time.perf_counter()
    paths = fn(img, setup, budget, name=name) if fn is app_solver else fn(img, setup, budget)
    solve_s = time.perf_counter() - t0
    paths = [np.asarray(p, np.int64) for p in paths]
    used = validate(paths, setup, budget)
    row = {'method': tag, 'image': name, 'held_out': name in testset.HELD_OUT,
           'setup': setup_key, 'budget': budget, 'chords': used, 'solve_s': solve_s,
           'lines_per_layer': [len(p) - 1 for p in paths], **score(paths, setup, name)}
    os.makedirs(os.path.join(OUT, tag), exist_ok=True)
    np.savez_compressed(os.path.join(OUT, tag, f'{setup_key}_{budget}_{name}.npz'),
                        *[np.asarray(p, np.int16) for p in paths])
    print(f"{tag:14s} {setup_key:11s} {budget:5d} {name:10s} dL2m {row['dL_2m']:6.2f} "
          f"ms {row['ms_ssim_2m']:.3f} chords {used:5d} {solve_s:6.1f}s", flush=True)
    return row


def run_method(fn, tag, images=DEV, budgets=BUDGETS, setup_key='classic', jobs=1):
    """Solve and score fn on images x budgets; saves paths and rows under
    results/bakeoff/<tag>/ and returns the rows."""
    work = [(fn, tag, n, b, setup_key) for b in budgets for n in images]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            rows = list(ex.map(_run_one, work))
    else:
        rows = [_run_one(w) for w in work]
    os.makedirs(os.path.join(OUT, tag), exist_ok=True)
    path = os.path.join(OUT, tag, f'rows_{setup_key}.json')
    old = json.load(open(path)) if os.path.exists(path) else []
    keep = {(r['image'], r['budget']) for r in rows}
    old = [r for r in old if (r['image'], r['budget']) not in keep]
    json.dump(old + rows, open(path, 'w'), indent=1)
    return rows


def baselines(setup_key='classic'):
    path = os.path.join(OUT, 'baselines.json')
    rows = json.load(open(path)) if os.path.exists(path) else []
    return [r for r in rows if r['setup'] == setup_key]


def compare(rows, ref=('app', 'greedy', 'greedy_stop')):
    """Markdown: mean dL / MS-SSIM / time per budget, for `rows` against
    the baselines on the same images, setup and budgets."""
    if not rows:
        return ''
    setup_key = rows[0]['setup']
    base = baselines(setup_key)
    imgs = sorted({r['image'] for r in rows if not r['held_out']})
    out = [f"setup {setup_key}, {len(imgs)} images (held-out excluded from means)", '',
           '| method | budget | dL 2 m | dL 1 m | MS-SSIM | chords | solve s | better than greedy (dL) |',
           '|---|---|---|---|---|---|---|---|']
    methods = list(dict.fromkeys([r['method'] for r in rows]))
    held = sorted({r['image'] for r in rows if r['held_out']})
    for b in sorted({r['budget'] for r in rows}):
        G = {r['image']: r for r in base if r['method'] == 'greedy' and r['budget'] == b}
        if not G:
            out.append(f'| (no greedy baseline yet for budget {b}: wins not counted) |||||||')
        for m in [x for x in ref if any(r['method'] == x and r['budget'] == b for r in base)] + methods:
            src = base if m in ref else rows
            R = {r['image']: r for r in src if r['method'] == m and r['budget'] == b}
            ii = [i for i in imgs if i in R]
            if not ii:
                continue
            wins = sum(R[i]['dL_2m'] < G[i]['dL_2m'] for i in ii if i in G)
            ho = ', '.join(f"{h} {R[h]['dL_2m']:.2f}" for h in held if h in R)
            out.append(f"| {m}{' (held out: ' + ho + ')' if ho else ''} | {b} | {np.mean([R[i]['dL_2m'] for i in ii]):.2f} | "
                       f"{np.mean([R[i]['dL_1m'] for i in ii]):.2f} | "
                       f"{np.mean([R[i]['ms_ssim_2m'] for i in ii]):.3f} | "
                       f"{np.mean([R[i]['chords'] for i in ii]):.0f} | "
                       f"{np.mean([R[i]['solve_s'] for i in ii]):.1f} | {wins}/{len(ii)} |")
    return '\n'.join(out)


def build_baselines(jobs=2, setups=('classic', 'two-tone')):
    """(Re)build baselines for `setups`, keeping other setups' rows."""
    path = os.path.join(OUT, 'baselines.json')
    rows = [r for r in (json.load(open(path)) if os.path.exists(path) else [])
            if r['setup'] not in setups]
    for setup_key in setups:
        meths = [(greedy_solver, 'greedy'), (greedy_stop_solver, 'greedy_stop')]
        if setup_key == 'classic':
            meths.insert(0, (app_solver, 'app'))
        for fn, tag in meths:
            rows += run_method(fn, tag, FULL, BUDGETS, setup_key, jobs)
    json.dump(rows, open(os.path.join(OUT, 'baselines.json'), 'w'), indent=1)


if __name__ == '__main__':
    build_baselines(jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 2)
