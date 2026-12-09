"""Shared helpers for the eA_* experiments (physical trade-offs: thread width,
line count, nail count, board size, nail layout).

* `solve`       -- the physically calibrated path greedy (core.greedy_path) at
                   250 px working resolution, with a large budget: the prefix
                   of k lines of the returned path is the k-line greedy result.
* `eval_curve`  -- scores every prefix in `checkpoints` in ONE incremental
                   occlusion render (identical numbers to metrics.evaluate on
                   each prefix, checked by `selfcheck`), at several viewing
                   distances, and keeps small perceived views for grids.
* `run_jobs`    -- at most 2 worker processes, NUMBA_NUM_THREADS=1.
* tiles/grids and lines-to-reach interpolation for the reports.
"""
from __future__ import annotations

import os

os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from sart import baseline, core, metrics, physics, testset  # noqa: E402
from sart.geometry import DEFAULT_OFFSET  # noqa: E402

RESULTS = os.path.join(ROOT, 'results')
EXPLORE = ['astronaut', 'cat', 'horse', 'flat']          # the E02 subset
CHECKPOINTS = (250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 3500, 4000, 4500,
               5000, 6000, 7000, 8000, 9000, 10000, 12000, 14000, 16000, 20000, 24000)
DISTANCES = (1000.0, 2000.0, 4000.0)
SIZE = 250                     # working resolution (E03: same likeness as 500 px)
LIKE_KEYS = ('dL_rmse', 'ms_ssim', 'tone_rmse')


def outdir(name):
    d = os.path.join(RESULTS, name)
    os.makedirs(d, exist_ok=True)
    return d


# ── solving ──────────────────────────────────────────────────────────────
def solve(image, phys, nails=240, lines=30000, size=SIZE, min_gap=8, angles=None,
          max_repeat=1, target=None):
    """Physical path greedy with a large budget (stops when no chord helps)."""
    t0 = time.perf_counter()
    tgt = testset.frame(image, size) if target is None else target
    pb = core.Problem(tgt, nails=nails, size=size, phys=phys, min_gap=min_gap, angles=angles)
    path, st = core.greedy_path(pb, lines, max_repeat=max_repeat)
    return np.asarray(path), {'solve_s': time.perf_counter() - t0, 'model_err': st.error(),
                              'stopped_at': len(path) - 1}


def model_error_curve(image, phys, path, nails=240, size=SIZE, min_gap=8, angles=None,
                      checkpoints=CHECKPOINTS):
    """The solver's own objective (L* SSE at working res) along the path."""
    pb = core.Problem(testset.frame(image, size), nails=nails, size=size, phys=phys,
                      min_gap=min_gap, angles=angles)
    st = pb.state()
    out = [(0, st.error())]
    cps = set(k for k in checkpoints if k < len(path) - 1) | {len(path) - 1}
    for k in range(1, len(path)):
        st.add(pb.edge(int(path[k - 1]), int(path[k])))
        if k in cps:
            out.append((k, st.error()))
    return out


def baseline_path(image, lines=4000, alpha=0.10, nails=240):
    """The app's solver at app defaults (as sart.methods 'baseline')."""
    t = np.round(testset.frame(image, 500) * 255) / 255
    r = baseline.solve(t, baseline.BaselineConfig(alpha=alpha, lines=lines, nails=nails))
    return np.asarray(r.path)


# ── evaluation ───────────────────────────────────────────────────────────
def _u8(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def _small(v, px):
    return np.asarray(Image.fromarray(_u8(v)).resize((px, px), Image.LANCZOS))


def eval_curve(path, nails, phys, image, checkpoints=CHECKPOINTS, distances=DISTANCES,
               angles=None, offset=DEFAULT_OFFSET, snap_lines=(), keep_best=True,
               view_px=400, crop=(350, 650), target_eval=None):
    """Metrics for every prefix path[:k+1], k in checkpoints (plus the full
    path), from one incremental render.

    Returns (rows, snaps). rows: one dict per k with likeness metrics at each
    distance (suffix '@1m' etc. for non-default distances, as metrics.evaluate)
    and build costs. snaps: {label: {'full': uint8 view at phys.distance_mm,
    'crop1m': uint8 centre crop of the 1 m view at eval resolution}} for k in
    snap_lines (nearest checkpoint at or below) and for the best dL (key 'best')."""
    path = np.asarray(path)
    L = len(path) - 1
    ks = sorted(set(k for k in checkpoints if 0 < k < L) | {L})
    snap_ks = {}
    for s in snap_lines:
        cand = [k for k in ks if k <= s]
        if cand:
            snap_ks.setdefault(cand[-1], []).append(s)
    tev = testset.frame(image, phys.eval_px) if target_eval is None else target_eval
    vts = {d: physics.target_view(tev, phys, d) for d in distances}
    f = phys.hires_factor()
    n_hi = phys.eval_px * f
    hmm = phys.diameter_mm / n_hi
    T = np.ones((n_hi, n_hi), np.float32)
    a, b = physics.chord_endpoints_mm(path, nails, phys.diameter_mm, offset, angles)
    ax, ay, bx, by = a[:, 0] / hmm - 0.5, a[:, 1] / hmm - 0.5, b[:, 0] / hmm - 0.5, b[:, 1] / hmm - 0.5
    half = 0.5 * phys.thread_mm / hmm
    rows, snaps = [], {}
    best = np.inf
    prev = 0
    for k in ks:
        physics._render_hires(T, ax[prev:k], ay[prev:k], bx[prev:k], by[prev:k], half, phys.opacity)
        prev = k
        lin = physics.reflectance(physics._box_down(T, f), phys)
        row = {'k': k}
        views = {}
        for d in distances:
            vr = physics.view(lin, phys, d)
            views[d] = vr
            m = metrics.likeness(vr, vts[d], eval_mm=phys.eval_mm)
            suffix = '' if d == phys.distance_mm else f'@{d / 1000:g}m'
            row.update({kk + suffix: m[kk] for kk in LIKE_KEYS})
        row.update(metrics.cost(path[:k + 1], nails, phys.diameter_mm, offset, angles))
        rows.append(row)

        def snap():
            s = {'k': k, 'dL': row['dL_rmse'],
                 'full': _small(views[phys.distance_mm], view_px),
                 'crop2m': _u8(views[phys.distance_mm][crop[0]:crop[1], crop[0]:crop[1]])}
            if 1000.0 in views:
                s['crop1m'] = _u8(views[1000.0][crop[0]:crop[1], crop[0]:crop[1]])
                s['dL1m'] = row.get('dL_rmse' if phys.distance_mm == 1000.0 else 'dL_rmse@1m')
            return s
        if k in snap_ks:
            for s in snap_ks[k]:
                snaps[s] = snap()
        if keep_best and row['dL_rmse'] < best:
            best = row['dL_rmse']
            snaps['best'] = snap()
    return rows, snaps


def target_snap(image, phys, view_px=400, crop=(350, 650)):
    tev = testset.frame(image, phys.eval_px)
    v2 = physics.target_view(tev, phys, phys.distance_mm)
    v1 = physics.target_view(tev, phys, 1000.0)
    return {'full': _small(v2, view_px), 'crop1m': _u8(v1[crop[0]:crop[1], crop[0]:crop[1]])}


def selfcheck(image='cat', k=1500):
    """eval_curve must reproduce metrics.evaluate on a prefix exactly."""
    phys = physics.Physical()
    path, _ = solve(image, phys, lines=k + 500)
    rows, _ = eval_curve(path, 240, phys, image, checkpoints=(k,), distances=(1000.0, 2000.0))
    m = metrics.evaluate(path[:k + 1], 240, phys, testset.frame(image, phys.eval_px),
                         distances=[1000.0, 2000.0])
    r = rows[0]
    return {kk: (r[kk], m[kk]) for kk in ('dL_rmse', 'ms_ssim', 'dL_rmse@1m', 'thread_m')}


# ── curve utilities ──────────────────────────────────────────────────────
def lines_to_reach(rows, level, key='dL_rmse'):
    """Smallest line count (linear interpolation between checkpoints) at which
    key <= level, or None if never reached."""
    prev = None
    for r in rows:
        if r[key] <= level:
            if prev is None:
                return float(r['k'])
            k0, v0 = prev
            return float(k0 + (r['k'] - k0) * (v0 - level) / max(v0 - r[key], 1e-12))
        prev = (r['k'], r[key])
    return None


def at_lines(rows, k, key='dL_rmse'):
    """Value at k lines (the greedy stopped earlier -> its final value)."""
    for r in rows:
        if r['k'] == k:
            return r[key]
    below = [r for r in rows if r['k'] <= k]
    if below and below[-1]['k'] == rows[-1]['k']:
        return rows[-1][key]
    return None


def best_row(rows, key='dL_rmse'):
    return min(rows, key=lambda r: r[key])


# ── parallel jobs ────────────────────────────────────────────────────────
def run_jobs(fn, jobs, workers=2):
    """fn(*args) for each args tuple in jobs, at most `workers` processes."""
    if workers <= 1:
        return [fn(*j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(fn, *j) for j in jobs]
        return [fu.result() for fu in futs]


# ── pictures ─────────────────────────────────────────────────────────────
def tile(u8, px, label, sub=None):
    im = Image.fromarray(u8).resize((px, px), Image.LANCZOS) if u8.shape[0] != px else Image.fromarray(u8)
    d = ImageDraw.Draw(im)
    h = 13 if sub is None else 25
    d.rectangle([0, 0, px, h], fill=255)
    d.text((3, 1), label, fill=0)
    if sub:
        d.text((3, 13), sub, fill=0)
    return im


def grid(rows_of_tiles, px, out_png):
    """rows_of_tiles: list of rows, each a list of PIL tiles of size px.
    Saved as JPEG (quality 90) next to the given name, to keep the
    repository small."""
    nr = len(rows_of_tiles)
    nc = max(len(r) for r in rows_of_tiles)
    g = Image.new('L', (px * nc, px * nr), 255)
    for i, r in enumerate(rows_of_tiles):
        for j, t in enumerate(r):
            g.paste(t, (j * px, i * px))
    g.save(os.path.splitext(out_png)[0] + '.jpg', quality=90, optimize=True)


def dump(obj, path):
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=1, default=float)


def write_csv(rows, path, keys=None):
    keys = keys or list(rows[0].keys())
    with open(path, 'w') as fh:
        fh.write(','.join(keys) + '\n')
        for r in rows:
            fh.write(','.join('' if r.get(k) is None else
                              (f'{r[k]:.5g}' if isinstance(r.get(k), float) else str(r[k]))
                              for k in keys) + '\n')


if __name__ == '__main__':
    print(selfcheck())


# ── generic configuration sweep (eA3..eA5) ───────────────────────────────
def layout_angles(cfg, image, phys):
    """Nail angles for cfg['layout'] (None = the app's uniform layout)."""
    from sart import geom_layouts as GL
    lay = cfg.get('layout', ('uniform',))
    n = cfg.get('nails', 240)
    kind = lay[0]
    if kind == 'uniform':
        return None
    if kind == 'jitter':
        return GL.jittered(n, lay[1], seed=lay[2] if len(lay) > 2 else 0)
    if kind == 'edge':
        return GL.edge_adaptive(n, testset.frame(image, 500), lam=lay[1])
    if kind == 'usage':   # pilot: uniform layout with 3x the nails, same physics
        pn = 3 * n
        pp, _ = solve(image, phys, nails=pn, min_gap=cfg.get('min_gap', 8) * 3,
                      lines=cfg.get('lines', 30000))
        visits = np.bincount(pp, minlength=pn)
        return GL.usage_adaptive(n, GL.uniform(pn), visits, lam=lay[1])
    raise ValueError(lay)


def run_config(image, cfg):
    """One solve + curve for a configuration dict:
    label, thread_mm, diameter_mm, distance_mm, nails, min_gap, layout,
    distances, max_repeat, lines."""
    t0 = time.perf_counter()
    phys = physics.Physical(diameter_mm=cfg.get('diameter_mm', 600.0),
                            thread_mm=cfg.get('thread_mm', 0.2),
                            distance_mm=cfg.get('distance_mm', 2000.0))
    nails = cfg.get('nails', 240)
    if cfg.get('baseline'):
        path, info, angles = baseline_path(image, nails=nails), {}, None
    else:
        angles = layout_angles(cfg, image, phys)
        path, info = solve(image, phys, nails=nails, lines=cfg.get('lines', 30000),
                           min_gap=cfg.get('min_gap', 8), angles=angles,
                           max_repeat=cfg.get('max_repeat', 1))
    rows, snaps = eval_curve(path, nails, phys, image, angles=angles,
                             distances=cfg.get('distances', DISTANCES),
                             snap_lines=cfg.get('snap_lines', (4000,)))
    info['wall_s'] = time.perf_counter() - t0
    print(f"{image:10s} {cfg['label']:28s} stop={len(path) - 1:6d} "
          f"best dL={min(r['dL_rmse'] for r in rows):6.2f} {info['wall_s']:5.0f}s", flush=True)
    return {'image': image, 'label': cfg['label'], 'cfg': cfg, 'info': info, 'rows': rows,
            'snaps': snaps, 'path': np.asarray(path), 'angles': angles}


def summarise_configs(res, fixed=(1000, 2000, 4000), extra_keys=()):
    """Per (image, config) summary rows."""
    out = []
    for r in res:
        rows = r['rows']
        b = best_row(rows)
        s = {'image': r['image'], 'label': r['label'], 'stopped_at': rows[-1]['k']}
        for k in fixed:
            s[f'dL@{k}'] = at_lines(rows, k)
            s[f'ms@{k}'] = at_lines(rows, k, 'ms_ssim')
        for kk in extra_keys:
            s[f'{kk}@4000'] = at_lines(rows, 4000, kk)
            s[f'best_{kk}'] = best_row(rows, kk)[kk]
        r4 = [x for x in rows if x['k'] <= 4000][-1]
        s.update({'best_dL': b['dL_rmse'], 'best_k': b['k'], 'best_ms': b['ms_ssim'],
                  'thread_m@4000': r4['thread_m'], 'max_wraps@4000': r4['max_wraps'],
                  'min_spacing_mm': r4['min_nail_spacing_mm'], 'solve_s': r['info'].get('solve_s', 0)})
        out.append(s)
    return out


def mean_table(summ, labels, cols):
    """Markdown table of means over images per label; cols = [(key, fmt)]."""
    hdr = '| config | n | ' + ' | '.join(k for k, _ in cols) + ' |'
    lines = [hdr, '|---|---|' + '---|' * len(cols)]
    for lab in labels:
        rs = [s for s in summ if s['label'] == lab]
        if not rs:
            continue
        cells = []
        for k, fmt in cols:
            v = [s.get(k) for s in rs]
            cells.append('-' if any(x is None for x in v) else fmt.format(np.mean(v)))
        lines.append(f'| {lab} | {len(rs)} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def config_grids(res, images, labels, out, prefix, phys0=None, key=4000, px=240):
    phys0 = phys0 or physics.Physical()
    by = {(r['image'], r['label']): r for r in res}
    rows_full, rows_crop = [], []
    for im in images:
        ts = target_snap(im, phys0)
        rf = [tile(ts['full'], px, f'{im} target')]
        rc = [tile(ts['crop1m'], px, f'{im} target @1m')]
        for lab in labels:
            r = by.get((im, lab))
            if r is None:
                continue
            sn = r['snaps'].get(key) or r['snaps'].get('best')
            txt = f"{lab} L{sn['k']}"
            rf.append(tile(sn['full'], px, txt[:38], f"dL {sn['dL']:.1f} (2 m)"))
            if 'crop1m' in sn:
                rc.append(tile(sn['crop1m'], px, txt[:38], f"dL@1m {sn['dL1m']:.1f}"))
        rows_full.append(rf)
        rows_crop.append(rc)
    tag = f'L{key}' if key != 'best' else 'best'
    grid(rows_full, px, os.path.join(out, f'{prefix}_grid_{tag}.png'))
    if len(rows_crop[0]) > 1:
        grid(rows_crop, px, os.path.join(out, f'{prefix}_grid_{tag}_1m_centre.png'))


def save_runs(res, out, name='runs'):
    dump([{k: r[k] for k in ('image', 'label', 'cfg', 'info', 'rows')} for r in res],
         os.path.join(out, f'{name}.json'))
    arrs = {}
    for r in res:
        key = f"{r['image']}|{r['label']}"
        arrs['path:' + key] = r['path'].astype(np.int16)
        if r['angles'] is not None:
            arrs['angles:' + key] = np.asarray(r['angles'])
    np.savez_compressed(os.path.join(out, f'{name}_paths.npz'), **arrs)


def snap_from_path(path, nails, phys, image, angles=None, view_px=400, crop=(350, 650)):
    """Re-render one saved result for a picture (no curve)."""
    path = np.asarray(path)
    rows, snaps = eval_curve(path, nails, phys, image, checkpoints=(), distances=(1000.0, phys.distance_mm),
                             angles=angles, keep_best=True, view_px=view_px, crop=crop)
    return snaps['best']
