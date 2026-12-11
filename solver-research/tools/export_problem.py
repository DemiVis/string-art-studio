"""Export an eye-engine problem and Python reference dumps for the JS port.

The JavaScript port is js/eyeengine.mjs; js/check_eyeengine.mjs checks it
against what this writes.

    python tools/export_problem.py a                 # case a: problem, stage dumps, full solve
    python tools/export_problem.py b --no-solve      # skip the (slow) full solve
    python tools/export_problem.py score DIR/js_solve.json   # physical score of a solve result

Cases (preset, image, set-up overrides, lines, checkpoint spacing):
  a  'two-tone', cat, 120 nails, 80 px, 300 mm, 0.3 mm, 300 lines, every 50
  b  'two-tone', cat, 240 nails, 250 px, 600 mm, 0.2 mm, 1000 lines, every 100
  c  'two-tone-wk', lincoln, the 'standard' build (360 nails jittered 0.25,
     seed 0, 0.3 mm, 600 mm, 250 px), 3000 lines, every 100
  a1, a3  case a with one thread ('classic', black on white) and with three
     (black, light grey 0.45, white on the grey board; all three get
     chords): the engine's one- and many-thread code paths

Writes to scratch/eyeengine/<case>/ (gitignored; --out to change):
  problem.json   the problem as the JS engine takes it (target, setup, angles)
                 plus the case and solve settings
  ref.json       small reference values and a manifest of the binary dumps
                 (name -> file, dtype, shape)
  *.bin          raw little-endian arrays: nail positions; the chord cache
                 (off, idx, byte cov, len, scaled cov, allowed); the eye model
                 (mtf, t_view, mask); RealPiece after a fixed list of chords
                 (touched pixels, Tw, R; sha256 of each hi-res buffer, and the
                 buffers themselves when small); terms(R) at that R (g, s)
  py_solve.json  closedloop.solve: paths, order, gains, checkpoints, best,
                 wall time and peak RSS (run in a child process, alone)

`score` scores a solve result (py_solve.json or the checker's js_solve.json)
with the bake-off's physical score (experiments/bakeoff/common.py: occlusion
render at 0.1 mm, eye model, L* RMSE at 1/2/4 m, MS-SSIM), for the whole
solve and for the plan cut at its best checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import subprocess
import sys
import time
from dataclasses import asdict, replace

for _v in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from sart import closedloop, geometry, layers, occlusion, perceptual, solver, testset  # noqa: E402

CASES = {
    'a': dict(preset='two-tone', image='cat', lines=300, check_every=50,
              setup=dict(nails=120, working_px=80, diameter_mm=300.0, thread_mm=0.3)),
    'b': dict(preset='two-tone', image='cat', lines=1000, check_every=100,
              setup=dict(nails=240, working_px=250, diameter_mm=600.0, thread_mm=0.2)),
    'c': dict(preset='two-tone-wk', image='lincoln', lines=3000, check_every=100,
              setup=dict(nails=360, jitter=0.25, seed=0, thread_mm=0.3)),
    'a1': dict(preset='classic', image='cat', lines=300, check_every=50,
               setup=dict(nails=120, working_px=80, diameter_mm=300.0, thread_mm=0.3)),
    'a3': dict(preset='two-tone', image='cat', lines=300, check_every=50,
               setup=dict(nails=120, working_px=80, diameter_mm=300.0, thread_mm=0.3,
                          threads=(solver.BLACK_THREAD, 0.45, solver.WHITE_THREAD))),
}
# the bake-off's engine settings (pinned: closedloop.solve's defaults may move);
# fast_grad=False is the float64 gradient (Perceptual.terms(fast=False))
GRAD_EVERY, HIRES_MM, DISTANCE_MM = 4, 0.1, 2000.0
FAST_GRAD = False      # --grad-every / --fast-grad override these (the JS gradient is always float64)
N_CHORDS = 120                # fixed chords laid on the RealPiece stage check
MAX_HIRES_DUMP = 120 << 20    # dump the hi-res buffers themselves below this many bytes


def case_setup(case: str) -> solver.Setup:
    c = CASES[case]
    return replace(solver.PRESETS[c['preset']], **c['setup'])


def case_problem(case: str):
    return solver._problem(testset.load(CASES[case]['image']), case_setup(case))


def nail_angles(setup: solver.Setup) -> np.ndarray:
    a = setup.angles()
    return geometry.nail_angles(setup.nails, setup.offset) if a is None else a


class Dump:
    """Raw little-endian arrays in a directory, with a JSON manifest."""

    def __init__(self, out):
        self.out, self.manifest = out, {}

    def __call__(self, name, a, dtype=None):
        a = np.ascontiguousarray(a, dtype=dtype)
        a = a.astype(a.dtype.newbyteorder('<'), copy=False)
        fn = f'{name}.bin'
        a.tofile(os.path.join(self.out, fn))
        self.manifest[name] = {'file': fn, 'dtype': a.dtype.str, 'shape': list(a.shape)}


def fixed_chords(lp, n_chords=N_CHORDS, seed=1):
    """A fixed, buildable list of (thread, nail a, nail b): a few axis-near
    chords through the centre, then random ones of any length >= min_gap."""
    n, K = lp.nails, lp.K
    out = [(0, 0, n // 2), (K - 1, n // 4, 3 * n // 4), (0, 1, n // 2 + 1), (K - 1, 0, lp.min_gap)]
    rng = np.random.default_rng(seed)
    while len(out) < n_chords:
        a = int(rng.integers(n))
        out.append((int(rng.integers(K)), a, (a + int(rng.integers(lp.min_gap, n - lp.min_gap + 1))) % n))
    return out


def export(case: str, out: str):
    c, setup = CASES[case], case_setup(case)
    lp = case_problem(case)
    S, K = lp.size, lp.K
    angles = nail_angles(setup)
    problem = {
        'case': case, 'image': c['image'], 'preset': c['preset'], 'lines': c['lines'],
        'check_every': c['check_every'], 'grad_every': GRAD_EVERY, 'fast_grad': FAST_GRAD, 'hires_mm': HIRES_MM,
        'distance_mm': DISTANCE_MM,
        'setup': dict(asdict(setup), threads=list(setup.threads)),
        'angles': np.asarray(angles, np.float64).tolist(),
        'target': np.asarray(lp.target_srgb, np.float64).ravel().tolist(),
    }
    with open(os.path.join(out, 'problem.json'), 'w') as f:
        json.dump(problem, f)

    d = Dump(out)
    ref = {}
    # nail positions and the chord cache
    xy = geometry.nail_xy01(setup.nails, setup.offset, setup.angles())
    d('xy01_x', xy[:, 0], np.float64)
    d('xy01_y', xy[:, 1], np.float64)
    cc = lp.cache
    d('cache_px', cc.px, np.float64)
    d('cache_py', cc.py, np.float64)
    d('cache_off', cc.off, np.int64)
    d('cache_idx', cc.idx, np.uint32)
    d('cache_cov', cc.cov, np.uint8)
    d('cache_len', cc.len, np.float32)
    d('cov_scaled', lp.cov, np.float32)
    d('allowed', lp.allowed, np.uint8)
    d('w', lp.w, np.float64)

    # the eye model
    eye = perceptual.Perceptual(lp, distance_mm=DISTANCE_MM)
    d('mtf', eye.mtf, np.float64)
    d('t_view', eye.t_view, np.float64)
    d('mask_w', eye.w, np.float64)
    ref['n_mask'] = eye.n_mask
    ref['h'] = eye.line_overlap()

    # the real piece after a fixed list of chords, read back as Seen.add does
    chords = fixed_chords(lp)
    rp = occlusion.RealPiece(lp, max_px_mm=HIRES_MM)
    Tw = lp.new_T()
    R = np.full(S * S, float(lp.board[0]))
    touched = []
    for k, a, b in chords:
        qs = rp.add(k, a, b)
        rp.read_back(k, qs, Tw, R)
        touched.append(qs)
    ref['chords'] = chords
    ref['rp'] = {'m': rp.m, 'n': rp.n, 'hmm': rp.hmm, 'half': rp.half,
                 'px': rp.px[:, 0].tolist(), 'py': rp.px[:, 1].tolist(),
                 'T_sha256': [hashlib.sha256(rp.T[k].data).hexdigest() for k in range(K)],
                 'touched_counts': [len(t) for t in touched]}
    d('rp_touched', np.concatenate(touched), np.int32)
    d('rp_Tw', Tw, np.float64)
    d('rp_R', R, np.float64)
    if rp.T.nbytes <= MAX_HIRES_DUMP:
        d('rp_T', rp.T, np.float32)

    # the eye-blurred error, gradient and curvature at that R (float64 path)
    v, g, s = eye.terms(R)
    ref['terms_v'] = v
    ref['dL_R'] = eye.dL(R)
    d('terms_g', g, np.float64)
    d('terms_s', s, np.float64)

    ref['manifest'] = d.manifest
    with open(os.path.join(out, 'ref.json'), 'w') as f:
        json.dump(ref, f)
    print(f'case {case}: S={S}, K={K}, nails={lp.nails}, chords={lp.E}, '
          f'cache pixels={len(cc.idx)}, hi-res m={rp.m} ({rp.T.nbytes / 2**20:.0f} MB) -> {out}')


def peak_rss_kb() -> int:
    """This process's peak resident memory in kB: VmHWM, which starts afresh
    at exec (ru_maxrss, the fallback off Linux, carries over the parent's
    peak into a child started by subprocess)."""
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmHWM:'):
                    return int(line.split()[1])
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def solve_only(case: str, out: str):
    """closedloop.solve alone, timed, with the process's peak RSS. Numba's
    compiled code is loaded by a tiny warm-up solve first."""
    warm = solver._problem(testset.load('cat'), replace(case_setup(case), nails=60, working_px=40,
                                                        diameter_mm=40.0))   # small hi-res buffers
    closedloop.solve(warm, 8, check_every=4, grad_every=GRAD_EVERY, hires_mm=HIRES_MM, fast_grad=FAST_GRAD)
    del warm
    c = CASES[case]
    rss0 = peak_rss_kb()
    t0 = time.perf_counter()
    lp = case_problem(case)
    t1 = time.perf_counter()
    r = closedloop.solve(lp, c['lines'], distance_mm=DISTANCE_MM, check_every=c['check_every'],
                         grad_every=GRAD_EVERY, hires_mm=HIRES_MM, fast_grad=FAST_GRAD)
    t2 = time.perf_counter()
    res = {'engine': 'python', 'paths': [p.tolist() for p in r.paths], 'order': r.order.tolist(),
           'gains': r.gains.tolist(), 'checkpoints': r.checkpoints.tolist(), 'best': r.best,
           'problem_s': t1 - t0, 'solve_s': t2 - t1, 'total_s': t2 - t0,
           'rss_before_kb': rss0, 'peak_rss_kb': peak_rss_kb()}
    with open(os.path.join(out, 'py_solve.json'), 'w') as f:
        json.dump(res, f)
    print(f'python solve ({case}): {len(r.order)} lines in {res["total_s"]:.1f} s '
          f'(problem {res["problem_s"]:.1f} s), best {r.best}, peak RSS {res["peak_rss_kb"] / 1024:.0f} MB')


def _bakeoff_common():
    path = os.path.join(ROOT, 'experiments', 'bakeoff', 'common.py')
    spec = importlib.util.spec_from_file_location('bakeoff_common', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score(result_path: str):
    """Physical score of a solve result, whole and cut at its best checkpoint."""
    with open(result_path) as f:
        res = json.load(f)
    with open(os.path.join(os.path.dirname(os.path.abspath(result_path)), 'problem.json')) as f:
        prob = json.load(f)
    setup = case_setup(prob['case'])
    common = _bakeoff_common()
    paths = [np.asarray(p, np.int64) for p in res['paths']]
    order = np.asarray(res['order'], np.int64)
    out = {}
    for tag, ps in (('full', paths), ('best', layers.prefix(paths, order, res['best']))):
        if tag == 'best' and res['best'] == len(order):
            out[tag] = out['full']             # the solve's best checkpoint is its end
            continue
        common.validate(ps, setup, len(order))
        out[tag] = common.score(ps, setup, prob['image'])
        out[tag]['lines'] = int(sum(len(p) - 1 for p in ps))
    dst = os.path.splitext(result_path)[0] + '.score.json'
    with open(dst, 'w') as f:
        json.dump(out, f, indent=1)
    for tag, sc in out.items():
        print(f"{res.get('engine', '?')} {tag:4s} {sc['lines']:5d} lines: dL(2 m) {sc['dL_2m']:.4f}  "
              f"dL(1 m) {sc['dL_1m']:.4f}  dL(4 m) {sc['dL_4m']:.4f}  MS-SSIM {sc['ms_ssim_2m']:.4f}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('case', help=f"{', '.join(CASES)}, or 'score'")
    ap.add_argument('result', nargs='?', help='score: a py_solve.json or js_solve.json')
    ap.add_argument('--out', help='output directory (default scratch/eyeengine/<case>)')
    ap.add_argument('--no-solve', action='store_true', help='skip the full closedloop.solve')
    ap.add_argument('--solve-only', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--grad-every', type=int, default=4,
                    help='gradient refresh interval (default 4, the bake-off setting; sart defaults to 1)')
    ap.add_argument('--fast-grad', action='store_true',
                    help="Python's float32 gradient (sart's default); the JS one is float64, so "
                         'long solves may eventually diverge')
    a = ap.parse_args(argv)
    global GRAD_EVERY, FAST_GRAD
    GRAD_EVERY, FAST_GRAD = a.grad_every, a.fast_grad
    if a.case == 'score':
        if not a.result:
            ap.error('score needs a solve result file')
        score(a.result)
        return
    if a.case not in CASES:
        ap.error(f'case: one of {list(CASES)} or score')
    out = a.out or os.path.join(ROOT, 'scratch', 'eyeengine', a.case)
    os.makedirs(out, exist_ok=True)
    if a.solve_only:
        solve_only(a.case, out)
        return
    export(a.case, out)
    if not a.no_solve:
        # a fresh process, so its time and peak memory are the solve's alone
        subprocess.run([sys.executable, os.path.abspath(__file__), a.case, '--out', out, '--solve-only',
                        '--grad-every', str(GRAD_EVERY)] + (['--fast-grad'] if FAST_GRAD else []),
                       check=True)


if __name__ == '__main__':
    main()
