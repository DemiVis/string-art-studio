"""White thread on top leaves streaks: what does the standard build lose
if the automatic set-up may only choose orders with white thread *under*
the black (or black alone)?

Standard build (3000 lines of 0.3 mm, 360 nails jittered +-0.25), eye
engine with the real-piece stop (sart.solver.solve). The set-up is chosen
by solver.choose_setup at 120 px among: classic (black on white),
two-tone-wk (white under black on mid grey), light-two-tone-wk (white
under black on light grey). Compared with X_final's eye-engine rows,
which chose among all five presets.

    python experiments/x_order.py [image,...] [--jobs 2]

Writes results/x_order/rows.json and per-image path files.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'bakeoff'))
from common import FULL, OUT, score, solver, testset  # noqa: E402

DEST = os.path.join(HERE, '..', 'results', 'x_order')
BUILD = dict(thread_mm=0.30, nails=360, jitter=0.25)
LINES = 3000
UNDER = {'classic': solver.PRESETS['classic'],
         'two-tone-wk': solver.PRESETS['two-tone-wk'],
         'light-two-tone-wk': solver.Setup(board=solver.LIGHT_GREY_BOARD,
                                           threads=(solver.WHITE_THREAD, solver.BLACK_THREAD),
                                           name='light-two-tone-wk')}


def run(name):
    img = testset.load(name)
    cands = {k: replace(s, **BUILD) for k, s in UNDER.items()}
    ranked = solver.choose_setup(img, cands, LINES, working_px=120)
    key = next(k for k, s in cands.items() if s.name == ranked[0][1].setup.name)
    old = next(r for r in json.load(open(os.path.join(OUT, 'X_final', 'rows.json')))
               if r['image'] == name and r['method'] == 'percloop')
    if key == old['setup']:
        row = dict(old, method='under_only', reused=True)
    else:
        t0 = time.perf_counter()
        plan = solver.solve(img, cands[key], LINES)
        paths = [np.asarray(p, np.int64) for p in plan.paths]
        row = {'image': name, 'held_out': name in testset.HELD_OUT, 'method': 'under_only', 'setup': key,
               'solve_s': time.perf_counter() - t0, 'reused': False, **score(paths, cands[key], name)}
        np.savez_compressed(os.path.join(DEST, f'{name}.npz'), *[p.astype(np.int16) for p in paths])
    row['all_presets_setup'] = old['setup']
    for k in ('dL_2m', 'dL_1m', 'ms_ssim_2m'):
        row[f'all_presets_{k}'] = old[k]
    print(f"{name:10s} {old['setup']:16s} -> {key:18s} dL {old['dL_2m']:.2f} -> {row['dL_2m']:.2f}  "
          f"MS-SSIM {old['ms_ssim_2m']:.3f} -> {row['ms_ssim_2m']:.3f}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='?', default=','.join(FULL))
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    os.makedirs(DEST, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(run, a.images.split(',')))
    json.dump(rows, open(os.path.join(DEST, 'rows.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
