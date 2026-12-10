"""Cross-family final: the best solver from the bake-off inside the
recommended build (E10 "standard": 3000 lines of 0.3 mm thread, 360 nails
jittered by +-0.25 of the spacing, set-up chosen per image by
solver.choose_setup on a 120 px grid), against the current greedy with the
real-piece stop in the same build.

    python X_final.py [image,...] [--jobs 2]        (from experiments/bakeoff/)

Writes results/bakeoff/X_final/rows.json and per-image path files.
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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'E_twotone'))
from common import FULL, OUT, greedy_stop_solver, score, solver, testset, validate  # noqa: E402
import final as E  # noqa: E402  (E_twotone/final.py: percloop)

LINES, WIDTH, NAILS, JITTER = 3000, 0.30, 360, 0.25
SOLVERS = {'greedy_stop': greedy_stop_solver, 'percloop': E.percloop}


def run(name):
    img = testset.load(name)
    cands = {k: replace(s, thread_mm=WIDTH, nails=NAILS, jitter=JITTER) for k, s in solver.PRESETS.items()}
    t0 = time.perf_counter()
    ranked = solver.choose_setup(img, cands, LINES, working_px=120)
    choose_s = time.perf_counter() - t0
    key = next(k for k, s in cands.items() if s.name == ranked[0][1].setup.name)
    setup = cands[key]
    rows = []
    for tag, fn in SOLVERS.items():
        t0 = time.perf_counter()
        paths = [np.asarray(p, np.int64) for p in fn(img, setup, LINES)]
        solve_s = time.perf_counter() - t0
        used = validate(paths, setup, LINES)
        row = {'image': name, 'held_out': name in testset.HELD_OUT, 'method': tag, 'setup': key,
               'chords': used, 'choose_s': choose_s, 'solve_s': solve_s,
               'lines_per_layer': [len(p) - 1 for p in paths], **score(paths, setup, name)}
        os.makedirs(os.path.join(OUT, 'X_final'), exist_ok=True)
        np.savez_compressed(os.path.join(OUT, 'X_final', f'{tag}_{name}.npz'),
                            *[p.astype(np.int16) for p in paths])
        print(f"{name:10s} {key:15s} {tag:12s} dL2m {row['dL_2m']:6.2f} dL1m {row['dL_1m']:6.2f} "
              f"ms {row['ms_ssim_2m']:.3f} chords {used} {solve_s:6.1f}s", flush=True)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='?', default=','.join(FULL))
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = [r for rr in ex.map(run, a.images.split(',')) for r in rr]
    os.makedirs(os.path.join(OUT, 'X_final'), exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, 'X_final', 'rows.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
