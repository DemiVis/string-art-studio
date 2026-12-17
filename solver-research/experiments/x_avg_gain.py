"""Idea from possiblywrong.wordpress.com/2022/01/22/string-art/: choose the
chord with the best *average* improvement over the pixels it changes,
rather than the best total. That favours short, concentrated chords over
long ones that help a little everywhere. Tested inside the eye engine
(sart's defaults otherwise), in the standard build, on the set-ups the
API run chose; baseline = results/x_api_final rows (same pipeline, total
gain).

    python experiments/x_avg_gain.py [image,...] [--jobs 2]

Writes results/x_avg_gain/rows.json.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numba as nb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'bakeoff'))
from common import OUT, layers, score, solver, testset  # noqa: E402
from sart import closedloop  # noqa: E402
from sart.geometry import edge_id, nail_gap  # noqa: E402

DEST = os.path.join(HERE, '..', 'results', 'x_avg_gain')
API = os.path.join(HERE, '..', 'results', 'x_api_final', 'rows.json')


@nb.njit(cache=True)
def _best_move_avg(k, at, n, min_gap, used_k, off, idx, cov, Tw, threads, board, g, s, h, inside):
    """closedloop._best_move with the gain divided by the chord's pixel count."""
    best = 0.0
    bj = -1
    for j in range(n):
        if j == at or nail_gap(at, j, n) < min_gap:
            continue
        e = edge_id(at, j, n)
        if used_k[e]:
            continue
        gn = closedloop._gain(e, k, off, idx, cov, Tw, threads, board, g, s, h, inside)
        cnt = off[e + 1] - off[e]
        if cnt > 0:
            gn = gn / cnt
        if gn > best:
            best = gn
            bj = j
    return best, bj


def run(name):
    b = solver.BUILDS['standard']
    api = next(r for r in json.load(open(API)) if r['image'] == name)
    setup = replace(solver.PRESETS[api['setup']], nails=b['nails'], jitter=b['jitter'], thread_mm=b['thread_mm'])
    img = testset.load(name)
    closedloop._best_move = _best_move_avg          # this process only (one task per process)
    t0 = time.perf_counter()
    r = closedloop.solve(solver._problem(img, setup), b['lines'])
    paths = layers.prefix(r.paths, r.order, r.best)
    row = {'image': name, 'setup': api['setup'], 'solve_s': time.perf_counter() - t0,
           **score([np.asarray(p, np.int64) for p in paths], setup, name)}
    for k in ('dL_2m', 'dL_1m', 'ms_ssim_2m', 'lines', 'thread_m'):
        row[f'total_{k}'] = api[k]
    np.savez_compressed(os.path.join(DEST, f'{name}.npz'), *[np.asarray(p, np.int16) for p in paths])
    print(f"{name:10s} dL {api['dL_2m']:.2f} -> {row['dL_2m']:.2f}  MS-SSIM {api['ms_ssim_2m']:.3f} -> "
          f"{row['ms_ssim_2m']:.3f}  lines {api['lines']} -> {row['lines']}  thread {api['thread_m']:.0f} -> "
          f"{row['thread_m']:.0f} m", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='?', default='astronaut,cat,coins,horse,bust,cameraman')
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    os.makedirs(DEST, exist_ok=True)
    with ProcessPoolExecutor(a.jobs, max_tasks_per_child=1) as ex:
        rows = list(ex.map(run, a.images.split(',')))
    json.dump(rows, open(os.path.join(DEST, 'rows.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
