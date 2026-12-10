"""Does the clean eye engine (sart.closedloop), run with the bake-off's
settings (gradient every 4 chords, float64 FFTs), give the same pieces as
the bake-off's research code? Compares, image by image, the
paths the API returns with those stored by family E (two-tone,
`results/bakeoff/E_twotone/`) and by the classic run of the same solver
(`results/bakeoff/X_percloop/`), and the physical scores.

    python experiments/x_engine_check.py [image,...] [--budget 4000] [--jobs 2]

Writes results/engine/check_<budget>.json.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'bakeoff'))
from common import OUT, layers, score, solver, testset  # noqa: E402
from sart import closedloop  # noqa: E402

STORED = {'two-tone': ('E_twotone', 'rows_two-tone.json'), 'classic': ('X_percloop', 'rows_classic.json')}


def run(job):
    name, preset, budget = job
    img = testset.load(name)
    setup = solver.PRESETS[preset]
    t0 = time.perf_counter()
    # the engine with the bake-off's settings (the defaults have moved on:
    # gradient every chord, float32 FFTs), cut at the real-piece stop
    r = closedloop.solve(solver._problem(img, setup), budget, grad_every=4, fast_grad=False)
    plan = solver.Plan(setup, layers.prefix(r.paths, r.order, r.best), r.order[:r.best],
                       r.gains[:r.best], float('nan'), float('nan'), engine='eye',
                       checkpoints=r.checkpoints)
    solve_s = time.perf_counter() - t0
    tag, rows = STORED[preset]
    old = np.load(os.path.join(OUT, tag, f'{preset}_{budget}_{name}.npz'))
    old = [old[k].astype(np.int64) for k in sorted(old.files, key=lambda s: int(s.split('_')[1]))]
    same = len(old) == len(plan.paths) and all(np.array_equal(a, b) for a, b in zip(old, plan.paths))
    ref = next(r for r in json.load(open(os.path.join(OUT, tag, rows)))
               if r['image'] == name and r['budget'] == budget)
    sc = score(plan.paths, setup, name)
    row = {'image': name, 'setup': preset, 'budget': budget, 'identical_paths': bool(same),
           'lines': plan.lines, 'ref_lines': ref['lines'], 'dL_2m': sc['dL_2m'], 'ref_dL_2m': ref['dL_2m'],
           'predicted_dL': float(plan.curve()[-1]), 'solve_s': solve_s, 'ref_solve_s': ref['solve_s']}
    print(json.dumps(row), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='?', default='cat,horse')
    ap.add_argument('--budget', type=int, default=4000)
    ap.add_argument('--setups', default='two-tone,classic')
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    jobs = [(i, s, a.budget) for s in a.setups.split(',') for i in a.images.split(',')]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(run, jobs))
    os.makedirs(os.path.join(OUT, '..', 'engine'), exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, '..', 'engine', f'check_{a.budget}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
