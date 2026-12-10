"""The recommended piece, made only through the public API: the standard
build (solver.BUILDS['standard']), set-up chosen by solver.choose_setup on
a 120 px grid, then solver.solve with its defaults (eye engine, gradient
refreshed every chord, real-piece stop). Compared with the app (bake-off
baseline) and with X_final, the bake-off's run of the same pipeline
(gradient every 4 chords).

    python experiments/x_api_final.py [image,...] [--jobs 2]

Writes results/x_api_final/rows.json, the paths, and table.md.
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

DEST = os.path.join(HERE, '..', 'results', 'x_api_final')


def run(name):
    b = solver.BUILDS['standard']
    geo = {k: b[k] for k in ('nails', 'jitter', 'thread_mm')}
    cands = {k: replace(s, **geo) for k, s in solver.PRESETS.items()}
    img = testset.load(name)
    t0 = time.perf_counter()
    ranked = solver.choose_setup(img, cands, b['lines'], working_px=120)
    key = next(k for k, s in cands.items() if s.name == ranked[0][1].setup.name)
    choose_s = time.perf_counter() - t0
    plan = solver.solve(img, cands[key], b['lines'])
    paths = [np.asarray(p, np.int64) for p in plan.paths]
    np.savez_compressed(os.path.join(DEST, f'{name}.npz'), *[p.astype(np.int16) for p in paths])
    row = {'image': name, 'held_out': name in testset.HELD_OUT, 'setup': key, 'choose_s': choose_s,
           'solve_s': plan.solve_s, 'predicted_dL': float(plan.curve()[-1]), **score(paths, cands[key], name)}
    print(f"{name:10s} {key:15s} dL {row['dL_2m']:.2f} (predicted {row['predicted_dL']:.2f}) "
          f"ms {row['ms_ssim_2m']:.3f} lines {row['lines']} {plan.solve_s:.0f} s", flush=True)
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
    app = {r['image']: r for r in json.load(open(os.path.join(OUT, 'baselines.json')))
           if r['method'] == 'app' and r['setup'] == 'classic' and r['budget'] == 4000}
    old = {r['image']: r for r in json.load(open(os.path.join(OUT, 'X_final', 'rows.json')))
           if r['method'] == 'percloop'}
    dev = [r for r in rows if not r['held_out']]
    m = lambda rs, k: np.mean([r[k] for r in rs])
    lines = ['| | dL 2 m | dL 1 m | dL 4 m | MS-SSIM | lines | thread m |', '|---|---|---|---|---|---|---|']
    for lab, rs in [('the app (240 nails, 0.2 mm, 4000 lines)', [app[r['image']] for r in dev]),
                    ('standard build, eye engine as in the bake-off (X_final)', [old[r['image']] for r in dev]),
                    ('standard build, eye engine, API defaults', dev)]:
        lines.append(f"| {lab} | {m(rs, 'dL_2m'):.2f} | {m(rs, 'dL_1m'):.2f} | {m(rs, 'dL_4m'):.2f} | "
                     f"{m(rs, 'ms_ssim_2m'):.3f} | {m(rs, 'lines'):.0f} | {m(rs, 'thread_m'):.0f} |")
    better_app = sum(r['dL_2m'] < app[r['image']]['dL_2m'] for r in dev)
    better_old = sum(r['dL_2m'] < old[r['image']]['dL_2m'] for r in dev)
    held = [r for r in rows if r['held_out']]
    lines += ['', f'Mean of {len(dev)} images. Better than the app on {better_app}/{len(dev)}, '
              f'than X_final on {better_old}/{len(dev)}.']
    for r in held:
        lines.append(f"Held out ({r['image']}): app {app[r['image']]['dL_2m']:.2f}, X_final "
                     f"{old[r['image']]['dL_2m']:.2f}, API {r['dL_2m']:.2f}.")
    open(os.path.join(DEST, 'table.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
