"""E06 -- can the app already get the two-tone gain?

The app supports a board colour and several thread layers, solved one after
the other with its alpha-blend model (verified identical to the worker,
tools/check_baseline.py --variants). Here the app gets the same board and
threads as E05's G20+kw, generously:

  app W+k            the default set-up (the baseline)
  app G+kw oracle    grey board, black then white, with the line split that
                     the joint solver chose for this image (E05 G20+kw)
  app G+kw 5:3       grey board, 2500 black then 1500 white (a natural pick)

and is scored with the same physical evaluation as E05. The app uses one
start nail (0) for every layer.
Colours: board #7c7c7c (linear 0.20), black #111111 (0.0056),
white #e7e7e7 (0.80).

    python experiments/e06_app_two_tone.py [image,...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import baseline, layers, physics, testset  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results')
OUT = os.path.join(ROOT, 'e06')
K_, W_, G_ = 0.0056, 0.80, 0.20


def main(names):
    phys = physics.Physical()
    e05 = {(r['image'], r['config']): r for r in
           json.load(open(os.path.join(ROOT, 'e05', 'tones_sweep.json')))}
    rows = []
    for name in names:
        t = testset.frame(name, 500)
        t = (np.round(t * 255) / 255).astype(np.float32)   # the app's 8-bit luma target
        tev = testset.frame(name, phys.eval_px)
        nk, nw = e05[(name, 'G20+kw')]['lines_per_layer']
        cfgs = {
            'app W+k': (baseline.BaselineConfig(), [[K_]], [1.0]),
            'app G+kw oracle': (baseline.BaselineConfig(
                bg_hex='#7c7c7c', layers=[('#111111', nk, 0.10, 0), ('#e7e7e7', nw, 0.10, 0)]),
                [[K_], [W_]], [G_]),
            'app G+kw 5:3': (baseline.BaselineConfig(
                bg_hex='#7c7c7c', layers=[('#111111', 2500, 0.10, 0), ('#e7e7e7', 1500, 0.10, 0)]),
                [[K_], [W_]], [G_]),
        }
        for label, (cfg, thr, board) in cfgs.items():
            r = baseline.solve(t, cfg)
            ev = layers.evaluate(r.info['paths'], cfg.nails, thr, board, phys, tev)
            ev.pop('_views')
            row = {'image': name, 'config': label, 'solve_s': r.solve_s,
                   'lines_per_layer': [len(p) - 1 for p in r.info['paths']], **ev}
            rows.append(row)
            print(f"{name:10s} {label:16s} dL={ev['dL_rmse']:6.2f} ms={ev['ms_ssim']:.3f} "
                  f"lines={row['lines_per_layer']}", flush=True)
        for c in ('W+k', 'G20+kw'):
            r = e05[(name, c)]
            print(f"{name:10s} {'ours ' + c:16s} dL={r['dL_rmse']:6.2f} ms={r['ms_ssim']:.3f} "
                  f"lines={r['lines_per_layer']}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, 'app_two_tone.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1].split(',') if len(sys.argv) > 1 else testset.NAMES)
