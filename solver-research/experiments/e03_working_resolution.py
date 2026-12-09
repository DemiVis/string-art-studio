"""E03 -- does the working resolution (pixel size of the solver's objective)
matter, given the eye cannot see detail at the 1.2 mm scale from 2 m?

Path greedy with the physical model, 4000 lines, sizes 120..700 px over the
600 mm board (5 mm .. 0.86 mm pixels).

    python experiments/e03_working_resolution.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import core, metrics, physics, testset  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'e03')
os.makedirs(OUT, exist_ok=True)


def main(names=('bust', 'astronaut', 'cat', 'flat'), sizes=(120, 170, 250, 350, 500, 700)):
    phys = physics.Physical()
    rows = []
    for name in names:
        tev = testset.frame(name, phys.eval_px)
        for S in sizes:
            t0 = time.perf_counter()
            pb = core.Problem(testset.frame(name, S), size=S, phys=phys)
            path, st = core.greedy_path(pb, 4000)
            dt = time.perf_counter() - t0
            m = metrics.evaluate(path, 240, phys, tev)
            rows.append({'image': name, 'size': S, 'pixel_mm': 600 / S, 'solve_s': dt,
                         **{k: m[k] for k in ('dL_rmse', 'ms_ssim', 'lines', 'tone_rmse')}})
            print(f"{name:10s} S={S:4d} ({600/S:4.2f} mm) dL={m['dL_rmse']:6.2f} ms={m['ms_ssim']:.3f} "
                  f"lines={m['lines']} tone={m['tone_rmse']:.2f} {dt:5.1f}s", flush=True)
    json.dump(rows, open(os.path.join(OUT, 'working_resolution.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
