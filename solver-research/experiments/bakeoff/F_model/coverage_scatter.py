"""How far the solver's per-pixel model is from the real piece.

Along a greedy solve (black on white, 0.2 mm, no line cap), at 2000 and
4000 lines and at the greedy's stop: per working-grid pixel (inside 0.9 of
the radius), the thread coverage (1 - reflectance) predicted by the model
with Wu line coverage (the current solver) and with exact in-pixel thread
length (Siddon, siddon.py), against the real occlusion render box-averaged
to the same grid (sart/occlusion.RealPiece). Reports mean bias and
scatter (sd) of the difference.

    python F_model/coverage_scatter.py [image,...]     (from experiments/bakeoff/)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from common import OUT, SETUPS, DEV, geometry, layers, occlusion, physics, problem, replay, solver, testset  # noqa: E402
from siddon import siddon_cache  # noqa: E402


def main(names):
    setup = SETUPS['classic']
    rows = []
    for name in names:
        img = testset.load(name)
        plan = solver.solve(img, setup, 7000, engine='model', stop=False)
        lp = problem(img, setup)
        off2, idx2, cov2 = siddon_cache(lp)
        m = physics.board_mask(lp.size, 0.9).ravel()
        rho, rb = float(lp.threads[0, 0]), float(lp.board[0])
        for k in (2000, 4000, plan.lines):
            if k > plan.lines:
                continue
            paths = plan.at(k)
            Rw = layers.composite(lp, replay(lp, paths))[:, 0]
            T2 = np.ones(lp.size * lp.size)
            for a, b in zip(paths[0][:-1], paths[0][1:]):
                e = geometry.edge_id(int(a), int(b), lp.nails)
                sl = slice(off2[e], off2[e + 1])
                T2[idx2[sl]] *= 1.0 - cov2[sl]
            Rs = rb * T2 + rho * (1 - T2)
            rp = occlusion.RealPiece(lp)
            rp.add_path(0, paths[0])
            Rr = rp.reflectance()
            row = {'image': name, 'lines': k, 'stop': plan.lines}
            for lab, R in (('wu', Rw), ('siddon', Rs)):
                d = (Rr[m] - R[m]) / (rb - rho)          # real minus model coverage
                row[f'{lab}_bias'] = float(-d.mean())
                row[f'{lab}_sd'] = float(d.std())
            rows.append(row)
            print(f"{name:10s} {k:5d}  Wu bias {row['wu_bias']:+.4f} sd {row['wu_sd']:.4f}  |  "
                  f"Siddon bias {row['siddon_bias']:+.4f} sd {row['siddon_sd']:.4f}", flush=True)
    os.makedirs(os.path.join(OUT, 'F_coverage'), exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, 'F_coverage', 'scatter.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1].split(',') if len(sys.argv) > 1 else DEV)
