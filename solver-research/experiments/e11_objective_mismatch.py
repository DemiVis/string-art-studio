"""E11 -- why does the greedy run past the best piece? (objective mismatch)

Along each greedy solve (no line cap: it stops when no chord helps), at
checkpoints every 250 lines, four estimates of the piece's error:

  model      the solver's own objective: per-pixel L* RMSE, working grid,
             no eye blur (Plan.curve)
  percept    the same model seen through the eye (sart/perceptual.py)
  occl250    the real occlusion render, box-averaged to the working grid,
             through the same eye model: isolates the overlap model
  physical   the physical score (occlusion render at 0.1 mm, 1000 px grid,
             eye at 2 m): the truth

For each estimate: where it puts its minimum, and the physical dL there,
against the physical best and the greedy's own stop.

    python experiments/e11_objective_mismatch.py [image,...] [--jobs 2] [--setup classic]
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import layers, perceptual, physics, solver, testset  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'e11')
STEP = 250
MAX_LINES = 7000


def replay_T(lp, paths, order, m):
    """Transmission after the first m placements of a joint solve."""
    T = lp.new_T()
    for k, p in enumerate(layers.prefix(paths, order, m)):
        for a, b in zip(p[:-1], p[1:]):
            e = layers.edge_id(int(a), int(b), lp.nails)
            sl = slice(lp.off[e], lp.off[e + 1])
            T[k, lp.idx[sl]] *= 1.0 - lp.cov[sl]
    return T


def run(args):
    name, setup_key = args
    img = testset.load(name)
    setup = solver.PRESETS[setup_key]
    plan = solver.solve(img, setup, MAX_LINES, engine='model', stop=False)
    lp = solver._problem(img, setup)
    obj = perceptual.Perceptual(lp)
    phys = setup.physical()
    thr = [[t] for t in setup.threads]
    tev = testset.frame(name, phys.eval_px)
    n = phys.eval_px
    c = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n]
    tframed = tev[..., None].copy()
    tframed[(xx - c) ** 2 + (yy - c) ** 2 > c * c] = physics.linear_to_srgb(np.array([setup.board]))
    vt = layers.view(physics.srgb_to_linear(tframed), phys, board=[setup.board])[..., 0]
    mask = physics.board_mask(n)
    curve = plan.curve()
    S = lp.size
    ks = list(range(STEP, plan.lines, STEP)) + [plan.lines]
    rows = []
    for k in ks:
        T = replay_T(lp, plan.paths, plan.order, k)
        R = layers.composite(lp, T)[:, 0]
        lin = layers.simulate(plan.at(k), setup.nails, thr, [setup.board], phys, offset=setup.offset)
        vr = layers.view(lin, phys, board=[setup.board])[..., 0]
        phys_dL = float(np.sqrt(np.mean(((vr - vt)[mask] * 100) ** 2)))
        lin250 = lin[..., 0].reshape(S, n // S, S, n // S).mean(axis=(1, 3)).ravel()
        rows.append({'lines': k, 'model': float(curve[k]), 'percept': obj.dL(R),
                     'occl250': obj.dL(lin250), 'physical': phys_dL})
    out = {'image': name, 'setup': setup_key, 'stop': plan.lines, 'rows': rows}
    best = min(rows, key=lambda r: r['physical'])
    msg = [f"{name:10s} {setup_key:9s} stop {plan.lines:5d} phys {rows[-1]['physical']:6.2f} | "
           f"best {best['lines']:5d} {best['physical']:6.2f}"]
    for key in ('model', 'percept', 'occl250'):
        r = min(rows, key=lambda r: r[key])
        msg.append(f"{key} -> {r['lines']:5d} {r['physical']:6.2f}")
    print(' | '.join(msg), flush=True)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='?', default=','.join(testset.NAMES))
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--setup', default='classic', choices=list(solver.PRESETS))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(run, [(n, a.setup) for n in a.images.split(',')]))
    json.dump(res, open(os.path.join(OUT, f'mismatch_{a.setup}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
