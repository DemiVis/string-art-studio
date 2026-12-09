"""eB6 -- the suitability predictor on a photo it has never seen.

The held-out portrait (testset.HELD_OUT: Lincoln, Gardner 1863) was not used
anywhere in eB1-eB5. Eight variants are fully solved and compared with the
60 px predictor scored at 250 px (eB2's g60s250, uncalibrated), and the
rim-matched edge fade (eB4) is checked on the untouched centre.

    python experiments/eB6_heldout.py [--jobs 2]

Writes results/eB_heldout/{heldout.md, grid.jpg}; samples cached in
scratch/eB/samples/heldout/.
"""
import os

os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import stats as sst  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import physics  # noqa: E402
from sart import suitability as su  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'eB_heldout')
SAMPLES = su.sample_dir('heldout')
PHYS = physics.Physical()
NAME = 'lincoln'
E = su.Edit
VARIANTS = [E(), E(zoom=0.8), E(zoom=1.25), E(gamma=1.5), E(contrast=-30), E(contrast=30),
            E(vignette=0.3), E(invert=True)]


def _job(e):
    r = su.run_sample(NAME, e, SAMPLES)
    p, ms = su.timed(su.fast_greedy, su.render(NAME, 60, e), PHYS, su.LINES, None, su.render(NAME, 250, e))
    return e, r, p['dL'], ms


def _rim_job(_):
    a = su.assess(lambda s: su.render(NAME, s), PHYS)
    ft = round(float(physics.linear_to_srgb(physics.lstar_to_linear(a['rim_ceiling_L'] / 100))), 2)
    e = E(vignette=0.3, fade_tone=ft)
    r = su.run_sample(NAME, e, SAMPLES)
    if 'base_keep_dL' not in r:
        base = np.load(os.path.join(SAMPLES, su.sample_key(NAME, E()) + '.npy')).astype(np.int64)
        vb = physics.simulate(base, 240, PHYS)['view']
        vo = physics.target_view(su.render(NAME, PHYS.eval_px), PHYS)
        r['base_keep_dL'] = su._rmse(vb, vo, su.keep_region(NAME, e, PHYS.eval_px))
        json.dump(r, open(os.path.join(SAMPLES, su.sample_key(NAME, e) + '.json'), 'w'), indent=1)
    return e, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=2)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(_job, VARIANTS))
    with ProcessPoolExecutor(1) as ex:          # after the unedited solve exists
        (er, rr), = list(ex.map(_rim_job, [0]))
    y = np.array([r['edit_dL'] for _, r, _, _ in res])
    p = np.array([q for _, _, q, _ in res])
    md = [f'Held-out photo `{NAME}`, never used in eB1-eB5. Predictor: 60 px solve scored at 250 px '
          '(g60s250), no calibration.\n',
          '| edit | full-solve dL | predicted | error | predictor ms |', '|---|---|---|---|---|']
    for (e, r, q, ms) in res:
        md.append(f"| {e.label()} | {r['edit_dL']:.2f} | {q:.2f} | {q - r['edit_dL']:+.2f} | {ms:.0f} |")
    md.append(f'\nn = {len(y)}: MAE {np.abs(p - y).mean():.2f} L*, max {np.abs(p - y).max():.2f}, '
              f'Spearman {sst.spearmanr(p, y)[0]:.3f}.\n')
    md.append(f"Rim-matched edge fade ({er.label()}): untouched centre {rr['keep_dL']:.2f} vs "
              f"{rr['base_keep_dL']:.2f} unedited ({rr['keep_dL'] - rr['base_keep_dL']:+.2f} L*); "
              f"fidelity to the edited image {rr['edit_dL']:.2f} (unedited {res[0][1]['edit_dL']:.2f}).")
    open(os.path.join(OUT, 'heldout.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    tv = lambda e: physics.target_view(su.render(NAME, 250, e), su._phys_at(PHYS, 250))  # noqa: E731
    rv = lambda e: Image.open(os.path.join(SAMPLES, su.sample_key(NAME, e) + '.png'))  # noqa: E731
    rows = [[(tv(E()), 'lincoln: photo'), (rv(E()), f"unedited {res[0][1]['edit_dL']:.1f}"),
             (tv(er), f'{er.label()} target'),
             (rv(er), f"centre {rr['keep_dL']:.1f} (was {rr['base_keep_dL']:.1f})")]]
    su.grid(rows, px=250, out=os.path.join(OUT, 'grid.jpg'))


if __name__ == '__main__':
    main()
