"""eB1 -- ground truth for input suitability: how well does each input convert?

Full physical solve (core.greedy_path, 250 px, 4000 lines, metrics at the
1000 px eval grid) of the 11 test images and 12 app-edit variants of each
(framing, tone, edge fade, detail boost, invert, auto levels): 143 samples.
Each sample is scored against its own (edited) target and, separately,
against the unedited photo in the same framing.

    python experiments/eB1_groundtruth.py [--jobs 2]

Writes results/eB_groundtruth/samples/<image>__<edit>.{json,npy,png} (cached:
reruns skip finished samples) and results/eB_groundtruth/groundtruth.csv.
"""
import os

os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import suitability as su  # noqa: E402
from sart import testset  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'eB_groundtruth')
SAMPLES = os.path.join(OUT, 'samples')
E = su.Edit

VARIANTS = [
    E(),
    E(zoom=0.8), E(zoom=1.25), E(zoom=1.5), E(zoom=1.3, ox=0.1, oy=0.1),     # framing
    E(gamma=0.7), E(gamma=1.5), E(contrast=30), E(contrast=-30),            # tone
    E(vignette=0.3), E(sharpen=1.0), E(invert=True), E(auto_levels=True),   # other app edits
]

COLS = ['image', 'label', 'edit_dL', 'edit_ms', 'orig_dL', 'orig_ms', 'EO_dL', 'edit_meanL',
        'res_meanL', 'lines', 'thread_m', 'solve_s', 'eval_s']


def _job(args):
    name, e = args
    t = time.perf_counter()
    r = su.run_sample(name, e, SAMPLES)
    print(f"{name:10s} {e.label():22s} dL {r['edit_dL']:6.2f} ms {r['edit_ms']:.3f} "
          f"(vs orig {r['orig_dL']:6.2f}) lines {r['lines']} {time.perf_counter() - t:4.1f}s", flush=True)
    return r


def write_csv(rows, path):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, COLS, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--images', default=None)
    a = ap.parse_args()
    names = a.images.split(',') if a.images else testset.NAMES
    jobs = [(n, e) for n in names for e in VARIANTS]
    t0 = time.perf_counter()
    if a.jobs == 1:
        rows = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(_job, jobs))
    write_csv(rows, os.path.join(OUT, 'groundtruth.csv'))
    print(f'{len(rows)} samples in {time.perf_counter() - t0:.0f}s')


if __name__ == '__main__':
    main()
