"""E08 -- how much can any search gain? (the relaxation bound and the
path-preserving local search, run during Benchmark 1, as one script)

Same single-thread physical model (L* objective, 250 px, 0.2 mm thread),
4000 lines. For each image, model error of:
  greedy      the path greedy (the app's search, physical model)
  global      best chord anywhere (lazy greedy) to 3940, then Eulerian routing
  path_ls     greedy + path-preserving local search (move one nail at a time)
  relax       continuous relaxation, x in [0, 1], sum x = 4000: a lower bound
              on what any integer solution of the same size could reach

    python experiments/e08_search_headroom.py [image,...]
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import core, pathsearch, physics, relax, testset  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'e08')
LINES = 4000


def main(names):
    phys = physics.Physical()
    rows = []
    for name in names:
        pb = core.Problem(testset.frame(name, 250), size=250, phys=phys)
        r = {'image': name}
        t = time.perf_counter()
        path, st = core.greedy_path(pb, LINES)
        r['greedy'], r['greedy_lines'], r['greedy_s'] = st.error(), len(path) - 1, time.perf_counter() - t
        t = time.perf_counter()
        x, st2, _, _ = core.lazy_greedy(pb, LINES - 60)
        gpath, x, st2, _ = core.route(pb, x, st2)
        r['global'], r['global_lines'], r['global_s'] = st2.error(), len(gpath) - 1, time.perf_counter() - t
        t = time.perf_counter()
        _, st3, _ = pathsearch.refine_path(pb, path, sweeps=3)
        r['path_ls'], r['path_ls_s'] = st3.error(), time.perf_counter() - t
        t = time.perf_counter()
        _, err = relax.relax(pb, float(r['greedy_lines']), iters=300)
        r['relax'], r['relax_s'] = float(err), time.perf_counter() - t
        r['headroom_pct'] = 100 * (r['greedy'] - r['relax']) / r['greedy']
        rows.append(r)
        print(f"{name:10s} greedy {r['greedy']:8.1f}  global {r['global']:8.1f}  "
              f"path_ls {r['path_ls']:8.1f}  relax bound {r['relax']:8.1f}  "
              f"headroom {r['headroom_pct']:4.1f} %", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, 'search_headroom.json'), 'w'), indent=1)
    print('mean headroom %.1f %%' % np.mean([r['headroom_pct'] for r in rows]))


if __name__ == '__main__':
    main(sys.argv[1].split(',') if len(sys.argv) > 1 else testset.NAMES)
