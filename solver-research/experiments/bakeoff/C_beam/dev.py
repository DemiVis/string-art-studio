import sys, time, os
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import beam, common
from common import *

def model_err(img, setup, path):
    lp = common.problem(img, setup)
    T = replay(lp, [path])
    return float(np.sum(lp.w * (layers.composite(lp, T)[:, 0] * 0)))  # placeholder

if __name__ == '__main__':
    name = sys.argv[1]; lines = int(sys.argv[2])
    img = testset.load(name); setup = SETUPS['classic']
    for label, fn in [('greedy', lambda i, s, l: solver.solve(i, s, l, engine='model', stop=False).paths),
                      ('la2w8', beam.lookahead_solver(2, 8)),
                      ('beam4', beam.beam_solver(4, 3))]:
        t = time.perf_counter(); p = fn(img, setup, lines); dt = time.perf_counter() - t
        s = score([np.asarray(x) for x in p], setup, name)
        print(label, name, lines, f"{dt:.1f}s dL2 {s['dL_2m']:.2f} n={len(p[0])-1}", flush=True)
