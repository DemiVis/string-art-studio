"""Dev baselines on DEV images: greedy, greedy_stop, split, real curve. Cached in scratch."""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from common import *

SC = '/tmp/claude-0/s/237318087229/scratchpad'
if __name__ == '__main__':
    setup_key = sys.argv[1] if len(sys.argv) > 1 else 'two-tone'
    setup = SETUPS[setup_key]
    out = {}
    for name in DEV:
        img = testset.load(name)
        t0 = time.time()
        plan = solver.solve(img, setup, 2000, engine='model', stop=False)
        ts = time.time() - t0
        ks, ds = real_curve(img, setup, plan)
        i = int(np.argmin(ds))
        sg = score(plan.paths, setup, name)
        ss = score(plan.at(int(ks[i])), setup, name)
        print(name, 'solve %.1fs' % ts, 'split', [len(p) - 1 for p in plan.paths], 'stop', ks[i],
              'real dL %.2f -> %.2f' % (ds[-1], ds[i]), 'phys %.2f -> %.2f' % (sg['dL_2m'], ss['dL_2m']),
              'ms %.3f %.3f' % (sg['ms_ssim_2m'], ss['ms_ssim_2m']), flush=True)
