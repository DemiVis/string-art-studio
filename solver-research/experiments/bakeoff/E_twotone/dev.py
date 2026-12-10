import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from clg import *
from common import *
if __name__ == '__main__':
    mode = sys.argv[1]; hs = float(sys.argv[2]); name = sys.argv[3]; setup_key = sys.argv[4] if len(sys.argv) > 4 else 'two-tone'
    setup = SETUPS[setup_key]; img = testset.load(name)
    t0 = time.time()
    paths, order, curve = solve(img, setup, 2000, mode=mode, h_scale=hs, verbose=True)
    print('solve', time.time() - t0)
    sc = score(paths, setup, name)
    print(name, mode, hs, [len(p)-1 for p in paths], {k: round(v, 3) for k, v in sc.items() if k.startswith(('dL', 'ms'))})
