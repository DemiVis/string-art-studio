import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refine import *
from common import *
if __name__ == '__main__':
    name = sys.argv[1]; nm = int(sys.argv[2]); setup = SETUPS['two-tone']; img = testset.load(name)
    plan = solver.solve(img, setup, 2000, engine='model', stop=False)
    sc0 = score(plan.paths, setup, name); print('greedy', sc0['dL_2m'], sc0['ms_ssim_2m'])
    t0 = time.time()
    paths, hist = refine(img, setup, plan.paths, rounds=12, nmoves=nm, verbose=True)
    sc = score(paths, setup, name); print('refined', sc['dL_2m'], sc['ms_ssim_2m'], 't', time.time() - t0)
