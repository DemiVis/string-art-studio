import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clg import *
from common import *
if __name__ == '__main__':
    name = sys.argv[1]; setup = SETUPS['two-tone']; img = testset.load(name)
    for b0, seq in [(int(x.split(':')[0]), x.endswith(':s')) for x in sys.argv[2:]]:
        t0 = time.time()
        paths, order, curve = solve(img, setup, 2000, mode='perc', g_every=4, budgets=[b0, 2000 - b0], seq=seq)
        sc = score(paths, setup, name)
        print(name, b0, seq, [len(p)-1 for p in paths], round(sc['dL_2m'], 3), round(sc['ms_ssim_2m'], 3), 't %.0f' % (time.time() - t0), flush=True)
