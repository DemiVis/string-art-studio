import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clg import *
from common import *
if __name__ == '__main__':
    name = sys.argv[1]; passes = int(sys.argv[2]); setup = SETUPS['two-tone']; img = testset.load(name)
    t0 = time.time()
    paths, order, curve = solve(img, setup, 2000, mode='perc', g_every=4)
    sc = score(paths, setup, name); print('perc', [len(p)-1 for p in paths], round(sc['dL_2m'], 3), round(sc['ms_ssim_2m'], 3), 't %.0f' % (time.time()-t0), flush=True)
    for it in range(passes):
        for k in (0, 1):
            b = [len(p) - 1 for p in paths]
            fx = {1 - k: paths[1 - k]}
            bud = [0, 0]; bud[k] = b[k]
            np_, o, c = solve(img, setup, b[k], mode='perc', g_every=4, fixed=fx, budgets=bud)
            new = list(paths); new[k] = np.asarray(np_[k]); 
            sc = score(new, setup, name)
            print('pass', it, 'resolve thread', k, [len(p)-1 for p in new], 'real', round(c[-1][1], 3), 'phys', round(sc['dL_2m'], 3), round(sc['ms_ssim_2m'], 3), 't %.0f' % (time.time()-t0), flush=True)
            paths = new
