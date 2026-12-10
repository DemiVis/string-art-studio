import sys, time
sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff')
from dataclasses import replace
from A_perceptual import pgreedy as P
import common
from sart import testset
px = int(sys.argv[1]); refresh=int(sys.argv[2])
setup = common.SETUPS['classic']; s2 = replace(setup, working_px=px)
for name in ['astronaut','cat','horse']:
    img = testset.load(name); t=time.time()
    paths = P.solve_pg(img, s2, 2000, curv=1.0, use_real=False, stop=True, refresh=refresh, anchor=100)
    print(px, name, len(paths[0])-1, round(common.score(paths, setup, name)['dL_2m'],2), round(time.time()-t), flush=True)
