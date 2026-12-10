import sys, time
sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff')
import numpy as np
from A_perceptual import pgreedy
import common
from sart import testset
setup = common.SETUPS['classic']
name = sys.argv[1] if len(sys.argv) > 1 else 'astronaut'
img = testset.load(name)
lp = common.problem(img, setup)
f = pgreedy.Field(lp)
print('c1', pgreedy.calibrate_c1(lp, f))
t=time.time()
paths, info = pgreedy.solve_pg(img, setup, 1000, verbose=False, return_info=True, stop=False)
print(time.time()-t, info['ks'][::2], info['ds'][::2].round(2))
print(common.score(paths, setup, name))
