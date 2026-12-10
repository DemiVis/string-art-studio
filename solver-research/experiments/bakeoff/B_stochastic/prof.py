import sys, time, numpy as np
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff')
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff/B_stochastic')
from common import *
import sa
img=testset.load('astronaut'); setup=SETUPS['classic']
plan=solver.solve(img,setup,2000,engine='model',stop=False)
A=sa.Annealer(img,setup,2000,use_real=True); A.set_path(plan.paths[0])
t=time.time();A.sync();print('sync',time.time()-t)
A.run(10,0.0,seed=1)
for probs in ((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1)):
    t=time.time();acc,s=A.run(20000,0.0,probs);print(probs,time.time()-t,acc,s)
t=time.time();A.refresh_tail();print('tail',time.time()-t)
print(np.mean([plan.gains[-200:]]), plan.gains[:5], plan.gains[1000], plan.err0)
