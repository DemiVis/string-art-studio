import sys, time, numpy as np
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff')
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff/B_stochastic')
from common import *
import sa
from common import *
name=sys.argv[1]; secs=float(sys.argv[2]); T0=float(sys.argv[3]); T1=float(sys.argv[4]); real=int(sys.argv[5])
img=testset.load(name); setup=SETUPS['classic']; B=2000
plan=solver.solve(img,setup,B,engine='model',stop=False)
lp=problem(img,setup)
ks,ds=real_curve(img,setup,plan)
print('greedy real-curve best',ks[np.argmin(ds)],ds.min(),'at2000',ds[-1])
gs=plan.at(int(ks[np.argmin(ds)]))
for tag,pth in (('greedy_stop',gs[0]),):
    print(tag,score([pth],setup,name)['dL_2m'])
def log(el,temp,acc,L,dl): print(f'{el:6.1f}s T={temp:.2e} acc={acc} L={L} model-dL={dl:.3f}',flush=True)
t=time.time()
p,A=sa.anneal(img,setup,B,secs,gs[0],T0,T1,use_real=bool(real),calibrated=True,log=log)
print('time',time.time()-t,'len',len(p)-1)
print('SA',score([p],setup,name)['dL_2m']); ps=stop_paths(img,setup,[p]); print('SA+stop',len(ps[0])-1,score(ps,setup,name)['dL_2m'])
