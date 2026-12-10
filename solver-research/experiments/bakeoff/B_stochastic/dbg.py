import sys
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff'); sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff/B_stochastic')
from common import *
import sa
img=testset.load('horse'); setup=SETUPS['classic']
plan=solver.solve(img,setup,2000,engine='model',stop=False)
st=stop_paths(img,setup,plan.paths)[0]; print('start len',len(st)-1)
A=sa.Annealer(img,setup,len(st)-1,use_real=True,calibrated=True)
A.set_path(st); A.sync()
print('real dL at start (delta-corrected model == real):',A.dL())
for i in range(6):
    acc,sdE=A.run(20000,0.0,seed=1 if i==0 else -1); A.refresh_tail()
    pred=A.dL()
    Tm=A._T(); 
    # exact recompute of model state vs incremental T
    print(i,'acc',acc,'sdE',round(sdE,2),'pred dL',round(pred,3),'T drift',float(np.abs(Tm-A.T).max()), 'len',A.plen-1)
    path=A.path(); old=A.delta.copy(); A.sync(); print('   after real resync: dL',round(A.dL(),3))
