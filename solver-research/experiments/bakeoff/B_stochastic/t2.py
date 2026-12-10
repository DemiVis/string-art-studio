import sys,time
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff')
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff/B_stochastic')
from common import *
import calib
setup=SETUPS['classic']
for name in sys.argv[1:]:
    img=testset.load(name); lp=problem(img,setup)
    d=calib.real_cov.__dict__
    base=solver.solve(img,setup,2000,engine='model',stop=False)
    ks,ds,cs=real_curve_paths(img,setup,base.paths)
    gs=stop_paths(img,setup,base.paths)
    print(name,'greedy_stop',len(gs[0])-1,score(gs,setup,name)['dL_2m'],'greedy2000',score(base.paths,setup,name)['dL_2m'])
    lp.cov=calib.real_cov(lp)
    sol=layers.joint_greedy(lp,[2000])
    r=score(sol.paths,setup,name)['dL_2m']
    gs2=stop_paths(img,setup,sol.paths)
    print(name,'realcov greedy2000',r,'+stop',len(gs2[0])-1,score(gs2,setup,name)['dL_2m'])
