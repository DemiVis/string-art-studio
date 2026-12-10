import os,sys,time
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff/C_beam')
import numpy as np, beam, common
from common import *
name=sys.argv[1]; N=int(sys.argv[2])
img=testset.load(name); setup=SETUPS['classic']
lp=common.problem(img,setup)
for l,f in [('greedy',lambda: solver.solve(img,setup,N,engine='model',stop=False).paths[0]),
            ('b8m8r20',lambda: beam.beam_path(lp,N,8,8,rank_every=20)),
            ('b8m8r5',lambda: beam.beam_path(lp,N,8,8,rank_every=5))]:
    t=time.perf_counter(); p=np.asarray(f(),np.int64); dt=time.perf_counter()-t
    q=stop_paths(img,setup,[p])
    print(l,name,N,f"{dt:.0f}s full {score([p],setup,name)['dL_2m']:.2f} stopped {score([np.asarray(x) for x in q],setup,name)['dL_2m']:.2f} n={len(q[0])-1}",flush=True)
