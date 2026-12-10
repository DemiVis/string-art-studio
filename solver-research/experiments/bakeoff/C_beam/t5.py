import os,sys,time
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff/C_beam')
import numpy as np, beam, common
from common import *
N=int(sys.argv[1])
setup=SETUPS['classic']
for name in sys.argv[2:]:
  img=testset.load(name); lp=common.problem(img,setup)
  for l,f in [('greedy',lambda: solver.solve(img,setup,N,engine='model',stop=False).paths[0]),
            ('la2w8',lambda: beam.lookahead_path(lp,N,2,8)),
            ('b4m3',lambda: beam.beam_path(lp,N,4,3)),
            ('b16m4',lambda: beam.beam_path(lp,N,16,4)),
            ('b8m8r20',lambda: beam.beam_path(lp,N,8,8,rank_every=20))]:
    t=time.perf_counter(); p=np.asarray(f(),np.int64); dt=time.perf_counter()-t
    T=replay(lp,[p])
    print(l,name,N,f"{dt:.0f}s model {layers.model_error(lp,T):.1f} phys {score([p],setup,name)['dL_2m']:.2f} n={len(p)-1}",flush=True)
