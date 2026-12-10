import os,sys,time
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff/C_beam')
import numpy as np, beam, common
from common import *
name=sys.argv[1]; N=int(sys.argv[2])
img=testset.load(name); setup=SETUPS['classic']
lp=common.problem(img,setup)
obj=perceptual.Perceptual(lp)
def ev(l,p,dt):
    p=np.asarray(p,np.int64)
    T=replay(lp,[p]); pm=obj.dL(layers.composite(lp,T)[:,0])
    rp=occlusion.RealPiece(lp); rp.add_path(0,p); pr=obj.dL(rp.reflectance()); del rp
    s=score([p],setup,name)
    print(f"{l:10s} model {layers.model_error(lp,T):9.1f} perc(model) {pm:6.2f} perc(real) {pr:6.2f} phys2m {s['dL_2m']:6.2f} {dt:5.1f}s",flush=True)
for l,f in [('greedy',lambda: solver.solve(img,setup,N,engine='model',stop=False).paths[0]),
            ('la2w8',lambda: beam.lookahead_path(lp,N,2,8)),
            ('beam4m3',lambda: beam.beam_path(lp,N,4,3)),
            ('beam16m4',lambda: beam.beam_path(lp,N,16,4))]:
    t=time.perf_counter(); p=f(); ev(l,p,time.perf_counter()-t)
