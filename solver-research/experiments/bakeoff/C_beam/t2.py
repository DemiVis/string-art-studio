import os,sys,time
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff/C_beam')
import numpy as np, beam, common
from common import *
name=sys.argv[1]; N=int(sys.argv[2])
img=testset.load(name); setup=SETUPS['classic']
lp=common.problem(img,setup)
def merr(p):
    T=replay(lp,[p]); return layers.model_error(lp,T)
def run(l,f):
    t=time.perf_counter(); p=f(); dt=time.perf_counter()-t
    print(f"{l:10s} err {merr(p):10.1f} {dt:6.1f}s",flush=True)
run('greedy',lambda: solver.solve(img,setup,N,engine='model',stop=False).paths[0])
run('la2w8',lambda: beam.lookahead_path(lp,N,2,8))
run('la2w30',lambda: beam.lookahead_path(lp,N,2,30))
run('la3w4',lambda: beam.lookahead_path(lp,N,3,4))
run('beam4m3',lambda: beam.beam_path(lp,N,4,3))
run('beam16m4',lambda: beam.beam_path(lp,N,16,4))
