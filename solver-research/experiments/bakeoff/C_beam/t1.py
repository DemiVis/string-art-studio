import os,sys
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff/C_beam')
import numpy as np, beam, common
from common import *
img=testset.load('astronaut'); setup=SETUPS['classic']
g=solver.solve(img,setup,300,engine='model',stop=False).paths[0]
lp=common.problem(img,setup)
a=beam.lookahead_path(lp,300,2,8); b=beam.beam_path(lp,300,4,3)
print(g[:10],a[:10],b[:10], (g==a).mean(), (g==b).mean())
def merr(p):
    T=replay(lp,[p]); R=layers.composite(lp,T)[:,0]; return layers.model_error(lp,T)
print(merr(g),merr(a),merr(b))
