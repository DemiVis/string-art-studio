import os, sys, time
sys.path.insert(0, '..'); sys.path.insert(0, '../../..')
import numpy as np
from sart import layers, physics
import colour_set, fastjoint
from baseline3 import hex_rgb
def lin(h): return physics.srgb_to_linear(np.array(hex_rgb(h)))
th = [lin(h) for h in ['#f5d90a','#00a0d2','#d0207e','#111111']]
S=150
t=colour_set.frame('astronaut', S)
lp = layers.LayerProblem(t, th, np.ones(3), size=S)
t0=time.time(); r=fastjoint.joint_greedy(lp,[200]*4,200); print('fast',time.time()-t0, [len(p)-1 for p in r.paths])
t0=time.time(); r2=fastjoint.joint_greedy(lp,[1000]*4,1000); print('fast1000',time.time()-t0, [len(p)-1 for p in r2.paths])
t0=time.time(); g=layers.joint_greedy(lp,[200]*4,total=200); print('gen',time.time()-t0)
print([np.array_equal(a,b) for a,b in zip(r.paths,g.paths)], np.abs(r.gains-g.gains).max(), (r.order!=g.order).sum())
