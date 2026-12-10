import os, sys, time
sys.path.insert(0, '..'); sys.path.insert(0, '../../..')
import numpy as np
from sart import layers, physics
import colour_set
from baseline3 import hex_rgb
def lin(h): return physics.srgb_to_linear(np.array(hex_rgb(h)))
th = [lin(h) for h in ['#f5d90a','#00a0d2','#d0207e','#111111']]
S=150
phys = physics.Physical()
t=colour_set.frame('astronaut', S)
lp = layers.LayerProblem(t, th, np.ones(3), size=S, phys=phys)
t0=time.time(); r=layers.joint_greedy(lp,[1000]*4,total=1000); print(time.time()-t0, [len(p)-1 for p in r.paths])
