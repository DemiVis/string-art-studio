import sys
sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff')
import numpy as np
from A_perceptual import pgreedy as P
import common
from sart import testset
setup = common.SETUPS['classic']
img = testset.load('astronaut')
lp = common.problem(img, setup)
f = P.Field(lp); o=f.obj
c1 = P.calibrate_c1(lp,f)
S2=lp.size**2
R = np.full(S2, float(lp.board[0])); T=np.ones(S2)
dscale=float(lp.threads[0,0]-lp.board[0])
g,w2=f.gw(R)
print('err0', o.error(R), 'sum|g|', np.abs(g).mean(), 'w2', w2.mean(), 'dscale', dscale)
rng=np.random.default_rng(1)
for _ in range(8):
    a=int(rng.integers(240)); b=int(rng.integers(240))
    if P.nail_gap(a,b,240)<8: continue
    e=P.edge_id(a,b,240); sl=slice(lp.off[e],lp.off[e+1])
    d=np.zeros(S2); d[lp.idx[sl]]=dscale*T[lp.idx[sl]]*lp.cov[sl]
    first=-(g*d).sum(); sec=c1*(w2*d*d).sum()
    exact=o.error(R)-o.error(R+d)
    print(a,b, 'first %.4f second %.4f pred %.4f exact %.4f'%(first,sec,first-sec,exact))
