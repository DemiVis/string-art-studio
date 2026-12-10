import os,sys,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lns import *
from common import OUT
name='astronaut'; setup=SETUPS['classic']; img=testset.load(name)
z=np.load(os.path.join(OUT,'X_percloop','classic_2000_astronaut.npz')); paths=[z['arr_0'].astype(np.int64)]
L=LNS(img,setup,paths)
def tm(f,n=20):
    t=time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter()-t)/n*1000
p=paths[0]
print('rm+add chord ms', tm(lambda:(L._rm(0,p[10],p[11]),L._add(0,p[10],p[11],[],[]))))
print('percept ms', tm(L.percept)); print('dL ms', tm(lambda:L.obj.dL(L.Rc)))
import scipy.fft as sf
o=L.obj; buf=np.full((500,500),0.5); mtf=o.mtf.astype(np.float32)
b32=buf.astype(np.float32)
print('scipy f32 blur ms', tm(lambda: sf.irfft2(sf.rfft2(b32,workers=1)*mtf,s=(500,500),workers=1)))
print('scipy f64 blur ms', tm(lambda: sf.irfft2(sf.rfft2(buf,workers=1)*o.mtf,s=(500,500),workers=1)))
print('blur ms', tm(lambda:o._blur(L.Rc,o.board)))
B=o._blur(L.Rc,o.board)
print('lstar ms', tm(lambda:physics.linear_to_lstar(B)))
print('dL ms', tm(lambda:L.obj.dL(L.Rc)))
print('view', tm(lambda:o.view(L.Rc)), 'resid', tm(lambda:o.residual(L.Rc)), 'err', tm(lambda:o.error(L.Rc)))
print(o.mask.dtype, o.t_view.dtype, L.Rc.dtype)
