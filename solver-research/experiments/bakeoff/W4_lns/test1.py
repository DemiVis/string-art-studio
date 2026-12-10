import os,sys,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lns import *
from common import OUT, score
name,sk,B=sys.argv[1],sys.argv[2],int(sys.argv[3]); secs=float(sys.argv[4])
setup=SETUPS[sk]; img=testset.load(name)
z=np.load(os.path.join(OUT,'E_twotone' if sk=='two-tone' else 'X_percloop',f'{sk}_{B}_{name}.npz'))
paths=[z[f'arr_{i}'].astype(np.int64) for i in range(len(z.files))]
print('start score',score(paths,setup,name)['dL_2m'],[len(p)-1 for p in paths])
t=time.perf_counter()
L=LNS(img,setup,paths); print('init',time.perf_counter()-t,L.cur)
tr=[]
np_,l,st=run(img,setup,paths,secs,trace=tr,verbose=True,mode=sys.argv[5] if len(sys.argv)>5 else 'mix')
for kk in sorted(st): print(kk, 'tries %d acc %d gain %.4f sec %.1f'%tuple(st[kk]))
print('est',tr[0][1],'->',tr[-1][1])
Rc=l.Rc.copy(); l.resync(); print('drift',np.abs(Rc-l.Rc).max(), l.obj.dL(l.Rc), l.cur)
print('end score',score(np_,setup,name)['dL_2m'])
