import os,sys,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lns import *
from common import OUT, score
name,sk,B=sys.argv[1],sys.argv[2],int(sys.argv[3]); secs=float(sys.argv[4]); topm=int(sys.argv[5])
setup=SETUPS[sk]; img=testset.load(name)
z=np.load(os.path.join(OUT,'E_twotone' if sk=='two-tone' else 'X_percloop',f'{sk}_{B}_{name}.npz'))
paths=[z[f'arr_{i}'].astype(np.int64) for i in range(len(z.files))]
print('start score',score(paths,setup,name)['dL_2m'])
L=LNS(img,setup,paths); print('init',L.cur)
tr=[(0,L.cur)]
t=time.perf_counter()
print(run_nodes(L,secs,topm,tr), time.perf_counter()-t)
print('est',L.cur,'trace',tr[::max(1,len(tr)//8)])
Rc=L.Rc.copy(); L.resync(); print('drift',np.abs(Rc-L.Rc).max())
print('end score',score([np.asarray(p) for p in L.paths],setup,name)['dL_2m'])
