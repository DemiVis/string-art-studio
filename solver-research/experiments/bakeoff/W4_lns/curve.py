"""Quality vs time. usage: curve.py setup name budget seconds [mode]  (starts from the saved percloop result)"""
import os,sys,time,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lns import *
from common import OUT, score
sk,name,B,secs=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4])
sel='mix'; LV=[int(v) for v in sys.argv[5].split(',')] if len(sys.argv)>5 else [2]
setup=SETUPS[sk]; img=testset.load(name)
z=np.load(os.path.join(OUT,'E_twotone' if sk=='two-tone' else 'X_percloop',f'{sk}_{B}_{name}.npz'))
paths=[z[f'arr_{i}'].astype(np.int64) for i in range(len(z.files))]
L=LNS(img,setup,paths)
snaps=[]; st={}
cks=[c for c in (30,60,120,300,600) if c<=secs]
t0=time.perf_counter()
tr=[(0,L.cur)]
tries,acc,log=run_nodes(L,secs,2,tr,t0,sel,cks+[secs],snaps,st,levels=LV)
rows=[{'t':0,'est':tr[0][1],'dL_2m':score(paths,setup,name)['dL_2m']}]
for t,est,p in snaps:
    rows.append({'t':t,'est':est,'dL_2m':score(p,setup,name)['dL_2m']})
print(json.dumps({'setup':sk,'image':name,'budget':B,'levels':LV,'log':log,'cur':L.cur,'tries':tries,'acc':acc,'stats':st,'rows':rows}),flush=True)
