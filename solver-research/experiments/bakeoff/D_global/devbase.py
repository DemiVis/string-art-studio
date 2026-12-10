import sys, json
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff')
from common import *
from sart import testset
import gl
out={}
setup=SETUPS['classic']
for n in DEV:
    img=testset.load(n)
    G=gl.Glob(img,setup)
    for b in (1000,2000):
        plan=solver.solve(img,setup,b,engine='model',stop=False)
        ks,ds=real_curve(img,setup,plan)
        out[f'{n}_{b}']={'greedy':float(ds[-1]),'stop':float(ds.min()),'stop_at':int(ks[ds.argmin()])}
        print(n,b,out[f'{n}_{b}'],flush=True)
json.dump(out,open('/tmp/claude-0/s/237318087229/scratchpad/devbase.json','w'))
