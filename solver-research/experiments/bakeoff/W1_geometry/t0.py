import sys,os,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from geo import *
import json
name=sys.argv[1] if len(sys.argv)>1 else 'astronaut'
setup=SETUPS['classic']
img=testset.load(name)
lay=Layout('rim240')
print(lay.describe(), lay.build_s)
lp=make_problem(img,setup,lay)
t=time.perf_counter()
paths,_=greedy(lp,2000)
print('greedy',time.perf_counter()-t)
p2=stop(lp,paths)
print(len(paths[0]),len(p2[0]))
t=time.perf_counter()
print(score(p2,lay,setup,name), time.perf_counter()-t)
base=[r for r in common.baselines('classic') if r['method']=='greedy_stop' and r['budget']==2000 and r['image']==name][0]
print({k:base[k] for k in ('dL_2m','dL_1m','ms_ssim_2m','chords')})
