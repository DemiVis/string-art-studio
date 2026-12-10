import sys,os,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from geo import *
import clg_xy
setup=SETUPS['classic']; name='astronaut'; img=testset.load(name)
lay=Layout('x',rim=240,rings=((60,0.5),))
t=time.perf_counter()
paths,order,curve=clg_xy.solve(img,setup,400,lay,mode='perc',g_every=4,stop=True)
print(time.perf_counter()-t, curve[:4], curve[-1])
