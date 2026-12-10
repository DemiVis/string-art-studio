import os,sys,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lns import *
from common import OUT
name='astronaut'; setup=SETUPS['classic']; img=testset.load(name)
z=np.load(os.path.join(OUT,'X_percloop','classic_2000_astronaut.npz')); paths=[z['arr_0'].astype(np.int64)]
L=LNS(img,setup,paths)
import cProfile,pstats
L.move(*L.pick(40,'rand'))
cProfile.run("for _ in range(6): L.move(*L.pick(80,'rand'))",'/tmp/claude-0/s/237318087229/scratchpad/prof.out')
pstats.Stats('/tmp/claude-0/s/237318087229/scratchpad/prof.out').sort_stats('cumtime').print_stats(14)
