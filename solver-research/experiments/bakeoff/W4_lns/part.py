import os,sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from solve import *
rows=run_method(lns_nodes,'W4_lns',sys.argv[2].split(','),(2000,),sys.argv[1],jobs=1)
