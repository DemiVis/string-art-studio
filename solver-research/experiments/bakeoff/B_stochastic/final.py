import sys
sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff')
sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff/B_stochastic')
from common import *
import methods
if __name__ == '__main__':
    rows = run_method(methods.sa_desc_30, 'B_sa_desc', FULL, (1000, 2000, 4000), 'classic', jobs=2)
    print(compare(rows))
