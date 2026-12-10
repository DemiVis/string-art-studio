import sys
sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff')
import common
from A_perceptual import pgreedy as P
if __name__ == '__main__':
    rows = common.run_method(P.pgreedy_stop, 'A_pgreedy', common.FULL, (1000, 2000, 4000), 'classic', jobs=2)
    print(common.compare(rows))
