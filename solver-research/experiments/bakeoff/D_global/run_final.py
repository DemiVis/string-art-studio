import sys
sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff/D_global'); sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff')
import common, solvers
fn, tag = sys.argv[1], sys.argv[2]
rows = common.run_method(getattr(solvers, fn), tag, common.FULL, (1000, 2000, 4000), 'classic', jobs=2)
print(common.compare(rows))
