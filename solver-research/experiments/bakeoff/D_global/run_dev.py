import sys
sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff/D_global'); sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff')
import common, solvers
name = sys.argv[1]; budgets = tuple(int(b) for b in sys.argv[2].split(','))
rows = common.run_method(getattr(solvers, name), 'D_dev_' + name, common.DEV, budgets, 'classic', jobs=1)
print(common.compare(rows))
