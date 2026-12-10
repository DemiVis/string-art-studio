"""Family F development run: closed-loop variants on the DEV images.

    python F_model/dev.py [budget,...]   (from experiments/bakeoff/)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from common import DEV, compare, run_method  # noqa: E402
import closedloop as F  # noqa: E402

budgets = tuple(int(b) for b in sys.argv[1].split(',')) if len(sys.argv) > 1 else (2000,)
rows = []
for fn, tag in ((F.f_closed_loop, 'F_closed_loop'), (F.f_closed_loop_siddon, 'F_closed_loop_siddon'),
                (F.f_siddon_stop, 'F_siddon_stop')):
    rows += run_method(fn, tag, DEV, budgets, 'classic', jobs=1)
print(compare(rows))
