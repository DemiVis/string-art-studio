"""Family E's solver (eye-blurred gain on the real-piece state, real-piece
stop) on the black-on-white set-up, all images and budgets.

    python X_percloop_classic.py            (from experiments/bakeoff/)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'E_twotone'))
from common import BUDGETS, FULL, compare, run_method  # noqa: E402
import final as E  # noqa: E402

rows = run_method(E.percloop, 'X_percloop', FULL, BUDGETS, 'classic', jobs=1)
print(compare(rows))
