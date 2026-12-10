"""Final entry: closed-loop perceptual joint greedy with real-piece stopping.
rerun: NUMBA_NUM_THREADS=1 python experiments/bakeoff/E_twotone/final.py [two-tone|two-tone-wk] [jobs]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clg import make_fn
from common import *

_f = make_fn(mode='perc', g_every=4, stop=True)


def percloop(img, setup, lines):
    return _f(img, setup, lines)

if __name__ == '__main__':
    sk = sys.argv[1] if len(sys.argv) > 1 else 'two-tone'
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    rows = run_method(percloop, 'E_twotone', FULL, (1000, 2000, 4000), sk, jobs=jobs)
    print(compare(rows))
