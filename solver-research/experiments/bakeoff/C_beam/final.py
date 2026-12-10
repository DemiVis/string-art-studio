import os, sys
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beam, common
from common import *

def beam4_stop(img, setup, lines):
    """Beam search (B=4, top-3 chords per beam, model ranking), then the shared real-piece stop."""
    p = beam.beam_path(common.problem(img, setup), lines, 4, 3)
    return stop_paths(img, setup, [p])

if __name__ == '__main__':
    rows = run_method(beam4_stop, 'C_beam4', FULL, (1000, 2000, 4000), 'classic', jobs=2)
    print(compare(rows))
