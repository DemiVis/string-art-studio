"""W4: percloop (eye-blurred real-state joint greedy + real stop), then ruin-and-recreate
descent on the real piece: single-node replacement screened by first-order gain, each candidate
accepted only if the real piece's eye-blurred error drops (lns.py).

    python W4_lns/solve.py two-tone 2000 4000     (from experiments/bakeoff/; sets 1 BLAS thread)
env: W4_SECONDS (LNS wall time per solve, default 120), W4_CACHE=1 start from the saved
percloop result (results/bakeoff/E_twotone or X_percloop) instead of re-solving it.
"""
import os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lns import *            # noqa  (sets single-threaded BLAS before numpy loads)
from common import OUT, FULL, compare, run_method

_spec = importlib.util.spec_from_file_location('E_final', os.path.join(HERE, '..', 'E_twotone', 'final.py'))
_E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_E)

SECONDS = float(os.environ.get('W4_SECONDS', 120))
CACHE = os.environ.get('W4_CACHE', '0') == '1'


def start_paths(img, setup, lines, name=None):
    if CACHE and name:
        d = 'E_twotone' if setup.name == 'two-tone' else 'X_percloop'
        f = os.path.join(OUT, d, f'{setup.name}_{lines}_{name}.npz')
        if os.path.exists(f):
            z = np.load(f)
            return [z[f'arr_{i}'].astype(np.int64) for i in range(len(z.files))]
    return _E.percloop(img, setup, lines)


def make_fn(seconds=None, topm=2, sel='mix', seed=0):
    def fn(img, setup, lines, name=None):
        paths = start_paths(img, setup, lines, name)
        lns = LNS(img, setup, paths, seed=seed)
        run_nodes(lns, SECONDS if seconds is None else seconds, topm, sel=sel)
        return [np.asarray(p, np.int64) for p in lns.paths]
    return fn


def _name_of(img):
    from common import testset
    for n in FULL:
        try:
            if np.array_equal(testset.load(n), img):
                return n
        except Exception:
            pass
    return None


_fn = make_fn()


def lns_nodes(img, setup, lines):
    """Contract entry: fn(img, setup, lines) -> paths."""
    return _fn(img, setup, lines, name=_name_of(img) if CACHE else None)


if __name__ == '__main__':
    sk = sys.argv[1]
    budgets = tuple(int(b) for b in sys.argv[2:]) or (2000, 4000)
    rows = run_method(lns_nodes, 'W4_lns', FULL, budgets, sk, jobs=1)
    print(compare(rows))
