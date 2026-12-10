"""Stochastic-search solvers honouring the bake-off contract fn(img, setup, lines) -> paths."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from common import solver, stop_paths  # noqa: E402
import sa  # noqa: E402


def make(secs, T0, T1, use_real=False, calibrated=True, start='stop', probs=(0.45, 0.10, 0.10, 0.35),
         lam=0.0, final_stop=True, seed=1, blur=True, cap=False, resync_s=6.0):
    def fn(img, setup, lines):
        plan = solver.solve(img, setup, lines, engine='model', stop=False)
        st = stop_paths(img, setup, plan.paths) if start == 'stop' else plan.paths
        p, _ = sa.anneal(img, setup, (len(st[0]) - 1) if cap else lines, secs, st[0], T0, T1, lam=lam, use_real=use_real,
                         calibrated=calibrated, blur=blur, probs=probs, seed=seed, resync_s=resync_s)
        paths = [p]
        return stop_paths(img, setup, paths) if final_stop else paths
    return fn


def sa_descent_60(img, setup, lines):      # T = 0: accept only improvements
    return make(60, 0.0, 0.0)(img, setup, lines)


def sa_low_60(img, setup, lines):          # small temperature, cooled
    return make(60, 0.004, 0.0003)(img, setup, lines)


def sa_desc_30(img, setup, lines):
    """Greedy -> stop at the real-piece best -> 30 s of annealing at T=0 (descent, 5 move types,
    eye-blurred objective, real per-chord coverage) -> stop again at the real-piece best."""
    return make(30, 0.0, 0.0)(img, setup, lines)
