"""Registered methods for the benchmark (see bench.py)."""
from __future__ import annotations

import time

import numpy as np

from . import baseline, core, testset
from .bench import method

BUDGET = 4000   # the app's default line count; every method gets at most this


def _base(alpha, lines=BUDGET):
    def run(image, phys):
        t = np.round(testset.frame(image, 500) * 255) / 255   # 8-bit canvas, as the app
        r = baseline.solve(t, baseline.BaselineConfig(alpha=alpha, lines=lines))
        return {'path': r.path, 'nails': 240, 'solve_s': r.solve_s, 'info': {'alpha': alpha}}
    return run


method('baseline')(_base(0.10))
# per-pass opacity matched to the simulated 0.2 mm thread on the app's 500 px grid
method('baseline_a167')(_base(0.2 / (600 / 499)))


def _problem(image, phys, size=500, **kw):
    return core.Problem(testset.frame(image, size), nails=kw.pop('nails', 240), size=size,
                        phys=phys, **kw)


def _greedy(lines=BUDGET, size=500, max_repeat=1, **kw):
    def run(image, phys):
        t0 = time.perf_counter()
        pb = _problem(image, phys, size=size, **kw)
        t1 = time.perf_counter()
        path, st = core.greedy_path(pb, lines, max_repeat=max_repeat)
        t2 = time.perf_counter()
        return {'path': path, 'nails': pb.nails, 'solve_s': t2 - t0,
                'info': {'setup_s': t1 - t0, 'search_s': t2 - t1, 'model_err': st.error()}}
    return run


# ablation ladder from the app's model to the physical one (all path-greedy)
method('g_app_model')(_greedy(space='lin', linear_target=False, len_correct=False, alpha=0.10, max_repeat=99))
method('g_phys_alpha')(_greedy(space='lin', linear_target=False, len_correct=False, max_repeat=99))
method('g_len')(_greedy(space='lin', linear_target=False, max_repeat=99))
method('g_lin_target')(_greedy(space='lin', max_repeat=99))
method('g_lstar')(_greedy(space='lstar', max_repeat=99))
method('greedy_phys')(_greedy(space='lstar', max_repeat=1))


def _global(budget=BUDGET - 60, ls_rounds=0, size=500, **kw):   # margin for parity chords
    def run(image, phys):
        t0 = time.perf_counter()
        pb = _problem(image, phys, size=size, **kw)
        x, st, order, evals = core.lazy_greedy(pb, budget)
        t1 = time.perf_counter()
        hist = []
        if ls_rounds:
            x, st, hist = core.local_search(pb, x, st, rounds=ls_rounds)
        t2 = time.perf_counter()
        path, x, st, changed = core.route(pb, x, st)
        t3 = time.perf_counter()
        return {'path': path, 'nails': pb.nails, 'solve_s': t3 - t0,
                'info': {'greedy_s': t1 - t0, 'ls_s': t2 - t1, 'route_s': t3 - t2,
                         'evals': int(evals), 'parity_changes': changed, 'ls': hist,
                         'model_err': st.error()}}
    return run


method('global_route')(_global())
method('global_ls_route')(_global(ls_rounds=3))
