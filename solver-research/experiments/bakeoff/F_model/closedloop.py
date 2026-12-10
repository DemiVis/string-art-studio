"""Family F: solvers that correct their own model while they solve.

The current solver (sart/layers.py, joint greedy) predicts each pixel from
an independent-overlap transmission model with Wu line coverage. That
model's per-pixel coverage scatters by ~0.03-0.04 against the real
render (E11), and late chords chase the scatter. Here:

  closed_loop   the same joint greedy, but every `block` chords its state
                (reflectance and transmission on the working grid) is
                replaced by the real piece (sart/occlusion.RealPiece), so
                its errors cannot accumulate; it keeps the prefix where the
                real piece, seen through the eye model, is best.
  options       exact coverage (Siddon ray lengths, siddon.py) instead of
                Wu; re-anchoring off (= greedy + real-piece stopping only).

Contract (experiments/bakeoff/common.py): fn(img, setup, lines) -> paths.
"""
from __future__ import annotations

import os
import sys

import numba as nb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, HERE)
from sart import layers, occlusion, perceptual, solver  # noqa: E402
from sart.geometry import edge_id, nail_gap  # noqa: E402
from sart.layers import _apply_grey, _gain_grey, _lut  # noqa: E402
from siddon import with_siddon  # noqa: E402


@nb.njit(cache=True)
def _steps(off, idx, cov, T, Rc, rc, threads, board, ft, w, n, at, used, paths, lens,
           budgets, min_gap, placed, stop_at, lut, who):
    """Run the joint greedy from `placed` up to `stop_at` placements.
    Returns (placed, finished): finished when no chord of any thread helps."""
    K = T.shape[0]
    while placed < stop_at:
        best = 0.0
        bk = -1
        bj = -1
        for k in range(K):
            if lens[k] - 1 >= budgets[k]:
                continue
            for j in range(n):
                if j == at[k] or nail_gap(at[k], j, n) < min_gap:
                    continue
                e = edge_id(at[k], j, n)
                if used[k, e]:
                    continue
                g = _gain_grey(e, k, off, idx, cov, T, Rc, rc, threads, board, ft, w, lut)
                if g > best:
                    best = g
                    bk = k
                    bj = j
        if bk < 0:
            return placed, True
        e = edge_id(at[bk], bj, n)
        _apply_grey(e, bk, off, idx, cov, T, Rc, rc, threads, board, ft, lut)
        used[bk, e] = 1
        paths[bk, lens[bk]] = bj
        lens[bk] += 1
        at[bk] = bj
        who[placed] = bk
        placed += 1
    return placed, False


@nb.njit(cache=True)
def _residual(Rc, ft, lut, rc):
    for q in range(Rc.shape[0]):
        rc[q] = _lut(lut, Rc[q]) - ft[q, 0]


def closed_loop_solve(img, setup, lines, block=100, siddon=False, reanchor=True, stop=True,
                      return_curve=False):
    lp = solver._problem(img, setup)
    if siddon:
        with_siddon(lp)
    K, S2 = lp.K, lp.size * lp.size
    lut = layers.lstar_lut()
    T = lp.new_T()
    Rc = np.empty(S2)
    rc = np.empty(S2)
    layers._composite_grey(T, lp.threads, lp.board, lp.f_target, lut, Rc, rc)
    ends = lp.cache.ends.astype(np.int64)
    starts = layers._best_starts_grey(lp.off, lp.idx, lp.cov, T, Rc, rc, lp.threads, lp.board,
                                      lp.f_target, lp.w, ends, lp.allowed, lut)
    budgets = np.full(K, lines, np.int64)
    width = lines + 1
    paths = np.full((K, width), -1, np.int32)
    lens = np.ones(K, np.int64)
    at = starts.astype(np.int64).copy()
    paths[:, 0] = at
    used = np.zeros((K, lp.off.shape[0] - 1), np.uint8)
    who = np.empty(lines, np.int8)
    obj = perceptual.Perceptual(lp)
    rp = occlusion.RealPiece(lp)
    drawn = np.ones(K, np.int64)          # path entries already rendered into rp
    placed = 0
    curve = [(0, obj.dL(rp.reflectance()))]
    while placed < lines:
        placed, done = _steps(lp.off, lp.idx, lp.cov, T, Rc, rc, lp.threads, lp.board,
                              lp.f_target, lp.w, lp.nails, at, used, paths, lens, budgets,
                              lp.min_gap, placed, min(placed + block, lines), lut, who)
        for k in range(K):
            if lens[k] > drawn[k]:
                rp.add_path(k, paths[k, drawn[k] - 1:lens[k]])
                drawn[k] = lens[k]
        R = rp.reflectance()
        curve.append((placed, obj.dL(R)))
        if reanchor:
            T[:] = rp.transmission()
            Rc[:] = R
            _residual(Rc, lp.f_target, lut, rc)
        if done:
            break
    out = [paths[k, :lens[k]].copy() for k in range(K)]
    order = who[:placed].astype(np.int64)
    if stop:
        m = min(curve, key=lambda c: c[1])[0]
        out = layers.prefix(out, order, m)
    return (out, curve) if return_curve else out


# ── contract entry points ────────────────────────────────────────────────
def f_closed_loop(img, setup, lines):
    return closed_loop_solve(img, setup, lines)


def f_closed_loop_siddon(img, setup, lines):
    return closed_loop_solve(img, setup, lines, siddon=True)


def f_siddon_stop(img, setup, lines):
    return closed_loop_solve(img, setup, lines, siddon=True, reanchor=False)
