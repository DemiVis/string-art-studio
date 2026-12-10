"""Colour joint greedy, same objective and result as sart.layers._joint_greedy
(CIELAB/100 squared error, per-layer continuous threads, best chord of any
layer each step) but incremental: the composite, the per-pixel error and each
layer's slope dR/dT_k are kept up to date, so a candidate costs one Lab
conversion per pixel instead of 2K."""
import os, sys
import numba as nb
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from sart import layers
from sart.layers import to_percept
from sart.geometry import edge_id, nail_gap


@nb.njit(cache=True)
def _slopes_at(q, T, threads, board, B, Rc):
    """Rebuild composite Rc[q,:] and B[q,k,:] = dR/dT_k (R = A + B T_k)."""
    K = T.shape[0]
    for c in range(3):
        below = board[c]
        for k in range(K):
            B[q, k, c] = 0.0
            # below-layer colour for k
            B[q, k, c] = below
            t = T[k, q]
            below = below * t + threads[k, c] * (1.0 - t)
        Rc[q, c] = below
    for c in range(3):
        above = 1.0
        for k in range(K - 1, -1, -1):
            B[q, k, c] = above * (B[q, k, c] - threads[k, c])
            above *= T[k, q]


@nb.njit(cache=True)
def _pq(Rc3, ft, q, buf, d0, d1, d2):
    buf3 = buf
    r = Rc3[0] + d0
    g = Rc3[1] + d1
    b = Rc3[2] + d2
    R = np.empty(3)
    R[0] = r; R[1] = g; R[2] = b
    to_percept(R, 3, buf3)
    a = buf3[0] - ft[q, 0]
    bb = buf3[1] - ft[q, 1]
    c = buf3[2] - ft[q, 2]
    return a * a + bb * bb + c * c


@nb.njit(cache=True)
def _gain(e, k, off, idx, cov, T, Rc, B, ec, ft, w, buf):
    g = 0.0
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        if w[q] == 0:
            continue
        f = -T[k, q] * cov[p]
        e1 = _pq(Rc[q], ft, q, buf, B[q, k, 0] * f, B[q, k, 1] * f, B[q, k, 2] * f)
        g += w[q] * (ec[q] - e1)
    return g


@nb.njit(cache=True)
def _greedy(off, idx, cov, T, threads, board, ft, w, n, starts, budgets, min_gap, cap):
    K = T.shape[0]
    S2 = T.shape[1]
    Rc = np.empty((S2, 3))
    B = np.empty((S2, K, 3))
    ec = np.empty(S2)
    buf = np.empty(3)
    for q in range(S2):
        _slopes_at(q, T, threads, board, B, Rc)
        ec[q] = _pq(Rc[q], ft, q, buf, 0.0, 0.0, 0.0)
    width = min(budgets.max(), cap) + 1
    paths = np.full((K, width), -1, np.int32)
    lens = np.ones(K, np.int64)
    at = starts.copy()
    for k in range(K):
        paths[k, 0] = starts[k]
    used = np.zeros((K, off.shape[0] - 1), np.uint8)
    who = np.empty(cap, np.int8)
    gains = np.empty(cap)
    placed = 0
    while placed < cap:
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
                g = _gain(e, k, off, idx, cov, T, Rc, B, ec, ft, w, buf)
                if g > best:
                    best = g
                    bk = k
                    bj = j
        if bk < 0:
            break
        e = edge_id(at[bk], bj, n)
        for p in range(off[e], off[e + 1]):
            q = idx[p]
            T[bk, q] *= 1.0 - cov[p]
            _slopes_at(q, T, threads, board, B, Rc)
            ec[q] = _pq(Rc[q], ft, q, buf, 0.0, 0.0, 0.0)
        used[bk, e] = 1
        paths[bk, lens[bk]] = bj
        lens[bk] += 1
        at[bk] = bj
        who[placed] = bk
        gains[placed] = best
        placed += 1
    return paths, lens, who[:placed], gains[:placed]


def joint_greedy(lp: layers.LayerProblem, budgets, total, starts=None):
    T = lp.new_T()
    budgets = np.asarray(budgets, np.int64)
    if starts is None:
        ends = lp.cache.ends.astype(np.int64)
        starts = layers._best_starts(lp.off, lp.idx, lp.cov, T, lp.threads, lp.board, lp.C,
                                     lp.f_target, lp.w, ends, lp.allowed, layers.lstar_lut())
    err0 = layers.model_error(lp, T)
    paths, lens, who, gains = _greedy(lp.off, lp.idx, lp.cov, T, lp.threads, lp.board, lp.f_target,
                                      lp.w, lp.nails, np.asarray(starts, np.int64), budgets,
                                      lp.min_gap, int(total))
    return layers.LayerSolve([paths[k, :lens[k]].copy() for k in range(lp.K)], T,
                             who.astype(np.int64), gains, err0)
