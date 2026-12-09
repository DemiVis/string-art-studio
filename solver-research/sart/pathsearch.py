"""Local search that keeps the single-thread structure.

Move: replace interior nail p_t by v. Chords (p_{t-1}, p_t), (p_t, p_{t+1})
are lifted and (p_{t-1}, v), (v, p_{t+1}) laid. The thread stays one
continuous path and the line count is unchanged. Endpoint nails get the
one-chord version of the same move.

Candidates v are ranked by the sum of the two chords' individual gains on
the board with the old chords lifted, then the top few are re-scored
exactly (first chord laid before scoring the second) and the best move is
kept only if it lowers the error.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from .core import Problem, State, _apply, gain_add, gain_remove
from .geometry import edge_id, nail_gap


@nb.njit(cache=True)
def _sweep(path, off, idx, cov, T, r, w, lut, ft, n, min_gap, used, topk, order):
    K = path.shape[0] - 1
    acc = 0
    total = 0.0
    g1 = np.empty(n)
    for t in order:
        a = path[t - 1] if t > 0 else -1
        b = path[t + 1] if t < K else -1
        c = path[t]
        # lift the current chords
        base = 0.0
        if a >= 0:
            e = edge_id(a, c, n)
            base -= gain_remove(e, off, idx, cov, T, r, w, lut, ft)
            _apply(e, -1, off, idx, cov, T, r, lut, ft)
            used[e] -= 1
        if b >= 0:
            e = edge_id(c, b, n)
            base -= gain_remove(e, off, idx, cov, T, r, w, lut, ft)
            _apply(e, -1, off, idx, cov, T, r, lut, ft)
            used[e] -= 1
        # base = error change from lifting (positive = lifting made it worse);
        # putting c back restores it, i.e. a move to c has delta 0.
        for v in range(n):
            g1[v] = -np.inf
            if v == c or v == a or v == b:
                continue
            ok = not (a >= 0 and a == b)    # a -> v -> a would lay one chord twice
            s = 0.0
            if ok and a >= 0:
                if nail_gap(a, v, n) < min_gap:
                    ok = False
                else:
                    e = edge_id(a, v, n)
                    if used[e] > 0:
                        ok = False
                    else:
                        s += gain_add(e, off, idx, cov, T, r, w, lut, ft)
            if ok and b >= 0:
                if nail_gap(v, b, n) < min_gap:
                    ok = False
                else:
                    e = edge_id(v, b, n)
                    if used[e] > 0:
                        ok = False
                    else:
                        s += gain_add(e, off, idx, cov, T, r, w, lut, ft)
            if ok:
                g1[v] = s
        cand = np.argsort(-g1)[:topk]
        best_v = c
        best_gain = base       # gain of re-laying c's chords = undoing the lift
        for v in cand:
            if g1[v] == -np.inf or g1[v] <= best_gain:
                continue
            # exact: lay first chord, score second, undo
            s = 0.0
            if a >= 0:
                e1 = edge_id(a, v, n)
                s += gain_add(e1, off, idx, cov, T, r, w, lut, ft)
                _apply(e1, 1, off, idx, cov, T, r, lut, ft)
            if b >= 0:
                s += gain_add(edge_id(v, b, n), off, idx, cov, T, r, w, lut, ft)
            if a >= 0:
                _apply(edge_id(a, v, n), -1, off, idx, cov, T, r, lut, ft)
            if s > best_gain + 1e-12:
                best_gain = s
                best_v = v
        # lay the chosen chords
        if a >= 0:
            e = edge_id(a, best_v, n)
            _apply(e, 1, off, idx, cov, T, r, lut, ft)
            used[e] += 1
        if b >= 0:
            e = edge_id(best_v, b, n)
            _apply(e, 1, off, idx, cov, T, r, lut, ft)
            used[e] += 1
        if best_v != c:
            path[t] = best_v
            acc += 1
            total += best_gain - base
    return acc, total


def refine_path(pb: Problem, path, st: State | None = None, sweeps: int = 3, topk: int = 4,
                seed: int = 0, verbose=False):
    """Nail-substitution sweeps over the path (random order each sweep).
    Returns (path, state, history)."""
    path = np.asarray(path, np.int32).copy()
    n = pb.nails
    if st is None:
        from .core import path_to_counts
        st = pb.state(path_to_counts(path, n))
    used = np.zeros(pb.E, np.int64)
    for a, b in zip(path[:-1], path[1:]):
        used[edge_id(int(a), int(b), n)] += 1
    rng = np.random.default_rng(seed)
    hist = []
    for s in range(sweeps):
        order = rng.permutation(len(path)).astype(np.int64)
        acc, gain = _sweep(path, pb.off, pb.idx, pb.cov, st.T, st.r, pb.w, pb.lut, pb.f_target,
                           n, pb.min_gap, used, topk, order)
        hist.append((int(acc), float(gain), st.error()))
        if verbose:
            print(f'  sweep {s}: moves {acc} gain {gain:.2f} err {st.error():.2f}', flush=True)
        if acc == 0:
            break
    return path, st, hist
