"""Lookahead and beam search for the single-thread grey string-art solver.

Same model/objective as sart/layers.py (_gain_grey / _apply_grey); the
search over chord sequences is what differs.

  lookahead_solve(img, setup, lines, depth, widths)   k-step lookahead greedy
  beam_solve(img, setup, lines, B, m)                 beam search, ranked by model error
Both return plans as a list with one path (single thread only).
"""
from __future__ import annotations

import os
import sys

import numba as nb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import common  # noqa: E402
from common import geometry, layers, solver  # noqa: E402

_gain = layers._gain_grey
_apply = layers._apply_grey
edge_id = geometry.edge_id
nail_gap = geometry.nail_gap


@nb.njit(cache=True)
def _cands(at, n, min_gap, used, off, idx, cov, T, Rc, rc, threads, board, ft, w, lut, G, E, J):
    c = 0
    for j in range(n):
        if j == at or nail_gap(at, j, n) < min_gap:
            continue
        e = edge_id(at, j, n)
        if used[e]:
            continue
        G[c] = _gain(e, 0, off, idx, cov, T, Rc, rc, threads, board, ft, w, lut)
        E[c] = e
        J[c] = j
        c += 1
    return c


@nb.njit(cache=True)
def _value(d, top, at, n, min_gap, used, off, idx, cov, T, Rc, rc, threads, board, ft, w, lut,
           ms, G, E, J, SV, root):
    """Best total model-error drop over d further chords (top-ms[d] branching
    at every level above the last). At d == top, root[0] <- first nail of the best sequence."""
    c = _cands(at, n, min_gap, used, off, idx, cov, T, Rc, rc, threads, board, ft, w, lut,
               G[d], E[d], J[d])
    best = 0.0
    if d == 1:
        for i in range(c):
            if G[d, i] > best:
                best = G[d, i]
                if d == top:
                    root[0] = J[d, i]
        return best
    for _ in range(min(ms[d], c)):
        bi = -1
        bg = 0.0
        for i in range(c):
            if G[d, i] > bg:
                bg = G[d, i]
                bi = i
        if bi < 0:
            break
        G[d, bi] = -1e300
        e = E[d, bi]
        j = J[d, bi]
        s0 = off[e]
        L = off[e + 1] - s0
        for p in range(L):
            q = idx[s0 + p]
            SV[d, 0, p] = T[0, q]
            SV[d, 1, p] = Rc[q]
            SV[d, 2, p] = rc[q]
        _apply(e, 0, off, idx, cov, T, Rc, rc, threads, board, ft, lut)
        used[e] = 1
        v = bg + _value(d - 1, top, j, n, min_gap, used, off, idx, cov, T, Rc, rc, threads, board,
                        ft, w, lut, ms, G, E, J, SV, root)
        used[e] = 0
        for p in range(L):
            q = idx[s0 + p]
            T[0, q] = SV[d, 0, p]
            Rc[q] = SV[d, 1, p]
            rc[q] = SV[d, 2, p]
        if v > best:
            best = v
            if d == top:
                root[0] = j
    return best


@nb.njit(cache=True)
def _lookahead(off, idx, cov, T, threads, board, ft, w, n, start, min_gap, cap, lut, D, ms):
    S2 = T.shape[1]
    Rc = np.empty(S2)
    rc = np.empty(S2)
    layers._composite_grey(T, threads, board, ft, lut, Rc, rc)
    maxlen = 0
    for e in range(off.shape[0] - 1):
        maxlen = max(maxlen, off[e + 1] - off[e])
    G = np.empty((D + 1, n))
    E = np.empty((D + 1, n), np.int64)
    J = np.empty((D + 1, n), np.int64)
    SV = np.empty((D + 1, 3, maxlen))
    used = np.zeros(off.shape[0] - 1, np.uint8)
    path = np.empty(cap + 1, np.int64)
    path[0] = start
    at = start
    placed = 0
    root = np.array([-1], np.int64)
    while placed < cap:
        d = min(D, cap - placed)
        root[0] = -1
        v = _value(d, d, at, n, min_gap, used, off, idx, cov, T, Rc, rc, threads, board, ft, w, lut,
                   ms, G, E, J, SV, root)
        if root[0] < 0 or v <= 0:
            break
        j = root[0]
        e = edge_id(at, j, n)
        _apply(e, 0, off, idx, cov, T, Rc, rc, threads, board, ft, lut)
        used[e] = 1
        placed += 1
        path[placed] = j
        at = j
    return path[:placed + 1]


def _start(lp, T):
    lut = layers.lstar_lut()
    Rc = np.empty(T.shape[1]); rc = np.empty(T.shape[1])
    layers._composite_grey(T, lp.threads, lp.board, lp.f_target, lut, Rc, rc)
    ends = lp.cache.ends.astype(np.int64)
    return int(layers._best_starts_grey(lp.off, lp.idx, lp.cov, T, Rc, rc, lp.threads, lp.board,
                                        lp.f_target, lp.w, ends, lp.allowed, lut)[0])


def lookahead_path(lp, lines, depth=2, width=8):
    """depth: look-ahead steps; width: branching at each level above the last."""
    T = lp.new_T()
    ms = np.full(depth + 2, width, np.int64)
    start = _start(lp, T)
    return _lookahead(lp.off, lp.idx, lp.cov, T, lp.threads, lp.board, lp.f_target, lp.w, lp.nails,
                      start, lp.min_gap, lines, layers.lstar_lut(), depth, ms)


# ── beam search ──────────────────────────────────────────────────────────
@nb.njit(cache=True)
def _topm(at, n, min_gap, used, off, idx, cov, T, Rc, rc, threads, board, ft, w, lut, m,
          G, E, J, og, oj):
    c = _cands(at, n, min_gap, used, off, idx, cov, T, Rc, rc, threads, board, ft, w, lut, G, E, J)
    k = 0
    for _ in range(min(m, c)):
        bi = -1
        bg = 0.0
        for i in range(c):
            if G[i] > bg:
                bg = G[i]
                bi = i
        if bi < 0:
            break
        G[bi] = -1e300
        og[k] = bg
        oj[k] = J[bi]
        k += 1
    return k


@nb.njit(cache=True)
def _apply_j(at, j, n, off, idx, cov, T, Rc, rc, threads, board, ft, lut, used):
    e = edge_id(at, j, n)
    _apply(e, 0, off, idx, cov, T, Rc, rc, threads, board, ft, lut)
    used[e] = 1


def beam_path(lp, lines, B=8, m=4, rank=None, rank_every=0):
    """Beam search on the model error. Every step each beam proposes its top-m
    chords; the B best distinct (chord-set, nail) states by cumulative model gain survive."""
    n, S2 = lp.nails, lp.size ** 2
    lut = layers.lstar_lut()
    E_ = lp.off.shape[0] - 1
    T0 = lp.new_T()
    start = _start(lp, T0)
    Bw = B
    B = 2 * B if rank_every else B          # capacity: checkpoints keep 2B children, then prune to Bw
    obj = common.perceptual.Perceptual(lp) if rank_every else None
    Ts = np.ones((B, 1, S2)); Rcs = np.empty((B, S2)); rcs = np.empty((B, S2))
    layers._composite_grey(T0, lp.threads, lp.board, lp.f_target, lut, Rcs[0], rcs[0])
    Rcs[:] = Rcs[0]; rcs[:] = rcs[0]
    used = np.zeros((B, E_), np.uint8)
    paths = np.full((B, lines + 1), -1, np.int32)
    paths[:, 0] = start
    at = np.full(B, start)
    cum = np.zeros(B)
    hsh = np.zeros(B, np.uint64)
    zob = np.random.default_rng(1).integers(1, 2 ** 63, size=E_, dtype=np.uint64)
    nb_ = 1
    active = [0]
    G = np.empty(n); Ec = np.empty(n, np.int64); Jc = np.empty(n, np.int64)
    og = np.empty(m); oj = np.empty(m, np.int64)
    placed = 0
    while placed < lines:
        cand = []   # (cum, parent, j, g)
        for b in active:
            k = _topm(at[b], n, lp.min_gap, used[b], lp.off, lp.idx, lp.cov, Ts[b], Rcs[b], rcs[b],
                      lp.threads, lp.board, lp.f_target, lp.w, lut, m, G, Ec, Jc, og, oj)
            for i in range(k):
                cand.append((cum[b] + og[i], b, int(oj[i]), og[i]))
        if not cand:
            break
        cand.sort(key=lambda t: -t[0])
        chosen, seen = [], set()
        for c in cand:
            _, b, j, g = c
            h = int(hsh[b] ^ zob[edge_id(at[b], j, n)]) * 1000003 + j
            if h in seen:
                continue
            seen.add(h)
            chosen.append(c)
            if len(chosen) == (B if (rank_every and (placed + 1) % rank_every == 0) else Bw):
                break
        # slot assignment: first child of a parent reuses its slot, others take freed slots
        by_parent = {}
        for c in chosen:
            by_parent.setdefault(c[1], []).append(c)
        free = [b for b in range(B) if b not in by_parent]
        plan = []   # (slot, parent, j)
        for b, cs in by_parent.items():
            plan.append((b, b, cs[0]))
            for c in cs[1:]:
                s = free.pop(0)
                plan.append((s, b, c))
        # copy parents' pre-apply state into the extra slots
        newpaths = {}
        for s, b, c in plan:
            if s != b:
                Ts[s] = Ts[b]; Rcs[s] = Rcs[b]; rcs[s] = rcs[b]; used[s] = used[b]
                paths[s, :placed + 1] = paths[b, :placed + 1]
        pre_at = at.copy(); pre_cum = cum.copy(); pre_h = hsh.copy()
        for s, b, c in plan:
            j = c[2]
            _apply_j(pre_at[b], j, n, lp.off, lp.idx, lp.cov, Ts[s], Rcs[s], rcs[s], lp.threads,
                     lp.board, lp.f_target, lut, used[s])
            paths[s, placed + 1] = j
            cum[s] = c[0]
            hsh[s] = pre_h[b] ^ zob[edge_id(pre_at[b], j, n)]
            at[s] = j
        nb_ = len(plan)
        active = [p_[0] for p_ in plan]
        placed += 1
        if rank_every and placed % rank_every == 0 and nb_ > Bw:
            slots = [s for s, _, _ in plan]
            errs = [obj.dL(Rcs[s]) for s in slots]
            keep = [slots[i] for i in np.argsort(errs)[:Bw]]
            for dst, src in enumerate(keep):
                pass
            # compact survivors into slots 0..Bw-1 (swap via temporary copies)
            tmp = [(Ts[s].copy(), Rcs[s].copy(), rcs[s].copy(), used[s].copy(), paths[s].copy(),
                    at[s], cum[s], hsh[s]) for s in keep]
            for dst, t in enumerate(tmp):
                Ts[dst], Rcs[dst], rcs[dst], used[dst], paths[dst], at[dst], cum[dst], hsh[dst] = t
            nb_ = Bw
            active = list(range(Bw))
    bi = max(active, key=lambda b: cum[b]) if not rank_every else min(active, key=lambda b: obj.dL(Rcs[b]))
    return paths[bi, :placed + 1].astype(np.int64)


def lookahead_solver(depth=2, width=8):
    def fn(img, setup, lines):
        lp = common.problem(img, setup)
        return [lookahead_path(lp, lines, depth, width)]
    return fn


def beam_solver(B=8, m=4, rank_every=0):
    def fn(img, setup, lines):
        lp = common.problem(img, setup)
        return [beam_path(lp, lines, B, m, rank_every=rank_every)]
    return fn
