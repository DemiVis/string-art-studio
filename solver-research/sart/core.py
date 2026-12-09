"""Research solver core: a physically-calibrated problem and several search
strategies over it.

Image formation (validated against the occlusion render in E01):
    T_p  = prod_e (1 - c_ep) ^ x_e           transmission of working pixel p
    R_p  = rho + (1 - rho) * T_p             linear reflectance
    c_ep = (thread_mm / pitch_mm) * wu_cov_ep * (len_e / major_axis_steps_e)
i.e. Wu coverage, corrected for chord angle, scaled to the real thread width.
Equivalently the optical density -ln T is *linear* in the chord counts x.

Objective: sum_p w_p * (F(R_p) - F(R*_p))^2, with F one of
    'lin'   : linear light
    'lstar' : CIE L*  (perceptual lightness; default)
    'srgb'  : sRGB encoding
and R* the target's linear reflectance.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import numba as nb
import numpy as np

from . import physics
from .geometry import DEFAULT_OFFSET, ChordCache, edge_id, nail_gap, nail_xy01

SPACES = {'lin': 0, 'lstar': 1, 'srgb': 2}


@nb.njit(cache=True, inline='always')
def F(r, space):
    if space == 0:
        return r
    if r < 0.0:
        r = 0.0
    if space == 1:
        if r > 216.0 / 24389.0:
            return 1.16 * np.cbrt(r) - 0.16
        return (24389.0 / 27.0) * r / 100.0
    if r <= 0.0031308:
        return 12.92 * r
    return 1.055 * r ** (1.0 / 2.4) - 0.055


@dataclass
class Problem:
    """Everything a solver needs, at a working resolution `size`."""
    target_srgb: np.ndarray               # (size, size) sRGB grey in [0,1], board-masked
    nails: int = 240
    size: int = 500
    phys: physics.Physical = field(default_factory=physics.Physical)
    space: str = 'lstar'
    offset: float = DEFAULT_OFFSET
    angles: np.ndarray | None = None
    weights: np.ndarray | None = None     # optional per-pixel importance, (size, size)
    min_gap: int = 8
    linear_target: bool = True            # False reproduces the app's sRGB-as-coverage error
    len_correct: bool = True
    alpha: float | None = None            # override per-pass coverage (None = physical)

    def __post_init__(self):
        S = self.size
        self.pitch = self.phys.diameter_mm / S
        xy_mm = nail_xy01(self.nails, self.offset, self.angles) * self.phys.diameter_mm
        self.nail_mm = xy_mm
        self.cache = ChordCache(self.nails, S, self.offset, self.angles,
                                xy_px=xy_mm / self.pitch - 0.5)
        cc = self.cache
        a = self.alpha if self.alpha is not None else self.phys.thread_mm / self.pitch
        self.a = a
        ends = cc.ends
        major = np.maximum(np.abs(cc.px[ends[:, 0]] - cc.px[ends[:, 1]]),
                           np.abs(cc.py[ends[:, 0]] - cc.py[ends[:, 1]]))
        k = cc.len / np.maximum(major, 1.0) if self.len_correct else np.ones_like(cc.len)
        self.k = k.astype(np.float64)
        self.cov = _scaled_cov(cc.off, cc.cov, self.k, a)        # float32 coverage per entry
        self.len_mm = cc.len.astype(np.float64) * self.pitch
        rho = self.phys.thread_refl
        self.rho = rho
        t = np.asarray(self.target_srgb, dtype=np.float64)
        Rt = physics.srgb_to_linear(t) if self.linear_target else t
        self.R_target = Rt.ravel().copy()
        sp = SPACES[self.space]
        self.sp = sp
        self.f_target = np.array([_Fv(v, sp) for v in self.R_target]) if False else _F_arr(self.R_target, sp)
        w = np.ones(S * S) if self.weights is None else np.asarray(self.weights, np.float64).ravel()
        # pixels outside the board circle carry no weight
        c = (S - 1) / 2.0
        yy, xx = np.mgrid[0:S, 0:S]
        w = w * (((xx - c) ** 2 + (yy - c) ** 2) <= c * c).ravel()
        self.w = np.ascontiguousarray(w)
        self.allowed = _allowed_mask(cc.ends, self.nails, self.min_gap)

    # ── state helpers ────────────────────────────────────────────────
    def empty_T(self):
        return np.ones(self.size * self.size)

    def T_of(self, x):
        T = self.empty_T()
        _apply_counts(T, x.astype(np.int64), self.cache.off, self.cache.idx, self.cov)
        return T

    def error(self, T):
        return _error(T, self.f_target, self.w, self.rho, self.sp)

    def edge(self, i, j):
        return edge_id(i, j, self.nails)


@nb.njit(cache=True)
def _F_arr(R, sp):
    out = np.empty_like(R)
    for i in range(R.shape[0]):
        out[i] = F(R[i], sp)
    return out


def _Fv(v, sp):  # pragma: no cover - kept for readability of the formula
    return F(v, sp)


@nb.njit(cache=True)
def _scaled_cov(off, cov, k, a):
    out = np.empty(cov.shape[0], np.float32)
    for e in range(off.shape[0] - 1):
        s = a * k[e] / 255.0
        for p in range(off[e], off[e + 1]):
            c = cov[p] * s
            out[p] = c if c < 0.999 else 0.999
    return out


@nb.njit(cache=True)
def _allowed_mask(ends, n, min_gap):
    m = np.zeros(ends.shape[0], np.bool_)
    for e in range(ends.shape[0]):
        m[e] = nail_gap(ends[e, 0], ends[e, 1], n) >= min_gap
    return m


@nb.njit(cache=True)
def _apply_counts(T, x, off, idx, cov):
    for e in range(x.shape[0]):
        if x[e] == 0:
            continue
        for p in range(off[e], off[e + 1]):
            T[idx[p]] *= (1.0 - cov[p]) ** x[e]


@nb.njit(cache=True)
def _error(T, ft, w, rho, sp):
    s = 0.0
    for p in range(T.shape[0]):
        if w[p] == 0:
            continue
        d = F(rho + (1 - rho) * T[p], sp) - ft[p]
        s += w[p] * d * d
    return s


# ── per-chord gains ──────────────────────────────────────────────────────
@nb.njit(cache=True, inline='always')
def _gain_add(e, off, idx, cov, T, ft, w, rho, sp):
    """Error reduction from laying chord e once more (positive = better)."""
    g = 0.0
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        wq = w[q]
        if wq == 0:
            continue
        t = T[q]
        d0 = F(rho + (1 - rho) * t, sp) - ft[q]
        d1 = F(rho + (1 - rho) * t * (1.0 - cov[p]), sp) - ft[q]
        g += wq * (d0 * d0 - d1 * d1)
    return g


@nb.njit(cache=True, inline='always')
def _gain_remove(e, off, idx, cov, T, ft, w, rho, sp):
    g = 0.0
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        wq = w[q]
        if wq == 0:
            continue
        t = T[q]
        d0 = F(rho + (1 - rho) * t, sp) - ft[q]
        d1 = F(rho + (1 - rho) * t / (1.0 - cov[p]), sp) - ft[q]
        g += wq * (d0 * d0 - d1 * d1)
    return g


@nb.njit(cache=True)
def _apply(e, sign, off, idx, cov, T):
    for p in range(off[e], off[e + 1]):
        if sign > 0:
            T[idx[p]] *= 1.0 - cov[p]
        else:
            T[idx[p]] /= 1.0 - cov[p]


@nb.njit(cache=True, parallel=True)
def all_add_gains(off, idx, cov, T, ft, w, rho, sp, allowed):
    E = off.shape[0] - 1
    g = np.full(E, -np.inf)
    for e in nb.prange(E):
        if allowed[e]:
            g[e] = _gain_add(e, off, idx, cov, T, ft, w, rho, sp)
    return g


@nb.njit(cache=True, parallel=True)
def all_remove_gains(off, idx, cov, T, ft, w, rho, sp, x):
    E = off.shape[0] - 1
    g = np.full(E, -np.inf)
    for e in nb.prange(E):
        if x[e] > 0:
            g[e] = _gain_remove(e, off, idx, cov, T, ft, w, rho, sp)
    return g


# ── strategy 1: greedy from the current nail (the app's search) ─────────
@nb.njit(cache=True)
def _greedy_path(off, idx, cov, T, ft, w, rho, sp, n, start, lines, min_gap,
                 max_repeat, reuse, used):
    path = np.empty(lines + 1, np.int32)
    path[0] = start
    at = start
    k = 0
    for _ in range(lines):
        best = 0.0
        bj = -1
        for j in range(n):
            if j == at or nail_gap(at, j, n) < min_gap:
                continue
            e = edge_id(at, j, n)
            if used[e] >= max_repeat:
                continue
            g = _gain_add(e, off, idx, cov, T, ft, w, rho, sp)
            if g <= 0:
                continue
            g = g / (1.0 + reuse * used[e])
            if g > best:
                best = g
                bj = j
        if bj < 0:
            break
        e = edge_id(at, bj, n)
        _apply(e, 1, off, idx, cov, T)
        used[e] += 1
        k += 1
        path[k] = bj
        at = bj
    return path[:k + 1]


def greedy_path(pb: Problem, lines: int, start: int = 0, max_repeat: int = 1,
                reuse: float = 0.0):
    T = pb.empty_T()
    used = np.zeros(pb.cache.off.shape[0] - 1, np.int64)
    path = _greedy_path(pb.cache.off, pb.cache.idx, pb.cov, T, pb.f_target, pb.w, pb.rho,
                        pb.sp, pb.nails, start, lines, pb.min_gap, max_repeat, reuse, used)
    return np.asarray(path), T


def path_to_counts(path, n):
    E = n * (n - 1) // 2
    x = np.zeros(E, np.int64)
    for a, b in zip(path[:-1], path[1:]):
        x[edge_id(int(a), int(b), n)] += 1
    return x


# ── strategy 2: unconstrained (lazy) greedy over every chord ────────────
@nb.njit(cache=True)
def _lazy_greedy(off, idx, cov, T, ft, w, rho, sp, gains, budget, x, max_repeat):
    """CELF lazy greedy. gains: initial add-gains (stale upper bounds).
    Exact when gains only shrink as thread is added, which holds for dark
    thread on a light board in the linear and L* spaces near the target;
    otherwise a close heuristic."""
    E = gains.shape[0]
    # binary max-heap of (gain, e)
    hg = np.empty(E)
    he = np.empty(E, np.int64)
    m = 0
    for e in range(E):
        if gains[e] > 0:
            hg[m] = gains[e]
            he[m] = e
            m += 1
    # heapify
    for i in range(m // 2 - 1, -1, -1):
        _sift_down(hg, he, i, m)
    added = 0
    evals = 0
    order = np.empty(budget, np.int64)
    while added < budget and m > 0:
        e = he[0]
        g = _gain_add(e, off, idx, cov, T, ft, w, rho, sp)
        evals += 1
        if g <= 0:
            # drop it
            m -= 1
            hg[0] = hg[m]
            he[0] = he[m]
            _sift_down(hg, he, 0, m)
            continue
        if m == 1 or g >= _top2(hg, m):
            _apply(e, 1, off, idx, cov, T)
            x[e] += 1
            order[added] = e
            added += 1
            if x[e] >= max_repeat:
                m -= 1
                hg[0] = hg[m]
                he[0] = he[m]
                _sift_down(hg, he, 0, m)
                continue
            g = _gain_add(e, off, idx, cov, T, ft, w, rho, sp)
            evals += 1
        hg[0] = g
        _sift_down(hg, he, 0, m)
    return order[:added], evals


@nb.njit(cache=True, inline='always')
def _top2(hg, m):
    if m == 2:
        return hg[1]
    return hg[1] if hg[1] > hg[2] else hg[2]


@nb.njit(cache=True)
def _sift_down(hg, he, i, m):
    while True:
        l = 2 * i + 1
        r = l + 1
        b = i
        if l < m and hg[l] > hg[b]:
            b = l
        if r < m and hg[r] > hg[b]:
            b = r
        if b == i:
            return
        hg[i], hg[b] = hg[b], hg[i]
        he[i], he[b] = he[b], he[i]
        i = b


def lazy_greedy(pb: Problem, budget: int, x0=None, T0=None, max_repeat: int = 1):
    cc = pb.cache
    x = np.zeros(cc.off.shape[0] - 1, np.int64) if x0 is None else x0.copy()
    T = pb.T_of(x) if T0 is None else T0.copy()
    g = all_add_gains(cc.off, cc.idx, pb.cov, T, pb.f_target, pb.w, pb.rho, pb.sp, pb.allowed)
    g[x >= max_repeat] = -np.inf
    order, evals = _lazy_greedy(cc.off, cc.idx, pb.cov, T, pb.f_target, pb.w, pb.rho, pb.sp,
                                g, budget, x, max_repeat)
    return x, T, order, evals


# ── strategy 3: local search over the chord multiset ────────────────────
@nb.njit(cache=True)
def _swap_pass(off, idx, cov, T, ft, w, rho, sp, x, cand_add, cand_rem, max_repeat):
    """For each chord in cand_rem (currently laid), try removing it and adding
    the best chord from cand_add; keep the swap if it lowers the error.
    Exact per-pixel deltas. Returns the number of accepted swaps."""
    acc = 0
    for r in cand_rem:
        if x[r] == 0:
            continue
        gr = _gain_remove(r, off, idx, cov, T, ft, w, rho, sp)
        _apply(r, -1, off, idx, cov, T)
        best = -gr   # adding r back restores the error exactly
        ba = r
        for a in cand_add:
            if a == r or x[a] >= max_repeat:
                continue
            g = _gain_add(a, off, idx, cov, T, ft, w, rho, sp)
            if g > best + 1e-12:
                best = g
                ba = a
        _apply(ba, 1, off, idx, cov, T)
        if ba != r:
            x[r] -= 1
            x[ba] += 1
            acc += 1
    return acc


def local_search(pb: Problem, x, T, rounds: int = 3, n_add: int = 400, n_rem: int | None = None,
                 max_repeat: int = 1, prune: bool = True, verbose=False):
    """Swap-based refinement at a fixed line count (plus optional pruning of
    chords whose removal helps, which lowers the count)."""
    cc = pb.cache
    hist = []
    for it in range(rounds):
        if prune:
            gr = all_remove_gains(cc.off, cc.idx, pb.cov, T, pb.f_target, pb.w, pb.rho, pb.sp, x)
            for e in np.nonzero(gr > 0)[0]:
                if _gain_remove(e, cc.off, cc.idx, pb.cov, T, pb.f_target, pb.w, pb.rho, pb.sp) > 0:
                    _apply(e, -1, cc.off, cc.idx, pb.cov, T)
                    x[e] -= 1
        ga = all_add_gains(cc.off, cc.idx, pb.cov, T, pb.f_target, pb.w, pb.rho, pb.sp, pb.allowed)
        ga[x >= max_repeat] = -np.inf
        cand_add = np.argsort(-ga)[:n_add].astype(np.int64)
        gr = all_remove_gains(cc.off, cc.idx, pb.cov, T, pb.f_target, pb.w, pb.rho, pb.sp, x)
        laid = np.nonzero(x > 0)[0]
        cand_rem = laid[np.argsort(-gr[laid])]
        if n_rem:
            cand_rem = cand_rem[:n_rem]
        acc = _swap_pass(cc.off, cc.idx, pb.cov, T, pb.f_target, pb.w, pb.rho, pb.sp, x,
                         cand_add, cand_rem.astype(np.int64), max_repeat)
        err = pb.error(T)
        hist.append((int(x.sum()), acc, err))
        if verbose:
            print(f'  round {it}: lines={x.sum()} swaps={acc} err={err:.2f}', flush=True)
        if acc == 0:
            break
    return x, T, hist


# ── routing: chord multiset -> one continuous thread ────────────────────
def route(pb: Problem, x, T=None, start: int | None = None, repair: str = 'add'):
    """Make the chord multigraph traversable by one thread (connected, at
    most two odd-degree nails) with the least-harmful extra chords, then
    walk it with Hierholzer's algorithm. Returns (path, x_final, T_final, n_extra)."""
    import networkx as nx
    cc = pb.cache
    n = pb.nails
    x = x.copy()
    T = pb.T_of(x) if T is None else T.copy()
    ends = cc.ends
    deg = np.zeros(n, np.int64)
    np.add.at(deg, ends[:, 0], x)
    np.add.at(deg, ends[:, 1], x)
    odd = np.nonzero(deg % 2)[0]
    extra = 0
    if len(odd) > 2:
        # pairing cost = harm of laying chord (u, v) on the current image,
        # or the benefit of lifting an existing (u, v) chord, whichever is better
        ga = all_add_gains(cc.off, cc.idx, pb.cov, T, pb.f_target, pb.w, pb.rho, pb.sp, pb.allowed)
        gr = all_remove_gains(cc.off, cc.idx, pb.cov, T, pb.f_target, pb.w, pb.rho, pb.sp, x)
        G = nx.Graph()
        big = 1e9
        for ii, u in enumerate(odd):
            for v in odd[ii + 1:]:
                e = edge_id(int(u), int(v), n)
                opts = []
                if pb.allowed[e]:
                    opts.append((-ga[e], +1))
                if x[e] > 0 and repair != 'add':
                    opts.append((-gr[e], -1))
                if not opts:
                    continue
                c, s = min(opts)
                G.add_edge(int(u), int(v), weight=big - c, sign=s, e=e)
        # leave the two cheapest-to-keep odd nails unmatched: max weight matching
        # on all odd nails, then drop the worst pair
        M = nx.max_weight_matching(G, maxcardinality=True)
        pairs = sorted(((big - G[u][v]['weight'], u, v) for u, v in M), reverse=True)
        for c, u, v in pairs[1:]:          # keep the most harmful pair as the trail's ends
            d = G[u][v]
            e = d['e']
            _apply(e, d['sign'], cc.off, cc.idx, pb.cov, T)
            x[e] += d['sign']
            extra += d['sign']
        matched = {u for _, u, v in pairs} | {v for _, u, v in pairs}
        if len(matched) < len(odd):
            raise RuntimeError('parity repair could not pair every odd nail')
    # connectivity
    MG = nx.MultiGraph()
    for e in np.nonzero(x)[0]:
        for _ in range(int(x[e])):
            MG.add_edge(int(ends[e, 0]), int(ends[e, 1]))
    comps = list(nx.connected_components(MG))
    if len(comps) > 1:
        raise RuntimeError(f'chord graph has {len(comps)} components')
    odd_now = [v for v in MG.nodes if MG.degree(v) % 2]
    src = odd_now[0] if odd_now else (start if start in MG.nodes else next(iter(MG.nodes)))
    trail = list(nx.eulerian_path(MG, source=src))
    path = np.array([trail[0][0]] + [b for _, b in trail], dtype=np.int32)
    return path, x, T, extra
