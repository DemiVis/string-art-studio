"""Research solver core: a physically-calibrated problem and several search
strategies over it.

Image formation (validated against the occlusion render in E01):
    T_p  = prod_e (1 - c_ep) ^ x_e           transmission of working pixel p
    R_p  = rho + (1 - rho) * T_p             linear reflectance
    c_ep = (thread_mm / pitch_mm) * wu_cov_ep * (len_e / major_axis_steps_e)
i.e. Wu coverage, corrected for chord angle, scaled to the real thread width.
Equivalently the optical density -ln T is *linear* in the chord counts x.

Objective: sum_p w_p * (G(T_p) - G(T*_p))^2 with G(t) = F(rho + (1-rho) t),
F one of 'lin' (linear light), 'lstar' (CIE L*, default) or 'srgb'.
G is tabulated (65k entries, linear interpolation) and each pixel's current
residual r_p = G(T_p) - f*_p is cached, so scoring a candidate chord costs
one table lookup per pixel.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numba as nb
import numpy as np

from . import physics
from .geometry import DEFAULT_OFFSET, ChordCache, edge_id, nail_gap, nail_xy01

SPACES = {'lin': 0, 'lstar': 1, 'srgb': 2}
NLUT = 1 << 16


def F_np(r, space):
    r = np.clip(np.asarray(r, np.float64), 0, None)
    if space == 'lin':
        return r
    if space == 'lstar':
        return physics.linear_to_lstar(r)
    return physics.linear_to_srgb(r)


@nb.njit(cache=True, inline='always')
def G(L, t):
    """Tabulated transfer: transmission t in [0, 1] -> objective space."""
    if t <= 0.0:
        return L[0]
    x = t * NLUT
    i = int(x)
    if i >= NLUT:
        return L[NLUT]
    f = x - i
    return L[i] + f * (L[i + 1] - L[i])


@dataclass
class Problem:
    """Everything a solver needs, at a working resolution `size`."""
    target_srgb: np.ndarray               # (size, size) sRGB grey in [0,1]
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
        # eval-grid convention: pixel p covers [p, p+1) * pitch, centre p + 0.5
        self.cache = ChordCache(self.nails, S, self.offset, self.angles,
                                xy_px=xy_mm / self.pitch - 0.5)
        cc = self.cache
        self.off, self.idx = cc.off, cc.idx
        a = self.alpha if self.alpha is not None else self.phys.thread_mm / self.pitch
        self.a = a
        ends = cc.ends
        major = np.maximum(np.abs(cc.px[ends[:, 0]] - cc.px[ends[:, 1]]),
                           np.abs(cc.py[ends[:, 0]] - cc.py[ends[:, 1]]))
        k = cc.len / np.maximum(major, 1.0) if self.len_correct else np.ones_like(cc.len)
        self.cov = _scaled_cov(cc.off, cc.cov, k.astype(np.float64), a)
        self.len_mm = cc.len.astype(np.float64) * self.pitch
        rho = self.phys.thread_refl
        rb = self.phys.board_refl
        self.rho = rho
        t = np.asarray(self.target_srgb, dtype=np.float64)
        R_t = physics.srgb_to_linear(t) if self.linear_target else t
        self.R_target = R_t.ravel().copy()
        tt = np.linspace(0, 1, NLUT + 1)
        self.lut = F_np(rb * tt + rho * (1 - tt), self.space)      # R = board*T + thread*(1-T)
        self.f_target = F_np(self.R_target, self.space)
        w = np.ones(S * S) if self.weights is None else np.asarray(self.weights, np.float64).ravel()
        c = (S - 1) / 2.0
        yy, xx = np.mgrid[0:S, 0:S]
        w = w * (((xx - c) ** 2 + (yy - c) ** 2) <= (S / 2.0) ** 2).ravel()
        self.w = np.ascontiguousarray(w, dtype=np.float64)
        self.allowed = _allowed_mask(ends, self.nails, self.min_gap)
        self.E = ends.shape[0]

    def state(self, x=None):
        T = np.ones(self.size * self.size)
        if x is not None:
            _apply_counts(T, np.asarray(x, np.int64), self.off, self.idx, self.cov)
        return State(T, _residual(T, self.lut, self.f_target), self)

    def edge(self, i, j):
        return edge_id(i, j, self.nails)


@dataclass
class State:
    T: np.ndarray
    r: np.ndarray
    pb: Problem

    def error(self):
        return float(np.sum(self.pb.w * self.r * self.r))

    def add(self, e, sign=1):
        pb = self.pb
        _apply(e, sign, pb.off, pb.idx, pb.cov, self.T, self.r, pb.lut, pb.f_target)

    def copy(self):
        return State(self.T.copy(), self.r.copy(), self.pb)


@nb.njit(cache=True)
def _residual(T, lut, ft):
    r = np.empty_like(T)
    for p in range(T.shape[0]):
        r[p] = G(lut, T[p]) - ft[p]
    return r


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


# ── per-chord gains (positive = error goes down) ─────────────────────────
@nb.njit(cache=True, inline='always')
def gain_add(e, off, idx, cov, T, r, w, lut, ft):
    g = 0.0
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        wq = w[q]
        if wq == 0:
            continue
        d1 = G(lut, T[q] * (1.0 - cov[p])) - ft[q]
        g += wq * (r[q] * r[q] - d1 * d1)
    return g


@nb.njit(cache=True, inline='always')
def gain_remove(e, off, idx, cov, T, r, w, lut, ft):
    g = 0.0
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        wq = w[q]
        if wq == 0:
            continue
        d1 = G(lut, T[q] / (1.0 - cov[p])) - ft[q]
        g += wq * (r[q] * r[q] - d1 * d1)
    return g


@nb.njit(cache=True)
def _apply(e, sign, off, idx, cov, T, r, lut, ft):
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        if sign > 0:
            T[q] *= 1.0 - cov[p]
        else:
            T[q] /= 1.0 - cov[p]
        r[q] = G(lut, T[q]) - ft[q]


@nb.njit(cache=True, parallel=True)
def _all_add(off, idx, cov, T, r, w, lut, ft, ok):
    E = off.shape[0] - 1
    g = np.full(E, -np.inf)
    for e in nb.prange(E):
        if ok[e]:
            g[e] = gain_add(e, off, idx, cov, T, r, w, lut, ft)
    return g


@nb.njit(cache=True, parallel=True)
def _all_remove(off, idx, cov, T, r, w, lut, ft, x):
    E = off.shape[0] - 1
    g = np.full(E, -np.inf)
    for e in nb.prange(E):
        if x[e] > 0:
            g[e] = gain_remove(e, off, idx, cov, T, r, w, lut, ft)
    return g


def all_add_gains(st: State, ok=None):
    pb = st.pb
    return _all_add(pb.off, pb.idx, pb.cov, st.T, st.r, pb.w, pb.lut, pb.f_target,
                    pb.allowed if ok is None else ok)


def all_remove_gains(st: State, x):
    pb = st.pb
    return _all_remove(pb.off, pb.idx, pb.cov, st.T, st.r, pb.w, pb.lut, pb.f_target,
                       np.asarray(x, np.int64))


# ── strategy 1: greedy from the current nail (the app's search) ─────────
@nb.njit(cache=True)
def _greedy_path(off, idx, cov, T, r, w, lut, ft, n, start, lines, min_gap,
                 max_repeat, used):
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
            g = gain_add(e, off, idx, cov, T, r, w, lut, ft)
            if g > best:
                best = g
                bj = j
        if bj < 0:
            break
        e = edge_id(at, bj, n)
        _apply(e, 1, off, idx, cov, T, r, lut, ft)
        used[e] += 1
        k += 1
        path[k] = bj
        at = bj
    return path[:k + 1]


def greedy_path(pb: Problem, lines: int, start: int = 0, max_repeat: int = 1, st=None):
    """Lay chords one at a time from the current nail, each the largest error
    reduction available there; stop when none helps. Returns (path, state)."""
    st = pb.state() if st is None else st
    used = np.zeros(pb.E, np.int64)
    path = _greedy_path(pb.off, pb.idx, pb.cov, st.T, st.r, pb.w, pb.lut, pb.f_target,
                        pb.nails, start, lines, pb.min_gap, max_repeat, used)
    return np.asarray(path), st


def path_to_counts(path, n):
    x = np.zeros(n * (n - 1) // 2, np.int64)
    for a, b in zip(path[:-1], path[1:]):
        x[edge_id(int(a), int(b), n)] += 1
    return x


# ── strategy 2: unconstrained (lazy) greedy over every chord ────────────
@nb.njit(cache=True)
def _sift_down(hg, he, i, m):
    while True:
        lft = 2 * i + 1
        rgt = lft + 1
        b = i
        if lft < m and hg[lft] > hg[b]:
            b = lft
        if rgt < m and hg[rgt] > hg[b]:
            b = rgt
        if b == i:
            return
        hg[i], hg[b] = hg[b], hg[i]
        he[i], he[b] = he[b], he[i]
        i = b


@nb.njit(cache=True)
def _lazy_greedy(off, idx, cov, T, r, w, lut, ft, gains, budget, x, max_repeat):
    """CELF lazy greedy. `gains` are stale upper bounds on each chord's
    add-gain. Laying thread only darkens, so a chord's gain can only shrink
    as others are laid in the linear space; in L* this holds near the target
    and the procedure is a close heuristic elsewhere."""
    E = gains.shape[0]
    hg = np.empty(E)
    he = np.empty(E, np.int64)
    m = 0
    for e in range(E):
        if gains[e] > 0:
            hg[m] = gains[e]
            he[m] = e
            m += 1
    for i in range(m // 2 - 1, -1, -1):
        _sift_down(hg, he, i, m)
    added = 0
    evals = 0
    order = np.empty(budget, np.int64)
    while added < budget and m > 0:
        e = he[0]
        g = gain_add(e, off, idx, cov, T, r, w, lut, ft)
        evals += 1
        top2 = -np.inf
        if m > 1:
            top2 = hg[1]
        if m > 2 and hg[2] > top2:
            top2 = hg[2]
        if g <= 0:
            m -= 1
            hg[0] = hg[m]
            he[0] = he[m]
            _sift_down(hg, he, 0, m)
            continue
        if g >= top2:
            _apply(e, 1, off, idx, cov, T, r, lut, ft)
            x[e] += 1
            order[added] = e
            added += 1
            if x[e] >= max_repeat:
                m -= 1
                hg[0] = hg[m]
                he[0] = he[m]
                _sift_down(hg, he, 0, m)
                continue
            g = gain_add(e, off, idx, cov, T, r, w, lut, ft)
        hg[0] = g
        _sift_down(hg, he, 0, m)
    return order[:added], evals


def lazy_greedy(pb: Problem, budget: int, x0=None, st=None, max_repeat: int = 1):
    """Lay up to `budget` chords anywhere on the board, best first."""
    x = np.zeros(pb.E, np.int64) if x0 is None else np.asarray(x0, np.int64).copy()
    st = pb.state(x) if st is None else st
    g = all_add_gains(st)
    g[x >= max_repeat] = -np.inf
    order, evals = _lazy_greedy(pb.off, pb.idx, pb.cov, st.T, st.r, pb.w, pb.lut, pb.f_target,
                                g, budget, x, max_repeat)
    return x, st, order, evals


# ── strategy 3: local search over the chord multiset ────────────────────
@nb.njit(cache=True)
def _swap_pass(off, idx, cov, T, r, w, lut, ft, x, cand_add, cand_rem, max_repeat):
    """Lift each chord in cand_rem and lay the best of cand_add in its place
    (possibly itself). Exact per-pixel deltas. Returns accepted swaps."""
    acc = 0
    for rm in cand_rem:
        if x[rm] == 0:
            continue
        gr = gain_remove(rm, off, idx, cov, T, r, w, lut, ft)
        _apply(rm, -1, off, idx, cov, T, r, lut, ft)
        best = -gr
        ba = rm
        for a in cand_add:
            if a == rm or x[a] >= max_repeat:
                continue
            g = gain_add(a, off, idx, cov, T, r, w, lut, ft)
            if g > best + 1e-12:
                best = g
                ba = a
        _apply(ba, 1, off, idx, cov, T, r, lut, ft)
        if ba != rm:
            x[rm] -= 1
            x[ba] += 1
            acc += 1
    return acc


def local_search(pb: Problem, x, st: State, rounds: int = 3, n_add: int = 400,
                 max_repeat: int = 1, prune: bool = True, verbose=False):
    """Swap refinement at fixed line count, optionally after pruning chords
    whose removal lowers the error (which lowers the count)."""
    hist = []
    for it in range(rounds):
        if prune:
            gr = all_remove_gains(st, x)
            for e in np.nonzero(gr > 0)[0]:
                if gain_remove(e, pb.off, pb.idx, pb.cov, st.T, st.r, pb.w, pb.lut, pb.f_target) > 0:
                    st.add(e, -1)
                    x[e] -= 1
        ga = all_add_gains(st)
        ga[x >= max_repeat] = -np.inf
        cand_add = np.argsort(-ga)[:n_add].astype(np.int64)
        gr = all_remove_gains(st, x)
        laid = np.nonzero(x > 0)[0]
        cand_rem = laid[np.argsort(-gr[laid])].astype(np.int64)
        acc = _swap_pass(pb.off, pb.idx, pb.cov, st.T, st.r, pb.w, pb.lut, pb.f_target, x,
                         cand_add, cand_rem, max_repeat)
        err = st.error()
        hist.append((int(x.sum()), acc, err))
        if verbose:
            print(f'  round {it}: lines={x.sum()} swaps={acc} err={err:.2f}', flush=True)
        if acc == 0:
            break
    return x, st, hist


# ── routing: chord multiset -> one continuous thread ────────────────────
def route(pb: Problem, x, st: State | None = None, start: int | None = None,
          allow_remove: bool = True):
    """Make the chord multigraph traversable by one thread (connected, at most
    two odd-degree nails) with the least harmful changes, then walk it with
    Hierholzer's algorithm.

    Parity repair pairs odd nails by a max-weight matching whose cost for a
    pair (u, v) is the cheaper of laying chord (u, v) or (if allowed and
    present) lifting one. Returns (path, x_final, state, n_changed)."""
    import networkx as nx
    n = pb.nails
    x = np.asarray(x, np.int64).copy()
    st = pb.state(x) if st is None else st
    ends = pb.cache.ends
    deg = np.zeros(n, np.int64)
    np.add.at(deg, ends[:, 0], x)
    np.add.at(deg, ends[:, 1], x)
    odd = np.nonzero(deg % 2)[0]
    changed = 0
    if len(odd) > 2:
        ga = all_add_gains(st)
        gr = all_remove_gains(st, x)
        Gm = nx.Graph()
        big = 1e6
        for ii, u in enumerate(odd):
            for v in odd[ii + 1:]:
                e = edge_id(int(u), int(v), n)
                opts = []
                if pb.allowed[e]:
                    opts.append((-ga[e], 1))
                if allow_remove and x[e] > 0:
                    opts.append((-gr[e], -1))
                if opts:
                    c, s = min(opts)
                    Gm.add_edge(int(u), int(v), weight=big - c, sign=s, e=e)
        M = nx.max_weight_matching(Gm, maxcardinality=True)
        if 2 * len(M) < len(odd):
            raise RuntimeError('parity repair could not pair every odd nail')
        pairs = sorted(((big - Gm[u][v]['weight'], u, v) for u, v in M), reverse=True)
        for _, u, v in pairs[1:]:      # the costliest pair stays odd: the trail's two ends
            d = Gm[u][v]
            st.add(d['e'], d['sign'])
            x[d['e']] += d['sign']
            changed += 1
    MG = nx.MultiGraph()
    for e in np.nonzero(x)[0]:
        for _ in range(int(x[e])):
            MG.add_edge(int(ends[e, 0]), int(ends[e, 1]))
    if nx.number_connected_components(MG) > 1:
        raise RuntimeError('chord graph is not connected')
    odd_now = [v for v in MG.nodes if MG.degree(v) % 2]
    src = odd_now[0] if odd_now else (start if start in MG.nodes else next(iter(MG.nodes)))
    trail = list(nx.eulerian_path(MG, source=src))
    path = np.array([trail[0][0]] + [b for _, b in trail], dtype=np.int32)
    return path, x, st, changed
