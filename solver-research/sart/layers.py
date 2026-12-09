"""Several threads (layers) on one board, grey or colour.

Physical model, per pixel and channel, with layers built bottom (k=0) to top:
    R = Rb * prod_k T_k + sum_k rho_k * (1 - T_k) * prod_{j>k} T_j
Each layer's coverage is the union of its own threads (T_k = transmission
of layer k); a later layer hides what is under it. Layers are independent
in position, so this is also the expected union across layers.

Solver: joint greedy. Every layer is its own continuous thread with its own
current nail; each step lays the single best chord among all layers' next
moves (subject to each layer's line budget). Objective: squared error in
L* (grey) or CIELAB (colour, Delta E 1976) per working pixel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numba as nb
import numpy as np

from . import physics
from .geometry import (DEFAULT_OFFSET, allowed_mask, angle_factor, board_cache, edge_id,
                       nail_gap, scaled_cov)

# linear sRGB -> XYZ (D65), and the Lab reference white
M_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
WHITE = M_XYZ.sum(axis=1)


@nb.njit(cache=True, inline='always')
def _f_lab(t):
    if t > 216.0 / 24389.0:
        return np.cbrt(t)
    return (24389.0 / 27.0 * t + 16.0) / 116.0


@nb.njit(cache=True, inline='always')
def to_percept(R, C, out):
    """Linear reflectance (C channels) -> perceptual coords scaled to ~[0,1]
    per unit: grey -> L*/100; colour -> (L*, a*, b*)/100."""
    if C == 1:
        out[0] = 1.16 * _f_lab(max(R[0], 0.0)) - 0.16
        return
    r, g, b = max(R[0], 0.0), max(R[1], 0.0), max(R[2], 0.0)
    X = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.9504700   # = WHITE: RGB white -> a* = b* = 0
    Y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b)
    Z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.0888300
    fx, fy, fz = _f_lab(X), _f_lab(Y), _f_lab(Z)
    out[0] = 1.16 * fy - 0.16
    out[1] = 5.0 * (fx - fy)
    out[2] = 2.0 * (fy - fz)


def percept_np(R):
    """(..., C) linear -> (..., C) perceptual, vectorised."""
    R = np.clip(np.asarray(R, np.float64), 0, None)
    f = lambda t: np.where(t > 216 / 24389, np.cbrt(t), (24389 / 27 * t + 16) / 116)
    if R.shape[-1] == 1:
        return 1.16 * f(R) - 0.16
    XYZ = R @ M_XYZ.T / WHITE
    fx, fy, fz = f(XYZ[..., 0]), f(XYZ[..., 1]), f(XYZ[..., 2])
    return np.stack([1.16 * fy - 0.16, 5 * (fx - fy), 2 * (fy - fz)], axis=-1)


@dataclass
class LayerProblem:
    target_srgb: np.ndarray            # (S, S) grey or (S, S, 3) colour, sRGB
    threads: np.ndarray                # (K, C) linear reflectance of each layer's thread
    board: np.ndarray                  # (C,) linear reflectance of the board
    nails: int = 240
    size: int = 250
    phys: physics.Physical = field(default_factory=physics.Physical)
    offset: float = DEFAULT_OFFSET
    angles: np.ndarray | None = None
    min_gap: int = 8

    def __post_init__(self):
        S = self.size
        t = np.asarray(self.target_srgb, np.float64)
        if t.ndim == 2:
            t = t[..., None]
        self.C = t.shape[-1]
        self.threads = np.asarray(self.threads, np.float64).reshape(-1, self.C)
        self.board = np.asarray(self.board, np.float64).reshape(self.C)
        self.K = self.threads.shape[0]
        self.pitch = self.phys.diameter_mm / S
        cc, self.cov, self.allowed = _geometry(self.nails, S, self.phys.diameter_mm, self.offset,
                                               self.angles, self.phys.thread_mm, self.min_gap)
        self.cache = cc
        self.off, self.idx = cc.off, cc.idx
        self.E = cc.ends.shape[0]
        lin = physics.srgb_to_linear(t).reshape(S * S, self.C)
        self.f_target = np.ascontiguousarray(percept_np(lin).reshape(S * S, self.C))
        c = (S - 1) / 2.0
        yy, xx = np.mgrid[0:S, 0:S]
        self.w = (((xx - c) ** 2 + (yy - c) ** 2) <= (S / 2.0) ** 2).ravel().astype(np.float64)

    def new_T(self):
        return np.ones((self.K, self.size * self.size))


_GEOMETRY: dict = {}


def _geometry(nails, size, diameter_mm, offset, angles, thread_mm, min_gap):
    """Chord cache, physical coverage and nail-gap mask, memoised (one
    entry): set-ups that differ only in tones share them."""
    key = (nails, size, float(diameter_mm), float(offset),
           None if angles is None else np.asarray(angles, np.float64).tobytes(),
           float(thread_mm), int(min_gap))
    if key not in _GEOMETRY:
        _GEOMETRY.clear()
        cc = board_cache(nails, size, diameter_mm, offset, angles)
        cov = scaled_cov(cc.off, cc.cov, angle_factor(cc), thread_mm / (diameter_mm / size))
        _GEOMETRY[key] = (cc, cov, allowed_mask(cc.ends, nails, min_gap))
    return _GEOMETRY[key]


NLUT = 1 << 16
_LSTAR_LUT = None


def lstar_lut():
    """L*/100 tabulated over linear reflectance [0, 1] (grey fast path)."""
    global _LSTAR_LUT
    if _LSTAR_LUT is None:
        _LSTAR_LUT = physics.linear_to_lstar(np.linspace(0, 1, NLUT + 1))
    return _LSTAR_LUT


@nb.njit(cache=True, inline='always')
def _lut(lut, R):
    """Tabulated L*/100 at linear reflectance R (linear interpolation)."""
    x = R * NLUT
    i = int(x)
    if i >= NLUT:
        return lut[NLUT]
    if i < 0:
        return lut[0]
    return lut[i] + (x - i) * (lut[i + 1] - lut[i])


@nb.njit(cache=True, inline='always')
def _pix_err(T, q, kk, tk, threads, board, C, ft, buf, R, lut):
    """Perceptual squared error at pixel q with layer kk's transmission
    replaced by tk."""
    K = T.shape[0]
    if C == 1:
        acc = board[0]
        for k in range(K):
            t = tk if k == kk else T[k, q]
            acc = acc * t + threads[k, 0] * (1.0 - t)
        d = _lut(lut, acc) - ft[q, 0]
        return d * d
    for c in range(C):
        acc = board[c]
        for k in range(K):
            t = tk if k == kk else T[k, q]
            acc = acc * t + threads[k, c] * (1.0 - t)
        R[c] = acc
    to_percept(R, C, buf)
    s = 0.0
    for c in range(C):
        d = buf[c] - ft[q, c]
        s += d * d
    return s


@nb.njit(cache=True)
def _gain(e, kk, off, idx, cov, T, threads, board, C, ft, w, buf, R, lut):
    g = 0.0
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        if w[q] == 0:
            continue
        t = T[kk, q]
        g += w[q] * (_pix_err(T, q, kk, t, threads, board, C, ft, buf, R, lut)
                     - _pix_err(T, q, kk, t * (1.0 - cov[p]), threads, board, C, ft, buf, R, lut))
    return g


@nb.njit(cache=True)
def _joint_greedy(off, idx, cov, T, threads, board, C, ft, w, n, starts, budgets, min_gap, cap, lut):
    K = T.shape[0]
    width = min(budgets.max(), cap) + 1
    paths = np.full((K, width), -1, np.int32)
    lens = np.ones(K, np.int64)
    at = starts.copy()
    for k in range(K):
        paths[k, 0] = starts[k]
    used = np.zeros((K, off.shape[0] - 1), np.uint8)
    buf = np.empty(3)
    R = np.empty(3)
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
                g = _gain(e, k, off, idx, cov, T, threads, board, C, ft, w, buf, R, lut)
                if g > best:
                    best = g
                    bk = k
                    bj = j
        if bk < 0:
            break
        e = edge_id(at[bk], bj, n)
        for p in range(off[e], off[e + 1]):
            T[bk, idx[p]] *= 1.0 - cov[p]
        used[bk, e] = 1
        paths[bk, lens[bk]] = bj
        lens[bk] += 1
        at[bk] = bj
        who[placed] = bk
        gains[placed] = best
        placed += 1
    return paths, lens, who[:placed], gains[:placed]


@nb.njit(cache=True)
def _best_starts(off, idx, cov, T, threads, board, C, ft, w, ends, allowed, lut):
    K = T.shape[0]
    out = np.zeros(K, np.int64)
    buf = np.empty(3)
    R = np.empty(3)
    for k in range(K):
        best = -1e300
        for e in range(ends.shape[0]):
            if not allowed[e]:
                continue
            g = _gain(e, k, off, idx, cov, T, threads, board, C, ft, w, buf, R, lut)
            if g > best:
                best = g
                out[k] = ends[e, 0]
    return out


@nb.njit(cache=True, inline='always')
def _slope(T, q, k, threads, board):
    """dR/dT_k at pixel q (grey): R = A + B * T_k with
    B = prod_{j>k} T_j * (R_below_k - rho_k)."""
    below = board[0]
    for j in range(k):
        below = below * T[j, q] + threads[j, 0] * (1.0 - T[j, q])
    above = 1.0
    for j in range(k + 1, T.shape[0]):
        above *= T[j, q]
    return above * (below - threads[k, 0])


@nb.njit(cache=True)
def _gain_grey(e, k, off, idx, cov, T, Rc, rc, threads, board, ft, w, lut):
    g = 0.0
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        if w[q] == 0:
            continue
        dR = -_slope(T, q, k, threads, board) * T[k, q] * cov[p]
        d1 = _lut(lut, Rc[q] + dR) - ft[q, 0]
        g += w[q] * (rc[q] * rc[q] - d1 * d1)
    return g


@nb.njit(cache=True)
def _apply_grey(e, k, off, idx, cov, T, Rc, rc, threads, board, ft, lut):
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        Rc[q] -= _slope(T, q, k, threads, board) * T[k, q] * cov[p]
        T[k, q] *= 1.0 - cov[p]
        rc[q] = _lut(lut, Rc[q]) - ft[q, 0]


@nb.njit(cache=True)
def _composite_grey(T, threads, board, ft, lut, Rc, rc):
    for q in range(T.shape[1]):
        acc = board[0]
        for k in range(T.shape[0]):
            acc = acc * T[k, q] + threads[k, 0] * (1.0 - T[k, q])
        Rc[q] = acc
        rc[q] = _lut(lut, acc) - ft[q, 0]


@nb.njit(cache=True)
def _best_starts_grey(off, idx, cov, T, Rc, rc, threads, board, ft, w, ends, allowed, lut):
    """For each layer, the first nail of its single best chord on the
    current board (where a free start would begin)."""
    K = T.shape[0]
    out = np.zeros(K, np.int64)
    for k in range(K):
        best = -1e300
        for e in range(ends.shape[0]):
            if not allowed[e]:
                continue
            g = _gain_grey(e, k, off, idx, cov, T, Rc, rc, threads, board, ft, w, lut)
            if g > best:
                best = g
                out[k] = ends[e, 0]
    return out


@nb.njit(cache=True)
def _joint_greedy_grey(off, idx, cov, T, threads, board, ft, w, n, starts, budgets,
                       min_gap, cap, lut):
    K = T.shape[0]
    S2 = T.shape[1]
    Rc = np.empty(S2)
    rc = np.empty(S2)
    _composite_grey(T, threads, board, ft, lut, Rc, rc)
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
        # every layer is re-scanned each step: one that has no improving
        # move from its nail now may have one after another layer's chord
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
            break
        e = edge_id(at[bk], bj, n)
        _apply_grey(e, bk, off, idx, cov, T, Rc, rc, threads, board, ft, lut)
        used[bk, e] = 1
        paths[bk, lens[bk]] = bj
        lens[bk] += 1
        at[bk] = bj
        who[placed] = bk
        gains[placed] = best
        placed += 1
    return paths, lens, who[:placed], gains[:placed]


class LayerSolve(NamedTuple):
    paths: list           # per layer, bottom first: nail sequence, start nail first
    T: np.ndarray         # (K, S*S) final transmission of each layer
    order: np.ndarray     # layer index of each chord, in solve order (int64)
    gains: np.ndarray     # model-error drop of each chord, in solve order
    err0: float           # model error of the bare board


def joint_greedy(lp: LayerProblem, budgets, starts=None, total=None) -> LayerSolve:
    """Lay chords one at a time, each the best next move of any layer, until
    every layer is out of budget or improving moves, or `total` lines are
    laid. starts=None begins each layer at the first nail of its own best
    chord (the first chord laid from there may differ). Any prefix of the
    solve order is itself a valid result (`prefix`), and its model error is
    err0 - sum(gains[:m]) exactly."""
    if lp.K > 127:
        raise ValueError('at most 127 layers')
    T = lp.new_T()
    lut = lstar_lut()
    budgets = np.asarray(budgets, np.int64)
    if budgets.shape != (lp.K,):
        raise ValueError(f'budgets: need one per layer ({lp.K})')
    cap = int(total if total is not None else budgets.sum())
    ends = lp.cache.ends.astype(np.int64)
    if starts is not None:
        starts = np.asarray(starts, np.int64)
        if starts.shape != (lp.K,) or starts.min() < 0 or starts.max() >= lp.nails:
            raise ValueError(f'starts: need one nail index per layer ({lp.K})')
    if lp.C == 1:
        Rc = np.empty(T.shape[1])
        rc = np.empty(T.shape[1])
        _composite_grey(T, lp.threads, lp.board, lp.f_target, lut, Rc, rc)
        err0 = float(np.sum(lp.w * rc * rc))
        if starts is None:
            starts = _best_starts_grey(lp.off, lp.idx, lp.cov, T, Rc, rc, lp.threads, lp.board,
                                       lp.f_target, lp.w, ends, lp.allowed, lut)
        paths, lens, who, gains = _joint_greedy_grey(
            lp.off, lp.idx, lp.cov, T, lp.threads, lp.board, lp.f_target, lp.w, lp.nails,
            starts, budgets, lp.min_gap, cap, lut)
    else:
        err0 = model_error(lp, T)
        if starts is None:
            starts = _best_starts(lp.off, lp.idx, lp.cov, T, lp.threads, lp.board, lp.C,
                                  lp.f_target, lp.w, ends, lp.allowed, lut)
        paths, lens, who, gains = _joint_greedy(
            lp.off, lp.idx, lp.cov, T, lp.threads, lp.board, lp.C, lp.f_target, lp.w, lp.nails,
            starts, budgets, lp.min_gap, cap, lut)
    return LayerSolve([paths[k, :lens[k]].copy() for k in range(lp.K)], T,
                      who.astype(np.int64), gains, err0)


def prefix(paths, order, m):
    """The joint solution after its first m placements (any prefix of the
    solve order is itself a valid multi-thread result). Returns copies."""
    m = max(0, min(int(m), len(order)))
    counts = np.bincount(np.asarray(order[:m], np.int64), minlength=len(paths))
    return [p[:c + 1].copy() for p, c in zip(paths, counts)]


def composite(lp: LayerProblem, T):
    """(S*S, C) linear reflectance of the board with every layer on it."""
    R = np.broadcast_to(lp.board, (T.shape[1], lp.C)).copy()
    for k in range(lp.K):
        R = R * T[k][:, None] + lp.threads[k] * (1.0 - T[k][:, None])
    return R


def model_error(lp: LayerProblem, T) -> float:
    """The solver's objective: weighted squared perceptual error (L*/100 or
    Lab/100) summed over the working grid."""
    d = percept_np(composite(lp, T)) - lp.f_target
    return float(np.sum(lp.w * np.sum(d * d, axis=1)))


# ── physical evaluation of a multi-layer result ─────────────────────────
def simulate(paths, nails, threads, board, phys: physics.Physical, offset=DEFAULT_OFFSET,
             angles=None, factor=None):
    """Hi-res occlusion per layer, composited bottom to top per hi-res pixel,
    then box-averaged: returns (eval_px, eval_px, C) linear reflectance."""
    threads = np.atleast_2d(np.asarray(threads, np.float64))
    board = np.atleast_1d(np.asarray(board, np.float64))
    C = board.shape[0]
    f = factor or phys.hires_factor()
    n_hi = phys.eval_px * f
    hmm = phys.diameter_mm / n_hi
    out = np.zeros((phys.eval_px, phys.eval_px, C))
    acc = np.ones((C, n_hi, n_hi), np.float32) * board[:, None, None].astype(np.float32)
    for k, p in enumerate(paths):
        if len(p) < 2:
            continue
        T = np.ones((n_hi, n_hi), np.float32)
        a, b = physics.chord_endpoints_mm(p, nails, phys.diameter_mm, offset, angles)
        physics._render_hires(T, a[:, 0] / hmm - 0.5, a[:, 1] / hmm - 0.5, b[:, 0] / hmm - 0.5,
                              b[:, 1] / hmm - 0.5, 0.5 * phys.thread_mm / hmm, phys.opacity)
        for c in range(C):
            acc[c] = acc[c] * T + np.float32(threads[k, c]) * (1 - T)
        del T
    for c in range(C):
        out[..., c] = physics._box_down(acc[c], f)
    return out


def view(lin, phys, distance_mm=None, board=None):
    """(n, n, C) linear -> (n, n, C) perceptual (L*/100, a*/100, b*/100)
    after the eye's blur in linear light."""
    C = lin.shape[-1]
    pad = np.ones(C) if board is None else np.atleast_1d(board)
    blurred = np.stack([_blur(lin[..., c], phys, distance_mm, pad[c]) for c in range(C)], axis=-1)
    return percept_np(blurred)


def _blur(ch, phys, distance_mm, pad):
    d = phys.distance_mm if distance_mm is None else distance_mm
    n = ch.shape[0]
    N = 2 * n
    key = (N, round(phys.eval_mm, 9), d)
    if key not in physics._mtf_cache:
        physics._mtf_cache[key] = physics.hvs_mtf(N, phys.eval_mm, d)
    buf = np.full((N, N), pad, np.float64)
    o = n // 2
    buf[o:o + n, o:o + n] = ch
    return np.fft.irfft2(np.fft.rfft2(buf) * physics._mtf_cache[key], s=(N, N))[o:o + n, o:o + n]


def evaluate(paths, nails, threads, board, phys, target_srgb_eval, angles=None,
             offset=DEFAULT_OFFSET):
    """dE_rmse (CIELAB Delta E 1976 RMSE; equals dL_rmse for grey), plus
    per-component RMSEs and cost metrics."""
    from . import metrics
    lin = simulate(paths, nails, threads, board, phys, offset=offset, angles=angles)
    t = np.asarray(target_srgb_eval, np.float64).copy()
    if t.ndim == 2:
        t = t[..., None]
    # outside the nail circle the piece shows bare board: frame the photo the same way
    n = t.shape[0]
    c = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n]
    t[(xx - c) ** 2 + (yy - c) ** 2 > c * c] = physics.linear_to_srgb(np.atleast_1d(board))
    vt = view(physics.srgb_to_linear(t), phys, board=board)
    vr = view(lin, phys, board=board)
    mask = physics.board_mask(phys.eval_px)
    d = (vr - vt)[mask] * 100
    out = {'dE_rmse': float(np.sqrt(np.mean(np.sum(d * d, axis=-1)))),
           'dL_rmse': float(np.sqrt(np.mean(d[:, 0] ** 2)))}
    lk = metrics.likeness(vr[..., 0], vt[..., 0], mask, phys.eval_mm)
    out['ms_ssim'] = lk['ms_ssim']
    out.update(metrics.cost(list(paths), nails, phys.diameter_mm, offset=offset, angles=angles))
    out['_views'] = (vr, vt)
    return out
