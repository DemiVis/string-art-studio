"""Perceptual greedy (halftoning-style): each next chord from the current
nail is the one that most reduces the eye-blurred lightness error, by
first-order gain (exact gradient of the blurred error) plus a Gauss-Newton
curvature term (c1 * sum Lp^2 dR^2, c1 = kernel's line self-overlap factor).
Optionally re-anchored on the real piece (sart/occlusion.RealPiece) and
stopped where the real piece, through the eye model, is best.

Single thread (grey, K=1) only.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import replace

import numba as nb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import common  # noqa: E402,F401
from sart import geometry, occlusion, perceptual, physics  # noqa: E402
from sart.geometry import edge_id, nail_gap  # noqa: E402,F401
from sart.perceptual import _lstar_deriv  # noqa: E402


@nb.njit(cache=True)
def _scan(at, n, min_gap, off, idx, cov, T, g, w2, dscale, curv, used, gains):
    """gain of every chord from nail `at` (gains[j]; -1e300 if not allowed)."""
    best = -1e300
    bj = -1
    for j in range(n):
        gains[j] = -1e300
        if j == at or nail_gap(at, j, n) < min_gap:
            continue
        e = edge_id(at, j, n)
        if used[e]:
            continue
        s = 0.0
        for p in range(off[e], off[e + 1]):
            q = idx[p]
            dR = dscale * T[q] * cov[p]          # dscale = thread - board (<0 for dark)
            s -= g[q] * dR + curv * w2[q] * dR * dR
        gains[j] = s
        if s > best:
            best = s
            bj = j
    return bj, best


@nb.njit(cache=True)
def _apply(e, off, idx, cov, T, R, dscale):
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        R[q] += dscale * T[q] * cov[p]
        T[q] *= 1.0 - cov[p]


@nb.njit(cache=True)
def _best_start(n, min_gap, off, idx, cov, T, g, w2, dscale, curv, used, gains):
    best = -1e300
    ba = 0
    for a in range(n):
        bj, s = _scan(a, n, min_gap, off, idx, cov, T, g, w2, dscale, curv, used, gains)
        if s > best:
            best = s
            ba = a
    return ba


class Field:
    """Eye-blurred error, its gradient and curvature weight at a reflectance."""

    def __init__(self, lp):
        self.obj = perceptual.Perceptual(lp)

    def gw(self, R):
        o = self.obj
        B = o._blur(R, o.board)
        e = (physics.linear_to_lstar(B) - o.t_view) * o.mask
        d = _lstar_deriv(B)
        g = 2.0 * o._blur(e * d, 0.0)
        return g, d * d * o.mask


def calibrate_c1(lp, field, n=60, seed=0):
    """Fit c1 so that c1*sum(Lp^2 dR^2) ~ |Lp * blur(dR)|^2 for real chord profiles."""
    rng = np.random.default_rng(seed)
    o = field.obj
    num = den = 0.0
    dscale = float(lp.threads[0, 0] - lp.board[0])
    for _ in range(n):
        a = int(rng.integers(lp.nails))
        b = int(rng.integers(lp.nails))
        if nail_gap(a, b, lp.nails) < lp.min_gap:
            continue
        e = edge_id(a, b, lp.nails)
        sl = slice(lp.off[e], lp.off[e + 1])
        d = np.zeros(lp.size ** 2)
        d[lp.idx[sl]] = dscale * lp.cov[sl]
        bd = o._blur(d + o.board, o.board) - o.board     # linear: blur of the change
        num += float(np.dot(bd, bd))
        den += float(np.dot(d, d))
    return num / den


def solve_pg(img, setup, lines, curv=1.0, refresh=1, anchor=50, use_real=True, stop=True,
             c1=None, lp=None, verbose=False, return_info=False):
    t0 = time.perf_counter()
    lp = lp or common.problem(img, setup)
    assert lp.K == 1
    n = lp.nails
    S2 = lp.size ** 2
    field = Field(lp)
    obj = field.obj
    c1 = calibrate_c1(lp, field) if c1 is None else c1
    cur = curv * c1
    dscale = float(lp.threads[0, 0] - lp.board[0])
    T = np.ones(S2)
    Rm = np.full(S2, float(lp.board[0]))
    used = np.zeros(lp.E, np.uint8)
    gains = np.empty(n)
    rp = occlusion.RealPiece(lp) if use_real else None
    Ranc = Rm.copy()
    Rreal = Rm.copy()
    g, w2 = field.gw(Rm)
    at = int(_best_start(n, lp.min_gap, lp.off, lp.idx, lp.cov, T, g, w2, dscale, cur, used, gains))
    path = [at]
    ks, ds = [0], [obj.dL(Rm)]
    for m in range(1, lines + 1):
        if (m - 1) % refresh == 0:
            Re = Rreal + (Rm - Ranc) if use_real else Rm
            g, w2 = field.gw(Re)
        j, best = _scan(at, n, lp.min_gap, lp.off, lp.idx, lp.cov, T, g, w2, dscale, cur, used, gains)
        if j < 0 or best <= 0:
            break
        e = edge_id(at, j, n)
        _apply(e, lp.off, lp.idx, lp.cov, T, Rm, dscale)
        used[e] = 1
        if use_real:
            rp.add(0, at, j)
        path.append(j)
        at = j
        if m % anchor == 0:
            if use_real:
                Rreal = rp.reflectance()
                Ranc = Rm.copy()
                ds.append(obj.dL(Rreal))
            else:
                ds.append(obj.dL(Rm))
            ks.append(m)
            if verbose:
                print(m, ds[-1], flush=True)
    m_end = len(path) - 1
    if m_end not in ks:
        ks.append(m_end)
        ds.append(obj.dL(rp.reflectance() if use_real else Rm))
    ks, ds = np.array(ks), np.array(ds)
    cut = int(ks[int(np.argmin(ds))]) if stop else m_end
    out = [np.array(path[:cut + 1], np.int64)]
    if return_info:
        return out, dict(ks=ks, ds=ds, cut=cut, c1=c1, solve_s=time.perf_counter() - t0)
    return out


def pgreedy_stop(img, setup, lines):
    """Best method: perceptual greedy (eye-blurred error, first order + Gauss-Newton
    curvature, gradient refreshed every 3 chords), then the shared real-piece stop rule."""
    paths = solve_pg(img, setup, lines, curv=1.0, refresh=3, use_real=False, stop=False, anchor=100)
    return common.stop_paths(img, setup, paths)
