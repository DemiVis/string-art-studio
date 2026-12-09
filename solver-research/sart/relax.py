"""Continuous relaxation of the chord-selection problem.

x_e in [0, 1] (fraction of a thread on chord e), optical density
D = sum_e x_e beta_e with beta = -ln(1 - c), T = exp(-D). Minimises the same
per-pixel objective as core.Problem plus lam * sum(x) by projected
accelerated gradient. Its global optimum would lower-bound any integer
solution at the same line count, but the objective is non-convex and the
method finds a local optimum, so the result is an estimate, not a bound
(E08: the integer global search beats it on two images). On light, smooth
images its gap is mostly fractional chords that whole threads cannot draw.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from .core import NLUT, Problem


@nb.njit(cache=True)
def _beta(cov):
    b = np.empty(cov.shape[0], np.float32)
    for i in range(cov.shape[0]):
        b[i] = -np.log(1.0 - cov[i])
    return b


@nb.njit(cache=True)
def _forward(x, off, idx, beta, npx):
    D = np.zeros(npx)
    for e in range(x.shape[0]):
        xe = x[e]
        if xe == 0.0:
            continue
        for p in range(off[e], off[e + 1]):
            D[idx[p]] += xe * beta[p]
    return D


@nb.njit(cache=True)
def _pix_grad(D, lut, dlut, ft, w):
    """returns (error, dE/dD per pixel)"""
    n = D.shape[0]
    g = np.zeros(n)
    err = 0.0
    for p in range(n):
        if w[p] == 0:
            continue
        T = np.exp(-D[p])
        x = T * NLUT
        i = int(x)
        if i >= NLUT:
            i = NLUT - 1
        f = x - i
        val = lut[i] + f * (lut[i + 1] - lut[i])
        r = val - ft[p]
        err += w[p] * r * r
        g[p] = w[p] * 2.0 * r * dlut[i] * (-T)       # dG/dT * dT/dD
    return err, g


@nb.njit(cache=True, parallel=True)
def _backward(gD, off, idx, beta):
    E = off.shape[0] - 1
    out = np.zeros(E)
    for e in nb.prange(E):
        s = 0.0
        for p in range(off[e], off[e + 1]):
            s += gD[idx[p]] * beta[p]
        out[e] = s
    return out


def relax(pb: Problem, budget: float, iters: int = 400, x0=None, verbose=False):
    """Fractional solution with sum(x) ~= budget (lam found by bisection-like
    updates during the run). Returns (x, model_error)."""
    beta = _beta(pb.cov)
    dlut = np.diff(pb.lut) * NLUT                     # dG/dT on each LUT interval
    npx = pb.size * pb.size
    ok = pb.allowed.astype(np.float64)
    x = np.full(pb.E, budget / ok.sum()) * ok if x0 is None else x0.astype(np.float64).copy()
    y = x.copy()
    t = 1.0
    lam = 0.0
    step = None
    for it in range(iters):
        D = _forward(y, pb.off, pb.idx, beta, npx)
        err, gD = _pix_grad(D, pb.lut, dlut, pb.f_target, pb.w)
        g = _backward(gD, pb.off, pb.idx, beta)
        if step is None:
            step = 0.05 / (np.abs(g).max() + 1e-12)
        # choose lam so the projected step lands on the budget
        z = y - step * g
        lo, hi = -np.abs(z).max() / step - 1, np.abs(z).max() / step + 1
        for _ in range(50):
            lam = 0.5 * (lo + hi)
            s = np.clip(z - step * lam, 0, 1).dot(ok)
            if s > budget:
                lo = lam
            else:
                hi = lam
        xn = np.clip(z - step * lam, 0, 1) * ok
        tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        y = xn + ((t - 1) / tn) * (xn - x)
        x, t = xn, tn
        if verbose and it % 50 == 0:
            print(f'  it {it} err {err:.2f} sum {x.sum():.0f} lam {lam:.3g}', flush=True)
    D = _forward(x, pb.off, pb.idx, beta, npx)
    err, _ = _pix_grad(D, pb.lut, dlut, pb.f_target, pb.w)
    return x, err
