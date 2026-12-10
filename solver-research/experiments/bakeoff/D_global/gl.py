"""Global formulations for string art: relaxation + rounding, tomography,
orthogonal matching pursuit. Single black thread (grey, K = 1) only.

Everything works on the chord weights x (length E, one per chord of the
working grid) through the optical density D = A x, A_pe = beta_pe = -ln(1-cov_pe):
    T = exp(-D),  R = board*T + thread*(1-T)
and an objective on R: the solver's per-pixel L* error ('model') and/or the
eye-blurred error of sart/perceptual.py ('percept', with its gradient).
"""
from __future__ import annotations

import os
import sys
import time

import numba as nb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import common  # noqa: E402
from sart import core, layers, occlusion, perceptual, physics, relax, solver  # noqa: E402


@nb.njit(cache=True)
def forward(x, off, idx, beta, npx):
    D = np.zeros(npx)
    for e in range(x.shape[0]):
        xe = x[e]
        if xe == 0.0:
            continue
        for p in range(off[e], off[e + 1]):
            D[idx[p]] += xe * beta[p]
    return D


@nb.njit(cache=True)
def backward(gD, off, idx, beta):
    E = off.shape[0] - 1
    out = np.zeros(E)
    for e in range(E):
        s = 0.0
        for p in range(off[e], off[e + 1]):
            s += gD[idx[p]] * beta[p]
        out[e] = s
    return out


class Glob:
    """The chord-weight problem for one image and set-up."""

    def __init__(self, img, setup):
        self.setup = setup
        self.lp = common.problem(img, setup)
        lp = self.lp
        self.obj = perceptual.Perceptual(lp)
        self.S, self.n = lp.size, lp.nails
        self.npx = self.S * self.S
        self.off, self.idx = lp.off, lp.idx
        self.cov = lp.cov
        self.beta = (-np.log(1.0 - np.minimum(lp.cov.astype(np.float64), 0.999999))).astype(np.float64)
        self.board = float(lp.board[0])
        self.thread = float(lp.threads[0, 0])
        self.allowed = lp.allowed.astype(bool)
        self.E = lp.E
        self.ok = self.allowed.astype(np.float64)
        self.ends = lp.cache.ends
        # core problem for routing / model objective
        self._pb = None
        self.lut = layers.lstar_lut()
        self.dlut = np.diff(self.lut) * layers.NLUT
        self.ft = lp.f_target[:, 0].copy()
        self.w = lp.w

    # ---- model quantities
    def density(self, x):
        return forward(np.asarray(x, np.float64), self.off, self.idx, self.beta, self.npx)

    def reflect(self, D):
        T = np.exp(-D)
        return self.board * T + self.thread * (1 - T), T

    def pb(self):
        if self._pb is None:
            self._pb = core.Problem(self.lp.target_srgb[..., 0] if self.lp.target_srgb.ndim == 3 else self.lp.target_srgb,
                                    nails=self.n, size=self.S, phys=self.setup.physical(),
                                    offset=self.setup.offset, angles=self.setup.angles(),
                                    min_gap=self.setup.min_gap)
        return self._pb

    # ---- objectives: return (error, dE/dD)
    def err_grad(self, D, mix=(1.0, 0.0)):
        """mix = (w_percept, w_model)."""
        R, T = self.reflect(D)
        err = 0.0
        gR = np.zeros(self.npx)
        if mix[0]:
            e = self.obj.error(R)
            err += mix[0] * e
            gR += mix[0] * self.obj.grad(R)
        gD = gR * (-(self.board - self.thread)) * T
        if mix[1]:
            lut_err, gDm = _model_grad(D, self.lut, self.dlut, self.ft, self.w, self.board, self.thread)
            err += mix[1] * lut_err
            gD += mix[1] * gDm
        return err, gD

    def percept_dL(self, R):
        return self.obj.dL(R)


@nb.njit(cache=True)
def _model_grad(D, lut, dlut, ft, w, board, thread):
    n = D.shape[0]
    g = np.zeros(n)
    err = 0.0
    N = lut.shape[0] - 1
    for p in range(n):
        if w[p] == 0:
            continue
        T = np.exp(-D[p])
        R = board * T + thread * (1 - T)
        xx = R * N
        i = int(xx)
        if i >= N:
            i = N - 1
        f = xx - i
        val = lut[i] + f * (lut[i + 1] - lut[i])
        r = val - ft[p]
        err += w[p] * r * r
        g[p] = w[p] * 2.0 * r * dlut[i] * (-(board - thread) * T)
    return err, g


def project(z, budget, ok, step_lam=1.0, lo_hi=None):
    """Projection onto {0<=x<=1, x=0 off-mask, sum x = budget}: clip(z - lam)."""
    zz = z * ok
    lo, hi = float(zz.min()) - 1.0, float(zz.max()) + 1.0
    okb = ok > 0
    for _ in range(60):
        lam = 0.5 * (lo + hi)
        s = np.clip(zz - lam, 0, 1)[okb].sum()
        if s > budget:
            lo = lam
        else:
            hi = lam
    return np.clip(zz - lam, 0, 1) * ok


def relax_x(G: Glob, budget, iters=200, mix=(1.0, 0.0), x0=None, mu_final=0.0, fixed1=None,
            free=None, step0=0.05, verbose=False):
    """Accelerated projected gradient (restart on increase) on sum x = budget.
    mu_final > 0 ramps a concave penalty mu * sum x (1 - x) that pushes to {0, 1}.
    free: boolean mask of variables that may move (others held at x0)."""
    ok = G.ok.copy()
    if free is not None:
        ok = ok * free
    x = (np.full(G.E, budget / ok.sum()) * ok) if x0 is None else x0.astype(np.float64).copy()
    base = np.zeros(G.E) if free is None else (x0 * (1 - free))
    x = x * (ok > 0)
    y = x.copy()
    t = 1.0
    step = None
    last = np.inf
    gscale = None
    for it in range(iters):
        D = G.density(y + base)
        err, gD = G.err_grad(D, mix)
        g = backward(gD, G.off, G.idx, G.beta)
        if gscale is None:
            gscale = float(np.percentile(np.abs(g[ok > 0]), 90))
        mu = mu_final * gscale * it / max(iters - 1, 1)
        if mu:
            g = g + mu * (1 - 2 * y)
        if step is None:
            step = step0 / (np.abs(g[ok > 0]).max() + 1e-12)
        z = y - step * g
        bud = budget - (base * G.ok).sum()
        xn = project(z, bud, ok)
        if err > last * 1.0000 and it > 5 and mu_final == 0:      # restart momentum
            t = 1.0
            y = x.copy()
            last = np.inf
            step *= 0.7
            continue
        last = err
        tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        y = xn + ((t - 1) / tn) * (xn - x)
        x, t = xn, tn
        if verbose and it % 25 == 0:
            print(f'   it {it} err {err:.3f} sum {x.sum():.0f} frac {(((x > .02) & (x < .98)).sum())}', flush=True)
    return x + base


# ---- rounding and routing ------------------------------------------------
def route_chords(G: Glob, xint, lines):
    """xint (0/1 per chord) -> one continuous thread of <= lines chords."""
    pb = G.pb()
    path, xf, st, ch = core.route(pb, xint.astype(np.int64))
    return path[:lines + 1]


def real_dL(G: Glob, path):
    rp = occlusion.RealPiece(G.lp)
    rp.add_path(0, np.asarray(path))
    return G.obj.dL(rp.reflectance())
