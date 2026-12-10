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
        self._Dt = None
        self.delta = None       # additive correction model R -> real R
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
        if self.delta is not None:
            R = np.clip(R + self.delta, 0.0, 1.0)
        err = 0.0
        gR = np.zeros(self.npx)
        if mix[0]:
            e, gr = self.obj.value_and_grad(R)
            err += mix[0] * e
            gR += mix[0] * gr
        gD = gR * (-(self.board - self.thread)) * T
        if len(mix) > 2 and mix[2]:
            if self._Dt is None:
                Rt = physics.srgb_to_linear(np.asarray(self.lp.target_srgb, np.float64).reshape(-1))
                Tt = np.clip((Rt - self.thread) / (self.board - self.thread), np.exp(-4.0), 1.0)
                self._Dt = -np.log(Tt)
            r = (D - self._Dt) * self.w
            err += mix[2] * float(r @ r) * 1e-4
            gD += mix[2] * 2 * r * 1e-4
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


def round_topk(G, x, B):
    xi = np.zeros(G.E)
    xi[np.argsort(-x)[:B]] = 1
    return xi


def relax_and_fix(G, B, rounds=4, iters=70, mix=(1, 0), hi=0.85, x0=None, verbose=False):
    """Iterative rounding: relax, freeze the confident chords (x >= hi -> 1,
    x <= lo -> 0), relax the rest with the reduced budget."""
    x = relax_x(G, B, iters=iters + 30, mix=mix, x0=x0)
    fixed1 = np.zeros(G.E)
    free = np.ones(G.E)
    for r in range(rounds):
        up = (x >= hi) & (free > 0)
        dn = (x <= 0.03) & (free > 0)
        # freeze a growing share of the fractional mass
        fixed1[up] = 1
        free[up] = 0
        free[dn] = 0
        x = np.where(free > 0, x, fixed1)
        if verbose:
            print(f'   round {r}: fixed1 {int(fixed1.sum())} free {int(free.sum())}', flush=True)
        if free.sum() == 0 or fixed1.sum() >= B:
            break
        x = relax_x(G, B, iters=iters, mix=mix, x0=x * 1.0, free=free)
        hi = max(hi - 0.15, 0.4)
    xi = fixed1.copy()
    rest = B - int(xi.sum())
    if rest > 0:
        cand = np.where(xi > 0, -1.0, x)
        xi[np.argsort(-cand)[:rest]] = 1
    return xi


def greedy_x(G, img, B):
    from sart import geometry
    plan = solver.solve(img, G.setup, B, engine='model', stop=False)
    x0 = np.zeros(G.E)
    p = plan.paths[0]
    for a, b in zip(p[:-1], p[1:]):
        x0[geometry.edge_id(int(a), int(b), G.n)] = 1
    return x0


def real_R(G, path):
    rp = occlusion.RealPiece(G.lp)
    rp.add_path(0, np.asarray(path))
    return rp.reflectance()


def set_delta(G, xi, path):
    """Model-to-real correction at an integer solution."""
    R, _ = G.reflect(G.density(xi))
    G.delta = real_R(G, path) - R


def omp(G, B, batch=100, inner=25, mix=(1, 0), verbose=False):
    """Orthogonal matching pursuit with box constraints: add the `batch`
    chords whose gradient (correlation of the residual with the chord) is most
    negative, re-fit all active weights in [0, 1] jointly, repeat until the
    total weight is B; a final top-k rounds the fractional part."""
    x = np.zeros(G.E)
    while x.sum() < B - 1e-6:
        m = int(min(batch, np.ceil(B - x.sum())))
        D = G.density(x)
        _, gD = G.err_grad(D, mix)
        g = backward(gD, G.off, G.idx, G.beta)
        cand = np.where((x < 1e-9) & G.allowed, g, np.inf)
        new = np.argsort(cand)[:m]
        x[new] = 0.5
        free = ((x > 0) & (x < 1)).astype(np.float64)
        free[new] = 1
        tot = min(B, x.sum())
        x = relax_x(G, tot, iters=inner, mix=mix, x0=x, free=free)
        if verbose:
            print(f'   omp sum {x.sum():.0f} frac {((x > .02) & (x < .98)).sum()}', flush=True)
    return x
