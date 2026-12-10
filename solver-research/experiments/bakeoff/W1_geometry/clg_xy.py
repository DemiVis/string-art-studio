"""Closed-loop (real-piece) and perceptual (eye-blurred) joint greedy for the two-tone problem.

State is the REAL piece (sart.occlusion.RealPiece, opaque thread at 0.1 mm); per-thread
transmission and composite reflectance are read back on the working grid for the pixels each
chord touches (exact resync every `sync` chords).  Chord gain:
  mode 'pix'  : model gain, per-pixel L* error (as the joint greedy) but from the real state
  mode 'perc' : eye-blurred error: -sum g dR - h sum s dR^2 (first order + diagonal second order)
"""
from __future__ import annotations
import os, sys, math, time
import numpy as np
import numba as nb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geo                                                                      # noqa
from geo import (layers, geometry, occlusion, perceptual, physics, solver, testset, make_problem, RealPieceXY, Layout)  # noqa
from sart.layers import _slope, _lut, lstar_lut
from sart.geometry import edge_id, nail_gap
from sart.perceptual import _lstar_deriv


@nb.njit(cache=True)
def read_back(T, threads, board, m, S, qs, k, Tw, Rc):
    """Recompute Tw[k, q] and Rc[q] for working pixels qs from the hi-res transmissions."""
    K = T.shape[0]
    inv = 1.0 / (m * m)
    for qi in range(qs.shape[0]):
        q = qs[qi]
        y = q // S
        x = q - y * S
        st = 0.0
        sr = 0.0
        for a in range(y * m, (y + 1) * m):
            for b in range(x * m, (x + 1) * m):
                acc = board
                for kk in range(K):
                    t = T[kk, a, b]
                    acc = acc * t + threads[kk] * (1.0 - t)
                sr += acc
                st += T[k, a, b]
        Tw[k, q] = st * inv
        Rc[q] = sr * inv


@nb.njit(cache=True)
def gain_perc(e, k, off, idx, cov, Tw, threads, board, g, s, h, mode, lam, Rc, rc, ft, w, lut):
    out = 0.0
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        if w[q] == 0:
            continue
        dR = -_slope(Tw, q, k, threads, board) * Tw[k, q] * cov[p]
        if mode == 0:
            d1 = _lut(lut, Rc[q] + dR) - ft[q, 0]
            out += w[q] * (rc[q] * rc[q] - d1 * d1)
        else:
            c = -(g[q] * dR + h * s[q] * dR * dR)
            out += c if c > 0 else lam * c
    return out


@nb.njit(cache=True)
def best_move(k, at, n, allowed, used_k, off, idx, cov, Tw, threads, board, g, s, h, mode, lam, Rc, rc,
              ft, w, lut):
    best = 0.0
    bj = -1
    for j in range(n):
        if j == at:
            continue
        e = edge_id(at, j, n)
        if not allowed[e] or used_k[e]:
            continue
        gn = gain_perc(e, k, off, idx, cov, Tw, threads, board, g, s, h, mode, lam, Rc, rc, ft, w, lut)
        if gn > best:
            best = gn
            bj = j
    return best, bj


@nb.njit(cache=True)
def best_edge(k, ends, allowed, off, idx, cov, Tw, threads, board, g, s, h, mode, lam, Rc, rc, ft, w, lut):
    best = -1e300
    be = 0
    for e in range(ends.shape[0]):
        if not allowed[e]:
            continue
        gn = gain_perc(e, k, off, idx, cov, Tw, threads, board, g, s, h, mode, lam, Rc, rc, ft, w, lut)
        if gn > best:
            best = gn
            be = e
    return be


def calib_h(obj):
    """sum (K dR)^2 / sum dR^2 for a unit pixel-wide straight line (diagonal 2nd-order term)."""
    S = obj.S
    f = np.zeros((S, S))
    f[S // 2, 40:S - 40] = 1.0
    b = obj._blur(f.ravel(), 0.0)
    return float((b * b).sum() / (f * f).sum())


class State:
    def __init__(self, lp, obj):
        self.lp, self.obj = lp, obj
        self.rp = RealPieceXY(lp)
        self.S = lp.size
        self.Tw = lp.new_T()
        self.Rc = np.full(self.S * self.S, float(lp.board[0]))
        self.thr = lp.threads[:, 0].copy()
        self.board = float(lp.board[0])
        self.lut = lstar_lut()
        self.ft = lp.f_target
        self.rc = np.empty(self.S * self.S)
        self.h = calib_h(obj)
        self.refresh_rc()

    def refresh_rc(self):
        self.rc[:] = self.lut_view(self.Rc) - self.ft[:, 0]

    def lut_view(self, R):
        return physics.linear_to_lstar(np.clip(R, 0, 1))

    def resync(self):
        self.Tw[:] = self.rp.transmission()
        self.Rc[:] = self.rp.reflectance()
        self.refresh_rc()

    def add(self, k, a, b):
        lp = self.lp
        self.rp.add(k, a, b)
        e = edge_id(int(a), int(b), lp.nails)
        qs = lp.idx[lp.off[e]:lp.off[e + 1]].astype(np.int64)
        read_back(self.rp.T, self.thr, self.board, self.rp.m, self.S, qs, k, self.Tw, self.Rc)
        self.rc[qs] = self.lut_view(self.Rc[qs]) - self.ft[qs, 0]

    def percept(self):
        """g = d err / dR, s = L'(B)^2 at the current real state."""
        o = self.obj
        B = o._blur(self.Rc, o.board)
        e = (physics.linear_to_lstar(B) - o.t_view) * o.mask
        d = _lstar_deriv(B)
        return 2.0 * o._blur(e * d, 0.0), d * d * o.mask


def solve(img, setup, lines, lay=None, mode='perc', h_scale=1.0, sync=100, stop=False, verbose=False,
          g_every=1, budgets=None, seq=False, lam=1.0, fixed=None, dist=2000.0):
    """Closed-loop joint greedy. mode 'pix' or 'perc'. Returns (paths, order, curve)."""
    lp = make_problem(img, setup, lay)
    obj = perceptual.Perceptual(lp, distance_mm=dist)
    st = State(lp, obj)
    K = lp.K
    mode_i = 0 if mode == 'pix' else 1
    n = lp.nails
    ends = lp.cache.ends.astype(np.int64)
    used = np.zeros((K, lp.E), np.uint8)
    fixed = fixed or {}
    for kk, pth in fixed.items():
        st.rp.add_path(kk, np.asarray(pth))
    if fixed or lay.n > lay.n_rim:
        st.resync()
    g, s = st.percept() if mode_i else (np.zeros(1), np.zeros(1))
    h = st.h * h_scale
    args = lambda: (lp.off, lp.idx, lp.cov, st.Tw, lp.threads, lp.board, g, s, h, mode_i, lam, st.Rc, st.rc,
                    lp.f_target, lp.w, st.lut)
    # free start nails: first nail of each thread's best chord on the bare board
    at = np.zeros(K, np.int64)
    for k in range(K):
        if k in fixed:
            continue
        e = best_edge(k, ends, lp.allowed, *args())
        at[k] = ends[e, 0]
    paths = [[int(a)] for a in at]
    order = []
    done_seq = [False] * K
    curve = [(0, obj.dL(st.Rc))]
    for step in range(1, lines + 1):
        bk, bj, bg = -1, -1, 0.0
        for k in range(K):
            if k in fixed or (budgets is not None and len(paths[k]) - 1 >= budgets[k]):
                continue
            if seq and any(not done_seq[kk] and len(paths[kk]) - 1 < budgets[kk] for kk in range(k)):
                continue
            gn, j = best_move(k, int(at[k]), n, lp.allowed, used[k], *args())
            if j >= 0 and gn > bg:
                bg, bk, bj = gn, k, j
            elif seq:
                done_seq[k] = True
        if bk < 0:
            break
        st.add(bk, at[bk], bj)
        used[bk, edge_id(int(at[bk]), bj, n)] = 1
        paths[bk].append(bj)
        at[bk] = bj
        order.append(bk)
        if mode_i and step % g_every == 0:
            g, s = st.percept()
        if step % sync == 0:
            st.resync()
            if mode_i:
                g, s = st.percept()
            curve.append((step, obj.dL(st.Rc)))
            if verbose:
                print(step, 'real dL %.3f' % curve[-1][1], 'split', [len(p) - 1 for p in paths], flush=True)
    if not curve or curve[-1][0] != len(order):
        st.resync()
        curve.append((len(order), obj.dL(st.Rc)))
    return paths, np.array(order), curve


def make_fn(lay, **kw):
    def fn(img, setup, lines):
        paths, order, curve = solve(img, setup, lines, lay, **kw)
        if kw.get('stop'):
            ks = np.array([c[0] for c in curve]); ds = np.array([c[1] for c in curve])
            m = int(ks[int(np.argmin(ds))])
            paths = layers.prefix([np.asarray(p) for p in paths], order, m)
        return paths
    return fn
