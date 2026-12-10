"""Simulated annealing on a single continuous thread, with an eye-blurred,
real-piece-corrected objective.

State: path P (nail sequence), transmission T of the working-grid model,
blurred reflectance B seen by the eye model. Objective per pixel:
m * (L*(B) - target_view)^2, with
    B = blur(R_model(T) + delta)
    delta = R_real - R_model at the last sync (the real opaque-strip render of
            the current path, read back on the working grid, minus the model),
    blur = a 3x3 core updated exactly per move + a long tail frozen between
           refreshes (the eye kernel at 2 m is 77 % within 3x3, long Cauchy tail).
Moves keep one continuous thread: relocate one nail, delete a nail,
insert a nail, 2-opt segment reversal, extend/trim the ends.
"""
from __future__ import annotations

import os
import sys
import time

import numba as nb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from common import (geometry, layers, occlusion, perceptual, problem, solver)  # noqa: E402
from sart.geometry import edge_id, nail_gap  # noqa: E402
from sart.layers import _lut  # noqa: E402


@nb.njit(cache=True)
def _eval(rem, nrem, add, nadd, off, idx, cov, T, dRk, S, core, B, Rs, mk, lut, tv,
          stamp, stamp2, cur, tl, told, vl, dB):
    """Apply the chord changes to T in place; return (dE, nt) and leave the
    undo log (tl, told) and the blurred change (vl, dB) for commit/revert."""
    nt = 0
    for r in range(nrem):
        e = rem[r]
        for p in range(off[e], off[e + 1]):
            q = idx[p]
            if stamp[q] != cur:
                stamp[q] = cur
                tl[nt] = q
                told[nt] = T[q]
                nt += 1
            T[q] /= 1.0 - cov[p]
    for r in range(nadd):
        e = add[r]
        for p in range(off[e], off[e + 1]):
            q = idx[p]
            if stamp[q] != cur:
                stamp[q] = cur
                tl[nt] = q
                told[nt] = T[q]
                nt += 1
            T[q] *= 1.0 - cov[p]
    nv = 0
    for i in range(nt):
        q = tl[i]
        d = dRk * (T[q] - told[i])
        qy = q // S
        qx = q - qy * S
        for dy in range(-1, 2):
            y = qy + dy
            if y < 0 or y >= S:
                continue
            for dx in range(-1, 2):
                x = qx + dx
                if x < 0 or x >= S:
                    continue
                v = y * S + x
                if stamp2[v] != cur:
                    stamp2[v] = cur
                    vl[nv] = v
                    dB[v] = 0.0
                    nv += 1
                dB[v] += core[dy + 1, dx + 1] * d
    dE = 0.0
    for i in range(nv):
        v = vl[i]
        if mk[v] == 0:
            continue
        e0 = Rs[v]
        e1 = _lut(lut, B[v] + dB[v]) - tv[v]
        dE += e1 * e1 - e0 * e0
    return dE, nt, nv


@nb.njit(cache=True)
def _revert(T, tl, told, nt):
    for i in range(nt):
        T[tl[i]] = told[i]


@nb.njit(cache=True)
def _chord_ok(a, b, n, mg):
    return a != b and nail_gap(a, b, n) >= mg


@nb.njit(cache=True)
def sa_run(P, plen, budget, nprop, temp, lam, probs, off, idx, cov, T, dRk, S, core, B, Rs, tv, mk,
           lut, n, mg, stamp, stamp2, cur_arr, tl, told, vl, dB, wmax, seed):
    """nprop proposals at temperature temp. Returns (plen, accepted, sum dE)."""
    if seed >= 0:
        np.random.seed(seed)
    rem = np.empty(4, np.int64)
    add = np.empty(4, np.int64)
    acc = 0
    sdE = 0.0
    cp = np.cumsum(probs)
    for it in range(nprop):
        cur_arr[0] += 1
        cur = cur_arr[0]
        L = plen - 1                     # chords
        u = np.random.random()
        nrem = 0
        nadd = 0
        kind = 0
        i = 0
        j = 0
        x = 0
        dN = 0
        if u < cp[0]:                    # relocate nail i
            kind = 1
            i = np.random.randint(0, plen)
            old = P[i]
            if np.random.random() < 0.6:
                r = np.random.randint(1, 9)
                if np.random.random() < 0.5:
                    r = -r
                x = (old + r) % n
            else:
                x = np.random.randint(0, n)
            if x == old:
                continue
            if i > 0:
                if not _chord_ok(P[i - 1], x, n, mg):
                    continue
                rem[nrem] = edge_id(P[i - 1], old, n); nrem += 1
                add[nadd] = edge_id(P[i - 1], x, n); nadd += 1
            if i < plen - 1:
                if not _chord_ok(x, P[i + 1], n, mg):
                    continue
                rem[nrem] = edge_id(old, P[i + 1], n); nrem += 1
                add[nadd] = edge_id(x, P[i + 1], n); nadd += 1
        elif u < cp[1]:                  # delete nail i
            kind = 2
            if plen < 4:
                continue
            i = np.random.randint(0, plen)
            dN = -1
            if i > 0:
                rem[nrem] = edge_id(P[i - 1], P[i], n); nrem += 1
            if i < plen - 1:
                rem[nrem] = edge_id(P[i], P[i + 1], n); nrem += 1
            if 0 < i < plen - 1:
                if not _chord_ok(P[i - 1], P[i + 1], n, mg):
                    continue
                add[nadd] = edge_id(P[i - 1], P[i + 1], n); nadd += 1
        elif u < cp[2]:                  # insert nail x at slot i (-1 = before first)
            kind = 3
            if L >= budget:
                continue
            i = np.random.randint(-1, plen)
            dN = 1
            if np.random.random() < 0.6 and 0 <= i < plen - 1:
                # near the chord midpoint's neighbours: a nail near either end
                base = P[i] if np.random.random() < 0.5 else P[i + 1]
                r = np.random.randint(8, 80)
                if np.random.random() < 0.5:
                    r = -r
                x = (base + r) % n
            else:
                x = np.random.randint(0, n)
            if i >= 0:
                if not _chord_ok(P[i], x, n, mg):
                    continue
                add[nadd] = edge_id(P[i], x, n); nadd += 1
            if i < plen - 1:
                if not _chord_ok(x, P[i + 1], n, mg):
                    continue
                add[nadd] = edge_id(x, P[i + 1], n); nadd += 1
            if 0 <= i < plen - 1:
                rem[nrem] = edge_id(P[i], P[i + 1], n); nrem += 1
        else:                            # 2-opt: reverse P[i+1..j]
            kind = 4
            if plen < 5:
                continue
            i = np.random.randint(0, plen - 2)
            jmax = min(i + wmax, plen - 1)
            if jmax < i + 2:
                continue
            j = np.random.randint(i + 2, jmax + 1)
            a = P[i]
            c = P[i + 1]
            d = P[j]
            if not _chord_ok(a, d, n, mg):
                continue
            rem[nrem] = edge_id(a, c, n); nrem += 1
            add[nadd] = edge_id(a, d, n); nadd += 1
            if j < plen - 1:
                b = P[j + 1]
                if not _chord_ok(c, b, n, mg):
                    continue
                rem[nrem] = edge_id(d, b, n); nrem += 1
                add[nadd] = edge_id(c, b, n); nadd += 1
        dE, nt, nv = _eval(rem, nrem, add, nadd, off, idx, cov, T, dRk, S, core, B, Rs, mk, lut, tv,
                           stamp, stamp2, cur, tl, told, vl, dB)
        d = dE + lam * dN
        ok = d <= 0.0
        if not ok and temp > 0.0:
            ok = np.random.random() < np.exp(-d / temp)
        if not ok:
            _revert(T, tl, told, nt)
            continue
        acc += 1
        sdE += dE
        for t in range(nv):
            v = vl[t]
            B[v] += dB[v]
            Rs[v] = _lut(lut, B[v]) - tv[v]
        if kind == 1:
            P[i] = x
        elif kind == 2:
            for t in range(i, plen - 1):
                P[t] = P[t + 1]
            plen -= 1
        elif kind == 3:
            for t in range(plen, i + 1, -1):
                P[t] = P[t - 1]
            P[i + 1] = x
            plen += 1
        else:
            lo = i + 1
            hi = j
            while lo < hi:
                tmp = P[lo]
                P[lo] = P[hi]
                P[hi] = tmp
                lo += 1
                hi -= 1
    return plen, acc, sdE


class Annealer:
    """Holds the problem, objective state and the path for one image."""

    def __init__(self, img, setup, budget, use_real=True, lam=0.0, wmax=60, seed=1, calibrated=True, blur=True):
        self.blur = blur
        self.lp = lp = problem(img, setup)
        if calibrated:
            import calib
            lp.cov = calib.real_cov(lp)
        self.setup = setup
        self.S = lp.size
        self.P_obj = perceptual.Perceptual(lp)
        self.board = float(lp.board[0])
        self.th = float(lp.threads[0, 0])
        self.dRk = self.board - self.th
        self.lut = layers.lstar_lut()
        self.budget = budget
        self.use_real = use_real
        self.lam = lam
        self.wmax = wmax
        self.seed = seed
        N = self.P_obj.N
        k = np.fft.fftshift(np.fft.irfft2(self.P_obj.mtf, s=(N, N)))
        c = N // 2
        self.core = np.ascontiguousarray(k[c - 1:c + 2, c - 1:c + 2])
        S2 = self.S * self.S
        self.tv = self.P_obj.t_view.copy()
        if not blur:      # the solver's own per-pixel objective
            self.core = np.zeros((3, 3)); self.core[1, 1] = 1.0
            self.tv = lp.f_target[:, 0].copy()
        self.mk = self.P_obj.mask.astype(np.float64)
        self.stamp = np.zeros(S2, np.int32)
        self.stamp2 = np.zeros(S2, np.int32)
        self.cur = np.zeros(1, np.int64)
        self.tl = np.zeros(S2, np.int32)
        self.told = np.zeros(S2)
        self.vl = np.zeros(S2, np.int32)
        self.dB = np.zeros(S2)
        self.rp = occlusion.RealPiece(lp) if use_real else None
        self.delta = np.zeros(S2)
        self.first = True

    # -- state ------------------------------------------------------------
    def set_path(self, path):
        P = np.zeros(self.budget + 8, np.int64)
        P[:len(path)] = path
        self.P = P
        self.plen = len(path)

    def path(self):
        return self.P[:self.plen].copy()

    def _T(self):
        lp = self.lp
        T = np.ones(self.S * self.S)
        for a, b in zip(self.P[:self.plen - 1], self.P[1:self.plen]):
            e = geometry.edge_id(int(a), int(b), lp.nails)
            sl = slice(lp.off[e], lp.off[e + 1])
            T[lp.idx[sl]] *= 1.0 - lp.cov[sl]
        return T

    def _blur(self, R):
        return self.P_obj._blur(R, self.board) if self.blur else R.copy()

    def sync(self, real=True):
        """Rebuild T, delta (real - model) and B from the current path."""
        self.T = self._T()
        Rm = self.th + self.dRk * self.T
        if self.use_real and real:
            self.rp.T.fill(1.0)
            self.rp.add_path(0, self.path())
            Rr = self.rp.reflectance()
            self.delta = Rr - Rm
        R = Rm + self.delta
        self.B = self._blur(R)
        self.Rs = self.lut_view(self.B) - self.tv

    def refresh_tail(self):
        """Exact blur of the current state (keeps the core exact, refreshes the tail)."""
        R = self.th + self.dRk * self.T + self.delta
        self.B = self._blur(R)
        self.Rs = self.lut_view(self.B) - self.tv

    def lut_view(self, B):
        return np.interp(B, np.linspace(0, 1, layers.NLUT + 1), self.lut)

    def dL(self):
        R = self.th + self.dRk * self.T + self.delta
        return self.P_obj.dL(R)

    def run(self, nprop, temp, probs=(0.45, 0.10, 0.10, 0.35), seed=-1):
        lp = self.lp
        self.plen, acc, sdE = sa_run(
            self.P, self.plen, self.budget, nprop, float(temp), float(self.lam),
            np.asarray(probs, np.float64), lp.off, lp.idx, lp.cov, self.T, self.dRk, self.S,
            self.core, self.B, self.Rs, self.tv, self.mk, self.lut, lp.nails, lp.min_gap, self.stamp,
            self.stamp2, self.cur, self.tl, self.told, self.vl, self.dB, self.wmax, seed)
        return acc, sdE


def anneal(img, setup, budget, secs, start_path, T0, T1, lam=0.0, use_real=False, calibrated=True, blur=True,
           resync_s=6.0, chunk=30000, probs=(0.45, 0.10, 0.10, 0.35), seed=1, log=None,
           wmax=60):
    """Geometric cooling T0 -> T1 over `secs` seconds of wall time. Returns
    (path, Annealer)."""
    A = Annealer(img, setup, budget, use_real=use_real, lam=lam, wmax=wmax, seed=seed, calibrated=calibrated, blur=blur)
    A.set_path(np.asarray(start_path))
    A.sync()
    t0 = time.perf_counter()
    last_sync = t0
    first = True
    while True:
        el = time.perf_counter() - t0
        if el >= secs:
            break
        temp = T0 * (T1 / T0) ** (el / secs) if T1 > 0 else T0 * (1 - el / secs)
        acc, sdE = A.run(chunk, temp, probs, seed=seed if first else -1)
        first = False
        A.refresh_tail()
        if use_real and time.perf_counter() - last_sync > resync_s and el < secs - 2 * resync_s / 3:
            A.sync()
            last_sync = time.perf_counter()
        if log is not None:
            log(el, temp, acc, A.plen - 1, A.dL())
    if use_real:
        A.sync()
    return A.path(), A
