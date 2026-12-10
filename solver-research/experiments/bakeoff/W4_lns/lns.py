"""Ruin-and-recreate (large neighbourhood search) on the REAL rendered piece.

State: per thread a hi-res (0.1 mm) transmission kept as (P, Z): P = product of the non-zero
chord factors, Z = number of chords that fully block the pixel (factor < ZERO).  Opaque thread
makes factors exactly 0, so plain division cannot remove a chord; with the count it can.
Working-grid per-thread transmission Tw and composite reflectance Rc are read back exactly for
every pixel a chord touches (footprint dilated by one pixel).

Move: remove a segment of L consecutive chords of one thread (random, or centred on the chord
carrying most eye-blurred error), rebuild it between its two fixed nails with the eye-blurred
greedy of clg.py (gain from the real state, g refreshed every `g_every` chords; last two
chords picked jointly so the path reconnects), accept iff the real piece's eye-blurred error
(Perceptual.dL of the exact read-back) drops, else roll back.
"""
from __future__ import annotations
import os, sys, math, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_v, '1')    # BLAS threads make np.dot 10x slower on this loaded machine
import numpy as np
import numba as nb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'E_twotone'))
from common import (layers, geometry, occlusion, perceptual, physics, problem, solver, testset, SETUPS)  # noqa
import clg  # noqa
from clg import gain_perc, calib_h
from sart.geometry import edge_id, nail_gap, nail_xy01
from sart.perceptual import _lstar_deriv
from sart.layers import _slope

ZERO = 1e-4


@nb.njit(cache=True)
def render(P, Z, ax, ay, bx, by, half, opacity, sign):
    """Like physics._render_hires, but on (P, Z) and reversible (sign +1 add, -1 remove)."""
    H, W = P.shape
    for k in range(ax.shape[0]):
        x0, y0, x1, y1 = ax[k], ay[k], bx[k], by[k]
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L == 0:
            continue
        nx, ny = -dy / L, dx / L
        if abs(dx) >= abs(dy):
            ext = (half + 1.0) * L / abs(dx)
            xa, xb = int(math.floor(min(x0, x1))), int(math.ceil(max(x0, x1)))
            for x in range(max(xa, 0), min(xb, W - 1) + 1):
                yc = y0 + (x - x0) * dy / dx
                for y in range(max(int(math.floor(yc - ext)), 0), min(int(math.ceil(yc + ext)), H - 1) + 1):
                    d = abs((x - x0) * nx + (y - y0) * ny)
                    c = min(d + 0.5, half) - max(d - 0.5, -half)
                    if c > 0:
                        if c > 1:
                            c = 1.0
                        f = 1.0 - opacity * c
                        if f < ZERO:
                            Z[y, x] += sign
                        elif sign > 0:
                            P[y, x] *= f
                        else:
                            P[y, x] /= f
        else:
            ext = (half + 1.0) * L / abs(dy)
            ya, yb = int(math.floor(min(y0, y1))), int(math.ceil(max(y0, y1)))
            for y in range(max(ya, 0), min(yb, H - 1) + 1):
                xc = x0 + (y - y0) * dx / dy
                for x in range(max(int(math.floor(xc - ext)), 0), min(int(math.ceil(xc + ext)), W - 1) + 1):
                    d = abs((x - x0) * nx + (y - y0) * ny)
                    c = min(d + 0.5, half) - max(d - 0.5, -half)
                    if c > 0:
                        if c > 1:
                            c = 1.0
                        f = 1.0 - opacity * c
                        if f < ZERO:
                            Z[y, x] += sign
                        elif sign > 0:
                            P[y, x] *= f
                        else:
                            P[y, x] /= f


@nb.njit(cache=True)
def _upd(P, Z, kth, y, x, f, sign, thr, board, m, S, Tw, Rc, inv):
    K = P.shape[0]
    old = 0.0 if Z[kth, y, x] > 0 else P[kth, y, x]
    if f < ZERO:
        Z[kth, y, x] += sign
    elif sign > 0:
        P[kth, y, x] *= f
    else:
        P[kth, y, x] /= f
    new = 0.0 if Z[kth, y, x] > 0 else P[kth, y, x]
    dt = new - old
    if dt != 0.0:
        below = board
        for j in range(kth):
            t = 0.0 if Z[j, y, x] > 0 else P[j, y, x]
            below = below * t + thr[j] * (1.0 - t)
        above = 1.0
        for j in range(kth + 1, K):
            t = 0.0 if Z[j, y, x] > 0 else P[j, y, x]
            above *= t
        q = (y // m) * S + x // m
        Tw[kth, q] += dt * inv
        Rc[q] += above * (below - thr[kth]) * dt * inv


@nb.njit(cache=True)
def render2(P, Z, kth, ax, ay, bx, by, half, opacity, sign, thr, board, m, S, Tw, Rc):
    """Add (sign +1) or remove (-1) chords of thread kth on the hi-res state and update the
    working-grid per-thread transmission Tw and composite reflectance Rc exactly (incrementally)."""
    H = P.shape[1]
    W = P.shape[2]
    inv = 1.0 / (m * m)
    for k in range(ax.shape[0]):
        x0, y0, x1, y1 = ax[k], ay[k], bx[k], by[k]
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L == 0:
            continue
        nx, ny = -dy / L, dx / L
        if abs(dx) >= abs(dy):
            ext = (half + 1.0) * L / abs(dx)
            xa, xb = int(math.floor(min(x0, x1))), int(math.ceil(max(x0, x1)))
            for x in range(max(xa, 0), min(xb, W - 1) + 1):
                yc = y0 + (x - x0) * dy / dx
                for y in range(max(int(math.floor(yc - ext)), 0), min(int(math.ceil(yc + ext)), H - 1) + 1):
                    d = abs((x - x0) * nx + (y - y0) * ny)
                    c = min(d + 0.5, half) - max(d - 0.5, -half)
                    if c > 0:
                        if c > 1:
                            c = 1.0
                        _upd(P, Z, kth, y, x, 1.0 - opacity * c, sign, thr, board, m, S, Tw, Rc, inv)
        else:
            ext = (half + 1.0) * L / abs(dy)
            ya, yb = int(math.floor(min(y0, y1))), int(math.ceil(max(y0, y1)))
            for y in range(max(ya, 0), min(yb, H - 1) + 1):
                xc = x0 + (y - y0) * dx / dy
                for x in range(max(int(math.floor(xc - ext)), 0), min(int(math.ceil(xc + ext)), W - 1) + 1):
                    d = abs((x - x0) * nx + (y - y0) * ny)
                    c = min(d + 0.5, half) - max(d - 0.5, -half)
                    if c > 0:
                        if c > 1:
                            c = 1.0
                        _upd(P, Z, kth, y, x, 1.0 - opacity * c, sign, thr, board, m, S, Tw, Rc, inv)


@nb.njit(cache=True)
def read_back(P, Z, threads, board, m, S, qs, k, Tw, Rc):
    """Recompute Tw[k, q] and Rc[q] for working pixels qs from the hi-res state."""
    K = P.shape[0]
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
                    t = 0.0 if Z[kk, a, b] > 0 else P[kk, a, b]
                    acc = acc * t + threads[kk] * (1.0 - t)
                sr += acc
                t = 0.0 if Z[k, a, b] > 0 else P[k, a, b]
                st += t
        Tw[k, q] = st * inv
        Rc[q] = sr * inv


@nb.njit(cache=True)
def footprint(edges, off, idx, S, mark):
    """Working pixels touched by the edges, dilated by one pixel (4-neighbourhood)."""
    mark[:] = 0
    for i in range(edges.shape[0]):
        e = edges[i]
        for p in range(off[e], off[e + 1]):
            q = idx[p]
            mark[q] = 1
            y = q // S
            x = q - y * S
            if x > 0:
                mark[q - 1] = 1
            if x < S - 1:
                mark[q + 1] = 1
            if y > 0:
                mark[q - S] = 1
            if y < S - 1:
                mark[q + S] = 1
    return np.flatnonzero(mark)


@nb.njit(cache=True)
def best_move_n(k, at, n, min_gap, used_k, off, idx, cov, Tw, threads, board, g, s, h, lam, w, noise,
                forbid):
    best = -1e300
    bj = -1
    for j in range(n):
        if j == at or nail_gap(at, j, n) < min_gap or j == forbid:
            continue
        e = edge_id(at, j, n)
        if used_k[e]:
            continue
        gn = _gp(e, k, off, idx, cov, Tw, threads, board, g, s, h, lam, w)
        gn = gn * noise[j] if gn > 0 else gn / noise[j]
        if gn > best:
            best = gn
            bj = j
    return best, bj


@nb.njit(cache=True)
def _gp(e, k, off, idx, cov, Tw, threads, board, g, s, h, lam, w):
    out = 0.0
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        if w[q] == 0:
            continue
        dR = -_slope(Tw, q, k, threads, board) * Tw[k, q] * cov[p]
        c = -(g[q] * dR + h * s[q] * dR * dR)
        out += c if c > 0 else lam * c
    return out


@nb.njit(cache=True)
def best_via(k, at, B, n, min_gap, used_k, off, idx, cov, Tw, threads, board, g, s, h, lam, w, noise):
    """Intermediate nail j for the last two chords at -> j -> B."""
    best = -1e300
    bj = -1
    for j in range(n):
        if j == at or j == B or nail_gap(at, j, n) < min_gap or nail_gap(j, B, n) < min_gap:
            continue
        e1 = edge_id(at, j, n)
        e2 = edge_id(j, B, n)
        if used_k[e1] or used_k[e2]:
            continue
        gn = _gp(e1, k, off, idx, cov, Tw, threads, board, g, s, h, lam, w) + \
            _gp(e2, k, off, idx, cov, Tw, threads, board, g, s, h, lam, w)
        gn = gn * noise[j] if gn > 0 else gn / noise[j]
        if gn > best:
            best = gn
            bj = j
    return best, bj


@nb.njit(cache=True)
def top_via(k, a, B, n, min_gap, used_k, off, idx, cov, Tw, threads, board, g, s, h, lam, w, m):
    """The m best intermediate nails j for a -> j -> B by first-order gain (descending)."""
    gains = np.full(n, -1e300)
    for j in range(n):
        if j == a or j == B or nail_gap(a, j, n) < min_gap or nail_gap(j, B, n) < min_gap:
            continue
        e1 = edge_id(a, j, n)
        e2 = edge_id(j, B, n)
        if used_k[e1] or used_k[e2]:
            continue
        gains[j] = _gp(e1, k, off, idx, cov, Tw, threads, board, g, s, h, lam, w) + \
            _gp(e2, k, off, idx, cov, Tw, threads, board, g, s, h, lam, w)
    order = np.argsort(-gains)
    return order[:m], gains[order[:m]]


@nb.njit(cache=True)
def chord_scores(path, n, off, idx, err):
    """Eye-error mass under each chord of a path (mean of err over its pixels)."""
    out = np.zeros(path.shape[0] - 1)
    for i in range(path.shape[0] - 1):
        e = edge_id(path[i], path[i + 1], n)
        s = 0.0
        c = 0
        for p in range(off[e], off[e + 1]):
            s += err[idx[p]]
            c += 1
        out[i] = s / max(c, 1)
    return out


class LNS:
    def __init__(self, img, setup, paths, g_every=4, seed=0, dist=2000.0):
        self.lp = lp = problem(img, setup)
        self.obj = perceptual.Perceptual(lp, distance_mm=dist)
        self.S, self.K, self.n = lp.size, lp.K, lp.nails
        phys = lp.phys
        self.m = int(math.ceil(lp.pitch / min(0.1, phys.thread_mm / 2)))
        self.N = self.S * self.m
        hmm = phys.diameter_mm / self.N
        self.half = 0.5 * phys.thread_mm / hmm
        self.opacity = float(phys.opacity)
        xy = nail_xy01(lp.nails, getattr(lp, 'offset', geometry.DEFAULT_OFFSET), lp.angles) * phys.diameter_mm
        self.px = xy / hmm - 0.5
        self.P = np.ones((self.K, self.N, self.N), np.float32)
        self.Z = np.zeros((self.K, self.N, self.N), np.uint8)
        self.thr = lp.threads[:, 0].copy()
        self.board = float(lp.board[0])
        self.Tw = lp.new_T()
        self.Rc = np.full(self.S * self.S, self.board)
        self.h = calib_h(self.obj)
        self.mark = np.zeros(self.S * self.S, np.uint8)
        self.g_every = g_every
        self.rng = np.random.default_rng(seed)
        self.paths = [np.asarray(p, np.int64).copy() for p in paths]
        self.used = np.zeros((self.K, lp.E), np.uint8)
        for k, p in enumerate(self.paths):
            self.render_path(k, p, +1)
            for a, b in zip(p[:-1], p[1:]):
                self.used[k, edge_id(int(a), int(b), self.n)] = 1
        self.cur = self.obj.dL(self.Rc)
        self.t_fft = 0.0

    # ── real piece ───────────────────────────────────────────────────────
    def render_path(self, k, p, sign):
        p = np.asarray(p)
        if len(p) < 2:
            return
        a, b = self.px[p[:-1]], self.px[p[1:]]
        render2(self.P, self.Z, k, a[:, 0].copy(), a[:, 1].copy(), b[:, 0].copy(), b[:, 1].copy(),
                self.half, self.opacity, sign, self.thr, self.board, self.m, self.S, self.Tw, self.Rc)

    def edges(self, p):
        p = np.asarray(p)
        a, b = p[:-1], p[1:]
        return np.array([edge_id(int(x), int(y), self.n) for x, y in zip(a, b)], np.int64)

    def readback(self, qs):
        for k in range(self.K):
            read_back(self.P, self.Z, self.thr, self.board, self.m, self.S, qs, k, self.Tw, self.Rc)

    def resync(self):
        self.readback(np.arange(self.S * self.S, dtype=np.int64))

    def touch(self, edges):
        lp = self.lp
        return footprint(edges, lp.off, lp.idx, self.S, self.mark)

    def percept(self):
        o = self.obj
        B = o._blur(self.Rc, o.board)
        e = (physics.linear_to_lstar(B) - o.t_view) * o.mask
        d = _lstar_deriv(B)
        return 2.0 * o._blur(e * d, 0.0), d * d * o.mask

    # ── move ─────────────────────────────────────────────────────────────
    def pick(self, L, mode):
        """thread k, start position i, with i >= 1 and i + L <= len-1 (both nails fixed)."""
        lens = np.array([len(p) - 1 for p in self.paths], float)
        k = int(self.rng.choice(self.K, p=lens / lens.sum()))
        p = self.paths[k]
        N = len(p) - 1
        L = min(L, N - 1)
        if L < 3:
            return None
        if mode == 'err':
            o = self.obj
            B = o._blur(self.Rc, o.board)
            e = ((physics.linear_to_lstar(B) - o.t_view) * o.mask) ** 2
            sc = chord_scores(p, self.n, self.lp.off, self.lp.idx, e)
            pr = sc / sc.sum()
            c = int(self.rng.choice(len(sc), p=pr))
            i = c - int(self.rng.integers(0, L))
        else:
            i = int(self.rng.integers(1, N - L + 1))
        i = int(np.clip(i, 1, N - L))
        return k, i, L

    def move(self, k, i, L, sigma=0.0, lam=1.0, dL_L=0):
        lp = self.lp
        p = self.paths[k]
        old = p[i:i + L + 1].copy()
        A, B = int(old[0]), int(old[-1])
        e_old = self.edges(old)
        self.render_path(k, old, -1)
        self.used[k, e_old] = 0
        g, s = self.percept()
        new = [A]
        e_new = []
        at = A
        noise = np.ones(self.n)
        Ln = L + dL_L
        steps = Ln - 2
        for t in range(steps):
            if sigma > 0:
                noise = np.exp(sigma * self.rng.standard_normal(self.n))
            gn, j = best_move_n(k, at, self.n, lp.min_gap, self.used[k], lp.off, lp.idx, lp.cov, self.Tw,
                                lp.threads, lp.board, g, s, self.h, lam, lp.w, noise, -1)
            if j < 0:
                break
            self._add(k, at, j, new, e_new)
            at = j
            if (t + 1) % self.g_every == 0:
                g, s = self.percept()
        if sigma > 0:
            noise = np.exp(sigma * self.rng.standard_normal(self.n))
        # reconnect to B through one intermediate nail (last two chords chosen jointly)
        gn, j = best_via(k, at, B, self.n, lp.min_gap, self.used[k], lp.off, lp.idx, lp.cov, self.Tw,
                         lp.threads, lp.board, g, s, self.h, lam, lp.w, noise)
        ok = j >= 0
        if ok:
            self._add(k, at, j, new, e_new)
            self._add(k, j, B, new, e_new)
        if ok:
            val = self.obj.dL(self.Rc)
        else:
            val = 1e9
        if val < self.cur - 1e-9:
            self.cur = val
            self.paths[k] = np.concatenate([p[:i], np.array(new, np.int64), p[i + L + 1:]])
            return True, self.cur
        # rollback
        e_new = np.array(e_new, np.int64)
        if len(e_new):
            self.render_path(k, np.array(new), -1)
            self.used[k, e_new] = 0
        self.render_path(k, old, +1)
        self.used[k, e_old] = 1
        return False, val

    def node_move(self, k, i, topm=4):
        """Replace the interior nail path[k][i] by the best of the top-m first-order candidates,
        each tried on the real piece. Returns (accepted, gain)."""
        lp = self.lp
        p = self.paths[k]
        a, x, b = int(p[i - 1]), int(p[i]), int(p[i + 1])
        ea, eb = edge_id(a, x, self.n), edge_id(x, b, self.n)
        self._rm(k, a, x)
        self._rm(k, x, b)
        g, s = self.percept()
        js, gs = top_via(k, a, b, self.n, lp.min_gap, self.used[k], lp.off, lp.idx, lp.cov, self.Tw, lp.threads,
                         lp.board, g, s, self.h, 1.0, lp.w, topm + 1)
        before = self.cur
        for j in js:
            j = int(j)
            if j == x:
                continue
            tmp1, tmp2 = [], []
            self._add(k, a, j, tmp1, tmp2)
            self._add(k, j, b, tmp1, tmp2)
            v = self.obj.dL(self.Rc)
            if v < self.cur - 1e-9:
                self.cur = v
                p[i] = j
                return True, before - v
            self._rm(k, a, j)
            self._rm(k, j, b)
        self._add(k, a, x, [], [])
        self._add(k, x, b, [], [])
        return False, 0.0

    def _rm(self, k, a, b):
        pa, pb = self.px[a], self.px[b]
        render2(self.P, self.Z, k, np.array([pa[0]]), np.array([pa[1]]), np.array([pb[0]]),
                np.array([pb[1]]), self.half, self.opacity, -1, self.thr, self.board, self.m, self.S,
                self.Tw, self.Rc)
        self.used[k, edge_id(int(a), int(b), self.n)] = 0

    def _add(self, k, a, b, new, e_new):
        pa, pb = self.px[a], self.px[b]
        render2(self.P, self.Z, k, np.array([pa[0]]), np.array([pa[1]]), np.array([pb[0]]),
                np.array([pb[1]]), self.half, self.opacity, 1, self.thr, self.board, self.m, self.S,
                self.Tw, self.Rc)
        e = edge_id(int(a), int(b), self.n)
        self.used[k, e] = 1
        new.append(b)
        e_new.append(e)


def parse_sizes(sizes):
    return list(sizes)


def run(img, setup, paths, seconds, Ls=(8, 16, 32, 64), sigmas=(0.0, 0.2), mode='mix', g_every=4, seed=0,
        trace=None, verbose=False, lam=1.0, lns=None):
    """LNS on `paths` for `seconds` of wall time. trace: list to append (t, dL_est) after each
    accepted move. Returns new paths, the LNS object and per-(L, sigma) stats
    [tries, accepts, total gain, seconds]."""
    lns = lns or LNS(img, setup, paths, g_every=g_every, seed=seed)
    t0 = time.perf_counter()
    d0 = lns.cur
    if trace is not None:
        trace.append((0.0, lns.cur))
    st = {}
    n = 0
    while time.perf_counter() - t0 < seconds:
        L = int(lns.rng.choice(Ls))
        sg = float(lns.rng.choice(sigmas))
        md = mode if mode != 'mix' else ('err' if lns.rng.random() < 0.5 else 'rand')
        pk = lns.pick(L, md)
        if pk is None:
            continue
        k, i, L = pk
        t1 = time.perf_counter()
        before = lns.cur
        ok, val = lns.move(k, i, L, sigma=sg, lam=lam)
        a = st.setdefault((L, sg, md), [0, 0, 0.0, 0.0])
        a[0] += 1
        a[3] += time.perf_counter() - t1
        n += 1
        if ok:
            a[1] += 1
            a[2] += before - lns.cur
            if trace is not None:
                trace.append((time.perf_counter() - t0, lns.cur))
        if verbose and n % 25 == 0:
            print(f"  t={time.perf_counter() - t0:6.1f} tries {n} dL {lns.cur:.3f} (start {d0:.3f})", flush=True)
    return [np.asarray(p, np.int64) for p in lns.paths], lns, st


def run_nodes(lns, seconds, topm=2, trace=None, t0=None, sel='mix', ckpts=None, snaps=None, stats=None,
              levels=None):
    """Passes of single-node replacements (path preserving), real-piece acceptance.
    Each pass visits every interior node once in random order (nodes whose neighbourhood already
    failed at this level are skipped). A pass with (almost) no accepts escalates the number of
    first-order candidates tried per node: `levels` (default (topm,)), e.g. (2, 6, 16).
    ckpts/snaps: seconds at which to store a copy of the paths in `snaps` (list of (t, est, paths))."""
    t0 = t0 or time.perf_counter()
    levels = list(levels or [topm])
    lv = 0
    failed = [set() for _ in levels]
    ck = sorted(ckpts or [])
    tries = acc = 0
    log = []

    def tick():
        el = time.perf_counter() - t0
        while ck and el >= ck[0]:
            snaps.append((ck.pop(0), lns.cur, [np.asarray(p).copy() for p in lns.paths]))
        return el >= seconds

    done = False
    while not done:
        nodes = [(k, i) for k in range(lns.K) for i in range(1, len(lns.paths[k]) - 1)]
        lns.rng.shuffle(nodes)
        pass_acc = 0
        for k, i in nodes:
            if tick():
                done = True
                break
            p = lns.paths[k]
            key = (k, int(p[i - 1]), int(p[i]), int(p[i + 1]))
            if key in failed[lv]:
                continue
            ok, gain = lns.node_move(k, i, levels[lv])
            tries += 1
            acc += ok
            pass_acc += ok
            if stats is not None:
                a = stats.setdefault(levels[lv], [0, 0, 0.0])
                a[0] += 1
                a[1] += ok
                a[2] += gain
            if ok:
                if trace is not None:
                    trace.append((time.perf_counter() - t0, lns.cur))
            else:
                failed[lv].add(key)
        if not done:
            log.append((time.perf_counter() - t0, levels[lv], pass_acc, lns.cur))
            if pass_acc <= max(1, len(nodes) // 500):
                if lv + 1 < len(levels):
                    lv += 1
                else:
                    break           # converged at the last level
    return tries, acc, log
