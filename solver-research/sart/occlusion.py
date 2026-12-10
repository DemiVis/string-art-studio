"""The real piece, kept up to date while a solver works.

The solver's model (transmission multiplies per chord pass, anti-aliased
line coverage on a 2.4 mm grid) has no average bias against the real
occlusion render, but its per-pixel coverage is off by ~0.03-0.04 (sd),
which in dark areas is several L*. Late in a solve the greedy chases those
model errors and runs past the best piece (E11). This class renders each
chord as an opaque strip of the real thread width at <= 0.1 mm, as the
physical score does, and reads the result back on the working grid:

    rp = RealPiece(lp)                 # lp: a grey layers.LayerProblem
    rp.add(k, a, b)                    # thread k, chord from nail a to nail b
    R = rp.reflectance()               # (S*S,) linear, box-averaged to the working grid

It equals `layers.simulate` box-averaged to the working grid. E11 found
that this quantity, seen through `perceptual.Perceptual`, has its minimum
at the physically best checkpoint on all 9 images where the greedy runs
past its best (and trivially on the other 2).
Memory: one float32 (S*m)^2 buffer per thread, m = ceil(pitch / 0.1 mm):
144 MB per thread at 600 mm / 250 px. `add` is cheap (~0.1 ms per chord);
`reflectance` / `transmission` read the whole buffer (~0.1-0.3 s), so call
them every few hundred chords, not per candidate. A solver that needs the
working-grid state after every chord keeps its own copy and refreshes the
pixels each chord touched with `read_back` (~1 ms).
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from . import physics
from .geometry import DEFAULT_OFFSET, nail_xy01


@nb.njit(cache=True)
def _read_back(T, threads, board, m, S, qs, k, Tw, Rc):
    """Box-average thread k's transmission and the composite reflectance
    over the m x m hi-res block of each working pixel in qs."""
    K = T.shape[0]
    inv = 1.0 / (m * m)
    acc = np.empty((m, m))
    for qi in range(qs.shape[0]):
        q = qs[qi]
        y = q // S
        x = q - y * S
        acc[:, :] = board
        st = 0.0
        for kk in range(K):           # thread by thread: contiguous rows of each buffer
            th = threads[kk]
            for a in range(m):
                row = T[kk, y * m + a]
                for b in range(m):
                    t = row[x * m + b]
                    acc[a, b] = acc[a, b] * t + th * (1.0 - t)
                    if kk == k:
                        st += t
        Tw[k, q] = st * inv
        Rc[q] = acc.sum() * inv


@nb.njit(cache=True)
def _lay(T, x0, y0, x1, y1, half, opacity, m, S, mark, out):
    """Render one chord into T as `physics._render_hires` does, and list in
    out[:count] the working pixels (m x m hi-res blocks) it touched.
    Returns count. `mark` (S*S, zeros) is scratch and left zeroed."""
    H, W = T.shape
    cnt = 0
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L == 0:
        return 0
    nx, ny = -dy / L, dx / L
    steep = abs(dx) < abs(dy)
    if not steep:
        ext = (half + 1.0) * L / abs(dx)
        ua, ub, lim, lim2 = min(x0, x1), max(x0, x1), W, H
    else:
        ext = (half + 1.0) * L / abs(dy)
        ua, ub, lim, lim2 = min(y0, y1), max(y0, y1), H, W
    for u in range(max(int(math.floor(ua)), 0), min(int(math.ceil(ub)), lim - 1) + 1):
        if not steep:
            vc = y0 + (u - x0) * dy / dx
        else:
            vc = x0 + (u - y0) * dx / dy
        for v in range(max(int(math.floor(vc - ext)), 0), min(int(math.ceil(vc + ext)), lim2 - 1) + 1):
            x, y = (u, v) if not steep else (v, u)
            d = abs((x - x0) * nx + (y - y0) * ny)
            c = min(d + 0.5, half) - max(d - 0.5, -half)
            if c > 0:
                if c > 1:
                    c = 1.0
                T[y, x] *= 1.0 - opacity * c
                q = (y // m) * S + x // m
                if mark[q] == 0:
                    mark[q] = 1
                    out[cnt] = q
                    cnt += 1
    for i in range(cnt):
        mark[out[i]] = 0
    return cnt


class RealPiece:
    def __init__(self, lp, opacity: float | None = None, max_px_mm: float = 0.1):
        if lp.C != 1:
            raise ValueError('RealPiece handles grey problems only')
        self.S = lp.size
        phys = lp.phys
        self.m = int(math.ceil(lp.pitch / min(max_px_mm, phys.thread_mm / 2)))
        self.n = self.S * self.m
        self.hmm = phys.diameter_mm / self.n
        self.half = 0.5 * phys.thread_mm / self.hmm
        self.opacity = phys.opacity if opacity is None else opacity
        self.threads = lp.threads[:, 0].astype(np.float64)
        self.board = float(lp.board[0])
        self.T = np.ones((lp.K, self.n, self.n), np.float32)
        xy = nail_xy01(lp.nails, getattr(lp, 'offset', DEFAULT_OFFSET), lp.angles) * phys.diameter_mm
        self.px = xy / self.hmm - 0.5
        self._mark = self._out = None

    def add(self, k, a, b):
        """Lay one chord of thread k from nail a to nail b. Returns the
        working pixels it touched (int64 indices into the (S*S,) grid)."""
        p, q = self.px[int(a)], self.px[int(b)]
        if self._mark is None:
            self._mark = np.zeros(self.S * self.S, np.uint8)
            self._out = np.empty(self.S * self.S, np.int64)
        c = _lay(self.T[k], p[0], p[1], q[0], q[1], self.half, self.opacity, self.m, self.S,
                 self._mark, self._out)
        return self._out[:c].copy()

    def add_path(self, k, path):
        path = np.asarray(path)
        if len(path) < 2:
            return
        a, b = self.px[path[:-1]], self.px[path[1:]]
        physics._render_hires(self.T[k], a[:, 0].copy(), a[:, 1].copy(), b[:, 0].copy(),
                              b[:, 1].copy(), self.half, self.opacity)

    def reflectance(self):
        """Linear reflectance of the piece, composited bottom to top per
        hi-res pixel, box-averaged to the working grid: (S*S,)."""
        acc = np.full((self.n, self.n), self.board, np.float32)
        for k in range(self.T.shape[0]):
            acc *= self.T[k]
            acc += np.float32(self.threads[k]) * (1.0 - self.T[k])
        return physics._box_down(acc, self.m).ravel()

    def transmission(self):
        """Per-thread transmission box-averaged to the working grid: (K, S*S)."""
        return np.stack([physics._box_down(t, self.m).ravel() for t in self.T])

    def read_back(self, k, qs, Tw, Rc):
        """Refresh, in place, thread k's working-grid transmission Tw[k] and
        the reflectance Rc on working pixels qs (int64 indices into the
        (S*S,) grid), e.g. the pixels `add` says a thread-k chord touched.
        Each value equals what `transmission` / `reflectance` give there (up
        to their float32 rounding)."""
        _read_back(self.T, self.threads, self.board, self.m, self.S,
                   np.asarray(qs, np.int64), int(k), Tw, Rc)
