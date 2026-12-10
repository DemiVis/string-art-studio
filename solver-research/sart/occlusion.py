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
them every few hundred chords, not per candidate.
"""
from __future__ import annotations

import math

import numpy as np

from . import physics
from .geometry import DEFAULT_OFFSET, nail_xy01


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

    def add(self, k, a, b):
        """Lay one chord of thread k from nail a to nail b."""
        p, q = self.px[int(a)], self.px[int(b)]
        physics._render_hires(self.T[k], np.array([p[0]]), np.array([p[1]]), np.array([q[0]]),
                              np.array([q[1]]), self.half, self.opacity)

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
