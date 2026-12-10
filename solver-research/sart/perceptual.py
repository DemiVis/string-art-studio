"""What the eye sees, on the solver's working grid: an eye-blurred
lightness error of the solver's own model, and its gradient.

The solver's built-in objective is per-pixel L* error with no eye blur.
The physical score (`layers.evaluate`) blurs the piece with the eye's
low-pass (Nasanen, at a viewing distance) in linear light before taking L*.
This module applies that same eye model to the working-grid model, so a
solver can measure, and optimise, the perceived error cheaply:

    obj = Perceptual(lp)                      # lp: a grey layers.LayerProblem
    R = layers.composite(lp, T)[:, 0]         # linear reflectance, (S*S,)
    obj.dL(R)                                 # estimated perceived L* RMSE (0-100)
    g = obj.grad(R)                           # d(sum sq. error)/dR, (S*S,)

For a chord that changes reflectance by dR on its pixels, sum(g * dR) is
the first-order change in the error (negative = better). The blur is a
convolution, so the gradient is one more blur of the weighted residual:
`value_and_grad` and `terms` cost two FFT pairs on a 2S x 2S grid.

Grey (one channel) only.
"""
from __future__ import annotations

import math

import numpy as np

from . import physics


def _lstar_deriv(y):
    """d(L*/100)/dY for linear Y (matches physics.linear_to_lstar)."""
    y = np.maximum(np.asarray(y, np.float64), 1e-12)
    return np.where(y > 216 / 24389, (1.16 / 3.0) * np.cbrt(y) ** -2, (24389 / 27) / 100.0)


class Perceptual:
    """Eye-blurred lightness error of a working-grid reflectance image.

    lp: a grey `layers.LayerProblem` (its target, board tone, grid and
    pitch are used). distance_mm: viewing distance of the eye model.
    mask_frac: the error is taken inside this fraction of the board
    radius, as in the physical score (0.97). weights: optional
    non-negative (S*S,) importance per working pixel; the error is then
    sum(w * e^2) and dL its weighted RMSE (without weights, w is the
    mask)."""

    def __init__(self, lp, distance_mm: float = 2000.0, mask_frac: float = 0.97,
                 weights=None):
        if lp.C != 1:
            raise ValueError('Perceptual handles grey problems only')
        S = lp.size
        self.S, self.N, self.o = S, 2 * S, S // 2
        self.pitch = lp.pitch
        self.board = float(lp.board[0])
        self.mtf = physics.hvs_mtf(self.N, lp.pitch, distance_mm)
        mask = physics.board_mask(S, mask_frac)
        self.mask = mask.ravel()
        self.w = self.mask.astype(np.float64)
        if weights is not None:
            w = np.asarray(weights, np.float64).ravel()
            if w.shape != (S * S,) or np.any(w < 0):
                raise ValueError(f'weights: {S * S} non-negative values (the working grid)')
            self.w = self.w * w
        self.n_mask = float(self.w.sum())
        if self.n_mask <= 0:
            raise ValueError('weights: all zero inside the board')
        # target: the photo inside the board circle, bare board outside (as
        # the physical score frames it), seen through the same eye model
        t = np.asarray(lp.target_srgb, np.float64).reshape(S, S).copy()
        c = (S - 1) / 2.0
        yy, xx = np.mgrid[0:S, 0:S]
        t[(xx - c) ** 2 + (yy - c) ** 2 > c * c] = physics.linear_to_srgb(self.board)
        self.t_view = physics.linear_to_lstar(self._blur(physics.srgb_to_linear(t).ravel(),
                                                         self.board))

    def _blur(self, x, pad):
        """Eye blur of an (S*S,) image, padded outside with `pad`."""
        S, N, o = self.S, self.N, self.o
        buf = np.full((N, N), pad, np.float64)
        buf[o:o + S, o:o + S] = np.asarray(x, np.float64).reshape(S, S)
        out = np.fft.irfft2(np.fft.rfft2(buf) * self.mtf, s=(N, N))[o:o + S, o:o + S]
        return out.ravel()

    def view(self, R):
        """Perceived L*/100 of linear reflectance R, (S*S,)."""
        return physics.linear_to_lstar(self._blur(R, self.board))

    def residual(self, R):
        """Perceived error (L*/100 units), (S*S,), zero outside the mask;
        unweighted (for display; the weights act in error/dL/terms)."""
        return (self.view(R) - self.t_view) * self.mask

    def error(self, R) -> float:
        """Weighted sum of squared perceived error (L*/100 units)."""
        e = self.view(R) - self.t_view
        return float(np.dot(self.w * e, e))

    def dL(self, R) -> float:
        """Estimated perceived L* RMSE (0-100 scale), comparable to dL_rmse
        (weighted RMSE if there are weights)."""
        return 100.0 * math.sqrt(self.error(R) / self.n_mask)

    def value_and_grad(self, R):
        """(error(R), grad(R)) with one forward blur."""
        v, g, _ = self.terms(R)
        return v, g

    def grad(self, R):
        """Gradient of error() with respect to R, (S*S,). The blur is
        symmetric and the outside padding is a constant, so the adjoint of
        the blur is the blur of the zero-padded field."""
        return self.terms(R)[1]

    def terms(self, R):
        """(error, gradient, curvature weights) at R. A change dR changes
        the error by about sum(g * dR) + h * sum(s * dR^2), where
        s = w * L*'(B)^2 and h the blur's self-overlap (`line_overlap`):
        the first-order term plus the diagonal of the second-order one."""
        B = self._blur(R, self.board)
        d = _lstar_deriv(B)
        r = physics.linear_to_lstar(B) - self.t_view
        we = self.w * r
        return float(np.dot(we, r)), 2.0 * self._blur(we * d, 0.0), self.w * d * d

    def line_overlap(self) -> float:
        """sum((K x)^2) / sum(x^2) for x a straight line one working pixel
        wide across the middle 68 % of the grid, K the eye blur: how much
        of a thin line's own change in error survives the blur (the h of
        `terms`)."""
        S = self.S
        x = np.zeros((S, S))
        m = round(0.16 * S)
        x[S // 2, m:S - m] = 1.0
        b = self._blur(x.ravel(), 0.0)
        return float(np.dot(b, b) / np.dot(x.ravel(), x.ravel()))
