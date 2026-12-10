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
`value_and_grad` costs two FFT pairs on a 2S x 2S grid (~15 ms at S = 250).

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
    radius, as in the physical score (0.97)."""

    def __init__(self, lp, distance_mm: float = 2000.0, mask_frac: float = 0.97):
        if lp.C != 1:
            raise ValueError('Perceptual handles grey problems only')
        S = lp.size
        self.S, self.N, self.o = S, 2 * S, S // 2
        self.pitch = lp.pitch
        self.board = float(lp.board[0])
        self.mtf = physics.hvs_mtf(self.N, lp.pitch, distance_mm)
        mask = physics.board_mask(S, mask_frac)
        self.mask = mask.ravel()
        self.n_mask = int(self.mask.sum())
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
        """Masked perceived error (L*/100 units), (S*S,), zero outside the mask."""
        return (self.view(R) - self.t_view) * self.mask

    def error(self, R) -> float:
        """Sum of squared perceived error over the mask (L*/100 units)."""
        e = self.residual(R)
        return float(np.dot(e, e))

    def dL(self, R) -> float:
        """Estimated perceived L* RMSE (0-100 scale), comparable to dL_rmse."""
        return 100.0 * math.sqrt(self.error(R) / self.n_mask)

    def value_and_grad(self, R):
        """(error(R), grad(R)) with one forward blur."""
        B = self._blur(R, self.board)
        e = (physics.linear_to_lstar(B) - self.t_view) * self.mask
        return float(np.dot(e, e)), 2.0 * self._blur(e * _lstar_deriv(B), 0.0)

    def grad(self, R):
        """Gradient of error() with respect to R, (S*S,). The blur is
        symmetric and the outside padding is a constant, so the adjoint of
        the blur is the blur of the zero-padded field."""
        B = self._blur(R, self.board)
        e = (physics.linear_to_lstar(B) - self.t_view) * self.mask
        return 2.0 * self._blur(e * _lstar_deriv(B), 0.0)
