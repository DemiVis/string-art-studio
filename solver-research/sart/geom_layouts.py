"""Nail layouts on a circular board: absolute nail angles (radians), in
increasing order, for core.Problem(angles=...) and metrics.evaluate(angles=...).

* uniform   -- the app's layout (nail 0 at the top, equal spacing).
* jittered  -- uniform plus independent angular jitter of up to +-frac of
               the spacing (frac < 0.5 keeps the order and a minimum gap).
* edge_adaptive -- denser where the image's edges *need chord endpoints*:
               a chord can render an edge at p only if it runs along the edge
               tangent through p, and that line meets the rim at two angles.
               Every edge pixel votes (gradient magnitude) for those two rim
               angles; nail density = (1 - lam) * uniform + lam * votes.
* density_layout -- inverse-CDF placement for any angular density, with the
               spacing clamped to [min_frac, max_frac] x the uniform spacing.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .geometry import DEFAULT_OFFSET, nail_angles
from . import physics


def uniform(n: int, offset: float = DEFAULT_OFFSET) -> np.ndarray:
    return nail_angles(n, offset)


def jittered(n: int, frac: float = 0.3, seed: int = 0, offset: float = DEFAULT_OFFSET) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return nail_angles(n, offset) + rng.uniform(-frac, frac, n) * (2 * np.pi / n)


def _circ_smooth(h, sigma_bins):
    return ndimage.gaussian_filter1d(h, sigma_bins, mode='wrap')


def density_layout(n: int, density: np.ndarray, min_frac: float = 0.5, max_frac: float = 2.0,
                   offset: float = DEFAULT_OFFSET) -> np.ndarray:
    """Nail angles whose local spacing follows 1 / density.

    density: values on len(density) equal bins over [offset, offset + 2 pi).
    Spacing is clamped to [min_frac, max_frac] x the uniform spacing by
    clipping the normalised density to [1/max_frac, 1/min_frac] (iterated,
    since clipping changes the normalisation)."""
    d = np.asarray(density, np.float64).clip(1e-12, None)
    for _ in range(50):
        d = d / d.mean()
        c = d.clip(1.0 / max_frac, 1.0 / min_frac)
        if np.allclose(c, d):
            break
        d = c
    d = d / d.mean()
    B = len(d)
    cdf = np.r_[0.0, np.cumsum(d)] / d.sum()               # at bin edges
    edges = np.linspace(0, 2 * np.pi, B + 1)
    q = (np.arange(n) + 0.5) / n
    return offset + np.interp(q, cdf, edges)


def edge_votes(img_srgb: np.ndarray, bins: int = 1440, blur_px: float | None = None,
               offset: float = DEFAULT_OFFSET) -> np.ndarray:
    """Angular histogram of rim points that edge-tangent lines hit."""
    S = img_srgb.shape[0]
    L = physics.linear_to_lstar(physics.srgb_to_linear(img_srgb))
    L = ndimage.gaussian_filter(L, blur_px if blur_px is not None else S / 250.0)
    gx = ndimage.sobel(L, axis=1)
    gy = ndimage.sobel(L, axis=0)
    g = np.hypot(gx, gy)
    c = (S - 1) / 2.0
    R = S / 2.0
    yy, xx = np.mgrid[0:S, 0:S]
    px, py = xx - c, yy - c
    inside = px * px + py * py < (0.97 * R) ** 2
    m = inside & (g > 1e-6)
    px, py, g, gx, gy = px[m], py[m], g[m], gx[m], gy[m]
    tx, ty = -gy / g, gx / g                                 # edge tangent
    # p + s t on the circle |.| = R:  s^2 + 2 s (p.t) + |p|^2 - R^2 = 0
    pt = px * tx + py * ty
    disc = np.sqrt(np.maximum(pt * pt - (px * px + py * py - R * R), 0))
    h = np.zeros(bins)
    for s in (-pt + disc, -pt - disc):
        ang = np.arctan2(py + s * ty, px + s * tx)
        k = (((ang - offset) % (2 * np.pi)) / (2 * np.pi) * bins).astype(np.int64) % bins
        np.add.at(h, k, g)
    return h


def edge_adaptive(n: int, img_srgb: np.ndarray, lam: float = 0.5, smooth_nails: float = 1.5,
                  min_frac: float = 0.5, max_frac: float = 2.0,
                  offset: float = DEFAULT_OFFSET) -> np.ndarray:
    bins = 1440
    h = edge_votes(img_srgb, bins, offset=offset)
    h = _circ_smooth(h, smooth_nails * bins / n)
    dens = (1 - lam) + lam * h / h.mean()
    return density_layout(n, dens, min_frac, max_frac, offset)


def usage_adaptive(n: int, pilot_angles: np.ndarray, visits: np.ndarray, lam: float = 0.5,
                   smooth_nails: float = 1.5, min_frac: float = 0.5, max_frac: float = 2.0,
                   offset: float = DEFAULT_OFFSET) -> np.ndarray:
    """Density from how often a pilot solve used each (pilot) nail."""
    bins = 1440
    k = (((np.asarray(pilot_angles) - offset) % (2 * np.pi)) / (2 * np.pi) * bins).astype(np.int64) % bins
    h = np.zeros(bins)
    np.add.at(h, k, np.asarray(visits, np.float64))
    h = _circ_smooth(h, smooth_nails * bins / n)
    dens = (1 - lam) + lam * h / h.mean()
    return density_layout(n, dens, min_frac, max_frac, offset)


def spacing_mm(angles: np.ndarray, diameter_mm: float) -> np.ndarray:
    a = np.sort(np.asarray(angles) % (2 * np.pi))
    d = np.diff(np.r_[a, a[0] + 2 * np.pi])
    return d * diameter_mm / 2.0
