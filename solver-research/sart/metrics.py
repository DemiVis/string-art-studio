"""Likeness and cost metrics.

Likeness metrics compare two *perceived* images (L* in [0, 1], already
filtered by the viewing model in physics.view) inside the board circle.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from . import physics
from .geometry import DEFAULT_OFFSET, nail_xy01


def _down2(a):
    n = a.shape[0] // 2 * 2
    a = a[:n, :n]
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def _ssim_maps(x, y, sigma=1.5, C1=0.01 ** 2, C2=0.03 ** 2):
    g = lambda a: ndimage.gaussian_filter(a, sigma, truncate=3.5)
    mx, my = g(x), g(y)
    sxx = g(x * x) - mx * mx
    syy = g(y * y) - my * my
    sxy = g(x * y) - mx * my
    cs = (2 * sxy + C2) / (sxx + syy + C2)
    lum = (2 * mx * my + C1) / (mx * mx + my * my + C1)
    return lum * cs, cs


def _mask_mean(m, mask):
    return float(m[mask].mean())


def _erode(mask, r):
    return ndimage.binary_erosion(mask, iterations=max(1, int(r)))


def ssim(x, y, mask):
    s, _ = _ssim_maps(x, y)
    return _mask_mean(s, _erode(mask, 5))


MS_W = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])


def ms_ssim(x, y, mask):
    vals = []
    for k in range(5):
        s, cs = _ssim_maps(x, y)
        m = _erode(mask, min(5, max(1, mask.shape[0] // 10)))
        vals.append(max(_mask_mean(s if k == 4 else cs, m), 1e-6))
        if k < 4:
            x, y = _down2(x), _down2(y)
            mask = _down2(mask.astype(np.float64)) > 0.99
    return float(np.prod(np.array(vals) ** MS_W))


def gmsd(x, y, mask, c=0.0026):
    """Gradient magnitude similarity deviation (Xue et al. 2014); lower = better."""
    kx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]]) / 3.0
    gm = lambda a: np.hypot(ndimage.convolve(a, kx), ndimage.convolve(a, kx.T))
    gx, gy = gm(x), gm(y)
    q = (2 * gx * gy + c) / (gx * gx + gy * gy + c)
    return float(q[_erode(mask, 2)].std())


def likeness(view_res: np.ndarray, view_tgt: np.ndarray, mask=None, eval_mm: float = 0.6) -> dict:
    """All likeness metrics for one result. Inputs are L* in [0, 1]."""
    n = view_res.shape[0]
    if mask is None:
        mask = physics.board_mask(n)
    d = (view_res - view_tgt)[mask] * 100
    # structural metrics on a ~1.2 mm grid (roughly the eye's resolution at 2 m).
    # Halvings only, so the grid is 1.2 mm exactly at the default 0.6 mm eval
    # grid; keep eval_px fixed when comparing numbers across runs.
    halvings = max(0, int(round(math.log2(max(1.0, 1.2 / eval_mm)))))
    xr, xt, mk = view_res, view_tgt, mask
    for _ in range(halvings):
        xr, xt = _down2(xr), _down2(xt)
        mk = _down2(mk.astype(np.float64)) > 0.99
    coarse = lambda a: ndimage.gaussian_filter(a, 8.0 / eval_mm)
    dc = (coarse(view_res) - coarse(view_tgt))[_erode(mask, 8.0 / eval_mm)] * 100
    return {
        'dL_rmse': float(np.sqrt(np.mean(d * d))),        # L* units (0..100)
        'ssim': ssim(xr, xt, mk),
        'ms_ssim': ms_ssim(xr, xt, mk),
        'gmsd': gmsd(xr, xt, mk),
        'corr': float(np.corrcoef(view_res[mask], view_tgt[mask])[0, 1]),
        'tone_rmse': float(np.sqrt(np.mean(dc * dc))),     # L* RMSE at 8 mm blur
    }


SEC_PER_LINE = 3.5   # the app's estimate of hand threading pace


def cost(paths, nails: int, diameter_mm: float, offset: float = DEFAULT_OFFSET,
         angles=None) -> dict:
    paths = physics._as_paths(paths)
    xy = nail_xy01(nails, offset, angles) * diameter_mm
    lines = 0
    length = 0.0
    visits = np.zeros(nails, np.int64)
    for p in paths:
        p = np.asarray(p)
        if len(p) < 2:
            continue
        lines += len(p) - 1
        length += float(np.linalg.norm(xy[p[1:]] - xy[p[:-1]], axis=1).sum())
        np.add.at(visits, p, 1)
    gaps = np.diff(np.sort(np.r_[np.arctan2(xy[:, 1] - diameter_mm / 2, xy[:, 0] - diameter_mm / 2)]))
    min_space = float(np.min(np.r_[gaps, 2 * np.pi - gaps.sum()]) * diameter_mm / 2) if nails > 1 else 0.0
    return {
        'lines': int(lines),
        'thread_m': length / 1000.0,
        'nails': int(nails),
        'diameter_mm': float(diameter_mm),
        'min_nail_spacing_mm': min_space,
        'max_wraps': int(visits.max()) if lines else 0,
        'p95_wraps': float(np.percentile(visits, 95)) if lines else 0.0,
        'build_h': lines * SEC_PER_LINE / 3600.0,
    }


def evaluate(paths, nails, phys: physics.Physical, target_srgb_eval: np.ndarray,
             offset: float = DEFAULT_OFFSET, angles=None, distances=None,
             return_views=False) -> dict:
    """Simulate + score. target_srgb_eval: sRGB target on the eval grid."""
    sim = physics.simulate(paths, nails, phys, offset, angles)
    out = {}
    dists = distances or [phys.distance_mm]
    views = {}
    for d in dists:
        vr = sim['view'] if d == phys.distance_mm else physics.view(sim['lin'], phys, d)
        vt = physics.target_view(target_srgb_eval, phys, d)
        m = likeness(vr, vt, eval_mm=phys.eval_mm)
        suffix = '' if d == phys.distance_mm else f'@{d / 1000:g}m'
        out.update({k + suffix: v for k, v in m.items()})
        views[d] = (vr, vt)
    out.update(cost(paths, nails, phys.diameter_mm, offset, angles))
    if return_views:
        out['_views'] = views
        out['_lin'] = sim['lin']
    return out
