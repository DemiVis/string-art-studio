"""Real per-chord coverage on the working grid.

The solver's chord coverage (`lp.cov`) is an anti-aliased analytic line; the
real piece (sart/occlusion.py) is an opaque strip rendered at <= 0.1 mm and
box-averaged. Here every chord is rendered alone with the same formula as
`physics._render_hires` (no buffer: accumulate per working pixel), giving a
drop-in replacement `cov_real` with the same CSR layout as lp.cov (pixels the
real strip touches outside lp.idx are dropped; their mass is reported)."""
from __future__ import annotations

import math
import os
import sys

import numba as nb
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import OUT, occlusion  # noqa: E402


@nb.njit(cache=True)
def _chord_cov(px, ends, off, idx, S, m, half, cov_out, dropped, posmap):
    n = S * m
    for e in range(ends.shape[0]):
        a = ends[e, 0]
        b = ends[e, 1]
        x0, y0, x1, y1 = px[a, 0], px[a, 1], px[b, 0], px[b, 1]
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        nx, ny = -dy / L, dx / L
        for p in range(off[e], off[e + 1]):
            posmap[idx[p]] = p
        tot = 0.0
        if abs(dx) >= abs(dy):
            ext = (half + 1.0) * L / abs(dx)
            xa, xb = int(math.floor(min(x0, x1))), int(math.ceil(max(x0, x1)))
            for x in range(max(xa, 0), min(xb, n - 1) + 1):
                yc = y0 + (x - x0) * dy / dx
                for y in range(max(int(math.floor(yc - ext)), 0), min(int(math.ceil(yc + ext)), n - 1) + 1):
                    d = abs((x - x0) * nx + (y - y0) * ny)
                    c = min(d + 0.5, half) - max(d - 0.5, -half)
                    if c > 0:
                        if c > 1:
                            c = 1.0
                        q = (y // m) * S + x // m
                        p = posmap[q]
                        if p >= 0:
                            cov_out[p] += c / (m * m)
                        else:
                            tot += c / (m * m)
        else:
            ext = (half + 1.0) * L / abs(dy)
            ya, yb = int(math.floor(min(y0, y1))), int(math.ceil(max(y0, y1)))
            for y in range(max(ya, 0), min(yb, n - 1) + 1):
                xc = x0 + (y - y0) * dx / dy
                for x in range(max(int(math.floor(xc - ext)), 0), min(int(math.ceil(xc + ext)), n - 1) + 1):
                    d = abs((x - x0) * nx + (y - y0) * ny)
                    c = min(d + 0.5, half) - max(d - 0.5, -half)
                    if c > 0:
                        if c > 1:
                            c = 1.0
                        q = (y // m) * S + x // m
                        p = posmap[q]
                        if p >= 0:
                            cov_out[p] += c / (m * m)
                        else:
                            tot += c / (m * m)
        dropped[e] = tot
        for p in range(off[e], off[e + 1]):
            posmap[idx[p]] = -1


def real_cov(lp):
    """cov_real (float32, lp.cov layout). Cached on disk per set-up geometry."""
    key = f'{lp.nails}_{lp.size}_{lp.phys.diameter_mm:g}_{lp.phys.thread_mm:g}_{lp.min_gap}'
    if lp.angles is not None:
        key += '_j' + str(abs(hash(np.asarray(lp.angles).tobytes())))
    path = os.path.join(OUT, 'B_stochastic', f'cov_real_{key}.npy')
    if os.path.exists(path):
        return np.load(path)
    rp = occlusion.RealPiece(lp)
    ends = lp.cache.ends.astype(np.int64)
    out = np.zeros(len(lp.cov), np.float64)
    dropped = np.zeros(len(ends))
    posmap = np.full(lp.size * lp.size, -1, np.int64)
    _chord_cov(rp.px, ends, lp.off.astype(np.int64), lp.idx.astype(np.int64), lp.size, rp.m,
               rp.half, out, dropped, posmap)
    real_cov.last_dropped = dropped
    out = out.astype(np.float32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, out)
    return out
