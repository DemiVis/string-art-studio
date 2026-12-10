"""Exact chord coverage on the working grid (Siddon's ray tracing).

The solver's model gives each chord Wu anti-aliased line coverage: each
major-axis step splits a unit of coverage between the two pixels nearest
the line. The real piece, box-averaged onto the working grid, instead
covers each pixel in proportion to the length of thread inside it.
Siddon's algorithm (the standard exact ray-trace in tomography) gives that
length for every pixel a chord crosses. Coverage of a pass is then
(thread width / pitch) x (length inside the pixel / pitch), i.e. the
thread's area fraction in the pixel, for a thin thread.

    off, idx, cov = siddon_cache(lp)          # same CSR layout as lp.off/idx/cov
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

from sart.geometry import edge_table, nail_xy01


@nb.njit(cache=True)
def _cells(x0, y0, x1, y1, S, cid, clen):
    """Cells crossed by segment (x0,y0)-(x1,y1) in pixel units (pixel p
    covers [p, p+1)), and the length inside each. Returns the count."""
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    ts = np.empty(2 * S + 4)
    m = 0
    ts[m] = 0.0
    m += 1
    ts[m] = 1.0
    m += 1
    if dx != 0.0:
        a, b = (x0, x1) if x0 < x1 else (x1, x0)
        for i in range(int(math.ceil(a)), int(math.floor(b)) + 1):
            t = (i - x0) / dx
            if 0.0 < t < 1.0:
                ts[m] = t
                m += 1
    if dy != 0.0:
        a, b = (y0, y1) if y0 < y1 else (y1, y0)
        for j in range(int(math.ceil(a)), int(math.floor(b)) + 1):
            t = (j - y0) / dy
            if 0.0 < t < 1.0:
                ts[m] = t
                m += 1
    tt = np.sort(ts[:m])
    k = 0
    for q in range(m - 1):
        seg = (tt[q + 1] - tt[q]) * L
        if seg <= 1e-9:
            continue
        tm = 0.5 * (tt[q] + tt[q + 1])
        x = int(math.floor(x0 + tm * dx))
        y = int(math.floor(y0 + tm * dy))
        if 0 <= x < S and 0 <= y < S:
            c = y * S + x
            if k > 0 and cid[k - 1] == c:
                clen[k - 1] += seg
            else:
                cid[k] = c
                clen[k] = seg
                k += 1
    return k


@nb.njit(cache=True)
def _build(px, py, ends, S, a):
    E = ends.shape[0]
    cid = np.empty(4 * S + 8, np.int64)
    clen = np.empty(4 * S + 8)
    off = np.zeros(E + 1, np.int64)
    for e in range(E):
        i, j = ends[e, 0], ends[e, 1]
        off[e + 1] = off[e] + _cells(px[i], py[i], px[j], py[j], S, cid, clen)
    idx = np.empty(off[E], np.int32)
    cov = np.empty(off[E], np.float32)
    for e in range(E):
        i, j = ends[e, 0], ends[e, 1]
        k = _cells(px[i], py[i], px[j], py[j], S, cid, clen)
        for q in range(k):
            idx[off[e] + q] = cid[q]
            c = a * clen[q]
            cov[off[e] + q] = c if c < 0.999 else 0.999
    return off, idx, cov


def siddon_cache(lp):
    """CSR chord coverage (off, idx, cov) for a layers.LayerProblem, with
    exact in-pixel thread length instead of Wu coverage."""
    xy = nail_xy01(lp.nails, lp.offset, lp.angles) * lp.phys.diameter_mm / lp.pitch
    ends = edge_table(lp.nails).astype(np.int64)
    a = lp.phys.thread_mm / lp.pitch
    return _build(np.ascontiguousarray(xy[:, 0]), np.ascontiguousarray(xy[:, 1]), ends, lp.size, a)


def with_siddon(lp):
    """The same problem with exact coverage (modifies and returns lp)."""
    lp.off, lp.idx, lp.cov = siddon_cache(lp)
    return lp
