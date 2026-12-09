"""Board geometry and the anti-aliased chord cache.

`wu_cache` is a bit-exact port of `buildCache()` / `wuLine()` in
js/stringart.worker.js (including JS `Math.round` semantics and the `|0`
truncation of coverage to a byte), so the ported baseline can reproduce the
app's threading sequence exactly.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np

DEFAULT_OFFSET = -math.pi / 2   # app default: nail 0 at the top


def nail_angles(n: int, offset: float = DEFAULT_OFFSET) -> np.ndarray:
    return offset + 2.0 * np.pi * np.arange(n) / n


def nail_xy01(n: int, offset: float = DEFAULT_OFFSET, angles: np.ndarray | None = None) -> np.ndarray:
    """(n, 2) nail centres in normalised [0, 1] board coordinates (x, y)."""
    a = nail_angles(n, offset) if angles is None else np.asarray(angles, dtype=np.float64)
    return np.stack([0.5 + 0.5 * np.cos(a), 0.5 + 0.5 * np.sin(a)], axis=1)


def n_edges(n: int) -> int:
    return n * (n - 1) // 2


@nb.njit(cache=True, inline='always')
def edge_id(i, j, n):
    if i > j:
        i, j = j, i
    return (i * (2 * n - i - 1)) // 2 + (j - i - 1)


@nb.njit(cache=True)
def edge_table(n):
    """ends[e] = (i, j) with i < j, in the cache's enumeration order."""
    ends = np.empty((n * (n - 1) // 2, 2), np.int32)
    e = 0
    for i in range(n):
        for j in range(i + 1, n):
            ends[e, 0] = i
            ends[e, 1] = j
            e += 1
    return ends


@nb.njit(cache=True, inline='always')
def nail_gap(i, j, n):
    d = abs(i - j)
    return min(d, n - d)


@nb.njit(cache=True, inline='always')
def _js_round(v):
    return math.floor(v + 0.5)


@nb.njit(cache=True)
def _wu(x0, y0, x1, y1, W, H, idx, cov, w, count_only):
    """Xiaolin Wu line exactly as the JS worker draws it.
    Writes into idx/cov from position w (unless count_only); returns new w."""
    steep = abs(y1 - y0) > abs(x1 - x0)
    if steep:
        x0, y0 = y0, x0
        x1, y1 = y1, x1
    if x0 > x1:
        x0, x1 = x1, x0
        y0, y1 = y1, y0
    dx = x1 - x0
    grad = 0.0 if dx == 0 else (y1 - y0) / dx
    xs = int(_js_round(x0))
    xe = int(_js_round(x1))
    inter = y0 + grad * (xs - x0)
    for x in range(xs, xe + 1):
        yi = math.floor(inter)
        f = inter - yi
        yi = int(yi)
        if 1 - f > 0.004:
            px = yi if steep else x
            py = x if steep else yi
            if px >= 0 and px < W and py >= 0 and py < H:
                if not count_only:
                    idx[w] = py * W + px
                    cov[w] = np.uint8(int((1 - f) * 255))
                w += 1
        if f > 0.004:
            px = yi + 1 if steep else x
            py = x if steep else yi + 1
            if px >= 0 and px < W and py >= 0 and py < H:
                if not count_only:
                    idx[w] = py * W + px
                    cov[w] = np.uint8(int(f * 255))
                w += 1
        inter += grad
    return w


@nb.njit(cache=True)
def _build(px, py, size):
    n = px.shape[0]
    E = n * (n - 1) // 2
    off = np.empty(E + 1, np.int64)
    ln = np.empty(E, np.float32)
    dummy_i = np.empty(0, np.uint32)
    dummy_c = np.empty(0, np.uint8)
    w = 0
    e = 0
    for i in range(n):
        for j in range(i + 1, n):
            off[e] = w
            w = _wu(px[i], py[i], px[j], py[j], size, size, dummy_i, dummy_c, w, True)
            ln[e] = math.hypot(px[j] - px[i], py[j] - py[i])
            e += 1
    off[E] = w
    idx = np.empty(w, np.uint32)
    cov = np.empty(w, np.uint8)
    w = 0
    for i in range(n):
        for j in range(i + 1, n):
            w = _wu(px[i], py[i], px[j], py[j], size, size, idx, cov, w, False)
    return off, idx, cov, ln


class ChordCache:
    """CSR-style table of every chord's anti-aliased pixels at `size` px.

    off[e]..off[e+1] index into idx (flat pixel index) and cov (coverage * 255).
    """

    def __init__(self, nails: int, size: int, offset: float = DEFAULT_OFFSET,
                 angles: np.ndarray | None = None, xy_px: np.ndarray | None = None):
        """xy_px: optional (nails, 2) nail pixel coordinates, used by the JS
        cross-check to inject V8's own cos/sin results (they differ from
        libm's by 1 ulp on a few nails, which moves 2 chords by a pixel)."""
        self.nails, self.size, self.offset = nails, size, offset
        xy = nail_xy01(nails, offset, angles) * (size - 1) if xy_px is None else np.asarray(xy_px, np.float64)
        self.px = np.ascontiguousarray(xy[:, 0])
        self.py = np.ascontiguousarray(xy[:, 1])
        self.off, self.idx, self.cov, self.len = _build(self.px, self.py, size)
        self.ends = edge_table(nails)

    @property
    def nbytes(self) -> int:
        return self.idx.nbytes + self.cov.nbytes + self.off.nbytes


# ── physical coverage (shared by the research solvers) ──────────────────
def board_cache(nails: int, size: int, diameter_mm: float, offset: float = DEFAULT_OFFSET,
                angles: np.ndarray | None = None) -> ChordCache:
    """Chord cache on the evaluation-grid convention: pixel p covers
    [p, p+1) x pitch, so a nail at x mm sits at x / pitch - 0.5 px."""
    pitch = diameter_mm / size
    xy_mm = nail_xy01(nails, offset, angles) * diameter_mm
    return ChordCache(nails, size, offset, angles, xy_px=xy_mm / pitch - 0.5)


def angle_factor(cc: ChordCache) -> np.ndarray:
    """Per chord, length / major-axis steps. Wu lines give each major-axis
    column a total coverage of 1, so a chord at angle theta gets cos(theta)
    of its real ink; multiplying by this restores it (E01)."""
    ends = cc.ends
    major = np.maximum(np.abs(cc.px[ends[:, 0]] - cc.px[ends[:, 1]]),
                       np.abs(cc.py[ends[:, 0]] - cc.py[ends[:, 1]]))
    return (cc.len / np.maximum(major, 1.0)).astype(np.float64)


@nb.njit(cache=True)
def scaled_cov(off, cov, k, a):
    """Per-pass coverage in [0, 0.999]: Wu byte coverage / 255 x a x k[e],
    with a = thread width / pixel pitch and k the angle factor."""
    out = np.empty(cov.shape[0], np.float32)
    for e in range(off.shape[0] - 1):
        s = a * k[e] / 255.0
        for p in range(off[e], off[e + 1]):
            c = cov[p] * s
            out[p] = c if c < 0.999 else 0.999
    return out


@nb.njit(cache=True)
def allowed_mask(ends, n, min_gap):
    """Chords whose nails are at least min_gap apart around the ring."""
    m = np.zeros(ends.shape[0], np.bool_)
    for e in range(ends.shape[0]):
        m[e] = nail_gap(ends[e, 0], ends[e, 1], n) >= min_gap
    return m
