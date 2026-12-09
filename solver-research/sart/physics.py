"""Physical simulation of a finished piece and how it looks from a distance.

Model (see DECISIONS.md, D2-D4):

* Geometry is in millimetres. Nails sit on a circle of the board's diameter;
  each chord is a straight thread of real width `thread_mm` between nail
  centres.
* Thread is rendered at a resolution well below the thread width, so where
  threads cross they *occlude* one another: the covered area is the union of
  the threads, not the sum. Coverage is accumulated as transmission
  T *= (1 - opacity * c) per hi-res pixel; with pixels smaller than the
  thread this is the union to within edge anti-aliasing.
* Reflectance mixes linearly in light: R = T * R_board + (1 - T) * R_thread,
  averaged (box filter) onto the evaluation grid.
* The eye: a low-pass HVS filter applied in linear light at the viewing
  distance (Nasanen's exponential CSF model, H(f) = exp(-f / 5.17) with f in
  cycles/degree, the standard model in direct-binary-search halftoning),
  then conversion to CIE L* (perceptually uniform lightness).

The target photo goes through the same viewing pipeline (sRGB -> linear ->
HVS blur -> L*), so metrics compare what the eye would see of the string
piece with what it would see of the photo printed at the same size.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numba as nb
import numpy as np

from .geometry import DEFAULT_OFFSET, nail_xy01


# ── colour ───────────────────────────────────────────────────────────────
def srgb_to_linear(v):
    v = np.asarray(v, dtype=np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(y):
    y = np.clip(np.asarray(y, dtype=np.float64), 0, 1)
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055)


def linear_to_lstar(y):
    """CIE 1976 L*, scaled to [0, 1] (white = 1)."""
    y = np.clip(np.asarray(y, dtype=np.float64), 0, None)
    return np.where(y > 216 / 24389, 1.16 * np.cbrt(y) - 0.16, (24389 / 27) * y / 100)


def lstar_to_linear(L):
    L = np.asarray(L, dtype=np.float64) * 100
    return np.where(L > 8, ((L + 16) / 116) ** 3, L * 27 / 24389)


# ── physical setup ───────────────────────────────────────────────────────
@dataclass(frozen=True)
class Physical:
    diameter_mm: float = 600.0
    thread_mm: float = 0.20          # ordinary polyester sewing thread (tex 30)
    thread_refl: float = 0.0056      # linear reflectance; #111111 as in the app
    board_refl: float = 1.0
    opacity: float = 1.0             # 1 = opaque thread
    distance_mm: float = 2000.0      # viewing distance
    eval_px: int = 1000              # evaluation grid across the board (0.6 mm at 600 mm)

    @property
    def eval_mm(self) -> float:
        return self.diameter_mm / self.eval_px

    def hires_factor(self) -> int:
        """Sub-samples per eval pixel so a hi-res pixel <= min(0.1 mm, w / 2)."""
        h = min(0.1, self.thread_mm / 2.0)
        return max(2, int(math.ceil(self.eval_mm / h)))


@nb.njit(cache=True)
def _render_hires(T, ax, ay, bx, by, half, opacity):
    """Multiply transmission of every hi-res pixel each chord covers.
    Coordinates in hi-res pixels; pixel (x, y) has its centre at (x, y)."""
    H, W = T.shape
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
                        T[y, x] *= 1.0 - opacity * c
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
                        T[y, x] *= 1.0 - opacity * c


@nb.njit(cache=True, parallel=True)
def _box_down(T, f):
    H = T.shape[0] // f
    out = np.empty((H, H), np.float64)
    inv = 1.0 / (f * f)
    for i in nb.prange(H):
        for j in range(H):
            s = 0.0
            for a in range(f):
                for b in range(f):
                    s += T[i * f + a, j * f + b]
            out[i, j] = s * inv
    return out


def _as_paths(p):
    """A single nail sequence, or a list of them (one per thread)."""
    if isinstance(p, np.ndarray):
        return [p] if p.ndim == 1 else list(p)
    if isinstance(p, (list, tuple)) and len(p) and np.ndim(p[0]) == 1:
        return list(p)
    return [np.asarray(p)]


def chord_endpoints_mm(path: np.ndarray, nails: int, diameter_mm: float,
                       offset: float = DEFAULT_OFFSET, angles=None):
    xy = nail_xy01(nails, offset, angles) * diameter_mm
    p = np.asarray(path)
    return xy[p[:-1]], xy[p[1:]]


def transmission(path_or_paths, nails: int, phys: Physical, offset: float = DEFAULT_OFFSET,
                 angles=None, factor: int | None = None) -> np.ndarray:
    """Fraction of board left uncovered, averaged onto the eval grid."""
    f = factor or phys.hires_factor()
    n_hi = phys.eval_px * f
    hmm = phys.diameter_mm / n_hi
    T = np.ones((n_hi, n_hi), np.float32)
    paths = _as_paths(path_or_paths)
    for p in paths:
        if len(p) < 2:
            continue
        a, b = chord_endpoints_mm(p, nails, phys.diameter_mm, offset, angles)
        _render_hires(T, a[:, 0] / hmm - 0.5, a[:, 1] / hmm - 0.5, b[:, 0] / hmm - 0.5,
                      b[:, 1] / hmm - 0.5, 0.5 * phys.thread_mm / hmm, phys.opacity)
    return _box_down(T, f)


def reflectance(T: np.ndarray, phys: Physical) -> np.ndarray:
    return T * phys.board_refl + (1 - T) * phys.thread_refl


# ── the eye ──────────────────────────────────────────────────────────────
def hvs_mtf(n: int, px_mm: float, distance_mm: float, k_cpd: float = 5.17) -> np.ndarray:
    """Nasanen low-pass MTF on an n x n FFT grid (rfft2 layout)."""
    fy = np.fft.fftfreq(n, d=px_mm)
    fx = np.fft.rfftfreq(n, d=px_mm)
    f_mm = np.hypot(fy[:, None], fx[None, :])                 # cycles / mm
    mm_per_deg = distance_mm * math.tan(math.radians(1.0))
    return np.exp(-(f_mm * mm_per_deg) / k_cpd)


_mtf_cache: dict = {}


def view(lin: np.ndarray, phys: Physical, distance_mm: float | None = None,
         pad_value: float | None = None) -> np.ndarray:
    """Linear reflectance on the eval grid -> perceived L* (0..1) at distance.
    Outside the grid is bare board (pad_value defaults to board_refl)."""
    d = phys.distance_mm if distance_mm is None else distance_mm
    pad_value = phys.board_refl if pad_value is None else pad_value
    n = lin.shape[0]
    N = 2 * n
    key = (N, round(phys.eval_mm, 9), d)
    if key not in _mtf_cache:
        _mtf_cache[key] = hvs_mtf(N, phys.eval_mm, d)
    buf = np.full((N, N), pad_value, np.float64)
    o = n // 2
    buf[o:o + n, o:o + n] = lin
    out = np.fft.irfft2(np.fft.rfft2(buf) * _mtf_cache[key], s=(N, N))[o:o + n, o:o + n]
    return linear_to_lstar(out)


def board_mask(n: int, frac: float = 0.97) -> np.ndarray:
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    return (xx - c) ** 2 + (yy - c) ** 2 <= (frac * c) ** 2


def simulate(path_or_paths, nails: int, phys: Physical, offset: float = DEFAULT_OFFSET,
             angles=None) -> dict:
    """Everything the metrics need for one result."""
    T = transmission(path_or_paths, nails, phys, offset, angles)
    lin = reflectance(T, phys)
    return {'T': T, 'lin': lin, 'view': view(lin, phys)}


def target_view(img_srgb: np.ndarray, phys: Physical, distance_mm: float | None = None) -> np.ndarray:
    """Eval-grid sRGB target -> perceived L* at distance. The photo is seen
    as a print on white paper (white = 1), whatever the board colour; the
    margin outside the eval grid is bare board in both views."""
    return view(srgb_to_linear(img_srgb), phys, distance_mm)
