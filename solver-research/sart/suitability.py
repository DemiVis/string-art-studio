"""Input suitability: how well will an image convert, and which edits help?

* `Edit` / `render`: the app's image-editor pipeline (js/imageEditor.js) in
  numpy -- framing (zoom, pan), "detail boost" (unsharp mask),
  brightness / contrast / gamma, auto levels, invert, circle mask with
  "edge fade" (vignette) -- plus one edit the app lacks, `bg_lift`:
  lighten the background outside a subject mask.
* `evaluate_multi`: one physical simulation scored against several targets
  (the edited image, the unedited original, a region of it), so an edit's
  effect can be reported both ways.
* Predictors of the full solve's dL_rmse, cheapest first: `image_stats`,
  `radon_support`, `relax_estimate`, `fast_greedy`.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import os
import time
from dataclasses import dataclass

import numba as nb
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import core, metrics, physics, testset

BG = 1.0           # board / outside-image colour (the app's default white)


# ── edits ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Edit:
    """App units: zoom 0.4..4, ox/oy as fractions of the board width,
    brightness / contrast -100..100, gamma 0.3..3 (> 1 lightens),
    sharpen ("detail boost") 0..2, vignette ("edge fade") 0..0.95."""
    zoom: float = 1.0
    ox: float = 0.0
    oy: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    gamma: float = 1.0
    sharpen: float = 0.0
    vignette: float = 0.0
    invert: bool = False
    auto_levels: bool = False
    bg_lift: float = 0.0      # not in the app: 0..1 blend of the background (outside a subject mask) ...
    bg_tone: float = 1.0      # ... toward this sRGB tone (1 = white)
    fade_tone: float = 1.0    # tone the edge fade blends to (the app: the board colour, white)

    def label(self) -> str:
        d = Edit()
        short = {'zoom': 'z', 'ox': 'ox', 'oy': 'oy', 'brightness': 'b', 'contrast': 'c',
                 'gamma': 'g', 'sharpen': 's', 'vignette': 'v', 'invert': 'inv',
                 'auto_levels': 'auto', 'bg_lift': 'bg', 'bg_tone': 'bt', 'fade_tone': 'ft'}
        parts = []
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if v == getattr(d, f.name):
                continue
            parts.append(short[f.name] if isinstance(v, bool) else f'{short[f.name]}{v:g}')
        return '_'.join(parts) or 'orig'

    def framing(self) -> 'Edit':
        """Only the framing part (what the 'original' is compared against)."""
        return Edit(zoom=self.zoom, ox=self.ox, oy=self.oy)


def _place(img: np.ndarray, size: int, zoom: float, ox: float, oy: float, bg: float) -> np.ndarray:
    """App framing of a square source: drawn zoom*size wide, centred at
    (size/2 + ox*size, size/2 + oy*size); bg elsewhere. zoom 1 and no pan
    reproduce testset.frame's resize exactly."""
    M = max(2, int(round(zoom * size)))
    a = testset._resize(img, M) if img.shape[0] != M else img.astype(np.float64)
    x0 = size / 2 + ox * size - M / 2
    y0 = size / 2 + oy * size - M / 2
    if M == size and x0 == 0 and y0 == 0:
        return a.copy()
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    return ndimage.map_coordinates(a, [yy - y0, xx - x0], order=1, mode='constant', cval=bg)


def _circle_r(size):
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    return np.sqrt(((xx - c) / c) ** 2 + ((yy - c) / c) ** 2)


def _contrast_factor(c):
    return (259 * (c + 255)) / (255 * (259 - c))


def render(name: str, size: int, e: Edit = Edit(), bg: float = BG) -> np.ndarray:
    """The image as the app would hand it to the solver after edit `e`:
    sRGB grey in [0, 1], size x size, bg outside the circle."""
    a = _place(testset.load(name), size, e.zoom, e.ox, e.oy, bg)
    r = _circle_r(size)
    inside = r <= 1
    if e.sharpen > 0:                 # app: two box blurs of radius W/220 at W=500 ~ sigma 2.4 mm
        blur = ndimage.gaussian_filter(a, size / 250.0, mode='nearest')
        a = np.clip(a + e.sharpen * (a - blur), 0, 1)
    if e.auto_levels:                 # app autoLevels: 0.5 % cut each end inside the circle
        v = np.round(a[inside] * 255)
        lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.5)
        if hi - lo >= 8:
            a = np.clip((a * 255 - lo) / (hi - lo), 0, 1)
    o = (a * 255 - 128) * _contrast_factor(e.contrast * 2.55) + 128 + e.brightness * 2.55
    o = np.clip(o, 0, 255) / 255
    o = o ** (1.0 / e.gamma)
    if e.invert:
        o = 1 - o
    if e.bg_lift > 0:
        m = subject_mask(name, size, e)
        o = o + e.bg_lift * (e.bg_tone - o) * (1 - m)
    if e.vignette > 0:
        inner = 1 - min(max(e.vignette, 0), 0.95)
        t = np.clip((r - inner) / (1 - inner), 0, 1)
        t = t * t * (3 - 2 * t)
        o = o + (e.fade_tone - o) * t
    o[~inside] = bg
    return o


# ── subject masks (stand-ins for a user's brush; only for photos with a clear subject)
# polygons in normalised coordinates of the zoom-1 framed square, drawn by hand
# from the test images; the bust's comes from its generator.
SUBJECT_SHAPES = {
    'astronaut': [('poly', [(0.0, 0.42), (0.13, 0.12), (0.28, 0.03), (0.50, 0.03), (0.62, 0.14),
                            (0.64, 0.40), (0.78, 0.50), (0.85, 0.75), (0.80, 1.0), (0.0, 1.0)])],
    'cameraman': [('poly', [(0.0, 0.36), (0.08, 0.26), (0.22, 0.21), (0.30, 0.20), (0.31, 0.13),
                            (0.36, 0.11), (0.42, 0.13), (0.44, 0.20), (0.50, 0.24), (0.63, 0.24),
                            (0.66, 0.30), (0.66, 0.37), (0.58, 0.40), (0.54, 0.52), (0.47, 0.60),
                            (0.40, 0.70), (0.37, 0.95), (0.32, 1.0), (0.0, 1.0)]),
                  ('line', [(0.58, 0.36), (0.45, 0.99)], 0.02),
                  ('line', [(0.58, 0.36), (0.60, 1.0)], 0.02),
                  ('line', [(0.58, 0.36), (0.69, 0.93)], 0.02)],
    'eagle': [('poly', [(0.55, 0.20), (0.62, 0.20), (0.67, 0.28), (0.76, 0.33), (0.81, 0.45),
                        (0.81, 0.75), (0.80, 0.98), (0.62, 1.0), (0.38, 1.0), (0.41, 0.85),
                        (0.41, 0.55), (0.45, 0.37), (0.52, 0.29)])],
}
MASKED = ('astronaut', 'bust', 'cameraman', 'eagle')
_mask_cache: dict = {}


def _native_mask(name: str) -> np.ndarray:
    if name in _mask_cache:
        return _mask_cache[name]
    if name == 'bust':
        img = testset.load('bust')
        x, y = testset._xy(img.shape[0])
        bgm = np.abs(img - (0.851 + (0.553 - 0.851) * y)) < 1e-9
        m = ndimage.binary_opening(~bgm, iterations=2)
        m = ndimage.binary_fill_holes(m).astype(np.float64)
    else:
        n = 1024
        im = Image.new('L', (n, n), 0)
        d = ImageDraw.Draw(im)
        for sh in SUBJECT_SHAPES[name]:
            if sh[0] == 'poly':
                d.polygon([(px * n, py * n) for px, py in sh[1]], fill=255)
            else:
                d.line([(px * n, py * n) for px, py in sh[1]], fill=255, width=int(sh[2] * n))
        m = np.asarray(im, np.float64) / 255
    _mask_cache[name] = m
    return m


def subject_mask(name: str, size: int, e: Edit = Edit(), feather_mm: float = 6.0) -> np.ndarray:
    """Soft subject mask (1 = subject) framed like the image."""
    m = _place(_native_mask(name), size, e.zoom, e.ox, e.oy, 0.0)
    return np.clip(ndimage.gaussian_filter(m, feather_mm * size / 600.0), 0, 1)


def keep_region(name: str, e: Edit, n: int, margin_mm: float = 6.0) -> np.ndarray | None:
    """Board pixels a region edit (edge fade, background lift) leaves untouched,
    shrunk by `margin_mm` so the eye's blur of the changed part does not leak
    in. None for edits without such a region (global tone, framing)."""
    if not (e.vignette > 0 or e.bg_lift > 0):
        return None
    keep = physics.board_mask(n)
    mrg = margin_mm / (600.0 / n)
    if e.vignette > 0:
        inner = 1 - min(e.vignette, 0.95)
        keep &= _circle_r(n) < inner - mrg / ((n - 1) / 2.0)
    if e.bg_lift > 0:
        m = _place(_native_mask(name), n, e.zoom, e.ox, e.oy, 0.0) > 0.5
        keep &= ndimage.binary_erosion(m, iterations=int(round(mrg)) + int(round(6.0 * n / 600)))
    return keep


# ── evaluation against several targets ──────────────────────────────────
def _rmse(a, b, mask):
    d = (a - b)[mask] * 100
    return float(np.sqrt(np.mean(d * d))) if d.size else float('nan')


def evaluate_multi(path, phys: physics.Physical, edited_eval: np.ndarray, orig_eval: np.ndarray,
                   keep: np.ndarray | None = None, nails: int = 240) -> tuple[dict, np.ndarray]:
    """Simulate once; score vs the edited target (fidelity to the edit), vs
    the original framing (likeness to the photo), and vs the original in the
    keep region. Returns (metrics, perceived view of the result)."""
    sim = physics.simulate(path, nails, phys)
    vr = sim['view']
    ve = physics.target_view(edited_eval, phys)
    mE = metrics.likeness(vr, ve, eval_mm=phys.eval_mm)
    same = np.array_equal(edited_eval, orig_eval)
    vo = ve if same else physics.target_view(orig_eval, phys)
    mO = mE if same else metrics.likeness(vr, vo, eval_mm=phys.eval_mm)
    bm = physics.board_mask(phys.eval_px)
    out = {'edit_dL': mE['dL_rmse'], 'edit_ms': mE['ms_ssim'], 'edit_tone': mE['tone_rmse'],
           'orig_dL': mO['dL_rmse'], 'orig_ms': mO['ms_ssim'], 'orig_tone': mO['tone_rmse'],
           'EO_dL': _rmse(ve, vo, bm),             # how far the edit moved the target
           'edit_meanL': float(ve[bm].mean() * 100), 'res_meanL': float(vr[bm].mean() * 100)}
    if keep is not None:
        out['keep_dL'] = _rmse(vr, vo, keep)
        out['keep_frac'] = float(keep.sum() / bm.sum())
        out['keep_EO_dL'] = _rmse(ve, vo, keep)
    out.update(metrics.cost(path, nails, phys.diameter_mm))
    return out, vr


# ── predictors ───────────────────────────────────────────────────────────
def _phys_at(phys: physics.Physical, n: int) -> physics.Physical:
    return dataclasses.replace(phys, eval_px=n)


def perceived(t_srgb: np.ndarray, phys: physics.Physical) -> np.ndarray:
    """Perceived L* (0..1) of an sRGB target on its own grid."""
    return physics.target_view(t_srgb, _phys_at(phys, t_srgb.shape[0]))


def image_stats(t_srgb: np.ndarray, phys: physics.Physical = physics.Physical()) -> dict:
    """Cheap statistics of the target as the eye would see it printed."""
    n = t_srgb.shape[0]
    pmm = phys.diameter_mm / n
    V = perceived(t_srgb, phys) * 100
    bm = physics.board_mask(n)
    L = V[bm]
    r = _circle_r(n)[bm]
    lin = physics.srgb_to_linear(t_srgb)[bm]
    Tt = np.clip((lin - phys.thread_refl) / (phys.board_refl - phys.thread_refl), 1e-3, 1)
    gy, gx = np.gradient(V, pmm)
    gm = np.hypot(gx, gy)[ndimage.binary_erosion(bm, iterations=2)]
    Vc = np.where(physics.board_mask(n), V - L.mean(), 0)
    P = np.abs(np.fft.rfft2(Vc)) ** 2
    f = np.hypot(np.fft.fftfreq(n, pmm)[:, None], np.fft.rfftfreq(n, pmm)[None, :])
    hist = np.histogram(L, bins=32, range=(0, 100))[0] / L.size
    dk = 100 - L
    return {
        'mean_L': float(L.mean()), 'std_L': float(L.std()),
        'p05_L': float(np.percentile(L, 5)), 'p50_L': float(np.median(L)),
        'p95_L': float(np.percentile(L, 95)),
        'dark20': float((L < 20).mean()), 'dark35': float((L < 35).mean()),
        'dark50': float((L < 50).mean()),
        'dark_center': float(dk[r < 0.5].mean()), 'dark_rim': float(dk[r > 0.7].mean()),
        'cover_mean': float((1 - Tt).mean()),              # mean thread coverage needed
        'density_mean': float(-np.log(Tt).mean()),         # mean optical density needed
        'edge': float(gm.mean()),                          # L* per mm
        'hf': float(P[f > 1 / 20.0].sum() / max(P.sum(), 1e-12)),   # energy finer than 20 mm
        'entropy': float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum()),
    }


@nb.njit(cache=True)
def _chord_means(off, idx, cov, val):
    E = off.shape[0] - 1
    out = np.zeros(E)
    for e in range(E):
        s = 0.0
        w = 0.0
        for p in range(off[e], off[e + 1]):
            c = cov[p]
            s += c * val[idx[p]]
            w += c
        out[e] = s / w if w > 0 else 0.0
    return out


@nb.njit(cache=True)
def _max_backproject(off, idx, cov, m, npx):
    S = np.zeros(npx)
    for e in range(off.shape[0] - 1):
        for p in range(off[e], off[e + 1]):
            if cov[p] >= 128 and m[e] > S[idx[p]]:
                S[idx[p]] = m[e]
    return S


_cache_n: dict = {}


def _chord_cache(n: int, nails: int = 240):
    from .geometry import ChordCache
    key = (n, nails)
    if key not in _cache_n:
        _cache_n[key] = ChordCache(nails, n)
    return _cache_n[key]


def radon_support(t_srgb: np.ndarray, phys: physics.Physical = physics.Physical(),
                  min_gap: int = 8) -> dict:
    """Radon-domain estimate. Every thread is a whole chord, so a pixel can only
    be as dark as the darkest chord through it is on average. For each chord,
    the mean target darkness d = 1 - L*/100 along it (a line integral, i.e. a
    Radon sample); each pixel's support S = max over the chords through it.
    Darkness a pixel wants beyond its support, (d - S)+, cannot be laid
    without darkening lighter parts of those chords."""
    n = t_srgb.shape[0]
    cc = _chord_cache(n)
    d = 1 - perceived(t_srgb, phys).ravel()
    m = _chord_means(cc.off, cc.idx, cc.cov.astype(np.float64), d)
    ends = cc.ends
    gap = np.abs(ends[:, 0] - ends[:, 1])
    gap = np.minimum(gap, 240 - gap)
    m[gap < min_gap] = 0
    S = _max_backproject(cc.off, cc.idx, cc.cov, m, n * n)
    bm = physics.board_mask(n).ravel()
    deficit = np.clip(d - S, 0, None)[bm]
    return {'radon_deficit': float(deficit.mean() * 100),
            'radon_deficit_rms': float(np.sqrt((deficit ** 2).mean()) * 100),
            'radon_support_mean': float(S[bm].mean() * 100)}


def _mean_chord_mm(phys: physics.Physical, nails: int = 240, min_gap: int = 8) -> float:
    g = np.arange(min_gap, nails // 2 + 1)
    w = np.where(g == nails // 2, 0.5, 1.0)              # each gap occurs n times (n/2 for diameters)
    return float((w * phys.diameter_mm * np.sin(np.pi * g / nails)).sum() / w.sum())


def rim_floor(t_srgb: np.ndarray, phys: physics.Physical = physics.Physical(), lines: int = 4000,
              nails: int = 240, min_gap: int = 8) -> dict:
    """Analytic estimate from the line geometry alone.

    Every chord ends on the rim, so a thin annulus at radius r is crossed by
    every chord that passes closer than r to the centre, each crossing adding
    thread length 2 dr r / sqrt(r^2 - d^2) >= 2 dr. The annulus's mean optical
    density is therefore at least w * L_r / (pi * r) (w thread width, L_r chords
    with d < r); near the rim L_r ~ L, all lines. The image's total optical
    density fixes the thread length it needs, hence L = min(budget, length /
    mean chord). Predicted piece: the target, but no lighter than that floor
    for r > 0.8 R. Returns its perceived dL vs the target and L."""
    n = t_srgb.shape[0]
    pmm = phys.diameter_mm / n
    R = phys.diameter_mm / 2
    w = phys.thread_mm
    lin = physics.srgb_to_linear(t_srgb)
    Tt = np.clip((lin - phys.thread_refl) / (phys.board_refl - phys.thread_refl), 1e-3, 1)
    Dt = -np.log(Tt)
    bm = physics.board_mask(n, 1.0)
    need_mm = float(Dt[bm].sum() * pmm * pmm / w)
    L = min(lines, need_mm / _mean_chord_mm(phys, nails, min_gap))
    r = _circle_r(n) * R
    Dfloor = np.where(r > 0.8 * R, w * L / (np.pi * np.maximum(r, 1e-9)), 0.0)
    Th = np.exp(-np.maximum(Dt, Dfloor))
    pn = _phys_at(phys, n)
    lin_h = phys.board_refl * Th + phys.thread_refl * (1 - Th)
    vh = physics.view(lin_h, pn)
    vt = physics.target_view(t_srgb, pn)
    bm97 = physics.board_mask(n)
    return {'rim_dL': _rmse(vh, vt, bm97), 'lines_need': need_mm / _mean_chord_mm(phys, nails, min_gap)}


_pb_cache: dict = {}


def _problem(t_srgb: np.ndarray, phys: physics.Physical, nails: int = 240) -> core.Problem:
    """core.Problem with the chord cache reused across targets of one size."""
    n = t_srgb.shape[0]
    key = (n, nails, phys)
    if key not in _pb_cache:
        _pb_cache[key] = core.Problem(t_srgb, nails=nails, size=n, phys=phys)
        return _pb_cache[key]
    pb = copy.copy(_pb_cache[key])
    pb.target_srgb = t_srgb
    R_t = physics.srgb_to_linear(np.asarray(t_srgb, np.float64))
    pb.R_target = R_t.ravel().copy()
    pb.f_target = core.F_np(pb.R_target, pb.space)
    return pb


def _surrogate_dL(T: np.ndarray, t_srgb: np.ndarray, phys: physics.Physical,
                  others: dict | None = None) -> dict:
    """dL of a working-resolution transmission map, seen through the eye model
    on the working grid, vs the target (and optionally other targets)."""
    n = t_srgb.shape[0]
    pn = _phys_at(phys, n)
    lin = phys.board_refl * T + phys.thread_refl * (1 - T)
    vr = physics.view(lin.reshape(n, n), pn)
    bm = physics.board_mask(n)
    out = {'dL': _rmse(vr, physics.target_view(t_srgb, pn), bm)}
    for k, (t2, mask) in (others or {}).items():
        out[k] = _rmse(vr, physics.target_view(t2, pn), bm if mask is None else mask)
    return out


def fast_greedy(t_srgb: np.ndarray, phys: physics.Physical = physics.Physical(), lines: int = 4000,
                others: dict | None = None, score: np.ndarray | None = None) -> dict:
    """The full solver (path greedy, physical model) at a low working
    resolution, scored through the eye model on that grid -- or, if `score`
    (the same target at a finer size) is given, with the chords re-rendered
    by the solver's model at that size, which keeps sharp target detail."""
    pb = _problem(t_srgb, phys)
    path, st = core.greedy_path(pb, lines)
    if score is not None:
        pbs = _problem(score, phys)
        T = pbs.state(core.path_to_counts(path, pbs.nails)).T
        return {**_surrogate_dL(T, score, phys, others), 'lines': len(path) - 1, 'path': path}
    out = _surrogate_dL(st.T, t_srgb, phys, others)
    out['lines'] = len(path) - 1
    out['path'] = path
    return out


@nb.njit(cache=True)
def _project_budget(z, ok, budget):
    """Euclidean projection of z onto {0 <= x <= ok, sum x <= budget} (bisection on the shift)."""
    E = z.shape[0]
    s = 0.0
    for e in range(E):
        if ok[e]:
            s += min(max(z[e], 0.0), 1.0)
    lam = 0.0
    if s > budget:
        lo, hi = 0.0, np.abs(z).max() + 1.0
        for _ in range(40):
            lam = 0.5 * (lo + hi)
            s = 0.0
            for e in range(E):
                if ok[e]:
                    s += min(max(z[e] - lam, 0.0), 1.0)
            if s > budget:
                lo = lam
            else:
                hi = lam
        lam = hi
    out = np.zeros(E)
    for e in range(E):
        if ok[e]:
            out[e] = min(max(z[e] - lam, 0.0), 1.0)
    return out


def relax_estimate(t_srgb: np.ndarray, phys: physics.Physical = physics.Physical(),
                   budget: int = 4000, iters: int = 60) -> dict:
    """Continuous relaxation of the chord choice (the model of sart.relax:
    fractional chord weights x in [0, 1], sum x <= budget, optical density
    linear in x, L* objective), by accelerated projected gradient. Its error
    approximately lower-bounds what a solve at this line count can reach
    under the solver's model, i.e. it measures what the *image* allows."""
    from . import relax
    pb = _problem(t_srgb, phys)
    beta = relax._beta(pb.cov)
    dlut = np.diff(pb.lut) * core.NLUT
    npx = pb.size * pb.size
    ok = pb.allowed
    x = _project_budget(np.full(pb.E, 0.5 * budget / ok.sum()), ok, budget)
    y, t, step = x.copy(), 1.0, None
    for _ in range(iters):
        D = relax._forward(y, pb.off, pb.idx, beta, npx)
        _, gD = relax._pix_grad(D, pb.lut, dlut, pb.f_target, pb.w)
        g = relax._backward(gD, pb.off, pb.idx, beta)
        if step is None:
            step = 0.05 / (np.abs(g).max() + 1e-12)
        xn = _project_budget(y - step * g, ok, budget)
        tn = 0.5 * (1 + math.sqrt(1 + 4 * t * t))
        y = xn + ((t - 1) / tn) * (xn - x)
        x, t = xn, tn
    D = relax._forward(x, pb.off, pb.idx, beta, npx)
    return {'dL': _surrogate_dL(np.exp(-D), t_srgb, phys)['dL'], 'sum_x': float(x.sum())}


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    r = fn(*a, **k)
    return r, (time.perf_counter() - t0) * 1000.0


# ── small image helpers for grids ───────────────────────────────────────
def to_img(v: np.ndarray, px: int | None = None) -> Image.Image:
    im = Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8))
    return im if px is None else im.resize((px, px), Image.LANCZOS)


def grid(rows: list[list[tuple[np.ndarray | Image.Image, str]]], px: int = 220, out: str | None = None,
         label_h: int = 24) -> Image.Image:
    """rows of (image or L* array in [0,1], label) -> one contact sheet."""
    ncol = max(len(r) for r in rows)
    sh = Image.new('L', (ncol * px, len(rows) * (px + label_h)), 255)
    d = ImageDraw.Draw(sh)
    for i, row in enumerate(rows):
        for j, (im, lab) in enumerate(row):
            if im is None:
                continue
            t = im if isinstance(im, Image.Image) else to_img(im)
            t = t.convert('L').resize((px, px), Image.LANCZOS)
            y = i * (px + label_h)
            sh.paste(t, (j * px, y + label_h))
            for k, ln in enumerate(str(lab).split('\n')[:2]):
                d.text((j * px + 2, y + 1 + 11 * k), ln[:44], fill=0)
    if out:
        sh.save(out, quality=85) if out.lower().endswith('.jpg') else sh.save(out)
    return sh


# ── ground truth: one full physical solve of an edited image ────────────
SOLVE_PX = 250
LINES = 4000
# per-sample dumps (path .npy, view .png, metrics .json) are a cache, kept out of
# results/ (scratch/ is git-ignored); the experiments write tables and contact sheets
SAMPLE_ROOT = os.path.join(os.path.dirname(__file__), '..', 'scratch', 'eB', 'samples')


def sample_dir(name: str) -> str:
    return os.path.join(SAMPLE_ROOT, name)


def sample_key(name: str, e: Edit) -> str:
    return f'{name}__{e.label()}'


def run_sample(name: str, e: Edit, out_dir: str, phys: physics.Physical = physics.Physical(),
               force: bool = False) -> dict:
    """Full solve (path greedy, physical model, 250 px, 4000 lines) of the
    edited image, scored at the 1000 px eval grid against the edited image
    and the original. Cached as <out_dir>/<image>__<label>.{json,npy,png}."""
    import json
    key = sample_key(name, e)
    jf = os.path.join(out_dir, key + '.json')
    if os.path.exists(jf) and not force:
        return json.load(open(jf))
    t0 = time.perf_counter()
    pb = core.Problem(render(name, SOLVE_PX, e), nails=240, size=SOLVE_PX, phys=phys)
    path, st = core.greedy_path(pb, LINES)
    t1 = time.perf_counter()
    m, vr = evaluate_multi(path, phys, render(name, phys.eval_px, e),
                           render(name, phys.eval_px, e.framing()),
                           keep_region(name, e, phys.eval_px))
    row = {'image': name, 'label': e.label(), 'edit': dataclasses.asdict(e),
           'solve_s': t1 - t0, 'eval_s': time.perf_counter() - t1, **m}
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, key + '.npy'), np.asarray(path, np.int16))
    to_img(vr, 250).save(os.path.join(out_dir, key + '.png'))
    json.dump(row, open(jf, 'w'), indent=1)
    return row


def load_samples(out_dir: str) -> list[dict]:
    import glob
    import json
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(out_dir, '*.json')))]


def edit_from(d: dict) -> Edit:
    return Edit(**d)


# ── a suitability check a tool could run before the full solve ──────────
def assess(src, phys: physics.Physical = physics.Physical(), solve_px: int = 60,
           score_px: int = 250, lines: int = 4000) -> dict:
    """Predict the full solve's dL_rmse and say where the error will come from.

    src: callable size -> sRGB target (e.g. lambda s: render(name, s, edit)).
    Runs the real solver at `solve_px`, re-renders its chords at `score_px`
    with the solver's model and scores them through the eye model (eB2:
    'g60s250'). The squared error is split into
      rim_too_dark   outer ring (r > 0.85 R) where the piece is darker than
                     the photo -- the line-count floor (eB5)
      rim_too_light  outer ring, piece lighter than the photo
      too_light      inside it, piece lighter than the photo -- dark areas
                     the threads cannot reach
      too_dark       inside it, piece darker than the photo
    as shares of dL^2, plus the analytic rim ceiling for the line count used."""
    t_s, t_e = src(solve_px), src(score_px)
    t0 = time.perf_counter()
    pb = _problem(t_s, phys)
    path, _ = core.greedy_path(pb, lines)
    pbs = _problem(t_e, phys)
    T = pbs.state(core.path_to_counts(path, pbs.nails)).T.reshape(score_px, score_px)
    pn = _phys_at(phys, score_px)
    vr = physics.view(phys.board_refl * T + phys.thread_refl * (1 - T), pn) * 100
    vt = physics.target_view(t_e, pn) * 100
    bm = physics.board_mask(score_px)
    d = vr - vt
    r = _circle_r(score_px)
    tot = float((d[bm] ** 2).sum())
    rim = bm & (r > 0.85)
    L = len(path) - 1
    Dc = phys.thread_mm * L / (np.pi * 0.935 * phys.diameter_mm / 2)
    Tc = math.exp(-Dc)
    return {
        'pred_dL': float(np.sqrt(np.mean(d[bm] ** 2))),
        'lines': L,
        'share_rim_too_dark': float((d[rim & (d < 0)] ** 2).sum() / tot),
        'share_rim_too_light': float((d[rim & (d > 0)] ** 2).sum() / tot),
        'share_too_light': float((d[bm & ~rim & (d > 0)] ** 2).sum() / tot),
        'share_too_dark': float((d[bm & ~rim & (d < 0)] ** 2).sum() / tot),
        'rim_ceiling_L': float(physics.linear_to_lstar(Tc * phys.board_refl + (1 - Tc) * phys.thread_refl) * 100),
        'target_rim_L': float(vt[rim].mean()),
        'ms': (time.perf_counter() - t0) * 1000.0,
    }


def score_plan(plan, target_srgb: np.ndarray, score_px: int = 250) -> float:
    """Predicted dL_rmse of a low-resolution `sart.solver` plan (one thread):
    its chords re-rendered by the solver's model at `score_px` and compared
    with the target through the eye model -- the 'g60s250' predictor of eB2
    on the solver API. Usage:

        plan = solver.solve(img, replace(setup, working_px=60), 4000, engine='model', stop=False)
        predicted = suitability.score_plan(plan, img)
    """
    st = plan.setup
    if len(st.threads) != 1:
        raise ValueError('score_plan handles single-thread set-ups only')
    phys = physics.Physical(diameter_mm=st.diameter_mm, thread_mm=st.thread_mm,
                            thread_refl=st.threads[0], board_refl=st.board)
    t = np.asarray(target_srgb, np.float64)
    if t.shape[0] != score_px:
        t = np.clip(testset._resize(t, score_px), 0, 1)
    pb = _problem(t, phys, st.nails)
    T = pb.state(core.path_to_counts(np.asarray(plan.paths[0]), st.nails)).T
    return _surrogate_dL(T, t, phys)['dL']
