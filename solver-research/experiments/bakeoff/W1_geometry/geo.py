"""Arbitrary nail layouts: layout builder, chord cache, buildability, greedy, real-piece stop,
physical scorer with nail heads.   (W1: nail geometry beyond the rim)"""
from __future__ import annotations
import os, sys, math, time
import numpy as np
import numba as nb
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import common                                                        # noqa
from common import (layers, geometry, occlusion, perceptual, physics, solver, testset, metrics, SETUPS)  # noqa
from sart.layers import _gain_grey, _apply_grey, _composite_grey, lstar_lut
from sart.geometry import edge_id, ChordCache, angle_factor, scaled_cov, edge_table

D_MM = 600.0
R_MM = 300.0
HEAD_R = float(os.environ.get("W1_HEAD", 0.75))   # interior nail head radius, mm (default 1.5 mm heads)
CLEAR = float(os.environ.get("W1_CLEAR", 1.2))   # a chord may not pass closer than this to another nail centre, mm (0 = ignore)


# ── layouts ──────────────────────────────────────────────────────────────
def make_layout(rim=240, rings=(), grid=None):
    """rings: ((count, radius_fraction[, phase_in_steps]), ...); grid: (spacing_mm, max_radius_fraction)
    (hexagonal lattice). Returns (xy_mm (n,2), n_rim). Rim nails first, nail 0 at the top."""
    pts = []
    a = -math.pi / 2 + 2 * math.pi * np.arange(rim) / rim
    pts.append(np.c_[R_MM + R_MM * np.cos(a), R_MM + R_MM * np.sin(a)])
    for r in rings:
        cnt, f = r[0], r[1]
        ph = r[2] if len(r) > 2 else 0.5
        a = -math.pi / 2 + 2 * math.pi * (np.arange(cnt) + ph) / cnt
        pts.append(np.c_[R_MM + f * R_MM * np.cos(a), R_MM + f * R_MM * np.sin(a)])
    if grid:
        sp, fmax = grid
        g = []
        rows = int(fmax * R_MM / (sp * math.sqrt(3) / 2)) + 1
        for j in range(-rows, rows + 1):
            y = j * sp * math.sqrt(3) / 2
            for i in range(-int(fmax * R_MM / sp) - 1, int(fmax * R_MM / sp) + 2):
                x = (i + 0.5 * (j % 2)) * sp
                if math.hypot(x, y) <= fmax * R_MM:
                    g.append((R_MM + x, R_MM + y))
        pts.append(np.array(g))
    return np.concatenate(pts), rim


@nb.njit(cache=True)
def _allowed(ends, xy, n_rim, rim_gap, min_len, clear):
    n = xy.shape[0]
    out = np.zeros(ends.shape[0], np.bool_)
    for e in range(ends.shape[0]):
        i, j = ends[e, 0], ends[e, 1]
        dx, dy = xy[j, 0] - xy[i, 0], xy[j, 1] - xy[i, 1]
        L = math.hypot(dx, dy)
        if i < n_rim and j < n_rim:
            d = abs(i - j)
            if min(d, n_rim - d) < rim_gap:
                continue
        elif L < min_len:
            continue
        ok = True
        for m in range(n):
            if m == i or m == j:
                continue
            t = ((xy[m, 0] - xy[i, 0]) * dx + (xy[m, 1] - xy[i, 1]) * dy) / (L * L)
            if t <= 0.0 or t >= 1.0:
                continue
            px, py = xy[i, 0] + t * dx, xy[i, 1] + t * dy
            if math.hypot(px - xy[m, 0], py - xy[m, 1]) < clear:
                ok = False
                break
        out[e] = ok
    return out


class Layout:
    def __init__(self, name, rim=240, rings=(), grid=None, min_len=40.0, rim_gap=8, size=250,
                 thread_mm=0.2, clear=CLEAR, extra=None):
        self.name = name
        self.xy, self.n_rim = make_layout(rim, rings, grid)
        if extra is not None and len(extra):
            self.xy = np.concatenate([self.xy, np.asarray(extra, np.float64)])
        self.n = len(self.xy)
        self.size = size
        self.pitch = D_MM / size
        self.thread_mm = thread_mm
        t0 = time.perf_counter()
        self.cache = ChordCache(self.n, size, xy_px=self.xy / self.pitch - 0.5)
        self.cov = scaled_cov(self.cache.off, self.cache.cov, angle_factor(self.cache),
                              thread_mm / self.pitch)
        self.allowed = _allowed(self.cache.ends, self.xy, rim, rim_gap, float(min_len), float(clear))
        self.ends = self.cache.ends
        self.build_s = time.perf_counter() - t0
        self.head_idx = np.arange(rim, self.n)       # interior nails

    # coverage of the working grid by interior nail heads (area fraction)
    def head_cov(self):
        S, p = self.size, self.pitch
        c = np.zeros(S * S)
        ss = 8
        sub = (np.arange(ss) + 0.5) / ss
        for k in self.head_idx:
            x, y = self.xy[k]
            px, py = int(x // p), int(y // p)
            for yy in range(py - 1, py + 2):
                for xx in range(px - 1, px + 2):
                    if 0 <= xx < S and 0 <= yy < S:
                        X = (xx + sub[None, :]) * p
                        Y = (yy + sub[:, None]) * p
                        c[yy * S + xx] += np.mean((X - x) ** 2 + (Y - y) ** 2 <= HEAD_R ** 2)
        return np.minimum(c, 1.0)

    def describe(self):
        a = self.allowed
        return f'{self.name}: {self.n} nails ({self.n_rim} rim + {self.n - self.n_rim} inner), ' \
               f'{int(a.sum())}/{len(a)} chords allowed'


# ── problem objects ──────────────────────────────────────────────────────
def make_problem(img, setup, lay: Layout):
    """A grey LayerProblem (target, weights, tones) whose chord data is the layout's."""
    lp = layers.LayerProblem(solver._square_grey(img, lay.size), threads=[[t] for t in setup.threads],
                             board=[setup.board], nails=8, size=lay.size, phys=setup.physical(),
                             min_gap=1)
    lp.nails, lp.cache, lp.off, lp.idx, lp.cov = lay.n, lay.cache, lay.cache.off, lay.cache.idx, lay.cov
    lp.E = len(lay.ends)
    lp.allowed = lay.allowed
    lp.lay = lay
    return lp


@nb.njit(cache=True)
def _starts(off, idx, cov, T, Rc, rc, threads, board, ft, w, ends, allowed, lut):
    K = T.shape[0]
    out = np.zeros(K, np.int64)
    for k in range(K):
        best = -1e300
        for e in range(ends.shape[0]):
            if not allowed[e]:
                continue
            g = _gain_grey(e, k, off, idx, cov, T, Rc, rc, threads, board, ft, w, lut)
            if g > best:
                best = g
                out[k] = ends[e, 0]
    return out


@nb.njit(cache=True)
def _greedy(off, idx, cov, T, threads, board, ft, w, n, starts, budgets, allowed, cap, lut):
    K = T.shape[0]
    S2 = T.shape[1]
    Rc = np.empty(S2)
    rc = np.empty(S2)
    _composite_grey(T, threads, board, ft, lut, Rc, rc)
    width = min(budgets.max(), cap) + 1
    paths = np.full((K, width), -1, np.int32)
    lens = np.ones(K, np.int64)
    at = starts.copy()
    for k in range(K):
        paths[k, 0] = starts[k]
    used = np.zeros((K, allowed.shape[0]), np.uint8)
    who = np.empty(cap, np.int8)
    gains = np.empty(cap)
    placed = 0
    while placed < cap:
        best = 0.0
        bk = -1
        bj = -1
        for k in range(K):
            if lens[k] - 1 >= budgets[k]:
                continue
            for j in range(n):
                if j == at[k]:
                    continue
                e = edge_id(at[k], j, n)
                if not allowed[e] or used[k, e]:
                    continue
                g = _gain_grey(e, k, off, idx, cov, T, Rc, rc, threads, board, ft, w, lut)
                if g > best:
                    best = g
                    bk = k
                    bj = j
        if bk < 0:
            break
        e = edge_id(at[bk], bj, n)
        _apply_grey(e, bk, off, idx, cov, T, Rc, rc, threads, board, ft, lut)
        used[bk, e] = 1
        paths[bk, lens[bk]] = bj
        lens[bk] += 1
        at[bk] = bj
        who[placed] = bk
        gains[placed] = best
        placed += 1
    return paths, lens, who[:placed], gains[:placed]


def greedy(lp, budget, heads=True):
    """Joint greedy (single or several grey threads) on the layout of lp. Heads of interior nails
    are pre-applied to layer 0's transmission (they are as dark as the bottom thread)."""
    lay = lp.lay
    T = lp.new_T()
    if heads and lay.n > lay.n_rim:
        T[0] *= 1.0 - lay.head_cov()
    lut = lstar_lut()
    Rc = np.empty(T.shape[1]); rc = np.empty(T.shape[1])
    _composite_grey(T, lp.threads, lp.board, lp.f_target, lut, Rc, rc)
    ends = lay.ends.astype(np.int64)
    starts = _starts(lp.off, lp.idx, lp.cov, T, Rc, rc, lp.threads, lp.board, lp.f_target, lp.w,
                     ends, lay.allowed, lut)
    paths, lens, who, gains = _greedy(lp.off, lp.idx, lp.cov, T, lp.threads, lp.board, lp.f_target,
                                      lp.w, lp.nails, starts, np.full(lp.K, budget, np.int64),
                                      lay.allowed, int(budget), lut)
    return [paths[k, :lens[k]].copy() for k in range(lp.K)], who.astype(np.int64)


# ── real piece with arbitrary nails and heads ────────────────────────────
@nb.njit(cache=True)
def _disc(T, cx, cy, r):
    H, W = T.shape
    for y in range(max(int(cy - r - 2), 0), min(int(cy + r + 3), H)):
        for x in range(max(int(cx - r - 2), 0), min(int(cx + r + 3), W)):
            d = math.hypot(x - cx, y - cy)
            c = min(max(r + 0.5 - d, 0.0), 1.0)
            if c > 0:
                T[y, x] *= 1.0 - c


class RealPieceXY(occlusion.RealPiece):
    def __init__(self, lp, heads=True):
        super().__init__(lp)
        lay = lp.lay
        self.px = lay.xy / self.hmm - 0.5
        if heads:
            for k in lay.head_idx:
                _disc(self.T[0], self.px[k, 0], self.px[k, 1], HEAD_R / self.hmm)


def real_curve(lp, paths, every=100, heads=True):
    """(chords, estimated dL) of the real piece seen through the eye model; single thread or the
    layers grown in proportion (as common.real_curve_paths)."""
    obj = perceptual.Perceptual(lp)
    rp = RealPieceXY(lp, heads)
    lens = np.array([len(p) - 1 for p in paths])
    total = int(lens.sum())
    ks, ds, cs = [0], [obj.dL(rp.reflectance())], [np.zeros(len(paths), np.int64)]
    done = np.zeros(len(paths), np.int64)
    for m in list(range(every, total, every)) + [total]:
        want = np.minimum(np.round(lens * m / max(total, 1)).astype(np.int64), lens)
        for k, p in enumerate(paths):
            if want[k] > done[k]:
                rp.add_path(k, p[done[k]:want[k] + 1])
                done[k] = want[k]
        ks.append(int(done.sum())); ds.append(obj.dL(rp.reflectance())); cs.append(done.copy())
    return np.array(ks), np.array(ds), np.array(cs)


def stop(lp, paths, every=100, heads=True, limit=None):
    ks, ds, cs = real_curve(lp, paths, every, heads)
    if limit is not None:
        ok = ks <= limit
        ks, ds, cs = ks[ok], ds[ok], cs[ok]
    c = cs[int(np.argmin(ds))]
    return [np.asarray(p)[:c[k] + 1] for k, p in enumerate(paths)]


# ── physical scorer ──────────────────────────────────────────────────────
def simulate(paths, lay: Layout, threads, board, phys, heads=True, head_layer=0, head_refl=None):
    """Hi-res occlusion, layers composited bottom to top, nail heads as discs (in `head_layer`'s tone
    unless head_refl is given: then drawn on top in that tone)."""
    threads = np.atleast_1d(np.asarray(threads, np.float64))
    f = phys.hires_factor()
    n_hi = phys.eval_px * f
    hmm = phys.diameter_mm / n_hi
    acc = np.full((n_hi, n_hi), np.float32(board), np.float32)
    px = lay.xy / hmm - 0.5
    for k, p in enumerate(paths):
        T = np.ones((n_hi, n_hi), np.float32)
        p = np.asarray(p)
        if len(p) >= 2:
            a, b = px[p[:-1]], px[p[1:]]
            physics._render_hires(T, a[:, 0].copy(), a[:, 1].copy(), b[:, 0].copy(), b[:, 1].copy(),
                                  0.5 * phys.thread_mm / hmm, phys.opacity)
        if heads and head_refl is None and k == head_layer:
            for m in lay.head_idx:
                _disc(T, px[m, 0], px[m, 1], HEAD_R / hmm)
        acc = acc * T + np.float32(threads[k]) * (1 - T)
    if heads and head_refl is not None:
        T = np.ones((n_hi, n_hi), np.float32)
        for m in lay.head_idx:
            _disc(T, px[m, 0], px[m, 1], HEAD_R / hmm)
        acc = acc * T + np.float32(head_refl) * (1 - T)
    return physics._box_down(acc, f)[..., None]


def score(paths, lay: Layout, setup, name, heads=True, return_lin=False):
    phys = setup.physical()
    lin = simulate(paths, lay, setup.threads, setup.board, phys, heads)
    vts = common._target_views(name, setup)
    mask = physics.board_mask(phys.eval_px)
    out = {}
    for d in common.DISTANCES:
        vr = layers.view(lin, phys, d, board=[setup.board])[..., 0]
        tag = f'{d / 1000:g}m'
        out[f'dL_{tag}'] = float(np.sqrt(np.mean(((vr - vts[d])[mask] * 100) ** 2)))
        if d == 2000.0:
            out['ms_ssim_2m'] = metrics.likeness(vr, vts[d], mask, phys.eval_mm)['ms_ssim']
    visits = np.zeros(lay.n, np.int64)
    length = 0.0
    lines = 0
    for p in paths:
        p = np.asarray(p)
        if len(p) < 2:
            continue
        lines += len(p) - 1
        length += float(np.linalg.norm(lay.xy[p[1:]] - lay.xy[p[:-1]], axis=1).sum())
        np.add.at(visits, p, 1)
    inner = visits[lay.n_rim:]
    out.update(lines=lines, thread_m=length / 1000, nails=lay.n, n_inner=lay.n - lay.n_rim,
               max_wraps=int(visits.max()), mean_wraps_rim=float(visits[:lay.n_rim].mean()),
               mean_wraps_inner=float(inner.mean()) if len(inner) else 0.0,
               max_wraps_inner=int(inner.max()) if len(inner) else 0,
               inner_used=int((inner > 0).sum()) if len(inner) else 0)
    if return_lin:
        out['_lin'] = lin
    return out


def dark_nails(img, count, min_sep=30.0, rmax=0.92, sigma_mm=12.0, size=250, mode='dark'):
    """Image-adaptive interior nail positions (mm): greedily the darkest (smoothed) spots of the
    target, at least min_sep apart, inside rmax of the radius. mode 'dark' / 'mid' (edges: gradient)."""
    from scipy import ndimage
    g = solver._square_grey(img, size)
    lin = physics.srgb_to_linear(g)
    pitch = D_MM / size
    if mode == 'dark':
        score = 1.0 - ndimage.gaussian_filter(physics.linear_to_lstar(lin), sigma_mm / pitch)
    else:
        L = ndimage.gaussian_filter(physics.linear_to_lstar(lin), 2.0)
        score = ndimage.gaussian_filter(np.hypot(ndimage.sobel(L, 0), ndimage.sobel(L, 1)), sigma_mm / pitch)
    yy, xx = np.mgrid[0:size, 0:size]
    X, Y = (xx + 0.5) * pitch, (yy + 0.5) * pitch
    score = np.where(np.hypot(X - R_MM, Y - R_MM) <= rmax * R_MM, score, -1e9)
    out = []
    for _ in range(count):
        i = int(np.argmax(score))
        if score.ravel()[i] < -1e8:
            break
        y, x = divmod(i, size)
        out.append((X[y, x], Y[y, x]))
        score = np.where(np.hypot(X - X[y, x], Y - Y[y, x]) < min_sep, -1e9, score)
    return np.array(out)
