"""Faithful port of the app's greedy solver (js/stringart.worker.js).

Same chord cache, same float32 board state, same evaluation order, same
tie-breaking, same guards (min nail gap, repeat penalty, long-line bias,
early stop). `tools/check_baseline.py` runs the real worker under Node on
identical inputs and checks that the threading sequences are identical.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numba as nb
import numpy as np

from .geometry import DEFAULT_OFFSET, ChordCache, edge_id, nail_gap

INV255 = 1.0 / 255.0


def luma(r, g, b):
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def hex_grey(hexstr: str) -> float:
    """The app's single-channel value for a colour: Rec.709 luma of /255 values."""
    h = hexstr.lstrip('#')
    r, g, b = (int(h[k:k + 2], 16) / 255.0 for k in (0, 2, 4))
    return luma(r, g, b)


@dataclass
class BaselineConfig:
    """App defaults (index.html) for a single black thread."""
    nails: int = 240
    size: int = 500
    offset: float = DEFAULT_OFFSET
    min_gap: int = 8
    reuse: float = 0.3
    len_bias: float = 0.0
    early_stop: bool = True
    lines: int = 4000
    alpha: float = 0.10
    thread_hex: str = '#111111'
    bg_hex: str = '#ffffff'
    start: int = 0
    # the app's layer list: (hex, lines, alpha, start) solved one after the
    # other on one shared board; None = one layer from the fields above
    layers: list | None = None

    def layer_list(self):
        if self.layers is None:
            return [(self.thread_hex, self.lines, self.alpha, self.start)]
        return [tuple(L) for L in self.layers]


@dataclass
class Result:
    path: np.ndarray                    # nail sequence of the first layer (even if empty), len = lines + 1
    nails: int
    offset: float = DEFAULT_OFFSET
    angles: np.ndarray | None = None    # non-uniform layouts only
    solve_s: float = 0.0
    info: dict = field(default_factory=dict)


@nb.njit(cache=True)
def _greedy(off, idx, cov, lf, cur, tgt, n, start, lines, alpha, c0,
            min_gap, reuse, early_stop, stride, used):
    path = np.empty(lines + 1, np.int32)
    path[0] = start
    at = start
    k = 0
    for _ in range(lines):
        best = -math.inf if not early_stop else 0.0
        bj = -1
        for j in range(n):
            if j == at:
                continue
            if nail_gap(at, j, n) < min_gap:
                continue
            e = edge_id(at, j, n)
            s = off[e]
            en = off[e + 1]
            g = 0.0
            for p in range(s, en, stride):
                px = idx[p]
                v = np.float64(cur[px])
                u = alpha * np.float64(cov[p]) * INV255 * (v - c0)
                g += u * (2 * (v - np.float64(tgt[px])) - u)
            if g <= 0 and early_stop:
                continue
            pen = 1 + reuse * used[e]
            raw = g * stride * np.float64(lf[e])
            score = raw / pen if raw > 0 else raw * pen
            if score > best:
                best = score
                bj = j
        if bj < 0:
            break
        e = edge_id(at, bj, n)
        for p in range(off[e], off[e + 1]):
            px = idx[p]
            v = np.float64(cur[px])
            u = alpha * np.float64(cov[p]) * INV255 * (v - c0)
            cur[px] = v - u
        used[e] += 1
        k += 1
        path[k] = bj
        at = bj
    return path[:k + 1]


_cache_store: dict = {}


def get_cache(nails: int, size: int, offset: float = DEFAULT_OFFSET) -> ChordCache:
    key = (nails, size, round(offset, 6))
    if key not in _cache_store:
        _cache_store.clear()            # one at a time: they are large
        _cache_store[key] = ChordCache(nails, size, offset)
    return _cache_store[key]


def solve(target: np.ndarray, cfg: BaselineConfig = BaselineConfig(),
          cache: ChordCache | None = None) -> Result:
    """target: (size, size) single-channel values in [0, 1] exactly as the app
    would hand them to the worker (luma, circle-masked, adjustments applied).
    With several layers, `info['paths']` holds every layer's sequence."""
    t0 = time.perf_counter()
    cc = cache or get_cache(cfg.nails, cfg.size, cfg.offset)
    t1 = time.perf_counter()
    tgt = np.ascontiguousarray(target, dtype=np.float32).ravel()
    bg = hex_grey(cfg.bg_hex)
    cur = np.full(cfg.size * cfg.size, bg, dtype=np.float32)
    avg_len = 0.6366 * cfg.size
    work = cfg.nails * avg_len * 1
    stride = max(1, min(4, int(math.floor(work / 160000 + 0.5))))
    if cfg.len_bias == 0:
        lf = np.ones(cc.len.shape[0], np.float32)
    else:
        lf = (np.maximum(cc.len.astype(np.float64), 1) / avg_len) ** cfg.len_bias
        lf = lf.astype(np.float32)
    min_gap = int(min(max(cfg.min_gap, 1), cfg.nails // 2))
    used = np.zeros(cc.len.shape[0], np.uint16)     # shared by all layers, as in the worker
    paths = []
    for hexstr, lines, alpha, start in cfg.layer_list():
        paths.append(np.asarray(_greedy(cc.off, cc.idx, cc.cov, lf, cur, tgt, cfg.nails, start,
                                        lines, alpha, hex_grey(hexstr), min_gap, cfg.reuse,
                                        cfg.early_stop, stride, used)))
    t2 = time.perf_counter()
    return Result(path=paths[0], nails=cfg.nails, offset=cfg.offset,
                  solve_s=t2 - t0, info={'cache_s': t1 - t0, 'search_s': t2 - t1,
                                         'stride': stride, 'model': cur, 'paths': paths})
