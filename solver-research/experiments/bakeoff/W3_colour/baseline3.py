"""3-channel port of the app's worker (own copy of sart/baseline.py extended to
colour): sRGB values, alpha-blend per channel, sequential layers, same guards.
Mirrors pickBest/applyEdge C===3 branch of js/stringart.worker.js, same
float32 state and summation order."""
import math, os, sys, time
import numba as nb
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
from sart.geometry import ChordCache, edge_id, nail_gap, DEFAULT_OFFSET
from sart import baseline

INV255 = 1.0 / 255.0


def hex_rgb(h):
    h = h.lstrip('#')
    return [int(h[k:k + 2], 16) / 255.0 for k in (0, 2, 4)]


@nb.njit(cache=True)
def _greedy3(off, idx, cov, lf, cur, tgt, n, start, lines, alpha, c0, c1, c2,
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
            g = 0.0
            for p in range(off[e], off[e + 1], stride):
                b = idx[p] * 3
                a = alpha * np.float64(cov[p]) * INV255
                v = np.float64(cur[b]); u = a * (v - c0); g += u * (2 * (v - np.float64(tgt[b])) - u)
                v = np.float64(cur[b + 1]); u = a * (v - c1); g += u * (2 * (v - np.float64(tgt[b + 1])) - u)
                v = np.float64(cur[b + 2]); u = a * (v - c2); g += u * (2 * (v - np.float64(tgt[b + 2])) - u)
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
            b = idx[p] * 3
            a = alpha * np.float64(cov[p]) * INV255
            v = np.float64(cur[b]); cur[b] = v - a * (v - c0)
            v = np.float64(cur[b + 1]); cur[b + 1] = v - a * (v - c1)
            v = np.float64(cur[b + 2]); cur[b + 2] = v - a * (v - c2)
        used[e] += 1
        k += 1
        path[k] = bj
        at = bj
    return path[:k + 1]


_store = {}


def solve3(target, layers, bg_hex='#ffffff', nails=240, size=500, offset=DEFAULT_OFFSET, min_gap=8,
           reuse=0.3, early_stop=True, cache=None):
    """target (size,size,3) float32 sRGB; layers [(hex, lines, alpha, start)]. -> list of paths"""
    cc = cache
    if cc is None:
        key = (nails, size)
        if key not in _store:
            _store.clear(); _store[key] = ChordCache(nails, size, offset)
        cc = _store[key]
    tgt = np.ascontiguousarray(target, np.float32).reshape(-1)
    cur = np.empty(size * size * 3, np.float32)
    cur.reshape(-1, 3)[:] = np.array(hex_rgb(bg_hex), np.float32)
    stride = max(1, min(4, int(math.floor(nails * 0.6366 * size * 3 / 160000 + 0.5))))
    lf = np.ones(cc.len.shape[0], np.float32)
    used = np.zeros(cc.len.shape[0], np.uint16)
    paths = []
    t0 = time.perf_counter()
    for hexs, lines, alpha, start in layers:
        c = hex_rgb(hexs)
        paths.append(np.asarray(_greedy3(cc.off, cc.idx, cc.cov, lf, cur, tgt, nails, start, lines,
                                         alpha, c[0], c[1], c[2], min_gap, reuse, early_stop, stride, used)))
    return paths, cur.reshape(size, size, 3), time.perf_counter() - t0
