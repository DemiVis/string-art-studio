"""Path-preserving node-replacement local search on the real-piece state, perceptual objective.
Each round: read the real state back, score every (thread, node) -> best replacement nail b'
(remove chords (prev,b),(b,next), add (prev,b'),(b',next)) with first-order+diagonal gains from
per-chord tables, apply the top non-adjacent moves as a batch, rebuild the real piece and keep
the batch only if the real eye-blurred error improved (else halve the batch)."""
from __future__ import annotations
import os, sys, time
import numpy as np
import numba as nb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clg import *
from clg import _slope
from sart.geometry import edge_id, nail_gap


@nb.njit(cache=True)
def rem_gain(e, k, off, idx, cov, Tw, threads, board, g, s, h):
    out = 0.0
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        c = min(cov[p], 0.98)
        dR = _slope(Tw, q, k, threads, board) * Tw[k, q] * (1.0 / (1.0 - c) - 1.0)
        out -= g[q] * dR + h * s[q] * dR * dR
    return out


@nb.njit(cache=True)
def add_table(K, E, off, idx, cov, Tw, threads, board, g, s, h, mode, lam, Rc, rc, ft, w, lut, allowed):
    tab = np.full((K, E), -1e30)
    for k in range(K):
        for e in range(E):
            if allowed[e]:
                tab[k, e] = gain_perc(e, k, off, idx, cov, Tw, threads, board, g, s, h, mode, lam, Rc, rc, ft, w, lut)
    return tab


@nb.njit(cache=True)
def node_scan(path, k, n, min_gap, off, idx, cov, Tw, threads, board, g, s, h, tab):
    L = path.shape[0]
    bg = np.full(L, -1e30)
    bb = np.full(L, -1, np.int64)
    for i in range(L):
        b = path[i]
        pv = path[i - 1] if i > 0 else -1
        nx = path[i + 1] if i < L - 1 else -1
        rg = 0.0
        if pv >= 0:
            rg += rem_gain(edge_id(pv, b, n), k, off, idx, cov, Tw, threads, board, g, s, h)
        if nx >= 0:
            rg += rem_gain(edge_id(b, nx, n), k, off, idx, cov, Tw, threads, board, g, s, h)
        for j in range(n):
            if j == b:
                continue
            a = 0.0
            if pv >= 0:
                if nail_gap(pv, j, n) < min_gap:
                    continue
                a += tab[k, edge_id(pv, j, n)]
            if nx >= 0:
                if nail_gap(nx, j, n) < min_gap:
                    continue
                a += tab[k, edge_id(j, nx, n)]
            if rg + a > bg[i]:
                bg[i] = rg + a
                bb[i] = j
    return bg, bb


def build(st, paths):
    st.rp.T[:] = 1.0
    for k, p in enumerate(paths):
        st.rp.add_path(k, np.asarray(p))
    st.resync()


def refine(img, setup, paths, rounds=10, nmoves=60, h_scale=1.0, verbose=False, t_max=1e9):
    t0 = time.time()
    lp = problem(img, setup)
    obj = perceptual.Perceptual(lp)
    st = State(lp, obj)
    paths = [np.asarray(p, np.int64).copy() for p in paths]
    build(st, paths)
    cur = obj.dL(st.Rc)
    h = st.h * h_scale
    n = lp.nails
    hist = [cur]
    for r in range(rounds):
        if time.time() - t0 > t_max:
            break
        g, s = st.percept()
        tab = add_table(lp.K, lp.E, lp.off, lp.idx, lp.cov, st.Tw, lp.threads, lp.board, g, s, h, 1, 1.0,
                        st.Rc, st.rc, lp.f_target, lp.w, st.lut, lp.allowed)
        cands = []
        for k in range(lp.K):
            bg, bb = node_scan(paths[k], k, n, lp.min_gap, lp.off, lp.idx, lp.cov, st.Tw, lp.threads, lp.board,
                               g, s, h, tab)
            for i in np.nonzero(bg > 0)[0]:
                cands.append((bg[i], k, int(i), int(bb[i])))
        cands.sort(reverse=True)
        ok = False
        while nmoves >= 1 and cands:
            new = [p.copy() for p in paths]
            taken = set()
            m = 0
            for gn, k, i, j in cands:
                if (k, i) in taken or (k, i - 1) in taken or (k, i + 1) in taken:
                    continue
                new[k][i] = j
                taken.add((k, i))
                m += 1
                if m >= nmoves:
                    break
            if m == 0:
                break
            build(st, new)
            val = obj.dL(st.Rc)
            if verbose:
                print(f'round {r} moves {m} dL {cur:.3f} -> {val:.3f}  t {time.time() - t0:.0f}', flush=True)
            if val < cur - 1e-4:
                paths, cur, ok = new, val, True
                hist.append(cur)
                break
            nmoves //= 2
        if not ok:
            build(st, paths)
            break
    return paths, hist
