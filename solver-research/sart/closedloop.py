"""The eye engine: a joint greedy that judges each chord by what the eye sees
on the real piece, and stops where the real piece looks best.

The model engine (`layers.joint_greedy`) scores chords by per-pixel L*
error of its own coverage model. That model's per-pixel coverage is off by
~0.03-0.04 (sd) against the real occluding thread, and the error it
minimises ignores the eye's blur. So late in a solve it chases its own
model errors and runs past the best physical piece (E11; 9 of 11 images).
This engine changes the objective, not the search:

- state: the real piece (`occlusion.RealPiece`: opaque thread of the real
  width at <= 0.1 mm), read back onto the working grid for exactly the
  pixels each chord touches (so it never drifts from a full render);
- gain of a chord: the drop in eye-blurred L* error it would cause, to
  second order: -sum(g dR) - h sum(s dR^2) (`perceptual.Perceptual.terms`),
  with dR from the layered model on the real state. g and s are refreshed
  after every chord (two float32 FFT blurs, ~5 ms; `grad_every=4` as in
  the bake-off is ~1.6x faster and ~0.15 dL worse in the standard build,
  `results/engine/knobs.md`);
- stop: every `check_every` chords the perceived error of the real piece
  is recorded; the plan is cut where it was lowest.

The search is the same joint greedy as the model engine (every thread its
own continuous path; each step lays the single best next chord of any
thread; free start nails). Bake-off (`results/bakeoff/`, 11 images + a
held-out portrait, physical dL at 2 m): -0.55 dL on two-tone at 4000
lines (better on 11/11), -0.17 on black on white, -0.68 in the
recommended 0.3 mm / 360-nail build (9/11); beam search, lookahead,
annealing, ruin-and-recreate and global relaxations around the model
engine gave nothing. With the gradient refreshed every chord (the
default since `experiments/x_engine_knobs.py`) the standard build gets
8.92 against the greedy's 9.70 and the app's 14.41. It costs ~2-3x the
model engine's time (~35 s for 3000 lines on one core) and one float32
buffer of (pitch /
0.1 mm)^2 hi-res pixels per working pixel per thread (144 MB per thread on
a 600 mm board).

Grey only.
"""
from __future__ import annotations

from typing import NamedTuple

import numba as nb
import numpy as np

from .geometry import edge_id, nail_gap
from .layers import LayerProblem, _slope
from .occlusion import RealPiece
from .perceptual import Perceptual


@nb.njit(cache=True)
def _gain(e, k, off, idx, cov, Tw, threads, board, g, s, h, inside):
    """Predicted drop in perceived error if thread k lays chord e."""
    out = 0.0
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        if not inside[q]:
            continue
        dR = -_slope(Tw, q, k, threads, board) * Tw[k, q] * cov[p]
        out -= g[q] * dR + h * s[q] * dR * dR
    return out


@nb.njit(cache=True)
def _best_move(k, at, n, min_gap, used_k, off, idx, cov, Tw, threads, board, g, s, h, inside):
    """Thread k's best next chord from nail `at`: (gain, nail), nail -1 if none helps."""
    best = 0.0
    bj = -1
    for j in range(n):
        if j == at or nail_gap(at, j, n) < min_gap:
            continue
        e = edge_id(at, j, n)
        if used_k[e]:
            continue
        gn = _gain(e, k, off, idx, cov, Tw, threads, board, g, s, h, inside)
        if gn > best:
            best = gn
            bj = j
    return best, bj


@nb.njit(cache=True)
def _best_chord(k, ends, allowed, off, idx, cov, Tw, threads, board, g, s, h, inside):
    """Thread k's best chord anywhere (where a free start begins)."""
    best = -1e300
    be = 0
    for e in range(ends.shape[0]):
        if not allowed[e]:
            continue
        gn = _gain(e, k, off, idx, cov, Tw, threads, board, g, s, h, inside)
        if gn > best:
            best = gn
            be = e
    return be


class Seen:
    """The real piece on the working grid as a solve builds it, and how the
    eye sees it. `add` lays a chord and refreshes the pixels it touched."""

    def __init__(self, lp: LayerProblem, distance_mm: float = 2000.0, weights=None,
                 hires_mm: float = 0.1):
        self.lp = lp
        self.eye = Perceptual(lp, distance_mm=distance_mm, weights=weights)
        self.rp = RealPiece(lp, max_px_mm=hires_mm)
        self.Tw = lp.new_T()
        self.R = np.full(lp.size * lp.size, float(lp.board[0]))

    def add(self, k, a, b):
        self.rp.read_back(k, self.rp.add(k, a, b), self.Tw, self.R)

    def dL(self) -> float:
        return self.eye.dL(self.R)


class EyeSolve(NamedTuple):
    paths: list               # per thread, bottom first: nail sequence, start nail first
    order: np.ndarray         # thread index of each chord, in solve order (int64)
    gains: np.ndarray         # predicted drop in perceived error of each chord (L*/100 units^2)
    checkpoints: np.ndarray   # (n, 2): lines laid, perceived dL of the real piece (0-100)

    @property
    def best(self) -> int:
        """Line count at the checkpoint where the real piece looked best."""
        return int(self.checkpoints[int(np.argmin(self.checkpoints[:, 1])), 0])


def solve(lp: LayerProblem, max_lines: int, distance_mm: float = 2000.0,
          check_every: int = 100, grad_every: int = 1, weights=None,
          starts=None, hires_mm: float = 0.1, fast_grad: bool = True) -> EyeSolve:
    """Lay up to `max_lines` chords in total, fewer if no chord of any
    thread is predicted to help. Checkpoints at 0, every `check_every`
    chords and the end. weights: optional importance per working pixel
    (S*S,); they weight the perceived error, so a zero-weight pixel still
    counts through the blur where it touches weighted ones (the model
    engine skips zero-weight pixels). starts: optional start nail per
    thread; default the first nail of each thread's best chord on the bare
    board. hires_mm: pixel size of the real piece (at most half the thread
    width is used); memory goes as 1 / hires_mm^2. fast_grad: refresh the
    gradient with float32 FFTs (`Perceptual.terms(fast=True)`, ~3x faster
    per refresh; the same dL to 0.01 on every study image). The bake-off's
    settings were grad_every=4, fast_grad=False."""
    if lp.C != 1:
        raise ValueError('the eye engine handles grey problems only')
    if check_every < 1 or grad_every < 1:
        raise ValueError('check_every and grad_every must be >= 1')
    if hires_mm <= 0:
        raise ValueError('hires_mm must be > 0')
    K, n = lp.K, lp.nails
    seen = Seen(lp, distance_mm, weights, hires_mm)
    eye = seen.eye
    h = eye.line_overlap()
    inside = (lp.w > 0).astype(np.uint8)
    thr, board = lp.threads, lp.board
    _, g, s = eye.terms(seen.R, fast=fast_grad)

    def args():
        return lp.off, lp.idx, lp.cov, seen.Tw, thr, board, g, s, h, inside

    if starts is None:
        ends = lp.cache.ends.astype(np.int64)
        at = np.array([ends[_best_chord(k, ends, lp.allowed, *args()), 0] for k in range(K)],
                      np.int64)
    else:
        at = np.asarray(starts, np.int64).copy()
        if at.shape != (K,) or at.min() < 0 or at.max() >= n:
            raise ValueError(f'starts: need one nail index per thread ({K})')
    used = np.zeros((K, lp.E), np.uint8)
    paths = [[int(a)] for a in at]
    order, gains = [], []
    checkpoints = [(0, seen.dL())]
    for step in range(1, int(max_lines) + 1):
        bk, bj, bg = -1, -1, 0.0
        for k in range(K):
            gn, j = _best_move(k, int(at[k]), n, lp.min_gap, used[k], *args())
            if j >= 0 and gn > bg:
                bg, bk, bj = gn, k, j
        if bk < 0:
            break
        seen.add(bk, at[bk], bj)
        used[bk, edge_id(int(at[bk]), bj, n)] = 1
        paths[bk].append(bj)
        at[bk] = bj
        order.append(bk)
        gains.append(bg)
        if step % grad_every == 0:
            _, g, s = eye.terms(seen.R, fast=fast_grad)
        if step % check_every == 0:
            checkpoints.append((step, seen.dL()))
    if checkpoints[-1][0] != len(order):
        checkpoints.append((len(order), seen.dL()))
    return EyeSolve([np.asarray(p, np.int64) for p in paths], np.asarray(order, np.int64),
                    np.asarray(gains), np.asarray(checkpoints, np.float64))


def replay(lp: LayerProblem, paths, order, distance_mm: float = 2000.0,
           check_every: int = 100, weights=None, hires_mm: float = 0.1) -> np.ndarray:
    """Perceived dL of the real piece at 0, every `check_every` chords and
    the end of any solve order (e.g. the model engine's), as `solve`
    records it: (n, 2) of (lines laid, dL). Its minimum is the real-piece
    stop for that solve."""
    seen = Seen(lp, distance_mm, weights, hires_mm)
    at = [int(p[0]) for p in paths]
    nxt = [1] * len(paths)
    out = [(0, seen.dL())]
    for step, k in enumerate(np.asarray(order, np.int64), 1):
        b = int(paths[k][nxt[k]])
        seen.add(k, at[k], b)
        at[k] = b
        nxt[k] += 1
        if step % check_every == 0:
            out.append((step, seen.dL()))
    if out[-1][0] != len(order):
        out.append((len(order), seen.dL()))
    return np.asarray(out, np.float64)
