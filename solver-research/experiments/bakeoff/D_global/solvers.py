"""Bake-off entries of family D (global formulations). Contract:
fn(img_srgb, setup, lines) -> [path]."""
import numpy as np
from gl import Glob, relax_x, relax_and_fix, round_topk, route_chords, greedy_x, real_dL


def d_topk(img, setup, lines, iters=100, mix=(1, 0)):
    """Perceptual relaxation at the budget, top-k rounding, Eulerian routing."""
    G = Glob(img, setup)
    B = lines - 10
    x = relax_x(G, B, iters=iters, mix=mix)
    return [route_chords(G, round_topk(G, x, B), lines)]


def d_warm(img, setup, lines):
    """Relaxation warm-started at the greedy solution, top-k rounding."""
    G = Glob(img, setup)
    B = lines - 10
    x = relax_x(G, B, iters=100, x0=greedy_x(G, img, B))
    return [route_chords(G, round_topk(G, x, B), lines)]


def d_fix(img, setup, lines):
    """Perceptual relaxation + iterative (relax-and-fix) rounding + routing."""
    G = Glob(img, setup)
    B = lines - 10
    return [route_chords(G, relax_and_fix(G, B), lines)]


def d_tomo(img, setup, lines):
    """Density-space least squares (tomography), box + budget, top-k rounding."""
    G = Glob(img, setup)
    B = lines - 10
    x = relax_x(G, B, iters=100, mix=(0, 0, 1))
    return [route_chords(G, round_topk(G, x, B), lines)]


def d_corr(img, setup, lines, rounds=3, iters=100):
    """Defect-corrected relaxation: start from the (routed) greedy piece; each
    round shifts the model by the real-minus-model reflectance of the current
    integer piece, re-relaxes the perceptual objective (warm), rounds top-k,
    routes; keeps the piece whose real piece is best (eye model)."""
    from gl import set_delta, relax_x
    G = Glob(img, setup)
    B = lines - 10
    x = greedy_x(G, img, B)
    xi = x
    path = route_chords(G, xi, lines)
    best, bd = path, real_dL(G, path)
    for _ in range(rounds):
        set_delta(G, xi, path)
        x = relax_x(G, B, iters=iters, x0=x)
        xi = round_topk(G, x, B)
        path = route_chords(G, xi, lines)
        d = real_dL(G, path)
        if d < bd:
            best, bd = path, d
    return [best]


def d_omp(img, setup, lines):
    """Box-constrained OMP on the perceptual objective, top-k rounding."""
    from gl import omp
    G = Glob(img, setup)
    B = lines - 10
    x = omp(G, B)
    return [route_chords(G, round_topk(G, x, B), lines)]
