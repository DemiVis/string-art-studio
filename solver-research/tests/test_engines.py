"""Checks of the eye engine and the solver API.

    python -m pytest tests/ -q          (from solver-research/; ~1-2 min the first time,
                                         while numba compiles; ~10 s after)

Small boards and few lines, so they are quick. They check invariants, not
likeness; the likeness numbers are in results/ (see README).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import closedloop, layers, occlusion, perceptual, physics, solver  # noqa: E402

SMALL = dict(nails=120, working_px=80, diameter_mm=300.0, thread_mm=0.3)


def _image(n=96, seed=0):
    """A smooth procedural image (a dark disc on a gradient)."""
    yy, xx = np.mgrid[0:n, 0:n] / (n - 1.0)
    img = 0.25 + 0.6 * xx
    img[(xx - 0.45) ** 2 + (yy - 0.5) ** 2 < 0.06] = 0.08
    rng = np.random.default_rng(seed)
    return np.clip(img + 0.02 * rng.standard_normal((n, n)), 0, 1)


def _problem(preset='two-tone'):
    from dataclasses import replace
    setup = replace(solver.PRESETS[preset], **SMALL)
    return setup, solver._problem(_image(), setup)


def _three_threads():
    """A grey problem with three threads (bottom to top), to exercise K > 2."""
    from dataclasses import replace
    setup = replace(solver.PRESETS['two-tone'], threads=(0.0056, 0.2, 0.8), **SMALL)
    return setup, solver._problem(_image(), setup)


def _random_chords(lp, n, seed):
    rng = np.random.default_rng(seed)
    return [(int(rng.integers(lp.K)), *(int(v) for v in rng.choice(lp.nails, 2, replace=False)))
            for _ in range(n)]


def test_lay_renders_like_physics_and_reports_every_touched_pixel():
    _, lp = _three_threads()
    rp = occlusion.RealPiece(lp)
    ref = np.ones_like(rp.T)
    for k, a, b in _random_chords(lp, 120, 4):
        before = rp.T[k].copy()
        qs = rp.add(k, a, b)
        p, q = rp.px[a], rp.px[b]
        physics._render_hires(ref[k], np.array([p[0]]), np.array([p[1]]), np.array([q[0]]),
                              np.array([q[1]]), rp.half, rp.opacity)
        assert np.array_equal(rp.T[k], ref[k])
        ys, xs = np.nonzero(rp.T[k] != before)
        changed = np.unique((ys // rp.m) * rp.S + xs // rp.m)
        assert np.all(np.isin(changed, qs)) and len(np.unique(qs)) == len(qs)
    assert not rp._mark.any()


def test_add_path_equals_chord_by_chord():
    _, lp = _problem()
    a, b = occlusion.RealPiece(lp), occlusion.RealPiece(lp)
    path = np.array([0, 30, 71, 12, 95, 40])
    a.add_path(1, path)
    for u, v in zip(path[:-1], path[1:]):
        b.add(1, u, v)
    assert np.array_equal(a.T, b.T)


@pytest.mark.parametrize('three', [False, True])
def test_real_piece_read_back_is_exact(three):
    _, lp = _three_threads() if three else _problem()
    rp = occlusion.RealPiece(lp)
    Tw, R = lp.new_T(), np.full(lp.size ** 2, float(lp.board[0]))
    for k, a, b in _random_chords(lp, 150, 1):
        rp.read_back(k, rp.add(k, a, b), Tw, R)
    assert np.abs(R - rp.reflectance()).max() < 1e-6
    assert np.abs(Tw - rp.transmission()).max() < 1e-6


def test_perceptual_terms_gradient_with_weights():
    _, lp = _problem()
    w = 1.0 + np.random.default_rng(2).random(lp.size ** 2)
    eye = perceptual.Perceptual(lp, weights=w)
    R = 0.2 + 0.5 * np.random.default_rng(3).random(lp.size ** 2)
    v, g, s = eye.terms(R)
    assert v == pytest.approx(eye.error(R))
    d = np.zeros_like(R)
    d[lp.size * (lp.size // 2) + lp.size // 3] = 1e-6
    fd = (eye.error(R + d) - eye.error(R - d)) / 2e-6
    assert fd == pytest.approx(float(g @ d) / 1e-6, rel=1e-4)
    assert np.all(s >= 0)


def test_perceptual_fast_terms_match_exact():
    _, lp = _problem()
    S = lp.size
    eye = perceptual.Perceptual(lp, weights=1.0 + np.random.default_rng(5).random(S * S))
    R = 0.05 + 0.6 * np.random.default_rng(6).random(S * S)
    R[:50] = 0.0                                   # the bare edge cases
    R[50:100] = -1e-4
    R[100:150] = 216 / 24389
    v0, g0, s0 = eye.terms(R)
    v1, g1, s1 = eye.terms(R, fast=True)
    assert v1 == pytest.approx(v0, rel=1e-5)
    assert np.abs(g1 - g0).max() <= 1e-4 * np.abs(g0).max()
    far = np.abs(eye._blur(R, eye.board) - 216 / 24389) > 1e-5   # away from L*'s branch point
    np.testing.assert_allclose(s1[far], s0[far], rtol=1e-4)
    g_before = g1.copy()
    eye.terms(0.5 * R, fast=True)                  # a later call must not change earlier results
    np.testing.assert_array_equal(g1, g_before)


def test_eye_engine_defaults():
    import inspect
    d = {k: p.default for k, p in inspect.signature(closedloop.solve).parameters.items()}
    assert d['grad_every'] == 1 and d['fast_grad'] is True and d['hires_mm'] == 0.1
    _, lp = _problem()
    with pytest.raises(ValueError):
        closedloop.solve(lp, 10, hires_mm=0)


def test_eye_solve_checkpoints_and_replay():
    _, lp = _problem()
    r = closedloop.solve(lp, 300, check_every=50)
    assert len(r.order) == 300 and r.order.dtype == np.int64
    assert [len(p) - 1 for p in r.paths] == list(np.bincount(r.order, minlength=lp.K))
    assert r.checkpoints[0, 0] == 0 and r.checkpoints[-1, 0] == 300
    assert np.all(r.gains > 0)
    # replaying the same order on a fresh real piece gives the same checkpoints
    cp = closedloop.replay(lp, r.paths, r.order, check_every=50)
    np.testing.assert_allclose(cp, r.checkpoints, atol=1e-9)


def test_eye_solve_paths_are_valid():
    _, lp = _problem()
    r = closedloop.solve(lp, 200)
    for p in r.paths:
        steps = np.abs(np.diff(p))
        gaps = np.minimum(steps, lp.nails - steps)
        assert gaps.min() >= lp.min_gap
        chords = {tuple(sorted(c)) for c in zip(p[:-1], p[1:])}
        assert len(chords) == len(p) - 1          # no chord twice on one thread


def test_uniform_weights_change_nothing():
    _, lp = _problem()
    a = closedloop.solve(lp, 120)
    b = closedloop.solve(lp, 120, weights=np.full(lp.size ** 2, 3.0))
    for p, q in zip(a.paths, b.paths):
        np.testing.assert_array_equal(p, q)


def test_api_stop_cuts_at_best_checkpoint():
    setup, _ = _problem()
    plan = solver.solve(_image(), setup, 400, check_every=50)
    cp = plan.checkpoints
    assert plan.engine == 'eye'
    assert plan.lines == int(cp[np.argmin(cp[:, 1]), 0])
    assert plan.curve()[-1] == pytest.approx(cp[:, 1].min())
    full = solver.solve(_image(), setup, 400, check_every=50, stop=False)
    assert full.lines >= plan.lines
    for p, q in zip(plan.paths, full.at(plan.lines)):
        np.testing.assert_array_equal(p, q)


def test_model_engine_unchanged():
    setup, lp = _problem('classic')
    plan = solver.solve(_image(), setup, 300, engine='model', stop=False)
    r = layers.joint_greedy(lp, [300] * lp.K, total=300)
    for p, q in zip(plan.paths, r.paths):
        np.testing.assert_array_equal(p, q)
    assert plan.checkpoints is None
    assert plan.curve()[-1] == pytest.approx(
        100 * np.sqrt((r.err0 - r.gains.sum()) / lp.w.sum()))


def test_model_engine_with_stop_matches_replay():
    setup, lp = _problem()
    plan = solver.solve(_image(), setup, 300, engine='model', check_every=50)
    full = layers.joint_greedy(lp, [300] * lp.K, total=300)
    cp = closedloop.replay(lp, full.paths, full.order, check_every=50)
    np.testing.assert_allclose(plan.checkpoints, cp)
    assert plan.lines == int(cp[np.argmin(cp[:, 1]), 0])


def test_plan_json_round_trip():
    setup, _ = _problem()
    plan = solver.solve(_image(), setup, 100, check_every=50)
    import json
    d = json.loads(json.dumps(plan.to_json()))
    assert d['engine'] == 'eye' and len(d['checkpoints']) == len(plan.checkpoints)
    assert sum(len(l['nails']) - 1 for l in d['layers']) == plan.lines


def test_eye_weights_steer_the_solve():
    setup, lp = _problem()
    S = lp.size
    w = np.zeros((96, 96))
    w[:, :48] = 1.0                       # only the left half matters
    plan = solver.solve(_image(), setup, 200, weights=w, stop=False)
    free = solver.solve(_image(), setup, 200, stop=False)
    assert any(len(p) != len(q) or np.any(p != q) for p, q in zip(plan.paths, free.paths))
    with pytest.raises(ValueError):
        perceptual.Perceptual(lp, weights=np.zeros(S * S))


def test_cli_smoke(tmp_path):
    from PIL import Image
    f = tmp_path / 'in.png'
    Image.fromarray((_image() * 255).astype(np.uint8)).save(f)
    solver.main([str(f), '--build', 'app', '--setup', 'classic', '--engine', 'model', '--lines', '60',
                 '--nails', '120', '--jitter', '0', '--out', str(tmp_path / 'out')])
    import json
    d = json.load(open(tmp_path / 'out' / 'plan.json'))
    assert d['setup']['nails'] == 120 and d['setup']['jitter'] == 0.0 and d['engine'] == 'model'
    assert (tmp_path / 'out' / 'preview.png').exists()
    with pytest.raises(SystemExit):
        solver.main([str(f), '--lines', '0'])


def test_bad_arguments():
    setup, _ = _problem()
    with pytest.raises(ValueError):
        solver.solve(_image(), setup, 10, engine='nope')
    with pytest.raises(ValueError):
        solver.solve(_image(), setup, 10, weights=-np.ones((96, 96)))
