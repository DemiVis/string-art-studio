"""The recommended solver, as one small API.

    from sart import solver
    setup = solver.Setup(board=0.20, threads=(0.0056, 0.80))   # grey board, black + white
    plan = solver.solve(image_srgb, setup, max_lines=4000)
    plan.at(2500)            # the same piece stopped at 2500 lines (any prefix is valid)
    plan.curve()             # predicted likeness at every line count, free
    ranked = solver.choose_setup(image_srgb, solver.PRESETS, max_lines=4000)

What it does (evidence: RESEARCH_LOG.md, E01-E06):
- physical image formation: real thread width per pass, transmission
  multiplies along overlapping chords (Beer-Lambert), chord-angle corrected
  coverage, linear-light compositing of board and threads;
- error measured in CIE L* (what the eye sees as lightness steps);
- every thread tone is its own continuous thread (a layer), stacked bottom
  to top; one greedy lays, at each step, the best next chord of any layer;
- 250 px working grid (finer buys nothing at viewing distance, E03).

Grey only: colour threads go through `layers.py` (experimental).

    python -m sart.solver photo.jpg --setup auto --lines 4000 --out out/
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, replace

import numpy as np

from . import layers, physics
from .geometry import DEFAULT_OFFSET, nail_angles

# linear reflectances of common materials (L* in brackets)
BLACK_THREAD = 0.0056     # the app's #111111 (L* 5)
WHITE_THREAD = 0.80       # white cotton / polyester (L* 92)
WHITE_BOARD = 1.0         # the reference white (L* 100)
GREY_BOARD = 0.20         # mid-grey paint or card (L* 52)
LIGHT_GREY_BOARD = 0.50   # light grey (L* 76)


@dataclass(frozen=True)
class Setup:
    """The physical piece. Tones are linear reflectances; threads are listed
    bottom (built first) to top."""
    board: float = WHITE_BOARD
    threads: tuple = (BLACK_THREAD,)
    diameter_mm: float = 600.0
    nails: int = 240
    thread_mm: float = 0.20
    min_gap: int = 8
    working_px: int = 250
    offset: float = DEFAULT_OFFSET
    jitter: float = 0.0        # nail positions jittered by +-jitter x spacing (0.25 removes ring moire)
    seed: int = 0              # for the jitter
    name: str = ''

    def angles(self):
        """Nail angles in radians, or None for the uniform layout."""
        if not self.jitter:
            return None
        rng = np.random.default_rng(self.seed)
        return (nail_angles(self.nails, self.offset)
                + rng.uniform(-self.jitter, self.jitter, self.nails) * (2 * np.pi / self.nails))

    def physical(self, distance_mm: float = 2000.0) -> physics.Physical:
        # thread_refl/board_refl only matter to the single-thread research
        # code; the layered model reads the tones from the Setup itself
        return physics.Physical(diameter_mm=self.diameter_mm, thread_mm=self.thread_mm,
                                thread_refl=self.threads[0], board_refl=self.board,
                                distance_mm=distance_mm)


# The set-ups choose_setup tries by default. E05: picking among these five
# by predicted error gave mean dL 10.76, vs 10.73 picking the same way among
# all ten set-ups tried and 13.92 for 'classic' alone.
PRESETS = {
    'classic': Setup(name='classic'),                                     # black on white
    'two-tone': Setup(board=GREY_BOARD, threads=(BLACK_THREAD, WHITE_THREAD), name='two-tone'),
    'two-tone-wk': Setup(board=GREY_BOARD, threads=(WHITE_THREAD, BLACK_THREAD),
                         name='two-tone-wk'),                             # white under black
    'light-two-tone': Setup(board=LIGHT_GREY_BOARD, threads=(BLACK_THREAD, WHITE_THREAD),
                            name='light-two-tone'),
    'white-two-tone': Setup(threads=(BLACK_THREAD, WHITE_THREAD), name='white-two-tone'),
}


@dataclass
class Plan:
    setup: Setup
    paths: list                    # per layer, bottom first: nail sequence (start nail first)
    order: np.ndarray              # layer index of each chord, in solve order
    gains: np.ndarray              # model-error drop of each chord, in solve order
    err0: float                    # model error of the bare board
    weight: float                  # sum of pixel weights (for RMSE)
    solve_s: float = 0.0

    @property
    def lines(self) -> int:
        return int(len(self.order))

    def at(self, lines: int) -> list:
        """Each layer's nail sequence after the first `lines` chords of the
        solve (clamped to 0..self.lines)."""
        return layers.prefix(self.paths, self.order, int(lines))

    def curve(self) -> np.ndarray:
        """Predicted L* RMSE (working grid, no eye blur) after 0..lines chords
        (weighted RMSE if the solve had weights)."""
        err = self.err0 - np.concatenate([[0.0], np.cumsum(self.gains)])
        return 100.0 * np.sqrt(np.maximum(err, 0.0) / self.weight)

    def lines_within(self, tol_dL: float = 0.5) -> int:
        """Fewest chords whose predicted L* RMSE is within tol_dL of the full plan's."""
        c = self.curve()
        return int(np.argmax(c <= c[-1] + tol_dL))

    def to_json(self) -> dict:
        a = self.setup.angles()
        a = nail_angles(self.setup.nails, self.setup.offset) if a is None else a
        return {'setup': asdict(self.setup),
                'nail_angles_deg': np.degrees(a).round(4).tolist(),   # 0 = right, clockwise (y down)
                'layers': [{'thread': float(t), 'nails': [int(v) for v in p]}
                           for t, p in zip(self.setup.threads, self.paths)],
                'order': self.order.tolist(), 'curve_dL': self.curve().round(3).tolist(),
                'solve_s': self.solve_s}


def _problem(image_srgb, setup: Setup) -> layers.LayerProblem:
    img = _square_grey(image_srgb, setup.working_px)
    return layers.LayerProblem(img, threads=[[t] for t in setup.threads], board=[setup.board],
                               nails=setup.nails, size=setup.working_px,
                               phys=setup.physical(), offset=setup.offset,
                               angles=setup.angles(), min_gap=setup.min_gap)


def solve(image_srgb, setup: Setup = Setup(), max_lines: int = 4000,
          weights: np.ndarray | None = None, starts=None) -> Plan:
    """Solve for up to `max_lines` chords in total (fewer if no chord helps).

    image_srgb: (H, W) grey or (H, W, 3|4) colour, sRGB values in [0, 1]
    (see load_image); centre-cropped to a square.
    weights: optional non-negative (H, W) importance map on the same image
    grid (e.g. higher on a face); cropped and resized like the image.
    starts: optional start nail per thread; default: each thread's best chord.
    The first call in a process also loads numba's compiled code (~1 s)."""
    t0 = time.perf_counter()
    lp = _problem(image_srgb, setup)
    if weights is not None:
        w = np.asarray(weights, np.float64)
        if w.ndim != 2 or np.any(w < 0):
            raise ValueError('weights: a 2-D array of non-negative values')
        lp.w = lp.w * np.clip(_square(w, setup.working_px), 0, None).ravel()
    r = layers.joint_greedy(lp, [max_lines] * lp.K, starts=starts, total=max_lines)
    return Plan(setup, r.paths, r.order, r.gains, r.err0, float(lp.w.sum()),
                time.perf_counter() - t0)


def choose_setup(image_srgb, candidates=PRESETS, max_lines: int = 4000,
                 working_px: int | None = None):
    """Solve each candidate set-up and rank them by predicted L* RMSE at the
    end of its plan (at most `max_lines`; a plan that stops earlier has
    reached its best). Returns [(predicted_dL, plan), ...], best first.
    Likeness only: thread length and build time are in each plan.
    working_px (e.g. 120) ranks on a coarser grid, ~4x faster; the plans
    returned are then at that grid, so re-solve the winner at full size."""
    cands = candidates.values() if isinstance(candidates, dict) else candidates
    if working_px is not None:
        cands = [replace(s, working_px=working_px) for s in cands]
    out = [(float(p.curve()[-1]), p) for p in (solve(image_srgb, s, max_lines) for s in cands)]
    return sorted(out, key=lambda r: r[0])


def render(plan: Plan, lines: int | None = None, distance_mm: float = 2000.0, eval_px: int = 1000):
    """Physical simulation of the finished piece (occluding real-width
    thread at <= 0.1 mm), as the eye sees it at `distance_mm`.
    Returns (eval_px, eval_px) L*/100."""
    phys = replace(plan.setup.physical(distance_mm), eval_px=eval_px)
    paths = plan.paths if lines is None else plan.at(lines)
    lin = layers.simulate(paths, plan.setup.nails, [[t] for t in plan.setup.threads],
                          [plan.setup.board], phys, offset=plan.setup.offset,
                          angles=plan.setup.angles())
    return layers.view(lin, phys, distance_mm, board=[plan.setup.board])[..., 0]


def score(plan: Plan, image_srgb, lines: int | None = None, distance_mm: float = 2000.0):
    """Physical likeness and cost (dL_rmse, ms_ssim, thread_m, build_h, ...)."""
    phys = plan.setup.physical(distance_mm)
    paths = plan.paths if lines is None else plan.at(lines)
    ev = layers.evaluate(paths, plan.setup.nails, [[t] for t in plan.setup.threads],
                         [plan.setup.board], phys, _square_grey(image_srgb, phys.eval_px),
                         angles=plan.setup.angles(), offset=plan.setup.offset)
    ev.pop('_views')
    return ev


# ── image input ──────────────────────────────────────────────────────────
def _square(a, n):
    """Centre-crop a 2-D array to a square and resize it to n x n (Lanczos)."""
    from PIL import Image
    h, w = a.shape
    s = min(h, w)
    a = a[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    if s == n:
        return np.array(a, np.float64)
    im = Image.fromarray(np.asarray(a, np.float32), mode='F')
    return np.asarray(im.resize((n, n), Image.LANCZOS), np.float64)


def _square_grey(img, n):
    """sRGB image -> (n, n) sRGB grey in [0, 1], centre-cropped. Colour is
    reduced to luminance in linear light; an alpha channel is composited
    onto white."""
    a = np.asarray(img, np.float64)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] not in (3, 4)):
        raise ValueError(f'image: expected (H, W), (H, W, 3) or (H, W, 4), got {a.shape}')
    if a.size == 0 or a.min() < 0 or a.max() > 1:
        raise ValueError('image: sRGB values in [0, 1] expected (8-bit data: divide by 255, '
                         'or use load_image)')
    if a.ndim == 3:
        rgb = a[..., :3]
        if a.shape[2] == 4:
            rgb = rgb * a[..., 3:] + (1.0 - a[..., 3:])
        lum = physics.srgb_to_linear(rgb) @ np.array([0.2126, 0.7152, 0.0722])
        a = physics.linear_to_srgb(lum)
    return np.clip(_square(a, n), 0, 1)


def load_image(path):
    """An image file as sRGB values in [0, 1]: (H, W) grey or (H, W, 3|4),
    upright (EXIF orientation applied); 16-bit grey kept at full depth."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ('I;16', 'I;16B', 'I;16L', 'I'):
            return np.clip(np.asarray(im, np.float64) / 65535.0, 0, 1)
        if im.mode not in ('L', 'RGB', 'RGBA'):
            im = im.convert('RGBA' if 'A' in im.mode or 'transparency' in im.info else 'RGB')
        return np.asarray(im, np.float64) / 255.0


# ── command line ─────────────────────────────────────────────────────────
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='python -m sart.solver', description=__doc__.split('\n')[0])
    ap.add_argument('image')
    ap.add_argument('--setup', default='auto', choices=['auto', *PRESETS])
    ap.add_argument('--lines', type=int, default=4000)
    ap.add_argument('--nails', type=int, default=240)
    ap.add_argument('--diameter', type=float, default=600.0, help='board diameter, mm')
    ap.add_argument('--thread', type=float, default=0.20, help='thread width, mm')
    ap.add_argument('--jitter', type=float, default=0.0,
                    help='nail jitter, fraction of the spacing (0.25 removes ring moire)')
    ap.add_argument('--out', default='out')
    a = ap.parse_args(argv)
    img = load_image(a.image)
    geo = dict(nails=a.nails, diameter_mm=a.diameter, thread_mm=a.thread, jitter=a.jitter)
    cands = {k: replace(s, **geo) for k, s in PRESETS.items()}
    if a.setup == 'auto':
        ranked = choose_setup(img, cands, a.lines)
        for d, p in ranked:
            print(f'{p.setup.name:15s} predicted dL {d:6.2f}  lines {p.lines}  {p.solve_s:5.1f} s')
        plan = ranked[0][1]
    else:
        plan = solve(img, cands[a.setup], a.lines)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'plan.json'), 'w') as f:
        json.dump(plan.to_json(), f)
    from PIL import Image
    v = render(plan, eval_px=800)
    Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).save(os.path.join(a.out, 'preview.png'))
    ev = score(plan, img)
    print(f"{plan.setup.name}: {plan.lines} lines {[len(p) - 1 for p in plan.paths]}, "
          f"dL {ev['dL_rmse']:.2f}, MS-SSIM {ev['ms_ssim']:.3f}, {ev['thread_m']:.0f} m thread, "
          f"~{ev['build_h']:.1f} h; within 0.5 L* of that at {plan.lines_within(0.5)} lines")


if __name__ == '__main__':
    main()
