# solver-research

Research into how to solve string art: the solver mathematics, measured
against a faithful port of the app's current greedy solver on a shared test
set and a physical simulation of the finished piece.

This directory is self-contained (Python) and independent of the app; it can
be split into its own repository.

| File | What it is |
|---|---|
| `SUMMARY.md` | five-minute summary and recommendations |
| `REPORT.md` | full narrative report: results, image comparisons, dead ends, recommendations |
| `RESEARCH_LOG.md` | running log, including dead ends |
| `DECISIONS.md` | every judgement call, options and reasoning |
| `SOURCES.md` | test images and licences (none are committed) |
| `sart/` | the Python package (below) |
| `tools/` | JS cross-check of the baseline port |
| `experiments/` | one script per experiment; each writes into `results/` |
| `results/` | tables (CSV/JSON/Markdown) and comparison images |

### The package

The **recommended solver** (reviewed; depends only on the first five):

| module | role |
|---|---|
| `sart/geometry.py` | nail layout, the anti-aliased chord cache, physical coverage helpers |
| `sart/physics.py` | the physical piece: hi-res occlusion render, linear light, eye model, L* |
| `sart/metrics.py` | likeness (dL, MS-SSIM, ...) and cost metrics (lines, thread, build hours) |
| `sart/testset.py` | the shared test set (built or fetched at run time) |
| `sart/baseline.py` | bit-exact port of the app's worker (`js/stringart.worker.js`), multi-layer too |
| `sart/layers.py` | the multi-thread physical model and the fast ('model') joint greedy; physical evaluation of a result |
| `sart/occlusion.py` | the real piece, kept up to date chord by chord (opaque thread at <= 0.1 mm) |
| `sart/perceptual.py` | eye-blurred L* error of a working-grid image, its gradient and curvature |
| `sart/closedloop.py` | the 'eye' engine: joint greedy on the eye-blurred error of the real piece, real-piece stop |
| **`sart/solver.py`** | **the API: `Setup` -> `solve` -> `Plan`, `choose_setup`, `render`, `score`, `BUILDS`, CLI** |

`tests/` checks the engines' invariants (`python -m pytest tests/ -q`, ~10 s
after numba has compiled).

`js/eyeengine.mjs` is the eye engine in JavaScript, with no dependencies,
for Node or a browser Web Worker. Against the Python it gives identical
paths and scores on every check case. To check it:

    python tools/export_problem.py a && node js/check_eyeengine.mjs scratch/eyeengine/a --score

See `js/README.md`.

Research and exploration code (kept for reproducibility, not for reuse):
`sart/core.py` (single-thread model and search strategies),
`sart/relax.py` (continuous relaxation of the chord choice),
`sart/pathsearch.py` (path local search, a negative result),
`sart/bench.py` + `sart/methods.py` (benchmark runner),
`sart/suitability.py` (input-suitability study: edits, predictors),
`sart/geom_layouts.py` (nail-layout study).

## Setup

```
pip install -r requirements.txt
```

Python 3.11+ and Node 18+ (Node only for the baseline cross-check).
The first run compiles numba kernels (~30 s); later runs use the on-disk cache.
numba does not notice when an inlined helper in another module changes
(e.g. `geometry.edge_id`); after editing one, delete `sart/__pycache__`.
With several processes, set `NUMBA_NUM_THREADS=1` to avoid oversubscribing
the CPU.

## Using the solver

```
python -m sart.solver photo.jpg --out out/
```

builds the recommended piece: the `standard` build (360 nails jittered by
+-0.25 of the spacing, 0.30 mm thread, up to 3000 lines on a 600 mm
board), board and thread tones chosen for the image (`--setup auto`: the
presets ranked by the fast engine on a 120 px grid), solved by the `eye`
engine and cut where the simulated real piece looked best. It writes
`out/plan.json` (each thread's nail sequence, bottom thread first, the
solve order, every nail's angle for drilling, and the predicted likeness
at every checkpoint) and `out/preview.png` (the simulated piece as seen
at 2 m), and prints the likeness, thread length and build time.

- `--build` is `standard`, `quick` (0.45 mm thread, 2000 lines; shorter
  build, coarser up close) or `app` (the current app's 240 nails, 0.2 mm,
  4000 lines); `--lines`, `--nails`, `--diameter` (mm), `--thread` (mm) and
  `--jitter` override it.
- `--setup` is one of `auto`, `classic` (black on white), `two-tone`
  (black + white on a mid-grey board), `two-tone-wk`, `light-two-tone`,
  `white-two-tone`.
- `--engine model` is the fast greedy (~17 s instead of ~35 s for 3000 lines;
  about 0.8 dL worse in the standard build). `--no-stop` keeps the whole
  solve; `--distance` (mm) sets the viewing distance of the eye model.

```python
from sart import solver
img = solver.load_image('photo.jpg')                 # sRGB in [0, 1]
plan = solver.solve(img, solver.PRESETS['two-tone'], max_lines=4000)   # eye engine, real-piece stop
plan.paths                  # per thread (bottom first): nail sequence
plan.checkpoints            # (lines, perceived dL of the real piece) every 100 lines
plan.curve()                # predicted dL at every line count: the effort dial
plan.at(2500)               # the same piece stopped after 2500 lines (valid, buildable)
plan.lines_within(0.5)      # fewest lines within 0.5 L* of the full plan
solver.score(plan, img)     # physical likeness and costs (dL, MS-SSIM, thread m, hours)
solver.render(plan)         # simulated view, L*/100
ranked = solver.choose_setup(img)                    # board and threads for this image (fast engine)
fast = solver.solve(img, solver.PRESETS['two-tone'], engine='model', stop=False)   # the old greedy
```

Tones are linear reflectances (`solver.BLACK_THREAD` = 0.0056,
`WHITE_THREAD` = 0.80, `GREY_BOARD` = 0.20, ...); threads are listed bottom
(built first) to top. Each thread is one continuous path.

## Using the harness

```python
from sart import testset, physics, metrics, core

phys = physics.Physical()                    # 600 mm board, 0.2 mm thread, viewed at 2 m
target = testset.frame('cat', 250)           # sRGB grey, board-masked, 250 x 250
pb = core.Problem(target, nails=240, size=250, phys=phys)   # single thread, L* objective
path, st = core.greedy_path(pb, 4000)
m = metrics.evaluate(path, 240, phys, testset.frame('cat', phys.eval_px))
m['dL_rmse'], m['ms_ssim'], m['lines'], m['thread_m']
```

- **Headline metric `dL_rmse`** (lower is better): RMSE of perceived CIE L*
  (0-100) of the simulated piece vs the photo, both seen through the eye
  model at `phys.distance_mm`. Secondary: `ms_ssim` (higher is better).
  Chosen by checking metrics against the eye (`DECISIONS.md` D5).
- Always evaluate on the default `eval_px=1000` grid.
- Multi-thread results: `layers.evaluate` (also gives `dE_rmse` for colour).

## Reproduce

Every number in `REPORT.md` comes from one of these (run from this
directory; times on a shared 4-core machine):

```
python tools/check_baseline.py --variants              # port == JS worker: 55 runs identical (~5 min)
python experiments/e01_physics_validation.py           # overlap models vs occlusion render
python experiments/e02_metric_vs_eye.py                # metric-vs-eye grids
python -m sart.bench baseline baseline_a167 g_app_model g_phys_alpha g_len g_lin_target \
    g_lstar greedy_phys global_route global_ls_route --jobs 4   # Benchmark 1 (~20 min)
python experiments/e03_working_resolution.py           # working grid 120-700 px
python experiments/e05_tones_sweep.py --jobs 2         # board and thread tones (~60 min)
python experiments/e06_app_two_tone.py                 # the app's own two-tone mode (needs E05)
python experiments/e07_final.py --jobs 2               # final comparison, 11 + held-out (~30 min)
python experiments/e08_search_headroom.py              # search headroom: global, path search, relaxation (~40 min)
python experiments/e09_width_and_tones.py --jobs 2     # thread width x two-tone (~15 min)
python experiments/e10_recommended.py --jobs 2         # every recommendation together (~20 min)
python experiments/figures.py                          # report figures and E07 tables from saved results
python experiments/e11_objective_mismatch.py --jobs 2  # why the greedy runs past the best piece
python experiments/x_engine_check.py cat,horse,lincoln --jobs 2   # sart's eye engine == the bake-off's (~10 min)
python experiments/x_engine_knobs.py --jobs 2          # the eye engine's settings: speed, memory, likeness (~60 min)
python experiments/x_api_final.py --jobs 2             # the recommended piece through the public API (~10 min)
python experiments/x_order.py --jobs 2                 # forbid white thread on top? (~20 min)
python experiments/report_figures.py && python experiments/report_compose.py   # report pictures
```

The solver bake-off (families A-F, wave 2) is in `experiments/bakeoff/`;
each family's commands are in its `results/bakeoff/<family>/REPORT.md`.

The two subagent studies have their own commands:
`results/eA_physical_tradeoffs/REPORT.md` and
`results/eB_input_suitability/REPORT.md`.
