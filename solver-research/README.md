# solver-research

Research into how to solve string art: the solver mathematics, measured
against a faithful port of the app's current greedy solver on a shared test
set and a physical simulation of the finished piece.

This directory is self-contained (Python) and independent of the app; it can
be split into its own repository.

| File | What it is |
|---|---|
| `SUMMARY.md` | five-minute summary and recommendations (written at the end) |
| `REPORT.md` | full narrative report (written at the end) |
| `RESEARCH_LOG.md` | running log, including dead ends |
| `DECISIONS.md` | every judgement call, options and reasoning |
| `SOURCES.md` | test images and licences |
| `sart/` | the Python package: test set, geometry, baseline, physics, metrics, solvers |
| `tools/` | JS cross-check of the baseline |
| `experiments/` | one script per experiment; each writes into `results/` |
| `results/` | tables (CSV/JSON/Markdown) and comparison images |

## Setup

```
pip install -r requirements.txt
```

Python 3.11+ and Node 18+ (Node only for the baseline cross-check).
The first run compiles numba kernels (~30 s); later runs use the on-disk cache.
numba does not notice when an inlined helper in another module changes
(e.g. `geometry.edge_id`); after editing one, delete `sart/__pycache__`.

## Reproduce

```
python tools/check_baseline.py --variants    # port == JS worker, 44 runs
```

Experiment commands are listed in `REPORT.md` next to the numbers they
produce.

## Using the harness (API in brief)

```python
from sart import testset, physics, metrics, core, bench

phys = physics.Physical()                    # 600 mm board, 0.2 mm thread, viewed at 2 m
target = testset.frame('cat', 250)           # sRGB grey, board-masked, 250 x 250

pb = core.Problem(target, nails=240, size=250, phys=phys)   # physical model, L* objective
path, st = core.greedy_path(pb, 4000)        # the app's search, physical model
x, st, order, _ = core.lazy_greedy(pb, 3940) # best chord anywhere, then...
path, x, st, n = core.route(pb, x, st)       # ...one continuous thread (Eulerian trail)

m = metrics.evaluate(path, 240, phys, testset.frame('cat', phys.eval_px))
m['dL_rmse'], m['ms_ssim'], m['lines'], m['thread_m']
```

- **Headline metric `dL_rmse`** (lower is better): RMSE of perceived CIE L*
  (0-100) of the simulated piece vs the photo, both seen through the eye
  model at `phys.distance_mm`. Secondary: `ms_ssim` (higher is better).
  Chosen by checking metrics against the eye (`DECISIONS.md` D5).
- Always evaluate on the default `eval_px=1000` grid.
- `python -m sart.bench <method>... --jobs 4` runs registered methods
  (`sart/methods.py`) on all 11 images and writes `results/bench/<method>/`;
  `bench.table([...], ref='baseline')` and `bench.sheet([...], png)` build
  comparison tables and contact sheets from those files.
- With several processes, set `NUMBA_NUM_THREADS=1` to avoid oversubscribing
  the CPU.
