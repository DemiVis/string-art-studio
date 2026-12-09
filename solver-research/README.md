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
