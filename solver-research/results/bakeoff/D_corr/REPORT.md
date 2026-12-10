# Family D: global formulations (relaxation and rounding, tomography, matching pursuit, integer programming)

*Study run by a subagent on the shared bake-off harness; saved here by the
main session, which rechecked the full runs against `rows_classic.json`,
`../D_fix/rows_classic.json` and `../baselines.json`.*

## Question
Do methods that solve for all chords at once find physically better pieces
than building the thread one chord at a time?

## Answer
**No, not enough to matter.** The best global method (`D_corr`) ties the
greedy with the real-piece stop: +0.04 / -0.02 / -0.06 dL at 1000 / 2000 /
4000 lines, better on 4 / 6 / 6 of 11 images, at 50-100 s per solve and
with lower MS-SSIM. Pure relax-and-round, tomographic least squares and a
linearised integer program are all worse than the greedy.

## Code (`experiments/bakeoff/D_global/`)
`gl.py` (the chord-weight problem: relaxation, rounding, relax-and-fix,
OMP, defect correction), `solvers.py` (entry points), `milp.py` (HiGHS),
runners and contact sheet. Common method: density D = sum x beta,
T = exp(-D), R = board T + thread (1 - T); the eye-blurred error's gradient
(`Perceptual.value_and_grad`) back-propagated through dR/dD; accelerated
projected gradient with a budget by Lagrange bisection.

## Variants (DEV: astronaut, cat, horse, coins at 2000 lines; greedy 24.95, greedy_stop 24.81)

| variant | idea | DEV mean | verdict |
|---|---|---|---|
| `d_topk` | eye-blurred relaxation at the budget, keep the top-k chords, route into one thread | 25.07 | worse than greedy |
| `d_warm` | the same, started from the greedy solution | astronaut 21.09, horse 20.11 | marginal |
| binarisation penalty | push x to {0, 1} during the relaxation | worse | dropped |
| `d_fix` | relax, freeze x >= 0.85 to 1 and x <= 0.03 to 0, re-relax, repeat | 24.76 | ~ greedy_stop on DEV; worse on the full set |
| **`d_corr`** | defect correction: route, render the real piece, relax again with R + (real - model), keep the best of 3 rounds by the real piece | **24.75** | best; the correction matters on the horse (20.11 -> 19.7) |
| `d_omp` | box-constrained OMP (add 100 chords by gradient, refit) | ~ `d_fix` | 3-5x slower |
| `d_tomo` | least squares in optical density, top-k | 25.55 | 2.4 % worse than greedy (as Birsak et al. found) |
| MILP | L1 in optical density on a 40x40 grid, 3500 candidate chords, HiGHS | astronaut 21.95 vs greedy 21.30 | tractable (gap 0.05 % in 120 s) but the linearised low-resolution model is physically poor |

## Full runs (11 images; held-out portrait separately)

| method | budget | dL 2 m | dL 1 m | MS-SSIM | chords | solve s |
|---|---|---|---|---|---|---|
| greedy_stop | 1000 | 29.90 | 31.93 | 0.599 | 1000 | 6.2 |
| D_corr | 1000 | 29.94 | 31.97 | 0.585 | 996 | 93.6 |
| D_fix | 1000 | 30.08 | 32.12 | 0.569 | 1000 | 55.3 |
| greedy_stop | 2000 | 21.29 | 23.35 | 0.647 | 1918 | 21.3 |
| D_corr | 2000 | 21.28 | 23.37 | 0.632 | 1974 | 71.1 |
| D_fix | 2000 | 21.85 | 23.88 | 0.608 | 2000 | 109.7 |
| greedy_stop | 4000 | 13.63 | 15.79 | 0.677 | 3073 | 62.6 |
| D_corr | 4000 | 13.57 | 15.77 | 0.664 | 3651 | 51.4 |
| D_fix | 4000 | 14.13 | 16.24 | 0.658 | 3992 | 111.6 |

Held-out portrait (greedy_stop / D_corr / D_fix): 39.96 / 39.92 / 39.92 at
1000; 28.27 / 28.38 / 28.20 at 2000; 12.46 / 12.47 / 12.41 at 4000.
Solve times under load average 14-17 on 4 cores.

## What the eye sees (`contact_2000.jpg`: astronaut, horse, cat)
Indistinguishable from greedy_stop except the horse, where `D_corr` draws a
dark ring of short rim chords the target does not have (dL tolerates it).
Global pieces are smoother and less crisp (lower MS-SSIM).

## Dead ends
Rounding as such (the optimum carries ~4000 fractional chords whose mass is
lost); the binarisation penalty; the linearised MILP; OMP (no better, much
slower); tomographic least squares.

## Rerun (from `experiments/bakeoff/`, `NUMBA_NUM_THREADS=1`)
```
python D_global/run_final.py d_corr D_corr
python D_global/run_final.py d_fix D_fix
python D_global/run_dev.py d_corr 2000
python D_global/sheet.py D_corr astronaut,horse,cat
```
Best solver: `D_global/solvers.py:d_corr` (not recommended over the greedy
with the stop: ~0.05 dL for 10x the time).
