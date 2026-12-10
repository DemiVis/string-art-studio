# Family A: halftoning-style perceptual search

*Study run by a subagent on the shared bake-off harness; saved here by the
main session, which rechecked the full-run table against
`rows_classic.json` and `../baselines.json`.*

## Question
Does optimising the eye-blurred lightness error, as in DBS halftoning, give
physically better pieces than the current greedy?

**Answer: barely.** A perceptual greedy (first-order gain from the exact
blurred-error gradient, refreshed every few chords, plus a curvature term)
beats `greedy_stop` by 0.06-0.10 dL (better on 9-11 of 11 images), is
20-50x slower, and has lower MS-SSIM. Not a substantive win.

## Variants (all in `experiments/bakeoff/A_perceptual/pgreedy.py`)

1. **Perceptual greedy** (`solve_pg`): from the current nail, the chord
   with the largest predicted drop in the eye-blurred error,
   -sum(g dR) + c1 sum(Lp^2 dR^2) (Gauss-Newton curvature; c1 = 0.384
   calibrated from exact blurred chord profiles; the second-order
   prediction matches the exact change to ~1 %).
2. **Ablations** (DEV, 2000 lines, physical dL at 2 m):

   | variant | astronaut | cat | horse | coins | mean |
   |---|---|---|---|---|---|
   | greedy | 21.30 | 25.62 | 20.44 | 32.56 | 24.98 |
   | greedy_stop | 21.30 | 25.62 | 19.83 | 32.56 | 24.83 |
   | no curvature, model state | 21.07 | 25.54 | 19.82 | 32.40 | 24.71 |
   | curvature, model state | 21.06 | 25.52 | 19.76 | 32.38 | 24.68 |
   | curvature, re-anchored to the real piece every 50 chords, real-piece stop | 21.07 | 25.52 | 19.68 | 32.37 | 24.66 |

   Curvature ~0.03 dL; real-piece re-anchoring ~0.02 dL for 2-3x the time.
3. **Finer working grid** (400 px with the blur): <= 0.07 dL; not worth it.
4. **DBS toggle/swap polish: not implemented** (judged unlikely to pay
   given earlier swap searches; an untested negative, not a measured one).

## Full run (11 images + held-out; `pgreedy_stop` = perceptual greedy, curvature, refresh every 3 chords, model state, then the shared `stop_paths`)

| method | budget | dL 2 m | dL 1 m | MS-SSIM | chords | solve s | better than greedy (dL) |
|---|---|---|---|---|---|---|---|
| app (held out: lincoln 40.01) | 1000 | 30.09 | 32.13 | 0.577 | 1000 | 0.7 | 1/11 |
| greedy (held out: lincoln 39.96) | 1000 | 29.90 | 31.93 | 0.599 | 1000 | 0.8 | 0/11 |
| greedy_stop (held out: lincoln 39.96) | 1000 | 29.90 | 31.93 | 0.599 | 1000 | 6.2 | 0/11 |
| A_pgreedy (held out: lincoln 39.90) | 1000 | 29.84 | 31.90 | 0.584 | 1000 | 28.6 | 11/11 |
| app (held out: lincoln 28.41) | 2000 | 21.62 | 23.66 | 0.623 | 1899 | 0.9 | 1/11 |
| greedy (held out: lincoln 28.27) | 2000 | 21.35 | 23.38 | 0.647 | 1951 | 1.5 | 0/11 |
| greedy_stop (held out: lincoln 28.27) | 2000 | 21.29 | 23.35 | 0.647 | 1918 | 21.3 | 2/11 |
| A_pgreedy (held out: lincoln 28.18) | 2000 | 21.19 | 23.32 | 0.631 | 1909 | 50.2 | 9/11 |
| app (held out: lincoln 13.60) | 4000 | 14.41 | 16.50 | 0.664 | 3064 | 1.6 | 3/11 |
| greedy (held out: lincoln 12.46) | 4000 | 13.93 | 15.93 | 0.681 | 3230 | 2.1 | 0/11 |
| greedy_stop (held out: lincoln 12.46) | 4000 | 13.63 | 15.79 | 0.677 | 3073 | 62.6 | 5/11 |
| A_pgreedy (held out: lincoln 12.21) | 4000 | 13.54 | 15.79 | 0.664 | 3045 | 86.8 | 9/11 |

Against `greedy_stop` (main session's recount): -0.06 / -0.10 / -0.09 dL
at 1000 / 2000 / 4000 lines, better on 11 / 9 / 9 of 11 images. MS-SSIM
lower at every budget. Solve times under heavy machine load.

## What the eye sees (`contact_2000.jpg`: target, greedy_stop, A at 1 m)
Visually almost identical: the same thread bundles in the same places;
perhaps slightly smoother cat cheeks with A. The lower MS-SSIM fits the
blurred objective trading local structure for smoother tone (untested).

## Conclusion
The eye-blurred objective changes which chords are picked very little:
the perceptual and plain greedy land within ~1 % of each other. The
late-solve loss is the stopping point, which the shared stop fixes.

## Rerun (from `experiments/bakeoff/`, `NUMBA_NUM_THREADS=1`)
```
python A_perceptual/run_final.py                          # full run
python A_perceptual/dev2.py p1_curv_model,p2_curv_real    # DEV ablation
python A_perceptual/dev3.py 400 3                         # finer grid
```
Best solver: `A_perceptual/pgreedy.py:pgreedy_stop` (single thread only).
