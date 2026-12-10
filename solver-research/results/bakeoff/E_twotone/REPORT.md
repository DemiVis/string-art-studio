# Family E: search on the two-tone problem

*Study run by a subagent on the shared bake-off harness; saved here by the
main session, which rechecked the full run against `rows_two-tone.json`
and `../baselines.json`.*

## Question
Does the joint greedy's myopia cost physical quality on two-tone (black
and white thread on a mid-grey board), and can search or a better
objective fix it?

## Answer
The myopia is small: re-solving and reassigning gave nothing, and the
joint greedy's own black/white split is close to the best. **What helped
is the objective**: choosing each chord by its effect on the eye-blurred
error, with the real rendered piece as the state. Gains: -0.19 / -0.37 /
-0.56 dL at 1000 / 2000 / 4000 lines (-1.0 / -2.5 / -4.8 %), better on
11 of 11 images at every budget. The white streaks are not fixed.

## Best solver: `E_twotone/final.py:percloop` (= `clg.py:make_fn(mode='perc', g_every=4, stop=True)`)
- Joint greedy over the threads, with `RealPiece` (opaque thread at 0.1 mm)
  as its state: after each chord, per-thread transmission and composite
  reflectance are read back on the touched pixels; a full resync every 100
  chords.
- Gain of a candidate: -sum(g dR) - h sum(s dR^2), g = `Perceptual.grad`,
  s = L*'(blurred R)^2, refreshed every 4 chords; dR from the model's
  chord coverage and the layered slope on the real transmissions (h = 0
  gives the same).
- Stop: the prefix with the lowest real-piece eye-blurred error, in solve
  order every 100 chords (as `greedy_stop`).

## Full run (two-tone, 11 images; held-out portrait in brackets)

| method | budget | dL 2 m | dL 1 m | MS-SSIM | chords | solve s |
|---|---|---|---|---|---|---|
| greedy (16.99) | 1000 | 19.14 | 20.59 | 0.583 | 1000 | 7.5 |
| greedy_stop (16.99) | 1000 | 19.14 | 20.59 | 0.583 | 1000 | 31.2 |
| **E percloop** (16.93) | 1000 | **18.95** | 20.51 | 0.580 | 1000 | 60.4 |
| greedy (13.80) | 2000 | 14.97 | 16.43 | 0.654 | 2000 | 12.3 |
| greedy_stop (13.80) | 2000 | 14.97 | 16.43 | 0.654 | 2000 | 54.2 |
| **E percloop** (13.67) | 2000 | **14.60** | 16.27 | 0.653 | 2000 | 74.1 |
| greedy (11.79) | 4000 | 11.74 | 13.20 | 0.713 | 3800 | 17.7 |
| greedy_stop (11.79) | 4000 | 11.73 | 13.19 | 0.713 | 3754 | 107.2 |
| **E percloop** (11.44) | 4000 | **11.18** | 13.00 | 0.709 | 3945 | 96.3 |

- For two-tone the stopping rule hardly matters (the real piece is still
  improving at these budgets); the gain is the objective.
- MS-SSIM flat (-0.001 to -0.004). Solve times under load average ~16 on
  4 cores (about 3-4x inflated).

## Variants (DEV: astronaut, cat, horse, coins; 2000 lines; greedy mean 14.81)

| idea | result |
|---|---|
| real-piece state, per-pixel L* gain | astronaut 13.20 -> 13.13: real state alone ~0.07 |
| **eye-blurred gain on the real state** | 4-image mean 14.53; astronaut 12.85 (MS-SSIM 0.583 -> 0.593). Winner |
| fixed black/white splits (700-1500 black) | 13.17-14.86 vs 12.86 at the greedy's own split: sharp optimum, the greedy finds it |
| black fully first, then white | 13.45: worse |
| streak penalty (chord pixels moving away from the target cost lam x) | lam 2: worse on dL and MS-SSIM; lam 4: much worse |
| objective at 1 m or 3 m instead of 2 m | insensitive |
| path-preserving node replacement | ~0.07; does not stack with the perceptual greedy |
| alternating re-solve of one thread against the other | no gain |

## What the eye sees (`contact_2000.jpg`: bust, cameraman, astronaut)
Streaks not fixed (same white bundles across the bust's face, the
cameraman's coat, the astronaut's collar): the first-order perceptual gain
accepts them because they help at both ends. E is slightly cleaner and
more even in dark body regions; nothing a viewer would notice without the
numbers. At 2000 lines dark areas read mid-grey in both: a line-budget
limit, not a solver issue.

## Not done
`two-tone-wk` not run; perceptual gain on the *model* state (rather than
the real state) not isolated.

## Rerun (from `experiments/bakeoff/`, `NUMBA_NUM_THREADS=1`)
```
python E_twotone/final.py two-tone 2        # full run
python E_twotone/sheet.py ../../results/bakeoff/E_twotone/contact_2000.jpg bust,cameraman,astronaut greedy_stop E_twotone
python E_twotone/devrun.py '{"mode":"perc","g_every":4}' two-tone astronaut   # one DEV image
```
