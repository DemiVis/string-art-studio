# Family B: stochastic search (simulated annealing; ruin-and-recreate not built)

*Study run by a subagent on the shared bake-off harness; saved here by the
main session, which rechecked the full run against `rows_classic.json` and
`../baselines.json`.*

## Question
Can stochastic search that escapes local optima find physically better
pieces than the greedy, and what is its quality-vs-time curve?

## Answer
**No, and harder search made it worse.** Annealing optimises the solver's
model; the physical piece drifts away from what is optimised (a winner's
curse on model errors), most on silhouettes and dense images.
**Ruin-and-recreate and annealing on the chord set were not implemented**,
so that half of the family is untested.

## What was built (`experiments/bakeoff/B_stochastic/`)
- `sa.py`: numba annealer on the single continuous thread. Moves: relocate,
  delete or insert a nail, 2-opt segment reversal, extend/trim ends; one
  thread, min-gap and budget always kept. Objective: eye-blurred L* error
  (exact 3x3 core of the 2 m kernel per move, long tail refreshed by FFT);
  options: correction by the real render (delta = R_real - R_model,
  resynced), per-pixel objective. ~8k proposals/s on the loaded machine.
- `calib.py`: every chord rendered alone with the real opaque-strip
  formula, a drop-in replacement for the model's per-chord coverage
  (differs from it by sd 0.016, mean 0).

## Variants (DEV, 2000 lines, started from the greedy_stop prefix, stopped again with `stop_paths`)

| variant | result vs greedy_stop (astronaut 21.30, cat 25.62, horse 19.83, coins 32.56) |
|---|---|
| hot annealing (T 3 -> 0.1) with real-render correction | far worse (astronaut 23.6) |
| cool annealing (T 0.01 -> 0.001) with correction | worse (21.48) |
| descent (T = 0), blurred objective, real per-chord coverage | +-0.03 on astronaut and cat (noise); horse 21.16 / 21.69 / 22.53 at 10 / 30 / 120 s: worse with more time; coins 33.34 |
| low-temperature annealing | never better than descent |
| greedy with real per-chord coverage | no gain (astronaut 21.32, cat 25.64, coins 32.60, horse 19.87) |

Diagnosis (`dbg.py`, horse): after 753 accepted moves the model predicted
dL 19.87 -> 19.36; the real render gave 20.60. Repeating, the prediction
stayed >= 0.2 below reality each round; after six rounds the real dL was
21.89. Calibrated single-chord coverage did not help, so the remaining
error is how chords interact (the hypothesis: overlapping chords darken in
the model's product form but add little in the real union), not one
chord's coverage.

## Full run (`B_sa_desc`: greedy, `stop_paths`, 30 s descent, `stop_paths`)

| method | budget | dL 2 m | dL 1 m | MS-SSIM | chords | solve s |
|---|---|---|---|---|---|---|
| greedy_stop | 1000 | 29.90 | 31.93 | 0.599 | 1000 | 6.2 |
| B_sa_desc | 1000 | 30.06 | 32.11 | 0.588 | 1000 | 66.5 |
| greedy_stop | 2000 | 21.29 | 23.35 | 0.647 | 1918 | 21.3 |
| B_sa_desc | 2000 | 21.68 | 23.89 | 0.630 | 1934 | 73.6 |
| greedy_stop | 4000 | 13.63 | 15.79 | 0.677 | 3073 | 62.6 |
| B_sa_desc | 4000 | 14.66 | 17.01 | 0.660 | 3143 | 78.5 |

Against greedy_stop (main session's recount): +0.15 / +0.39 / +1.03 dL;
better on 7 / 5 / 1 of 11 images; worst +0.93 (horse, 1000), +1.86
(horse, 2000), +3.08 (coins, 4000). Held-out portrait at 4000: 13.61 vs
12.46. At 4000 lines it is no better than the app.

## What the eye sees (`contact_2000.jpg`)
Astronaut, cat and coins indistinguishable; the horse visibly worse: a
lighter, ghostly body with holes and thinner legs, more stray fan lines.

## Untested follow-ups
Ruin-and-recreate with union-aware scoring; annealing on the chord set +
routing; accepting moves in batches only when the *real* render improves
(sidesteps the winner's curse, ~0.3 s per check).

## Rerun (from `experiments/bakeoff/`, `NUMBA_NUM_THREADS=1`)
```
python B_stochastic/final.py                                     # full run
python B_stochastic/sweep.py 0 0 10,30,120 astronaut,cat,horse,coins stop 0 0   # DEV sweep
python B_stochastic/dbg.py                                       # drift diagnostic
python B_stochastic/sheet.py                                     # contact sheet
```
Best solver: `B_stochastic/methods.py:sa_desc_30` (worse than greedy_stop;
not recommended).
