# Family C: beam search and lookahead

*Study run by a subagent on the shared bake-off harness; saved here by the
main session, which rechecked the full run against `rows_classic.json` and
`../baselines.json` (largest per-image difference from `greedy_stop`:
0.019 dL).*

## Question
Is the greedy's one-step myopia costly? Does k-step lookahead or beam
search give physically better pieces, especially at small budgets?

## Answer
**No.** Lookahead and beam search change the model error by at most ~0.03 %
and the physical dL by at most 0.01-0.02. The greedy sits on a plateau in
sequence space: many chords are within a hair of the best at every step,
and search only reshuffles near-equivalent options.

## Variants (`experiments/bakeoff/C_beam/beam.py`; single thread, same model as `layers._gain_grey`)

1. **k-step lookahead** (`lookahead_path`): numba recursion with
   apply/undo on touched pixels; top-`width` chords per level. Astronaut,
   1000 lines, model error: greedy 6914.5; depth 2 / width 8: 6914.6;
   depth 2 / width 30: 6915.1; depth 3 / width 4: 6914.1 (all +-0.01 %).
2. **Beam search ranked by model error** (`beam_path(B, m)`): per-beam
   state, top-m children, duplicates removed by a hash of the chord set
   and current nail. Astronaut 1000: B4/m3 6913.5, B16/m4 6913.2 (~0.02 %
   better than greedy).
3. **Beam with perceptual re-ranking** every R steps (2B children pruned to
   B by the eye-blurred error): 93-433 s per solve; physical dL moved by
   <= 0.02.

Physical dL at 2 m (`C_beam/t3.py`, `t5.py`):

| image, lines | greedy | lookahead 2 / 8 | beam 4 / 3 | beam 16 / 4 | beam 8 / 8, re-rank 20 |
|---|---|---|---|---|---|
| astronaut 1000 | 32.28 | 32.28 | 32.28 | 32.27 | 32.27 |
| cat 1000 | 37.69 | 37.69 | 37.69 | 37.68 | 37.68 |
| astronaut 2000 | 21.30 | 21.30 | 21.30 | 21.29 | - |
| cat 2000 | 25.62 | 25.62 | 25.62 | 25.61 | - |

Cost grows with B x m or width^(depth-1); the benefit does not.

## Full run (`C_beam4`: beam 4 / 3 ranked by model gain, then the shared `stop_paths`)

| method | budget | dL 2 m | dL 1 m | MS-SSIM | chords | solve s |
|---|---|---|---|---|---|---|
| greedy_stop | 1000 | 29.90 | 31.93 | 0.599 | 1000 | 6.2 |
| C_beam4 | 1000 | 29.90 | 31.92 | 0.600 | 1000 | 24.5 |
| greedy_stop | 2000 | 21.29 | 23.35 | 0.647 | 1918 | 21.3 |
| C_beam4 | 2000 | 21.29 | 23.35 | 0.648 | 1924 | 37.5 |
| greedy_stop | 4000 | 13.63 | 15.79 | 0.677 | 3073 | 62.6 |
| C_beam4 | 4000 | 13.63 | 15.78 | 0.678 | 3078 | 50.6 |

Held-out portrait at 4000 lines: 12.44 vs 12.46. Everything C gains over
plain greedy (13.93 -> 13.63 at 4000) is the shared stopping rule.

## What the eye sees (`../C_beam/contact.jpg`: greedy_stop, beam, difference x5)
Indistinguishable. The difference is scattered one-chord speckle, mostly
chords swapped for near-parallel neighbours (most on the horse's radial
fans); no region rendered better.

## Dead ends
Lookahead depth 2-3 at any width; beam width 4-16; perceptual re-ranking
every 5 or 20 steps. Not tried: ranking beams by the real piece (the
differences between candidate sequences are ~0.01 dL, nothing to rank on).

## Rerun (from `experiments/bakeoff/`, `NUMBA_NUM_THREADS=1`)
```
python C_beam/t5.py 1000 astronaut cat     # model + physical sweep at 1000 lines
python C_beam/t3.py astronaut 2000         # model, perceptual, physical at 2000
python C_beam/final.py                     # full run
python C_beam/sheet.py                     # contact sheet
```
Best solver: `C_beam/final.py:beam4_stop` (a tie with greedy + `stop_paths`;
recommendation: keep the greedy).
