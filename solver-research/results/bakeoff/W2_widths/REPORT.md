# W2: mixed thread widths (second wave)

*Study run by a subagent; saved here by the main session, which recomputed
the 11-image means from the per-image JSON files (all match) and looked at
`sheet_4000_1m.jpg`.*

## Answer

**Black on white: no.** A thick and a thin thread of the same tone, solved
jointly, never beat the better single width at the same budget:

| budget | single | pair | single dL | pair dL |
|---|---|---|---|---|
| 4000 | 0.3 mm | 0.3 + 0.15 | 12.42 | 12.43 |
| 2000 | 0.6 mm | 0.6 + 0.2 | 12.99 | 12.98 |

The joint greedy lays the thick chords first and uses the thin thread only
for a tail of 90-350 chords. Forcing a split (half thick, half thin, in
either order) is much worse: 17.7-23 against 12.2 on the 4 dev images at
2000.

**Two-tone: a small gain from different widths, most of it from overall
thickness.** Black and white thread on mid grey, at 4000 lines:

| black / white | dL |
|---|---|
| 0.2 / 0.2 | 11.18 |
| 0.3 / 0.3 | 10.41 |
| **0.45 / 0.3** | **10.23** |

At 2000 lines equal thick widths win: 0.45 / 0.45 gives 11.12. On the
held-out portrait, 0.45 / 0.3 beats 0.45 / 0.45 at 2000, so the
differences between thick pairs are within noise.

## Method (`experiments/bakeoff/W2_widths/`)

The solver is the best one from the bake-off: `E_twotone/clg.py`'s eye
engine with the real-piece stop. `wclg.py` extends it with:
- one coverage row per thread (width / pitch);
- a real piece with one width per thread.

`wscore.py` is the physical scorer with a width per thread. It renders at
0.1 mm, or at half the thinnest width if that is finer.

Set-ups:
- `classic`: one black thread;
- `bb`: two black threads of different widths;
- `two-tone`: black and white on mid grey.

With the 0.2 / 0.2 two-tone set-up it reproduces the bake-off's 11.18.

## Results (mean over the 11 test images; lincoln held out)

The budget is a maximum; the stop decides how many lines are used.

### Black on white

| budget | widths mm | dL 2 m | dL 1 m | MS-SSIM | lines | thread m | lincoln |
|---|---|---|---|---|---|---|---|
| 4000 | 0.2 | 13.47 | 15.72 | 0.670 | 3072 | 1619 | 12.14 |
| 4000 | **0.3** | **12.42** | 15.05 | 0.631 | 2359 | 1207 | 8.29 |
| 4000 | 0.3 + 0.15 | 12.43 | 15.07 | 0.632 | 2293 + 349 | 1354 | 8.33 |
| 2000 | 0.45 | 13.02 | 16.10 | 0.567 | 1457 | 760 | 9.72 |
| 2000 | **0.6** | 12.99 | 16.55 | 0.522 | 1173 | 602 | 8.70 |
| 2000 | 0.6 + 0.2 | 12.98 | 16.52 | 0.526 | 1150 + 122 | 654 | 8.68 |

At 2000 lines, thick thread (0.45-0.6 mm) stops at 1200-1500 lines; the
budget does not bind it.

### Two-tone (black + white on mid grey)

| budget | black / white mm | dL 2 m | dL 1 m | MS-SSIM | thread m | lincoln |
|---|---|---|---|---|---|---|
| 4000 | 0.2 / 0.2 | 11.18 | 13.00 | 0.709 | 1895 | 11.44 |
| 4000 | 0.3 / 0.3 | 10.41 | 12.44 | 0.704 | 1707 | 11.14 |
| 4000 | **0.45 / 0.3** | **10.23** | 12.33 | 0.703 | 1490 | 11.06 |
| 2000 | 0.2 / 0.2 | 14.60 | 16.27 | 0.653 | 981 | 13.67 |
| 2000 | 0.45 / 0.3 | 11.58 | 13.58 | 0.672 | 944 | 11.41 |
| 2000 | **0.45 / 0.45** | **11.12** | 13.33 | 0.659 | 913 | 11.78 |

On the 4 dev images at 4000, thick black with thin white (0.45 / 0.2,
11.28) beats thin black with thick white (0.2 / 0.45, 11.68).

## What the eye sees (`sheet_4000_1m.jpg`: astronaut and cat, centre at 1 m)

- **0.2 mm:** the smoothest, with fine hatching, but flatter and greyer in
  the shadows.
- **0.3 mm:** crisper; it keeps the cat's dark fold.
- **0.45 mm:** single strokes show and light areas look scratchy, but it
  has the most contrast.
- **0.3 + 0.15:** indistinguishable from 0.3 alone.
- **Two-tone:** long white chords streak across grey areas, more visible
  than any black-thread texture.

Thin thread's close-up advantage shows only in MS-SSIM: at 1 m, dL still
prefers 0.3 mm.

## Cost

- **A width pair on black on white:** a second spool and about 10 % more
  thread, for nothing.
- **0.45 / 0.3 two-tone:** two different spools. It gains 0.18 dL over
  0.3 / 0.3 on the mean, and only 0.08 on lincoln.

## Dead ends and gaps

Dead ends:
- the joint greedy given a thin thread: it is barely used;
- forced thick/thin splits: much worse.

Not done:
- a per-chord choice of width;
- 0.45 and 0.6 mm on all 11 images at both budgets;
- three-thread two-tone (the set-ups exist but were not run).

A bug was found and fixed: pair runs under the single-thread `classic`
set-up had silently used one width. They were discarded and rerun under
`bb`.

## Rerun (from `experiments/bakeoff/`, `NUMBA_NUM_THREADS=1`)

```
python W2_widths/run.py 0.3_0.15 bb 4000 astronaut,cat      # widths, set-up, budget, images
python W2_widths/summ.py classic|bb|two-tone [images]        # tables (images common to all configs)
python W2_widths/sheet.py out.jpg 4000 astronaut,cat 0.3@classic 0.3_0.15@bb 0.45_0.3@two-tone
```

`final_a.sh` and `final_b.sh` are the exact queues that were run.

## Verdict

One width per thread, chosen for the budget (subagent A's rule), is
enough. A thick/thin pair of the same tone gives nothing. In two-tone,
slightly thicker black than white is worth about 0.2 dL. That is a small
extra in the "more effort" direction, not a default.
