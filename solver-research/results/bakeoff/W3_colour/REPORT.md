# Colour thread (second wave)

*Study run by a subagent; saved here by the main session, which recomputed
the means from `rows.jsonl` and looked at the contact sheets.*

## Answer
With the physical model and a joint solve, coloured thread reproduces
colour photos far better than the app's colour mode at the same line
count. Best at 4000 lines (mean of 4 images): a **mid-grey board with
white, black and 3-4 hue threads**, colour error **dE 20.6-21.2 against
32.3-34.3 for the app** (best app variant 32.3, so -36 %). Most of the
gain is the toned board plus the joint physical solve; CMY + black on
white is clearly worse (27.4). A per-image palette (k-means in Lab,
snapped to a thread catalogue) is best on dE but only by ~0.6 over a fixed
R, G, B + black + white palette.

**The cost of colour is lightness.** Lines spent on hue are not spent on
contrast: lightness error dL is 13-15 with colour palettes against 8.3 for
grey two-tone at 4000 lines, and the grey pieces look sharper. For a
lightness likeness grey two-tone stays better; for colour fidelity, colour
wins by a wide margin (dE 35.1 grey vs 20.6).

## Test images (built at run time; `SOURCES.md`)
astronaut (colour, public domain), cat (`chelsea`, CC0), coffee (CC0), and
a procedural hue chart.

## App colour baseline, verified
A 3-channel copy of the app port (`baseline3.py`, mirroring the worker's
3-channel branch: sRGB alpha blend per channel, float32 state, sequential
layers, early stop) gives **identical thread sequences to the real worker**
under Node (`check3.py`): astronaut and coffee at 2000 lines, cat and the
chart at 4000 (including an early stop). Variants: CMYK on white at alpha
0.10, the same with 2.5x black, alpha 0.25, and W/R/G/B/K on grey.

## Results (mean of 4 images, physical score at 2 m; dC = chroma part of dE)

| method | 2000: dE / dL | 4000: dE / dL | thread m | solve s |
|---|---|---|---|---|
| app CMYK on white | 41.8 / 28.3 | 34.3 / 18.7 | 2098 | 6 |
| app CMYK, black x2.5 | 41.0 / 26.4 | 33.4 / 16.1 | 2015 | 6 |
| app CMYK, alpha 0.25 | 42.2 / 29.4 | 35.2 / 21.6 | 1740 | 6 |
| app W, R, G, B, K on grey | 35.7 / 18.5 | 32.3 / 15.8 | 1044 | 3 |
| ours Y, C, M, K on white | 37.2 / 26.4 | 27.4 / 17.6 | 2084 | 131 |
| ours W, Y, C, M, K on grey | 26.0 / 16.2 | 22.2 / 12.9 | 1936 | 149 |
| ours W, R, G, B, K on grey | 25.9 / 17.9 | 21.2 / 15.0 | 1937 | 168 |
| **ours per-image palette (W + 3-4 hues + K) on grey** | **25.3 / 17.1** | **20.6 / 14.0** | 1952 | 158 |
| ours W, K on grey (grey two-tone, reference) | 35.9 / 11.1 | 35.1 / 8.3 | 1870 | 53 |

Per image at 4000 lines (astronaut / cat / coffee / chart): best app 22.0 /
20.7 / 42.5 / 36.3; ours per-image palette 16.5 / 10.9 / 24.7 / 30.3.
Our solver beats the best app variant on every image at both budgets.
Fixed palettes leave some threads nearly unused (blue <= 21 lines on 3 of
4 images): 3-4 spools do the work.

## What the eye sees (`contact_4000.jpg`, `contact_2000.jpg`)
- App CMYK on white: muddy grey-violet; hue mostly lost. App on grey:
  individual red and green strands across the grey, not recognisable.
- Ours CMYK on white: right hues (crema, pink nose, the wheel) but washed
  out: a white board and thin thread cannot go dark and saturated.
- Ours on grey: saturated reds (suit, saucer) and brown fur read well; the
  per-image palette is cleaner on skin and fur; fine detail softer than the
  grey two-tone piece. The hue chart is hardest (orange and red weak).
- At 2 m some single coloured chords show where a thread has few lines.

## Trade-offs
Spools: 4-5 (grey two-tone: 2). Each thread is its own continuous wrap
(the app's per-thread structure already handles this); total thread length
as grey (~1.9 km at 4000 lines). The colour solver is ~3x slower than grey
(130-170 s at 150 px under load; an incremental rewrite, `fastjoint.py`,
is ~2x faster than `layers.joint_greedy` with identical results).

## Not done / caveats
Layer order not varied (light to dark, black on top); white board with
white thread not tried; 150 px working grid only; **the eye-blurred
real-state gain that won in grey was not ported to colour** (the obvious
next step, likely to reduce dL); one k-means seed.

## Rerun (from `experiments/bakeoff/W3_colour/`, `NUMBA_NUM_THREADS=1`)
```
python check3.py 4000 cat,chart       # port == worker in colour (needs node)
python run.py                         # full run (~1.5 h loaded), rows.jsonl + paths
python sheet.py out.jpg 4000 app:cmyk-white-k40,app:rgbkw-grey,ours:cmyk-white,ours:rgbkw-grey,ours:adaptive,ours:grey2
```
Best method: `fastjoint.joint_greedy` on a mid-grey board with
`palettes.adaptive` (or fixed R, G, B + K + W).
