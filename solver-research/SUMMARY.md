# Summary: a better string-art solver (five-minute read)

**Bottom line.** Two things make the finished piece look much more like
the photo.

1. **A solver that scores what the eye sees on the real piece.** It is
   the "eye engine": the same greedy search, but each chord is judged by
   how much it lowers the eye-blurred error of the simulated real piece,
   and the solve stops where that piece looked best.
2. **Better materials for the same stringing time:**
   - black and white thread on a toned board, chosen per image;
   - thread width matched to the line budget;
   - 360 jittered nails.

Together they cut the perceived error by **38 % against the app**
(dL 14.41 → 8.92), better on **11 of 11** test images, and by **48 %**
on a held-out portrait (13.60 → 7.12). The
stringing time is the app's own; drilling takes about 0.7 h more.

Every search run on the solver's own model tied the plain greedy or made
the physical piece worse: beam search, lookahead, annealing, global
relaxations, integer programming, segment ruin-and-recreate, and swap and
path search. Only a local search that checks each move on the real piece
helped, by 0.05-0.07 dL for 100 s more. The limit is what the solver
scores, not how hard it searches. The eye engine is now the default
solver in `sart/`.

Full story, one approach at a time, with pictures: `APPROACHES.md`, also
published as a page.

## How it was measured

- **The physical piece, simulated:**
  - opaque thread of the real width, drawn at 0.1 mm;
  - light mixed in linear light;
  - the piece seen through a standard eye model at 2 m (also 1 m and
    4 m), compared in CIE L*.
- **Metric:** dL, the RMSE of perceived L*; lower is better. It was
  checked against the eye. MS-SSIM is secondary.
- **Baseline = the app, exactly:** a port of `js/stringart.worker.js`
  that matches the real worker nail for nail on 55 of 55 runs.
- **Test set:** 11 images plus one held-out portrait. They are public
  domain, CC0 or procedural.
- **The bake-off:** every solver family ran on one shared harness, with
  the same images, budgets of 1000, 2000 and 4000 lines, and the same
  scorer.

## Results (mean dL at 2 m over 11 images)

| | dL | vs app |
|---|---|---|
| the app today (240 nails, 0.2 mm, up to 4000 lines) | 14.41 | |
| physical model, black on white | 13.93 | -3 % |
| + stop where the real piece is best | 13.63 | -5 % |
| + eye engine | 13.47 | -7 % |
| black + white thread on mid grey | 11.74 | -19 % |
| + eye engine | 11.18 | -22 % |
| set-up chosen per image | 10.62 | -26 % |
| standard build*, greedy + stop | 9.70 | -33 % |
| standard build*, eye engine (bake-off settings) | 9.02 | -37 % |
| **standard build*, eye engine (sart defaults)** | **8.92** | **-38 %, 11/11** |
| held-out portrait: app → standard build, eye engine | 13.60 → 7.12 | -48 % |

\* Standard build: 3000 lines of 0.3 mm thread (2.9 h stringing, the same
as the app), 360 nails jittered by ±0.25 of the spacing, set-up chosen per
image. "Quick" (2000 lines of 0.45 mm, 1.8 h) gets -31 % with the greedy,
but looks textured up close.

## What the research found

1. **The model, not the search, is the limit.** Every search family
   either tied or lost:
   - beam search and lookahead changed dL by at most 0.02;
   - global relaxations tied at 10× the time;
   - annealing was worse (+1.03);
   - nail-by-nail search verified on the real piece gained 0.05-0.07 on
     every image (W4).

   Optimising the solver's model harder optimises its errors, because
   its per-pixel coverage is off by sd 0.03-0.04 against real thread.
2. **Scoring the real piece through the eye wins everywhere:**
   - -0.17 dL on black on white (better on 10/11 images);
   - -0.55 on two-tone (11/11);
   - -0.68 in the standard build (9/11).

   The gain grows with thread width, which is where the per-pixel model is
   weakest. The cost is time: about 35 s for 3000 lines instead of ~17 s
   for the greedy with its stop (one core), after making the gradient refresh cheap.
3. **Stop where the real piece is best.** Left to run to its own stop,
   the greedy goes past the best physical piece on 9 of 11 images (E11).
   Cutting the plan at the real piece's best checkpoint costs only a
   replay.
4. **Materials set the ceiling:**
   - black and white thread on a toned board: -19 %, or -26 % with the
     set-up chosen per image;
   - thicker thread needs proportionally fewer lines;
   - jittered nails remove about half the ring moiré.
5. **Second-wave options:**
   - interior nails help two-tone (-0.67; held-out portrait 11.4 → 8.3)
     but cost 45 % more holes, and hurt black-on-white photos;
   - mixed thread widths give little (-0.2 in two-tone, nothing on black
     on white);
   - colour thread beats the app's colour mode by 36 % in colour error,
     but costs lightness.
6. **The visible flaw left is white streaks.** Where the set-up puts
   white thread on top, long white chords streak over dark areas.
   Forbidding that order costs 1.7 dL on average, so it needs a better
   objective or interior nails, not a ban.

## Capabilities, ranked by measured value (D11, updated)

1. Physical model + eye-blurred objective on the real piece (foundation;
   the eye engine).
2. Two thread tones on a toned board, solved jointly (the largest gain).
3. A likeness-against-effort dial: any prefix of the solve is a piece,
   with a predicted likeness at every checkpoint.
4. Input scoring and set-up choice before a full solve (cheap; reuses
   1-3).
5. Thread width, nail count and layout advice (made answerable by 1).
6. Speed: the fast engine takes ~17 s with its stop, the eye engine ~35 s for 3000
   lines on one core; lighter settings for a browser are measured in
   `results/engine/knobs.md`.
7. Slower solving for higher quality: there is a dial, but it is small.
   Refreshing the eye gradient after every chord instead of every fourth
   gives about -0.15 dL. With float32 FFTs that costs 1.2× the time, so it
   is now the default. Local search on the real piece gives a further -0.05
   to -0.07 for 100 s more. Search on the model gives nothing.
8. Colour: works (-36 % colour error against the app), a separate product
   option.

## Recommendations

| path | what | expected gain | effort | main risk |
|---|---|---|---|---|
| 1 | eye engine (or at least the physical model + L*) in the app's worker | -3 % to -7 % on the app's board | model: 1-2 days; eye engine: 1-2 weeks (FFT, hi-res buffer) | solve time and memory in a browser |
| 2 | black + white thread on a toned board, set-up chosen per image | -19 % to -26 % | 3-5 days | white streaks; needs a toned board and a second spool |
| 3 | standard build advice: thread width for the budget, 360 jittered nails | to -33 % (greedy), -38 % (eye engine) | 1 day + drilling template | ~0.7 h more drilling; slight texture at 1 m |
| 4 | effort dial + input score | fewer lines for nearly the same likeness | 1-2 days | low |
| 5 | options: interior nails (two-tone), colour palettes | -0.67 dL; -36 % colour error | days each | build effort; scalloped teeth; colour costs lightness |

**Before shipping:** build two small test pieces (black on white,
two-tone) and photograph them under diffuse light against
`solver.render`. Every number here is simulated. The model has been
checked against its own high-resolution render and an eye model, not
against a real build.

## Where things are

- `APPROACHES.md`: every approach, with a summary, pictures, the
  direction and the trade-offs.
- `REPORT.md`: the first phase in depth (physical model, materials).
- `DECISIONS.md` (D1-D13), `RESEARCH_LOG.md` (chronological, dead ends
  included), `SOURCES.md` (images and licences).
- `sart/solver.py`: the API and CLI (`python -m sart.solver photo.jpg`).
  `sart/closedloop.py` is the eye engine. `tests/` holds the tests.
- `js/eyeengine.mjs`: the eye engine ported to JavaScript for a browser
  worker. It reproduces the Python's paths exactly on every check case.
- The report page (private): https://claude.ai/artifact/HZQV758bpwd4FTp7RYAgbf
- `results/bakeoff/*/REPORT.md`: one report per solver family and
  second-wave study.
- `README.md`: setup and the command for every number.
