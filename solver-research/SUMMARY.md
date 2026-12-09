# Summary: a better string-art solver (five-minute read)

**Bottom line.** The best lever for likeness is not a cleverer search but
a correct model of the physical piece, solved for **black and white
thread together on a toned board**, with the thread width and nail layout
chosen to match. For the same stringing time as the app (2.9 h vs
3.0 h; plus ~0.7 h to drill 120 more nails) and less thread, this cuts
the perceived error of the finished piece by **33 %**, better on
**every** test image, and by 44 % on a held-out portrait. Taken in
steps: the new solver on the app's own materials gives -3 %; adding a
toned board and a white thread, -26 %; the app's likeness is reached with
about **a third of the lines** when the thread is thicker (E09). Every prefix of the
solve is a valid piece with a known predicted likeness, so one solve also
gives an explicit likeness-against-effort dial. The method is
`solver-research/sart/solver.py` (reviewed, reproducible); the app can
adopt it in stages.

## How it was measured

- **The physical piece, simulated:** opaque thread of real width (0.2 mm)
  drawn at 0.1 mm, light mixed in linear light, seen through a standard
  eye model at 2 m (also 1 m and 4 m), compared in CIE L*.
- **Metrics checked against the eye:** dL (L* RMSE of the piece as seen,
  lower is better) ranked visibly different results the way I did; MS-SSIM
  second. SSIM, GMSD and correlation favoured washed-out results and were
  dropped for decisions.
- **Baseline = the app, exactly:** a port of `js/stringart.worker.js` that
  reproduces the real worker's thread sequence nail for nail (55/55 runs).
- **One test set** of 11 images (portraits, animals, silhouette, logo, fine
  detail, flat and low-contrast tones; public domain, CC0 or procedural)
  plus one public-domain portrait held out until the end.

## Results (mean of 11 images, at most 4000 lines, 0.2 mm thread, 600 mm board, 240 nails)

| | dL at 2 m | MS-SSIM | dL with at most 2000 lines |
|---|---|---|---|
| the app today | 14.41 | 0.664 | 21.6 |
| new solver, black on white | 13.93 (-3 %) | 0.681 | 21.3 |
| new solver, black + white on mid-grey board | 11.74 (-19 %) | 0.713 | 15.0 |
| **new solver, set-up chosen per image** | **10.62 (-26 %, better on 10/11)** | **0.749** | **13.5** |
| held-out portrait: app -> new (auto) | 13.60 -> 8.64 | | |

**Everything recommended together** (E10: automatic set-up, thread width
for the budget, 360 nails jittered against ring moiré):

| | lines | build h | thread m | dL at 2 m | MS-SSIM | better than app |
|---|---|---|---|---|---|---|
| the app today (240 nails) | 3064 | 3.0 | 1551 | 14.41 | 0.664 | |
| standard: 3000 lines, 0.3 mm | 2943 | 2.9 | 1462 | **9.71 (-33 %)** | **0.755** | 11/11 |
| quick: 2000 lines, 0.45 mm | 1873 | 1.8 | 928 | 9.89 (-31 %) | 0.716 | 11/11 |
| held-out portrait | | | | 13.60 -> 7.57 | | |

Build h counts stringing at 3.5 s per line; 360 nails also mean ~0.7 h
more drilling than 240 (assumed 20 s per nail). Even 1000 lines (0.45 mm
thread, automatic set-up, 240 nails) beat the app's default run: 13.14
vs 14.41 (E09).

Images: `results/figures/contact_photos.png`, `results/e07/*.png`;
curves: `results/figures/curves.png`.

## What the research found

1. **The app's defaults hide two errors that cancel.** Its blend strength
   implies thinner thread than the default board really gets (it lays
   thread darker than it thinks), and it treats sRGB numbers as thread
   coverage (it aims too light). Fixing both, and scoring in L*, is
   better; fixing either alone is much worse.
2. **Search hardly matters.** Global greedy with Eulerian routing, swap
   search and path local search improve the solver's own error by ~1 % at
   most on average and the physical likeness not at all; a continuous
   relaxation suggests little more is there. (Birsak et al. 2018 spend
   hours on such search.)
3. **Materials matter most.** One black thread on white plateaus (dL ~13
   at any thread width or line count): it can only darken. A toned board
   gives the mean tone for free and black + white thread push both ways.
   The app cannot get this with its current model, even given the same
   materials and the best line split (it gets worse: 15.3).
4. **The solver predicts its own result.** Its model error ranks set-ups
   per image like the physical simulation does, so it can choose the board
   tone and thread order itself; a 60 px solve predicts the final likeness
   to within ~0.7 L* in under a second (subagent B; validated for black on
   white only).
5. **Thread quantity sets the ceiling, and thread width trades against
   line count.** The "ink" an image needs (thread width x lines) is a
   property of the image that a 0.3 s pilot solve predicts, so thicker
   thread needs proportionally fewer lines; with 0.45 mm thread and the
   automatic set-up, 1000 lines already beat the app's default run (a
   third of its stringing). Uniform nail spacing causes concentric ring
   moiré; jittering the nails removes about half of it, and 360 nails beat
   240 on every image (subagent A).

## Capabilities, ranked by measured value (D11)

1. Physical image model + L* objective (foundation for everything else).
2. Two thread tones on a toned board, solved jointly (largest gain).
3. Likeness-against-effort dial (free: any prefix of the solve is a piece).
4. Input scoring and set-up choice before a full solve (cheap, reuses 1-3).
5. Thread width / nails / board size advice (made answerable by 1).
6. Speed (3.5-11 s per solve at 240 nails on a shared machine; adequate).
7. Slower-for-better search (~1 % of model error, no physical gain; deprioritised).
8. Colour (supported by the layered model; not measured).

## Recommendations

| path | what | expected gain | effort | main risk |
|---|---|---|---|---|
| 1 | physical model + L* in the app's worker | -3 % dL; enables 2-4 | 1-2 days | results look different; thread width becomes an input |
| 2 | black + white thread on a toned board, joint solve | -19 % (fixed grey); -26 % with 3; **-33 % with 3 and 5** at the app's build time | 3-5 days | needs a toned board and a second thread; model not yet checked against a photographed build |
| 3 | effort dial + automatic set-up | 15 % fewer lines within 0.5 L*; picks board and order | 1-2 days | low |
| 4 | input preflight (60 px predictor, rim warning, grey edge fade) | ~1 L* on the subject where it applies | 1-2 days | low |
| 5 | material advice: thread width for the line budget, 360 jittered nails | the app's likeness with a third of the lines; -0.5 dL and about half the ring moiré gone | 1 day (advice, drilling template) | thick thread looks textured close up; ~0.7 h more drilling |

Not recommended: more search, a third thread tone, auto tone edits,
framing by dL.

**Before shipping path 2:** build two small test pieces (black on white,
two-tone) and compare photos under diffuse light with `solver.render`.
The simulation has been validated against its own high-resolution render
and an eye model, not against a real build. Also decide by eye on real
builds whether white-on-top over mid grey (which leaves white streaks
across dark areas) stays in the automatic choice (D12).

## Where things are

- `REPORT.md`: the full story, tables, image comparisons, dead ends.
- `DECISIONS.md` (D1-D12), `RESEARCH_LOG.md` (chronological, dead ends
  included), `SOURCES.md` (images and licences).
- `sart/solver.py`: the API and CLI (`python -m sart.solver photo.jpg`).
- `README.md`: setup and the command for every number.
- Subagent studies: `results/eA_physical_tradeoffs/REPORT.md`,
  `results/eB_input_suitability/REPORT.md`.
