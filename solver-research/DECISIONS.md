# Decision record

Each judgement call: the options, what was chosen, and how the brief's
priorities were weighed. Priority order from the brief: (1) likeness of the
finished *physical* piece, (2) a solver method that enables many capabilities,
(3) everything else (speed, build ease) as trade-offs I choose and justify.

---

## D1. Where and in what the research lives

- **Options:** extend the JS worker in place; a Node/TypeScript research
  tree; Python + numpy/numba in a separate directory.
- **Chosen:** `solver-research/`, Python 3 + numpy/scipy/numba.
- **Why:** research speed. numba gives compiled loops (the solver is a
  tight per-pixel loop) with numpy for analysis and plotting. The brief
  allows a new language. A result that wins can be ported back to JS/WASM
  later; the baseline port (D7) shows a faithful translation is cheap.

## D2. How thread darkens where it overlaps

- **Options:** (a) additive: darkness = sum of coverage, clipped;
  (b) multiplicative transmission per working pixel (what the app does:
  `cur -= alpha * cov * (cur - thread)`); (c) occlusion: render real-width
  thread at a resolution finer than the thread and take the union.
- **Chosen for evaluation:** (c). Opaque thread hides whatever is under it,
  so a crossing is covered once, not twice. Rendering at <= half the thread
  width makes the union explicit instead of assumed. (a) and (b) are kept as
  candidate *solver-side* models, and how well each predicts (c) is measured
  (log entry "overlap models").
- **Light mixing:** the eye and a camera average *light*, so coverage mixes
  linearly in reflectance, then gets compared perceptually (D4). The app
  composites in gamma-encoded sRGB, which is not how a physical board looks.

## D3. Physical defaults

- Board 600 mm (the app's default 60 cm), 240 nails (app default).
- **Thread width 0.20 mm.** Ordinary polyester sewing thread is tex 30:
  30 g/km at 1.38 g/cm^3 is 0.17 mm of solid fibre, ~0.2 mm as a twisted
  yarn. The app's own defaults imply 0.10 x (600 mm / 500 px) = 0.12 mm.
  Because that mismatch would handicap the baseline, every headline result
  is also reported at 0.12 mm, where the baseline's defaults are physically
  exact, and the thread width is swept (0.12 / 0.20 / 0.35 mm).
- Thread reflectance: the app's `#111111` (linear 0.0056); board white = 1.

## D4. How the eye sees it

- **Options:** no blur (raw pixels); Gaussian blur of arbitrary sigma;
  a CSF-based model at a stated viewing distance.
- **Chosen:** Nasanen's exponential CSF low-pass, H(f) = exp(-f / 5.17),
  f in cycles/degree, at **2 m** (a 600 mm piece on a wall), applied in
  linear light, then CIE L*. This is the standard HVS model in
  direct-binary-search halftoning, which is the closest well-studied problem
  (binary marks rendering continuous tone under the eye's blur).
  Its blur has ~1.6 mm FWHM at 2 m. Robustness: metrics also at 1 m and 4 m.
- **Why not unblurred pixels:** string art is never meant to match
  pixel-for-pixel; it is a halftone. An unblurred metric rewards matching
  thread texture that the eye cannot see.

## D5. Likeness metrics

- Absolute tone: **dL_rmse**, RMSE of perceived L* (0-100 scale) inside
  97 % of the board radius.
- Structure: **MS-SSIM** and SSIM on the perceived image at ~1.2 mm
  sampling; **GMSD** (gradient-magnitude similarity deviation) for edges.
- Also: Pearson correlation (the README's measure) and tone_rmse (L* RMSE
  after a further 8 mm blur: does the overall shading match?).
- **Outcome of the eye check (E02):** headline = **dL_rmse**, secondary =
  **MS-SSIM**. These two ranked six visibly different results the way I did
  on all four test images. SSIM and GMSD ranked the faintest, most
  washed-out result best on 3 of 4 images, so they are reported but not
  used for decisions. Correlation is affine-invariant and over-rates faint
  results. A metric that ignores absolute tone was my prior; the grids
  contradicted it.
- Results are always compared at the default 1000 px eval grid (0.6 mm):
  SSIM windows and GMSD constants are in grid pixels.

## D6. Test set

Eleven images covering the brief's categories (see `SOURCES.md`): two real
human portraits, one synthetic portrait, two animals, a silhouette, a logo,
two fine-detail images, flat mid-tones and a low-contrast scene. All are
generated or loaded at run time; nothing third-party is committed.

## D7. Baseline fidelity

- Port `js/stringart.worker.js` line by line to numba, including JS
  `Math.round`, `|0` coverage truncation, float32 board state, evaluation
  order and tie-breaking.
- Verified by running the *real* worker under Node (`tools/run_js_worker.mjs`)
  on identical float32 targets: 44 runs (11 images x 4 settings including
  non-default guards) give identical threading sequences.
- One subtlety: V8's `Math.cos/sin` differ from libm by 1 ulp on 9 of 480
  nail coordinates at 240 nails, which moves 2 of 28,680 chords by a pixel in
  rasterisation. The check injects V8's coordinates so it tests the logic;
  with libm coordinates 40 of 44 runs are still identical and the other 4
  diverge only after step 650 or later (`results/baseline_check/`). This is immaterial to every result here.
- The port also covers the worker's multi-layer mode (board colour, layers
  solved in turn on one shared board): with a grey board and black + white
  layers, all 11 images are identical too, 55/55 runs in all
  (`results/baseline_check/check_output_variants.txt`). This is the fair
  app baseline for two-tone set-ups (E06).

## D8. Solver-side image model

- **Options:** the app's model (alpha-blend toward the thread colour in
  sRGB, alpha a free knob); additive coverage; multiplicative transmission
  with per-pass coverage from the real thread width and pixel pitch.
- **Chosen:** multiplicative transmission, coverage = thread_mm / pitch_mm
  x Wu coverage x chord-angle correction, composited in linear light
  (E01: 0.7-3.2 L* RMSE against the occlusion render with no bias, vs
  1.7-4.4 and biased light for plain multiplicative and 8-24 for additive;
  Benchmark 1 for the effect on results).
- **Why not keep alpha as a knob:** a free alpha hides a physical
  quantity (thread width relative to the board) behind a setting users must
  tune by eye; the app's default is right only by accident (two errors that
  cancel, Benchmark 1). With the physical model, thread width, board size and
  board/thread tones are inputs, so the solver can be asked "what if".

## D9. Objective space

- **Options:** squared error in linear light, sRGB values, CIE L*;
  with or without the eye's blur inside the objective.
- **Chosen:** L*, unblurred, on the working grid. Linear light is *worse*
  than the baseline (it barely sees dark-area errors); L* is what makes the
  physical model pay off (Benchmark 1: 15.80 -> 13.97 mean dL). The eye's
  blur is left to the working grid's coarseness (250 px = 2.4 mm at 600 mm,
  E03); a blur inside the objective would make each chord's gain non-local
  and the greedy ~10x slower for no measured headroom (next).

## D10. Search strategy

- **Options:** path greedy (the app's); global lazy greedy then Eulerian
  routing; swap local search; continuous relaxation and rounding; path-
  preserving local search.
- **Chosen:** path greedy (confirmed by the bake-off, D13). The better searches lower the solver's own
  error by ~1 % on average (global + routing 0.9 %, path local search
  0.1 %; E08) and the physical likeness not at all (Benchmark 1). A
  continuous relaxation finds 0.2-7.5 % lower error on 9 of 11 images.
  It is not a bound (the problem is non-convex, and the integer global
  search beats it on two images); its large gaps on flat and fog are
  fractional chords that whole threads cannot draw. An earlier version of
  this decision called it a lower bound; E08 corrected that. Effort goes
  into the model and the materials instead.
- **Also:** working grid 250 px (E03: equal likeness, ~2.5x faster
  than 500 px); no repeated chords per thread.

## D11. Which capabilities matter most, and how they were weighed

The brief named example capabilities and asked me to pick. Each candidate
was weighed on three things, in this order: (a) its **measured** effect on
the likeness of the physical piece, the top priority; (b) how many *other*
capabilities it enables (the brief asks for a method that enables many);
(c) cost and risk to build. Measurements are what moved the ranking: my
prior was that search quality (rank 7 in the table) would matter most, and
the search experiments (Benchmark 1, E08) showed it cannot.

| rank | capability | likeness effect (measured) | enables | verdict |
|---|---|---|---|---|
| 1 | **physical image model + perceptual objective** | -3.5 % dL alone (Benchmark 1); prerequisite for 2-5 | every "what if" about thread, board, distance; honest previews; set-up choice | foundation |
| 2 | **more than one thread tone on a toned board, solved jointly** | against the app (E07): -19 % dL fixed grey board, -26 % with per-image choice; -33 % with thread width and nails (E10); the app cannot get it (E06) | fewer lines for the same likeness (about half); light-on-dark subjects; set-up advice | core recommendation |
| 3 | **explicit likeness vs build-effort dial** | none by itself; turns 1-2 into a choice the user can make | "stop at N lines", build-time estimates, a knee suggestion | free with the greedy (any prefix is a valid piece), so ship it |
| 4 | **score an image / choose the set-up before a full solve** | -23 % vs fixed classic when it picks board and threads (E05); subagent B: a 60-120 px solve predicts the full result's dL to ~1 | input warnings, edit suggestions, auto set-up | high value, low cost (reuses 1-3) |
| 5 | **thread width, nails, board size, layout** (the brief's "fewer nails or smaller boards") | subagent A: thread width moves likeness per line strongly; nails and layout less | material and board advice | answerable *because* of 1; reported, not a solver change |
| 6 | speed | none (3.5-11 s per solve at 250 px, 240 nails, shared machine) | interactivity of 3-4 | adequate; coarse grids where many solves are needed |
| 7 | slower-for-better search, exploring more of the solution space | ~1 % of model error, no physical gain (Benchmark 1, E08) | little | deprioritised on evidence |
| 8 | colour | not measured (test set is grey; not in the brief's list) | new markets | the layered model supports it (CIELAB, `layers.py`); left as a next step |

So the recommended *method* is ranks 1-4 together: a physical, perceptual
model solved by a joint multi-thread greedy whose solve order doubles as
the effort dial and whose predicted error doubles as the input score.

## D12. The recommended solver and its defaults

- **Options:** (a) keep the app's greedy and fix its model (black on white,
  -3.3 % dL); (b) (a) plus a fixed two-tone set-up (-18.5 %); (c) (b) plus
  a per-image choice of board tone and thread order from a small preset
  list, ranked by the solver's own predicted error (-26 %); (d) also a
  slower search (capped at a few tenths of dL, D10).
- **Chosen:** (c), as `sart/solver.py`: physical model, L* objective,
  250 px working grid, joint multi-thread greedy, free start nails, the
  solve order kept as the effort dial, `choose_setup` over five presets
  (black on white; black + white on mid grey, both orders; on light grey;
  on white). Measured in E07 through the API only.
- **Ranking rule for auto: predicted dL** (the headline metric, D5).
  Known trade-off: white thread on top of a mid-grey board leaves visible
  white streaks across dark areas, which dL tolerates and MS-SSIM and my
  eye do not. Dropping that preset from auto costs 0.23 dL (10.62 ->
  10.85) and gains MS-SSIM (0.749 -> 0.755; `results/e07/tables.md`). This is a product choice to
  confirm by eye with real builds; it is one line in `PRESETS`.
- **Choice grid:** the 250 px grid by default; 120 px gives nearly the same
  choice (10.67 vs 10.62) in about half the time, and subagent B's 60 px
  predictor is the next step for speed.
- **Not chosen:** a third, grey thread (no gain, E05); colour (not
  measured); search beyond the greedy (D10).
- **Recommended default build (E10, "standard"):** 3000 lines of 0.30 mm
  thread, 360 nails jittered by +-0.25 of the spacing, set-up chosen by
  `choose_setup` (-33 % dL against the app at the same build time, better
  on 11/11). "Quick" (2000 lines of 0.45 mm, 1.8 h) is nearly as good by
  dL (-31 %) but visibly textured close up (MS-SSIM at 1 m 0.637 vs
  0.685), so it is the short-build option, not the default. The thread
  width follows subagent A's rule (width = the image's ink / lines);
  E10 used one width per budget for all images, so a per-image width
  could do slightly better.

## D13. The solver engine after the bake-off

- **Question:** the user asked whether other algorithms had really been
  tried. Six families were built on one shared harness (same images,
  budgets 1000 / 2000 / 4000, physical score). In parallel, studies of
  ruin-and-recreate, interior nails, mixed thread widths and colour ran.
  See `APPROACHES.md`.
- **Options:**
  - (a) keep the model greedy;
  - (b) the model greedy with the real-piece stop;
  - (c) a stronger search on the model: beam, lookahead, annealing,
    global relaxations, integer programming, ruin-and-recreate;
  - (d) the same greedy with a different objective: the eye-blurred error
    of the real piece (the eye engine).
- **Evidence:**
  - (c) ties (b) at best and annealing is worse (14.66 vs 13.63): the
    winner's curse on model errors.
  - (d) beats (b) on every set-up: -0.17 dL black on white (10/11),
    -0.55 two-tone (11/11), -0.68 in the standard build (9/11).
- **Chosen:** (d), as `sart/closedloop.py`, the default of
  `solver.solve` (`engine='eye'`, `stop=True`). The model greedy stays as
  `engine='model'`, which ranks set-ups in `choose_setup` (fast; its
  ranking was validated in E05 and E07).
- **Cost accepted:** with the bake-off's settings, ~10-20x the solve
  time (2-3 min for 4000 lines on one core). With the defaults below it is
  ~2-3x (about 35 s for 3000 lines). Memory is one float32 buffer per
  thread at 0.1 mm (144 MB on a 600 mm board). A browser port will need cheaper settings, measured in
  `x_engine_knobs.py`.
- **Not chosen:** search beyond the greedy. Effort goes into objectives
  (streaks, edges), set-up choice and materials instead.
- **Equivalence:** the clean version reproduces the bake-off's paths
  exactly on 5 of 6 full-size runs; the sixth differs by 0.003 dL. Its
  read-back is exact, where the bake-off's was approximate between full
  resyncs.
- **Defaults after the settings study** (`results/engine/knobs.md`): the
  eye gradient is refreshed after every chord, with float32 FFTs. It
  gives the same pieces as float64 and is about 1.2x the bake-off's time.
  It is better on 5/5 study images and on 7/11 in the full run (8.92 vs
  9.02). The real piece stays at 0.1 mm and the grid at 250 px. Both can
  be coarsened (0.15 mm, 200 px) without measurable loss when memory or
  time is short, e.g. in a browser.

