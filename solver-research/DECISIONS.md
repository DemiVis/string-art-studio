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
