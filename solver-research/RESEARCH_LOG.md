# Research log

Chronological. Dead ends and negative results stay in. Decisions are
summarised here and argued in `DECISIONS.md`.

## 2026-12-09

### Orientation

- Read `README.md`, `js/stringart.worker.js`, `js/imageEditor.js`,
  `js/render.js`, `js/app.js` defaults: 240 nails, 500 px working
  resolution, 4000 lines, alpha 0.10, thread `#111111`, min gap 8, repeat
  penalty 0.3, length bias 0, early stop on, board 60 cm.
- First-principles framing written down before any code:
  1. *What the eye sees* is a halftone: opaque marks of fixed width whose
     area coverage, averaged in light by the eye at a distance, reads as tone.
     The app (a) compares raw pixels with no viewing blur and (b) treats
     sRGB target values as if they were linear coverage. Both are
     candidate systematic errors against the physical piece.
  2. *The search* is constrained twice: by the single continuous thread and
     by greedy myopia. The thread constraint only forces "the chord multiset
     is an Eulerian trail". A greedy that may only leave the current nail
     considers N-1 of N(N-1)/2 chords per step.
  3. Image = (sum of chords) is a tomography-like linear model (each chord is
     one Radon-domain sample), which suggests global, not greedy, solutions
     followed by routing.
- Literature: Birsak et al., "String Art: Towards Computational Fabrication
  of String Images" (Eurographics 2018); a Bridges 2022 paper; hobbyist
  write-ups. **Network policy blocked** cg.tuwien.ac.at, bridgesmathart.org,
  medium.com and sean-reid.github.io, so only the
  callummcdougall/computational-thread-art README could be read (greedy from
  the current hook, Hierholzer path with outer "return" lines for parity,
  additive darkness without clamping, importance weights). Proceeding from
  first principles; the search-engine summaries note that Birsak et al. use a
  binary super-resolution canvas, downsampling and an Eulerian path, which
  agrees with the framing above.
- Wikimedia (public-domain portraits) is blocked too. Test images come from
  scikit-image's bundled CC0 / public-domain photos plus procedural images.

### Harness: test set, baseline port, physical simulation

- `sart/testset.py`: 11 images (D6, `SOURCES.md`).
- `sart/geometry.py` + `sart/baseline.py`: bit-exact port of the worker.
  `tools/check_baseline.py` runs the real worker under Node: 44/44 runs
  identical (D7). Found and documented a V8-vs-libm 1-ulp `cos/sin`
  difference that otherwise moves 2 chords by a pixel.
- Baseline speed: numba port ~2 s per 4000-line solve (cache build ~1 s of
  that), JS worker under Node ~3.5-4 s.
- `sart/physics.py`: occlusion render at 0.1 mm, linear light, Nasanen eye
  at 2 m, CIE L* (D2-D4). `sart/metrics.py`: dL_rmse, SSIM, MS-SSIM, GMSD,
  correlation, tone_rmse, plus build costs (lines, thread metres, max wraps
  on one nail, build hours at the app's 3.5 s/line).
- First look, baseline on the bust at 0.2 mm thread: face recognisable, but
  a strong saw-tooth ring of short chords at the rim and a background far
  darker than the target (dL_rmse 11.7, MS-SSIM 0.72).

### E01: physics validation (`experiments/e01_physics_validation.py`, `results/e01/`)

- Hi-res occlusion render converges: 0.1 mm vs 0.05 mm sampling differ by
  0.1-0.5 L* RMSE after the viewing blur (horse, the darkest, is worst).
  0.1 mm is used throughout.
- Cheap overlap models vs the occlusion truth (perceived L* RMSE, baseline
  paths, thread 0.12/0.20/0.35 mm):
  additive (clipped) 8-24 -- unusable; multiplicative (the app's) 1.7-4.4,
  biased light; multiplicative with chord-angle correction 0.7-3.2, bias ~0.
  Root cause of the bias: Wu lines give every major-axis column total
  coverage 1, so a 45-degree chord gets 1/sqrt(2) of its real ink.
  **Decision:** solvers use multiplicative + angle correction with
  per-pass coverage = thread width / pixel pitch (no free "opacity").
- Tone: the app aims for coverage = 1 - sRGB value, but light mixes
  linearly, so a mid-grey (sRGB 0.5) needs 79 % coverage, not 50 %.

### First look at where the error is (bust, baseline)

- Error map: hair and shoulders far too *light*, background slightly too dark.
  The binding constraint is dynamic range: every chord crosses the board,
  so near-black regions cannot be reached without greying everything.
  84 % of the squared error is inside r < 0.8 R; the dense rim is not the
  problem.
- Physically calibrated greedy (L* objective, linear target, angle-corrected
  coverage, no repeats) vs baseline on the bust: dL 11.73 -> 10.94; the
  unconstrained "best chord anywhere" greedy + Eulerian routing: 10.86
  (+56 parity chords). Modest; both slow (20-25 s) in this first version.

### E02: metric vs eye (`experiments/e02_metric_vs_eye.py`, `results/e02/`)

Six baseline variants (opacity 0.05-0.35, 1500-8000 lines) on astronaut,
cat, horse, flat, viewed as at 2 m. My ranking by eye, then each metric:

- astronaut: eye F, C, A, D, B, E. dL_rmse identical order. MS-SSIM swaps
  A/D. Correlation ranks the faint E above A. GMSD ranks D first.
- cat: eye F, C, A~D, E~B. dL_rmse F, A~C, D, B, E. MS-SSIM F, C, D, A, E, B.
  GMSD and SSIM rank the faintest result (E) best.
- flat: eye C=F, B, A~D, E. dL_rmse matches; MS-SSIM close; SSIM and GMSD
  rank the faintest (E) best.
- horse: eye B=C=F, A~D, E. dL_rmse and MS-SSIM match; SSIM ranks E best.

**Decision (D5 updated):** headline metric is **dL_rmse**, secondary
**MS-SSIM**. SSIM and GMSD reward faint, washed-out results and are not
used for decisions; correlation (affine-invariant) partly does the same.
Contrary to my prior, absolute tone matters to the eye: a correct-structure
but faint piece does not look like the photo.
