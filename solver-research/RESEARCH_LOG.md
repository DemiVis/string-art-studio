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
