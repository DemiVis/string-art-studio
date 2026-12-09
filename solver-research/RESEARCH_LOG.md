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

### Benchmark 1: model ablation and search strategies (`python -m sart.bench ...`)

All at 4000 lines max (early stop on), 0.2 mm thread, 600 mm board, 2 m.
Mean over 11 images (`results/bench/`):

| method | dL_rmse | MS-SSIM | what changes |
|---|---|---|---|
| baseline | 14.41 | 0.664 | the app (port), alpha 0.10 |
| baseline_a167 | 20.24 | 0.641 | the app with alpha matched to 0.2 mm thread |
| g_app_model | 15.00 | 0.662 | research greedy, app's model, no repeat penalty |
| g_phys_alpha | 21.88 | 0.634 | + per-pass coverage from real thread width |
| g_len | 22.87 | 0.637 | + chord-angle correction |
| g_lin_target | 15.80 | 0.636 | + target converted to linear light |
| g_lstar | 13.97 | 0.680 | + error measured in L* instead of linear light |
| greedy_phys | **13.91** | 0.679 | + no repeated chords |
| global_route | 13.97 | 0.684 | best chord anywhere + Eulerian routing |
| global_ls_route | (see table) | | + swap local search |

- **The app's defaults are two errors that cancel.** Its alpha 0.10 implies
  0.12 mm thread (it lays thread darker than it thinks) and it treats sRGB
  values as coverage (it aims too light). Fixing either alone makes things
  much worse (20-23); fixing both and scoring in L* gives -3.5 %.
- Scoring in linear light is worse than the baseline: squared error in
  linear light hardly sees errors in dark areas. L* is what fixes it.
- greedy_phys beats the baseline on 8/11 images. It loses on horse, logo
  and rings (high-contrast, early-stopping images) by dL, but wins on
  MS-SSIM there, and by eye the spokes, legs and logo edges are crisper;
  dL penalises the greyer background. Both metrics are kept.
- **Search barely matters.** Global greedy + routing is within 0.06 of
  the path greedy; parity repair needs ~60 extra chords.
- Line-count curves (`curve` in each JSON): at 4000 lines likeness is
  still improving steeply (cat: dL 25.6 at 2000, 16.2 at 3000, 8.2 at 4000).
  The greedy, left alone, stops at 5348 (cat, dL 5.2), 4509 (astronaut;
  dL *rises* from 11.9 to 12.3 between 4000 and the stop: the model's
  remaining mismatch with the occlusion physics shows at the margin) and
  1710 (horse). **The amount of thread is the dominant variable.**

### Relaxation bound (`sart/relax.py`)

Fractional chords x in [0,1], same model, sum x = 4000, projected
accelerated gradient (300 iterations, ~11 s at 250 px). Model error:
bust greedy 1129 / global 1125 / relaxation 1084; cat 742 / 738 / 686.
The relaxed optimum uses thousands of fractional chords, so integer
solutions cannot reach it; **search headroom is at most 4-8 % of model
error**, i.e. a few percent of dL.

### Path-preserving local search (`sart/pathsearch.py`) -- negative

Move one nail of the sequence (two chords out, two in; the thread stays
one path), candidates ranked by summed gains then re-scored exactly.
Bust: model error 1129.4 -> 1126.4 in 6 sweeps (22 s); dL 10.89 -> 10.88.
Cat: 741.5 -> 741.2, dL unchanged. The greedy is already a local optimum
for this neighbourhood. Dropped.

### E03: working resolution (`experiments/e03_working_resolution.py`)

Path greedy at 120-700 px (5 mm to 0.86 mm pixels), 4 images: dL varies by
<= 0.2 and is slightly *better* at 170-250 px; time falls 5-10x
(4.5 s at 500 px, 1.9 s at 250, 0.8 s at 120). The eye at 2 m cannot see
1 mm detail, so a finer working grid buys nothing.
**Decision:** new methods work at 250 px.

### Layered threads (`sart/layers.py`)

The line budget dominates and a single black thread on white plateaus
(Benchmark 1, and subagent A's width sweep: ~dL 13 at any line count).
A thread can only darken; light areas are bare board. So the next lever is
*what* is strung, not how it is searched: a toned board with dark and
light threads, each its own continuous thread, stacked bottom to top.
Model per pixel: R = Rb * prod T_k + sum_k rho_k (1 - T_k) prod_{j>k} T_j
(each layer's union occludes what is under it). One greedy lays, at each
step, the best next chord of any layer, so the split between threads is
decided by the image. Grey fast path: R is linear in one layer's T, slope
prod_{j>k} T_j * (R_below - rho_k), so a candidate costs one table lookup per
pixel as in the single-thread core; checked identical to the general path
and to the single-thread core at K = 1, 14x faster than the general path.

### E04: board and thread tones, first pass -- spoilt by a solver bug

Four set-ups (W+k, B+w, G+kw, W+kw) on all images. Two-tone on a grey board
won clearly on photos (cameraman dL 12.6 -> 9.5, eagle 13.0 -> 9.3), but some
runs gave one layer **zero** lines (horse G+kw [0, 4000], flat, fog). Cause:
a layer with no improving chord from its current nail was switched off for
good. At the start that happens easily (on a grey board, chords from the top
nail mostly cross areas that need lightening), and it never recovered,
though the other layer's chords soon made improving moves available. Fixed:
every layer is re-scanned each step (no permanent switch-off), and each
layer starts at its best chord. Bust on a 0.10 board: [0, 1220] lines ->
[2623, 1195], model error 941 -> 898. E04 is superseded by E05 (same set-ups
plus a tone sweep); its script and numbers are not kept.

The app has the same trap: one start nail for every layer and early stop
per layer (on horse with a grey board, the app's black layer stops at
step 0). Auto start nails would be a trivial fix there.

### App port: multi-layer mode verified

The worker solves layers one after another on one shared board. The port
now does too, and on a grey board with black + white layers it matches the
real worker on all 11 images (55/55 runs identical with the other variants).
So the app's *own* two-tone result can be measured fairly (E06).

### Literature, second attempt (network opened mid-session)

Now readable: Birsak et al. 2018 (preprint from cg.tuwien.ac.at) and
Demoussel, Larboulette & Dattatreya, "A Greedy Algorithm for Generative
String Art", Bridges 2022. Still blocked: medium.com (Cloudflare bot
check, a site-side 403, not this environment's proxy). sean-reid.github.io
now redirects to seanre.id, whose string page is an interactive toy with
no write-up. Read *after* the experiments above, so nothing here steered
them; where they agree, that is independent confirmation.

**Birsak et al.** (EG 2018; 630 mm ring, 256 pins, 0.15 mm polyester,
robot-built):
- Opaque thread, so overlaps saturate. They render chords on a 4096 px
  "super-resolution" canvas sized to the thread width, clamp, then
  box-filter down to 512 px (64 grey levels per pixel): the same idea as
  our evaluation render (0.1 mm occlusion, box down to 0.6 mm), used inside
  their objective. Our solver instead uses the expected-union
  (multiplicative) model at 250 px, which E01 found within 0.7-3.2 L* of
  the occlusion render. It is far cheaper: their solves take 2-4 h.
- Objective: L2 on [0, 1] grey values with no linearisation and no
  perceptual space, the same "sRGB as coverage" assumption as the app.
  They report better results when the input is scaled darker
  (y' = c y, c = 0.5-0.9), and recommend "darker, smoother" inputs. That is
  what linearising the target does on principle: a mid-grey needs 79 %
  coverage, not 50 % (E01).
- Search: greedy add, then alternating remove/add until neither helps.
  Our relaxation bound and swap search say this buys little (D10).
- One thread: auxiliary edges routed *around the rim* to fix parity, then
  Hierholzer's algorithm; they model which side of a pin the thread passes
  (4 chords per pin pair). The path greedy needs neither (it is a path by
  construction).
- 256 pins were "adequate" for 630 mm; more pins helped "only negligibly"
  (compare subagent A's nail-count results).
- Importance map W (user-painted weights), as in `solver.solve(weights=)`.
- Their builds use 2.7-6 km of thread and 6,500-15,000 chords, far more
  than the app's default 4,000, consistent with our finding that thread
  quantity is the dominant variable (Benchmark 1).
- Future work they name: coloured and more transparent strings, pins
  inside the frame.

**Demoussel et al.** (Bridges 2022): a fast greedy with sampled candidate
pools (1000 random chords, keep the best 30 per round) and no removal;
optional grey background and semi-transparent strings of a fixed grey
(their own results use 30 %-opaque black); importance maps; stop when the
error stops falling. RMS on raw grey values, rendered at 1000 pins and
1/4-px string width. They argue (as we found) that removal is not worth
its cost, and they name "perceptual studies" as the missing piece in
evaluation; E02 is a small step of that kind.

Neither paper models light mixing in linear light, scores in a
perceptual space, simulates viewing distance, or solves for several thread
tones jointly on a toned board. Those are where this work's gains come from.

### Held-out portrait

With Wikimedia open, one public-domain close-up portrait (Lincoln,
Gardner 1863; `SOURCES.md`) was added as a **held-out** image: it is not
in `testset.NAMES`, played no part in choosing any method, and appears only
in the final comparison (E07), to check that the conclusions carry over to
the most common string-art subject.
