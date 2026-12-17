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
| global_ls_route | 13.94 | 0.686 | + swap local search (41 s per solve, vs 5.5 s) |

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

### E05: board tone, thread tones, layer order (`experiments/e05_tones_sweep.py`, `results/e05/`)

Ten set-ups x 11 images, joint greedy, at most 4000 lines in total, 0.2 mm
thread, physical evaluation at 2 m. Board tones are linear reflectances
(W = 1.0, G50 = 0.50 light grey, G20 = 0.20 mid grey, G05 = 0.05,
B = 0.04 matte black); threads k = black 0.0056, w = white 0.80,
g = grey 0.20, listed bottom to top.

| set-up | mean dL | MS-SSIM | best on |
|---|---|---|---|
| W+k (black on white, today's set-up) | 13.92 | 0.680 | 0 |
| B+w (white on black) | 13.01 | 0.658 | 0 |
| W+kw | 12.53 | 0.725 | 3 (horse, logo, rings) |
| G05+kw | 12.16 | 0.681 | 0 |
| G10+kw | 12.06 | 0.693 | 2 |
| G20+kw | 11.95 | 0.712 | 0 |
| G20+kgw (third, grey thread) | 11.92 | 0.714 | 0 |
| G20+wk (white under black) | 11.92 | 0.737 | 2 (cat, coins) |
| G35+kw | 11.63 | 0.730 | 2 |
| G50+kw | **11.46** | **0.740** | 2 |

- **A toned board with dark and light thread beats black on white.**
  G20+kw wins on 10 of 11 images (all but the horse silhouette), and every
  grey board from 0.05 to 0.50 wins on the mean (11.5-12.2 vs 13.9). The bare board already supplies the mean tone; the threads only
  have to push away from it in both directions.
- **It also halves the thread for a given likeness.** Mean dL with at most
  m lines (prefix of the solve, or the full solve if it stopped earlier):

  | set-up | 1000 | 2000 | 3000 | 4000 |
  |---|---|---|---|---|
  | W+k | 29.90 | 21.35 | 16.67 | 13.92 |
  | G20+kw | 19.15 | 15.02 | 12.95 | 11.95 |
  | G50+kw | 21.32 | 16.09 | 13.06 | 11.46 |
  | G20+wk | 19.24 | 15.17 | 13.06 | 11.92 |

  On the six continuous-tone images (astronaut, cameraman, bust, cat,
  eagle, coins), G20+kw at 2000 lines (12.6) is as good as W+k at
  4000 (12.0), and at 3000 lines it is far better (10.7).
- **The best board tone and layer order depend on the image**: light grey
  for the bust and flat shapes, mid grey for most photos, white under black
  for the cat and the coins (fine dark texture over light), white board
  for the silhouette, logo and rings (large pure-white areas).
- **The solver's own model error picks the set-up well.** Within each
  image, model error and physical dL rank the ten set-ups with Spearman
  0.59-0.99 (rings 0.22). Choosing per image by *predicted* error alone
  among five presets {W+k, W+kw, G20+kw, G20+wk, G50+kw} gives mean dL
  **10.76**, vs 10.65 for an oracle choosing by physical dL among the same
  five and 10.50 for an oracle over all ten. This is `solver.choose_setup`.
- **Dead end: a third, grey thread.** The greedy gives the grey layer
  0-103 lines of 4000 on ten images (the cat is the exception, 1022), and
  kgw ends equal to kw on the mean (11.92 vs 11.95).
- Cost: two layers take ~2.8x the solve time of one at 250 px (7 s vs
  2.5 s on a shared CPU), because every layer's moves are scanned at each
  step.

### E06: can the app already get the two-tone gain? (`experiments/e06_app_two_tone.py`, `results/e06/`)

No. The app can be given a grey board and black + white layers today.
Given the same board, threads and even the split the joint solver chose
(an oracle the app does not have), its own solve is *worse* than its
default:

| | mean dL | MS-SSIM |
|---|---|---|
| app, default (black on white) | 14.41 | 0.664 |
| app, grey board, black then white, oracle split | 15.27 | 0.635 |
| app, grey board, 2500 black then 1500 white | 16.57 | 0.620 |
| new solver, black on white | 13.92 | 0.680 |
| new solver, grey board, joint black + white | 11.95 | 0.712 |

Why: the app's alpha model treats sRGB values as coverage, so on a grey
board its black layer runs out of improving moves early (astronaut: 1258
of 2581 lines) or never starts from nail 0 (horse, logo, flat, fog: 0
black lines), and solving the layers one after the other cannot trade
black against white. The gain needs the physical model *and* the joint
solve. (The app's default here reproduces Benchmark 1's baseline exactly,
14.41, through the layered evaluation path: a cross-check of the two
evaluation codes.)

### Subagent B: input suitability and edits (`results/eB_input_suitability/REPORT.md`)

Question handed over: can we tell, before a full solve, how well an image
will convert, and which edits make it convert better? Harness: single
black thread on white, the physical model, 287 full solves plus held-out
checks. I checked the headline numbers against its result files
(`table_all.md`, `rim_floor/summary.json`, `heldout.md`). Its code makes no
network calls or shell calls beyond the test-set fetch and touches none of
the foundation modules.

- **Winner: a 60 px solve, re-rendered at 250 px and scored by the eye
  model** predicts the full result's dL with LOIO MAE 0.69 L* (Spearman
  0.992, within-image 0.94 at worst) for ~0.3-0.6 s; on the held-out
  portrait MAE 0.90. It plugs into `solver.solve(working_px=60)`.
  Losers: image statistics (fine for a warning, cannot rank edits of one
  photo), analytic estimates (Spearman 0.77), a 1000-line prefix (0.26),
  the relaxation (as accurate as the greedy at the same cost, optimistic on
  light images).
- **A law: the rim ceiling.** Every chord crosses the outer ring twice, so
  with L lines of width w the ring at radius r is no lighter than about
  exp(-wL/(pi r)): L* 92 / 84 / 70 at 1000 / 2000 / 4000 lines (0.2 mm,
  600 mm). 0 of 303 solves broke it; 127 targets asked for more and missed
  by 16 L* there. A white edge or background is always expensive.
- **Edits.** Tone edits never bring the piece closer to the original
  photo (except slightly lightening black-heavy graphics); detail boost
  does nothing at 2 m. A white background makes the subject worse (+3.6 L*,
  4/4). Grey backgrounds and an edge fade toward the tone the rim will have
  anyway help the untouched subject (about -1 L*, 10/11, held-out portrait
  -2.65). Auto-suggest with the 60 px predictor got +1.47 of an oracle
  +1.49 and never made an image worse. No robust verdict on framing: dL and
  MS-SSIM disagree, so do not auto-frame by dL.

This agrees with E05 from the other side: a toned board puts the
background and rim near a tone the threads can actually reach, which is
part of why two-tone gains so much. Its suggested next test, a solver-side
treatment of the unreachable rim instead of an edit, was not run.
The held-out portrait was used here as a predictor check only; it played
no part in choosing the solver.

### E07: final comparison through the clean API (`experiments/e07_final.py`, `results/e07/`)

The app (exact port) against `sart/solver.py` used only through its API,
11 images + the held-out portrait, physical scoring at 1, 2, 4 m, curves
from prefixes. Tables: `results/e07/tables.md` (built by
`experiments/figures.py`).

- Mean dL at 2 m: app 14.41, black on white 13.93, two-tone (mid grey)
  11.74, light-grey two-tone 11.42, **auto 10.62 (-26 %, better on 10/11)**,
  auto chosen at 120 px 10.67. MS-SSIM 0.664 -> 0.749. Same picture at 1 m
  (16.50 -> 12.16) and 4 m (12.24 -> 9.23).
- With at most 2000 lines auto is at 13.5, already better than the app at
  up to 4000.
- Held-out Lincoln: app 13.60, black on white 12.46, auto (white under
  black on mid grey) **8.64**.
- Auto's picks: mid grey for most photos, white under black for the cat,
  coins and Lincoln, light grey for the logo and flat shapes, black + white
  on white for the silhouette and the rings. It loses to the app only on
  the rings test pattern (23.63 vs 23.18).
- By eye (contact sheets): agrees on the big wins (cat, coins, Lincoln,
  eagle, cameraman). The black-on-white pieces show centre moiré rings.
  New artefact: white-on-top over mid grey draws long white streaks across
  dark areas (bust face, cameraman coat), which dL tolerates. Recorded in
  D12 as a product choice (dropping that preset: +0.23 dL, +0.006 MS-SSIM).
- Speed on the shared machine: 3.5 s (one thread) / ~11 s (two threads)
  per solve; auto 47 s for five set-ups, 27 s choosing at 120 px.

### Stopping point (`Plan.lines_within`)

Fewest lines whose *predicted* L* error is within a tolerance of the full
plan's, all 11 images at 4000 lines max: within 0.5 L*, two-tone plans need
15 % fewer lines on average and black on white 9 %; within 1 L*, 24 % and
13 %. (Two-tone curves flatten earlier, so the dial has more room there.)

### Subagent A: physical trade-offs (`results/eA_physical_tradeoffs/REPORT.md`)

Question handed over: how should thread width, line count, nails, board
size and nail layout be chosen for the best likeness per unit of build
effort, and can a tool recommend them? Harness: single black thread on
white, physical greedy, whole likeness-vs-lines curves per setting. I
checked the eA1 and eA7 tables against their result files; its code makes
no network or shell calls and does not touch the foundation modules.
(Its large comparison grids were converted to JPEG to keep the
repository small.)

- **Ink is an image property.** width x (lines where the greedy stops) is
  constant within 5 % from 0.1 to 0.8 mm; a 100 px pilot solve predicts
  it within 2.7 %. So **thread width = K / line budget** is a rule: at
  1000 lines (0.77 mm on average) black on white reaches dL 13.98, against
  29.9 with 0.2 mm thread and 14.41 for the app at 4000 lines.
- Best width at 4000 lines and 240 nails: 0.3 mm (13.07 vs 13.92 at
  0.2 mm). Thick thread (>= 0.45 mm) looks scratchy close up; the eye
  sides with MS-SSIM there.
- **Nails:** 360 on 600 mm: -0.5 dL on 11/11; never fewer than 240. The
  min-gap guard is inert under the physical model.
- **Board size:** with viewing distance proportional to size, only
  width/diameter, nails and lines matter; scale the thread with the board.
- **Layout: uniform nails cause concentric ring moiré** (every chord
  skipping k nails is tangent to one circle). Jittering nails by +-0.25 of
  the spacing removes ~55 % of it at no likeness cost. This explains the
  rings I saw in the black-on-white contact sheets.
- End to end (width rule, 360 jittered nails, black on white): 12.35 at
  3000 lines (-14.3 %).
- Losers: thin thread on 240 nails, thick thread at 1 m, edge-adaptive
  layouts, fewer than 240 nails, an image-only formula for K.

It also found what Benchmark 1 showed: on the high-contrast graphics the
greedy runs past its best line count because its working-grid model has
no eye blur; a stop based on predicted perceived error is open work.

### E09: thread width and two-tone together (`experiments/e09_width_and_tones.py`, `results/e09/`)

Do subagent A's thicker-thread-for-fewer-lines rule and two-tone add up?
Auto set-up (chosen at 120 px), 240 uniform nails, 11 images, physical
dL at 2 m (mean):

| lines | 0.2 mm | 0.3 mm | 0.45 mm | thread m (0.45) |
|---|---|---|---|---|
| 1000 | 17.31 | 15.25 | **13.14** | 485 |
| 2000 | 13.80 | 11.69 | **10.24** | 921 |
| app, up to 4000 lines, 0.2 mm | 14.41 | | | 1551 |

They add up. **1000 lines of 0.45 mm thread with the auto set-up beat the
app's up-to-4000 lines** (13.14 vs 14.41, with a third of the stringing,
1000 vs 3064 lines on average, and a third of the thread, 485 vs 1551 m), and 2000 lines (10.24) beat 4000 lines of 0.2 mm in
the same set-ups (10.62, E07). MS-SSIM at 2000 lines and 0.45 mm is 0.696
(app 0.664): thick thread's texture cost (subagent A) is outweighed here.
Set-ups chosen at 2000 lines / 0.45 mm: mid grey for most photos, light
grey for the astronaut, bust and flat shapes, white under black for the cat
and coins, black + white on white for the graphics.

### E10: everything recommended, together (`experiments/e10_recommended.py`, `results/e10/`)

Auto set-up (chosen at 120 px), thread width for the budget, 360 nails
jittered +-0.25 spacing (min gap 2.74 mm), against the app's defaults
(E07), 11 images + held-out portrait, physical scoring:

| | lines | thread m | build h | dL 1 m | dL 2 m | dL 4 m | MS-SSIM 2 m | better than app (dL / MS-SSIM) |
|---|---|---|---|---|---|---|---|---|
| app (240 nails, 0.2 mm) | 3064 | 1551 | 3.0 | 16.50 | 14.41 | 12.24 | 0.664 | |
| quick: 2000 lines, 0.45 mm | 1873 | 928 | 1.8 | 11.90 | **9.89 (-31 %)** | 8.35 | 0.716 | 11/11, 10/11 |
| standard: 3000 lines, 0.30 mm | 2943 | 1462 | 2.9 | 11.48 | **9.71 (-33 %)** | 8.33 | 0.755 | 11/11, 11/11 |

Held-out Lincoln: app 13.60, quick 7.74, standard **7.57 (-44 %)**.
MS-SSIM at 1 m (the close-up view, where thick thread shows): app 0.585,
quick 0.637, standard 0.685.

By eye (`results/e10/*.jpg`): Lincoln reads clearly with the right tones
and no ring moiré; the horse is a solid silhouette (the app's is grey
haze); the cameraman's coat is right but his face and camera lose detail,
and white-on-top streaks are prominent again (D12's open question).
The quick build's thread texture is visible close up, as subagent A warned;
the standard build is the better default.

### E08: search headroom, rerun as one script -- and a correction (`experiments/e08_search_headroom.py`, `results/e08/`)

Model error (single thread, physical model, 250 px) at the greedy's own
line count, all 11 images:

- global greedy + Eulerian routing: 0.9 % below the path greedy on
  average (0.2-5.7 %; most on fog); path-preserving local search: 0.1 %
  (max 0.8 %). Benchmark 1 already showed neither improves the physical
  likeness.
- continuous relaxation (projected gradient, 300 iterations): 0.2-7.5 %
  below on 9 images; 22.5 % on flat and 76.6 % on fog.

**Correction.** Earlier entries (Relaxation bound, Benchmark 1 era) and
D10 called the relaxation a lower bound giving "at most 4-8 %" headroom.
It is not a bound: the objective (L* of a product of transmissions) is
non-convex in the chord weights, and here the integer global search beats
the relaxation on the horse and the rings. The 4-8 % came from two images
(bust, cat). On light, smooth images (flat, fog) the relaxation's gap is
fractional chords drawing greys that whole threads cannot (an integrality
gap, as subagent B also found), not something a search could reach. The
conclusion stands on the integer searches themselves: ~1 % of model error,
no physical gain. D10, D11, the report and the summary are corrected.
A first E08 run gave the global search 3940 lines where the greedy had
stopped early (horse 1710), which is why the global result once undercut
the relaxation by more; the rerun gives every method the same line count.

## 2026-12-10: solver algorithms, properly

The user challenged the "search hardly matters" conclusion, rightly: every
solver tried so far was a variant of one idea (lay chords one at a time,
best first, then refine locally), all optimising the same per-pixel model
objective. Plan agreed: fix the objective first, then a bake-off of
genuinely different algorithm families run in parallel on one harness.

### E11: why the greedy runs past the best piece (`experiments/e11_objective_mismatch.py`, `results/e11/`)

Black on white, 0.2 mm, no line cap; along each greedy solve, every 250
lines: the solver's own objective (per-pixel L*, no eye blur), the same
model seen through the eye model (`sart/perceptual.py`), the real
occlusion render box-averaged to the working grid and seen through the
same eye model, and the physical score.

- The greedy's stop is past the physical best on 9 of 11 images (flat and
  fog never overshoot): by 0.51 dL on average (median 0.47; rings 1.93),
  resolved only to 250-line checkpoints, so at least this much.
- Mean physical dL at each estimate's minimum: solver objective 13.16
  (= the stop), eye-blurred model 12.80, real render 12.66 (= the best;
  the same checkpoint on all 9 informative images).
- So the eye blur explains a part, and the overlap model most of it. The
  real-render estimate is the physical simulation box-averaged, so its
  agreement under the same eye model is expected; the point is that it is
  cheap enough to run inside a solver (`sart/occlusion.RealPiece`, ~0.1
  ms per chord, 0.1-0.3 s per read-back).
- Why the model misleads (`experiments/bakeoff/F_model/coverage_scatter.py`,
  `results/bakeoff/F_coverage/`): little average bias, but per-pixel
  coverage scatters by ~0.03-0.04 against the real render; in dark areas
  that is several L*. Exact in-pixel thread length (Siddon ray tracing)
  instead of Wu anti-aliased lines cuts the scatter by about a quarter;
  the rest is how threads overlap inside a 2.4 mm pixel.

### Groundwork for the bake-off (`sart/perceptual.py`, `sart/occlusion.py`, `experiments/bakeoff/common.py`)

- `Perceptual`: eye-blurred error of a working-grid image and its exact
  gradient (checked against finite differences).
- `RealPiece`: incremental real render, read back on the working grid;
  equal to `layers.simulate` box-averaged (review: to 2e-16).
- Harness: solver contract, buildability check, one physical scorer, and
  baselines on all 12 images at 1000/2000/4000 lines: the app, the current
  greedy, and `greedy_stop` (the greedy stopped where the real piece is
  best). `stop_paths` applies the same stopping rule to any solver's
  output, so every family competes with the stop included.
- Reviewed by a subagent: no maths errors; fixes applied (stopping rule
  for bare paths, held-out reporting, opacity default, docstrings, E11
  claim narrowed to the 9 informative images).

### Family F (main session): solvers that correct their own model (`experiments/bakeoff/F_model/`)

Black on white, DEV images (astronaut, cat, horse, coins), 2000 and 4000
lines, physical dL at 2 m, against the greedy and `greedy_stop`:

| method | 2000 | 4000 |
|---|---|---|
| greedy | 24.98 | 14.06 |
| greedy_stop (real-piece stop) | 24.83 | 13.91 |
| closed loop: state re-anchored to the real render every 100 chords, + stop | 24.81 | 13.90 |
| closed loop with exact (Siddon) coverage, + stop | 24.83 | 13.93 |
| exact coverage, no re-anchoring, + stop | 24.86 | 13.97 |

Every variant is within +-0.05 of `greedy_stop` on every image (the
solve's own noise is ~0.02). Correcting the model's state and its
coverage does not change *which* chords the greedy picks in any way that
matters; the model's errors only decide *when* it should stop, and the
stopping rule already fixes that. Negative result for this family;
`greedy_stop` stays the reference.

### Bake-off, first wave: what the families found (`results/bakeoff/*/REPORT.md`)

All on the shared harness; physical dL at 2 m, mean of 11 images; the
held-out portrait reported separately. Black on white, 0.2 mm, 240 nails:

| method | 1000 | 2000 | 4000 | verdict |
|---|---|---|---|---|
| app | 30.09 | 21.62 | 14.41 | |
| greedy | 29.90 | 21.35 | 13.93 | |
| greedy + real-piece stop | 29.90 | 21.29 | 13.63 | the stop alone: -0.30 at 4000 |
| A: perceptual greedy (eye-blurred gain) | 29.84 | 21.19 | 13.54 | small, consistent win; 20-50x slower |
| B: annealing (descent on the eye-blurred objective) | 30.06 | 21.68 | 14.66 | worse: exploits model errors |
| C: beam search / lookahead | 29.90 | 21.29 | 13.63 | tie |
| F: model correction (DEV only) | - | ~tie | ~tie | tie |

Two-tone (black + white on mid grey), same harness:

| method | 1000 | 2000 | 4000 |
|---|---|---|---|
| greedy | 19.14 | 14.97 | 11.74 |
| greedy + stop | 19.14 | 14.97 | 11.73 |
| E: eye-blurred gain on the real-piece state + stop | **18.95** | **14.60** | **11.18** (11/11 images) |

### X_final: the best solver inside the recommended build (`experiments/bakeoff/X_final.py`)

E10's "standard" build (3000 lines of 0.3 mm thread, 360 nails jittered
+-0.25, set-up chosen per image at 120 px), greedy + real-piece stop vs
family E's solver:

| | dL 2 m | dL 1 m | dL 4 m | MS-SSIM | thread m | solve s | held-out |
|---|---|---|---|---|---|---|---|
| app (240 nails, 0.2 mm, up to 4000 lines) | 14.41 | 16.50 | 12.24 | 0.664 | 1551 | 2 | 13.60 |
| greedy + stop | 9.70 | 11.49 | 8.30 | 0.754 | 1447 | 56 | 7.57 |
| **E solver** | **9.02** | 11.15 | 7.20 | 0.749 | 1499 | 112 | **7.20** |

-37 % against the app, better on 11/11; -0.68 dL against the greedy with
the stop (better on 9/11; cat +0.20 and logo +0.37 worse). The solver gain
is far larger here than at 0.2 mm thread (-0.09 black on white, -0.56
two-tone): thicker thread and more overlap are exactly where the solver's
per-pixel model is weakest and where judging chords on the real piece
pays. So the solver *is* a lever once its objective is right; search
strategy is not.

### Bake-off, first wave, last results

- D (global formulations: relax-and-round, relax-and-fix, defect-corrected
  relaxation, OMP, tomographic least squares, a linearised integer program
  with HiGHS): the best (`D_corr`) ties `greedy_stop` (+0.04 / -0.02 /
  -0.06 dL at 1000 / 2000 / 4000, better on 4 / 6 / 6 of 11) at ~10x the
  time; the others are worse. The integer program was tractable at 40x40
  but its linearised model is physically poor (as Birsak et al. found for
  least squares).
- Family E's solver (eye-blurred gain on the real-piece state + stop) on
  black on white, all images: 29.84 / 21.17 / **13.47**, i.e. -0.06 /
  -0.12 / -0.17 against `greedy_stop`, better on 11 / 10 / 10 of 11;
  held-out 12.14 vs 12.46. It beats family A's single-thread specialist
  (13.54) too, so one solver wins on every set-up.

Verdict of the first wave: the only solver lever is the objective (judge
chords by what the eye sees on the real piece, stop where the real piece
is best). Search strategy (beam, lookahead, annealing, global
formulations, model correction) gives nothing, or makes things worse.

## 2026-12-10 (later): second wave -- materials and search beyond the first families

The first wave settled the solver objective. The second wave asks which
other levers remain: colour, nail layout, mixed thread widths, and a
search family the first wave did not build (ruin-and-recreate).

### W3: colour thread (`results/bakeoff/W3_colour/REPORT.md`)

- The joint physical solve on a mid-grey board with white, black and 3-4
  hue threads gives colour error dE 20.6 at 4000 lines (4 images),
  against 32.3 for the best variant of the app's colour mode (-36 %).
- The app's 3-channel mode was ported and matches the real worker under
  Node.
- Colour costs lightness: dL is 13-15 with colour palettes, against 8.3
  for grey two-tone.
- Verdict: colour is a real option for colour fidelity, not a
  replacement for grey two-tone.

### W1: interior nails (`results/bakeoff/W1_geometry/REPORT.md`)

- Black on white: rim 240 + two rings (108 nails) takes the 11-image mean
  from 13.63 to 12.55 at 4000 lines. Logo, horse and flat carry this; cat,
  coins and the held-out portrait get worse.
- The cause is blocked chords: each interior nail rules out about 100 rim
  chords under a 1.2 mm clearance. Ignoring clearance (not buildable)
  gains 0.8-1.8 on the dev images; nail heads cost nothing measurable.
- Choosing the layout per image from the solver's own predicted dL is
  free and matches the oracle (12.34).
- Two-tone: a consistent gain. With the best solver, 11.18 -> 10.51 (9/11
  better, the other two flat), MS-SSIM 0.709 -> 0.736, 14 % less thread.
  The held-out portrait goes 11.44 -> 8.30, the biggest single improvement
  on it in the bake-off.
- New artefact: zig-zags between neighbouring ring nails read as scalloped
  teeth at 1 m. A minimum chord length would probably remove them; not
  tried.
- Cost: +45 % holes, drilled to well under 1 mm, and about 9 wraps per
  interior nail.
- Verdict: an option for two-tone at higher build effort, not the
  default.

### W2: mixed thread widths (`results/bakeoff/W2_widths/REPORT.md`)

- Black on white: a thick and a thin black thread never beat the better
  single width: 0.3 vs 0.3 + 0.15 at 4000 lines, 12.42 vs 12.43; 0.6 vs
  0.6 + 0.2 at 2000, 12.99 vs 12.98. The joint greedy barely uses the
  thin thread, and forced splits are much worse.
- Two-tone: 0.45 mm black with 0.3 mm white gives 10.23 at 4000 lines,
  against 10.41 for 0.3 / 0.3 and 11.18 for 0.2 / 0.2. Most of the gain
  is thickness.
- By eye: 0.2 mm is smoothest, 0.3 mm crisper, 0.45 mm shows strokes.
- Verdict: one width per thread, chosen for the budget, is enough.

### X_order: forbid white thread on top? (`experiments/x_order.py`, `results/x_order/`)

White-on-top orders leave long white streaks across dark areas (see the
bust and cameraman pieces in `results/report/fig_hero.jpg`). Restricting
the automatic set-up to white-under-black orders, in the standard build
with the eye engine, costs a lot on every image it changes, on dL and on
MS-SSIM alike. For example:

| image | dL change |
|---|---|
| astronaut | +1.2 |
| bust | +1.5 |
| cameraman | +1.9 |
| eagle | +2.5 |
| horse (falls back to black on white) | +6.1 |

So the streaks need a different fix, such as an objective that sees them
or interior nails (W1 removed most of them), not a ban on the order.
Means over the 11 images: dL 9.02 -> 10.73, dL at 1 m 11.15 -> 12.90,
MS-SSIM 0.749 -> 0.713 (`results/x_order/rows.json`); only flat improves
(3.48 -> 3.34).

### W4: ruin-and-recreate and local search on the real piece (`results/bakeoff/W4_lns/REPORT.md`)

- The search starts from the eye engine's result and accepts a move only
  if the real rendered piece improves through the eye. The real piece is
  kept as a product of chord factors plus a count of opaque chords, so
  chords can be removed exactly.
- Segment ruin-and-recreate (8-300 chords regrown greedily) found nothing.
- Replacing a single nail, verified on the real piece, gave a small gain
  on every image, for 100 s more per solve:

  | set-up | lines | eye engine | + search |
  |---|---|---|---|
  | two-tone | 2000 | 14.60 | 14.55 |
  | two-tone | 4000 | 11.18 | 11.12 |
  | classic | 2000 | 21.17 | 21.10 |

  Up to -0.15 with 4-5 min on the best images; invisible by eye.
- Real-render acceptance removes annealing's winner's curse: estimated
  and physical gains match.
- Verdict: the only search that helped, and only when judged on the real
  piece. A "slower for slightly better" option.

### The eye engine's settings (`experiments/x_engine_knobs.py`, `results/engine/knobs.md`)

Standard build, 5 images (astronaut, cat, coins, horse, lincoln), one
setting changed at a time against the bake-off's settings (gradient every
4 chords, float64 FFTs: 8.03):
- **Gradient every chord:** 7.87, better on 5/5, MS-SSIM 0.766 → 0.778.
  Every 16 chords: 8.35. Staleness matters more with 0.3 mm thread.
- **Float32 FFTs (scipy) and one fused numba pass for the gradient
  inputs:** identical pieces, ~4x faster per refresh. Gradient every
  chord now costs 34 s vs 29 s for the old setting (idle, cat, back to
  back). Made the default.
- **Real piece at 0.15 mm:** 8.01 (same), peak memory 633 → 481 MB.
- **200 px working grid:** 8.05 (same), ~25 % faster.
- **Eye objective on the model's own coverage**, real piece only at
  checkpoints: 8.11, so about 80 % of the gain over the greedy (8.52).
  A candidate for a light browser version.

### The recommended piece through the public API (`experiments/x_api_final.py`, `results/x_api_final/`)

The pipeline is `solver.BUILDS['standard']`, then `choose_setup` at
120 px, then `solver.solve` with its defaults.

| | dL 2 m | dL 1 m | MS-SSIM |
|---|---|---|---|
| the app | 14.41 | | |
| X_final (bake-off settings) | 9.02 | 11.15 | 0.749 |
| **the API** | **8.92** | 11.05 | **0.762** |

- -38 % against the app, better on 11/11 images.
- Better than X_final on 7/11; bust (+0.15) and eagle (+0.21) are worse.
- Held-out portrait: 7.12.
- Solve ~35 s per image with two jobs on 4 cores.
- The predicted dL (the plan's own curve) is within 0.0-0.35 of the
  physical score.

### The eye engine in JavaScript (`js/`, done by a subagent)

- `js/eyeengine.mjs` is a dependency-free ES module covering the geometry,
  the eye blur and the solve. It has its own mixed-radix and Bluestein FFT,
  its own correctly rounded cos/sin (V8's differ from glibc's on 3-4 % of
  nail angles), and glibc's hypot algorithm.
- `tools/export_problem.py` dumps problems and Python reference results;
  `js/check_eyeengine.mjs` compares them stage by stage.
- Five cases: 80-250 px, 120-360 nails, 1-3 threads, up to 3000 lines,
  bake-off settings. In all of them the following are identical:
  - the chord cache;
  - the real piece after 120 chords;
  - every path;
  - the physical score.
- `t_view`, the gradient and the checkpoints agree to ~1e-15 relative;
  the FFTs differ in the last bits.
- Speed: Node takes ~9 s per 1000 lines against Python's ~7.5 s, and
  peaks ~100 MB lower.
- Refreshing the gradient after every chord costs 26 s per 1000 lines in
  JS (float64), against 10.5 s in Python with float32 FFTs. A browser
  version wants a WASM SIMD FFT, or the gradient every 4 chords
  (-0.15 dL).
- Not built: image resizing, the set-up chooser (model engine), and a
  Web Worker wrapper with cancel.

## 2026-12-17: an outside write-up, and building pieces with a 3D printer

### possiblywrong.wordpress.com/2022/01/22/string-art/ (the user's link)

How the post works:
- one continuous thread, 256 pins;
- each input pixel is upscaled to a b x b block (b = 16 worked better than
  8 for the author);
- opaque one-pixel threads, scored by the black fraction of each block;
- greedy choice: the chord with the best *average* improvement over the
  blocks it changes;
- stop when that average turns negative;
- staggered pins against moiré.

Most of this we reached independently:
- opaque thread at high resolution, box-averaged: `RealPiece`;
- jittered nails (E10);
- colour by layering (W3).

The differences:
- **Intensity scale.** The post scores linear intensity and found
  CIEDE2000 made little difference. Here, L* and the eye blur mattered
  (Benchmark 1, the bake-off).
- **Average vs total improvement.** This was new, so it was tested inside
  the eye engine (`experiments/x_avg_gain.py`, `results/x_avg_gain/`):
  standard build, 6 images, set-ups as in the API run.
  - The average version is worse on 5 of 6 images: mean dL 7.91 -> 8.00,
    MS-SSIM 0.763 -> 0.759.
  - It uses 3 % less thread.
  - Only bust improves (7.12 -> 6.89).
  - With a fixed line budget, the total is the right greedy score; the
    average favours short chords and suits "stop when it stops helping"
    without a budget.
  - Verdict: not adopted.

### A 3D printer as a string-art machine (`tools/plan_to_gcode.py`, `experiments/x_printer_scale.py`, `results/printer/`)

**Scaling.** The physical model is scale-free. The standard build scaled
by 1/3 is a 200 mm board with 0.1 mm thread, 360 nails and 3000 lines.
Seen at 0.67 m, it scores like the 600 mm piece at 2 m: cat 3.82 vs 3.87.
With 240 nails it scores 4.15. (MS-SSIM is not comparable across scales:
its window is in mm.)

So a printer-bed-sized piece is a faithful small-scale test of a full one.

**The G-code tool.** `tools/plan_to_gcode.py` turns a plan into Marlin
G-code for an XYZ printer whose hotend is replaced by a thread eyelet. For
each chord the eyelet:
1. travels above the pin tops;
2. drops 2.5 mm below the top of the target pin, just outside the pin
   circle on the incoming side;
3. sweeps round the pin's outside;
4. rises.

The eyelet never enters the gaps between pins, so pins can sit close
together. There is an M0 pause for the second spool.

Estimates for cat at 3000 lines (150 mm/s XY, 15 mm/s Z, 1500 mm/s^2):
- about 1.65 h of machine time (2.0 s per chord), against ~2.9 h by hand;
- 196 + 336 m of thread;
- busiest pin: 23-26 wraps, 3.3-3.6 mm of stacked thread on a 10 mm pin;
- gaps between pins: 0.95 mm with 360 pins of 0.8 mm, 1.6 mm with 240
  pins of 1.0 mm;
- XY extent 203 mm, which fits a 220 mm bed.

The first version circled each pin up close, so it needed the eyelet to
pass between pins (about 3 mm pitch) and spent most of its time on Z.
Both changes above came from that.

**Prior builds** (Hackaday, Arduino blog):
- Dring 2019: rotating board, no Z, angled nails;
- Paul MH 2023: CNC gantry, Mega + RAMPS 1.4 (printer electronics);
- Laarco's Autograph 2016: gantry, a Mega with a printer shield, and the
  head raised as the piece grows.

None documents a converted printer end to end.

**Not tested on hardware.**

**After review** (a subagent checked the tool and the claims):
- The pins lean outward, so at the wrap height a 10° pin sits 1.3 mm
  further out. The first eyelet radius would have hit it; the radius now
  includes the lean.
- Z was not referenced to the board. The file now homes only X and Y, and
  the user sets Z0 at the board surface with G92. `--center` and
  `--rotate` align the plan with the real board.
- The drop point was a fixed offset beside the target pin. Measured on
  the real plans, the thread would often have fallen one or two gaps
  away. It now lies on the line from the previous pin through the middle
  of the intended gap: in plan view the thread crosses the middle 60 % of
  that gap on every chord of both plans, and about 3 % of chords also
  touch the neighbouring pin.
- Jitter makes gaps uneven:
  - 360 pins of 0.8 mm: narrowest gap 0.1 mm;
  - 240 pins of 1.0 mm: 0.37 mm, against a 1.6 mm mean.

  So 240 pins are recommended, possibly with less jitter.
- The time model now has separate Z limits:
  - 1.5-2.2 h at 150 mm/s XY, for Z from 15 down to 5 mm/s;
  - 2.5-3.2 h on a slow printer (80 mm/s, 500 mm/s²);
  - about 2.9 h by hand.

  The benefit is unattended, repeatable runs, not speed.
- Physical advice corrected:
  - tension 0.1-0.3 N for 0.1 mm thread;
  - a 15° lean slides thread down only if friction is below 0.27, so nails
    with heads are safer;
  - FDM cannot make the pin board accurately: drill it through a jig;
  - leave the thermistors connected (or use a dummy sensor);
  - M0 needs a screen or host, so `--split` writes one file per thread.
- The average-gain verdict is softened: small differences, one run per
  image, and its natural use (no line budget) was not tested.

