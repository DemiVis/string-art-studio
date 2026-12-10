# Rethinking the string-art solver: report

Short version: `SUMMARY.md`. Running notes, dead ends included:
`RESEARCH_LOG.md`. Every judgement call: `DECISIONS.md`. Commands to
rerun everything: the last section.

> **This report covers the first phase**: the physical model, the
> materials, and the first search experiments. A second phase built and
> compared six solver families and four material studies on one harness.
> It is reported in `APPROACHES.md`, one approach at a time with pictures.
>
> The second phase changes one conclusion here. "Search hardly matters"
> still holds for search on the solver's *model*. But a different
> objective does help: the eye-blurred error of the real piece (the "eye
> engine", now the default solver). With it, the standard build gets dL
> 8.92 against the app's 14.41 (-38 %, against -33 % here).

## 1. The question, and how I worked

The brief asked for the best way to solve string art, with the likeness of
the *finished physical piece* as the top priority, and for a solver method
that enables many capabilities rather than one trick. I treated it as a
measurement problem first:

1. **A measuring stick that stands for the physical piece** (section 2):
   a simulation of real-width opaque thread on a board, seen by an eye
   model at a stated distance, scored with metrics I checked against my own
   eye on image grids.
2. **A baseline that is the app, exactly**: a port of
   `js/stringart.worker.js` that reproduces the real worker's thread
   sequence nail for nail (55 of 55 runs under Node, including its
   multi-layer mode).
3. **One shared test set** of 11 images (portraits, animals, a silhouette, a
   logo, fine detail, flat tones, low contrast), plus one public-domain
   close-up portrait held out until the end (`SOURCES.md`).
4. Then ideas, each measured against the baseline on the whole set:
   model, objective, search, working resolution, materials, set-up choice.
   Two questions were handed to parallel subagents with the harness and
   the baseline numbers: physical trade-offs (thread width, nails, board
   size, nail layout) and input suitability (predicting, before a full
   solve, how well an image will convert, and which edits help).

## 2. The measuring stick

| choice | what | why (decision) |
|---|---|---|
| overlap | opaque thread rendered at <= 0.1 mm, union of covered area, box-filtered to a 0.6 mm grid | a crossing is covered once, not twice (D2) |
| light | board and thread reflectances mixed in **linear light** | the eye averages light, not sRGB numbers (D2) |
| thread | 0.20 mm, reflectance 0.0056 (the app's #111111); 0.12 mm also reported (the app's implied width) | tex-30 polyester; D3 |
| eye | Nasanen CSF low-pass at **2 m** (1 m and 4 m for robustness), then CIE L* | the standard halftoning eye model; string art is a halftone (D4) |
| headline metric | **dL**: RMSE of perceived L* (0-100) inside the board | ranked six visibly different results the way my eye did on all four test images (E02, D5) |
| second metric | **MS-SSIM** at ~1.2 mm | structure; agreed with the eye on 3 of 4 |
| rejected | SSIM, GMSD, correlation | rank the faintest, most washed-out result best (E02) |
| cost | lines, thread metres, wraps per nail, build hours (3.5 s per line) | the brief's cost list |

Validation (E01): the 0.1 mm render converges (0.1-0.5 L* change at
0.05 mm). Cheap solver-side models against it: additive darkness is off
by 8-24 L*; the app's multiplicative model by 1.7-4.4 with a light bias;
multiplicative with a **chord-angle correction** by 0.7-3.2 with no bias.
(Wu lines give each major-axis column total coverage 1, so a 45-degree
chord gets 1/sqrt(2) of its real ink.)

A dL of 10 means the piece, as seen, differs from the photo by about 10 L*
units on average (L* runs from 0, black, to 100, white). The run-to-run
noise of a solve (start nail) is 0.02 (subagent B), so differences of a few
tenths are real; whether they are *visible* was judged on the image grids.

## 3. What decides likeness

### 3.1 The app's defaults hide two errors that cancel (Benchmark 1)

| solver (all 4000 lines max, 0.2 mm thread, 2 m) | mean dL | MS-SSIM |
|---|---|---|
| the app (exact port) | 14.41 | 0.664 |
| app with its alpha matched to the real thread | 20.24 | 0.641 |
| research greedy, app's model | 15.00 | 0.662 |
| + coverage from real thread width | 21.88 | 0.634 |
| + chord-angle correction | 22.87 | 0.637 |
| + target in linear light | 15.80 | 0.636 |
| + error measured in L* | 13.97 | 0.680 |
| + no repeated chords (= "classic") | **13.91** | 0.679 |

The app's alpha of 0.10 implies 0.12 mm thread on its default 60 cm board
(it lays thread darker than it believes), and it treats sRGB values as
thread coverage (it aims too light: mid-grey needs 79 % coverage, not
50 %). Fixing either alone is much worse; fixing both and scoring in L*
is better (-3.5 %), and turns thread width, board size and board/thread
tones into real inputs. Scoring in linear light is *worse* than the app: it
barely sees dark-area errors. L* is what makes the physics pay.

### 3.2 Search hardly matters

| search (same physical model) | mean dL | time |
|---|---|---|
| path greedy (the app's search) | 13.91 | 5.5 s |
| best chord anywhere + Eulerian routing | 13.97 | 6.8 s |
| + swap local search | 13.94 | 41 s |

E08 measured the same strategies by the solver's own *model error*, at
the greedy's line count, on all 11 images (`results/e08/`):

| search | model error below the path greedy |
|---|---|
| best chord anywhere + Eulerian routing | 0.9 % mean (0.2-5.7 %; most on the low-contrast fog) |
| path-preserving local search | 0.1 % mean (max 0.8 %) |
| continuous relaxation (fractional chords) | 0.2-7.5 % on 9 images; 22 % and 77 % on flat and fog |

The small model gains of better searches did not show in the physical
likeness at all (13.97 and 13.94 vs 13.91). The relaxation is *not* a
bound here: the problem is non-convex, and the integer global search beats
it on the horse and the rings. Its large gaps on flat and fog are
fractional chords drawing fine greys that whole threads cannot, an
integrality gap rather than something a search could find. Either way,
slower-for-better search buys little in this model. This reversed my prior
and moved effort to the model and the materials. Birsak et al. (2018)
spend 2-4 hours per image on greedy add/remove search; these results say
that buys little here. (`RESEARCH_LOG.md`, D10.)

### 3.3 Thread quantity dominates, and one black thread plateaus

Likeness is still improving steeply at the app's 4000 lines (cat: dL 25.6
at 2000, 16.2 at 3000, 8.2 at 4000), and the greedy left alone often runs
past 5000. Subagent A's thread-width sweep (section 4.1) shows the other
side: with black on white, every width plateaus at mean dL ~13. A single
dark thread can only darken; every chord crosses the board, so dark areas
cannot be reached without greying light ones.

### 3.4 A toned board with dark and light thread (E05, E06)

The biggest lever found. Give the board a mid tone and string a black
thread *and* a white thread, each its own continuous thread, white on top
(or under). The board supplies the mean tone; the threads push away from
it in both directions. The solver needs one change: a model with layers
(each layer's thread occludes what is under it) and one greedy that lays,
at each step, the best next chord of *any* layer, so the split between
black and white is decided by the image.

Mean over the 11 images, at most 4000 lines in total, 0.2 mm thread
(`results/e05/`, figure `results/figures/tones.png`):

| board + threads (bottom to top) | mean dL | MS-SSIM | dL with at most 1000 / 2000 / 3000 lines |
|---|---|---|---|
| white + black (today's set-up, new solver) | 13.92 | 0.680 | 29.9 / 21.4 / 16.7 |
| black + white (light on dark) | 13.01 | 0.658 | 19.6 / 15.0 / 13.6 |
| white + black + white | 12.53 | 0.725 | 29.9 / 21.2 / 15.8 |
| mid grey (0.20) + black + white | 11.95 | 0.712 | 19.2 / 15.0 / 13.0 |
| mid grey + white + black | 11.92 | 0.737 | 19.2 / 15.2 / 13.1 |
| light grey (0.50) + black + white | **11.46** | **0.740** | 21.3 / 16.1 / 13.1 |
| mid grey + black + grey + white | 11.92 | 0.714 | (the grey thread gets almost no lines) |
| **best of five presets per image, chosen by the solver's predicted error** | **10.76** | 0.748 | |

- Mid grey + black + white beats black on white on 10 of 11 images (all
  but the horse silhouette); every grey board from 0.05 to 0.50 wins on
  the mean.
- **About half the thread for the same likeness.** On the six continuous-tone
  images (five photos and the synthetic bust),
  two-tone at 2000 lines (dL 12.6) matches black on white at 4000 (12.0),
  and at 3000 lines it is far better (10.7).
- The best board tone and layer order depend on the image: light grey for
  the bust and flat shapes; mid grey for most photos; white *under* black
  for the cat and coins (fine dark texture on light); a white board for
  the silhouette, the logo and the rings test (large pure-white areas).
- The solver's own model error ranks the set-ups for an image the way the
  physical simulation does (Spearman 0.6-0.99 on 10 of 11 images), so the
  choice can be automatic: picking by predicted error among five presets
  gives 10.76, against 10.65 for an oracle picking by the physical score
  among the same five.

The app cannot get this gain by itself (E06): given the same board and
threads, and even the split the new solver chose, its own layered mode is
*worse* than its default (mean dL 15.27 vs 14.41). Its sRGB-as-coverage
model stops the black layer early or before it starts, and solving the
layers one after the other cannot trade black against white.

### 3.5 Results on the shared test set, through the clean API (E07)

`experiments/e07_final.py`: the app's worker (exact port) against the
recommended solver used only through its public API (`sart/solver.py`),
240 nails, 600 mm board, 0.2 mm thread, at most 4000 lines, scored by the
physical simulation at 1, 2 and 4 m. "auto" is `solver.choose_setup`: the
preset with the lowest *predicted* error, with no physical scoring in the
loop; "auto120" makes that choice on a 120 px grid. Full tables:
`results/e07/tables.md`; image grids: `results/e07/<image>.png` and
`results/figures/contact_*.png`. (E05 and E07 differ by up to 0.2 in mean
dL for the same set-up: E05 prepared the working target with
`testset.frame`, which whitens a one-pixel ring of 440 edge pixels that
the solver still scores, and the greedy amplifies that small difference.
E07 uses the API's own loader. Inside the circle the targets agree to
1e-7.)

| method (mean over 11 images) | dL 1 m | dL 2 m | dL 4 m | MS-SSIM 2 m | dL with at most 1000 / 2000 / 3000 lines | thread m | build h | solve s |
|---|---|---|---|---|---|---|---|---|
| app (today) | 16.50 | 14.41 | 12.24 | 0.664 | 30.1 / 21.6 / 16.9 | 1551 | 3.0 | 2.4 |
| new, black on white | 15.93 | 13.93 | 12.01 | 0.681 | 29.9 / 21.3 / 16.7 | 1683 | 3.1 | 3.5 |
| new, two-tone (mid grey) | 13.20 | 11.74 | 10.41 | 0.713 | 19.1 / 15.0 / 12.8 | 1759 | 3.7 | 10.7 |
| new, light-grey two-tone | 12.96 | 11.42 | 9.98 | 0.739 | 21.3 / 16.1 / 12.9 | 1849 | 3.8 | 11.3 |
| **new, auto set-up** | **12.16** | **10.62** | **9.23** | **0.749** | **17.2 / 13.5 / 11.6** | 1858 | 3.8 | 46.8 |
| new, auto set-up chosen at 120 px | 12.28 | 10.67 | 9.23 | 0.744 | 18.8 / 14.0 / 11.8 | 1934 | 3.9 | 27.0 |

![likeness against lines](results/figures/curves.png)

- **-26 % dL against the app** (14.41 -> 10.62), better on 10 of 11
  images; the same at 1 m (-26 %) and 4 m (-25 %). MS-SSIM 0.664 -> 0.749.
- **The effort dial:** with at most 2000 lines the new solver (13.5)
  already beats the app at up to 4000 (14.4); at 3000 lines it is 11.6.
  The app's line count is lower (it stops early, mean 3064 lines) and the
  new solver uses all it is given; compared at the same line count, the
  gap is larger (30.1 vs 17.2 at 1000 lines).
- **Held out** (Lincoln, close-up portrait, never used to choose
  anything): app 13.60, black on white 12.46, **auto 8.64 (-36 %)**,
  choosing white thread under black.
- Where it loses: by dL only on the rings test pattern (23.63 vs the app's
  23.18; it wins there by MS-SSIM, 0.445 vs 0.396). Black on white alone
  loses to the app by dL on all three graphics (horse, logo, rings; on the
  horse by MS-SSIM too): on high-contrast images the greedy runs past its
  best line count because its working-grid model has no eye blur (subagent
  A). Auto recovers on the horse (16.51) and logo (20.92) by choosing black
  + white thread on a white or light board.
- **Speed:** one solve is 3.5 s (one thread) to 11 s (two threads) at the
  250 px grid on this shared machine; auto tries five set-ups (47 s), or
  27 s choosing at 120 px with almost no loss. Subagent B's 60 px
  predictor would make the choice ~1 s per set-up.

**What the eye sees** (`results/figures/contact_photos.png`,
`contact_held_out.png`): the two-tone pieces carry the photo's large
tones (dark coat, dark bird, light sky) that black on white cannot, and the
cat and Lincoln with white thread under black are much closer to the photo
than anything else. All results on uniformly spaced nails show concentric
moiré rings, most visibly black on white; subagent A traced them to the
uniform spacing and removed most of them by jittering the nails (4.1). One
artefact to know about: with white thread *on top* of a mid-grey board,
long white streaks cross dark areas (the bust's face, the cameraman's
coat). dL tolerates them; MS-SSIM and my eye do not. Leaving that one
preset out of auto costs 0.23 dL (10.85) and gains MS-SSIM (0.755;
`results/e07/tables.md`, last table); I kept dL as the rule (D5) and
record this as a product choice (D12).

![photos](results/figures/contact_photos.png)
![held out](results/figures/contact_held_out.png)

## 4. Physical trade-offs and input suitability (subagent studies)

Two questions ran in parallel as subagent studies, each given the harness,
the baseline numbers and one clear question. Their full reports, with
tables, image grids and rerun commands, are
`results/eA_physical_tradeoffs/REPORT.md` and
`results/eB_input_suitability/REPORT.md`. Both used the single black thread
on white (they started before the two-tone results); I checked their
headline tables against their result files.

### 4.1 Physical trade-offs (subagent A)

*How should thread width, line count, nails, board size and nail layout
be chosen, and can a tool recommend them?*

- **Ink is a property of the image.** For each image, thread width x
  (lines where the greedy stops) is constant within 5 % from 0.1 to 0.8 mm,
  and a 0.3 s pilot solve at 100 px predicts it within 2.7 %. So the thread
  width can be set from the line budget: **width = ink / lines**. At 1000
  lines that rule (0.77 mm on average) reaches dL 13.98 with black on white,
  where 0.2 mm thread gives 29.9.
- Best single width at 4000 lines: 0.3 mm (13.07 vs 13.92 at 0.2 mm).
  Thread of 0.45 mm and thicker looks scratchy close up; the eye and
  MS-SSIM agree on that, dL alone does not.
- **Nails:** 360 instead of 240 on a 600 mm board helps on 11/11 images
  (-0.5 dL); fewer than 240 is clearly worse. The app's min-gap guard has
  no effect under the physical model.
- **Board size** reduces to thread width / diameter when the viewing
  distance scales with the board: scale the thread with the board, and add
  nails on big boards rather than removing them on small ones.
- **Uniform nail spacing causes concentric ring moiré**: every chord
  skipping k nails is tangent to the same circle. Jittering nail positions
  by +-0.25 of the spacing removes about half of it (ring score -49 % on
  4 images; +-0.3 gave -55 % on 9 but allows nail gaps of 2.1 mm) at no
  cost in likeness (the rings are visible in the E07 contact sheets).
- Together (width rule, 360 jittered nails, black on white): -14 % dL at
  3000 lines.

### 4.2 Input suitability (subagent B)

*Can we tell, before a full solve, how well an image will convert, and
which edits make it convert better?*

- **A 60 px solve, re-rendered at 250 px and scored through the eye
  model, predicts the full result within 0.69 L*** (mean, leave one image
  out; Spearman 0.992; within one image's edits 0.94 at worst), in 0.3-0.6
  s. On the held-out portrait: 0.90. Image statistics are fine for a rough
  warning but cannot rank edits of one photo.
- **The rim ceiling.** Every chord crosses the outer ring twice, so with L
  lines of width w the ring at radius r is no lighter than about
  exp(-wL / (pi r)): L* 84 at 2000 lines, 70 at 4000 (black on white).
  No solve broke it; 127 of 303 targets asked for more and missed by 16 L*
  there. A white edge or background is always expensive.
- **Edits:** tone edits (gamma, contrast, brightness, sharpening, auto
  levels) never bring the piece closer to the original photo; a white
  background makes the subject worse (+3.6 L*); a grey background or an
  edge fade toward the tone the rim will have anyway improve the untouched
  subject by about 1 L* (held-out portrait 2.7). Framing should not be
  chosen by dL: the metrics disagree.

These agree with section 3.4 from another side: a toned board already
puts the background and the rim at a tone the threads can reach.

### 4.3 All recommendations together (E09, E10)

E09 asked whether subagent A's thicker-thread rule and the two-tone
set-ups add up (auto set-up, 240 nails, 11 images, dL at 2 m):

| lines | 0.2 mm | 0.3 mm | 0.45 mm | thread m (0.45 mm) |
|---|---|---|---|---|
| 1000 | 17.31 | 15.25 | **13.14** | 485 |
| 2000 | 13.80 | 11.69 | **10.24** | 921 |
| *app, up to 4000 lines (mean 3064), 0.2 mm* | *14.41* | | | *1551* |

They do: **1000 lines of 0.45 mm thread with the automatic set-up beat
the app's default run**, with a third of its stringing and thread, and
2000 lines beat 4000 lines of 0.2 mm in the same set-ups.

E10 then ran **every recommendation together**: the automatic set-up,
thread width for the budget, and 360 nails jittered by +-0.25 of the
spacing (minimum gap 2.74 mm), against the app's defaults:

| | lines | thread m | build h | dL 1 m | dL 2 m | dL 4 m | MS-SSIM 2 m | better than the app (dL / MS-SSIM) |
|---|---|---|---|---|---|---|---|---|
| the app (240 nails, 0.2 mm) | 3064 | 1551 | 3.0 | 16.50 | 14.41 | 12.24 | 0.664 | |
| **quick**: 2000 lines, 0.45 mm | 1873 | 928 | 1.8 | 11.90 | **9.89 (-31 %)** | 8.35 | 0.716 | 11/11, 10/11 |
| **standard**: 3000 lines, 0.30 mm | 2943 | 1462 | 2.9 | 11.48 | **9.71 (-33 %)** | 8.33 | 0.755 | 11/11, 11/11 |
| held-out portrait | | | | | 13.60 -> 7.74 / **7.57 (-44 %)** | | | |

**For the same stringing time and less thread than the app, the error of
the finished piece falls by a third, on every image.** (Build h counts
stringing at 3.5 s per line; the 120 extra nails add ~0.7 h of drilling at
an assumed 20 s per nail.) By eye
(`results/e10/*.jpg`): the held-out portrait reads clearly with the right
tones and no ring moiré, the horse is a solid silhouette where the app's
is grey haze; the cameraman shows the white-on-top streaks again (D12).
The quick build's thicker thread is visibly textured close up (MS-SSIM at
1 m 0.637, against 0.685 for standard and 0.585 for the app): standard is
the better default, quick the option for a short build.

![held-out portrait, quick and standard](results/e10/lincoln.jpg)

## 5. Capability prioritisation

How each candidate capability was weighed (D11): (a) measured effect on
the physical likeness, (b) how many other capabilities it enables,
(c) cost and risk.

| rank | capability | measured | verdict |
|---|---|---|---|
| 1 | physical image model + L* objective | -3.5 % dL alone; prerequisite for the rest | foundation |
| 2 | several thread tones on a toned board, solved jointly | against the app (E07): -19 % (fixed grey board), -26 % (per-image set-up); half the lines for the same likeness | core recommendation |
| 3 | likeness vs build-effort dial | free: every prefix of the solve is a valid piece, and its predicted likeness is known exactly | ship it |
| 4 | score an image / choose the set-up before a full solve | the solver's own predicted error picks the set-up nearly as well as an oracle | ship it (reuses 1-3) |
| 5 | thread width, nails, board size, layout | thread width matched to the line budget: the app's likeness with a third of the lines (E09); 360 jittered nails: -0.5 dL and most ring moiré gone (subagent A) | advice + drilling template, made possible by 1 |
| 6 | speed | 3.5-11 s per solve at 250 px and 240 nails (shared machine) | adequate |
| 7 | slower-for-better search | ~1 % of model error, no physical gain (Benchmark 1, E08) | deprioritised |
| 8 | colour | not measured | next step; the layered model supports it |

## 6. Recommendations

Ordered by value for effort. Gains are E07 means against the app on the
shared test set (dL at 2 m; lower is better). Effort assumes porting the
reviewed Python to the app's JS worker, which the bit-exact baseline port
shows is a direct translation, and checking it against the Python the
same way (`tools/check_baseline.py` style).

### Path 1. Make the app's image model physical (foundation)

- **What:** in the worker, convert the target to linear light; model each
  chord pass as transmission with coverage = thread width / pixel pitch x
  Wu coverage x chord-angle factor; score in L* through a lookup table with
  cached residuals; 250 px working grid; no repeated chords; start nails
  chosen by the solver. `alpha` stops being a setting: it follows from
  thread width and board size.
- **Gain:** -3.3 % dL alone (14.41 -> 13.93 in E07; Benchmark 1's run of
  the same method gave 13.91, -3.5 %), better on 8 of 11. More
  importantly it is what makes paths 2-4 work: the app's own two-tone
  mode is *worse* than its default without it (E06).
- **Effort:** small, 1-2 days (the change is inside `pickBest` /
  `applyEdge` and the cache build). **Risk:** low; results look different
  (darker, as the photo is); the thread width becomes a user input.

### Path 2. Black and white thread on a toned board, solved jointly (the core recommendation)

- **What:** the layered model and joint greedy of `sart/layers.py` (grey
  fast path, ~250 lines): each thread tone is one continuous thread; each
  step lays the best next chord of any thread; the bottom thread is built
  first. The app already has board colour, layers and a layered build guide,
  so the data model and the build guide stay as they are; the
  layer-by-layer solve is replaced by the joint one.
- **Gain:** fixed mid-grey board: -18.5 % (11.74); with the per-image
  choice of path 3: **-26 %** (10.62), better on 10 of 11, held-out
  portrait -36 %. **Half the thread for the same likeness**: 2000 lines of
  two-tone beat 4000 of the app.
- **Effort:** medium, 3-5 days with a cross-check against the Python.
  Solve time is ~2-3x one thread (all threads' moves are scanned each step).
- **Risks:** (1) the builder needs a toned board (paint or card) and a
  second thread; (2) white-on-top streaks across dark areas on some images
  (D12); (3) **the physical model is validated against its own
  high-resolution render, not against a photographed build.** Thread sheen,
  shadows of raised crossings and the real reflectance of the chosen
  threads and board are not modelled. Before shipping, build two small test
  pieces (black on white and two-tone) and compare photographs taken under
  diffuse light with `solver.render`.

### Path 3. The effort dial and the automatic set-up

- **What:** every prefix of the solve is a valid, buildable piece and
  `Plan.curve()` gives its predicted likeness for free, so one solve gives
  the whole likeness-against-lines curve: offer "stop at N lines", a
  suggested stopping point (`Plan.lines_within`), and build-time estimates.
  `choose_setup` picks board tone and thread order per image (on a coarse
  grid to stay fast).
- **Gain:** -26 % against -18.5 % for a fixed two-tone set-up. The
  suggested stopping point saves lines at a small, stated cost: within
  0.5 L* (predicted) of the full plan, two-tone plans need 15 % fewer
  lines on average (24 % within 1 L*); black on white 9 % (13 %).
- **Effort:** small (1-2 days of solver work; any interface is later work).
  **Risk:** low; the predicted curve reads ~3 L* high in absolute terms
  (no eye blur) but ranks correctly (subagent B: Spearman 0.985).

### Path 4. Check the input before solving

From subagent B (section 4.2): a 60 px solve predicts the final likeness
within ~0.7 L* in under a second (validated for black on white; two-tone
needs the same check); the rim ceiling warns about light
edges with no solve at all; an edge fade toward the tone the rim will have
(instead of white) and grey (not white) backgrounds help the subject by
~1 L*. Effort small; it reuses the solver. Do not auto-tune tone or
auto-frame by dL (no gain / metrics disagree).

### Path 5. Material and board advice

From subagent A (section 4.1) and E09/E10: choose the thread width from
the line budget with a 0.3 s pilot solve (width = ink / lines, clamped to
about 0.12-0.5 mm and snapped to stocked thread), use ~360 nails on a 600
mm board, never fewer than 240, and jitter nail positions by +-0.25 of
the spacing (free with a printed drilling template; `Setup(jitter=0.25)`).
Effort small (advice and the drilling template; the solver already takes
widths and layouts). **Gain with paths 2-3 (E10, "standard": 3000 lines
of 0.3 mm on 360 jittered nails): -33 % dL against the app at the same
stringing time and with less thread, better on 11 of 11 images by dL and
MS-SSIM; held-out portrait -44 %.** Cost: ~0.7 h more drilling (assumed
20 s per nail) and, for thicker thread, visible texture close up.

### Not recommended

- More search effort (global, local, or Birsak-style add/remove): ~1 % of
  model error and no physical gain measured (3.2).
- A third thread tone: no gain.
- Tone edits to the input, and framing chosen by dL.
- Keeping the alpha-blend model with only part of the physics fixed: worse
  than the app.

### Next steps worth testing

- Colour: `layers.py` already solves several coloured threads jointly in
  CIELAB (the general path, ~10x slower than grey); not measured here.
- A solver-side treatment of the unreachable rim (subagent B's suggestion)
  instead of an input edit.
- An eye check of white-on-top streaks against real builds, to settle the
  preset list (D12).
- The 60 px predictor inside `choose_setup` for a ~1 s set-up choice.

## 7. Dead ends and negative results

- **Better search** (global greedy + Eulerian routing, swap local search,
  path-preserving local search): ~1 % of model error, no physical gain
  (3.2).
- **Fixing only half of the app's model** (real thread width without
  linear light, or the reverse): much worse than the app (3.1).
- **Scoring in linear light**: worse than the app; L* is needed.
- **Working grids finer than 250 px**: no gain at 2 m, 2.5-10x slower (E03).
- **A third, mid-grey thread**: the greedy gives it almost no lines; no
  gain over black + white (E05).
- **The app's own layered mode** for two-tone: worse than its default (E06).
- **First board-tone pass (E04)**: spoilt by a solver bug (a layer with no
  improving move from its start nail was switched off for good); found
  because one layer got zero lines; fixed, rerun as E05.
- **Thin thread** (<= 0.15 mm) on 240 nails, **fewer than 240 nails**,
  **edge-adaptive nail spacing**, and an image-only formula for the ink
  (subagent A).
- **Tone edits** to the input, a **white background**, and framing chosen
  by dL (subagent B); image statistics as an edit ranker.
- A **1000-line prefix** as a predictor of the full result (subagent B).

## 8. Reproduce

All commands from `solver-research/`, Python 3.11+, `pip install -r
requirements.txt`; Node 18+ only for the baseline check. With several
processes, set `NUMBA_NUM_THREADS=1`.

```
python tools/check_baseline.py --variants              # port == JS worker: 55 runs identical
python experiments/e01_physics_validation.py           # overlap models vs the occlusion render
python experiments/e02_metric_vs_eye.py                # metric-vs-eye grids (results/e02/)
python -m sart.bench baseline baseline_a167 g_app_model g_phys_alpha g_len g_lin_target \
    g_lstar greedy_phys global_route global_ls_route --jobs 4      # Benchmark 1 (3.1-3.2)
python experiments/e03_working_resolution.py           # working grid
python experiments/e05_tones_sweep.py --jobs 2         # board and thread tones (3.4)
python experiments/e06_app_two_tone.py                 # the app's own two-tone mode (needs E05)
python experiments/e07_final.py --jobs 2               # final comparison (3.5)
python experiments/e08_search_headroom.py              # search headroom (3.2)
python experiments/e09_width_and_tones.py --jobs 2     # thread width x two-tone (4.3)
python experiments/e10_recommended.py --jobs 2         # everything together (4.3)
python experiments/figures.py                          # figures and E07 tables from saved results
python -m sart.solver photo.jpg --setup auto --out out/   # use the solver
```

Subagent studies: the "Reproduce" sections of their reports. Machine:
4 shared cores; full reruns take a few hours in total, E07 about 30 min.
