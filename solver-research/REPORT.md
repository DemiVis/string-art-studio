# Rethinking the string-art solver: report

Short version: `SUMMARY.md`. Running notes, dead ends included:
`RESEARCH_LOG.md`. Every judgement call: `DECISIONS.md`. Commands to
rerun everything: the last section.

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

A dL of 10 is a typical mean lightness error of 10 L* units after the eye's
blur: clearly a portrait, clearly not a photo. Differences of ~0.5 are
visible side by side; 2 is obvious.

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
| path-preserving local search | ~0 change | 22 s on one image |
| continuous relaxation (lower bound) | at most 4-8 % below the greedy's *model error* | |

The relaxation is a lower bound on what any search could reach in this
model, so a better search (slower solving for more quality, or exploring
the solution space) is capped at a few tenths of dL. This reversed my prior
and moved effort to the model and the materials. Birsak et al. (2018) spend
2-4 hours per image on greedy add/remove search; the bound says that buys
little here. (`RESEARCH_LOG.md`, D10.)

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
`results/figures/contact_*.png`.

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
- Where it loses: the rings test pattern (23.63 vs the app's 23.18). On the
  silhouette and the logo, black on white alone loses to the app by dL (it
  wins by MS-SSIM), and auto recovers by choosing a black + white thread on
  a white or light board.
- **Speed:** one solve is 3.5 s (one thread) to 11 s (two threads) at the
  250 px grid on this shared machine; auto tries five set-ups (47 s), or
  27 s choosing at 120 px with almost no loss. Subagent B's 60 px
  predictor would make the choice ~1 s per set-up.

**What the eye sees** (`results/figures/contact_photos.png`,
`contact_held_out.png`): the two-tone pieces carry the photo's large
tones (dark coat, dark bird, light sky) that black on white cannot, and the
cat and Lincoln with white thread under black are much closer to the photo
than anything else. Black-on-white results (app and new) show concentric
moiré rings in the centre that the toned set-ups mostly avoid. One
artefact to know about: with white thread *on top* of a mid-grey board,
long white streaks cross dark areas (the bust's face, the cameraman's
coat). dL tolerates them; MS-SSIM and my eye do not. Leaving that one
preset out of auto costs 0.23 dL (10.85) and gains MS-SSIM (0.755); I kept
dL as the rule (D5) and record this as a product choice (D12).

![photos](results/figures/contact_photos.png)
![held out](results/figures/contact_held_out.png)

## 4. Physical trade-offs and input suitability (subagent studies)

SUBAGENTS_PLACEHOLDER

## 5. Capability prioritisation

How each candidate capability was weighed (D11): (a) measured effect on
the physical likeness, (b) how many other capabilities it enables,
(c) cost and risk.

| rank | capability | measured | verdict |
|---|---|---|---|
| 1 | physical image model + L* objective | -3.5 % dL alone; prerequisite for the rest | foundation |
| 2 | several thread tones on a toned board, solved jointly | -14 % (fixed grey board) to -23 % (per-image set-up), half the lines for the same likeness | core recommendation |
| 3 | likeness vs build-effort dial | free: every prefix of the solve is a valid piece, and its predicted likeness is known exactly | ship it |
| 4 | score an image / choose the set-up before a full solve | the solver's own predicted error picks the set-up nearly as well as an oracle | ship it (reuses 1-3) |
| 5 | thread width, nails, board size, layout | subagent A | advice, made possible by 1 |
| 6 | speed | 2-8 s per solve at 250 px | adequate |
| 7 | slower-for-better search | capped at a few tenths of dL by the relaxation bound | deprioritised |
| 8 | colour | not measured | next step; the layered model supports it |

## 6. Recommendations

RECS_PLACEHOLDER

## 7. Dead ends and negative results

- **Better search** (global greedy + Eulerian routing, swap local search,
  path-preserving local search): ~0 gain; the relaxation bound explains
  why (3.2).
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
- DEADENDS_PLACEHOLDER

## 8. Reproduce

All commands from `solver-research/`, Python 3.11+, `pip install -r
requirements.txt`; Node 18+ only for the baseline check. With several
processes, set `NUMBA_NUM_THREADS=1`.

REPRO_PLACEHOLDER
