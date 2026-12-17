# String art from first principles: every approach, what it gave, and where it leads

This is the long report on everything tried, one approach at a time. Each
approach opens with a short summary, then its key numbers and pictures.
Parts 1 and 2 are the solver and the physical piece. Part 3 shows how the
winners fit together, the trade-offs, and the recommended direction.
`SUMMARY.md` is the five-minute version. `REPORT.md` covers the first
phase (physical model, materials) in more depth. `RESEARCH_LOG.md` has
every step, dead ends included.

## The answer

**The way to a better likeness is to optimise what the eye sees on the
real piece, not to search harder.** Every search family we built (beam
search, lookahead, simulated annealing, global relaxations, integer
programming, defect correction, ruin-and-recreate) either tied the plain
greedy or made the physical piece worse. Optimising the solver's own model
harder makes the real piece drift away from it: a winner's curse on the
model's errors.

The one solver change that won everywhere keeps the greedy search and
changes what it scores. Each candidate chord is judged by how much it
lowers the *eye-blurred* lightness error of the *real* piece. The real
piece means opaque thread of the true width, rendered at 0.1 mm. The
solve then stops where the real piece looked best. This "eye engine" wins
on black on white (-0.17 dL, 10/11 images), on two-tone (-0.55, 11/11),
and most in the recommended build (-0.68, 9/11).

**The materials still give the biggest gains**:
- black and white thread on a toned board, chosen per image;
- thread width matched to the line budget;
- 360 jittered nails.

Together with the eye engine, they cut the perceived error of the finished
piece by **38 % against the app**, better on 11/11 images, at the app's
build time (dL 14.41 → 8.92). On the held-out portrait the cut is **48 %**
(13.60 → 7.12). These are the numbers through the public API with its
defaults. The bake-off's run of the same pipeline gave 9.02 and 7.20,
with the eye gradient refreshed every 4 chords instead of every chord.

![The app today against the recommended build with the eye engine](results/report/fig_hero.jpg)

*Photo (seen at 2 m), the app today, and the standard build with the eye
engine. Lincoln and cat (white thread under black on mid grey) are much
closer to the photo. Bust and cameraman show the recommended build's main
visible flaw: where the set-up puts white thread on top, long white
chords streak across dark areas. dL penalises these less than the eye
does (Part 3).*

## How everything was measured

A result is a list of nail sequences, one per thread. It is scored by
simulating the finished piece:
- opaque thread of the real width, drawn at 0.1 mm;
- light mixed in linear light;
- the piece seen through a standard eye model (Nasanen contrast
  sensitivity) at 2 m, also at 1 m and 4 m;
- the result compared with the photo, seen the same way, in CIE L*.

**dL** is the RMSE of perceived L* (0-100; lower is better). It was
checked by eye against alternatives and chosen as the headline metric;
MS-SSIM is secondary. The test set is 11 images: portraits, animals, a
silhouette, a logo, fine detail, flat and low-contrast tones. A
public-domain portrait (lincoln) was held out until the end.

The baseline is the app's worker ported nail for nail; it is identical to
the real worker on 55 of 55 runs. All solver families ran on one shared
harness with the same images, budgets (1000 / 2000 / 4000 lines) and
scorer (`experiments/bakeoff/common.py`).

One property of the problem matters for every approach. The solver works
on a 250 px grid (2.4 mm pixels), where a 0.2 mm thread is a fractional
coverage. That **per-pixel model** is unbiased on average, but its
coverage scatters by sd 0.03-0.04 against the real occluding thread (E11).
In dark areas that is several L*.

## The big picture

Mean dL at 2 m over the 11 test images (lower is better):

| configuration | dL | vs app |
|---|---|---|
| the app today (240 nails, 0.2 mm, 4000 lines) | 14.41 | |
| physical model + L* objective, black on white | 13.93 | -3 % |
| + stop where the real piece is best | 13.63 | -5 % |
| + eye engine, black on white | 13.47 | -7 % |
| black + white thread on mid grey, greedy | 11.74 | -19 % |
| + eye engine | 11.18 | -22 % |
| set-up chosen per image (5 presets) | 10.62 | -26 % |
| standard build (3000 lines of 0.3 mm, 360 jittered nails, auto set-up), greedy + stop | 9.70 | -33 % |
| standard build, eye engine (bake-off settings) | 9.02 | -37 % |
| **standard build, eye engine (sart defaults: gradient every chord)** | **8.92** | **-38 %** |

---

# Part 1. The solver: how chords are chosen

Every solver here produces one continuous path per thread through rim
nails. Nails must be at least 8 apart, and no chord repeats on a thread.
The differences are in *what each chord is scored by* and *how the
sequence is searched*.

## 1.1 The app's greedy (baseline)

The app lays one chord at a time. From the current nail it picks the chord
that most lowers its own error, then moves on. Its image model has two
defaults that cancel each other:
- its blend strength implies thinner thread than the board really gets;
- it treats sRGB values as thread coverage.

The port is exact, so every comparison is against the real app.

**Numbers:** dL 30.09 / 21.62 / 14.41 at 1000 / 2000 / 4000 lines.

## 1.2 A physical model and an L* objective (Benchmark 1, E01-E03)

We replaced the app's model:
- thread is real-width coverage, and transmission multiplies where chords
  overlap;
- chord angle is corrected for;
- light is mixed in linear light;
- error is scored in CIE L*.

The search stays the same greedy. Fixing only one of the two cancelling
defaults makes things worse; fixing both is better. The working grid can
stay at 250 px: finer grids buy nothing at viewing distance.

**Numbers:** 13.93 at 4000 lines (-3 %), MS-SSIM 0.664 → 0.681. This model
is the foundation for every later step.

## 1.3 Searching the model harder (E08, Benchmark 1)

We tried three kinds of stronger search on the model:
- **global greedy + Eulerian routing:** choose the best chord *set*, then
  route it into threads;
- **swap and path local search:** improve an existing path;
- **continuous relaxation:** solve for fractional chord weights.

The first two lower the solver's own error by 0.9 % and 0.1 % on average,
and the physical likeness not at all. The relaxation finds 0.2-7.5 % lower
model error on 9 of 11 images. It is *not* a bound, because the problem is
non-convex and integer search beat it twice. Its large gaps come from
fractional chords that whole threads cannot draw. This was the first hint
that the model, not the search, is the limit.

## 1.4 Stop where the real piece is best (E11)

**Approach.** The greedy keeps laying chords as long as its *model* says
they help. We rendered the real piece every 100 chords and looked at it
through the eye model. Left to run until no chord helps its model (E11,
`results/e11/`), the greedy went past the best real piece on 9 of 11
images: by 0.51 dL on average at its own stop (1.93 on rings). The model
said the piece was still improving. The model's coverage errors pile up in
dark areas, and the greedy chases them.

The fix is free. Keep the solve order, and cut the plan where the real
piece, seen by the eye model, is best. The checkpoint with the lowest
eye-model error is the physically best one on every image.

**Numbers:** 13.93 → 13.63 at 4000 lines black on white; 5 of 11 images
are cut early at this budget. It makes no difference on two-tone, where
the real piece is still improving at 4000. The stop costs a replay of the
solve on the real piece, which about doubles the greedy's time.

## 1.5 Family A: perceptual greedy, as in halftoning

**Approach.** Direct binary search in halftoning optimises the
eye-blurred error, not the per-pixel error. Family A did the same: chord
gain from the exact gradient of the blurred error (two FFTs), refreshed
every few chords, plus a curvature term. The state was still the model.

**Result: barely better.** 13.54 at 4000 lines, against 13.63 for greedy +
stop (better on 9 of 11 images at 4000 lines; 11 of 11 at 1000). It is 20-50× slower and has lower
MS-SSIM. The objective was right, but on the model's state it gained
little.

## 1.6 Family B: simulated annealing

**Approach.** An annealer on the continuous thread, with these moves:
relocate, insert or delete a nail; reverse a segment; extend or trim the
ends. The objective was the eye-blurred error, optionally corrected by
the real render. It ran about 8000 proposals per second and started from
the greedy.

**Result: worse, and more search made it worse.** 14.66 at 4000 lines,
against 13.63, worst on coins (+3.1), astronaut (+2.0) and horse (+1.9). The annealer lowers the error it
optimises while the physical piece drifts. This is the clearest case of
the winner's curse: optimise a model with errors hard enough, and you are
optimising the errors.

## 1.7 Family C: beam search and lookahead

**Approach.** Is the greedy's one-step myopia costly? Family C tested:
- k-step lookahead (depth 2-3, widths 4-30);
- beam search, with beams of 4-16;
- beam search re-ranked by the eye-blurred error.

**Result: a tie.** Model error moved by at most 0.03 %, and physical dL by
at most 0.02 on any image. At every step many chords are within a hair of
the best, so search only reshuffles near-equivalent options.

![Every solver family on the same image: they look alike](results/report/fig_families.jpg)

## 1.8 Family D: global formulations

**Approach.** Solve for all chords at once: chord weights under the
real transmission model (T = exp(-density)), with the eye-blurred error
back-propagated, then:
- rounding or relax-and-fix;
- matching pursuit (OMP);
- tomographic least squares;
- a defect-corrected relaxation;
- a linearised integer program (HiGHS).

**Result: a tie at best.** The best variant, the defect-corrected
relaxation, gives 13.57 at 4000 lines (better on 6 of 11 images), at
about 50 s per solve against 2 s for the greedy. Plain relax-and-round and tomography are worse. The
integer program was tractable at a coarse size, but its linearised model
is physically poor: 21.95 against 21.30 at 2000 lines.

## 1.9 Family F: correct the model (main session)

**Approach.** If the model's errors are the problem, fix the model:
- exact in-pixel thread length (Siddon ray tracing) instead of
  anti-aliased lines, which cuts the coverage scatter by about a quarter;
- a closed loop that re-anchors the model to the real render every few
  hundred chords.

**Result: a tie** (within ±0.05 dL on the dev images). The per-pixel
objective still ignores the eye's blur, so making its inputs exact does
not change which chords win.

## 1.10 Family E: the eye engine (the winner)

**Approach.** Combine the two things that each did a little:
- *the state is the real piece*: each chord is rendered as opaque thread
  at 0.1 mm and read back onto the working grid (exactly, for the pixels
  it touched);
- *the score is the eye-blurred error*: a chord's gain is
  −Σ g·dR − h·Σ s·dR², with g the gradient of the blurred L* error
  (refreshed every 4 chords) and dR the chord's change in reflectance on
  the real state.

The search is the same joint greedy over all threads. The plan is cut at
the real-piece stop.

**Result: the only solver change that wins on every set-up.**

| set-up | budget | greedy (+ stop) | eye engine | images better |
|---|---|---|---|---|
| black on white | 4000 | 13.63 | **13.47** | 10/11 |
| two-tone (black + white on grey) | 4000 | 11.73 | **11.18** | 11/11 |
| two-tone | 2000 | 14.97 | **14.60** | 11/11 |
| standard build (0.3 mm, 360 nails, auto set-up) | 3000 | 9.70 | **9.02** | 9/11 |
| held-out portrait, standard build | 3000 | 7.57 | **7.20** | |

The gain grows with thread width and overlap, which is where the per-pixel
model is weakest. In the bake-off its cost was time: about 2-3 minutes
for 3000-4000 lines on one core, against seconds for the greedy. A cheaper
gradient refresh has since brought that to about 35 s for 3000 lines, with
better pieces (Part 3). Memory is one float32 buffer
per thread at 0.1 mm (144 MB on a 600 mm board). It does not fix the white
streaks of white-on-top two-tone. MS-SSIM was flat with the bake-off's
settings and is higher with the current defaults (0.749 → 0.762 in the
standard build).

![Two-tone: greedy against the eye engine](results/report/fig_twotone.jpg)

## 1.11 Ruin-and-recreate and local search on the real piece (W4)

**Approach.** Start from the eye engine's result and keep searching, but
accept a change only if the *real rendered piece* gets better through the
eye. Accepting changes this way avoids annealing's winner's curse. Two
neighbourhoods were tried:
- classic ruin-and-recreate: rip out 8-300 consecutive chords and regrow
  them greedily;
- replacing a single nail: its two chords are swapped for the best of a
  few candidates.

The real piece is kept in a form where an opaque chord can be removed
exactly.

**Result: a small, consistent gain, and only from the smallest move.**
Segment ruin-and-recreate found nothing: regrowing with the same greedy
rebuilds nearly the same stretch. Nail replacement, verified on the real
piece, improved every image, but only a little:

| set-up | lines | eye engine | + 100 s of search | better |
|---|---|---|---|---|
| two-tone | 2000 | 14.60 | 14.55 | 11/11 |
| two-tone | 4000 | 11.18 | 11.12 | 11/11 |
| black on white | 2000 | 21.17 | 21.10 | 11/11 |

With 4-5 minutes the gain reaches up to -0.15 on the best images. The
pieces are indistinguishable by eye. This is the only search in the
whole study that helped, and it helped only because it was judged on
the real piece.

## 1.12 An outside method: possiblywrong (2022)

**Approach.** A blog post the user found
(possiblywrong.wordpress.com/2022/01/22/string-art) builds one continuous
thread greedily. It upscales each image pixel to a 16 × 16 block of
opaque thread pixels. Each next chord is the one with the best *average*
improvement over the blocks it changes, and the solve stops when that
average turns negative. Pins are staggered against moiré.

**What it adds.** Most of it matches what this study arrived at
independently:
- opaque thread at high resolution, box-averaged (the real piece);
- jittered nails;
- colour by layering.

Two choices differ:
- **Intensity scale.** It scores linear intensity, and found a perceptual
  colour distance made little difference. Here L* and the eye blur did
  matter (1.2, 1.10).
- **Average instead of total improvement.** This was new, so it was
  tested in the eye engine (standard build, 6 images, one run each). It
  is worse on 5 of 6, though only slightly (mean dL 7.91 → 8.00), and
  uses 3 % less thread. With a fixed line budget the total looks the
  better score. The average's natural use, stopping when nothing helps
  any more, was not tested.

Not adopted.

## What the solver results mean

The greedy's search is not the bottleneck. It sits on a broad plateau
where many chords are nearly equal, so beam search, lookahead and global
formulations find nothing. Searching further, with every move checked on
the real piece, finds a little (W4), as does refreshing the eye
gradient after every chord instead of every fourth (-0.15 dL, Part 3).
Both are "slower for slightly better" settings. What limits likeness is the gap between what
the solver scores and what the eye sees on the real piece. Searching the
model harder widens that gap (annealing). Scoring the real piece through
the eye closes it (the eye engine). Further solver gains are most likely
from better *objectives* (local contrast, edges, streaks), not better
*search*.

---

# Part 2. The piece: materials and geometry

## 2.1 Black and white thread on a toned board (E05-E07)

**Approach.** One black thread on white can only darken. Its best
possible result plateaus at dL ~13 whatever the line count or thread
width. A mid-grey board gives the mean tone for free; black thread
darkens and white thread lightens. Each tone is its own continuous
thread, solved jointly by one greedy that lays the best next chord of
either thread.

The app cannot get this with its current model, even given the same
materials and its best line split: it gets 15.3, worse.

**Result: the largest single gain.** 11.74 (-19 %) on a fixed mid-grey
board. White thread laid over dark areas leaves visible white streaks,
which dL tolerates and the eye does not. This is a product choice to check
on a real build.

## 2.2 Choosing the board and thread order per image (E05, E07, subagent B)

**Approach.** The solver's own predicted error ranks set-ups per image
the way the physical simulation does. So five presets can be ranked by
solving each one on a coarse grid: black on white, black + white on mid
grey in either order, on light grey, on white. A 60 px solve predicts the
final likeness to within about 0.7 L* in under a second.

**Result:** 10.62 (-26 %), better than the app on 10/11 images; the
held-out portrait goes from 13.60 to 8.64. It is cheap, and it doubles as
an input score: images that will make poor string art can be flagged
before a full solve.

## 2.3 Thread width against line count (subagent A, E09)

**Approach.** The "ink" an image needs, thread width × lines, is a
property of the image. Thicker thread therefore needs proportionally
fewer lines for the same likeness.

**Result:** with 0.45 mm thread and the automatic set-up, 1000 lines (a
third of the app's stringing time) already beat the app's default 4000
lines: 13.14 against 14.41. Thicker thread looks textured close up, so
width is a likeness-at-distance against close-up-finish trade-off.

## 2.4 More nails, jittered (subagent A, E10)

**Approach.** Uniformly spaced rim nails cause concentric ring moiré: a
bullseye in the middle of every black-on-white piece. Moving each nail by
a random ±0.25 of the spacing breaks the pattern, and 360 nails give finer
angles than 240.

**Result:** about half the ring moiré is removed, and 360 nails beat 240
on every image. Combined with the auto set-up and the thread-width rule,
this is the **standard build**: 3000 lines of 0.3 mm thread, 9.70 with the
greedy (-33 %), 8.92 with the eye engine (-38 %). It costs about 0.7 h
more drilling.

## 2.5 Interior nails (W1)

**Approach.** Add nails inside the board (rings, a grid, or nails at dark
spots of the image), so short chords can place thread locally. Every
chord must clear every other nail by 1.2 mm, and chords to interior nails
are at least 40 mm long.

**Result: a clear gain for two-tone, not for black on white.**
- Two-tone, rim 240 + two rings of 72 and 36, eye engine, 4000 lines:
  11.18 → **10.51**, better on 9/11 images.
- The held-out portrait goes from 11.44 to **8.30**, the largest single
  improvement on it in the whole study.
- Black on white: interior nails block about 100 rim chords each. Against
  the same greedy on the rim alone, some photographs get worse (cat +0.8,
  coins +1.3, lincoln +1.0). The silhouette, logo and flat images gain
  the most (-1.3 to -7.0); astronaut, cameraman and bust gain a little
  (-0.25 to -0.8).
- A new artefact: zig-zags between neighbouring ring nails read as
  scalloped teeth at 1 m.

![Interior nails on two-tone: rim only against rim + two rings](results/report/fig_interior.jpg)

## 2.6 Mixed thread widths (W2)

**Approach.** Two ideas, both solved jointly by the eye engine with one
real-piece width per thread:
- a thick and a thin thread of the same tone, so the thick one gives tone
  and the thin one detail;
- in two-tone, different widths for the black and the white thread.

**Result: no gain on black on white; a small one in two-tone.**
- **Same-tone pair:** never beats the best single width. At 4000 lines,
  0.3 mm gives 12.42 and 0.3 + 0.15 gives 12.43. At 2000, 0.6 mm gives
  12.99 and 0.6 + 0.2 gives 12.98. The solver lays thick chords first and
  barely uses the thin thread. Forcing a half-and-half split is much
  worse.
- **Two-tone, 4000 lines:** 0.45 mm black with 0.3 mm white gives 10.23,
  against 10.41 for 0.3 / 0.3 and 11.18 for 0.2 / 0.2. Almost all of the
  gain is overall thickness, not the mix.

By eye, at 1 m:
- 0.2 mm is smoothest but greyer in the shadows;
- 0.3 mm is crisper;
- 0.45 mm shows single strokes.

The same study shows how much the line budget and width matter even
for black on white: 0.3 mm with the eye engine reaches 12.42 at 4000
lines on the app's 240 nails, against 13.47 at 0.2 mm.

![Thread widths at 1 m](results/report/fig_widths.jpg)

## 2.7 Colour thread (W3)

**Approach.** The layered model works in CIELAB with any number of
coloured threads. Board and palette were the variables:
- CMY + black on white;
- white + CMY + black on grey;
- white + RGB + black on grey;
- a per-image palette from k-means in Lab, snapped to a thread catalogue.

The app's colour mode was ported and checked identical to the real worker.

**Result:** on a mid-grey board with white, black and 3-4 hues, colour
error dE is **20.6 against 32.3** for the best app variant (-36 %). The
app's colour pieces are muddy; ours are recognisably coloured. Colour
costs lightness, though: dL is 13-15 against 8.3 for grey two-tone with
the same lines. So colour is a product option for colour fidelity, not a
better grey piece.

By eye, CMY + black on white (our solve) reads cleaner and more natural
on the cat and the coffee cup than the grey-board palettes. dE prefers
the grey board because it is more saturated, but it is also muddier on
fur. Which looks better is a judgement to make on real builds. The eye
engine has not been ported to colour yet.

![Colour: the app's colour mode against the joint solve on grey](results/report/fig_colour.jpg)

## 2.8 Input scoring and edits (subagent B)

**Approach.** Before solving, score how well an image will work, and
suggest edits: contrast, tone curve, background, framing. A coarse solve
is the predictor.

**Result:**
- the 60 px predictor is accurate (about 0.7 L*);
- a rim warning helps when the subject touches the edge;
- a grey edge fade gains about 1 L* on the subject where it applies;
- automatic tone edits and framing by dL did not help.

---

# Part 3. How it comes together

## The pipeline

1. **Score and choose the set-up** (fast engine, 120 px, about 5-10 s):
   rank board tone and thread order for this image. The predicted error
   doubles as an input score.
2. **Solve with the eye engine** at 250 px on the chosen set-up and build:
   the joint greedy over the threads, each chord judged by the eye-blurred
   error of the real piece (about 35 s for 3000 lines).
3. **Stop where the real piece is best**, recorded every 100 lines.
4. **Hand over the plan.** Each thread's nail sequence and the nail angles
   for drilling. Every prefix is a valid piece with a predicted likeness:
   the effort dial.

`python -m sart.solver photo.jpg` runs exactly this.

![The recommended build: greedy with stop against the eye engine](results/report/fig_build.jpg)

## The engine's settings: speed, memory, and slower-for-better

The eye engine has a few settings. Each was changed alone in the
standard build (5 images, 3000 lines; `experiments/x_engine_knobs.py`,
`results/engine/knobs.md`):

| setting | dL 2 m | MS-SSIM | time (idle machine, cat) | peak memory |
|---|---|---|---|---|
| bake-off: gradient every 4 chords | 8.03 | 0.766 | 29 s | 633 MB |
| gradient every 16 chords | 8.35 | 0.741 | | |
| **gradient every chord, float32 FFTs (now the default)** | **7.87** | **0.778** | 34 s | 632 MB |
| gradient every chord, float64 FFTs | 7.87 | 0.778 | 69 s | |
| real piece at 0.15 mm instead of 0.1 mm | 8.01 | 0.766 | | 481 MB |
| 200 px working grid instead of 250 | 8.05 | 0.764 | ~25 % faster | 597 MB |
| model's own coverage as the state (real piece only at checkpoints) | 8.11 | 0.762 | | |
| the greedy + real-piece stop, for reference | 8.52 | 0.769 | 17 s | 632 MB |

What the table shows:
- **How often the eye gradient is refreshed is a real quality dial.**
  Every chord beats every fourth on all 5 images. With float32 FFTs it
  costs only 1.2× the time and gives the same pieces as float64, so it is
  now the default.
- **Full set, through the public API:** 9.02 → 8.92, MS-SSIM 0.749 →
  0.762. It is better on 7/11 images, worse on 3 (bust +0.15, eagle
  +0.21, logo +0.02) and tied on 1 (rings).
- **Memory can be cut without losing likeness.** A 0.15 mm real piece
  (for 0.3 mm thread) and a 200 px grid both keep it. Most of the peak
  memory is the chord cache (360 nails × 250 px), not the real piece.
- **A lighter variant for a browser:** the eye objective on the model's
  own coverage, with the real piece rendered only at checkpoints for the
  stop. It keeps about 84 % of the bake-off engine's gain over the greedy
  (63 % of the current default's).
- **Caveat:** the study's 5 images include the held-out portrait. The
  headline held-out number comes from the separate API run.
- **For more quality with more time:** nail-by-nail search on the real
  piece (W4) adds about 0.05-0.07 for 100 s more.

## Trade-offs

| choice | likeness (dL, 11 images) | cost | risk |
|---|---|---|---|
| eye engine instead of the greedy | -0.2 (black on white) to -0.8 (standard build) | ~35 s for 3000 lines instead of ~17 s; 144 MB per thread | low: same search, validated on 12 images |
| toned board + white thread (two-tone) | -19 % to -26 % | a painted board and a second spool | white streaks over dark areas; model not yet checked against a photographed build |
| standard build: 0.3 mm thread, 3000 lines, 360 jittered nails | -33 % (greedy), -38 % (eye engine) | same stringing time as the app, ~0.7 h more drilling | thicker thread is slightly textured at 1 m |
| quick build: 0.45 mm, 2000 lines | -31 % | 1.8 h stringing instead of 3.0 h | visibly textured close up |
| interior nails (two-tone only) | a further -0.67 | +45 % holes, drilled to < 1 mm; ~9 wraps per inner nail | scalloped teeth at 1 m |
| thicker black than white in two-tone (0.45 / 0.3 mm) | a further -0.2 | two spools of different widths | small, within noise on the held-out portrait |
| colour thread | dE -36 % against the app's colour mode | 4-5 spools; ~3× solve time | worse lightness than grey two-tone |
| more search on the model (beam, annealing, global) | 0 or worse | 10-50× solve time | optimises model errors |
| local search verified on the real piece (W4) | a further -0.05 to -0.07 | +100 s per solve | none seen; invisible by eye |

## The right direction

1. **Make the eye engine the solver** (done in `sart/`). It wins on every
   set-up, the search is unchanged, and it gives an honest predicted
   likeness for every prefix.
2. **Ship the materials changes with it:** two-tone on a toned board,
   set-up chosen per image, and the thread width matched to the line
   budget, with 360 jittered nails as the standard board.
3. **Validate against a real build before trusting the last few
   percent.** Every number here is from a simulation. It has been checked
   against its own high-resolution render and an eye model, never against
   a photograph of a finished piece. Two small test pieces would settle
   the white-streak question and the eye engine's real gain.
4. **Spend future solver effort on objectives, not search:** streak-aware
   and edge-aware error, the eye engine in colour, a minimum chord length
   for interior nails.

## Implementation status

- `sart/closedloop.py` is the eye engine. `sart/solver.solve` uses it by
  default (`engine='eye'`, `stop=True`); `engine='model'` is the fast
  greedy. The eye gradient is refreshed after every chord with float32
  FFTs (about 35 s for 3000 lines in the standard build on one core).
- Through the public API alone (`experiments/x_api_final.py`), the
  standard build gets 8.92 against the app's 14.41: better on 11/11
  images, and 7.12 on the held-out portrait.
- `BUILDS` holds the standard, quick and app boards, and the CLI builds
  the recommended piece by default.
- Run with the bake-off's settings, it reproduces the bake-off's paths
  exactly on 5 of 6 full-size check runs: all 3 two-tone and 2 of 3 black
  on white. The sixth (black-on-white cat) differs by 0.003 dL
  (`results/engine/check_4000.json`).
- `js/eyeengine.mjs` is a dependency-free JavaScript port of the eye
  engine, for Node and a browser Web Worker.
  - Against the Python, on five cases (80-250 px, 120-360 nails, 1-3
    threads, up to 3000 lines), it gives the same paths and the same
    physical score.
  - With the bake-off's settings it takes about 1.2× Python's time and less
    memory.
  - Refreshing the gradient after every chord is 2.5× slower in plain JS,
    which has no float32 FFT. A browser version would want a WASM FFT, or
    the lighter settings in the table above.
  - Not yet built for the app: image loading, the set-up chooser and a
    worker wrapper (`js/README.md`).
- `tests/` checks:
  - the incremental real-piece state against a full render;
  - the gradient against finite differences;
  - the stop and cut;
  - that the fast engine is unchanged.

# Part 4. Making pieces with an old 3D printer

**Verdict: feasible for pieces about the size of the bed** (≈ 200 mm on a
220-235 mm bed). The hardware changes are modest. The real gain is
repeatable, unattended runs, not speed: an old printer takes about as long
as a person. The hard parts are thread tension, making every wrap hook its
pin, and drilling an accurate pin board; the motion and the software are
the easy parts.

**Small pieces are a real test.** In the physical model, a piece scaled
down by 3 (200 mm board, 0.1 mm thread, the same 360 nails and 3000
lines), seen from a third of the distance (0.67 m), is the same picture
as the full-size one: cat scores 3.82 against 3.87. So a printer could try
many designs quickly. It would also give the photographs of real pieces
that this study still lacks, to check the simulation against.

Others have built string-art machines from 3D-printer or CNC parts:
- Paul MH's machine runs on an Arduino Mega with a RAMPS 1.4 printer
  board.
- Laarco's Autograph uses an Arduino Mega with a printer shield, and
  raises its head as the piece grows.
- Barton Dring's machine rotates the board and needs no Z axis, because
  its nails are angled.

None documents a converted printer end to end.

**What to change:**
1. **Toolhead.** Replace the hotend with a thread eyelet: a short,
   polished tube pointing down, such as an 18 G blunt dispensing needle
   (1.27 mm across). Its tip must be narrower than twice the clearance it
   keeps from the pins. It is lighter than a hotend.
2. **Thread path:**
   - a spool with a light brake;
   - a disc tensioner, as on a sewing machine;
   - a spring "dancer" arm, which takes up and pays out slack as the
     eyelet's distance to the last pin changes;
   - a PTFE tube to the eyelet.

   For 0.1 mm thread (breaking load about 2-5 N) aim for a steady 0.1-0.3
   N: enough to keep chords straight, little enough not to bend pins that
   carry 20-odd wraps.
3. **Board and pins.**
   - A 200 mm board with pin holes at the plan's angles, leaning outward
   by about 15°.
   - An FDM printer cannot print 1 mm holes at that pitch and angle
     accurately. Drill them through a printed jig instead, or have the
     board laser-cut or CNC-drilled.
   - Steel pins, 0.8-1.0 mm thick, standing 10 mm proud. Nails with heads
     are safer still, because a lean only makes the thread slide down if
     the thread-on-pin friction is below tan(15°) ≈ 0.27, and thread on
     steel is about 0.15-0.3.
   - Use 240 pins, not 360. With jitter the gaps are uneven: at 360 pins
     of 0.8 mm the narrowest is about 0.1 mm, one thread width. At 240
     pins of 1.0 mm the mean gap is 1.6 mm and the narrowest 0.37 mm.
     The likeness cost is small (cat 4.15 against 3.82).
   - Less jitter for printer builds (about 0.15) would widen the narrowest
     gap to about 0.8 mm, at some cost in moiré.
   - A grey surface for two-tone.
4. **Firmware.** Stock Marlin, G1 moves only.
   - Leave the hotend thermistor connected (or configure a dummy sensor,
     `TEMP_SENSOR_0 998`) and never heat, so the thermal checks stay
     quiet.
   - Do not home Z with the board in place: home X and Y, touch the
     eyelet tip to the board, and send `G92 Z0`.
   - M0 only waits on printers with a screen or host support. The tool
     can write one file per thread instead.
5. **Software.** `tools/plan_to_gcode.py` (new) turns a plan into G-code.
   For each chord the eyelet:
   - travels above the pin tops to a drop point outside the pin circle, on
     the line from the previous pin through the middle of the gap beside
     the target pin;
   - drops 2 mm below the pin tops, so the thread falls into that gap;
   - sweeps round the pin's outside, clear of the leaning pin, to beyond
     the gap on the far side;
   - rises.

   It never enters the gaps. In plan view, on every chord of both test
   plans, the thread crosses the middle 60 % of the intended gap; about 3
   % of chords also touch the neighbouring pin where jitter has made the
   gap narrow. `--center` and `--rotate` align the plan with the real
   board, found by jogging to two opposite nails.

**Estimates for the cat at 3000 lines** (240 pins):
- **Machine time** (unattended):
  - about 1.5-2.2 h at 150 mm/s in XY, depending on Z: 15 mm/s down to 5
    mm/s;
  - 2.5-3.2 h if the printer only manages 80 mm/s and 500 mm/s²;
  - by hand, it is about 2.9 h of focused work.
- **Thread:** 193 + 336 m.
- **Busiest pin:** 26 wraps, 2.6 mm of a 10 mm pin.

**Challenges, most serious first:**
- **Tension and slack.** The free length of thread changes all the time.
  Without take-up it loops round the wrong pin or tangles; with too much
  it bends pins or breaks thread.
- **Every wrap must hook.**
  - A thread that slips over a pin top unanchors the rest. Wrapping below
    the pin top, leaning pins, and better still nails with heads, prevent
    that.
  - A wrap that lands on the neighbouring pin shifts one chord by one pin,
    which is invisible among 3000.
  - Even at a 99.9 % per-wrap success rate, the chance of a flawless 3000-
    chord run is only 5 %. Expect to watch, and fix up, the first runs.
- **The pin board.** It needs about 0.2 mm accuracy, so drilled with a
  jig, laser-cut, or resin-printed, not FDM-printed.
- **Thread.** 0.1 mm thread is fragile. Thicker thread needs fewer lines
  for the same ink (2.3): for example 0.2 mm and about 1500 lines.
- **Size.** For pieces bigger than the bed, use Dring's layout: the board
  on a turntable driven by one of the printer's stepper drivers, and the
  eyelet moving only radially and in Z at one point of the rim. The board
  can then be far bigger than the printer. While it turns, though, the
  thread from the last pin sweeps across the pins in between, so the
  eyelet must stay above them. It needs about 0.05° of angular accuracy
  for a 600 mm, 360-nail board.

**A first plan:**
1. Drill a 200 mm board with 240 leaning pin holes through a printed jig,
   and print an eyelet holder; test one wrap by jogging.
2. Build the tension path.
3. Run a 200-chord plan slowly and watch for misses.
4. Run all 3000 chords. Photograph the piece in diffuse light and compare
   it with `solver.render`: the first check of the simulation against
   reality.

![Eyelet path for the first 12 chords](results/printer/cat_240.png)

## Reproduce

All commands are in `README.md`. Each family's own commands are in
`results/bakeoff/<family>/REPORT.md`. The pictures here come from
`python experiments/report_figures.py` and
`python experiments/report_compose.py`. The printer study:
`python experiments/x_printer_scale.py cat` and
`python tools/plan_to_gcode.py results/printer/cat_240.plan.json --peg-d 1.0 --out results/printer/cat_240.gcode --preview 12`.
