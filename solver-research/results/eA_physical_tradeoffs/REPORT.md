# Physical trade-offs: thread width, line count, nails, board size, nail layout (eA)

*Study run by a subagent with the shared harness (single black thread on
white, `core.greedy_path` with the physical model). Its report was saved
here by the main session, which checked the headline tables against the
result files and converted the large comparison grids to JPEG.*

## Question
How should thread width, line count, nail count, board diameter and nail layout be chosen to give the finished physical piece the best likeness for a given build effort? Can a tool recommend them?

## Method
- **Solver:** `core.greedy_path` with the physical model at 250 px. Settings: `max_repeat=1`, `min_gap=8`, scaled as 8·N/240 when the nail count changes.
- **One solve per setting** with a 30 000-line budget. The greedy stops by itself when no chord helps. The first k lines of that path are exactly the k-line solve, so each solve gives the whole likeness-vs-lines curve, scored at 250 to 24 000 lines.
- **Scoring:** `eA_common.eval_curve` renders the occlusion simulation once, incrementally. It matches `metrics.evaluate` on each prefix exactly (check: `python experiments/eA_common.py`). Grid is eval_px 1000. Views at 1, 2 and 4 m, or at 2 m plus a distance proportional to board size.
- **Reference:** the app's solver (`sart.baseline`, app defaults, 4000 lines) scored with 0.2 mm thread: mean dL 14.41, MS-SSIM 0.664, 16.50 at 1 m, 12.24 at 4 m. It averages 3064 lines because it stops early on light images.
- **Costs:** build_h = lines × 3.5 s. Also thread_m and max_wraps.
  - Wrap stack = max_wraps × width, a rough indicator; about 10–20 mm of usable nail shank is assumed.
  - Nail drilling is assumed at about 20 s per nail (an assumption, not the app's figure).
- **Images:** all 11 unless a table says 4. The 4-image subset is astronaut, cat, horse, flat.
- **Machine:** NUMBA_NUM_THREADS=1, at most 2 worker processes.

## 1. Thread width × lines (eA1; 600 mm board, 240 nails, 11 images)

dL is at 2 m unless marked. A width whose greedy stops before k lines keeps its final value.

| width | dL@1000 | dL@2000 | dL@3000 | dL@4000 | dL@4000 1 m | dL@4000 4 m | MS-SSIM@4000 | best dL (any k) | lines at best | greedy stops | thread m@4000 | max wraps | wrap stack mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| app solver, 0.2 | 30.09 | 21.62 | 16.95 | 14.41 | 16.50 | 12.24 | 0.664 | 14.41 | 3064 | – | 1551 | 31 | 6.3 |
| 0.1 | 36.47 | 30.13 | 25.24 | 21.67 | 23.63 | 19.37 | 0.667 | 13.97 | 6935 | 7528 | 2097 | 36 | 3.6 |
| 0.15 | 32.99 | 25.01 | 20.00 | 16.80 | 18.69 | 14.78 | 0.685 | 13.02 | 4613 | 5202 | 1896 | 35 | 5.2 |
| 0.2 | 29.90 | 21.35 | 16.68 | 13.92 | 15.92 | 12.00 | 0.680 | 12.68 | 3509 | 3961 | 1687 | 32 | 6.5 |
| **0.3** | 24.93 | 16.69 | 13.33 | **13.07** | **15.38** | 11.18 | 0.645 | **12.65** | 2312 | 2652 | 1316 | 31 | 9.4 |
| 0.45 | 20.11 | **13.56** | 13.29 | 13.29 | 16.05 | 11.18 | 0.593 | 12.92 | 1525 | 1745 | 879 | 24 | 10.6 |
| 0.6 | 17.05 | 13.50 | 13.53 | 13.53 | 16.71 | **11.13** | 0.549 | 13.25 | 1180 | 1290 | 650 | 19 | 11.6 |
| 0.8 | **14.87** | 14.02 | 14.02 | 14.02 | 17.65 | 11.30 | 0.500 | 13.81 | 886 | 946 | 478 | 17 | 13.5 |

**Findings**
- **Lines needed scale as 1/width.** For each image, width × (lines where the greedy stops) is constant within ±5% from 0.1 to 0.8 mm (eA6 table A). Call this the image's ink, K, in mm·lines. The dL minimum comes at 0.75–1.0 × that stop.
- **Best likeness vs width is U-shaped with a flat bottom.**
  - At 2 m: 0.2 mm 12.68, 0.3 mm 12.65, 0.45 mm 12.92.
  - Close up (1 m) the best is 0.2 mm. From 4 m, 0.3–0.45 mm.
- **Thin thread fails in two ways.** It needs many more lines. Even then it saturates worse (13.97 at 0.1 mm, with each chord allowed once at 240 nails). It also shows concentric ring moiré.
- **Thick thread shows visible individual threads.** MS-SSIM falls steadily: 0.680 at 0.2 mm, 0.645 at 0.3, 0.593 at 0.45, 0.500 at 0.8. dL at 1 m rises.
- **Eye check (1:1 centre crops at 2 m, `../eA1_thread_width/grid_L4000_2m_centre.jpg`):**
  - 0.1–0.15 mm at 4000 lines look washed out.
  - 0.2 mm is smooth but too light on cat and coins.
  - 0.3 mm has the right tone with mild texture; best or equal-best by eye.
  - From 0.45 mm on, the pieces look scratchy.
  - So for thick thread the eye sides with MS-SSIM's texture penalty: dL alone flatters 0.45–0.8 mm.
- **Per image, the best width follows tone.**
  - Dark coins: 0.6 mm (8.45, against 17.08 for the app).
  - Light fog and flat: 0.1 mm.
  - Portraits: 0.2–0.3 mm.
- **At the app's 4000 lines, 0.3 mm beats 0.2 mm:** 13.07 vs 13.92, which is −9.3% vs the app (8/11 images). Picking the best width per image gives 12.68.
- **High-contrast graphics (horse, logo, rings) do not improve at any width.** The greedy keeps adding lines past the dL minimum because its 250 px model has no eye blur. This is a stopping and objective problem, not a physical one; they end up roughly tied with the app.

## 2. Likeness vs effort (eA2, from the eA1 curves)

Mean dL at 2 m by line budget, best fixed width in bold. The last column picks the best width per image.

| lines (h) | 0.2 mm | 0.3 | 0.45 | 0.6 | 0.8 | app | per-image best width |
|---|---|---|---|---|---|---|---|
| 1000 (1.0) | 29.90 | 24.93 | 20.11 | 17.05 | **14.87** | 30.09 | 14.17 |
| 1500 (1.5) | 24.94 | 19.95 | 15.64 | **13.84** | 13.99 | 25.21 | 13.01 |
| 2000 (1.9) | 21.35 | 16.69 | 13.56 | **13.50** | 14.02 | 21.62 | 12.79 |
| 3000 (2.9) | 16.68 | 13.33 | **13.29** | 13.53 | 14.02 | 16.95 | 12.67 |
| 4000 (3.9) | 13.92 | **13.07** | 13.29 | 13.53 | 14.02 | 14.41 | 12.68 |
| 6000+ | 13.12 | **13.12** | 13.29 | 13.53 | 14.02 | – | 12.75 |

- **At 1 m** the best widths are thinner: 2000 lines → 0.45 mm (16.28); 3000–4000 → 0.3 mm (15.63 / 15.38); 6000+ → 0.2 mm (15.10). The app scores 16.50.
- **At 4 m**, 0.6 mm is best from 2000 lines (about 11.1, against 12.24 for the app).

Lines needed to match the app's 4000-line result on the same image (median):

| width | median lines | median hours | images that get there |
|---|---|---|---|
| 0.2 mm | 3721 | 3.6 | 9/11 |
| 0.3 mm | 2434 | 2.4 | 10/11 |
| 0.45 mm | 1680 | 1.6 | 8/11 |
| 0.6 mm | 1339 | 1.3 | 6/11 |

The plots are `../eA2_pareto/curves_{1m,2m,4m}.png` and `best_vs_width.png`.

## 3. Nail count and the min-gap guard (eA3; 600 mm board, 0.3 mm thread, 11 images)

| nails | spacing mm | dL@2000 | dL@4000 | dL@4000 1 m | MS-SSIM@4000 | best dL | max wraps | drilling h (20 s/nail, assumed) |
|---|---|---|---|---|---|---|---|---|
| 120 | 15.7 | 18.12 | 16.04 | 18.45 | 0.537 | 15.79 | 33 | 0.7 |
| 180 | 10.5 | 16.93 | 13.72 | 16.09 | 0.617 | 13.34 | 31 | 1.0 |
| 240 | 7.9 | 16.69 | 13.07 | 15.38 | 0.645 | 12.65 | 31 | 1.3 |
| 300 | 6.3 | 16.63 | 12.74 | 15.00 | 0.660 | 12.34 | 29 | 1.7 |
| **360** | 5.2 | 16.62 | **12.57** | 14.80 | 0.667 | 12.21 | 29 | 2.0 |
| 480 | 3.9 | 16.65 | 12.43 | 14.63 | 0.674 | 12.06 | 21 | 2.7 |
| 720 | 2.6 | 16.61 | 12.29 | 14.45 | 0.680 | 11.95 | 18 | 4.0 |

- **Gains over 240 nails at 4000 lines:**

  | nails | change in dL | images better |
  |---|---|---|
  | 300 | −0.34 | 11/11 |
  | 360 | −0.50 | 11/11 |
  | 480 | −0.64 | 10/11 |
  | 720 | −0.78 | 10/11 |

  Below 240 it gets clearly worse: 120 nails is +3 dL.
- **More nails only help once the piece has enough ink.** At 2000 lines dL is flat from 240 nails up. MS-SSIM rises and max wraps fall as nails increase.
- **Thin thread gains more from nails** (4 images, best dL):

  | width | 120 nails | 240 | 480 | 720 |
  |---|---|---|---|---|
  | 0.15 mm | 18.25 | 11.05 | 10.16 | 9.95 |
  | 0.3 mm | 13.58 | 11.00 | 10.48 | 10.37 |
  | 0.6 mm | 12.93 | 11.82 | 11.42 | 11.43 |

  Fewer nails favour thicker thread. 0.15 mm on 480–720 nails at about 4600 lines is the highest-likeness single-thread setting measured: 9.95–10.16 vs 11.00 for 0.3 mm on 240 nails.
- **The min-gap guard does nothing under the physical model.** With min_gap 1, 2, 4 or 8, the paths are identical on 11/11 images. The shortest chord the greedy ever picks skips 11 nails; on logo it skips 72. Gap 16 gives the same mean dL. Gap 32 costs +0.05 at 4000 lines and +0.10 at best. The guard is harmless and can stay.

## 4. Board diameter (eA4; 0.2 mm thread, 240 nails, 11 images)

| D mm | proportional distance | dL fixed 2 m @4000 | best, fixed 2 m (lines) | dL proportional @4000 | best, proportional (lines) | thread m at best |
|---|---|---|---|---|---|---|
| 300 | 1 m | 11.12 | 10.39 (1746) | 13.13 | 12.71 (1781) | 454 |
| 450 | 1.5 m | 12.25 | 11.68 (2635) | 13.06 | 12.61 (2658) | 1018 |
| 600 | 2 m | 13.92 | 12.68 (3509) | 13.92 | 12.68 (3509) | 1793 |
| 900 | 3 m | 19.30 | 14.39 (5317) | 18.16 | 13.22 (5277) | 4003 |

**Viewing-distance convention: proportional.** The headline convention is distance proportional to the diameter: 2 m for 600 mm, which keeps a viewing angle of about 17°.
- The simulation, the eye model and the solver are all scale-invariant. Scaling board, thread and distance together gives the same perceived image, so likeness depends only on width/diameter, distance/diameter, nails and lines.
- Check (4 images): 900 mm with 0.3 mm thread at 3 m scores 11.79 at 4000 lines (best 10.84). 600 mm with 0.2 mm at 2 m scores 11.77 (best 10.82).
- At a fixed 2 m, the target itself changes with size: a small board is a small picture with less visible detail. Those numbers answer "how close does a piece of this size look to a print of the same size from my sofa". They are not a comparison of setups.
- MS-SSIM cannot be compared across diameters, because the SSIM grid is fixed in eval pixels (0.9 mm vs 0.6 mm). dL can.

**Findings**
- **Proportional viewing:** a bigger board with the same thread behaves like thinner thread. It needs lines in proportion to the diameter (1781 → 5277 lines) and reaches about the same best likeness (12.6–13.2).
- **Keeping nail spacing constant** (N ∝ D, 4 images, proportional best dL):

  | board | nails | best dL | same board, 240 nails |
  |---|---|---|---|
  | 300 mm | 120 | 12.90 | 11.12 |
  | 450 mm | 180 | 11.52 | 10.88 |
  | 900 mm | 360 | 10.33 | 11.21 |

  For reference, 600 mm with 240 nails is 10.82. Don't cut nails on small boards; add them on big ones.

## 5. Nail layout (eA5, eA5b)

| layout | dL@4000 | best dL | dL@4000 1 m | MS-SSIM | ring RMS 1 m / 2 m | images with fewer rings |
|---|---|---|---|---|---|---|
| uniform | 13.07 | 12.65 | 15.38 | 0.645 | 2.24 / 1.49 | – |
| jitter ±0.3 | 13.03 (8/11 better) | 12.68 | 15.36 | 0.649 | 1.49 / 1.08 | 11/11 |
| usage-adaptive 0.5 | 12.90 (9/11) | 12.52 (8/11) | 15.23 | 0.650 | 1.46 / 1.07 | 11/11 |

Table: 0.3 mm thread, 240 nails, 11 images.

- **Uniform nails cause concentric ring moiré.** Every chord that skips exactly k nails is tangent to the same circle, of radius R·cos(πk/N), so thread density piles up on fixed radii. It is visible in the 1 m crops, e.g. a bullseye on horse.
- **dL barely registers the rings, so they were scored directly.** The ring score is the azimuthal mean of the perceived error, high-passed along the radius at 5 mm. On the 9 photographic images (logo and rings excluded, since their targets really are circular) it drops from 1.56 to 0.69 with jitter and 0.66 with usage-adaptive, about −55%.
- **Smaller jitter, 4 images at 0.2 mm (ring RMS at 1 m):**

  | jitter | ring RMS 1 m (uniform 1.62) | dL change | nail spacing |
  |---|---|---|---|
  | ±0.15 | 1.28 | – | – |
  | ±0.25 | 0.83 | +0.04 | ≥ 4.1 mm at 240 nails |
  | ±0.3 | 0.63 | – | ≥ 3.1 mm at 240 nails |

- **Usage-adaptive layout** puts nails where a 3×-nail pilot solve ends its chords. It is the only layout with a dL gain, −0.17 (about 1.3%), and it needs that pilot solve.
- **Edge-adaptive layout** (rim angles hit by edge-tangent lines): slightly worse, +0.06 / +0.17 (4 images). A negative result.
- **Other board shapes:** not done. `core` and `metrics` assume a circular board mask.

## 6. Can a tool recommend the settings? (eA6, eA7)

**Predicting K cheaply**
- A greedy solve at 100 px with 0.45 mm thread takes 0.15–0.5 s and gives K = 0.45 × stop. Its error against K measured at 250 px across widths averages 2.7% (max 8.8%).
- A formula from the image alone (needed optical density, clipped) predicts K with correlation 0.985, but leave-one-out error is 8.1% mean and 28% max. The pilot solve is better.

**Rule:** width = K / min(budget, 4000); then let the greedy run to the budget. Past about 4000 lines at 240 nails, thinner thread stops paying.

**Rule check on 240 uniform nails** (solved and scored on all 11 images). "Fixed" columns are read from the eA1 curves.

| budget (h) | mean width | dL rule | dL 0.2 | dL 0.3 | best eA1 width per image | dL@1m rule | MS-SSIM rule / 0.2 / 0.3 | wrap stack mm |
|---|---|---|---|---|---|---|---|---|
| 1000 (1.0) | 0.77 | 13.98 | 29.90 | 24.93 | 14.17 | 17.53 | 0.522 / 0.599 / 0.588 | 11.9 |
| 2000 (1.9) | 0.39 | 13.03 | 21.35 | 16.69 | 12.79 | 15.67 | 0.626 / 0.647 / 0.629 | 10.7 |
| 3000 (2.9) | 0.26 | 12.88 | 16.68 | 13.33 | 12.67 | 15.11 | 0.672 / 0.670 / 0.642 | 9.2 |
| 4000 (3.9) | 0.19 | 12.93 | 13.92 | 13.07 | 12.68 | 14.95 | 0.692 / 0.680 / 0.645 | 7.9 |

The rule comes within 0.5 of the best measured width per image on 8–9 of 11 images.

**The recommended setup end to end (eA7, 11 images):** rule width, 360 nails jittered ±0.25 spacing (gaps ≥ 2.7 mm), physical greedy.

| setup | mean width | lines | build h | dL | dL 1 m | dL 4 m | MS-SSIM | thread m | max wraps | dL vs app |
|---|---|---|---|---|---|---|---|---|---|---|
| app (defaults) | 0.20 | 3064 | 2.98 | 14.41 | 16.50 | 12.24 | 0.664 | 1551 | 31 | – |
| **rule, 3000 lines** | 0.26 | 2999 | 2.92 | **12.35** | 14.51 | 10.60 | 0.698 | 1554 | 31 | **−14.3%** (8/11; MS-SSIM 8/11) |
| rule, 4000 lines | 0.195 | 3984 | 3.87 | 12.24 | 14.18 | 10.59 | 0.724 | 2062 | 38 | −15.1% (8/11; MS-SSIM 11/11) |

- **Where it loses:** the three high-contrast graphics (horse, logo, rings; +0.5 to +1.2), because of the greedy overshoot from section 1.
- **By eye** (`../eA7_combined/grid_2m_centre.jpg`), the recommended setup is clearly better than the app on all five images shown, horse included. The tones are right and the app's bullseye and thread-grid artefacts are gone.
- **Drilling cost:** this setup adds about 0.7 h of drilling (assumed) for the extra 120 nails.
- An earlier run with ±0.3 jitter gave 12.34 / 12.23. It was dropped because it allows 2.1 mm nail gaps at 360 nails, below the app's 2.5 mm limit.

## What won
- **Thread width chosen per image as K / budget.** The biggest single-thread lever, because tone saturation is set by ink (lines × width).
- **More nails, around 360 on 600 mm.** Consistent and monotone, with diminishing returns.
- **Jittered nails.** They remove ring moiré at no cost in likeness.
- **One cheap pilot solve.** It predicts the ink constant K within about 3%.

## What lost (negative results)
- **Thin thread (≤ 0.15 mm) on 240 nails:** never catches up, even with 7000+ lines.
- **Thick thread (≥ 0.6 mm) on a 600 mm board:** looks scratchy, and is worse at 1 m even when dL at 2 m is fine.
- **Edge-adaptive nail spacing:** slightly worse.
- **Jitter ±0.15:** too weak to remove the rings.
- **Fewer than 240 nails:** clearly worse at any width.
- **The min-gap guard:** inert, neither helps nor hurts.
- **An image-only formula for K:** too inaccurate (up to 28% error).
- **High-contrast graphic images:** no physical parameter fixes them; the greedy overshoots its dL minimum.

## Recommendations (600 mm board viewed at 2 m; scale width with D/600 for other boards)
1. **Thread width.** Run the 100 px pilot (0.45 mm) and set width = K / min(budget, 4000), snapped to a stocked thread.
   - Portraits come out at about 0.25–0.35 mm for a 3000-line budget.
   - Clamp to about 0.12–0.5 mm. Real threads below about 0.1 mm are impractical (the rule asked for 0.08 mm on fog). Thicker than 0.5 mm is too textured.
   - The app's opacity setting can be expressed as width: opacity = width × 500 / D.
2. **Lines.** Use about 3000 at the recommended width. That gives −14% dL vs the app's 4000 lines, in 2.9 h (25% less than the 3.9 h for 4000 lines).
   - Going past the line count where the greedy stops adds nothing.
   - For speed: about 2000 lines at about 0.4 mm still beats the app (13.03 vs 14.41) in 1.9 h, but with visible texture (MS-SSIM 0.626).
3. **Nails.** 360 on 600 mm (5.2 mm spacing): −0.5 dL on 11/11 images for about +0.7 h of drilling (assumed). 480 if using thin thread and 4500+ lines.
   - Never go below 240 nails.
   - Keep spacing ≥ 2.5 mm after jitter.
4. **Board size.** Under proportional viewing only width/D, nails and lines matter.
   - For the same look at the same line count, scale thread with the diameter (0.3 × D/600 mm).
   - Or keep the thread and scale lines with D.
   - Keep 240+ nails on small boards and add nails on large ones.
5. **Layout.** Jitter nails by ±0.25 of the spacing. It is free with the printed drilling template.
   - Usage-adaptive adds about −0.17 dL for one extra pilot solve, which is optional.
6. **min_gap.** Leave it; it has no effect with the physical solver.

## Not done / caveats
- Effects are measured separately except in eA7. 360 nails were not combined with usage-adaptive spacing.
- Grey only; the eye model is the shared one.
- The drilling time per nail and the usable nail shank are assumptions.
- There is no time cost for thread changes or thicker thread.
- Board shapes other than circular were not tried.
- The fix for high-contrast overshoot (stopping on a perceived-error estimate) belongs to the search/objective work and was not attempted.
- `max_repeat` stayed at 1; thin thread might gain from repeated chords.
- Single black thread on white only; combining with the two-tone set-ups is the main session's E09.

## Reproduce (from `solver-research/`, `NUMBA_NUM_THREADS=1`, 2 workers; times on the shared 4-core machine)
```
python experiments/eA_common.py                                    # eval_curve == metrics.evaluate (10 s)
python experiments/eA1_thread_width.py --images all                # 16 min
python experiments/eA1_thread_width.py --grids-only                # 2 min, pictures
python experiments/eA2_pareto.py                                   # seconds (needs eA1)
python experiments/eA3_nails.py --part gap   --images all --widths 0.2               # 9 min
python experiments/eA3_nails.py --part nails --images all --widths 0.3               # 8 min
python experiments/eA3_nails.py --part nails --widths 0.15,0.6 --nails 120,240,480,720 --tag widths   # 3 min
python experiments/eA4_board_size.py --images all --sets n240      # 4 min
python experiments/eA4_board_size.py --sets sp,sim                 # 2 min
python experiments/eA5_layout.py                                   # 3 min
python experiments/eA5_layout.py --images all --width 0.3 --layouts uniform,jitter:0.3,usage:0.5   # 6 min
python experiments/eA5_layout.py --width 0.2 --layouts uniform,jitter:0.25 --tag j025
python experiments/eA5b_rings.py --name n240_w0.2
python experiments/eA5b_rings.py --name n240_w0.3_all11
python experiments/eA5b_rings.py --name j025
python experiments/eA6_recommend.py --images all                   # 2 min (needs eA1)
python experiments/eA7_combined.py --images all                    # 7 min (needs eA6)
```

Pictures to open first: `../eA1_thread_width/grid_L4000_2m_centre.jpg`,
`../eA5_layout/n240_w0.2_grid_L4000_1m_centre.jpg` (ring moiré),
`../eA7_combined/grid_2m_centre.jpg`.
