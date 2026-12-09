# eB: input suitability. Can a tool tell how well a photo will convert, and edit it so it converts better?

*Study run by a subagent with the shared harness (single black thread on
white, the physical model, 250 px, 4000 lines). Its report was saved here
by the main session, whose checks of the headline numbers against the
result files are noted in `RESEARCH_LOG.md`. Image links are relative to
this folder.*

## Answer in brief

**(a) Predicting suitability: yes, cheaply and accurately.** Run the real solver at 60 px (4000 lines). Re-render its chords with the solver's model at 250 px and score them through the eye model. This predicts the full physical solve's dL_rmse with Spearman 0.992 and a leave-one-image-out mean absolute error of **0.69 L*** (max 2.8), with no calibration (raw bias −0.11). It ranks the variants of one photo correctly too: within-image Spearman is 0.96 on average and 0.94 at worst (n = 287 solves, 11 images). On a held-out photo never used in this study it gives MAE 0.90 and Spearman 0.98 (n = 8). Cost: about 0.3–0.6 s of one core on this loaded machine. The full solve plus evaluation takes about 4 s.

- **Cheaper, coarser:** 15 image statistics with a ridge fit cost 4 ms and reach Spearman 0.94, MAE 2.2. That is enough for a rough warning, not for ranking edits of one photo (within-image Spearman 0.75, worst −0.04).
- **Analytic estimates:** weak as predictors (Spearman 0.77). One of them, however, is a hard physical law: the rim ceiling, below.

**The rim ceiling (new, analytic, held on all 303 solves).** Every chord ends on the rim, so every chord crosses the outer ring of the board twice. With L lines of width w, the ring at radius r carries at least w·L/(π·r) optical density. Whatever the solver does, the outer ring is therefore no lighter than about:

| lines | rim ceiling (L*) |
|---|---|
| 1000 | 92 |
| 2000 | 84 |
| 4000 | 70 |

(0.2 mm black thread on a white 600 mm board.) None of the 303 solved pieces exceeded it; the closest was 1.1 L* below and the median 7.7 below. 127 of 303 targets wanted a lighter rim than this, and they missed it there by 16 L* on average. A white or pale edge is therefore expensive in every case. That includes:
- a pale background that touches the circle,
- the app's "Edge fade", which fades to the white board,
- zooming out with white margins,
- "removing the background" to white.

**(b) Edits that convert better, judged honestly.** An edit changes the target, so each result was scored three ways:
- against the edited image;
- against the original photo;
- against the photo, only in the region the edit left untouched.

| edit class | criterion it must pass | result |
|---|---|---|
| tone: gamma, contrast, brightness, detail boost, auto levels | piece closer to the **original** photo | **No.** All 13 tone edits made the mean likeness worse (+0.04 to +3.4 L*). The only gains came from lightening black-heavy graphics (brightness +10: rings −1.5, logo −0.75, horse −0.4). Detail boost: no effect (within ±0.2). |
| background to white (mask) | untouched subject closer to the photo | **Harmful.** 4/4 photos got worse, by +3.6 L* on average, and the subject is visibly fainter. |
| background to mid-grey (mask, tone 0.6) | same | **Helps.** −1.2 L* on average; 3/4 better (eagle −3.0), bust unchanged. |
| app edge fade (to white), 0.15 / 0.3 | untouched centre closer to the photo | Small gain: −0.3 / −0.2 L*, 5/11 and 4/11 better. The faded rim itself is reproduced worse on 7/11. |
| **edge fade to grey**, 0.3, tone 0.5 / 0.7 | same | **Helps: −0.9 / −1.1 L*,** 10/11 and 9/11 better. |
| **edge fade to the predicted rim tone** (analytic, no search) | same | **Helps: −1.06 L*,** 10/11 better and 0 worse (coins −3.0, cameraman and cat −1.9). On the held-out portrait: −2.65. |
| framing: zoom / pan | fidelity to the reframed photo | No robust verdict. dL prefers showing less dark content (zoom out for silhouettes: +3 to +5 L*), while MS-SSIM prefers larger features (zoom in). By eye, larger faces read better. **Do not auto-frame by dL.** |

**(c) Auto-suggest.** The 60 px predictor was used to pick an edit, and an edit was suggested only when its predicted gain exceeded 0.3 L*. Every pick was checked with full solves.
- **Region edits:** it chose the edit that was best in hindsight on 8/11 images. The mean gain was 1.47 L* on the untouched centre (oracle 1.49), and it never made an image worse.
- **Tone pre-compensation:** it suggested an edit only for logo and rings (+0.75 and +1.49), never made an image worse, and abstained correctly on the other 9 images.
- **No-search rule:** fading to the rim ceiling tone gets the same −1.06 L* without any search.
- **Precision:** the solver's own run-to-run noise is 0.02 L* (sd over start nails), so every gain above about 0.1 L* is resolvable.

## Recommendations (with expected gains)

1. **Add a suitability check before solving.** It is the 60 px solve scored at 250 px.
   - Expected accuracy: within about 0.7–0.9 L* of the real result.
   - Show the predicted dL and where the error comes from. `suitability.assess` splits dL² into "rim darker than photo" (the ceiling), "dark areas not dark enough" and "too dark". The split tells the user what to change.
   - Fits the new API: see *Plugging into sart.solver*.
2. **Change "Edge fade" to fade toward the rim tone the threads will produce** (about sRGB 0.67 at 4000 lines; computed from the line count). Do not fade to the white board.
   - Expected: the untouched centre gets about 1 L* closer to the photo (10/11 images; up to 3 L*; held-out portrait 2.7).
   - Cost: the outer 30 % of the radius becomes a grey vignette. The user has to accept that, since the photo's content there is lost.
3. **Never suggest a white background.** If a background tool is added (brush or segmentation), flatten the background to mid-grey.
   - Expected: about −1.2 L* on the subject (eagle −3.0).
4. **Warn on a light rim with no solve at all.** Compare the photo's outer ring with the rim ceiling for the chosen line count (3 ms).
5. **Do not auto-tune tone and do not auto-frame by dL.**
   - Tone edits do not improve likeness to the photo. The exception is "lighten black-heavy graphics slightly": brightness +10, worth 0.4–1.5 L* on 3 of 11 images, which the predictor finds by itself.
   - Framing changes the picture, and the board-averaged metrics disagree about it.

## Method

**Edits.** `sart/suitability.py` reimplements the app's editor pipeline (`js/imageEditor.js`) in numpy, using the app's units:
- framing: zoom and pan; the image is drawn zoom × size wide, centred at size/2 + ox·size;
- detail boost: an unsharp mask with sigma 2.4 mm, matching the app's two box blurs at its 500 px working size;
- auto levels with a 0.5 % cut;
- the app's brightness and contrast formulas;
- gamma, out = in^(1/gamma);
- invert;
- circle mask with edge fade, a smoothstep from radius 1 − vignette.

With no edit, the pipeline reproduces `testset.frame` bit for bit (checked on all 11 images).

Three edits the app lacks were added:
- `fade_tone`: fade the edge to a grey;
- `bg_lift` and `bg_tone`: blend the background outside a subject mask toward white or a grey.

Subject masks exist for the four photos that have a clear background: astronaut, cameraman, eagle and bust. The first three are hand-drawn polygons, standing in for a user's brush. The bust's mask comes from its generator.

**Ground truth.** Each sample is one full solve:
- `core.greedy_path` with the physical model, 250 px, 4000 lines;
- scored by the physical simulation on the 1000 px eval grid.

The samples:

| set | contents | solves |
|---|---|---|
| eB1 | 11 images × 13 variants: unedited; zoom 0.8 / 1.25 / 1.5; zoom 1.3 with pan; gamma 0.7 / 1.5; contrast ±30; edge fade 0.3; detail boost 1; invert; auto levels | 143 |
| eB3 | finer edits | 144 |
| eB4 | search picks | 16 |
| eB6 | held-out portrait | 9 |
| noise floor | start-nail repeats | 33 |

Every result is scored three ways (`suitability.evaluate_multi`):

| number | compared with | what it may support |
|---|---|---|
| `edit_dL` | the edited image | how faithfully this input converts (suitability); for framing, fidelity to the reframed photo |
| `orig_dL` | the unedited photo, same framing | whether a tone edit makes the piece look more like the photo; a lower `edit_dL` alone is metric gaming |
| `keep_dL` vs `base_keep_dL` | the photo, only where the edit left it untouched (minus a 6 mm margin against the eye's blur) | whether a region edit makes the untouched subject come out better than the unedited solve does in the same region |

**Predictors** (`experiments/eB2_predictors.py`). Each predictor gets the target at its own grid and is timed in ms. Raw rank correlation needs no fit. Anything that is fitted, or calibrated linearly, is evaluated leave-one-image-out (LOIO): all variants of the held-out image are excluded from the fit.

## Results

### 1. What makes an input convert badly

The ground truth spans 2.1 to 35.7 L* (n = 287). The unedited photos alone span 2.6 (fog) to 26.0 (logo); the mean is 13.9, against 14.4 for the app's solver.

`suitability.assess` on the unedited photos (`../eB_predictors/assess_unedited.md`) shows where the error comes from:

| image | predicted dL | full-solve dL | lines | rim too dark | inside too light | inside too dark |
|---|---|---|---|---|---|---|
| fog | 2.37 | 2.59 | 1655 | 7% | 32% | 36% |
| flat | 5.88 | 6.59 | 2430 | 29% | 37% | 33% |
| cat | 9.18 | 8.16 | 4000 | 0% | 50% | 2% |
| bust | 10.91 | 10.89 | 4000 | 6% | 56% | 27% |
| astronaut | 11.61 | 11.89 | 4000 | 7% | 44% | 40% |
| cameraman | 13.00 | 12.59 | 4000 | 8% | 60% | 16% |
| eagle | 13.70 | 13.03 | 4000 | 3% | 66% | 17% |
| coins | 17.08 | 15.71 | 4000 | 0% | 60% | 4% |
| horse | 19.63 | 20.44 | 1740 | 16% | 38% | 46% |
| rings | 24.70 | 25.20 | 3167 | 15% | 17% | 63% |
| logo | 25.37 | 26.01 | 2561 | 18% | 34% | 48% |

Shares are of dL². The remainder is "rim lighter than the photo". The patterns:
- **Photos:** dominated by dark areas that cannot be made dark enough (the dynamic-range limit already known).
- **Graphics (logo, horse, rings):** white areas and a white rim get greyed by the chords that black shapes need.

**The rim ceiling.** A chord at distance d from the centre crosses the ring [r, r+dr] (r > d) twice. Each crossing has length dr·r/√(r²−d²) ≥ dr. The ring's mean optical density is therefore at least w·L_r/(π·r), where L_r is the number of chords with d < r; near the rim L_r = L, every line. Assuming random overlap, the ring's transmission is at most exp(−w·L/(π·r)).

`experiments/eB5_rim_floor.py` checks this against the mean perceived L* at 0.90–0.97 R of every solved piece:
- 0 of 303 solves lie above the ceiling (closest 1.1 L* below; median 7.7 below).
- 127 of 303 targets are lighter there than the ceiling allows, and miss it there by 16 L* on average.

![rim vs lines](../eB_rim_floor/rim_vs_lines.png)

### 2. Predictors

n = 287 samples, 11 images. Costs are median ms of one core, measured while the 4-core machine ran 5–7 other solver processes; a quiet machine is roughly 1.5–2× faster. The full solve plus evaluation costs about 3500–4000 ms.

| predictor | cost ms | Spearman (pooled) | Spearman within image, mean / min | LOIO MAE | LOIO max | raw bias |
|---|---|---|---|---|---|---|
| constant (mean of other images) | 0 | – | – | 6.16 | 22.0 | |
| image stats: mean L*, dark area, edge density (LOIO linear) | 4 | 0.869 | 0.69 / −0.02 | 3.88 | 15.2 | |
| image stats: all 15 (LOIO ridge) | 4 | 0.939 | 0.75 / −0.04 | 2.21 | 12.8 | |
| analytic rim ceiling (`rim_floor`) | 3 | 0.669 | 0.47 / 0.07 | 4.20 | 25.5 | −7.1 |
| Radon support deficit (`radon_support`) | 21 | 0.793 | 0.55 / 0.15 | 3.27 | 25.0 | −10.3 |
| analytic: rim + Radon (LOIO linear) | 24 | 0.766 | 0.55 / 0.07 | 3.29 | 25.0 | |
| analytic + 3 stats (LOIO linear) | 28 | 0.947 | 0.81 / 0.28 | 2.13 | 13.5 | |
| solver at 60 px, **1000** lines | 128 | 0.259 | 0.42 / −0.17 | 6.34 | 13.9 | +16.6 |
| relaxation at 60 px, 60 iterations | 366 | 0.990 | 0.92 / 0.74 | 1.01 | 5.7 | −0.56 |
| solver at 60 px, scored at 60 px (g60) | 408 | 0.990 | 0.92 / 0.78 | 0.97 | 5.7 | −0.61 |
| **solver at 60 px, scored at 250 px (g60s250)** | **330** | **0.992** | **0.96 / 0.94** | **0.69** | **2.8** | **−0.11** |
| same through `sart.solver` (api60s250) | 590 | 0.992 | 0.96 / 0.94 | 0.69 | 2.8 | −0.11 |
| `sart.solver` plan's own `curve()[-1]`, 60 px | 568 | 0.985 | 0.91 / 0.70 | 1.11 | 7.3 | +3.4 |
| solver at 120 px, scored at 120 px | 832 | 0.992 | 0.95 / 0.80 | 0.82 | 5.2 | −0.36 |
| reference: 60 px solve, full physical scoring | 2842 | 0.999 | 0.98 / 0.94 | 0.14 | 1.0 | +0.18 |

Full tables: `../eB_predictors/table_all.md` (n = 287) and `table_gt.md` (n = 143, the same ranking). The best single statistic is the target's own spread of perceived L* (Spearman 0.79, n = 143); its mean L* tells nothing (Spearman −0.01).

![predictors](../eB_predictors/scatter_all.png)

What the table shows:
- **The low-resolution solve is as good as the full one.** Scored physically, a 60 px solve matches the 250 px solve to 0.14 L* MAE (it is 0.18 L* worse on average). The cheap predictor's remaining error comes from scoring, not from solving at 60 px.
- **Scoring at 60 px misses sharp detail.** It under-predicts rings, the logo and flat after auto levels by up to 6 L*, because those targets lose their edges at 10 mm pixels. Re-rendering the same chords at 250 px with the solver's model fixes this for about 15 ms more.
- **Fewer lines does not predict the result.** A 1000-line prefix has Spearman 0.26: an image's difficulty shows up late in the solve.
- **The relaxation predicts like the greedy at the same cost.** But it ignores that threads are discrete, so on light images it is optimistic: fog 0.7 against 2.6.
- **It holds on an unseen photo.** On the held-out portrait (`../eB_heldout/heldout.md`, 8 variants, uncalibrated): MAE 0.90 L*, max 1.31, Spearman 0.976.

**Plugging into `sart.solver`.** Use `working_px=60`. 120 px is slower and no better once scoring is done at 250 px.

```python
from dataclasses import replace
from sart import solver, suitability
plan60 = solver.solve(img, replace(setup, working_px=60), 4000)   # ~0.3-0.6 s, one core
predicted_dL = suitability.score_plan(plan60, target_250)        # +~20 ms; LOIO MAE 0.69
quick = plan60.curve()[-1]     # free: ranks well (0.985) but reads ~3.4 L* high
                               # (working grid, no eye model, includes the outermost 3 %)
```

- `score_plan` currently handles one thread. Two-tone set-ups would need the same re-render with `layers`' model.
- The same plan doubles as an instant preview, and `plan60.lines` predicts the line count (horse 1740 against 1710 at 250 px).
- `suitability.assess(src)` wraps all this with the error split above.

### 3. Edits (`experiments/eB3_edits.py`, tables in `../eB_edits/tables.md`)

**Tone: likeness to the original photo** (orig_dL change against the unedited solve, 11 images each):

| edit | mean change | images better (< −0.1) |
|---|---|---|
| gamma 0.85 / 1.2 | +0.39 / +0.30 | 0 / 2 |
| gamma 0.7 / 1.5 | +1.36 / +1.66 | 0 / 2 |
| contrast −15 / +15 | +1.11 / +1.08 | 0 / 0 |
| contrast −30 / +30 | +3.14 / +1.90 | 0 / 0 |
| brightness +10 | +1.46 | 3 (horse −0.40, logo −0.75, rings −1.49) |
| detail boost 0.5 / 1 / 2 | +0.04 / +0.07 / +0.10 | 0 |
| auto levels | +3.37 | 0 (fog +18, cat +8.8, flat +8.5) |

Against the *edited* image the same edits look very different, which is why that number is not a likeness claim:
- contrast −30 roughly halves dL on 10/11 images (astronaut 11.9 → 4.9);
- gamma 1.5 lowers it on 9/11.

The lower number only means the target became easier to hit. On the photos, MS-SSIM against the original rises by at most 0.02 under any tone edit. On fog it rises by up to 0.06 under contrast and brightness edits that make dL 3–4× worse; this is the E02 pattern of MS-SSIM rewarding contrast over tone.

Grid: `../eB_edits/grid_tone.jpg`. By eye, small tone edits give results that are nearly indistinguishable from the unedited ones, and auto levels visibly changes the fog.

**Region edits: the untouched region against the photo** (keep_dL change against the unedited solve in the same region):

| edit | images | mean change | better | fidelity to the edited image vs unedited |
|---|---|---|---|---|
| edge fade 0.15 (app, to white) | 11 | −0.33 | 5 | worse on 7/11 (the rim cannot be white) |
| edge fade 0.3 (app, to white) | 11 | −0.20 | 4 | worse on 7/11 |
| edge fade 0.3 to grey 0.5 | 11 | −0.94 | 10 | better on 10/11 |
| edge fade 0.3 to grey 0.7 | 11 | −1.12 | 9 | better on 9/11 |
| edge fade 0.3 to the rim ceiling tone (eB4) | 11 | −1.06 | 10 (0 worse) | better on 10/11 |
| background 50 % to white | 4 | +0.17 | 2 | |
| background to white | 4 | +3.57 | 0 | worse on 4/4 |
| background to grey 0.6 | 4 | −1.18 | 3 | better on 4/4 |

Every region edit changes the photo in the edited part (up to 29 L* RMSE over the board), so whole-board likeness to the photo drops. For example, the astronaut with the grey fade goes from 11.9 to 13.3. The claim is only that the part the user keeps comes out better, and the user has to accept the grey ring or background.

Why it works: the threads cannot make the rim (or anything far from dark content) white. A target that asks for white there makes the solver avoid chords that the subject needs. A target that asks for the tone the threads will produce anyway frees those chords.

Grids:
- `../eB_edits/grid_region.jpg` and the 250 px detail `../eB_edits/grid_region_detail.jpg`: by eye, the white background clearly fades the eagle and the cameraman and leaves bright fans. The grey background gives a darker, more solid eagle. The grey fade is subtle on the portraits.
- `../eB_autosuggest/grid_rim_fade.jpg`: the coins and the logo centre are visibly crisper.
- `../eB_heldout/grid.jpg`: on the held-out portrait the fade is subtle by eye even though the centre score improves by 2.7.

**Framing** (fidelity to the reframed photo; each cell gives dL, MS-SSIM, and dL relative to the target's own L* spread):
- **dL picks the unedited framing** for all five portraits (astronaut, cameraman, bust, cat, eagle). It picks zoom 0.8 for horse, logo and rings (−3.3 to −4.2), zoom 1.5 for flat (−2.8) and the pan for coins.
- **MS-SSIM picks a zoom-in or the pan** on 9/11 images.
- **The scale-free error** (dL / sd) picks zoom 1.5 on 5/11.

The criteria disagree because a board-averaged error rewards showing less dark content. Shrinking the horse removes dark area, which lowers dL, but the horse is not reproduced better. By eye (`../eB_edits/grid_framing.jpg`), zooming in on the astronaut makes the face more readable even though dL rises by 0.7. E02 validated dL for a fixed picture; it was never validated across framings. **Framing gains are therefore not established**, and dL should not drive framing suggestions.

### 4. Auto-suggest (`experiments/eB4_autosuggest.py`, `../eB_autosuggest/selection.md`)

**Noise floor.** The same target was solved from start nails 0/60/120/180. The sd is 0.02 L* on average and 0.12 at most (horse).

**Selection among solved edits.** Predictor: g60s250 against each class's own criterion; an edit is suggested only if its predicted gain exceeds 0.3 L*.

| family | candidates | criterion | suggested on | mean actual gain | oracle | regret | made worse |
|---|---|---|---|---|---|---|---|
| region | edge fades / background tones | untouched centre vs photo | 9/11 | **+1.47** | +1.49 | 0.03 | 0 |
| tone | 13 tone edits | whole board vs photo | 2/11 (logo, rings) | +0.20 | +0.25 | 0.05 | 0 |
| framing | 7 framings | vs reframed photo (dL) | 7/11 | +1.29 | +1.46 | 0.18 | 2 (eagle −0.37, cat −0.07) |

**Finer zoom search.** 18 zooms from 0.75 to 1.6; the pick was fully solved.
- Cost: about 6 s per image of one core on the loaded machine.
- Mean dL "gain" +1.64, almost all from zooming out on the graphics: horse, logo and rings by +4.3 to +5.5 at zoom 0.75.
- This is the metric preference described above, not an established improvement. MS-SSIM also rose for those three, but fell for cat and coins.
- Grid: `../eB_autosuggest/grid_zoom_search.jpg`.

**Rim-matched edge fade (no search).** Steps:
1. `assess` predicts the line count.
2. The rim ceiling gives the tone for that line count.
3. The edge is faded over 0.3 of the radius toward that tone.

The untouched centre improved by −1.06 L* (10/11 better, 0 worse), matching the best fixed grey fade (−1.12) with nothing to tune. On the held-out portrait the improvement was −2.65.

## What did not work (dead ends and negative results)

- **Tone pre-compensation.** No gamma, contrast, brightness, detail boost or auto levels setting improves likeness to the original photo on photos. Only slightly lightening black-heavy graphics helps (3/11 images, up to 1.5 L*).
- **Detail boost (sharpen)** has no measurable effect (±0.2 L*) at 2 m viewing: its scale is about the eye's blur.
- **The app's edge fade to white** hurts fidelity to the edit on 7/11 images and barely helps the centre.
- **A white background** makes the subject worse on every masked photo (+3.6 L*).
- **Image statistics** cannot rank edits of one photo (within-image Spearman down to −0.04). The analytic estimates alone are weak (0.77).
- **A 1000-line prefix** of the low-res solve does not predict the 4000-line result (Spearman 0.26).
- **The relaxation** has the same cost and accuracy as the greedy solve and is optimistic on light, smooth images, where thread discreteness dominates. It adds nothing as a predictor.
- **Automatic framing by any board-averaged metric** gives inconsistent answers (dL, MS-SSIM and relative error disagree).

## Reproduce

All commands run from `solver-research/` and use one core per process. Times are wall-clock with 2 jobs on the shared, loaded 4-core machine. Per-sample dumps (path `.npy`, 250 px view `.png`, metrics `.json`) are a cache in `scratch/eB/samples/` (git-ignored), and reruns skip finished samples. `results/` holds only tables and contact sheets. Run the scripts in this order:

```
NUMBA_NUM_THREADS=1 python experiments/eB1_groundtruth.py --jobs 2   # 143 full solves (~7 min) -> results/eB_groundtruth/groundtruth.csv
NUMBA_NUM_THREADS=1 python experiments/eB3_edits.py --jobs 2         # 144 more (~7 min) -> results/eB_edits/{tables.md, edits.csv, grid_*.jpg}
NUMBA_NUM_THREADS=1 python experiments/eB2_predictors.py --jobs 2    # predictors on all 287 (~15 min) -> results/eB_predictors/
NUMBA_NUM_THREADS=1 python experiments/eB4_autosuggest.py --jobs 2   # noise, selection, zoom search, rim fade (~8 min) -> results/eB_autosuggest/
NUMBA_NUM_THREADS=1 python experiments/eB5_rim_floor.py              # rim ceiling check on all solves (~1 min) -> results/eB_rim_floor/
NUMBA_NUM_THREADS=1 python experiments/eB6_heldout.py --jobs 2       # held-out portrait (~1 min; fetches it once) -> results/eB_heldout/
```

Partial reruns:
- `eB3_edits.py --no-solve` rebuilds the tables and grids from the cache.
- `eB2_predictors.py --analyse` redoes the statistics without recomputing.

Every number in this report comes from:
- `results/eB_predictors/table_all.md` (predictors),
- `results/eB_edits/tables.md` (edits),
- `results/eB_autosuggest/selection.md` (selection, zoom search, rim fade, noise),
- `results/eB_rim_floor/summary.json` (rim ceiling),
- `results/eB_predictors/assess_unedited.md` (error split),
- `results/eB_heldout/heldout.md` (held-out photo).

## Code

- `sart/suitability.py` (new module):
  - `Edit` and `render`: the app's edit pipeline plus the three new edits;
  - `evaluate_multi`: three-way scoring;
  - the predictors `image_stats`, `rim_floor`, `radon_support`, `relax_estimate`, `fast_greedy` (with `score=` for 250 px scoring), `score_plan` (for `sart.solver` plans) and `assess` (prediction plus error split);
  - the sample cache.
- `experiments/eB1`–`eB6_*.py`, as above.

## Limits, and what was not done

- **Test set.** 11 test images and their procedural variants, plus one held-out portrait (8 variants). LOIO and the held-out photo guard against fitting to an image, but a wider set of outside photos was not tried.
- **Masks.** The subject masks for the background edits are hand-drawn stand-ins (3 photos) and generator-derived (bust). An app feature would need a brush or a segmentation model; neither was tested.
- **Eye checks.** These were done on contact sheets at 200–250 px per piece. The region gains other than coins, logo and eagle are subtle to the eye. Framing judgements are subjective, which is the point of that section.
- **Single thread, default geometry only.** Black on white, 240 nails, 0.2 mm, 600 mm, path greedy. Two-tone set-ups (`sart.solver` presets) and the joint / global solvers were not re-run. The rim ceiling applies to a single black thread on any solver, since it depends only on the line count.
- **Timings.** Taken on a machine shared with 5–7 other solver processes, so absolute ms are pessimistic; the relative order is reliable.
- **Not tried:**
  - rotation edits;
  - per-region contrast;
  - combining edits, e.g. grey background plus rim fade;
  - a solver-side fix for the rim, such as down-weighting what the ceiling makes unreachable. That fix may capture the same gain as the fade without changing the picture, and is the obvious next test.
