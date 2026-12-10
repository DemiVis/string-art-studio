# W1: interior nails (nail layouts beyond the rim)

Second-wave study, run by a subagent. Code: `experiments/bakeoff/W1_geometry/`.
I checked the headline numbers against `full.json`, `tt_full.json`, `clg_full.json`, `clgtt_full.json` and `choose_rim240+2ring.json`; they match.

## Answer

**Black on white: no general gain.** Interior nails do not lift the black-on-white ceiling on photographs.

With the best layout (rim 240 + two rings of 72 and 36 nails, greedy + real-piece stop, 4000 lines), mean dL at 2 m over the 11 test images goes from 13.63 to 12.55. That mean is carried by three images:
- logo: −7.0;
- horse: −4.4;
- flat: −1.3.

The other images move little or get worse:
- the remaining eight average about +0.1;
- cat is +0.8 and coins is +1.3;
- the held-out portrait (lincoln) is +1.0.

The cause is blocked chords. Each interior nail removes about 100 rim-to-rim chords, because a thread must clear every nail by 1.2 mm; 108 interior nails remove about 26% of all chords. With the clearance rule switched off (not buildable), the same layouts gain 0.8 to 1.8 dL on the dev images.

**Two-tone (black + white on grey): a consistent gain.** Here interior nails win clearly. With the best solver at 4000 lines:
- mean dL at 2 m: 11.18 → **10.51**;
- MS-SSIM: 0.709 → 0.736;
- thread: 1895 m → 1638 m.

It wins on 9 of 11 images (logo +0.02, fog +0.09). The held-out lincoln goes from 11.44 to **8.30**, and the face is visibly sharper. The cost:
- 45% more holes;
- about 9 wraps per interior nail;
- a new "scalloped teeth" artefact where the path zig-zags between neighbouring ring nails, visible at 1 m and faint at 2 m.

## Method

`geo.py` builds layouts:
- rim only;
- rim plus rings;
- rim plus a hexagonal grid;
- image-adaptive nails placed in dark regions.

It also has:
- a chord cache with physical coverage for arbitrary nail positions;
- the buildability rules (see below);
- a greedy kernel with an allowed-chord table;
- `RealPieceXY`, the real-piece stop with nail heads drawn as discs.

Buildability rules:
- rim-to-rim chords keep the gap ≥ 8 rule;
- a chord with an interior end must be ≥ 40 mm long;
- no chord may pass within 1.2 mm of another nail.

`clg_xy.py` ports the best solver (`E_twotone/clg.py`, "percloop") to arbitrary layouts.

Both kernels reproduce the stored rim-only results exactly. For example, astronaut at 2000 lines gives 21.302 against `greedy_stop` 21.302.

The scorer renders at 0.1 mm with 1.5 mm nail heads drawn as dark discs, then applies the eye model at 1, 2 and 4 m.

## Results

All results use 0.2 mm thread on a 600 mm board, with the real-piece stop. Means are over the 11 test images; lincoln is held out and listed separately.

### Black on white

| layout | solver | budget | dL 2 m | dL 1 m | MS-SSIM | lines | thread m | lincoln |
|---|---|---|---|---|---|---|---|---|
| rim 240 | greedy | 2000 | 21.29 | 23.35 | 0.647 | 1918 | 1044 | 28.27 |
| rim 240 + 2 rings (72@0.7 r, 36@0.4 r) | greedy | 2000 | 20.73 | 22.83 | 0.627 | 1983 | 1015 | 28.75 |
| rim 240 + 60 ring @0.5 r | greedy | 2000 | 21.16 | 23.23 | 0.633 | 1980 | 1047 | 28.48 |
| rim 240 | greedy | 4000 | 13.63 | 15.79 | 0.677 | 3073 | 1603 | 12.46 |
| rim 240 + 2 rings | greedy | 4000 | 12.55 | 14.68 | 0.669 | 3334 | 1600 | 13.50 |
| rim 240 + 60 ring | greedy | 4000 | 13.40 | 15.54 | 0.664 | 3198 | 1605 | 13.05 |
| rim 240 | best solver | 4000 | 13.47 | 15.72 | 0.670 | 3072 | 1619 | 12.14 |
| rim 240 + 2 rings | best solver | 4000 | 12.25 | 14.49 | 0.667 | 3361 | 1594 | 13.22 |
| per-image choice (predicted) | greedy | 4000 | **12.34** | – | – | – | – | 12.46 |

Per image at 4000 lines (greedy), rim 240 vs 2 rings:

| image | rim 240 | 2 rings |
|---|---|---|
| astronaut | 11.87 | 11.37 |
| bust | 10.91 | 10.12 |
| cameraman | 12.62 | 12.37 |
| cat | 8.19 | 8.98 |
| coins | 15.74 | 17.09 |
| eagle | 13.09 | 13.10 |
| flat | 6.57 | 5.31 |
| fog | 2.57 | 2.62 |
| horse | 19.83 | 15.47 |
| logo | 25.24 | 18.20 |
| rings | 23.34 | 23.40 |

**Per-image choice.** The solver predicts each layout's physical dL at its own stop. Those predictions are within 0.05–0.3 of the actual values. Picking the layout with the lower prediction gives 12.34, against a best-of-two oracle of 12.34.
- It picks rim-only for cat, coins, rings, fog and lincoln.
- It picks the rings for the rest.

So the choice is free and safe, but it only helps where the rings help.

### Black on white, layout sweep (4 dev images, 4000 lines, greedy)

Names ending in "clearance ignored" are not buildable; they show what blocked chords cost.

| layout | nails | dL 2 m |
|---|---|---|
| rim 240 + 240 inner, clearance ignored | 480 | 12.09 |
| rim 240 + grid 40 mm, clearance ignored | 403 | 12.36 |
| rim 240 + 2 rings, clearance ignored | 348 | 12.45 |
| rim 240 + 2 rings | 348 | 13.23 |
| rim 360 | 360 | 13.41 |
| rim 240 + 120 dark-spot nails (adaptive) | 360 | 13.49 |
| rim 240 + 60 ring | 300 | 13.54 |
| rim 240 + grid 40 mm | 403 | 13.59 |
| rim 240 + 240 inner | 480 | 13.86 |
| rim 240 | 240 | 13.91 |
| rim 180 + 60 ring (240 nails in total) | 240 | 14.65 |

- **Nail heads:** removing the 1.5 mm heads changes dL by 0.00–0.05 in every layout, so the heads are not the problem.
- **Fine pins:** 0.8 mm pins with 0.6 mm clearance recover part of the gain on 3 dev images; coins was not run.
- **Equal nail count:** moving 60 nails from the rim to the interior makes things worse (+0.7).

### Two-tone (black + white thread on mid grey)

| layout | solver | budget | dL 2 m | dL 1 m | MS-SSIM | lines | thread m | solve s | lincoln |
|---|---|---|---|---|---|---|---|---|---|
| rim 240 | greedy | 2000 | 14.98 | 16.44 | 0.653 | 1991 | 952 | 6 | 13.80 |
| rim 240 + 2 rings | greedy | 2000 | 14.84 | 16.28 | 0.661 | 2000 | 860 | 6 | 12.27 |
| rim 240 | greedy | 4000 | 11.75 | 13.20 | 0.712 | 3772 | 1755 | 6 | 11.70 |
| rim 240 + 2 rings | greedy | 4000 | 11.02 | 12.43 | 0.745 | 3873 | 1547 | 6 | 8.74 |
| rim 240 (stored E_twotone) | best solver | 4000 | 11.18 | 13.00 | 0.709 | 3945 | 1895 | 96 | 11.44 |
| rim 240 + 2 rings | best solver | 4000 | **10.51** | 12.32 | 0.736 | 4000 | 1638 | 60 | **8.30** |

On the 4 dev images with greedy, more interior nails keep helping in two-tone:

| layout | dL 2 m |
|---|---|
| rim 240 | 12.55 |
| rim 360 | 11.91 |
| rim 240 + 60 ring | 11.83 |
| rim 240 + 2 rings | 11.57 |
| rim 240 + grid 40 mm | 11.38 |
| rim 240 + 240 inner | 11.32 |

Here interior nails beat extra rim nails at a similar count.

**Why two-tone differs.** In two-tone the background is grey, and both lightening and darkening need local control. Short chords anchored inside the board give that control. In black on white the gain is outweighed by the rim chords that interior nails block.

## What the eye sees

Contact sheets show rim-only next to 2 rings, with a 2 m view, a 1 m crop and a raw 120 mm crop around an interior nail:
- `sheet_2ring_4000.jpg`: black on white (astronaut, horse, cat);
- `sheet_tt_2ring_4000.jpg`: two-tone (lincoln, astronaut, cat).

- **Two-tone lincoln and cat:** clearly sharper. The eyes, brow, nose and mouth read much better, and the swept white streaks of rim-only two-tone are mostly gone.
- **Scalloped teeth:** a new artefact. Runs of short chords between neighbouring ring nails show as sawtooth edges, on lincoln's forehead and the astronaut's helmet edge. It is visible at 1 m and faint at 2 m. A minimum chord length or an angle rule for ring-to-ring chords would probably remove it; this was not tried.
- **Nail heads:** invisible at 2 m; visible as specks in the 1 m and raw crops.
- **Cat, black on white:** a lighter blotch around the nose where blocked rim chords left a hole.

## Costs

- **Holes:** +108 holes (+45%) for two rings. They must be placed to well under 1 mm to keep the 1.2 mm clearance. Adaptive layouts need a different template per picture.
- **Wraps:** about 9 per interior nail in two-tone (up to about 29), and 3–11 in black on white (up to 40 on horse).
- **Thread and lines:** in two-tone the line count is the same or higher, but thread length is 13–14% lower.
- **Threading:** the path passes through interior nails, so threading is less of a simple circuit.

## Dead ends

- **Black on white with fixed rings, a grid or dense interior nails:** a loss on photographs (cat, coins, lincoln).
- **Image-adaptive dark-spot nails:** worse than fixed rings except on horse, with about 21 wraps per interior nail.
- **Replacing rim nails with interior nails at the same total:** worse.

## Rerun

All commands run from `experiments/bakeoff/W1_geometry/` with `NUMBA_NUM_THREADS=1`:

```
python run.py rim240+2ring,rim240+in60 full full                     # black on white, greedy + stop
python run_tt.py rim240,rim240+2ring full tt_full                    # two-tone, greedy
python run_clg.py rim240,rim240+2ring full clg_full                  # best solver, black on white
W1_SETUP=two-tone python run_clg.py rim240+2ring full clgtt_full     # best solver, two-tone
python choose.py rim240+2ring                                        # per-image layout choice
python summ_full.py                                                  # tables
W1_SETUP=two-tone python sheet.py rim240+2ring 4000 out.jpg lincoln,astronaut,cat
```

Optional environment variables for `run.py`:
- `W1_CLEAR=0` ignores the clearance rule;
- `W1_HEAD=0.4` uses fine heads.

## Verdict for the recommendation

Interior nails are the **second materials-side lever for two-tone**, after toning the board itself. They are worth −0.67 dL with the best solver, and they gave the largest single improvement on the held-out portrait seen in the bake-off.

They are not part of the default build, for three reasons:
- the extra drilling has to be precise;
- the scalloped-teeth artefact has not been fixed;
- in black on white they hurt photographs.

They are recorded as an option in the "fewer compromises, more effort" direction, and a minimum-chord-length rule to remove the scallops is listed as follow-up.
