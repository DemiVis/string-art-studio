## Noise floor (same target, start nails 0 / 60 / 120 / 180)

| image | dL at starts 0, 60, 120, 180 | range | sd |
|---|---|---|---|
| astronaut | 11.89, 11.88, 11.89, 11.89 | 0.01 | 0.00 |
| cameraman | 12.59, 12.59, 12.59, 12.58 | 0.01 | 0.01 |
| bust | 10.89, 10.88, 10.90, 10.90 | 0.02 | 0.01 |
| cat | 8.16, 8.15, 8.16, 8.15 | 0.01 | 0.00 |
| eagle | 13.03, 13.05, 13.03, 13.07 | 0.04 | 0.02 |
| horse | 20.44, 20.43, 20.65, 20.64 | 0.22 | 0.12 |
| logo | 26.01, 26.01, 25.98, 25.95 | 0.06 | 0.03 |
| coins | 15.71, 15.71, 15.71, 15.71 | 0.00 | 0.00 |
| rings | 25.20, 25.21, 25.28, 25.24 | 0.08 | 0.04 |
| flat | 6.59, 6.60, 6.60, 6.59 | 0.01 | 0.01 |
| fog | 2.59, 2.59, 2.58, 2.59 | 0.02 | 0.01 |

mean sd 0.02 L*.

## Selection among solved edits

Predictor: solver at 60 px, 4000 lines, scored at 250 px. An edit is suggested only if its predicted gain > tau = 0.3 L*. Gains are full-solve dL_rmse (positive = better than unedited).


### framing

| image | chosen | predicted gain | actual gain | oracle edit | oracle gain | regret | noise sd |
|---|---|---|---|---|---|---|---|
| astronaut | (none) | +0.00 | +0.00 | (none) | +0.00 | 0.00 | 0.00 |
| cameraman | (none) | +0.00 | +0.00 | (none) | +0.00 | 0.00 | 0.01 |
| bust | (none) | +0.00 | +0.00 | (none) | +0.00 | 0.00 | 0.01 |
| cat | z0.9 | +0.73 | -0.07 | (none) | +0.00 | 0.07 | 0.00 |
| eagle | z1.3_ox0.1_oy0.1 | +0.61 | -0.37 | (none) | +0.00 | 0.37 | 0.02 |
| horse | z0.8 | +2.94 | +3.34 | z0.8 | +3.34 | 0.00 | 0.12 |
| logo | z0.8 | +3.78 | +4.13 | z0.8 | +4.13 | 0.00 | 0.03 |
| coins | z0.8 | +2.05 | +0.16 | z1.3_ox0.1_oy0.1 | +1.53 | 1.37 | 0.00 |
| rings | z0.8 | +3.77 | +4.15 | z0.8 | +4.15 | 0.00 | 0.04 |
| flat | z1.5 | +2.72 | +2.83 | z1.5 | +2.83 | 0.00 | 0.01 |
| fog | (none) | +0.00 | +0.00 | z1.3_ox0.1_oy0.1 | +0.11 | 0.11 | 0.01 |

mean actual gain +1.29, oracle +1.46, regret 0.18; picked the oracle edit on 7/11 images; made it worse on 2.

### tone

| image | chosen | predicted gain | actual gain | oracle edit | oracle gain | regret | noise sd |
|---|---|---|---|---|---|---|---|
| astronaut | (none) | +0.00 | +0.00 | (none) | +0.00 | 0.00 | 0.00 |
| cameraman | (none) | +0.00 | +0.00 | (none) | +0.00 | 0.00 | 0.01 |
| bust | (none) | +0.00 | +0.00 | (none) | +0.00 | 0.00 | 0.01 |
| cat | (none) | +0.00 | +0.00 | g0.85 | +0.04 | 0.04 | 0.00 |
| eagle | (none) | +0.00 | +0.00 | (none) | +0.00 | 0.00 | 0.02 |
| horse | (none) | +0.00 | +0.00 | b10 | +0.40 | 0.40 | 0.12 |
| logo | b10 | +0.39 | +0.75 | b10 | +0.75 | 0.00 | 0.03 |
| coins | (none) | +0.00 | +0.00 | g0.85 | +0.08 | 0.08 | 0.00 |
| rings | b10 | +1.21 | +1.49 | b10 | +1.49 | 0.00 | 0.04 |
| flat | (none) | +0.00 | +0.00 | s0.5 | +0.01 | 0.01 | 0.01 |
| fog | (none) | +0.00 | +0.00 | s1 | +0.00 | 0.00 | 0.01 |

mean actual gain +0.20, oracle +0.25, regret 0.05; picked the oracle edit on 6/11 images; made it worse on 0.

### region

| image | chosen | predicted gain | actual gain | oracle edit | oracle gain | regret | noise sd |
|---|---|---|---|---|---|---|---|
| astronaut | v0.3_ft0.5 | +0.57 | +0.55 | v0.3_ft0.5 | +0.55 | 0.00 | 0.00 |
| cameraman | v0.3_ft0.7 | +2.08 | +1.92 | v0.3_ft0.7 | +1.92 | 0.00 | 0.01 |
| bust | v0.3_ft0.7 | +0.97 | +1.06 | v0.3_ft0.7 | +1.06 | 0.00 | 0.01 |
| cat | v0.3_ft0.7 | +1.80 | +1.92 | v0.3_ft0.7 | +1.92 | 0.00 | 0.00 |
| eagle | bg1_bt0.6 | +2.23 | +3.02 | bg1_bt0.6 | +3.02 | 0.00 | 0.02 |
| horse | (none) | +0.00 | +0.00 | v0.3 | +0.06 | 0.06 | 0.12 |
| logo | v0.3_ft0.5 | +3.17 | +2.65 | v0.3_ft0.5 | +2.65 | 0.00 | 0.03 |
| coins | v0.3_ft0.7 | +3.04 | +3.12 | v0.3 | +3.27 | 0.15 | 0.00 |
| rings | v0.3 | +1.05 | +1.09 | v0.3 | +1.09 | 0.00 | 0.04 |
| flat | v0.3_ft0.5 | +1.01 | +0.78 | v0.3_ft0.5 | +0.78 | 0.00 | 0.01 |
| fog | (none) | +0.00 | +0.00 | v0.3_ft0.5 | +0.11 | 0.11 | 0.01 |

mean actual gain +1.47, oracle +1.49, regret 0.03; picked the oracle edit on 8/11 images; made it worse on 0.

### Finer zoom search (18 zooms 0.75..1.6, centred; chosen one fully solved)

Search cost ~15.7 s per image of single-core time (machine shared).

| image | chosen zoom | predicted dL | full-solve dL | unedited dL | gain | MS-SSIM (unedited) |
|---|---|---|---|---|---|---|
| astronaut | 1.00 | 11.61 | 11.89 | 11.89 | +0.00 | 0.664 (0.664) |
| cameraman | 0.95 | 12.73 | 12.57 | 12.59 | +0.02 | 0.664 (0.668) |
| bust | 0.95 | 10.58 | 10.53 | 10.89 | +0.36 | 0.746 (0.735) |
| cat | 0.90 | 8.45 | 8.23 | 8.16 | -0.07 | 0.751 (0.793) |
| eagle | 0.90 | 13.24 | 13.52 | 13.03 | -0.50 | 0.703 (0.708) |
| horse | 0.75 | 15.80 | 16.17 | 20.44 | +4.27 | 0.697 (0.649) |
| logo | 0.75 | 20.47 | 20.50 | 26.01 | +5.52 | 0.619 (0.562) |
| coins | 0.80 | 15.03 | 15.55 | 15.71 | +0.16 | 0.645 (0.704) |
| rings | 0.75 | 19.41 | 19.79 | 25.20 | +5.41 | 0.471 (0.424) |
| flat | 1.50 | 3.15 | 3.76 | 6.59 | +2.83 | 0.780 (0.738) |
| fog | 1.50 | 2.35 | 2.57 | 2.59 | +0.02 | 0.833 (0.836) |

mean gain +1.64 L* over 11 images.

### Rim-matched edge fade, chosen analytically (no search)

Edge fade 0.3 toward the predicted rim tone; judged on the untouched centre (keep_dL vs the unedited solve there). For comparison, the fixed grey fade v0.3_ft0.7 from eB3.

| image | predicted lines | rim ceiling L* | fade tone (sRGB) | centre dL unedited | centre dL faded | change | v0.3_ft0.7 change | dL vs edited (unedited solve: vs photo) |
|---|---|---|---|---|---|---|---|---|
| astronaut | 4000 | 69.9 | 0.67 | 13.23 | 12.83 | -0.40 | -0.35 | 11.35 (11.89) |
| cameraman | 4000 | 69.9 | 0.67 | 12.65 | 10.78 | -1.87 | -1.92 | 10.90 (12.59) |
| bust | 4000 | 69.9 | 0.67 | 12.41 | 11.28 | -1.13 | -1.06 | 10.50 (10.89) |
| cat | 4000 | 69.9 | 0.67 | 7.44 | 5.56 | -1.87 | -1.92 | 5.20 (8.16) |
| eagle | 4000 | 69.9 | 0.67 | 15.84 | 14.65 | -1.18 | -1.20 | 12.73 (13.03) |
| horse | 1740 | 85.8 | 0.84 | 20.97 | 20.83 | -0.13 | -0.04 | 19.18 (20.44) |
| logo | 2561 | 79.7 | 0.77 | 24.26 | 22.57 | -1.69 | -2.10 | 23.54 (26.01) |
| coins | 4000 | 69.9 | 0.67 | 14.91 | 11.87 | -3.04 | -3.12 | 10.59 (15.71) |
| rings | 3167 | 75.5 | 0.73 | 26.29 | 25.98 | -0.31 | -0.19 | 21.57 (25.20) |
| flat | 2430 | 80.7 | 0.78 | 4.93 | 4.83 | -0.10 | -0.44 | 6.12 (6.59) |
| fog | 1655 | 86.4 | 0.85 | 2.67 | 2.71 | +0.04 | -0.02 | 2.67 (2.59) |

mean centre change -1.06 L* (10/11 better, 0 worse); fixed ft0.7: -1.12.
