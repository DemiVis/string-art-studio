## dL at 2 m per image (lower is better)

| image | app | classic | two-tone | two-tone-wk | light-two-tone | white-two-tone | auto | auto120 | auto chose |
|---|---|---|---|---|---|---|---|---|---|
| astronaut | 12.30 | 11.87 | 10.44 | 10.82 | 10.03 | 10.83 | 10.44 | 10.44 | two-tone |
| cameraman | 13.58 | 12.62 | 9.21 | 11.07 | 9.75 | 12.15 | 9.21 | 9.21 | two-tone |
| bust | 11.73 | 10.91 | 8.96 | 9.49 | 9.23 | 10.28 | 8.96 | 8.96 | two-tone |
| cat | 9.49 | 8.19 | 6.02 | 4.01 | 5.27 | 8.19 | 4.01 | 4.01 | two-tone-wk |
| eagle | 14.17 | 13.09 | 9.11 | 11.33 | 10.90 | 13.09 | 9.11 | 9.11 | two-tone |
| horse | 19.82 | 20.44 | 20.63 | 21.46 | 19.01 | 16.51 | 16.51 | 16.51 | white-two-tone |
| logo | 25.25 | 25.97 | 21.78 | 23.08 | 20.92 | 20.08 | 20.92 | 20.92 | light-two-tone |
| coins | 17.08 | 15.74 | 13.06 | 9.91 | 11.74 | 15.74 | 9.91 | 9.91 | two-tone-wk |
| rings | 23.18 | 25.25 | 25.01 | 24.62 | 24.67 | 23.63 | 23.63 | 23.63 | white-two-tone |
| flat | 7.36 | 6.58 | 3.29 | 3.25 | 2.73 | 3.07 | 2.73 | 3.07 | light-two-tone |
| fog | 4.49 | 2.57 | 1.61 | 1.56 | 1.36 | 3.86 | 1.36 | 1.56 | light-two-tone |
| lincoln (held out) | 13.60 | 12.46 | 11.79 | 8.64 | 9.75 | 12.46 | 8.64 | 8.64 | two-tone-wk |

## Means over the 11 test images

| method | dL 1 m | dL 2 m | dL 4 m | MS-SSIM 2 m | dL 2 m, at most 1000 / 2000 / 3000 lines | lines | thread m | build h | solve s |
|---|---|---|---|---|---|---|---|---|---|
| app | 16.50 | 14.41 | 12.24 | 0.664 | 30.1 / 21.6 / 16.9 | 3064 | 1551 | 3.0 | 2.4 |
| classic | 15.93 | 13.93 | 12.01 | 0.681 | 29.9 / 21.3 / 16.7 | 3230 | 1683 | 3.1 | 3.5 |
| two-tone | 13.20 | 11.74 | 10.41 | 0.713 | 19.1 / 15.0 / 12.8 | 3800 | 1759 | 3.7 | 10.7 |
| two-tone-wk | 13.47 | 11.87 | 10.37 | 0.738 | 19.2 / 15.1 / 13.0 | 4000 | 1825 | 3.9 | 10.7 |
| light-two-tone | 12.96 | 11.42 | 9.98 | 0.739 | 21.3 / 16.1 / 12.9 | 3873 | 1849 | 3.8 | 11.3 |
| white-two-tone | 14.36 | 12.49 | 10.72 | 0.727 | 29.9 / 21.2 / 15.8 | 3945 | 1985 | 3.8 | 10.6 |
| auto | 12.16 | 10.62 | 9.23 | 0.749 | 17.2 / 13.5 / 11.6 | 3887 | 1858 | 3.8 | 46.8 |
| auto120 | 12.28 | 10.67 | 9.23 | 0.744 | 18.8 / 14.0 / 11.8 | 4000 | 1934 | 3.9 | 27.0 |

## Against the app (dL at 2 m, 11 images)

| method | mean change | images better | images worse |
|---|---|---|---|
| classic | -0.47 (-3.3 %) | 8 | 3 |
| two-tone | -2.67 (-18.5 %) | 9 | 2 |
| two-tone-wk | -2.53 (-17.6 %) | 9 | 2 |
| light-two-tone | -2.99 (-20.7 %) | 10 | 1 |
| white-two-tone | -1.91 (-13.3 %) | 10 | 1 |
| auto | -3.79 (-26.3 %) | 10 | 1 |
| auto120 | -3.74 (-26.0 %) | 10 | 1 |

## Auto choice over subsets of the presets (by predicted dL)

| presets left out | dL 2 m | MS-SSIM 2 m | held-out dL |
|---|---|---|---|
| (none) | 10.62 | 0.749 | 8.64 |
| two-tone | 10.85 | 0.755 | 8.64 |
| two-tone-wk | 10.90 | 0.736 | 9.75 |
| light-two-tone | 10.76 | 0.746 | 8.64 |
| white-two-tone | 10.93 | 0.748 | 8.64 |
| classic | 10.62 | 0.749 | 8.64 |
