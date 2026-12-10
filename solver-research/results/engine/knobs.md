Mean over astronaut, cat, coins, horse, lincoln (standard build, 3000 lines). 'default' is the bake-off's setting; 'fast1' is sart's default since. Solve times were measured under different machine loads; back to back on an idle machine (cat): default 28.7 s, fast4 18.2 s, fast1 34.3 s, grad1 68.6 s.

| variant | dL 2 m | dL 1 m | MS-SSIM | solve s | peak MB | better than default |
|---|---|---|---|---|---|---|
| default | 8.03 | 10.08 | 0.766 | 49 | 633 | 0/5 |
| grad1 | 7.87 | 9.92 | 0.778 | 119 | 633 | 5/5 |
| grad16 | 8.35 | 10.37 | 0.741 | 31 | 633 | 1/5 |
| hires015 | 8.01 | 10.07 | 0.766 | 55 | 481 | 3/5 |
| px200 | 8.05 | 10.10 | 0.764 | 37 | 597 | 1/5 |
| modelstate | 8.11 | 10.16 | 0.762 | 52 | 1045 | 0/5 |
| greedy | 8.52 | 10.26 | 0.769 | 17 | 632 | 1/5 |
| fast4 | 8.03 | 10.08 | 0.766 | 21 | 633 | 0/5 |
| fast1 | 7.87 | 9.92 | 0.778 | 35 | 632 | 5/5 |
