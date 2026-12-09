| config | n | dL@1000 | dL@2000 | dL@4000 | dL_rmse@1m@4000 | ms@4000 | best_dL | best_k | stopped_at | max_wraps@4000 | min_spacing_mm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform | 4 | 27.19 | 18.73 | 11.77 | 13.57 | 0.711 | 10.82 | 3224 | 3490 | 30 | 7.9 |
| jitter 0.25 | 4 | 27.31 | 18.83 | 11.81 | 13.62 | 0.716 | 10.88 | 3222 | 3479 | 32 | 4.1 |

| config | mean d(dL@4000) vs uniform | wins | mean d(best dL) | wins |
|---|---|---|---|---|
| jitter 0.25 | +0.04 | 2/4 | +0.06 | 2/4 |

