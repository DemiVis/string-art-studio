# W4: ruin-and-recreate and local search, verified on the real piece (second wave)

*Study run by a subagent; saved here by the main session, which recomputed
the full-run means from `rows_two-tone.json` and `rows_classic.json` and
compared them image by image with the eye engine's own results.*

## Answer

**Search can add a little, but only when every move is checked on the
real piece.** It starts from the eye engine's result ("percloop") and
accepts a change only if the real rendered piece's eye-blurred error
drops. That removes annealing's winner's curse: the error the search
lowers matches the physical dL almost one for one (estimate 21.031 →
20.935; physical 21.066 → 20.975).

The gain is small. With 100 s of extra search per solve:

| set-up | budget | eye engine | + W4 | better than the eye engine |
|---|---|---|---|---|
| two-tone | 2000 | 14.60 | **14.55** | 11/11 |
| two-tone | 4000 | 11.18 | **11.12** | 11/11 |
| classic | 2000 | 21.17 | **21.10** | 11/11 |

That is about a fifth of the eye engine's own gain over the greedy, for
roughly double the solve time. No viewer would see it: the pieces are
indistinguishable at 2 m, and the difference map is scattered single
chords.

**Classic ruin-and-recreate is a dead end here.** That means ripping out a
stretch of 8-300 chords and regrowing it greedily. The eye engine's result
is a deep local optimum for it, and regrowing with the same greedy
reproduces nearly the same stretch. What works is the smallest
neighbourhood: replace one nail (its two chords) with the best of a few
candidates. Candidates are screened by first-order gain and verified on
the real piece.

## Method (`experiments/bakeoff/W4_lns/`)

**`lns.py`: the `LNS` class.** It keeps the real piece at 0.1 mm per
thread as a pair (P, Z): the product of the non-opaque chord factors, and
the count of fully blocking chords. That makes removing an opaque chord
exact, which `occlusion.RealPiece` cannot do. A numba kernel adds or
removes chords and updates the working-grid transmission and reflectance
incrementally (drift against a full render is 1e-14). It costs about 3-4
ms per chord.

There are two moves:
- **`move`:** segment ruin of L consecutive chords, random or centred on
  the worst error. The segment is rebuilt by the eye engine's greedy
  between the fixed end nails; the last two chords are chosen jointly so
  that the path reconnects. Optional gain noise.
- **`node_move` / `run_nodes`:** replace one interior nail by the best of
  the top-m first-order candidates, each tried on the real piece. Passes
  visit every node in random order. The candidate count escalates (2, 6,
  16) when a pass accepts almost nothing.

**Driver scripts:**
- `solve.py:lns_nodes` is the full-run entry: the eye engine, then 100 s
  of node descent.
- `curve.py` measures quality against time; `sheet.py` makes the contact
  sheet.

**Speed fix:** `np.dot` with multithreaded BLAS was ~10× slower on the
loaded machine, so `lns.py` pins BLAS to one thread.

## Quality against time (2000 lines, physical dL at 2 m; time on top of the eye engine)

| image | start | 30 s | 60 s | 120 s | 240-300 s |
|---|---|---|---|---|---|
| classic astronaut | 21.066 | 21.027 | 21.003 | 20.976 | 20.944 (300 s) |
| classic cat | 25.560 | 25.523 | 25.494 | 25.453 | 25.402 |
| classic horse | 19.679 | 19.660 | 19.644 | 19.629 | 19.622 |
| two-tone astronaut | 12.861 | 12.856 | 12.848 | 12.838 | 12.834 |
| two-tone cat | 6.009 | 5.957 | 5.941 | 5.917 | 5.888 |
| two-tone horse | 25.556 | 25.540 | 25.532 | 25.509 | 25.498 |

The curve is concave: 0.03-0.16 dL by 240-300 s, a mean of about 0.09.
The raw data is in `curve_nodes*.jsonl`. The classic astronaut row is
from a run whose log was not saved.

## Full run (11 images; lincoln held out)

| set-up | budget | eye engine | W4 | W4 MS-SSIM | extra s | lincoln: eye engine → W4 |
|---|---|---|---|---|---|---|
| two-tone | 2000 | 14.60 | 14.55 | 0.654 | 105 | 13.67 → 13.61 |
| two-tone | 4000 | 11.18 | 11.12 | 0.713 | 109 | 11.44 → 11.37 |
| classic | 2000 | 21.17 | 21.10 | 0.628 (eye engine 0.635) | 106 | 28.18 → 28.08 |

Classic at 4000 lines was not run.

## Dead ends

- **Segment ruin-and-recreate:** zero accepted gains in 100+ tries over
  L = 8-64, with greedy rebuilds, hindsight context and gain noise. It
  was not rerun at full speed after the BLAS fix, so this corner is only
  weakly tested.
- **Picking nodes by error mass instead of at random:** no difference.
- **Candidates per node:** 2 beats 4 and 8 per second of search.
- **Not tried:**
  - moves that change the chord count (relocate, or-opt);
  - re-stopping after the search.

## Rerun (from `experiments/bakeoff/`, `NUMBA_NUM_THREADS=1`)

```
W4_CACHE=1 python W4_lns/solve.py two-tone 2000 4000     # drop W4_CACHE=1 to recompute the eye engine first
W4_CACHE=1 python W4_lns/solve.py classic 2000
python W4_lns/curve.py two-tone cat 2000 240 2,6,16      # quality against time
python W4_lns/sheet.py ../../results/bakeoff/W4_lns/contact_two-tone_2000.jpg two-tone 2000 cat,astronaut
```

## Verdict

Local search verified on the real piece is the only search that helped
anywhere in this study. It gives a consistent -0.05 to -0.07 dL for about
100 s more, and up to -0.15 with more time. It fits a "spend more time
for a little more" setting, not the default. It confirms the main finding
from the other side: search pays only when it is judged by the real
piece through the eye, and even then the objective, not the search, does
most of the work.
