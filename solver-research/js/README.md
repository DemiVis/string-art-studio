# The eye engine in JavaScript

`eyeengine.mjs` is a port of the Python eye engine (`sart/closedloop.py` and
what it uses from `geometry`, `layers`, `physics`, `perceptual` and
`occlusion`) to one dependency-free ES module. It runs in Node 18+ and in a
module Web Worker. The engine is a joint greedy over threads: each step lays
the chord that most lowers the eye-blurred L* error of the real piece
(opaque thread of its real width at <= 0.1 mm), and the plan is cut at the
lowest perceived-error checkpoint. It is grey only, like the Python.

```js
import { solve, prefix, nailAngles } from './eyeengine.mjs';

const problem = {
  target,                      // S*S sRGB grey in [0, 1], row-major, already square and resized
  setup: { board: 0.20, threads: [0.0056, 0.80],      // linear reflectances, bottom first
           nails: 240, diameter_mm: 600, thread_mm: 0.2, min_gap: 8, working_px: 250 },
  angles: nailAngles(240),     // radians; jittered layouts: the caller's angles
};
const r = solve(problem, { maxLines: 4000 });   // gradEvery 4, checkEvery 100, hiresMm 0.1, distanceMm 2000
// r = {paths, order, gains, checkpoints, best}: per thread its nails (start first), the
// thread of each chord in solve order, predicted gains, [lines, perceived dL] checkpoints,
// and the line count at the lowest checkpoint
const plan = prefix(r.paths, r.order, r.best);  // the plan, cut where it looked best
```

An optional `onProgress(lines, dL)` is called at every checkpoint. If it
returns `false`, the solve stops there and returns what it has, with
`stopped: true`; `best` is then the best checkpoint so far.

Other behaviour:
- `solve` rejects bad input before allocating anything: non-integer
  intervals, `hiresMm <= 0`, a target that is the wrong size or outside
  [0, 1].
- `estimateMemory(setup, {hiresMm})` gives the bytes of the large buffers
  beforehand.
- The module also exports building blocks (`layerProblem`, `Perceptual`,
  `RealPiece`, `FFT`, `EyeBlur`, ...). They exist for the check script and
  are not a stable API.
- The Python's `starts` and `weights` options are not ported.
- An `FFT` instance keeps scratch buffers, so use one per worker.

## How it matches the Python

- **Bit for bit:** the chord cache, the real-piece render and its read-back,
  and every gain except for the gradient's last bits.
  - Nail positions use a correctly rounded `cos`/`sin` (double-double). V8's
    `Math.cos`/`Math.sin` differ from glibc on 3 to 4 % of nail angles.
  - glibc and numpy are not always correctly rounded either: about 0.26 %
    of random angles differ by one ulp, and 0.1 % of nail positions after
    `0.5 + 0.5 cos`. No nail in the test cases is affected.
  - The Python reference can itself vary by machine (numpy may use SIMD
    cos/sin; the hypot port assumes glibc >= 2.35). On another layout or
    machine a nail can therefore differ by one ulp. `--py-trig` (feed
    Python's own nail positions) separates that from a porting error.
  - `hypot` is glibc's algorithm, which numba calls. It matched glibc on
    400 000 random pairs.
- **The eye blur:** this is a float64 FFT written here (mixed radix
  4/2/3/5/p, with Bluestein for large prime factors). It is not numpy's
  pocketfft, so `t_view`, `g`, `s` and the checkpoint dL differ in the last
  bits (about 1e-15 of their scale).
- **Defaults:** `gradEvery` 4 with a float64 gradient. These are the
  bake-off settings, `closedloop.solve(grad_every=4, fast_grad=False)`.
  - Since commit 34184ae the Python defaults are `grad_every=1,
    fast_grad=True` (float32 FFTs). `gradEvery: 1` works here as well, but
    in float64. On cases a and b its paths are identical to Python's
    `grad_every=1` with either gradient.
  - The exporter pins `grad_every=4, fast_grad=False`.

## Running the check

```sh
cd solver-research
python tools/export_problem.py a                 # a, b, c, a1, a3; dumps to scratch/eyeengine/<case>/ (gitignored)
node js/check_eyeengine.mjs scratch/eyeengine/a --score
```

`export_problem.py` writes the following:
- the problem (`problem.json`);
- stage dumps (`ref.json` plus raw `*.bin`);
- the Python solve (`py_solve.json`, run in a fresh process with its time
  and peak memory).

The checker:
- compares the stages;
- runs the JS solve in a fresh Node process and compares the paths;
- with `--score`, scores both solves with the bake-off's physical score
  (`experiments/bakeoff/common.py`);
- with `--py-trig`, feeds Python's nail positions to the engine, to
  separate libm rounding from porting errors.

It exits non-zero if any check fails. Its tolerances are guards, far
looser than what is observed.

`export_problem.py` pins the bake-off settings by default.
`--grad-every 1 --fast-grad` compares against the Python defaults instead
(float32 gradient). Case a at 300 lines then still gives identical paths,
with gains within 4e-6.

The cases:

| Case | Preset | Image | Nails | Px | Board | Thread | Lines |
|---|---|---|---|---|---|---|---|
| a | two-tone | cat | 120 | 80 | 300 mm | 0.3 mm | 300 |
| b | two-tone | cat | 240 | 250 | 600 mm | 0.2 mm | 1000 |
| c | two-tone-wk, the standard build (jitter 0.25, seed 0) | lincoln | 360 | 250 | 600 mm | 0.3 mm | 3000 |

a1 and a3 are case a with one thread (classic) and with three (black,
light grey 0.45 and white on grey). They cover the one- and many-thread code
paths.

## Results (2026-12-10)

| | a | a1 | a3 | b | c |
|---|---|---|---|---|---|
| nail positions, chord cache (off, idx, cov, len, scaled cov, allowed, circle) | identical | identical | identical | identical | identical |
| `t_view` max abs diff (L*/100) | 8e-16 | 3e-15 | 8e-16 | 2e-15 | 2e-15 |
| `terms`: g max diff / max \|g\| (elementwise, \|g\| > 1e-3 max) | 1.4e-15 (4e-13) | 2.8e-15 (1.5e-13) | 1.5e-15 (4e-13) | 2.7e-15 (3e-13) | 3.4e-15 (4e-13) |
| `terms`: s max diff / max s | 1.7e-15 | 1.2e-15 | 1.3e-15 | 1.7e-15 | 1.5e-15 |
| RealPiece after 120 fixed chords (touched pixels, hi-res buffers, Tw, R) | identical | identical | identical | identical | identical |
| paths (all lines) | identical | identical | identical | identical | identical |
| gains max rel diff | 2e-14 | 1e-15 | 3e-14 | 1e-14 | 1e-14 |
| checkpoint dL max abs diff | 2e-14 | 6e-14 | 2e-14 | 4e-14 | 1e-13 |
| best (JS = Python) | 300 | 300 | 300 | 1000 | 3000 |
| physical dL at 2 m (JS = Python) | 6.8658 | 37.6638 | 6.6852 | 7.2930 | 7.2038 |

In every case the best checkpoint is the last one, so the stop itself was
not exercised. `best` is the same argmin in both.

**Timing and memory.** One core; another experiment job was using 1 to 2 of
the 4 cores. Each figure is over four runs, and includes building the
problem (chord cache) and the setup. The repeat timings came from an ad hoc
script; the checker reports one run's time and peak memory.

| | Node 22 (JS) | Python 3.13 + numba |
|---|---|---|
| b: s per 1000 lines | 9.1 to 10.6 (median 9.2) | 7.6 to 8.3 (median 7.8) |
| c: s per 1000 lines | 8.5 to 9.4 (median 8.8) | 7.3 to 7.4 |
| b: peak RSS | 427 to 453 MB | 539 MB |
| c: peak RSS | 544 MB | 651 MB |
| b with `gradEvery` 1: s per 1000 lines | 26.4 (float64) | 19.0 (float64), 10.5 (float32, the new default) |

- Most of the memory is the real piece: one float32 buffer per thread, 144 MB
  each at 600 mm and 0.1 mm.
- About half of the JS time is the eye blur. A blur is a 500 x 500 FFT pair,
  and a gradient refresh takes about 18 ms against numpy's 14 ms. The rest
  is the gain scan, the real-piece render and the read-back, all at about
  numba speed.

## What a browser integration still needs

- **Image input:** decode, centre-crop, convert to grey in linear light, and
  resize to `working_px`. Python uses `solver._square_grey` with PIL Lanczos,
  so a JS resize gives a slightly different target and therefore a
  different, equally valid, plan.
- **Nail angles:** jitter has to be applied by the caller. The Python
  `Setup.angles()` uses numpy's PCG64 generator. To reproduce a Python plan,
  pass its angles (`Plan.to_json()` has them in degrees, rounded).
- **The set-up chooser:** `solver.choose_setup` ranks presets with the fast
  model engine (`layers.joint_greedy`), which is not ported.
- **A Web Worker wrapper:** a message protocol (problem in; progress and
  result out), with `onProgress` forwarded by `postMessage`.
  - `solve` is synchronous, so a cancel message cannot arrive while it
    runs. Either share a flag (a `SharedArrayBuffer` read in `onProgress`,
    which returns `false` to stop with the partial result), or terminate
    the worker and lose the run.
  - Progress comes only every `checkEvery` lines.
  - The result is plain arrays and numbers, so it structured-clones.
  - The module was run once in a Node worker thread during development;
    that test is not in the repository.
- **Memory:** about 300 MB of typed arrays for a two-thread 600 mm board.
  That is fine on desktops, tight on phones. For threads of 0.3 mm or wider,
  `hiresMm: 0.15` cuts the real piece to about 44 %, and the Python study
  found no measurable loss. The hi-res pixel is also capped at half the
  thread width, so 0.2 mm thread stays at 0.1 mm.
- **Speed:** to make `gradEvery: 1` affordable, the blur needs to be faster,
  for example a WASM SIMD FFT. A float32 FFT in plain JS would not help,
  since JS arithmetic is float64.
