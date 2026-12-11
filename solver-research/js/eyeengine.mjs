// The eye engine: a JavaScript port of solver-research/sart/closedloop.py.
//
// A joint greedy over several threads (layers) on one board. Each step lays
// the single chord, among every thread's next moves, that most lowers the
// eye-blurred L* error of the *real* piece (opaque thread of its real width,
// rendered at <= 0.1 mm and read back onto the working grid). Every
// `checkEvery` chords it records the perceived L* RMSE of the real piece; the
// plan is best cut at the lowest checkpoint (`best`).
//
//   import { solve, prefix } from './eyeengine.mjs';
//   const r = solve(problem, { maxLines: 3000 });
//   const paths = prefix(r.paths, r.order, r.best);   // the plan, cut at its best
//
// problem = {
//   target: S*S sRGB grey values in [0, 1], row-major (already square, S = working_px),
//   setup:  { board, threads: [bottom, ..., top] (linear reflectances), nails,
//             diameter_mm, thread_mm, min_gap, working_px },
//   angles: nail angles in radians (nails of them; any jitter already applied),
//   xy01:   optional {x, y} nail centres in [0, 1] board coordinates, used
//           instead of cos/sin of the angles (the cross-check injects
//           Python's own values with it),
// }
//
// Grey only. No dependencies: runs in Node 18+ and in a Web Worker. Names
// follow the Python (module, function) so the two read side by side. The
// port reproduces the Python bit for bit wherever Python is deterministic
// IEEE arithmetic (chord cache, real-piece render and read-back; nail
// positions use correctly rounded cos/sin, which libm matches on all but
// ~0.1 % of nail positions, so on another layout or machine a nail can
// differ by one ulp: see js/README.md); the eye
// blur uses its own float64 FFT, so the gradient differs from numpy's in
// the last bits (~3e-15 of its scale). The defaults (gradEvery 4, float64
// gradient) are the bake-off's settings, Python's
// closedloop.solve(grad_every=4, fast_grad=False); gradEvery = 1 matches
// Python's grad_every=1 the same way.

// ── exact and correctly rounded arithmetic ──────────────────────────────
// Nail positions must match Python's to the last bit, or a few chords land
// one pixel over. V8's Math.cos/sin differ from glibc's on 3-4 % of nail
// angles (either can be 1 ulp off), and engines differ among themselves.
// So cos and sin are computed here in double-double and rounded once
// (correctly rounded; glibc agrees on all but ~0.1 % of angles), and hypot
// is glibc's own algorithm, which numba calls.

const SPLIT = 134217729; // 2^27 + 1: Veltkamp splitting constant

/** a + b = s + e exactly (Knuth). */
function twoSum(a, b) {
  const s = a + b;
  const bb = s - a;
  return [s, (a - (s - bb)) + (b - bb)];
}

/** a + b = s + e exactly, given |a| >= |b|. */
function fastTwoSum(a, b) {
  const s = a + b;
  return [s, b - (s - a)];
}

/** a * b = p + e exactly (Dekker, no FMA needed). */
function twoProd(a, b) {
  const p = a * b;
  let t = SPLIT * a;
  const ah = t - (t - a), al = a - ah;
  t = SPLIT * b;
  const bh = t - (t - b), bl = b - bh;
  return [p, ((ah * bh - p) + ah * bl + al * bh) + al * bl];
}

/** double-double + double */
function ddAdd(x, d) {
  const [s, e] = twoSum(x[0], d);
  return fastTwoSum(s, e + x[1]);
}

/** double-double + double-double, unnormalised (s, e) */
function twoSumDD(x, y) {
  const [s, e] = twoSum(x[0], y[0]);
  return [s, e + x[1] + y[1]];
}

/** double-double * double-double */
function ddMul(x, y) {
  const [p, e] = twoProd(x[0], y[0]);
  return fastTwoSum(p, e + (x[0] * y[1] + x[1] * y[0]));
}

/** double-double / double */
function ddDiv(x, d) {
  const q = x[0] / d;
  const [p, e] = twoProd(q, d);
  return fastTwoSum(q, (((x[0] - p) - e) + x[1]) / d);
}

// pi/2 as an unevaluated sum of three doubles (exact to ~1e-49)
const PIO2 = [1.5707963267948966, 6.123233995736766e-17, -1.4973849048591698e-33];

/** [cos a, sin a], correctly rounded (unless within ~1e-30 relative of a
 * halfway case): a is reduced by k pi/2 in double-double, then summed as
 * Taylor series in double-double and rounded once. Meant for moderate |a|
 * (nail angles); costs a few microseconds. */
export function cosSin(a) {
  const k = Math.round(a / PIO2[0]);
  let r = [a, 0];
  for (const c of PIO2) {                      // r = a - k (pi/2), each product exact
    const [p, e] = twoProd(k, c);
    r = ddAdd(ddAdd(r, -p), -e);
  }
  const r2 = ddMul(r, r);
  let sinS = r, term = r;                      // sin r = r - r^3/3! + r^5/5! - ...
  for (let i = 2; i < 40; i += 2) {
    term = ddDiv(ddMul(term, r2), -(i * (i + 1)));
    sinS = fastTwoSum(...twoSumDD(sinS, term));
    if (Math.abs(term[0]) < 1e-34 * Math.abs(sinS[0]) || term[0] === 0) break;
  }
  let cosS = [1, 0];                           // cos r = 1 - r^2/2! + r^4/4! - ...
  term = [1, 0];
  for (let i = 1; i < 40; i += 2) {
    term = ddDiv(ddMul(term, r2), -(i * (i + 1)));
    cosS = fastTwoSum(...twoSumDD(cosS, term));
    if (Math.abs(term[0]) < 1e-34 * Math.abs(cosS[0]) || term[0] === 0) break;
  }
  const c = cosS[0] + cosS[1], s = sinS[0] + sinS[1];
  switch (((k % 4) + 4) % 4) {                 // a = r + k pi/2
    case 0: return [c, s];
    case 1: return [-s, c];
    case 2: return [-c, -s];
    default: return [s, -c];
  }
}

/** sqrt(x^2 + y^2) exactly as glibc >= 2.35 computes it (e_hypot.c without
 * FMA; Borges, "An improved algorithm for hypot(a, b)"): a square root
 * and one correction step, < 0.8 ulp. numba's math.hypot and np.hypot call
 * glibc's, and this matched them on 400 000 random pairs. Finite inputs of
 * moderate size only (no rescaling for huge or tiny values). */
export function hypot(x, y) {
  x = Math.abs(x);
  y = Math.abs(y);
  const ax = x < y ? y : x, ay = x < y ? x : y;
  if (ay <= ax * 2 ** -54) return ax + ay;
  let h = Math.sqrt(ax * ax + ay * ay), t1, t2;
  if (h <= 2.0 * ay) {
    const delta = h - ay;
    t1 = ax * (2.0 * delta - ax);
    t2 = (delta - 2.0 * (ax - ay)) * delta;
  } else {
    const delta = h - ax;
    t1 = 2.0 * delta * (ax - 2.0 * ay);
    t2 = (4.0 * delta - ay) * ay + delta * delta;
  }
  return h - (t1 + t2) / (2.0 * h);
}

/** Python's round(): half to even. */
function pyRound(v) {
  const f = Math.floor(v), d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

// ── geometry.py ──────────────────────────────────────────────────────────
export const DEFAULT_OFFSET = -Math.PI / 2;    // nail 0 at the top

/** Uniform nail angles, as geometry.nail_angles. */
export function nailAngles(n, offset = DEFAULT_OFFSET) {
  return Array.from({ length: n }, (_, i) => offset + (2.0 * Math.PI * i) / n);
}

/** Nail centres in normalised [0, 1] board coordinates: {x, y}. */
export function nailXY01(angles) {
  const n = angles.length, x = new Float64Array(n), y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const [c, s] = cosSin(angles[i]);
    x[i] = 0.5 + 0.5 * c;
    y[i] = 0.5 + 0.5 * s;
  }
  return { x, y };
}

export function edgeId(i, j, n) {
  if (i > j) { const t = i; i = j; j = t; }
  return (i * (2 * n - i - 1)) / 2 + (j - i - 1);
}

export function nailGap(i, j, n) {
  const d = Math.abs(i - j);
  return Math.min(d, n - d);
}

/** ends[2e], ends[2e+1] = (i, j), i < j, in the cache's enumeration order. */
export function edgeTable(n) {
  const ends = new Int32Array(n * (n - 1));
  let e = 0;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { ends[e++] = i; ends[e++] = j; }
  return ends;
}

/** Xiaolin Wu line exactly as the app worker's wuLine (and geometry._wu):
 * writes flat pixel indices and byte coverage from position w (unless
 * idx is null, which only counts); returns the new w. */
function wu(x0, y0, x1, y1, W, H, idx, cov, w) {
  const steep = Math.abs(y1 - y0) > Math.abs(x1 - x0);
  let t;
  if (steep) { t = x0; x0 = y0; y0 = t; t = x1; x1 = y1; y1 = t; }
  if (x0 > x1) { t = x0; x0 = x1; x1 = t; t = y0; y0 = y1; y1 = t; }
  const dx = x1 - x0;
  const grad = dx === 0 ? 0.0 : (y1 - y0) / dx;
  const xs = Math.floor(x0 + 0.5), xe = Math.floor(x1 + 0.5);   // JS Math.round, as Python's _js_round
  let inter = y0 + grad * (xs - x0);
  for (let x = xs; x <= xe; x++) {
    const yi = Math.floor(inter);
    const f = inter - yi;
    if (1 - f > 0.004) {
      const px = steep ? yi : x, py = steep ? x : yi;
      if (px >= 0 && px < W && py >= 0 && py < H) {
        if (idx) { idx[w] = py * W + px; cov[w] = Math.trunc((1 - f) * 255); }
        w++;
      }
    }
    if (f > 0.004) {
      const px = steep ? yi + 1 : x, py = steep ? x : yi + 1;
      if (px >= 0 && px < W && py >= 0 && py < H) {
        if (idx) { idx[w] = py * W + px; cov[w] = Math.trunc(f * 255); }
        w++;
      }
    }
    inter += grad;
  }
  return w;
}

/** geometry.ChordCache: CSR table of every chord's anti-aliased pixels.
 * off[e]..off[e+1] index idx (flat pixel) and cov (coverage * 255);
 * len[e] is the chord's length in pixels (float32, as Python stores it). */
function chordCache(n, size, px, py) {
  const E = (n * (n - 1)) / 2;
  const off = new Uint32Array(E + 1), len = new Float32Array(E);
  let w = 0, e = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      off[e] = w;
      w = wu(px[i], py[i], px[j], py[j], size, size, null, null, w);
      len[e] = hypot(px[j] - px[i], py[j] - py[i]);
      e++;
    }
  }
  off[E] = w;
  const idx = new Uint32Array(w), cov = new Uint8Array(w);
  w = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) w = wu(px[i], py[i], px[j], py[j], size, size, idx, cov, w);
  }
  return { nails: n, size, px, py, off, idx, cov, len, ends: edgeTable(n) };
}

/** geometry.board_cache: pixel p covers [p, p+1) x pitch, so a nail at
 * x mm sits at x / pitch - 0.5 px. xy: nail centres in [0, 1] (nailXY01). */
export function boardCache(xy, size, diameterMm) {
  const pitch = diameterMm / size, n = xy.x.length;
  const px = new Float64Array(n), py = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    px[i] = (xy.x[i] * diameterMm) / pitch - 0.5;
    py[i] = (xy.y[i] * diameterMm) / pitch - 0.5;
  }
  return chordCache(n, size, px, py);
}

/** geometry.angle_factor: per chord, length / major-axis steps (a Wu line
 * gives each major-axis column a total coverage of 1, i.e. cos(theta) of
 * its real ink; this restores it). */
export function angleFactor(cc) {
  const E = cc.len.length, k = new Float64Array(E), { px, py, ends } = cc;
  for (let e = 0; e < E; e++) {
    const i = ends[2 * e], j = ends[2 * e + 1];
    const major = Math.max(Math.abs(px[i] - px[j]), Math.abs(py[i] - py[j]));
    k[e] = cc.len[e] / Math.max(major, 1.0);
  }
  return k;
}

/** geometry.scaled_cov: per-pass coverage in [0, 0.999] = byte / 255 x a x k[e],
 * a = thread width / pixel pitch (float32, as Python). */
export function scaledCov(off, cov, k, a) {
  const out = new Float32Array(cov.length);
  for (let e = 0; e + 1 < off.length; e++) {
    const s = (a * k[e]) / 255.0;
    for (let p = off[e]; p < off[e + 1]; p++) {
      const c = cov[p] * s;
      out[p] = c < 0.999 ? c : 0.999;
    }
  }
  return out;
}

/** geometry.allowed_mask: chords whose nails are at least minGap apart. */
export function allowedMask(ends, n, minGap) {
  const m = new Uint8Array(ends.length / 2);
  for (let e = 0; e < m.length; e++) m[e] = nailGap(ends[2 * e], ends[2 * e + 1], n) >= minGap ? 1 : 0;
  return m;
}

// ── physics.py: colour and the eye's MTF ────────────────────────────────
export function srgbToLinear(v) {
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

export function linearToSrgb(y) {
  y = Math.min(Math.max(y, 0), 1);
  return y <= 0.0031308 ? 12.92 * y : 1.055 * Math.pow(y, 1 / 2.4) - 0.055;
}

/** CIE 1976 L* / 100 of linear Y (negative Y clipped to 0). */
export function linearToLstar(y) {
  y = Math.max(y, 0);
  return y > 216 / 24389 ? 1.16 * Math.cbrt(y) - 0.16 : ((24389 / 27) * y) / 100;
}

/** physics.hvs_mtf: Nasanen low-pass MTF, H(f) = exp(-f / k_cpd) with f in
 * cycles/degree at distanceMm, on an n x n FFT grid in rfft2 layout:
 * index ky * (n/2 + 1) + kx (ky along the first axis, numpy fftfreq order). */
export function hvsMtf(n, pxMm, distanceMm, kCpd = 5.17) {
  const H = Math.floor(n / 2) + 1, val = 1.0 / (n * pxMm), half = Math.floor((n - 1) / 2) + 1;
  const mmPerDeg = distanceMm * Math.tan(1.0 * (Math.PI / 180.0));
  const out = new Float64Array(n * H);
  for (let i = 0; i < n; i++) {
    const fy = (i < half ? i : i - n) * val;
    for (let j = 0; j < H; j++) {
      const f = hypot(fy, j * val);                        // cycles / mm
      out[i * H + j] = Math.exp(-(f * mmPerDeg) / kCpd);
    }
  }
  return out;
}

/** physics.board_mask: pixels within frac of the board radius. */
export function boardMask(n, frac = 0.97) {
  const c = (n - 1) / 2.0, r = frac * c, r2 = r * r, m = new Uint8Array(n * n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) m[y * n + x] = (x - c) * (x - c) + (y - c) * (y - c) <= r2 ? 1 : 0;
  }
  return m;
}

// ── FFT ─────────────────────────────────────────────────────────────────
// Complex FFT of any length n, Float64. Mixed radix (4, 2, 3, 5 and a
// direct butterfly for other primes up to MAX_RADIX) as an in-place
// decimation-in-time after a digit-reversal permutation; Bluestein's chirp-z
// (via a power-of-two FFT) when n has a larger prime factor. Unnormalised:
// the inverse is the conjugate transform, without the 1/n.

const MAX_RADIX = 31;

function factorize(n) {
  const f = [];
  while (n % 4 === 0) { f.push(4); n /= 4; }
  while (n % 2 === 0) { f.push(2); n /= 2; }
  for (let p = 3; p * p <= n; p += 2) while (n % p === 0) { f.push(p); n /= p; }
  if (n > 1) f.push(n);
  return f;
}

/** [cos, sin] of 2 pi k / n, with exact symmetry: reduced by quarter turns
 * and reflection to an angle in [0, pi/4]. */
function sincos2pi(k, n) {
  k = ((k % n) + n) % n;
  const q = Math.floor((4 * k) / n), x = 4 * k - q * n;     // 2 pi k/n = q pi/2 + (pi/2) x/n
  let c, s;
  if (2 * x <= n) [c, s] = cosSin((Math.PI / 2) * x / n);
  else { const [c2, s2] = cosSin((Math.PI / 2) * (n - x) / n); c = s2; s = c2; }
  switch (q) {
    case 0: return [c, s];
    case 1: return [-s, c];
    case 2: return [-c, -s];
    default: return [s, -c];
  }
}

export class FFT {
  constructor(n) {
    this.n = n;
    const f = factorize(n);
    if (f.length && f[f.length - 1] > MAX_RADIX) { this.blue = new Bluestein(n); return; }
    // perm[i]: the input index that the butterflies expect at position i.
    // Stage s (factor p, span m = product of the factors before it) combines
    // p interleaved sub-transforms of length m; recursively, position
    // i = r m + i' of a length-pm block holds input r + p perm_m(i').
    let perm = [0];
    for (const p of f) {
      const m = perm.length, next = new Array(m * p);
      for (let i = 0; i < m * p; i++) next[i] = Math.floor(i / m) + p * perm[i % m];
      perm = next;
    }
    this.perm = Int32Array.from(perm);
    this.wr = new Float64Array(n);
    this.wi = new Float64Array(n);
    // stage twiddles W_size^(r j) = exp(-2 pi i r j / size), r = 1..p-1, j < m
    this.stages = [];
    let m = 1;
    for (const p of f) {
      const size = p * m, step = n / size;
      const tr = new Float64Array((p - 1) * m), ti = new Float64Array((p - 1) * m);
      for (let j = 0; j < m; j++) {
        for (let r = 1; r < p; r++) {
          const [c, s] = sincos2pi(r * j * step, n);
          tr[j * (p - 1) + r - 1] = c;
          ti[j * (p - 1) + r - 1] = -s;
        }
      }
      const st = { p, m, tr, ti };
      if (p !== 2 && p !== 3 && p !== 4 && p !== 5) {
        // direct DFT of a prime p: W_p^q, q < p, and scratch
        st.cr = new Float64Array(p);
        st.ci = new Float64Array(p);
        for (let q = 0; q < p; q++) [st.cr[q], st.ci[q]] = sincos2pi(q, p);
        st.ar = new Float64Array(p);
        st.ai = new Float64Array(p);
      }
      this.stages.push(st);
      m = size;
    }
  }

  /** Transform of re/im[off .. off + n), in place or, given outRe/outIm,
   * into outRe/outIm[outOff ..) (the input is then left as it was).
   * inverse: exp(+2 pi i ...), unnormalised. */
  transform(re, im, off, inverse, outRe = re, outIm = im, outOff = off) {
    if (this.blue) { this.blue.transform(re, im, off, inverse, outRe, outIm, outOff); return; }
    const { n, perm, wr, wi } = this;
    for (let i = 0; i < n; i++) { wr[i] = re[off + perm[i]]; wi[i] = im[off + perm[i]]; }
    const sg = inverse ? -1 : 1;     // multiplies every sine (twiddles and kernels)
    for (const st of this.stages) {
      switch (st.p) {
        case 2: radix2(wr, wi, n, st, sg); break;
        case 3: radix3(wr, wi, n, st, sg); break;
        case 4: radix4(wr, wi, n, st, sg); break;
        case 5: radix5(wr, wi, n, st, sg); break;
        default: radixP(wr, wi, n, st, sg);
      }
    }
    for (let i = 0; i < n; i++) { outRe[outOff + i] = wr[i]; outIm[outOff + i] = wi[i]; }
  }
}

// Each stage: for every block b (stride p m) and j < m, the p elements at
// b + j + r m (r < p) are multiplied by their twiddles W^(r j) and replaced
// by their length-p DFT. sg = 1 forward (W = exp(-2 pi i / size)), -1 inverse.

function radix2(re, im, n, { m, tr, ti }, sg) {
  for (let j = 0; j < m; j++) {
    const wr = tr[j], wi = sg * ti[j];
    for (let i0 = j; i0 < n; i0 += 2 * m) {
      const i1 = i0 + m;
      const xr = re[i1] * wr - im[i1] * wi, xi = re[i1] * wi + im[i1] * wr;
      const ar = re[i0], ai = im[i0];
      re[i0] = ar + xr; im[i0] = ai + xi;
      re[i1] = ar - xr; im[i1] = ai - xi;
    }
  }
}

function radix4(re, im, n, { m, tr, ti }, sg) {
  for (let j = 0; j < m; j++) {
    const t = 3 * j;
    const w1r = tr[t], w1i = sg * ti[t], w2r = tr[t + 1], w2i = sg * ti[t + 1];
    const w3r = tr[t + 2], w3i = sg * ti[t + 2];
    for (let i0 = j; i0 < n; i0 += 4 * m) {
      const i1 = i0 + m, i2 = i1 + m, i3 = i2 + m;
      const a0r = re[i0], a0i = im[i0];
      const a1r = re[i1] * w1r - im[i1] * w1i, a1i = re[i1] * w1i + im[i1] * w1r;
      const a2r = re[i2] * w2r - im[i2] * w2i, a2i = re[i2] * w2i + im[i2] * w2r;
      const a3r = re[i3] * w3r - im[i3] * w3i, a3i = re[i3] * w3i + im[i3] * w3r;
      const t0r = a0r + a2r, t0i = a0i + a2i, t1r = a0r - a2r, t1i = a0i - a2i;
      const t2r = a1r + a3r, t2i = a1i + a3i, t3r = a1r - a3r, t3i = a1i - a3i;
      re[i0] = t0r + t2r; im[i0] = t0i + t2i;
      re[i2] = t0r - t2r; im[i2] = t0i - t2i;
      // forward: y1 = t1 - i t3, y3 = t1 + i t3 (inverse: the other way)
      re[i1] = t1r + sg * t3i; im[i1] = t1i - sg * t3r;
      re[i3] = t1r - sg * t3i; im[i3] = t1i + sg * t3r;
    }
  }
}

const SIN60 = Math.sqrt(3) / 2;

function radix3(re, im, n, { m, tr, ti }, sg) {
  const S = -sg * SIN60;               // W_3 = -1/2 + i S
  for (let j = 0; j < m; j++) {
    const t = 2 * j;
    const w1r = tr[t], w1i = sg * ti[t], w2r = tr[t + 1], w2i = sg * ti[t + 1];
    for (let i0 = j; i0 < n; i0 += 3 * m) {
      const i1 = i0 + m, i2 = i1 + m;
      const a0r = re[i0], a0i = im[i0];
      const a1r = re[i1] * w1r - im[i1] * w1i, a1i = re[i1] * w1i + im[i1] * w1r;
      const a2r = re[i2] * w2r - im[i2] * w2i, a2i = re[i2] * w2i + im[i2] * w2r;
      const sr = a1r + a2r, si = a1i + a2i, dr = a1r - a2r, di = a1i - a2i;
      const cr = a0r - 0.5 * sr, ci = a0i - 0.5 * si;
      re[i0] = a0r + sr; im[i0] = a0i + si;
      re[i1] = cr - S * di; im[i1] = ci + S * dr;      // c + i S d
      re[i2] = cr + S * di; im[i2] = ci - S * dr;      // c - i S d
    }
  }
}

const C51 = Math.cos((2 * Math.PI) / 5), C52 = Math.cos((4 * Math.PI) / 5);
const S51 = Math.sin((2 * Math.PI) / 5), S52 = Math.sin((4 * Math.PI) / 5);

function radix5(re, im, n, { m, tr, ti }, sg) {
  const s1 = -sg * S51, s2 = -sg * S52;    // W_5 = C51 + i s1, W_5^2 = C52 + i s2
  for (let j = 0; j < m; j++) {
    const t = 4 * j;
    const w1r = tr[t], w1i = sg * ti[t], w2r = tr[t + 1], w2i = sg * ti[t + 1];
    const w3r = tr[t + 2], w3i = sg * ti[t + 2], w4r = tr[t + 3], w4i = sg * ti[t + 3];
    for (let i0 = j; i0 < n; i0 += 5 * m) {
      const i1 = i0 + m, i2 = i1 + m, i3 = i2 + m, i4 = i3 + m;
      const a0r = re[i0], a0i = im[i0];
      const a1r = re[i1] * w1r - im[i1] * w1i, a1i = re[i1] * w1i + im[i1] * w1r;
      const a2r = re[i2] * w2r - im[i2] * w2i, a2i = re[i2] * w2i + im[i2] * w2r;
      const a3r = re[i3] * w3r - im[i3] * w3i, a3i = re[i3] * w3i + im[i3] * w3r;
      const a4r = re[i4] * w4r - im[i4] * w4i, a4i = re[i4] * w4i + im[i4] * w4r;
      const b1r = a1r + a4r, b1i = a1i + a4i, b2r = a2r + a3r, b2i = a2i + a3i;
      const d1r = a1r - a4r, d1i = a1i - a4i, d2r = a2r - a3r, d2i = a2i - a3i;
      const t1r = a0r + C51 * b1r + C52 * b2r, t1i = a0i + C51 * b1i + C52 * b2i;
      const t2r = a0r + C52 * b1r + C51 * b2r, t2i = a0i + C52 * b1i + C51 * b2i;
      const u1r = s1 * d1r + s2 * d2r, u1i = s1 * d1i + s2 * d2i;
      const u2r = s2 * d1r - s1 * d2r, u2i = s2 * d1i - s1 * d2i;
      re[i0] = a0r + b1r + b2r; im[i0] = a0i + b1i + b2i;
      re[i1] = t1r - u1i; im[i1] = t1i + u1r;          // t1 + i u1
      re[i4] = t1r + u1i; im[i4] = t1i - u1r;          // t1 - i u1
      re[i2] = t2r - u2i; im[i2] = t2i + u2r;          // t2 + i u2
      re[i3] = t2r + u2i; im[i3] = t2i - u2r;          // t2 - i u2
    }
  }
}

function radixP(re, im, n, { p, m, tr, ti, cr, ci, ar, ai }, sg) {
  for (let j = 0; j < m; j++) {
    for (let i0 = j; i0 < n; i0 += p * m) {
      ar[0] = re[i0]; ai[0] = im[i0];
      for (let r = 1; r < p; r++) {
        const i = i0 + r * m, t = j * (p - 1) + r - 1, wr = tr[t], wi = sg * ti[t];
        ar[r] = re[i] * wr - im[i] * wi;
        ai[r] = re[i] * wi + im[i] * wr;
      }
      for (let q = 0; q < p; q++) {                 // y_q = sum_r a_r W_p^(r q)
        let sr = 0, si = 0;
        for (let r = 0, rq = 0; r < p; r++, rq = (rq + q) % p) {
          const wr = cr[rq], wi = -sg * ci[rq];
          sr += ar[r] * wr - ai[r] * wi;
          si += ar[r] * wi + ai[r] * wr;
        }
        re[i0 + q * m] = sr;
        im[i0 + q * m] = si;
      }
    }
  }
}

/** Bluestein: X_j = c_j sum_k (x_k c_k) conj(c_(j-k)), c_k = exp(-pi i k^2 / n),
 * the convolution done with a power-of-two FFT of length M >= 2n - 1. */
class Bluestein {
  constructor(n) {
    let M = 1;
    while (M < 2 * n - 1) M *= 2;
    this.n = n;
    this.M = M;
    this.inner = new FFT(M);
    this.cr = new Float64Array(n);
    this.ci = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      const [c, s] = sincos2pi((k * k) % (2 * n), 2 * n);   // exp(-pi i k^2/n), k^2 mod 2n keeps it exact
      this.cr[k] = c;
      this.ci[k] = -s;
    }
    this.br = new Float64Array(M);                          // FFT of conj(c) wrapped around
    this.bi = new Float64Array(M);
    for (let k = 0; k < n; k++) {
      this.br[k] = this.cr[k]; this.bi[k] = -this.ci[k];
      if (k) { this.br[M - k] = this.cr[k]; this.bi[M - k] = -this.ci[k]; }
    }
    this.inner.transform(this.br, this.bi, 0, false);
    this.ar = new Float64Array(M);
    this.ai = new Float64Array(M);
  }

  transform(re, im, off, inverse, outRe = re, outIm = im, outOff = off) {
    const { n, M, cr, ci, br, bi, ar, ai } = this;
    const sg = inverse ? -1 : 1;           // the inverse is conj(forward(conj(x)))
    ar.fill(0);
    ai.fill(0);
    for (let k = 0; k < n; k++) {
      const xr = re[off + k], xi = sg * im[off + k];
      ar[k] = xr * cr[k] - xi * ci[k];
      ai[k] = xr * ci[k] + xi * cr[k];
    }
    this.inner.transform(ar, ai, 0, false);
    for (let k = 0; k < M; k++) {
      const xr = ar[k], xi = ai[k];
      ar[k] = xr * br[k] - xi * bi[k];
      ai[k] = xr * bi[k] + xi * br[k];
    }
    this.inner.transform(ar, ai, 0, true);
    for (let k = 0; k < n; k++) {
      const xr = ar[k] / M, xi = ai[k] / M;
      outRe[outOff + k] = xr * cr[k] - xi * ci[k];
      outIm[outOff + k] = sg * (xr * ci[k] + xi * cr[k]);
    }
  }
}

/** The eye blur as Python does it (Perceptual._blur): an S x S image placed
 * at offset o = S // 2 in a 2S x 2S grid filled with `pad`, multiplied by
 * the MTF in the rfft2 domain, and cut back out.
 * Since MTF(0) = 1, blur(x, pad) = pad + blur(x - pad, 0): the image minus
 * pad is transformed with the outside exactly zero. Rows are real, so two
 * rows share one complex FFT (z = a + i b); only the n/2 + 1 non-negative
 * column frequencies are kept (Hermitian symmetry), as rfft2 does. */
export class EyeBlur {
  constructor(S, mtf) {
    const N = 2 * S, H = N / 2 + 1;
    this.S = S;
    this.N = N;
    this.o = Math.floor(S / 2);
    this.H = H;
    this.mtfT = new Float64Array(H * N);        // the MTF column-major: (kx, ky) at kx * N + ky
    for (let ky = 0; ky < N; ky++) for (let k = 0; k < H; k++) this.mtfT[k * N + ky] = mtf[ky * H + k];
    this.fft = new FFT(N);
    // Buffers whose entries outside the image's rows/columns [o, o + S) are
    // never written, so stay zero: the padding costs nothing.
    this.xr = new Float64Array(N);              // one padded row pair (input)
    this.xi = new Float64Array(N);
    this.sr = new Float64Array(H * N);          // row spectra, column-major: (kx, y) at kx * N + y
    this.si = new Float64Array(H * N);
    this.zr = new Float64Array(N);              // scratch
    this.zi = new Float64Array(N);
    this.tr = new Float64Array(H * S);          // filtered spectra of the S kept rows: (kx, r) at kx * S + r
    this.ti = new Float64Array(H * S);
  }

  /** out (S*S) = eye blur of x (S*S) padded with `pad`. */
  apply(x, pad, out = new Float64Array(this.S * this.S)) {
    const { S, N, o, H, mtfT, fft, xr, xi, sr, si, zr, zi, tr, ti } = this;
    // 1. rows: real FFT of each image row (pairs packed into one complex FFT)
    for (let r = 0; r < S; r += 2) {
      const two = r + 1 < S;
      for (let c = 0; c < S; c++) {
        xr[o + c] = x[r * S + c] - pad;
        xi[o + c] = two ? x[(r + 1) * S + c] - pad : 0;
      }
      fft.transform(xr, xi, 0, false, zr, zi, 0);
      const ya = o + r;
      for (let k = 0; k < H; k++) {
        const nk = k === 0 ? 0 : N - k, a = k * N + ya;
        // row a: (Z[k] + conj Z[N-k]) / 2;  row b: (Z[k] - conj Z[N-k]) / 2i
        sr[a] = 0.5 * (zr[k] + zr[nk]);
        si[a] = 0.5 * (zi[k] - zi[nk]);
        if (two) {
          sr[a + 1] = 0.5 * (zi[k] + zi[nk]);
          si[a + 1] = 0.5 * (zr[nk] - zr[k]);
        }
      }
    }
    // 2. columns: FFT, times the MTF, inverse FFT; keep the S image rows
    for (let k = 0; k < H; k++) {
      fft.transform(sr, si, k * N, false, zr, zi, 0);
      for (let ky = 0; ky < N; ky++) {
        const w = mtfT[k * N + ky];
        zr[ky] *= w;
        zi[ky] *= w;
      }
      fft.transform(zr, zi, 0, true);
      for (let r = 0; r < S; r++) {
        tr[k * S + r] = zr[o + r];
        ti[k * S + r] = zi[o + r];
      }
    }
    // 3. rows back: inverse real FFT of the kept rows (pairs again); the
    // imaginary parts at kx = 0 and n/2 are dropped, as irfft does
    const scale = 1.0 / (N * N);
    for (let r = 0; r < S; r += 2) {
      const two = r + 1 < S;
      for (let k = 0; k < H; k++) {
        const edge = k === 0 || k === H - 1, a = k * S + r;
        const Ar = tr[a], Ai = edge ? 0 : ti[a];
        const Br = two ? tr[a + 1] : 0, Bi = two && !edge ? ti[a + 1] : 0;
        zr[k] = Ar - Bi;                 // Z = A + i B
        zi[k] = Ai + Br;
        if (!edge) {                     // Z[N-k] = conj A + i conj B
          zr[N - k] = Ar + Bi;
          zi[N - k] = Br - Ai;
        }
      }
      fft.transform(zr, zi, 0, true);
      for (let c = 0; c < S; c++) {
        out[r * S + c] = zr[o + c] * scale + pad;
        if (two) out[(r + 1) * S + c] = zi[o + c] * scale + pad;
      }
    }
    return out;
  }
}

// ── perceptual.py ───────────────────────────────────────────────────────
/** Eye-blurred lightness error of a working-grid reflectance image.
 * lp: a grey layer problem (layerProblem). The error is taken inside
 * maskFrac of the board radius, as in the physical score. */
export class Perceptual {
  constructor(lp, distanceMm = 2000.0, maskFrac = 0.97) {
    const S = lp.S;
    this.S = S;
    this.board = lp.board;
    this.mtf = hvsMtf(2 * S, lp.pitch, distanceMm);
    this.eye = new EyeBlur(S, this.mtf);
    this.mask = boardMask(S, maskFrac);
    this.w = Float64Array.from(this.mask);
    this.nMask = this.w.reduce((a, b) => a + b, 0);
    // target: the photo inside the board circle, bare board outside (as the
    // physical score frames it), seen through the same eye model
    const t = new Float64Array(S * S), c = (S - 1) / 2.0, outside = linearToSrgb(this.board);
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const q = y * S + x;
        t[q] = srgbToLinear((x - c) * (x - c) + (y - c) * (y - c) > c * c ? outside : lp.target[q]);
      }
    }
    this.tView = this._blur(t, this.board).map(linearToLstar);
    this._B = new Float64Array(S * S);
    this._a = new Float64Array(S * S);
  }

  /** Eye blur of an (S*S) image, padded outside with `pad`. */
  _blur(x, pad, out) {
    return this.eye.apply(x, pad, out);
  }

  /** Weighted sum of squared perceived error (L* / 100 units). */
  error(R) {
    const B = this._blur(R, this.board, this._B), { w, tView } = this;
    let tot = 0.0;
    for (let q = 0; q < B.length; q++) {
      const e = linearToLstar(B[q]) - tView[q];
      tot += w[q] * e * e;
    }
    return tot;
  }

  /** Estimated perceived L* RMSE (0-100), comparable to the physical dL_rmse. */
  dL(R) {
    return 100.0 * Math.sqrt(this.error(R) / this.nMask);
  }

  /** {v, g, s} at R: error, gradient d(error)/dR, curvature weights. A change
   * dR changes the error by about sum(g dR) + h sum(s dR^2), with
   * s = w L*'(B)^2 at the blurred image B and h = lineOverlap(). The blur
   * is symmetric and the outside padding constant, so the adjoint of the
   * blur is the blur of the zero-padded field: g = 2 blur(w e L*'(B)). */
  terms(R) {
    const S2 = this.S * this.S, { w, tView } = this;
    const B = this._blur(R, this.board, this._B), a = this._a, s = new Float64Array(S2);
    let v = 0.0;
    for (let q = 0; q < S2; q++) {
      // L* / 100 and its derivative at B: 1.16 cbrt(y) - 0.16 and
      // (1.16 / 3) y^(-2/3) above the knee, linear below (B clipped at 0);
      // 1 / c^2 for Python's cbrt(y) ** -2 (equal to an ulp, one cbrt)
      const y = B[q];
      let L, d;
      if (y > 216 / 24389) {
        const c = Math.cbrt(y);
        L = 1.16 * c - 0.16;
        d = (1.16 / 3.0) / (c * c);
      } else {
        L = ((24389 / 27) * Math.max(y, 0)) / 100;
        d = (24389 / 27) / 100.0;
      }
      const r = L - tView[q];
      const we = w[q] * r;
      v += we * r;
      a[q] = we * d;
      s[q] = w[q] * d * d;
    }
    const g = this._blur(a, 0.0);
    for (let q = 0; q < S2; q++) g[q] *= 2.0;
    return { v, g, s };
  }

  /** sum((K x)^2) / sum(x^2) for x a one-pixel line across the middle 68 %
   * of the grid, K the eye blur: how much of a thin line's own change in
   * error survives the blur (the h of `terms`). */
  lineOverlap() {
    const S = this.S, x = new Float64Array(S * S), m = pyRound(0.16 * S);
    for (let i = m; i < S - m; i++) x[Math.floor(S / 2) * S + i] = 1.0;
    const b = this._blur(x, 0.0);
    let bb = 0, xx = 0;
    for (let q = 0; q < S * S; q++) { bb += b[q] * b[q]; xx += x[q] * x[q]; }
    return bb / xx;
  }
}

// ── layers.py: the problem on the working grid ──────────────────────────
/** LayerProblem.__post_init__ for a grey problem, without the model
 * engine's target (f_target): the chord cache on the evaluation-grid
 * convention, physical coverage per pass, the nail-gap mask and the
 * working circle w. */
export function layerProblem(problem) {
  const su = problem.setup, S = su.working_px, n = su.nails;
  const angles = problem.angles ?? nailAngles(n, su.offset ?? DEFAULT_OFFSET);
  if (angles.length !== n) throw new Error(`angles: need ${n}, got ${angles.length}`);
  if (problem.target.length !== S * S) throw new Error(`target: need ${S}x${S} values`);
  const pitch = su.diameter_mm / S;
  const xy01 = problem.xy01 ? { x: Float64Array.from(problem.xy01.x), y: Float64Array.from(problem.xy01.y) }
    : nailXY01(angles);
  const cache = boardCache(xy01, S, su.diameter_mm);
  const cov = scaledCov(cache.off, cache.cov, angleFactor(cache), su.thread_mm / pitch);
  const w = new Float64Array(S * S), c = (S - 1) / 2.0, r2 = (S / 2.0) * (S / 2.0);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) w[y * S + x] = (x - c) * (x - c) + (y - c) * (y - c) <= r2 ? 1 : 0;
  }
  return {
    S, nails: n, K: su.threads.length, angles, xy01,
    threads: Float64Array.from(su.threads), board: su.board,
    diameterMm: su.diameter_mm, threadMm: su.thread_mm, opacity: su.opacity ?? 1.0,
    minGap: su.min_gap, pitch, cache, off: cache.off, idx: cache.idx, cov,
    allowed: allowedMask(cache.ends, n, su.min_gap), E: cache.len.length,
    target: Float64Array.from(problem.target), w,
  };
}

/** layers._slope: dR/dT_k at pixel q (grey). With layers composited bottom
 * to top, R = A + B T_k with B = prod_{j>k} T_j (R_below_k - rho_k). */
function slope(Tw, S2, q, k, K, threads, board) {
  let below = board;
  for (let j = 0; j < k; j++) {
    const t = Tw[j * S2 + q];
    below = below * t + threads[j] * (1.0 - t);
  }
  let above = 1.0;
  for (let j = k + 1; j < K; j++) above *= Tw[j * S2 + q];
  return above * (below - threads[k]);
}

/** layers.prefix: each thread's nail sequence after the first m chords of
 * the solve order (any prefix is itself a valid multi-thread result). */
export function prefix(paths, order, m) {
  m = Math.max(0, Math.min(Math.trunc(m), order.length));
  const counts = new Array(paths.length).fill(0);
  for (let i = 0; i < m; i++) counts[order[i]]++;
  return paths.map((p, k) => p.slice(0, counts[k] + 1));
}

// ── occlusion.py: the real piece ────────────────────────────────────────
/** Every thread as an opaque strip of its real width, rendered in one
 * float32 buffer per thread at <= min(maxPxMm, width / 2) per hi-res
 * pixel (m x m hi-res pixels per working pixel), and read back onto the
 * working grid only where a chord touched it. */
export class RealPiece {
  constructor(lp, { opacity = null, maxPxMm = 0.1 } = {}) {
    this.S = lp.S;
    this.m = Math.ceil(lp.pitch / Math.min(maxPxMm, lp.threadMm / 2));
    this.n = this.S * this.m;
    this.hmm = lp.diameterMm / this.n;
    this.half = (0.5 * lp.threadMm) / this.hmm;
    this.opacity = opacity ?? lp.opacity;
    this.threads = lp.threads;
    this.board = lp.board;
    try {
      this.T = Array.from({ length: lp.K }, () => new Float32Array(this.n * this.n).fill(1));
    } catch (err) {
      const mb = Math.round((4 * lp.K * this.n * this.n) / 2 ** 20);
      throw new Error(`RealPiece: could not allocate ${mb} MB (${lp.K} x ${this.n}^2 float32); ` +
                      'use a larger hiresMm (e.g. 0.15 for 0.3 mm thread), see estimateMemory', { cause: err });
    }
    const xy = lp.xy01;
    this.px = xy.x.map((v) => (v * lp.diameterMm) / this.hmm - 0.5);
    this.py = xy.y.map((v) => (v * lp.diameterMm) / this.hmm - 0.5);
    this._mark = new Uint8Array(this.S * this.S);
    this._out = new Int32Array(this.S * this.S);
  }

  /** Lay one chord of thread k from nail a to nail b. Returns the working
   * pixels it touched (a new Int32Array, in the order first touched). */
  add(k, a, b) {
    const c = lay(this.T[k], this.n, this.px[a], this.py[a], this.px[b], this.py[b], this.half,
      this.opacity, this.m, this.S, this._mark, this._out);
    return this._out.slice(0, c);
  }

  /** occlusion._read_back: box-average thread k's transmission into Tw
   * (K x S*S, row k) and the composite reflectance into R on working
   * pixels qs. Each hi-res pixel composites the threads bottom to top,
   * v = v T + rho (1 - T) from the board. Python fills an m x m block
   * first and sums it after (numba's sum is sequential); summing each
   * pixel as it is composited, in the same row-major order, gives the
   * same bits. */
  readBack(k, qs, Tw, R) {
    const { T, threads, board, m, S, n } = this, K = T.length, Tk = T[k];
    const inv = 1.0 / (m * m), S2 = S * S;
    // one and two threads unrolled (the same operations; ~2x faster in V8)
    const T0 = T[0], T1 = T[K > 1 ? 1 : 0], th0 = threads[0], th1 = threads[K > 1 ? 1 : 0];
    for (let qi = 0; qi < qs.length; qi++) {
      const q = qs[qi], y = Math.floor(q / S), x = q - y * S;
      let st = 0.0, sum = 0.0;
      for (let a = 0; a < m; a++) {
        const row = (y * m + a) * n + x * m, end = row + m;
        if (K === 1) {
          for (let i = row; i < end; i++) {
            const t0 = T0[i];
            sum += board * t0 + th0 * (1.0 - t0);
            st += t0;
          }
        } else if (K === 2) {
          for (let i = row; i < end; i++) {
            const t0 = T0[i], t1 = T1[i];
            sum += (board * t0 + th0 * (1.0 - t0)) * t1 + th1 * (1.0 - t1);
            st += Tk[i];
          }
        } else {
          for (let i = row; i < end; i++) {
            let v = board;
            for (let kk = 0; kk < K; kk++) {
              const t = T[kk][i];
              v = v * t + threads[kk] * (1.0 - t);
            }
            sum += v;
            st += Tk[i];
          }
        }
      }
      Tw[k * S2 + q] = st * inv;
      R[q] = sum * inv;
    }
  }
}

/** occlusion._lay: render one chord into T (n x n, pixel (x, y) centred at
 * (x, y)) as physics._render_hires does: coverage of each pixel by a strip
 * of half-width `half` is min(d + 1/2, half) - max(d - 1/2, -half) at
 * distance d from the centre line (clipped to 1), T *= 1 - opacity c.
 * Lists in out[:count] the working pixels (m x m blocks) touched; `mark`
 * (S*S zeros) is scratch and left zeroed. Returns count. */
function lay(T, n, x0, y0, x1, y1, half, opacity, m, S, mark, out) {
  const dx = x1 - x0, dy = y1 - y0, L = hypot(dx, dy);
  if (L === 0) return 0;
  const nx = -dy / L, ny = dx / L;
  const steep = Math.abs(dx) < Math.abs(dy);
  let ext, ua, ub;
  if (!steep) { ext = ((half + 1.0) * L) / Math.abs(dx); ua = Math.min(x0, x1); ub = Math.max(x0, x1); }
  else { ext = ((half + 1.0) * L) / Math.abs(dy); ua = Math.min(y0, y1); ub = Math.max(y0, y1); }
  let cnt = 0;
  const uEnd = Math.min(Math.ceil(ub), n - 1);
  for (let u = Math.max(Math.floor(ua), 0); u <= uEnd; u++) {
    const vc = !steep ? y0 + ((u - x0) * dy) / dx : x0 + ((u - y0) * dx) / dy;
    const vEnd = Math.min(Math.ceil(vc + ext), n - 1);
    for (let v = Math.max(Math.floor(vc - ext), 0); v <= vEnd; v++) {
      const x = steep ? v : u, y = steep ? u : v;
      const d = Math.abs((x - x0) * nx + (y - y0) * ny);
      let c = Math.min(d + 0.5, half) - Math.max(d - 0.5, -half);
      if (c > 0) {
        if (c > 1) c = 1.0;
        T[y * n + x] *= 1.0 - opacity * c;
        const q = Math.floor(y / m) * S + Math.floor(x / m);
        if (mark[q] === 0) { mark[q] = 1; out[cnt++] = q; }
      }
    }
  }
  for (let i = 0; i < cnt; i++) mark[out[i]] = 0;
  return cnt;
}

// ── closedloop.py: the solver ───────────────────────────────────────────
/** The factor of closedloop._gain's dR = -slope T_k cov that does not
 * depend on the chord: dRdc[k][q] = -slope T_k, the change in reflectance
 * per unit coverage if thread k covers pixel q (Python forms this product
 * first, so dRdc * cov is the same number). Zero outside the working
 * circle, which _gain skips: a zero dR adds exactly nothing. Cached per
 * thread and pixel (K x S*S) and refreshed on the pixels qs whose
 * transmissions a chord changed (every thread's slope depends on them). */
function refreshDRdc(lp, Tw, inside, qs, dRdc) {
  const { K, threads, board } = lp, S2 = lp.S * lp.S;
  for (let i = 0; i < qs.length; i++) {
    const q = qs[i];
    for (let k = 0; k < K; k++) {
      dRdc[k * S2 + q] = inside[q] ? -slope(Tw, S2, q, k, K, threads, board) * Tw[k * S2 + q] : 0.0;
    }
  }
}

/** closedloop._gain: predicted drop in perceived error if thread k lays
 * chord e, to second order: -sum(g dR + h s dR^2) over its pixels. */
function gain(lp, e, k, dRdc, g, s, h) {
  const { off, idx, cov } = lp, row = k * lp.S * lp.S;
  let out = 0.0;
  for (let p = off[e], pe = off[e + 1]; p < pe; p++) {
    const q = idx[p];
    const dR = dRdc[row + q] * cov[p];
    out -= g[q] * dR + h * s[q] * dR * dR;
  }
  return out;
}

/** closedloop._best_move: thread k's best next chord from nail `at`;
 * nail -1 if none helps. used: K x E, row k. */
function bestMove(lp, k, at, used, dRdc, g, s, h) {
  const n = lp.nails, row = k * lp.E;
  let best = 0.0, bj = -1;
  for (let j = 0; j < n; j++) {
    if (j === at || nailGap(at, j, n) < lp.minGap) continue;
    const e = edgeId(at, j, n);
    if (used[row + e]) continue;
    const gn = gain(lp, e, k, dRdc, g, s, h);
    if (gn > best) { best = gn; bj = j; }
  }
  return { gain: best, nail: bj };
}

/** closedloop._best_chord: thread k's best chord anywhere (a free start). */
function bestChord(lp, k, dRdc, g, s, h) {
  let best = -1e300, be = 0;
  for (let e = 0; e < lp.E; e++) {
    if (!lp.allowed[e]) continue;
    const gn = gain(lp, e, k, dRdc, g, s, h);
    if (gn > best) { best = gn; be = e; }
  }
  return be;
}

/** closedloop.solve: lay up to maxLines chords in total, fewer if no chord
 * of any thread is predicted to help. Checkpoints (lines, perceived dL of
 * the real piece, 0-100) at 0, every checkEvery chords and the end.
 * gradEvery: refresh g and s (two FFT blurs) every this many chords.
 * hiresMm: pixel size of the real piece (at most half the thread width is
 * used); memory goes as 1 / hiresMm^2 (one float32 buffer per thread).
 * onProgress(lines, dL): optional, called at every checkpoint.
 * Returns {paths, order, gains, checkpoints, best}: per thread its nail
 * sequence (start nail first), the thread of each chord in solve order,
 * each chord's predicted gain, the checkpoints, and the line count at the
 * lowest checkpoint (cut there with `prefix`). */
export function solve(problem, {
  maxLines, gradEvery = 4, checkEvery = 100, hiresMm = 0.1, distanceMm = 2000.0, onProgress = null,
} = {}) {
  validate(problem, { maxLines, gradEvery, checkEvery, hiresMm, distanceMm });
  const lp = layerProblem(problem);
  const { K, nails: n, S } = lp, S2 = S * S;
  const eye = new Perceptual(lp, distanceMm);
  const rp = new RealPiece(lp, { maxPxMm: hiresMm });
  const Tw = new Float64Array(K * S2).fill(1.0);   // each thread's transmission, working grid
  const R = new Float64Array(S2).fill(lp.board);   // composite reflectance, working grid
  const h = eye.lineOverlap();
  const inside = Uint8Array.from(lp.w, (v) => (v > 0 ? 1 : 0));
  const dRdc = new Float64Array(K * S2);
  refreshDRdc(lp, Tw, inside, Int32Array.from({ length: S2 }, (_, q) => q), dRdc);
  let { g, s } = eye.terms(R);

  const at = new Int32Array(K);                     // free starts: first nail of each thread's best chord
  for (let k = 0; k < K; k++) at[k] = lp.cache.ends[2 * bestChord(lp, k, dRdc, g, s, h)];
  const used = new Uint8Array(K * lp.E);
  const paths = Array.from(at, (a) => [a]);
  const order = [], gains = [];
  const checkpoints = [[0, eye.dL(R)]];
  let stopped = onProgress ? onProgress(0, checkpoints[0][1]) === false : false;
  for (let step = 1; step <= maxLines && !stopped; step++) {
    let bk = -1, bj = -1, bg = 0.0;
    for (let k = 0; k < K; k++) {
      const mv = bestMove(lp, k, at[k], used, dRdc, g, s, h);
      if (mv.nail >= 0 && mv.gain > bg) { bg = mv.gain; bk = k; bj = mv.nail; }
    }
    if (bk < 0) break;
    const qs = rp.add(bk, at[bk], bj);              // lay it on the real piece, read back what it touched
    rp.readBack(bk, qs, Tw, R);
    refreshDRdc(lp, Tw, inside, qs, dRdc);
    used[bk * lp.E + edgeId(at[bk], bj, n)] = 1;
    paths[bk].push(bj);
    at[bk] = bj;
    order.push(bk);
    gains.push(bg);
    if (step % gradEvery === 0) ({ g, s } = eye.terms(R));
    if (step % checkEvery === 0) {
      checkpoints.push([step, eye.dL(R)]);
      if (onProgress && onProgress(step, checkpoints[checkpoints.length - 1][1]) === false) stopped = true;
    }
  }
  if (checkpoints[checkpoints.length - 1][0] !== order.length) {
    checkpoints.push([order.length, eye.dL(R)]);
    if (onProgress && !stopped) onProgress(order.length, checkpoints[checkpoints.length - 1][1]);
  }
  let bi = 0;                                       // EyeSolve.best: the first lowest checkpoint
  for (let i = 1; i < checkpoints.length; i++) if (checkpoints[i][1] < checkpoints[bi][1]) bi = i;
  return { paths, order, gains, checkpoints, best: checkpoints[bi][0], stopped };
}

/** Reject inputs the Python would reject, before anything large is allocated. */
function validate(problem, { maxLines, gradEvery, checkEvery, hiresMm, distanceMm }) {
  const isInt = (v) => Number.isInteger(v) && v >= 1;
  if (!(maxLines >= 0) || !(Number.isFinite(maxLines) || maxLines === Infinity)) {
    throw new Error('maxLines: a number of chords >= 0');
  }
  if (!isInt(gradEvery) || !isInt(checkEvery)) throw new Error('gradEvery and checkEvery: integers >= 1');
  if (!(hiresMm > 0)) throw new Error('hiresMm must be > 0');
  if (!(distanceMm > 0)) throw new Error('distanceMm must be > 0');
  const st = problem?.setup ?? {};
  if (!(st.thread_mm > 0) || !(st.diameter_mm > 0)) throw new Error('setup: thread_mm and diameter_mm must be > 0');
  if (!(st.nails >= 2) || !(st.working_px >= 2)) throw new Error('setup: at least 2 nails and a 2 px grid');
  const t = problem?.target;
  if (!t || t.length !== st.working_px * st.working_px) throw new Error('target: working_px^2 values');
  for (let i = 0; i < t.length; i++) {
    if (!(t[i] >= 0 && t[i] <= 1)) throw new Error('target: sRGB values in [0, 1]');
  }
}

/** Bytes the solve allocates for its large buffers, so a caller can pick a
 * coarser hiresMm or refuse before allocating: the real piece (one float32
 * buffer per thread) and the chord cache (index, coverage and scaled
 * coverage per chord pixel; estimated from the chord lengths). */
export function estimateMemory(setup, { hiresMm = 0.1 } = {}) {
  const S = setup.working_px, pitch = setup.diameter_mm / S;
  const m = Math.ceil(pitch / Math.min(hiresMm, setup.thread_mm / 2));
  const K = setup.threads.length, n = S * m;
  const realPiece = 4 * K * n * n;
  // mean chord length ~ 0.85 x diameter; a Wu line has ~2 pixels per major-axis step
  const chords = (setup.nails * (setup.nails - 1)) / 2;
  const cachePixels = chords * 2 * 0.85 * S;
  const cache = cachePixels * (4 + 1 + 4);
  return { m, hiresPx: n, realPiece, cache, total: realPiece + cache };
}
