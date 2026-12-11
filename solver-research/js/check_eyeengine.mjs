// Check the JavaScript eye engine (eyeengine.mjs) against the Python
// reference dumps written by tools/export_problem.py, stage by stage, then
// end to end.
//
//   python tools/export_problem.py a                    # writes scratch/eyeengine/a/
//   node js/check_eyeengine.mjs scratch/eyeengine/a [--score] [--py-trig] [--stages-only]
//
// Stages: nail positions; chord cache (must be identical); the eye model
// (MTF, t_view; max abs / relative difference); RealPiece after a fixed
// list of chords (touched pixels, Tw, R, hi-res buffers: must be
// identical); terms(R) at Python's R (gradient g and curvature s: max
// relative difference); then a full solve in a fresh Node process (timed,
// with its peak RSS), compared with Python's: first step where the paths
// differ, checkpoints, best. --score also scores both solves physically
// (via `tools/export_problem.py score`). --py-trig feeds Python's nail
// positions (glibc cos/sin) to the engine instead of its own, to separate
// porting errors from libm rounding. --stages-only skips the solve.
// Writes <dir>/check.json and <dir>/js_solve.json.
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { solve, layerProblem, nailXY01, Perceptual, RealPiece } from './eyeengine.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..');

const args = process.argv.slice(2);
const dir = resolve(args.find((a) => !a.startsWith('--')) ?? '');
const flag = (f) => args.includes(f);
if (!args.length || flag('--help')) {
  console.log('usage: node js/check_eyeengine.mjs <dump dir> [--score] [--py-trig] [--stages-only]');
  process.exit(args.length ? 0 : 1);
}

const problemJson = JSON.parse(readFileSync(join(dir, 'problem.json'), 'utf8'));
const ref = JSON.parse(readFileSync(join(dir, 'ref.json'), 'utf8'));

/** A dumped array as a typed array (int64 as Float64Array of Numbers). */
function load(name) {
  const m = ref.manifest[name];
  if (!m) return null;
  const buf = readFileSync(join(dir, m.file));
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  switch (m.dtype) {
    case '<f8': return new Float64Array(ab);
    case '<f4': return new Float32Array(ab);
    case '<u4': return new Uint32Array(ab);
    case '<i4': return new Int32Array(ab);
    case '|u1': return new Uint8Array(ab);
    case '<i8': return Float64Array.from(new BigInt64Array(ab), Number);
    default: throw new Error(`dtype ${m.dtype}`);
  }
}

/** The problem as the engine takes it; with --py-trig, Python's nail positions. */
function engineProblem() {
  const p = { target: problemJson.target, setup: problemJson.setup, angles: problemJson.angles };
  if (flag('--py-trig')) p.xy01 = { x: load('xy01_x'), y: load('xy01_y') };
  return p;
}

const mismatches = (a, b) => {
  if (a.length !== b.length) return `length ${a.length} vs ${b.length}`;
  let c = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) c++;
  return c;
};
const maxAbs = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const maxOf = (a) => { let m = 0; for (const v of a) m = Math.max(m, Math.abs(v)); return m; };
/** max |a - b| / max |b|, and max elementwise |a - b| / |b| over |b| >= 1e-3 max |b|. */
function relDiff(a, b) {
  const big = maxOf(b);
  let el = 0;
  for (let i = 0; i < a.length; i++) if (Math.abs(b[i]) >= 1e-3 * big) el = Math.max(el, Math.abs(a[i] - b[i]) / Math.abs(b[i]));
  return { ofMax: maxAbs(a, b) / big, elementwise: el };
}
const fmt = (v) => {
  if (typeof v !== 'number' || Number.isInteger(v)) return String(v);
  return Math.abs(v) >= 0.01 ? String(+v.toPrecision(4)) : v.toExponential(2);
};

/** This process's peak resident memory in kB: VmHWM, which starts afresh at
 * exec (getrusage's maxRSS, the fallback off Linux, carries over the
 * parent's peak into a spawned child). */
function peakRssKb() {
  try {
    const m = /VmHWM:\s+(\d+)\s+kB/.exec(readFileSync('/proc/self/status', 'utf8'));
    if (m) return +m[1];
  } catch { /* not Linux */ }
  return process.resourceUsage().maxRSS;
}

/** The solve as one (thread, nail) per step. */
function steps(res) {
  const next = res.paths.map(() => 1);
  return res.order.map((k) => [k, res.paths[k][next[k]++]]);
}

// ── a timed solve in this process (run as a child: --solve-only) ─────────
if (flag('--solve-only')) {
  const p = engineProblem();
  const rss0 = peakRssKb();
  const t0 = performance.now();
  let setupMs = null;
  const r = solve(p, {
    maxLines: problemJson.lines, gradEvery: problemJson.grad_every, checkEvery: problemJson.check_every,
    hiresMm: problemJson.hires_mm, distanceMm: problemJson.distance_mm,
    onProgress: (lines, dL) => {
      if (lines === 0) setupMs = performance.now() - t0;
      process.stderr.write(`  js ${lines} lines, dL ${dL.toFixed(3)}, ${((performance.now() - t0) / 1000).toFixed(1)} s\n`);
    },
  });
  const totalMs = performance.now() - t0;
  const out = { engine: 'js', ...r, total_s: totalMs / 1000, setup_s: setupMs / 1000,
    rss_before_kb: rss0, peak_rss_kb: peakRssKb(), py_trig: flag('--py-trig') };
  writeFileSync(join(dir, 'js_solve.json'), JSON.stringify(out));
  process.exit(0);
}

// ── stage checks ─────────────────────────────────────────────────────────
const report = { case: problemJson.case, py_trig: flag('--py-trig'), stages: {} };
const rows = [];
const row = (stage, what, value, ok) => {
  rows.push([stage, what, fmt(value), ok === undefined ? '' : ok ? 'ok' : 'DIFF']);
  (report.stages[stage] ??= {})[what] = value;
};

const prob = engineProblem();
// 1. nail positions (correctly rounded cos/sin vs Python's glibc)
{
  const xy = nailXY01(prob.angles), px = load('xy01_x'), py = load('xy01_y');
  row('nails', 'x, y differing (of 2 x nails)', mismatches(xy.x, px) + mismatches(xy.y, py));
  row('nails', 'max |diff|', Math.max(maxAbs(xy.x, px), maxAbs(xy.y, py)));
}

// 2. the chord cache
const lp = layerProblem(prob);
{
  const cc = lp.cache;
  const checks = [['px', cc.px, 'cache_px'], ['py', cc.py, 'cache_py'], ['off', cc.off, 'cache_off'],
    ['idx', cc.idx, 'cache_idx'], ['cov (byte)', cc.cov, 'cache_cov'], ['len', cc.len, 'cache_len'],
    ['cov (scaled)', lp.cov, 'cov_scaled'], ['allowed', lp.allowed, 'allowed'], ['w (circle)', lp.w, 'w']];
  for (const [what, a, name] of checks) {
    const m = mismatches(a, load(name));
    row('cache', `${what}: entries differing`, m, m === 0);
  }
}

// 3. the eye model
const eye = new Perceptual(lp, problemJson.distance_mm);
{
  row('eye', 'mtf max rel diff', relDiff(eye.mtf, load('mtf')).ofMax, relDiff(eye.mtf, load('mtf')).ofMax < 1e-12);
  row('eye', 'mask: entries differing', mismatches(eye.w, load('mask_w')), mismatches(eye.w, load('mask_w')) === 0);
  const tv = maxAbs(eye.tView, load('t_view'));
  row('eye', 't_view max abs diff (L*/100)', tv, tv < 1e-12);
  const h = eye.lineOverlap();
  row('eye', 'h (line overlap) rel diff', Math.abs(h - ref.h) / ref.h, Math.abs(h - ref.h) / ref.h < 1e-12);
}

// 4. the real piece after the fixed chords
{
  const rp = new RealPiece(lp, { maxPxMm: problemJson.hires_mm });
  row('realpiece', `m (hi-res px per working px)`, rp.m, rp.m === ref.rp.m);
  row('realpiece', 'nail hi-res coords differing', mismatches(rp.px, ref.rp.px) + mismatches(rp.py, ref.rp.py));
  const S2 = lp.S * lp.S, Tw = new Float64Array(lp.K * S2).fill(1), R = new Float64Array(S2).fill(lp.board);
  const touched = [];
  for (const [k, a, b] of ref.chords) {
    const qs = rp.add(k, a, b);
    rp.readBack(k, qs, Tw, R);
    touched.push(...qs);
  }
  const t = mismatches(Int32Array.from(touched), load('rp_touched'));
  row('realpiece', `touched pixels differing (${ref.chords.length} chords)`, t, t === 0);
  const hashes = rp.T.map((T) => createHash('sha256').update(new Uint8Array(T.buffer, T.byteOffset, T.byteLength)).digest('hex'));
  const same = hashes.every((h, k) => h === ref.rp.T_sha256[k]);
  row('realpiece', 'hi-res buffers bit-identical (sha256)', same, same);
  const T_py = load('rp_T');
  if (T_py) {
    const n2 = rp.n * rp.n;
    let cnt = 0, mx = 0;
    rp.T.forEach((T, k) => { for (let i = 0; i < n2; i++) { const d = Math.abs(T[i] - T_py[k * n2 + i]); if (d) { cnt++; mx = Math.max(mx, d); } } });
    row('realpiece', 'hi-res pixels differing', cnt, cnt === 0);
  }
  const dTw = maxAbs(Tw, load('rp_Tw')), dR = maxAbs(R, load('rp_R'));
  row('realpiece', 'Tw max abs diff', dTw, dTw === 0);
  row('realpiece', 'R (reflectance) max abs diff', dR, dR === 0);
}

// 5. terms at Python's R
{
  const R = load('rp_R'), { v, g, s } = eye.terms(R);
  const dg = relDiff(g, load('terms_g')), ds = relDiff(s, load('terms_s'));
  row('terms', 'g: max|diff| / max|g|', dg.ofMax, dg.ofMax < 1e-9);
  row('terms', 'g: max rel diff (|g| >= 1e-3 max)', dg.elementwise);
  row('terms', 's: max|diff| / max|s|', ds.ofMax, ds.ofMax < 1e-9);
  row('terms', 's: max rel diff (|s| >= 1e-3 max)', ds.elementwise);
  row('terms', 'error v rel diff', Math.abs(v - ref.terms_v) / ref.terms_v,
      Math.abs(v - ref.terms_v) / ref.terms_v < 1e-12);
  row('terms', 'dL(R) abs diff', Math.abs(eye.dL(R) - ref.dL_R), Math.abs(eye.dL(R) - ref.dL_R) < 1e-9);
}

// ── end to end ──────────────────────────────────────────────────────────
let py = null;
try { py = JSON.parse(readFileSync(join(dir, 'py_solve.json'), 'utf8')); } catch { /* --no-solve */ }
if (!flag('--stages-only')) {
  console.log(`solving ${problemJson.lines} lines in a fresh Node process ...`);
  const child = spawnSync(process.execPath, [fileURLToPath(import.meta.url), dir, '--solve-only',
    ...(flag('--py-trig') ? ['--py-trig'] : [])], { stdio: ['ignore', 'inherit', 'inherit'] });
  if (child.status !== 0) throw new Error('JS solve failed');
  const js = JSON.parse(readFileSync(join(dir, 'js_solve.json'), 'utf8'));
  row('solve', 'JS lines laid', js.order.length);
  row('solve', 'JS time (s)', +js.total_s.toFixed(2));
  row('solve', 'JS peak RSS (MB)', Math.round(js.peak_rss_kb / 1024));
  if (py) {
    row('solve', 'Python lines laid', py.order.length);
    row('solve', 'Python time (s)', +py.total_s.toFixed(2));
    row('solve', 'Python peak RSS (MB)', Math.round(py.peak_rss_kb / 1024));
    const startsSame = js.paths.every((p, k) => p[0] === py.paths[k][0]);
    row('solve', 'start nails identical', startsSame, startsSame);
    const a = steps(js), b = steps(py);
    let first = -1;
    for (let i = 0; i < Math.max(a.length, b.length); i++) {
      if (!a[i] || !b[i] || a[i][0] !== b[i][0] || a[i][1] !== b[i][1]) { first = i; break; }
    }
    row('solve', 'paths identical', first < 0 && startsSame, first < 0 && startsSame);
    row('solve', 'first differing line (1-based)', first < 0 ? 'none' : first + 1);
    const common = first < 0 ? a.length : first;
    let gr = 0;
    for (let i = 0; i < common; i++) gr = Math.max(gr, Math.abs(js.gains[i] - py.gains[i]) / Math.abs(py.gains[i]));
    // ~1e-14 with Python's float64 gradient; ~1e-7 would mean its float32 one (fast_grad)
    // Python's float32 gradient (--fast-grad) differs from this float64 one by ~1e-7
    row('solve', 'gains max rel diff (common prefix)', gr, gr < (problemJson.fast_grad ? 1e-4 : 1e-9));
    const cpPy = new Map(py.checkpoints.map(([n, d]) => [n, d]));
    let dcp = 0, dcpPre = 0;
    for (const [n, d] of js.checkpoints) {
      if (!cpPy.has(n)) continue;
      const diff = Math.abs(d - cpPy.get(n));
      dcp = Math.max(dcp, diff);
      if (first < 0 || n <= first) dcpPre = Math.max(dcpPre, diff);
    }
    row('solve', 'checkpoint dL max abs diff (all)', dcp);
    row('solve', 'checkpoint dL max abs diff (before divergence)', dcpPre, dcpPre < 1e-9);
    row('solve', 'best (JS / Python)', `${js.best} / ${py.best}`, js.best === py.best);
    const last = (r) => r.checkpoints[r.checkpoints.length - 1][1];
    const minCp = (r) => Math.min(...r.checkpoints.map((c) => c[1]));
    row('solve', 'final checkpoint dL (JS / Python)', `${last(js).toFixed(4)} / ${last(py).toFixed(4)}`);
    row('solve', 'best checkpoint dL (JS / Python)', `${minCp(js).toFixed(4)} / ${minCp(py).toFixed(4)}`);
    report.checkpoints = { js: js.checkpoints, py: py.checkpoints };
  }
  if (flag('--score')) {
    for (const f of ['js_solve.json', ...(py ? ['py_solve.json'] : [])]) {
      const r = spawnSync('python3', [join(ROOT, 'tools', 'export_problem.py'), 'score', join(dir, f)],
        { encoding: 'utf8', env: { ...process.env, NUMBA_NUM_THREADS: '1' } });
      if (r.status !== 0) { console.error(r.stderr); throw new Error('scoring failed'); }
      process.stdout.write(r.stdout);
      report.score = report.score ?? {};
      report.score[f] = JSON.parse(readFileSync(join(dir, f.replace('.json', '.score.json')), 'utf8'));
    }
    if (report.score['py_solve.json']) {
      for (const tag of ['full', 'best']) {
        const d = report.score['js_solve.json'][tag].dL_2m - report.score['py_solve.json'][tag].dL_2m;
        row('score', `physical dL(2 m) JS - Python (${tag})`, +d.toFixed(4), Math.abs(d) < 0.02);
      }
    }
  }
}

// ── report ──────────────────────────────────────────────────────────────
const w = [0, 1, 2].map((i) => Math.max(...rows.map((r) => r[i].length)));
console.log(`\ncase ${problemJson.case}${flag('--py-trig') ? ' (Python nail positions)' : ''}`);
for (const r of rows) console.log(`${r[0].padEnd(w[0])}  ${r[1].padEnd(w[1])}  ${r[2].padStart(w[2])}  ${r[3]}`);
// Tolerances are guards, far looser than what is observed (~1e-15 relative
// where the FFTs differ, exact elsewhere). Any DIFF fails the run.
const failed = rows.filter((r) => r[3] === 'DIFF');
writeFileSync(join(dir, flag('--py-trig') ? 'check_pytrig.json' : 'check.json'), JSON.stringify(report, null, 1));
if (failed.length) {
  console.error(`\n${failed.length} check(s) failed: ${failed.map((r) => `${r[0]} / ${r[1]}`).join('; ')}`);
  process.exit(1);
}
console.log('\nall checks passed');
