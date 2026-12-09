// Run the app's real solver worker (js/stringart.worker.js) under Node.
//
//   node run_js_worker.mjs <cfg.json> <target.f32> <out.json>
//
// cfg.json holds the worker's `cfg` fields except `target`, which is read
// from a raw little-endian Float32 file. Writes {path, stats, ms} to out.json.
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import vm from 'node:vm';

const [cfgPath, tgtPath, outPath] = process.argv.slice(2);
const here = dirname(fileURLToPath(import.meta.url));
const workerSrc = readFileSync(join(here, '..', '..', 'js', 'stringart.worker.js'), 'utf8');

const cfg = JSON.parse(readFileSync(cfgPath, 'utf8'));
const buf = readFileSync(tgtPath);
cfg.target = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);

const t0 = performance.now();
const self = {
  postMessage(m) {
    if (m.type === 'error') { console.error(m.message); process.exit(2); }
    if (m.type === 'done') {
      writeFileSync(outPath, JSON.stringify({
        path: m.layers.map((L) => L.path), stats: m.stats, ms: performance.now() - t0,
      }));
    }
  },
};
const ctx = vm.createContext({ self, performance, setTimeout, Math, Float32Array,
  Float64Array, Uint32Array, Uint16Array, Uint8Array, Infinity, console });
vm.runInContext(workerSrc, ctx);
self.onmessage({ data: { type: 'start', cfg } });
