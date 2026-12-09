"""Check that the Python port reproduces the JS worker's threading sequence.

    python tools/check_baseline.py [--images a,b,...] [--lines N]

Runs both on the same Float32 targets and compares paths nail-for-nail.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import baseline, geometry, testset  # noqa: E402


def js_solve(target, cfg: baseline.BaselineConfig):
    c = {
        'nails': cfg.nails, 'size': cfg.size, 'offsetRad': cfg.offset, 'channels': 1,
        'bg': [baseline.hex_grey(cfg.bg_hex)], 'bgHex': cfg.bg_hex,
        'minGap': cfg.min_gap, 'reuse': cfg.reuse, 'lenBias': cfg.len_bias,
        'earlyStop': cfg.early_stop, 'memBudget': 1600 * 1048576,
        'layers': [{'hex': h, 'rgb': [baseline.hex_grey(h)], 'alpha': a, 'lines': n, 'start': s}
                   for h, n, a, s in cfg.layer_list()],
    }
    with tempfile.TemporaryDirectory() as d:
        cp, tp, op = (os.path.join(d, f) for f in ('cfg.json', 't.f32', 'out.json'))
        json.dump(c, open(cp, 'w'))
        np.ascontiguousarray(target, dtype='<f4').tofile(tp)
        subprocess.run(['node', os.path.join(os.path.dirname(__file__), 'run_js_worker.mjs'),
                        cp, tp, op], check=True)
        out = json.load(open(op))
    paths = [np.array(p) for p in out['path']] or [np.array([cfg.start])]
    return paths, out['ms'] / 1000


def v8_nail_px(nails, size, offset):
    """Nail pixel coordinates exactly as V8 computes them in the worker."""
    js = ("const n=%d,S=%d,o=%r;const a=[];for(let i=0;i<n;i++){const t=o+(2*Math.PI*i)/n;"
          "a.push((0.5+0.5*Math.cos(t))*S,(0.5+0.5*Math.sin(t))*S);}"
          "process.stdout.write(JSON.stringify(a));") % (nails, size - 1, offset)
    out = subprocess.run(['node', '-e', js], check=True, capture_output=True, text=True).stdout
    return np.array(json.loads(out), dtype=np.float64).reshape(-1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default=','.join(testset.NAMES))
    ap.add_argument('--lines', type=int, default=4000)
    ap.add_argument('--variants', action='store_true', help='also test non-default guards')
    ap.add_argument('--libm-trig', action='store_true',
                    help="use the port's own cos/sin for nail positions instead of V8's")
    a = ap.parse_args()
    cfgs = [('defaults', baseline.BaselineConfig(lines=a.lines))]
    if a.variants:
        cfgs += [
            ('bias+0.4,gap3,reuse1', baseline.BaselineConfig(lines=a.lines, len_bias=0.4, min_gap=3, reuse=1.0)),
            ('no-early-stop,a.25', baseline.BaselineConfig(lines=a.lines, early_stop=False, alpha=0.25)),
            ('180 nails, 300px', baseline.BaselineConfig(lines=a.lines, nails=180, size=300, len_bias=-0.3)),
            ('grey board, k+w layers', baseline.BaselineConfig(
                bg_hex='#7c7c7c', layers=[('#111111', a.lines * 5 // 8, 0.10, 0),
                                          ('#e8e8e8', a.lines * 3 // 8, 0.10, 60)])),
        ]
    ok = True
    for label, cfg in cfgs:
        cache = None if a.libm_trig else geometry.ChordCache(
            cfg.nails, cfg.size, cfg.offset, xy_px=v8_nail_px(cfg.nails, cfg.size, cfg.offset))
        for name in a.images.split(','):
            tgt = testset.frame(name, cfg.size)
            # the app's target is luma of 8-bit canvas pixels; quantise likewise
            tgt = (np.round(tgt * 255) / 255).astype(np.float32)
            jps, js_s = js_solve(tgt, cfg)
            pr = baseline.solve(tgt, cfg, cache)
            pps = [p for p in pr.info['paths'] if len(p) > 1] or [pr.info['paths'][0]]  # the worker drops empty layers
            jp, pp = np.concatenate(jps), np.concatenate(pps)
            same = len(jps) == len(pps) and all(
                len(x) == len(y) and np.array_equal(x, y) for x, y in zip(jps, pps))
            first = -1 if same else int(np.argmax(np.r_[jp[:len(pp)] != pp[:len(jp)], True]))
            ok &= same
            print(f'{label:24s} {name:10s} js={len(jp)-len(jps):5d} lines {js_s:6.2f}s  '
                  f'py={len(pp)-len(pps):5d} lines {pr.solve_s:6.2f}s  '
                  f'{"IDENTICAL" if same else f"DIFFER at step {first}"}', flush=True)
    print('ALL IDENTICAL' if ok else 'MISMATCH')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
