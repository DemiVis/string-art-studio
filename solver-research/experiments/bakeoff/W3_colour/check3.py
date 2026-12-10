"""Verify baseline3 against the real worker (3 channels) under Node: identical sequences."""
import json, os, subprocess, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
import baseline3, colour_set
from check_baseline import v8_nail_px
from sart import geometry

APP_LAYERS = lambda lines: [('#ffee00', lines // 4, 0.10, 0), ('#00aeef', lines // 4, 0.10, 60),
                            ('#ec008c', lines // 4, 0.10, 120), ('#111111', lines // 4, 0.10, 180)]


def js3(target, layers, bg_hex, nails=240, size=500, offset=geometry.DEFAULT_OFFSET, min_gap=8, reuse=0.3):
    c = {'nails': nails, 'size': size, 'offsetRad': offset, 'channels': 3, 'bg': baseline3.hex_rgb(bg_hex),
         'bgHex': bg_hex, 'minGap': min_gap, 'reuse': reuse, 'lenBias': 0, 'earlyStop': True,
         'memBudget': 1600 * 1048576,
         'layers': [{'hex': h, 'rgb': baseline3.hex_rgb(h), 'alpha': a, 'lines': n, 'start': s} for h, n, a, s in layers]}
    with tempfile.TemporaryDirectory() as d:
        cp, tp, op = (os.path.join(d, f) for f in ('cfg.json', 't.f32', 'out.json'))
        json.dump(c, open(cp, 'w'))
        np.ascontiguousarray(target, dtype='<f4').tofile(tp)
        subprocess.run(['node', os.path.join(HERE, '..', '..', '..', 'tools', 'run_js_worker.mjs'), cp, tp, op], check=True)
        out = json.load(open(op))
    return [np.array(p) for p in out['path']], out['ms'] / 1000


if __name__ == '__main__':
    lines = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    cc = geometry.ChordCache(240, 500, geometry.DEFAULT_OFFSET, xy_px=v8_nail_px(240, 500, geometry.DEFAULT_OFFSET))
    ok = True
    for name in sys.argv[2].split(',') if len(sys.argv) > 2 else ['astronaut', 'coffee']:
        t = (np.round(colour_set.frame(name, 500) * 255) / 255).astype(np.float32)
        L = APP_LAYERS(lines)
        jp, js_s = js3(t, L, '#ffffff')
        pp, _, py_s = baseline3.solve3(t, L, cache=cc)
        pp = [p for p in pp if len(p) > 1]
        same = len(jp) == len(pp) and all(np.array_equal(a, b) for a, b in zip(jp, pp))
        ok &= same
        print(f'{name}: js {[len(p)-1 for p in jp]} {js_s:.1f}s  py {[len(p)-1 for p in pp]} {py_s:.1f}s  '
              f'{"IDENTICAL" if same else "DIFFER"}', flush=True)
    print('ALL IDENTICAL' if ok else 'MISMATCH')
