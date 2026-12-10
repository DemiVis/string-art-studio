import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clg import *
from common import *
if __name__ == '__main__':
    kw = json.loads(sys.argv[1]); setup_key = sys.argv[2] if len(sys.argv) > 2 else 'two-tone'
    imgs = sys.argv[3].split(',') if len(sys.argv) > 3 else DEV
    setup = SETUPS[setup_key]; res = []
    for name in imgs:
        img = testset.load(name); t0 = time.time()
        paths, order, curve = solve(img, setup, 2000, **kw); ts = time.time() - t0
        sc = score(paths, setup, name); res.append(sc)
        print(name, kw, [len(p)-1 for p in paths], 't %.0f' % ts, {k: round(v, 3) for k, v in sc.items() if k.startswith(('dL_2', 'ms'))}, 'curve min %.2f at %d' % min((d, k) for k, d in curve)[::-1] if False else '', flush=True)
    print('MEAN', kw, np.mean([r['dL_2m'] for r in res]), np.mean([r['ms_ssim_2m'] for r in res]))
