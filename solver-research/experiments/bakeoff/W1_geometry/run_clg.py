"""best solver (perceptual closed-loop joint greedy + real-piece stop) on a layout.
python run_clg.py layout images out"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo import *
import run as R
import clg_xy
SK = os.environ.get('W1_SETUP', 'classic')
PRE = 'clg:' if SK == 'classic' else 'clgtt:'
if SK != 'classic':
    import run_tt

def run_one(layout, name, budget=4000):
    setup = SETUPS[SK]
    img = testset.load(name)
    spec = dict(R.LAYOUTS[layout])
    lay = Layout(layout, **spec)
    t0 = time.perf_counter()
    paths, order, curve = clg_xy.solve(img, setup, budget, lay, mode='perc', g_every=4, stop=True)
    ks = np.array([c[0] for c in curve]); ds = np.array([c[1] for c in curve])
    m = int(ks[int(np.argmin(ds))])
    p = [np.asarray(paths[0])[:m + 1]]  # classic; multi-thread uses prefix below
    t_solve = time.perf_counter() - t0
    p = layers.prefix([np.asarray(q) for q in paths], order, m) if SK != 'classic' else p
    sc = score(p, lay, setup, name) if SK == 'classic' else run_tt.score_tt(p, lay, setup, name)
    r = dict(layout=PRE + layout, image=name, budget=budget, solve_s=t_solve, held_out=name in testset.HELD_OUT, **sc)
    os.makedirs(os.path.join(R.OUTD, PRE[:-1] + '_' + layout), exist_ok=True)
    np.savez_compressed(os.path.join(R.OUTD, PRE[:-1] + '_' + layout, f'{budget}_{name}.npz'), *[q.astype(np.int16) for q in p])
    print(f"{PRE}{layout:16s} {name:10s} dL2 {r['dL_2m']:6.2f} dL1 {r['dL_1m']:6.2f} ms {r['ms_ssim_2m']:.3f} lines {r['lines']} "
          f"thr {r['thread_m']:.0f}m inner_used {r['inner_used']}/{r['n_inner']} {t_solve:.0f}s", flush=True)
    return r

if __name__ == '__main__':
    lays = sys.argv[1].split(',')
    imgs = {'dev': common.DEV, 'full': common.FULL}.get(sys.argv[2], sys.argv[2].split(','))
    path = os.path.join(R.OUTD, sys.argv[3] + '.json')
    rows = json.load(open(path)) if os.path.exists(path) else []
    for l in lays:
        for n in imgs:
            if any(r['layout'] == PRE + l and r['image'] == n for r in rows):
                continue
            rows.append(run_one(l, n))
            json.dump(rows, open(path, 'w'), indent=1)
