"""python run.py <layout,layout,...> <images|dev|full> [out_tag]   (NUMBA_NUM_THREADS=1)"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo import *

LAYOUTS = {
    'rim240':      dict(rim=240),
    'rim360':      dict(rim=360),
    'rim180+in60': dict(rim=180, rings=((60, 0.5),)),
    'rim180+in60r7': dict(rim=180, rings=((60, 0.7),)),
    'rim240+in60': dict(rim=240, rings=((60, 0.5),)),
    'rim240+in60r7': dict(rim=240, rings=((60, 0.7),)),
    'rim240+in120': dict(rim=240, rings=((120, 0.6),)),
    'rim240+2ring': dict(rim=240, rings=((72, 0.7), (36, 0.4))),
    'rim180+2ring': dict(rim=180, rings=((40, 0.7), (20, 0.4))),
    'rim240+grid': dict(rim=240, grid=(60.0, 0.85)),
    'rim180+grid': dict(rim=180, grid=(60.0, 0.85)),
    'rim240+in60-ml25': dict(rim=240, rings=((60, 0.5),), min_len=25.0),
    'rim120+in120': dict(rim=120, rings=((120, 0.6),)),
    'rim240+grid40': dict(rim=240, grid=(40.0, 0.9)),
    'rim240+grid30': dict(rim=240, grid=(30.0, 0.9)),
    'rim240+grid25-ml20': dict(rim=240, grid=(25.0, 0.9), min_len=20.0),
    'rim240+dark60': dict(rim=240, dark=(60, 30.0)),
    'rim240+dark120': dict(rim=240, dark=(120, 25.0), min_len=30.0),
    'rim180+dark60': dict(rim=180, dark=(60, 30.0)),
    'rim240+in240': dict(rim=240, rings=((120, 0.8), (72, 0.55), (48, 0.3))),
}
TAG = os.environ.get('W1_TAG', '')
HEADS = HEAD_R > 0
OUTD = os.path.join(common.OUT, 'W1_geometry')
BUD = (2000, 4000)


def run(layout, name, tag='classic', heads=HEADS):
    setup = SETUPS['classic']
    img = testset.load(name)
    spec = dict(LAYOUTS[layout])
    if 'dark' in spec:
        cnt, sep = spec.pop('dark')
        spec['extra'] = dark_nails(img, cnt, sep)
    lay = Layout(layout, **spec)
    lp = make_problem(img, setup, lay)
    rows = []
    lname = layout + TAG
    t0 = time.perf_counter()
    paths, _ = greedy(lp, max(BUD), heads)
    t_solve = time.perf_counter() - t0
    ks, ds, cs = real_curve(lp, paths, 100, heads)
    for b in BUD:
        ok = ks <= b
        c = cs[ok][int(np.argmin(ds[ok]))]
        p = [paths[0][:c[0] + 1]]
        sc = score(p, lay, setup, name, heads)
        r = dict(layout=lname, image=name, budget=b, solve_s=t_solve, **sc, held_out=name in testset.HELD_OUT)
        rows.append(r)
        os.makedirs(os.path.join(OUTD, lname), exist_ok=True)
        np.save(os.path.join(OUTD, layout, f'{b}_{name}.npy'), p[0].astype(np.int16))
        print(f"{lname:22s} {name:10s} {b} dL2 {r['dL_2m']:6.2f} dL1 {r['dL_1m']:6.2f} ms {r['ms_ssim_2m']:.3f} "
              f"lines {r['lines']} thr {r['thread_m']:.0f}m inner_used {r['inner_used']}/{r['n_inner']} "
              f"wrapsI {r['mean_wraps_inner']:.1f} {t_solve:.0f}s", flush=True)
    return rows


if __name__ == '__main__':
    lays = sys.argv[1].split(',')
    imgs = {'dev': common.DEV, 'full': common.FULL}.get(sys.argv[2], sys.argv[2].split(','))
    out = sys.argv[3] if len(sys.argv) > 3 else 'rows'
    path = os.path.join(OUTD, out + '.json')
    allrows = json.load(open(path)) if os.path.exists(path) else []
    for l in lays:
        for n in imgs:
            if any(r['layout'] == l + TAG and r['image'] == n for r in allrows):
                continue
            allrows += run(l, n)
            json.dump(allrows, open(path, 'w'), indent=1)
