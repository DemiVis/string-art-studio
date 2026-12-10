"""two-tone (black + white on mid grey) greedy + real-piece stop on a layout.  python run_tt.py layouts images out"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo import *
import run as R

SK = 'two-tone'


def run_one(layout, name, budget=4000):
    setup = SETUPS[SK]
    img = testset.load(name)
    lay = Layout(layout, **R.LAYOUTS[layout])
    lp = make_problem(img, setup, lay)
    t0 = time.perf_counter()
    paths, order = greedy(lp, budget)
    t_solve = time.perf_counter() - t0
    obj = perceptual.Perceptual(lp)
    rp = RealPieceXY(lp)
    at = [int(p[0]) for p in paths]; pos = [0] * len(paths)
    ks, ds = [0], [obj.dL(rp.reflectance())]
    for m, k in enumerate(order, start=1):
        pos[k] += 1
        b = int(paths[k][pos[k]]); rp.add(k, at[k], b); at[k] = b
        if m % 100 == 0 or m == len(order):
            ks.append(m); ds.append(obj.dL(rp.reflectance()))
    rows = []
    for bud in (2000, 4000):
        ok = np.array(ks) <= bud
        m = int(np.array(ks)[ok][int(np.argmin(np.array(ds)[ok]))])
        p = layers.prefix(paths, order, m)
        sc = score_tt(p, lay, setup, name)
        r = dict(layout='tt:' + layout, image=name, budget=bud, solve_s=t_solve, held_out=name in testset.HELD_OUT, **sc)
        rows.append(r)
        os.makedirs(os.path.join(R.OUTD, 'tt_' + layout), exist_ok=True)
        np.savez_compressed(os.path.join(R.OUTD, 'tt_' + layout, f'{bud}_{name}.npz'), *[q.astype(np.int16) for q in p])
        print(f"tt:{layout:16s} {name:10s} {bud} dL2 {r['dL_2m']:6.2f} dL1 {r['dL_1m']:6.2f} ms {r['ms_ssim_2m']:.3f} lines {r['lines']} "
              f"inner_used {r['inner_used']}/{r['n_inner']} wrapsI {r['mean_wraps_inner']:.1f} {t_solve:.0f}s", flush=True)
    return rows


def score_tt(p, lay, setup, name):
    """as geo.score but nail heads drawn black on top of the threads"""
    phys = setup.physical()
    lin = simulate(p, lay, setup.threads, setup.board, phys, heads=True, head_refl=setup.threads[0])
    vts = common._target_views(name, setup)
    mask = physics.board_mask(phys.eval_px)
    out = {}
    for d in common.DISTANCES:
        vr = layers.view(lin, phys, d, board=[setup.board])[..., 0]
        out[f'dL_{d / 1000:g}m'] = float(np.sqrt(np.mean(((vr - vts[d])[mask] * 100) ** 2)))
        if d == 2000.0:
            out['ms_ssim_2m'] = metrics.likeness(vr, vts[d], mask, phys.eval_mm)['ms_ssim']
    visits = np.zeros(lay.n, np.int64); length = 0.0; lines = 0
    for q in p:
        if len(q) < 2: continue
        lines += len(q) - 1
        length += float(np.linalg.norm(lay.xy[q[1:]] - lay.xy[q[:-1]], axis=1).sum()); np.add.at(visits, q, 1)
    inner = visits[lay.n_rim:]
    out.update(lines=lines, thread_m=length / 1000, nails=lay.n, n_inner=lay.n - lay.n_rim, max_wraps=int(visits.max()),
               mean_wraps_inner=float(inner.mean()) if len(inner) else 0.0, inner_used=int((inner > 0).sum()) if len(inner) else 0)
    return out


if __name__ == '__main__':
    lays = sys.argv[1].split(',')
    imgs = {'dev': common.DEV, 'full': common.FULL}.get(sys.argv[2], sys.argv[2].split(','))
    path = os.path.join(R.OUTD, sys.argv[3] + '.json')
    rows = json.load(open(path)) if os.path.exists(path) else []
    for l in lays:
        for n in imgs:
            if any(r['layout'] == 'tt:' + l and r['image'] == n for r in rows):
                continue
            rows += run_one(l, n)
            json.dump(rows, open(path, 'w'), indent=1)
