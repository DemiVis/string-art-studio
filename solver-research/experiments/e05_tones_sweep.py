"""E05 -- multi-tone thread on a toned board: board tone, layer order,
a third thread tone, and likeness vs line count. (Supersedes the first
pass, E04, which a solver bug spoilt: see RESEARCH_LOG.md.)

Threads (linear reflectance): k = black 0.0056 (the app's #111111),
w = white 0.80 (L* ~92), g = mid-grey 0.20. Boards: white 1.0, matte
black 0.04 (L* ~22) and greys 0.05 .. 0.50. Config names: board (W, B,
G<tone x100>) + threads bottom to top.
Joint greedy (sart/layers.py), cap 4000 lines in total; curves come from
prefixes of the joint solve order.

    python experiments/e05_tones_sweep.py [image,...] [--jobs 2]
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import layers, physics, testset  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'e05')
K_, W_, G_ = 0.0056, 0.80, 0.20
CONFIGS = {
    'W+k': ([K_], 1.0),
    'B+w': ([W_], 0.04),
    'G05+kw': ([K_, W_], 0.05),
    'G10+kw': ([K_, W_], 0.10),
    'G20+kw': ([K_, W_], 0.20),
    'G35+kw': ([K_, W_], 0.35),
    'G50+kw': ([K_, W_], 0.50),
    'G20+wk': ([W_, K_], 0.20),
    'G20+kgw': ([K_, G_, W_], 0.20),
    'W+kw': ([K_, W_], 1.0),
}
TOTAL = 4000
POINTS = (1000, 2000, 3000, 4000)


def run_image(name):
    phys = physics.Physical()
    t250 = testset.frame(name, 250)
    tev = testset.frame(name, phys.eval_px)
    rows, tiles = [], []
    for label, (thr, board) in CONFIGS.items():
        threads = [[t] for t in thr]
        lp = layers.LayerProblem(t250, threads=threads, board=[board], size=250, phys=phys)
        t0 = time.perf_counter()
        res = layers.joint_greedy(lp, [TOTAL] * len(thr), total=TOTAL)
        solve_s = time.perf_counter() - t0
        paths, T, order = res.paths, res.T, res.order
        R = np.full(T.shape[1], board)
        for k in range(len(thr)):
            R = R * T[k] + thr[k] * (1 - T[k])
        model_err = float(np.sum(lp.w * (layers.percept_np(R[:, None])[:, 0] - lp.f_target[:, 0]) ** 2))
        curve = []
        for m in POINTS:
            if m < len(order):
                ev = layers.evaluate(layers.prefix(paths, order, m), 240, threads, [board], phys, tev)
                curve.append({'lines': m, 'dL_rmse': ev['dL_rmse'], 'ms_ssim': ev['ms_ssim']})
        ev = layers.evaluate(paths, 240, threads, [board], phys, tev)
        vr, vt = ev.pop('_views')
        curve.append({'lines': ev['lines'], 'dL_rmse': ev['dL_rmse'], 'ms_ssim': ev['ms_ssim']})
        if not tiles:
            tiles.append((vt[..., 0], f'{name} target'))
        tiles.append((vr[..., 0], f"{label} dL {ev['dL_rmse']:.1f} L{ev['lines']}"))
        rows.append({'image': name, 'config': label, 'board': board, 'threads': thr,
                     'lines_per_layer': [len(p) - 1 for p in paths], 'curve': curve,
                     'model_err': model_err, 'solve_s': solve_s,
                     **{k: v for k, v in ev.items() if not k.startswith('_')}})
        print(f"{name:10s} {label:8s} dL={ev['dL_rmse']:6.2f} ms={ev['ms_ssim']:.3f} "
              f"lines={rows[-1]['lines_per_layer']}", flush=True)
    px = 220
    g = Image.new('L', (px * len(tiles), px), 255)
    for i, (im, lab) in enumerate(tiles):
        t = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((px, px), Image.LANCZOS)
        d = ImageDraw.Draw(t)
        d.rectangle([0, 0, px, 12], fill=255)
        d.text((2, 0), lab, fill=0)
        g.paste(t, (i * px, 0))
    g.save(os.path.join(OUT, f'{name}.png'))
    json.dump(rows, open(os.path.join(OUT, f'{name}.json'), 'w'), indent=1)
    return rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    jobs = int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else 1
    names = args[0].split(',') if args and args[0] != str(jobs) else testset.NAMES
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(jobs) as ex:
        allrows = [r for rows in ex.map(run_image, names) for r in rows]
    json.dump(allrows, open(os.path.join(OUT, 'tones_sweep.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
