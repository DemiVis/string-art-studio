"""E04 -- board tone and thread tones (polarity, two-tone) under the
physical model, at a fixed total of 4000 lines.

  W+k   white board, black thread          (the app's default set-up)
  B+w   black board, white thread          (light on dark)
  G+kw  mid-grey board, black then white thread, joint greedy
  W+kw  white board, black then white thread on top

Reflectances (linear): white board 1.0 (reference white), black board 0.04
(matte black paint, L* ~22), mid-grey board 0.20 (L* ~52), black thread
0.0056 (the app's #111111), white thread 0.80 (L* ~92).

    python experiments/e04_board_and_threads.py [image,...]
"""
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import layers, physics, testset  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'e04')
os.makedirs(OUT, exist_ok=True)
K_, W_ = 0.0056, 0.80
CONFIGS = {
    'W+k': ([[K_]], [1.0]),
    'B+w': ([[W_]], [0.04]),
    'G+kw': ([[K_], [W_]], [0.20]),
    'W+kw': ([[K_], [W_]], [1.0]),
}
TOTAL = 4000


def main(names):
    phys = physics.Physical()
    rows = []
    for name in names:
        t250 = testset.frame(name, 250)
        tev = testset.frame(name, phys.eval_px)
        tiles = []
        for label, (threads, board) in CONFIGS.items():
            lp = layers.LayerProblem(t250, threads=threads, board=board, size=250, phys=phys)
            t0 = time.perf_counter()
            paths, T = layers.joint_greedy(lp, [TOTAL] * len(threads), total=TOTAL)
            dt = time.perf_counter() - t0
            ev = layers.evaluate(paths, 240, threads, board, phys, tev)
            vr, vt = ev.pop('_views')
            if not tiles:
                tiles.append((vt[..., 0], f'{name} target'))
            tiles.append((vr[..., 0], f"{label} dL {ev['dL_rmse']:.1f}"))
            row = {'image': name, 'config': label, 'solve_s': dt,
                   'lines_per_layer': [len(p) - 1 for p in paths],
                   **{k: v for k, v in ev.items() if not k.startswith('_')}}
            rows.append(row)
            print(f"{name:10s} {label:5s} dL={ev['dL_rmse']:6.2f} ms={ev['ms_ssim']:.3f} "
                  f"lines={row['lines_per_layer']} {dt:5.1f}s", flush=True)
        px = 240
        g = Image.new('L', (px * len(tiles), px), 255)
        for i, (im, lab) in enumerate(tiles):
            t = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((px, px), Image.LANCZOS)
            ImageDraw.Draw(t).rectangle([0, 0, px, 12], fill=255)
            ImageDraw.Draw(t).text((2, 0), lab, fill=0)
            g.paste(t, (i * px, 0))
        g.save(os.path.join(OUT, f'{name}.png'))
        json.dump(rows, open(os.path.join(OUT, 'board_and_threads.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1].split(',') if len(sys.argv) > 1 else testset.NAMES)
