"""E02 -- do the metrics agree with the eye?

For four images, make six baseline results that differ in visibly different
ways (thread opacity alpha and line count), render each as the eye would
see it at 2 m, and write a grid plus every metric. The grid is then ranked
by eye (see RESEARCH_LOG.md) and the rankings compared.

    python experiments/e02_metric_vs_eye.py
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import baseline, metrics, physics, testset  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'e02')
os.makedirs(OUT, exist_ok=True)
VARIANTS = [(0.05, 4000), (0.10, 1500), (0.10, 4000), (0.20, 4000), (0.35, 4000), (0.10, 8000)]
NAMES = ['astronaut', 'cat', 'horse', 'flat']


def tile(img, px, label):
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((px, px), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, px, 14], fill=255)
    d.text((3, 1), label, fill=0)
    return im


def main():
    phys = physics.Physical()
    rows = []
    for name in NAMES:
        t500 = np.round(testset.frame(name, 500) * 255) / 255
        tev = testset.frame(name, 1000)
        tiles_far, tiles_near = [], []
        vt = physics.target_view(tev, phys)
        tiles_far.append(tile(vt, 260, f'{name} target'))
        tiles_near.append(tile(vt[250:750, 250:750], 400, 'target (centre)'))
        for k, (a, L) in enumerate(VARIANTS):
            r = baseline.solve(t500, baseline.BaselineConfig(alpha=a, lines=L, early_stop=True))
            m = metrics.evaluate(r.path, 240, phys, tev, return_views=True)
            vr = m['_views'][phys.distance_mm][0]
            lab = f'{"ABCDEF"[k]} a={a} L={m["lines"]}'
            tiles_far.append(tile(vr, 260, lab))
            tiles_near.append(tile(vr[250:750, 250:750], 400, lab))
            rows.append({'image': name, 'variant': 'ABCDEF'[k], 'alpha': a, 'lines_req': L,
                         **{k2: v for k2, v in m.items() if not k2.startswith('_')}})
            print(name, lab, {k2: round(m[k2], 4) for k2 in ('dL_rmse', 'ms_ssim', 'ssim', 'gmsd', 'corr', 'tone_rmse')}, flush=True)
        for tiles, px, tag in ((tiles_far, 260, 'far'), (tiles_near, 400, 'near')):
            g = Image.new('L', (px * len(tiles), px), 255)
            for i, t in enumerate(tiles):
                g.paste(t, (i * px, 0))
            g.save(os.path.join(OUT, f'{name}_{tag}.png'))
    json.dump(rows, open(os.path.join(OUT, 'metrics.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
