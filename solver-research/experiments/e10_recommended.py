"""E10 -- everything recommended, together, against the app.

Two build budgets, each with the thread width that suits it (E09, and
subagent A's width = ink / lines rule), 360 nails jittered by +-0.25 of
the spacing (subagent A: removes ring moire, +0.5 dL over 240 nails), and
the set-up (board tone, thread order) chosen per image by
solver.choose_setup on a 120 px grid:

  quick      2000 lines, 0.45 mm thread  (~1.9 h of stringing)
  standard   3000 lines, 0.30 mm thread  (~2.9 h)

Reference: the app at its defaults (E07: up to 4000 lines, 0.2 mm, 240
nails). Scored physically at 1, 2 and 4 m on the 11 test images and the
held-out portrait.

    python experiments/e10_recommended.py [image,...] [--jobs 2]
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import layers, metrics, physics, solver, testset  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'e10')
CONFIGS = {'quick': (2000, 0.45), 'standard': (3000, 0.30)}
DISTANCES = (1000.0, 2000.0, 4000.0)


def run_image(name):
    img = testset.load(name)
    tev = testset.frame(name, 1000)
    rows, tiles = [], []
    for label, (lines, width) in CONFIGS.items():
        cands = {k: replace(s, thread_mm=width, nails=360, jitter=0.25)
                 for k, s in solver.PRESETS.items()}
        ranked = solver.choose_setup(img, cands, lines, working_px=120)
        setup = next(s for s in cands.values() if s.name == ranked[0][1].setup.name)
        plan = solver.solve(img, setup, lines, engine='model', stop=False)
        phys = setup.physical()
        lin = layers.simulate(plan.paths, setup.nails, [[t] for t in setup.threads],
                              [setup.board], phys, offset=setup.offset, angles=setup.angles())
        t = tev[..., None].copy()
        n = t.shape[0]
        c = (n - 1) / 2
        yy, xx = np.mgrid[0:n, 0:n]
        t[(xx - c) ** 2 + (yy - c) ** 2 > c * c] = physics.linear_to_srgb(np.array([setup.board]))
        mask = physics.board_mask(n)
        row = {'image': name, 'held_out': name in testset.HELD_OUT, 'config': label,
               'setup': setup.name, 'thread_mm': width, 'nails': setup.nails,
               'lines_per_layer': [len(p) - 1 for p in plan.paths],
               'solve_s': plan.solve_s + sum(p.solve_s for _, p in ranked)}
        for d in DISTANCES:
            vt = layers.view(physics.srgb_to_linear(t), phys, d, board=[setup.board])[..., 0]
            vr = layers.view(lin, phys, d, board=[setup.board])[..., 0]
            tag = f'{d / 1000:g}m'
            row[f'dL_{tag}'] = float(np.sqrt(np.mean(((vr - vt)[mask] * 100) ** 2)))
            row[f'ms_ssim_{tag}'] = metrics.likeness(vr, vt, mask, phys.eval_mm)['ms_ssim']
            if tag == '2m':
                if not tiles:
                    tiles.append((vt, f'{name}: photo at 2 m'))
                tiles.append((vr, f"{label}: {setup.name}, {width} mm, {plan.lines} lines, "
                                  f"dL {row['dL_2m']:.1f}"))
        row.update(metrics.cost(list(plan.paths), setup.nails, setup.diameter_mm,
                                offset=setup.offset, angles=setup.angles()))
        rows.append(row)
        print(f"{name:10s} {label:8s} {setup.name:15s} dL2m={row['dL_2m']:6.2f} "
              f"dL1m={row['dL_1m']:6.2f} ms={row['ms_ssim_2m']:.3f} lines={row['lines_per_layer']}",
              flush=True)
    px = 300
    g = Image.new('L', (px * len(tiles), px + 16), 255)
    for i, (im, lab) in enumerate(tiles):
        tl = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((px, px), Image.LANCZOS)
        g.paste(tl, (i * px, 16))
        ImageDraw.Draw(g).text((i * px + 3, 2), lab, fill=0)
    g.save(os.path.join(OUT, f'{name}.jpg'), quality=90)
    return rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    jobs = int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else 1
    names = args[0].split(',') if args and not args[0].isdigit() else testset.NAMES + list(testset.HELD_OUT)
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(jobs) as ex:
        rows = [r for rr in ex.map(run_image, names) for r in rr]
    json.dump(rows, open(os.path.join(OUT, 'recommended.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
