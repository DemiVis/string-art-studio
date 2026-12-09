"""eA5 -- nail layout: uniform vs jittered vs image-adaptive spacing
(600 mm board, 0.2 mm thread by default, physical greedy).

Layouts (sart/geom_layouts.py):
  uniform            the app's
  jitter f           +-f x spacing random angular jitter (seed 0)
  edge lam           denser where edge-tangent lines meet the rim
  usage lam          denser where a 3x-nails pilot solve ends its chords
Adaptive spacing is clamped to 0.5..2 x the uniform spacing.

    python experiments/eA5_layout.py                              # 4 images, 7 layouts, 0.2 mm
    python experiments/eA5_layout.py --images all --width 0.3 --layouts uniform,jitter:0.3,usage:0.5
    python experiments/eA5_layout.py --width 0.2 --layouts uniform,jitter:0.25 --tag j025
    python experiments/eA5b_rings.py --name n240_w0.2              # ring-moire scores
    python experiments/eA5b_rings.py --name n240_w0.3_all11
    python experiments/eA5b_rings.py --name j025

Writes results/eA5_layout/<name>{.json,_paths.npz,_summary.csv,_summary.md,_grid*.png}, name = n<N>_w<width>[_all11].
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import eA_common as C  # noqa: E402

LAYOUTS = [('uniform',), ('jitter', 0.15), ('jitter', 0.3), ('edge', 0.5), ('edge', 1.0),
           ('usage', 0.5), ('usage', 1.0)]   # jitter 0.3 keeps >= 3.1 mm spacing at 240 nails


def lab(lay):
    return lay[0] if len(lay) == 1 else f'{lay[0]} {lay[1]}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default=','.join(C.EXPLORE))
    ap.add_argument('--nails', type=int, default=240)
    ap.add_argument('--width', type=float, default=0.2)
    ap.add_argument('--layouts', default=None, help='e.g. uniform,jitter:0.45,edge:0.6')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    images = C.testset.NAMES if a.images == 'all' else a.images.split(',')
    lays = LAYOUTS
    if a.layouts:
        lays = [tuple([p.split(':')[0]] + [float(x) for x in p.split(':')[1:]]) for p in a.layouts.split(',')]
    g = max(1, round(8 * a.nails / 240))
    cf = [{'label': lab(l), 'layout': l, 'nails': a.nails, 'min_gap': g, 'thread_mm': a.width,
           'distances': (1000.0, 2000.0)} for l in lays]
    out = C.outdir('eA5_layout')
    name = (a.tag or f'n{a.nails}_w{a.width}') + ('_all11' if a.images == 'all' else '')
    jobs = [(im, c) for c in sorted(cf, key=lambda c: c['layout'][0] != 'usage') for im in images]
    t0 = time.perf_counter()
    res = C.run_jobs(C.run_config, jobs, a.workers)
    print(f'{len(jobs)} jobs in {time.perf_counter() - t0:.0f}s')
    C.save_runs(res, out, name)
    summ = C.summarise_configs(res, fixed=(1000, 2000, 3000, 4000), extra_keys=('dL_rmse@1m',))
    C.write_csv(summ, os.path.join(out, f'{name}_summary.csv'))
    labels = [c['label'] for c in cf]
    md = C.mean_table(summ, labels, [('dL@1000', '{:.2f}'), ('dL@2000', '{:.2f}'), ('dL@4000', '{:.2f}'),
                                      ('dL_rmse@1m@4000', '{:.2f}'), ('ms@4000', '{:.3f}'),
                                      ('best_dL', '{:.2f}'), ('best_k', '{:.0f}'), ('stopped_at', '{:.0f}'),
                                      ('max_wraps@4000', '{:.0f}'), ('min_spacing_mm', '{:.1f}')])
    # paired differences vs uniform
    import numpy as np
    base = {s['image']: s for s in summ if s['label'] == 'uniform'}
    md += '\n\n| config | mean d(dL@4000) vs uniform | wins | mean d(best dL) | wins |\n|---|---|---|---|---|\n'
    for l in labels[1:]:
        rs = [s for s in summ if s['label'] == l and s['image'] in base]
        d4 = [s['dL@4000'] - base[s['image']]['dL@4000'] for s in rs
              if s['dL@4000'] is not None and base[s['image']]['dL@4000'] is not None]
        db = [s['best_dL'] - base[s['image']]['best_dL'] for s in rs]
        if rs:
            md += (f'| {l} | {np.mean(d4):+.2f} | {sum(x < 0 for x in d4)}/{len(d4)} | '
                   f'{np.mean(db):+.2f} | {sum(x < 0 for x in db)}/{len(db)} |\n')
    open(os.path.join(out, f'{name}_summary.md'), 'w').write(md + '\n')
    print(md)
    show = images if len(images) <= 4 else ['astronaut', 'cat', 'horse', 'logo']
    C.config_grids(res, show, labels, out, name, key=4000)


if __name__ == '__main__':
    main()
