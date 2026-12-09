"""eA7 -- the recommended physical setup end to end, against the app.

Recommended (eA1-eA6): thread width K / budget from the 100 px pilot solve
(eA6), 360 nails with +-0.25-spacing jitter (eA3, eA5), physical greedy run
to the budget. 600 mm board. Compared with the app's solver at its defaults
(4000 lines, 240 uniform nails, scored with 0.2 mm thread).

    python experiments/eA7_combined.py --images all

Needs results/eA6_recommend/ink.csv (K_pilot). Writes results/eA7_combined/:
runs.json, summary.{csv,md}, grid_2m.png, grid_2m_centre.png.
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import eA_common as C  # noqa: E402

import numpy as np  # noqa: E402

BUDGETS = (3000, 4000)
NAILS = 360
JITTER = 0.25          # keeps >= 2.6 mm between nails at 360 nails on 600 mm (0.3 gives 2.1 mm)
SHOW = ('astronaut', 'cat', 'coins', 'horse', 'fog')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default=','.join(C.EXPLORE))
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    images = C.testset.NAMES if a.images == 'all' else a.images.split(',')
    K = {r['image']: float(r['K_pilot'])
         for r in csv.DictReader(open(os.path.join(C.RESULTS, 'eA6_recommend', 'ink.csv')))}
    out = C.outdir('eA7_combined')
    jobs = []
    for im in images:
        jobs.append((im, {'label': 'app', 'baseline': True, 'nails': 240, 'thread_mm': 0.2,
                          'snap_lines': (4000,)}))
        for B in BUDGETS:
            w = round(float(np.clip(K[im] / B, 0.08, 1.2)), 4)
            jobs.append((im, {'label': f'rec {B}', 'thread_mm': w, 'nails': NAILS,
                              'min_gap': round(8 * NAILS / 240), 'layout': ('jitter', JITTER),
                              'lines': B, 'snap_lines': (B,)}))
    t0 = time.perf_counter()
    res = C.run_jobs(C.run_config, jobs, a.workers)
    print(f'{len(jobs)} jobs in {time.perf_counter() - t0:.0f}s')
    C.save_runs(res, out, 'runs')
    summ = []
    for r in res:
        f = r['rows'][-1]
        summ.append({'image': r['image'], 'label': r['label'], 'thread_mm': r['cfg']['thread_mm'],
                     'nails': r['cfg']['nails'], 'lines': f['k'], 'dL': f['dL_rmse'],
                     'dL_1m': f['dL_rmse@1m'], 'dL_4m': f['dL_rmse@4m'], 'ms': f['ms_ssim'],
                     'thread_m': f['thread_m'], 'max_wraps': f['max_wraps'],
                     'wrap_stack_mm': f['max_wraps'] * r['cfg']['thread_mm'], 'build_h': f['build_h'],
                     'min_spacing_mm': f['min_nail_spacing_mm']})
    C.write_csv(summ, os.path.join(out, 'summary.csv'))
    app = {s['image']: s for s in summ if s['label'] == 'app'}
    keys = ('thread_mm', 'lines', 'build_h', 'dL', 'dL_1m', 'dL_4m', 'ms', 'thread_m', 'max_wraps',
            'wrap_stack_mm', 'min_spacing_mm')
    md = [f'{len(images)} images; app = the app solver at its defaults (0.2 mm thread physics); '
          f'rec = width K/budget, {NAILS} nails jittered +-{JITTER} spacing, physical greedy.', '',
          '| setup | ' + ' | '.join(keys) + ' | dL vs app | dL wins | MS-SSIM wins |',
          '|---' * (len(keys) + 4) + '|']
    for lab in ['app'] + [f'rec {B}' for B in BUDGETS]:
        rs = [s for s in summ if s['label'] == lab]
        d = [s['dL'] - app[s['image']]['dL'] for s in rs]
        cells = ' | '.join((f'{np.mean([s[k] for s in rs]):.3f}' if k in ('ms', 'thread_mm')
                            else f'{np.mean([s[k] for s in rs]):.2f}') for k in keys)
        md.append(f'| {lab} | {cells} | {np.mean(d):+.2f} ({100 * np.mean(d) / np.mean([app[s["image"]]["dL"] for s in rs]):+.1f} %) | '
                  f'{sum(x < 0 for x in d)}/{len(rs)} | '
                  f'{sum(s["ms"] > app[s["image"]]["ms"] for s in rs)}/{len(rs)} |')
    md += ['', '| image | app dL | ' + ' | '.join(f'rec {B}: width -> dL (MS-SSIM)' for B in BUDGETS) + ' |',
           '|---' * (len(BUDGETS) + 2) + '|']
    for im in images:
        cells = []
        for B in BUDGETS:
            s = [x for x in summ if x['image'] == im and x['label'] == f'rec {B}'][0]
            cells.append(f"{s['thread_mm']:.2f} mm -> {s['dL']:.2f} ({s['ms']:.3f})")
        md.append(f"| {im} | {app[im]['dL']:.2f} ({app[im]['ms']:.3f}) | " + ' | '.join(cells) + ' |')
    open(os.path.join(out, 'summary.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    # pictures
    by = {(r['image'], r['label']): r for r in res}
    phys0 = C.physics.Physical()
    rf, rc = [], []
    for im in [i for i in SHOW if i in images]:
        ts = C.target_snap(im, phys0)
        tv2 = C.physics.target_view(C.testset.frame(im, phys0.eval_px), phys0)
        a1 = [C.tile(ts['full'], 300, f'{im} target', 'photo seen at 2 m')]
        a2 = [C.tile(C._u8(tv2[350:650, 350:650]), 300, f'{im} target (centre)', 'photo seen at 2 m')]
        for lab, key in [('app', 4000)] + [(f'rec {B}', B) for B in BUDGETS]:
            r = by[(im, lab)]
            sn = r['snaps'].get(key) or r['snaps']['best']
            name = 'app solver, 240 nails' if lab == 'app' else f"{r['cfg']['thread_mm']:.2f} mm, {NAILS} jit."
            a1.append(C.tile(sn['full'], 300, f"{name} L{sn['k']}", f"dL {sn['dL']:.1f} (2 m)"))
            a2.append(C.tile(sn['crop2m'], 300, f"{name} L{sn['k']}", f"dL {sn['dL']:.1f} (2 m)"))
        rf.append(a1)
        rc.append(a2)
    C.grid(rf, 300, os.path.join(out, 'grid_2m.png'))
    C.grid(rc, 300, os.path.join(out, 'grid_2m_centre.png'))


if __name__ == '__main__':
    main()
