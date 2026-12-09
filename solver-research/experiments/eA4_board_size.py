"""eA4 -- board diameter with the same thread (0.2 mm), physical greedy.

Every result is scored at a fixed 2 m AND at a distance proportional to the
diameter (2 m x D / 600 mm: the piece fills the same angle of view).

Configs: D in {300, 450, 600, 900} mm with 240 nails ('n240'), and with the
nail spacing of the default board (7.85 mm: N = 120, 180, 240, 360; 'sp')
plus a similarity check: D = 900 mm with 0.3 mm thread must match
D = 600 mm with 0.2 mm thread when both are viewed proportionally.

    python experiments/eA4_board_size.py --images all --sets n240
    python experiments/eA4_board_size.py --sets sp,sim

Writes results/eA4_board_size/<sets>[_all11]{.json,_paths.npz,_summary.csv,_summary.md,_grid*.png}.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import eA_common as C  # noqa: E402

import numpy as np  # noqa: E402

DIAMS = (300.0, 450.0, 600.0, 900.0)


def prop(D):
    return 2000.0 * D / 600.0


def configs(sets):
    cf = []
    for D in DIAMS:
        dist = tuple(sorted({2000.0, prop(D)}))
        if 'n240' in sets:
            cf.append({'label': f'D{D:.0f} N240', 'diameter_mm': D, 'nails': 240,
                       'thread_mm': 0.2, 'distances': dist, 'D': D})
        if 'sp' in sets and D != 600.0:
            n = int(round(240 * D / 600.0))
            cf.append({'label': f'D{D:.0f} N{n}', 'diameter_mm': D, 'nails': n,
                       'min_gap': max(1, round(8 * n / 240)), 'thread_mm': 0.2,
                       'distances': dist, 'D': D})
    if 'sim' in sets:
        cf.append({'label': 'D900 N240 w0.3', 'diameter_mm': 900.0, 'nails': 240,
                   'thread_mm': 0.3, 'distances': (2000.0, 3000.0), 'D': 900.0})
    return cf


def summarise(res):
    out = []
    for r in res:
        D = r['cfg']['D']
        kf = 'dL_rmse'
        kp = kf if D == 600.0 else f'dL_rmse@{prop(D) / 1000:g}m'
        mp = 'ms_ssim' if D == 600.0 else f'ms_ssim@{prop(D) / 1000:g}m'
        rows = r['rows']
        r4 = [x for x in rows if x['k'] <= 4000][-1]
        bf, bp = C.best_row(rows, kf), C.best_row(rows, kp)
        out.append({'image': r['image'], 'label': r['label'], 'D': D, 'nails': r['cfg']['nails'],
                    'stopped_at': rows[-1]['k'],
                    'dL2m@2000': C.at_lines(rows, 2000, kf), 'dLprop@2000': C.at_lines(rows, 2000, kp),
                    'dL2m@4000': C.at_lines(rows, 4000, kf), 'dLprop@4000': C.at_lines(rows, 4000, kp),
                    'ms2m@4000': C.at_lines(rows, 4000, 'ms_ssim'), 'msprop@4000': C.at_lines(rows, 4000, mp),
                    'best_dL2m': bf[kf], 'best_k_2m': bf['k'], 'best_dLprop': bp[kp], 'best_k_prop': bp['k'],
                    'thread_m@4000': r4['thread_m'], 'thread_m@best': bp['thread_m'],
                    'max_wraps@best': bp['max_wraps'], 'build_h@best': bp['build_h'],
                    'min_spacing_mm': r4['min_nail_spacing_mm']})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default=','.join(C.EXPLORE))
    ap.add_argument('--sets', default='n240')
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    images = C.testset.NAMES if a.images == 'all' else a.images.split(',')
    sets = a.sets.split(',')
    cf = configs(sets)
    out = C.outdir('eA4_board_size')
    name = '_'.join(sets) + ('_all11' if a.images == 'all' else '')
    jobs = [(im, c) for c in sorted(cf, key=lambda c: -c['D']) for im in images]
    t0 = time.perf_counter()
    res = C.run_jobs(C.run_config, jobs, a.workers)
    print(f'{len(jobs)} jobs in {time.perf_counter() - t0:.0f}s')
    C.save_runs(res, out, name)
    summ = summarise(res)
    C.write_csv(summ, os.path.join(out, f'{name}_summary.csv'))
    labels = [c['label'] for c in cf]
    md = C.mean_table(summ, labels, [('dL2m@2000', '{:.2f}'), ('dLprop@2000', '{:.2f}'),
                                      ('dL2m@4000', '{:.2f}'), ('dLprop@4000', '{:.2f}'),
                                      ('ms2m@4000', '{:.3f}'), ('msprop@4000', '{:.3f}'),
                                      ('best_dL2m', '{:.2f}'), ('best_k_2m', '{:.0f}'),
                                      ('best_dLprop', '{:.2f}'), ('best_k_prop', '{:.0f}'),
                                      ('stopped_at', '{:.0f}'), ('thread_m@best', '{:.0f}'),
                                      ('max_wraps@best', '{:.0f}'), ('min_spacing_mm', '{:.1f}')])
    open(os.path.join(out, f'{name}_summary.md'), 'w').write(md + '\n')
    print(md)
    show = images if len(images) <= 4 else ['astronaut', 'cat', 'horse', 'logo']
    C.config_grids(res, show, labels, out, name, key='best')


if __name__ == '__main__':
    main()
