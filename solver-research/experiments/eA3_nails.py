"""eA3 -- nail count and the minimum-gap guard (600 mm board, physical greedy).

Part 'nails': N in 120..720 with the min gap scaled to keep the app's
angular gap (8 of 240 nails = 12 degrees), at each thread width given.
Part 'gap': min_gap in {1, 2, 4, 8, 16, 32} at 240 nails.

    python experiments/eA3_nails.py --part gap   --images all --widths 0.2
    python experiments/eA3_nails.py --part nails --images all --widths 0.3
    python experiments/eA3_nails.py --part nails --widths 0.15,0.6 --nails 120,240,480,720 --tag widths

Writes results/eA3_nails/<part>[_<tag>]{.json,_paths.npz,_summary.csv,_summary.md,_grid*.png}.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import eA_common as C  # noqa: E402

NAILS = (120, 180, 240, 300, 360, 480, 720)
GAPS = (1, 2, 4, 8, 16, 32)


def configs(part, widths, nails, gaps):
    cf = []
    if part == 'nails':
        for w in widths:
            for n in nails:
                g = max(1, round(8 * n / 240))
                cf.append({'label': f'N{n} g{g} w{w}', 'nails': n, 'min_gap': g, 'thread_mm': w,
                           'distances': (1000.0, 2000.0)})
    else:
        for w in widths:
            for g in gaps:
                cf.append({'label': f'gap{g} w{w}', 'nails': 240, 'min_gap': g, 'thread_mm': w,
                           'distances': (1000.0, 2000.0)})
    return cf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=('nails', 'gap'), default='nails')
    ap.add_argument('--images', default=','.join(C.EXPLORE))
    ap.add_argument('--widths', default='0.2')
    ap.add_argument('--nails', default=','.join(map(str, NAILS)))
    ap.add_argument('--gaps', default=','.join(map(str, GAPS)))
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    images = C.testset.NAMES if a.images == 'all' else a.images.split(',')
    widths = [float(w) for w in a.widths.split(',')]
    cf = configs(a.part, widths, [int(n) for n in a.nails.split(',')],
                 [int(g) for g in a.gaps.split(',')])
    out = C.outdir('eA3_nails')
    name = a.part + (f'_{a.tag}' if a.tag else '')
    # big nail counts first so the two workers finish together
    jobs = [(im, c) for c in sorted(cf, key=lambda c: -c['nails']) for im in images]
    t0 = time.perf_counter()
    res = C.run_jobs(C.run_config, jobs, a.workers)
    print(f'{len(jobs)} jobs in {time.perf_counter() - t0:.0f}s')
    C.save_runs(res, out, name)
    summ = C.summarise_configs(res, fixed=(1000, 2000, 3000, 4000, 6000), extra_keys=('dL_rmse@1m',))
    C.write_csv(summ, os.path.join(out, f'{name}_summary.csv'))
    labels = [c['label'] for c in cf]
    md = C.mean_table(summ, labels, [('dL@1000', '{:.2f}'), ('dL@2000', '{:.2f}'), ('dL@4000', '{:.2f}'),
                                      ('dL@6000', '{:.2f}'), ('dL_rmse@1m@4000', '{:.2f}'),
                                      ('ms@4000', '{:.3f}'), ('best_dL', '{:.2f}'), ('best_k', '{:.0f}'),
                                      ('stopped_at', '{:.0f}'), ('thread_m@4000', '{:.0f}'),
                                      ('max_wraps@4000', '{:.0f}'), ('min_spacing_mm', '{:.1f}'),
                                      ('solve_s', '{:.1f}')])
    open(os.path.join(out, f'{name}_summary.md'), 'w').write(md + '\n')
    print(md)
    if a.part == 'nails':     # every min gap <= 8 gives the identical path: no pictures
        show = images if len(images) <= 4 else ['astronaut', 'cat', 'horse', 'logo']
        C.config_grids(res, show, labels, out, name, key=4000)


if __name__ == '__main__':
    main()
