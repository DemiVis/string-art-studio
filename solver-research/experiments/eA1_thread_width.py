"""eA1 -- thread width x line count on the default board (600 mm, 240 nails).

For each image and thread width, ONE physical path-greedy solve with a large
budget (it stops when no chord helps); every prefix in eA_common.CHECKPOINTS
is scored at 1, 2 and 4 m. The app's solver at app defaults (4000 lines,
0.2 mm thread physics) is scored alongside as the reference.

    python experiments/eA1_thread_width.py --images all          # all 11 images, 7 widths
    python experiments/eA1_thread_width.py --grids-only          # redraw pictures from paths.npz

Writes results/eA1_thread_width[_<tag>]/: curves.json, summary.{csv,md}, paths.npz,
grid_{L4000,best}_{2m,2m_centre,1m_centre}.png.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import eA_common as C  # noqa: E402

import numpy as np  # noqa: E402

WIDTHS = (0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.8)
FIXED = (1000, 2000, 3000, 4000, 6000)


def job(image, width):
    t0 = time.perf_counter()
    if width == 'baseline':
        phys = C.physics.Physical()
        path = C.baseline_path(image)
        info = {'solve': 'app baseline, alpha 0.10, 4000 lines'}
    else:
        phys = C.physics.Physical(thread_mm=width)
        path, info = C.solve(image, phys)
    rows, snaps = C.eval_curve(path, 240, phys, image, snap_lines=(), keep_best=False)
    info['wall_s'] = time.perf_counter() - t0
    print(f'{image:10s} w={width} stop={len(path) - 1:6d} best dL={min(r["dL_rmse"] for r in rows):6.2f} '
          f'{info["wall_s"]:5.0f}s', flush=True)
    return {'image': image, 'width': width, 'info': info, 'rows': rows, 'snaps': snaps,
            'path': path}


def summarise(res, images, widths):
    out = []
    for r in res:
        rows = r['rows']
        b = C.best_row(rows)
        s = {'image': r['image'], 'width': r['width'], 'stopped_at': rows[-1]['k']}
        for k in FIXED:
            s[f'dL@{k}'] = C.at_lines(rows, k)
        s['dL@4000_1m'] = C.at_lines(rows, 4000, 'dL_rmse@1m')
        s['dL@4000_4m'] = C.at_lines(rows, 4000, 'dL_rmse@4m')
        s['ms@4000'] = C.at_lines(rows, 4000, 'ms_ssim')
        s.update({'best_dL': b['dL_rmse'], 'best_k': b['k'], 'best_ms': b['ms_ssim'],
                  'best_dL_1m': C.best_row(rows, 'dL_rmse@1m')['dL_rmse@1m'],
                  'best_dL_4m': C.best_row(rows, 'dL_rmse@4m')['dL_rmse@4m'],
                  'best_thread_m': b['thread_m'], 'best_max_wraps': b['max_wraps'],
                  'best_build_h': b['build_h']})
        # thread at 4000 lines (or at the stop)
        r4 = [x for x in rows if x['k'] <= 4000][-1]
        s.update({'thread_m@4000': r4['thread_m'], 'max_wraps@4000': r4['max_wraps'],
                  'wrap_stack_mm@4000': r4['max_wraps'] * (0.2 if r['width'] == 'baseline' else r['width'])})
        out.append(s)
    return out


def means(summ, widths, images):
    lines = ['| width | n | dL@1000 | dL@2000 | dL@3000 | dL@4000 | dL@6000 | dL@4000 1m | dL@4000 4m '
             '| MS-SSIM@4000 | best dL | lines at best | stops at | thread m@4000 | max wraps@4000 |',
             '|---' * 16 + '|']
    for w in ['baseline'] + list(widths):
        rs = [s for s in summ if s['width'] == w and s['image'] in images]
        if not rs:
            continue
        f = lambda k, fmt='{:.2f}': fmt.format(np.mean([s[k] for s in rs])) if all(s[k] is not None for s in rs) else '-'
        lines.append(f"| {w} | {len(rs)} | {f('dL@1000')} | {f('dL@2000')} | {f('dL@3000')} | {f('dL@4000')} | "
                     f"{f('dL@6000')} | {f('dL@4000_1m')} | {f('dL@4000_4m')} | {f('ms@4000', '{:.3f}')} | "
                     f"{f('best_dL')} | {f('best_k', '{:.0f}')} | {f('stopped_at', '{:.0f}')} | "
                     f"{f('thread_m@4000', '{:.0f}')} | {f('max_wraps@4000', '{:.0f}')} |")
    return '\n'.join(lines)


GRID_IMAGES = ('astronaut', 'cat', 'coins', 'horse', 'fog')
CROP_IMAGES = ('astronaut', 'cat', 'coins')


def _grid_job(image, width, path, k):
    phys = C.physics.Physical(thread_mm=0.2 if width == 'baseline' else width)
    return C.snap_from_path(path[:k + 1], 240, phys, image)


def grids(out, widths, workers=2, px=240):
    """Pictures from the saved paths: each width at 4000 lines (or its stop)
    and at its best dL, seen at 2 m (whole board) and 1 m (centre 180 mm)."""
    import json
    curves = {(r['image'], r['width']): r['rows'] for r in json.load(open(os.path.join(out, 'curves.json')))}
    paths = np.load(os.path.join(out, 'paths.npz'))
    cols = ['baseline'] + list(widths)
    for key in (4000, 'best'):
        jobs = []
        for im in GRID_IMAGES:
            for w in cols:
                rows = curves[(im, w)]
                k = min(4000, rows[-1]['k']) if key == 4000 else C.best_row(rows)['k']
                jobs.append((im, w, paths[f'{im}_{w}'].astype(np.int64), k))
        snaps = C.run_jobs(_grid_job, jobs, workers)
        by = {(j[0], j[1]): s for j, s in zip(jobs, snaps)}
        rf, rc, r2 = [], [], []
        for im in GRID_IMAGES:
            ts = C.target_snap(im, C.physics.Physical())
            tv2 = C.physics.target_view(C.testset.frame(im, 1000), C.physics.Physical())
            a = [C.tile(ts['full'], px, f'{im} target', 'photo seen at 2 m')]
            b = [C.tile(ts['crop1m'], px, f'{im} target', 'photo seen at 1 m')]
            c = [C.tile(C._u8(tv2[350:650, 350:650]), 300, f'{im} target', 'photo seen at 2 m')]
            for w in cols:
                sn = by[(im, w)]
                name = 'app solver 0.2mm' if w == 'baseline' else f'{w} mm'
                a.append(C.tile(sn['full'], px, f"{name} L{sn['k']}", f"dL {sn['dL']:.1f} (2 m)"))
                b.append(C.tile(sn['crop1m'], px, f"{name} L{sn['k']}", f"dL {sn['dL1m']:.1f} (1 m)"))
                c.append(C.tile(sn['crop2m'], 300, f"{name} L{sn['k']}", f"dL {sn['dL']:.1f} (2 m)"))
            rf.append(a)
            if im in CROP_IMAGES:
                rc.append(b)
                r2.append(c)
        tag = 'L4000' if key == 4000 else 'best'
        C.grid(rf, px, os.path.join(out, f'grid_{tag}_2m.png'))
        C.grid(rc, px, os.path.join(out, f'grid_{tag}_1m_centre.png'))
        C.grid(r2, 300, os.path.join(out, f'grid_{tag}_2m_centre.png'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default=','.join(C.EXPLORE))
    ap.add_argument('--widths', default=','.join(map(str, WIDTHS)))
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--tag', default='')
    ap.add_argument('--grids-only', action='store_true', help='redraw pictures from saved paths')
    a = ap.parse_args()
    images = C.testset.NAMES if a.images == 'all' else a.images.split(',')
    widths = [float(w) for w in a.widths.split(',')]
    out = C.outdir('eA1_thread_width' + (f'_{a.tag}' if a.tag else ''))
    if a.grids_only:
        grids(out, widths, a.workers)
        return
    jobs = [(im, 'baseline') for im in images] + [(im, w) for w in sorted(widths, key=lambda w: w)
                                                    for im in images]
    t0 = time.perf_counter()
    res = C.run_jobs(job, jobs, a.workers)
    print(f'{len(jobs)} jobs in {time.perf_counter() - t0:.0f}s')
    C.dump([{k: r[k] for k in ('image', 'width', 'info', 'rows')} for r in res],
           os.path.join(out, 'curves.json'))
    summ = summarise(res, images, widths)
    C.write_csv(summ, os.path.join(out, 'summary.csv'))
    md = means(summ, widths, images)
    open(os.path.join(out, 'summary.md'), 'w').write(md + '\n')
    print(md)
    np.savez_compressed(os.path.join(out, 'paths.npz'),
                        **{f"{r['image']}_{r['width']}": r['path'].astype(np.int16) for r in res})
    if all(im in images for im in GRID_IMAGES):
        grids(out, widths, a.workers)


if __name__ == '__main__':
    main()
