"""eA5b -- ring moire: how strong are the concentric rings a layout leaves?

With equally spaced nails every chord that skips exactly k nails is tangent
to the same circle (radius R cos(pi k / N)), so thread density piles up on a
discrete set of radii and the piece shows concentric rings (visible in the
eA5 1 m crops). dL_rmse hardly sees them. This scores them directly: the
azimuthal mean of the perceived error (piece - photo, L*) in 0.6 mm radial
bins, high-passed along the radius (minus its 5 mm Gaussian smooth), RMS
over r < 0.97 R. Only ring-shaped error survives the azimuthal average.

Reads the paths saved by eA5 (results/eA5_layout/<name>_paths.npz), scores
each result at 4000 lines (or its stop) at 1 m and 2 m.

    python experiments/eA5b_rings.py --name n240_w0.2_all11

Writes results/eA5_layout/<name>_rings.{csv,md}.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import eA_common as C  # noqa: E402

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402


def ring_rms(vr, vt, eval_mm, smooth_mm=5.0, frac=0.97):
    n = vr.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - c, yy - c)
    m = r < frac * c
    b = r[m].astype(np.int64)                     # 1-pixel (eval_mm) radial bins
    e = (vr - vt)[m] * 100
    cnt = np.bincount(b)
    prof = np.bincount(b, e) / np.maximum(cnt, 1)
    hp = prof - ndimage.gaussian_filter1d(prof, smooth_mm / eval_mm, mode='nearest')
    ok = cnt > 0
    return float(np.sqrt(np.mean(hp[ok][3:] ** 2)))   # skip the few centre bins (tiny counts)


def job(image, label, path, angles, nails, width):
    phys = C.physics.Physical(thread_mm=width)
    sim = C.physics.simulate(path, nails, phys, angles=angles)
    tev = C.testset.frame(image, phys.eval_px)
    out = {'image': image, 'label': label, 'lines': len(path) - 1}
    for d, tag in ((1000.0, '1m'), (2000.0, '2m')):
        vr = sim['view'] if d == phys.distance_mm else C.physics.view(sim['lin'], phys, d)
        vt = C.physics.target_view(tev, phys, d)
        out[f'ring_{tag}'] = ring_rms(vr, vt, phys.eval_mm)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='n240_w0.2_all11')
    ap.add_argument('--lines', type=int, default=4000)
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    d = os.path.join(C.RESULTS, 'eA5_layout')
    runs = C.json.load(open(os.path.join(d, f'{a.name}.json')))
    z = np.load(os.path.join(d, f'{a.name}_paths.npz'))
    jobs = []
    for r in runs:
        key = f"{r['image']}|{r['label']}"
        p = z['path:' + key].astype(np.int64)[:a.lines + 1]
        ang = z['angles:' + key] if 'angles:' + key in z else None
        jobs.append((r['image'], r['label'], p, ang, r['cfg'].get('nails', 240), r['cfg'].get('thread_mm', 0.2)))
    res = C.run_jobs(job, jobs, a.workers)
    C.write_csv(res, os.path.join(d, f'{a.name}_rings.csv'))
    labels = list(dict.fromkeys(r['label'] for r in res))
    images = list(dict.fromkeys(r['image'] for r in res))
    by = {(r['image'], r['label']): r for r in res}
    md = [f'Ring moire RMS (L*, azimuthal mean error high-passed at 5 mm), {a.lines} lines or the stop; '
          f'{len(images)} images.', '',
          '| layout | ring RMS 1 m | ring RMS 2 m | lower than uniform (1 m) |', '|---|---|---|---|']
    for lab in labels:
        rs = [by[(im, lab)] for im in images]
        win = sum(by[(im, lab)]['ring_1m'] < by[(im, 'uniform')]['ring_1m'] for im in images)
        md.append(f"| {lab} | {np.mean([r['ring_1m'] for r in rs]):.2f} | {np.mean([r['ring_2m'] for r in rs]):.2f} "
                  f"| {win}/{len(images)} |")
    md += ['', '| image | ' + ' | '.join(f'{l} 1 m' for l in labels) + ' |', '|---' * (len(labels) + 1) + '|']
    for im in images:
        md.append(f'| {im} | ' + ' | '.join(f"{by[(im, l)]['ring_1m']:.2f}" for l in labels) + ' |')
    open(os.path.join(d, f'{a.name}_rings.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
