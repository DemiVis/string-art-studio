"""eB5 -- check the analytic rim floor against every solved sample.

Claim (sart.suitability.rim_floor): every chord ends on the rim, so the
annulus at radius r carries mean optical density >= w * L / (pi * r) for L
lines of width w (each chord crosses it twice, each crossing at least as
long as the annulus is wide). With random overlap the annulus can then be no
lighter than T = exp(-w L / (pi r)) -- for 4000 lines of 0.2 mm on a 600 mm
board, about L* 72 at the rim, however the solver chooses its chords.

Reads the perceived views cached by eB1/eB3/eB4 in scratch/eB/samples/ (no
solving; run those first) and plots the
mean perceived L* of each result in the outer annulus (0.90..0.97 R) against
its line count, with the analytic ceiling.

    python experiments/eB5_rim_floor.py

Writes results/eB_rim_floor/{rim.csv, rim_vs_lines.png, summary.json}.
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import physics  # noqa: E402
from sart import suitability as su  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results')
OUT = os.path.join(ROOT, 'eB_rim_floor')
DIRS = ['groundtruth', 'edits', 'autosuggest']
PHYS = physics.Physical()
R0, R1 = 0.90, 0.97


def ceiling_lstar(lines, r_frac):
    D = PHYS.thread_mm * np.asarray(lines, float) / (np.pi * r_frac * PHYS.diameter_mm / 2)
    T = np.exp(-D)
    return physics.linear_to_lstar(T * PHYS.board_refl + (1 - T) * PHYS.thread_refl) * 100


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for d in DIRS:
        for jf in sorted(glob.glob(os.path.join(su.sample_dir(d), '*.json'))):
            r = json.load(open(jf))
            v = np.asarray(Image.open(jf[:-5] + '.png'), float) / 255 * 100
            rr = su._circle_r(v.shape[0])
            ann = (rr >= R0) & (rr < R1)
            t = physics.target_view(su.render(r['image'], v.shape[0], su.edit_from(r['edit'])),
                                    su._phys_at(PHYS, v.shape[0])) * 100
            rows.append({'set': d, 'image': r['image'], 'label': r['label'], 'lines': r['lines'],
                         'rim_L_result': float(v[ann].mean()), 'rim_L_target': float(t[ann].mean()),
                         'ceiling_L': float(ceiling_lstar(r['lines'], (R0 + R1) / 2))})
    with open(os.path.join(OUT, 'rim.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    res = np.array([r['rim_L_result'] for r in rows])
    ceil = np.array([r['ceiling_L'] for r in rows])
    tgt = np.array([r['rim_L_target'] for r in rows])
    lines = np.array([r['lines'] for r in rows])
    over = res - ceil
    summary = {'n': len(rows), 'above_ceiling': int((over > 0).sum()),
               'max_above': float(over.max()), 'median_margin_below': float(np.median(-over)),
               'n_target_rim_above_ceiling': int((tgt > ceil).sum()),
               'mean_rim_error_when_target_above_ceiling': float(np.mean((tgt - res)[tgt > ceil])),
               'ceiling_at': {str(L): float(ceiling_lstar(L, (R0 + R1) / 2)) for L in (500, 1000, 2000, 3000, 4000)}}
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    xs = np.linspace(300, 4100, 200)
    ax.plot(xs, ceiling_lstar(xs, (R0 + R1) / 2), color='#191919', lw=1.5,
            label='analytic ceiling exp(-wL / (pi r))')
    ax.scatter(lines, tgt, s=12, color='#f47230', edgecolor='white', lw=0.5, label='target (photo) rim', zorder=2)
    ax.scatter(lines, res, s=14, color='#257de0', edgecolor='white', lw=0.5, label='solved piece rim', zorder=3)
    ax.set_xlabel('lines laid', fontsize=9, color='#666666')
    ax.set_ylabel('mean perceived L* at 0.90-0.97 R', fontsize=9, color='#666666')
    ax.set_title(f'Rim lightness vs line count, {len(rows)} solves', fontsize=10, color='#191919')
    ax.tick_params(labelsize=8, colors='#666666')
    for sp in ax.spines.values():
        sp.set_color('#cccccc')
    ax.grid(color='#eeeeee', lw=0.6)
    ax.legend(fontsize=8, frameon=False, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'rim_vs_lines.png'), dpi=120)


if __name__ == '__main__':
    main()
