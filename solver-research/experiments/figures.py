"""Report figures from saved results (no solving).

    python experiments/figures.py

Writes results/figures/: curves.png (E07: likeness vs lines), tones.png
(E05: board and thread set-ups), contact_<group>.png (E07 image grids).
Colours: the reference categorical order (validated, light mode); the app
is the de-emphasised grey reference. Every line is labelled at its end and
the same numbers are in the report's tables.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results')
OUT = os.path.join(ROOT, 'figures')
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
COLOURS = {'app': '#8a8a8a', 'classic': '#257de0', 'two-tone': '#f47230', 'auto': '#00b894'}
LABELS = {'app': 'app (today)', 'classic': 'new solver, black on white',
          'two-tone': 'new solver, two-tone', 'auto': 'new solver, auto set-up'}


def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)


def at_most(curve, m, key):
    """The value with at most m lines: the prefix at m, or the full solve if
    it stopped before m."""
    return max((p for p in curve if p['lines'] <= m), key=lambda p: p['lines'])[key]


def curves(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax, (key, title) in zip(axes, (('dL_2m', 'Perceived lightness error at 2 m (dL, lower is better)'),
                                       ('ms_ssim_2m', 'Structure at 2 m (MS-SSIM, higher is better)'))):
        _style(ax)
        for m in ('app', 'classic', 'two-tone', 'auto'):
            xs = [1000, 2000, 3000, 4000]
            ys = [np.mean([at_most(r['curve'], x, key) for r in rows if r['method'] == m]) for x in xs]
            ax.plot(xs, ys, color=COLOURS[m], lw=2, marker='o', ms=6, solid_capstyle='round')
            ax.annotate(LABELS[m], (xs[-1], ys[-1]), xytext=(8, 0), textcoords='offset points',
                        va='center', fontsize=8, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc='left')
        ax.set_xlabel('lines (all threads)', fontsize=9, color=INK2)
        ax.set_xticks([1000, 2000, 3000, 4000])
        ax.set_xlim(800, 5600)
    fig.text(0.01, 0.01, 'Mean over the 11 test images of the likeness with at most that many lines '
             '(a run that stops earlier keeps its final value). Source: results/e07/final.json',
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def tones(rows, out):
    cfgs = list(dict.fromkeys(r['config'] for r in rows))
    imgs = sorted({r['image'] for r in rows})
    mean = {c: np.mean([r['dL_rmse'] for r in rows if r['config'] == c]) for c in cfgs}
    order = sorted(cfgs, key=lambda c: mean[c])
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(cfgs) + 1.2), dpi=150)
    _style(ax)
    ax.grid(axis='y', visible=False)
    y = np.arange(len(order))
    ax.barh(y, [mean[c] for c in order], height=0.5, color=COLOURS['classic'])
    xmax = max(r['dL_rmse'] for r in rows)
    for i, c in enumerate(order):
        vals = [r['dL_rmse'] for r in rows if r['config'] == c]
        ax.scatter(vals, np.full(len(vals), i), s=10, color=INK2, zorder=3, lw=0)
        ax.text(xmax * 1.04, i, f'{mean[c]:.2f}', fontsize=8, color=INK, va='center')
    ax.set_xlim(0, xmax * 1.12)
    ax.set_yticks(y, order, fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel('dL at 2 m (bar: mean over images, dots: each image; lower is better)',
                  fontsize=9, color=INK2)
    ax.set_title(f'Board and thread set-ups, at most 4000 lines ({len(imgs)} images)',
                 fontsize=10, color=INK, loc='left')
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def contact(names, out):
    ims = [Image.open(os.path.join(ROOT, 'e07', f'{n}.png')) for n in names]
    w = max(i.width for i in ims)
    g = Image.new('L', (w, sum(i.height for i in ims)), 255)
    y = 0
    for i in ims:
        g.paste(i.convert('L'), (0, y))
        y += i.height
    g.save(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    f7 = os.path.join(ROOT, 'e07', 'final.json')
    if os.path.exists(f7):
        rows = json.load(open(f7))
        curves([r for r in rows if not r.get('held_out')], os.path.join(OUT, 'curves.png'))
        contact(['cameraman', 'cat', 'eagle', 'bust'], os.path.join(OUT, 'contact_photos.png'))
        contact(['astronaut', 'coins', 'horse', 'logo'], os.path.join(OUT, 'contact_mixed.png'))
        contact(['rings', 'flat', 'fog'], os.path.join(OUT, 'contact_tests.png'))
        if any(r.get('held_out') for r in rows):
            contact(sorted({r['image'] for r in rows if r.get('held_out')}),
                    os.path.join(OUT, 'contact_held_out.png'))
    f5 = os.path.join(ROOT, 'e05', 'tones_sweep.json')
    if os.path.exists(f5):
        tones(json.load(open(f5)), os.path.join(OUT, 'tones.png'))


if __name__ == '__main__':
    main()
