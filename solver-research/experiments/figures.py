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
        ends = {}
        for m in ('app', 'classic', 'two-tone', 'auto'):
            xs = [1000, 2000, 3000, 4000]
            ys = [np.mean([at_most(r['curve'], x, key) for r in rows if r['method'] == m]) for x in xs]
            ax.plot(xs, ys, color=COLOURS[m], lw=2, marker='o', ms=6, solid_capstyle='round')
            ends[m] = ys[-1]
        # end labels, spread apart where lines converge, joined by thin leaders
        lo, hi = ax.get_ylim()
        gap = 0.06 * (hi - lo)
        order = sorted(ends, key=ends.get)
        pos = {}
        for m in order:
            y = ends[m]
            prev = [pos[k] for k in pos]
            while any(abs(y - p) < gap for p in prev):
                y += gap / 4
            pos[m] = y
        for m in order:
            ax.annotate(LABELS[m], (4000, ends[m]), xytext=(4250, pos[m]), textcoords='data',
                        va='center', fontsize=8, color=INK,
                        arrowprops=dict(arrowstyle='-', color=INK2, lw=0.6, shrinkA=0, shrinkB=4))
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
    fig.text(0.01, 0.01, 'Board: W white, B black, Gnn grey of linear reflectance 0.nn. '
             'Threads bottom to top: k black, w white, g grey. Source: results/e05/tones_sweep.json',
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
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


def final_tables(rows, out):
    """Markdown tables for E07: per image, means, distances, curves, costs."""
    M = ['app', 'classic', 'two-tone', 'two-tone-wk', 'light-two-tone', 'white-two-tone',
         'auto', 'auto120']
    R = {(r['image'], r['method']): r for r in rows}
    imgs = list(dict.fromkeys(r['image'] for r in rows if not r.get('held_out')))
    held = list(dict.fromkeys(r['image'] for r in rows if r.get('held_out')))
    L = ['## dL at 2 m per image (lower is better)', '',
         '| image | ' + ' | '.join(M) + ' | auto chose |', '|---' * (len(M) + 2) + '|']
    for i in imgs + held:
        L.append(f'| {i}{" (held out)" if i in held else ""} | '
                 + ' | '.join(f"{R[(i, m)]['dL_2m']:.2f}" for m in M) + f" | {R[(i, 'auto')]['setup']} |")
    def mean(m, k, ims=imgs):
        return np.mean([R[(i, m)][k] for i in ims])
    L += ['', '## Means over the 11 test images', '',
          '| method | dL 1 m | dL 2 m | dL 4 m | MS-SSIM 2 m | dL 2 m, at most 1000 / 2000 / 3000 lines | lines | thread m | build h | solve s |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for m in M:
        c = [np.mean([at_most(R[(i, m)]['curve'], x, 'dL_2m') for i in imgs]) for x in (1000, 2000, 3000)]
        L.append(f"| {m} | {mean(m, 'dL_1m'):.2f} | {mean(m, 'dL_2m'):.2f} | {mean(m, 'dL_4m'):.2f} | "
                 f"{mean(m, 'ms_ssim_2m'):.3f} | {c[0]:.1f} / {c[1]:.1f} / {c[2]:.1f} | {mean(m, 'lines'):.0f} | "
                 f"{mean(m, 'thread_m'):.0f} | {mean(m, 'build_h'):.1f} | {mean(m, 'solve_s'):.1f} |")
    base = {i: R[(i, 'app')]['dL_2m'] for i in imgs}
    L += ['', '## Against the app (dL at 2 m, 11 images)', '',
          '| method | mean change | images better | images worse |', '|---|---|---|---|']
    for m in M[1:]:
        d = [R[(i, m)]['dL_2m'] - base[i] for i in imgs]
        L.append(f'| {m} | {np.mean(d):+.2f} ({100 * np.mean(d) / np.mean(list(base.values())):+.1f} %) '
                 f'| {sum(x < 0 for x in d)} | {sum(x > 0 for x in d)} |')
    # auto (choice by predicted dL) over each subset of the presets: what
    # leaving a preset out costs (D12)
    P = M[1:6]
    L += ['', '## Auto choice over subsets of the presets (by predicted dL)', '',
          '| presets left out | dL 2 m | MS-SSIM 2 m | held-out dL |', '|---|---|---|---|']
    for out_ in ([], ['two-tone'], ['two-tone-wk'], ['light-two-tone'], ['white-two-tone'], ['classic']):
        S = [m for m in P if m not in out_]
        pick = {i: min(S, key=lambda m: R[(i, m)]['predicted_dL']) for i in imgs + held}
        hd = '' if not held else f"{np.mean([R[(i, pick[i])]['dL_2m'] for i in held]):.2f}"
        L.append(f"| {', '.join(out_) or '(none)'} | {np.mean([R[(i, pick[i])]['dL_2m'] for i in imgs]):.2f} | "
                 f"{np.mean([R[(i, pick[i])]['ms_ssim_2m'] for i in imgs]):.3f} | {hd} |")
    with open(out, 'w') as f:
        f.write('\n'.join(L) + '\n')


def main():
    os.makedirs(OUT, exist_ok=True)
    f7 = os.path.join(ROOT, 'e07', 'final.json')
    if os.path.exists(f7):
        rows = json.load(open(f7))
        curves([r for r in rows if not r.get('held_out')], os.path.join(OUT, 'curves.png'))
        final_tables(rows, os.path.join(ROOT, 'e07', 'tables.md'))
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
