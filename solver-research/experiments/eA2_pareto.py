"""eA2 -- likeness vs build effort across thread widths (no new solves: reads
the eA1 curves).

* mean dL vs lines per width (and the app's solver), at 1, 2 and 4 m;
* the effort frontier: best width for each line budget;
* lines (hours at 3.5 s/line) each width needs to match the app's 4000-line
  result on the same image, and to beat it by 10 % and 20 %.

    python experiments/eA2_pareto.py [--src eA1_thread_width]

Writes results/eA2_pareto/: frontier.csv, reach.csv, summary.md, *.png.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import eA_common as C  # noqa: E402

import numpy as np  # noqa: E402

GRID = (500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6000, 7000,
        8000, 9000, 10000, 12000)
PLOT_WIDTHS = (0.1, 0.2, 0.3, 0.45, 0.8)
RAMP = ('#84b9f3', '#338ced', '#2370cd', '#1757ac', '#0e3d7e')   # validated ordinal ramp
GREY = '#666666'


def load(src):
    res = json.load(open(os.path.join(C.RESULTS, src, 'curves.json')))
    by = {}
    for r in res:
        by[(r['image'], r['width'])] = r['rows']
    images = sorted({r['image'] for r in res}, key=C.testset.NAMES.index)
    widths = sorted({r['width'] for r in res if r['width'] != 'baseline'})
    return by, images, widths


def curve_at(rows, k, key):
    v = C.at_lines(rows, k, key)
    if v is None:          # between two checkpoints: interpolate
        lo = [r for r in rows if r['k'] < k][-1]
        hi = [r for r in rows if r['k'] > k][0]
        v = lo[key] + (hi[key] - lo[key]) * (k - lo['k']) / (hi['k'] - lo['k'])
    return v


def mean_curves(by, images, widths, key):
    out = {}
    for w in ['baseline'] + widths:
        ks = [k for k in GRID if w != 'baseline' or k <= 4000]
        out[w] = (ks, [np.mean([curve_at(by[(im, w)], k, key) for im in images]) for k in ks])
    return out


def _hours_axis(ax):
    from matplotlib.ticker import FixedLocator, NullLocator
    sec = ax.secondary_xaxis('top', functions=(lambda x: x * C.metrics.SEC_PER_LINE / 3600,
                                               lambda h: h * 3600 / C.metrics.SEC_PER_LINE))
    sec.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8]))
    sec.xaxis.set_minor_locator(NullLocator())
    sec.set_xticklabels(['0.5', '1', '2', '4', '8'])
    sec.set_xlabel('build hours (3.5 s per line)', color='#666666')
    sec.tick_params(colors='#666666')


def _log_x(ax, ticks):
    from matplotlib.ticker import FixedLocator, NullLocator
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f'{t:g}' for t in ticks])


def plot_curves(mc, out_png, title, ylabel='mean dL_rmse (L*), lower is better'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=110)
    for w, col in zip(PLOT_WIDTHS, RAMP):
        if w not in mc:
            continue
        ks, v = mc[w]
        ax.plot(ks, v, color=col, lw=2, solid_capstyle='round')
        # label each curve where it first gets within 0.3 of its final value
        i = next(j for j in range(len(v)) if v[j] <= v[-1] + 0.3)
        ax.plot([ks[i]], [v[i]], 'o', color=col, ms=5, mec='white', mew=1.5)
        ax.annotate(f'{w:g} mm', (ks[i], v[i]), xytext=(0, -14), textcoords='offset points',
                    ha='center', va='top', fontsize=9, color='#191919')
    ks, v = mc['baseline']
    ax.plot(ks, v, color=GREY, lw=2)
    ax.annotate('app solver, 0.2 mm', (ks[-1], v[-1]), xytext=(6, 4), textcoords='offset points',
                va='bottom', fontsize=9, color='#191919')
    _log_x(ax, [500, 1000, 2000, 4000, 8000, 12000])
    _hours_axis(ax)
    ax.set_xlabel('lines')
    ax.set_ylabel(ylabel)
    ax.set_ylim(8, max(max(v) for _, v in mc.values()) + 1)
    ax.set_xlim(450, 13000)
    ax.grid(True, color='#e6e6e6', lw=1)
    ax.spines['right'].set_visible(False)
    ax.set_title(title, fontsize=11, loc='left', pad=34)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def plot_best(by, images, widths, out_png):
    """Best dL over the curve vs width (left) and lines at that best (right)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=110)
    cols = {'@1m': '#84b9f3', '': '#2370cd', '@4m': '#0e3d7e'}
    lo, hi = 99, 0
    for suf, lab in (('@1m', '1 m'), ('', '2 m'), ('@4m', '4 m')):
        key = 'dL_rmse' + suf
        v = [np.mean([C.best_row(by[(im, w)], key)[key] for im in images]) for w in widths]
        lo, hi = min(lo, min(v)), max(hi, max(v))
        a1.plot(widths, v, color=cols[suf], lw=2, marker='o', ms=5, mec='white', mew=1.2)
        a1.annotate(f'viewed at {lab}', (widths[-1], v[-1]), xytext=(6, 0), textcoords='offset points',
                    va='center', fontsize=9)
    _log_x(a1, widths)
    a1.set_xlim(widths[0] * 0.9, widths[-1] * 2.0)
    a1.set_ylim(np.floor(lo) - 1, np.ceil(hi) + 1)
    a1.set_xlabel('thread width (mm)')
    a1.set_ylabel('mean best dL_rmse over the curve (lower is better)')
    a1.grid(True, color='#e6e6e6', lw=1)
    a1.set_title('Best achievable likeness, any line count', fontsize=11, loc='left')
    k = [np.mean([C.best_row(by[(im, w)])['k'] for im in images]) for w in widths]
    ref = k[widths.index(0.2)] * 0.2 if 0.2 in widths else k[0] * widths[0]
    a2.plot(widths, [ref / w for w in widths], color=GREY, lw=1)
    a2.plot(widths, k, color='#2370cd', lw=2, marker='o', ms=5, mec='white', mew=1.2)
    a2.annotate(f'grey: {ref:.0f} / width', (widths[1], ref / widths[1]), xytext=(10, 6),
                textcoords='offset points', fontsize=9)
    _log_x(a2, widths)
    a2.set_yscale('log')
    a2.yaxis.set_major_locator(FixedLocator([1000, 2000, 4000, 8000]))
    a2.yaxis.set_minor_locator(NullLocator())
    a2.set_yticklabels(['1000', '2000', '4000', '8000'])
    a2.set_xlabel('thread width (mm)')
    a2.set_ylabel('mean lines at the best dL (2 m)')
    a2.grid(True, color='#e6e6e6', lw=1)
    a2.set_title('Lines needed to reach that best', fontsize=11, loc='left')
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='eA1_thread_width')
    a = ap.parse_args()
    by, images, widths = load(a.src)
    out = C.outdir('eA2_pareto')
    md = [f'Source: results/{a.src}/curves.json, {len(images)} images: {", ".join(images)}\n']

    # 1. mean curves at three distances
    mcs = {}
    for suf, dist in (('', '2 m'), ('@1m', '1 m'), ('@4m', '4 m')):
        mc = mean_curves(by, images, widths, 'dL_rmse' + suf)
        mcs[suf] = mc
        tag = {'': '2m', '@1m': '1m', '@4m': '4m'}[suf]
        plot_curves(mc, os.path.join(out, f'curves_{tag}.png'),
                    f'Likeness vs lines by thread width, 600 mm board, 240 nails, viewed at {dist}')
    plot_best(by, images, widths, os.path.join(out, 'best_vs_width.png'))

    # 2. frontier table (mean dL at each budget per width; per-image oracle)
    front = []
    hdr = '| lines | hours | ' + ' | '.join(f'{w:g} mm' for w in widths) + ' | app | best width (mean) | per-image oracle |'
    md += ['## Mean dL_rmse at 2 m vs line budget', '', hdr, '|---' * (len(widths) + 5) + '|']
    for k in GRID:
        vals = {w: mcs[''][w][1][mcs[''][w][0].index(k)] for w in widths}
        app = mcs['']['baseline'][1][mcs['']['baseline'][0].index(k)] if k <= 4000 else None
        bw = min(vals, key=vals.get)
        oracle = np.mean([min(curve_at(by[(im, w)], k, 'dL_rmse') for w in widths) for im in images])
        front.append({'lines': k, 'hours': k * 3.5 / 3600, **{f'w{w:g}': vals[w] for w in widths},
                      'app': app, 'best_width': bw, 'best_mean_dL': vals[bw], 'oracle_dL': oracle})
        md.append(f'| {k} | {k * 3.5 / 3600:.1f} | ' + ' | '.join(
            (f'**{vals[w]:.2f}**' if w == bw else f'{vals[w]:.2f}') for w in widths) +
            f" | {'' if app is None else f'{app:.2f}'} | {bw:g} | {oracle:.2f} |")
    C.write_csv(front, os.path.join(out, 'frontier.csv'))
    # same at 1 m and 4 m: best width per budget only
    for suf, dist in (('@1m', '1 m'), ('@4m', '4 m')):
        md += ['', f'Best width per budget viewed at {dist} (mean dL):', '',
               '| lines | ' + ' | '.join(f'{w:g} mm' for w in widths) + ' | app |',
               '|---' * (len(widths) + 2) + '|']
        for k in (1000, 2000, 3000, 4000, 6000, 8000):
            vals = {w: mcs[suf][w][1][mcs[suf][w][0].index(k)] for w in widths}
            app = mcs[suf]['baseline'][1][mcs[suf]['baseline'][0].index(k)] if k <= 4000 else None
            bw = min(vals, key=vals.get)
            md.append(f'| {k} | ' + ' | '.join((f'**{vals[w]:.2f}**' if w == bw else f'{vals[w]:.2f}')
                                               for w in widths) + f" | {'' if app is None else f'{app:.2f}'} |")

    # 3. lines to match / beat the app's 4000-line result, per image and width
    reach = []
    for frac in (1.0, 0.9):
        title = 'match' if frac == 1.0 else 'beat by 10 %'
        md += ['', f"## Lines each width needs to {title} the app's 4000-line result on the same image", '',
               "'-' = never reached on that image (the width's best is worse). Hours at 3.5 s/line.", '',
               '| image | app dL | ' + ' | '.join(f'{w:g} mm' for w in widths) + ' |',
               '|---' * (len(widths) + 2) + '|']
        cols = {w: [] for w in widths}
        for im in images:
            lev = frac * C.at_lines(by[(im, 'baseline')], 4000)
            cells = []
            for w in widths:
                l = C.lines_to_reach(by[(im, w)], lev)
                reach.append({'image': im, 'width': w, 'level_frac': frac, 'level': lev, 'lines': l})
                cols[w].append(np.inf if l is None else l)
                cells.append('-' if l is None else f'{l:.0f}')
            md.append(f'| {im} | {lev:.2f} | ' + ' | '.join(cells) + ' |')
        md.append('| reached | | ' + ' | '.join(f'{np.isfinite(cols[w]).sum()}/{len(images)}' for w in widths) + ' |')
        md.append('| median lines | | ' + ' | '.join(
            (f'{np.median(cols[w]):.0f}' if np.isfinite(np.median(cols[w])) else '-') for w in widths) + ' |')
        md.append('| median hours | | ' + ' | '.join(
            (f'{np.median(cols[w]) * 3.5 / 3600:.2f}' if np.isfinite(np.median(cols[w])) else '-')
            for w in widths) + ' |')
    C.write_csv(reach, os.path.join(out, 'reach.csv'))
    open(os.path.join(out, 'summary.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
