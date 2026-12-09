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


def plot_curves(mc, out_png, title, ylabel='mean dL_rmse (L*), lower is better'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=110)
    for w, col in zip(PLOT_WIDTHS, RAMP):
        if w not in mc:
            continue
        ks, v = mc[w]
        ax.plot(ks, v, color=col, lw=2, solid_capstyle='round')
        ax.annotate(f'{w} mm', (ks[-1], v[-1]), xytext=(4, 0), textcoords='offset points',
                    va='center', fontsize=9, color='#191919')
    ks, v = mc['baseline']
    ax.plot(ks, v, color=GREY, lw=2)
    ax.annotate('app solver\n(0.2 mm)', (ks[-1], v[-1]), xytext=(4, 6), textcoords='offset points',
                va='bottom', fontsize=9, color='#191919')
    ax.set_xscale('log')
    ax.set_xticks([500, 1000, 2000, 4000, 8000, 12000])
    ax.set_xticklabels(['500', '1000', '2000', '4000', '8000', '12000'])
    sec = ax.secondary_xaxis('top', functions=(lambda x: x * C.metrics.SEC_PER_LINE / 3600,
                                               lambda h: h * 3600 / C.metrics.SEC_PER_LINE))
    sec.set_xlabel('build hours (3.5 s per line)', color='#666666')
    sec.tick_params(colors='#666666')
    ax.set_xlabel('lines')
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.set_xlim(450, 20000)
    ax.grid(True, color='#e6e6e6', lw=1)
    for s in ('right',):
        ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=11, loc='left')
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def plot_best(by, images, widths, out_png):
    """Best dL over the curve vs width (left) and lines at that best (right)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=110)
    cols = {'@1m': '#84b9f3', '': '#2370cd', '@4m': '#0e3d7e'}
    for suf, lab in (('@1m', '1 m'), ('', '2 m'), ('@4m', '4 m')):
        key = 'dL_rmse' + suf
        v = [np.mean([C.best_row(by[(im, w)], key)[key] for im in images]) for w in widths]
        a1.plot(widths, v, color=cols[suf], lw=2, marker='o', ms=5)
        a1.annotate(f'viewed at {lab}', (widths[-1], v[-1]), xytext=(4, 0), textcoords='offset points',
                    va='center', fontsize=9)
    a1.set_xscale('log')
    a1.set_xticks(widths)
    a1.set_xticklabels([f'{w:g}' for w in widths])
    a1.set_xlim(widths[0] * 0.9, widths[-1] * 1.9)
    a1.set_xlabel('thread width (mm)')
    a1.set_ylabel('mean best dL_rmse over the curve')
    a1.set_ylim(bottom=0)
    a1.grid(True, color='#e6e6e6', lw=1)
    a1.set_title('Best achievable likeness', fontsize=11, loc='left')
    k = [np.mean([C.best_row(by[(im, w)])['k'] for im in images]) for w in widths]
    a2.plot(widths, k, color='#2370cd', lw=2, marker='o', ms=5)
    ref = k[widths.index(0.2)] * 0.2 if 0.2 in widths else k[0] * widths[0]
    a2.plot(widths, [ref / w for w in widths], color=GREY, lw=1)
    a2.annotate('lines = const / width', (widths[-1], ref / widths[-1]), xytext=(-10, -14),
                textcoords='offset points', fontsize=9, ha='right')
    a2.set_xscale('log')
    a2.set_yscale('log')
    a2.set_xticks(widths)
    a2.set_xticklabels([f'{w:g}' for w in widths])
    a2.set_yticks([1000, 2000, 4000, 8000])
    a2.set_yticklabels(['1000', '2000', '4000', '8000'])
    a2.set_xlabel('thread width (mm)')
    a2.set_ylabel('mean lines at the best dL (2 m)')
    a2.grid(True, color='#e6e6e6', lw=1)
    a2.set_title('Lines needed', fontsize=11, loc='left')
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
    md += ['## Mean dL_rmse at 2 m vs line budget', '', hdr, '|---' * (len(widths) + 6) + '|']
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
    md += ['', '## Lines needed to match the app (4000 lines, 0.2 mm) on the same image', '',
           'Mean over images that reach the level (count in brackets); hours at 3.5 s/line.', '',
           '| width | match app: lines | hours | app -10 %: lines | app -20 %: lines |',
           '|---|---|---|---|---|']
    for w in widths:
        cells = []
        for frac in (1.0, 0.9, 0.8):
            ls = []
            for im in images:
                lev = frac * C.at_lines(by[(im, 'baseline')], 4000)
                l = C.lines_to_reach(by[(im, w)], lev)
                reach.append({'image': im, 'width': w, 'level_frac': frac, 'level': lev, 'lines': l})
                if l is not None:
                    ls.append(l)
            cells.append((np.mean(ls) if ls else None, len(ls)))
        (m1, n1), (m2, n2), (m3, n3) = cells
        f = lambda m, n: '-' if m is None else f'{m:.0f} ({n}/{len(images)})'
        md.append(f'| {w:g} | {f(m1, n1)} | {"-" if m1 is None else f"{m1 * 3.5 / 3600:.2f}"} | '
                  f'{f(m2, n2)} | {f(m3, n3)} |')
    C.write_csv(reach, os.path.join(out, 'reach.csv'))
    open(os.path.join(out, 'summary.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
