"""eB2 -- can a cheap computation predict how well an input converts?

For every ground-truth sample of eB1 (and eB3 if present), compute predictors
of the full solve's dL_rmse, cheapest first, and time them:

  stats      image statistics of the target as seen at 2 m (125 px grid)
  rim        analytic rim floor: every chord ends on the rim, so the rim
             carries at least w*L/(pi*R) optical density for L lines
             (125 px grid; sart.suitability.rim_floor)
  radon      Radon-domain support: per pixel, the darkest chord through it
             (100 px grid; sart.suitability.radon_support)
  relax60    continuous relaxation of chord weights, 60 px, 60 iterations
  g60_1k     the real solver at 60 px, 1000 lines, scored on its own grid
  g60        ... 60 px, 4000 lines
  g60s250    the 60 px solve's chords re-rendered by the solver's model at
             250 px and scored there (keeps sharp target detail)
  api60_curve  sart.solver.solve at working_px=60: Plan.curve()[-1]
  api60s250    the same plan scored like g60s250 (suitability.score_plan)
  g120       ... 120 px, 4000 lines
  g60_phys   60 px solve scored with the full physical simulation (reference:
             separates low-resolution search error from surrogate-scoring error)

then report rank correlation (Spearman, pooled and within image) and
leave-one-image-out (LOIO) calibrated error against the ground truth.

    python experiments/eB2_predictors.py            # compute (cached) + analyse
    python experiments/eB2_predictors.py --analyse  # analyse only

Writes results/eB_predictors/{predictors.csv, summary_*.json, table_*.md, scatter_*.png,
assess_unedited.md}.
"""
import os

os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats as sst  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import metrics, physics  # noqa: E402
from sart import suitability as su  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results')
OUT = os.path.join(ROOT, 'eB_predictors')
GT_DIRS = [su.sample_dir('groundtruth'), su.sample_dir('edits')]
PHYS = physics.Physical()

STAT_KEYS = ['mean_L', 'std_L', 'p05_L', 'p50_L', 'p95_L', 'dark20', 'dark35', 'dark50',
             'dark_center', 'dark_rim', 'cover_mean', 'density_mean', 'edge', 'hf', 'entropy']
# a priori small model: overall tone, dark area, detail
SMALL = ['mean_L', 'dark35', 'edge']
SCALAR = ['rim_dL', 'radon_deficit', 'relax60', 'g60_1k', 'g60', 'g60s250', 'api60_curve', 'api60s250',
          'g120', 'g60_phys']


def _rim(name, e):
    s, ms = su.timed(su.rim_floor, su.render(name, 125, e), PHYS)
    return {**s, 'ms_rim': ms}


def _g60s250(name, e):
    t60, t250 = su.render(name, 60, e), su.render(name, 250, e)
    s, ms = su.timed(su.fast_greedy, t60, PHYS, 4000, None, t250)
    return {'g60s250': s['dL'], 'ms_g60s250': ms}


def _api60(name, e):
    """The same predictor through the solver API (sart.solver, working_px=60):
    the plan's own curve (working grid, no eye model) and its chords scored at
    250 px by suitability.score_plan."""
    from dataclasses import replace
    from sart import solver
    t60, t250 = su.render(name, 60, e), su.render(name, 250, e)
    plan, ms = su.timed(solver.solve, t60, replace(solver.Setup(), working_px=60), 4000,
                        engine='model', stop=False)
    sc, ms2 = su.timed(su.score_plan, plan, t250)
    return {'api60_curve': float(plan.curve()[-1]), 'ms_api60_curve': ms,
            'api60s250': sc, 'ms_api60s250': ms + ms2}


EXTRA = {'rim_dL': _rim, 'g60s250': _g60s250, 'api60s250': _api60}   # columns added after the first run


def predict_one(name, e: su.Edit, phys_ref=True) -> dict:
    r = {'image': name, 'label': e.label()}
    t125 = su.render(name, 125, e)
    t100 = su.render(name, 100, e)
    t60 = su.render(name, 60, e)
    t120 = su.render(name, 120, e)
    s, r['ms_stats'] = su.timed(su.image_stats, t125, PHYS)
    r.update(s)
    s, r['ms_radon'] = su.timed(su.radon_support, t100, PHYS)
    r.update(s)
    s, r['ms_relax60'] = su.timed(su.relax_estimate, t60, PHYS)
    r['relax60'] = s['dL']
    s, r['ms_g60_1k'] = su.timed(su.fast_greedy, t60, PHYS, 1000)
    r['g60_1k'] = s['dL']
    s, r['ms_g60'] = su.timed(su.fast_greedy, t60, PHYS, 4000)
    r['g60'] = s['dL']
    path60 = s['path']
    s, r['ms_g120'] = su.timed(su.fast_greedy, t120, PHYS, 4000)
    r['g120'] = s['dL']
    for fn in EXTRA.values():
        r.update(fn(name, e))
    if phys_ref:
        def _phys():
            return metrics.evaluate(path60, 240, PHYS, su.render(name, PHYS.eval_px, e))['dL_rmse']
        r['g60_phys'], ms = su.timed(_phys)
        r['ms_g60_phys'] = ms + r['ms_g60']
    return r


def _warm():
    e = su.Edit()
    predict_one('flat', e, phys_ref=False)


def _job(args):
    name, e = args
    r = predict_one(name, e)
    print(f"{name:10s} {e.label():24s} g60 {r['g60']:6.2f} g120 {r['g120']:6.2f} "
          f"relax {r['relax60']:6.2f} radon {r['radon_deficit']:6.2f} "
          f"[{r['ms_g60']:.0f} ms]", flush=True)
    return r


def _init():
    _warm()


def compute(jobs: int):
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, 'predictors.csv')
    have = {}
    if os.path.exists(f):
        for row in csv.DictReader(open(f)):
            have[(row['image'], row['label'])] = row
    gts = [g for d in GT_DIRS if os.path.isdir(d) for g in su.load_samples(d)]
    # columns added after a row was computed are filled in place
    for (im, lab), row in have.items():
        g = next((g for g in gts if g['image'] == im and g['label'] == lab), None)
        if g is None:
            continue
        for col, fn in EXTRA.items():
            if row.get(col, '') == '':
                row.update(fn(im, su.edit_from(g['edit'])))
    todo = [(g['image'], su.edit_from(g['edit'])) for g in gts
            if (g['image'], g['label']) not in have]
    todo = list(dict.fromkeys(todo))
    print(f'{len(gts)} ground-truth samples, {len(todo)} to compute', flush=True)
    rows = []
    if todo:
        if jobs == 1:
            _warm()
            rows = [_job(t) for t in todo]
        else:
            with ProcessPoolExecutor(jobs, initializer=_init) as ex:
                rows = list(ex.map(_job, todo))
    allrows = list(have.values()) + rows
    keys = list(dict.fromkeys(k for row in allrows for k in row))
    if allrows:
        with open(f, 'w', newline='') as fh:
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            for row in allrows:
                w.writerow({k: row.get(k, '') for k in keys})


# ── analysis ─────────────────────────────────────────────────────────────
def _load(gt_set):
    pred = {(r['image'], r['label']): r for r in csv.DictReader(open(os.path.join(OUT, 'predictors.csv')))}
    dirs = GT_DIRS[:1] if gt_set == 'gt' else GT_DIRS
    gts = [g for d in dirs if os.path.isdir(d) for g in su.load_samples(d)]
    rows = []
    for g in gts:
        p = pred.get((g['image'], g['label']))
        if p is None:
            continue
        row = {k: (float(v) if k not in ('image', 'label') else v) for k, v in p.items() if v != ''}
        row['y'] = g['edit_dL']
        row['y_ms'] = g['edit_ms']
        rows.append(row)
    return rows


def _loio_linear(X, y, groups, ridge=1e-6):
    """Leave-one-image-out predictions of y from columns X (with intercept)."""
    pred = np.empty_like(y)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        A = np.c_[np.ones(tr.sum()), (X[tr] - mu) / sd]
        reg = ridge * np.eye(A.shape[1])
        reg[0, 0] = 0
        w = np.linalg.solve(A.T @ A + reg, A.T @ y[tr])
        pred[te] = np.c_[np.ones(te.sum()), (X[te] - mu) / sd] @ w
    return pred


def _within_spearman(p, y, groups):
    vals = []
    for g in np.unique(groups):
        m = groups == g
        if m.sum() >= 4 and np.ptp(y[m]) > 0:
            vals.append(sst.spearmanr(p[m], y[m])[0])
    return float(np.mean(vals)), float(np.min(vals))


def analyse(gt_set='gt'):
    rows = _load(gt_set)
    y = np.array([r['y'] for r in rows])
    yms = np.array([r['y_ms'] for r in rows])
    groups = np.array([r['image'] for r in rows])
    res = []

    def add(name, p, ms, fitted_p=None, note=''):
        const = np.ptp(p) == 0
        rho = float('nan') if const else sst.spearmanr(p, y)[0]
        rho_ms = float('nan') if const else sst.spearmanr(p, yms)[0]
        wmean, wmin = (float('nan'),) * 2 if const else _within_spearman(p, y, groups)
        cal = _loio_linear(p[:, None], y, groups) if fitted_p is None else fitted_p
        err = cal - y
        res.append({'predictor': name, 'n': len(y), 'cost_ms': ms,
                    'spearman': rho, 'spearman_within_mean': wmean, 'spearman_within_min': wmin,
                    'spearman_vs_ms_ssim': rho_ms,
                    'loio_mae': float(np.abs(err).mean()), 'loio_rmse': float(np.sqrt((err ** 2).mean())),
                    'loio_max': float(np.abs(err).max()),
                    'raw_bias': float(np.mean(p - y)) if fitted_p is None else float('nan'),
                    'raw_mae': float(np.abs(p - y).mean()) if fitted_p is None else float('nan'),
                    'note': note})
        return cal

    med = lambda k: float(np.median([r[k] for r in rows]))  # noqa: E731
    cals = {}
    # trivial reference: predict each held-out image by the mean of the others
    add('constant (mean)', np.zeros_like(y), 0.0, _loio_linear(np.zeros((len(y), 1)), y, groups),
        note='no information')
    for k in STAT_KEYS:
        add(f'stat:{k}', np.array([r[k] for r in rows]), med('ms_stats'))
    Xs = np.array([[r[k] for k in SMALL] for r in rows])
    cals['stats_small'] = add('stats: ' + '+'.join(SMALL) + ' (LOIO linear)', _loio_linear(Xs, y, groups),
                              med('ms_stats'), _loio_linear(Xs, y, groups))
    Xa = np.array([[r[k] for k in STAT_KEYS] for r in rows])
    cals['stats_all'] = add('stats: all 15 (LOIO ridge)', _loio_linear(Xa, y, groups, ridge=5.0),
                            med('ms_stats'), _loio_linear(Xa, y, groups, ridge=5.0))
    for k in SCALAR:
        if k in rows[0]:
            msk = 'ms_' + {'radon_deficit': 'radon', 'rim_dL': 'rim'}.get(k, k)
            cals[k] = add(k, np.array([r[k] for r in rows]), med(msk))
    Xr = np.array([[r['rim_dL'], r['radon_deficit']] for r in rows])
    cals['analytic'] = add('analytic: rim_dL + radon_deficit (LOIO linear)', _loio_linear(Xr, y, groups),
                           med('ms_rim') + med('ms_radon'), _loio_linear(Xr, y, groups))
    Xr = np.array([[r['rim_dL'], r['radon_deficit']] + [r[k] for k in SMALL] for r in rows])
    add('analytic + small stats (LOIO linear)', _loio_linear(Xr, y, groups),
        med('ms_rim') + med('ms_radon') + med('ms_stats'), _loio_linear(Xr, y, groups))
    json.dump(res, open(os.path.join(OUT, f'summary_{gt_set}.json'), 'w'), indent=1)
    lines = [f'Ground truth: {gt_set}, n = {len(y)} samples, {len(np.unique(groups))} images. '
             f'GT dL_rmse range {y.min():.2f}..{y.max():.2f} (mean {y.mean():.2f}, sd {y.std():.2f}).', '',
             '| predictor | cost ms (median) | Spearman (pooled) | Spearman within image, mean / min | '
             'LOIO MAE | LOIO RMSE | LOIO max | raw bias | Spearman vs MS-SSIM |',
             '|---|---|---|---|---|---|---|---|---|']
    for r in res:
        lines.append(f"| {r['predictor']} | {r['cost_ms']:.0f} | {r['spearman']:+.3f} | "
                     f"{r['spearman_within_mean']:+.2f} / {r['spearman_within_min']:+.2f} | "
                     f"{r['loio_mae']:.2f} | {r['loio_rmse']:.2f} | {r['loio_max']:.2f} | "
                     + (f"{r['raw_bias']:+.2f}" if r['raw_bias'] == r['raw_bias'] else '') +
                     f" | {r['spearman_vs_ms_ssim']:+.3f} |")
    open(os.path.join(OUT, f'table_{gt_set}.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    _scatter(rows, y, groups, cals, gt_set)


def _scatter(rows, y, groups, cals, gt_set):
    """Small multiples, one per predictor: LOIO-calibrated prediction vs truth.
    Two series: unedited photos and their edited variants."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    show = [('stats_all', 'image statistics (15, ridge)'),
            ('analytic', 'analytic: rim floor + Radon support'),
            ('g60', 'solver at 60 px, scored at 60 px'),
            ('g60s250', 'solver at 60 px, scored at 250 px')]
    show = [s for s in show if s[0] in cals]
    orig = np.array([r['label'] == 'orig' for r in rows])
    fig, axs = plt.subplots(1, len(show), figsize=(3.4 * len(show), 3.7), sharex=True, sharey=True)
    hi = max(y.max(), max(cals[k].max() for k, _ in show)) + 1
    for ax, (k, title) in zip(axs, show):
        ax.plot([0, hi], [0, hi], color='#b0b0b0', lw=1, zorder=1)
        ax.scatter(y[~orig], cals[k][~orig], s=16, color='#257de0', edgecolor='white', lw=0.6,
                   zorder=2, label='edited variant')
        ax.scatter(y[orig], cals[k][orig], s=26, color='#f47230', edgecolor='white', lw=0.6,
                   zorder=3, label='unedited photo')
        rho = sst.spearmanr(cals[k], y)[0]
        mae = np.abs(cals[k] - y).mean()
        ax.set_title(f'{title}\nSpearman {rho:.2f}, LOIO MAE {mae:.2f}', fontsize=9, color='#191919')
        ax.set_xlabel('full solve dL_rmse', fontsize=8, color='#666666')
        ax.tick_params(labelsize=7, colors='#666666')
        for sp in ax.spines.values():
            sp.set_color('#cccccc')
        ax.grid(color='#eeeeee', lw=0.6)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect('equal')
    axs[0].set_ylabel('predicted dL_rmse (leave-one-image-out)', fontsize=8, color='#666666')
    axs[0].legend(fontsize=7, loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f'scatter_{gt_set}.png'), dpi=120, bbox_inches='tight', pad_inches=0.15)


def assess_table():
    """suitability.assess on the 11 unedited photos: prediction, truth, and
    where the error comes from (shares of dL^2)."""
    gt = {g['image']: g for g in su.load_samples(GT_DIRS[0]) if g['label'] == 'orig'}
    md = ['| image | predicted dL | full-solve dL | lines | rim ceiling L* | photo rim L* | '
          'rim too dark | rim too light | inside too light | inside too dark | ms |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for n in sorted(gt, key=lambda k: gt[k]['edit_dL']):
        a = su.assess(lambda s, n=n: su.render(n, s), PHYS)
        md.append(f"| {n} | {a['pred_dL']:.2f} | {gt[n]['edit_dL']:.2f} | {a['lines']} | "
                  f"{a['rim_ceiling_L']:.0f} | {a['target_rim_L']:.0f} | {a['share_rim_too_dark']:.0%} | "
                  f"{a['share_rim_too_light']:.0%} | {a['share_too_light']:.0%} | {a['share_too_dark']:.0%} | "
                  f"{a['ms']:.0f} |")
    open(os.path.join(OUT, 'assess_unedited.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--analyse', action='store_true')
    a = ap.parse_args()
    if not a.analyse:
        compute(a.jobs)
    analyse('gt')
    if any(os.path.isdir(d) for d in GT_DIRS[1:]):
        analyse('all')
    assess_table()


if __name__ == '__main__':
    main()
