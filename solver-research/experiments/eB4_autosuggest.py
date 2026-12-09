"""eB4 -- can the tool pick a helpful edit automatically with a cheap predictor?

Part 0, noise floor: the same target solved from other start nails (60, 120,
180). Differences between edits smaller than this spread are not resolvable.

Part 1, selection among edits already solved in eB1/eB3 (no new full solves):
for each image and edit family, the cheap predictor (the solver at 60 px,
4000 lines, its chords re-rendered and scored at 250 px: eB2's g60s250) ranks the
candidates; we compare the full-solve result of its choice with the
unedited default and with the best candidate in hindsight (oracle).
  framing  {z0.8, z0.9, unedited, z1.1, z1.25, z1.5, pan}  criterion: edit_dL
           (fidelity to the reframed photo; the user must accept the crop)
  tone     unedited + 13 tone edits                       criterion: orig_dL
           (likeness to the ORIGINAL photo; pre-compensation)
  region   edge fades / background edits                  criterion: keep_dL
           vs base_keep_dL (the untouched subject vs the photo)
An edit is only suggested if its predicted gain exceeds `--tau` L*.

Part 2, a finer framing search: zoom 0.75..1.6 in 0.05 steps (18 candidates,
centred), predictor picks one, which is then fully solved.

Part 3, an edit chosen without search: fade the outer 30 % of the radius to
the tone the threads will give the rim anyway. sart.suitability.assess
predicts the line count L; the analytic rim ceiling exp(-w L / (pi r))
(eB5) gives that tone. Fully solved and judged on the untouched centre.

    python experiments/eB4_autosuggest.py [--jobs 2] [--tau 0.3]

Writes results/eB_autosuggest/{noise.json, predictions.csv, selection.md,
zoom_search.csv, grid_zoom_search.jpg, grid_rim_fade.jpg}; per-sample
dumps are cached in scratch/eB/samples/autosuggest/.
"""
import os

os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
import eB3_edits as eB3  # noqa: E402
from sart import core, metrics, physics, testset  # noqa: E402
from sart import suitability as su  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results')
OUT = os.path.join(ROOT, 'eB_autosuggest')
SEARCH = su.sample_dir('autosuggest')
PHYS = physics.Physical()
E = su.Edit
PX = 60
SCORE_PX = 250

FAMILIES = {
    'framing': [E(zoom=0.8), E(zoom=0.9), E(), E(zoom=1.1), E(zoom=1.25), E(zoom=1.5),
                E(zoom=1.3, ox=0.1, oy=0.1)],
    'tone': [E()] + eB3.TONE + eB3.GT_TONE,
    'region': eB3.GT_REGION + eB3.REGION_ALL + eB3.REGION_MASKED,
}
ZOOMS = [round(0.75 + 0.05 * k, 2) for k in range(18)]


# ── part 0: noise floor ──────────────────────────────────────────────────
def _noise_job(name):
    out = {}
    tev = su.render(name, PHYS.eval_px)
    pb = core.Problem(su.render(name, su.SOLVE_PX), nails=240, size=su.SOLVE_PX, phys=PHYS)
    for s in (60, 120, 180):
        path, _ = core.greedy_path(pb, su.LINES, start=s)
        m = metrics.evaluate(path, 240, PHYS, tev)
        out[s] = {'dL_rmse': m['dL_rmse'], 'ms_ssim': m['ms_ssim']}
    print(f'noise {name:10s} ' + ' '.join(f"{v['dL_rmse']:.2f}" for v in out.values()), flush=True)
    return name, out


def noise(names, jobs):
    f = os.path.join(OUT, 'noise.json')
    if os.path.exists(f):
        return json.load(open(f))
    with ProcessPoolExecutor(jobs) as ex:
        res = dict(ex.map(_noise_job, names))
    gt = {n: eB3._sample(n, E())[0]['edit_dL'] for n in names}
    for n in names:
        v = [gt[n]] + [res[n][s]['dL_rmse'] for s in (60, 120, 180)]
        res[n]['start0'] = gt[n]
        res[n]['range'] = float(np.ptp(v))
        res[n]['sd'] = float(np.std(v, ddof=1))
    json.dump(res, open(f, 'w'), indent=1)
    return res


# ── part 1: predictions for every candidate ─────────────────────────────
def _pred_job(args):
    """Solve at PX, score at SCORE_PX (eB2's 'g60s250') against the edited
    image, the original, and the original in the keep region."""
    name, e = args
    t_e, s_e = su.render(name, PX, e), su.render(name, SCORE_PX, e)
    s_o = su.render(name, SCORE_PX, e.framing())
    others = {'orig': (s_o, None)}
    keep = su.keep_region(name, e, SCORE_PX)
    if keep is not None:
        others['keep'] = (s_o, keep)
    r, ms = su.timed(su.fast_greedy, t_e, PHYS, su.LINES, others, s_e)
    row = {'image': name, 'label': e.label(), 'p_edit': r['dL'], 'p_orig': r['orig'], 'ms': ms}
    if keep is not None:
        row['p_keep'] = r['keep']
        b = su.fast_greedy(su.render(name, PX, e.framing()), PHYS, su.LINES, {'keep': (s_o, keep)}, s_o)
        row['p_base_keep'] = b['keep']
    return row


def predictions(names, jobs):
    f = os.path.join(OUT, 'predictions.csv')
    if os.path.exists(f):
        return [{k: (v if k in ('image', 'label') else (float(v) if v else None)) for k, v in r.items()}
                for r in csv.DictReader(open(f))]
    todo = []
    for n in names:
        for fam, eds in FAMILIES.items():
            for e in eds:
                if fam == 'region' and e.bg_lift > 0 and n not in su.MASKED:
                    continue
                todo.append((n, e))
    todo = list(dict.fromkeys(todo))
    with ProcessPoolExecutor(jobs) as ex:
        rows = list(ex.map(_pred_job, todo))
    keys = ['image', 'label', 'p_edit', 'p_orig', 'p_keep', 'p_base_keep', 'ms']
    with open(f, 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})
    return rows


def selection(names, preds, tau, noise_res):
    P = {(r['image'], r['label']): r for r in preds}
    md = [f'Predictor: solver at {PX} px, 4000 lines, scored at {SCORE_PX} px. '
          f'An edit is suggested only if its predicted gain > tau = {tau} L*. '
          'Gains are full-solve dL_rmse (positive = better than unedited).\n']
    summary = {}
    for fam, eds in FAMILIES.items():
        md.append(f'\n### {fam}\n')
        md.append('| image | chosen | predicted gain | actual gain | oracle edit | oracle gain | '
                  'regret | noise sd |')
        md.append('|---|---|---|---|---|---|---|---|')
        gains, oracle_gains, regrets, hits = [], [], [], 0
        for n in names:
            cands = []
            for e in eds:
                gt, _ = eB3._sample(n, e)
                p = P.get((n, e.label()))
                if gt is None or p is None:
                    continue
                if fam == 'framing':
                    if e == E():
                        base_gt, base_p = gt['edit_dL'], p['p_edit']
                    cands.append((e, p['p_edit'], gt['edit_dL']))
                elif fam == 'tone':
                    if e == E():
                        base_gt, base_p = gt['orig_dL'], p['p_orig']
                    cands.append((e, p['p_orig'], gt['orig_dL']))
                else:
                    if 'keep_dL' not in gt:
                        continue
                    # region criterion is a gain relative to the unedited solve in the same region
                    cands.append((e, p['p_keep'] - p['p_base_keep'], gt['keep_dL'] - gt['base_keep_dL']))
            if fam == 'region':
                base_gt, base_p = 0.0, 0.0
                cands_g = [(e, -pd, -gd) for e, pd, gd in cands]     # predicted / actual gains
            else:
                cands_g = [(e, base_p - pv, base_gt - gv) for e, pv, gv in cands]
            best_p = max(cands_g, key=lambda c: c[1])
            chosen = best_p if best_p[1] > tau else (E(), 0.0, 0.0)
            oracle = max(cands_g + [(E(), 0.0, 0.0)], key=lambda c: c[2])
            gains.append(chosen[2])
            oracle_gains.append(oracle[2])
            regrets.append(oracle[2] - chosen[2])
            hits += chosen[0] == oracle[0]
            md.append(f'| {n} | {chosen[0].label() if chosen[0] != E() else "(none)"} | {chosen[1]:+.2f} | '
                      f'{chosen[2]:+.2f} | {oracle[0].label() if oracle[0] != E() else "(none)"} | '
                      f'{oracle[2]:+.2f} | {oracle[2] - chosen[2]:.2f} | {noise_res[n]["sd"]:.2f} |')
        summary[fam] = {'n_images': len(gains), 'mean_gain': float(np.mean(gains)),
                        'mean_oracle_gain': float(np.mean(oracle_gains)),
                        'mean_regret': float(np.mean(regrets)), 'oracle_hits': int(hits),
                        'n_suggested': int(sum(g != 0 for g in gains)),
                        'n_worse': int(sum(g < 0 for g in gains))}
        s = summary[fam]
        md.append(f"\nmean actual gain {s['mean_gain']:+.2f}, oracle {s['mean_oracle_gain']:+.2f}, "
                  f"regret {s['mean_regret']:.2f}; picked the oracle edit on {hits}/{len(gains)} images; "
                  f"made it worse on {s['n_worse']}.")
    return md, summary


# ── part 2: finer zoom search ───────────────────────────────────────────
def _zoom_pred(args):
    name, z = args
    r = su.fast_greedy(su.render(name, PX, E(zoom=z)), PHYS, su.LINES, None,
                       su.render(name, SCORE_PX, E(zoom=z)))
    return name, z, r['dL']


def _solve(args):
    name, e = args
    r, _ = eB3._sample(name, e)
    return r if r is not None else su.run_sample(name, e, SEARCH)


def zoom_search(names, jobs):
    f = os.path.join(OUT, 'zoom_search.csv')
    t0 = time.perf_counter()
    with ProcessPoolExecutor(jobs) as ex:
        preds = list(ex.map(_zoom_pred, [(n, z) for n in names for z in ZOOMS]))
    search_ms = (time.perf_counter() - t0) * 1000 * jobs / len(names)
    best = {}
    for n, z, p in preds:
        if n not in best or p < best[n][1]:
            best[n] = (z, p)
    todo = []
    for n in names:
        e = E(zoom=best[n][0]) if best[n][0] != 1.0 else E()
        todo.append((n, e))
    with ProcessPoolExecutor(jobs) as ex:
        sols = list(ex.map(_solve, todo))
    rows = []
    for (n, e), s in zip(todo, sols):
        base = eB3._sample(n, E())[0]
        rows.append({'image': n, 'zoom': e.zoom, 'pred_dL': best[n][1], 'dL': s['edit_dL'],
                     'base_dL': base['edit_dL'], 'gain': base['edit_dL'] - s['edit_dL'],
                     'ms': s['edit_ms'], 'base_ms': base['edit_ms']})
    with open(f, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ['\n### Finer zoom search (18 zooms 0.75..1.6, centred; chosen one fully solved)\n',
          f'Search cost ~{search_ms / 1000:.1f} s per image of single-core time (machine shared).\n',
          '| image | chosen zoom | predicted dL | full-solve dL | unedited dL | gain | MS-SSIM (unedited) |',
          '|---|---|---|---|---|---|---|']
    for r in rows:
        md.append(f"| {r['image']} | {r['zoom']:.2f} | {r['pred_dL']:.2f} | {r['dL']:.2f} | "
                  f"{r['base_dL']:.2f} | {r['gain']:+.2f} | {r['ms']:.3f} ({r['base_ms']:.3f}) |")
    md.append(f"\nmean gain {np.mean([r['gain'] for r in rows]):+.2f} L* over {len(rows)} images.")
    curves = {}
    for n, z, p in preds:
        curves.setdefault(n, []).append((z, p))
    json.dump(curves, open(os.path.join(OUT, 'zoom_curves.json'), 'w'), indent=1)
    rows_img = []
    for r in rows:
        n = r['image']
        e = E(zoom=r['zoom']) if r['zoom'] != 1.0 else E()
        _, d = eB3._sample(n, e)
        d = d or SEARCH
        rows_img.append([(eB3._tview(n, E()), f'{n}: photo'),
                         (eB3._rview(n, E()), f"unedited: dL {r['base_dL']:.1f}"),
                         (eB3._tview(n, e), f"suggested z{r['zoom']:.2f}"),
                         (Image.open(os.path.join(d, su.sample_key(n, e) + '.png')),
                          f"z{r['zoom']:.2f}: dL {r['dL']:.1f}")])
    su.grid(rows_img, px=200, out=os.path.join(OUT, 'grid_zoom_search.jpg'))
    return md


def _rim_job(name):
    a = su.assess(lambda s: su.render(name, s, E()), PHYS)
    lin = physics.lstar_to_linear(a['rim_ceiling_L'] / 100)
    ft = round(float(physics.linear_to_srgb(lin)), 2)
    e = E(vignette=0.3, fade_tone=ft)
    r = su.run_sample(name, e, SEARCH)
    if 'base_keep_dL' not in r:
        r = eB3.add_base_keep(name, e, r)
        json.dump(r, open(os.path.join(SEARCH, su.sample_key(name, e) + '.json'), 'w'), indent=1)
    return name, a, e, r


def rim_matched(names, jobs):
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(_rim_job, names))
    md = ['\n### Rim-matched edge fade, chosen analytically (no search)\n',
          'Edge fade 0.3 toward the predicted rim tone; judged on the untouched centre '
          '(keep_dL vs the unedited solve there). For comparison, the fixed grey fade v0.3_ft0.7 from eB3.\n',
          '| image | predicted lines | rim ceiling L* | fade tone (sRGB) | centre dL unedited | centre dL faded | change | '
          'v0.3_ft0.7 change | dL vs edited (unedited solve: vs photo) |',
          '|---|---|---|---|---|---|---|---|---|']
    ch, ch7 = [], []
    for n, a, e, r in res:
        r7, _ = eB3._sample(n, E(vignette=0.3, fade_tone=0.7))
        b = eB3._sample(n, E())[0]
        c = r['keep_dL'] - r['base_keep_dL']
        c7 = r7['keep_dL'] - r7['base_keep_dL']
        ch.append(c)
        ch7.append(c7)
        md.append(f"| {n} | {a['lines']} | {a['rim_ceiling_L']:.1f} | {e.fade_tone:.2f} | {r['base_keep_dL']:.2f} | "
                  f"{r['keep_dL']:.2f} | {c:+.2f} | {c7:+.2f} | {r['edit_dL']:.2f} ({b['edit_dL']:.2f}) |")
    md.append(f'\nmean centre change {np.mean(ch):+.2f} L* ({sum(c < -0.1 for c in ch)}/{len(ch)} better, '
              f'{sum(c > 0.1 for c in ch)} worse); fixed ft0.7: {np.mean(ch7):+.2f}.')
    rows = []
    for n, a, e, r in res:
        rows.append([(eB3._tview(n, E()), f'{n}: photo'),
                     (eB3._rview(n, E()), f"unedited: centre {r['base_keep_dL']:.1f}"),
                     (eB3._tview(n, e), f'{e.label()} target'),
                     (Image.open(os.path.join(SEARCH, su.sample_key(n, e) + '.png')),
                      f"centre {r['keep_dL']:.1f}")])
    su.grid(rows, px=200, out=os.path.join(OUT, 'grid_rim_fade.jpg'))
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--tau', type=float, default=0.3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    names = testset.NAMES
    nz = noise(names, a.jobs)
    md = ['## Noise floor (same target, start nails 0 / 60 / 120 / 180)\n',
          '| image | dL at starts 0, 60, 120, 180 | range | sd |', '|---|---|---|---|']
    for n in names:
        v = [nz[n]['start0']] + [nz[n][str(s)]['dL_rmse'] if str(s) in nz[n] else nz[n][s]['dL_rmse']
                                 for s in (60, 120, 180)]
        md.append(f"| {n} | {', '.join(f'{x:.2f}' for x in v)} | {nz[n]['range']:.2f} | {nz[n]['sd']:.2f} |")
    md.append(f"\nmean sd {np.mean([nz[n]['sd'] for n in names]):.2f} L*.\n")
    preds = predictions(names, a.jobs)
    md.append('## Selection among solved edits\n')
    m2, summary = selection(names, preds, a.tau, nz)
    md += m2
    md += zoom_search(names, a.jobs)
    md += rim_matched(names, a.jobs)
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    open(os.path.join(OUT, 'selection.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
