"""eA6 -- can a tool recommend thread width and line count from a cheap solve?

Observation from eA1: for a given image and board, the line count at which
the physical greedy stops (no chord helps any more) times the thread width
is nearly constant -- an image's "ink" K = width x lines (mm-lines). The dL
minimum sits at or just before that stop.

Rule tested here: run the greedy once at low resolution (100 px) with a
reference thread (0.45 mm), read K = 0.45 x stop; for a line budget B use
    width = K / min(B, L_CAP)   (the thread that just saturates in B lines;
                                 past L_CAP lines at 240 nails thinner thread
                                 stops paying, eA1),
    lines = what the greedy uses (it stops near min(B, L_CAP)).

Parts:
  A  K = width x stop and width x best-lines across the eA1 widths (spread);
  B  cheap predictors of K: 100 px solve (time) and an image-only formula;
  C  validation: solve every image at the recommended width for budgets
     1000..4000 lines and compare with 0.2 mm at the same budget, with the
     best of the eA1 widths at that budget (oracle) and with the app.

    python experiments/eA6_recommend.py --images all

Writes results/eA6_recommend/: ink.csv, validate.csv, plan.json, summary.md.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import eA_common as C  # noqa: E402

import numpy as np  # noqa: E402

W_REF = 0.45
PILOT_PX = 100
BUDGETS = (1000, 2000, 3000, 4000, 6000)
L_CAP = 4000
STOCK = (0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)   # widths a tool might offer


def pilot_K(image, diameter_mm=600.0, nails=240, w_ref=W_REF, size=PILOT_PX):
    t0 = time.perf_counter()
    phys = C.physics.Physical(thread_mm=w_ref, diameter_mm=diameter_mm)
    path, _ = C.solve(image, phys, nails=nails, size=size, min_gap=max(1, round(8 * nails / 240)))
    return w_ref * (len(path) - 1), time.perf_counter() - t0


def image_ink(image, cap=3.0, size=250):
    """Image-only estimate: integral of the optical density -ln T* the target
    needs (T* = fraction of board left bare, clipped at exp(-cap)), in
    board-area units, inside the circle."""
    phys = C.physics.Physical()
    t = C.physics.srgb_to_linear(C.testset.frame(image, size))
    rho = phys.thread_refl
    T = ((t - rho) / (1 - rho)).clip(np.exp(-cap), 1)
    m = C.physics.board_mask(size, 1.0)
    return float((-np.log(T))[m].mean())


def recommend(K, budget, stock=STOCK, cap=L_CAP):
    w_cont = K / min(budget, cap)
    w_snap = min(stock, key=lambda s: abs(np.log(s / w_cont)))
    return w_cont, w_snap


def part_ab(images, src):
    curves = json.load(open(os.path.join(C.RESULTS, src, 'curves.json')))
    by = {(r['image'], r['width']): r['rows'] for r in curves}
    widths = sorted({r['width'] for r in curves if r['width'] != 'baseline'})
    rows = []
    for im in images:
        ks = {w: w * by[(im, w)][-1]['k'] for w in widths}
        kb = {w: w * C.best_row(by[(im, w)])['k'] for w in widths}
        Kp, tp = pilot_K(im)
        ink = image_ink(im)
        rows.append({'image': im, 'K_pilot': Kp, 'pilot_s': tp, 'ink': ink,
                     **{f'Kstop_{w:g}': ks[w] for w in widths}, **{f'Kbest_{w:g}': kb[w] for w in widths}})
        print(im, f'K_pilot={Kp:.0f} ({tp:.2f}s) ink={ink:.3f}',
              ' '.join(f'{w:g}:{ks[w]:.0f}/{kb[w]:.0f}' for w in widths), flush=True)
    return rows, widths


def val_job(image, width, budget):
    phys = C.physics.Physical(thread_mm=width)
    path, info = C.solve(image, phys, lines=budget)
    rows, snaps = C.eval_curve(path, 240, phys, image, checkpoints=(), snap_lines=(), keep_best=False,
                               distances=C.DISTANCES)
    r = rows[-1]
    return {'image': image, 'width': width, 'budget': budget, 'lines': r['k'],
            'dL': r['dL_rmse'], 'dL_1m': r['dL_rmse@1m'], 'dL_4m': r['dL_rmse@4m'],
            'ms': r['ms_ssim'], 'thread_m': r['thread_m'], 'max_wraps': r['max_wraps'],
            'wrap_stack_mm': r['max_wraps'] * width, 'build_h': r['build_h']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default=','.join(C.EXPLORE))
    ap.add_argument('--src', default='eA1_thread_width')
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    images = C.testset.NAMES if a.images == 'all' else a.images.split(',')
    out = C.outdir('eA6_recommend')
    md = []

    # A + B
    ink_rows, widths = part_ab(images, a.src)
    C.write_csv(ink_rows, os.path.join(out, 'ink.csv'))
    mid = [w for w in widths if 0.15 <= w <= 0.6]
    md += ['## A. Ink constant K = width x lines', '',
           f'K_stop = width x (lines where the greedy stops); K_best = width x (lines at the best dL). '
           f'Spread over widths {", ".join(f"{w:g}" for w in mid)} mm; pilot = {PILOT_PX} px solve at '
           f'{W_REF} mm.', '',
           '| image | K_stop median | K_stop spread (max/min) | K_best median | K_best spread | K_pilot | pilot err vs K_stop | pilot s | image ink |',
           '|---|---|---|---|---|---|---|---|---|']
    errs = []
    for r in ink_rows:
        ks = [r[f'Kstop_{w:g}'] for w in mid]
        kb = [r[f'Kbest_{w:g}'] for w in mid]
        e = r['K_pilot'] / np.median(ks) - 1
        errs.append(e)
        md.append(f"| {r['image']} | {np.median(ks):.0f} | {max(ks) / min(ks):.2f} | {np.median(kb):.0f} | "
                  f"{max(kb) / min(kb):.2f} | {r['K_pilot']:.0f} | {e:+.1%} | {r['pilot_s']:.2f} | {r['ink']:.3f} |")
    ink = np.array([r['ink'] for r in ink_rows])
    kst = np.array([np.median([r[f'Kstop_{w:g}'] for w in mid]) for r in ink_rows])
    cc = np.corrcoef(ink, kst)[0, 1]
    slope = float(np.sum(ink * kst) / np.sum(ink * ink))
    loo = []
    for i in range(len(ink)):
        m = np.arange(len(ink)) != i
        s = np.sum(ink[m] * kst[m]) / np.sum(ink[m] ** 2)
        loo.append(s * ink[i] / kst[i] - 1)
    md += ['', f'Pilot vs K_stop: mean |error| {np.mean(np.abs(errs)):.1%}, max {np.max(np.abs(errs)):.1%}.',
           f'Image-only formula K ~ {slope:.0f} x ink: correlation {cc:.3f}, leave-one-out mean |error| '
           f'{np.mean(np.abs(loo)):.1%}, max {np.max(np.abs(loo)):.1%}.', '']

    # C: validation solves at the recommended width; fixed widths come from
    # the eA1 curves (the k-line prefix of one greedy path is the k-line solve)
    curves = json.load(open(os.path.join(C.RESULTS, a.src, 'curves.json')))
    cb = {(r['image'], r['width']): r['rows'] for r in curves}

    def fixed(im, w, B):
        rows = cb[(im, w)]
        g = lambda k: C.at_lines(rows, B, k)
        return {'dL': g('dL_rmse'), 'dL_1m': g('dL_rmse@1m'), 'dL_4m': g('dL_rmse@4m'), 'ms': g('ms_ssim')}

    Kp = {r['image']: r['K_pilot'] for r in ink_rows}
    jobs, plan = [], []
    for im in images:
        for B in BUDGETS:
            wc, ws = recommend(Kp[im], B)
            wc = round(float(np.clip(wc, 0.08, 1.2)), 4)
            plan.append({'image': im, 'budget': B, 'w_rec': wc, 'w_stock': ws})
            jobs.append((im, wc, B))
    jobs = list(dict.fromkeys(jobs))
    t0 = time.perf_counter()
    res = C.run_jobs(val_job, jobs, a.workers)
    print(f'{len(jobs)} validation solves in {time.perf_counter() - t0:.0f}s')
    C.write_csv(res, os.path.join(out, 'validate.csv'))
    by = {(r['image'], r['width'], r['budget']): r for r in res}
    md += ['## C. Recommended width vs fixed widths at each line budget', '',
           f'rec = width K_pilot / min(budget, {L_CAP}) (solved and scored, all {len(images)} images); '
           'fixed widths and oracle (best of the eA1 widths per image at that budget) from the eA1 curves. '
           'dL at 2 m unless marked.', '',
           '| budget | hours | mean rec width | dL rec | dL 0.2 mm | dL 0.3 mm | dL oracle | dL@1m rec | dL@1m 0.2 | '
           'dL@1m 0.3 | MS-SSIM rec | MS-SSIM 0.2 | MS-SSIM 0.3 | lines used (rec) | max wraps (rec) | '
           'wrap stack mm (rec) | rec beats 0.2 | rec within 0.5 of oracle |',
           '|---' * 18 + '|']
    app = np.mean([C.at_lines(cb[(im, 'baseline')], 4000) for im in images])
    app1 = np.mean([C.at_lines(cb[(im, 'baseline')], 4000, 'dL_rmse@1m') for im in images])
    appm = np.mean([C.at_lines(cb[(im, 'baseline')], 4000, 'ms_ssim') for im in images])
    M = lambda xs, k: np.mean([x[k] for x in xs])
    for B in BUDGETS:
        P = [p for p in plan if p['budget'] == B]
        rec = [by[(p['image'], p['w_rec'], B)] for p in P]
        f2 = [fixed(p['image'], 0.2, B) for p in P]
        f3 = [fixed(p['image'], 0.3, B) for p in P]
        ora = [min(C.at_lines(cb[(p['image'], w)], B) for w in widths) for p in P]
        md.append(f"| {B} | {B * 3.5 / 3600:.1f} | {np.mean([p['w_rec'] for p in P]):.2f} | "
                  f"{M(rec, 'dL'):.2f} | {M(f2, 'dL'):.2f} | {M(f3, 'dL'):.2f} | {np.mean(ora):.2f} | "
                  f"{M(rec, 'dL_1m'):.2f} | {M(f2, 'dL_1m'):.2f} | {M(f3, 'dL_1m'):.2f} | "
                  f"{M(rec, 'ms'):.3f} | {M(f2, 'ms'):.3f} | {M(f3, 'ms'):.3f} | {M(rec, 'lines'):.0f} | "
                  f"{M(rec, 'max_wraps'):.0f} | {M(rec, 'wrap_stack_mm'):.1f} | "
                  f"{sum(r['dL'] < f['dL'] for r, f in zip(rec, f2))}/{len(P)} | "
                  f"{sum(r['dL'] <= o + 0.5 for r, o in zip(rec, ora))}/{len(P)} |")
    md += ['', f'App solver at 4000 lines (3.9 h), 0.2 mm: mean dL {app:.2f} (2 m), {app1:.2f} (1 m), '
           f'MS-SSIM {appm:.3f}.', '',
           '### Per image: recommended width -> dL (2 m); in brackets 0.2 mm at the same budget', '',
           '| image | K_pilot | ' + ' | '.join(f'{B} lines' for B in BUDGETS) + ' | app 4000 |',
           '|---' * (len(BUDGETS) + 3) + '|']
    for im in images:
        cells = []
        for B in BUDGETS:
            p = [q for q in plan if q['image'] == im and q['budget'] == B][0]
            r = by[(im, p['w_rec'], B)]
            cells.append(f"{p['w_rec']:.2f} mm -> {r['dL']:.2f} ({fixed(im, 0.2, B)['dL']:.2f})")
        cells.append(f"{C.at_lines(cb[(im, 'baseline')], 4000):.2f}")
        md.append(f'| {im} | {Kp[im]:.0f} | ' + ' | '.join(cells) + ' |')
    C.dump(plan, os.path.join(out, 'plan.json'))
    open(os.path.join(out, 'summary.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
