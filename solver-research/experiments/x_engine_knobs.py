"""The eye engine's settings: what do speed and memory cost in likeness?

Standard build (3000 lines of 0.3 mm thread, 360 nails jittered +-0.25),
each image on the set-up X_final chose for it, eye engine with the
real-piece stop. One setting changed at a time:

  default      the bake-off's settings: gradient every 4 chords (float64 FFTs),
               real piece at 0.1 mm, 250 px grid
  grad1/grad16 gradient refreshed every chord / every 16 chords
  hires015     real piece at 0.15 mm (memory / 2.25)
  px200        200 px working grid
  modelstate   eye-blurred gain on the model's own coverage (no hi-res
               read-back; the stop still renders the real piece)
  greedy       the model engine + real-piece stop (reference)
  fast4/fast1  float32 gradient (Perceptual.terms(fast=True)), every 4 / every
               chord; fast1 became sart's default after this study

    python experiments/x_engine_knobs.py [image,...] [--variants a,b] [--jobs 2]

Writes results/engine/knobs.json (dL, MS-SSIM, solve time, peak memory)
and knobs.md (means). Peak memory is ru_maxrss of a fresh process per run
(max_tasks_per_child=1), chord cache included. The default image list
includes the held-out portrait (lincoln), so the choice of default made
from this study saw it; the headline held-out number comes from
x_api_final.py.
"""
import argparse
import json
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'bakeoff'))
from common import OUT, score, solver, testset  # noqa: E402
from sart import closedloop, layers  # noqa: E402

BUILD = dict(thread_mm=0.30, nails=360, jitter=0.25)
LINES = 3000
BAKEOFF = dict(grad_every=4, fast_grad=False)      # the settings 'default' measured
VARIANTS = {
    'default': dict(BAKEOFF),
    'grad1': dict(BAKEOFF, grad_every=1),
    'grad16': dict(BAKEOFF, grad_every=16),
    'hires015': dict(BAKEOFF, hires_mm=0.15),
    'px200': dict(BAKEOFF, working_px=200),
    'modelstate': dict(BAKEOFF, state='model'),
    'greedy': dict(engine='model'),
    'fast4': dict(grad_every=4, fast_grad=True),
    'fast1': dict(grad_every=1, fast_grad=True),      # sart's defaults since this study
}


class ModelSeen(closedloop.Seen):
    """The engine's state from the model's own coverage instead of the real
    piece; the real piece is still drawn, and read in full at checkpoints."""

    def add(self, k, a, b):
        lp = self.lp
        self.rp.add(k, a, b)
        e = closedloop.edge_id(int(a), int(b), lp.nails)
        _model_apply(e, k, lp.off, lp.idx, lp.cov, self.Tw, lp.threads, lp.board, self.R)

    def dL(self):
        return self.eye.dL(self.rp.reflectance())


def _model_apply(e, k, off, idx, cov, Tw, threads, board, R):
    for p in range(off[e], off[e + 1]):
        q = idx[p]
        R[q] -= layers._slope(Tw, q, k, threads, board) * Tw[k, q] * cov[p]
        Tw[k, q] *= 1.0 - cov[p]


_model_apply = closedloop.nb.njit(cache=True)(_model_apply)


def run(job):
    name, var = job
    kw = dict(VARIANTS[var])
    rows = json.load(open(os.path.join(OUT, 'X_final', 'rows.json')))
    key = next(r['setup'] for r in rows if r['image'] == name and r['method'] == 'percloop')
    setup = replace(solver.PRESETS[key], working_px=kw.pop('working_px', 250), **BUILD)
    img = testset.load(name)
    t0 = time.perf_counter()
    if kw.pop('engine', 'eye') == 'model':
        plan = solver.solve(img, setup, LINES, engine='model')
        paths = plan.paths
    else:
        if kw.pop('state', 'real') == 'model':
            closedloop.Seen, orig = ModelSeen, closedloop.Seen
            try:
                r = closedloop.solve(solver._problem(img, setup), LINES, **kw)
            finally:
                closedloop.Seen = orig
        else:
            r = closedloop.solve(solver._problem(img, setup), LINES, **kw)
        paths = layers.prefix(r.paths, r.order, r.best)
    solve_s = time.perf_counter() - t0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    sc = score([np.asarray(p, np.int64) for p in paths], replace(setup, working_px=250), name)
    row = {'image': name, 'variant': var, 'setup': key, 'solve_s': solve_s, 'peak_mb': peak_mb,
           'held_out': name in testset.HELD_OUT, **sc}
    print(f"{name:10s} {var:11s} dL {sc['dL_2m']:6.2f} ms {sc['ms_ssim_2m']:.3f} lines {sc['lines']:5d} "
          f"{solve_s:6.1f} s {peak_mb:6.0f} MB", flush=True)
    return row


def table(rows):
    """Markdown table of the mean over the images every variant has."""
    imgs = sorted(set.intersection(*[{r['image'] for r in rows if r['variant'] == v}
                                     for v in {r['variant'] for r in rows}]))
    ref = {r['image']: r for r in rows if r['variant'] == 'default'}
    out = [f"Mean over {', '.join(imgs)} (standard build, 3000 lines). 'default' is the bake-off's "
           "setting; 'fast1' is sart's default since. Solve times were measured under different "
           "machine loads; back to back on an idle machine (cat): default 28.7 s, fast4 18.2 s, "
           "fast1 34.3 s, grad1 68.6 s.", '',
           '| variant | dL 2 m | dL 1 m | MS-SSIM | solve s | peak MB | better than default |',
           '|---|---|---|---|---|---|---|']
    for v in VARIANTS:
        rr = [r for r in rows if r['variant'] == v and r['image'] in imgs]
        if not rr:
            continue
        m = lambda k: np.mean([r[k] for r in rr])
        better = sum(r['dL_2m'] < ref[r['image']]['dL_2m'] - 1e-9 for r in rr if r['image'] in ref)
        out.append(f"| {v} | {m('dL_2m'):.2f} | {m('dL_1m'):.2f} | {m('ms_ssim_2m'):.3f} | {m('solve_s'):.0f} | "
                   f"{m('peak_mb'):.0f} | {better}/{len(rr)} |")
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='?', default='astronaut,cat,horse,coins,lincoln')
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    jobs = [(i, v) for v in a.variants.split(',') for i in a.images.split(',')]
    f = os.path.join(HERE, '..', 'results', 'engine', 'knobs.json')
    old = json.load(open(f)) if os.path.exists(f) else []
    with ProcessPoolExecutor(a.jobs, max_tasks_per_child=1) as ex:
        rows = list(ex.map(run, jobs))
    done = {(r['image'], r['variant']) for r in rows}
    allrows = [r for r in old if (r['image'], r['variant']) not in done] + rows
    json.dump(allrows, open(f, 'w'), indent=1)
    open(f.replace('.json', '.md'), 'w').write(table(allrows))


if __name__ == '__main__':
    main()
