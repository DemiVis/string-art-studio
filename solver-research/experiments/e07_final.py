"""E07 -- final comparison on the shared test set, through the clean API
(sart/solver.py) against the verified app port.

  app             the app's worker, default settings (sart/baseline.py)
  classic         recommended solver, black thread on a white board
  two-tone        black + white thread on a mid-grey board (0.20)
  two-tone-wk     the same, white thread under black
  light-two-tone  black + white on a light-grey board (0.50)
  white-two-tone  black + white on a white board
  auto            the set-up above with the lowest *predicted* dL (the
                  solver's own model error; no physical scoring), i.e.
                  solver.choose_setup at the 250 px working grid
  auto120         the same choice made on a 120 px grid (~4x cheaper),
                  then the winner's 250 px solve

All: 240 nails, 600 mm board, 0.2 mm thread, at most 4000 lines; scored by
the physical simulation at 1, 2 and 4 m; curves at 1000..4000 lines are
prefixes of the same solve (the app's sequence is a single path, so its
prefixes are valid too). The held-out portrait (testset.HELD_OUT) is run
too and flagged `held_out` in the rows.

    python experiments/e07_final.py [image,...] [--jobs N]
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import baseline, layers, metrics, physics, solver, testset  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'e07')
LINES = 4000
POINTS = (1000, 2000, 3000)
DISTANCES = (1000.0, 2000.0, 4000.0)


def _score(paths, setup, tev):
    """Simulate once, view at every distance."""
    phys = setup.physical()
    thr = [[t] for t in setup.threads]
    lin = layers.simulate(paths, setup.nails, thr, [setup.board], phys, offset=setup.offset)
    t = tev[..., None].copy()
    n = t.shape[0]
    c = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n]
    t[(xx - c) ** 2 + (yy - c) ** 2 > c * c] = physics.linear_to_srgb(np.array([setup.board]))
    mask = physics.board_mask(n)
    out, views = {}, {}
    for d in DISTANCES:
        vt = layers.view(physics.srgb_to_linear(t), phys, d, board=[setup.board])[..., 0]
        vr = layers.view(lin, phys, d, board=[setup.board])[..., 0]
        tag = f'{d / 1000:g}m'
        out[f'dL_{tag}'] = float(np.sqrt(np.mean(((vr - vt)[mask] * 100) ** 2)))
        out[f'ms_ssim_{tag}'] = metrics.likeness(vr, vt, mask, phys.eval_mm)['ms_ssim']
        views[tag] = (vr, vt)
    out.update(metrics.cost(list(paths), setup.nails, setup.diameter_mm, offset=setup.offset))
    return out, views


def run_image(name):
    img = testset.load(name)
    tev = testset.frame(name, 1000)
    rows, tiles = [], []
    # the app: its target is 8-bit luma at 500 px, circle-masked
    t500 = (np.round(testset.frame(name, 500) * 255) / 255).astype(np.float32)
    r = baseline.solve(t500, baseline.BaselineConfig(lines=LINES))
    app_setup = solver.Setup(name='app')
    plans = {'app': (app_setup, [r.path], np.zeros(len(r.path) - 1, np.int64), r.solve_s, None)}
    for key, setup in solver.PRESETS.items():
        p = solver.solve(img, setup, LINES, engine='model', stop=False)
        plans[key] = (p.setup, p.paths, p.order, p.solve_s, p)
    # auto = choose_setup over the presets, i.e. the lowest predicted dL
    ranked = sorted((float(v[4].curve()[-1]), k) for k, v in plans.items() if v[4] is not None)
    ranked120 = sorted((d, next(k for k, s in solver.PRESETS.items() if s.name == p.setup.name), p.solve_s)
                       for d, p in solver.choose_setup(img, solver.PRESETS, LINES, working_px=120))
    for key, (setup, paths, order, solve_s, plan) in plans.items():
        row = {'image': name, 'held_out': name in testset.HELD_OUT, 'method': key,
               'setup': setup.name, 'solve_s': solve_s,
               'lines_per_layer': [len(p) - 1 for p in paths]}
        if plan is not None:
            row['predicted_dL'] = float(plan.curve()[-1])
        ev, views = _score(paths, setup, tev)
        row.update(ev)
        row['curve'] = []
        for m in POINTS:
            if m < len(order):
                e2, _ = _score(layers.prefix(paths, order, m), setup, tev)
                row['curve'].append({'lines': m, **{k: e2[k] for k in e2 if k.startswith(('dL', 'ms'))}})
        row['curve'].append({'lines': ev['lines'], **{k: ev[k] for k in ev if k.startswith(('dL', 'ms'))}})
        rows.append(row)
        vr, vt = views['2m']
        if not tiles:
            tiles.append((vt, f'{name}: photo as seen at 2 m'))
        tiles.append((vr, f"{key} ({setup.name}) dL {ev['dL_2m']:.1f} | {ev['lines']} lines"))
        print(f"{name:10s} {key:9s} dL2m={ev['dL_2m']:6.2f} "
              f"ms={ev['ms_ssim_2m']:.3f} lines={row['lines_per_layer']} {solve_s:5.1f}s", flush=True)
    best = ranked[0][1]
    auto = dict(next(r for r in rows if r['method'] == best), method='auto',
                ranking=[(k, d) for d, k in ranked],
                solve_s=sum(plans[k][3] for _, k in ranked))
    rows.append(auto)
    best120 = ranked120[0][1]
    rows.append(dict(next(r for r in rows if r['method'] == best120), method='auto120',
                     ranking=[(k, d) for d, k, _ in ranked120],
                     solve_s=sum(t for _, _, t in ranked120) + plans[best120][3]))
    print(f"{name:10s} auto -> {best}  dL2m={auto['dL_2m']:6.2f}; auto120 -> {best120}", flush=True)
    px = 300
    g = Image.new('L', (px * len(tiles), px + 16), 255)
    for i, (im, lab) in enumerate(tiles):
        t = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((px, px), Image.LANCZOS)
        g.paste(t, (i * px, 16))
        ImageDraw.Draw(g).text((i * px + 3, 2), lab, fill=0)
    g.save(os.path.join(OUT, f'{name}.png'))
    json.dump(rows, open(os.path.join(OUT, f'{name}.json'), 'w'), indent=1)
    return rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    jobs = int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else 1
    names = args[0].split(',') if args and not args[0].isdigit() else testset.NAMES + list(testset.HELD_OUT)
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(jobs) as ex:
        allrows = [r for rows in ex.map(run_image, names) for r in rows]
    json.dump(allrows, open(os.path.join(OUT, 'final.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
