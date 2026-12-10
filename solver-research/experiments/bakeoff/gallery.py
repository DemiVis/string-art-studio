"""Picture gallery: every approach's saved result rendered the same way.

Each entry names a result folder under results/bakeoff/ and how its
paths were saved; the paths are re-rendered with the physical simulation
(occlusion at 0.1 mm, eye model at 2 m) so every tile is comparable.

    python gallery.py [image,...] [--entries a,b,...] [--out NAME] [--crop]
        (from experiments/bakeoff/)

Writes results/bakeoff/gallery/<NAME>_<image>.jpg (one row per image) and
<NAME>.jpg (all rows). --crop adds a 1 m centre crop under each tile.
"""
import argparse
import os
import sys
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import OUT, SETUPS, layers, physics, solver, testset  # noqa: E402

# label -> (result folder, file pattern, setup or callable(image) -> setup)
REC = dict(thread_mm=0.30, nails=360, jitter=0.25)
ENTRIES = {
    'app': ('app', 'classic_4000_{}.npz', 'classic', 'the app today (4000 lines)'),
    'greedy': ('greedy', 'classic_4000_{}.npz', 'classic', 'physical greedy, black on white'),
    'greedy_stop': ('greedy_stop', 'classic_4000_{}.npz', 'classic', '+ real-piece stop'),
    'A': ('A_pgreedy', 'classic_4000_{}.npz', 'classic', 'A: perceptual greedy'),
    'B': ('B_sa_desc', 'classic_4000_{}.npz', 'classic', 'B: annealing'),
    'C': ('C_beam4', 'classic_4000_{}.npz', 'classic', 'C: beam search'),
    'D': ('D_corr', 'classic_4000_{}.npz', 'classic', 'D: corrected relaxation'),
    'D_fix': ('D_fix', 'classic_4000_{}.npz', 'classic', 'D: relax-and-fix'),
    'X_classic': ('X_percloop', 'classic_4000_{}.npz', 'classic', 'E solver, black on white'),
    'tt_greedy': ('greedy', 'two-tone_4000_{}.npz', 'two-tone', 'two-tone, greedy'),
    'tt_E': ('E_twotone', 'two-tone_4000_{}.npz', 'two-tone', 'two-tone, E solver'),
    'rec_greedy': ('X_final', 'greedy_stop_{}.npz', 'rec', 'recommended build, greedy+stop'),
    'rec_E': ('X_final', 'percloop_{}.npz', 'rec', 'recommended build, E solver'),
    'api': ('../x_api_final', '{}.npz', 'api', 'standard build, sart defaults'),
}


def _rec_setup(name):
    """The set-up X_final chose for this image (from its rows)."""
    import json
    rows = json.load(open(os.path.join(OUT, 'X_final', 'rows.json')))
    key = next(r['setup'] for r in rows if r['image'] == name)
    return replace(solver.PRESETS[key], **REC)


def _api_setup(name):
    """The set-up experiments/x_api_final.py chose for this image."""
    import json
    rows = json.load(open(os.path.join(OUT, '..', 'x_api_final', 'rows.json')))
    key = next(r['setup'] for r in rows if r['image'] == name)
    return replace(solver.PRESETS[key], **REC)


def render(paths, setup, distance_mm=2000.0, crop=False):
    phys = setup.physical()
    lin = layers.simulate(paths, setup.nails, [[t] for t in setup.threads], [setup.board], phys,
                          offset=setup.offset, angles=setup.angles())
    v = layers.view(lin, phys, distance_mm, board=[setup.board])[..., 0]
    c = None
    if crop:
        c = layers.view(lin, phys, 1000.0, board=[setup.board])[..., 0]
        n = c.shape[0]
        c = c[int(n * 0.35):int(n * 0.65), int(n * 0.35):int(n * 0.65)]
    return v, c


def target_view(name, setup):
    phys = setup.physical()
    t = testset.frame(name, phys.eval_px)[..., None].copy()
    n = t.shape[0]
    c = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n]
    t[(xx - c) ** 2 + (yy - c) ** 2 > c * c] = 1.0
    return layers.view(physics.srgb_to_linear(t), phys, board=[1.0])[..., 0]


def _tile(a, px, lines):
    t = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((px, px), Image.LANCZOS)
    g = Image.new('L', (px, px + 13 * len(lines)), 255)
    g.paste(t, (0, 13 * len(lines)))
    d = ImageDraw.Draw(g)
    for i, s in enumerate(lines):
        d.text((2, 13 * i), s, fill=0)
    return g


def row(name, entries, px=260, crop=False):
    from common import score
    tiles = [_tile(target_view(name, SETUPS['classic']), px, [name, 'photo at 2 m'])]
    for e in entries:
        folder, pat, sk, label = ENTRIES[e]
        f = os.path.join(OUT, folder, pat.format(name))
        if not os.path.exists(f):
            continue
        z = np.load(f)
        paths = [z[k].astype(np.int64) for k in z.files]
        setup = _rec_setup(name) if sk == 'rec' else _api_setup(name) if sk == 'api' else SETUPS[sk]
        v, c = render(paths, setup, crop=crop)
        s = score(paths, setup, name)
        lines = [label[:40], f"dL {s['dL_2m']:.2f} | {sum(len(p) - 1 for p in paths)} lines"]
        t = _tile(v, px, lines)
        if crop:
            cc = _tile(c, px, ['1 m, centre'])
            both = Image.new('L', (px, t.height + cc.height), 255)
            both.paste(t, (0, 0))
            both.paste(cc, (0, t.height))
            t = both
        tiles.append(t)
        print(f'{name:10s} {e:12s} dL {s["dL_2m"]:.2f}', flush=True)
    h = max(t.height for t in tiles)
    g = Image.new('L', (px * len(tiles), h), 255)
    for i, t in enumerate(tiles):
        g.paste(t, (i * px, 0))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='?', default='lincoln,cat,cameraman,bust,horse,eagle')
    ap.add_argument('--entries', default=','.join(ENTRIES))
    ap.add_argument('--out', default='all')
    ap.add_argument('--crop', action='store_true')
    ap.add_argument('--px', type=int, default=260)
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, 'gallery'), exist_ok=True)
    rows = []
    for name in a.images.split(','):
        r = row(name, a.entries.split(','), a.px, a.crop)
        r.save(os.path.join(OUT, 'gallery', f'{a.out}_{name}.jpg'), quality=88)
        rows.append(r)
    W = max(r.width for r in rows)
    g = Image.new('L', (W, sum(r.height for r in rows)), 255)
    y = 0
    for r in rows:
        g.paste(r, (0, y))
        y += r.height
    g.save(os.path.join(OUT, 'gallery', f'{a.out}.jpg'), quality=85)


if __name__ == '__main__':
    main()
