"""Solve + physically score every (image, palette, budget).
usage: NUMBA_NUM_THREADS=1 python run.py [--images a,b] [--pals p,q] [--S 150]
Writes results/bakeoff/W3_colour/{pal}_{img}.npz (paths, order) and rows.jsonl"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
import numpy as np
from PIL import Image
from skimage import color
from sart import layers, physics, geometry
import colour_set, palettes, fastjoint
from baseline3 import hex_rgb, solve3
from check3 import js3  # noqa (unused here; keeps verification importable)

OUT = os.path.join(HERE, '..', '..', '..', 'results', 'bakeoff', 'W3_colour')
SCR = '/tmp/claude-0/s/237318087229/scratchpad/w3'
os.makedirs(OUT, exist_ok=True); os.makedirs(SCR, exist_ok=True)
NAILS, BUDGETS = 240, (2000, 4000)
PHYS = physics.Physical()
_EVT = {}


def lin(h):
    return physics.srgb_to_linear(np.array(hex_rgb(h)))


def eval_target(name):
    if name not in _EVT:
        _EVT[name] = colour_set.frame(name, PHYS.eval_px)
    return _EVT[name]


def score(paths, hexes, board_hex, tag):
    ev = layers.evaluate(paths, NAILS, np.array([lin(h) for h in hexes]), lin(board_hex), PHYS, eval_target(tag[1]))
    vr, vt = ev.pop('_views')
    rgb = color.lab2rgb(np.clip(vr * 100, [0, -128, -128], [100, 127, 127]))
    Image.fromarray((rgb[::2, ::2] * 255 + 0.5).astype(np.uint8)).save(os.path.join(SCR, f'{tag[0]}_{tag[1]}_{tag[2]}.png'))
    dab = float(np.sqrt(max(ev['dE_rmse'] ** 2 - ev['dL_rmse'] ** 2, 0)))
    return dict(dE=round(ev['dE_rmse'], 3), dL=round(ev['dL_rmse'], 3), dC=round(dab, 3),
                ms_ssim=round(ev['ms_ssim'], 4), thread_m=round(ev['thread_m'], 1),
                lines=int(sum(len(p) - 1 for p in paths)), per_thread=[len(p) - 1 for p in paths])


def prefix_paths(paths, order, m):
    return layers.prefix(paths, order, m)


def emit(row):
    with open(os.path.join(OUT, 'rows.jsonl'), 'a') as f:
        f.write(json.dumps(row) + '\n')


def done_keys():
    p = os.path.join(OUT, 'rows.jsonl')
    return {(r['method'], r['image'], r['budget']) for r in map(json.loads, open(p))} if os.path.exists(p) else set()


def run_ours(img, pal, S):
    done = done_keys()
    if all((f'ours:{pal}', img, B) in done for B in BUDGETS):
        return
    if pal in palettes.FIXED:
        board, keys = palettes.FIXED[pal]
        hexes = [palettes.HEX[k] for k in keys]
    else:
        board = palettes.GREY_BOARD
        t = colour_set.frame(img, 200, hex_rgb(board))
        c = (200 - 1) / 2; yy, xx = np.mgrid[0:200, 0:200]
        extra = palettes.adaptive(t, (xx - c) ** 2 + (yy - c) ** 2 <= c * c)
        hexes = [palettes.HEX['W']] + extra + [palettes.HEX['K']]
    tgt = colour_set.frame(img, S, hex_rgb(board))
    lp = layers.LayerProblem(tgt, [lin(h) for h in hexes], lin(board), nails=NAILS, size=S, phys=PHYS)
    t0 = time.time()
    r = fastjoint.joint_greedy(lp, [max(BUDGETS)] * lp.K, max(BUDGETS))
    solve_s = time.time() - t0
    np.savez(os.path.join(OUT, f'{pal}_{img}.npz'), order=r.order, hexes=np.array(hexes), board=board,
             **{f'p{k}': p for k, p in enumerate(r.paths)})
    for B in BUDGETS:
        pp = prefix_paths(r.paths, r.order, B)
        row = dict(method=f'ours:{pal}', image=img, budget=B, board=board, hexes=hexes, solve_s=round(solve_s, 1), S=S)
        row.update(score(pp, hexes, board, (f'ours-{pal}-{B}', img, 'x')))
        emit(row); print(row, flush=True)


APP = {   # name -> (board, [(key, share)], alpha)
    'app:cmyk-white':      ('#ffffff', [('Y', 1), ('C', 1), ('M', 1), ('K', 1)], 0.10),
    'app:cmyk-white-k40':  ('#ffffff', [('Y', 1), ('C', 1), ('M', 1), ('K', 2.5)], 0.10),
    'app:cmyk-white-a25':  ('#ffffff', [('Y', 1), ('C', 1), ('M', 1), ('K', 1)], 0.25),
    'app:rgbkw-grey':      (palettes.GREY_BOARD, [('W', 1), ('R', 1), ('G', 1), ('B', 1), ('K', 1)], 0.10),
}


def run_app(img, name):
    done = done_keys()
    if all((name, img, B) in done for B in BUDGETS):
        return
    board, spec, alpha = APP[name]
    cache = geometry.ChordCache(NAILS, 500, geometry.DEFAULT_OFFSET)
    t = (np.round(colour_set.frame(img, 500, hex_rgb(board)) * 255) / 255).astype(np.float32)
    for B in BUDGETS:
        tot = sum(s for _, s in spec)
        L = [(palettes.HEX[k], int(B * s / tot), alpha, 0) for i, (k, s) in enumerate(spec)]
        paths, _, s = solve3(t, L, bg_hex=board, cache=cache)
        hexes = [h for h, *_ in L]
        keep = [(p, h) for p, h in zip(paths, hexes)]
        row = dict(method=name, image=img, budget=B, board=board, hexes=hexes, solve_s=round(s, 1))
        row.update(score([p for p, _ in keep], [h for _, h in keep], board, (f'{name.replace(":", "-")}-{B}', img, 'x')))
        np.savez(os.path.join(OUT, f'{name.replace(":", "-")}_{B}_{img}.npz'), **{f'p{k}': p for k, p in enumerate(paths)})
        emit(row); print(row, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default=','.join(colour_set.NAMES))
    ap.add_argument('--pals', default='cmyk-white,rgbkw-grey,adaptive,cmykw-grey,grey2')
    ap.add_argument('--apps', default=','.join(APP))
    ap.add_argument('--S', type=int, default=150)
    a = ap.parse_args()
    for img in a.images.split(','):
        for n in [x for x in a.apps.split(',') if x]:
            run_app(img, n)
        for p in [x for x in a.pals.split(',') if x]:
            run_ours(img, p, a.S)
