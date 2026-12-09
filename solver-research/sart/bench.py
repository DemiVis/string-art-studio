"""Shared benchmark: run a method on the test set and score it identically.

    python -m sart.bench <method> [<method> ...] [--images a,b] [--jobs 4]

A method is a function (image_name, phys) -> dict with at least
  'path'    : nail sequence (or list of sequences, one per thread)
  'nails'   : nail count
  'solve_s' : wall-clock solve time
and optionally 'angles' (non-uniform layouts) and 'info'.

Each run stores results/bench/<method>/<image>.json (+ .npy path) and the
perceived view as a PNG, so tables and contact sheets can be rebuilt
without re-solving.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

from . import metrics, physics, testset

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results', 'bench')
PHYS = physics.Physical()
CHECKPOINTS = (500, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000)
METHODS: dict = {}


def method(name):
    def deco(fn):
        METHODS[name] = fn
        return fn
    return deco


def _registry() -> dict:
    """The registry as filled in by sart.methods. Looked up through the
    package so it works when this file runs as __main__ (python -m)."""
    import importlib
    importlib.import_module('sart.methods')
    return importlib.import_module('sart.bench').METHODS


def run_one(mname: str, image: str, phys: physics.Physical = PHYS, curve: bool = True,
            tag: str | None = None) -> dict:
    out_dir = os.path.join(ROOT, tag or mname)
    os.makedirs(out_dir, exist_ok=True)
    res = _registry()[mname](image, phys)
    paths = res['path']
    tev = testset.frame(image, phys.eval_px)
    m = metrics.evaluate(paths, res['nails'], phys, tev, angles=res.get('angles'),
                         return_views=True)
    vr = m.pop('_views')[phys.distance_mm][0]
    m.pop('_lin')
    row = {'method': tag or mname, 'image': image, 'solve_s': res['solve_s'], **m,
           'info': res.get('info', {})}
    if curve and isinstance(paths, np.ndarray) and paths.ndim == 1:
        pts = []
        for k in CHECKPOINTS:
            if k < len(paths) - 1:
                mk = metrics.evaluate(paths[:k + 1], res['nails'], phys, tev, angles=res.get('angles'))
                pts.append({'lines': k, 'dL_rmse': mk['dL_rmse'], 'ms_ssim': mk['ms_ssim']})
        pts.append({'lines': m['lines'], 'dL_rmse': m['dL_rmse'], 'ms_ssim': m['ms_ssim']})
        row['curve'] = pts
    np.save(os.path.join(out_dir, f'{image}.npy'), np.asarray(paths, dtype=object)
            if not isinstance(paths, np.ndarray) else paths, allow_pickle=True)
    if res.get('angles') is not None:
        np.save(os.path.join(out_dir, f'{image}.angles.npy'), res['angles'])
    Image.fromarray((np.clip(vr, 0, 1) * 255).astype(np.uint8)).save(
        os.path.join(out_dir, f'{image}.png'))
    json.dump(row, open(os.path.join(out_dir, f'{image}.json'), 'w'), indent=1, default=float)
    return row


def run(mname: str, images=None, jobs: int = 1, tag=None, phys=PHYS) -> list[dict]:
    images = images or testset.NAMES
    if jobs == 1:
        rows = [run_one(mname, im, phys, tag=tag) for im in images]
    else:
        with ProcessPoolExecutor(jobs) as ex:
            rows = list(ex.map(run_one, [mname] * len(images), images, [phys] * len(images),
                               [True] * len(images), [tag] * len(images)))
    return rows


def load(mname: str, images=None) -> list[dict]:
    d = os.path.join(ROOT, mname)
    images = images or testset.NAMES
    rows = []
    for im in images:
        f = os.path.join(d, f'{im}.json')
        if os.path.exists(f):
            rows.append(json.load(open(f)))
    return rows


def table(mnames, images=None, keys=('dL_rmse', 'ms_ssim', 'lines', 'thread_m', 'max_wraps', 'solve_s'),
          ref: str | None = None) -> str:
    """Markdown: per-image dL_rmse for each method, then means of `keys`."""
    images = images or testset.NAMES
    data = {m: {r['image']: r for r in load(m, images)} for m in mnames}
    lines = ['| image | ' + ' | '.join(mnames) + ' |', '|---|' + '---|' * len(mnames)]
    for im in images:
        cells = []
        for m in mnames:
            r = data[m].get(im)
            cells.append('' if r is None else f"{r['dL_rmse']:.2f} / {r['ms_ssim']:.3f} / {r['lines']}")
        lines.append(f'| {im} | ' + ' | '.join(cells) + ' |')
    lines.append('')
    lines.append('| method | n | ' + ' | '.join(keys) + (' | dL vs ref | wins |' if ref else ' |'))
    lines.append('|---|---|' + '---|' * len(keys) + ('---|---|' if ref else ''))
    for m in mnames:
        rs = [data[m][im] for im in images if im in data[m]]
        if not rs:
            continue
        vals = ' | '.join(f'{np.mean([r[k] for r in rs]):.3f}' if k in ('ms_ssim',) else
                          f'{np.mean([r[k] for r in rs]):.2f}' for k in keys)
        extra = ''
        if ref:
            common = [im for im in images if im in data[m] and im in data[ref]]
            d = [data[m][im]['dL_rmse'] - data[ref][im]['dL_rmse'] for im in common]
            extra = f' | {np.mean(d):+.2f} | {sum(v < 0 for v in d)}/{len(d)} |'
        lines.append(f'| {m} | {len(rs)} | {vals}' + (extra if ref else ' |'))
    return '\n'.join(lines)


def sheet(mnames, out_png, images=None, px=220, phys=PHYS):
    """Contact sheet: one row per image, target then each method."""
    images = images or testset.NAMES
    W = px * (len(mnames) + 1)
    sh = Image.new('L', (W, px * len(images)), 255)
    for i, im in enumerate(images):
        vt = physics.target_view(testset.frame(im, phys.eval_px), phys)
        tiles = [(Image.fromarray((np.clip(vt, 0, 1) * 255).astype(np.uint8)), f'{im}')]
        for m in mnames:
            f = os.path.join(ROOT, m, f'{im}.png')
            jf = os.path.join(ROOT, m, f'{im}.json')
            if os.path.exists(f):
                r = json.load(open(jf))
                tiles.append((Image.open(f), f"{m}: dL {r['dL_rmse']:.1f} L {r['lines']}"))
            else:
                tiles.append((Image.new('L', (px, px), 128), m))
        for j, (t, lab) in enumerate(tiles):
            t = t.resize((px, px), Image.LANCZOS)
            d = ImageDraw.Draw(t)
            d.rectangle([0, 0, px, 12], fill=255)
            d.text((2, 0), lab[:40], fill=0)
            sh.paste(t, (j * px, i * px))
    sh.save(out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('methods', nargs='+')
    ap.add_argument('--images', default=None)
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    images = a.images.split(',') if a.images else None
    for m in a.methods:
        t = time.perf_counter()
        rows = run(m, images, a.jobs)
        print(f'{m}: {len(rows)} images in {time.perf_counter() - t:.0f}s, '
              f"mean dL {np.mean([r['dL_rmse'] for r in rows]):.2f}, "
              f"mean MS-SSIM {np.mean([r['ms_ssim'] for r in rows]):.3f}", flush=True)


if __name__ == '__main__':
    main()
