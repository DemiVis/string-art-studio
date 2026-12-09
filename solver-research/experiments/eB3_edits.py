"""eB3 -- which edits make an input convert better, judged honestly?

An edit changes the target, so each result is scored three ways
(sart.suitability.evaluate_multi):
  edit_dL  vs the EDITED image   -- how faithfully the edit is reproduced
  orig_dL  vs the ORIGINAL photo (same framing) over the whole board
  keep_dL  vs the ORIGINAL in the region the edit leaves untouched
           (edge fade: the inner disk; background edits: the subject mask),
           compared with base_keep_dL, the unedited solve in that same region.

Criteria, by edit class (what each number may be used to claim):
  tone (gamma / contrast / brightness / detail boost / auto levels):
      a global change of the picture; it only "converts better" if orig_dL
      drops (pre-compensation). A lower edit_dL alone is metric gaming.
  region (edge fade, background lift / tone):
      the user accepts the changed region; it converts better if the
      untouched subject comes out closer to the photo: keep_dL < base_keep_dL.
  framing (zoom / pan): the user accepts the new crop; edit_dL (== orig_dL)
      compares fidelity to the reframed photo. Grids for the eye check.

    python experiments/eB3_edits.py [--jobs 2]        # solves (cached) + tables + grids

Writes results/eB_edits/{edits.csv, tables.md, grid_*.jpg}; per-sample dumps
are cached in scratch/eB/samples/edits/.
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
from sart import physics, testset  # noqa: E402
from sart import suitability as su  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results')
OUT = os.path.join(ROOT, 'eB_edits')
SAMPLES = su.sample_dir('edits')
GT = su.sample_dir('groundtruth')
PHYS = physics.Physical()
E = su.Edit

FRAMING = [E(zoom=0.9), E(zoom=1.1)]
TONE = [E(gamma=0.85), E(gamma=1.2), E(contrast=-15), E(contrast=15), E(brightness=10),
        E(sharpen=0.5), E(sharpen=2.0)]
REGION_ALL = [E(vignette=0.15), E(vignette=0.3, fade_tone=0.5), E(vignette=0.3, fade_tone=0.7)]
REGION_MASKED = [E(bg_lift=0.5), E(bg_lift=1.0), E(bg_lift=1.0, bg_tone=0.6)]

# edits already solved in eB1 that belong to each class (reused, not re-solved)
GT_TONE = [E(gamma=0.7), E(gamma=1.5), E(contrast=30), E(contrast=-30), E(sharpen=1.0),
           E(auto_levels=True)]
GT_REGION = [E(vignette=0.3)]
GT_FRAMING = [E(zoom=0.8), E(zoom=1.25), E(zoom=1.5), E(zoom=1.3, ox=0.1, oy=0.1)]


def jobs_for(names):
    out = []
    for n in names:
        out += [(n, e) for e in FRAMING + TONE + REGION_ALL]
        if n in su.MASKED:
            out += [(n, e) for e in REGION_MASKED]
    return out


def _job(args):
    name, e = args
    t = time.perf_counter()
    r = su.run_sample(name, e, SAMPLES)
    print(f"{name:10s} {e.label():22s} edit {r['edit_dL']:6.2f} orig {r['orig_dL']:6.2f} "
          f"keep {r.get('keep_dL', float('nan')):6.2f} {time.perf_counter() - t:4.1f}s", flush=True)
    return r


def _sample(name, e):
    for d in (SAMPLES, GT):
        f = os.path.join(d, su.sample_key(name, e) + '.json')
        if os.path.exists(f):
            return json.load(open(f)), d
    return None, None


_base_views: dict = {}


def base_view(name, framing):
    """Perceived view of the unedited solve in this framing (re-simulated)."""
    key = (name, framing.label())
    if key not in _base_views:
        _, d = _sample(name, framing)
        path = np.load(os.path.join(d, su.sample_key(name, framing) + '.npy')).astype(np.int64)
        _base_views[key] = physics.simulate(path, 240, PHYS)['view']
    return _base_views[key]


def add_base_keep(name, e, row):
    """dL of the unedited solve vs the original, in the edit's keep region."""
    keep = su.keep_region(name, e, PHYS.eval_px)
    if keep is None:
        return row
    vo = physics.target_view(su.render(name, PHYS.eval_px, e.framing()), PHYS)
    row['base_keep_dL'] = su._rmse(base_view(name, e.framing()), vo, keep)
    return row


def _base_job(name):
    """All base_keep values for one image (one re-simulation)."""
    out = []
    for e in GT_REGION + REGION_ALL + (REGION_MASKED if name in su.MASKED else []):
        r, d = _sample(name, e)
        if r is None:
            continue
        if 'base_keep_dL' not in r:
            r = add_base_keep(name, e, r)
            json.dump(r, open(os.path.join(d, su.sample_key(name, e) + '.json'), 'w'), indent=1)
        out.append(r)
    return out


# ── tables ───────────────────────────────────────────────────────────────
def tables(names):
    md = []
    base = {n: _sample(n, E())[0] for n in names}

    def fmt(v, ref=None):
        if v is None or v != v:
            return ''
        return f'{v:.2f}' if ref is None else f'{v:.2f} ({v - ref:+.2f})'

    # tone: vs original
    md.append('### Tone edits: likeness to the ORIGINAL photo (orig_dL; change vs unedited solve)\n')
    tone = TONE + GT_TONE
    md.append('| image | unedited | ' + ' | '.join(e.label() for e in tone) + ' |')
    md.append('|---|---|' + '---|' * len(tone))
    deltas = {e.label(): [] for e in tone}
    for n in names:
        cells = []
        for e in tone:
            r, _ = _sample(n, e)
            cells.append(fmt(r['orig_dL'], base[n]['orig_dL']) if r else '')
            if r:
                deltas[e.label()].append(r['orig_dL'] - base[n]['orig_dL'])
        md.append(f"| {n} | {base[n]['orig_dL']:.2f} | " + ' | '.join(cells) + ' |')
    md.append('| **mean change** | | ' + ' | '.join(
        f"{np.mean(deltas[e.label()]):+.2f} ({sum(d < -0.1 for d in deltas[e.label()])} better)"
        for e in tone) + ' |')
    md.append('\nSame edits, fidelity to the EDITED image (edit_dL) -- not a likeness claim:\n')
    md.append('| image | unedited | ' + ' | '.join(e.label() for e in tone) + ' |')
    md.append('|---|---|' + '---|' * len(tone))
    for n in names:
        cells = []
        for e in tone:
            r, _ = _sample(n, e)
            cells.append(fmt(r['edit_dL'], base[n]['edit_dL']) if r else '')
        md.append(f"| {n} | {base[n]['edit_dL']:.2f} | " + ' | '.join(cells) + ' |')
    md.append('\nMS-SSIM vs the ORIGINAL (orig_ms):\n')
    md.append('| image | unedited | ' + ' | '.join(e.label() for e in tone) + ' |')
    md.append('|---|---|' + '---|' * len(tone))
    for n in names:
        cells = []
        for e in tone:
            r, _ = _sample(n, e)
            cells.append(f"{r['orig_ms']:.3f}" if r else '')
        md.append(f"| {n} | {base[n]['orig_ms']:.3f} | " + ' | '.join(cells) + ' |')

    # region edits
    md.append('\n### Region edits: the untouched region vs the ORIGINAL (keep_dL vs base_keep_dL)\n')
    md.append('keep = share of the board the edit leaves untouched (minus a 6 mm margin). '
              'edit_dL = fidelity to the edited image; EO = how far the edit moved the target (L* RMSE).\n')
    md.append('| image | edit | keep share | base_keep_dL | keep_dL | change | edit_dL | orig_dL | EO |')
    md.append('|---|---|---|---|---|---|---|---|---|')
    agg = {}
    for n in names:
        for e in GT_REGION + REGION_ALL + REGION_MASKED:
            r, _ = _sample(n, e)
            if r is None or 'keep_dL' not in r:
                continue
            dk = r['keep_dL'] - r['base_keep_dL']
            agg.setdefault(e.label(), []).append(dk)
            md.append(f"| {n} | {e.label()} | {r['keep_frac']:.2f} | {r['base_keep_dL']:.2f} | "
                      f"{r['keep_dL']:.2f} | {dk:+.2f} | {r['edit_dL']:.2f} | {r['orig_dL']:.2f} | "
                      f"{r['EO_dL']:.1f} |")
    md.append('\n| edit | n images | mean keep_dL change | better (< -0.1) |')
    md.append('|---|---|---|---|')
    for k, v in agg.items():
        md.append(f'| {k} | {len(v)} | {np.mean(v):+.2f} | {sum(d < -0.1 for d in v)} |')

    # framing
    md.append('\n### Framing: fidelity to the reframed photo (edit_dL == orig_dL)\n')
    md.append('Each cell: dL_rmse / MS-SSIM / dL relative to the target\'s own L* spread '
              '(dL / sd of perceived L*; a scale-free error that does not reward showing '
              'more blank board).\n')
    fr = [E(zoom=0.8), E(zoom=0.9), E(), E(zoom=1.1), E(zoom=1.25), E(zoom=1.5),
          E(zoom=1.3, ox=0.1, oy=0.1)]
    md.append('| image | ' + ' | '.join(e.label() for e in fr) + ' | best dL | best MS-SSIM | best rel |')
    md.append('|---|' + '---|' * (len(fr) + 3))
    for n in names:
        rs = [_sample(n, e)[0] or {} for e in fr]
        dl = np.array([r.get('edit_dL', np.nan) for r in rs])
        ms = np.array([r.get('edit_ms', np.nan) for r in rs])
        sd = np.array([_target_sd(n, e) for e in fr])
        rel = dl / sd
        md.append(f'| {n} | ' + ' | '.join(f'{a:.2f} / {b:.3f} / {c:.2f}' for a, b, c in zip(dl, ms, rel))
                  + f' | {fr[int(np.nanargmin(dl))].label()} | {fr[int(np.nanargmax(ms))].label()} | '
                  f'{fr[int(np.nanargmin(rel))].label()} |')
    open(os.path.join(OUT, 'tables.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


def _target_sd(name, e, px=250):
    v = physics.target_view(su.render(name, px, e), su._phys_at(PHYS, px)) * 100
    return float(v[physics.board_mask(px)].std())


# ── grids ────────────────────────────────────────────────────────────────
def _tview(name, e, px=500):
    return physics.target_view(su.render(name, px, e), su._phys_at(PHYS, px))


def _rview(name, e):
    _, d = _sample(name, e)
    return Image.open(os.path.join(d, su.sample_key(name, e) + '.png'))


def grid(names, edits, out, px=200):
    """Per image: original target | unedited result | then edited target and
    result for each edit, labelled with dL vs edited and vs original."""
    rows = []
    for n in names:
        b = _sample(n, E())[0]
        top = [(_tview(n, E()), f'{n}: photo'), (_rview(n, E()), f"unedited: dL {b['orig_dL']:.1f}")]
        for e in edits:
            r, _ = _sample(n, e)
            if r is None:
                continue
            lab = f"{e.label()}: vs edit {r['edit_dL']:.1f}\nvs photo {r['orig_dL']:.1f}"
            if 'keep_dL' in r:
                lab = f"{e.label()}: vs edit {r['edit_dL']:.1f}\nsubject {r['keep_dL']:.1f} (was {r['base_keep_dL']:.1f})"
            top += [(_tview(n, e), f'{e.label()} target'), (_rview(n, e), lab)]
        rows.append(top)
    su.grid(rows, px=px, out=os.path.join(OUT, out))


def detail_grid():
    """Results only, at the stored 250 px (2.4 mm per pixel, about what the eye
    resolves at 2 m): unedited vs white background vs grey background vs grey
    edge fade, with the untouched-subject score."""
    rows = []
    for n in ('eagle', 'cameraman', 'bust'):
        row = [(_tview(n, E(), 250), f'{n}: photo'), (_rview(n, E()), 'unedited')]
        for e in (E(bg_lift=1.0), E(bg_lift=1.0, bg_tone=0.6), E(vignette=0.3, fade_tone=0.7)):
            r, _ = _sample(n, e)
            row.append((_rview(n, e), f"{e.label()}: subject {r['keep_dL']:.1f}\n(unedited {r['base_keep_dL']:.1f})"))
        rows.append(row)
    su.grid(rows, px=250, out=os.path.join(OUT, 'grid_region_detail.jpg'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--images', default=None)
    ap.add_argument('--no-solve', action='store_true')
    a = ap.parse_args()
    names = a.images.split(',') if a.images else testset.NAMES
    t0 = time.perf_counter()
    if not a.no_solve:
        jobs = jobs_for(names)
        if a.jobs == 1:
            rows = [_job(j) for j in jobs]
            for n in names:
                _base_job(n)
        else:
            with ProcessPoolExecutor(a.jobs) as ex:
                rows = list(ex.map(_job, jobs))
                list(ex.map(_base_job, names))
        print(f'{len(rows)} samples in {time.perf_counter() - t0:.0f}s', flush=True)
    rows = su.load_samples(SAMPLES)
    keys = ['image', 'label', 'edit_dL', 'orig_dL', 'keep_dL', 'base_keep_dL', 'keep_frac', 'EO_dL',
            'edit_ms', 'orig_ms', 'lines', 'thread_m']
    with open(os.path.join(OUT, 'edits.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})
    tables(names)
    grid(['astronaut', 'cat', 'rings', 'fog'], [E(gamma=0.85), E(gamma=1.2), E(contrast=15),
                                               E(sharpen=2.0), E(auto_levels=True)], 'grid_tone.jpg')
    grid(['astronaut', 'bust', 'cameraman', 'eagle'],
         [E(vignette=0.3), E(vignette=0.3, fade_tone=0.5), E(bg_lift=1.0), E(bg_lift=1.0, bg_tone=0.6)],
         'grid_region.jpg')
    detail_grid()
    grid(['astronaut', 'horse', 'logo', 'flat', 'coins'],
         [E(zoom=0.8), E(zoom=1.25), E(zoom=1.5), E(zoom=1.3, ox=0.1, oy=0.1)], 'grid_framing.jpg')


if __name__ == '__main__':
    main()
