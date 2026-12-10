"""Picture tiles for the final report: every approach's saved result,
re-rendered the same way (occlusion at 0.1 mm, eye model at 2 m), one
JPEG per tile with no text baked in, plus a 1 m view of the centre.

    python experiments/report_figures.py [image,...] [--px 400]

Writes results/report/tiles/<entry>_<image>.jpg, <entry>_<image>_1m.jpg,
photo_<image>.jpg and results/report/tiles.json (dL and lines per tile).
Entries are those of experiments/bakeoff/gallery.py.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'bakeoff'))
import gallery  # noqa: E402
from common import OUT, SETUPS, score  # noqa: E402

DEST = os.path.join(HERE, '..', 'results', 'report', 'tiles')


def save(a, path, px):
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize(
        (px, px), Image.LANCZOS).save(path, quality=86)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='?', default='lincoln,cat,bust,cameraman,horse')
    ap.add_argument('--entries', default=','.join(gallery.ENTRIES))
    ap.add_argument('--px', type=int, default=400)
    a = ap.parse_args()
    os.makedirs(DEST, exist_ok=True)
    meta_f = os.path.join(DEST, '..', 'tiles.json')
    meta = json.load(open(meta_f)) if os.path.exists(meta_f) else {}
    for name in a.images.split(','):
        save(gallery.target_view(name, SETUPS['classic']), os.path.join(DEST, f'photo_{name}.jpg'), a.px)
        for e in a.entries.split(','):
            folder, pat, sk, label = gallery.ENTRIES[e]
            f = os.path.join(OUT, folder, pat.format(name))
            if not os.path.exists(f):
                continue
            z = np.load(f)
            paths = [z[k].astype(np.int64) for k in z.files]
            setup = (gallery._rec_setup(name) if sk == 'rec' else gallery._api_setup(name) if sk == 'api'
                     else SETUPS[sk])
            v, c = gallery.render(paths, setup, crop=True)
            save(v, os.path.join(DEST, f'{e}_{name}.jpg'), a.px)
            save(c, os.path.join(DEST, f'{e}_{name}_1m.jpg'), a.px)
            s = score(paths, setup, name)
            meta[f'{e}_{name}'] = {'label': label, 'setup': setup.name, 'dL_2m': round(s['dL_2m'], 2),
                                   'dL_1m': round(s['dL_1m'], 2), 'lines': int(sum(len(p) - 1 for p in paths)),
                                   'thread_m': round(s['thread_m'])}
            print(name, e, meta[f'{e}_{name}'], flush=True)
            json.dump(meta, open(meta_f, 'w'), indent=1)


if __name__ == '__main__':
    main()
