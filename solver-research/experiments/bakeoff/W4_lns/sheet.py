"""Contact sheet: target | percloop (saved) | W4 result, physical render at 2 m.
usage: sheet.py out.jpg setup budget img1,img2,..   (from experiments/bakeoff/)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from PIL import Image, ImageDraw
from common import *

def render(paths, setup, size=500):
    phys = setup.physical()
    lin = layers.simulate(paths, setup.nails, [[t] for t in setup.threads], [setup.board], phys, offset=setup.offset, angles=setup.angles())
    v = layers.view(lin, phys, 2000.0, board=[setup.board])[..., 0]
    return Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)

def load(tag, sk, B, name):
    z = np.load(os.path.join(OUT, tag, f'{sk}_{B}_{name}.npz'))
    return [z[f'arr_{i}'].astype(np.int64) for i in range(len(z.files))]

if __name__ == '__main__':
    out, sk, B, imgs = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(',')
    setup = SETUPS[sk]; base = 'E_twotone' if sk == 'two-tone' else 'X_percloop'
    rows = []
    for name in imgs:
        ims = [(Image.fromarray((np.clip(testset.frame(name, 500), 0, 1) * 255).astype(np.uint8)), 'target')]
        for tag in (base, 'W4_lns'):
            p = load(tag, sk, B, name)
            ims.append((render(p, setup), f'{tag} {score(p, setup, name)["dL_2m"]:.2f}'))
        # difference of the two renders (x8, grey = no change)
        a = np.asarray(ims[1][0], float); b = np.asarray(ims[2][0], float)
        ims.append((Image.fromarray(np.clip(128 + 8 * (b - a), 0, 255).astype(np.uint8)), 'diff x8'))
        row = Image.new('L', (500 * len(ims), 500))
        for i, (im, lab) in enumerate(ims):
            im = im.convert('L'); ImageDraw.Draw(im).text((6, 6), f'{name} {lab}', fill=255)
            row.paste(im, (500 * i, 0))
        rows.append(row)
    sheet = Image.new('L', (rows[0].width, 500 * len(rows)))
    for i, r in enumerate(rows): sheet.paste(r, (0, 500 * i))
    sheet = sheet.resize((sheet.width // 2, sheet.height // 2), Image.LANCZOS)
    sheet.save(out, quality=80)
    print(out, os.path.getsize(out))
