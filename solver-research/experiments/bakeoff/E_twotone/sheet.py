"""Contact sheet: target | greedy_stop | method(s), physical render at 2 m. usage: sheet.py out.jpg img1,img2 tag1,tag2 ... (tags: dirs under results/bakeoff or 'greedy')"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from PIL import Image, ImageDraw
from common import *

def render(paths, setup, size=500):
    phys = setup.physical()
    lin = layers.simulate(paths, setup.nails, [[t] for t in setup.threads], [setup.board], phys, offset=setup.offset, angles=setup.angles())
    v = layers.view(lin, phys, 2000.0, board=[setup.board])[..., 0]
    im = Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
    return im

def load_paths(tag, setup_key, budget, name):
    z = np.load(os.path.join(OUT, tag, f'{setup_key}_{budget}_{name}.npz'))
    return [z[f'arr_{i}'].astype(np.int64) for i in range(len(z.files))]

if __name__ == '__main__':
    out, imgs, tags = sys.argv[1], sys.argv[2].split(','), sys.argv[3:]
    setup_key = 'two-tone'; setup = SETUPS[setup_key]; B = 2000
    rows = []
    for name in imgs:
        ims = []
        t = Image.fromarray((np.clip(testset.frame(name, 500), 0, 1) * 255).astype(np.uint8))
        ims.append((t, 'target'))
        for tag in tags:
            if tag == 'greedy_stop':
                img = testset.load(name)
                paths = stop_paths(img, setup, load_paths('greedy', setup_key, B, name)) if os.path.exists(os.path.join(OUT, 'greedy', f'{setup_key}_{B}_{name}.npz')) else greedy_stop_solver(img, setup, B)
            else:
                paths = load_paths(tag, setup_key, B, name)
            ims.append((render(paths, setup), f'{tag} {score(paths, setup, name)["dL_2m"]:.2f}'))
        row = Image.new('L', (500 * len(ims), 500))
        for i, (im, lab) in enumerate(ims):
            d = ImageDraw.Draw(im); d.text((6, 6), f'{name} {lab}', fill=255)
            row.paste(im.convert('L'), (500 * i, 0))
        rows.append(row)
    sheet = Image.new('L', (rows[0].width, 500 * len(rows)))
    for i, r in enumerate(rows): sheet.paste(r, (0, 500 * i))
    sheet.save(out, quality=82)
