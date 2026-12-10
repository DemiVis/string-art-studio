import sys
sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff')
import numpy as np, os
from PIL import Image
import common
from common import *
tag = sys.argv[1]; names = sys.argv[2].split(','); b = 2000
setup = SETUPS['classic']; phys = setup.physical()
def render(path):
    lin = layers.simulate([path], setup.nails, [[t] for t in setup.threads], [setup.board], phys, offset=setup.offset, angles=setup.angles())
    return layers.view(lin, phys, 2000.0, board=[setup.board])[..., 0]
rows = []
for n in names:
    tgt = common._target_views(n, setup)[2000.0]
    cols = [tgt]
    for m in ('greedy_stop', tag):
        z = np.load(os.path.join(OUT, m, f'classic_{b}_{n}.npz'))
        cols.append(render(z['arr_0'].astype(np.int64)))
    rows.append(np.concatenate(cols, 1))
im = np.concatenate(rows, 0)
im = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((1500, 500 * len(names)), Image.LANCZOS) if im.shape[1] > 1500 else Image.fromarray((np.clip(im,0,1)*255).astype(np.uint8))
os.makedirs(os.path.join(OUT, tag), exist_ok=True)
p = os.path.join(OUT, tag, 'contact_2000.jpg'); im.save(p, quality=85); print(p, os.path.getsize(p), im.size)
