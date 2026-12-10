import sys
sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff')
from common import *
import common
from PIL import Image
setup = SETUPS['classic']; phys = setup.physical()
names = ['astronaut', 'cat', 'horse', 'coins']
rows = []
for n in names:
    ims = [(common._target_views(n, setup)[2000.0] * 255)]
    for tag in ('greedy_stop', 'B_sa_desc'):
        z = np.load(f'{OUT}/{tag}/classic_2000_{n}.npz')
        paths = [z[k].astype(np.int64) for k in z.files]
        lin = layers.simulate(paths, setup.nails, [[t] for t in setup.threads], [setup.board], phys, offset=setup.offset, angles=setup.angles())
        ims.append(layers.view(lin, phys, 1000.0, board=[setup.board])[..., 0] * 255)
    rows.append(np.concatenate(ims, 1))
sheet = np.concatenate(rows, 0).clip(0, 255).astype(np.uint8)
im = Image.fromarray(sheet).resize((1350, 1800 * 1350 // 1350 // 1) if False else (sheet.shape[1] * 2 // 3, sheet.shape[0] * 2 // 3))
import os; os.makedirs(f'{OUT}/B_sa_desc', exist_ok=True)
im.save(f'{OUT}/B_sa_desc/contact_2000.jpg', quality=85)
print(im.size, os.path.getsize(f'{OUT}/B_sa_desc/contact_2000.jpg'))
