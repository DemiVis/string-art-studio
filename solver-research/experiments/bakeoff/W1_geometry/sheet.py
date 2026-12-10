"""python sheet.py <best_layout> <budget> out.jpg [images]  contact sheet: rim240 vs layout.
columns per layout: eye 2 m (full), eye 1 m (central 300 mm), raw render crop (central 100 mm, nail heads)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo import *
import run as R
from PIL import Image, ImageDraw

lname, budget, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
imgs = sys.argv[4].split(',') if len(sys.argv) > 4 else ['astronaut', 'horse', 'cat']
TT = os.environ.get('W1_SETUP', 'classic') != 'classic'
setup = SETUPS['two-tone' if TT else 'classic']; phys = setup.physical()
mask = physics.board_mask(phys.eval_px)


def tile(a, size=380):
    a = np.clip(a, 0, 1)
    return Image.fromarray((a * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)


rows = []
for name in imgs:
    img = testset.load(name)
    row = []
    sp = dict(R.LAYOUTS[lname.split('_')[0]])
    if 'dark' in sp:
        cnt, sep = sp.pop('dark'); sp['extra'] = dark_nails(img, cnt, sep)
    L2 = Layout(lname, **sp)
    cx, cy = np.round(L2.xy[-1] / phys.eval_mm).astype(int)
    cx, cy = min(max(cx, 100), 900), min(max(cy, 100), 900)
    for layout in ('rim240', lname):
        base = layout.split('_')[0]
        spec = dict(R.LAYOUTS[base])
        if 'dark' in spec:
            cnt, sep = spec.pop('dark'); spec['extra'] = dark_nails(img, cnt, sep)
        lay = Layout(layout, **spec)
        if TT:
            z = np.load(os.path.join(R.OUTD, 'tt_' + layout, f'{budget}_{name}.npz'))
            p = [z[f'arr_{i}'].astype(np.int64) for i in range(len(setup.threads))]
            lin = simulate(p, lay, setup.threads, setup.board, phys, heads=True, head_refl=setup.threads[0])
        else:
            p = np.load(os.path.join(R.OUTD, layout, f'{budget}_{name}.npy')).astype(np.int64)
            lin = simulate([p], lay, setup.threads, setup.board, phys)
        v2 = layers.view(lin, phys, 2000.0, board=[setup.board])[..., 0]
        v1 = layers.view(lin, phys, 1000.0, board=[setup.board])[..., 0]
        v2 = np.where(mask, v2, 1.0)
        c = phys.eval_px // 2
        t = [tile(v2), tile(v1[c - 250:c + 250, c - 250:c + 250]), tile(lin[cy - 100:cy + 100, cx - 100:cx + 100, 0])]
        row += t
        for im, txt in zip(t, (f'{layout} 2m', '1m crop 300mm', 'raw 120mm')):
            ImageDraw.Draw(im).text((4, 4), f'{name} {txt}', fill=0)
    rows.append(row)
W = 380
sheet = Image.new('L', (W * 6, W * len(rows)), 255)
for i, r in enumerate(rows):
    for j, t in enumerate(r):
        sheet.paste(t, (j * W, i * W))
sheet.save(out, quality=80)
print(out, os.path.getsize(out) / 1e3, 'kB')
