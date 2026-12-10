"""Contact sheet of 1 m centre crops (physical render, eye at 1 m).
usage: sheet.py out.jpg setup_key budget img1,img2 cfg1@setup1 cfg2@setup2 ...   (cfg@setup: e.g. 0.3@classic 0.3_0.15@bb)"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw
from wscore import *
from run import SETUPS, OUTD

def render(paths, setup, widths, dist=1000.0, crop=0.4, size=420):
    phys = replace(setup.physical(), thread_mm=float(min(widths)))
    lin = simulate_w(paths, setup, widths, phys)
    v = layers.view(lin, phys, dist, board=[setup.board])[..., 0]
    n = v.shape[0]; c = int(n * crop); o = (n - c) // 2 + int(n * 0.05)
    v = v[o:o + c, (n - c) // 2:(n - c) // 2 + c]
    return Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)

if __name__ == '__main__':
    out, budget, imgs, cfgs = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(','), sys.argv[4:]
    rows = []
    for name in imgs:
        tiles = []
        t = testset.frame(name, 1000); n = 1000; c = int(n * .4); o = (n - c) // 2
        t = t[o + 50:o + 50 + c, o:o + c]
        tiles.append((Image.fromarray((np.clip(t, 0, 1) * 255).astype(np.uint8)).resize((420, 420), Image.LANCZOS), 'target'))
        for cs in cfgs:
            cfg, sk = cs.split('@'); setup = SETUPS[sk]
            f = os.path.join(OUTD, f'{sk}_{cfg}_{budget}_{name}')
            z = np.load(f + '.npz'); paths = [z[f'arr_{i}'].astype(np.int64) for i in range(len(z.files))]
            widths = [float(x) for x in cfg.partition(':')[0].split('_')]
            r = json.load(open(f + '.json'))
            tiles.append((render(paths, setup, widths), f"{cfg} dL2m {r['dL_2m']:.1f} 1m {r['dL_1m']:.1f} n={r['lines']}"))
        row = Image.new('L', (420 * len(tiles), 420))
        for i, (im, lab) in enumerate(tiles):
            ImageDraw.Draw(im).text((4, 4), f'{name} {lab}', fill=255)
            row.paste(im.convert('L'), (420 * i, 0))
        rows.append(row)
    sh = Image.new('L', (rows[0].width, 420 * len(rows)))
    for i, r in enumerate(rows): sh.paste(r, (0, 420 * i))
    sh.save(out, quality=80)
    print(out, os.path.getsize(out) // 1024, 'KB')
