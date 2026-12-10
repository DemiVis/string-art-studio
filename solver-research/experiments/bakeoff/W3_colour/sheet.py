"""Contact sheet. usage: sheet.py out.jpg budget method1,method2,... [images]
Renders are the 2 m eye view of the physical simulation (PNGs written by run.py)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from PIL import Image, ImageDraw
import colour_set
from run import OUT, SCR

if __name__ == '__main__':
    out, B, methods = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(',')
    imgs = sys.argv[4].split(',') if len(sys.argv) > 4 else colour_set.NAMES
    rows = {(r['method'], r['image'], r['budget']): r for r in map(json.loads, open(os.path.join(OUT, 'rows.jsonl')))}
    W = 380
    sheet = Image.new('RGB', (W * (len(methods) + 1), W * len(imgs)), 'white')
    for i, img in enumerate(imgs):
        t = Image.fromarray((colour_set.frame(img, 500) * 255).astype('uint8')).resize((W, W), Image.LANCZOS)
        ImageDraw.Draw(t).text((6, 6), f'{img} target', fill=(0, 0, 0))
        sheet.paste(t, (0, i * W))
        for j, m in enumerate(methods):
            r = rows.get((m, img, B))
            if not r:
                continue
            tag = m.replace(':', '-') if m.startswith('app') else f'ours-{m.split(":")[1]}'
            tag = f'{tag}-{B}'
            p = os.path.join(SCR, f'{tag}_{img}_x.png')
            im = Image.open(p).resize((W, W), Image.LANCZOS)
            ImageDraw.Draw(im).text((6, 6), f'{m} dE {r["dE"]:.1f} dL {r["dL"]:.1f}', fill=(0, 0, 0))
            sheet.paste(im, ((j + 1) * W, i * W))
    sheet.save(out, quality=80)
    print(out, os.path.getsize(out) // 1024, 'kB')
