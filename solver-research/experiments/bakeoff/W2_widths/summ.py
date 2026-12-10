"""usage: python summ.py SETUP [images,...]  -> markdown table: mean over images, per cfg x budget"""
import os, sys, json, glob
import numpy as np
OUTD = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'results', 'bakeoff', 'W2_widths')
sk = sys.argv[1]
rows = [json.load(open(f)) for f in glob.glob(os.path.join(OUTD, f'{sk}_*.json'))]
if len(sys.argv) > 2:
    keep = set(sys.argv[2].split(',')); rows = [r for r in rows if r['image'] in keep]
imgs = sorted({r['image'] for r in rows})
print(f'{sk}; images {imgs}')
print('| budget | config | n | dL 2m | dL 1m | dL 4m | MS-SSIM 2m | lines per thread | thread m | solve s |\n|---|---|---|---|---|---|---|---|---|---|')
for b in sorted({r['budget'] for r in rows}):
    cs = sorted({r['cfg'] for r in rows if r['budget'] == b})
    allimgs = [set(r['image'] for r in rows if r['budget'] == b and r['cfg'] == c) for c in cs]
    common = set.intersection(*allimgs)
    out = []
    for c in cs:
        R = [r for r in rows if r['budget'] == b and r['cfg'] == c and r['image'] in common]
        m = lambda k: np.mean([r[k] for r in R])
        ll = np.mean([r['lines_layers'] for r in R], axis=0)
        out.append((m('dL_2m'), f"| {b} | {c} | {len(R)} | {m('dL_2m'):.2f} | {m('dL_1m'):.2f} | {m('dL_4m'):.2f} | {m('ms_ssim_2m'):.3f} | {'+'.join('%d' % x for x in ll)} | {m('thread_m'):.0f} | {m('solve_s'):.0f} |"))
    for _, s in sorted(out): print(s)
