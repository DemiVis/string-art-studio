import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
B = '../../../results/bakeoff/'
base = pd.DataFrame([r for r in json.load(open(B + 'baselines.json')) if r['setup'] == 'classic' and r['method'] == 'greedy_stop'])
base['layout'] = 'rim240 (greedy_stop)'; base['lines'] = base['chords']
rows = pd.DataFrame(json.load(open(B + 'W1_geometry/full.json')))
df = pd.concat([base, rows], ignore_index=True)
for b in (2000, 4000):
    d = df[df.budget == b]
    print(f'--- budget {b}: mean over the 11 test images (lincoln held out separately)')
    t = d[~d.held_out].groupby('layout').agg(dL2=('dL_2m', 'mean'), dL1=('dL_1m', 'mean'), ms=('ms_ssim_2m', 'mean'),
        lines=('lines', 'mean'), n=('image', 'count'))
    for c in ('thread_m', 'nails', 'max_wraps', 'mean_wraps_inner', 'max_wraps_inner', 'inner_used'):
        if c in d: t[c] = d[~d.held_out].groupby('layout')[c].mean()
    print(t.round(2).to_string())
    p = d.pivot_table(index='image', columns='layout', values='dL_2m')
    p['d_2ring'] = p['rim240+2ring'] - p['rim240 (greedy_stop)']
    p['d_in60'] = p['rim240+in60'] - p['rim240 (greedy_stop)']
    print(p.round(2).to_string())
    print('wins 2ring', (p.d_2ring[[i for i in p.index if i != 'lincoln']] < -0.05).sum(), 'losses', (p.d_2ring[[i for i in p.index if i != 'lincoln']] > 0.05).sum())
