import json, sys, glob, os, numpy as np
import pandas as pd
rows = []
for f in sys.argv[1:]:
    rows += json.load(open(f))
df = pd.DataFrame(rows)
df = df[~df.held_out]
base = df[df.layout == 'rim240'].set_index(['image', 'budget'])
out = []
for (l, b), g in df.groupby(['layout', 'budget']):
    imgs = sorted(g.image)
    bb = base.loc[[(i, b) for i in imgs if (i, b) in base.index]]
    if len(bb) != len(g):
        pass
    gi = g.set_index('image')
    ref = np.mean([base.loc[(i, b), 'dL_2m'] for i in imgs if (i, b) in base.index])
    out.append(dict(layout=l, budget=b, n_img=len(g), nails=int(g.nails.mean()), dL2=g.dL_2m.mean(), dL1=g.dL_1m.mean(),
                    ms=g.ms_ssim_2m.mean(), lines=g.lines.mean(), thread_m=g.thread_m.mean(),
                    max_wraps=g.max_wraps.mean(), wrapsI=g.mean_wraps_inner.mean(), used=g.inner_used.mean(),
                    d_vs_rim240=g.dL_2m.mean() - ref, solve_s=g.solve_s.mean()))
o = pd.DataFrame(out).sort_values(['budget', 'dL2'])
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(o.round(2).to_string(index=False))
