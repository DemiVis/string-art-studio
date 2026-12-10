"""Variant sweep on DEV at 2000 lines: physical dL at full and at the stop cut."""
import sys, json, time, os
sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff')
import numpy as np
from A_perceptual import pgreedy as P
import common
from sart import testset
setup = common.SETUPS['classic']
VAR = {
 'p0_nocurv_model': dict(curv=0.0, use_real=False),
 'p1_curv_model':   dict(curv=1.0, use_real=False),
 'p2_curv_real':    dict(curv=1.0, use_real=True, anchor=50),
 'p3_curv2_real':   dict(curv=2.0, use_real=True, anchor=50),
}
which = sys.argv[1].split(',')
imgs = sys.argv[2].split(',') if len(sys.argv) > 2 else common.DEV
B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
out = {}
for v in which:
    for name in imgs:
        img = testset.load(name)
        t = time.time()
        paths, info = P.solve_pg(img, setup, B, stop=False, return_info=True, **VAR[v])
        s = time.time() - t
        full = common.score(paths, setup, name)['dL_2m']
        cut = info['cut'] if False else int(info['ks'][int(np.argmin(info['ds']))])
        pc = [paths[0][:cut + 1]]
        cs = common.score(pc, setup, name)['dL_2m']
        print(f'{v:18s} {name:10s} full {full:6.2f} cut@{cut:5d} {cs:6.2f} ({s:.0f}s)', flush=True)
        out[f'{v}/{name}'] = (full, cut, cs)
json.dump(out, open(f'/tmp/claude-0/s/237318087229/scratchpad/dev2_{sys.argv[1]}_{B}.json', 'w'))
