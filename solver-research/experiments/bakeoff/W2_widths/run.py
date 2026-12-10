"""usage: NUMBA_NUM_THREADS=1 python run.py CONFIG SETUP BUDGET img1,img2,...
CONFIG: widths in mm joined by '_', bottom thread first, e.g. 0.2  |  0.45_0.15  |  0.2_0.3 (two-tone: black, white)"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from wscore import *
from wclg import make_fn

OUTD = os.path.join(OUT, 'W2_widths')
from dataclasses import replace as _rep
_B, _W = solver.BLACK_THREAD, solver.WHITE_THREAD
# extra set-ups: three threads (black thick, black thin, white) etc. for the width experiments
SETUPS['bb'] = _rep(SETUPS['classic'], threads=(_B, _B), name='bb')   # two black threads on white
SETUPS['tt-bbw'] = _rep(SETUPS['two-tone'], threads=(_B, _B, _W), name='tt-bbw')      # 2 blacks under white
SETUPS['tt-bwb'] = _rep(SETUPS['two-tone'], threads=(_B, _W, _B), name='tt-bwb')
SETUPS['tt-wbb'] = _rep(SETUPS['two-tone'], threads=(_W, _B, _B), name='tt-wbb')
SETUPS['tt-bww'] = _rep(SETUPS['two-tone'], threads=(_B, _W, _W), name='tt-bww')


def run(cfg, setup_key, budget, name, mode='perc', stop=True, tag=None):
    # cfg 'w1_w2:sF' = sequential: layer 0 gets round(F*budget) chords first, then layer 1 the rest
    cfg_w, _, opt = cfg.partition(':')
    widths = tuple(float(x) for x in cfg_w.split('_'))
    kw = {}
    if opt.startswith('s'):
        n1 = int(round(float(opt[1:]) * budget))
        kw = dict(seq=True, budgets=[n1, budget - n1])
    setup = SETUPS[setup_key]
    tag = tag or cfg
    f = os.path.join(OUTD, f'{setup_key}_{tag}_{budget}_{name}.json')
    if os.path.exists(f):
        return json.load(open(f))
    img = testset.load(name)
    fn = make_fn(widths=widths, mode=mode, g_every=4, stop=stop, **kw)
    t0 = time.perf_counter()
    paths = [np.asarray(p, np.int64) for p in fn(img, setup, budget)]
    s = time.perf_counter() - t0
    sc, _ = score_w(paths, setup, widths, name)
    row = dict(cfg=tag, widths=widths, setup=setup_key, budget=budget, image=name, solve_s=s, **sc)
    np.savez_compressed(f.replace('.json', '.npz'), *[np.asarray(p, np.int16) for p in paths])
    json.dump(row, open(f, 'w'))
    print(f"{setup_key} {tag:14s} {budget:5d} {name:10s} dL2m {row['dL_2m']:6.2f} dL1m {row['dL_1m']:6.2f} ms {row['ms_ssim_2m']:.3f} "
          f"lines {row['lines_layers']} {row['thread_m']:.0f}m {s:.0f}s", flush=True)
    return row

if __name__ == '__main__':
    cfg, sk, b, imgs = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(',')
    os.makedirs(OUTD, exist_ok=True)
    for n in imgs:
        run(cfg, sk, b, n)
