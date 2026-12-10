"""Per-image layout choice by the solver's own prediction (real piece through the eye model at the stop):
predicted dL for rim240 and rim240+2ring (4000 budget), the actual dL, and the dL of the layout the prediction picks."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo import *
import run as R
setup = SETUPS['classic']
B = common.OUT
full = {(r['layout'], r['image'], r['budget']): r for r in json.load(open(os.path.join(R.OUTD, 'full.json')))}
base = {(r['image'], r['budget']): r for r in common.baselines('classic') if r['method'] == 'greedy_stop'}
other = sys.argv[1] if len(sys.argv) > 1 else 'rim240+2ring'
out = []
for name in common.FULL:
    img = testset.load(name)
    pred = {}
    for layout in ('rim240', other):
        lay = Layout(layout, **R.LAYOUTS[layout])
        lp = make_problem(img, setup, lay)
        if layout == 'rim240':
            p = np.load(os.path.join(B, 'greedy_stop', f'classic_4000_{name}.npz'))['arr_0'].astype(np.int64)
        else:
            p = np.load(os.path.join(R.OUTD, layout, f'4000_{name}.npy')).astype(np.int64)
        obj = perceptual.Perceptual(lp); rp = RealPieceXY(lp); rp.add_path(0, p)
        pred[layout] = obj.dL(rp.reflectance())
    act = {'rim240': base[(name, 4000)]['dL_2m'], other: full[(other, name, 4000)]['dL_2m']}
    pick = min(pred, key=pred.get)
    r = dict(image=name, held_out=name in testset.HELD_OUT, pred=pred, actual=act, pick=pick, picked_dL=act[pick], oracle=min(act.values()))
    out.append(r)
    print(f"{name:10s} pred {pred['rim240']:.2f} / {pred[other]:.2f}  actual {act['rim240']:.2f} / {act[other]:.2f}  pick {pick:14s} -> {act[pick]:.2f}", flush=True)
t = [r for r in out if not r['held_out']]
print('mean over 11: rim240', np.mean([r['actual']['rim240'] for r in t]), other, np.mean([r['actual'][other] for r in t]),
      'picked', np.mean([r['picked_dL'] for r in t]), 'oracle', np.mean([r['oracle'] for r in t]))
json.dump(out, open(os.path.join(R.OUTD, 'choose_' + other + '.json'), 'w'), indent=1)
