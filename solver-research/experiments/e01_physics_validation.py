"""E01 -- validate the physical simulation and compare overlap models.

Questions:
  1. Does the hi-res occlusion render converge (0.1 mm vs 0.05 mm sampling)?
  2. How well do cheap per-pixel models predict true occlusion (union)?
       add      : T = max(0, 1 - sum a*cov)
       mult     : T = prod(1 - a*cov)            (the app's model)
       *_len    : same with Wu coverage scaled by chord length / major-axis
                  steps (Wu gives every column total coverage 1, so a
                  diagonal chord gets 1/sqrt(2) of its real ink)
  3. How large is the sRGB-vs-linear tone error in the app's model?

    python experiments/e01_physics_validation.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import baseline, geometry, physics, testset  # noqa: E402
from sart.geometry import edge_id  # noqa: E402

import numba as nb  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'e01')
os.makedirs(OUT, exist_ok=True)


def main():
    names = ['bust', 'astronaut', 'horse', 'flat', 'coins']
    res = {'convergence': {}, 'models': {}}
    phys0 = physics.Physical()
    n = phys0.eval_px
    xy_mm = geometry.nail_xy01(240) * phys0.diameter_mm
    cc = geometry.ChordCache(240, n, xy_px=xy_mm / phys0.eval_mm - 0.5)
    major = np.maximum(np.abs(cc.px[cc.ends[:, 0]] - cc.px[cc.ends[:, 1]]),
                       np.abs(cc.py[cc.ends[:, 0]] - cc.py[cc.ends[:, 1]]))
    lens = cc.len.astype(np.float64)
    mask = physics.board_mask(n)
    for name in names:
        tgt = testset.frame(name, 500)
        path = baseline.solve((np.round(tgt * 255) / 255), baseline.BaselineConfig()).path.astype(np.int64)
        for w in (0.12, 0.20, 0.35):
            phys = physics.Physical(thread_mm=w)
            T6 = physics.transmission(path, 240, phys, factor=max(6, phys.hires_factor()))
            if w == 0.20:
                T12 = physics.transmission(path, 240, phys, factor=12)
                v6 = physics.view(physics.reflectance(T6, phys), phys)
                v12 = physics.view(physics.reflectance(T12, phys), phys)
                res['convergence'][name] = {
                    'T_rmse_0.1_vs_0.05mm': float(np.sqrt(np.mean((T6 - T12)[mask] ** 2))),
                    'view_dL_rmse_0.1_vs_0.05mm': float(np.sqrt(np.mean(((v6 - v12) * 100)[mask] ** 2))),
                }
            truth_v = physics.view(physics.reflectance(T6, phys), phys)
            a = w / phys.eval_mm
            row = {}
            for label, mode, lc in (('add', 0, False), ('add_len', 0, True),
                                    ('mult', 1, False), ('mult_len', 1, True)):
                scale = lens / np.maximum(major, 1.0) if lc else np.ones_like(lens)
                Tm = model_T_scaled(path, 240, cc.off, cc.idx, cc.cov, scale, a, mode,
                                    n * n).reshape(n, n)
                vm = physics.view(physics.reflectance(Tm, phys), phys)
                row[label] = {
                    'mean_T_bias': float((Tm - T6)[mask].mean()),
                    'T_rmse': float(np.sqrt(np.mean((Tm - T6)[mask] ** 2))),
                    'view_dL_rmse': float(np.sqrt(np.mean(((vm - truth_v) * 100)[mask] ** 2))),
                }
            res['models'][f'{name}@{w}mm'] = row
            print(name, w, {k: round(v['view_dL_rmse'], 2) for k, v in row.items()},
                  {k: round(v['mean_T_bias'], 4) for k, v in row.items()}, flush=True)
    # 3. tone: coverage the app aims for vs coverage that reproduces the tone
    g = np.linspace(0, 1, 11)
    res['tone'] = [{'target_srgb': float(v),
                    'app_coverage': float(1 - v),
                    'physical_coverage_needed': float(1 - physics.srgb_to_linear(v)),
                    'app_result_looks_like_srgb': float(physics.linear_to_srgb(v))}
                   for v in g]
    json.dump(res, open(os.path.join(OUT, 'physics_validation.json'), 'w'), indent=1)
    print(json.dumps(res['convergence'], indent=1))


@nb.njit(cache=True)
def model_T_scaled(path, n, off, idx, cov, scale, a, mode, npx):
    acc = np.zeros(npx) if mode == 0 else np.ones(npx)
    for t in range(path.shape[0] - 1):
        e = edge_id(path[t], path[t + 1], n)
        k = scale[e]
        for p in range(off[e], off[e + 1]):
            c = a * cov[p] / 255.0 * k
            if mode == 0:
                acc[idx[p]] += c
            else:
                acc[idx[p]] *= max(0.0, 1.0 - c)
    if mode == 0:
        return np.maximum(0.0, 1.0 - acc)
    return acc


if __name__ == '__main__':
    main()
