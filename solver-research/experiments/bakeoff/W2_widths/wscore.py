"""Physical scorer with a thread width per layer (mm). Same pipeline as common.score."""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from dataclasses import replace
import numpy as np
from common import *   # noqa
from common import _target_views


def simulate_w(paths, setup, widths, phys):
    """layers.simulate with a width per layer; hi-res pixel <= min(0.1, min width / 2)."""
    n_hi = phys.eval_px * phys.hires_factor()
    f = phys.hires_factor()
    hmm = phys.diameter_mm / n_hi
    acc = np.ones((1, n_hi, n_hi), np.float32) * np.float32(setup.board)
    for k, p in enumerate(paths):
        if len(p) < 2:
            continue
        T = np.ones((n_hi, n_hi), np.float32)
        a, b = physics.chord_endpoints_mm(p, setup.nails, phys.diameter_mm, setup.offset, setup.angles())
        physics._render_hires(T, a[:, 0] / hmm - 0.5, a[:, 1] / hmm - 0.5, b[:, 0] / hmm - 0.5,
                              b[:, 1] / hmm - 0.5, 0.5 * widths[k] / hmm, phys.opacity)
        acc[0] = acc[0] * T + np.float32(setup.threads[k]) * (1 - T)
    return physics._box_down(acc[0], f)[..., None].astype(np.float64)


def score_w(paths, setup, widths, name):
    phys = replace(setup.physical(), thread_mm=float(min(widths)))
    lin = simulate_w(paths, setup, widths, phys)
    vts = _target_views(name, setup)
    mask = physics.board_mask(phys.eval_px)
    out = {}
    for d in DISTANCES:
        vr = layers.view(lin, phys, d, board=[setup.board])[..., 0]
        tag = f'{d / 1000:g}m'
        out[f'dL_{tag}'] = float(np.sqrt(np.mean(((vr - vts[d])[mask] * 100) ** 2)))
        if d == 2000.0:
            out['ms_ssim_2m'] = metrics.likeness(vr, vts[d], mask, phys.eval_mm)['ms_ssim']
        if d == 1000.0:
            out['ms_ssim_1m'] = metrics.likeness(vr, vts[d], mask, phys.eval_mm)['ms_ssim']
    tm = []
    for p in paths:
        c = metrics.cost([p], setup.nails, setup.diameter_mm, offset=setup.offset, angles=setup.angles())
        tm.append(c['thread_m'])
    out.update(lines=int(sum(len(p) - 1 for p in paths)), thread_m=float(sum(tm)), thread_m_layers=tm,
               lines_layers=[len(p) - 1 for p in paths])
    return out, lin
