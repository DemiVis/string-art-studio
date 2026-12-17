"""A piece small enough for a 3D printer's bed: the standard build scaled
by 1/3 (200 mm board, 0.1 mm thread, 360 jittered nails, 3000 lines),
viewed at 1/3 of the distance (667 mm). In the physical model everything
scales, so it should look the same as the 600 mm piece at 2 m. Also a
240-nail version, for wider gaps between pegs.

    python experiments/x_printer_scale.py [image]

Writes results/printer/<image>_<nails>.plan.json and scale.json; feed a
plan to tools/plan_to_gcode.py.
"""
import json
import os
import sys
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from sart import solver, testset  # noqa: E402

DEST = os.path.join(HERE, '..', 'results', 'printer')


def main(name='cat'):
    os.makedirs(DEST, exist_ok=True)
    img = testset.load(name)
    rows = []
    for diameter, thread, nails, dist in [(600.0, 0.30, 360, 2000.0), (200.0, 0.10, 360, 667.0),
                                          (200.0, 0.10, 240, 667.0)]:
        geo = dict(diameter_mm=diameter, thread_mm=thread, nails=nails, jitter=0.25)
        cands = {k: replace(s, **geo) for k, s in solver.PRESETS.items()}
        ranked = solver.choose_setup(img, cands, 3000, working_px=120)
        setup = next(s for s in cands.values() if s.name == ranked[0][1].setup.name)
        plan = solver.solve(img, setup, 3000, distance_mm=dist)
        sc = solver.score(plan, img, distance_mm=dist)
        row = {'image': name, 'diameter_mm': diameter, 'thread_mm': thread, 'nails': nails,
               'view_mm': dist, 'setup': setup.name, 'lines': plan.lines, 'dL': round(sc['dL_rmse'], 2),
               'ms_ssim': round(sc['ms_ssim'], 3), 'thread_m': round(sc['thread_m'], 1),
               'solve_s': round(plan.solve_s, 1)}
        print(row, flush=True)
        rows.append(row)
        if diameter == 200.0:
            json.dump(plan.to_json(), open(os.path.join(DEST, f'{name}_{nails}.plan.json'), 'w'))
    json.dump(rows, open(os.path.join(DEST, 'scale.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:])
