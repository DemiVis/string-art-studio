"""E09 -- do thicker thread and two-tone add up when lines are few?

Subagent A found that, for black on white, the best thread width for a line
budget is about K / lines (K, the image's "ink", from a pilot solve); E05/E07
found that a toned board with black + white thread halves the lines needed.
Here, at 1000 and 2000 lines in total, for thread widths 0.2 / 0.3 / 0.45 mm,
the auto set-up (solver.choose_setup over the presets, chosen on a 120 px
grid, winner re-solved at 250 px) is scored physically at 2 m. Reference:
the app at 4000 lines (E07: 14.41).

    python experiments/e09_width_and_tones.py [image,...] [--jobs 2]
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sart import solver, testset  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'e09')
WIDTHS = (0.2, 0.3, 0.45)
BUDGETS = (1000, 2000)


def run_image(name):
    img = testset.load(name)
    rows = []
    for w in WIDTHS:
        cands = {k: replace(s, thread_mm=w) for k, s in solver.PRESETS.items()}
        for budget in BUDGETS:
            ranked = solver.choose_setup(img, cands, budget, working_px=120)
            best = next(s for s in cands.values() if s.name == ranked[0][1].setup.name)
            plan = solver.solve(img, best, budget, engine='model', stop=False)
            ev = solver.score(plan, img)
            rows.append({'image': name, 'thread_mm': w, 'budget': budget, 'setup': best.name,
                         'lines_per_layer': [len(p) - 1 for p in plan.paths],
                         'dL_rmse': ev['dL_rmse'], 'ms_ssim': ev['ms_ssim'],
                         'thread_m': ev['thread_m'], 'build_h': ev['build_h'],
                         'max_wraps': ev['max_wraps']})
            print(f"{name:10s} {w:.2f} mm {budget:5d} lines -> {best.name:15s} "
                  f"dL {ev['dL_rmse']:6.2f} ms {ev['ms_ssim']:.3f}", flush=True)
    return rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    jobs = int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else 1
    names = args[0].split(',') if args and not args[0].isdigit() else testset.NAMES
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(jobs) as ex:
        rows = [r for rr in ex.map(run_image, names) for r in rr]
    json.dump(rows, open(os.path.join(OUT, 'width_and_tones.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
