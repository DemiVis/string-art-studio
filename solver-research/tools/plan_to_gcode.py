"""Turn a solved plan into G-code for a 3D printer used as a string-art
machine (feasibility study; not tested on hardware).

    python tools/plan_to_gcode.py out/plan.json --out out/string.gcode \
        [--bed 235x235] [--peg-d 1.0] [--peg-h 10] [--feed 150] [--accel 1500]

Machine model: a Marlin-style XYZ printer with the hotend replaced by a
thread eyelet (a polished tube the thread runs through) fed from a spool
through a tensioner. The board, with its pegs (or pins) on the rim, is
clamped to the bed; Z = 0 is the board's surface.

For every chord a -> b the eyelet never enters the gaps between pegs (so
pegs can be as close as about twice their diameter):
1. it travels above the peg tops to a point just outside the peg circle,
   beside b on a's side;
2. it drops below the peg tops, so the thread from a falls into the gap
   between b and its neighbour;
3. it sweeps round the outside of b to the far side, below the peg tops;
4. it rises, and the next chord's pull brings the thread back in through
   the other gap: b is hooked.
The wrap is made a little below the peg top (--wrap-depth), so Z moves
are short. Pegs leaning outward by ~10 degrees let the thread slide down
onto the earlier wraps, and stop it riding up; each wrap adds about one
thread width to the stack on its peg.

Threads are built in the plan's order, bottom thread first, with an M0
pause between them to change the spool. The top of the image is at the
back of the bed (+Y).

Also writes <out>.json: the machine time estimate (trapezoidal moves),
the thread length per spool, the most wraps on any peg against the peg
height, and the XY extent against the bed. Add --preview to draw the
eyelet path of the first few chords to <out>.png.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np


def nail_xy(plan):
    """Nail centres in mm, board centre at (0, 0), +y towards the image top."""
    r = plan['setup']['diameter_mm'] / 2.0
    a = np.radians(np.asarray(plan['nail_angles_deg'], np.float64))   # 0 = right, clockwise in the image
    return np.stack([r * np.cos(a), -r * np.sin(a)], axis=1)


def wrap_sweep(theta_a, theta_b, radius, pitch, step_deg=None):
    """Points just outside the peg circle that take the thread round the
    outside of peg b: from beside b on a's side (angle offset +0.6 pitch)
    to beside b on the other side. Angles in radians."""
    s = math.copysign(1.0, math.remainder(theta_a - theta_b, 2 * math.pi))   # a's side of b
    ang = theta_b + s * np.linspace(0.6, -0.6, 5) * pitch
    return radius * np.stack([np.cos(ang), np.sin(ang)], axis=1)


def move_time(length, v, a):
    """Time for a move from rest to rest with speed limit v and acceleration a."""
    if length <= 0:
        return 0.0
    if length >= v * v / a:
        return length / v + v / a
    return 2.0 * math.sqrt(length / a)


def generate(plan, peg_d=1.0, peg_h=10.0, clearance=1.0, z_floor=1.0, z_hop=1.5, wrap_depth=2.5, feed=150.0,
             accel=1500.0, z_feed=15.0, bed=(235.0, 235.0), first=None):
    """G-code lines, statistics, the eyelet path (x, y, z) and the nail centres."""
    xy = nail_xy(plan)
    theta = np.arctan2(xy[:, 1], xy[:, 0])
    pitch = 2 * math.pi / len(xy)
    thread_mm = plan['setup']['thread_mm']
    r_eye = plan['setup']['diameter_mm'] / 2 + peg_d / 2 + clearance   # eyelet path radius when wrapping
    gap = math.pi * plan['setup']['diameter_mm'] / len(xy) - peg_d    # clear space between pegs
    z_travel = peg_h + z_hop
    cx, cy = bed[0] / 2, bed[1] / 2
    wraps = np.zeros(len(xy), np.int64)
    out = ['; string art from plan.json (tools/plan_to_gcode.py)',
           'G21 ; mm', 'G90 ; absolute', 'M82', 'G28 ; home',
           f'G0 Z{z_travel:.2f} F{z_feed * 60:.0f}']
    t = 0.0
    path = []                         # (x, y, z) of the eyelet, for the preview
    stats = {'threads': []}
    max_extent = 0.0

    def go(x, y, z=None, f=feed):
        nonlocal t, max_extent
        last = path[-1] if path else (0.0, 0.0, z_travel)
        z = last[2] if z is None else z
        dxy = math.hypot(x - last[0], y - last[1])
        dz = abs(z - last[2])
        t += max(move_time(dxy, f, accel), move_time(dz, z_feed, accel))
        path.append((x, y, z))
        max_extent = max(max_extent, abs(x), abs(y))
        out.append(f'G1 X{x + cx:.3f} Y{y + cy:.3f} Z{z:.2f} F{(f if dz == 0 else z_feed) * 60:.0f}')

    layers = plan['layers']
    for k, layer in enumerate(layers):
        nails = layer['nails'] if first is None else layer['nails'][:first + 1]
        if len(nails) < 2:
            continue
        if k:
            out.append(f'G0 Z{z_travel + 20:.2f} ; lift clear')
            out.append(f'M0 Change to thread {k} (reflectance {layer["thread"]:.3f}), tie it to nail {nails[0]}')
        length = 0.0
        out.append(f'; thread {k}: {len(nails) - 1} chords, start at nail {nails[0]} (tie the thread on there)')
        t0 = theta[nails[0]]
        go(r_eye * math.cos(t0), r_eye * math.sin(t0), z_travel)   # just outside the start nail
        for i in range(1, len(nails)):
            a, b = nails[i - 1], nails[i]
            length += float(np.linalg.norm(xy[b] - xy[a]))
            sweep = wrap_sweep(theta[a], theta[b], r_eye, pitch)
            # wrap a little below the peg top; on outward-leaning pegs the thread
            # then slides down onto the wraps already there
            z_wrap = peg_h - wrap_depth
            go(sweep[0][0], sweep[0][1], z_travel)      # travel above the pegs to beside b
            go(sweep[0][0], sweep[0][1], z_wrap)        # down: the thread drops into the gap
            for x, y in sweep[1:]:
                go(x, y, z_wrap)                        # round the outside of b
            go(sweep[-1][0], sweep[-1][1], z_travel)    # up: b is hooked
            wraps[b] += 1
        stats['threads'].append({'thread': k, 'chords': len(nails) - 1,
                                 'thread_m': round(length / 1000.0 * 1.03, 1)})   # +3 % for the wraps
    out.append(f'G0 Z{z_travel + 20:.2f}')
    out.append('M84 ; motors off; tie off the last thread by hand')
    max_wraps = int(wraps.max())
    stats.update({
        'chords': int(sum(s['chords'] for s in stats['threads'])),
        'machine_time_h': round(t / 3600.0, 2),
        's_per_chord': round(t / max(1, sum(s['chords'] for s in stats['threads'])), 2),
        'max_wraps_on_a_peg': max_wraps,
        'stack_mm_on_busiest_peg': round(z_floor + max_wraps * thread_mm, 2),
        'peg_height_mm': peg_h,
        'stack_fits': bool(z_floor + max_wraps * thread_mm <= peg_h - wrap_depth),
        'gap_between_pegs_mm': round(gap, 2),
        'xy_extent_mm': round(2 * max_extent, 1),
        'bed_mm': list(bed),
        'fits_bed': bool(2 * max_extent <= min(bed)),
        'gcode_lines': len(out),
        'settings': {'peg_d': peg_d, 'peg_h': peg_h, 'clearance': clearance, 'feed_mm_s': feed,
                     'accel_mm_s2': accel, 'z_feed_mm_s': z_feed, 'z_hop': z_hop,
                     'wrap_depth': wrap_depth},
    })
    return out, stats, np.asarray(path), xy


def preview(path, xy, fname, chords):
    import matplotlib
    import matplotlib.collections
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, zoom in zip(axes, (False, True)):
        ax.plot(xy[:, 0], xy[:, 1], 'k.', ms=2)
        ax.plot(path[:, 0], path[:, 1], '-', lw=0.6, color='0.6')
        low = path[:, 2] < path[:, 2].max() - 0.1
        ax.plot(np.where(low, path[:, 0], np.nan), np.where(low, path[:, 1], np.nan), '-', lw=1.4,
                color='#1d2bd8')
        ax.set_aspect('equal')
        if zoom:
            p = path[np.argmax(low)]
            ax.set_xlim(p[0] - 12, p[0] + 12)
            ax.set_ylim(p[1] - 12, p[1] + 12)
            ax.set_title('wraps, close up (blue: below the peg tops)')
            ax.add_collection(matplotlib.collections.EllipseCollection(
                np.full(len(xy), 1.0), np.full(len(xy), 1.0), 0, units='xy', offsets=xy,
                offset_transform=ax.transData, facecolors='none', edgecolors='k'))
        else:
            ax.set_title(f'eyelet path, first {chords} chords (grey: travel above the pegs)')
    fig.tight_layout()
    fig.savefig(fname, dpi=110)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('plan')
    ap.add_argument('--out', default='string.gcode')
    ap.add_argument('--bed', default='235x235', help='usable XY travel, mm')
    ap.add_argument('--peg-d', type=float, default=1.0, help='peg or pin diameter, mm')
    ap.add_argument('--peg-h', type=float, default=10.0, help='peg height above the board, mm')
    ap.add_argument('--clearance', type=float, default=1.0, help='eyelet clearance around a peg, mm')
    ap.add_argument('--feed', type=float, default=150.0, help='XY speed, mm/s')
    ap.add_argument('--accel', type=float, default=1500.0, help='mm/s^2')
    ap.add_argument('--z-feed', type=float, default=15.0, help='Z speed, mm/s')
    ap.add_argument('--wrap-depth', type=float, default=2.5, help='wrap this far below the peg top, mm')
    ap.add_argument('--preview', type=int, default=0, help='draw the first N chords to <out>.png')
    a = ap.parse_args(argv)
    plan = json.load(open(a.plan))
    bed = tuple(float(v) for v in a.bed.lower().split('x'))
    lines, stats, _, _ = generate(plan, a.peg_d, a.peg_h, a.clearance, wrap_depth=a.wrap_depth,
                                  feed=a.feed, accel=a.accel, z_feed=a.z_feed, bed=bed)
    open(a.out, 'w').write('\n'.join(lines) + '\n')
    json.dump(stats, open(a.out.rsplit('.', 1)[0] + '.json', 'w'), indent=1)
    print(json.dumps(stats, indent=1))
    if a.preview:
        _, _, path, xy = generate(plan, a.peg_d, a.peg_h, a.clearance, wrap_depth=a.wrap_depth,
                                  feed=a.feed, accel=a.accel, z_feed=a.z_feed, bed=bed, first=a.preview)
        preview(path, xy, a.out.rsplit('.', 1)[0] + '.png', a.preview)


if __name__ == '__main__':
    main()
