"""Turn a solved plan into G-code for a 3D printer used as a string-art
machine (feasibility study; not tested on hardware).

    python tools/plan_to_gcode.py out/plan.json --out out/string.gcode \
        [--center 110,110] [--rotate 0] [--peg-d 1.0] [--peg-h 10] [--tilt 15] \
        [--feed 150] [--accel 1500] [--z-feed 8] [--z-accel 200] [--split] [--preview 12]

Machine: a Marlin-style XYZ printer whose hotend is replaced by a thread
eyelet (a polished tube, tip OD <= 2 x clearance, e.g. an 18 G blunt
needle, 1.27 mm), fed from a spool through a tensioner. The board is
clamped to the bed with its pins (or pegs) on the rim, leaning outward by
`--tilt` degrees.

Before running: home X and Y with the board in place, jog the eyelet tip
down until it touches the board surface, and send G92 Z0. The file homes
only X and Y (`G28 X Y`): homing Z would drive the eyelet into the pins.
Board position: `--center` is the board centre in machine XY, and
`--rotate` turns the plan so that nail 0 is where it really is. To find
them, jog to nail 0 and to the nail opposite it: the centre is the midpoint.

For every chord a -> b the eyelet never enters the gaps between pins:
1. it travels above the pin tops to a drop point outside the pin circle,
   on the line from a through the middle of the gap beside b on a's side,
   so the thread from a falls into that gap;
2. it drops below the pin tops;
3. it sweeps round the outside of b, at a radius that clears the leaning
   pins, to beyond the gap on b's other side;
4. it rises; the next chord's pull brings the thread back in through that
   gap, so b is hooked.
The wrap is made a little below the pin top (`--wrap-depth`), so Z moves
are short. Leaning pins let the thread slide down onto earlier wraps only
if the thread-on-pin friction coefficient is below tan(tilt) (0.27 at 15
degrees; thread on steel is ~0.15-0.3), so nails with heads, or a larger
tilt, are safer.

Threads are built in the plan's order, bottom thread first. The combined
file pauses with M0 between threads (Marlin needs an LCD or host for M0
to wait); `--split` also writes one file per thread, the safe way to run
from a host. The top of the image is at +Y (the back of the bed).

Also writes <out>.json: machine time (trapezoidal moves, separate XY and
Z limits), thread per spool, the pin height used by the busiest pin's
wraps, the narrowest gap between pins (jitter makes gaps uneven), and the
XY extent. `--preview N` draws the first N chords' eyelet path.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np


def nail_xy(plan, rotate_deg=0.0):
    """Nail base centres in mm, board centre at (0, 0), +y towards the image top."""
    r = plan['setup']['diameter_mm'] / 2.0
    # image angles run clockwise with y down; negating them gives y-up angles
    a = -np.radians(np.asarray(plan['nail_angles_deg'], np.float64)) + math.radians(rotate_deg)
    return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)


def move_time(length, v, a):
    """Time for a move from rest to rest with speed limit v and acceleration a."""
    if length <= 0:
        return 0.0
    if length >= v * v / a:
        return length / v + v / a
    return 2.0 * math.sqrt(length / a)


def neighbours(theta):
    """For each nail, the angles of its nearest nails counter-clockwise and
    clockwise (nail angles need not be sorted)."""
    order = np.argsort(theta)
    ts = theta[order]
    n = len(ts)
    ccw = np.empty_like(theta)
    cw = np.empty_like(theta)
    ccw[order] = np.roll(ts, -1) + np.where(np.arange(n) == n - 1, 2 * math.pi, 0.0)
    cw[order] = np.roll(ts, 1) - np.where(np.arange(n) == 0, 2 * math.pi, 0.0)
    return ccw, cw


def wrap_points(xa, b_theta, near, far, r_pin, r_eye):
    """Drop point and sweep for hooking pin b (angle b_theta on the pin
    circle of radius r_pin), the thread arriving from point xa. near and
    far: the angles of b's neighbours on a's side and on the other side."""
    g = r_pin * np.array([math.cos((b_theta + near) / 2), math.sin((b_theta + near) / 2)])
    u = g - xa
    u /= np.linalg.norm(u)
    # where the line from a through the middle of the near gap reaches the eyelet radius
    gu = float(g @ u)
    t = -gu + math.sqrt(max(gu * gu - (float(g @ g) - r_eye * r_eye), 0.0))
    drop = g + t * u
    a0 = math.atan2(drop[1], drop[0])
    a1 = (b_theta + far) / 2 + 0.3 * (far - b_theta)        # past the middle of the far gap
    da = math.remainder(a1 - a0, 2 * math.pi)
    ang = a0 + np.linspace(0.0, 1.0, 4)[1:] * da
    return drop, r_eye * np.stack([np.cos(ang), np.sin(ang)], axis=1)


def generate(plan, peg_d=1.0, peg_h=10.0, tilt_deg=15.0, clearance=1.0, z_hop=1.0, wrap_depth=2.0,
             feed=150.0, accel=1500.0, z_feed=8.0, z_accel=200.0, center=(110.0, 110.0), rotate_deg=0.0,
             bed=(220.0, 220.0), first=None):
    """G-code (header, one list of lines per thread, footer), statistics,
    the eyelet path (x, y, z in board coordinates) and the nail positions."""
    xy = nail_xy(plan, rotate_deg)
    theta = np.arctan2(xy[:, 1], xy[:, 0])
    ccw, cw = neighbours(theta)
    r_pin = plan['setup']['diameter_mm'] / 2.0
    thread_mm = plan['setup']['thread_mm']
    z_travel = peg_h + z_hop
    z_wrap = peg_h - wrap_depth
    # eyelet radius when wrapping: clear of the pin where it leans out furthest below the wrap height
    r_eye = r_pin + z_wrap * math.tan(math.radians(tilt_deg)) + peg_d / 2 + clearance
    cx, cy = center
    spacing = np.minimum(ccw - theta, theta - cw) * r_pin
    min_gap = float(spacing.min() - peg_d)
    wraps = np.zeros(len(xy), np.int64)
    header = ['; string art from a plan (tools/plan_to_gcode.py); not tested on hardware',
              '; before running: home X Y, touch the eyelet tip to the board surface, send G92 Z0',
              'G21 ; mm', 'G90 ; absolute', 'G28 X Y ; home X and Y only',
              f'G0 Z{z_travel + 5:.2f} F{z_feed * 60:.0f}']
    t = 0.0
    pos = (-cx, -cy, z_travel + 5)          # board coordinates after homing (machine 0, 0)
    path = []
    max_extent = 0.0

    def go(lines, x, y, z):
        nonlocal t, pos, max_extent
        dxy = math.hypot(x - pos[0], y - pos[1])
        dz = abs(z - pos[2])
        t += move_time(dxy, feed, accel) + move_time(dz, z_feed, z_accel)   # XY and Z moves are separate here
        f = z_feed if dz and not dxy else feed
        lines.append(f'G1 X{x + cx:.3f} Y{y + cy:.3f} Z{z:.2f} F{f * 60:.0f}')
        pos = (x, y, z)
        path.append(pos)
        max_extent = max(max_extent, math.hypot(x, y))

    per_thread, stats_threads = [], []
    for k, layer in enumerate(plan['layers']):
        nails = layer['nails'] if first is None else layer['nails'][:first + 1]
        if len(nails) < 2:
            continue
        lines = [f'; thread {k} (reflectance {layer["thread"]:.3f}): {len(nails) - 1} chords; '
                 f'tie it to nail {nails[0]} first']
        length = 0.0
        a0 = theta[nails[0]]
        go(lines, r_eye * math.cos(a0), r_eye * math.sin(a0), z_travel)
        for i in range(1, len(nails)):
            a, b = nails[i - 1], nails[i]
            length += float(np.linalg.norm(xy[b] - xy[a]))
            a_ccw = math.remainder(theta[a] - theta[b], 2 * math.pi) > 0    # a lies counter-clockwise of b
            near, far = (ccw[b], cw[b]) if a_ccw else (cw[b], ccw[b])
            drop, sweep = wrap_points(xy[a], theta[b], near, far, r_pin, r_eye)
            go(lines, drop[0], drop[1], z_travel)     # travel above the pins to the drop point
            go(lines, drop[0], drop[1], z_wrap)       # down: the thread falls into the near gap
            for x, y in sweep:
                go(lines, x, y, z_wrap)               # round the outside of b
            go(lines, sweep[-1][0], sweep[-1][1], z_travel)   # up: b is hooked
            wraps[b] += 1
        go(lines, pos[0], pos[1], z_travel + 20)      # lift clear for the spool change or the end
        per_thread.append(lines)
        stats_threads.append({'thread': k, 'chords': len(nails) - 1,
                              'thread_m': round(length / 1000.0 * 1.03, 1)})   # +3 % for the wraps
    footer = ['M84 ; motors off; tie off the thread by hand']
    chords = sum(s['chords'] for s in stats_threads)
    max_wraps = int(wraps.max())
    stats = {
        'threads': stats_threads,
        'chords': int(chords),
        'machine_time_h': round(t / 3600.0, 2),
        's_per_chord': round(t / max(1, chords), 2),
        'max_wraps_on_a_pin': max_wraps,
        'pin_height_used_mm': round(max_wraps * thread_mm, 2),
        'stack_fits_below_wrap': bool(max_wraps * thread_mm <= z_wrap),
        'mean_gap_mm': round(2 * math.pi * r_pin / len(xy) - peg_d, 2),
        'min_gap_mm': round(min_gap, 2),
        'min_gap_ok': bool(min_gap >= 3 * thread_mm),
        'eyelet_radius_mm': round(r_eye, 2),
        'xy_extent_mm': round(2 * max_extent, 1),
        'fits_bed': bool(cx - max_extent >= 0 and cy - max_extent >= 0
                         and cx + max_extent <= bed[0] and cy + max_extent <= bed[1]),
        'settings': {'peg_d': peg_d, 'peg_h': peg_h, 'tilt_deg': tilt_deg, 'clearance': clearance,
                     'z_hop': z_hop, 'wrap_depth': wrap_depth, 'feed_mm_s': feed, 'accel_mm_s2': accel,
                     'z_feed_mm_s': z_feed, 'z_accel_mm_s2': z_accel, 'center': list(center),
                     'rotate_deg': rotate_deg, 'bed_mm': list(bed)},
    }
    return header, per_thread, footer, stats, np.asarray(path), xy


def preview(path, xy, peg_d, fname, chords):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.collections
    import matplotlib.pyplot as plt
    if len(path) == 0:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    low = path[:, 2] <= path[:, 2].min() + 0.01          # at the wrap height
    for ax, zoom in zip(axes, (False, True)):
        ax.plot(path[:, 0], path[:, 1], '-', lw=0.6, color='0.6')
        # a segment is drawn blue when both its ends are at the wrap height
        both = low & np.roll(low, -1)
        for i in np.nonzero(both[:-1])[0]:
            ax.plot(path[i:i + 2, 0], path[i:i + 2, 1], '-', lw=1.6, color='#1d2bd8')
        ax.add_collection(matplotlib.collections.EllipseCollection(
            np.full(len(xy), peg_d), np.full(len(xy), peg_d), 0, units='xy', offsets=xy,
            offset_transform=ax.transData, facecolors='k', edgecolors='k'))
        ax.set_aspect('equal')
        if zoom:
            p = path[np.argmax(low)]
            ax.set_xlim(p[0] - 10, p[0] + 10)
            ax.set_ylim(p[1] - 10, p[1] + 10)
            ax.set_title('wraps, close up (pin bases; blue: below the pin tops)')
        else:
            r = np.abs(xy).max() * 1.08
            ax.set_xlim(-r, r)
            ax.set_ylim(-r, r)
            ax.set_title(f'eyelet path, first {chords} chords (grey: travel above the pins)')
    fig.tight_layout()
    fig.savefig(fname, dpi=110)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('plan')
    ap.add_argument('--out', default='string.gcode')
    ap.add_argument('--bed', default='220x220', help='usable XY travel, mm')
    ap.add_argument('--center', default=None, help='board centre in machine X,Y (default: bed centre)')
    ap.add_argument('--rotate', type=float, default=0.0, help='turn the plan by this many degrees (CCW)')
    ap.add_argument('--peg-d', type=float, default=1.0, help='pin diameter, mm')
    ap.add_argument('--peg-h', type=float, default=10.0, help='pin height above the board, mm')
    ap.add_argument('--tilt', type=float, default=15.0, help='outward lean of the pins, degrees')
    ap.add_argument('--clearance', type=float, default=1.0, help='eyelet clearance from a pin, mm')
    ap.add_argument('--z-hop', type=float, default=1.0, help='travel this far above the pin tops, mm')
    ap.add_argument('--wrap-depth', type=float, default=2.0, help='wrap this far below the pin tops, mm')
    ap.add_argument('--feed', type=float, default=150.0, help='XY speed, mm/s')
    ap.add_argument('--accel', type=float, default=1500.0, help='XY acceleration, mm/s^2')
    ap.add_argument('--z-feed', type=float, default=8.0, help='Z speed, mm/s')
    ap.add_argument('--z-accel', type=float, default=200.0, help='Z acceleration, mm/s^2')
    ap.add_argument('--split', action='store_true', help='also write one file per thread')
    ap.add_argument('--preview', type=int, default=0, help='draw the first N chords to <out>.png')
    a = ap.parse_args(argv)
    with open(a.plan) as f:
        plan = json.load(f)
    bed = tuple(float(v) for v in a.bed.lower().split('x'))
    center = tuple(float(v) for v in a.center.split(',')) if a.center else (bed[0] / 2, bed[1] / 2)
    kw = dict(peg_d=a.peg_d, peg_h=a.peg_h, tilt_deg=a.tilt, clearance=a.clearance, z_hop=a.z_hop,
              wrap_depth=a.wrap_depth, feed=a.feed, accel=a.accel, z_feed=a.z_feed, z_accel=a.z_accel,
              center=center, rotate_deg=a.rotate, bed=bed)
    header, threads, footer, stats, _, _ = generate(plan, **kw)
    base = a.out.rsplit('.', 1)[0]
    body = []
    for k, lines in enumerate(threads):
        if k:
            body.append(f'M0 Change the spool to thread {k} (or run {base}_thread{k}.gcode from a host)')
        body += lines
    with open(a.out, 'w') as f:
        f.write('\n'.join(header + body + footer) + '\n')
    if a.split:
        for k, lines in enumerate(threads):
            with open(f'{base}_thread{k}.gcode', 'w') as f:
                f.write('\n'.join(header + lines + footer) + '\n')
    with open(base + '.json', 'w') as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))
    if a.preview:
        _, _, _, _, path, xy = generate(plan, first=a.preview, **kw)
        preview(path, xy, a.peg_d, base + '.png', a.preview)


if __name__ == '__main__':
    main()
