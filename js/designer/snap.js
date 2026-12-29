/* Snapping: what the pointer can lock on to, and where it ends up.
 *
 * Targets are points (centre, corners, nails, crossings) and curves (edges,
 * centre lines, guides). A point within reach always beats a curve. */

import { centreOf, nailsOf } from './patterns.js';

const EPS = 1e-6;
const seg = (x1, y1, x2, y2, label) => ({ x1, y1, x2, y2, label });

/** Curves that make up one guide. */
export function guideCurves(g, board) {
  const hw = board.w / 2, hh = board.h / 2, d = g.d;
  const label = 'guide';
  if (g.side === 'left' || g.side === 'right') {
    const x = g.side === 'left' ? d - hw : hw - d;
    if (d >= board.w) return [];
    const y = board.shape === 'circle' ? Math.sqrt(hw * hw - x * x) : hh;
    return [seg(x, -y, x, y, label)];
  }
  if (g.side === 'top' || g.side === 'bottom') {
    const y = g.side === 'top' ? d - hh : hh - d;
    if (d >= board.h) return [];
    const x = board.shape === 'circle' ? Math.sqrt(hw * hw - y * y) : hw;
    return [seg(-x, y, x, y, label)];
  }
  if (d >= Math.min(hw, hh)) return [];
  if (board.shape === 'circle') return [{ x: 0, y: 0, r: hw - d, label }];
  return box(hw - d, hh - d, label);
}

const box = (a, b, label) => [
  seg(-a, -b, a, -b, label), seg(a, -b, a, b, label),
  seg(a, b, -a, b, label), seg(-a, b, -a, -b, label),
];

function crossings(a, b) {
  if (a.r && b.r) return [];                   // only ever concentric
  if (a.r) return crossings(b, a);
  const dx = a.x2 - a.x1, dy = a.y2 - a.y1;
  const on = (t) => t > -EPS && t < 1 + EPS;
  const at = (t) => ({ x: a.x1 + dx * t, y: a.y1 + dy * t });
  if (b.r) {
    const fx = a.x1 - b.x, fy = a.y1 - b.y;
    const A = dx * dx + dy * dy, B = 2 * (fx * dx + fy * dy), C = fx * fx + fy * fy - b.r * b.r;
    const D = B * B - 4 * A * C;
    if (D < 0 || A < EPS) return [];
    return [-1, 1].map((s) => (-B + s * Math.sqrt(D)) / (2 * A)).filter(on).map(at);
  }
  const ex = b.x2 - b.x1, ey = b.y2 - b.y1;
  const det = dx * ey - dy * ex;
  if (Math.abs(det) < EPS) return [];
  const t = ((b.x1 - a.x1) * ey - (b.y1 - a.y1) * ex) / det;
  const u = ((b.x1 - a.x1) * dy - (b.y1 - a.y1) * dx) / det;
  return on(t) && on(u) ? [at(t)] : [];
}

/** Everything to snap to. `skip` holds the ids of items being moved. */
export function targets(doc, skip) {
  const { board, snap } = doc;
  const points = [], curves = [];
  if (snap.board) {
    const hw = board.w / 2, hh = board.h / 2;
    points.push({ x: 0, y: 0, label: 'board centre' });
    curves.push(seg(-hw, 0, hw, 0, 'centre line'), seg(0, -hh, 0, hh, 'centre line'));
    curves.push(...(board.shape === 'circle' ? [{ x: 0, y: 0, r: hw, label: 'board edge' }] : box(hw, hh, 'board edge')));
  }
  if (snap.guides) for (const g of doc.guides) curves.push(...guideCurves(g, board));
  for (let i = 0; i < curves.length; i++) {
    for (let j = i + 1; j < curves.length; j++) {
      const a = curves[i].label, b = curves[j].label;
      for (const p of crossings(curves[i], curves[j])) {
        if (a === 'centre line' && b === a) continue;         // the board centre, already in
        points.push({ ...p, label: a === b ? `${a} corner` : `${a} + ${b}` });
      }
    }
  }
  if (snap.nails) {
    for (const it of doc.items) {
      if (skip?.has(it.id)) continue;
      if (it.type !== 'nail' && it.type !== 'curve') {
        points.push({ ...centreOf(it), label: it.type === 'line' ? 'line middle' : 'pattern centre' });
      }
      for (const p of nailsOf(it)) points.push({ x: p.x, y: p.y, label: 'nail' });
    }
  }
  return { points, curves };
}

function nearestOn(c, p) {
  if (c.r) {
    const d = Math.hypot(p.x - c.x, p.y - c.y);
    return d < EPS ? null : { x: c.x + ((p.x - c.x) * c.r) / d, y: c.y + ((p.y - c.y) * c.r) / d };
  }
  const dx = c.x2 - c.x1, dy = c.y2 - c.y1, L = dx * dx + dy * dy;
  if (L < EPS) return null;
  const t = Math.min(1, Math.max(0, ((p.x - c.x1) * dx + (p.y - c.y1) * dy) / L));
  return { x: c.x1 + dx * t, y: c.y1 + dy * t };
}

/** Closest target within `tol` mm as { x, y, label, dist, point }, or null. */
export function snapPoint(p, tol, { points, curves }) {
  let best = null;
  const offer = (q, label, point) => {
    const dist = Math.hypot(p.x - q.x, p.y - q.y);
    if (dist <= tol && (!best || dist < best.dist)) best = { x: q.x, y: q.y, label, dist, point };
  };
  for (const q of points) offer(q, q.label, true);
  if (best) return best;
  for (const c of curves) {
    const q = nearestOn(c, p);
    if (q) offer(q, c.label, false);
  }
  return best;
}

/** Snap the size of a circle or square being drawn about centre `c`, so it can
 *  touch an edge or guide, or pass through a point under the pointer.
 *  `raw` is the unsnapped radius or half-edge. Returns { r, label } or null. */
export function snapRadius(kind, c, p, raw, tol, { points, curves }) {
  const reach = kind === 'circle'
    ? (q) => Math.hypot(q.x - c.x, q.y - c.y)
    : (q) => Math.max(Math.abs(q.x - c.x), Math.abs(q.y - c.y));
  const under = snapPoint(p, tol, { points, curves: [] });
  if (under && reach(under) > EPS) return { r: reach(under), label: under.label };

  let best = null;
  const offer = (r, label) => {
    const dist = Math.abs(r - raw);
    if (r > EPS && dist <= tol && (!best || dist < best.dist)) best = { r, label, dist };
  };
  for (const k of curves) {
    if (k.r) {
      const off = Math.hypot(k.x - c.x, k.y - c.y);
      if (kind === 'circle') offer(k.r - off, k.label);
      else if (off < EPS) offer(k.r / Math.SQRT2, k.label);
    } else if (k.label !== 'centre line') {
      offer(Math.abs(k.x1 === k.x2 ? k.x1 - c.x : k.y1 - c.y), k.label);
    }
  }
  return best;
}
