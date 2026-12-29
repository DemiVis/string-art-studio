/* What can be placed on the board, as pure geometry.
 *
 *   nail    x, y                      one loose nail
 *   line    x1, y1, x2, y2, n         both ends included
 *   curve   pts, n                    passes through its 3 or 4 points, ends included
 *   circle  x, y, r, n, rot           first nail at `rot`, clockwise from the top
 *   rect    x, y, w, h, n, rot        a nail on every corner, the rest shared out
 */

import { UNIT_MM } from '../util.js';

const RAD = Math.PI / 180;
export const MAX_NAILS = 2000;

let serial = 0;
export const newId = () => `i${Date.now().toString(36)}${(serial++).toString(36)}`;

/** Copy of an item that shares nothing with the original. */
export const copyItem = (it) => (it.pts ? { ...it, pts: it.pts.map((p) => ({ ...p })) } : { ...it });

/* ── curves ─────────────────────────────────────────────────── */
const CURVE_STEPS = 96;

/** The curve as a fine polyline: the one polynomial through all its points,
 *  timed by the root of the distances between them (centripetal), so a middle
 *  point close to one end does not throw the curve wide. */
export function curvePath({ pts }) {
  const t = [0];
  for (let i = 1; i < pts.length; i++) {
    t.push(t[i - 1] + Math.max(1e-6, Math.sqrt(Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y))));
  }
  const end = t[t.length - 1];
  return Array.from({ length: CURVE_STEPS + 1 }, (_, s) => {
    const u = (end * s) / CURVE_STEPS, p = { x: 0, y: 0 };
    pts.forEach((q, i) => {                    // Lagrange weights
      let w = 1;
      t.forEach((v, j) => { if (j !== i) w *= (u - v) / (t[i] - v); });
      p.x += q.x * w; p.y += q.y * w;
    });
    return p;
  });
}

const pathLength = (path) =>
  path.reduce((sum, p, i) => (i ? sum + Math.hypot(p.x - path[i - 1].x, p.y - path[i - 1].y) : 0), 0);

/** n points at equal distances along a polyline, both ends included. */
function along(path, n) {
  const gap = pathLength(path) / Math.max(1, n - 1), out = [{ ...path[0] }];
  let done = 0;
  for (let i = 1; i < path.length && out.length < n - 1; i++) {
    const a = path[i - 1], b = path[i], d = Math.hypot(b.x - a.x, b.y - a.y);
    while (out.length < n - 1 && d > 0 && done + d >= gap * out.length) {
      const k = (gap * out.length - done) / d;
      out.push({ x: a.x + (b.x - a.x) * k, y: a.y + (b.y - a.y) * k });
    }
    done += d;
  }
  while (out.length < n) out.push({ ...path[path.length - 1] });   // a pattern of no size still has n
  return out;
}

/** Give a curve one or two middle points while keeping its shape close. */
export function setMiddles(it, count) {
  if (it.pts.length !== count + 2) it.pts = along(curvePath(it), count + 2);
}

/** Offset (dx, dy) from the pattern's centre to board coordinates. */
export function toBoard(it, dx, dy) {
  const c = Math.cos((it.rot || 0) * RAD), s = Math.sin((it.rot || 0) * RAD);
  return { x: it.x + dx * c - dy * s, y: it.y + dx * s + dy * c };
}

/** The reverse: a board point as an offset in the pattern's own frame. */
export function toLocal(it, p) {
  const c = Math.cos((it.rot || 0) * RAD), s = Math.sin((it.rot || 0) * RAD);
  const dx = p.x - it.x, dy = p.y - it.y;
  return { x: dx * c + dy * s, y: -dx * s + dy * c };
}

export const corners = (it) =>
  [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => toBoard(it, (a * it.w) / 2, (b * it.h) / 2));

/** Nails strictly between the corners on each side (top, right, bottom, left).
 *  Each extra nail goes where the gap is widest, so spacing stays as even as
 *  the corners allow. */
export function sideCounts(w, h, n) {
  const len = [w, h, w, h], k = [0, 0, 0, 0];
  for (let left = n - 4; left > 0; left--) {
    let best = 0;
    for (const s of [2, 1, 3]) {               // ties fill opposite sides in pairs
      if (len[s] / (k[s] + 1) > len[best] / (k[best] + 1) + 1e-6) best = s;
    }
    k[best]++;
  }
  return k;
}

/** Every nail of an item, in order. */
export function nailsOf(it) {
  if (it.type === 'nail') return [{ x: it.x, y: it.y }];
  if (it.type === 'curve') return along(curvePath(it), it.n);
  const out = [];
  if (it.type === 'line') {
    for (let i = 0; i < it.n; i++) {
      const t = it.n > 1 ? i / (it.n - 1) : 0;
      out.push({ x: it.x1 + (it.x2 - it.x1) * t, y: it.y1 + (it.y2 - it.y1) * t });
    }
  } else if (it.type === 'circle') {
    for (let i = 0; i < it.n; i++) {
      const a = (2 * Math.PI * i) / it.n;
      out.push(toBoard(it, it.r * Math.sin(a), -it.r * Math.cos(a)));
    }
  } else {
    const c = corners(it);
    sideCounts(it.w, it.h, it.n).forEach((k, s) => {
      const a = c[s], b = c[(s + 1) % 4];
      for (let i = 0; i <= k; i++) {
        const t = i / (k + 1);
        out.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
      }
    });
  }
  return out;
}

export const minNails = (type) => ({ line: 2, curve: 2, circle: 1, rect: 4 }[type]);

/** Length the nails are spread along, and how many gaps share it. */
const run = (it) => {
  if (it.type === 'line') return { len: Math.hypot(it.x2 - it.x1, it.y2 - it.y1), closed: 0 };
  if (it.type === 'curve') return { len: pathLength(curvePath(it)), closed: 0 };
  return { len: it.type === 'circle' ? 2 * Math.PI * it.r : 2 * (it.w + it.h), closed: 1 };
};

/** Average distance between neighbours, measured along the pattern. */
export const spacingOf = (it) => {
  const { len, closed } = run(it);
  return len / Math.max(1, it.n - 1 + closed);
};

/** The nail count that comes closest to a wanted spacing. */
export const countFor = (it, spacing) => {
  const { len, closed } = run(it);
  return Math.min(MAX_NAILS, Math.max(minNails(it.type), Math.round(len / spacing) + 1 - closed));
};

export function moveItem(it, dx, dy) {
  if (it.type === 'line') { it.x1 += dx; it.x2 += dx; it.y1 += dy; it.y2 += dy; }
  else if (it.type === 'curve') for (const p of it.pts) { p.x += dx; p.y += dy; }
  else { it.x += dx; it.y += dy; }
}

export function centreOf(it) {
  if (it.type === 'line') return { x: (it.x1 + it.x2) / 2, y: (it.y1 + it.y2) / 2 };
  if (it.type !== 'curve') return { x: it.x, y: it.y };
  const path = curvePath(it), xs = path.map((p) => p.x), ys = path.map((p) => p.y);
  return { x: (Math.min(...xs) + Math.max(...xs)) / 2, y: (Math.min(...ys) + Math.max(...ys)) / 2 };
}

/** Bounding box of some items' nails. */
export function boundsOf(items) {
  const b = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
  for (const it of items) {
    for (const p of nailsOf(it)) {
      b.x0 = Math.min(b.x0, p.x); b.x1 = Math.max(b.x1, p.x);
      b.y0 = Math.min(b.y0, p.y); b.y1 = Math.max(b.y1, p.y);
    }
  }
  return b;
}

/** All nails to be hammered in: where patterns meet (two lines sharing a
 *  corner, say) coinciding nails count once. */
export function uniqueNails(items, tol = 0.25) {
  const cells = new Map(), out = [];
  for (const it of items) {
    for (const p of nailsOf(it)) {
      const cx = Math.floor(p.x / tol), cy = Math.floor(p.y / tol);
      let dup = false;
      for (let i = cx - 1; i <= cx + 1 && !dup; i++) {
        for (let j = cy - 1; j <= cy + 1 && !dup; j++) {
          dup = (cells.get(`${i},${j}`) || []).some((q) => Math.hypot(p.x - q.x, p.y - q.y) < tol);
        }
      }
      if (dup) continue;
      const key = `${cx},${cy}`;
      if (cells.has(key)) cells.get(key).push(p); else cells.set(key, [p]);
      out.push(p);
    }
  }
  return out;
}

/** Arrow-key step: a sixteenth of an inch or a millimetre; ×8 or ×10 with Shift. */
export const nudgeStep = (unit, big) =>
  (unit === 'in' ? (UNIT_MM.in / 16) * (big ? 8 : 1) : big ? 10 : 1);
