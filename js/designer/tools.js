/* Placing, selecting and reshaping nails and patterns on the canvas. */

import { $$, toast } from '../util.js';
import {
  boundsOf, centreOf, copyItem, corners, curvePath, moveItem, nailsOf, newId, nudgeStep, spacingOf, toBoard, toLocal,
} from './patterns.js';
import { snapPoint, snapRadius, targets } from './snap.js';
import { fmtLen } from './units.js';

const SNAP_PX = 10, HIT_PX = 7, CLICK_PX = 4;
const MIN_GAP = 0.01;          // mm; anything tighter was snapped shut, not drawn
const NAIL_COLOUR = '#1c1b18';

const segDist = (p, a, b) => {
  const dx = b.x - a.x, dy = b.y - a.y, L = dx * dx + dy * dy;
  const t = L ? Math.min(1, Math.max(0, ((p.x - a.x) * dx + (p.y - a.y) * dy) / L)) : 0;
  return Math.hypot(p.x - a.x - t * dx, p.y - a.y - t * dy);
};

export function setupTools(app) {
  const { store, view, sel } = app;
  let draft = null;        // pattern being drawn
  let mark = null;         // { x, y, label }: where the pointer snapped
  let band = null;         // rubber-band selection
  let cache = { key: '', t: null };

  /* ── snapping ─────────────────────────────────────────────── */
  const snapTargets = (skip) => {
    const key = `${store.version}|${skip ? [...skip].join() : ''}`;
    if (cache.key !== key) cache = { key, t: targets(store.doc, skip) };
    return cache.t;
  };
  /** Pointer position after snapping; Alt places freely. */
  const snapped = (p, t = snapTargets()) => {
    mark = p.alt ? null : snapPoint(p, view.px(SNAP_PX), t);
    return mark ? { x: mark.x, y: mark.y } : { x: p.x, y: p.y };
  };

  const selected = () => store.doc.items.filter((it) => sel.has(it.id));
  const only = () => (sel.size === 1 ? selected()[0] : null);
  app.selected = selected;
  app.select = (ids) => { sel.clear(); for (const id of ids) sel.add(id); app.refresh(); };

  /* ── drawing new nails and patterns ───────────────────────── */
  const place = (item) => {
    store.edit((doc) => doc.items.push(item));
    app.select([item.id]);
  };

  app.tools.nail = {
    cursor: 'crosshair', hover: (p) => snapped(p),
    down(p) {
      const show = (q) => { draft = { type: 'nail', id: newId(), ...snapped(q) }; };
      show(p);
      return {
        move: show,
        up: () => { const it = draft; draft = mark = null; place(it); },
        cancel: () => { draft = mark = null; },
      };
    },
  };

  /** A tool that drags a pattern out from its start point or centre. */
  const dragTool = (size, start, then) => ({
    cursor: 'crosshair', hover: (p) => snapped(p),
    down(p) {
      const t = snapTargets();
      const from = snapped(p, t);
      const base = start(from);
      let drawn = false;
      draft = base;
      return {
        move: (q) => {
          drawn = Math.hypot(q.sx - p.sx, q.sy - p.sy) > CLICK_PX;
          draft = drawn ? { ...base, ...size(from, q, t) } : base;
        },
        up: () => {
          const it = draft;
          draft = mark = null;
          if (drawn && spacingOf(it) > MIN_GAP) { place(it); then?.(); } else toast('Drag to draw the pattern: press, pull, release.');
        },
        cancel: () => { draft = mark = null; },
      };
    },
  });

  /** End of a line from `a`: Shift holds it to 15° steps. */
  const lineEnd = (a, q, t) => {
    if (!q.shift) return snapped(q, t);
    mark = null;
    const step = Math.PI / 12;
    const ang = Math.round(Math.atan2(q.y - a.y, q.x - a.x) / step) * step;
    const L = (q.x - a.x) * Math.cos(ang) + (q.y - a.y) * Math.sin(ang);
    return { x: a.x + L * Math.cos(ang), y: a.y + L * Math.sin(ang) };
  };
  /** Radius, or half-edge of a square, for a pointer at q. */
  const radius = (kind, c, q, t, rot = 0) => {
    const d = toLocal({ ...c, rot }, q);
    const raw = kind === 'circle' ? Math.hypot(d.x, d.y) : Math.max(Math.abs(d.x), Math.abs(d.y));
    // a turned square has no edge parallel to anything it could touch
    const s = q.alt || (kind === 'square' && rot % 90) ? null : snapRadius(kind, c, q, raw, view.px(SNAP_PX), t);
    mark = s && { x: q.x, y: q.y, label: s.label };
    return s ? s.r : raw;
  };
  const rectSize = (it, q, t, free) => {
    if (!free) { const e = 2 * radius('square', { x: it.x, y: it.y }, q, t, it.rot); return { w: e, h: e }; }
    const d = toLocal(it, snapped(q, t));
    return { w: Math.max(0.1, 2 * Math.abs(d.x)), h: Math.max(0.1, 2 * Math.abs(d.y)) };
  };

  const { counts } = app;
  app.tools.line = dragTool(
    (a, q, t) => { const b = lineEnd(a, q, t); return { x2: b.x, y2: b.y }; },
    (a) => ({ id: newId(), type: 'line', x1: a.x, y1: a.y, x2: a.x, y2: a.y, n: counts.line }));
  app.tools.curve = dragTool(
    (a, q, t) => {
      const b = lineEnd(a, q, t);
      // drawn with a gentle bow, so there is a curve to take hold of
      const bow = { x: (a.x + b.x) / 2 + (b.y - a.y) / 5, y: (a.y + b.y) / 2 - (b.x - a.x) / 5 };
      return { pts: [{ x: a.x, y: a.y }, bow, b] };
    },
    (a) => ({ id: newId(), type: 'curve', pts: [a, a, a].map((p) => ({ x: p.x, y: p.y })), n: counts.curve }),
    () => app.setTool('select'));              // straight on to its handles
  app.tools.circle = dragTool(
    (c, q, t) => ({ r: radius('circle', c, q, t) }),
    (c) => ({ id: newId(), type: 'circle', x: c.x, y: c.y, r: 0, n: counts.circle, rot: 0 }));
  app.tools.rect = dragTool(
    (c, q, t) => rectSize({ ...c, rot: 0 }, q, t, q.shift),
    (c) => ({ id: newId(), type: 'rect', x: c.x, y: c.y, w: 0, h: 0, n: counts.rect, rot: 0 }));

  /* ── selecting ────────────────────────────────────────────── */
  function hitItem(p) {
    const tol = view.px(HIT_PX);
    const { items } = store.doc;
    // loose nails first, or one lying on a pattern could never be picked
    const nail = items.findLast((it) => it.type === 'nail' && Math.hypot(p.x - it.x, p.y - it.y) <= tol);
    if (nail) return nail;
    for (const it of items.filter((o) => o.type !== 'nail').reverse()) {
      let d;
      if (it.type === 'line') d = segDist(p, { x: it.x1, y: it.y1 }, { x: it.x2, y: it.y2 });
      else if (it.type === 'curve') d = Math.min(...curvePath(it).map((a, k, c) => segDist(p, a, c[k + 1] || a)));
      else if (it.type === 'circle') d = Math.abs(Math.hypot(p.x - it.x, p.y - it.y) - it.r);
      else { const c = corners(it); d = Math.min(...c.map((a, k) => segDist(p, a, c[(k + 1) % 4]))); }
      if (d <= tol) return it;
    }
    return null;
  }

  /** Grips shown on a single selected pattern. */
  function handles(it) {
    if (it.type === 'nail') return [];
    const mid = { ...centreOf(it), kind: 'move' };
    if (it.type === 'line') return [{ x: it.x1, y: it.y1, kind: 'a' }, { x: it.x2, y: it.y2, kind: 'b' }, mid];
    if (it.type === 'curve') return [...it.pts.map((q, i) => ({ x: q.x, y: q.y, kind: i })), mid];
    if (it.type === 'circle') return [{ ...toBoard(it, 0, -it.r), kind: 'size' }, mid];
    return [...corners(it).map((c) => ({ ...c, kind: 'size' })), mid];
  }
  const hitHandle = (p) => {
    const it = only();
    return it && handles(it).find((h) => Math.hypot(p.x - h.x, p.y - h.y) <= view.px(HIT_PX + 1));
  };

  const editing = (move, extra) => {
    store.begin();
    return {
      ...extra, move: (q) => { move(q); store.touch(); },
      up: () => { mark = null; store.commit(); },
      cancel: () => { mark = null; store.cancel(); },
    };
  };

  function reshape(it, kind) {
    const t = snapTargets(new Set([it.id]));
    const wasSquare = it.type === 'rect' && Math.abs(it.w - it.h) < 0.01;
    return editing((q) => {
      if (it.type === 'curve') Object.assign(it.pts[kind], snapped(q, t));
      else if (kind === 'a') { const e = lineEnd({ x: it.x2, y: it.y2 }, q, t); it.x1 = e.x; it.y1 = e.y; }
      else if (kind === 'b') { const e = lineEnd({ x: it.x1, y: it.y1 }, q, t); it.x2 = e.x; it.y2 = e.y; }
      else if (it.type === 'circle') it.r = Math.max(0.1, radius('circle', it, q, t));
      else Object.assign(it, rectSize(it, q, t, !wasSquare || q.shift));
    }, { cursor: 'grabbing' });
  }

  /** Outermost points of a circle or upright rectangle: what can touch a guide. */
  function rim(it) {
    if (it.type !== 'circle' && (it.type !== 'rect' || it.rot % 90)) return [];
    const [a, b] = it.type === 'circle' ? [it.r, it.r] : [it.w / 2, it.h / 2];
    const mids = [[a, 0], [-a, 0], [0, b], [0, -b]].map(([dx, dy]) => (
      it.type === 'circle' ? { x: it.x + dx, y: it.y + dy } : toBoard(it, dx, dy)));
    return it.type === 'rect' ? [...corners(it), ...mids] : mids;
  }

  /** Move the selection; the grabbed item's own reference points do the snapping. */
  function drag(p, lead) {
    const t = snapTargets(sel);
    const moving = selected();
    const refs = [centreOf(lead)];
    if (lead.type === 'line') refs.push({ x: lead.x1, y: lead.y1 }, { x: lead.x2, y: lead.y2 });
    if (lead.type === 'curve') refs.push(...lead.pts.map((q) => ({ x: q.x, y: q.y })));
    const edges = rim(lead);
    let dx = 0, dy = 0;
    return editing((q) => {
      let nx = q.x - p.x, ny = q.y - p.y;
      if (q.shift) { if (Math.abs(nx) > Math.abs(ny)) ny = 0; else nx = 0; }
      mark = null;
      if (!q.alt && !q.shift) {
        for (const set of [refs, edges]) {      // the centre has first call
          if (mark) break;
          for (const r of set) {
            const s = snapPoint({ x: r.x + nx, y: r.y + ny }, view.px(SNAP_PX), t);
            if (s && (!mark || (s.point && !mark.point) || (s.point === mark.point && s.dist < mark.dist))) {
              mark = { ...s, dx: s.x - r.x, dy: s.y - r.y };
            }
          }
        }
        if (mark) { nx = mark.dx; ny = mark.dy; }
      }
      for (const it of moving) moveItem(it, nx - dx, ny - dy);
      dx = nx; dy = ny;
    }, { cursor: 'move' });
  }

  app.tools.select = {
    cursor: 'default',
    hoverCursor: (p) => (hitHandle(p) ? 'grab' : hitItem(p) ? 'move' : ''),
    hover: () => { mark = null; },
    down(p) {
      const h = hitHandle(p);
      if (h && h.kind !== 'move') return reshape(only(), h.kind);
      const it = h ? only() : hitItem(p);
      if (it) {
        // Shift+click adds to or takes out of the selection; Shift+drag moves it
        // in a straight line, so taking out has to wait for the release
        const had = sel.has(it.id);
        if (!had) app.select(p.shift ? [...sel, it.id] : [it.id]);
        // a click that wobbles should select, not shift the nail
        let g = null;
        return {
          cursor: 'move',
          move: (q) => {
            if (!g && Math.hypot(q.sx - p.sx, q.sy - p.sy) > CLICK_PX) g = drag(p, it);
            g?.move(q);
          },
          up: () => {
            if (g) g.up();
            else if (p.shift && had) app.select([...sel].filter((id) => id !== it.id));
          },
          cancel: () => g?.cancel(),
        };
      }
      const keep = p.shift ? [...sel] : [];
      app.select(keep);
      return {
        move: (q) => { band = { x0: Math.min(p.x, q.x), y0: Math.min(p.y, q.y), x1: Math.max(p.x, q.x), y1: Math.max(p.y, q.y) }; },
        up: () => {
          if (band) {
            const inside = store.doc.items.filter((o) => {
              const b = boundsOf([o]);
              return b.x0 >= band.x0 && b.x1 <= band.x1 && b.y0 >= band.y0 && b.y1 <= band.y1;
            });
            app.select([...keep, ...inside.map((o) => o.id)]);
          }
          band = null;
        },
        cancel: () => { band = null; },
      };
    },
  };

  /* ── commands on the selection ────────────────────────────── */
  app.commands = {
    remove() { store.edit((doc) => { doc.items = doc.items.filter((it) => !sel.has(it.id)); }); },
    duplicate() {
      const off = nudgeStep(store.doc.unit, true);
      const copies = selected().map((it) => ({ ...copyItem(it), id: newId() }));
      copies.forEach((it) => moveItem(it, off, off));
      store.edit((doc) => doc.items.push(...copies));
      app.select(copies.map((it) => it.id));
    },
    breakApart() {
      const loose = [];
      store.edit((doc) => {
        doc.items = doc.items.flatMap((it) => {
          if (!sel.has(it.id)) return [it];
          const nails = nailsOf(it).map((p) => ({ id: newId(), type: 'nail', x: p.x, y: p.y }));
          loose.push(...nails);
          return nails;
        });
      });
      app.select(loose.map((it) => it.id));
    },
    centre() {
      const items = selected();
      // one pattern has a true centre; an odd-sided circle's bounding box does not
      const b = boundsOf(items);
      const c = items.length === 1 ? centreOf(items[0]) : { x: (b.x0 + b.x1) / 2, y: (b.y0 + b.y1) / 2 };
      store.edit(() => items.forEach((it) => moveItem(it, -c.x, -c.y)));
    },
    nudge(dx, dy, big) {
      const s = nudgeStep(store.doc.unit, big);
      if (sel.size) store.edit(() => selected().forEach((it) => moveItem(it, dx * s, dy * s)));
    },
  };
  const { commands } = app;
  Object.assign(app.keys, {
    delete: commands.remove, backspace: commands.remove,
    'mod+d': () => sel.size && commands.duplicate(),
    'mod+a': () => { app.setTool('select'); app.select(store.doc.items.map((it) => it.id)); },
  });
  for (const [k, dx, dy] of [['left', -1, 0], ['right', 1, 0], ['up', 0, -1], ['down', 0, 1]]) {
    app.keys[`arrow${k}`] = (e) => commands.nudge(dx, dy, e.shiftKey);
  }

  /* ── tool rail ────────────────────────────────────────────── */
  const letters = { b: 'board', v: 'select', h: 'pan', n: 'nail', l: 'line', u: 'curve', c: 'circle', s: 'rect' };
  app.setTool = (name) => {
    view.cancelGesture();
    app.tool = name;
    mark = null;
    // a drawing tool shows the settings for the next pattern, not the last one
    if (name !== 'select') sel.clear();
    app.refresh();
    if (view.fitted) view.fit();
    view.updateCursor();
  };
  for (const [key, name] of Object.entries(letters)) app.keys[key] = () => app.setTool(name);
  for (const b of $$('#toolrail [data-tool]')) b.addEventListener('click', () => app.setTool(b.dataset.tool));
  app.panels.push(() => {
    // undo or delete may have taken selected items away
    const ids = new Set(store.doc.items.map((it) => it.id));
    for (const id of sel) if (!ids.has(id)) sel.delete(id);
    // the board, pictures and printing each keep their settings on their own tab
    for (const s of $$('#sidebar [data-tab]')) s.classList.toggle('hidden', s.dataset.tab !== app.tool);
    for (const b of $$('#toolrail [data-tool]')) {
      b.classList.toggle('is-active', b.dataset.tool === app.tool);
      b.setAttribute('aria-pressed', b.dataset.tool === app.tool);
    }
  });
  const escape = app.keys.escape;
  app.keys.escape = (e) => {
    if (view.gesture) escape(e);
    else if (sel.size) app.select([]);
    else app.setTool('select');
  };

  /* ── canvas ───────────────────────────────────────────────── */
  function outline(ctx, it) {
    ctx.beginPath();
    if (it.type === 'line') { ctx.moveTo(view.sx(it.x1), view.sy(it.y1)); ctx.lineTo(view.sx(it.x2), view.sy(it.y2)); }
    else if (it.type === 'curve') for (const p of curvePath(it)) ctx.lineTo(view.sx(p.x), view.sy(p.y));
    else if (it.type === 'circle') ctx.arc(view.sx(it.x), view.sy(it.y), it.r * view.scale, 0, 2 * Math.PI);
    else { corners(it).forEach((c) => ctx.lineTo(view.sx(c.x), view.sy(c.y))); ctx.closePath(); }
    ctx.stroke();
  }

  function tip(ctx, x, y, text) {
    ctx.font = '12px system-ui, sans-serif';
    const w = ctx.measureText(text).width + 14;
    const left = Math.min(x + 14, view.canvas.clientWidth - w - 6);
    const top = y > 42 ? y - 34 : y + 18;
    ctx.fillStyle = 'rgba(24,24,20,.88)';
    ctx.beginPath(); ctx.roundRect(left, top, w, 22, 5); ctx.fill();
    ctx.fillStyle = '#f4f2ed'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.fillText(text, left + 7, top + 11);
  }

  function describe(it) {
    const u = store.doc.unit, f = (mm) => fmtLen(mm, u);
    if (it.type === 'nail') return '';
    const size = it.type === 'line' ? f(Math.hypot(it.x2 - it.x1, it.y2 - it.y1))
      : it.type === 'curve' ? f(spacingOf(it) * (it.n - 1))
      : it.type === 'circle' ? `⌀ ${f(2 * it.r)}` : `${f(it.w)} × ${f(it.h)}`;
    return `${size}, ${it.n} nails, ${f(spacingOf(it))} apart`;
  }

  app.layers.push((ctx) => {
    const { doc } = store;
    const r = Math.max(2.5, (doc.print.dot / 2) * view.scale);   // printed size once zoomed in
    const all = draft ? [...doc.items, draft] : doc.items;
    for (const it of all) {
      const on = sel.has(it.id) || it === draft;
      if (it.type !== 'nail') {
        ctx.strokeStyle = on ? 'rgba(200,120,20,.9)' : 'rgba(60,58,48,.28)';
        ctx.lineWidth = on ? 1.5 : 1;
        outline(ctx, it);
      }
      ctx.fillStyle = on ? '#c87814' : NAIL_COLOUR;
      ctx.beginPath();
      for (const p of nailsOf(it)) {
        const x = view.sx(p.x), y = view.sy(p.y);
        ctx.moveTo(x + r, y);
        ctx.arc(x, y, r, 0, 2 * Math.PI);
      }
      ctx.fill();
    }

    const it = app.tool === 'select' && only();
    if (it) {
      ctx.lineWidth = 1.5; ctx.strokeStyle = '#c87814'; ctx.fillStyle = '#fff';
      for (const h of handles(it)) {
        const x = view.sx(h.x), y = view.sy(h.y);
        ctx.beginPath();
        if (h.kind === 'move') { ctx.moveTo(x - 6, y); ctx.lineTo(x + 6, y); ctx.moveTo(x, y - 6); ctx.lineTo(x, y + 6); }
        else { ctx.rect(x - 5, y - 5, 10, 10); ctx.fill(); }
        ctx.stroke();
      }
    }
    if (band) {
      ctx.strokeStyle = '#c87814'; ctx.fillStyle = 'rgba(200,120,20,.1)'; ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.rect(view.sx(band.x0), view.sy(band.y0), (band.x1 - band.x0) * view.scale, (band.y1 - band.y0) * view.scale);
      ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
    }
    if (mark && view.pointer) {
      ctx.strokeStyle = '#d0317a'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(view.sx(mark.x), view.sy(mark.y), 7, 0, 2 * Math.PI); ctx.stroke();
    }
    const live = draft || (view.gesture && app.tool === 'select' && only());
    const text = [live && describe(live), mark && `snap: ${mark.label}`].filter(Boolean).join('  ·  ');
    if (text && view.pointer) tip(ctx, view.pointer.sx, view.pointer.sy, text);
  });
}
