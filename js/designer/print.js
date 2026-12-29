/* Printing at real size: laying sheets of paper over the board, and building
 * the pages the browser's own print dialog receives. */

import { $, $$, clamp, toast } from '../util.js';
import { uniqueNails } from './patterns.js';
import { guideCurves } from './snap.js';
import { MAX_MARGIN, MAX_OVERLAP, PAPERS } from './store.js';
import { IN, fmtLen, lenValue, parseLen } from './units.js';

const FOOT = 9;                 // mm kept at the foot of each sheet for the check bar
const CLICK_PX = 4;
const PIC_DPI = 150, PIC_BUDGET = 150e6;   // picture sharpness; pixels in one print job
const TICK = 2 * IN;              // spacing of the matching crosses along a seam

/* ── layout ─────────────────────────────────────────────────── */
/** First and last sheet needed along one axis, and where sheet 0 starts.
 *  With no offset the sheets are centred on the board. */
function span(length, usable, overlap, offset) {
  const step = usable - overlap, e = 1e-6;
  const n = Math.max(1, Math.ceil((length - overlap) / step - e));
  const start = -(n * step + overlap) / 2 + offset;
  const first = Math.floor((-length / 2 - start) / step + e);
  const last = Math.max(first, Math.ceil((length / 2 - usable - start) / step - e));
  return { step, start, first, last };
}

/** Row letters: A…Z, then AA, AB… */
const rowName = (i) => (i >= 26 ? rowName(Math.floor(i / 26) - 1) : '') + String.fromCharCode(65 + (i % 26));

/** Sheets covering the board. Tile positions are the printable area, in board mm. */
export function sheetLayout(doc) {
  const { board, print: p } = doc;
  const size = PAPERS[p.paper].mm;
  const [W, H] = p.orient === 'landscape' ? [size[1], size[0]] : size;
  // `fix` enlarges the drawing for a printer that shrinks it
  const w = (W - 2 * p.margin) / p.fix, h = (H - 2 * p.margin - FOOT) / p.fix;
  // room for a whole mark on a nail right at the edge
  const X = span(board.w + p.dot, w, p.overlap, p.offX), Y = span(board.h + p.dot, h, p.overlap, p.offY);
  // sheets switched off only mean something for the grid they were picked on
  const grid = [w, h, p.overlap, board.w, board.h].map((v) => v.toFixed(2)).join();
  const off = new Set(p.skip.grid === grid ? p.skip.sheets : []);
  const tiles = [];
  for (let r = Y.first; r <= Y.last; r++) {
    for (let c = X.first; c <= X.last; c++) {
      const key = `${c},${r}`;
      tiles.push({
        key, x: X.start + c * X.step, y: Y.start + r * Y.step,
        name: rowName(r - Y.first) + (c - X.first + 1), on: !off.has(key),
      });
    }
  }
  // seams run down the middle of each overlap
  const seams = (S, usable) => Array.from({ length: S.last - S.first },
    (_, i) => S.start + (S.first + i) * S.step + usable - p.overlap / 2);
  return {
    W, H, w, h, grid, tiles, cols: X.last - X.first + 1, rows: Y.last - Y.first + 1,
    seamX: seams(X, w), seamY: seams(Y, h),
  };
}

const holds = (L, t, n) => n.x >= t.x && n.x <= t.x + L.w && n.y >= t.y && n.y <= t.y + L.h;

/* ── pages ──────────────────────────────────────────────────── */
const f = (v) => +v.toFixed(3);

function nailMark(style, x, y, d) {
  const r = d / 2, dot = (q) => `<circle cx="${f(x)}" cy="${f(y)}" r="${f(q)}" class="fill"/>`;
  if (style === 'dot') return dot(r);
  if (style === 'ring') return `<circle cx="${f(x)}" cy="${f(y)}" r="${f(r)}"/>${dot(0.25)}`;
  return `<path d="M${f(x - r)} ${f(y)}h${f(d)}M${f(x)} ${f(y - r)}v${f(d)}"/>`;
}

const curvePath = (c) => (c.r
  ? `<circle cx="${f(c.x)}" cy="${f(c.y)}" r="${f(c.r)}"/>`
  : `<path d="M${f(c.x1)} ${f(c.y1)}L${f(c.x2)} ${f(c.y2)}"/>`);

/** Length of the check bar in the document's unit. */
const barLength = (unit) => (unit === 'in' ? 4 * IN : 100);

/** One SVG per sheet that is switched on, sized in real millimetres. */
export function buildSheets(doc) {
  const { board, guides, unit, print: p } = doc;
  const L = sheetLayout(doc), m = p.margin, k = p.fix;
  const nails = uniqueNails(doc.items);
  const bar = barLength(unit) * k;

  // lines shared by every sheet; each sheet clips out its own part
  const base = [];
  if (p.outline) {
    base.push(board.shape === 'circle'
      ? `<circle cx="0" cy="0" r="${f(board.w / 2)}"/>`
      : `<rect x="${f(-board.w / 2)}" y="${f(-board.h / 2)}" width="${f(board.w)}" height="${f(board.h)}"/>`);
  }
  if (p.centre) base.push('<path d="M-6 0h12M0 -6v12"/>');
  if (p.guides) {
    base.push(`<g stroke-dasharray="4 2" stroke-width=".2">${guides.flatMap((g) => guideCurves(g, board)).map(curvePath).join('')}</g>`);
  }
  const x0 = L.tiles[0].x, y0 = L.tiles[0].y;
  const x1 = L.tiles.at(-1).x + L.w, y1 = L.tiles.at(-1).y + L.h;
  const crosses = [];
  for (const x of L.seamX) {
    base.push(`<path d="M${f(x)} ${f(y0)}V${f(y1)}" stroke-dasharray="1.5 2.5" stroke-width=".15"/>`);
    for (let y = Math.ceil(y0 / TICK) * TICK; y < y1; y += TICK) crosses.push(`M${f(x - 3)} ${f(y)}h6`);
  }
  for (const y of L.seamY) {
    base.push(`<path d="M${f(x0)} ${f(y)}H${f(x1)}" stroke-dasharray="1.5 2.5" stroke-width=".15"/>`);
    for (let x = Math.ceil(x0 / TICK) * TICK; x < x1; x += TICK) crosses.push(`M${f(x)} ${f(y - 3)}v6`);
  }
  if (crosses.length) base.push(`<path d="${crosses.join('')}" stroke-width=".2"/>`);
  const shared = base.join('');

  return L.tiles.filter((t) => t.on).map((t, i) => {
    const marks = nails
      .filter((n) => n.x > t.x - p.dot && n.x < t.x + L.w + p.dot && n.y > t.y - p.dot && n.y < t.y + L.h + p.dot)
      .map((n) => nailMark(p.mark, n.x, n.y, p.dot)).join('');
    const fy = L.H - m - 5;
    return `<div class="sheet"><svg xmlns="http://www.w3.org/2000/svg" width="${L.W}mm" height="${L.H}mm" viewBox="0 0 ${L.W} ${L.H}" fill="none" stroke="${p.color}" stroke-width=".3">
<style>.fill{fill:${p.color};stroke:none}</style>
<clipPath id="sheet${i}"><rect x="${f(m)}" y="${f(m)}" width="${f(L.w * k)}" height="${f(L.h * k)}"/></clipPath>
<g clip-path="url(#sheet${i})"><g transform="translate(${f(m)} ${f(m)}) scale(${k}) translate(${-t.x} ${-t.y})">${shared}${marks}</g></g>
<path d="M${f(m + 0.2)} ${f(fy - 2)}v4M${f(m + 0.2)} ${f(fy)}h${f(bar)}m0 -2v4M${f(m + 0.2 + bar / 2)} ${f(fy - 1)}v2"/>
<g class="fill" font-family="sans-serif" font-size="2.7"><text x="${f(m + 0.2)}" y="${f(fy + 4.6)}">This bar must measure ${fmtLen(barLength(unit), unit)}</text>
<text x="${f(m + bar + 4)}" y="${f(fy + 0.9)}">Sheet ${t.name}, ${L.rows} down × ${L.cols} across</text></g>
</svg></div>`;
  });
}

/* ── tool and panel ─────────────────────────────────────────── */
export function setupPrint(app) {
  const { store, view } = app;
  let cache = { version: -1, layout: null };
  const layout = () => {
    if (cache.version !== store.version) cache = { version: store.version, layout: sheetLayout(store.doc) };
    return cache.layout;
  };
  const setSkip = (sheets) => store.edit(({ print }) => { print.skip = { grid: layout().grid, sheets }; });
  const skipped = () => layout().tiles.filter((t) => !t.on).map((t) => t.key);

  /** Fill the hidden print area. Runs before every print, Ctrl+P included. */
  function prepare() {
    const { W, H } = layout();
    // inches where the paper is defined in inches, so the dialog finds it by name
    const len = PAPERS[store.doc.print.paper].inch ? (v) => `${f(v / IN)}in` : (v) => `${v}mm`;
    $('#pageStyle').textContent = `@page{size:${len(W)} ${len(H)};margin:0}
.sheet{width:${W}mm;height:${H - 0.3}mm}`;      // a hair short, or rounding adds blank pages
    $('#printArea').innerHTML = buildSheets(store.doc).join('');
    if (store.doc.print.pictures && store.doc.images.some((o) => o.visible)) layPictures();
  }

  /** Put the pictures under the marks, on the board only. They go in as canvases
   *  because an <img> added now could still be loading when the page prints. */
  function layPictures() {
    const { board, print: p } = store.doc, L = layout();
    const on = L.tiles.filter((t) => t.on);
    const w = L.w * p.fix, h = L.h * p.fix;    // on paper
    const dots = Math.min(PIC_DPI / IN, Math.sqrt(PIC_BUDGET / (on.length * w * h)));   // px per mm
    $$('#printArea .sheet').forEach((sheet, i) => {
      const c = document.createElement('canvas'), ctx = c.getContext('2d', { willReadFrequently: true });
      c.width = Math.round(w * dots); c.height = Math.round(h * dots);
      c.style.cssText = `left:${p.margin}mm;top:${p.margin}mm;width:${w}mm;height:${h}mm`;
      const s = c.width / L.w, ox = -on[i].x * s, oy = -on[i].y * s;
      ctx.beginPath();
      if (board.shape === 'circle') ctx.arc(ox, oy, (board.w / 2) * s, 0, 2 * Math.PI);
      else ctx.rect(ox - (board.w / 2) * s, oy - (board.h / 2) * s, board.w * s, board.h * s);
      ctx.clip();
      app.drawPictures(ctx, s, ox, oy);
      // Chrome replays drawing done while printing about 2% too small, out of
      // line with the nails; as plain pixels the canvas keeps its size
      ctx.putImageData(ctx.getImageData(0, 0, c.width, c.height), 0, 0);
      sheet.prepend(c);
    });
  }
  window.addEventListener('beforeprint', prepare);
  // free the pages (pictures make them large) once the user is back on this one;
  // some browsers announce afterprint while they are still reading them
  window.addEventListener('pointerdown', () => $('#printArea').replaceChildren());

  /* canvas */
  app.layers.push((ctx) => {
    if (app.tool !== 'print') return;
    const L = layout(), s = view.scale;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    for (const t of L.tiles) {
      const x = view.sx(t.x), y = view.sy(t.y), w = L.w * s, h = L.h * s;
      ctx.fillStyle = t.on ? 'rgba(43,110,200,.07)' : 'rgba(90,88,80,.38)';
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = t.on ? 'rgba(43,110,200,.85)' : 'rgba(90,88,80,.6)';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x, y, w, h);
      ctx.font = `600 ${clamp(w / 6, 12, 40)}px system-ui, sans-serif`;
      ctx.fillStyle = t.on ? 'rgba(43,110,200,.55)' : '#fff';
      ctx.fillText(t.on ? t.name : 'off', x + w / 2, y + h / 2);
    }
    ctx.strokeStyle = 'rgba(43,110,200,.85)'; ctx.lineWidth = 1; ctx.setLineDash([3, 4]);
    const a = L.tiles[0], b = L.tiles.at(-1);
    ctx.beginPath();
    for (const x of L.seamX) { ctx.moveTo(view.sx(x), view.sy(a.y)); ctx.lineTo(view.sx(x), view.sy(b.y + L.h)); }
    for (const y of L.seamY) { ctx.moveTo(view.sx(a.x), view.sy(y)); ctx.lineTo(view.sx(b.x + L.w), view.sy(y)); }
    ctx.stroke();
  });

  /** Sheet under a point; in an overlap, the one whose middle is nearer. */
  const tileAt = (p) => {
    const L = layout();
    const far = (t) => Math.hypot(p.x - t.x - L.w / 2, p.y - t.y - L.h / 2);
    return L.tiles.filter((t) => p.x >= t.x && p.x <= t.x + L.w && p.y >= t.y && p.y <= t.y + L.h)
      .sort((a, b) => far(a) - far(b))[0];
  };

  app.tools.print = {
    cursor: 'move',
    extent() {
      const L = layout(), a = L.tiles[0], b = L.tiles.at(-1);
      return {
        w: 2 * Math.max(-a.x, b.x + L.w),
        h: 2 * Math.max(-a.y, b.y + L.h),
      };
    },
    down(p) {
      if (!tileAt(p)) return null;             // off the paper: pan
      const { print } = store.doc;
      const { offX, offY } = print;
      let moved = false;
      store.begin();
      return {
        move: (q) => {
          moved ||= Math.hypot(q.sx - p.sx, q.sy - p.sy) > CLICK_PX;
          if (!moved) return;
          print.offX = offX + q.x - p.x; print.offY = offY + q.y - p.y;
          store.touch();
        },
        up: () => {
          store.commit();
          if (moved) return;
          const { key } = tileAt(p), off = skipped();
          setSkip(off.includes(key) ? off.filter((o) => o !== key) : [...off, key]);
        },
        cancel: () => store.cancel(),
      };
    },
  };
  app.keys.p = () => app.setTool('print');

  /* panel */
  $('#printNow').addEventListener('click', () => window.print());
  // the header button shows the sheets first, then prints them
  $('#btnPrint').addEventListener('click', () => {
    if (app.tool === 'print') window.print(); else app.setTool('print');
  });
  $('#printCentre').addEventListener('click', () =>
    store.edit(({ print }) => { print.offX = print.offY = 0; }));
  $('#printAll').addEventListener('click', () => setSkip([]));
  $('#printEmpty').addEventListener('click', () => {
    const L = layout(), nails = uniqueNails(store.doc.items);
    setSkip(L.tiles.filter((t) => !nails.some((n) => holds(L, t, n))).map((t) => t.key));
  });

  $('#print-paper').replaceChildren(...Object.entries(PAPERS).map(([k, v]) => new Option(v.name, k)));
  for (const k of ['paper', 'orient', 'mark', 'color']) {
    $(`#print-${k}`).addEventListener('change', (e) => store.edit(({ print }) => { print[k] = e.target.value; }));
  }
  for (const b of $$('#printInks [data-ink]')) {
    b.addEventListener('click', () => store.edit(({ print }) => { print.color = b.dataset.ink; }));
  }
  for (const k of ['outline', 'centre', 'guides', 'pictures']) {
    $(`#print-${k}`).addEventListener('change', (e) => store.edit(({ print }) => { print[k] = e.target.checked; }));
  }
  const lengths = { margin: [0, MAX_MARGIN], overlap: [0, MAX_OVERLAP], dot: [0.3, 20] };
  for (const [k, [lo, hi]] of Object.entries(lengths)) {
    $(`#print-${k}`).addEventListener('change', (e) => {
      const v = parseLen(e.target.value, store.doc.unit);
      if (isFinite(v)) store.edit(({ print }) => { print[k] = clamp(v, lo, hi); });
      else { app.badLength(); paint(); }
    });
  }
  $('#printBar').addEventListener('change', (e) => {
    const { unit, print } = store.doc;
    const v = parseLen(e.target.value, unit), fix = (print.fix * barLength(unit)) / v;
    e.target.value = '';
    if (!isFinite(v)) { app.badLength(); return; }
    if (!(fix > 0.9 && fix < 1.1)) {
      toast('That is more than 10% off. Set the print dialog to 100% scale first.', 5000);
      return;
    }
    store.edit(() => { print.fix = fix; });
  });
  $('#printUnfix').addEventListener('click', () => store.edit(({ print }) => { print.fix = 1; }));

  function paint() {
    const { print: p, unit } = store.doc;
    const header = $('#btnPrint');
    header.disabled = false;
    header.textContent = 'Print…';
    if (app.tool !== 'print') return;
    const L = layout(), n = L.tiles.filter((t) => t.on).length;
    for (const k of ['paper', 'orient', 'mark', 'color']) $(`#print-${k}`).value = p[k];
    for (const k of ['outline', 'centre', 'guides', 'pictures']) $(`#print-${k}`).checked = p[k];
    for (const k of Object.keys(lengths)) $(`#print-${k}`).value = lenValue(p[k], unit);
    for (const b of $$('#printInks [data-ink]')) b.classList.toggle('is-active', b.dataset.ink === p.color);
    for (const b of [header, $('#printNow')]) {
      b.textContent = n === 1 ? 'Print 1 sheet…' : `Print ${n} sheets…`;
      b.disabled = !n;
    }
    const used = L.tiles.filter((t) => t.on);
    const lost = uniqueNails(store.doc.items).filter((q) => !used.some((t) => holds(L, t, q))).length;
    $('#printLost').textContent = lost
      ? `${lost === 1 ? '1 nail is' : `${lost} nails are`} not on any sheet being printed.` : '';
    $('#printLost').classList.toggle('hidden', !lost);
    $('#printMarginNote').classList.toggle('hidden', p.margin >= 6);
    $('#printBarLabel').textContent = `Check bar measured (${fmtLen(barLength(unit), unit)} is right)`;
    $('#printFixed').classList.toggle('hidden', p.fix === 1);
    $('#printFixOut').textContent = `Printing at ${(p.fix * 100).toFixed(1)}% to correct for your printer.`;
  }
  app.panels.push(paint);
}
