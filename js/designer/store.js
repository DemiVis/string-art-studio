/* The design document: defaults, validation, undo/redo and autosave.
 *
 * Coordinates are millimetres from the centre of the board, x right, y down,
 * so resizing the board leaves everything where it was relative to the centre. */

import { clamp } from '../util.js';
import { MAX_NAILS, minNails, newId } from './patterns.js';
import { IN } from './units.js';

export const DOC_KIND = 'string-art-nail-pattern';
export const MAX_BOARD = 5000;
export const MIN_IMAGE = 2, MAX_IMAGES = 3;
export const MAX_MARGIN = 40, MAX_OVERLAP = 50;
/** Paper sizes, portrait. */
export const PAPERS = {
  letter: { name: 'Letter (8.5 × 11″)', mm: [8.5 * IN, 11 * IN], inch: true },
  legal: { name: 'Legal (8.5 × 14″)', mm: [8.5 * IN, 14 * IN], inch: true },
  tabloid: { name: 'Tabloid (11 × 17″)', mm: [11 * IN, 17 * IN], inch: true },
  a4: { name: 'A4', mm: [210, 297] },
  a3: { name: 'A3', mm: [297, 420] },
};
const HISTORY = 200;

export function blankDoc() {
  return {
    unit: 'in',
    board: { shape: 'square', w: 12 * IN, h: 12 * IN },
    items: [],
    guides: [],
    images: [],                // bottom to top: { id, name, src, x, y, w, h, rot, opacity, visible }
    snap: { board: true, guides: true, nails: true },
    print: {
      paper: 'letter', orient: 'portrait',
      margin: IN / 2,          // clear of what any ordinary printer cannot reach
      overlap: IN / 2,
      offX: 0, offY: 0,        // sheets moved from centred on the board
      skip: { grid: '', sheets: [] },
      color: '#000000', mark: 'dot', dot: 2,
      outline: true, centre: true, guides: false, pictures: false,
      fix: 1,                  // scale correction for the user's printer
    },
  };
}

/* ── validation ─────────────────────────────────────────────── */
const num = (v, lo, hi, dflt) =>
  (typeof v === 'number' && isFinite(v) ? clamp(v, lo, hi) : dflt);
const oneOf = (v, list, dflt) => (list.includes(v) ? v : dflt);

/** Rebuild a document from untrusted JSON, keeping only known, sane values. */
export function sanitize(raw) {
  const doc = blankDoc();
  const r = raw && typeof raw === 'object' ? raw : {};
  doc.unit = oneOf(r.unit, ['in', 'mm'], doc.unit);

  const b = r.board || {};
  doc.board.shape = oneOf(b.shape, ['square', 'rect', 'circle'], doc.board.shape);
  doc.board.w = num(b.w, 1, MAX_BOARD, doc.board.w);
  doc.board.h = doc.board.shape === 'rect' ? num(b.h, 1, MAX_BOARD, doc.board.h) : doc.board.w;

  // ids are reissued: they only have to be unique within this document
  const pos = (v) => num(v, -MAX_BOARD, MAX_BOARD, 0);
  const size = (v) => num(v, 0.1, 2 * MAX_BOARD, 10);
  const list = (v) => (Array.isArray(v) ? v.filter((x) => x && typeof x === 'object') : []);
  for (const it of list(r.items)) {
    const id = newId(), { type } = it;
    if (type === 'nail') { doc.items.push({ id, type, x: pos(it.x), y: pos(it.y) }); continue; }
    if (!['line', 'curve', 'circle', 'rect'].includes(type)) continue;
    const n = Math.round(num(it.n, minNails(type), MAX_NAILS, 12));
    if (type === 'line') {
      doc.items.push({ id, type, x1: pos(it.x1), y1: pos(it.y1), x2: pos(it.x2), y2: pos(it.y2), n });
      continue;
    }
    if (type === 'curve') {
      const pts = list(it.pts).slice(0, 4).map((q) => ({ x: pos(q.x), y: pos(q.y) }));
      if (pts.length > 2) doc.items.push({ id, type, pts, n });
      continue;
    }
    const at = { id, type, x: pos(it.x), y: pos(it.y), n, rot: num(it.rot, -360, 360, 0) };
    doc.items.push(type === 'circle' ? { ...at, r: size(it.r) } : { ...at, w: size(it.w), h: size(it.h) });
  }
  for (const g of list(r.guides)) {
    doc.guides.push({
      id: newId(), d: num(g.d, 0.1, MAX_BOARD, 10),
      side: oneOf(g.side, ['all', 'left', 'right', 'top', 'bottom'], 'all'),
    });
  }
  // files saved before there could be several hold a single `image`
  for (const im of list(r.images || [r.image])) {
    if (doc.images.length === MAX_IMAGES) break;
    if (typeof im.src !== 'string' || !/^data:image\/(png|jpeg);base64,/.test(im.src)) continue;
    const side = (v) => num(v, MIN_IMAGE, 4 * MAX_BOARD, doc.board.w);
    doc.images.push({
      id: newId(), name: typeof im.name === 'string' ? im.name.slice(0, 200) : 'Picture', src: im.src, x: pos(im.x), y: pos(im.y), w: side(im.w), h: side(im.h),
      rot: num(im.rot, -180, 180, 0), opacity: num(im.opacity, 0.05, 1, 0.4), visible: im.visible !== false,
    });
  }
  for (const k of Object.keys(doc.snap)) doc.snap[k] = r.snap?.[k] !== false;

  const p = r.print || {}, out = doc.print;
  out.paper = oneOf(p.paper, Object.keys(PAPERS), out.paper);
  out.orient = oneOf(p.orient, ['portrait', 'landscape'], out.orient);
  out.mark = oneOf(p.mark, ['dot', 'ring', 'cross'], out.mark);
  out.margin = num(p.margin, 0, MAX_MARGIN, out.margin);
  out.overlap = num(p.overlap, 0, MAX_OVERLAP, out.overlap);
  out.offX = pos(p.offX); out.offY = pos(p.offY);
  out.dot = num(p.dot, 0.3, 20, out.dot);
  out.fix = num(p.fix, 0.8, 1.25, 1);
  // goes into markup, so nothing but a plain colour gets through
  if (typeof p.color === 'string' && /^#[0-9a-f]{6}$/i.test(p.color)) out.color = p.color.toLowerCase();
  for (const k of ['outline', 'centre', 'guides', 'pictures']) if (typeof p[k] === 'boolean') out[k] = p[k];
  if (Array.isArray(p.skip?.sheets)) {
    const text = (v) => typeof v === 'string';
    out.skip = { grid: text(p.skip.grid) ? p.skip.grid : '', sheets: p.skip.sheets.filter(text) };
  }
  return doc;
}

/* ── store ──────────────────────────────────────────────────── */
/** Copies the document without duplicating strings (they are immutable). */
const clone = (v) => {
  if (Array.isArray(v)) return v.map(clone);
  if (v && typeof v === 'object') {
    return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, clone(x)]));
  }
  return v;
};

const same = (a, b) => {
  if (a === b) return true;
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false;
  const ka = Object.keys(a);
  return ka.length === Object.keys(b).length && ka.every((k) => same(a[k], b[k]));
};

export class Store {
  constructor(onChange) {
    this.doc = blankDoc();
    this.version = 0;          // bumped on every change, for caches
    this.onChange = onChange;
    this._undo = [];
    this._redo = [];
    this._before = null;
  }

  get changing() { return !!this._before; }
  get canUndo() { return this._undo.length > 0; }
  get canRedo() { return this._redo.length > 0; }

  /** Start a change that may take many steps (a drag, a slider). */
  begin() { if (!this._before) this._before = clone(this.doc); }

  /** Something moved mid-change: redraw, but record nothing yet. */
  touch() { this.version++; this.onChange(false); }

  /** Finish a change as a single undo step. */
  commit() {
    const before = this._before;
    this._before = null;
    if (before && !same(before, this.doc)) {
      this._undo.push(before);
      if (this._undo.length > HISTORY) this._undo.shift();
      this._redo = [];
    }
    this.version++;
    this.onChange(true);
  }

  cancel() {
    if (this._before) this.doc = this._before;
    this._before = null;
    this.version++;
    this.onChange(true);
  }

  edit(fn) { this.begin(); fn(this.doc); this.commit(); }

  undo() { this._step(this._undo, this._redo); }
  redo() { this._step(this._redo, this._undo); }
  _step(from, to) {
    if (this._before || !from.length) return;
    to.push(this.doc);
    this.doc = from.pop();
    this.version++;
    this.onChange(true);
  }

  replace(doc) { this.edit(() => { this.doc = doc; }); }
}

/* ── autosave ───────────────────────────────────────────────── */
/* IndexedDB rather than localStorage: a tracing photo outgrows its quota. */
const DB = 'stringart.designer', TABLE = 'docs', KEY = 'current';

function table(mode, fn) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open(DB, 1);
    open.onupgradeneeded = () => open.result.createObjectStore(TABLE);
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const tx = open.result.transaction(TABLE, mode);
      const req = fn(tx.objectStore(TABLE));
      tx.oncomplete = () => { open.result.close(); resolve(req.result); };
      tx.onerror = tx.onabort = () => { open.result.close(); reject(tx.error); };
    };
  });
}

export const loadAutosave = () => table('readonly', (t) => t.get(KEY));
export const writeAutosave = (doc) => table('readwrite', (t) => t.put(doc, KEY));
