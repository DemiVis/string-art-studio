/* The design document: defaults, validation, undo/redo and autosave.
 *
 * Coordinates are millimetres from the centre of the board, x right, y down,
 * so resizing the board leaves everything where it was relative to the centre. */

import { clamp } from '../util.js';
import { IN } from './units.js';

export const DOC_KIND = 'string-art-nail-pattern';
export const MAX_BOARD = 5000;
const HISTORY = 200;

export function blankDoc() {
  return {
    unit: 'in',
    board: { shape: 'square', w: 12 * IN, h: 12 * IN },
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
