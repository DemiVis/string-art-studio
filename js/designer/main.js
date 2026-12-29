/* Nail Pattern Designer: start-up, files, shortcuts and the status bar. */

import { $, FILE_TYPES, saveBlob, toast } from '../util.js';
import { drawBoard, setupBoard } from './board.js';
import { drawGuides, setupGuides } from './guides.js';
import { setupImage } from './image.js';
import { setupInspector } from './inspector.js';
import { setupPrint } from './print.js';
import { DOC_KIND, Store, blankDoc, loadAutosave, sanitize, writeAutosave } from './store.js';
import { setupTools } from './tools.js';
import { fmtLen } from './units.js';
import { View } from './view.js';

const app = {
  tool: 'select',
  sel: new Set(),            // ids of the selected items
  counts: { line: 10, curve: 12, circle: 24, rect: 20 },   // nails in the next pattern drawn
  tools: { pan: { cursor: 'grab' }, board: { cursor: 'grab' } },
  layers: [drawBoard, drawGuides],       // drawn bottom to top
  panels: [],                // repainted whenever the document or selection changes
  keys: {},                  // single-key shortcuts
  epoch: 0,                  // moves on with New and Open, so late pictures are dropped
  theme: {},
  badLength: () => toast('That is not a usable length. Try 3.5, 3 1/2 or 90mm.'),
  refresh,
  onDraw: paintStatus,
};

let saveTimer = 0, fittedTo = '';
app.store = new Store((done) => {
  refresh();
  if (!done) return;
  clearTimeout(saveTimer);
  saveTimer = setTimeout(autosave, 400);
});
app.view = new View($('#board'), app);

function refresh() {
  for (const paint of app.panels) paint();
  const { w, h } = app.store.doc.board;
  if (app.view.fitted && fittedTo !== `${w} ${h}`) {   // e.g. undoing a resize
    fittedTo = `${w} ${h}`;
    app.view.fit();
  }
  app.view.redraw();
}

/* ── theme ──────────────────────────────────────────────────── */
function readTheme() {
  const css = getComputedStyle(document.documentElement);
  app.theme = { ink2: css.getPropertyValue('--ink-2'), accent: css.getPropertyValue('--accent') };
  app.view.redraw();
}
matchMedia('(prefers-color-scheme:light)').addEventListener('change', readTheme);

/* ── status bar ─────────────────────────────────────────────── */
function paintStatus() {
  const { view, store } = app;
  const p = view.pointer, u = store.doc.unit;
  $('#statPos').textContent = p
    ? `${fmtLen(p.x, u)} right, ${fmtLen(-p.y, u)} up from centre` : '—';
  $('#zoomOut').textContent = view.percent + '%';
}

/* ── files ──────────────────────────────────────────────────── */
let warned = false;
async function autosave() {
  if (!saveTimer) return;            // nothing new; another tab may have saved since
  clearTimeout(saveTimer);
  saveTimer = 0;
  try { await writeAutosave(app.store.doc); }
  catch {
    if (!warned) toast('This browser is not keeping your work between visits. Use Save.', 6000);
    warned = true;
  }
}

async function save() {
  const body = JSON.stringify({ kind: DOC_KIND, version: 1, ...app.store.doc });
  const name = await saveBlob(new Blob([body], { type: 'application/json' }),
    'nail-pattern.json', { id: 'sa-pattern', types: FILE_TYPES.json });
  if (name) toast(`Saved ${name}`);
}

async function open(file) {
  let raw = null;
  try { raw = JSON.parse(await file.text()); } catch { /* reported below */ }
  if (raw?.kind !== DOC_KIND) { toast(`${file.name} is not a saved nail pattern.`, 5000); return; }
  app.epoch++;
  const doc = sanitize(raw);
  doc.print.fix = app.store.doc.print.fix;     // belongs to this printer, not to the file
  app.store.replace(doc);
  app.view.fit();
  toast(`Opened ${file.name}`);
}

/** Dropped files: a saved pattern is opened, anything else is a picture to trace. */
function wireDrop() {
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    const files = [...e.dataTransfer.files];
    if (!files.length) return;
    if (/\.json$/i.test(files[0].name)) open(files[0]);
    else app.loadImages(files);
  });
}

function wireFiles() {
  wireDrop();
  $('#btnNew').addEventListener('click', () => {
    app.epoch++;
    const { unit, print } = app.store.doc, fresh = blankDoc();
    const { offX, offY, skip } = fresh.print;  // the printer is still the same one
    app.store.replace({ ...fresh, unit, print: { ...print, offX, offY, skip } });
    app.setTool('board');
    app.view.fit();
    toast('New pattern. Undo brings the old one back.');
  });
  $('#btnOpen').addEventListener('click', () => $('#fileOpen').click());
  $('#fileOpen').addEventListener('change', (e) => {
    if (e.target.files[0]) open(e.target.files[0]);
    e.target.value = '';                     // re-picking the same file must re-fire
  });
  $('#btnSave').addEventListener('click', save);
  $('#btnUndo').addEventListener('click', () => app.store.undo());
  $('#btnRedo').addEventListener('click', () => app.store.redo());
  app.panels.push(() => {
    $('#btnUndo').disabled = !app.store.canUndo;
    $('#btnRedo').disabled = !app.store.canRedo;
  });
}

/* ── zoom and keyboard ──────────────────────────────────────── */
function wireKeys() {
  const { view, store } = app;
  $('#btnZoomIn').addEventListener('click', () => view.zoomBy(1.25));
  $('#btnZoomOut').addEventListener('click', () => view.zoomBy(0.8));
  $('#btnFit').addEventListener('click', () => view.fit());
  Object.assign(app.keys, {
    f: () => view.fit(),
    '+': () => view.zoomBy(1.25), '=': () => view.zoomBy(1.25), '-': () => view.zoomBy(0.8),
    'mod+z': () => store.undo(), 'mod+shift+z': () => store.redo(), 'mod+y': () => store.redo(),
    'mod+s': save, 'mod+o': () => $('#fileOpen').click(),
    escape: () => view.cancelGesture(),
  });

  window.addEventListener('keydown', (e) => {
    if (e.altKey || e.defaultPrevented) return;
    const typing = e.target.matches('input:not([type=checkbox]):not([type=range]), textarea');
    const filing = (e.ctrlKey || e.metaKey) && ['s', 'o'].includes(e.key.toLowerCase());
    if (typing && !filing) return;
    if (e.target.matches('select') && !(e.ctrlKey || e.metaKey)) return;   // letters pick an option
    if (filing) document.activeElement.blur();   // take in a half-typed value first
    if (e.key === ' ' && !e.target.matches('button, input')) {
      e.preventDefault();
      view.setSpace(true);
      return;
    }
    const mod = e.ctrlKey || e.metaKey;
    const key = e.key.toLowerCase();
    const hit = app.keys[(mod ? 'mod+' : '') + (mod && e.shiftKey ? 'shift+' : '') + key];
    if (!hit || (view.gesture && key !== 'escape')) return;
    // focused sliders use the arrow keys themselves
    if (e.target.matches('input[type=range]') && key.startsWith('arrow')) return;
    e.preventDefault();
    hit(e);
  });
  // a menu picked from with the mouse keeps the focus, and with it every letter key
  let byMouse = false;
  $('#sidebar').addEventListener('pointerdown', () => { byMouse = true; });
  $('#sidebar').addEventListener('keydown', () => { byMouse = false; });
  $('#sidebar').addEventListener('change', (e) => { if (byMouse && e.target.matches('select')) e.target.blur(); });
  window.addEventListener('keyup', (e) => { if (e.key === ' ') view.setSpace(false); });
  window.addEventListener('blur', () => view.setSpace(false));
}

/* ── boot ───────────────────────────────────────────────────── */
async function init() {
  wireFiles();
  wireKeys();
  setupTools(app);
  setupInspector(app);
  setupBoard(app);
  setupGuides(app);
  setupImage(app);
  setupPrint(app);
  readTheme();
  try {
    const saved = await loadAutosave();
    if (saved && !app.store.version) app.store.doc = sanitize(saved);
  } catch { /* storage unavailable: start blank */ }
  // a new pattern starts with its board, a returning one where you can edit it
  app.setTool(app.store.doc.items.length ? 'select' : 'board');
  app.view.fit();
  document.addEventListener('visibilitychange', () => { if (document.hidden) autosave(); });
}

init();
