/* Guide lines a set distance in from the board's edge, and the Snap panel. */

import { $, toast } from '../util.js';
import { guideCurves } from './snap.js';
import { MAX_BOARD } from './store.js';
import { newId } from './patterns.js';
import { lenValue, parseLen } from './units.js';

const SIDES = { all: 'every edge', left: 'left edge', right: 'right edge', top: 'top edge', bottom: 'bottom edge' };

export function drawGuides(ctx, view) {
  const { board, guides } = view.app.store.doc;
  ctx.strokeStyle = '#2b8a9e'; ctx.lineWidth = 1; ctx.setLineDash([6, 4]);
  for (const g of guides) {
    for (const c of guideCurves(g, board)) {
      ctx.beginPath();
      if (c.r) ctx.arc(view.sx(c.x), view.sy(c.y), c.r * view.scale, 0, 2 * Math.PI);
      else { ctx.moveTo(view.sx(c.x1), view.sy(c.y1)); ctx.lineTo(view.sx(c.x2), view.sy(c.y2)); }
      ctx.stroke();
    }
  }
  // centre lines, fainter
  ctx.strokeStyle = 'rgba(43,138,158,.35)'; ctx.setLineDash([2, 4]);
  ctx.beginPath();
  ctx.moveTo(view.sx(-board.w / 2), view.oy); ctx.lineTo(view.sx(board.w / 2), view.oy);
  ctx.moveTo(view.ox, view.sy(-board.h / 2)); ctx.lineTo(view.ox, view.sy(board.h / 2));
  ctx.stroke();
}

export function setupGuides(app) {
  const { store } = app;
  const list = $('#guideList'), dist = $('#guideDist'), side = $('#guideSide');
  const read = (input) => {
    const d = parseLen(input.value, store.doc.unit);
    if (d > 0 && d <= MAX_BOARD) return d;
    app.badLength();
    return null;
  };

  const add = () => {
    const d = read(dist);
    if (d === null) return;
    if (!guideCurves({ d, side: side.value }, store.doc.board).length) {
      toast('That is too far in to fit on this board.');
      return;
    }
    store.edit((doc) => doc.guides.push({ id: newId(), d, side: side.value }));
  };
  $('#guideAdd').addEventListener('click', add);
  dist.addEventListener('keydown', (e) => { if (e.key === 'Enter') add(); });

  for (const k of ['board', 'guides', 'nails']) {
    $(`#snap-${k}`).addEventListener('change', (e) =>
      store.edit((doc) => { doc.snap[k] = e.target.checked; }));
  }

  const row = (g) => {
    const li = document.createElement('li');
    const input = Object.assign(document.createElement('input'),
      { type: 'text', className: 'num', value: lenValue(g.d, store.doc.unit) });
    input.setAttribute('aria-label', `Distance from ${SIDES[g.side]}`);
    input.addEventListener('change', () => {
      const d = read(input);
      if (d === null) paint();
      else store.edit((doc) => { doc.guides.find((x) => x.id === g.id).d = d; });
    });
    const text = document.createElement('span');
    text.textContent = `from ${SIDES[g.side]}`;
    const del = Object.assign(document.createElement('button'),
      { className: 'thread-del', textContent: '×', title: 'Remove this guide' });
    del.addEventListener('click', () =>
      store.edit((doc) => { doc.guides = doc.guides.filter((x) => x.id !== g.id); }));
    li.append(input, text, del);
    return li;
  };

  let unit = store.doc.unit, listed = '';
  function paint() {
    const { doc } = store;
    if (doc.unit !== unit) {                   // keep the "new guide" distance the same length
      const d = parseLen(dist.value, unit);
      if (isFinite(d)) dist.value = lenValue(d, doc.unit);
      unit = doc.unit;
    }
    // rebuild only for a different set of guides: replacing the rows under the
    // pointer would swallow a click on the × that also ends an edit
    const ids = doc.guides.map((g) => g.id).join();
    if (ids !== listed) list.replaceChildren(...doc.guides.map(row));
    listed = ids;
    list.querySelectorAll('input').forEach((input, i) => {
      if (input !== document.activeElement) input.value = lenValue(doc.guides[i].d, doc.unit);
    });
    for (const k of ['board', 'guides', 'nails']) $(`#snap-${k}`).checked = doc.snap[k];
  }
  app.panels.push(paint);
}
