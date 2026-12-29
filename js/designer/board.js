/* The board: outline, its dimensions on the canvas, and the Board panel. */

import { $ } from '../util.js';
import { MAX_BOARD } from './store.js';
import { fmtLen, lenValue, parseLen } from './units.js';

/** Is a point on the board (edge included)? */
export function onBoard(board, x, y) {
  const e = 0.01;
  return board.shape === 'circle'
    ? Math.hypot(x, y) <= board.w / 2 + e
    : Math.abs(x) <= board.w / 2 + e && Math.abs(y) <= board.h / 2 + e;
}

export function drawBoard(ctx, view) {
  const { board, unit } = view.app.store.doc;
  const w = board.w * view.scale, h = board.h * view.scale;
  ctx.beginPath();
  if (board.shape === 'circle') ctx.arc(view.ox, view.oy, w / 2, 0, 2 * Math.PI);
  else ctx.rect(view.ox - w / 2, view.oy - h / 2, w, h);
  // always light, whatever the theme: it stands for the paper
  ctx.fillStyle = '#fdfcf8';
  ctx.shadowColor = 'rgba(0,0,0,.35)'; ctx.shadowBlur = 18; ctx.shadowOffsetY = 4;
  ctx.fill();
  ctx.shadowColor = 'transparent';
  ctx.strokeStyle = '#3a382f'; ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = view.app.theme.ink2;
  ctx.font = '12px system-ui, sans-serif';
  ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
  ctx.fillText((board.shape === 'circle' ? '⌀ ' : '') + fmtLen(board.w, unit), view.ox, view.oy - h / 2 - 8);
  if (board.shape === 'circle') return;
  ctx.translate(view.ox - w / 2 - 8, view.oy);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(fmtLen(board.h, unit), 0, 0);
}

export function setupBoard(app) {
  const { store } = app;
  const shape = $('#boardShape'), w = $('#boardW'), h = $('#boardH'), unit = $('#unit');

  shape.addEventListener('change', () => {
    store.edit(({ board }) => {
      board.shape = shape.value;
      if (board.shape !== 'rect') board.h = board.w;
    });
    app.view.fit();
  });
  unit.addEventListener('change', () => store.edit((doc) => { doc.unit = unit.value; }));

  const size = (input, apply) => input.addEventListener('change', () => {
    const mm = parseLen(input.value, store.doc.unit);
    if (mm >= 1 && mm <= MAX_BOARD) {
      store.edit(({ board }) => {
        apply(board, mm);
        if (board.shape !== 'rect') board.h = board.w;
      });
      app.view.fit();
    } else {
      app.badLength();
      paint();
    }
  });
  size(w, (board, mm) => { board.w = mm; });
  size(h, (board, mm) => { board.h = mm; });

  function paint() {
    const { board, unit: u } = store.doc;
    shape.value = board.shape;
    unit.value = u;
    w.value = lenValue(board.w, u);
    h.value = lenValue(board.h, u);
    $('#boardWLabel').textContent = { square: 'Edge', rect: 'Width', circle: 'Diameter' }[board.shape];
    $('#boardHWrap').classList.toggle('hidden', board.shape !== 'rect');
  }
  app.panels.push(paint);
}
