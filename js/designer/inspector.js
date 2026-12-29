/* The top panel: settings of the selection, or of the next pattern to draw. */

import { $, clamp, fmtNum } from '../util.js';
import { onBoard } from './board.js';
import { MAX_NAILS, countFor, minNails, setMiddles, spacingOf, uniqueNails } from './patterns.js';
import { MAX_BOARD } from './store.js';
import { lenValue, parseLen } from './units.js';

const NAMES = { nail: 'Nail', line: 'Line', curve: 'Curve', circle: 'Circle', rect: 'Square' };
const TITLES = { board: 'Set up', image: 'Pictures', print: 'Print', pan: 'Pan' };
const HINTS = {
  board: 'The board, and guide lines for nails to snap to. Drag to move the view, scroll to zoom.',
  pan: 'Drag to move around the board, scroll to zoom. Holding Space does this from any tool.',
  select: 'Click a nail or pattern to change it, or drag a box around several. Shift+click adds more.',
  nail: 'Click to place a nail.',
  line: 'Drag from one end to the other. Shift keeps it to 15° steps.',
  curve: 'Drag from one end to the other, then pull its middle handle to bend it.',
  circle: 'Drag outwards from the centre.',
  rect: 'Drag outwards from the centre. Shift makes a rectangle. Corners always get a nail.',
  image: 'Drag the picture to move it, or a corner to scale it. Arrow keys nudge it.',
  print: 'Each blue frame is one sheet of paper. Drag to slide the sheets under the board, click one to leave it out.',
};

/* Each field reads and writes one number: mm for lengths, plain otherwise. */
const len = (label, get, set, min = -MAX_BOARD) => ({ label, get, set, min, max: MAX_BOARD, len: true });
const plain = (label, get, set, min, max) => ({ label, get, set, min, max });
const xy = [
  len('Right of centre', (it) => it.x, (it, v) => { it.x = v; }),
  len('Up from centre', (it) => -it.y, (it, v) => { it.y = -v; }),
];
const pattern = (type) => [
  plain('Nails', (it) => it.n, (it, v) => { it.n = Math.round(v); }, minNails(type), MAX_NAILS),
  len('Spacing', spacingOf, (it, v) => { it.n = countFor(it, v); }, 0.1),
];
const turn = plain('Turned (degrees)', (it) => it.rot, (it, v) => { it.rot = v; }, -360, 360);
const lineLen = (it) => Math.hypot(it.x2 - it.x1, it.y2 - it.y1);
const lineAng = (it) => (Math.atan2(it.y1 - it.y2, it.x2 - it.x1) * 180) / Math.PI;
const aim = (it, L, deg) => {
  const a = (deg * Math.PI) / 180;
  it.x2 = it.x1 + L * Math.cos(a); it.y2 = it.y1 - L * Math.sin(a);
};
/** A curve's fields depend on how many middle points it has. */
const curveFields = (it) => [
  ...pattern('curve'),
  plain('Middle points', (c) => c.pts.length - 2, (c, v) => setMiddles(c, Math.round(v)), 1, 2),
  null,                                        // leaves the row's other half empty
  ...it.pts.flatMap((_, i) => {
    const last = it.pts.length - 1;
    const name = i === 0 ? 'Start' : i === last ? 'End' : last === 2 ? 'Middle' : `Middle ${i}`;
    return [
      len(`${name}, right`, (c) => c.pts[i].x, (c, v) => { c.pts[i].x = v; }),
      len(`${name}, up`, (c) => -c.pts[i].y, (c, v) => { c.pts[i].y = -v; }),
    ];
  }),
];
const FIELDS = {
  nail: xy,
  line: [
    ...pattern('line'),
    len('Length', lineLen, (it, v) => aim(it, v, lineAng(it)), 0.1),
    plain('Angle (degrees)', lineAng, (it, v) => aim(it, lineLen(it), v), -360, 360),
    len('Start, right', (it) => it.x1, (it, v) => { it.x1 = v; }),
    len('Start, up', (it) => -it.y1, (it, v) => { it.y1 = -v; }),
    len('End, right', (it) => it.x2, (it, v) => { it.x2 = v; }),
    len('End, up', (it) => -it.y2, (it, v) => { it.y2 = -v; }),
  ],
  circle: [
    ...pattern('circle'),
    len('Diameter', (it) => 2 * it.r, (it, v) => { it.r = v / 2; }, 0.2),
    turn, ...xy,
  ],
  rect: [
    ...pattern('rect'),
    len('Width', (it) => it.w, (it, v) => { it.w = v; }, 0.1),
    len('Height', (it) => it.h, (it, v) => { it.h = v; }, 0.1),
    turn, ...xy,
  ],
};

export function setupInspector(app) {
  const { store, sel, counts } = app;
  const title = $('#inspTitle'), fields = $('#inspFields'), hint = $('#inspHint');
  let shown = '', refill = () => {};

  const show = (f, it) => (f.len ? lenValue(f.get(it), store.doc.unit) : String(+f.get(it).toFixed(2)));

  function build(all, target, apply) {
    const list = all.filter(Boolean);
    const inputs = list.map((f, i) => {
      const wrap = document.createElement('div'), label = document.createElement('label');
      const input = Object.assign(document.createElement('input'),
        { type: f.len ? 'text' : 'number', className: 'num', id: `insp${i}`, autocomplete: 'off' });
      if (!f.len) { input.step = 'any'; input.min = f.min; input.max = f.max; }
      wrap.className = 'ctrl';
      label.htmlFor = input.id; label.textContent = f.label;
      wrap.append(label, input);
      input.addEventListener('change', () => {
        const it = target();
        const v = f.len ? parseLen(input.value, store.doc.unit) : input.value === '' ? NaN : +input.value;
        if (!it) return;
        if (!isFinite(v)) { app.badLength(); refill(); return; }
        apply(f, it, clamp(v, f.min, f.max));
        refill();
      });
      return input;
    });
    const cells = inputs.map((i) => i.parentNode);
    fields.replaceChildren(...all.map((f) => (f ? cells.shift() : document.createElement('div'))));
    refill = () => { const it = target(); if (it) list.forEach((f, i) => { inputs[i].value = show(f, it); }); };
  }

  function paint() {
    const items = app.selected();
    const it = items.length === 1 ? items[0] : null;
    const key = it ? it.id + (it.pts?.length || '') : items.length ? 'many' : app.tool;
    if (key !== shown) {
      shown = key;
      if (it) build(it.type === 'curve' ? curveFields(it) : FIELDS[it.type], () => app.selected()[0], (f, target, v) => store.edit(() => f.set(target, v)));
      else if (!items.length && counts[app.tool]) {
        build([plain('Nails in each', () => counts[app.tool], null, minNails(app.tool), MAX_NAILS)],
          () => counts, (f, target, v) => { counts[app.tool] = Math.round(v); });
      } else build([], () => null);
    }
    title.textContent = it ? (it.type === 'rect' && Math.abs(it.w - it.h) > 0.01 ? 'Rectangle' : NAMES[it.type])
      : items.length ? `${items.length} selected` : TITLES[app.tool] || (NAMES[app.tool] ? `New ${NAMES[app.tool].toLowerCase()}` : 'Selection');
    hint.textContent = HINTS[app.tool] + (NAMES[app.tool] ? ' Hold Alt to ignore snapping.' : '');
    hint.classList.toggle('hidden', items.length > 0);
    $('#inspActions').classList.toggle('hidden', !items.length);
    $('#btnBreak').classList.toggle('hidden', items.every((x) => x.type === 'nail'));
    refill();
  }
  app.panels.push(paint);

  $('#btnDelete').addEventListener('click', () => app.commands.remove());
  $('#btnDuplicate').addEventListener('click', () => app.commands.duplicate());
  $('#btnBreak').addEventListener('click', () => app.commands.breakApart());
  $('#btnCentre').addEventListener('click', () => app.commands.centre());

  /* nail tally in the status bar */
  let counted = -1;
  app.panels.push(() => {
    if (counted === store.version) return;
    counted = store.version;
    const { board, items } = store.doc;
    const nails = uniqueNails(items);
    const off = nails.filter((p) => !onBoard(board, p.x, p.y)).length;
    $('#statNails').textContent = nails.length === 1 ? '1 nail' : `${fmtNum(nails.length)} nails`;
    $('#statOff').textContent = off ? `${fmtNum(off)} off the board` : '';
  });
}
