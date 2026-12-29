/* The background picture to trace: loading, drawing, and moving it by hand. */

import { $, clamp, toast } from '../util.js';
import { corners, newId, nudgeStep } from './patterns.js';
import { MAX_BOARD, MIN_IMAGE } from './store.js';
import { lenValue, parseLen } from './units.js';

const MAX_PX = 2400;            // longest side kept; plenty to trace over
const GRIP_PX = 9, SNAP_PX = 10, CLICK_PX = 4;

/** Read an image file into an upright, reasonably sized data URL. */
async function readImage(file) {
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    // an SVG without a size reports 0
    const W = img.naturalWidth || 1000, H = img.naturalHeight || 1000;
    const k = Math.min(1, MAX_PX / Math.max(W, H));
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(W * k)); c.height = Math.max(1, Math.round(H * k));
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
    // JPEG would turn see-through areas black
    const src = file.type === 'image/jpeg' ? c.toDataURL('image/jpeg', 0.9) : c.toDataURL('image/png');
    return { src, w: c.width, h: c.height };
  } finally {
    URL.revokeObjectURL(url);
  }
}

export function setupImage(app) {
  const { store, view } = app;
  const get = () => store.doc.image;
  let shown = { id: '', el: null };

  /** The decoded picture for the current document, once it is ready. */
  function element(image) {
    if (shown.id !== image.id) {
      const el = new Image();
      el.onload = () => view.redraw();
      el.src = image.src;
      shown = { id: image.id, el };
    }
    return shown.el.complete && shown.el.naturalWidth ? shown.el : null;
  }

  app.loadImage = async (file) => {
    const mine = app.loading = {};             // replaced by a later picture, cleared by New or Open
    let pic;
    try { pic = await readImage(file); }
    catch { toast('That file could not be read as an image.', 4000); return; }
    if (app.loading !== mine) return;
    const { board } = store.doc;
    const k = Math.min(board.w / pic.w, board.h / pic.h);
    store.edit((doc) => {
      doc.image = {
        id: newId(), src: pic.src, x: 0, y: 0, w: pic.w * k, h: pic.h * k,
        rot: 0, opacity: doc.image?.opacity ?? 0.4, visible: true,
      };
    });
    app.setTool('image');
  };

  /* ── canvas ───────────────────────────────────────────────── */
  app.layers.splice(1, 0, (ctx) => {           // on the board, under everything else
    const image = get();
    const el = image?.visible && element(image);
    if (!el) return;
    ctx.globalAlpha = image.opacity;
    ctx.translate(view.sx(image.x), view.sy(image.y));
    ctx.rotate((image.rot * Math.PI) / 180);
    ctx.drawImage(el, (-image.w / 2) * view.scale, (-image.h / 2) * view.scale,
      image.w * view.scale, image.h * view.scale);
  });
  app.layers.push((ctx) => {
    const image = get();
    if (app.tool !== 'image' || !image?.visible) return;
    const c = corners(image).map((p) => [view.sx(p.x), view.sy(p.y)]);
    ctx.strokeStyle = '#c87814'; ctx.fillStyle = '#fff'; ctx.lineWidth = 1.5;
    ctx.beginPath(); c.forEach(([x, y]) => ctx.lineTo(x, y)); ctx.closePath(); ctx.stroke();
    for (const [x, y] of c) { ctx.beginPath(); ctx.rect(x - 6, y - 6, 12, 12); ctx.fill(); ctx.stroke(); }
  });

  /* ── moving and scaling by hand ───────────────────────────── */
  const grip = (p) => corners(get()).findIndex((c) => Math.hypot(p.x - c.x, p.y - c.y) <= view.px(GRIP_PX));

  /** Resize by the factor k, clamped so neither side leaves a workable size. */
  const limit = (image, k) => clamp(k,
    MIN_IMAGE / Math.min(image.w, image.h), (4 * MAX_BOARD) / Math.max(image.w, image.h));

  function scaleFrom(i, p) {
    const image = get(), was = { ...image };
    const c = corners(was), fixed = c[(i + 2) % 4];
    const dx = c[i].x - fixed.x, dy = c[i].y - fixed.y;
    return (q) => {                            // the opposite corner stays put
      const k = limit(was, 1 + ((q.x - p.x) * dx + (q.y - p.y) * dy) / (dx * dx + dy * dy));
      image.w = was.w * k; image.h = was.h * k;
      image.x = fixed.x + (dx * k) / 2; image.y = fixed.y + (dy * k) / 2;
    };
  }
  function slideFrom(p) {
    const image = get(), { x, y } = image;
    return (q) => {
      image.x = x + q.x - p.x; image.y = y + q.y - p.y;
      if (!q.alt && store.doc.snap.board && Math.hypot(image.x, image.y) < view.px(SNAP_PX)) image.x = image.y = 0;
    };
  }

  app.tools.image = {
    cursor: 'default',
    hoverCursor: (p) => {
      if (!get()?.visible) return '';
      const i = grip(p);
      if (i < 0) return 'move';
      const c = corners(get())[i], o = get();
      return (c.x - o.x) * (c.y - o.y) > 0 ? 'nwse-resize' : 'nesw-resize';
    },
    down(p) {
      if (!get()) { $('#imageFile').click(); return {}; }
      if (!get().visible) return null;         // nothing to grab: pan instead
      const i = grip(p);
      const move = i < 0 ? slideFrom(p) : scaleFrom(i, p);
      let moved = false;                       // a click that wobbles changes nothing
      store.begin();
      return {
        cursor: i < 0 ? 'grabbing' : undefined,
        move: (q) => {
          moved ||= Math.hypot(q.sx - p.sx, q.sy - p.sy) > CLICK_PX;
          if (moved) { move(q); store.touch(); }
        },
        up: () => store.commit(),
        cancel: () => store.cancel(),
      };
    },
  };
  app.keys.i = () => app.setTool('image');
  const { nudge } = app.commands;
  app.commands.nudge = (dx, dy, big) => {      // arrows move the picture while its tool is up
    if (app.tool !== 'image' || !get()?.visible) { nudge(dx, dy, big); return; }
    const s = nudgeStep(store.doc.unit, big);
    store.edit(({ image }) => { image.x += dx * s; image.y += dy * s; });
  };

  /* ── panel ────────────────────────────────────────────────── */
  const file = $('#imageFile'), dz = $('#imageDrop');
  const pick = () => file.click();
  dz.addEventListener('click', pick);
  dz.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); }
  });
  $('#imageReplace').addEventListener('click', pick);
  file.addEventListener('change', () => {
    if (file.files[0]) app.loadImage(file.files[0]);
    file.value = '';                           // re-picking the same file must re-fire
  });
  window.addEventListener('paste', (e) => {
    const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith('image/'));
    if (f) { e.preventDefault(); app.loadImage(f); }
  });

  $('#imageVisible').addEventListener('change', (e) =>
    store.edit(({ image }) => { image.visible = e.target.checked; }));
  $('#imageRemove').addEventListener('click', () => store.edit((doc) => { doc.image = null; }));
  $('#imageFit').addEventListener('click', () => store.edit(({ image, board }) => {
    const k = limit(image, Math.min(board.w / image.w, board.h / image.h));
    Object.assign(image, { x: 0, y: 0, rot: 0, w: image.w * k, h: image.h * k });
  }));

  const slider = (id, set) => {
    const input = $(id);
    input.addEventListener('input', () => { store.begin(); set(get(), +input.value); store.touch(); });
    // a slider dragged away and back again ends without a change event
    for (const end of ['change', 'pointerup', 'pointercancel', 'blur']) {
      input.addEventListener(end, () => { if (store.changing) store.commit(); });
    }
  };
  slider('#imageOpacity', (image, v) => { image.opacity = v; });
  slider('#imageRot', (image, v) => { image.rot = v; });
  $('#imageW').addEventListener('change', (e) => {
    const v = parseLen(e.target.value, store.doc.unit);
    if (v > 0) store.edit(({ image }) => { const k = limit(image, v / image.w); image.w *= k; image.h *= k; });
    else { app.badLength(); paint(); }
  });

  function paint() {
    const image = get();
    dz.classList.toggle('hidden', !!image);
    $('#imageControls').classList.toggle('hidden', !image);
    if (!image) return;
    $('#imageVisible').checked = image.visible;
    $('#imageOpacity').value = image.opacity;
    $('#imageOpacityOut').textContent = Math.round(image.opacity * 100) + '%';
    $('#imageRot').value = image.rot;
    $('#imageRotOut').textContent = Math.round(image.rot) + '°';
    $('#imageW').value = lenValue(image.w, store.doc.unit);
  }
  app.panels.push(paint);
}
