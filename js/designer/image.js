/* The background pictures to trace: loading, stacking, and moving by hand. */

import { $, clamp, toast } from '../util.js';
import { corners, newId, nudgeStep, toLocal } from './patterns.js';
import { MAX_BOARD, MAX_IMAGES, MIN_IMAGE } from './store.js';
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
  let activeId = '';                           // the picture the panel and grips act on
  const pictures = () => store.doc.images;     // bottom to top
  const active = () => pictures().find((o) => o.id === activeId) || pictures().at(-1);
  const activate = (id) => { activeId = id; app.refresh(); };

  /** Decoded pictures by id; undo can bring one back, so they are kept. */
  const decoded = new Map();
  function element(image) {
    let el = decoded.get(image.id);
    if (!el) {
      el = new Image();
      el.onload = () => view.redraw();
      el.src = image.src;
      decoded.set(image.id, el);
    }
    return el.complete && el.naturalWidth ? el : null;
  }

  async function load(file, epoch) {
    let pic;
    try { pic = await readImage(file); }
    catch { toast(`${file.name} could not be read as an image.`, 4000); return; }
    if (app.epoch !== epoch) return;
    if (pictures().length >= MAX_IMAGES) { toast(`Up to ${MAX_IMAGES} pictures. Remove one first.`, 4000); return; }
    const { board } = store.doc;
    const k = Math.min(board.w / pic.w, board.h / pic.h);
    activeId = newId();
    store.edit((doc) => doc.images.push({
      id: activeId, name: file.name || 'Picture', src: pic.src,
      x: 0, y: 0, w: pic.w * k, h: pic.h * k, rot: 0, opacity: 0.4, visible: true,
    }));
    app.setTool('image');
  }
  app.loadImages = async (files) => {
    const { epoch } = app;                     // moved on by New or Open: drop the rest
    for (const f of files) if (app.epoch === epoch) await load(f, epoch);
  };

  /** Paint the visible pictures, for the screen and for print alike. */
  app.drawPictures = (ctx, scale, ox, oy) => {
    for (const image of pictures()) {
      const el = image.visible && element(image);
      if (!el) continue;
      ctx.save();
      ctx.globalAlpha = image.opacity;
      ctx.translate(ox + image.x * scale, oy + image.y * scale);
      ctx.rotate((image.rot * Math.PI) / 180);
      ctx.drawImage(el, (-image.w / 2) * scale, (-image.h / 2) * scale, image.w * scale, image.h * scale);
      ctx.restore();
    }
  };

  /* ── canvas ───────────────────────────────────────────────── */
  // on the board, under everything else
  app.layers.splice(1, 0, (ctx) => app.drawPictures(ctx, view.scale, view.ox, view.oy));
  app.layers.push((ctx) => {
    const image = active();
    if (app.tool !== 'image' || !image?.visible) return;
    const c = corners(image).map((p) => [view.sx(p.x), view.sy(p.y)]);
    ctx.strokeStyle = '#c87814'; ctx.fillStyle = '#fff'; ctx.lineWidth = 1.5;
    ctx.beginPath(); c.forEach(([x, y]) => ctx.lineTo(x, y)); ctx.closePath(); ctx.stroke();
    for (const [x, y] of c) { ctx.beginPath(); ctx.rect(x - 6, y - 6, 12, 12); ctx.fill(); ctx.stroke(); }
  });

  /* ── moving and scaling by hand ───────────────────────────── */
  const inside = (image, p) => {
    const q = toLocal(image, p);
    return image.visible && Math.abs(q.x) <= image.w / 2 && Math.abs(q.y) <= image.h / 2;
  };
  /** Corner of the active picture under p, or -1. */
  const grip = (p) => {
    const image = active();
    return image?.visible
      ? corners(image).findIndex((c) => Math.hypot(p.x - c.x, p.y - c.y) <= view.px(GRIP_PX)) : -1;
  };
  /** Picture to drag from p: the active one if it is there, else the topmost. */
  const under = (p) => {
    const image = active();
    return image && inside(image, p) ? image : pictures().findLast((o) => inside(o, p));
  };

  /** Resize by the factor k, clamped so neither side leaves a workable size. */
  const limit = (image, k) => clamp(k,
    MIN_IMAGE / Math.min(image.w, image.h), (4 * MAX_BOARD) / Math.max(image.w, image.h));

  function scaleFrom(image, i, p) {
    const was = { ...image };
    const c = corners(was), fixed = c[(i + 2) % 4];
    const dx = c[i].x - fixed.x, dy = c[i].y - fixed.y;
    return (q) => {                            // the opposite corner stays put
      const k = limit(was, 1 + ((q.x - p.x) * dx + (q.y - p.y) * dy) / (dx * dx + dy * dy));
      image.w = was.w * k; image.h = was.h * k;
      image.x = fixed.x + (dx * k) / 2; image.y = fixed.y + (dy * k) / 2;
    };
  }
  function slideFrom(image, p) {
    const { x, y } = image;
    return (q) => {
      image.x = x + q.x - p.x; image.y = y + q.y - p.y;
      if (!q.alt && store.doc.snap.board && Math.hypot(image.x, image.y) < view.px(SNAP_PX)) image.x = image.y = 0;
    };
  }

  app.tools.image = {
    cursor: 'default',
    hoverCursor: (p) => {
      const i = grip(p);
      if (i < 0) return under(p) ? 'move' : '';
      const o = active(), c = corners(o)[i];
      return (c.x - o.x) * (c.y - o.y) > 0 ? 'nwse-resize' : 'nesw-resize';
    },
    down(p) {
      if (!pictures().length) { $('#imageFile').click(); return {}; }
      const i = grip(p), image = i < 0 ? under(p) : active();
      if (!image) return null;                 // nothing to grab: pan instead
      if (image.id !== activeId) activate(image.id);
      const move = i < 0 ? slideFrom(image, p) : scaleFrom(image, i, p);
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
    const image = active();
    if (app.tool !== 'image' || !image?.visible) { nudge(dx, dy, big); return; }
    const s = nudgeStep(store.doc.unit, big);
    store.edit(() => { image.x += dx * s; image.y += dy * s; });
  };

  /* ── panel ────────────────────────────────────────────────── */
  const file = $('#imageFile'), dz = $('#imageDrop'), list = $('#imageList');
  dz.addEventListener('click', () => file.click());
  dz.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); file.click(); }
  });
  file.addEventListener('change', () => {
    app.loadImages([...file.files]);
    file.value = '';                           // re-picking the same file must re-fire
  });
  window.addEventListener('paste', (e) => {
    const files = [...(e.clipboardData?.files || [])].filter((x) => x.type.startsWith('image/'));
    if (files.length) { e.preventDefault(); app.loadImages(files); }
  });

  /** One line of the list: show, name, up, down, remove. */
  function row(image, i, all) {
    const li = document.createElement('li');
    li.classList.toggle('is-active', image === active());
    const show = Object.assign(document.createElement('input'), { type: 'checkbox', checked: image.visible, title: 'Show' });
    show.setAttribute('aria-label', `Show ${image.name}`);
    show.addEventListener('change', () => store.edit(() => { image.visible = show.checked; }));
    const pick = Object.assign(document.createElement('button'), { className: 'pic', title: image.name });
    pick.append(Object.assign(new Image(), { src: image.src, alt: '' }), image.name);
    pick.addEventListener('click', () => activate(image.id));
    const button = (text, title, disabled, fn) => {
      const b = Object.assign(document.createElement('button'), { className: 'thread-del', textContent: text, title, disabled });
      b.addEventListener('click', () => store.edit(fn));
      return b;
    };
    const shift = (by) => ({ images }) => { images.splice(i + by, 0, images.splice(i, 1)[0]); };
    li.append(show, pick,
      button('↑', 'Bring forward', i === all.length - 1, shift(1)),
      button('↓', 'Send back', i === 0, shift(-1)),
      button('×', 'Remove', false, (doc) => { doc.images.splice(i, 1); }));
    return li;
  }

  $('#imageFit').addEventListener('click', () => store.edit(({ board }) => {
    const image = active(), k = limit(image, Math.min(board.w / image.w, board.h / image.h));
    Object.assign(image, { x: 0, y: 0, rot: 0, w: image.w * k, h: image.h * k });
  }));
  const slider = (id, set) => {
    const input = $(id);
    input.addEventListener('input', () => { store.begin(); set(active(), +input.value); store.touch(); });
    // a slider dragged away and back again ends without a change event
    for (const end of ['change', 'pointerup', 'pointercancel', 'blur']) {
      input.addEventListener(end, () => { if (store.changing) store.commit(); });
    }
  };
  slider('#imageOpacity', (image, v) => { image.opacity = v; });
  slider('#imageRot', (image, v) => { image.rot = v; });
  $('#imageW').addEventListener('change', (e) => {
    const v = parseLen(e.target.value, store.doc.unit), image = active();
    if (v > 0) store.edit(() => { const k = limit(image, v / image.w); image.w *= k; image.h *= k; });
    else { app.badLength(); paint(); }
  });

  let listed = [];
  function paint() {
    const image = active(), all = pictures();
    dz.classList.toggle('hidden', all.length >= MAX_IMAGES);
    $('#imageControls').classList.toggle('hidden', !image);
    // rebuilt only when something in it differs, so a click is never lost to a
    // repaint; compared by object, because undo swaps in copies
    const now = all.flatMap((o) => [o, o.visible, o === image]);
    if (now.length !== listed.length || now.some((v, i) => v !== listed[i])) {
      list.replaceChildren(...all.map(row).reverse());        // top of the pile first
      listed = now;
    }
    if (!image) return;
    $('#imageOpacity').value = image.opacity;
    $('#imageOpacityOut').textContent = Math.round(image.opacity * 100) + '%';
    $('#imageRot').value = image.rot;
    $('#imageRotOut').textContent = Math.round(image.rot) + '°';
    $('#imageW').value = lenValue(image.w, store.doc.unit);
  }
  app.panels.push(paint);
}
