/* The canvas viewport: pan, zoom, drawing layers and pointer dispatch. */

import { clamp, scheduleFrame } from '../util.js';

const MIN_SCALE = 0.02, MAX_SCALE = 150;      // screen px per mm
const CSS_PX_PER_MM = 96 / 25.4;

export class View {
  /** `app.layers` are drawn in order; `app.tools[app.tool]` receives the mouse. */
  constructor(canvas, app) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.app = app;
    this.scale = 1; this.ox = 0; this.oy = 0;   // board centre, in screen px
    this.fitted = true;                         // keep fitting until the user moves the view
    this.gesture = null;
    this.space = false;
    this.pointer = null;
    this._queued = false;
    this._wire();
  }

  /* ── coordinates ──────────────────────────────────────────── */
  sx(x) { return this.ox + x * this.scale; }
  sy(y) { return this.oy + y * this.scale; }
  px(n) { return n / this.scale; }              // screen px → mm

  fit() {
    // a tool may need more in view than the board: the sheets, when printing
    const { w, h } = this.app.tools[this.app.tool].extent?.() || this.app.store.doc.board;
    const W = this.canvas.clientWidth, H = this.canvas.clientHeight;
    if (!W || !H) return;
    this.scale = clamp(Math.min((W - 110) / w, (H - 110) / h), MIN_SCALE, MAX_SCALE);
    this.ox = W / 2; this.oy = H / 2;
    this.fitted = true;
    this.redraw();
  }

  zoomAt(sx, sy, factor) {
    const next = clamp(this.scale * factor, MIN_SCALE, MAX_SCALE);
    const f = next / this.scale;
    this.ox = sx - (sx - this.ox) * f;
    this.oy = sy - (sy - this.oy) * f;
    this.scale = next;
    this.fitted = false;
    this.redraw();
  }

  zoomBy(factor) {
    this.zoomAt(this.canvas.clientWidth / 2, this.canvas.clientHeight / 2, factor);
  }

  /** Roughly how large the board looks next to the real one. */
  get percent() { return Math.round((this.scale / CSS_PX_PER_MM) * 100); }

  /* ── drawing ──────────────────────────────────────────────── */
  redraw() {
    if (this._queued) return;
    this._queued = true;
    scheduleFrame(() => { this._queued = false; this._draw(); });
  }

  _draw() {
    const dpr = window.devicePixelRatio || 1;
    const W = this.canvas.clientWidth, H = this.canvas.clientHeight;
    const bw = Math.round(W * dpr), bh = Math.round(H * dpr);
    if (this.canvas.width !== bw || this.canvas.height !== bh) {
      this.canvas.width = bw; this.canvas.height = bh;
    }
    const { ctx } = this;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    for (const layer of this.app.layers) {
      ctx.save();
      layer(ctx, this);
      ctx.restore();
    }
    this.app.onDraw();
  }

  /* ── pointer ──────────────────────────────────────────────── */
  _event(e) {
    const r = this.canvas.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top;
    return {
      sx, sy, x: (sx - this.ox) / this.scale, y: (sy - this.oy) / this.scale,
      shift: e.shiftKey, alt: e.altKey,
    };
  }

  _pan(p) {
    let last = p;                              // step by step, so zooming mid-pan holds
    return {
      cursor: 'grabbing',
      move: (q) => {
        this.ox += q.sx - last.sx; this.oy += q.sy - last.sy;
        last = q;
        this.fitted = false;
        this.redraw();
      },
    };
  }

  /** Drop the gesture in progress and undo whatever it had changed. */
  cancelGesture() {
    const g = this.gesture;
    if (!g) return false;
    this.gesture = null;
    g.cancel?.();
    this.updateCursor();
    this.redraw();
    return true;
  }

  updateCursor() {
    const tool = this.app.tools[this.app.tool];
    this.canvas.style.cursor = this.gesture?.cursor
      || (this.space ? 'grab' : this.pointer && tool.hoverCursor?.(this.pointer)) || tool.cursor;
  }

  setSpace(on) {
    if (this.space === on) return;
    this.space = on;
    this.updateCursor();
  }

  _wire() {
    const c = this.canvas;
    c.addEventListener('pointerdown', (e) => {
      if (this.gesture || e.button > 1) return;
      e.preventDefault();
      document.activeElement?.blur?.();        // commit any half-typed field first
      const p = this.pointer = this._event(e);
      const tool = this.app.tools[this.app.tool];
      this.gesture = (e.button === 1 || this.space ? null : tool.down?.(p)) || this._pan(p);
      this.gesture.id = e.pointerId;
      c.setPointerCapture(e.pointerId);
      this.updateCursor();
      this.redraw();
    });
    c.addEventListener('pointermove', (e) => {
      if (this.gesture && this.gesture.id !== e.pointerId) return;
      const p = this.pointer = this._event(e);
      if (this.gesture) this.gesture.move?.(p);
      else this.app.tools[this.app.tool].hover?.(p);
      this.updateCursor();
      this.redraw();
    });
    c.addEventListener('pointerup', (e) => {
      if (!this.gesture || this.gesture.id !== e.pointerId) return;
      const g = this.gesture;
      this.gesture = null;
      g.up?.(this._event(e));
      this.updateCursor();
      this.redraw();
    });
    c.addEventListener('pointercancel', (e) => {
      if (this.gesture?.id === e.pointerId) this.cancelGesture();
    });
    c.addEventListener('pointerleave', () => {
      if (this.gesture) return;
      this.pointer = null;
      this.redraw();
    });
    c.addEventListener('wheel', (e) => {
      e.preventDefault();
      const p = this._event(e);
      const lines = e.deltaMode === 1 ? 16 : 1;
      // a trackpad pinch arrives as ctrl+wheel with much smaller deltas
      this.zoomAt(p.sx, p.sy, Math.exp(-e.deltaY * lines * (e.ctrlKey ? 0.01 : 0.0015)));
    }, { passive: false });
    new ResizeObserver(() => (this.fitted ? this.fit() : this.redraw())).observe(c);
  }
}
