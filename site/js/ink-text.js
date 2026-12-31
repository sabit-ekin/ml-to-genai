/* Typed text on the notes and slides (instructor, Dec 2026: add text; its font, size and color, and the color and thickness of a frame).
   A text is a mark like any other, so js/ink.js moves, turns, resizes, copies, prints and saves it:
     { tool: 'text', text, lines, font, b, size, color, w, fc, fix, pts }
   pts goes around the corners of its box, from the top left back to it (like a pasted picture); size (of the letters), w (the frame, 0 = none)
   and fix (a width set by hand, inside the margins) are in unit widths. `lines` is the text as it was broken into lines when it was typed,
   so that it looks the same in every window. This file knows how to break, draw and type a text; where it goes is up to ink.js. */
(function () {
  'use strict';
  const LINE = 1.3, PX = 0.4, PY = 0.22;   // height of a line and the margins inside the box, in letter sizes
  // name -> [the CSS token with the font, normal weight, bold weight]
  const FONTS = { sans: ['--ui', 400, 700], serif: ['--serif', 400, 700], head: ['--head', 500, 600], mono: ['--mono', 400, 600], hand: ['--hand', 400, 700] };
  const r5 = v => Math.round(v * 1e5) / 1e5;
  const face = s => FONTS[s.font] || FONTS.sans, weight = s => face(s)[s.b ? 2 : 1];
  const family = s => getComputedStyle(document.documentElement).getPropertyValue(face(s)[0]).trim() || 'sans-serif';
  const fontOf = (s, px) => `${weight(s)} ${px}px ${family(s)}`;

  /* ---------- fonts that are still on their way ---------- */
  const asked = new Set();
  const has = s => { try { return !document.fonts || document.fonts.check(fontOf(s, 16), s.text || 'A'); } catch (e) { return true; } };
  const load = s => (document.fonts ? document.fonts.load(fontOf(s, 16), s.text || 'A').catch(() => {}) : Promise.resolve());

  /* ---------- breaking into lines: the browser does it, in a hidden box, so that it is broken as in the field it is typed in ---------- */
  let gauge = null;
  function wrap(s, px, width) {
    if (!gauge) { gauge = document.createElement('div'); gauge.className = 'ink-gauge'; gauge.setAttribute('aria-hidden', 'true'); }
    if (!gauge.isConnected) document.body.appendChild(gauge);
    gauge.style.font = fontOf(s, px); gauge.style.lineHeight = LINE; gauge.style.width = Math.max(1, width) + 'px';
    const out = [], range = document.createRange();
    String(s.text).split('\n').forEach(par => {
      gauge.textContent = par || '\u200b';
      if (!par || gauge.getBoundingClientRect().height < 1.5 * LINE * px) { out.push(par); return; }
      const node = gauge.firstChild; let from = 0, i = 0, top = null;
      for (const c of par) {
        range.setStart(node, i); range.setEnd(node, i + c.length);
        const r = range.getClientRects()[0];
        if (r) { if (top != null && r.top > top + px * 0.5) { out.push(par.slice(from, i)); from = i; } top = r.top; }
        i += c.length;
      }
      out.push(par.slice(from));
    });
    gauge.textContent = '';
    return out;
  }
  const pen = document.createElement('canvas').getContext('2d');
  // Lines and box of a text, for a unit W px wide. room = how wide it may get by itself, in unit widths. The top left corner and the turn stay.
  function layout(s, W, room) {
    const px = s.size * W, inner = s.fix ? s.fix * W : Math.max(3 * px, room * W - 2 * PX * px);
    s.lines = wrap(s, px, inner);
    pen.font = fontOf(s, px);
    const w = s.fix ? inner : Math.min(inner, Math.max(0.6 * px, ...s.lines.map(l => pen.measureText(l.trimEnd()).width)) + 1);
    const bw = (w + 2 * PX * px) / W, bh = s.lines.length * LINE * s.size + 2 * PY * s.size, [a, b] = s.pts, u = turn(a, b), at = (x, y) => [r5(a[0] + x * u[0] - y * u[1]), r5(a[1] + x * u[1] + y * u[0])];
    s.pts = [a.slice(0, 2), at(bw, 0), at(bw, bh), at(0, bh), a.slice(0, 2)];
    return s;
  }
  function turn(a, b) { const d = b ? Math.hypot(b[0] - a[0], b[1] - a[1]) : 0; return d ? [(b[0] - a[0]) / d, (b[1] - a[1]) / d] : [1, 0]; }   // the direction the text runs in
  const inner = s => Math.hypot(s.pts[1][0] - s.pts[0][0], s.pts[1][1] - s.pts[0][1]) - 2 * PX * s.size;   // its width inside the margins

  /* ---------- drawing ---------- */
  function draw(ctx, s, W, color) {
    if (!s.pts.length) return;
    const [a, b, , d] = s.pts, u = turn(a, b), px = s.size * W, bw = Math.hypot(b[0] - a[0], b[1] - a[1]) * W, bh = Math.hypot(d[0] - a[0], d[1] - a[1]) * W;
    ctx.save();
    ctx.transform(u[0], u[1], -u[1], u[0], a[0] * W, a[1] * W);
    if (s.w) {
      const r = Math.min(0.2 * px, bh / 2, bw / 2);
      ctx.strokeStyle = color(s.fc || s.color); ctx.lineWidth = s.w * W; ctx.lineJoin = 'round';
      ctx.beginPath(); ctx.moveTo(r, 0); ctx.arcTo(bw, 0, bw, bh, r); ctx.arcTo(bw, bh, 0, bh, r); ctx.arcTo(0, bh, 0, 0, r); ctx.arcTo(0, 0, bw, 0, r); ctx.closePath(); ctx.stroke();
    }
    const f = fontOf(s, px);
    if (!asked.has(s.font + weight(s)) && !has(s)) { asked.add(s.font + weight(s)); load(s).then(() => api.onReady()); }   // drawn again once it is there
    ctx.font = f; ctx.fillStyle = color(s.color); ctx.textBaseline = 'alphabetic'; ctx.textAlign = 'left';
    const m = ctx.measureText('Hg'), up = m.fontBoundingBoxAscent || 0.95 * px, down = m.fontBoundingBoxDescent || 0.25 * px, base = (LINE * px - up - down) / 2 + up;
    (s.lines || []).forEach((l, i) => ctx.fillText(l, PX * px, PY * px + i * LINE * px + base));
    ctx.restore();
  }

  /* ---------- the field it is typed in: inside the unit, over its ink, so that it scrolls and turns with it ---------- */
  function edit(unit, s, { input, done }) {
    const el = document.createElement('div'); el.className = 'ink-type';
    el.innerHTML = '<div class="it-frame"></div><div class="it-in"><div class="it-copy" aria-hidden="true"></div><textarea rows="1" maxlength="3000" aria-label="Text on the page. Escape when you are done." autocapitalize="sentences" spellcheck="true"></textarea></div>';
    const area = el.querySelector('textarea'), copy = el.querySelector('.it-copy'), frame = el.querySelector('.it-frame');
    area.value = s.text;
    let W = 1, room = 1;
    const mirror = () => { copy.textContent = area.value + (/(^|\n)$/.test(area.value) ? '\u200b' : ''); };
    const place = (w, r) => {
      if (w) { W = w; room = r; }
      const px = s.size * W, u = turn(s.pts[0], s.pts[1]), st = el.style;
      st.left = s.pts[0][0] * W + 'px'; st.top = s.pts[0][1] * W + 'px'; st.font = fontOf(s, px); st.lineHeight = LINE; st.color = `var(${s.color})`;
      st.padding = `${PY * px}px ${PX * px}px`; st.transform = u[1] || u[0] < 0 ? `rotate(${Math.atan2(u[1], u[0])}rad)` : '';
      copy.style.width = s.fix ? s.fix * W + 'px' : 'max-content'; copy.style.maxWidth = s.fix ? 'none' : Math.max(3 * px, room * W - 2 * PX * px) + 'px';
      const f = s.w * W; frame.style.cssText = f ? `inset:${-f / 2}px;border:${f}px solid var(${s.fc || s.color});border-radius:${0.2 * px + f / 2}px` : 'display:none';
      mirror();
    };
    // nothing that happens in the field is for the page under it
    ['pointerdown', 'pointermove', 'pointerup', 'mousedown', 'click', 'dblclick', 'touchstart', 'touchmove', 'touchend', 'contextmenu', 'keyup', 'input', 'change', 'paste', 'copy', 'cut'].forEach(t => el.addEventListener(t, e => e.stopPropagation()));
    el.addEventListener('pointerdown', e => { if (e.target !== area) { e.preventDefault(); area.focus({ preventScroll: true }); } });
    area.addEventListener('input', () => { mirror(); s.text = area.value; input(); });
    area.addEventListener('keydown', e => {
      e.stopPropagation();
      if (e.isComposing) return;
      if (e.key === 'Escape' || (e.key === 'Enter' && (e.metaKey || e.ctrlKey))) { e.preventDefault(); done(); }
    });
    unit.appendChild(el);
    return { el, place, focus() { area.focus({ preventScroll: true }); area.setSelectionRange(area.value.length, area.value.length); }, close() { el.remove(); } };
  }

  const api = window.InkText = { FONTS, LINE, PX, PY, layout, inner, turn, draw, edit, has, load, onReady() {} };
})();
