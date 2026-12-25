/* sim-kit.js: the parts shared by the newer simulations and computed figures (Chapters 6 to 9, Dec 2026).
   window.Kit
     bench(el, sub, opts)  the usual frame: header, picture on the left (vis), controls on the right (panel); opts.wide = one column
     slider, seg, btns, metrics, note, select   controls; every one has a label and works with the keyboard
     svg(host, w, h, label, slideMax)   an <svg class="fig kit"> with .set(html); draw with .pf .ps .pd .pt inside <g class="p-blue">
     player(el, tick)      an animation clock that stops by itself when the simulation is off screen
     whenSeen(el, cb)      once, when the element first comes into view
     figure(el, spec)      a computed, non-interactive figure
   All drawing is SVG with the palette tokens, so light and dark themes need no code. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  let uid = 0;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const f1 = v => +(+v).toFixed(1), f2 = v => +(+v).toFixed(2);
  // numbers as people write them: a real minus sign, fixed decimals, no "-0.00"
  const num = (v, d = 2) => { const s = (+v).toFixed(d); return (+s === 0 ? s.replace('-', '') : s.replace('-', '\u2212')); };
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  // 0.0123 and 45.6 as they are; very small or large numbers as 1.2 × 10⁻⁷
  function sci(v, d = 1) {
    if (v === 0) return '0';
    const a = Math.abs(v);
    if (a >= 0.001 && a < 10000) return num(v, a >= 100 ? 0 : a >= 1 ? 2 : 4);
    const e = Math.floor(Math.log10(a) + 1e-12), m = v / Math.pow(10, e);
    return num(m, d) + ' × 10' + String(e).split('').map(c => SUP[c]).join('');
  }
  // seeded random numbers: u() uniform on [0, 1), n() standard normal
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const n = () => { let p = 0; while (p === 0) p = u(); return Math.sqrt(-2 * Math.log(p)) * Math.cos(2 * Math.PI * u()); };
    return { u, n };
  }
  const lin = (a, b, c, d) => v => c + (v - a) / (b - a) * (d - c);
  // path of y = fn(x) on [x0, x1], through the scales X and Y
  function curve(fn, x0, x1, X, Y, n = 80) {
    let d = '';
    for (let i = 0; i <= n; i++) { const x = x0 + (x1 - x0) * i / n; d += (i ? 'L' : 'M') + f1(X(x)) + ' ' + f1(Y(fn(x))); }
    return d;
  }
  const poly = pts => pts.map((p, i) => (i ? 'L' : 'M') + f1(p[0]) + ' ' + f1(p[1])).join('');
  const Kit = { esc, f1, f2, num, sci, rng, lin, curve, poly };
  root.Kit = Kit;
  if (typeof module !== 'undefined' && module.exports) module.exports = Kit;
  if (typeof document === 'undefined') return;

  const st = document.createElement('style');
  st.textContent = `
svg.fig.kit { max-height: none; width: 100%; touch-action: manipulation; }
html.slides svg.fig.kit { max-height: var(--kh, 17em); }
svg.fig.kit text { font-size: 15px; } svg.fig.kit text.sm { font-size: 13px; } svg.fig.kit text.h { font-size: 16.5px; } svg.fig.kit text.xl { font-size: 24px; font-weight: 700; }
svg.fig.kit text.mono { font-family: var(--mono); }
svg.fig.kit text.halo { paint-order: stroke; stroke: var(--surface); stroke-width: 4px; stroke-linejoin: round; }
svg.fig.kit .axis { stroke: var(--line-2, var(--gray)); }
svg.fig.kit .grid { stroke: var(--line); stroke-width: 1; fill: none; }
svg.fig.kit .thin { stroke-width: 1.4; } svg.fig.kit .thick { stroke-width: 3.6; } svg.fig.kit .dash { stroke-dasharray: 6 5; }
svg.fig.kit .hit { cursor: pointer; } svg.fig.kit .hit:focus-visible { outline: 3px solid var(--p-blue); outline-offset: 2px; }
svg.fig.kit .cellnum { font: 600 15px var(--mono); text-anchor: middle; fill: var(--ink); }
.kit-seg { display: flex; flex-wrap: wrap; border: 1.5px solid var(--p-blue); border-radius: 8px; overflow: hidden; }
.kit-seg button { flex: 1 1 auto; font: 600 .82em var(--ui); padding: .42em .6em; border: 0; background: var(--surface); color: var(--ink); cursor: pointer; }
.kit-seg button + button { border-left: 1px solid var(--line); }
.kit-seg button[aria-pressed="true"] { background: var(--p-blue); color: var(--surface); }
.kit-seg button:focus-visible { outline: 3px solid var(--p-gold); outline-offset: -3px; }
.kit-note { font: 400 .86em/1.45 var(--ui); background: var(--sunk); border-radius: 8px; padding: .5em .7em; color: var(--ink); overflow: hidden; min-height: var(--note-h, 4.4em); }
/* on a phone the same text takes about two more lines: keep room for them, so the frame does not change height */
@media (max-width: 520px) { .kit-note { min-height: calc(var(--note-h, 4.4em) + 3.1em); } .kit-m b { font-size: .86em; letter-spacing: -.04em; white-space: nowrap; } }
.kit-lab { font: 600 .82em var(--ui); }
.kit-sel { font: 600 .82em var(--ui); display: grid; gap: .2em; } .kit-sel select { font: inherit; padding: .3em .4em; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); color: var(--ink); width: 100%; }
.kit-wide { padding: .6em .8em .7em; display: grid; gap: .6em; }
.kit-wide .kit-row { display: flex; flex-wrap: wrap; gap: .6em 1em; align-items: center; }
.kit-wide .kit-row > .ctl { flex: 1 1 11em; } .kit-wide .kit-row > .kit-note { flex: 1 1 18em; }
.kit-stack { display: grid; } .kit-stack > * { grid-area: 1 / 1; }
.kit-fig { margin: .4em 0; }
html.slides .kit-fig { margin: .1em 0; }
`;
  document.head.appendChild(st);

  const mk = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const reduced = () => !!(root.GD && root.GD.reducedMotion && root.GD.reducedMotion());

  function bench(el, sub, o = {}) {
    el.innerHTML = '';
    const h = mk('div', 'bench-h', `<b>${esc(el.dataset.title || '')}</b>${sub ? `<span class="mini">${sub}</span>` : ''}`);
    if (o.wide) { const body = mk('div', 'kit-wide'), vis = mk('div'), panel = mk('div', 'kit-row'); body.append(vis, panel); el.append(h, body); return { body, vis, panel }; }
    const body = mk('div', 'bench-b'), vis = mk('div'), panel = mk('div', 'panel'); body.append(vis, panel); el.append(h, body);
    return { body, vis, panel };
  }
  function slider(host, label, o, cb) {
    const id = 'kit' + (++uid), fmt = o.fmt || (v => v), w = mk('div', 'ctl', `<div class="r"><label for="${id}">${label}</label><output for="${id}"></output></div><input type="range" id="${id}" min="${o.min}" max="${o.max}" step="${o.step || 1}">`);
    const inp = w.querySelector('input'), out = w.querySelector('output');
    const show = () => { out.textContent = fmt(+inp.value); inp.setAttribute('aria-valuetext', out.textContent); };
    inp.value = o.value; show(); inp.addEventListener('input', () => { show(); cb(+inp.value); }); host.append(w);
    return { get: () => +inp.value, set: v => { inp.value = v; show(); }, disable: d => { inp.disabled = d; }, input: inp, box: w };
  }
  function seg(host, label, items, k, cb) {
    const g = mk('div', 'kit-seg'); g.setAttribute('role', 'group'); g.setAttribute('aria-label', label);
    const bs = items.map((t, i) => { const b = mk('button', '', t); b.type = 'button'; b.onclick = () => { set(i); cb(i); }; g.append(b); return b; });
    const set = i => bs.forEach((b, j) => b.setAttribute('aria-pressed', String(i === j)));
    set(k); host.append(g); return { set, box: g };
  }
  function btns(host, items) {
    const g = mk('div', 'btns'); const bs = items.map(([t, primary, cb]) => { const b = mk('button', 'btn' + (primary ? ' primary' : ''), t); b.type = 'button'; b.onclick = cb; g.append(b); return b; });
    host.append(g); return bs;
  }
  function select(host, label, items, k, cb) {
    const id = 'kit' + (++uid), w = mk('div', 'kit-sel', `<label for="${id}">${label}</label><select id="${id}">${items.map((t, i) => `<option value="${i}">${esc(t)}</option>`).join('')}</select>`);
    const s = w.querySelector('select'); s.value = k; s.onchange = () => cb(+s.value); host.append(w); return { set: i => { s.value = i; }, box: w };
  }
  function metrics(host, labels) {
    const g = mk('div', 'metrics kit-m', labels.map(l => `<div><span>${l}</span><b>–</b></div>`).join('')); g.style.gridTemplateColumns = `repeat(${labels.length}, minmax(0, 1fr))`; host.append(g);
    const b = [...g.querySelectorAll('b')], s = [...g.querySelectorAll('span')];
    return { set: (...v) => v.forEach((t, i) => { if (t != null) b[i].textContent = t; }), label: (i, t) => { s[i].textContent = t; } };
  }
  // The message box keeps its height (em) whatever it says, so nothing moves under the pointer.
  function note(host, em = 4.4) { const n = mk('div', 'kit-note'); n.style.setProperty('--note-h', em + 'em'); n.setAttribute('aria-live', 'polite'); host.append(n); return n; }
  function svg(host, w, h, label, slideMax) {
    const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    s.setAttribute('viewBox', `0 0 ${w} ${h}`); s.setAttribute('class', 'fig kit'); s.setAttribute('role', 'img'); s.setAttribute('aria-label', label || '');
    if (slideMax) s.style.setProperty('--kh', slideMax + 'em');
    host.append(s);
    return { el: s, set: html => { s.innerHTML = html; }, label: t => s.setAttribute('aria-label', t), at: e => { const r = s.getScreenCTM(); if (!r) return [0, 0]; const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(r.inverse()); return [p.x, p.y]; } };
  }
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el); return io;
  }
  // tick(dt seconds) returns false when it is finished. The clock stops when the simulation leaves the screen.
  function player(el, tick, onState) {
    let raf = 0, last = 0;
    const run = t => {
      raf = 0;
      if (!el.isConnected || !el.offsetParent) { stop(); return; }
      const dt = last ? Math.min(0.1, (t - last) / 1000) : 0; last = t;
      if (tick(dt) === false) { stop(); return; }
      raf = requestAnimationFrame(run);
    };
    const stop = () => { const was = raf || last; cancelAnimationFrame(raf); raf = 0; last = 0; if (was && onState) onState(false); };
    const io = 'IntersectionObserver' in root ? new IntersectionObserver(es => { if (raf && es.every(e => !e.isIntersecting)) stop(); }) : null;
    if (io) io.observe(el);
    return { start() { if (raf) return; last = 0; raf = requestAnimationFrame(run); if (onState) onState(true); }, stop, get on() { return !!raf; }, destroy() { stop(); if (io) io.disconnect(); } };
  }
  function figure(el, spec) {
    el.classList.add('kit-fig'); el.innerHTML = '';
    const s = svg(el, spec.w, spec.h, spec.label, spec.max || 14); s.set(spec.draw());
    return { redraw() {}, destroy() {} };
  }
  // an arrow from (x1, y1) to (x2, y2); its color comes from the enclosing .p-… group
  function arrow(x1, y1, x2, y2, w = 2.6, head = 9) {
    const a = Math.atan2(y2 - y1, x2 - x1), L = Math.hypot(x2 - x1, y2 - y1); if (L < 0.5) return '';
    const hd = Math.min(head, L * 0.6), bx = x2 - hd * Math.cos(a), by = y2 - hd * Math.sin(a), s = hd * 0.55;
    return `<path d="M${f1(x1)} ${f1(y1)}L${f1(bx)} ${f1(by)}" class="ps" style="stroke-width:${w}"/><path d="M${f1(x2)} ${f1(y2)}L${f1(bx - s * Math.sin(a))} ${f1(by + s * Math.cos(a))}L${f1(bx + s * Math.sin(a))} ${f1(by - s * Math.cos(a))}Z" class="pd"/>`;
  }
  Object.assign(Kit, { mk, reduced, bench, slider, seg, btns, select, metrics, note, svg, whenSeen, player, figure, arrow });
})();
