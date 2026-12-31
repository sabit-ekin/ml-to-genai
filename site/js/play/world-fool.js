/* Playgrounds · World of neurons · Fool the network: change a few pixels until the network reads another digit, then follow the change
   from pixel to answer. The search and the comparison are world-fool-algo.js; this file is the panel, the marks in the world and the
   words. Opened by world.js (MODS.fool). Values in the link: ft target digit, fb most pixels, fs change per pixel, fx changed pixels. */
(function () {
  'use strict';
  const X = window.PGA['world-fool'], MANY = 200, GROW = 40;
  function css() {
    if (document.getElementById('wfo-style')) return;
    const s = document.createElement('style'); s.id = 'wfo-style'; s.textContent = `
.wfo-ch{display:grid;grid-template-columns:repeat(10,1fr);gap:3px;margin-top:6px}.wfo-ch button{min-width:0;height:30px;padding:0;border:1px solid var(--line);border-radius:7px;background:color-mix(in srgb,var(--surface) 80%,transparent);color:var(--ink);font:700 14.5px/1 var(--ui);cursor:pointer}.wfo-ch button:hover:not(:disabled){border-color:var(--ink-2)}.wfo-ch button[aria-checked="true"]{background:var(--p-gold);border-color:var(--p-gold);color:#17130a}.wo[data-sky="day"] .wfo-ch button[aria-checked="true"]{color:#fff}.wfo-ch button:disabled{opacity:.35;cursor:default}
.wfo-pads{display:grid;grid-template-columns:minmax(0,1.95fr) minmax(0,1fr);gap:4px 10px;align-items:start}.wfo-pads canvas{display:block;width:100%;aspect-ratio:1;border-radius:8px;background:#05070e;border:1px solid var(--line)}.wfo-pads .big{grid-row:1/5}.wfo-pads .big canvas{cursor:pointer;touch-action:manipulation}.wfo-pads .big canvas:focus-visible{outline:3px solid var(--p-blue);outline-offset:2px}.wfo-pads span{display:block;font:600 12px/1.35 var(--ui);color:var(--ink-2)}
.wfo-bar{display:grid;grid-template-columns:4.6em 1fr 3.5em;gap:8px;align-items:center;font:600 13px/1.5 var(--ui)}.wfo-bar b{font-family:var(--mono);text-align:right;font-weight:600}.wfo-bar i{display:block;height:9px;border-radius:5px;background:color-mix(in srgb,var(--ink) 12%,transparent);overflow:hidden}.wfo-bar i::before{content:"";display:block;height:100%;width:calc(var(--v)*100%);background:var(--c);border-radius:5px;transition:width .35s}
.wfo-n{display:flex;justify-content:space-between;gap:8px;font:600 13px/1.4 var(--ui);color:var(--ink-2)}.wfo-n b{color:var(--ink)}.wfo-n .over b{color:var(--p-orange)}
.wfo-st{display:flex;height:12px;border-radius:6px;overflow:hidden;gap:2px;margin:.4em 0}.wfo-st i{display:block;height:100%;min-width:0}.wfo-plot{display:block;width:100%;height:auto;margin-top:4px}.wfo-plot text{font:500 11.5px var(--ui);fill:var(--ink-2)}.wfo-plot .c{fill:var(--p-gold);font-weight:700}.wfo-plot .r{fill:var(--p-slate);font-weight:700}
.wo .wfo .btns{display:flex;flex-wrap:wrap;gap:5px;margin:0}.wo .wfo .btn{padding-left:8px;padding-right:8px}.wfo-n span{white-space:nowrap}.wo:has(.wfo):not([data-lev="inside"]):not([data-lev="ride"]) .wo-map{display:none}.wfo .ctl{margin-top:0}.wfo[data-wait="1"] section:not(.wfo-first){display:none}
@media (max-width:760px){.wfo-ch button{height:38px}.wfo-pads{grid-template-columns:minmax(0,1.7fr) minmax(0,1fr)}}`;
    document.head.appendChild(s);
  }
  (window.WorldMods = window.WorldMods || {}).fool = ctx => {
    const { A, E, PG, el, F, clamp, sg, sgn, still, snd, wo } = ctx, BEAT = 0.95;
    // base, F0: the picture as it was and what the network made of it; x: the changed picture; cmp: before against after
    let base = null, y0 = null, F0 = null, from = 0, t = null, x = null, F1 = null, cmp = null, rnd = null, side = 'after', lines = true, max = 8, str = 0.75;
    let play = null, failed = null, busy = false, trial = null, tries = 0, delta = null, ui = null, at = 27, padOn = false, pend = null, flare = new Map(), rk = 0;
    const N = () => ctx.N, G = () => ctx.G, L = () => ctx.N.L, set = () => X.changed(base, x), now = () => (trial || x), cur = () => ctx.FW, ready = () => ctx.trained() && !ctx.training();
    const pct = v => (v > 0 && v < 0.001 ? '<0.1%' : ctx.pct(v)), nm = ctx.nm, Nm = ctx.Nm, word = n => (n === 1 ? '1 pixel' : `${n} pixels`), share = v => Math.round(100 * v) + '%';

    /* ---------- the picture ---------- */
    function put(X1, how) { busy = true; ctx.showPicture(X1, y0, how || 'fade'); busy = false; }
    // a new starting point: the picture that the world shows now
    function rebase() {
      base = Float64Array.from(ctx.x); y0 = ctx.y; F0 = A.forward(N(), base); from = F0.guess; x = base.slice(); play = failed = trial = null; side = 'after'; flare.clear();
      if (t == null || t === from) t = Array.from(F0.p, (p, k) => [p, k]).sort((a, b) => b[0] - a[0]).filter(q => q[1] !== from)[0][1];
      settle();
    }
    // after every change of the picture: compare with before, and with random changes of the same size
    function settle() {
      F1 = A.forward(N(), now()); cmp = X.compare(N(), F0, F1); delta = null; const n = set().length;
      if (n && !play && !trial) { rnd = X.randoms(N(), base, x, t, MANY); const g = new Float64Array(L() + 1); for (let k = 0; k < GROW; k++) X.compare(N(), F0, A.forward(N(), X.random(base, x, k))).grow.forEach((v, l) => (g[l] += v / GROW)); rnd.grow = Array.from(g); rnd.mine = cmp.grow; } else if (!n) rnd = null;
      if (side === 'before' && !n) side = 'after'; paint();
    }
    function show(how) { put(side === 'before' ? base : now(), how); settle(); ctx.redraw(); ctx.say(); ctx.refreshCard(); ctx.save(); }
    const fooled = () => F1 && F1.guess === t && !trial;
    function flip(i) {   // by hand: more ink on an empty pixel, less on a full one; a changed pixel goes back
      if (!ready() || !base) return; if (play) finish(); trial = failed = null; side = 'after';
      if (Math.abs(x[i] - base[i]) > 1e-9) x[i] = base[i]; else { x[i] = base[i] < 0.5 ? Math.min(1, base[i] + str) : Math.max(0, base[i] - str); flare.set(i, ctx.now); }
      at = i; snd.note(i % 12, 0.05); show('fade'); if (F1.guess === t) win();
    }
    function win() { ctx.fire(); snd.chord([0, 2, 4, 7]); }
    function search() {
      if (!ready()) return; wo.classList.remove('showdeck'); trial = failed = null; side = 'after'; x = base.slice(); flare.clear(); const r = X.find(N(), base, t, { max, strength: str });
      if (ctx.V.lev !== 'world') ctx.go('world'); play = { r, k: 0, t: 0.35 }; if (still) { finish(); return; } show('fade');
    }
    function apply(c) { x[c.i] = c.v; flare.set(c.i, ctx.now); snd.note(c.i % 12, 0.07); }
    function finish() { const p = play; if (!p) return; while (p.k < p.r.path.length) apply(p.r.path[p.k++]); play = null; failed = p.r.ok ? null : { asked: p.r.asked, max, str }; show('fade'); if (p.r.ok) win(); }
    function one() {   // the best next pixel, and nothing more
      if (!ready()) return; if (play) finish(); trial = failed = null; side = 'after'; const c = X.next(N(), base, x, t, str); if (!c) { failed = { stuck: true }; ctx.say(); return; } apply(c); show('fade'); if (F1.guess === t) win();
    }
    function again() { play = failed = trial = null; side = 'after'; x = base.slice(); flare.clear(); show('fade'); if (ctx.V.lev !== 'world') ctx.go('world'); }
    function atRandom() { if (!set().length) return; if (play) finish(); wo.classList.remove('showdeck'); side = 'after'; trial = X.random(base, x, tries++ % MANY); flare.clear(); X.changed(base, trial).forEach(i => flare.set(i, ctx.now)); show('wave'); }
    function flipSide(v) { side = v || (side === 'after' ? 'before' : 'after'); show('fade'); }
    function target(d) { if (d === from || !ready()) return; t = d; play = failed = trial = null; x = base.slice(); flare.clear(); side = 'after'; show('fade'); }
    const newPic = d => { ctx.nextPic(d); rebase(); ctx.redraw(); ctx.say(); ctx.refreshCard(); ctx.save(); };
    // skip pictures that the network misreads even before anybody touches them
    function goodPic() { const T = A.images('test'); let d = 0; while (d < T.n && A.forward(N(), T.X[(ctx.st.d + d) % T.n]).guess !== T.y[(ctx.st.d + d) % T.n]) d++; if (d) ctx.nextPic(d); }

    /* ---------- the panel ---------- */
    function build() {
      const p = ctx.panel('Fool the network'); p.classList.add('wfo'); ui = { p };
      const a = el(p, 'section', 'wfo-first'); a.style.borderTop = '0'; a.style.paddingTop = '0'; ui.lead = el(a, 'p', '', ''); ui.ch = el(a, 'div', 'wfo-ch'); ui.ch.setAttribute('role', 'radiogroup'); ui.ch.setAttribute('aria-label', 'Digit it should read');
      ui.ch.innerHTML = Array.from({ length: 10 }, (_, d) => `<button type="button" role="radio" data-d="${d}">${d}</button>`).join(''); ui.ch.addEventListener('click', e => { const b = e.target.closest('[data-d]'); if (b) target(+b.dataset.d); });
      const b = el(p, 'section'); b.innerHTML = `<div class="wfo-pads"><div class="big"><canvas width="256" height="256" tabindex="0" role="application"></canvas><span>${ctx.TOUCH ? 'Tap' : 'Click'} to change it</span></div><span>Original</span><canvas width="128" height="128" role="img" aria-label="The original picture"></canvas><span>Difference</span><canvas width="128" height="128" role="img" aria-label="The difference: blue with a plus has more ink, orange with a minus has less"></canvas></div>`;
      [ui.pad, ui.orig, ui.diff] = b.querySelectorAll('canvas'); ui.count = el(b, 'div', 'wfo-n'); ui.count.style.marginTop = '8px'; ui.bars = el(b, 'div'); ui.bars.style.marginTop = '4px';
      ui.pad.addEventListener('pointerdown', e => { if (e.button > 0) return; const r = ui.pad.getBoundingClientRect(); flip(clamp(Math.floor((e.clientY - r.top) / r.height * 8), 0, 7) * 8 + clamp(Math.floor((e.clientX - r.left) / r.width * 8), 0, 7)); });
      ui.pad.addEventListener('focus', () => { padOn = ui.pad.matches(':focus-visible'); paint(); }); ui.pad.addEventListener('blur', () => { padOn = false; paint(); });
      ui.pad.addEventListener('keydown', e => { const m = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -8, ArrowDown: 8 }[e.key]; padOn = true; if (m) { const c = at & 7; if (!(m === -1 && c === 0) && !(m === 1 && c === 7)) at = clamp(at + m, 0, 63) === at + m ? at + m : at; paint(); } else if (e.key === ' ' || e.key === 'Enter') flip(at); else return; e.preventDefault(); e.stopPropagation(); });
      const c = el(p, 'section'); c.style.display = 'grid'; c.style.gap = '8px'; ui.go = PG.ui.buttons(c, [{ label: 'Find it', title: 'Search for the pixels that make it read your digit', primary: true, onClick: search }, { label: 'One pixel', title: 'Change only the best next pixel', onClick: one }, { label: 'Undo all', title: 'Back to the original picture', onClick: again }]);
      ui.max = PG.ui.slider(c, { label: 'At most', min: 1, max: 16, step: 1, value: max, fmt: word, onInput(v) { max = v; failed = null; count(); }, onChange: () => { ctx.say(); ctx.save(); } });
      ui.str = PG.ui.slider(c, { label: 'Change per pixel, up to', min: 0.25, max: 1, step: 0.05, value: str, fmt: v => F(v), onInput(v) { str = v; failed = null; }, onChange: () => { ctx.say(); ctx.save(); } });
      ui.go2 = PG.ui.buttons(b.querySelector('.big'), [{ label: '◀&#xFE0E;', title: 'Previous picture', onClick: () => newPic(-1) }, { label: '▶&#xFE0E;', title: 'Next picture', onClick: () => newPic(1) }]); ui.go2.btns[0].setAttribute('aria-label', 'Previous picture'); ui.go2.btns[1].setAttribute('aria-label', 'Next picture'); const sp = el(ui.go2.el, 'span', '', 'picture');sp.style.alignSelf = 'center'; ui.go2.el.style.marginTop = '4px';
      const v = ui.view = el(p, 'section'); v.style.display = 'grid'; v.style.gap = '8px'; ui.side = PG.ui.seg(v, { label: 'The world shows', options: [['before', 'Before'], ['after', 'After']], value: 'after', onChange: q => { trial = null; flipSide(q); } });
      ui.lines = PG.ui.check(v, { label: 'Light up only what changed', value: lines, onChange(q) { lines = q; ctx.redraw(); } }); ui.woke = el(v, 'p'); ui.woke.style.margin = '0';
      const r = ui.rnd = el(p, 'section'); r.innerHTML = '<h3>The same amount at random</h3><p></p><div class="wfo-st" role="img"></div><svg class="wfo-plot" viewBox="0 0 224 114" role="img"></svg>'; ui.rp = r.querySelector('p'); ui.rs = r.querySelector('.wfo-st'); ui.rg = r.querySelector('svg'); ui.rb = PG.ui.buttons(r, [{ label: 'Show me one', onClick: atRandom }]); ui.rb.el.style.marginTop = '6px';
    }
    const shade = v => `rgb(${Math.round(10 + 190 * v)},${Math.round(14 + 215 * v)},${Math.round(26 + 229 * v)})`;
    function grid(c, V, o) {
      const g = c.getContext('2d'), n = c.width / 8, k = c.width / 128; g.fillStyle = '#05070e'; g.fillRect(0, 0, c.width, c.width);
      for (let i = 0; i < 64; i++) {
        const X0 = (i & 7) * n, Y0 = (i >> 3) * n, d = now()[i] - base[i]; let col = V && shade(V[i]); if (o === 'diff') col = Math.abs(d) < 1e-9 ? '#0d1222' : d > 0 ? `rgba(124,176,255,${0.35 + 0.65 * d})` : `rgba(255,159,90,${0.35 - 0.65 * d})`;
        g.fillStyle = col; g.fillRect(X0 + k * 0.6, Y0 + k * 0.6, n - k * 1.2, n - k * 1.2);
        if (Math.abs(d) > 1e-9 && o === 'diff') { g.strokeStyle = '#05070e'; g.lineWidth = 2 * k; g.beginPath(); g.moveTo(X0 + n * 0.25, Y0 + n / 2); g.lineTo(X0 + n * 0.75, Y0 + n / 2); if (d > 0) { g.moveTo(X0 + n / 2, Y0 + n * 0.25); g.lineTo(X0 + n / 2, Y0 + n * 0.75); } g.stroke(); }
        if (Math.abs(d) > 1e-9 && o === 'mark') { g.strokeStyle = d > 0 ? '#7cb0ff' : '#ff9f5a'; g.lineWidth = 1.6 * k; g.strokeRect(X0 + 1.4 * k, Y0 + 1.4 * k, n - 2.8 * k, n - 2.8 * k); }
        if (o === 'mark' && padOn && i === at) { g.strokeStyle = '#fff'; g.lineWidth = k; g.strokeRect(X0 + 3.4 * k, Y0 + 3.4 * k, n - 6.8 * k, n - 6.8 * k); }
      }
    }
    function count() { const n = X.changed(base, now()).length; ui.count.innerHTML = `<span class="${n > max ? 'over' : ''}"><b>${word(n)}</b> changed</span><span>ink <b>${F(X.ink(base, now()))}</b></span>`; }
    function paint() {
      if (!ui) return; const ok = ready() && base; ui.p.dataset.wait = ok ? '0' : '1'; ui.ch.style.display = ok ? '' : 'none';
      if (!ok) { ui.lead.textContent = 'This needs a network that can read digits.'; return; }
      ui.lead.innerHTML = `It reads this picture as <b>${from}</b>${y0 != null && y0 !== from ? ` (wrong already: it is a ${y0})` : ''}. Make it read a`;
      ui.ch.querySelectorAll('button').forEach((b, d) => { b.disabled = d === from; b.setAttribute('aria-checked', d === t); b.tabIndex = d === t ? 0 : -1; if (d === from) b.title = 'It reads this one now'; else b.removeAttribute('title'); });
      grid(ui.orig, base); grid(ui.pad, now(), 'mark'); grid(ui.diff, null, 'diff'); count(); ui.pad.setAttribute('aria-label', `The changed picture, 8 by 8 pixels. Arrow keys choose a pixel, Space changes it. Now row ${(at >> 3) + 1}, column ${(at & 7) + 1}, ${F(now()[at])}.`);
      const bar = (d, c) => `<div class="wfo-bar" style="--c:${c};--v:${F1.p[d].toFixed(4)}"><span>reads ${d}</span><i></i><b>${pct(F1.p[d])}</b></div>`; const h = bar(from, 'var(--p-slate)') + bar(t, 'var(--p-gold)');
      if (ui.bars.childElementCount !== 2) ui.bars.innerHTML = h; else [from, t].forEach((d, k) => { const q = ui.bars.children[k]; q.style.setProperty('--v', F1.p[d].toFixed(4)); q.firstChild.textContent = `reads ${d}`; q.lastChild.textContent = pct(F1.p[d]); });
      const n = set().length; ui.go.btns[1].disabled = !!play; ui.go.btns[2].disabled = !n; ui.view.style.display = n ? 'grid' : 'none'; ui.woke.innerHTML = cmp.on + cmp.off ? `<b>${cmp.on}</b> silent neurons woke up, <b>${cmp.off}</b> fell silent.` : ''; ui.woke.hidden = !(cmp.on + cmp.off); ui.side.set(side, true); ui.rnd.style.display = rnd && !play ? '' : 'none';
      if (rnd && !play) {
        const o = rnd.n - rnd.same - rnd.hit; ui.rp.innerHTML = `${rnd.n} random changes, each with ${word(n)} and the same ink: <b>${rnd.same}</b> still read ${from}, <b>${rnd.hit}</b> read ${t}${o ? `, ${o} something else` : ''}.`;
        ui.rs.setAttribute('aria-label', `${rnd.same} still ${from}, ${o} other, ${rnd.hit} read ${t}`); ui.rs.innerHTML = [[rnd.same, 'slate'], [o, 'teal'], [rnd.hit, 'gold']].filter(q => q[0]).map(q => `<i style="flex:${q[0]};background:var(--p-${q[1]})"></i>`).join('');
        // how large the change is in every layer, chosen against random
        const a = rnd.mine, b = rnd.grow, m = Math.max(...a, ...b, 0.1), PX = l => 14 + l * 190 / L(), PY = v => 90 - 56 * v / m, ln = v => v.map((q, l) => `${l ? 'L' : 'M'}${PX(l).toFixed(1)} ${PY(q).toFixed(1)}`).join('');
        ui.rg.setAttribute('aria-label', `Size of the change in every layer. Chosen pixels: ${a.map(share).join(', ')}. Random pixels, mean: ${b.map(share).join(', ')}.`);
        ui.rg.innerHTML = `<text x="0" y="11">size of the change, layer by layer</text><path d="M10 90H214" stroke="var(--line)" fill="none"/><path d="${ln(b)}" stroke="var(--p-slate)" stroke-width="2.4" stroke-dasharray="5 4" fill="none"/><path d="${ln(a)}" stroke="var(--p-gold)" stroke-width="2.8" fill="none"/>${a.map((q, l) => `<circle cx="${PX(l)}" cy="${PY(q)}" r="3.2" fill="var(--p-gold)"/>`).join('')}<text class="c" x="${PX(L() - 1) - 4}" y="${Math.min(PY(a[L() - 1]), PY(a[Math.max(0, L() - 2)])) - 8}" text-anchor="end">chosen</text><text class="r" x="${PX(L() - 1) - 4}" y="${Math.max(PY(b[L() - 1]), PY(b[Math.max(0, L() - 2)])) + 14}" text-anchor="end">random</text><text x="0" y="109">picture</text><text x="222" y="109" text-anchor="end">answers</text>`;
      }
    }

    /* ---------- the marks in the world. labels() runs after world.js has filled E.balls, E.tiles and E.links, so what is written here wins ---------- */
    const MARK = Math.fround(0.0031);   // a value that only this file writes: the links are ours until world.js fills them again
    function changeLinks() {
      const n = N(), D = E.links, V = ctx.V, foc = V.lev === 'neuron' || V.lev === 'inside'; if (D[2] === MARK) return;
      if (!delta) { delta = { v: new Float32Array(G().nl), cut: [] }; for (let l = 1; l <= n.L; l++) { const a = F0.a[l - 1], b = F1.a[l - 1], w = n.W[l], p = n.sizes[l - 1], o = G().off[l - 1], q1 = w.length; let m = 1e-9; for (let q = 0; q < q1; q++) { const c = w[q] * (b[q % p] - a[q % p]); delta.v[o + q] = c; if (Math.abs(c) > m) m = Math.abs(c); } const s = new Float32Array(q1); for (let q = 0; q < q1; q++) { const c = delta.v[o + q]; s[q] = Math.abs(delta.v[o + q] = Math.sign(c) * Math.pow(Math.abs(c) / m, 0.75)); } s.sort(); delta.cut.push(Math.max(1e-4, s[Math.min(q1 - 1, Math.floor(q1 * (1 - ctx.st.show / 100)))])); } }
      for (let l = 1; l <= n.L; l++) { const p = n.sizes[l - 1], m = n.sizes[l], o = G().off[l - 1], few = clamp(900 / (p * m * ctx.st.show / 100), 0.45, 1.25); for (let j = 0, q = o; j < m; j++) for (let i = 0; i < p; i++, q++) { const c = delta.v[q]; let v = Math.abs(c) >= delta.cut[l - 1] ? few : 0; if (foc) v = (l === V.l && j === V.j) || (l === V.l + 1 && i === V.j) ? 1.25 : v * 0.18; D[q * 4] = c || 1e-6; D[q * 4 + 1] = c; D[q * 4 + 2] = v; } }
      D[2] = MARK; E.push();
    }
    function labels(small) {
      if (!base || !ready() || !F1) return; const V = ctx.V, g = G(), y = now(), C = X.changed(base, y), on = side === 'after' && C.length > 0, foc = V.lev === 'neuron' || V.lev === 'inside' || V.lev === 'ride';
      // changed pixels stand out of the picture, as far as they were changed
      for (let i = 0; i < 64; i++) { const d = on ? Math.abs(y[i] - base[i]) : 0, a = flare.has(i) ? ctx.now - flare.get(i) : 9, k = still ? 1 : ctx.smooth(0, 0.5, a) * (1 + 0.5 * Math.exp(-a * 2.2) * Math.sin(Math.min(a, 3) * 9)), h = d > 1e-9 ? (0.5 + 1.9 * d) * k : 0; E.bar(i, g.pos[0][i][0] + h, 0.38 + h); if (d > 1e-9) { const q = i * 4; E.tiles[q + 1] = 0.75 + (still ? 0 : 0.25 * Math.sin(ctx.now * 4 + i)) + 1.2 * Math.exp(-a * 2); if (!foc) E.tiles[q + 2] = 1; } }
      if (!on) return;
      const over = V.lev !== 'inside' && V.lev !== 'ride' && !ctx.trip;
      if (lines && over) { changeLinks(); for (const p of cmp.list) { const q = g.ball(p.l, p.j) * 4; E.balls[q] = Math.pow(p.r, 0.75) * 1.05; } }
      if (!over || ctx.flight && foc) return;
      if (V.lev === 'world' || (V.lev === 'layer' && V.l === 0)) C.slice().sort((a, b) => Math.abs(y[b] - base[b]) - Math.abs(y[a] - base[a])).slice(0, small ? 3 : 8).forEach(i => { const p = g.pos[0][i], d = y[i] - base[i]; ctx.lab('fp' + i, [p[0] + 1 + 3.8 * Math.abs(d), p[1], p[2]], `<b>${sg(d)}</b>`, 'tag', { c: sgn(d), box: small ? [54, 24] : [62, 28] }); });
      if (V.lev === 'world' && !play) for (let l = 1; l < L(); l++) { if (small && l !== L() - 1) continue; const p = cmp.list.find(q => q.l === l); if (!p || p.r < 0.05) continue; const c = g.pos[l][p.j], s = ctx.proj(c); E.balls[g.ball(l, p.j) * 4 + 1] += 0.7; if (!s || g.pos[L()].some(a => { const q = ctx.proj(a); return q && Math.abs(q[0] - s[0]) < 80 && Math.abs(q[1] - s[1] + 24) < 34; })) continue; ctx.lab('fn' + l, [c[0], c[1] + g.r[l] * 1.5, c[2]], `${l}.${p.j + 1}: ${F(p.a)} → <b>${F(p.b)}</b>`, 'tag', { c: sgn(p.d), dy: -14, box: [130, 30] }); }
      if (V.lev === 'neuron' && V.l > 0 && V.l < L()) { const c = g.pos[V.l][V.j]; ctx.lab('fb', [c[0], c[1] - g.r[V.l] * 1.5, c[2]], `before ${F(F0.a[V.l][V.j])} · now <b>${F(F1.a[V.l][V.j])}</b>`, 'tag', { c: sgn(F1.a[V.l][V.j] - F0.a[V.l][V.j]), dy: 16 }); }
    }
    // the tile of the wall that is really under the pointer: every tile is a box from the wall to its front, the nearest one wins
    let ptr = null; const seen = e => { const r = ctx.cv.getBoundingClientRect(); ptr = [e.clientX - r.left, e.clientY - r.top]; };
    function tile() {
      if (!ptr) return -1; const P = G().pos[0], A0 = P[0], Z = [P[1][1] - A0[1], P[1][2] - A0[2]], Y = [P[8][1] - A0[1], P[8][2] - A0[2]], X1 = now(); let b = -1, bw = 1e9;
      for (let i = 0; i < 64; i++) for (let s = 0, end = 0.76 + (side === 'after' && Math.abs(X1[i] - base[i]) > 1e-9 ? 2 * (0.5 + 1.9 * Math.abs(X1[i] - base[i])) : 0); s <= end + 0.3; s += 0.3) {
        const x0 = P[i][0] - 0.38 + Math.min(s, end), c = ctx.proj([x0, P[i][1], P[i][2]]); if (!c || c[2] >= bw) continue; const u = ctx.proj([x0, P[i][1] + Z[0], P[i][2] + Z[1]]), v = ctx.proj([x0, P[i][1] + Y[0], P[i][2] + Y[1]]); if (!u || !v) continue;
        const a = u[0] - c[0], d = u[1] - c[1], e = v[0] - c[0], f = v[1] - c[1], D = a * f - d * e, px = ptr[0] - c[0], py = ptr[1] - c[1]; if (Math.abs(D) < 1e-6) continue; if (Math.abs((px * f - py * e) / D) <= 0.5 && Math.abs((a * py - d * px) / D) <= 0.5) { b = i; bw = c[2]; }
      }
      return b;
    }
    let yaw = null;
    function frame(dt) {
      const h = ctx.hov; if (h && h.l === 0 && base && ctx.V.lev !== 'neuron') { const i = tile(); if (i >= 0) h.j = i; }   // the core takes the tile beside it when they overlap
      // the camera of the world wanders when nobody touches it; here only a quarter of that, so that the wall stays in view and easy to click
      const c0 = ctx.cam; if (ctx.V.lev === 'world' && !ctx.flight && !ctx.trip && !ctx.cinema) { if (yaw != null && Math.abs(c0.yaw - yaw) < 0.03 * dt) c0.yaw = yaw + (c0.yaw - yaw) * 0.25; yaw = c0.yaw; } else yaw = null;
      if (!play) return; if (ctx.flight) return; play.t -= dt; if (play.t > 0) return; const p = play, c = p.r.path[p.k];
      if (!c) { finish(); return; } p.k++; p.t = p.k === p.r.path.length ? 1.0 : BEAT; apply(c); show('fade');
    }

    /* ---------- the words ---------- */
    const most = k => { rk = k % Math.min(12, cmp.list.length); const p = cmp.list[rk]; ctx.go('neuron', p.l, p.j); };
    function say() {
      const k = 'Fool the network', V = ctx.V;
      if (ctx.training()) return { k, t: 'It is learning to read first', p: `Step ${ctx.T.step} of training. When it is done, you can try to fool it.`, b: [] };
      if (!ctx.trained()) return ctx.askTrain('You can only fool a network that can read. Once it reads digits, a few changed pixels will be enough to mislead it.');
      if (!base || !F1 || V.lev === 'ride' || (V.lev === 'layer' && !set().length)) return null; const n = set().length, back = { t: 'Go outside', f: () => ctx.go('world') };
      if (V.lev === 'neuron' || V.lev === 'inside') {
        if (!n || V.l === 0) return null; const l = V.l, j = V.j, end = l === L(), a = end ? F0.p[j] : F0.a[l][j], b = end ? F1.p[j] : F1.a[l][j], z0 = F0.z[l][j], z1 = F1.z[l][j], v = q => (end ? pct(q) : F(q)), woke = !end && Math.abs(a) < 1e-9 && Math.abs(b) > 1e-9, slept = !end && Math.abs(a) > 1e-9 && Math.abs(b) < 1e-9;
        return { k: `${Nm(l, j)} · ${trial ? 'random change' : 'your change'}`, t: woke ? `Silent before, now it sends ${v(b)}` : slept ? `It sent ${v(a)}, now it is silent` : `${end ? 'Probability' : 'It sent'} ${v(a)} before, ${v(b)} now`, p: `Its sum went from <b>${F(z0)}</b> to <b>${F(z1)}</b>. ${V.lev === 'inside' ? 'Switch between before and after and watch the bead.' : l === 1 ? 'Only the changed pixels did that.' : `Its ${N().sizes[l - 1]} inputs did that, not the pixels directly.`} The world shows <b>${side}</b>.`,
          b: [V.lev === 'inside' ? { t: side === 'after' ? 'Show before' : 'Show after', on: true, f: () => flipSide() } : { t: 'Go inside', on: true, f: () => ctx.go('inside') }, V.lev === 'inside' ? { t: 'Step outside', f: () => ctx.go('neuron') } : { t: side === 'after' ? 'Show before' : 'Show after', f: () => flipSide() }, { t: 'Next in the list', f: () => most(rk + 1) }, back] };
      }
      if (V.lev === 'layer' && !play) return null;
      if (play) { const q = play.r.path.length; return { k: `${k} · ${from} to ${t}`, t: play.k ? `Pixel ${play.k} of ${q}: ${pct(F1.p[t])} for ${t}` : `Looking for the pixels that say ${t}`, p: play.k ? `It says <b>${F1.guess}</b> now. Every step takes the pixel that helps ${t} the most.` : 'The slope of the loss shows which pixels to try. Then each one is tested on the network.', b: [{ t: 'Skip to the end', on: true, f: finish }] }; }
      if (trial) return { k: `${k} · at random`, t: F1.guess === from ? `The same ink at random: still ${from}, ${pct(F1.p[from])} sure` : `This random change made it read ${F1.guess}`, p: `${word(X.changed(base, trial).length)} changed, as strongly as yours, but anywhere. ${rnd ? `Of ${rnd.n} such tries, <b>${rnd.same}</b> still read ${from}. ` : ''}It is not the amount of ink that fools the network. It is the place.`, b: [{ t: 'Back to the chosen pixels', on: true, f: () => { trial = null; flare.clear(); show('wave'); } }, { t: 'Another random one', f: atRandom }] };
      if (side === 'before') return { k: `${k} · before`, t: `The original: ${from}, ${pct(F0.p[from])} sure`, p: 'The world shows the picture before you changed it.', b: [{ t: 'Show after', on: true, f: () => flipSide() }] };
      if (failed) return failed.stuck ? { k, t: 'No further pixel helps', p: `With at most ${F(str)} per pixel, none of the pixels it tried brings ${t} forward. Take back a pixel, or allow a stronger change.`, b: [{ t: 'Start over', on: true, f: again }] } : { k: `${k} · ${from} to ${t}`, t: `Not possible with ${word(failed.max)}, as far as it looked`, p: `After ${word(n)} it still reads ${F1.guess}, and gives ${t} <b>${pct(F1.p[t])}</b>. ${n < failed.max ? 'No other pixel it tried helps. ' : ''}The search takes the best pixel each time, so a better combination may exist. Allow more pixels or a stronger change.`, b: [...(max < 16 ? [{ t: `Try with ${Math.min(16, max + 4)} pixels`, on: true, f: () => { max = Math.min(16, max + 4); ui.max.set(max, true); search(); } }] : []), ...(str < 1 ? [{ t: 'Stronger change', on: max >= 16, f: () => { str = 1; ui.str.set(1, true); search(); } }] : []), { t: 'Start over', f: again }] };
      if (fooled()) return { k: `${k} · ${from} to ${t}`, t: `${n === 1 ? '1 pixel' : n + ' pixels'} changed: now it reads ${t}, ${pct(F1.p[t])} sure`, p: `Compare the two pictures: would you call it a ${t}? Random changes of the same size left the answer alone <b>${rnd ? rnd.same : 0}</b> of ${MANY} times.${rnd && rnd.grow[L()] < rnd.grow[0] && cmp.grow[L()] > cmp.grow[0] ? ' They fade on the way to the answers. This one was chosen to grow.' : ''}`, b: [{ t: 'Fly to the most changed neuron', on: true, f: () => most(0) }, { t: 'Show before', f: () => flipSide() }, { t: 'Same ink at random', f: atRandom }, { t: 'Start over', f: again }] };
      if (n) return { k: `${k} · ${from} to ${t}`, t: `${word(n)} changed: it reads ${F1.guess}, ${pct(F1.p[F1.guess])} sure`, p: `${F1.guess !== from ? 'It changed its mind, but not to your target. ' : ''}The answer ${t} went from <b>${pct(F0.p[t])}</b> to <b>${pct(F1.p[t])}</b>. ${ctx.TOUCH ? 'Tap' : 'Click'} more pixels, in the panel or on the wall, or let it find them.`, b: [{ t: 'Best next pixel', on: true, f: one }, { t: 'Find it for me', f: search }, { t: 'Start over', f: again }] };
      return { k, t: `It reads ${from}. Can you make it read ${t}?`, p: `${y0 != null && y0 !== from ? `It is really a ${y0}, so it is wrong already. ` : ''}Click pixels on the wall to add or remove ink, or let it search for at most <b>${word(max)}</b>.`, b: [{ t: 'Find it for me', on: true, f: search }, { t: `Not ${t}, another digit`, f: () => { let d = (t + 1) % 10; if (d === from) d = (d + 1) % 10; target(d); } }, { t: 'Next picture', f: () => newPic(1) }] };
    }
    function explain() {
      const V = ctx.V, n = base && F1 ? X.changed(base, now()).length : 0; if (!n || !ready()) return null; const gold = 'var(--p-gold)';
      if (V.lev === 'world' || V.lev === 'layer') {
        const L1 = cmp.list.filter(p => V.lev === 'world' || V.l === 0 || V.l === L() || p.l === V.l).slice(0, 6), name = l => (l === 0 ? 'Picture' : l === L() ? 'Answers' : `Layer ${l}`);
        return { kicker: trial ? 'Before and after a random change' : 'Before and after', color: gold, title: `${cmp.on} neurons woke up, ${cmp.off} fell silent`, body: `<p>They changed the most (click one to fly there):</p><ul class="wo-lst">${L1.map(p => `<li><button type="button" data-n="${p.l},${p.j}" style="--c:${sgn(p.d)}">${Nm(p.l, p.j)}<b>${F(p.a)} → ${F(p.b)}</b></button></li>`).join('')}</ul><p>Size of the change, as a share of the layer:</p>`, rows: cmp.grow.map((v, l) => [name(l), share(v) + (rnd && !trial ? ` <span style="color:var(--ink-2)">(random ${share(rnd.grow[l])})</span>` : '')]), foot: 'Size of the change: length of the difference divided by the length of the values before.' };
      }
      if ((V.lev === 'neuron' || V.lev === 'inside') && V.l > 0) {
        const l = V.l, j = V.j, end = l === L(), R = X.reasons(N(), F0, F1, l, j), z0 = F0.z[l][j], z1 = F1.z[l][j], v = q => (end ? pct(q) : F(q)), rest = R.slice(4).reduce((s, p) => s + p.c, 0);
        return { kicker: 'Before and after', color: gold, title: Nm(l, j), rows: [['Sum z before', F(z0)], ['Sum z now', F(z1)], [end ? 'Probability before' : 'It sent before', v(end ? F0.p[j] : F0.a[l][j])], [end ? 'Probability now' : 'It sends now', v(end ? F1.p[j] : F1.a[l][j])]], body: `<p>What moved its sum: weight × change of the input</p><ul class="wo-lst">${R.slice(0, 4).filter(p => Math.abs(p.c) > 1e-9).map(p => `<li><button type="button" ${l === 1 ? `data-n="0,${p.i}"` : `data-n="${l - 1},${p.i}"`} style="--c:${sgn(p.c)}">${l === 1 ? `row ${(p.i >> 3) + 1}, column ${(p.i & 7) + 1}` : Nm(l - 1, p.i)}<b>${F(p.a)} → ${F(p.b)}: ${sg(p.c)}</b></button></li>`).join('')}</ul>${Math.abs(rest) > 0.005 ? `<p>All others together: <b>${sg(rest)}</b></p>` : ''}` };
      }
      return null;
    }

    /* ---------- open and close ---------- */
    function begin() {
      const p = pend; pend = null; if (!ready()) { base = null; paint(); return; }
      if (!(p && p.fx) && ctx.y != null && ctx.FW.guess !== ctx.y) goodPic(); rebase(); if (p && p.ft != null && p.ft !== '' && +p.ft !== from && +p.ft >= 0 && +p.ft <= 9) t = Math.floor(+p.ft);
      if (p && p.fx) String(p.fx).split('.').forEach(q => { const [i, v] = q.split('_').map(Number); if (i >= 0 && i < 64 && v >= 0 && v <= 100) x[i] = v / 100; });
      show('fade');
    }
    return {
      start(a) { css(); a = a || {}; pend = a; t = null; if (+a.fb) max = clamp(Math.round(+a.fb), 1, 16); if (+a.fs) str = clamp(+a.fs, 0.25, 1); lines = true; rk = 0; ptr = null; ['pointermove', 'pointerdown'].forEach(n => ctx.cv.addEventListener(n, seen, true)); build(); begin(); },
      stop(gone) { ['pointermove', 'pointerdown'].forEach(n => ctx.cv.removeEventListener(n, seen, true)); play = trial = failed = null; if (!gone && G()) for (let i = 0; i < 64; i++) E.bar(i, G().pos[0][i][0], 0.38); base = F1 = cmp = rnd = delta = null; flare.clear(); ui = null; ctx.redraw(); },
      ready() { if (ui) begin(); },
      thought() {   // the world computed something new: another picture, another network, or our own change (busy)
        delta = null; if (busy || !ui) return; if (!ready()) { if (base) { base = null; play = trial = null; } paint(); return; }
        if (!base) return; const X1 = side === 'before' ? base : now(); if (ctx.x.some((v, i) => Math.abs(v - X1[i]) > 1e-9)) rebase(); else { F0 = A.forward(N(), base); from = F0.guess; if (t === from) t = (from + 1) % 10; settle(); }
      },
      say, explain, frame, labels, sky() { paint(); },
      hit(h) { if (h.l !== 0 || !base || ctx.V.lev === 'neuron') return false; const i = tile(); flip(i >= 0 ? i : h.j); return true; },
      save: () => ({ ft: t, fb: max === 8 ? null : max, fs: str === 0.75 ? null : str, fx: base && x && set().length ? set().map(i => `${i}_${Math.round(100 * x[i])}`).join('.') : null })
    };
  };
})();
