/* Playgrounds · World of neurons: the mode "Two worlds" (window.WorldMods.duo, opened from the menu in world.js). Two complete networks
   stand above each other in one scene and read the same digit at the same time. They differ in one thing: training, size, learning rate,
   activation or random start. Both are the networks of world-algo.js; nothing is trained before the visitor presses Train.

   One engine, one camera: the scene of S3.build() is made for each network and moved up or down. In E.balls, E.tiles and E.links the upper
   network comes first, then the lower one; b0, t0 and k0 are the places where a network's rows start. The rings around the layers are links
   too, because the engine draws its own rings only around the middle axis. */
(function () {
  'use strict';
  window.WorldMods = window.WorldMods || {};
  const BIG = [72, 48, 28], RISE = 20.5, BEAT = 0.40, RSEG = 40, STEPS = 500;
  // what the two have in common stands in base; hold: the upper one is never trained
  const BASE = { hidden: BIG, act: 'relu', lr: 0.002, seed: 1 };
  const PAIRS = {
    start: { t: 'Untrained and trained', one: 'training', a: {}, b: {}, n: ['Untrained', 'Trained'], hold: true, train: 'Train the lower one', why: 'Both start with the same random connections, so they give the same answer. Train the lower one and watch the two drift apart.' },
    size: { t: 'Small and large', one: 'the size', a: { hidden: [4, 4] }, b: {}, n: ['Small: 4 · 4', 'Large: 72 · 48 · 28'], why: 'The upper one has only 8 hidden neurons, the lower one 148. Both will see the same training pictures.' },
    rate: { t: 'Good and too large steps', one: 'the learning rate', a: {}, b: { lr: 0.1 }, n: ['Learning rate 0.002', 'Learning rate 0.1'], why: 'Same neurons, same random start, same pictures. But the lower one takes steps that are 50 times as large.' },
    act: { t: 'ReLU and sigmoid', one: 'the activation', a: {}, b: { act: 'sigmoid' }, n: ['ReLU', 'Sigmoid'], why: 'Same size, same learning rate. Only the curve inside the hidden neurons differs, and the spread of the random start that goes with it.' },
    seed: { t: 'Two random starts', one: 'the random start', a: {}, b: { seed: 2 }, n: ['Random start 1', 'Random start 2'], why: 'Everything is the same except the random numbers at the start. Will they end up as the same network?' }
  };
  function css() {
    if (document.getElementById('duo-style')) return;
    const s = document.createElement('style'); s.id = 'duo-style'; s.textContent = `
.duo-t{width:100%;border-collapse:collapse;font:400 12.5px/1.35 var(--ui)}.duo-t th,.duo-t td{text-align:left;padding:.34em .2em;border-top:1px solid color-mix(in srgb,var(--ink) 12%,transparent);vertical-align:top}.duo-t tr:first-child>*{border-top:0}.duo-t th{font-weight:400;color:var(--ink-2);width:38%}.duo-t td{font-weight:600;font-variant-numeric:tabular-nums;width:31%}.duo-t thead td{font:600 11.5px/1.3 var(--ui);color:var(--p-gold)}.duo-t .r{color:var(--p-green)}.duo-t .w{color:var(--p-rose)}.duo-t .big{font-size:22px;line-height:1.1}
.duo-pic{display:grid;grid-template-columns:76px 1fr;gap:10px;align-items:center}.duo-pic canvas{width:76px;height:76px;border-radius:9px;border:1px solid var(--line);display:block}.duo-pic p b{color:var(--p-gold)}.duo-agree{min-height:4em;margin:.7em 0 0!important;padding-top:.6em;border-top:1px solid color-mix(in srgb,var(--ink) 12%,transparent)}.duo-agree b{color:var(--p-gold)}
.wo-l.duo-n>span{font:600 21px/1.15 var(--head);letter-spacing:.05em;text-transform:uppercase;color:var(--p-gold)}.wo-l.duo-n small{font:600 13.5px/1.35 var(--ui);letter-spacing:0;text-transform:none;color:var(--ink);opacity:1}.wo-l.duo-s>span{font:600 12.5px/1.2 var(--head);letter-spacing:.09em;text-transform:uppercase;opacity:.85}
.duo-run .pg-run>.btn.primary{flex:1 0 100%}.duo-nb{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:.5em 0 .8em}.duo-nb div{background:color-mix(in srgb,var(--sunk) 60%,transparent);border-radius:9px;padding:.5em .65em;font:400 12px/1.35 var(--ui);color:var(--ink-2)}.duo-nb b{display:block;font:600 19px/1.25 var(--mono);color:var(--ink)}
@media (max-width:1000px){.wo-l.duo-n>span{font-size:17px}}@media (max-width:760px){.wo-l.duo-n>span{font-size:15px}.wo-l.duo-n small{font-size:12px}}@media (max-height:500px){.wo-l.duo-n>span{font-size:14px}.wo-l.duo-n small{font-size:11.5px}}`; document.head.appendChild(s);
  }

  window.WorldMods.duo = ctx => {
    const { A, S3, E, PG, F, st, wo, still, clamp, mix } = ctx, TEST = A.images('test');
    let pair = 'start', W2 = [], on = false, run = null, ui = {}, focus = null, mate = null, dirty = true, anim = null, wave = null, cardAt = 0, evalAt = 0, agree = null, odd = null, oddAt = 0, nRing0 = 0, nLinks = 0;
    const P = () => PAIRS[pair], opt = k => Object.assign({}, BASE, k ? P().b : P().a), done = () => W2[1].T.step >= STEPS, begun = () => W2[1].T.step > 0;
    const names = k => (pair === 'start' && k === 1 && !done() ? (begun() ? 'Learning' : 'Untrained') : P().n[k]), twins = () => W2[0].N.sizes.join() === W2[1].N.sizes.join();

    /* ---------- the two networks ---------- */
    function make() {
      const L = Math.max(...[0, 1].map(k => opt(k).hidden.length)) + 1, x0 = -(L / 2) * S3.GAP; let b0 = 0, t0 = 0, k0 = 0;
      W2 = [0, 1].map(k => {
        const T = A.trainer(opt(k)), G = S3.layout(T.N.sizes), w = { k, T, N: T.N, G, O: [x0 - G.X[0], k ? -RISE : RISE, 0], b0, t0, k0, cur: null, to: null, from: null, ranks: null, acc: null, dead: null };
        b0 += G.nb; t0 += G.nt; k0 += G.nl; return w;
      });
      nRing0 = k0; focus = mate = agree = odd = null; oddAt = 0; anim = wave = null; W2.forEach(w => { w.acc = A.evaluate(w.N, 'test'); });
    }
    const at = (w, p) => [p[0] + w.O[0], p[1] + w.O[1], p[2] + w.O[2]], place = (w, l, j) => at(w, w.G.pos[l][j]);
    function build(sky) {
      const o = { balls: [], tiles: [], links: [], rings: [] };
      W2.forEach(w => {
        const s = S3.build(w.G, sky), mv = b => Object.assign(b, { x: b.x + w.O[0], y: b.y + w.O[1], z: b.z + w.O[2] });
        s.balls.forEach(b => o.balls.push(mv(b))); s.tiles.forEach(b => o.tiles.push(mv(b))); s.links.forEach(k => o.links.push(Object.assign(k, { a: at(w, k.a), b: at(w, k.b) })));
      });
      W2.forEach(w => { for (let l = 1; l <= w.G.L; l++) { const R = l === w.G.L ? 10.4 : 15.6, q = a => at(w, [w.G.X[l], R * Math.sin(a), R * Math.cos(a)]); for (let i = 0; i < RSEG; i++) o.links.push({ a: q(i * 2 * Math.PI / RSEG), b: q((i + 1) * 2 * Math.PI / RSEG), bow: 0, w: 0.055, seed: 0, gap: 10 }); } });
      nLinks = o.links.length; dirty = true; return o;
    }

    /* ---------- one picture through both ---------- */
    function compute(w) {
      const { N, G } = w, L = N.L, F1 = w.FW = A.forward(N, ctx.x), t = { b: new Float32Array(G.nb), t: new Float32Array(G.nt), w: new Float32Array(G.nl), c: new Float32Array(G.nl) };
      w.maxA = F1.a.map(v => Math.max(1e-9, ...v.map(Math.abs)));
      for (let i = 0; i < A.NPIX; i++) t.t[i] = F1.a[0][i]; for (let k = 0; k < 10; k++) t.t[A.NPIX + k] = F1.p[k];
      for (let l = 1; l <= L; l++) {
        for (let j = 0; j < N.sizes[l]; j++) t.b[G.ball(l, j)] = l === L ? F1.p[j] : Math.pow(Math.abs(F1.a[l][j]) / w.maxA[l], 0.8);
        const n = N.sizes[l - 1], m = N.sizes[l], W = N.W[l], a = F1.a[l - 1], o = G.off[l - 1]; let wm = 1e-9, cm = 1e-9;
        for (let q = 0; q < n * m; q++) { const v = Math.abs(W[q]), c = v * Math.abs(a[q % n]); if (v > wm) wm = v; if (c > cm) cm = c; }
        for (let q = 0; q < n * m; q++) { const v = W[q], c = v * a[q % n]; t.w[o + q] = Math.sign(v) * Math.pow(Math.abs(v) / wm, 0.9); t.c[o + q] = Math.sign(c) * Math.pow(Math.abs(c) / cm, 0.75); }
      }
      w.quiet = A.quiet(N, F1); w.to = t; w.ranks = null;
    }
    const clone = c => ({ b: c.b.slice(), t: c.t.slice(), w: c.w.slice(), c: c.c.slice() });
    function think(how) {
      W2.forEach(compute); dirty = true;
      if (still || how === 'now' || !W2[0].cur) { W2.forEach(w => { w.cur = clone(w.to); }); anim = null; }
      else { W2.forEach(w => { w.from = clone(w.cur); }); anim = { t0: ctx.now, wave: how === 'wave', T: how === 'wave' ? 0.45 : 0.35 }; }
      if (how === 'wave' && !still) wave = { t0: ctx.now, rang: 0 };
      if (focus) findMate(); paintPanel();
    }
    // the drawn links: the strongest few percent between two layers (at least about a hundred), all links of a neuron in focus
    function visible() {
      const D = E.links; if (!D || D.length < nLinks * 4) return;
      W2.forEach(w => {
        const { N, G, cur, to } = w, foc = focus && (focus.k === w.k || twins()) ? focus : null;
        if (!w.ranks) w.ranks = G.off.map((o, g) => { const n = N.sizes[g] * N.sizes[g + 1], v = new Float32Array(n), s = Math.max(st.show, 11000 / n); for (let q = 0; q < n; q++) v[q] = Math.abs(to.c[o + q]); v.sort(); return Math.max(1e-6, v[clamp(Math.floor(n * (1 - s / 100)), 0, n - 1)]); });
        for (let l = 1; l <= N.L; l++) {
          const n = N.sizes[l - 1], m = N.sizes[l], cut = w.ranks[l - 1], few = clamp(900 / (n * m * st.show / 100), 0.45, 1.25);
          for (let j = 0, q = G.off[l - 1]; j < m; j++) for (let i = 0; i < n; i++, q++) {
            let v = Math.abs(to.c[q]) >= cut ? few : 0; if (foc) v = (l === foc.l && j === foc.j) || (l === foc.l + 1 && i === foc.j) ? 1.25 : v * 0.16; else if (focus) v *= 0.3;
            const k = (w.k0 + q) * 4; D[k] = cur.w[q]; D[k + 1] = cur.c[q]; D[k + 2] = v; D[k + 3] = 0;
          }
        }
      });
      let q = nRing0; W2.forEach(w => { for (let l = 1; l <= w.G.L; l++) { const v = focus ? (l === focus.l ? 4 : 0.8) : 2.6; for (let i = 0; i < RSEG; i++, q++) D.set([0.045, 0.045, v, 0], q * 4); } });
      E.push();
    }
    function frame(dt, now) {
      if (!on || !W2.length || !W2[0].cur || !E.balls || E.links.length !== nLinks * 4) return;
      if (anim) {
        const k = now - anim.t0; let all = true; const ramp = l => { const u = clamp((k - (anim.wave ? l * BEAT : 0)) / anim.T, 0, 1); if (u < 1) all = false; return u * u * (3 - 2 * u); };
        W2.forEach(w => {
          const f = w.from, c = w.cur, t = w.to, u0 = ramp(0); for (let i = 0; i < A.NPIX; i++) c.t[i] = mix(f.t[i], t.t[i], u0);
          for (let l = 1; l <= w.N.L; l++) { const u = ramp(l), ul = ramp(l - 0.5), e = w.G.off[l - 1] + w.N.sizes[l] * w.N.sizes[l - 1]; for (let j = 0; j < w.N.sizes[l]; j++) { const b = w.G.ball(l, j); c.b[b] = mix(f.b[b], t.b[b], u); } for (let q = w.G.off[l - 1]; q < e; q++) { c.w[q] = mix(f.w[q], t.w[q], ul); c.c[q] = mix(f.c[q], t.c[q], ul); } }
          const uo = ramp(w.N.L + 0.4); for (let i = A.NPIX; i < w.G.nt; i++) c.t[i] = mix(f.t[i], t.t[i], uo);
        });
        if (all) anim = null; dirty = true;
      }
      if (dirty) { visible(); dirty = false; } refit(now);
      const wv = wave ? (now - wave.t0) / BEAT : -1, hov = ctx.hov, tw = twins(); if (wave && wv > wave.rang + 1) { wave.rang++; const w = W2[1], l = wave.rang; if (l <= w.N.L) ctx.snd.chord(Array.from(w.FW.a[l], (a, j) => [a, j]).sort((p, q) => q[0] - p[0]).slice(0, 4).map(p => p[1])); }
      W2.forEach(w => {
        const { N, G, cur } = w, foc = focus && (focus.k === w.k || tw);
        for (let l = 1; l <= N.L; l++) {
          const flash = wave && wv > l ? Math.exp(-(wv - l) * 1.6) : 0;
          for (let j = 0; j < N.sizes[l]; j++) {
            const b = G.ball(l, j), k = (w.b0 + b) * 4, a = cur.b[b], me = foc && focus.l === l && focus.j === j, mt = mate && mate.k === w.k && mate.l === l && mate.j === j, dim = !focus || me || mt ? 1 : l === focus.l ? 0.42 : foc && Math.abs(l - focus.l) === 1 ? 0.6 : 0.3;
            E.balls[k] = clamp(a * (1 + 0.5 * flash) + (l === N.L ? 0.05 : 0), 0, 1.25); E.balls[k + 1] = (hov && hov.k === w.k && hov.l === l && hov.j === j ? 1.2 : 0) + flash * a * 1.4 + (me ? 0.8 + 0.3 * Math.sin(now * 3) : mt ? 0.8 : 0); E.balls[k + 2] = dim; E.balls[k + 3] = 0;
          }
        }
        for (let i = 0; i < A.NPIX; i++) { const k = (w.t0 + i) * 4; E.tiles[k] = cur.t[i]; E.tiles[k + 1] = hov && hov.k === w.k && hov.l === 0 && hov.j === i ? 1 : 0; E.tiles[k + 2] = focus ? 0.45 : 1; E.tiles[k + 3] = 0; }
        for (let i = 0; i < 10; i++) { const q = w.t0 + A.NPIX + i, k = q * 4, p = cur.t[A.NPIX + i], len = 0.02 + 5.5 * p; E.tiles[k] = 0.25 + 0.75 * p; E.tiles[k + 1] = 0; E.tiles[k + 2] = p > 0.004 ? (focus ? 0.4 : 1) : 0; E.tiles[k + 3] = 0; E.bar(q, G.pos[N.L][i][0] + w.O[0] + 1.7 + len, len); }
      });
      if (wave && wv > 7) wave = null;
    }
    const draw = now => { const w = [-1, -1, -1, -1, -1, -1]; if (wave) { const v = (now - wave.t0) / BEAT; for (let g = 0; g < 5; g++) { const u = v - g; if (u >= -0.1 && u <= 1.1) w[g] = Math.max(0, u); } } return { wave: w, dots: 2, gain: 0.95 }; };

    /* ---------- places for the camera ---------- */
    function circle(w, l, R, n) { const o = []; for (let k = 0; k < (n || 8); k++) o.push(at(w, [w.G.X[l] + (l === w.G.L ? 3 : 0), R * Math.sin(k * 2 * Math.PI / (n || 8)), R * Math.cos(k * 2 * Math.PI / (n || 8))])); return o; }
    function home() { const f = ctx.free('stage'), tall = f.asp * f.fx < 0.95, Q = []; W2.forEach(w => { for (let l = 0; l <= w.G.L; l++) Q.push(...circle(w, l, l === 0 ? 10.4 : l === w.G.L ? 11.2 : 16.4), at(w, [w.G.X[l], l === 0 ? 18 : l === w.G.L ? 14 : 19.6, 0]), at(w, [w.G.X[l], l === 0 ? -11 : l === w.G.L ? -14 : -19.6, 0])); Q.push(at(w, [w.G.X[w.G.L] + 13.5, 0, 10])); }); return (view = ctx.fit({ yaw: tall ? 0.62 : 0.80, pit: tall ? 0.16 : 0.10, fov: 42, t: [0, 0, 0] }, Q, f)); }
    // the words below take more or less room: fit the view again, unless the visitor has moved the camera
    let view = null, viewAt = 0;
    function refit(now) {
      if (now - viewAt < 0.4 || !view || ctx.flight) return; viewAt = now; const c = ctx.cam, off = (a, b) => Math.abs(a.d / b.d - 1) > 0.015 || Math.hypot(a.t[0] - b.t[0], a.t[1] - b.t[1], a.t[2] - b.t[2]) > 1.2;
      if (off(c, view)) return; const old = view, p = focus ? near() : home(); if (off(p, old)) ctx.fly(p, 0.9); else view = old;
    }
    function near() { const f = ctx.free('stage'), Q = []; W2.forEach(w => { if (focus.k !== w.k && !twins()) return; const R = focus.l === 0 ? 10 : focus.l === w.G.L ? 11 : 16.5; Q.push(...circle(w, focus.l, R)); }); return (view = ctx.fit({ yaw: focus.l === W2[focus.k].N.L ? 2.2 : 0.58, pit: 0.06, fov: 46, t: [0, 0, 0] }, Q, f)); }
    let places = [];
    const setPlaces = () => { places = []; W2.forEach(w => w.G.pos.forEach((R, l) => R.forEach((_, j) => places.push({ p: place(w, l, j), r: l ? w.G.r[l] : 1.1, l, j: j + w.k * 1000, n: j, k: w.k })))); };
    const pick = (x, y) => { const h = ctx.pickFrom(places, x, y); return h ? { p: h.p, r: h.r, l: h.l, j: h.n, k: h.k } : null; };

    /* ---------- one neuron in both networks ---------- */
    const outs = w => w.outs || (w.outs = TEST.X.map(x => A.forward(w.N, x).a));   // all outputs for the 200 new digits
    function corr(u, l, i, v, m, j) { const n = TEST.n, a = outs(u), b = outs(v); let ma = 0, mb = 0, s = 0, sa = 0, sb = 0; for (let q = 0; q < n; q++) { ma += a[q][l][i]; mb += b[q][m][j]; } ma /= n; mb /= n; for (let q = 0; q < n; q++) { const x = a[q][l][i] - ma, y = b[q][m][j] - mb; s += x * y; sa += x * x; sb += y * y; } return sa > 1e-12 && sb > 1e-12 ? s / Math.sqrt(sa * sb) : null; }
    // the median over all hidden places where both neurons change at all
    let typ = null;
    function typical() { if (typ && typ.a === outs(W2[0]) && typ.b === outs(W2[1])) return typ.v; const c = []; for (let l = 1; l < W2[0].N.L; l++) for (let j = 0; j < W2[0].N.sizes[l]; j++) { const v = corr(W2[0], l, j, W2[1], l, j); if (v != null) c.push(v); } c.sort((p, q) => p - q); typ = { a: outs(W2[0]), b: outs(W2[1]), v: c.length ? c[c.length >> 1] : 0 }; return typ.v; }
    function findMate() {
      mate = null; if (!focus || !twins() || run && run.playing()) return; const u = W2[focus.k], v = W2[1 - focus.k], { l, j } = focus; if (l < 1 || l >= u.N.L) return;
      const same = corr(u, l, j, v, l, j); let best = null; for (let q = 0; q < v.N.sizes[l]; q++) { const c = corr(u, l, j, v, l, q); if (c != null && (!best || c > best.c)) best = { q, c }; }
      mate = { k: 1 - focus.k, l, j: best ? best.q : -1, c: best ? best.c : null, same };
    }
    const cut = () => ctx.nocard(!focus || (wo.clientWidth > 760 && wo.clientWidth < 1000));
    function look(f) { focus = f; findMate(); dirty = true; cut(); ctx.V.l = f ? f.l : 1; ctx.fly(f ? near() : home(), 1.6); ctx.say(); ctx.refreshCard(); ctx.save(); }
    const num = (l, j) => (l === 0 ? 'pixel' : l === W2[0].N.L && twins() ? 'answer ' + j : l + '.' + (j + 1)), nm = (w, l, j) => (l === 0 ? `Pixel, row ${(j >> 3) + 1}, column ${(j & 7) + 1}` : l === w.N.L ? `Answer ${j}` : `Neuron ${l}.${j + 1}`), sends = (w, l, j) => (l === w.N.L ? ctx.pct(w.FW.p[j]) : F(w.FW.a[l][j]));

    /* ---------- where they agree ---------- */
    function compare() { if (agree != null) return agree; const g = W2.map(w => TEST.X.map((x, i) => A.forward(w.N, st.nz ? A.noisy(x, st.nz, i + 1) : x).guess)); odd = g[0].map((v, i) => (v !== g[1][i] ? i : -1)).filter(i => i >= 0); return (agree = TEST.n - odd.length); }
    function nextOdd() { compare(); if (!odd.length) return; const r = odd.find((i, k) => k >= oddAt && i !== st.d); const i = r == null ? odd[0] : r; oddAt = (odd.indexOf(i) + 1) % odd.length; ctx.nextPic(i - st.d); ctx.say(); }

    /* ---------- the panel ---------- */
    function panel() {
      const p = ctx.panel('Two worlds'), sec = () => ctx.el(p, 'section', '');
      const s1 = sec(); ui.sel = PG.ui.select(s1, { label: 'They differ in', options: Object.entries(PAIRS).map(([k, v]) => [k, v.t]), value: pair, onChange(v) { choose(v); } });
      const s2 = sec(); s2.classList.add('duo-run'); s2.innerHTML = '<h3>Train them</h3>';
      const o = ui.o = {
        speeds: [['Slow', 0.5], ['Normal', 1.5], ['Fast', 6]], speed: 1, playLabel: P().train || 'Train both', stepLabel: 'One step', visible: () => on,
        step() { if (done()) return false; W2.forEach(w => { if (!(P().hold && w.k === 0)) w.T.next(); w.outs = w.dead = null; }); agree = null; return !done(); },
        draw() { const s = W2[1].T.step; if (!run.playing() || s - evalAt >= 10 || s < evalAt) { evalAt = s; W2.forEach(w => { w.acc = A.evaluate(w.N, 'test'); }); } think('now'); ctx.save(); if (!run.playing()) { ctx.say(); ctx.refreshCard(); } else if (ctx.now - cardAt > 0.4) { cardAt = ctx.now; ctx.say(); if (focus) ctx.refreshCard(); } },
        reset() { const f = focus; make(); setPlaces(); compute(W2[0]); compute(W2[1]); W2.forEach(w => { w.cur = clone(w.to); }); focus = f; evalAt = 0; },
        toEnd() { while (o.step()); }, done() { think('wave'); ctx.say(); ctx.refreshCard(); ctx.snd.chord([0, 2, 4, 7, 9]); }
      };
      run = PG.runner(s2, o); ui.tab = ctx.el(sec(), 'div', '');
      const s4 = sec(); s4.innerHTML = '<h3>The digit both read</h3><div class="duo-pic"><canvas width="152" height="152" role="img" aria-label="The picture both networks read"></canvas><p></p></div><div class="wo-row"><button type="button" class="btn" data-d="-1" aria-label="Previous picture">◀&#xFE0E;</button><button type="button" class="btn" data-d="1" aria-label="Next picture">▶&#xFE0E;</button><button type="button" class="btn" data-d="odd">One where they disagree</button></div>';
      ui.cv = s4.querySelector('canvas'); ui.p = s4.querySelector('p'); ui.odd = s4.querySelector('[data-d="odd"]');
      s4.addEventListener('click', e => { const b = e.target.closest('[data-d]'); if (!b) return; if (b.dataset.d === 'odd') nextOdd(); else { ctx.nextPic(+b.dataset.d); ctx.say(); } });
    }
    function paintPanel() {
      if (!ui.tab || !W2[0] || !W2[0].FW) return; const y = ctx.y, live = run && run.playing(), cell = f => `<td>${f(W2[0])}</td><td>${f(W2[1])}</td>`; if (!live) compare();
      ui.tab.innerHTML = `<table class="duo-t"><thead><tr><th></th><td>Above<br>${names(0)}</td><td>Below<br>${names(1)}</td></tr></thead><tbody><tr><th>It reads</th>${cell(w => `<span class="big">${w.FW.guess}</span>${y == null ? '' : w.FW.guess === y ? ' <span class="r">right</span>' : ' <span class="w">wrong</span>'}`)}</tr><tr><th>How sure</th>${cell(w => ctx.pct(w.FW.p[w.FW.guess]))}</tr><tr><th>New digits right</th>${cell(w => `${Math.round(w.acc.acc * w.acc.n)} of ${w.acc.n}`)}</tr><tr><th>Loss on them</th>${cell(w => F(w.acc.loss))}</tr><tr><th>Training steps</th>${cell(w => w.T.step)}</tr><tr><th>Silent now</th>${cell(w => `${w.quiet} of ${w.G.nb - 10}`)}</tr><tr><th>Connections</th>${cell(w => A.nWeights(w.N).toLocaleString('en-US'))}</tr></tbody></table><p class="duo-agree">${live ? 'Training …' : `Same answer on <b>${agree} of ${TEST.n}</b> new digits.`}</p>`;
      ui.odd.disabled = live || !odd || !odd.length; const c = ui.cv.getContext('2d'), n = 19; c.fillStyle = '#05070e'; c.fillRect(0, 0, 152, 152); for (let i = 0; i < 64; i++) { const v = ctx.x[i]; c.fillStyle = `rgb(${Math.round(10 + 190 * v)},${Math.round(14 + 215 * v)},${Math.round(26 + 229 * v)})`; c.fillRect((i & 7) * n + 1, (i >> 3) * n + 1, n - 2, n - 2); }
      const h = y == null ? 'Your own drawing.' : `This is a <b>${y}</b>, one of 200 digits that were never used for training.`; if (ui.p.innerHTML !== h) ui.p.innerHTML = h;
    }
    function choose(k) { if (run) run.stop(); pair = PAIRS[k] ? k : 'start'; if (ui.o) { ui.o.playLabel = P().train || 'Train both'; run.stop(); } evalAt = 0; make(); setPlaces(); W2.forEach(compute); W2.forEach(w => { w.cur = clone(w.to); }); cut(); ctx.stage(scene); if (ui.sel && ui.sel.set) ui.sel.set(pair, true); think('wave'); ctx.say(); ctx.save(); }
    const scene = { build, home, draw, pick, min: 9, max: 260 };

    /* ---------- the words ---------- */
    const right = w => Math.round(w.acc.acc * w.acc.n), dead = w => w.dead || (w.dead = A.dead(w.N).length);
    function lesson() {
      const [a, b] = W2, ra = right(a), rb = right(b), n = TEST.n;
      if (pair === 'start') return { t: 'Same neurons, other connections', p: `The two began as exact copies. After ${b.T.step} training steps the lower one reads <b>${rb} of ${n}</b> new digits right, the upper one still <b>${ra}</b>. No neuron was added. Learning changed only the numbers on the connections.` };
      if (pair === 'size') return { t: 'Too few neurons fall behind', p: `Both saw the same pictures for ${b.T.step} steps. With 8 hidden neurons the upper one gets <b>${ra} of ${n}</b> right, the lower one <b>${rb}</b>. Everything has to pass through 4 numbers in the upper one, and that is a narrow door.` };
      if (pair === 'rate') return { t: 'Steps this large can destroy a network', p: `The lower one jumped so far that <b>${dead(b)} of its ${b.G.nb - 10}</b> hidden neurons are now silent for every training picture (upper one: ${dead(a)}). It gets <b>${rb} of ${n}</b> right, no better than guessing. The upper one gets <b>${ra}</b>.` };
      if (pair === 'act') return { t: 'The curve inside decides how fast it learns', p: `After the same ${b.T.step} steps ReLU gets <b>${ra} of ${n}</b> right, sigmoid <b>${rb}</b>. A sigmoid passes back at most a quarter of the slope in every layer, so the first layers learn slowly.` };
      return { t: 'Equally good, but not the same network', p: `They get <b>${ra}</b> and <b>${rb} of ${n}</b> right and agree on <b>${compare()}</b>. Yet neurons in the same place do different jobs: the typical correlation of their outputs is <b>${F(typical())}</b>. ${ctx.TOUCH ? 'Tap' : 'Click'} one to compare.` };
    }
    function say() {
      if (!W2.length || !W2[0].FW) return null; const live = run && run.playing(), y = ctx.y, r = w => `${w.FW.guess}${y == null ? '' : w.FW.guess === y ? ' (right)' : ' (wrong)'}`, both = `Above: <b>${r(W2[0])}</b>. Below: <b>${r(W2[1])}</b>.`, k = 'Two worlds · ' + P().t;
      const bOdd = { t: 'Where they disagree', no: !odd || !odd.length, f: nextOdd }, bNext = { t: 'Next pair', f() { const K = Object.keys(PAIRS); choose(K[(K.indexOf(pair) + 1) % K.length]); } };
      if (live) return { k, t: P().hold ? 'The lower one is learning' : 'Both are learning', p: `Step <b>${W2[1].T.step}</b> of ${STEPS}. New digits right: <b>${right(W2[0])}</b> above, <b>${right(W2[1])}</b> below.`, b: [{ t: 'Pause', on: true, f() { run.stop(); ctx.say(); ctx.refreshCard(); paintPanel(); } }] };
      if (focus) {
        const w = W2[focus.k], v = W2[1 - focus.k], { l, j } = focus, tw = twins(), b = [{ t: 'See both worlds', on: true, f: () => look(null) }, { t: '← Neighbor', f: () => side(-1) }, { t: 'Neighbor →', f: () => side(1) }, { t: 'Next picture', f() { ctx.nextPic(1); ctx.say(); } }];
        if (!tw || l === 0) return { k, t: `${nm(w, l, j)} ${focus.k ? 'below' : 'above'}: ${sends(w, l, j)}`, p: l === 0 ? 'Both networks get exactly the same 64 numbers.' : 'The other network has other layers, so no neuron there is its twin.', b };
        const c = mate && mate.same, txt = l === w.N.L ? '' : mate == null ? '' : c == null ? ' One of the two never changes for the 200 new digits, so there is nothing to compare.' : c > 0.8 ? ` Over the 200 new digits they rise and fall together (correlation ${F(c)}): the same job.` : c > 0.5 ? ` Over the 200 new digits their correlation is <b>${F(c)}</b>: partly the same job.` : ` Over the 200 new digits their correlation is only <b>${F(c)}</b>: the same place, but not the same job.`;
        return { k, t: `${nm(w, l, j)}: ${sends(W2[0], l, j)} above, ${sends(W2[1], l, j)} below`, p: `The same place in both networks, the same picture.${txt}${mate && mate.j >= 0 && mate.j !== j && mate.c > (c == null ? -1 : c) + 0.01 ? ` The one most like it is <b>${num(l, mate.j)}</b> (${F(mate.c)}).` : ''}`, b };
      }
      if (done()) { const q = lesson(); return { k, t: q.t, p: q.p, b: [Object.assign({ on: true }, bOdd), { t: 'Next picture', f() { ctx.nextPic(1); ctx.say(); } }, bNext] }; }
      return { k, t: begun() ? `Paused at step ${W2[1].T.step} of ${STEPS}` : `Two networks, one difference: ${P().one}`, p: `${begun() ? '' : P().why + ' '}${both}`, b: [{ t: '▶&#xFE0E; ' + (P().train || 'Train both'), on: true, f() { run.play(); if (run.playing()) ctx.say(); } }, { t: 'Next picture', f() { ctx.nextPic(1); ctx.say(); } }, bNext] };
    }
    function explain() {
      if (!focus) return null; const { l, j } = focus, w = W2[focus.k], tw = twins(), gold = 'var(--p-gold)';
      const box = (v, q) => `<div>${v.k ? 'Below' : 'Above'}<b>${sends(v, l, q)}</b>${names(v.k)}</div>`, mean = v => { const s = new Float64Array(10), c = new Float64Array(10); outs(v).forEach((a, q) => { s[TEST.y[q]] += a[l][j]; c[TEST.y[q]]++; }); return Array.from(s, (t, d) => t / c[d]); };
      const bars = v => { const m = mean(v), M = Math.max(1e-9, ...m.map(Math.abs)); return `<div class="wo-bars" role="img" aria-label="Mean output for each digit">${m.map((t, d) => `<i data-d="${d}" style="height:${100 * Math.abs(t) / M}%"></i>`).join('')}</div>`; };
      const L = tw ? W2 : [w], live = run && run.playing();
      return { kicker: tw ? 'The same place in both' : focus.k ? 'In the lower network' : 'In the upper network', color: gold, title: nm(w, l, j), body: `<div class="duo-nb"${tw ? '' : ' style="grid-template-columns:1fr"'}>${L.map(v => box(v, j)).join('')}</div>${l > 0 && l < w.N.L && !live ? L.map(v => `<p>${v.k ? 'Below' : 'Above'}: what it sends for each digit, on average</p>${bars(v)}`).join('') : ''}`, rows: mate && l < w.N.L ? [['Correlation here', mate.same == null ? 'none' : F(mate.same)], ...(mate.j >= 0 ? [[`Most alike: ${num(l, mate.j)}`, F(mate.c)]] : [])] : null, foot: mate ? 'Correlation 1: both rise and fall together over the 200 new digits. 0: they have nothing to do with each other.' : '' };
    }
    function labels(small) {
      const { lab } = ctx; if (!W2.length || !W2[0].FW) return; const y = ctx.y;
      W2.forEach(w => {
        const L = w.N.L, p = w.FW.p, g = w.FW.guess;
        if (!focus) {
          lab('duN' + w.k, at(w, [w.G.X[0], 11.6, 0]), `${names(w.k)}<small>reads ${g}, ${ctx.pct(p[g])} sure</small>`, 'duo-n', { dy: small ? -10 : -16, dx: small ? 26 : wo.clientWidth < 1000 ? 32 : 0 });
          if (!small) for (let l = 1; l <= L; l++) lab('duL' + w.k + l, at(w, [w.G.X[l], (l === L ? 12.2 : 17.3) * (w.k ? -1 : 1), 0]), l === L ? 'The answers' : `${w.N.sizes[l]} neurons`, 'duo-s', { box: [104, 18] });
        }
        if (!focus || focus.l === L) for (let k = 0; k < 10; k++) { if (small && k !== g) continue; const win = k === g; lab('duD' + w.k + k, place(w, L, k), String(k), win && w.T.step ? 'dig win' : 'dig', { op: win ? 1 : 0.5 + 0.5 * p[k] }); }
        if (focus && (focus.k === w.k || twins())) { const q = place(w, focus.l, focus.j), r = focus.l ? w.G.r[focus.l] : 1.1; lab('duF' + w.k, [q[0], q[1] + r * 1.3, q[2]], `${nm(w, focus.l, focus.j)}<br><b>${sends(w, focus.l, focus.j)}</b> ${w.k ? 'below' : 'above'}`, 'tag', { dy: -20, c: 'var(--p-gold)' }); }
        if (mate && mate.k === w.k && mate.j >= 0 && mate.j !== focus.j) { const q = place(w, mate.l, mate.j); lab('duM', [q[0], q[1] - w.G.r[mate.l] * 1.3, q[2]], `${num(mate.l, mate.j)}: most alike <b>${F(mate.c)}</b>`, 'tag', { dy: 18, c: 'var(--p-teal)' }); }
      });
      const h = ctx.hov; if (h && h.k != null && !(focus && focus.l === h.l && focus.j === h.j)) { const w = W2[h.k]; lab('duH', [h.p[0], h.p[1] + h.r * 1.6, h.p[2]], `${nm(w, h.l, h.j)}<small>${h.l === w.N.L ? 'probability ' : 'sends '}${sends(w, h.l, h.j)}</small>`, 'tag', { dy: -18, c: 'var(--p-gold)' }); }
    }
    const side = d => { if (!focus) return false; const n = W2[focus.k].N.sizes[focus.l]; focus = Object.assign({}, focus, { j: (focus.j + d + n) % n }); findMate(); dirty = true; ctx.say(); ctx.refreshCard(); ctx.save(); return true; };

    return {
      start(a) {
        css(); a = a || {}; pair = Object.keys(PAIRS).includes(a.dp) ? a.dp : 'start'; on = true; ui = {}; panel(); choose(pair);
        const s = clamp(+a.dt || 0, 0, STEPS); if (s) { while (W2[1].T.step < s) ui.o.step(); W2.forEach(w => { w.acc = A.evaluate(w.N, 'test'); }); evalAt = s; think('wave'); }
        const g = String(a.dn || '').split('.').map(Number); if (g.length === 3 && W2[g[0]] && g[1] >= 0 && g[1] <= W2[g[0]].N.L && g[2] >= 1 && g[2] <= W2[g[0]].N.sizes[g[1]]) look({ k: g[0], l: g[1], j: g[2] - 1 });
      },
      stop() { on = false; if (run) run.destroy(); run = null; ui = {}; focus = mate = null; wave = anim = null; W2 = []; places = []; },
      thought() { if (on && W2.length && W2[0].cur) think('wave'); },
      frame, say, explain, labels, side,
      hit(h) { if (focus && focus.k === h.k && focus.l === h.l && focus.j === h.j) look(null); else { ctx.snd.note(h.j, 0.08); look({ k: h.k, l: h.l, j: h.j }); } return true; },
      back() { if (!focus) return false; look(null); return true; },
      enter() { if (!focus && W2.length) { const w = W2[0], v = Array.from(w.FW.a[1]); look({ k: 0, l: 1, j: v.indexOf(Math.max(...v)) }); } return true; },
      // both networks hum together; the answer beats while they disagree
      hear() { if (!W2.length || !W2[0].cur) return null; const L = Math.max(W2[0].N.L, W2[1].N.L), o = { layers: [], solo: null, sure: W2[0].FW.guess === W2[1].FW.guess ? Math.min(...W2.map(w => w.FW.p[w.FW.guess])) : 0 }; for (let l = 0; l <= L; l++) { let s = 0, n = 0; W2.forEach(w => { if (l > w.N.L) return; if (l === 0) { for (let i = 0; i < 64; i++) s += w.cur.t[i]; n += 64; } else { for (let j = 0; j < w.N.sizes[l]; j++) s += w.cur.b[w.G.ball(l, j)]; n += w.N.sizes[l]; } }); o.layers.push(Math.min(1, 1.5 * s / n)); } if (focus) { const w = W2[focus.k], v = w.FW.a[focus.l][focus.j]; o.solo = { v: Math.min(1, Math.abs(v) / w.maxA[focus.l]), up: 0.3 * Math.sign(v) }; } return o; },
      save: () => (W2.length ? { dp: pair, dt: W2[1].T.step || null, dn: focus ? `${focus.k}.${focus.l}.${focus.j + 1}` : null } : {}),
      get state() { return { pair, W2, focus, mate, agree, odd, playing: !!(run && run.playing()) }; }
    };
  };
})();
