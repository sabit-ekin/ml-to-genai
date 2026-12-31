/* Playgrounds · World of neurons, the mode "Watch it grow": the training of the visitor's own network as a film to drag through.

   Training here is deterministic: the same sizes, activation, learning rate and start value give the same network after every step. So a
   second trainer runs the visitor's training again, up to the step where theirs stands, and keeps a copy of all weights at about 55 moments
   (rec.snaps). The time line is stretched at the beginning: place p in 0..1 stands for step S · p². Between two kept moments the weights are
   mixed while the film moves; when it rests, it rests on a kept moment, so every number at rest belongs to a real network of the run.
   "What was learned" is always W(step) − W(0): the lines and the wall of a neuron show this part, which starts empty. */
(function () {
  'use strict';
  const MODS = (window.WorldMods = window.WorldMods || {}), LONG = 12, KEEP = 56, MARK = 777;
  const ICO = { start: '<path d="M6 5v14M19 6l-9 6 9 6z"/>', end: '<path d="M18 5v14M5 6l9 6-9 6z"/>', play: '<path d="M8 5.500v13l10.500-6.500z"/>', pause: '<path d="M8.500 6v12M15.500 6v12"/>' }, ico = k => `<svg viewBox="0 0 24 24" aria-hidden="true">${ICO[k]}</svg>`;
  function css() {
    if (document.getElementById('world-time-style')) return;
    const s = document.createElement('style'); s.id = 'world-time-style'; s.textContent = `
.wt-bar{margin-top:10px;padding-top:9px;border-top:1px solid color-mix(in srgb,var(--ink) 13%,transparent)}.wt-bar[hidden]{display:none}
.wt-r,.wt-btn,.wt-info{display:flex;align-items:center;gap:6px}.wt-info{margin-left:auto;gap:10px}
@media (min-width:761px) and (min-height:501px){.wo-cap.wt-g{display:grid;grid-template-columns:auto 1fr auto;align-items:center}.wt-g .wt-bar:not([hidden]),.wt-g .wt-r{display:contents}.wt-g .k{grid-area:1/1}.wt-g .wt-info{grid-area:1/2/2/4;margin:0;justify-self:end}.wt-g h2{grid-area:2/1/3/4}.wt-g p{grid-area:3/1/4/4}.wt-g .b{grid-area:4/1/5/3}.wt-g .wt-btn{grid-area:4/3;align-self:end;margin-left:12px}.wt-g .wt-track{grid-area:5/1/6/4;margin-top:8px}}
.wt-r button{width:38px;height:34px;display:grid;place-items:center;border:1px solid var(--line);border-radius:10px;background:color-mix(in srgb,var(--surface) 80%,transparent);color:var(--ink);cursor:pointer;padding:0}.wt-r button:hover{border-color:var(--ink-2)}.wt-r button.wt-play{width:52px;background:var(--iv-fill);border-color:var(--iv-fill);color:var(--on-maroon)}.wt-r svg{width:19px;height:19px;fill:currentColor;stroke:currentColor;stroke-width:2.2;stroke-linecap:round;stroke-linejoin:round}
.wt-step{margin:0;font:600 14px/1.2 var(--ui);color:var(--ink-2);white-space:nowrap}.wt-step b{font:700 21px/1 var(--ui);color:var(--p-gold);font-variant-numeric:tabular-nums}
.wt-chip{display:flex;align-items:center;gap:.45em;font:500 13px/1.2 var(--ui);color:var(--ink-2);white-space:nowrap}.wt-chip i{width:16px;height:4px;border-radius:2px;background:var(--c)}.wt-chip b{color:var(--ink);font:700 15px/1 var(--ui);font-variant-numeric:tabular-nums;min-width:2.5em;text-align:right}
.wt-track{position:relative;height:98px;margin-top:6px;border-radius:10px;cursor:ew-resize;touch-action:none;outline:none}.wt-track canvas{position:absolute;inset:0;width:100%;height:100%;display:block}.wt-track:focus-visible{box-shadow:0 0 0 3px var(--p-blue)}
.wo.wt-on .wo-cap h2{font-variant-numeric:tabular-nums}.wo.wt-on:is([data-lev="neuron"],[data-lev="inside"]) .wo-cap p{min-height:3em}.wo.wt-on .wo-mod{max-height:calc(100% - 190px)}
@media (min-width:1181px){.wo.wt-on:not(.cine) .wo-cap{width:min(860px,calc(100% - 696px))}}
@media (min-width:761px) and (max-width:1180px){.wo .wt-film button{font-size:10.5px;white-space:nowrap}.wo.wt-on:not(.cine) .wo-cap{width:min(760px,calc(100% - 24px))}}
.wt-dig{display:grid;grid-template-columns:repeat(8,1fr);gap:4px}.wt-dig button{padding:0;border:2px solid var(--p-rose);border-style:dashed;border-radius:6px;background:#05070e;aspect-ratio:1;cursor:pointer;overflow:hidden;opacity:.62;transition:opacity .2s,box-shadow .2s}.wt-dig button.ok{border-color:var(--p-green);border-style:solid;opacity:1}.wt-dig button.me{box-shadow:0 0 0 2px var(--p-gold)}.wt-dig canvas{display:block;width:100%;height:100%;image-rendering:pixelated}
.wt-film{display:grid;grid-template-columns:repeat(4,1fr);gap:7px;margin-bottom:.5em}.wt-film button{padding:0;border:0;background:none;color:var(--ink-2);font:600 12px/1.4 var(--ui);cursor:pointer;text-align:center}.wt-film button.on{color:var(--p-gold)}.wt-film button.on svg{outline:2px solid var(--p-gold)}
.wt-w{display:block;width:100%;aspect-ratio:1;border-radius:6px;background:color-mix(in srgb,var(--sunk) 60%,transparent);outline:1px solid color-mix(in srgb,var(--ink) 18%,transparent)}
.wt-mod .wt-n{font:400 12.5px/1.45 var(--ui);color:var(--ink-2);margin:.45em 0 0}.wt-n .u{color:var(--p-blue);font-weight:600}.wt-n .d{color:var(--p-orange);font-weight:600}
.wt-sum{display:grid;grid-template-columns:1fr auto 1fr auto 1fr;gap:5px;align-items:center;text-align:center;font:600 12px/1.4 var(--ui);color:var(--ink-2);margin:.2em 0 .7em}.wt-sum>b{font:600 17px/1 var(--ui);color:var(--ink)}
@media (max-width:760px){.wt-track{height:84px}.wt-info span>span{display:none}.wt-r,.wt-btn{gap:4px}.wt-info{gap:7px}.wt-step{font-size:12.5px}.wt-step b{font-size:18px}.wt-chip{font-size:12px;gap:.3em}.wt-chip b{font-size:13px;min-width:0}.wt-chip i{width:10px}.wo.wt-on .wo-cap p{min-height:2.9em}.wo.wt-on:is([data-lev="neuron"],[data-lev="inside"]) .wo-cap p{min-height:4.3em}}
@media (max-height:500px){.wt-track{height:70px}.wt-info span>span{display:none}.wt-r,.wt-btn{gap:3px}.wt-info{gap:6px}.wt-r button{width:32px;height:30px}.wt-r button.wt-play{width:40px}.wt-step{font-size:12px}.wt-step b{font-size:16px}.wt-chip{gap:.25em}.wt-chip b{font-size:12.5px;min-width:0}.wt-chip i{width:8px}.wo.wt-on[data-lev] .wo-cap p{min-height:0}.wt-bar{margin-top:7px;padding-top:7px}.wo.wt-on .wo-mod{max-height:calc(100% - 64px)}}`; document.head.appendChild(s);
  }

  MODS.time = ctx => {
    const { A, E, PG, el, F, V, st, wo, still, pct, clamp, mix, lab } = ctx, cap = () => ctx.capEl;
    let rec = null, on = false, p = 1, want = 1, playing = false, drag = false, dirty = false, last = 0, moving = false, wall = 'learned', lines = 'learned', focus = 0, refit = 0, walled = false, wasX = null, arg = {};
    let bar = null, track = null, cv = null, mo = null, ro = null, pan = null, C = null, card = null, cardK = '', said = '';
    const q$ = (s, r) => (r || wo).querySelector(s), far = v => (v >= 0.995 ? Math.round(100 * v) + '%' : pct(v));   // how far weights have moved: can be more than 100%

    /* ---------- the recording ---------- */
    const keyOf = T => JSON.stringify([T.o.hidden, T.o.act, T.o.lr, T.o.seed, T.o.batch]);
    function begin(S, live) {
      const o = Object.assign({}, ctx.T.o); delete o.net; const steps = new Set(Array.from({ length: KEEP + 1 }, (_, k) => Math.round(S * (k / KEEP) ** 2)));
      rec = { key: keyOf(ctx.T), S, live, steps, R: A.trainer(o), snaps: [], done: false, ms: 0 }; keep(); playing = false;
    }
    const norm = L => Math.sqrt(L.reduce((s, w) => { if (w) for (let i = 0; i < w.length; i++) s += w[i] * w[i]; return s; }, 0));
    function keep() {
      const R = rec.R, N = R.N, e = A.evaluate(N, 'test'), q = { step: R.step, p: Math.sqrt(R.step / rec.S), W: N.W.map(w => w && w.slice()), b: N.b.map(v => v && v.slice()), acc: e.acc, loss: e.loss, wrong: new Set(e.wrong) };
      const Z = rec.snaps[0] || q; q.moved = norm(q.W.map((w, l) => w && w.map((v, i) => v - Z.W[l][i]))) / norm(Z.W); rec.snaps.push(q);
    }
    function record() {
      const t0 = performance.now(), R = rec.R; while (R.step < rec.S && performance.now() - t0 < 8) { R.next(); if (rec.live && ctx.T.step < R.step) ctx.T.next(); if (rec.steps.has(R.step)) keep(); } rec.ms += performance.now() - t0;
      if (R.step >= rec.S) finish(); else { const e = q$('[data-wt="p"]', cap()); if (e) e.textContent = `Step ${R.step} of ${rec.S}`; }
    }
    function finish() {
      const Q = rec.snaps, a = Q[0], z = Q[Q.length - 1], L = a.W.length - 1; rec.done = true; rec.N = A.copy(rec.R.N);
      // the scale of the lines: the largest learned part between two layers at the end; the strongest st.show percent are drawn
      rec.max = a.W.map((w, l) => { if (!w) return 0; let m = 1e-9; for (let i = 0; i < w.length; i++) m = Math.max(m, Math.abs(z.W[l][i] - w[i])); return m; });
      // did the visitor turn a weight by hand? Then the recording ends in another network than theirs
      rec.hand = false; const T = ctx.T.N; for (let l = 1; l <= L && !rec.hand; l++) for (let i = 0; i < T.W[l].length; i++) if (Math.abs(T.W[l][i] - z.W[l][i]) > 1e-9) { rec.hand = true; break; }
      // neurons of layer 1 whose learned part is large and smooth (neighboring pixels agree) come first: their pattern is the easiest to see
      const n = 64, D = (j, i) => z.W[1][j * n + i] - a.W[1][j * n + i]; rec.best = Array.from({ length: ctx.T.N.sizes[1] }, (_, j) => { let s = 0, m = 0, c = 0; for (let i = 0; i < n; i++) m += D(j, i) / n; for (let i = 0; i < n; i++) { const v = D(j, i) - m; s += v * v; if (i % 8 < 7) c += v * (D(j, i + 1) - m); if (i < 56) c += v * (D(j, i + 8) - m); } return { j, v: s > 1e-12 ? (c / 112) / (s / 64) * Math.sqrt(s) : 0 }; }).sort((u, v) => v.v - u.v).map(o => o.j);
      focus = rec.best[0]; reset(); open();
    }
    let cuts = null, delta = null;
    function reset() { cuts = null; delta = rec.snaps[0].W.map(w => w && new Float32Array(w.length)); wasX = null; card = null; }
    // the recording is there: controls, marks, the first moment
    function open() {
      build(); marks(); const tm = arg.tm == null ? null : clamp(+arg.tm || 0, 0, rec.S), place = String(arg.tn || '').split('.'), l = +place[1], j = +place[2] - 1; arg = {};
      if (tm != null) jump(Math.sqrt(tm / rec.S), true); else if (still) jump(1, true); else { jump(0, true); play(true); }
      if (l >= 1 && l <= rec.N.L && j >= 0 && j < rec.N.sizes[l]) { if (place[0] === 'w') toWall(l, j); else ctx.go(place[0] === 'i' ? 'inside' : 'neuron', l, j); } else refit = 3;
      ctx.say(); ctx.save();
    }

    /* ---------- one moment ---------- */
    const at = v => { const Q = rec.snaps; let i = 0, k = Q.length - 1; while (k - i > 1) { const m = (i + k) >> 1; if (Q[m].p <= v) i = m; else k = m; } const d = Q[k].p - Q[i].p; return { a: Q[i], b: Q[k], f: d > 0 ? clamp((v - Q[i].p) / d, 0, 1) : 1 }; };
    const nearest = v => { const { a, b, f } = at(v); return f < 0.5 ? a : b; };
    const m1 = () => { const { a, b, f } = at(p); return { step: f <= 0 ? a.step : f >= 1 ? b.step : Math.round(rec.S * p * p), acc: mix(a.acc, b.acc, f), loss: mix(a.loss, b.loss, f), moved: mix(a.moved, b.moved, f), near: f < 0.5 ? a : b }; };
    function show(how) {
      const { a, b, f } = at(p), N = rec.N, Z = rec.snaps[0]; for (let l = 1; l <= N.L; l++) { const w = N.W[l], u = a.W[l], v = b.W[l], z = Z.W[l], d = delta[l]; for (let i = 0; i < w.length; i++) { const t = f <= 0 ? u[i] : f >= 1 ? v[i] : u[i] + (v[i] - u[i]) * f; w[i] = t; d[i] = t - z[i]; } for (let j = 0; j < N.b[l].length; j++) N.b[l][j] = mix(a.b[l][j], b.b[l][j], f); }
      const m = m1(); dirty = false; E.links[3] = 0; ctx.showNet(N, { step: m.step, acc: m.acc, loss: m.loss, how: how || 'now' }); words(); draw(); side(); patch();
    }
    function jump(v, now) { want = clamp(v, 0, 1); if (now || still) p = want; if (now || still) want = p = nearest(p).p; dirty = true; }
    function play(v) { if (v && p > 0.999) { p = want = 0; dirty = true; } playing = v; if (!v) want = nearest(p).p; const b = bar && q$('.wt-play', bar); if (b) { b.innerHTML = ico(v ? 'pause' : 'play'); b.setAttribute('aria-label', v ? 'Pause' : 'Play'); b.title = v ? 'Pause (space)' : 'Play (space)'; } if (!v) dirty = true; }
    function next(d) { play(false); const Q = rec.snaps, i = clamp(Q.indexOf(nearest(want)) + d, 0, Q.length - 1); jump(Q[i].p); ctx.save(); }

    /* ---------- the moments worth a mark, all computed from the kept networks ---------- */
    function marks() {
      const Q = rec.snaps, M = [], half = Q.find(s => s.acc >= 0.5), nine = Q.find(s => s.acc >= 0.9); if (half) M.push({ p: half.p, t: '50% right', c: 'teal' }); if (nine) M.push({ p: nine.p, t: '90% right', c: 'teal' });
      rec.nine = nine; rec.pic = null; const y = ctx.y; wasX = ctx.x; if (y != null) { let i = Q.length; while (i > 0 && A.forward({ sizes: rec.N.sizes, L: rec.N.L, act: rec.N.act, W: Q[i - 1].W, b: Q[i - 1].b }, ctx.x).guess === y) i--; if (i < Q.length) { rec.pic = Q[i]; M.push({ p: Q[i].p, t: `reads the ${y}`, c: 'gold' }); } }
      rec.marks = M.sort((u, v) => u.p - v.p);
    }

    /* ---------- the film strip under the words ---------- */
    function build() {
      if (!bar) {
        bar = document.createElement('div'); bar.className = 'wt-bar'; bar.innerHTML = `<div class="wt-r"><div class="wt-btn"><button type="button" data-w="0" aria-label="To the start" title="To the start">${ico('start')}</button><button type="button" class="wt-play" data-w="p" aria-label="Play">${ico('play')}</button><button type="button" data-w="1" aria-label="To the end" title="To the end">${ico('end')}</button></div><div class="wt-info"><span class="wt-step"></span><span class="wt-chip" style="--c:var(--p-teal)"><i></i><b data-c="a"></b><span>right on new digits</span></span><span class="wt-chip" style="--c:var(--p-purple)"><i></i><b data-c="l"></b><span>loss</span></span></div></div><div class="wt-track" role="slider" tabindex="0" aria-label="Moment of the training" aria-valuemin="0"><canvas></canvas></div>`;
        track = q$('.wt-track', bar); cv = q$('canvas', bar);
        bar.addEventListener('click', e => { const b = e.target.closest('[data-w]'); if (!b) return; if (b.dataset.w === 'p') { play(!playing); if (!playing) ctx.save(); } else { play(false); jump(+b.dataset.w); ctx.save(); } });
        const place = e => { const r = track.getBoundingClientRect(); jump((e.clientX - r.left - PAD) / (r.width - 2 * PAD)); };
        track.addEventListener('pointerdown', e => { if (e.button > 0) return; drag = true; play(false); try { track.setPointerCapture(e.pointerId); } catch (x) { /* gone already */ } track.focus({ preventScroll: true }); place(e); e.preventDefault(); });
        track.addEventListener('pointermove', e => { if (drag) place(e); });
        ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(k => track.addEventListener(k, () => { if (!drag) return; drag = false; want = nearest(want).p; dirty = true; ctx.save(); }));
        track.addEventListener('keydown', e => { const k = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -6, PageUp: 6 }[e.key]; if (k) next(k); else if (e.key === 'Home' || e.key === 'End') { play(false); jump(e.key === 'End' ? 1 : 0); ctx.save(); } else if (e.key === ' ' || e.key === 'Enter') { play(!playing); if (!playing) ctx.save(); } else return; e.preventDefault(); e.stopPropagation(); });
      }
      if (!ro) { ro = new ResizeObserver(() => draw()); ro.observe(track); } panel();
    }
    const PAD = 14;
    function colors() { const s = getComputedStyle(wo), g = k => s.getPropertyValue(k).trim(); C = { teal: g('--p-teal'), purple: g('--p-purple'), gold: g('--p-gold'), ink: g('--ink'), ink2: g('--ink-2'), line: g('--line'), surf: g('--surface'), ui: g('--ui') || 'sans-serif' }; }
    function draw() {
      if (!cv || !rec || !rec.done) return; const w = track.clientWidth, h = track.clientHeight; if (w < 20) return; if (!C) colors(); const k = Math.min(2, devicePixelRatio || 1); if (cv.width !== Math.round(w * k)) cv.width = Math.round(w * k); if (cv.height !== Math.round(h * k)) cv.height = Math.round(h * k); const c = cv.getContext('2d'); c.setTransform(k, 0, 0, k, 0, 0); c.clearRect(0, 0, w, h);
      const Q = rec.snaps, S = rec.S, small = w < 420, top = 20, bot = h - 22, X = v => PAD + v * (w - 2 * PAD), Ya = v => bot - v * (bot - top), LM = Math.max(...Q.map(q => q.loss)) * 1.02, Yl = v => bot - Math.min(1, v / LM) * (bot - top), m = m1(), x = X(p);
      c.lineJoin = c.lineCap = 'round'; c.fillStyle = C.ink2; c.font = `500 11px ${C.ui}`; c.textAlign = 'center'; c.strokeStyle = C.line; c.lineWidth = 1;
      // steps along the foot: the time line is stretched at the beginning
      let lx = -99; [0, 0.004, 0.02, 0.1, 0.2, 0.4, 0.6, 0.8, 1].map(v => Math.round(v * S)).filter((v, i, a) => a.indexOf(v) === i).forEach(v => { const q = X(Math.sqrt(v / S)); c.globalAlpha = 0.55; c.beginPath(); c.moveTo(q, top); c.lineTo(q, bot + 3); c.stroke(); c.globalAlpha = 1; if (q - lx > (small ? 26 : 32)) { c.fillText(v === 0 ? (small ? '0' : 'step 0') : v, clamp(q, v === 0 && !small ? 20 : 12, w - 12), h - 4); lx = q; } });
      c.beginPath(); c.moveTo(X(0), bot); c.lineTo(X(1), bot); c.stroke();
      const line = (f, col, a, lw) => { c.beginPath(); Q.forEach((q, i) => (i ? c.lineTo(X(q.p), f(q)) : c.moveTo(X(q.p), f(q)))); c.strokeStyle = col; c.globalAlpha = a; c.lineWidth = lw; c.stroke(); c.globalAlpha = 1; }, area = a => { c.beginPath(); c.moveTo(X(0), bot); Q.forEach(q => c.lineTo(X(q.p), Ya(q.acc))); c.lineTo(X(1), bot); c.closePath(); const g = c.createLinearGradient(0, top, 0, bot); g.addColorStop(0, C.teal); g.addColorStop(1, 'transparent'); c.fillStyle = g; c.globalAlpha = a; c.fill(); c.globalAlpha = 1; };
      line(q => Ya(q.acc), C.teal, 0.35, 1.6); line(q => Yl(q.loss), C.purple, 0.35, 1.6);   // what is still to come: thin
      c.save(); c.beginPath(); c.rect(0, 0, x, h); c.clip(); area(0.42); if (st.sky === 'night') { c.shadowBlur = 9; c.shadowColor = C.teal; } line(q => Ya(q.acc), C.teal, 1, 2.6); c.shadowColor = C.purple; line(q => Yl(q.loss), C.purple, 1, 2.6); c.restore();
      // marks
      let rx = -99; c.font = `600 ${small ? 10.5 : 11.5}px ${C.ui}`; rec.marks.forEach(q => { const u = X(q.p), past = p >= q.p - 1e-6; c.strokeStyle = C[q.c]; c.globalAlpha = past ? 0.95 : 0.5; c.setLineDash([3, 3]); c.lineWidth = 1.4; c.beginPath(); c.moveTo(u, top - 3); c.lineTo(u, bot); c.stroke(); c.setLineDash([]); const tw = c.measureText(q.t).width, tx = clamp(Math.max(u, rx + tw / 2 + 7), tw / 2 + 2, w - tw / 2 - 2); if (tx - tw / 2 >= rx) { c.fillStyle = past ? C[q.c] : C.ink2; c.globalAlpha = 1; c.fillText(q.t, tx, 12); rx = tx + tw / 2; } c.globalAlpha = 1; });
      // the head of the film
      c.strokeStyle = C.gold; c.lineWidth = 2.4; if (st.sky === 'night') { c.shadowBlur = 14; c.shadowColor = C.gold; } c.beginPath(); c.moveTo(x, top - 2); c.lineTo(x, bot); c.stroke(); c.shadowBlur = 0; [[Ya(m.acc), C.teal], [Yl(m.loss), C.purple]].forEach(([y, col]) => { c.beginPath(); c.arc(x, y, 4.2, 0, 7); c.fillStyle = col; c.fill(); c.strokeStyle = C.surf; c.lineWidth = 1.5; c.stroke(); });
      c.beginPath(); c.arc(x, bot, 7.5, 0, 7); c.fillStyle = C.gold; c.fill(); c.strokeStyle = C.surf; c.lineWidth = 2.5; c.stroke();
      const step = `<b>${m.step}</b><span> of ${S}</span>`; if (said !== step) { said = step; q$('.wt-step', bar).innerHTML = 'Step ' + step; } q$('[data-c="a"]', bar).textContent = Math.round(100 * m.acc) + '%'; q$('[data-c="l"]', bar).textContent = F(m.loss);
      track.setAttribute('aria-valuemax', S); track.setAttribute('aria-valuenow', m.step); track.setAttribute('aria-valuetext', `Step ${m.step} of ${S}, ${Math.round(100 * m.acc)}% right`);
    }

    /* ---------- pictures of weights: blue raised, orange lowered ---------- */
    const cells = (D, M) => { const n = D.length, k = Math.ceil(Math.sqrt(n)), r = Math.ceil(n / k); let h = ''; for (let i = 0; i < n; i++) h += `<rect x="${i % k + 0.04}" y="${Math.floor(i / k) + 0.04 + (k - r) / 2}" width=".92" height=".92" ${paint(D[i], M)}/>`; return `<svg class="wt-w" viewBox="0 0 ${k} ${k}" aria-hidden="true">${h}</svg>`; };
    const tone = (v, M) => Math.min(1, Math.pow(Math.abs(v) / M, 0.85)).toFixed(3), paint = (v, M) => `fill="var(--p-${v < 0 ? 'orange' : 'blue'})" fill-opacity="${tone(v, M)}"`;
    const recolor = (svg, D, M) => { const R = svg.children; for (let i = 0; i < D.length; i++) { R[i].setAttribute('fill', `var(--p-${D[i] < 0 ? 'orange' : 'blue'})`); R[i].setAttribute('fill-opacity', tone(D[i], M)); } };
    const rowOf = (W, l, j) => { const n = rec.N.sizes[l - 1]; return W[l].subarray(j * n, (j + 1) * n); }, top = D => { let m = 1e-9; for (const v of D) m = Math.max(m, Math.abs(v)); return m; };
    const learned = (q, l, j) => { const a = rowOf(rec.snaps[0].W, l, j), b = rowOf(q.W, l, j); return Array.from(b, (v, i) => v - a[i]); }, endMax = (l, j) => top(learned(rec.snaps[rec.snaps.length - 1], l, j));
    const movedBy = (l, j) => { const a = rowOf(rec.snaps[0].W, l, j), d = rowOf(delta, l, j); let s = 0, t = 0; for (let i = 0; i < a.length; i++) { s += d[i] * d[i]; t += a[i] * a[i]; } return Math.sqrt(s / t); };

    /* ---------- the panel on the left ---------- */
    let digs = [], film = [];
    function panel() {
      pan = ctx.panel('Watch it grow'); pan.classList.add('wt-mod'); const X = A.images('test'), n = 32;
      const s1 = el(pan, 'section', '', `<div class="wt-dig" role="group" aria-label="New digits: pick one to read"></div><p class="wt-n"></p>`), g = q$('.wt-dig', s1); digs = Array.from({ length: n }, (_, i) => { const b = el(g, 'button', '', '<canvas width="8" height="8"></canvas>'); b.type = 'button'; b.title = `Read this ${X.y[i]}`; b.setAttribute('aria-label', `Read this ${X.y[i]}`); const c = q$('canvas', b).getContext('2d'), im = c.createImageData(8, 8); for (let k = 0; k < 64; k++) { const v = X.X[i][k]; im.data.set([10 + 190 * v, 14 + 215 * v, 26 + 229 * v, 255], k * 4); } c.putImageData(im, 0, 0); b.onclick = () => ctx.nextPic(i - st.d); return b; });
      el(pan, 'section', 'wt-f'); strip();
      const s3 = el(pan, 'section'); PG.ui.seg(s3, { label: 'The lines show', options: [['learned', 'What was learned', 'How far training has moved every weight since the start'], ['s', 'Signals now', 'weight × what is sent for this picture']], value: lines, onChange(v) { lines = v; E.links[3] = 0; ctx.redraw(); } });
      if (rec.hand) el(pan, 'p', 'wt-n', 'You turned a weight by hand. This film shows the training without that change. Your network is kept.');
      side();
    }
    function strip() {
      const s = pan && q$('.wt-f', pan); if (!s) return; const M = endMax(1, focus), P = [0, 0.3, 0.6, 1].map(nearest); s.innerHTML = `<h3>Neuron ${ctx.F(1, 0)}.${focus + 1} grows</h3><div class="wt-film">${P.map((q, i) => `<button type="button" data-k="${i}" aria-label="Go to step ${q.step}">${cells(learned(q, 1, focus), M)}step ${q.step}</button>`).join('')}</div><p class="wt-n">What training has added to its 64 weights, one for each pixel. <span class="u">Blue</span>: raised. <span class="d">Orange</span>: lowered.</p>`;
      film = [...s.querySelectorAll('[data-k]')].map((b, i) => { b.onclick = () => { play(false); jump(P[i].p); ctx.save(); }; return { b, q: P[i] }; }); film.at = null;
    }
    function side() {
      if (!pan) return; const q = m1().near; if (side.q !== q || side.d !== st.d || side.pan !== pan) { side.q = q; side.d = st.d; side.pan = pan; let k = 0; digs.forEach((b, i) => { const ok = !q.wrong.has(i); k += ok; b.classList.toggle('ok', ok); b.classList.toggle('me', i === st.d && ctx.y != null); }); q$('.wt-dig + .wt-n', pan).innerHTML = `<b>${k}</b> of these ${digs.length} new digits right`; }
      let best = 0; film.forEach((f, i) => { if (Math.abs(f.q.p - p) < Math.abs(film[best].q.p - p)) best = i; }); if (film.at !== best) { film.at = best; film.forEach((f, i) => f.b.classList.toggle('on', i === best)); }
    }

    /* ---------- the card on the right: start + learned = now ---------- */
    function explain() {
      if (!rec || !rec.done || V.lev === 'ride') return null; const l = V.l, j = V.j, k = V.lev + l + '.' + j; if (moving && card && cardK === k) return card;   // while the film runs, only the numbers of the card change (patch)
      cardK = k; if (V.lev === 'world' || l === 0) return (card = null); const m = m1(), gold = 'var(--p-gold)';
      if (V.lev === 'layer') { const R = Array.from({ length: rec.N.sizes[l] }, (_, i) => [movedBy(l, i), i]).sort((a, b) => b[0] - a[0]).slice(0, 5); return (card = { kicker: ctx.lname(l), color: gold, title: 'Which neurons have learned most?', body: `<p>So far, up to step <span data-wt="s">${m.step}</span>. How far the weights of a neuron have moved, compared with their size at the start:</p><ul class="wo-lst">${R.map(r => `<li><button type="button" data-n="${l},${r[1]}" style="--c:var(--p-teal)">${ctx.Nm(l, r[1])}<b>${far(r[0])}</b></button></li>`).join('')}</ul>`, foot: 'Click one to fly to it, and then step inside.' }); }
      const a = Array.from(rowOf(rec.snaps[0].W, l, j)), b = Array.from(rowOf(rec.N.W, l, j)), M = Math.max(top(a), top(rowOf(rec.snaps[rec.snaps.length - 1].W, l, j)));
      card = { kicker: 'Through time', color: gold, title: ctx.Nm(l, j), body: `<div class="wt-sum"><div>${cells(a, M)}start</div><b>+</b><div data-wt="d">${cells(rowOf(delta, l, j), endMax(l, j))}learned</div><b>=</b><div data-wt="n">${cells(b, M)}now</div></div><p>${l === 1 ? 'One cell for each pixel.' : `One cell for each neuron of ${ctx.lname(l - 1).toLowerCase()}.`} The start is random. Only the middle picture comes from learning, and it is drawn with its own, stronger colors. The two are simply added.</p>`, rows: [['Step', `<span data-wt="s">${m.step}</span>`], ['Its weights have moved by', `<span data-wt="m">${far(movedBy(l, j))}</span>`], ['Its bias', `<span data-wt="b">${F(rec.N.b[l][j])}</span>`], [l === rec.N.L ? 'Its probability now' : 'It sends now', `<span data-wt="o">${out(l, j)}</span>`]] };
      return card;
    }
    const out = (l, j) => (l === rec.N.L ? pct(ctx.FW.p[j]) : F(ctx.FW.a[l][j]));
    function patch() {
      const c = q$('.wo-card'); if (!moving || !c || !card) return; const l = V.l, j = V.j, t = (k, v) => { const e = q$(`[data-wt="${k}"]`, c); if (e) e.textContent = v; }; t('s', m1().step); if (V.lev !== 'neuron' && V.lev !== 'inside') return;
      t('m', far(movedBy(l, j))); t('b', F(rec.N.b[l][j])); t('o', out(l, j)); const d = q$('[data-wt="d"] svg', c), n = q$('[data-wt="n"] svg', c); if (d) recolor(d, rowOf(delta, l, j), endMax(l, j)); if (n) recolor(n, rowOf(rec.N.W, l, j), Math.max(top(rowOf(rec.snaps[0].W, l, j)), top(rowOf(rec.snaps[rec.snaps.length - 1].W, l, j))));
    }

    /* ---------- the words ---------- */
    const back = () => Math.cos((ctx.flight ? ctx.flight.to : ctx.cam).yaw) < 0;
    // the film strip makes the words tall: a wider lens keeps the whole wall above them
    const wallPose = (l, j) => { const c = ctx.POSE.back(l, j), H = wo.clientHeight, f = H > 500 ? clamp((H - 60) / Math.max(120, H - 80 - cap().offsetHeight), 1, 1.7) * (wo.clientWidth < H && wo.clientWidth > 760 ? 1.15 : 1) : 1.15; c.fov = Math.min(114, 2 * Math.atan(Math.tan(c.fov * Math.PI / 360) * f * 0.9) * 180 / Math.PI); c.d *= 1.58; c.t[1] -= 0.07 * ctx.G.r[l]; return c; };
    function toWall(l, j, then) { if (l === 1 && focus !== j) { focus = j; strip(); } wall = 'learned'; ctx.go('inside', l, j, { pose: wallPose(l, j), T: 3, then: () => { ctx.say(); if (then) then(); } }); }
    const another = () => { const B = rec.best, i = B.indexOf(V.l === 1 ? V.j : -1), j = B[(i + 1) % Math.min(12, B.length)]; if (V.lev === 'inside') toWall(1, j); else { focus = j; strip(); ctx.go('neuron', 1, j); } };
    function say() {
      const k = 'Watch it grow'; if (!on) return null;
      if (!rec) return { k, t: 'Your network is new: there is nothing to replay yet', p: `Press the button. Your browser trains the network with ${ctx.STEPS} steps and keeps every important moment. Then you can drag through the training like a film.`, b: [{ t: '▶&#xFE0E; Train and record', on: true, f: () => { begin(ctx.STEPS, true); ctx.say(); } }] };
      if (!rec.done) return { k, t: 'Recording the training', p: '<span data-wt="p">Step 0</span>', b: [] };
      if (V.lev === 'ride') return null;
      const kk = V.lev === 'world' ? k : `<button type="button" data-go="world">Outside</button> › ${V.lev === 'layer' ? ctx.lname(V.l) : ctx.Nm(V.l, V.j)}${V.lev === 'inside' ? ', inside' : ''}`, t = '<span data-wt="t"></span>', q = '<span data-wt="p"></span>', other = { t: 'Another neuron', f: another };
      if (V.lev === 'world' || V.lev === 'layer') return { k: kk, t, p: q, b: [{ t: 'Watch one neuron learn', on: true, f: () => { play(false); jump(0); toWall(1, focus, () => { if (!still) play(true); }); } }, { t: 'Next picture', f: () => ctx.nextPic(1) }, ...(V.lev === 'layer' ? [{ t: 'Go outside', f: () => ctx.go('world') }] : [])] };
      if (V.lev === 'neuron') return { k: kk, t, p: q, b: V.l ? [{ t: 'Go inside', on: true, f: () => toWall(V.l, V.j) }, other, { t: 'Go outside', f: () => ctx.go('world') }] : [{ t: 'Go outside', on: true, f: () => ctx.go('world') }] };
      return { k: kk, t, p: q, b: [back() ? { t: wall === 'learned' ? 'Whole weights' : 'Only what it learned', on: true, f: () => { wall = wall === 'learned' ? 'all' : 'learned'; ctx.think('now'); ctx.say(); words(); } } : { t: 'Look at its weights', on: true, f: () => toWall(V.l, V.j) }, ...(back() ? [{ t: 'Look ahead', f: () => { ctx.fly(ctx.POSE.inside(V.l, V.j), 1.6, ctx.say); ctx.say(); } }] : []), other, { t: 'Step outside', f: ctx.stepOut }] };
    }
    function words() {
      const c = cap(), T = c && q$('[data-wt="t"]', c), P = c && q$('[data-wt="p"]', c); if (!T || !P || !rec || !rec.done) return; const m = m1(), l = V.l, j = V.j, end = m.step === rec.S, FW = ctx.FW; let t, s;
      const reads = `${ctx.y == null ? 'It reads your drawing as' : `This picture is a ${ctx.y}, and the network reads`} <b>${FW.guess}</b>.`;
      if (V.lev === 'world' || V.lev === 'layer') {
        t = m.step === 0 ? 'Nothing learned yet' : end ? `The end: ${pct(m.acc)} of new digits right` : m.acc < 0.5 ? (m.step > rec.S / 2 ? 'It does not get better' : 'The first connections grow') : m.acc < 0.9 ? 'It gets more and more digits right' : 'Now it only polishes';
        s = m.step === 0 ? `All ${A.nWeights(rec.N).toLocaleString('en-US')} weights are random. ${lines === 'learned' ? 'The lines show only what training adds, so there is none.' : reads}` : `The weights have moved by <b>${far(m.moved)}</b> since the start. ${end && rec.nine && rec.nine.step < rec.S ? `It was 90% right after only <b>${rec.nine.step}</b> of ${rec.S} steps.` : reads}`;
      } else if (l === 0) { t = 'A pixel does not learn'; s = 'It only hands on its brightness. What changes are the weights of the connections and the biases of the neurons.'; }
      else if (V.lev === 'neuron' || !back()) { const a = FW.a[l][j]; t = l === rec.N.L ? `At step ${m.step} it gives ${j} a probability of ${pct(a)}` : `At step ${m.step} it sends ${F(a)}`; s = m.step === 0 ? `Its ${rec.N.sizes[l - 1]} weights are still random. Drag the time line and stay here: the picture is the same, but the weights change.` : `Its ${rec.N.sizes[l - 1]} weights have moved by <b>${far(movedBy(l, j))}</b> since the start. Drag the time line and stay here: the picture is the same, but the weights change.`; }
      else if (wall === 'learned') { t = m.step === 0 ? 'Step 0: it has learned nothing yet' : `What it has learned by step ${m.step}`; s = `Each place on the wall is one ${l === 1 ? 'pixel' : 'neuron of the layer before'}. <b style="color:var(--p-blue)">Blue</b>: training raised this weight. <b style="color:var(--p-orange)">Orange</b>: training lowered it. So far they have moved by <b>${far(movedBy(l, j))}</b>.`; }
      else { t = `Its whole weights at step ${m.step}`; const v = movedBy(l, j); s = m.step === 0 ? 'Only the random start: no training yet.' : `The random start plus what it has learned. Training has moved these weights by <b>${far(v)}</b>${v < 0.8 ? ', so much of the random start is still there and hides the pattern' : ''}.`; }
      if (T.textContent !== t) T.textContent = t; if (P._s !== s) { P._s = s; P.innerHTML = s; }
    }
    // the words are written anew by the world; put the film strip back under them
    function attach() { const c = cap(); if (!on || !c || !bar) return; bar.hidden = !(rec && rec.done) || V.lev === 'ride'; c.classList.toggle('wt-g', !bar.hidden); if (bar.parentNode !== c) c.appendChild(bar); words(); draw(); }

    /* ---------- what the world shows instead of its usual lines and wall ---------- */
    function web() {
      const D = E.links, G = ctx.G; if (D.length !== G.nl * 4 || D[3] === MARK) return; const N = rec.N, foc = V.lev === 'neuron' || V.lev === 'inside', z = rec.snaps[rec.snaps.length - 1], a = rec.snaps[0];
      if (!cuts || cuts.show !== st.show) { cuts = N.W.map((w, l) => { if (!w) return 0; const v = new Float32Array(w.length); for (let i = 0; i < v.length; i++) v[i] = Math.abs(z.W[l][i] - a.W[l][i]); v.sort(); return Math.max(1e-6, v[Math.min(v.length - 1, Math.floor(v.length * (1 - st.show / 100)))]); }); cuts.show = st.show; }
      for (let l = 1; l <= N.L; l++) { const n = N.sizes[l - 1], m = N.sizes[l], o = G.off[l - 1], d = delta[l], M = rec.max[l], few = clamp(900 / (n * m * st.show / 100), 0.45, 1.25), zW = z.W[l], aW = a.W[l]; for (let j = 0, q = 0; j < m; j++) for (let i = 0; i < n; i++, q++) { let v = Math.abs(zW[q] - aW[q]) >= cuts[l] ? few : 0; if (foc) v = (l === V.l && j === V.j) || (l === V.l + 1 && i === V.j) ? 1.25 : v * 0.22; else if (V.lev === 'layer') v *= l === V.l || l === V.l + 1 ? 1 : 0.3; const c = d[q] / M, k = (o + q) * 4, s = Math.sign(c) * Math.pow(Math.min(1, Math.abs(c)), 0.75); D[k] = s; D[k + 1] = s; D[k + 2] = Math.abs(c) < 0.004 ? 0 : v; D[k + 3] = 0; } }
      D[3] = MARK; E.push();
    }
    function labels() {
      if (!rec || !rec.done || ctx.trip || V.lev === 'ride') return; if (lines === 'learned') web();
      if (V.lev !== 'inside' || wall !== 'learned' || !E.inP || !back()) { if (walled) { walled = false; ctx.think('now'); } return; } walled = true;   // looking away: the usual inside again
      for (let q = 2; q < E.inW.length; q += 4) E.inW[q] = 0.05; for (let q = 2; q < E.inBv.length; q += 4) E.inBv[q] = 0.25;   // the curve and its bead stand between the eye and the wall
      const l = V.l, j = V.j, n = rec.N.sizes[l - 1], P = E.inP; if (P.length !== (n + 1) * 4) return;
      const d = rowOf(delta, l, j), M = endMax(l, j); for (let i = 0; i < n; i++) { P[i * 4] = Math.sign(d[i]) * Math.pow(Math.abs(d[i]) / M, 0.8); P[i * 4 + 1] = 0; E.inS[i * 4 + 2] = 0.1; } const b = rec.N.b[l][j] - rec.snaps[0].b[l][j]; P[n * 4] = clamp(b / M, -1, 1); P[n * 4 + 1] = 0; E.innerPush();
      if (st.labels) { st.labels = false; queueMicrotask(() => { st.labels = true; }); }   // the usual labels of the wall name today's signals; they would contradict what is drawn
      if (!ctx.flight) { const c = ctx.G.pos[l][j], r = ctx.G.r[l]; lab('wtB', [c[0] - 0.35 * r, c[1] - 0.8 * r, c[2]], `bias <b>${ctx.sg(b)}</b>`, 'tag', { c: ctx.sgn(b) }); }
    }

    return {
      start(a) {
        css(); on = true; arg = a || {}; playing = drag = moving = false; card = null; C = null; side.q = null; wo.classList.add('wt-on'); const c = cap(); c.setAttribute('aria-live', 'off'); mo = new MutationObserver(attach); mo.observe(c, { childList: true });
        const T = ctx.T; if (rec && rec.done && rec.key === keyOf(T) && rec.S === T.step) { reset(); finish(); } else if (T.step > 0) begin(T.step, false); else rec = null;
      },
      stop() { on = playing = drag = false; if (mo) mo.disconnect(); if (ro) ro.disconnect(); mo = ro = null; if (bar) bar.remove(); bar = track = cv = pan = card = null; wo.classList.remove('wt-on'); cap().classList.remove('wt-g'); cap().setAttribute('aria-live', 'polite'); if (rec && !rec.done) rec = null; },
      frame(dt, now) {
        if (!on || !rec) return; if (!rec.done) { record(); return; }
        if (refit && !--refit && V.lev === 'world') ctx.fly(ctx.POSE.world(), 1.4);   // the words have grown by the film strip: the network needs a new place above them
        const q = p; if (playing) { p = want = Math.min(1, p + dt / LONG); if (p >= 1) { play(false); ctx.fire(); ctx.save(); } } else if (p !== want) { p = mix(p, want, still ? 1 : 1 - Math.exp(-dt * 14)); if (Math.abs(p - want) < 0.0006) p = want; }
        if (p !== q) { dirty = true; rec.marks.forEach((m, i) => { if (playing && q < m.p && p >= m.p) ctx.snd.chord([i, i + 2, i + 4]); }); }
        moving = playing || drag || p !== want; if (dirty && (!moving || now - last > 0.03)) { last = now; show(); }
      },
      // another picture: another moment at which it is read right
      thought() { if (rec && rec.done && wasX && wasX !== ctx.x) { marks(); card = null; words(); draw(); side(); } },
      say, explain, labels, sky() { C = null; card = null; draw(); },
      key(e) { if (e.key !== ' ' || !rec || !rec.done) return false; play(!playing); if (!playing) ctx.save(); return true; },
      save() { if (!rec || !rec.done) return {}; const n = (V.lev === 'neuron' || V.lev === 'inside') && V.l > 0; return { tm: nearest(want).step, tn: n ? `${V.lev === 'neuron' ? 'n' : back() ? 'w' : 'i'}.${V.l}.${V.j + 1}` : null }; },
      get _rec() { return rec; }, get _p() { return p; }, get _playing() { return playing; }, _jump: (v, n) => { play(false); jump(v, n); }, _play: play
    };
  };
})();
