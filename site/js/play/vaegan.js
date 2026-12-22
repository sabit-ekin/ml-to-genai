/* Playgrounds · VAE and GAN lab (#play-vaegan).
   Part A, The latent space: a variational autoencoder (VAE) with a 2-number code, trained on 1,000 handwritten digits while the
     lab opens. A map of the 200 held-out codes with the Gaussian of the selected digit, the decoder at any place of the map,
     a path between two digits in code space and in pixel space, and reconstruction against KL for eleven values of β.
   Part B, Generator against discriminator: two generative adversarial networks (GANs), A and B, trained on the same ring of
     eight clusters from the same starting weights. D's surface, both losses, D(real) and D(fake), and clusters covered.
     Every 25 steps a snapshot is kept, so any earlier step can be shown again.
   Modes (link parameter mx): Classic; Inside the math (block diagram with Replay); Showdown (a VAE and the two GANs
     of Part B on the same ring, from the same noise; it has no parts); Guess first.
   Training runs in short time slices (startJob), so the page never freezes. */
(function () {
  'use strict';
  const A = window.PGA.vaegan, esc = PG.esc, F = (v, d) => (d != null && d < 3 && Math.abs(v) < 1e-3 ? (0).toFixed(d) : PG.fmt(v, d)), T = PG.tex.n;
  const MIXES = [
    ['classic', 'Classic', ''],
    ['pipe', 'Inside the math', 'A block diagram of the computation with the current numbers. Replay builds it one box at a time; click a box for its math.'],
    ['showdown', 'Showdown', 'A VAE and two GANs learn the same ring of eight clusters and draw from the same noise. Who covers everything, and who draws clean samples?'],
    ['guess', 'Guess first', 'Make a guess, then the lab trains and shows whether you were right.']
  ];
  const LRS = [1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2], BOX = { x0: -2.15, x1: 2.15, y0: -2.15, y1: 2.15 };
  const RANGES = [3, 4, 5, 6.5, 8, 10, 13, 17, 22, 30, 40], FR = 8, OPEN = A.VAE.open, CAPE = A.VAE.cap;
  const C0 = n => `var(--p-${n})`, int = v => Math.round(v).toLocaleString('en-US'), pct = v => (isFinite(v) ? Math.round(100 * v) + '%' : '–');
  const fx = (v, d) => { const s = v.toFixed(d == null ? 2 : d); return +s === 0 ? s.replace('-', '') : s.replace('-', '−'); };   // fixed decimals: a tiny KL reads 0.00, never −0.00 or 3e-4
  const vec = (v, d) => `(${fx(v[0], d)}, ${fx(v[1], d)})`, lrT = v => String(+v.toPrecision(1));
  const an = y => (y === 8 ? 'an 8' : 'a ' + y);
  const LOSSN = { ns: 'non-saturating', mm: 'minimax' }, LOSSF = { ns: '-\\log D(G(z))', mm: '\\log(1 - D(G(z)))' };

  if (!document.getElementById('vaegan-style')) {
    const s = document.createElement('style'); s.id = 'vaegan-style';
    s.textContent = '.pg-stage.vg-a{grid-template-columns:minmax(0,1.38fr) minmax(0,1fr);grid-template-rows:minmax(0,1.95fr) minmax(0,1fr)}'
      + '.pg-stage.vg-b{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1.75fr) minmax(0,1fr)}'
      + '.pg-stage.vg-mix{grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);grid-template-rows:auto;align-content:start}.pg-stage.vg-mix.vg-mb{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}'
      + '.pg-stage.vg-mix>.pg-cv{height:24em}.pg-stage.vg-mix>.pg-cv.vg-low{height:14em}'
      + '.pg-stage>.pg-dpanel{grid-column:1/-1;order:-1}'
      + '.vg-sw{position:absolute;right:.4em;top:.3em;margin:0}.vg-sw .pg-seg{margin:0;flex-wrap:nowrap}.vg-sw .pg-seg button{font-size:.78em;padding:.28em .55em}'
      + '.vg-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em;font-size:.92em;color:var(--ink-2)}.vg-bar .pg-segw{margin:0 0 0 auto}'
      + '.pg-note.vg-n2{min-height:2.9em}.pg-note.vg-n3{min-height:4.4em}'
      + '.vg-lab .pg-runinfo{flex-basis:100%;min-height:1.5em}'
      + '.vg-guess{min-height:21em}.vg-guess .pg-guess{padding:.4em}.vg-verdict{text-align:center;margin:.3em 0 0;min-height:4.8em}'
      + '.vg-guess .btn:disabled{opacity:.5;cursor:default}.vg-guess .btn[aria-pressed=true]{opacity:1;background:color-mix(in srgb,var(--c) 18%,var(--surface));font-weight:700}'
      + '.vg-verdict b.ok{color:var(--good)}.vg-verdict b.no{color:var(--warn)}'
      + '.pg-stage.vg-mix.vg-sd>.pg-cv{height:24em}'
      + '.vg-t{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}.vg-t th,.vg-t td{padding:.34em .45em;text-align:right;border-bottom:1px solid var(--line)}.vg-t thead th{font-size:.86em;font-weight:600;color:var(--ink-2);line-height:1.25;vertical-align:bottom}.vg-t th:first-child{text-align:left}'
      + '.vg-t td.best{font-weight:700;background:color-mix(in srgb,var(--good) 14%,transparent)}.vg-m{font:inherit;font-weight:700;color:var(--ink);background:none;border:0;padding:.15em .1em;cursor:pointer;display:inline-flex;align-items:center;gap:.45em;text-align:left}.vg-m svg{width:1em;height:1em;flex:none}.vg-m:hover,.vg-m[aria-pressed=true]{text-decoration:underline;text-underline-offset:.2em}'
      + '.vg-say{min-height:6.1em;margin:.55em 0 0}.vg-say .pg-note{margin-top:.45em}.vg-say .btn:disabled{opacity:.6;cursor:default}'
      + '@media (max-width:760px){.vg-t th,.vg-t td{padding:.34em .25em}.vg-t .hs{display:none}.vg-say{min-height:11.5em}.vg-bar>span{flex-basis:100%}.pg-stage.vg-a,.pg-stage.vg-b,.pg-stage.vg-mix,.pg-stage.vg-mix.vg-mb{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}'
      + '.pg-stage>.pg-cv.vg-map,.pg-stage.vg-mix>.pg-cv.vg-map{min-height:0;height:98vw}.pg-stage>.pg-cv.vg-dec,.pg-stage.vg-mix>.pg-cv.vg-dec{min-height:0;height:88vw}'
      + '.pg-stage>.pg-cv.vg-strip,.pg-stage.vg-mix>.pg-cv.vg-strip{min-height:0;height:44vw}.pg-stage>.pg-cv.vg-low,.pg-stage.vg-mix>.pg-cv.vg-low{min-height:0;height:62vw}.pg-stage>.pg-cv.vg-strip.vg-low{height:46vw}'
      + '.vg-guess{min-height:29.4em}.vg-verdict{min-height:8.5em}.pg-stage.vg-mix>.pg-dpanel{min-height:22em}}';
    document.head.appendChild(s);
  }

  PG.register('vaegan', function (body, api) {
    const Q = api.params;
    const num = (v, lo, hi, d) => { const x = +v; return v != null && v !== '' && isFinite(x) ? Math.max(lo, Math.min(hi, x)) : d; };
    const whole = (v, lo, hi, d) => Math.round(num(v, lo, hi, d));
    const near = (v, list, d) => { const x = num(v, -1e9, 1e9, d); return list.reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a)); };
    const cfgIn = (key, pre, k) => {
      const p = A.PRESETS[Object.keys(A.PRESETS).includes(Q[key]) ? Q[key] : pre];
      return { loss: Q['l' + k] === 'mm' || Q['l' + k] === 'ns' ? Q['l' + k] : p.loss, lrG: near(Q['g' + k], LRS, p.lrG), lrD: near(Q['d' + k], LRS, p.lrD), kD: whole(Q['k' + k], 1, 5, p.kD) };
    };
    const NT = A.Xte.length, DEF = { i: 82, P: 30, Q: 3 };
    const st = {
      part: Q.p === 'B' ? 'B' : 'A', mx: MIXES.some(m => m[0] === Q.mx) ? Q.mx : 'classic',
      beta: near(Q.b, A.BETAS, 1), s: whole(Q.s, 1, 99, 1), i: whole(Q.i, 0, NT - 1, DEF.i), P: whole(Q.fp, 0, NT - 1, DEF.P), Q: whole(Q.fq, 0, NT - 1, DEF.Q), t: num(Q.t, 0, 1, 0.5),
      z: Q.zx != null && Q.zy != null && isFinite(+Q.zx) && isFinite(+Q.zy) ? [num(Q.zx, -40, 40, 0), num(Q.zy, -40, 40, 0)] : null, grid: Q.gr !== '0',
      a: cfgIn('pa', 'even', 'a'), b: cfgIn('pb', 'strong', 'b'), sb: whole(Q.sb, 1, 99, 1), cv: Q.cv === 'out' ? 'out' : 'loss', k: null, goal: A.STEPS, sh: Q.sh === 'A' ? 'A' : 'B', fi: whole(Q.f, 0, 999, 7),
      vs: near(Q.vs, A.RV.list, A.RV.s), sy: Q.sy === 'near' ? 'near' : 'cov', back: null,   // Showdown: the VAE's output noise, the curve shown, and the part to return to
      rev: -1, guess: null, gObj: null, scored: false, score: { A: [0, 0], B: [0, 0] }, gq: { A: 0, B: 0 }
    };
    let dead = false, coarse = false /* while something moves, D's surface is computed on a coarser grid */, replayT = 0, walkT = 0, job = null, jobT = 0, lastPaint = 0, lastInsp = 0;
    const bank = A.epsBank(NT, 5), models = new Map();      // Part A: one model for each β, all from the same start and the same images in the same order
    let R = { A: null, B: null };                            // Part B: the two runs
    let V = null;                                            // Showdown: the VAE on the ring
    const sdOn = () => st.mx === 'showdown', SDN = { V: ['gold', 2, [2, 4], 'VAE'], A: ['blue', 0, [], 'GAN A'], B: ['purple', 1, [7, 4], 'GAN B'] }, WHO = ['V', 'A', 'B'];
    if (sdOn() && st.part === 'A') { st.back = 'A'; st.part = 'B'; }
    const live = () => (sdOn() && V ? [R.A, R.B, V] : [R.A, R.B]), itMin = () => Math.min(...live().map(r => r.it)), mkV = () => { V = A.ringVae({ seed: st.sb, s: st.vs }); };

    /* ---------- Part A state ---------- */
    function record(m) { m.ev = m.v.evaluate(A.Xte, bank); m.ver++; m.hist.push({ ep: m.v.ep, rec: m.ev.rec, kl: m.ev.kl }); }
    function model(b) {
      const key = b == null ? st.beta : b;
      if (!models.has(key)) { const m = { beta: key, v: A.vae({ seed: st.s, beta: key }), hist: [], ver: 0 }; record(m); models.set(key, m); }
      return models.get(key);
    }
    const code = i => model().ev.codes[i], pathZ = t => A.lerp(code(st.P).mu, code(st.Q).mu, t), curZ = () => st.z || pathZ(st.t);
    /* ---------- Part B state ---------- */
    const cfg = ab => (ab === 'A' ? st.a : st.b);
    const presetOf = c => Object.keys(A.PRESETS).find(k => ['loss', 'lrG', 'lrD', 'kD'].every(q => A.PRESETS[k][q] === c[q])) || 'own';
    const mkRun = ab => { R[ab] = A.ganRun(Object.assign({ seed: st.sb }, cfg(ab))); };
    const lastK = () => Math.min(...live().map(r => r.snaps.length)) - 1, curK = () => (st.k == null ? lastK() : Math.max(0, Math.min(lastK(), st.k)));
    const snap = ab => R[ab].show(curK());
    if (st.part === 'A') model(); else { mkRun('A'); mkRun('B'); if (sdOn()) mkV(); }

    /* ---------- training in short slices, so the page stays responsive ---------- */
    function stopJob() { clearTimeout(jobT); job = null; }
    function startJob(tick, done, during) {
      stopJob(); const me = (job = { tick }); let end = performance.now();
      const loop = () => {
        if (dead || job !== me) return;
        const t0 = performance.now(), slice = Math.max(14, Math.min(250, (t0 - end) / 2)); let more = true;   // longer slices when the browser slows the timers of a page in the background
        while (more && performance.now() - t0 < slice) more = tick();
        if (!more) { job = null; done && done(); refresh(); return; }
        if (performance.now() - lastPaint > 60) { lastPaint = performance.now(); if (during) during(); else if (!PG.reduced()) refresh(true); else paintRun(); }
        end = performance.now(); jobT = setTimeout(loop, 0);
      };
      jobT = setTimeout(loop, 0);
    }
    const trainVae = (m, goal) => () => { if (m.v.ep < goal && m.v.step()) record(m); return m.v.ep < goal; };
    function openVae(done) { const m = model(); if (m.v.ep >= OPEN) { refresh(); done && done(); return; } startJob(trainVae(m, OPEN), done); }
    function tickGan() { const g = Math.min(A.CAP, st.goal), r = live().reduce((a, b) => (b.it < a.it ? b : a)); if (r.it < g) r.advance(5); return itMin() < g; }
    function openGan(done) { startJob(tickGan, done); }

    /* ---------- layout and rail ---------- */
    const L = PG.layout(body), grow = PG.grow(body, { stick: st.mx === 'classic' }), modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    body.classList.add('vg-lab');
    const gPart = PG.ui.group(L.rail, 'Part', { lead: true });
    const segPart = PG.ui.seg(gPart, { label: '', value: st.part, options: [['A', 'A · Latent space', 'A variational autoencoder squeezes each digit into two numbers'], ['B', 'B · Two networks', 'A generator against a discriminator']], onChange: v => setPart(v) });
    const partNote = PG.ui.note(gPart, '', 'vg-n2');
    const vis = () => !!L.stage.offsetParent, sl = (g, label, list, val, on, fmt) => PG.ui.slider(g, { label, min: 0, max: list.length - 1, value: val, map: i => list[i], unmap: v => list.indexOf(v), fmt: fmt || String, onChange: on });

    /* Part A */
    const gRunA = PG.ui.group(L.rail, 'Run · train the VAE', { run: true });
    const runA = PG.runner(gRunA, { playLabel: 'Train', stepLabel: '1 epoch', speeds: [['Slow', 0.2], ['Normal', 1], ['Fast', 4]], speed: 1,
      step: () => { if (blocked()) return false; const m = model(); if (job) stopJob(); if (m.v.ep >= CAPE) return false; for (let n = runA.playing() ? 10 : 1e9; n > 0; n--) if (m.v.step()) { record(m); break; } return m.v.ep < CAPE; },
      reset: () => { if (blocked()) return; stopJob(); models.delete(st.beta); model(); },
      toEnd: () => { if (blocked()) return; const m = model(), goal = Math.min(CAPE, Math.max(OPEN, m.v.ep + 40)); startJob(trainVae(m, goal)); }, draw: () => refresh(runA.playing()), done: () => refresh(), visible: vis });
    const metA = PG.ui.metrics(gRunA, ['Rebuild error', 'KL', 'Error + β·KL']);
    PG.ui.note(gRunA, 'Nats per image, on 200 held-out digits.');
    const gBeta = PG.ui.group(L.rail, 'Pull to the prior');
    const sBeta = sl(gBeta, 'β, the weight of the KL', A.BETAS, st.beta, v => setBeta(v));
    const noteBeta = PG.ui.note(gBeta, '', 'vg-n3');
    PG.ui.buttons(gBeta, [{ label: 'Train all β', title: 'Train one model for each value of β, each for 40 epochs from the same start, and draw them all on the trade-off', onClick: () => trainAll() }]);
    const gWalk = PG.ui.group(L.rail, 'Walk from P to Q');
    const bWalk = PG.ui.buttons(gWalk, [{ label: '', primary: true, title: 'Walk along the line from P to Q', onClick: () => walk() }, { label: 'New pair', title: 'Two other held-out digits of different classes', onClick: () => newPair() }]).btns[0];
    const sT = PG.ui.slider(gWalk, { label: 'Position t', min: 0, max: 1, step: 0.01, value: st.t, fmt: v => v.toFixed(2), onInput: v => { stopWalk(); st.t = v; st.z = null; refresh(true); }, onChange: () => { save(); insp.refresh(); } });
    const gSel = PG.ui.group(L.rail, 'Selected digit');
    const noteSel = PG.ui.note(gSel, '', 'vg-n2');
    PG.ui.buttons(gSel, [{ label: 'Next', title: 'The next held-out digit', onClick: () => pickDigit((st.i + 1) % NT) }, { label: 'Use as P', onClick: () => { st.P = st.i; st.z = null; save(); refresh(); } }, { label: 'Use as Q', onClick: () => { st.Q = st.i; st.z = null; save(); refresh(); } }]);
    const gView = PG.ui.group(L.rail, 'Map and start');
    PG.ui.check(gView, { label: 'Show what the decoder draws, behind the codes', value: st.grid, onChange: v => { st.grid = v; save(); refresh(); } });
    PG.ui.buttons(gView, [{ label: 'Sample z ~ N(0, I)', title: 'Draw a code from the prior and decode it', onClick: () => { stopWalk(); st.z = [zr.normal(), zr.normal()]; insp.pin(null); save(); refresh(); insp.pin({ kind: 'z', id: 'z' }); } }, { label: 'New start', title: 'Other starting weights and another order of the images', onClick: () => { stopJob(); runA.stop(); stopWalk(); st.s = st.s % 99 + 1; models.clear(); model(); save(); openVae(); } }]);
    const zr = PGM.rng(2027);

    /* Part B */
    const gRunB = PG.ui.group(L.rail, 'Run · train both GANs', { run: true });
    const runB = PG.runner(gRunB, { playLabel: 'Train', stepLabel: '25 steps', speeds: [['Slow', 0.1], ['Normal', 0.4], ['Fast', 1]], speed: 1,
      step: () => { if (blocked()) return false; if (job) { stopJob(); st.goal = Math.max(R.A.it, R.B.it); } st.k = null; st.goal = Math.min(A.CAP, Math.max(R.A.it, R.B.it) + A.EVERY); st.goal -= st.goal % A.EVERY; while (tickGan()); return st.goal < A.CAP; },
      reset: () => { if (blocked()) return; stopJob(); stopReps(); st.k = null; st.goal = 0; mkRun('A'); mkRun('B'); V = null; if (sdOn()) mkV(); },
      toEnd: () => { if (blocked()) return; st.k = null; st.goal = Math.min(A.CAP, Math.max(R.A.it, R.B.it) < A.STEPS ? A.STEPS : A.CAP); openGan(); }, draw: () => refresh(runB.playing()), done: () => refresh(), visible: vis });
    const metB = PG.ui.metrics(gRunB, ['Covered A', 'Covered B', 'Near a cluster A', 'Near a cluster B']);
    const sK = PG.ui.slider(gRunB, { label: 'Step shown', min: 0, max: 1, value: 1, fmt: v => int(v * A.EVERY), onInput: v => { runB.stop(); st.k = v >= lastK() ? null : v; refresh(true); }, onChange: () => refresh() });
    const ganGrp = (ab, color) => {
      const g = PG.ui.group(L.rail, 'Run ' + ab, { ab, color }), c = cfg(ab), ch = f => v => { f(v); cfgChanged(ab); };
      const sel = PG.ui.select(g, { label: 'Setting', value: presetOf(c), options: Object.keys(A.PRESETS).map(k => [k, A.PRESETS[k].name]).concat([['own', 'Your own (sliders below)']]), onChange: v => { if (A.PRESETS[v]) { const p = A.PRESETS[v]; Object.assign(c, { loss: p.loss, lrG: p.lrG, lrD: p.lrD, kD: p.kD }); cfgChanged(ab); } } });
      const seg = PG.ui.seg(g, { label: 'Generator loss', value: c.loss, options: [['ns', 'Non-saturating', '−log D(G(z))'], ['mm', 'Minimax', 'log(1 − D(G(z)))']], onChange: ch(v => (c.loss = v)) });
      const lg = sl(g, 'Generator learning rate', LRS, c.lrG, ch(v => (c.lrG = v)), lrT), ld = sl(g, 'Discriminator learning rate', LRS, c.lrD, ch(v => (c.lrD = v)), lrT);
      const kd = PG.ui.slider(g, { label: 'D steps per G step', min: 1, max: 5, value: c.kD, onChange: ch(v => (c.kD = v)) });
      return { g, sync() { sel.set(presetOf(c), true); seg.set(c.loss, true); lg.set(c.lrG, true); ld.set(c.lrD, true); kd.set(c.kD, true); } };
    };
    const UA = ganGrp('A', 'blue'), UB = ganGrp('B', 'purple');
    const gVae = PG.ui.group(L.rail, 'VAE'); L.rail.insertBefore(gVae, UA.g);
    sl(gVae, 'Noise s added to its output', A.RV.list, st.vs, v => { st.vs = v; runB.stop(); stopJob(); stopReps(); st.k = null; st.goal = Math.max(A.STEPS, R.A.it, R.B.it); mkV(); save(); openGan(); });
    PG.ui.note(gVae, 'The VAE says: a point is my drawing plus noise. Each real cluster has a spread of 0.08.', 'vg-n2');
    const gSeed = PG.ui.group(L.rail, 'Start');
    const noteSeed = PG.ui.note(gSeed, '', 'vg-n2');
    PG.ui.buttons(gSeed, [{ label: 'New start', title: 'Other starting weights and other random numbers, the same for A and B', onClick: () => { st.sb = st.sb % 99 + 1; rebuildB(); } }]);

    const groups = { A: [gRunA, gBeta, gWalk, gSel, gView], B: [gRunB, gVae, UA.g, UB.g, gSeed] };
    const NOTES = { A: 'A variational autoencoder (VAE) squeezes 64 pixels into 2 numbers and rebuilds the digit from them.', B: 'Two generative adversarial networks (GANs) learn the same ring of eight clusters.' };

    /* ---------- changes ---------- */
    const blocked = () => { if (st.mx === 'guess' && st.guess == null) { guessNudge(); return true; } return false; };
    function setBeta(v) { runA.stop(); stopJob(); stopWalk(); st.beta = v; sBeta.set(v, true); model(); save(); openVae(); }
    function trainAll() {
      runA.stop(); const list = [st.beta].concat(A.BETAS.filter(b => b !== st.beta)); let k = 0;
      startJob(() => { while (k < list.length && model(list[k]).v.ep >= OPEN) k++; if (k >= list.length) return false; trainVae(model(list[k]), OPEN)(); return true; }, null,
        () => { runA.info(`Training β = ${list[Math.min(k, list.length - 1)]} (${Math.min(k + 1, list.length)} of ${list.length})`); if (k === 0) refresh(true); else if (!PG.reduced()) DEFS.A[3][2](); });
    }
    function pickDigit(i) { st.i = i; save(); refresh(); insp.pin({ kind: 'digit', id: 'd', i }); }
    function newPair() { stopWalk(); do { st.P = zr.int(NT); st.Q = zr.int(NT); } while (A.yte[st.P] === A.yte[st.Q]); st.z = null; save(); refresh(); }
    function stopWalk() { cancelAnimationFrame(walkT); walkT = 0; paintWalk(); }
    function walk() {
      if (walkT) { stopWalk(); save(); insp.refresh(); return; }
      st.z = null;
      if (PG.reduced()) { st.t = 1; sT.set(1, true); save(); refresh(); return; }
      let t0 = 0; const f = ts => { if (dead || !vis()) { walkT = 0; return; } if (!t0) t0 = ts; st.t = Math.min(1, (ts - t0) / 4200); sT.set(st.t, true); refresh(true); if (st.t >= 1) { walkT = 0; paintWalk(); save(); insp.refresh(); return; } walkT = requestAnimationFrame(f); };
      walkT = requestAnimationFrame(f); paintWalk();
    }
    const paintWalk = () => { bWalk.innerHTML = walkT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶&#xFE0E;</span> Replay'; };
    function cfgChanged(ab) { runB.stop(); stopJob(); stopReps(); if (st.mx === 'guess') { st.guess = null; } else st.goal = Math.max(A.STEPS, R[ab === 'A' ? 'B' : 'A'].it); st.k = null; mkRun(ab); syncB(); save(); if (st.mx === 'guess') { paintGuess(); refresh(); } else openGan(); }
    function rebuildB() { runB.stop(); stopJob(); stopReps(); st.k = null; st.goal = A.STEPS; mkRun('A'); mkRun('B'); V = null; if (sdOn()) mkV(); syncB(); save(); if (st.mx === 'guess') { st.guess = null; refresh(); paintDiag(); } else openGan(); }
    function syncB() { UA.sync(); UB.sync(); }

    /* ---------- refresh ---------- */
    function paintRun() {
      if (st.part === 'A') {
        const m = model(), e = m.ev;
        metA.set(fx(e.rec, 1), fx(e.kl), fx(e.rec + m.beta * e.kl, 1));
        runA.info(m.v.ep ? `Epoch ${m.v.ep} of ${CAPE}${job && m.v.ep < OPEN ? ' · training' : ''}` : 'Epoch 0: not trained yet.');
      } else {
        const a = snap('A'), b = snap('B'), n = itMin();
        metB.set(`${a.covered} of 8`, `${b.covered} of 8`, pct(a.near), pct(b.near));
        runB.info(job ? `Training: step ${int(n)} of ${int(Math.min(A.CAP, st.goal))}` : n ? `${int(n)} ${sdOn() ? '' : 'generator '}steps trained` : 'Step 0: not trained yet.');
        sK.input.max = Math.max(1, lastK()); sK.set(curK(), true);
      }
    }
    function refresh(light) {
      if (dead) return;
      paintRun();
      if (st.part === 'A') {
        const m = model(), c = code(st.i), e = m.ev, gone = e.kl < 0.05 && m.v.ep >= 10;
        noteBeta.textContent = gone ? `Collapsed: every code is close to N(0, I), so the decoder draws one average digit.${m.beta === 64 ? ' β = 64 is what averaging the 64 pixels does.' : ''}`
          : m.beta === 0 ? 'No pull at all: the codes drift far beyond the prior, so samples from it reach only some digits.' : m.beta < 1 ? 'A weak pull: sharper digits, codes that need more nats.' : m.beta === 1 ? 'The standard VAE: error + KL is the negative evidence lower bound (ELBO).' : m.beta < 3 ? 'A strong pull: smaller KL, blurrier digits.' : 'A very strong pull to the prior.';
        noteSel.textContent = `Held-out digit ${st.i + 1}, ${an(A.yte[st.i])}. Mean ${vec(c.mu)}, spread σ ${vec(c.sd)}.`;
      } else noteSeed.textContent = sdOn() ? `Start ${st.sb}: new weights for all three. The ring and the noise stay the same.` : `Start ${st.sb}: A and B begin with the same weights and see the same ring.`;
      coarse = !!light; drawAll(); coarse = false;
      if (!light || performance.now() - lastInsp > 450) { lastInsp = performance.now(); insp.refresh(); if (st.mx === 'pipe' || sdOn()) paintDiag(); }
    }

    /* ---------- part and mode ---------- */
    function stopReplay() { clearInterval(replayT); replayT = 0; }
    function stopAll() { runA.stop(); runB.stop(); stopJob(); stopWalk(); stopReplay(); stopReps(); }
    function syncPart() {
      segPart.set(st.part, true); gPart.hidden = sdOn(); metB.el.hidden = sdOn(); PG.ui.retitle(gRunB, sdOn() ? 'Run · train all three' : 'Run · train both GANs'); PG.ui.retitle(UA.g, sdOn() ? 'GAN' : 'Run A'); PG.ui.retitle(UB.g, sdOn() ? 'GAN' : 'Run B'); Object.keys(groups).forEach(p => groups[p].forEach(g => (g.hidden = p !== st.part || (g === gVae && !sdOn()) || (st.mx === 'guess' && [gBeta, gSeed, UA.g, UB.g].includes(g))))); partNote.textContent = NOTES[st.part]; }
    function setPart(v) { if (v === st.part) return; stopAll(); st.part = v; enter(); }
    function setMix(v) {
      stopAll(); st.mx = v; if (sdOn()) { if (st.part === 'A') { st.back = 'A'; st.part = 'B'; } } else if (st.back) { st.part = st.back; st.back = null; }   // the Showdown has no parts: go back to the part it was opened from
 modeBar.set(v); grow.stick(v === 'classic'); enter(); }
    function enter() {
      st.rev = -1; st.guess = null; st.scored = false; st.gObj = null;   // the runs and the new canvases must exist before the Inspector is cleared (it redraws at once)
      if (st.part === 'A') { if (st.mx === 'guess') guessBase(); sBeta.set(st.beta, true); model(); } else { if (!R.A) { mkRun('A'); mkRun('B'); } if (sdOn() && !V) mkV(); st.goal = Math.max(A.STEPS, R.A.it, R.B.it); }
      syncPart(); syncB(); buildStage(); insp.pin(null); save(); refresh(); paintDiag();
      if (st.part === 'A') openVae(() => paintDiag()); else if (itMin() < st.goal) openGan(() => paintDiag());
    }

    /* ---------- stage ---------- */
    let cv = [], diag = null, offs = [], cache = {};
    const DEFS = {
      A: [['Map of the codes', 'vg-map', drawMap, true], ['The decoder and the selected digit', 'vg-dec', drawDec], ['Walk from P to Q', 'vg-strip vg-low', drawStrip], ['Rebuild error against KL', 'vg-low', drawTrade]],
      B: [['Run A on the plane', 'vg-map', () => drawPlane(0, 'A')], ['Run B on the plane', 'vg-map', () => drawPlane(1, 'B')], ['Losses or discriminator outputs over training', 'vg-low', drawCurves], ['Clusters covered over training', 'vg-low', drawModes]]
    };
    const SDEFS = [['Samples of the VAE on the plane', 'vg-map', () => sdPlane(0, 'V')], ['Samples of GAN A on the plane', 'vg-map', () => sdPlane(1, 'A')], ['Samples of GAN B on the plane', 'vg-map', () => sdPlane(2, 'B')], ['Clusters covered, or samples near a cluster, over training', 'vg-low', sdCurve]];
    const defs = () => (sdOn() ? SDEFS : DEFS[st.part]);
    function buildStage() {
      offs.forEach(f => f()); offs = []; cache = {};
      [...L.stage.children].forEach(c => c.remove());
      L.stage.className = 'pg-stage ' + (st.mx !== 'classic' ? 'vg-mix' + (st.part === 'B' ? ' vg-mb' : '') + (sdOn() ? ' vg-sd' : '') : st.part === 'A' ? 'vg-a' : 'vg-b');
      cv = defs().map(d => PG.canvas(L.stage, { label: d[0], cls: d[1], drag: !!d[3] }));
      if (sdOn()) PG.ui.seg(cv[3].wrap, { label: '', value: st.sy, options: [['cov', 'Covered'], ['near', 'Near']], onChange: v => { st.sy = v; save(); drawAll(); } }).el.classList.add('vg-sw');
      else if (st.part === 'B') PG.ui.seg(cv[2].wrap, { label: '', value: st.cv, options: [['loss', 'Losses'], ['out', 'D outputs']], onChange: v => { st.cv = v; save(); drawAll(); insp.refresh(); } }).el.classList.add('vg-sw');
      diag = null;
      if (st.mx !== 'classic') {
        diag = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => { if (st.mx === 'pipe') insp.hover(id && id.startsWith('vg') ? { kind: 'box', id: id.slice(2) } : null); } });
        diag.addEventListener('click', onPanelBtn);
      }
      cv.forEach((c, j) => {
        const map = st.part === 'A' && j === 0, setZ = p => { const m = c.map; if (!m) return; stopWalk(); st.z = [m.v.ix(p.x), m.v.iy(p.y - m.top)].map(q => Math.max(-m.R, Math.min(m.R, q))); };
        offs.push(PG.pointer(c.el, {
          down: p => {   // touch: only a press on the cross drags, so a swipe over the map still scrolls the page (a tap moves the cross)
            if (!map || !c.map || p.y <= c.map.top) return false;
            if (p.e.pointerType !== 'touch') return true;
            const z = curZ(), m = c.map; return Math.hypot(m.v.X(z[0]) - p.x, m.v.Y(z[1]) + m.top - p.y) < 28;
          }, drag: p => { setZ(p); refresh(true); }, up: () => { save(); insp.refresh(); },
          hover: p => { insp.hover(pick(j, p)); drawAll(); }, leave: () => { insp.hover(null); drawAll(); },
          click: p => {
            const s = pick(j, p); if (!s) return;
            if (s.kind === 'digit') { st.i = s.i; save(); refresh(); }
            if (s.kind === 'z' && map) { setZ(p); refresh(); insp.pin({ kind: 'z', id: 'z' }); drawAll(); return; }
            if (s.kind === 'frame') { st.t = s.k / FR; st.z = null; sT.set(st.t, true); save(); refresh(); }
            if (s.kind === 'beta' && s.b !== st.beta && st.mx !== 'guess') { setBeta(s.b); insp.pin(s); return; }
            if (s.kind === 'at') { st.k = s.k >= lastK() ? null : s.k; refresh(); }
            if (s.kind === 'fake') { st.fi = s.i; st.sh = s.ab; save(); }
            if (s.kind === 'zz') { st.fi = s.i; save(); }
            insp.toggle(s); if (st.mx === 'pipe' || sdOn()) paintDiag(); drawAll();
          }
        }));
        const kd = e => onKey(j, e); c.el.addEventListener('keydown', kd); offs.push(() => c.el.removeEventListener('keydown', kd));
      });
    }
    function drawAll() { if (cv.length && cv[0].visible()) defs().forEach(d => d[2]()); }
    function onKey(j, e) {
      const dx = { ArrowRight: 1, ArrowLeft: -1 }[e.key] || 0, dy = { ArrowUp: 1, ArrowDown: -1 }[e.key] || 0, d = dx || dy;
      if (!d && e.key !== 'Enter') return;
      e.preventDefault(); const p = insp.pinned;
      if (sdOn() && j < 3) { st.fi = p && p.kind === 'zz' ? (p.i + d + SHOWN) % SHOWN : st.fi % SHOWN; save(); insp.pin({ kind: 'zz', id: 'zz' + st.fi, i: st.fi }); paintDiag(); }
      else if (st.part === 'A') {
        if (j === 0) { if (d) { stopWalk(); const z = curZ(), Rg = cv[0].map ? cv[0].map.R : 4; st.z = [z[0] + dx * Rg / 40, z[1] + dy * Rg / 40].map(q => Math.max(-Rg, Math.min(Rg, q))); save(); refresh(); } insp.pin({ kind: 'z', id: 'z' }); }
        else if (j === 1) pickDigit((st.i + d + NT) % NT);
        else if (j === 2) { stopWalk(); const k = Math.max(0, Math.min(FR, Math.round(st.t * FR) + d)); st.t = k / FR; st.z = null; sT.set(st.t, true); save(); refresh(); insp.pin({ kind: 'frame', id: 'c' + k, row: 'c', k }); }
        else { const have = A.BETAS.filter(b => models.has(b)), b = have[Math.max(0, Math.min(have.length - 1, have.indexOf(st.beta) + d))]; if (d && b !== st.beta && st.mx !== 'guess') setBeta(b); insp.pin({ kind: 'beta', id: 'b' + st.beta, b: st.beta }); }
      } else if (j < 2) { const ab = 'AB'[j], k = p && p.kind === 'mode' && p.ab === ab ? (p.k + d + 8) % 8 : 0; insp.pin({ kind: 'mode', id: ab + k, ab, k }); }
      else { const k = Math.max(0, Math.min(lastK(), curK() + d)); st.k = k >= lastK() ? null : k; runB.stop(); refresh(); insp.pin({ kind: 'at', id: 'at', k, what: j === 2 ? st.cv : 'modes' }); }
      drawAll();
    }

    /* ---------- drawing helpers ---------- */
    const line = (ctx, pts, color, w, dash) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); ctx.restore(); };
    const axes = (ctx, C, b) => line(ctx, [[b.l, b.t], [b.l, b.b], [b.r, b.b]], C.line, 1);
    const tw = (ctx, C, s, size, bold) => { ctx.font = `${bold ? 700 : 600} ${size}px ${C.font}`; return ctx.measureText(s).width; };
    const start = j => { const c = cv[j], f = c.fit(); f.ctx.clearRect(0, 0, f.w, f.h); return { c, ctx: f.ctx, w: f.w, h: f.h, C: PG.col() }; };
    const clsCol = (C, y) => [C.blue, C.orange, C.teal, C.purple, C.gold, C.rose, C.green, C.slate, C.ink, C.warn][y];
    const TOUCH = matchMedia('(pointer: coarse)').matches;
    const tile = document.createElement('canvas'); tile.width = tile.height = 8;
    // an 8 x 8 image: 0 = page color, 1 = ink
    function paintPix(cx, x, y, img, C) { const d = cx.createImageData(8, 8), a = PG.rgb(C.surface), b = PG.rgb(C.ink); for (let j = 0; j < 64; j++) { const p = Math.max(0, Math.min(1, img[j])); for (let q = 0; q < 3; q++) d.data[4 * j + q] = a[q] + (b[q] - a[q]) * p; d.data[4 * j + 3] = 255; } cx.putImageData(d, x, y); }
    // the size is set again each time: without that, Safari draws every digit of one frame with the pixels written last
    function digit(ctx, img, x, y, s, C, stroke, lw) { tile.width = tile.height = 8; paintPix(tile.getContext('2d'), 0, 0, img, C); ctx.save(); ctx.imageSmoothingEnabled = false; ctx.drawImage(tile, x, y, s, s); ctx.restore(); ctx.strokeStyle = stroke || C.line; ctx.lineWidth = lw || 1; ctx.strokeRect(x, y, s, s); }
    const lookCache = new Map(), look = img => { let k = 0; for (let j = 0; j < 64; j++) k = (k * 31 + Math.round(img[j] * 4096)) | 0; if (!lookCache.has(k)) { if (lookCache.size > 400) lookCache.clear(); lookCache.set(k, A.nearest(img)); } return lookCache.get(k); };

    /* ---------- Part A pictures ---------- */
    function rangeOf(ev) { const m = ev.codes.map(c => Math.max(Math.abs(c.mu[0]), Math.abs(c.mu[1]))).sort((a, b) => a - b), q = m[Math.floor(0.985 * m.length)]; return RANGES.find(r => r >= q * 1.02) || RANGES[RANGES.length - 1]; }
    function drawMap() {
      const { c, ctx, w, h, C } = start(0), m = model(), top = 40, Rg = Math.max(rangeOf(m.ev), 3), v = PG.view({ x0: -Rg, x1: Rg, y0: -Rg, y1: Rg }, w, h - top, { equal: true, pad: 4 }), act = insp.active();
      PG.text(ctx, `${w > 330 ? 'Codes of 200 held-out digits' : '200 held-out codes'}, β = ${m.beta}`, 9, 14, { C, size: 12.5, bold: true });
      PG.text(ctx, TOUCH ? (w > 345 ? 'each drawn at its mean μ · drag the cross or tap to decode' : 'at their means μ · drag the cross or tap') : w > 330 ? 'each drawn at its mean μ · drag anywhere to decode' : 'at their means μ · drag to decode', 9, 30, { C, size: 11.5, color: C.ink2 });
      const pt = w > 345 ? 'prior, 86% inside' : 'prior', px = w - 9 - tw(ctx, C, pt, 11); PG.text(ctx, pt, px, 14, { C, size: 11, color: C.ink2 }); line(ctx, [[px - 22, 14], [px - 4, 14]], C.ink2, 1.3, [5, 4]);
      ctx.save(); ctx.translate(0, top); ctx.beginPath(); ctx.rect(0, 0, w, h - top); ctx.clip();
      if (st.grid) {
        const NG = 15, key = [st.beta, st.s, m.ver, Rg, C.ink, C.surface].join('|');
        if (cache.key !== key) { const g = cache.g || (cache.g = document.createElement('canvas')); g.width = g.height = NG * 8; const gx = g.getContext('2d'); for (let r = 0; r < NG; r++) for (let q = 0; q < NG; q++) paintPix(gx, q * 8, r * 8, m.v.decode([-Rg + 2 * Rg * (q + 0.5) / NG, Rg - 2 * Rg * (r + 0.5) / NG]), C); cache.key = key; }
        ctx.save(); ctx.globalAlpha = 0.26; ctx.imageSmoothingEnabled = false; ctx.drawImage(cache.g, v.X(-Rg), v.Y(Rg), v.X(Rg) - v.X(-Rg), v.Y(-Rg) - v.Y(Rg)); ctx.restore();
      }
      line(ctx, [[v.X(-Rg), v.Y(0)], [v.X(Rg), v.Y(0)]], C.line, 1); line(ctx, [[v.X(0), v.Y(-Rg)], [v.X(0), v.Y(Rg)]], C.line, 1);
      const stp = Rg <= 4 ? 1 : Rg <= 8 ? 2 : Rg <= 17 ? 5 : 10; for (let q = -Math.floor(Rg / stp) * stp; q <= Rg; q += stp) if (q && Math.abs(q) < Rg * 0.97) PG.text(ctx, F(q, 0), v.X(q), h - top - 8, { C, size: 11, align: 'center', color: C.ink2, halo: true });
      ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.arc(v.X(0), v.Y(0), 2 * v.sx, 0, 7); ctx.stroke(); ctx.restore();
      const big = Math.max(11, Math.min(14, w / 30));
      m.ev.codes.forEach((q, i) => { if (i !== st.i) PG.text(ctx, String(A.yte[i]), v.X(q.mu[0]), v.Y(q.mu[1]), { C, size: big, bold: true, align: 'center', color: clsCol(C, A.yte[i]), halo: true }); });
      // the path from P to Q, the selected digit's Gaussian, and the cursor
      const p0 = code(st.P).mu, p1 = code(st.Q).mu, z = curZ(), s = code(st.i), col = clsCol(C, A.yte[st.i]);
      line(ctx, [[v.X(p0[0]), v.Y(p0[1])], [v.X(p1[0]), v.Y(p1[1])]], C.surface, 5); line(ctx, [[v.X(p0[0]), v.Y(p0[1])], [v.X(p1[0]), v.Y(p1[1])]], C.ink, 1.8, [7, 4]);
      [1, 2].forEach(k => { PG.ellipse(ctx, v, s.mu, [[s.sd[0] ** 2, 0], [0, s.sd[1] ** 2]], k); ctx.fillStyle = PG.rgba(col, k === 1 ? 0.28 : 0.13); ctx.fill(); ctx.save(); if (k === 2) ctx.setLineDash([4, 3]); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke(); ctx.restore(); });
      ctx.beginPath(); ctx.arc(v.X(s.mu[0]), v.Y(s.mu[1]), big * 0.78, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.stroke(); PG.text(ctx, String(A.yte[st.i]), v.X(s.mu[0]), v.Y(s.mu[1]) + 0.5, { C, size: big, bold: true, align: 'center', color: col });
      [['P', p0], ['Q', p1]].forEach(([n, q]) => { const x = v.X(q[0]), y = v.Y(q[1]) + (n === 'P' ? -1 : 1) * 15 * (p0[1] >= p1[1] ? 1 : -1); PG.abBadge(ctx, n, Math.max(1, Math.min(w - 19, x - 9)), Math.max(10, Math.min(h - top - 10, y)), C.slate, '', { C, r: 9 }); });
      const zx = v.X(z[0]), zy = v.Y(z[1]); ctx.save(); [[C.surface, 5], [C.ink, 2.2]].forEach(([k, l]) => { ctx.strokeStyle = k; ctx.lineWidth = l; ctx.beginPath(); ctx.arc(zx, zy, 8, 0, 7); ctx.moveTo(zx - 14, zy); ctx.lineTo(zx - 4, zy); ctx.moveTo(zx + 4, zy); ctx.lineTo(zx + 14, zy); ctx.moveTo(zx, zy - 14); ctx.lineTo(zx, zy - 4); ctx.moveTo(zx, zy + 4); ctx.lineTo(zx, zy + 14); ctx.stroke(); }); ctx.restore();
      if (act && act.kind === 'digit' && act.i !== st.i) { const q = code(act.i).mu; ctx.beginPath(); ctx.arc(v.X(q[0]), v.Y(q[1]), big * 0.8, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); }
      ctx.restore();
      c.map = { v, top, R: Rg };
      c.el.setAttribute('aria-label', `Map of the two-number codes of 200 held-out digits at beta ${m.beta}, epoch ${m.v.ep}. The cursor is at z = ${vec(z)}, where the decoder draws something closest to ${an(look(m.v.decode(z)).y)}. Arrow keys move the cursor, Enter explains it.`);
    }
    function drawDec() {
      const { c, ctx, w, h, C } = start(1), m = model(), z = curZ(), img = m.v.decode(z), nn = look(img), act = insp.active(), s = code(st.i), x = A.Xte[st.i];
      PG.text(ctx, 'The decoder draws the cursor', 9, 14, { C, size: 12.5, bold: true });
      PG.text(ctx, `z = ${vec(z)} · closest: ${an(nn.y)}`, 9, 31, { C, size: 11.5, color: C.ink2 });
      const low = Math.max(118, h * 0.36), S = Math.min(w - 24, h - low - 54), sx = (w - S) / 2, y1 = 44 + S + 10;
      digit(ctx, img, sx, 42, S, C, act && act.kind === 'z' ? C.ink : C.line, act && act.kind === 'z' ? 2.4 : 1);
      line(ctx, [[9, y1], [w - 9, y1]], C.line, 1);
      const col = clsCol(C, A.yte[st.i]), S2 = Math.min((w - 60) / 2, h - y1 - 58), ty = y1 + 36, xa = w / 2 - 17 - S2, xb = w / 2 + 17;
      PG.text(ctx, w > 236 ? `Selected: ${an(A.yte[st.i])}` : `Digit ${A.yte[st.i]}`, 9, y1 + 14, { C, size: 12.5, bold: true, color: col }); PG.text(ctx, `error ${fx(s.rec, 1)} · KL ${fx(s.kl)}`, w - 9, y1 + 14, { C, size: 11.5, align: 'right', color: C.ink2 });
      const on = act && act.kind === 'digit' && act.i === st.i;
      digit(ctx, x, xa, ty - 8, S2, C, on ? col : C.line, on ? 2.4 : 1); digit(ctx, m.v.decode(s.mu), xb, ty - 8, S2, C, on ? col : C.line, on ? 2.4 : 1);
      PG.arrow(ctx, w / 2 - 11, ty - 8 + S2 / 2, w / 2 + 11, ty - 8 + S2 / 2, { color: C.ink2, lw: 2, head: 6 });
      PG.text(ctx, 'input x', xa + S2 / 2, ty + S2 + 4, { C, size: 11, align: 'center', color: C.ink2 }); PG.text(ctx, 'rebuilt from μ', xb + S2 / 2, ty + S2 + 4, { C, size: 11, align: 'center', color: C.ink2 });
      c.map = { split: y1 };
      c.el.setAttribute('aria-label', `Top: the decoder's image at the cursor, closest to ${an(nn.y)}. Bottom: the selected held-out digit, ${an(A.yte[st.i])}, and its reconstruction; error ${F(s.rec, 1)} nats, KL ${F(s.kl, 2)} nats. Arrow keys choose another digit.`);
    }
    function frames() {
      const m = model(), key = [st.beta, st.s, m.ver, st.P, st.Q].join('|');
      if (cache.fk !== key) { cache.fk = key; cache.f = { c: [], p: [] }; for (let k = 0; k <= FR; k++) { const t = k / FR, a = m.v.decode(pathZ(t)), b = A.lerp(A.Xte[st.P], A.Xte[st.Q], t); cache.f.c.push({ img: a, nn: A.nearest(a) }); cache.f.p.push({ img: b, nn: A.nearest(b) }); } }
      return cache.f;
    }
    function drawStrip() {
      const { c, ctx, w, h, C } = start(2), f = frames(), act = insp.active(), l = 9, gap = 4, top = 26, rowH = (h - top - 4) / 2, S = Math.max(8, Math.min((w - l - 9 - gap * FR) / (FR + 1), rowH - 36)), rows = [], dx = Math.min(S + 14, (w - l - 9 - S) / FR);
      PG.text(ctx, 'Walk from P to Q', 9, 13, { C, size: 12.5, bold: true }); if (w > 300) PG.text(ctx, 'below: closest real digit', w - 9, 13, { C, size: 11, align: 'right', color: C.ink2 });
      [['c', 'Move the code, decode each stop', C.gold], ['p', 'Mix the pixels of the two images', C.slate]].forEach(([id, name, col], r) => {
        const y = top + r * rowH + 18; PG.text(ctx, name, 9, y - 10, { C, size: 11.5, bold: true, color: col });
        f[id].forEach((q, k) => {
          const x = l + k * dx, on = act && act.kind === 'frame' && act.row === id && act.k === k, now = !st.z && Math.round(st.t * FR) === k;
          digit(ctx, q.img, x, y, S, C, on || now ? C.ink : C.line, on ? 2.8 : now ? 2 : 1); PG.text(ctx, String(q.nn.y), x + S / 2, y + S + 8, { C, size: 11, bold: true, align: 'center', color: clsCol(C, q.nn.y) }); rows.push({ x, y, S, row: id, k });
        });
      });
      c.map = { rows };
      c.el.setAttribute('aria-label', `Nine pictures on the way from P, ${an(A.yte[st.P])}, to Q, ${an(A.yte[st.Q])}. Top row, moving the code: closest real digits ${f.c.map(q => q.nn.y).join(' ')}. Bottom row, mixing the pixels: ${f.p.map(q => q.nn.y).join(' ')}. Arrow keys move along the path.`);
    }
    function drawTrade() {
      const { c, ctx, w, h, C } = start(3), b = { l: 32, r: w - 10, t: 30, b: h - 26 }, xm = 7, y0 = 19.5, y1 = 28.5, X = q => b.l + (b.r - b.l) * Math.min(1, q / xm), Y = r => b.b - (b.b - b.t) * (Math.max(y0, Math.min(y1, r)) - y0) / (y1 - y0), act = insp.active(), pts = [];
      PG.text(ctx, w > 270 ? 'Rebuild error against KL, for each β' : 'Error against KL, for each β', 9, 13, { C, size: 12.5, bold: true });
      axes(ctx, C, b); [20, 24, 28].forEach(v => PG.text(ctx, String(v), b.l - 5, Y(v), { C, size: 11, align: 'right', color: C.ink2 })); [0, 2, 4, 6].forEach(v => X(v) < b.r - 38 && PG.text(ctx, String(v), X(v), b.b + 11, { C, size: 11, align: 'center', color: C.ink2 })); PG.text(ctx, 'KL →', b.r, b.b + 11, { C, size: 11, align: 'right', color: C.ink2 });
      line(ctx, [[b.l, Y(A.REC_MEAN)], [b.r, Y(A.REC_MEAN)]], C.ink2, 1.2, [5, 4]); PG.text(ctx, 'one average image for all', b.r, Y(A.REC_MEAN) + 10, { C, size: 11, align: 'right', color: C.ink2, halo: true });
      const cur = model(), hid = st.mx === 'guess', path = cur.hist.filter(q => q.rec < y1); if (path.length > 1) line(ctx, path.map(q => [X(q.kl), Y(q.rec)]), PG.rgba(C.gold, 0.75), 1.6);
      const dash = act && act.kind === 'beta' ? models.get(act.b) : null; if (dash && dash.beta < 60) { const e = dash.ev, k = e.rec + dash.beta * e.kl, p = []; for (let q = 0; q <= xm; q += 0.05) { const r = k - dash.beta * q; if (r > y0 && r < y1) p.push([X(q), Y(r)]); } if (p.length) line(ctx, p, C.ink2, 1.2, [2, 3]); }
      const labs = [];
      A.BETAS.forEach(bv => { const m = models.get(bv); if (!m || (m !== cur && (hid || m.v.ep < OPEN))) return; const e = m.ev, x = X(e.kl), y = Y(e.rec), me = m === cur; pts.push({ b: bv, x, y, me }); });
      const low = pts.filter(p => p.b >= 3 && !p.me);   // collapsed models share one place: one label for all
      pts.forEach(p => {
        const e = models.get(p.b).ev; PG.marker(ctx, p.x, p.y, p.me ? 6 : 4.4, p.me ? 1 : 0, p.me ? C.gold : C.surface, p.me ? C.ink : C.gold, p.me ? 2 : 2);
        const off = e.kl > xm, grp = low.includes(p), txt = grp ? (p !== low[0] ? '' : low.length > 1 ? 'β ≥ 3' : String(p.b)) : String(p.b), flat = p.me && e.rec > 26.4; if (!txt) return;
        const wd = tw(ctx, C, off ? `${txt} (KL ${F(e.kl, 0)}) →` : txt, 11, p.me), bx = off ? b.r - wd : Math.max(b.l + 3, Math.min(w - 4 - wd, p.x - (flat ? -10 : grp ? -7 : wd / 2))); let by = p.y - (off ? 27 : flat ? 0 : p.me ? 14 : 13);
        if (off) { PG.text(ctx, `${txt} (KL ${F(e.kl, 0)}) →`, bx, by, { C, size: 11, bold: p.me, color: p.me ? C.ink : C.ink2, halo: true }); labs.push({ x: bx, y: by, w: wd }); return; }
        while (labs.some(q => Math.abs(q.y - by) < 11 && bx < q.x + q.w && q.x < bx + wd)) by -= 11;
        labs.push({ x: bx, y: by, w: wd }); PG.text(ctx, txt, bx, by, { C, size: 11, bold: p.me, color: p.me ? C.ink : C.ink2, halo: true });
      });
      c.map = { pts };
      c.el.setAttribute('aria-label', `Rebuild error against KL on held-out digits. ${pts.map(p => { const e = models.get(p.b).ev; return `Beta ${p.b}: error ${F(e.rec, 1)}, KL ${F(e.kl, 2)}`; }).join('. ')}. Arrow keys switch between the trained models.`);
    }

    /* ---------- Showdown: a VAE and two GANs on the same ring ---------- */
    const SHOWN = 400, sdS = (w, k) => (w === 'V' ? V : R[w]).snaps[k == null ? curK() : k], sdX = (w, i) => { const xy = sdS(w).xy; return [xy[2 * i], xy[2 * i + 1]]; };
    const nearC = x => { let k = 0, b = Infinity; A.CENTERS.forEach((q, i) => { const d = Math.hypot(q[0] - x[0], q[1] - x[1]); if (d < b) { b = d; k = i; } }); return { k, d: b, ok: b < A.COVER_SD * A.SD }; };
    const setName = w => (w === 'V' ? `noise s = ${st.vs}` : presetOf(cfg(w)) === 'own' ? 'your own setting' : A.PRESETS[presetOf(cfg(w))].name.replace(', minimax loss', ', minimax'));
    function sdPlane(j, w0) {
      const { c, ctx, w, h, C } = start(j), s = sdS(w0), [cn, shp, , nm] = SDN[w0], col = C[cn], top = 44, v = PG.view(BOX, w, h - top, { equal: true, pad: 0 }), act = insp.active(), dim = act && act.kind === 'who' && act.w !== w0;
      PG.marker(ctx, 15, 15, 6, shp, col, C.surface, 1); PG.text(ctx, nm, 27, 15, { C, size: 13, bold: true }); PG.text(ctx, `${s.covered} of 8 · ${pct(s.near)} near`, w - 8, 15, { C, size: 12, align: 'right', bold: true });
      PG.text(ctx, setName(w0), 9, 34, { C, size: 11.5, color: C.ink2 }); PG.text(ctx, `step ${int(s.it)}`, w - 8, 34, { C, size: 11.5, align: 'right', color: C.ink2 });
      ctx.save(); ctx.translate(0, top); ctx.beginPath(); ctx.rect(0, 0, w, h - top); ctx.clip(); if (dim) ctx.globalAlpha = 0.45;
      A.CENTERS.forEach((q, k) => { const on = s.cover.on[k]; ctx.beginPath(); ctx.arc(v.X(q[0]), v.Y(q[1]), A.COVER_SD * A.SD * v.sx, 0, 7); ctx.fillStyle = PG.rgba(C.teal, on ? 0.2 : 0.07); ctx.fill(); ctx.save(); if (!on) ctx.setLineDash([3, 3]); ctx.strokeStyle = on ? C.teal : C.ink2; ctx.lineWidth = on ? 2 : 1.3; ctx.stroke(); ctx.restore(); });
      for (let i = 0; i < SHOWN; i++) { const x = sdX(w0, i), ok = nearC(x).ok; PG.marker(ctx, v.X(x[0]), v.Y(x[1]), ok ? 2.7 : 2.9, shp, ok ? col : C.surface, ok ? C.surface : col, ok ? 0.6 : 1.2); }
      A.CENTERS.forEach((q, k) => { const ir = 1.5 - 0.24 - 13 / v.sx, on = s.cover.on[k]; PG.text(ctx, pct(s.cover.counts[k] / s.cover.n), v.X(q[0] / 1.5 * ir), v.Y(q[1] / 1.5 * ir), { C, size: 11.5, bold: on, align: 'center', color: on ? C.ink : C.ink2, halo: true }); });
      if (act && act.kind === 'zz') { const x = sdX(w0, act.i); PG.marker(ctx, v.X(x[0]), v.Y(x[1]), 7.5, shp, col, C.ink, 2.4); }
      ctx.restore();      c.map = { v, top, w: w0 };
      c.el.setAttribute('aria-label', `${nm} at step ${s.it}: covers ${s.covered} of 8 clusters; ${pct(s.near)} of 1,000 samples lie near a cluster. Shares clockwise from the right: ${[0, 7, 6, 5, 4, 3, 2, 1].map(k => pct(s.cover.counts[k] / s.cover.n)).join(', ')}. Arrow keys step through the noise vectors.`);
    }
    function sdCurve() {
      const { c, ctx, w, h, C } = start(3), near = st.sy === 'near', b = { l: near ? 38 : 26, r: w - 12, t: 50, b: h - 24 }, n = tMax(), top = near ? 1 : 8.4, X = q => b.l + (b.r - b.l) * q / n, Y = v => b.b - (b.b - b.t) * v / top, act = insp.active(), val = s => (near ? s.near : s.covered);
      PG.text(ctx, near ? 'Samples near a cluster' : 'Clusters covered, of 8', 9, 14, { C, size: 12.5, bold: true }); let lx = 9; WHO.forEach(q => { PG.marker(ctx, lx + 5, 34, 4.6, SDN[q][1], C[SDN[q][0]], C.surface, 1); PG.text(ctx, SDN[q][3], lx + 14, 34, { C, size: 11 }); lx += 30 + tw(ctx, C, SDN[q][3], 11); });
      axes(ctx, C, b); (near ? [0, 0.5, 1] : [0, 4, 8]).forEach(v => { PG.text(ctx, near ? pct(v) : String(v), b.l - 5, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); if (v) line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], C.line, 1); }); xAxis(ctx, C, b, n, X);
      WHO.forEach((q, i) => { const S = (q === 'V' ? V : R[q]).snaps, o = near ? 0 : (i - 1) * 2, col = C[SDN[q][0]], e = sdS(q), p = []; S.forEach((s, m) => { if (m && !near) p.push([X(s.it), Y(val(S[m - 1])) + o]); p.push([X(s.it), Y(val(s)) + o]); }); ctx.globalAlpha = act && act.kind === 'who' && act.w !== q ? 0.3 : 1; line(ctx, p, col, 2.2, SDN[q][2]); PG.marker(ctx, X(e.it), Y(val(e)) + o, 5.2, SDN[q][1], col, C.surface, 1.4); ctx.globalAlpha = 1; });
      cursorB(ctx, C, b, X); c.map = { b, n, what: 'sd' };
      c.el.setAttribute('aria-label', `${near ? 'Share of samples near a cluster' : 'Clusters covered'} over training. At step ${sdS('V').it}: ${WHO.map(q => `${SDN[q][3]} ${near ? pct(sdS(q).near) : sdS(q).covered + ' of 8'}`).join(', ')}. Arrow keys show another step.`);
    }
    // the same comparison from five starts: one short slice at a time, only the final counts are kept
    const NREP = 5; let repC = null, repT = 0;
    const repKey = () => JSON.stringify([st.sb, st.vs, st.a, st.b]), reps = () => (repC && repC.key === repKey() ? repC : (repC = { key: repKey(), list: [], cur: null })), endK = A.STEPS / A.EVERY;
    const ready = () => live().every(r => r.snaps.length > endK);
    function stopReps() { clearTimeout(repT); repT = 0; }
    function startReps() {
      if (repT) { stopReps(); paintDiag(); return; } if (!ready() || job) return; const C = reps(), last = s => ({ cov: s.covered, near: s.near });
      if (!C.list.length) C.list.push({ V: last(V.snaps[endK]), A: last(R.A.snaps[endK]), B: last(R.B.snaps[endK]) });
      const go = () => {
        if (dead || !sdOn() || repC !== C) { repT = 0; return; }
        if (!C.cur) { const seed = (st.sb - 1 + C.list.length) % 99 + 1; C.cur = [A.ringVae({ seed, s: st.vs }), A.ganRun(Object.assign({ seed }, st.a)), A.ganRun(Object.assign({ seed }, st.b))]; }
        const t0 = performance.now(); let r; while ((r = C.cur.find(q => q.it < A.STEPS)) && performance.now() - t0 < 24) r.advance(5);
        if (!r) { const e = C.cur.map(q => last(q.snaps[endK])); C.list.push({ V: e[0], A: e[1], B: e[2] }); C.cur = null; }
        repT = C.list.length < NREP ? setTimeout(go, 4) : 0; if (!C.cur) { insp.refresh(); paintDiag(); }
      };
      repT = setTimeout(go, 4); paintDiag();
    }
    function sdTable() {
      const keep = document.activeElement && diag.contains(document.activeElement) ? document.activeElement.dataset : null, kk = keep && (keep.k || keep.act), C = reps(), full = C.list.length >= NREP, k = curK();
      const mean = (w, f) => C.list.reduce((s, q) => s + q[w][f], 0) / C.list.length, mx = f => Math.max(...WHO.map(f)), cov = w => sdS(w).covered, nr = w => sdS(w).near, td = (s, on, c) => `<td class="${[on && 'best', c].filter(Boolean).join(' ')}">${s}</td>`, SH = ['<circle cx="8" cy="8" r="6.5"/>', '<rect x="2" y="2" width="12" height="12"/>', '<path d="M8 1 L15 14 H1Z"/>'];
      const row = w => { const cn = sdS(w).cover.counts; return `<tr><th scope="row"><button type="button" class="vg-m" data-act="who" data-k="${w}" aria-pressed="${!!(insp.pinned && insp.pinned.kind === 'who' && insp.pinned.w === w)}"><svg viewBox="0 0 16 16" aria-hidden="true" style="fill:${C0(SDN[w][0])}">${SH[SDN[w][1]]}</svg>${SDN[w][3]}</button></th>`
        + td(`${cov(w)} of 8`, k && cov(w) === mx(cov)) + td(pct(nr(w)), k && nr(w) === mx(nr)) + td(`${pct(Math.min(...cn) / 1000)} to ${pct(Math.max(...cn) / 1000)}`, false, 'hs') + td(w === 'V' ? 'yes' : 'no', false, 'hs') + td(full ? `${F(mean(w, 'cov'), 1)}, ${pct(mean(w, 'near'))}` : C.list.length ? '…' : '–') + '</tr>'; };
      const less = nr('V') < Math.min(nr('A'), nr('B')), g = ['A', 'B'].filter(w => cov(w) < cov('V')), say = !k ? 'All three start from random weights and have learned nothing yet.' : `Between the clusters lie ${pct(1 - nr('V'))} of the VAE’s samples, ${pct(1 - nr('A'))} of GAN A’s and ${pct(1 - nr('B'))} of GAN B’s. ${less ? 'The VAE blurs: where the codes of two clusters overlap, its best answer is a place between them. ' : ''}${g.length ? `GAN ${g.join(' and GAN ')} left out clusters that the VAE covers. The loss of a GAN never asks for all of them.` : 'Here no GAN covers less than the VAE. That depends on the setting and the start.'}`;
      const html = `<table class="vg-t"><thead><tr><th scope="col">Step ${int(k * A.EVERY)}</th><th scope="col">Clusters covered</th><th scope="col">Samples near one</th><th scope="col" class="hs">Smallest to largest cluster</th><th scope="col" class="hs">Can encode a point</th><th scope="col">Mean of ${NREP} starts</th></tr></thead><tbody>${WHO.map(row).join('')}</tbody></table>`
        + `<div class="vg-say"><button type="button" class="btn" data-act="reps"${full || !ready() || job ? ' disabled' : ''}>${full ? `${NREP} starts done` : repT ? `Stop (${C.list.length} of ${NREP})` : `Repeat from ${NREP} starts`}</button><p class="pg-note">${say} Green: the best of the three. In the pictures, a solid mark is near a cluster and a hollow one lies between clusters.</p></div>`;
      if (diag._h !== html) { diag._h = html; diag.innerHTML = html; if (kk) { const b = diag.querySelector(`[data-k="${kk}"],[data-act="${kk}"]`); if (b) b.focus({ preventScroll: true }); } }
    }
    function sdPick(j, p) {
      const m = cv[j] && cv[j].map; if (!m) return null;
      if (j === 3) return p.x < m.b.l - 4 || p.x > m.b.r + 4 || p.y < m.b.t ? null : { kind: 'at', id: 'atsd', what: 'sd', k: Math.max(0, Math.min(lastK(), Math.round((p.x - m.b.l) / (m.b.r - m.b.l) * m.n / A.EVERY))) };
      let best = null, bd = TOUCH ? 16 : 8; for (let i = 0; i < SHOWN; i++) { const x = sdX(m.w, i), d = Math.hypot(m.v.X(x[0]) - p.x, m.v.Y(x[1]) + m.top - p.y); if (d < bd) { bd = d; best = i; } } return best == null ? null : { kind: 'zz', id: 'zz' + best, i: best };
    }
    const sdIdle = () => ({ kicker: 'Showdown · one ring, three models', title: 'Cover everything, or draw cleanly?', color: C0('gold'),
      body: 'All three turn the same two random numbers z into a point. They learn from the same 800 points with networks of the same size. The <b>VAE</b> must be able to rebuild every real point, so it cannot ignore a cluster. The <b>GANs</b> only have to fool a discriminator, and a few perfect clusters can do that.',
      tex: ['\\text{VAE:}\\ \\ \\frac{\\|x - \\hat x\\|^2}{2s^2} + \\mathrm{KL}', '\\text{GAN:}\\ \\ L_G = -\\log D(G(z))'], rows: WHO.map(w => [`${SDN[w][3]}: covered, near`, `${sdS(w).covered} of 8, ${pct(sdS(w).near)}`]), foot: 'Click a sample: the same z lights up in all three planes. <b>Covered</b>: at least 2% of 1,000 samples lie within 0.24 of the center. <b>Near</b>: within 0.24 of any center.' });
    function sdCard(s) {
      if (s.kind === 'zz') {
        const z = A.ZBANK[s.i], xs = WHO.map(w => sdX(w, s.i)), ns = xs.map(nearC), e = A.XNOISE[s.i], m = [0, 1].map(q => xs[0][q] - V.s * e[q]);
        return { kicker: `Noise vector ${s.i + 1} of 1,000`, title: 'One z, three answers', color: C0(ns[0].ok ? 'teal' : 'gold'), body: `Each model has its own map from noise to points, so the same z can land in different clusters. ${ns[0].ok ? 'The VAE put it near a cluster.' : `The VAE put it between clusters, ${F(ns[0].d, 2)} from the nearest center.`}`,
          tex: ['x_\\text{VAE} = \\text{decoder}(z) + s\\,\\xi', `= ${PG.tex.vec(m, 2)} + ${V.s}\\cdot${PG.tex.vec(e, 2)} = ${PG.tex.vec(xs[0], 2)}`], rows: [['noise z', vec(z)]].concat(WHO.map((w, i) => [SDN[w][3], `${vec(xs[i])}, ${ns[i].ok ? 'cluster ' + (ns[i].k + 1) : 'between'}`])), foot: 'Clusters are numbered counterclockwise from the right. A GAN adds no noise at the end: x = G(z).' };
      }
      if (s.kind === 'at') { const k = Math.min(lastK(), s.k); return { kicker: `Step ${int(k * A.EVERY)}`, title: 'The three models at this step', color: C0('slate'), body: 'Click to show this step on the planes. The steps are counted alike, but they do not cost alike: a GAN also trains its discriminator.', rows: WHO.map(w => [`${SDN[w][3]}: covered, near`, `${sdS(w, k).covered} of 8, ${pct(sdS(w, k).near)}`]) }; }
      if (s.kind === 'who') {
        const w = s.w, q = sdS(w), L5 = reps().list, r5 = L5.length > 1 ? [[`covered from ${L5.length} starts`, L5.map(o => o[w].cov).join(' ')]] : [];
        if (w === 'V') return { kicker: 'Variational autoencoder', title: 'It must account for every point', color: C0('gold'), body: 'The encoder turns a real point into a small Gaussian cloud, and the decoder rebuilds the point from a draw. A cluster that the decoder cannot draw would make the rebuild error huge, so it rarely forgets one. The price: the prior is one connected cloud with no gaps, and the codes between two clusters also have to be drawn.', tex: '\\text{loss} = \\frac{\\|x - \\hat x\\|^2}{2s^2} + \\mathrm{KL}\\bigl(q(z|x)\\,\\|\\,\\mathcal N(0, I)\\bigr)', rows: (isFinite(q.rec) ? [['rebuild error', F(q.rec, 2)], ['KL', `${F(q.kl, 2)} nats`]] : []).concat([['smallest cluster', pct(Math.min(...q.cover.counts) / 1000)]], r5), foot: 'Both costs are averages over the 25 steps before.' };
        const c = cfg(w); return { kicker: `Generative adversarial network ${w}`, title: 'It must fool a discriminator', color: C0(SDN[w][0]), body: 'The generator never sees the data. It is pushed to wherever D says “real”. That keeps samples away from the empty space, but nothing in the loss counts clusters, so some can be left out.', tex: `L_G = ${LOSSF[c.loss]}`, rows: [['setting', setName(w)], ['learning rates G / D', `${lrT(c.lrG)} / ${lrT(c.lrD)}`], ['D steps per G step', c.kD], ['smallest cluster', pct(Math.min(...q.cover.counts) / 1000)]].concat(r5), foot: 'Part B looks inside this game: the discriminator’s surface and both losses.' };
      }
      return null;
    }

    /* ---------- Part B pictures ---------- */
    const RC = { A: ['blue', []], B: ['purple', [7, 4]] };
    function drawPlane(j, ab) {
      const { c, ctx, w, h, C } = start(j), s = snap(ab), run = R[ab], col = C[RC[ab][0]], top = 44, v = PG.view(BOX, w, h - top, { equal: true, pad: 0 }), act = insp.active();
      const pk = presetOf(cfg(ab));
      PG.abBadge(ctx, ab, 8, 15, col, `covers ${s.covered} of 8 clusters`, { C, size: 13 }); PG.text(ctx, w > 300 ? `${pk === 'own' ? 'Your own setting' : A.PRESETS[pk].name}` : `${pct(s.near)} near a cluster`, 9, 34, { C, size: 11.5, color: C.ink2 }); PG.text(ctx, `step ${int(s.it)}`, w - 8, 15, { C, size: 11.5, align: 'right', color: C.ink2 });
      ctx.save(); ctx.translate(0, top); ctx.beginPath(); ctx.rect(0, 0, w, h - top); ctx.clip();
      const step = coarse ? 14 : 8, W = Math.ceil(v.w / step) + 1, H = Math.ceil(v.h / step) + 1, key = [run.cfg.seed, s.it, W, H, run.kD, run.cfg.loss, run.cfg.lrG, run.cfg.lrD, C.teal].join('|'), hc = cache[ab] || (cache[ab] = {});
      if (hc.key !== key) {
        hc.key = key; hc.g = new Float64Array(W * H); for (let r = 0; r < H; r++) for (let q = 0; q < W; q++) hc.g[r * W + q] = run.see.D.forward([v.ix(q * step), v.iy(r * step)])[0];
        const o = hc.c || (hc.c = document.createElement('canvas')); o.width = W; o.height = H; const ox = o.getContext('2d'), im = ox.createImageData(W, H), gt = PG.rgb(C.teal), gr = PG.rgb(C.orange);
        hc.g.forEach((a, i) => { const d = A.sigmoid(a), k = d > 0.5 ? gt : gr; im.data.set([k[0], k[1], k[2], Math.round(105 * Math.min(1, 2 * Math.abs(d - 0.5)))], 4 * i); }); ox.putImageData(im, 0, 0);
      }
      ctx.imageSmoothingEnabled = true; ctx.drawImage(hc.c, 0, 0, W, H, -step / 2, -step / 2, W * step, H * step);
      let n = 0; ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.2; ctx.save(); ctx.setLineDash([4, 3]); PG.contour(ctx, v, () => hc.g[n++], 0, { step }); ctx.restore();
      ctx.strokeStyle = C.ink; ctx.globalAlpha = 0.55; ctx.lineWidth = 0.9; for (let i = 0; i < 240; i++) { const x = A.RING[i]; ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 1.9, 0, 7); ctx.stroke(); } ctx.globalAlpha = 1;
      ctx.fillStyle = col; ctx.strokeStyle = C.surface; ctx.lineWidth = 0.7; for (let i = 0; i < 400; i++) { const x = run.samples[i]; ctx.beginPath(); if (ab === 'A') ctx.arc(v.X(x[0]), v.Y(x[1]), 2.7, 0, 7); else ctx.rect(v.X(x[0]) - 2.4, v.Y(x[1]) - 2.4, 4.8, 4.8); ctx.fill(); ctx.stroke(); }
      const rr = A.COVER_SD * A.SD * v.sx;
      A.CENTERS.forEach((q, k) => {
        const on = s.cover.on[k], x = v.X(q[0]), y = v.Y(q[1]), hot = act && act.kind === 'mode' && act.ab === ab && act.k === k; ctx.save(); if (!on) ctx.setLineDash([3, 3]); ctx.strokeStyle = on ? col : C.ink2; ctx.lineWidth = hot ? 3.4 : on ? 2.2 : 1.3; ctx.beginPath(); ctx.arc(x, y, rr, 0, 7); ctx.stroke(); ctx.restore();
        const ir = 1.5 - 0.24 - 13 / v.sx; PG.text(ctx, pct(s.cover.counts[k] / s.cover.n), v.X(q[0] / 1.5 * ir), v.Y(q[1] / 1.5 * ir), { C, size: 11.5, bold: on, align: 'center', color: on ? C.ink : C.ink2, halo: true });
      });
      if (act && act.kind === 'fake' && act.ab === ab) { const x = run.samples[act.i], e = run.see.genGrad(x), g = Math.hypot(e.grad[0], e.grad[1]) || 1e-9, len = 0.75 * g / (g + 0.6); PG.arrow(ctx, v.X(x[0]), v.Y(x[1]), v.X(x[0] - e.grad[0] / g * len), v.Y(x[1] - e.grad[1] / g * len), { color: C.ink, lw: 2.4, head: 8 }); ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 5.5, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); }
      if (act && act.kind === 'place' && act.ab === ab) { const x = v.X(act.x[0]), y = v.Y(act.x[1]); line(ctx, [[x - 7, y], [x + 7, y]], C.ink, 2); line(ctx, [[x, y - 7], [x, y + 7]], C.ink, 2); }
      ctx.restore();
      if (w > 300) { PG.text(ctx, 'D: ', w - 122, 34, { C, size: 11, color: C.ink2 }); [['real', C.teal, 106], ['fake', C.orange, 56]].forEach(([t, k, x]) => { ctx.fillStyle = PG.rgba(k, 0.45); ctx.fillRect(w - x, 29, 12, 10); ctx.strokeStyle = k; ctx.lineWidth = 1; ctx.strokeRect(w - x, 29, 12, 10); PG.text(ctx, t, w - x + 16, 34, { C, size: 11, color: C.ink2 }); }); }
      c.map = { v, top };
      c.el.setAttribute('aria-label', `Run ${ab} at step ${s.it}: covers ${s.covered} of 8 clusters; ${pct(s.near)} of 1,000 samples lie near a cluster. Shares clockwise from the right: ${[0, 7, 6, 5, 4, 3, 2, 1].map(k => pct(s.cover.counts[k] / s.cover.n)).join(', ')}. Arrow keys step through the clusters.`);
    }
    const xAxis = (ctx, C, b, n, X) => { const stp = [100, 250, 500, 1000, 2000].find(q => n / q <= Math.max(2, (b.r - b.l) / 62)) || 2000; for (let q = 0; q <= n; q += stp) PG.text(ctx, int(q), Math.min(X(q), b.r - 12), b.b + 11, { C, size: 11, align: 'center', color: C.ink2 }); };
    const tMax = () => Math.max(500, Math.min(A.CAP, Math.max(st.goal, R.A.it, R.B.it)));
    function drawCurves() {
      const { c, ctx, w, h, C } = start(2), out = st.cv === 'out', b = { l: 34, r: w - 10, t: 46, b: h - 24 }, n = tMax(), X = q => b.l + (b.r - b.l) * q / n, act = insp.active(), ks = out ? ['dReal', 'dFake'] : ['lossD', 'lossG'];
      const all = ['A', 'B'].flatMap(ab => R[ab].snaps.slice(1).flatMap(s => ks.map(k => s[k]))).sort((p, q) => p - q), lo = out ? 0 : Math.min(0, Math.floor(all[Math.floor(0.01 * all.length)] || 0)), hi = out ? 1 : Math.max(2, Math.ceil(all[Math.floor(0.985 * all.length)] || 2)), Y = v => b.b - (b.b - b.t) * (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo);
      PG.text(ctx, out ? 'What D says' : 'Both losses', 9, 14, { C, size: 12.5, bold: true });
      let lx = 9; [[out ? 'on real' : 'D loss', []], [out ? 'on fake' : 'G loss', [2, 3]]].forEach(([t, d]) => { line(ctx, [[lx, 33], [lx + 20, 33]], C.ink2, 2.2, d); PG.text(ctx, t, lx + 25, 33, { C, size: 11, color: C.ink2 }); lx += 38 + tw(ctx, C, t, 11); }); ['A', 'B'].forEach(ab => { PG.abBadge(ctx, ab, lx, 33, C[RC[ab][0]], '', { C, r: 7 }); PG.marker(ctx, lx + 21, 33, 3.6, ab === 'A' ? 0 : 1, C[RC[ab][0]], C.surface, 1); lx += 33; });
      axes(ctx, C, b); (out ? [0, 0.5, 1] : [lo, (lo + hi) / 2, hi]).forEach(v => PG.text(ctx, F(v, out || v % 1 ? 1 : 0), b.l - 5, Y(v), { C, size: 11, align: 'right', color: C.ink2 })); xAxis(ctx, C, b, n, X);
      const ref = out ? 0.5 : Math.log(4); line(ctx, [[b.l, Y(ref)], [b.r, Y(ref)]], C.ink2, 1.2, [6, 4]);
      ['A', 'B'].forEach(ab => { const sn = R[ab].snaps.slice(R[ab].snaps.length > 1 ? 1 : 0); ks.forEach((k, i) => line(ctx, sn.map(s => [X(s.it), Y(s[k])]), PG.rgba(C[RC[ab][0]], i ? 0.95 : 0.8), i ? 2 : 1.7, i ? [2, 3] : []));
        // circles for A, squares for B: the two runs differ in shape as well as in color
        const gapK = Math.max(1, Math.round(n / A.EVERY / 5)), at = R[ab].snaps.filter((s, i) => i && (i === curK() || (i + (ab === 'A' ? 0 : gapK >> 1)) % gapK === 0)); ks.forEach(k => at.forEach(s => PG.marker(ctx, X(s.it), Y(s[k]), 3.6, ab === 'A' ? 0 : 1, C[RC[ab][0]], C.surface, 1))); });
      PG.text(ctx, out ? 'D cannot tell: ½' : 'log 4', b.r - 4, Y(ref) - 8, { C, size: 11, align: 'right', color: C.ink2, halo: true });
      cursorB(ctx, C, b, X); c.map = { b, n, what: st.cv };
      const a = snap('A'), q = snap('B'); c.el.setAttribute('aria-label', `${out ? 'D’s average output' : 'Losses'} over training. At step ${a.it}: ${['A', 'B'].map(ab => { const s = ab === 'A' ? a : q; return `run ${ab}, ${out ? `D on real ${F(s.dReal, 2)}, on fake ${F(s.dFake, 2)}` : `D loss ${F(s.lossD, 2)}, G loss ${F(s.lossG, 2)}`}`; }).join('; ')}. Arrow keys show another step.`);
    }
    function cursorB(ctx, C, b, X) { const x = X(curK() * A.EVERY); line(ctx, [[x, b.t], [x, b.b]], C.ink, 1.2, [3, 3]); }
    function drawModes() {
      const { c, ctx, w, h, C } = start(3), b = { l: 26, r: w - 10, t: 32, b: h - 24 }, n = tMax(), X = q => b.l + (b.r - b.l) * q / n, Y = v => b.b - (b.b - b.t) * v / 8.4;
      PG.text(ctx, 'Clusters covered, of 8', 9, 14, { C, size: 12.5, bold: true }); axes(ctx, C, b); [0, 4, 8].forEach(v => { PG.text(ctx, String(v), b.l - 5, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); if (v) line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], C.line, 1); }); xAxis(ctx, C, b, n, X);
      ['A', 'B'].forEach(ab => { const p = [], o = ab === 'A' ? -1 : 1; R[ab].snaps.forEach((s, i) => { if (i) p.push([X(s.it), Y(R[ab].snaps[i - 1].covered) + o]); p.push([X(s.it), Y(s.covered) + o]); }); line(ctx, p, C[RC[ab][0]], 2.2, RC[ab][1]); const e = R[ab].show(curK()); PG.marker(ctx, X(e.it), Y(e.covered) + o, 5, ab === 'A' ? 0 : 1, C[RC[ab][0]], C.surface, 1.4); });
      let lx = w - 9; ['B', 'A'].forEach(ab => { const t = String(snap(ab).covered); lx -= tw(ctx, C, t, 12.5, true); PG.text(ctx, t, lx, 14, { C, size: 12.5, bold: true, color: C[RC[ab][0]] }); lx -= 24; PG.abBadge(ctx, ab, lx, 14, C[RC[ab][0]], '', { C, r: 8 }); lx -= 10; });
      cursorB(ctx, C, b, X); c.map = { b, n, what: 'modes' };
      c.el.setAttribute('aria-label', `Clusters covered over training: at step ${snap('A').it}, run A covers ${snap('A').covered} and run B ${snap('B').covered} of 8. Arrow keys show another step.`);
    }

    function pick(j, p) {
      if (sdOn()) return sdPick(j, p);
      const c = cv[j], m = c && c.map; if (!m) return null;
      if (st.part === 'A') {
        if (j === 0) {
          const y = p.y - m.top; if (y < 0) return null; let best = null, bd = 9;
          model().ev.codes.forEach((q, i) => { const d = Math.hypot(m.v.X(q.mu[0]) - p.x, m.v.Y(q.mu[1]) - y) - (i === st.i ? 1 : 0); if (d < bd) { bd = d; best = i; } });
          return best != null ? { kind: 'digit', id: 'd', i: best } : { kind: 'z', id: 'z' };
        }
        if (j === 1) return p.y < m.split ? { kind: 'z', id: 'z' } : { kind: 'digit', id: 'd', i: st.i };
        if (j === 2) { const r = m.rows.find(q => p.x >= q.x && p.x <= q.x + q.S && p.y >= q.y && p.y <= q.y + q.S + 14); return r ? { kind: 'frame', id: r.row + r.k, row: r.row, k: r.k } : null; }
        let best = null, bd = 16; m.pts.forEach(q => { const d = Math.hypot(q.x - p.x, q.y - p.y) - (q.me ? 3 : 0); if (d < bd) { bd = d; best = q; } }); return best ? { kind: 'beta', id: 'b' + best.b, b: best.b } : null;
      }
      if (j < 2) {
        const ab = 'AB'[j], y = p.y - m.top, x = [m.v.ix(p.x), m.v.iy(y)]; if (y < 0) return null; let best = null, bd = 6;
        const lab = A.CENTERS.findIndex(q => Math.hypot(q[0] * 0.75 - x[0], q[1] * 0.75 - x[1]) < 0.12); if (lab >= 0) return { kind: 'mode', id: ab + lab, ab, k: lab };   // the percentage of a cluster wins over a fake behind it
        for (let i = 0; i < 400; i++) { const q = R[ab].samples[i], d = Math.hypot(m.v.X(q[0]) - p.x, m.v.Y(q[1]) - y); if (d < bd) { bd = d; best = i; } }
        if (best != null) return { kind: 'fake', id: ab + 'f' + best, ab, i: best };
        const k = A.CENTERS.findIndex(q => Math.hypot(q[0] - x[0], q[1] - x[1]) < 0.24 || Math.hypot(q[0] * 0.75 - x[0], q[1] * 0.75 - x[1]) < 0.12); if (k >= 0) return { kind: 'mode', id: ab + k, ab, k };
        return Math.abs(x[0]) < 2.6 && Math.abs(x[1]) < 2.6 ? { kind: 'place', id: ab + x.map(q => q.toFixed(2)).join(), ab, x } : null;
      }
      if (p.x < m.b.l - 4 || p.x > m.b.r + 4 || p.y < m.b.t) return null;
      return { kind: 'at', id: 'at' + m.what, what: m.what, k: Math.max(0, Math.min(lastK(), Math.round((p.x - m.b.l) / (m.b.r - m.b.l) * m.n / A.EVERY))) };
    }

    /* ---------- Inspector ---------- */
    const ELBO = 'Only β = 1 gives the standard negative evidence lower bound (ELBO)';
    const insp = PG.inspector(L.insp, { explain, idle, same: (a, b) => a && b && a.kind === b.kind && a.id === b.id && a.i === b.i && a.k === b.k, onPin: () => drawAll() });
    function idle() {
      if (sdOn()) return sdIdle();
      if (st.part === 'A') {
        const m = model(), e = m.ev;
        return { kicker: 'Part A · the latent space', title: 'Every digit becomes a small cloud on a map', color: C0('gold'),
          body: `The <b>encoder</b> turns a digit into a Gaussian: a mean μ and a spread σ for two numbers. A random draw z from that cloud goes to the <b>decoder</b>, which rebuilds 64 pixels. Training balances two costs: the rebuild error, and the Kullback–Leibler divergence (KL), the price of a cloud that differs from the prior N(0, I). ${ELBO}.`,
          tex: ['\\text{loss} = \\underbrace{-\\sum_{j=1}^{64}\\bigl[x_j\\log\\hat x_j + (1-x_j)\\log(1-\\hat x_j)\\bigr]}_{\\text{rebuild error}} + \\beta\\,\\mathrm{KL}', `${T(e.rec, 2)} + ${m.beta}\\cdot ${T(e.kl, 2)} ${PG.eq(PG.rnd(e.rec, 2) + m.beta * PG.rnd(e.kl, 2), e.rec + m.beta * e.kl, 2, true)} ${T(e.rec + m.beta * e.kl, 2)}`],
          rows: [['error if copied exactly', F(A.REC_FLOOR, 1)], ['error of one average image', F(A.REC_MEAN, 1)], ['KL of code number 1 / 2', `${fx(e.klDims[0])} / ${fx(e.klDims[1])}`]],
          foot: 'Hover or click a digit, any place on the map, a picture of the walk, or a point of the trade-off. Esc clears a pinned card.' };
      }
      const a = snap('A'), b = snap('B');
      return { kicker: 'Part B · generator against discriminator', title: 'Two networks, one game, played twice', color: C0('purple'),
        body: 'The <b>generator</b> G turns noise z into a point. The <b>discriminator</b> D gives the probability that a point is real. D learns to tell the ring from the fakes; G learns to make D say “real”. Losing whole clusters is <b>mode collapse</b>. The losses do not show it: count the clusters.',
        tex: ['L_D = -\\log D(x) - \\log\\bigl(1 - D(G(z))\\bigr)', 'L_G = -\\log D(G(z))\\ \\text{or}\\ \\log\\bigl(1 - D(G(z))\\bigr)'],
        rows: [['clusters covered A / B', `${a.covered} / ${b.covered} of 8`], ['D(real) A / B', `${F(a.dReal, 2)} / ${F(b.dReal, 2)}`], ['D(fake) A / B', `${F(a.dFake, 2)} / ${F(b.dFake, 2)}`]],
        foot: `<b>Covered</b>: at least 2% of 1,000 samples lie within 3 standard deviations of that center. Hover or click a sample, a cluster, any place, or a curve.` };
    }
    function explain(s) {
      if (sdOn()) return sdCard(s) || sdIdle();
      if (s.kind === 'box') return boxCard(s.id);
      return st.part === 'A' ? cardA(s) : cardB(s);
    }
    const nnText = nn => `closest to ${an(nn.y)} among the real digits (distance ${F(nn.d, 2)})`;
    function cardA(s) {
      const m = model();
      if (s.kind === 'digit') {
        const c = code(s.i), y = A.yte[s.i], e = bank[s.i];
        return { kicker: `Held-out digit ${s.i + 1}`, title: `${y === 8 ? 'An' : 'A'} ${y}, stored as a cloud`, color: C0('gold'),
          body: `The map draws it at its mean μ. Its code is really the whole cloud (ellipses at 1 and 2 standard deviations): each time, the decoder sees a random draw from it.`,
          tex: [`z = \\mu + e^{\\frac12\\log\\sigma^2}\\varepsilon = ${T(c.mu[0], 2)} + ${T(c.sd[0], 2)}\\cdot(${T(e[0], 2)}) = ${T(c.mu[0] + c.sd[0] * e[0], 2)}`,
            '\\mathrm{KL} = \\tfrac12\\sum_{j=1}^{2}\\bigl(\\mu_j^2 + \\sigma_j^2 - 1 - \\log\\sigma_j^2\\bigr)', `= ${T(A.klDims(c.mu, c.lv)[0], 2)} + ${T(A.klDims(c.mu, c.lv)[1], 2)} = ${T(c.kl, 2)}`],
          rows: [['mean μ', vec(c.mu)], ['spread σ', vec(c.sd)], ['rebuild error', `${F(c.rec, 2)} nats`], ['error + β·KL', `${F(c.rec + m.beta * c.kl, 2)} nats`]], foot: 'The first line is code number 1, with one fixed draw ε for this digit.' };
      }
      if (s.kind === 'z') {
        const z = curZ(), img = m.v.decode(z), nn = look(img), r2 = z[0] ** 2 + z[1] ** 2, near2 = m.ev.codes.reduce((b, c, i) => { const d = Math.hypot(c.mu[0] - z[0], c.mu[1] - z[1]); return d < b[0] ? [d, i] : b; }, [1e9, 0]);
        return { kicker: 'A place on the map', title: `The decoder at z = ${vec(z)}`, color: C0('gold'),
          body: `The decoder answers for every place, also where no digit was ever stored. Here its picture is ${nnText(nn)}. ${near2[0] > 0.75 ? 'No held-out code is close, so nothing in the data checks this picture.' : `The nearest held-out code is ${an(A.yte[near2[1]])}.`}`,
          tex: `\\hat x = \\sigma\\bigl(\\text{decoder}(z)\\bigr),\\qquad p(z) = \\frac{e^{-\\|z\\|^2/2}}{2\\pi} = ${T(Math.exp(-r2 / 2) / (2 * Math.PI), 3)}`,
          rows: [['distance from the center', F(Math.sqrt(r2), 2)], ['prior draws farther out', pct(Math.exp(-r2 / 2))], ['nearest held-out code', `${F(near2[0], 2)} away`], ['ink in the picture', F(img.reduce((a, b) => a + b, 0), 1) + ' of 64']], foot: 'Drag the cursor, use the arrow keys, or sample a z from the prior.' };
      }
      if (s.kind === 'frame') {
        const f = frames()[s.row][s.k], t = s.k / FR, isC = s.row === 'c', z = pathZ(t);
        return { kicker: isC ? 'Walk in code space' : 'Mix in pixel space', title: `t = ${F(t, 3)}: ${isC ? 'decode a code on the line' : 'fade one image into the other'}`, color: isC ? C0('gold') : C0('slate'),
          body: isC ? `Mix the two means, then decode. Each stop is a new picture from the decoder. This one is ${nnText(f.nn)}. The ends are the rebuilt P and Q, not the originals.` : `Mix the pixels of the two original images. The result is a double exposure of P and Q, ${nnText(f.nn)}.`,
          tex: isC ? [`z(t) = (1-t)\\,\\mu_P + t\\,\\mu_Q`, `z = ${T(1 - t, 3)}${PG.tex.vec(code(st.P).mu, 2)} + ${T(t, 3)}${PG.tex.vec(code(st.Q).mu, 2)} = ${PG.tex.vec(z, 2)}`] : ['x(t) = (1-t)\\,x_P + t\\,x_Q', `x = ${T(1 - t, 3)}\\,x_P + ${T(t, 3)}\\,x_Q`],
          rows: [['P / Q', `${an(A.yte[st.P])} / ${an(A.yte[st.Q])}`], ['closest digits along the walk', frames()[s.row].map(q => q.nn.y).join(' ')], ['distance to the closest', F(f.nn.d, 2)]], foot: 'Distance is measured over the 64 pixels, to the 1,000 training digits.' };
      }
      if (s.kind === 'beta') {
        const q = models.get(s.b); if (!q) return idle(); const e = q.ev, one = models.get(1);
        return { kicker: 'The trade-off', title: `β = ${s.b}: error ${F(e.rec, 1)}, KL ${F(e.kl, 2)}`, color: C0('gold'),
          body: `β is an exchange rate: one more nat of KL is worth paying only if it lowers the error by more than β nats. ${e.kl < 0.05 ? 'At this rate nothing was worth paying. The codes carry no information, and the error equals that of one average image.' : 'The dotted line joins all places with the same loss at this β.'} ${s.b === 64 ? 'Averaging the 64 pixels instead of summing them, with β = 1, trains exactly this model.' : ''}`,
          tex: `\\text{loss} = ${T(e.rec, 2)} + ${s.b}\\cdot ${T(e.kl, 2)} ${PG.eq(PG.rnd(e.rec, 2) + s.b * PG.rnd(e.kl, 2), e.rec + s.b * e.kl, 2, true)} ${T(e.rec + s.b * e.kl, 2)}`,
          rows: [['epochs trained', q.v.ep], ['negative ELBO (error + 1·KL)', F(e.nelbo, 2)], ['the same for β = 1', one ? F(one.ev.nelbo, 2) : 'not trained'], ['spread of the codes', F(A.spread(e.codes), 2)]], foot: `${ELBO}; for other β the sum in the first row is a fair comparison.` };
      }
      return null;
    }
    function cardB(s) {
      if (s.ab === undefined && s.kind !== 'at') return null;
      if (s.kind === 'at') {
        const k = Math.min(lastK(), s.k), a = R.A.snaps[k], b = R.B.snaps[k], row = (n, f) => [n, `${f(a)} / ${f(b)}`], v2 = q => F(q, 2);
        const body2 = s.what === 'loss' ? 'If the fakes matched the data, the best D would answer ½ everywhere and its loss would be log 4 ≈ 1.386. The converse needs care: a real, imperfect D near log 4 does not prove that every cluster is covered. A GAN loss tells who is ahead, not how good the samples are.' : s.what === 'out' ? 'The average answer of D on real points and on fakes. Far apart: D wins. Both near ½: this D cannot tell them apart.' : 'The headline number. A cluster counts when at least 2% of 1,000 samples have it as their nearest center and lie within 3 standard deviations (0.24) of it.';
        return { kicker: `Step ${int(a.it)}`, title: s.what === 'loss' ? 'Losses do not measure quality' : s.what === 'out' ? 'D(real) and D(fake)' : `Covered: A ${a.covered}, B ${b.covered} of 8`, color: C0('slate'), body: body2,
          tex: s.what === 'loss' ? ['L_D = -\\overline{\\log D(x)} - \\overline{\\log(1 - D(G(z)))}', 'D = \\tfrac12:\\quad L_D = \\log 4 = 1.386,\\quad V = -\\log 4'] : null,
          rows: [['', 'A / B'], row('D loss', q => v2(q.lossD)), [`G loss (${st.a.loss === st.b.loss ? LOSSN[st.a.loss] : 'two kinds'})`, `${v2(a.lossG)} / ${v2(b.lossG)}`], row('D(real)', q => v2(q.dReal)), row('D(fake)', q => v2(q.dFake)), row('clusters covered', q => q.covered), row('near a cluster', q => pct(q.near))],
          foot: `Losses and D outputs are averages over the 25 steps before. ${st.a.loss !== st.b.loss ? 'The two generator losses are different formulas: do not compare their values.' : 'Click to show this step on the planes.'}` };
      }
      const run = R[s.ab], sn = snap(s.ab), c = cfg(s.ab), col = C0(RC[s.ab][0]);
      if (s.kind === 'fake') {
        const x = run.samples[s.i], e = run.see.genGrad(x), q = A.lossesAt(e.logit), o = c.loss === 'ns' ? 'mm' : 'ns', g = Math.hypot(e.grad[0], e.grad[1]);
        return { kicker: `Run ${s.ab} · generated sample ${s.i + 1}`, title: `D says ${F(q.D, 3)} real`, color: col,
          body: `The arrow is the way this sample wants to move: downhill on the generator’s loss, uphill on D. Its strength is the slope of the loss at D’s logit a, times the slope of a. D’s own weights stay frozen in this step.`,
          tex: [`D = \\sigma(a) = \\sigma(${T(e.logit, 2)}) = ${T(q.D, 3)}`, c.loss === 'ns' ? `L_G = ${LOSSF.ns},\\quad \\frac{dL_G}{da} = D - 1 = ${T(q.ns.slope, 3)}` : `L_G = ${LOSSF.mm},\\quad \\frac{dL_G}{da} = -D = ${T(q.mm.slope, 3)}`],
          rows: [['noise z', vec(A.ZBANK[s.i])], ['sample G(z)', vec(x)], ['generator loss', F(q[c.loss].loss, 3)], ['push on the sample', F(g, 3)], [`slope with the ${LOSSN[o]} loss`, F(q[o].slope, 3)]] };
      }
      if (s.kind === 'mode') {
        const n = sn.cover.counts[s.k], ok = sn.cover.on[s.k];
        return { kicker: `Run ${s.ab} · cluster ${s.k + 1} of 8`, title: ok ? 'Covered' : 'Not covered', color: col,
          body: `Of 1,000 samples, ${n} have this center as their nearest and lie inside the ring (3 standard deviations, 0.24). ${ok ? `That is at least ${sn.cover.need}, so the cluster counts.` : `The rule asks for at least ${sn.cover.need}, so it does not count.`} Real data has one eighth of its points here.`,
          tex: `\\frac{${n}}{1000} = ${T(n / 10, 1)}\\%\\ ${ok ? '\\ge' : '<'}\\ 2\\%`, rows: [['share of the samples', pct(n / 1000)], ['share of the real data', '12.5%'], ['D at the center', F(run.see.d(A.CENTERS[s.k]), 3)], ['covered in run ' + s.ab, `${sn.covered} of 8`]], foot: 'Arrow keys step through the clusters when the plane has the focus.' };
      }
      if (s.kind === 'place') {
        const a = run.see.D.forward(s.x)[0], pd = A.pData(s.x), pg = A.kde(run.samples, 0.1, s.x), best = pd + pg > 1e-6 ? A.dStar(pd, pg) : NaN;
        return { kicker: `Run ${s.ab} · the place ${vec(s.x)}`, title: `D says ${F(A.sigmoid(a), 3)} real here`, color: col,
          body: `Teal: D says real. Orange: fake. The dashed line is D = ½. With unlimited capacity, the best D would only compare the two densities. ${isFinite(best) ? '' : 'Here both are practically zero, so no data tells D what to say.'}`,
          tex: ['D^*(x) = \\frac{p_\\text{data}(x)}{p_\\text{data}(x) + p_g(x)}', isFinite(best) ? `\\approx \\frac{${T(pd, 3)}}{${T(pd, 3)} + ${T(pg, 3)}} = ${T(best, 3)}` : 'p_\\text{data} \\approx p_g \\approx 0'],
          rows: [['D now', F(A.sigmoid(a), 3)], ['logit a', F(a, 2)], ['density of the data', F(pd, 3)], ['density of the fakes (estimate)', F(pg, 3)]], foot: 'The fakes’ density is a kernel estimate from 1,000 samples (bandwidth 0.1).' };
      }
      return null;
    }

    /* ---------- Inside the math: block diagram with Replay ---------- */
    const ORDER = { A: ['x', 'mu', 'eps', 'z', 'xh', 'rec', 'kl', 'loss', 'back'], B: ['z', 'fake', 'real', 'D', 'lossD', 'lossG', 'grad'] };
    const order = () => ORDER[st.part];
    const passA = () => { const m = model(), e = bank[st.i]; const q = m.v.lossAt(A.Xte[st.i], e, true), out = Object.assign({ eps: e }, q, { img: m.v.decode(q.z) }); m.v.E.gW.concat(m.v.E.gb, m.v.Dn.gW, m.v.Dn.gb).forEach(g => g.fill(0)); return out; };   // only shown: the gradients are cleared again
    const passB = () => { const run = R[st.sh]; snap(st.sh); const z = A.ZBANK[st.fi], x = run.samples[st.fi], e = run.see.genGrad(x), q = A.lossesAt(e.logit), r = A.RING[st.fi % 800], ar = run.see.D.forward(r)[0]; return { z, x, e, q, r, ar, dr: A.sigmoid(ar), lossD: A.softplus(-ar) + q.lossD, c: cfg(st.sh) }; };
    const pix = (img, x, y, s) => `<g aria-hidden="true"><rect x="${x}" y="${y}" width="${s}" height="${s}" fill="var(--surface)" stroke="var(--line)"/>${Array.from(img, (p, j) => (p > 0.03 ? `<rect x="${(x + (j % 8) * s / 8).toFixed(1)}" y="${(y + Math.floor(j / 8) * s / 8).toFixed(1)}" width="${(s / 8 + 0.15).toFixed(2)}" height="${(s / 8 + 0.15).toFixed(2)}" fill="var(--ink)" fill-opacity="${p.toFixed(2)}"/>` : '')).join('')}</g>`;
    function paintDiag() {
      if (!diag) return;
      if (st.mx === 'guess') { paintGuess(); return; }
      if (sdOn()) { sdTable(); return; }
      const ord = order(), sel = insp.pinned && insp.pinned.kind === 'box' ? 'vg' + insp.pinned.id : null, dim = new Set(st.rev >= 0 ? ord.slice(st.rev + 1) : []), D = PG.dg({ sel, dim, prefix: 'vg' }), dk = id => (dim.has(id) ? ' style="opacity:.25"' : '');
      let s = '', H = 250, label = '', note = '';
      if (st.part === 'A') {
        const p = passA(), m = model();
        s += D.edge(88, 88, 122, 88, true) + D.edge(250, 88, 278, 88, true) + D.edge(334, 44, 334, 64, true) + D.edge(390, 88, 420, 88, true) + D.edge(510, 110, 510, 144, true) + D.edge(186, 116, 186, 144, true) + D.edge(250, 169, 272, 169, true) + D.edge(462, 169, 444, 169, true) + D.edge(358, 192, 358, 208, true);
        s += `<g${dk('x')}>${pix(A.Xte[st.i], 15, 4, 62)}</g>` + D.node('x', 4, 70, 84, 44, 'slate', 'digit x', '64 pixels');
        s += D.node('mu', 122, 60, 128, 56, 'gold', `μ ${vec(p.mu, 1)}`, `σ ${vec(p.sd)}`) + D.lab(186, 50, 'encoder', 's');
        s += D.node('eps', 282, 2, 104, 44, 'slate', 'noise ε', vec(p.eps));
        s += D.node('z', 278, 64, 112, 48, 'gold', 'z = μ + σε', vec(p.z));
        s += `<g${dk('xh')}>${pix(p.img, 566, 53, 70)}</g>` + D.node('xh', 420, 64, 134, 48, 'teal', 'rebuilt x̂', 'decoder + sigmoid');
        s += D.node('kl', 122, 144, 128, 50, 'purple', 'KL to N(0, I)', `${F(p.kl, 2)} nats`) + D.node('rec', 462, 144, 134, 50, 'rose', 'rebuild error', `${F(p.rec, 2)} nats`);
        s += D.node('loss', 270, 144, 176, 50, 'orange', 'error + β·KL', `${F(p.rec, 2)} + ${m.beta}·${F(p.kl, 2)} ${PG.eq(PG.rnd(p.rec, 2) + m.beta * PG.rnd(p.kl, 2), p.loss, 2)} ${F(p.loss, 2)}`) + D.node('back', 256, 208, 204, 36, 'green', `slope for μ: ${vec(p.dmu)}`);
        label = 'One digit through the variational autoencoder'; note = `One pass of the selected digit, ${an(A.yte[st.i])}, with one fixed draw ε. Click another digit on the map.`; H = 250;
      } else {
        const p = passB(), sl = p.q[p.c.loss].slope;
        s += D.edge(112, 66, 142, 66, true) + D.edge(262, 66, 296, 104, true) + D.edge(262, 182, 296, 134, true) + D.edge(400, 104, 434, 66, true) + D.edge(400, 134, 434, 182, true) + D.edge(526, 90, 526, 100, true);
        s += D.node('z', 8, 42, 104, 48, 'slate', 'noise z', vec(p.z)) + D.node('fake', 142, 42, 120, 48, RC[st.sh][0], 'fake G(z)', vec(p.x)) + D.node('real', 142, 158, 120, 48, 'teal', 'real x', vec(p.r));
        s += D.node('D', 296, 90, 104, 58, 'gold', 'discriminator', `${F(p.q.D, 2)} · ${F(p.dr, 2)}`) + D.lab(348, 164, 'D(fake) · D(real)', 's');
        s += D.node('lossG', 434, 42, 186, 48, 'orange', p.c.loss === 'ns' ? 'G loss −log D(G(z))' : 'G loss log(1 − D(G(z)))', F(p.q[p.c.loss].loss, 2)) + D.node('lossD', 434, 158, 186, 48, 'rose', 'D loss, both terms', `${F(A.softplus(-p.ar), 2)} + ${F(p.q.lossD, 2)} = ${F(p.lossD, 2)}`);
        s = '<path class="pg-e lit" style="stroke-dasharray:5 4" d="M434 121 L400 121 M296 122 C 250 122 202 122 202 92"/>' + s + D.node('grad', 434, 100, 186, 42, 'green', `dL/da = ${F(sl, 3)}`) + D.lab(204, 138, 'slope back, D frozen', 's');
        s = `<g transform="translate(0 -36)">${s}</g>`;
        label = 'One generator step and one discriminator step'; note = `Sample ${st.fi + 1} of run ${st.sh} at step ${int(R[st.sh].snaps[curK()].it)}, ${LOSSN[p.c.loss]} loss. Click another sample on a plane.`; H = 178;
      }
      const rv = st.rev >= 0 ? `Step ${st.rev + 1} of ${ord.length}` : 'Click a box, or Replay to go through it in order.';
      diag.innerHTML = `<div class="vg-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶&#xFE0E;</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous box">‹</button><button type="button" class="btn" data-act="next" aria-label="Next box">›</button><span>${rv}</span>${st.part === 'B' ? ['A', 'B'].map(ab => `<button type="button" class="btn" data-act="run${ab}" aria-pressed="${st.sh === ab}"${st.sh === ab ? ' style="font-weight:700;outline:2px solid ' + C0(RC[ab][0]) + '"' : ''}>Run ${ab}</button>`).join('') : ''}</div>` + D.svg(H, s, label) + `<p class="pg-note">${note}</p>`;
    }
    function onPanelBtn(e) {
      const btn = e.target.closest('[data-act]'); if (!btn) return;
      const ord = order(), act = btn.dataset.act;
      if (sdOn()) { if (act === 'reps') startReps(); else if (act === 'who') { const w = btn.dataset.k; insp.toggle({ kind: 'who', id: 'who' + w, w }); drawAll(); paintDiag(); } return; }
      if (act === 'next2') { nextGuess(); return; }
      if (act === 'runA' || act === 'runB') { st.sh = act.slice(3); save(); insp.refresh(); paintDiag(); drawAll(); return; }
      if (act === 'replay') {
        if (replayT) { stopReplay(); paintDiag(); return; }
        if (PG.reduced()) { st.rev = ord.length - 1; showRev(); return; }
        st.rev = 0; replayT = setInterval(() => { if (st.rev >= ord.length - 1 || dead) { stopReplay(); paintDiag(); return; } st.rev++; showRev(); }, 2200); showRev(); return;
      }
      stopReplay(); st.rev = Math.max(0, Math.min(ord.length - 1, (st.rev < 0 ? (act === 'next' ? -1 : ord.length) : st.rev) + (act === 'next' ? 1 : -1))); showRev();
    }
    function showRev() { insp.pin({ kind: 'box', id: order()[st.rev] }); paintDiag(); }
    function onBox(id) { if (!id.startsWith('vg')) return; stopReplay(); const k = id.slice(2); st.rev = order().indexOf(k); insp.toggle({ kind: 'box', id: k }); paintDiag(); }
    function boxCard(id) {
      if (st.part === 'A') {
        const p = passA(), m = model(), i = st.i, d = A.klDims(p.mu, p.lv);
        return ({
          x: { kicker: 'Input', title: `Held-out digit ${i + 1}, ${an(A.yte[i])}`, color: C0('slate'), body: '8 × 8 pixels between 0 (paper) and 1 (ink). Held out means that training never sees it.', rows: [['ink in total', F(A.Xte[i].reduce((a, b) => a + b, 0), 1)], ['training digits', '1,000']] },
          mu: { kicker: 'Encoder', title: 'A cloud, not a point', color: C0('gold'), body: 'Two hidden layers (48 and 24 units) give four numbers: two means and two values of log σ². The logarithm keeps σ positive.', tex: `\\sigma_1 = e^{\\frac12\\log\\sigma_1^2} = e^{\\frac12(${T(p.lv[0], 2)})} = ${T(p.sd[0], 3)}`, rows: [['μ', vec(p.mu, 3)], ['log σ²', vec(p.lv, 3)], ['σ', vec(p.sd, 3)]] },
          eps: { kicker: 'Randomness', title: 'A standard normal draw', color: C0('slate'), body: 'ε does not depend on any weight. That is the point: the randomness stays outside, so slopes can pass through z to μ and σ.', tex: '\\varepsilon \\sim \\mathcal N(0, I)', rows: [['ε', vec(p.eps, 3)]] },
          z: { kicker: 'Reparameterization', title: 'One draw from the cloud', color: C0('gold'), body: 'Shift and stretch the noise. During training every visit of an image uses a fresh ε.', tex: [0, 1].map(j => `z_${j + 1} = ${T(p.mu[j], 3)} + ${T(p.sd[j], 3)}\\cdot(${T(p.eps[j], 3)}) = ${T(p.z[j], 3)}`) },
          xh: { kicker: 'Decoder', title: 'From 2 numbers back to 64', color: C0('teal'), body: 'Hidden layers of 24 and 48 units, then a sigmoid for each pixel, so every output lies between 0 and 1.', rows: [['ink in the picture', F(p.img.reduce((a, b) => a + b, 0), 1)], ['closest real digit', an(A.nearest(p.img).y)]] },
          rec: { kicker: 'Cost 1', title: `Rebuild error ${F(p.rec, 2)} nats`, color: C0('rose'), body: `The Bernoulli cross-entropy, <b>summed</b> over the 64 pixels. Gray pixels are treated as probabilities, a common shortcut, so even a perfect copy of this digit would cost ${F(A.crossEntropy(A.Xte[i], A.Xte[i]), 1)}.`, tex: '-\\sum_{j=1}^{64}\\bigl[x_j\\log\\hat x_j + (1-x_j)\\log(1-\\hat x_j)\\bigr]', rows: [['summed', F(p.rec, 2)], ['averaged over pixels', F(p.rec / 64, 3)]], foot: 'With the average, β = 1 would act like β = 64 here.' },
          kl: { kicker: 'Cost 2', title: `KL ${F(p.kl, 2)} nats`, color: C0('purple'), body: 'The price of a cloud that differs from the prior N(0, I). It is zero only when μ = 0 and σ = 1.', tex: [`\\tfrac12(\\mu_1^2 + \\sigma_1^2 - 1 - \\log\\sigma_1^2) = ${T(d[0], 3)}`, `\\tfrac12(\\mu_2^2 + \\sigma_2^2 - 1 - \\log\\sigma_2^2) = ${T(d[1], 3)}`] },
          loss: { kicker: 'Loss', title: 'One number to lower', color: C0('orange'), body: `${ELBO}. A larger β asks for simpler clouds at the cost of the picture.`, tex: `${T(p.rec, 2)} + ${m.beta}\\cdot ${T(p.kl, 2)} ${PG.eq(PG.rnd(p.rec, 2) + m.beta * PG.rnd(p.kl, 2), p.loss, 2, true)} ${T(p.loss, 2)}` },
          back: { kicker: 'Backward', title: 'What the loss tells the encoder', color: C0('green'), body: 'The slope arrives at z from the decoder, and passes to μ unchanged and to log σ² through ½σε. The KL adds its own pull. Training steps against these slopes.', tex: [`\\frac{\\partial L}{\\partial \\mu_1} = \\frac{\\partial\\,\\text{error}}{\\partial z_1} + \\beta\\mu_1 = ${T(p.dz[0], 3)} + ${T(m.beta * p.mu[0], 3)} = ${T(p.dmu[0], 3)}`, `\\frac{\\partial L}{\\partial \\log\\sigma_1^2} = \\tfrac12\\sigma_1\\varepsilon_1\\frac{\\partial\\,\\text{error}}{\\partial z_1} + \\tfrac{\\beta}{2}(\\sigma_1^2 - 1) = ${T(p.dlv[0], 3)}`] }
        })[id] || idle();
      }
      const p = passB(), ns = p.c.loss === 'ns', sl = p.q[p.c.loss].slope, col = RC[st.sh][0];
      return ({
        z: { kicker: 'Input of G', title: 'Two random numbers', color: C0('slate'), body: 'Every sample starts as noise. The lab keeps 1,000 fixed draws, so you can watch the same z move while G learns.', tex: 'z \\sim \\mathcal N(0, I)', rows: [['z', vec(p.z, 3)]] },
        fake: { kicker: `Generator, run ${st.sh}`, title: 'A fake point', color: C0(col), body: 'Two hidden layers of 24 units turn z into a point of the plane. G never sees the real data.', rows: [['G(z)', vec(p.x, 3)]] },
        real: { kicker: 'Data', title: 'A real point', color: C0('teal'), body: 'One of 800 points around eight centers on a circle of radius 1.5, with standard deviation 0.08.', rows: [['x', vec(p.r, 3)]] },
        D: { kicker: 'Discriminator', title: 'How likely is it real?', color: C0('gold'), body: 'The same network judges both points. It gives a logit a, and the sigmoid turns it into a probability.', tex: [`D(G(z)) = \\sigma(${T(p.e.logit, 2)}) = ${T(p.q.D, 3)}`, `D(x) = \\sigma(${T(p.ar, 2)}) = ${T(p.dr, 3)}`] },
        lossD: { kicker: 'D’s step', title: 'Two terms, one for each point', color: C0('rose'), body: `Lower is better for D. Each generator step comes after ${p.c.kD} of these step${p.c.kD > 1 ? 's' : ''}. If D could only say ½, the loss would be log 4 = 1.386.`, tex: `-\\log ${T(p.dr, 3)} - \\log(1 - ${T(p.q.D, 3)}) = ${T(p.lossD, 3)}` },
        lossG: { kicker: 'G’s step', title: `The ${LOSSN[p.c.loss]} loss`, color: C0('orange'), body: ns ? 'G wants D to say “real” on its fake. This form is steep exactly when D is sure that the fake is fake.' : 'The original game: G lowers the same value that D raises. This form is flat when D is sure that the fake is fake.', tex: `L_G = ${LOSSF[p.c.loss]} = ${T(p.q[p.c.loss].loss, 3)}`, rows: [[`with the ${LOSSN[ns ? 'mm' : 'ns']} loss`, F(p.q[ns ? 'mm' : 'ns'].loss, 3)]] },
        grad: { kicker: 'Backward', title: 'How hard G is pushed', color: C0('green'), body: 'The slope with respect to the logit a goes back through D (frozen in this step) to the fake point, and on into G’s weights.', tex: [ns ? `\\frac{dL_G}{da} = D - 1 = ${T(sl, 3)}` : `\\frac{dL_G}{da} = -D = ${T(sl, 3)}`, `-\\nabla_x L_G = ${PG.tex.vec(p.e.grad.map(v => -v), 3)}`], rows: [['non-saturating: D − 1', F(p.q.ns.slope, 3)], ['minimax: −D', F(p.q.mm.slope, 3)]], foot: 'Pin the sample on the plane to see the arrow.' }
      })[id] || idle();
    }

    /* ---------- Guess first ---------- */
    const GB = [4, 0, 0.5, 64], GP = ['strong', 'even', 'chase'];
    function guessQ() {
      const n = st.gq[st.part];
      if (st.part === 'A') { const b = GB[n % GB.length]; return { id: 'beta', b, q: `This is β = 1. The same network is trained again from the same start with <b>β = ${b}</b>. What will the 200 codes do?`, opts: [['spread', 'Spread out, more than 1.5 times as wide', 'teal'], ['same', 'Stay about as wide', 'gold'], ['collapse', 'Shrink to less than half as wide', 'rose']] }; }
      if (n % 2 === 0) return { id: 'push', d: [0.01, 0.5, 0.9][(n / 2) % 3], q: ['The discriminator is 99% sure that a sample is fake: D = 0.01.', 'The discriminator cannot tell whether a fake sample is real: D = 0.5.', 'The generator fools the discriminator with a sample: D = 0.9.'][(n / 2) % 3] + ' Which generator loss pushes harder on D’s logit for that sample?', opts: [['ns', 'Non-saturating, −log D', 'teal'], ['mm', 'Minimax, log(1 − D)', 'orange'], ['eq', 'Both the same', 'slate']] };
      const k = GP[((n - 1) / 2) % GP.length], P = A.PRESETS[k];
      return { id: 'modes', k, q: `Run B gets a new start and the setting “<b>${esc(P.name)}</b>”: learning rates ${lrT(P.lrG)} for G and ${lrT(P.lrD)} for D, ${P.kD} D step${P.kD > 1 ? 's' : ''} per G step. How many of the 8 clusters will it cover after ${int(A.STEPS)} steps?`, opts: [['few', '0 to 3', 'rose'], ['some', '4 to 6', 'gold'], ['most', '7 or 8', 'teal']] };
    }
    function answerOf(g) {
      if (g.id === 'push') { 
        const q = A.lossesAt(A.logit(g.d)), r = q.ns.slope / q.mm.slope, ans = Math.abs(r - 1) < 1e-9 ? 'eq' : r > 1 ? 'ns' : 'mm';
        return { ans, why: `The slopes are D − 1 = ${F(q.ns.slope, 2)} and −D = ${F(q.mm.slope, 2)}: ` + (ans === 'eq' ? 'equal. Below D = 0.5 the non-saturating loss pushes harder, above it the minimax loss.' : ans === 'ns' ? `${F(r, 0)} times stronger. Early in training most fakes are easy to spot, which is when G needs the push.` : `${F(1 / r, 0)} times stronger. But this sample already fools D, so it needs no push.`) };
      }
      if (g.id === 'modes') { const s = R.B.snaps[A.STEPS / A.EVERY]; return { ans: A.modeWord(s.covered), why: `Run B covers ${s.covered} of 8, and ${pct(s.near)} of its samples lie near a cluster. ${{ strong: 'Of ten starts tested, 8 ended at 4 or fewer.', even: 'Of ten starts tested, 9 covered all 8.', chase: 'Of ten starts tested, 9 ended at 2 or fewer.' }[g.k]}` }; }
      const s1 = A.spread(models.get(1).ev.codes), e = models.get(g.b).ev, s2 = A.spread(e.codes);
      return { ans: A.spreadWord(s2 / s1), why: `The width of the codes went from ${F(s1, 2)} to ${F(s2, 2)}, the KL to ${F(e.kl, 2)}, the error to ${F(e.rec, 1)}.${e.kl < 0.05 ? ' The clouds all became the prior, so the decoder draws one average digit.' : ''}` };
    }
    const guessDone = g => (g.id === 'push' ? true : g.id === 'modes' ? R.B.it >= A.STEPS : models.has(g.b) && models.get(g.b).v.ep >= OPEN);
    function paintGuess() {
      if (!diag || st.mx !== 'guess') return;
      const g = st.gObj || (st.gObj = guessQ()), done = st.guess != null && st.scored; let v = '';
      if (done) { const r = st.res, ok = r.ans === st.guess; v = `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b> ${esc(g.opts.find(o => o[0] === r.ans)[1])}. ${r.why}`; }
      else if (st.guess != null) v = 'Training…'; else v = g.id === 'push' ? 'Pick an answer. The slopes appear when you do.' : 'Pick an answer. Training starts when you do.';
      diag.innerHTML = `<div class="vg-guess">${PG.guessCard({ question: g.q, options: g.opts, score: st.score[st.part] })}<p class="vg-verdict" aria-live="polite">${v}</p><div class="btns ${done ? '' : 'pg-ghide'}" style="justify-content:center"><button type="button" class="btn primary" data-act="next2">Next question</button></div></div>`;
      diag.querySelectorAll('[data-guess]').forEach(btn => { if (st.guess != null) { btn.disabled = true; if (btn.dataset.guess === st.guess) btn.setAttribute('aria-pressed', 'true'); } btn.onclick = () => doGuess(btn.dataset.guess); });
    }
    function doGuess(v) {
      if (st.guess != null) return;
      const g = st.gObj; st.guess = v; st.scored = false; stopJob();
      const settle = () => { if (!guessDone(g) || st.scored || st.guess == null) return; st.scored = true; st.res = answerOf(g); const sc = st.score[st.part]; sc[1]++; if (st.res.ans === st.guess) sc[0]++; paintGuess(); };
      if (g.id === 'push') { settle(); return; }
      if (g.id === 'modes') { st.goal = A.STEPS; paintGuess(); openGan(settle); return; }
      // train β = 1 first if the reader was faster than the lab, then the new model from its start
      const one = trainVae(model(1), OPEN); models.delete(g.b); model(g.b); let first = true;
      startJob(() => { if (first) { if (models.get(1).v.ep < OPEN) { one(); return true; } first = false; st.beta = g.b; } return trainVae(models.get(g.b), OPEN)(); }, settle); paintGuess();
    }
    // every question compares with β = 1 after the same number of epochs, so a model trained longer starts again
    function guessBase() { st.beta = 1; sBeta.set(1, true); if (models.has(1) && models.get(1).v.ep > OPEN) models.delete(1); }
    function nextGuess() {
      stopAll(); st.gq[st.part]++; st.guess = null; st.scored = false; st.gObj = guessQ(); insp.pin(null);
      if (st.part === 'A') { guessBase(); openVae(); }
      else if (st.gObj.id === 'modes') {
        const put = (c, k) => { const P = A.PRESETS[k]; Object.assign(c, { loss: P.loss, lrG: P.lrG, lrD: P.lrD, kD: P.kD }); }; put(st.b, st.gObj.k); put(st.a, st.gObj.k === 'even' ? 'strong' : 'even'); 
        // the first round uses starts that end the usual way for the setting (see the ten-start test); later rounds use new ones
        st.sb = ({ strong: 3, even: 2, chase: 3 }[st.gObj.k] + 10 * Math.floor((st.gq.B - 1) / 6)) % 99 || 99; st.k = null; st.goal = A.STEPS; mkRun('A'); mkRun('B'); syncB(); save(); }
      refresh(); paintGuess();
    }
    function guessNudge() { if (diag) { const v = diag.querySelector('.vg-verdict'); if (v) v.innerHTML = '<b class="no">Guess first:</b> pick an answer above.'; } }

    /* ---------- link ---------- */
    function save() {
      const out = { vs: st.vs === A.RV.s ? null : st.vs, sy: st.sy === 'cov' ? null : st.sy, p: st.part === 'B' && !st.back ? 'B' : null, mx: st.mx === 'classic' ? null : st.mx, b: st.beta === 1 ? null : st.beta, s: st.s === 1 ? null : st.s, i: st.i === DEF.i ? null : st.i, fp: st.P === DEF.P ? null : st.P, fq: st.Q === DEF.Q ? null : st.Q,
        t: st.z || st.t === 0.5 ? null : +st.t.toFixed(2), zx: st.z ? +st.z[0].toFixed(2) : null, zy: st.z ? +st.z[1].toFixed(2) : null, gr: st.grid ? null : 0, sb: st.sb === 1 ? null : st.sb, cv: st.cv === 'loss' ? null : st.cv, sh: st.sh === 'B' ? null : st.sh, f: st.fi === 7 ? null : st.fi };
      [['a', 'even'], ['b', 'strong']].forEach(([k, d]) => { const c = st[k], pk = presetOf(c), own = pk === 'own'; out['p' + k] = own || pk === d ? null : pk; out['l' + k] = own ? c.loss : null; out['g' + k] = own ? c.lrG : null; out['d' + k] = own ? c.lrD : null; out['k' + k] = own ? c.kD : null; });
      api.save(out);
    }

    /* ---------- start ---------- */
    paintWalk(); enter();
    const offR = PG.onResize(L.stage, () => drawAll()), offT = PG.onTheme(() => drawAll());

    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Part A, the latent space.</b> A variational autoencoder (VAE) trains on 1,000 small digits while the page opens. Drag the cursor over the map: the decoder draws whatever is stored there. Click a digit to see its cloud. <i>Replay</i> walks from digit P to digit Q.</li>
<li><b>β.</b> Move the slider and the network trains again from the same start. <i>Train all β</i> fills in the trade-off between the rebuild error and the Kullback–Leibler divergence (KL).</li>
<li><b>Part B, two networks.</b> Two generative adversarial networks (GANs), A and B, learn the same ring from the same start. Read the clusters covered first, then the losses. Click a curve to go back to that step.</li>
<li><b>Inside the math</b> follows one digit or one sample through every formula. <b>Showdown</b> trains a VAE next to the two GANs on the same ring. <b>Guess first</b> asks before it shows.</li></ul>
<h2>Things to try</h2>
<ul><li>Showdown, as it opens: the VAE and the balanced GAN cover all 8 clusters, and the GAN with the strong discriminator covers 3. But fewer than half of the VAE’s samples lie near a cluster, against about three quarters for the balanced GAN and more than 80% for the other one. Then repeat from 5 starts, because one start can mislead.</li>
<li>Part A: set β to 4. All 200 codes land on one spot, the KL drops to 0, and the decoder draws nearly the same digit wherever you drag. This is posterior collapse: the error equals that of one average image, about 27.2 nats.</li>
<li>Set β to 0. The error improves by less than 2 nats, but the KL grows more than sixfold and the codes spread more than twice as far. Now press <i>Sample z</i> a few times: samples from the prior land in one small part of the map.</li>
<li>Compare the two rows of the walk. The middle of the pixel row is a double exposure of a 7 and a 4. Click the middle picture of each row: the decoded one is closer to a real digit (distance 1.21 against 1.66), partly because a blurry picture is close to many.</li>
<li>Part B, as it opens: A covers all 8 clusters. B covers 3, with even more of its samples near a cluster. Good-looking samples can hide mode collapse. Press <i>New start</i>: A usually covers 8, B usually 4 or fewer, but not always.</li>
<li>Give B the setting “${esc(A.PRESETS.chase.name)}”. At step 3,000 its D loss is close to log 4, the value of a perfect generator, yet no cluster is covered. The losses alone cannot tell you.</li>
<li>Give A the setting “${esc(A.PRESETS.stall.name)}” and leave B as it opened. Show step 1,000: with the minimax loss, few samples have reached any cluster. By step 3,000 the slower run covers more clusters than B. A slow start and mode collapse are different problems.</li></ul>
<h2>What is simplified</h2>
<ul><li>Showdown: the three models get the same number of steps, not the same amount of computing. The VAE has its own learning rate, 0.01, because it learns the ring too slowly at the GANs’ rate. With other settings the order of the three can change.</li>
<li>The VAE is tiny (hidden layers of 48 and 24 units, a 2-number code), and the digits are 8 × 8 pixels. Gray pixels are treated as probabilities, so the rebuild error cannot go below about 13.5 nats.</li>
<li>The rebuild error is summed over the 64 pixels. If you average it instead, as some code does, β = 1 acts like β = 64 here, and the model collapses.</li>
<li>“Closest real digit” is the nearest of the 1,000 training images, pixel by pixel. It is a rough label, not a classifier.</li>
<li>A cluster is covered when at least 2% of 1,000 samples have it as their nearest center and lie within 3 standard deviations (0.24) of it. Section 12.3 uses another ring and another rule, so its counts can differ.</li>
<li>In Guess first, Part B begins with starts picked because they end the usual way for each setting. Later rounds use new starts, and some of those end differently.</li></ul>
<h2>References</h2>
<ul><li>D. P. Kingma and M. Welling, <a href="https://arxiv.org/abs/1312.6114" target="_blank" rel="noopener">Auto-Encoding Variational Bayes</a>, International Conference on Learning Representations (ICLR), 2014.</li>
<li>I. Higgins et al., beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework, ICLR, 2017.</li>
<li>I. J. Goodfellow et al., <a href="https://arxiv.org/abs/1406.2661" target="_blank" rel="noopener">Generative Adversarial Networks</a>, Advances in Neural Information Processing Systems, 2014.</li>
<li>Digits: E. Alpaydin, C. Kaynak, Optical Recognition of Handwritten Digits, UCI Machine Learning Repository, 1998, CC BY 4.0, <a href="https://doi.org/10.24432/C50P49" target="_blank" rel="noopener">https://doi.org/10.24432/C50P49</a>.</li></ul>`);

    return { destroy() { dead = true; body.classList.remove('vg-lab'); stopAll(); offR(); offT(); offs.forEach(f => f()); insp.destroy(); modeBar.destroy(); } };
  });
})();
