/* Playgrounds · Physics-informed networks (#play-pinn).
   A damped spring u'' + c u' + k u = 0, u(0) = 1, u'(0) = 0 (c = 3, k = 225), learned by small tanh networks from a few
   measurements. The math is section 9.4's (window.C9P, through PGA.pinn in pinn-algo.js): the same network, loss,
   hand-written gradients and Adam with 30,000 steps.
     Forward problem: A (orange) fits the measurements only; B (blue) also pays for breaking the equation at the
       collocation points and for missing the start conditions, weighted by λ.
     Inverse problem: one network learns the motion and the damping c together, from noisy measurements.
   Pictures: the motion on top; below it the loss of every network (log scale) and, by choice, the residual over time, the
     error during training or the damping estimate. With a scenario on, a strip above shows the motion of every version.
   Scenarios (A.SCENARIOS, link params sn and sv): ready-made settings with versions to compare; finished runs are kept.
   Modes (link param mx): Classic; Inside the loss (a block diagram of the loss with Replay); Guess first.
   Your data (catalog uses 'data'): a table of time and displacement; the lab rescales it and learns the damping. */
(function () {
  'use strict';
  const A = window.PGA.pinn, P = A.P, esc = PG.esc, F = PG.fmt, T = PG.tex.n;
  const MIXES = [
    ['classic', 'Classic', ''],
    ['loss', 'Inside the loss', 'A block diagram of what the network pays for. Press Replay to build the loss one box at a time; click any box for its math with the current numbers.'],
    ['guess', 'Guess first', 'Make a guess about the result, then the lab trains and shows whether you were right.']
  ];
  const LOWER = { res: 'Residual', err: 'Error', c: 'Damping c' };
  const CHUNK = 100;               // Adam steps per runner step
  const HIST = 100;                // record the loss every HIST steps
  const SPEEDS = [['Slow', 1], ['Normal', 2], ['Fast', 5]];

  if (!document.getElementById('pn-style')) {
    const s = document.createElement('style'); s.id = 'pn-style';
    s.textContent = '.pg-stage.pn-stage{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1.25fr) minmax(0,1fr)}'
      + '.pg-stage.pn-mix{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:22em 17em auto;align-content:start}'
      + '.pg-stage .pn-wide,.pg-stage.pn-mix>.pg-dpanel{grid-column:1/-1}'
      // with a scenario: its versions side by side on top, and room for the charts below
      + '.pg-cv.pn-cmp[hidden]{display:none}.pg-stage.pn-stage.pn-scn{height:auto;grid-template-rows:15em 25em 22em}.pn-cmp canvas{cursor:pointer}'
      + '.pn-lab .pg-runinfo{flex-basis:100%}.pg-note.pn-n1{min-height:2.9em}.pg-note.pn-n2{min-height:5.8em}'
      + '.pn-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .5em;font-size:.92em;color:var(--ink-2)}'
      + '.pn-src{font-size:.86em;line-height:1.4;padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--sunk);display:flex;flex-direction:column;gap:.3em;margin:.3em 0}.pn-src[hidden]{display:none}'
      + '.pn-cite{font-size:.9em;color:var(--ink-2)}.pn-msg{color:var(--warn)}'
      + '.pn-guess{min-height:15em}.pn-guess .pg-guess{padding:.6em .4em}.pn-verdict{text-align:center;margin:.4em 0 0;min-height:3em}'
      + '.pn-guess .btn:disabled{opacity:.5;cursor:default}.pn-guess .btn[aria-pressed=true]{opacity:1;background:color-mix(in srgb,var(--c) 18%,var(--surface));font-weight:700}'
      + '.pn-verdict b.ok{color:var(--good)}.pn-verdict b.no{color:var(--warn)}'
      + '@media (max-width:760px){.pg-stage.pn-stage,.pg-stage.pn-stage.pn-scn,.pg-stage.pn-mix{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}.pg-stage>.pg-cv.pn-u{min-height:0;height:78vw}.pg-stage>.pg-cv.pn-l{min-height:0;height:72vw}.pg-stage>.pg-cv.pn-cmp{min-height:0;height:112vw}.pn-scnbar .pg-vs .btn{flex:1 1 100%}}';
    document.head.appendChild(s);
  }

  PG.register('pinn', function (body, api) {
    const Q = api.params, HAS_DATA = !!(PG.data && window.PGA.data);
    const st = Object.assign(A.settings(Q), {
      mx: MIXES.some(m => m[0] === Q.mx) ? Q.mx : 'classic',
      d: HAS_DATA && (Q.d === 'own' || Q.d === 'spring') ? Q.d : 'sim',
      lo: LOWER[Q.lo] ? Q.lo : null,
      show: { exact: Q.ex !== '0', colloc: true },
      rev: -1, guess: null, score: [0, 0], scn: null, sv: -1
    });
    if (!st.lo) st.lo = st.pr === 'inv' ? 'c' : 'res';
    let R = null, hist = [], EXT = null, extMsg = '', dead = false, finishT = 0, playT = 0, tSel = 0.5;
    // the runs of the open scenario, one per version, for the random start runSeed; noScen: settings are being set by a scenario
    let scBar = null, runs = {}, runSeed = 1, cmpT = 0, noScen = false;
    const KEYS = ['pr', 'lamI', 'nc', 'nd', 'reach', 'noise', 'cr', 'ca', 'k'];

    /* ---------- layout ---------- */
    const L = PG.layout(body); body.classList.add('pn-lab');
    const grow = PG.grow(body, { stick: st.mx === 'classic' });
    const modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));

    const gProb = PG.ui.group(L.rail, 'Problem', { lead: true });
    const segProb = PG.ui.seg(gProb, { label: '', value: st.pr, options: [['fwd', 'Forward', 'The damping c = 3 is known; find the motion'], ['inv', 'Inverse', 'The damping is unknown; learn it from the measurements']], onChange: v => setProblem(v) });
    const probNote = PG.ui.note(gProb, '');

    const gRun = PG.ui.group(L.rail, 'Run · train', { run: true });
    const run = PG.runner(gRun, {
      playLabel: 'Train', stepLabel: 'Step', speeds: SPEEDS, speed: 1,
      step: () => {
        if (st.mx === 'guess' && st.guess == null && !A.finished(R)) { guessNudge(); return false; }
        if (A.finished(R)) return false;
        advance(CHUNK);
        return !A.finished(R);
      },
      reset: () => newRun(),
      toEnd: () => finishAsync(),
      draw: () => { drawAll(); paintRun(); insp.refresh(); if (A.finished(R)) reveal(); },   // Step never calls done
      done: () => { paintRun(); reveal(); },
      visible: () => !!L.stage.offsetParent
    });
    const met = PG.ui.metrics(gRun, ['Steps', 'A', 'B']);
    const runNote = PG.ui.note(gRun, '');
    PG.ui.buttons(gRun, [{ label: 'New start', title: 'Other random start weights, and other noise in the made-up measurements', onClick: () => { st.sd = st.sd % 99 + 1; newRun(); } }]);
    const seedNote = PG.ui.note(gRun, '');

    const gA = PG.ui.group(L.rail, 'Data only', { ab: 'A', color: 'orange' });
    PG.ui.note(gA, 'Learns from the measurements alone: it pays only for missing them.');
    const gB = PG.ui.group(L.rail, 'With physics', { ab: 'B', color: 'blue' });
    const sLam = PG.ui.slider(gB, { label: 'Physics weight λ', min: 0, max: 5, value: st.lamI, fmt: i => (A.LAMS[i] === 0 ? '0 (off)' : String(A.LAMS[i])), onChange: v => { st.lamI = v; newRun(); } });
    const sNc = PG.ui.slider(gB, { label: 'Collocation points', min: 2, max: 80, value: st.nc, onChange: v => { st.nc = v; newRun(); } });
    const sCr = PG.ui.slider(gB, { label: 'Checked up to t', min: 0.1, max: 1, step: 0.02, value: st.cr, fmt: v => v.toFixed(2) + ' s', onChange: v => { st.cr = v; newRun(); } });
    const sCa = PG.ui.slider(gB, { label: 'Damping c it is told', min: 0, max: 12, step: 0.5, value: st.ca, fmt: v => (v === P.C ? '3 (right)' : String(v)), onChange: v => { st.ca = v; newRun(); } });
    const bNote = PG.ui.note(gB, ''); bNote.classList.add('pn-n2');

    const gData = PG.ui.group(L.rail, 'Measurements');
    let selData = null;
    const SAMPLES = [{ id: 'spring', name: 'A different spring (made up)', file: 'data:text/csv;charset=utf-8,' + encodeURIComponent(A.springCSV()), about: '40 noisy readings over 0.8 s, centimeters; damping and stiffness unknown to the lab',
      cite: 'Simulated for this lab: c = 5 per second, k = 400 per second squared, released from 2.5 cm at rest, with noise. Learn c and compare.', spec: { label: 1, x: 0 } }];
    if (HAS_DATA) selData = PG.ui.select(gData, { label: 'Source', value: st.d, options: [['sim', 'The spring of section 9.4'], ['spring', 'A different spring (made up)'], ['own', 'Your data (paste or upload)…']], onChange: v => pickData(v) });
    const srcCard = PG.el(gData, 'div', 'pn-src'); srcCard.hidden = true;
    const sNd = PG.ui.slider(gData, { label: 'Measurements', min: 2, max: 30, value: st.nd, onChange: v => { st.nd = v; newRun(); } });
    const sReach = PG.ui.slider(gData, { label: 'Measured up to t', min: 0.1, max: 1, step: 0.02, value: st.reach, fmt: v => v.toFixed(2) + ' s', onChange: v => { st.reach = v; newRun(); } });
    const sNoise = PG.ui.slider(gData, { label: 'Noise σ (typical error)', min: 0, max: 0.3, step: 0.01, value: st.noise, fmt: v => v.toFixed(2), onChange: v => { st.noise = v; newRun(); } });
    const segK = PG.ui.seg(gData, { label: 'Stiffness k of the spring', value: String(st.k), options: ['100', '225', '400', '900'].map(k => [k, k, 'A stiffer spring swings faster']), onChange: v => { st.k = +v; newRun(); } });
    if (HAS_DATA) PG.ui.buttons(gData, [{ label: 'Your data…', primary: true, title: 'Paste or upload a table with a time column and a displacement column', onClick: () => openData() }, { label: 'Download CSV', title: 'Save the measurements as a table', onClick: () => exportCSV() }]);

    const gShow = PG.ui.group(L.rail, 'Show');
    const segLo = PG.ui.seg(gShow, { label: 'Second chart', value: st.lo, options: [['res', 'Residual', 'Where each network breaks the equation'], ['err', 'Error', 'The error during training'], ['c', 'Damping c', 'The damping estimate during training']], onChange: v => { st.lo = v; save(); drawAll(); } });
    const chkEx = PG.ui.check(gShow, { label: 'Exact motion (dashed)', value: st.show.exact, onChange: v => { st.show.exact = v; save(); drawAll(); } });
    PG.ui.check(gShow, { label: 'Collocation points ▲', value: st.show.colloc, onChange: v => { st.show.colloc = v; drawAll(); } });

    /* ---------- stage ---------- */
    // cvU the motion, cvS the loss, cvL the second chart, cvC the versions of a scenario
    let cvU = null, cvS = null, cvL = null, cvC = null, diag = null, offs = [];
    const offAll = () => { offs.forEach(f => f()); offs = []; };
    function buildStage() {
      offAll(); cvC = null;
      [...L.stage.children].forEach(c => { if (!c.classList.contains('pgd-ov')) c.remove(); });
      L.stage.className = 'pg-stage ' + (st.mx === 'classic' ? 'pn-stage' : 'pn-mix');
      if (st.mx === 'classic') {
        cvC = PG.canvas(L.stage, { label: 'The versions of the scenario side by side', cls: 'pn-cmp pn-wide' });
        offs.push(PG.pointer(cvC.el, { hover: p => { cvC.el.title = cmpAt(p) == null ? '' : 'Show this version'; }, leave: () => {}, click: p => { const i = cmpAt(p); if (i != null) applyScen(st.scn, i); } }));
        cvC.el.addEventListener('keydown', e => { const s = curS(), d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (!s || !d) return; e.preventDefault(); applyScen(s.key, (Math.max(0, st.sv) + d + s.variants.length) % s.variants.length); });
      }
      cvU = PG.canvas(L.stage, { label: 'Displacement against time', cls: 'pn-u pn-wide' });
      cvS = PG.canvas(L.stage, { label: 'Loss during training', cls: 'pn-l' });
      cvL = PG.canvas(L.stage, { label: 'Second chart', cls: 'pn-l' });
      stageScen();
      diag = null;
      if (st.mx !== 'classic') {
        diag = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => { if (st.mx === 'loss') insp.hover(id && id.startsWith('pn') ? { kind: 'box', id: id.slice(2) } : null); } });
        diag.addEventListener('click', onPanelBtn);
      }
      [[cvU, pickU], [cvS, p => pickSteps(cvS, p)], [cvL, pickL]].forEach(([c, pick]) => offs.push(PG.pointer(c.el, { hover: p => insp.hover(pick(p)), leave: () => insp.hover(null), click: p => { const s = pick(p); if (s && s.kind === 't') tSel = s.t; insp.toggle(s); drawAll(); } })));
      [cvU, cvS, cvL].forEach(c => PG.keys(c.el));
      cvU.el.addEventListener('keydown', onKey); cvS.el.addEventListener('keydown', onStepKey); cvL.el.addEventListener('keydown', e => (st.lo === 'res' ? onKey(e) : onStepKey(e)));
    }
    function onKey(e) {
      if (e.key === 'Escape' && insp.pinned) { insp.pin(null); drawAll(); return; }
      const d = { ArrowRight: 0.01, ArrowLeft: -0.01, ArrowUp: 0.05, ArrowDown: -0.05 }[e.key];
      if (d == null && e.key !== 'Enter') return;
      e.preventDefault();
      if (d != null) tSel = Math.max(0, Math.min(1, Math.round((tSel + d) * 100) / 100));
      insp.pin({ kind: 't', id: 't', t: tSel }); drawAll();
    }
    // the charts over training: the arrow keys move a marker along the steps done so far
    function onStepKey(e) {
      if (e.key === 'Escape' && insp.pinned) { insp.pin(null); drawAll(); return; }
      const d = { ArrowRight: 1, ArrowLeft: -1, ArrowUp: 10, ArrowDown: -10 }[e.key]; if (d == null && e.key !== 'Enter') return;
      e.preventDefault(); const p = insp.pinned, i = p && p.kind === 'it' ? p.i : hist.length - 1, n = Math.max(0, Math.min(hist.length - 1, i + (d || 0)));
      insp.pin({ kind: 'it', id: 'it' + n, i: n }); drawAll();
    }

    /* ---------- runs ---------- */
    const inv = () => st.pr === 'inv';
    const ext = () => st.d !== 'sim' && EXT;
    function newRun() {
      stopAll();
      R = A.setup(Object.assign(A.runOpts(st), { ext: ext() ? EXT.prep : null }));
      hist = []; recordOf(R, hist);
      if (insp.pinned && insp.pinned.kind === 'it') insp.pin(null);
      matchScen(); if (runSeed !== st.sd) { runs = {}; runSeed = st.sd; }
      if (curS() && st.sv >= 0) runs[st.sv] = { R, hist };
      if (st.mx === 'guess') { st.guess = null; }
      refresh();
    }
    function refresh() { syncRail(); save(); paintGuess(); drawAll(); paintRun(); insp.refresh(); paintScen(); }
    // one record of a run: the parts of every loss, every error (made-up springs only) and the damping estimate
    function recordOf(r, H) {
      const h = { it: r.nets[0].it, n: r.nets.map((net, i) => A.terms(net, r, i)), e: r.ext ? null : r.nets.map(net => A.exactRMSE(net, r)) };
      if (r.problem === 'inv') h.c = r.nets[0].cc;
      H.push(h);
    }
    function advanceOf(r, H, n) {
      let left = n;
      while (left > 0 && !A.finished(r)) {
        const to = Math.min(left, HIST - (r.nets[0].it % HIST));
        left -= A.train(r, to);
        if (r.nets[0].it % HIST === 0) recordOf(r, H);
      }
    }
    const advance = n => advanceOf(R, hist, n);

    /* ---------- scenarios: ready-made settings, each with a few versions to compare ---------- */
    const curS = () => A.scenario(st.scn), setOf = (s, i) => A.settings(A.scenarioSet(s, i));
    const cmpAt = p => { const m = cvC && cvC.map; if (!m) return null; const i = m.findIndex(q => p.x >= q.x && p.x < q.x + q.w && p.y >= q.y && p.y < q.y + q.h); return i < 0 ? null : i; };
    // which version do the settings match? The other problem or your own table end the scenario. The random start is free
    function matchScen() {
      const s = curS(); if (!s || noScen) return;
      const m = ext() || st.d !== 'sim' ? null : PG.matchScenario(s, st, { set: setOf, data: ['pr'], keys: KEYS, cur: st.sv });
      if (m == null) dropScen(); else st.sv = m;
    }
    function stageScen() { const on = !!curS() && st.mx === 'classic'; if (cvC) cvC.wrap.hidden = !on; L.stage.classList.toggle('pn-scn', on); grow.stick(st.mx === 'classic' && !on); }
    function stopCompare() { clearTimeout(cmpT); cmpT = 0; if (scBar) scBar.busy(''); }
    function dropScen() { stopCompare(); st.scn = null; st.sv = -1; runs = {}; stageScen(); if (scBar) scBar.paint(); }
    function leaveScen() { dropScen(); save(); drawAll(); }
    // keep: link parameters that do not belong to the scenario (an open link brings them along)
    function applyScen(key, vi, keep) {
      const s = A.scenario(key); if (!s) return;
      const again = st.scn === key; stopAll(); if (!again) runs = {};
      if (st.mx === 'guess') { st.mx = 'classic'; modeBar.set('classic'); buildStage(); }
      if (keep && keep.sd != null) st.sd = A.settings(keep).sd;
      const n = setOf(s, vi); KEYS.forEach(k => { st[k] = n[k]; });
      Object.assign(st, { scn: key, sv: vi, d: 'sim' }); EXT = null; extMsg = ''; if (selData) selData.set('sim', true);
      if (!again) { st.lo = keep && LOWER[keep.lo] ? keep.lo : s.lo; if (insp.pinned) insp.pin(null); }
      syncControls(); stageScen();
      const old = runSeed === st.sd ? runs[vi] : null;
      if (old) { R = old.R; hist = old.hist; if (insp.pinned && insp.pinned.kind === 'it' && insp.pinned.i >= hist.length) insp.pin(null); refresh(); }
      else { noScen = true; newRun(); noScen = false; }
      if (diag) paintDiag();
    }
    // every control shows the settings again after a scenario changed them
    function syncControls() {
      segProb.set(st.pr, true); sLam.set(st.lamI, true); sNc.set(st.nc, true); sCr.set(st.cr, true); sCa.set(st.ca, true);
      sNd.set(st.nd, true); sReach.set(st.reach, true); sNoise.set(st.noise, true); segK.set(String(st.k), true); segLo.set(st.lo, true);
    }
    const er = e => (e < 0.0995 ? e.toFixed(3) : F(e, 2));
    function resultTxt(s, i) {
      const r = runs[i], it = r ? r.R.nets[0].it : 0; if (!it) return 'not trained';
      if (!A.finished(r.R)) return `${Math.round(100 * it / A.STEPS)}% trained`;
      const h = r.hist[r.hist.length - 1]; return h.c != null ? `c = ${F(h.c, 2)}` : `A ${er(h.e[0])} B ${er(h.e[1])}`;
    }
    function paintScen() { if (!scBar) return; scBar.paint(); const s = curS(); if (s) scBar.results(i => resultTxt(s, i)); }
    // train every version to the end from the same random start, in small pieces so the page stays alive
    function compareAll() {
      const s = curS(); if (!s || cmpT) return;
      stopAll(); if (st.sv < 0) applyScen(s.key, 0);
      scBar.busy('Training…'); let i = 0, drawn = 0;
      const go = () => {
        if (dead) return;
        const r = runs[i] || (runs[i] = (() => { const q = { R: A.setup(A.runOpts(Object.assign(setOf(s, i), { sd: st.sd }))), hist: [] }; recordOf(q.R, q.hist); return q; })());
        const t0 = performance.now(); while (!A.finished(r.R) && performance.now() - t0 < 24) advanceOf(r.R, r.hist, CHUNK);
        if (A.finished(r.R)) i++;
        if (t0 - drawn > 200 || i >= s.variants.length) { drawn = t0; drawAll(); paintRun(); paintScen(); }
        if (i < s.variants.length) cmpT = setTimeout(go, 0); else { stopCompare(); refresh(); }
      };
      cmpT = setTimeout(go, 30);
    }
    function buildScen() {
      scBar = PG.scenarios(body, {
        list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: (k, i) => applyScen(k, i), leave: leaveScen,
        compare: () => 'Train every version for 30,000 steps and show the results side by side (a few seconds)', onCompare: compareAll,
        free: ['Every setting is yours. Or pick a scenario: it sets everything for one idea, with three versions to compare.', 'Compare all trains the three versions one after the other. Their results stay side by side.'],
        changed: 'You changed a setting. Compare with the versions above, or click one to go back to it.'
      });
      scBar.el.classList.add('pn-scnbar');
    }
    // reduced motion: train to the end in slices, without drawing each one
    function finishAsync() {
      clearTimeout(finishT);
      if (st.mx === 'guess' && st.guess == null) { guessNudge(); return; }
      const slice = () => {
        if (dead) return;
        const t0 = performance.now();
        do advance(CHUNK); while (!A.finished(R) && performance.now() - t0 < 14);
        run.info(`Training… ${Math.round(100 * R.nets[0].it / A.STEPS)} %`);
        if (A.finished(R)) { drawAll(); paintRun(); insp.refresh(); reveal(); return; }
        finishT = setTimeout(slice, 0);
      };
      finishT = setTimeout(slice, 0);
    }
    function stopAll() { run.stop(); clearTimeout(finishT); clearTimeout(playT); stopReplay(); stopCompare(); }

    function setProblem(v) {
      if (v === st.pr) return;
      if (v === 'fwd' && st.d !== 'sim') { st.d = 'sim'; EXT = null; if (selData) selData.set('sim', true); extMsg = 'The forward problem needs the damping to be known, so the lab went back to the spring of section 9.4.'; }
      st.pr = v;
      // each problem opens on the settings of its 9.4 playground
      if (v === 'inv') { st.nd = 15; st.reach = 1; st.noise = 0.05; st.lo = 'c'; if (st.lamI === 0) st.lamI = 4; }
      else { st.nd = 10; st.reach = 0.36; st.noise = 0; st.lo = 'res'; }
      syncControls();
      insp.pin(null); newRun(); if (diag) paintDiag();
    }
    // the diagram keeps the run and the scenario; a guess starts a new run, in free play
    function setMix(v) {
      const g = v === 'guess' || st.mx === 'guess';
      stopAll(); st.mx = v; st.rev = -1; st.guess = null; modeBar.set(v); if (v === 'guess') dropScen();
      insp.pin(null); buildStage(); if (g) newRun(); else refresh(); if (diag) paintDiag();
    }

    /* ---------- rail ---------- */
    function syncRail() {
      segProb.set(st.pr, true);
      probNote.innerHTML = inv()
        ? (ext() ? `Your measurements; the damping is learned, the stiffness read from the zero crossings.` : 'The damping c is unknown (the lab starts it at 0). The network learns it together with the motion.')
        : st.ca === P.C ? 'The damping c = 3 is known. Find the motion from a few measurements.' : `The spring has the damping 3, but B is told c = ${st.ca}. Find the motion.`;
      gA.hidden = inv();
      PG.ui.abHead(gB, inv() ? null : 'B', inv() ? 'Physics-informed network' : 'With physics', 'blue');
      sLam.el.querySelector('label').textContent = 'Physics weight λ';
      sCa.el.hidden = inv();
      bNote.innerHTML = inv()
        ? (st.lamI === 0 ? 'λ = 0 would leave c without any gradient (only the equation mentions it), so the inverse problem uses λ = 0.001 instead.' : 'Pays for the measurements, plus λ times the equation residual at the collocation points' + (R && R.ic ? ' and the start conditions.' : '.'))
        : (st.lamI === 0 ? 'λ = 0: the physics is off, so B is the same network as A and they draw on top of each other.' : 'Pays for the measurements, plus λ times the equation residual at the collocation points and the start conditions u(0) = 1, u′(0) = 0.');
      const own = !!ext();
      sNd.el.hidden = sReach.el.hidden = sNoise.el.hidden = segK.el.hidden = own;
      chkEx.el.hidden = own;
      segLo.el.querySelector('[data-v="c"]').hidden = !inv(); segLo.el.querySelector('[data-v="err"]').hidden = own;
      if (!inv() && st.lo === 'c') { st.lo = 'res'; segLo.set('res', true); }
      if (own && st.lo === 'err') { st.lo = 'c'; segLo.set('c', true); }
      seedNote.textContent = `Random start ${st.sd}`;
      paintSrc();
    }
    function paintSrc() {
      const own = ext();
      srcCard.hidden = !own && !extMsg;
      if (!own) { srcCard.innerHTML = extMsg ? `<span class="pn-msg">${esc(extMsg)}</span>` : ''; extMsg = ''; return; }
      const p = EXT.prep, m = EXT.meta;
      srcCard.innerHTML = `<span><b>${esc(m.name)}</b>: ${p.t.length} rows, time ${esc(EXT.names[0])} from ${F(p.t0, 3)} to ${F(p.t0 + p.S, 3)}, displacement ${esc(EXT.names[1])} up to ${F(p.M, 3)} in size.</span>`
        + `<span>${p.crossings} zero crossings → stiffness k ≈ ${F(A.unscaleK(p.k, p.S), 3)} (per time unit squared). The damping is learned.</span>`
        + p.notes.map(n => `<span class="pn-msg">${esc(n)}</span>`).join('')
        + (m.cite ? `<span class="pn-cite">${m.cite}</span>` : '')
        + (extMsg ? `<span class="pn-msg">${esc(extMsg)}</span>` : '');
      extMsg = '';
    }
    function paintRun() {
      if (!R) return;
      const it = R.nets[0].it, a = R.nets[0];
      const lab = gRun.querySelectorAll('.pg-mt span');
      if (inv()) {
        lab[1].textContent = ext() ? 'Damping c (yours)' : 'Damping c (true 3)'; lab[2].textContent = ext() ? 'Fit error (RMS)' : 'Error (RMS)';
        met.set(it.toLocaleString('en-US'), it ? F(ext() ? A.unscaleC(a.cc, EXT.prep.S) : a.cc, ext() ? 3 : 2) : '0', it ? F(ext() ? A.dataRMSE(a, R.data) * EXT.prep.M : A.exactRMSE(a, R), 3) : '–');
      } else {
        lab[1].textContent = 'Error A'; lab[2].textContent = 'Error B';
        met.set(it.toLocaleString('en-US'), it ? F(A.exactRMSE(R.nets[0], R), 3) : '–', it ? F(A.exactRMSE(R.nets[1], R), 3) : '–');
      }
      const done = A.finished(R);
      run.info(done ? `Done: ${A.STEPS.toLocaleString('en-US')} steps.` : it ? `${it.toLocaleString('en-US')} of ${A.STEPS.toLocaleString('en-US')} steps` : 'Untrained. Each Step is 100 Adam steps.');
      runNote.innerHTML = inv()
        ? (ext() ? 'Error is the root-mean-square (RMS) distance from your measurements, in your units.' : 'Error is the root-mean-square (RMS) distance from the exact motion over the whole second.')
        : 'Errors are the root-mean-square (RMS) distance of A and B from the exact motion over the whole second, not just where you measured.';
    }

    /* ---------- drawing ---------- */
    const box = (w, h, small) => ({ l: small ? 46 : 44, r: w - 14, t: small ? 26 : 34, b: h - (small ? 24 : 26) });
    // the plot reaches from −lo to hi, each the smallest of these that holds the networks' curves now (A can overshoot far beyond ±1)
    const YS = [1.6, 2.4, 3.2, 4.8, 8, 16], M = 240, yMax = v => YS.find(y => v <= y - 0.05) || YS[YS.length - 1];
    const tLab = (t, d) => (ext() ? F(EXT.prep.t0 + t * EXT.prep.S, 3) : t.toFixed(d || 1) + (t === 1 || d ? ' s' : ''));
    function drawAll() { if (!cvU || !R) return; drawCmp(); drawU(); drawS(); drawL(); if (diag && st.mx === 'loss') paintDiag(); }
    // thin grid lines with their labels at the left: L = [[value, text], …]
    const grid = (ctx, C, b, Y, L) => L.forEach(([v, t]) => { ctx.strokeStyle = PG.rgba(C.line, 0.85); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(b.l, Y(v)); ctx.lineTo(b.r, Y(v)); ctx.stroke(); if (t) PG.text(ctx, t, b.l - 6, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); });
    const poly = (ctx, pts, color, lw, dash) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineJoin = 'round'; ctx.setLineDash(dash || []); ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); ctx.restore(); };
    // the plot starts and ends of a clipped drawing
    const clipTo = (ctx, b, g) => { ctx.save(); ctx.beginPath(); ctx.rect(b.l - 1, b.t - 3, b.r - b.l + 5, b.b - b.t + 6); ctx.clip(); g(); ctx.restore(); };
    const pow10 = e => '10' + String(e).replace('-', '⁻').replace(/\d/g, d => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]);
    const sci = v => (v === 0 ? '0' : v >= 0.0995 ? F(v, 2) : v >= 0.00095 ? F(v, 3) : (e => `${F(v / 10 ** e, 0) === '10' ? '1' : F(v / 10 ** e, 0)}·${pow10(F(v / 10 ** e, 0) === '10' ? e + 1 : e)}`)(Math.floor(Math.log10(v))));
    // a chart over the 30,000 training steps on a log scale. S = [{ pts: [[step, value], …], color, dash, lw, name, mark }]
    function overSteps(c, C, title, S, o) {
      const { ctx, w, h } = c.fit(), b = { l: 44, r: w - 54, t: 48, b: h - 26 }; ctx.clearRect(0, 0, w, h);
      const vals = S.flatMap(s => s.pts.map(p => p[1])).filter(v => v > 0 && isFinite(v)); let lo = o.lo, hi = o.hi;
      vals.forEach(v => { const q = Math.log10(v); lo = Math.min(lo, Math.floor(q)); hi = Math.max(hi, Math.ceil(q - 1e-9)); }); lo = Math.max(lo, -9);
      const X = it => b.l + (b.r - b.l) * it / A.STEPS, Y = v => b.t + (b.b - b.t) * (hi - Math.max(lo, Math.log10(Math.max(1e-12, v)))) / (hi - lo), few = Math.max(1, Math.ceil((hi - lo) / Math.max(2, Math.floor((b.b - b.t) / 24))));
      grid(ctx, C, b, Y, Array.from({ length: hi - lo + 1 }, (_, i) => [10 ** (lo + i), i % few ? '' : lo + i === 0 ? '1' : lo + i === 1 ? '10' : lo + i === -1 ? '0.1' : pow10(lo + i)]));
      (w < 300 ? [0, 15000, 30000] : [0, 10000, 20000, 30000]).forEach((it, i, l) => PG.text(ctx, it.toLocaleString('en-US'), X(it), b.b + 13, { C, size: 11, align: i === l.length - 1 ? 'center' : i ? 'center' : 'left', color: C.ink2 }));
      PG.text(ctx, title, 8, 12, { C, size: 12, bold: true });
      const a = insp.active(), at = a && a.kind === 'it' ? hist[a.i] : null;
      if (at) poly(ctx, [[X(at.it), b.t], [X(at.it), b.b]], C.gold, 2);
      clipTo(ctx, { l: b.l, r: b.r, t: b.t, b: b.b }, () => S.forEach(s => poly(ctx, s.pts.map(p => [X(p[0]), Y(p[1])]), s.color, s.lw || 2.2, s.dash)));
      // legend on the second row, and the last value of every curve at its end (pushed apart where they are close)
      let lx = 8; ctx.font = `600 11px ${C.font}`; const nm = S.filter(s => s.name), gapL = Math.max(4, Math.min(9, (w - 12 - nm.reduce((q, s) => q + 19 + ctx.measureText(s.name).width, 0)) / Math.max(1, nm.length - 1)));   // closer together where the chart is narrow
      nm.forEach(s => { poly(ctx, [[lx, 30], [lx + 15, 30]], s.color, 2.6, s.dash); PG.text(ctx, s.name, lx + 19, 30, { C, size: 11 }); lx += 19 + gapL + ctx.measureText(s.name).width; });
      const E = S.filter(s => s.pts.length).map(s => { const p = s.pts[s.pts.length - 1]; return { s, p, y: Y(p[1]) }; }).sort((q, r) => q.y - r.y); let last = b.t - 14;
      E.forEach(e => { e.ty = Math.max(e.y, last + 13); last = e.ty; }); const over = last - (b.b + 2); if (over > 0) for (let i = E.length - 1, lim = b.b + 2; i >= 0; i--) { E[i].ty = Math.min(E[i].ty, lim); lim = E[i].ty - 13; }
      E.forEach(({ s, p, y, ty }) => { PG.marker(ctx, X(p[0]), y, 3.6, s.mark || 0, s.color, C.surface, 1); const end = X(p[0]) + 8 + 46 <= w ? X(p[0]) + 8 : w - 46; PG.text(ctx, sci(p[1]), end, ty, { C, size: 11, bold: true, color: s.color, halo: true }); });
      if (at) S.forEach(s => { const q = s.pts.find(p => p[0] === at.it); if (q) PG.marker(ctx, X(at.it), Y(q[1]), 4.6, 0, s.color, C.ink, 1.5); });
      c.map = { b, kind: 'it' };
    }
    // the loss of the run on the page, term by term
    function drawS() {
      if (!cvS || !cvS.visible() || !R) return; const C = PG.col(), one = !(R.lam > 0), g = (i, k) => hist.map(q => [q.it, q.n[i][k]]);
      const S = inv() ? [{ pts: g(0, 'L'), color: C.blue, lw: 2.8, name: 'total' }, { pts: g(0, 'Ld'), color: C.gold, name: 'data', dash: [2, 3], mark: 1 }, { pts: g(0, 'Lr'), color: C.teal, name: 'equation', dash: [6, 3], mark: 2 }]
        : [{ pts: g(0, 'L'), color: C.orange, lw: 2.6, name: one ? 'A and B' : 'A' }].concat(one ? [] : [{ pts: g(1, 'L'), color: C.blue, lw: 2.8, name: 'B' }, { pts: g(1, 'Lr'), color: C.teal, name: 'B: equation', dash: [6, 3], mark: 2 }], [{ pts: g(0, 'Lr'), color: C.rose, name: 'A: equation', dash: [2, 3], mark: 1 }]);
      overSteps(cvS, C, 'Loss during training, log scale', S, { lo: -4, hi: 0 });
      cvS.el.setAttribute('aria-label', `Loss during training on a log scale, after ${R.nets[0].it} steps: ${S.map(s => `${s.name} ${sci(s.pts[s.pts.length - 1][1])}`).join(', ')}. Arrow keys move a marker along the steps.`);
    }
    // with a scenario: the motion every version ends with, next to each other
    function drawCmp() {
      const s = curS(); if (!s || !cvC || cvC.wrap.hidden || !cvC.visible()) return;
      const { ctx, w, h } = cvC.fit(), C = PG.col(), V = s.variants, narrow = w < 560, cols = narrow ? 2 : V.length, rows = Math.ceil(V.length / cols), L0 = 30, gx = narrow ? 8 : 12, top = 21, pw = (w - L0 - 8 - gx * (cols - 1)) / cols, ph = (h - top - 6) / rows, tick = (t, x, y, al) => PG.text(ctx, t, x, y, { C, size: 11, align: al || 'center', color: C.ink2 });
      ctx.clearRect(0, 0, w, h); PG.text(ctx, narrow ? 'Motion in each version (dashed: exact)' : `The motion each version ends with (dashed: exact), with ${inv() ? 'the damping c it found' : 'the error over the whole second'}`, 8, 11, { C, size: 12, bold: true });
      const RS = V.map((_, i) => (runs[i] ? runs[i].R : A.setup(A.runOpts(Object.assign(setOf(s, i), { sd: st.sd }))))), up = Math.max(1.3, ...RS.map(q => Math.max(...q.data.u) + 0.1)), dn = Math.max(1.15, ...RS.map(q => 0.1 - Math.min(...q.data.u)));   // noisy points stay inside
      cvC.map = V.map((v, i) => {
        const col = i % cols, row = Math.floor(i / cols), x = L0 + col * (pw + gx), y = top + row * ph, on = i === st.sv, hue = C[PG.SCN_COL[i]], r = runs[i], RR = RS[i], it = r ? RR.nets[0].it : 0, b = { l: x + 4, r: x + pw - 8, t: y + 46, b: y + ph - 24 };
        ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x - 3, y, pw + 4, ph - 3, 7); else ctx.rect(x - 3, y, pw + 4, ph - 3);
        ctx.fillStyle = PG.rgba(hue, on ? 0.1 : 0.03); ctx.fill(); ctx.strokeStyle = on ? hue : C.line; ctx.lineWidth = on ? 2 : 1; ctx.stroke();
        ctx.fillStyle = hue; ctx.fillRect(x + 4, y + 7, 4, 13); PG.text(ctx, v.name, x + 13, y + 14, { C, size: 12.5, bold: true });
        const X = t => b.l + (b.r - b.l) * t, Y = u => b.b - (b.b - b.t) * (u + dn) / (up + dn), n = 110, fn = g => Array.from({ length: n + 1 }, (_, k) => [X(k / n), Y(Math.max(-3, Math.min(3, g(k / n))))]);
        [-1, 0, 1].forEach(q => { poly(ctx, [[b.l, Y(q)], [b.r, Y(q)]], PG.rgba(C.line, 0.9), 1); if (!col) tick(String(q).replace('-', '−'), L0 - 7, Y(q), 'right'); });
        tick('0', b.l, b.b + 12, 'left'); tick('1 s', b.r, b.b + 12, 'right');
        const inverse = RR.problem === 'inv', law = RR.lam > 0;
        clipTo(ctx, b, () => {
          poly(ctx, fn(t => A.truth(t, RR)), C.ink2, 1.5, [5, 4]);
          if (it) { if (!inverse) poly(ctx, fn(t => P.evalNet(RR.nets[0], t)[0]), C.orange, 2); if (inverse || law) poly(ctx, fn(t => P.evalNet(RR.nets[RR.nets.length - 1], t)[0]), C.blue, 2.6, inverse ? [] : [9, 3]); }
        });
        if (law) RR.colloc.forEach(t => PG.marker(ctx, X(t), b.b - 1, RR.colloc.length > 30 ? 2 : 3.2, 2, C.blue));
        RR.data.t.forEach((t, k) => PG.marker(ctx, X(t), Y(RR.data.u[k]), RR.data.t.length > 20 ? 2.4 : 3, 0, C.ink, C.surface, 0.8));
        // the result under the name, each part with its marker
        let q = x + 8; const put = (t, cl, m) => { PG.marker(ctx, q, y + 32, 4, m, cl); PG.text(ctx, t, q + 8, y + 32, { C, size: 11.5, bold: true, color: cl }); ctx.font = `700 11.5px ${C.font}`; q += ctx.measureText(t).width + 22; };
        if (!it) tick('not trained', x + 8, y + 32, 'left');
        else { const H = r.hist[r.hist.length - 1]; if (inverse) put(`c = ${F(H.c, 2)}${pw > 170 ? ' (true: 3)' : ''}`, C.blue, 0); else { put(`A ${er(H.e[0])}`, C.orange, 0); put(`B ${er(H.e[1])}`, C.blue, 1); } }
        return { x, y, w: pw, h: ph };
      });
      cvC.el.setAttribute('aria-label', `The versions of “${s.name}” side by side: ${V.map((v, i) => `${v.name}: ${resultTxt(s, i)}`).join('; ')}. Left and right choose a version.`);
    }
    function drawU() {
      if (!cvU.visible() || !R) return;
      const C = PG.col();
      PG.key(cvU).set([{ s: 0, fill: C.ink, stroke: C.surface, t: 'measurement' }].concat(st.show.colloc && R.lam > 0 ? [{ s: 2, r: 4, fill: C.blue, t: 'collocation point: the equation is checked here' }] : []));
      const { ctx, w, h } = cvU.fit(), b = box(w, h);
      const cu = (inv() || !(R.lam > 0) ? [R.nets[0]] : [R.nets[0], R.nets[1]]).map(net => Array.from({ length: M + 1 }, (_, i) => P.evalNet(net, i / M)[0])), all = [].concat(...cu, Array.from(R.data.u)).filter(isFinite);
      const hi = yMax(Math.max(0, ...all)), lo = yMax(Math.max(0, ...all.map(v => -v)));
      const X = t => b.l + (b.r - b.l) * t, Y = u => b.t + (b.b - b.t) * (hi - Math.max(-2 * lo, Math.min(2 * hi, u))) / (hi + lo);
      ctx.clearRect(0, 0, w, h);
      // measured stretch
      if (!ext()) { ctx.fillStyle = PG.rgba(C.gold, C.dark ? 0.16 : 0.13); ctx.fillRect(X(0), b.t, X(st.reach) - X(0), b.b - b.t); PG.text(ctx, 'measured', X(st.reach) - 4, b.t + 10, { C, size: 11, align: 'right', color: C.ink2 }); }
      ctx.strokeStyle = C.line; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(b.l, Y(0)); ctx.lineTo(b.r, Y(0)); ctx.moveTo(b.l, b.t); ctx.lineTo(b.l, b.b); ctx.stroke();
      for (let k = 0; k <= 5; k++) PG.text(ctx, tLab(k / 5), X(k / 5), b.b + 13, { C, size: 11, align: k === 5 ? 'right' : 'center', color: C.ink2 });
      const ts = hi + lo > 13 ? 4 : hi + lo > 6.5 ? 2 : 1, us = []; for (let u = -Math.floor(lo / ts) * ts; u <= hi; u += ts) us.push(u);
      grid(ctx, C, b, Y, us.map(u => [u, (ext() ? F(u * EXT.prep.M, 2) : String(u)).replace('-', '−')]));
      for (let k = 1; k <= 5; k++) poly(ctx, [[X(k / 5), b.t], [X(k / 5), b.b]], PG.rgba(C.line, 0.6), 1);
      // selected time
      const a = insp.active();
      if (a && a.kind === 't') { ctx.save(); ctx.strokeStyle = C.purple; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(a.t), b.t); ctx.lineTo(X(a.t), b.b); ctx.stroke(); ctx.restore(); }
      const line = (v, color, wd, dash) => {   // v: the values at the M + 1 times
        ctx.save(); ctx.beginPath(); ctx.rect(b.l, b.t - 2, b.r - b.l, b.b - b.t + 4); ctx.clip();
        ctx.strokeStyle = color; ctx.lineWidth = wd; ctx.setLineDash(dash || []); ctx.beginPath();
        for (let i = 0; i <= M; i++) { const t = i / M, y = Y(v[i]); i ? ctx.lineTo(X(t), y) : ctx.moveTo(X(t), y); }
        ctx.stroke(); ctx.restore();
      };
      if (st.show.exact && !ext()) line(Array.from({ length: M + 1 }, (_, i) => A.truth(i / M, R)), C.ink2, 1.8, [6, 4]);
      if (st.show.colloc && R.lam > 0) { ctx.fillStyle = C.blue; R.colloc.forEach(t => { const x = X(t); ctx.beginPath(); ctx.moveTo(x, b.b - 7); ctx.lineTo(x - 4, b.b); ctx.lineTo(x + 4, b.b); ctx.closePath(); ctx.fill(); }); }
      if (inv()) line(cu[0], C.blue, 2.6);
      else { line(cu[0], C.orange, 2.4); if (R.lam > 0) line(cu[1], C.blue, 2.6, [9, 3]); }
      // measurements
      for (let i = 0; i < R.data.t.length; i++) {
        const on = a && a.kind === 'm' && a.i === i;
        ctx.beginPath(); ctx.arc(X(R.data.t[i]), Y(R.data.u[i]), on ? 6 : 4.2, 0, 7); ctx.fillStyle = C.ink; ctx.fill(); ctx.lineWidth = on ? 3 : 1.6; ctx.strokeStyle = on ? C.purple : C.surface; ctx.stroke();
      }
      if (a && a.kind === 'col') { const x = X(R.colloc[a.i]); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(x, b.b - 3, 7, 0, 7); ctx.stroke(); }
      // axis name, then the legend on the same row
      const uName = ext() ? `u (${EXT.names[1]})` : 'u';
      PG.text(ctx, uName, 6, 16, { C, size: 11, bold: true, color: C.ink2 });
      ctx.font = `700 11px ${C.font}`;
      let lx = Math.max(b.l + 4, 6 + ctx.measureText(uName).width + 14);
      if (!inv()) { PG.abBadge(ctx, 'A', lx, 16, C.orange, R.lam > 0 ? 'data only' : 'data only (B is the same)', { C }); lx += R.lam > 0 ? 112 : 200; if (R.lam > 0) { PG.abBadge(ctx, 'B', lx, 16, C.blue, 'with physics', { C }); lx += 128; } }
      else { ctx.strokeStyle = C.blue; ctx.lineWidth = 2.6; ctx.beginPath(); ctx.moveTo(lx, 16); ctx.lineTo(lx + 20, 16); ctx.stroke(); PG.text(ctx, 'network', lx + 26, 16, { C, size: 12, bold: true }); lx += 96; }
      if (st.show.exact && !ext() && w > 420) { ctx.save(); ctx.strokeStyle = C.ink2; ctx.setLineDash([6, 4]); ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(lx, 16); ctx.lineTo(lx + 22, 16); ctx.stroke(); ctx.restore(); PG.text(ctx, 'exact', lx + 28, 16, { C, size: 12, color: C.ink2 }); }
      cvU.el.setAttribute('aria-label', `Displacement against time: ${R.data.t.length} measurements${ext() ? '' : ', the exact motion dashed'}, ${inv() ? 'the network in blue' : 'network A (data only) in orange' + (R.lam > 0 ? ' and network B (with physics) in blue, dashed' : '')}, after ${R.nets[0].it} training steps. Arrow keys move a time marker; Enter explains it.`);
      cvU.map = { X, Y, b, ix: px => (px - b.l) / (b.r - b.l) };
    }
    function drawL() {
      if (!cvL.visible() || !R) return;
      const C = PG.col(), lo = st.lo;
      if (lo === 'err' && !ext()) {
        // the error of B, or of the one network, during training: the run on the page and every finished version of the scenario
        const S = kept().map(({ v, i, H }) => ({ pts: H.map(q => [q.it, q.e[q.e.length - 1]]), color: C[PG.SCN_COL[i]], dash: i === st.sv ? [] : [7, 3], lw: i === st.sv ? 3 : 2.2, name: v.name, mark: i % 3 })), own = hist.map(q => [q.it, q.e[q.e.length - 1]]), scn = !!S.length;
        if (!inv() && R.lam > 0 && !scn) S.unshift({ pts: hist.map(q => [q.it, q.e[0]]), color: C.orange, lw: 2.6, name: 'A: data only' });
        if (!scn || st.sv < 0) S.push({ pts: own, color: scn ? C.ink : C.blue, lw: 2.8, name: scn ? 'your settings' : inv() ? 'network' : R.lam > 0 ? 'B: with physics' : 'A and B' });
        overSteps(cvL, C, inv() ? 'Error during training, log scale' : scn ? 'Error of B during training, log scale' : 'Error during training, log scale', S, { lo: -3, hi: 0 });
        cvL.el.setAttribute('aria-label', `Error over the whole second during training, on a log scale: ${S.map(s => `${s.name} ${sci(s.pts[s.pts.length - 1][1])}`).join(', ')}. Arrow keys move a marker along the steps.`);
        return;
      }
      const { ctx, w, h } = cvL.fit(), b = lo === 'res' ? { l: 44, r: w - 12, t: 48, b: h - 26 } : { l: 34, r: w - 44, t: 48, b: h - 26 };
      ctx.clearRect(0, 0, w, h);
      cvL.map = { b, kind: lo === 'res' ? 'res' : 'it' };
      if (lo === 'res') {
        // the equation residual r(t) = (u'' + c u' + k u) / k of each network over the whole second
        const nets = inv() ? [[R.nets[0], C.blue, []]] : [[R.nets[0], C.orange, []]].concat(R.lam > 0 ? [[R.nets[1], C.blue, [9, 3]]] : []);
        const M = 200, rs = nets.map(([n]) => { const a = []; for (let i = 0; i <= M; i++) a.push(A.at(n, i / M, R).r); return a; });
        let top = 0.05; rs.forEach(a => a.forEach(v => { if (isFinite(v)) top = Math.max(top, Math.abs(v)); }));
        top = Math.min(top, 50);
        const X = t => b.l + (b.r - b.l) * t, Y = v => (b.t + b.b) / 2 - (b.b - b.t) / 2 * Math.max(-1, Math.min(1, v / top));
        const step = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20].find(q => top / q <= 2.6) || 50, L = []; for (let q = -Math.floor(top / step); q <= Math.floor(top / step); q++) L.push([q * step, q ? F(q * step, step < 0.1 ? 2 : step < 1 ? 1 : 0).replace('-', '−') : '0']);
        grid(ctx, C, b, Y, L); poly(ctx, [[b.l, Y(0)], [b.r, Y(0)]], C.slate, 1.4);
        nets.forEach(([, col, dash], j) => poly(ctx, rs[j].map((v, i) => [X(i / M), Y(v)]), col, 2.4, dash));
        if (R.lam > 0) { ctx.fillStyle = C.blue; R.colloc.forEach(t => { const x = X(t); ctx.beginPath(); ctx.moveTo(x, b.b - 5); ctx.lineTo(x - 3, b.b); ctx.lineTo(x + 3, b.b); ctx.closePath(); ctx.fill(); }); }
        const a = insp.active(); if (a && a.kind === 't') { ctx.save(); ctx.strokeStyle = C.purple; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(a.t), b.t); ctx.lineTo(X(a.t), b.b); ctx.stroke(); ctx.restore(); }
        PG.text(ctx, ['Residual r(t): how much each breaks the law', 'How much each breaks the law: r(t)'], 8, 12, { C, size: 12, bold: true });
        let lx = 8; (inv() ? [['network', C.blue, []]] : R.lam > 0 ? [['A', C.orange, []], ['B', C.blue, [9, 3]]] : [['A and B', C.orange, []]]).forEach(([t, cl, d]) => { poly(ctx, [[lx, 30], [lx + 18, 30]], cl, 2.6, d); PG.text(ctx, t, lx + 23, 30, { C, size: 11 }); ctx.font = `600 11px ${C.font}`; lx += 38 + ctx.measureText(t).width; });
        PG.text(ctx, '0 = obeys it', lx, 30, { C, size: 11, color: C.ink2 });
        [0, 0.5, 1].forEach((t, i) => PG.text(ctx, tLab(t), X(t), b.b + 13, { C, size: 11, align: ['left', 'center', 'right'][i], color: C.ink2 }));
        cvL.map.X = X; cvL.el.setAttribute('aria-label', 'Second chart: the equation residual of each network across time; zero means the network obeys the equation there.');
      } else {
        // the damping estimate every 100 steps, with every finished version of the scenario
        const un = v => (ext() ? A.unscaleC(v, EXT.prep.S) : v), ct = ext() ? null : P.C, K = kept(), scn = !!K.length;
        const S = K.map(({ v, i, H }) => ({ i, name: v.name, H, color: C[PG.SCN_COL[i]], dash: i === st.sv ? [] : [7, 3], lw: i === st.sv ? 3 : 2.2 })); if (!scn || st.sv < 0) S.push({ i: 0, name: scn ? 'your settings' : 'network', H: hist, color: scn ? C.ink : C.blue, lw: 2.8 });
        const all = S.flatMap(s => s.H.map(q => un(q.c))), hi = Math.max(ct ? 2 * ct : 1, ...all) * 1.04, low = Math.min(0, ...all), X = it => b.l + (b.r - b.l) * it / A.STEPS, Y = v => b.t + (b.b - b.t) * (hi - v) / (hi - low);
        const span = hi - low, step = [0.5, 1, 2, 3, 5, 10, 20, 50].find(q => span / q <= 5) || 100, L = []; for (let q = Math.ceil(low / step); q * step <= hi; q++) L.push([q * step, F(q * step, step < 1 ? 1 : 0).replace('-', '−')]);
        grid(ctx, C, b, Y, L);
        if (ct) { poly(ctx, [[b.l, Y(ct)], [b.r, Y(ct)]], C.ink2, 1.8, [6, 4]); PG.text(ctx, 'true c = 3', X(A.STEPS / 2), Y(ct) - 10, { C, size: 11, align: 'center', color: C.ink2, halo: true }); }
        const a = insp.active(), at = a && a.kind === 'it' ? hist[a.i] : null; if (at) poly(ctx, [[X(at.it), b.t], [X(at.it), b.b]], C.gold, 2);
        clipTo(ctx, b, () => S.forEach(s => poly(ctx, s.H.map(q => [X(q.it), Y(un(q.c))]), s.color, s.lw, s.dash)));
        (w < 300 ? [0, 15000, 30000] : [0, 10000, 20000, 30000]).forEach((it, i) => PG.text(ctx, it.toLocaleString('en-US'), X(it), b.b + 13, { C, size: 11, align: i ? 'center' : 'left', color: C.ink2 }));
        PG.text(ctx, 'Damping c during training' + (ext() ? ' (per time unit)' : ''), 8, 12, { C, size: 12, bold: true });
        let lx = 8; S.forEach(s => { poly(ctx, [[lx, 30], [lx + 15, 30]], s.color, 2.6, s.dash); PG.text(ctx, s.name, lx + 19, 30, { C, size: 11 }); ctx.font = `600 11px ${C.font}`; lx += 28 + ctx.measureText(s.name).width; });
        const E = S.map(s => { const q = s.H[s.H.length - 1]; return { s, q, y: Y(un(q.c)) }; }).sort((p, q) => p.y - q.y); let last = b.t - 14; E.forEach(e => { e.ty = Math.max(e.y, last + 13); last = e.ty; });
        E.forEach(({ s, q, y, ty }) => { PG.marker(ctx, X(q.it), y, 3.8, s.i % 3, s.color, C.surface, 1); PG.text(ctx, F(un(q.c), 2).replace('-', '−'), X(q.it) + 8, ty, { C, size: 11, bold: true, color: s.color, halo: true }); });
        if (at) PG.marker(ctx, X(at.it), Y(un(at.c)), 4.6, 0, S.find(s => s.H === hist).color, C.ink, 1.5);
        cvL.el.setAttribute('aria-label', 'Second chart: the damping estimate against training steps' + (ct ? ', with the true value 3 dashed: ' : ': ') + S.map(s => `${s.name} ${F(un(s.H[s.H.length - 1].c), 2)}`).join(', ') + '. Arrow keys move a marker along the steps.');
      }
    }
    // the versions of the open scenario that were trained, with their records
    function kept() { const s = curS(); return s && st.mx === 'classic' ? s.variants.map((v, i) => ({ v, i, H: runs[i] ? runs[i].hist : null })).filter(q => q.H && (q.H.length > 1 || q.i === st.sv)) : []; }
    function pickU(p) {
      const m = cvU && cvU.map; if (!m || !R) return null;
      for (let i = 0; i < R.data.t.length; i++) if (Math.hypot(m.X(R.data.t[i]) - p.x, m.Y(R.data.u[i]) - p.y) < 9) return { kind: 'm', id: 'm' + i, i };
      if (R.lam > 0 && st.show.colloc && p.y > m.b.b - 12 && p.y < m.b.b + 6) { let bi = -1, bd = 7; R.colloc.forEach((t, i) => { const d = Math.abs(m.X(t) - p.x); if (d < bd) { bd = d; bi = i; } }); if (bi >= 0) return { kind: 'col', id: 'c' + bi, i: bi }; }
      const t = m.ix(p.x); if (t < 0 || t > 1 || p.y < m.b.t || p.y > m.b.b) return null;
      const tt = Math.round(t * 100) / 100; return { kind: 't', id: 't' + tt, t: tt };
    }
    function pickL(p) {
      const m = cvL && cvL.map; if (!m) return null;
      if (m.kind === 'res') { const t = (p.x - m.b.l) / (m.b.r - m.b.l); if (t < 0 || t > 1) return null; const tt = Math.round(t * 100) / 100; return { kind: 't', id: 't' + tt, t: tt }; }
      return pickSteps(cvL, p);
    }
    // a step on a chart over training: the nearest record
    function pickSteps(c, p) {
      const m = c && c.map; if (!m || !hist.length || p.x < m.b.l - 4 || p.x > m.b.r + 4 || p.y < m.b.t || p.y > m.b.b) return null;
      const i = Math.max(0, Math.min(hist.length - 1, Math.round((p.x - m.b.l) / (m.b.r - m.b.l) * A.STEPS / HIST))); return { kind: 'it', id: 'it' + i, i };
    }

    /* ---------- Inspector ---------- */
    const insp = PG.inspector(L.insp, { explain, idle, same: (a, b) => a && b && a.kind === b.kind && a.id === b.id, onPin: () => drawAll() });
    const eqTex = () => (ext() ? 'u\'\' + c\\,u\' + k\\,u = 0' : `u'' + ${inv() ? 'c' : R.c}\\,u' + ${R.k}\\,u = 0`);
    const netTex = 'u_\\theta(t) = \\sum_{j=1}^{32} v_j \\tanh(w_j t + b_j) + c_0';
    function idle() {
      if (!R) return null;
      const it = R.nets[0].it;
      if (inv()) {
        const n = R.nets[0], tm = A.terms(n, R, 0), S = ext() ? EXT.prep.S : 1;
        return { kicker: 'Inverse problem', title: ext() ? 'Learn the damping of your spring' : 'Learn the damping from the measurements', color: C0('blue'),
          body: `A physics-informed neural network (PINN) is a network trained to fit the measurements <i>and</i> obey a known equation. Here the equation has an unknown number in it: the damping \\(c\\). It becomes one more parameter, learned by gradient descent alongside the weights, and only the equation term of the loss pulls on it. ${ext() ? `Time is rescaled to run from 0 to 1 (divided by ${F(S, 3)}), so the lab learns \\(cS\\) and reports \\(c\\).` : 'The start conditions u(0) = 1, u′(0) = 0 are known.'}`,
          tex: [eqTex(), `L = \\underbrace{\\tfrac1N\\textstyle\\sum_i (u_\\theta(t_i) - u_i)^2}_{\\text{data}} + \\lambda \\big(\\underbrace{\\tfrac1M\\textstyle\\sum_m r(\\tau_m)^2}_{\\text{equation}}${R.ic ? ' + L_{\\text{start}}' : ''}\\big)`],
          rows: [['Steps', it.toLocaleString('en-US')], ['Damping c now', F(ext() ? A.unscaleC(n.cc, S) : n.cc, 3) + (ext() ? '' : ' (true 3)')], ['Data term', F(tm.Ld, 4)], ['Equation term', F(tm.Lr, 4)], ['λ', String(R.lam)], ['Measurements N', R.data.t.length], ['Collocation points M', R.colloc.length]],
          foot: 'Hover or click the plot: a measurement, a collocation point ▲ at the bottom, or any time. Esc clears a pinned card.' };
      }
      const ta = A.terms(R.nets[0], R, 0), tb = A.terms(R.nets[1], R, 1);
      return { kicker: 'Forward problem', title: 'Two networks, the same measurements', color: C0('blue'),
        body: `Both networks have 32 tanh units and start from the same weights. <b>A</b> learns from the ${R.data.t.length} measurements only. <b>B</b> is a physics-informed neural network (PINN): it also pays, with weight \\(\\lambda\\), for breaking the equation at ${R.colloc.length} collocation points (times where the equation is checked; no measurement is needed there) and for missing the start conditions. Watch what each does to the right of the measured stretch.`,
        tex: [eqTex() + ',\\quad u(0)=1,\\; u\'(0)=0', netTex, `L_A = \\tfrac1N\\textstyle\\sum_i (u_\\theta(t_i)-u_i)^2`, `L_B = L_A + \\lambda\\,(L_{\\text{eq}} + L_{\\text{start}})`],
        rows: [['Steps', it.toLocaleString('en-US')], ['λ', String(R.lam)], ['A: data term', F(ta.Ld, 4)], ['A: equation (not trained on)', F(ta.Lr, 4)], ['B: data term', F(tb.Ld, 4)], ['B: equation term', F(tb.Lr, 4)], ['B: start term', F(tb.Lic, 4)], ['Error A / B', it ? `${F(A.exactRMSE(R.nets[0], R), 3)} / ${F(A.exactRMSE(R.nets[1], R), 3)}` : '–']],
        foot: 'Hover or click a picture: a measurement, a collocation point ▲ at the bottom, any time, or a training step in the charts. The networks are differentiated by hand (no automatic differentiation), as in section 9.4.' };
    }
    const C0 = n => `var(--p-${n})`;
    function explain(sel) {
      if (!R) return null;
      if (sel.kind === 'box') return boxCard(sel.id);
      if (sel.kind === 'it') {
        const h = hist[sel.i]; if (!h) return idle(); const p2 = v => sci(v), names = inv() ? ['network'] : R.lam > 0 ? ['A', 'B'] : ['A and B'];
        const rows = [['step', h.it.toLocaleString('en-US')], ['learning rate', F(P.lr(Math.max(1, h.it)), 5)]];
        names.forEach((n, i) => { const t = h.n[i]; rows.push([`${n}: data term`, p2(t.Ld)], [`${n}: equation term${t.lam > 0 ? '' : ' (not trained on)'}`, p2(t.Lr)]); if (t.lam > 0 && R.ic) rows.push([`${n}: start term`, p2(t.Lic)]); rows.push([`${n}: loss`, p2(t.L)]); if (h.e) rows.push([`${n}: error`, F(h.e[i], 3)]); });
        if (h.c != null) rows.push(['damping c', F(ext() ? A.unscaleC(h.c, EXT.prep.S) : h.c, 3)]);
        return { kicker: 'One moment of the training', title: `After ${h.it.toLocaleString('en-US')} steps`, color: C0('gold'), body: `The loss is what the training makes small. ${h.e ? 'The error compares the curve with the exact motion, which the training never sees.' : 'With your own table there is no exact motion to compare with.'}`, tex: inv() || R.lam > 0 ? 'L = L_{\\text{data}} + \\lambda\\,(L_{\\text{eq}}' + (R.ic ? ' + L_{\\text{start}}' : '') + ')' : 'L = L_{\\text{data}}', rows, foot: 'Arrow keys move the marker when a chart over training has the focus.' };
      }
      const nets = inv() ? [[R.nets[0], 'network', 'blue']] : [[R.nets[0], 'A (data only)', 'orange']].concat(R.lam > 0 ? [[R.nets[1], 'B (with physics)', 'blue']] : []);
      const uu = v => (ext() ? F(v * EXT.prep.M, 3) : F(v, 3));
      if (sel.kind === 'm') {
        const i = sel.i, t = R.data.t[i], u = R.data.u[i], N = R.data.t.length;
        const rows = [['time', tLab(t, 3)], ['measured', uu(u)]].concat(ext() ? [] : [['exact', F(A.truth(t, R), 3)]]);
        nets.forEach(([n, name]) => { const e = P.evalNet(n, t)[0] - u; rows.push([name, `${uu(P.evalNet(n, t)[0])} (error ${uu(e)}, adds ${F(e * e / N, 5)} to the data term)`]); });
        return { kicker: 'Measurement ' + (i + 1) + ' of ' + N, title: 'What the data term sees', color: C0('gold'),
          body: `Each measurement adds its squared error, divided by \\(N = ${N}\\), to the data term. ${ext() ? '' : st.noise > 0 ? `It carries noise of standard deviation ${st.noise.toFixed(2)}, so a network that hits it exactly is fitting the noise.` : 'It is exact here (no noise).'}`,
          tex: `\\tfrac1N (u_\\theta(t_i) - u_i)^2`, rows };
      }
      if (sel.kind === 'col' || sel.kind === 't') {
        const t = sel.kind === 'col' ? R.colloc[sel.i] : sel.t, nb = nets[nets.length - 1][0], a = A.at(nb, t, R), Mc = R.colloc.length;
        const kk = R.k, cv = a.c;
        const rows = [['time', tLab(t, 3)]].concat(ext() ? [] : [['exact u', F(A.truth(t, R), 3)]]);
        nets.forEach(([n, name]) => { const z = A.at(n, t, R); rows.push([name, `u = ${uu(z.u)}, r = ${F(z.r, 4)}`]); });
        return { kicker: sel.kind === 'col' ? `Collocation point ${sel.i + 1} of ${Mc}` : 'One time', title: sel.kind === 'col' ? 'Where the equation is checked' : 'The equation at one time', color: C0('blue'),
          body: `The network's derivatives come in closed form: \\(u_\\theta' = \\sum_j v_j w_j (1-s_j^2)\\) and \\(u_\\theta'' = \\sum_j v_j w_j^2 (-2 s_j)(1-s_j^2)\\), with \\(s_j = \\tanh(w_j t + b_j)\\). Plug them into the equation: the residual \\(r\\) is zero where the network obeys the physics. ${sel.kind === 'col' ? `Here it adds \\(\\lambda r^2/M\\) to ${inv() ? 'the' : "B's"} loss.` : 'This time is not a collocation point unless it is marked ▲; the residual can be anything between them.'} Values for ${inv() ? 'the network' : nets.length > 1 ? 'B' : 'A'}${ext() ? ', in scaled time and displacement' : ''}:`,
          tex: `r(t) = \\frac{u'' + c\\,u' + k\\,u}{k} = \\frac{${T(a.d2, 2)} + ${T(cv, 2)}\\cdot(${T(a.du, 3)}) + ${T(kk, 1)}\\cdot(${T(a.u, 5)})}{${T(kk, 1)}} = ${T(a.r, 4)}`,
          rows, foot: sel.kind === 't' ? 'Arrow keys move the time marker when the plot has the focus.' : '' };
      }
      return null;
    }

    /* ---------- Inside the loss: block diagram with Replay ---------- */
    const ORDER_F = ['t', 'net', 'der', 'data', 'res', 'ic', 'sum', 'adam'];
    const order = () => (inv() ? ['t', 'net', 'der', 'c', 'data', 'res'].concat(R && R.ic ? ['ic'] : [], ['sum', 'adam']) : ORDER_F);
    let replayT = 0;
    function stopReplay() { clearInterval(replayT); replayT = 0; }
    function paintDiag() {
      if (!diag) return;
      if (st.mx === 'guess') { paintGuess(); return; }
      const ord = order(), sel = insp.pinned && insp.pinned.kind === 'box' ? 'pn' + insp.pinned.id : null;
      const dim = new Set(st.rev >= 0 ? ord.slice(st.rev + 1) : []);
      const D = PG.dg({ sel, dim, prefix: 'pn' });
      const nb = inv() ? R.nets[0] : R.nets[1], tm = A.terms(nb, R, inv() ? 0 : 1);
      let s = '';
      s += D.edge(96, 70, 118, 70, true) + D.edge(222, 70, 244, 70, true);
      s += D.edge(340, 70, 366, 30, true) + D.edge(340, 70, 366, 92, true) + (R.ic ? D.edge(340, 70, 366, 150, true) : '');
      s += D.edge(486, 30, 510, 90, true) + D.edge(486, 92, 510, 90, true) + (R.ic ? D.edge(486, 150, 510, 90, true) : '');
      s += D.edge(573, 112, 573, 150, true);
      s += `<path class="pg-e lit" d="M510 172 C 330 232 172 232 170 92" style="stroke-dasharray:5 4"/>`;
      s += D.node('t', 4, 50, 92, 40, 'slate', 'time t', 'measured, ▲');
      s += D.node('net', 118, 50, 104, 40, 'purple', 'network u(t)', '32 tanh units');
      s += D.node('der', 244, 50, 96, 40, 'purple', 'u′, u″', 'closed form');
      s += D.node('data', 366, 10, 120, 40, 'gold', 'data term', F(tm.Ld, 4));
      s += D.node('res', 366, 72, 120, 40, 'blue', 'equation term', F(tm.Lr, 4));
      if (R.ic) s += D.node('ic', 366, 130, 120, 40, 'teal', 'start term', F(tm.Lic, 4));
      s += D.node('sum', 510, 68, 126, 44, 'rose', 'L = data + λ(…)', F(tm.L, 4));
      s += D.node('adam', 510, 150, 126, 40, 'orange', 'Adam step', 'update θ' + (inv() ? ' and c' : ''));
      if (inv()) { s += D.node('c', 244, 130, 96, 40, 'green', 'damping c', F(ext() ? A.unscaleC(nb.cc, EXT.prep.S) : nb.cc, 3)); s += D.edge(340, 150, 366, 92, true, 1.6, 'green'); }
      s += D.lab(250, 222, 'repeat ' + A.STEPS.toLocaleString('en-US') + ' times', 's', 'middle');
      const rv = st.rev >= 0 ? `Step ${st.rev + 1} of ${ord.length}` : 'Click a box, or Replay to build the loss in order.';
      diag.innerHTML = `<div class="pn-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶&#xFE0E;</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous box">‹</button><button type="button" class="btn" data-act="next" aria-label="Next box">›</button><span>${rv}</span></div>`
        + D.svg(230, s, `What ${inv() ? 'the network' : 'network B'} pays for: the data term, the equation term${R.ic ? ', the start term' : ''}, summed and minimized by Adam`)
        + `<p class="pg-note">Numbers are for ${inv() ? 'the network' : 'B, the physics-informed network'}, now. ${inv() ? '' : 'A uses only the data term.'}</p>`;
    }
    function onPanelBtn(e) {
      const b = e.target.closest('[data-act]'); if (!b) return;
      const ord = order(), act = b.dataset.act;
      if (act === 'guess') return;
      if (act === 'replay') {
        if (replayT) { stopReplay(); paintDiag(); return; }
        st.rev = -1; replayStep();
        replayT = setInterval(() => { if (st.rev >= ord.length - 1 || dead) { stopReplay(); paintDiag(); return; } replayStep(); }, PG.reduced() ? 10 : 2200);
        if (PG.reduced()) { stopReplay(); st.rev = ord.length - 1; showRev(); }
        return;
      }
      stopReplay();
      st.rev = Math.max(0, Math.min(ord.length - 1, (st.rev < 0 ? (act === 'next' ? -1 : ord.length) : st.rev) + (act === 'next' ? 1 : -1)));
      showRev();
    }
    function replayStep() { st.rev++; showRev(); }
    function showRev() { const id = order()[st.rev]; insp.pin({ kind: 'box', id }); paintDiag(); }
    function onBox(id) {
      if (!id.startsWith('pn')) return;
      stopReplay(); const k = id.slice(2); st.rev = order().indexOf(k);
      insp.toggle({ kind: 'box', id: k }); paintDiag();
    }
    function boxCard(id) {
      const nb = inv() ? R.nets[0] : R.nets[1], tm = A.terms(nb, R, inv() ? 0 : 1), N = R.data.t.length, Mc = R.colloc.length;
      const a = A.at(nb, tSel, R);
      const cards = {
        t: { kicker: 'Input', title: 'Two kinds of times', color: C0('slate'), body: `The network takes a time and returns a displacement. It is asked about two sets of times: the ${N} <b>measurement</b> times, where a value is known, and the ${Mc} <b>collocation</b> points spread over [0, 1], where nothing is measured but the equation must hold. Collocation points cost nothing to add: no experiment is needed.`, rows: [['measurements N', N], ['collocation points M', Mc]] },
        net: { kicker: 'Model', title: 'A small tanh network', color: C0('purple'), body: 'One hidden layer of 32 tanh units. Every unit is a smooth step; adding them with weights can draw a smooth curve. Smooth matters: the equation needs the second derivative.', tex: netTex, rows: [['u at t = ' + tSel.toFixed(2), F(a.u, 4)], ['parameters θ', 3 * 32 + 1 + (inv() ? ' + c' : '')]] },
        der: { kicker: 'Derivatives', title: 'u′ and u″ by hand', color: C0('purple'), body: 'The derivative of tanh is \\(1 - \\tanh^2\\), so both derivatives have a closed form. Libraries such as PyTorch get the same numbers by automatic differentiation.', tex: [`u_\\theta'(t) = \\sum_j v_j w_j (1 - s_j^2)`, `u_\\theta''(t) = \\sum_j v_j w_j^2\\,(-2 s_j)(1 - s_j^2),\\quad s_j = \\tanh(w_j t + b_j)`], rows: [['t', tSel.toFixed(2)], ['u′', F(a.du, 4)], ['u″', F(a.d2, 4)]] },
        c: { kicker: 'Unknown', title: 'The damping is a parameter too', color: C0('green'), body: 'In the inverse problem \\(c\\) starts at 0 and is updated by Adam like any weight. Only the equation term depends on it, so its gradient is the residual times \\(u\'\\):', tex: `\\frac{\\partial L}{\\partial c} = \\frac{2\\lambda}{M}\\sum_m r(\\tau_m)\\,\\frac{u_\\theta'(\\tau_m)}{k}`, rows: [['c now', F(ext() ? A.unscaleC(nb.cc, EXT.prep.S) : nb.cc, 4)]].concat(ext() ? [] : [['true c', '3']]) },
        data: { kicker: 'Loss part 1', title: 'Data term', color: C0('gold'), body: 'The mean squared error on the measurements: the only thing an ordinary network is trained on.', tex: `L_{\\text{data}} = \\frac1N\\sum_{i=1}^{N} (u_\\theta(t_i) - u_i)^2 = ${T(tm.Ld, 5)}` },
        res: { kicker: 'Loss part 2', title: 'Equation term', color: C0('blue'), body: 'The mean squared residual at the collocation points. It is zero only for curves that obey the equation, so it fills the gaps between measurements with physics. The residual is divided by k to put it on the scale of u.', tex: `L_{\\text{eq}} = \\frac1M\\sum_{m=1}^{M} \\Big(\\frac{u'' + c\\,u' + k\\,u}{k}\\Big)^2_{t=\\tau_m} = ${T(tm.Lr, 5)}` },
        ic: { kicker: 'Loss part 3', title: 'Start term', color: C0('teal'), body: 'The equation alone has a whole family of solutions; the start conditions pick one: released from u = 1 at rest.', tex: `L_{\\text{start}} = (u_\\theta(0) - 1)^2 + u_\\theta'(0)^2 = ${T(tm.Lic, 5)}` },
        sum: { kicker: 'Total', title: 'One number to minimize', color: C0('rose'), body: `λ sets how much the physics counts against the data. With λ = 0 the network is an ordinary one; with a large λ it obeys the equation but may ignore the measurements.`, tex: `L = L_{\\text{data}} + \\lambda\\,(L_{\\text{eq}}${R.ic ? ' + L_{\\text{start}}' : ''}) = ${T(tm.Ld, 4)} + ${R.lam}\\cdot(${T(tm.Lr, 4)}${R.ic ? ' + ' + T(tm.Lic, 4) : ''}) ${PG.eq(PG.rnd(tm.Ld, 4) + R.lam * (PG.rnd(tm.Lr, 4) + (R.ic ? PG.rnd(tm.Lic, 4) : 0)), tm.L, 4, true)} ${T(tm.L, 4)}` },
        adam: { kicker: 'Training', title: 'Adam, 30,000 steps', color: C0('orange'), body: 'Each step computes the gradient of L with respect to every weight (and c), then moves them with Adam. The learning rate decays from 0.01 to 0.0005.', tex: `\\theta \\leftarrow \\theta - \\eta_t\\,\\frac{\\hat m_t}{\\sqrt{\\hat v_t} + \\epsilon}`, rows: [['steps done', R.nets[0].it.toLocaleString('en-US')], ['learning rate now', F(P.lr(Math.max(1, R.nets[0].it)), 5)]] }
      };
      return cards[id] || idle();
    }

    /* ---------- Guess first ---------- */
    function guessQ() {
      if (inv()) return ext() ? null : { q: 'Where will the damping estimate end up after training? (The true value is c = 3.)', opts: [['near', 'Within 10% of 3', 'green'], ['far', 'More than 10% off', 'rose']] };
      return { q: 'After training, which network will be closer to the exact motion over the whole second?', opts: [['A', 'A, data only', 'orange'], ['B', 'B, with physics', 'blue'], ['same', 'About the same', 'slate']] };
    }
    function truthAnswer() {
      if (inv()) return Math.abs(R.nets[0].cc - P.C) <= 0.3 ? 'near' : 'far';
      const ea = A.exactRMSE(R.nets[0], R), eb = A.exactRMSE(R.nets[1], R);
      return Math.max(ea, eb) / Math.max(1e-9, Math.min(ea, eb)) < 1.5 ? 'same' : ea < eb ? 'A' : 'B';
    }
    function paintGuess() {
      if (!diag || st.mx !== 'guess' || !R) return;
      const g = guessQ();
      if (!g) { diag.innerHTML = '<div class="pn-guess"><p class="pg-note">With your own table there is no known answer to guess. Switch to the spring of section 9.4 or the made-up spring, or use Classic.</p></div>'; return; }
      const done = A.finished(R);
      let verdict = '';
      if (st.guess != null && done) {
        const ans = truthAnswer(), ok = ans === st.guess, name = g.opts.find(o => o[0] === ans)[1];
        verdict = `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b> The answer: ${esc(name)}. ` + (inv() ? `The estimate is c = ${F(R.nets[0].cc, 3)}.` : `Errors: A ${F(A.exactRMSE(R.nets[0], R), 3)}, B ${F(A.exactRMSE(R.nets[1], R), 3)}.`) + ' Change a setting, then guess again.';
      } else if (st.guess != null) verdict = 'Training…';
      else verdict = 'Set the sliders, then pick an answer. Training starts when you do.';
      diag.innerHTML = `<div class="pn-guess">${PG.guessCard({ question: esc(g.q), options: g.opts, score: st.score })}<p class="pn-verdict" aria-live="polite">${verdict}</p></div>`;
      diag.querySelectorAll('[data-guess]').forEach(b => {
        if (st.guess != null) { b.disabled = true; if (b.dataset.guess === st.guess) b.setAttribute('aria-pressed', 'true'); }
        b.onclick = () => { if (st.guess != null) return; st.guess = b.dataset.guess; paintGuess(); playT = setTimeout(() => run.play(), 50); };
      });
    }
    function guessNudge() { if (diag) { const v = diag.querySelector('.pn-verdict'); if (v) v.innerHTML = '<b class="no">Guess first:</b> pick an answer above, and training starts.'; } }
    function reveal() {
      if (st.mx !== 'guess' || st.guess == null) return;   // a nudge to guess first stays on screen
      if (!A.finished(R) || st._scored === R) { paintGuess(); return; }
      st._scored = R; st.score[1]++; if (truthAnswer() === st.guess) st.score[0]++;
      paintGuess();
    }

    /* ---------- Your data ---------- */
    function pickData(v) {
      if (v === 'own' && !(EXT && !EXT.meta.sample)) {
        const m = PG.data.recall('pinn');
        if (m && m.text && useTable(m)) return;
        selData.set(st.d, true); openData(); return;
      }
      if (v === 'spring') { loadSpring(); return; }
      st.d = 'sim'; EXT = null; newRun();
    }
    function loadSpring() {
      const s = SAMPLES[0];
      PG.data.sample(s).then(text => { if (!dead) useTable({ name: s.name, text, spec: s.spec, sample: s.id, cite: s.cite }); }, () => { extMsg = 'The made-up spring could not be loaded.'; st.d = 'sim'; selData.set('sim', true); newRun(); });
    }
    // a table → (time, displacement) in its own units → the lab's scaled problem; the inverse problem, since c is unknown
    function useTable(meta, built) {
      const b = built || PGA.data.build(PGA.data.parse(meta.text), Object.assign({ maxRows: 120, seed: 1 }, meta.spec, { kind: 'target' }));
      if (b.error) { extMsg = b.error; return false; }
      const [ax, at] = b.axes, tt = b.X.map(p => PGA.data.unscale(ax, p[0])), uu = b.X.map(p => PGA.data.unscale(at, p[1]));
      const prep = A.prepare(tt, uu);
      if (prep.error) { extMsg = prep.error; st.d = 'sim'; if (selData) selData.set('sim', true); EXT = null; newRun(); return true; }
      EXT = { meta, prep, names: [ax.name, at.name] };
      st.d = meta.sample || 'own'; if (selData) selData.set(st.d, true);
      if (b.notes && b.notes.length) extMsg = b.notes.join(' ');
      if (st.pr !== 'inv') { st.pr = 'inv'; st.lo = 'c'; segLo.set('c', true); if (st.lamI === 0) { st.lamI = 4; sLam.set(4, true); } }
      insp.pin(null); newRun(); if (diag) paintDiag();
      return true;
    }
    function openData(file) {
      PG.data.open({
        host: body, kind: 'target', file, labels: { target: 'Displacement (vertical axis)', x: 'Time' },
        title: 'The lab needs a time column and a displacement column, of a motion that swings through 0 (equilibrium at 0).',
        samples: SAMPLES, maxRows: 120,
        current: EXT && !file ? Object.assign({ remembered: !EXT.meta.sample && !!PG.data.recall('pinn') }, EXT.meta) : null,
        onUse: (b, meta) => {
          if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('pinn', meta)) extMsg = 'This browser would not store the table; it stays until you leave the page.'; } else PG.data.forget('pinn'); }
          const s = SAMPLES.find(x => x.id === meta.sample); if (s) meta.cite = s.cite;
          if (!useTable(meta, b)) { paintSrc(); }
        }
      });
    }
    function exportCSV() {
      const d = R.data, head = ext() ? EXT.names : ['time_s', 'displacement'];
      const rows = Array.from(d.t, (t, i) => (ext() ? [EXT.prep.t0 + t * EXT.prep.S, d.u[i] * EXT.prep.M] : [t, d.u[i]]).map(v => +v.toPrecision(6)));
      PG.data.download(ext() ? 'pinn-your-measurements.csv' : 'pinn-measurements.csv', PGA.data.toCSV(head, rows));
    }
    const offDrop = HAS_DATA ? PG.data.dropTarget(L.stage, f => openData(f)) : () => {};

    /* ---------- link ---------- */
    function save() {
      const s = curS(), own = !!ext();
      api.save({ pr: st.pr === 'inv' ? 'inv' : null, mx: st.mx === 'classic' ? null : st.mx, d: st.d === 'sim' ? null : st.d, lam: st.lamI, nc: st.nc,
        nd: own ? null : st.nd, reach: own ? null : st.reach, noise: own ? null : st.noise, cr: st.cr === 1 ? null : st.cr, ca: own || inv() || st.ca === P.C ? null : st.ca, k: own || st.k === P.K ? null : st.k,
        sd: st.sd === 1 ? null : st.sd, lo: st.lo, ex: st.show.exact ? null : 0, sn: s ? s.key : null, sv: s && st.sv >= 0 ? s.variants[st.sv].key : null });
    }

    /* ---------- start ---------- */
    buildScen(); buildStage();
    const S0 = st.d === 'sim' && st.mx !== 'guess' ? A.scenario(Q.sn) : null, V0 = S0 ? S0.variants.findIndex(v => v.key === Q.sv) : -1;
    if (S0 && (V0 >= 0 || Q.lam == null)) applyScen(S0.key, Math.max(0, V0), Q);
    else if (S0) { st.scn = S0.key; if (!LOWER[Q.lo]) st.lo = S0.lo; segLo.set(st.lo, true); stageScen(); newRun(); }   // a scenario with a setting changed by hand
    else if (st.d === 'own') {
      const m = HAS_DATA && PG.data.recall('pinn');
      if (!(m && m.text && useTable(m))) { extMsg = 'Your own table is not part of the link and was not remembered in this browser, so the lab opened the spring of section 9.4.'; st.d = 'sim'; if (selData) selData.set('sim', true); newRun(); }
    } else if (st.d === 'spring') { newRun(); loadSpring(); }
    else newRun();
    if (diag) paintDiag();
    const offR = PG.onResize(L.stage, () => drawAll());
    const offT = PG.onTheme(() => drawAll());

    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Scenarios.</b> Ten ready-made cases, each with three versions. <i>Compare all</i> trains the three (a few seconds) and shows their motions side by side; click one to see it in full. “Tutorial” opens the lesson that explains the idea.</li>
<li><b>Pick a problem.</b> <i>Forward</i>: the damping is known and you want the motion. Two networks learn from the same few measurements; only B (blue) is told the equation. <i>Inverse</i>: the damping \\(c\\) is unknown, and one network learns it together with the motion.</li>
<li><b>Train.</b> Train runs 30,000 Adam steps (a few seconds); Step runs 100. The tiles give the error of each network against the exact motion over the whole second, not just where you measured. <i>New start</i> draws other start weights and other noise.</li>
<li><b>Inspect.</b> Hover or click the plot: a measurement shows its share of the data term, a collocation point ▲ or any time shows the equation residual worked out with the network's own u, u′ and u″.</li>
<li><b>Charts.</b> The loss chart follows every part of the loss, on a scale of powers of 10. The second chart shows the <i>Residual</i> (where each network breaks the equation), the <i>Error</i> during training or the <i>Damping c</i> as it is learned. Click a chart to read all values at one step.</li>
${HAS_DATA ? '<li><b>Your data.</b> “Your data…” opens a table with a time column and a displacement column (a comma-separated values, CSV, file, dropped on the plot or pasted). The lab rescales time to [0, 1], reads the stiffness from the zero crossings, and learns the damping. The table is read in your browser and never uploaded.</li>' : ''}</ul>
<h2>Things to try</h2>
<ul><li>Scenario <i>Points or law</i>: predict where A goes after the last point, then press Compare all.</li>
<li>Scenario <i>How many checks</i>: put the checks at 8 and at 12. How many does B need?</li>
<li>Scenario <i>Wrong law</i>, told c = 9: now lower λ to 0.01. Which teacher does B believe?</li>
<li>Scenario <i>Noisy points</i>, σ = 0.2: press New start a few times. Does B always win?</li>
<li>Inverse, noise 0.2 and 5 measurements: how close does c get? Then measure only up to 0.3 s.</li>
<li>Guess first: predict before you train, and keep score.</li></ul>
<p>The model and training are those of section 9.4: the same network, loss and hand-written gradients.</p>
<h2>What is simplified</h2>
<p>The lab can show an error only because the exact motion of this spring is known. In real use you see the loss and your measurements. The lab opens with random start 1, and it is a lucky one: with the first settings and over ten starts, the error of B after full training lay between 0.002 and 0.037, and start 1 gave 0.002. B beat A from all ten.</p>
<p>The residual is divided by the stiffness k before it is squared, so for k = 225 the weight λ = 1 here equals 1/50,625 on the undivided equation. Do not copy λ values to other code. In the inverse problem the lab reports one value of c without an uncertainty. Ten draws of noise 0.05 gave values from 2.64 to 3.25; the true value is 3.</p>
<h2>References</h2>
<ul><li>M. Raissi, P. Perdikaris and G. E. Karniadakis, <a href="https://doi.org/10.1016/j.jcp.2018.10.045" target="_blank" rel="noopener">Physics-informed neural networks: a deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations</a>, Journal of Computational Physics, 2019.</li>
<li>I. E. Lagaris, A. Likas and D. I. Fotiadis, <a href="https://arxiv.org/abs/physics/9705023" target="_blank" rel="noopener">Artificial neural networks for solving ordinary and partial differential equations</a>, IEEE Transactions on Neural Networks, 1998. The earlier idea.</li>
<li>D. P. Kingma and J. Ba, <a href="https://arxiv.org/abs/1412.6980" target="_blank" rel="noopener">Adam: a method for stochastic optimization</a>, International Conference on Learning Representations, 2015.</li></ul>`);

    return { destroy() { dead = true; stopAll(); offR(); offT(); offDrop(); offAll(); insp.destroy(); modeBar.destroy(); if (scBar) scBar.remove(); } };
  });
})();
