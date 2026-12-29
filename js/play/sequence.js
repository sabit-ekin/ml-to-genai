/* Playgrounds · Sequence models lab (#play-sequence). Cells, gate names and equations of section 9.2; math in sequence-algo.js.
   Part A, Remember the first symbol: the first input decides the answer, T − 1 distractors follow. Two networks train on the
     same batches: unrolled hidden states, under them ‖∂ℓ/∂h_t‖ for every step on one time axis, and the training curves.
     Two setups (link parameter su): vanishing (RNN against LSTM, Adam) and exploding (the same RNN with large recurrent
     weights and plain gradient descent, clipping off against on).
   Part B, Inside a cell: step a hand-set cell or a network trained in Part A through a sequence; every gate, the state
     update of one unit and the sum inside one gate.
   Part C, Forecast a wave: one-step and free-running forecasts against repeating the last value; error by horizon.
   Modes (link parameter mx): Classic; Inside the math (block diagram with Replay); Guess first.
   Your data (Part C): one number column in time order. Classic opens before the training and waits for Train; a changed setting
   waits again. Inside the math, the trained cells of Part B and the examples of the tutorial train by themselves (warm). */
(function () {
  'use strict';
  const A = window.PGA.sequence, esc = PG.esc, F = PG.fmt, T = PG.tex.n, DV = A.DEF.van, DE = A.DEF.exp, DW = A.DEF.wave;
  const MIXES = [
    ['classic', 'Classic', ''],
    ['pipe', 'Inside the math', 'A block diagram of the computation with the current numbers. Replay builds it one box at a time; click a box for its math.'],
    ['guess', 'Guess first', 'Make a guess, then the lab runs and shows whether you were right.']
  ];
  const CELLS = [['rnn', 'RNN', 'Plain recurrent neural network'], ['lstm', 'LSTM', 'Long short-term memory'], ['gru', 'GRU', 'Gated recurrent unit']], KEYS = CELLS.map(c => c[0]);
  const LRS = A.LRS, CS = A.CS, MAXA = 1000, MAXC = 1000;
  const GATE = { f: 'forget gate f', i: 'input gate i', g: 'candidate g', o: 'output gate o', c: 'cell state c', h: 'hidden state h', z: 'update gate z', r: 'reset gate r', n: 'candidate n' };
  const MAPROWS = { rnn: ['h'], lstm: ['f', 'i', 'g', 'c', 'o', 'h'], gru: ['z', 'r', 'n', 'h'] }, ISGATE = { f: 1, i: 1, o: 1, z: 1, r: 1 };
  const C0 = n => `var(--p-${n})`, nm = c => A.CELLS[c].name, pct = v => (isFinite(v) ? Math.round(100 * v) + '%' : '–');
  const sci = v => (v === 0 ? '0' : Math.abs(v) >= 0.01 && Math.abs(v) < 1000 ? F(v, Math.abs(v) < 1 ? 3 : 1) : v.toExponential(0).replace('e+', 'e').replace('-', '−'));
  // guess first: Part A settings, Part B gates, Part C series
  const QA = [{ T: 60 }, { T: 12 }, { ca: 'lstm', fbA: 0 }, { gain: 3 }], QB = [{ f: 0.99, k: 100, o: [['a', 'About 99%', 0.99], ['b', 'About 90%', 0.9], ['c', 'About 37%', 0.366], ['d', 'Under 1%', 0.001]] }, { f: 0.9, k: 20, o: [['a', 'About 90%', 0.9], ['b', 'About 50%', 0.5], ['c', 'About 12%', 0.122], ['d', 'Under 1%', 0.001]] }, { f: A.sig(1), k: 30, o: [['a', 'About 73%', 0.73], ['b', 'About 10%', 0.1], ['c', 'About 1%', 0.01], ['d', 'Under 0.1%', 1e-4]] }], QC = ['worst', 'free', 'walk'];

  if (!document.getElementById('sequence-style')) {
    const s = document.createElement('style'); s.id = 'sequence-style';
    s.textContent = '.pg-stage.sq-stage{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1.5fr) minmax(0,1fr)}.pg-stage.sq-stage.sq-B{grid-template-rows:minmax(0,1.35fr) minmax(0,1fr)}.pg-stage.sq-stage.sq-C{grid-template-rows:minmax(0,1.1fr) minmax(0,1fr)}'
      // with a scenario: its versions side by side on top, and room for a larger loss chart
      + '.pg-cv.sq-cmp[hidden]{display:none}.pg-stage.sq-stage.sq-scn{height:auto;grid-template-rows:15em 26em 20em}.pg-stage.sq-stage.sq-B.sq-scn{grid-template-rows:13em 26em 19em}.sq-cmp canvas{cursor:pointer}'
      + '.pg-stage.sq-mix{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:auto;align-content:start}.pg-stage.sq-mix>.pg-cv{height:22em}.pg-stage.sq-mix>.pg-cv.sq-low{height:15em}'
      + '.pg-stage .sq-wide,.pg-stage.sq-mix>.pg-dpanel{grid-column:1/-1}.pg-stage.sq-mix>.pg-dpanel{order:-1}'
      + '.sq-sw{position:absolute;right:.4em;top:.3em;margin:0}.sq-sw .pg-seg{margin:0;flex-wrap:nowrap}.sq-sw .pg-seg button{font-size:.78em;padding:.28em .5em}'
      + '.sq-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em;font-size:.92em;color:var(--ink-2)}.sq-bar .sq-pick{margin-left:auto;display:flex;gap:.3em}'
      + '.sq-src{font-size:.86em;line-height:1.4;padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--sunk);display:flex;flex-direction:column;gap:.3em}.sq-src[hidden]{display:none}.sq-msg{color:var(--warn)}'
      + '.sq-lab .pg-runinfo{flex-basis:100%;min-height:2.9em}.pg-note.sq-n2{min-height:2.9em}.pg-note.sq-n3{min-height:4.4em}@media (max-width:1240px){.sq-lab .pg-runinfo{min-height:4.4em}}.sq-inert{visibility:hidden}'
      + '@media (max-width:760px){.sq-lab .pg-runinfo{min-height:2.9em}.sq-scnbar .pg-vs .btn{flex:1 1 100%}.sq-lab:has(.sq-B.sq-scn) .pg-insp{min-height:444px}}'   // room for the longest text, so the lab never changes height
      + '.sq-guess{min-height:17.7em}.sq-guess .pg-guess{padding:.4em}.sq-verdict{text-align:center;margin:.3em 0 0;min-height:4.4em}'
      + '.sq-guess .btn:disabled{opacity:.5;cursor:default}.sq-guess .btn[aria-pressed=true]{opacity:1;background:color-mix(in srgb,var(--c) 18%,var(--surface));font-weight:700}.sq-verdict b.ok{color:var(--good)}.sq-verdict b.no{color:var(--warn)}'
      + '@media (max-width:760px){.pg-stage.sq-stage,.pg-stage.sq-stage.sq-B,.pg-stage.sq-stage.sq-C,.pg-stage.sq-stage.sq-scn,.pg-stage.sq-stage.sq-B.sq-scn,.pg-stage.sq-mix{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}.pg-stage.sq-stage>.pg-cv,.pg-stage.sq-mix>.pg-cv{min-height:0;height:88vw}.pg-stage.sq-stage>.pg-cv.sq-cmp{height:112vw}.pg-stage.sq-stage.sq-B>.pg-cv.sq-cmp{height:92vw}.pg-stage>.pg-cv.sq-low,.pg-stage.sq-mix>.pg-cv.sq-low{height:74vw}.pg-stage.sq-mix:not(.sq-g)>.pg-dpanel{min-height:23.2em}.sq-lab .pg-dpanel .pg-note.sq-n2{min-height:4.4em}.sq-guess{min-height:27em}.sq-verdict{min-height:8.4em}}';
    document.head.appendChild(s);
  }

  PG.register('sequence', function (body, api) {
    const Q = api.params, HAS_DATA = !!(PG.data && window.PGA.data);
    const st = Object.assign(A.settings(Q, HAS_DATA), { mx: MIXES.some(m => m[0] === Q.mx) ? Q.mx : 'classic', scn: null, sv: -1,
      rev: -1, guess: null, gObj: null, scored: false, score: { A: [0, 0], B: [0, 0], C: [0, 0] }, gq: { A: 0, B: 0, C: 0 } });
    let dead = false, playT = 0, replayT = 0, warmT = 0, warming = false, lazyT = 0, lazyAt = 0;
    // Part A: the two runs, accuracy history, held-out sets, cached picture; nA: the cfg the runs were built with
    let RA = null, RB = null, accs = { A: [], B: [] }, TS = null, PR = null, VC = null, nA = '';
    // Part B: net, inputs (editable), forward pass. gk: factors multiplied so far in the guess
    let NB = null, XB = null, TB = 12, SB = null, gk = 0;
    // Part C: series, the two runs, cached forecasts, own table
    let P = null, WV = null, WA = null, WB = null, FC = null, HZ = null, EXT = null, extMsg = '', nC = '';
    // scenarios: the bar, the finished or running networks of every version (runs[i]), the timer of "Compare all"
    let scBar = null, runs = {}, runSeed = 0, cmpT = 0, noScen = false;

    /* ---------- settings in force: the guess questions bring their own ---------- */
    const G = () => st.mx === 'guess';
    const cfgA = () => (G() ? Object.assign({}, DV, QA[st.gq.A % QA.length]) : st);
    const capA = () => (G() ? A.STEPS.van : MAXA), openA = () => (st.su === 'exp' && !G() ? A.STEPS.exp : A.STEPS.van);
    const capC = () => (G() ? A.STEPS.wave : MAXC);
    // the first Train stops at the usual number of steps, the next one goes on to the cap
    const goalA = () => (Math.max(RA.it, RB.it) < openA() ? openA() : capA()), goalC = () => (Math.max(WA.it, WB.it) < A.STEPS.wave ? A.STEPS.wave : capC());
    // auto: this view shows trained networks and trains them by itself. own: the reader trained this run, so Classic keeps it; a run
    // that another view trained (lent) starts over in Classic. blank: nothing trained yet, so the pictures wait for Train
    const auto = () => api.finished || st.mx === 'pipe' || (st.part === 'B' && st.w !== 'hand'), mine = R => { if (!G()) R.own = true; }, lent = R => !!R && R.it > 0 && !R.own && !auto();
    const blank = R => !G() && !warming && !!R && !R.it, WAIT = ['Not trained yet: press Train', 'Press Train'];
    const own = () => !G() && ['own', 'sload', 'swalk'].includes(st.d) && !!EXT;
    const cellC = w => (G() ? (w === 'A' ? 'rnn' : 'lstm') : w === 'A' ? st.wa : st.wb);
    const colOf = (C, w) => (w === 'A' ? C.blue : C.purple), dashOf = w => (w === 'A' ? [] : [7, 4]), palOf = w => (w === 'A' ? 'blue' : 'purple');

    /* ---------- layout and rail ---------- */
    const L = PG.layout(body), grow = PG.grow(body, { stick: st.mx === 'classic' }), modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    body.classList.add('sq-lab');
    const gPart = PG.ui.group(L.rail, 'Part', { lead: true });
    const segPart = PG.ui.seg(gPart, { label: '', value: st.part, options: [['A', 'A · Remember', 'Remember the first symbol over a long delay'], ['B', 'B · Inside a cell', 'Step one cell and read every gate'], ['C', 'C · Forecast', 'Predict the next values of a series']], onChange: v => setPart(v) });
    const partNote = PG.ui.note(gPart, '', 'sq-n2');
    const guard = f => () => { if (G() && st.guess == null) { guessNudge(); return false; } return f(); };
    const vis = () => !!L.stage.offsetParent;
    const abTable = (el, head, rows) => { el.innerHTML = `<table><tr><th></th>${head.map(h => `<th style="text-align:right">${h}</th>`).join('')}</tr>${rows.map(([w, name, ...v]) => `<tr><th>${w ? `<span class="pg-abb" style="--abc:var(--p-${palOf(w)})">${w}</span> ` : ''}${name}</th>${v.map(x => `<td>${x}</td>`).join('')}</tr>`).join('')}</table>`; };

    /* Part A */
    const gSu = PG.ui.group(L.rail, 'Setup', { lead: true });
    const segSu = PG.ui.seg(gSu, { label: '', value: st.su, options: [['van', 'Vanishing', 'RNN against LSTM at a delay of 30 steps'], ['exp', 'Exploding', 'One RNN with large recurrent weights, without and with gradient clipping']], onChange: v => setSetup(v) });
    const gRunA = PG.ui.group(L.rail, 'Run · train both networks', { run: true });
    const runA = PG.runner(gRunA, { playLabel: 'Train', speeds: [['Slow', 0.2], ['Normal', 1], ['Fast', 4]], speed: 1, step: guard(() => { stopWarm(); if (doneA()) resetA(); const g = goalA(); mine(RA); for (let i = G() ? 3 : 1; i > 0 && !doneA(g); i--) stepA(); return !doneA(g); }), reset: () => { stopWarm(); if (G()) st.guess = null; resetA(); paintGuess(); }, toEnd: guard(() => { stopWarm(); if (doneA()) resetA(); const g = goalA(); mine(RA); while (!doneA(g)) stepA(); }), draw: () => { refresh(); if (G() && doneA()) reveal(); }, visible: vis });
    const tabA = PG.el(gRunA, 'div', 'pg-abt');
    const gT = PG.ui.group(L.rail, 'Delay');
    const sT = PG.ui.slider(gT, { label: 'Sequence length T', min: 4, max: 60, step: 2, value: st.T, onChange: v => { st.T = v; rebuildA(); } });
    PG.ui.note(gT, 'x₁ = ±1 is the answer. The other T − 1 inputs are noise. After a change, train again.', 'sq-n2');
    const gA = PG.ui.group(L.rail, 'Network A', { ab: 'A', color: 'blue' }), gB = PG.ui.group(L.rail, 'Network B', { ab: 'B', color: 'purple' });
    const cellSeg = (g, key, on) => PG.ui.seg(g, { label: 'Cell', value: st[key], options: CELLS, onChange: v => { st[key] = v; on(); } });
    const segCA = cellSeg(gA, 'ca', () => rebuildA()), segCB = cellSeg(gB, 'cb', () => rebuildA());
    const chkKA = PG.ui.check(gA, { label: 'Clip the gradient', value: st.ka, onChange: v => { st.ka = +v; rebuildA(); } }), chkKB = PG.ui.check(gB, { label: 'Clip the gradient', value: st.kb, onChange: v => { st.kb = +v; rebuildA(); } });
    const gSh = PG.ui.group(L.rail, 'What the maps show');
    const segHm = PG.ui.seg(gSh, { label: 'Squares', value: st.hm, options: [['h', 'State h', 'The hidden state after every step'], ['flip', 'Effect of x₁', 'The state with x₁ = +1 minus the state with x₁ = −1, all other inputs equal']], onChange: v => { st.hm = v; save(); refresh(); } });
    const segGs = PG.ui.seg(gSh, { label: 'Gradient', value: st.gs, options: [['raw', 'As it is', 'The norm itself'], ['rel', 'Divided by the last step', 'Each norm divided by the one at step T: how much of it is left']], onChange: v => { st.gs = v; save(); refresh(); } });
    PG.ui.buttons(gSh, [{ label: 'Another sequence', title: 'Show the next of eight held-out sequences', onClick: () => { st.q = (st.q + 1) % 8; VC = null; save(); refresh(); } }]);
    const gTr = PG.ui.group(L.rail, 'Training');
    const segOpt = PG.ui.seg(gTr, { label: 'Optimizer', value: st.opt, options: [['adam', 'Adam', 'Divides every step by the usual size of that gradient'], ['sgd', 'Plain descent', 'Weights minus learning rate times gradient']], onChange: v => { st.opt = v; st.lr = v === 'adam' ? 0.003 : 0.1; sLr.set(st.lr, true); rebuildA(); } });
    const sLr = PG.ui.slider(gTr, { label: 'Learning rate η', min: 0, max: LRS.length - 1, value: st.lr, map: i => LRS[i], unmap: v => LRS.indexOf(v), onChange: v => { st.lr = v; rebuildA(); } });
    const sC = PG.ui.slider(gTr, { label: 'Clipping threshold C', min: 0, max: CS.length - 1, value: st.C, map: i => CS[i], unmap: v => CS.indexOf(v), onChange: v => { st.C = v; rebuildA(); } });
    const gIn = PG.ui.group(L.rail, 'Start and size');
    const sGn = PG.ui.slider(gIn, { label: 'Recurrent weights ×', min: 0.5, max: 7, step: 0.5, value: st.gain, onChange: v => { st.gain = v; rebuildA(); } });
    const sFb = PG.ui.slider(gIn, { label: 'Keep-gate bias', min: 0, max: 3, step: 0.5, value: st.fb, fmt: v => v.toFixed(1), onChange: v => { st.fb = v; rebuildA(); } });
    const noteFb = PG.ui.note(gIn, '', 'sq-n3');
    const sNh = PG.ui.slider(gIn, { label: 'Hidden units', min: 4, max: 16, value: st.nh, onChange: v => { st.nh = v; rebuildA(); } });
    const sS = PG.ui.slider(gIn, { label: 'Distractor size s', min: 0, max: 1.5, step: 0.1, value: st.s, fmt: v => v.toFixed(1), onChange: v => { st.s = v; rebuildA(); } });
    const btnSeed = PG.ui.buttons(gIn, [{ label: 'New seed', title: 'Other start weights and other training batches', onClick: () => { st.seed = st.seed % 999 + 1; rebuildA(); } }]);
    const noteSeed = PG.ui.note(gIn, '');

    /* Part B */
    const gRunB = PG.ui.group(L.rail, 'Run · step the cell', { run: true });
    const runB = PG.runner(gRunB, { playLabel: 'Run', speeds: [['Slow', 0.015], ['Normal', 0.05], ['Fast', 0.2]], speed: 1, step: guard(() => stepB()), reset: () => { if (G()) { gk = 0; st.guess = null; paintGuess(); } else setT(1); }, toEnd: guard(() => { if (G()) gk = qB().k; else setT(TB); }), draw: () => { refresh(); if (G() && gk >= qB().k) reveal(); }, visible: vis });
    const sTt = PG.ui.slider(gRunB, { label: 'Step t', min: 1, max: 12, value: 1, onInput: v => { runB.stop(); setT(v); refresh(); } });
    const gW = PG.ui.group(L.rail, 'The cell');
    const segW = PG.ui.seg(gW, { label: 'Weights', value: st.w, options: [['hand', 'Set by hand', 'One unit, two inputs: a value and a write flag'], ['A', 'Trained A', 'Network A of Part A'], ['B', 'Trained B', 'Network B of Part A']], onChange: v => { runB.stop(); st.w = v; st.t = v === 'hand' ? 2 : 1; st.j = 0; insp.pin(null); warm(); buildB(); save(); } });
    const segHc = PG.ui.seg(gW, { label: 'Cell', value: st.hc, options: CELLS, onChange: v => { st.hc = v; insp.pin(null); buildB(); save(); } });
    const sJ = PG.ui.slider(gW, { label: 'Unit', min: 0, max: 7, value: 0, fmt: v => String(v + 1), onInput: v => { st.j = v; save(); refresh(); } });
    const noteW = PG.ui.note(gW, '', 'sq-n3');
    const gX = PG.ui.group(L.rail, 'Change the input');
    const sX = PG.ui.slider(gX, { label: 'x at this step', min: -1.5, max: 1.5, step: 0.1, value: 0, fmt: v => F(v, 1), onInput: v => { XB[(st.t - 1) * NB.nx] = v; runCell(); refresh(); } });
    const chkF = PG.ui.check(gX, { label: 'Write flag at this step', value: false, onChange: v => { XB[(st.t - 1) * NB.nx + 1] = +v; runCell(); refresh(); } });
    PG.ui.buttons(gX, [{ label: 'Restore the inputs', title: 'Back to the sequence as it was', onClick: () => { buildB(); } }]);

    /* Part C */
    const gRunC = PG.ui.group(L.rail, 'Run · train both networks', { run: true });
    const runC = PG.runner(gRunC, { playLabel: 'Train', speeds: [['Slow', 0.2], ['Normal', 1], ['Fast', 4]], speed: 1, step: guard(() => { stopWarm(); if (doneC()) resetC(); const g = goalC(); mine(WA); for (let i = G() ? 3 : 1; i > 0 && !doneC(g); i--) stepC(); return !doneC(g); }), reset: () => { stopWarm(); if (G()) st.guess = null; resetC(); paintGuess(); }, toEnd: guard(() => { stopWarm(); if (doneC()) resetC(); const g = goalC(); mine(WA); while (!doneC(g)) stepC(); }), draw: () => { refresh(); if (G() && doneC()) reveal(); }, visible: vis });
    const tabC = PG.el(gRunC, 'div', 'pg-abt');
    const gV = PG.ui.group(L.rail, 'Forecast');
    const segV = PG.ui.seg(gV, { label: '', value: st.vw, options: [['free', 'Free running', 'Each forecast is fed back as the next input'], ['one', 'One step ahead', 'Every forecast sees all true values before it']], onChange: v => { st.vw = v; sO.el.hidden = v !== 'free'; save(); refresh(); } });
    const sO = PG.ui.slider(gV, { label: 'Starts after value', min: 0, max: 60, value: st.o, fmt: v => String((P ? P.nt : 0) + v), onInput: v => { st.o = v; FC = null; save(); refresh(); } }); sO.el.hidden = st.vw !== 'free';
    const noteV = PG.ui.note(gV, '', 'sq-n2');
    const gCA = PG.ui.group(L.rail, 'Network A', { ab: 'A', color: 'blue' }), gCB = PG.ui.group(L.rail, 'Network B', { ab: 'B', color: 'purple' });
    const segWA = cellSeg(gCA, 'wa', () => { buildC(); save(); }), segWB = cellSeg(gCB, 'wb', () => { buildC(); save(); });
    PG.ui.note(gCB, `Both: ${DW.nh} units, Adam at ${DW.lr}, clipping at ${DW.C}.`);
    const gD = PG.ui.group(L.rail, 'Series');
    const selD = PG.ui.select(gD, { label: 'Source', value: st.d, options: Object.entries(A.WAVES).map(([k, t]) => [k, t + ' (made up)']).concat(HAS_DATA ? [['sload', 'Building load (made up)'], ['swalk', 'Random walk (made up)'], ['own', 'Your data (paste or upload)…']] : []), onChange: v => pickData(v) });
    const srcC = PG.el(gD, 'div', 'sq-src');
    const sNz = PG.ui.slider(gD, { label: 'Noise σ', min: 0, max: 0.6, step: 0.05, value: st.nz, fmt: v => v.toFixed(2), onChange: v => { st.nz = v; buildC(); save(); } });
    PG.ui.buttons(gD, (HAS_DATA ? [{ label: 'Your data…', primary: true, title: 'Paste or upload one number column in time order', onClick: () => openData() }] : []).concat(HAS_DATA ? [{ label: 'Download CSV', title: 'Save the series with the forecasts now shown', onClick: () => exportC() }] : []));

    const groups = { A: [gSu, gRunA, gT, gA, gB, gSh, gTr, gIn], B: [gRunB, gW, gX], C: [gRunC, gV, gCA, gCB, gD] };
    function syncGroups() {   // while guessing, the settings that the question fixes are hidden
      Object.keys(groups).forEach(p => groups[p].forEach(e => { e.hidden = p !== st.part || (G() && ![gRunA, gRunB, gRunC].includes(e)); }));
      sTt.el.hidden = G(); tabA.hidden = tabC.hidden = G();
      PG.ui.retitle(gRunB, G() ? 'Run · multiply step by step' : 'Run · step the cell');
      partNote.innerHTML = { A: 'The first input decides the answer. Then come distractors. Who still remembers?', B: 'One cell, one step at a time. Click any square for its arithmetic.', C: 'Train on the first 70% of a series, forecast the rest.' }[st.part];
    }

    /* ---------- stage ---------- */
    let cv = {}, diag = null, offs = [];
    const LAY = { A: [['cmp', 1], ['uA', 0], ['uB', 0], ['curve', 1, 1]], B: [['cmp', 1], ['map', 1], ['upd', 0, 1], ['sum', 0, 1]], C: [['cmp', 1], ['ser', 1], ['hor', 0, 1], ['curve', 0, 1]], pA: [['uA', 0], ['uB', 0]], pB: [['map', 1]], pC: [['ser', 1, 1], ['hor', 1, 1]], gA: [['uA', 0], ['uB', 0], ['curve', 1, 1]], gB: [['decay', 1]], gC: [['ser', 1, 1], ['hor', 1, 1]] };
    const NAME = { cmp: 'The versions of this scenario', uA: 'Network A unrolled', uB: 'Network B unrolled', curve: 'Training curves', map: 'The cell through time', upd: 'State update of one unit', sum: 'The sum inside one gate', ser: 'The series and its forecasts', hor: 'Error by horizon', decay: 'What is left of the memory' };
    const DRAW = { cmp: drawCmp, uA: () => drawU('A'), uB: () => drawU('B'), curve: drawCurve, map: drawMap, upd: drawUpd, sum: drawSum, ser: drawSer, hor: drawHor, decay: drawDecay };
    function buildStage() {
      offs.forEach(f => f()); offs = [];
      [...L.stage.children].forEach(c => { if (!c.classList.contains('pgd-ov')) c.remove(); });
      L.stage.className = 'pg-stage ' + (st.mx === 'classic' ? 'sq-stage sq-' + st.part : 'sq-mix' + (G() ? ' sq-g' : '')); cv = {};
      LAY[(st.mx === 'classic' ? '' : st.mx === 'pipe' ? 'p' : 'g') + st.part].forEach(([key, wide, low]) => {
        const c = cv[key] = PG.canvas(L.stage, { label: NAME[key], cls: (wide ? 'sq-wide ' : '') + (low ? 'sq-low' : key === 'cmp' ? 'sq-cmp' : '') });
        offs.push(PG.pointer(c.el, { hover: p => { insp.hover(pick(key, p)); drawAll(); }, leave: () => { insp.hover(null); drawAll(); }, click: p => { if (key === 'cmp') { const i = cmpAt(p); if (i != null && i !== st.sv) applyScen(st.scn, i); return; } const s = pick(key, p); if (s) choose(s); insp.toggle(s); } }));
        if (key !== 'cmp') PG.keys(c.el);
        const k = e => onKey(key, e); c.el.addEventListener('keydown', k); offs.push(() => c.el.removeEventListener('keydown', k));
      });
      const sw = (key, o, lab) => { const s = PG.ui.seg(cv[key].wrap, o); s.el.classList.add('sq-sw'); s.el.querySelector('.pg-seg').setAttribute('aria-label', lab); return s; };
      if (cv.curve && st.part === 'A') sw('curve', { label: '', value: st.cu, options: [['acc', 'Accuracy'], ['loss', 'Loss'], ['gn', 'Gradient size']], onChange: v => { st.cu = v; save(); refresh(); } }, 'Curve');
      if (cv.sum) swSum = sw('sum', { label: '', value: st.b, options: sumBlocks().map(b => [b, b, GATE[b]]), onChange: v => { st.b = v; save(); refresh(); } }, 'Quantity');
      diag = null; stageScen();
      if (st.mx !== 'classic') { diag = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => { if (st.mx === 'pipe') insp.hover(id && id.startsWith('sq') ? { kind: 'box', id: id.slice(2) } : null); } }); diag.addEventListener('click', onPanelBtn); }
    }
    let swSum = null;
    const sumBlocks = () => A.CELLS[NB ? NB.cell : 'lstm'].blocks;
    function choose(s) {   // a click also moves the focus of Part B
      if (st.part !== 'B' || G()) return;
      if (s.kind === 'v' || s.kind === 'in') { if (s.j != null) { st.j = s.j; sJ.set(s.j, true); } if (s.b && sumBlocks().includes(s.b)) { st.b = s.b; swSum && swSum.set(s.b, true); } runB.stop(); setT(s.t); refresh(); }
    }
    const pinTo = s => { choose(s); insp.pin(s); };
    function onKey(key, e) {
      const d = { ArrowRight: 1, ArrowLeft: -1, ArrowUp: 1, ArrowDown: -1 }[e.key];
      if (d == null && e.key !== 'Enter') return;
      e.preventDefault();
      if (key === 'cmp') { const s = curS(); if (s && d != null) applyScen(st.scn, Math.max(0, Math.min(s.variants.length - 1, Math.max(0, st.sv) + (e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : -1)))); return; }
      const a = insp.pinned, side = e.key === 'ArrowRight' || e.key === 'ArrowLeft', cl = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
      if (key === 'uA' || key === 'uB') {
        const w = key[1], c = cfgA(), mine = a && a.w === w && (a.kind === 'h' || a.kind === 'g'); let t = mine ? a.t : c.T, r = mine ? (a.kind === 'g' ? c.nh : a.j) : c.nh;
        if (mine && d != null) { if (side) t = cl(t + d, 1, c.T); else r = cl(r - d, 0, c.nh); }
        insp.pin(r === c.nh ? { kind: 'g', id: w + t, w, t } : { kind: 'h', id: `${w}${t}_${r}`, w, t, j: r });
      } else if (key === 'curve') { const R = st.part === 'A' ? RA : WA; if (!R || !R.it) return; const i = a && a.kind === 'it' ? cl(a.i + (d || 0) * 10, 1, R.it) : R.it; insp.pin({ kind: 'it', id: 'i' + i, i }); }
      else if (key === 'map') { const rows = mapRows(); let k = a && a.kind === 'v' ? rows.findIndex(q => q.b === a.b && q.j === a.j) : -1, t = st.t; if (k < 0) k = rows.length - 1; else if (d != null) { if (side) t = cl(t + d, 1, TB); else k = cl(k - d, 0, rows.length - 1); } pinTo({ kind: 'v', id: `${rows[k].b}${t}_${rows[k].j}`, b: rows[k].b, t, j: rows[k].j }); }
      else if (key === 'upd') insp.pin({ kind: 'up', id: 'up' });
      else if (key === 'sum') pinTo({ kind: 'v', id: `${st.b}${st.t}_${st.j}`, b: st.b, t: st.t, j: st.j });
      else if (key === 'ser') { const t = a && a.kind === 'tp' ? cl(a.t + (d || 0), x0C(), P.n - 1) : P.nt + st.o; insp.pin({ kind: 'tp', id: 't' + t, t }); }
      else if (key === 'hor') { if (blank(WA) || (G() && !guessDone())) return; const h = a && a.kind === 'hz' ? cl(a.h + (d || 0), 1, P.H) : 1; insp.pin({ kind: 'hz', id: 'h' + h, h }); }
      drawAll();
    }

    /* ---------- scenarios: ready-made settings, each with a few versions to compare ---------- */
    const curS = () => A.scenario(st.scn), ABKEYS = ['ca', 'cb', 'T', 'nh', 's', 'opt', 'lr', 'gain', 'fb', 'ka', 'kb', 'C'], PKEYS = { A: ABKEYS, B: ['w', 'hc'], C: ['d', 'nz', 'ds', 'wa', 'wb'] };
    // which version do the settings match? In another part of the lab the scenario is over. The seed is free: every version uses it
    function matchScen() {
      const s = curS(); if (!s || noScen) return;
      if (st.part === 'C' && st.d === 'own') { dropScen(); return; }   // your own series: free play
      const m = PG.matchScenario(s, st, { set: (q, i) => A.settings(A.scenarioSet(q, i), true), data: ['part'], keys: ['part'].concat(PKEYS[st.part]), cur: st.sv });
      if (m == null) dropScen(); else st.sv = m;
    }
    function dropScen() { stopCompare(); st.scn = null; st.sv = -1; runs = {}; stageScen(); if (scBar) scBar.paint(); }
    function leaveScen() { dropScen(); save(); drawAll(); }
    // the networks of a version stay, so its curves can be compared and coming back to it does not train again
    function remember(r) { if (runSeed !== st.seed) { runs = {}; runSeed = st.seed; } if (curS() && st.sv >= 0) runs[st.sv] = r; }
    function stageScen() { const on = !!curS() && st.mx === 'classic'; if (cv.cmp) cv.cmp.wrap.hidden = !on; L.stage.classList.toggle('sq-scn', on); grow.stick(st.mx === 'classic' && !on); }
    function stopCompare() { clearTimeout(cmpT); cmpT = 0; if (scBar) scBar.busy(''); }
    // the made-up sample tables, as the data panel would hand them over
    const extOf = d => { const s = SAMPLES.find(q => q.id === d), kind = d.slice(1), text = A.csv(kind); return { meta: { name: s.name, text, spec: s.spec, sample: s.id, cite: s.cite }, P: A.own(A.sample(kind), 0.7), name: text.slice(0, text.indexOf('\n')).split(',')[1], notes: [] }; };
    // keep: link parameters that only change the view (an open link brings them along)
    function applyScen(key, vi, keep) {
      const s = A.scenario(key); if (!s) return;
      const again = st.scn === key, set = A.scenarioSet(s, vi), view = {}; if (keep) ['q', 'hm', 'gs', 'cu', 'dg', 't', 'j', 'b', 'o', 'vw', 'sd'].forEach(k => { if (keep[k] != null) view[k] = keep[k]; });
      const n = A.settings(Object.assign({}, set, view), true), hold = again ? { cu: st.cu, q: st.q, hm: st.hm, gs: st.gs, vw: st.vw, o: st.o } : {};
      stopAll(); noScen = true; if (!again) runs = {};
      if (G()) { st.mx = 'classic'; modeBar.set('classic'); }
      const seed = keep && keep.sd != null ? n.seed : key === st.scn ? st.seed : n.seed;
      Object.assign(st, n, hold, { seed, scn: key, sv: vi }); if (A.OWN.includes(st.d)) EXT = extOf(st.d);
      const old = runSeed === st.seed ? runs[vi] : null;
      if (insp.pinned && !again) insp.pin(null);
      syncControls();
      if (old && st.part === 'A') { RA = old.A; RB = old.B; accs = old.accs; TS = A.firstBatch(st.T, A.TEST.B, st.s, A.TEST.seed); PR = A.firstBatch(st.T, A.PROBE.B, st.s, A.PROBE.seed); VC = null; nA = JSON.stringify([runCfg('A'), runCfg('B')]); }
      noScen = false;
      if (old && st.part === 'C') { seriesC(); WA = old.A; WB = old.B; FC = HZ = null; nC = JSON.stringify([kindC(), G()]); }
      else if (st.part === 'C') { WA = null; }
      open(); if (st.part === 'C') paintSrc(); save(); paintScen();
    }
    // every control shows the settings again after a scenario changed them
    function syncControls() {
      segPart.set(st.part, true); segSu.set(st.su, true); segCA.set(st.ca, true); segCB.set(st.cb, true); sT.set(st.T, true); sNh.set(st.nh, true); sS.set(st.s, true); segOpt.set(st.opt, true); sLr.set(st.lr, true); sGn.set(st.gain, true); sFb.set(st.fb, true); sC.set(st.C, true); chkKA.set(st.ka, true); chkKB.set(st.kb, true);
      segHm.set(st.hm, true); segGs.set(st.gs, true); segW.set(st.w, true); segHc.set(st.hc, true); segV.set(st.vw, true); sO.el.hidden = st.vw !== 'free'; segWA.set(st.wa, true); segWB.set(st.wb, true); selD.set(st.d, true); sNz.set(st.nz, true);
    }
    const ended = R => R.dead || R.it > 0;
    // the memory of a hand-set cell on the inputs now in Part B
    const handRun = c => { const net = A.hand(c), S = A.forward(net, st.w === 'hand' && XB && XB.length === 24 ? XB : A.handSeq().x, 12); return Array.from(S.c || S.h).slice(1); };
    // the errors by horizon of a version, on its own series
    const horizons = r => { if (!r.hz || r.hz.it !== r.A.it) { const f = R => A.byHorizon(R.net, r.P, A.oneStep(R.net, r.P).S, r.P.H); r.hz = { it: r.A.it, A: f(r.A), B: f(r.B) }; } return r.hz; };
    function resultTxt(s, i) {
      if (s.set.p === 'B') { const m = handRun(A.scenarioSet(s, i).hc); return `${F(m[0], 2)} → ${F(m[5], 2)}`; }
      const r = runs[i]; if (!r || !(ended(r.A) && ended(r.B))) return 'not trained';
      if (s.set.p === 'A') { const e = w => pct(r.accs[w][r.accs[w].length - 1][1]); return `A ${e('A')} B ${e('B')}`; }
      const h = horizons(r), e = w => F(h[w].model[s.rel ? 9 : 0] / (s.rel ? r.P.sc.sd : 1), 2); return `A ${e('A')} B ${e('B')}`;
    }
    function paintScen() { if (!scBar) return; scBar.paint(); const s = curS(); if (s) scBar.results(i => resultTxt(s, i)); }
    // train every version from the same start weights on batches with the same numbers, in small pieces so the page stays alive
    function compareAll() {
      const s = curS(); if (!s || !s.E || cmpT) return;
      runA.stop(); runC.stop(); stopWarm(); if (st.sv < 0) { applyScen(s.key, 0); stopWarm(); }
      scBar.busy('Training…'); let i = 0, r = null, TD = null, drawn = 0;
      const fin = R => R.dead || R.it === s.E, live = k => k === st.sv;
      const go = () => {
        if (dead) return;
        if (!r) {
          const o = Object.assign(A.settings(A.scenarioSet(s, i), true), { seed: st.seed }), inA = s.set.p === 'A'; r = runs[i];
          if (!r || (!r.A.dead && r.A.it > s.E) || (!r.B.dead && r.B.it > s.E)) {   // no run yet, or one that was trained longer: a fair comparison starts again
            const Pn = inA ? null : A.seriesOf(o), mk = w => A.trainer(inA ? A.firstCfg(o, w) : A.waveCfg(o, w, Pn)); r = { A: mk('A'), B: mk('B') };
            if (inA) r.accs = { A: [], B: [] }; else r.P = Pn;
            if (live(i)) { if (inA) { RA = r.A; RB = r.B; accs = r.accs; VC = null; } else { WA = r.A; WB = r.B; r.P = P; r.A.o.P = r.B.o.P = P; FC = HZ = null; } }
          }
          TD = inA ? A.firstBatch(o.T, A.TEST.B, o.s, A.TEST.seed) : null; if (inA && !r.accs.A.length) judgeRun(r, TD); mine(r.A); runs[i] = r;
        }
        const t0 = performance.now();
        while (!(fin(r.A) && fin(r.B)) && performance.now() - t0 < 24) { if (!fin(r.A)) A.trainStep(r.A); if (!fin(r.B)) A.trainStep(r.B); if (TD && (Math.max(r.A.it, r.B.it) % 10 === 0 || (fin(r.A) && fin(r.B)))) judgeRun(r, TD); }
        if (live(i)) { VC = null; FC = null; }
        if (t0 - drawn > 250 && cv.cmp && cv.cmp.visible()) { drawn = t0; drawCmp(); }
        if (fin(r.A) && fin(r.B)) { r = null; i++; if (live(i - 1)) refresh(); else { paintScen(); drawAll(); } }
        if (i < s.variants.length) cmpT = setTimeout(go, 0); else { stopCompare(); refresh(); }
      };
      cmpT = setTimeout(go, 30);
    }
    function buildScen() {
      scBar = PG.scenarios(body, {
        list: HAS_DATA ? A.SCENARIOS : A.SCENARIOS.map(s => (s.key === 'ahead' ? Object.assign({}, s, { variants: s.variants.slice(0, 3) }) : s)), state: () => ({ key: st.scn, v: st.sv }), pick: (k, i) => applyScen(k, i), leave: leaveScen,
        compare: s => (s.E ? `Train both networks of every version for ${s.E} steps and show the results side by side` : ''), onCompare: compareAll,
        free: ['Every setting is yours. Or pick a scenario: it sets both networks for one idea, with a few versions to compare side by side.', 'Click a version, then press Train. Its result stays in the bar.'],
        changed: 'You changed a setting. Compare with the versions above, or click one to go back to it.'
      });
      scBar.el.classList.add('sq-scnbar');
    }

    /* ---------- Part A: state ---------- */
    const runCfg = w => { const c = cfgA(), f = c['fb' + w]; return A.firstCfg(f == null ? c : Object.assign({}, c, { fb: f }), w); };
    function resetA() { matchScen(); RA = A.trainer(runCfg('A')); RB = A.trainer(runCfg('B')); const c = cfgA(); TS = A.firstBatch(c.T, A.TEST.B, c.s, A.TEST.seed); PR = A.firstBatch(c.T, A.PROBE.B, c.s, A.PROBE.seed); accs = { A: [], B: [] }; judge(); remember({ A: RA, B: RB, accs }); VC = null; nA = JSON.stringify([runCfg('A'), runCfg('B')]); }
    const doneA = (g = capA()) => !!RA && (RA.dead || RA.it >= g) && (RB.dead || RB.it >= g);
    const judgeRun = (r, D) => ['A', 'B'].forEach(w => { const e = A.firstLoss(r[w].net, D); r.accs[w].push([r[w].it, e.acc, e.loss]); });
    const judge = () => judgeRun({ A: RA, B: RB, accs }, TS);
    function stepA() { if (RA.it < capA()) A.trainStep(RA); if (RB.it < capA()) A.trainStep(RB); VC = null; if (Math.max(RA.it, RB.it) % 10 === 0 || doneA()) judge(); }
    function rebuildA() { runA.stop(); stopWarm(); resetA(); save(); warm(); refresh(); }
    function setSetup(v) {
      st.su = v; const d = A.DEF[v]; ['ca', 'cb', 'T', 'nh', 's', 'opt', 'lr', 'gain', 'fb', 'ka', 'kb', 'C', 'seed'].forEach(k => (st[k] = d[k])); st.cu = v === 'exp' ? 'gn' : 'acc';
      segCA.set(st.ca, true); segCB.set(st.cb, true); sT.set(st.T, true); sNh.set(st.nh, true); sS.set(st.s, true); segOpt.set(st.opt, true); sLr.set(st.lr, true); sGn.set(st.gain, true); sFb.set(st.fb, true); sC.set(st.C, true); chkKA.set(st.ka, true); chkKB.set(st.kb, true);
      insp.pin(null); if (st.part === 'A') buildStage(); rebuildA();
    }
    // everything the two unrolled pictures draw, from the nets as they are now
    function vizA() {
      if (VC) return VC;
      const c = cfgA(), n = c.T, q = st.q, x = PR.X.slice(q * n, (q + 1) * n), y = PR.y[q], fx = x.slice(); fx[0] = -fx[0];
      VC = { x, y };
      [['A', RA], ['B', RB]].forEach(([w, R]) => {
        const S = A.forward(R.net, x, n), z = S.y[n - 1], p = A.sig(z), dy = new Float64Array(n), g = new Float64Array(R.net.n), F0 = A.forward(R.net, fx, n), sg = y ? 1 : -1;
        dy[n - 1] = p - y; A.backward(R.net, S, dy, g);
        VC[w] = { S, z, p, loss: A.bce(z, y), g, grads: A.gradByStep(R.net, PR), flip: S.h.map((v, k) => sg * (v - F0.h[k])), acc: accs[w].length ? accs[w][accs[w].length - 1][1] : NaN };
      });
      return VC;
    }
    /* ---------- a run without Train, for the views that show trained networks: in small pieces so the page stays quick ---------- */
    function stopWarm() { clearTimeout(warmT); warming = false; }
    function warm() {
      stopWarm(); if (G() || !auto()) return;
      const onA = st.part !== 'C', R = () => (onA ? RA : WA), R2 = () => (onA ? RB : WB), goal = () => (onA ? openA() : A.STEPS.wave), fin = () => (R().dead || R().it >= goal()) && (R2().dead || R2().it >= goal());
      if (fin()) return; warming = true;
      const go = () => { if (dead) return; const t0 = performance.now(), ms = document.hidden ? 400 : 24; while (!fin() && performance.now() - t0 < ms) (onA ? stepA : stepC)(); const end = fin(); if (end) { warming = false; if (st.part === 'B') buildB(); } if (end || (st.part !== 'B' && !PG.reduced())) refresh(); if (!end) warmT = setTimeout(go, 0); };
      warmT = setTimeout(go, 30);
    }

    /* ---------- Part B: state ---------- */
    const qB = () => QB[st.gq.B % QB.length], left = (q, k) => { const v = 100 * q.f ** (k == null ? q.k : k); return (v >= 1 ? v.toFixed(1) : String(+v.toPrecision(1))) + '%'; };
    function buildB() {
      if (st.w === 'hand') { const q = A.handSeq(); NB = A.hand(st.hc); XB = q.x.slice(); TB = q.T; }
      else { const R = st.w === 'A' ? RA : RB, v = vizA(); NB = Object.assign({}, R.net, { p: R.net.p.slice() }); NB.it = R.it; XB = v.x.slice(); TB = R.o.T; }   // a copy: the run may go on training
      st.t = Math.max(1, Math.min(TB, st.t)); st.j = Math.max(0, Math.min(NB.nh - 1, st.j)); if (!sumBlocks().includes(st.b)) st.b = sumBlocks()[0];
      sTt.input.max = TB; sJ.input.max = NB.nh - 1; sJ.set(st.j, true); sJ.el.hidden = NB.nh === 1; segHc.el.hidden = st.w !== 'hand'; chkF.el.hidden = st.w !== 'hand';
      if (cv.sum) { const old = cv.sum.wrap.querySelector('.sq-sw'); if (old) old.remove(); swSum = PG.ui.seg(cv.sum.wrap, { label: '', value: st.b, options: sumBlocks().map(b => [b, b, GATE[b]]), onChange: v => { st.b = v; save(); refresh(); } }); swSum.el.classList.add('sq-sw'); swSum.el.querySelector('.pg-seg').setAttribute('aria-label', 'Quantity'); }
      runCell(); setT(st.t); refresh();
    }
    function runCell() { SB = A.forward(NB, XB, TB); }
    function setT(t) { st.t = Math.max(1, Math.min(TB, t)); sTt.set(st.t, true); sX.set(XB[(st.t - 1) * NB.nx], true); chkF.set(NB.nx > 1 && XB[(st.t - 1) * NB.nx + 1] > 0.5, true); save(); }
    function stepB() { if (G()) { gk = Math.min(qB().k, gk + Math.ceil(qB().k / 14)); return gk < qB().k; } setT(st.t >= TB ? 1 : st.t + 1); return st.t < TB; }
    const mapRows = () => MAPROWS[NB.cell].flatMap(b => Array.from({ length: NB.nh }, (_, j) => ({ b, j })));

    /* ---------- Part C: state ---------- */
    const kindC = () => (G() ? (QC[st.gq.C % QC.length] === 'walk' ? 'walk' : 'sine') : st.d);
    function buildC() { runC.stop(); stopWarm(); seriesC(); resetC(); paintSrc(); warm(); refresh(); }
    function seriesC() {
      if (own()) { P = EXT.P; WV = null; }
      else if (kindC() === 'walk') { P = A.sizes(A.prepare(A.sample('walk'), 0.7)); WV = null; }
      else { WV = A.wave(A.WAVES[kindC()] ? kindC() : 'sine', DW.n, G() ? DW.noise : st.nz, G() ? DW.ds : st.ds); P = A.sizes(A.prepare(WV.v, 0.7)); }
      sO.input.max = Math.max(0, P.n - P.nt - 5); st.o = Math.min(st.o, P.n - P.nt - 5); sO.set(st.o, true); selD.set(st.d, true); sNz.el.hidden = own();
      P.noise = WV ? (G() ? DW.noise : st.nz) * Math.sqrt(2 / Math.PI) : null;
    }
    const mkC = w => A.trainer(A.waveCfg({ wa: cellC('A'), wb: cellC('B') }, w, P));
    function resetC() { matchScen(); WA = mkC('A'); WB = mkC('B'); remember({ A: WA, B: WB, P }); FC = HZ = null; nC = JSON.stringify([kindC(), G()]); }
    const doneC = (g = capC()) => !!WA && (WA.dead || WA.it >= g) && (WB.dead || WB.it >= g);
    function stepC() { if (WA.it < capC()) A.trainStep(WA); if (WB.it < capC()) A.trainStep(WB); FC = null; }
    function vizC() {   // forecasts now; the error by horizon is slower, so while training it follows every tenth step
      if (!FC) { FC = {}; [['A', WA], ['B', WB]].forEach(([w, R]) => { const o = A.oneStep(R.net, P); FC[w] = { one: o.pred, S: o.S, free: A.freeRun(R.net, o.S, P.nt + st.o, P.n - P.nt - st.o), e: A.oneStepError(P, o.pred) }; }); }
      const live = warming || runC.playing();
      if (!HZ || (HZ.it !== WA.it && (!live || WA.it % 10 === 0 || WA.it - HZ.it >= 10))) HZ = { it: WA.it, A: A.byHorizon(WA.net, P, FC.A.S, P.H), B: A.byHorizon(WB.net, P, FC.B.S, P.H) };
      return FC;
    }
    const x0C = () => Math.max(0, P.nt - 40), unit = v => P.sc.from(v), dC = () => (P.sc.sd > 50 ? 1 : P.sc.sd > 5 ? 2 : P.sc.sd > 0.05 ? 3 : 5), floorC = () => (WV ? (G() ? DW.noise : st.nz) * Math.sqrt(2 / Math.PI) : NaN);

    /* ---------- refresh ---------- */
    const ready = () => (st.part === 'A' ? !!RA : st.part === 'B' ? G() || !!SB : !!WA);
    function refresh() {
      if (!ready()) return;
      paintRail(); paintScen(); drawAll();
      // the Inspector's formulas and the diagram are typeset again at most four times a second while something runs
      const busy = warming || runA.playing() || runB.playing() || runC.playing(), now = performance.now();
      clearTimeout(lazyT);
      const slow = () => { lazyAt = performance.now(); insp.refresh(); paintDiag(); };
      if (!busy || now - lazyAt > 250) slow(); else lazyT = setTimeout(() => { if (!dead) slow(); }, 260);
    }
    function paintRail() {
      if (st.part === 'A') {
        const v = vizA(), c = cfgA(), no = blank(RA), keep = w => { const g = v[w].grads, q = g.c || g.h; return sci(q[0] / q[q.length - 1]); };
        abTable(tabA, ['Right', 'Loss', 'Kept*'], [['A', RA], ['B', RB]].map(([w, R]) => [w, nm(R.o.cell)].concat(no ? ['–', '–', '–'] : [pct(v[w].acc), F(accs[w][accs[w].length - 1][2], 2), keep(w)])));
        runA.info((RA.dead || RB.dead ? 'The numbers overflowed: that run stopped. ' : '') + (no ? 'Not trained yet. ' : `Step ${Math.max(RA.it, RB.it)}. `) + (G() ? '' : warming ? 'Training…' : '*Gradient at step 1 ÷ step T.'));
        noteSeed.textContent = `Seed ${st.seed}. The outcome depends on seed, size and learning rate.`;
        noteFb.innerHTML = c.fb > 0 ? `Start bias of the LSTM forget gate and the GRU update gate: σ(${F(c.fb, 1)}) = ${F(A.sig(c.fb), 2)} kept per step.` : 'Start bias 0: the LSTM forget gate and the GRU update gate keep σ(0) = 0.5 per step.';
        PG.ui.retitle(gA, 'Network A · ' + nm(RA.o.cell)); PG.ui.retitle(gB, 'Network B · ' + nm(RB.o.cell));
      } else if (st.part === 'B') {
        if (G()) { runB.info(gk ? `After ${gk} of ${qB().k} steps.` : ''); return; }
        runB.info(`Step ${st.t} of ${TB}.` + (warming && st.w !== 'hand' ? ' Still training…' : ''));
        noteW.innerHTML = st.w === 'hand' ? { lstm: 'The gates read the write flag: at a flag they erase and write, else they keep about 99% per step.', gru: 'One update gate: at a flag it takes the new value, else it keeps about 99% per step.', rnn: 'No gates. Every input pushes the state, flag or not.' }[NB.cell]
          : `${nm(NB.cell)} after ${NB.it} training steps, reading one held-out sequence. It says ${SB.y[TB - 1] > 0 ? '+1' : '−1'}; x₁ is ${F(XB[0], 1)}.`;
      } else {
        const v = vizC(), d = dC(), no = blank(WA), e = q => (no ? '–' : F(q, d));
        abTable(tabC, ['1 step', `${Math.min(P.H, 10)} steps`], [['A', nm(WA.o.cell), e(v.A.e.model), e(HZ.A.model[Math.min(P.H, 10) - 1])], ['B', nm(WB.o.cell), e(v.B.e.model), e(HZ.B.model[Math.min(P.H, 10) - 1])], ['', 'Last value', F(v.A.e.naive, d), F(HZ.A.naive[Math.min(P.H, 10) - 1], d)]]);
        runC.info((no ? 'Not trained yet. ' : `Step ${WA.it}. `) + (G() ? '' : warming ? 'Training…' : 'Table: mean absolute error on the test part.'));
        noteV.textContent = st.vw === 'free' ? 'From the line on, each network reads its own forecasts instead of the true values.' : 'Every forecast sees all true values before it, and none after.';
        PG.ui.retitle(gCA, 'Network A · ' + nm(WA.o.cell)); PG.ui.retitle(gCB, 'Network B · ' + nm(WB.o.cell));
      }
    }
    function paintSrc() {
      const msg = extMsg ? `<span class="sq-msg">${esc(extMsg)}</span>` : '', inScn = !!st.scn; extMsg = '';
      sNz.el.hidden = own() && !inScn; sNz.el.classList.toggle('sq-inert', own() && inScn);   // in a scenario the slider keeps its place, so the lab keeps its height
      if (inScn && st.d === 'swalk') { srcC.innerHTML = `<span>${P.n} made-up values of a random walk. The first ${P.nt} train, the last ${P.n - P.nt} test.</span>`; return; }
      if (!own()) { srcC.innerHTML = `<span>${DW.n} made-up values with normal noise. The first ${P.nt} train, the last ${P.n - P.nt} test.</span>${msg}`; return; }
      srcC.innerHTML = `<span><b>${esc(EXT.meta.name)}</b>: ${P.n} values of ${esc(EXT.name)}. The first ${P.nt} train, the last ${P.n - P.nt} test.</span>` + (EXT.meta.cite ? `<span>${EXT.meta.cite}</span>` : '') + EXT.notes.map(n => `<span class="sq-msg">${esc(n)}</span>`).join('') + msg;
    }

    /* ---------- drawing helpers ---------- */
    function drawAll() { if (!ready()) return; Object.keys(cv).forEach(k => { if (cv[k].visible() && (k !== 'cmp' || curS())) DRAW[k](); }); }
    const start = (key, b) => { const c = cv[key], f = c.fit(), C = PG.col(); f.ctx.clearRect(0, 0, f.w, f.h); return { c, ctx: f.ctx, w: f.w, h: f.h, C, b: { l: b[0], r: f.w - b[1], t: b[2], b: f.h - b[3] } }; };
    const line = (ctx, pts, color, w, dash) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); ctx.restore(); };
    const tick = (ctx, C, s, x, y, al) => PG.text(ctx, s, x, y, { C, size: 11, align: al || 'center', color: C.ink2 });
    const title = (ctx, C, s, x, y) => PG.text(ctx, s, x, y, { C, size: 12, bold: true });
    const measure = (ctx, C, s, size) => { ctx.font = `700 ${size}px ${C.font}`; return ctx.measureText(s).width; };
    // one number as a square: its area grows with |v|; filled = positive, hollow = negative
    function square(ctx, x, y, cw, ch, v, col, neg) { const a = Math.sqrt(Math.min(1, Math.abs(v))), rw = Math.max(0, cw * 0.92 * a), rh = Math.max(0, ch * 0.92 * a); if (rw < 0.6) return; const X = x + (cw - rw) / 2, Y = y + (ch - rh) / 2; if (v >= 0) { ctx.fillStyle = col; ctx.fillRect(X, Y, rw, rh); } else { ctx.strokeStyle = neg; const lw = Math.min(1.5, rw / 3, rh / 3); ctx.lineWidth = lw; ctx.strokeRect(X + lw / 2, Y + lw / 2, rw - lw, rh - lw); } }
    // axis labels for decades e0..e1, at most k of them
    const decades = (e0, e1, k) => { const st0 = Math.max(1, Math.ceil((e1 - e0) / k)), out = []; for (let e = Math.ceil(e0 / st0) * st0; e <= e1; e += st0) out.push(e); return out; };
    // round tick values between lo and hi, about k of them, with the decimals they need
    function nice(lo, hi, k) { const raw = (hi - lo) / k || 1, p = Math.pow(10, Math.floor(Math.log10(raw))), s = [1, 2, 2.5, 5, 10].find(q => q * p >= raw * 0.999) * p, d = Math.max(0, Math.min(6, -Math.floor(Math.log10(s) + 1e-9) + (Math.abs(s / p - 2.5) < 1e-6 ? 1 : 0))), out = []; for (let i = Math.ceil(lo / s - 1e-9); i * s <= hi + 1e-9 * s; i++) out.push([i * s, F(i * s, d)]); return out; }
    const SUP ='⁰¹²³⁴⁵⁶⁷⁸⁹', p10 = e => (e === 0 ? '1' : e === 1 ? '10' : '10' + (e < 0 ? '⁻' : '') + String(Math.abs(e)).split('').map(k => SUP[k]).join(''));
    const tTicks = (n, wpx) => { const s = [1, 2, 5, 10, 20, 50, 100].find(k => n / k <= Math.max(3, wpx / 42)) || 100, o = [1]; for (let t = s; t < n - s * 0.6; t += s) if (t > 1 + s * 0.4) o.push(t); if (n > 1) o.push(n); return o; };

    /* ---------- Part A: drawing ---------- */
    const FLOOR = 1e-14;
    function gradSeries(w) {   // what the gradient plot draws; the LSTM's main curve is the cell state's
      const g = vizA()[w].grads, k = q => { const e = st.gs === 'rel' ? q[q.length - 1] || 1 : 1; return q.map(v => Math.max(FLOOR, v / e)); };
      return g.c ? [{ s: 'c', v: k(g.c) }, { s: 'h', v: k(g.h) }] : [{ s: 'h', v: k(g.h) }];
    }
    function drawU(w) {
      const { c, ctx, w: W, h: H, C, b } = start('u' + w, [44, 14, 0, 0]), v = vizA(), R = w === 'A' ? RA : RB, N = R.net, n = R.o.T, col = colOf(C, w), sel = insp.active(), V = v[w];
      const cw = (b.r - b.l) / n, xT = 30, xB = 60, hT = 66, hB = Math.round(hT + Math.max(60, Math.min(N.nh * 19, (H - 70) * 0.42))), ch = (hB - hT) / N.nh, gT = hB + 38, gB = H - 32, X = t => b.l + (t - 0.5) * cw;
      const lab = nm(R.o.cell) + (R.o.opt === 'sgd' || st.ka !== st.kb ? (R.o.C ? ', clipped' : ', not clipped') : '');
      PG.abBadge(ctx, w, 8, 14, col, lab, { C, size: 12.5 });
      const no = blank(RA), sg = V.p > 0.5 ? '+1' : '−1', ok = V.p > 0.5 === !!v.y ? '✓ right' : '✗ wrong'; if (!no) PG.text(ctx, [`says ${sg} ${ok}`, `${sg} ${ok}`, ok], b.r, 14, { max: b.r - 42 - PG.wide(ctx, lab, 12.5, true, C), C, size: 12, bold: true, align: 'right', color: V.p > 0.5 === !!v.y ? C.good : C.warn });
      // the inputs: x_1 stands out, the distractors are gray
      const xm = (xT + xB) / 2, sx = 14 / Math.max(1, cfgA().s); line(ctx, [[b.l, xm], [b.r, xm]], C.line, 1); tick(ctx, C, 'x', b.l - 8, xm, 'right');
      for (let t = 1; t <= n; t++) { const q = v.x[t - 1], hh = q * sx; ctx.fillStyle = t === 1 ? C.gold : PG.rgba(C.slate, 0.55); ctx.fillRect(X(t) - cw * 0.36, Math.min(xm, xm - hh), cw * 0.72, Math.max(1, Math.abs(hh))); }
      PG.text(ctx, `x₁ = ${v.x[0] > 0 ? '+1' : '−1'}`, X(1) + cw * 0.6 + 2, v.x[0] > 0 ? xT + 1 : xB - 1, { C, size: 11, bold: true, color: C.ink, halo: true });
      // hidden states (or the effect of the first input)
      ctx.fillStyle = PG.rgba(C.slate, 0.07); ctx.fillRect(b.l, hT, b.r - b.l, hB - hT);
      const M = st.hm === 'flip' ? V.flip : V.S.h, sc = st.hm === 'flip' ? 0.5 : 1;
      for (let t = 1; t <= n; t++) for (let j = 0; j < N.nh; j++) square(ctx, b.l + (t - 1) * cw, hT + j * ch, cw, ch, M[t * N.nh + j] * sc, col, C.orange);
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(b.l, hT, b.r - b.l, hB - hT);
      ctx.save(); ctx.translate(14, (hT + hB) / 2); ctx.rotate(-Math.PI / 2); tick(ctx, C, 'units', 0, 0); ctx.restore(); tick(ctx, C, '1', b.l - 6, hT + ch / 2, 'right'); tick(ctx, C, String(N.nh), b.l - 6, hB - ch / 2, 'right');
      PG.text(ctx, st.hm === 'flip' ? 'effect of x₁ on the state: h(+1) − h(−1)' : 'hidden state h   ■ positive  □ negative', b.l, hB + 11, { C, size: 11, color: C.ink2 });
      // the gradient at every step, both networks on one scale
      const all = [].concat(...gradSeries('A').map(q => q.v), ...gradSeries('B').map(q => q.v)), e1 = Math.ceil(Math.log10(Math.max(...all, 1e-3)) + 0.05), e0 = Math.min(e1 - 3, Math.max(-12, Math.floor(Math.log10(Math.min(...all)))));
      const Y = q => gT + (gB - gT) * (e1 - Math.max(e0, Math.log10(q))) / (e1 - e0);
      decades(e0, e1, Math.max(2, Math.floor((gB - gT) / 24))).forEach(e => { line(ctx, [[b.l, Y(10 ** e)], [b.r, Y(10 ** e)]], PG.rgba(C.line, 0.8), 1); tick(ctx, C, p10(e), b.l - 6, Y(10 ** e), 'right'); });
      line(ctx, [[b.l, gT], [b.l, gB], [b.r, gB]], C.line, 1);
      tTicks(n, b.r - b.l).forEach(t => tick(ctx, C, String(t), X(t), gB + 11)); tick(ctx, C, 'step t', b.r, gB + 24, 'right');
      gradSeries(w).forEach((q, k) => {
        const pts = q.v.map((g, i) => [X(i + 1), Y(g)]); line(ctx, pts, k ? PG.rgba(col, 0.7) : col, k ? 1.4 : 2.4, k ? [2, 3] : dashOf(w));
        if (!k && cw > 7) pts.forEach(p => PG.marker(ctx, p[0], p[1], 2.4, w === 'A' ? 0 : 1, col));
      });
      const two = gradSeries(w).length > 1; PG.text(ctx, (st.gs === 'rel' ? 'share of the last step’s ' : 'size of ') + (two ? '∂ℓ/∂c (thick), ∂ℓ/∂h (dotted)' : '∂ℓ/∂h'), b.l, gT - 9, { C, size: 11, color: C.ink2 });
      // selection: a column, a square or a point
      if (sel && sel.t && (sel.kind === 'h' || sel.kind === 'g' || sel.kind === 'x')) {
        const t = Math.min(n, sel.t); ctx.fillStyle = PG.rgba(C.ink, 0.07); ctx.fillRect(b.l + (t - 1) * cw, xT, cw, gB - xT);
        if (sel.w === w) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2; if (sel.kind === 'h' && sel.j < N.nh) ctx.strokeRect(b.l + (t - 1) * cw, hT + sel.j * ch, cw, ch); else if (sel.kind === 'g') PG.marker(ctx, X(t), Y(gradSeries(w)[0].v[t - 1]), 5, w === 'A' ? 0 : 1, col, C.ink, 2); }
      }
      if (no) PG.waitTag(ctx, WAIT, (b.l + b.r) / 2, (hT + hB) / 2, C);
      c.map = { b, cw, hT, hB, ch, gT, xT, xB, n };
      const g = gradSeries(w)[0].v; c.el.setAttribute('aria-label', `Network ${w}, ${nm(R.o.cell)}, unrolled over ${n} steps ${no ? 'with its start weights. Not trained yet: press Train.' : `after ${R.it} training steps. It answers ${pct(V.acc)} of 200 new sequences correctly.`} Mean gradient norm at step 1: ${sci(g[0])}, at step ${n}: ${sci(g[n - 1])}. Arrow keys move through steps and units; the row below the units is the gradient.`);
    }
    // the vertical axis of a training curve: grid, numbers, and the function value → pixel. Shares start at 40%, a loss at 0;
    // gradient norms and the forecast loss use a logarithmic axis, with the ticks 1, 2, 5 when the range is short
    function yScale(ctx, C, b, cu, log, all, labels) {
      const vals = all.filter(q => q > 0 && isFinite(q)), grid = (y, s) => { line(ctx, [[b.l, y], [b.r, y]], PG.rgba(C.line, 0.8), 1); if (labels) tick(ctx, C, s, b.l - 6, y, 'right'); }, H = b.b - b.t; let Y;
      if (log) {
        const top = Math.max(...vals, 1), low = Math.min(...vals, 1), wide = Math.log10(top / low) > 2.4, e1 = wide ? Math.ceil(Math.log10(top)) : Math.log10(top * 1.15), e0 = wide ? Math.max(e1 - 9, Math.floor(Math.log10(low))) : Math.min(e1 - 0.8, Math.log10(low * 0.85));
        Y = q => b.t + H * (e1 - Math.max(e0, Math.log10(Math.max(1e-30, q)))) / (e1 - e0);
        if (wide) decades(e0, e1, Math.max(2, Math.floor(H / 26))).forEach(e => grid(Y(10 ** e), p10(e)));
        else { let last = 1e9; for (let e = Math.floor(e0); e <= e1; e++) for (const m of [1, 2, 5]) { const v = m * 10 ** e, y = Y(v); if (Math.log10(v) >= e0 && Math.log10(v) <= e1 && last - y > 15) { grid(y, String(+v.toPrecision(1))); last = y; } } }
      } else {
        const lo = cu === 'acc' ? 0.4 : 0, hi = cu === 'acc' ? 1 : Math.max(1, ...vals); Y = q => b.b - H * (Math.max(lo, q) - lo) / (hi - lo);
        (cu === 'acc' ? [[0.4, '40%'], [0.6, '60%'], [0.8, '80%'], [1, '100%']] : nice(0, hi, Math.max(2, Math.min(5, Math.floor(H / 34))))).forEach(([q, s]) => grid(Y(q), s));
      }
      return Y;
    }
    // the curve of one network: the right answers as they are; a loss or a norm of single batches thin, with its running mean over 10 on top
    function trace(ctx, C, pts, k, X, Y, cu, fine, lw) {
      if (!pts.length) return null;
      const col = colOf(C, k), P = v => pts.map((q, i) => [X(q[0]), Y(v[i])]), v = pts.map(q => q[1]), m = cu === 'loss' ? A.smooth(v, 10) : v;
      if (cu !== 'acc' && fine) line(ctx, P(v), PG.rgba(col, cu === 'loss' ? 0.3 : 0.9), 1.2, cu === 'gn' ? dashOf(k) : []);
      if (cu !== 'gn' || !fine) line(ctx, P(m), col, lw, dashOf(k));
      const e = P(m)[pts.length - 1]; PG.marker(ctx, e[0], e[1], 4.5, k === 'A' ? 0 : 1, col, C.surface, 1.2); return { y: e[1], x: e[0], v: m[m.length - 1] };
    }
    const vTxt = (cu, v) => (cu === 'acc' ? pct(v) : v >= 100 || v < 0.01 ? sci(v) : F(v, 2));
    // two numbers next to each other on the right: pushed apart when they would overlap
    const apart = (E, gap, lo, hi) => { const q = E.filter(Boolean).sort((a, b) => a.y - b.y); q.forEach(e => (e.ty = Math.max(lo, Math.min(hi, e.y)))); if (q.length > 1 && q[1].ty - q[0].ty < gap) { const m = Math.max(lo + gap / 2, Math.min(hi - gap / 2, (q[0].ty + q[1].ty) / 2)); q[0].ty = m - gap / 2; q[1].ty = m + gap / 2; } return q; };

    /* ---------- the versions of a scenario side by side: the same axes for all, the chosen one outlined ---------- */
    const cmpAt = p => { const m = cv.cmp && cv.cmp.map; if (!m) return null; const i = m.findIndex(q => p.x >= q.x && p.x < q.x + q.w && p.y >= q.y && p.y < q.y + q.h); return i < 0 ? null : i; };
    function drawCmp() {
      const s = curS(); if (!s || !cv.cmp) return;
      const { c, ctx, w, h, C } = start('cmp', [0, 0, 0, 0]), V = s.variants, narrow = w < 560, cols = narrow ? 2 : V.length, rows = Math.ceil(V.length / cols), part = s.set.p, cu = st.cu, loss = part === 'A' && cu === 'loss', E = s.E;
      const L0 = narrow ? 36 : 44, gx = narrow ? 8 : 12, top = 20, pw = (w - L0 - 8 - gx * (cols - 1)) / cols, ph = (h - top - 6) / rows, done = i => runs[i] && ended(runs[i].A) && ended(runs[i].B);
      const head = part === 'B' ? 'what the memory holds after each step (gray: the inputs, ▼ the write flag)' : part === 'C' ? `error by steps ahead${s.rel ? ', in standard deviations of the series' : ''}` : { acc: 'right answers on 200 new sequences', loss: 'loss, a running mean over 10 batches', gn: 'gradient norm of each batch, before clipping' }[cu];
      ctx.font = `700 12px ${C.font}`; title(ctx, C, ctx.measureText(head).width > w - 16 ? head.replace(' (gray: the inputs, ▼ the write flag)', '').replace(', in standard deviations of the series', ', in standard deviations') : head, 8, 11);
      const HZs = part === 'C' ? V.map((_, i) => (done(i) ? horizons(runs[i]) : null)) : null, un = i => (s.rel ? runs[i].P.sc.sd : 1);
      const all = part === 'A' ? V.flatMap((_, i) => (runs[i] ? ['A', 'B'].flatMap(k => (cu === 'acc' ? [1] : cu === 'loss' ? A.smooth(runs[i][k].loss, 10) : runs[i][k].gn)) : [])) : part === 'C' ? HZs.flatMap((q, i) => (q ? [...q.A.model, ...q.B.model, ...q.A.naive].map(v => v / un(i)) : [])) : [];
      c.map = V.map((v, i) => {
        const col = i % cols, row = Math.floor(i / cols), x = L0 + col * (pw + gx), y = top + row * ph, on = i === st.sv, hue = C[PG.SCN_COL[i]], b = { l: x + 2, r: x + pw - 8, t: y + (part === 'B' ? 57 : 44), b: y + ph - 24 }, r = runs[i];
        ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x - 3, y, pw + 4, ph - 3, 7); else ctx.rect(x - 3, y, pw + 4, ph - 3);
        ctx.fillStyle = PG.rgba(hue, on ? 0.1 : 0.03); ctx.fill(); ctx.strokeStyle = on ? hue : C.line; ctx.lineWidth = on ? 2 : 1; ctx.stroke();
        ctx.fillStyle = hue; ctx.fillRect(x + 4, y + 7, 4, 13); PG.text(ctx, v.name, x + 13, y + 14, { C, size: 12.5, bold: true });
        // the two results of a panel: with the names of the cells where they fit, else with the letters A and B
        const two = (names, vals) => {
          ctx.font = `700 11.5px ${C.font}`; const wide = n => n.reduce((a, q, j) => a + ctx.measureText(`${q} ${vals[j]}`).width, 40) <= pw - 6, n = names[0] !== names[1] && wide(names) ? names : ['A', 'B'];
          const a = `${n[0]} ${vals[0]}`, nx = x + 16 + ctx.measureText(a).width + 13;
          PG.marker(ctx, x + 8, y + 32, 4, 0, C.blue); PG.text(ctx, a, x + 16, y + 32, { C, size: 11.5, bold: true, color: C.blue }); PG.marker(ctx, nx, y + 32, 4, 1, C.purple); PG.text(ctx, `${n[1]} ${vals[1]}`, nx + 8, y + 32, { C, size: 11.5, bold: true, color: C.purple });
        };
        if (part === 'B') {
          const m = handRun(v.set.hc), X = t => b.l + 8 + (b.r - b.l - 14) * (t - 1) / 11, Y = q => (b.t + b.b) / 2 - (b.b - b.t) / 2 * q / 1.05, x0 = st.w === 'hand' && XB.length === 24 ? XB : A.handSeq().x;
          [-1, 0, 1].forEach(q => { line(ctx, [[b.l, Y(q)], [b.r, Y(q)]], PG.rgba(C.line, 0.9), 1); if (!col && (q === 0 || b.b - b.t > 26)) tick(ctx, C, String(q).replace('-', '−'), L0 - 8, Y(q), 'right'); });
          for (let t = 1; t <= 12; t++) { const q = x0[2 * t - 2]; ctx.fillStyle = PG.rgba(C.slate, 0.32); ctx.fillRect(X(t) - 4, Math.min(Y(0), Y(q)), 8, Math.max(1, Math.abs(Y(q) - Y(0)))); if (x0[2 * t - 1] > 0.5) PG.text(ctx, '▼', X(t), b.t - 4, { C, size: 11, bold: true, align: 'center' }); }
          line(ctx, m.map((q, k) => [X(k + 1), Y(q)]), C.teal, 2.6); m.forEach((q, k) => PG.marker(ctx, X(k + 1), Y(q), 3.4, 0, C.teal)); PG.marker(ctx, X(st.t), Y(m[Math.min(12, st.t) - 1]), 5.5, 0, C.gold, C.ink, 1.6);
          PG.text(ctx, pw < 170 ? `${F(m[0], 2)} → ${F(m[5], 2)}` : `step 1: ${F(m[0], 2)}, step 6: ${F(m[5], 2)}`, x + 6, y + 31, { C, size: 11.5, bold: true, color: C.teal });
          [1, 6, 12].forEach(t => tick(ctx, C, String(t), X(t), b.b + 11));
        } else {
          const start0 = part === 'A' ? 0 : 1, X = q => b.l + (b.r - b.l) * (q - start0) / ((part === 'A' ? E : 30) - start0);
          let Y;
          if (part === 'A') { Y = yScale(ctx, C, b, cu, cu === 'gn', all, false); if (!col) yScale(ctx, C, Object.assign({}, b, { l: L0 - 2, r: L0 - 2 }), cu, cu === 'gn', all, true); }
          else { const hi = all.length ? Math.max(...all, 0.01) * 1.05 : 1; Y = q => b.b - (b.b - b.t) * q / hi; nice(0, hi, Math.max(2, Math.min(4, Math.floor((b.b - b.t) / 30)))).forEach(([q, t]) => { line(ctx, [[b.l, Y(q)], [b.r, Y(q)]], PG.rgba(C.line, 0.8), 1); if (!col) tick(ctx, C, t, L0 - 8, Y(q), 'right'); }); }
          (part === 'A' ? [0, E / 2, E] : [1, 10, 20, 30]).forEach((q, k, l) => tick(ctx, C, String(q), X(q), b.b + 11, k === l.length - 1 ? 'right' : k ? 'center' : 'left'));
          if (part === 'A' && done(i)) {
            ctx.save(); ctx.beginPath(); ctx.rect(b.l - 2, b.t - 6, b.r - b.l + 8, b.b - b.t + 10); ctx.clip();
            const ref = cu === 'acc' ? 0.5 : loss ? Math.LN2 : null; if (ref) line(ctx, [[b.l, Y(ref)], [b.r, Y(ref)]], C.ink2, 1.2, [2, 4]);
            const X2 = q => X(Math.min(E, q)), en = ['A', 'B'].map(k => { const P = (cu === 'acc' ? r.accs[k].map(q => [q[0], q[1]]) : (cu === 'gn' ? r[k].gn : r[k].loss).map((q, j) => [j + 1, q])).filter(q => q[0] <= E); return trace(ctx, C, P, k, X2, Y, cu, false, cu === 'gn' ? 1.2 : 2.2); });
            ctx.restore(); if (en[0] && en[1]) two(['A', 'B'].map(k => nm(r[k].o.cell)), en.map(e => vTxt(cu, e.v)));
          } else if (part === 'C' && HZs[i]) {
            const q = HZs[i], ln = (v, col, lw, d) => line(ctx, v.map((z, k) => [X(k + 1), Y(z / un(i))]), col, lw, d); if (r.P.noise > 0) ln(q.A.naive.map(() => r.P.noise), C.green, 1.6, [8, 3, 2, 3]);
            ln(q.A.naive, C.gold, 2.2, [2, 3]); ln(q.A.model, C.blue, 2.4, []); ln(q.B.model, C.purple, 2.4, [7, 4]); const at = s.rel ? 9 : 0; two(['A', 'B'].map(k => nm(runs[i][k].o.cell)), ['A', 'B'].map(k => F(q[k].model[at] / un(i), 2)));
          }
          if (!done(i)) PG.text(ctx, 'not trained', (b.l + b.r) / 2, (b.t + b.b) / 2, { C, size: 12, align: 'center', color: C.ink2, halo: true });
        }
        return { x, y, w: pw, h: ph };
      });
      c.el.setAttribute('aria-label', `The versions of “${s.name}” side by side: ${V.map((v, i) => `${v.name}: ${resultTxt(s, i)}`).join('; ')}. Left and right choose a version.`);
    }
    function drawCurve() {
      const inA = st.part === 'A', { c, ctx, w, h, C, b } = start('curve', [46, 52, 36, 30]), R = inA ? { A: RA, B: RB } : { A: WA, B: WB }, cu = inA ? st.cu : 'loss', sel = insp.active();
      const it = Math.max(R.A.it, R.B.it), n = Math.max(inA ? openA() : A.STEPS.wave, it), X = i => b.l + (b.r - b.l) * i / n, log = cu === 'gn' || !inA;
      const no = blank(R.A), S = w0 => (no ? [] : cu === 'acc' ? accs[w0].map(q => [q[0], q[1]]) : (cu === 'gn' ? R[w0].gn : R[w0].loss).map((q, i) => [i + 1, q]));
      const Y = yScale(ctx, C, b, cu, log, S('A').concat(S('B')).map(q => q[1]), true);
      line(ctx, [[b.l, b.t], [b.l, b.b], [b.r, b.b]], C.line, 1);
      const sp = [50, 100, 200, 250, 500].find(k => n / k <= Math.max(3, w / 90)) || 500; for (let i = 0; i <= n; i += sp) tick(ctx, C, String(i), X(i), b.b + 11, i ? 'center' : 'left'); tick(ctx, C, 'training step', b.r, b.b + 23, 'right');
      const ref = cu === 'acc' ? [0.5, 'guessing'] : cu === 'loss' && inA ? [Math.LN2, 'guessing: ln 2'] : cu === 'gn' && (R.A.o.C || R.B.o.C) ? [cfgA().C, 'clipping threshold C'] : null;
      if (ref) line(ctx, [[b.l, Y(ref[0])], [b.r, Y(ref[0])]], C.ink2, 1.2, [3, 3]);
      const ends = ['A', 'B'].map(k => { const e = trace(ctx, C, S(k), k, X, Y, cu, true, 2.6); return e && Object.assign(e, { k }); });
      apart(ends, 15, b.t + 4, b.b - 6).forEach(e => PG.text(ctx, vTxt(cu, e.v), e.x + 9, e.ty, { C, size: 12, bold: true, color: colOf(C, e.k), halo: true }));
      if (ref) PG.text(ctx, cu === 'acc' ? 'dashed line: guessing' : ref[1], cu === 'acc' ? (b.l + b.r) / 2 + 60 : b.r - 4, cu === 'acc' ? b.b - 8 : Y(ref[0]) + (Y(ref[0]) - 10 < b.t + 6 ? 11 : -10), { C, size: 11, align: 'right', color: C.ink2, halo: true });
      let lx = 8; ['A', 'B'].forEach(k => { PG.abBadge(ctx, k, lx, 15, colOf(C, k), nm(R[k].o.cell), { C, size: 12 }); lx += 36 + measure(ctx, C, nm(R[k].o.cell), 12); });
      const tt = { acc: 'right answers on 200 new sequences', loss: inA ? 'loss: each batch thin, mean of 10 thick' : 'training loss (thick: mean of 10)', gn: 'gradient norm of each batch, before clipping' }[cu]; if (lx + measure(ctx, C, tt, 12) < w - (inA ? 215 : 10)) title(ctx, C, tt, lx + 2, 15);
      if (sel && sel.kind === 'it' && sel.i <= it) {   // the step under the pointer, with both values next to the line
        const x = X(sel.i), left = x > b.r - 110; line(ctx, [[x, b.t], [x, b.b]], C.ink, 1.3, [3, 3]); PG.text(ctx, `step ${sel.i}`, x + (left ? -7 : 7), b.t + 7, { C, size: 11.5, bold: true, align: left ? 'right' : 'left', halo: true });
        const at = k => { const q = S(k), e = cu === 'acc' ? q.filter(z => z[0] <= sel.i).pop() : q[sel.i - 1]; return e && isFinite(e[1]) ? { k, v: e[1], y: Y(e[1]) } : null; };
        apart(['A', 'B'].map(at), 16, b.t + 24, b.b - 8).forEach(e => { PG.marker(ctx, x, e.y, 4.5, e.k === 'A' ? 0 : 1, colOf(C, e.k), C.surface, 1.2); PG.text(ctx, `${e.k}: ${vTxt(cu, e.v)}`, x + (left ? -9 : 9), e.ty, { C, size: 12, bold: true, align: left ? 'right' : 'left', color: colOf(C, e.k), halo: true }); });
      }
      c.map = { b, n, it }; if (no) PG.waitTag(ctx, WAIT, (b.l + b.r) / 2, (b.t + b.b) / 2 - 8, C);
      c.el.setAttribute('aria-label', no ? 'Training curves. Not trained yet: press Train.' : inA ? `Training curves over ${it} steps: ${tt}. Now A ${pct(vizA().A.acc)} right, B ${pct(vizA().B.acc)} right. Arrow keys move through the steps.` : `Training loss over ${it} steps, on a logarithmic scale. Arrow keys move through the steps.`);
    }

    /* ---------- Part B: drawing ---------- */
    const valB = (b, t, j) => (b === 'c' ? SB.c : SB[b])[t * NB.nh + j];
    function drawMap() {
      { const C = PG.col(), sq = (col, t) => ({ s: 1, r: 5.2, fill: PG.rgba(col, 0.5), t }), rw = MAPROWS[NB.cell], own = st.w === 'hand' ? C.teal : colOf(C, st.w);
        PG.key(cv.map).set(NB.nh > 1 ? [] : [].concat(   // with more units the picture says it itself
rw.some(g => ISGATE[g]) ? sq(C.gold, 'gate, 0 to 1') : [], rw.some(g => !ISGATE[g] && g !== 'h') ? sq(own, 'positive') : [], rw.includes('h') ? sq(C.maroon, 'positive, hidden state h') : [], sq(C.orange, 'negative'))); }
      const { c, ctx, w, h, C, b } = start('map', [w0() ? 92 : 118, 12, 30, 28]), rows = MAPROWS[NB.cell], nh = NB.nh, col = st.w === 'hand' ? C.teal : colOf(C, st.w), sel = insp.active(), num1 = nh === 1;
      const xh = NB.nx > 1 ? 62 : 38, top = b.t + xh + 8, gap = 7, rh = Math.min(num1 ? 34 : 150, (b.b - top - gap * (rows.length - 1)) / rows.length), ch = rh / nh, cw = (b.r - b.l) / TB, X = t => b.l + (t - 0.5) * cw;
      if (st.w === 'hand') title(ctx, C, `${nm(NB.cell)} set by hand, 1 unit`, 10, 14); else PG.abBadge(ctx, st.w, 8, 14, col, `${nm(NB.cell)} trained in Part A, ${nh} units`, { C, size: 12 });
      if (w > 560) PG.text(ctx, num1 ? 'faint: steps still to come' : '■ positive  □ negative  faint: steps still to come', b.r, 14, { C, size: 11, align: 'right', color: C.ink2 });
      const m = b.t + 19, s = 17 / Math.max(1, ...Array.from({ length: TB }, (_, t) => Math.abs(XB[t * NB.nx])));
      PG.text(ctx, NB.nx > 1 ? 'value x' : 'input x', b.l - 8, m, { C, size: 11.5, align: 'right' }); line(ctx, [[b.l, m], [b.r, m]], C.line, 1);
      for (let t = 1; t <= TB; t++) { const q = XB[(t - 1) * NB.nx], late = t > st.t; ctx.globalAlpha = late ? 0.35 : 1; ctx.fillStyle = t === 1 && !num1 ? C.gold : C.slate; ctx.fillRect(X(t) - cw * 0.3, Math.min(m, m - q * s), cw * 0.6, Math.max(1, Math.abs(q * s))); if (num1 && cw > 30) PG.text(ctx, F(q, 1), X(t), q >= 0 ? m + 9 : m - 9, { C, size: 11, align: 'center' }); if (NB.nx > 1) { const f = XB[(t - 1) * 2 + 1] > 0.5; PG.text(ctx, f ? (cw > 44 ? '▼ write' : '▼') : '·', X(t), b.t + 52, { C, size: 11, bold: f, align: 'center', color: f ? C.ink : C.ink2 }); } ctx.globalAlpha = 1; }
      if (NB.nx > 1) PG.text(ctx, 'write flag', b.l - 8, b.t + 52, { C, size: 11.5, align: 'right' });
      const cm = SB.c ? Math.max(1, ...SB.c.map(Math.abs)) : 1, tops = [];
      rows.forEach((g, k) => {
        const y = top + k * (rh + gap), colr = ISGATE[g] ? C.gold : g === 'h' ? C.maroon : col; tops.push(y);
        ctx.fillStyle = PG.rgba(C.slate, 0.07); ctx.fillRect(b.l, y, b.r - b.l, rh);
        PG.text(ctx, w0() ? GATE[g].replace(' state', '').replace(' gate', '') : GATE[g], b.l - 8, y + rh / 2, { C, size: 11.5, align: 'right' });
        for (let t = 1; t <= TB; t++) { ctx.globalAlpha = t > st.t ? 0.25 : 1; for (let j = 0; j < nh; j++) { const q = valB(g, t, j); if (num1) { ctx.fillStyle = PG.rgba(q < 0 ? C.orange : colr, 0.08 + 0.42 * Math.min(1, Math.abs(q) / (g === 'c' ? cm : 1))); ctx.fillRect(b.l + (t - 1) * cw + 1, y + 1, cw - 2, rh - 2); if (cw > 26) PG.text(ctx, F(q, 2), X(t), y + rh / 2, { C, size: cw > 40 ? 12 : 11, align: 'center' }); } else square(ctx, b.l + (t - 1) * cw, y + j * ch, cw, ch, q / (g === 'c' ? cm : 1), colr, C.orange); } ctx.globalAlpha = 1; }
        if (!num1) { ctx.strokeStyle = PG.rgba(C.ink, 0.5); ctx.lineWidth = 1; ctx.strokeRect(b.l, y + st.j * ch, b.r - b.l, ch); }
      });
      const end = tops[tops.length - 1] + rh; ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.strokeRect(b.l + (st.t - 1) * cw, b.t - 2, cw, end - b.t + 4);
      if (sel && sel.kind === 'v' && rows.includes(sel.b) && sel.t <= TB && sel.j < nh) { ctx.lineWidth = 2.6; ctx.strokeStyle = C.ink; const k = rows.indexOf(sel.b); ctx.strokeRect(b.l + (sel.t - 1) * cw, tops[k] + sel.j * ch, cw, ch); }
      tTicks(TB, b.r - b.l).forEach(t => tick(ctx, C, String(t), X(t), end + 12)); tick(ctx, C, 'step t', b.l - 8, end + 12, 'right');
      c.map = { b, cw, tops, rh, ch, rows };
      c.el.setAttribute('aria-label', `${nm(NB.cell)} cell with ${nh} unit${nh > 1 ? 's' : ''} over ${TB} steps; now at step ${st.t}, unit ${st.j + 1}: ${rows.map(g => `${GATE[g]} ${F(valB(g, st.t, st.j), 2)}`).join(', ')}. Arrow keys move through steps and rows.`);
    }
    const w0 = () => cv.map && cv.map.el.clientWidth < 520;
    // the state update of unit j at step t as a chain of bars
    function updRows() {
      const t = st.t, j = st.j, n = NB.nh, u = (t - 1) * n + j, v = t * n + j;
      if (NB.cell === 'lstm') { const c = SB.c[v], th = Math.tanh(c); return [['old cell state', SB.c[u], 'slate'], ['kept: f · old c', SB.f[v] * SB.c[u], 'gold'], ['written: i · g', SB.i[v] * SB.g[v], 'teal'], ['new cell state c', c, 'purple', 1], ['tanh(c)', th, 'slate'], ['shown: h = o · tanh(c)', SB.h[v], 'rose', 1]]; }
      if (NB.cell === 'gru') return [['old state h', SB.h[u], 'slate'], ['kept: z · old h', SB.z[v] * SB.h[u], 'gold'], ['candidate n', SB.n[v], 'slate'], ['written: (1 − z) · n', (1 - SB.z[v]) * SB.n[v], 'teal'], ['new state h', SB.h[v], 'rose', 1]];
      const q = A.terms(NB, SB, t, 'h', j), sum = f => q.terms.filter(e => e.from === f).reduce((s, e) => s + e.p, 0); return [['old state h', SB.h[u], 'slate'], ['from the old state', sum('h'), 'gold'], ['from the input', sum('x'), 'teal'], ['bias b', q.b, 'slate'], ['sum', q.z, 'purple', 1], ['new h = tanh(sum)', q.a, 'rose', 1]];
    }
    function bars(key, rows, head, wide) {
      const { c, ctx, w, h, C, b } = start(key, [wide, 50, 36, 8]), top = Math.max(1, ...rows.map(r => Math.abs(r[1]))), X = v => (b.l + b.r) / 2 + (b.r - b.l) / 2 * v / top, rh = Math.min(34, (b.b - b.t) / rows.length);
      title(ctx, C, head, 10, 15); line(ctx, [[X(0), b.t], [X(0), b.t + rh * rows.length]], C.ink2, 1);
      rows.forEach(([n, v, col, strong], i) => { const y = b.t + i * rh; if (strong) { ctx.fillStyle = PG.rgba(C[col], 0.1); ctx.fillRect(4, y, w - 8, rh - 1); } PG.text(ctx, n, b.l - 8, y + rh / 2, { C, size: 11.5, bold: !!strong, align: 'right' }); ctx.fillStyle = PG.rgba(C[col], v < 0 ? 0.25 : 0.8); ctx.strokeStyle = C[col]; ctx.lineWidth = 1.3; const x = Math.min(X(0), X(v)), ww = Math.max(1, Math.abs(X(v) - X(0))); ctx.fillRect(x, y + 4, ww, rh - 9); ctx.strokeRect(x, y + 4, ww, rh - 9); PG.text(ctx, F(v, 3), w - 6, y + rh / 2, { C, size: 11.5, bold: !!strong, align: 'right' }); });
      c.map = { b, rh, n: rows.length }; c.el.setAttribute('aria-label', head + ': ' + rows.map(r => `${r[0]} ${F(r[1], 3)}`).join(', ') + '. Enter explains it.');
    }
    function drawUpd() { bars('upd', updRows(), `State update${NB.nh > 1 ? ` of unit ${st.j + 1}` : ''} at step ${st.t}`, 158); }
    const TN = q => (q.from === 'x' ? (NB.nx > 1 ? (q.k ? 'write flag' : 'value x') : 'input xₜ') : `${st.b === 'n' ? 'r · ' : ''}h of unit ${q.k + 1}`);
    function drawSum() {
      const q = A.terms(NB, SB, st.t, st.b, st.j), big = q.terms.slice().sort((x, y) => Math.abs(y.p) - Math.abs(x.p)), show = big.slice(0, 4), rest = big.slice(4), rows = show.map(e => [TN(e), e.p, e.from === 'x' ? 'teal' : 'slate']);
      if (rest.length) rows.push([`${rest.length} smaller terms`, rest.reduce((s, e) => s + e.p, 0), 'slate']);
      rows.push(['bias', q.b, 'slate'], ['sum', q.z, 'purple', 1], [(ISGATE[st.b] ? 'σ(sum) = ' : 'tanh(sum) = ') + st.b, q.a, ISGATE[st.b] ? 'gold' : 'rose', 1]);
      bars('sum', rows, `Inside ${GATE[st.b]}`, 124);
    }
    function drawDecay() {
      const { c, ctx, C, b } = start('decay', [50, 20, 44, 34]), q = qB(), X = k => b.l + (b.r - b.l) * k / q.k, Y = v => b.b - (b.b - b.t) * v, k1 = Math.floor(gk), pts = []; for (let k = 0; k <= k1; k++) pts.push([X(k), Y(q.f ** k)]);
      title(ctx, C, `Left of the memory when a gate keeps ${pct(q.f)} per step`, 12, 16);
      [0, 0.25, 0.5, 0.75, 1].forEach(v => { line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], PG.rgba(C.line, 0.8), 1); tick(ctx, C, pct(v), b.l - 6, Y(v), 'right'); });
      for (let k = 0; k <= q.k; k += q.k / 5) tick(ctx, C, String(Math.round(k)), X(k), b.b + 12); tick(ctx, C, 'steps', b.r, b.b + 26, 'right');
      line(ctx, pts, C.purple, 2.6); const e = pts[pts.length - 1]; PG.marker(ctx, e[0], e[1], 5.5, 1, C.purple, C.surface, 1.4);
      if (gk) PG.text(ctx, left(q, gk), Math.min(b.r - 44, e[0] + 12), e[1] - (e[0] + 56 > b.r ? 32 : 10), { C, size: 13, bold: true, halo: true });
      c.el.setAttribute('aria-label', gk ? `After ${gk} steps ${left(q, gk)} is left.` : 'Nothing multiplied yet.');
    }

    /* ---------- Part C: drawing ---------- */
    function drawSer() {
      const no = blank(WA), hide = no || (G() && !guessDone()), { c, ctx, w, h, C, b } = start('ser', [48, 14, 38, 30]), v = vizC(), x0 = x0C(), o = P.nt + st.o, free = st.vw === 'free' || G(), sel = insp.active();
      const get = k => (free ? (t => (t >= o ? v[k].free[t - o] : NaN)) : t => (t >= P.nt ? v[k].one[t] : NaN)), last = t => (free ? (t >= o ? P.z[o - 1] : NaN) : t >= P.nt ? P.z[t - 1] : NaN);
      let lo = Infinity, hi = -Infinity; for (let t = x0; t < P.n; t++) { lo = Math.min(lo, P.z[t]); hi = Math.max(hi, P.z[t]); } const pad = 0.12 * (hi - lo || 1); lo -= pad; hi += pad;
      const X = t => b.l + (b.r - b.l) * (t + 1 - x0 - 0.5) / (P.n - x0), Y = z => b.t + (b.b - b.t) * (hi - Math.max(lo, Math.min(hi, z))) / (hi - lo);
      ctx.fillStyle = PG.rgba(C.slate, 0.12); ctx.fillRect(b.l, b.t, X(P.nt - 0.5) - b.l, b.b - b.t); PG.text(ctx, 'training part', b.l + 6, b.t + 9, { C, size: 11, color: C.ink2 }); PG.text(ctx, 'test part', X(P.nt - 0.5) + 6, b.t + 9, { C, size: 11, color: C.ink2, halo: true });
      nice(unit(lo), unit(hi), 5).forEach(([u, s]) => { const z = P.sc.to(u); tick(ctx, C, s, b.l - 6, Y(z), 'right'); line(ctx, [[b.l, Y(z)], [b.r, Y(z)]], PG.rgba(C.line, 0.7), 1); });
      const sp = [5, 10, 20, 50, 100].find(k => (P.n - x0) / k <= w / 60) || 200; for (let t = Math.ceil((x0 + 1) / sp) * sp; t <= P.n; t += sp) tick(ctx, C, String(t), X(t - 1), b.b + 11); tick(ctx, C, 'position in the series', b.r, b.b + 24, 'right');
      const poly = f => { const p = []; for (let t = x0; t < P.n; t++) { const z = f(t); if (isFinite(z)) p.push([X(t), Y(z)]); } return p; };
      ctx.save(); ctx.beginPath(); ctx.rect(b.l, b.t, b.r - b.l, b.b - b.t); ctx.clip();
      const act = poly(t => P.z[t]); line(ctx, act, PG.rgba(C.ink, 0.55), 1.2); act.forEach(p => { ctx.beginPath(); ctx.arc(p[0], p[1], 1.9, 0, 7); ctx.fillStyle = PG.rgba(C.ink, 0.75); ctx.fill(); });
      if (!hide) { line(ctx, poly(last), C.gold, 2, [2, 3]); ['A', 'B'].forEach(k => line(ctx, poly(get(k)), colOf(C, k), 2.4, dashOf(k))); }
      if (free) line(ctx, [[X(o - 0.5), b.t], [X(o - 0.5), b.b]], C.ink, 1.6, [5, 4]);
      ctx.restore();
      if (sel && sel.kind === 'tp' && sel.t >= x0 && sel.t < P.n) { line(ctx, [[X(sel.t), b.t], [X(sel.t), b.b]], C.ink, 1.2, [3, 3]); PG.marker(ctx, X(sel.t), Y(P.z[sel.t]), 4, 0, C.ink); if (!hide) ['A', 'B'].forEach((k, q) => { const z = get(k)(sel.t); if (isFinite(z)) PG.marker(ctx, X(sel.t), Y(z), 4.5, q, colOf(C, k), C.surface, 1.2); }); }
      let lx = 8; ['A', 'B'].forEach(k => { const s = nm(k === 'A' ? WA.o.cell : WB.o.cell); PG.abBadge(ctx, k, lx, 15, colOf(C, k), s, { C, size: 12 }); lx += 36 + measure(ctx, C, s, 12); });
      line(ctx, [[lx, 15], [lx + 20, 15]], C.gold, 2, [2, 3]); PG.text(ctx, 'last value', lx + 25, 15, { C, size: 11.5, color: C.ink2 }); lx += 38 + measure(ctx, C, 'last value', 11.5); PG.marker(ctx, lx, 15, 2.6, 0, C.ink); PG.text(ctx, 'true series', lx + 8, 15, { C, size: 11.5, color: C.ink2 });
      if (w > 560) PG.text(ctx, free ? 'free running from the dashed line' : 'one step ahead', b.r, 15, { C, size: 12, bold: true, align: 'right' });
      if (no) PG.waitTag(ctx, WAIT, (b.l + b.r) / 2, b.b - 16, C);
      c.map = { b, X, x0, k: (b.r - b.l) / (P.n - x0) };
      c.el.setAttribute('aria-label', `The series from position ${x0 + 1} to ${P.n}; the test part starts at ${P.nt + 1}. ${no ? 'Not trained yet: press Train to see the forecasts.' : hide ? 'The forecasts appear after your guess.' : `Mean absolute one-step error on the test part: A ${F(v.A.e.model, dC())}, B ${F(v.B.e.model, dC())}, last value ${F(v.A.e.naive, dC())}.`} Arrow keys move along the series.`);
    }
    function drawHor() {
      const no = blank(WA), hide = no || (G() && !guessDone()), { c, ctx, w, C, b } = start('hor', [48, 14, 36, 30]); vizC();
      title(ctx, C, 'free-running error by horizon', 10, 15);
      if (hide) { PG.text(ctx, no ? 'Press Train: the errors appear here' : 'Appears after your guess.', (b.l + b.r) / 2, (b.t + b.b) / 2, { C, size: 13, align: 'center', color: C.ink2 }); c.map = null; c.el.setAttribute('aria-label', `Error by horizon; appears after ${no ? 'the training' : 'your guess'}.`); return; }
      const S = [['A', HZ.A.model], ['B', HZ.B.model]], nv = HZ.A.naive, hi = Math.max(...nv, ...HZ.A.model, ...HZ.B.model) * 1.08 || 1, X = k => b.l + (b.r - b.l) * (P.H > 1 ? (k - 1) / (P.H - 1) : 0.5), Y = v => b.b - (b.b - b.t) * v / hi, sel = insp.active();
      nice(0, hi, 4).forEach(([u, s]) => { line(ctx, [[b.l, Y(u)], [b.r, Y(u)]], PG.rgba(C.line, 0.8), 1); tick(ctx, C, s, b.l - 6, Y(u), 'right'); });
      tTicks(P.H, b.r - b.l).forEach(k => tick(ctx, C, String(k), X(k), b.b + 11)); tick(ctx, C, 'steps ahead', b.r, b.b + 23, 'right');
      const fl = floorC(); if (fl > 0) { line(ctx, [[b.l, Y(fl)], [b.r, Y(fl)]], C.green, 1.4, [8, 3, 2, 3]); PG.text(ctx, 'noise alone', b.r - 2, Y(fl) + 9, { C, size: 11, align: 'right', color: C.ink2, halo: true }); }
      line(ctx, nv.map((v, i) => [X(i + 1), Y(v)]), C.gold, 2.2, [2, 3]); 
      S.forEach(([k, v]) => line(ctx, v.map((e, i) => [X(i + 1), Y(e)]), colOf(C, k), 2.4, dashOf(k)));
      // the label goes next to the baseline: the highest place where no curve runs through it, else the clearest one
      const near = (q, x, y) => { let g = 1e9; for (let k = 0; k + 1 < q.length; k++) for (let u = 0; u <= 1; u += 0.125) { const px = X(k + 1) + u * (X(k + 2) - X(k + 1)); if (Math.abs(px - x) < 34) g = Math.min(g, Math.abs(Y(q[k] + u * (q[k + 1] - q[k])) - y)); } return g; };
      let best = [-1, b.l + 34, b.t + 9];
      nv.forEach((v, i) => { const x = X(i + 1); if (x < b.l + 34 || x > b.r - 34) return;
        [-12, 14].forEach(dy => { const y = Y(v) + dy; if (y < 24 || y > b.b - 8) return;
          const gap = Math.min(10, near(nv, x, y), near(S[0][1], x, y) - 2, near(S[1][1], x, y) - 2, fl > 0 ? Math.abs(Y(fl) - y) : 99) + 0.5 * v / hi; if (gap > best[0]) best = [gap, x, y]; }); });
      PG.text(ctx, 'last value', best[1], best[2], { C, size: 11.5, bold: true, align: 'center', halo: true });
      if (sel && sel.kind === 'hz' && sel.h <= P.H) { line(ctx, [[X(sel.h), b.t], [X(sel.h), b.b]], C.ink, 1.2, [3, 3]); S.forEach(([k, v], q) => PG.marker(ctx, X(sel.h), Y(v[sel.h - 1]), 4.5, q, colOf(C, k), C.surface, 1.2)); }
      c.map = { b }; c.el.setAttribute('aria-label', `Mean absolute error of free-running forecasts by horizon. One step ahead: A ${F(S[0][1][0], dC())}, B ${F(S[1][1][0], dC())}, last value ${F(nv[0], dC())}. ${P.H} steps ahead: A ${F(S[0][1][P.H - 1], dC())}, B ${F(S[1][1][P.H - 1], dC())}, last value ${F(nv[P.H - 1], dC())}. Arrow keys move through the horizons.`);
    }

    function pick(key, p) {
      const c = cv[key], m = c && c.map; if (!m && key !== 'upd' && key !== 'sum') return null;
      if (key === 'uA' || key === 'uB') {
        const w = key[1], t = Math.floor((p.x - m.b.l) / m.cw) + 1;
        if (p.y < 26 && p.x > m.b.r - 130) return blank(RA) ? null : { kind: 'out', id: w, w };
        if (t < 1 || t > m.n) return null;
        if (p.y < m.xB + 3) return { kind: 'x', id: 'x' + t, t }; if (p.y >= m.hT && p.y < m.hB) { const j = Math.floor((p.y - m.hT) / m.ch); return { kind: 'h', id: `${w}${t}_${j}`, w, t, j }; }
        return p.y > m.hB + 20 ? { kind: 'g', id: w + t, w, t } : null;
      }
      if (key === 'curve') { const i = Math.round((p.x - m.b.l) / (m.b.r - m.b.l) * m.n); return i >= 1 && i <= m.it && p.y > m.b.t - 6 ? { kind: 'it', id: 'i' + i, i } : null; }
      if (key === 'map') { const t = Math.floor((p.x - m.b.l) / m.cw) + 1; if (t < 1 || t > TB) return null; if (p.y < m.tops[0] - 3) return { kind: 'in', id: 'in' + t, t }; const k = m.tops.findIndex(y => p.y >= y && p.y < y + m.rh); if (k < 0) return null; const j = Math.min(NB.nh - 1, Math.floor((p.y - m.tops[k]) / m.ch)); return { kind: 'v', id: `${m.rows[k]}${t}_${j}`, b: m.rows[k], t, j }; }
      if (key === 'upd') return { kind: 'up', id: 'up' }; if (key === 'sum') return { kind: 'v', id: `${st.b}${st.t}_${st.j}`, b: st.b, t: st.t, j: st.j };
      if (key === 'ser') { const t = Math.floor((p.x - m.b.l) / m.k) + m.x0; return t >= m.x0 && t < P.n ? { kind: 'tp', id: 't' + t, t } : null; }
      if (key === 'hor') { const h = Math.round((p.x - m.b.l) / (m.b.r - m.b.l) * (P.H - 1)) + 1; return h >= 1 && h <= P.H ? { kind: 'hz', id: 'h' + h, h } : null; }
      return null;
    }

    /* ---------- Inspector ---------- */
    const insp = PG.inspector(L.insp, { explain, idle, onPin: () => drawAll() });
    const sgn = v => (v < 0 ? '-' : '+'), ab = v => T(Math.abs(v), 3);
    // one unit of one block, with its full sum: the largest terms in the table, the sum and the value in the formula
    function sumCard(N, S, t, b, j, who, x0name) {
      const q = A.terms(N, S, t, b, j), act = ISGATE[b] ? '\\sigma' : '\\tanh', big = q.terms.slice().sort((x, y) => Math.abs(y.p) - Math.abs(x.p)).slice(0, 5), hs = q.terms.filter(e => e.from === 'h').reduce((s, e) => s + e.p, 0), xs = q.terms.filter(e => e.from === 'x').reduce((s, e) => s + e.p, 0);
      const W = b === 'h' ? 'W_h\\mathbf{h}_{t-1} + W_x\\mathbf{x}_t + \\mathbf{b}' : b === 'n' ? 'W_n[\\mathbf{r}_t\\odot\\mathbf{h}_{t-1},\\mathbf{x}_t]+\\mathbf{b}_n' : `W_${b}[\\mathbf{h}_{t-1},\\mathbf{x}_t]+\\mathbf{b}_${b}`;
      const say = { f: 'How much of the old cell state this unit keeps: 1 keeps all of it, 0 erases it.', i: 'How much of the candidate this unit writes into its cell state.', g: 'The new value that could be written into the cell state.', o: 'How much of the cell state the unit shows as its hidden state.', z: 'How much of the old state this unit keeps; the rest, 1 − z, comes from the candidate.', r: 'How much of the old state is used to form the candidate.', n: 'The new value that is blended into the state.', h: 'The new state: the old state and the input, weighted, summed and squashed.' }[b];
      return { kicker: `${who} · step ${t}, unit ${j + 1}`, title: `${GATE[b]} = ${F(q.a, 3)}`, color: C0(ISGATE[b] ? 'gold' : 'teal'), body: say, tex: [`\\mathbf{${b}}_t = ${act}(${W})`, `${act}(${T(hs, 3)} ${sgn(xs)} ${ab(xs)} ${sgn(q.b)} ${ab(q.b)}) = ${act}(${T(q.z, 3)}) = ${T(q.a, 3)}`],
        rows: big.map(e => [e.from === 'x' ? (N.nx > 1 ? (e.k ? 'write flag' : 'value x') : x0name || 'input x') : `${b === 'n' ? 'r · ' : ''}h of unit ${e.k + 1}`, `${F(e.w, 3)} × ${F(e.v, 3)} = ${F(e.p, 3)}`]).concat([['bias', F(q.b, 3)]]), foot: q.terms.length > 5 ? `The five largest of ${q.terms.length} terms. The formula adds, in order, all state terms, all input terms and the bias.` : 'The formula adds, in order, the state terms, the input terms and the bias.' };
    }
    function stateCard(N, S, t, j, who, b) {   // c_t or h_t of a gated cell
      const n = N.nh, u = (t - 1) * n + j, v = t * n + j, kick = `${who} · step ${t}, unit ${j + 1}`;
      if (N.cell === 'lstm' && b === 'c') return { kicker: kick, title: `cell state c = ${F(S.c[v], 3)}`, color: C0('purple'), body: 'The long-term memory. The old value is scaled by the forget gate, then the gated candidate is added. No weight matrix and no squashing on this path.', tex: ['c_t = f_t\\,c_{t-1} + i_t\\,g_t', `${T(S.f[v], 3)}\\cdot(${T(S.c[u], 3)}) + ${T(S.i[v], 3)}\\cdot(${T(S.g[v], 3)}) = ${T(S.c[v], 3)}`], rows: [['kept f · c', F(S.f[v] * S.c[u], 3)], ['written i · g', F(S.i[v] * S.g[v], 3)]] };
      if (N.cell === 'lstm') return { kicker: kick, title: `hidden state h = ${F(S.h[v], 3)}`, color: C0('rose'), body: 'What the rest of the network sees: the squashed cell state, scaled by the output gate.', tex: ['h_t = o_t\\tanh(c_t)', `${T(S.o[v], 3)}\\cdot\\tanh(${T(S.c[v], 3)}) = ${T(S.h[v], 3)}`], rows: [['output gate o', F(S.o[v], 3)], ['cell state c', F(S.c[v], 3)], ['tanh(c)', F(Math.tanh(S.c[v]), 3)]] };
      if (N.cell === 'gru') return { kicker: kick, title: `hidden state h = ${F(S.h[v], 3)}`, color: C0('rose'), body: 'A weighted average of the old state and the candidate. The update gate z sets the weights, and they always add to 1.', tex: ['h_t = z_t\\,h_{t-1} + (1-z_t)\\,n_t', `${T(S.z[v], 3)}\\cdot(${T(S.h[u], 3)}) + ${T(1 - S.z[v], 3)}\\cdot(${T(S.n[v], 3)}) = ${T(S.h[v], 3)}`], rows: [['update gate z', F(S.z[v], 3)], ['reset gate r', F(S.r[v], 3)], ['candidate n', F(S.n[v], 3)]] };
      return sumCard(N, S, t, 'h', j, who);
    }
    function gradCard(w, t) {
      const R = w === 'A' ? RA : RB, N = R.net, V = vizA()[w], n = R.o.T, S = V.S, g = V.grads, nh = N.nh, at = q => A.normAt(q, t, nh), main = g.c || g.h, per = t < n ? Math.pow(main[t - 1] / (main[n - 1] || 1), 1 / (n - t)) : 1, who = `Network ${w} · ${nm(N.cell)} · step ${t}`, rows = [];
      rows.push(['mean over 32 sequences, ∂ℓ/∂h', sci(g.h[t - 1])]); if (g.c) rows.push(['mean, ∂ℓ/∂c (thick curve)', sci(g.c[t - 1])]); rows.push(['share of the last step', sci(main[t - 1] / (main[n - 1] || 1))]); if (t < n) rows.push(['average factor per step', F(per, 3)]); rows.push(['the sequence shown, ∂ℓ/∂h', sci(at(S.gh))]);
      if (N.cell === 'rnn') return { kicker: who, title: `The learning signal at step ${t}: ${sci(g.h[t - 1])}`, color: C0(palOf(w)), body: `How much the loss would change if the state after step ${t} changed. Each step back multiplies it by the slopes \\(1-h^2\\) and by \\(W_h^\\top\\). ${per < 0.95 && t < n ? 'Here the average factor is below 1, so the signal fades on the way to x₁.' : per > 1.05 ? 'Here the average factor is above 1, so the signal grows on the way back.' : ''}`,
        tex: ['\\mathbf{a}_{t+1} = \\mathbf{g}_{t+1}\\odot(1-\\mathbf{h}_{t+1}^2),\\quad \\mathbf{g}_t = W_h^\\top\\mathbf{a}_{t+1}'].concat(t < n ? [`\\|\\mathbf{a}_{${t + 1}}\\| = ${T(A.normAt(S.d.h, t + 1, nh), 3)}\\;\\to\\;\\|\\mathbf{g}_{${t}}\\| = ${T(at(S.gh), 3)}`] : [`\\mathbf{g}_T = \\mathbf{v}\\,(\\hat p-y),\\quad \\|\\mathbf{g}_T\\| = ${T(at(S.gh), 3)}`]), rows, foot: 'Raw values, before clipping. Clipping acts on the gradient of the weights, not on this curve. Values under 10⁻¹² are drawn at the bottom.' };
      if (N.cell === 'lstm') { let j = 0; for (let k = 1; k < nh; k++) if (Math.abs(S.gc[t * nh + k]) > Math.abs(S.gc[t * nh + j])) j = k; let pf = 1; for (let k = t + 1; k <= n; k++) pf *= S.f[k * nh + j]; rows.push([`product of f, steps ${Math.min(n, t + 1)} to ${n}, unit ${j + 1}`, sci(pf)]);
        return { kicker: who, title: `The learning signal at step ${t}: ${sci(g.c[t - 1])}`, color: C0(palOf(w)), body: `The thick curve is the gradient at the cell state, the dotted one at the hidden state. The direct path along the cell state multiplies by the forget gates only. Other paths, through the hidden state and the gates, add to it, so the curve is not the product alone.`, tex: ['\\text{direct path: }\\;\\frac{\\partial c_T}{\\partial c_t} = \\prod_{k=t+1}^{T} f_k'].concat(t < n ? [`\\prod_{k=${t + 1}}^{${n}} f_k = ${T(pf, 3)}\\quad(\\text{unit }${j + 1})`] : []), rows, foot: 'Raw values, before clipping. The unit in the last row has the largest gradient at this step in the sequence shown.' }; }
      return { kicker: who, title: `The learning signal at step ${t}: ${sci(g.h[t - 1])}`, color: C0(palOf(w)), body: 'In a GRU the direct path back multiplies by the update gate z. Paths through the candidate and the gates add to it.', tex: '\\text{direct path: }\\;\\frac{\\partial h_t}{\\partial h_{t-1}} = z_t', rows, foot: 'Raw values, before clipping.' };
    }
    function idle() {
      if (!ready()) return { kicker: 'Sequence models', title: 'Loading…', body: '' };
      if (G()) return { kicker: 'Guess first', title: 'Answer, then watch it run', color: C0('gold'), body: 'Pick an answer. The lab then runs the experiment and shows the result. Nothing in the pictures gives it away before you guess.', foot: 'A wrong guess is useful: read the verdict and try the next question.' };
      if (st.part === 'A') {
        const v = vizA(), a = v.A.grads, b = v.B.grads, no = blank(RA), pct = q => (no ? '–' : `${Math.round(100 * q)}%`), r = g => { const q = g.c || g.h; return no ? '–' : sci(q[0] / q[q.length - 1]); };
        return st.su === 'van' ? { kicker: 'Part A · Remember', title: 'Learning needs a signal that reaches step 1', color: C0('purple'), body: `A <b>recurrent neural network (RNN)</b> reads one input at a time and carries a hidden state. Here only x₁ matters, so training must link the error at step ${RA.o.T} to step 1. The lower curves show how much of that learning signal arrives at every step. In a plain RNN it is multiplied by the same weights at each step back and can fade. A <b>long short-term memory (LSTM)</b> keeps a cell state guarded by gates; a <b>gated recurrent unit (GRU)</b> is a lighter version.`,
          tex: 'h_t = \\tanh(W_h h_{t-1} + W_x x_t + b)', rows: [['A · signal kept back to step 1', r(a)], ['B · signal kept back to step 1', r(b)], ['A · right answers', pct(v.A.acc)], ['B · right answers', pct(v.B.acc)]], foot: 'Click a square, a point of the gradient curve, an input or a training step.' }
          : { kicker: 'Part A · Exploding', title: 'One huge step can undo the training', color: C0('orange'), body: 'Both networks start from the same large recurrent weights and see the same batches. The gradient can grow on its way back, so single batches give a norm of hundreds or thousands. Plain gradient descent then takes a step just as large. Network B first scales such a gradient down to norm C and keeps its direction.', tex: '\\mathbf{g} \\leftarrow \\mathbf{g}\\cdot\\min\\!\\left(1,\\frac{C}{\\|\\mathbf{g}\\|}\\right)', rows: [['A · largest norm so far', no ? '–' : sci(Math.max(0, ...RA.gn))], ['B · largest norm so far', no ? '–' : sci(Math.max(0, ...RB.gn))], ['A · right answers', pct(v.A.acc)], ['B · right answers', pct(v.B.acc)]], foot: 'Clipping limits a step. It does not bring back a signal that has faded.' };
      }
      if (st.part === 'B') return { kicker: 'Part B · Inside a cell', title: { lstm: 'Keep, write, show', gru: 'One gate blends old and new', rnn: 'One sum, one squash' }[NB.cell], color: C0('teal'), body: { lstm: 'Three gates between 0 and 1 run a <b>long short-term memory (LSTM)</b>. The forget gate f decides what stays in the cell state, the input gate i what is written, the output gate o what is shown.', gru: 'A <b>gated recurrent unit (GRU)</b> has no separate cell state. Its update gate z keeps z of the old state and takes 1 − z of the candidate.', rnn: 'A plain <b>recurrent neural network (RNN)</b> has no gates. The old state and the input are added and squashed at every step.' }[NB.cell],
        tex: { lstm: ['c_t = f_t\\odot c_{t-1} + i_t\\odot g_t', 'h_t = o_t\\odot\\tanh(c_t)'], gru: ['n_t = \\tanh(W_n[r_t\\odot h_{t-1}, x_t]+b_n)', 'h_t = z_t\\odot h_{t-1} + (1-z_t)\\odot n_t'], rnn: 'h_t = \\tanh(W_h h_{t-1} + W_x x_t + b)' }[NB.cell], rows: MAPROWS[NB.cell].map(b => [GATE[b] + ` at step ${st.t}`, F(valB(b, st.t, st.j), 3)]), foot: 'Click any value for its full arithmetic. Run steps through the sequence; the sliders change an input.' };
      const v = vizC(), d = dC(), e = q => (blank(WA) ? '–' : F(q, d)); return { kicker: 'Part C · Forecast', title: 'Compare with the simplest forecast first', color: C0('gold'), body: 'The networks read the series and predict the next value. <b>One step ahead</b>, every forecast sees the true past. <b>Free running</b>, a network reads its own forecasts, so an early error can grow. The baseline repeats the last value it saw. Values are scaled with the mean and standard deviation of the training part only.', tex: `z_t = \\frac{y_t - m}{s},\\quad m = ${T(P.sc.m, 3)},\\; s = ${T(P.sc.sd, 3)}`, rows: [['A · one-step mean absolute error', e(v.A.e.model)], ['B · one-step mean absolute error', e(v.B.e.model)], ['last value', F(v.A.e.naive, d)]].concat(floorC() > 0 ? [['noise alone (perfect forecast)', F(floorC(), d)]] : []), foot: 'Click the series, the error curves or a training step.' };
    }
    function explain(s) {
      if (!ready()) return idle(); if (s.kind === 'box') return boxCard(s.id);
      if (st.part === 'A') {
        const v = vizA(), n = RA.o.T, c = cfgA();
        if (s.t > n || (s.j != null && s.j >= c.nh)) return idle();
        if (s.kind === 'h') { const R = s.w === 'A' ? RA : RB, V = v[s.w], who = `Network ${s.w} · ${nm(R.net.cell)}`, k = s.t * c.nh + s.j, o = stateCard(R.net, V.S, s.t, s.j, who, 'h'); o.rows = (o.rows || []).concat([['effect of x₁: h(+1) − h(−1)', F(V.flip[k], 3)]]); return o; }
        if (s.kind === 'g') return gradCard(s.w, s.t);
        if (s.kind === 'x') return s.t === 1 ? { kicker: 'Input · step 1', title: `x₁ = ${v.x[0] > 0 ? '+1' : '−1'}: this is the answer`, color: C0('gold'), body: `The network must give this sign back after step ${n}. Nothing later repeats it.`, rows: [['A · effect on the last state', F(Math.hypot(...v.A.flip.slice(n * c.nh)), 3)], ['B · effect on the last state', F(Math.hypot(...v.B.flip.slice(n * c.nh)), 3)]], foot: 'Effect: the length of h(+1) − h(−1) at the last step, with all other inputs equal.' } : { kicker: `Input · step ${s.t}`, title: `x = ${F(v.x[s.t - 1], 3)}: a distractor`, color: C0('slate'), body: `A random number between −${F(c.s, 1)} and ${F(c.s, 1)}. It says nothing about the answer, but the network has to learn that.` };
        if (s.kind === 'out' && !blank(RA)) { const V = v[s.w], R = s.w === 'A' ? RA : RB; return { kicker: `Network ${s.w} · the answer`, title: `Probability of +1: ${F(V.p, 3)}`, color: C0(palOf(s.w)), body: `The output layer reads only the last hidden state. The network says +1 when this probability is above 0.5. The true answer is ${v.y ? '+1' : '−1'}.`, tex: `\\hat p = \\sigma(\\mathbf{v}^\\top\\mathbf{h}_T + b) = \\sigma(${T(V.z, 3)}) = ${T(V.p, 3)}`, rows: [['loss of this sequence', F(V.loss, 3)], ['right on 200 new sequences', pct(V.acc)], ['training steps', R.it]] }; }
      }
      if (s.kind === 'it') {
        const inA = st.part === 'A', R1 = inA ? RA : WA, R2 = inA ? RB : WB, i = s.i, rows = [], tex = [];
        if (i > Math.max(R1.it, R2.it)) return idle();
        [['A', R1], ['B', R2]].forEach(([w, R]) => { const g = R.gn[i - 1]; if (g == null) return; rows.push([`${w} · batch loss`, F(R.loss[i - 1], 4)], [`${w} · gradient norm`, sci(g)]); if (R.o.C) tex.push(`\\text{${w}: }\\min\\!\\left(1,\\tfrac{${R.o.C}}{${T(g, 3)}}\\right) = ${T(Math.min(1, R.o.C / g), 3)}`); });
        const cl = [R1, R2].filter(R => R.o.C && R.gn[i - 1] > R.o.C).length, op = R1.o.opt === 'sgd' ? 'Then plain gradient descent moves every weight by η times its gradient.' : 'Then Adam divides each weight’s average gradient by its usual size.';
        return { kicker: 'Training', title: `Step ${i}`, color: C0('slate'), body: `One batch of ${R1.o.B} ${inA ? 'sequences' : 'windows'}, the same for A and B. ${tex.length ? `The gradient is clipped at C = ${R1.o.C || R2.o.C}: ${cl ? 'at least one was scaled down here' : 'no change at this step'}. ` : ''}${op}`, tex, rows };
      }
      if (st.part === 'B') {
        if (s.kind === 'in') { const q = XB[(s.t - 1) * NB.nx]; if (s.t > TB) return idle(); return { kicker: `Input · step ${s.t}`, title: `x = ${F(q, 2)}`, color: C0('slate'), body: NB.nx > 1 ? (XB[(s.t - 1) * 2 + 1] > 0.5 ? 'The write flag is on: this value should be stored.' : 'The write flag is off: a gated cell should ignore this value and keep what it has.') : s.t === 1 ? 'The first input: the one to remember.' : 'A distractor.', foot: 'Use “Change the input” in the panel to edit this step and watch every later value change.' }; }
        if (s.kind === 'up') return stateCard(NB, SB, st.t, st.j, nm(NB.cell), NB.cell === 'lstm' ? 'c' : 'h');
        if (s.kind === 'v') { if (s.t > TB || s.j >= NB.nh || !MAPROWS[NB.cell].includes(s.b)) return idle(); return s.b === 'c' || (s.b === 'h' && NB.cell !== 'rnn') ? stateCard(NB, SB, s.t, s.j, nm(NB.cell), s.b) : sumCard(NB, SB, s.t, s.b, s.j, nm(NB.cell)); }
      }
      if (st.part === 'C') {
        const v = vizC(), d = dC(), hide = blank(WA) || (G() && !guessDone());
        if (s.kind === 'tp') {
          const t = s.t, y = unit(P.z[t]), o = P.nt + st.o, rows = [['true value', F(y, d)]]; if (t >= P.n) return idle();
          if (WV) rows.push(['wave without noise', F(WV.clean[t], d)]);
          if (!hide && t >= P.nt) ['A', 'B'].forEach(k => { rows.push([`${k} · one step ahead`, F(unit(v[k].one[t]), d)]); if (t >= o) rows.push([`${k} · free running`, F(unit(v[k].free[t - o]), d)]); });
          if (!hide && t >= P.nt) rows.push(['last value, one step', F(unit(P.z[t - 1]), d)]);
          return { kicker: `Position ${t + 1}`, title: t < P.nt ? 'Part of the training series' : t >= o ? `Free-running forecast, ${t - o + 1} step${t > o ? 's' : ''} ahead` : 'Part of the test series', color: C0(t < P.nt ? 'slate' : 'teal'), body: t < P.nt ? 'The networks train on windows of this part. Its mean and standard deviation set the scale.' : 'The one-step forecast has seen every true value before this one. The free-running forecast has seen none after the dashed line.', tex: t >= P.nt && !hide ? `|y-\\hat y_A| = |${T(y, d)} - (${T(unit(v.A.one[t]), d)})| = ${T(Math.abs(y - unit(v.A.one[t])), d)}\\;\\text{(one step)}` : null, rows };
        }
        if (s.kind === 'hz' && !hide) { const h = s.h; if (h > P.H) return idle(); const k = HZ.A.k[h - 1]; return { kicker: 'Error by horizon', title: `${h} step${h > 1 ? 's' : ''} ahead`, color: C0('gold'), body: `Start a free-running forecast at every place in the test part that has a true value ${h} step${h > 1 ? 's' : ''} later: ${k} of them. Average the absolute errors.${kindC() === 'sine' && (h === 20 || h === 10) ? (h === 20 ? ' Twenty steps are one whole period, so the last value is a good forecast again.' : ' Ten steps are half a period, so the last value is on the wrong side of the wave.') : ''}`, tex: `\\mathrm{MAE}(h) = \\frac{1}{${k}}\\sum_{o} |y_{o+h}-\\hat y_{o+h}|`, rows: [['A', F(HZ.A.model[h - 1], d)], ['B', F(HZ.B.model[h - 1], d)], ['last value', F(HZ.A.naive[h - 1], d)]], foot: 'MAE is the mean absolute error, in the units of the series.' }; }
      }
      return idle();
    }

    /* ---------- Inside the math: block diagram with Replay ---------- */
    const netD = () => st.dg;   // which network the diagram follows (Parts A and C)
    const order = () => (st.part === 'A' ? ['x1', 'h1', 'hm', 'hT', 'out', 'loss', 'gT', 'back', 'g1', 'sum', 'clip', 'opt'] : st.part === 'C' ? ['raw', 'scale', 'cell', 'yhat', 'mse', 'one', 'free', 'last', 'mae'] : NB.cell === 'lstm' ? ['prev', 'x', 'f', 'keep', 'i', 'g', 'write', 'c', 'o', 'h'] : NB.cell === 'gru' ? ['prev', 'x', 'z', 'keep', 'r', 'n', 'write', 'h'] : ['prev', 'x', 'z', 'h']);
    const stopReplay = () => { clearInterval(replayT); replayT = 0; };
    function paintDiag() {
      if (!diag || !ready()) return;
      if (G()) { if (st.guess == null || !diag.firstChild) paintGuess(); return; }
      const ord = order(), D = PG.dg({ sel: insp.pinned && insp.pinned.kind === 'box' ? 'sq' + insp.pinned.id : null, dim: new Set(st.rev >= 0 ? ord.slice(st.rev + 1) : []), prefix: 'sq' }), w = netD(), pc = palOf(w);
      let s = '', H = 236, label = '', note = '';
      const row = (y, list, hh) => list.map(([id, k, c, a, b]) => D.node(id, 4 + k * 107, y, 96, hh || 46, c, a, b)).join(''), arr = (y, a, b) => D.edge(4 + a * 107 + (b > a ? 96 : 0), y, 4 + b * 107 + (b > a ? 0 : 96), y, true);
      if (st.part === 'A') {
        const R = w === 'A' ? RA : RB, V = vizA()[w], v = vizA(), n = R.o.T, nh = R.net.nh, gn = A.norm(V.g), sq = R.net.cell === 'lstm' ? V.S.gc : V.S.gh;
        for (let k = 0; k < 5; k++) s += arr(43, k, k + 1); for (let k = 5; k > 0; k--) s += arr(131, k, k - 1); s += D.edge(582, 66, 582, 108, true) + D.edge(52, 154, 52, 182, true);
        s += row(20, [['x1', 0, 'gold', 'x₁', v.x[0] > 0 ? '+1' : '−1'], ['h1', 1, pc, 'state h₁', `length ${F(A.normAt(V.S.h, 1, nh), 2)}`], ['hm', 2, 'slate', '… distractors', `${n - 1} more steps`], ['hT', 3, pc, `state h${n > 9 ? '₍ₜ₌' + n + '₎' : 'ₜ'}`.replace(/₍ₜ₌\d+₎/, ` at ${n}`), `length ${F(A.normAt(V.S.h, n, nh), 2)}`], ['out', 4, 'teal', 'p̂ = σ(v·h + b)', F(V.p, 3)], ['loss', 5, 'rose', 'loss ℓ', F(V.loss, 3)]]);
        s += row(108, [['gT', 5, 'rose', `signal at ${n}`, sci(A.normAt(sq, n, nh))], ['back', 4, 'orange', `${n - 1} steps back`, `× ${F(Math.pow(A.normAt(sq, 1, nh) / (A.normAt(sq, n, nh) || 1), 1 / (n - 1)), 2)} each`], ['g1', 3, 'rose', 'signal at 1', sci(A.normAt(sq, 1, nh))], ['sum', 2, 'teal', 'gradient',`norm ${sci(gn)}`], ['clip', 1, 'gold', R.o.C ? `clip at ${R.o.C}` : 'no clipping', `× ${F(R.o.C ? Math.min(1, R.o.C / (gn || 1)) : 1, 2)}`], ['opt', 0, 'slate', R.o.opt === 'adam' ? 'Adam' : 'plain descent', `η = ${R.o.lr}`]]);
        s += D.lab(320, 12, 'forward: read the sequence', 's') + D.lab(320, 172, 'backward: from the loss to step 1, then into the weights', 's'); s = s.replace(D.edge(52, 154, 52, 182, true), ''); H = 184;
        label = 'One training example through network ' + w; note = `Numbers of network ${w} for the one sequence shown below. ${R.net.cell === 'lstm' ? 'The signal is ∂ℓ/∂c, at the cell state.' : 'The signal is ∂ℓ/∂h.'} A training step averages ${R.o.B} such gradients, then clips once.`;
      } else if (st.part === 'B') {
        const z2 = v => (Math.abs(v) < 0.005 ? '0.00' : F(v, 2)), f2 = b => z2(valB(b, st.t, st.j)), u = (st.t - 1) * NB.nh + st.j, k = st.t * NB.nh + st.j, x = F(XB[(st.t - 1) * NB.nx], 2);
        if (NB.cell === 'lstm') {
          H = 236; [32, 88, 144, 200].forEach(y => { s += D.edge(108, 84, 140, y, false) + D.edge(108, 160, 140, y, false); }); s += D.edge(244, 32, 282, 32, true) + D.edge(244, 88, 282, 116, true) + D.edge(244, 144, 282, 116, true) + D.edge(392, 32, 412, 74, true) + D.edge(392, 116, 412, 74, true) + D.edge(516, 74, 540, 152, true) + D.edge(244, 200, 540, 170, true);
          s += D.node('prev', 4, 60, 104, 48, 'slate', 'old state', `h ${F(SB.h[u], 2)}  c ${F(SB.c[u], 2)}`) + D.node('x', 4, 136, 104, 48, 'slate', 'input xₜ', x) + D.node('f', 140, 10, 104, 44, 'gold', 'forget f', f2('f')) + D.node('i', 140, 66, 104, 44, 'gold', 'input i', f2('i')) + D.node('g', 140, 122, 104, 44, 'teal', 'candidate g', f2('g')) + D.node('o', 140, 178, 104, 44, 'gold', 'output o', f2('o'));
          s += D.node('keep', 282, 10, 110, 44, 'blue', 'keep f · c', z2(SB.f[k] * SB.c[u])) + D.node('write', 282, 94, 110, 44, 'blue', 'write i · g', z2(SB.i[k] * SB.g[k])) + D.node('c', 412, 50, 104, 48, 'purple', 'cell state cₜ', f2('c')) + D.node('h', 540, 137, 96, 48, 'rose', 'state hₜ', f2('h'));
        } else if (NB.cell === 'gru') {
          H = 200; s += D.edge(108, 60, 140, 32, false) + D.edge(108, 60, 140, 92, false) + D.edge(108, 144, 140, 32, false) + D.edge(108, 144, 140, 92, false) + D.edge(108, 144, 282, 146, true) + D.edge(244, 32, 422, 32, true) + D.edge(244, 92, 282, 146, true) + D.edge(386, 146, 422, 146, true) + D.edge(526, 32, 540, 88, true) + D.edge(526, 146, 540, 88, true);
          s += D.node('prev', 4, 36, 104, 48, 'slate', 'old state h', F(SB.h[u], 2)) + D.node('x', 4, 120, 104, 48, 'slate', 'input xₜ', x) + D.node('z', 140, 10, 104, 44, 'gold', 'update z', f2('z')) + D.node('r', 140, 70, 104, 44, 'gold', 'reset r', f2('r')) + D.node('n', 282, 124, 104, 44, 'teal', 'candidate n', f2('n')) + D.node('keep', 422, 10, 104, 44, 'blue', 'keep z · h', z2(SB.z[k] * SB.h[u])) + D.node('write', 414, 124, 112, 44, 'blue', '(1 − z) · n', z2((1 - SB.z[k]) * SB.n[k])) + D.node('h', 540, 64, 96, 48, 'rose', 'state hₜ', f2('h'));
        } else { const q = A.terms(NB, SB, st.t, 'h', st.j); H = 170; s += D.edge(134, 46, 230, 84, true) + D.edge(134, 126, 230, 84, true) + D.edge(370, 84, 450, 84, true) + D.node('prev', 14, 20, 120, 50, 'slate', 'old state h', F(SB.h[u], 2)) + D.node('x', 14, 102, 120, 50, 'slate', 'input xₜ', x) + D.node('z', 230, 58, 140, 52, 'teal', 'weighted sum z', F(q.z, 2)) + D.node('h', 450, 58, 140, 52, 'rose', 'hₜ = tanh(z)', f2('h')); }
        label = `Inside the ${nm(NB.cell)} cell at step ${st.t}`; note = `Unit ${st.j + 1} at step ${st.t} of ${TB}. Run or the Step t slider moves to the next step.`;
      } else {
        const R = w === 'A' ? WA : WB, v = vizC()[w], d = dC(), o = P.nt + st.o, e2 = q => F(q, d > 3 ? 3 : 2); H = 236;
        for (let k = 0; k < 3; k++) s += arr(97, k, k + 1); [27, 85, 143].forEach(y => (s += D.edge(421, 97, 432, y, true))); s += D.edge(100, 110, 432, 201, true); [85, 143, 201].forEach(y => (s += D.edge(528, y, 539, 143, true)));
        s += row(74, [['raw', 0, 'slate', 'series', `${P.n} values`], ['scale', 1, 'gold', 'scale', 'mean 0, sd 1'], ['cell', 2, pc, nm(R.net.cell), `${R.net.nh} units`], ['yhat', 3, 'teal', 'next value', e2(unit(v.one[o]))]]);
        s += row(4, [['mse', 4, 'rose', 'training loss', R.it ? F(R.loss[R.it - 1], 3) : '–']]) + row(62, [['one', 4, 'blue', 'one step', e2(v.e.model)]]) + row(120, [['free', 4, 'purple', 'free running', e2(HZ[w].model[P.H - 1])], ['mae', 5, 'green', 'test error', 'average miss']]) + row(178, [['last', 4, 'gold', 'last value', e2(v.e.naive)]]); label = 'Forecasting with network ' + w; note = `Network ${w}. Errors are on the test part, in the units of the series: one step and last value 1 step ahead, free running ${P.H} steps ahead.`;
      }
      const pickW = st.part === 'B' ? '' : `<span class="sq-pick" role="group" aria-label="Network shown">${['A', 'B'].map(k => `<button type="button" class="btn${k === w ? ' primary' : ''}" data-act="net${k}" aria-pressed="${k === w}">${k}</button>`).join('')}</span>`;
      diag.innerHTML = `<div class="sq-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶&#xFE0E;</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous box">‹</button><button type="button" class="btn" data-act="next" aria-label="Next box">›</button><span>${st.rev >= 0 ? `Box ${st.rev + 1} of ${ord.length}` : `${ord.length} boxes`}</span>${pickW}</div>` + D.svg(H, s, label) + `<p class="pg-note sq-n2">${note}</p>`;
    }
    function onPanelBtn(e) {
      const btn = e.target.closest('[data-act]'); if (!btn) return; const ord = order(), act = btn.dataset.act;
      if (act === 'netA' || act === 'netB') { st.dg = act[3]; save(); insp.refresh(); paintDiag(); return; }
      if (act === 'replay') {
        if (replayT) { stopReplay(); paintDiag(); return; }
        if (PG.reduced()) { st.rev = ord.length - 1; showRev(); return; }
        st.rev = 0; replayT = setInterval(() => { if (st.rev >= order().length - 1 || dead) { stopReplay(); paintDiag(); return; } st.rev++; showRev(); }, 2200); showRev(); return;
      }
      stopReplay(); st.rev = Math.max(0, Math.min(ord.length - 1, (st.rev < 0 ? (act === 'next' ? -1 : ord.length) : st.rev) + (act === 'next' ? 1 : -1))); showRev();
    }
    function showRev() { insp.pin({ kind: 'box', id: order()[st.rev] }); paintDiag(); }
    function onBox(id) { if (!id.startsWith('sq')) return; stopReplay(); const k = id.slice(2); st.rev = -1; insp.toggle({ kind: 'box', id: k }); paintDiag(); }
    function boxCard(id) {
      if (!order().includes(id)) return idle();
      if (st.part === 'B') {
        const who = nm(NB.cell), t = st.t, j = st.j, u = (t - 1) * NB.nh + j, k = t * NB.nh + j;
        if (id === 'prev') return { kicker: who + ' · from the step before', title: 'What the cell remembers', color: C0('slate'), body: t === 1 ? 'Before the first step every state is 0.' : NB.cell === 'lstm' ? 'Two numbers per unit arrive: the hidden state h, which feeds the gates, and the cell state c, which holds the memory.' : 'One number per unit arrives. It is the only link to the past.', rows: [['h before', F(SB.h[u], 3)]].concat(SB.c ? [['c before', F(SB.c[u], 3)]] : []) };
        if (id === 'x') return explain({ kind: 'in', t }); if (id === 'keep') return NB.cell === 'lstm' ? Object.assign(stateCard(NB, SB, t, j, who, 'c'), { title: `Keep: f · c = ${F(SB.f[k] * SB.c[u], 3)}`, body: 'The forget gate scales the old cell state. At f = 1 the memory passes unchanged, and so does the gradient on this path.' }) : Object.assign(stateCard(NB, SB, t, j, who, 'h'), { title: `Keep: z · h = ${F(SB.z[k] * SB.h[u], 3)}` });
        if (id === 'write') return NB.cell === 'lstm' ? Object.assign(stateCard(NB, SB, t, j, who, 'c'), { title: `Write: i · g = ${F(SB.i[k] * SB.g[k], 3)}`, body: 'The input gate scales the candidate, and the result is added to what was kept.' }) : Object.assign(stateCard(NB, SB, t, j, who, 'h'), { title: `Write: (1 − z) · n = ${F((1 - SB.z[k]) * SB.n[k], 3)}` });
        if (NB.cell === 'rnn') return sumCard(NB, SB, t, 'h', j, who);
        return id === 'c' || id === 'h' ? stateCard(NB, SB, t, j, who, id) : sumCard(NB, SB, t, id, j, who);
      }
      const w = netD();
      if (st.part === 'A') {
        const R = w === 'A' ? RA : RB, V = vizA()[w], n = R.o.T, nh = R.net.nh, gn = A.norm(V.g), C = C0(palOf(w)), kick = `Network ${w} · ${nm(R.net.cell)}`;
        if (id === 'x1') return explain({ kind: 'x', t: 1 }); if (id === 'out') return explain({ kind: 'out', w }); if (id === 'gT') return gradCard(w, n); if (id === 'g1') return gradCard(w, 1); if (id === 'back') return gradCard(w, Math.max(1, Math.round(n / 2)));
        if (id === 'h1' || id === 'hT') { const t = id === 'h1' ? 1 : n; return { kicker: kick, title: `The state after step ${t}`, color: C, body: id === 'h1' ? 'Before step 1 the state is 0, so this state depends on x₁ alone.' : 'The output layer sees only this state. If the effect of x₁ is gone here, no output layer can recover it.', tex: `\\mathbf{h}_{${t}} = ${PG.tex.row(Array.from(V.S.h.slice(t * nh, t * nh + Math.min(4, nh))), 2)}${nh > 4 ? '\\;\\dots' : ''}`, rows: [['length of the state', F(A.normAt(V.S.h, t, nh), 3)], ['effect of x₁ (length)', F(A.normAt(V.flip, t, nh), 3)]], foot: nh > 4 ? `The first 4 of ${nh} units.` : '' }; }
        if (id === 'hm') return { kicker: kick, title: `${n - 1} distractors, the same weights every time`, color: C0('slate'), body: 'The cell is applied again and again with the same weights. The unrolled network is as deep as the sequence is long.', rows: [['cell weights and biases', R.net.off.y], ['output layer', R.net.n - R.net.off.y], ['uses per sequence', n]] };
        if (id === 'loss') return { kicker: kick, title: `Loss: ${F(V.loss, 3)}`, color: C0('rose'), body: 'Cross-entropy: minus the logarithm of the probability given to the true answer. A coin flip costs ln 2 = 0.693.', tex: `\\ell = -\\ln ${T(vizA().y ? V.p : 1 - V.p, 3)} = ${T(V.loss, 3)}` };
        if (id === 'sum') return { kicker: kick, title: `The weight gradient, norm ${sci(gn)}`, color: C0('teal'), body: 'The same weights act at every step, so their gradient is a sum with one term per step. When the signal fades, the terms of the early steps are almost 0: training then hears only about the recent inputs.', tex: R.net.cell === 'rnn' ? '\\nabla_{W_h}\\ell = \\sum_{t=1}^{T}\\mathbf{a}_t\\,\\mathbf{h}_{t-1}^{\\top}' : `\\nabla_{W_${A.CELLS[R.net.cell].blocks[0]}}\\ell = \\sum_{t=1}^{T}\\boldsymbol{\\delta}_t\\,[\\mathbf{h}_{t-1},\\mathbf{x}_t]^{\\top}`, foot: 'For this one sequence. δ is the error signal at the input of the gate.' };
        if (id === 'clip') return { kicker: kick, title: R.o.C ? `Clip at C = ${R.o.C}` : 'Clipping is off', color: C0('gold'), body: R.o.C ? 'If the norm of the whole gradient is above C, every entry is scaled by the same factor. The direction stays. It happens before the optimizer.' : 'The optimizer gets the gradient as it is, however large.', tex: R.o.C ? `\\min\\!\\left(1,\\tfrac{${R.o.C}}{${T(gn, 3)}}\\right) = ${T(Math.min(1, R.o.C / (gn || 1)), 3)}` : null, rows: [['steps scaled down so far', R.o.C ? `${R.gn.filter(g => g > R.o.C).length} of ${R.it}` : '0']] };
        return R.o.opt === 'adam' ? { kicker: kick, title: 'Adam', color: C0('slate'), body: 'Each weight moves by about η, whatever the size of its gradient, because the average gradient is divided by its usual size. That is why clipping matters less with Adam than with plain descent.', tex: '\\theta \\leftarrow \\theta - \\eta\\,\\frac{\\hat m}{\\sqrt{\\hat v}+\\epsilon}', rows: [['learning rate η', R.o.lr], ['steps so far', R.it]] } : { kicker: kick, title: 'Plain gradient descent', color: C0('slate'), body: 'The step is as large as the gradient. One exploding gradient moves the weights far away.', tex: '\\theta \\leftarrow \\theta - \\eta\\,\\mathbf{g}', rows: [['learning rate η', R.o.lr], ['steps so far', R.it]] };
      }
      const R = w === 'A' ? WA : WB, v = vizC()[w], d = dC(), o = P.nt + st.o, kick = `Network ${w} · ${nm(R.net.cell)}`;
      return { raw: { kicker: 'Data', title: 'A series in time order', color: C0('slate'), body: 'The first 70% train, the rest test. The rows are never shuffled: shuffling would let the network see the future.', rows: [['training values', P.nt], ['test values', P.n - P.nt]] },
        scale: { kicker: 'Data', title: 'Scale with the training part only', color: C0('gold'), body: 'The mean and standard deviation come from the training values. Using the whole series would leak the test part into training.', tex: `z = \\frac{y - ${T(P.sc.m, 3)}}{${T(P.sc.sd, 3)}}` },
        cell: { kicker: kick, title: 'Read one value at a time', color: C0(palOf(w)), body: `Training uses random windows of ${P.L} values, ${DW.B} per step, each starting from state 0. For the forecasts the network reads the series from its beginning.`, rows: [['weights and biases', R.net.n], ['steps so far', R.it]] },
        yhat: { kicker: kick, title: 'The forecast of the next value', color: C0('teal'), body: `Read the series up to position ${o}, then forecast position ${o + 1}.`, tex: `\\hat z = \\mathbf{v}^\\top\\mathbf{h}_{${o}} + b = ${T(v.one[o], 3)},\\quad \\hat y = ${T(P.sc.m, 3)} ${sgn(v.one[o])} ${T(P.sc.sd, 3)}\\cdot${ab(v.one[o])} = ${T(unit(v.one[o]), d)}`, rows: [['true value', F(unit(P.z[o]), d)]] },
        mse: { kicker: kick, title: 'Mean squared error in a window', color: C0('rose'), body: 'Every position in the window predicts the next one, so one window gives many training targets.', tex: '\\ell = \\frac{1}{L}\\sum_{t=1}^{L}(\\hat z_{t+1}-z_{t+1})^2', rows: [['last batch', R.it ? F(R.loss[R.it - 1], 4) : '–']] },
        one: { kicker: kick, title: 'One step ahead', color: C0('blue'), body: 'Before each forecast the network gets the true value of the step before. Errors cannot pile up.', rows: [['mean absolute error', F(v.e.model, d)], ['last value', F(v.e.naive, d)]] },
        free: { kicker: kick, title: 'Free running', color: C0('purple'), body: 'After the start, the network reads its own forecasts. This is how a forecast further ahead is made with a one-step model. An error can feed the next one.', tex: `\\hat z_{t+1} = f(\\hat z_t, \\text{state})`, rows: [['error 1 step ahead', F(HZ[w].model[0], d)], [`error ${P.H} steps ahead`, F(HZ[w].model[P.H - 1], d)]] },
        last: { kicker: 'Baseline', title: 'Repeat the last value', color: C0('gold'), body: 'No training at all. A model that cannot beat this is not worth its cost.', tex: '\\hat y_{t+h} = y_t', rows: [['error 1 step ahead', F(HZ.A.naive[0], d)], [`error ${P.H} steps ahead`, F(HZ.A.naive[P.H - 1], d)]] },
        mae: { kicker: 'Score', title: 'Mean absolute error', color: C0('green'), body: 'The average size of the miss, in the units of the series. Always on the test part.', tex: '\\mathrm{MAE} = \\frac1n\\sum |y-\\hat y|', rows: floorC() > 0 ? [['noise alone, σ√(2/π)', F(floorC(), d)]] : [] } }[id];
    }

    /* ---------- Guess first ---------- */
    function question() {
      if (st.part === 'A') { const c = cfgA(), d = w => { const r = runCfg(w); return `${w}: ${nm(r.cell)}${r.cell === 'lstm' ? `, forget-gate bias ${r.fb}` : ''}`; }; return { id: 'A', q: `The first of T = ${c.T} inputs is the answer${c.gain !== 1 ? `; all recurrent weights start ${c.gain} times larger` : ''}. ${d('A')}. ${d('B')}. After ${A.STEPS.van} training steps, which network gets at least 95% of new sequences right?`, opts: [['none', 'Neither', 'slate'], ['A', 'Only A', 'blue'], ['B', 'Only B', 'purple'], ['both', 'Both', 'teal']] }; }
      if (st.part === 'B') { const q = qB(); return { id: 'B', q: `A forget gate keeps ${q.f === A.sig(1) ? '73% (its start value at bias 1)' : pct(q.f)} of the cell state at every step, and nothing new is written. How much is left after ${q.k} steps?`, opts: q.o.map(([k, t], i) => [k, t, ['blue', 'teal', 'purple', 'orange'][i]]) }; }
      const k = QC[st.gq.C % QC.length];
      return k === 'worst' ? { id: k, q: 'The baseline repeats the last value for every later step. The wave has a period of 20 steps. Where is this forecast worst?', opts: [['1', '1 step ahead', 'blue'], ['10', '10 steps ahead', 'gold'], ['20', '20 steps ahead', 'purple']] }
        : k === 'free' ? { id: k, q: 'The trained LSTM runs free and reads its own forecasts. How large is its error 30 steps ahead, compared with 1 step ahead?', opts: [['s', 'Less than 2 times', 'teal'], ['m', '2 to 5 times', 'gold'], ['l', 'More than 5 times', 'rose']] }
          : { id: k, q: 'This series is a random walk: each value is the last one plus a random step. Will the trained LSTM beat “repeat the last value”, one step ahead?', opts: [['y', 'Yes, it learns the pattern', 'purple'], ['n', 'No, the last value is better', 'gold']] };
    }
    const guessDone = () => (st.part === 'A' ? doneA() : st.part === 'B' ? gk >= qB().k : doneC());
    function truth(g) {
      if (g.id === 'A') { const v = vizA(), a = v.A.acc >= A.OK, b = v.B.acc >= A.OK; return a && b ? 'both' : a ? 'A' : b ? 'B' : 'none'; }
      if (g.id === 'B') { const q = qB(), v = q.f ** q.k; return q.o.reduce((b, o) => (Math.abs(Math.log(o[2] / v)) < Math.abs(Math.log(b[2] / v)) ? o : b))[0]; }
      const v = vizC(), n = HZ.A.naive; if (g.id === 'worst') return ['1', '10', '20'].reduce((b, k) => (n[+k - 1] > n[+b - 1] ? k : b)); if (g.id === 'free') { const r = HZ.B.model[29] / HZ.B.model[0]; return r < 2 ? 's' : r <= 5 ? 'm' : 'l'; } return v.B.e.model < v.B.e.naive ? 'y' : 'n';
    }
    function because(g) {
      const f = v => F(v, 2);
      if (g.id === 'A') { const v = vizA(), k = QA[st.gq.A % QA.length]; return `A gets ${pct(v.A.acc)} right, B ${pct(v.B.acc)}. ` + (k.T === 60 ? `At bias 1 the forget gate starts by keeping 73% per step: over 60 steps almost nothing. A larger bias helps.` : k.T === 12 ? 'Over 12 steps enough of the learning signal arrives even in the plain RNN.' : k.fbA === 0 ? 'Bias 0 keeps only half per step at the start, so the signal is gone before training begins.' : 'Larger recurrent weights stop the signal from fading, so here even the plain RNN learns. They can also make it explode.'); }
      if (g.id === 'B') { const q = qB(); return `${+q.f.toFixed(3)} multiplied ${q.k} times gives ${left(q)}. The gradient along the cell state shrinks by the same factor.`; }
      const v = vizC(), n = HZ.A.naive; return g.id === 'worst' ? `Its error is ${f(n[0])} at 1 step, ${f(n[9])} at 10 and ${f(n[19])} at 20. Half a period away the wave is upside down; a whole period away it is back.` : g.id === 'free' ? `${f(HZ.B.model[0])} at 1 step, ${f(HZ.B.model[29])} at 30. The network has learned the cycle, and most of the error is noise.` : `LSTM ${f(v.B.e.model)}, last value ${f(v.B.e.naive)}. The next random step cannot be known from the past.`;
    }
    function paintGuess() {
      if (!diag || !G() || !ready()) return;
      const g = st.gObj || question(), done = st.guess != null && guessDone(); let verdict = 'Pick an answer. The run starts when you do.';
      if (done) { const a = truth(g), ok = a === st.guess; verdict = `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b> ${esc(g.opts.find(o => o[0] === a)[1])}. ${because(g)} <button type="button" class="btn" data-act="nextq">Next question</button>`; } else if (st.guess != null) verdict = 'Running…';
      diag.innerHTML = `<div class="sq-guess">${PG.guessCard({ question: esc(g.q), options: g.opts, score: st.score[st.part] })}<p class="sq-verdict" aria-live="polite">${verdict}</p></div>`;
      diag.querySelectorAll('[data-guess]').forEach(btn => { if (st.guess != null) { btn.disabled = true; if (btn.dataset.guess === st.guess) btn.setAttribute('aria-pressed', 'true'); } btn.onclick = () => { if (st.guess != null) return; st.gObj = g; st.guess = btn.dataset.guess; st.scored = false; zeroGuess(); refresh(); paintGuess(); playT = setTimeout(() => ({ A: runA, B: runB, C: runC })[st.part].play(), 50); }; });
      const nx = diag.querySelector('[data-act="nextq"]'); if (nx) nx.onclick = e => { e.stopPropagation(); st.gq[st.part]++; newQ(); };
    }
    function zeroGuess() { if (st.part === 'A') resetA(); else if (st.part === 'B') gk = 0; else resetC(); }
    function newQ() { st.guess = null; st.gObj = null; st.scored = false; insp.pin(null); if (st.part === 'C') buildC(); else zeroGuess(); refresh(); paintGuess(); }
    function guessNudge() { const v = diag && diag.querySelector('.sq-verdict'); if (v) v.innerHTML = '<b class="no">Guess first:</b> pick an answer above, and the run starts.'; }
    function reveal() { if (!G() || st.guess == null || !guessDone()) return; if (!st.scored) { st.scored = true; const s = st.score[st.part]; s[1]++; if (truth(st.gObj) === st.guess) s[0]++; } refresh(); paintGuess(); }

    /* ---------- Your data (Part C) ---------- */
    const mkS = (id, kind, name, about, cite) => ({ id, name, about, cite, file: 'data:text/csv;charset=utf-8,' + encodeURIComponent(A.csv(kind)), spec: { label: 1, x: 'row' } });
    const SAMPLES = [mkS('sload', 'load', 'Building load (made up)', '240 hourly readings in kilowatts with a daily cycle', 'Simulated for this lab: two daily waves plus noise.'), mkS('swalk', 'walk', 'Random walk (made up)', '240 values; each is the last one plus a random step', 'Simulated for this lab. The best forecast of a random walk is its last value.')];
    function useTable(meta, built) {
      const b = built || PGA.data.build(PGA.data.parse(meta.text), Object.assign({ maxRows: 1000, seed: 1, label: 0, x: 'row' }, meta.spec, { kind: 'target' }));
      const fail = m => { extMsg = m; if (!own()) st.d = A.WAVES[st.d] ? st.d : 'sine'; selD.set(st.d, true); if (st.part === 'C' && !P) buildC(); else if (P) paintSrc(); return false; };
      if (b.error) return fail(b.error);
      if (meta.spec && meta.spec.x === 'pca') return fail('Choose “Row order” or a time column for the order, not the principal component.');
      let v = b.raw.t.slice(); const byRow = !meta.spec || meta.spec.x == null || meta.spec.x === 'row', notes = (b.notes || []).slice();
      if (!byRow) { v = b.raw.x.map((x, i) => [x, b.raw.t[i]]).sort((p, q) => p[0] - q[0]).map(p => p[1]); notes.push(`Sorted by “${b.axes[0].name}”. The lab assumes equal spacing in time.`); }
      const Pn = A.own(v, 0.7); if (Pn.error) return fail(Pn.error);
      EXT = { meta, P: Pn, name: b.axes[1].name, notes }; st.d = meta.sample || 'own'; st.o = 0; insp.pin(null); buildC(); save(); return true;
    }
    function pickData(v) {
      const s = SAMPLES.find(x => x.id === v);
      if (s) { PG.data.sample(s).then(text => { if (!dead) useTable({ name: s.name, text, spec: s.spec, sample: s.id, cite: s.cite }); }, () => { extMsg = 'The sample could not be loaded.'; if (P) paintSrc(); }); return; }
      if (v === 'own') { if (EXT && !EXT.meta.sample) { st.d = 'own'; buildC(); save(); return; } const m = PG.data.recall('sequence'); if (m && m.text && useTable(m)) return; selD.set(st.d, true); openData(); return; }
      st.d = v; insp.pin(null); buildC(); save();
    }
    function openData(file) {
      PG.data.open({ host: body, kind: 'target', rowOrder: true, file, labels: { target: 'Values, in time order', x: 'Order' }, title: 'One row per time step, at least 40 rows: a time column and a number column.', placeholder: 'hour,load_kW\n1,52.1\n2,49.8\n3,51.0', samplesTitle: 'or start from a made-up sample', samples: SAMPLES, maxRows: 1000,
        current: EXT && !file ? Object.assign({ remembered: !EXT.meta.sample && !!PG.data.recall('sequence') }, EXT.meta) : null,
        onUse: (b, meta) => { if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('sequence', meta)) extMsg = 'This browser would not store the table; it stays until you leave the page.'; } else PG.data.forget('sequence'); } const s = SAMPLES.find(x => x.id === meta.sample); if (s) meta.cite = s.cite; useTable(meta, b); } });
    }
    function exportC() { const v = blank(WA) ? { A: { one: [], free: [] }, B: { one: [], free: [] } } : vizC(), o = P.nt + st.o, r = z => (z == null || !isFinite(z) ? '' : +unit(z).toPrecision(8)); PG.data.download('sequence-forecasts.csv', PGA.data.toCSV(['position', 'value', 'part', 'A_one_step', 'B_one_step', 'A_free', 'B_free'], Array.from(P.z, (z, t) => [t + 1, r(z), t < P.nt ? 'train' : 'test', r(v.A.one[t]), r(v.B.one[t]), t >= o ? r(v.A.free[t - o]) : '', t >= o ? r(v.B.free[t - o]) : '']))); }
    const offDrop = HAS_DATA ? PG.data.dropTarget(L.stage, f => { if (st.part !== 'C') setPart('C'); openData(f); }) : () => {};

    /* ---------- part, mode, link ---------- */
    function stopAll() { stopCompare(); runA.stop(); runB.stop(); runC.stop(); stopWarm(); clearTimeout(playT); clearTimeout(lazyT); stopReplay(); }
    function open() {
      cv = {}; diag = null;   // the old canvases belong to another part: draw nothing until the new stage stands
      matchScen(); st.rev = -1; st.guess = null; st.gObj = null; st.scored = false; gk = 0; syncGroups();
      Object.keys(runs).forEach(i => { if (lent(runs[i].A)) delete runs[i]; });
      const stale = !RA || lent(RA) || nA !== JSON.stringify([runCfg('A'), runCfg('B')]);
      if (st.part !== 'C') { if (stale || (G() && st.part === 'A')) resetA(); if (st.part === 'B' && !G()) buildB(); }
      buildStage();
      if (st.part === 'C') { if (!WA || G() || lent(WA) || nC !== JSON.stringify([kindC(), G()])) buildC(); else warm(); } else if (st.part === 'B' && !G()) { buildB(); warm(); } else warm();
      refresh(); if (G()) paintGuess();
    }
    function setPart(v) { if (v === st.part) return; if (st.scored) st.gq[st.part]++; stopAll(); insp.pin(null); st.part = v; segPart.set(v, true); open(); save(); }
    function setMix(v) { if (v === 'guess') dropScen(); if (st.scored) st.gq[st.part]++; stopAll(); insp.pin(null); st.mx = v; modeBar.set(v); open(); save(); }
    function save() {
      matchScen(); const sc = curS();
      const d = A.DEF[st.su], o = (v, x) => (v === x ? null : v);
      api.save({ p: o(st.part, 'A'), mx: o(st.mx, 'classic'), su: o(st.su, 'van'), ca: o(st.ca, d.ca), cb: o(st.cb, d.cb), T: o(st.T, d.T), nh: o(st.nh, d.nh), s: o(st.s, d.s), opt: o(st.opt, d.opt), lr: o(st.lr, d.lr), gn: o(st.gain, d.gain), fb: o(st.fb, d.fb), ka: o(st.ka, d.ka), kb: o(st.kb, d.kb), C: o(st.C, d.C), sd: o(st.seed, d.seed),
        q: o(st.q, 0), hm: o(st.hm, 'h'), gs: o(st.gs, 'raw'), cu: o(st.cu, (sc && sc.set.cu) || (st.su === 'exp' ? 'gn' : 'acc')), dg: o(st.dg, 'B'), w: o(st.w, 'hand'), hc: o(st.hc, 'lstm'), t: o(st.t, (sc && sc.set.t) || 2), j: o(st.j, 0), b: sc && st.part === 'B' ? st.b : o(st.b, 'f'),
        d: o(st.d, 'sine'), nz: o(st.nz, DW.noise), ds: o(st.ds, DW.ds), wa: o(st.wa, DW.ca), wb: o(st.wb, DW.cb), o: o(st.o, 0), vw: o(st.vw, 'free'), sn: sc ? sc.key : null, sv: sc && st.sv >= 0 ? sc.variants[st.sv].key : null });
    }

    /* ---------- start ---------- */
    const want = st.d, s0 = A.scenario(Q.sn), v0 = s0 ? s0.variants.findIndex(v => v.key === Q.sv) : -1; if (!A.WAVES[want]) st.d = 'sine';
    buildScen();
    if (s0 && st.mx !== 'guess') { if (v0 >= 0) { applyScen(s0.key, v0, Q); } else { st.scn = s0.key; st.d = want; if (!A.WAVES[want]) EXT = extOf(want); open(); save(); } }
    else { open(); if (A.WAVES[want]) save(); }
    if (st.scn) { /* its series is already here */ } else if (want === 'own') { const m = HAS_DATA && PG.data.recall('sequence'); if (!(m && m.text && useTable(m))) { if (!(m && m.text && extMsg)) extMsg = 'Your own table is not part of the link and was not remembered in this browser, so the lab opened a made-up wave.'; if (P) paintSrc(); } } else if (!A.WAVES[want]) pickData(want);
    const offR = PG.onResize(L.stage, () => drawAll()), offT = PG.onTheme(() => drawAll());

    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Train.</b> Parts A and C open before the training: the networks have their start weights. Press Train and watch the curves. The first run stops after ${A.STEPS.van} steps (${A.STEPS.exp} for “Exploding”); Train again goes on, up to ${MAXA} steps. A changed setting starts over and waits for Train.</li>
<li><b>Scenarios.</b> Pick one of the nine in the bar on top. Each shows one idea in two to four versions. Click a version and press Train. “Compare all” trains every version, and the row of small pictures at the top of the lab shows the results side by side: click one to open that version. “Free play” gives you every setting back.</li>
<li><b>Part A, Remember.</b> The first input is the answer; the rest is noise. Two networks train on the same batches. The squares show the hidden state at every step. The curve below them shows how much of the learning signal, the gradient, reaches that step. Backpropagation through time computes it: it starts at the last step and works back to the first. Move the sequence length T and compare.</li>
<li><b>Setup.</b> <i>Vanishing</i> compares a plain recurrent neural network (RNN) with a long short-term memory (LSTM). <i>Exploding</i> starts the same RNN with large recurrent weights and trains it by plain gradient descent, without and with clipping.</li>
<li><b>Part B, Inside a cell.</b> Step a cell set by hand, or one you trained in Part A, through a sequence. Click any value for its arithmetic, or change an input and watch what follows.</li>
<li><b>Part C, Forecast.</b> Train on the first 70% of a series and forecast the rest, one step ahead or free running. Always compare with repeating the last value.${HAS_DATA ? ' Bring your own series as a comma-separated values (CSV) table; it stays in your browser.' : ''}</li></ul>
<h2>Things to try</h2>
<ul><li>Open the scenario “Fading memory”, guess the longest T at which the plain RNN still learns, then press “Compare all”. Press “New seed” and compare again: a single run can be lucky.</li>
<li>Press Train in Part A with the settings it opens with: T = 30. With 20 different seeds, the LSTM got at least 95% right after 300 steps in 18 of them and the RNN in none.</li>
<li>Set T to 8, then 12. The RNN now learns too: 10 of 10 seeds at T = 8 and 9 of 10 at T = 12.</li>
<li>Set the recurrent weights to × 3 at T = 30. The plain RNN learns in 10 of 10 seeds: its signal no longer fades. An RNN can remember; from an ordinary start it is hard to train to.</li>
<li>Set T to 60. After 300 steps the LSTM fails too (0 of 10 seeds). Raise the keep-gate bias to 2 and train to 600 steps: 7 of 10.</li>
<li>Exploding: over 20 seeds, 11 runs without clipping and 18 with clipping succeed after 400 steps. Now switch the optimizer to Adam: 16 and 16. Adam already limits the size of a step.</li>
<li>Part C: at a horizon of 10 steps the last value is the worst forecast, at 20 steps, one period, it is good again. Then choose the random walk: no network beat the last value.</li></ul>
<h2>What is simplified</h2>
<p>The networks are tiny (4 to 16 units, one layer) and the tasks are made up, so the results above belong to these settings: other sizes, seeds and learning rates give other results. With 16 units and a learning rate of 0.01, for example, the plain RNN learned T = 30 for 6 of 10 seeds. The LSTM forget gate and the GRU (gated recurrent unit) update gate start with bias 1; a plain RNN has no such setting. The GRU uses section 9.2’s form: the reset gate acts before the matrix product, and z is the share that is kept. In Part C each network reads the series from its start, while it was trained on windows of at most 30 values.</p>
<h2>References</h2>
<ul><li>S. Hochreiter, J. Schmidhuber, Long short-term memory, Neural Computation 9(8), 1997.</li>
<li>K. Cho et al., <a href="https://arxiv.org/abs/1406.1078">Learning phrase representations using RNN encoder-decoder for statistical machine translation</a>, 2014. The GRU.</li>
<li>R. Pascanu, T. Mikolov, Y. Bengio, <a href="https://arxiv.org/abs/1211.5063">On the difficulty of training recurrent neural networks</a>, 2013. Vanishing, exploding and clipping.</li>
<li>I. Goodfellow, Y. Bengio, A. Courville, Deep Learning, MIT Press, 2016. Chapter 10.</li></ul>`);

    return { destroy() { dead = true; stopAll(); scBar.remove(); offR(); offT(); offDrop(); offs.forEach(f => f()); insp.destroy(); modeBar.destroy(); } };
  });
})();
