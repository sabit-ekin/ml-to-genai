/* Playgrounds · Evaluation and overfitting lab (#play-evaluate).
   Part A, Threshold: the score histograms of two classes with one draggable threshold; the confusion matrix, precision,
     recall, F1 and the expected cost at any prevalence; ROC and precision-recall curves of two fitted models in one panel.
     Run sweeps the threshold from high to low and draws the curves.
   Part B, Complexity: polynomial degree on one regression problem (C9 in js/widgets-ch04c.js, sections 4.5 and 4.12), seen
     two ways (link parameter w): cross-validation (Run goes fold by fold) and bias and variance (Run adds training sets).
   Part C, Network: C9.trainer on noisy moons (section 8.1): A plain, B with dropout, weight decay and early stopping.
   Modes (link parameter mx): Classic; Inside the math (block diagram with Replay); Guess first.
   Scenarios (PG.scenarios, link sn and sv): the cases of A.SCENARIOS, each in its Part. A chart below the plots compares
     the versions (A.measure), and the plots mark the other versions with numbered badges.
   Your data (Part A): a 0/1 label and a score. Part A shows its scores at any threshold at once; Parts B and C open before
     their run and wait for Run or Train. */
(function () {
  'use strict';
  const A = window.PGA.evaluate, C9 = A.C9, esc = PG.esc, F = PG.fmt, T = PG.tex.n;
  const MIXES = [
    ['classic', 'Classic', ''],
    ['pipe', 'Inside the math', 'A block diagram of the computation with the current numbers. Replay builds it one box at a time; click a box for its math.'],
    ['guess', 'Guess first', 'Make a guess, then the lab runs and shows whether you were right.']
  ];
  const PIS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
  const COSTS = [1, 2, 3, 5, 10, 20, 30, 50, 100], BVMAX = 200, BVOPEN = 60, SHUFFLES = 20, GB = [8, 9, 7, 5], GC = [1, 2, 3, 4, 5, 6];
  const C0 = n => `var(--p-${n})`, int = v => Math.round(v).toLocaleString('en-US');
  const per10k = v => { const q = 1e4 * v; return q > 0 && q < 100 && Math.abs(q - Math.round(q)) > 0.05 ? q.toFixed(1) : int(q); };
  const pct = (v, d) => (isFinite(v) ? (100 * v).toFixed(d == null ? 1 : d) + '%' : '–');
  const piTxt = v => (100 * v).toFixed(v < 0.01 || Math.abs(100 * v - Math.round(100 * v)) > 0.05 ? 1 : 0) + '%';

  if (!document.getElementById('evaluate-style')) {
    const s = document.createElement('style'); s.id = 'evaluate-style';
    const SCN_CSS = '@media (min-width:761px){.pg-lab.pg-grow.ev-scn{--pg-h:max(43em,min(calc(100vh - 6em),55em))}}.pg-stage.ev-stage.ev-withcmp{grid-template-rows:minmax(0,1.2fr) minmax(0,1fr) 9.8em}'
      + '@media (max-width:760px){.pg-stage.ev-stage.ev-withcmp{grid-template-rows:auto}.pg-stage.ev-stage>.pg-cv.ev-cmp{height:12.5em}}';
    s.textContent = '.pg-stage.ev-stage{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1.2fr) minmax(0,1fr)}'
      + '.pg-stage.ev-mix{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:auto;align-content:start}'
      + '.pg-stage.ev-mix>.pg-cv{height:17.5em}.pg-stage.ev-mix.ev-g>.pg-cv{height:21em}'
      + '.pg-stage .ev-wide,.pg-stage.ev-mix>.pg-dpanel{grid-column:1/-1}.pg-stage.ev-mix>.pg-dpanel{order:-1}'
      + '.ev-sw{position:absolute;right:.4em;top:.3em;margin:0}.ev-sw .pg-seg{margin:0;flex-wrap:nowrap}.ev-sw .pg-seg button{font-size:.78em;padding:.28em .55em}'
      + '.ev-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em;font-size:.92em;color:var(--ink-2)}'
      + '.ev-src{font-size:.86em;line-height:1.4;padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--sunk);display:flex;flex-direction:column;gap:.3em}.ev-src[hidden]{display:none}'
      + '.ev-cite{font-size:.9em;color:var(--ink-2)}.ev-msg{color:var(--warn)}'
      + '.ev-tab{width:100%;border-collapse:collapse;font-size:.8em}.ev-tab th,.ev-tab td{padding:.18em .25em;text-align:right;border-bottom:1px solid var(--line)}.ev-tab th:first-child,.ev-tab td:first-child{text-align:left}'
      + '.ev-tab .a{color:var(--p-blue);font-weight:700}.ev-tab .b{color:var(--p-purple);font-weight:700}'
      + '.pg-note.ev-res{min-height:5.8em}.pg-note.ev-n2{min-height:2.9em}.pg-note.ev-n4{min-height:4.4em}'   // room for the longest text, so the lab never changes height
      + '.ev-lab .pg-runinfo{flex-basis:100%;min-height:1.5em}'   // the run line keeps its own row, also when it is empty
      + '.ev-guess{min-height:18em}.ev-guess .pg-guess{padding:.4em}.ev-verdict{text-align:center;margin:.3em 0 0;min-height:5.3em}'
      + '.ev-guess .btn:disabled{opacity:.5;cursor:default}.ev-guess .btn[aria-pressed=true]{opacity:1;background:color-mix(in srgb,var(--c) 18%,var(--surface));font-weight:700}'
      + '.ev-verdict b.ok{color:var(--good)}.ev-verdict b.no{color:var(--warn)}'
      + '@media (max-width:760px){.pg-stage.ev-stage,.pg-stage.ev-mix{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}.pg-stage.ev-stage>.pg-cv,.pg-stage.ev-mix>.pg-cv,.pg-stage.ev-mix.ev-g>.pg-cv{min-height:0;height:76vw}.pg-stage.ev-mix:not(.ev-g)>.pg-dpanel{min-height:19.5em}.ev-guess{min-height:30em}.ev-verdict{min-height:8.4em}.pg-lab.ev-lab:has(.ev-pB) .pg-insp{min-height:27em}}';
    s.textContent += SCN_CSS;
    document.head.appendChild(s);
  }

  PG.register('evaluate', function (body, api) {
    const Q = api.params, HAS_DATA = !!(PG.data && window.PGA.data);
    const num = (v, lo, hi, d) => { const x = +v; return v != null && v !== '' && isFinite(x) ? Math.max(lo, Math.min(hi, x)) : d; };
    const whole = (v, lo, hi, d) => Math.round(num(v, lo, hi, d));
    const near = (v, list, d) => { const x = num(v, -1e9, 1e9, d); return list.reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a)); };
    const st = {
      part: ['A', 'B', 'C'].includes(Q.p) ? Q.p : 'A', mx: MIXES.some(m => m[0] === Q.mx) ? Q.mx : 'classic',
      dA: HAS_DATA && ['own', 'sprob', 'sscore'].includes(Q.d) ? Q.d : 'made', sa: whole(Q.sa, 1, 999, 5),
      t: num(Q.t, -1e9, 1e9, 0.5), pi: Q.pi == null ? 0.1 : num(Q.pi, 0.001, 0.9, 0.1), m: Q.m === 'B' ? 'B' : 'A', c: Q.c === 'pr' ? 'pr' : 'roc',
      cfn: near(Q.fn, COSTS, 10), cfp: near(Q.fp, COSTS, 1),
      w: Q.w === 'bv' ? 'bv' : 'cv', n: 4 * Math.round(num(Q.n, 24, 80, 24) / 4), sg: Math.round(num(Q.sg, 0, 0.6, 0.3) * 20) / 20, sd: whole(Q.sd, 1, 999, 8),
      k: whole(Q.k, 2, 80, 5), fs: whole(Q.fs, 1, 999, 1), deg: whole(Q.g, 0, 10, 3), x: whole(Q.x, 0, A.G - 1, 45), te: Q.te === '1',
      rate: Math.round(num(Q.r, 0, 0.7, 0.4) * 10) / 10, wd: near(Q.wd, A.WDS, 0), es: Q.es !== '0', pa: 50 * Math.round(num(Q.pa, 50, 500, 150) / 50),
      nt: 20 * Math.round(num(Q.nt, 20, 200, 60) / 20), nz: Math.round(num(Q.nz, 0.05, 0.5, 0.3) * 20) / 20, sc: whole(Q.sc, 1, 999, 1),
      one: Q.one === '1', dp: whole(Q.dp, 0, 2, 0), scn: A.scenario(Q.sn) ? Q.sn : null, sv: 0,
      rev: -1, guess: null, gObj: null, scored: false, score: { A: [0, 0], B: [0, 0], C: [0, 0] }, gq: { A: 0, B: 0, C: 0 }
    };
    if (st.scn) st.sv = Math.max(0, A.scenario(st.scn).variants.findIndex(v => v.key === Q.sv));
    let scBar = null, VER = null, verKey = '';   // scenarios: the bar, and the numbers of every version
    let dead = false, playT = 0, replayT = 0, warm = 0;
    // Part A: data, curves, own table, score range, threshold; sweep = distinct score reached (-1: no sweep), held = threshold before it
    let MD = null, cA = null, cB = null, EXT = null, extMsg = '', dom = { lo: 0, hi: 1 }, thr = st.t, sweep = -1, held = null, dotN = 0, cc = {}, nb = 25;
    // Part B: data, folds, losses[fold][degree], fits, rows of means, the 1-SE choice, folds done, fold shown, earlier curves, true errors, bias-variance store
    let D0 = null, DB = null, folds = [], losses = [], fitsB = [], sumB = [], one = null, nf = 0, foldSel = 0, ghosts = [], TE = null, BV = null, shuf = [], GD_ = null, bvC = {};
    // Part C: points, the two runs, cached test results and surfaces; netGuess: the runs belong to a Guess first question
    let DC = null, NA = null, NB = null, tests = {}, surf = {}, netGuess = false;
    // Classic opens Parts B and C before the run (instructor, Dec 2026): no results until Run, Train or Step. New data, another part,
    // experiment or scenario and Reset go back to that. seen: a run has reached its end (60 training sets are enough), and from then
    // on a setting shows its finished run at once. Part A only reads given scores at a threshold, so it has nothing to wait for
    let seen = !!api.finished;
    const fresh = () => st.mx === 'classic' && st.part !== 'A' && !seen, wait = () => fresh() && !(st.part === 'C' ? NA && NA.it : st.w === 'cv' ? nf : BV && BV.K);
    const startOver = () => { seen = !!api.finished; };
    const ended = () => {
      if (!fresh() || !(st.part === 'C' ? doneC() : st.w === 'cv' ? nf >= maxF() : BV.K >= BVOPEN)) return;
      seen = true; if (st.part === 'B') preGhosts(); else if (needNets()) finish(); paintScen();
    };
    const own = () => st.dA !== 'made' && !!EXT;
    const curveOf = m => (m === 'B' && !own() ? cB : cA);
    const piList = () => (own() && !PIS.some(v => Math.abs(v - EXT.prep.share) < 1e-9) ? PIS.concat([EXT.prep.share]).sort((a, b) => a - b) : PIS);
    const piIdx = v => piList().reduce((b, p, i, l) => (Math.abs(p - v) < Math.abs(l[b] - v) ? i : b), 0);
    const dT = () => (dom.hi - dom.lo > 20 ? 1 : dom.hi - dom.lo > 2 ? 2 : 3);
    const thrTxt = () => (isFinite(thr) ? F(thr, dT()) : 'above every score');
    const thrX = () => (isFinite(thr) ? Math.max(dom.lo, Math.min(dom.hi, thr)) : dom.hi);

    const curS = () => (st.scn ? A.scenario(st.scn) : null), withCmp = () => !!st.scn && st.mx === 'classic';
    /* ---------- layout and rail ---------- */
    const L = PG.layout(body), grow = PG.grow(body, { stick: st.mx === 'classic' }), modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    body.classList.add('ev-lab');
    buildScen();
    const gPart = PG.ui.group(L.rail, 'Part', { lead: true });
    const segPart = PG.ui.seg(gPart, { label: '', value: st.part, options: [['A', 'A · Threshold', 'One threshold, four outcomes, two curves'], ['B', 'B · Complexity', 'Cross-validation, and bias and variance'], ['C', 'C · Network', 'Dropout, weight decay and early stopping']], onChange: v => setPart(v) });
    const partNote = PG.ui.note(gPart, '');
    const guard = f => () => { if (st.mx === 'guess' && st.guess == null) { guessNudge(); return false; } return f(); };

    /* Part A */
    const spA = [['Slow', 0.3], ['Normal', 1], ['Fast', 4]];
    const gRunA = PG.ui.group(L.rail, 'Run · sweep the threshold', { run: true });
    const runA = PG.runner(gRunA, { playLabel: 'Sweep', speeds: spA, speed: 1, step: guard(() => (st.mx === 'guess' ? dotStep() : sweepStep())),
      reset: () => { if (st.mx === 'guess') { dotN = 0; return; } if (sweep < 0) held = thr; sweep = 0; thr = Infinity; }, toEnd: guard(() => { if (st.mx === 'guess') dotN = 1000; else endSweep(); }),
      draw: () => { refreshA(); if (st.mx === 'guess' && dotN >= 1000) reveal(); }, visible: () => !!L.stage.offsetParent });
    const metA = PG.ui.metrics(gRunA, ['Precision', 'Recall', 'F1', 'Cost per 10,000']);
    const gThr = PG.ui.group(L.rail, 'Threshold and prevalence');
    const segM = PG.ui.seg(gThr, { label: 'Model shown', value: st.m, options: [['A', 'A'], ['B', 'B']], onChange: v => { st.m = v; endSweepQuiet(); changedA(); } });
    const sT = PG.ui.slider(gThr, { label: 'Threshold t', min: 0, max: 200, value: 0, map: v => dom.lo + v / 200 * (dom.hi - dom.lo), unmap: v => Math.round(200 * (v - dom.lo) / (dom.hi - dom.lo)), fmt: () => thrTxt(), onInput: v => setT(v) });
    const sPi = PG.ui.slider(gThr, { label: 'Prevalence π', min: 0, max: PIS.length - 1, value: 0, map: i => piList()[Math.min(i, piList().length - 1)], unmap: v => piIdx(v), fmt: piTxt, onInput: v => { st.pi = v; changedA(); } });
    const notePi = PG.ui.note(gThr, '');
    const gA = PG.ui.group(L.rail, 'Model A · one measurement', { ab: 'A', color: 'blue' }), noteA = PG.ui.note(gA, '', 'ev-n4');
    const gB = PG.ui.group(L.rail, 'Model B · three measurements', { ab: 'B', color: 'purple' }), noteB = PG.ui.note(gB, '', 'ev-n2');
    const gCost = PG.ui.group(L.rail, 'What a mistake costs');
    const cSl = (label, key) => PG.ui.slider(gCost, { label, min: 0, max: COSTS.length - 1, value: st[key], map: i => COSTS[i], unmap: v => COSTS.indexOf(v), onInput: v => { st[key] = v; changedA(); } });
    const sFn = cSl('One miss (false negative)', 'cfn'), sFp = cSl('One false alarm', 'cfp');
    PG.ui.buttons(gCost, [{ label: 'Go to the lowest cost', title: 'Move the threshold to the lowest expected cost on these cases', onClick: () => { runA.stop(); const q = costA(st.m); setT(q.t); insp.pin({ kind: 'min', id: 'min' }); } }]);
    const noteC = PG.ui.note(gCost, '', 'ev-n4');
    const gDA = PG.ui.group(L.rail, 'Cases');
    const selDA = PG.ui.select(gDA, { label: 'Source', value: st.dA, options: [['made', 'Part inspection (made up)']].concat(HAS_DATA ? [['sprob', 'Bearing faults (made up)'], ['sscore', 'Leak test, many ties (made up)'], ['own', 'Your data (paste or upload)…']] : []), onChange: v => pickData(v) });
    const srcA = PG.el(gDA, 'div', 'ev-src');
    PG.ui.buttons(gDA, (HAS_DATA ? [{ label: 'Your data…', primary: true, title: 'Paste or upload a table with a 0/1 label and a score', onClick: () => openData() }] : []).concat([{ label: 'New cases', title: 'Draw new parts and refit both models', onClick: () => { st.sa = st.sa % 999 + 1; st.dA = 'made'; buildA(); save(); } }]).concat(HAS_DATA ? [{ label: 'Download CSV', title: 'Save the held-out labels and scores', onClick: () => exportA() }] : []));

    /* Part B */
    const spB = [['Slow', 0.02], ['Normal', 0.05], ['Fast', 0.2]];
    const gView = PG.ui.group(L.rail, 'Experiment', { lead: true }); gPart.after(gView);
    const segW = PG.ui.seg(gView, { label: '', value: st.w, options: [['cv', 'Cross-validation', 'One data set, split again and again'], ['bv', 'Bias and variance', 'Many fresh training sets']], onChange: v => { runB.stop(); st.w = v; st.rev = -1; insp.pin(null); startOver(); settleB(); syncB(); buildStage(); save(); refreshB(); } });
    const gRunB = PG.ui.group(L.rail, 'Run · fold by fold', { run: true });
    const runB = PG.runner(gRunB, { playLabel: 'Run', speeds: spB, speed: 1, step: guard(() => stepB()), reset: () => { seen = false; if (fresh()) ghosts = []; resetB(); paintScen(); }, toEnd: guard(() => { if (st.mx === 'guess') { while (shuf.length < SHUFFLES) gStepB(); } else fillB(); }),
      draw: () => { ended(); refreshB(); if (st.mx === 'guess' && shuf.length >= SHUFFLES) reveal(); }, visible: () => !!L.stage.offsetParent });
    const metB = PG.ui.metrics(gRunB, ['–', '–', '–']), labB = [...metB.el.querySelectorAll('span')];
    const resB = PG.ui.note(gRunB, '', 'ev-res');
    const gDeg = PG.ui.group(L.rail, 'Model complexity');
    const sDeg = PG.ui.slider(gDeg, { label: 'Polynomial degree', min: 0, max: A.MAXD, value: st.deg, onInput: v => { st.deg = v; save(); refreshB(); } });
    const gK = PG.ui.group(L.rail, 'Folds');
    const sK = PG.ui.slider(gK, { label: 'Folds k', min: 0, max: 7, value: 0, map: i => A.KS(st.n)[Math.min(i, A.KS(st.n).length - 1)], fmt: v => (v === st.n && st.dp !== 1 ? v + ' (leave-one-out)' : String(v)), onInput: v => { st.k = v; ghosts = []; newFolds(); } });
    PG.ui.buttons(gK, [{ label: 'Reshuffle', title: 'Split the same rows into new folds; the old curve stays in gray', onClick: () => { runB.stop(); if (nf >= maxF()) { ghosts.push(sumB.map(r => r.mean)); if (ghosts.length > 12) ghosts.shift(); } st.fs = st.fs % 999 + 1; newFolds(); } }, { label: 'Clear the gray curves', title: 'Forget the earlier shuffles', onClick: () => { ghosts = []; refreshB(); } }]);
    const kOne = PG.ui.check(gK, { label: 'Score only the first fold (one single split)', value: st.one, onChange: v => { st.one = v; ghosts = []; newFolds(); } });
    const kTe = PG.ui.check(gK, { label: 'True test error (known here: made-up data)', value: st.te, onChange: v => { st.te = v; save(); drawAll(); } });
    const gDB = PG.ui.group(L.rail, 'Data (made up)');
    const sN = PG.ui.slider(gDB, { label: 'Training points n', min: 24, max: 80, step: 4, value: st.n, onInput: v => { const loo = st.k === st.n; st.n = v; if (loo || !A.KS(v).includes(st.k)) st.k = loo ? v : 5; startOver(); buildB(); } });
    const sSg = PG.ui.slider(gDB, { label: 'Noise σ', min: 0, max: 0.6, step: 0.05, value: st.sg, fmt: v => v.toFixed(2), onInput: v => { st.sg = v; startOver(); buildB(); } });
    const segDp = PG.ui.seg(gDB, { label: 'Every row twice?', value: String(st.dp), options: [['0', 'No', 'Each point is in the table once'], ['1', 'Yes', 'Each point is in the table twice, and the folds do not know it: a leak'], ['2', 'Yes, twins together', 'Each point is in the table twice, and both copies always go into the same fold']], onChange: v => { st.dp = +v; ghosts = []; newFolds(); } });
    const btnND = PG.ui.buttons(gDB, [{ label: 'New data set', title: 'Draw another set of points from the same curve', onClick: () => { runB.stop(); st.sd = st.sd % 999 + 1; startOver(); buildB(); } }]);
    const noteDB = PG.ui.note(gDB, '');

    /* Part C */
    const gRunC = PG.ui.group(L.rail, 'Run · train both networks', { run: true });
    const runC = PG.runner(gRunC, { playLabel: 'Train', speeds: [['Slow', 0.25], ['Normal', 1], ['Fast', 3]], speed: 1, step: guard(() => stepC()), reset: () => { seen = false; resetC(); paintScen(); }, toEnd: guard(() => { stopWarm(); if (doneC()) resetC(); while (!doneC()) advC(100); }),
      draw: () => { ended(); refreshC(); if (st.mx === 'guess' && doneC()) reveal(); }, visible: () => !!L.stage.offsetParent });
    const tabC = PG.el(gRunC, 'div', '');
    const gCA = PG.ui.group(L.rail, 'Network A · plain', { ab: 'A', color: 'blue' }); PG.ui.note(gCA, 'No dropout, no weight decay, all 1,500 steps.');
    const gCB = PG.ui.group(L.rail, 'Network B · regularized', { ab: 'B', color: 'purple' });
    const sRate = PG.ui.slider(gCB, { label: 'Dropout rate p', min: 0, max: 0.7, step: 0.1, value: st.rate, fmt: v => (v ? v.toFixed(1) : 'off'), onChange: v => { st.rate = Math.round(10 * v) / 10; rebuildNetB(); } });
    const sWd = PG.ui.slider(gCB, { label: 'Weight decay λ', min: 0, max: A.WDS.length - 1, value: st.wd, map: i => A.WDS[i], unmap: v => A.WDS.indexOf(v), fmt: v => (v ? String(v) : 'off'), onChange: v => { st.wd = v; rebuildNetB(); } });
    const kEs = PG.ui.check(gCB, { label: 'Early stopping', value: st.es, onChange: v => { st.es = v; sPa.el.hidden = !v; rebuildNetB(); } });
    const sPa = PG.ui.slider(gCB, { label: 'Patience (steps)', min: 50, max: 500, step: 50, value: st.pa, onChange: v => { st.pa = v; rebuildNetB(); } }); sPa.el.hidden = !st.es;
    const gDC = PG.ui.group(L.rail, 'Data (made up)');
    const sNt = PG.ui.slider(gDC, { label: 'Training points', min: 20, max: 200, step: 20, value: st.nt, onChange: v => { st.nt = v; startOver(); buildC(); } });
    const sNz = PG.ui.slider(gDC, { label: 'Noise', min: 0.05, max: 0.5, step: 0.05, value: st.nz, fmt: v => v.toFixed(2), onChange: v => { st.nz = v; startOver(); buildC(); } });
    PG.ui.buttons(gDC, [{ label: 'New points', title: 'Draw new training, validation and test points', onClick: () => { st.sc = st.sc % 999 + 1; startOver(); buildC(); } }]);
    PG.ui.note(gDC, '300 validation points draw the curves and stop B. 2,000 other points are the test set.');

    const groups = { A: [gRunA, gThr, gA, gB, gCost, gDA], B: [gView, gRunB, gDeg, gK, gDB], C: [gRunC, gCA, gCB, gDC] };
    // while guessing, the settings that the question fixes are hidden
    function syncGroups() {
      const g = st.mx === 'guess';
      Object.keys(groups).forEach(p => groups[p].forEach(e => { e.hidden = p !== st.part || (g && ![gRunA, gRunB, gRunC].includes(e)); }));
      if (st.part === 'A' && !g) { gB.hidden = own(); segM.el.hidden = own(); }
      if (st.part === 'B' && !g) { gK.hidden = st.w !== 'cv'; segDp.el.hidden = st.w !== 'cv'; }
      metA.el.hidden = metB.el.hidden = tabC.hidden = g; resB.hidden = g;
      PG.ui.retitle(gRunA, g ? 'Run · inspect 1,000 parts' : 'Run · sweep the threshold');
      PG.ui.retitle(gRunB, g ? 'Run · 20 reshuffles' : st.w === 'cv' ? 'Run · fold by fold' : 'Run · add training sets');
      PG.ui.retitle(gRunC, g ? 'Run · train the plain network' : 'Run · train both networks');
    }

    /* ---------- stage ---------- */
    let cv = {}, diag = null, offs = [];
    const LAY = {
      A: [['hist', 1], ['cm', 0], ['curve', 0]], Bcv: [['data', 0], ['err', 0], ['heat', 1]], Bbv: [['data', 0], ['err', 0], ['along', 1]], C: [['sA', 0], ['sB', 0], ['loss', 1]],
      gA: [['dots', 0], ['cm', 0]], gB: [['err', 0], ['picks', 0]], gC: [['sA', 0], ['loss', 0]]
    };
    const NAME = { hist: 'Score histograms with the threshold, and the expected cost', cm: 'Confusion matrix', curve: 'ROC or precision-recall curve', data: 'Data and fitted curves', err: 'Error against the polynomial degree', heat: 'Loss of every fold and degree', along: 'Bias squared, variance and noise along x', sA: 'Network A', sB: 'Network B', loss: 'Loss against the training step', cmp: 'The versions of the scenario, compared', dots: 'One thousand parts', picks: 'Degree picked by each shuffle' };
    const DRAW = { hist: drawHist, cm: drawCm, curve: drawCurve, data: () => (st.w === 'cv' ? drawData() : drawFits()), err: () => (st.w === 'cv' || st.mx === 'guess' ? drawErr() : drawBV()), heat: drawHeat, along: drawAlong, sA: () => drawNet('A'), sB: () => drawNet('B'), loss: drawLoss, cmp: drawCmp, dots: drawDots, picks: drawPicks };
    function buildStage() {
      offs.forEach(f => f()); offs = [];
      [...L.stage.children].forEach(c => { if (!c.classList.contains('pgd-ov')) c.remove(); });
      L.stage.className = 'pg-stage ' + (st.mx === 'classic' ? 'ev-stage ev-p' + st.part : 'ev-mix') + (st.mx === 'guess' ? ' ev-g' : '') + (withCmp() ? ' ev-withcmp' : '');
      body.classList.toggle('ev-scn', withCmp());
      cv = {};
      const lay = LAY[st.mx === 'guess' ? 'g' + st.part : st.part === 'B' ? 'B' + st.w : st.part];
      lay.forEach(([key, wide]) => {
        const c = cv[key] = PG.canvas(L.stage, { label: NAME[key], cls: wide ? 'ev-wide' : '', drag: key === 'hist' });
        offs.push(PG.pointer(c.el, {
          down: key === 'hist' ? p => c.map && (Math.abs(p.x - c.map.X(thrX())) < (p.e.pointerType === 'touch' ? 26 : 12) || p.e.pointerType !== 'touch') : null,
          drag: key === 'hist' ? p => { runA.stop(); const m = c.map; setT(m.ix(p.x)); } : null,
          hover: p => { if (key === 'hist') c.el.style.cursor = c.map && Math.abs(p.x - c.map.X(thrX())) < 12 ? 'ew-resize' : 'pointer'; const s = pick(key, p); insp.hover(s); drawAll(); }, leave: () => { insp.hover(null); drawAll(); },
          click: p => { const s = pick(key, p); if (s) choose(s); insp.toggle(s); }
        }));
        PG.keys(c.el);
        const k = e => onKey(key, e); c.el.addEventListener('keydown', k); offs.push(() => c.el.removeEventListener('keydown', k));
      });
      if (withCmp()) cv.cmp = PG.canvas(L.stage, { label: NAME.cmp, cls: 'ev-wide ev-cmp', passive: true });
      if (cv.curve) {
        const sw = PG.ui.seg(cv.curve.wrap, { label: '', value: st.c, options: [['roc', 'ROC', 'Receiver operating characteristic curve'], ['pr', 'PR', 'Precision-recall curve']], onChange: v => { st.c = v; save(); drawAll(); insp.refresh(); } });
        sw.el.classList.add('ev-sw'); sw.el.querySelector('.pg-seg').setAttribute('aria-label', 'Curve');
      }
      diag = null;
      if (st.mx !== 'classic') {
        diag = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => { if (st.mx === 'pipe') insp.hover(id && id.startsWith('ev') ? { kind: 'box', id: id.slice(2) } : null); } });
        diag.addEventListener('click', onPanelBtn);
      }
    }
    // a click can also move the focus of the lab: a degree, a fold, an x
    function choose(s) {
      if (s.kind === 'deg' || s.kind === 'loss' || s.kind === 'bvdeg') { st.deg = s.d; sDeg.set(s.d, true); if (s.f != null) foldSel = s.f; save(); refreshB(); }
      if (s.kind === 'bx') { st.x = s.j; save(); refreshB(); }
    }
    function pinTo(s) { choose(s); insp.pin(s); }
    function onKey(key, e) {
      const d = { ArrowRight: 1, ArrowLeft: -1, ArrowUp: 1, ArrowDown: -1 }[e.key];
      if (d == null && e.key !== 'Enter') return;
      e.preventDefault(); if (noPick()) return;
      const a = insp.pinned, cyc = (list, at) => list[d == null ? Math.max(0, at) : Math.max(0, Math.min(list.length - 1, (at < 0 ? (d > 0 ? -1 : 1) : at) + d))];
      if (key === 'hist') { runA.stop(); if (d != null) setT(nudgeT(d)); insp.pin({ kind: 'thr', id: 'thr' }); }
      else if (key === 'cm') { const ids = ['tp', 'fn', 'fp', 'tn', 'rec', 'prec', 'acc'], id = cyc(ids, a && a.kind === 'cell' ? ids.indexOf(a.id) : -1); insp.pin({ kind: 'cell', id }); }
      else if (key === 'curve') { runA.stop(); const c = curveOf(st.m), k = Math.max(0, Math.min(c.t.length - 1, A.indexAt(c, thr) + (d || 0))); setT(c.t[k]); insp.pin({ kind: 'pt', id: st.m + k, m: st.m, k }); }
      else if (key === 'data') { if (st.w === 'bv') pinTo(bxSel(st.x + (d || 0))); else { const i = Math.max(0, Math.min(DB.n - 1, (a && a.kind === 'dpt' ? a.i + (d || 0) : 0))); insp.pin({ kind: 'dpt', id: 'd' + i, i }); } }
      else if (key === 'along') pinTo(bxSel(st.x + (d || 0)));
      else if (key === 'err' || key === 'picks') { if (st.mx === 'guess') return; const g = Math.max(0, Math.min(A.MAXD, st.deg + (d || 0))); pinTo(st.w === 'cv' ? { kind: 'deg', id: 'g' + g, d: g } : { kind: 'bvdeg', id: 'v' + g, d: g }); }
      else if (key === 'heat') { if (!nf) return; let f = foldSel < 0 ? 0 : foldSel, g = st.deg; if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') g += d; else if (d) f -= d; f = Math.max(0, Math.min(nf - 1, f)); g = Math.max(0, Math.min(A.MAXD, g)); pinTo({ kind: 'loss', id: f + '_' + g, f, d: g }); }
      else if (key === 'sA' || key === 'sB') { const i = Math.max(0, Math.min(st.nt - 1, a && a.kind === 'np' ? a.i + (d || 0) : 0)); insp.pin({ kind: 'np', id: key + i, i, m: key[1] }); }
      else if (key === 'loss' && NA) { const n = NA.its.length - 1, i = Math.max(0, Math.min(n, a && a.kind === 'it' ? a.i + (d || 0) : 0)); insp.pin({ kind: 'it', id: 'i' + i, i }); }
      drawAll();
    }

    /* ---------- Part A: state ---------- */
    const nudgeT = d => Math.max(dom.lo, Math.min(dom.hi, thrX() + d * (dom.hi - dom.lo) / 200));
    const words = () => (own() ? { pos: 'positive', neg: 'negative', P: 'Positive', N: 'Negative', case: 'cases' } : { pos: 'defective', neg: 'good', P: 'Defective', N: 'Good', case: 'parts' });
    function costA(m) { const key = [m, st.pi, st.cfn, st.cfp].join(); return cc[key] || (cc[key] = A.costs(curveOf(m), st.pi, st.cfn, st.cfp)); }
    function nowA(m) { const c = curveOf(m || st.m), r = A.rates(c, thr); return Object.assign({ c, r }, { o: A.outcome(r.tpr, r.fpr, st.pi, st.cfn, st.cfp) }); }
    function buildA() {
      runA.stop(); cc = {}; sweep = -1; held = null;
      if (own()) { cA = A.curve(EXT.prep.y, EXT.prep.s); cB = null; st.m = 'A'; const pad = 0.03 * (cA.hi - cA.lo), w = cA.hi - cA.lo, whole = !EXT.prep.prob && w >= 5 && w <= 40 && EXT.prep.s.every(Number.isInteger); nb = whole ? w + 1 : 25; dom = EXT.prep.prob ? { lo: 0, hi: 1 } : whole ? { lo: cA.lo - 0.5, hi: cA.hi + 0.5 } : { lo: cA.lo - pad, hi: cA.hi + pad }; }   // whole-number scores: one bin for each
      else { MD = A.makeA(st.sa); cA = A.curve(MD.y, MD.sA); cB = A.curve(MD.y, MD.sB); dom = { lo: 0, hi: 1 }; nb = 25; }
      if (!isFinite(thr) || thr < dom.lo || thr > dom.hi) thr = own() && !EXT.prep.prob ? (dom.lo + dom.hi) / 2 : 0.5;
      sPi.input.max = piList().length - 1; st.pi = piList()[piIdx(st.pi)]; sPi.set(st.pi, true); sT.set(thr, true); segM.set(st.m, true); selDA.set(st.dA, true);
      const n = cA.t.length; spA[0][1] = n / 1500; spA[1][1] = n / 400; spA[2][1] = n / 100;
      paintSrc(); syncGroups(); refreshA();
    }
    function setT(v) { sweep = -1; held = null; thr = isFinite(v) ? Math.max(dom.lo, Math.min(dom.hi, v)) : v; changedA(); }
    function changedA() { sT.set(thrX(), true); save(); refreshA(); }
    function sweepStep() {
      const c = curveOf(st.m), K = c.t.length - 1;
      if (sweep < 0) { held = thr; sweep = 0; }
      if (sweep < K) { sweep++; thr = c.t[sweep]; }
      if (sweep >= K) { endSweep(); return false; }
      return true;
    }
    function endSweep() { sweep = -1; if (held != null && isFinite(held)) thr = held; else if (!isFinite(thr) || thr <= curveOf(st.m).lo) thr = dom.lo === 0 && dom.hi === 1 ? 0.5 : (dom.lo + dom.hi) / 2; held = null; }
    function endSweepQuiet() { runA.stop(); if (sweep >= 0) endSweep(); }
    function refreshA() { if (st.part !== 'A') return; paintRailA(); drawAll(); insp.refresh(); paintDiag(); }
    function paintRailA() {
      const q = nowA(), w = words(); sT.set(thrX(), true);
      metA.set(isFinite(q.o.prec) ? F(q.o.prec, 3) : '–', F(q.o.rec, 3), F(q.o.f1, 3), per10k(q.o.cost));
      if (st.mx === 'guess') runA.info(dotN ? `${int(dotN)} of 1,000 parts inspected.` : '');
      else runA.info(sweep >= 0 ? `${isFinite(thr) ? 't = ' + thrTxt() : 'Start'}: ${q.r.tp + q.r.fp} of ${q.c.n} flagged.` : `Alarm when score ≥ ${thrTxt()}.`);
      notePi.innerHTML = `The share of ${own() ? 'positive cases' : 'defective parts'} where the model is used. ${own() ? 'In this table' : 'In the held-out set'} it is ${piTxt(q.c.P / q.c.n)}; the lab reweights the two histograms, it does not redraw them.`;
      const line = m => { const z = nowA(m), c = curveOf(m); return `${m === 'A' ? 'Area under the ROC curve (AUC)' : 'AUC'} ${F(A.auc(c), 3)}, ${m === 'A' ? 'average precision (AP)' : 'AP'} ${F(A.ap(c, st.pi), 3)}. At t: precision ${isFinite(z.o.prec) ? F(z.o.prec, 2) : '–'}, recall ${F(z.o.rec, 2)}, cost ${per10k(z.o.cost)}.`; };
      noteA.textContent = line('A'); if (!own()) noteB.textContent = line('B');
      PG.ui.retitle(gA, own() ? 'Your score · ' + EXT.names[0] : 'Model A · one measurement');
      const k = costA(st.m), rl = A.ruleT(st.cfn, st.cfp);
      noteC.innerHTML = `Lowest expected cost (▼): ${per10k(k.min)} per 10,000 at ${isFinite(k.t) ? 't = ' + F(k.t, dT()) : 'no alarms at all'}.` + (ruleOK() ? ` The rule C<sub>FP</sub>/(C<sub>FP</sub> + C<sub>FN</sub>) = ${F(rl, 3)} (◇).` : '');
    }
    const ruleOK = () => !own() || EXT.prep.prob;
    function paintSrc() {
      const msg = extMsg ? `<span class="ev-msg">${esc(extMsg)}</span>` : ''; extMsg = '';
      if (!own()) { srcA.innerHTML = `<span>Made-up parts with three measurements. Two logistic regression models are really fitted to ${A.N_TRAIN} training parts, half of them defective. The plots use ${A.N_POS} defective and ${A.N_NEG} good held-out parts, the same for A and B.</span>${msg}`; return; }
      const p = EXT.prep;
      srcA.innerHTML = `<span><b>${esc(EXT.meta.name)}</b>: ${int(p.n)} rows, ${int(p.n1)} positive. Label ${esc(EXT.names[1])}, score ${esc(EXT.names[0])}.</span>` + p.notes.map(n => `<span class="ev-msg">${esc(n)}</span>`).join('') + (EXT.meta.cite ? `<span class="ev-cite">${EXT.meta.cite}</span>` : '') + msg;
    }

    /* ---------- Part B: state ---------- */
    function buildB() {
      runB.stop(); ghosts = []; if (!A.KS(st.n).includes(st.k)) st.k = A.KS(st.n).reduce((a, b) => (Math.abs(b - st.k) < Math.abs(a - st.k) ? b : a));
      D0 = A.dataB(st.n, st.sg, st.sd); DB = A.rowsB(D0, st.w === 'cv' ? st.dp : 0); TE = A.truthErrors(D0);
      BV = A.bvInit(st.n, st.sg, 7); bvC = {}; while (!fresh() && BV.K < BVOPEN) A.bvAdd(BV);
      sN.set(st.n, true); sSg.set(st.sg, true); sDeg.set(st.deg, true);
      newFolds();
    }
    const maxF = () => (st.one ? 1 : folds.length);   // a single split scores one fold only
    function newFolds() { runB.stop(); DB = A.rowsB(D0, st.dp); folds = A.foldsRows(DB, st.k, st.fs, st.dp); losses = []; fitsB = []; nf = 0; sumUp(); if (fresh()) foldSel = -1; else { fillFolds(); preGhosts(); } syncB(); save(); refreshB(); }
    const fillFolds = () => { while (nf < maxF()) addFold(); foldSel = 0; };
    // the start in Classic before a run, the finished run everywhere else
    function settleB() {
      if (fresh()) { ghosts = []; resetB(); }
      else if (st.w === 'cv') { if (nf < maxF()) { fillFolds(); preGhosts(); } }
      else if (BV.K < BVOPEN) { while (BV.K < BVOPEN) A.bvAdd(BV); bvC = {}; }
    }
    function addFold() { const r = A.foldFit(DB, folds[nf]); fitsB.push(r); losses.push(r.map(q => q.score)); foldSel = nf; nf++; sumUp(); }
    function sumUp() { sumB = nf ? A.cvSummary(losses) : []; one = nf ? A.oneSE(sumB) : null; }
    // the scenario “One split is luck” shows other shuffles with the finished run
    function preGhosts() { const s = curS(); if (s && s.ghosts) { runVersions(); if (st.sv >= 0 && VER) ghosts = VER[st.sv].curves.slice(1, 13); } }
    function resetB() {
      if (st.mx === 'guess') { shuf = []; return; }
      if (st.w === 'cv') { losses = []; fitsB = []; nf = 0; foldSel = -1; sumUp(); } else { BV = A.bvInit(st.n, st.sg, 7); bvC = {}; if (!fresh()) A.bvAdd(BV); }
    }
    function fillB() { if (st.w === 'cv') { if (nf >= maxF()) return; while (nf < maxF()) addFold(); } else { while (BV.K < BVMAX) A.bvAdd(BV); bvC = {}; } }
    function stepB() {
      if (st.mx === 'guess') return gStepB();
      if (st.w === 'cv') { if (nf >= maxF()) resetB(); addFold(); return nf < maxF(); }
      if (BV.K >= BVMAX) resetB(); else { A.bvAdd(BV); bvC = {}; }
      return BV.K < BVMAX;
    }
    // guess first: 24 points, 5 folds, twenty shuffles (seeds 1 to 20)
    function gData() { const seed = GB[st.gq.B % GB.length]; if (!GD_ || GD_.seed !== seed) GD_ = { seed, D: A.dataB(24, 0.3, seed) }; return GD_.D; }
    function gStepB() { if (shuf.length < SHUFFLES) shuf.push(A.cvAll(gData(), A.foldsB(24, 5, shuf.length + 1))); return shuf.length < SHUFFLES; }
    const bvS = d => bvC['s' + d] || (bvC['s' + d] = A.bvStats(BV, d)), bvX = d => bvC['x' + d] || (bvC['x' + d] = A.bvAt(BV, d));
    const bxSel = j => { j = Math.max(0, Math.min(A.G - 1, j)); return { kind: 'bx', id: 'x' + j, j }; };
    function syncB() {
      const cvw = st.w === 'cv'; segW.set(st.w, true);
      sK.input.max = A.KS(st.n).length - 1; sK.input.value = A.KS(st.n).indexOf(st.k); sK.show();
      const v = st.mx === 'guess' ? [0.03, 0.12, 0.5] : cvw ? [st.k / 500, st.k / 180, st.k / 40] : [0.06, 0.4, 2]; spB.forEach((s, i) => (s[1] = v[i]));
      (cvw ? ['Lowest mean', '1-SE rule', 'SE of the best'] : ['Bias²', 'Variance', 'Total']).forEach((t, i) => (labB[i].textContent = t));
      btnND.el.hidden = !cvw; syncGroups();
    }
    function refreshB() { if (st.part !== 'B') return; paintRailB(); drawAll(); insp.refresh(); paintDiag(); }
    function paintRailB() {
      if (st.mx === 'guess') { runB.info(shuf.length ? `${shuf.length} of ${SHUFFLES} shuffles.` : ''); return; }
      noteDB.innerHTML = st.w === 'cv' ? `y = sin(2πx) + noise. Data set ${st.sd}.` : 'y = sin(2πx) + noise: every training set is a new draw of n points.';
      if (st.w === 'cv') {
        const ok = nf > 1 && one;
        if (st.one && one) { metB.set('deg ' + one.best, '–', '–'); runB.info('One fold scored, no more.'); resB.innerHTML = `Degree ${one.best} has the lowest loss on these ${folds[0].length} held-out rows: ${F(sumB[one.best].mean, 4)}. One number has no spread, so you cannot see how much of it is luck.`; return; }
        metB.set(ok ? 'deg ' + one.best : '–', ok ? 'deg ' + one.pick : '–', ok ? F(one.se, 3) : '–');
        runB.info(nf ? `${nf} of ${folds.length} folds scored.` : 'No fold scored yet.');
        resB.innerHTML = !ok ? 'Each fold is held out once. Two folds are needed for a standard error (SE).' : `Degree ${one.best} has the lowest mean loss. Line: ${F(sumB[one.best].mean, 4)} + ${F(one.se, 4)} = ${F(one.line, 4)}. ${one.pick < one.best ? `The one-standard-error rule takes the simpler degree ${one.pick}.` : 'No simpler degree is under it.'}`;
      } else {
        if (wait()) { metB.set('–', '–', '–'); runB.info('No training set yet.'); resB.innerHTML = 'Every training set is a fresh draw from the same curve. Two are needed to estimate the variance.'; return; }
        const s = bvS(st.deg);
        metB.set(F(s.bias2, 3), F(s.variance, 3), F(s.total, 3)); runB.info(`${BV.K} training set${BV.K === 1 ? '' : 's'} so far.`);
        resB.innerHTML = BV.K < 2 ? 'One training set has no spread. Add another to estimate the variance.' : `Degree ${st.deg}, averaged over x: ${F(s.bias2, 3)} + ${F(s.variance, 3)} + ${F(s.noise, 3)} (noise σ²) = ${F(s.total, 3)}. Lowest total so far: degree ${bvBest()}.`;
      }
    }
    const bvBest = () => A.DEGS.reduce((b, d) => (bvS(d).total < bvS(b).total ? d : b), 0);

    /* ---------- Part C: state ---------- */
    const verNets = [];   // the finished networks of the other versions
    const doneC = () => NA.done && (st.mx === 'guess' || NB.done);
    const optB = () => ({ rate: st.rate, wd: st.wd, early: st.es, patience: st.pa });
    function stopWarm() { cancelAnimationFrame(warm); warm = 0; }
    function dataC() { DC = st.mx === 'guess' ? A.netData(GC[st.gq.C % GC.length], 60, 0.3) : A.netData(st.sc, st.nt, st.nz); }
    function resetC() { stopWarm(); NA = A.netRun(DC); NB = A.netRun(DC, optB()); tests = {}; surf = {}; }
    function buildC() { runC.stop(); dataC(); resetC(); if (st.mx !== 'guess' && !fresh()) finish(); save(); refreshC(); }
    function rebuildNetB() { runC.stop(); stopWarm(); if (fresh()) { resetC(); save(); refreshC(); return; } NB = A.netRun(DC, optB()); tests.B = surf.B = null; save(); finish(); refreshC(); }
    // train to the end a few frames at a time, so that finished networks appear without freezing the page
    function finish() {
      stopWarm();
      const f = () => { warm = 0; if (dead || st.part !== 'C') return; if (!doneC()) { advC(100); if (!PG.reduced() || doneC()) refreshC(); } else moreNets(); if (!doneC() || needNets()) warm = requestAnimationFrame(f); };
      warm = requestAnimationFrame(f);
    }
    function advC(k) { if (!NA.done) { NA.step(k); tests.A = surf.A = null; } if (st.mx !== 'guess' && !NB.done) { NB.step(k); tests.B = surf.B = null; } }
    function stepC() { stopWarm(); if (doneC()) resetC(); advC(10); return !doneC(); }
    const net = m => (m === 'A' ? NA : NB), testOf = m => tests[m] || (tests[m] = A.netTest(net(m).net, DC));
    const lastV = R => (R.stopped ? R.best : R.va[R.va.length - 1]);
    const trainNow = m => { const R = net(m); return R.stopped ? C9.mlpLoss(R.net, DC.train.X, DC.train.y, DC.train.n).loss : R.tr[R.tr.length - 1]; };
    function refreshC() { if (st.part !== 'C' || !NA) return; paintRailC(); drawAll(); insp.refresh(); paintDiag(); }
    function paintRailC() {
      const R = NB, a = testOf('A');
      runC.info(wait() ? 'Step 0: not trained yet.' : st.mx === 'guess' ? `Step ${int(NA.it)} of 1,500.` : `Step ${int(NA.it)}.${R.stopped ? ` B stopped at ${int(R.it)}.` : ''}`);
      if (st.mx === 'guess') return;
      const b = testOf('B'), off = wait(), row = (n, x, y) => `<tr><td>${n}</td><td>${off ? '–' : x}</td><td>${off ? '–' : y}</td></tr>`;
      tabC.innerHTML = `<table class="ev-tab"><tr><th></th><th class="a">A</th><th class="b">B</th></tr>${row('Training loss', ...['A', 'B'].map(m => { const v = trainNow(m); return v < 0.001 ? '&lt; 0.001' : F(v, 3); }))}${row('Validation loss', F(lastV(NA), 3), F(lastV(NB), 3))}${row('Test loss', F(a.loss, 3), F(b.loss, 3))}${row('Test accuracy', pct(a.acc), pct(b.acc))}</table>`;
    }

    /* ---------- part and mode ---------- */
    function syncPart() {
      segPart.set(st.part, true);
      partNote.innerHTML = { A: 'A model gives scores. A threshold turns them into decisions. Drag it and read what it costs.', B: 'How flexible should the model be? One regression problem, two ways to answer.', C: 'The same small network twice, on the same points from the same start.' }[st.part];
      syncGroups();
    }
    function stopAll() { runA.stop(); runB.stop(); runC.stop(); stopWarm(); clearTimeout(playT); stopReplay(); }
    function open() {   // the data and the picture of the part now shown
      st.rev = -1; st.guess = null; st.gObj = null; st.scored = false; dotN = 0; shuf = [];
      buildStage();
      if (st.part === 'A') { if (!cA) buildA(); else { if (sweep >= 0) endSweep(); syncGroups(); refreshA(); } }
      else if (st.part === 'B') { if (!DB) buildB(); else { settleB(); syncB(); refreshB(); } }
      else if (st.mx === 'guess' || !NA || netGuess) { netGuess = st.mx === 'guess'; buildC(); }
      else { if (fresh()) resetC(); else if (!doneC() || needNets()) finish(); refreshC(); }
      paintDiag();
    }
    // the question counter moves on when the answered question leaves the screen, so its data stay in place until then
    function leaveQ() { if (st.scored) st.gq[st.part]++; st.scored = false; }
    function setPart(v) { if (v === st.part) return; leaveQ(); stopAll(); startOver(); insp.pin(null); st.part = v; syncPart(); open(); save(); }
    function setMix(v) { leaveQ(); stopAll(); insp.pin(null); st.mx = v; modeBar.set(v); grow.stick(v === 'classic'); syncPart(); open(); save(); }

    /* ---------- drawing helpers ---------- */
    function drawAll() { Object.keys(cv).forEach(k => { if (cv[k].visible()) DRAW[k](); }); }
    const start = (key, b) => { const c = cv[key], f = c.fit(), Cc = PG.col(); f.ctx.clearRect(0, 0, f.w, f.h); return { c, ctx: f.ctx, w: f.w, h: f.h, C: Cc, b: { l: b[0], r: f.w - b[1], t: b[2], b: f.h - b[3] } }; };
    const line = (ctx, pts, color, w, dash) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); ctx.restore(); };
    const axes = (ctx, C, b) => line(ctx, [[b.l, b.t], [b.l, b.b], [b.r, b.b]], C.line, 1);
    const tick = (ctx, C, s, x, y, align) => PG.text(ctx, s, x, y, { C, size: 11, align: align || 'center', color: C.ink2 });
    const title = (ctx, C, s, x, y) => PG.text(ctx, s, x, y, { C, size: 12, bold: true, color: C.ink });
    // diagonal lines inside the current clip
    const hatch = (ctx, x0, y0, x1, y1, color, gap) => { ctx.strokeStyle = color; ctx.lineWidth = 1.3; ctx.beginPath(); const H = y1 - y0; for (let x = x0 - H - (x0 - H) % (gap || 7); x < x1; x += gap || 7) { ctx.moveTo(x, y1); ctx.lineTo(x + H, y0); } ctx.stroke(); };
    const box = (ctx, x, y, w, h, color, a, hat, on, C) => { ctx.save(); ctx.fillStyle = PG.rgba(color, a); ctx.fillRect(x, y, w, h); if (hat && w > 0 && h > 0) { ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip(); hatch(ctx, x, y, x + w, y + h, PG.rgba(color, 0.55)); } ctx.restore(); ctx.strokeStyle = on ? C.ink : color; ctx.lineWidth = on ? 2.6 : 1.3; ctx.strokeRect(x, y, w, h); };
    const measure = (ctx, C, s, size, bold) => { ctx.font = `${bold ? 700 : 600} ${size}px ${C.font}`; return ctx.measureText(s).width; };
    const tag = (g, x, y) => { if (wait()) PG.waitTag(g.ctx, st.part === 'C' ? ['Not trained yet: press Train', 'Press Train'] : ['Not run yet: press Run', 'Press Run'], x, y, g.C); };
    const niceTop = v => { const p = Math.pow(10, Math.floor(Math.log10(v || 1))); return [1, 1.5, 2, 3, 4, 5, 6, 8, 10].map(k => k * p).find(k => k >= v * 0.999) || v; };

    /* ---------- Part A: drawing ---------- */
    function binsA(m) {
      const c = curveOf(m), pos = new Array(nb).fill(0), neg = pos.slice();
      const ys = own() ? EXT.prep.y : MD.y, ss = own() ? EXT.prep.s : m === 'B' ? MD.sB : MD.sA;
      ss.forEach((s, i) => { const k = Math.max(0, Math.min(nb - 1, Math.floor((s - dom.lo) / (dom.hi - dom.lo) * nb))); (ys[i] ? pos : neg)[k]++; });
      return { pos, neg, fp: pos.map(v => v / c.P), fn: neg.map(v => v / c.N) };
    }
    function drawHist() {
      { const C0 = PG.col(); PG.key(cv.hist).set([{ s: 0, fill: C0.rose, stroke: C0.ink, lw: 1.6, t: 'cost at this threshold' }, { s: 'down', r: 6, fill: C0.green, t: 'lowest cost' }].concat(ruleOK() ? { s: 'dia', r: 6, fill: C0.surface, stroke: C0.gold, lw: 2.2, t: 'threshold from the cost rule' } : [])); }
      const { c, ctx, w, h, C, b } = start('hist', [46, 14, 44, 24]), H = binsA(st.m), W = words(), sel = insp.active();
      const mid = b.t + 0.6 * (b.b - b.t), cT = mid + 26, X = v => b.l + (b.r - b.l) * (v - dom.lo) / (dom.hi - dom.lo), top = Math.max(...H.fp, ...H.fn) * 1.08, Y = v => mid - (mid - b.t) * v / top;
      const xt = X(thrX()), bw = (b.r - b.l) / nb, ax = isFinite(thr);
      // alarm side
      ctx.fillStyle = PG.rgba(C.slate, 0.09); if (ax) ctx.fillRect(xt, b.t, b.r - xt, mid - b.t);
      [['neg', H.fn, C.teal, [5, 3]], ['pos', H.fp, C.orange, []]].forEach(([k, v, col, dash]) => {
        const path = () => { ctx.beginPath(); v.forEach((q, i) => { if (q > 0) ctx.rect(b.l + i * bw, Y(q), bw, mid - Y(q)); }); };
        [[b.l, ax ? xt : b.r, k === 'pos'], [ax ? xt : b.r, b.r, k === 'neg']].forEach(([x0, x1, bad]) => {
          if (x1 <= x0) return;
          ctx.save(); ctx.beginPath(); ctx.rect(x0, b.t - 2, x1 - x0, mid - b.t + 2); ctx.clip(); path(); ctx.fillStyle = PG.rgba(col, bad ? 0.2 : 0.34); ctx.fill();
          if (bad) { ctx.clip(); hatch(ctx, x0, b.t, x1, mid, col); }
          ctx.restore();
        });
        const pts = [[b.l, mid]]; v.forEach((q, i) => { pts.push([b.l + i * bw, Y(q)], [b.l + (i + 1) * bw, Y(q)]); }); pts.push([b.r, mid]);
        line(ctx, pts, col, 1.8, dash);
      });
      if (sel && sel.kind === 'bin') { ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.strokeRect(b.l + sel.i * bw, b.t, bw, mid - b.t); }
      line(ctx, [[b.l, mid], [b.r, mid]], C.line, 1.2);
      [0, top / 2, top].forEach(v => tick(ctx, C, pct(v, 0), b.l - 12, Y(v), 'right'));
      // the expected cost at every threshold, on the same axis
      const K = costA(st.m), cu = curveOf(st.m), cmax = K.max || 1, YC = v => b.b - (b.b - cT) * v / (cmax * 1.04), pts = [[b.r, YC(K.v[0])]];
      for (let i = 1; i < cu.t.length; i++) { const x = Math.max(b.l, Math.min(b.r, X(cu.t[i]))); pts.push([x, YC(K.v[i - 1])], [x, YC(K.v[i])]); }
      pts.push([b.l, YC(K.v[K.v.length - 1])]);
      axes(ctx, C, { l: b.l, r: b.r, t: cT, b: b.b }); line(ctx, pts, C.rose, 2);
      tick(ctx, C, per10k(cmax), b.l - 5, YC(cmax), 'right'); tick(ctx, C, '0', b.l - 5, b.b, 'right');
      const ds = niceTop((dom.hi - dom.lo) / 6), nd = Math.max(0, Math.min(4, 1 - Math.floor(Math.log10(ds) + 1e-9) - (Math.abs(ds / 10 ** Math.floor(Math.log10(ds) + 1e-9) % 1) < 1e-6 ? 1 : 0)));   // round tick steps
      for (let i = Math.ceil(dom.lo / ds - 1e-6); i * ds <= dom.hi + 1e-9; i++) tick(ctx, C, F(i * ds, nd), X(i * ds), b.b + 12);
      const xm = isFinite(K.t) ? X(K.t) : b.r, ym = YC(K.min), rl = A.ruleT(st.cfn, st.cfp);
      if (ruleOK()) { const xr = X(rl), yr = YC(K.v[A.indexAt(cu, rl)]), on = sel && sel.kind === 'rule'; ctx.beginPath(); ctx.moveTo(xr, yr - 7); ctx.lineTo(xr + 6, yr); ctx.lineTo(xr, yr + 7); ctx.lineTo(xr - 6, yr); ctx.closePath(); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = on ? C.ink : C.gold; ctx.lineWidth = on ? 3 : 2.2; ctx.stroke(); }
      const onM = sel && sel.kind === 'min'; ctx.beginPath(); ctx.moveTo(xm, ym - 2); ctx.lineTo(xm - 7, ym - 14); ctx.lineTo(xm + 7, ym - 14); ctx.closePath(); ctx.fillStyle = C.green; ctx.fill(); ctx.strokeStyle = onM ? C.ink : C.surface; ctx.lineWidth = onM ? 2.4 : 1.2; ctx.stroke();
      // the threshold line, with a handle
      const onT = sel && sel.kind === 'thr';
      line(ctx, [[xt, b.t - 6], [xt, b.b]], C.ink, onT ? 3 : 2);
      PG.text(ctx, 'expected cost per 10,000', b.l + 6, cT - 9, { C, size: 11.5, bold: true, color: C.rose, halo: true });
      PG.marker(ctx, xt, YC(K.v[A.indexAt(cu, thr)]), 5, 0, C.rose, C.ink, 1.6);
      ctx.beginPath(); ctx.arc(xt, mid, 9, 0, 7); ctx.fillStyle = C.ink; ctx.fill(); PG.text(ctx, '◂▸', xt, mid + 0.5, { C, size: 11, bold: true, align: 'center', color: C.surface });
      const r = nowA().r, lab = `t = ${thrTxt()}`, lw = measure(ctx, C, lab, 12, true) / 2 + 4, xl = Math.max(b.l + lw, Math.min(b.r - lw, xt));
      PG.text(ctx, lab, xl, 30, { C, size: 12, bold: true, align: 'center', halo: true });
      if (xl - lw - b.l > 50) PG.text(ctx, '◂ pass', xl - lw - 6, 30, { C, size: 11.5, align: 'right', color: C.ink2 });
      if (b.r - xl - lw > 50) PG.text(ctx, 'alarm ▸', xl + lw + 6, 30, { C, size: 11.5, color: C.ink2 });
      if (withCmp() && ['thr', 'cost'].includes(st.scn)) curS().variants.forEach((v, i) => { const t = A.full(A.scenarioSet(curS(), i)).t; if (Math.abs(X(t) - xt) > 12) vBadge(ctx, i, X(t), YC(K.v[A.indexAt(cu, t)]), C); });
      // legend
      const col = st.m === 'B' ? C.purple : C.blue; PG.abBadge(ctx, st.m, 8, 12, col, '', { C, r: 9 }); let lx = 34;
      ctx.fillStyle = PG.rgba(C.teal, 0.45); ctx.fillRect(lx, 7, 11, 11); line(ctx, [[lx, 18], [lx, 7], [lx + 11, 7], [lx + 11, 18]], C.teal, 1.6, [3, 2]); PG.text(ctx, W.neg, lx + 16, 13, { C, size: 11.5, color: C.ink }); lx += 26 + measure(ctx, C, W.neg, 11.5);
      ctx.fillStyle = PG.rgba(C.orange, 0.45); ctx.fillRect(lx, 7, 11, 11); ctx.strokeStyle = C.orange; ctx.lineWidth = 1.6; ctx.strokeRect(lx, 7, 11, 11); PG.text(ctx, W.pos, lx + 16, 13, { C, size: 11.5, color: C.ink }); lx += 26 + measure(ctx, C, W.pos, 11.5);
      ctx.save(); ctx.beginPath(); ctx.rect(lx, 7, 11, 11); ctx.clip(); hatch(ctx, lx, 7, lx + 11, 18, C.ink, 4); ctx.restore(); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1; ctx.strokeRect(lx, 7, 11, 11); PG.text(ctx, 'mistakes', lx + 16, 13, { C, size: 11.5, color: C.ink }); lx += 26 + measure(ctx, C, 'mistakes', 11.5);
      const right = 'share of each class in a bin'; if (w - lx - 14 > measure(ctx, C, right, 11) + 10) tick(ctx, C, right, b.r, 13, 'right');
      c.map = { X, ix: px => { const v = dom.lo + (px - b.l) / (b.r - b.l) * (dom.hi - dom.lo), s = (dom.hi - dom.lo) / 200; return dom.lo + Math.round((v - dom.lo) / s) * s; }, b, mid, cT, bw, xm, ym, xr: ruleOK() ? X(rl) : NaN, yr: YC(K.v[A.indexAt(cu, rl)]) };
      c.el.setAttribute('aria-label', `Score histograms of the ${W.neg} and the ${W.pos} ${W.case} under model ${st.m}, with the threshold at ${thrTxt()}: ${r.tp} of ${cu.P} ${W.pos} ${W.case} caught, ${r.fp} of ${cu.N} ${W.neg} ones flagged. Below, the expected cost at each threshold. Left and right arrow keys move the threshold.`);
    }
    function guessCells() { const g = A.round(st.gq.A), n = dotN, o = dotOrder(g); let tp = 0, fn = 0, fp = 0, tn = 0; for (let i = 0; i < n; i++) { const k = o[i]; if (k === 0) tp++; else if (k === 1) fn++; else if (k === 2) fp++; else tn++; } return { tp, fn, fp, tn, prec: tp / (tp + fp), rec: tp / (tp + fn) }; }
    function drawCm() {
      const { c, ctx, w, h, C } = start('cm', [0, 0, 0, 0]), g = st.mx === 'guess', o = g ? guessCells() : nowA().o, W = g ? { P: 'Defective', N: 'Good', pos: 'defective', neg: 'good' } : words(), sel = insp.active();
      const f = v => (g ? int(v) : per10k(v)), l = 74, t = 40, bars = g ? 2 : 3, bh = g ? 46 : h < 250 ? 34 : 37, H = h - t - bars * bh - 12, cw = (w - l - 10) / 2, ch = H / 2, rects = [];
      title(ctx, C, g ? 'Parts inspected so far' : `Expected out of 10,000 ${words().case}`, 10, 13);
      PG.text(ctx, 'alarm', l + cw / 2, 31, { C, size: 11.5, align: 'center', color: C.ink2 }); PG.text(ctx, 'pass', l + 1.5 * cw, 31, { C, size: 11.5, align: 'center', color: C.ink2 });
      [['tp', 0, 0, C.orange, 'caught (TP)', 0], ['fn', 1, 0, C.orange, 'missed (FN)', 1], ['fp', 0, 1, C.teal, 'false alarm (FP)', 1], ['tn', 1, 1, C.teal, 'cleared (TN)', 0]].forEach(([id, i, j, col, lab, bad]) => {
        const x = l + i * cw + 2, y = t + j * ch + 2, cw2 = cw - 4, ch2 = ch - 4, row = j ? o.fp + o.tn : o.tp + o.fn, sh = row > 0 ? o[id] / row : 0, on = sel && sel.kind === 'cell' && sel.id === id;
        box(ctx, x, y, cw2, ch2, col, 0.07 + 0.42 * sh, bad, on, C); rects.push({ id, x, y, w: cw2, h: ch2 });
        const s = f(o[id]), fs = Math.min(24, Math.max(14, ch2 * 0.36));
        PG.text(ctx, s, x + cw2 / 2, y + ch2 / 2 - 7, { C, size: fs, bold: true, align: 'center', halo: true });
        PG.text(ctx, cw2 < 96 ? lab.replace('false alarm', 'false') : lab, x + cw2 / 2, y + ch2 / 2 + fs / 2 + 4, { C, size: 11, align: 'center', color: C.ink, halo: true });
      });
      [W.P, W.N].forEach((s, j) => PG.text(ctx, s, l - 6, t + (j + 0.5) * ch, { C, size: 11.5, align: 'right', bold: true, color: j ? C.teal : C.orange }));
      // recall: the caught share of the top row; precision: the real share of the left column
      [['rec', 'Recall', o.rec, `of ${f(o.tp + o.fn)} ${W.pos} caught`, C.orange, C.orange], ['prec', 'Precision', o.prec, `of ${f(o.tp + o.fp)} alarms real`, C.orange, C.teal], ['acc', 'Accuracy', o.acc, 'of all decided right', C.slate, C.rose]].slice(0, bars).forEach(([id, name, v, txt, c1, c2], j) => {
        const y = t + H + 12 + j * bh, bw = w - l - 14, ok = isFinite(v), on = sel && sel.kind === 'cell' && sel.id === id;
        PG.text(ctx, name, l - 6, y + 7, { C, size: 11.5, bold: true, align: 'right' });
        if (ok) { ctx.fillStyle = PG.rgba(c1, 0.8); ctx.fillRect(l + 2, y, bw * v, 14); box(ctx, l + 2 + bw * v, y, bw * (1 - v), 14, c2, 0.12, true, false, C); }
        ctx.strokeStyle = on ? C.ink : C.ink2; ctx.lineWidth = on ? 2.4 : 1; ctx.strokeRect(l + 2, y, bw, 14);
        const cap = ok ? `${pct(v)} ${txt}` : id === 'prec' ? '–  no alarms, so 0/0: undefined' : '–';
        PG.text(ctx, cap, Math.min(l + 2, w - 8 - measure(ctx, C, cap, 11.5)), y + 25, { C, size: 11.5 });   // a long caption moves left instead of being cut off
        rects.push({ id, x: l, y: y - 3, w: bw + 4, h: 34 });
      });
      c.map = { rects };
      c.el.setAttribute('aria-label', `Confusion matrix: ${f(o.tp)} caught, ${f(o.fn)} missed, ${f(o.fp)} false alarms, ${f(o.tn)} cleared. Recall ${pct(o.rec)}, precision ${isFinite(o.prec) ? pct(o.prec) : 'undefined'}. Arrow keys step through the cells.`);
    }
    function drawCurve() {
      const { c, ctx, w, h, C, b } = start('curve', [40, 14, 46, 34]), roc = st.c === 'roc', sel = insp.active(), X = v => b.l + (b.r - b.l) * v, Y = v => b.b - (b.b - b.t) * v;
      for (let k = 0; k <= 4; k++) { const v = k / 4; line(ctx, [[X(v), b.t], [X(v), b.b]], PG.rgba(C.line, 0.6), 1); line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], PG.rgba(C.line, 0.6), 1); tick(ctx, C, String(v), X(v), b.b + 11, k === 4 ? 'right' : 'center'); tick(ctx, C, String(v), b.l - 5, Y(v), 'right'); }
      axes(ctx, C, b);
      if (roc) line(ctx, [[X(0), Y(0)], [X(1), Y(1)]], C.ink2, 1.2, [4, 4]); else line(ctx, [[X(0), Y(st.pi)], [X(1), Y(st.pi)]], C.ink2, 1.2, [4, 4]);
      const marks = [], ops = [], sc = withCmp() ? curS() : null;
      if (sc && sc.key === 'views') sc.variants.forEach((v, i) => { if (i === st.sv) return; const pi = A.full(A.scenarioSet(sc, i)).pi; if (roc) return; const q = A.prPoints(cB, pi).map(z => [X(z.r), Y(z.p)]), L = q.reduce((o, p, j) => { o.push([j ? q[j - 1][0] : X(0), p[1]], p); return o; }, []); line(ctx, L, PG.rgba(C[PG.SCN_COL[i]], 0.75), 1.6); vBadge(ctx, i, X(0.6), L[L.findIndex(p => p[0] >= X(0.6))][1], C); });
      (own() ? ['A'] : ['B', 'A']).forEach(m => {
        const cu = curveOf(m), col = m === 'A' ? C.blue : C.purple, dash = m === 'A' ? [] : [7, 4], k = A.indexAt(cu, thr);
        const at = roc ? cu.t.map((_, i) => [X(cu.fp[i] / cu.N), Y(cu.tp[i] / cu.P), i]) : A.prPoints(cu, st.pi).map(q => [X(q.r), Y(q.p), q.k]);
        const path = q => (roc ? q : q.reduce((o, p, i) => { if (i) o.push([q[i - 1][0], p[1]]); else o.push([X(0), p[1]]); o.push(p); return o; }, []));   // precision-recall: steps, as average precision sums them
        if (sweep >= 0) { ctx.globalAlpha = 0.22; line(ctx, path(at), col, 1.6, dash); ctx.globalAlpha = 1; const done = at.filter(q => q[2] <= k); if (done.length) line(ctx, path(done), col, 2.6, dash); } else line(ctx, path(at), col, 2.4, dash);
        at.forEach(q => marks.push({ m, k: q[2], x: q[0], y: q[1] }));
        const op = at.find(q => q[2] === k); if (op) ops.push([m, op, col, k]);
      });
      if (sel && sel.kind === 'pt') { const q = marks.find(z => z.m === sel.m && z.k === sel.k); if (q) { ctx.beginPath(); ctx.arc(q.x, q.y, 9, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); } }
      ops.forEach(([m, op, col]) => PG.marker(ctx, op[0], op[1], 6, m === 'A' ? 0 : 1, col, C.ink, m === st.m ? 2.4 : 1.2));
      if (sc && ['thr', 'cost'].includes(sc.key)) { const cu = curveOf(st.m); sc.variants.forEach((v, i) => { const f = A.full(A.scenarioSet(sc, i)), z = A.rates(cu, f.t), o = A.outcome(z.tpr, z.fpr, st.pi); if (roc || isFinite(o.prec)) vBadge(ctx, i, X(roc ? z.fpr : z.tpr) + (i === st.sv ? 17 : 0), Y(roc ? z.tpr : o.prec) + (i === st.sv ? 9 : 0), C); }); }
      if (!roc && ops.length === 0) PG.text(ctx, 'no alarms: precision undefined', X(0.5), Y(0.5), { C, size: 11.5, align: 'center', color: C.ink2, halo: true });
      let lx = 8; const val = m => (roc ? 'AUC ' + F(A.auc(curveOf(m)), 3) : 'AP ' + F(A.ap(curveOf(m), st.pi), 3));
      PG.text(ctx, roc ? 'AUC' : 'AP', lx, 14, { C, size: 11.5, bold: true }); lx += 7 + measure(ctx, C, roc ? 'AUC' : 'AP', 11.5, true);
      (own() ? ['A'] : ['A', 'B']).forEach(m => { const s = val(m).split(' ')[1]; PG.abBadge(ctx, m, lx, 14, m === 'A' ? C.blue : C.purple, s, { C, size: 11.5, r: 9 }); lx += 30 + measure(ctx, C, s, 11.5, true); });
      tick(ctx, C, roc ? 'false positive rate →' : 'recall →', b.r, b.b + 25, 'right');
      PG.text(ctx, roc ? 'recall (true positive rate)' : 'precision', b.l - 2, b.t - 12, { C, size: 11, color: C.ink2 });
      PG.text(ctx, roc ? 'no skill' : `no skill = π`, roc ? X(0.62) : X(0.02) + 2, roc ? Y(0.62) + 14 : Math.max(b.t + 24, Y(st.pi) - 8), { C, size: 11, color: C.ink2, halo: true, align: 'left' });
      c.map = { marks, b };
      c.el.setAttribute('aria-label', `${roc ? 'Receiver operating characteristic' : 'Precision-recall'} curves. ${(own() ? ['A'] : ['A', 'B']).map(m => `Model ${m}: ${val(m)}`).join('; ')}. The markers are the operating points at threshold ${thrTxt()}. Arrow keys move from one distinct score to the next.`);
    }
    // guess first: which outcome part number i has (0 caught, 1 missed, 2 false alarm, 3 cleared), in a fixed random order
    let dotC = {};
    function dotOrder(g) { const key = [g.tp, g.fn, g.fp].join(); if (!dotC[key]) { const o = []; for (let i = 0; i < 1000; i++) o.push(i < g.tp ? 0 : i < g.P ? 1 : i < g.P + g.fp ? 2 : 3); dotC[key] = window.PGM.rng(17).shuffle(o); } return dotC[key]; }
    function dotStep() { dotN = Math.min(1000, dotN + (dotN >= 1000 ? 0 : 8)); return dotN < 1000; }
    function drawDots() {
      const { c, ctx, w, h, C } = start('dots', [0, 0, 0, 0]), g = A.round(st.gq.A), o = dotOrder(g), nc = Math.max(20, Math.round(Math.sqrt(1000 * w / (h - 62)))), nr = Math.ceil(1000 / nc), sx = (w - 16) / nc, sy = (h - 62) / nr, r = Math.min(sx, sy) * 0.36;
      title(ctx, C, '1,000 parts on the line', 10, 13);
      for (let i = 0; i < 1000; i++) {
        const x = 8 + (i % nc + 0.5) * sx, y = 26 + (Math.floor(i / nc) + 0.5) * sy, k = i < dotN ? o[i] : -1;
        if (k < 0) { ctx.fillStyle = PG.rgba(C.slate, 0.3); ctx.beginPath(); ctx.arc(x, y, r * 0.6, 0, 7); ctx.fill(); }
        else if (k === 0) PG.marker(ctx, x, y, r * 1.25, 1, C.orange, C.ink, 1.2);
        else if (k === 1) PG.marker(ctx, x, y, r * 1.1, 1, C.surface, C.orange, 2);
        else if (k === 2) PG.marker(ctx, x, y, r * 1.15, 2, C.teal, C.ink, 0.8);
        else PG.marker(ctx, x, y, r * 0.75, 0, PG.rgba(C.teal, 0.28));
      }
      const leg = [[1, C.orange, C.ink, 'defective, alarm'], [1, C.surface, C.orange, 'defective, missed'], [2, C.teal, C.ink, 'good, false alarm'], [0, PG.rgba(C.teal, 0.28), null, 'good, passed']], cw = (w - 16) / 2;
      leg.forEach(([sh, fill, ed, t], i) => { const x = 14 + (i % 2) * cw, y = h - 26 + Math.floor(i / 2) * 16; PG.marker(ctx, x, y, 4.5, sh, fill, ed, 1.2); tick(ctx, C, t, x + 10, y, 'left'); });
      c.el.setAttribute('aria-label', `${dotN} of 1,000 parts inspected.`);
    }

    /* ---------- Part B: drawing ---------- */
    const YB = { lo: -2.1, hi: 2.1 };
    function frameB(key, ttl) {
      const s = start(key, [32, 12, 28, 26]), X = v => s.b.l + (s.b.r - s.b.l) * v, Y = v => s.b.t + (s.b.b - s.b.t) * (YB.hi - v) / (YB.hi - YB.lo);
      axes(s.ctx, s.C, s.b); [0, 0.5, 1].forEach(v => tick(s.ctx, s.C, String(v), X(v), s.b.b + 11, v === 1 ? 'right' : 'center')); [-2, -1, 0, 1, 2].forEach(v => tick(s.ctx, s.C, F(v, 0), s.b.l - 5, Y(v), 'right'));
      tick(s.ctx, s.C, 'x →', X(0.75), s.b.b + 11); title(s.ctx, s.C, ttl, 8, 13);
      return Object.assign(s, { X, Y, clip: f => { s.ctx.save(); s.ctx.beginPath(); s.ctx.rect(s.b.l, s.b.t, s.b.r - s.b.l, s.b.b - s.b.t); s.ctx.clip(); f(); s.ctx.restore(); } });
    }
    const curvePts = (S, f) => { const p = []; for (let i = 0; i <= 120; i++) { const y = f(i / 120); p.push([S.X(i / 120), S.Y(Math.max(-9, Math.min(9, y)))]); } return p; };
    function drawData() {
      const f = foldSel >= 0 && foldSel < nf ? foldSel : -1, S = frameB('data', f >= 0 ? `Degree ${st.deg}, fold ${f + 1} held out: loss ${F(losses[f][st.deg], 3)}` : `${DB.n} points, ${folds.length} folds`), { ctx, C, X, Y } = S, sel = insp.active();
      const val = new Set(f >= 0 ? folds[f] : []);
      S.clip(() => {
        line(ctx, curvePts(S, C9.truth), C.slate, 1.5, [5, 4]);
        if (f >= 0) { const co = fitsB[f][st.deg].c; folds[f].forEach(i => line(ctx, [[X(DB.x[i]), Y(DB.y[i])], [X(DB.x[i]), Y(Math.max(-9, Math.min(9, C9.polyEval(co, DB.x[i]))))]], C.rose, 1.6)); line(ctx, curvePts(S, x => C9.polyEval(co, x)), C.blue, 2.6); }
      });
      for (let i = 0; i < DB.n; i++) { const v = val.has(i), on = sel && sel.kind === 'dpt' && sel.i === i; PG.marker(ctx, X(DB.x[i]) + (DB.base && i >= DB.base ? 7 : 0), Y(DB.y[i]), v ? 5.6 : 4, v ? 1 : 0, v ? C.gold : C.teal, on ? C.ink : C.surface, on ? 2.4 : 1.1); }
      const ly = S.b.b - 10; let lx = S.b.l + 10; [[0, C.teal, 'trains'], [1, C.gold, 'held out']].forEach(([sh, col, t]) => { PG.marker(ctx, lx, ly, 4.5, sh, col, C.surface, 1); PG.text(ctx, t, lx + 9, ly, { C, size: 11, halo: true, color: C.ink2 }); lx += 22 + measure(ctx, C, t, 11); });
      line(ctx, [[lx, ly], [lx + 16, ly]], C.slate, 1.5, [5, 4]); PG.text(ctx, 'truth', lx + 21, ly, { C, size: 11, halo: true, color: C.ink2 });
      S.c.map = { X, Y, pts: [...DB.x].map((x, i) => [X(x) + (DB.base && i >= DB.base ? 7 : 0), Y(DB.y[i])]) };
      S.c.el.setAttribute('aria-label', `${DB.n} points around a sine curve${f >= 0 ? `; fold ${f + 1} is held out and the degree-${st.deg} fit to the others has loss ${F(losses[f][st.deg], 3)} on it` : ''}. Arrow keys step through the points.`);
    }
    function drawFits() {
      if (wait()) {
        const S = frameB('data', `Degree ${st.deg}: no training set yet`), ly = S.b.b - 10; S.clip(() => line(S.ctx, curvePts(S, C9.truth), S.C.ink, 1.8, [6, 4]));
        line(S.ctx, [[S.b.l + 8, ly], [S.b.l + 22, ly]], S.C.ink, 3, [5, 3]); PG.text(S.ctx, 'truth', S.b.l + 27, ly, { C: S.C, size: 11, halo: true, color: S.C.ink2 }); tag(S, (S.b.l + S.b.r) / 2, (S.b.t + S.b.b) / 2);
        S.c.map = null; S.c.el.setAttribute('aria-label', 'The true curve. No training set yet: press Run.'); return;
      }
      const S = frameB('data', `Degree ${st.deg}: ${BV.K} fit${BV.K === 1 ? '' : 's'}, one per training set`), { ctx, C, X, Y } = S, z = bvX(st.deg), q = z[st.x], fs = BV.fits[st.deg];
      S.clip(() => {
        fs.slice(-60).forEach((co, i, l) => line(ctx, curvePts(S, x => C9.polyEval(co, x)), i === l.length - 1 ? C.blue : PG.rgba(C.blue, 0.16), i === l.length - 1 ? 1.4 : 1));
        line(ctx, [[X(q.x), S.b.t], [X(q.x), S.b.b]], C.ink2, 1, [3, 3]);
        line(ctx, curvePts(S, C9.truth), C.ink, 1.8, [6, 4]);
        line(ctx, z.map(p => [X(p.x), Y(p.avg)]), C.gold, 3);
        if (BV.K > 1) { const sd = Math.sqrt(q.variance); line(ctx, [[X(q.x) + 5, Y(q.avg - sd)], [X(q.x) + 5, Y(q.avg + sd)]], C.purple, 4); }
        line(ctx, [[X(q.x) - 4, Y(q.avg)], [X(q.x) - 4, Y(q.truth)]], C.rose, 4);
      });
      PG.marker(ctx, X(q.x), Y(q.avg), 4.5, 0, C.gold, C.ink, 1.3); PG.marker(ctx, X(q.x), Y(q.truth), 4.2, 1, C.surface, C.ink, 1.6);
      const ly = S.b.b - 10, keys = [[C.gold, 'average', []], [C.ink, 'truth', [5, 3]], [C.purple, '±1 SD', []], [C.rose, 'gap', []]]; const long = keys.reduce((s, [, t]) => s + 19 + measure(ctx, C, t, 11), 0);
      let lx = Math.max(S.b.l + 1, Math.min(S.b.l + 8, S.w - 14 - long)); const gapL = Math.max(3, Math.min(9, (S.w - 5 - lx - long) / 3));   // closer together where the chart is narrow
      keys.forEach(([col, t, d]) => { line(ctx, [[lx, ly], [lx + 14, ly]], col, 3, d); PG.text(ctx, t, lx + 19, ly, { C, size: 11, halo: true, color: C.ink2 }); lx += 19 + gapL + measure(ctx, C, t, 11); });
      S.c.map = { X, Y };
      S.c.el.setAttribute('aria-label', `${BV.K} fitted polynomials of degree ${st.deg}, their average and the true curve. At x = ${F(q.x, 2)} the average is ${F(q.avg, 3)} and the truth ${F(q.truth, 3)}. Arrow keys move x.`);
    }
    function frameErr(key, ttl, top, head) {   // head: the room over the axes
      const s = start(key, [40, 12, head || 48, 38]), cw = (s.b.r - s.b.l) / A.DEGS.length, X = d => s.b.l + (d + 0.5) * cw, Y = v => s.b.b - (s.b.b - s.b.t) * Math.min(1.03, v / top);
      axes(s.ctx, s.C, s.b); for (let i = 0; i <= 4; i++) { const v = top * i / 4; line(s.ctx, [[s.b.l, Y(v)], [s.b.r, Y(v)]], PG.rgba(s.C.line, 0.55), 1); tick(s.ctx, s.C, F(v, 2), s.b.l - 5, Y(v), 'right'); }
      A.DEGS.forEach(d => tick(s.ctx, s.C, String(d), X(d), s.b.b + 11)); tick(s.ctx, s.C, 'polynomial degree →', s.b.r, s.b.b + 26, 'right'); title(s.ctx, s.C, ttl, 8, 13);
      s.c.map = { at: x => { const d = Math.floor((x - s.b.l) / cw); return d >= 0 && d <= A.MAXD ? d : null; }, b: s.b };
      return Object.assign(s, { X, Y, cw, top });
    }
    function drawErr() {
      const g = st.mx === 'guess', cur = g ? shuf[shuf.length - 1] : { rows: sumB, best: one && one.best, pick: one && one.pick, line: one && one.line }, rows = cur ? cur.rows : [], gh = g ? shuf.slice(0, -1).map(q => q.rows.map(r => r.mean)) : ghosts;
      // the legend: the same entries before and after Run, so the plot keeps its size while the folds are scored
      const K = PG.col(); PG.key(cv.err).set(g ? [] : [{ s: 0, r: 4.2, fill: K.blue, t: st.one ? 'loss of the fold' : 'mean of the folds' }]
        .concat(st.one ? [] : [{ s: 0, r: 2.8, fill: PG.rgba(K.ink2, 0.6), t: 'loss of one fold' }, { s: 0, r: 4, fill: K.rose, t: 'the fold held out now' }])
        .concat([{ s: 'ring', stroke: K.green, lw: 2.4, t: 'lowest' }]).concat(st.one ? [] : [{ s: 1, r: 6.5, stroke: K.gold, lw: 2.4, t: '1-SE rule' }])
        .concat([{ s: 'l', stroke: K.teal, lw: 2, dash: '2 3', t: 'training' }]).concat(st.te ? [{ s: 'l', stroke: K.rose, lw: 2, dash: '8 4', t: 'true' }] : [])
        .concat(ghosts.length || (fresh() && curS() && curS().ghosts) ? [{ s: 'l', stroke: PG.rgba(K.slate, 0.6), lw: 1.6, t: 'other shuffles' }] : []));
      const best = rows.length ? Math.min(...rows.map(r => r.mean)) : 0.1, top = niceTop(Math.max(0.2, Math.min(5 * Math.max(best, 0.02), Math.max(0.05, ...rows.map(r => r.mean))), rows.length ? Math.min(rows[1].mean * 1.3, 8 * Math.max(best, 0.02)) : 0.6));
      const S = frameErr('err', g ? (shuf.length ? `Shuffle ${shuf.length}: degree ${cur.best} wins` : 'Cross-validated error') : st.one ? 'Loss of one fold: a single split' : nf === folds.length ? `Mean loss of ${nf} folds ± 1 standard error` : `Mean loss of ${nf} of ${folds.length} folds`, top, 36), { ctx, C, X, Y, b, cw } = S, sel = insp.active();
      ctx.save(); ctx.beginPath(); ctx.rect(b.l, b.t - 14, b.r - b.l, b.b - b.t + 15); ctx.clip();
      if (!g) { ctx.fillStyle = PG.rgba(C.slate, 0.14); ctx.fillRect(X(st.deg) - cw / 2, b.t - 14, cw, b.b - b.t + 14); }
      gh.forEach(m => line(ctx, m.map((v, d) => [X(d), Y(v)]), PG.rgba(C.slate, 0.4), 1));
      if (rows.length) {
        if (!g) { line(ctx, TE.map((q, d) => [X(d), Y(q.train)]), C.teal, 1.7, [2, 3]); if (st.te) line(ctx, TE.map((q, d) => [X(d), Y(q.test)]), C.rose, 2, [8, 4]); }
        if (!g && nf > 1) line(ctx, [[b.l, Y(cur.line)], [b.r, Y(cur.line)]], C.gold, 1.6, [6, 3]);
        line(ctx, rows.map((r, d) => [X(d), Y(r.mean)]), C.blue, 2.4);
        if (!g && !st.one) losses.forEach((r, f) => { if (r[st.deg] <= top) { ctx.beginPath(); ctx.arc(X(st.deg) + (f % 2 ? 1 : -1) * cw * 0.22, Y(r[st.deg]), f === foldSel ? 4 : 2.6, 0, 7); ctx.fillStyle = f === foldSel ? C.rose : PG.rgba(C.ink2, 0.6); ctx.fill(); } });
        let upTo = -99;
        rows.forEach((r, d) => {
          if (r.mean > top) {   // off the scale: an arrow, with the value where there is room for it
            const s = '▲ ' + (r.mean < 10 ? F(r.mean, 1) : int(r.mean)), hw = measure(ctx, C, s, 11) / 2, xs = Math.max(b.l + hw, Math.min(b.r - hw, X(d)));
            if (xs - hw > upTo + 5) { PG.text(ctx, s, xs, b.t - 6, { C, size: 11, align: 'center', color: C.blue, halo: true }); upTo = xs + hw; } else if (X(d) - 5 > upTo + 5) { PG.text(ctx, '▲', X(d), b.t - 6, { C, size: 11, align: 'center', color: C.blue }); upTo = X(d) + 5; }
            return;
          }
          if (!g && isFinite(r.se)) { const y0 = Y(r.mean - r.se), y1 = Y(r.mean + r.se); line(ctx, [[X(d), y0], [X(d), y1]], C.blue, 1.5); line(ctx, [[X(d) - 4, y0], [X(d) + 4, y0]], C.blue, 1.5); line(ctx, [[X(d) - 4, y1], [X(d) + 4, y1]], C.blue, 1.5); }
          const on = sel && sel.kind === 'deg' && sel.d === d; PG.marker(ctx, X(d), Y(r.mean), on ? 5.6 : 4.2, 0, C.blue, on ? C.ink : C.surface, on ? 2.4 : 1.2);
        });
        if (g || nf > 1 || st.one) { ctx.beginPath(); ctx.arc(X(cur.best), Y(rows[cur.best].mean), 9, 0, 7); ctx.strokeStyle = C.green; ctx.lineWidth = 2.6; ctx.stroke(); }
        if (!g && nf > 1) { ctx.strokeStyle = C.gold; ctx.lineWidth = 2.6; ctx.strokeRect(X(cur.pick) - 11, Y(rows[cur.pick].mean) - 11, 22, 22); }
      } else if (wait()) tag(S, (b.l + b.r) / 2, (b.t + b.b) / 2); else PG.text(ctx, g ? 'The shuffles start with your guess.' : 'Press Run to score the first fold.', (b.l + b.r) / 2, (b.t + b.b) / 2, { C, size: 12, align: 'center', color: C.ink2 });
      ctx.restore();
      S.c.el.setAttribute('aria-label', rows.length ? `Cross-validated error against the degree. Lowest at degree ${cur.best}, ${F(rows[cur.best].mean, 3)}.${g ? '' : ` The one-standard-error rule picks degree ${cur.pick}. Arrow keys change the degree.`}` : 'No fold scored yet.');
    }
    function drawHeat() {
      const { c, ctx, w, h, C, b } = start('heat', [58, 12, 26, 28]), K = folds.length, sel = insp.active(), cw = (b.r - b.l) / 11, ch = (b.b - b.t) / (K + 1.25), all = losses.flat().filter(v => v > 0), lo = Math.log(Math.max(1e-4, Math.min(...all, 0.05))), hi = Math.log(Math.max(1, Math.min(3, Math.max(...all, 1))));
      title(ctx, C, w < 480 ? 'Loss of every fold; ● its best degree' : 'Loss of every fold (row) at every degree (column); ● marks each fold’s own best', 8, 13);
      const cell = (x, y, v, on, H) => { const u = Math.max(0, Math.min(1, (Math.log(Math.max(1e-6, v)) - lo) / (hi - lo))); ctx.fillStyle = PG.mix(C.surface, C.rose, 0.06 + 0.7 * u); ctx.fillRect(x + 0.5, y + 0.5, cw - 1, H - 1); if (on) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2.4; ctx.strokeRect(x + 1.5, y + 1.5, cw - 3, H - 3); } if (H >= 13 && cw >= 34) PG.text(ctx, v < 100 ? F(v, v < 10 ? 2 : 0) : '>99', x + cw / 2, y + H / 2 + 0.5, { C, size: 11, align: 'center', color: C.ink }); };
      for (let f = 0; f < K; f++) {
        const y = b.t + f * ch, r = losses[f];
        if (ch >= 13 || f === 0 || f === K - 1) tick(ctx, C, 'fold ' + (f + 1), b.l - 6, y + ch / 2 + (ch < 13 ? (f ? -2 : 3) : 0), 'right');
        if (!r) { ctx.strokeStyle = PG.rgba(C.line, 0.8); ctx.lineWidth = 1; ctx.strokeRect(b.l + 0.5, y + 1, b.r - b.l - 1, Math.max(1, ch - 2)); continue; }
        const m = r.indexOf(Math.min(...r));
        r.forEach((v, d) => { const x = b.l + d * cw; cell(x, y, v, (sel && sel.kind === 'loss' && sel.f === f && sel.d === d) || (d === st.deg && f === foldSel), ch); if (d === m) { ctx.beginPath(); ctx.arc(x + (ch >= 13 && cw >= 34 ? 7 : cw / 2), y + ch / 2, Math.min(3.4, ch / 2.6), 0, 7); ctx.fillStyle = C.green; ctx.fill(); } });
      }
      const my = b.b - ch, mh = ch; tick(ctx, C, 'mean', b.l - 6, my + mh / 2, 'right');
      if (nf) sumB.forEach((r, d) => cell(b.l + d * cw, my, r.mean, nf > 1 && d === one.best, mh)); line(ctx, [[b.l, my - ch * 0.12], [b.r, my - ch * 0.12]], C.ink2, 1.2);
      A.DEGS.forEach(d => tick(ctx, C, (cw > 52 ? 'degree ' : '') + d, b.l + (d + 0.5) * cw, b.b + 12)); tag({ ctx, C }, (b.l + b.r) / 2, (b.t + b.b) / 2);
      c.map = { at: p => { const d = Math.floor((p.x - b.l) / cw), f = Math.floor((p.y - b.t) / ch); if (d < 0 || d > A.MAXD) return null; if (p.y >= my && p.y <= b.b && nf) return { kind: 'deg', id: 'g' + d, d }; return f >= 0 && f < nf ? { kind: 'loss', id: f + '_' + d, f, d } : null; } };
      c.el.setAttribute('aria-label', `Table of the losses: ${nf} of ${K} folds scored, 11 degrees. Arrow keys move the selected cell.`);
    }
    const TERMS = C => [['bias2', C.rose, 'bias²'], ['variance', C.purple, 'variance'], ['noise', C.slate, 'noise σ²']];
    function legendB(ctx, C, x, y, w) { let lx = x; TERMS(C).forEach(([k, col, t], i) => { box(ctx, lx, y - 5, 11, 10, col, 0.35, i === 1, false, C); PG.text(ctx, t, lx + 16, y, { C, size: 11, color: C.ink2 }); lx += 26 + measure(ctx, C, t, 11); }); return lx; }
    function drawBV() {
      const s = A.DEGS.map(bvS), ok = BV.K > 1, top = niceTop(Math.max(0.05, ok ? Math.max(...s.map(q => q.total)) : 0.6)), S = frameErr('err', ok ? 'Error = bias² + variance + noise' : 'Two training sets are needed', top), { ctx, C, X, Y, b, cw } = S, sel = insp.active(), bw = cw * 0.66;
      ctx.fillStyle = PG.rgba(C.slate, 0.14); ctx.fillRect(X(st.deg) - cw / 2, b.t, cw, b.b - b.t); tag(S, (b.l + b.r) / 2, (b.t + b.b) / 2);
      if (ok) {
        const bst = bvBest();
        s.forEach((q, d) => { let v = 0; [['noise', C.slate], ['variance', C.purple], ['bias2', C.rose]].forEach(([k, col]) => { const y1 = Y(v), y0 = Y(v + q[k]); if (y1 - y0 > 0.3) box(ctx, X(d) - bw / 2, y0, bw, y1 - y0, col, 0.38, k === 'variance', false, C); v += q[k]; }); if ((sel && sel.kind === 'bvdeg' && sel.d === d) || d === st.deg) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.strokeRect(X(d) - bw / 2 - 1, Y(q.total) - 1, bw + 2, b.b - Y(q.total) + 1); } });
        line(ctx, s.map((q, d) => [X(d), Y(q.total)]), C.ink, 1.8);
        const y = Y(s[bst].total); ctx.beginPath(); ctx.moveTo(X(bst), y - 5); ctx.lineTo(X(bst) - 6, y - 15); ctx.lineTo(X(bst) + 6, y - 15); ctx.closePath(); ctx.fillStyle = C.green; ctx.fill(); { const lf = bst > 7; PG.text(ctx, 'lowest', X(bst) + (lf ? -10 : 10), y - 13, { C, size: 11, align: lf ? 'right' : 'left', color: C.ink2, halo: true }); }
      }
      if (withCmp() && ok) curS().variants.forEach((v, i) => { const d = A.full(A.scenarioSet(curS(), i)).g; vBadge(ctx, i, X(d), Y(s[d].total) - (d === bvBest() ? 28 : 14), C); });
      legendB(ctx, C, b.l, 30);
      S.c.el.setAttribute('aria-label', ok ? `Stacked bars for each degree. Degree ${st.deg}: bias squared ${F(s[st.deg].bias2, 3)}, variance ${F(s[st.deg].variance, 3)}, noise ${F(s[st.deg].noise, 3)}, total ${F(s[st.deg].total, 3)}. Arrow keys change the degree.` : 'One training set so far.');
    }
    function drawAlong() {
      const { c, ctx, w, h, C, b } = start('along', [44, 14, 46, 26]), z = bvX(st.deg), ok = BV.K > 1, X = v => b.l + (b.r - b.l) * v, tot = z.map(q => q.total).filter(isFinite).sort((p, q) => p - q), med = tot[Math.floor(tot.length / 2)] || 0.1, top = niceTop(Math.max(0.05, Math.min(tot[tot.length - 1] || 0.1, 8 * med))), Y = v => b.b - (b.b - b.t) * Math.min(1, v / top), q = z[st.x];
      axes(ctx, C, b); [0, 0.5, 1].forEach(f => tick(ctx, C, F(top * f, 2), b.l - 5, Y(top * f), 'right')); [0, 0.2, 0.4, 0.6, 0.8, 1].forEach(v => tick(ctx, C, String(v), X(v), b.b + 12, v === 1 ? 'right' : 'center')); tick(ctx, C, 'x →', X(0.9), b.b + 12);
      title(ctx, C, `Degree ${st.deg}: the same three terms at each x`, 8, 13); const lx = legendB(ctx, C, b.l, 32);
      if (ok) {
        const base = z.map(() => 0);
        [['noise', C.slate, 0], ['variance', C.purple, 1], ['bias2', C.rose, 0]].forEach(([k, col, hat]) => {
          const lo = base.slice(); z.forEach((p, j) => (base[j] += p[k]));
          ctx.save(); ctx.beginPath(); z.forEach((p, j) => (j ? ctx.lineTo(X(p.x), Y(base[j])) : ctx.moveTo(X(p.x), Y(base[j])))); for (let j = z.length - 1; j >= 0; j--) ctx.lineTo(X(z[j].x), Y(lo[j])); ctx.closePath(); ctx.fillStyle = PG.rgba(col, 0.36); ctx.fill(); if (hat) { ctx.clip(); hatch(ctx, b.l, b.t, b.r, b.b, PG.rgba(col, 0.5)); } ctx.restore();
          line(ctx, z.map((p, j) => [X(p.x), Y(base[j])]), col, 1.8);
        });
        line(ctx, [[X(q.x), b.t], [X(q.x), b.b]], C.ink, 2); PG.marker(ctx, X(q.x), Y(q.total), 5, 0, C.ink, C.surface, 1.4);
        const s = `x = ${F(q.x, 2)}: ${F(q.bias2, 3)} + ${F(q.variance, 3)} + ${F(q.noise, 3)} = ${F(q.total, 3)}`; if (w - lx > measure(ctx, C, s, 11.5, true) + 16) PG.text(ctx, s, b.r, 32, { C, size: 11.5, bold: true, align: 'right' });
      } else if (wait()) tag({ ctx, C }, (b.l + b.r) / 2, (b.t + b.b) / 2); else PG.text(ctx, 'One training set has no spread yet: press Step.', (b.l + b.r) / 2, (b.t + b.b) / 2, { C, size: 12, align: 'center', color: C.ink2 });
      c.map = { X }; c.el.setAttribute('aria-label', `Bias squared, variance and noise at each x for degree ${st.deg}. At x = ${F(q.x, 2)}: ${F(q.bias2, 3)}, ${F(q.variance, 3)}, ${F(q.noise, 3)}. Arrow keys move x.`);
    }
    function drawPicks() {
      const cnt = A.DEGS.map(d => shuf.filter(q => q.best === d).length), S = start('picks', [34, 12, 30, 38]), { ctx, C, b } = S, cw = (b.r - b.l) / 11, top = 20, Y = v => b.b - (b.b - b.t) * v / top;
      title(ctx, C, 'How often each degree won', 8, 13); axes(ctx, C, b); [0, 5, 10, 15, 20].forEach(v => { line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], PG.rgba(C.line, 0.55), 1); tick(ctx, C, String(v), b.l - 5, Y(v), 'right'); });
      A.DEGS.forEach(d => { const x = b.l + d * cw; tick(ctx, C, String(d), x + cw / 2, b.b + 11); if (cnt[d]) { box(ctx, x + cw * 0.15, Y(cnt[d]), cw * 0.7, b.b - Y(cnt[d]), C.green, 0.4, false, false, C); PG.text(ctx, String(cnt[d]), x + cw / 2, Y(cnt[d]) - 8, { C, size: 11.5, bold: true, align: 'center' }); } });
      tick(ctx, C, 'polynomial degree →', b.r, b.b + 26, 'right'); S.c.el.setAttribute('aria-label', 'Wins per degree: ' + A.DEGS.filter(d => cnt[d]).map(d => `degree ${d}, ${cnt[d]}`).join('; '));
    }

    /* ---------- Part C: drawing ---------- */
    const NX = 48, NY = 37, off = document.createElement('canvas');
    function drawNet(m) {
      if (!DC) return;
      { const C0 = PG.col(); PG.key(cv['s' + m]).set([0, 1].map(k => ({ s: k, fill: k ? C0.teal : C0.orange, stroke: C0.surface, lw: 1.2, t: `training point, class ${k}` }))); }
      const { c, ctx, w, h, C } = start('s' + m, [0, 0, 0, 0]), R = net(m), top = 28, bx = A.BOX, X = x => w * (x - bx.x0) / (bx.x1 - bx.x0), Y = y => top + (h - top) * (bx.y1 - y) / (bx.y1 - bx.y0), sel = insp.active();
      if (!wait()) {   // before the first run: only the points
      const P = surf[m] || (surf[m] = A.surface(R.net, NX, NY)), c0 = PG.rgb(C.orange), c1 = PG.rgb(C.teal), bg = PG.rgb(C.surface);
      off.width = NX; off.height = NY; const oc = off.getContext('2d'), im = oc.createImageData(NX, NY);
      for (let i = 0; i < NX * NY; i++) { const p = P[i], q = p >= 0.5 ? c1 : c0, a = 0.06 + 0.32 * Math.abs(2 * p - 1); for (let k = 0; k < 3; k++) im.data[4 * i + k] = bg[k] + (q[k] - bg[k]) * a; im.data[4 * i + 3] = 255; }
      oc.putImageData(im, 0, 0); ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, 0, top, w, h - top); ctx.restore();
      const f = (x, y) => { const u = Math.max(0, Math.min(NX - 1.001, (x - bx.x0) / (bx.x1 - bx.x0) * NX - 0.5)), v = Math.max(0, Math.min(NY - 1.001, (bx.y1 - y) / (bx.y1 - bx.y0) * NY - 0.5)), i = u | 0, j = v | 0, a = u - i, e = v - j; return (P[j * NX + i] * (1 - a) + P[j * NX + i + 1] * a) * (1 - e) + (P[(j + 1) * NX + i] * (1 - a) + P[(j + 1) * NX + i + 1] * a) * e; };
      ctx.save(); ctx.beginPath(); ctx.rect(0, top, w, h - top); ctx.clip(); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2;
      PG.contour(ctx, { w, h, ix: px => bx.x0 + px / w * (bx.x1 - bx.x0), iy: py => bx.y1 - (py - top) / (h - top) * (bx.y1 - bx.y0) }, f, 0.5, { step: 7 }); ctx.restore();
      }
      ctx.save(); ctx.beginPath(); ctx.rect(0, top, w, h - top); ctx.clip();
      const D = DC.train, pts = []; for (let i = 0; i < D.n; i++) { const x = X(D.X[2 * i]), y = Y(D.X[2 * i + 1]), k = D.y[i], on = sel && sel.kind === 'np' && sel.i === i; pts.push([x, y]); PG.marker(ctx, x, y, on ? 6.5 : 4.2, k, k ? C.teal : C.orange, on ? C.ink : C.surface, on ? 2.6 : 1.2); }
      if (sel && sel.kind === 'pl') { const x = X(sel.x), y = Y(sel.y); line(ctx, [[x - 8, y], [x + 8, y]], C.ink, 2); line(ctx, [[x, y - 8], [x, y + 8]], C.ink, 2); }
      ctx.restore();
      const t = testOf(m); PG.abBadge(ctx, m, 6, 14, m === 'A' ? C.blue : C.purple, m === 'A' ? 'plain' : 'regularized', { C, size: 12, r: 9 }); tag({ ctx, C }, w / 2, top + (h - top) / 2); PG.text(ctx, wait() ? 'test loss –' : `test loss ${F(t.loss, 2)} · ${pct(t.acc, 1)}`, w - 8, 14, { C, size: 11.5, align: 'right', color: C.ink2 });
      c.map = { pts, inv: p => (p.y < top ? null : [bx.x0 + p.x / w * (bx.x1 - bx.x0), bx.y1 - (p.y - top) / (h - top) * (bx.y1 - bx.y0)]) };
      c.el.setAttribute('aria-label', wait() ? `Network ${m}: ${D.n} training points, not trained yet.` : `Network ${m} after ${R.it} steps: decision regions with ${D.n} training points. Test loss ${F(t.loss, 3)}, test accuracy ${pct(t.acc)}. Arrow keys step through the training points.`);
    }
    function drawLoss() {
      if (!NA) return;
      const { c, ctx, w, h, C, b } = start('loss', [38, 14, 32, 28]), g = st.mx === 'guess', ser = g ? [['A', NA, C.blue]] : [['A', NA, C.blue], ['B', NB, C.purple]], sel = insp.active();
      const top = niceTop(Math.max(0.7, Math.min(4, Math.max(...ser.map(s => Math.max(...s[1].va)))))), X = v => b.l + (b.r - b.l) * v / A.MAXIT, Y = v => b.b - (b.b - b.t) * Math.min(1.02, v / top);
      axes(ctx, C, b); for (let i = 0; i <= 4; i++) { const v = top * i / 4; line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], PG.rgba(C.line, 0.55), 1); tick(ctx, C, F(v, top <= 1 ? 2 : 1), b.l - 5, Y(v), 'right'); } (w > 480 ? [0, 300, 600, 900, 1200, 1500] : [0, 500, 1000, 1500]).forEach(v => tick(ctx, C, int(v), X(v), b.b + 12, v === 1500 ? 'right' : 'center'));
      tick(ctx, C, 'step →', X(w > 480 ? 1350 : 750) - (w > 480 && w < 560 ? 7 : 0), b.b + 12);
      ctx.save(); ctx.beginPath(); ctx.rect(b.l, b.t - 8, b.r - b.l + 8, b.b - b.t + 10); ctx.clip();
      ser.forEach(([m, R, col]) => { line(ctx, R.its.map((v, i) => [X(v), Y(R.tr[i])]), col, 1.6, [3, 3]); line(ctx, R.its.map((v, i) => [X(v), Y(R.va[i])]), col, 2.4, []); });
      ctx.restore();
      if (withCmp() && !fresh()) verNets.forEach((q, i) => { if (!q || !q.R.done || i === st.sv) return; const R = q.R, col = C[PG.SCN_COL[i]]; line(ctx, R.its.map((v, j) => [X(v), Y(R.va[j])]), PG.rgba(col, 0.75), 1.5); const n = R.its.length - 1; vBadge(ctx, i, Math.min(b.r - 9, X(R.its[n]) + 8), Y(R.va[n]), C); });
      if (wait()) tag({ ctx, C }, (b.l + b.r) / 2, (b.t + b.b) / 2); else ser.forEach(([m, R, col]) => {
        const x = X(R.bestIt), y = Y(R.best); if (R.stopped) { line(ctx, [[X(R.it), b.t], [X(R.it), b.b]], col, 1.4, [5, 4]); PG.text(ctx, `B stops at step ${R.it}, goes back to ${R.bestIt}`, X(R.it) + 6, b.t + 6, { C, size: 11, color: C.ink, halo: true }); }
        const on = sel && sel.kind === 'stop' && sel.m === m; PG.marker(ctx, x, y, on ? 7 : 5.5, m === 'A' ? 0 : 1, C.surface, on ? C.ink : col, 2.4);
      });
      if (sel && sel.kind === 'it') { const x = X(NA.its[Math.min(sel.i, NA.its.length - 1)]); line(ctx, [[x, b.t], [x, b.b]], C.ink2, 1.2, [3, 3]); }
      let lx = 8; if (!g) { PG.abBadge(ctx, 'A', lx, 14, C.blue, '', { C, r: 9 }); PG.abBadge(ctx, 'B', lx + 21, 14, C.purple, '', { C, r: 9 }); lx = 55; }
      [['validation loss', [], 2.4], ['training loss', [3, 3], 1.8]].forEach(([t, d, lw]) => { line(ctx, [[lx, 14], [lx + 18, 14]], C.ink, lw, d); PG.text(ctx, t, lx + 23, 14, { C, size: 11.5, color: C.ink2 }); lx += 34 + measure(ctx, C, t, 11.5); });
      const s = '○ □ lowest validation loss'; if (w - lx > measure(ctx, C, s, 11.5) + 10) PG.text(ctx, g ? '○ lowest validation loss' : s, lx, 14, { C, size: 11.5, color: C.ink2 });
      c.map = { X, Y, b, ser: ser.map(q => [q[0], X(q[1].bestIt), Y(q[1].best)]) };
      c.el.setAttribute('aria-label', wait() ? 'Loss against the training step: not trained yet.' : `Loss against the training step. A: lowest validation loss ${F(NA.best, 3)} at step ${NA.bestIt}, ${F(NA.va[NA.va.length - 1], 3)} at step ${NA.it}.${g ? '' : ` B: lowest ${F(NB.best, 3)} at step ${NB.bestIt}${NB.stopped ? `, stopped at step ${NB.it}` : ''}.`} Arrow keys step through the checks.`);
    }

    /* ---------- picking ---------- */
    const nearest = (pts, p, r) => { let bi = -1, bd = r; pts.forEach((q, i) => { const d = Math.hypot(q[0] - p.x, q[1] - p.y); if (d < bd) { bd = d; bi = i; } }); return bi; };
    const noPick = () => wait() && (st.part === 'C' || st.w === 'bv');   // nothing to read yet
    function pick(key, p) {
      const m = cv[key] && cv[key].map; if (!m || noPick() || (st.mx === 'guess' && key !== 'sA' && key !== 'loss')) return null;
      if (key === 'hist') {
        if (Math.hypot(p.x - m.xm, p.y - m.ym + 8) < 13) return { kind: 'min', id: 'min' };
        if (isFinite(m.xr) && Math.hypot(p.x - m.xr, p.y - m.yr) < 12) return { kind: 'rule', id: 'rule' };
        if (Math.abs(p.x - m.X(thrX())) < 7) return { kind: 'thr', id: 'thr' };
        if (p.x < m.b.l || p.x > m.b.r) return null;
        if (p.y < m.mid) { const i = Math.min(nb - 1, Math.floor((p.x - m.b.l) / m.bw)); return { kind: 'bin', id: 'b' + i, i }; }
        return { kind: 'cost', id: 'cost' };
      }
      if (key === 'cm') { const r = m.rects.find(q => p.x >= q.x && p.x <= q.x + q.w && p.y >= q.y && p.y <= q.y + q.h); return r ? { kind: 'cell', id: r.id } : null; }
      if (key === 'curve') { const i = nearest(m.marks.map(q => [q.x, q.y]), p, 16); if (i >= 0) { const q = m.marks[i]; return { kind: 'pt', id: q.m + q.k, m: q.m, k: q.k }; } return { kind: 'area', id: st.c }; }
      if (key === 'data') { if (st.w === 'cv') { const i = nearest(m.pts, p, 12); return i >= 0 ? { kind: 'dpt', id: 'd' + i, i } : null; } return bxSel(Math.round((p.x - m.X(0)) / (m.X(1) - m.X(0)) * A.G - 0.5)); }
      if (key === 'along') return bxSel(Math.round((p.x - m.X(0)) / (m.X(1) - m.X(0)) * A.G - 0.5));
      if (key === 'err') { const d = m.at(p.x); return d == null ? null : st.w === 'cv' ? { kind: 'deg', id: 'g' + d, d } : { kind: 'bvdeg', id: 'v' + d, d }; }
      if (key === 'heat') return m.at(p);
      if (key === 'sA' || key === 'sB') { const i = nearest(m.pts, p, 10); if (i >= 0) return { kind: 'np', id: key + i, i, m: key[1] }; const q = m.inv(p); return q ? { kind: 'pl', id: q.map(v => v.toFixed(2)).join(), x: q[0], y: q[1] } : null; }
      if (key === 'loss') { const s = m.ser.find(q => Math.hypot(q[1] - p.x, q[2] - p.y) < 11); if (s) return { kind: 'stop', id: s[0], m: s[0] }; if (p.x < m.b.l) return null; const i = Math.max(0, Math.min(NA.its.length - 1, Math.round((p.x - m.b.l) / (m.b.r - m.b.l) * A.MAXIT / A.EVERY))); return { kind: 'it', id: 'i' + i, i }; }
      return null;
    }

    /* ---------- Inspector ---------- */
    const card = (kicker, title, color, bodyT, tex, rows, foot, steps) => ({ kicker, title, color: C0(color), body: bodyT, tex, rows, foot, steps });
    const insp = PG.inspector(L.insp, { explain, idle, onPin: () => drawAll() });   // calls idle() at once, so card comes first
    function idle() {
      if (st.mx === 'guess') return card('Guess first', 'Pick an answer, then watch', 'blue', 'Say what you expect before the lab runs. A wrong guess that surprises you teaches more than a right one you never tested.', null, null, 'Your score counts for this visit only.');
      if (st.part === 'A') {
        if (!cA) return null;
        const q = nowA(), w = words();
        return card('Part A · threshold', 'One number turns scores into decisions', 'orange', `The model gives each case a score. At or above the threshold t it raises an <b>alarm</b>; below, the case <b>passes</b>. Moving t left catches more ${w.pos} ${w.case} (higher recall) and flags more ${w.neg} ones. Hatched bars are the mistakes. How much an alarm is worth also depends on the <b>prevalence</b> π, the share of ${w.pos} ${w.case} where the model is used.`,
          ['\\text{precision} = \\frac{\\pi\\,\\mathrm{TPR}}{\\pi\\,\\mathrm{TPR} + (1-\\pi)\\,\\mathrm{FPR}}' + (isFinite(q.o.prec) ? ` = ${T(q.o.prec, 3)}` : '')],
          [['true positive rate (TPR), recall', F(q.r.tpr, 3)], ['false positive rate (FPR)', F(q.r.fpr, 3)], ['prevalence π', piTxt(st.pi)], ['F1 score', F(q.o.f1, 3)]], 'Drag the line, or click a bar, a cell, a curve or the cost strip. Esc clears a pinned card.');
      }
      if (st.part === 'B') {
        if (!DB) return null;
        if (st.w === 'cv') return card('Part B · cross-validation', 'Hold out each fold once', 'blue', `The ${DB.n} points are shuffled into k = ${folds.length} folds. Each fold is held out once: the polynomial is fitted to the other folds and its mean squared error is measured on the held-out one. The average of the k losses estimates the error on new data, without a separate test set.`,
          ['\\mathrm{CV}(d) = \\frac1k \\sum_{f=1}^{k} L_f(d), \\qquad \\mathrm{SE} = \\frac{s}{\\sqrt k}'], nf > 1 ? [['lowest mean', `degree ${one.best}: ${F(sumB[one.best].mean, 4)}`], ['its standard error (SE)', F(one.se, 4)], ['one-standard-error rule', `degree ${one.pick}`]] : null, 'Click a degree, a cell of the loss table, or a point.');
        return card('Part B · bias and variance', 'Why the error curve has a U shape', 'rose', `Imagine collecting the training set again and again. A simple model gives nearly the same wrong curve each time: high <b>bias</b>, low <b>variance</b>. A flexible one is right on average but scatters: low bias, high variance. The noise σ² stays, whatever you fit. You can see all three here only because the lab made the data and knows the true curve.`,
          ['\\mathbb{E}\\bigl[(y - \\hat f(x))^2\\bigr] = \\underbrace{(\\bar f(x) - f(x))^2}_{\\text{bias}^2} + \\underbrace{\\operatorname{Var}\\hat f(x)}_{\\text{variance}} + \\sigma^2'], [['training sets so far', BV.K], ['lowest total', BV.K > 1 ? 'degree ' + bvBest() : '–']], 'Click a bar for its degree, or any x for the terms there.');
      }
      if (!NA) return null;
      return card('Part C · a small network', 'Low training loss is not the goal', 'purple', `Both networks have two hidden layers of ${A.H} ReLU (rectified linear) units and start from the same weights on the same ${st.nt} noisy points. A trains freely. B uses what you switch on: <b>dropout</b>, <b>weight decay</b>, <b>early stopping</b>. Watch A’s validation loss turn upward while its training loss still falls: that is overfitting.`,
        null, [['weights and biases', 2 * A.H + A.H + A.H * A.H + A.H + A.H + 1], ['training points', st.nt], ['A: validation loss, lowest → now', wait() ? 'not trained yet' : `${F(NA.best, 3)} → ${F(lastV(NA), 3)}`], ['B: validation loss, lowest → now', wait() ? 'not trained yet' : `${F(NB.best, 3)} → ${F(lastV(NB), 3)}`]], 'Click a training point, a place on the plane, a step on the curves, or a ○ □ marker.');
    }
    function explain(s) { if (s.kind === 'box') return boxCard(s.id); if (noPick()) return idle(); return (st.part === 'A' ? explainA : st.part === 'B' ? explainB : explainC)(s) || idle(); }
    function explainA(s) {
      if (!cA) return null;
      const q = nowA(), { r, o, c } = q, w = words(), pi = T(st.pi, 3), mName = own() ? 'Your score' : `Model ${st.m}`;
      if (s.kind === 'thr') return card(mName, `Threshold t = ${thrTxt()}`, 'slate', `Every case with a score of at least t raises an alarm: ${r.tp} of the ${c.P} ${w.pos} and ${r.fp} of the ${c.N} ${w.neg} held-out ${w.case}. These two rates come from the histograms alone; the prevalence does not enter.`,
        [`\\mathrm{TPR} = \\frac{${r.tp}}{${c.P}} = ${T(r.tpr, 3)}, \\qquad \\mathrm{FPR} = \\frac{${r.fp}}{${c.N}} = ${T(r.fpr, 3)}`], [['precision', isFinite(o.prec) ? F(o.prec, 3) : '– (no alarms)'], ['F1', F(o.f1, 3)], ['expected cost per 10,000', per10k(o.cost)]], 'Arrow keys move the threshold when the plot has the focus.');
      if (s.kind === 'bin') { const H = binsA(st.m), a = dom.lo + s.i * (dom.hi - dom.lo) / nb, e = a + (dom.hi - dom.lo) / nb; return card(`${mName} · scores ${F(a, 2)} to ${F(e, 2)}`, `${H.pos[s.i]} ${w.pos}, ${H.neg[s.i]} ${w.neg}`, 'orange', `Each histogram adds up to 100% of its own class, so its shape does not depend on the prevalence. ${a >= thr ? `This bin is on the alarm side: its ${w.neg} ${w.case} are false alarms.` : e <= thr ? `This bin is on the pass side: its ${w.pos} ${w.case} are misses.` : 'The threshold cuts through this bin.'} A place where both classes have bars cannot be decided without mistakes.`, null, [[`share of the ${w.pos}`, pct(H.fp[s.i])], [`share of the ${w.neg}`, pct(H.fn[s.i])]]); }
      if (s.kind === 'cell') {
        const D = { tp: ['Caught: true positives (TP)', `${w.P} and flagged.`, `\\pi\\,\\mathrm{TPR} = ${pi}\\cdot ${T(r.tpr, 3)} = ${T(o.tp, 4)}`, 'orange'], fn: ['Missed: false negatives (FN)', `${w.P}, but the score was below t. Each one costs ${st.cfn}.`, `\\pi\\,(1-\\mathrm{TPR}) = ${pi}\\cdot ${T(1 - r.tpr, 3)} = ${T(o.fn, 4)}`, 'orange'],
          fp: ['False alarms: false positives (FP)', `${w.N}, but flagged. Each one costs ${st.cfp}. When the prevalence is low there are so many ${w.neg} ${w.case} that even a small false positive rate fills the alarm list.`, `(1-\\pi)\\,\\mathrm{FPR} = ${T(1 - st.pi, 3)}\\cdot ${T(r.fpr, 3)} = ${T(o.fp, 4)}`, 'teal'], tn: ['Cleared: true negatives (TN)', `${w.N} and passed. This cell usually dominates the accuracy, ${pct(o.acc)} here, which is why accuracy says little about a rare class.`, `(1-\\pi)(1-\\mathrm{FPR}) = ${T(1 - st.pi, 3)}\\cdot ${T(1 - r.fpr, 3)} = ${T(o.tn, 4)}`, 'teal'],
          rec: ['Recall: how many are caught', `The share of the ${w.pos} ${w.case} that raise an alarm. It is the true positive rate, and it does not depend on the prevalence.`, `\\text{recall} = \\frac{\\mathrm{TP}}{\\mathrm{TP}+\\mathrm{FN}} = ${T(o.rec, 3)}`, 'orange'],
          acc: ['Accuracy: how many are decided right', `The share of all ${w.case} in one of the two right cells. When the ${w.pos} class is rare, a model that never raises an alarm is right for ${pct(1 - st.pi, st.pi < 0.01 ? 1 : 0)} of them and finds nothing.`, `\\mathrm{TP}+\\mathrm{TN} = ${T(o.tp, 4)}+${T(o.tn, 4)} = ${T(o.acc, 4)}`, 'slate'],
          prec: ['Precision: how many alarms are real', isFinite(o.prec) ? 'The share of the alarms that are real. It mixes the two rates with the prevalence, so it changes when you use the same model somewhere else.' : 'No case raises an alarm, so precision would be 0/0. It is undefined, and the lab shows a dash.', `\\frac{\\pi\\,\\mathrm{TPR}}{\\pi\\,\\mathrm{TPR}+(1-\\pi)\\,\\mathrm{FPR}} = \\frac{${T(o.tp, 4)}}{${T(o.tp, 4)} + ${T(o.fp, 4)}}${isFinite(o.prec) ? ` = ${T(o.prec, 3)}` : ''}`, 'orange'] }[s.id];
        return card('Confusion matrix', D[0], D[3], D[1], D[2], [[`counted on the held-out ${w.case}`, { tp: `${r.tp} of ${c.P}`, fn: `${r.fn} of ${c.P}`, fp: `${r.fp} of ${c.N}`, tn: `${r.tn} of ${c.N}`, rec: `${r.tp} of ${c.P}`, prec: `${r.tp} of ${r.tp + r.fp}`, acc: `${r.tp + r.tn} of ${c.P + c.N}` }[s.id]], ['expected at π = ' + piTxt(st.pi), o[s.id] == null || s.id === 'rec' || s.id === 'prec' || s.id === 'acc' ? pct(o[s.id]) : per10k(o[s.id]) + ' per 10,000'], ['F1 = 2TP/(2TP + FP + FN)', F(o.f1, 3)]], 'The expected numbers keep both histograms fixed and change only how common each class is.');
      }
      if (s.kind === 'pt') {
        const cu = curveOf(s.m), k = Math.min(s.k, cu.t.length - 1), tpr = cu.tp[k] / cu.P, fpr = cu.fp[k] / cu.N, z = A.outcome(tpr, fpr, st.pi, st.cfn, st.cfp), dP = k ? cu.tp[k] - cu.tp[k - 1] : 0, dN = k ? cu.fp[k] - cu.fp[k - 1] : 0;
        return card(own() ? 'One threshold' : `Model ${s.m} · one threshold`, k ? `Score at least ${F(cu.t[k], dT())}` : 'No alarms', s.m === 'A' ? 'blue' : 'purple', k ? `Lowering t to this score adds ${dP} ${w.pos} and ${dN} ${w.neg} ${w.case} to the alarms${dP + dN > 1 ? ' at once: they are tied, so no threshold can separate them and the ROC curve gets one straight piece' : ''}. ${st.c === 'roc' ? 'A caught case moves the ROC point up, a false alarm moves it right.' : 'A caught case raises recall; a false alarm lowers precision.'}` : 'The curve starts here: the threshold is above every score.', st.c === 'roc' ? [`(\\mathrm{FPR}, \\mathrm{TPR}) = \\left(\\tfrac{${cu.fp[k]}}{${cu.N}}, \\tfrac{${cu.tp[k]}}{${cu.P}}\\right) = (${T(fpr, 3)}, ${T(tpr, 3)})`] : [`(\\text{recall}, \\text{precision}) = (${T(tpr, 3)}, ${isFinite(z.prec) ? T(z.prec, 3) : '\\text{undefined}'})`], [['precision at π = ' + piTxt(st.pi), isFinite(z.prec) ? F(z.prec, 3) : '–'], ['F1', F(z.f1, 3)], ['expected cost per 10,000', per10k(z.cost)]], own() ? 'Arrow keys move from score to score.' : 'The same t is a different operating point on each model: compare the curves, not two points at one t.');
      }
      if (s.kind === 'area') {
        const row = (f, n) => (own() ? [[n, F(f(cA), 4)]] : [['A: ' + n, F(f(cA), 4)], ['B: ' + n, F(f(cB), 4)]]);
        return st.c === 'roc' ? card('ROC curve', 'Receiver operating characteristic', 'blue', `Every threshold gives one point. The area under the curve (AUC) is the chance that a random ${w.pos} case scores higher than a random ${w.neg} one, counting ties as one half. The dashed diagonal is a score that knows nothing: AUC 0.5. The curve does not move when the prevalence changes.`, ['\\mathrm{AUC} = \\Pr(s_+ > s_-) + \\tfrac12 \\Pr(s_+ = s_-)'], row(A.auc, 'AUC'))
          : card('Precision-recall curve', 'What the alarms are worth', 'purple', `Precision against recall at every threshold. The dashed line at π = ${piTxt(st.pi)} is the precision of random alarms, so the same model looks worse when the ${w.pos} class is rarer. Average precision (AP) adds up steps, not slanted pieces: straight lines between these points would promise precision that no threshold reaches.`, ['\\mathrm{AP} = \\sum_n (R_n - R_{n-1})\\,P_n'], row(cu => A.ap(cu, st.pi), 'AP').concat([['no skill', F(st.pi, 3)]]));
      }
      const K = costA(st.m), rl = A.ruleT(st.cfn, st.cfp), pi0 = own() ? cA.P / cA.n : 0.5, sh = A.shiftT(st.cfn, st.cfp, st.pi, pi0), at = t => { const z = A.rates(c, t); return A.outcome(z.tpr, z.fpr, st.pi, st.cfn, st.cfp).cost; };
      if (s.kind === 'min') return card('Expected cost', isFinite(K.t) ? `Cheapest threshold: ${F(K.t, dT())}` : 'Cheapest: no alarms at all', 'green', `The lab tries every distinct score as the threshold and keeps the lowest expected cost; if several tie, the one with the fewest alarms. This is the minimum on these ${c.n} held-out ${w.case}, so it carries their luck. In practice choose the threshold on validation data and report its cost on other data.`, `\\text{cost} = C_{FN}\\,\\pi\\,\\mathrm{FNR} + C_{FP}\\,(1-\\pi)\\,\\mathrm{FPR}`, [['cost per 10,000 here', per10k(K.min)], ['at your threshold', per10k(o.cost)], ['with no alarms', per10k(K.v[0])], ['with all alarms', per10k(K.v[K.v.length - 1])]]);
      if (s.kind === 'rule') return card('A rule with conditions', `C_FP / (C_FP + C_FN) = ${F(rl, 3)}`.replace('C_FP / (C_FP + C_FN)', 'C<sub>FP</sub> / (C<sub>FP</sub> + C<sub>FN</sub>)'), 'gold', `This threshold gives the lowest expected cost only when the score is a <b>calibrated probability at the prevalence where you use it</b>. ${own() ? 'Whether your score is calibrated is not known here.' : `These models were trained with half the parts defective, so their scores are about right at 50%, not at ${piTxt(st.pi)}.`} If a score is calibrated at ${piTxt(pi0)}, the prevalence shift moves the rule to ${F(sh, 3)}. Compare both with the empirical minimum ▼.`,
        ['t = \\frac{C_{FP}}{C_{FP}+C_{FN}}', '\\frac{t\'}{1-t\'} = \\frac{C_{FP}}{C_{FN}}\\cdot\\frac{1-\\pi}{\\pi}\\cdot\\frac{\\pi_0}{1-\\pi_0}'], [['cost at the plain rule', per10k(at(rl))], ['cost at the shifted rule', per10k(at(sh))], ['lowest cost (▼)', `${per10k(K.min)} at ${isFinite(K.t) ? F(K.t, dT()) : 'no alarms'}`]], 'π₀ is the prevalence at which the score is calibrated.');
      return card('Expected cost', `${per10k(o.cost)} per 10,000 ${w.case} at t = ${thrTxt()}`, 'rose', `A miss costs ${st.cfn} and a false alarm costs ${st.cfp}, in any unit you like. The curve is a staircase because the cost changes only when the threshold passes a score.`, [`${st.cfn}\\cdot ${pi}\\cdot ${T(1 - r.tpr, 3)} + ${st.cfp}\\cdot ${T(1 - st.pi, 3)}\\cdot ${T(r.fpr, 3)} = ${T(o.cost, 4)}`], [['from misses', per10k(st.cfn * o.fn)], ['from false alarms', per10k(st.cfp * o.fp)], ['lowest possible here', per10k(K.min)]], '▼ is the lowest cost on these cases. ◇ is a rule that needs calibrated probabilities.');
    }
    function explainB(s) {
      if (!DB) return null;
      if (s.kind === 'dpt') { const i = s.i, f = folds.findIndex(q => q.includes(i)), sc = f < nf, yh = sc ? C9.polyEval(fitsB[f][st.deg].c, DB.x[i]) : NaN; return card(`Point ${i + 1} of ${DB.n}`, `Held out in fold ${f + 1}`, 'gold', `Every point is held out exactly once and helps to train the other ${folds.length - 1} fit${folds.length === 2 ? '' : 's'}. The error counted for it comes from the fit that never saw it.`, sc ? `(y - \\hat y)^2 = (${T(DB.y[i], 3)} - ${yh < 0 ? `(${T(yh, 3)})` : T(yh, 3)})^2 = ${T((DB.y[i] - yh) ** 2, 4)}` : null, [['x', F(DB.x[i], 3)], ['y', F(DB.y[i], 3)], ['true curve sin(2πx)', F(C9.truth(DB.x[i]), 3)], [`degree-${st.deg} prediction, fold ${f + 1} out`, sc ? F(yh, 3) : 'fold not scored yet']]); }
      if (s.kind === 'loss') { const r = losses[s.f]; if (!r) return null; return card(`Fold ${s.f + 1} · degree ${s.d}`, `Loss ${F(r[s.d], 4)}`, 'rose', `A degree-${s.d} polynomial has ${s.d + 1} coefficient${s.d ? 's' : ''}. It was fitted to the ${DB.n - folds[s.f].length} points outside fold ${s.f + 1} and scored on the ${folds[s.f].length} inside. The left plot shows this fit; the red lines are its errors.`, `L_{${s.f + 1}}(${s.d}) = \\frac{1}{${folds[s.f].length}} \\sum_{i \\in \\text{fold } ${s.f + 1}} (y_i - \\hat y_i)^2 = ${T(r[s.d], 4)}`, [['this fold’s own best', 'degree ' + r.indexOf(Math.min(...r))], ['mean over the folds', F(sumB[s.d].mean, 4)]], 'Arrow keys move the selected cell.'); }
      if (s.kind === 'deg' && nf) {
        const r = sumB[s.d], ok = nf > 1;
        return card(`Cross-validation · degree ${s.d}`, `${F(r.mean, 4)} ± ${ok ? F(r.se, 4) : '–'}`, 'blue', `${ok ? (s.d === one.best ? 'This is the lowest mean loss.' : r.mean <= one.line ? 'Within one standard error of the best: the data barely tell them apart.' : 'More than one standard error above the best.') : ''} The <b>one-standard-error rule</b> takes the simplest degree under the line “best mean + its SE”. It is a rule of thumb: the folds share training points, so their losses are not independent and this SE is only rough.`,
          ok ? [`\\mathrm{SE} = \\frac{s}{\\sqrt{k}} = \\frac{${T(r.sd, 4)}}{\\sqrt{${r.n}}} = ${T(r.se, 4)}`, `\\text{line} = ${T(sumB[one.best].mean, 4)} + ${T(one.se, 4)} = ${T(one.line, 4)}`] : null, [['lowest mean', 'degree ' + one.best], ['one-standard-error rule', ok ? 'degree ' + one.pick : '–'], ['training error on all points', F(TE[s.d].train, 4)], ['true test error (made-up data)', F(TE[s.d].test, 4)]], 'The SE in the line is the one of the best degree, with s divided by k − 1.');
      }
      if (s.kind === 'bvdeg') { const q = bvS(s.d); return card(`Degree ${s.d} · ${BV.K} training sets`, BV.K > 1 ? (q.bias2 > q.variance ? 'Mostly bias: it cannot bend enough' : 'Mostly variance: it follows each sample') : 'Needs two training sets', 'purple', `Averages over ${A.G} values of x. More training points shrink the variance; they do not remove the bias of a model that is too simple. The noise σ² is the floor.`, BV.K > 1 ? `${T(q.bias2, 4)} + ${T(q.variance, 4)} + ${T(q.noise, 4)} = ${T(q.total, 4)}` : null, [['bias²', F(q.bias2, 4)], ['variance', F(q.variance, 4)], ['noise σ²', F(q.noise, 4)], ['share of variance in the avoidable part', BV.K > 1 && q.bias2 + q.variance > 0 ? pct(q.variance / (q.bias2 + q.variance)) : '–']], 'Same numbers as section 4.12’s decomposition for the same settings.'); }
      if (s.kind === 'bx') { const q = bvX(st.deg)[s.j]; return card(`Degree ${st.deg} at x = ${F(q.x, 2)}`, BV.K > 1 ? `Expected squared error ${F(q.total, 4)}` : 'Needs two training sets', 'rose', `The ${BV.K} fits give ${BV.K} predictions at this x. Their average misses the truth by ${F(Math.abs(q.avg - q.truth), 3)}; their spread is the variance. The average of only ${BV.K} fits still wobbles, so the lab subtracts variance/K from the squared gap${q.raw < 0 ? ' (here that falls below 0 and is shown as 0)' : ''}.`,
        BV.K > 1 ? [`\\text{bias}^2 \\approx (${T(q.avg, 3)} - ${q.truth < 0 ? `(${T(q.truth, 3)})` : T(q.truth, 3)})^2 - \\frac{${T(q.variance, 4)}}{${BV.K}} = ${T(q.raw, 4)}`, `\\text{total} = ${T(q.bias2, 4)} + ${T(q.variance, 4)} + ${T(q.noise, 4)} = ${T(q.total, 4)}`] : null, [['average fit', F(q.avg, 4)], ['truth sin(2πx)', F(q.truth, 4)], ['standard deviation of the fits', BV.K > 1 ? F(Math.sqrt(q.variance), 4) : '–']], 'Try x near 0 or 1 with a high degree: few points hold the curve there.'); }
      return null;
    }
    const wn = R => Math.sqrt(R.net.W.reduce((a, W) => a + W.reduce((x, v) => x + v * v, 0), 0));
    function explainC(s) {
      if (!NA) return null;
      const g = st.mx === 'guess';
      if (s.kind === 'np' || s.kind === 'pl') {
        const isP = s.kind === 'np', x = isP ? DC.train.X[2 * s.i] : s.x, y = isP ? DC.train.X[2 * s.i + 1] : s.y, k = isP ? DC.train.y[s.i] : null, pa = A.prob(NA.net, x, y), pb = A.prob(NB.net, x, y), ls = p => -Math.log(Math.max(1e-12, k ? p : 1 - p));
        const rows = [['A: chance of class 1', F(pa, 4)]]; if (!g) rows.push(['B: chance of class 1', F(pb, 4)]); if (isP) { rows.push(['A: loss on this point', F(ls(pa), 4)]); if (!g) rows.push(['B: loss on this point', F(ls(pb), 4)]); }
        return card(isP ? `Training point ${s.i + 1} · class ${k}` : `The plane at (${F(x, 2)}, ${F(y, 2)})`, isP ? 'How sure is each network here?' : 'What each network would say', isP ? (k ? 'teal' : 'orange') : 'slate', isP ? 'The loss is minus the log of the probability given to the right class. A network that overfits pushes every training point toward probability 1, also the noisy ones on the wrong side.' : 'Far from the training points nothing holds the network back. An overfitted one is often very sure there, which is what makes its test loss large.', isP ? '\\ell = -\\log \\hat p(\\text{right class})' : null, rows);
      }
      if (s.kind === 'it') { const i = s.i, f = (R, v) => (i < R[v].length ? F(R[v][i], 4) : 'stopped'); const rows = [['A: training loss', f(NA, 'tr')], ['A: validation loss', f(NA, 'va')]]; if (!g) rows.push(['B: training loss', f(NB, 'tr')], ['B: validation loss', f(NB, 'va')]); return card(`Step ${int(NA.its[Math.min(i, NA.its.length - 1)])}`, 'Two losses, two meanings', 'blue', `Both losses are measured every ${A.EVERY} steps with dropout switched off, so A and B are compared fairly. The gap between validation and training loss is the generalization gap. Weight decay is not part of the plotted loss.`, null, rows, 'Arrow keys step through the checks.'); }
      if (s.kind === 'stop') { const R = net(s.m); return card(`Network ${s.m}`, `Lowest validation loss at step ${R.bestIt}`, s.m === 'A' ? 'blue' : 'purple', s.m === 'B' && st.es ? `Early stopping keeps a copy of the weights with the lowest validation loss so far. After ${st.pa} steps without a better one (by more than 0.0001) it stops and puts the copy back.${R.stopped ? ` B stopped at step ${R.it}.` : ''} Because the validation points chose the step, their loss is a little too good; the test points were not used for the choice.` : `${s.m} was not told to stop here, so it went on. Its validation loss is now ${F(lastV(R) / R.best, 1)} times as large.`, null, [['lowest validation loss', F(R.best, 4)], ['validation loss of the final weights', F(lastV(R), 4)], ['test loss of the final weights', F(testOf(s.m).loss, 4)], ['length of all weights', F(wn(R), 2)]]); }
      return null;
    }

    /* ---------- Inside the math ---------- */
    const ORD = { A: ['score', 'thr', 'tpr', 'fpr', 'pi', 'prec', 'cost'], Bcv: ['pts', 'folds', 'fit', 'losses', 'mean', 'rule'], Bbv: ['truth', 'sets', 'fits', 'avg', 'bias', 'var', 'total'], C: ['x', 'hid', 'mask', 'out', 'loss', 'step', 'stop'] };
    const okey = () => (st.part === 'B' ? 'B' + st.w : st.part), order = () => ORD[okey()];
    function stopReplay() { clearInterval(replayT); replayT = 0; }
    function paintDiag() {
      if (!diag) return;
      if (st.mx === 'guess') { paintGuess(); return; }
      const ord = order(), sel = insp.pinned && insp.pinned.kind === 'box' ? 'ev' + insp.pinned.id : null, D = PG.dg({ sel, dim: new Set(st.rev >= 0 ? ord.slice(st.rev + 1) : []), prefix: 'ev' });
      // a wire is faint until the Replay reaches the box it leads to
      const lit = id => st.rev < 0 || ord.indexOf(id) <= st.rev, wire = (x1, y1, x2, y2, to) => D.edge(x1, y1, x2, y2, lit(to)), path = (d, to) => `<path class="pg-e${lit(to) ? ' lit' : ''}" d="${d}"/>`;
      let s = '', label = '', note = '';
      const H = 172, y1 = 18, y2 = 104, ym = 61;
      if (st.part === 'A') {
        if (!cA) return; const { r, o, c } = nowA();
        s = wire(104, ym + 24, 118, ym + 24, 'thr') + wire(222, ym + 24, 242, y1 + 24, 'tpr') + wire(222, ym + 24, 242, y2 + 24, 'fpr') + wire(346, y1 + 24, 366, ym + 24, 'pi') + wire(346, y2 + 24, 366, ym + 24, 'pi') + wire(470, ym + 24, 496, y1 + 24, 'prec') + wire(470, ym + 24, 496, y2 + 24, 'cost')
          + D.node('score', 2, ym, 102, 48, 'slate', 'scores s', `${int(c.n)} cases`) + D.node('thr', 118, ym, 104, 48, 'slate', `s ≥ ${thrTxt() === 'above every score' ? '∞' : thrTxt()}`, 'alarm or pass') + D.node('tpr', 242, y1, 104, 48, 'orange', 'TPR (recall)', F(r.tpr, 3)) + D.node('fpr', 242, y2, 104, 48, 'teal', 'FPR', F(r.fpr, 3))
          + D.node('pi', 366, ym, 104, 48, 'gold', 'weigh by π', `π = ${piTxt(st.pi)}`) + D.node('prec', 496, y1, 142, 48, 'purple', 'precision', isFinite(o.prec) ? F(o.prec, 3) : '– (0/0)') + D.node('cost', 496, y2, 142, 48, 'rose', 'expected cost', `${per10k(o.cost)} per 10,000`);
        label = 'From scores to precision and cost'; note = `${own() ? 'Your score' : 'Model ' + st.m} at the current threshold. TPR: true positive rate. FPR: false positive rate.`;
      } else if (st.part === 'B' && st.w === 'cv') {
        if (!DB) return; const f = Math.max(0, foldSel), ok = nf > 1;
        s = wire(92, ym + 24, 108, ym + 24, 'folds') + wire(204, ym + 24, 220, ym + 24, 'fit') + wire(324, ym + 24, 340, ym + 24, 'losses') + wire(442, ym + 24, 462, y1 + 24, 'mean') + path(`M550 ${y1 + 48} L550 ${y2}`, 'rule')
          + D.node('pts', 2, ym, 90, 48, 'slate', `${DB.n} points`, 'x, y') + D.node('folds', 108, ym, 96, 48, 'gold', `${folds.length} folds`, `fold ${f + 1} out`) + D.node('fit', 220, ym, 104, 48, 'blue', `fit degree ${st.deg}`, `on ${DB.n - folds[f].length} points`) + D.node('losses', 340, ym, 102, 48, 'rose', `loss L${f + 1}`, nf ? F(losses[f][st.deg], 4) : '–')
          + D.node('mean', 462, y1, 176, 48, 'blue', `mean ± SE, degree ${st.deg}`, ok ? `${F(sumB[st.deg].mean, 3)} ± ${F(sumB[st.deg].se, 3)}` : '–') + D.node('rule', 462, y2, 176, 48, 'green', 'choose the degree', ok ? `lowest ${one.best}, 1-SE rule ${one.pick}` : '–');
        label = 'k-fold cross-validation'; note = `Degree ${st.deg} and fold ${f + 1}, now. SE: standard error.`;
      } else if (st.part === 'B') {
        if (!DB) return; const q = bvS(st.deg), z = bvX(st.deg)[st.x], v = u => F(u, 4);
        s = wire(98, ym + 24, 112, ym + 24, 'sets') + wire(210, ym + 24, 224, ym + 24, 'fits') + wire(322, ym + 24, 338, y1 + 24, 'avg') + wire(322, ym + 24, 338, y2 + 24, 'var') + path(`M338 ${y2 + 24} L450 ${y2 + 24}`, 'var') + wire(434, y1 + 24, 450, y1 + 24, 'bias') + wire(546, y1 + 24, 558, ym + 24, 'total') + wire(546, y2 + 24, 558, ym + 24, 'total')
          + D.node('truth', 2, ym, 96, 48, 'slate', 'f(x) + noise', `σ = ${F(st.sg, 2)}`) + D.node('sets', 112, ym, 98, 48, 'teal', `${BV.K} sets`, `of ${st.n} points`) + D.node('fits', 224, ym, 98, 48, 'blue', `${BV.K} fits`, `degree ${st.deg}`) + D.node('avg', 338, y1, 96, 48, 'gold', 'average fit', `${F(z.avg, 3)} at x`) + D.node('var', 338 + 112, y2, 96, 48, 'purple', 'variance', v(q.variance)) + D.node('bias', 450, y1, 96, 48, 'rose', 'bias²', v(q.bias2))
          + D.node('total', 558, ym, 80, 48, 'green', 'total', F(q.total, 3)) + D.lab(598, ym + 64, `+ σ² = ${F(q.noise, 3)}`, 's');
        label = 'Bias and variance from many training sets'; note = `Degree ${st.deg}; averages over x, except the average fit, shown at x = ${F(z.x, 2)}.`;
      } else {
        if (!NB) return; const M = maskNow(), R = NB;
        s = wire(76, ym + 24, 92, ym + 24, 'hid') + wire(196, ym + 24, 212, ym + 24, 'mask') + wire(330, ym + 24, 346, ym + 24, 'out') + wire(440, ym + 24, 456, y1 + 24, 'loss') + path(`M546 ${y1 + 48} L546 ${y2}`, 'step') + path(`M456 ${y2 + 24} L144 ${y2 + 24} L144 ${ym + 48}`, 'step') + D.lab(300, y2 + 40, 'new weights', 's')
          + D.node('x', 2, ym, 74, 48, 'slate', 'input', 'x₁, x₂') + D.node('hid', 92, ym, 104, 48, 'blue', `${A.H} + ${A.H} units`, 'ReLU') + D.node('mask', 212, ym, 118, 48, 'orange', st.rate ? `dropout p = ${st.rate}` : 'dropout off', M ? `${M.kept} of ${A.H} kept` : 'all units kept') + D.node('out', 346, ym, 94, 48, 'teal', 'output', 'sigmoid') + D.node('loss', 456, y1, 180, 48, 'rose', 'training loss', F(trainNow('B'), 4)) + D.node('step', 456, y2, 180, 48, 'purple', st.wd ? `Adam step, decay λ = ${st.wd}` : 'Adam step, no decay', `step ${int(R.it)}`)
          + D.node('stop', 212, 2, 228, 40, 'green', st.es ? 'early stopping' : 'early stopping off', R.stopped ? `stopped at ${R.it}, back to ${R.bestIt}` : `best so far: step ${R.bestIt}`);
        label = 'One training step of network B'; note = 'Network B. Dropout acts only while training; the plotted losses are measured without it.';
      }
      const rv = st.rev >= 0 ? `Step ${st.rev + 1} of ${ord.length}` : 'Click a box, or Replay to go through it in order.';
      diag.innerHTML = `<div class="ev-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶&#xFE0E;</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous box">‹</button><button type="button" class="btn" data-act="next" aria-label="Next box">›</button><span>${rv}</span></div>` + D.svg(H, s, label) + `<p class="pg-note">${note}</p>`;
    }
    // the mask of the last training step for the first training point, first hidden layer
    function maskNow() { if (!NB.masks) return null; let k = 0; for (let j = 0; j < A.H; j++) if (NB.masks[0][j]) k++; return { kept: k }; }
    function onPanelBtn(e) {
      const btn = e.target.closest('[data-act]'); if (!btn) return;
      const ord = order(), act = btn.dataset.act;
      if (act === 'replay') {
        if (replayT) { stopReplay(); paintDiag(); return; }
        if (PG.reduced()) { st.rev = ord.length - 1; showRev(); return; }
        st.rev = 0; replayT = setInterval(() => { if (dead || st.rev >= ord.length - 1) { stopReplay(); paintDiag(); return; } st.rev++; showRev(); }, 2200); showRev(); return;
      }
      stopReplay(); st.rev = Math.max(0, Math.min(ord.length - 1, st.rev < 0 ? (act === 'next' ? 0 : ord.length - 1) : st.rev + (act === 'next' ? 1 : -1))); showRev();
    }
    function showRev() { insp.pin({ kind: 'box', id: order()[st.rev] }); paintDiag(); }
    function onBox(id) { if (!id.startsWith('ev')) return; stopReplay(); st.rev = -1; insp.toggle({ kind: 'box', id: id.slice(2) }); paintDiag(); }
    function boxCard(id) {
      if (st.part === 'A') {
        if (id === 'score') return card('Input', 'Scores and true labels', 'slate', own() ? 'Your table: one score and one label per case. The lab does not refit anything.' : 'Two logistic regression models score the same held-out parts. Neither model saw them in training.', null, [['positive', cA.P], ['negative', cA.N], ['distinct scores', curveOf(st.m).t.length - 1]]);
        if (id === 'pi') { const { r, o } = nowA(); return card('Reweigh', 'From rates to the real world', 'gold', 'The rates hold within each class. To count alarms, weigh each class by how common it is. This assumes that only the class shares differ between your test set and the real world, not what each class looks like.', [`\\text{alarms} = \\pi\\,\\mathrm{TPR} + (1-\\pi)\\,\\mathrm{FPR} = ${T(o.alarms, 4)}`], [['from positives π·TPR', F(st.pi * r.tpr, 4)], ['from negatives (1 − π)·FPR', F((1 - st.pi) * r.fpr, 4)]]); }
        return explainA(id === 'thr' ? { kind: 'thr' } : id === 'cost' ? { kind: 'cost' } : { kind: 'cell', id: { tpr: 'rec', fpr: 'fp', prec: 'prec' }[id] });
      }
      if (st.part === 'B' && st.w === 'cv') {
        const f = Math.max(0, foldSel);
        if (id === 'pts') return card('Data', `${DB.n} points around a sine curve`, 'slate', 'Made-up data: y = sin(2πx) plus normal noise, one point in each of n equal slices of x.', 'y = \\sin(2\\pi x) + \\varepsilon,\\quad \\varepsilon \\sim \\mathcal N(0, \\sigma^2)', [['σ', F(st.sg, 2)]]);
        if (id === 'folds') return card('Split', `${folds.length} folds of ${Math.min(...folds.map(q => q.length))} to ${Math.max(...folds.map(q => q.length))} points`, 'gold', `A random shuffle cut into ${folds.length} parts. ${folds.length === st.n ? 'With k = n every fold is one point: leave-one-out. There is only one way to do it, so reshuffling changes nothing but the order.' : 'Another shuffle gives other folds and a slightly different answer: press Reshuffle.'} Every degree uses the same folds.`);
        if (id === 'fit') return card('Fit', `Least squares, degree ${st.deg}`, 'blue', `${st.deg + 1} coefficient${st.deg ? 's' : ''}, chosen to make the squared error on the training folds as small as possible. The held-out fold plays no part.`, '\\min_{w} \\sum_{i \\notin \\text{fold}} (y_i - \\hat f_w(x_i))^2');
        if (id === 'losses') return nf ? explainB({ kind: 'loss', f, d: st.deg }) : idle();
        if (id === 'rule' && nf > 1) return card('Choose', `Lowest: degree ${one.best}. One-standard-error rule: degree ${one.pick}`, 'green', 'The rule never picks a more complex degree than the lowest mean does. After choosing, refit the chosen degree on all the data. The winning score is a little too good, because it was the best of eleven: report the error on data that played no part in the choice.', `\\min\\{d : \\mathrm{CV}(d) \\le ${T(one.line, 4)}\\} = ${one.pick}`);
        return explainB({ kind: 'deg', d: st.deg });
      }
      if (st.part === 'B') {
        const q = bvS(st.deg);
        const D = { truth: ['The process', 'The curve nobody sees', 'slate', 'In real work f(x) is unknown, so bias and variance cannot be measured like this. The lab made the data, so it can.', 'y = f(x) + \\varepsilon,\\quad f(x) = \\sin(2\\pi x)'], sets: ['Repeat', `${BV.K} independent training sets`, 'teal', `Each has ${st.n} fresh points. All degrees see the same sets, so their bars can be compared.`], fits: ['Fit', 'One polynomial per training set', 'blue', `The model class is the same every time (degree ${st.deg}); only the data change.`], var: ['Term 2', `Variance ${F(q.variance, 4)}`, 'purple', 'How far a single fit is from the average fit, squared, averaged over the training sets (divided by K − 1) and over x.', '\\operatorname{Var}\\hat f(x) \\approx \\frac{1}{K-1}\\sum_k (\\hat f_k(x) - \\bar f(x))^2'], bias: ['Term 1', `Bias² ${F(q.bias2, 4)}`, 'rose', 'How far the average fit is from the truth, squared and averaged over x. It remains however many training sets you average, because no single fit can bend more than its degree allows.', '(\\bar f(x) - f(x))^2 - \\frac{\\operatorname{Var}\\hat f(x)}{K}'] }[id];
        if (D) return card(D[0], D[1], D[2], D[3], D[4]);
        return explainB(id === 'avg' ? { kind: 'bx', j: st.x } : { kind: 'bvdeg', d: st.deg });
      }
      const p = st.rate, M = maskNow(), D = {
        x: ['Input', 'Two numbers per point', 'slate', `All ${st.nt} training points go through the network at every step (full batch).`],
        hid: ['Hidden layers', `Two layers of ${A.H} units`, 'blue', 'Each unit adds up its weighted inputs and passes the positive part (rectified linear unit, ReLU).', 'h = \\max(0, W a + b)'],
        mask: ['Inverted dropout', p ? `Each unit is dropped with probability ${p}` : 'Dropout is off', 'orange', p ? `At every step, for every training point and every hidden unit, a coin with probability p decides whether the unit is set to 0. The survivors are divided by 1 − p, so the expected input of the next layer stays the same. At validation and test time nothing is dropped and nothing is rescaled.${M ? ` In the last step, ${M.kept} of the ${A.H} first-layer units were kept for the first point.` : ''}` : 'Set a dropout rate in the rail to see the mask at work.', p ? `\\tilde h = \\frac{m\\,h}{1-p} = \\frac{m\\,h}{${T(1 - p, 1)}},\\quad m \\sim \\mathrm{Bernoulli}(${T(1 - p, 1)})` : '\\tilde h = \\frac{m\\,h}{1-p},\\quad m \\sim \\mathrm{Bernoulli}(1-p)'],
        out: ['Output', 'The chance of class 1', 'teal', 'One sigmoid unit turns the last layer into a probability.', '\\hat p = \\sigma(w^\\top \\tilde h + b)'],
        loss: ['Loss', 'Mean cross-entropy', 'rose', 'The network trains on the loss with dropout on. The number shown here and in the plot is measured with dropout off.', '-\\frac1n\\sum_i \\bigl[y_i\\log\\hat p_i + (1-y_i)\\log(1-\\hat p_i)\\bigr]'],
        step: ['Update', st.wd ? 'Adam with decoupled weight decay (AdamW)' : 'Adam', 'purple', `Learning rate η = ${A.LR}. Weight decay shrinks every weight a little at each step; biases are left alone. It is applied to the weights directly, not added to the loss.`, 'w \\leftarrow w - \\eta\\,\\frac{\\hat m}{\\sqrt{\\hat v} + \\epsilon} - \\eta\\lambda w', [['ηλ', F(A.LR * st.wd, 4)], ['length of all weights A / B', `${F(wn(NA), 2)} / ${F(wn(NB), 2)}`]]]
      }[id];
      return D ? card(D[0], D[1], D[2], D[3], D[4], D[5]) : explainC({ kind: 'stop', m: 'B' });
    }

    /* ---------- Guess first ---------- */
    function guessQ() {
      const n = st.gq[st.part];
      if (st.part === 'A') { const g = A.round(n); return { g, q: `A detector catches ${pct(g.tpr, 0)} of the defective parts and passes ${pct(1 - g.fpr, 0)} of the good ones. In production ${pct(g.pi, 0)} of the parts are defective. It raises an alarm. How likely is the part really defective?`, opts: [['low', 'Under 20%', 'rose'], ['mid', '20% to 80%', 'gold'], ['high', 'Over 80%', 'green']], ans: () => g.ans,
        why: () => `Out of 1,000 parts, ${g.tp} of the ${g.P} defective ones and ${g.fp} of the ${g.N} good ones raise an alarm: ${g.tp}/${g.tp + g.fp} = ${pct(g.prec)}. ${g.pi < 0.05 ? 'The good parts are so many that their few mistakes count.' : 'With so many defective parts, or so few false alarms, the alarm is worth trusting.'}` }; }
      if (st.part === 'B') return { q: `Made-up data set ${GB[n % GB.length]}: 24 points, 5 folds. The lab shuffles the same points into new folds 20 times and each time takes the degree with the lowest mean loss. How many different degrees will win at least once?`, opts: [['1', 'One, always the same', 'green'], ['2', 'Two', 'gold'], ['3', 'Three or more', 'rose']], ans: () => String(Math.min(3, new Set(shuf.map(s => s.best)).size)),
        why: () => { const u = [...new Set(shuf.map(s => s.best))].sort((a, b) => a - b); return `Winner${u.length > 1 ? 's' : ''}: degree ${u.join(', ')}. ${u.length > 1 ? 'Only the shuffle changed. When several degrees are nearly as good, the lowest score is partly luck; the one-standard-error rule or more shuffles help.' : 'The same degree won all 20 shuffles, so on these points the choice does not hang on the split.'}`; } };
      const story = () => { const te = testOf('A'), b = A.netTest(NA.bestNet, DC); return { a0: b.acc, a1: te.acc, l0: b.loss, l1: te.loss }; };
      return n % 2 === 0 ? { q: 'The plain network trains for 1,500 steps on 60 noisy points. Its validation loss reaches a low early and ends several times higher. What happens to its accuracy on the test points between that low and the end?', opts: [['fell', 'Falls over 10 points', 'rose'], ['same', 'Within 5 points', 'green'], ['mid', 'Falls 5 to 10 points', 'gold']], ans: () => { const s = story(); return A.accBucket(s.a1 - s.a0); },
        why: () => { const s = story(); return `Test accuracy ${pct(s.a0)} → ${pct(s.a1)}, while the test loss went ${F(s.l0, 2)} → ${F(s.l1, 2)}. The network makes about as many mistakes as before, but it is far surer of them, and the loss charges for that.`; } }
        : { q: 'New points. The plain network trains for 1,500 steps on 60 noisy points. When is its validation loss lowest?', opts: [['early', 'In the first 100 steps', 'green'], ['mid', 'Steps 101 to 750', 'gold'], ['late', 'After step 750', 'rose']], ans: () => (NA.bestIt <= 100 ? 'early' : NA.bestIt <= 750 ? 'mid' : 'late'), why: () => `Lowest at step ${NA.bestIt}: ${F(NA.best, 3)}. At step 1,500 it is ${F(lastV(NA), 3)}. Early stopping would have saved most of the training.` };
    }
    const guessDone = () => (st.part === 'A' ? dotN >= 1000 : st.part === 'B' ? shuf.length >= SHUFFLES : NA && NA.done);
    function paintGuess() {
      if (!diag || st.mx !== 'guess') return;
      const g = st.gObj || guessQ(), sc = st.score[st.part], done = st.guess != null && st.scored;
      let v = st.part === 'A' ? 'Pick an answer. Then 1,000 parts go down the line.' : 'Pick an answer. The run starts when you do.';
      if (done) { const a = st.answer, ok = a === st.guess; v = `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b> The answer: ${esc(g.opts.find(o => o[0] === a)[1])}. ${st.why} <button type="button" class="btn" data-act2="next">Next question</button>`; }
      else if (st.guess != null) v = 'Running… If it has stopped, press its button to go on.';
      diag.innerHTML = `<div class="ev-guess">${PG.guessCard({ question: esc(g.q), options: g.opts, score: sc })}<div class="ev-verdict" aria-live="polite">${v}</div></div>`;
      diag.querySelectorAll('[data-guess]').forEach(btn => {
        if (st.guess != null) { btn.disabled = true; if (btn.dataset.guess === st.guess) btn.setAttribute('aria-pressed', 'true'); }
        btn.onclick = () => {
          if (st.guess != null) return;
          st.guess = btn.dataset.guess; st.gObj = g; st.scored = false; dotN = 0; shuf = [];
          paintGuess(); playT = setTimeout(() => (st.part === 'A' ? runA : st.part === 'B' ? runB : runC).play(), 50);
        };
      });
      const nx = diag.querySelector('[data-act2]'); if (nx) nx.onclick = () => { leaveQ(); st.guess = null; st.gObj = null; dotN = 0; shuf = []; if (st.part === 'A') refreshA(); else if (st.part === 'B') refreshB(); else buildC(); paintGuess(); const b0 = diag.querySelector('[data-guess]'); if (b0) b0.focus({ preventScroll: true }); };
    }
    function guessNudge() { const v = diag && diag.querySelector('.ev-verdict'); if (v) v.innerHTML = '<b class="no">Guess first:</b> pick an answer above, and the run starts.'; }
    function reveal() {
      if (st.mx !== 'guess' || st.guess == null || st.scored || !guessDone()) return;
      st.answer = st.gObj.ans(); st.why = st.gObj.why(); st.scored = true;
      const sc = st.score[st.part]; sc[1]++; if (st.answer === st.guess) sc[0]++;
      paintGuess(); drawAll();
    }

    /* ---------- Your data (Part A) ---------- */
    const csvURL = w => 'data:text/csv;charset=utf-8,' + encodeURIComponent(A.csv(w));
    const SAMPLES = HAS_DATA ? [
      { id: 'sprob', name: 'Bearing faults (made up)', file: csvURL('prob'), about: '500 machines: bearing fault (0 or 1) and a model’s predicted probability; faults are rare', cite: 'Simulated for this lab.', spec: { label: 0, x: 1 } },
      { id: 'sscore', name: 'Leak test (made up)', file: csvURL('score'), about: '500 parts: leak (0 or 1) and the pressure drop in whole kilopascals, so many scores are tied', cite: 'Simulated for this lab.', spec: { label: 0, x: 1 } }
    ] : [];
    const rnd12 = v => +(+v).toPrecision(12);
    function useTable(meta, built, first) {
      const b = built || PGA.data.build(PGA.data.parse(meta.text), Object.assign({ maxRows: 5000, seed: 1 }, meta.spec, { kind: 'target' }));
      if (b.error) { extMsg = b.error; paintSrc(); return false; }
      const [ax, at] = b.axes; let xs = b.X.map(p => rnd12(PGA.data.unscale(ax, p[0]))), ys = b.X.map(p => rnd12(PGA.data.unscale(at, p[1]))), names = [ax.name, at.name], prep = A.prepareA(ys, xs);
      if (prep.error) { const sw = A.prepareA(xs, ys); if (!sw.error) { prep = sw; prep.notes.unshift(`“${names[0]}” holds the labels, so it was used as the label and “${names[1]}” as the score.`); names = [names[1], names[0]]; } }
      if (prep.error) { extMsg = prep.error; if (st.dA !== 'made') { st.pi = 0.1; thr = 0.5; } st.dA = 'made'; EXT = null; buildA(); save(); return true; }
      prep.notes = (b.notes || []).concat(prep.notes);
      runA.stop(); EXT = { meta, prep, names }; st.dA = meta.sample || 'own'; st.pi = first ? num(Q.pi, 0.001, 0.9, prep.share) : prep.share; thr = first && Q.t != null ? st.t : NaN; buildA(); insp.pin(null); save();
      return true;
    }
    function loadSample(s, first) { PG.data.sample(s).then(text => { if (!dead) useTable({ name: s.name, text, spec: s.spec, sample: s.id, cite: s.cite }, null, first); }, () => { extMsg = 'The sample could not be loaded.'; st.dA = 'made'; buildA(); }); }
    function pickData(v, first) {
      if (v === 'made') { st.dA = 'made'; EXT = null; st.pi = 0.1; thr = 0.5; buildA(); insp.pin(null); save(); return; }   // the curves first: pin() redraws
      if (v === 'own') { const m = PG.data.recall('evaluate'); if (m && m.text && useTable(m, null, first)) return; selDA.set(st.dA, true); openData(); return; }
      loadSample(SAMPLES.find(s => s.id === v), first);
    }
    function openData(file) {
      PG.data.open({ host: body, kind: 'target', file, labels: { target: 'True label (0 or 1)', x: 'Score (higher = more likely positive)' }, title: 'Part A needs a column with the true label (0 or 1) and a column with the model’s score or predicted probability.', samples: SAMPLES, maxRows: 5000, samplesTitle: 'or start from a made-up sample', placeholder: 'defective,score\n0,0.12\n1,0.81\n0,0.34\n1,0.67',
        current: EXT && !file ? Object.assign({ remembered: !EXT.meta.sample && !!PG.data.recall('evaluate') }, EXT.meta) : null,
        onUse: (b, meta) => {
          if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('evaluate', meta)) extMsg = 'This browser would not store the table; it stays until you leave the page.'; } else PG.data.forget('evaluate'); }
          const s = SAMPLES.find(x => x.id === meta.sample); if (s) meta.cite = s.cite;
          useTable(meta, b);
        } });
    }
    function exportA() { const r = own() ? EXT.prep.y.map((y, i) => [y, EXT.prep.s[i]]) : MD.y.map((y, i) => [y, +MD.sA[i].toFixed(5), +MD.sB[i].toFixed(5)]); PG.data.download('held-out-scores.csv', PGA.data.toCSV(own() ? ['label', 'score'] : ['defective', 'model_A', 'model_B'], r)); }
    const offDrop = HAS_DATA ? PG.data.dropTarget(L.stage, f => { if (st.part !== 'A') setPart('A'); if (st.mx === 'guess') setMix('classic'); openData(f); }) : () => {};

    /* ---------- scenarios ---------- */
    function buildScen() {
      scBar = PG.scenarios(body, {
        list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: applyScen, leave: () => { stopAll(); endScen(); startOver(); if (fresh()) open(); drawAll(); save(); },
        free: ['Every setting is yours, in all three Parts. Or pick a scenario: it opens the right Part with one idea and three or four versions to compare.', 'Changing a setting later never breaks anything: click a version again to get it back.'],
        changed: 'You changed a setting. Compare with the versions above, or click one to go back to it.'
      });
    }
    const num3 = v => (v >= 1 ? v.toFixed(2) : v.toFixed(3));
    const RES = { thr: m => `prec ${F(m.prec, 2)}, rec ${F(m.rec, 2)}`, rare: m => `acc ${pct(m.acc, 0)}, rec ${pct(m.rec, 0)}`, cost: m => 'cost ' + int(m.cost), views: m => 'AP ' + F(m.ap, 3), split: m => { const a = Math.min(...m.picks), b = Math.max(...m.picks); return a === b ? `always deg ${a}` : `deg ${a} to ${b}`; }, leak: m => `true ${F(m.truth, 3)}`, flex: m => 'error ' + F(m.total, 3), net: m => 'loss ' + num3(m.loss) };
    function paintScen() { if (!scBar) return; scBar.paint(); if (curS() && VER) scBar.results(i => (fresh() ? (st.part === 'C' ? 'not trained yet' : 'not run yet') : VER[i] ? RES[st.scn](VER[i]) : '…')); }
    function endScen() { if (!st.scn) return; st.scn = null; st.sv = -1; VER = null; verNets.length = 0; [gRunB, gRunC, gA, gB, gCost, gCB, L.insp].forEach(e => { e.style.minHeight = ''; }); buildStage(); paintDiag(); paintScen(); }
    // the settings of the link → the lab's state and its controls
    function takeSettings(f) {
      Object.assign(st, { t: f.t, pi: f.pi, m: f.m, cfn: f.fn, cfp: f.fp, w: f.w, n: f.n, sg: f.sg, k: f.k, deg: f.g, te: !!f.te, one: !!f.one, dp: f.dp, rate: f.r, wd: f.wd, es: !!f.es, pa: f.pa, nt: f.nt, nz: f.nz });
      thr = f.t; sweep = -1; held = null;
      segM.set(st.m, true); sFn.set(st.cfn, true); sFp.set(st.cfp, true); segW.set(st.w, true); sDeg.set(st.deg, true); kTe.set(st.te, true); kOne.set(st.one, true); segDp.set(String(st.dp), true);
      sRate.set(st.rate, true); sWd.set(st.wd, true); kEs.set(st.es, true); sPa.set(st.pa, true); sPa.el.hidden = !st.es; sNt.set(st.nt, true); sNz.set(st.nz, true);
    }
    function applyScen(key, vi) {
      const s = A.scenario(key); if (!s) return;
      const f = A.full(A.scenarioSet(s, vi)), stay = st.scn === key;   // another version of the same scenario keeps the parts, points and shuffles
      leaveQ(); stopAll(); insp.pin(null);
      Object.assign(st, { scn: key, sv: vi });
      if (!stay) { startOver(); VER = null; verNets.length = 0; st.c = f.c; st.sa = f.sa; st.sd = f.sd; st.fs = f.fs; st.sc = f.sc; st.x = f.x; if (own() || !MD || f.p === 'A') { st.dA = 'made'; EXT = null; } st.part = f.p; }
      else if (s.p !== 'C') { f.g = s.keys.includes('g') || f.p !== 'B' ? f.g : st.deg; if (f.p === 'B' && !s.set.te) f.te = +st.te; }
      takeSettings(f); ghosts = [];
      if (st.part === 'A') buildA(); else if (st.part === 'B') DB = null; else { NA = null; }
      syncPart(); open();
      if (!stay) reserve();
      save(); clearTimeout(playT);
    }
    // which version do the settings match? Another Part, experiment or table: the scenario is over
    function matchScen(o) {
      const s = curS(); if (!s) return;
      const full = l => { const f = A.full(l); return Object.fromEntries(Object.keys(f).map(k => [k, k + f[k]])); }, data = ['p', 'w', 'd'];   // with its name in front no value counts as empty
      const m = PG.matchScenario(s, full(o), { set: (q, i) => full(A.scenarioSet(q, i)), data, keys: data.concat(s.keys), cur: st.sv });
      if (m == null) endScen(); else { if (st.sv !== m) { st.sv = m; drawAll(); } o.sn = s.key; if (m >= 0) o.sv = s.variants[m].key; }
    }
    const fullOf = (s, i) => Object.assign(A.full(A.scenarioSet(s, i)), { sa: st.sa, sd: st.sd, fs: st.fs, sc: st.sc });
    // the numbers of every version on the data now shown; Part C trains its networks one piece per frame (moreNets)
    function runVersions() {
      const s = curS(); if (!s) return;
      const key = [s.key, st.sa, st.sd, st.fs, st.sc].join(); if (VER && key === verKey) return;
      verKey = key;
      if (s.set.p === 'C') { verNets.length = 0; VER = s.variants.map(() => null); return; }
      VER = s.variants.map((_, i) => A.measure(fullOf(s, i)));
    }
    const needNets = () => { const s = curS(); return !!s && s.set.p === 'C' && !!VER && VER.some(v => !v); };
    function moreNets() {
      const s = curS(), i = VER ? VER.findIndex(v => !v) : -1; if (!s || i < 0 || !needNets()) return;
      const f = fullOf(s, i), q = verNets[i] || (verNets[i] = { R: A.netRun(A.netData(f.sc, f.nt, f.nz), A.netOpt(f)) });
      q.R.step(200); if (q.R.done) { VER[i] = A.measure(f, q.R); paintScen(); drawAll(); }
    }
    // the rail keeps one height for all versions of a scenario
    function reserve() {
      const els = [gRunB, gRunC, gA, gB, gCost, gCB]; els.forEach(e => { e.style.minHeight = ''; });
      L.insp.style.minHeight = '';
      if (!st.scn || !L.stage.offsetParent) return;
      const s = curS(), keep = { t: thr, pi: st.pi, m: st.m, cfn: st.cfn, cfp: st.cfp, one: st.one, deg: st.deg, es: st.es }, top = els.map(() => 0);
      const see = () => els.forEach((e, i) => { top[i] = Math.max(top[i], Math.ceil(e.getBoundingClientRect().height)); });
      if (st.part === 'A') s.variants.forEach((v, i) => { const f = fullOf(s, i); thr = f.t; st.pi = f.pi; st.m = f.m; paintRailA(); see(); });
      sPa.el.hidden = false; see(); sPa.el.hidden = !st.es;   // the patience slider comes and goes with early stopping
      Object.assign(st, { pi: keep.pi, m: keep.m }); thr = keep.t; if (st.part === 'A') paintRailA();
      els.forEach((e, i) => { if (top[i]) e.style.minHeight = top[i] + 'px'; });
      if (matchMedia('(max-width: 760px)').matches) L.insp.style.minHeight = '36em';
    }
    const vBadge = (ctx, i, x, y, C) => { const on = i === st.sv; ctx.beginPath(); ctx.arc(x, y, on ? 9.5 : 8, 0, 7); ctx.fillStyle = C[PG.SCN_COL[i]]; ctx.fill(); ctx.strokeStyle = on ? C.ink : C.surface; ctx.lineWidth = 2; ctx.stroke(); PG.text(ctx, String(i + 1), x, y + 0.5, { C, bold: true, size: 11, align: 'center', color: C.surface }); };
    // the versions side by side: one row each, one column per number (bars from 0; shares end at 1)
    const p1 = v => pct(v, 1), n3 = v => F(v, 3), COLS = {
      thr: [['prec', 'precision', p1, 1], ['rec', 'recall', p1, 1], ['f1', 'F1', n3, 1]], rare: [['acc', 'accuracy', p1, 1], ['rec', 'recall', p1, 1], ['prec', 'precision', p1, 1]],
      cost: [['cost', 'cost per 10,000', int], ['missed', 'missed', int], ['falseAlarms', 'false alarms', int]], views: [['auc', 'area under ROC', n3, 1], ['ap', 'average precision', n3, 1]],
      leak: [['cv', 'cross-validation says', n3, 'same'], ['truth', 'true error of its winner', n3, 'same']], flex: [['bias2', 'bias²', n3, 'same'], ['variance', 'variance', n3, 'same'], ['total', '+ noise = error', n3, 'same']],
      net: [['loss', 'test loss (lower is better)', num3], ['acc', 'test accuracy', p1, 1]] };
    function drawCmp() {
      if (!cv.cmp || !curS() || !VER) return;
      if (fresh()) {   // the results of the versions wait for the first run too
        const { ctx, w, h, C } = start('cmp', [0, 0, 0, 0]), go = st.part === 'C' ? 'Train' : 'Run', s = `Press ${go}: this chart then compares the versions`;
        PG.text(ctx, measure(ctx, C, s, 12) < w - 12 ? s : `Press ${go} first`, w / 2, h / 2, { C, size: 12, align: 'center', color: C.ink2 }); cv.cmp.el.setAttribute('aria-label', s + '.'); return;
      }
      const { ctx, w, h, C } = start('cmp', [0, 0, 0, 0]), netS = st.scn === 'net', rows = VER.map((m, i) => ({ m, i })); if (netS) rows.unshift({ m: NA && NA.done ? testOf('A') : null, i: -1 });
      const top = 25, rh = (h - top - 4 - (st.scn === 'split' && w >= 480 ? 15 : 0)) / rows.length, y = j => top + rh * (j + 0.5);
      rows.forEach((r, j) => { if (r.i === st.sv && r.i >= 0) { ctx.fillStyle = PG.rgba(C[PG.SCN_COL[r.i]], 0.12); ctx.fillRect(3, y(j) - rh / 2 + 1, w - 6, rh - 2); } if (r.i < 0) PG.abBadge(ctx, 'A', 8, y(j), C.blue, '', { C, r: 9 }); else vBadge(ctx, r.i, 17, y(j), C); });
      if (st.scn === 'split') {   // the winners of 20 shuffles: the size of a dot is how often that degree won
        const l = 44, cw = (w - l - 10) / 11, X = d => l + (d + 0.5) * cw; title(ctx, C, w < 480 ? 'Winner in 20 shuffles, by degree' : 'Which degree wins in 20 shuffles? The number says how often', 8, 12);
        VER.forEach((m, j) => A.DEGS.forEach(d => { const k = m.picks.filter(q => q === d).length; ctx.beginPath(); ctx.arc(X(d), y(j), k ? Math.min(cw * 0.48, rh * 0.46, 7 + 1.6 * Math.sqrt(k) * 1.6) : 2, 0, 7); ctx.fillStyle = k ? PG.rgba(C[PG.SCN_COL[j]], 0.28) : C.line; ctx.fill(); if (k) { ctx.strokeStyle = C[PG.SCN_COL[j]]; ctx.lineWidth = 1.5; ctx.stroke(); PG.text(ctx, String(k), X(d), y(j) + 0.5, { C, size: 11, bold: true, align: 'center' }); } }));
        A.DEGS.forEach(d => { if (w >= 480) tick(ctx, C, String(d), X(d), h - 7); }); if (w >= 480) tick(ctx, C, 'degree', 40, h - 7, 'right');
        return;
      }
      const cols = COLS[st.scn], l = 34, gap = 14, cw = (w - l - 8) / cols.length, same = Math.max(...cols.map(c => Math.max(...rows.map(r => (r.m && isFinite(r.m[c[0]]) ? r.m[c[0]] : 0)))));
      cols.forEach(([k, name, f, mode], q) => {
        const x = l + q * cw, W0 = cw - gap - 44, mx = mode === 1 ? 1 : mode === 'same' ? same : Math.max(...rows.map(r => (r.m ? r.m[k] : 0))) || 1, short = measure(ctx, C, name, 11.5, true) > cw - 6 ? name.replace(/ per 10,000| \(lower is better\)|cross-validation /, m => (m.startsWith('cross') ? 'CV ' : '')).replace('average precision', 'average prec.').replace('true error of its winner', 'true error').replace('+ noise = error', 'error') : name;
        PG.text(ctx, short, x, 12, { C, size: 11.5, bold: true });
        rows.forEach((r, j) => {
          const v = r.m ? r.m[k] : null, ok = v != null && isFinite(v), col = r.i < 0 ? C.blue : C[PG.SCN_COL[r.i]], bh = Math.min(15, rh * 0.6), len = ok ? Math.max(1.5, W0 * Math.min(1, v / mx)) : 0;
          if (mode === 1) { ctx.fillStyle = PG.rgba(C.slate, 0.13); ctx.beginPath(); ctx.roundRect(x, y(j) - bh / 2, W0, bh, 3); ctx.fill(); }
          ctx.fillStyle = PG.rgba(col, r.i < 0 ? 0.45 : 0.85); ctx.beginPath(); ctx.roundRect(x, y(j) - bh / 2, len, bh, 3); ctx.fill();
          PG.text(ctx, ok ? f(v) : r.m ? 'none' : '…', x + (mode === 1 ? W0 : len) + 5, y(j) + 0.5, { C, size: 11, bold: r.i === st.sv });
        });
      });
      cv.cmp.el.setAttribute('aria-label', 'The versions compared. ' + VER.map((m, i) => (m ? `${curS().variants[i].name}: ${cols.map(([k, n, f]) => `${n} ${isFinite(m[k]) ? f(m[k]) : 'undefined'}`).join(', ')}` : '')).join('. '));
    }

    /* ---------- link ---------- */
    function save() {
      const d = (v, def) => (v === def ? null : v), t = sweep >= 0 && held != null ? held : thr, made = st.dA === 'made';
      const o = { p: d(st.part, 'A'), mx: d(st.mx, 'classic'), d: d(st.dA, 'made'), sa: d(st.sa, 5), t: isFinite(t) ? (made ? d(+t.toPrecision(12), 0.5) : +t.toPrecision(12)) : null, pi: made ? d(st.pi, 0.1) : +st.pi.toPrecision(6), m: d(st.m, 'A'), c: d(st.c, 'roc'), fn: d(st.cfn, 10), fp: d(st.cfp, 1),
        w: d(st.w, 'cv'), n: d(st.n, 24), sg: d(st.sg, 0.3), sd: d(st.sd, 8), k: d(st.k, 5), fs: d(st.fs, 1), g: d(st.deg, 3), x: d(st.x, 45), te: st.te ? 1 : null,
        r: d(st.rate, 0.4), wd: d(st.wd, 0), es: st.es ? null : 0, pa: d(st.pa, 150), nt: d(st.nt, 60), nz: d(st.nz, 0.3), sc: d(st.sc, 1), one: st.one ? 1 : null, dp: st.dp || null };
      matchScen(o); if (st.scn) runVersions(); paintScen();
      api.save(o);
    }

    /* ---------- start ---------- */
    const wantA = st.dA; st.dA = 'made';   // a sample or own table replaces the made-up parts once it is read (first = true keeps the link's t and pi)
    syncPart(); buildA();
    if (wantA === 'own') { const m = PG.data.recall('evaluate'); if (!(m && m.text && useTable(m, null, true))) { extMsg = 'Your own table is not part of the link and was not remembered in this browser, so the lab opened the made-up parts.'; paintSrc(); } }
    else if (wantA !== 'made') loadSample(SAMPLES.find(s => s.id === wantA), true);
    open(); if (wantA === 'made') save();
    paintScen(); reserve();
    let w0 = L.stage.clientWidth;
    const offR = PG.onResize(L.stage, () => { if (L.stage.clientWidth !== w0) { w0 = L.stage.clientWidth; reserve(); } drawAll(); }), offT = PG.onTheme(() => { drawAll(); insp.refresh(); });

    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Scenarios.</b> The bar above the lab opens ready-made cases, each in its Part, with three or four versions. The chart at the bottom compares them; numbered badges mark the other versions in the plots. “New cases”, “Reshuffle”, “New data set” and “New points” draw new luck and keep the scenario.</li>
<li><b>Part A, threshold.</b> Drag the black line through the two score histograms. The confusion matrix, precision, recall, F1 (the harmonic mean of precision and recall) and the expected cost follow. Then move the prevalence π: the histograms stay, the matrix changes. Switch the panel between the receiver operating characteristic (ROC) curve and the precision-recall (PR) curve. <i>Sweep</i> lowers the threshold score by score and draws both models’ curves.</li>
<li><b>Run.</b> Parts B and C open before their run. Guess what will happen, then press <i>Run</i> or <i>Train</i>, or <i>Step</i> to go one step at a time. New data start again from nothing. After a run, another setting shows its new result at once.</li>
<li><b>Part B, complexity.</b> <i>Cross-validation</i>: Run holds out one fold at a time and scores eleven polynomial degrees. <i>Bias and variance</i>: Run adds one fresh training set at a time. Click a degree, a cell or an x.</li>
<li><b>Part C, network.</b> Two copies of one small network, from the same start. Choose dropout, weight decay and early stopping for B, then press Train.</li>
${HAS_DATA ? '<li><b>Your data (Part A).</b> A comma-separated values (CSV) table with a 0/1 label and a score. It is read in your browser and never uploaded.</li>' : ''}</ul>
<h2>Things to try</h2>
<ul><li>Scenario “Accuracy misleads”: predict the accuracy of “Never an alarm” before you read it. Then press New cases: which of the three columns hardly moves?</li>
<li>Scenario “Copied rows”: press New data set and Run a few times. The leak always makes the lowest cross-validated error look better. How often is the true error of its winner worse?</li>
<li>Part A: keep t = 0.5 and take π from 50% to 10% to 1%. The precision of model A drops from about 0.7 to under 0.25 to under 0.03. Recall and the ROC curve do not move.</li>
<li>Part A: with a miss 10 times as costly as a false alarm, the rule ◇ says 0.09, but the lowest cost ▼ is above 0.4. There the rule costs over 50% more than the best threshold. Click ◇ to see why. Then set π to 50%: ▼ falls to about 0.17 and the rule costs only about 14% more.</li>
<li>Part A: load the leak test table. The scores are whole numbers, so many cases are tied and the ROC curve has straight slanted pieces.</li>
<li>Part B: press Run. The opening data set has its lowest mean loss at degree 5, and the one-standard-error rule takes degree 3. Press Reshuffle a few times and watch the winner change. Set k to leave-one-out: now it cannot.</li>
<li>Part B, bias and variance: press Run and compare degree 1 with degree 10. Then raise n from 24 to 80 and run again. The variance of degree 10 falls to less than a quarter; the bias of degree 1 hardly moves.</li>
<li>Part C: train B with early stopping only, then with dropout 0.4 only, then with weight decay 0.1 only. On these points each one ends with a lower test loss than A, and early stopping gives the lowest. Press New points, train and compare again: dropout does not help on every set.</li></ul>
<h2>What is simplified</h2>
<p>All data except your own table are made up. Changing the prevalence keeps the scores of each class as they are; in practice the classes themselves can change too. The lowest-cost threshold is found on the same cases that measure it. The copied rows are exact copies; in practice a leak is often less visible, such as two photos of the same person. The standard error of cross-validation treats the folds as independent, which they are not. Bias and variance can be split only because the true curve is known. The network uses every training point in every step.</p>
<h2>References</h2>
<ul><li>T. Fawcett, An introduction to ROC analysis, Pattern Recognition Letters, 2006.</li><li>J. Davis and M. Goadrich, The relationship between precision-recall and ROC curves, ICML, 2006.</li><li>T. Hastie, R. Tibshirani and J. Friedman, The Elements of Statistical Learning, 2nd ed., Springer, 2009, chapter 7.</li><li>N. Srivastava et al., Dropout: a simple way to prevent neural networks from overfitting, Journal of Machine Learning Research, 2014.</li></ul>`);

    return { destroy() { dead = true; body.classList.remove('ev-lab'); stopAll(); offR(); offT(); offDrop(); offs.forEach(f => f()); insp.destroy(); modeBar.destroy(); scBar.remove(); body.classList.remove('ev-scn'); } };
  });
})();
