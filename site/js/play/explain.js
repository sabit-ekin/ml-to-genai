/* Playgrounds · Explainability lab (#play-explain).
   Train a small regression model on a table, then explain it two ways.
     Global: permutation importance (shuffle one held-out column at a time; Run repeats the shuffles and shows the
       spread) and partial dependence with the ICE curves of every held-out row.
     Local: exact Shapley values of one held-out row (all 2^d coalitions; waterfall, coalition table in the Inspector)
       as A, and LIME (samples, kernel width, weighted least squares) as B, compared feature by feature.
   The made-up table: y = 3 x1 + 2 x1 x2 + noise; x3 plays no part; switches add a near-copy of x1 and a leaky column.
   Modes (link param mx): Classic; Inside Shapley (a coalition diagram with Replay); Shuffle replay (permutation
   importance step by step); LIME up close; Guess first.
   Scenarios (PG.scenarios, link sn and sv): the cases of A.SCENARIOS. In Classic each one waits for Run, like every other setting;
     after a full run its versions and settings show the finished result at once. A chart below the plots compares the versions
     (A.measure).
   Your data (catalog uses 'data', kind 'target'): a number to predict and up to five number columns.
   The math is in explain-algo.js (PGA.explain), on top of section 4.15's c4xplib (js/widgets-ch04f.js). */
(function () {
  'use strict';
  const A = window.PGA.explain, esc = PG.esc, F = PG.fmt, T = PG.tex.n;
  const MIXES = [
    ['classic', 'Classic', ''],
    ['shap', 'Inside Shapley', 'How one Shapley value is built from coalitions, with the numbers. Pick a feature, press Replay, click any row.'],
    ['perm', 'Shuffle replay', 'Permutation importance one step at a time: shuffle one held-out column, predict again, compare the errors, repeat.'],
    ['lime', 'LIME up close', 'The samples LIME draws, their weights and the line it fits, seen along one feature.'],
    ['guess', 'Guess first', 'Answer before the model trains, then Run shows whether you were right.']
  ];
  const NREP = 20, NREP0 = 3, NBG = 60;
  const SPEEDS = [['Slow', 0.2], ['Normal', 0.5], ['Fast', 2]];
  // real tables (UCI Machine Learning Repository, CC BY 4.0; the same copies as the Regression lab)
  const SAMPLES = [
    { id: 'iris', name: 'Iris flowers', file: 'data/samples/iris.csv', about: '150 flowers: petal width from three other measurements', spec: { label: 3, x: 2 },
      cite: 'Fisher, R. (1936). Iris. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C56C76" target="_blank" rel="noopener">doi:10.24432/C56C76</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'wine', name: 'Wine chemistry', file: 'data/samples/wine.csv', about: '178 wines: flavanoids from the chemistry (five columns kept)', spec: { label: 6, x: 5 },
      cite: 'Aeberhard, S. and Forina, M. (1992). Wine. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5PC7J" target="_blank" rel="noopener">doi:10.24432/C5PC7J</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'cancer', name: 'Breast cancer cells', file: 'data/samples/breast-cancer.csv', about: '569 tumors: mean cell area from the cell measurements (five kept)', spec: { label: 3, x: 0 },
      cite: 'Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5DW2B" target="_blank" rel="noopener">doi:10.24432/C5DW2B</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' }
  ];
  const C0 = n => `var(--p-${n})`;

  if (!document.getElementById('xp-style')) {
    const s = document.createElement('style'); s.id = 'xp-style';
    s.textContent = '.pg-stage.xp-c{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1fr) minmax(0,1fr)}'
      + '.pg-stage.xp-m{grid-template-columns:minmax(0,1fr);grid-template-rows:19em auto;align-content:start}'
      + '.pg-stage.xp-m2{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:17em auto;align-content:start}.pg-stage.xp-m2>.pg-dpanel{grid-column:1/-1}'
      + '.pg-stage.xp-l{grid-template-columns:minmax(0,1fr);grid-template-rows:24em 15em;align-content:start}'
      + '.xp-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .5em;font-size:.92em;color:var(--ink-2)}'
      + '.xp-tabs{display:flex;gap:.3em;flex-wrap:wrap;margin:.1em 0 .4em}.xp-tabs .btn[aria-pressed=true]{background:color-mix(in srgb,var(--p-blue) 16%,var(--surface));font-weight:700}'
      + '.xp-src{font-size:.86em;line-height:1.4;padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--sunk);display:flex;flex-direction:column;gap:.3em;margin:.3em 0}.xp-src[hidden]{display:none}'
      + '.xp-cite{font-size:.9em;color:var(--ink-2)}.xp-msg{color:var(--warn)}'
      + '.xp-rp{min-height:25em}.xp-tw{overflow-x:auto}.xp-t{border-collapse:collapse;font:12.5px/1.35 var(--mono);width:100%;margin:.3em 0}'
      + '.xp-t th{font:600 11.5px var(--ui);color:var(--ink-2);text-align:right;padding:.2em .5em;border-bottom:1px solid var(--line)}.xp-t td{text-align:right;padding:.18em .5em;border-bottom:1px solid color-mix(in srgb,var(--line) 60%,transparent)}'
      + '.xp-t td.off{color:transparent}.xp-t td.hi{background:color-mix(in srgb,var(--p-gold) 22%,transparent)}.xp-t td.sh{background:color-mix(in srgb,var(--p-teal) 18%,transparent)}'
      + '.xp-say{min-height:4.4em;margin:.4em 0 0;font-size:.95em}.xp-say b{color:var(--ink)}'
      + '.xp-guess{min-height:19em}.xp-guess .pg-guess{padding:.6em .4em}.xp-verdict{text-align:center;margin:.4em 0 0;min-height:3.2em}'
      + '.xp-guess .btn:disabled{opacity:.5;cursor:default}.xp-guess .btn[aria-pressed=true]{opacity:1;background:color-mix(in srgb,var(--c) 18%,var(--surface));font-weight:700}'
      + '.xp-verdict b.ok{color:var(--good)}.xp-verdict b.no{color:var(--warn)}'
      + '@media (max-width:760px){.pg-stage.xp-c,.pg-stage.xp-m2{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}.pg-stage.xp-m,.pg-stage.xp-l{grid-template-rows:auto}'
      + '.pg-stage>.pg-cv.xp-cv{min-height:0;height:70vw}.pg-stage>.pg-cv.xp-big{min-height:0;height:86vw}}'
      + '.pg-stage>.pg-cv.xp-vers{grid-column:1/-1}.pg-stage.xp-c.xp-withcmp{grid-template-rows:minmax(0,1fr) minmax(0,1fr) 9.8em}@media (min-width:761px){.pg-lab.pg-grow.xp-scn{--pg-h:max(43em,min(calc(100vh - 6em),55em))}}'
      + '@media (max-width:760px){.pg-stage.xp-c.xp-withcmp{grid-template-rows:auto}.pg-stage>.pg-cv.xp-vers{min-height:0;height:12.5em}.xp-scn .pg-insp{min-height:591px!important}}'   // the kit sets its own, by the text shown
      + '.pg-note.xp-n3{min-height:4.35em}.xp-run .pg-runinfo{flex-basis:100%;min-height:2.9em}@media (max-width:760px){.xp-run .pg-runinfo{min-height:1.4em}}';   // room for the longest text of every model
    document.head.appendChild(s);
  }

  PG.register('explain', function (body, api) {
    const Q = api.params, HAS_DATA = !!(PG.data && window.PGA.data);
    const num = (v, lo, hi, d) => { const x = +v; return v != null && v !== '' && isFinite(x) ? Math.max(lo, Math.min(hi, x)) : d; };
    const isExt = d => d === 'own' || SAMPLES.some(s => s.id === d);
    const st = {
      mx: MIXES.some(m => m[0] === Q.mx) ? Q.mx : 'classic',
      d: HAS_DATA && isExt(Q.d) ? Q.d : 'made',
      copy: Q.cp === '1', leak: Q.lk === '1',
      mdl: A.MODELS[Q.m] ? Q.m : 'boost', k: Math.round(num(Q.k, 1, 40, 10)),
      row: Math.round(num(Q.row, 0, 1e4, 0)), f: Math.round(num(Q.f, 0, 9, 0)), fs: 0,
      ds: Math.round(num(Q.ds, 0, 999, 0)), pr: Q.pr === 'train' ? 'train' : 'test', tg: Q.tg === '1', scn: null, sv: -1,
      w: Q.w != null && isFinite(+Q.w) ? num(Q.w, 0.1, 6, 1.5) : null, ns: Math.round(num(Q.ns, 50, 600, 300)), lseed: 23,
      rev: -1, guess: null, gq: ['top', 'copy', 'agree'].includes(Q.gq) ? Q.gq : 'top', score: [0, 0]
    };
    let LINKP = isExt(st.d) ? { row: Q.row != null ? st.row : null, f: Q.f != null ? st.f : null } : null; // a shared link's row and feature, kept for the first table it loads
    let D = null, m = null, nrep = NREP0, P = null, PT = null, BG = null, E = {}, EXT = null, extMsg = '', dead = false, playT = 0, replayT = 0, loading = '';
    let scBar = null, VER = null, verKey = '', vers = null;   // scenarios: the bar, the numbers of every version, and the chart that compares them
    const curS = () => (st.scn ? A.scenario(st.scn) : null), withCmp = () => !!st.scn && st.mx === 'classic';
    let seen = !!api.finished;   // this scenario has had a full run in Classic: from then on it shows the finished model
    const waits = () => st.mx === 'classic' && !seen;

    /* ---------- layout and rail ---------- */
    const L = PG.layout(body);
    const grow = PG.grow(body, { stick: st.mx === 'classic' });
    const modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    buildScen();

    const gRun = PG.ui.group(L.rail, 'Run · train, then shuffle', { run: true });
    const run = PG.runner(gRun, {
      playLabel: 'Run', stepLabel: 'Step', speeds: SPEEDS, speed: 1,
      step: () => {
        if (st.mx === 'guess' && st.guess == null) { guessNudge(); return false; }
        if (st.scn && st.mx !== 'guess' && m.done() && nrep >= NREP) { m = A.model(st.mdl, D, { k: st.k }); nrep = NREP0; derive(); }   // a finished scenario: Run shows it from the start again
        if (!m.done()) { m.train(m.chunk); derive(); return true; }
        if (nrep < NREP) { nrep++; derivePI(); return nrep < NREP; }
        return false;
      },
      reset: () => { seen = false; newModel(true); },
      toEnd: () => { if (st.mx === 'guess' && st.guess == null) { guessNudge(); return; } m.train(1e9); nrep = NREP; derive(); },
      draw: () => { if (st.scn && waits() && m.done() && nrep >= NREP) { seen = true; paintScen(); } drawAll(); paintRun(); insp.refresh(); if (st.mx === 'guess') reveal(); else if (diag) paintDiag(); },
      done: () => { paintRun(); reveal(); },
      visible: () => !!L.stage.offsetParent
    });
    run.el.classList.add('xp-run');
    const met = PG.ui.metrics(gRun, ['Test R²', 'Test MSE', 'Shuffles']);
    const runNote = PG.ui.note(gRun, '');

    const gModel = PG.ui.group(L.rail, 'Model');
    const segM = PG.ui.seg(gModel, { label: '', value: st.mdl, options: [['linear', 'Linear', 'Ridge regression trained by gradient descent'], ['boost', 'Trees', 'Boosted depth-2 regression trees, one tree per step'], ['knn', 'k-NN', 'k-nearest neighbors: the average of the k closest training rows']], onChange: v => { st.mdl = v; newModel(); } });
    const sK = PG.ui.slider(gModel, { label: 'Neighbors k', min: 1, max: 40, value: st.k, onChange: v => { st.k = v; newModel(); } });
    const modelNote = PG.ui.note(gModel, '');

    const gData = PG.ui.group(L.rail, 'Data');
    let selData = null;
    if (HAS_DATA) selData = PG.ui.select(gData, { label: 'Table', value: st.d, options: [['made', 'Made-up: y = 3x₁ + 2x₁x₂ + noise']].concat(SAMPLES.map(s => [s.id, s.name]), [['own', 'Your data (paste or upload)…']]), onChange: v => pickData(v) });
    const chkCopy = PG.ui.check(gData, { label: 'Add a near-copy of x₁', value: st.copy, onChange: v => { st.copy = v; newData(); } });
    const chkLeak = PG.ui.check(gData, { label: 'Add a leaky column (section 4.14)', value: st.leak, onChange: v => { st.leak = v; newData(); } });
    const bNew = PG.ui.buttons(gData, [{ label: 'New table', title: 'Draw another table by the same rule', onClick: () => newTable() }]);
    const srcCard = PG.el(gData, 'div', 'xp-src'); srcCard.hidden = true;
    if (HAS_DATA) PG.ui.buttons(gData, [{ label: 'Your data…', primary: true, title: 'Paste or upload a table with a number to predict', onClick: () => openData() }]);

    const gGlob = PG.ui.group(L.rail, 'Global · the whole model');
    const selF = PG.ui.select(gGlob, { label: 'Partial dependence of', value: '0', options: [['0', 'x₁']], onChange: v => { st.f = +v; derivePD(); save(); drawAll(); insp.refresh(); } });
    const segPr = PG.ui.seg(gGlob, { label: 'Shuffle the', value: st.pr, options: [['test', 'Held-out rows', 'Rows the model has not seen'], ['train', 'Training rows', 'Rows the model was trained on']], onChange: v => { st.pr = v; derivePI(); save(); drawAll(); insp.refresh(); if (diag) paintDiag(); } });
    const chkTg = PG.ui.check(gGlob, { label: 'Shuffle x₁ and its copy together', value: st.tg, onChange: v => { st.tg = v; derivePI(); save(); drawAll(); insp.refresh(); if (diag) paintDiag(); } });
    PG.ui.note(gGlob, 'Bars: the rise in error when a column is shuffled; dots are single shuffles. Click a bar or a curve.');

    const gA = PG.ui.group(L.rail, 'Shapley values', { ab: 'A', color: 'blue' });
    const sRow = PG.ui.slider(gA, { label: 'Row to explain (test set)', min: 1, max: 100, value: st.row + 1, onInput: v => { st.row = v - 1; deriveLocal(); save(); drawAll(); insp.refresh(); if (diag) paintDiag(); } });
    const aNote = PG.ui.note(gA, '');
    const gB = PG.ui.group(L.rail, 'LIME', { ab: 'B', color: 'purple' });
    const sW = PG.ui.slider(gB, { label: 'Kernel width', min: 0, max: 60, value: 1.5, map: i => +(0.1 * Math.pow(60, i / 60)).toPrecision(2), unmap: v => Math.round(60 * Math.log(v / 0.1) / Math.log(60)), fmt: v => v.toFixed(2), onInput: v => { st.w = v; deriveLIME(); save(); drawAll(); insp.refresh(); } });
    const sNs = PG.ui.slider(gB, { label: 'Samples', min: 50, max: 600, step: 50, value: st.ns, onInput: v => { st.ns = v; deriveLIME(); save(); drawAll(); insp.refresh(); } });
    PG.ui.buttons(gB, [{ label: 'New samples', title: 'Draw a new set of LIME samples', onClick: () => { st.lseed++; deriveLIME(); drawAll(); insp.refresh(); } }, { label: 'Default width', title: '0.75 √d, the lime package\'s default', onClick: () => { st.w = null; st.wUser = false; setW(); deriveLIME(); save(); drawAll(); insp.refresh(); } }]);
    const bNote = PG.ui.note(gB, '', 'xp-n3');

    /* ---------- stage ---------- */
    let cv = {}, diag = null, offs = [];
    function buildStage() {
      offs.forEach(f => f()); offs = [];
      [...L.stage.children].forEach(c => { if (!c.classList.contains('pgd-ov')) c.remove(); });
      const mx = st.mx;
      L.stage.className = 'pg-stage ' + (mx === 'classic' ? 'xp-c' : mx === 'lime' ? 'xp-l' : mx === 'guess' ? 'xp-m2' : 'xp-m') + (withCmp() ? ' xp-withcmp' : '');
      body.classList.toggle('xp-scn', withCmp());
      cv = {};
      const add = (key, label, big) => { cv[key] = PG.canvas(L.stage, { label, cls: big ? 'xp-big' : 'xp-cv' }); };
      if (mx === 'classic') { add('imp', 'Permutation importance'); add('pd', 'Partial dependence and ICE curves'); add('wf', 'Shapley waterfall'); add('cmp', 'Shapley and LIME compared'); }
      else if (mx === 'shap') add('wf', 'Shapley waterfall');
      else if (mx === 'perm') add('imp', 'Permutation importance');
      else if (mx === 'lime') { add('lime', 'LIME samples along one feature', true); add('cmp', 'Shapley and LIME compared'); }
      else { add('imp', 'Permutation importance'); add('pd', 'Partial dependence and ICE curves'); }
      vers = withCmp() ? PG.canvas(L.stage, { label: 'The versions of the scenario, compared', cls: 'xp-vers', passive: true }) : null;
      diag = null;
      if (mx === 'shap' || mx === 'perm' || mx === 'guess') {
        diag = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => { if (id && id.startsWith('xc') && id !== 'xcsum') insp.hover({ kind: 'coal', id: id.slice(2), mask: +id.slice(2) }); else if (!id) insp.hover(null); } });
        diag.addEventListener('click', onPanelBtn);
      }
      Object.entries(cv).forEach(([key, c]) => {
        offs.push(PG.pointer(c.el, { hover: p => insp.hover(pick(key, p)), leave: () => insp.hover(null), click: p => clickAt(key, p) }));
        PG.keys(c.el);
        const kd = e => onKey(key, e); c.el.addEventListener('keydown', kd); offs.push(() => c.el.removeEventListener('keydown', kd));
      });
    }
    function clickAt(key, p) {
      const s = pick(key, p);
      if (s && s.kind === 'ice') { st.row = s.i; sRow.set(st.row + 1, true); deriveLocal(); save(); }
      if (s && (s.kind === 'imp' || s.kind === 'phi' || s.kind === 'lime')) { st.fs = s.j; if (s.kind === 'imp' && D.names.length) { st.f = s.j; selF.set(String(s.j), true); derivePD(); save(); } }
      insp.toggle(s); drawAll(); if (diag) paintDiag();
    }
    // keyboard: arrows move between the items of a picture, Enter explains the one in focus
    const kbd = {};
    function onKey(key, e) {
      const items = (cv[key] && cv[key].hits || []).filter(h => h.sel && h.x0 != null);
      if (!items.length) return;
      const dl = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
      if (dl == null && e.key !== 'Enter' && e.key !== ' ') return;
      e.preventDefault();
      kbd[key] = Math.max(0, Math.min(items.length - 1, (kbd[key] == null ? -1 : kbd[key]) + (dl || 0)));
      const h = items[kbd[key]];
      clickAt(key, { x: (h.x0 + h.x1) / 2, y: (h.y0 + h.y1) / 2, sel: h.sel });
    }
    function pick(key, p) {
      if (p.sel) return p.sel;
      const hs = (cv[key] && cv[key].hits) || [];
      let best = null, bd = 1e9;
      hs.forEach(h => {
        if (h.line) { const dd = h.dist(p.x, p.y); if (dd < 6 && dd < bd) { bd = dd; best = h.sel; } return; }
        if (p.x >= h.x0 && p.x <= h.x1 && p.y >= h.y0 && p.y <= h.y1) { bd = 0; best = h.sel; }
      });
      return best;
    }

    /* ---------- data and model ---------- */
    const d = () => D.names.length;
    const isMade = () => st.d === 'made';
    function newData() {
      stopAll();
      if (isMade()) D = A.makeData({ seed: A.SEED(st.ds), copy: st.copy, leak: st.leak });
      else if (EXT) D = EXT.D;
      st.f = Math.min(st.f, d() - 1); st.fs = Math.min(st.fs, d() - 1);
      st.row = Math.min(st.row, D.Xte.length - 1);
      P = A.permIdx(D.Xte.length, NREP, 11); PT = A.permIdx(D.Xtr.length, NREP, 11);
      BG = A.background(D.Xtr, NBG, 17);
      selF.input.innerHTML = D.names.map((n, j) => `<option value="${j}">${esc(n)}</option>`).join(''); selF.set(String(st.f), true);
      sRow.input.max = String(D.Xte.length); sRow.set(st.row + 1, true);
      if (!st.wUser) st.w = null;   // the default width follows the number of features
      setW();
      m = null; insp.pin(null); st.rev = -1;   // the old model's numbers do not fit the new table: nothing draws until newModel
      newModel();
    }
    function setW() { if (st.w == null) st.w = +A.kernelWidth(d()).toPrecision(2); sW.set(st.w, true); }
    // the settings of the page under their names in the link
    const fNow = () => ({ d: 'made', ds: st.ds, cp: +st.copy, lk: +st.leak, m: st.mdl, k: st.k, row: st.row, f: st.f, w: st.wUser ? st.w : 0, ns: st.ns, pr: st.pr, tg: +st.tg });
    function newModel(fresh) {
      stopAll();
      const ready = !fresh && !!st.scn && st.mx !== 'guess' && isMade() && !waits();   // a scenario shows the finished model, in Classic after its first run
      m = ready ? A.world(fNow()).m : A.model(st.mdl, D, { k: st.k });
      nrep = ready ? NREP : NREP0; st.guess = null; st.rev = -1;
      derive(); syncRail(); save(); drawAll(); paintRun(); insp.refresh(); if (diag) paintDiag();
    }
    const onTrain = () => st.pr === 'train', pair = () => (isMade() && st.copy && st.tg ? [0, 3] : null), shX = () => (onTrain() ? D.Xtr : D.Xte), shY = () => (onTrain() ? D.ytr : D.yte), rowsN = () => (onTrain() ? 'training' : 'held-out');
    function derivePI() {
      E.pi = isMade() && nrep === NREP && m === A.world(fNow()).m ? A.importance(fNow()) : A.permImportance(m, shX(), shY(), (onTrain() ? PT : P).slice(0, nrep), pair());
      E.mse = onTrain() ? A.mse(m, D.Xte, D.yte) : E.pi.base; E.r2 = A.r2(m, D.Xte, D.yte);
    }
    function derivePD() { E.grid = A.pdGrid(D.Xte, st.f, 25); E.pd = A.pd(m, D.Xte, st.f, E.grid); E.dec = A.deciles(D.Xte, st.f); }
    function deriveLIME() {
      const x = D.Xte[st.row];
      E.U = (E.Ukey === `${st.ns}/${d()}/${st.lseed}`) ? E.U : A.limeDraw(st.ns, d(), st.lseed); E.Ukey = `${st.ns}/${d()}/${st.lseed}`;
      E.li = A.lime(m, x, D, { U: E.U, width: st.w || A.kernelWidth(d()) });
      ['beta', 'contrib'].forEach(k => { E.li[k] = E.li[k].map(v => (Math.abs(v) < 1e-9 ? 0 : v)); });   // an untrained model is flat: 0, not a rounding rest
    }
    function deriveLocal() { E.S = A.shapley(m, D.Xte[st.row], BG); E.orders = null; deriveLIME(); }
    function derive() { derivePI(); derivePD(); deriveLocal(); }
    function stopAll() { run.stop(); clearTimeout(playT); stopReplay(); }
    function setMix(v) {
      stopAll(); st.mx = v; st.rev = -1; st.guess = null; modeBar.set(v); grow.stick(v === 'classic');
      insp.pin(null); buildStage(); newModel();
    }

    /* ---------- rail ---------- */
    function syncRail() {
      sK.el.hidden = st.mdl !== 'knn';
      chkCopy.el.hidden = chkLeak.el.hidden = bNew.el.hidden = !isMade(); chkTg.el.hidden = !(isMade() && st.copy);
      modelNote.innerHTML = st.mdl === 'linear' ? `A straight-line model, ŷ = b + Σ w<sub>j</sub> x<sub>j</sub>, fitted by gradient descent (${m.steps} steps) with a small ridge penalty. ${isMade() ? 'It cannot see the product x₁x₂.' : 'It cannot see products or bends.'}`
        : st.mdl === 'boost' ? `Starts from the average of y; each step adds a depth-2 tree fitted to what is still wrong, shrunk by ${m.rate}. ${m.steps} trees in all.`
          : 'Predicts the average y of the k nearest training rows (distances in standard units). Nothing to train: Step only stores the rows.';
      aNote.innerHTML = `Background: ${BG.length} training rows. Each value is the fair share of the prediction minus the average prediction, over all ${1 << d()} coalitions.`;
      paintSrc();
    }
    function paintSrc() {
      const own = !isMade() && EXT;
      srcCard.hidden = !own && !extMsg && !loading;
      if (loading) { srcCard.innerHTML = `<span>Loading ${esc(loading)}…</span>`; return; }
      if (!own) { srcCard.innerHTML = extMsg ? `<span class="xp-msg">${esc(extMsg)}</span>` : ''; extMsg = ''; return; }
      const M = EXT.meta;
      srcCard.innerHTML = `<span><b>${esc(M.name)}</b>: predict “${esc(EXT.target)}” from ${D.names.map(n => `“${esc(n)}”`).join(', ')}. ${D.Xtr.length} rows to train on, ${D.Xte.length} held out. The features are in standard units (0 = the column's mean, 1 = one standard deviation).</span>`
        + (D.notes || []).concat(EXT.notes || []).map(n => `<span class="xp-msg">${esc(n)}</span>`).join('')
        + (M.cite ? `<span class="xp-cite">${M.cite}</span>` : '') + (extMsg ? `<span class="xp-msg">${esc(extMsg)}</span>` : '');
      extMsg = '';
    }
    function paintRun() {
      if (!m) return;
      met.set(m.it ? F(E.r2, 3) : '–', F(E.mse, 3), `${nrep} of ${NREP}`);
      const what = m.kind === 'boost' ? `${m.it} of ${m.steps} trees` : m.kind === 'linear' ? `${m.it} of ${m.steps} gradient steps` : (m.it ? 'rows stored' : 'not stored yet');
      run.info(!m.done() ? `Training: ${what}.` : nrep < NREP ? `Trained. Shuffles: ${nrep} of ${NREP}.` : `Done: ${NREP} shuffles each.`);
      runNote.innerHTML = 'Run trains the model, then shuffles each held-out column again and again. Test R² is the coefficient of determination on the held-out rows (1 is perfect, 0 is no better than the mean); MSE is the mean squared error.';
      bNote.innerHTML = E.li && !E.li.ok ? `<b>Too few samples count</b> (about ${F(E.li.ess, 1)}): a line through ${d()} features needs at least ${d() + 1}. Widen the kernel or draw more samples.` : E.li ? `${F(E.li.ess, 0)} of ${st.ns} samples count (effective number); weighted R² of the line ${F(E.li.r2, 2)}.` : '';
    }

    /* ---------- drawing ---------- */
    function drawAll() { if (!m) return; drawVers(); drawImp(); drawPD(); drawWF(); drawCmp(); drawLime(); }
    // a label that fits: shortened with an ellipsis when a long column name would run off the canvas
    const fitText = (ctx, C, s, maxW, size, bold) => { ctx.font = `${bold ? 700 : 600} ${size}px ${C.font}`; if (ctx.measureText(s).width <= maxW) return s; let t = s; while (t.length > 1 && ctx.measureText(t + '…').width > maxW) t = t.slice(0, -1); return t + '…'; };
    const head = (ctx, C, t, x, y) => PG.text(ctx, t, x, y, { C, size: 12, bold: true, color: C.ink2 });
    // round values between lo and hi, about n of them
    function yTicks(lo, hi, n) { const raw = (hi - lo) / n || 1, e = Math.pow(10, Math.floor(Math.log10(raw))), s = [1, 2, 5, 10].map(q => q * e).find(q => q >= raw * 0.999), out = []; for (let v = Math.ceil(lo / s - 1e-9) * s; v <= hi + 1e-9; v += s) out.push(+v.toPrecision(10) || 0); return out; }
    const tick = v => String(v).replace('-', '−');
    const grid = (ctx, C, x0, y0, x1, y1) => { ctx.strokeStyle = PG.rgba(C.line, 0.6); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); };
    function axisLine(ctx, C, x0, y0, x1, y1) { ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); }
    function drawImp() {
      const c = cv.imp; if (!c || !c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), pi = E.pi, n = d(), a = insp.active();
      ctx.clearRect(0, 0, w, h); c.hits = [];
      head(ctx, C, 'Permutation importance', 10, 14);
      { ctx.font = `700 12px ${C.font}`; const hw = ctx.measureText('Permutation importance').width + 24, tm = `${onTrain() ? 'training' : 'test'} MSE ${F(pi.base, 3)}`, t1 = tm + ' · rise when shuffled', t2 = tm;
        ctx.font = `600 11px ${C.font}`; const t = ctx.measureText(t1).width + hw < w - 10 ? t1 : ctx.measureText(t2).width + hw < w - 10 ? t2 : '';
        if (t) PG.text(ctx, t, w - 10, 14, { C, size: 11, align: 'right', color: C.ink2 }); }
      const lab = Math.min(160, Math.max(104, w * 0.3)), x0 = lab + 8, x1 = w - 56, top = 30, rowH = Math.min(96, (h - top - 40) / n);
      let mx = 1e-9; pi.imp.forEach(a2 => a2.forEach(v => (mx = Math.max(mx, v)))); mx *= 1.08;
      let mn = 0; pi.imp.forEach(a2 => a2.forEach(v => (mn = Math.min(mn, v))));
      const X = v => x0 + (x1 - x0) * (v - mn) / (mx - mn);
      if (!(mx > 1e-6)) mx = 1;   // untrained: nothing rises, so any scale will do
      yTicks(mn, mx, 4).forEach(v => { if (v) grid(ctx, C, X(v), top - 4, X(v), top + n * rowH); PG.text(ctx, tick(v), X(v), top + n * rowH + 10, { C, size: 11, align: 'center', color: C.ink2 }); });
      ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(X(0), top - 4); ctx.lineTo(X(0), top + n * rowH); ctx.stroke();
      for (let j = 0; j < n; j++) {
        const y = top + j * rowH, yc = y + rowH * 0.42, on = a && a.kind === 'imp' && a.j === j, bh = Math.min(26, rowH * 0.46);
        ctx.fillStyle = PG.rgba(C.teal, on ? 0.95 : 0.7); ctx.fillRect(X(Math.min(0, pi.mean[j])), yc - bh / 2, Math.abs(X(pi.mean[j]) - X(0)), bh);
        if (on) { ctx.strokeStyle = C.gold; ctx.lineWidth = 2.5; ctx.strokeRect(X(Math.min(0, pi.mean[j])) - 2, yc - bh / 2 - 2, Math.abs(X(pi.mean[j]) - X(0)) + 4, bh + 4); }
        const lo = Math.min(...pi.imp[j]), hi = Math.max(...pi.imp[j]);
        ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(X(lo), yc); ctx.lineTo(X(hi), yc); ctx.moveTo(X(lo), yc - 4); ctx.lineTo(X(lo), yc + 4); ctx.moveTo(X(hi), yc - 4); ctx.lineTo(X(hi), yc + 4); ctx.stroke();
        pi.imp[j].forEach((v, r) => { ctx.beginPath(); ctx.arc(X(v), yc + bh / 2 + 6 + ((r * 7) % 5) - 2, 2.4, 0, 7); ctx.fillStyle = C.ink2; ctx.fill(); });
        PG.text(ctx, fitText(ctx, C, D.names[j], lab - 6, 12.5, true), lab, yc - (D.role[j] ? 6 : 0), { C, size: 12.5, bold: true, align: 'right' });
        if (D.role[j]) PG.text(ctx, fitText(ctx, C, pair() && pair().includes(j) ? 'shuffled together' : D.role[j], lab - 6, 11, false), lab, yc + 8, { C, size: 11, align: 'right', color: C.ink2 });
        PG.text(ctx, F(pi.mean[j], 2), x1 + 6, yc, { C, size: 11.5, bold: true });
        c.hits.push({ x0: 0, x1: w, y0: y, y1: y + rowH, sel: { kind: 'imp', id: 'i' + j, j } });
      }
      if (!m.it && st.mx !== 'guess') PG.waitTag(ctx, ['Not trained yet: press Run', 'Press Run'], (x0 + x1) / 2, top + n * rowH / 2, C);
      PG.text(ctx, ['— min to max of the shuffles · • one shuffle', '— min to max · • one shuffle', '— range · • one shuffle'], x0, h - 9, { C, size: 11, color: C.ink2 });
      c.el.setAttribute('aria-label', 'Permutation importance: ' + D.names.map((nm, j) => `${nm} ${F(pi.mean[j], 2)}`).join(', ') + `, from ${nrep} shuffles each. Arrow keys move between features; Enter explains one.`);
    }
    function drawPD() {
      const c = cv.pd; if (!c || !c.visible()) return;
      { const C = PG.col(); PG.key(c).set([{ s: 'tick', stroke: C.ink2, lw: 1.6, t: 'between two ticks: a tenth of the rows' }]); }
      const { ctx, w, h } = c.fit(), C = PG.col(), R = E.pd, a = insp.active();
      ctx.clearRect(0, 0, w, h); c.hits = [];
      const b = { l: 46, r: w - 12, t: w > 330 ? 48 : 30, b: h - 34 };
      let lo = Infinity, hi = -Infinity; R.ice.forEach(cu => cu.forEach(v => { lo = Math.min(lo, v); hi = Math.max(hi, v); }));
      if (!(hi - lo > 1e-9)) { lo -= 1; hi += 1; }
      const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
      const g = R.grid, X = z => b.l + (b.r - b.l) * (z - g[0]) / (g[g.length - 1] - g[0]), Y = v => b.t + (b.b - b.t) * (hi - v) / (hi - lo);
      axisLine(ctx, C, b.l, b.b, b.r, b.b); axisLine(ctx, C, b.l, b.t, b.l, b.b);
      head(ctx, C, `Prediction as ${D.names[st.f]} varies`, 10, 14);
      yTicks(lo, hi, 5).forEach(v => { grid(ctx, C, b.l, Y(v), b.r, Y(v)); PG.text(ctx, tick(v), b.l - 5, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); });
      yTicks(g[0], g[g.length - 1], 5).forEach(v => PG.text(ctx, tick(v), X(v), b.b + 12, { C, size: 11, align: 'center', color: C.ink2 }));
      const line = (cu, col, lw, dash) => { ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []); ctx.beginPath(); cu.forEach((v, i) => (i ? ctx.lineTo(X(g[i]), Y(v)) : ctx.moveTo(X(g[i]), Y(v)))); ctx.stroke(); ctx.restore(); };
      R.ice.forEach(cu => line(cu, PG.rgba(C.slate, 0.28), 1));
      line(R.ice[st.row], C.purple, 2.4, [6, 3]);
      line(R.pd, C.orange, 3.2);
      if (a && a.kind === 'pd') { ctx.beginPath(); ctx.arc(X(g[a.g]), Y(R.pd[a.g]), 5, 0, 7); ctx.fillStyle = C.orange; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 2; ctx.stroke(); }
      if (a && a.kind === 'ice' && a.i !== st.row) line(R.ice[a.i], C.ink, 1.8);
      E.dec.forEach(v => { if (v >= g[0] && v <= g[g.length - 1]) { ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(X(v), b.b); ctx.lineTo(X(v), b.b - 6); ctx.stroke(); } });
      PG.text(ctx, D.names[st.f] + ' →', b.r, b.b + 24, { C, size: 11, align: 'right', color: C.ink2 });
      // legend: thick = PD, thin = ICE, dashed = the row being explained
      let lx = 12; const ly = 33;
      if (w > 330) {
        [['partial dependence', C.orange, 3.2, []], ['ICE, one per row', PG.rgba(C.slate, 0.6), 1.2, []], [`row ${st.row + 1}`, C.purple, 2.4, [6, 3]]].forEach(([t, col, lw, dash]) => {
          ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(lx + 16, ly); ctx.stroke(); ctx.restore();
          PG.text(ctx, t, lx + 20, ly, { C, size: 11, halo: true }); ctx.font = `600 11px ${C.font}`; lx += 30 + ctx.measureText(t).width;
        });
      }
      g.forEach((z, i) => c.hits.push({ line: true, x0: X(z) - 1, x1: X(z) + 1, y0: Y(R.pd[i]) - 1, y1: Y(R.pd[i]) + 1, sel: { kind: 'pd', id: 'g' + i, g: i }, dist: (px, py) => Math.hypot(px - X(z), py - Y(R.pd[i])) - 2 }));
      R.ice.forEach((cu, i) => c.hits.push({ line: true, sel: { kind: 'ice', id: 'r' + i, i }, dist: (px, py) => { const t = (px - b.l) / (b.r - b.l) * (g.length - 1); if (t < 0 || t > g.length - 1) return 99; const k = Math.min(g.length - 2, Math.floor(t)), f = t - k; return Math.abs(Y(cu[k] + (cu[k + 1] - cu[k]) * f) - py) + 1; } }));
      c.el.setAttribute('aria-label', `Partial dependence on ${D.names[st.f]}: from ${F(R.pd[0], 2)} to ${F(R.pd[R.pd.length - 1], 2)} across the grid, with ${R.ice.length} ICE curves. Arrow keys move along the curve; click a thin curve to explain that row.`);
    }
    function drawWF() {
      const c = cv.wf; if (!c || !c.visible()) return;
      { const C = PG.col(); PG.key(c).set([{ s: 1, r: 5.2, fill: PG.rgba(C.blue, 0.85), t: 'raises the prediction' }, { s: 1, r: 5.2, fill: PG.rgba(C.blue, 0.14), stroke: C.blue, dash: '3 2', t: 'lowers it' }]); }
      const { ctx, w, h } = c.fit(), C = PG.col(), S = E.S, n = d(), a = insp.active(), x = D.Xte[st.row];
      ctx.clearRect(0, 0, w, h); c.hits = [];
      PG.abBadge(ctx, 'A', 8, 14, C.blue, `Shapley values · row ${st.row + 1}`, { C, size: 12 });
      const ord = S.phi.map((_, j) => j).sort((p, q) => Math.abs(S.phi[q]) - Math.abs(S.phi[p]) || p - q);
      const rows = [{ kind: 'base' }].concat(ord.map(j => ({ kind: 'phi', j })), [{ kind: 'fx' }]);
      const lab = Math.min(150, Math.max(84, w * 0.27)), x0 = lab + 10, x1 = w - 58, top = 32, rowH = Math.min(64, (h - top - 12) / rows.length);
      let cum = S.base, lo = S.base, hi = S.base; ord.forEach(j => { cum += S.phi[j]; lo = Math.min(lo, cum); hi = Math.max(hi, cum); });
      if (!(hi - lo > 1e-9)) { lo -= 1; hi += 1; }
      const pad = (hi - lo) * 0.08, X = v => x0 + (x1 - x0) * (v - lo + pad) / (hi - lo + 2 * pad);
      cum = S.base;
      rows.forEach((r, k) => {
        const y = top + k * rowH, yc = y + rowH / 2, bh = Math.min(24, rowH * 0.62);
        const sel = r.kind === 'phi' ? { kind: 'phi', id: 'p' + r.j, j: r.j } : { kind: r.kind, id: r.kind };
        const on = a && a.kind === sel.kind && (sel.kind !== 'phi' || a.j === r.j);
        if (r.kind === 'phi') {
          const v = S.phi[r.j], a0 = X(Math.min(cum, cum + v)), a1 = X(Math.max(cum, cum + v));
          ctx.save();
          if (v >= 0) { ctx.fillStyle = PG.rgba(C.blue, 0.85); ctx.fillRect(a0, yc - bh / 2, Math.max(1, a1 - a0), bh); }
          else { ctx.fillStyle = PG.rgba(C.blue, 0.14); ctx.fillRect(a0, yc - bh / 2, Math.max(1, a1 - a0), bh); ctx.setLineDash([4, 3]); ctx.strokeStyle = C.blue; ctx.lineWidth = 1.6; ctx.strokeRect(a0, yc - bh / 2, Math.max(1, a1 - a0), bh); }
          ctx.restore();
          // the arrow shows the direction; the sign is printed too
          const tip = X(cum + v); ctx.fillStyle = C.ink; ctx.beginPath(); ctx.moveTo(tip, yc); ctx.lineTo(tip - Math.sign(v || 1) * 6, yc - 5); ctx.lineTo(tip - Math.sign(v || 1) * 6, yc + 5); ctx.closePath(); ctx.fill();
          if (k < rows.length - 1) { ctx.strokeStyle = PG.rgba(C.ink2, 0.6); ctx.lineWidth = 1; ctx.setLineDash([2, 2]); ctx.beginPath(); ctx.moveTo(tip, yc + bh / 2); ctx.lineTo(tip, yc + rowH - bh / 2); ctx.stroke(); ctx.setLineDash([]); }
          { const tail = ` = ${F(x[r.j], 2)}`; ctx.font = `700 12px ${C.font}`; PG.text(ctx, fitText(ctx, C, D.names[r.j], lab - 6 - ctx.measureText(tail).width, 12, true) + tail, lab, yc, { C, size: 12, bold: on, align: 'right' }); }
          PG.text(ctx, (v >= 0 ? '+' : '') + F(v, 2), x1 + 6, yc, { C, size: 11.5, bold: true, color: C.blue });
          cum += v;
        } else {
          const v = r.kind === 'base' ? S.base : S.fx;
          ctx.strokeStyle = PG.rgba(C.ink2, 0.5); ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(v), top); ctx.lineTo(X(v), top + rows.length * rowH); ctx.stroke(); ctx.setLineDash([]);
          ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(X(v), yc, 5.5, 0, 7); ctx.fill();
          PG.text(ctx, r.kind === 'base' ? 'E f (average)' : 'f(x) (this row)', lab, yc, { C, size: 12, bold: true, align: 'right' });
          PG.text(ctx, F(v, 2), x1 + 6, yc, { C, size: 11.5, bold: true });
        }
        if (on) { ctx.strokeStyle = C.gold; ctx.lineWidth = 2; ctx.strokeRect(2, y + 1, w - 4, rowH - 2); }
        c.hits.push({ x0: 0, x1: w, y0: y, y1: y + rowH, sel });
      });
      c.el.setAttribute('aria-label', `Shapley waterfall for test row ${st.row + 1}: from the average prediction ${F(S.base, 2)} to ${F(S.fx, 2)}; ` + ord.map(j => `${D.names[j]} ${(S.phi[j] >= 0 ? 'plus ' : 'minus ') + F(Math.abs(S.phi[j]), 2)}`).join(', ') + '. Arrow keys move between rows; Enter explains one.');
    }
    function drawCmp() {
      const c = cv.cmp; if (!c || !c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), S = E.S, li = E.li, n = d(), a = insp.active();
      ctx.clearRect(0, 0, w, h); c.hits = [];
      PG.abBadge(ctx, 'A', 8, 14, C.blue, 'Shapley', { C, size: 11.5 });
      PG.abBadge(ctx, 'B', 96, 14, C.purple, 'LIME (dashed)', { C, size: 11.5 });
      const lab = Math.min(120, Math.max(60, w * 0.2)), x0 = lab + 46, x1 = w - 46, top = 32, rowH = Math.min(96, (h - top - 22) / n);
      let mx = 1e-9; for (let j = 0; j < n; j++) mx = Math.max(mx, Math.abs(S.phi[j]), li.ok ? Math.abs(li.contrib[j]) : 0);
      mx *= 1.1;
      const X = v => (x0 + x1) / 2 + (x1 - x0) / 2 * v / mx;
      axisLine(ctx, C, X(0), top - 4, X(0), top + n * rowH);
      for (let j = 0; j < n; j++) {
        const y = top + j * rowH, yc = y + rowH / 2, bh = Math.min(20, rowH * 0.32);
        const onA = a && a.kind === 'phi' && a.j === j, onB = a && a.kind === 'lime' && a.j === j;
        const va = S.phi[j], vb = li.contrib[j];
        ctx.fillStyle = PG.rgba(C.blue, 0.85); ctx.fillRect(Math.min(X(0), X(va)), yc - bh - 1, Math.abs(X(va) - X(0)), bh);
        // no bar for B when too few samples carry weight: there is no fit to show
        if (li.ok) { ctx.save(); ctx.fillStyle = PG.rgba(C.purple, 0.16); ctx.fillRect(Math.min(X(0), X(vb)), yc + 1, Math.abs(X(vb) - X(0)), bh);
        ctx.setLineDash([4, 3]); ctx.strokeStyle = C.purple; ctx.lineWidth = 1.6; ctx.strokeRect(Math.min(X(0), X(vb)), yc + 1, Math.abs(X(vb) - X(0)), bh); ctx.restore(); }
        if (onA || onB) { ctx.strokeStyle = C.gold; ctx.lineWidth = 2; ctx.strokeRect(2, onA ? yc - bh - 3 : yc - 1, w - 4, bh + 4); }
        PG.text(ctx, fitText(ctx, C, D.names[j], lab - 6, 12, true), lab, yc, { C, size: 12, bold: true, align: 'right' });
        PG.text(ctx, (va >= 0 ? '+' : '') + F(va, 2), va >= 0 ? Math.max(X(va), X(0)) + 4 : Math.min(X(va), X(0)) - 4, yc - bh / 2 - 1, { C, size: 11, align: va >= 0 ? 'left' : 'right', color: C.blue, halo: true });
        if (!li.ok) PG.text(ctx, 'no fit', X(0) + 4, yc + bh / 2 + 1, { C, size: 11, color: C.purple, halo: true });
        else PG.text(ctx, (vb >= 0 ? '+' : '') + F(vb, 2), vb >= 0 ? Math.max(X(vb), X(0)) + 4 : Math.min(X(vb), X(0)) - 4, yc + bh / 2 + 1, { C, size: 11, align: vb >= 0 ? 'left' : 'right', color: C.purple, halo: true });
        c.hits.push({ x0: 0, x1: w, y0: y, y1: yc, sel: { kind: 'phi', id: 'p' + j, j } });
        c.hits.push({ x0: 0, x1: w, y0: yc, y1: y + rowH, sel: { kind: 'lime', id: 'l' + j, j } });
      }
      PG.text(ctx, !li.ok ? `width ${F(li.width, 2)} · only ${F(li.ess, 1)} samples count: too few for this line` : w > 420 ? `width ${F(li.width, 2)} · ${F(li.ess, 0)} samples count · line ${F(li.local, 2)}, model ${F(li.fx, 2)} at the row` : `width ${F(li.width, 2)} · ${F(li.ess, 0)} samples count`, 10, h - 9, { C, size: 11, color: C.ink2 });
      c.el.setAttribute('aria-label', !li.ok ? 'Shapley values (A, solid blue) per feature: ' + D.names.map((nm, j) => `${nm} ${F(S.phi[j], 2)}`).join('; ') + '. LIME (B) has no fit: too few samples count.'
        : 'Shapley values (A, solid blue) and LIME contributions (B, dashed purple) per feature: ' + D.names.map((nm, j) => `${nm} ${F(S.phi[j], 2)} and ${F(li.contrib[j], 2)}`).join('; ') + '.');
    }
    function drawLime() {
      const c = cv.lime; if (!c || !c.visible()) return;
      { const C = PG.col(); PG.key(c).set([{ s: 0, r: 5.5, fill: C.ink, stroke: C.surface, t: `row ${st.row + 1}, the one explained` }, { s: 0, r: 4.2, fill: PG.rgba(C.purple, 0.7), t: 'made-up row' }]); }
      const { ctx, w, h } = c.fit(), C = PG.col(), li = E.li, j = st.fs, x = D.Xte[st.row], a = insp.active();
      ctx.clearRect(0, 0, w, h); c.hits = [];
      const b = { l: 50, r: w - 14, t: 34, b: h - 34 };
      const zs = li.Zs.map(z => z[j]);
      let zlo = Math.min(...zs, x[j]), zhi = Math.max(...zs, x[j]), lo = Math.min(...li.ys, li.fx), hi = Math.max(...li.ys, li.fx);
      const pz = (zhi - zlo) * 0.04 || 1, py = (hi - lo) * 0.06 || 1; zlo -= pz; zhi += pz; lo -= py; hi += py;
      const X = z => b.l + (b.r - b.l) * (z - zlo) / (zhi - zlo), Y = v => b.t + (b.b - b.t) * (hi - v) / (hi - lo);
      axisLine(ctx, C, b.l, b.b, b.r, b.b); axisLine(ctx, C, b.l, b.t, b.l, b.b);
      yTicks(lo, hi, 5).forEach(v => { grid(ctx, C, b.l, Y(v), b.r, Y(v)); PG.text(ctx, tick(v), b.l - 5, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); });
      yTicks(zlo, zhi, 6).forEach(v => PG.text(ctx, tick(v), X(v), b.b + 12, { C, size: 11, align: 'center', color: C.ink2 }));
      PG.abBadge(ctx, 'B', 8, 14, C.purple, `LIME around row ${st.row + 1}, seen along ${D.names[j]}`, { C, size: 12 });
      // the kernel: how fast the weight falls with distance (in standard units, all features)
      li.Zs.forEach((z, i) => { const wt = li.w[i]; ctx.beginPath(); ctx.arc(X(z[j]), Y(li.ys[i]), 1.6 + 4 * wt, 0, 7); ctx.fillStyle = PG.rgba(C.purple, 0.12 + 0.7 * wt); ctx.fill(); });
      // the row's own ICE curve: how the model really moves along this feature (dashed)
      const g = []; for (let k = 0; k <= 60; k++) g.push(zlo + (zhi - zlo) * k / 60);
      ctx.save(); ctx.strokeStyle = C.teal; ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.beginPath(); g.forEach((z, k) => { const t = x.slice(); t[j] = z; const v = m.predict(t); k ? ctx.lineTo(X(z), Y(v)) : ctx.moveTo(X(z), Y(v)); }); ctx.stroke(); ctx.restore();
      // LIME's line along this feature, through the row: local + β_j (z − x_j)
      if (li.ok) { ctx.save(); ctx.beginPath(); ctx.rect(b.l, b.t, b.r - b.l, b.b - b.t); ctx.clip();
      ctx.strokeStyle = C.purple; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(X(zlo), Y(li.local + li.beta[j] * (zlo - x[j]))); ctx.lineTo(X(zhi), Y(li.local + li.beta[j] * (zhi - x[j]))); ctx.stroke(); ctx.restore(); }
      ctx.beginPath(); ctx.arc(X(x[j]), Y(li.fx), 6, 0, 7); ctx.fillStyle = C.ink; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 2; ctx.stroke();
      PG.text(ctx, D.names[j] + ' →', b.r, b.b + 24, { C, size: 11, align: 'right', color: C.ink2 });
      let lx = b.l + 8, ly = b.t + 4;
      [[li.ok ? 'LIME line, slope ' + F(li.beta[j], 2) : 'no LIME line: too few samples', C.purple, 3, []], ['the model along this feature (ICE)', C.teal, 2, [6, 4]]].forEach(([t, col, lw, dash]) => {
        ctx.font = `600 11px ${C.font}`; if (lx + 26 + ctx.measureText(t).width > w) { lx = b.l + 8; ly += 16; }   // no room beside the first name: under it
        ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(lx + 18, ly); ctx.stroke(); ctx.restore();
        PG.text(ctx, t, lx + 22, ly, { C, size: 11, halo: true }); ctx.font = `600 11px ${C.font}`; lx += 34 + ctx.measureText(t).width;
      });
      PG.text(ctx, 'bigger, darker dot = more weight', b.r, b.b - 8, { C, size: 11, align: 'right', color: C.ink2, halo: true });
      c.hits.push({ x0: X(x[j]) - 9, x1: X(x[j]) + 9, y0: Y(li.fx) - 9, y1: Y(li.fx) + 9, sel: { kind: 'lime', id: 'l' + j, j } });
      c.hits.push({ x0: b.l, x1: b.r, y0: b.t, y1: b.b, sel: { kind: 'lime', id: 'l' + j, j } });
      c.el.setAttribute('aria-label', `LIME samples for row ${st.row + 1} along ${D.names[j]}: ${st.ns} samples, dot size by weight; ${li.ok ? `LIME's line has slope ${F(li.beta[j], 2)}` : 'no LIME line, because too few samples count'}; the model's own curve is dashed. Enter explains LIME.`);
    }

    /* ---------- Inspector ---------- */
    const insp = PG.inspector(L.insp, { explain, idle, same: (p, q) => p && q && p.kind === q.kind && p.id === q.id, onPin: () => { drawAll(); if (diag && st.mx === 'shap') paintDiag(); } });
    const nm = j => esc(D.names[j]);
    const setTex = s => (s.length ? '\\{' + s.map(j => texName(j)).join(', ') + '\\}' : '\\varnothing');
    const texName = j => { const n = D.names[j]; const mm = /^x([₁₂₃₄₅])( copy)?$/.exec(n); if (mm) { const sub = '₁₂₃₄₅'.indexOf(mm[1]) + 1; return `x_${sub}${mm[2] ? "'" : ''}`; } return `\\text{${n.replace(/[\\{}$&#^_%~]/g, '')}}`; };
    const clip = (t, n) => (t.length > n ? t.slice(0, n - 1) + '…' : t);
    const setTxt = s => (s.length ? '{' + s.map(nm).join(', ') + '}' : '∅ (none)');
    function idle() {
      if (!m) return null;
      const mx = st.mx;
      if (mx === 'shap') return shapIdle();
      if (mx === 'perm') return { kicker: 'Shuffle replay', title: `Permutation importance of ${nm(st.fs)}`, color: C0('teal'), body: 'Press Replay or ›. The table follows the first eight held-out rows; the numbers below it use all of them. Pick another feature in the importance chart.', foot: 'Click a bar for the full formula with the current numbers.' };
      if (mx === 'lime') return limeCard(st.fs);
      return { kicker: 'Explainability lab', title: 'What does the model rely on, and why this prediction?', color: C0('blue'),
        body: `The model (${A.MODELS[m.kind]}) predicts y from ${d()} features. <b>Global</b> explanations describe the whole model: permutation importance (how much the test error rises when one column is shuffled) and the partial dependence plot (PDP) with individual conditional expectation (ICE) curves. <b>Local</b> explanations describe one prediction: Shapley values, the idea behind SHAP (SHapley Additive exPlanations), and LIME (Local Interpretable Model-agnostic Explanations). ${isMade() ? 'In the made-up table the truth is known: \\(y = 3x_1 + 2x_1x_2 + \\varepsilon\\), so you can check every explanation against it.' : ''}`,
        rows: [['model', A.MODELS[m.kind]], ['training rows / held out', `${D.Xtr.length} / ${D.Xte.length}`], ['test R²', m.it ? F(E.r2, 3) : 'untrained'], ['test MSE', F(E.mse, 3)], ['row explained', `${st.row + 1}: f(x) = ${F(E.S.fx, 3)}`]],
        foot: 'Click any bar, curve or row: the Inspector shows the formula with the current numbers. Esc clears a pinned card.' };
    }
    function explain(sel) {
      if (!m) return null;
      if (sel.kind === 'imp') return impCard(sel.j);
      if (sel.kind === 'pd') return pdCard(sel.g);
      if (sel.kind === 'ice') return iceCard(sel.i);
      if (sel.kind === 'phi') return phiCard(sel.j);
      if (sel.kind === 'base' || sel.kind === 'fx') return endCard(sel.kind);
      if (sel.kind === 'lime') return limeCard(sel.j);
      if (sel.kind === 'coal') return coalCard(sel.mask);
      return null;
    }
    function impCard(j) {
      const pi = E.pi, v = pi.imp[j];
      const copyNote = pair() && pair().includes(j) ? ' x₁ and its copy are shuffled together here, so the model has no way around, and both show the same number.' : st.copy && isMade() && (j === 0 || j === 3) ? ` The near-copy carries almost the same information as x₁: shuffle one and the model still has the other, so the credit is split between them, and each looks less important than x₁ alone.` : '';
      const leakNote = st.leak && isMade() && j === d() - 1 ? ` This column is y recorded after the fact (section 4.14): the model leans on it, ${M_argmax(pi.mean) === j ? 'so it tops the chart' : 'and it gets real credit'}. Importance cannot tell a leak from a real cause; only knowing how the column was made can.` : '';
      const zeroNote = Math.abs(pi.mean[j]) < 0.02 * Math.max(...pi.mean.map(Math.abs), 1e-9) ? ' Near zero: the model barely uses this column. That says nothing about whether it matters in the world.' : '';
      return { kicker: 'Global · permutation importance', title: `Shuffle ${nm(j)}`, color: C0('teal'),
        body: `${onTrain() ? 'These are the training rows. The model has seen them, so the bars show what it learned, luck included, and not what helps on new rows. ' : ''}Shuffling a column breaks its link to y but keeps its values. The rise in mean squared error (MSE) is how much the model relied on it. Each shuffle gives a different number; the mean of ${v.length} is the bar, the dots show the spread.${copyNote}${leakNote}${zeroNote}`,
        tex: [`I_j = \\frac{1}{R}\\sum_{r=1}^{R}\\Big(\\mathrm{MSE}\\big(f, X^{(r)}_{\\text{shuffle } j}\\big) - \\mathrm{MSE}(f, X)\\Big)`, `I_{${texName(j)}} = \\tfrac{1}{${v.length}}(${v.slice(0, 3).map(t => T(t + pi.base, 2) + ' - ' + T(pi.base, 2)).join(') + (')}${v.length > 3 ? ' + \\dots' : ''}) = ${T(pi.mean[j], 3)}`],
        rows: [[`${onTrain() ? 'training' : 'test'} MSE, unshuffled`, F(pi.base, 4)]].concat(v.slice(0, 8).map((t, r) => [`shuffle ${r + 1}`, `MSE ${F(t + pi.base, 4)}, rise ${F(t, 4)}`]), v.length > 8 ? [['…', `${v.length - 8} more`]] : [], [['mean ± spread', `${F(pi.mean[j], 4)} ± ${F(pi.sd[j], 4)} (standard deviation)`]]),
        foot: 'Shuffle replay (a mode above) walks through one shuffle row by row.' };
    }
    function pdCard(g) {
      const R = E.pd, z = R.grid[g], n = R.ice.length;
      const vals = R.ice.map(c => c[g]), sd = Math.sqrt(vals.reduce((s, v) => s + (v - R.pd[g]) ** 2, 0) / n);
      const span = R.grid[R.grid.length - 1] - R.grid[0], slp = R.ice.map(c => (c[c.length - 1] - c[0]) / span), pslp = (R.pd[R.pd.length - 1] - R.pd[0]) / span;
      const sspr = Math.sqrt(slp.reduce((s, v) => s + (v - pslp) ** 2, 0) / n), fans = sspr > 0.25 * Math.max(Math.abs(pslp), 0.5);
      const fanTxt = fans ? ` Here the slopes of the thin curves spread by ${F(sspr, 2)} around the PD's ${F(pslp, 2)}: they fan out, so the average hides an interaction.${isMade() && st.f === 1 && Math.abs(pslp) < sspr ? ' x₂ acts only through x₁x₂: rows with x₁ &gt; 0 rise with x₂, rows with x₁ &lt; 0 fall, and the average is nearly flat.' : ''}` : ` Here the thin curves run nearly parallel (slope spread ${F(sspr < 0.005 ? 0 : sspr, 2)} around the PD's ${F(Math.abs(pslp) < 0.005 ? 0 : pslp, 2)}): this model treats ${nm(st.f)} the same way in every row, so the average tells the whole story for it.`;
      return { kicker: 'Global · partial dependence', title: `${nm(st.f)} set to ${F(z, 2)} in every row`, color: C0('orange'),
        body: `Set ${nm(st.f)} to the same value in each of the ${n} held-out rows, keep their other features, and average the predictions. Each row alone traces one ICE curve; the thick curve is their average. When the thin curves fan out or cross, the feature acts differently in different rows (an interaction), and the average hides it.${fanTxt}`,
        tex: `\\mathrm{PD}_j(z) = \\frac1m \\sum_{i=1}^{m} f\\big(z, \\mathbf{x}^{(i)}_{-j}\\big) = \\tfrac{1}{${n}}(${T(vals[0], 2)} + ${T(vals[1], 2)} + \\dots + ${T(vals[n - 1], 2)}) = ${T(R.pd[g], 3)}`,
        rows: [['z', F(z, 3)], ['PD(z)', F(R.pd[g], 4)], ['spread of the ICE values', F(sd, 3) + ' (standard deviation)'], ['lowest / highest row', `${F(Math.min(...vals), 3)} / ${F(Math.max(...vals), 3)}`]],
        foot: 'Ticks on the axis mark the deciles of the data: read the curve only where the data are. Setting one feature in every row can create rows that never occur.' };
    }
    function iceCard(i) {
      const R = E.pd, cu = R.ice[i], x = D.Xte[i];
      const sl = (cu[cu.length - 1] - cu[0]) / (R.grid[R.grid.length - 1] - R.grid[0]), sp = (R.pd[R.pd.length - 1] - R.pd[0]) / (R.grid[R.grid.length - 1] - R.grid[0]);
      return { kicker: 'Global · one ICE curve', title: `Row ${i + 1}: if only ${nm(st.f)} changed`, color: C0('slate'),
        body: `This row's prediction as ${nm(st.f)} moves across the grid, its other features fixed. Click a curve to make its row the one explained by Shapley and LIME.`,
        rows: D.names.map((n, j) => [esc(n), F(x[j], 3)]).concat([['y (true)', F(D.yte[i], 3)], ['f(x)', F(m.predict(x), 3)], ['average slope of this curve', F(sl, 3)], ['average slope of the PD', F(sp, 3)]]) };
    }
    function shapIdle() {
      const S = E.S, j = st.fs;
      return { kicker: 'Inside Shapley', title: `How φ of ${nm(j)} is built`, color: C0('blue'),
        body: `There are ${1 << (d() - 1)} coalitions of the other features. For each, compare the average prediction with and without ${nm(j)} fixed at this row's value; weight the gain by how many orders of the features put exactly that coalition first. Press Replay to add the rows one by one.`,
        tex: `\\varphi_j = \\sum_{S \\subseteq N \\setminus \\{j\\}} \\frac{|S|!\\,(d-|S|-1)!}{d!}\\big(v(S \\cup \\{j\\}) - v(S)\\big) = ${T(S.phi[j], 4)}`,
        rows: [['d (features)', d()], ['background rows', BG.length], ['v(∅) = E f', F(S.base, 4)], ['v(all) = f(x)', F(S.fx, 4)]] };
    }
    function phiCard(j) {
      const S = E.S, tab = A.table(S, j), x = D.Xte[st.row];
      if (!E.orders && d() <= 4) E.orders = A.shapleyOrders(m, x, BG);
      const chk = E.orders ? `The same value as the average over all ${E.orders.orders.length} orders of the features (section 4.15's route): ${F(E.orders.phi[j], 4)}.` : '';
      return { kicker: 'Local · Shapley value', title: `φ of ${nm(j)} = ${F(S.phi[j], 3)}`, color: C0('blue'),
        body: `v(S) is the average prediction over ${BG.length} background rows with the features in S set to row ${st.row + 1}'s values (${nm(j)} = ${F(x[j], 3)}). The value of ${nm(j)} is its average gain when it joins, over all coalitions S of the other features, each weighted by its share of the orders. ${chk} The values add up: \\(\\sum_j \\varphi_j = f(x) - \\mathrm{E}f = ${T(S.fx - S.base, 3)}\\).`,
        tex: `\\varphi_{${texName(j)}} = \\sum_{S} w_S\\,\\big(v(S\\cup\\{${texName(j)}\\}) - v(S)\\big) = ${tab.slice(0, 2).map(t => `${T(t.w, 3)}\\cdot(${T(t.gain, 2)})`).join(' + ')}${tab.length > 2 ? ' + \\dots' : ''} = ${T(S.phi[j], 4)}`,
        rows: [['S (others fixed)', 'w<sub>S</sub> · (v(S ∪ j) − v(S))']].concat(tab.map(t => [setTxt(t.S), `${F(t.w, 3)} · (${F(t.vSj, 3)} − ${F(t.vS, 3)}) ${PG.eq(PG.rnd(t.w, 3) * (PG.rnd(t.vSj, 3) - PG.rnd(t.vS, 3)), t.part, 3)} ${F(t.part, 3)}`])),
        mini: (ctx, w, h) => miniWF(ctx, w, h, j) };
    }
    function miniWF(ctx, w, h, jSel) {
      const C = PG.col(), S = E.S, n = d();
      const ord = S.phi.map((_, j) => j).sort((p, q) => Math.abs(S.phi[q]) - Math.abs(S.phi[p]) || p - q);
      let cum = S.base, lo = cum, hi = cum; ord.forEach(j => { cum += S.phi[j]; lo = Math.min(lo, cum); hi = Math.max(hi, cum); });
      if (!(hi - lo > 1e-9)) { lo -= 1; hi += 1; }
      const X = v => 64 + (w - 74) * (v - lo) / (hi - lo), rh = (h - 8) / (n + 2);
      cum = S.base;
      [-1].concat(ord, [-2]).forEach((j, k) => {
        const y = 4 + k * rh + rh / 2;
        if (j < 0) { const v = j === -1 ? S.base : S.fx; ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(X(v), y, 3, 0, 7); ctx.fill(); PG.text(ctx, j === -1 ? 'E f' : 'f(x)', 58, y, { C, size: 10, align: 'right' }); return; }
        const v = S.phi[j];
        ctx.fillStyle = PG.rgba(C.blue, j === jSel ? 0.95 : v >= 0 ? 0.6 : 0.2); ctx.fillRect(X(Math.min(cum, cum + v)), y - rh * 0.3, Math.max(1, Math.abs(X(cum + v) - X(cum))), rh * 0.6);
        if (v < 0) { ctx.setLineDash([3, 2]); ctx.strokeStyle = C.blue; ctx.strokeRect(X(cum + v), y - rh * 0.3, Math.abs(X(cum + v) - X(cum)), rh * 0.6); ctx.setLineDash([]); }
        PG.text(ctx, D.names[j], 58, y, { C, size: 10, align: 'right', bold: j === jSel });
        cum += v;
      });
    }
    function endCard(kind) {
      const S = E.S;
      return kind === 'base'
        ? { kicker: 'Local · the starting point', title: `E f = ${F(S.base, 3)}`, color: C0('slate'), body: `The average prediction over the ${BG.length} background rows: what the model says when it knows nothing about this row. Every Shapley value moves the prediction away from here.`, tex: `v(\\varnothing) = \\frac{1}{${BG.length}}\\sum_{b} f(\\mathbf{x}^{(b)}) = ${T(S.base, 4)}` }
        : { kicker: 'Local · the prediction', title: `f(x) = ${F(S.fx, 3)}`, color: C0('slate'), body: `The model's prediction for row ${st.row + 1} (true y = ${F(D.yte[st.row], 3)}). Efficiency: the base plus all the Shapley values lands exactly here.`, tex: `\\mathrm{E}f + \\sum_j \\varphi_j = ${T(S.base, 3)} ${S.phi.map(v => (v >= 0 ? '+ ' : '- ') + T(Math.abs(v), 3)).join(' ')} = ${T(S.fx, 3)}` };
    }
    function limeCard(j) {
      const li = E.li, x = D.Xte[st.row];
      if (!li.ok) return { kicker: 'Local · LIME', title: `${nm(j)}: no fit`, color: C0('purple'),
        body: `LIME draws ${st.ns} rows and weights each by its distance d to row ${st.row + 1}. At this kernel width only about ${F(li.ess, 1)} of them count, and a line through ${d()} features needs at least ${d() + 1}. Widen the kernel or draw more samples. Shapley for this feature: ${F(E.S.phi[j], 3)}.`,
        tex: [`w_i = \\sqrt{\\exp(-d_i^2 / \\sigma^2)},\\quad \\sigma = ${T(li.width, 2)}`],
        rows: [['samples that count', `${F(li.ess, 1)} of ${st.ns} (effective number (Σw)² / Σw²)`]] };
      return { kicker: 'Local · LIME', title: `${nm(j)}: slope ${F(li.beta[j], 3)}, contribution ${F(li.contrib[j], 3)}`, color: C0('purple'),
        body: `LIME draws ${st.ns} rows from the training distribution (each feature normal with its training mean and standard deviation), asks the model about each, and weights each by its distance d to row ${st.row + 1} in standard units. A straight line fitted by weighted least squares is the explanation. To compare with Shapley, a slope becomes a contribution: \\(\\beta_j (x_j - \\bar x_j)\\). Shapley here: ${F(E.S.phi[j], 3)}. The kernel width decides what "local" means: narrow and few samples count (the line jumps with New samples); wide and the line describes the whole model.`,
        tex: [`w_i = \\sqrt{\\exp(-d_i^2 / \\sigma^2)},\\quad \\sigma = ${T(li.width, 2)}`, `\\min_{b_0, \\beta} \\sum_i w_i \\big(f(\\mathbf{z}_i) - b_0 - \\beta^{\\top}\\mathbf{z}_i\\big)^2`, `\\beta_{${texName(j)}}(x_{${texName(j)}} - \\bar x) = ${T(li.beta[j], 3)} \\cdot (${T(x[j], 3)} - ${T(li.mu[j], 3)}) = ${T(li.contrib[j], 3)}`],
        rows: [['samples that count', `${F(li.ess, 1)} of ${st.ns} (effective number (Σw)² / Σw²)`], ['weighted R² of the line', F(li.r2, 3)], ['line at the row / model', `${F(li.local, 3)} / ${F(li.fx, 3)}`]].concat(D.names.map((n, k) => [`β ${esc(n)}`, `${F(li.beta[k], 3)} → ${F(li.contrib[k], 3)} (Shapley ${F(E.S.phi[k], 3)})`])),
        mini: (ctx, w, h) => {
          const C = PG.col(), zs = li.Zs.map(z => z[j]), lo = Math.min(...li.ys), hi = Math.max(...li.ys), a = Math.min(...zs), b = Math.max(...zs);
          const X = z => 6 + (w - 12) * (z - a) / ((b - a) || 1), Y = v => 6 + (h - 12) * (hi - v) / ((hi - lo) || 1);
          li.Zs.forEach((z, i) => { ctx.beginPath(); ctx.arc(X(z[j]), Y(li.ys[i]), 1.2 + 2.5 * li.w[i], 0, 7); ctx.fillStyle = PG.rgba(C.purple, 0.15 + 0.6 * li.w[i]); ctx.fill(); });
          ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(a), Y(li.local + li.beta[j] * (a - x[j]))); ctx.lineTo(X(b), Y(li.local + li.beta[j] * (b - x[j]))); ctx.stroke();
          ctx.beginPath(); ctx.arc(X(x[j]), Y(li.fx), 4, 0, 7); ctx.fillStyle = C.ink; ctx.fill();
        } };
    }
    function coalCard(mask) {
      const S = E.S, j = st.fs, s = A.bits(mask), w = A.weight(s.length, d()), gain = S.v[mask | (1 << j)] - S.v[mask];
      return { kicker: 'Inside Shapley · one coalition', title: `S = ${setTxt(s)}`, color: C0('blue'),
        body: `Fix the features in S at this row's values and average the prediction over the background rows: that is v(S). Then fix ${nm(j)} as well. The difference is what ${nm(j)} adds to this coalition. The weight is the share of the ${d()}! orders of the features in which exactly the features of S come before ${nm(j)}: ${s.length}! · ${d() - s.length - 1}! of them.`,
        tex: [`v(S) = \\frac{1}{${BG.length}}\\sum_b f(\\mathbf{x}_S, \\mathbf{x}^{(b)}_{\\bar S}) = ${T(S.v[mask], 4)}`, `w_S = \\frac{${s.length}!\\,${d() - s.length - 1}!}{${d()}!} = ${T(w, 4)}`, `w_S\\,\\big(v(S\\cup\\{${texName(j)}\\}) - v(S)\\big) = ${T(w, 3)}\\cdot(${T(S.v[mask | (1 << j)], 3)} - ${T(S.v[mask], 3)}) = ${T(w * gain, 4)}`] };
    }

    /* ---------- the diagram panels ---------- */
    function stopReplay() { clearInterval(replayT); replayT = 0; }
    function paintDiag() {
      if (!diag || !m || !E.S) return;
      if (st.mx === 'guess') { paintGuess(); return; }
      if (st.mx === 'perm') { paintPerm(); return; }
      const S = E.S, j = st.fs, tab = A.table(S, j), n = tab.length;
      const tabs = `<div class="xp-tabs" role="group" aria-label="Feature">${D.names.map((nn, k) => `<button type="button" class="btn" data-act="feat" data-f="${k}" aria-pressed="${k === j}">${esc(nn)}</button>`).join('')}</div>`;
      const sel = insp.pinned && insp.pinned.kind === 'coal' ? 'xc' + insp.pinned.mask : null;
      const lit = st.rev < 0 ? n : st.rev + 1, dim = new Set(tab.slice(lit).map(t => String(t.mask)));
      const G = PG.dg({ sel, dim, prefix: 'xc' }), rowH = 30, top = 26;
      let s = G.lab(70, 16, 'coalition S', 'h') + G.lab(250, 16, 'v(S)', 'h') + G.lab(380, 16, `v(S ∪ ${nm(j)})`, 'h') + G.lab(520, 16, 'weight × gain', 'h');
      let part = 0;
      tab.forEach((t, k) => {
        const y = top + k * rowH, on = k < lit;
        if (on) part += t.part;
        s += G.node(String(t.mask), 4, y, 136, rowH - 6, 'slate', esc(clip(t.S.length ? '{' + t.S.map(k => D.names[k]).join(', ') + '}' : '∅ (none)', 20)));
        s += G.edge(140, y + 12, 196, y + 12, on);
        s += G.lab(250, y + 16, F(t.vS, 3), '', 'middle') + G.lab(380, y + 16, F(t.vSj, 3), '', 'middle');
        s += G.edge(282, y + 12, 344, y + 12, on, 1.4, t.gain >= 0 ? 'blue' : 'rose', t.gain < 0);
        s += G.lab(520, y + 16, `${F(t.w, 3)} × ${F(t.gain, 3)} ${PG.eq(PG.rnd(t.w, 3) * PG.rnd(t.gain, 3), t.part, 3)} ${F(t.part, 3)}`, '', 'middle', on ? 'blue' : null);
      });
      const yS = top + n * rowH + 6;
      s += `<g class="pg-n pg-c-blue" data-id="xcsum" role="button" aria-label="Shapley value of ${nm(j)}: ${F(part, 3)}"><rect x="400" y="${yS}" width="236" height="34" rx="6"/><text x="518" y="${yS + 22}" text-anchor="middle">φ ${nm(j)} = ${st.rev >= 0 && lit < n ? 'so far ' : ''}${F(part, 4)}</text></g>`;
      s += G.lab(8, yS + 22, `weights sum to ${F(tab.reduce((a2, t) => a2 + t.w, 0), 3)}`, 's', 'start');
      const rv = st.rev >= 0 ? `Coalition ${Math.min(n, st.rev + 1)} of ${n}` : `Replay adds the ${n} coalitions one at a time.`;
      diag.innerHTML = tabs + `<div class="xp-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶&#xFE0E;</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous coalition">‹</button><button type="button" class="btn" data-act="next" aria-label="Next coalition">›</button><span>${rv}</span></div>`
        + G.svg(yS + 42, s, `How the Shapley value of ${D.names[j]} is built from ${n} coalitions`)
        + `<p class="pg-note">Row ${st.row + 1}; dashed rose arrows are negative gains. Each row: fix S, then add ${nm(j)}; the gain is weighted and summed.</p>`;
    }
    function onBox(id) {
      if (st.mx !== 'shap' || !id.startsWith('xc')) return;
      stopReplay();
      if (id === 'xcsum') { insp.toggle({ kind: 'phi', id: 'p' + st.fs, j: st.fs }); paintDiag(); drawAll(); return; }
      const mask = +id.slice(2), tab = A.table(E.S, st.fs);
      st.rev = tab.findIndex(t => t.mask === mask);
      insp.toggle({ kind: 'coal', id: String(mask), mask }); paintDiag();
    }
    function onPanelBtn(e) {
      const b = e.target.closest('[data-act]'); if (!b) return;
      const act = b.dataset.act;
      if (act === 'feat') { stopReplay(); st.fs = +b.dataset.f; st.rev = -1; insp.pin(null); paintDiag(); drawAll(); return; }
      if (act === 'gq') { st.gq = b.dataset.q; st.guess = null; save(); newModel(); return; }
      const n = st.mx === 'perm' ? PSTEPS : A.table(E.S, st.fs).length;
      if (act === 'replay') {
        if (replayT) { stopReplay(); paintDiag(); return; }
        if (PG.reduced()) { st.rev = n - 1; showRev(); return; }
        st.rev = 0; showRev();
        replayT = setInterval(() => { if (dead || st.rev >= n - 1) { stopReplay(); paintDiag(); return; } st.rev++; showRev(); }, st.mx === 'perm' ? 2400 : 1300);
        paintDiag(); return;
      }
      stopReplay();
      st.rev = Math.max(0, Math.min(n - 1, (st.rev < 0 ? (act === 'next' ? -1 : n) : st.rev) + (act === 'next' ? 1 : -1)));
      showRev();
    }
    function showRev() {
      if (st.mx === 'shap') { const t = A.table(E.S, st.fs)[st.rev]; insp.pin({ kind: 'coal', id: String(t.mask), mask: t.mask }); }
      paintDiag();
    }

    /* ---------- Shuffle replay ---------- */
    const PSTEPS = 5;
    function paintPerm() {
      const j = st.fs, X0 = shX(), y0 = shY(), one = A.shuffleOnce(m, X0, y0, j, (onTrain() ? PT : P)[0], pair()), withC = pair() && pair().includes(j), k = st.rev < 0 ? PSTEPS - 1 : st.rev, pi = E.pi;
      const ROWS = 8, cell = (v, on, cls) => `<td class="${on ? cls || '' : 'off'}">${on ? F(v, 2) : '·'}</td>`;
      let t = `<table class="xp-t"><thead><tr><th>row</th><th>${nm(j)}</th><th>y</th><th>f(x)</th><th>error²</th><th>${nm(j)} shuffled</th><th>f, shuffled</th><th>error², shuffled</th></tr></thead><tbody>`;
      for (let i = 0; i < ROWS; i++) {
        const e0 = (one.before[i] - y0[i]) ** 2, e1 = (one.after[i] - y0[i]) ** 2;
        t += `<tr><td>${i + 1}</td>${cell(X0[i][j], true)}${cell(y0[i], true)}${cell(one.before[i], k >= 0)}${cell(e0, k >= 0)}${cell(one.Xs[i][j], k >= 1, 'sh')}${cell(one.after[i], k >= 2, 'hi')}${cell(e1, k >= 2, 'hi')}</tr>`;
      }
      t += '</tbody></table>';
      const say = [
        `<b>1. The ${rowsN()} rows.</b> The model predicts each of the ${X0.length} rows. Mean squared error: <b>${F(one.base, 3)}</b>.`,
        `<b>2. Shuffle ${nm(j)}.</b> Its column is shuffled (teal)${withC ? ', and its near-copy moves with it' : ''}: every value is still a real value of ${nm(j)}, but now in the wrong row, so its link to y is broken. The other columns stay.`,
        `<b>3. Predict again.</b> Rows where ${nm(j)} mattered get worse (gold). New MSE over all ${X0.length} rows: <b>${F(one.shuf, 3)}</b>.`,
        `<b>4. Compare.</b> Importance from this one shuffle: ${F(one.shuf, 3)} − ${F(one.base, 3)} = <b>${F(one.imp, 3)}</b>.`,
        `<b>5. Repeat.</b> ${nrep} shuffles give ${pi.imp[j].map(v => F(v, 2)).join(', ')}. Mean <b>${F(pi.mean[j], 3)}</b>, spread ${F(pi.sd[j], 3)}. ${st.copy && isMade() && !withC && (j === 0 || j === 3) ? 'With the near-copy in the table, the model still sees x₁ through the copy, so each looks less important than x₁ alone.' : Math.abs(pi.mean[j]) < 0.02 * Math.max(...pi.mean.map(Math.abs), 1e-9) ? 'About zero: the model ignores this column. That is a fact about the model, not about the world.' : 'Run adds shuffles until there are 20; watch the spread settle.'}`
      ];
      const tabs = `<div class="xp-tabs" role="group" aria-label="Feature">${D.names.map((nn, q) => `<button type="button" class="btn" data-act="feat" data-f="${q}" aria-pressed="${q === j}">${esc(nn)}</button>`).join('')}</div>`;
      diag.innerHTML = `<div class="xp-rp">${tabs}<div class="xp-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶&#xFE0E;</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous step">‹</button><button type="button" class="btn" data-act="next" aria-label="Next step">›</button><span>Step ${k + 1} of ${PSTEPS} · the first ${ROWS} of ${D.Xte.length} rows</span></div><div class="xp-tw">${t}</div><p class="xp-say" aria-live="polite">${say[k]}</p></div>`;
    }

    /* ---------- Guess first ---------- */
    function guessQ() {
      if (st.gq === 'copy' && isMade()) return { q: 'A near-copy of x₁ (x₁ plus a little noise) joins the table. After training, what happens to the permutation importance of x₁, compared with the table without the copy?', opts: [['up', 'It rises', 'green'], ['same', 'About the same (within 20%)', 'slate'], ['down', 'It drops by more than 20%', 'rose']] };
      if (st.gq === 'agree') return { q: `For row ${st.row + 1}, will LIME (at width ${F(st.w || A.kernelWidth(d()), 2)}) give every feature a contribution with the same sign as its Shapley value?`, opts: [['yes', 'Yes, every sign agrees', 'green'], ['no', 'No, at least one differs', 'rose']] };
      return { q: 'Once trained, which feature will the model rely on most (the largest permutation importance)?', opts: D.names.map((n, j) => [String(j), esc(n), ['blue', 'teal', 'gold', 'purple', 'orange'][j % 5]]) };
    }
    function truthAnswer() {
      if (st.gq === 'copy' && isMade()) {
        const a = A.importance(Object.assign(fNow(), { cp: 0, tg: 0 })).mean[0], b = E.pi.mean[0];
        st.gx = { a, b };
        return b > 1.2 * a ? 'up' : b < 0.8 * a ? 'down' : 'same';
      }
      if (st.gq === 'agree' && !E.li.ok) return 'nofit';
      if (st.gq === 'agree') return E.S.phi.every((v, j) => Math.sign(v) === Math.sign(E.li.contrib[j]) || (Math.abs(v) < 1e-9 && Math.abs(E.li.contrib[j]) < 1e-9)) ? 'yes' : 'no';
      return String(M_argmax(E.pi.mean));
    }
    const M_argmax = a => a.reduce((b, v, i) => (v > a[b] ? i : b), 0);
    function paintGuess() {
      if (!diag || st.mx !== 'guess' || !m) return;
      const g = guessQ(), done = m.done() && nrep >= NREP;
      let verdict;
      if (st.guess != null && done) {
        const ans = truthAnswer(), ok = ans === st.guess, name = (g.opts.find(o => o[0] === ans) || [])[1];
        verdict = ans === 'nofit' ? `<b>No score this time.</b> Only about ${F(E.li.ess, 1)} samples count at this kernel width, too few for a LIME fit. Widen the kernel or draw more samples, then guess again.` : `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b> The answer: ${name}. `
          + (st.gq === 'copy' && isMade() ? `x₁ alone: ${F(st.gx.a, 2)}; with its copy: x₁ ${F(st.gx.b, 2)}, the copy ${F(E.pi.mean[3], 2)}. ${st.gx.b < 0.8 * st.gx.a ? 'The copy carries the same information, so the credit is shared.' : 'Here the model kept leaning on x₁ itself, so its importance barely moved.'}`
            : st.gq === 'agree' ? `Shapley: ${E.S.phi.map(v => F(v, 2)).join(', ')}; LIME: ${E.li.contrib.map(v => F(v, 2)).join(', ')}.`
              : `Importances: ${D.names.map((n, j) => `${esc(n)} ${F(E.pi.mean[j], 2)}`).join(', ')}.`) + ' Change a setting, then guess again.';
      } else if (st.guess != null) verdict = 'Training…';
      else verdict = 'Pick an answer. Training starts when you do.';
      const qs = [['top', 'Most important'], ['copy', 'Add a copy'], ['agree', 'Shapley vs LIME']].filter(q => q[0] !== 'copy' || isMade());
      diag.innerHTML = `<div class="xp-guess"><div class="xp-tabs" role="group" aria-label="Question">${qs.map(([v, t]) => `<button type="button" class="btn" data-act="gq" data-q="${v}" aria-pressed="${st.gq === v}">${t}</button>`).join('')}</div>${PG.guessCard({ question: esc(g.q), options: g.opts, score: st.score })}<p class="xp-verdict" aria-live="polite">${verdict}</p></div>`;
      diag.querySelectorAll('[data-guess]').forEach(b => {
        if (st.guess != null) { b.disabled = true; if (b.dataset.guess === st.guess) b.setAttribute('aria-pressed', 'true'); }
        b.onclick = () => {
          if (st.guess != null) return;
          st.guess = b.dataset.guess;
          if (st.gq === 'copy' && isMade() && !st.copy) { st.copy = true; chkCopy.set(true, true); const g0 = st.guess; newData(); st.guess = g0; }
          paintGuess(); playT = setTimeout(() => run.play(), 50);
        };
      });
    }
    function guessNudge() { if (diag) { const v = diag.querySelector('.xp-verdict'); if (v) v.innerHTML = '<b class="no">Guess first:</b> pick an answer above, and training starts.'; } }
    function reveal() {
      if (st.mx !== 'guess' || st.guess == null) return;
      if (!(m.done() && nrep >= NREP) || st._scored === m) { paintGuess(); return; }
      st._scored = m; const ans = truthAnswer(); if (ans !== 'nofit') { st.score[1]++; if (ans === st.guess) st.score[0]++; }
      paintGuess();
    }

    /* ---------- Your data ---------- */
    function pickData(v) {
      loading = '';
      if (v === 'made') { st.d = 'made'; EXT = null; newData(); return; }
      if (v === 'own') {
        if (EXT && !EXT.meta.sample) { st.d = 'own'; newData(); return; }
        const mm = PG.data.recall('explain');
        if (mm && mm.text && useTable(PGA.data.build(PGA.data.parse(mm.text), Object.assign({ maxRows: 400, seed: 1 }, mm.spec, { kind: 'target' })), mm)) return;
        selData.set(st.d, true); openData(); return;
      }
      loadSample(v);
    }
    function loadSample(id) {
      const s = SAMPLES.find(x => x.id === id); loading = s.name; paintSrc();
      PG.data.sample(s).then(text => {
        if (dead) return; loading = '';
        const spec = Object.assign({ maxRows: 400, seed: 1 }, s.spec, { kind: 'target' });
        if (!useTable(PGA.data.build(PGA.data.parse(text), spec), { name: s.name, text, spec, sample: s.id, cite: s.cite })) back();
      }, () => { if (dead) return; loading = ''; extMsg = `${s.name} could not be loaded. Check the connection and try again.`; back(); });
    }
    function back() { st.d = 'made'; EXT = null; if (selData) selData.set('made', true); newData(); }
    // a built table (kind 'target') → the lab's train/test split of up to five standardized features
    function useTable(b, meta) {
      if (b.error) { extMsg = b.error; paintSrc(); return false; }
      const at = b.axes[1], y = b.X.map(p => PGA.data.unscale(at, p[1])), first = b.full.names.indexOf(b.axes[0].name);
      const Dx = A.fromTable(b.full.Z, y, b.full.names, { first, target: at.name, seed: 3 });
      if (Dx.error) { extMsg = Dx.error; paintSrc(); return false; }
      EXT = { D: Dx, meta, target: at.name, notes: b.notes || [] };
      st.d = meta.sample || 'own'; if (selData) selData.set(st.d, true);
      st.f = Math.max(0, Dx.names.indexOf(b.axes[0].name)); st.fs = st.f; st.row = 0; st.w = st.wUser ? st.w : null;
      if (LINKP) { if (LINKP.f != null) st.f = st.fs = LINKP.f; if (LINKP.row != null) st.row = LINKP.row; LINKP = null; }
      newData();
      return true;
    }
    function openData(file) {
      PG.data.open({
        host: body, kind: 'target', file, labels: { target: 'Number to predict (target)', x: 'Feature to keep for sure' },
        title: 'The Explainability lab needs a number to predict (the target); the other number columns are the features (up to five are kept, so exact Shapley values stay fast).',
        samples: SAMPLES, maxRows: 400,
        current: EXT && !file ? Object.assign({ remembered: !EXT.meta.sample && !!PG.data.recall('explain') }, EXT.meta) : null,
        onUse: (b, meta) => {
          if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('explain', meta)) extMsg = 'This browser would not store the table; it stays until you leave the page.'; } else PG.data.forget('explain'); }
          const s = SAMPLES.find(x => x.id === meta.sample); if (s) meta.cite = s.cite;
          useTable(b, meta);
        }
      });
    }
    const offDrop = HAS_DATA ? PG.data.dropTarget(L.stage, f => openData(f)) : () => {};

    /* ---------- scenarios ---------- */
    function buildScen() {
      scBar = PG.scenarios(body, {
        list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: applyScen, leave: () => { endScen(); save(); },
        free: ['Every setting is yours. Or pick a scenario: it sets up one idea with three versions to compare. Then press Run.', 'Changing a setting later never breaks anything: click a version again to get it back.'],
        changed: 'You changed a setting. Compare with the versions above, or click one to go back to it.'
      });
    }
    const pm = v => (v >= 0 ? '+' : '−') + F(Math.abs(v), 2);
    const RES = { copy: r => 'x₁: ' + F(r.imp[0], 1), train: r => 'x₃: ' + F(r.imp[2], 2), hide: r => 'importance ' + F(Math.abs(r.impF) < 0.005 ? 0 : r.impF, 2), row: r => 'x₂: ' + pm(r.phi[1]), draws: r => 'x₁: ± ' + F(r.sd[0], 2), width: r => 'x₂ slope ' + F(r.mean[1], 2), leak: r => 'R² ' + F(r.r2, 2) };
    function paintScen() { if (!scBar) return; scBar.paint(); if (curS() && VER) scBar.results(i => (waits() ? 'not run yet' : RES[st.scn](VER[i]))); }
    const railEls = () => [gRun, gModel, gData, gGlob, gA, gB];
    function endScen() { if (!st.scn) return; st.scn = null; st.sv = -1; VER = null; railEls().concat([L.insp]).forEach(e => { e.style.minHeight = ''; }); buildStage(); drawAll(); if (diag) paintDiag(); paintScen(); }
    // the settings of a version → the lab's state and its controls, with the trained model (before the first run: a new one)
    function take(f) {
      Object.assign(st, { copy: !!f.cp, leak: !!f.lk, mdl: f.m, k: f.k, row: f.row, f: f.f, w: f.w || null, wUser: !!f.w, ns: f.ns, pr: f.pr, tg: !!f.tg });
      chkCopy.set(st.copy, true); chkLeak.set(st.leak, true); chkTg.set(st.tg, true); segM.set(st.mdl, true); sK.set(st.k, true); segPr.set(st.pr, true); sNs.set(st.ns, true);
      const W = A.world(f); D = W.D; BG = W.BG; m = W.m; P = A.permIdx(D.Xte.length, NREP, 11); PT = A.permIdx(D.Xtr.length, NREP, 11);
      selF.input.innerHTML = D.names.map((n, j) => `<option value="${j}">${esc(n)}</option>`).join(''); selF.set(String(st.f), true);
      sRow.input.max = String(D.Xte.length); sRow.set(st.row + 1, true); setW();
      nrep = NREP; if (st.mx === 'guess' || waits()) { m = A.model(st.mdl, D, { k: st.k }); nrep = NREP0; }
      derive(); syncRail(); paintRun();
    }
    const fullOf = (s, i) => Object.assign(A.full(A.scenarioSet(s, i, st.ds)), { ds: st.ds });
    function applyScen(key, vi, start) {
      const s = A.scenario(key); if (!s) return;
      const stay = st.scn === key && !start;   // another version of the same scenario keeps the table
      stopAll(); st.guess = null; st.rev = -1; insp.pin(null);
      Object.assign(st, { scn: key, sv: vi, d: 'made' }); EXT = null; if (selData) selData.set('made', true);
      if (!stay) { VER = null; seen = !!api.finished; if (!start) st.ds = 0; st.fs = { row: 1, width: 1, hide: 1, train: 2 }[key] || 0; }
      const f = start ? Object.assign(A.full(Q), { ds: st.ds }) : fullOf(s, vi);   // a link may have changed a setting since
      runVersions(); buildStage();
      if (!stay) reserve();
      take(f); save(); drawAll(); insp.refresh(); if (diag) paintDiag();
    }
    function newTable() {
      st.ds = (st.ds + 1) % 1000;
      if (st.scn && st.sv >= 0) { stopAll(); insp.pin(null); st.rev = -1; st.guess = null; take(fullOf(curS(), st.sv)); save(); drawAll(); insp.refresh(); if (diag) paintDiag(); } else newData();
    }
    // which version do the settings match? Your data: the scenario is over
    function matchScen(o) {
      const s = curS(); if (!s) return;
      const full = l => { const f = A.full(l); return Object.fromEntries(Object.keys(f).map(k => [k, k + f[k]])); };   // with its name in front no value counts as empty
      const i = PG.matchScenario(s, full(o), { set: (q, v) => full(A.scenarioSet(q, v, st.ds)), data: ['d'], keys: ['d'].concat(s.keys), cur: st.sv });
      if (i == null) endScen(); else { if (st.sv !== i) { st.sv = i; drawAll(); } o.sn = s.key; if (i >= 0) o.sv = s.variants[i].key; }
    }
    function runVersions() {
      const s = curS(); if (!s) return;
      const key = s.key + st.ds; if (VER && key === verKey) return;
      verKey = key; VER = s.variants.map((_, i) => A.measure(s.key, fullOf(s, i)));
    }
    // the rail keeps one height for all versions of a scenario
    function reserve() {
      const els = railEls(); els.concat([L.insp]).forEach(e => { e.style.minHeight = ''; });
      if (!st.scn || !L.stage.offsetParent) return;
      const s = curS(), back = fNow(), top = els.map(() => 0), was = seen; seen = true;   // measured with the finished models, which say more
      s.variants.forEach((v, i) => { take(fullOf(s, i)); els.forEach((e, j) => { top[j] = Math.max(top[j], Math.ceil(e.getBoundingClientRect().height)); }); });
      seen = was;
      take(Object.assign(A.full({}), back, { w: back.w || 0 }));
      els.forEach((e, j) => { if (top[j]) e.style.minHeight = top[j] + 'px'; });
      if (matchMedia('(max-width: 760px)').matches) L.insp.style.minHeight = '36em';
    }
    const vBadge = (ctx, i, x, y, C) => { const on = i === st.sv; ctx.beginPath(); ctx.arc(x, y, on ? 9.5 : 8, 0, 7); ctx.fillStyle = C[PG.SCN_COL[i]]; ctx.fill(); ctx.strokeStyle = on ? C.ink : C.surface; ctx.lineWidth = 2; ctx.stroke(); PG.text(ctx, String(i + 1), x, y + 0.5, { C, bold: true, size: 11, align: 'center', color: C.surface }); };
    // the versions side by side: one row each, one column per number. [value, name, digits, kind]: kind 'g' columns share one
    // scale, '1' goes from 0 to 1, '±' has its zero in the middle, 'dots' shows one dot per LIME run and the true slope as a line
    const COLS = {
      copy: [[r => r.imp[0], 'importance of x₁', 2, 'g'], [r => r.imp[3], 'of its copy', 2, 'g'], [r => r.r2, 'test R²', 2, '1'], [r => r.imp[1], 'importance of x₂', 2, 'g']],
      train: [[r => r.imp[2], 'importance of x₃', 2], [r => r.imp[0], 'importance of x₁', 1], [r => r.r2, 'R² on these rows', 2, '1']],
      hide: [[r => r.avg, 'change of the average', 2, 'g'], [r => r.one, 'mean change of one row', 2, 'g'], [r => r.impF, 'importance', 2]],
      row: [[r => r.phi[1], 'share of x₂', 2, '±'], [r => r.phi[0], 'share of x₁', 2, '±'], [r => r.fx, 'prediction', 2, '±']],
      draws: [[r => r.s1, 'slope x₁, 20 runs · dashed: true', 2, 'dots', 0], [r => r.s2, 'slope x₂, 20 runs · dashed: true', 2, 'dots', 1], [r => r.ess, 'samples that count', 0]],
      leak: [[r => r.imp[3], 'importance: leak', 2, 'g'], [r => r.imp[0], 'x₁', 2, 'g'], [r => r.r2, 'test R²', 2, '1'], [r => r.imp[1], 'x₂', 2, 'g']] };
    COLS.width = COLS.draws;
    function drawVers() {
      if (!vers || !vers.visible() || !curS() || !VER) return;
      const { ctx, w, h } = vers.fit(), C = PG.col(), all = COLS[st.scn], cols = w < 460 ? all.slice(0, 3) : all, dots = cols[0][3] === 'dots', top = 25, bot = dots ? 17 : 5, rh = (h - top - bot) / VER.length, y = j => top + rh * (j + 0.5), l = 34, gap = 14, cw = (w - l - 8) / cols.length;
      ctx.clearRect(0, 0, w, h);
      VER.forEach((r, j) => { if (j === st.sv) { ctx.fillStyle = PG.rgba(C[PG.SCN_COL[j]], 0.12); ctx.fillRect(3, y(j) - rh / 2 + 1, w - 6, rh - 2); } vBadge(ctx, j, 17, y(j), C); });
      if (waits()) {
        VER.forEach((r, j) => PG.text(ctx, curS().variants[j].name, l, y(j) + 0.5, { C, size: 12, bold: j === st.sv }));
        PG.text(ctx, 'The versions compared', 8, 12, { C, size: 11.5, bold: true }); PG.waitTag(ctx, ['Not run yet: press Run to compare them here', 'Press Run'], w * 0.62, h / 2 + 6, C);
        vers.el.setAttribute('aria-label', 'The versions are compared here after a run.'); return;
      }
      const big = kind => Math.max(1e-9, ...cols.filter(c => c[3] === kind).flatMap(c => VER.map(r => Math.abs(c[0](r) || 0))));
      cols.forEach(([get, name, dg, kind, ax], q) => {
        const x = l + q * cw;
        PG.text(ctx, fitText(ctx, C, w < 460 ? name.replace('importance of ', 'imp. ').replace('importance: ', '').replace(', 20 runs · dashed: true', '').replace('change of the ', '').replace('mean change of ', '').replace('samples that count', 'count').replace(' on these rows', '') : name, cw - 6, 11.5, true), x, 12, { C, size: 11.5, bold: true });
        if (kind === 'dots') {
          const vals = VER.flatMap(get).concat(VER.map(r => r.tru[ax])), a = Math.min(...vals), b = Math.max(...vals), pad = 0.06 * (b - a), X = v => x + 4 + (cw - gap - 12) * (v - a + pad) / (b - a + 2 * pad), y1 = h - bot, tx = X(VER[0].tru[ax]);
          yTicks(a - pad, b + pad, w < 460 ? 2 : 4).forEach(v => { grid(ctx, C, X(v), top, X(v), y1); PG.text(ctx, tick(v), X(v), h - 8, { C, size: 11, align: 'center', color: C.ink2 }); });
          ctx.save(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.8; ctx.setLineDash([5, 3]); ctx.beginPath(); ctx.moveTo(tx, top); ctx.lineTo(tx, y1); ctx.stroke(); ctx.restore();
          VER.forEach((r, j) => { const col = C[PG.SCN_COL[j]]; get(r).forEach((v, i) => { ctx.beginPath(); ctx.arc(X(v), y(j) + ((i * 7) % 5 - 2) * Math.min(3, rh * 0.1), 3, 0, 7); ctx.fillStyle = PG.rgba(col, 0.6); ctx.fill(); }); });
          return;
        }
        const nW = 44, W0 = cw - gap - nW, own = Math.max(1e-9, ...VER.map(r => Math.abs(get(r) || 0))), mx = kind === '1' ? 1 : kind ? big(kind) : own, bh = Math.min(15, rh * 0.6), zero = kind === '±' ? x + W0 / 2 : x;
        if (kind === '±') axisLine(ctx, C, zero, top, zero, h - 4);
        VER.forEach((r, j) => {
          const v0 = get(r), col = C[PG.SCN_COL[j]];
          if (v0 == null) { PG.text(ctx, 'not there', x, y(j) + 0.5, { C, size: 11, color: C.ink2 }); return; }
          const v = Math.abs(v0) < 0.005 ? 0 : v0, len = Math.max(1.5, (kind === '±' ? W0 / 2 : W0) * Math.min(1, Math.abs(v) / mx));
          if (kind === '1') { ctx.fillStyle = PG.rgba(C.slate, 0.13); ctx.beginPath(); ctx.roundRect(x, y(j) - bh / 2, W0, bh, 3); ctx.fill(); }
          ctx.fillStyle = PG.rgba(col, 0.85); ctx.beginPath(); ctx.roundRect(kind === '±' && v < 0 ? zero - len : zero, y(j) - bh / 2, len, bh, 3); ctx.fill();
          PG.text(ctx, kind === '±' ? pm(v) : F(v, dg), x + (kind === '1' || kind === '±' ? W0 : len) + 5, y(j) + 0.5, { C, size: 11, bold: j === st.sv });
        });
      });
      vers.el.setAttribute('aria-label', 'The versions compared. ' + VER.map((r, i) => `${curS().variants[i].name}: ${cols.map(([get, n, dg, kind, ax]) => (kind === 'dots' ? `${n}: mean ${F(r.mean[ax], 2)}, spread ${F(r.sd[ax], 2)}, true ${F(r.tru[ax], 2)}` : get(r) == null ? '' : `${n} ${F(get(r), dg)}`)).filter(Boolean).join(', ')}`).join('. ') + '.');
    }

    /* ---------- link ---------- */
    function save() {
      const o = { mx: st.mx === 'classic' ? null : st.mx, d: st.d === 'made' ? null : st.d, cp: isMade() && st.copy ? 1 : null, lk: isMade() && st.leak ? 1 : null,
        m: st.mdl === 'boost' ? null : st.mdl, k: st.mdl === 'knn' ? st.k : null, row: st.row || null, f: st.f || null, w: st.wUser && st.w != null ? st.w : null, ns: st.ns === 300 ? null : st.ns, gq: st.mx === 'guess' && st.gq !== 'top' ? st.gq : null,
        ds: isMade() && st.ds ? st.ds : null, pr: onTrain() ? 'train' : null, tg: pair() ? 1 : null };
      matchScen(o); if (st.scn) runVersions(); paintScen();
      api.save(o);
    }

    /* ---------- start ---------- */
    sW.input.addEventListener('input', () => { st.wUser = true; });
    buildStage();
    D = A.makeData({ seed: A.SEED(st.ds), copy: st.copy, leak: st.leak });
    if (st.w != null) st.wUser = true;
    newData();
    if (st.d === 'own') {
      const mm = HAS_DATA && PG.data.recall('explain');
      if (!(mm && mm.text && useTable(PGA.data.build(PGA.data.parse(mm.text), Object.assign({ maxRows: 400, seed: 1 }, mm.spec, { kind: 'target' })), mm))) { extMsg = 'Your own table is not part of the link and was not remembered in this browser, so the lab opened the made-up table.'; back(); }
    } else if (st.d !== 'made') loadSample(st.d);
    if (st.d === 'made' && A.scenario(Q.sn)) applyScen(Q.sn, A.scenario(Q.sn).variants.findIndex(v => v.key === Q.sv), true);
    paintScen();
    let w0 = L.stage.clientWidth;
    const offR = PG.onResize(L.stage, () => { if (L.stage.clientWidth !== w0) { w0 = L.stage.clientWidth; reserve(); } drawAll(); });
    const offT = PG.onTheme(() => drawAll());

    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Scenarios.</b> Each one sets up one idea with three versions. Press Run once: from then on every version shows its finished result at once, and the chart under the plots compares them. New table draws other rows by the same rule and keeps the scenario.</li>
<li><b>Run.</b> Run trains the model (one tree, a few gradient steps, or storing the rows per step), then shuffles each column again and again until there are 20 shuffles. Step does one of these at a time.</li>
<li><b>Global.</b> The importance bars show how much the error rises when one column is shuffled; the dots are single shuffles. Choose whether the held-out rows or the training rows are shuffled. With the near-copy in the table, you can also shuffle x₁ and its copy together. The partial dependence plot (PDP) averages the thin individual conditional expectation (ICE) curves, one per held-out row.</li>
<li><b>Local.</b> Pick a row (or click its ICE curve). A: its exact Shapley values, the base and the prediction as a waterfall; click a bar for the coalition table. B: LIME (Local Interpretable Model-agnostic Explanations) fits a weighted line around the row; set the kernel width and compare with A.</li>
<li><b>Modes.</b> Inside Shapley builds one value from its coalitions; Shuffle replay walks through one shuffle; LIME up close shows the samples and the line; Guess first asks before the model trains.</li>
${HAS_DATA ? '<li><b>Your data.</b> “Your data…” opens a table (a comma-separated values, CSV, file, dropped on the plots or pasted): choose the number to predict; the lab keeps up to five other number columns. The table is read in your browser and never uploaded.</li>' : ''}</ul>
<h2>Things to try</h2>
<ul><li>Pick a scenario above the lab, press Run, then click its versions. The chart below the plots compares them. Then press New table: which differences stay, and which were luck?</li>
<li>Boosted trees on the made-up table: x₂ matters (importance well above x₃) yet its partial dependence is almost flat. Look at the ICE curves: they fan both ways.</li>
<li>Switch to the linear model: it cannot use x₁x₂, so x₂'s importance drops to about zero. Importance describes the model, not the world.</li>
<li>Add the near-copy of x₁. What happens to x₁'s importance? Where does its Shapley value go? Then shuffle both together.</li>
<li>k-NN with k = 1: compare the training rows with the held-out rows. Why does x₃ get a bar on the training rows?</li>
<li>Add the leaky column (section 4.14): every model grabs it. Nothing in the explanation says it is a leak.</li>
<li>LIME up close: drag the kernel width from narrow to wide and press New samples. When does LIME agree with Shapley?</li></ul>
<p>Shapley values here are exact (every coalition, interventional, over ${NBG} background rows), the quantity the SHAP library estimates. The math is that of section 4.15.</p>
<h2>What is simplified</h2>
<p>The made-up table is small: 200 rows to train on and 100 to test on. It stays the same until you press New table. The dots on an importance bar show only the luck of the shuffling, for one model and one test set. A new table can change the bar far more: over 30 new tables, with the boosted trees trained again each time, the importance of x₁ ran from 16.5 to 39.8. The settings of the trees and of the linear model are fixed, not tuned on validation data.</p>
<p>Shapley values here also mix values from different rows, so with linked columns the model must answer for rows that never occur. LIME here fits one plane to the plain values of all features. The lime package by default cuts each number into four ranges first and draws 5,000 samples, so its numbers differ.</p>
<h2>References</h2>
<ul><li>L. Breiman, <a href="https://doi.org/10.1023/A:1010933404324" target="_blank" rel="noopener">Random forests</a>, Machine Learning, 2001. Importance by shuffling a column.</li>
<li>A. Fisher, C. Rudin and F. Dominici, <a href="https://arxiv.org/abs/1801.01489" target="_blank" rel="noopener">All models are wrong, but many are useful</a>, Journal of Machine Learning Research, 2019. The same idea for any model.</li>
<li>J. H. Friedman, <a href="https://doi.org/10.1214/aos/1013203451" target="_blank" rel="noopener">Greedy function approximation: a gradient boosting machine</a>, Annals of Statistics, 2001. Boosted trees and partial dependence.</li>
<li>A. Goldstein, A. Kapelner, J. Bleich and E. Pitkin, <a href="https://arxiv.org/abs/1309.6392" target="_blank" rel="noopener">Peeking inside the black box</a>, Journal of Computational and Graphical Statistics, 2015. ICE curves.</li>
<li>L. S. Shapley, A value for n-person games, Contributions to the Theory of Games II, Princeton University Press, 1953.</li>
<li>S. M. Lundberg and S.-I. Lee, <a href="https://arxiv.org/abs/1705.07874" target="_blank" rel="noopener">A unified approach to interpreting model predictions</a>, Advances in Neural Information Processing Systems, 2017. SHAP.</li>
<li>M. T. Ribeiro, S. Singh and C. Guestrin, <a href="https://arxiv.org/abs/1602.04938" target="_blank" rel="noopener">“Why should I trust you?” Explaining the predictions of any classifier</a>, KDD, 2016. LIME.</li></ul>`);

    return { destroy() { dead = true; stopAll(); offs.forEach(f => f()); offR(); offT(); offDrop(); insp.destroy(); modeBar.destroy(); scBar.remove(); body.classList.remove('xp-scn'); } };
  });
})();
