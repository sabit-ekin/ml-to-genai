/* Classifier studio (#play-classify): ten classifiers on points you can draw, drag and erase.
   One model, two models side by side (with their disagreements), or all ten at once.
   The Inspector explains any training point or any place on the plane with the numbers of the fitted model
   (classify-algo.js; the same objects draw the picture). */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.classify, T = PG.tex, F = PG.fmt, esc = PG.esc;
  const BOX = { x0: -1, x1: 1, y0: -1, y1: 1 };
  const CLS = ['A', 'B', 'C'];
  const ORDER = ['logreg', 'knn', 'gnb', 'lda', 'qda', 'tree', 'forest', 'ada', 'gboost', 'svm'];
  const SHORT = { logreg: 'Logistic regression', knn: 'k-NN', gnb: 'Naive Bayes', lda: 'LDA', qda: 'QDA', tree: 'Decision tree', forest: 'Random forest', ada: 'AdaBoost', gboost: 'Gradient boosting', svm: 'SVM' };
  // hyperparameters of each model: [key, label, type, default, options]
  const HP = {
    logreg: [['degree', 'Polynomial degree', 'int', 1, [1, 6]], ['lambda', 'L2 penalty λ', 'log', 0.001, [1e-5, 1]], ['balance', 'Class weights', 'seg', 'none', [['none', 'Equal'], ['balanced', 'Balanced']]]],
    knn: [['k', 'Neighbors k', 'int', 7, [1, 41]], ['weights', 'Votes', 'seg', 'uniform', [['uniform', 'Equal'], ['distance', '1 / distance']]], ['metric', 'Distance', 'seg', 'euclid', [['euclid', 'Euclidean'], ['manhattan', 'Manhattan']]], ['unit', 'Numbers of x₁', 'seg', 'same', [['same', 'As drawn'], ['mm', '× 10'], ['std', 'Standardize']]]],
    gnb: [], lda: [],
    qda: [['reg', 'Shrinkage r', 'num', 0.01, [0, 0.6, 0.01]]],
    tree: [['maxDepth', 'Maximum depth', 'int', 4, [1, 12]], ['minLeaf', 'Minimum points per leaf', 'int', 1, [1, 20]], ['criterion', 'Impurity', 'seg', 'gini', [['gini', 'Gini'], ['entropy', 'Entropy']]]],
    forest: [['trees', 'Trees', 'int', 25, [1, 100]], ['maxDepth', 'Maximum depth', 'int', 6, [1, 12]], ['maxFeatures', 'Features tried per split', 'seg', '1', [['1', 'One (random)'], ['2', 'Both']]]],
    ada: [['rounds', 'Rounds', 'int', 30, [1, 120]], ['lr', 'Learning rate η', 'num', 1, [0.1, 2, 0.05]], ['depth', 'Depth of each tree', 'int', 1, [1, 3]]],
    gboost: [['rounds', 'Rounds', 'int', 40, [1, 150]], ['lr', 'Learning rate η', 'num', 0.3, [0.02, 1, 0.02]], ['depth', 'Depth of each tree', 'int', 2, [1, 4]]],
    svm: [['kernel', 'Kernel', 'seg', 'rbf', [['linear', 'Linear'], ['poly', 'Polynomial'], ['rbf', 'RBF']]], ['C', 'Penalty C', 'log', 1, [0.01, 1000]], ['gamma', 'Kernel γ (large: narrow)', 'log', 4, [0.1, 100]], ['degree', 'Degree (polynomial)', 'int', 3, [2, 5]]]
  };
  // real tables for "Your data" (UCI Machine Learning Repository, CC BY 4.0; see tools/make_sample_data.py)
  const SAMPLES = [
    { id: 'iris', name: 'Iris flowers', file: 'data/samples/iris.csv', about: '150 flowers, 4 measurements, 3 species', spec: { label: 4, x: 2, y: 3 },
      cite: 'Fisher, R. (1936). Iris. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C56C76" target="_blank" rel="noopener">doi:10.24432/C56C76</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'wine', name: 'Wine cultivars', file: 'data/samples/wine.csv', about: '178 wines, 13 chemical measurements, 3 cultivars', spec: { label: 13, x: 'pca' },
      cite: 'Aeberhard, S. and Forina, M. (1992). Wine. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5PC7J" target="_blank" rel="noopener">doi:10.24432/C5PC7J</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' },
    { id: 'cancer', name: 'Breast cancer diagnosis', file: 'data/samples/breast-cancer.csv', about: '569 tumors, 30 cell measurements, benign or malignant', spec: { label: 30, x: 20, y: 27 },
      cite: 'Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C5DW2B" target="_blank" rel="noopener">doi:10.24432/C5DW2B</a>, CC BY 4.0; the copy bundled with scikit-learn, column names lightly edited.' }
  ];
  // the explain modes: [key, tab label, one-line description shown above the diagram (and as the tab's tooltip)]
  const MIXES = [
    ['classic', 'Classic', ''],
    ['detective', 'Detective', 'The plane shows the geometry of the method, the block diagram how it is built, and the evidence adds up to the verdict at ◆. Click or drag on the plane to move ◆; click any box for its math.'],
    ['story', 'Storyteller', 'Press Replay and the prediction at ◆ unfolds one step at a time, in the diagram and on the plane, with the Inspector narrating each step.'],
    ['explorer', 'Explorer', 'The ten methods, grouped by how they decide and linked by how one grows out of another. Click a method to switch to it; its block diagram follows.'],
    ['showdown', 'Showdown', 'Two methods on the same points: purple shading marks where they disagree. Move ◆ into the purple and compare their reasoning. Choose the rival under Model B.'],
    ['guess', 'Guess first', 'The regions and the reasoning are hidden. Move ◆, guess the class the method will predict there, then see why.']
  ];
  const isExt = d => d === 'own' || SAMPLES.some(s => s.id === d);
  const hpDefaults = m => Object.fromEntries(HP[m].map(h => [h[0], h[3]]));
  const fitParams = A.fitParams;

  PG.register('classify', function (body, api) {
    const P = api.params;
    const st = {
      data: M.DATASETS[P.d] || P.d === 'draw' || isExt(P.d) ? P.d : 'moons', n: +P.n || 120, noise: P.noise != null ? +P.noise : 0.2, seed: +P.seed || 1, share: P.share && +P.share < 50 ? Math.max(5, +P.share) : 50,
      view: ['one', 'two', 'all'].includes(P.view) ? P.view : 'one', A: ORDER.includes(P.m) ? P.m : 'svm', B: ORDER.includes(P.mb) ? P.mb : 'tree',
      hp: { A: hpDefaults(ORDER.includes(P.m) ? P.m : 'svm'), B: hpDefaults(ORDER.includes(P.mb) ? P.mb : 'tree') },
      hold: P.hold === '1', mode: 'inspect', addCls: 0,
      show: { conf: true, line: true, inner: true },
      // the explain mode (Classic: the plane and the Inspector only) and its place ◆, replay step, guess and score
      mix: MIXES.some(x => x[0] === P.mx) ? P.mx : 'classic', q: [0.15, 0.1], rev: -1, guess: null, score: [0, 0], dis: 0,
      // the scenario and its version (-1: a setting was changed by hand)
      scn: A.scenario(P.sn) ? P.sn : null, sv: -1
    };
    if (st.scn) st.sv = A.scenario(st.scn).variants.findIndex(v => v.key === P.sv);
    if (st.mix !== 'classic') st.view = 'one';
    for (const s of ['A', 'B']) for (const h of HP[st[s]]) { const v = P[s.toLowerCase() + '_' + h[0]]; if (v != null) st.hp[s][h[0]] = h[2] === 'seg' ? v : +v; }
    let X = [], Y = [], K = 2, isTest = [], fit = { A: null, B: null }, all = {}, dragI = -1, dragging = false;
    // EXT: a real or uploaded table { built (data-algo.js build), meta { name, text, spec, sample } }; SRC[i]: its row of point i (−1: added or moved)
    let EXT = null, SRC = [], extMsg = '', loading = '';
    if (isExt(st.data) && st.data !== 'own' && P.fx != null) st.spec = { label: +P.fl, x: P.fx === 'pca' ? 'pca' : +P.fx, y: +P.fy, scale: P.sc || undefined, keep: P.kc ? P.kc.split('|') : undefined };

    /* ---------- layout ---------- */
    const L = PG.layout(body); body.classList.add('cl-lab');
    const grow = PG.grow(body, { stick: st.mix === 'classic' });   // no scrolling inside: in a mode the lab grows with the explain panel
    const C0 = PG.col();
    const gData = PG.ui.group(L.rail, 'Data');
    let prevData = st.data;
    const selData = PG.ui.select(gData, { label: 'Dataset', value: st.data, options: [], onChange: v => pickData(v) });
    selData.input.innerHTML = `<optgroup label="Made-up shapes">${Object.entries(M.DATASETS).map(([k, t]) => `<option value="${k}">${esc(t)}</option>`).join('')}<option value="draw">Draw your own (empty)</option></optgroup><optgroup label="Real data">${SAMPLES.map(s => `<option value="${s.id}">${esc(s.name)}</option>`).join('')}</optgroup><optgroup label="Yours"><option value="own">Your data (paste or upload)…</option></optgroup>`;
    selData.input.value = st.data;
    const srcCard = PG.el(gData, 'div', 'cl-src');
    PG.ui.buttons(gData, [{ label: 'Your data…', primary: true, title: 'Paste or upload a table, or open a real dataset', onClick: () => openData() }, { label: 'Download CSV', title: 'Save the points on the plane as a table', onClick: () => exportCSV() }]);
    const sN = PG.ui.slider(gData, { label: 'Points', min: 20, max: 300, step: 10, value: st.n, onChange: v => { st.n = v; newData(); } });
    const sNoise = PG.ui.slider(gData, { label: 'Noise', min: 0, max: 0.6, step: 0.02, value: st.noise, fmt: v => v.toFixed(2), onChange: v => { st.noise = v; newData(); } });
    const sShare = PG.ui.slider(gData, { label: 'Share of class B', min: 5, max: 50, step: 5, value: st.share, fmt: v => v + '%', onChange: v => { st.share = v; newData(); } });
    const bNew = PG.ui.buttons(gData, [{ label: 'New sample', onClick: () => { st.seed++; newData(); } }]);
    const chkHold = PG.ui.check(gData, { label: 'Hold out 30% as test points', value: st.hold, onChange: v => { st.hold = v; split(); refit(); } });
    const segMode = PG.ui.seg(gData, { label: 'Clicking the plane', value: 'inspect', options: [['inspect', 'Inspect', 'Click to explain, drag a point to move it'], ['0', '+ ● A', 'Add a point of class A'], ['1', '+ ■ B', 'Add a point of class B'], ['2', '+ ▲ C', 'Add a point of class C'], ['erase', 'Erase', 'Remove the point you click']], onChange: v => { st.mode = v; } });

    // the explain modes as a tab bar above the lab
    const modeBar = PG.modes(body, MIXES, st.mix, v => setMix(v));
    let scBar = null, VER = null, sweep = null, swT = 0, strip = null;   // scenarios: the bar, every version fitted and scored, the curve, the pictures under the plane
    const gView = PG.ui.group(L.rail, 'View');
    const segView = PG.ui.seg(gView, { value: st.view, options: [['one', 'One model'], ['two', 'Compare two'], ['all', 'All ten']], onChange: v => { st.view = v; insp.pin(null); buildStage(); syncRail(); refit(); } });
    const mixOn = () => st.mix !== 'classic';
    const twoModels = () => st.view === 'two' || st.mix === 'showdown';
    function setMix(v) {
      stopStory();
      if (v !== 'classic' && st.mix === 'classic') { st.view0 = st.view; st.view = 'one'; segView.set('one', true); }
      if (v === 'classic' && st.mix !== 'classic' && st.view0) { st.view = st.view0; segView.set(st.view, true); }
      st.mix = v; st.rev = -1; st.guess = null; insp.hover(null);
      modeBar.set(v); grow.stick(v === 'classic');
      if (v === 'showdown' && st.B === st.A) { st.B = st.A === 'tree' ? 'logreg' : 'tree'; st.hp.B = hpDefaults(st.B); }
      insp.pin(null); buildStage(); syncRail(); refit();
    }
    // training step by step (Classic): the model as it is after k steps of its own training. The lab opens untrained: only the
    // points, until Train (instructor, Dec 2026). New data, another method and Reset go back to that. seen: a training has reached
    // its end on this data, and from then on a slider or a dragged point refits at once. The explain modes always show a fitted model.
    // train: { k, total, unit, first, chunk, S } or null; S: per model its own steps (null: one pass); all ten: k models are trained
    const gTrain = PG.ui.group(L.rail, 'Run · train step by step', { run: true });
    let train = null, byRunner = false, seen = !!api.finished;
    const WAIT = { err: 'Not trained yet: press Train', wait: true };
    const waiting = () => !seen && !train && !mixOn();
    const startOver = () => { train = null; trainRun.stop(); seen = !!api.finished; };
    const TRAIN_NOTE = {
      logreg: 'Training starts with every weight at 0 (50% everywhere). Each Newton step uses the slope and the curvature of the loss, so the boundary swings into place in a few steps.',
      tree: 'Splits are added level by level. Each one cuts a region where it lowers the impurity the most.',
      forest: 'Each new tree is grown on its own bootstrap sample. The forest averages their votes, so the regions get smoother as trees are added.',
      ada: 'Each round fits a small tree to the weighted points; the points it gets wrong weigh more in the next round.',
      gboost: 'Training starts from the class shares. Each round fits a small tree to what the model still gets wrong (the residuals) and adds η times it.',
      svm: 'The solver (SMO) changes two α at a time. Points whose α ends above 0 are the support vectors (ringed).',
      knn: 'Nothing to train: k-nearest neighbors only stores the points. All the work happens when it predicts.',
      gnb: 'Nothing to train step by step: naive Bayes computes each class’s means and variances in one pass.',
      lda: 'Nothing to train step by step: LDA computes the class means and one shared covariance in one pass.',
      qda: 'Nothing to train step by step: QDA computes each class’s mean and covariance in one pass.'
    };
    const startTrain = () => {
      const slots = st.view === 'all' ? [] : twoModels() ? ['A', 'B'] : ['A'], full = slots.map(s => fitOne(st[s], st.hp[s], true));
      if (full.some(m => m.err)) { train = null; return; }
      const S = full.map(m => A.trainSteps(m)), one = slots.length === 1;
      if (!slots.length) train = { total: ORDER.length, unit: 'Model', first: 0, chunk: 1 };
      else if (one) train = S[0] ? Object.assign({}, S[0], { chunk: S[0].unit === 'SMO iteration' ? Math.max(1, Math.ceil(S[0].total / 50)) : 1 }) : { total: 1, unit: 'Pass', first: 0, chunk: 1 };
      else train = { total: Math.min(50, Math.max(1, ...S.map(s => (s ? s.total : 1)))), unit: 'Step', first: 0, chunk: 1 };   // two models side by side: each does its own steps in the same time
      Object.assign(train, { k: 0, S, one });
      // every model takes about 4 s at Normal (1.3 s Fast, 12 s Slow), whether it has 5 steps or 50; a single pass is done at once
      const n = Math.ceil(train.total / train.chunk) - train.first, per = n < 2 ? 3 : n / 240; SPEEDS[0][1] = Math.min(1, per / 3); SPEEDS[1][1] = Math.min(1, per); SPEEDS[2][1] = Math.min(3, per * 3);
    };
    const SPEEDS = [['Slow', 0.01], ['Normal', 0.03], ['Fast', 0.1]];   // steps per frame; the runner reads them each frame
    const upTo = () => Math.min(train.total, train.k * train.chunk), done = () => !train || upTo() >= train.total;
    // how many of its own steps the model of slot i has done (undefined: fitted completely, also after the last step)
    const doneOf = i => { const s = train && train.S[i]; return !s || done() ? undefined : train.one ? upTo() : Math.min(s.total, Math.max(s.first, Math.round(s.total * upTo() / train.total))); };
    const trainFit = () => { byRunner = true; refit(); byRunner = false; };
    const trainRun = PG.runner(gTrain, {
      playLabel: 'Train', stepLabel: 'Step', speeds: SPEEDS, speed: 1,
      step: () => {
        if (done()) { startTrain(); if (!train) return false; }
        train.k++; if (done()) seen = true;
        trainFit();
        return !done();
      },
      reset: () => { train = null; seen = false; refit(); },
      toEnd: () => { train = null; seen = true; refit(); },
      visible: () => !!L.stage.offsetParent
    });
    const trainNote = PG.ui.note(gTrain, '');
    const unitOf = s => s.unit.replace(/^[A-Z](?=[a-z]+$)/, c => c.toLowerCase());
    function trainUI() {
      const all_ = st.view === 'all', two = twoModels(), s = all_ || two || !fit.A ? null : A.trainSteps(fit.A);
      gTrain.hidden = mixOn() || !fit.A || (!!fit.A.err && !fit.A.wait && !(train && all_));
      trainNote.textContent = all_ ? 'Trains the ten models one after the other on the same points, each with its default settings.' : two ? 'Trains both models side by side on the same points. A method without steps, such as k-nearest neighbors, is ready at once.' : TRAIN_NOTE[st.A] || '';
      // short enough for one line, so the rail does not move
      trainRun.info(waiting() ? 'Not trained yet.' : !done() ? `${train.unit} ${upTo()} of ${train.total}`
        : all_ ? 'All ten are trained.' : two ? 'Both are trained.' : s ? `Trained: ${s.total} ${unitOf(s)}${s.total === 1 ? '' : 's'}` : 'Fitted in one pass.');
    }
    const gA = PG.ui.group(L.rail, 'Model'), gB = PG.ui.group(L.rail, 'Second model');
    const gShow = PG.ui.group(L.rail, 'Show');
    PG.ui.check(gShow, { label: 'Confidence as shading', value: true, onChange: v => { st.show.conf = v; repaintAll(); } });
    PG.ui.check(gShow, { label: 'Decision boundary', value: true, onChange: v => { st.show.line = v; repaintAll(); } });
    PG.ui.check(gShow, { label: 'Inside the model (splits, support vectors, Gaussians)', value: true, onChange: v => { st.show.inner = v; draw(); } });
    const met = PG.ui.metrics(L.rail, ['Train accuracy', 'Test accuracy', 'Log loss']);
    // two models: one row each, so B's scores are not left out (the tiles above then show A)
    const metAB = PG.el(L.rail, 'div', 'pg-abt'); metAB.hidden = true;
    const metNote = PG.ui.note(L.rail, '');

    function modelControls(slot) {
      const g = slot === 'A' ? gA : gB;
      g.innerHTML = '';
      // two models: A and B carry the badge colors their planes use (B is the dashed purple rival in the Showdown)
      PG.ui.abHead(g, twoModels() ? slot : null, slot === 'A' ? (twoModels() ? 'Model A' : 'Model') : st.mix === 'showdown' ? 'Model B (the rival)' : 'Model B', slot === 'A' ? 'slate' : 'purple');
      PG.ui.select(g, { label: 'Method', value: st[slot], options: ORDER.map(k => [k, A.MODELS[k].name]), onChange: v => { st[slot] = v; st.hp[slot] = hpDefaults(v); if (slot === 'A') st.guess = null; startOver(); modelControls(slot); refit(); } });
      for (const [key, label, type, def, o] of HP[st[slot]]) {
        const cur = st.hp[slot][key];
        if (type === 'seg') PG.ui.seg(g, { label, value: String(cur), options: o, onChange: v => { st.hp[slot][key] = v; refit(); } });
        else if (type === 'log') PG.ui.slider(g, { label, min: Math.log10(o[0]) * 20, max: Math.log10(o[1]) * 20, step: 1, value: cur, map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(Math.log10(v) * 20), fmt: v => (v >= 100 ? v.toFixed(0) : v >= 1 ? v.toPrecision(3) : v.toPrecision(2)), onInput: v => { st.hp[slot][key] = v; refitSoon(); } });
        else PG.ui.slider(g, { label, min: o[0], max: o[1], step: type === 'int' ? 1 : o[2], value: cur, fmt: v => (type === 'int' ? String(v) : v.toFixed(2)), onInput: v => { st.hp[slot][key] = v; refitSoon(); } });
      }
      if (st[slot] === 'gnb') PG.ui.note(g, 'No settings: the means and variances come straight from the data.');
      if (st[slot] === 'lda') PG.ui.note(g, 'No settings: class means and one shared covariance come straight from the data.');
      if (st[slot] === 'svm') PG.ui.note(g, 'γ is used by the RBF and polynomial kernels; the degree only by the polynomial kernel.');
    }
    function syncRail() { gView.hidden = mixOn(); gB.hidden = !twoModels(); gA.hidden = st.view === 'all'; modelControls('A'); if (twoModels()) modelControls('B'); }

    /* ---------- stage: one, two or ten canvases ---------- */
    let cvs = [], diag = null;   // cvs: { cv, slot, model key, cache }; diag: the explain panel of a mode
    const oB = { slot: 'B' };   // the rival's probability grid in a showdown (drawn on the one plane)
    // a wide stage puts the panel beside the plane, a tall one under it
    const sideBySide = () => { if (diag) L.stage.classList.toggle('cl-side', L.stage.clientWidth > 860); };   // by width only: the height follows the panel
    function buildStage() {
      L.stage.innerHTML = ''; cvs = []; diag = null; strip = null;
      L.stage.className = 'pg-stage cl-' + st.view;
      if (mixOn()) {
        // one plane, and beside or under it the panel with the diagram, the evidence, the map or the guess
        L.stage.classList.add('cl-mixs');
        const c = PG.canvas(L.stage, { label: 'The plane with the training points, the decision regions and the place ◆', drag: true });
        cvs.push({ c, slot: 'A' }); attach(cvs[0]);
        diag = PG.el(L.stage, 'div', 'cl-diag');
        diag.setAttribute('aria-live', 'polite');
        wireDiag(diag); sideBySide();
        return;
      }
      if (st.view === 'all') {
        ORDER.forEach(k => { const c = PG.canvas(L.stage, { label: A.MODELS[k].name + ' on the same points', caption: SHORT[k] }); c.el.classList.add('cl-mini'); cvs.push({ c, key: k, slot: null }); });
      } else {
        const slots = st.view === 'two' ? ['A', 'B'] : ['A'];
        slots.forEach(s => { const c = PG.canvas(L.stage, { label: 'The plane with the training points and the decision regions', drag: true }); cvs.push({ c, slot: s }); });
      }
      if (withStrip()) buildStrip();
      cvs.forEach(o => attach(o));
    }
    if (!document.getElementById('cl-style')) {
      const s = document.createElement('style'); s.id = 'cl-style';
      s.textContent = '.pg-stage.cl-two{grid-template-columns:1fr 1fr}.pg-stage.cl-all{grid-template-columns:repeat(5,minmax(0,1fr));grid-template-rows:none;align-content:center}.pg-stage.cl-all .pg-cv{aspect-ratio:1}.pg-stage.cl-all .pg-cv{cursor:pointer}@media (max-width:760px){.pg-stage.cl-two{grid-template-columns:1fr}.pg-stage.cl-all{grid-template-columns:repeat(2,minmax(0,1fr))}.pg-stage.cl-all .pg-cv{min-height:0}}'
        + '.pg-stage.cl-mixs{grid-template-rows:22em auto;align-content:start}.pg-stage.cl-mixs.cl-side{grid-template-rows:minmax(26em,1fr);grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);align-content:stretch}.pg-stage.cl-mixs.cl-side .pg-cv{position:sticky;top:var(--pg-top);align-self:start;height:min(calc(100vh - 54px - 1.6em),40em)}'
        + '.cl-diag{min-width:0;align-self:start;border:1px solid var(--line);border-radius:8px;background:var(--surface);padding:.5em .75em .7em;font-size:.9em}'
        + '.cl-dh{font:600 .74em var(--head);letter-spacing:.08em;text-transform:uppercase;color:var(--ink-2);margin:.5em 0 .2em}.cl-dh:first-child{margin-top:0}.cl-dh b{color:var(--ink)}'
        + '.cl-sep{border-top:1px solid var(--line);margin:.7em 0 .4em}.cl-bar2{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em;font-size:.9em;color:var(--ink-2)}'
        + '.cl-verdict{padding:.45em .7em;border-radius:7px;margin:.1em 0 .5em;font-weight:600;line-height:1.4;background:color-mix(in srgb,var(--c) 14%,var(--surface))}'
        + '.cl-gwrap{position:relative}.cl-ghide{visibility:hidden}.cl-gwrap .cl-guess{position:absolute;inset:0 0 auto 0}.cl-guess{text-align:center;padding:1.2em .5em}.cl-guess .btn{font-size:1em;padding:.5em 1.4em;margin:.3em;border:2px solid var(--c);color:var(--c);background:var(--surface)}.cl-guess .btn:hover{background:color-mix(in srgb,var(--c) 12%,var(--surface))}'
        + '.cl-empty{color:var(--ink-2);padding:2em 1em;text-align:center}'
        + '@media (max-width:760px){.cl-lab .pg-dock .pg-run{min-height:82px}.pg-stage.cl-mixs{grid-template-rows:84vw auto}.pg-stage.cl-mixs .pg-cv{min-height:0}}'
        + '.pg-stage.cl-scn{grid-template-rows:minmax(0,1fr) auto}.cl-strip{display:flex;gap:.6em;min-width:0}.cl-vb{flex:0 0 auto;width:10.4em;display:flex;flex-direction:column;gap:.3em;padding:.35em .35em .4em;border:1.5px solid var(--line);border-bottom:4px solid var(--c);border-radius:8px;background:var(--surface);color:var(--ink);font:600 .8em/1.2 var(--ui);text-align:left;cursor:pointer}.cl-vb:hover{border-color:var(--c)}.cl-vb[aria-pressed="true"]{border-color:var(--c);box-shadow:0 0 0 1.5px var(--c)}.cl-vb .pg-cv{width:100%;aspect-ratio:1;min-height:0!important;border-radius:5px}.cl-vb span{display:block}.cl-vb span b{display:inline-grid;place-items:center;width:1.5em;height:1.5em;border-radius:50%;background:var(--c);color:var(--surface);font-size:.95em}.cl-strip .cl-ch{flex:1 0 15.5em;min-width:0;min-height:10em}.cl-vb{flex-shrink:1;min-width:0;justify-content:center}@media (max-width:760px){.cl-strip{flex-wrap:wrap}.cl-vb{flex:1 1 0;width:0}.pg-stage .cl-strip .cl-ch{flex:1 1 100%;min-height:15em}}'
        + PG.clviews.CSS;
      document.head.appendChild(s);
    }

    /* ---------- scenarios: ready-made cases, every version fitted to the same points and scored on the same new points ---------- */
    const curS = () => A.scenario(st.scn), withStrip = () => !!st.scn && !mixOn() && st.view === 'one', shortName = v => v.name.replace(/^[^:]*: /, '');
    const DATAKEYS = ['d', 'n', 'noise', 'share', 'hold'];   // not the seed: "New sample" keeps the scenario, and shows whether its claim holds again
    const SETKEYS = [...new Set(ORDER.flatMap(m => Object.keys(A.HPDEF[m])))].map(k => 'a_' + k);
    const pct = v => (100 * v).toFixed(0) + '%';
    const RES = { loss: r => `log loss ${F(r.loss, 2)}`, rare: r => `finds ${pct(r.foundB / r.nB)} of B`, acc: r => `new points ${pct(r.test)}` };
    function buildScen() {
      scBar = PG.scenarios(body, {
        list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: applyScen, leave: () => { endScen(); syncRail(); refit(); },
        free: ['Every setting is yours. Or pick a scenario: it sets up points and a method for one idea, with two or three versions side by side.', 'Changing a setting later never breaks anything: click a version again to get it back.'],
        changed: 'You changed a setting. The chart below the plane marks where you are now; click a version above to go back to it.'
      });
    }
    const shown = () => seen || mixOn();   // the results of the versions wait for the first training too
    function paintScen() {
      if (!scBar) return; scBar.paint();
      const s = curS(); if (s && VER) scBar.results(i => (!shown() ? 'not trained yet' : VER[i].r ? RES[s.by || 'acc'](VER[i].r) : 'not fitted'));
    }
    function endScen() {
      if (!st.scn) return;
      st.scn = null; st.sv = -1; VER = null; sweep = null; clearTimeout(swT);
      [gTrain, gA, metNote, L.insp].forEach(e => { e.style.minHeight = ''; });
      buildStage(); paintScen();
    }
    function applyScen(key, vi) {
      const s = A.scenario(key); if (!s) return;
      const o = A.scenarioSet(s, vi), stay = st.scn === key;   // another version of the same scenario keeps the points, also the ones you moved
      trainRun.stop(); loading = ''; extMsg = '';
      Object.assign(st, { scn: key, sv: vi, A: o.m, guess: null }); st.hp.A = A.hpOf(o);
      if (st.view === 'all') st.view = 'one'; else if (!stay && !mixOn()) st.view = 'one';
      segView.set(st.view, true); insp.pin(null);
      if (!stay) {
        Object.assign(st, { data: o.d, n: o.n, noise: o.noise, seed: o.seed, share: +o.share || 50, hold: !!o.hold, spec: null }); EXT = null; VER = null;
        selData.input.value = o.d; sN.set(o.n, true); sNoise.set(o.noise, true); sShare.set(st.share, true); chkHold.set(st.hold, true);
      }
      if (!stay || !!strip !== withStrip()) buildStage();
      syncRail(); if (stay) refit(); else { newData(); reserve(); }
    }
    // which version do the settings match? Other data: the scenario is over
    function matchScen(o) {
      const s = curS(); if (!s) return;
      const m = PG.matchScenario(s, o, { set: A.scenarioSet, data: DATAKEYS, keys: DATAKEYS.concat('m', SETKEYS), cur: st.sv });
      if (m == null) endScen(); else { st.sv = m; o.sn = s.key; if (m >= 0) o.sv = s.variants[m].key; }
    }
    function runVersions() {
      const s = curS(), ids = trainIdx(), Xt = ids.map(i => X[i]), Yt = ids.map(i => Y[i]), N = A.fresh({ d: st.data, noise: st.noise, seed: st.seed, share: st.share });
      VER = s.variants.map((v, i) => { const o = A.scenarioSet(s, i), m = fitOne(o.m, A.hpOf(o), true); return { m, o, r: m.err ? null : A.scoresOf(m, Xt, Yt, N.X, N.y), cache: null }; }); VER.N = N;
      clearTimeout(swT); sweep = null;
      if (s.sweep && !VER[0].m.err) {   // the curve in small pieces, so that the page stays alive
        const xs = s.sweep[1], pts = (sweep = []);
        const go = () => { const t0 = performance.now(); while (pts.length < xs.length && performance.now() - t0 < 20) pts.push(A.sweepAt(s, xs[pts.length], Xt, Yt, VER[0].m.Kt, N)); if (pts.length < xs.length) swT = setTimeout(go, 0); else drawStrip(); };
        swT = setTimeout(go, 0);
      }
    }
    // the rail (on phones also the dock and the Inspector) keeps one height for all versions of a scenario
    function reserve() {
      const els = [gTrain, gA, metNote], phone = matchMedia('(max-width: 760px)').matches;
      if (!st.scn || !VER || !L.stage.offsetParent) return;
      const A0 = st.A, hp0 = st.hp.A, f0 = fit.A, top = els.map(() => 0), show = () => { modelControls('A'); trainUI(); metrics('1000'); };   // room for the longest time
      els.forEach(e => { e.style.minHeight = ''; });
      VER.forEach(q => { st.A = q.o.m; st.hp.A = A.hpOf(q.o); fit.A = q.m; show(); els.forEach((e, i) => { top[i] = Math.max(top[i], Math.ceil(e.getBoundingClientRect().height)); }); });
      st.A = A0; st.hp.A = hp0; fit.A = f0; show(); metrics();
      els.forEach((e, i) => { e.style.minHeight = top[i] + 'px'; });
      L.insp.style.minHeight = phone ? '33em' : '';
    }
    // under the plane: a small plane per version, and a chart that compares them
    function buildStrip() {
      const s = curS(); L.stage.classList.add('cl-scn');
      const el = PG.el(L.stage, 'div', 'cl-strip');
      const vs = s.variants.map((v, i) => {
        const b = PG.el(el, 'button', 'cl-vb'); b.type = 'button'; b.style.setProperty('--c', `var(--p-${PG.SCN_COL[i]})`); b.title = `Show “${v.name}” on the large plane`;
        const c = PG.canvas(b, { label: `The regions of version ${i + 1}, ${v.name}`, passive: true }); PG.el(b, 'span', '', `<b>${i + 1}</b> ${esc(shortName(v))}`);
        b.addEventListener('click', () => applyScen(s.key, i)); return { b, c };
      });
      strip = { vs, chart: PG.canvas(el, { cls: 'cl-ch', label: 'Scores of the versions on the training points and on new points', passive: true }) };
    }
    function drawStrip(C) {
      if (!strip || !strip.chart.visible() || !VER) return;
      C = C || PG.col();
      strip.vs.forEach(({ b, c }, i) => {
        const q = VER[i], f = c.fit(), v = PG.view(BOX, f.w, f.h, { equal: true, pad: 2 }), ctx = f.ctx;
        b.setAttribute('aria-pressed', String(i === st.sv)); paintField(ctx, shown() ? q : { m: WAIT }, v, C, 4);
        if (!q.m.err) q.m.ids.forEach(k => PG.marker(ctx, v.X(X[k][0]), v.Y(X[k][1]), X.length > 200 ? 1.5 : 2, Y[k], C.cls[Y[k]], PG.rgba(C.surface, 0.85), 0.6));
      });
      const { ctx, w, h } = strip.chart.fit(); ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h);
      if (!shown()) PG.text(ctx, w < 300 ? 'Press Train first' : 'Press Train: this chart then compares the versions', w / 2, h / 2, { C, size: 12, align: 'center', color: C.ink2 });
      else if (curS().sweep) drawSweep(ctx, w, h, C); else drawBars(ctx, w, h, C);
    }
    const axes = (ctx, w, h, C, y0, y1, step, fmt) => {
      const b = { l: 42, r: w - 12, t: 30, b: h - 36 }, Y_ = v => b.b - (v - y0) / (y1 - y0) * (b.b - b.t);
      for (let t = y0; t <= y1 + 1e-9; t += step) { ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(b.l, Y_(t)); ctx.lineTo(b.r, Y_(t)); ctx.stroke(); PG.text(ctx, fmt(t), b.l - 6, Y_(t), { C, size: 11, align: 'right', color: C.ink2 }); }
      return Object.assign(b, { Y: Y_ });
    };
    // training (dashed) and new points (solid) as the setting changes; every version sits on the curve with its number
    function drawSweep(ctx, w, h, C) {
      const s = curS(), [key, xs, name, log] = s.sweep, loss = s.by === 'loss', T_ = r => (loss ? r.lossT : r.train), V_ = r => (loss ? r.loss : r.test);
      if (!sweep || sweep.length < xs.length) { PG.text(ctx, 'Working out the curve…', w / 2, h / 2, { C, align: 'center', color: C.ink2 }); return; }
      const all = sweep.concat(VER.map(q => q.r)).flatMap(r => [T_(r), V_(r)]), lo = loss ? 0 : Math.max(0, Math.floor(Math.min(...all) * 5) / 5), hi = loss ? Math.max(0.5, Math.ceil(Math.max(...all) * 2) / 2) : 1;
      const b = axes(ctx, w, h, C, lo, hi, loss ? (hi > 1.5 ? 0.5 : 0.25) : hi - lo > 0.45 ? 0.2 : 0.1, t => (loss ? t.toFixed(hi > 1.5 ? 1 : 2) : pct(t)));
      const u = log ? Math.log : x => x, X_ = x => b.l + 8 + (u(x) - u(xs[0])) / (u(xs[xs.length - 1]) - u(xs[0])) * (b.r - b.l - 16);
      const line = (g, col, dash, lw) => { ctx.beginPath(); sweep.forEach((r, i) => ctx[i ? 'lineTo' : 'moveTo'](X_(r.x), b.Y(g(r)))); ctx.setLineDash(dash); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.stroke(); ctx.setLineDash([]); };
      line(T_, C.ink2, [5, 4], 2); line(V_, C.ink, [], 2.6);
      const t1 = (loss ? 'log loss, ' : '') + 'training'; ctx.font = `600 11px ${C.font}`;
      let lx = b.l + 62 + ctx.measureText(t1 + 'new points').width < w - 4 ? b.l : 8; const leg = (t, col, dash, lw) => { ctx.setLineDash(dash); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath(); ctx.moveTo(lx, 14); ctx.lineTo(lx + 20, 14); ctx.stroke(); ctx.setLineDash([]); PG.text(ctx, t, lx + 25, 14, { C, size: 11 }); ctx.font = `600 11px ${C.font}`; lx += 37 + ctx.measureText(t).width; };
      leg(t1, C.ink2, [5, 4], 2); leg('new points', C.ink, [], 2.6);
      PG.text(ctx, name, (b.l + b.r) / 2, h - 9, { C, size: 11.5, bold: true, align: 'center' });
      const onCurve = q => q.o.m === s.set.m, used = [];
      VER.forEach((q, i) => {   // a version of another method has no place on this axis: a level line
        if (!q.r) return; const col = C[PG.SCN_COL[i]], y = b.Y(V_(q.r));
        if (onCurve(q)) { const x = q.o['a_' + key], px = X_(x); PG.text(ctx, String(x), px, b.b + 11, { C, size: 11, align: 'center', color: C.ink2 }); used.push(px); badge(ctx, i, px, y, C); }
        else { ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.setLineDash([2, 4]); ctx.beginPath(); ctx.moveTo(b.l, y); ctx.lineTo(b.r, y); ctx.stroke(); ctx.setLineDash([]); badge(ctx, i, b.l + 14, y, C); }
      });
      [xs[0], xs[xs.length - 1]].forEach(x => { if (used.every(p => Math.abs(p - X_(x)) > 24)) PG.text(ctx, String(x), X_(x), b.b + 11, { C, size: 11, align: 'center', color: C.ink2 }); });
      if (st.sv < 0 && st.A === s.set.m && !train && fit.A && !fit.A.err) {   // a setting changed by hand
        const x = st.hp.A[key], px = Math.max(b.l + 8, Math.min(b.r - 8, X_(x))), r = A.scoresOf(fit.A, [], [], VER.N.X, VER.N.y); ctx.strokeStyle = C.maroon; ctx.lineWidth = 1.6; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(px, b.t); ctx.lineTo(px, b.b); ctx.stroke(); ctx.setLineDash([]);
        PG.marker(ctx, px, b.Y(Math.max(lo, Math.min(hi, V_(r)))), 5, 0, C.maroon, C.surface, 2); PG.text(ctx, 'now', px, b.t - 5, { C, size: 11, bold: true, align: 'center', color: C.maroon, halo: true });
      }
    }
    const badge = (ctx, i, x, y, C) => { ctx.beginPath(); ctx.arc(x, y, i === st.sv ? 10 : 8.5, 0, 7); ctx.fillStyle = C[PG.SCN_COL[i]]; ctx.fill(); ctx.strokeStyle = i === st.sv ? C.ink : C.surface; ctx.lineWidth = 2; ctx.stroke(); PG.text(ctx, String(i + 1), x, y + 0.5, { C, bold: true, size: 11.5, align: 'center', color: C.surface }); };
    // no single setting to follow: bars. A rare class: what is found of each class, one bar per version. Otherwise per version training (pale) and new points
    function drawBars(ctx, w, h, C) {
      const rare = curS().by === 'rare', b = axes(ctx, w, h, C, 0, 1, 0.25, pct), R = VER.map(q => q.r); if (R.some(r => !r)) return;
      const G = rare ? [['all points', r => r.test], ['A found', r => r.foundA / r.nA], ['B found', r => r.foundB / r.nB]].map(([t, g]) => [t, R.map((r, i) => [g(r), i, 1])])
        : R.map((r, i) => [String(i + 1), [[r.train, i, 0.4], [r.test, i, 1]]]);
      const gw = (b.r - b.l) / G.length, bw = Math.min(34, gw * 0.4);
      G.forEach(([t, L_], g) => {
        const cx = b.l + gw * (g + 0.5);
        L_.forEach(([v, i, a], j) => { const x = cx + (j - L_.length / 2) * bw + 1.5, y = b.Y(v), col = C[PG.SCN_COL[i]]; ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x, y, bw - 3, b.b - y, [4, 4, 0, 0]) : ctx.rect(x, y, bw - 3, b.b - y); ctx.fillStyle = PG.rgba(col, a); ctx.fill(); if (a < 1) { ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.stroke(); } PG.text(ctx, pct(v), x + (bw - 3) / 2, y - 8, { C, size: 11, bold: a === 1, align: 'center', halo: true }); });
        if (rare) PG.text(ctx, t, cx, h - 22, { C, size: 11.5, bold: true, align: 'center' }); else badge(ctx, g, cx, h - 22, C);
      });
      const cap = rare ? ['Right on 1,000 new points, by version', 'Right on 1,000 new points', 'Right on new points'] : ['Right: training (pale), new points (full)', 'Right: training (pale), new (full)'];
      ctx.font = `600 11px ${C.font}`; const cx0 = b.l + ctx.measureText(cap[0]).width + (rare ? 50 : 4) < w ? b.l : 8;   // a narrow chart: from the left edge
      PG.text(ctx, cap, cx0, 11, { C, size: 11, max: w - cx0 - (rare ? 50 : 0) });
      if (rare) R.forEach((_, i) => badge(ctx, i, b.r - 34 + 22 * i, 12, C));
    }

    /* ---------- data ---------- */
    function newData() {
      const ext = isExt(st.data);
      sN.el.hidden = sNoise.el.hidden = bNew.el.hidden = ext; VER = null;
      if (ext && (!EXT || (EXT.meta.sample || 'own') !== st.data)) { X = []; Y = []; SRC = []; loadExt(); }
      else if (ext) { X = EXT.built.X.map(p => p.slice()); Y = EXT.built.y.slice(); SRC = EXT.built.rows.slice(); K = EXT.built.classes.length; }
      else if (st.data === 'draw') { X = []; Y = []; SRC = []; K = 2; }
      else { const D = A.makeData({ d: st.data, n: st.n, noise: st.noise, seed: st.seed, share: st.share }); X = D.X; Y = D.y; K = D.k; SRC = X.map(() => -1); }
      if (!ext) EXT = null;
      sShare.el.hidden = ext || st.data === 'draw' || K > 2;   // only made-up shapes with two classes
      prevData = st.data; paintSrc(); extMsg = ''; st.guess = null; startOver();   // a message shows once, with the data it is about
      split(); save(); refit();
    }
    // a sample from its file, or your own table from this browser's storage (links never carry it)
    function loadExt() {
      const want = st.data, s = SAMPLES.find(x => x.id === want);
      if (!s) {
        const m = PG.data.recall('classify');
        if (m && m.text) { const b = PGA.data.build(PGA.data.parse(m.text), m.spec); if (!b.error) { useExt(b, m); return; } }
        extMsg = 'Your own table is not part of the link and was not remembered in this browser, so the lab opened Two moons. Choose “Your data…” to open it again.';
        st.data = 'moons'; selData.input.value = 'moons'; newData(); return;
      }
      loading = s.name;
      PG.data.sample(s).then(text => {
        if (st.data !== want) return;
        loading = '';
        const spec = Object.assign({ maxClasses: 3, maxRows: 300, seed: 1 }, st.spec || s.spec), b = PGA.data.build(PGA.data.parse(text), spec);
        if (b.error) { extMsg = b.error; st.spec = null; st.data = 'moons'; selData.input.value = 'moons'; newData(); return; }
        useExt(b, { name: s.name, text, spec, sample: s.id });
      }, () => { loading = ''; extMsg = `${s.name} could not be loaded. Check the connection and try again.`; st.data = 'moons'; selData.input.value = 'moons'; newData(); });
    }
    function useExt(b, meta) {
      EXT = { built: b, meta }; st.data = meta.sample || 'own'; st.spec = meta.spec; selData.input.value = st.data;
      insp.pin(null); newData();
    }
    function pickData(v) {
      loading = '';
      if (v === 'own' && !(EXT && !EXT.meta.sample) && !PG.data.recall('classify')) { selData.input.value = prevData; openData(); return; }
      st.data = v; st.spec = null; newData();
    }
    function openData(file) {
      PG.data.open({
        host: body, title: 'Classifier studio needs a class label (up to three classes) and two number columns, or the principal components of many.',
        samples: SAMPLES, maxClasses: 3, maxRows: 300, file,
        current: EXT && !file ? Object.assign({ remembered: !EXT.meta.sample && !!PG.data.recall('classify') }, EXT.meta) : null,
        onUse: (b, meta) => {
          if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('classify', meta)) extMsg = 'This browser would not store the table (too large or private mode); it stays until you leave the page.'; } else PG.data.forget('classify'); }
          useExt(b, meta);
        }
      });
    }
    function exportCSV() {
      const ax = EXT ? EXT.built.axes : null, names = CLS.map((l, c) => (EXT && EXT.built.classes[c] != null ? EXT.built.classes[c] : l));
      const head = ax ? [ax[0].name, ax[1].name, 'class'] : ['x1', 'x2', 'class'];
      const rows = X.map((x, i) => (ax ? [PGA.data.unscale(ax[0], x[0]), PGA.data.unscale(ax[1], x[1])] : x).map(v => +v.toPrecision(6)).concat([names[Y[i]]]));
      PG.data.download((EXT ? EXT.meta.name.replace(/\.\w+$/, '').replace(/\W+/g, '-').toLowerCase() : st.data) + '-points.csv', PGA.data.toCSV(head, rows));
    }
    function paintSrc() {
      if (!EXT) { srcCard.hidden = !extMsg; srcCard.innerHTML = extMsg ? `<p class="pg-note">${esc(extMsg)}</p>` : ''; return; }
      const b = EXT.built, C = PG.col();
      srcCard.hidden = false;
      srcCard.innerHTML = `<div><b>${esc(EXT.meta.name)}</b> <span class="pg-note">· ${b.X.length} of ${b.report.rows} rows</span></div>
<div>${b.classes.map((c, k) => `<span class="cl-dot" style="--c:${C.cls[k]}">${['●', '■', '▲'][k]} ${CLS[k]}</span> ${esc(c)} <span class="pg-note">(${b.counts[k]})</span>`).join('<br>')}</div>
<div class="pg-note">x₁: ${esc(b.axes[0].name)}<br>x₂: ${esc(b.axes[1].name)}</div>` + (extMsg ? `<p class="pg-note">${esc(extMsg)}</p>` : '');
    }
    function split() {
      isTest = A.splitTest(X.length, st.seed, st.hold); VER = null;
    }
    const trainIdx = () => X.map((_, i) => i).filter(i => !isTest[i]);
    function save() {
      const ext = isExt(st.data), o = { d: st.data, n: ext ? '' : st.n, noise: ext ? '' : st.noise, seed: ext ? '' : st.seed, view: st.view, m: st.A, hold: st.hold ? 1 : '' };
      if (ext && st.data !== 'own' && st.spec) Object.assign(o, { fl: st.spec.label, fx: st.spec.x, fy: st.spec.x === 'pca' ? '' : st.spec.y, sc: st.spec.scale || '', kc: (st.spec.keep || []).join('|') });
      for (const [k, v] of Object.entries(st.hp.A)) o['a_' + k] = v;
      if (st.share < 50 && !ext) o.share = st.share;
      if (st.mix !== 'classic') o.mx = st.mix;
      matchScen(o);
      if (twoModels()) { o.mb = st.B; for (const [k, v] of Object.entries(st.hp.B)) o['b_' + k] = v; }
      api.save(o);
    }

    /* ---------- fitting ---------- */
    let soon = 0;
    const refitSoon = () => { cancelAnimationFrame(soon); soon = requestAnimationFrame(refit); };
    function fitOne(key, hp, now) {   // now: fit it even while the lab waits for Train (to count its steps, to score the versions)
      if (loading) return { err: `Loading ${loading}…` };
      const ids = trainIdx(), Xt = ids.map(i => X[i]), Yt = ids.map(i => Y[i]);
      const Kt = Math.max(2, ...Yt.map(v => v + 1));
      const present = new Set(Yt);
      if (Xt.length < 2 || present.size < 2) return { err: 'Add points of at least two classes.' };
      for (let c = 0; c < Kt; c++) if (!present.has(c)) return { err: `Class ${CLS[c]} has no training points: add some, or erase the higher class.` };
      if ((key === 'lda' || key === 'qda') && [...Array(Kt).keys()].some(c => Yt.filter(v => v === c).length < 3)) return { err: 'Discriminant analysis needs at least three points per class.' };
      if (!now && waiting()) return WAIT;
      try {
        const t0 = performance.now(), m = A.MODELS[key].fit(Xt, Yt, Kt, fitParams(key, hp));
        m.ms = performance.now() - t0; m.ids = ids; m.key = key; m.hp = hp; m.Kt = Kt;
        return m;
      } catch (e) { return { err: /singular/i.test(e.message) && (key === 'lda' || key === 'qda') ? 'The covariance is singular: some class does not vary along one axis (or along a line).' + (key === 'qda' ? ' Raise the shrinkage r above 0.' : ' Try QDA with shrinkage, or other columns.') : 'This model could not be fitted to these points (' + e.message + ').' }; }
    }
    function refit() {
      if (!byRunner && train) { train = null; trainRun.stop(); }   // any other change ends training step by step: back to the start, or once trained to the full fit
      K = Math.max(2, ...Y.map(v => v + 1));
      const at = (s, i) => fitOne(st[s], train ? Object.assign({}, st.hp[s], { upTo: doneOf(i) }) : st.hp[s]);
      if (st.view === 'all') {
        const old = byRunner && train && train.k > 1 ? all : {}; all = {};
        ORDER.forEach((k, i) => (all[k] = train && i >= train.k ? WAIT : old[k] && !old[k].err ? old[k] : fitOne(k, hpDefaults(k)))); fit.A = all[st.A];
      } else { fit.A = at('A', 0); fit.B = twoModels() ? at('B', 1) : null; }
      trainUI();
      cvs.forEach(o => (o.cache = null)); oB.cache = null;
      if (st.scn && !VER && !dragging) runVersions();
      if (mixOn()) {
        stopStory(); st.rev = Math.min(st.rev, -1);
        if (!dragging) mapFits = null;   // the map's ten fits wait for the end of a drag
        const s = insp.pinned;   // a box that no longer exists (fewer neighbors, an earlier stop) falls back to the decision
        if (s && s.kind === 'box') { const m = s.slot === 'B' ? fit.B : fit.A; if (!m || m.err || !PG.clviews.has(m, st.q, s.id)) insp.pin(null); }
      }
      save(); metrics(); paintScen(); draw(); renderMix(); insp.refresh();
    }
    const modelOf = o => o.m || (o.slot ? fit[o.slot] : all[o.key]);
    function metrics(ms) {   // ms: a time to write instead of the measured one (reserve)
      const m = fit.A, veil = on => { metAB.style.visibility = metNote.style.visibility = on ? 'hidden' : ''; };
      if (m && m.wait) {   // not trained yet: the note and the table are written but not shown, so the lab keeps its height when training fills them
        const f = [fit.A, fit.B];
        fit.A = fitOne(st.A, st.hp.A, true); if (f[1]) fit.B = fitOne(st.B, st.hp.B, true);
        if (!st.scn) metNote.style.minHeight = '';   // in a scenario, reserve() sets it
        metrics('1000'); if (!st.scn) metNote.style.minHeight = metNote.offsetHeight + 'px';
        [fit.A, fit.B] = f; met.set('–', isTest.some(Boolean) ? '–' : 'no test set', '–'); veil(true); return;
      }
      veil(false);
      if (!m || m.err) { met.set('–', '–', '–'); metAB.hidden = true; metNote.textContent = m ? m.err : ''; return; }
      const te = X.map((_, i) => i).filter(i => isTest[i]);
      const scores = mm => {
        if (!mm || mm.err) return null;
        const accT = A.accuracy(mm, mm.ids.map(i => X[i]), mm.ids.map(i => Y[i])), accV = te.length ? A.accuracy(mm, te.map(i => X[i]), te.map(i => Y[i])) : NaN;
        return [(100 * accT).toFixed(1) + '%', te.length ? (100 * accV).toFixed(1) + '%' : 'no test set', mm.kind === 'svm' ? 'n/a' : F(A.logLoss(mm, mm.ids.map(i => X[i]), mm.ids.map(i => Y[i])), 3)];
      };
      const sA = scores(m);
      met.set(...sA);
      const two = twoModels() && st.view !== 'all';
      metAB.hidden = !two;
      if (two) {
        const n = m.ids.length, row = (k, col, s, mm) => `<tr><th><span class="pg-abb" style="--abc:var(--p-${col})" aria-hidden="true">${k}</span> ${mm && !mm.err ? esc(SHORT[mm.key] || A.MODELS[mm.key].name) : 'not fitted'}</th>${(s || ['–', '–', '–']).map(v => `<td>${v}</td>`).join('')}</tr>`;
        metAB.innerHTML = `<table><caption>Both models: train on the same ${n} points${te.length ? `, test on the ${te.length} held out` : ' (no test set: tick “Hold out 30% as test points” to get one)'}</caption><tr><th></th><th>Train</th><th>Test</th><th>Log loss</th></tr>${row('A', 'slate', sA, m)}${row('B', 'purple', scores(fit.B), fit.B)}</table>`;
      }
      let note = `${twoModels() ? 'Model A: ' : ''}fitted in ${ms || (m.ms < 1 ? '<1' : m.ms.toFixed(0))} ms. `;
      if (m.kind === 'svm') { const nsv = new Set(m.pairs.flatMap(p => p.sv.map(t => t.i))).size; note += `${nsv} support vectors. ` + ((!ms && !done()) || m.pairs.every(p => p.converged) ? '' : 'The solver stopped before full convergence. '); }
      if (m.kind === 'tree') note += `Depth ${m.depth}, ${m.leaves} leaves. `;
      if (m.kind === 'logreg') note += `${m.names.length} features, ${m.iters} Newton steps. `;
      if (m.kind === 'svm') note += 'Log loss needs probabilities; an SVM gives scores.';
      if (twoModels() && fit.B && !fit.B.err && !fit.A.err) { const dis = X.filter((x) => A.predict(fit.A, x) !== A.predict(fit.B, x)).length; note += ` The two models disagree on ${dis} of ${X.length} points (ringed).`; }
      if (st.scn && VER) { const r = A.scoresOf(m, m.ids.map(i => X[i]), m.ids.map(i => Y[i]), VER.N.X, VER.N.y); note += ` On 1,000 new points of this shape: ${(100 * r.test).toFixed(1)}% right. The test accuracy above rests on only ${te.length} points, so it jumps about more.`; }
      metNote.textContent = note;
    }

    /* ---------- drawing ---------- */
    const pxBox = (c) => { const f = c.fit(); const v = PG.view(BOX, f.w, f.h, { equal: true, pad: 6 }); return { f, v }; };
    // the probability grid of a model over the view (cached until the model or size changes)
    function grid(o, v, step) {
      const m = modelOf(o);
      if (o.cache && o.cache.w === v.w && o.cache.h === v.h && o.cache.m === m && o.cache.step === step) return o.cache;
      const W = Math.ceil((v.X(1) - v.X(-1)) / step) + 1, H = Math.ceil((v.Y(-1) - v.Y(1)) / step) + 1, G = [];
      for (let j = 0; j < H; j++) { const row = []; for (let i = 0; i < W; i++) { const x = [-1 + 2 * i / (W - 1), 1 - 2 * j / (H - 1)]; row.push(m.proba(x)); } G.push(row); }
      o.cache = { w: v.w, h: v.h, m, step, G, W, H };
      return o.cache;
    }
    function paintField(ctx, o, v, C, step) {
      const m = modelOf(o);
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, v.w, v.h);
      if (!m || m.err) return;
      const g = grid(o, v, step), cl = C.cls.map(PG.rgb), sf = PG.rgb(C.surface), Kt = m.Kt;
      const off = document.createElement('canvas'); off.width = g.W; off.height = g.H;
      const oc = off.getContext('2d'), img = oc.createImageData(g.W, g.H), d = img.data;
      for (let j = 0; j < g.H; j++) for (let i = 0; i < g.W; i++) {
        const p = g.G[j][i], k = 4 * (j * g.W + i), top = Math.max(...p);
        let r = 0, gg = 0, b = 0; p.forEach((q, c) => { r += q * cl[c][0]; gg += q * cl[c][1]; b += q * cl[c][2]; });
        const conf = st.show.conf ? (top - 1 / Kt) / (1 - 1 / Kt) : 1, a = 0.14 + 0.44 * conf;
        if (!st.show.conf) { const c = M.argmax(p); r = cl[c][0]; gg = cl[c][1]; b = cl[c][2]; }
        d[k] = sf[0] + (r - sf[0]) * a; d[k + 1] = sf[1] + (gg - sf[1]) * a; d[k + 2] = sf[2] + (b - sf[2]) * a; d[k + 3] = 255;
      }
      oc.putImageData(img, 0, 0);
      ctx.save(); ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, 0, 0, g.W, g.H, v.X(-1), v.Y(1), v.X(1) - v.X(-1), v.Y(-1) - v.Y(1));
      ctx.restore();
      if (st.show.line) {
        ctx.strokeStyle = PG.rgba(C.ink, 0.75); ctx.lineWidth = 1.6;
        for (let c = 0; c < (Kt === 2 ? 1 : Kt); c++) gridContour(ctx, g, v, p => { let o2 = -1; p.forEach((q, cc) => { if (cc !== c && q > o2) o2 = q; }); return p[c] - o2; });
      }
    }
    // marching squares on a value computed from each cached probability vector
    function gridContour(ctx, g, v, val) {
      const sx = (v.X(1) - v.X(-1)) / (g.W - 1), sy = (v.Y(-1) - v.Y(1)) / (g.H - 1), x0 = v.X(-1), y0 = v.Y(1);
      const V = g.G.map(row => row.map(val)), lp = (u, w) => u / (u - w);
      ctx.beginPath();
      for (let j = 0; j < g.H - 1; j++) for (let i = 0; i < g.W - 1; i++) {
        const a = V[j][i], b = V[j][i + 1], cc = V[j + 1][i + 1], dd = V[j + 1][i], pts = [];
        if ((a > 0) !== (b > 0)) pts.push([i + lp(a, b), j]);
        if ((b > 0) !== (cc > 0)) pts.push([i + 1, j + lp(b, cc)]);
        if ((dd > 0) !== (cc > 0)) pts.push([i + lp(dd, cc), j + 1]);
        if ((a > 0) !== (dd > 0)) pts.push([i, j + lp(a, dd)]);
        for (let q = 0; q + 1 < pts.length; q += 2) { ctx.moveTo(x0 + pts[q][0] * sx, y0 + pts[q][1] * sy); ctx.lineTo(x0 + pts[q + 1][0] * sx, y0 + pts[q + 1][1] * sy); }
      }
      ctx.stroke();
    }
    // the legend under a plane: only the markers that are on it now
    function drawKey(o) {
      const C = PG.col(), m0 = modelOf(o), m = m0 && m0.wait ? { kind: o.slot ? st[o.slot] : o.key } : m0, ok = m && !m.err && !hidden(), test = isTest.some(Boolean), inner = ok && st.show.inner;   // the same legend before and after training, so the plane keeps its size
      const nm = c => { const s = clsName(c); return s == null ? 'class ' + CLS[c] : esc(s.length > 16 ? s.slice(0, 15) + '…' : s); };
      const it = [...Array(K).keys()].map(c => ({ s: c, fill: C.cls[c], stroke: PG.rgba(C.surface, 0.9), lw: 1, t: nm(c) }));
      if (test) it.push({ s: 0, fill: C.ink2, t: 'training point' }, { s: 0, fill: C.surface, stroke: C.ink2, lw: 2, t: 'test point' });
      if (ok) it.push({ s: 0, fill: PG.rgba(C.ink2, 0.4), stroke: C.ink, lw: 1.8, t: test ? 'training point it gets wrong' : 'point it gets wrong' });
      if (inner && m.kind === 'svm') it.push({ s: 'ring', stroke: C.ink, lw: 1.6, t: 'support vector' }, { s: 'ring', stroke: C.rose, lw: 1.6, dash: '2 2', t: 'support vector with α = C' });
      if (inner && (m.kind === 'lda' || m.kind === 'qda' || m.kind === 'gnb')) it.push({ s: 'x', r: 5, stroke: C.ink, lw: 2.5, t: 'class mean' });
      if (st.view === 'two' && !mixOn()) it.push({ s: 'ring', stroke: C.purple, lw: 2, t: 'the models disagree' });
      if (mixOn()) it.push({ s: 'dia', fill: C.ink, t: 'place explained' });
      PG.key(o.c).set(it);
    }
    function drawPoints(ctx, v, C, o, r) {
      const m = modelOf(o), other = twoModels() ? (o.slot === 'A' ? fit.B : fit.A) : null, hid = hidden();
      const sel = insp.active(), selPt = sel && sel.kind === 'pt' ? sel.id : -1;
      X.forEach((x, i) => {
        const px = v.X(x[0]), py = v.Y(x[1]), col = C.cls[Y[i]];
        if (other && !mixOn() && m && !m.err && !other.err && A.predict(m, x) !== A.predict(other, x)) { ctx.beginPath(); ctx.arc(px, py, r + 4.5, 0, 7); ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.stroke(); }
        const wrong = !hid && m && !m.err && A.predict(m, x) !== Y[i];
        if (isTest[i]) PG.marker(ctx, px, py, r, Y[i], C.surface, col, 2);
        else PG.marker(ctx, px, py, r, Y[i], col, wrong ? C.ink : PG.rgba(C.surface, 0.9), wrong ? 1.8 : 1);
        if (i === selPt || i === dragI) { ctx.beginPath(); ctx.arc(px, py, r + 6, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); }
      });
    }
    // what the selected model looks like inside, plus overlays for the inspected location
    function drawInner(ctx, v, C, m, q) {
      if (!m || m.err) return;
      const Xt = m.ids.map(i => X[i]);
      ctx.save();
      if (m.kind === 'tree' && st.show.inner) {
        ctx.strokeStyle = PG.rgba(C.ink, 0.35); ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
        for (const r of m.rects([-1, 1, -1, 1])) { ctx.strokeRect(v.X(r.box[0]), v.Y(r.box[3]), v.X(r.box[1]) - v.X(r.box[0]), v.Y(r.box[2]) - v.Y(r.box[3])); }
        ctx.setLineDash([]);
        if (q) { const leaf = m.explain(q).path.pop(); const r = m.rects([-1, 1, -1, 1]).find(t => t.node === leaf); if (r) { ctx.strokeStyle = C.purple; ctx.lineWidth = 2.5; ctx.strokeRect(v.X(r.box[0]), v.Y(r.box[3]), v.X(r.box[1]) - v.X(r.box[0]), v.Y(r.box[2]) - v.Y(r.box[3])); } }
      }
      if ((m.kind === 'lda' || m.kind === 'qda' || m.kind === 'gnb') && st.show.inner) {
        for (let c = 0; c < m.Kt; c++) {
          const S = m.kind === 'lda' ? m.Sigma : m.kind === 'qda' ? m.Sigma[c] : [[m.va[c][0], 0], [0, m.va[c][1]]];
          for (const kk of [1, 2]) { PG.ellipse(ctx, v, m.mu[c], S, kk); ctx.strokeStyle = PG.rgba(C.cls[c], kk === 1 ? 0.95 : 0.5); ctx.lineWidth = kk === 1 ? 2 : 1.2; ctx.stroke(); }
          const px = v.X(m.mu[c][0]), py = v.Y(m.mu[c][1]);
          ctx.beginPath(); ctx.moveTo(px - 6, py - 6); ctx.lineTo(px + 6, py + 6); ctx.moveTo(px + 6, py - 6); ctx.lineTo(px - 6, py + 6); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.5; ctx.stroke();
        }
      }
      if (m.kind === 'svm' && st.show.inner) {
        const svs = new Map(); m.pairs.forEach(p => p.sv.forEach(t => svs.set(t.i, t)));
        svs.forEach((t, i) => { const x = Xt[i]; ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 8.5, 0, 7); ctx.strokeStyle = t.bound ? C.rose : C.ink; ctx.lineWidth = 1.6; ctx.setLineDash(t.bound ? [2, 2] : []); ctx.stroke(); ctx.setLineDash([]); });
        if (m.Kt === 2) {   // the margin: f(x) = ±1
          ctx.strokeStyle = PG.rgba(C.ink, 0.55); ctx.lineWidth = 1.2; ctx.setLineDash([5, 4]);
          const g = grid(cvs.find(o => modelOf(o) === m), v, dragging ? 9 : 4);   // the shading grid holds σ(2f), so f = ±1 is p = σ(±2)
          for (const lev of [M.sigmoid(-2), M.sigmoid(2)]) gridContour(ctx, g, v, p => p[1] - lev);
          ctx.setLineDash([]);
        }
        if (q) { const e = m.explain(q).pairs[0]; e.terms.slice(0, 6).forEach(t => { const x = Xt[t.i]; ctx.beginPath(); ctx.moveTo(v.X(q[0]), v.Y(q[1])); ctx.lineTo(v.X(x[0]), v.Y(x[1])); ctx.strokeStyle = PG.rgba(t.contrib > 0 ? C.cls[e.b] : C.cls[e.a], 0.85); ctx.lineWidth = 1 + 4 * Math.min(1, Math.abs(t.contrib) / Math.abs(e.terms[0].contrib || 1)); ctx.stroke(); }); }
      }
      if (m.kind === 'knn' && q) {
        const nb = m.neighbors(q), far = nb[nb.length - 1].d;
        nb.forEach(t => { const x = Xt[t.i]; ctx.beginPath(); ctx.moveTo(v.X(q[0]), v.Y(q[1])); ctx.lineTo(v.X(x[0]), v.Y(x[1])); ctx.strokeStyle = PG.rgba(C.cls[Y[m.ids[t.i]]], 0.9); ctx.lineWidth = 1.6; ctx.stroke(); });
        ctx.beginPath();
        const fx = far / m.unit[0], fy = far / m.unit[1];   // all places at the distance of the last neighbor: with other units a circle becomes an ellipse
        if (m.metric === 'manhattan') { ctx.moveTo(v.X(q[0] - fx), v.Y(q[1])); ctx.lineTo(v.X(q[0]), v.Y(q[1] + fy)); ctx.lineTo(v.X(q[0] + fx), v.Y(q[1])); ctx.lineTo(v.X(q[0]), v.Y(q[1] - fy)); ctx.closePath(); }
        else ctx.ellipse(v.X(q[0]), v.Y(q[1]), fx * v.sx, fy * v.sy, 0, 0, 7);
        ctx.strokeStyle = C.purple; ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]);
      }
      if (m.kind === 'logreg' && m.degree === 1 && m.Kt === 2 && st.show.inner) {
        // the weight vector, drawn from the boundary point closest to the origin: it points toward class B
        const w = m.W[0], b = m.b[0], ww = w[0] * w[0] + w[1] * w[1];
        if (ww > 1e-9) { const p0 = [-b * w[0] / ww, -b * w[1] / ww], len = 0.25 / Math.sqrt(ww); if (Math.abs(p0[0]) < 1 && Math.abs(p0[1]) < 1) PG.arrow(ctx, v.X(p0[0]), v.Y(p0[1]), v.X(p0[0] + w[0] * len), v.Y(p0[1] + w[1] * len), { color: C.purple, lw: 2.5, head: 9 }); }
      }
      ctx.restore();
    }
    function drawQuery(ctx, v, C, q) {
      const px = v.X(q[0]), py = v.Y(q[1]);
      ctx.beginPath(); ctx.arc(px, py, 9, 0, 7); ctx.fillStyle = PG.rgba(C.surface, 0.85); ctx.fill(); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.4; ctx.stroke();
      PG.text(ctx, '?', px, py + 0.5, { C, bold: true, size: 12, align: 'center', color: C.purple });
    }
    // the table's own names and units along the edges of the plane (the math uses the rescaled numbers)
    const tick = (ax, s) => { const v = PGA.data.unscale(ax, s); return Math.abs(v) >= 1e5 || (v !== 0 && Math.abs(v) < 1e-4) ? v.toExponential(3) : String(+v.toPrecision(4)); };
    function drawAxes(ctx, v, C) {
      const ax = EXT.built.axes, o = { C, size: 11, halo: true, color: C.ink2 };
      const yb = v.Y(-1) - 9, cx = (v.X(-1) + v.X(1)) / 2, cy = (v.Y(-1) + v.Y(1)) / 2;
      ctx.strokeStyle = C.ink2; ctx.lineWidth = 1; ctx.beginPath();
      for (const s of [-0.9, 0.9]) { ctx.moveTo(v.X(s), v.Y(-1)); ctx.lineTo(v.X(s), v.Y(-1) - 4); ctx.moveTo(v.X(-1), v.Y(s)); ctx.lineTo(v.X(-1) + 4, v.Y(s)); }
      ctx.stroke();
      PG.text(ctx, 'x₁ · ' + ax[0].name, cx, yb, Object.assign({}, o, { align: 'center' }));
      for (const s of [-0.9, 0.9]) PG.text(ctx, tick(ax[0], s), v.X(s), yb, Object.assign({}, o, { align: s < 0 ? 'left' : 'right', size: 10.5 }));
      ctx.save(); ctx.translate(v.X(-1) + 9, cy); ctx.rotate(-Math.PI / 2);
      PG.text(ctx, 'x₂ · ' + ax[1].name, 0, 0, Object.assign({}, o, { align: 'center' }));
      for (const s of [-0.9, 0.9]) PG.text(ctx, tick(ax[1], s), cy - v.Y(s), 0, Object.assign({}, o, { align: s < 0 ? 'left' : 'right', size: 10.5 }));
      ctx.restore();
    }
    // ◆, the place the explain modes reason about
    function drawDiamond(ctx, v, C, q) {
      const px = v.X(q[0]), py = v.Y(q[1]);
      ctx.beginPath(); ctx.moveTo(px, py - 9); ctx.lineTo(px + 9, py); ctx.lineTo(px, py + 9); ctx.lineTo(px - 9, py); ctx.closePath();
      ctx.fillStyle = C.ink; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.8; ctx.stroke();
    }
    // a showdown: purple where the two models disagree, and the rival's boundary dashed
    function drawShowdown(ctx, v, C, step) {
      const a = fit.A, b = fit.B;
      st.dis = 0;
      if (!a || a.err || !b || b.err) return;
      const ga = grid(cvs[0], v, step), gb = grid(oB, v, step), sx = (v.X(1) - v.X(-1)) / (ga.W - 1), sy = (v.Y(-1) - v.Y(1)) / (ga.H - 1);
      let n = 0;
      ctx.fillStyle = PG.rgba(C.purple, 0.3);
      for (let j = 0; j < ga.H; j++) for (let i = 0; i < ga.W; i++) if (M.argmax(ga.G[j][i]) !== M.argmax(gb.G[j][i])) { n++; ctx.fillRect(v.X(-1) + (i - 0.5) * sx, v.Y(1) + (j - 0.5) * sy, sx + 0.5, sy + 0.5); }
      st.dis = n / (ga.W * ga.H);
      ctx.strokeStyle = C.purple; ctx.lineWidth = 2.4; ctx.setLineDash([6, 4]);
      for (let c = 0; c < (b.Kt === 2 ? 1 : b.Kt); c++) gridContour(ctx, gb, v, p => { let o2 = -1; p.forEach((q, cc) => { if (cc !== c && q > o2) o2 = q; }); return p[c] - o2; });
      ctx.setLineDash([]);
    }
    // a replay: k-NN neighbors appear one by one, the tree's region shrinks question by question
    function drawStory(ctx, v, C, m, q) {
      const seen = new Set(PG.clviews.seq(m, q).slice(0, st.rev + 1));
      if (m.kind === 'knn') {
        m.explain(q).neighbors.forEach((t, j) => { if (!seen.has('nb' + j) && !(j >= 12 && seen.has('nbm'))) return; const x = X[m.ids[t.i]]; ctx.beginPath(); ctx.moveTo(v.X(q[0]), v.Y(q[1])); ctx.lineTo(v.X(x[0]), v.Y(x[1])); ctx.strokeStyle = PG.rgba(C.cls[t.c], 0.9); ctx.lineWidth = 1.8; ctx.stroke(); });
        return;
      }
      if (m.kind === 'tree') {
        const path = m.explain(q).path, b = [-1, 1, -1, 1];
        path.forEach((n, i) => { if (!n.left || !seen.has('t' + path[i + 1].id)) return; const L = path[i + 1] === n.left; if (n.feature === 0) { if (L) b[1] = Math.min(b[1], n.threshold); else b[0] = Math.max(b[0], n.threshold); } else { if (L) b[3] = Math.min(b[3], n.threshold); else b[2] = Math.max(b[2], n.threshold); } });
        if (st.rev >= 0) { ctx.strokeStyle = C.purple; ctx.lineWidth = 2.5; ctx.setLineDash([6, 4]); ctx.strokeRect(v.X(b[0]), v.Y(b[3]), v.X(b[1]) - v.X(b[0]), v.Y(b[2]) - v.Y(b[3])); ctx.setLineDash([]); }
        return;
      }
      drawInner(ctx, v, C, m, st.rev >= 0 ? q : null);
    }
    function draw() {
      const C = PG.col();
      const sel = insp.active(), mix = mixOn(), hid = hidden();
      const q = mix ? st.q : sel ? (sel.kind === 'q' ? sel.x : sel.kind === 'pt' && X[sel.id] ? X[sel.id] : null) : null;
      cvs.forEach(o => {
        if (!o.c.visible()) return;
        if (st.view !== 'all') drawKey(o);
        const { f, v } = pxBox(o.c), ctx = f.ctx;
        const step = st.view === 'all' ? 6 : dragging ? 9 : 4;
        if (hid) { ctx.fillStyle = C.surface; ctx.fillRect(0, 0, v.w, v.h); } else paintField(ctx, o, v, C, step);
        ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(v.X(-1), v.Y(1), v.X(1) - v.X(-1), v.Y(-1) - v.Y(1));
        const m = modelOf(o);
        if (st.mix === 'showdown') drawShowdown(ctx, v, C, step);
        if (hid) { /* nothing of the model before the guess */ }
        else if (st.mix === 'story' && m && !m.err) drawStory(ctx, v, C, m, q);
        else if (st.view !== 'all') drawInner(ctx, v, C, m, q);
        if (EXT && st.view !== 'all') drawAxes(ctx, v, C);
        else if (st.view !== 'all') { const o = { C, size: 12, bold: true, halo: true, color: C.ink2 }; PG.text(ctx, 'x₁', v.X(1) - 14, v.Y(-1) - 11, o); PG.text(ctx, 'x₂', v.X(-1) + 6, v.Y(1) + (st.view === 'two' || strip ? 34 : 13), o); }
        drawPoints(ctx, v, C, o, st.view === 'all' ? 2.6 : 4.6);
        if (mix) drawDiamond(ctx, v, C, q);
        else if (q && sel.kind === 'q') drawQuery(ctx, v, C, q);
        if (m && m.wait) { if (st.view !== 'all') PG.waitTag(ctx, [m.err, 'Press Train'], v.w / 2, v.Y(-1) - 24, C); }
        else if (m && m.err) PG.text(ctx, m.err, v.w / 2, v.h / 2, { C, align: 'center', size: 13, halo: true, color: C.ink2 });
        if (strip && st.sv >= 0) { const s = curS(); const nm = s.variants[st.sv].name, p = nm.split(': '), side = v.X(-1) > 90 && p.length > 1; PG.abBadge(ctx, String(st.sv + 1), 8, 16, C[PG.SCN_COL[st.sv]], side ? p[0] + ':' : nm, { C }); if (side) PG.text(ctx, p[1], 34, 33, { C, size: 12, bold: true, halo: true }); }
        if (st.view === 'two') PG.abBadge(ctx, o.slot, 8, 16, o.slot === 'A' ? C.slate : C.purple, 'Model ' + o.slot + ' · ' + SHORT[st[o.slot]], { C });
        if (st.view === 'all' && m && !m.err) {
          const te = X.map((_, i) => i).filter(i => isTest[i]);
          const acc = te.length ? A.accuracy(m, te.map(i => X[i]), te.map(i => Y[i])) : A.accuracy(m, m.ids.map(i => X[i]), m.ids.map(i => Y[i]));
          PG.text(ctx, (100 * acc).toFixed(0) + '% ' + (te.length ? 'test' : 'train'), v.w - 6, v.h - 10, { C, align: 'right', bold: true, size: 11, halo: true, color: C.ink });
        }
      });
      drawStrip(C);
    }
    const repaintAll = () => { cvs.forEach(o => (o.cache = null)); draw(); };

    /* ---------- pointer ---------- */
    function attach(o) {
      const el = o.c.el;
      const toData = p => { const { v } = pxBox(o.c); return { v, x: [M.clamp(v.ix(p.x), -1, 1), M.clamp(v.iy(p.y), -1, 1)], inside: Math.abs(v.ix(p.x)) <= 1.02 && Math.abs(v.iy(p.y)) <= 1.02 }; };
      const nearest = (p, rad) => { const { v } = pxBox(o.c); let b = -1, bd = rad; X.forEach((x, i) => { const d = Math.hypot(v.X(x[0]) - p.x, v.Y(x[1]) - p.y); if (d < bd) { bd = d; b = i; } }); return b; };
      if (st.view === 'all') {
        const open = () => { st.A = o.key; st.hp.A = hpDefaults(o.key); st.view = 'one'; segView.set('one', true); buildStage(); syncRail(); refit(); };
        PG.pointer(el, { click: open, hover: () => insp.hover({ kind: 'model', id: o.key }), leave: () => insp.hover(null) });
        el.title = 'Open ' + A.MODELS[o.key].name;
        // keyboard: each thumbnail is a button (Enter or Space opens it; focus shows its card)
        el.setAttribute('role', 'button'); el.setAttribute('aria-label', `Open ${A.MODELS[o.key].name} (its plane on the same points)`);
        el.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } });
        el.addEventListener('focus', () => insp.hover({ kind: 'model', id: o.key }));
        return;
      }
      PG.pointer(el, {
        down: p => {
          if (st.mode !== 'inspect') return false;
          const i = nearest(p, 10), t = toData(p);
          if (mixOn()) {   // in an explain mode: a point drags the point, anywhere else moves ◆ (and keeps moving it while dragged)
            const { v } = pxBox(o.c), onQ = Math.hypot(v.X(st.q[0]) - p.x, v.Y(st.q[1]) - p.y) < 11;
            if (i >= 0 && !onQ) { dragI = i; return true; }
            if (!t.inside) return false;
            dragQ = true; moveQ(t.x, true); return true;
          }
          if (i < 0) return false; dragI = i; return true;
        },
        drag: p => { if (dragQ) { moveQ(toData(p).x, true); return; } if (dragI < 0) return; dragging = true; const t = toData(p); X[dragI] = t.x; SRC[dragI] = -1; refitSoon(); },
        up: () => { if (dragQ) { dragQ = false; moveQ(st.q); return; } if (dragging) { dragging = false; VER = null; const i = dragI; dragI = -1; refit(); if (!mixOn()) insp.pin({ kind: 'pt', id: i }); } dragI = -1; },
        click: p => {
          const t = toData(p); if (!t.inside) return;
          if (st.mode === 'inspect' && mixOn()) { const i = nearest(p, 9); if (i >= 0) moveQ(X[i].slice()); }
          else if (st.mode === 'inspect') { const i = nearest(p, 9); insp.toggle(i >= 0 ? { kind: 'pt', id: i } : { kind: 'q', id: t.x.map(a => a.toFixed(3)).join(','), x: t.x }); draw(); }
          else if (st.mode === 'erase') { const i = nearest(p, 12); if (i >= 0) { X.splice(i, 1); Y.splice(i, 1); SRC.splice(i, 1); isTest.splice(i, 1); insp.pin(null); VER = null; refit(); } }
          else { X.push(t.x); Y.push(+st.mode); SRC.push(-1); isTest.push(false); VER = null; refit(); }
        },
        hover: p => { if (st.mode !== 'inspect') return; if (mixOn()) { el.style.cursor = nearest(p, 9) >= 0 ? 'grab' : 'crosshair'; return; } const i = nearest(p, 9); const t = toData(p); insp.hover(i >= 0 ? { kind: 'pt', id: i } : t.inside ? { kind: 'q', id: t.x.map(a => a.toFixed(2)).join(','), x: t.x } : null); el.style.cursor = i >= 0 ? 'grab' : 'crosshair'; if (insp.pinned == null) drawSoon(); },
        leave: () => { if (mixOn()) return; insp.hover(null); drawSoon(); }
      });
      PG.keys(el, { at: 'the plane' });
      el.addEventListener('keydown', e => {
        const s = insp.pinned, d = { ArrowLeft: [-0.05, 0], ArrowRight: [0.05, 0], ArrowUp: [0, 0.05], ArrowDown: [0, -0.05] }[e.key];
        if (mixOn()) { if (d) { e.preventDefault(); moveQ([M.clamp(st.q[0] + d[0], -1, 1), M.clamp(st.q[1] + d[1], -1, 1)]); } return; }
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); insp.pin({ kind: 'q', id: '0,0', x: [0, 0] }); draw(); }
        else if (d) { e.preventDefault(); const x0 = s && s.x ? s.x : s && s.kind === 'pt' ? X[s.id] : [0, 0]; const x = [M.clamp(x0[0] + d[0], -1, 1), M.clamp(x0[1] + d[1], -1, 1)]; insp.pin({ kind: 'q', id: x.join(','), x }); draw(); }
      });
    }
    let dsoon = 0;
    const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(draw); };

    /* ---------- the explain modes: ◆, the panel, the replay, the guess ---------- */
    let dragQ = false, mapFits = null, storyT = 0, msoon = 0;
    const hidden = () => st.mix === 'guess' && st.guess == null;
    // move ◆; while dragging, repaint the plane and the panel each frame and leave the Inspector's math for the release
    function moveQ(x, live) {
      st.q = x; stopStory(); st.rev = -1;
      if (st.mix === 'guess' && st.guess != null) st.guess = null;
      if (insp.pinned) insp.pin(null);
      if (live) { cancelAnimationFrame(msoon); msoon = requestAnimationFrame(() => { draw(); renderMix(); }); return; }
      draw(); renderMix(); insp.refresh();
    }
    function stopStory() { clearInterval(storyT); storyT = 0; }
    const vctx = (slot) => {
      const C = PG.col(), s = insp.active();
      return {
        X, Y, C, name: c => esc(clsName(c) != null ? (clsName(c).length > 13 ? clsName(c).slice(0, 12) + '…' : clsName(c)) : CLS[c]),
        sel: s && s.kind === 'box' && (s.slot || 'A') === slot ? (slot === 'B' ? 'B|' : '') + s.id : null,
        prefix: slot === 'B' ? 'B|' : '', unit: (f, v) => (EXT ? inUnits(f, v) : ''),
        acc: k => mapAcc(k), fitOf: k => (mapFits ? mapFits[k] : k === st.A ? fit.A : null), cur: st.A
      };
    };
    // the map's accuracy of each method with its default settings (on the test points when some are held out)
    function mapAcc(k) {
      if (!mapFits) return '…';
      const m = mapFits[k]; if (!m || m.err) return 'n/a';
      const te = X.map((_, i) => i).filter(i => isTest[i]);
      const acc = te.length ? A.accuracy(m, te.map(i => X[i]), te.map(i => Y[i])) : A.accuracy(m, m.ids.map(i => X[i]), m.ids.map(i => Y[i]));
      return `${(100 * acc).toFixed(0)}% ${te.length ? 'test' : 'train'}`;
    }
    const head = (t, extra) => `<p class="cl-dh">${t}${extra ? ` <span>· ${extra}</span>` : ''}</p>`;
    function renderMix() {
      if (!diag || !mixOn()) return;
      const m = fit.A, about = MIXES.find(x => x[0] === st.mix)[2], keep = diag.scrollTop;
      if (!m || m.err) { diag.innerHTML = `<p class="cl-hint">${about}</p><p class="cl-empty">${esc(m ? m.err : 'Add points of at least two classes.')}</p>`; return; }
      const V = PG.clviews, cA = vctx('A'), C = cA.C, pred = A.predict(m, st.q), nm = c => `<span class="cl-dot" style="--c:${C.cls[c]}">${['●', '■', '▲'][c]} ${cA.name(c)}</span>`;
      const name = A.MODELS[st.A].name;
      let h = `<p class="cl-hint">${about}</p>`;
      if (st.mix === 'detective') h += head(`Block diagram · <b>${name}</b>`, 'click any box') + V.diagram(m, st.q, cA) + `<div class="cl-sep"></div>` + head('Why this prediction · the evidence adds up') + V.waterfall(m, st.q, cA);
      else if (st.mix === 'story') {
        const s = V.seq(m, st.q); cA.dim = new Set(s.slice(st.rev + 1));
        h += `<div class="cl-bar2"><button type="button" class="btn primary" data-act="play">${storyT ? 'Pause' : 'Replay'}</button><button type="button" class="btn" data-act="back">‹ Step</button><button type="button" class="btn" data-act="fwd">Step ›</button><button type="button" class="btn" data-act="reset">Reset</button><span>step ${Math.max(0, st.rev + 1)} of ${s.length}</span></div>`;
        h += head(`Block diagram · <b>${name}</b>`) + V.diagram(m, st.q, cA);
      } else if (st.mix === 'explorer') {
        if (!mapFits && !dragging) { mapFits = {}; ORDER.forEach(k => (mapFits[k] = k === st.A && JSON.stringify(st.hp.A) === JSON.stringify(hpDefaults(k)) ? m : fitOne(k, hpDefaults(k)))); }
        h += head('The ten methods', 'click one to switch') + V.map(cA) + `<div class="cl-sep"></div>` + head(`Block diagram · <b>${name}</b>`, 'click any box') + V.diagram(m, st.q, cA);
      } else if (st.mix === 'showdown') {
        const b = fit.B;
        if (!b || b.err) h += `<p class="cl-empty">Model B: ${esc(b ? b.err : 'not fitted')}</p>`;
        else {
          const p2 = A.predict(b, st.q), same = pred === p2, cB = vctx('B'), nB = A.MODELS[st.B].name;
          h += `<div class="cl-verdict" style="--c:${same ? C.green : C.purple}">At ◆: ${same ? `both say ${nm(pred)}` : `they disagree: A says ${nm(pred)}, B says ${nm(p2)}`}. They disagree on ${(100 * st.dis).toFixed(1)}% of the plane (purple).</div>`;
          h += head(`A · <b>${name}</b>`, 'solid boundary') + V.diagram(m, st.q, cA) + head(`A · why`) + V.waterfall(m, st.q, cA);
          h += `<div class="cl-sep"></div>` + head(`B · <b>${nB}</b>`, 'dashed purple boundary') + V.diagram(b, st.q, cB) + head(`B · why`) + V.waterfall(b, st.q, cB);
        }
      } else if (st.mix === 'guess') {
        const ok = st.guess === pred, P = m.proba(st.q);
        const verdict = (ok, txt) => `<div class="cl-verdict" style="--c:${ok ? C.green : C.rose}">${txt}${name} predicts ${nm(pred)}${m.kind === 'svm' ? '' : ` (${(100 * P[pred]).toFixed(P[pred] >= 0.995 ? 1 : 0)}% sure)`}. Score ${st.score[0]} of ${st.score[1]}. Move ◆ to try another place.</div>`;
        const why = head(`Block diagram · <b>${name}</b>`, 'click any box') + V.diagram(m, st.q, cA) + `<div class="cl-sep"></div>` + head('Why this prediction · the evidence adds up') + V.waterfall(m, st.q, cA);
        if (st.guess == null) {
          // the answer is laid out but invisible under the guess card, so the reveal does not change the lab's height
          h += `<div class="cl-gwrap"><div class="cl-ghide" aria-hidden="true" inert>${verdict(false, 'Not this time: ')}${why}</div><div class="cl-guess"><p class="cl-dh">Guess first</p><p>Which class will <b>${name}</b> predict at ◆?</p>${[...Array(m.Kt).keys()].map(c => `<button type="button" class="btn" data-guess="${c}" style="--c:${C.cls[c]}">${['●', '■', '▲'][c]} ${cA.name(c)}</button>`).join('')}<p class="cl-hint" style="margin-top:1em">Your score so far: ${st.score[0]} of ${st.score[1]}. The hardest places: near a boundary and far from the data.</p></div></div>`;
        } else h += verdict(ok, ok ? 'Right: ' : 'Not this time: ') + why;
      }
      diag.innerHTML = h; diag.scrollTop = keep;
    }
    // the panel's clicks: a box pins its card, the replay buttons step, a guess button reveals
    function wireDiag(el) {
      const boxOf = t => { const g = t.closest('[data-id]'); if (!g || !el.contains(g)) return null; const id = g.getAttribute('data-id'), b = id.startsWith('B|'); return { kind: 'box', slot: b ? 'B' : 'A', id: b ? id.slice(2) : id }; };
      el.addEventListener('click', e => {
        const a = e.target.closest('[data-act]'), gs = e.target.closest('[data-guess]');
        if (gs) { st.guess = +gs.dataset.guess; st.score[1]++; if (st.guess === A.predict(fit.A, st.q)) st.score[0]++; draw(); renderMix(); insp.refresh(); return; }
        if (a) { story(a.dataset.act); return; }
        const b = boxOf(e.target); if (!b) return;
        if (b.id.startsWith('m_')) { const k = b.id.slice(2); if (k !== st.A) { st.A = k; st.hp.A = hpDefaults(k); st.guess = null; modelControls('A'); refit(); } insp.pin(b); renderMix(); return; }
        if (st.mix === 'story') { stopStory(); const i = PG.clviews.seq(fit.A, st.q).indexOf(b.id); if (i >= 0) st.rev = i; draw(); }
        insp.toggle(b); renderMix();
      });
      el.addEventListener('pointerover', e => { const b = boxOf(e.target); if (b) insp.hover(b); });
      el.addEventListener('pointerleave', () => insp.hover(null));
    }
    function story(act) {
      const s = PG.clviews.seq(fit.A, st.q), show = () => { if (st.rev >= 0) insp.pin({ kind: 'box', slot: 'A', id: s[st.rev] }); else insp.pin(null); renderMix(); };
      if (act === 'play') {
        if (storyT) { stopStory(); renderMix(); return; }
        if (st.rev >= s.length - 1) st.rev = -1;
        if (PG.reduced()) { st.rev = s.length - 1; show(); return; }
        storyT = setInterval(() => { if (!diag || !diag.isConnected) { stopStory(); return; } st.rev++; show(); if (st.rev >= s.length - 1) { stopStory(); renderMix(); } }, 900);
        st.rev++; show(); return;
      }
      stopStory();
      if (act === 'reset') st.rev = -1;
      if (act === 'fwd') st.rev = Math.min(s.length - 1, st.rev + 1);
      if (act === 'back') st.rev = Math.max(-1, st.rev - 1);
      show();
    }

    /* ---------- Inspector ---------- */
    const clsName = c => (EXT && EXT.built.classes[c] != null ? EXT.built.classes[c] : null);
    const dotc = (c, C) => `<span class="cl-dot" style="--c:${C.cls[c]}">${['●', '■', '▲'][c]} ${CLS[c]}</span>` + (clsName(c) != null ? ` <span class="cl-nm">${esc(clsName(c))}</span>` : '');
    const inUnits = (f, s) => `${esc(EXT.built.axes[f].name)} = ${tick(EXT.built.axes[f], s)}`;
    // where a point or a place is in the table's own columns
    function tableFoot(sel, x) {
      if (!EXT) return '';
      const r = sel.kind === 'pt' ? SRC[sel.id] : -1;
      return `<b>In the table${r >= 0 ? `, data row ${r + 1}` : sel.kind === 'pt' ? ' (a point you added or moved)' : ''}:</b> ${inUnits(0, x[0])}, ${inUnits(1, x[1])}. The math uses the rescaled x₁, x₂.`;
    }
    if (!document.getElementById('cl-style2')) {
      const s = document.createElement('style'); s.id = 'cl-style2';
      s.textContent = '.cl-dot{color:var(--c);font:700 1em var(--ui);white-space:nowrap}.cl-two{border-top:2px solid var(--line);margin-top:.8em;padding-top:.5em}.cl-bar{display:inline-block;height:.6em;background:var(--c);border-radius:2px;vertical-align:middle;margin-right:.3em}.cl-nm{font-weight:600}.cl-src{font-size:.86em;line-height:1.4;padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--sunk);display:flex;flex-direction:column;gap:.3em}.cl-src[hidden]{display:none}.cl-src .pg-note{font-size:.95em}.cl-cite{font-size:.9em;color:var(--ink-2)}';
      document.head.appendChild(s);
    }
    const probRows = (p, C) => p.map((q, c) => [dotc(c, C), `<span class="cl-bar" style="--c:${C.cls[c]};width:${(q * 5).toFixed(2)}em"></span>${q.toFixed(3)}`]);
    const IDLE = {
      logreg: () => ({ body: '<p>Logistic regression turns a weighted sum of the features into a probability. With degree 1 the boundary is a straight line; adding squares and products of the features (polynomial degree 2, 3, …) lets it bend. The L2 penalty λ keeps the weights small, which smooths the boundary.</p>', tex: ['p(B\\mid x)=\\sigma(z)=\\frac{1}{1+e^{-z}},\\quad z=w^\\top\\phi(x)+b', '\\min_{w,b}\\ \\frac1n\\sum_i \\ell\\big(y_i,\\sigma(z_i)\\big)+\\frac{\\lambda}{2}\\lVert w\\rVert^2'] }),
      knn: () => ({ body: '<p>k-nearest neighbors (k-NN) keeps every training point. To classify a place, it finds the k closest training points and lets them vote. Small k follows every point (and its noise); large k smooths the boundary.</p>', tex: 'p(c\\mid x)=\\frac{1}{k}\\sum_{i\\in N_k(x)}\\mathbb 1[y_i=c]' }),
      gnb: () => ({ body: '<p>Gaussian naive Bayes models each class as a Gaussian whose features are independent (axis-aligned ellipses), then applies Bayes\' rule. The "naive" independence assumption makes it fast and often good enough, but it cannot tilt its ellipses.</p>', tex: 'p(c\\mid x)\\propto \\pi_c\\,\\mathcal N(x_1;\\mu_{c1},\\sigma^2_{c1})\\,\\mathcal N(x_2;\\mu_{c2},\\sigma^2_{c2})' }),
      lda: () => ({ body: '<p>Linear discriminant analysis (LDA) models every class as a Gaussian with the same covariance (the ellipses all have the same shape). The log-ratio of two classes is then linear in x, so the boundaries are straight lines.</p>', tex: '\\delta_c(x)=x^\\top\\Sigma^{-1}\\mu_c-\\tfrac12\\mu_c^\\top\\Sigma^{-1}\\mu_c+\\log\\pi_c' }),
      qda: () => ({ body: '<p>Quadratic discriminant analysis (QDA) gives every class its own covariance, so the boundaries are curves (conic sections). Shrinkage r pulls each covariance toward a circle, which helps when a class has few points.</p>', tex: '\\delta_c(x)=-\\tfrac12\\log\\lvert\\Sigma_c\\rvert-\\tfrac12(x-\\mu_c)^\\top\\Sigma_c^{-1}(x-\\mu_c)+\\log\\pi_c' }),
      tree: () => ({ body: '<p>A decision tree asks yes/no questions about one feature at a time. Each split is the threshold that lowers the impurity the most; the regions are rectangles (dashed). Deep trees memorize; shallow trees underfit.</p>', tex: ['\\text{Gini}=1-\\sum_c p_c^2,\\qquad \\text{entropy}=-\\sum_c p_c\\log_2 p_c', '\\Delta=I(\\text{parent})-\\tfrac{n_L}{n}I(L)-\\tfrac{n_R}{n}I(R)'] }),
      forest: () => ({ body: '<p>A random forest grows many trees, each on a bootstrap sample (drawn with replacement) and each trying a random feature at every split, then averages them. Averaging many different, overfit trees cancels much of their variance.</p>', tex: 'p(c\\mid x)=\\frac1T\\sum_{t=1}^T p_t(c\\mid x)' }),
      ada: () => ({ body: '<p>AdaBoost trains small trees one after another. After each round it raises the weight of the points that round got wrong, so the next tree focuses on them. The final vote weighs each tree by how accurate it was.</p>', tex: ['\\alpha_m=\\eta\\Big(\\log\\frac{1-\\varepsilon_m}{\\varepsilon_m}+\\log(K-1)\\Big)', 'w_i\\leftarrow w_i\\,e^{\\alpha_m\\mathbb 1[h_m(x_i)\\ne y_i]}'] }),
      gboost: () => ({ body: '<p>Gradient boosting adds small regression trees one at a time. Each tree is fitted to the residuals y − p of the current model (the negative gradient of the log loss), and its leaves take one Newton step. The learning rate η shrinks every step.</p>', tex: 'F_m(x)=F_{m-1}(x)+\\eta\\,h_m(x),\\qquad p(B\\mid x)=\\sigma\\big(F_M(x)\\big)' }),
      svm: () => ({ body: '<p>A support vector machine (SVM) finds the boundary with the widest margin. Only the support vectors (ringed) matter; dashed rings sit inside the margin or on the wrong side, with α at its cap C. A kernel K measures similarity, letting the boundary curve. Large C or large γ fit the training points tightly.</p>', tex: ['f(x)=\\sum_{i\\in SV}\\alpha_i y_i K(x_i,x)+b', '\\max_\\alpha \\sum_i\\alpha_i-\\tfrac12\\sum_{i,j}\\alpha_i\\alpha_j y_i y_j K(x_i,x_j),\\ \\ 0\\le\\alpha_i\\le C'] })
    };
    function explainModel(m, x, C, label) {
      const e = m.explain(x), Kt = m.Kt, name = A.MODELS[m.key].name;
      const pred = A.predict(m, x);
      const head = `<p><b>${label ? label + ' · ' : ''}${name}</b> predicts ${dotc(pred, C)}.</p>`;
      const xx = `\\mathbf x=(${T.n(x[0], 2)},\\ ${T.n(x[1], 2)})`;
      if (m.kind === 'logreg') {
        if (Kt === 2) {
          const terms = m.names.map((nm, j) => [nm, e.features[j], m.W[0][j], e.terms[0][j]]).sort((a, b) => Math.abs(b[3]) - Math.abs(a[3]));
          return { body: head + '<p>The score z adds up feature × weight, plus the bias. A positive z means class B. The sigmoid turns z into a probability.</p>',
            tex: [`z=b+\\sum_j w_j\\phi_j(\\mathbf x)=${T.n(m.b[0])}${terms.slice(0, 4).map(t => (t[3] < 0 ? '' : '+') + T.n(t[3])).join('')}${terms.length > 4 ? '+\\dots' : ''}=${T.n(e.z[0])}`, `p(B\\mid\\mathbf x)=\\sigma(${T.n(e.z[0])})=\\frac{1}{1+e^{${T.n(-e.z[0])}}}=${T.n(e.proba[1])}`],
            rows: [['feature φ', 'value · weight = term']].concat(terms.slice(0, 6).map(t => [`\\(${t[0]}\\)`, `${F(t[1], 2)} · ${F(t[2], 2)} = ${F(t[3], 3)}`])) };
        }
        return { body: head + '<p>One score per class, each a weighted sum of the features. Softmax turns the scores into probabilities that add to 1.</p>', tex: [`z_c=w_c^\\top\\phi(\\mathbf x)+b_c:\\quad ${e.z.map((v, c) => `z_${CLS[c]}=${T.n(v)}`).join(',\\ ')}`, `p(c\\mid\\mathbf x)=\\frac{e^{z_c}}{\\sum_{c'}e^{z_{c'}}}`], rows: probRows(e.proba, C) };
      }
      if (m.kind === 'knn') {
        const nb = e.neighbors, cnt = M.zeros(Kt); nb.forEach(t => (cnt[t.c] += t.w));
        const tot = cnt.reduce((a, b) => a + b, 0);
        return { body: head + `<p>The ${m.k} nearest training points (lines on the plane, inside the dashed ${m.metric === 'manhattan' ? 'diamond' : m.units === 'same' ? 'circle' : 'ellipse'}) vote${m.weights === 'distance' ? ', each weighted by 1 / distance' : ''}.${m.units === 'mm' ? ' The distances use 10 · x₁: a small step sideways counts like a large step up.' : m.units === 'std' ? ` The distances use x₁ / ${F(1 / m.unit[0], 2)} and x₂ / ${F(1 / m.unit[1], 2)}, the standard deviations of the training points.` : ''}</p>`,
          tex: `p(c\\mid\\mathbf x)=${m.weights === 'distance' ? '\\frac{\\sum_{i\\in N_k,\\,y_i=c} 1/d_i}{\\sum_{i\\in N_k}1/d_i}' : '\\frac{\\#\\{i\\in N_k: y_i=c\\}}{k}'}:\\ ${cnt.map((v, c) => `${CLS[c]}=${m.weights === 'distance' ? T.n(v / tot) : v + '/' + m.k}`).join(',\\ ')}`,
          rows: [['neighbor (class)', 'distance']].concat(nb.slice(0, 12).map((t, r) => [`${r + 1}. ${dotc(t.c, C)} #${m.ids[t.i]}`, F(t.d, 3)])).concat(nb.length > 12 ? [['…', `${nb.length - 12} more`]] : []) };
      }
      if (m.kind === 'gnb') {
        return { body: head + '<p>For each class, add the log prior and the log density of each feature on its own (independence). The largest total wins; softmax gives the probabilities.</p>',
          tex: [`\\log p(c\\mid\\mathbf x)=\\log\\pi_c+\\log\\mathcal N(x_1)+\\log\\mathcal N(x_2)-\\log Z`].concat(e.joint.map((v, c) => `${CLS[c]}:\\ ${T.n(e.logPrior[c], 2)}${e.ll[c][0] < 0 ? '' : '+'}${T.n(e.ll[c][0], 2)}${e.ll[c][1] < 0 ? '' : '+'}${T.n(e.ll[c][1], 2)}=${T.n(v, 2)}`)),
          rows: probRows(e.proba, C) };
      }
      if (m.kind === 'lda' || m.kind === 'qda') {
        const tx = m.kind === 'lda' ? e.delta.map((v, c) => `\\delta_${CLS[c]}(\\mathbf x)=${T.n(v, 3)}`) : e.parts.map((t, c) => `\\delta_${CLS[c]}=-\\tfrac12(${T.n(t.logdet, 2)})-\\tfrac12(${T.n(t.maha, 2)})+(${T.n(t.logPrior, 2)})=${T.n(e.delta[c], 2)}`);
        return { body: head + (m.kind === 'lda' ? '<p>Each class scores x with a linear function built from its mean and the shared covariance (the ellipses all have one shape). The highest score wins.</p>' : '<p>Each class scores x by its log-determinant (wider classes pay a price), the squared Mahalanobis distance from its mean, and its prior.</p>'), tex: tx, rows: probRows(e.proba, C) };
      }
      if (m.kind === 'tree') {
        const crit = m.hp.criterion === 'entropy' ? 'entropy' : 'Gini';
        const steps = e.path.map((nd, d) => {
          const cn = nd.counts.map((v, c) => `${CLS[c]}:${v}`).join(' ');
          if (!nd.left) return `<b>Leaf</b> with ${nd.n} points (${cn}), ${crit} ${F(nd.impurity, 3)}: predicts ${dotc(pred, C)}.`;
          const f = nd.feature, go = x[f] <= nd.threshold;
          return `Is \\(x_${f + 1}\\le ${T.n(nd.threshold, 3)}\\)${EXT ? ` (${inUnits(f, nd.threshold).replace(' = ', ' ≤ ')})` : ''}? <b>${go ? 'Yes' : 'No'}</b> (\\(x_${f + 1}=${T.n(x[f], 3)}\\)). This node: ${nd.n} points (${cn}), ${crit} ${F(nd.impurity, 3)}; the split lowers it by ${F(nd.gain, 3)}.`;
        });
        return { body: head + '<p>Follow the questions from the root. The leaf (purple box) predicts the share of each class among its training points.</p>', steps, tex: `p(c\\mid\\mathbf x)=\\frac{n_c(\\text{leaf})}{n(\\text{leaf})}`, rows: probRows(e.proba, C) };
      }
      if (m.kind === 'forest') {
        return { body: head + `<p>Each of the ${m.trees.length} trees gives its own leaf probabilities; the forest averages them. The bars below show each tree's probability for the winning class.</p>`, tex: `p(c\\mid\\mathbf x)=\\frac1{${m.trees.length}}\\sum_t p_t(c\\mid\\mathbf x)`,
          rows: probRows(e.proba, C).concat([['trees voting', e.votes.map((v, c) => `${CLS[c]} ${v}`).join(' · ')]]),
          mini: (ctx, w, h) => { const c = pred, n = e.perTree.length, bw = (w - 20) / n; e.perTree.forEach((p, t) => { const hh = (h - 28) * p[c]; ctx.fillStyle = PG.rgba(C.cls[M.argmax(p)], 0.85); ctx.fillRect(10 + t * bw, h - 14 - hh, Math.max(1, bw - 1.5), hh); }); ctx.strokeStyle = C.ink2; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(8, h - 14 - (h - 28) * e.proba[c]); ctx.lineTo(w - 8, h - 14 - (h - 28) * e.proba[c]); ctx.stroke(); ctx.setLineDash([]); PG.text(ctx, `each tree's p(${CLS[c]}) · dashed: the average`, 10, 9, { C, size: 10.5, color: C.ink2 }); } };
      }
      if (m.kind === 'ada') {
        return { body: head + `<p>Each of the ${e.rounds.length} small trees votes for one class with weight α (taller bars: more accurate trees). The weighted votes, turned into probabilities, decide.</p>`,
          tex: [`v_c=\\sum_m \\alpha_m\\,\\mathbb 1[h_m(\\mathbf x)=c]:\\ ${e.votes.map((v, c) => `v_${CLS[c]}=${T.n(v, 2)}`).join(',\\ ')}`],
          rows: probRows(e.proba, C).concat(e.rounds.slice(0, 5).map((r, i) => [`round ${i + 1}: error ${F(r.err, 3)}`, `α = ${F(r.alpha, 3)} → ${CLS[r.c]}`])),
          mini: (ctx, w, h) => { const n = e.rounds.length, bw = (w - 20) / n, amax = Math.max(...e.rounds.map(r => r.alpha)); e.rounds.forEach((r, t) => { const hh = (h - 28) * r.alpha / amax; ctx.fillStyle = C.cls[r.c]; ctx.fillRect(10 + t * bw, h - 14 - hh, Math.max(1, bw - 1.5), hh); }); PG.text(ctx, 'α of each round, colored by its vote here', 10, 9, { C, size: 10.5, color: C.ink2 }); } };
      }
      if (m.kind === 'gboost') {
        const series = []; let f = e.F0.slice(); series.push(Kt === 2 ? M.sigmoid(f[0]) : M.softmax(f)[pred]);
        e.steps.forEach(s => { f = f.map((v, c) => v + e.lr * s[c]); series.push(Kt === 2 ? M.sigmoid(f[0]) : M.softmax(f)[pred]); });
        const sumH = Kt === 2 ? e.steps.reduce((a, s) => a + s[0], 0) : null;
        return { body: head + `<p>The score starts at the log-odds of the class shares and each of the ${e.steps.length} trees adds a small correction. The curve shows the probability of ${CLS[pred]} after each round.</p>`,
          tex: Kt === 2 ? [`F(\\mathbf x)=F_0+\\eta\\sum_m h_m(\\mathbf x)=${T.n(e.F0[0])}+${T.n(e.lr, 2)}\\times(${T.n(sumH)})=${T.n(e.F[0])}`, `p(B\\mid\\mathbf x)=\\sigma(${T.n(e.F[0])})=${T.n(e.proba[1])}`] : [`F_c(\\mathbf x)=F_{0,c}+\\eta\\sum_m h_{m,c}(\\mathbf x):\\ ${e.F.map((v, c) => `F_${CLS[c]}=${T.n(v, 2)}`).join(',\\ ')}`],
          rows: probRows(e.proba, C),
          mini: (ctx, w, h) => { ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(10, h - 14 - (h - 28) * 0.5); ctx.lineTo(w - 10, h - 14 - (h - 28) * 0.5); ctx.stroke(); ctx.beginPath(); series.forEach((p, t) => { const px = 10 + (w - 20) * t / Math.max(1, series.length - 1), py = h - 14 - (h - 28) * p; t ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = C.cls[pred]; ctx.lineWidth = 2.2; ctx.stroke(); PG.text(ctx, `p(${CLS[pred]}) after each round (0 → ${series.length - 1})`, 10, 9, { C, size: 10.5, color: C.ink2 }); } };
      }
      if (m.kind === 'svm') {
        const kt = m.hp.kernel === 'rbf' ? `K(\\mathbf x_i,\\mathbf x)=e^{-${T.n(m.hp.gamma, 2)}\\lVert\\mathbf x_i-\\mathbf x\\rVert^2}` : m.hp.kernel === 'poly' ? `K(\\mathbf x_i,\\mathbf x)=(${T.n(m.hp.gamma, 2)}\\,\\mathbf x_i^\\top\\mathbf x+1)^{${m.hp.degree}}` : 'K(\\mathbf x_i,\\mathbf x)=\\mathbf x_i^\\top\\mathbf x';
        const pr = e.pairs[0];
        const out = { body: head + (Kt === 2 ? '<p>The score f(x) adds one term per support vector: its α·y times its similarity to x, plus b. f > 0 means class B; the dashed lines are f = ±1 (the margin). The lines on the plane go to the six largest terms.</p>' : `<p>With ${Kt} classes the SVM trains one machine per pair of classes and they vote (one-vs-one). The first pair is shown in detail.</p>`),
          tex: [kt, `f(\\mathbf x)=b+\\sum_{i}\\alpha_i y_i K(\\mathbf x_i,\\mathbf x)=${T.n(pr.bias)}+(${T.n(pr.terms.reduce((s, t) => s + t.contrib, 0))})=${T.n(pr.f)}`],
          rows: [['support vector', 'α·y × K = term']].concat(pr.terms.slice(0, 8).map(t => [`#${m.ids[t.i]} ${dotc(Y[m.ids[t.i]], C)}${t.bound ? ' (α = C)' : ''}`, `${F(t.coef, 2)} × ${F(t.k, 3)} = ${F(t.contrib, 3)}`])).concat(pr.terms.length > 8 ? [['…', `${pr.terms.length - 8} more`]] : []) };
        if (Kt > 2) out.rows = out.rows.concat(e.pairs.map(p => [`${CLS[p.a]} vs ${CLS[p.b]}`, `f = ${F(p.f, 3)} → ${CLS[p.f > 0 ? p.b : p.a]}`]));
        return out;
      }
      return { body: head };
    }
    function extAbout() {
      if (!EXT) return '';
      const b = EXT.built, ax = b.axes, s = SAMPLES.find(x => x.id === EXT.meta.sample);
      const sig = v => { const t = +v.toPrecision(4); return Math.abs(t) >= 1e5 || (t !== 0 && Math.abs(t) < 1e-3) ? T.n(t, 4) : String(t); };
      const lin = j => `\\(x_${j + 1}=${sig(ax[j].a)}\\,v_${j + 1}${ax[j].b < 0 ? '-' : '+'}${sig(Math.abs(ax[j].b))}\\)`;
      let h = `<p><b>Your data.</b> ${esc(EXT.meta.name)}: x₁ is ${esc(ax[0].name)} and x₂ is ${esc(ax[1].name)}, each rescaled so the points fit the plane: ${lin(0)} and ${lin(1)}, where \\(v_1, v_2\\) are the values in the table. Every number in the math is in these rescaled units; the table values appear under each explanation.</p>`;
      if (b.pca) h += `<p>PC1 and PC2 are the two directions along which the standardized columns vary most. PC1 leans most on ${b.pca.W[0].map((w, j) => [w, b.pca.names[j]]).sort((p, q) => Math.abs(q[0]) - Math.abs(p[0])).slice(0, 3).map(t => `${esc(t[1])} (${F(t[0], 2)})`).join(', ')}.</p>`;
      if (b.notes.length) h += `<p>${b.notes.map(esc).join(' ')}</p>`;
      if (s) h += `<p class="cl-cite">${s.cite}</p>`;
      return h;
    }
    // an explain mode with no box chosen: the decision at ◆ (or why there is none yet)
    function mixIdle() {
      if (!fit.A || fit.A.err) return { kicker: A.MODELS[st.A].name, title: 'No model yet', body: `<p>${esc((fit.A && fit.A.err) || 'Add points of at least two classes.')}</p>` };
      if (hidden()) return { kicker: 'Guess first', title: 'Make your guess', body: '<p>The Inspector opens after you guess. Move ◆ anywhere, then choose a class in the panel.</p>' };
      const c = PG.clviews.card(fit.A, st.q, null, vctx('A'));
      c.foot = 'Click any box in the diagram (or any bar of the evidence) to see its math. Showing the decision at ◆.' + (EXT ? ' ' + tableFoot({ kind: 'q' }, st.q) : '') + extAbout();
      return c;
    }
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id && (a.slot || 'A') === (b.slot || 'A'),
      idle: () => {
        if (mixOn()) return mixIdle();
        const m = st.view === 'all' ? null : fit.A, key = st.view === 'all' ? null : st.A;
        if (!key) return { kicker: 'All ten models', title: 'The same points, ten ways', body: '<p>Each map shows one model with its default settings, with its accuracy in the corner (on the test points when some are held out). Hover a map to read about the model; click it to open it on its own.</p><p>Compare how each family draws boundaries: straight lines (logistic regression, LDA, linear SVM), conics (QDA, naive Bayes), rectangles (trees and their ensembles) and smooth curves (k-NN, kernel SVM).</p>' };
        const c = IDLE[key]();
        c.kicker = A.MODELS[key].name; c.title = 'How it decides';
        c.foot = 'Click a point or anywhere on the plane to see the numbers behind that prediction. Drag a point to move it and watch the boundary react.' + (m && m.err && !m.wait ? ' ' + m.err : '') + extAbout();
        return c;
      },
      explain: sel => {
        const C = PG.col();
        if (sel.kind === 'model') { const c = IDLE[sel.id](); c.kicker = A.MODELS[sel.id].name; c.title = 'Click to open this model'; return c; }
        if (mixOn() && sel.kind !== 'box') return mixIdle();   // a hover or pin left over from Classic
        if (sel.kind === 'box') {
          const m = sel.slot === 'B' ? fit.B : fit.A;
          if (hidden() || !m || m.err) return mixIdle();
          const c = PG.clviews.card(m, st.q, sel.id, vctx(sel.slot || 'A'));
          if (!c) return mixIdle();
          if (st.mix === 'showdown') c.kicker = (sel.slot === 'B' ? 'B · ' : 'A · ') + c.kicker;
          if (st.mix === 'story') { const s = PG.clviews.seq(m, st.q), i = s.indexOf(sel.id); if (i >= 0) c.kicker = `Step ${i + 1} of ${s.length} · ` + c.kicker; }
          return c;
        }
        const x = sel.kind === 'pt' ? X[sel.id] : sel.x;
        if (!x) return null;
        const models = (st.view === 'two' ? [['A', fit.A], ['B', fit.B]] : [['', fit.A]]).filter(([, m]) => m && !m.err);
        if (!models.length) return { title: 'No model yet', body: `<p>${fit.A && fit.A.wait ? 'Press Train. Then this panel shows why the model decides as it does here.' : (fit.A && fit.A.err) || 'Add points.'}</p>` };
        const kicker = sel.kind === 'pt' ? `Training point #${sel.id} · true class ${CLS[Y[sel.id]]}${isTest[sel.id] ? ' (held out)' : ''}` : `The place x = (${F(x[0], 2)}, ${F(x[1], 2)})`;
        const parts = models.map(([lab, m]) => explainModel(m, x, C, lab));
        const preds = models.map(([, m]) => A.predict(m, x));
        let title = models.length === 2 ? (preds[0] === preds[1] ? `Both models say ${CLS[preds[0]]}` : `A says ${CLS[preds[0]]}, B says ${CLS[preds[1]]}`) : `Why ${CLS[preds[0]]}`;
        if (sel.kind === 'pt' && models.length === 1 && preds[0] !== Y[sel.id]) title = `Misclassified: true ${CLS[Y[sel.id]]}, predicted ${CLS[preds[0]]}`;
        if (models.length === 1) return Object.assign({ kicker, title, color: C.cls[preds[0]] }, parts[0], { foot: tableFoot(sel, x) });
        // two models: stack both explanations
        const html = parts.map((p, i) => `<div class="${i ? 'cl-two' : ''}">${p.body}${(Array.isArray(p.tex) ? p.tex : p.tex ? [p.tex] : []).map(t => `<div class="pg-ieq">$$${t}$$</div>`).join('')}${p.steps ? `<ol class="pg-isteps">${p.steps.map(s => `<li>${s}</li>`).join('')}</ol>` : ''}${p.rows ? `<table class="pg-irows">${p.rows.map(r => `<tr><th>${r[0]}</th><td>${r[1]}</td></tr>`).join('')}</table>` : ''}</div>`).join('');
        return { kicker, title, body: html, color: C.purple, foot: (preds[0] !== preds[1] ? 'They disagree here: compare where each explanation leans the other way. ' : '') + tableFoot(sel, x) };
      },
      onPin: () => draw()
    });

    /* ---------- start ---------- */
    buildScen(); buildStage(); syncRail(); newData(); reserve();
    if (getComputedStyle(L.stage).position === 'static') L.stage.style.position = 'relative';   // (an inline value would switch off the sticky stage)
    const offDrop = PG.data.dropTarget(L.stage, f => openData(f));
    let lastW = 0;
    const offR = PG.onResize(L.stage, () => { sideBySide(); if (L.stage.clientWidth !== lastW) { lastW = L.stage.clientWidth; reserve(); } repaintAll(); }), offT = PG.onTheme(() => { repaintAll(); renderMix(); });
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Train.</b> The lab opens with the points only. Guess where the boundary will go, then press Train and watch it form, or press Step to go one step at a time. New data or another method starts untrained again. Once a model is trained, a slider or a dragged point updates it at once.</li>
<li><b>Inspect.</b> Hover anywhere to preview; click a point or an empty place to pin it. The Inspector shows the numbers behind that prediction for the chosen model; Esc clears the pin. With the keyboard, focus the plane and use the arrow keys to move the pinned place.</li>
<li><b>Edit the data.</b> Drag any point to move it and watch every boundary react. Choose "+ A", "+ B" or "+ C" to add points of a class, or Erase to remove them. "Draw your own" starts from an empty plane.</li>
<li><b>Compare.</b> "Compare two" fits two models on the same points and rings every point where they disagree; pin one of those to read both explanations side by side. "All ten" shows every model with its default settings.</li>
<li><b>Scenarios.</b> The bar above the lab opens ready-made cases, such as a k that is too small or a tree that is too deep, with two or three versions. The small planes under the large one show all versions on the same points, and the chart compares them. The percentage under each version is its score on 1,000 new points of the same shape. “New sample” draws other points and keeps the scenario, so you can see whether the lesson holds again.</li>
<li><b>Explain modes.</b> The tabs above the lab pick a mode: "Classic" is the plane and the Inspector. The other modes add a panel about one place ◆ (click or drag on the plane to move it): <i>Detective</i> shows the method's block diagram and the evidence that adds up to its verdict; <i>Storyteller</i> replays the prediction step by step; <i>Explorer</i> maps the ten methods and how they are related; <i>Showdown</i> puts a rival method (Model B) on the same plane and shades where the two disagree; <i>Guess first</i> hides the answer until you guess. Click any box or bar for its math in the Inspector.</li>
<li><b>Your data.</b> “Your data…” opens a table: choose a .csv file, drop it on the plane, paste it, or start from a real dataset (iris flowers, wine, breast cancer). Pick the class column and two number columns, or let principal component analysis (PCA) squeeze many columns into two. The table is read in your browser and never uploaded; “Download CSV” saves the points as they are now.</li>
<li><b>Test honestly.</b> Tick "Hold out 30%" to keep some points (hollow) out of training, so the test accuracy measures generalization.</li></ul>
<h2>Things to try</h2>
<ul><li>Circles with logistic regression of degree 1, then 2: why does adding the squares \\(x_1^2, x_2^2\\) make a circle possible?</li>
<li>Overlapping blobs with k-NN, k = 1 then k = 41, with test points held out. Which k has the better test accuracy, and why does k = 1 always get 100% on the training points?</li>
<li>Open the scenario “Deep tree” and press “New sample” several times. How often does the deep tree beat the two fixes on new points?</li>
<li>Open “A rare class” and move “Share of class B” from 10% to 50%. (The scenario ends; the settings stay.) When do balanced weights stop mattering?</li>
<li>In “SVM penalty C”, drag one point of class A deep into class B and compare the three versions. Which one ignores it?</li>
<li>Compare a decision tree of depth 12 with a random forest of 100 trees, then drag one point across the boundary. Which model changes more?</li>
<li>LDA against QDA on three blobs: when do the straight boundaries of LDA cost accuracy?</li>
<li>Gradient boosting with 1 round, then 5, then 150: pin a point and read the curve in the Inspector.</li></ul>
<p>All ten models are written from scratch for this page and checked against scikit-learn: their probabilities (for the SVM, its scores) match to many decimal places on the same data.</p>
<h2>What is simplified</h2>
<p>Every model sees only two numbers per point: two columns of a table, or its first two principal components. A table is cut to at most three classes and 300 rows, and rows with a missing value are skipped. The axes are scaled, and the principal components computed, from all points before any are held out. In a real project the test points must stay out of that step.</p>
<p>The scenarios score each version on 1,000 fresh points that the lab makes up on the spot, from the same shape and with the same noise. With real data nobody can do that: you would compare the versions with cross-validation instead. “Numbers of x₁: × 10” only changes the distances of k-NN; the plane keeps its old units.</p>
<p>The Log loss tile is measured on the training points, also when there is a test set. The SVM gives scores, not probabilities, so its shading only shows the size of the score. The forest starts with ${HP.forest[0][3]} trees and gradient boosting with ${HP.gboost[0][3]} rounds; scikit-learn uses 100 for both.</p>
<h2>References</h2>
<ul><li>T. Hastie, R. Tibshirani and J. Friedman, <a href="https://hastie.su.domains/ElemStatLearn/" target="_blank" rel="noopener">The Elements of Statistical Learning</a>, Springer, 2nd ed., 2009. Most of these methods in one book.</li>
<li>R. A. Fisher, <a href="https://doi.org/10.1111/j.1469-1809.1936.tb02137.x" target="_blank" rel="noopener">The use of multiple measurements in taxonomic problems</a>, Annals of Eugenics, 1936. Discriminant analysis, and the iris flowers.</li>
<li>T. Cover and P. Hart, <a href="https://doi.org/10.1109/TIT.1967.1053964" target="_blank" rel="noopener">Nearest neighbor pattern classification</a>, IEEE Transactions on Information Theory, 1967.</li>
<li>L. Breiman, J. H. Friedman, R. A. Olshen and C. J. Stone, Classification and Regression Trees, Wadsworth, 1984.</li>
<li>C. Cortes and V. Vapnik, <a href="https://doi.org/10.1007/BF00994018" target="_blank" rel="noopener">Support-vector networks</a>, Machine Learning, 1995.</li>
<li>Y. Freund and R. E. Schapire, <a href="https://doi.org/10.1006/jcss.1997.1504" target="_blank" rel="noopener">A decision-theoretic generalization of on-line learning and an application to boosting</a>, Journal of Computer and System Sciences, 1997. AdaBoost.</li>
<li>L. Breiman, <a href="https://doi.org/10.1023/A:1010933404324" target="_blank" rel="noopener">Random forests</a>, Machine Learning, 2001.</li>
<li>J. H. Friedman, <a href="https://doi.org/10.1214/aos/1013203451" target="_blank" rel="noopener">Greedy function approximation: a gradient boosting machine</a>, Annals of Statistics, 2001.</li></ul>`);
    return { destroy() { offR(); offT(); offDrop(); insp.destroy(); stopStory(); modeBar.destroy(); if (scBar) scBar.remove(); clearTimeout(swT); cancelAnimationFrame(soon); cancelAnimationFrame(dsoon); cancelAnimationFrame(msoon); } };
  });
})();
