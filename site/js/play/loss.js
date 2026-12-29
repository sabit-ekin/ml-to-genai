/* Loss function lab (#play-loss): what a mistake costs, and what a model does to make the cost small. Three tabs (link parameter mx):
     curve  one prediction: loss and slope of up to four losses; Play lets each loss move its own prediction by gradient descent
     line   the best line or constant of each loss, the cost of every point, the loss over the two numbers of the line, and how
            far each line follows one point; Play moves the marked point from the bottom to the top
     bound  the best boundary of each loss between two classes: it opens with all weights at 0, and Play learns it; after a full
            run it follows every change at once
   The math and the scenarios are in loss-algo.js (tested in node). The link holds only what differs from the chosen scenario version
   (sn, sv), or from A.SCN_DEF in free play. In a scenario all its versions are drawn together, and the chosen one is in focus. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.loss, F = PG.fmt, TN = PG.tex.n, esc = PG.esc, REG = A.REG, CLS = A.CLS, el = PG.el;
  const COLOR = { sq: 'blue', abs: 'orange', huber: 'green', lcosh: 'purple', quant: 'gold', ce: 'blue', sqp: 'orange', hinge: 'green', focal: 'purple', soft: 'teal', zo: 'rose' };
  const TABS = [
    ['curve', 'One prediction', 'What one mistake costs, and how hard each loss pushes back'],
    ['line', 'Fit a line', 'The best line or constant for each loss: move the points and watch'],
    ['bound', 'Draw a boundary', 'The best boundary between two classes for each loss']
  ];
  const ETAS = [0.1, 0.2, 0.4, 1, 2], TAUS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95], CWS = [1, 2, 3, 5, 9, 20], KEEP = ['r', 'z', 'me', 'pr', 'pc'];   // KEEP: may change without leaving the version
  const TEX = {
    sq: ['r^2', '2r'], abs: ['|r|', '\\text{sign of }r'], huber: ['\\tfrac12r^2\\ (|r|\\le\\delta),\\quad \\delta(|r|-\\tfrac12\\delta)\\ (|r|>\\delta)', 'r\\text{, but never beyond }\\pm\\delta'], lcosh: ['\\ln(\\cosh r)', '\\tanh r'],
    quant: ['\\tau\\,|r|\\ (r<0),\\quad (1-\\tau)\\,r\\ (r>0)', '-\\tau\\ (r<0),\\quad 1-\\tau\\ (r>0)'],
    ce: ['-\\ln q', 'p-y'], sqp: ['(p-y)^2', '2\\,(p-y)\\;p\\,(1-p)'], hinge: ['\\max(0,\\;1-m)', '\\mp1\\ (m<1),\\quad 0\\ (m\\ge1)'], focal: ['-(1-q)^{\\gamma}\\ln q', '\\mp(1-q)^{\\gamma}\\,\\big(1-q-\\gamma\\,q\\ln q\\big)'],
    soft: ['-t\\ln p-(1-t)\\ln(1-p)', 'p-t'], zo: ['0\\text{ if right},\\ 1\\text{ if wrong}', '0']
  };
  const TELL = {
    sq: 'The usual loss for numbers. Twice the error costs four times as much, so it fears big errors most of all. Its best constant is the mean.', abs: 'Every unit of error costs the same. Outliers get no extra power, and the best constant is the median. The corner at 0 makes the last steps restless.',
    huber: 'Squared for errors up to δ, a straight line beyond. It settles softly like the squared error and resists outliers like the absolute error.', lcosh: 'A smooth curve that looks like half the squared error near 0 and like the absolute error far away. There is nothing to choose.',
    quant: 'Too low costs τ per unit, too high costs 1 − τ. The best line then has about the share τ of the points below it. Also called pinball loss.',
    ce: 'Minus the logarithm of the probability that the model gave to the true class. A sure mistake is extremely expensive. Its slope with respect to the score is simply prediction minus truth.', sqp: 'The squared distance between the probability and 0 or 1. It never exceeds 1. Where the sigmoid is flat, its slope is almost 0, even for a terrible mistake.',
    hinge: 'It works on the score and needs no probability. A point costs nothing once it is on the right side with a margin of at least 1. This is the loss of the support vector machine (SVM).', focal: 'Cross-entropy times (1 − q)^γ, where q is the probability of the true class. Easy examples almost disappear, hard ones stay.',
    soft: 'Cross-entropy with a softer truth: 1 − ε/2 instead of 1, and ε/2 instead of 0. The model has no reason to become 100% sure.', zo: 'What accuracy counts: 0 for right, 1 for wrong. It is flat everywhere except for one jump, so gradient descent cannot use it.'
  };
  const sup = n => String(n).replace(/-/g, '⁻').replace(/\d/g, d => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]);
  // a size that may be tiny or huge: 0.42, 2·10⁻⁵
  const sz = v => { if (v === 0) return '0'; const a = Math.abs(v); if (a >= 0.001 && a < 1e4) return F(v, a >= 100 ? 0 : a >= 1 ? 2 : 3); const [m, e] = a.toExponential(0).split('e'); return `${v < 0 ? '−' : ''}${m}·10${sup(+e)}`; };
  const szT = v => { if (v === 0) return '0'; const a = Math.abs(v); if (a >= 0.001 && a < 1e4) return TN(v, a >= 100 ? 0 : a >= 1 ? 2 : 3); const [m, e] = v.toExponential(1).split('e'); return `${m}\\times 10^{${+e}}`; };
  const ticks = (a, b, k) => { const raw = (b - a) / k, p = Math.pow(10, Math.floor(Math.log10(raw))), m = [1, 2, 5, 10].find(q => q * p >= raw * 0.999) * p, o = []; for (let v = Math.ceil(a / m - 1e-9) * m; v <= b + 1e-9; v += m) o.push(+v.toPrecision(6) || 0); return o; };
  const minus = v => String(v).replace('-', '−'), pct = v => (v > 0 && v < 0.005 ? '<1%' : Math.round(100 * v) + '%');

  if (!document.getElementById('lo-style')) {
    const s = document.createElement('style'); s.id = 'lo-style';
    s.textContent = '.pg-stage.lo-stage{grid-template-columns:minmax(0,1fr)}.lo-t{display:grid;gap:.6em;min-height:0;min-width:0}.lo-t[hidden],.lo-g[hidden],.lo-m[hidden]{display:none}.lo-wide{grid-column:1/-1}'
      + '.lo-curve{grid-template-columns:repeat(2,minmax(0,1fr));grid-template-rows:minmax(0,1.45fr) minmax(0,1fr) auto}.lo-line,.lo-bound{grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);grid-template-rows:minmax(0,1.6fr) minmax(0,1fr) auto}'
      + '.lo-tiles{grid-column:1/-1;display:grid;grid-template-columns:repeat(var(--n,4),minmax(0,1fr));gap:.5em}.lo-tile{text-align:left;font:600 .84em/1.3 var(--ui);padding:.5em .6em;border:1px solid var(--line);border-left:5px solid var(--c);border-radius:8px;background:var(--surface);color:var(--ink);cursor:pointer;min-width:0}.lo-tile:hover{background:color-mix(in srgb,var(--c) 9%,var(--surface))}.lo-tile[aria-pressed=true]{background:color-mix(in srgb,var(--c) 13%,var(--surface));border-color:var(--c);box-shadow:0 0 0 1px var(--c)}.lo-tile b{display:block;color:var(--c);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.lo-tile span{display:flex;justify-content:space-between;gap:.4em;color:var(--ink-2)}.lo-tile i{font:700 1em var(--mono);color:var(--ink);white-space:nowrap}'
      + '.lo-fs{display:grid;grid-template-columns:1fr;gap:.45em}.lo-fs .pg-chk span{display:inline-flex;align-items:center;gap:.4em}.lo-sw{width:.8em;height:.8em;border-radius:3px;background:var(--c);display:inline-block}.lo-off{opacity:.35}.lo-g{display:flex;flex-direction:column;gap:.75em}'
      + '@media (max-width:760px){.pg-stage.lo-stage .lo-t{grid-template-columns:minmax(0,1fr);grid-template-rows:none;grid-auto-rows:auto}.pg-stage.lo-stage .lo-t .pg-cv{min-height:62vw}.pg-stage.lo-stage .lo-t .lo-big{min-height:84vw}.lo-tiles{grid-template-columns:1fr 1fr}}';
    document.head.appendChild(s);
  }

  PG.register('loss', function (body, api) {
    const P = api.params, KNOWN = Object.keys(A.SCN_DEF);
    const near = (list, v) => list.reduce((b, q) => (Math.abs(q - v) < Math.abs(b - v) ? q : b), list[0]);
    // link parameters on top of a base (a scenario version, or the defaults) → settings
    const parse = (P, base) => {
      const q = Object.assign({}, base); KNOWN.forEach(k => { if (P[k] != null && P[k] !== '') q[k] = P[k]; });
      const num = (k, a, b, d) => { const v = +q[k]; return M.clamp(isFinite(v) ? +v.toFixed(d) : +base[k], a, b); }, list = (t, T, d) => { const f = [...new Set(String(t).split(','))].filter(k => T[k]).slice(0, 4); return f.length ? f : d; };
      const me = String(q.me).split('_').map(Number), pr = A.parsePts(q.pr, false), pc = A.parsePts(q.pc, true);
      return {
        mx: TABS.some(t => t[0] === q.mx) ? q.mx : 'curve', kd: q.kd === 'cls' ? 'cls' : 'reg', fr: list(q.fr, REG, ['sq', 'abs', 'huber']), fc: list(q.fc, CLS, ['ce', 'sqp']), fo: REG[q.fo] || CLS[q.fo] ? q.fo : '',
        r: num('r', -4, 4, 2), z: num('z', -8, 8, 2), ax: q.ax === 'p' ? 'p' : 'z', y: +q.y === 0 ? 0 : 1, d: num('d', 0.1, 4, 1), t: near(TAUS, +q.t || 0.9), ga: num('ga', 0, 5, 1), ep: num('ep', 0, 0.4, 2), eta: near(ETAS, +q.eta || 0.4),
        md: q.md === 'const' ? 'const' : 'line', dr: A.DR[q.dr] ? q.dr : 'glitch', pr: pr ? A.ptsText(pr) : '', dc: A.DC[q.dc] ? q.dc : 'room', pc: pc ? A.ptsText(pc) : '', cw: near(CWS, +q.cw || 1),
        me: me.length === 2 && me.every(isFinite) ? [M.clamp(me[0], -0.6, 1.6), M.clamp(me[1], 0, 10)].map(v => +v.toFixed(2)).join('_') : ''
      };
    };
    const S0 = A.scenario(P.sn), i0 = S0 ? S0.variants.findIndex(v => v.key === P.sv) : -1, v0 = S0 && i0 < 0 && !KNOWN.some(k => P[k] != null) ? 0 : i0;
    const st = Object.assign(parse(P, S0 && v0 >= 0 ? A.scenarioSet(S0, v0) : A.SCN_DEF), { scn: S0 ? S0.key : null, sv: S0 ? v0 : -1 });
    const full = () => Object.assign({}, st, { fr: st.fr.join(','), fc: st.fc.join(',') });
    // where the tab stands: XR, XC the points; steps of the two animations; which point is marked
    let XR = [], XC = [], mark = 0, pick = -1, ck = 0, sweep = null, bk = null, tool = 'move', insp = null, scBar = null;
    let seen = !!api.finished;   // the boundaries (bk: the step, null: the best ones) have been learned once: from then on the best ones are shown
    const memo = new Map(), once = (k, f) => { if (!memo.has(k)) { if (memo.size > 400) memo.clear(); memo.set(k, f()); } return memo.get(k); };

    /* ---------- layout ---------- */
    const L = PG.layout(body); PG.grow(body); L.stage.classList.add('lo-stage');
    const box = Object.fromEntries(TABS.map(t => [t[0], el(L.stage, 'div', 'lo-t lo-' + t[0])]));
    const cv = (t, label, o) => PG.canvas(box[t], Object.assign({ label }, o));
    const cC = cv('curve', 'Loss of one prediction, for each chosen loss', { cls: 'lo-big', drag: true }), cG = cv('curve', 'Slope of each loss', { cls: 'lo-big', drag: true }), cS = cv('curve', 'The prediction after every step of gradient descent', { cls: 'lo-wide' });
    const cD = cv('line', 'The points and the best line of each loss', { cls: 'lo-big', drag: true }), cP = cv('line', 'The average loss for every slope and height of the line', { cls: 'lo-big', drag: true }), cB = cv('line', 'The cost of every point'), cI = cv('line', 'How far each line follows the marked point');
    const cX = cv('bound', 'Two classes and the best boundary of each loss', { cls: 'lo-big', drag: true }), cM = cv('bound', 'Every point on the curve of the loss', { cls: 'lo-big' }), cK = cv('bound', 'The cost of every point, sorted', { cls: 'lo-wide' });
    const tiles = Object.fromEntries(TABS.map(t => [t[0], el(box[t[0]], 'div', 'lo-tiles')]));
    const modeBar = PG.modes(body, TABS, st.mx, v => { run.stop(); st.mx = v; seen = !!api.finished; match(full()); layout(); make(); insp.pin(null); insp.hover(null); changed(); });

    /* ---------- the panel on the left ---------- */
    const gR = PG.ui.group(L.rail, 'Run', { run: true });
    const run = PG.runner(gR, { speeds: [['Slow', 0.12], ['Normal', 0.5], ['Fast', 3]], speed: 1, step, reset, draw: () => draw(true), visible: () => ({ curve: cC, line: cD, bound: cX }[st.mx]).visible(), toEnd: () => { for (let i = 0; i < 2000 && step(); i++); } });
    const mets = {};
    [['curve', ['Step', 'Loss at the start']], ['line', ['Marked point', 'Share of cost']], ['bound', ['Step', 'Cost of class B']]].forEach(([t, l]) => { const b = el(gR, 'div', 'lo-m'); mets[t] = Object.assign(PG.ui.metrics(b, l), { box: b }); });
    const G = Object.fromEntries(TABS.map(t => [t[0], el(L.rail, 'div', 'lo-g')]));
    const show = (c, on) => { c.el.classList.toggle('lo-off', !on); c.el.inert = !on; };
    // curve
    const gA = PG.ui.group(G.curve, 'One prediction');
    const sKd = PG.ui.seg(gA, { label: 'What does the model predict?', value: st.kd, options: [['reg', 'A number'], ['cls', 'A class']], onChange: v => { st.kd = v; st.fo = ''; layout(); syncAll(); hard(); } });
    const bReg = el(gA, 'div', 'lo-g'), bCls = el(gA, 'div', 'lo-g');
    const sRr = PG.ui.slider(bReg, { label: 'Error r = prediction − truth', min: -4, max: 4, step: 0.05, value: st.r, fmt: v => F(v, 2), onInput: v => { st.r = v; hard(); } });
    const sZ = PG.ui.slider(bCls, { label: 'Score z of the model', min: -8, max: 8, step: 0.05, value: st.z, fmt: v => F(v, 2), onInput: v => { st.z = v; hard(); } });
    const sY = PG.ui.seg(bCls, { label: 'The truth', value: String(st.y), options: [['1', 'Class B (y = 1)'], ['0', 'Class A (y = 0)']], onChange: v => { st.y = +v; hard(); } });
    const sAx = PG.ui.seg(bCls, { label: 'Horizontal axis', value: st.ax, options: [['z', 'Score z'], ['p', 'Probability p']], onChange: v => { st.ax = v; syncF(); hard(); } });
    const sEta = PG.ui.slider(gA, { label: 'Step size η', min: 0, max: ETAS.length - 1, step: 1, value: st.eta, map: k => ETAS[k], unmap: v => ETAS.indexOf(v), fmt: String, onInput: v => { st.eta = v; hard(); } });
    // line
    const gL = PG.ui.group(G.line, 'Points');
    const sMd = PG.ui.seg(gL, { label: 'The model is', value: st.md, options: [['line', 'A line'], ['const', 'One number']], onChange: v => { st.md = v; hard(); } });
    const sDr = PG.ui.select(gL, { label: 'Data', value: st.dr, options: Object.entries(A.DR).map(([k, d]) => [k, d.name]), onChange: v => { st.dr = v; st.pr = ''; mark = A.DR[v].mark; hard(); } });
    const tL = PG.ui.seg(gL, { label: 'A click in the picture', value: 'move', options: [['move', 'Marks'], ['add', 'Adds'], ['cut', 'Removes']], onChange: v => { tool = v; } });
    PG.ui.buttons(gL, [{ label: 'Reset the points', onClick: () => { st.pr = ''; mark = A.DR[st.dr].mark; pick = -1; hard(); } }, { label: 'Remove your line ◆', onClick: () => { st.me = ''; hard(); } }]);
    PG.ui.note(gL, 'Drag any point. Drag in the map on the right to place your own line ◆ and try to beat the marked minimum.');
    // bound
    const gX = PG.ui.group(G.bound, 'Points');
    const sDc = PG.ui.select(gX, { label: 'Data', value: st.dc, options: Object.entries(A.DC).map(([k, d]) => [k, d.name]), onChange: v => { st.dc = v; st.pc = ''; pick = -1; seen = !!api.finished; hard(); } });
    const tB = PG.ui.seg(gX, { label: 'A click in the picture', value: 'move', options: [['move', 'Marks'], ['0', 'Adds A'], ['1', 'Adds B'], ['cut', 'Removes']], onChange: v => { tool = v; } });
    const sCw = PG.ui.slider(gX, { label: 'Weight of class B', min: 0, max: CWS.length - 1, step: 1, value: st.cw, map: k => CWS[k], unmap: v => CWS.indexOf(v), fmt: v => '× ' + v, onInput: v => { st.cw = v; hard(); } });
    PG.ui.buttons(gX, [{ label: 'Reset the points', onClick: () => { st.pc = ''; pick = -1; hard(); } }]);
    PG.ui.note(gX, 'Play learns the boundaries from zero, step by step. After that, drag a point: the best boundaries follow at once.');
    // the losses and their settings, for the kind of answer that is on
    const gF = PG.ui.group(L.rail, 'Losses to compare (up to 4)'), fReg = el(gF, 'div', 'lo-fs'), fCls = el(gF, 'div', 'lo-fs');
    const mkF = (host, T, get, set) => Object.keys(T).map(k => [k, PG.ui.check(host, { label: `<i class="lo-sw" style="--c:var(--p-${COLOR[k]})"></i>${T[k].name}`, value: get().includes(k), onChange: on => { const f = get(); if (on) set(f.concat(k).slice(-4)); else if (f.length > 1) set(f.filter(q => q !== k)); st.fo = on ? k : ''; syncF(); hard(); } })]);
    const chR = mkF(fReg, REG, () => st.fr, v => { st.fr = v; }), chC = mkF(fCls, CLS, () => st.fc, v => { st.fc = v; });
    const par = (host, o) => PG.ui.slider(host, Object.assign({ onInput: v => { st[o.k] = v; hard(); } }, o, { value: st[o.k] }));
    const sD = par(fReg, { k: 'd', label: 'δ of Huber: from here on straight', min: 0.1, max: 4, step: 0.1, fmt: v => F(v, 1) }), sT = par(fReg, { k: 't', label: 'τ of the quantile loss', min: 0, max: TAUS.length - 1, step: 1, map: k => TAUS[k], unmap: v => TAUS.indexOf(v), fmt: String });
    const sGa = par(fCls, { k: 'ga', label: 'γ of focal: ignore easy points', min: 0, max: 5, step: 0.5, fmt: v => F(v, 1) }), sEp = par(fCls, { k: 'ep', label: 'ε of label smoothing', min: 0, max: 0.4, step: 0.05, fmt: v => F(v, 2) });

    const isCls = () => st.mx === 'bound' || (st.mx === 'curve' && st.kd === 'cls');
    // the losses that can be used here: no hinge over a probability, no right-or-wrong where a slope is needed
    const usable = k => !(k === 'hinge' && st.mx === 'curve' && st.ax === 'p') && !(k === 'zo' && st.mx === 'bound');
    const ticked = () => { const f = isCls() ? st.fc.filter(usable) : st.fr; return f.length ? f : ['ce']; };
    function syncF() {
      chR.forEach(([k, c]) => c.set(st.fr.includes(k), true)); chC.forEach(([k, c]) => { c.set(st.fc.includes(k), true); show(c, usable(k)); });
      sD.set(st.d, true); sT.set(st.t, true); sGa.set(st.ga, true); sEp.set(st.ep, true); show(sD, st.fr.includes('huber')); show(sT, st.fr.includes('quant')); show(sGa, st.fc.includes('focal')); show(sEp, st.fc.includes('soft'));
    }
    function syncAll() { syncF(); sKd.set(st.kd, true); sRr.set(st.r, true); sZ.set(st.z, true); sY.set(String(st.y), true); sAx.set(st.ax, true); sEta.set(st.eta, true); sMd.set(st.md, true); sDr.set(st.dr, true); sDc.set(st.dc, true); sCw.set(st.cw, true); }
    function layout() {
      TABS.forEach(([k]) => { box[k].hidden = G[k].hidden = mets[k].box.hidden = st.mx !== k; }); modeBar.set(st.mx); tool = 'move'; tL.set('move', true); tB.set('move', true);
      const c = isCls(); fReg.hidden = c; fCls.hidden = !c; fReg.style.display = c ? 'none' : ''; fCls.style.display = c ? '' : 'none'; bReg.hidden = st.kd === 'cls'; bCls.hidden = !bReg.hidden;
    }

    /* ---------- scenarios ---------- */
    const curS = () => A.scenario(st.scn), short = v => v.name.replace(/^Fix: /, '').replace(/^(Squared|Absolute): .*/, '$1').replace(/^(Low|Middle|High): /, '').replace('Label smoothing, ', '').replace(/^weight B by 9$/, 'weighted').replace(/^\w/, c => c.toUpperCase());
    const live = () => curS() && st.sv >= 0;   // a scenario version, unchanged
    // what is drawn: the versions of the scenario, or the ticked losses. { k, p, cw, name, c: color name, on: in focus, i }
    function items() {
      if (live()) { const s = curS(); return s.variants.map((v, i) => Object.assign(A.focusOf(A.scenarioSet(s, i)), { name: short(v), c: PG.SCN_COL[i], on: i === st.sv, i })); }
      const f = ticked(), fo = f.includes(st.fo) ? st.fo : f[0], p = { d: st.d, t: st.t, ga: st.ga, ep: st.ep }, T = isCls() ? CLS : REG;
      return f.map((k, i) => ({ k, p, cw: st.mx === 'bound' ? st.cw : 1, name: T[k].name, c: COLOR[k], on: k === fo, i }));
    }
    const focus = () => items().find(q => q.on), idOf = q => [q.k, q.p.d, q.p.t, q.p.ga, q.p.ep, q.cw].join('|');
    scBar = PG.scenarios(body, {
      list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: applyScen, leave: () => { st.scn = null; st.sv = -1; run.stop(); changed(); },
      free: ['Every setting is yours. Pick a tab, tick a few losses and move a point. Or pick a scenario: it sets up one idea with two or three versions to compare.', 'Changing a setting never breaks anything: click the scenario again to get it back.'],
      changed: 'You changed a setting. Press Play and compare, or click a version to go back to it.'
    });
    function applyScen(key, vi) {
      const s = A.scenario(key); if (!s) return; run.stop(); const same = st.scn === key, keep = same ? Object.fromEntries(KEEP.map(k => [k, st[k]])) : null;
      Object.assign(st, parse({}, A.scenarioSet(s, vi)), keep, { scn: key, sv: vi }); if (!same) { mark = A.DR[st.dr].mark; pick = -1; seen = !!api.finished; }
      const go = same && st.mx === 'bound' ? bk : null; layout(); syncAll(); make(same); if (go != null) bk = go; insp.pin(null); changed();
    }
    function match(o) {
      const s = curS(); if (!s) return;
      const m = PG.matchScenario(s, o, { set: A.scenarioSet, data: ['mx', 'kd', 'dr', 'dc'], keys: KNOWN.filter(k => !KEEP.includes(k)), cur: st.sv });
      if (m == null) { st.scn = null; st.sv = -1; } else st.sv = m;
    }
    function results() {
      const s = curS(); if (!s) return;
      scBar.results(i => {
        const o = A.scenarioSet(s, i), q = A.focusOf(o);
        if (s.set.mx === 'line') { const f = fitR(q, XR); return s.key === 'outlier' ? `slope ${F(f.w, 2)}` : s.key === 'middle' ? `value ${F(f.h, 2)}` : `${below(f, XR)} of ${XR.length} below`; }
        if (s.set.mx === 'bound') {
          if (!seen) return 'not trained yet'; const t = fitC(q, XC).t; if (s.key === 'room') return `${A.pulls(q.k, q.p, XC, t)} of ${XC.length} pull`; const j = A.judge(t, XC); if (s.key === 'rare') return `finds ${j.tp} of ${j.pos}`;
          const good = XC.filter((_, n) => n !== 16); return `turned ${F(A.angle(t, fitC(q, good).t), 0)}°`;
        }
        const x = descend(q)[s.E || 0]; return s.key === 'corner' ? `off by ${F(Math.abs(x) < 0.005 ? 0 : Math.abs(x), 2)}` : s.key === 'stuck' ? `B: ${pct(A.sig(x))}` : s.key === 'never' ? `score ${F(x, 2)}` : `costs ${sz(CLS[q.k].f(st.z, st.y, q.p))}`;
      });
    }

    /* ---------- the models behind the pictures ---------- */
    const x0 = () => (st.kd === 'cls' ? st.z : st.r), NM = () => (curS() && curS().E) || (st.kd === 'cls' ? 200 : 60);
    const descend = q => once(['d', idOf(q), st.kd, x0(), st.y, st.eta].join(), () => A.descend(st.kd, q.k, { x: x0(), y: st.y, eta: st.eta, n: 300, p: q.p }).map(x => (Math.abs(x) < 1e-5 ? 0 : x)));
    const fitR = (q, X) => once(['r', idOf(q), st.md, A.ptsText(X)].join(), () => A.fitReg(q.k, q.p, X, st.md));
    const fitC = (q, X) => once(['c', idOf(q), A.ptsText(X)].join(), () => A.fitCls(q.k, q.p, q.cw, X));
    const pathC = q => once(['t', idOf(q), A.ptsText(XC)].join(), () => A.path(q.k, q.p, q.cw, XC));
    const at = (f, x) => f.h + f.w * (x - A.XM), below = (f, X) => X.filter(q => q[1] < at(f, q[0]) - 1e-9).length;
    const now = () => (sweep == null ? XR : XR.map((q, i) => (i === mark ? [q[0], sweep] : q)));   // the points, with the marked one where Play has moved it
    const theta = q => (bk == null ? fitC(q, XC).t : pathC(q)[bk]);
    const regCost = (q, X, f) => X.map(u => REG[q.k].f(at(f, u[0]) - u[1], q.p)), clsCost = (q, X, t) => X.map(u => { const c = CLS[q.k].f(A.scoreOf(t, u), u[2], q.p); return q.k === 'hinge' && c < 1e-3 ? 0 : (u[2] ? q.cw : 1) * c; });   // hinge: a point on its margin costs 0, not the last digits of the solver
    const total = v => v.reduce((a, b) => a + b, 0), share = (v, i) => { const s = total(v); return s > 1e-12 ? v[i] / s : 0; };

    function make(keepRun) {
      XR = A.parsePts(st.pr, false) || A.DR[st.dr].make(); XC = A.parsePts(st.pc, true) || A.DC[st.dc].make(); if (!keepRun) ck = 0; mark = Math.min(mark, XR.length - 1); if (pick >= XC.length) pick = -1; sweep = null; bk = seen ? null : 0;
    }
    mark = A.DR[st.dr].mark;
    function save() {
      const o = full(); match(o); const s = curS(), out = {}; if (s) { out.sn = s.key; if (st.sv >= 0) out.sv = s.variants[st.sv].key; }
      const base = s && st.sv >= 0 ? A.scenarioSet(s, st.sv) : A.SCN_DEF; KNOWN.forEach(k => { if (String(o[k]) !== String(base[k])) out[k] = o[k]; });
      scBar.paint(); api.save(out);
    }
    function changed() { save(); draw(); }
    function hard() { run.stop(); make(); changed(); }   // something changed: start again

    /* ---------- one step of the Run row ---------- */
    function step() {
      const play = run.playing();
      if (st.mx === 'curve') { if (ck >= NM()) ck = 0; ck++; return ck < NM(); }
      if (st.mx === 'line') { if (sweep == null) sweep = 0; else sweep = +Math.min(10, sweep + (play ? 0.1 : 0.5)).toFixed(2); if (sweep >= 10) { if (play) sweep = null; return false; } return true; }
      if (bk == null) bk = 0; else bk = Math.min(A.STEPS, bk + (play ? 3 : 1)); if (bk >= A.STEPS) { bk = null; seen = true; return false; } return true;
    }
    function reset() { ck = 0; sweep = null; bk = 0; seen = false; }

    /* ---------- drawing ---------- */
    const begin = c => { const f = c.fit(), C = PG.col(); f.ctx.fillStyle = C.surface; f.ctx.fillRect(0, 0, f.w, f.h); return [f, f.ctx, C]; };
    function axes(ctx, C, b, o) {   // b: pixel box, X and Y: data → pixels
      ctx.lineWidth = 1; ctx.strokeStyle = PG.rgba(C.line, 0.8);
      o.yt.forEach(v => { ctx.beginPath(); ctx.moveTo(b.x0, o.Y(v)); ctx.lineTo(b.x1, o.Y(v)); ctx.stroke(); PG.text(ctx, o.yf ? o.yf(v) : minus(v), b.x0 - 6, o.Y(v), { C, size: 11, align: 'right', color: C.ink2, mono: true }); });
      o.xt.forEach(v => { ctx.beginPath(); ctx.moveTo(o.X(v), b.y0); ctx.lineTo(o.X(v), b.y1); ctx.stroke(); PG.text(ctx, o.xf ? o.xf(v) : minus(v), o.X(v), b.y1 + 12, { C, size: 11, align: 'center', color: C.ink2, mono: true }); });
      ctx.strokeStyle = C.ink2; ctx.beginPath(); ctx.moveTo(b.x0, b.y0); ctx.lineTo(b.x0, b.y1); ctx.lineTo(b.x1, b.y1); ctx.stroke();
      if (o.xl) PG.text(ctx, o.xl, b.x1, b.y1 + 26, { C, size: 11.5, bold: true, align: 'right', color: C.ink2 });
    }
    const poly = (ctx, pts, col, lw, dash) => { ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]))); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]); };
    const dot = (ctx, C, x, y, r, col) => { ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = C.surface; ctx.stroke(); };
    const diamond = (ctx, C, x, y, r) => { ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); ctx.fillStyle = C.ink; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = C.surface; ctx.stroke(); };
    const clip = (ctx, b, f) => { ctx.save(); ctx.beginPath(); ctx.rect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0); ctx.clip(); f(); ctx.restore(); };
    const title = (ctx, C, s, o) => PG.text(ctx, s, 10, 15, Object.assign({ C, size: 12.5, bold: true }, o));
    // names at line ends, moved apart where they would overlap
    const tags = (ctx, C, list, b, right) => { list.sort((p, q) => p.y - q.y); list.forEach((t, i) => { t.y = Math.max(t.y, i ? list[i - 1].y + 15 : b.y0 + 8); }); for (let i = list.length - 1, lim = b.y1 - 8; i >= 0; i--, lim -= 15) list[i].y = Math.min(list[i].y, lim); list.forEach(t => PG.text(ctx, t.s, t.x, t.y, { C, size: 12, bold: true, halo: true, color: t.c, align: right ? 'right' : 'left' })); };
    const order = I => I.filter(q => !q.on).concat(I.filter(q => q.on));   // the loss in focus is drawn last, on top

    let vC = null;
    function drawCurve() {
      const cls = st.kd === 'cls', onP = cls && st.ax === 'p', T = cls ? CLS : REG, I = items(), lo = onP ? 0 : cls ? -8 : -4, hi = onP ? 1 : -lo, toX = x => (onP ? A.sig(x) : x), toZ = u => (onP ? A.logit(M.clamp(u, 1e-4, 1 - 1e-4)) : u), paths = I.map(descend), k = Math.min(ck, NM());
      const val = (q, key, x) => (cls ? T[q.k][key](x, st.y, q.p) : T[q.k][key](x, q.p));
      const paint = (c, key, name, y0, y1) => {
        const [f, ctx, C] = begin(c), b = { x0: 40, x1: f.w - 14, y0: 32, y1: f.h - 34 }, X = u => b.x0 + (b.x1 - b.x0) * (u - lo) / (hi - lo), Y = v => b.y1 - (b.y1 - b.y0) * (v - y0) / (y1 - y0);
        axes(ctx, C, b, { X, Y, xt: onP ? [0, 0.25, 0.5, 0.75, 1] : ticks(lo, hi, f.w < 330 ? 4 : 8), yt: ticks(y0, y1, 5), xl: onP ? (f.w < 330 ? 'probability p' : 'probability p that the model gives to class B') : cls ? 'score z' : 'error r = prediction − truth' });
        clip(ctx, b, () => {
          if (y0 < 0) poly(ctx, [[b.x0, Y(0)], [b.x1, Y(0)]], C.ink2, 1);
          const g = onP ? st.y : cls ? null : 0; if (g != null) poly(ctx, [[X(g), b.y0], [X(g), b.y1]], C.good, 2, [2, 4]);
          order(I).forEach(q => { const jump = [q.k === 'zo' || (key === 'g' && ['abs', 'quant', 'hinge'].includes(q.k))][0], brk = q.k === 'hinge' ? (st.y ? 1 : -1) : 0, run2 = [[], []]; for (let i = 0; i <= 320; i++) { const u = lo + (hi - lo) * i / 320, x = toZ(u); run2[jump && (onP ? u > 0.5 : u > brk) ? 1 : 0].push([X(u), Y(val(q, key, x))]); } run2.forEach(r => r.length && poly(ctx, r, q.on ? C[q.c] : PG.rgba(C[q.c], 0.75), q.on ? 3.8 : 2.4)); });
          poly(ctx, [[X(toX(x0())), b.y0], [X(toX(x0())), b.y1]], C.ink, 1.3, [5, 4]);
        });
        order(I).forEach(q => { const x = paths[q.i][k], u = M.clamp(toX(x), lo, hi), v = val(q, key, x), px = X(u); if (v > y1 || v < y0) { const right = px < b.x1 - 120; PG.text(ctx, `${v > y1 ? '▲' : '▼'}\uFE0E ${q.name} ${F(v, 1)}`, px + (right ? 8 : -8), v > y1 ? b.y0 + (cls ? 9 : 25) + 15 * q.i : b.y1 - 9 - 15 * q.i, { C, size: 12, bold: true, halo: true, color: C[q.c], align: right ? 'left' : 'right' }); } else dot(ctx, C, px, Y(v), q.on ? 7.5 : 6, C[q.c]); });
        title(ctx, C, cls ? [name, name.split(':')[0]] : name, { max: f.w - 116 }); if (!cls) PG.text(ctx, 'truth', X(0) + 6, b.y0 + 9, { C, size: 11.5, bold: true, color: C.good, halo: true });
        else PG.text(ctx, onP ? `truth: p = ${st.y}` : `truth: class ${st.y ? 'B' : 'A'}`, f.w - 12, 15, { C, size: 11.5, bold: true, align: 'right', color: C.good });
        return { b, iu: p => toZ(M.clamp(lo + (hi - lo) * (p - b.x0) / (b.x1 - b.x0), lo, hi)) };
      };
      vC = paint(cC, 'f', cls ? 'Loss: what this prediction costs' : 'Loss: what this error costs', 0, cls ? 6 : 8); paint(cG, 'g', cG.el.clientWidth < 330 ? 'Slope: which way, how hard' : cls ? 'Slope for the score z: how hard it pushes' : 'Slope: how hard it pushes back', cls ? -1.2 : -2.6, cls ? 1.2 : 2.6);
      { const [f, ctx, C] = begin(cS), n = NM(), b = { x0: 40, x1: f.w - 14, y0: 32, y1: f.h - 32 }, all = paths.flatMap(p => p.slice(0, n + 1)).map(toX), y0 = onP ? 0 : Math.min(0, ...all) - 0.4, y1 = onP ? 1.02 : Math.max(0, ...all) + 0.4, X = i => b.x0 + (b.x1 - b.x0) * i / n, Y = v => b.y1 - (b.y1 - b.y0) * (v - y0) / (y1 - y0);
        axes(ctx, C, b, { X, Y, xt: ticks(0, n, 6), yt: ticks(y0, y1, 4), xl: 'steps of gradient descent' }); const goal = onP ? st.y : 0; poly(ctx, [[b.x0, Y(goal)], [b.x1, Y(goal)]], cls && !onP ? C.ink2 : C.good, 1.8, [2, 4]);
        PG.text(ctx, cls && !onP ? (st.y ? 'above 0: class B, right' : 'below 0: class A, right') : 'truth', cls && !onP ? b.x1 - 4 : b.x0 + 16, Y(goal) + (cls && !onP && !st.y || onP && st.y || !cls && st.r > 0 ? 10 : -9), { C, size: 11.5, bold: true, align: cls && !onP ? 'right' : 'left', color: cls && !onP ? C.ink2 : C.good, halo: true });
        clip(ctx, b, () => order(I).forEach(q => { if (k) poly(ctx, paths[q.i].slice(0, k + 1).map((x, i) => [X(i), Y(toX(x))]), C[q.c], q.on ? 3.4 : 2.2); }));
        order(I).forEach(q => dot(ctx, C, X(k), Y(toX(paths[q.i][k])), q.on ? 6 : 4.5, C[q.c])); if (!k) PG.text(ctx, f.w < 420 ? 'Press Play to see every loss at work' : 'Press Play: every loss moves its own prediction', (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, { C, size: 12.5, align: 'center', color: C.ink2, halo: true });
        else if (X(k) - b.x0 > 110) tags(ctx, C, I.map(q => ({ s: q.name, x: X(k) - 9, y: Y(toX(paths[q.i][k])) - 13, c: C[q.c] })), b, true);
        title(ctx, C, cls ? (onP ? 'Probability p after every step' : 'Score z after every step') : 'Error r after every step'); }
      const fo = I.find(q => q.on); mets.curve.set(`${k} of ${NM()}`, sz(val(fo, 'f', x0())));
      tile('curve', I, q => { const x = paths[q.i][k], g = val(q, 'g', x); return [['loss', sz(val(q, 'f', x))], ['slope', sz(g)], cls ? ['p for class B', pct(A.sig(x))] : ['error r', F(Math.abs(x) < 0.005 ? 0 : x, 2)]]; });
    }
    function tile(t, I, rows) { tiles[t].style.setProperty('--n', I.length); tiles[t].innerHTML = I.map(q => `<button type="button" class="lo-tile" data-i="${q.i}" aria-pressed="${q.on}" style="--c:var(--p-${q.c})"><b>${esc(q.name)}</b>${rows(q).map(([a, b]) => `<span>${a} <i>${b}</i></span>`).join('')}</button>`).join(''); }

    let vD = null, vP = null, vI = null, vB = null;
    const PB = { x0: -0.6, x1: 1.6, y0: 0, y1: 10 };
    function drawLine() {
      const I = items(), X_ = now(), fits = I.map(q => fitR(q, X_)), fo = I.find(q => q.on), ff = fits[fo.i], D = A.DR[st.dr], me = st.me ? st.me.split('_').map(Number) : null, line = st.md === 'line';
      const cost = regCost(fo, X_, ff), foc = PG.col()[fo.c];
      { const C = PG.col(); PG.key(cD).set([{ s: 0, fill: C.ink2, t: 'data point' }, { s: 0, r: 5.6, fill: C.rose, stroke: C.ink, lw: 2, t: 'marked point' }, { s: 'l', stroke: PG.rgba(foc, 0.55), lw: 2, t: `error for ${fo.name}` }]); }
      { const [f, ctx, C] = begin(cD), b = { x0: 34, x1: f.w - 14, y0: 32, y1: f.h - 34 }, X = u => b.x0 + (b.x1 - b.x0) * u / 10, Y = v => b.y1 - (b.y1 - b.y0) * v / 10; vD = { b, X, Y, ix: p => 10 * (p - b.x0) / (b.x1 - b.x0), iy: p => 10 * (b.y1 - p) / (b.y1 - b.y0) };
        axes(ctx, C, b, { X, Y, xt: [0, 2, 4, 6, 8, 10], yt: [0, 2, 4, 6, 8, 10], xl: D.xl });
        clip(ctx, b, () => {
          X_.forEach((q, i) => poly(ctx, [[X(q[0]), Y(q[1])], [X(q[0]), Y(at(ff, q[0]))]], PG.rgba(foc, i === mark ? 0.9 : 0.4), i === mark ? 2.6 : 1.6));
          if (me) poly(ctx, [[X(0), Y(at({ w: line ? me[0] : 0, h: me[1] }, 0))], [X(10), Y(at({ w: line ? me[0] : 0, h: me[1] }, 10))]], C.ink, 2.4, [7, 5]);
          order(I).forEach(q => poly(ctx, [[X(0), Y(at(fits[q.i], 0))], [X(10), Y(at(fits[q.i], 10))]], C[q.c], q.on ? 4 : 2.4));
        });
        X_.forEach((q, i) => { ctx.beginPath(); ctx.arc(X(q[0]), Y(q[1]), i === mark ? 7 : 5, 0, 7); ctx.fillStyle = i === mark ? C.rose : C.ink2; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = i === mark ? C.ink : C.surface; ctx.stroke(); });
        const wide = u => { const h = fits.map(g => at(g, u)); return Math.max(...h) - Math.min(...h); }, R = wide(9.7) > wide(0.3) + 0.01, u0 = R ? 9.7 : 0.3, tg = (s, g, c) => ({ s, x: R ? b.x1 - 6 : b.x0 + 6, y: Y(M.clamp(at(g, u0), 0, 10)) - 12, c });   // the names stand where the lines are farther apart
        tags(ctx, C, I.map(q => tg(q.name, fits[q.i], C[q.c])).concat(me ? [tg('yours ◆', { w: line ? me[0] : 0, h: me[1] }, C.ink)] : []), b, R);
        title(ctx, C, line ? 'The best line of each loss' : 'The best single number of each loss'); if (f.w > 400) PG.text(ctx, `${D.yl}, drag any point`, f.w - 12, 15, { C, size: 11.5, align: 'right', color: C.ink2 }); }
      drawParams(I, fits, fo, me, X_, line);
      { const [f, ctx, C] = begin(cB), n = X_.length, b = { x0: 40, x1: f.w - 10, y0: 34, y1: f.h - 28 }, hi = Math.max(...cost, 1e-9) * 1.18, w = (b.x1 - b.x0) / n, Y = v => b.y1 - (b.y1 - b.y0) * v / hi, idx = X_.map((_, i) => i).sort((i, j) => X_[i][0] - X_[j][0]); vB = { b, w, idx };
        axes(ctx, C, b, { X: u => u, Y, xt: [], yt: ticks(0, hi, 4), xl: '' }); idx.forEach((i, k) => { ctx.fillStyle = i === mark ? C.rose : PG.rgba(foc, 0.8); ctx.beginPath(); ctx.roundRect(b.x0 + k * w + w * 0.12, Y(cost[i]), w * 0.76, Math.max(1.5, b.y1 - Y(cost[i])), [3, 3, 0, 0]); ctx.fill(); });
        const k = idx.indexOf(mark), px = b.x0 + (k + 0.5) * w; PG.text(ctx, pct(share(cost, mark)), M.clamp(px, b.x0 + 18, b.x1 - 18), Y(cost[mark]) - 9, { C, size: 12, bold: true, align: 'center', color: C.rose, halo: true });
        title(ctx, C, `Cost of each point: ${fo.name}`); PG.text(ctx, 'points from left to right', b.x1, b.y1 + 14, { C, size: 11.5, bold: true, align: 'right', color: C.ink2 }); }
      { const [f, ctx, C] = begin(cI), b = { x0: 36, x1: f.w - 12, y0: 34, y1: f.h - 32 }, mx = XR[mark][0], all = I.flatMap(follow), mid = (Math.min(...all) + Math.max(...all)) / 2, half = Math.max(1, (Math.max(...all) - Math.min(...all)) * 0.58), lo = mid - half, hi = mid + half, X = u => b.x0 + (b.x1 - b.x0) * u / 10, Y = v => b.y1 - (b.y1 - b.y0) * (v - lo) / (hi - lo); vI = { b, ix: p => 10 * (p - b.x0) / (b.x1 - b.x0) };
        axes(ctx, C, b, { X, Y, xt: [0, 2, 4, 6, 8, 10], yt: ticks(lo, hi, 4), xl: 'height of the marked point' });
        clip(ctx, b, () => order(I).forEach(q => poly(ctx, follow(q).map((v, i) => [X(i / 4), Y(v)]), C[q.c], q.on ? 3.6 : 2.2))); const h = X_[mark][1]; poly(ctx, [[X(h), b.y0], [X(h), b.y1]], C.rose, 1.4, [4, 4]); order(I).forEach(q => dot(ctx, C, X(h), Y(M.clamp(at(fits[q.i], mx), lo, hi)), q.on ? 6 : 4.5, C[q.c]));
        title(ctx, C, f.w < 330 ? 'Does the line follow the point?' : 'How far does each line follow this point?'); }
      mets.line.set(`${F(X_[mark][0], 1)}, ${F(X_[mark][1], 1)}`, pct(share(cost, mark)));
      tile('line', I, q => [line ? ['slope', F(fits[q.i].w, 2)] : ['value', F(fits[q.i].h, 2)], ['average loss', sz(A.meanLoss(q.k, q.p, X_, fits[q.i].w, fits[q.i].h))], ['points below', `${below(fits[q.i], X_)} of ${X_.length}`]]);
    }
    const follow = q => once(['f', idOf(q), st.md, mark, A.ptsText(XR)].join(), () => Array.from({ length: 41 }, (_, i) => { const X = XR.map((u, j) => (j === mark ? [u[0], i / 4] : u)); return at(A.fitReg(q.k, q.p, X, st.md), XR[mark][0]); }));
    function drawParams(I, fits, fo, me, X_, line) {
      { const C = PG.col(); PG.key(cP).set(line ? [{ s: 'l', stroke: C[fo.c], lw: 1.6, t: 'lines with the same loss' }].concat(I.map(q => ({ s: 0, r: q.on ? 5.6 : 4.6, fill: C[q.c], t: `best for ${q.name}` }))) : []); }
      const [f, ctx, C] = begin(cP), b = { x0: 38, x1: f.w - 12, y0: 32, y1: f.h - 34 }, J = (q, w, h) => A.meanLoss(q.k, q.p, X_, w, h);
      if (!line) {   // one number: the average loss is a curve
        const best = I.map((q, i) => J(q, 0, fits[i].h)), hi = Math.max(...best) * 2.6 + 0.2, X = u => b.x0 + (b.x1 - b.x0) * u / 10, Y = v => b.y1 - (b.y1 - b.y0) * v / hi; vP = { b, inv: p => [0, 10 * (p.x - b.x0) / (b.x1 - b.x0)] };
        axes(ctx, C, b, { X, Y, xt: [0, 2, 4, 6, 8, 10], yt: ticks(0, hi, 4), xl: 'the number the model says' });
        clip(ctx, b, () => order(I).forEach(q => poly(ctx, Array.from({ length: 121 }, (_, i) => [X(i / 12), Y(J(q, 0, i / 12))]), C[q.c], q.on ? 3.6 : 2.3)));
        I.forEach((q, i) => { const x = X(fits[i].h), y = Y(best[i]); dot(ctx, C, x, y, q.on ? 7.5 : 6, C[q.c]); PG.text(ctx, F(fits[i].h, 2), x, y + 17, { C, size: 12, bold: true, align: 'center', color: C[q.c], halo: true }); });
        if (me) { const v = J(fo, 0, me[1]); diamond(ctx, C, X(me[1]), Y(Math.min(v, hi)), 8); PG.text(ctx, sz(v), X(me[1]), Y(Math.min(v, hi)) + (v > hi * 0.8 ? 18 : -16), { C, size: 12, bold: true, align: 'center', halo: true }); }
        title(ctx, C, 'Average loss of every number');
        return;
      }
      const v = { b: PB, w: b.x1 - b.x0, h: b.y1 - b.y0, X: x => (x - PB.x0) / 2.2 * (b.x1 - b.x0), Y: y => (10 - y) / 10 * (b.y1 - b.y0), ix: p => PB.x0 + 2.2 * p / (b.x1 - b.x0), iy: p => 10 - 10 * p / (b.y1 - b.y0) }, X = x => b.x0 + v.X(x), Y = y => b.y0 + v.Y(y), ff = fits[fo.i], J0 = J(fo, ff.w, ff.h);
      vP = { b, inv: p => [v.ix(p.x - b.x0), v.iy(p.y - b.y0)] };
      axes(ctx, C, b, { X, Y, xt: [-0.5, 0, 0.5, 1, 1.5], yt: [0, 2, 4, 6, 8, 10], xl: 'slope of the line' });
      const top = J(fo, ff.w, ff.h > 5 ? ff.h - 5 : ff.h + 5) - J0;
      clip(ctx, b, () => { ctx.save(); ctx.translate(b.x0, b.y0); for (let k = 9; k >= 1; k--) { ctx.strokeStyle = PG.rgba(C[fo.c], 1.05 - 0.085 * k); ctx.lineWidth = 1.7; PG.contour(ctx, v, (w, h) => J(fo, w, h), J0 + top * (k / 8) ** (fo.k === 'sq' ? 2 : 1.35), { step: 7 }); } ctx.restore(); });
      order(I).forEach(q => { const x = M.clamp(fits[q.i].w, PB.x0, PB.x1), y = M.clamp(fits[q.i].h, 0, 10); dot(ctx, C, X(x), Y(y), q.on ? 7.5 : 5.5, C[q.c]); });
      const mx = M.clamp(X(ff.w), b.x0 + 46, b.x1 - 46), my = Y(M.clamp(ff.h, 0, 10)); PG.text(ctx, `lowest: ${sz(J0)}`, mx, my + (my > b.y1 - 40 ? -18 : 19), { C, size: 12, bold: true, align: 'center', color: C[fo.c], halo: true });
      if (me) { const x = X(me[0]), y = Y(me[1]); diamond(ctx, C, x, y, 8); PG.text(ctx, `yours: ${sz(J(fo, me[0], me[1]))}`, M.clamp(x, b.x0 + 46, b.x1 - 46), y + (y < b.y0 + 30 ? 18 : -17), { C, size: 12, bold: true, align: 'center', halo: true }); }
      title(ctx, C, f.w < 330 ? `Average loss: ${fo.name}` : `Average loss of every line: ${fo.name}`); if (f.w > 380) PG.text(ctx, '↑\uFE0E height at the middle', f.w - 12, 15, { C, size: 11.5, align: 'right', color: C.ink2 });
    }

    let vX = null, vM = null, vK = null;
    const CC = (C, y) => (y ? C.rose : C.teal);
    function mk(ctx, C, x, y, r, c, lw, stroke) { ctx.beginPath(); if (c) ctx.rect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8); else ctx.arc(x, y, r, 0, 7); ctx.fillStyle = CC(C, c); ctx.fill(); ctx.lineWidth = lw || 1.5; ctx.strokeStyle = stroke || C.surface; ctx.stroke(); }
    function drawBound() {
      const I = items(), T = I.map(theta), fo = I.find(q => q.on), t = T[fo.i], cost = clsCost(fo, XC, t), flat = bk === 0;
      { const [f, ctx, C] = begin(cX), v = PG.view({ x0: -4, x1: 4, y0: -4, y1: 4 }, f.w - 14, f.h - 48, { pad: 0 }), b = { x0: 10, x1: f.w - 8, y0: 30, y1: f.h - 18 }, X = x => b.x0 + (b.x1 - b.x0) * (x + 4) / 8, Y = y => b.y1 - (b.y1 - b.y0) * (y + 4) / 8; void v; vX = { b, X, Y, ix: p => -4 + 8 * (p - b.x0) / (b.x1 - b.x0), iy: p => -4 + 8 * (b.y1 - p) / (b.y1 - b.y0) };
        // the line z = c of a boundary, cut out of a large square
        const seg = (t, c) => { const n = Math.hypot(t[0], t[1]); if (n < 1e-9) return null; const u = [t[0] / n, t[1] / n], d = (c - t[2]) / n, p = [u[0] * d, u[1] * d]; return [[p[0] - 20 * u[1], p[1] + 20 * u[0]], [p[0] + 20 * u[1], p[1] - 20 * u[0]], u]; };
        clip(ctx, b, () => {
          const s = seg(t, 0); ctx.fillStyle = PG.rgba(C.teal, 0.1); if (s) ctx.fillRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
          if (s) { const [p, q, u] = s, far = [[q[0] + 30 * u[0], q[1] + 30 * u[1]], [p[0] + 30 * u[0], p[1] + 30 * u[1]]]; ctx.beginPath(); [p, q, ...far].forEach((w, i) => (i ? ctx.lineTo(X(w[0]), Y(w[1])) : ctx.moveTo(X(w[0]), Y(w[1])))); ctx.closePath(); ctx.fillStyle = C.surface; ctx.fill(); ctx.fillStyle = PG.rgba(C.rose, 0.1); ctx.fill(); }
          if (fo.k === 'hinge') [-1, 1].forEach(c => { const m = seg(t, c); if (m) poly(ctx, [[X(m[0][0]), Y(m[0][1])], [X(m[1][0]), Y(m[1][1])]], C[fo.c], 1.8, [6, 5]); });
          order(I).forEach(q => { const m = seg(T[q.i], 0); if (m) poly(ctx, [[X(m[0][0]), Y(m[0][1])], [X(m[1][0]), Y(m[1][1])]], C[q.c], q.on ? 4 : 2.3); });
        });
        XC.forEach((q, i) => { const wrong = !flat && (A.scoreOf(t, q) > 0) !== !!q[2]; mk(ctx, C, X(q[0]), Y(q[1]), i === pick ? 7.5 : 6, q[2], wrong || i === pick ? 2.6 : 1.5, wrong || i === pick ? C.ink : C.surface); });
        ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
        if (flat) PG.waitTag(ctx, ['Not trained yet: press Play', 'Press Play'], (b.x0 + b.x1) / 2, b.y1 - 20, C);
        // each name sits on its own line, near the lower edge or the side where it leaves the picture
        const L_ = I.map(q => { const m = T[q.i], y = -3.6 + 0.62 * q.i; if (Math.abs(m[0]) < 1e-9) return null; const x = -(m[2] + m[1] * y) / m[0]; return x > -4 && x < 4 ? { q, x: X(x), y: Y(y) } : null; }).filter(Boolean); L_.forEach(l => { const right = l.x > (b.x0 + b.x1) / 2; PG.text(ctx, l.q.name, l.x + (right ? -8 : 8), l.y, { C, size: 12, bold: true, halo: true, color: C[l.q.c], align: right ? 'right' : 'left' }); });
        title(ctx, C, flat ? 'All weights are 0: no boundary yet' : f.w < 420 ? 'The best boundaries' : bk == null ? 'The best boundary of each loss' : `The boundaries after ${bk} steps`); let x = f.w - 12; [[1, 'B'], [0, 'A']].forEach(([c, s]) => { PG.text(ctx, s, x, 15.5, { C, size: 12, bold: true, align: 'right' }); mk(ctx, C, x - 17, 15, 5, c); x -= 36; });
        if (f.w > 520) PG.text(ctx, 'dark outline: wrong side', x - 4, 15, { C, size: 11.5, align: 'right', color: C.ink2 }); }
      { const [f, ctx, C] = begin(cM), b = { x0: 38, x1: f.w - 12, y0: 32, y1: f.h - 34 }, R = 6, m = XC.map(q => (q[2] ? 1 : -1) * A.scoreOf(t, q)), W = Math.max(1, fo.cw), g = u => CLS[fo.k].f(u, 1, fo.p), hi = Math.max(fo.k === 'sqp' ? 1.15 : 3, ...cost.map(c => c * 1.12)), X = u => b.x0 + (b.x1 - b.x0) * (M.clamp(u, -R, R) + R) / (2 * R), Y = v => b.y1 - (b.y1 - b.y0) * v / hi;
        axes(ctx, C, b, { X, Y, xt: [-6, -4, -2, 0, 2, 4, 6], yt: ticks(0, hi, 4), xl: f.w < 330 ? 'margin' : 'margin: score on the side of the truth' });
        ctx.fillStyle = PG.rgba(C.slate, 0.12); ctx.fillRect(b.x0, b.y0, X(0) - b.x0, b.y1 - b.y0); PG.text(ctx, 'wrong side', b.x0 + 8, b.y1 - 12, { C, size: 11.5, bold: true, color: C.ink2, halo: true }); PG.text(ctx, 'right side', b.x1 - 6, b.y0 + 10, { C, size: 11.5, bold: true, align: 'right', color: C.ink2 });
        clip(ctx, b, () => { (W > 1 ? [W, 1] : [1]).forEach(w => poly(ctx, Array.from({ length: 121 }, (_, i) => { const u = -R + i / 10; return [X(u), Y(w * g(u))]; }), W > 1 ? CC(C, w > 1) : C[fo.c], 3)); }); if (W > 1) PG.text(ctx, `class B: × ${W}`, b.x1 - 6, b.y0 + 27, { C, size: 12, bold: true, align: 'right', color: C.rose, halo: true });
        XC.map((q, i) => i).sort((i, j) => XC[i][2] - XC[j][2]).forEach(i => mk(ctx, C, X(m[i]), Y(cost[i]), i === pick ? 7 : 5, XC[i][2], i === pick ? 2.4 : 1.3, i === pick ? C.ink : C.surface)); vM = { pts: XC.map((q, i) => [X(m[i]), Y(cost[i])]) };
        title(ctx, C, [`Every point on its curve: ${fo.name}`, `Points on the curve: ${fo.name}`, `On the curve: ${fo.name}`]); }
      const s = total(cost), cB_ = total(cost.filter((_, i) => XC[i][2]));
      { const [f, ctx, C] = begin(cK), n = XC.length, b = { x0: 40, x1: f.w - 12, y0: 34, y1: f.h - 26 }, idx = cost.map((_, i) => i).sort((i, j) => cost[j] - cost[i]), hi = Math.max(...cost) * 1.12 || 1, w = (b.x1 - b.x0) / n, Y = v => b.y1 - (b.y1 - b.y0) * v / hi; vK = { b, w, idx };
        axes(ctx, C, b, { X: u => u, Y, xt: [], yt: ticks(0, hi, 3), yf: v => (v !== 0 && Math.abs(v) < 0.001 ? v.toExponential(0).replace('-', '−') : minus(v)) }); idx.forEach((i, k) => { ctx.fillStyle = CC(C, XC[i][2]); ctx.globalAlpha = i === pick ? 1 : 0.82; ctx.beginPath(); ctx.roundRect(b.x0 + k * w + w * 0.12, Y(cost[i]), w * 0.76, Math.max(1.5, b.y1 - Y(cost[i])), [3, 3, 0, 0]); ctx.fill(); ctx.globalAlpha = 1; if (i === pick) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); } });
        title(ctx, C, f.w < 420 ? `Cost of each point: ${fo.name}` : `Cost of each point, the most expensive first: ${fo.name}`); if (s === 0) ['No point costs anything.', `The ${A.pulls(fo.k, fo.p, XC, t)} points on the margin hold the boundary.`].forEach((m, i) => PG.text(ctx, m, (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2 - 10 + 20 * i, { C, size: f.w < 420 ? 11.5 : 13, bold: true, align: 'center', color: C.ink2, halo: true })); const top = idx.slice(0, 3).reduce((a, i) => a + cost[i], 0); if (s > 1e-3 && !flat) PG.text(ctx, `the first three: ${pct(top / s)} of all cost`, b.x1, b.y0 + 14, { C, size: 12, bold: true, align: 'right', color: C.ink2, halo: true }); PG.text(ctx, `${n} points`, b.x1, b.y1 + 13, { C, size: 11.5, bold: true, align: 'right', color: C.ink2 }); }
      mets.bound.set(bk == null ? 'best' : String(bk), s > 1e-9 ? pct(cB_ / s) : '0%');
      tile('bound', I, q => { if (flat) return [['right', '–'], ['B found', '–'], ['false alarms', '–']]; const j = A.judge(T[q.i], XC); return [['right', `${j.ok} of ${j.n}`], ['B found', `${j.tp} of ${j.pos}`], ['false alarms', String(j.fp)]]; });
    }
    function draw(fromRun) { ({ curve: drawCurve, line: drawLine, bound: drawBound }[st.mx])(); results(); if (insp && (!fromRun || insp.active)) insp.refresh(); }

    /* ---------- pointing and dragging ---------- */
    const setX = p => { const u = vC.iu(p.x); if (st.kd === 'cls') { st.z = M.clamp(+u.toFixed(2), -8, 8); sZ.set(st.z, true); } else { st.r = +u.toFixed(2); sRr.set(st.r, true); } hard(); };
    [cC, cG].forEach(c => PG.pointer(c.el, { down: p => { setX(p); return true; }, drag: setX }));
    PG.pointer(cS.el, { click: () => insp.toggle({ kind: 'fn', id: 0 }) });
    const hit = (pts, p, r) => { let b = -1, d = r * r; pts.forEach((q, i) => { const e = (q[0] - p.x) ** 2 + (q[1] - p.y) ** 2; if (e < d) { d = e; b = i; } }); return b; };
    const r1 = v => +v.toFixed(1), hitR = p => hit(now().map(q => [vD.X(q[0]), vD.Y(q[1])]), p, 18), hitC = p => hit(XC.map(q => [vX.X(q[0]), vX.Y(q[1])]), p, 18);
    const setR = X => { st.pr = A.ptsText(X); hard(); }, setC = X => { st.pc = A.ptsText(X); hard(); };
    let hand = -1;
    PG.pointer(cD.el, {
      down: p => { hand = tool === 'move' ? hitR(p) : -1; if (hand < 0) return false; run.stop(); sweep = null; mark = hand; draw(); return true; },
      drag: p => { if (hand < 0) return; const X = XR.map(q => q.slice()); X[hand] = [M.clamp(r1(vD.ix(p.x)), 0, 10), M.clamp(r1(vD.iy(p.y)), 0, 10)]; if (st.pr || X[hand][0] !== XR[hand][0] || X[hand][1] !== XR[hand][1]) setR(X); },
      click: p => { const i = hitR(p); if (tool === 'add' && i < 0) { const x = r1(vD.ix(p.x)), y = r1(vD.iy(p.y)); if (XR.length < 80 && x >= 0 && x <= 10 && y >= 0 && y <= 10) { mark = XR.length; setR(XR.concat([[x, y]])); } } else if (tool === 'cut' && i >= 0) { if (XR.length > 3) { if (mark >= i && mark > 0) mark--; setR(XR.filter((_, j) => j !== i)); } } else if (i >= 0) { mark = i; draw(); insp.toggle({ kind: 'pt', id: i }); } }
    });
    PG.pointer(cB.el, { click: p => { const k = Math.floor((p.x - vB.b.x0) / vB.w), i = vB.idx[k]; if (i == null) return; mark = i; sweep = null; draw(); insp.toggle({ kind: 'pt', id: i }); } });
    const setMe = p => { const [w, h] = vP.inv(p); st.me = [st.md === 'line' ? M.clamp(w, PB.x0, PB.x1) : 0, M.clamp(h, 0, 10)].map(v => +v.toFixed(2)).join('_'); if (!insp.pinned || insp.pinned.kind !== 'me') insp.pin({ kind: 'me', id: 0 }); changed(); };
    PG.pointer(cP.el, { down: p => { run.stop(); setMe(p); return true; }, drag: setMe });
    PG.pointer(cI.el, { click: () => insp.toggle({ kind: 'follow', id: 0 }) });
    PG.pointer(cX.el, {
      down: p => { hand = tool === 'move' ? hitC(p) : -1; if (hand < 0) return false; pick = hand; draw(); return true; },
      drag: p => { if (hand < 0) return; const X = XC.map(q => q.slice()); X[hand] = [M.clamp(r1(vX.ix(p.x)), -4, 4), M.clamp(r1(vX.iy(p.y)), -4, 4), X[hand][2]]; setC(X); },
      click: p => { const i = hitC(p); if ((tool === '0' || tool === '1') && i < 0) { if (XC.length < 80) { pick = XC.length; setC(XC.concat([[M.clamp(r1(vX.ix(p.x)), -4, 4), M.clamp(r1(vX.iy(p.y)), -4, 4), +tool]])); } } else if (tool === 'cut' && i >= 0) { const X = XC.filter((_, j) => j !== i); if (X.length > 3 && new Set(X.map(q => q[2])).size === 2) { pick = -1; setC(X); } } else if (i >= 0) { pick = i; draw(); insp.toggle({ kind: 'cp', id: i }); } }
    });
    PG.pointer(cM.el, { click: p => { const i = hit(vM.pts, p, 16); if (i >= 0) { pick = i; draw(); insp.toggle({ kind: 'cp', id: i }); } else insp.toggle({ kind: 'fn', id: 0 }); } });
    PG.pointer(cK.el, { click: p => { const i = vK.idx[Math.floor((p.x - vK.b.x0) / vK.w)]; if (i == null) return; pick = i; draw(); insp.toggle({ kind: 'cp', id: i }); } });
    TABS.forEach(([t]) => tiles[t].addEventListener('click', e => { const b = e.target.closest('[data-i]'); if (!b) return; const i = +b.dataset.i, was = focus(); if (live()) { if (i !== st.sv) applyScen(st.scn, i); } else { st.fo = items()[i].k; changed(); } insp.pin(was.i === i && insp.pinned && insp.pinned.kind === 'fn' ? null : { kind: 'fn', id: i }); }));

    /* ---------- Inspector ---------- */
    const F2 = v => F(Math.abs(v) < 0.005 ? 0 : v, 2), C1 = k => PG.col()[k], link = (h, t) => `<a href="#play-${h}">${t}</a>`, foc = () => C1(focus().c);
    // the calculation of one loss with its numbers. cls: at the score z with the truth y; reg: at the error r
    function calcReg(q, r) {
      const v = REG[q.k].f(r, q.p), a = Math.abs(r), R = TN(r, 2), A2 = TN(a, 2);
      if (q.k === 'sq') return `(${R})^2${PG.eq(PG.rnd(r, 2) ** 2, v, 3, 1)}${TN(v, 3)}`; if (q.k === 'abs') return `|${R}|=${TN(v, 2)}`;
      if (q.k === 'huber') return a <= q.p.d ? `\\tfrac12(${R})^2${PG.eq(PG.rnd(r, 2) ** 2 / 2, v, 3, 1)}${TN(v, 3)}` : `${TN(q.p.d, 1)}\\,(${A2}-\\tfrac12\\cdot${TN(q.p.d, 1)})${PG.eq(q.p.d * (PG.rnd(a, 2) - q.p.d / 2), v, 3, 1)}${TN(v, 3)}`;
      if (q.k === 'quant') { const t = r < 0 ? q.p.t : +(1 - q.p.t).toFixed(2); return `${t}\\cdot${A2}${PG.eq(t * PG.rnd(a, 2), v, 3, 1)}${TN(v, 3)}`; } return `\\ln(\\cosh ${R})\\approx${TN(v, 3)}`;
    }
    function calcCls(q, z, y) {
      const v = CLS[q.k].f(z, y, q.p), p = A.sig(z), c = y ? p : A.sig(-z), Q = szT(c), m = y ? z : -z, t = A.aim(y, q.p.ep);
      return { ce: `-\\ln ${Q}\\approx${szT(v)}`, sqp: `(${szT(p)}-${y})^2\\approx${szT(v)}`, hinge: `\\max(0,\\;1-(${TN(m, 2)}))=${TN(v, 2)}`, focal: `(1-${TN(c, 3)})^{${q.p.ga}}\\cdot${szT(A.soft(-m))}\\approx${szT(v)}`, soft: `-${TN(t, 2)}\\ln p-${TN(1 - t, 2)}\\ln(1-p)\\approx${szT(v)},\\quad p=${szT(p)}`, zo: `\\text{${v ? 'wrong' : 'right'}}\\Rightarrow ${v}` }[q.k];
    }
    const WHAT = { reg: 'r = prediction − truth.', cls: 'z is the score, p = σ(z) the probability of class B, y the truth (1 for B, 0 for A), q the probability given to the true class, m the margin: the score counted toward the side of the truth.' };
    function explainFn() {
      const q = focus(), cls = isCls(), T = (cls ? CLS : REG)[q.k], sym = q.k === 'soft' ? ` t = ${F(1 - q.p.ep / 2, 2)} is the softened truth.` : '', long = T.long[0].toUpperCase() + T.long.slice(1), o = { kicker: 'Loss', color: foc(), title: long, body: `<p>${TELL[q.k]}</p>`, tex: [`\\text{loss}=${TEX[q.k][0]}`, `\\text{slope}=${TEX[q.k][1]}`] };
      if (st.mx === 'curve') {
        const x = descend(q)[Math.min(ck, NM())], g = cls ? CLS[q.k].g(x, st.y, q.p) : REG[q.k].g(x, q.p); o.tex.push(`\\text{here: }${cls ? calcCls(q, x, st.y) : calcReg(q, x)}`); o.rows = [cls ? ['score z', F2(x)] : ['error r', F2(x)]].concat(cls ? [['probability of class B', sz(A.sig(x))]] : [], [['slope', sz(g)], ['next step: −η · slope', sz(-st.eta * g)]]);
        if (q.k === 'ce') o.rows.push(['prediction − truth', `${sz(A.sig(x))} − ${st.y} = ${sz(g)}`]);
      }
      o.foot = WHAT[cls ? 'cls' : 'reg'] + sym + (q.k === 'ce' ? ` Why does the sigmoid cancel? See the output layer in the ${link('activation', 'Activation function lab')}.` : ''); return o;
    }
    function explainPt(i) {
      const X = now(), u = X[i]; if (!u) return null; const I = items(), q = focus(), f = fitR(q, X), r = at(f, u[0]) - u[1], c = regCost(q, X, f), n = X.length;
      return { kicker: 'One point', color: foc(), title: `${r > 0 ? 'The line is too high' : r < 0 ? 'The line is too low' : 'The line hits this point'}`, body: `<p>Point (${F(u[0], 1)}, ${F(u[1], 1)}). The error is what the line says minus the true value.</p>`, tex: [`r=${TN(at(f, u[0]), 2)}-${TN(u[1], 1)}${PG.eq(PG.rnd(at(f, u[0]), 2) - u[1], r, 2, 1)}${TN(r, 2)}`, `\\text{loss}=${calcReg(q, r)}`],
        rows: [['share of the whole cost', pct(share(c, i))], ['a fair share would be', pct(1 / n)], ['its pull on the line (slope)', sz(REG[q.k].g(r, q.p))]].concat(I.filter(o => !o.on).map(o => { const g = fitR(o, X); return [`with ${esc(o.name)}: error`, F(at(g, u[0]) - u[1], 2)]; })), foot: 'At the best line all pulls together cancel. Squared error pulls harder the larger the error is. Drag the point, or press Play to move it from the bottom to the top.' };
    }
    function explainMe() {
      const q = focus(), X = now(), f = fitR(q, X); if (!st.me) return null; const [w, h] = st.me.split('_').map(Number), J = A.meanLoss(q.k, q.p, X, w, h), J0 = A.meanLoss(q.k, q.p, X, f.w, f.h);
      return { kicker: 'Your line ◆', color: C1('ink'), title: J - J0 < 0.02 * J0 + 1e-3 ? 'Almost as good as the best one' : `Average loss ${sz(J)}`, body: `<p>Every place in this map is one line. The rings connect lines with the same average ${esc(REG[q.k].long)}. The dot in the middle is the best line.</p>`, tex: st.md === 'line' ? [`\\hat y=${TN(h, 2)}${w < 0 ? '-' : '+'}${TN(Math.abs(w), 2)}\\,(x-5)`] : [`\\hat y=${TN(h, 2)}`], rows: [['your average loss', sz(J)], ['the lowest possible', sz(J0)], ['difference', sz(J - J0)]], foot: `Choose another loss in the tiles: the rings change their shape, and the lowest place moves. How to walk downhill in such a map: ${link('optimize', 'Optimizer arena')}.` };
    }
    function explainFollow() {
      const I = items(), u = XR[mark]; return { kicker: 'One point moves', color: foc(), title: 'Does the line follow?', body: `<p>The marked point moves from height 0 to 10, and all other points stay. Each curve shows how high the best line of a loss is at x = ${F(u[0], 1)}.</p>`, rows: I.map(q => { const v = follow(q); return [`${esc(q.name)}: from 0 to 10 the line moves by`, F(v[40] - v[0], 2)]; }), foot: 'A straight rising curve means: the farther away the point is, the more the line gives in. A flat end means: beyond some distance the line ignores it.' };
    }
    function explainCp(i) {
      const u = XC[i]; if (!u) return null; const q = focus(), t = theta(q), z = A.scoreOf(t, u), c = clsCost(q, XC, t), m = u[2] ? z : -z, g = CLS[q.k].g(z, u[2], q.p) * (u[2] ? q.cw : 1);
      return { kicker: `A point of class ${u[2] ? 'B' : 'A'}`, color: CC(PG.col(), u[2]), title: m > 0 ? 'On the right side' : m < 0 ? 'On the wrong side' : 'On the boundary', body: `<p>The score z says how far the point lies on the B side. ${q.k === 'hinge' ? (m >= 1.001 ? 'It is beyond the margin, so it costs nothing and does not pull.' : 'It is not beyond the margin of 1, so it holds the boundary in place.') : 'The farther it is on its own side, the less it costs.'}</p>`,
        tex: [`z=${TN(t[0], 2)}\\cdot(${TN(u[0], 1)})${t[1] < 0 ? '-' : '+'}${TN(Math.abs(t[1]), 2)}\\cdot(${TN(u[1], 1)})${t[2] < 0 ? '-' : '+'}${TN(Math.abs(t[2]), 2)}${PG.eq(PG.rnd(t[0], 2) * u[0] + PG.rnd(t[1], 2) * u[1] + PG.rnd(t[2], 2), z, 2, 1)}${TN(z, 2)}`, `\\text{loss}=${calcCls(q, z, u[2])}`],
        rows: (q.k === 'hinge' ? [['margin', F(m, 2)]] : [['probability of class B', sz(A.sig(z))]]).concat(q.cw > 1 && u[2] ? [['times the weight', '× ' + q.cw]] : [], [['share of the whole cost', pct(share(c, i))], ['its pull (slope for z)', sz(g)]]), foot: 'Drag the point across the boundary and watch its bar grow.' };
    }
    make();
    insp = PG.inspector(L.insp, {
      idle: () => {
        const q = focus(), I = items();
        if (st.mx === 'curve') {
          if (ck) return explainFn();
          return st.kd === 'cls' ? { kicker: 'One prediction', color: foc(), title: 'What does a wrong class cost?', body: `<p>The model gives a <b>score</b> z. The sigmoid turns it into p, the probability of class B. The <b>loss</b> compares p with the truth: here class ${st.y ? 'B' : 'A'}.</p><p>With cross-entropy the slope is simply <b>prediction minus truth</b>. With the squared error on p, the flat ends of the sigmoid stay in the slope and can make it almost 0.</p>`, tex: ['p=\\sigma(z)=\\frac1{1+e^{-z}}', '\\text{cross-entropy: }\\frac{\\partial L}{\\partial z}=p-y'], rows: I.map(o => [`${esc(o.name)}: loss, slope`, `${sz(CLS[o.k].f(st.z, st.y, o.p))}, ${sz(CLS[o.k].g(st.z, st.y, o.p))}`]), foot: `Drag in the charts, or press Play. The sigmoid and its flat ends: ${link('activation', 'Activation function lab')}. Training a whole network: ${link('neural', 'Neural network lab')}.` }
            : { kicker: 'One prediction', color: foc(), title: 'What does an error cost?', body: '<p>A <b>loss function</b> turns an error into one number: the cost. Training makes this number small. Its <b>slope</b> tells the model which way to go, and how strongly.</p>', tex: ['r=\\hat y-y,\\qquad r\\leftarrow r-\\eta\\cdot\\text{slope}'], rows: I.map(o => [`${esc(o.name)}: loss, slope`, `${sz(REG[o.k].f(st.r, o.p))}, ${sz(REG[o.k].g(st.r, o.p))}`]), foot: 'Drag in the charts, or press Play. Click a tile for its formula with numbers. The green line is the truth: error 0.' };
        }
        if (st.mx === 'line') { const X = now(), f = fitR(q, X); return { kicker: st.md === 'line' ? 'Fit a line' : 'Fit one number', color: foc(), title: `The lowest average ${REG[q.k].long}`, body: `<p>Each colored line is the best one for its loss. No other ${st.md === 'line' ? 'line' : 'number'} has a lower average loss on these points. The thin bars are the errors of the loss in focus.</p>`, tex: st.md === 'line' ? [`\\hat y=${TN(f.h, 2)}${f.w < 0 ? '-' : '+'}${TN(Math.abs(f.w), 2)}\\,(x-5)`] : [`\\hat y=${TN(f.h, 2)}`], rows: I.map(o => { const g = fitR(o, X); return [`${esc(o.name)}: ${st.md === 'line' ? 'slope, height at x = 5' : 'value'}`, st.md === 'line' ? `${F(g.w, 2)}, ${F(g.h, 2)}` : F(g.h, 2)]; }), foot: `Drag the red point. Click a point, a bar or the map for the numbers. Other models for numbers: ${link('regression', 'Regression lab')}.` }; }
        const t = theta(q), j = A.judge(t, XC); return { kicker: 'Draw a boundary', color: foc(), title: `${bk == null ? 'The best' : 'The current'} boundary for ${CLS[q.k].long}`, body: '<p>The boundary is where the score is 0. Each loss adds up what all points cost and moves the boundary until the total is as low as possible.</p>', tex: ['z=w_1x_1+w_2x_2+b'], rows: [['w₁, w₂, b', t.map(v => F(v, 2)).join(', ')], ['points on the right side', bk === 0 ? '–' : `${j.ok} of ${j.n}`], ['points that pull',`${A.pulls(q.k, q.p, XC, t)} of ${j.n}`]].concat(q.cw > 1 ? [['weight of class B', '× ' + q.cw]] : []), foot: `Drag a point, or click one for its numbers. Curved boundaries and other methods: ${link('classify', 'Classifier studio')}. Weighing misses against false alarms: ${link('evaluate', 'Evaluation and overfitting lab')}.` };
      },
      explain: s => (s.kind === 'fn' ? explainFn() : st.mx === 'line' ? (s.kind === 'pt' ? explainPt(s.id) : s.kind === 'me' ? explainMe() : s.kind === 'follow' ? explainFollow() : null) : st.mx === 'bound' && s.kind === 'cp' ? explainCp(s.id) : null)
    });

    /* ---------- start ---------- */
    layout(); syncAll(); changed();
    const offR = PG.onResize(L.stage, () => draw()), offT = PG.onTheme(() => draw());
    api.about(`<h2>How to use this lab</h2>
<p>A loss function says with one number how bad a prediction is. Training makes this number small. So the loss decides what the model cares about. This lab shows it for one prediction, for a line and for a boundary between two classes.</p>
<ul><li><b>Scenarios.</b> The bar above the lab sets everything up for one idea. All versions of a scenario are drawn together, and the version you click is in focus. “Free play” leaves the scenario.</li>
<li><b>One prediction.</b> Choose whether the model predicts a number or a class, and tick up to four losses. Drag in the charts to move the prediction. The left chart shows the cost, the right one the slope. Play lets every loss move its own prediction by gradient descent.</li>
<li><b>Fit a line.</b> Drag any point: the best line of every loss follows at once. The bars show what each point costs. In the map on the right every place is one line. Drag in it to try your own line ◆. Play moves the red point from the bottom to the top.</li>
<li><b>Draw a boundary.</b> Play learns the boundaries from zero. After that, drag points of class A and class B: the best boundaries follow at once. The upper right chart puts every point on the curve of the loss, and the bars show who pays most. “Weight of class B” makes missed B points more expensive.</li>
<li><b>Tiles and Inspector.</b> Click a tile to put a loss in focus. Click a point, a bar or a chart, and the Inspector shows the formula with the real numbers.</li></ul>
<h2>Things to try</h2>
<ul><li>In “One outlier”, drag the red point up and down. At what height do the three lines agree?</li>
<li>In “One prediction”, choose Huber and make δ larger, step by step. Which loss does it become? And for a very small δ?</li>
<li>In “Near the target”, choose a smaller step size η. Does the absolute error reach the goal now?</li>
<li>In “Mean or median”, place your own number ◆ at 3.5. Which of the two losses likes it better, compared with its own best value?</li>
<li>In “A safety margin”, press Play, then drag a far point around on its own side. Which of the two boundaries does not move at all?</li>
<li>In “A rare class”, press Play, then raise the weight of class B from 1 to 20. How many false alarms does each found B cost?</li></ul>
<h2>What is simplified</h2>
<p>The loss of one example is shown without the factor ½ that some books put in front of the squared error. Huber has the factor ½ in its middle part, as in the notes. At a corner or a jump the slope is set to 0, and for the hinge loss at margin 1 as well.</p>
<p>The boundary has a small penalty on the weights, λ/2 (w₁² + w₂²) with λ = ${A.LAM}. Without it, classes that can be separated would push the weights to infinity. The squared error on p and the focal loss may have several low places: the lab starts from three places and keeps the lowest.</p>
<p>Play in “Draw a boundary” uses Adam (adaptive moment estimation) with all points in every step. For the absolute and the quantile loss several lines can be equally good, and the lab then shows their average. There is no test data here: every number is about the points you see.</p>
<p>All losses, slopes, lines and boundaries are compared with NumPy, SciPy and scikit-learn, and the claims of the scenarios are tested. The outlier, the safety margin, the wrong label and the rare class are also tested on other random data.</p>
<h2>References</h2>
<ul><li>P. J. Huber, <a href="https://doi.org/10.1214/aoms/1177703732" target="_blank" rel="noopener">Robust estimation of a location parameter</a>, Annals of Mathematical Statistics, 1964. The Huber loss.</li>
<li>R. Koenker and G. Bassett, <a href="https://doi.org/10.2307/1913643" target="_blank" rel="noopener">Regression quantiles</a>, Econometrica, 1978. The quantile loss.</li>
<li>C. Cortes and V. Vapnik, <a href="https://doi.org/10.1007/BF00994018" target="_blank" rel="noopener">Support-vector networks</a>, Machine Learning, 1995. The hinge loss at work, with a margin.</li>
<li>X. Glorot and Y. Bengio, <a href="https://proceedings.mlr.press/v9/glorot10a.html" target="_blank" rel="noopener">Understanding the difficulty of training deep feedforward neural networks</a>, AISTATS, 2010. Compares cross-entropy with squared error, which has more flat places.</li>
<li>T.-Y. Lin, P. Goyal, R. Girshick, K. He and P. Dollár, <a href="https://arxiv.org/abs/1708.02002" target="_blank" rel="noopener">Focal loss for dense object detection</a>, International Conference on Computer Vision, 2017.</li>
<li>C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens and Z. Wojna, <a href="https://arxiv.org/abs/1512.00567" target="_blank" rel="noopener">Rethinking the Inception architecture for computer vision</a>, Conference on Computer Vision and Pattern Recognition, 2016. Label smoothing, Section 7.</li>
<li>A. Ghosh, H. Kumar and P. S. Sastry, <a href="https://arxiv.org/abs/1712.09482" target="_blank" rel="noopener">Robust loss functions under label noise for deep neural networks</a>, AAAI Conference on Artificial Intelligence, 2017. Why losses with a limit stand wrong labels better.</li></ul>`);
    return { destroy() { run.stop(); offR(); offT(); insp.destroy(); modeBar.destroy(); scBar.remove(); } };
  });
})();
