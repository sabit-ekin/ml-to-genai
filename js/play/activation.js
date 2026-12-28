/* Activation function lab (#play-activation): what a neuron does with its sum z before it passes it on. Five tabs (link parameter mx):
     curve  up to four functions and their slopes at the same z            next  why outputs around 0 help the next neuron
     sum    a few neurons added up into a curve, trained in the browser    out   the last layer: linear, sigmoid, softmax, temperature
     deep   signal and gradient through many layers
   One Run row drives all of them. The math and the scenarios are in activation-algo.js (tested in node).
   The link holds only what differs from the chosen scenario version (sn, sv), or from A.SCN_DEF in free play. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.activation, F = PG.fmt, TN = PG.tex.n, esc = PG.esc, FUN = A.FUN, KEYS = A.KEYS, el = PG.el;
  const COLOR = { lin: 'slate', step: 'rose', sigmoid: 'blue', tanh: 'teal', relu: 'orange', leaky: 'gold', elu: 'green', gelu: 'purple', silu: 'rose', softplus: 'green' };
  const PAL = ['blue', 'orange', 'teal', 'purple', 'gold', 'rose', 'green', 'slate'];
  const TABS = [
    ['curve', 'Curve and slope', 'Up to four functions in one chart, with their slopes below'],
    ['sum', 'Neurons added up', 'A few neurons draw a curve together: train them, or set them by hand'],
    ['deep', 'Many layers', 'How large the signal and the gradient are after 5 to 50 layers'],
    ['next', 'Centered or not', 'What outputs that are always positive do to the neuron after them'],
    ['out', 'Output layer', 'Scores become the answer: linear, sigmoid or softmax, with a temperature']
  ];
  const LRS = [0.003, 0.01, 0.03, 0.1, 0.3], TEMPS = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10], NMAX = 200;
  const OUTS = { lin: 'Linear', sigmoid: 'Sigmoid', softmax: 'Softmax' };
  const JUMP = { step: 1, relu: 1, leaky: 1, elu: 1 };   // functions whose slope may jump at z = 0
  const sup = n => String(n).replace(/-/g, '⁻').replace(/\d/g, d => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]);
  // a size that may be tiny or huge: 0.42, 2·10⁻¹⁹
  const sz = v => { if (v === 0) return '0'; const a = Math.abs(v); if (a >= 0.001 && a < 1e4) return F(v, a >= 100 ? 0 : a >= 1 ? 2 : 3); const [m, e] = a.toExponential(0).split('e'); return `${v < 0 ? '−' : ''}${m}·10${sup(+e)}`; };
  const szT = v => { if (v === 0) return '0'; const a = Math.abs(v); if (a >= 0.001 && a < 1e4) return TN(v, a >= 100 ? 0 : a >= 1 ? 2 : 3); const [m, e] = v.toExponential(1).split('e'); return `${m}\\times 10^{${+e}}`; };
  const ticks = (a, b, k) => { const raw = (b - a) / k, p = Math.pow(10, Math.floor(Math.log10(raw))), m = [1, 2, 5, 10].find(q => q * p >= raw * 0.999) * p, o = []; for (let v = Math.ceil(a / m - 1e-9) * m; v <= b + 1e-9; v += m) o.push(+v.toPrecision(6) || 0); return o; };
  const minus = v => String(v).replace('-', '−');

  if (!document.getElementById('ac-style')) {
    const s = document.createElement('style'); s.id = 'ac-style';
    s.textContent = '.pg-stage.ac-stage{grid-template-columns:minmax(0,1fr)}.ac-t{display:grid;gap:.6em;min-height:0;min-width:0;grid-template-columns:minmax(0,1fr)}.ac-t[hidden]{display:none}'
      + '.ac-curve{grid-template-rows:minmax(0,1.5fr) minmax(0,1fr) auto}.ac-sum,.ac-deep,.ac-next{grid-template-columns:repeat(2,minmax(0,1fr))}.ac-sum{grid-template-rows:minmax(0,1.45fr) minmax(0,1fr)}.ac-deep{grid-template-rows:minmax(0,1fr) minmax(0,1.15fr)}.ac-next{grid-template-rows:minmax(0,1.35fr) minmax(0,1fr)}.ac-wide{grid-column:1/-1}'
      + '.ac-out{grid-template-columns:repeat(6,minmax(0,1fr));grid-template-rows:minmax(0,1.25fr) minmax(0,1fr)}.ac-out>:nth-child(-n+3){grid-column:span 2}.ac-out>:nth-child(n+4){grid-column:span 3}'
      + '.ac-tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.5em}.ac-tile{text-align:left;font:600 .84em/1.3 var(--ui);padding:.5em .6em;border:1px solid var(--line);border-left:5px solid var(--c);border-radius:8px;background:var(--surface);color:var(--ink);cursor:pointer;min-width:0}.ac-tile:hover{background:color-mix(in srgb,var(--c) 9%,var(--surface))}.ac-tile b{display:block;color:var(--c);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.ac-tile span{display:flex;justify-content:space-between;gap:.4em;color:var(--ink-2)}.ac-tile i{font:700 1em var(--mono);color:var(--ink)}.ac-tile em{display:block;font-style:normal;font-size:.92em;color:var(--ink-2)}.ac-tile.flat em{color:var(--warn)}'
      + '.ac-fs{display:grid;grid-template-columns:1fr 1fr;gap:.45em .5em}.ac-fs .pg-chk span{display:inline-flex;align-items:center;gap:.4em}.ac-sw{width:.8em;height:.8em;border-radius:3px;background:var(--c);display:inline-block}'
      + '.ac-off{opacity:.35}.ac-none{visibility:hidden}.ac-truth{min-height:5.4em}.ac-g{display:flex;flex-direction:column;gap:.75em}.ac-g[hidden],.ac-m[hidden]{display:none}.ac-lt{position:absolute;right:.5em;top:.45em;display:flex;gap:.3em}.ac-lt button{font:600 12px/1.1 var(--ui);padding:.35em .6em;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--ink);cursor:pointer}.ac-lt button:hover{border-color:var(--iv)}.ac-lt button[hidden]{display:none}'
      + '@media (max-width:760px){.pg-stage.ac-stage .ac-t{grid-template-rows:none;grid-auto-rows:auto}.pg-stage.ac-stage .ac-t .pg-cv{min-height:64vw}.ac-sum,.ac-deep,.ac-next{grid-template-columns:minmax(0,1fr)}.ac-tiles{grid-template-columns:1fr 1fr}.ac-out>:nth-child(n){grid-column:1/-1}.pg-stage.ac-stage .ac-out .pg-cv{min-height:46vw}}';
    document.head.appendChild(s);
  }

  PG.register('activation', function (body, api) {
    const P = api.params, KNOWN = Object.keys(A.SCN_DEF);
    const near = (list, v) => list.reduce((b, q) => (Math.abs(q - v) < Math.abs(b - v) ? q : b), list[0]);
    // link parameters on top of a base (a scenario version, or the defaults) → settings
    const parse = (P, base) => {
      const q = Object.assign({}, base); KNOWN.forEach(k => { if (P[k] != null && P[k] !== '') q[k] = P[k]; });
      const num = (k, a, b, d) => { const v = +q[k]; return M.clamp(isFinite(v) ? +v.toFixed(d) : +base[k], a, b); };
      const f = [...new Set(String(q.f).split(','))].filter(k => FUN[k]).slice(0, 4), ot = A.TASK[q.ot] ? q.ot : 'one', T = A.TASK[ot], n = T.y.length;
      const list = (t, d) => { const v = String(t).split(',').map(Number); return v.length === n && v.every(isFinite) ? v : d.slice(); };
      return {
        mx: TABS.some(t => t[0] === q.mx) ? q.mx : 'curve', f: f.length ? f : ['sigmoid', 'tanh', 'relu'], r: num('r', 2, 8, 1), z: num('z', -8, 8, 2), al: num('al', 0, 0.3, 2), ae: num('ae', 0.2, 2, 1),
        a: FUN[q.a] ? q.a : 'relu', k: Math.round(num('k', 1, 10, 0)), tg: A.TARGET[q.tg] ? q.tg : 'wave', st: ['spread', 'off', 'left'].includes(q.st) ? q.st : 'spread', lr: near(LRS, +q.lr || 0.03), nw: q.nw && A.parseBank(q.nw) ? A.bankText(A.parseBank(q.nw)) : '',
        g: num('g', 0.5, 2.5, 2), L: Math.round(num('L', 5, 50, 0)), ct: +q.ct === 1 ? 1 : 0, ot, of: OUTS[q.of] ? q.of : T.out, T: near(TEMPS, +q.T || 1), s: list(q.s, T.z).map(v => M.clamp(+v.toFixed(1), -5, 5)), y: list(q.y, T.y), ws: Math.max(1, Math.round(+q.ws) || 1)
      };
    };
    const S0 = A.scenario(P.sn), i0 = S0 ? S0.variants.findIndex(v => v.key === P.sv) : -1, v0 = S0 && i0 < 0 && !KNOWN.some(k => P[k] != null) ? 0 : i0;
    const st = Object.assign(parse(P, S0 && v0 >= 0 ? A.scenarioSet(S0, v0) : A.SCN_DEF), { scn: S0 ? S0.key : null, sv: S0 ? v0 : -1 });
    if (st.nw) st.k = A.parseBank(st.nw).N.length;
    st.z = M.clamp(st.z, -st.r, st.r);
    const full = () => ({ mx: st.mx, f: st.f.join(','), z: st.z, r: st.r, al: st.al, ae: st.ae, a: st.a, k: st.k, tg: st.tg, st: st.st, lr: st.lr, nw: st.nw, g: st.g, L: st.L, ct: st.ct, ot: st.ot, of: st.of, T: st.T, s: st.s.join(','), y: st.y.join(','), ws: st.ws });
    const ps = () => ({ al: st.al, ae: st.ae });
    let TR = null, DP = null, NX = null, OU = null, selN = 0, walk = null, sweep = false, kept = [], keptN = 0, cmpT = 0, scBar = null, half = 0, refT = 0, insp = null;

    /* ---------- layout ---------- */
    const L = PG.layout(body); PG.grow(body); L.stage.classList.add('ac-stage');
    const box = Object.fromEntries(TABS.map(t => [t[0], el(L.stage, 'div', 'ac-t ac-' + t[0])]));
    const cv = (t, label, o) => PG.canvas(box[t], Object.assign({ label }, o));
    const cF = cv('curve', 'The chosen functions: output a against the sum z', { drag: true }), cD = cv('curve', 'The slope of each function against z', { drag: true }), tiles = el(box.curve, 'div', 'ac-tiles');
    const cS = cv('sum', 'The target curve, every neuron and their sum', { cls: 'ac-wide', drag: true }), cL = cv('sum', 'Loss per training step'), cN = cv('sum', 'One small picture for every neuron');
    const cH = cv('deep', 'The outputs of every layer', { cls: 'ac-wide' }), cA = cv('deep', 'Size of the signal in every layer, log scale'), cG = cv('deep', 'Size of the gradient in every layer, log scale');
    const cP = cv('next', 'The outputs of the two neurons, one point per example'), cW = cv('next', 'The two weights on their way to the goal'), cE = cv('next', 'Distance to the goal per step', { cls: 'ac-wide' });
    const cZ = cv('out', 'The scores', { drag: true }), cQ = cv('out', 'The outputs'), cR = cv('out', 'The gradient: output minus truth'), cT = cv('out', 'The outputs for every temperature', { drag: true }), cK = cv('out', 'Loss per step of gradient descent on the scores');
    const keepBar = el(cG.wrap, 'div', 'ac-lt'); keepBar.innerHTML = '<button type="button" data-l="keep" title="Keep these lines in the charts, then change a setting">Keep lines</button><button type="button" data-l="clear" hidden>Clear</button>';
    const modeBar = PG.modes(body, TABS, st.mx, v => { stopCompare(); run.stop(); st.mx = v; walk = null; sweep = false; layout(); make(); insp.pin(null); insp.hover(null); changed(); });

    /* ---------- the panel on the left ---------- */
    const gR = PG.ui.group(L.rail, 'Run', { run: true });
    const run = PG.runner(gR, { speeds: [['Slow', 0.12], ['Normal', 0.5], ['Fast', 3]], speed: 1, step, reset, draw: () => draw(true), visible: () => cur1().visible(), toEnd: () => { for (let i = 0; i < 6000 && step(); i++); } });
    const mets = {};
    const met = (t, labels) => { const b = el(gR, 'div', 'ac-m'); mets[t] = Object.assign(PG.ui.metrics(b, labels), { box: b }); };
    const rZ = el(gR, 'div', 'ac-m'); const sZ = PG.ui.slider(rZ, { label: 'Sum z of the neuron', min: -8, max: 8, step: 0.01, value: st.z, fmt: v => F(v, 2), onInput: v => { sweep = false; run.stop(); st.z = M.clamp(+v.toFixed(2), -st.r, st.r); changed(); } });
    met('sum', ['Step', 'Loss', 'Neurons off']); met('deep', ['Signal, last layer', 'Gradient, first layer']); met('next', ['Example', 'Distance to the goal', 'Both weights moved the same way']); met('out', ['Loss', 'Sum of the outputs']);
    const G = Object.fromEntries(TABS.map(t => [t[0], el(L.rail, 'div', 'ac-g')]));
    const FOPT = KEYS.map(k => [k, FUN[k].name + (k === 'silu' ? ' (Swish)' : k === 'lin' ? ' (no activation)' : '')]);
    const acts = [], actSel = (g, keys) => {   // the function of a tab, with its α below (switched off, not hidden, when the function has none)
      const s = PG.ui.select(g, { label: 'Activation function', value: st.a, options: FOPT.filter(o => keys.includes(o[0])), onChange: v => { st.a = v; syncA(); hard(); } });
      const al = alpha(g, () => [st.a], hard); acts.push({ s, al, keys }); return s;
    };
    const alpha = (g, who, then) => {
      const a = PG.ui.slider(g, { label: 'α of leaky ReLU (slope on the left)', min: 0, max: 0.3, step: 0.01, value: st.al, fmt: v => F(v, 2), onInput: v => { st.al = v; then(); } });
      const e = PG.ui.slider(g, { label: 'α of ELU (depth on the left)', min: 0.2, max: 2, step: 0.1, value: st.ae, fmt: v => F(v, 1), onInput: v => { st.ae = v; then(); } });
      return () => { a.set(st.al, true); e.set(st.ae, true); [[a, 'leaky'], [e, 'elu']].forEach(([c, k]) => { const on = who().includes(k); c.el.classList.toggle('ac-off', !on); c.el.inert = !on; }); };
    };
    // curve
    const gF = PG.ui.group(G.curve, 'Functions to compare (up to 4)'), fbox = el(gF, 'div', 'ac-fs');
    const chk = KEYS.map(k => PG.ui.check(fbox, { label: `<i class="ac-sw" style="--c:var(--p-${COLOR[k]})"></i>${FUN[k].name}`, value: st.f.includes(k), onChange: on => { if (on) st.f = st.f.concat(k).slice(-4); else if (st.f.length > 1) st.f = st.f.filter(q => q !== k); syncF(); changed(); } }));
    const gRg = PG.ui.group(G.curve, 'View');
    const sRg = PG.ui.slider(gRg, { label: 'Show z from −r to r, r =', min: 2, max: 8, step: 0.5, value: st.r, fmt: v => F(v, 1), onInput: v => { st.r = v; st.z = M.clamp(st.z, -v, v); sZ.set(st.z, true); changed(); } });
    const alC = alpha(gRg, () => st.f, () => changed());
    PG.ui.note(gRg, 'Drag in the charts to move z. Bars under the lower chart mark the flat parts: slope below 0.05.');
    // sum
    const ALLA = KEYS, gS = PG.ui.group(G.sum, 'Neurons');
    actSel(gS, ALLA);
    const sK = PG.ui.slider(gS, { label: 'Number of neurons', min: 1, max: 10, step: 1, value: st.k, onInput: v => { st.k = v; st.nw = ''; selN = Math.min(selN, v - 1); hard(); } });
    const sTg = PG.ui.select(gS, { label: 'Target curve', value: st.tg, options: Object.entries(A.TARGET).map(([k, t]) => [k, t.name]), onChange: v => { st.tg = v; hard(); } });
    const sLr = PG.ui.slider(gS, { label: 'Learning rate η', min: 0, max: LRS.length - 1, step: 1, value: st.lr, map: k => LRS[k], unmap: v => LRS.indexOf(v), fmt: String, onInput: v => { st.lr = v; hard(); } });
    const sSt = PG.ui.seg(gS, { label: 'Start', value: st.st, options: [['spread', 'Spread out', 'Bends all over the range, random heights'], ['left', 'At −1', 'Every neuron switches on at x = −1'], ['off', 'Off', 'Every sum is below 0 for every x']], onChange: v => { st.st = v; st.nw = ''; hard(); } });
    PG.ui.buttons(gS, [{ label: 'New random start', onClick: () => { st.ws++; st.nw = ''; hard(); } }]);
    const gQ = PG.ui.group(G.sum, 'One neuron by hand');
    const sSel = PG.ui.slider(gQ, { label: 'Neuron', min: 1, max: st.k, step: 1, value: 1, onInput: v => { selN = v - 1; syncN(); draw(); insp.pin({ kind: 'neuron', id: selN }); } });
    const nS = [['w', 'Weight w (steepness and direction)', 4], ['b', 'Bias b (moves the bend)', 8], ['v', 'Output weight v (height)', 4]].map(([k, label, m]) => PG.ui.slider(gQ, { label, min: -m, max: m, step: 0.05, value: 0, fmt: v => F(v, 2), onInput: v => editN({ [k]: v }) }));
    // deep
    const gD = PG.ui.group(G.deep, 'Network'); actSel(gD, KEYS);
    const sG = PG.ui.slider(gD, { label: 'Gain of the starting weights', min: 0.5, max: 2.5, step: 0.01, value: st.g, fmt: v => F(v, 2), onInput: v => { st.g = v; sGp.set(gKey(), true); hard(); } });
    const gKey = () => (st.g === 1 ? '1' : st.g === 1.41 ? '1.41' : st.g === 2 ? '2' : '');
    const sGp = PG.ui.seg(gD, { label: '', value: gKey(), options: [['1', 'Xavier: 1'], ['1.41', 'He: 1.41'], ['2', 'Large: 2']], onChange: v => { st.g = +v; sG.set(st.g, true); hard(); } });
    const sLy = PG.ui.slider(gD, { label: 'Layers', min: 5, max: 50, step: 1, value: st.L, onInput: v => { st.L = v; hard(); } });
    PG.ui.buttons(gD, [{ label: 'New random weights', onClick: () => { st.ws++; hard(); } }]);
    PG.ui.note(gD, `Every layer has ${A.WIDTH} neurons without biases. Each weight is a random number of size gain / √${A.WIDTH}.`);
    // next
    const gX = PG.ui.group(G.next, 'The two neurons before'); actSel(gX, KEYS);
    const sCt = PG.ui.check(gX, { label: 'Subtract the average of the outputs', value: st.ct === 1, onChange: v => { st.ct = v ? 1 : 0; hard(); } });
    PG.ui.buttons(gX, [{ label: 'New examples', onClick: () => { st.ws++; hard(); } }]);
    PG.ui.note(gX, 'The next neuron adds up u₁a₁ + u₂a₂. It starts at (0, 0) and must find the goal (1, −1), one example per step.');
    // out
    const gO = PG.ui.group(G.out, 'Question');
    const sOt = PG.ui.select(gO, { label: 'What should the network say?', value: st.ot, options: Object.entries(A.TASK).map(([k, t]) => [k, t.name]), onChange: v => { const T = A.TASK[v]; Object.assign(st, { ot: v, of: T.out, s: T.z.slice(), y: T.y.slice() }); syncO(); hard(); } });
    const sOf = PG.ui.seg(gO, { label: 'Function of the output layer', value: st.of, options: Object.entries(OUTS), onChange: v => { st.of = v; syncO(); hard(); } });
    const sT = PG.ui.slider(gO, { label: 'Temperature T', min: 0, max: TEMPS.length - 1, step: 1, value: st.T, map: k => TEMPS[k], unmap: v => TEMPS.indexOf(v), fmt: String, onInput: v => { st.T = v; hard(); } });
    const gOz = PG.ui.group(G.out, 'Scores and truth');
    const zS = [0, 1, 2].map(i => PG.ui.slider(gOz, { label: 'Score', min: -5, max: 5, step: 0.1, value: 0, fmt: v => F(v, 1), onInput: v => { st.s = st.s.slice(); st.s[i] = v; hard(); } }));
    const truth = el(gOz, 'div', 'ac-truth');

    function syncF() { KEYS.forEach((k, i) => chk[i].set(st.f.includes(k), true)); alC(); colors(); }
    function syncA() { acts.forEach(a => { a.s.set(st.a, true); a.al(); }); }
    function syncN() {
      if (!TR) return; selN = M.clamp(selN, 0, TR.B.N.length - 1); sSel.input.max = TR.B.N.length; sSel.set(selN + 1, true); sSel.el.classList.toggle('ac-off', TR.B.N.length < 2); sSel.el.inert = TR.B.N.length < 2;
      const q = TR.B.N[selN]; ['w', 'b', 'v'].forEach((k, i) => { if (document.activeElement !== nS[i].input) nS[i].set(q[k], true); });
    }
    function syncO() {
      const T = A.TASK[st.ot], n = T.y.length; sOt.set(st.ot, true); sOf.set(st.of, true); sT.set(st.T, true); sT.el.classList.toggle('ac-off', st.of === 'lin'); sT.el.inert = st.of === 'lin';
      zS.forEach((s, i) => { s.el.classList.toggle('ac-none', i >= n); s.el.inert = i >= n; if (i < n) { s.el.querySelector('label').textContent = `Score z${n > 1 ? '₁₂₃'[i] : ''} (${T.labels[i]})`; s.set(st.s[i], true); } });
      truth.innerHTML = ''; const set = y => { st.y = y; hard(); };
      if (st.ot === 'num') PG.ui.slider(truth, { label: 'True price y', min: 0, max: 5, step: 0.1, value: st.y[0], fmt: v => F(v, 1), onInput: v => set([v]) });
      else if (st.ot === 'yes') PG.ui.seg(truth, { label: 'Truth', value: String(st.y[0]), options: [['1', 'Spam'], ['0', 'Not spam']], onChange: v => set([+v]) });
      else if (st.ot === 'one') PG.ui.seg(truth, { label: 'Truth', value: String(st.y.indexOf(1)), options: T.labels.map((l, i) => [String(i), l]), onChange: v => set([0, 1, 2].map(i => +(i === +v))) });
      else { el(truth, 'div', 'ctl', '<div class="r"><span>Truth: the tags that fit</span></div>'); T.labels.forEach((l, i) => PG.ui.check(truth, { label: l, value: st.y[i] === 1, onChange: v => set(st.y.map((q, j) => (j === i ? +v : q))) })); }
    }
    function syncAll() { syncF(); syncA(); sRg.set(st.r, true); sZ.set(st.z, true); sK.set(st.k, true); sTg.set(st.tg, true); sLr.set(st.lr, true); sSt.set(st.st, true); sG.set(st.g, true); sGp.set(gKey(), true); sLy.set(st.L, true); sCt.set(st.ct === 1, true); syncO(); }
    function layout() {
      TABS.forEach(([k]) => { box[k].hidden = G[k].hidden = st.mx !== k; if (mets[k]) mets[k].box.hidden = st.mx !== k; }); rZ.hidden = st.mx !== 'curve'; modeBar.set(st.mx);
    }
    const cur1 = () => ({ curve: cF, sum: cS, deep: cH, next: cP, out: cZ }[st.mx]);

    /* ---------- colors ---------- */
    let FC = {};
    function colors() { FC = {}; const used = new Set(); st.f.forEach(k => { let c = COLOR[k]; if (used.has(c)) c = PAL.find(q => !used.has(q) && !st.f.some(o => COLOR[o] === q)) || 'slate'; used.add(c); FC[k] = c; }); chk.forEach((c, i) => c.el.querySelector('.ac-sw').style.setProperty('--c', `var(--p-${FC[KEYS[i]] || COLOR[KEYS[i]]})`)); }

    /* ---------- scenarios ---------- */
    const curS = () => A.scenario(st.scn), short = v => v.name.replace(/^(Fix|Dead|Cold|Hot): /, '').replace(/ \((Xavier|He|Swish)\)$/, ' $1');
    const memo = new Map(), deepOf = o => { const k = [o.a, o.al, o.ae, o.g, o.L, o.ws].join('|'); if (!memo.has(k)) { if (memo.size > 24) memo.clear(); memo.set(k, A.deepFrom(o)); } return memo.get(k); };
    const verSet = i => Object.assign({}, A.scenarioSet(curS(), i), { ws: st.ws });
    scBar = PG.scenarios(body, {
      list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: applyScen, leave: () => { stopCompare(); st.scn = null; st.sv = -1; kept = kept.filter(k => k.id[0] === 'k'); run.stop(); changed(); },
      compare: s => (s.E ? `Run every version for ${s.E} steps and draw the results together` : ''), onCompare: compareAll,
      free: ['Every setting is yours. Pick a tab, choose a function and press Play. Or pick a scenario: it sets up one idea with two to four versions to compare.', 'Changing a setting never breaks anything: click the scenario again to get it back.'],
      changed: 'You changed a setting. Press Play and compare, or click a version to go back to it.'
    });
    function stopCompare() { clearTimeout(cmpT); cmpT = 0; scBar.busy(''); }
    function applyScen(key, vi) {
      const s = A.scenario(key); if (!s) return; run.stop(); stopCompare();
      const same = st.scn === key, ws = st.ws; if (same) keepCurrent(); else kept = [];
      Object.assign(st, parse({}, A.scenarioSet(s, vi)), { scn: key, sv: vi }); if (same) st.ws = ws;
      walk = null; sweep = false; selN = 0; layout(); make(); restore(); syncAll(); insp.pin(null); changed();
    }
    // a version that was run before comes back with its result, the one its card shows
    function restore() {
      const q = kept.find(k => k.id === 'v' + st.sv && k.ws === st.ws); if (!q) return;
      if (st.mx === 'sum' && q.T && q.T.k) { TR = q.T; syncN(); }
      if (st.mx === 'next' && q.nx) NX = { N: q.nx.N, k: q.upto };
    }
    const keepV = (i, d) => { kept = kept.filter(k => k.id !== 'v' + i).concat([Object.assign({ id: 'v' + i, name: short(curS().variants[i]), color: PG.SCN_COL[i], ws: st.ws }, d)]); };
    function keepCurrent() { if (!curS() || st.sv < 0) return; if (st.mx === 'sum' && TR && TR.k) keepV(st.sv, { T: TR, hist: TR.hist.slice(), L: TR.L }); if (st.mx === 'next' && NX && NX.k) keepV(st.sv, { nx: NX, upto: NX.k }); }
    function match(o) {
      const s = curS(); if (!s) return; const data = st.mx === 'sum' ? ['mx', 'tg'] : ['mx'];
      const m = PG.matchScenario(s, o, { set: A.scenarioSet, data, keys: KNOWN.filter(k => k !== 'ws' && k !== 'z'), cur: st.sv });
      if (m == null) { st.scn = null; st.sv = -1; kept = kept.filter(k => k.id[0] === 'k'); stopCompare(); } else st.sv = m;
    }
    function results() {
      const s = curS(); if (!s) return;
      scBar.results(i => {
        const o = verSet(i), k = kept.find(q => q.id === 'v' + i), live = st.sv === i;
        if (s.set.mx === 'sum') { const v = live && TR && TR.k ? TR.L : k ? k.L : null; return v == null ? 'not run yet' : `loss ${sz(v)}`; }
        if (s.set.mx === 'next') { const h = live && NX && NX.k ? NX.k >= NX.N.hit && NX.N.hit > 0 ? NX.N.hit : -1 : k ? (k.upto >= k.nx.N.hit ? k.nx.N.hit : -1) : null; return h == null ? 'not run yet' : h > 0 ? `goal in ${h} steps` : 'on the way'; }
        if (s.set.mx === 'deep') return `gradient ${sz(deepOf(o).grad[0])}`;
        if (s.set.mx === 'out') { const q = A.outF(o.of, o.s.split(',').map(Number), +o.T); return q.map(v => F(v, 2)).join(' '); }
        const f = o.f.split(',').pop(); return `slope ${sz(A.fun(f, { al: +o.al, ae: +o.ae }).df(st.z))}`;
      });
    }
    function compareAll() {
      const s = curS(); if (!s || !s.E || cmpT) return; run.stop(); if (st.sv < 0) applyScen(s.key, 0); kept = []; rebuild(); scBar.busy('Running…');
      let i = 0, T = null, left = s.E;
      const go = () => {
        if (st.mx === 'next') { s.variants.forEach((_, j) => keepV(j, { nx: { N: A.nextFrom(verSet(j), NMAX), k: s.E }, upto: s.E })); NX.k = s.E; stopCompare(); draw(); return; }
        if (!T) { T = A.trainerFrom(verSet(i)); left = s.E; }
        const t0 = performance.now(); while (left > 0 && performance.now() - t0 < 24) { T.step(); left--; }
        if (!left) { keepV(i, { T, hist: T.hist.slice(), L: T.L }); if (i === st.sv) { TR = T; syncN(); } T = null; i++; draw(); }
        if (i < s.variants.length) cmpT = setTimeout(go, 0); else { stopCompare(); draw(); }
      };
      cmpT = setTimeout(go, 30);
    }
    keepBar.addEventListener('click', e => {
      const b = e.target.closest('[data-l]'); if (!b) return;
      if (b.dataset.l === 'clear') kept = kept.filter(k => k.id[0] !== 'k');
      else { keptN++; kept = kept.filter(k => k.id[0] === 'v').concat(kept.filter(k => k.id[0] === 'k').slice(-3), [{ id: 'k' + keptN, name: `${FUN[st.a].name}, gain ${st.g}`, color: PAL[(keptN + 2) % 7], dp: DP }]); }
      draw();
    });

    /* ---------- state changes ---------- */
    function save() {
      const o = full(); match(o); const s = curS(), out = {}; if (s) { out.sn = s.key; if (st.sv >= 0) out.sv = s.variants[st.sv].key; }
      const base = s && st.sv >= 0 ? A.scenarioSet(s, st.sv) : A.SCN_DEF; KNOWN.forEach(k => { if (String(o[k]) !== String(base[k])) out[k] = o[k]; });
      scBar.paint(); api.save(out);
    }
    function changed() { save(); draw(); }
    function hard() { run.stop(); stopCompare(); walk = null; if (st.mx === 'sum' || st.mx === 'next') kept = kept.filter(k => k.id[0] === 'k'); rebuild(); }   // a new model: start again
    function make() {
      const o = full();
      if (st.mx === 'sum') { TR = A.trainerFrom(o); syncN(); }
      if (st.mx === 'deep') DP = deepOf(o);
      if (st.mx === 'next') NX = { N: A.nextFrom(o, NMAX), k: 0 };
      if (st.mx === 'out') { OU = { z: st.s.slice(), k: 0, hist: [] }; OU.hist.push(outNow().L); }
    }
    const rebuild = () => { make(); changed(); };
    const outNow = () => A.outLoss(st.of, OU.z, st.y, st.of === 'lin' ? 1 : st.T);
    // one neuron set by hand: the others stay where they are now, and training starts again from here
    function editN(ch) {
      run.stop(); stopCompare(); const B = A.unflat(A.flatten(TR.B)); Object.assign(B.N[selN], ch); st.nw = A.bankText(B); TR = A.trainerFrom(full());
      if (ch.b == null || ch.x) nS[1].set(TR.B.N[selN].b, true); kept = kept.filter(k => k.id[0] === 'k'); if (!insp.pinned || insp.pinned.kind !== 'neuron') insp.pin({ kind: 'neuron', id: selN }); changed();
    }

    /* ---------- one step of the Run row, for the tab that is open ---------- */
    function step() {
      const play = run.playing(), s = curS();
      if (st.mx === 'curve') {
        if (!play) st.z = st.z >= st.r ? -st.r : +Math.min(st.r, st.z + 0.25).toFixed(2);
        else { if (!sweep) { sweep = true; st.z = -st.r; } else st.z = Math.min(st.r, st.z + st.r / 120); st.z = +st.z.toFixed(2); }
        sZ.set(st.z, true); if (st.z >= st.r) { sweep = false; return false; } return true;
      }
      if (st.mx === 'sum') { for (let i = 0; i < (play ? 4 : 1); i++) { TR.step(); if (s && s.E === TR.k) return false; } return TR.k < 5000; }
      if (st.mx === 'deep') { if (play && (half ^= 1)) return true; const n = 2 * st.L + 1; walk = walk == null ? 0 : walk + 1; if (walk > n) { walk = null; return false; } return true; }
      if (st.mx === 'next') { if (NX.k >= NMAX) NX.k = 0; NX.k++; return !(s && NX.k === s.E) && NX.k < NMAX; }
      const g = outNow().g; OU.z = OU.z.map((v, i) => v - 0.3 * g[i]); OU.k++; OU.hist.push(outNow().L); return OU.k < 200;
    }
    function reset() {
      sweep = false; walk = null;
      if (st.mx === 'curve') { st.z = curS() ? +A.scenarioSet(curS(), Math.max(0, st.sv)).z : A.SCN_DEF.z; sZ.set(st.z, true); save(); }
      else if (st.mx === 'sum') { TR.reset(); syncN(); } else if (st.mx === 'next') NX.k = 0; else if (st.mx === 'out') rebuild();
    }

    /* ---------- drawing ---------- */
    const begin = c => { const f = c.fit(), C = PG.col(); f.ctx.fillStyle = C.surface; f.ctx.fillRect(0, 0, f.w, f.h); return [f, f.ctx, C]; };
    // a plot area with grid, ticks and names. b: pixel box, X and Y: data → pixels
    function axes(ctx, C, b, o) {
      ctx.lineWidth = 1;
      o.yt.forEach(v => { ctx.strokeStyle = PG.rgba(C.line, o.y0 === v ? 1 : 0.8); ctx.beginPath(); ctx.moveTo(b.x0, o.Y(v)); ctx.lineTo(b.x1, o.Y(v)); ctx.stroke(); PG.text(ctx, o.yf ? o.yf(v) : minus(v), b.x0 - 6, o.Y(v), { C, size: 11, align: 'right', color: C.ink2, mono: !o.yf }); });
      o.xt.forEach(v => { if (o.xg !== false) { ctx.strokeStyle = PG.rgba(C.line, 0.8); ctx.beginPath(); ctx.moveTo(o.X(v), b.y0); ctx.lineTo(o.X(v), b.y1); ctx.stroke(); } PG.text(ctx, o.xf ? o.xf(v) : minus(v), o.X(v), b.y1 + 12, { C, size: 11, align: 'center', color: C.ink2, mono: true, inside: true }); });
      ctx.strokeStyle = C.ink2; ctx.beginPath(); if (o.zero) { if (o.Y(0) <= b.y1 && o.Y(0) >= b.y0) { ctx.moveTo(b.x0, o.Y(0)); ctx.lineTo(b.x1, o.Y(0)); } if (o.X(0) >= b.x0) { ctx.moveTo(o.X(0), b.y0); ctx.lineTo(o.X(0), b.y1); } } else { ctx.moveTo(b.x0, b.y0); ctx.lineTo(b.x0, b.y1); ctx.lineTo(b.x1, b.y1); } ctx.stroke();
      if (o.xl) PG.text(ctx, o.xl, b.x1, b.y1 + 25, { C, size: 11.5, bold: true, align: 'right', color: C.ink2 });
    }
    const poly = (ctx, pts, col, lw, dash) => { ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]))); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]); };
    const dot = (ctx, C, x, y, r, col) => { ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = C.surface; ctx.stroke(); };
    const clip = (ctx, b, f) => { ctx.save(); ctx.beginPath(); ctx.rect(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0); ctx.clip(); f(); ctx.restore(); };
    const title = (ctx, C, s, o) => PG.text(ctx, s, 10, 15, Object.assign({ C, size: 12.5, bold: true }, o));
    // names at line ends, moved apart where they would overlap
    const tags = (ctx, C, list, b, right) => { list.sort((p, q) => p.y - q.y); list.forEach((t, i) => { t.y = Math.max(t.y, i ? list[i - 1].y + 15 : b.y0 + 8); }); for (let i = list.length - 1, lim = b.y1 - 8; i >= 0; i--, lim -= 15) list[i].y = Math.min(list[i].y, lim); list.forEach(t => PG.text(ctx, t.s, t.x, t.y, { C, size: 12, bold: true, halo: true, color: t.c, align: right ? 'right' : 'left' })); };

    let vF = null;
    function drawCurve() {
      const p = ps(), fs = st.f.map(k => ({ k, F: A.fun(k, p), jump: JUMP[k] })), r = st.r, bounded = st.f.some(k => ['sigmoid', 'tanh', 'step'].includes(k));
      const half2 = (g, y, X, Y, jump) => { const e = 1e-9, a = [], b = []; for (let i = 0; i <= 160; i++) { const z = -r + (r - e) * i / 160; a.push([X(z), Y(g(z))]); b.push([X(-z), Y(g(-z))]); } b.reverse(); return jump ? [a, b] : [a.concat(b)]; };
      const paint = (c, g, name, o) => {
        const [f, ctx, C] = begin(c), b = { x0: 42, x1: f.w - 16, y0: 32, y1: f.h - (o.strip ? 30 + 7 * fs.length : 22) }, X = z => b.x0 + (b.x1 - b.x0) * (z + r) / (2 * r);
        let lo = 0, hi = o.hi; fs.forEach(q => { for (let i = 0; i <= 80; i++) { const v = q.F[g](-r + 2 * r * i / 80); if (v < lo) lo = v; if (v > hi) hi = v; } });
        let cut = false; if (!o.strip && bounded && hi > 3) { hi = 2.4; cut = true; } if (!o.strip && bounded && lo < -3) { lo = -2.4; cut = true; }
        const pad = 0.07 * (hi - lo); lo -= pad; hi += pad; const Y = v => b.y1 - (b.y1 - b.y0) * (v - lo) / (hi - lo);
        axes(ctx, C, b, { X, Y, zero: true, xt: ticks(-r, r, f.w < 420 ? 4 : 8), yt: ticks(lo, hi, f.h > 220 ? 6 : 3) });
        clip(ctx, b, () => {
          fs.forEach(q => { const col = C[FC[q.k]], seg = half2(q.F[g], 0, X, Y, q.k === 'step' || (o.strip && q.jump)); if (seg.length > 1) poly(ctx, [seg[0][160], seg[1][0]], col, 1.4, [3, 4]); seg.forEach(s => poly(ctx, s, col, 3.2)); });
          poly(ctx, [[X(st.z), b.y0], [X(st.z), b.y1]], C.ink, 1.4, [5, 4]);
          if (!o.strip) fs.forEach(q => { const m = q.F.df(st.z), a = q.F.f(st.z), w = 0.13 * r; poly(ctx, [[X(st.z - w), Y(a - m * w)], [X(st.z + w), Y(a + m * w)]], C.ink, 2); });
        });
        fs.forEach(q => { const v = q.F[g](st.z), col = C[FC[q.k]], x = X(st.z); if (v > hi || v < lo) { const y = v > hi ? b.y0 + 9 : b.y1 - 9, right = x < b.x1 - 110; PG.text(ctx, `${v > hi ? '▲' : '▼'}\uFE0E ${FUN[q.k].name} ${F(v, 2)}`, x + (right ? 8 : -8), y, { C, size: 12, bold: true, halo: true, color: col, align: right ? 'left' : 'right' }); } else dot(ctx, C, x, Y(v), 6.5, col); });
        if (o.strip) fs.forEach((q, i) => { const y = b.y1 + 22 + 7 * i, col = C[FC[q.k]]; A.flat(q.k, -r, r, p).forEach(([u, v]) => { ctx.fillStyle = col; ctx.beginPath(); ctx.roundRect(X(u), y, Math.max(2, X(v) - X(u)), 5, 2.5); ctx.fill(); }); });
        title(ctx, C, name); PG.text(ctx, `z = ${F(st.z, 2)}`, f.w - 12, 15, { C, size: 12.5, bold: true, align: 'right', mono: true });
        if (cut && f.w > 420) PG.text(ctx, 'ReLU and its relatives go on beyond the chart', (b.x0 + b.x1) / 2 + 20, 15, { C, size: 11, align: 'center', color: C.ink2 });
        return { X, b, iz: x => M.clamp(+(-r + 2 * r * (x - b.x0) / (b.x1 - b.x0)).toFixed(2), -r, r), Y };
      };
      vF = paint(cF, 'f', 'Output a = f(z)', { hi: 1 }); paint(cD, 'df', cD.el.clientWidth < 420 ? 'Slope f′(z)' : 'Slope f′(z): how much of the gradient passes', { hi: 1, strip: true });
      tiles.innerHTML = fs.map(q => { const m = q.F.df(st.z), fl = Math.abs(m) < A.FLAT; return `<button type="button" class="ac-tile${fl ? ' flat' : ''}" data-k="${q.k}" style="--c:var(--p-${FC[q.k]})"><b>${FUN[q.k].name}</b><span>output <i>${F(q.F.f(st.z), 2)}</i></span><span>slope <i>${sz(m)}</i></span><em>${m === 0 ? 'no gradient' : fl ? 'flat: hardly learns' : m > 0.9 ? 'gradient passes' : 'gradient shrinks'}</em></button>`; }).join('');
    }

    let vS = null, cells = [];
    const NC = (C, k) => C[PAL[k % 8]];
    function drawSum() {
      const T = TR, tg = A.TARGET[T.o.target].f, [f, ctx, C] = begin(cS), b = { x0: 42, x1: f.w - 14, y0: 52, y1: f.h - 32 }, X = x => b.x0 + (b.x1 - b.x0) * (x + A.XR) / (2 * A.XR);
      const lo = Math.min(...T.Y) - 0.7, hi = Math.max(...T.Y) + 0.7, Y = v => b.y1 - (b.y1 - b.y0) * (v - lo) / (hi - lo), xs = Array.from({ length: 241 }, (_, i) => -A.XR + 2 * A.XR * i / 240), off = T.B.N.map((_, k) => T.off(k));
      axes(ctx, C, b, { X, Y, zero: true, xt: ticks(-3, 3, 6), yt: ticks(lo, hi, 5), xl: 'input x' });
      clip(ctx, b, () => {
        T.B.N.forEach((q, k) => { const on = k === selN; poly(ctx, xs.map(x => [X(x), Y(q.v * T.F.f(q.w * x + q.b))]), off[k] ? C.slate : on ? NC(C, k) : PG.rgba(NC(C, k), 0.6), on ? 3 : 1.7, off[k] ? [2, 5] : null); });
        poly(ctx, xs.map(x => [X(x), Y(tg(x))]), C.ink2, 2.4, [7, 5]);
        poly(ctx, xs.map(x => [X(x), Y(A.bankAt(T.B, T.F, x))]), C.maroon, 4.2);
      });
      vS = { X, Y, b, ix: x => -A.XR + 2 * A.XR * (x - b.x0) / (b.x1 - b.x0), marks: [] };
      T.corners().forEach((x, k) => { if (!(Math.abs(x) <= A.XR)) return; const px = X(x), y = b.y1 - 1; ctx.beginPath(); ctx.moveTo(px, y - 13); ctx.lineTo(px - 7, y); ctx.lineTo(px + 7, y); ctx.closePath(); ctx.fillStyle = NC(C, k); ctx.fill(); ctx.strokeStyle = k === selN ? C.ink : C.surface; ctx.lineWidth = 1.6; ctx.stroke(); vS.marks.push([px, y - 6, k]); });
      title(ctx, C, `${T.B.N.length} ${FUN[T.o.act].name} neuron${T.B.N.length > 1 ? 's' : ''} added up`);
      const roomW = f.w - 36 - ctx.measureText(`${T.B.N.length} ${FUN[T.o.act].name} neuron${T.B.N.length > 1 ? 's' : ''} added up`).width;   // what the title leaves for the warning on its right
      let x = 10; [[C.ink2, 'target', [6, 4], 2.4], [C.maroon, f.w < 380 ? 'sum' : 'sum of the neurons', null, 4], [NC(C, selN), `neuron ${selN + 1}`, null, 3]].forEach(([c, s, d, w]) => { poly(ctx, [[x, 36], [x + 22, 36]], c, w, d); PG.text(ctx, s, x + 28, 36.5, { C, size: 12, bold: true }); x += 28 + ctx.measureText(s).width + 16; });
      if (f.w > 560) PG.text(ctx, '▲\uFE0E where z = 0: drag it', f.w - 12, 36.5, { C, size: 11.5, align: 'right', color: C.ink2 });
      const nOff = off.filter(Boolean).length; if (nOff && !(T.o.act === 'step')) PG.text(ctx, nOff === 1 && T.B.N.length === 1 ? ['The neuron is off: no gradient', 'Off: no gradient'] : `${nOff} neuron${nOff > 1 ? 's are' : ' is'} off`, f.w - 12, 15, { C, size: 12.5, bold: true, align: 'right', color: C.warn, max: roomW });
      if (T.o.act === 'step') PG.text(ctx, ['Slope 0 everywhere: w and b cannot learn', 'Slope 0: w, b cannot learn', 'Slope 0: cannot learn', 'Slope 0'], f.w - 12, 15, { C, size: 12.5, bold: true, align: 'right', color: C.warn, max: roomW });
      mets.sum.set(String(T.k), sz(T.L), `${nOff} of ${T.B.N.length}`);
      drawSumLoss(); drawNeurons(off);
    }
    function drawSumLoss() {
      const [f, ctx, C] = begin(cL), b = { x0: 46, x1: f.w - 12, y0: 30, y1: f.h - 32 }, gs = kept.filter(k => k.hist && !(TR.k && k.id === 'v' + st.sv)), best = A.bestLine(TR.o.target).L;
      const all = gs.map(g => g.hist).concat([TR.hist]), n = Math.max(20, ...all.map(h => h.length - 1)), vals = all.flat().filter(v => v > 0);
      let hi = Math.ceil(Math.log10(Math.max(...vals) * 1.02)), lo = Math.max(-7, Math.floor(Math.log10(Math.min(...vals)))); if (hi - lo < 2) lo = hi - 2;
      const X = k => b.x0 + (b.x1 - b.x0) * k / n, Y = v => b.y1 - (b.y1 - b.y0) * M.clamp((Math.log10(Math.max(1e-12, v)) - lo) / (hi - lo), 0, 1), dec = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).filter((_, i) => i % Math.ceil((hi - lo) / 5) === 0);
      axes(ctx, C, b, { X, Y, xg: false, xt: ticks(0, n, f.w < 300 ? 3 : 5), yt: dec.map(e => 10 ** e), yf: v => { const e = Math.round(Math.log10(v)); return e >= -3 && e <= 2 ? String(+v.toPrecision(1)) : '10' + sup(e); }, xl: 'steps' });
      if (best > 0.01 && f.h > 130) { poly(ctx, [[b.x0, Y(best)], [b.x1, Y(best)]], C.slate, 1.5, [4, 4]); PG.text(ctx, `best straight line: ${F(best, 2)}`, (b.x0 + b.x1) / 2, Y(best) + 10, { C, size: 11, color: C.ink2, halo: true, align: 'center' }); }
      gs.forEach(g => poly(ctx, g.hist.map((v, k) => [X(k), Y(v)]), C[g.color], 2.2));
      if (TR.k) poly(ctx, TR.hist.map((v, k) => [X(k), Y(v)]), C.maroon, 3); else if (!gs.length) PG.text(ctx, ['Press Play: the loss appears here', 'Press Play'], (b.x0 + b.x1) / 2, best > 0.01 && Y(best) > b.y1 - 46 ? (b.y0 + b.y1) / 2 : b.y1 - 18, { max: b.x1 - b.x0 - 8, C, size: 12.5, align: 'center', color: C.ink2 });
      tags(ctx, C, gs.map(g => ({ s: g.name, x: b.x1 - 3, y: Y(g.L) - 10, c: C[g.color] })), b, true);
      title(ctx, C, 'Loss (mean squared error)');
    }
    function drawNeurons(off) {
      const [f, ctx, C] = begin(cN), n = TR.B.N.length, cols = n > 5 ? 5 : Math.max(n, 2), rows = n > 5 ? 2 : 1, x0 = 8, y0 = 28, gw = (f.w - 16) / cols, gh = Math.min(120, (f.h - y0 - 8) / rows); title(ctx, C, 'Each neuron: v · f(w x + b)'); cells = [];
      const S = Math.max(1, ...TR.B.N.map((q, k) => Math.max(...TR.X.map(x => Math.abs(q.v * TR.F.f(q.w * x + q.b))))));
      TR.B.N.forEach((q, k) => {
        const x = x0 + (k % cols) * gw + 2, y = y0 + Math.floor(k / cols) * gh + 2, w = gw - 5, h = gh - 5, col = off[k] ? C.slate : NC(C, k), mid = y + 16 + (h - 20) / 2; cells.push([x, y, w, h, k]);
        ctx.beginPath(); ctx.roundRect(x, y, w, h, 7); ctx.fillStyle = PG.mix(C.surface, col, 0.1); ctx.fill(); ctx.strokeStyle = k === selN ? C.ink : PG.rgba(col, 0.5); ctx.lineWidth = k === selN ? 2 : 1; ctx.stroke();
        poly(ctx, [[x + 5, mid], [x + w - 5, mid]], C.line, 1); poly(ctx, Array.from({ length: 41 }, (_, i) => { const u = -A.XR + 2 * A.XR * i / 40; return [x + 5 + (w - 10) * i / 40, mid - M.clamp(q.v * TR.F.f(q.w * u + q.b) / S, -1, 1) * (h - 24) / 2]; }), col, 2.2);
        PG.text(ctx, String(k + 1), x + 6, y + 10, { C, size: 11.5, bold: true, color: col }); if (off[k] && w > 44) PG.text(ctx, 'off', x + w - 5, y + 10, { C, size: 11, bold: true, align: 'right', color: C.warn });
      });
    }

    // which layers are lit while Play walks forward and back: [signal known up to, gradient known from, layer now]
    const lit = () => { const n = st.L; return walk == null ? [n, 0, null] : walk <= n ? [walk, n + 1, walk] : [n, 2 * n + 1 - walk, 2 * n + 1 - walk]; };
    let vD = {};
    function drawDeep() {
      const D = DP, n = st.L, [fw, bk, now] = lit(), [f, ctx, C] = begin(cH), b = { x0: 42, x1: f.w - 12, y0: 30, y1: f.h - 30 }, X = l => b.x0 + (b.x1 - b.x0) * (l + 0.5) / (n + 1), R = 3, Y = v => (b.y0 + b.y1) / 2 - (b.y1 - b.y0) / 2 * v / R, col = C[COLOR[st.a]];
      const lt = ticks(0, n, f.w < 420 ? 5 : 10).filter(v => v % 1 === 0);
      axes(ctx, C, b, { X, Y, xg: false, xt: lt, yt: [-3, -2, -1, 0, 1, 2, 3], xl: 'layer (0 = input)' }); poly(ctx, [[b.x0, Y(0)], [b.x1, Y(0)]], C.ink2, 1);
      const hw = Math.min(16, (b.x1 - b.x0) / (n + 1) * 0.46), nb = 48;
      for (let l = 0; l <= Math.min(fw, n); l++) {
        const h = new Array(nb).fill(0); let out = 0; for (const v of D.a[l]) { if (Math.abs(v) >= R) { out++; continue; } h[Math.floor((v + R) / (2 * R) * nb)]++; }
        const m = Math.sqrt(Math.max(...h, 1)), c = l ? col : C.slate, dy = (b.y1 - b.y0) / nb; ctx.fillStyle = l === now ? C.maroon : PG.rgba(c, 0.85);
        h.forEach((k, i) => { if (k) { const w = Math.max(1, hw * Math.sqrt(k) / m); ctx.fillRect(X(l) - w, b.y1 - (i + 1) * dy, 2 * w, dy + 0.4); } });
        if (out / D.a[l].length > 0.2) { ctx.fillStyle = C.warn; ctx.beginPath(); ctx.moveTo(X(l), b.y0 - 1); ctx.lineTo(X(l) - 4.5, b.y0 + 7); ctx.lineTo(X(l) + 4.5, b.y0 + 7); ctx.fill(); }
      }
      title(ctx, C, f.w < 480 ? 'Outputs of every layer' : 'Outputs of every layer: the wider the bar, the more neurons have this value');
      vD.h = { X, b };
      const lines = kept.filter(k => k.dp).map(k => ({ D: k.dp, name: k.name, c: C[k.color] })).concat(curS() && curS().set.mx === 'deep' ? curS().variants.map((v, i) => ({ D: deepOf(verSet(i)), name: short(v), c: C[PG.SCN_COL[i]], i })).filter(q => q.i !== st.sv) : []);
      [[cA, 'sig', 'Signal size'], [cG, 'grad', 'Gradient size']].forEach(([c, key, name]) => {
        const [f, ctx, C] = begin(c), b = { x0: 48, x1: f.w - 12, y0: 34, y1: f.h - 32 }, me = curS() && st.sv >= 0 ? C[PG.SCN_COL[st.sv]] : C.maroon, X = l => b.x0 + (b.x1 - b.x0) * l / Math.max(n, ...lines.map(q => q.D.o.L));
        const v = lines.flatMap(q => q.D[key]).concat(D[key]).filter(u => u > 0).map(Math.log10); let hi = Math.max(1, Math.ceil(Math.max(...v))), lo = Math.max(hi - 26, Math.min(-1, Math.floor(Math.min(...v)))); const st2 = Math.max(1, Math.ceil((hi - lo) / 7)), Y = u => b.y1 - (b.y1 - b.y0) * M.clamp(((u > 0 ? Math.log10(u) : -99) - lo) / (hi - lo), 0, 1), yt = []; for (let e = 0; e >= lo; e -= st2) yt.push(10 ** e); for (let e = st2; e <= hi; e += st2) yt.push(10 ** e);
        axes(ctx, C, b, { X, Y, xg: false, xt: ticks(0, Math.max(n, ...lines.map(q => q.D.o.L)), 5), yt, yf: u => { const e = Math.round(Math.log10(u)); return e === 0 ? '1' : '10' + sup(e); }, xl: 'layer' });
        lines.forEach(q => poly(ctx, q.D[key].map((u, l) => [X(l), Y(u)]), PG.rgba(q.c, 0.75), 2));
        const pts = D[key].map((u, l) => [X(l), Y(u), l]).filter(q => (key === 'sig' ? q[2] <= fw : q[2] >= bk)); poly(ctx, pts, me, 3.4); pts.forEach(q => { if (n <= 30) { ctx.beginPath(); ctx.arc(q[0], q[1], 2.6, 0, 7); ctx.fillStyle = me; ctx.fill(); } });
        if (now != null && (key === 'sig' ? walk <= n : walk > n)) dot(ctx, C, X(now), Y(D[key][now]), 7, me);
        if (lines.length) { const T = lines.concat([{ D, name: curS() && st.sv >= 0 ? short(curS().variants[st.sv]) : 'now', c: me }]).map(q => { const l = key === 'sig' ? q.D.o.L : 0; return { s: q.name, x: key === 'sig' ? b.x1 - 4 : b.x0 + 8, y: Y(q.D[key][l]) - 11, c: q.c }; }); tags(ctx, C, T, b, key === 'sig'); }
        title(ctx, C, name); if (key === 'sig' && f.w > 260) PG.text(ctx, 'forward →', f.w - 12, 15, { C, size: 11.5, bold: true, align: 'right', color: C.ink2 }); if (key === 'grad' && f.w > 330) { ctx.font = `700 12.5px ${C.font}`; PG.text(ctx, '← backward', 104, 15, { C, size: 11.5, bold: true, color: C.ink2 }); }
        vD[key] = { X, b };
      });
      keepBar.querySelector('[data-l="clear"]').hidden = !kept.some(k => k.id[0] === 'k');
      mets.deep.set(fw >= n ? sz(D.sig[n]) : '…', bk <= 0 ? sz(D.grad[0]) : '…');
    }

    let vN = {};
    const star = (ctx, C, x, y, r) => { ctx.beginPath(); for (let i = 0; i < 10; i++) { const t = -Math.PI / 2 + i * Math.PI / 5, q = i % 2 ? r * 0.45 : r; ctx.lineTo(x + q * Math.cos(t), y + q * Math.sin(t)); } ctx.closePath(); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.stroke(); };
    function drawNext() {
      { const C = PG.col(), o = C[COLOR[st.a]], m = C[curS() && st.sv >= 0 ? PG.SCN_COL[st.sv] : 'maroon'];
        PG.key(cP).set([{ s: 0, r: 4, fill: PG.rgba(o, 0.9), t: 'example used' }, { s: 0, r: 4, fill: PG.rgba(o, 0.35), t: 'still to come' }, { s: 0, r: 5.6, fill: C.ink, stroke: C.surface, t: 'this one' }]);
        PG.key(cW).set([{ s: 0, r: 5.6, fill: m, stroke: C.surface, t: 'weights now' }, { s: 0, r: 2.8, fill: m, t: 'after each example' }, { s: 'l', stroke: C.ink2, lw: 1, t: 'same loss' }]); }
      const Q = NX.N, k = NX.k, path = Q.path.slice(0, k + 1), me = c => c[curS() && st.sv >= 0 ? PG.SCN_COL[st.sv] : 'maroon'];
      { const [f, ctx, C] = begin(cP), pts = Q.path.slice(1, 101).map(p => p.a), ext = Math.max(1, ...pts.flat().map(Math.abs)) * 1.12, v = PG.view({ x0: -ext, x1: ext, y0: -ext, y1: ext }, f.w - 22, f.h - 44, { equal: true, pad: 12 }), X = x => v.X(x) + 20, Y = y => v.Y(y) + 28, bx = { x0: X(-ext), x1: X(ext), y0: Y(ext), y1: Y(-ext) };
        ctx.fillStyle = PG.rgba(C.gold, 0.13); ctx.fillRect(X(0), Y(ext), X(ext) - X(0), Y(0) - Y(ext));
        axes(ctx, C, bx, { X, Y, zero: true, xt: ticks(-ext, ext, 4), yt: ticks(-ext, ext, 4) });
        pts.forEach((a, i) => { ctx.beginPath(); ctx.arc(X(a[0]), Y(a[1]), 3.6, 0, 7); ctx.fillStyle = PG.rgba(C[COLOR[st.a]], i < k ? 0.9 : 0.35); ctx.fill(); });
        if (k) { const a = Q.path[k].a; dot(ctx, C, X(a[0]), Y(a[1]), 7.5, C.ink); }
        title(ctx, C, f.w < 300 ? 'Outputs (a₁, a₂)' : 'The two outputs (a₁, a₂), one point per example'); }
      { const [f, ctx, C] = begin(cW), bx = { x0: -1, x1: 1.8, y0: -1.8, y1: 1 }, v = PG.view(bx, f.w - 22, f.h - 44, { equal: true, pad: 12 }), X = x => v.X(x) + 20, Y = y => v.Y(y) + 28, b = { x0: X(-1), x1: X(1.8), y0: Y(1), y1: Y(-1.8) }, [e1, e2] = Q.eig;
        axes(ctx, C, b, { X, Y, zero: true, xt: [-1, 0, 1], yt: [-1, 0, 1] });
        clip(ctx, b, () => { [0.04, 0.16, 0.36, 0.64, 1, 1.44].forEach(q => { const c = q * 2 * e2 * 1.3; ctx.beginPath(); for (let i = 0; i <= 72; i++) { const t = 2 * Math.PI * i / 72, p = Math.sqrt(c / Math.max(1e-9, e1)) * Math.cos(t), s = Math.sqrt(c / Math.max(1e-9, e2)) * Math.sin(t); ctx.lineTo(X(1 + (p + s) / Math.SQRT2), Y(-1 + (p - s) / Math.SQRT2)); } ctx.strokeStyle = PG.rgba(C.slate, 0.45); ctx.lineWidth = 1.2; ctx.stroke(); }); 
          kept.filter(g => g.nx && g.id !== 'v' + st.sv).forEach(g => poly(ctx, g.nx.N.path.slice(0, g.upto + 1).map(p => [X(p.u[0]), Y(p.u[1])]), PG.rgba(C[g.color], 0.6), 1.8)); });
        poly(ctx, path.map(p => [X(p.u[0]), Y(p.u[1])]), me(C), 2.6); path.forEach((p, i) => { ctx.beginPath(); ctx.arc(X(p.u[0]), Y(p.u[1]), 2.6, 0, 7); ctx.fillStyle = me(C); ctx.fill(); });
        const p = path[k]; dot(ctx, C, X(p.u[0]), Y(p.u[1]), 7, me(C)); star(ctx, C, X(1), Y(-1), 11); PG.text(ctx, 'goal', X(1) + 15, Y(-1) + 1, { C, size: 12, bold: true, halo: true });
        title(ctx, C, f.w < 300 ? 'Weights (u₁, u₂)' : 'The two weights (u₁, u₂) of the next neuron'); }
      { const [f, ctx, C] = begin(cE), n = curS() ? curS().E : NMAX, b = { x0: 42, x1: f.w - 12, y0: 30, y1: f.h - 30 }, X = i => b.x0 + (b.x1 - b.x0) * i / n, Y = u => b.y1 - (b.y1 - b.y0) * Math.min(1, u / 1.5);
        axes(ctx, C, b, { X, Y, xg: false, xt: ticks(0, n, 6), yt: [0, 0.5, 1, 1.5], xl: 'examples seen' });
        poly(ctx, [[b.x0, Y(A.NEAR)], [b.x1, Y(A.NEAR)]], C.good, 1.6, [5, 4]);
        const T = [], line = (q, upto, c, w, name) => { poly(ctx, q.path.slice(0, Math.min(n, upto) + 1).map((p, i) => [X(i), Y(p.dist)]), c, w); if (q.hit > 0 && q.hit <= upto) { dot(ctx, C, X(q.hit), Y(q.path[q.hit].dist), 5.5, c); if (name) T.push({ s: `${name}: ${q.hit}`, x: X(q.hit) + 5, y: Y(0.1) - 24, c }); } };
        kept.filter(g => g.nx && g.id !== 'v' + st.sv).forEach(g => line(g.nx.N, g.upto, C[g.color], 2, g.name)); line(Q, k, me(C), 3.2, curS() && st.sv >= 0 ? short(curS().variants[st.sv]) : 'goal reached after');
        T.sort((p, q) => p.x - q.x); T.forEach((t, i) => PG.text(ctx, t.s, t.x, t.y - 17 * i, { C, size: 12, bold: true, halo: true, color: t.c, align: t.x > b.x1 - 130 ? 'right' : 'left' }));
        title(ctx, C, f.w < 480 ? 'Distance to the goal' : 'Distance to the goal, and the first example that brings it within 0.1 (green line)'); }
      const same = path.slice(1).filter(p => p.d[0] * p.d[1] > 0).length;
      mets.next.set(String(k), sz(path[k].dist), `${same} of ${k}`);
    }

    let vO = {};
    const oc = (C, i) => C[['blue', 'orange', 'teal'][i]];
    function drawOut() {
      const T = A.TASK[st.ot], n = T.y.length, q = outNow(), lin = st.of === 'lin';
      const bars = (c, vals, lo, hi, name, o) => {
        const [f, ctx, C] = begin(c), b = { x0: 38, x1: f.w - 10, y0: 34, y1: f.h - 26 }, Y = v => b.y1 - (b.y1 - b.y0) * (v - lo) / (hi - lo), cw = (b.x1 - b.x0) / n, bw = Math.min(64, cw * 0.62), X = i => b.x0 + cw * (i + 0.5);
        axes(ctx, C, b, { X: () => -99, Y, zero: true, xt: [], yt: o.yt }); poly(ctx, [[b.x0, Y(0)], [b.x1, Y(0)]], C.ink2, 1.2);
        vals.forEach((v, i) => {
          const y = Y(M.clamp(v, lo, hi)), y2 = Y(0); if (o.ref) { ctx.setLineDash([4, 3]); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.8; ctx.strokeRect(X(i) - bw / 2 - 3, Math.min(Y(o.ref[i]), y2), bw + 6, Math.max(1, Math.abs(Y(o.ref[i]) - y2))); ctx.setLineDash([]); }
          ctx.fillStyle = oc(C, i); ctx.beginPath(); ctx.roundRect(X(i) - bw / 2, Math.min(y, y2), bw, Math.max(1.5, Math.abs(y2 - y)), 3); ctx.fill();
          const up = v >= 0, ty = M.clamp(up ? y - 10 : y + 11, b.y0 + 2, b.y1 - 4); PG.text(ctx, F(v, o.d), X(i), ty, { C, size: 12.5, bold: true, halo: true, align: 'center', mono: true });
          if (o.grip) { ctx.strokeStyle = C.ink; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(X(i) - 9, y); ctx.lineTo(X(i) + 9, y); ctx.stroke(); }
          PG.text(ctx, T.labels[i], X(i), f.h - 12, { C, size: 12, bold: true, align: 'center', color: oc(C, i) });
        });
        title(ctx, C, name); return { X, Y, b, cw, iy: y => lo + (hi - lo) * (b.y1 - y) / (b.y1 - b.y0) };
      };
      vO.z = bars(cZ, OU.z, -5, 5, '1 · Scores z (drag)', { yt: [-5, 0, 5], d: 1, grip: true });
      vO.q = lin ? bars(cQ, q.q, -5, 5, '2 · Outputs', { yt: [-5, 0, 5], d: 2, ref: st.y }) : bars(cQ, q.q, 0, 1.08, `2 · ${OUTS[st.of]}: outputs`, { yt: [0, 0.5, 1], d: 2, ref: st.y });
      vO.g = lin ? bars(cR, q.g, -5, 5, '3 · Output − truth', { yt: [-5, 0, 5], d: 2 }) : bars(cR, q.q.map((v, i) => v - st.y[i]), -1.1, 1.1, '3 · Output − truth', { yt: [-1, 0, 1], d: 2 });
      { const [f, ctx, C] = begin(cT), b = { x0: 38, x1: f.w - 12, y0: 34, y1: f.h - 32 }, lg = t => Math.log10(t), X = t => b.x0 + (b.x1 - b.x0) * (lg(t) + 1) / 2, Y = v => b.y1 - (b.y1 - b.y0) * v; vO.t = { X, b, it: x => near(TEMPS, 10 ** (-1 + 2 * (x - b.x0) / (b.x1 - b.x0))) };
        title(ctx, C, ['Outputs for every temperature T', 'Outputs for every T', 'Outputs'], { max: f.w - (lin ? 22 : 92) }); if (lin) PG.text(ctx, 'A linear output has no temperature', f.w / 2, f.h / 2, { C, size: 12.5, align: 'center', color: C.ink2 }); else {
          axes(ctx, C, b, { X, Y, xt: [0.1, 0.3, 1, 3, 10], yt: [0, 0.5, 1], xl: 'T (log scale)' });
          for (let i = 0; i < n; i++) poly(ctx, Array.from({ length: 81 }, (_, j) => { const t = 10 ** (-1 + j / 40); return [X(t), Y(A.outF(st.of, OU.z, t)[i])]; }), oc(C, i), 3);
          poly(ctx, [[X(st.T), b.y0], [X(st.T), b.y1]], C.ink, 1.5, [5, 4]); q.q.forEach((v, i) => dot(ctx, C, X(st.T), Y(v), 6, oc(C, i))); PG.text(ctx, `T = ${st.T}`, f.w - 12, 15, { C, size: 12.5, bold: true, align: 'right', mono: true }); } }
      { const [f, ctx, C] = begin(cK), b = { x0: 42, x1: f.w - 12, y0: 34, y1: f.h - 32 }, m = Math.max(20, OU.k), hi = Math.max(0.1, ...OU.hist) * 1.08, X = i => b.x0 + (b.x1 - b.x0) * i / m, Y = v => b.y1 - (b.y1 - b.y0) * v / hi;
        axes(ctx, C, b, { X, Y, xg: false, xt: ticks(0, m, 4).filter(v => v % 1 === 0), yt: ticks(0, hi, 3), xl: 'steps' }); poly(ctx, OU.hist.map((v, i) => [X(i), Y(v)]), C.purple, 3); dot(ctx, C, X(OU.k), Y(OU.hist[OU.k]), 5.5, C.purple);
        title(ctx, C, 'Loss'); if (!OU.k && f.w > 240) PG.text(ctx, 'Play: scores follow the gradient', f.w - 12, 15, { C, size: 11.5, align: 'right', color: C.ink2 }); }
      mets.out.set(sz(q.L), lin && n === 1 ? '–' : F(q.q.reduce((a, v) => a + v, 0), 2));
      if (OU.k) zS.forEach((s, i) => { if (i < n) s.set(+OU.z[i].toFixed(1), true); });
    }

    function draw(fromRun) {
      if (fromRun && st.mx === 'curve') save();
      if (cur1().visible()) ({ curve: drawCurve, sum: drawSum, deep: drawDeep, next: drawNext, out: drawOut })[st.mx]();
      if (st.mx === 'sum' && fromRun) syncN();
      results(); if (!insp) return;
      if (run.playing()) { if (!refT) refT = setTimeout(() => { refT = 0; insp.refresh(); }, 260); } else { clearTimeout(refT); refT = 0; insp.refresh(); }
    }

    /* ---------- pointer ---------- */
    const setZ = x => { sweep = false; run.stop(); st.z = vF.iz(x); sZ.set(st.z, true); changed(); };
    [cF, cD].forEach(c => { PG.keys(c.el, { at: 'a chart of the functions', does: 'the left and right arrow keys move z' }); PG.pointer(c.el, { down: p => { setZ(p.x); return true; }, drag: p => setZ(p.x) }); c.el.addEventListener('keydown', e => { const d = { ArrowRight: 0.1, ArrowLeft: -0.1 }[e.key]; if (d) { e.preventDefault(); sweep = false; run.stop(); st.z = M.clamp(+(st.z + d).toFixed(2), -st.r, st.r); sZ.set(st.z, true); changed(); } }); });
    const tileOf = e => { const b = e.target.closest('[data-k]'); return b ? { kind: 'fn', id: b.dataset.k } : null; };
    tiles.addEventListener('click', e => { const s = tileOf(e); if (s) insp.toggle(s); }); tiles.addEventListener('pointerover', e => insp.hover(tileOf(e))); tiles.addEventListener('pointerleave', () => insp.hover(null));
    const mark = p => { const m = vS && vS.marks.map(q => [Math.hypot(q[0] - p.x, q[1] - p.y), q[2]]).sort((a, b) => a[0] - b[0])[0]; return m && m[0] < 18 ? m[1] : null; };
    let dragN = null;
    PG.pointer(cS.el, {
      down: p => { const k = mark(p); if (k == null) return false; dragN = k; selN = k; syncN(); return true; }, up: () => { dragN = null; },
      drag: p => { if (dragN == null) return; const q = TR.B.N[dragN]; editN({ b: +(-q.w * M.clamp(vS.ix(p.x), -A.XR, A.XR)).toFixed(2), x: 1 }); },
      click: p => { const k = mark(p); if (k != null) { selN = k; syncN(); draw(); insp.pin({ kind: 'neuron', id: k }); } else insp.toggle({ kind: 'x', id: +M.clamp(vS.ix(p.x), -3, 3).toFixed(1) }); }, hover: p => { cS.el.style.cursor = mark(p) != null ? 'ew-resize' : ''; }
    });
    PG.pointer(cN.el, { click: p => { const c = cells.find(q => p.x >= q[0] && p.x <= q[0] + q[2] && p.y >= q[1] && p.y <= q[1] + q[3]); if (c) { selN = c[4]; syncN(); draw(); insp.pin({ kind: 'neuron', id: selN }); } } });
    PG.pointer(cL.el, { click: () => insp.toggle({ kind: 'loss', id: 0 }) });
    [[cH, 'h'], [cA, 'sig'], [cG, 'grad']].forEach(([c, k]) => { const at = p => { const v = vD[k]; let l = 0; for (let i = 0; i <= st.L; i++) if (Math.abs(v.X(i) - p.x) < Math.abs(v.X(l) - p.x)) l = i; return { kind: 'layer', id: l }; }; PG.pointer(c.el, { click: p => insp.toggle(at(p)), hover: p => insp.hover(at(p)), leave: () => insp.hover(null) }); });
    [cP, cW, cE].forEach(c => PG.pointer(c.el, { click: () => insp.toggle(NX.k ? { kind: 'step', id: 0 } : null) }));
    let dragZ = -1; const bar = (v, p) => M.clamp(Math.floor((p.x - v.b.x0) / v.cw), 0, st.y.length - 1);
    PG.pointer(cZ.el, { down: p => { dragZ = bar(vO.z, p); return true; }, drag: p => { st.s = OU.z.map(v => +v.toFixed(1)); st.s[dragZ] = M.clamp(+vO.z.iy(p.y).toFixed(1), -5, 5); zS[dragZ].set(st.s[dragZ], true); hard(); }, click: p => insp.toggle({ kind: 'cls', id: bar(vO.z, p) }) });
    [[cQ, 'q'], [cR, 'g']].forEach(([c, k]) => PG.pointer(c.el, { click: p => insp.toggle({ kind: 'cls', id: bar(vO[k], p) }) }));
    const setT = p => { if (st.of === 'lin') return; const t = vO.t.it(p.x); if (t !== st.T) { st.T = t; sT.set(t, true); hard(); } };
    PG.pointer(cT.el, { down: p => { setT(p); return true; }, drag: setT }); PG.pointer(cK.el, { click: () => insp.toggle({ kind: 'cls', id: 0 }) });

    /* ---------- Inspector ---------- */
    const C1 = k => PG.col()[k];
    const ABOUT = {
      lin: 'No activation: the sum goes out unchanged. Layers of such neurons collapse into one layer, so they can only draw straight lines.', step: 'On or off. It reads like a decision, but its slope is 0 everywhere, so gradient descent gets no hint which way to go.',
      sigmoid: 'A soft switch between 0 and 1. Its output can be read as a probability, so it is used at the output for yes or no questions. In hidden layers it is rare today: its slope is at most 0.25 and both ends are flat.',
      tanh: 'The same S shape, but between −1 and 1 and centered at 0. The slope at 0 is 1. Common in small and in recurrent networks.', relu: 'The rectified linear unit (ReLU) keeps a positive sum and replaces a negative one by 0. Fast, and its slope is a full 1 on the right. A neuron whose sum is always negative stops learning.',
      leaky: 'Like ReLU, but with a small slope α on the left, so a gradient always passes.', elu: 'The exponential linear unit (ELU) bends smoothly to −α on the left. Outputs can be negative, which moves their average closer to 0.',
      gelu: 'The Gaussian error linear unit (GELU) multiplies z by the share of a normal distribution that lies below z. Smooth, with a small dip. The usual choice in transformers such as BERT and GPT-2.', silu: 'The sigmoid linear unit (SiLU), also called Swish, multiplies z by its own sigmoid. Used in many vision and language models, often as part of a gate (SwiGLU).', softplus: 'A rounded ReLU that is always above 0. Used where an output must be positive, such as a width or a rate.'
    };
    const link = (h, t) => `<a href="#play-${h}">${t}</a>`;
    function explainFn(k) {
      const G = A.fun(k, ps()), z = st.z, a = G.f(z), m = G.df(z), Q = FUN[k], h = 0.1, da = G.f(z + h) - a;
      const calc = { sigmoid: `f'(${TN(z, 2)})=${TN(a, 4)}\\,(1-${TN(a, 4)})${PG.eq(PG.rnd(a, 4) * (1 - PG.rnd(a, 4)), m, 4, 1)}${TN(m, 4)}`, tanh: `f'(${TN(z, 2)})=1-(${TN(a, 4)})^2${PG.eq(1 - PG.rnd(a, 4) ** 2, m, 4, 1)}${TN(m, 4)}` }[k] || `f'(${TN(z, 2)})=${szT(m)}`;
      return { kicker: 'Function', color: C1(FC[k] || COLOR[k]), title: Q.long[0].toUpperCase() + Q.long.slice(1), body: `<p>${ABOUT[k]}</p>`, tex: [`f(z)=${Q.tex}`, `f(${TN(z, 2)})=${TN(a, 4)}`, `f'(z)=${Q.dtex}`, calc],
        rows: [['z rises by 0.1: output changes by', sz(da)], ['output range', Q.range.replace('−α', '−' + st.ae)], ['largest slope', Q.smax === 1 || !Q.smax ? String(Q.smax) : '≈ ' + F(k === 'elu' ? Math.max(1, st.ae) : Q.smax, 2)]].concat(k === 'leaky' ? [['slope on the left α', F(st.al, 2)]] : k === 'elu' ? [['α', F(st.ae, 1)]] : []),
        foot: Math.abs(m) < A.FLAT ? `The slope here is ${sz(m)}. Backpropagation multiplies the gradient by it, so ${m === 0 ? 'nothing' : 'almost nothing'} reaches the weights behind this neuron.` : 'Backpropagation multiplies the gradient by this slope on its way back.' };
    }
    function explainN(k) {
      const q = TR.B.N[k]; if (!q) return null; const g = TR.g.N[k], c = TR.corners()[k], off = TR.off(k), on = TR.X.filter(x => TR.F.df(q.w * x + q.b) !== 0).length;
      return { kicker: 'Neuron', color: off ? C1('slate') : NC(PG.col(), k), title: `Neuron ${k + 1}${off ? ' is off' : ''}`,
        body: off ? `<p>At all ${TR.X.length} points the slope of ${FUN[st.a].name} is 0. The gradients of w and b are therefore exactly 0, and training cannot change them${st.a === 'step' ? '' : ' unless another setting brings the sum back above 0'}.</p>` : `<p>It adds the curve v · f(w x + b) to the sum. w sets how steep it is and which way it faces, b moves it, v sets its height.</p>`,
        tex: [`${TN(q.v, 2)}\\cdot f(${TN(q.w, 2)}\\,x ${q.b < 0 ? '-' : '+'} ${TN(Math.abs(q.b), 2)})`, `z=0\\ \\text{at}\\ x=-\\frac{b}{w}${isFinite(c) ? `=${TN(c, 2)}` : '\\ \\text{(no such place, because } w=0)'}`],
        rows: [['gradient of w', sz(g.w)], ['gradient of b', sz(g.b)], ['gradient of v', sz(g.v)], ['points with a slope', `${on} of ${TR.X.length}`]], foot: 'Change it with the sliders on the left, or drag its ▲\uFE0E mark. Training continues from there.' };
    }
    function explainX(x) {
      const p = TR.B.N.map(q => A.neuronAt(q, TR.F, x)), y = A.bankAt(TR.B, TR.F, x), t = A.TARGET[st.tg].f(x), parts = [TR.B.c].concat(p.map(q => q.part));
      return { kicker: 'One input', color: C1('maroon'), title: `x = ${F(x, 1)}`, body: '<p>Every neuron computes its sum z, applies the function, and adds v · f(z) to the output.</p>', rows: [['constant c', F(TR.B.c, 2)]].concat(p.map((q, k) => [`neuron ${k + 1}: z = ${F(q.z, 2)}, f(z) = ${F(q.a, 2)}`, `${q.part < 0 ? '' : '+'}${F(q.part, 2)}`]), [['sum', `${PG.eq(parts.reduce((s, v) => s + PG.rnd(v, 2), 0), y, 2)} ${F(y, 2)}`], ['target', F(t, 2)], ['error (sum − target)', F(y - t, 2)]]) };
    }
    function explainLoss() {
      const B = A.bestLine(st.tg); return { kicker: 'Loss', color: C1('maroon'), title: 'Mean squared error', body: '<p>The average squared distance between the sum of the neurons and the target, over 60 points. The scale is logarithmic: every line is ten times the one below it.</p>', tex: 'L=\\frac1{60}\\sum_i(\\hat y_i-y_i)^2',
        rows: [['now', sz(TR.L)], ['at the start', sz(TR.hist[0])], ['best straight line', sz(B.L)]].concat(kept.filter(k => k.hist).map(k => [esc(k.name), sz(k.L)])), foot: `Training uses Adam (adaptive moment estimation) with all 60 points in every step. Other losses: ${link('loss', 'Loss function lab')}.` };
    }
    function explainLayer(l) {
      const D = DP, [fw, bk] = lit(), a = D.a[l], big = l ? D.sl[l - 1].reduce((s, d) => s + (Math.abs(d) < A.FLAT ? 1 : 0), 0) / a.length : 0;
      return { kicker: l ? `Layer ${l} of ${st.L}` : 'Input', color: C1(COLOR[st.a]), title: l ? `${A.WIDTH} ${FUN[st.a].name} neurons` : 'Random inputs of size 1', body: l ? `<p>Forward, the layer turns its sums into outputs. Backward, it multiplies the gradient by the slope of every neuron, and then by the weights.</p>` : '<p>20 random inputs with 100 numbers each. The gradient that arrives here is what the first layer can learn from.</p>',
        tex: l ? ['a^{(l)}=f\\big(W^{(l)}a^{(l-1)}\\big)', 'g^{(l-1)}=W^{(l)\\top}\\big(f\'(z^{(l)})\\odot g^{(l)}\\big)'] : null,
        rows: [['signal size', l <= fw ? sz(D.sig[l]) : 'not reached yet']].concat(l ? [['… compared with the layer before', l <= fw && D.sig[l - 1] ? '× ' + sz(D.sig[l] / D.sig[l - 1]) : '–'], ['typical slope (root mean square)', l <= fw ? F(D.slope[l - 1], 3) : '–'], ['neurons in a flat part', l <= fw ? Math.round(100 * big) + '%' : '–']] : [], [['gradient size', l >= bk ? sz(D.grad[l]) : 'not reached yet']], l < st.L && l >= bk ? [['… compared with the layer after', D.grad[l + 1] ? '× ' + sz(D.grad[l] / D.grad[l + 1]) : '–']] : []),
        foot: 'Size means root mean square: square all numbers, average, take the root. The gradient starts at the last layer with size about 1.' };
    }
    function explainStep() {
      const k = NX.k, p = NX.N.path[k]; if (!k) return null; const same = p.d[0] * p.d[1] > 0, dir = v => (v > 0 ? 'up' : v < 0 ? 'down' : 'not at all');
      return { kicker: `Example ${k}`, color: C1(COLOR[st.a]), title: same ? `Both weights move ${dir(p.d[0])}` : 'The weights move in different directions', body: `<p>The change of each weight is −η · e · a. The error e is the same for both, so the signs of a₁ and a₂ decide. ${Math.min(...p.a) > 0 ? 'Both are positive here: the two weights must move the same way.' : 'Here at least one is not positive.'}</p>`,
        tex: [`e=u\\cdot a-t=${TN(p.e, 3)}`, `\\Delta u_1=-${TN(NX.N.eta, 2)}\\cdot(${TN(p.e, 3)})\\cdot(${TN(p.a[0], 3)})${PG.eq(-PG.rnd(NX.N.eta, 2) * PG.rnd(p.e, 3) * PG.rnd(p.a[0], 3), p.d[0], 3, 1)}${TN(p.d[0], 3)}`, `\\Delta u_2=-${TN(NX.N.eta, 2)}\\cdot(${TN(p.e, 3)})\\cdot(${TN(p.a[1], 3)})${PG.eq(-PG.rnd(NX.N.eta, 2) * PG.rnd(p.e, 3) * PG.rnd(p.a[1], 3), p.d[1], 3, 1)}${TN(p.d[1], 3)}`], rows: nextRows() };
    }
    const nextRows = () => { const Q = NX.N; return [['average output', F(Q.mean, 3)], ['step size η', F(Q.eta, 2)], ['steep direction: curvature', F(Q.eig[0], 3)], ['flat direction: curvature', F(Q.eig[1], 3)], ['steep ÷ flat', Q.eig[1] > 1e-9 ? F(Q.eig[0] / Q.eig[1], 1) : '–']]; };
    function explainCls(i) {
      const T = A.TASK[st.ot], q = outNow(), t = st.of === 'lin' ? 1 : st.T, z = OU.z, p = q.q[i], sub = T.y.length > 1 ? `_${i + 1}` : '', den = z.map(v => Math.exp(v / t));
      const tex = st.of === 'softmax' ? [`p${sub}=\\frac{e^{z${sub}/T}}{\\sum_k e^{z_k/T}}`, `p${sub}=\\frac{${szT(den[i])}}{${den.map(szT).join('+')}}\\approx${TN(p, 3)}`] : st.of === 'sigmoid' ? [`p${sub}=\\frac{1}{1+e^{-z${sub}/T}}`, `p${sub}=\\frac{1}{1+e^{-(${TN(z[i], 1)})/${t}}}\\approx${TN(p, 3)}`] : [`\\hat y${sub}=z${sub}=${TN(z[i], 2)}`];
      return { kicker: 'Output', color: oc(PG.col(), i), title: `${T.labels[i]}: ${F(p, 3)}`, body: `<p>${st.of === 'softmax' ? 'Softmax compares this score with all the others. The outputs always add up to 1.' : st.of === 'sigmoid' ? 'Sigmoid looks at this score alone. The other outputs do not matter.' : 'The score itself is the output.'}</p>`,
        tex: tex.concat([`\\frac{\\partial L}{\\partial z${sub}}=${st.of === 'lin' ? '\\hat y' : 'p'}${sub}-y${sub}=${TN(p, 3)}-${TN(st.y[i], st.ot === 'num' ? 1 : 0)}${PG.eq(PG.rnd(p, 3) - st.y[i], p - st.y[i], 3, 1)}${TN(p - st.y[i], 3)}${t !== 1 ? `\\quad(\\text{then divided by }T=${t})` : ''}`]),
        foot: `With the matching loss (${st.of === 'lin' ? 'half the squared error' : 'cross-entropy'}) the gradient is simply prediction minus truth. The slope of the function has canceled. See why in the ${link('loss', 'Loss function lab')}.` };
    }
    make();
    insp = PG.inspector(L.insp, {
      idle: () => {
        if (st.mx === 'curve') return { kicker: 'Curve and slope', color: C1('blue'), title: 'What a neuron does with its sum', body: `<p>A neuron adds up its inputs times weights plus a bias. The result is z. The <b>activation function</b> f turns z into the output a. Without it, a network could only draw straight lines.</p><p>The slope f′ matters as much as the curve: during training every gradient is multiplied by it. Where the curve is flat, learning stops.</p>`, tex: ['z=w_1x_1+w_2x_2+\\dots+b,\\quad a=f(z)', '\\frac{\\partial L}{\\partial w}=\\frac{\\partial L}{\\partial a}\\cdot f\'(z)\\cdot x'], foot: 'Click a tile under the charts for its formula with numbers. ReLU = rectified linear unit, ELU = exponential linear unit, GELU = Gaussian error linear unit, SiLU = sigmoid linear unit.' };
        if (st.mx === 'sum') return { kicker: 'Neurons added up', color: C1('maroon'), title: `${TR.B.N.length} ${FUN[st.a].name} neuron${TR.B.N.length > 1 ? 's' : ''}, one input`, body: '<p>One hidden layer with one input x. Every neuron draws one colored curve, and the thick line is their sum. Training changes w, b and v of every neuron until the sum follows the dashed target.</p>', tex: ['\\hat y(x)=c+\\sum_k v_k\\,f(w_kx+b_k)'], rows: [['numbers to learn', String(3 * TR.B.N.length + 1)], ['constant c', F(TR.B.c, 2)], ['loss', sz(TR.L)], ['learning rate η', String(st.lr)]], foot: `Click a neuron, a place on the chart, or the loss. Networks with more inputs and layers: ${link('neural', 'Neural network lab')}.` };
        if (st.mx === 'deep') { if (walk != null) return explainLayer(lit()[2]); const v = A.verdict(DP.grad[0]); return { kicker: 'Many layers', color: C1(COLOR[st.a]), title: `The gradient ${v === 'stays' ? 'arrives' : v} after ${st.L} layers`, body: `<p>Random inputs go forward through ${st.L} layers. Then a gradient of size about 1 goes back. In every layer it is multiplied by the slopes of ${FUN[st.a].name} and by the weights, so small factors pile up quickly: 0.5 taken ${st.L} times is ${sz(0.5 ** st.L)}.</p>`, rows: [['signal in the last layer', sz(DP.sig[st.L])], ['gradient at the input', sz(DP.grad[0])], ['spread of the weights', `${F(st.g, 2)} / √${A.WIDTH} = ${F(st.g / 10, 3)}`]], foot: `Nothing is trained here: these are the first signals after the random start. Click a layer. To train a deep network, open the ${link('neural', 'Neural network lab')}.` }; }
        if (st.mx === 'next') return { kicker: 'Centered or not', color: C1(COLOR[st.a]), title: 'One neuron learns from two others', body: `<p>Two neurons send their outputs a₁ and a₂ to a third one. Its weights u₁ and u₂ must go from (0, 0) to the goal (1, −1): one up, the other one down.</p><p>The gray ovals are the loss: narrow ovals mean a steep and a flat direction, and gradient descent zigzags in such a valley.</p>`, tex: ['u\\leftarrow u-\\eta\\,e\\,a,\\quad e=u\\cdot a-t'], rows: nextRows(), foot: 'Press Step and click a chart to see one update with its numbers.' };
        const T = A.TASK[st.ot], fit = T.out === st.of, bad = { num: 'The answer may be any number, but this function only gives values between 0 and 1.', yes: st.of === 'softmax' ? 'Softmax with one single score always gives 1: there is nothing to share.' : 'A plain score can be above 1 or below 0, so it is not a probability.', one: st.of === 'sigmoid' ? 'Three separate sigmoids may say yes to two animals at once. Their sum is not 1.' : 'Plain scores are not probabilities: they can be negative and do not add up to 1.', tags: st.of === 'softmax' ? 'Softmax makes the tags compete: beach and sunset cannot both be close to 1.' : 'Plain scores are not probabilities.' }[st.ot];
        return { kicker: 'Output layer', color: C1('purple'), title: T.ask, body: `<p>${fit ? { num: 'A number needs no activation: the score is the answer.', yes: 'One yes or no question needs one probability: sigmoid.', one: 'Exactly one answer is right, so the probabilities must share 1: softmax.', tags: 'Every tag is its own yes or no question: one sigmoid for each.' }[st.ot] : '<b>This function does not fit the question.</b> ' + bad}</p><p>Dashed frames show the truth. The third picture is the gradient: output minus truth.</p>`, rows: [['function', OUTS[st.of]], ['loss', `${st.of === 'lin' ? 'half squared error' : 'cross-entropy'} = ${sz(outNow().L)}`]].concat(st.of === 'lin' ? [] : [['temperature T', String(st.T)]]), foot: 'Drag the scores, or click a bar for its formula with numbers.' };
      },
      explain: s => (s.kind === 'fn' && st.mx === 'curve' ? explainFn(s.id) : st.mx === 'sum' && TR ? (s.kind === 'neuron' ? explainN(s.id) : s.kind === 'x' ? explainX(s.id) : s.kind === 'loss' ? explainLoss() : null) : st.mx === 'deep' && s.kind === 'layer' ? explainLayer(Math.min(s.id, st.L)) : st.mx === 'next' && s.kind === 'step' ? explainStep() : st.mx === 'out' && s.kind === 'cls' ? explainCls(Math.min(s.id, st.y.length - 1)) : null)
    });

    /* ---------- start ---------- */
    layout(); syncAll(); rebuild();
    const offR = PG.onResize(L.stage, () => draw()), offT = PG.onTheme(() => draw());
    api.about(`<h2>How to use this lab</h2>
<p>An activation function is the small rule that turns the sum of a neuron into its output. This lab shows what the rule does to one neuron, to a few neurons together, to thirty layers, to the next neuron and to the final answer.</p>
<ul><li><b>Scenarios.</b> The bar above the lab sets everything up for one idea, with two to four versions to compare. “Compare all” runs every version from the same start and draws the results together. “Free play” leaves the scenario.</li>
<li><b>Curve and slope.</b> Tick up to four functions. Drag in the charts, or press Play, to move z. The upper chart shows the output, the lower one the slope that multiplies the gradient. The tiles below show both numbers.</li>
<li><b>Neurons added up.</b> Press Play to train a few neurons with one input. Every colored line is one neuron, and the thick line is their sum. Click a neuron and change its weight, bias and height by hand, or drag its ▲&#xFE0E; mark.</li>
<li><b>Many layers.</b> Random numbers go forward through up to 50 layers, and a gradient comes back. Play lights one layer after the other. “Keep lines” holds the lines while you try another function or another size of the weights.</li>
<li><b>Centered or not.</b> A neuron learns two weights from the outputs of two others. Press Play and watch its path when all outputs are positive, and when they are centered at 0.</li>
<li><b>Output layer.</b> Drag the scores and see the outputs of a linear, sigmoid or softmax layer, the temperature, and the gradient. Play lets the scores follow the gradient.</li></ul>
<h2>Things to try</h2>
<ul><li>In “Curve and slope”, compare ReLU, GELU and SiLU and set r to 2. Where do they differ most? What is the lowest output of each?</li>
<li>In “Build a curve”, set two neurons by hand so that their sum has a peak near x = 1. How many bends does a peak need?</li>
<li>In “Dead ReLU”, move the bias of the dead neuron up with the slider, one step at a time. From which value on does Play work?</li>
<li>In “Through 30 layers”, choose the sigmoid and raise the gain. Does any gain save the gradient at the first layer?</li>
<li>In “Many layers”, choose tanh and gain 2.5. Look at the outputs in the upper chart: where do the neurons go, and what happens to the gradient?</li>
<li>In “Output layer”, choose “Yes or no” with softmax. Why is the output always 1?</li></ul>
<h2>What is simplified</h2>
<p>At a corner or a jump the slope is not defined. The lab uses 0 for ReLU and for the step, as most software does.</p>
<p>GELU is computed in its exact form with the normal distribution. Some programs use a slightly different approximation with tanh. Swish may also have an extra number β; here β = 1, which is SiLU.</p>
<p>“Neurons added up” has one input and no test data, and it uses all 60 points in every step. “Many layers” shows random networks right after the start, without biases and without training. Skip connections and normalization layers, which real deep networks use, are missing on purpose.</p>
<p>In “Centered or not” the step size fits the average size of the inputs, so that no function has an unfair start. “Goal reached” means a distance below ${A.NEAR}.</p>
<p>All functions, slopes and gradients are compared with NumPy and SciPy, and the claims of the scenarios are tested with several random starts.</p>
<h2>References</h2>
<ul><li>V. Nair and G. E. Hinton, <a href="https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf" target="_blank" rel="noopener">Rectified linear units improve restricted Boltzmann machines</a>, International Conference on Machine Learning, 2010.</li>
<li>X. Glorot and Y. Bengio, <a href="https://proceedings.mlr.press/v9/glorot10a.html" target="_blank" rel="noopener">Understanding the difficulty of training deep feedforward neural networks</a>, AISTATS, 2010. Xavier starting weights.</li>
<li>K. He, X. Zhang, S. Ren and J. Sun, <a href="https://arxiv.org/abs/1502.01852" target="_blank" rel="noopener">Delving deep into rectifiers</a>, International Conference on Computer Vision, 2015. He starting weights.</li>
<li>D.-A. Clevert, T. Unterthiner and S. Hochreiter, <a href="https://arxiv.org/abs/1511.07289" target="_blank" rel="noopener">Fast and accurate deep network learning by exponential linear units (ELUs)</a>, International Conference on Learning Representations, 2016.</li>
<li>D. Hendrycks and K. Gimpel, <a href="https://arxiv.org/abs/1606.08415" target="_blank" rel="noopener">Gaussian error linear units (GELUs)</a>, arXiv, 2016.</li>
<li>P. Ramachandran, B. Zoph and Q. V. Le, <a href="https://arxiv.org/abs/1710.05941" target="_blank" rel="noopener">Searching for activation functions</a>, arXiv, 2017. Swish.</li>
<li>Y. LeCun, L. Bottou, G. B. Orr and K.-R. Müller, <a href="https://doi.org/10.1007/3-540-49430-8_2" target="_blank" rel="noopener">Efficient BackProp</a>, in Neural Networks: Tricks of the Trade, Springer, 1998. Why centered inputs learn faster.</li>
<li>G. Hinton, O. Vinyals and J. Dean, <a href="https://arxiv.org/abs/1503.02531" target="_blank" rel="noopener">Distilling the knowledge in a neural network</a>, arXiv, 2015. Softmax with a temperature.</li></ul>`);
    return { destroy() { run.stop(); stopCompare(); clearTimeout(refT); offR(); offT(); insp.destroy(); modeBar.destroy(); scBar.remove(); } };
  });
})();
