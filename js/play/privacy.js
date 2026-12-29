/* Playgrounds · Privacy-preserving learning lab (#play-privacy).
   Part A, Noise and the budget: a count over ten made-up people, released with Laplace (A) or Gaussian (B) noise, from the
     table with and the table without one person. Run releases again and again: the histograms fill, the attacker's average
     settles as 1/√k and the budget grows as kε.
   Part B, Federated averaging: section 7.8's four clients (c7pvlib in js/widgets-ch07c.js), two runs A and B with their own
     local steps and averaging; Run goes round by round through the parameter plane.
   Part C, DP-SGD: logistic regression trained plain (A) and privately (B) on the same batches; per-example gradients, the
     ε of a Rényi accountant after each step, and a loss-threshold membership test on both models.
   Modes (link parameter mx): Classic; Inside the math (block diagram with Replay); Guess first.
   Every part opens before its run: no release, round 0, step 0. In Part A a run counts as seen after 100 releases (or fewer, when it stops earlier: k).
   Scenarios (sn, sv) are ready-made settings for Parts A and C, kept in privacy-algo.js. */
(function () {
  'use strict';
  const A = window.PGA.privacy, L7 = A.L, esc = PG.esc, F = PG.fmt, T = PG.tex.n;
  const MIXES = [
    ['classic', 'Classic', ''],
    ['pipe', 'Inside the math', 'A block diagram of the computation with the current numbers. Replay builds it one box at a time; click a box for its math.'],
    ['guess', 'Guess first', 'Make a guess, then the lab runs and shows whether you were right.']
  ];
  const EPS = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7, 10], SIG = [0, 0.5, 0.7, 1, 1.5, 2, 3, 4, 6, 8];
  const QS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1], CS = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2], NS = [100, 200, 400, 800], KS = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000];
  const KMAX = 1000, KOPEN = A.KOPEN, ROUNDS = 40, TC = A.SET.T, EV = 5;
  const CLC = ['orange', 'teal', 'gold', 'green'];
  const C0 = n => `var(--p-${n})`, int = v => Math.round(v).toLocaleString('en-US');
  const pct = (v, d) => (isFinite(v) ? (100 * v).toFixed(d == null ? 0 : d) + '%' : '–');
  const sure = p => (p > 0.999 ? 'over 99.9%' : p < 0.001 ? 'under 0.1%' : pct(p, p > 0.99 || p < 0.01 ? 1 : 0));
  const dTxt = e => '10' + String(-e).split('').map(c => (c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c])).join('');
  const small = v => (v > 0 && v < 1e-3 ? v.toExponential(1).replace(/e-(\d+)$/, (m, e) => ' × ' + dTxt(+e)) : F(v, 4));
  const gapT = q => Math.max(0, q.gap).toFixed(4);
  const eTxt = v => (isFinite(v) ? F(v, v < 10 ? 2 : v < 100 ? 1 : 0) : '∞');

  if (!document.getElementById('privacy-style')) {
    const s = document.createElement('style'); s.id = 'privacy-style';
    s.textContent = '.pg-stage.pv-stage{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1.2fr) minmax(0,1fr)}'
      + '.pg-stage.pv-stage.pv-a{grid-template-rows:6.6em minmax(0,1.5fr) minmax(0,1fr)}'
      + '.pg-stage.pv-mix{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:auto;align-content:start}'
      + '.pg-stage.pv-mix>.pg-cv{height:19em}.pg-stage.pv-mix>.pg-cv.pv-strip{height:6.6em}'
      + '.pg-stage .pv-wide,.pg-stage.pv-mix>.pg-dpanel{grid-column:1/-1}.pg-stage.pv-mix>.pg-dpanel{order:-1}'
      + '.pv-sw{position:absolute;right:.4em;top:.3em;margin:0}.pv-sw .pg-seg{margin:0;flex-wrap:nowrap}.pv-sw .pg-seg button{font-size:.78em;padding:.28em .55em}'
      + '.pv-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em;font-size:.92em;color:var(--ink-2)}'
      + '.pg-note.pv-n2{min-height:2.9em}.pg-note.pv-n3{min-height:4.4em}.pg-note.pv-n4{min-height:5.8em}'
      + '.pv-warn{border-left:4px solid var(--p-rose);padding-left:.6em}'
      + '.pv-lab .pg-runinfo{flex-basis:100%;min-height:1.5em}'
      + '.pg-stage.pv-stage.pv-sc{grid-template-rows:auto minmax(0,1.2fr) minmax(0,1fr)}.pg-stage.pv-stage.pv-sc.pv-a{grid-template-rows:auto 6.6em minmax(0,1.5fr) minmax(0,1fr)}'
      + '.pv-board{grid-column:1/-1;order:-2;border:1px solid var(--line);border-radius:10px;background:var(--surface);padding:.45em .6em .5em}@media (min-width:761px){.pg-lab.pg-grow.pg-stick .pg-stage.pv-sc{position:relative;top:auto;height:calc(var(--pg-h) + 13.5em)}}'
      + '.pv-hd{display:grid;gap:.8em;padding:0 .5em 0 calc(.5em + 5px);font:600 .8em/1.25 var(--ui);color:var(--ink-2);margin-bottom:.3em;min-height:2.5em;align-items:end}.pv-hd b{color:var(--ink)}'
      + '.pv-bv{all:unset;box-sizing:border-box;cursor:pointer;display:grid;gap:.8em;align-items:center;width:100%;height:3.1em;padding:0 .5em;border-left:5px solid var(--c);border-radius:6px;font:600 .8em/1.25 var(--ui);color:var(--ink)}.pv-bv+.pv-bv{margin-top:.2em}.pv-bv:hover{background:color-mix(in srgb,var(--c) 9%,var(--surface))}.pv-bv.on{background:color-mix(in srgb,var(--c) 15%,var(--surface));box-shadow:inset 0 0 0 1.5px var(--c)}.pv-bv:focus-visible{outline:2px solid var(--p-blue);outline-offset:1px}'
      + '.pv-hd,.pv-bv{grid-template-columns:minmax(0,9.6em) minmax(0,1fr) minmax(0,14em)}.pv-c .pv-hd,.pv-c .pv-bv{grid-template-columns:minmax(0,9.6em) minmax(0,1fr) minmax(0,1fr) 5.2em}'
      + '.pv-bv small{display:block;font:500 .95em/1.25 var(--ui);color:var(--ink-2)}.pv-bv svg{display:block;width:100%;height:2.7em}.pv-bv .wt{color:var(--ink-2);font-weight:500}'
      + '.pv-me{display:grid;grid-template-columns:minmax(0,1fr) 3.1em;gap:.5em;align-items:center}.pv-me>i{position:relative;height:1.35em;border-radius:.4em;background:var(--sunk);overflow:hidden}.pv-me>i>s{position:absolute;inset:0 auto 0 0;box-sizing:border-box;border:1.5px solid var(--k);border-radius:.4em;background:color-mix(in srgb,var(--k) 42%,var(--surface))}.pv-me.ha>i>s{background:repeating-linear-gradient(135deg,color-mix(in srgb,var(--k) 55%,var(--surface)) 0 3px,var(--surface) 3px 7px)}.pv-me>i>u{position:absolute;top:0;bottom:0;width:0;border-left:2.5px dotted var(--ink)}.pv-me>b{font-variant-numeric:tabular-nums}'
      + '.pv-guess{min-height:19em}.pv-guess .pg-guess{padding:.4em}.pv-verdict{text-align:center;margin:.3em 0 0;min-height:4.4em}'
      + '.pv-guess .btn:disabled{opacity:.5;cursor:default}.pv-guess .btn[aria-pressed=true]{opacity:1;background:color-mix(in srgb,var(--c) 18%,var(--surface));font-weight:700}'
      + '.pv-verdict b.ok{color:var(--good)}.pv-verdict b.no{color:var(--warn)}'
      + '@media (max-width:760px){.pg-stage.pv-stage.pv-sc,.pg-stage.pv-stage.pv-sc.pv-a{grid-template-rows:auto}.pv-hd{display:block;min-height:3.9em;padding-left:.2em}.pv-hd>*{display:block}.pv-bv,.pv-c .pv-bv{grid-template-columns:minmax(0,1fr) minmax(0,1.2fr);height:6.2em;gap:.1em .7em;align-content:center}.pv-c .pv-bv{height:5.2em}.pv-c .pv-bv>:first-child{grid-area:1/1}.pv-c .pv-bv>.re{grid-area:1/2}.pv-c .pv-bv>.pv-me:nth-child(2){grid-area:2/1}.pv-c .pv-bv>.pv-me:nth-child(3){grid-area:2/2}.pv-c .pv-hd>:last-child{display:none}.pv-a .pv-bv svg{grid-column:1/-1}.pv-a .pv-bv>:nth-child(2){grid-column:1/-1;grid-row:2}.pv-bv>.re{text-align:right}'
      + '.pv-bar>span{flex-basis:100%}.pg-stage.pv-stage,.pg-stage.pv-stage.pv-a,.pg-stage.pv-mix{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}.pg-stage.pv-stage>.pg-cv,.pg-stage.pv-mix>.pg-cv{min-height:0;height:82vw}'
      + '.pg-stage.pv-stage>.pg-cv.pv-strip,.pg-stage.pv-mix>.pg-cv.pv-strip{height:10.4em}.pg-stage.pv-mix>.pg-dpanel{min-height:19.5em}.pv-guess{min-height:27em}.pv-verdict{min-height:9em}}';
    document.head.appendChild(s);
  }

  PG.register('privacy', function (body, api) {
    const Q = api.params;
    const num = (v, lo, hi, d) => { const x = +v; return v != null && v !== '' && isFinite(x) ? Math.max(lo, Math.min(hi, x)) : d; };
    const whole = (v, lo, hi, d) => Math.round(num(v, lo, hi, d));
    const near = (v, list, d) => { const x = num(v, -1e9, 1e9, d); return list.reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a)); };
    const st = {
      part: ['A', 'B', 'C'].includes(Q.p) ? Q.p : 'A', mx: MIXES.some(m => m[0] === Q.mx) ? Q.mx : 'classic',
      eps: near(Q.e, EPS, 1), dA: whole(Q.d, 2, 8, 5), who: whole(Q.who, 0, A.PEOPLE.length - 1, 0), real: Q.in !== '0', sa: whole(Q.sa, 1, 999, 4), kn: near(Q.k, KS, KMAX),
      h: Math.round(num(Q.h, 0, 1, 1) * 10) / 10, ea: near(Q.ea, A.STEPS, 1), eb: near(Q.eb, A.STEPS, 100), wa: Q.wa !== '0', wb: Q.wb !== '0', sh: Q.sh === 'A' ? 'A' : 'B', cur: Q.cv === 'acc' ? 'acc' : 'gap',
      n: near(Q.n, NS, A.SET.n), q: near(Q.q, QS, A.SET.q), sg: near(Q.sg, SIG, A.SET.sigma), C: near(Q.C, CS, A.SET.C), dC: whole(Q.dc, 3, 8, 4), sc: whole(Q.sc, 1, 999, 1), mv: Q.mv === 'loss' ? 'loss' : 'roc',
      scn: null, sv: -1, shown: {},   // the scenario, its version (-1: settings changed by hand) and the versions seen so far
      rev: -1, guess: null, gObj: null, scored: false, score: { A: [0, 0], B: [0, 0], C: [0, 0] }, gq: { A: 0, B: 0, C: 0 }
    };
    { const s0 = A.scenario(Q.sn); if (s0 && s0.part === st.part) { st.scn = s0.key; st.sv = s0.variants.findIndex(v => v.key === Q.sv); } }
    let scBar = null, dead = false, playT = 0, replayT = 0;
    // Classic opens before the run (instructor, Dec 2026): no results until Release, Train or Step. New data, another part or scenario
    // and Reset go back to that. seen: a run has reached its end, and from then on a setting shows its finished run at once
    let seen = !!api.finished;
    const fresh = () => st.mx === 'classic' && !seen, wait = () => fresh() && !({ A: k, B: rd, C: t }[st.part]);
    const startOver = () => { seen = !!api.finished; if (!seen) st.shown = {}; };
    const ended = () => { if (fresh() && (st.part === 'A' ? k >= openA() : finished())) { seen = true; paintScen(); } };
    const wipe = () => { seen = false; st.shown = {}; toStart(); paintScen(); };   // Reset
    let U = null, Z = null, RA = null, k = KOPEN;                       // Part A: uniforms, normal quantiles, releases, releases shown
    let S = null, FA = null, FB = null, rd = ROUNDS, planeC = null;     // Part B: setup, the two runs, round shown, cached loss grid
    let D = null, P = null, K = null, t = TC, evC = {}, luck = 0, luckN = 0;   // Part C: data, runs, accountant, step shown, cached results
    const cnt = () => A.counts(st.who), who = () => A.PEOPLE[st.who][0], delta = () => Math.pow(10, -st.dA), deltaC = () => Math.pow(10, -st.dC);

    /* ---------- layout and rail ---------- */
    const L = PG.layout(body), grow = PG.grow(body, { stick: st.mx === 'classic' }), modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    body.classList.add('pv-lab');
    const gPart = PG.ui.group(L.rail, 'Part', { lead: true });
    const segPart = PG.ui.seg(gPart, { label: '', value: st.part, options: [['A', 'A · Noise', 'One count, noise, and a privacy budget'], ['B', 'B · Federated', 'Average models, not data'], ['C', 'C · Private training', 'Clip, add noise, and count the budget']], onChange: v => setPart(v) });
    const partNote = PG.ui.note(gPart, '', 'pv-n2');
    const guard = f => () => { if (st.mx === 'guess' && st.guess == null) { guessNudge(); return false; } return f(); };
    const vis = () => !!L.stage.offsetParent, sl = (g, label, list, val, on, fmt, live) => PG.ui.slider(g, { label, min: 0, max: list.length - 1, value: val, map: i => list[i], unmap: v => list.indexOf(v), fmt: fmt || String, [live ? 'onInput' : 'onChange']: on });

    /* Part A */
    const gRunA = PG.ui.group(L.rail, 'Run · release again and again', { run: true });
    const capA = () => (st.mx === 'guess' ? 100 : st.kn), openA = () => Math.min(KOPEN, capA());
    const runA = PG.runner(gRunA, { playLabel: 'Release', speeds: [['Slow', 0.1], ['Normal', 1], ['Fast', 6]], speed: 1,
      step: guard(() => { if (k >= capA()) k = 0; k++; return k < capA(); }), reset: wipe, toEnd: guard(() => { k = k < openA() ? openA() : capA(); }),
      draw: () => { ended(); refreshA(); if (st.mx === 'guess' && k >= 100) reveal(); }, visible: vis });
    const metA = PG.ui.metrics(gRunA, ['Releases k', 'Budget k·ε', 'Noise left A', 'Noise left B']);
    const gEps = PG.ui.group(L.rail, 'Privacy budget per release');
    const ctl = {};   // the controls a scenario sets, by link key
    ctl.e = sl(gEps, 'Epsilon ε', EPS, st.eps, v => { st.eps = v; changedA(); }, null, true);
    ctl.d = PG.ui.slider(gEps, { label: 'Delta δ (Gaussian only)', min: 2, max: 8, value: st.dA, fmt: dTxt, onInput: v => { st.dA = v; changedA(); } });
    ctl.k = sl(gEps, 'Stop after releases', KS, st.kn, v => { st.kn = v; k = fresh() ? 0 : openA(); changedA(); }, int);
    const noteE = PG.ui.note(gEps, '', 'pv-n2');
    const gA = PG.ui.group(L.rail, 'Laplace noise', { ab: 'A', color: 'blue' }), noteA = PG.ui.note(gA, '', 'pv-n2');
    const gB = PG.ui.group(L.rail, 'Gaussian noise', { ab: 'B', color: 'purple' }), noteB = PG.ui.note(gB, '', 'pv-n2');
    const gWho = PG.ui.group(L.rail, 'The one person');
    const selWho = PG.ui.select(gWho, { label: 'Person in question', value: String(st.who), options: A.PEOPLE.map((p, i) => [String(i), `${p[0]} (${p[1] ? 'yes' : 'no'})`]), onChange: v => { st.who = +v; changedA(); } });
    const segReal = PG.ui.seg(gWho, { label: 'The real table', value: st.real ? 'in' : 'out', options: [['in', 'has them'], ['out', 'does not']], onChange: v => { st.real = v === 'in'; changedA(); } });
    PG.ui.buttons(gWho, [{ label: 'New random numbers', title: 'Draw other noise; A and B always share the same random numbers', onClick: () => { st.sa = st.sa % 999 + 1; seedA(); changedA(true); } }]);
    PG.ui.note(gWho, 'The attacker only sees releases from the real table.');

    /* Part B */
    const gRunB = PG.ui.group(L.rail, 'Run · train in rounds', { run: true });
    const runB = PG.runner(gRunB, { playLabel: 'Train', speeds: [['Slow', 0.03], ['Normal', 0.12], ['Fast', 0.5]], speed: 1,
      step: guard(() => { if (rd >= ROUNDS) rd = 0; rd++; return rd < ROUNDS; }), reset: wipe, toEnd: guard(() => { rd = ROUNDS; }),
      draw: () => { ended(); refreshB(); if (st.mx === 'guess' && rd >= ROUNDS) reveal(); }, visible: vis });
    const metB = PG.ui.metrics(gRunB, ['Accuracy A', 'Accuracy B', 'Pooled training']);
    const noteLeak = PG.ui.note(gRunB, 'This alone gives <b>no differential privacy</b>; updates can leak records.', 'pv-warn');
    const gH = PG.ui.group(L.rail, 'Clients');
    PG.ui.slider(gH, { label: 'How different (non-IID) h', min: 0, max: 1, step: 0.1, value: st.h, fmt: v => v.toFixed(1), onChange: v => { st.h = v; changedB(true); } });
    PG.ui.note(gH, 'IID: independent, identically distributed. At h = 1 each has about 95% one class.', 'pv-n2');
    const fedGrp = (ab, color, ek, wk) => {
      const g = PG.ui.group(L.rail, 'Run ' + ab, { ab, color });
      sl(g, 'Local steps per round', A.STEPS, st[ek], v => { st[ek] = v; changedB(); });
      PG.ui.seg(g, { label: 'Average', value: st[wk] ? '1' : '0', options: [['1', 'by data size', 'Weight n_k / n'], ['0', 'equal', 'Weight 1/4 for every client']], onChange: v => { st[wk] = v === '1'; changedB(); } });
      return [g, PG.ui.note(g, '', 'pv-n2')];
    };
    const [gBA, noteBA] = fedGrp('A', 'blue', 'ea', 'wa'), [gBB, noteBB] = fedGrp('B', 'purple', 'eb', 'wb');
    const gSh = PG.ui.group(L.rail, 'Show the client models of');
    PG.ui.seg(gSh, { label: '', value: st.sh, options: [['A', 'Run A'], ['B', 'Run B']], onChange: v => { st.sh = v; save(); refreshB(); } });

    /* Part C */
    const gRunC = PG.ui.group(L.rail, 'Run · train both models', { run: true });
    const runC = PG.runner(gRunC, { playLabel: 'Train', speeds: [['Slow', 0.06], ['Normal', 0.5], ['Fast', 2]], speed: 1,
      step: guard(() => { if (t >= TC) t = 0; t++; return t < TC; }), reset: wipe, toEnd: guard(() => { t = TC; }),
      draw: () => { ended(); refreshC(); if (st.mx === 'guess' && t >= TC) reveal(); }, visible: vis });
    const metC = PG.ui.metrics(gRunC, ['ε spent (B)', 'Attack edge A', 'Attack edge B', 'By luck']);
    const gCA = PG.ui.group(L.rail, 'Plain training', { ab: 'A', color: 'blue' }), noteCA = PG.ui.note(gCA, '', 'pv-n2');
    const gCB = PG.ui.group(L.rail, 'Private training', { ab: 'B', color: 'purple' });
    ctl.sg = sl(gCB, 'Noise multiplier σ', SIG, st.sg, v => { st.sg = v; changedC(); });
    ctl.C = sl(gCB, 'Clipping length C', CS, st.C, v => { st.C = v; changedC(); });
    const noteCB = PG.ui.note(gCB, '', 'pv-n2');
    const gCS = PG.ui.group(L.rail, 'Data and accounting');
    ctl.n = sl(gCS, 'Made-up people in training n', NS, st.n, v => { st.n = v; dataC(); changedC(true); });
    ctl.q = sl(gCS, 'Sampling rate q', QS, st.q, v => { st.q = v; changedC(); });
    ctl.dc = PG.ui.slider(gCS, { label: 'Delta δ', min: 3, max: 8, value: st.dC, fmt: dTxt, onChange: v => { st.dC = v; changedC(); } });
    PG.ui.buttons(gCS, [{ label: 'New people', title: 'Draw other made-up people and train both models again', onClick: () => { st.sc = st.sc % 999 + 1; dataC(); changedC(true); } }]);
    PG.ui.note(gCS, 'ε is an upper bound for one run. Tuning on private data costs budget too.', 'pv-n2');

    const groups = { A: [gRunA, gEps, gA, gB, gWho], B: [gRunB, gH, gBA, gBB, gSh], C: [gRunC, gCA, gCB, gCS] };
    const runs = { A: runA, B: runB, C: runC };

    /* ---------- the numbers ---------- */
    function seedA() { U = A.uniforms(KMAX, st.sa); Z = { with: U.with.map(A.ppf), without: U.without.map(A.ppf) }; }
    function buildA() {
      const c = cnt(), side = st.real ? 'with' : 'without';
      const mk = mech => {
        const s = A.scaleOf(mech, st.eps, delta()), xs = w => (mech === 'lap' ? U[w].map(u => A.release('lap', s, c[w], u)) : Z[w].map(z => c[w] + s * z));
        const o = { mech, s, sd: A.sdOf(mech, s), with: xs('with'), without: xs('without') };
        o.seen = o[side]; o.avg = A.running(o.seen); let l = 0; o.llr = o.seen.map(x => (l += A.logRatio(mech, s, x, c.with, c.without)));
        return o;
      };
      RA = { c, A: mk('lap'), B: mk('gauss') };
      // wide enough to show where the Gaussian ratio passes e^ε
      RA.half = Math.max(3, 4 * RA.A.sd, 1.14 * st.eps * RA.B.s * RA.B.s) + 0.5; RA.x0 = c.with - 0.5 - RA.half; RA.x1 = c.with - 0.5 + RA.half;
      RA.exact = []; for (let i = 0; i <= 24; i++) { const kk = Math.pow(10, i / 8); RA.exact.push([kk, A.gaussEps(Math.sqrt(kk) / RA.B.s, delta())]); }
    }
    const postOf = (o, kk) => (kk ? A.posterior(o.llr[kk - 1]) : 0.5);
    function buildB() { if (!S || S.h !== st.h) S = A.fedSetup(st.h); FA = A.fedRun(S, st.ea, st.wa, ROUNDS); FB = A.fedRun(S, st.eb, st.wb, ROUNDS); planeC = null; }
    function dataC() { D = A.makeC(st.n, st.sc); if (luckN !== st.n) { luck = A.chanceAdv(st.n, A.SET.m, 120, 1); luckN = st.n; } }
    function buildC() { P = A.pairC(D, { q: st.q, sigma: st.sg, C: st.C, seed: st.sc }); K = A.accountant(st.q, st.sg, deltaC()); evC = {}; }
    const evalC = i => evC[i] || (evC[i] = { A: A.attack(D, P.A.W[i]), B: A.attack(D, P.B.W[i]) });
    const epsC = i => K.at(i);

    /* ---------- refresh ---------- */
    // neu: new data. Before the end of the first run, a setting starts the training over too; releases are single answers and stay
    const back = neu => { if (neu) startOver(); if (fresh() && (neu || st.part !== 'A')) toStart(); };
    function changedA(neu) { runA.stop(); back(neu); buildA(); guessReset(); selWho.set(String(st.who), true); segReal.set(st.real ? 'in' : 'out', true); save(); refreshA(); }
    function changedB(neu) { runB.stop(); back(neu); buildB(); guessReset(); save(); refreshB(); }
    function changedC(neu) { runC.stop(); back(neu); buildC(); guessReset(); save(); refreshC(); }
    const paintAll = p => { if (st.part !== p) return false; drawAll(); insp.refresh(); if (st.mx === 'pipe') paintDiag(); return true; };
    function refreshA() {
      if (st.part !== 'A' || !RA) return;
      const a = RA.A, b = RA.B, kk = Math.max(1, k), cl = A.classicSigma(st.eps, delta());
      metA.set(int(k), F(k * st.eps, k * st.eps < 10 ? 1 : 0), k ? '±' + F(a.sd / Math.sqrt(kk), 2) : '–', k ? '±' + F(b.sd / Math.sqrt(kk), 2) : '–');
      runA.info(k ? `${int(k)} release${k === 1 ? '' : 's'}, one count` : 'Nothing released yet.');
      noteE.textContent = `No output is over ${F(Math.exp(st.eps), Math.exp(st.eps) > 100 ? 0 : 2)} times as likely with ${who()} as without (Laplace).`;
      noteA.textContent = `b = 1/ε = ${F(a.s, 2)}. The bound holds for every output.`;
      noteB.textContent = `σ = ${F(b.s, 2)} (classic: ${F(cl, 2)}${A.gaussDelta(st.eps, 1 / cl) > delta() ? ', too small' : ''}). The bound can fail; δ limits it.`;
      paintAll('A');
    }
    function refreshB() {
      if (st.part !== 'B' || !FA) return;
      const a = FA.hist[rd], b = FB.hist[rd];
      if (wait()) metB.set('–', '–', '–'); else metB.set(F(a.acc, 3), F(b.acc, 3), F(S.cenAcc, 3));
      runB.info(rd ? `Round ${rd} of ${ROUNDS}` : 'Round 0: all weights are 0.');
      const line = (q, e) => (rd ? `Loss above pooled training ${gapT(q)}, client drift ${F(q.drift, 2)}.` : `${e} step${e === 1 ? '' : 's'} on each client, then one average.`);
      noteBA.textContent = line(a, st.ea); noteBB.textContent = line(b, st.eb);
      paintAll('B');
    }
    function refreshC() {
      if (st.part !== 'C' || !P) return;
      const e = evalC(t), ep = epsC(t);
      if (wait()) metC.set('–', '–', '–', '–'); else metC.set(eTxt(ep.eps), F(e.A.R.adv, 2), F(e.B.R.adv, 2), F(luck, 2));
      runC.info(t ? `Step ${t} of ${TC}` : 'Step 0: both models start at 0.');
      const right = q => `Right on ${pct(q.E.mem.acc)} of its training people, ${pct(q.E.non.acc)} of new ones.`;
      noteCA.textContent = right(e.A); noteCB.textContent = right(e.B) + (st.sg ? '' : ' No noise: ε = ∞.'); noteCA.style.visibility = noteCB.style.visibility = wait() ? 'hidden' : '';   // written, not shown: the rail keeps its height
      paintAll('C');
    }
    const refresh = () => ({ A: refreshA, B: refreshB, C: refreshC }[st.part])();
    function ensure() { if (st.part === 'A' && !RA) { seedA(); buildA(); } if (st.part === 'B' && !FA) buildB(); if (st.part === 'C' && !P) { dataC(); buildC(); } }
    const toStart = () => { if (st.part === 'A') k = 0; else if (st.part === 'B') rd = 0; else t = 0; };
    const toOpen = () => { if (st.part === 'A') k = openA(); else if (st.part === 'B') rd = ROUNDS; else t = TC; };
    const finished = () => (st.part === 'A' ? k >= 100 : st.part === 'B' ? rd >= ROUNDS : t >= TC);

    /* ---------- part and mode ---------- */
    const NOTES = { A: 'Publish a count without revealing who is in it: add noise, and count what each answer costs.', B: 'Four clients train on their own data; a server averages their weights.', C: 'Differentially private stochastic gradient descent (DP-SGD) against plain training.' };
    function syncPart() { segPart.set(st.part, true); Object.keys(groups).forEach(p => groups[p].forEach(g => (g.hidden = p !== st.part))); partNote.textContent = NOTES[st.part]; }
    function stopReplay() { clearInterval(replayT); replayT = 0; }
    function stopAll() { runA.stop(); runB.stop(); runC.stop(); clearTimeout(playT); stopReplay(); }
    function setPart(v) { if (v === st.part) return; stopAll(); startOver(); st.part = v; enter(); }
    function setMix(v) { stopAll(); st.mx = v; modeBar.set(v); grow.stick(v === 'classic'); enter(); }
    function enter() {
      st.rev = -1; st.guess = null; ensure(); if (fresh()) st.shown = {}; if (st.mx === 'guess' || fresh()) toStart(); else toOpen();
      syncPart(); buildStage(); insp.pin(null); save(); refresh(); paintDiag();
    }

    /* ---------- scenarios: ready-made settings with a few versions; the board keeps the result of every version seen ---------- */
    const curS = () => (st.scn ? A.scenario(st.scn) : null), sid = (s, i) => [s.key, i, s.part === 'A' ? st.sa : st.sc].join(':'), RES = {}, SK = { e: 'eps', d: 'dA', who: 'who', k: 'kn', n: 'n', q: 'q', sg: 'sg', C: 'C', dc: 'dC', mv: 'mv' };
    const resOf = (s, i) => RES[sid(s, i)] || (RES[sid(s, i)] = A.scenarioResult(s, i, { sa: st.sa, sc: st.sc }));
    const params = () => ({ p: st.part, e: st.eps, d: st.dA, who: st.who, in: st.real ? 1 : 0, k: st.kn, n: st.n, q: st.q, sg: st.sg, C: st.C, dc: st.dC });
    function resText(s, i) {
      if (st.mx === 'guess') return 'guess first'; if (!st.shown[s.key + i]) return 'not run yet';
      const r = resOf(s, i); if (r.part === 'A') return s.key !== 'many' ? `noise ±${F(r.mech === 'gauss' ? r.sd : r.left, r.left < 10 ? 2 : 1)}` : `±${F(r.left, r.left < 10 ? 2 : 1)}, max ${r.limit > 0.995 ? '~100%' : pct(r.limit)}`;
      return s.key === 'attack' ? `edge ${F(r.edge, 2)}` : s.key === 'clip' || s.key === 'people' ? `${pct(r.acc)} right` : `${pct(r.acc)}, ε ${eTxt(r.eps)}`;
    }
    // a small picture of the published number (or of the average of k): with Ana filled, without Ana dashed
    function bells(r) {
      const x0 = r.mech === 'gauss' ? -9.5 : -0.5, x1 = 11 - x0, W = 400, H = 40, f = (x, c) => (r.mech === 'gauss' ? A.density('gauss', r.scale, x, c) : A.meanDensity(r.scale, r.k, x, c)), top = f(6, 6) * 1.08;
      const cur = c => { const p = []; for (let i = 0; i <= 200; i++) p.push(x0 + (x1 - x0) * i / 200); p.push(c); p.sort((a, b) => a - b); return p.map(x => `${(W * (x - x0) / (x1 - x0)).toFixed(1)},${(H - 1 - (H - 3) * f(x, c) / top).toFixed(1)}`).join(' '); };
      return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true"><polygon points="0,${H} ${cur(6)} ${W},${H}" fill="var(--p-teal)" fill-opacity=".22"/><polyline points="${cur(6)}" fill="none" stroke="var(--p-teal)" stroke-width="2" vector-effect="non-scaling-stroke"/><polyline points="${cur(5)}" fill="none" stroke="var(--p-orange)" stroke-width="2" stroke-dasharray="6 4" vector-effect="non-scaling-stroke"/></svg>`;
    }
    const meter = (v, max, tick, color, txt, cls) => `<span class="pv-me ${cls || ''}" style="--k:${C0(color)}"><i><s style="width:${Math.min(100, 100 * v / max)}%"></s><u style="left:${Math.min(99, 100 * tick / max)}%"></u></i><b>${txt}</b></span>`;
    function boardRow(s, v, i) {
      const on = st.shown[s.key + i], wt = `<span class="wt">${i === st.sv ? `Not run yet: press ${s.part === 'A' ? 'Release' : 'Train'}.` : 'Click to see this version.'}</span>`; let h = wt + (s.part === 'A' ? '<span></span>' : '<span></span><span></span>');
      if (on) {
        const r = resOf(s, i);
        if (r.part === 'A') h = `${bells(r)}<span class="re"><b>noise ±${F(r.mech === 'gauss' ? r.sd : r.left, 2)}${r.k > 1 && r.mech === 'lap' ? ' in the average' : ''}</b><small>${r.mech === 'gauss' ? `Laplace: ±${F(Math.SQRT2 / r.eps, 2)}` : `attacker ${sure(r.sure)} sure${r.limit > 0.999 ? '' : `, limit ${sure(r.limit)}`}`}</small></span>`;
        else h = meter(r.acc, 1, r.plain.acc, 'teal', pct(r.acc)) + meter(r.edge, 0.6, chance(A.scenarioSet(s, i).n), 'rose', F(r.edge, 2), 'ha') + `<span class="re">ε ${eTxt(r.eps)}</span>`;
      }
      return `<button type="button" class="pv-bv${i === st.sv ? ' on' : ''}" data-sv="${i}" style="--c:${C0(PG.SCN_COL[i])}"><span>${esc(v.name)}</span>${h}</button>`;
    }
    const LUCK = {}, chance = n => LUCK[n] || (LUCK[n] = A.chanceAdv(n, A.SET.m, 120, 1));   // the attacker's edge by luck alone
    const board = document.createElement('div'); board.className = 'pv-board'; board.hidden = true;
    // Guess first hides the board: it would give the answer away
    function paintBoard() {
      const s = curS(), on = !!s && st.mx !== 'guess'; board.hidden = !on; L.stage.classList.toggle('pv-sc', on); if (!on) return;
      board.classList.toggle('pv-c', s.part === 'C');
      const hd = s.part === 'A' ? `<b>${s.mech === 'gauss' ? 'One release of B' : 'All versions'}</b><span>${s.mech === 'gauss' ? 'Teal: with Ana. Orange, dashed: without Ana.' : 'The published number, or the average. Teal: with Ana. Dashed: without.'}</span><span>${s.mech === 'gauss' ? 'Standard deviation' : 'Laplace noise (A)'}</span>`
        : '<b>Private model (B)</b><span>Right on new people. Dots: plain training.</span><span>The attacker’s edge. Dots: by luck.</span><span>Budget</span>';
      const h = `<div class="pv-hd">${hd}</div>` + s.variants.map((v, i) => boardRow(s, v, i)).join(''); if (board.dataset.h !== h) { board.innerHTML = h; board.dataset.h = h; }
    }
    board.addEventListener('click', e => { const b = e.target.closest('[data-sv]'); if (b) applyScen(st.scn, +b.dataset.sv); });
    function paintScen() { const s = curS(); if (s && st.sv >= 0 && st.mx !== 'guess' && !fresh()) st.shown[s.key + st.sv] = 1; if (scBar) { scBar.paint(); if (s) scBar.results(i => resText(s, i)); } paintBoard(); }
    function applyScen(key, i) {
      const s = A.scenario(key); if (!s) return; const o = A.scenarioSet(s, i);
      stopAll(); if (st.scn !== key) startOver(); Object.keys(SK).forEach(q => { if (o[q] != null) { st[SK[q]] = o[q]; if (ctl[q]) ctl[q].set(o[q], true); } }); if (s.part === 'A') st.real = true;
      st.scn = key; st.sv = i; const same = st.part === s.part && cv.length; st.part = s.part;
      if (s.part === 'A') { if (!U) seedA(); buildA(); selWho.set(String(st.who), true); segReal.set('in', true); } else { if (!D || D.n !== st.n) dataC(); buildC(); }
      if (same && st.mx !== 'guess') { if (fresh()) toStart(); else toOpen(); st.rev = -1; if (segMv) segMv.set(st.mv, true); insp.pin(null); save(); refresh(); paintDiag(); } else enter();
    }
    function leaveScen() { stopAll(); st.scn = null; st.sv = -1; startOver(); if (fresh()) toStart(); save(); refresh(); }
    // which version do the settings match? Another part ends the scenario
    function matchScen() {
      const s = curS(); if (!s) return;
      const m = PG.matchScenario(s, params(), { set: A.scenarioSet, keys: A.scenarioKeys(s), data: ['p'], cur: st.sv });
      if (m == null) { st.scn = null; st.sv = -1; } else st.sv = m;
    }
    function compareAll() { const s = curS(); if (!s) return; if (st.mx === 'guess') setMix('classic'); const first = fresh(); seen = true; s.variants.forEach((_, i) => { st.shown[s.key + i] = 1; }); if (st.sv < 0 || first) applyScen(st.scn, Math.max(0, st.sv)); else paintScen(); }

    /* ---------- stage ---------- */
    let segMv = null;
    let cv = [], diag = null, offs = [];
    const DEFS = {
      A: [['The made-up table', 'pv-wide pv-strip', drawTable], ['Laplace releases', '', () => drawDist(1, 'A')], ['Gaussian releases', '', () => drawDist(2, 'B')], ['The attacker’s average', '', drawAvg], ['Noise and budget against the number of releases', '', drawBud]],
      B: [['Weights of the models', '', drawPlane], ['The clients’ data and the decision lines', '', drawMap], ['The four clients', '', drawClients], ['Progress over the rounds', '', drawRounds]],
      C: [['Per-example gradients of one step', '', drawGrads], ['Membership attack', '', drawAttack], ['Accuracy over the steps', '', drawAcc], ['Epsilon after each step', '', drawEps]]
    };
    function buildStage() {
      offs.forEach(f => f()); offs = [];
      [...L.stage.children].forEach(c => c.remove());
      L.stage.className = 'pg-stage ' + (st.mx === 'classic' ? 'pv-stage' : 'pv-mix') + (st.part === 'A' ? ' pv-a' : '');
      L.stage.appendChild(board); paintBoard();
      cv = DEFS[st.part].map(d => PG.canvas(L.stage, { label: d[0], cls: d[1] }));
      const sw = (c, val, opts, on) => { const g = PG.ui.seg(c.wrap, { label: '', value: val, options: opts, onChange: on }); g.el.classList.add('pv-sw'); return g; };
      if (st.part === 'B') sw(cv[3], st.cur, [['gap', 'Loss'], ['acc', 'Accuracy']], v => { st.cur = v; save(); drawAll(); insp.refresh(); });
      segMv = null; if (st.part === 'C') segMv = sw(cv[1], st.mv, [['roc', 'Curve'], ['loss', 'Losses']], v => { st.mv = v; save(); insp.pin(null); drawAll(); });
      diag = null;
      if (st.mx !== 'classic') {
        diag = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => { if (st.mx === 'pipe') insp.hover(id && id.startsWith('pv') ? { kind: 'box', id: id.slice(2) } : null); } });
        diag.addEventListener('click', onPanelBtn);
      }
      cv.forEach((c, j) => {
        offs.push(PG.pointer(c.el, { hover: p => { insp.hover(pick(j, p)); drawAll(); }, leave: () => { insp.hover(null); drawAll(); }, click: p => {
          const s = pick(j, p); if (s && s.kind === 'per') { if (s.i === st.who) st.real = !st.real; else st.who = s.i; changedA(); insp.pin(s); return; } insp.toggle(s); drawAll(); } }));
        PG.keys(c.el);
        const kd = e => onKey(j, e); c.el.addEventListener('keydown', kd); offs.push(() => c.el.removeEventListener('keydown', kd));
      });
    }
    function drawAll() { if (cv.length && cv[0].visible()) DEFS[st.part].forEach(d => d[2]()); }

    /* ---------- drawing helpers ---------- */
    const line = (ctx, pts, color, w, dash) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); ctx.restore(); };
    const axes = (ctx, C, b) => line(ctx, [[b.l, b.t], [b.l, b.b], [b.r, b.b]], C.line, 1);
    const tw = (ctx, C, s, size) => { ctx.font = `600 ${size}px ${C.font}`; return ctx.measureText(s).width; };
    function hatch(ctx, x, y, w, h, color) { if (w <= 0 || h <= 0) return; ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip(); ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.beginPath(); for (let u = x - h; u < x + w; u += 5) { ctx.moveTo(u, y + h); ctx.lineTo(u + h, y); } ctx.stroke(); ctx.restore(); }
    const rbox = (ctx, x, y, w, h, r) => { const q = Math.max(0, Math.min(r, w / 2, h / 2)); ctx.beginPath(); ctx.moveTo(x + q, y); ctx.arcTo(x + w, y, x + w, y + h, q); ctx.arcTo(x + w, y + h, x, y + h, q); ctx.arcTo(x, y + h, x, y, q); ctx.arcTo(x, y, x + w, y, q); ctx.closePath(); };
    const niceStep = r => { const p = Math.pow(10, Math.floor(Math.log10(r))); return [1, 2, 5, 10].map(m => m * p).find(s => r / s <= 1.0001) || 10 * p; };
    function mark(ctx, x, y, r, sh, fill, stroke, lw) { if (sh < 3) { PG.marker(ctx, x, y, r, sh, fill, stroke, lw); return; } ctx.beginPath(); ctx.moveTo(x, y - r * 1.25); ctx.lineTo(x + r * 1.25, y); ctx.lineTo(x, y + r * 1.25); ctx.lineTo(x - r * 1.25, y); ctx.closePath(); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1.4; ctx.stroke(); } }
    const star = (ctx, x, y, r, fill, stroke) => { ctx.beginPath(); for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, q = i % 2 ? r * 0.45 : r; ctx[i ? 'lineTo' : 'moveTo'](x + q * Math.cos(a), y + q * Math.sin(a)); } ctx.closePath(); ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = stroke; ctx.lineWidth = 1.2; ctx.stroke(); };
    const start = j => { const c = cv[j], f = c.fit(); f.ctx.clearRect(0, 0, f.w, f.h); return { c, ctx: f.ctx, w: f.w, h: f.h, C: PG.col() }; };
    const D11 = [7, 4];
    const tag = (g, x, y) => { if (wait()) PG.waitTag(g.ctx, st.part === 'A' ? ['Nothing released yet: press Release', 'Press Release'] : ['Not trained yet: press Train', 'Press Train'], x, y, g.C); };

    /* ---------- Part A pictures ---------- */
    function drawTable() {
      const { c, ctx, w, h, C } = start(0), n = A.PEOPLE.length, two = w < 520, per = two ? 5 : n, rows = two ? 2 : 1, side = two ? 0 : 156, top = 24, low = two && h < 130, bot = low ? 20 : two ? 38 : 8;
      // low: a wide, short box (iPad sideways, small laptop): name and answer share a line, and so do the three labels below
      const cw = (w - 16 - side) / per, chh = (h - top - bot) / rows - (two ? 5 : 0), sel = insp.active(), cells = [];
      PG.text(ctx, w < 520 ? 'Made-up table: hurt at work?' : 'Made-up table: “Have you been hurt at work?” Click a person.', 9, 13, { C, size: 11.5, color: C.ink2 });
      A.PEOPLE.forEach((p, i) => {
        const x = 8 + (i % per) * cw, y = top + Math.floor(i / per) * (chh + 5), me = i === st.who, on = me || (sel && sel.kind === 'per' && sel.i === i), gone = me && !st.real;
        ctx.fillStyle = p[1] ? PG.rgba(C.slate, 0.2) : C.surface; ctx.strokeStyle = me ? C.ink : C.line; ctx.lineWidth = me ? 2.4 : on ? 2 : 1;
        ctx.save(); if (gone) { ctx.setLineDash([4, 3]); ctx.fillStyle = C.surface; } rbox(ctx, x + 2, y, cw - 4, chh, 6); ctx.fill(); ctx.stroke(); ctx.restore();
        PG.text(ctx, p[0], low ? x + 9 : x + cw / 2, y + chh * (low ? 0.53 : 0.32), { C, size: 12, bold: me, align: low ? 'left' : 'center', color: gone ? C.ink2 : C.ink });
        PG.text(ctx, gone ? (low || cw < 56 ? 'out' : 'left out') : p[1] ? 'yes' : 'no', low ? x + cw - 9 : x + cw / 2, y + chh * (low ? 0.53 : 0.72), { C, size: 12, bold: !!p[1], align: low ? 'right' : 'center', color: p[1] && !gone ? C.ink : C.ink2 });
        cells.push([x, y, cw, chh, i]);
      });
      const lab = (key, x, y) => { const isW = key === 'with', real = isW === st.real; PG.marker(ctx, x, y, 5, isW ? 0 : 1, isW ? C.teal : C.surface, isW ? C.teal : C.orange, 2); PG.text(ctx, `${key} ${who()}: ${RA.c[key]} yes`, x + 11, y, { C, size: 12.5, bold: real, color: C.ink }); };
      if (low) { lab('with', 16, h - 10); lab('without', 16 + 0.33 * w, h - 10); PG.text(ctx, `real: ${st.real ? 'with' : 'without'} ${who()}`, w - 10, h - 10, { C, size: 11, align: 'right', color: C.ink2 }); }
      else if (two) { lab('with', 16, h - 26); lab('without', w / 2 + 6, h - 26); PG.text(ctx, `real table: ${st.real ? 'with' : 'without'} ${who()}`, 10, h - 9, { C, size: 11, color: C.ink2 }); }
      else { const x = w - side + 12; lab('with', x, top + 8); lab('without', x, top + 29); PG.text(ctx, `real: ${st.real ? 'with' : 'without'}`, x + 11, top + 48, { C, size: 11, color: C.ink2 }); }
      c.map = { cells };
      c.el.setAttribute('aria-label', `Made-up table of ten people and a yes or no answer. The person in question is ${who()}, who answered ${RA.c.answer ? 'yes' : 'no'}; the count is ${RA.c.with} with ${who()} and ${RA.c.without} without. Arrow keys choose a person, Enter switches the real table.`);
    }
    function drawDist(j, ab) {
      { const C = PG.col(); PG.key(cv[j]).set([{ s: 2, r: 5.4, fill: C.ink, t: 'latest release' }, { s: 1, r: 5.2, fill: PG.rgba(C.slate, 0.35), t: 'releases so far' }, { s: 'l', stroke: C.slate, lw: 2, t: 'what to expect' }]); }
      const { c, ctx, w, h, C } = start(j), o = RA[ab], col = ab === 'A' ? C.blue : C.purple, dash = ab === 'A' ? [] : D11, cc = RA.c;
      const b = { l: 46, r: w - 10, t: 50, b: Math.round(h * 0.6) }, q = { t: b.b + 38, b: h - 22 };
      const X = v => b.l + (b.r - b.l) * (v - RA.x0) / (RA.x1 - RA.x0), NB = Math.max(12, Math.min(70, Math.round((RA.x1 - RA.x0) / (0.5 * o.sd)))), bw = (RA.x1 - RA.x0) / NB, peak = A.density(o.mech, o.s, cc.with, cc.with), top = 1.3 * peak, Y = v => b.b - (b.b - b.t) * Math.min(1, v / top);
      PG.abBadge(ctx, ab, 9, 15, col, ab === 'A' ? `Laplace, b = ${F(o.s, 2)}` : `Gaussian, σ = ${F(o.s, 2)}`, { C, size: 12.5 });
      PG.marker(ctx, 15, 35, 4.5, 0, C.teal); PG.text(ctx, `with ${who()}`, 24, 35, { C, size: 11.5, color: C.ink });
      const lx = 38 + tw(ctx, C, `with ${who()}`, 11.5); PG.marker(ctx, lx, 35, 4, 1, C.surface, C.orange, 1.8); PG.text(ctx, `without ${who()}`, lx + 9, 35, { C, size: 11.5, color: C.ink });
      ctx.save(); ctx.beginPath(); ctx.rect(b.l, b.t - 4, b.r - b.l, b.b - b.t + 5); ctx.clip();
      const hist = xs => { const n = new Array(NB).fill(0); for (let i = 0; i < k; i++) { const u = Math.floor((xs[i] - RA.x0) / bw); if (u >= 0 && u < NB) n[u]++; } return n.map(v => v / (Math.max(1, k) * bw)); };
      if (k) {
        const hw = hist(o.with), ho = hist(o.without), step = v => { const p = [[X(RA.x0), b.b]]; v.forEach((d, i) => { p.push([X(RA.x0 + i * bw), Y(d)], [X(RA.x0 + (i + 1) * bw), Y(d)]); }); p.push([b.r, b.b]); return p; };
        hw.forEach((d, i) => { if (d) { ctx.fillStyle = PG.rgba(C.teal, 0.3); ctx.fillRect(X(RA.x0 + i * bw), Y(d), (b.r - b.l) / NB, b.b - Y(d)); } });
        ho.forEach((d, i) => { if (d) hatch(ctx, X(RA.x0 + i * bw), Y(d), (b.r - b.l) / NB, b.b - Y(d), PG.rgba(C.orange, 0.55)); });
        line(ctx, step(hw), C.teal, 1); line(ctx, step(ho), C.orange, 1, [3, 2]);
      }
      const N = Math.max(80, Math.round((b.r - b.l) / 2)), cur = cnt0 => { const p = []; for (let i = 0; i <= N; i++) { const x = RA.x0 + (RA.x1 - RA.x0) * i / N; p.push([X(x), Y(A.density(o.mech, o.s, x, cnt0))]); } if (o.mech === 'lap') { p.push([X(cnt0), Y(peak)]); p.sort((m, n) => m[0] - n[0]); } return p; };
      line(ctx, cur(cc.without), C.orange, 2, [6, 3]); line(ctx, cur(cc.with), C.teal, 2);
      ctx.restore(); axes(ctx, C, b);
      if (!k) PG.text(ctx, 'curves: what to expect', b.r, b.t + 4, { C, size: 11, align: 'right', color: C.ink2 }); tag({ ctx, C }, (b.l + b.r) / 2, b.b - 18);
      // the ratio strip: log(density with / density without), with the bound ±ε
      const lim = 1.75 * st.eps, V = v => (q.t + q.b) / 2 - (q.b - q.t) / 2 * Math.max(-1, Math.min(1, v / lim)), e = Math.exp(st.eps), es = e < 1000 ? F(e, e < 10 ? 2 : 0) : 'e^ε';
      ctx.fillStyle = PG.rgba(C.good, 0.1); ctx.fillRect(b.l, V(st.eps), b.r - b.l, V(-st.eps) - V(st.eps));
      [st.eps, -st.eps].forEach(v => line(ctx, [[b.l, V(v)], [b.r, V(v)]], C.ink2, 1, [4, 3])); line(ctx, [[b.l, V(0)], [b.r, V(0)]], C.line, 1);
      const top1 = e < 1000 ? es + '×' : es;
      PG.text(ctx, top1, b.l - 5, V(st.eps), { C, size: 11, align: 'right', color: C.ink2 }); PG.text(ctx, '1×', b.l - 5, V(0), { C, size: 11, align: 'right', color: C.ink2 }); PG.text(ctx, '1/' + es, b.l - 5, V(-st.eps), { C, size: 11, align: 'right', color: C.ink2 });
      const rp = []; for (let i = 0; i <= N; i++) { const x = RA.x0 + (RA.x1 - RA.x0) * i / N; rp.push([X(x), V(A.logRatio(o.mech, o.s, x, cc.with, cc.without))]); }
      ctx.save(); ctx.beginPath(); ctx.rect(b.l, q.t, b.r - b.l, q.b - q.t); ctx.clip();
      if (o.mech === 'gauss' && cc.with !== cc.without) { const m = cc.with - 0.5, d = st.eps * o.s * o.s, xr = X(m + d), xl = X(m - d); [[xr, b.r - xr], [b.l, xl - b.l]].forEach(([x, ww]) => { if (ww > 0) { ctx.fillStyle = PG.rgba(C.rose, 0.16); ctx.fillRect(x, q.t, ww, q.b - q.t); hatch(ctx, x, q.t, ww, q.b - q.t, PG.rgba(C.rose, 0.5)); } }); }
      line(ctx, rp, col, 2.4, dash); ctx.restore();
      PG.text(ctx, w > 310 ? `times as likely with ${who()}` : 'with ÷ without', b.l, q.t - 9, { C, size: 11, bold: true, color: C.ink2 }); if (w > 250) PG.text(ctx, cc.with === cc.without ? 'always 1×' : ab === 'A' ? `never above ${top1}` : 'bound broken: striped', b.r, q.t - 9, { C, size: 11, align: 'right', color: C.ink2 });
      const stp = niceStep((RA.x1 - RA.x0) / 5); for (let v = Math.ceil(RA.x0 / stp) * stp; v <= RA.x1; v += stp) { const s = F(v, stp < 1 ? 1 : 0); if (X(v) > b.l + 6 && X(v) < b.r - 6) { PG.text(ctx, s, X(v), b.b + 11, { C, size: 11, align: 'center', color: C.ink2 }); PG.text(ctx, s, X(v), q.b + 11, { C, size: 11, align: 'center', color: C.ink2 }); } }
      if (k) { const x = o.seen[k - 1]; if (x > RA.x0 && x < RA.x1) { ctx.beginPath(); ctx.moveTo(X(x), b.b - 8); ctx.lineTo(X(x) - 5, b.b + 1); ctx.lineTo(X(x) + 5, b.b + 1); ctx.closePath(); ctx.fillStyle = C.ink; ctx.fill(); } }
      const sel = insp.active();
      if (sel && sel.kind === 'rel') { const x = Math.max(RA.x0, Math.min(RA.x1, sel.x)); line(ctx, [[X(x), b.t], [X(x), q.b]], C.ink, 1.2, [3, 3]); [['with', C.teal, 0], ['without', C.orange, 1]].forEach(([s, cl, sh]) => PG.marker(ctx, X(x), Y(A.density(o.mech, o.s, sel.x, cc[s])), 4.6, sh, cl, C.ink, 1.4)); mark(ctx, X(x), V(A.logRatio(o.mech, o.s, sel.x, cc.with, cc.without)), 4.6, 3, col, C.ink, 1.4); }
      c.map = { b: { l: b.l, r: b.r, t: b.t, b: q.b }, ix: px => RA.x0 + (px - b.l) / (b.r - b.l) * (RA.x1 - RA.x0) };
      c.el.setAttribute('aria-label', `${ab === 'A' ? 'Laplace' : 'Gaussian'} mechanism: distributions of the released count with ${who()} (true count ${cc.with}) and without (${cc.without}), ${k} releases from each. Below, how many times as likely each output is with ${who()}; dashed lines mark e to the epsilon. Arrow keys move along the outputs.`);
    }
    const LK = 3;   // log10(KMAX)
    const secret = () => st.mx === 'guess' && k < 100;   // before the guess is settled, draw nothing beyond the releases made
    function drawAvg() {
      const { c, ctx, w, h, C } = start(3), b = { l: 34, r: w - 12, t: 48, b: h - 26 }, cc = RA.c, mid = cc.with - 0.5, R = Math.max(1.5, 1.3 * RA.A.sd);
      const X = kk => b.l + (b.r - b.l) * Math.log10(Math.max(1, kk)) / LK, Y = v => b.b - (b.b - b.t) * (Math.max(mid - R, Math.min(mid + R, v)) - mid + R) / (2 * R), truth = st.real ? cc.with : cc.without;
      axes(ctx, C, b);
      const pa = postOf(RA.A, k), said = !k ? 'nothing seen yet' : cc.with === cc.without ? '50%, cannot tell' : `${sure(st.real ? pa : 1 - pa)} sure (A)`;
      PG.text(ctx, 'Attacker’s average of k releases', 9, 14, { C, size: 12, bold: true }); PG.text(ctx, `${st.real ? who() + ' is in' : who() + ' is not in'}: ${said}`, 9, 32, { C, size: 11.5, color: C.ink2 });
      const f = [], far = secret() ? k : KMAX; for (let i = 0; i <= 60 && far; i++) { const kk = Math.pow(far, i / 60); f.push([kk, RA.A.sd / Math.sqrt(kk)]); }
      ctx.beginPath(); f.forEach(([kk, s], i) => (i ? ctx.lineTo(X(kk), Y(truth + s)) : ctx.moveTo(X(kk), Y(truth + s)))); f.slice().reverse().forEach(([kk, s]) => ctx.lineTo(X(kk), Y(truth - s))); ctx.closePath(); ctx.fillStyle = PG.rgba(C.blue, 0.12); ctx.fill();
      line(ctx, [[b.l, Y(cc.with)], [b.r, Y(cc.with)]], C.teal, 1.5); if (cc.with !== cc.without) line(ctx, [[b.l, Y(cc.without)], [b.r, Y(cc.without)]], C.orange, 1.5, [6, 3]);
      const sh2 = cc.with === cc.without ? 0 : Math.max(0, (13 - (Y(cc.without) - Y(cc.with))) / 2);   // keep the two labels apart when the noise is large
      PG.text(ctx, String(cc.with), b.l - 6, Y(cc.with) - sh2, { C, size: 11, align: 'right' }); if (cc.with !== cc.without) PG.text(ctx, String(cc.without), b.l - 6, Y(cc.without) + sh2, { C, size: 11, align: 'right' });
      [[RA.B, C.purple, D11], [RA.A, C.blue, []]].forEach(([o, col, dash]) => { if (!k) return; const p = []; let last = -9; for (let i = 0; i < k; i++) { const x = X(i + 1); if (x - last > 0.8 || i === k - 1) { p.push([x, Y(o.avg[i])]); last = x; } } line(ctx, p, col, 2, dash); mark(ctx, p[p.length - 1][0], p[p.length - 1][1], 4, o === RA.A ? 0 : 1, col, C.surface, 1.2); });
      kAxis(ctx, C, b, X, w); kCursor(ctx, C, b, X); c.map = { b, kind: 'k' };
      c.el.setAttribute('aria-label', `The attacker's running average of the releases against the number of releases, log scale. After ${k} releases: Laplace ${k ? F(RA.A.avg[k - 1], 2) : 'none'}, Gaussian ${k ? F(RA.B.avg[k - 1], 2) : 'none'}; the real count is ${truth}. Arrow keys move along k.`);
    }
    const kAxis = (ctx, C, b, X, w) => { [1, 10, 100, 1000].forEach(v => PG.text(ctx, int(v), Math.min(X(v), b.r - 10), b.b + 11, { C, size: 11, align: 'center', color: C.ink2 })); PG.text(ctx, w > 300 ? 'releases k' : 'k', (X(10) + X(100)) / 2, b.b + 11, { C, size: 11, align: 'center', color: C.ink2 }); };
    const kCursor = (ctx, C, b, X) => { const s = insp.active(); if (s && s.kind === 'k') line(ctx, [[X(s.k), b.t], [X(s.k), b.b]], C.ink, 1.2, [3, 3]); };
    function drawBud() {
      const { c, ctx, w, h, C } = start(4), b = { l: 42, r: w - 12, t: 48, b: h - 26 };
      const lo = Math.log10(Math.min(st.eps, RA.A.sd / Math.sqrt(KMAX))) - 0.15,   // every line stays inside, so none is clipped into a wrong slope
 hi = Math.log10(Math.max(KMAX * st.eps, RA.B.sd)) + 0.15, X = kk => b.l + (b.r - b.l) * Math.log10(kk) / LK, Y = v => b.b - (b.b - b.t) * (Math.max(lo, Math.min(hi, Math.log10(Math.max(1e-9, v)))) - lo) / (hi - lo);
      axes(ctx, C, b);
      PG.text(ctx, 'Noise falls, budget grows', 9, 14, { C, size: 12, bold: true });
      let lx = 9; const key = (col, dash, s) => { line(ctx, [[lx, 32], [lx + 18, 32]], col, 2.4, dash); PG.text(ctx, s, lx + 22, 32, { C, size: 11, color: C.ink }); lx += 32 + tw(ctx, C, s, 11); };
      key(C.rose, [], 'k·ε'); key(C.rose, [2, 3], w > 300 ? 'exact, B' : 'exact B'); key(C.blue, [], w > 300 ? 'noise A' : 'A'); key(C.purple, D11, w > 300 ? 'noise B' : 'B');
      for (let d = Math.ceil(lo); d <= hi; d++) { line(ctx, [[b.l, Y(Math.pow(10, d))], [b.r, Y(Math.pow(10, d))]], PG.rgba(C.line, 0.7), 1); PG.text(ctx, d < 0 ? Math.pow(10, d).toFixed(-d) : int(Math.pow(10, d)), b.l - 5, Y(Math.pow(10, d)), { C, size: 11, align: 'right', color: C.ink2 }); }
      const far = secret() ? Math.max(1, k) : KMAX;
      line(ctx, [[X(1), Y(st.eps)], [X(far), Y(far * st.eps)]], C.rose, 2.6); line(ctx, RA.exact.filter(q => q[0] <= far + 1e-9).map(([kk, e]) => [X(kk), Y(e)]), C.rose, 2, [2, 4]);
      line(ctx, [[X(1), Y(RA.A.sd)], [X(far), Y(RA.A.sd / Math.sqrt(far))]], C.blue, 2.4); line(ctx, [[X(1), Y(RA.B.sd)], [X(far), Y(RA.B.sd / Math.sqrt(far))]], C.purple, 2.4, D11);
      if (k) [[k * st.eps, C.rose, 3], [RA.A.sd / Math.sqrt(k), C.blue, 0], [RA.B.sd / Math.sqrt(k), C.purple, 1]].forEach(([v, col, sh]) => mark(ctx, X(k), Y(v), 5, sh, col, C.surface, 1.4));
      kAxis(ctx, C, b, X, w); kCursor(ctx, C, b, X); c.map = { b, kind: 'k' };
      c.el.setAttribute('aria-label', `Log-log plot against the number of releases k: the budget k times epsilon rises, the noise left in the average falls as one over the square root of k. At k = ${k}: budget ${F(k * st.eps, 1)}. Arrow keys move along k.`);
    }

    /* ---------- Part B pictures ---------- */
    const FR = r => (r === 'A' ? FA : FB);
    function drawPlane() {
      const { c, ctx, w, h, C } = start(0), pts = [[0, 0], S.cen]; [FA, FB].forEach(R => R.hist.forEach(q => { pts.push(q.w); })); FR(st.sh).hist.forEach(q => q.ws && q.ws.forEach(v => pts.push(v)));
      const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), px = 0.08 * (x1 - x0) + 0.1, py = 0.1 * (y1 - y0) + 0.1;
      const v0 = PG.view({ x0: x0 - px, x1: x1 + px, y0: y0 - py, y1: y1 + py }, w - 8, h - 74, { equal: false }), v = { X: x => v0.X(x) + 4, Y: y => v0.Y(y) + 50, ix: q => v0.ix(q - 4), iy: q => v0.iy(q - 50), w, h };
      const key = [w, h, st.h, x0, x1, y0, y1].join(), step = 9;
      if (!planeC || planeC.key !== key) { const W = Math.ceil(w / step) + 1, H = Math.ceil(h / step) + 1, g = []; for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) g.push(L7.logLoss([v.ix(i * step), v.iy(j * step), S.cen[2]], S.pooled) - S.cenLoss); planeC = { key, g }; }
      ctx.lineWidth = 1; [0.004, 0.02, 0.05, 0.1, 0.18, 0.3].forEach((lv, i) => { let n = 0; ctx.strokeStyle = PG.rgba(C.slate, 0.6 - 0.07 * i); PG.contour(ctx, v, () => planeC.g[n++], lv, { step }); });
      ctx.fillStyle = PG.rgba(C.surface, 0.92); ctx.fillRect(0, 0, w, 44); ctx.fillRect(0, h - 20, w, 20);
      const sel = insp.active(), at = sel && sel.kind === 'rd' ? sel.r : rd;
      [[FA, C.blue, [], 0, 'A'], [FB, C.purple, D11, 1, 'B']].forEach(([R, col, dash, sh]) => { line(ctx, R.hist.slice(0, rd + 1).map(q => [v.X(q.w[0]), v.Y(q.w[1])]), col, 2.4, dash); R.hist.slice(1, rd + 1).forEach(q => mark(ctx, v.X(q.w[0]), v.Y(q.w[1]), 2.2, sh, col)); });
      const R = FR(st.sh), H = R.hist[Math.min(at, rd)], hit = [], gl = (q, col, sh, ring) => { const p = q.hist[Math.min(at, rd)].w; mark(ctx, v.X(p[0]), v.Y(p[1]), ring ? 12 : 6, sh, ring ? C.surface : col, ring ? col : C.ink, ring ? 3.4 : 1.6); hit.push([v.X(p[0]), v.Y(p[1]), { kind: 'rd', id: 'rd', r: Math.min(at, rd) }]); };
      star(ctx, v.X(S.cen[0]), v.Y(S.cen[1]), 9, C.gold, C.ink); hit.push([v.X(S.cen[0]), v.Y(S.cen[1]), { kind: 'cen', id: 'cen' }]);
      if (st.sh === 'A') gl(FB, C.purple, 1, true); else gl(FA, C.blue, 0, true);   // the other run: a ring under the client markers
      if (H.ws) { H.ws.forEach((q, i) => { PG.arrow(ctx, v.X(H.from[0]), v.Y(H.from[1]), v.X(q[0]), v.Y(q[1]), { color: PG.rgba(C[CLC[i]], 0.8), lw: 1.6, head: 6 }); });
        H.ws.forEach((q, i) => { const x = v.X(q[0]), y = v.Y(q[1]), on = sel && sel.kind === 'cl' && sel.i === i; mark(ctx, x, y, 8.5, i, C[CLC[i]], on ? C.ink : C.surface, on ? 2.4 : 1.4); PG.text(ctx, String(i + 1), x, y + (i === 2 ? 1.5 : 0.5), { C, size: 11, bold: true, align: 'center', color: C.surface }); hit.push([x, y, { kind: 'cl', id: 'cl' + i, i }]); }); }
      gl(R, st.sh === 'A' ? C.blue : C.purple, st.sh === 'A' ? 0 : 1, false);
      PG.text(ctx, 'Global models in the weight plane', 9, 13, { C, size: 12, bold: true });
      let lx = 9; [['A', C.blue], ['B', C.purple]].forEach(([s, col]) => { PG.abBadge(ctx, s, lx, 32, col, '', { C, r: 7.5 }); lx += 19; }); PG.text(ctx, 'path', lx, 32, { C, size: 11, color: C.ink2 }); lx += 36; star(ctx, lx, 32, 6.5, C.gold, C.ink); PG.text(ctx, 'pooled', lx + 10, 32, { C, size: 11, color: C.ink2 }); lx += 60;
      PG.text(ctx, w > 290 ? `1–4 clients of run ${st.sh}` : `1–4: ${st.sh}`, lx, 32, { C, size: 11, color: C.ink2 });
      PG.text(ctx, w > 300 ? 'weight w₁ →   lines: equal pooled loss, bias fixed' : 'weight w₁ →', 9, h - 9, { C, size: 11, color: C.ink2 }); PG.text(ctx, 'w₂ ↑', w - 8, h - 9, { C, size: 11, align: 'right', color: C.ink2 });
      c.map = { hit }; tag({ ctx, C }, w / 2, h - 38);
      c.el.setAttribute('aria-label', `Weight plane at round ${rd}: run A at ${FA.hist[rd].w.slice(0, 2).map(q => F(q, 2)).join(', ')}, run B at ${FB.hist[rd].w.slice(0, 2).map(q => F(q, 2)).join(', ')}, pooled training at ${S.cen.slice(0, 2).map(q => F(q, 2)).join(', ')}. Arrow keys step through the rounds shown.`);
    }
    function drawMap() {
      const { c, ctx, w, h, C } = start(1), box = { x0: -4, x1: 4, y0: -3.6, y1: 3.6 }, v0 = PG.view(box, w - 12, h - 48, { equal: false }), X = x => v0.X(Math.max(-3.95, Math.min(3.95, x))) + 6, Y = y => v0.Y(Math.max(-3.5, Math.min(3.5, y))) + 42, sel = insp.active(), hit = [];
      PG.text(ctx, 'Records and decision lines', 9, 13, { C, size: 12, bold: true });
      PG.marker(ctx, 14, 32, 4, 0, C.slate); PG.text(ctx, 'class 1', 23, 32, { C, size: 11, color: C.ink2 }); PG.marker(ctx, 76, 32, 3.6, 0, null, C.slate, 1.5); PG.text(ctx, 'class 0', 85, 32, { C, size: 11, color: C.ink2 }); if (w > 215) { line(ctx, [[136, 32], [156, 32]], C.gold, 3, [2, 4]); PG.text(ctx, 'pooled', 161, 32, { C, size: 11, color: C.ink2 }); }
      let id = 0; S.clients.forEach((cl, i) => cl.forEach((p, n) => { const x = X(p.x[0]), y = Y(p.x[1]), col = C[CLC[i]]; mark(ctx, x, y, 2.9, i, p.y ? PG.rgba(col, 0.8) : null, col, 1.2); hit.push([x, y, { kind: 'rec', id: 'rec' + id, i, n, g: id++ }]); }));
      ctx.save(); ctx.beginPath(); ctx.rect(4, 42, w - 8, h - 46); ctx.clip();
      const bound = (wv, col, lw, dash) => { const P2 = []; for (const x of [-9, 9]) if (Math.abs(wv[1]) > 1e-9) P2.push([x, -(wv[0] * x + wv[2]) / wv[1]]); if (P2.length === 2) line(ctx, P2.map(([x, y]) => [v0.X(x) + 6, v0.Y(y) + 42]), col, lw, dash); };
      const Hs = FR(st.sh).hist[rd]; if (Hs.ws) Hs.ws.forEach((q, i) => bound(q, PG.rgba(C[CLC[i]], 0.75), 1.3, []));
      if (!wait()) bound(S.cen, C.gold, 4, [2, 5]); if (rd) { bound(FA.hist[rd].w, C.blue, 2.6, []); bound(FB.hist[rd].w, C.purple, 2.6, D11); }
      ctx.restore();
      if (sel && sel.kind === 'rec') { const q = hit[sel.g]; if (q) mark(ctx, q[0], q[1], 6.5, sel.i, C[CLC[sel.i]], C.ink, 2.2); }
      c.map = { hit, near: 9 };
      c.el.setAttribute('aria-label', `The 300 records of the four clients, marked by client shape and class, with the decision lines of runs A and B, pooled training and the clients of run ${st.sh}. Arrow keys go through the records; the card shows what one record's gradient gives away.`);
    }
    function drawClients() {
      const { c, ctx, w, h, C } = start(2), top = 44, rh = (h - top - 8) / 4, sel = insp.active(), R = FR(st.sh), H = R.hist[rd], tx = w > 330 ? 168 : 118, bx = 34, mx = w - tx - bx, rects = [];
      PG.text(ctx, 'Who holds what', 9, 13, { C, size: 12, bold: true }); ctx.fillStyle = PG.rgba(C.slate, 0.75); ctx.fillRect(bx, 27, 11, 9); PG.text(ctx, 'class 1', bx + 16, 32, { C, size: 11, color: C.ink2 }); ctx.strokeStyle = C.slate; ctx.lineWidth = 1; ctx.strokeRect(bx + 66, 27, 11, 9); hatch(ctx, bx + 66, 27, 11, 9, C.slate); PG.text(ctx, 'class 0', bx + 82, 32, { C, size: 11, color: C.ink2 });
      PG.text(ctx, w > 330 ? `weight in ${st.sh} · accuracy alone` : 'weight · alone', w - 8, 32, { C, size: 11, align: 'right', color: C.ink2 });
      S.sizes.forEach((n, i) => {
        const y = top + i * rh, bh = Math.min(22, rh * 0.66), yb = y + (rh - bh) / 2, wd = mx * n / Math.max(...S.sizes), w1 = wd * S.ones[i] / n, col = C[CLC[i]], on = sel && sel.kind === 'cl' && sel.i === i;
        if (on) { ctx.fillStyle = PG.rgba(C.ink, 0.07); ctx.fillRect(3, y + 1, w - 6, rh - 2); }
        mark(ctx, 18, y + rh / 2, 8.5, i, col); PG.text(ctx, String(i + 1), 18, y + rh / 2 + (i === 2 ? 1.5 : 0.5), { C, size: 11, bold: true, align: 'center', color: C.surface });
        ctx.save(); rbox(ctx, bx, yb, wd, bh, 5); ctx.clip(); ctx.fillStyle = PG.rgba(col, 0.75); ctx.fillRect(bx, yb, w1, bh); hatch(ctx, bx + w1, yb, wd - w1, bh, col); ctx.restore(); ctx.strokeStyle = col; ctx.lineWidth = on ? 2.4 : 1.2; rbox(ctx, bx, yb, wd, bh, 5); ctx.stroke();
        PG.text(ctx, `${n}`, bx + wd + 6, y + rh / 2, { C, size: 11.5, bold: true });
        PG.text(ctx, `${pct(R.lam[i])} · ${H.alone ? F(H.alone[i], 2) : '–'}`, w - 10, y + rh / 2, { C, size: 12, mono: true, align: 'right' }); rects.push([0, y, w, rh, { kind: 'cl', id: 'cl' + i, i }]);
      });
      c.map = { rects };
      c.el.setAttribute('aria-label', 'The four clients: ' + S.sizes.map((n, i) => `client ${i + 1}, ${n} records, ${S.ones[i]} of class 1, weight ${pct(R.lam[i])}`).join('; ') + '. Arrow keys choose a client.');
    }
    function xySeries(j, o) {   // one line chart over steps or rounds: o.ser = [[points, color, dash, width]]
      const { c, ctx, w, h, C } = start(j), b = { l: 46, r: w - 12, t: o.top || 48, b: h - 24 }, X = v => b.l + (b.r - b.l) * v / o.xmax, Y = v => b.b - (b.b - b.t) * (Math.max(o.y0, Math.min(o.y1, v)) - o.y0) / (o.y1 - o.y0);
      o.ticks.forEach(v => { line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], PG.rgba(C.line, 0.7), 1); PG.text(ctx, o.fmt(v), b.l - 5, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); }); axes(ctx, C, b);
      [0, o.xmax / 2, o.xmax].forEach(v => PG.text(ctx, int(v), Math.min(X(v), b.r - 8), b.b + 11, { C, size: 11, align: 'center', color: C.ink2 })); PG.text(ctx, o.xname, X(o.xmax * 0.75), b.b + 11, { C, size: 11, align: 'center', color: C.ink2 });
      PG.text(ctx, o.title, 9, 14, { C, size: 12, bold: true });
      c.map = { b, kind: o.kind, xmax: o.xmax }; return { c, ctx, w, h, C, b, X, Y };
    }
    function drawRounds() {
      const gap = st.cur === 'gap', val = q => (gap ? Math.max(0, q.gap) : q.acc), all = FA.hist.concat(FB.hist).slice(0).filter((q, i) => i % (ROUNDS + 1) > 0).map(val);
      const hi = gap ? Math.max(0.01, Math.min(0.12, Math.max(...all))) * 1.08 : 0.9, lo = gap ? 0 : Math.min(0.7, ...all.map(v => v - 0.02)), sp = niceStep((hi - lo) / 4), ticks = []; for (let v = Math.ceil(lo / sp - 1e-9) * sp; v <= hi + 1e-9; v += sp) ticks.push(v);
      const g = xySeries(3, { xmax: ROUNDS, y0: lo, y1: hi, ticks, fmt: v => F(Math.abs(v) < 1e-12 ? 0 : v, sp < 0.01 ? 3 : 2), xname: 'rounds', title: gap ? 'Loss above pooled' : 'Test accuracy', kind: 'rd' }), { ctx, C, X, Y, b } = g;
      PG.abBadge(ctx, 'A', 9, 33, C.blue, `${st.ea} step${st.ea > 1 ? 's' : ''}`, { C, r: 7.5, size: 11 }); PG.abBadge(ctx, 'B', 86, 33, C.purple, `${st.eb} step${st.eb > 1 ? 's' : ''}`, { C, r: 7.5, size: 11 }); if (!gap && g.w > 260) { line(ctx, [[176, 33], [196, 33]], C.gold, 3, [2, 4]); PG.text(ctx, 'pooled', 201, 33, { C, size: 11, color: C.ink2 }); }
      if (!gap && !wait()) line(ctx, [[b.l, Y(S.cenAcc)], [b.r, Y(S.cenAcc)]], C.gold, 3, [2, 5]);
      tag(g, (b.l + b.r) / 2, (b.t + b.b) / 2);
      const from = gap ? 1 : 1; [[FB, C.purple, D11, 1], [FA, C.blue, [], 0]].forEach(([R, col, dash, sh]) => { const p = R.hist.slice(from, rd + 1).map((q, i) => [X(i + from), Y(val(q))]); if (!p.length) return; line(ctx, p, col, 2.4, dash); mark(ctx, p[p.length - 1][0], p[p.length - 1][1], 4.6, sh, col, C.surface, 1.4); });
      const s = insp.active(); if (s && s.kind === 'rd') line(ctx, [[X(s.r), b.t], [X(s.r), b.b]], C.ink, 1.2, [3, 3]);
      g.c.el.setAttribute('aria-label', `${gap ? 'Training loss above pooled training' : 'Test accuracy'} over ${ROUNDS} rounds. At round ${rd}: A ${F(val(FA.hist[rd]), 3)}, B ${F(val(FB.hist[rd]), 3)}. Arrow keys move along the rounds.`);
    }

    /* ---------- Part C pictures ---------- */
    let gradC = null;
    const gradsNow = () => { const i = Math.max(0, t - 1); if (!gradC || gradC.P !== P || gradC.i !== i) gradC = { P, i, G: A.gradsAt(D, P.B, i), z: P.B.noise[i] }; return gradC; };
    function drawGrads() {
      const { c, ctx, w, h, C } = start(0), q = wait() ? { i: 0, G: [], z: { sum: 0, len: 0 } } : gradsNow(), sel = insp.active(), bw = Math.min(98, w * 0.3), pw = w - bw - 6, hit = [];
      const R = Math.max(1.32, 1.1 * st.C), s = Math.min(pw / (2 * R * 0.94), (h - 58) / (2 * R * 0.92)), ox = pw * 0.44, oy = 48 + (h - 56) / 2, X = x => ox + x * s, Y = y => oy - y * s;
      PG.text(ctx, w > 300 ? `Step ${q.i + 1} of run B: one arrow per person` : `Run B, step ${q.i + 1}`, 9, 14, { C, size: 12, bold: true });
      let lx = 9; [[C.teal, 'kept', []], [C.orange, 'cut to C', []]].forEach(([col, n]) => { line(ctx, [[lx, 32], [lx + 16, 32]], col, 2.4); PG.text(ctx, n, lx + 20, 32, { C, size: 11, color: C.ink2 }); lx += 32 + tw(ctx, C, n, 11); }); if (w > 300) { line(ctx, [[lx, 32], [lx + 16, 32]], C.slate, 1.4, [2, 3]); PG.text(ctx, 'before', lx + 20, 32, { C, size: 11, color: C.ink2 }); }
      ctx.save(); ctx.beginPath(); ctx.rect(2, 42, pw - 2, h - 44); ctx.clip();
      ctx.beginPath(); ctx.arc(X(0), Y(0), st.C * s, 0, 7); ctx.fillStyle = PG.rgba(C.slate, 0.1); ctx.fill(); ctx.save(); ctx.setLineDash([5, 3]); ctx.strokeStyle = C.slate; ctx.lineWidth = 1.5; ctx.stroke(); ctx.restore();
      q.G.forEach(g => { if (g.k < 1) line(ctx, [[X(g.p[0] * g.k), Y(g.p[1] * g.k)], [X(g.p[0]), Y(g.p[1])]], PG.rgba(C.slate, 0.75), 1.2, [2, 3]); });
      const nA = Math.max(0.25, Math.min(1, 26 / Math.max(1, q.G.length)));
      q.G.forEach((g, i) => { const on = sel && sel.kind === 'gr' && sel.i === g.i, col = g.k < 1 ? C.orange : C.teal; PG.arrow(ctx, X(0), Y(0), X(g.p[0] * g.k), Y(g.p[1] * g.k), { color: on ? C.ink : PG.rgba(col, nA), lw: on ? 3 : 1.7, head: 6 }); hit.push([X(g.p[0] * g.k), Y(g.p[1] * g.k), { kind: 'gr', id: 'gr' + g.i, i: g.i }]); });
      if (wait()) tag({ ctx, C }, pw / 2, Y(0)); else if (!q.G.length) PG.text(ctx, 'empty batch: only noise', X(0), Y(0) - 12, { C, size: 11, align: 'center', halo: true });
      ctx.restore(); PG.text(ctx, `circle: C = ${st.C}`, 9, h - 11, { C, size: 11, color: C.ink2, halo: true });
      // bars: length of the clipped sum against the length of the noise vector
      const bx = w - bw, mxv = Math.max(q.z.sum, q.z.len, 1e-9), by = h - 34, bt = 66; line(ctx, [[bx - 4, 44], [bx - 4, h - 6]], C.line, 1); PG.text(ctx, 'lengths', bx + 8, 48, { C, size: 11, color: C.ink2 });
      if (!wait()) [['sum', q.z.sum, C.teal, false], ['noise', q.z.len, C.rose, true]].forEach(([n, v, col, ht], i) => { const x = bx + 8 + i * (bw / 2 - 2), ww = bw / 2 - 16, hh = (by - bt) * v / mxv; ctx.fillStyle = PG.rgba(col, ht ? 0.15 : 0.55); ctx.fillRect(x, by - hh, ww, hh); if (ht) hatch(ctx, x, by - hh, ww, hh, col); ctx.strokeStyle = col; ctx.lineWidth = 1.3; ctx.strokeRect(x, by - hh, ww, hh); PG.text(ctx, F(v, 1), x + ww / 2, by - hh - 8, { C, size: 11.5, bold: true, align: 'center' }); PG.text(ctx, n, x + ww / 2, by + 11, { C, size: 11, align: 'center', color: C.ink2 }); });
      c.map = { hit, near: 12, bars: wait() ? 0 : bx - 4 };
      c.el.setAttribute('aria-label', wait() ? 'Gradients of the private run: not trained yet.' : `Gradients of step ${q.i + 1} of the private run: ${q.G.length} people in the batch, ${q.G.filter(g => g.k < 1).length} cut to length ${st.C}. The clipped sum has length ${F(q.z.sum, 1)}, the noise ${F(q.z.len, 1)}. Arrow keys go through the people.`);
    }
    function drawAttack() { if (st.mv === 'loss') drawLosses(); else drawROC(); }
    function drawROC() {
      const { c, ctx, w, h, C } = start(1), e = evalC(t), b = { l: 38, r: w - 12, t: 50, b: h - 26 }, X = v => b.l + (b.r - b.l) * v, Y = v => b.b - (b.b - b.t) * v, sel = insp.active();
      PG.text(ctx, w > 330 ? 'Who was in the training data?' : 'Who was in?', 9, 14, { C, size: 12, bold: true });
      PG.abBadge(ctx, 'A', 9, 35, C.blue, `edge ${wait() ? '–' : F(e.A.R.adv, 2)}`, { C, r: 7.5, size: 11.5 }); PG.abBadge(ctx, 'B', 104, 35, C.purple, `edge ${wait() ? '–' : F(e.B.R.adv, 2)}`, { C, r: 7.5, size: 11.5 }); if (w > 290) PG.text(ctx, `luck ${wait() ? '–' : F(luck, 2)}`, 204, 35, { C, size: 11.5, color: C.ink2 });
      [0, 0.5, 1].forEach(v => { line(ctx, [[X(v), b.t], [X(v), b.b]], PG.rgba(C.line, 0.7), 1); line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], PG.rgba(C.line, 0.7), 1); PG.text(ctx, pct(v), b.l - 5, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); PG.text(ctx, pct(v), Math.min(X(v), b.r - 12), b.b + 11, { C, size: 11, align: 'center', color: C.ink2 }); });
      line(ctx, [[X(0), Y(0)], [X(1), Y(1)]], C.ink2, 1.2, [4, 4]); tag({ ctx, C }, X(0.5), Y(0.5));
      if (!wait()) [['B', C.purple, D11, 1], ['A', C.blue, [], 0]].forEach(([s, col, dash, sh]) => { const R = e[s].R, p = []; R.pts.forEach((q, i) => { if (i) p.push([X(q.fpr), Y(R.pts[i - 1].tpr)]); p.push([X(q.fpr), Y(q.tpr)]); }); if (R.pts.length === 2) p.splice(0, 9, [X(0), Y(0)], [X(1), Y(1)]); line(ctx, p, col, 2.2, dash); if (R.adv > 0) { line(ctx, [[X(R.best.fpr), Y(R.best.fpr)], [X(R.best.fpr), Y(R.best.tpr)]], col, 4); mark(ctx, X(R.best.fpr), Y(R.best.tpr), 5, sh, col, C.ink, 1.4); } });
      if (sel && sel.kind === 'roc') { const q = rocPt(sel); if (q) mark(ctx, X(q.fpr), Y(q.tpr), 6, 3, C.gold, C.ink, 1.8); }
      PG.text(ctx, 'members found', b.l + 6, b.t + 8, { C, size: 11, color: C.ink2, halo: true }); PG.text(ctx, 'new people wrongly accused', X(0.97), b.b - 9, { C, size: 11, align: 'right', color: C.ink2, halo: true });
      c.map = { roc: true, b, X, Y };
      c.el.setAttribute('aria-label', `Membership attack by a loss threshold: share of members found against share of new people wrongly called members. Largest difference: plain ${F(e.A.R.adv, 2)}, private ${F(e.B.R.adv, 2)}, by luck about ${F(luck, 2)}. Arrow keys move the threshold on the plain model's curve.`);
    }
    const rocPt = s => { const R = evalC(t)[s.s].R; return R.pts[Math.max(0, Math.min(R.pts.length - 1, s.n))]; };
    const LMAX = 2, LB = 20;
    function lossBins(s) { const e = evalC(t)[s].E, f = v => { const n = new Array(LB).fill(0); v.forEach(x => n[Math.min(LB - 1, Math.floor(x / LMAX * LB))]++); return n.map(x => x / v.length); }; return { mem: f(e.mem.loss), non: f(e.non.loss) }; }
    function drawLosses() {
      const { c, ctx, w, h, C } = start(1), sel = insp.active(), rects = [];
      PG.text(ctx, 'Loss of each person', 9, 14, { C, size: 12, bold: true }); PG.marker(ctx, 14, 33, 4.5, 0, C.teal); PG.text(ctx, 'members', 23, 33, { C, size: 11, color: C.ink2 }); PG.marker(ctx, 90, 33, 4, 1, C.surface, C.orange, 1.8); PG.text(ctx, 'new people', 99, 33, { C, size: 11, color: C.ink2 });
      const hh = (h - 48 - 22) / 2; tag({ ctx, C }, w / 2, h / 2);
      if (!wait()) ['A', 'B'].forEach((s, r) => {
        const H = lossBins(s), b = { l: 34, r: w - 10, t: 48 + r * hh + 6, b: 48 + (r + 1) * hh - 4 }, m = Math.max(...H.mem, ...H.non) * 1.2, bw = (b.r - b.l) / LB, Y = v => b.b - (b.b - b.t) * v / m, tau = evalC(t)[s].R.best.tau;
        PG.abBadge(ctx, s, 8, b.t + 10, s === 'A' ? C.blue : C.purple, '', { C, r: 8 });
        H.mem.forEach((v, i) => { const x = b.l + i * bw, on = sel && sel.kind === 'lb' && sel.s === s && sel.n === i; if (on) { ctx.fillStyle = PG.rgba(C.ink, 0.1); ctx.fillRect(x, b.t, bw, b.b - b.t); } ctx.fillStyle = PG.rgba(C.teal, 0.4); ctx.fillRect(x, Y(v), bw - 0.6, b.b - Y(v)); ctx.strokeStyle = C.teal; ctx.lineWidth = 1; if (v) ctx.strokeRect(x, Y(v), bw - 0.6, b.b - Y(v)); hatch(ctx, x, Y(H.non[i]), bw - 0.6, b.b - Y(H.non[i]), PG.rgba(C.orange, 0.65)); if (H.non[i]) line(ctx, [[x, Y(H.non[i])], [x + bw, Y(H.non[i])]], C.orange, 1.8); rects.push([x, b.t, bw, b.b - b.t, { kind: 'lb', id: 'lb' + s + i, s, n: i }]); });
        axes(ctx, C, b); if (isFinite(tau)) { const x = b.l + (b.r - b.l) * Math.min(1, tau / LMAX); line(ctx, [[x, b.t], [x, b.b]], C.ink, 1.8, [4, 3]); PG.text(ctx, w > 300 ? '← says “member”' : '← member', Math.max(x - 5, b.l + 118), b.t + 5, { C, size: 11, align: 'right', halo: true }); }
      });
      [0, 1, 2].forEach(v => PG.text(ctx, v === 2 ? '2+' : String(v), 34 + (w - 44) * v / 2 - (v === 2 ? 8 : 0), h - 13, { C, size: 11, align: 'center', color: C.ink2 })); PG.text(ctx, 'loss', 34 + (w - 44) * 0.75, h - 13, { C, size: 11, align: 'center', color: C.ink2 });
      c.map = { rects }; c.el.setAttribute('aria-label', 'Histograms of the loss for members and for new people, plain model on top, private model below. Dashed: the attacker’s best threshold. Arrow keys go through the bins.');
    }
    function evalSteps() { const s = []; for (let i = 0; i <= t; i += EV) s.push(i); if (s[s.length - 1] !== t) s.push(t); return s; }
    function drawAcc() {
      const g = xySeries(2, { xmax: TC, y0: 0.4, y1: 1.02, ticks: [0.4, 0.6, 0.8, 1], fmt: v => pct(v), xname: 'steps', title: 'Share classified correctly', kind: 'st' }), { ctx, C, X, Y, b, w } = g, s = evalSteps();
      PG.text(ctx, w > 300 ? 'thick: new people · thin: training people' : 'thick: new people', 9, 33, { C, size: 11, color: C.ink2 }); line(ctx, [[b.l, Y(0.5)], [b.r, Y(0.5)]], C.ink2, 1, [2, 4]); PG.text(ctx, 'coin flip', b.r - 2, Y(0.5) + 8, { C, size: 11, align: 'right', color: C.ink2 });
      [['B', C.purple, D11, 1], ['A', C.blue, [], 0]].forEach(([k2, col, dash, sh]) => { ['mem', 'non'].forEach(m => { const p = s.map(i => [X(i), Y(evalC(i)[k2].E[m].acc)]); line(ctx, p, col, m === 'non' ? 3 : 1.6, dash); const q = p[p.length - 1]; mark(ctx, q[0], q[1], m === 'non' ? 5 : 3.2, sh, m === 'non' ? col : C.surface, m === 'non' ? C.surface : col, 1.4); }); });
      tag(g, (b.l + b.r) / 2, (b.t + b.b) / 2); cursorT(ctx, C, b, X); const e = evalC(t);
      g.c.el.setAttribute('aria-label', `Accuracy over the training steps. At step ${t}: plain ${pct(e.A.E.mem.acc)} on training people and ${pct(e.A.E.non.acc)} on new people; private ${pct(e.B.E.mem.acc)} and ${pct(e.B.E.non.acc)}. Arrow keys move along the steps.`);
    }
    const cursorT = (ctx, C, b, X) => { const s = insp.active(); if (s && s.kind === 'st') line(ctx, [[X(s.t), b.t], [X(s.t), b.b]], C.ink, 1.2, [3, 3]); };
    function drawEps() {
      const end = epsC(TC).eps, fin = isFinite(end), hi = fin ? end * 1.1 : 1, sp = niceStep(hi / 4), ticks = []; if (fin) for (let v = 0; v <= hi; v += sp) ticks.push(v);
      const g = xySeries(3, { xmax: TC, y0: 0, y1: hi, ticks, fmt: v => F(v, sp < 1 ? 1 : 0), xname: 'steps', title: 'Budget spent: ε after each step', kind: 'st' }), { ctx, C, X, Y, b } = g;
      PG.abBadge(ctx, 'B', 9, 33, C.purple, fin ? `ε ≤ ${eTxt(epsC(t).eps)}, δ = ${dTxt(st.dC)}` : 'ε = ∞', { C, r: 7.5, size: 11.5 }); if (g.w > 270) PG.abBadge(ctx, 'A', fin ? 156 : 90, 33, C.blue, 'ε = ∞', { C, r: 7.5, size: 11.5 });
      if (fin) { const p = [], f = []; for (let i = 1; i <= TC; i++) { const q = [X(i), Y(epsC(i).eps)]; f.push(q); if (i <= t) p.push(q); } if (!fresh()) line(ctx, f, PG.rgba(C.purple, 0.35), 1.4, [2, 4]); tag(g, (b.l + b.r) / 2, (b.t + b.b) / 2); if (p.length) { line(ctx, p, C.purple, 2.8, D11); mark(ctx, p[p.length - 1][0], p[p.length - 1][1], 5, 1, C.purple, C.surface, 1.4); } }
      else PG.text(ctx, 'No noise, no finite ε.', (b.l + b.r) / 2, (b.t + b.b) / 2, { C, size: 13, align: 'center', color: C.ink2 });
      cursorT(ctx, C, b, X); g.c.el.setAttribute('aria-label', `Upper bound on epsilon after each step of the private run: ${eTxt(epsC(t).eps)} at step ${t}, ${eTxt(end)} at step ${TC}, for delta ${dTxt(st.dC)}. The plain run has no finite epsilon. Arrow keys move along the steps.`);
    }

    /* ---------- picking and keys ---------- */
    function pick(j, p) {
      const m = cv[j] && cv[j].map; if (!m) return null;
      if (m.cells) { const q = m.cells.find(r => p.x >= r[0] && p.x < r[0] + r[2] && p.y >= r[1] && p.y < r[1] + r[3]); return q ? { kind: 'per', id: 'per' + q[4], i: q[4] } : null; }
      if (m.rects) { const q = m.rects.find(r => p.x >= r[0] && p.x < r[0] + r[2] && p.y >= r[1] && p.y < r[1] + r[3]); return q ? q[4] : null; }
      if (m.hit) { let best = null, bd = m.near || 14; m.hit.forEach(q => { const d = Math.hypot(q[0] - p.x, q[1] - p.y); if (d < bd) { bd = d; best = q[2]; } }); if (!best && m.bars && p.x > m.bars) return { kind: 'bars', id: 'bars' }; return best; }
      if (m.roc) { let best = null, bd = 26; ['A', 'B'].forEach(s => evalC(t)[s].R.pts.forEach((q, n) => { const d = Math.hypot(m.X(q.fpr) - p.x, m.Y(q.tpr) - p.y); if (d < bd) { bd = d; best = { kind: 'roc', id: s + n, s, n }; } })); return best; }
      const u = (p.x - m.b.l) / (m.b.r - m.b.l); if (u < -0.02 || u > 1.02 || p.y < m.b.t - 6 || p.y > m.b.b + 18) return null;
      if (m.ix) { const x = Math.round(20 * m.ix(p.x)) / 20; return { kind: 'rel', id: j + '_' + x, s: j === 1 ? 'A' : 'B', x }; }
      if (m.kind === 'k') { if (secret() && !k) return null; const v = Math.max(1, Math.min(secret() ? k : KMAX,Math.round(Math.pow(10, LK * u)))); return { kind: 'k', id: 'k' + v, k: v }; }
      const v = Math.max(0, Math.min(m.kind === 'rd' ? rd : t, Math.round(u * m.xmax))); return m.kind === 'rd' ? { kind: 'rd', id: 'rd' + v, r: v } : { kind: 'st', id: 'st' + v, t: v };
    }
    function onKey(j, e) {
      const d = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key]; if (d == null && e.key !== 'Enter') return;
      e.preventDefault(); const a = insp.pinned, dd = d || 0, cyc = (at, n) => ((at + dd) % n + n) % n, lim = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
      if (st.part === 'A') {
        if (j === 0) { if (d == null) st.real = !st.real; else st.who = cyc(st.who, A.PEOPLE.length); changedA(); insp.pin({ kind: 'per', id: 'per' + st.who, i: st.who }); }
        else if (j < 3) { const s = j === 1 ? 'A' : 'B', stp = (RA.x1 - RA.x0) / 60, x = a && a.kind === 'rel' ? lim(a.x + dd * stp, RA.x0, RA.x1) : k ? RA[s].seen[k - 1] : RA.c.with; insp.pin({ kind: 'rel', id: s + x, s, x }); }
        else if (secret() && !k) return;
        else { const v = a && a.kind === 'k' ? lim(d > 0 ? Math.max(a.k + 1, Math.round(a.k * 1.15)) : d < 0 ? Math.min(a.k - 1, Math.round(a.k / 1.15)) : a.k, 1, secret() ? k : KMAX) : Math.max(1, k); insp.pin({ kind: 'k', id: 'k' + v, k: v }); }
      } else if (st.part === 'B') {
        if (j === 1) { const all = S.pooled.length, g = a && a.kind === 'rec' ? cyc(a.g, all) : 0; insp.pin(cv[1].map.hit[g][2]); }
        else if (j === 2) { const i = a && a.kind === 'cl' ? cyc(a.i, 4) : 0; insp.pin({ kind: 'cl', id: 'cl' + i, i }); }
        else { const r = a && a.kind === 'rd' ? lim(a.r + dd, 0, rd) : rd; insp.pin({ kind: 'rd', id: 'rd' + r, r }); }
      } else {
        if (wait()) return; if (j === 0) { const G = gradsNow().G; if (!G.length) { insp.pin({ kind: 'bars', id: 'bars' }); } else { const at = a && a.kind === 'gr' ? G.findIndex(g => g.i === a.i) : -1, i = at < 0 ? 0 : cyc(at, G.length); insp.pin({ kind: 'gr', id: 'gr' + G[i].i, i: G[i].i }); } }
        else if (j === 1 && st.mv === 'loss') { const n = a && a.kind === 'lb' ? cyc(a.n + (a.s === 'B' ? LB : 0), 2 * LB) : 0, s = n >= LB ? 'B' : 'A'; insp.pin({ kind: 'lb', id: 'lb' + s + n % LB, s, n: n % LB }); }
        else if (j === 1) { const R = evalC(t).A.R, n = a && a.kind === 'roc' ? lim(a.n + dd * Math.max(1, Math.round(evalC(t)[a.s].R.pts.length / 60)), 0, evalC(t)[a.s].R.pts.length - 1) : R.pts.indexOf(R.best), s = a && a.kind === 'roc' ? a.s : 'A'; insp.pin({ kind: 'roc', id: s + n, s, n }); }
        else { const v = a && a.kind === 'st' ? lim(a.t + dd, 0, t) : t; insp.pin({ kind: 'st', id: 'st' + v, t: v }); }
      }
      drawAll();
    }

    /* ---------- Inspector ---------- */
    ensure();
    const insp = PG.inspector(L.insp, { explain, idle, onPin: () => drawAll() });
    function idle() {
      if (st.part === 'A') return { kicker: 'Part A · noise and the budget', title: 'Can you tell whether one person is in the table?', color: C0('teal'),
        body: `A count over ten people is released with random noise. Two tables could have produced it: one with ${who()}, one without. <b>Differential privacy</b> asks that every output be almost equally likely under both. The budget ε (epsilon) sets how close, and noise is scaled to the <b>sensitivity</b>: adding or removing one person changes a count by at most 1.`,
        tex: ['\\Pr[M(D) \\in S] \\le e^{\\varepsilon}\\,\\Pr[M(D\') \\in S] + \\delta', `\\text{A: } b = \\frac{\\Delta_1}{\\varepsilon} = \\frac{1}{${st.eps}} = ${T(RA.A.s, 2)} \\qquad \\text{B: } \\sigma = ${T(RA.B.s, 2)}`],
        rows: [['count with / without ' + who(), `${RA.c.with} / ${RA.c.without}`], ['Laplace (A)', 'δ = 0: the bound always holds'], ['Gaussian (B)', `δ = ${dTxt(st.dA)}: it can fail`]], foot: 'Hover or click an output, a person, or a number of releases. Esc clears a pinned card.' };
      if (st.part === 'B') return { kicker: 'Part B · federated averaging', title: 'Send the model to the data', color: C0('blue'),
        body: 'In each round every client starts from the global model, takes some gradient steps on its own records, and sends back its weights. The server averages them: <b>federated averaging (FedAvg)</b>. The records stay where they are. When clients differ, many local steps pull their models apart: <b>client drift</b>. This alone is <b>not</b> differential privacy.',
        tex: 'w_{\\text{new}} = \\sum_{k=1}^{4} \\lambda_k\\, w_k, \\qquad \\lambda_k = \\frac{n_k}{n}\\ \\text{ or }\\ \\tfrac14',
        rows: wait() ? [['loss above pooled A / B', 'not trained yet'], ['client drift A / B', 'not trained yet']] : [['loss above pooled A / B', `${gapT(FA.hist[rd])} / ${gapT(FB.hist[rd])}`], ['client drift A / B', `${F(FA.hist[rd].drift, 2)} / ${F(FB.hist[rd].drift, 2)}`]], foot: 'Hover or click a client, a round, or a record on the map. Same data and code as section 7.8.' };
      const e = evalC(t), ep = epsC(t);
      return { kicker: 'Part C · private training', title: 'A model can give away who trained it', color: C0('purple'),
        body: `Run A overfits: its loss is lower on the people it trained on. An attacker who sees a low loss says “member”. Run B clips every person’s gradient to length C and adds Gaussian noise before each step (<b>DP-SGD</b>). The attack’s <b>edge</b> is the share of members found minus the share of new people wrongly accused, at the best threshold.`,
        tex: `w \\leftarrow w - \\frac{\\eta}{qn}\\Bigl(\\sum_{i \\in \\text{batch}} \\bar g_i + \\mathcal N(0, \\sigma^2 C^2 I)\\Bigr)`,
        rows: wait() ? ['edge A / B', 'edge by luck alone', 'correct on new people A / B', 'ε of B so far'].map(s => [s, 'not trained yet']) : [['edge A / B', `${F(e.A.R.adv, 3)} / ${F(e.B.R.adv, 3)}`], ['edge by luck alone', `about ${F(luck, 2)}`], ['correct on new people A / B', `${pct(e.A.E.non.acc)} / ${pct(e.B.E.non.acc)}`], ['ε of B so far', `${eTxt(ep.eps)} (δ = ${dTxt(st.dC)})`]], foot: 'Hover or click an arrow, the attack curve, or a step. Esc clears a pinned card.' };
    }
    function explain(sel) {
      if (sel.kind === 'box') return boxCard(sel.id);
      if (st.part === 'A') return explainA(sel);
      if (st.part === 'B') return explainB(sel);
      return explainC(sel);
    }
    function explainA(sel) {
      const c = RA.c, d = delta();
      if (sel.kind === 'per') { const p = A.PEOPLE[sel.i], q = A.counts(sel.i); return { kicker: 'One record', title: `${p[0]} answered ${p[1] ? 'yes' : 'no'}`, color: C0('slate'), body: p[1] ? `With ${p[0]} the count is ${q.with}, without it is ${q.without}. The noise has to hide that difference of 1.` : `The count is ${q.with} with or without ${p[0]}, so both curves coincide and a release says nothing about this person. The noise is not reduced: sensitivity is the worst case over all people.`, tex: `\\Delta_1 = \\max_{D, D'} |\\,\\text{count}(D) - \\text{count}(D')\\,| = 1`, rows: [['the real table', sel.i === st.who && !st.real ? `does not have ${p[0]}` : `has ${p[0]}`]], foot: 'Click the person in question again to take them out of the real table, or put them back.' }; }
      if (sel.kind === 'rel') {
        const o = RA[sel.s], lap = sel.s === 'A', x = sel.x, p1 = A.density(o.mech, o.s, x, c.with), p0 = A.density(o.mech, o.s, x, c.without), lr = A.logRatio(o.mech, o.s, x, c.with, c.without), r = Math.exp(Math.abs(lr)), over = Math.abs(lr) > st.eps * (1 + 1e-9);
        const body0 = c.with === c.without ? `${who()} answered no, so both tables give exactly the same chances: the ratio is 1.` : `A release of ${F(x, 2)} is <b>${F(r, r < 100 ? 2 : 0)} times</b> as likely ${lr >= 0 ? 'with' : 'without'} ${who()} as ${lr >= 0 ? 'without' : 'with'}. ${lap ? (Math.abs(Math.abs(lr) - st.eps) < 1e-9 ? 'That is the most Laplace noise ever allows: outside the two counts the ratio stays at e<sup>ε</sup>.' : 'Between the two counts the ratio is smaller than e<sup>ε</sup>.') : over ? 'That breaks e<sup>ε</sup>. For Gaussian noise the ratio keeps growing without limit; such outputs are rare.' : 'Here the ratio is below e<sup>ε</sup>, but for Gaussian noise it has no upper limit.'}`;
        const rows = [['density with ' + who(), small(p1)], ['density without', small(p0)], ['bound e^ε', F(Math.exp(st.eps), 2)], ['a 50:50 guess becomes', sure(A.posterior(lr)) + ` “${who()} is in”`]];
        if (!lap && c.with !== c.without) rows.push(['chance to break the bound', small(A.phi(0.5 / o.s - st.eps * o.s))], ['δ (only the excess counts)', dTxt(st.dA)]);
        return { kicker: `${lap ? 'A · Laplace' : 'B · Gaussian'} · one release`, title: `If the answer is ${F(x, 2)}`, color: C0(lap ? 'blue' : 'purple'), body: body0,
          tex: lap ? `\\frac{p(x \\mid ${c.with})}{p(x \\mid ${c.without})} = e^{(|x-${c.without}| - |x-${c.with}|)/b} = e^{${T(lr, 3)}} = ${T(Math.exp(lr), 3)}` : `\\frac{p(x \\mid ${c.with})}{p(x \\mid ${c.without})} = e^{((x-${c.without})^2 - (x-${c.with})^2)/(2\\sigma^2)} = e^{${T(lr, 3)}} = ${T(Math.exp(lr), 3)}`, rows, foot: 'A noisy count may be negative or not whole. Rounding it afterwards costs no privacy.' };
      }
      if (sel.kind === 'k') {
        const kk = sel.k, seen = kk <= k, ex = A.gaussEps(Math.sqrt(kk) / RA.B.s, d);
        return { kicker: 'Many releases of the same count', title: `After ${int(kk)} release${kk > 1 ? 's' : ''}`, color: C0('rose'), body: `Independent noise averages out: the attacker’s average has 1/√${kk} = ${F(1 / Math.sqrt(kk), 3)} of the noise of one release. Every release is charged, so by <b>basic composition</b> the total budget is at most kε. ${kk > 1 ? `Gaussian noise adds up more gently: all ${int(kk)} releases together are like one with σ/√k, which costs ε = ${eTxt(ex)} at δ = ${dTxt(st.dA)}.` : ''}`,
          tex: [`\\text{noise left (A)} = \\frac{\\sqrt2\\,b}{\\sqrt k} = \\frac{${T(RA.A.sd, 3)}}{\\sqrt{${kk}}} = ${T(RA.A.sd / Math.sqrt(kk), 3)}`, `k\\varepsilon = ${kk}\\cdot ${st.eps} = ${T(kk * st.eps, 1)}`],
          rows: [['noise left (B)', F(RA.B.sd / Math.sqrt(kk), 3)], ['basic composition (B)', `(${F(kk * st.eps, 1)}, ${small(kk * d)})`], ['exact ε (B), same δ', eTxt(ex)]].concat(seen ? [['average A / B', `${F(RA.A.avg[kk - 1], 2)} / ${F(RA.B.avg[kk - 1], 2)}`], [`attacker says “${who()} is in”`, `A ${sure(postOf(RA.A, kk))}, B ${sure(postOf(RA.B, kk))}`]] : [['average', 'not released yet']]), foot: 'The attacker starts at 50:50, knows both possible counts and the noise, and multiplies the ratios of all releases.' };
      }
      return null;
    }
    function explainB(sel) {
      if (sel.kind === 'cl') {
        const i = sel.i, R = FR(st.sh), H = R.hist[rd], E = R.steps;
        if (!H.ws) return { kicker: `Client ${i + 1}`, title: `${S.sizes[i]} records, ${pct(S.ones[i] / S.sizes[i])} of class 1`, color: C0(CLC[i]), body: 'No round yet. Press Train or Step.' };
        const q = H.ws[i]; return { kicker: `Client ${i + 1} · run ${st.sh}, round ${rd}`, title: `${S.sizes[i]} records, ${pct(S.ones[i] / S.sizes[i])} of class 1`, color: C0(CLC[i]),
          body: `This client started round ${rd} from the global model, took ${E} gradient step${E > 1 ? 's' : ''} on its own records and sent back \\(w_${i + 1}\\). Used alone, that model is right on ${pct(H.alone[i], 1)} of new records from all clients; the average is right on ${pct(H.acc, 1)}.`,
          tex: [`w_${i + 1} = ${PG.tex.row(q, 2)}`, `\\lambda_${i + 1} = ${R.weighted ? `\\frac{${S.sizes[i]}}{300}` : '\\frac14'} = ${T(R.lam[i], 3)}`], rows: [['distance from the new average', F(Math.hypot(...q.map((v, j) => v - H.w[j])), 3)], ['client drift (all four)', F(H.drift, 3)]] };
      }
      if (sel.kind === 'rec') {
        const p = S.clients[sel.i] && S.clients[sel.i][sel.n]; if (!p) return idle(); const w = FR(st.sh).hist[rd].w, g = L7.grad(w, [p]), v = A.invert(g);
        return { kicker: `A record of client ${sel.i + 1}`, title: 'An update can leak a record', color: C0('rose'), body: `Suppose a client sent the gradient of this one record. The last entry (for the bias) is the prediction error. Divide the others by it, and the record falls out exactly.`,
          tex: [`g = (\\sigma(z) - y)\\,(x_1, x_2, 1) = ${PG.tex.row(g, 3)}`].concat(v ? [`\\frac{g_1}{g_3} = ${T(v.x[0], 3)}, \\qquad \\frac{g_2}{g_3} = ${T(v.x[1], 3)}`] : []), rows: [['true record x', `(${F(p.x[0], 3)}, ${F(p.x[1], 3)}), class ${p.y}`], ['read from the gradient', v ? `(${F(v.x[0], 3)}, ${F(v.x[1], 3)}), class ${v.y}` : 'error 0: nothing to read']],
          foot: 'Real updates mix many records and steps, which makes this harder but gives no guarantee. Secure aggregation hides single updates; differential privacy adds a guarantee.' };
      }
      if (sel.kind === 'cen') return { kicker: 'Reference', title: 'Pooled training', color: C0('gold'), body: 'The same logistic regression trained on all 300 records in one place. Federated averaging aims for this point without moving the records.', tex: `w^* = ${PG.tex.row(S.cen, 2)}`, rows: [['test accuracy', F(S.cenAcc, 3)], ['training loss', F(S.cenLoss, 4)]] };
      if (sel.kind === 'rd') {
        const r = Math.min(sel.r, rd), a = FA.hist[r], b = FB.hist[r], row = (n, f) => [n, `${f(a)} / ${f(b)}`];
        return { kicker: 'Both runs', title: r ? `After round ${r}` : 'Before the first round', color: C0('blue'), body: r ? `Run A takes ${st.ea} local step${st.ea > 1 ? 's' : ''} per round, run B ${st.eb}. ${st.ea === 1 && st.wa || st.eb === 1 && st.wb ? 'One local step with weights by data size is exactly one gradient step on the pooled data.' : 'With more than one local step, the average of the clients is no longer a pooled gradient step.'}` : 'Both global models start at 0.',
          tex: '\\text{drift} = \\sum_k \\lambda_k \\lVert w_k - w_{\\text{new}} \\rVert', rows: [row('A / B: test accuracy', q => F(q.acc, 3)), row('loss above pooled', gapT), row('client drift', q => F(q.drift, 3)), row('distance to pooled weights', q => F(q.dist, 3)), ['gradient steps per client', `${r * st.ea} / ${r * st.eb}`]], foot: 'Test records are new draws from the same four clients.' };
      }
      return null;
    }
    function explainC(sel) {
      const g = gradsNow();
      if (sel.kind === 'gr') {
        const q = g.G.find(x => x.i === sel.i); if (!q) return idle();
        return { kicker: `Person ${q.i + 1} · step ${g.i + 1} of run B`, title: q.k < 1 ? `Cut from ${F(q.len, 2)} to ${st.C}` : `Length ${q.len < 0.01 ? 'under 0.01' : F(q.len, 2)}: kept as it is`, color: C0(q.k < 1 ? 'orange' : 'teal'), body: `Each person in the batch has a gradient of their own. Clipping scales it down to length C if it is longer, so nobody adds more than C = ${st.C} to the sum. That is the sensitivity the noise is scaled to.`,
          tex: `\\bar g_i = g_i \\cdot \\min\\Bigl(1, \\frac{C}{\\lVert g_i \\rVert}\\Bigr) = g_i \\cdot \\min\\Bigl(1, \\frac{${st.C}}{${T(q.len, 3)}}\\Bigr) = ${T(q.k, 3)}\\, g_i`, rows: [['class', q.y], ['along the batch’s sum', F(q.p[0], 3)], ['everything else', F(Math.abs(q.p[1]), 3)]], foot: 'The arrow has the true length. Horizontal: the part along the batch’s summed gradient. Vertical: the length of the other 200 directions together, so arrows drawn close may still differ.' };
      }
      if (sel.kind === 'bars') return { kicker: `Step ${g.i + 1} of run B`, title: 'Signal against noise', color: C0('rose'), body: `The clipped gradients of ${g.G.length} people add up to a vector of length ${F(g.z.sum, 2)}. The noise vector has length ${F(g.z.len, 2)}: each of the 201 weights gets its own draw with standard deviation σC = ${F(st.sg * st.C, 2)}. Only a small part of it points along the sum, and over many steps noise partly cancels while the signal adds up.`, tex: `\\lVert \\text{noise} \\rVert \\approx \\sigma C \\sqrt{201} = ${T(st.sg * st.C * Math.sqrt(201), 2)}`, rows: [['noise along any one direction', F(st.sg * st.C, 2)], ['divided by qn', F(st.q * st.n, 0)]] };
      if (sel.kind === 'roc') {
        const q = rocPt(sel), R = evalC(t)[sel.s].R, ep = epsC(t).eps; return { kicker: `${sel.s === 'A' ? 'A · plain' : 'B · private'} · membership inference`, title: isFinite(q.tau) ? `Say “member” when the loss is at most ${F(q.tau, 3)}` : 'Accuse nobody', color: C0(sel.s === 'A' ? 'blue' : 'purple'), body: `At this threshold the attacker finds ${pct(q.tpr, 1)} of the ${st.n} members and wrongly accuses ${pct(q.fpr, 1)} of 1,000 new people from the same distribution. The curve tries every threshold; the bar marks the largest gap.`,
          tex: `\\text{edge} = \\max_\\tau (\\text{TPR} - \\text{FPR}) = ${T(R.best.tpr, 3)} - ${T(R.best.fpr, 3)} = ${T(R.adv, 3)}`, rows: [['here TPR − FPR', F(q.tpr - q.fpr, 3)], ['area under the curve (AUC)', F(R.auc, 3)], ['edge by luck alone', `about ${F(luck, 2)}`], ['most that (ε, δ) allows', sel.s === 'B' && isFinite(ep) ? F(A.advCap(ep, deltaC()), 2) : '1 (no guarantee)']], foot: 'TPR: true positive rate. FPR: false positive rate. The last row limits any fixed test on one person over repeated training; this simple attack stays far below it when ε is large.' };
      }
      if (sel.kind === 'lb') { const H = lossBins(sel.s), lo = sel.n * LMAX / LB, R = evalC(t)[sel.s]; return { kicker: `${sel.s === 'A' ? 'A · plain' : 'B · private'} · losses`, title: `Loss ${F(lo, 1)} to ${sel.n === LB - 1 ? 'any higher value' : F(lo + LMAX / LB, 1)}`, color: C0('teal'), body: `${pct(H.mem[sel.n], 1)} of the members and ${pct(H.non[sel.n], 1)} of the new people fall here. Where members are more common, the attacker says “member”.`, tex: '\\ell_i = -\\bigl[y_i \\log \\hat p_i + (1-y_i)\\log(1-\\hat p_i)\\bigr]', rows: [['mean loss, members', F(R.E.mem.mean, 3)], ['mean loss, new people', F(R.E.non.mean, 3)], ['best threshold', F(R.R.best.tau, 3)]] }; }
      if (sel.kind === 'st') {
        const i = Math.min(sel.t, t), ii = i % EV && i !== t ? Math.round(i / EV) * EV : i, e = evalC(Math.min(ii, TC)), ep = epsC(i), al = ep.alpha;
        return { kicker: 'Both runs', title: `Step ${i}`, color: C0('purple'), body: st.sg ? `The accountant adds up the Rényi divergence \\(\\rho_\\alpha\\) of every step and turns the sum into ε for the chosen δ, at the order α that gives the smallest value. Random batches help: each person is used in only ${pct(st.q)} of the steps. The result is an upper bound.` : 'Without noise (σ = 0) the accountant has nothing to work with: clipping alone gives no guarantee.',
          tex: st.sg && al ? `\\varepsilon = T\\rho_\\alpha + \\frac{\\ln(1/\\delta)}{\\alpha - 1} = ${i}\\cdot ${T(ep.rho, 4)} + \\frac{${T(Math.log(1 / deltaC()), 2)}}{${al - 1}} = ${T(ep.eps, 2)}` : '\\varepsilon = ' + (i && !st.sg ? '\\infty' : '0'), rows: [['best order α', al || '–'], [`correct on new people A / B${ii !== i ? ` (step ${ii})` : ''}`, `${pct(e.A.E.non.acc, 1)} / ${pct(e.B.E.non.acc, 1)}`], ['correct on training people A / B', `${pct(e.A.E.mem.acc, 1)} / ${pct(e.B.E.mem.acc, 1)}`], ['attack edge A / B', `${F(e.A.R.adv, 3)} / ${F(e.B.R.adv, 3)}`]], foot: `δ should be far below 1/n = ${F(1 / st.n, 4)}. The accountant covers this one run, not the runs used to choose σ or C.` };
      }
      return null;
    }

    /* ---------- Inside the math ---------- */
    const ORD = { A: ['table', 'count', 'sens', 'lapS', 'gauS', 'lapR', 'gauR', 'ratio', 'budget'], B: ['global', 'c0', 'c1', 'c2', 'c3', 'avg', 'new', 'acc', 'leak'], C: ['batch', 'grads', 'clip', 'sum', 'noise', 'noisy', 'step', 'acct', 'eps', 'attack'] };
    function paintDiag() {
      if (!diag) return; if (st.mx === 'guess') { paintGuess(); return; }
      const ord = ORD[st.part], sel = insp.pinned && insp.pinned.kind === 'box' ? 'pv' + insp.pinned.id : null, dim = new Set(st.rev >= 0 ? ord.slice(st.rev + 1) : []), G = PG.dg({ sel, dim, prefix: 'pv' }); let s = '', label = '', foot = '';
      if (st.part === 'A') {
        const a = RA.A, b = RA.B, side = st.real ? 'with' : 'without', kk = Math.max(1, k);
        s += G.edge(108, 110, 126, 44, true) + G.edge(108, 110, 126, 134, true) + G.edge(234, 134, 252, 104, true) + G.edge(234, 134, 252, 180, true) + '<path class="pg-e lit" d="M234 38 H360 C384 38 376 74 400 74"/><path class="pg-e lit" d="M234 50 H346 C378 50 366 146 400 146"/>' + G.edge(356, 104, 400, 90, true) + G.edge(356, 180, 400, 166, true) + G.edge(512, 82, 532, 82, true) + G.edge(512, 158, 532, 158, true);
        s += G.node('table', 4, 86, 104, 48, 'slate', 'table', `${st.real ? 10 : 9} people`) + G.node('count', 126, 20, 108, 48, 'teal', 'count of “yes”', `${RA.c[side]} (secret)`) + G.node('sens', 126, 110, 108, 48, 'gold', 'sensitivity Δ', '1 person: 1');
        s += G.node('lapS', 252, 80, 104, 48, 'blue', 'A: b = Δ/ε', `1/${st.eps} = ${F(a.s, 2)}`) + G.node('gauS', 252, 156, 104, 48, 'purple', 'B: σ(ε, δ)', F(b.s, 2)) + G.node('lapR', 400, 58, 112, 48, 'blue', 'A: count + noise', k ? F(a.seen[k - 1], 2) : 'none yet') + G.node('gauR', 400, 134, 112, 48, 'purple', 'B: count + noise', k ? F(b.seen[k - 1], 2) : 'none yet');
        s += G.node('ratio', 532, 58, 104, 48, 'orange', 'A: ratio', k ? `${F(Math.exp(A.logRatio('lap', a.s, a.seen[kk - 1], RA.c.with, RA.c.without)), 2)} ≤ ${F(Math.exp(st.eps), 2)}` : `≤ ${F(Math.exp(st.eps), 2)}`) + G.node('budget', 532, 134, 104, 48, 'rose', 'budget k·ε', F(k * st.eps, 1));
        label = 'From the secret count to a noisy release and the budget'; foot = k ? `Numbers for release ${int(k)}. Step makes the next one.` : 'Press Step to make the first release.';
      } else if (st.part === 'B') {
        const R = FR(st.sh), H = R.hist[rd];
        [0, 1, 2, 3].forEach(i => { const y = 4 + i * 54; s += G.edge(108, 112, 134, y + 24, true) + G.edge(250, y + 24, 274, 100, true, 1 + 5 * R.lam[i], CLC[i]) + G.node('c' + i, 134, y, 116, 48, CLC[i], `client ${i + 1} · n = ${S.sizes[i]}`, H.ws ? `alone ${F(H.alone[i], 3)}` : `${R.steps} steps`); });
        s += G.edge(384, 100, 402, 100, true) + G.edge(512, 100, 532, 64, true) + G.edge(250, 190, 402, 190, true, 1.4, 'rose', true);
        s += G.node('global', 4, 88, 104, 48, 'slate', 'global model', rd ? `round ${rd - 1}` : 'all 0') + G.node('avg', 274, 76, 110, 48, 'blue', 'average', R.weighted ? 'by data size' : 'equal, 1/4 each') + G.node('new', 402, 76, 110, 48, 'purple', 'new global', H.ws ? `(${F(H.w[0], 2)}, ${F(H.w[1], 2)})` : 'none yet') + G.node('acc', 532, 40, 104, 48, 'green', 'test accuracy', F(H.acc, 3)) + G.node('leak', 402, 166, 110, 48, 'rose', 'update g', 'can leak x');
        label = 'One round of federated averaging'; foot = `Numbers for run ${st.sh}${rd ? `, round ${rd}` : ''}. Choose the run in the rail.`;
      } else {
        const q = gradsNow(), cut = q.G.filter(g => g.k < 1).length, ep = epsC(t), e = evalC(t);
        s += [[96, 114], [204, 222], [312, 330], [420, 438], [528, 546]].map(([a, b]) => G.edge(a, 50, b, 50, true)).join('') + `<path class="pg-e lit" d="M375 134 C375 90 470 110 470 74"/>` + G.edge(96, 58, 114, 158, true) + G.edge(204, 158, 222, 158, true) + `<path class="pg-e lit" d="M591 74 L591 134"/>`;
        s += G.node('batch', 4, 26, 92, 48, 'slate', 'random batch', `${q.G.length} of ${st.n}`) + G.node('grads', 114, 26, 90, 48, 'teal', 'gradients', 'per person') + G.node('clip', 222, 26, 90, 48, 'orange', `clip to ${st.C}`, `${cut} cut`) + G.node('sum', 330, 26, 90, 48, 'teal', 'sum', `length ${F(q.z.sum, 1)}`) + G.node('noise', 330, 134, 90, 48, 'rose', 'noise', `length ${F(q.z.len, 1)}`) + G.node('noisy', 438, 26, 90, 48, 'purple', 'noisy sum', `÷ qn = ${F(st.q * st.n, 0)}`) + G.node('step', 546, 26, 90, 48, 'blue', 'new weights', `step ${q.i + 1}`);
        s += G.node('acct', 114, 134, 90, 48, 'gold', 'accountant', `q ${st.q}, σ ${st.sg}`) + G.node('eps', 222, 134, 90, 48, 'purple', 'ε so far', eTxt(ep.eps)) + G.node('attack', 546, 134, 90, 48, 'orange', 'attack edge', F(e.B.R.adv, 2));
        label = 'One step of differentially private stochastic gradient descent'; foot = `Numbers for step ${q.i + 1} of run B.`;
      }
      const rv = st.rev >= 0 ? `Box ${st.rev + 1} of ${ord.length}` : 'Click a box, or Replay to go through them in order.';
      diag.innerHTML = `<div class="pv-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶&#xFE0E;</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous box">‹</button><button type="button" class="btn" data-act="next" aria-label="Next box">›</button><span>${rv}</span></div><div class="pg-svgx">${G.svg(222, s, label)}</div><p class="pg-note">${foot}</p>`;
    }
    function onPanelBtn(e) {
      const btn = e.target.closest('[data-act]'); if (!btn) return; const n = ORD[st.part].length, act = btn.dataset.act;
      if (act === 'replay') {
        if (replayT) { stopReplay(); paintDiag(); return; }
        if (PG.reduced()) { st.rev = n - 1; showRev(); return; }
        st.rev = 0; replayT = setInterval(() => { if (dead || st.rev >= n - 1) { stopReplay(); if (!dead) paintDiag(); return; } st.rev++; showRev(); }, 2200); showRev(); return;
      }
      stopReplay(); st.rev = Math.max(0, Math.min(n - 1, (st.rev < 0 ? (act === 'next' ? -1 : n) : st.rev) + (act === 'next' ? 1 : -1))); showRev();
    }
    function showRev() { insp.pin({ kind: 'box', id: ORD[st.part][st.rev] }); paintDiag(); }
    function onBox(id) { if (st.mx !== 'pipe' || !id.startsWith('pv')) return; stopReplay(); const b = id.slice(2); st.rev = -1; insp.toggle({ kind: 'box', id: b }); paintDiag(); }
    function boxCard(id) {
      const mk = (kicker, title, color, bodyT, tex, rows) => ({ kicker, title, color: C0(color), body: bodyT, tex, rows });
      if (st.part === 'A') {
        const a = RA.A, b = RA.B, c = RA.c, side = st.real ? 'with' : 'without', x = k ? a.seen[k - 1] : null, cl = A.classicSigma(st.eps, delta());
        return { table: () => mk('Input', 'A table with one row per person', 'slate', `Neighboring tables differ in one whole person: here ${who()} is in or out.`, null, [['with ' + who(), '10 people'], ['without ' + who(), '9 people']]),
          count: () => mk('Query', 'The exact answer stays secret', 'teal', 'Publishing the exact count together with other facts could reveal one person’s answer.', null, [['real count', c[side]]]),
          sens: () => mk('Sensitivity', 'How much can one person change the answer?', 'gold', 'Adding or removing one person moves a count by 0 or 1, never more. The noise is scaled to this worst case. For one number, the L1 and L2 sensitivities are the same.', '\\Delta_1 = \\Delta_2 = 1'),
          lapS: () => mk('A · scale', 'Laplace: b = Δ₁/ε', 'blue', 'Halve ε and the noise doubles. This gives pure ε-differential privacy: the bound holds for every output.', `b = \\frac{\\Delta_1}{\\varepsilon} = \\frac{1}{${st.eps}} = ${T(a.s, 3)},\\qquad \\text{standard deviation } \\sqrt2\\, b = ${T(a.sd, 3)}`),
          gauS: () => mk('B · scale', 'Gaussian: solve for σ', 'purple', `The exact condition (Balle and Wang, 2018) with r = Δ₂/σ is solved for the smallest σ. Section 7.8 uses the classic formula, proved for ε < 1.`, `\\Phi\\bigl(\\tfrac r2 - \\tfrac{\\varepsilon}{r}\\bigr) - e^{\\varepsilon}\\,\\Phi\\bigl(-\\tfrac r2 - \\tfrac{\\varepsilon}{r}\\bigr) = \\delta`, [['exact σ', F(b.s, 3)], ['classic √(2 ln(1.25/δ))/ε', F(cl, 3)], ['δ the classic σ really gives', small(A.gaussDelta(st.eps, 1 / cl))], ['δ promised', dTxt(st.dA)]]),
          lapR: () => mk('A · release', 'Count + Laplace noise', 'blue', 'Only this number leaves the table.', x == null ? null : `${c[side]} ${x - c[side] < 0 ? '-' : '+'} ${T(Math.abs(x - c[side]), 3)} = ${T(x, 3)}`),
          gauR: () => mk('B · release', 'Count + Gaussian noise', 'purple', 'Made from the same random number as A, so the two are easy to compare.', k ? `${c[side]} ${b.seen[k - 1] - c[side] < 0 ? '-' : '+'} ${T(Math.abs(b.seen[k - 1] - c[side]), 3)} = ${T(b.seen[k - 1], 3)}` : null),
          ratio: () => (k ? explainA({ kind: 'rel', s: 'A', x }) : mk('A · ratio', 'At most e^ε', 'orange', 'Make a release first.', null)), budget: () => explainA({ kind: 'k', k: Math.max(1, k) }) }[id]();
      }
      if (st.part === 'B') {
        const R = FR(st.sh), H = R.hist[rd];
        if (/^c\d$/.test(id)) return explainB({ kind: 'cl', i: +id[1] });
        return { global: () => mk('Server', 'The global model goes out', 'slate', 'Every client gets the same weights.', `w = ${PG.tex.row(H.from || [0, 0, 0], 2)}`),
          avg: () => mk('Server', 'A weighted mean of the weights', 'blue', R.weighted ? 'Clients count by their number of records, as they would in pooled training.' : 'Every client counts the same, so small clients gain influence. This aims at a different goal than pooled training.', `w_{\\text{new}} = ${R.lam.map((l, i) => `${T(l, 2)}\\,w_${i + 1}`).join(' + ')}`),
          new: () => mk('Result', 'The new global model', 'purple', 'It becomes the start of the next round.', `w_{\\text{new}} = ${PG.tex.row(H.w, 3)}`, [['distance to pooled weights', F(H.dist, 3)]]),
          acc: () => explainB({ kind: 'rd', r: rd }), leak: () => explainB({ kind: 'rec', i: 0, n: 0 }) }[id]();
      }
      const q = gradsNow(), G = q.G, big = G.length ? G.reduce((a, b) => (b.len > a.len ? b : a)) : null;
      return { batch: () => mk('Sampling', 'Each person joins with probability q', 'slate', 'This is Poisson sampling: batch sizes vary. The accountant relies on it, because nobody can know who took part in a step.', null, [['q', st.q], ['expected size qn', F(st.q * st.n, 0)], ['this batch', G.length]]),
        grads: () => (big ? explainC({ kind: 'gr', i: big.i }) : mk('Gradients', 'Nobody in this batch', 'teal', 'An empty batch still gets noise.', null)), clip: () => mk('Clipping', `No gradient longer than C = ${st.C}`, 'orange', 'Clipping limits what one person can add to the sum. It also distorts the average when it cuts many gradients.', '\\bar g_i = g_i \\min\\bigl(1, C/\\lVert g_i\\rVert\\bigr)', [['cut in this batch', `${G.filter(g => g.k < 1).length} of ${G.length}`], ['longest gradient', big ? F(big.len, 3) : '–']]),
        sum: () => explainC({ kind: 'bars' }), noise: () => explainC({ kind: 'bars' }), noisy: () => mk('Release', 'The only thing the update sees', 'purple', 'The noisy sum is divided by the expected batch size qn, not by the real one, which would itself reveal something.', `\\tilde g = \\frac{1}{qn}\\Bigl(\\sum_i \\bar g_i + z\\Bigr), \\quad qn = ${T(st.q * st.n, 0)}`),
        step: () => mk('Update', 'One gradient step', 'blue', 'Everything computed from the noisy sum is as private as the sum itself.', `w \\leftarrow w - \\eta\\,\\tilde g, \\quad \\eta = ${A.SET.lr}`), acct: () => mk('Accountant', 'The cost of one step', 'gold', 'The Rényi divergence of order α between a step with and a step without one person (Mironov, Talwar and Zhang, 2019). Costs of steps add up.', '\\rho_\\alpha = \\frac{1}{\\alpha-1}\\ln\\sum_{i=0}^{\\alpha}\\binom{\\alpha}{i} q^i (1-q)^{\\alpha-i} e^{(i^2-i)/(2\\sigma^2)}', [2, 4, 8, 16].map(al => [`ρ at α = ${al}`, st.sg ? F(A.rho(al, st.q, st.sg), 4) : '∞'])),
        eps: () => explainC({ kind: 'st', t }), attack: () => { const R = evalC(t).B.R; return explainC({ kind: 'roc', s: 'B', n: R.pts.indexOf(R.best) }); } }[id]();
    }

    /* ---------- Guess first ---------- */
    function guessQ() {
      const odd = st.gq[st.part] % 2 === 1;
      if (st.part === 'A') return odd ? { id: 'sure', q: `At ε = ${st.eps}, how sure can the attacker be about ${who()} after 100 Laplace releases?`, opts: [['coin', 'Under 60%', 'slate'], ['lean', '60 to 90%', 'teal'], ['likely', '90 to 99%', 'gold'], ['sure', 'Over 99%', 'rose']] }
        : { id: 'noise', q: 'You average 100 noisy releases of the same count. How much noise is left?', opts: [['all', 'The same', 'slate'], ['half', 'Half', 'teal'], ['tenth', 'One tenth', 'gold'], ['hundredth', 'One hundredth', 'rose']] };
      if (st.part === 'B') return odd ? { id: 'alone', q: `After ${ROUNDS} rounds of run B, how does its weakest client model alone compare with the average?`, opts: [['same', 'Within 2 points', 'green'], ['some', '2 to 10 points worse', 'gold'], ['lots', 'More than 10 points worse', 'rose']] }
        : { id: 'closer', q: `After ${ROUNDS} rounds, which run has a training loss closer to pooled training?`, opts: [['A', `A: ${st.ea} local step${st.ea > 1 ? 's' : ''}`, 'blue'], ['B', `B: ${st.eb} local step${st.eb > 1 ? 's' : ''}`, 'purple'], ['same', 'No real difference', 'slate']] };
      return odd && st.sg ? { id: 'eps', q: `You halve the noise multiplier from σ = ${st.sg} to ${+(st.sg / 2).toFixed(2)}. How does ε after ${TC} steps change?`, opts: [['little', 'Less than 1.5 times', 'green'], ['double', 'Roughly doubles', 'gold'], ['more', 'More than 2.5 times', 'rose']] }
        : { id: 'adv', q: 'Run B trains with clipping and noise. What happens to the attacker’s edge, compared with plain run A?', opts: [['gone', 'Gone: down to luck', 'green'], ['less', 'Smaller, still there', 'gold'], ['same', 'About the same', 'rose']] };
    }
    function answer(g) {
      if (g.id === 'noise') return ['tenth', `One release of A has a standard deviation of ${F(RA.A.sd, 2)}, the average of 100 has ${F(RA.A.sd / 10, 3)}: 1/√100. Basic composition charges 100 × ε = ${F(100 * st.eps, 0)} for it.`];
      if (g.id === 'sure') { const p = st.real ? postOf(RA.A, 100) : 1 - postOf(RA.A, 100); return [A.sureBucket(p), RA.c.with === RA.c.without ? `${who()} answered no: the releases carry no information about this person.` : `The attacker is ${sure(p)} sure. One release allows at most ${sure(Math.exp(st.eps) / (1 + Math.exp(st.eps)))}.`]; }
      if (g.id === 'closer') { const a = FA.hist[ROUNDS], b = FB.hist[ROUNDS]; return [A.closerBucket(a.gap, b.gap), `Loss above pooled training: A ${gapT(a)}, B ${gapT(b)}.`]; }
      if (g.id === 'alone') { const q = FB.hist[ROUNDS], m = Math.min(...q.alone); return [A.aloneBucket(q.acc, m), `The average scores ${F(q.acc, 3)}, the weakest client model ${F(m, 3)}.`]; }
      if (g.id === 'eps') { const a = epsC(TC).eps, b = A.accountant(st.q, st.sg / 2, deltaC()).at(TC).eps; return [A.epsBucket(b / a), `ε goes from ${eTxt(a)} to ${eTxt(b)}: ${F(b / a, 1)} times.`]; }
      const e = evalC(TC); return [A.advBucket(e.A.R.adv, e.B.R.adv, luck), `Edge: plain ${F(e.A.R.adv, 2)}, private ${F(e.B.R.adv, 2)}, luck about ${F(luck, 2)}. Correct on new people: ${pct(e.A.E.non.acc)} and ${pct(e.B.E.non.acc)}.`];
    }
    function paintGuess() {
      if (!diag || st.mx !== 'guess') return;
      const g = st.guess != null && st.gObj ? st.gObj : guessQ(); let v = 'Pick an answer. The lab starts when you do.';
      if (st.guess != null && finished()) { const [ans, why] = answer(g), ok = ans === st.guess; v = `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b> The answer: ${esc(g.opts.find(o => o[0] === ans)[1])}. ${why}<br><button type="button" class="btn" data-next>Next question</button>`; }
      else if (st.guess != null) v = st.part === 'A' ? 'Releasing…' : 'Training…';
      diag.innerHTML = `<div class="pv-guess">${PG.guessCard({ question: esc(g.q), options: g.opts, score: st.score[st.part] })}<div class="pv-verdict" aria-live="polite">${v}</div></div>`;
      const nx = diag.querySelector('[data-next]'); if (nx) nx.onclick = () => { st.guess = null; toStart(); refresh(); paintGuess(); };
      diag.querySelectorAll('[data-guess]').forEach(b => {
        if (st.guess != null) { b.disabled = true; if (b.dataset.guess === st.guess) b.setAttribute('aria-pressed', 'true'); }
        b.onclick = () => { if (st.guess != null) return; st.guess = b.dataset.guess; st.gObj = g; st.scored = false; toStart(); refresh(); paintGuess(); playT = setTimeout(() => runs[st.part].play(), 50); };
      });
    }
    function guessNudge() { const v = diag && diag.querySelector('.pv-verdict'); if (v) v.innerHTML = '<b class="no">Guess first:</b> pick an answer above, and the lab starts.'; }
    function reveal() { if (st.mx !== 'guess' || st.guess == null || !finished()) return; if (!st.scored) { st.scored = true; const s = st.score[st.part]; s[1]++; if (answer(st.gObj)[0] === st.guess) s[0]++; st.gq[st.part]++; } paintGuess(); }
    function guessReset() { if (st.mx !== 'guess') return; clearTimeout(playT); st.guess = null; toStart(); paintGuess(); }

    /* ---------- link ---------- */
    function save() {
      matchScen(); const S0 = A.SET, df = (v, d) => (v === d ? null : v), sc = curS();
      api.save({ p: df(st.part, 'A'), mx: df(st.mx, 'classic'), e: df(st.eps, 1), d: df(st.dA, 5), who: df(st.who, 0), in: st.real ? null : 0, sa: df(st.sa, 4), k: df(st.kn, KMAX),
        h: df(st.h, 1), ea: df(st.ea, 1), eb: df(st.eb, 100), wa: st.wa ? null : 0, wb: st.wb ? null : 0, sh: df(st.sh, 'B'), cv: df(st.cur, 'gap'),
        n: df(st.n, S0.n), q: df(st.q, S0.q), sg: df(st.sg, S0.sigma), C: df(st.C, S0.C), dc: df(st.dC, 4), sc: df(st.sc, 1), mv: df(st.mv, 'roc'), sn: st.scn, sv: sc && st.sv >= 0 ? sc.variants[st.sv].key : null });
      paintScen();
    }

    /* ---------- start ---------- */
    scBar = PG.scenarios(body, {
      list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: applyScen, leave: leaveScen, compare: () => 'Show the results of all versions below each other', onCompare: compareAll,
      free: ['Every setting is yours. Or pick a scenario: it sets up one question about privacy, with three or four versions to compare.', 'The first four publish a count (Part A), the last four train a model (Part C). For federated training, open the Federated learning lab.'],
      changed: 'You changed a setting. The versions above are still there: click one to go back to it.'
    });
    enter();
    const offR = PG.onResize(L.stage, () => drawAll()), offT = PG.onTheme(() => drawAll());
    void noteLeak;

    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Run.</b> Every part opens before its run. Guess what will happen, then press <i>Release</i> or <i>Train</i>, or <i>Step</i> to go one step at a time. New people or new random numbers start again from nothing. After a run, a slider shows its new result at once.</li>
<li><b>Scenarios.</b> The bar at the top holds eight ready-made questions, each with three or four versions. Click a version to load its settings and run it, or <i>Compare all</i> to see every result on one board. <i>Tutorial</i> opens the lesson about it. Free play gives you all settings.</li>
<li><b>Part A, noise and the budget.</b> Choose ε and press <i>Release</i>. Each release adds fresh noise to the same count, once for the table with one person and once for the table without. Click any output to see how much more likely it is under one table. Below, an attacker averages the releases while the budget adds up.</li>
<li><b>Part B, federated averaging (FedAvg).</b> Set how different the clients are and how many local steps runs A and B take, then press <i>Train</i>. Click a record on the map to see what its gradient gives away. For more clients, other methods, traffic and secure sums, open the <a href="#play-federated">Federated learning lab</a>.</li>
<li><b>Part C, private training.</b> Run A trains plainly, run B with differentially private stochastic gradient descent (DP-SGD): clip each person’s gradient, add noise. Read the accuracy, the budget ε, and how well an attacker can tell who was in the training data.</li></ul>
<h2>Things to try</h2>
<ul><li>Scenario “Ask again and again”: press <i>Release</i>, then <i>New random numbers</i> and <i>Release</i> again, a few times. After 10 answers the attacker is sometimes wrong, after 100 almost never.</li>
<li>Scenario “Where to clip?”: choose <i>C = 0.2</i>, press <i>Train</i>, then set σ to 4. ε falls to 3.0, and the model gets worse.</li>
<li>Part A: halve ε. Both kinds of noise get larger, and Laplace noise exactly doubles.</li>
<li>Part A: click far to the right in both plots. The Laplace ratio stops at e<sup>ε</sup>; the Gaussian ratio keeps growing.</li>
<li>Part A: choose Ben, who answered no. Both curves coincide, yet the noise stays the same: it covers the worst case.</li>
<li>Part B: at h = 1, compare 1 and 100 local steps. The client drift is 0.18 against 2.62, and the loss of run B stays 0.029 above pooled training. At h = 0, 100 steps cost almost nothing.</li>
<li>Part C: set σ to 0. Clipping alone leaves the attacker’s edge as large as in plain training, and ε is infinite.</li>
<li>Part C: go from 100 to 800 people with the same σ and q. ε stays the same, the private model becomes much more accurate, and the edge of both models shrinks towards luck: with less overfitting there is less to find.</li></ul>
<h2>What is simplified</h2>
<ul><li>All tables and people are made up. The federated data, rounds and pooled model are those of section 7.8 (same code).</li>
<li>Neighboring tables differ by adding or removing one person. The Gaussian noise uses the exact condition; section 7.8 shows the classic formula, which needs more noise than necessary for ε below 1 and can be too small for large ε.</li>
<li>Part C is logistic regression with 200 features, small enough to train in your browser and to overfit. The members’ edge is measured with one simple attack (a loss threshold). A stronger attack could do better, and a small edge does not prove privacy: ε is the guarantee.</li>
<li>ε is an upper bound from a Rényi accountant with whole orders α up to 512. It covers one training run. Choosing σ, C or the number of steps by looking at private data costs budget too, which the lab does not charge.</li></ul>
<h2>References</h2>
<ul><li>C. Dwork, A. Roth, The algorithmic foundations of differential privacy, Foundations and Trends in Theoretical Computer Science, 2014.</li>
<li>B. Balle, Y.-X. Wang, Improving the Gaussian mechanism for differential privacy: analytical calibration and optimal denoising, ICML 2018.</li>
<li>H. B. McMahan, E. Moore, D. Ramage, S. Hampson, B. Agüera y Arcas, <a href="https://arxiv.org/abs/1602.05629">Communication-efficient learning of deep networks from decentralized data</a>, AISTATS 2017.</li>
<li>M. Abadi and others, <a href="https://arxiv.org/abs/1607.00133">Deep learning with differential privacy</a>, ACM CCS 2016.</li>
<li>I. Mironov, K. Talwar, L. Zhang, Rényi differential privacy of the sampled Gaussian mechanism, 2019.</li>
<li>R. Shokri, M. Stronati, C. Song, V. Shmatikov, <a href="https://arxiv.org/abs/1610.05820">Membership inference attacks against machine learning models</a>, IEEE Symposium on Security and Privacy 2017.</li>
<li>S. Yeom, I. Giacomelli, M. Fredrikson, S. Jha, Privacy risk in machine learning: analyzing the connection to overfitting, IEEE Computer Security Foundations Symposium 2018 (the loss-threshold attack).</li></ul>`);

    return { destroy() { dead = true; body.classList.remove('pv-lab'); stopAll(); offR(); offT(); offs.forEach(f => f()); insp.destroy(); scBar.remove(); modeBar.destroy(); } };
  });
})();
