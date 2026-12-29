/* Playgrounds · Fairness and bias lab (#play-fairness).
   Part A, Thresholds: the score densities of two groups (section 1.4's loan case) with one shared threshold or one per
     group, both confusion matrices, four rates per group with their gaps, and both ROC curves. Run sweeps the threshold.
   Part B, Criteria: the most accurate rule under one threshold, no constraint, demographic parity, equal opportunity or
     equalized odds; the ROC plane with what both groups can reach; the accuracy along the search (Run walks it); a table of
     what each criterion satisfies and costs. Equalized odds may need a lottery: rates there are expected rates.
   Part C, Why not all: the same TPR and FPR in both groups, different base rates, so different precision. Run draws people.
   Part B opens before its search. Parts A and C need no run: their pictures belong to the threshold and the rates as they stand.
   Modes (link parameter mx): Classic; Inside the math (block diagram with Replay); Detective (one score,
     group A or B, all five rules of Part B side by side; it has no parts); Guess first.
   Scenarios (link parameters sn, sv): ready-made settings with three or four versions (fairness-algo.js). A board on top keeps
     the rates of every version seen; the ROC, search and precision plots show the other versions as numbered gray marks.
   Your data (Parts A and B): a 0/1 outcome, a score and a group column.
   Channels: group A = blue, circle, solid line; group B = purple, square, dashed line. Positive outcome = orange,
   negative = teal, mistakes = hatched. */
(function () {
  'use strict';
  const A = window.PGA.fairness, esc = PG.esc, F = PG.fmt, T = PG.tex.n;
  const MIXES = [
    ['classic', 'Classic', ''],
    ['pipe', 'Inside the math', 'A block diagram of the computation with the current numbers. Replay builds it one box at a time; click a box for its math.'],
    ['detective', 'Detective', 'One person, five rules. Move the score and see under which rules the decision depends on the group.'],
    ['guess', 'Guess first', 'Make a guess, then the lab runs and shows whether you were right.']
  ];
  const CR = Object.keys(A.CRIT), KS = 100, CAP = 300;
  const C0 = n => `var(--p-${n})`, int = v => Math.round(v).toLocaleString('en-US');
  const pct = (v, d) => (isFinite(v) ? (100 * v).toFixed(d == null ? 1 : d) + '%' : '–');
  const pts = (v, d) => (isFinite(v) ? (100 * v).toFixed(d == null ? 1 : d) : '–');
  const R3 = v => (isFinite(v) ? T(v, 3) : '\\text{–}');
  const RATE = { sel: ['Selection rate', 'Selection'], tpr: ['True positive rate (TPR)', 'TPR'], fpr: ['False positive rate (FPR)', 'FPR'], ppv: ['Precision', 'Precision'] };

  if (!document.getElementById('fairness-style')) {
    const s = document.createElement('style'); s.id = 'fairness-style';
    s.textContent = '.pg-stage.fa-stage{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1.08fr) minmax(0,1fr)}'
      + '.pg-stage.fa-stage.fa-B{grid-template-rows:minmax(0,1fr) auto}'
      + '.pg-stage.fa-mix{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:auto;align-content:start}'
      + '.pg-stage.fa-mix>.pg-cv{height:19em}'
      + '.pg-stage .fa-wide,.pg-stage.fa-mix>.pg-dpanel{grid-column:1/-1}.pg-stage.fa-mix>.pg-dpanel{order:-1}'
      + '.fa-lab .pg-runinfo{flex-basis:100%;min-height:2.8em}'
      + '.pg-note.fa-n2{min-height:2.9em}.pg-note.fa-n3{min-height:4.35em}.pg-note.fa-n4{min-height:5.8em}'
      + '.fa-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em;font-size:.92em;color:var(--ink-2)}'
      + '.fa-src{font-size:.86em;line-height:1.4;padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--sunk);display:flex;flex-direction:column;gap:.3em}'
      + '.fa-cite{font-size:.9em;color:var(--ink-2)}.fa-msg{color:var(--warn)}'
      + '.fa-tw{min-width:0;border:1px solid var(--line);border-radius:8px;background:var(--surface);padding:.35em .6em .5em}'
      + '.fa-tab{width:100%;border-collapse:collapse;font:600 .84em var(--ui)}.fa-tab th,.fa-tab td{padding:.3em .3em;text-align:right;border-bottom:1px solid var(--line)}.fa-tab tr:last-child>*{border-bottom:0}'
      + '.fa-tab thead th{font-weight:600;color:var(--ink-2);font-size:.92em;vertical-align:bottom;padding-top:.1em}.fa-tab th:first-child{text-align:left}'
      + '.fa-tab tbody tr{cursor:pointer}.fa-tab tbody tr:hover{background:color-mix(in srgb,var(--p-rose) 7%,var(--surface))}.fa-tab tbody tr.on{background:color-mix(in srgb,var(--p-rose) 14%,var(--surface));box-shadow:inset 4px 0 0 var(--p-rose)}'
      + '.fa-tab td{font-family:var(--mono);white-space:nowrap}.fa-tab td.ok{color:var(--good);font-weight:700}'
      + '.fa-tab button{all:unset;cursor:pointer;font:600 1em var(--ui);color:var(--ink);padding-left:.35em}.fa-tab button:focus-visible{outline:2px solid var(--p-blue);outline-offset:2px}'
      + '.pg-stage.fa-mix.fa-det>.pg-cv{height:25em}.fa-dt tbody th,.fa-dt tbody td{height:1.95em;box-sizing:border-box}.fa-dt td{font-family:var(--ui)}.fa-dt td.diff{font-weight:700;color:var(--p-rose)}.fa-dt td.yes{font-weight:700}.fa-dh{margin:.1em 0 .5em;font:600 1.02em/1.4 var(--ui);text-align:center;min-height:1.4em}.fa-say{margin:.6em 0 0;min-height:4.4em}.fa-say+.pg-note{margin:.3em 0 0}'
      + '.fa-guess{min-height:22em}.fa-guess .pg-guess{padding:.4em}.fa-verdict{text-align:center;margin:.3em 0 0;min-height:5.6em}'
      + '.fa-guess .btn:disabled{opacity:.5;cursor:default}.fa-guess .btn[aria-pressed=true]{opacity:1;background:color-mix(in srgb,var(--c) 18%,var(--surface));font-weight:700}'
      + '.fa-verdict b.ok{color:var(--good)}.fa-verdict b.no{color:var(--warn)}'
      + '.pg-stage.fa-stage.fa-sc{grid-template-rows:auto minmax(0,1.08fr) minmax(0,1fr)}.pg-stage.fa-stage.fa-B.fa-sc{grid-template-rows:auto minmax(0,1fr) auto}'
      + '.fa-board{grid-column:1/-1;order:-2;border:1px solid var(--line);border-radius:10px;background:var(--surface);padding:.45em .6em .5em}@media (min-width:761px){.pg-lab.pg-grow.pg-stick .pg-stage.fa-sc{position:relative;top:auto;height:calc(var(--pg-h) + 14em)}}'
      + '.fa-hd,.fa-bv{display:grid;grid-template-columns:minmax(0,1.35fr) repeat(var(--n),minmax(0,1fr));gap:.9em;align-items:center;box-sizing:border-box;width:100%;font:600 .8em/1.25 var(--ui)}'
      + '.fa-hd{padding:0 .6em 0 calc(.6em + 5px);color:var(--ink-2);margin-bottom:.3em;min-height:2.5em;align-items:end}.fa-hd b{color:var(--ink)}'
      + '.fa-bv{all:unset;box-sizing:border-box;cursor:pointer;display:grid;grid-template-columns:minmax(0,1.35fr) repeat(var(--n),minmax(0,1fr));gap:.9em;align-items:center;width:100%;height:3.2em;padding:0 .6em;border-left:5px solid var(--c);border-radius:6px;font:600 .8em/1.25 var(--ui);color:var(--ink)}.fa-bv+.fa-bv{margin-top:.2em}'
      + '.fa-bv:hover{background:color-mix(in srgb,var(--c) 9%,var(--surface))}.fa-bv.on{background:color-mix(in srgb,var(--c) 15%,var(--surface));box-shadow:inset 0 0 0 1.5px var(--c)}.fa-bv:focus-visible{outline:2px solid var(--p-blue);outline-offset:1px}'
      + '.fa-bv .nr{display:inline-block;min-width:1.5em;margin-right:.5em;border-radius:.4em;text-align:center;background:color-mix(in srgb,var(--c) 22%,var(--surface))}.fa-bv .wt{grid-column:2/-1;font-weight:500;color:var(--ink-2)}'
      + '.fa-db{display:block}.fa-db i{display:block;position:relative;height:1.15em;margin:0 .45em}.fa-db i::before{content:"";position:absolute;left:-.45em;right:-.45em;top:calc(50% - 2px);height:4px;border-radius:2px;background:color-mix(in srgb,var(--p-slate) 20%,var(--surface))}'
      + '.fa-db s{position:absolute;top:calc(50% - 2.5px);height:5px;background:var(--p-rose)}.fa-db u{position:absolute;top:50%;width:.8em;height:.8em;margin:-.4em 0 0 -.4em;box-sizing:border-box;background:var(--p-purple);border-radius:.12em;box-shadow:0 0 0 1.5px var(--surface)}.fa-db u.a{background:var(--p-blue);border-radius:50%}.fa-db.same u.b{width:1.15em;height:1.15em;margin:-.575em 0 0 -.575em}'
      + '.fa-db b{display:block;text-align:center;font:600 .95em/1.2 var(--mono);white-space:nowrap}.fa-db b.ok{color:var(--good)}'
      + '@media (max-width:760px){.fa-hd,.fa-bv{grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:.1em .45em;font-size:.74em}.fa-hd>:first-child,.fa-bv>:first-child{grid-column:1/-1}.fa-bv{height:5.4em;align-content:center}.fa-bv .wt{grid-column:1/-1;height:2.4em}.fa-hd{min-height:0}.fa-board{padding:.4em}}'
      + '@media (max-width:760px){.fa-lab .pg-stage.fa-B~.pg-insp,.fa-lab:has(.fa-B) .pg-insp{min-height:43em}}'
      + '@media (max-width:760px){.pg-stage.fa-stage.fa-sc,.pg-stage.fa-stage.fa-B.fa-sc{grid-template-rows:auto}.pg-stage.fa-stage,.pg-stage.fa-stage.fa-B,.pg-stage.fa-mix{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}'
      + '.pg-stage.fa-stage>.pg-cv,.pg-stage.fa-mix>.pg-cv{min-height:0;height:80vw}.pg-stage.fa-stage>.pg-cv.fa-tall,.pg-stage.fa-mix>.pg-cv.fa-tall{height:104vw}'
      + '.fa-tw{padding:.3em}.fa-tab{font-size:.78em}.fa-tab th,.fa-tab td{padding:.4em .15em}.pg-stage.fa-mix:not(.fa-g)>.pg-dpanel{min-height:19.5em}.pg-stage.fa-mix.fa-det>.pg-cv{height:88vw}.fa-dh{min-height:2.8em}.fa-say{min-height:10.5em}.fa-guess{min-height:32em}.fa-verdict{min-height:11em}}';
    document.head.appendChild(s);
  }

  PG.register('fairness', function (body, api) {
    const Q = api.params, HAS_DATA = !!(PG.data && window.PGA.data);
    const num = (v, lo, hi, d) => { const x = +v; return v != null && v !== '' && isFinite(x) ? Math.max(lo, Math.min(hi, x)) : d; };
    const step = (v, s) => Math.round(Math.round(v / s) * s * 1e6) / 1e6;
    const sc0 = A.SCEN[Q.sc] ? Q.sc : 'sec', S0 = A.SCEN[sc0];
    const st = {
      part: ['A', 'B', 'C'].includes(Q.p) ? Q.p : 'A', mx: MIXES.some(m => m[0] === Q.mx) ? Q.mx : 'classic',
      sc: sc0, pa: num(Q.pa, 0.02, 0.98, S0.A.base), pb: num(Q.pb, 0.02, 0.98, S0.B.base), da: num(Q.da, 0, 3.5, S0.A.d), db: num(Q.db, 0, 3.5, S0.B.d), sh: num(Q.sh, 0.05, 0.95, S0.B.share),
      lk: Q.lk !== '0', ta: num(Q.ta, -1e9, 1e9, 0.5), tb: num(Q.tb, -1e9, 1e9, 0.5), cr: CR.includes(Q.cr) ? Q.cr : 'odds',
      qa: step(num(Q.qa, 0.02, 0.98, 0.2), 0.02), qb: step(num(Q.qb, 0.02, 0.98, 0.8), 0.02), tp: step(num(Q.tp, 0, 1, 0.8), 0.05), fp: step(num(Q.fp, 0, 1, 0.2), 0.05), sd: Math.round(num(Q.sd, 1, 999, 1)),
      d: HAS_DATA && ['own', 'loan', 'service'].includes(Q.d) ? Q.d : 'made', ga: Math.round(num(Q.ga, 0, 7, 0)), gb: Math.round(num(Q.gb, 0, 7, 1)),
      rev: -1, guess: null, gObj: null, scored: false, score: { A: [0, 0], B: [0, 0], C: [0, 0] }, gq: { A: 0, B: 0, C: 0 }
    };
    if (st.lk) st.tb = st.ta;
    st.s = num(Q.s, -1e9, 1e9, 0.55); st.back = null; let walk = -1;            // Detective: the score, the part to return to, the Run step
    st.scn = null; st.sv = -1; st.shown = {};      // the scenario, its version (-1: settings changed by hand) and the versions seen so far
    { const s0 = A.scenario(Q.sn); if (s0 && s0.part === st.part && st.d === 'made') { st.scn = s0.key; st.sv = s0.variants.findIndex(v => v.key === Q.sv); } }
    let scBar = null;
    const detOn = () => st.mx === 'detective'; if (detOn()) { st.back = st.part; st.part = 'B'; }
    let dead = false, playT = 0, replayT = 0, EXT = null, extMsg = '', thrMsg = '';
    let cur = null, GG = null, dom = { lo: 0, hi: 1 }, sols = {}, trs = {}, hp = {};     // groups, guessing groups, score axis, solutions, search curves, hull points
    let sweep = -1, run = -1, gstep = -1, focusG = 'A';                                  // Part A sweep step, Part B search step (-1: finished), guess run, group that the keys move
    let ppl = null, nP = CAP;                                                            // Part C people, how many are drawn
    const guessing = () => st.mx === 'guess', own = () => st.d !== 'made' && !!EXT;
    // Part B opens before its search. did: the criteria searched so far; from then on the settings update their finished picture.
    // Other groups, another part or scenario and Reset go back to the start.
    const full = () => Object.fromEntries(CR.map(k => [k, 1]));
    let did = api.finished ? full() : {};
    const ran = () => part() !== 'B' || !!did[st.cr], fresh = () => st.mx === 'classic' && !ran(), wait = () => fresh() && run === 0;
    const hid = c => st.mx === 'classic' && !did[c];      // the result of criterion c is not shown yet
    function toStart() { if (fresh()) { runB.stop(); run = 0; } else run = -1; }
    function startOver() { runB.stop(); did = api.finished ? full() : {}; if (!api.finished && part() === 'B') st.shown = {}; toStart(); }
    function ended() { if (fresh() && run < 0 && okB()) { did[st.cr] = 1; paintScen(); } }
    function wipe() { if (!guessing()) { did = {}; st.shown = {}; } run = 0; paintScen(); }      // Reset
    const tag = (ctx, C, x, y) => { if (wait()) PG.waitTag(ctx, ['Not run yet: press Search', 'Press Search'], x, y, C); };
    const G = () => (guessing() ? GG : cur), W = () => (own() && !guessing() ? { pos: 'positive', neg: 'negative', posP: 'positive rows', negP: 'negative rows', ap: 'selected', dn: 'not selected', Ap: 'select', Dn: 'reject', who: 'rows', of: 'positive' }
      : { pos: 'would repay', neg: 'would not repay', posP: 'applicants who would repay', negP: 'applicants who would not repay', ap: 'approved', dn: 'denied', Ap: 'approve', Dn: 'deny', who: 'applicants', of: 'would repay' });
    const dT = () => (dom.hi - dom.lo > 20 ? 1 : dom.hi - dom.lo > 2 ? 2 : 3);
    const tx = t => (t === Infinity ? 'above every score' : t === -Infinity ? 'below every score' : F(t, dT()));
    const nameOf = g => (own() && !guessing() ? EXT.pair.names[g === 'A' ? 0 : 1] : 'Group ' + g);

    /* ---------- layout and rail ---------- */
    const L = PG.layout(body), grow = PG.grow(body, { stick: st.mx === 'classic' }), modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    body.classList.add('fa-lab');
    const gPart = PG.ui.group(L.rail, 'Part', { lead: true });
    const segPart = PG.ui.seg(gPart, { label: '', value: st.part, options: [['A', 'A · Thresholds', 'One threshold or one per group'], ['B', 'B · Criteria', 'Four ways to be equal, and what they cost'], ['C', 'C · Why not all', 'Same error rates, different base rates']], onChange: v => setPart(v) });
    const partNote = PG.ui.note(gPart, '', 'fa-n2');
    const guard = f => () => { if (guessing() && st.guess == null) { guessNudge(); return false; } return f(); };
    const vis = () => !!L.stage.offsetParent;

    /* Part A */
    const gRunA = PG.ui.group(L.rail, 'Run · sweep the threshold', { run: true });
    const runA = PG.runner(gRunA, { playLabel: 'Sweep', speeds: [['Slow', 0.2], ['Normal', 0.6], ['Fast', 2]], speed: 1, visible: vis,
      step: guard(() => { if (guessing()) { gstep = Math.min(40, gstep + 1); return gstep < 40; } sweep++; if (sweep >= KS) { sweep = -1; return false; } return true; }),
      reset: () => { if (guessing()) { gstep = 0; return; } sweep = 0; }, toEnd: guard(() => { if (guessing()) gstep = 40; else sweep = -1; }),
      draw: () => { refreshA(); if (guessing() && gstep >= 40) reveal(); } });
    const metA = PG.ui.metrics(gRunA, ['Accuracy A', 'Accuracy B', 'Overall']);
    const gThr = PG.ui.group(L.rail, 'Thresholds');
    const segLk = PG.ui.seg(gThr, { label: '', value: st.lk ? '1' : '0', options: [['1', 'One for both'], ['0', 'One per group']], onChange: v => { stopSweep(); st.lk = v === '1'; thrMsg = ''; if (st.lk) st.tb = st.ta; syncA(); changedA(); } });
    const thrSl = (g, key) => PG.ui.slider(gThr, { label: `Threshold, group ${g}`, min: 0, max: 200, value: 0, map: v => dom.lo + v / 200 * (dom.hi - dom.lo), unmap: v => Math.round(200 * (v - dom.lo) / (dom.hi - dom.lo)), fmt: () => tx(st[key]), onInput: v => setT(g, v) });
    const sTa = thrSl('A', 'ta'), sTb = thrSl('B', 'tb');
    PG.ui.buttons(gThr, [['tpr', 'Equal TPR'], ['fpr', 'Equal FPR'], ['sel', 'Equal selection']].map(([k, label]) => ({ label, title: `Move only B’s threshold until its ${RATE[k][0].toLowerCase()} is A’s`, onClick: () => matchB(k) })));
    const noteThr = PG.ui.note(gThr, '', 'fa-n2');

    /* Part B */
    const gRunB = PG.ui.group(L.rail, 'Run · search for the best rule', { run: true });
    const runB = PG.runner(gRunB, { playLabel: 'Search', speeds: [['Slow', 0.2], ['Normal', 0.6], ['Fast', 2]], speed: 1, visible: vis,
      step: guard(() => { if (!okB()) return false; run++; if (run > KS) { run = -1; return false; } return true; }),
      reset: wipe, toEnd: guard(() => { run = -1; }), draw: () => { ended(); refreshB(); if (guessing() && st.guess != null && run < 0) reveal(); } });
    const metB = PG.ui.metrics(gRunB, ['Accuracy', 'TPR gap', 'FPR gap']);
    const gCr = PG.ui.group(L.rail, 'Criterion');
    const selCr = PG.ui.select(gCr, { label: 'What must be equal?', value: st.cr, options: CR.map(c => [c, A.CRIT[c].name]), onChange: v => setCrit(v) });
    const noteCr = PG.ui.note(gCr, '', 'fa-n4');

    /* Detective */
    const gRunD = PG.ui.group(L.rail, 'Run · walk through the scores', { run: true });
    const runD = PG.runner(gRunD, { playLabel: 'Walk', speeds: [['Slow', 0.2], ['Normal', 0.6], ['Fast', 2]], speed: 1, visible: vis,
      step: () => { walk++; if (walk > KS) { walk = -1; return false; } return true; }, reset: () => { walk = -1; st.s = dom0(); }, toEnd: () => { walk = -1; }, draw: () => refreshD() });
    const gOne = PG.ui.group(L.rail, 'The person');
    const sS = PG.ui.slider(gOne, { label: 'Score', min: 0, max: 200, value: 0, map: v => dom.lo + v / 200 * (dom.hi - dom.lo), unmap: v => Math.round(200 * (v - dom.lo) / (dom.hi - dom.lo)), fmt: () => tx(walk < 0 ? st.s : curS()), onInput: v => setS(v) });      // built before curS exists
    PG.ui.note(gOne, 'Only the score and the group are known. Drag the line in a picture to move the score.');

    /* the two groups (Parts A and B) */
    const gA = PG.ui.group(L.rail, 'Group A', { ab: 'A', color: 'blue' }), noteA = PG.ui.note(gA, '', 'fa-n3');
    const gB = PG.ui.group(L.rail, 'Group B', { ab: 'B', color: 'purple' }), noteB = PG.ui.note(gB, '', 'fa-n3');
    // the label shows the stored value (1.2857 is not on the slider's steps), so it is written again once the new one is stored
    const grpSl = (g, k, label, min, max, s, fmt) => { const sl = PG.ui.slider(g, { label, min, max, step: s, value: st[k], fmt: () => fmt(st[k]), onInput: v => { st[k] = v; sl.show(); stopSweep(); toStart(); thrMsg = ''; buildG(); save(); refresh(); } }); return sl; };
    const p0 = v => pct(v, 0), d2 = v => F(v, 2);
    const slG = { pa: grpSl(gA, 'pa', 'Base rate (would repay)', 0.02, 0.98, 0.01, p0), da: grpSl(gA, 'da', 'Separation d', 0, 3.5, 0.05, d2), pb: grpSl(gB, 'pb', 'Base rate (would repay)', 0.02, 0.98, 0.01, p0), db: grpSl(gB, 'db', 'Separation d', 0, 3.5, 0.05, d2) };
    const gData = PG.ui.group(L.rail, 'Applicants');
    const selD = PG.ui.select(gData, { label: 'Source', value: st.sc, options: Object.keys(A.SCEN).map(k => [k, A.SCEN[k].name]).concat(HAS_DATA ? [['loan', 'Equipment loans table (made up)'], ['service', 'Service requests table, many ties (made up)'], ['own', 'Your data (paste or upload)…']] : []), onChange: v => pickData(v) });
    const lvA = PG.ui.select(gData, { label: 'Group A is', value: '', options: [], onChange: v => pickLevel('ga', +v) }), lvB = PG.ui.select(gData, { label: 'Group B is', value: '', options: [], onChange: v => pickLevel('gb', +v) });
    const src = PG.el(gData, 'div', 'fa-src');
    slG.sh = grpSl(gData, 'sh', 'Group B’s share of all applicants', 0.05, 0.95, 0.05, p0);
    PG.ui.buttons(gData, (HAS_DATA ? [{ label: 'Your data…', primary: true, title: 'Paste or upload a table with a 0/1 outcome, a score and a group', onClick: () => openData() }] : []).concat([{ label: 'Reset the groups', title: 'Back to the numbers of this source', onClick: () => { if (own()) return; setScen(st.sc); } }]));

    /* Part C */
    const gRunC = PG.ui.group(L.rail, 'Run · draw applicants', { run: true });
    const runC = PG.runner(gRunC, { playLabel: 'Draw', speeds: [['Slow', 0.3], ['Normal', 1], ['Fast', 3]], speed: 1, visible: vis,
      step: guard(() => { if (nP >= CAP) nP = 0; nP = Math.min(CAP, nP + 3); return nP < CAP; }), reset: () => { nP = 0; }, toEnd: guard(() => { nP = CAP; }), draw: () => { refreshC(); if (guessing() && nP >= CAP) reveal(); } });
    const metC = PG.ui.metrics(gRunC, ['Precision A', 'Precision B', 'Gap (points)']);
    const gEq = PG.ui.group(L.rail, 'The same in both groups');
    const cSl = (g, k, label, min, max, s) => PG.ui.slider(g, { label, min, max, step: s, value: st[k], fmt: v => pct(v, 0), onInput: v => { st[k] = v; changedC(); } });
    const slC = { tp: cSl(gEq, 'tp', 'True positive rate (TPR)', 0, 1, 0.05), fp: cSl(gEq, 'fp', 'False positive rate (FPR)', 0, 1, 0.05) };
    const gCA = PG.ui.group(L.rail, 'Group A', { ab: 'A', color: 'blue' }); slC.qa = cSl(gCA, 'qa', 'Base rate πA', 0.02, 0.98, 0.02);
    const gCB = PG.ui.group(L.rail, 'Group B', { ab: 'B', color: 'purple' }); slC.qb = cSl(gCB, 'qb', 'Base rate πB', 0.02, 0.98, 0.02);
    const gTry = PG.ui.group(L.rail, 'Try to close the gap');
    const setC = o => { Object.assign(st, o); Object.keys(o).forEach(k => slC[k] && slC[k].set(o[k], true)); changedC(); };
    PG.ui.buttons(gTry, [{ label: 'Better model', title: 'TPR 95%, FPR 5%', onClick: () => setC({ tp: 0.95, fp: 0.05 }) }, { label: 'No false approvals', title: 'FPR 0%', onClick: () => setC({ fp: 0 }) }, { label: 'Same base rate', title: 'Group B gets A’s base rate', onClick: () => setC({ qb: st.qa }) }, { label: 'Start again', title: 'TPR 80%, FPR 20%, base rates 20% and 80%', onClick: () => setC({ tp: 0.8, fp: 0.2, qa: 0.2, qb: 0.8 }) }]);
    const noteTry = PG.ui.note(gTry, '', 'fa-n4');
    PG.ui.buttons(gTry, [{ label: 'New applicants', title: 'Draw other made-up people', onClick: () => { st.sd = st.sd % 999 + 1; runC.stop(); changedC(); } }]);

    function syncGroups() {
      const g = guessing(), map = { A: [gRunA, gThr, gA, gB, gData], B: [gRunB, gCr, gA, gB, gData], C: [gRunC, gEq, gCA, gCB, gTry], D: [gRunD, gOne, gA, gB, gData] }, on = new Set(detOn() ? map.D : g ? [map[st.part][0]] : map[st.part]);
      gPart.hidden = detOn();
      [...new Set([].concat(map.A, map.B, map.C, map.D))].forEach(e => (e.hidden = !on.has(e)));
      metA.el.hidden = metB.el.hidden = metC.el.hidden = g; noteA.style.visibility = noteB.style.visibility = '';
      Object.keys(slG).forEach(k => (slG[k].el.hidden = own())); lvA.el.hidden = lvB.el.hidden = !own() || EXT.prep.levels.length < 3;
      PG.ui.retitle(gRunA, g ? 'Run · move B’s threshold' : 'Run · sweep the threshold');
    }

    /* ---------- scenarios: ready-made settings with a few versions; the board keeps the rates of every version seen ---------- */
    const scNow = () => (st.scn ? A.scenario(st.scn) : null), RES = {}, part = () => st.back || st.part;
    const resOf = (s, i) => RES[s.key + i] || (RES[s.key + i] = A.scenarioResult(s, i));
    const params = () => (part() === 'C' ? { p: 'C', d: 'made', qa: st.qa, qb: st.qb, tp: st.tp, fp: st.fp } : { p: part(), d: own() ? st.d : 'made', sc: st.sc, pa: st.pa, pb: st.pb, da: st.da, db: st.db, sh: st.sh, cr: st.cr, lk: st.lk ? 1 : 0, ta: st.ta, tb: st.lk ? st.ta : st.tb });
    function resText(s, i) {
      if (guessing()) return 'guess first'; if (!st.shown[s.key + i]) return 'not run yet';
      const r = resOf(s, i), g = r.gap;
      return { tpr: () => `TPR gap ${pts(g.tpr)}`, max: () => `max gap ${pts(Math.max(g.sel, g.tpr, g.fpr), 0)}`, ppv: () => `prec. gap ${pts(g.ppv, 0)}`, accB: () => `B ${pct(r.b.acc, 0)} right`, acc: () => `${pct(r.acc)} right`, both: () => `gap ${pts(Math.max(g.tpr, g.fpr), 0)}, ${pct(r.acc, 0)}` }[s.res]();
    }
    const board = document.createElement('div'); board.className = 'fa-board'; board.hidden = true;
    // one rate on a line from 0 to 100%: circle = A, square = B, and the gap between them
    function dumb(a, b, txt) {
      const x = 100 * a, y = 100 * b, eq = Math.abs(a - b) < 5e-4;
      return `<span class="fa-db${eq ? ' same' : ''}" title="A ${pct(a)}, B ${pct(b)}"><i><s style="left:${Math.min(x, y)}%;width:${Math.abs(x - y)}%"></s><u class="b" style="left:${y}%"></u><u class="a" style="left:${x}%"></u></i><b${!txt && eq ? ' class="ok"' : ''}>${txt || (eq ? 'equal ✓' : `gap ${pts(Math.abs(a - b))}`)}</b></span>`;
    }
    // Guess first hides the board, because it would give the answer away; Detective has its own table
    const boardOn = () => !!scNow() && (st.mx === 'classic' || st.mx === 'pipe');
    function paintBoard() {
      const s = scNow(), on = boardOn(); board.hidden = !on; L.stage.classList.toggle('fa-sc', on); if (!on) return;
      const C_ = s.part === 'C'; board.style.setProperty('--n', C_ ? 4 : 5);
      const h = `<div class="fa-hd"><b>● A and ■ B, from 0 to 100%</b><span>Selection rate</span><span>TPR</span><span>FPR</span><span>Precision</span>${C_ ? '' : '<span>Accuracy</span>'}</div>` + s.variants.map((v, i) => {
        const seen = st.shown[s.key + i], r = seen && resOf(s, i);
        return `<button type="button" class="fa-bv${i === st.sv ? ' on' : ''}" data-sv="${i}" style="--c:${C0(PG.SCN_COL[i])}"><span><span class="nr">${i + 1}</span>${esc(v.name)}</span>${seen ? A.KEYS.map(k => dumb(r.a[k], r.b[k])).join('') + (C_ ? '' : dumb(r.a.acc, r.b.acc, pct(r.acc))) : `<span class="wt">${i === st.sv && s.part === 'B' ? 'Not run yet: press Search.' : 'Click to see this version.'}</span>`}</button>`;
      }).join('');
      if (board._h !== h) { const f = board.contains(document.activeElement) ? document.activeElement.dataset.sv : null; board._h = h; board.innerHTML = h; if (f != null) board.querySelector(`[data-sv="${f}"]`).focus({ preventScroll: true }); }
    }
    board.addEventListener('click', e => { const b = e.target.closest('[data-sv]'); if (b) applyScen(st.scn, +b.dataset.sv); });
    function paintScen() { const s = scNow(); if (s && st.sv >= 0 && !guessing() && !fresh()) st.shown[s.key + st.sv] = 1; if (scBar) { scBar.paint(); if (s) scBar.results(i => resText(s, i)); } paintBoard(); }
    function applyScen(key, i) {
      const s = A.scenario(key); if (!s) return; const o = A.scenarioSet(s, i), here = part() === s.part && !!cv && st.d === 'made', stay = st.scn === key && ran();
      leaveQ(); stopAll(); insp.pin(null); st.scn = key; st.sv = i; st.d = 'made'; EXT = null; thrMsg = ''; extMsg = ''; sweep = -1;
      if (s.part === 'C') { ['qa', 'qb', 'tp', 'fp'].forEach(k => { st[k] = o[k]; slC[k].set(o[k], true); }); if (detOn()) { st.mx = 'classic'; modeBar.set('classic'); grow.stick(true); st.back = null; } st.part = 'C'; }
      else { ['sc', 'pa', 'pb', 'da', 'db', 'sh'].forEach(k => { st[k] = o[k]; }); if (s.part === 'B') { st.cr = o.cr; selCr.set(o.cr, true); } else { st.lk = !!o.lk; st.ta = o.ta; st.tb = o.tb; } if (detOn()) st.back = s.part; else st.part = s.part; }
      if (stay) { if (s.part === 'B') did[st.cr] = 1; toStart(); } else startOver();      // after a search the other versions show their end at once
      if (here && !guessing()) { if (st.part === 'C') { nP = CAP; buildC(); } else { buildG(); syncA(); } save(); refresh(); }
      else { if (!guessing()) buildG(); syncA(); syncPart(); open(); save(); }
    }
    function leaveScen() { st.scn = null; st.sv = -1; const b = part() === 'B' && st.mx === 'classic'; if (b) startOver(); save(); syncA(); if (b) refresh(); else drawAll(); }
    // which version do the settings match? Another part or a table ends the scenario
    function matchScen() {
      const s = scNow(); if (!s) return;
      const m = PG.matchScenario(s, params(), { set: A.scenarioSet, keys: A.scenarioKeys(s), data: ['p', 'd'], cur: st.sv });
      if (m == null) { st.scn = null; st.sv = -1; } else st.sv = m;
    }
    function compareAll() { const s = scNow(); if (!s) return; if (guessing() || detOn()) setMix('classic'); if (!ran()) { did = full(); runB.stop(); toStart(); refresh(); } s.variants.forEach((_, i) => { st.shown[s.key + i] = 1; }); if (st.sv < 0) applyScen(st.scn, 0); else { paintScen(); drawAll(); } }
    // the other versions seen so far, for the plots: [{ i, q (settings), r (result) }]
    const others = () => { const s = scNow(); return !s || st.mx !== 'classic' ? [] : s.variants.map((v, i) => ({ i, q: A.scenarioSet(s, i) })).filter(z => z.i !== st.sv && st.shown[s.key + z.i]).map(z => Object.assign(z, { r: resOf(s, z.i) })); };
    const nrTag = (ctx, C, i, x, y) => PG.text(ctx, String(i + 1), x, y, { C, size: 11, bold: true, align: 'center', halo: true, color: C.ink2 });

    /* ---------- stage ---------- */
    let cv = {}, diag = null, tab = null, offs = [];
    const LAY = { A: [['dens', 1], ['bars', 0], ['roc', 0]], B: [['plane', 0], ['search', 0]], C: [['mos', 1], ['bars', 0], ['ppv', 0]], D: [['lanes', 0], ['near', 0]] };
    const NAME = { dens: 'Score densities of both groups with the thresholds, and the confusion matrices', bars: 'Rates per group', roc: 'ROC curves of both groups', plane: 'ROC plane: what both groups can reach', search: 'Accuracy along the search', mos: 'Outcomes and decisions of both groups as areas', ppv: 'Precision against the base rate', lanes: 'Scores that each rule approves in each group', near: 'Chance of a positive outcome against the score' };
    const DRAW = { dens: drawDens, bars: drawBars, roc: drawRoc, plane: drawPlane, search: drawSearch, mos: drawMos, ppv: drawPpv, lanes: drawLanes, near: drawNear };
    function buildStage() {
      offs.forEach(f => f()); offs = [];
      [...L.stage.children].forEach(c => { if (!c.classList.contains('pgd-ov') && c !== board) c.remove(); });
      L.stage.className = 'pg-stage ' + (st.mx === 'classic' ? 'fa-stage fa-' + st.part : 'fa-mix' + (guessing() ? ' fa-g' : detOn() ? ' fa-det' : ''));
      L.stage.appendChild(board); paintBoard();
      cv = {}; tab = null; diag = null;
      LAY[detOn() ? 'D' : st.part].forEach(([key, wide]) => {
        const c = cv[key] = PG.canvas(L.stage, { label: NAME[key], cls: (wide ? 'fa-wide fa-tall' : ''), drag: detOn() || (key === 'dens' && !guessing()) });
        if (detOn()) {       // both pictures share the score axis: press or drag to move the score, hover a strip for its rule
          const inX = p => c.map && p.x > c.map.l - 8 && p.x < c.map.r + 8, rule = p => (key === 'lanes' && c.map ? CR.find((q, i) => p.y >= c.map.t + i * c.map.rh && p.y < c.map.t + (i + 1) * c.map.rh) : null);
          offs.push(PG.pointer(c.el, {
            down: p => inX(p) && (p.e.pointerType !== 'touch' || Math.abs(p.x - c.map.X(curS())) < 26), drag: p => setS(c.map.ix(p.x)), click: p => { if (inX(p)) setS(c.map.ix(p.x)); },
            hover: p => { c.el.style.cursor = inX(p) ? 'ew-resize' : ''; const q = rule(p); insp.hover(q ? { kind: 'crit', id: q } : null); drawAll(); }, leave: () => { insp.hover(null); drawAll(); }
          }));
          const k = e => {
            const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key], v = { ArrowUp: -1, ArrowDown: 1 }[e.key]; if (d == null && (v == null || key !== 'lanes')) return; e.preventDefault();
            if (d) setS(curS() + d * (dom.hi - dom.lo) / 200); else { const a = insp.pinned && insp.pinned.kind === 'crit' ? CR.indexOf(insp.pinned.id) : v > 0 ? -1 : CR.length; insp.pin({ kind: 'crit', id: CR[Math.max(0, Math.min(CR.length - 1, a + v))] }); refreshD(); }
          };
          c.el.addEventListener('keydown', k); offs.push(() => c.el.removeEventListener('keydown', k)); return;
        }
        const dr = key === 'dens' && !guessing();
        offs.push(PG.pointer(c.el, {
          down: dr ? p => { const m = c.map; if (!m || p.x > m.r + 8) return false; focusG = rowAt(m, p.y); return Math.abs(p.x - m.X(thr(focusG))) < (p.e.pointerType === 'touch' ? 26 : 12); } : null,
          drag: dr ? p => setT(focusG, c.map.ix(p.x)) : null,
          hover: p => { const s = pick(key, p); if (dr) c.el.style.cursor = c.map && p.x < c.map.r + 8 && Math.abs(p.x - c.map.X(thr(rowAt(c.map, p.y)))) < 12 ? 'ew-resize' : 'pointer'; insp.hover(s); drawAll(); }, leave: () => { insp.hover(null); drawAll(); },
          click: p => { const s = pick(key, p); if (s && s.kind === 'u') scrub(s.k); insp.toggle(s); }
        }));
        PG.keys(c.el);
        const k = e => onKey(key, e); c.el.addEventListener('keydown', k); offs.push(() => c.el.removeEventListener('keydown', k));
      });
      if (st.part === 'B' && st.mx === 'classic') {
        tab = PG.el(L.stage, 'div', 'fa-tw fa-wide');
        const rowOf = e => { const r = e.target.closest('tr[data-cr]'); return r && r.dataset.cr; };
        tab.addEventListener('click', e => { const c = rowOf(e); if (c) { setCrit(c); insp.pin({ kind: 'crit', id: c }); } });
        tab.addEventListener('pointerover', e => { const c = rowOf(e); insp.hover(c ? { kind: 'crit', id: c } : null); });
        tab.addEventListener('pointerleave', () => insp.hover(null));
      }
      if (st.mx !== 'classic') {
        diag = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => { if (st.mx === 'pipe') insp.hover(id && id.startsWith('fa') ? { kind: 'box', id: id.slice(2) } : null); } });
        diag.addEventListener('click', onPanelBtn);
      }
    }
    const rowAt = (m, y) => (y < m.split ? 'A' : 'B');
    function onKey(key, e) {
      const d = { ArrowRight: 1, ArrowLeft: -1, ArrowUp: 1, ArrowDown: -1 }[e.key], ud = e.key === 'ArrowUp' || e.key === 'ArrowDown';
      if (d == null && e.key !== 'Enter') return;
      e.preventDefault();
      const a = insp.pinned, cyc = (list, at) => list[d == null ? Math.max(0, at) : Math.max(0, Math.min(list.length - 1, (at < 0 ? (d > 0 ? -1 : 1) : at) + d))];
      if (key === 'dens' || key === 'roc') {
        if (guessing()) return;
        if (ud && !st.lk) focusG = d > 0 ? 'A' : 'B'; else if (d) setT(focusG, clampT(thr(focusG) + d * (dom.hi - dom.lo) / 200));
        insp.pin({ kind: key === 'dens' ? 'thr' : 'roc', id: focusG, g: focusG });
      } else if (key === 'bars') insp.pin({ kind: 'rate', id: cyc(A.KEYS, a && a.kind === 'rate' ? A.KEYS.indexOf(a.id) : -1) });
      else if (key === 'plane') { const ids = ['A', 'B', 'region'], id = cyc(ids, a && a.kind === 'pol' ? ids.indexOf(a.id) : a && a.kind === 'region' ? 2 : -1); insp.pin(id === 'region' ? { kind: 'region', id } : { kind: 'pol', id, g: id }); }
      else if (key === 'search') { if (guessing() || !okB() || fresh()) return; const k = run < 0 ? Math.round(KS * sol().u) : Math.min(KS, run); scrub(Math.max(0, Math.min(KS, k + (d || 0)))); insp.pin({ kind: 'u', id: 'u', k: run }); }
      else if (key === 'mos') { const ids = ['Atp', 'Afn', 'Afp', 'Atn', 'Btp', 'Bfn', 'Bfp', 'Btn'], id = cyc(ids, a && a.kind === 'mos' ? ids.indexOf(a.id) : -1); insp.pin({ kind: 'mos', id, g: id[0] }); }
      else if (key === 'ppv') { if (guessing()) return; if (d) setC({ qb: step(Math.max(0.02, Math.min(0.98, st.qb + 0.02 * d)), 0.02) }); insp.pin({ kind: 'pi', id: 'B', p: st.qb }); }
      drawAll();
    }

    /* ---------- the two groups ---------- */
    const mkG = () => { const S = A.SCEN[st.sc]; return { A: A.norm({ mid: S.A.mid, sd: S.A.sd, d: st.da, base: st.pa, share: 1 - st.sh }), B: A.norm({ mid: S.B.mid, sd: S.B.sd, d: st.db, base: st.pb, share: st.sh }) }; };
    function buildG() {
      sols = {}; trs = {}; hp = {};
      cur = own() ? { A: EXT.pair.A, B: EXT.pair.B } : mkG();
      dom = A.axis(cur.A, cur.B); st.ta = clampT(st.ta); st.tb = clampT(st.tb); if (!(st.s >= dom.lo && st.s <= dom.hi)) st.s = dom0();
      gData.querySelector('.pg-gh').textContent = own() ? 'Rows' : 'Applicants';
    }
    const clampT = t => (Number.isNaN(t) ? (dom.lo + dom.hi) / 2 : Math.max(dom.lo, Math.min(dom.hi, t)));
    function setScen(k) { const S = A.SCEN[k]; stopSweep(); startOver(); st.sc = k; st.d = 'made'; EXT = null; st.pa = S.A.base; st.pb = S.B.base; st.da = S.A.d; st.db = S.B.d; st.sh = S.B.share; st.ta = st.tb = 0.5; st.s = 0.55; st.lk = true; thrMsg = ''; insp.pin(null); buildG(); syncA(); save(); refresh(); }
    function syncA() {
      segLk.set(st.lk ? '1' : '0', true); sTb.el.hidden = st.lk && !st.scn; sTb.el.style.visibility = st.lk ? 'hidden' : '';      // in a scenario the slider keeps its place, so the page keeps its height
      sTa.el.querySelector('label').textContent = st.lk ? 'Threshold, both groups' : 'Threshold, group A';
      sTa.set(st.ta, true); sTb.set(st.tb, true); Object.keys(slG).forEach(k => slG[k].set(st[k], true)); selD.set(own() ? st.d : st.sc, true);
      if (own()) [[lvA, st.ga], [lvB, st.gb]].forEach(([s, v]) => { s.input.innerHTML = EXT.prep.levels.map((l, i) => `<option value="${i}">${esc(l.name)} (${l.n} rows)</option>`).join(''); s.set(String(v), true); });
      paintSrc(); syncGroups();
    }
    function paintSrc() {
      const msg = extMsg ? `<span class="fa-msg">${esc(extMsg)}</span>` : ''; extMsg = '';
      if (!own()) { const S = A.SCEN[st.sc]; src.innerHTML = `<span>Made-up applicants for a loan. In each group the scores of those who would repay, and of those who would not, follow two normal curves (SD ${S.A.sd} in A, ${S.B.sd} in B). Separation d: the distance between the two means in SDs (standard deviations).</span>${msg}`; return; }
      const p = EXT.pair, m = EXT.meta;
      src.innerHTML = `<span><b>${esc(m.name)}</b>: A = ${esc(p.names[0])} (${p.A.n} rows, ${p.A.P} positive), B = ${esc(p.names[1])} (${p.B.n} rows, ${p.B.P} positive). Rates are counted on these rows.</span>` + EXT.prep.notes.concat(p.notes).map(n => `<span class="fa-msg">${esc(n)}</span>`).join('') + (m.cite ? `<span class="fa-cite">${m.cite}</span>` : '') + msg;
    }

    /* ---------- Part A: state ---------- */
    const sweepT = k => { const p = own() ? 0 : 0.1 * (dom.hi - dom.lo); return dom.hi + p - (dom.hi - dom.lo + 2 * p) * k / KS; };
    // guessing: B's threshold moves from one place to another in 40 steps
    const thr = g => (guessing() ? (g === 'A' ? 0.5 : st.gObj ? st.gObj.from + (st.gObj.to - st.gObj.from) * Math.max(0, gstep) / 40 : 0.5) : sweep >= 0 ? sweepT(sweep) : g === 'A' ? st.ta : st.tb);
    function stopSweep() { runA.stop(); sweep = -1; }
    function setT(g, v) { stopSweep(); thrMsg = ''; const s = (dom.hi - dom.lo) / 200; v = clampT(dom.lo + Math.round((v - dom.lo) / s) * s); if (st.lk) st.ta = st.tb = v; else if (g === 'A') st.ta = v; else st.tb = v; changedA(); }
    function matchB(k) {
      stopSweep(); const { A: a, B: b } = cur, t = A.match(k, a, st.ta, b), v = A.rates(a, st.ta)[k];
      if (Number.isNaN(t)) { thrMsg = 'That rate is undefined in group A, so there is nothing to match.'; changedA(); return; }
      st.lk = false; st.tb = clampT(t); const got = A.rates(b, st.tb)[k];
      thrMsg = Math.abs(got - v) < 5e-4 ? `B’s threshold ${tx(st.tb)} gives it A’s ${RATE[k][1] === 'Selection' ? 'selection rate' : RATE[k][1]}: ${pct(v)}. Look at the other gaps.` : own() ? `The closest cut in B gives ${pct(got)} against ${pct(v)}: a table has only so many cuts.` : `B would need t = ${tx(t)}, outside the score axis.`;
      syncA(); changedA(); insp.pin({ kind: 'rate', id: k });
    }
    const resA = () => A.result(G().A, G().B, A.cut(thr('A')), A.cut(thr('B')));
    function changedA() { sTa.set(st.ta, true); sTb.set(st.tb, true); save(); refresh(); }
    function refresh() { if (detOn()) refreshD(); else if (st.part === 'A') refreshA(); else if (st.part === 'B') refreshB(); else refreshC(); }
    function refreshA() { if (st.part !== 'A') return; paintRailA(); drawAll(); insp.refresh(); paintDiag(); }
    function paintRailA() {
      const r = resA(), w = W();
      metA.set(pct(r.a.acc), pct(r.b.acc), pct(r.acc));
      runA.info(guessing() ? (gstep > 0 ? `B’s threshold: ${F(thr('B'), 3)}` : '') : sweep >= 0 ? `t = ${F(thr('A'), 2)}: ${pct(r.a.sel)} of A and ${pct(r.b.sel)} of B ${w.ap}.` : `Sweep moves one threshold from high to low in both groups.`);
      noteThr.textContent = thrMsg || (st.lk ? 'Drag the threshold line. The rule is the same for everyone.' : 'Drag either line, or let the lab move B’s to match A.');
      const line = (g, q) => (own() ? `${nameOf(g)}: ${G()[g].n} rows, base rate ${pct(q.base)}, area under the ROC curve ${F(A.auc(G()[g]), 3)}.` : `At t = ${tx(thr(g))}: ${pct(1 - q.tpr)} of the ${w.posP} are denied, ${pct(q.fpr)} of the others approved.`);
      noteA.textContent = line('A', r.a); noteB.textContent = line('B', r.b);
      PG.ui.retitle(gA, own() ? 'Group A · ' + nameOf('A') : 'Group A'); PG.ui.retitle(gB, own() ? 'Group B · ' + nameOf('B') : 'Group B');
    }

    /* ---------- Part B: state ---------- */
    const okB = () => A.usable(G().A) && A.usable(G().B);
    const crit = () => (guessing() && st.gObj ? st.gObj.crit : guessing() ? guessQ().crit : st.cr);
    const sol = c => { c = c || crit(); return sols[c] || (sols[c] = A.solve(c, G().A, G().B)); };
    // the search curve: overall accuracy (and, with a threshold per group, each group's) at 101 values of u
    function trace() {
      const c = crit(); if (trs[c]) return trs[c];
      const o = []; for (let i = 0; i <= KS; i++) { if (c === 'free') { const r = A.at(c, G().A, G().B, i / KS); o.push([r.acc, r.a.acc, r.b.acc]); } else o.push([A.accAt(c, G().A, G().B, i / KS)]); }
      return (trs[c] = o);
    }
    const GTR = {};                                            // the search curves of the other versions of a scenario
    const traceOf = z => { const k = st.scn + z.i; if (!GTR[k]) { const g = A.scenarioGroups(z.q); GTR[k] = Array.from({ length: KS + 1 }, (_, i) => [A.accAt(z.q.cr, g.A, g.B, i / KS)]); } return GTR[k]; };
    const hiddenB = () => guessing() && st.guess == null;      // before the guess: the most accurate single threshold is shown
    const nowB = () => (hiddenB() ? sol('one') : run < 0 ? sol() : A.at(crit(), G().A, G().B, Math.min(KS, run) / KS));
    function setCrit(c) { runB.stop(); st.cr = c; toStart(); selCr.set(c, true); save(); refreshB(); }      // a criterion searched before shows its result again
    function scrub(k) { runB.stop(); run = k; refreshB(); }
    function refreshB() { if (st.part !== 'B') return; paintRailB(); paintTab(); drawAll(); insp.refresh(); paintDiag(); }
    // a policy in words
    function polTxt(pol, g) {
      const w = W(), low = G()[g].kind === 'table' ? G()[g].lo : -Infinity;
      if (pol.length === 1) return pol[0].t === Infinity ? 'Nobody is ' + w.ap + '.' : pol[0].t <= low ? 'Everybody is ' + w.ap + '.' : `${w.Ap[0].toUpperCase() + w.Ap.slice(1)} at ${tx(pol[0].t)} or higher.`;
      return A.bands(pol).map(q => `${q.hi === Infinity ? (q.lo <= low ? 'Any score' : tx(q.lo) + ' or higher') : q.lo <= low ? 'Below ' + tx(q.hi) : `${tx(q.lo)} to ${tx(q.hi)}`}: ${q.p > 1 - 1e-9 ? w.Ap : `${pct(q.p, 0)} by lot`}.`).join(' ');
    }
    function paintRailB() {
      if (!okB()) { metB.set('–', '–', '–'); runB.info('Both groups need both outcomes.'); noteCr.textContent = 'A rate is undefined in one group, so the criteria cannot be compared.'; noteA.textContent = noteB.textContent = '–'; return; }
      const r = nowB(), c = crit();
      if (wait()) metB.set('–', '–', '–'); else metB.set(pct(r.acc), pts(r.gap.tpr), pts(r.gap.fpr));
      noteA.style.visibility = noteB.style.visibility = wait() ? 'hidden' : '';   // written, not shown: the rail keeps its height
      runB.info(guessing() ? '' : wait() ? 'Not run yet: press Search.' : run < 0 ? 'Finished: the most accurate rule.' : `${uName(c)[0]} ${uTxt(c, r.u)}: accuracy ${pct(r.acc)}.`);
      noteCr.innerHTML = { one: 'The same cut for everyone. Nothing about the outcomes is forced to be equal.', free: 'No constraint: each group gets the cut with the fewest mistakes. The reference for the cost of the others.', dp: 'The same share is approved in both groups, whatever their base rates.', eo: 'Among people who would repay, the same share is approved in both groups.', odds: 'The same TPR and the same FPR. The group with the better curve may need a lottery, so these are <b>expected</b> rates.' }[c];
      noteA.textContent = polTxt(r.polA, 'A'); noteB.textContent = polTxt(r.polB, 'B');
      PG.ui.retitle(gA, own() ? 'Group A · ' + nameOf('A') : 'Group A · its rule'); PG.ui.retitle(gB, own() ? 'Group B · ' + nameOf('B') : 'Group B · its rule');
    }
    const uName = c => ({ one: ['Threshold', 'threshold t, both groups'], free: ['Threshold', 'threshold t, each group its own'], dp: ['Selection rate', 'selection rate in both groups'], eo: ['TPR', 'TPR in both groups'], odds: ['FPR', 'FPR in both groups'] }[c]);
    const uTxt = (c, u) => (c === 'one' || c === 'free' ? F(dom.lo + u * (dom.hi - dom.lo), 2) : pct(u, 0));
    function paintTab() {
      if (!tab) return;
      const html = `<table class="fa-tab"><thead><tr><th scope="col">Best rule under each criterion</th><th scope="col">Accuracy</th><th scope="col">Selection gap</th><th scope="col">TPR gap</th><th scope="col">FPR gap</th><th scope="col">Precision gap</th></tr></thead><tbody>` + CR.map(c => { const ok = okB() && !hid(c), cell = v => (!ok || !isFinite(v) ? '<td>–</td>' : v < 5e-4 ? '<td class="ok">0 ✓</td>' : `<td>${pts(v)}</td>`), r = ok ? sol(c) : null; return `<tr data-cr="${c}" class="${c === st.cr ? 'on' : ''}"><th scope="row"><button type="button" data-b="${c}" aria-pressed="${c === st.cr}">${A.CRIT[c].name}</button></th><td>${ok ? pct(r.acc) : '–'}</td>${A.KEYS.map(k => cell(ok ? r.gap[k] : NaN)).join('')}</tr>`; }).join('') + '</tbody></table>';
      if (tab._h !== html) { tab._h = html; tab.innerHTML = html; }
    }

    /* ---------- Detective: one score, both groups, every rule ---------- */
    // the opening score: 0.55 for the made-up groups; in a table the score where the group matters under the most rules, nearest to the middle
    function dom0() {
      const mid = (dom.lo + dom.hi) / 2; if (!own()) return 0.55; if (!okB()) return mid;
      let best = mid, bn = -1; for (let i = 0; i <= 100; i++) { const s = mid + (i % 2 ? 1 : -1) * Math.ceil(i / 2) * (dom.hi - dom.lo) / 200, n = CR.filter(c => { const r = sol(c); return Math.abs(A.chance(r.polA, s) - A.chance(r.polB, s)) > 1e-6; }).length; if (n > bn) { bn = n; best = s; } } return best;
    }
    const curS = () => (walk >= 0 ? dom.lo + (dom.hi - dom.lo) * walk / KS : st.s), NEAR = 20;
    function setS(v) { runD.stop(); walk = -1; const q = (dom.hi - dom.lo) / 200; st.s = clampT(dom.lo + Math.round((v - dom.lo) / q) * q); save(); refreshD(); }
    const chances = c => { const r = sol(c), s = curS(); return [A.chance(r.polA, s), A.chance(r.polB, s)]; }, unlike = c => { const [a, b] = chances(c); return Math.abs(a - b) > 1e-6; };
    const rangeTxt = c => { const r = sol(c), d = A.differ(r.polA, r.polB, dom.lo, dom.hi); return d.length ? d.map(q => `${tx(q.lo)} to ${tx(q.hi)}`).join(', ') : 'at no score'; };
    function refreshD() {
      if (!detOn() || !cur) return; const s = curS(), w = W(); sS.set(s, true);
      const ok = okB(), n = ok ? CR.filter(unlike).length : 0;
      runD.info(!ok ? 'Both groups need both outcomes.' : `Score ${tx(s)}: the group matters under ${n} of ${CR.length} rules.`);
      ['A', 'B'].forEach(g => { (g === 'A' ? noteA : noteB).textContent = own() ? `${nameOf(g)}: ${G()[g].n} rows. Of the ${Math.min(NEAR, G()[g].n)} with the closest scores, ${pct(A.near(G()[g], s, NEAR), 0)} are positive.` : `With this score, ${pct(A.near(G()[g], s))} of group ${g} ${w.of}.`; PG.ui.retitle(g === 'A' ? gA : gB, 'Group ' + g + (own() ? ' · ' + nameOf(g) : '')); });
      drawAll(); insp.refresh(); paintDiag();
    }
    function paintDet() {
      const s = curS(), w = W(), ok = okB(), kb = document.activeElement && diag.contains(document.activeElement) ? document.activeElement.dataset.k : null;
      const word = p => (p > 1 - 1e-9 ? w.Ap : p < 1e-9 ? w.Dn : `${pct(p, 0)} by lot`), cap = t => t[0].toUpperCase() + t.slice(1), pin = insp.pinned && insp.pinned.kind === 'crit' ? insp.pinned.id : null;
      const rows = CR.map(c => { if (!ok) return `<tr><th scope="row">${A.CRIT[c].name}</th><td>–</td><td>–</td><td>–</td></tr>`; const [a, b] = chances(c), d = unlike(c); return `<tr data-k="${c}" class="${pin === c ? 'on' : ''}"><th scope="row"><button type="button" data-act="rule" data-k="${c}" aria-pressed="${pin === c}">${A.CRIT[c].name}</button></th><td${a ? ' class="yes"' : ''}>${cap(word(a))}</td><td${b ? ' class="yes"' : ''}>${cap(word(b))}</td><td${d ? ' class="diff"' : ''}>${d ? `Yes, for ${a > b ? 'A' : 'B'}` : 'No'}</td></tr>`; }).join('');
      const pa = ok ? A.near(G().A, s, NEAR) : NaN, pb = ok ? A.near(G().B, s, NEAR) : NaN, up = ok ? CR.filter(c => { const [a, b] = chances(c); return a > b + 1e-6; }) : [], dn = ok ? CR.filter(c => { const [a, b] = chances(c); return b > a + 1e-6; }) : [];
      const say = !ok ? 'One group has only one kind of outcome, so the rules cannot be compared.' : (up.length + dn.length === 0 ? 'At this score every rule treats A and B alike.' : up.length && dn.length ? `The same person does better as a member of A under ${up.length} rule${up.length > 1 ? 's' : ''} and as a member of B under ${dn.length}.` : `Where the group matters, it helps a member of ${up.length ? 'A' : 'B'}.`)
        + ` ${pct(pa, 0) === pct(pb, 0) ? 'The score means about the same in both groups' : 'The score itself does not mean the same'}: ${pct(pa, 0)} of ${own() ? 'the closest rows in A are positive' : `A with this score ${w.of}`}, ${pct(pa, 0) === pct(pb, 0) ? 'and' : 'against'} ${pct(pb, 0)} in B.` + (own() ? '' : ' One threshold treats equal scores alike. The best threshold per group treats equal chances alike: it approves from 50% on.');
      const html = `<p class="fa-dh">A person has the score ${tx(s)}. Does it matter whether they are in A or B?</p><table class="fa-tab fa-dt"><thead><tr><th scope="col">Best rule under each criterion</th><th scope="col">In group A</th><th scope="col">In group B</th><th scope="col">Does the group matter?</th></tr></thead><tbody>${rows}</tbody></table><p class="fa-say">${say}</p><p class="pg-note">In the strips: filled means ${w.ap}, hatched means by lot, and the thick line marks the scores where the group matters.</p>`;
      if (diag._h !== html) { diag._h = html; diag.innerHTML = html; if (kb) { const b = diag.querySelector(`button[data-k="${kb}"]`); if (b) b.focus({ preventScroll: true }); } }
    }
    function drawLanes() {
      { const C = PG.col(), v = own() ? 'selected' : 'approved'; PG.key(cv.lanes).set([{ s: 1, r: 5.4, fill: PG.rgba(C.slate, 0.5), stroke: C.slate, t: v }, { s: 1, r: 5.4, fill: PG.rgba(C.slate, 0.1), stroke: C.slate, dash: '2 1.6', t: `${v} by chance (stripes)` }, { s: 'l', stroke: C.rose, lw: 3, t: 'the groups are treated differently' }]); }
      const { c, ctx, w, h, C } = start('lanes', [0, 0, 0, 0]), l = 30, r = w - 12, t = 24, bot = h - 22, rh = (bot - t) / CR.length, X = v => l + (r - l) * (v - dom.lo) / (dom.hi - dom.lo), ix = x => dom.lo + (dom.hi - dom.lo) * (x - l) / (r - l), s = curS(), sel = insp.active();
      title(ctx, C, `Scores each rule ${own() ? 'selects' : 'approves'}`, 10, 13); c.map = { l, r, t, rh, X, ix };
      if (!okB()) { PG.text(ctx, 'A rate is undefined in one group.', w / 2, h / 2, { C, size: 12, align: 'center', color: C.ink2 }); return; }
      const lh = Math.max(8, Math.min(15, (rh - 25) / 2));
      CR.forEach((k, i) => {
        const y = t + i * rh, q = sol(k); if (sel && sel.kind === 'crit' && sel.id === k) { ctx.fillStyle = PG.rgba(C.ink, 0.07); ctx.fillRect(4, y, w - 8, rh - 2); }
        PG.text(ctx, A.CRIT[k].name, l, y + 9, { C, size: 11.5, bold: true });
        [['A', q.polA], ['B', q.polB]].forEach(([g, pol], j) => {
          const yy = y + 17 + j * (lh + 2), col = gcol(C, g); PG.marker(ctx, 18, yy + lh / 2, 4.2, j, col); ctx.fillStyle = PG.rgba(C.slate, 0.1); ctx.fillRect(l, yy, r - l, lh);
          A.bands(pol).forEach(b => {
            if (b.p < 1e-9) return; const x0 = X(Math.max(dom.lo, b.lo)), x1 = X(Math.min(dom.hi, b.hi)); if (x1 - x0 < 0.5) return; const full = b.p > 1 - 1e-9;
            ctx.fillStyle = PG.rgba(col, full ? 0.5 : 0.12); ctx.fillRect(x0, yy, x1 - x0, lh);
            if (!full) { ctx.save(); ctx.beginPath(); ctx.rect(x0, yy, x1 - x0, lh); ctx.clip(); hatch(ctx, x0, yy, x1, yy + lh, col, 7); ctx.restore(); }
            ctx.save(); ctx.setLineDash(j ? [4, 2.5] : []); ctx.strokeStyle = col; ctx.lineWidth = 1.3; ctx.strokeRect(x0, yy, x1 - x0, lh); ctx.restore();
          });
        });
        A.differ(q.polA, q.polB, dom.lo, dom.hi).forEach(d => { ctx.fillStyle = C.rose; ctx.fillRect(X(d.lo), y + 17 + 2 * lh + 4, Math.max(2, X(d.hi) - X(d.lo)), 3); });
      });
      const nk = nice(dom.lo, dom.hi); nk.v.forEach(v => tick(ctx, C, F(v, nk.d), X(v), bot + 11));
      line(ctx, [[X(s), t - 4], [X(s), bot]], C.ink, 2);
      c.el.setAttribute('aria-label', `Scores that each rule approves in each group. At score ${tx(s)}: ${CR.map(k => { const [a, b] = chances(k); return `${A.CRIT[k].name}, A ${pct(a, 0)}, B ${pct(b, 0)}`; }).join('; ')}. Left and right arrow keys move the score, up and down step through the rules.`);
    }
    function drawNear() {
      const { c, ctx, w, h, C, b } = start('near', [38, 12, 28, 36]), X = v => b.l + (b.r - b.l) * (v - dom.lo) / (dom.hi - dom.lo), ix = x => dom.lo + (dom.hi - dom.lo) * (x - b.l) / (b.r - b.l), Y = v => b.b - (b.b - b.t) * v, s = curS();
      title(ctx, C, own() ? `Share positive, ${NEAR} closest rows` : 'Chance to repay at each score', 10, 13); c.map = { l: b.l, r: b.r, X, ix };
      [0, 0.25, 0.5, 0.75, 1].forEach(v => { line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], v === 0.5 ? C.ink2 : C.line, 1, v === 0.5 ? [2, 3] : []); tick(ctx, C, 100 * v + '%', b.l - 5, Y(v), 'right'); });
      const nk = nice(dom.lo, dom.hi); nk.v.forEach(v => tick(ctx, C, F(v, nk.d), X(v), b.b + 11)); tick(ctx, C, 'score', b.r, b.b + 25, 'right');
      line(ctx, [[X(s), b.t], [X(s), b.b]], C.ink, 2);
      ['A', 'B'].forEach((g, j) => { const q = G()[g], p = []; for (let i = 0; i <= 200; i++) { const v = dom.lo + (dom.hi - dom.lo) * i / 200; p.push([X(v), Y(A.near(q, v, NEAR))]); } line(ctx, p, gcol(C, g), 2.4, gdash(g)); });
      const va = A.near(G().A, s, NEAR), vb = A.near(G().B, s, NEAR), left = X(s) > (b.l + b.r) / 2, hi = va >= vb, ya = Y(va), yb = Y(vb), gap = Math.max(0, 15 - Math.abs(ya - yb)) / 2;
      [['A', va, ya + (hi ? -gap : gap)], ['B', vb, yb + (hi ? gap : -gap)]].forEach(([g, v, y], j) => { PG.marker(ctx, X(s), Y(v), 5.5, j, gcol(C, g), C.surface, 1.5); PG.text(ctx, `${g} ${pct(v, 0)}`, X(s) + (left ? -12 : 12), Math.max(b.t + 6, Math.min(b.b - 6, y)), { C, size: 12.5, bold: true, halo: true, align: left ? 'right' : 'left', color: gcol(C, g) }); });
      c.el.setAttribute('aria-label', `Chance of a positive outcome at score ${tx(s)}: A ${pct(va, 0)}, B ${pct(vb, 0)}. Left and right arrow keys move the score.`);
    }
    function detCard() {
      const s = curS(), q = G(); return card('Detective', `One person with the score ${tx(s)}`, 'rose', `The other views compare groups. Here one person asks: would the answer be the same if I belonged to the other group? A rule that makes some rate equal for the groups can still treat two people with the same score differently. The table lists the scores where that happens.`,
        own() ? null : ['\\Pr(\\text{repay}\\mid s) = \\frac{\\pi f_1(s)}{\\pi f_1(s) + (1-\\pi) f_0(s)}', `\\text{A: } ${R3(A.posterior(q.A, s))},\\quad \\text{B: } ${R3(A.posterior(q.B, s))}`],
        CR.map(c => [A.CRIT[c].name, rangeTxt(c)]), own() ? 'Click a rule for its card.' : 'π: the group’s base rate. f₁ and f₀: the score curves of those who would and would not repay. Click a rule for its card.');
    }

    /* ---------- Part C: state ---------- */
    const parC = () => (guessing() ? (st.gObj || guessQ()).par : { tp: st.tp, fp: st.fp, qa: st.qa, qb: st.qb });
    const fullC = () => { const p = parC(); return { a: A.full({ base: p.qa }, p.tp, p.fp), b: A.full({ base: p.qb }, p.tp, p.fp) }; };
    const shownC = () => !guessing() || (st.guess != null && st.scored);      // before the answer the areas stay unshaded
    function buildC() { const p = parC(), s = guessing() ? 1 : st.sd; ppl = { A: A.people(2 * s, CAP, p.qa, p.tp, p.fp), B: A.people(2 * s + 1, CAP, p.qb, p.tp, p.fp) }; }
    function changedC() { if (guessing()) return; if (!runC.playing()) nP = CAP; buildC(); save(); refreshC(); }
    function refreshC() { if (st.part !== 'C') return; paintRailC(); drawAll(); insp.refresh(); paintDiag(); }
    function paintRailC() {
      const { a, b } = fullC();
      metC.set(pct(a.ppv), pct(b.ppv), pts(Math.abs(a.ppv - b.ppv)));
      runC.info(guessing() ? (st.guess == null ? '' : `${nP} of ${CAP} applicants per group.`) : `${nP} of ${CAP} applicants per group drawn.`);
      const p = parC();
      noteTry.textContent = p.tp === 0 && p.fp === 0 ? 'Nobody is approved, so precision is 0/0: undefined (–).' : p.qa === p.qb ? 'Same base rate and same error rates: now all four rates match.' : p.fp === 0 ? 'No false approvals: precision is 100% in both groups. This is the exception.' : p.tp === 0 ? 'Only people who would not repay are approved: precision is 0% in both groups.' : `The error rates match, the base rates do not. The precision gap is ${pts(Math.abs(a.ppv - b.ppv))} points, and no threshold trick removes it while FPR > 0.`;
    }

    /* ---------- part and mode ---------- */
    function syncPart() {
      segPart.set(st.part, true);
      partNote.textContent = { A: 'One score, two groups, one rule. Are the groups treated alike?', B: 'Pick what must be equal. The lab finds the most accurate rule and shows its price.', C: 'Give both groups the same error rates. Something else must differ.' }[st.part];
      syncGroups();
    }
    function stopAll() { runD.stop(); walk = -1; runA.stop(); runB.stop(); runC.stop(); clearTimeout(playT); stopReplay(); }
    function open() {
      st.rev = -1; st.guess = null; st.gObj = null; st.scored = false; sweep = -1; run = -1; gstep = -1; hp = {}; sols = {}; trs = {};
      if (guessing()) { GG = guessG(); dom = { lo: 0, hi: 1 }; nP = 0; } else { buildG(); nP = CAP; toStart(); if (fresh()) st.shown = {}; }
      if (st.part === 'C') buildC();
      buildStage(); refresh(); paintDiag();
    }
    function guessG() { const S = A.SCEN[st.part === 'B' ? guessQ().scen : 'sec']; return { A: A.norm(S.A), B: A.norm(S.B) }; }
    function leaveQ() { if (st.scored) st.gq[st.part]++; st.scored = false; }
    function setPart(v) { if (v === st.part) return; leaveQ(); stopAll(); insp.pin(null); st.part = v; startOver(); syncPart(); open(); save(); }
    // Detective has no parts: remember the part and come back to it
    function setMix(v) {
      leaveQ(); stopAll(); st.guess = null; insp.pin(null);      // this repaints the old view, so the part changes only after it
      if (v === 'detective' && !detOn()) { st.back = st.part; st.part = 'B'; } else if (v !== 'detective' && detOn()) { st.part = st.back || 'A'; st.back = null; }
 st.mx = v; modeBar.set(v); grow.stick(v === 'classic'); if (v !== 'guess') buildG(); else GG = guessG(); syncPart(); open(); save(); }

    /* ---------- drawing helpers ---------- */
    function drawAll() { if (!cur) return; Object.keys(cv).forEach(k => { if (cv[k].visible()) DRAW[k](); }); }
    const start = (key, b) => { const c = cv[key], f = c.fit(), C = PG.col(); f.ctx.clearRect(0, 0, f.w, f.h); return { c, ctx: f.ctx, w: f.w, h: f.h, C, b: { l: b[0], r: f.w - b[1], t: b[2], b: f.h - b[3] } }; };
    const line = (ctx, p, color, w, dash) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); p.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); ctx.restore(); };
    const tick = (ctx, C, s, x, y, align) => PG.text(ctx, s, x, y, { C, size: 11, align: align || 'center', color: C.ink2 });
    const nice = (lo, hi) => { const r = (hi - lo) / 4, p = Math.pow(10, Math.floor(Math.log10(r))), s = [1, 2, 2.5, 5, 10].map(m => m * p).find(v => v >= r * 0.8), o = []; for (let v = Math.ceil(lo / s - 1e-9) * s; v <= hi + 1e-9 * s; v += s) o.push(Math.abs(v) < 1e-12 ? 0 : v); return { s, v: o, d: Math.max(0, Math.ceil(-Math.log10(s) - 1e-9) + (/^25/.test(String(Math.round(s / p * 10))) ? 1 : 0)) }; };      // round tick values, and the decimals they need
    const title = (ctx, C, s, x, y) => PG.text(ctx, s, x, y, { C, size: 12, bold: true, color: C.ink });
    const measure = (ctx, C, s, size, bold) => { ctx.font = `${bold ? 700 : 600} ${size}px ${C.font}`; return ctx.measureText(s).width; };
    const hatch = (ctx, x0, y0, x1, y1, color, gap) => { ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.beginPath(); const H = y1 - y0; for (let x = x0 - H - (x0 - H) % (gap || 7); x < x1; x += gap || 7) { ctx.moveTo(x, y1); ctx.lineTo(x + H, y0); } ctx.stroke(); };
    const box = (ctx, x, y, w, h, color, a, hat, on, C, rad) => { const path = () => { ctx.beginPath(); if (rad && ctx.roundRect) ctx.roundRect(x, y, w, h, rad); else ctx.rect(x, y, w, h); }; ctx.save(); path(); ctx.fillStyle = PG.rgba(color, a); ctx.fill(); if (hat && w > 0 && h > 0) { path(); ctx.clip(); hatch(ctx, x, y, x + w, y + h, PG.rgba(color, 0.5)); } ctx.restore(); ctx.strokeStyle = on ? C.ink : color; ctx.lineWidth = on ? 2.6 : 1.2; path(); ctx.stroke(); };
    const gcol = (C, g) => (g === 'A' ? C.blue : C.purple), gdash = g => (g === 'A' ? [] : [7, 4]);
    const badge = (ctx, C, g, x, y, label, size) => PG.abBadge(ctx, g, x, y, gcol(C, g), label, { C, r: 9, size: size || 12 });
    const fitTxt = (ctx, C, list, room, size, bold) => list.find(s => measure(ctx, C, s, size, bold) <= room) || list[list.length - 1];

    /* ---------- Part A: drawing ---------- */
    // the height of the two outcomes over the score axis: curves for normal scores, bars for a table
    function shape(g) {
      if (hp['s' + g]) return hp['s' + g];
      const q = G()[g];
      if (q.kind === 'norm') { const xs = Array.from({ length: 161 }, (_, i) => dom.lo + (dom.hi - dom.lo) * i / 160); return (hp['s' + g] = { xs, pos: xs.map(x => q.base * A.pdf(x, q.pos[0], q.pos[1])), neg: xs.map(x => (1 - q.base) * A.pdf(x, q.neg[0], q.neg[1])) }); }
      const all = G().A.s.concat(G().B.s), wd = Math.max(...all) - Math.min(...all), whole = wd >= 5 && wd <= 40 && all.every(Number.isInteger), lo = whole ? Math.min(...all) - 0.5 : dom.lo, hi = whole ? Math.max(...all) + 0.5 : dom.hi, nb = whole ? wd + 1 : 24, bw = (hi - lo) / nb, pos = new Array(nb).fill(0), neg = pos.slice();
      q.s.forEach((s, i) => { (q.y[i] ? pos : neg)[Math.max(0, Math.min(nb - 1, Math.floor((s - lo) / bw)))] += 1; });
      return (hp['s' + g] = { bins: true, lo, bw, nb, cp: pos, cn: neg, pos: pos.map(v => v / q.n / bw), neg: neg.map(v => v / q.n / bw) });
    }
    function drawDens() {
      const { c, ctx, w, h, C } = start('dens', [0, 0, 0, 0]), W0 = W(), r = resA(), sel = insp.active(), small = w < 480, mw = small ? 112 : Math.min(190, w * 0.3), l = 12, rgt = w - mw - (small ? 16 : 26), X = v => l + (rgt - l) * (v - dom.lo) / (dom.hi - dom.lo);
      const top0 = 24, rowH = (h - top0 - 18) / 2, S = { A: shape('A'), B: shape('B') }, peak = 1.06 * Math.max(...S.A.pos, ...S.A.neg, ...S.B.pos, ...S.B.neg), cells = [];
      // legend
      let lx = l; const lg = (col, t, dash, hat) => { ctx.save(); ctx.beginPath(); ctx.rect(lx, 6, 11, 11); if (hat) { ctx.clip(); hatch(ctx, lx, 6, lx + 11, 17, C.ink, 4); } else { ctx.fillStyle = PG.rgba(col, 0.4); ctx.fill(); } ctx.restore(); line(ctx, [[lx, 17], [lx, 6], [lx + 11, 6], [lx + 11, 17]], hat ? C.ink2 : col, 1.5, dash); PG.text(ctx, t, lx + 16, 12, { C, size: 11.5 }); lx += 28 + measure(ctx, C, t, 11.5); };
      lg(C.teal, W0.neg, [3, 2]); lg(C.orange, W0.pos); lg(C.ink, small ? 'mistake' : 'mistakes', [], true);
      if (!small) PG.text(ctx, own() && !guessing() ? 'rows counted' : 'per 1,000 in each group', w - 10, 12, { C, size: 11.5, align: 'right', color: C.ink2 });
      ['A', 'B'].forEach((g, k) => {
        const y0 = top0 + k * rowH, top = y0 + 22, base = y0 + rowH - 3, Y = v => base - (base - top - 15) * v / peak, t = thr(g), xt = Math.max(l, Math.min(rgt, X(t))), q = g === 'A' ? r.a : r.b, sh = S[g];
        ctx.fillStyle = PG.rgba(C.slate, 0.09); ctx.fillRect(xt, top, rgt - xt, base - top);
        [['neg', C.teal, [5, 3]], ['pos', C.orange, []]].forEach(([key, col, dash]) => {
          const p = sh.bins ? [].concat(...sh[key].map((v, i) => [[X(sh.lo + i * sh.bw), Y(v)], [X(sh.lo + (i + 1) * sh.bw), Y(v)]])) : sh[key].map((v, i) => [X(sh.xs[i]), Y(v)]);
          const area = (x0, x1, bad) => { if (x1 <= x0) return; ctx.save(); ctx.beginPath(); ctx.rect(x0, top - 2, x1 - x0, base - top + 2); ctx.clip(); ctx.beginPath(); ctx.moveTo(p[0][0], base); p.forEach(z => ctx.lineTo(z[0], z[1])); ctx.lineTo(p[p.length - 1][0], base); ctx.closePath(); ctx.fillStyle = PG.rgba(col, bad ? 0.2 : 0.3); ctx.fill(); if (bad) { ctx.clip(); hatch(ctx, x0, top, x1, base, col); } ctx.restore(); };
          area(l, xt, key === 'pos'); area(xt, rgt, key === 'neg'); line(ctx, p, col, 2, dash);
        });
        line(ctx, [[l, base], [rgt, base]], C.line, 1.2);
        if (sel && sel.kind === 'x' && sel.g === g) line(ctx, [[X(sel.s), top], [X(sel.s), base]], C.ink2, 1.4, [3, 3]);
        // name of the group, then the threshold
        badge(ctx, C, g, l, y0 + 10, fitTxt(ctx, C, [`${nameOf(g)} · base rate ${pct(q.base, 0)} (${W0.of})`, `${nameOf(g)} · base rate ${pct(q.base, 0)}`, `base rate ${pct(q.base, 0)}`], rgt - l - 26, 12, true));
        const on = sel && sel.kind === 'thr' && sel.g === g; line(ctx, [[xt, top - 2], [xt, base]], C.ink, on ? 3.2 : 2.2);
        const lab = `t = ${sweep >= 0 ? F(t, 2) : tx(t)}`, lw = measure(ctx, C, lab, 12, true), side = xt + lw + 12 > rgt ? -1 : 1;
        PG.text(ctx, lab, xt + side * 7, top + 8, { C, size: 12, bold: true, halo: true, align: side < 0 ? 'right' : 'left' });
        if (!small) { const xd = xt - 7 - (side < 0 ? lw + 8 : 0), xa = xt + 7 + (side > 0 ? lw + 8 : 0); if (xd - l > 50) PG.text(ctx, `◂ ${W0.Dn}`, xd, top + 8, { C, size: 11.5, align: 'right', color: C.ink2, halo: true }); if (rgt - xa > 62) PG.text(ctx, `${W0.Ap} ▸`, xa, top + 8, { C, size: 11.5, color: C.ink2, halo: true }); }
        ctx.beginPath(); ctx.arc(xt, base - 0.42 * (base - top), 8, 0, 7); ctx.fillStyle = C.ink; ctx.fill(); PG.text(ctx, '◂▸', xt, base - 0.42 * (base - top) + 0.5, { C, size: 11, bold: true, align: 'center', color: C.surface });
        // the confusion matrix
        const mx = w - mw - 8, my = y0 + 18, cw = mw / 2, ch = (rowH - 24) / 2, N = own() && !guessing() ? G()[g].n : 1000;
        PG.text(ctx, W0.ap, mx + cw / 2, y0 + 9, { C, size: 11, align: 'center', color: C.ink2 }); PG.text(ctx, small ? 'not' : W0.dn, mx + 1.5 * cw, y0 + 9, { C, size: 11, align: 'center', color: C.ink2 });
        [['tp', 0, 0, C.orange, 0], ['fn', 1, 0, C.orange, 1], ['fp', 0, 1, C.teal, 1], ['tn', 1, 1, C.teal, 0]].forEach(([id, i, j, col, bad]) => {
          const x = mx + i * cw + 1.5, y = my + j * ch + 1.5, tot = j ? 1 - q.base : q.base, onc = sel && sel.kind === 'cell' && sel.id === g + id;
          box(ctx, x, y, cw - 3, ch - 3, col, 0.07 + 0.38 * (tot > 0 ? q[id] / tot : 0), bad, onc, C, 6);
          PG.text(ctx, int(N * q[id]), x + 7, y + (ch - 3) / 2, { C, size: 14, bold: true, halo: true }); PG.text(ctx, id.toUpperCase(), x + cw - 9, y + (ch - 3) / 2, { C, size: 11, align: 'right', color: C.ink, halo: true });
          cells.push({ id: g + id, g, k: id, x, y, w: cw - 3, h: ch - 3 });
        });
      });
      const nt = nice(dom.lo, dom.hi), tv = X(nt.v[1]) - X(nt.v[0]) < 62 ? nt.v.filter((_, i) => i % 2 === 0) : nt.v; tv.forEach(v => tick(ctx, C, F(v, nt.d), Math.max(l + 10, Math.min(rgt - 10, X(v))), h - 8));
      if (tv.length > 1) PG.text(ctx, 'score', (Math.max(l + 10, X(tv[0])) + X(tv[1])) / 2, h - 8, { C, size: 11, align: 'center', color: C.ink2 });
      c.map = { X, ix: px => dom.lo + (px - l) / (rgt - l) * (dom.hi - dom.lo), l, r: rgt, split: top0 + rowH, cells };
      c.el.setAttribute('aria-label', `Score densities. Group A, threshold ${tx(thr('A'))}: ${pct(r.a.sel)} ${W0.ap}, TPR ${pct(r.a.tpr)}, FPR ${pct(r.a.fpr)}. Group B, threshold ${tx(thr('B'))}: ${pct(r.b.sel)} ${W0.ap}, TPR ${pct(r.b.tpr)}, FPR ${pct(r.b.fpr)}. Left and right arrow keys move the threshold${st.lk ? '' : ', up and down choose the group'}.`);
    }
    // four rates, a bar per group, and the gap; Part C adds what happened to the people drawn (diamonds)
    function drawBars() {
      const { c, ctx, w, h, C } = start('bars', [0, 0, 0, 0]), C_ = st.part === 'C', r = C_ ? fullC() : resA(), sel = insp.active(), hide = C_ && !shownC(), cnt = C_ && nP > 0 ? { a: A.count(ppl.A, nP), b: A.count(ppl.B, nP) } : null;
      title(ctx, C, C_ ? (w > 300 ? 'Expected rates (bars), drawn so far (◆)' : 'Expected (bars), drawn (◆)') : 'Rates per group', 10, 13);
      const t = 24, rh = (h - t - 4) / 4, l = 30, bw = w - l - 54, rows = [];
      A.KEYS.forEach((k, i) => {
        const y = t + i * rh, a = r.a[k], b = r.b[k], gap = Math.abs(a - b), on = sel && sel.kind === 'rate' && sel.id === k, bh = Math.max(9, Math.min(17, (rh - 23) / 2)), unk = hide && (k === 'ppv' || k === 'sel');
        if (on) { ctx.fillStyle = PG.rgba(C.ink, 0.07); ctx.fillRect(4, y, w - 8, rh - 2); }
        PG.text(ctx, RATE[k][0], 10, y + 9, { C, size: 11.5, bold: true });
        const same = gap < 5e-4; PG.text(ctx, unk ? 'gap ?' : !isFinite(gap) ? 'gap –' : same ? 'equal ✓' : `gap ${pts(gap)}` + (w > 300 ? ' points' : ''), w - 10, y + 9, { C, size: 11.5, bold: true, align: 'right', color: unk || !isFinite(gap) ? C.ink2 : same ? C.good : C.rose });
        [['A', a, 'a'], ['B', b, 'b']].forEach(([g, v, z], j) => {
          const yy = y + 18 + j * (bh + 2.5), col = gcol(C, g);
          PG.marker(ctx, 19, yy + bh / 2, 4.5, j, col);
          const bar = ww => { ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(l, yy, ww, bh, Math.min(4, ww / 2)); else ctx.rect(l, yy, ww, bh); };
          ctx.fillStyle = PG.rgba(C.slate, 0.1); bar(bw); ctx.fill();
          if (unk) { PG.text(ctx, '?', l + 6, yy + bh / 2, { C, size: 11, bold: true }); }
          else if (isFinite(v)) { if (v > 0) { bar(bw * v); ctx.fillStyle = PG.rgba(col, j ? 0.35 : 0.6); ctx.fill(); ctx.save(); ctx.setLineDash(j ? [4, 2.5] : []); ctx.strokeStyle = col; ctx.lineWidth = 1.5; bar(bw * v); ctx.stroke(); ctx.restore(); } }
          if (cnt && isFinite(cnt[z][k]) && (!guessing() || st.guess != null)) { const x = l + bw * cnt[z][k], m = yy + bh / 2; ctx.beginPath(); ctx.moveTo(x, m - 5.5); ctx.lineTo(x + 5, m); ctx.lineTo(x, m + 5.5); ctx.lineTo(x - 5, m); ctx.closePath(); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.stroke(); }
          PG.text(ctx, unk ? '?' : pct(v), w - 8, yy + bh / 2, { C, size: 11.5, bold: true, align: 'right' });
        });
        rows.push({ k, y0: y, y1: y + rh });
      });
      c.map = { rows };
      c.el.setAttribute('aria-label', 'Rates per group. ' + (hide ? 'Hidden until you guess.' : A.KEYS.map(k => `${RATE[k][0]}: A ${pct(r.a[k])}, B ${pct(r.b[k])}`).join('. ')) + '. Arrow keys step through the rates.');
    }
    const curvePts = g => { const q = G()[g]; return q.kind === 'norm' ? A.hullPts(q) : q.fpr.map((f, i) => [f, q.tpr[i]]); };
    function plane(key, name, b0) {
      const o = start(key, b0 || [36, 12, 26, 34]), { ctx, C, b } = o, X = v => b.l + (b.r - b.l) * v, Y = v => b.b - (b.b - b.t) * v;
      for (let k = 0; k <= 4; k++) { const v = k / 4; line(ctx, [[X(v), b.t], [X(v), b.b]], PG.rgba(C.line, 0.6), 1); line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], PG.rgba(C.line, 0.6), 1); tick(ctx, C, String(v), X(v), b.b + 11, k === 4 ? 'right' : 'center'); tick(ctx, C, String(v), b.l - 5, Y(v), 'right'); }
      line(ctx, [[b.l, b.t], [b.l, b.b], [b.r, b.b]], C.line, 1.2);
      title(ctx, C, name, 10, 13);
      return Object.assign(o, { X, Y });
    }
    const rocName = w => (w > 330 ? 'Receiver operating characteristic (ROC)' : 'ROC curves');
    function drawRoc() {
      const { c, ctx, w, C, b, X, Y } = plane('roc', rocName(cv.roc.wrap.clientWidth)), sel = insp.active(), r = resA(), marks = [];
      line(ctx, [[X(0), Y(0)], [X(1), Y(1)]], C.ink2, 1.2, [4, 4]);
      ['B', 'A'].forEach(g => {
        const q = G()[g], col = gcol(C, g); if (!A.usable(q)) { PG.text(ctx, `${g}: one outcome is missing, no curve`, X(0.98), Y(0.3) - (g === 'A' ? 15 : 0), { C, size: 11, align: 'right', color: C.warn }); return; }
        const p = curvePts(g).map(z => [X(z[0]), Y(z[1])]);
        if (sweep >= 0) { ctx.globalAlpha = 0.25; line(ctx, p, col, 1.6, gdash(g)); ctx.globalAlpha = 1; const f = g === 'A' ? r.a.fpr : r.b.fpr, t0 = g === 'A' ? r.a.tpr : r.b.tpr; line(ctx, p.filter(z => z[0] <= X(f) + 0.01 && z[1] >= Y(t0) - 0.01).concat([[X(f), Y(t0)]]), col, 2.8, gdash(g)); } else line(ctx, p, col, 2.4, gdash(g));
      });
      const pt = { A: [X(r.a.fpr), Y(r.a.tpr)], B: [X(r.b.fpr), Y(r.b.tpr)] };
      if (sweep < 0) others().forEach(z => ['a', 'b'].forEach((k, j) => { const x = X(z.r[k].fpr), y = Y(z.r[k].tpr), P = pt['AB'[j]]; if (Math.hypot(x - P[0], y - P[1]) < 4) return; PG.marker(ctx, x, y, 4.5, j, C.surface, gcol(C, 'AB'[j]), 1.8); nrTag(ctx, C, z.i, x + 11, y + 10); }));
      if (isFinite(pt.A[0] + pt.A[1] + pt.B[0] + pt.B[1])) line(ctx, [pt.A, pt.B], C.ink2, 1.3, [2, 3]);
      ['B', 'A'].forEach(g => { if (!isFinite(pt[g][0] + pt[g][1])) return; const on = sel && (sel.kind === 'roc' || sel.kind === 'thr') && sel.g === g; PG.marker(ctx, pt[g][0], pt[g][1], on ? 7.5 : 6, g === 'A' ? 0 : 1, gcol(C, g), on ? C.ink : C.surface, on ? 2.4 : 1.5); marks.push({ g, x: pt[g][0], y: pt[g][1] }); });
      let y = Y(0) - 32; ['A', 'B'].forEach(g => { if (!A.usable(G()[g])) return; const s = `area ${F(A.auc(G()[g]), 2)}`; badge(ctx, C, g, b.r - 28 - measure(ctx, C, s, 11.5, true) - 4, y, s, 11.5); y += 21; });
      PG.text(ctx, 'FPR →', b.r, b.b + 25, { C, size: 11, align: 'right', color: C.ink2 }); PG.text(ctx, '↑ TPR', b.l + 4, b.t + 8, { C, size: 11, color: C.ink2, halo: true });
      c.map = { X, Y, marks };
      c.el.setAttribute('aria-label', `ROC curves: TPR against FPR over all thresholds. Group A is at FPR ${pct(r.a.fpr)}, TPR ${pct(r.a.tpr)}; group B at FPR ${pct(r.b.fpr)}, TPR ${pct(r.b.tpr)}. Left and right arrow keys move the threshold.`);
    }

    /* ---------- Part B: drawing ---------- */
    const hull = g => hp['h' + g] || (hp['h' + g] = A.hullPts(G()[g]));
    const topAt = (p, f) => { let i = p.length - 1; while (i > 0 && p[i][0] > f + 1e-12) i--; if (i === p.length - 1) return p[i][1]; const [x0, y0] = p[i], [x1, y1] = p[i + 1]; return x1 - x0 < 1e-15 ? y1 : y0 + (y1 - y0) * (f - x0) / (x1 - x0); };
    const noB = (ctx, C, w, h) => { PG.text(ctx, 'Both groups need', w / 2, h / 2 - 9, { C, size: 12, align: 'center', color: C.warn }); PG.text(ctx, 'both outcomes', w / 2, h / 2 + 9, { C, size: 12, align: 'center', color: C.warn }); };
    function drawPlane() {
      const { c, ctx, w, h, C, b, X, Y } = plane('plane', cv.plane.wrap.clientWidth > 330 ? 'ROC plane: what each rule reaches' : 'ROC plane'); c.map = null;
      if (!okB()) { noB(ctx, C, w, h); return; }
      const cr = hiddenB() ? 'one' : crit(), r = nowB(), sel = insp.active(), hA = hull('A'), hB = hull('B'), marks = [], onR = sel && sel.kind === 'region';
      const fs = [...new Set(hA.concat(hB).map(p => p[0]).concat(Array.from({ length: 51 }, (_, i) => i / 50)))].sort((x, y) => x - y), edge = [[0, 0]].concat(fs.map(f => [f, Math.min(topAt(hA, f), topAt(hB, f))]));
      ctx.save(); ctx.beginPath(); edge.forEach(([f, t], i) => (i ? ctx.lineTo(X(f), Y(t)) : ctx.moveTo(X(f), Y(t)))); ctx.closePath(); ctx.fillStyle = PG.rgba(C.green, onR ? 0.3 : cr === 'odds' ? 0.2 : 0.1); ctx.fill(); ctx.clip(); hatch(ctx, b.l, b.t, b.r, b.b, PG.rgba(C.green, cr === 'odds' || onR ? 0.4 : 0.2), 10); ctx.restore();
      line(ctx, [[X(0), Y(0)], [X(1), Y(1)]], C.ink2, 1.2, [4, 4]);
      if (run < 0) others().filter(z => Math.abs(z.q.db - st.db) > 1e-9).forEach(z => { const g = A.scenarioGroups(z.q).B, p = A.hullPts(g).map(v => [X(v[0]), Y(v[1])]), off = v => Math.abs((v[0] - b.l) / (b.r - b.l) + (b.b - v[1]) / (b.b - b.t) - 1), m = p.reduce((q, v) => (off(v) < off(q) ? v : q)); line(ctx, p, PG.rgba(C.purple, 0.6), 1.4, [2, 3]); nrTag(ctx, C, z.i, m[0] + 9, m[1] + 9); });
      ['B', 'A'].forEach(g => { if (G()[g].kind === 'table') { ctx.globalAlpha = 0.45; line(ctx, curvePts(g).map(p => [X(p[0]), Y(p[1])]), gcol(C, g), 1.2); ctx.globalAlpha = 1; } line(ctx, (g === 'A' ? hA : hB).map(p => [X(p[0]), Y(p[1])]), gcol(C, g), 2.3, gdash(g)); });
      const axes = () => { PG.text(ctx, 'both groups can reach', b.r - 4, Y(0.04), { C, size: 11, bold: true, align: 'right', color: C.green, halo: true }); PG.text(ctx, '▨', b.r - 8 - measure(ctx, C, 'both groups can reach', 11, true), Y(0.04), { C, size: 12, align: 'right', color: C.green }); PG.text(ctx, 'FPR →', b.r, b.b + 25, { C, size: 11, align: 'right', color: C.ink2 }); PG.text(ctx, '↑ TPR', b.l + 4, b.t + 8, { C, size: 11, color: C.ink2, halo: true }); };
      if (wait()) {      // the two curves are the problem; the rule is the result
        axes(); tag(ctx, C, (b.l + b.r) / 2, (b.t + b.b) / 2); c.map = { X, Y, b, marks, hA, hB };
        c.el.setAttribute('aria-label', `ROC plane, ${A.CRIT[cr].name}: not run yet. The curves of both groups and the green region that both can reach are drawn; Search looks for the rule.`); return;
      }
      ctx.save(); ctx.beginPath(); ctx.rect(b.l, b.t, b.r - b.l, b.b - b.t); ctx.clip();
      // what the criterion keeps equal, drawn as lines
      if (cr === 'eo') line(ctx, [[b.l, Y(r.a.tpr)], [b.r, Y(r.a.tpr)]], C.rose, 1.8, [3, 3]);
      if (cr === 'dp') ['A', 'B'].forEach(g => { const p = G()[g].base, s = r.a.sel; line(ctx, [[X(0), Y(s / p)], [X(1), Y((s - (1 - p)) / p)]], gcol(C, g), 1.6, [2, 3]); });
      ctx.restore();
      ['A', 'B'].forEach(g => {
        const pol = g === 'A' ? r.polA : r.polB; if (pol.length < 2) return;
        const q = pol.map(z => { const p = A.point(G()[g], z.t); return [X(p.fpr), Y(p.tpr), z.w]; }); line(ctx, pol.length === 3 ? q.concat([q[0]]) : q, gcol(C, g), 1.4, [4, 3]);
        q.forEach(z => { PG.marker(ctx, z[0], z[1], 4, g === 'A' ? 0 : 1, C.surface, gcol(C, g), 2); if (z[2] > 0.02) PG.text(ctx, pct(z[2], 0), Math.min(b.r - 14, z[0] + 8), z[1] + 12, { C, size: 11, bold: true, color: gcol(C, g), halo: true }); });
      });
      const same = Math.hypot(r.a.fpr - r.b.fpr, r.a.tpr - r.b.tpr) < 1e-6;
      ['B', 'A'].forEach(g => { const q = g === 'A' ? r.a : r.b, x = X(q.fpr), y = Y(q.tpr), on = sel && sel.kind === 'pol' && sel.g === g; PG.marker(ctx, x, y, (same && g === 'B' ? 9 : 5.5) + (on ? 1.5 : 0), g === 'A' ? 0 : 1, gcol(C, g), on ? C.ink : C.surface, on ? 2.4 : 1.5); marks.push({ g, x, y }); });
      if (cr === 'eo') PG.text(ctx, 'same TPR', b.r - 4, Y(r.a.tpr) + 10, { C, size: 11, bold: true, align: 'right', color: C.rose, halo: true });
      if (cr === 'dp') PG.text(ctx, `dotted: ${pct(r.a.sel, 0)} selected`, b.r - 4, Y(0.04) - 30, { C, size: 11, bold: true, align: 'right', color: C.ink, halo: true });
      axes(); c.map = { X, Y, b, marks, hA, hB };
      c.el.setAttribute('aria-label', `ROC plane, ${A.CRIT[cr].name}: group A at FPR ${pct(r.a.fpr)}, TPR ${pct(r.a.tpr)}; group B at FPR ${pct(r.b.fpr)}, TPR ${pct(r.b.tpr)}. The green region is what both groups can reach. Arrow keys step through A, B and the region.`);
    }
    function drawSearch() {
      const { c, ctx, w, h, C, b } = start('search', [40, 12, 26, 34]); c.map = null;
      title(ctx, C, 'Accuracy along the search', 10, 13);
      if (!okB()) { noB(ctx, C, w, h); return; }
      const cr = crit(), tr = trace(), s = sol(), free = cr === 'free', ghosts = free || run >= 0 ? [] : others().filter(z => z.q.cr === cr).map(z => Object.assign(z, { tr: traceOf(z) })), all = [].concat(...tr.map(v => (free ? v.slice(1) : v))).concat(free ? [s.a.acc, s.b.acc] : [s.acc], ...ghosts.map(z => [].concat(...z.tr))), ref = sol('free').acc;
      let lo = Math.min(...all), hi = Math.max(...all, free ? 0 : ref); const p = 0.06 * (hi - lo || 0.1); lo = Math.max(0, lo - p); hi += 1.6 * p;      // headroom: the reference label sits above its line
      const X = u => b.l + (b.r - b.l) * u, Y = v => b.b - (b.b - b.t) * (v - lo) / (hi - lo);
      const thrAx = cr === 'one' || free, nx = thrAx ? nice(dom.lo, dom.hi) : nice(0, 1), ny = nice(100 * lo, 100 * hi);
      nx.v.forEach(v => { const x = X(thrAx ? (v - dom.lo) / (dom.hi - dom.lo) : v); line(ctx, [[x, b.t], [x, b.b]], PG.rgba(C.line, 0.6), 1); tick(ctx, C, F(v, nx.d), x, b.b + 11, x > b.r - 8 ? 'right' : 'center'); });
      ny.v.filter(v => v <= 100).forEach(v => { const y = Y(v / 100); line(ctx, [[b.l, y], [b.r, y]], PG.rgba(C.line, 0.6), 1); tick(ctx, C, v.toFixed(ny.d) + '%', b.l - 4, y, 'right'); });
      line(ctx, [[b.l, b.t], [b.l, b.b], [b.r, b.b]], C.line, 1.2);
      const kk = hiddenB() || wait() ? -1 : run < 0 ? KS : Math.min(KS, run);
      if (!free && !hiddenB() && !fresh()) { line(ctx, [[b.l, Y(ref)], [b.r, Y(ref)]], C.green, 1.4, [6, 4]); PG.text(ctx, fitTxt(ctx, C, [`best threshold per group: ${pct(ref)}`, `per group: ${pct(ref)}`], b.r - b.l - 8, 11), b.r - 3, Y(ref) + (Y(ref) - b.t < 14 ? 9 : -8), { C, size: 11, align: 'right', color: C.green, halo: true }); }
      ghosts.forEach(z => { line(ctx, z.tr.map((v, k) => [X(k / KS), Y(v[0])]), C.slate, 1.6, [2, 3]); PG.marker(ctx, X(z.r.u), Y(z.r.acc), 4.5, 2, C.surface, C.slate, 1.8); nrTag(ctx, C, z.i, X(z.r.u), Y(z.r.acc) + 13); });
      const series = free ? [[1, C.blue, [], 0, s.u, s.a.acc], [2, C.purple, [7, 4], 1, s.uB, s.b.acc]] : [[0, C.rose, [], null, s.u, s.acc]];
      series.forEach(([i, col, dash, sh, ub, vb]) => {
        const P = tr.map((v, k) => [X(k / KS), Y(v[i])]);
        if (kk >= 0) line(ctx, P.slice(0, kk + 1), col, 2.6, dash);
        if (run >= 0 && kk < KS && !fresh()) { ctx.globalAlpha = 0.18; line(ctx, P.slice(kk), col, 1.6, dash); ctx.globalAlpha = 1; }
        if (kk < 0) return;
        if (run < 0) { PG.marker(ctx, X(ub), Y(vb), 6.5, sh == null ? 2 : sh, col, C.ink, 1.8); const xo = free ? X(ub === s.u && i === 1 ? s.uB : s.u) : 0;
          if (free && Math.abs(X(ub) - xo) < 96) { const lf = i === 1 ? X(ub) <= xo : X(ub) < xo; PG.text(ctx, `best ${pct(vb)}`, X(ub) + (lf ? -14 : 14), Y(vb) - 5, { C, size: 11.5, bold: true, align: lf ? 'right' : 'left', halo: true, inside: true }); }   // two peaks close together: one label on each side
          else if (ghosts.length) PG.text(ctx, `best ${pct(vb)}`, X(ub) - 15, Y(vb) + 13, { C, size: 11.5, bold: true, align: 'right', halo: true }); else PG.text(ctx, `best ${pct(vb)}`, Math.max(b.l + 34, Math.min(b.r - 34, X(ub))), (free ? Y(vb) - b.t > 22 : Y(vb) - Y(ref) > (Y(ref) - b.t < 14 ? 44 : 26)) ? Y(vb) - 16 : Y(vb) + 20, { C, size: 11.5, bold: true, align: 'center', halo: true }); }
        else { let m = 0; for (let k = 1; k <= kk; k++) if (tr[k][i] > tr[m][i]) m = k; PG.marker(ctx, X(m / KS), Y(tr[m][i]), 5, 2, C.surface, col, 2); PG.marker(ctx, X(kk / KS), Y(tr[kk][i]), 5.5, 0, col, C.ink, 1.6); }
      });
      if (hiddenB()) PG.text(ctx, 'starts after your guess', (b.l + b.r) / 2, (b.t + b.b) / 2, { C, size: 12, align: 'center', color: C.ink2 });
      tag(ctx, C, (b.l + b.r) / 2, (b.t + b.b) / 2);
      PG.text(ctx, fitTxt(ctx, C, [uName(cr)[1] + ' →', uName(cr)[0] + ' →'], b.r - b.l, 11), b.r, b.b + 25, { C, size: 11, align: 'right', color: C.ink2 });
      c.map = { X, Y, b };
      c.el.setAttribute('aria-label', hiddenB() ? 'Accuracy along the search: hidden until you guess.' : fresh() ? `Accuracy against the ${uName(cr)[1]}: ${wait() ? 'not run yet.' : 'the search is running.'}` : `Accuracy against the ${uName(cr)[1]}. The best is ${pct(s.acc)} at ${uTxt(cr, s.u)}. Left and right arrow keys walk along the search.`);
    }

    /* ---------- Part C: drawing ---------- */
    function drawMos() {
      const { c, ctx, w, h, C } = start('mos', [0, 0, 0, 0]), P = parC(), r = fullC(), show = shownC(), sel = insp.active(), gapX = 34, pw = (w - 20 - gapX) / 2, t = 44, bt = h - 42, cells = [];
      let lx = 10; const lg = (col, s, hat) => { ctx.save(); ctx.beginPath(); ctx.rect(lx, 6, 11, 11); if (hat) { ctx.clip(); hatch(ctx, lx, 6, lx + 11, 17, C.ink, 4); } else { ctx.fillStyle = PG.rgba(col, 0.55); ctx.fill(); } ctx.restore(); ctx.strokeStyle = hat ? C.ink2 : col; ctx.lineWidth = 1.3; ctx.strokeRect(lx, 6, 11, 11); PG.text(ctx, s, lx + 16, 12, { C, size: 11.5 }); lx += 28 + measure(ctx, C, s, 11.5); };
      lg(C.orange, 'would repay'); lg(C.teal, 'would not'); lg(C.ink, 'mistakes', true); if (w > 480) PG.text(ctx, 'below the thick line: approved', w - 10, 12, { C, size: 11.5, align: 'right', color: C.ink2 });
      ['A', 'B'].forEach((g, k) => {
        const x0 = 10 + k * (pw + gapX), pi = g === 'A' ? P.qa : P.qb, q = g === 'A' ? r.a : r.b, H = bt - t, xs = x0 + pw * pi, yT = bt - H * P.tp, yF = bt - H * P.fp;
        badge(ctx, C, g, x0, 32, fitTxt(ctx, C, [`Group ${g} · ${pct(pi, 0)} would repay`, `${pct(pi, 0)} would repay`], pw - 28, 12, true));
        const cell = (id, x, y, ww, hh, col, a, bad) => { const on = sel && sel.kind === 'mos' && sel.id === g + id; if (hh > 0.5) box(ctx, x, y, ww, hh, col, a, bad, on, C); cells.push({ id: g + id, g, x, y, w: ww, h: hh }); };
        if (show) { cell('fn', x0, t, xs - x0, yT - t, C.orange, 0.07, true); cell('tn', xs, t, x0 + pw - xs, yF - t, C.teal, 0.07, false); cell('tp', x0, yT, xs - x0, bt - yT, C.orange, 0.5, false); cell('fp', xs, yF, x0 + pw - xs, bt - yF, C.teal, 0.42, true); }
        else { box(ctx, x0, t, xs - x0, H, C.orange, 0.08, false, false, C); box(ctx, xs, t, x0 + pw - xs, H, C.teal, 0.08, false, false, C); }
        if (!guessing() || st.guess != null) for (let i = 0; i < nP; i++) { const z = ppl[g][i], a = z.y ? x0 : xs, bb = z.y ? xs : x0 + pw, cut = z.y ? yT : yF, lo = z.a ? cut : t, hi = z.a ? bt : cut; PG.marker(ctx, a + 3 + (bb - a - 6) * z.u, lo + 3 + Math.max(0, hi - lo - 6) * z.v, 2.1, k, z.y ? C.orange : C.teal, PG.rgba(C.ink, 0.75), 0.7); }
        if (show) {
          line(ctx, [[x0, yT], [xs, yT], [xs, yF], [x0 + pw, yF]], C.ink, 2.6);
          const lab = (id, s, x, y, ww, hh) => { if (hh < 17) return; if (hh > 34 && measure(ctx, C, `${s} ${pct(q[id], 0)}`, 12, true) > ww - 4 && ww > 24) { PG.text(ctx, s, x + ww / 2, y + hh / 2 - 8, { C, size: 12, bold: true, align: 'center', halo: true }); PG.text(ctx, pct(q[id], 0), x + ww / 2, y + hh / 2 + 8, { C, size: 12, bold: true, align: 'center', halo: true }); return; } const s2 = fitTxt(ctx, C, [s + ' ' + pct(q[id], 0), pct(q[id], 0)], ww - 4, 12, true); if (measure(ctx, C, s2, 12, true) < ww - 2) PG.text(ctx, s2, x + ww / 2, y + hh / 2, { C, size: 12, bold: true, align: 'center', halo: true }); };
          lab('tp', 'TP', x0, yT, xs - x0, bt - yT); lab('fn', 'FN', x0, t, xs - x0, yT - t); lab('fp', 'FP', xs, yF, x0 + pw - xs, bt - yF); lab('tn', 'TN', xs, t, x0 + pw - xs, yF - t);
        }
        const n = v => (100 * v).toFixed(1).replace(/\.0$/, '');
        PG.text(ctx, show ? fitTxt(ctx, C, [`Precision = ${n(q.tp)} / (${n(q.tp)} + ${n(q.fp)}) = ${pct(q.ppv)}`, `${n(q.tp)} / (${n(q.tp)} + ${n(q.fp)}) = ${pct(q.ppv)}`, `precision ${pct(q.ppv)}`], pw, 12, true) : 'Precision = ?', x0 + pw / 2, bt + 14, { C, size: 12, bold: true, align: 'center' });
        PG.text(ctx, fitTxt(ctx, C, ['orange approved out of all approved', 'orange / all approved'], pw, 11), x0 + pw / 2, bt + 30, { C, size: 11, align: 'center', color: C.ink2 });
      });
      c.map = { cells };
      c.el.setAttribute('aria-label', show ? `Areas: width is the base rate, height below the thick line is the approved share, TPR ${pct(P.tp, 0)} and FPR ${pct(P.fp, 0)} in both groups. Precision A ${pct(r.a.ppv)}, B ${pct(r.b.ppv)}. Arrow keys step through the areas.` : 'Two groups with different base rates; the decisions are hidden until you guess.');
    }
    function drawPpv() {
      const { c, ctx, C, b, X, Y } = plane('ppv', cv.ppv.wrap.clientWidth > 290 ? 'Precision depends on the base rate' : 'Precision by base rate'), P = parC(), sel = insp.active(), p = []; c.map = { X, Y, b };
      if (guessing() && !shownC()) { PG.text(ctx, 'shown after your guess', (b.l + b.r) / 2, (b.t + b.b) / 2, { C, size: 12, align: 'center', color: C.ink2 }); return; }
      line(ctx, [[X(0), Y(0)], [X(1), Y(1)]], C.ink2, 1.2, [4, 4]); PG.text(ctx, 'if TPR = FPR', X(0.42), Y(0.28), { C, size: 11, color: C.ink2, halo: true });
      for (let i = 1; i < 200; i++) { const v = A.ppv(i / 200, P.tp, P.fp); if (isFinite(v)) p.push([X(i / 200), Y(v)]); }
      others().forEach(z => {      // other error rates: their curve; the same error rates: their points on this one
        const f = v => A.ppv(v, z.q.tp, z.q.fp), newC = z.q.tp !== P.tp || z.q.fp !== P.fp, q = []; if (newC) { for (let i = 1; i < 200; i++) q.push([X(i / 200), Y(f(i / 200))]); line(ctx, q, C.slate, 1.6, [2, 3]); nrTag(ctx, C, z.i, X(0.1) + 4, Math.max(b.t + 26, Y(f(0.1)) - 9)); }
        [z.q.qa, z.q.qb].forEach((v, j) => { PG.marker(ctx, X(v), Y(f(v)), 4.5, j, C.surface, gcol(C, 'AB'[j]), 1.8); if (!newC) nrTag(ctx, C, z.i, X(v) + 11, Y(f(v)) + 10); });
      });
      if (p.length) line(ctx, p, C.rose, 2.6); else PG.text(ctx, 'nobody approved: 0/0', X(0.5), Y(0.5), { C, size: 12, align: 'center', color: C.warn, halo: true });
      [['A', P.qa], ['B', P.qb]].forEach(([g, pi], j) => { const v = A.ppv(pi, P.tp, P.fp); if (!isFinite(v)) return; line(ctx, [[X(pi), Y(0)], [X(pi), Y(v)], [X(0), Y(v)]], gcol(C, g), 1.4, [3, 3]); const on = sel && sel.kind === 'pi' && sel.id === g; PG.marker(ctx, X(pi), Y(v), on ? 7.5 : 6, j, gcol(C, g), on ? C.ink : C.surface, on ? 2.4 : 1.5); });
      if (sel && sel.kind === 'pi' && sel.id === 'at') { const v = A.ppv(sel.p, P.tp, P.fp); if (isFinite(v)) PG.marker(ctx, X(sel.p), Y(v), 4.5, 0, C.rose, C.ink, 1.6); }
      PG.text(ctx, 'base rate π →', b.r, b.b + 25, { C, size: 11, align: 'right', color: C.ink2 }); PG.text(ctx, '↑ precision', b.l + 4, b.t + 8, { C, size: 11, color: C.ink2, halo: true });
      c.el.setAttribute('aria-label', `Precision against the base rate at TPR ${pct(P.tp, 0)} and FPR ${pct(P.fp, 0)}: A ${pct(A.ppv(P.qa, P.tp, P.fp))} at base rate ${pct(P.qa, 0)}, B ${pct(A.ppv(P.qb, P.tp, P.fp))} at ${pct(P.qb, 0)}. Arrow keys move B’s base rate.`);
    }

    function pick(key, p) {
      const m = cv[key] && cv[key].map; if (!m) return null;
      const inBox = (list, kind) => { const q = list.find(z => p.x >= z.x && p.x <= z.x + z.w && p.y >= z.y && p.y <= z.y + z.h); return q ? { kind, id: q.id, g: q.g } : null; };
      const near = (list, d) => { let b = null, bd = d; list.forEach(q => { const e = Math.hypot(q.x - p.x, q.y - p.y); if (e < bd) { bd = e; b = q; } }); return b; };
      if (key === 'dens') {
        const q = inBox(m.cells, 'cell'); if (q) return q; if (p.x > m.r || p.x < m.l) return null;
        const g = rowAt(m, p.y); if (Math.abs(p.x - m.X(thr(g))) < 9) return { kind: 'thr', id: g, g };
        const s = Math.round(m.ix(p.x) * 200 / (dom.hi - dom.lo)) * (dom.hi - dom.lo) / 200; return { kind: 'x', id: g + s.toFixed(4), g, s };
      }
      if (key === 'bars') { const q = m.rows.find(z => p.y >= z.y0 && p.y < z.y1); return q && !(guessing() && st.part === 'C' && !shownC()) ? { kind: 'rate', id: q.k } : null; }
      const onCurve = d => near([].concat(...['A', 'B'].filter(g => A.usable(G()[g])).map(g => curvePts(g).map(z => ({ g, x: m.X(z[0]), y: m.Y(z[1]) })))), d);      // the curve nearest to the pointer
      if (key === 'roc') { const q = near(m.marks, 26) || onCurve(22); return q ? { kind: 'roc', id: q.g, g: q.g } : null; }
      if (key === 'plane') { const q = near(m.marks, 14) || onCurve(7); if (q) return { kind: 'pol', id: q.g, g: q.g }; const f = (p.x - m.b.l) / (m.b.r - m.b.l), t = (m.b.b - p.y) / (m.b.b - m.b.t); return f >= 0 && f <= 1 && t > f && t <= Math.min(topAt(m.hA, f), topAt(m.hB, f)) ? { kind: 'region', id: 'region' } : null; }
      if (key === 'search') { if (guessing() || fresh()) return null; const u = (p.x - m.b.l) / (m.b.r - m.b.l); return u >= -0.02 && u <= 1.02 ? { kind: 'u', id: 'u', k: Math.max(0, Math.min(KS, Math.round(u * KS))) } : null; }
      if (key === 'mos') return inBox(m.cells, 'mos');
      if (key === 'ppv') { if (guessing() && !shownC()) return null; const P = parC(), pi = (p.x - m.b.l) / (m.b.r - m.b.l); if (pi <= 0 || pi >= 1) return null; const g = Math.abs(pi - P.qa) < 0.03 ? 'A' : Math.abs(pi - P.qb) < 0.03 ? 'B' : 'at'; return { kind: 'pi', id: g, p: g === 'A' ? P.qa : g === 'B' ? P.qb : Math.round(pi * 100) / 100 }; }
      return null;
    }

    /* ---------- Inspector ---------- */
    const card = (kicker, title_, color, bodyT, tex, rows, foot) => ({ kicker, title: title_, color: C0(color), body: bodyT, tex, rows, foot });
    buildG(); if (guessing()) GG = guessG(); if (st.part === 'C') buildC();
    const insp = PG.inspector(L.insp, { explain, idle, same: (a, b) => a && b && a.kind === b.kind && a.id === b.id && (a.kind !== 'u' || a.k === b.k) && (a.kind !== 'pi' || a.p === b.p), onPin: () => drawAll() });
    function ab(r, k) { return `${pct(r.a[k])} / ${pct(r.b[k])}`; }      // hoisted: the Inspector calls idle() right away
    function idle() {
      if (!cur) return null;
      if (detOn() && okB()) return detCard();
      if (guessing() && !(st.guess != null && st.scored)) return card('Guess first', 'Make a guess', 'rose', 'Pick an answer on the left. The lab then runs, shows the numbers and explains them. Every question uses made-up groups.');
      if (st.part === 'A') {
        const r = resA();
        return card('Part A · thresholds', st.lk ? 'One rule, two groups' : 'One threshold per group', 'rose', `A model gives each ${own() ? 'row' : 'applicant'} a score. The rule ${W().Ap === 'approve' ? 'approves' : 'selects'} everyone at or above the threshold. The rule never looks at the group when the threshold is shared, and still the rates can differ, because the scores of the two groups are spread differently and their base rates differ. <b>Orange</b> marks the positives, <b>teal</b> the negatives, <b>hatched</b> areas are mistakes.`,
          ['\\mathrm{TPR} = \\frac{TP}{TP+FN},\\quad \\mathrm{FPR} = \\frac{FP}{FP+TN}', '\\mathrm{precision} = \\frac{TP}{TP+FP}'],
          [['Selection rate A / B', ab(r, 'sel')], ['TPR A / B', ab(r, 'tpr')], ['FPR A / B', ab(r, 'fpr')], ['Precision A / B', ab(r, 'ppv')], ['Accuracy A / B', ab(r, 'acc')]], 'TP: true positives. FN: false negatives. FP: false positives. TN: true negatives. Hover or click any curve, box, bar or point.');
      }
      if (st.part === 'B') return okB() ? critCard(crit()) : card('Part B · criteria', 'A rate is undefined', 'rose', 'One of the two groups has only one kind of outcome. Without positives there is no TPR, without negatives no FPR, so nothing can be made equal. Choose other groups.');
      const { a, b } = fullC(), P = parC();
      return card('Part C · why not all at once', 'Same mistakes, different precision', 'rose', 'Each square is one group. Its width is split by the base rate, and the height below the thick line is the share approved. Both groups have the same heights: the same true positive rate (TPR) and the same false positive rate (FPR). Only the widths differ, and that alone changes how much of the approved area is orange.',
        `\\mathrm{precision} = \\frac{\\pi\\,\\mathrm{TPR}}{\\pi\\,\\mathrm{TPR} + (1-\\pi)\\,\\mathrm{FPR}}`, [['Base rate A / B', `${pct(P.qa, 0)} / ${pct(P.qb, 0)}`], ['Selection rate A / B', `${pct(a.sel)} / ${pct(b.sel)}`], ['Precision A / B', `${pct(a.ppv)} / ${pct(b.ppv)}`]],
        'So equal TPR, equal FPR and equal precision cannot hold together when the base rates differ and both rates are above 0 (Chouldechova, 2017).');
    }
    const R4 = v => (isFinite(v) ? T(v, 4) : '\\text{–}');   // one digit more than the result, so the printed parts give it
    const TEX = { sel: ['\\pi\\,\\mathrm{TPR} + (1-\\pi)\\,\\mathrm{FPR}', q => `${R4(q.base)}\\cdot ${R4(q.tpr)} + ${R4(1 - q.base)}\\cdot ${R4(q.fpr)}`], tpr: ['\\frac{TP}{TP+FN}', q => `\\frac{${R4(q.tp)}}{${R4(q.tp)} + ${R4(q.fn)}}`], fpr: ['\\frac{FP}{FP+TN}', q => `\\frac{${R4(q.fp)}}{${R4(q.fp)} + ${R4(q.tn)}}`], ppv: ['\\frac{TP}{TP+FP}', q => `\\frac{${R4(q.tp)}}{${R4(q.tp)} + ${R4(q.fp)}}`] };
    function rateCard(k) {
      const r = st.part === 'C' ? fullC() : st.part === 'B' ? nowB() : resA(), w = W(), gap = Math.abs(r.a[k] - r.b[k]), cn = st.part === 'C' && nP ? [A.count(ppl.A, nP), A.count(ppl.B, nP)] : null;
      const txt = { sel: `The share of the whole group that is ${w.ap}. Demographic parity asks for this to be equal. It does not look at the true outcomes at all.`, tpr: `Of the ${w.posP}, the share that is ${w.ap}. Equal opportunity asks for this to be equal. One minus the TPR is the share of them that is wrongly turned down.`, fpr: `Of the ${w.negP}, the share that is ${w.ap} by mistake. Equalized odds asks for the FPR and the TPR to be equal.`, ppv: `Of the people ${w.ap}, the share that is right. This is what the decision maker sees afterward. It depends on the base rate, not only on the error rates.` }[k];
      const und = [['A', r.a], ['B', r.b]].filter(q => !isFinite(q[1][k])).map(q => q[0]);
      return card('Rate per group', RATE[k][0], 'rose', txt + (und.length ? ` It is undefined (–) in group ${und.join(' and ')}: the denominator is 0.` : ''),
        [`${TEX[k][0]}`, `\\text{A: } ${TEX[k][1](r.a)} = ${R3(r.a[k])}`, `\\text{B: } ${TEX[k][1](r.b)} = ${R3(r.b[k])}`], [['Gap, in percentage points', pts(gap)]].concat(cn ? [['Counted on the people drawn A / B', `${pct(cn[0][k])} / ${pct(cn[1][k])}`]] : []), 'TP, FN, FP and TN are shares of the group, so they add up to 1.' + (cn ? ' The diamonds differ from the bars because only a few people are drawn.' : ''));
    }
    function cellCard(id, r) {
      const g = id[0], k = id.slice(1), q = g === 'A' ? r.a : r.b, w = W(), C_ = st.part === 'C', pos = k === 'tp' || k === 'fn', ap = k === 'tp' || k === 'fp', rate = pos ? q.tpr : q.fpr, N = !C_ && own() ? G()[g].n : 1000;
      const nm = { tp: 'True positives (TP)', fn: 'False negatives (FN)', fp: 'False positives (FP)', tn: 'True negatives (TN)' }[k], share = pos ? q.base : 1 - q.base;
      return card(`Group ${g} · ${k === 'fn' || k === 'fp' ? 'a mistake' : 'a right decision'}`, nm, pos ? 'orange' : 'teal', `${(pos ? w.posP : w.negP)[0].toUpperCase() + (pos ? w.posP : w.negP).slice(1)} and ${ap ? w.ap : w.dn}. First the share of the group with this outcome, then the share of those who end up here.`,
        `${pos ? '\\pi' : '(1-\\pi)'}\\cdot ${ap ? (pos ? '\\mathrm{TPR}' : '\\mathrm{FPR}') : (pos ? '(1-\\mathrm{TPR})' : '(1-\\mathrm{FPR})')} = ${R3(share)}\\cdot ${R3(ap ? rate : 1 - rate)} = ${R3(q[k])}`, [[!C_ && own() ? `Rows, of ${N}` : 'People, out of 1,000', F(N * q[k], !C_ && own() ? 0 : 1)], ['Base rate π', pct(q.base)]], C_ ? 'In the picture this is an area: width times height.' : 'The numbers in the boxes are rounded to whole people.');
    }
    function thrCard(g) {
      const q = G()[g], t = thr(g), r = A.rates(q, t), rows = [['TPR', pct(r.tpr)], ['FPR', pct(r.fpr)], ['Selection rate', pct(r.sel)], ['Accuracy in this group', pct(r.acc)]];
      if (q.kind === 'table') return card(`Group ${g} · ${nameOf(g)}`, `Threshold ${tx(t)}`, g === 'A' ? 'blue' : 'purple', `The rule selects the rows with a score of at least ${tx(t)}: ${int(r.sel * q.n)} of ${q.n}. Moving the line between two neighboring scores changes nothing.`, `\\mathrm{TPR} = \\frac{${int(r.tp * q.n)}}{${q.P}} = ${R3(r.tpr)},\\quad \\mathrm{FPR} = \\frac{${int(r.fp * q.n)}}{${q.N}} = ${R3(r.fpr)}`, rows);
      const z = (m, s) => T((t - m) / s, 2);
      return card(`Group ${g}`, `Threshold ${tx(t)}`, g === 'A' ? 'blue' : 'purple', `Everyone at or right of the line is approved. The TPR is the orange area to its right as a share of all orange, the FPR the same for teal. Exactly at the line, ${pct(A.posterior(q, t))} of the applicants would repay. The group’s own accuracy is highest where this is 50%.`,
        [`\\mathrm{TPR} = 1 - \\Phi\\!\\left(\\tfrac{${T(t, 3)} - ${T(q.pos[0], 3)}}{${T(q.pos[1], 2)}}\\right) = 1 - \\Phi(${z(q.pos[0], q.pos[1])}) = ${R3(r.tpr)}`, `\\mathrm{FPR} = 1 - \\Phi\\!\\left(\\tfrac{${T(t, 3)} - ${T(q.neg[0], 3)}}{${T(q.neg[1], 2)}}\\right) = 1 - \\Phi(${z(q.neg[0], q.neg[1])}) = ${R3(r.fpr)}`], rows, 'Φ is the share of a normal curve to the left of a point. Arrow keys move the line.');
    }
    function xCard(g, s) {
      const q = G()[g], ap = s >= thr(g), w = W();
      if (q.kind === 'table') { const h = shape(g), i = Math.max(0, Math.min(h.nb - 1, Math.floor((s - h.lo) / h.bw))), a = h.cp[i], n = a + h.cn[i]; return card(`Group ${g} · ${nameOf(g)}`, `Scores from ${tx(h.lo + i * h.bw)} to ${tx(h.lo + (i + 1) * h.bw)}`, 'slate', n ? `${n} rows of this group fall here; ${a} of them are positive.` : 'No row of this group falls here.', n ? `\\frac{${a}}{${n}} = ${R3(a / n)}` : null, [['The rule', ap ? w.Ap : w.Dn]]); }
      const f1 = A.pdf(s, q.pos[0], q.pos[1]), f0 = A.pdf(s, q.neg[0], q.neg[1]), o = g === 'A' ? 'B' : 'A';
      return card(`Group ${g} · one score`, `A score of ${F(s, 3)} in group ${g}`, 'slate', `Of the applicants in this group with this score, ${pct(A.posterior(q, s))} would repay. In group ${o} the same score means ${pct(A.posterior(G()[o], s))}. When the two numbers differ, the score is not calibrated in the same way for both groups.`,
        `\\frac{\\pi f_1}{\\pi f_1 + (1-\\pi) f_0} = \\frac{${R3(q.base)}\\cdot ${R3(f1)}}{${R3(q.base)}\\cdot ${R3(f1)} + ${R3(1 - q.base)}\\cdot ${R3(f0)}} = ${R3(A.posterior(q, s))}`, [['Height of the orange curve π f₁', F(q.base * f1, 3)], ['Height of the teal curve (1 − π) f₀', F((1 - q.base) * f0, 3)], ['The rule', ap ? w.Ap : w.Dn]]);
    }
    function diff(v) { return Math.abs(v) < 5e-4 ? 'the same' : `${v > 0 ? '+' : '−'}${pts(Math.abs(v))} points`; }
    function critCard(c) {
      if (!okB()) return idle();
      const r = sol(c), one = sol('one'), fr = sol('free'), K = A.CRIT[c], no = hid(c), n3 = v => (no ? '\\text{–}' : R3(v)), body0 = {
        one: 'Everyone faces the same cut, chosen for the highest overall accuracy. The larger group and the group with more people near the cut weigh more in that choice.',
        free: 'Each group gets the cut where a person is as likely to be positive as negative. This is the most accurate pair of rules. It uses the group in the decision and equalizes nothing.',
        dp: 'The share selected, q, must be equal. Of all pairs of rules with that property, the lab takes the most accurate. When the base rates differ, equal shares force different TPRs, FPRs or both.',
        eo: 'The TPR must be equal: a person who would repay has the same chance in both groups. The FPR may still differ.',
        odds: `The TPR and the FPR must both be equal, so both groups must sit on one point of the ROC plane. The green region holds the points that both can reach. ${no ? '' : r.polA.length + r.polB.length > 2 ? `Here the best point lies below one group’s curve. That group gets there by a lottery between thresholds, and its people lose accuracy.` : 'Here plain thresholds are enough.'}` }[c];
      const eq = { one: 't_A = t_B', free: '\\max_{t_A,\\,t_B}\\ \\text{accuracy}', dp: '\\begin{gathered} q_A = q_B, \\\\ q = \\pi\\,\\mathrm{TPR} + (1-\\pi)\\,\\mathrm{FPR} \\end{gathered}', eo: '\\mathrm{TPR}_A = \\mathrm{TPR}_B', odds: '\\mathrm{TPR}_A = \\mathrm{TPR}_B,\\quad \\mathrm{FPR}_A = \\mathrm{FPR}_B' }[c];
      return card('Part B · criterion', K.name, 'rose', body0, [eq, `\\text{accuracy} = ${T(G().A.share, 2)}\\cdot ${n3(r.a.acc)} + ${T(G().B.share, 2)}\\cdot ${n3(r.b.acc)} = ${n3(r.acc)}`],
        [['Rule for A', polTxt(r.polA, 'A')], ['Rule for B', polTxt(r.polB, 'B')], ['TPR A / B', ab(r, 'tpr')], ['FPR A / B', ab(r, 'fpr')], ['Selection A / B', ab(r, 'sel')], ['Precision A / B', ab(r, 'ppv')], ['Accuracy A / B', ab(r, 'acc')], ['Against one threshold', diff(r.acc - one.acc)], ['Against the best per group', diff(r.acc - fr.acc)]].map((q, i) => (no ? [q[0], i ? '–' : c === st.cr && !wait() ? 'the search is running' : 'not run yet: press Search'] : q)), 'TPR: true positive rate. FPR: false positive rate. ROC: receiver operating characteristic, TPR against FPR over all thresholds. No criterion is “the fair one”; choosing is a value judgment.');
    }
    function polCard(g) {
      const r = nowB(), pol = g === 'A' ? r.polA : r.polB, q = g === 'A' ? r.a : r.b, mix = pol.length > 1, P = pol.map(c => A.point(G()[g], c.t)), sum = k => pol.map((c, i) => `${T(c.w, 3)}\\cdot ${R3(P[i][k])}`).join(' + ');
      return card(`Group ${g} · its rule`, mix ? 'A lottery between thresholds' : 'A plain threshold', g === 'A' ? 'blue' : 'purple', polTxt(pol, g) + (mix ? ' Imagine drawing one of the hollow points for each person, with the chances shown next to them, and using that threshold. The average rates land on the straight line (or in the triangle) between the points. Many lotteries reach the same rates; the lab shows ' + (G()[g].kind === 'norm' ? 'the one between two thresholds that decides the fewest people by lot.' : 'one of them.') : ' Its point lies on the group’s curve.'),
        mix ? [`\\mathrm{FPR} = ${sum('fpr')} = ${R3(q.fpr)}`, `\\mathrm{TPR} = ${sum('tpr')} = ${R3(q.tpr)}`] : `(\\mathrm{FPR}, \\mathrm{TPR}) = (${R3(q.fpr)},\\ ${R3(q.tpr)})`, pol.map(c => [`Chance ${pct(c.w)}`, c.t === Infinity ? 'nobody' : c.t === -Infinity ? 'everybody' : `t = ${tx(c.t)}`]).concat([['Selection rate', pct(q.sel)], ['Precision', pct(q.ppv)], ['Accuracy', pct(q.acc)]]), mix ? 'These are expected rates. In a real batch of people the lottery and the sample both add noise.' : null);
    }
    function uCard(k) {
      const c = crit(), r = A.at(c, G().A, G().B, k / KS), s = sol(), fr = c === 'free';
      return card('One step of the search', `${uName(c)[0]} ${uTxt(c, k / KS)}`, 'rose', { one: 'Use this threshold for both groups and add up the right decisions.', free: 'Each group’s accuracy at this threshold. The two curves are searched one by one, and each group keeps its own best.', dp: 'Find in each group the rule that selects exactly this share, then add up the right decisions.', eo: 'Find in each group the rule with exactly this TPR and the smallest FPR, then add up the right decisions.', odds: 'At this FPR each group has a highest TPR it can reach. Take the lower of the two, since both groups must have it.' }[c],
        fr ? `\\text{A: } ${R3(r.a.acc)},\\quad \\text{B: } ${R3(r.b.acc)}` : `${T(G().A.share, 2)}\\cdot ${R3(r.a.acc)} + ${T(G().B.share, 2)}\\cdot ${R3(r.b.acc)} = ${R3(r.acc)}`, [['Accuracy here', fr ? ab(r, 'acc') : pct(r.acc)], ['Best of the search', fr ? ab(s, 'acc') : pct(s.acc)], ['TPR A / B', ab(r, 'tpr')], ['FPR A / B', ab(r, 'fpr')]], 'Click the curve to put the picture at that step. Play goes on from there.');
    }
    function piCard(p) {
      const P = parC(), v = A.ppv(p, P.tp, P.fp), a = fullC().a, need = isFinite(a.ppv) && a.ppv > 0 && p < 1 ? p / (1 - p) * (1 - a.ppv) / a.ppv * P.tp : NaN;
      return card('Precision and base rate', `Base rate ${pct(p, 0)}: precision ${pct(v)}`, 'rose', `The curve keeps TPR = ${pct(P.tp, 0)} and FPR = ${pct(P.fp, 0)} and changes only the base rate.` + (isFinite(need) && Math.abs(p - P.qa) > 1e-9 ? ` To give this group the precision of group A at the same TPR, its FPR would have to be ${need > 1 ? 'above 100%, which is impossible' : pct(need)}.` : ''),
        [`\\frac{${R3(p)}\\cdot ${R3(P.tp)}}{${R3(p)}\\cdot ${R3(P.tp)} + ${R3(1 - p)}\\cdot ${R3(P.fp)}} = ${R3(v)}`, '\\mathrm{FPR} = \\frac{\\pi}{1-\\pi}\\cdot\\frac{1-\\mathrm{precision}}{\\mathrm{precision}}\\cdot\\mathrm{TPR}'], [['Of those denied, share that would not repay', pct(A.npv(p, P.tp, P.fp))]], 'The second formula is the first one solved for the FPR. With equal precision and equal TPR, different base rates force different FPRs.');
    }
    function explain(s) {
      if (!cur) return null;
      if (s.kind === 'box') return boxCard(s.id);
      if (guessing() && !(st.guess != null && st.scored) && (st.part === 'C' || s.kind === 'region')) return idle();      // these cards would give the answer away
      if (wait() && (s.kind === 'pol' || s.kind === 'u')) return idle();      // nor these before the search
      if (s.kind === 'rate') return rateCard(s.id);
      if (s.kind === 'cell') return st.part === 'A' ? cellCard(s.id, resA()) : idle();
      if (s.kind === 'mos') return shownC() ? cellCard(s.id, fullC()) : idle();
      if (s.kind === 'thr') return thrCard(s.g);
      if (s.kind === 'x') return xCard(s.g, s.s);
      if (s.kind === 'roc') { const q = G()[s.g], r = s.g === 'A' ? resA().a : resA().b; return card(`Group ${s.g} · ROC curve`, `At threshold ${tx(thr(s.g))}`, s.g === 'A' ? 'blue' : 'purple', 'Each threshold is one point: how many positives it catches (up) and how many negatives it lets in (right). Lower the threshold and the point moves up and right. The dotted line joins the two groups: the same threshold can be two different places. Two groups can share a point only where both curves, or lotteries on them, reach.', `(\\mathrm{FPR}, \\mathrm{TPR}) = (${R3(r.fpr)},\\ ${R3(r.tpr)})`, [['Area under the curve', F(A.auc(q), 3)], [q.kind === 'norm' ? 'Separation d' : 'Different scores', q.kind === 'norm' ? F(q.d, 2) : q.t.length - 1]], 'The area is the chance that a random positive scores higher than a random negative (ties count one half).'); }
      if (s.kind === 'crit') return critCard(s.id);
      if (!okB() && st.part === 'B') return idle();
      if (s.kind === 'pol') return polCard(s.g);
      if (s.kind === 'u') return uCard(s.k);
      if (s.kind === 'pi') return piCard(s.p);
      if (s.kind === 'region') { const o = sol('odds'), no = hid('odds'); return card('What both groups can reach', 'The feasible region', 'green', 'With thresholds and lotteries, a group can reach every point between its curve (for a table: the hull around its steps) and the diagonal. Equalized odds needs one point for both, so it must lie in the overlap. The group with the lower curve sets the limit.', `\\mathrm{TPR} \\le \\min\\bigl(\\mathrm{TPR}_A(\\mathrm{FPR}),\\ \\mathrm{TPR}_B(\\mathrm{FPR})\\bigr)`, [['Most accurate point (FPR, TPR)', no ? '–' : `(${F(o.a.fpr, 3)}, ${F(o.a.tpr, 3)})`], ['Accuracy there', no ? '–' : pct(o.acc)]], 'The corners (0, 0), nobody, and (1, 1), everybody, always belong to it (Hardt, Price and Srebro, 2016).'); }
      return idle();
    }

    /* ---------- Inside the math: block diagram with Replay ---------- */
    const ORD = { A: ['score', 'cut', 'tpr', 'fpr', 'base', 'sel', 'ppv', 'gap'], B: ['roc', 'reach', 'rule', 'best', 'polA', 'polB', 'check'], C: ['rates', 'base', 'tp', 'fp', 'ppv', 'gap'] };
    const order = () => ORD[st.part];
    function stopReplay() { clearInterval(replayT); replayT = 0; }
    function paintDiag() {
      if (!diag) return;
      if (guessing()) { paintGuess(); return; }
      if (detOn()) { paintDet(); return; }
      const ord = order(), sel = insp.pinned && insp.pinned.kind === 'box' ? 'fa' + insp.pinned.id : null, D = PG.dg({ sel, dim: new Set(st.rev >= 0 ? ord.slice(st.rev + 1) : []), prefix: 'fa' });
      const lit = id => st.rev < 0 || ord.indexOf(id) <= st.rev, wire = (x1, y1, x2, y2, to) => D.edge(x1, y1, x2, y2, lit(to)), two = (r, k) => `A ${pts(r.a[k])} · B ${pts(r.b[k])}`;
      let s = '', label = '', note = ''; const y1 = 14, y2 = 100, ym = 57, H = 160;
      if (st.part === 'A') {
        const r = resA(), mg = Math.max(...A.KEYS.map(k => (isFinite(r.gap[k]) ? r.gap[k] : 0))), t = v => F(v, dom.hi - dom.lo > 2 ? 1 : 2);
        s = wire(88, ym + 24, 100, ym + 24, 'cut') + wire(206, ym + 24, 218, y1 + 24, 'tpr') + wire(206, ym + 24, 218, y2 + 24, 'fpr') + wire(330, y1 + 24, 342, ym + 24, 'base') + wire(330, y2 + 24, 342, ym + 24, 'base') + wire(436, ym + 24, 448, y1 + 24, 'sel') + wire(436, ym + 24, 448, y2 + 24, 'ppv') + wire(562, y1 + 24, 572, ym + 24, 'gap') + wire(562, y2 + 24, 572, ym + 24, 'gap')
          + D.node('score', 2, ym, 86, 48, 'slate', 'scores', own() ? 'two groups' : `d ${F(G().A.d, 1)} | ${F(G().B.d, 1)}`) + D.node('cut', 100, ym, 106, 48, 'slate', 'score ≥ t', `A ${t(thr('A'))} B ${t(thr('B'))}`) + D.node('tpr', 218, y1, 112, 48, 'orange', 'TPR', two(r, 'tpr')) + D.node('fpr', 218, y2, 112, 48, 'teal', 'FPR', two(r, 'fpr'))
          + D.node('base', 342, ym, 94, 48, 'gold', 'base rate π', `${pct(r.a.base, 0)} | ${pct(r.b.base, 0)}`) + D.node('sel', 448, y1, 114, 48, 'green', 'selection', two(r, 'sel')) + D.node('ppv', 448, y2, 114, 48, 'purple', 'precision', two(r, 'ppv')) + D.node('gap', 572, ym, 66, 48, 'rose', 'gaps', `to ${pts(mg, 0)}`);
        label = 'From scores to the gaps between the groups'; note = 'Percentages of A and B at the current thresholds. The error rates come first; the base rate enters after them.';
      } else if (st.part === 'B') {
        if (!okB()) { diag.innerHTML = '<p class="pg-note">Both groups need both outcomes. Choose other groups in the rail of the Classic mode.</p>'; return; }
        const c = crit(), r = nowB(), sh = p => (p.length > 1 ? `lottery of ${p.length}` : p[0].t === Infinity ? 'nobody' : p[0].t === -Infinity ? 'everybody' : `t = ${tx(p[0].t)}`);
        s = wire(100, ym + 24, 112, ym + 24, 'reach') + wire(212, ym + 24, 224, ym + 24, 'rule') + wire(332, ym + 24, 344, ym + 24, 'best') + wire(442, ym + 24, 454, y1 + 24, 'polA') + wire(442, ym + 24, 454, y2 + 24, 'polB') + wire(556, y1 + 24, 566, ym + 24, 'check') + wire(556, y2 + 24, 566, ym + 24, 'check')
          + D.node('roc', 2, ym, 98, 48, 'slate', 'ROC curves', `${F(A.auc(G().A), 2)} | ${F(A.auc(G().B), 2)}`) + D.node('reach', 112, ym, 100, 48, 'green', 'reachable', 'under curves') + D.node('rule', 224, ym, 108, 48, 'gold', 'must be equal', { one: 'threshold', free: 'nothing', dp: 'selection rate', eo: 'TPR', odds: 'TPR and FPR' }[c]) + D.node('best', 344, ym, 98, 48, 'rose', 'accuracy', pct(r.acc))
          + D.node('polA', 454, y1, 102, 48, 'blue', 'rule for A', sh(r.polA)) + D.node('polB', 454, y2, 102, 48, 'purple', 'rule for B', sh(r.polB)) + D.node('check', 566, ym, 72, 48, 'slate', 'check', `cost ${pts(sol('free').acc - r.acc)}`);
        label = 'How the solver finds the rule'; note = `${A.CRIT[c].name}. Cost: accuracy points below the best threshold per group. The areas under the ROC curves are shown in the first box.`;
      } else {
        const P = parC(), r = fullC(), n = v => pts(v, 1);
        s = wire(120, y1 + 24, 154, y1 + 24, 'tp') + wire(120, y1 + 24, 154, y2 + 24, 'fp') + wire(120, y2 + 24, 154, y1 + 24, 'tp') + wire(120, y2 + 24, 154, y2 + 24, 'fp') + wire(312, y1 + 24, 340, ym + 24, 'ppv') + wire(312, y2 + 24, 340, ym + 24, 'ppv') + wire(498, ym + 24, 526, ym + 24, 'gap')
          + D.node('rates', 2, y1, 118, 48, 'slate', 'same rates', `TPR ${pct(P.tp, 0)} FPR ${pct(P.fp, 0)}`.replace(/%/g, '')) + D.node('base', 2, y2, 118, 48, 'gold', 'base rates π', `A ${pct(P.qa, 0)} · B ${pct(P.qb, 0)}`) + D.node('tp', 154, y1, 158, 48, 'orange', 'right approvals π·TPR', `A ${n(r.a.tp)} · B ${n(r.b.tp)}`) + D.node('fp', 154, y2, 158, 48, 'teal', 'wrong (1 − π)·FPR', `A ${n(r.a.fp)} · B ${n(r.b.fp)}`)
          + D.node('ppv', 340, ym, 158, 48, 'purple', 'precision', two(r, 'ppv')) + D.node('gap', 526, ym, 110, 48, 'rose', 'gap', `${pts(Math.abs(r.a.ppv - r.b.ppv))} points`);
        label = 'From equal error rates to different precision'; note = 'All numbers are percentages. The only input that differs between A and B is the base rate.';
      }
      const rv = st.rev >= 0 ? `Step ${st.rev + 1} of ${ord.length}` : 'Click a box, or Replay to go through it in order.';
      diag.innerHTML = `<div class="fa-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶&#xFE0E;</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous box">‹</button><button type="button" class="btn" data-act="next" aria-label="Next box">›</button><span>${rv}</span></div>` + D.svg(H, s, label) + `<p class="pg-note">${note}</p>`;
    }
    function onPanelBtn(e) {
      if (detOn()) { const r = e.target.closest('tr[data-k]'); if (r) { insp.toggle({ kind: 'crit', id: r.dataset.k }); refreshD(); } return; }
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
    function onBox(id) { if (!id.startsWith('fa')) return; stopReplay(); st.rev = -1; insp.toggle({ kind: 'box', id: id.slice(2) }); paintDiag(); }
    function boxCard(id) {
      if (st.part === 'A') {
        const r = resA();
        if (id === 'score') return card('Input', 'One score per person', 'slate', own() ? 'Your table: a score, a true outcome and a group for every row. The lab does not refit any model.' : 'A made-up model has already scored everyone. In group A the scores of the two kinds of people lie further apart, in standard deviations, than in group B: the model knows less about B.', null, [['Area under the ROC curve A / B', A.usable(G().A) && A.usable(G().B) ? `${F(A.auc(G().A), 3)} / ${F(A.auc(G().B), 3)}` : '–']]);
        if (id === 'cut') return card('Decide', st.lk ? 'One threshold for both groups' : 'One threshold per group', 'slate', st.lk ? 'The rule does not use the group. That is a kind of equality too, but it says nothing about the results.' : 'The rule uses the group to pick the threshold. In some settings that may be unlawful. That is a legal question the lab does not answer.', '\\hat y = 1 \\iff s \\ge t', [['Threshold A / B', `${tx(thr('A'))} / ${tx(thr('B'))}`]]);
        if (id === 'base') return card('Reweigh', 'The base rate enters', 'gold', 'The error rates are measured inside each kind of person. To count approvals, weigh the two kinds by how common they are. From here on the groups can differ even if their error rates are equal.', '\\pi = \\frac{TP + FN}{\\text{all}}', [['Base rate A / B', `${pct(r.a.base)} / ${pct(r.b.base)}`]]);
        if (id === 'gap') return card('Compare', 'Four gaps', 'rose', 'The absolute differences between the groups, in percentage points. Each criterion of Part B sets one or two of them to 0.', null, A.KEYS.map(k => [RATE[k][0], pts(r.gap[k])]).concat([['Overall accuracy', pct(r.acc)]]));
        return rateCard(id);
      }
      if (st.part === 'B') {
        if (!okB()) return idle(); const r = nowB(), c = crit();
        if (id === 'roc') return card('Input', 'Two ROC curves', 'slate', 'The scores of a group matter only through its ROC curve: all pairs of FPR and TPR that a threshold can give.', null, [['Area A / B', `${F(A.auc(G().A), 3)} / ${F(A.auc(G().B), 3)}`]]);
        if (id === 'reach') return explain({ kind: 'region' });
        if (id === 'rule') return critCard(c);
        if (id === 'best') return card('Search', 'Highest accuracy that keeps the rule', 'rose', c === 'one' ? 'Try every threshold. The accuracy of the mix of two groups can have more than one peak, so the lab scans the whole axis.' : c === 'free' ? 'Each group on its own: the best cut is where the two curves (weighted by the base rate) cross.' : 'With both groups tied together, one number is left to choose. Along it the accuracy is a concave curve: it has a single highest level, and the lab finds it from the slope (normal scores) or among the corners of the hulls (tables).', `\\text{accuracy} = \\sum_g w_g\\bigl[\\pi_g\\mathrm{TPR}_g + (1-\\pi_g)(1-\\mathrm{FPR}_g)\\bigr] = ${R3(r.acc)}`, [['Weights w: share of A / B', `${pct(G().A.share, 0)} / ${pct(G().B.share, 0)}`]]);
        if (id === 'check') return card('Check', 'What is equal now?', 'slate', 'The gaps that the criterion does not mention are free to grow.', null, A.KEYS.map(k => [RATE[k][0] + ' gap', r.gap[k] < 5e-4 ? '0 ✓' : pts(r.gap[k])]).concat([['Accuracy', pct(r.acc)]]));
        return polCard(id === 'polA' ? 'A' : 'B');
      }
      const P = parC(), r = fullC();
      if (id === 'rates') return card('Given', 'The same error rates in both groups', 'slate', 'Equalized odds holds by construction: the same TPR and the same FPR.', `\\mathrm{TPR} = ${R3(P.tp)},\\quad \\mathrm{FPR} = ${R3(P.fp)}`);
      if (id === 'base') return card('Given', 'Different base rates', 'gold', 'How common the positive outcome is in each group. Note that recorded outcomes can be biased themselves: a base rate is a fact about the data, not about the people.', null, [['πA / πB', `${pct(P.qa, 0)} / ${pct(P.qb, 0)}`]]);
      if (id === 'tp' || id === 'fp') return card('Approved', id === 'tp' ? 'Right approvals' : 'Wrong approvals', id === 'tp' ? 'orange' : 'teal', id === 'tp' ? 'The orange area below the thick line.' : 'The teal area below the thick line.', ['A', 'B'].map(g => { const p = g === 'A' ? P.qa : P.qb, q = g === 'A' ? r.a : r.b; return `\\text{${g}: } ${R3(id === 'tp' ? p : 1 - p)}\\cdot ${R3(id === 'tp' ? P.tp : P.fp)} = ${R3(q[id])}`; }));
      if (id === 'gap') return card('Result', 'The gap that cannot be tuned away', 'rose', 'In odds form it is one line. The factor TPR/FPR is the same in both groups, the factor π/(1 − π) is not. So the products differ, unless the base rates are equal, or TPR or FPR is 0.', '\\frac{\\mathrm{precision}}{1-\\mathrm{precision}} = \\frac{\\pi}{1-\\pi}\\cdot\\frac{\\mathrm{TPR}}{\\mathrm{FPR}}', [['π/(1 − π) A / B', `${F(P.qa / (1 - P.qa), 3)} / ${F(P.qb / (1 - P.qb), 3)}`], ['TPR/FPR in both', P.fp ? F(P.tp / P.fp, 3) : P.tp ? '∞' : '0/0 (–)']]);
      return rateCard('ppv');
    }

    /* ---------- Guess first ---------- */
    function guessQ() {
      const n = st.gq[st.part] % 2;
      if (st.part === 'A') return n === 0 ? { from: 0.5, to: 0.405, q: 'One threshold, 0.5, for everyone. It denies 10.6% of group A’s applicants who would repay, and 28.4% of group B’s. Now group B gets its own threshold, low enough that only 10.6% of them are denied there too. What happens to group B’s false positive rate, now 23.8%?', opts: [['down', 'It falls', 'green'], ['same', 'It stays within 5 points', 'gold'], ['up', 'It about doubles', 'rose']], ans: () => { const v = resA().b.fpr; return v < 0.188 ? 'down' : v > 0.4 ? 'up' : 'same'; }, why: () => `It rises to ${pct(resA().b.fpr)}. In group B the scores of the two kinds of people overlap more, so a cut that lets more of the good ones in lets many others in as well. Better information about group B would help both rates; a new cut only trades one for the other.` }
        : { from: 0.405, to: 0.575, q: 'Group A keeps the threshold 0.5. Group B can have 0.405 (then the true positive rates match), 0.5 (the same rule for all) or 0.575 (then the false positive rates match). Which choice makes the fewest mistakes overall?', opts: [['tpr', '0.405: equal TPR', 'orange'], ['one', '0.5: one threshold', 'gold'], ['fpr', '0.575: equal FPR', 'teal']], ans: () => [['tpr', 0.405], ['one', 0.5], ['fpr', 0.575]].map(([k, t]) => [k, A.result(GG.A, GG.B, A.cut(0.5), A.cut(t)).acc]).reduce((a, b) => (b[1] > a[1] ? b : a))[0], why: () => { const v = t => pct(A.result(GG.A, GG.B, A.cut(0.5), A.cut(t)).acc); return `Overall accuracy: ${v(0.405)}, ${v(0.5)} and ${v(0.575)}. But the most accurate choice denies ${pct(1 - resA().b.tpr)} of group B’s applicants who would repay. Accuracy alone does not see who carries the mistakes.`; } };
      if (st.part === 'B') return n === 0 ? { scen: 'sec', crit: 'odds', q: 'With the best single threshold, decisions are right for 88.7% of group A and 76.9% of group B. Now the rule must have equal TPR and equal FPR in both groups (equalized odds), and be as accurate as possible. What happens?', opts: [['b', 'B improves, A stays the same', 'green'], ['mid', 'They meet in the middle', 'gold'], ['a', 'A drops over 10 points, B hardly moves', 'rose']], ans: () => { const o = sol('one'), r = sol('odds'), da = r.a.acc - o.a.acc, d = r.b.acc - o.b.acc; return da < -0.1 && Math.abs(d) < 0.02 ? 'a' : d > 0.02 && Math.abs(da) < 0.02 ? 'b' : 'mid'; }, why: () => { const r = sol('odds'); return `Group A falls to ${pct(r.a.acc)}, group B is at ${pct(r.b.acc)}. Both groups must share one point that B’s curve can reach. Even its own best threshold gets B only to ${pct(sol('free').b.acc)}, so A is made worse, here by a lottery.`; } }
        : { scen: 'same', crit: 'dp', q: 'Two groups with exactly the same score curves; 50% of group A and 20% of group B would repay. One threshold already gives both the same TPR and FPR. Now the same share of each group must be approved (demographic parity), as accurately as possible. How far apart will the true positive rates be?', opts: [['s', 'Under 5 points', 'green'], ['m', '5 to 20 points', 'gold'], ['l', 'Over 20 points', 'rose']], ans: () => { const g = sol('dp').gap.tpr; return g < 0.05 ? 's' : g <= 0.2 ? 'm' : 'l'; }, why: () => { const r = sol('dp'); return `TPR ${pct(r.a.tpr)} in A and ${pct(r.b.tpr)} in B: ${pts(r.gap.tpr)} points apart. With unequal base rates, equal shares and equal error rates pull in different directions.`; } };
      const mk = par => ({ par, r: [A.ppv(par.qa, par.tp, par.fp), A.ppv(par.qb, par.tp, par.fp)] });
      if (n === 0) { const z = mk({ tp: 0.8, fp: 0.2, qa: 0.2, qb: 0.8 }); return Object.assign(z, { q: 'Two groups, the same error rates: 80% of those who would repay are approved, and 20% of those who would not. In group A 20% would repay, in group B 80%. How often is an approval right?', opts: [['same', '80% in both groups', 'green'], ['some', 'About 70% in A, 85% in B', 'gold'], ['far', 'About 50% in A, 94% in B', 'rose']], ans: () => (Math.abs(z.r[0] - z.r[1]) < 0.05 ? 'same' : z.r[1] - z.r[0] > 0.3 ? 'far' : 'some'), why: () => `Expected precision: ${pct(z.r[0])} in A, ${pct(z.r[1])} in B. In A most applicants would not repay, so even a 20% error among them adds up to as many approvals as the right ones. The ${CAP} people drawn per group land close to that (◆).` }); }
      const z = mk({ tp: 0.95, fp: 0.05, qa: 0.2, qb: 0.8 }), old = A.ppv(0.8, 0.8, 0.2) - A.ppv(0.2, 0.8, 0.2);
      return Object.assign(z, { q: `Base rates 20% and 80% again. With TPR 80% and FPR 20% the precision gap was ${pts(old)} points. A much better model has TPR 95% and FPR 5% in both groups. What happens to the gap?`, opts: [['gone', 'It closes (under 3 points)', 'green'], ['less', 'It shrinks to 10 to 25 points', 'gold'], ['same', 'It stays above 25 points', 'rose']], ans: () => { const g = z.r[1] - z.r[0]; return g < 0.03 ? 'gone' : g > 0.25 ? 'same' : 'less'; }, why: () => `Precision ${pct(z.r[0])} in A and ${pct(z.r[1])} in B: ${pts(z.r[1] - z.r[0])} points. A better model helps, but the gap closes completely only without false approvals.` });
    }
    const guessDone = () => (st.part === 'A' ? gstep >= 40 : st.part === 'B' ? run < 0 : nP >= CAP);
    function paintGuess() {
      if (!diag || !guessing()) return;
      const g = st.gObj || guessQ(), sc = st.score[st.part], done = st.guess != null && st.scored;
      let v = { A: 'Pick an answer. Then group B’s threshold starts to move.', B: 'Pick an answer. Then the search starts.', C: 'Pick an answer. Then applicants are drawn.' }[st.part];
      if (done) { const a = st.answer, ok = a === st.guess; v = `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b> The answer: ${esc(g.opts.find(o => o[0] === a)[1])}. ${st.why} <button type="button" class="btn" data-act2="next">Next question</button>`; }
      else if (st.guess != null) v = 'Running… If it has stopped, press Sweep, Search or Draw to go on.';
      const html = `<div class="fa-guess">${PG.guessCard({ question: esc(g.q), options: g.opts, score: sc })}<div class="fa-verdict" aria-live="polite">${v}</div></div>`;
      if (diag._h === html && diag.firstChild) return; diag._h = html; diag.innerHTML = html;
      diag.querySelectorAll('[data-guess]').forEach(btn => {
        if (st.guess != null) { btn.disabled = true; if (btn.dataset.guess === st.guess) btn.setAttribute('aria-pressed', 'true'); }
        btn.onclick = () => {
          if (st.guess != null) return;
          st.guess = btn.dataset.guess; st.gObj = g; st.scored = false; gstep = 0; run = 0; nP = 0; refresh();
          playT = setTimeout(() => ({ A: runA, B: runB, C: runC }[st.part]).play(), 50);
        };
      });
      const nx = diag.querySelector('[data-act2]'); if (nx) nx.onclick = () => { leaveQ(); insp.pin(null); open(); const b0 = diag.querySelector('[data-guess]'); if (b0) b0.focus({ preventScroll: true }); };
    }
    function guessNudge() { const v = diag && diag.querySelector('.fa-verdict'); if (v) { v.innerHTML = '<b class="no">Guess first:</b> pick an answer above, and the run starts.'; diag._h = ''; } }
    function reveal() {
      if (!guessing() || st.guess == null || st.scored || !guessDone()) return;
      st.answer = st.gObj.ans(); st.why = st.gObj.why(); st.scored = true;
      const sc = st.score[st.part]; sc[1]++; if (st.answer === st.guess) sc[0]++;
      paintGuess(); drawAll(); insp.refresh();
    }

    /* ---------- Your data ---------- */
    const csvURL = w => 'data:text/csv;charset=utf-8,' + encodeURIComponent(A.csv(w));
    const SAMPLES = HAS_DATA ? [
      { id: 'loan', name: 'Equipment loans (made up)', file: csvURL('loan'), about: '850 loans: branch (North, South, West), model score, repaid (0 or 1)', cite: 'Simulated for this lab. The branches are invented.', spec: { label: 2, x: 1, group: 0 } },
      { id: 'service', name: 'Service requests (made up)', file: csvURL('service'), about: '560 requests from two plants: an urgency score in whole numbers (many ties) and whether a repair was needed', cite: 'Simulated for this lab.', spec: { label: 2, x: 1, group: 0 } }
    ] : [];
    function useTable(meta, built, first) {
      const b = built || PGA.data.build(PGA.data.parse(meta.text), Object.assign({ maxRows: 5000, seed: 1 }, meta.spec, { kind: 'target' }));
      if (b.error) { extMsg = b.error; paintSrc(); return false; }
      let prep = A.prepare(b.raw.t, b.raw.x, b.group);
      if (prep.error && prep.swap) { const sw = A.prepare(b.raw.x, b.raw.t, b.group); if (!sw.error) { prep = sw; prep.notes.unshift(`“${b.axes[0].name}” holds the outcomes, so it was used as the outcome and “${b.axes[1].name}” as the score.`); } }
      if (prep.error) { extMsg = prep.error; if (first || !own()) { st.d = 'made'; EXT = null; } selD.set(own() ? st.d : st.sc, true); paintSrc(); return true; }
      prep.notes = (b.notes || []).concat(prep.notes); const n = prep.levels.length;
      stopAll(); if (!first) { st.ga = 0; st.gb = 1; } st.ga = Math.min(st.ga, n - 1); if (st.gb >= n || st.gb === st.ga) st.gb = st.ga ? 0 : 1;
      EXT = { meta, prep, pair: A.pair(prep, st.ga, st.gb) }; st.d = meta.sample || 'own'; newRows(first && Q.ta != null);
      return true;
    }
    // after a change of table or groups: start from the most accurate shared threshold, unless the link gives one
    function newRows(keep) {
      startOver(); sweep = -1; thrMsg = ''; if (!keep) { st.lk = true; st.ta = st.tb = st.s = NaN; }
      buildG(); if (!keep) { const t = A.solve('one', cur.A, cur.B).t; st.ta = st.tb = clampT(t); }
      insp.pin(null); syncA(); save(); refresh();
    }
    function pickLevel(key, v) { const o = key === 'ga' ? 'gb' : 'ga'; if (st[o] === v) st[o] = st[key]; st[key] = v; EXT.pair = A.pair(EXT.prep, st.ga, st.gb); newRows(false); }
    function loadSample(s, first) { PG.data.sample(s).then(text => { if (!dead) useTable({ name: s.name, text, spec: s.spec, sample: s.id, cite: s.cite }, null, first); }, () => { if (dead) return; extMsg = 'The sample could not be loaded.'; selD.set(own() ? st.d : st.sc, true); paintSrc(); }); }
    function pickData(v) {
      if (A.SCEN[v]) { setScen(v); return; }
      if (v === 'own') { const m = PG.data.recall('fairness'); if (m && m.text && useTable(m)) return; selD.set(own() ? st.d : st.sc, true); openData(); return; }
      loadSample(SAMPLES.find(s => s.id === v));
    }
    function openData(file) {
      PG.data.open({ host: body, kind: 'target', file, labels: { target: 'True outcome (0 or 1)', x: 'Model score', group: 'Group column' }, title: 'Parts A and B need three columns: the true outcome (0 or 1), the model’s score (higher = more likely 1) and the group.', samples: SAMPLES, samplesTitle: 'or start from a made-up table', maxRows: 5000, placeholder: 'score,outcome,group\n0.81,1,north\n0.35,0,south\n0.62,1,south',
        current: EXT && !file ? Object.assign({ remembered: !EXT.meta.sample && !!PG.data.recall('fairness') }, EXT.meta) : null,
        onUse: (b, meta) => {
          if (!meta.sample) { if (meta.remembered) { if (!PG.data.remember('fairness', meta)) extMsg = 'This browser would not store the table; it stays until you leave the page.'; } else PG.data.forget('fairness'); }
          const s = SAMPLES.find(x => x.id === meta.sample); if (s) meta.cite = s.cite;
          useTable(meta, b);
        } });
    }
    const offDrop = HAS_DATA ? PG.data.dropTarget(L.stage, f => { if (st.part === 'C') setPart('A'); if (guessing()) setMix('classic'); openData(f); }) : () => {};

    /* ---------- link ---------- */
    function save() {
      matchScen(); const sn = scNow();
      const d = (v, def) => (v === def ? null : v), S = A.SCEN[st.sc], m = !own(), n = (v, def) => (Math.abs(v - def) < 1e-9 ? null : +v.toFixed(4));
      api.save({ p: d(st.back || st.part, 'A'), s: detOn() && Math.abs(st.s - 0.55) > 1e-9 ? +st.s.toPrecision(6) : null, mx: d(st.mx, 'classic'), sc: d(st.sc, 'sec'), pa: m ? n(st.pa, S.A.base) : null, pb: m ? n(st.pb, S.B.base) : null, da: m ? n(st.da, S.A.d) : null, db: m ? n(st.db, S.B.d) : null, sh: m ? n(st.sh, S.B.share) : null,
        lk: st.lk ? null : 0, ta: m ? n(st.ta, 0.5) : +st.ta.toPrecision(12), tb: st.lk ? null : +st.tb.toPrecision(12), cr: d(st.cr, 'odds'), qa: d(st.qa, 0.2), qb: d(st.qb, 0.8), tp: d(st.tp, 0.8), fp: d(st.fp, 0.2), sd: d(st.sd, 1), d: m ? null : st.d, ga: m ? null : d(st.ga, 0), gb: m ? null : d(st.gb, 1), sn: st.scn, sv: sn && st.sv >= 0 ? sn.variants[st.sv].key : null });
      paintScen();
    }

    /* ---------- start ---------- */
    scBar = PG.scenarios(body, {
      list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: applyScen, leave: leaveScen, compare: () => 'Show the rates of all versions below each other', onCompare: compareAll,
      free: ['Every setting is yours. Or pick a scenario: it sets up one question about two made-up groups, with three or four versions to compare.', 'The first three move thresholds (Part A), the next five look for the best rule (Part B), the last two show why not everything can be equal (Part C).'],
      changed: 'You changed a setting. The versions above are still there: click one to go back to it.'
    });
    const wantD = st.d; st.d = 'made';
    syncA(); syncPart(); open(); if (wantD === 'made') save();
    if (wantD === 'own') { const m = PG.data.recall('fairness'); if (!(m && m.text && useTable(m, null, true))) { extMsg = 'Your own table is not part of the link and was not remembered in this browser, so the lab opened the made-up loan case.'; paintSrc(); } }
    else if (wantD !== 'made') loadSample(SAMPLES.find(s => s.id === wantD), true);
    const offR = PG.onResize(L.stage, () => drawAll()), offT = PG.onTheme(() => { drawAll(); insp.refresh(); });

    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Scenarios.</b> The bar at the top holds ten ready-made questions, each with three or four versions. Click a version to load its settings, or <i>Compare all</i> to see the rates of every version on one board. In the plots, the hollow marks with a number belong to the other versions. <i>Tutorial</i> opens the lesson about it. In Free play every setting is yours.</li>
<li><b>Part A, thresholds.</b> Drag the threshold line. Both groups face the same threshold until you choose <i>One per group</i>. The boxes on the right are the confusion matrices, the bars compare the rates, the receiver operating characteristic (ROC) curves show every threshold at once. <i>Sweep</i> moves the threshold from high to low and draws both curves.</li>
<li><b>Part B, criteria.</b> Choose what must be equal, or click a row of the table, then press <i>Search</i>. It walks through the candidates and stops at the most accurate rule that keeps it equal. The row of the table is filled in when the search ends. The green region of the ROC plane is what both groups can reach.</li>
<li><b>Part C, why not all at once.</b> Both groups have the same error rates. Slide the base rates and watch the precision. <i>Draw</i> adds made-up people one by one.</li>
<li><b>Before and after a search.</b> Part B opens before its search. Another source, another part and <i>Reset</i> start again from nothing. After a search, a slider shows its new result at once.</li>
<li><b>Detective.</b> One person has a score. The table shows what each rule of Part B decides if that person is in group A, and if they are in group B. Drag the score, or press <i>Walk</i>.</li>
${HAS_DATA ? '<li><b>Your data (Parts A and B).</b> A comma-separated values (CSV) table with an outcome (0 or 1), a score and a group column. It is read in your browser and never uploaded.</li>' : ''}</ul>
<h2>Things to try</h2>
<ul><li>Scenario “A small group”: press <i>Compare all</i>. The overall accuracy rises from 83% to 89% while B’s falls from 83% to 76%. An average can look better and better for a group that is treated worse.</li>
<li>Part A: at the shared threshold 0.5, press <i>Equal TPR</i>. The false positive rate of group B jumps from 23.8% to 48.6%. Then press <i>Equal FPR</i>: overall accuracy rises to 83.7%, and 48.6% of group B’s applicants who would repay are denied.</li>
<li>Part A: slide the separation d of group B up to 2.5, the value of group A. At 0.5 the gaps in the true and false positive rates shrink to about 1 point. Better information does what no threshold could.</li>
<li>Part B: click each row of the table, press <i>Search</i> and compare the rows. The best threshold per group is the most accurate rule and has the largest gap in the true positive rate, about 40 points. Equalized odds costs 8 to 9 points of accuracy, and group A’s accuracy pays for it.</li>
<li>Part B: choose the source with the same score curves and search each row again. One threshold now satisfies equalized odds and equal opportunity for free. Demographic parity does not come free: the true positive rates end up about 30 points apart.</li>
<li>Part B: choose the source with the same base rate and search <i>Best threshold per group</i>. This rule already gives demographic parity, and still the true positive rates are 15 points apart.</li>
<li>Detective: keep the score at 0.55. One threshold approves the person in either group. The best threshold per group approves them only in A, and equal opportunity only in B. Move the score to 0.4: only equalized odds still looks at the group.</li>
<li>Part C: press <i>Better model</i>. The precision gap falls from 44 to 16 points. Press <i>No false approvals</i>: it is 0.</li></ul>
<h2>What is simplified</h2>
<p>All groups are invented and have no link to real people. The made-up scores follow normal curves, and their rates are exact expected values, not counts. In a table the rates are counted on the same rows that choose the rule, so the best rule looks a little better than it will be on new people. A lottery gives expected rates; a real batch would scatter around them.</p>
<p>The lab takes the recorded outcomes as the truth. They may not be: labels can carry the bias of past decisions, and people who were never given a loan have no outcome at all. No rate on this page can show that.</p>
<p>Two properties are easy to mix up. Equal <i>precision</i> compares everyone above a threshold. <i>Calibration within groups</i> asks that each score means the same in every group: of the people with a score of 0.7, 70% are positive. A score can be calibrated in both groups and still give different precision at one threshold, because one group has more people far above it. Kleinberg, Mullainathan and Raghavan study calibration together with balanced average scores; Chouldechova studies precision together with the two error rates.</p>
<p>Using a person’s group to pick a threshold may be unlawful in some settings. That is a legal question the lab does not answer. Which criterion fits a decision is a value judgment, and the lab does not make it for you.</p>
<h2>References</h2>
<ul><li>M. Hardt, E. Price and N. Srebro, Equality of opportunity in supervised learning, Advances in Neural Information Processing Systems, 2016.</li><li>A. Chouldechova, Fair prediction with disparate impact: a study of bias in recidivism prediction instruments, Big Data, 2017.</li><li>J. Kleinberg, S. Mullainathan and M. Raghavan, Inherent trade-offs in the fair determination of risk scores, 2016.</li><li>S. Barocas, M. Hardt and A. Narayanan, Fairness and Machine Learning: Limitations and Opportunities, MIT Press, 2023.</li></ul>`);

    return { destroy() { dead = true; body.classList.remove('fa-lab'); stopAll(); offR(); offT(); offDrop(); offs.forEach(f => f()); insp.destroy(); modeBar.destroy(); } };
  });
})();
