/* Playgrounds · Federated learning lab (#play-federated).
   Part A, Train together: eight clients with their own points in the plane train one small network. Two runs (A and B) with
     FedAvg, FedProx, SCAFFOLD or server momentum; class split by a Dirichlet draw, clients per round, local steps, traffic.
   Part B, Client drift: four clients fit one line (two weights), so the weight plane is exact: local paths, corrections,
     and the point where each method settles for every number of local steps.
   Part C, Hide or check: six clients send updates. A: pairwise masks, the server sees only the sum. B: the server sees every
     update and takes a median or trimmed mean. Cheating clients and a client that goes silent.
   Modes (link parameter mx): Classic; Inside the math (block diagram with Replay); Showdown (every method on the same clients
     at once: four in Part A, three in Part B, three server rules in Part C); Guess first.
   Scenarios (link parameters sn, sv): a bar with nine ready-made cases. In Classic, a scenario shows all its versions together
     (cast()): one map, one curve and one bar per version, in the version's color. Runs A and B are the pair of Free play.
   Every part opens at round 0 and waits for Train. The math is federated-algo.js. */
(function () {
  'use strict';
  const A = window.PGA.federated, esc = PG.esc, F = PG.fmt, T = PG.tex.n;
  const MIXES = [
    ['classic', 'Classic', ''],
    ['pipe', 'Inside the math', 'A block diagram of the computation with the current numbers. Replay builds it one box at a time; click a box for its math.'],
    ['showdown', 'Showdown', 'Every method at once, on the same clients and from the same start. Classic compares only two at a time.'],
    ['guess', 'Guess first', 'Make a guess, then the lab runs and shows whether you were right.']
  ];
  const RA = A.ROUNDS, RB = 40, RC = A.C.rounds, STEPS_A = [1, 2, 5, 10, 20], MUS_A = [0.01, 0.1, 0.3, 1], MUS_B = [0.1, 0.3, 1, 3], BETA = 0.7;
  const CLS = ['teal', 'orange', 'gold'], CLC = ['orange', 'teal', 'gold', 'green'], R0 = A.C.R;
  const C0 = n => `var(--p-${n})`, int = v => Math.round(v).toLocaleString('en-US'), pct = (v, d) => (100 * v).toFixed(d == null ? 0 : d) + '%';
  const pl = (n, s) => `${n} ${s}${n === 1 ? '' : 's'}`, six = v => { const s = String(v).padStart(6, '0'); return s.slice(0, 3) + ' ' + s.slice(3); };
  const z3 = v => (Math.abs(v) < 5e-4 ? '0.000' : F(v, 3)), small = v => (v < 1e-5 ? 'under 10⁻⁵' : v < 0.01 ? v.toFixed(5) : F(v, 3)), D11 = [7, 4];
  const NAME = A.ALGS, FULL = { avg: 'federated averaging', prox: 'averaging with a pull to the shared model', scaf: 'averaging with corrected local steps', mom: 'averaging with momentum on the server' };

  if (!document.getElementById('federated-style')) {
    const s = document.createElement('style'); s.id = 'federated-style';
    s.textContent = '.pg-stage.fd-stage{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1.15fr) minmax(0,1fr)}'
      + '.pg-stage.fd-stage.fd-a{grid-template-rows:minmax(0,.74fr) minmax(0,1fr)}'
      + '.pg-stage.fd-mix{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:auto;align-content:start}'
      + '.pg-stage.fd-mix>.pg-cv{height:20em}.pg-stage.fd-mix.fd-a>.pg-cv:nth-child(-n+2){height:17em}.pg-stage.fd-mix>.pg-dpanel{grid-column:1/-1}.pg-stage.fd-mix>.pg-dpanel{order:-1}'
      + '.pg-stage.fd-stage.fd-a.fd-sc{grid-template-rows:minmax(0,1.1fr) minmax(0,1.35fr) minmax(0,.72fr)}.fd-sc.fd-a>.pg-cv:nth-child(-n+2){grid-column:1/-1}.fd-sc.fd-a>.pg-cv:nth-child(2){order:5}'
      + '@media (min-width:761px){.pg-lab.pg-grow.pg-stick .pg-stage.fd-stage.fd-a.fd-sc{position:relative;top:auto;height:calc(var(--pg-h) + 11em)}}.fd-lab .pg-insp{min-width:0}'
      + '.fd-sw{position:absolute;right:.4em;top:.3em;margin:0}.fd-sw .pg-seg{margin:0;flex-wrap:nowrap}.fd-sw .pg-seg button{font-size:.78em;padding:.28em .55em}'
      + '.fd-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em;font-size:.92em;color:var(--ink-2)}'
      + '.pg-note.fd-n2{min-height:2.9em}.pg-note.fd-n3{min-height:4.4em}.pg-note.fd-n4{min-height:5.8em}.fd-lab .pg-runinfo{flex-basis:100%;min-height:1.5em}'
      + '.fd-guess{min-height:19em}.fd-guess .pg-guess{padding:.4em}.fd-verdict{text-align:center;margin:.3em 0 0;min-height:4.4em}'
      + '.fd-guess .btn:disabled{opacity:.5;cursor:default}.fd-guess .btn[aria-pressed=true]{opacity:1;background:color-mix(in srgb,var(--c) 18%,var(--surface));font-weight:700}'
      + '.fd-verdict b.ok{color:var(--good)}.fd-verdict b.no{color:var(--warn)}'
      + '.pg-stage.fd-mix.fd-sd>.pg-cv:nth-child(-n+2){height:21em}.pg-stage.fd-mix.fd-sd.fd-one>.pg-cv{grid-column:1/-1}'
      + '.fd-t{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}.fd-t th,.fd-t td{padding:.34em .45em;text-align:right;border-bottom:1px solid var(--line);vertical-align:middle}.fd-t thead th{font-size:.86em;font-weight:600;color:var(--ink-2);line-height:1.25;vertical-align:bottom}.fd-t th:first-child{text-align:left}'
      + '.fd-t td.best{font-weight:700;background:color-mix(in srgb,var(--good) 14%,transparent)}.fd-m{font:inherit;font-weight:700;color:var(--ink);background:none;border:0;padding:.15em .1em;cursor:pointer;display:inline-flex;align-items:center;gap:.45em;text-align:left}.fd-m svg{width:1em;height:1em;flex:none}.fd-m:hover,.fd-m[aria-pressed=true]{text-decoration:underline;text-underline-offset:.2em}'
      + '.fd-say{min-height:4.3em;margin:.55em 0 0}.fd-say:has(.btn){min-height:4.9em}.fd-say .btn+.pg-note{margin-top:.45em}'
      + '@media (max-width:760px){.fd-t th,.fd-t td{padding:.34em .25em}.fd-t .hs{display:none}.fd-say,.fd-say:has(.btn){min-height:8.4em}.pg-stage.fd-mix.fd-sd.fd-sd>.pg-cv:nth-child(-n+2){height:92vw}.fd-bar>span{flex-basis:100%}.pg-stage.fd-stage,.pg-stage.fd-stage.fd-a,.pg-stage.fd-mix{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}.pg-stage.fd-stage>.pg-cv,.pg-stage.fd-mix>.pg-cv{min-height:0;height:84vw}.pg-stage.fd-a.fd-a>.pg-cv:nth-child(-n+2){height:62vw}.pg-stage.fd-stage.fd-a.fd-sc{grid-template-rows:auto}.pg-stage.fd-stage.fd-a.fd-sc>.pg-cv:nth-child(1){height:112vw}'
      + '.pg-stage.fd-mix>.pg-dpanel{min-height:19.5em}.fd-guess{min-height:27em}.fd-verdict{min-height:9em}}';
    document.head.appendChild(s);
  }

  PG.register('federated', function (body, api) {
    const Q = api.params;
    const num = (v, lo, hi, d) => { const x = +v; return v != null && v !== '' && isFinite(x) ? Math.max(lo, Math.min(hi, x)) : d; };
    const whole = (v, lo, hi, d) => Math.round(num(v, lo, hi, d)), one = (v, list, d) => (list.includes(v) ? v : d);
    const near = (v, list, d) => { const x = num(v, -1e9, 1e9, d); return list.reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a)); };
    const st = {
      part: one(Q.p, ['A', 'B', 'C'], 'A'), mx: MIXES.some(m => m[0] === Q.mx) ? Q.mx : 'classic',
      task: one(Q.t, Object.keys(A.TASKS), 'rings'), al: near(Q.al, A.ALPHAS, 0.1), sz: Q.sz === 'uneven' ? 'uneven' : 'equal', sd: whole(Q.sd, 1, 999, 1), x: Q.x === 'kb' ? 'kb' : 'rd', sh: Q.sh === 'A' ? 'A' : 'B', cl: whole(Q.cl, 0, 7, 0),
      a: { A: { alg: one(Q.aa, ['avg', 'prox', 'scaf', 'mom'], 'avg'), steps: near(Q.ea, STEPS_A, 20), m: whole(Q.ma, 1, 8, 8), mu: near(Q.ua, MUS_A, 0.1) }, B: { alg: one(Q.ab, ['avg', 'prox', 'scaf', 'mom'], 'scaf'), steps: near(Q.eb, STEPS_A, 20), m: whole(Q.mb, 1, 8, 8), mu: near(Q.ub, MUS_A, 0.1) } },
      h: Math.round(num(Q.h, 0, 1, 1) * 10) / 10, lr: near(Q.lr, [0.1, 0.3], 0.3), bs: Q.bs === 'B' ? 'B' : 'A',
      b: { A: { alg: one(Q.ba, ['avg', 'prox', 'scaf'], 'avg'), steps: near(Q.sa, A.STEPS, 20), mu: near(Q.va, MUS_B, 1) }, B: { alg: one(Q.bb, ['avg', 'prox', 'scaf'], 'scaf'), steps: near(Q.sb, A.STEPS, 20), mu: near(Q.vb, MUS_B, 1) } },
      bad: whole(Q.bad, 0, 3, 1), kd: one(Q.kd, Object.keys(A.ATTACKS), 'push'), hc: near(Q.hc, A.HS, 0.1), dr: one(Q.dr, ['no', 'lost', 'rec'], 'no'), ru: one(Q.ru, ['median', 'trim', 'mean'], 'median'), cut: whole(Q.cut, 1, 2, 1), sc: whole(Q.sc, 1, 999, 1), cu: whole(Q.cu, 0, 5, 1),
      s: { steps: near(Q.es, STEPS_A, 20), m: whole(Q.ms, 1, 8, 8), mu: near(Q.us, MUS_A, 0.1) }, sb: { steps: near(Q.ss, A.STEPS, 20), mu: near(Q.vs, MUS_B, 1) },   // Showdown: one setting for every method
      scn: null, sv: -1, seen: {},                                     // the scenario, its version (-1: changed by hand), the versions shown so far
      rev: -1, guess: null, gObj: null, scored: false, score: { A: [0, 0], B: [0, 0], C: [0, 0] }, gq: { A: 0, B: 0, C: 0 }
    };
    { const s0 = A.scenario(Q.sn); if (s0 && s0.part === st.part) { st.scn = s0.key; st.sv = s0.variants.findIndex(v => v.key === Q.sv); st.sh = 'A'; st.bs = 'A'; } }
    let dead = false, playT = 0, replayT = 0, scBar = null, cmpT = 0;
    // Classic opens before the run (instructor, Dec 2026): round 0, no results until Train or Step. New clients, another method, part or
    // scenario and Reset go back to that. seen: a run has reached its last round, and from then on a setting shows its finished run at once
    let seen = !!api.finished;
    const fresh = () => st.mx === 'classic' && !seen, nowR = () => ({ A: rA, B: rB, C: rC }[st.part]), wait = () => fresh() && !nowR();
    const startOver = () => { seen = !!api.finished; if (!seen) st.seen = {}; };
    const ctl = {}, SETS = {};                                          // controls and how to write a setting, by link parameter
    const curS = () => (st.scn ? A.scenario(st.scn) : null), solo = () => !!st.scn && st.mx === 'classic';
    let D = null, ref = null, run = null, rA = RA;                      // Part A: clients, references (pooled, alone), the two runs, round shown
    let P = null, bun = null, rB = RB, planeC = null;                   // Part B: problem, the two runs, round shown, cached loss grid
    let cl = null, cun = null, rC = RC;                                 // Part C: clients, the two runs, round shown
    const done = {};                                                    // finished runs of Part A by settings, so that going back is instant

    /* ---------- layout and rail ---------- */
    const L = PG.layout(body), grow = PG.grow(body, { stick: st.mx === 'classic' }), modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    body.classList.add('fd-lab');
    const gPart = PG.ui.group(L.rail, 'Part', { lead: true });
    const segPart = PG.ui.seg(gPart, { label: '', value: st.part, options: [['A', 'A · Train together', 'Eight clients, one network'], ['B', 'B · Client drift', 'Four clients, two weights'], ['C', 'C · Hide or check', 'Secure sums against cheating clients']], onChange: v => setPart(v) });
    const partNote = PG.ui.note(gPart, '', 'fd-n2');
    const guard = f => () => { if (st.mx === 'guess' && st.guess == null) { guessNudge(); return false; } return f(); };
    const vis = () => !!L.stage.offsetParent, sl = (g, label, list, val, on, fmt) => PG.ui.slider(g, { label, min: 0, max: list.length - 1, value: val, map: i => list[i], unmap: v => list.indexOf(v), fmt: fmt || String, onChange: on });
    const runner = (g, max, get, set, refresh, speeds) => PG.runner(g, { playLabel: 'Train', speeds, speed: 1,
      step: guard(() => { if (get() >= max) set(0); set(get() + 1); return get() < max; }), reset: () => { seen = false; st.seen = {}; set(0); }, toEnd: guard(() => set(max)),
      draw: () => { if (st.mx === 'classic' && get() >= max) seen = true; refresh(); if (st.mx === 'guess' && get() >= max) reveal(); }, visible: vis });
    const ALG = { avg: 'FedAvg', prox: 'FedProx', scaf: 'SCAFFOLD', mom: 'FedAvgM' };
    // the settings of one run; μ is shown only for FedProx (its place is kept, so that nothing jumps)
    const runGrp = (ab, color, o, algs, steps, mus, on, clients) => {
      const L4 = (clients ? 'aa ea ma ua' : 'ba sa - va').split(' ').map(q => (ab === 'A' ? q : q === 'sa' ? 'sb' : q[0] === 'b' ? 'bb' : q[0] + 'b'));
      const g = PG.ui.group(L.rail, 'Run ' + ab, { ab, color });
      ctl[L4[0]] = PG.ui.select(g, { label: 'Method', value: o.alg, options: algs.map(k => [k, ALG[k] + ' · ' + FULL[k]]), onChange: v => { o.alg = v; sync(); on(true); } });
      ctl[L4[1]] = sl(g, 'Local steps per round', steps, o.steps, v => { o.steps = v; on(); });
      if (clients) ctl[L4[2]] = PG.ui.slider(g, { label: 'Clients in each round', min: 1, max: 8, value: o.m, fmt: v => v + ' of 8', onChange: v => { o.m = v; on(); } });
      const mu = sl(g, 'FedProx pull μ', mus, o.mu, v => { o.mu = v; on(); }), sync = () => { mu.el.style.visibility = o.alg === 'prox' ? '' : 'hidden'; }; sync(); ctl[L4[3]] = mu;
      [['alg', 0], ['steps', 1], ['m', 2], ['mu', 3]].forEach(([k, i]) => { SETS[L4[i]] = v => { o[k] = v; ctl[L4[i]].set(v, true); sync(); }; });
      return [g, PG.ui.note(g, '', 'fd-n2')];
    };

    /* Part A */
    const gRunA = PG.ui.group(L.rail, 'Run · train in rounds', { run: true });
    const runA = runner(gRunA, RA, () => rA, v => { rA = v; }, () => refreshA(), [['Slow', 0.03], ['Normal', 0.15], ['Fast', 0.6]]);
    const metA = PG.ui.metrics(gRunA, ['Accuracy A', 'Accuracy B', 'Pooled data', 'Each alone']), metA1 = PG.ui.metrics(gRunA, ['Accuracy', 'kB sent', 'Pooled data', 'Each alone']);
    const gSplit = PG.ui.group(L.rail, 'Who has which data');
    ctl.t = PG.ui.select(gSplit, { label: 'Points', value: st.task, options: Object.entries(A.TASKS), onChange: v => { st.task = v; changedA(true); } });
    ctl.al = sl(gSplit, 'Class mix α (small: uneven)', A.ALPHAS, st.al, v => { st.al = v; changedA(true); });
    ctl.sz = PG.ui.seg(gSplit, { label: 'Points per client', value: st.sz, options: [['equal', 'equal'], ['uneven', 'uneven', '160 down to 10']], onChange: v => { st.sz = v; changedA(true); } });
    PG.ui.buttons(gSplit, [{ label: 'New clients', title: 'Draw other class mixes, other points and another starting network', onClick: () => { st.sd = st.sd % 999 + 1; changedA(true); } }]);
    const noteS = PG.ui.note(gSplit, '', 'fd-n2');
    const [gAA, noteAA] = runGrp('A', 'blue', st.a.A, ['avg', 'prox', 'scaf', 'mom'], STEPS_A, MUS_A, neu => changedA(neu), true), [gAB, noteAB] = runGrp('B', 'purple', st.a.B, ['avg', 'prox', 'scaf', 'mom'], STEPS_A, MUS_A, neu => changedA(neu), true);
    const gShA = PG.ui.group(L.rail, 'Show the clients of');
    ctl.sh = PG.ui.seg(gShA, { label: '', value: st.sh, options: [['A', 'Run A'], ['B', 'Run B']], onChange: v => { st.sh = v; save(); refreshA(); } });

    /* Part B */
    const gRunB = PG.ui.group(L.rail, 'Run · train in rounds', { run: true });
    const runB = runner(gRunB, RB, () => rB, v => { rB = v; }, () => refreshB(), [['Slow', 0.02], ['Normal', 0.1], ['Fast', 0.4]]);
    const metB = PG.ui.metrics(gRunB, ['Loss above best A', 'Loss above best B']), metB1 = PG.ui.metrics(gRunB, ['Loss above best', 'Client drift']);
    const gH = PG.ui.group(L.rail, 'Clients');
    ctl.h = PG.ui.slider(gH, { label: 'How different h', min: 0, max: 1, step: 0.1, value: st.h, fmt: v => v.toFixed(1), onChange: v => { st.h = v; changedB(true); } });
    ctl.lr = PG.ui.seg(gH, { label: 'Learning rate η', value: String(st.lr), options: [['0.1', '0.1'], ['0.3', '0.3']], onChange: v => { st.lr = +v; changedB(); } });
    PG.ui.note(gH, 'At h = 0 all clients measure the same line at the same places.', 'fd-n2');
    const [gBA, noteBA] = runGrp('A', 'blue', st.b.A, ['avg', 'prox', 'scaf'], A.STEPS, MUS_B, neu => changedB(neu)), [gBB, noteBB] = runGrp('B', 'purple', st.b.B, ['avg', 'prox', 'scaf'], A.STEPS, MUS_B, neu => changedB(neu));
    const gShB = PG.ui.group(L.rail, 'Show the local paths of');
    ctl.bs = PG.ui.seg(gShB, { label: '', value: st.bs, options: [['A', 'Run A'], ['B', 'Run B']], onChange: v => { st.bs = v; save(); refreshB(); } });

    /* Part C */
    const gRunC = PG.ui.group(L.rail, 'Run · train in rounds', { run: true });
    const runC = runner(gRunC, RC, () => rC, v => { rC = v; }, () => refreshC(), [['Slow', 0.02], ['Normal', 0.1], ['Fast', 0.4]]);
    const metC = PG.ui.metrics(gRunC, ['Distance A', 'Distance B']);
    PG.ui.note(gRunC, 'Distance to the best line for the honest clients.');
    const gBad = PG.ui.group(L.rail, 'The six clients');
    ctl.bad = PG.ui.slider(gBad, { label: 'Clients that cheat', min: 0, max: 3, value: st.bad, onChange: v => { st.bad = v; changedC(); } });
    ctl.kd = PG.ui.seg(gBad, { label: 'They send', value: st.kd, options: Object.entries(A.ATTACKS), onChange: v => { st.kd = v; changedC(); } });
    ctl.hc = sl(gBad, 'How different honest clients are', A.HS, st.hc, v => { st.hc = v; changedC(true); }, v => v.toFixed(1));
    PG.ui.buttons(gBad, [{ label: 'New clients', title: 'Draw other clients and other masks', onClick: () => { st.sc = st.sc % 999 + 1; changedC(true); } }]);
    const gCA = PG.ui.group(L.rail, 'Secure sum', { ab: 'A', color: 'blue' });
    ctl.dr = PG.ui.seg(gCA, { label: 'Client 1', value: st.dr, options: [['no', 'answers'], ['lost', 'goes silent', 'It drops out after the masks were agreed'], ['rec', 'silent, repaired', 'The others help to remove its masks']], onChange: v => { st.dr = v; changedC(); } });
    const noteCA = PG.ui.note(gCA, '', 'fd-n3');
    const gCB = PG.ui.group(L.rail, 'Robust average, no masks', { ab: 'B', color: 'purple' });
    ctl.ru = PG.ui.seg(gCB, { label: 'Rule', value: st.ru, options: [['median', 'Median'], ['trim', 'Trimmed mean'], ['mean', 'Mean']], onChange: v => { st.ru = v; syncCut(); changedC(true); } });
    const cutS = PG.ui.slider(gCB, { label: 'Cut on each side', min: 1, max: 2, value: st.cut, onChange: v => { st.cut = v; changedC(); } }), syncCut = () => { cutS.el.style.visibility = st.ru === 'trim' ? '' : 'hidden'; }; syncCut(); ctl.cut = cutS;
    [['t', 'task'], ['al', 'al'], ['sz', 'sz'], ['sh', 'sh'], ['h', 'h'], ['lr', 'lr'], ['bs', 'bs'], ['bad', 'bad'], ['kd', 'kd'], ['hc', 'hc'], ['dr', 'dr'], ['ru', 'ru'], ['cut', 'cut']].forEach(([q, k]) => { SETS[q] = v => { st[k] = v; ctl[q].set(k === 'lr' ? String(v) : v, true); if (k === 'ru') syncCut(); }; });
    const noteCB = PG.ui.note(gCB, '', 'fd-n4');

    /* Showdown: the settings that every method shares */
    const gSA = PG.ui.group(L.rail, 'The same for every method'); sl(gSA, 'Local steps per round', STEPS_A, st.s.steps, v => { st.s.steps = v; changedA(); });
    PG.ui.slider(gSA, { label: 'Clients in each round', min: 1, max: 8, value: st.s.m, fmt: v => v + ' of 8', onChange: v => { st.s.m = v; changedA(); } }); sl(gSA, 'FedProx pull μ', MUS_A, st.s.mu, v => { st.s.mu = v; changedA(); });
    const gSB = PG.ui.group(L.rail, 'The same for every method'); sl(gSB, 'Local steps per round', A.STEPS, st.sb.steps, v => { st.sb.steps = v; changedB(); }); sl(gSB, 'FedProx pull μ', MUS_B, st.sb.mu, v => { st.sb.mu = v; changedB(); });

    const groups = { A: [gRunA, gSplit, gAA, gAB, gShA, gSA], B: [gRunB, gH, gBA, gBB, gShB, gSB], C: [gRunC, gBad, gCA, gCB] }, runs = { A: runA, B: runB, C: runC };
    const ONLY_SD = [gSA, gSB], NOT_SD = [gAA, gAB, gShA, gBA, gBB, gShB, gCA, gCB], sdOn = () => st.mx === 'showdown';
    let sdReady = false;                                                // the Showdown's functions are defined after the Inspector is made

    /* ---------- the numbers ---------- */
    const dataKey = q => (q ? [q.t, q.al, q.sz, st.sd] : [st.task, st.al, st.sz, st.sd]).join();
    const drawn = k => done[k] || (done[k] = { D: (([t, al, sz, sd]) => A.makeA({ task: t, alpha: +al, sizes: sz, seed: +sd }))(k.split(',')) });
    const dataA = () => { const d = drawn(dataKey()); if (!d.pool) { d.pool = A.pooledA(d.D); d.alone = A.runA(d.D, { alg: 'alone', steps: 20, m: 8, rounds: RA }); } return d; };
    const oneA = (o, dk) => { const key = dk || dataKey(), k = [key, o.alg, o.steps, o.m, o.alg === 'prox' ? o.mu : 0].join('|'); return done[k] || (done[k] = A.runA(drawn(key).D, { alg: o.alg, steps: o.steps, m: o.m, mu: o.mu, beta: BETA, rounds: RA })); };
    function buildA() { const d = dataA(); D = d.D; ref = { pool: d.pool, alone: d.alone }; run = { A: oneA(st.a.A), B: oneA(st.a.B) }; }
    const perClass = h => h.cls || (h.cls = [0, 1, 2].map(c => { let n = 0, k = 0; D.test.y.forEach((y, i) => { if (y === c) { n++; if (A.netClass(h.w, D.test.X[i]) === c) k++; } }); return k / n; }));
    const oB = ab => Object.assign({ lr: st.lr, rounds: RB }, st.b[ab]);
    function buildB() {
      P = A.makeB(st.h); planeC = null; bun = {};
      ['A', 'B'].forEach(ab => { bun[ab] = oneB(P, oB(ab)); });
    }
    function oneB(P0, o) { const r = A.runB(P0, o); r.fix = A.fixedB(P0, o); r.fixGap = Math.max(0, A.quad(P0.pool, r.fix) - P0.pool.min); r.curve = []; for (let e = 1; e <= 50; e++) r.curve.push([e, Math.max(0, A.quad(P0.pool, A.fixedB(P0, Object.assign({}, o, { steps: e }))) - P0.pool.min)]); return r; }
    const gapB = (ab, r) => Math.max(0, bun[ab].hist[r].gap);
    const oC = () => ({ clients: cl, bad: st.bad, kind: st.kd, seed: st.sc, drop: st.dr === 'no' ? null : 0 });
    function buildC() { cl = A.makeC(st.sc, st.hc); cun = { A: A.runC(Object.assign(oC(), { rule: 'mean', secure: true, recovered: st.dr === 'rec' })), B: A.runC(Object.assign(oC(), { rule: st.ru, cut: st.cut })) }; }
    const isBad = k => k >= A.C.K - st.bad, isOut = k => st.dr !== 'no' && k === 0, ran = h => h.w.some(v => Math.abs(v) >= A.C.LOST);
    const ruleName = () => (st.ru === 'median' ? 'median' : st.ru === 'mean' ? 'mean' : 'trimmed mean');

    /* ---------- scenarios: every version at once ---------- */
    const vid = (s, i) => [s.key, i, s.part === 'A' ? st.sd : s.part === 'C' ? st.sc : 0].join(':'), VR = {}, SHD = [[], [7, 4], [2, 4], [11, 3, 2, 3]];
    // the finished run of version i, with its settings (o) and, in Part A, its clients (D)
    function runOf(s, i) {
      const k = vid(s, i); if (VR[k]) return VR[k]; const q = A.scenarioSet(s, i); let R;
      if (s.part === 'A') R = oneA({ alg: q.aa, steps: q.ea, m: q.ma, mu: q.ua }, dataKey(q));
      else if (s.part === 'B') R = oneB(A.makeB(q.h), { alg: q.ba, steps: q.sa, mu: q.va, lr: q.lr, rounds: RB });
      else R = A.scenarioRun(s, i, { sc: st.sc });
      return (VR[k] = { R, q, sum: A.summary(s.part, R) });
    }
    // what the pictures show: the versions seen so far. The current one follows the Train button, the others are finished.
    function cast() {
      const s = curS(), now = { A: rA, B: rB, C: rC }[s.part], end = { A: RA, B: RB, C: RC }[s.part], live = s.part === 'A' ? run.A : s.part === 'B' ? bun.A : cun[s.ab];
      const L = s.variants.map((v, i) => (i === st.sv || st.seen[vid(s, i)] ? Object.assign(i === st.sv ? { R: live, live: true, at: now } : { R: runOf(s, i).R, at: end }, { i, name: v.name, col: PG.SCN_COL[i], sh: i, dash: SHD[i], q: A.scenarioSet(s, i) }) : null)).filter(Boolean);
      if (st.sv < 0) L.push({ R: live, live: true, at: now, i: 4, name: 'Yours', col: 'rose', sh: 0, dash: [], q: { h: st.h, t: st.task, sa: st.b.A.steps } });
      return L;
    }
    const liveCol = C => C[st.sv >= 0 ? PG.SCN_COL[st.sv] : 'rose'];
    function resText(s, i) {
      if (st.mx === 'guess') return 'guess first'; if (cmpT && !st.seen[vid(s, i)]) return 'training…'; if (!st.seen[vid(s, i)]) return 'not run yet';
      const q = runOf(s, i).sum;
      return s.part === 'A' ? (s.key === 'few' ? `${pct(q.lo)} to ${pct(q.hi)}` : `${pct(q.acc)} right`) : s.part === 'B' ? (q.gap < 5e-4 ? 'best line' : `loss +${F(q.gap, 3)}`) : q.ran ? 'ran away' : `${F(q.d, 2)} away`;
    }
    function paintScen() { const s = curS(); if (s && st.sv >= 0 && finished() && st.mx !== 'guess') st.seen[vid(s, st.sv)] = 1; if (scBar) { scBar.paint(); if (s) scBar.results(i => resText(s, i)); } }
    function applyScen(key, i) {
      const s = A.scenario(key); if (!s) return; stopAll(); if (st.scn !== key) startOver(); const o = A.scenarioSet(s, i), same = st.scn === key && st.part === s.part && cv.length;
      Object.keys(o).forEach(q => { if (SETS[q]) SETS[q](o[q]); }); st.scn = key; st.sv = i; st.part = s.part;
      ({ A: buildA, B: buildB, C: buildC }[s.part])();
      if (same && st.mx === 'classic') { st.rev = -1; setR(!fresh()); insp.pin(null); save(); refresh(); paintDiag(); } else enter();
    }
    function leaveScen() { stopCmp(); startOver(); st.scn = null; st.sv = -1; enter(); }
    // the settings as link parameters, with nothing left out
    const settings = () => ({ p: st.part, t: st.task, al: st.al, sz: st.sz, aa: st.a.A.alg, ea: st.a.A.steps, ma: st.a.A.m, ua: st.a.A.mu, h: st.h, lr: st.lr, ba: st.b.A.alg, sa: st.b.A.steps, va: st.b.A.mu, bad: st.bad, kd: st.kd, hc: st.hc, dr: st.dr, ru: st.ru, cut: st.cut });
    function matchScen() {
      const s = curS(); if (!s) return; const o = settings(), v0 = st.scn, m = PG.matchScenario(s, o, { set: A.scenarioSet, keys: A.scenarioKeys(s, o), data: ['p'], cur: st.sv });
      if (m == null) { st.scn = null; st.sv = -1; } else st.sv = m;
      if (v0 && !st.scn && cv.length) syncPart();
    }
    function stopCmp() { clearTimeout(cmpT); cmpT = 0; if (scBar) scBar.busy(''); }
    // one version after the other, so that the page stays usable
    function compareAll() {
      const s = curS(); if (!s || cmpT) return; if (st.mx === 'guess') setMix('classic'); if (st.sv < 0) applyScen(s.key, 0); [runA, runB, runC].forEach(r => r.stop()); seen = true; setR(true); let i = 0;
      const go = () => { if (dead || curS() !== s) { stopCmp(); return; } while (i < s.variants.length && st.seen[vid(s, i)]) i++; if (i >= s.variants.length) { stopCmp(); refresh(); paintScen(); return; } scBar.busy(`Training ${i + 1} of ${s.variants.length}`); cmpT = setTimeout(() => { runOf(s, i); st.seen[vid(s, i)] = 1; refresh(); paintScen(); go(); }, 60); };
      refresh(); go();
    }

    /* ---------- refresh ---------- */
    // neu: other clients or another method
    const back = neu => { if (neu) startOver(); if (fresh()) setR(false); };
    function changedA(neu) { runA.stop(); stopReps(); back(neu); buildA(); guessReset(); save(); refreshA(); }
    function changedB(neu) { runB.stop(); back(neu); buildB(); guessReset(); save(); refreshB(); }
    function changedC(neu) { runC.stop(); back(neu); buildC(); guessReset(); save(); refreshC(); }
    const paintAll = p => { if (st.part !== p) return; if (st.scn && (finished() || !nowR())) paintScen(); drawAll(); insp.refresh(); if (st.mx === 'pipe' || sdOn()) paintDiag(); };
    const veil = n => { n.style.visibility = fresh() ? 'hidden' : ''; };   // a note about the end of the run: written, but not shown before it, so the rail keeps its height
    function refreshA() {
      if (st.part !== 'A' || !run) return;
      const h = { A: run.A.hist[rA], B: run.B.hist[rA] }, al = ref.alone.hist[RA];
      if (wait()) [metA, metA1].forEach(m => m.set('–', '–', '–', '–')); else { metA.set(F(h.A.acc, 3), F(h.B.acc, 3), F(ref.pool.acc, 3), F(al.acc, 3)); metA1.set(F(h.A.acc, 3), int(h.A.kb), F(ref.pool.acc, 3), F(al.acc, 3)); }
      runA.info(rA ? `Round ${rA} of ${RA}` : 'Round 0: untrained.');
      const top = D.clients.map(c => Math.max(...c.count) / c.n); noteS.textContent = `On average, ${pct(top.reduce((a, b) => a + b, 0) / 8)} of a client’s points are of its most common class.`;
      [['A', noteAA], ['B', noteAB]].forEach(([s, n]) => { const f = A.firstRound(run[s], 0.9), q = run[s].hist[RA]; n.textContent = `${f == null ? `Never right on 90%` : `First right on 90%: round ${f}, ${int(run[s].hist[f].kb)} kB sent`}. All ${RA} rounds: ${int(q.kb)} kB.`; veil(n); });
      paintAll('A');
    }
    function refreshB() {
      if (st.part !== 'B' || !bun) return;
      metB.set(...['A', 'B'].map(k => (wait() ? '–' : small(gapB(k, rB)).replace('under ', '< '))));
      metB1.set(wait() ? '–' : small(gapB('A', rB)).replace('under ', '< '), rB ? F(bun.A.hist[rB].drift, 2) : '–');
      runB.info(rB ? `Round ${rB} of ${RB}` : 'Round 0: the starting line.');
      [['A', noteBA], ['B', noteBB]].forEach(([s, n]) => { const r = bun[s]; n.textContent = r.fixGap < 1e-9 ? 'With more rounds it reaches the best shared line.' : `With more rounds it settles ${small(r.fixGap)} above the best loss.`; veil(n); });
      paintAll('B');
    }
    function refreshC() {
      if (st.part !== 'C' || !cun) return;
      const a = cun.A.hist[rC], b = cun.B.hist[rC];
      if (wait()) metC.set('–', '–'); else metC.set(ran(a) ? 'ran away' : F(a.d, 3), ran(b) ? 'ran away' : F(b.d, 3));
      runC.info(rC ? `Round ${rC} of ${RC}` : 'Round 0: the starting line.');
      noteCA.textContent = st.dr === 'lost' ? 'The masks shared with client 1 stay in the sum. The server throws every round away.' : `The server sees ${st.dr === 'rec' ? 'five' : 'six'} random-looking numbers and one correct sum. It can only take the mean.`;
      noteCB.textContent = `The server sees every update in the clear, so it can take the ${ruleName()}${st.ru === 'median' ? ' of each weight' : st.ru === 'trim' ? `, leaving out the ${st.cut === 1 ? 'largest and the smallest' : 'two largest and two smallest'}` : ', as in A'}. Privacy is gone.`;
      paintAll('C');
    }
    const refresh = () => ({ A: refreshA, B: refreshB, C: refreshC }[st.part])();
    function ensure() { if (st.part === 'A' && !run) buildA(); if (st.part === 'B' && !bun) buildB(); if (st.part === 'C' && !cun) buildC(); }
    const setR = end => { if (st.part === 'A') rA = end ? RA : 0; else if (st.part === 'B') rB = end ? RB : 0; else rC = end ? RC : 0; };
    const finished = () => (st.part === 'A' ? rA >= RA : st.part === 'B' ? rB >= RB : rC >= RC);

    /* ---------- part and mode ---------- */
    const NOTES = { A: 'Eight clients keep their points. Only the weights of the network travel.', B: 'The smallest case: a line with two weights, so you can see every step.', C: 'Hide each update, or look at each update to catch cheaters. Not both.' };
    function syncPart() { segPart.set(st.part, true); Object.keys(groups).forEach(p => groups[p].forEach(g => (g.hidden = p !== st.part || (sdOn() ? NOT_SD : ONLY_SD).includes(g) || (solo() && [gAB, gShA, gBB, gShB].includes(g))))); [metA, metB, metC].forEach(m => (m.el.hidden = sdOn() || (solo() && m !== metC))); [metA1, metB1].forEach(m => (m.el.hidden = !solo())); partNote.textContent = NOTES[st.part]; }
    function stopReplay() { clearInterval(replayT); replayT = 0; }
    function stopAll() { stopCmp(); runA.stop(); runB.stop(); runC.stop(); clearTimeout(playT); stopReplay(); stopReps(); }
    function setPart(v) { if (v === st.part) return; stopAll(); startOver(); st.part = v; matchScen(); enter(); }   // a scenario of another part ends before anything is drawn
    function setMix(v) { stopAll(); st.mx = v; modeBar.set(v); grow.stick(v === 'classic'); enter(); }
    function enter() { st.rev = -1; st.guess = null; ensure(); if (fresh()) st.seen = {}; setR(st.mx !== 'guess' && !fresh()); syncPart(); buildStage(); insp.pin(null); save(); refresh(); paintDiag(); }

    /* ---------- stage ---------- */
    let cv = [], diag = null, offs = [];
    const DEFS = {
      A: [['The shared models of runs A and B', drawShared], ['The eight clients and their local models', drawClients], ['Accuracy over the rounds', drawCurve], ['Accuracy for each class', drawClass]],
      B: [['The plane of the two weights', drawPlane], ['The clients’ data and the lines', drawLines], ['Loss above the best shared line', drawGap], ['Where each method settles', drawSettle]],
      C: [['What the server receives in run A', drawSent], ['The masks of one client', drawMasks], ['The updates the server sees in run B', drawUpdates], ['Distance to the best line', drawDist]]
    };
    const SDEFS = {
      A: [['The shared models of the four methods', sdMaps], ['Accuracy of the four methods over the rounds', sdCurve]],
      B: [['The paths of the three methods in the plane', sdPlane], ['Where each of the three methods settles', sdSettle]],
      C: [['Distance to the best line for the three rules', sdDist]]
    };
    const CDEFS = {
      A: [['The shared models of all versions', scMaps], DEFS.A[1], ['Accuracy of all versions over the rounds', scCurve], ['Accuracy for each class, all versions', scClass]],
      B: [['The paths of all versions in the plane of the two weights', scPlane], ['The clients’ data and the shared lines', scLines], ['Loss above the best shared line, all versions', scGap], ['Where each version settles', scSettle]],
      C: [DEFS.C[0], DEFS.C[1], DEFS.C[2], ['Distance to the best line, all versions', scDist]]
    };
    const defs = () => (sdOn() ? SDEFS : solo() ? CDEFS : DEFS)[st.part];
    function buildStage() {
      offs.forEach(f => f()); offs = [];
      [...L.stage.children].forEach(c => c.remove());
      L.stage.className = 'pg-stage ' + (st.mx === 'classic' ? 'fd-stage' : 'fd-mix') + (sdOn() ? ' fd-sd' + (st.part === 'C' ? ' fd-one' : '') : st.part === 'A' ? ' fd-a' + (solo() ? ' fd-sc' : '') : '');
      cv = defs().map(d => PG.canvas(L.stage, { label: d[0] }));
      if (st.part === 'A') PG.ui.seg(cv[sdOn() ? 1 : 2].wrap, { label: '', value: st.x, options: [['rd', 'Rounds'], ['kb', 'Traffic']], onChange: v => { st.x = v; save(); insp.pin(null); drawAll(); } }).el.classList.add('fd-sw');
      diag = null;
      if (st.mx !== 'classic') {
        diag = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => { if (st.mx === 'pipe') insp.hover(id && id.startsWith('fd') ? { kind: 'box', id: id.slice(2) } : null); } });
        diag.addEventListener('click', onPanelBtn);
      }
      cv.forEach((c, j) => {
        offs.push(PG.pointer(c.el, { hover: p => { insp.hover(pick(j, p)); drawAll(); }, leave: () => { insp.hover(null); drawAll(); }, click: p => { const s = pick(j, p); choose(s); insp.toggle(s); drawAll(); } }));
        PG.keys(c.el);
        const kd = e => onKey(j, e); c.el.addEventListener('keydown', kd); offs.push(() => c.el.removeEventListener('keydown', kd));
      });
    }
    function choose(s) { if (!s) return; if (s.kind === 'c6') { st.cu = s.i; save(); } if (s.kind === 'cl8') { st.cl = s.i; save(); } }
    function drawAll() { if (cv.length && cv[0].visible()) defs().forEach((d, j) => d[1](j)); }

    /* ---------- drawing helpers ---------- */
    const line = (ctx, pts, color, w, dash) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); ctx.restore(); };
    const tw = (ctx, C, s, size, mono) => { ctx.font = `600 ${size}px ${mono ? C.mono : C.font}`; return ctx.measureText(s).width; };
    function mark(ctx, x, y, r, sh, fill, stroke, lw) { if (sh < 3) { PG.marker(ctx, x, y, r, sh, fill, stroke, lw); return; } ctx.beginPath(); ctx.moveTo(x, y - r * 1.25); ctx.lineTo(x + r * 1.25, y); ctx.lineTo(x, y + r * 1.25); ctx.lineTo(x - r * 1.25, y); ctx.closePath(); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1.4; ctx.stroke(); } }
    const star = (ctx, x, y, r, fill, stroke) => { ctx.beginPath(); for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, q = i % 2 ? r * 0.45 : r; ctx[i ? 'lineTo' : 'moveTo'](x + q * Math.cos(a), y + q * Math.sin(a)); } ctx.closePath(); ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = stroke; ctx.lineWidth = 1.2; ctx.stroke(); };
    const start = j => { const c = cv[j], f = c.fit(); f.ctx.clearRect(0, 0, f.w, f.h); return { c, ctx: f.ctx, w: f.w, h: f.h, C: PG.col() }; };
    const title = (ctx, C, s, max) => PG.text(ctx, s, 9, 14, { C, size: 12, bold: true, max });
    const COL = (C, ab) => (ab === 'A' ? C.blue : C.purple);
    const tag = (g, y) => { if (wait()) PG.waitTag(g.ctx, ['Not trained yet: press Train', 'Press Train'], g.w / 2, y, g.C); };
    const later = g => PG.waitTag(g.ctx, ['Shown when the first run has ended', 'After the first run'], (g.b.l + g.b.r) / 2, (g.b.t + g.b.b) / 2, g.C);   // a chart about the end of the run
    const BOX = { x0: -2.75, x1: 2.75, y0: -2.75, y1: 2.75 };
    // the class a network gives to every place, as a small picture; kept with the weights, so each is computed once per size and theme
    function regions(w, n, C) {
      const key = n + C.surface, m = w._pic || (Object.defineProperty(w, '_pic', { value: {}, enumerable: false }), w._pic); if (m[key]) return m[key];
      const cv0 = document.createElement('canvas'); cv0.width = cv0.height = n; const x = cv0.getContext('2d'), im = x.createImageData(n, n), col = CLS.map(k => PG.rgb(PG.mix(C.surface, C[k], C.dark ? 0.36 : 0.3)));
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const c = col[A.netClass(w, [BOX.x0 + (i + 0.5) / n * 5.5, BOX.y1 - (j + 0.5) / n * 5.5])], k = 4 * (j * n + i); im.data[k] = c[0]; im.data[k + 1] = c[1]; im.data[k + 2] = c[2]; im.data[k + 3] = 255; }
      x.putImageData(im, 0, 0); return (m[key] = cv0);
    }
    const rbox = (ctx, x, y, w, h, r) => { const q = Math.max(0, Math.min(r, w / 2, h / 2)); ctx.beginPath(); ctx.moveTo(x + q, y); ctx.arcTo(x + w, y, x + w, y + h, q); ctx.arcTo(x + w, y + h, x, y + h, q); ctx.arcTo(x, y + h, x, y, q); ctx.arcTo(x, y, x + w, y, q); ctx.closePath(); };
    const inBox = (x, y, s) => ({ X: v => x + (v - BOX.x0) / 5.5 * s, Y: v => y + (BOX.y1 - v) / 5.5 * s });
    // a line chart over rounds (or traffic): axes, ticks and the mapping for picking
    function chart(j, o) {
      const { c, ctx, w, h, C } = start(j), b = { l: o.left || 44, r: w - 12, t: (o.top || 50) + (o.ks && sdTwo({ ctx, C, w }, o.ks) ? 13 : 0), b: h - 25 }, X = v => b.l + (b.r - b.l) * (v - (o.x0 || 0)) / (o.x1 - (o.x0 || 0)), Y = v => b.b - (b.b - b.t) * (Math.max(o.y0, Math.min(o.y1, v)) - o.y0) / (o.y1 - o.y0);
      o.yt.forEach(([v, s]) => { line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], PG.rgba(C.line, 0.7), 1); PG.text(ctx, s, b.l - 5, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); });
      line(ctx, [[b.l, b.t], [b.l, b.b], [b.r, b.b]], C.line, 1);
      o.xt.forEach(v => PG.text(ctx, int(v), Math.max(b.l + 4, Math.min(X(v), b.r - (v > 999 ? 14 : 8))), b.b + 12, { C, size: 11, align: 'center', color: C.ink2 })); PG.text(ctx, o.xname, X(o.x1 * 0.74), b.b + 12, { C, size: 11, align: 'center', color: C.ink2 });
      title(ctx, C, o.title); c.map = { b, kind: o.kind, x0: o.x0 || 0, x1: o.x1 }; return { c, ctx, w, h, C, b, X, Y };
    }
    const cursor = (g, kind, val) => { const s = insp.active(); if (s && s.kind === kind) line(g.ctx, [[g.X(val(s)), g.b.t], [g.X(val(s)), g.b.b]], g.C.ink, 1.2, [3, 3]); };
    const legend = (g, y, items) => { let x = 9; items.forEach(([ab, col, s, dash]) => { if (ab) { PG.abBadge(g.ctx, ab, x, y, col, s, { C: g.C, r: 7.5, size: 11 }); x += 21 + tw(g.ctx, g.C, s, 11) + 14; } else { line(g.ctx, [[x, y], [x + 18, y]], col, 2.6, dash); PG.text(g.ctx, s, x + 22, y, { C: g.C, size: 11, color: g.C.ink2 }); x += 22 + tw(g.ctx, g.C, s, 11) + 12; } }); };

    /* ---------- Part A pictures ---------- */
    function drawShared(j) {
      const { c, ctx, w, h, C } = start(j), s = Math.min((w - 26) / 2, h - 66), dy = Math.max(0, (h - 66 - s) / 2), y = 46 + dy, sel = insp.active(), maps = []; title(ctx, C, 'The shared model');
      const wide = w > 335; let lx = w - (wide ? 196 : 86); CLS.forEach((k, i) => { PG.marker(ctx, lx + 5, 14, 4, i, C[k]); PG.text(ctx, wide ? `class ${i + 1}` : String(i + 1), lx + 13, 14, { C, size: 11, color: C.ink2 }); lx += wide ? 64 : 28; });
      ['A', 'B'].forEach((ab, i) => {
        const cx = w * (i ? 0.75 : 0.25) + (i ? -2 : 2), x = cx - s / 2, H = run[ab].hist[rA], v = inBox(x, y, s);
        const two = s < 138 && dy > 16;   // narrow maps (tablets): name and accuracy on two lines
        PG.abBadge(ctx, ab, x, 34 + dy - (two ? 17 : 0), COL(C, ab), NAME[st.a[ab].alg], { C, r: 7.5, size: 11.5 }); PG.text(ctx, wait() ? '–' : F(H.acc, 3), two ? x : x + s, 34 + dy, { C, size: 12, mono: true, align: two ? 'left' : 'right' });
        ctx.save(); rbox(ctx, x, y, s, s, 9); ctx.clip(); ctx.imageSmoothingEnabled = true; ctx.drawImage(regions(H.w, 90, C), x, y, s, s);
        D.test.X.forEach((p, n) => { if (n % 4) return; const ok = A.netClass(H.w, p) === D.test.y[n]; PG.marker(ctx, v.X(p[0]), v.Y(p[1]), 2.7, D.test.y[n], C[CLS[D.test.y[n]]], ok ? C.surface : C.ink, ok ? 0.7 : 1.5); });
        if (sel && sel.kind === 'pt') { ctx.beginPath(); ctx.arc(v.X(sel.x), v.Y(sel.y), 7, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.stroke(); }
        ctx.restore(); ctx.strokeStyle = COL(C, ab); ctx.lineWidth = 2; rbox(ctx, x, y, s, s, 9); ctx.stroke(); maps.push([x, y, s, ab]);
      });
      PG.text(ctx, 'New points; strong outline: wrong', w / 2, Math.min(h - 8, y + s + 11), { C, size: 11, align: 'center', color: C.ink2 }); tag({ ctx, w, C }, y + s / 2);
      c.map = { maps };
      c.el.setAttribute('aria-label', `The regions of the three classes in the shared models at round ${rA}. Run A is right on ${pct(run.A.hist[rA].acc, 1)} of new points, run B on ${pct(run.B.hist[rA].acc, 1)}. Click a place for the probabilities. Arrow keys move the place.`);
    }
    function drawClients(j) {
      const { c, ctx, w, h, C } = start(j), H = run[st.sh].hist[rA], sel = insp.active(), one = w > 2.6 * h, col = solo() ? liveCol(C) : COL(C, st.sh), who = solo() ? (st.sv >= 0 ? `“${curS().variants[st.sv].name}”` : 'your run') : `run ${st.sh}`, top = 26, per = one ? 8 : 4, cw = (w - 10) / per, ch = (h - top - 4) / (one ? 1 : 2), s = Math.min(cw - 8, ch - 20), rects = [];
      title(ctx, C, w > 330 ? (rA ? [`The clients of ${who} after their local steps`, `The clients of ${who} after local steps`, `The clients of ${who}`] : 'The clients and their points') : `Clients of ${who}`, w - 84);
      if (w > 250) PG.text(ctx, rA ? `round ${rA}` : 'round 0', w - 8, 14, { C, size: 11, align: 'right', color: C.ink2 });
      D.clients.forEach((q, k) => {
        const x0 = 5 + (k % per) * cw, y0 = top + Math.floor(k / per) * ch, x = x0 + (cw - s) / 2, y1 = y0 + (ch - 20 - s) / 2, y = y1 + 16, i = H.S.indexOf(k), on = i >= 0, v = inBox(x, y, s), me = sel && sel.kind === 'cl8' && sel.i === k;
        PG.text(ctx, `${k + 1}`, x + 1, y1 + 8, { C, size: 11.5, bold: true, color: on || !rA ? C.ink : C.ink2 }); PG.text(ctx, on || !rA ? (s < 84 ? `${q.n} pts` : pl(q.n, 'point')) : 'sat out', x + s, y1 + 8, { C, size: 11, align: 'right', color: C.ink2 });
        ctx.save(); rbox(ctx, x, y, s, s, 6); ctx.clip(); ctx.fillStyle = C.sunk; ctx.fillRect(x, y, s, s); if (on) ctx.drawImage(regions(H.ws[i], 36, C), x, y, s, s); ctx.globalAlpha = on || !rA ? 1 : 0.35;
        q.X.forEach((p, n) => PG.marker(ctx, v.X(p[0]), v.Y(p[1]), s < 80 ? 1.7 : 2.1, q.y[n], C[CLS[q.y[n]]], C.surface, 0.5)); ctx.restore();
        ctx.strokeStyle = me ? C.ink : on ? col : C.line; ctx.lineWidth = me ? 2.8 : 1.5; rbox(ctx, x, y, s, s, 6); ctx.stroke(); rects.push([x0, y0, cw, ch, { kind: 'cl8', id: 'cl' + k, i: k }]);
      });
      c.map = { rects };
      c.el.setAttribute('aria-label', `Eight clients with their own points${rA ? ` and their local models in round ${rA} of run ${st.sh}` : ''}. ` + D.clients.map((q, k) => `Client ${k + 1}: ${q.count.join(', ')} points of classes 1 to 3`).join('. ') + '. Arrow keys choose a client.');
    }
    function drawCurve(j) {
      const kb = st.x === 'kb', x1 = kb ? Math.max(run.A.hist[RA].kb, run.B.hist[RA].kb) : RA;
      const g = chart(j, { x0: 0, x1, y0: 0.2, y1: 1, yt: [0.2, 0.4, 0.6, 0.8, 1].map(v => [v, v.toFixed(1)]), xt: [0, x1 / 2, x1], xname: kb ? 'kB sent' : 'rounds', title: g0(j) > 260 ? 'Accuracy on new points' : 'Accuracy', kind: kb ? 'kb' : 'rd' }), { c, ctx, C, X, Y, b } = g;
      legend(g, g.w > 260 ? 34 : 39, [['A', C.blue, NAME[st.a.A.alg]], ['B', C.purple, NAME[st.a.B.alg]]].concat(g.w > 290 ? [[null, C.gold, 'pooled', [2, 4]]] : [], g.w > 350 ? [[null, C.slate, 'alone', [6, 3]]] : []));
      if (!wait()) { line(ctx, [[b.l, Y(ref.pool.acc)], [b.r, Y(ref.pool.acc)]], C.gold, 3, [2, 5]); line(ctx, [[b.l, Y(ref.alone.hist[RA].acc)], [b.r, Y(ref.alone.hist[RA].acc)]], C.slate, 1.8, [6, 3]); }
      tag(g, (b.t + b.b) / 2); [['B', D11, 1], ['A', [], 0]].forEach(([s, dash, sh]) => { const p = run[s].hist.slice(0, rA + 1).map((q, i) => [X(kb ? q.kb : i), Y(q.acc)]); line(ctx, p, COL(C, s), 2.3, dash); const e = p[p.length - 1]; mark(ctx, e[0], e[1], 4.6, sh, COL(C, s), C.surface, 1.4); });
      cursor(g, 'rd', s => s.r); cursor(g, 'kb', s => s.kb);
      c.el.setAttribute('aria-label', `Accuracy on new points against ${kb ? 'the traffic in kilobytes' : 'the rounds'}. ${wait() ? 'Not trained yet' : `After round ${rA}: run A ${F(run.A.hist[rA].acc, 3)}, run B ${F(run.B.hist[rA].acc, 3)}; pooled data ${F(ref.pool.acc, 3)}; each client alone ${F(ref.alone.hist[RA].acc, 3)} on average`}. Arrow keys move along the axis.`);
    }
    function drawClass(j) {
      const { c, ctx, w, h, C } = start(j), pa = perClass(run.A.hist[rA]), pb = perClass(run.B.hist[rA]), b = { l: 36, r: w - 10, t: 50, b: h - 26 }, gw = (b.r - b.l) / 3, bw = Math.min(46, gw * 0.34), Y = v => b.b - (b.b - b.t) * v, sel = insp.active(), rects = [];
      title(ctx, C, 'Right for each class'); legend({ ctx, C }, 34, [['A', C.blue, 'run A'], ['B', C.purple, 'run B']]);
      [0, 0.5, 1].forEach(v => { line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], PG.rgba(C.line, 0.8), 1); PG.text(ctx, pct(v), b.l - 4, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); });
      CLS.forEach((k, i) => {
        const m = b.l + gw * (i + 0.5), on = sel && sel.kind === 'cls' && sel.c === i; if (on) { ctx.fillStyle = PG.rgba(C.ink, 0.07); ctx.fillRect(m - gw / 2 + 2, b.t - 4, gw - 4, b.b - b.t + 26); }
        if (!wait()) [[pa[i], C.blue, m - bw - 2], [pb[i], C.purple, m + 2]].forEach(([v, col, x], n) => { ctx.fillStyle = PG.rgba(col, n ? 0.55 : 0.85); rbox(ctx, x, Y(v), bw, b.b - Y(v), 4); ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.stroke(); PG.text(ctx, bw < 36 ? pct(v).replace('%', '') : pct(v), x + bw / 2, v > 0.9 ? Y(v) + 11 : Y(v) - 8, { C, size: 11, bold: true, align: 'center', color: v > 0.9 ? C.surface : C.ink, halo: v <= 0.9 }); });
        PG.marker(ctx, m - 24, b.b + 13, 4, i, C[k]); PG.text(ctx, `class ${i + 1}`, m - 15, b.b + 13, { C, size: 11 }); rects.push([m - gw / 2, b.t - 6, gw, b.b - b.t + 32, { kind: 'cls', id: 'cls' + i, c: i }]);
      });
      c.map = { rects }; tag({ ctx, w, C }, (b.t + b.b) / 2);
      c.el.setAttribute('aria-label', wait() ? 'Share of new points classified correctly for each class: not trained yet.' : `Share of new points classified correctly for each class at round ${rA}. ` + [0, 1, 2].map(i => `Class ${i + 1}: run A ${pct(pa[i])}, run B ${pct(pb[i])}`).join('. ') + '. Arrow keys choose a class.');
    }

    /* ---------- Part B pictures ---------- */
    function drawPlane(j) {
      const { c, ctx, w, h, C } = start(j), R = bun[st.bs], sel = insp.active(), at = sel && sel.kind === 'rb' ? Math.min(sel.r, rB) : rB, H = R.hist[at];
      const pts = [P.opt, R.hist[0].w].concat(P.clients.map(q => q.opt), [bun.A, bun.B].map(r => r.fix), bun.A.hist.map(q => q.w), bun.B.hist.map(q => q.w)); if (R.hist[1].paths) R.hist.slice(1).forEach(q => q.ys.forEach(v => pts.push(v)));
      const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), v0 = PG.view({ x0: x0 - 0.18, x1: x1 + 0.22, y0: y0 - 0.22, y1: y1 + 0.22 }, w - 8, h - 74, { equal: false }), v = { X: x => v0.X(x) + 4, Y: y => v0.Y(y) + 50, ix: q => v0.ix(q - 4), iy: q => v0.iy(q - 50), w, h };
      const key = [w, h, x0, x1, y0, y1].map(q => q.toFixed(4)).join(), step = 9;
      if (!planeC || planeC.key !== key) { const W = Math.ceil(w / step) + 1, Hh = Math.ceil(h / step) + 1, g = []; for (let b = 0; b < Hh; b++) for (let a = 0; a < W; a++) g.push(A.quad(P.pool, [v.ix(a * step), v.iy(b * step)]) - P.pool.min); planeC = { key, g }; }
      ctx.lineWidth = 1; [0.02, 0.1, 0.3, 0.7, 1.3, 2.2, 3.5].forEach((lv, i) => { let n = 0; ctx.strokeStyle = PG.rgba(C.slate, 0.62 - 0.06 * i); PG.contour(ctx, v, () => planeC.g[n++], lv, { step }); });
      ctx.fillStyle = PG.rgba(C.surface, 0.92); ctx.fillRect(0, 0, w, 44); ctx.fillRect(0, h - 20, w, 20);
      const hit = [], put = (p, s) => hit.push([v.X(p[0]), v.Y(p[1]), s]);
      P.clients.forEach((q, i) => { mark(ctx, v.X(q.opt[0]), v.Y(q.opt[1]), 6, i, C.surface, C[CLC[i]], 2.2); put(q.opt, { kind: 'co', id: 'co' + i, i }); });
      [['B', D11, 1], ['A', [], 0]].forEach(([s, dash, sh]) => { line(ctx, bun[s].hist.slice(0, rB + 1).map(q => [v.X(q.w[0]), v.Y(q.w[1])]), COL(C, s), 2.2, dash); bun[s].hist.slice(0, rB + 1).forEach(q => mark(ctx, v.X(q.w[0]), v.Y(q.w[1]), 2.1, sh, COL(C, s))); });
      if (H.paths) H.paths.forEach((p, i) => { const on = sel && sel.kind === 'c4' && sel.i === i, col = C[CLC[i]], e = p[p.length - 1]; line(ctx, p.map(q => [v.X(q[0]), v.Y(q[1])]), col, on ? 2.8 : 1.7); if (p.length < 25) p.slice(1, -1).forEach(q => mark(ctx, v.X(q[0]), v.Y(q[1]), 1.9, 0, col)); mark(ctx, v.X(e[0]), v.Y(e[1]), i === 2 ? 9.5 : 7, i, col, on ? C.ink : C.surface, on ? 2.4 : 1.3); PG.text(ctx, String(i + 1), v.X(e[0]), v.Y(e[1]) + (i === 2 ? 2.5 : 0.5), { C, size: 11, bold: true, align: 'center', color: C.surface }); put(e, { kind: 'c4', id: 'c4' + i, i }); });
      star(ctx, v.X(P.opt[0]), v.Y(P.opt[1]), 9, C.gold, C.ink); put(P.opt, { kind: 'opt', id: 'opt' });
      ['A', 'B'].forEach((s, i) => { const q = bun[s].hist[Math.min(at, rB)].w; mark(ctx, v.X(q[0]), v.Y(q[1]), s === st.bs ? 5.5 : 4.5, i, COL(C, s), C.ink, 1.5); put(q, { kind: 'rb', id: 'rb' + Math.min(at, rB), r: Math.min(at, rB) }); });
      title(ctx, C, 'Every line is one point here');
      let lx = 9; ['A', 'B'].forEach(s => { PG.abBadge(ctx, s, lx, 32, COL(C, s), '', { C, r: 7.5 }); lx += 19; }); PG.text(ctx, 'path', lx, 32, { C, size: 11, color: C.ink2 }); lx += 40; star(ctx, lx, 32, 6.5, C.gold, C.ink); PG.text(ctx, 'best', lx + 10, 32, { C, size: 11, color: C.ink2 }); lx += 46; mark(ctx, lx, 32, 4.5, 0, C.surface, C.orange, 2); PG.text(ctx, w > 300 ? 'best for one client' : 'one client', lx + 9, 32, { C, size: 11, color: C.ink2 });
      PG.text(ctx, w > 330 ? `slope →   numbered: where run ${st.bs}’s clients end` : 'slope →', 9, h - 9, { C, size: 11, color: C.ink2 }); PG.text(ctx, 'intercept ↑', w - 8, h - 9, { C, size: 11, align: 'right', color: C.ink2 });
      c.map = { hit }; tag({ ctx, w, C }, h - 38);
      const wA = bun.A.hist[at].w, wB = bun.B.hist[at].w; c.el.setAttribute('aria-label', `Plane of slope and intercept at round ${at}. Run A at ${wA.map(q => F(q, 2)).join(', ')}, run B at ${wB.map(q => F(q, 2)).join(', ')}, the best shared line at ${P.opt.map(q => F(q, 2)).join(', ')}. The colored paths are the local steps of run ${st.bs}. Arrow keys step through the rounds.`);
    }
    function drawLines(j) {
      const { c, ctx, w, h, C } = start(j), all = [].concat(...P.clients.map(q => q.pts)), xs = all.map(p => p[0]), ys = all.map(p => p[1]), v0 = PG.view({ x0: Math.min(...xs) - 0.15, x1: Math.max(...xs) + 0.15, y0: Math.min(...ys) - 0.3, y1: Math.max(...ys) + 0.3 }, w - 12, h - 50, { equal: false }), v = { X: x => v0.X(x) + 6, Y: y => v0.Y(y) + 44 }, sel = insp.active(), hit = [], R = bun[st.bs].hist[rB];
      title(ctx, C, 'The clients’ data and the lines');
      let lx = 9; ['A', 'B'].forEach(s => { PG.abBadge(ctx, s, lx, 32, COL(C, s), '', { C, r: 7.5 }); lx += 19; }); PG.text(ctx, 'shared', lx, 32, { C, size: 11, color: C.ink2 }); lx += 46; line(ctx, [[lx, 32], [lx + 18, 32]], C.gold, 3.4, [2, 4]); PG.text(ctx, 'best', lx + 22, 32, { C, size: 11, color: C.ink2 }); lx += 54; if (w > 260) PG.text(ctx, w > 340 ? `thin: clients of ${st.bs}` : `thin: ${st.bs}`, lx, 32, { C, size: 11, color: C.ink2 });
      P.clients.forEach((q, i) => q.pts.forEach(p => { const on = !sel || !['c4', 'co'].includes(sel.kind) || sel.i === i; ctx.globalAlpha = on ? 0.85 : 0.25; mark(ctx, v.X(p[0]), v.Y(p[1]), 2.7, i, C[CLC[i]]); ctx.globalAlpha = 1; hit.push([v.X(p[0]), v.Y(p[1]), { kind: 'c4', id: 'c4' + i, i }]); }));
      ctx.save(); ctx.beginPath(); ctx.rect(4, 42, w - 8, h - 46); ctx.clip(); const ln = (q, col, lw, dash) => line(ctx, [-9, 9].map(x => [v.X(x), v.Y(q[0] * x + q[1])]), col, lw, dash);
      if (R.ys) R.ys.forEach((q, i) => ln(q, C[CLC[i]], sel && sel.kind === 'c4' && sel.i === i ? 2.4 : 1.2)); ln(P.opt, C.gold, 4, [2, 5]); ln(bun.B.hist[rB].w, C.purple, 2.5, D11); ln(bun.A.hist[rB].w, C.blue, 2.5); ctx.restore();
      c.map = { hit, near: 12 };
      c.el.setAttribute('aria-label', `The points of the four clients with the shared lines of runs A and B, the best shared line and the lines the clients of run ${st.bs} send back in round ${rB}. Arrow keys choose a client.`);
    }
    const lg = v => Math.log10(Math.max(1e-5, v));
    function drawGap(j) {
      const g = chart(j, { x1: RB, y0: -5, y1: 1, yt: [[0, '1'], [-1, '0.1'], [-2, '0.01'], [-3, '0.001'], [-4, '10⁻⁴'], [-5, '10⁻⁵']], xt: [0, RB / 2, RB], xname: 'rounds', title: 'Loss above the best shared line', kind: 'rb' }), { c, ctx, C, X, Y } = g;
      legend(g, 34, [['A', C.blue, ALG[st.b.A.alg]], ['B', C.purple, ALG[st.b.B.alg]]]);
      [['B', D11, 1], ['A', [], 0]].forEach(([s, dash, sh]) => { const p = []; for (let r = 0; r <= rB; r++) { p.push([X(r), Y(lg(gapB(s, r)))]); if (gapB(s, r) < 1e-5) break; } line(ctx, p, COL(C, s), 2.3, dash); const e = p[p.length - 1]; mark(ctx, e[0], e[1], 4.6, sh, COL(C, s), C.surface, 1.4); });
      cursor(g, 'rb', s => s.r);
      c.el.setAttribute('aria-label', `Loss above the best shared line against the rounds, on a scale of factors of ten. After round ${rB}: run A ${small(gapB('A', rB))}, run B ${small(gapB('B', rB))}. Arrow keys move along the rounds.`);
    }
    function drawSettle(j) {
      const top = Math.max(0.01, ...bun.A.curve.map(q => q[1]), ...bun.B.curve.map(q => q[1])) * 1.08, p10 = Math.pow(10, Math.floor(Math.log10(top))), stp = [0.2, 0.5, 1, 2, 5].map(m => m * p10).find(s => top / s <= 5), yt = []; for (let v = 0; v <= top; v += stp) yt.push([v, v ? F(v, stp < 0.01 ? 3 : 2) : '0']);
      const g = chart(j, { x0: 1, x1: 50, y0: 0, y1: top, yt, xt: [1, 10, 20, 50], xname: 'local steps', title: 'Where it settles after many rounds', kind: 'sl' }), { c, ctx, C, X, Y } = g;
      legend(g, 34, [['A', C.blue, ALG[st.b.A.alg] + (st.b.A.alg === 'prox' ? ` μ ${st.b.A.mu}` : '')], ['B', C.purple, ALG[st.b.B.alg] + (st.b.B.alg === 'prox' ? ` μ ${st.b.B.mu}` : '')]]);
      if (fresh()) { later(g); c.map = null; c.el.setAttribute('aria-label', 'Where each run settles after very many rounds: shown when the first run has ended.'); return; }
      [['B', D11, 1], ['A', [], 0]].forEach(([s, dash, sh]) => { line(ctx, bun[s].curve.map(([e, v]) => [X(e), Y(v)]), COL(C, s), 2.3, dash); mark(ctx, X(st.b[s].steps), Y(bun[s].fixGap), 5.4, sh, COL(C, s), C.ink, 1.6); });
      cursor(g, 'sl', s => s.e);
      c.el.setAttribute('aria-label', `Loss above the best shared line after very many rounds, for 1 to 50 local steps. Run A with ${st.b.A.steps} steps: ${small(bun.A.fixGap)}. Run B with ${st.b.B.steps} steps: ${small(bun.B.fixGap)}. Arrow keys change the number of steps.`);
    }

    /* ---------- Part C pictures ---------- */
    const who6 = (ctx, C, k, x, y, r) => { const b = isBad(k); mark(ctx, x, y, r || 8.5, b ? 1 : 0, b ? C.rose : C.teal, null); PG.text(ctx, String(k + 1), x, y + 0.5, { C, size: 11, bold: true, align: 'center', color: C.surface }); };
    function drawSent(j) {
      const { c, ctx, w, h, C } = start(j), H = cun.A.hist[rC], sel = insp.active(), top = 44, rh = (h - top - 6) / 8, x1 = w * 0.44, x2 = w - 10, rects = [], q = H.sec;
      title(ctx, C, w > 310 ? 'Run A: what the server receives (slope only)' : 'Run A: the server receives');
      PG.text(ctx, w > 350 ? 'real update, in thousandths' : 'real, thousandths', x1, 32, { C, size: 11, align: 'right', color: C.ink2 }); PG.text(ctx, w > 310 ? 'what is sent' : 'sent', x2, 32, { C, size: 11, align: 'right', color: C.ink2 });
      if (!q) { PG.waitTag(ctx, ['No round yet: press Train', 'Press Train'], w / 2, h / 2, C); c.map = { rects }; c.el.setAttribute('aria-label', 'No round yet.'); return; }
      const val = v => { const s = Math.round(A.decode(v) * 1000); return (s < 0 ? '−' : '') + int(Math.abs(s)); };
      for (let k = 0; k < 6; k++) {
        const y = top + rh * (k + 0.5), out = isOut(k); if (sel && sel.kind === 'c6' ? sel.i === k : st.cu === k) { ctx.fillStyle = PG.rgba(C.ink, 0.07); ctx.fillRect(3, y - rh / 2 + 1, w - 6, rh - 2); }
        ctx.globalAlpha = out ? 0.45 : 1; who6(ctx, C, k, 17, y); if (w > 258) PG.text(ctx, out ? 'silent' : isBad(k) ? 'cheats' : 'honest', 31, y, { C, size: 11, color: C.ink2 });
        PG.text(ctx, val(q.plain[k][0]), x1, y, { C, size: 12.5, mono: true, align: 'right', color: C.ink2 }); if (!out) PG.arrow(ctx, x1 + 8, y, Math.max(x1 + 20, x2 - tw(ctx, C, '000 000', 13, true) - 10), y, { color: C.line, lw: 1.4, head: 5 }); PG.text(ctx, out ? 'nothing' : six(q.sent[k][0]), x2, y, { C, size: 13, mono: true, bold: true, align: 'right', color: out ? C.ink2 : C.blue }); ctx.globalAlpha = 1;
        rects.push([0, y - rh / 2, w, rh, { kind: 'c6', id: 'c6' + k, i: k }]);
      }
      const y6 = top + rh * 6; line(ctx, [[8, y6], [w - 8, y6]], C.ink2, 1.2); rects.push([0, y6, w, 2 * rh + 6, { kind: 'sum', id: 'sum' }]);
      const real = q.on.reduce((a, k) => a + Math.round(A.decode(q.plain[k][0]) * 1000), 0); PG.text(ctx, 'sum', 9, y6 + rh * 0.55, { C, size: 12, bold: true }); PG.text(ctx, (real < 0 ? '−' : '') + int(Math.abs(real)), x1, y6 + rh * 0.55, { C, size: 12.5, mono: true, align: 'right', color: C.ink2 }); PG.text(ctx, six(q.total[0]), x2, y6 + rh * 0.55, { C, size: 13, mono: true, bold: true, align: 'right', color: q.ok ? C.good : C.warn });
      PG.text(ctx, q.ok ? (w > 330 ? `last six digits of the sum = ${val(q.total[0])}: the masks are gone` : `= ${val(q.total[0])}: masks gone`) : (w > 330 ? 'masks of client 1 are left over: useless' : 'masks left over: useless'), w - 10, y6 + rh * 1.5, { C, size: 11.5, bold: true, align: 'right', color: q.ok ? C.good : C.warn });
      c.map = { rects };
      c.el.setAttribute('aria-label', `Round ${rC} of run A. Each client’s real update of the slope and the masked number it sends. The sum the server gets is ${q.ok ? `${val(q.total[0])} thousandths, the same as the sum of the real updates` : 'useless, because masks are left over'}. Arrow keys choose a client.`);
    }
    function drawMasks(j) {
      const { c, ctx, w, h, C } = start(j), H = cun.A.hist[rC], q = H.sec, u = st.cu, top = 28, rh = (h - top - 6) / 8, x2 = w - 10, rects = []; title(ctx, C, `How client ${u + 1} hides its number`);
      if (!q) { PG.text(ctx, 'No round yet.', w / 2, h / 2, { C, size: 12, align: 'center', color: C.ink2 }); c.map = { rects }; c.el.setAttribute('aria-label', 'No round yet.'); return; }
      const row = (i, s, n, o) => { const y = top + rh * (i + 0.5); PG.text(ctx, s, o && o.v != null ? 32 : 9, y, { C, size: 11.5, bold: o && o.b, color: o && o.b ? C.ink : C.ink2 }); if (o && o.v != null) who6(ctx, C, o.v, 17, y, 7.5); PG.text(ctx, n, x2, y, { C, size: 13, mono: true, bold: o && o.b, align: 'right', color: o && o.c || C.ink }); };
      const lost = v => st.dr === 'lost' && (v === 0 || u === 0);
      row(0, w > 260 ? 'its own number (secret)' : 'own number', six(q.plain[u][0]), { b: true, c: C.teal });
      [0, 1, 2, 3, 4, 5].filter(v => v !== u).forEach((v, i) => { const pos = u < v, s = pos ? q.pair[u][v][0] : q.pair[v][u][0]; row(i + 1, lost(v) ? (w > 280 ? `shared with ${v + 1}: not cancelled` : 'not cancelled') : w > 332 ? `shared with ${v + 1}: that one ${pos ? 'subtracts' : 'adds'} it` : w > 262 ? `with ${v + 1}, who ${pos ? 'subtracts' : 'adds'} it` : `with ${v + 1}`, (pos ? '+ ' : '− ') + six(s), { v, c: lost(v) ? C.warn : pos ? C.orange : C.slate }); rects.push([0, top + rh * (i + 1), w, rh, { kind: 'pair', id: 'p' + u + v, u, v }]); });
      const y = top + rh * 6; line(ctx, [[8, y], [w - 8, y]], C.ink2, 1.2); row(6, w > 280 ? 'sent: the last six digits' : 'sent', isOut(u) ? 'nothing' : six(q.sent[u][0]), { b: true, c: C.blue }); PG.text(ctx, w > 330 ? 'Click a client in the table to see its masks.' : 'Pick a client in the table.', 9, top + rh * 7.5, { C, size: 11, color: C.ink2 });
      rects.push([0, top, w, rh, { kind: 'c6', id: 'c6' + u, i: u }], [0, y, w, rh, { kind: 'c6', id: 'c6' + u, i: u }]); c.map = { rects };
      c.el.setAttribute('aria-label', `The masks of client ${u + 1} in round ${rC}: one random number shared with each other client, which one of the two adds and the other subtracts. Arrow keys choose another client.`);
    }
    function drawUpdates(j) {
      const { c, ctx, w, h, C } = start(j), H = cun.B.hist[rC], sel = insp.active(); title(ctx, C, w > 330 ? 'Run B: the server sees every update' : 'Run B: every update');
      if (!H.U) { PG.text(ctx, 'No round yet.', w / 2, h / 2, { C, size: 12, align: 'center', color: C.ink2 }); c.map = { hit: [] }; c.el.setAttribute('aria-label', 'No round yet.'); return; }
      const on = H.U.map((_, k) => k).filter(k => !isOut(k)), pts = on.map(k => H.U[k]), mean = A.aggregate('mean', pts), xs = pts.map(p => p[0]).concat(0), ys = pts.map(p => p[1]).concat(0), pad = (a, b) => Math.max(0.02, 0.14 * (b - a)), X0 = Math.min(...xs), X1 = Math.max(...xs), Y0 = Math.min(...ys), Y1 = Math.max(...ys), sp = Math.max(X1 - X0, 0.04), sq = Math.max(Y1 - Y0, 0.04);
      const v0 = PG.view({ x0: X0 - pad(0, sp), x1: X0 + sp + pad(0, sp), y0: Y0 - pad(0, sq), y1: Y0 + sq + pad(0, sq) }, w - 60, h - 86, { equal: false }), v = { X: x => v0.X(x) + 48, Y: y => v0.Y(y) + 50 }, hit = [];
      line(ctx, [[48, v.Y(0)], [w - 12, v.Y(0)]], C.line, 1.2); line(ctx, [[v.X(0), 50], [v.X(0), h - 36]], C.line, 1.2);
      const dg = Math.max(sp, sq) < 0.2 ? 3 : Math.max(sp, sq) < 5 ? 2 : 0; [X0, X0 + sp].forEach((x, i) => PG.text(ctx, F(x, dg), v.X(x), h - 26, { C, size: 11, align: i ? 'right' : 'left', color: C.ink2 })); [Y0, Y0 + sq].forEach(y => PG.text(ctx, F(y, dg), 44, v.Y(y), { C, size: 11, align: 'right', color: C.ink2 }));
      PG.text(ctx, 'change of the slope →', w - 10, h - 10, { C, size: 11, align: 'right', color: C.ink2 }); PG.text(ctx, 'intercept ↑', 6, h - 10, { C, size: 11, color: C.ink2 });
      on.forEach(k => { const x = v.X(H.U[k][0]), y = v.Y(H.U[k][1]); who6(ctx, C, k, x, y, 8); if (sel && sel.kind === 'up' && sel.i === k) { ctx.beginPath(); ctx.arc(x, y, 12, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.stroke(); } hit.push([x, y, { kind: 'up', id: 'up' + k, i: k }]); });
      const cross = (p, col, s) => { const x = v.X(p[0]), y = v.Y(p[1]); [[C.surface, 6], [col, 3]].forEach(([q, lw]) => { line(ctx, [[x - 9, y - 9], [x + 9, y + 9]], q, lw); line(ctx, [[x - 9, y + 9], [x + 9, y - 9]], q, lw); }); hit.push([x, y, { kind: 'agg', id: 'agg' + s, s }]); };
      cross(mean, C.slate, 'mean'); if (st.ru !== 'mean') cross(H.up, C.purple, 'rule');
      let lx = 9; [[C.slate, 'mean']].concat(st.ru === 'mean' ? [] : [[C.purple, ruleName()]]).forEach(([col, s]) => { line(ctx, [[lx, 28], [lx + 9, 37]], col, 3); line(ctx, [[lx, 37], [lx + 9, 28]], col, 3); PG.text(ctx, s, lx + 15, 33, { C, size: 11.5, bold: true }); lx += 28 + tw(ctx, C, s, 11.5) + 4; });
      if (!st.bad || lx + 112 < w) { mark(ctx, lx + 5, 33, 5, 0, C.teal); PG.text(ctx, 'honest', lx + 14, 33, { C, size: 11, color: C.ink2 }); lx += 57; }
      if (st.bad) { mark(ctx, lx + 5, 33, 5, 1, C.rose); PG.text(ctx, 'cheats', lx + 14, 33, { C, size: 11, color: C.ink2 }); }
      c.map = { hit };
      c.el.setAttribute('aria-label', `The updates of round ${rC} in run B, change of slope and intercept: ${on.map(k => `client ${k + 1} ${H.U[k].map(q => F(q, 2)).join(', ')}`).join('; ')}. Their mean is ${mean.map(q => F(q, 2)).join(', ')}, the ${ruleName()} ${H.up.map(z3).join(', ')}. Arrow keys choose a client.`);
    }
    function drawDist(j) {
      const l3 = v => Math.log10(Math.max(1e-3, Math.min(100, v))), g = chart(j, { x1: RC, y0: -3, y1: 2, yt: [[2, '100'], [1, '10'], [0, '1'], [-1, '0.1'], [-2, '0.01'], [-3, '0.001']], xt: [0, RC / 2, RC], xname: 'rounds', title: 'Distance to the best line', kind: 'rc' }), { c, ctx, C, X, Y } = g;
      legend(g, 34, [['A', C.blue, 'secure sum'], ['B', C.purple, ruleName()]]);
      [['B', D11, 1], ['A', [], 0]].forEach(([s, dash, sh]) => { const p = cun[s].hist.slice(0, rC + 1).map((q, r) => [X(r), Y(l3(q.d))]); line(ctx, p, COL(C, s), 2.3, dash); const e = p[p.length - 1]; mark(ctx, e[0], e[1], 4.6, sh, COL(C, s), C.surface, 1.4); });
      cursor(g, 'rc', s => s.r);
      c.el.setAttribute('aria-label', `Distance to the best line for the honest clients against the rounds, on a scale of factors of ten. After round ${rC}: run A ${F(cun.A.hist[rC].d, 3)}, run B ${F(cun.B.hist[rC].d, 3)}. Arrow keys move along the rounds.`);
    }

    /* ---------- the same pictures with every version of a scenario ---------- */
    const at = q => q.R.hist[q.at];
    const castLegend = (g, y, L) => { const w = L.map(q => tw(g.ctx, g.C, q.name, 11) + 22), gap = Math.max(3, Math.min(16, (g.w - 14 - w.reduce((a, b) => a + b, 0)) / Math.max(1, L.length - 1))); let x = 9; L.forEach((q, i) => { mark(g.ctx, x + 6, y, 4.8, q.sh, g.C[q.col]); PG.text(g.ctx, q.name, x + 15, y, { C: g.C, size: 11, bold: q.live }); x += w[i] + gap; }); };
    const castLines = (g, L, pts) => L.slice().sort((a, b) => !!a.live - !!b.live).forEach(q => { const p = pts(q), col = g.C[q.col], e = p[p.length - 1]; line(g.ctx, p, col, q.live ? 3 : 2, q.dash); mark(g.ctx, e[0], e[1], 5, q.sh, col, g.C.surface, 1.4); });
    const SHORT = [['FedProx, ', ''], [' local', ''], ['Nobody, mean', 'Nobody'], ['Trimmed mean', 'Trimmed'], ['Very different', 'Very diff.']], short = (g, L, w) => (L.reduce((t, q) => t + tw(g.ctx, g.C, q.name, 11) + 26, 14) <= w ? L : L.map(q => Object.assign({}, q, { name: SHORT.reduce((n, r) => n.replace(r[0], r[1]), q.name) })));
    function scMaps(j) {
      const { c, ctx, w, h, C } = start(j), L = cast(), s0 = curS(), n = s0.variants.length + (st.sv < 0 ? 1 : 0), cols = w > 520 ? n : 2, rows = Math.ceil(n / cols), sel = insp.active(), cw = w / cols, ch = (h - 42) / rows, s = Math.min(cw - 14, ch - 22), maps = [];
      title(ctx, C, w > 330 ? 'The shared model of every version' : 'The shared models'); let lx = w - (w > 420 ? 196 : 86); CLS.forEach((k, i) => { PG.marker(ctx, lx + 5, 14, 4, i, C[k]); PG.text(ctx, w > 420 ? `class ${i + 1}` : String(i + 1), lx + 13, 14, { C, size: 11, color: C.ink2 }); lx += w > 420 ? 64 : 28; });
      for (let i = 0; i < n; i++) {
        const q = L.find(v => v.i === (i < s0.variants.length ? i : 4)), x = (i % cols) * cw + (cw - s) / 2, y = 26 + Math.floor(i / cols) * ch + 18, v = inBox(x, y, s), name = q ? q.name : s0.variants[i].name;
        mark(ctx, x + 6, y - 9, 4.6, q ? q.sh : i, q ? C[q.col] : C.surface, q ? null : C.line); PG.text(ctx, name, x + 15, y - 9, { C, size: 11.5, bold: !!q, color: q ? C.ink : C.ink2 });
        if (!q) { ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = C.line; ctx.lineWidth = 1.4; rbox(ctx, x, y, s, s, 9); ctx.stroke(); ctx.restore(); PG.text(ctx, 'not run yet', x + s / 2, y + s / 2, { C, size: 11.5, align: 'center', color: C.ink2 }); continue; }
        const H = at(q), T0 = q.live ? D.test : drawn(dataKey(q.q)).D.test; const at1 = wait() ? '–' : pct(H.acc, s > 120 ? 1 : 0); PG.text(ctx, at1, Math.max(x + s, Math.min(((i % cols) + 1) * cw - 4, x + 24 + PG.wide(ctx, name, 11.5, true, C) + PG.wide(ctx, at1, 11.5, true, C, true))), y - 9, { C, size: 11.5, mono: true, align: 'right' });
        ctx.save(); rbox(ctx, x, y, s, s, 9); ctx.clip(); ctx.imageSmoothingEnabled = true; ctx.drawImage(regions(H.w, 90, C), x, y, s, s);
        T0.X.forEach((p, k) => { if (k % 5) return; const ok = A.netClass(H.w, p) === T0.y[k]; PG.marker(ctx, v.X(p[0]), v.Y(p[1]), 2.3, T0.y[k], C[CLS[T0.y[k]]], ok ? C.surface : C.ink, ok ? 0.6 : 1.4); });
        if (sel && sel.kind === 'pt') { ctx.beginPath(); ctx.arc(v.X(sel.x), v.Y(sel.y), 6, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); }
        ctx.restore(); ctx.strokeStyle = C[q.col]; ctx.lineWidth = q.live ? 3 : 1.6; rbox(ctx, x, y, s, s, 9); ctx.stroke(); maps.push([x, y, s, q.i]); if (wait()) PG.waitTag(ctx, s > 210 ? 'Not trained yet: press Train' : 'Press Train', x + s / 2, y + s / 2, C);
      }
      PG.text(ctx, ['New points; strong outline: wrong. Thick frame: the version you chose.', 'Strong outline: wrong. Thick frame: the version you chose.', 'Strong outline: wrong'], w / 2, h - 8, { C, size: 11, align: 'center', color: C.ink2 }); c.map = { maps };
      c.el.setAttribute('aria-label', 'The regions of the three classes in the shared model of every version. ' + L.map(q => `${q.name}: right on ${pct(at(q).acc, 1)} of new points after round ${q.at}`).join('. ') + '. Click a place for the probabilities. Arrow keys move the place.');
    }
    function scCurve(j) {
      const L = cast(), kb = st.x === 'kb', x1 = kb ? Math.max(...L.map(q => q.R.hist[RA].kb)) : RA;
      const g = chart(j, { x0: 0, x1, y0: 0.2, y1: 1, yt: [0.2, 0.4, 0.6, 0.8, 1].map(v => [v, v.toFixed(1)]), xt: [0, x1 / 2, x1], xname: kb ? 'kB sent' : 'rounds', title: g0(j) > 300 ? 'Accuracy on new points' : 'Accuracy', kind: kb ? 'kb' : 'rd' }), { c, ctx, C, X, Y, b } = g;
      castLegend(g, 34, short(g, L, g.w)); if (!wait()) line(ctx, [[b.l, Y(ref.pool.acc)], [b.r, Y(ref.pool.acc)]], C.gold, 3, [2, 5]); tag(g, (b.t + b.b) / 2);
      castLines(g, L, q => q.R.hist.slice(0, q.at + 1).map((r, i) => [X(kb ? r.kb : i), Y(r.acc)])); line(ctx, [[b.r - 116, b.b - 12], [b.r - 98, b.b - 12]], C.gold, 3, [2, 5]); PG.text(ctx, 'all data pooled', b.r - 92, b.b - 12, { C, size: 11, color: C.ink2, halo: true });
      cursor(g, 'rd', s => s.r); cursor(g, 'kb', s => s.kb);
      c.el.setAttribute('aria-label', `Accuracy on new points against ${kb ? 'the traffic in kilobytes' : 'the rounds'}. ${L.map(q => `${q.name}: ${F(at(q).acc, 3)} after round ${q.at}`).join('. ')}.${wait() ? '' : ` Pooled data ${F(ref.pool.acc, 3)}.`} Arrow keys move along the axis.`);
    }
    const g0 = j => cv[j].el.clientWidth;
    function scClass(j) {
      const { c, ctx, w, h, C } = start(j), L = cast(), n = curS().variants.length + (st.sv < 0 ? 1 : 0), b = { l: 36, r: w - 8, t: 30, b: h - 26 }, gw = (b.r - b.l) / 3, bw = Math.min(30, (gw - 12) / n), Y = v => b.b - (b.b - b.t) * v, sel = insp.active(), rects = [];
      title(ctx, C, 'Right for each class');
      [0, 0.5, 1].forEach(v => { line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], PG.rgba(C.line, 0.8), 1); PG.text(ctx, pct(v), b.l - 4, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); });
      CLS.forEach((k, i) => {
        const m = b.l + gw * (i + 0.5), x0 = m - bw * n / 2; if (sel && sel.kind === 'cls' && sel.c === i) { ctx.fillStyle = PG.rgba(C.ink, 0.07); rbox(ctx, m - gw / 2 + 2, b.t - 4, gw - 4, b.b - b.t + 26, 6); ctx.fill(); }
        if (!wait()) L.forEach(q => { const p = q.i === 4 ? n - 1 : q.i, v = perClass(at(q))[i], col = C[q.col], x = x0 + p * bw + 1.5, y = Y(v), W = bw - 3; if (b.b - y > 1) { ctx.fillStyle = PG.rgba(col, q.live ? 0.85 : 0.5); rbox(ctx, x, y, W, b.b - y, 3); ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 1.3; ctx.stroke(); } if (W >= 21) { const inn = v > 0.88; PG.text(ctx, String(Math.round(100 * v)), x + W / 2, inn ? y + 10 : y - 8, { C, size: 11, bold: true, align: 'center', color: inn && q.live ? C.surface : C.ink, halo: !inn }); } });
        PG.marker(ctx, m - 24, b.b + 13, 4, i, C[k]); PG.text(ctx, `class ${i + 1}`, m - 15, b.b + 13, { C, size: 11 }); rects.push([m - gw / 2, b.t - 6, gw, b.b - b.t + 32, { kind: 'cls', id: 'cls' + i, c: i }]);
      });
      c.map = { rects }; tag({ ctx, w, C }, (b.t + b.b) / 2);
      c.el.setAttribute('aria-label', 'Share of new points classified correctly, in percent, for classes 1, 2 and 3. ' + L.map(q => `${q.name}: ${perClass(at(q)).map(v => pct(v)).join(', ')}`).join('. ') + '. Arrow keys choose a class.');
    }
    function plane(ctx, C, w, h, all) {                                // rings of equal shared loss, fitted to the points in `all`
      const xs = all.map(p => p[0]), ys = all.map(p => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), v0 = PG.view({ x0: x0 - 0.18, x1: x1 + 0.22, y0: y0 - 0.22, y1: y1 + 0.22 }, w - 8, h - 74, { equal: false }), v = { X: x => v0.X(x) + 4, Y: y => v0.Y(y) + 50, ix: q => v0.ix(q - 4), iy: q => v0.iy(q - 50), w, h };
      const key = ['sc', w, h, x0, x1, y0, y1, st.h].join(), step = 9; if (!planeC || planeC.key !== key) { const g = []; for (let b = 0; b < Math.ceil(h / step) + 1; b++) for (let a = 0; a < Math.ceil(w / step) + 1; a++) g.push(A.quad(P.pool, [v.ix(a * step), v.iy(b * step)]) - P.pool.min); planeC = { key, g }; }
      ctx.lineWidth = 1; [0.02, 0.1, 0.3, 0.7, 1.3, 2.2, 3.5].forEach((lv, i) => { let n = 0; ctx.strokeStyle = PG.rgba(C.slate, 0.62 - 0.06 * i); PG.contour(ctx, v, () => planeC.g[n++], lv, { step }); }); ctx.fillStyle = PG.rgba(C.surface, 0.92); ctx.fillRect(0, 0, w, 44); ctx.fillRect(0, h - 20, w, 20); return v;
    }
    const mine = L => L.filter(q => q.live || q.q.h === st.h);          // Part B: versions with the same four clients share one plane
    function scPlane(j) {
      const { c, ctx, w, h, C } = start(j), L = mine(cast()), sel = insp.active(), ra = sel && sel.kind === 'rb' ? Math.min(sel.r, rB) : rB, H = bun.A.hist[ra], all = [P.opt].concat(P.clients.map(q => q.opt), ...L.map(q => q.R.hist.map(r => r.w)), H.ys || []), v = plane(ctx, C, w, h, all), hit = [], put = (p, s) => hit.push([v.X(p[0]), v.Y(p[1]), s]);
      P.clients.forEach((q, i) => { mark(ctx, v.X(q.opt[0]), v.Y(q.opt[1]), 6, i, C.surface, C[CLC[i]], 2.2); put(q.opt, { kind: 'co', id: 'co' + i, i }); });
      if (H.paths) H.paths.forEach((p, i) => { const on = sel && sel.kind === 'c4' && sel.i === i, col = C[CLC[i]], e = p[p.length - 1]; line(ctx, p.map(q => [v.X(q[0]), v.Y(q[1])]), PG.rgba(col, on ? 1 : 0.75), on ? 2.8 : 1.5, [3, 3]); mark(ctx, v.X(e[0]), v.Y(e[1]), i === 2 ? 9.5 : 7, i, col, on ? C.ink : C.surface, on ? 2.4 : 1.3); PG.text(ctx, String(i + 1), v.X(e[0]), v.Y(e[1]) + (i === 2 ? 2.5 : 0.5), { C, size: 11, bold: true, align: 'center', color: C.surface }); put(e, { kind: 'c4', id: 'c4' + i, i }); });
      L.slice().sort((a, b) => !!a.live - !!b.live).forEach(q => { const col = C[q.col], N = q.live ? ra : q.at, p = q.R.hist.slice(0, N + 1); line(ctx, p.map(r => [v.X(r.w[0]), v.Y(r.w[1])]), col, q.live ? 3 : 1.8, q.dash); if (q.live) p.forEach((r, k) => { mark(ctx, v.X(r.w[0]), v.Y(r.w[1]), 2.4, 0, col); put(r.w, { kind: 'rb', id: 'rb' + k, r: k }); }); });
      star(ctx, v.X(P.opt[0]), v.Y(P.opt[1]), 9, C.gold, C.ink); put(P.opt, { kind: 'opt', id: 'opt' });
      L.slice().sort((a, b) => !!a.live - !!b.live).forEach(q => { const e = q.R.hist[q.live ? ra : q.at].w; mark(ctx, v.X(e[0]), v.Y(e[1]), q.live ? 6.2 : 5, q.sh, C[q.col], C.ink, 1.5); });
      title(ctx, C, 'Every line is one point here'); castLegend({ ctx, C, w }, 32, short({ ctx, C }, L, w)); PG.text(ctx, w > 330 ? 'slope →   star: best shared line   dashed: client walks' : 'slope →   star: best', 9, h - 9, { C, size: 11, color: C.ink2 }); if (w > 420) PG.text(ctx, 'intercept ↑', w - 8, h - 9, { C, size: 11, align: 'right', color: C.ink2 }); tag({ ctx, w, C }, h - 38);
      c.map = { hit }; c.el.setAttribute('aria-label', 'Plane of slope and intercept with the path of every version. ' + L.map(q => `${q.name} is at ${q.R.hist[q.live ? ra : q.at].w.map(r => F(r, 2)).join(', ')}`).join('. ') + `. The best shared line is at ${P.opt.map(q => F(q, 2)).join(', ')}. Dashed: the local steps of the four clients in the version you chose. Arrow keys step through the rounds.`);
    }
    function scLines(j) {
      const { c, ctx, w, h, C } = start(j), L = mine(cast()), all = [].concat(...P.clients.map(q => q.pts)), xs = all.map(p => p[0]), ys = all.map(p => p[1]), v0 = PG.view({ x0: Math.min(...xs) - 0.15, x1: Math.max(...xs) + 0.15, y0: Math.min(...ys) - 0.3, y1: Math.max(...ys) + 0.3 }, w - 12, h - 50, { equal: false }), v = { X: x => v0.X(x) + 6, Y: y => v0.Y(y) + 44 }, sel = insp.active(), hit = [];
      title(ctx, C, w > 300 ? 'The clients’ data and the shared lines' : 'Data and shared lines'); castLegend({ ctx, C, w: w - 62 }, 32, short({ ctx, C }, L, w - 62)); line(ctx, [[w - 58, 32], [w - 38, 32]], C.gold, 4, [2, 5]); PG.text(ctx, 'best', w - 34, 32, { C, size: 11, color: C.ink2 });
      P.clients.forEach((q, i) => q.pts.forEach(p => { ctx.globalAlpha = !sel || !['c4', 'co'].includes(sel.kind) || sel.i === i ? 0.75 : 0.2; mark(ctx, v.X(p[0]), v.Y(p[1]), 2.7, i, C[CLC[i]]); ctx.globalAlpha = 1; hit.push([v.X(p[0]), v.Y(p[1]), { kind: 'c4', id: 'c4' + i, i }]); }));
      ctx.save(); ctx.beginPath(); ctx.rect(4, 42, w - 8, h - 46); ctx.clip(); const ln = (q, col, lw, dash) => line(ctx, [-9, 9].map(x => [v.X(x), v.Y(q[0] * x + q[1])]), col, lw, dash);
      ln(P.opt, C.gold, 4.5, [2, 5]); L.slice().sort((a, b) => !!a.live - !!b.live).forEach(q => ln(at(q).w, C[q.col], q.live ? 3 : 2, q.dash)); ctx.restore(); c.map = { hit, near: 12 };
      c.el.setAttribute('aria-label', 'The points of the four clients, the best shared line and the shared line of every version. Arrow keys choose a client.');
    }
    function scGap(j) {
      const g = chart(j, { x1: RB, y0: -5, y1: 1, yt: [[0, '1'], [-1, '0.1'], [-2, '0.01'], [-3, '0.001'], [-4, '10⁻⁴'], [-5, '10⁻⁵']], xt: [0, RB / 2, RB], xname: 'rounds', title: 'Loss above the best shared line', kind: 'rb' }), { c, X, Y } = g, L = cast();
      castLegend(g, 34, short(g, L, g.w)); castLines(g, L, q => { const p = []; for (let r = 0; r <= q.at; r++) { const v = Math.max(0, q.R.hist[r].gap); p.push([X(r), Y(lg(v))]); if (v < 1e-5) break; } return p; }); cursor(g, 'rb', s => s.r);
      c.el.setAttribute('aria-label', 'Loss above the best shared line against the rounds, on a scale of factors of ten. ' + L.map(q => `${q.name}: ${small(Math.max(0, at(q).gap))} after round ${q.at}`).join('. ') + '. Arrow keys move along the rounds.');
    }
    function scSettle(j) {
      const L = cast(), top = Math.max(0.01, ...L.map(q => Math.max(...q.R.curve.map(r => r[1])))) * 1.08, yt = [0, 0.05, 0.1, 0.15, 0.2, 0.25].filter(v => v <= top).map(v => [v, v ? v.toFixed(2) : '0']);
      const g = chart(j, { x0: 1, x1: 50, y0: 0, y1: top, yt, xt: [1, 10, 20, 50], xname: 'local steps', title: 'Where it settles after many rounds', kind: 'sl' }), { c, ctx, C, X, Y } = g, one = curS().key === 'drift';
      castLegend(g, 34, short(g, L, g.w)); if (fresh()) { later(g); c.map = null; c.el.setAttribute('aria-label', 'Where each version settles after very many rounds: shown when the first run has ended.'); return; }
      L.slice().sort((a, b) => !!a.live - !!b.live).forEach(q => { line(ctx, q.R.curve.map(([e, v]) => [X(e), Y(v)]), one ? C.slate : C[q.col], one ? 2 : q.live ? 3 : 2, one ? [] : q.dash); }); L.forEach(q => { const e = q.live ? st.b.A.steps : q.q.sa; mark(ctx, X(e), Y(q.R.fixGap), q.live ? 7 : 5.4, q.sh, C[q.col], C.ink, 1.6); });
      cursor(g, 'sl', s => s.e); c.el.setAttribute('aria-label', 'Loss above the best shared line after very many rounds, for 1 to 50 local steps. ' + L.map(q => `${q.name}: ${small(q.R.fixGap)}`).join('. ') + '. Arrow keys change the number of steps.');
    }
    function scDist(j) {
      const l3 = v => Math.log10(Math.max(1e-3, Math.min(100, v))), g = chart(j, { x1: RC, y0: -3, y1: 2, yt: [[2, '100'], [1, '10'], [0, '1'], [-1, '0.1'], [-2, '0.01'], [-3, '0.001']], xt: [0, RC / 2, RC], xname: 'rounds', title: 'Distance to the best line', kind: 'rc' }), { c, X, Y } = g, L = cast();
      castLegend(g, 34, short(g, L, g.w)); castLines(g, L, q => q.R.hist.slice(0, q.at + 1).map((r, i) => [X(i), Y(l3(r.d))])); cursor(g, 'rc', s => s.r);
      c.el.setAttribute('aria-label', 'Distance to the best line for the honest clients against the rounds, on a scale of factors of ten. ' + L.map(q => `${q.name}: ${F(at(q).d, 3)} after round ${q.at}`).join('. ') + '. Arrow keys move along the rounds.');
    }
    // the Inspector for these pictures: one row per version instead of A / B
    function scIdle() {
      const s = curS(), L = cast(), v = st.sv >= 0 ? s.variants[st.sv] : null, row = q => (wait() ? 'not run yet' : s.part === 'A' ? F(at(q).acc, 3) : s.part === 'B' ? small(Math.max(0, at(q).gap)) : ran(at(q)) ? 'ran away' : F(at(q).d, 3)), o = st[s.part === 'A' ? 'a' : 'b'].A;
      return { kicker: `Scenario · ${s.name}`, title: v ? v.name : 'Your own settings', color: C0(v ? PG.SCN_COL[st.sv] : 'rose'), body: `${fresh() ? 'Not trained yet: guess how it will end, then press Train.' : v ? v.see : 'You changed a setting. Compare your run with the versions.'} ${{ A: 'The rows give the share of new points that each version gets right.', B: 'The rows give the loss above that of the best shared line.', C: 'The rows give the distance to the best line for the honest clients.' }[s.part]}`,
        tex: s.part === 'C' ? (s.ab === 'A' ? '\\sum_u \\Bigl(x_u + \\sum_{v \\ne u} m_{uv}\\Bigr) = \\sum_u x_u' : null) : STEP[o.alg], rows: s.variants.map((v, i) => { const q = L.find(r => r.i === i); return [v.name, q ? row(q) : 'not run yet']; }).concat(L.filter(q => q.i === 4).map(q => [q.name, row(q)]), s.part === 'A' ? [['all data in one place', wait() ? '–' : F(ref.pool.acc, 3)], ['each client alone', wait() ? '–' : F(ref.alone.hist[RA].acc, 3) + ' on average']] : []), foot: L.length < s.variants.length ? 'Compare all adds the versions that are missing.' : 'Click a place, a client or a round in the pictures.' };
    }
    function scExplain(s) {
      const L = cast(), row = f => L.map(q => [q.name, f(q)]), upto = (q, r) => q.R.hist[Math.min(r, q.at)];
      if (s.kind === 'pt') { const p = L.map(q => A.netProbs(at(q).w, [s.x, s.y])), top = q => q.indexOf(Math.max(...q)); return { kicker: 'One place on the maps', title: `At (${F(s.x, 2)}, ${F(s.y, 2)})`, color: C0(CLS[top(p[0])]), body: p.every(q => top(q) === top(p[0])) ? `All of them say class ${top(p[0]) + 1} here.` : 'The versions disagree here.', tex: 'p = \\operatorname{softmax}\\bigl(V \\tanh(Wx + b) + d\\bigr)', rows: L.map((q, i) => [q.name, `class ${top(p[i]) + 1}, ${pct(Math.max(...p[i]), 1)} sure`]) }; }
      if (s.kind === 'cls') { const has = D.clients.filter(q => q.count[s.c] > 0).length; return { kicker: 'One class', title: `Class ${s.c + 1}`, color: C0(CLS[s.c]), body: `In the version you chose, ${has} of the 8 clients have points of this class. A client without a class learns to stop predicting it. If such clients dominate a round, the shared model forgets the class too.`, rows: row(q => pct(perClass(at(q))[s.c], 1)) }; }
      if (s.kind === 'rd') { const r = Math.min(s.r, rA), H = run.A.hist[r]; return { kicker: 'All versions', title: r ? `After round ${r}` : 'Before the first round', color: C0('blue'), body: 'Accuracy on new points in this round.' + (r ? ` In the version you chose, ${H.S.length === 8 ? 'all clients took part' : `client${H.S.length > 1 ? 's' : ''} ${H.S.map(k => k + 1).join(' and ')} took part`}.` : ''), rows: row(q => F(upto(q, r).acc, 3)).concat(r ? [['drift, chosen version', F(H.drift, 2)], ['kB sent so far', int(H.kb)]] : []), foot: 'Drift: the average distance between the local models and the new shared model.' }; }
      if (s.kind === 'kb') return { kicker: 'The same traffic', title: `${int(s.kb)} kB sent`, color: C0('gold'), body: 'Phones upload slowly, so traffic often matters more than rounds. SCAFFOLD sends a second list of numbers in both directions.', tex: `\\text{kB per round} = \\text{lists}\\cdot m \\cdot ${A.P} \\cdot 4 / 1000`, rows: L.map(q => { const r = Math.min(q.at, Math.floor(s.kb / q.R.hist[1].kb + 1e-6)); return [`${q.name}, round ${r}`, F(q.R.hist[r].acc, 3)]; }), foot: 'm: clients per round. Lists: 2 (weights down and up), 4 for SCAFFOLD.' };
      if (s.kind === 'rb') { const r = Math.min(s.r, rB); return { kicker: 'All versions', title: r ? `After round ${r}` : 'Before the first round', color: C0('blue'), body: r ? 'A path that stops away from the star has settled in the wrong place. The local walks still go on: they just cancel in the average.' : 'All start from the same line.', rows: row(q => small(Math.max(0, upto(q, r).gap))), foot: 'Loss above that of the best shared line.' }; }
      if (s.kind === 'sl') return { kicker: 'After very many rounds', title: `${pl(s.e, 'local step')} per round`, color: C0('teal'), body: 'Each method is followed to the point that a round no longer moves. It is worked out from an equation, not by training.', tex: 'w = Tw + t \\;\\Rightarrow\\; w = (I - T)^{-1} t', rows: (curS().key === 'drift' ? L.filter(q => q.live).map(q => [ALG[st.b.A.alg], small(q.R.curve[s.e - 1][1])]) : row(q => small(q.R.curve[s.e - 1][1]))), foot: 'Loss above that of the best shared line.' };
      if (s.kind === 'rc') { const r = Math.min(s.r, rC); return { kicker: 'All versions', title: r ? `After round ${r}` : 'Before the first round', color: C0('blue'), body: 'A model that has run away is stopped once one of its numbers passes 20.', rows: row(q => F(upto(q, r).d, 3)), foot: 'Distance to the best line for the honest clients.' }; }
      return null;
    }

    /* ---------- picking ---------- */
    function pick(j, p) {
      const m = cv[j] && cv[j].map; if (!m) return null; const at = r => p.x >= r[0] && p.x < r[0] + r[2] && p.y >= r[1] && p.y < r[1] + r[3];
      if (m.maps) { const q = m.maps.find(([x, y, s]) => at([x, y, s, s])); if (!q) return null; const x = Math.round(20 * (BOX.x0 + (p.x - q[0]) / q[2] * 5.5)) / 20, y = Math.round(20 * (BOX.y1 - (p.y - q[1]) / q[2] * 5.5)) / 20; return { kind: 'pt', id: x + '_' + y, x, y }; }
      if (m.rects) { const q = m.rects.find(at); return q ? q[4] : null; }
      if (m.hit) { let best = null, bd = m.near || 14; m.hit.forEach(q => { const d = Math.hypot(q[0] - p.x, q[1] - p.y); if (d < bd) { bd = d; best = q[2]; } }); return best; }
      if (!m.b) return null; const u = (p.x - m.b.l) / (m.b.r - m.b.l); if (u < -0.02 || u > 1.02 || p.y < m.b.t - 6 || p.y > m.b.b + 18) return null;
      const x = m.x0 + Math.max(0, Math.min(1, u)) * (m.x1 - m.x0);
      if (m.kind === 'kb') return { kind: 'kb', id: 'kb' + Math.round(x), kb: Math.round(x) };
      if (m.kind === 'sl') return { kind: 'sl', id: 'sl' + Math.round(x), e: Math.round(x) };
      const r = Math.min(Math.round(x), m.kind === 'rd' ? rA : m.kind === 'rb' ? rB : rC); return { kind: m.kind, id: m.kind + r, r };
    }
    function onKey(j, e) {
      const d = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key]; if (d == null && e.key !== 'Enter') return;
      if (sdOn()) { e.preventDefault(); sdKey(j, d || 0, e.key); return; }
      e.preventDefault(); const a = insp.pinned, dd = d || 0, cyc = (at, n) => ((at + dd) % n + n) % n, lim = (v, lo, hi) => Math.max(lo, Math.min(hi, v)), go = s => { choose(s); insp.pin(s); };
      const rounds = (kind, now) => { const r = a && a.kind === kind ? lim(a.r + dd, 0, now) : now; go({ kind, id: kind + r, r }); };
      if (st.part === 'A') {
        if (j === 0) { const q = a && a.kind === 'pt' ? a : { x: 0, y: 0 }, x = lim(Math.round(20 * q.x + (e.key === 'ArrowRight' ? 4 : e.key === 'ArrowLeft' ? -4 : 0)) / 20, -2.7, 2.7), y = lim(Math.round(20 * q.y + (e.key === 'ArrowUp' ? 4 : e.key === 'ArrowDown' ? -4 : 0)) / 20, -2.7, 2.7); go({ kind: 'pt', id: x + '_' + y, x, y }); }
        else if (j === 1) { const i = a && a.kind === 'cl8' ? cyc(a.i, 8) : st.cl; go({ kind: 'cl8', id: 'cl' + i, i }); }
        else if (j === 2 && st.x === 'kb') { const x1 = cv[2].map.x1, kb = Math.round(a && a.kind === 'kb' ? lim(a.kb + dd * x1 / 60, 0, x1) : x1 / 2); go({ kind: 'kb', id: 'kb' + kb, kb }); }
        else if (j === 2) rounds('rd', rA); else { const i = a && a.kind === 'cls' ? cyc(a.c, 3) : 0; go({ kind: 'cls', id: 'cls' + i, c: i }); }
      } else if (st.part === 'B') {
        if (j === 1) { const i = a && a.kind === 'c4' ? cyc(a.i, 4) : 0; go({ kind: 'c4', id: 'c4' + i, i }); }
        else if (j === 3) { if (fresh()) return; const x = a && a.kind === 'sl' ? lim(a.e + dd, 1, 50) : st.b.A.steps; go({ kind: 'sl', id: 'sl' + x, e: x }); } else rounds('rb', rB);
      } else if (j < 2) { const i = a && a.kind === 'c6' ? cyc(a.i, 6) : st.cu; go({ kind: 'c6', id: 'c6' + i, i }); }
      else if (j === 2) { const i = a && a.kind === 'up' ? cyc(a.i, 6) : st.dr === 'no' ? 0 : 1, k = isOut(i) ? cyc(i, 6) : i; go({ kind: 'up', id: 'up' + k, i: k }); } else rounds('rc', rC);
      drawAll();
    }

    /* ---------- Inspector ---------- */
    const STEP = { avg: 'w_k \\leftarrow w_k - \\eta\\,\\nabla F_k(w_k)', prox: 'w_k \\leftarrow w_k - \\eta\\,[\\nabla F_k(w_k) + \\mu\\,(w_k - w)]', scaf: 'w_k \\leftarrow w_k - \\eta\\,[\\nabla F_k(w_k) - c_k + c]', mom: 'v \\leftarrow \\beta v + \\Delta, \\qquad w \\leftarrow w + v' };
    ensure();
    const insp = PG.inspector(L.insp, { explain, idle, onPin: () => drawAll() });
    function idle() {
      if (sdOn()) return sdReady ? sdIdle() : null;
      if (solo()) return sdReady ? scIdle() : null;
      if (st.part === 'A') return { kicker: 'Part A · train together', title: 'One model, and nobody shares data', color: C0('blue'),
        body: 'In every <b>round</b> the server sends the shared weights out. Each <b>client</b> takes a few gradient steps on its own points and sends its weights back; the server averages them. That is <b>federated averaging (FedAvg)</b>. When clients hold different classes, their local models pull apart. <b>FedProx</b> adds a pull back to the shared model, <b>SCAFFOLD</b> (stochastic controlled averaging) corrects every local step, and <b>FedAvgM</b> gives the server momentum.',
        tex: 'w_{\\text{new}} = \\sum_{k \\in S} \\frac{n_k}{\\sum_{j \\in S} n_j}\\; w_k', rows: [['weights and biases', A.P], ['sent per client and round', `${T(A.P * 4 * 2 / 1000, 3)} kB (SCAFFOLD: ${T(A.P * 4 * 4 / 1000, 3)})`], ['each client alone', wait() ? 'not trained yet' : F(ref.alone.hist[RA].acc, 3) + ' on average']], foot: 'S: the clients that take part in this round. Hover or click a client, a place on the map, a class or a round. Esc clears a pinned card.' };
      if (st.part === 'B') return { kicker: 'Part B · client drift', title: 'Many local steps, wrong place', color: C0('teal'),
        body: 'Each client fits a line to its own points. A line is two numbers, so it is one point in the plane, and the rings join lines with the same shared loss. In a round every client walks from the shared point towards <b>its own</b> best line. The average of the four ends is the new shared point. With one local step this is plain gradient descent. With many, it can settle in the wrong place: <b>client drift</b>.',
        tex: ['A', 'B'].map(s => `\\text{${s}: } ${STEP[st.b[s].alg]}`), rows: ['A', 'B'].map(s => [`${s} settles above the best loss by`, fresh() ? '–' : small(bun[s].fixGap)]), foot: 'Hover or click a client, a round, or a number of local steps.' };
      return { kicker: 'Part C · hide or check', title: 'Privacy and safety pull apart', color: C0('purple'),
        body: 'An update can give data away, so run A hides each one: every pair of clients shares a random number that one adds and the other subtracts. The server sees only noise, yet the sum is right (<b>secure aggregation</b>). Run B wants to catch cheaters, so it looks at every update and takes the median or a trimmed mean. That needs the very numbers run A hides.',
        tex: '\\sum_u \\Bigl(x_u + \\sum_{v \\ne u} m_{uv}\\Bigr) = \\sum_u x_u, \\qquad m_{uv} = -m_{vu}', rows: [['distance A / B', wait() ? 'not run yet' : `${F(cun.A.hist[rC].d, 3)} / ${F(cun.B.hist[rC].d, 3)}`], ['cheating clients', st.bad ? `${st.bad} of 6` : 'none']], foot: 'Hover or click a client, a mask, an update, or a round.' };
    }
    function explain(s) { if (sdOn()) return sdExplain(s) || idle(); if (s.kind === 'box') return boxCard(s.id); if (solo()) { const q = scExplain(s); if (q) return q; } return ({ A: explainA, B: explainB, C: explainC }[st.part])(s) || idle(); }
    function explainA(s) {
      if (s.kind === 'cl8') {
        const q = D.clients[s.i], H = run[st.sh].hist[rA], i = H.S.indexOf(s.i), o = st.a[st.sh], base = { kicker: `Client ${s.i + 1}${rA ? ` · ${solo() ? '' : `run ${st.sh}, `}round ${rA}` : ''}`, title: `${pl(q.n, 'point')}: ${q.count.map((n, c) => `${n} of class ${c + 1}`).join(', ')}`, color: C0(CLS[q.count.indexOf(Math.max(...q.count))]) };
        const mix = [['class shares drawn', q.q.map(v => pct(v)).join(' / ')]];
        if (!rA) return Object.assign(base, { body: 'The points stay with this client. The colored regions appear once it has trained.', rows: mix });
        if (i < 0) return Object.assign(base, { body: `This client was not among the ${o.m} drawn for this round. It received nothing and sent nothing.`, rows: mix });
        const y = H.ws[i], a = A.netAcc(y, D.test), own = A.netAcc(y, q);
        return Object.assign(base, { body: `It started from the shared model of round ${rA - 1} and took ${pl(o.steps, 'step')} on its own points. Its local model is right on ${pct(own, 1)} of its own points and on ${pct(a, 1)} of new points from everybody. The new shared model is right on ${pct(H.acc, 1)}.`, tex: [STEP[o.alg === 'mom' ? 'avg' : o.alg], `\\text{weight in the average} = \\frac{${q.n}}{${H.S.reduce((t, k) => t + D.sizes[k], 0)}} = ${T(H.lam[i], 3)}`],
          rows: mix.concat([['distance to the new shared model', F(A.dist(y, H.w), 3)], ['drift, weighted average of all', F(H.drift, 3)]]) });
      }
      if (s.kind === 'pt') { const pr = ab => A.netProbs(run[ab].hist[rA].w, [s.x, s.y]), a = pr('A'), b = pr('B'), top = p => p.indexOf(Math.max(...p)) + 1; return { kicker: 'One place on the map', title: `At (${F(s.x, 2)}, ${F(s.y, 2)})`, color: C0(CLS[top(b) - 1]), body: `Run A says class ${top(a)}, run B says class ${top(b)}. The network turns the two coordinates into three scores, and softmax turns the scores into probabilities.`, tex: 'p = \\operatorname{softmax}\\bigl(V \\tanh(Wx + b) + d\\bigr)', rows: [0, 1, 2].map(c => [`class ${c + 1}: A / B`, `${pct(a[c], 1)} / ${pct(b[c], 1)}`]) }; }
      if (s.kind === 'cls') { const a = perClass(run.A.hist[rA]), b = perClass(run.B.hist[rA]), has = D.clients.filter(q => q.count[s.c] > 0).length, tot = D.clients.reduce((t, q) => t + q.count[s.c], 0); return { kicker: 'One class', title: `Class ${s.c + 1}: A ${pct(a[s.c], 1)}, B ${pct(b[s.c], 1)}`, color: C0(CLS[s.c]), body: `${has} of the 8 clients have points of this class, ${tot} of ${D.n} in all. A client without a class learns to stop predicting it. If such clients dominate a round, the shared model forgets the class too.`, rows: [['test points of this class', 200], ['right in A / B', `${Math.round(200 * a[s.c])} / ${Math.round(200 * b[s.c])}`]] }; }
      if (s.kind === 'rd') { const r = Math.min(s.r, rA), a = run.A.hist[r], b = run.B.hist[r], row = (n, f) => [n, `${f(a)} / ${f(b)}`], who = q => (q.S.length === 8 ? 'all' : q.S.map(k => k + 1).join(', ')); return { kicker: 'Both runs', title: r ? `After round ${r}` : 'Before the first round', color: C0('blue'), body: r ? 'A round is one trip of the weights to the clients and back.' : 'Both runs start from the same random network.', rows: [row('A / B: accuracy', q => F(q.acc, 3)), row('loss on all clients’ points', q => F(q.loss, 3))].concat(r ? [row('clients that took part', who), row('drift', q => F(q.drift, 2)), row('sent so far, kB', q => int(q.kb))] : []), foot: 'Drift: the average distance between the local models and the new shared model.' }; }
      if (s.kind === 'kb') { const at = ab => { const H = run[ab].hist, per = H[1].kb, r = Math.min(fresh() ? rA : RA, Math.floor(s.kb / per + 1e-6)); return [r, H[r], per]; }, a = at('A'), b = at('B'); return { kicker: 'The same traffic', title: `${int(s.kb)} kB sent`, color: C0('gold'), body: 'Phones upload slowly, so traffic often matters more than rounds. SCAFFOLD sends a second list of numbers, the corrections, in both directions.', tex: `\\text{kB per round} = \\text{lists}\\cdot m \\cdot ${A.P} \\cdot 4 / 1000`, rows: [['A / B: round reached', `${a[0]} / ${b[0]}`], ['accuracy there', `${F(a[1].acc, 3)} / ${F(b[1].acc, 3)}`], ['kB per round', `${F(a[2], 1)} / ${F(b[2], 1)}`]], foot: 'm: clients per round. Lists: 2 (weights down and up), 4 for SCAFFOLD. Each number takes 4 bytes.' }; }
      return null;
    }
    // what pushes the local step of client i at the shared point of round r in run s
    const forces = (s, i, r) => { const H = bun[s].hist[Math.max(1, r)], w = H.from, g = A.quadGrad(P.clients[i], w), c = [0, 1].map(k => H.c[k] - H.ci[i][k]); return { w, g, c, H }; };
    function explainB(s) {
      if (s.kind === 'c4') {
        const q = P.clients[s.i], o = st.b[st.bs], H = bun[st.bs].hist[rB], base = { kicker: `Client ${s.i + 1}${rB ? ` · ${solo() ? '' : `run ${st.bs}, `}round ${rB}` : ''}`, title: `${q.n} points, own best line ${F(q.opt[0], 2)}x ${q.opt[1] < 0 ? '−' : '+'} ${F(Math.abs(q.opt[1]), 2)}`, color: C0(CLC[s.i]) };
        if (!rB) return Object.assign(base, { body: 'No round yet. Press Train or Step.' });
        const f = forces(st.bs, s.i, rB), y = H.ys[s.i], rows = [['starts at', `(${f.w.map(v => F(v, 3)).join(', ')})`], [`after ${pl(o.steps, 'step')}`, `(${y.map(v => F(v, 3)).join(', ')})`], ['its own gradient at the start', `(${f.g.map(v => F(v, 3)).join(', ')})`]];
        if (o.alg === 'scaf') rows.push(['correction c − cₖ', `(${f.c.map(v => F(v, 3)).join(', ')})`], ['sum: the step it takes', `(${f.g.map((v, k) => F(v + f.c[k], 3)).join(', ')})`]);
        return Object.assign(base, { body: o.alg === 'scaf' ? 'SCAFFOLD remembers for each client how its gradient differs from the average one, and takes that difference out of every step. All clients then walk in nearly the same direction.' : o.alg === 'prox' ? `FedProx adds a pull of strength μ = ${o.mu} back to the starting point, so the client cannot walk far. It walks less, in every direction.` : 'Plain local steps lead to the client’s own best line. The more steps, the closer it gets, and the less the average means.', tex: STEP[o.alg], rows });
      }
      if (s.kind === 'co') { const q = P.clients[s.i]; return { kicker: `Client ${s.i + 1}`, title: 'The best line for this client alone', color: C0(CLC[s.i]), body: 'Least squares on this client’s points only. Local steps without a correction walk here.', tex: `H_{${s.i + 1}}\\, w = b_{${s.i + 1}} \\;\\Rightarrow\\; w = ${PG.tex.row(q.opt, 3)}`, rows: [['curvature H', q.H.map(r => r.map(v => F(v, 2)).join(' ')).join(' ; ')]], foot: 'The clients measure at different places x, so the loss of each is steep in a different direction.' }; }
      if (s.kind === 'opt') return { kicker: 'Reference', title: 'The best shared line', color: C0('gold'), body: 'Least squares on all points in one place. It is <b>not</b> the average of the four clients’ best lines: clients whose points are spread out say more about the slope.', tex: `w^* = ${PG.tex.row(P.opt, 3)}`, rows: [['average of the clients’ best lines', `(${[0, 1].map(j => F(P.clients.reduce((t, q, k) => t + P.lam[k] * q.opt[j], 0), 3)).join(', ')})`], ['loss there', F(P.pool.min, 4)]] };
      if (s.kind === 'rb') { const r = Math.min(s.r, rB), a = bun.A.hist[r], b = bun.B.hist[r], row = (n, f) => [n, `${f(a)} / ${f(b)}`]; return { kicker: 'Both runs', title: r ? `After round ${r}` : 'Before the first round', color: C0('blue'), body: r ? 'When a path stops away from the star, the local walks still go on: they just cancel in the average.' : 'Both runs start from the same line.', rows: [row('A / B: loss above the best', q => small(Math.max(0, q.gap))), row('distance to the best line', q => F(q.d, 3))].concat(r ? [row('client drift', q => F(q.drift, 3))] : []).concat([['shared line A', `(${a.w.map(v => F(v, 3)).join(', ')})`], ['shared line B', `(${b.w.map(v => F(v, 3)).join(', ')})`]]) }; }
      if (s.kind === 'sl') { const a = bun.A.curve[s.e - 1][1], b = bun.B.curve[s.e - 1][1]; return { kicker: 'After very many rounds', title: `${pl(s.e, 'local step')} per round`, color: C0('teal'), body: 'One round turns the shared point w into Tw + t. The run settles at the point that a round does not move. It is computed here from that equation, not by training.', tex: 'w = Tw + t \\;\\Rightarrow\\; w = (I - T)^{-1} t', rows: [['A settles above the best by', small(a)], ['B settles above the best by', small(b)]], foot: 'With one local step, T comes from pooled gradient descent, so the settling point is the best line.' }; }
      return null;
    }
    function explainC(s) {
      const H = cun.A.hist[rC], q = H.sec, G = cun.B.hist[rC]; if (!q) return idle(); const dec = v => F(A.decode(v), 3);
      if (s.kind === 'c6') { const u = s.i; if (isOut(u)) return { kicker: 'Client 1 · run A', title: 'It went silent', color: C0('slate'), body: st.dr === 'rec' ? 'It agreed on masks with the others and then dropped out. The others tell the server which numbers they shared with it, and the server takes them out of the sum. Its own update is lost for this round, but nobody else’s is revealed.' : 'It agreed on masks with the others and then dropped out. Its five partners still added or subtracted their half, so five random numbers stay in the sum.', rows: [['left over in the sum (slope)', six(q.left[0])], ['the round', st.dr === 'rec' ? 'saved' : 'thrown away']] };
        return { kicker: `Client ${u + 1} · run A, round ${rC}`, title: isBad(u) ? 'A cheater, and nobody can tell' : 'An honest client', color: C0(isBad(u) ? 'rose' : 'teal'), body: `Its update of the slope is ${F(H.U[u][0], 3)}. It multiplies by 1,000, rounds, adds its five masks and keeps the last six digits.${isBad(u) ? ' The masked number of a cheater looks as random as any other.' : ' Every six-digit number is equally likely, so the server learns nothing from it alone.'}`,
          tex: [`${q.plain[u][0]} + ${q.mask[u][0]} \\equiv ${q.sent[u][0]} \\pmod{1{,}000{,}000}`], rows: [['update (slope, intercept)', `(${H.U[u].map(v => F(v, 3)).join(', ')})`], ['sent', q.sent[u].map(six).join(', ')]], foot: `A negative number −x is written as 1,000,000 − x.` }; }
      if (s.kind === 'pair') { const lo = Math.min(s.u, s.v), hi = Math.max(s.u, s.v), m = q.pair[lo][hi][0]; return { kicker: 'One shared mask', title: `Clients ${lo + 1} and ${hi + 1}`, color: C0('orange'), body: `Only these two know the number ${six(m)}. Client ${lo + 1} adds it and client ${hi + 1} subtracts it. In the sum it cancels${st.dr === 'lost' && lo === 0 ? ', but only if both answer: client 1 did not' : ''}.`, tex: `+${m} - ${m} = 0`, foot: 'Real systems do not send the numbers. The two clients agree on a short secret key and each computes the same random numbers from it.' }; }
      if (s.kind === 'sum') return { kicker: `Run A · round ${rC}`, title: q.ok ? 'The sum is right' : 'The sum is useless', color: C0(q.ok ? 'green' : 'rose'), body: q.ok ? 'All masks cancel, so the last six digits of the sum of the sent numbers are those of the sum of the real updates. Dividing by the number of clients gives the mean, and the mean is all the server can compute.' : 'The masks shared with client 1 have no partner. The server throws the round away and the model stays where it was.', tex: [`${q.on.map(k => q.sent[k][0]).join(' + ')} \\equiv ${q.raw[0]}`].concat(st.dr === 'rec' ? [`${q.raw[0]} - ${q.left[0]} \\equiv ${q.total[0]}`] : []), rows: q.ok ? [['mean update (slope, intercept)', `(${q.mean.map(z3).join(', ')})`], ['from the slope sum', `${dec(q.total[0])} / ${q.on.length}`]] : [], foot: 'Every client counts the same here. With weights by data size, each client multiplies its update by its size first.' };
      if (s.kind === 'up') { const u = G.U[s.i]; return { kicker: `Client ${s.i + 1} · run B, round ${rC}`, title: isBad(s.i) ? `Cheats: ${A.ATTACKS[st.kd].toLowerCase()}` : 'An honest update', color: C0(isBad(s.i) ? 'rose' : 'teal'), body: isBad(s.i) ? (st.kd === 'flip' ? 'It trains honestly and then sends the opposite, three times as long.' : st.kd === 'push' ? 'It always sends the same large change, whatever its data says.' : 'It stays just inside the spread of the honest updates, so no rule can tell it from a client with unusual data.') : 'What this client learned in five local steps on its own points. The server can read it, and so could learn something about the data.', rows: [['sends (slope, intercept)', `(${u.map(v => F(v, 3)).join(', ')})`]].concat(isBad(s.i) ? [['honest would be', `(${G.honest[s.i].map(v => F(v, 3)).join(', ')})`]] : []) }; }
      if (s.kind === 'agg') { const on = [0, 1, 2, 3, 4, 5].filter(k => !isOut(k)), v = on.map(k => G.U[k][0]).sort((a, b) => a - b), mean = s.s === 'mean', cut = st.ru === 'trim' && !mean ? Math.min(st.cut, Math.ceil(v.length / 2) - 1) : 0, r = A.aggregate(mean ? 'mean' : st.ru, on.map(k => G.U[k]), st.cut);
        return { kicker: `Run B · round ${rC}`, title: mean ? 'The mean of all updates' : `The ${ruleName()}`, color: C0(mean ? 'slate' : 'purple'), body: mean ? 'One single client can move the mean as far as it likes.' : `Worked out for each weight on its own: sort the numbers, then ${st.ru === 'median' ? 'take the middle' : `drop ${cut} at each end and average the rest`}. It holds as long as the cheaters are ${st.ru === 'median' ? 'fewer than half' : 'no more than the number cut on each side'}.`, tex: `\\text{slope, sorted: } ${v.map((x, i) => (cut && (i < cut || i >= v.length - cut) ? `\\cancel{${T(x, 2)}}` : T(x, 2))).join(',\\ ')}`.replace(/\\cancel\{([^}]*)\}/g, '[$1]'), rows: [['result (slope, intercept)', `(${r.map(z3).join(', ')})`]], foot: cut ? 'Numbers in brackets are left out.' : 'With an even number of values the median is the mean of the two in the middle.' }; }
      if (s.kind === 'rc') { const r = Math.min(s.r, rC), a = cun.A.hist[r], b = cun.B.hist[r]; return { kicker: 'Both runs', title: r ? `After round ${r}` : 'Before the first round', color: C0('blue'), body: ran(a) || ran(b) ? 'A model that has run away is stopped once one of its numbers passes 20.' : 'The target is the best line for the honest clients’ points together.', rows: [['distance A / B', `${F(a.d, 3)} / ${F(b.d, 3)}`], ['line A', `(${a.w.map(v => F(v, 3)).join(', ')})`], ['line B', `(${b.w.map(v => F(v, 3)).join(', ')})`], ['best line', `(${cun.A.target.map(v => F(v, 3)).join(', ')})`]] }; }
      return null;
    }

    /* ---------- Inside the math ---------- */
    const ORD = { A: ['global', 'pick', 'data', 'local', 'model', 'avg', 'new', 'acc', 'cost'], B: ['start', 'grad', 'corr', 'step', 'end', 'avg', 'gap'], C: ['upd', 'code', 'mask', 'sent', 'sum', 'mean', 'all', 'sort', 'rule', 'dist'] };
    const firstIn = () => { const H = run[st.sh].hist[Math.max(1, rA)]; return H.S.includes(st.cl) ? st.cl : H.S[0]; };
    function paintDiag() {
      if (!diag) return; if (st.mx === 'guess') { paintGuess(); return; } if (sdOn()) { sdTable(); return; }
      const ord = ORD[st.part], sel = insp.pinned && insp.pinned.kind === 'box' ? 'fd' + insp.pinned.id : null, dim = new Set(st.rev >= 0 ? ord.slice(st.rev + 1) : []), G = PG.dg({ sel, dim, prefix: 'fd' }); let s = '', label = '', foot = '';
      const N = G.node, E = (a, b, c, d) => G.edge(a, b, c, d, true), p2 = v => `(${v.map(x => F(x, 2)).join(', ')})`;
      if (st.part === 'A') {
        const r = Math.max(1, rA), H = run[st.sh].hist[r], o = st.a[st.sh], k = firstIn(), i = H.S.indexOf(k), q = D.clients[k];
        s += E(112, 110, 130, 50) + E(112, 110, 130, 166) + E(238, 50, 256, 110) + E(238, 166, 256, 110) + E(372, 110, 390, 50) + E(372, 110, 390, 166) + `<path class="pg-e lit" d="M444 74 L444 142"/>` + E(498, 166, 516, 166) + `<path class="pg-e lit" d="M571 142 L571 74"/>`;
        s += N('global', 4, 86, 108, 48, 'slate', 'shared model', `round ${r - 1}`) + N('pick', 130, 26, 108, 48, 'gold', 'pick clients', `${o.m} of 8`) + N('data', 130, 142, 108, 48, 'teal', `data of client ${k + 1}`, q.count.join(' / ')) + N('local', 256, 86, 116, 48, 'orange', pl(o.steps, 'local step'), ALG[o.alg]) + N('model', 390, 26, 108, 48, 'orange', `model ${k + 1}`, `alone ${F(A.netAcc(H.ws[i], D.test), 3)}`) + N('avg', 390, 142, 108, 48, COL({ blue: 'blue', purple: 'purple' }, st.sh), 'average', `client ${k + 1}: ${pct(H.lam[i], 1)}`) + N('new', 516, 142, 110, 48, 'purple', 'new shared', `round ${r}`) + N('acc', 516, 26, 110, 48, 'green', 'accuracy', F(H.acc, 3)) + N('cost', 256, 170, 116, 44, 'rose', 'sent, kB', F(A.bytes(o.alg, o.m), 1));
        label = 'One round of federated training'; foot = `Run ${st.sh}, round ${r}. Click a client in the picture below to follow it.`;
      } else if (st.part === 'B') {
        const r = Math.max(1, rB), i = st.bi || 0, o = st.b[st.bs], f = forces(st.bs, i, r), H = f.H;
        s += E(108, 110, 130, 50) + E(108, 110, 130, 166) + E(256, 50, 278, 110) + E(256, 166, 278, 110) + E(386, 110, 404, 110) + E(512, 110, 530, 50) + `<path class="pg-e lit" d="M583 74 L583 142"/>`;
        s += N('start', 4, 86, 104, 48, 'slate', 'shared line w', p2(f.w)) + N('grad', 130, 26, 126, 48, CLC[i], `gradient, client ${i + 1}`, p2(f.g)) + N('corr', 130, 142, 126, 48, 'gold', o.alg === 'avg' ? 'no correction' : o.alg === 'prox' ? 'pull, starts at' : 'correction c − cₖ', o.alg === 'scaf' ? p2(f.c) : '(0.00, 0.00)') + N('step', 278, 86, 108, 48, 'orange', 'local step', `η = ${st.lr}`) + N('end', 404, 86, 108, 48, CLC[i], `after ${pl(o.steps, 'step')}`, p2(H.ys[i])) + N('avg', 530, 26, 106, 48, 'purple', 'average of 4', p2(H.w)) + N('gap', 530, 142, 106, 48, 'green', 'above best', small(Math.max(0, H.gap)));
        label = 'The local steps of one client'; foot = `Run ${st.bs}, round ${r}, client ${i + 1}, at its first local step. <button type="button" class="btn" data-act="cl">Next client</button>`;
      } else {
        const r = Math.max(1, rC), H = cun.A.hist[r], q = H.sec, B = cun.B.hist[r], u = isOut(st.cu) ? 1 : st.cu;
        s += [[96, 112], [204, 220], [312, 328], [420, 436], [528, 544]].map(([a, b]) => E(a, 50, b, 50)).join('') + `<path class="pg-e lit" d="M50 74 C50 120 60 166 112 166"/>` + E(204, 166, 220, 166) + E(312, 166, 328, 166) + E(420, 166, 544, 166) + `<path class="pg-e lit" d="M590 74 L590 142"/>`;
        s += N('upd', 4, 26, 92, 48, isBad(u) ? 'rose' : 'teal', `update ${u + 1}`, z3(H.U[u][0])) + N('code', 112, 26, 92, 48, 'slate', '× 1,000', six(q.plain[u][0])) + N('mask', 220, 26, 92, 48, 'orange', '+ 5 masks', six(q.mask[u][0])) + N('sent', 328, 26, 92, 48, 'blue', 'sent', six(q.sent[u][0])) + N('sum', 436, 26, 92, 48, 'blue', `sum of ${q.on.length}`, six(q.total[0])) + N('mean', 544, 26, 92, 48, 'blue', 'A: mean', q.ok ? z3(q.mean[0]) : 'thrown away');
        s += N('all', 112, 142, 92, 48, 'purple', 'all updates', 'in the clear') + N('sort', 220, 142, 92, 48, 'purple', 'sort', 'each weight') + N('rule', 328, 142, 92, 48, 'purple', `B: ${st.ru === 'trim' ? 'trimmed' : ruleName()}`, z3(B.up[0])) + N('dist', 544, 142, 92, 48, 'green', 'distance A / B', `${F(H.d, 2)} / ${F(B.d, 2)}`);
        label = 'A masked sum, and a robust average'; foot = `The slope in round ${r}, client ${u + 1}. Click a client in the table below to follow it. Runs A and B are at different lines, so their updates differ.`;
      }
      const rv = st.rev >= 0 ? `Box ${st.rev + 1} of ${ord.length}` : 'Click a box, or Replay to go through them in order.';
      diag.innerHTML = `<div class="fd-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶&#xFE0E;</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous box">‹</button><button type="button" class="btn" data-act="next" aria-label="Next box">›</button><span>${rv}</span></div><div class="pg-svgx">${G.svg(222, s, label)}</div><p class="pg-note">${foot}</p>`;
    }
    function onPanelBtn(e) {
      const btn = e.target.closest('[data-act]'); if (!btn) return; const n = ORD[st.part].length, act = btn.dataset.act;
      if (sdOn()) { if (act === 'reps') startReps(); else if (act === 'mth') { const k = btn.dataset.k; insp.toggle({ kind: 'mth', id: 'mth' + k, k }); drawAll(); paintDiag(); } return; }
      if (act === 'cl') { stopReplay(); st.bi = ((st.bi || 0) + 1) % 4; insp.refresh(); paintDiag(); return; }
      if (act === 'replay') {
        if (replayT) { stopReplay(); paintDiag(); return; }
        if (PG.reduced()) { st.rev = n - 1; showRev(); return; }
        st.rev = 0; replayT = setInterval(() => { if (dead || st.rev >= n - 1) { stopReplay(); if (!dead) paintDiag(); return; } st.rev++; showRev(); }, 2200); showRev(); return;
      }
      stopReplay(); st.rev = Math.max(0, Math.min(n - 1, (st.rev < 0 ? (act === 'next' ? -1 : n) : st.rev) + (act === 'next' ? 1 : -1))); showRev();
    }
    function showRev() { insp.pin({ kind: 'box', id: ORD[st.part][st.rev] }); paintDiag(); }
    function onBox(id) { if (st.mx !== 'pipe' || !id.startsWith('fd')) return; stopReplay(); st.rev = -1; insp.toggle({ kind: 'box', id: id.slice(2) }); paintDiag(); }
    function boxCard(id) {
      const mk = (kicker, t, color, b, tex, rows) => ({ kicker, title: t, color: C0(color), body: b, tex, rows });
      if (st.part === 'A') {
        const o = st.a[st.sh], r = Math.max(1, rA), H = run[st.sh].hist[r], k = firstIn(), i = H.S.indexOf(k), cl8 = () => (rA ? explainA({ kind: 'cl8', i: k }) : idle());
        return { global: () => mk('Server', 'The shared weights go out', 'slate', `The network has 2 inputs, ${A.H} hidden units and 3 outputs: ${A.P} numbers.`, `2\\cdot ${A.H} + ${A.H} + ${A.H}\\cdot 3 + 3 = ${A.P}`), pick: () => mk('Server', 'Who takes part', 'gold', o.m === 8 ? 'All eight clients take part in every round.' : `The server draws ${o.m} of 8 clients at random for every round. Real systems with millions of phones ask only a tiny part of them.`, null, [['this round', H.S.map(v => v + 1).join(', ')]]), data: cl8, model: cl8,
          local: () => mk(`Client ${k + 1}`, ALG[o.alg], 'orange', { avg: 'Plain gradient steps on the client’s own points.', prox: `Every step also pulls back to the shared model, with strength μ = ${o.mu}.`, scaf: 'Every step is corrected: minus the client’s usual gradient cₖ, plus the average one c.', mom: `The clients work as in FedAvg. The server keeps ${BETA} of its last move and adds the new one.` }[o.alg], (o.alg === 'mom' ? [STEP.avg, STEP.mom] : [STEP[o.alg]]).concat(o.alg === 'scaf' ? [`c_k \\leftarrow c_k - c + \\frac{w - w_k}{${o.steps}\\,\\eta}`] : []), [['learning rate η', A.LR], ['steps', o.steps]]),
          avg: () => mk('Server', 'The weighted average', 'blue', 'Clients with more points count more. Only the clients of this round share the weight.', `\\frac{n_k}{\\sum_{j \\in S} n_j} = \\frac{${D.sizes[k]}}{${H.S.reduce((t, v) => t + D.sizes[v], 0)}} = ${T(H.lam[i], 3)}`), new: () => explainA({ kind: 'rd', r: rA }), acc: () => explainA({ kind: 'cls', c: 0 }), cost: () => mk('Network', 'What travels in one round', 'rose', o.alg === 'scaf' ? 'The weights and the correction, both down and up: four lists of numbers for every client.' : 'The weights down and up: two lists of numbers for every client.', `${A.vectors(o.alg)}\\cdot ${o.m}\\cdot ${A.P}\\cdot 4 / 1000 = ${T(A.bytes(o.alg, o.m), 3)}\\ \\text{kB}`) }[id]();
      }
      if (st.part === 'B') {
        const r = Math.max(1, rB), i = st.bi || 0, o = st.b[st.bs], f = forces(st.bs, i, r), q = P.clients[i], c4 = () => (rB ? explainB({ kind: 'c4', i }) : idle()), tot = f.g.map((v, k) => v + (o.alg === 'scaf' ? f.c[k] : 0));
        return { start: () => mk('Server', 'The shared line', 'slate', 'Slope and intercept. All clients start here.', `w = ${PG.tex.row(f.w, 3)}`), grad: () => mk(`Client ${i + 1}`, 'Its own gradient', CLC[i], 'The direction in which the loss on this client’s points grows fastest.', `\\nabla F_{${i + 1}}(w) = H_{${i + 1}} w - b_{${i + 1}} = ${PG.tex.row(f.g, 3)}`, [['number of points', q.n]]),
          corr: () => (o.alg === 'avg' ? mk('FedAvg', 'Nothing is corrected', 'gold', 'The client follows its own gradient only.') : o.alg === 'prox' ? mk('FedProx', 'A pull back to the start', 'gold', `At the first step the client is at the start, so the pull is zero. It grows with every step away: μ = ${o.mu} times the distance.`, '\\mu\\,(w_k - w)') : mk('SCAFFOLD', 'Take out what is special about this client', 'gold', 'c is the average gradient of all clients in the last round, cₖ the one of this client. At round 1 both are zero.', [`c - c_{${i + 1}} = ${PG.tex.row(f.c, 3)}`, `c_k \\leftarrow c_k - c + \\frac{w - w_k}{${o.steps}\\cdot ${st.lr}}`])),
          step: () => mk(`Client ${i + 1}`, 'The first local step', 'orange', 'Gradient and correction together, times the learning rate, against the direction.', `w - ${st.lr}\\cdot ${PG.tex.row(tot, 3)} = ${PG.tex.row(f.H.paths[i][1], 3)}`), end: c4, avg: () => mk('Server', 'The new shared line', 'purple', 'Clients count by their number of points.', `w_{\\text{new}} = ${P.lam.map((l, k) => `${T(l, 2)}\\,w_${k + 1}`).join(' + ')} = ${PG.tex.row(f.H.w, 3)}`), gap: () => explainB({ kind: 'rb', r: rB }) }[id]();
      }
      if (!rC) return idle(); const u = isOut(st.cu) ? 1 : st.cu, q = cun.A.hist[rC].sec, c6 = () => explainC({ kind: 'c6', i: u }), ag = () => explainC({ kind: 'agg', s: st.ru === 'mean' ? 'mean' : 'rule' });
      return { upd: () => mk(`Client ${u + 1}`, 'Its update', 'teal', 'New slope minus old slope after five local steps. The intercept is treated in the same way.', null, [['update', F(cun.A.hist[rC].U[u][0], 4)]]), code: () => mk(`Client ${u + 1}`, 'A whole number', 'slate', 'Masks need whole numbers that wrap around, like a six-digit counter. A negative number −x becomes 1,000,000 − x.', `\\operatorname{round}(1000 \\cdot ${T(cun.A.hist[rC].U[u][0], 4)}) \\bmod 1{,}000{,}000 = ${q.plain[u][0]}`),
        mask: () => mk(`Client ${u + 1}`, 'One mask per partner', 'orange', 'Added for partners with a higher number, subtracted for partners with a lower one.', `${[0, 1, 2, 3, 4, 5].filter(v => v !== u).map(v => (u < v ? '+' + q.pair[u][v][0] : '-' + q.pair[v][u][0])).join(' ')} \\equiv ${q.mask[u][0]}`), sent: c6, sum: () => explainC({ kind: 'sum' }), mean: () => explainC({ kind: 'sum' }), all: () => explainC({ kind: 'up', i: u }), sort: ag, rule: ag, dist: () => explainC({ kind: 'rc', r: rC }) }[id]();
    }

    /* ---------- Guess first ---------- */
    const nm = s => (st.part === 'A' ? `${ALG[st.a[s].alg]}, ${pl(st.a[s].steps, 'step')}` : st.part === 'B' ? `${ALG[st.b[s].alg]}, ${pl(st.b[s].steps, 'step')}` : s === 'A' ? 'secure sum' : ruleName());
    const AB = same => [['A', `A: ${nm('A')}`, 'blue'], ['B', `B: ${nm('B')}`, 'purple'], ['same', same, 'slate']];
    function guessQ() {
      const odd = st.gq[st.part] % 2 === 1;
      if (st.part === 'A') return odd ? { id: 'alone', q: 'Suppose nobody shares anything, and each client trains only on its own points. How often is such a model right on new points from everybody, on average?', opts: [['lo', 'Under 60%', 'rose'], ['mid', '60 to 80%', 'gold'], ['hi', '80 to 95%', 'teal'], ['top', 'Over 95%', 'green']] } : { id: 'acc', q: `After ${RA} rounds, which shared model is right more often on new points?`, opts: AB('Within 1 point') };
      if (st.part === 'B') return odd ? { id: 'more', q: `Take FedAvg from 5 to 50 local steps per round, with the same clients. Where does it settle after many rounds?`, opts: [['near', 'Closer to the best line', 'green'], ['same', 'At the same place', 'slate'], ['far', 'Farther away', 'rose']] } : { id: 'gap', q: `After ${RB} rounds, which run is closer to the best shared loss?`, opts: AB('No real difference') };
      return odd ? { id: 'brk', q: 'How many of the six clients must send the same large push before the median fails?', opts: [['1', 'One', 'green'], ['2', 'Two', 'gold'], ['3', 'Three', 'rose']] } : { id: 'dist', q: `${st.bad ? `${pl(st.bad, 'client')} of six ${st.bad === 1 ? 'cheats' : 'cheat'}` : 'Nobody cheats'}. After ${RC} rounds, which run is closer to the honest clients’ best line?`, opts: AB('No real difference') };
    }
    const ratio = (a, b) => (Math.max(a, b) < 1e-4 || Math.max(a, b) < 1.25 * Math.min(a, b) ? 'same' : a < b ? 'A' : 'B');
    function answer(g) {
      if (g.id === 'acc') { const a = run.A.hist[RA].acc, b = run.B.hist[RA].acc; return [Math.abs(a - b) <= 0.01 + 1e-9 ? 'same' : a > b ? 'A' : 'B', `Accuracy: A ${F(a, 3)}, B ${F(b, 3)}, all data in one place ${F(ref.pool.acc, 3)}.`]; }
      if (g.id === 'alone') { const a = ref.alone.hist[RA], v = a.acc; return [v < 0.6 ? 'lo' : v < 0.8 ? 'mid' : v <= 0.95 ? 'hi' : 'top', `${pct(v, 1)} on average, from ${pct(Math.min(...a.alone))} to ${pct(Math.max(...a.alone))}. A client cannot learn a class it has never seen.`]; }
      if (g.id === 'gap') { const a = gapB('A', RB), b = gapB('B', RB); return [ratio(a, b), `Loss above the best: A ${small(a)}, B ${small(b)}.`]; }
      if (g.id === 'more') { const f = e => Math.max(0, A.quad(P.pool, A.fixedB(P, { alg: 'avg', steps: e, lr: st.lr })) - P.pool.min), a = f(5), b = f(50); return [Math.max(a, b) < 1e-4 ? 'same' : b > a ? 'far' : 'near', `Loss above the best: ${small(a)} with 5 steps, ${small(b)} with 50.${st.h ? '' : ' At h = 0 all clients want nearly the same line, so drift costs almost nothing.'}`]; }
      if (g.id === 'brk') { const d = [1, 2, 3].map(b => A.runC({ clients: cl, bad: b, kind: 'push', rule: 'median', seed: st.sc }).hist[RC].d), i = d.findIndex(v => v > 1); return [String(i < 0 ? 3 : i + 1), `Distance to the best line with 1, 2 and 3 cheaters: ${d.map(v => F(v, 2)).join(', ')}. With three of six, half the numbers are false, and the middle is no longer honest.`]; }
      const a = cun.A.hist[RC].d, b = cun.B.hist[RC].d; return [ratio(a, b), `Distance: A ${F(a, 3)}, B ${F(b, 3)}.${st.dr === 'lost' ? ' A never moved: its rounds were thrown away.' : ''}`];
    }
    function paintGuess() {
      if (!diag || st.mx !== 'guess') return;
      const g = st.guess != null && st.gObj ? st.gObj : guessQ(); let v = 'Pick an answer. The lab starts when you do.';
      if (st.guess != null && finished()) { const [ans, why] = answer(g), ok = ans === st.guess; v = `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b> The answer: ${esc(g.opts.find(o => o[0] === ans)[1])}. ${why}<br><button type="button" class="btn" data-next>Next question</button>`; }
      else if (st.guess != null) v = 'Training…';
      diag.innerHTML = `<div class="fd-guess">${PG.guessCard({ question: esc(g.q), options: g.opts, score: st.score[st.part] })}<div class="fd-verdict" aria-live="polite">${v}</div></div>`;
      const nx = diag.querySelector('[data-next]'); if (nx) nx.onclick = () => { st.guess = null; setR(false); refresh(); paintGuess(); };
      diag.querySelectorAll('[data-guess]').forEach(b => {
        if (st.guess != null) { b.disabled = true; if (b.dataset.guess === st.guess) b.setAttribute('aria-pressed', 'true'); }
        b.onclick = () => { if (st.guess != null) return; st.guess = b.dataset.guess; st.gObj = g; st.scored = false; setR(false); refresh(); paintGuess(); playT = setTimeout(() => runs[st.part].play(), 50); };
      });
    }
    function guessNudge() { const v = diag && diag.querySelector('.fd-verdict'); if (v) v.innerHTML = '<b class="no">Guess first:</b> pick an answer above, and the lab starts.'; }
    function reveal() { if (st.mx !== 'guess' || st.guess == null || !finished()) return; if (!st.scored) { st.scored = true; const s = st.score[st.part]; s[1]++; if (answer(st.gObj)[0] === st.guess) s[0]++; st.gq[st.part]++; } paintGuess(); }
    function guessReset() { if (st.mx !== 'guess') return; clearTimeout(playT); st.guess = null; setR(false); paintGuess(); }

    /* ---------- Showdown: every method on the same clients ---------- */
    const MS = { avg: ['blue', 0, []], prox: ['rose', 1, [7, 4]], scaf: ['purple', 2, [2, 4]], mom: ['green', 3, [11, 3, 2, 3]], mean: ['blue', 0, []], median: ['purple', 2, [2, 4]], trim: ['orange', 1, [7, 4]] };
    const RNAME = { mean: 'Secure sum', median: 'Median', trim: 'Trimmed mean' }, SHAPE = ['<circle cx="8" cy="8" r="6.5"/>', '<rect x="2" y="2" width="12" height="12"/>', '<path d="M8 1 L15 14 H1Z"/>', '<path d="M8 0 L16 8 L8 16 L0 8Z"/>'];
    const mName = k => (st.part === 'C' ? RNAME[k] : ALG[k]), mBtn = k => `<button type="button" class="fd-m" data-act="mth" data-k="${k}" aria-pressed="${!!(insp.pinned && insp.pinned.kind === 'mth' && insp.pinned.k === k)}"><svg viewBox="0 0 16 16" aria-hidden="true" style="fill:${C0(MS[k][0])}">${SHAPE[MS[k][1]]}</svg>${mName(k)}</button>`;
    const sdOf = k => oneA({ alg: k, steps: st.s.steps, m: st.s.m, mu: st.s.mu }), sbO = k => ({ alg: k, steps: st.sb.steps, mu: st.sb.mu, lr: st.lr, rounds: RB }), gapS = (k, r) => Math.max(0, sbRun(k).hist[r].gap);
    let sbC = null, scC = null, repC = null, repT = 0;
    const sbKey = () => [st.h, st.lr, st.sb.steps, st.sb.mu].join(), sbAll = () => (sbC && sbC.key === sbKey() ? sbC : (sbC = { key: sbKey(), r: {}, c: {} }));
    const sbRun = k => { const q = sbAll(); return q.r[k] || (q.r[k] = A.runB(P, sbO(k))); }, sbCurve = k => { const q = sbAll(); return q.c[k] || (q.c[k] = Array.from({ length: 50 }, (_, i) => [i + 1, A.settleGap(P, Object.assign(sbO(k), { steps: i + 1 }))])); };
    const scAll = () => { const key = [st.sc, st.hc, st.kd].join(); return (scC && scC.key === key ? scC : (scC = { key, g: A.rules(cl, st.kd, st.sc) })).g; };
    // the same comparison on ten draws of clients (this one first), one method at a time so that the page stays usable
    const NREP = 10, repKey = () => [dataKey(), st.s.steps, st.s.m, st.s.mu].join(), reps = () => (repC && repC.key === repKey() ? repC : (repC = { key: repKey(), list: [(o => { A.ALL.forEach(k => (o[k] = sdOf(k).hist[RA].acc)); return o; })({})], cur: null }));
    function stopReps() { clearTimeout(repT); repT = 0; }
    function startReps() {
      if (repT) { stopReps(); paintDiag(); return; } const R = reps(); if (R.list.length >= NREP) return;
      const go = () => {
        if (dead || !sdOn() || st.part !== 'A' || repC !== R) { repT = 0; return; }
        if (!R.cur) R.cur = { D: A.makeA({ task: st.task, alpha: st.al, sizes: st.sz, seed: (st.sd - 1 + R.list.length) % 999 + 1 }), o: {} };
        const k = A.ALL.find(q => R.cur.o[q] == null), h = A.runA(R.cur.D, { alg: k, steps: st.s.steps, m: st.s.m, mu: st.s.mu, beta: BETA, rounds: RA }).hist; R.cur.o[k] = h[h.length - 1].acc;
        if (A.ALL.every(q => R.cur.o[q] != null)) { R.list.push(R.cur.o); R.cur = null; }
        repT = R.list.length < NREP ? setTimeout(go, 16) : 0; if (!R.cur) { insp.refresh(); paintDiag(); }
      };
      repT = setTimeout(go, 16); paintDiag();
    }
    const reach = (H, r) => { const i = H.findIndex((h, j) => j && j <= r && h.acc >= 0.9); return i < 0 ? null : i; };
    const best = (ks, f, lo) => { const v = ks.map(f), b = lo ? Math.min(...v.filter(isFinite)) : Math.max(...v.filter(isFinite)); return k => { const x = f(k); return isFinite(x) && Math.abs(x - b) <= 1e-9 + (lo && b < 1e-5 ? 1e-5 : 0); }; };
    const td = (s, on, c) => `<td class="${[on && 'best', c].filter(Boolean).join(' ')}">${s}</td>`, tHead = (first, cols) => `<thead><tr><th scope="col">${first}</th>${cols.map(([t, c]) => `<th scope="col"${c ? ` class="${c}"` : ''}>${t}</th>`).join('')}</tr></thead>`, tRow = (k, cells) => `<tr><th scope="row">${mBtn(k)}</th>${cells.join('')}</tr>`;
    const rank = (ks, f, lo) => ks.slice().sort((a, b) => (lo ? f(a) - f(b) : f(b) - f(a)));
    function sdTable() {
      const keep = document.activeElement && diag.contains(document.activeElement) ? document.activeElement.dataset : null, kk = keep && (keep.k || keep.act); let html = '';
      if (st.part === 'A') {
        const H = k => sdOf(k).hist, acc = k => H(k)[rA].acc, weak = k => Math.min(...perClass(H(k)[rA])), re = k => { const r = reach(H(k), rA); return r == null ? NaN : r; }, kb = k => (isFinite(re(k)) ? H(k)[re(k)].kb : NaN), R = reps(), T10 = A.tally(R.list), full = R.list.length >= NREP, mean = k => T10[k].mean;
        const bA = best(A.ALL, acc), bW = best(A.ALL, weak), bR = best(A.ALL, re, 1), bK = best(A.ALL, kb, 1), bM = best(A.ALL, mean), o = rank(A.ALL, mean);
        html = `<table class="fd-t">${tHead(`After round ${rA}`, [['Accuracy'], ['Weakest class', 'hs'], ['Round at 90%'], ['kB sent by then'], [`Mean of ${NREP} draws`]])}<tbody>${A.ALL.map(k => tRow(k, [td(F(acc(k), 3), rA && bA(k)), td(pct(weak(k)), rA && bW(k), 'hs'), td(isFinite(re(k)) ? re(k) : 'not yet', bR(k)), td(isFinite(kb(k)) ? int(kb(k)) : '–', bK(k)), td(full ? F(mean(k), 3) : R.list.length > 1 ? '…' : '–', full && bM(k))])).join('')}</tbody></table>`
          + `<div class="fd-say"><button type="button" class="btn" data-act="reps"${full ? ' disabled' : ''}>${full ? `${NREP} draws done` : repT ? `Stop (${R.list.length} of ${NREP})` : 'Repeat on 10 draws of clients'}</button><p class="pg-note">${full ? `Over ${NREP} draws of clients, ${ALG[o[0]]} is highest with ${F(mean(o[0]), 3)} and ${ALG[o[3]]} lowest with ${F(mean(o[3]), 3)}. ${mean(o[0]) - mean(o[3]) < 0.02 ? 'That is less than 2 points: with these settings the method hardly matters.' : `Lowest single result of ${ALG[o[0]]}: ${F(T10[o[0]].min, 3)}, of ${ALG[o[3]]}: ${F(T10[o[3]].min, 3)}.`}` : 'One draw of clients can flatter a method. Repeat before you pick a winner. Green: the best of the four.'}</p></div>`;
      } else if (st.part === 'B') {
        const E = [1, 5, 20, 50], g = (k, e) => sbCurve(k)[e - 1][1], now = k => gapS(k, rB), b0 = best(A.THREE, now, 1), bE = E.map(e => best(A.THREE, k => g(k, e), 1)), s = st.sb.steps, pg = g('prox', s), ag = g('avg', s);
        html = `<table class="fd-t">${tHead('Loss above the best', [[`Now: round ${rB}, ${pl(s, 'step')}`]].concat(E.map(e => [`Settles, ${pl(e, 'step')}`, e === 5 ? 'hs' : ''])))}<tbody>${A.THREE.map(k => tRow(k, [td(small(now(k)).replace('under ', '&lt; '), rB && b0(k))].concat(E.map((e, i) => td(g(k, e) < 5e-4 ? '0' : F(g(k, e), 3), bE[i](k), e === 5 ? 'hs' : ''))))).join('')}</tbody></table>`
          + `<div class="fd-say"><p class="pg-note">Settles: the place after very many rounds, worked out exactly. ${ag < 5e-4 ? `With ${pl(s, 'local step')} at h = ${st.h.toFixed(1)}, all three end at the best line.` : `With ${pl(s, 'local step')}, FedAvg stops ${F(ag, 3)} above the best loss. The pull of FedProx (μ = ${st.sb.mu}) ${pg < 0.9 * ag ? `cuts that to ${F(pg, 3)}` : `leaves ${F(pg, 3)}`}, and SCAFFOLD ends at 0. FedProx walks less far, so it can also need more rounds.`} Green: the best of the three.</p></div>`;
      } else {
        const G = scAll(), d = (k, b) => G[k][b].hist[rC].d, bE = [0, 1, 2, 3].map(b => best(A.RULE3, k => d(k, b), 1)), cell = (k, b) => (ran(G[k][b].hist[rC]) ? 'ran away' : F(d(k, b), 2)), holds = k => { let n = 0; while (n < 4 && G[k][n].hist[RC].d <= 0.5) n++; return n - 1; }, hs = k => (holds(k) < 0 ? 'not even without cheaters' : holds(k) === 0 ? 'only while nobody cheats' : `for ${pl(holds(k), 'cheater')}`);
        html = `<table class="fd-t">${tHead(`Distance, round ${rC}`, [['Sees each update?', 'hs']].concat([0, 1, 2, 3].map(b => [b ? pl(b, 'cheater') : 'Nobody cheats'])))}<tbody>${A.RULE3.map(k => tRow(k, [td(k === 'mean' ? 'no' : 'yes', false, 'hs')].concat([0, 1, 2, 3].map(b => td(cell(k, b), rC && d(k, b) <= 0.5 && bE[b](k)))))).join('')}</tbody></table>`
          + `<div class="fd-say"><p class="pg-note">The cheaters send: ${A.ATTACKS[st.kd].toLowerCase()}. If a final distance of 0.5 is still fine, the secure sum holds ${hs('mean')}, the trimmed mean (one cut at each end) ${hs('trim')} and the median ${hs('median')}. Only the secure sum keeps each update hidden. All clients answer here. Green: the closest, if within 0.5.</p></div>`;
      }
      if (diag._h !== html) { diag._h = html; diag.innerHTML = html; if (kk) { const b = diag.querySelector(`[data-k="${kk}"],[data-act="${kk}"]`); if (b) b.focus({ preventScroll: true }); } }
    }
    const sdWide = (g, ks) => ks.map(k => tw(g.ctx, g.C, mName(k), 11) + 22), sdTwo = (g, ks) => ks.length > 3 && sdWide(g, ks).reduce((a, b) => a + b, 0) + 4 * (ks.length - 1) > g.w - 8;
    // the names of the methods; four of them take two rows where the chart is narrow
    const sdLegend = (g, y, ks) => { const w = sdWide(g, ks), two = sdTwo(g, ks), gap = Math.max(4, Math.min(16, (g.w - 14 - w.reduce((a, b) => a + b, 0)) / Math.max(1, ks.length - 1))); let x = 9; ks.forEach((k, i) => { if (two) { x = 9 + i % 2 * (Math.max(w[0], w[2]) + 12); y += i === 2 ? 14 : 0; } mark(g.ctx, x + 6, y, 4.8, MS[k][1], g.C[MS[k][0]]); PG.text(g.ctx, mName(k), x + 15, y, { C: g.C, size: 11 }); x += w[i] + gap; }); };
    const sdLines = (g, ks, pts) => { const s = insp.active(), on = s && s.kind === 'mth' ? s.k : null; ks.slice().reverse().forEach(k => { const p = pts(k), col = g.C[MS[k][0]], e = p[p.length - 1]; g.ctx.globalAlpha = on && on !== k ? 0.3 : 1; line(g.ctx, p, col, on === k ? 3.4 : 2.3, MS[k][2]); mark(g.ctx, e[0], e[1], 5, MS[k][1], col, g.C.surface, 1.4); g.ctx.globalAlpha = 1; }); };
    function sdMaps(j) {
      const { c, ctx, w, h, C } = start(j), sel = insp.active(), cw = w / 2, ch = (h - 40) / 2, s = Math.min(cw - 14, ch - 20), maps = [], rects = []; title(ctx, C, 'The shared model of each method');
      A.ALL.forEach((k, i) => {
        const H = sdOf(k).hist[rA], x = (i % 2) * cw + (cw - s) / 2, y = 26 + Math.floor(i / 2) * ch + 16, v = inBox(x, y, s), me = sel && sel.kind === 'mth' && sel.k === k;
        mark(ctx, x + 5, y - 8, 4.6, MS[k][1], C[MS[k][0]]); PG.text(ctx, ALG[k], x + 14, y - 8, { C, size: 11.5, bold: true }); PG.text(ctx, F(H.acc, 3), x + s, y - 8, { C, size: 11.5, mono: true, align: 'right' });
        ctx.save(); rbox(ctx, x, y, s, s, 9); ctx.clip(); ctx.imageSmoothingEnabled = true; ctx.drawImage(regions(H.w, 90, C), x, y, s, s);
        D.test.X.forEach((p, n) => { if (n % 5) return;   // the classes take turns, so the step must not be a multiple of 3
          const ok = A.netClass(H.w, p) === D.test.y[n]; PG.marker(ctx, v.X(p[0]), v.Y(p[1]), 2.2, D.test.y[n], C[CLS[D.test.y[n]]], ok ? C.surface : C.ink, ok ? 0.6 : 1.4); });
        if (sel && sel.kind === 'pt') { ctx.beginPath(); ctx.arc(v.X(sel.x), v.Y(sel.y), 6, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); }
        ctx.restore(); ctx.strokeStyle = C[MS[k][0]]; ctx.lineWidth = me ? 3.4 : 2; rbox(ctx, x, y, s, s, 9); ctx.stroke(); maps.push([x, y, s, k]); rects.push([x, y - 16, s, 16, k]);
      });
      PG.text(ctx, 'New points; strong outline: wrong', w / 2, h - 6, { C, size: 11, align: 'center', color: C.ink2 }); c.map = { maps };
      c.el.setAttribute('aria-label', `The regions of the three classes in the shared models of the four methods at round ${rA}. ` + A.ALL.map(k => `${ALG[k]}: right on ${pct(sdOf(k).hist[rA].acc, 1)} of new points`).join('. ') + '. Click a place for the probabilities. Arrow keys move the place.');
    }
    function sdCurve(j) {
      const kb = st.x === 'kb', H = k => sdOf(k).hist, x1 = kb ? Math.max(...A.ALL.map(k => H(k)[RA].kb)) : RA;
      const g = chart(j, { x0: 0, x1, y0: 0.2, y1: 1, yt: [0.2, 0.4, 0.6, 0.8, 1].map(v => [v, v.toFixed(1)]), xt: [0, x1 / 2, x1], xname: kb ? 'kB sent' : 'rounds', title: g0(j) > 260 ? 'Accuracy on new points' : 'Accuracy', kind: kb ? 'kb' : 'rd', ks: A.ALL }), { c, ctx, C, X, Y, b } = g;
      sdLegend(g, 34, A.ALL); line(ctx, [[b.l, Y(ref.pool.acc)], [b.r, Y(ref.pool.acc)]], C.gold, 3, [2, 5]); PG.text(ctx, g.w > 300 ? 'all data in one place' : 'pooled', b.l + 4, Y(ref.pool.acc) + 11, { C, size: 11, color: C.ink2, halo: true });
      sdLines(g, A.ALL, k => H(k).slice(0, rA + 1).map((q, i) => [X(kb ? q.kb : i), Y(q.acc)])); cursor(g, 'rd', s => s.r); cursor(g, 'kb', s => s.kb);
      c.el.setAttribute('aria-label', `Accuracy on new points against ${kb ? 'the traffic in kilobytes' : 'the rounds'} for the four methods. After round ${rA}: ${A.ALL.map(k => `${ALG[k]} ${F(H(k)[rA].acc, 3)}`).join(', ')}. Pooled data ${F(ref.pool.acc, 3)}. Arrow keys move along the axis.`);
    }
    function sdPlane(j) {
      const { c, ctx, w, h, C } = start(j), sel = insp.active(), on = sel && sel.kind === 'mth' ? sel.k : null, R = A.THREE.map(sbRun), all = [P.opt].concat(P.clients.map(q => q.opt), ...R.map(r => r.hist.map(q => q.w))), xs = all.map(p => p[0]), ys = all.map(p => p[1]), hit = [];
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), v0 = PG.view({ x0: x0 - 0.18, x1: x1 + 0.22, y0: y0 - 0.22, y1: y1 + 0.22 }, w - 8, h - 74, { equal: false }), v = { X: x => v0.X(x) + 4, Y: y => v0.Y(y) + 50, ix: q => v0.ix(q - 4), iy: q => v0.iy(q - 50), w, h }, step = 9;
      const g = []; for (let b = 0; b < Math.ceil(h / step) + 1; b++) for (let a = 0; a < Math.ceil(w / step) + 1; a++) g.push(A.quad(P.pool, [v.ix(a * step), v.iy(b * step)]) - P.pool.min);
      ctx.lineWidth = 1; [0.02, 0.1, 0.3, 0.7, 1.3, 2.2, 3.5].forEach((lv, i) => { let n = 0; ctx.strokeStyle = PG.rgba(C.slate, 0.62 - 0.06 * i); PG.contour(ctx, v, () => g[n++], lv, { step }); }); ctx.fillStyle = PG.rgba(C.surface, 0.92); ctx.fillRect(0, 0, w, 44); ctx.fillRect(0, h - 20, w, 20);
      P.clients.forEach((q, i) => { mark(ctx, v.X(q.opt[0]), v.Y(q.opt[1]), 5.5, 0, C.surface, C.slate, 2); PG.text(ctx, String(i + 1), v.X(q.opt[0]) + 10, v.Y(q.opt[1]), { C, size: 11, color: C.ink2, halo: true }); });
      star(ctx, v.X(P.opt[0]), v.Y(P.opt[1]), 10, C.gold, C.ink);
      ['avg', 'prox', 'scaf'].forEach(k => { const H = sbRun(k).hist.slice(0, rB + 1), col = C[MS[k][0]], e = H[H.length - 1].w; ctx.globalAlpha = on && on !== k ? 0.3 : 1; line(ctx, H.map(q => [v.X(q.w[0]), v.Y(q.w[1])]), col, 2.2, MS[k][2]); H.forEach((q, r) => { mark(ctx, v.X(q.w[0]), v.Y(q.w[1]), 2.4, MS[k][1], col); hit.push([v.X(q.w[0]), v.Y(q.w[1]), { kind: 'rb', id: 'rb' + r, r }]); }); mark(ctx, v.X(e[0]), v.Y(e[1]), 5.8, MS[k][1], col, C.ink, 1.5); ctx.globalAlpha = 1; });
      title(ctx, C, 'Every line is one point here'); sdLegend({ ctx, C, w }, 32, A.THREE); PG.text(ctx, w > 330 ? 'slope →   star: best shared line   ○ best for one client' : 'star: best   ○ one client', 9, h - 9, { C, size: 11, color: C.ink2 }); if (w > 420) PG.text(ctx, 'intercept ↑', w - 8, h - 9, { C, size: 11, align: 'right', color: C.ink2 });
      c.map = { hit }; c.el.setAttribute('aria-label', `Plane of slope and intercept with the paths of the three methods up to round ${rB}. ` + A.THREE.map(k => `${ALG[k]} is at ${sbRun(k).hist[rB].w.map(q => F(q, 2)).join(', ')}`).join('. ') + `. The best shared line is at ${P.opt.map(q => F(q, 2)).join(', ')}. Arrow keys step through the rounds.`);
    }
    function sdSettle(j) {
      const top = Math.max(0.01, ...A.THREE.map(k => Math.max(...sbCurve(k).map(q => q[1])))) * 1.08, p10 = Math.pow(10, Math.floor(Math.log10(top))), stp = [0.2, 0.5, 1, 2, 5].map(m => m * p10).find(s => top / s <= 5), yt = []; for (let v = 0; v <= top; v += stp) yt.push([v, v ? F(v, stp < 0.01 ? 3 : 2) : '0']);
      const g = chart(j, { x0: 1, x1: 50, y0: 0, y1: top, yt, xt: [1, 10, 20, 50], xname: 'local steps', title: 'Loss above the best, after many rounds', kind: 'sl' }), { c, ctx, C, X, Y, b } = g; sdLegend(g, 34, A.THREE);
      line(ctx, [[X(st.sb.steps), b.t], [X(st.sb.steps), b.b]], C.line, 1.4, [3, 3]); const s = insp.active(), on = s && s.kind === 'mth' ? s.k : null;
      ['scaf', 'prox', 'avg'].forEach(k => { const col = C[MS[k][0]]; ctx.globalAlpha = on && on !== k ? 0.3 : 1; line(ctx, sbCurve(k).map(([e, v]) => [X(e), Y(v)]), col, on === k ? 3.4 : 2.3, MS[k][2]); mark(ctx, X(st.sb.steps), Y(sbCurve(k)[st.sb.steps - 1][1]), 5.4, MS[k][1], col, C.ink, 1.5); ctx.globalAlpha = 1; });
      cursor(g, 'sl', q => q.e); c.el.setAttribute('aria-label', `Loss above the best shared line after very many rounds, for 1 to 50 local steps. With ${st.sb.steps}: ${A.THREE.map(k => `${ALG[k]} ${small(sbCurve(k)[st.sb.steps - 1][1])}`).join(', ')}. Arrow keys change the number of steps.`);
    }
    function sdDist(j) {
      const G = scAll(), l3 = v => Math.log10(Math.max(1e-3, Math.min(100, v))), g = chart(j, { x1: RC, y0: -3, y1: 2, yt: [[2, '100'], [1, '10'], [0, '1'], [-1, '0.1'], [-2, '0.01'], [-3, '0.001']], xt: [0, RC / 2, RC], xname: 'rounds', title: `Distance to the best line with ${st.bad ? pl(st.bad, 'cheater') : 'no cheater'}`, kind: 'rc' }), { c, X, Y } = g;
      sdLegend(g, 34, A.RULE3); sdLines(g, A.RULE3, k => G[k][st.bad].hist.slice(0, rC + 1).map((q, r) => [X(r), Y(l3(q.d))])); cursor(g, 'rc', s => s.r);
      c.el.setAttribute('aria-label', `Distance to the best line for the honest clients against the rounds, with ${st.bad} of 6 clients cheating, on a scale of factors of ten. After round ${rC}: ${A.RULE3.map(k => `${RNAME[k]} ${F(G[k][st.bad].hist[rC].d, 3)}`).join(', ')}. Arrow keys move along the rounds.`);
    }
    function sdKey(j, d, key) {
      const a = insp.pinned, lim = (v, lo, hi) => Math.max(lo, Math.min(hi, v)), rounds = (kind, now) => { const r = a && a.kind === kind ? lim(a.r + d, 0, now) : now; insp.pin({ kind, id: kind + r, r }); };
      if (st.part === 'A' && j === 0) { const q = a && a.kind === 'pt' ? a : { x: 0, y: 0 }, mv = (v, s) => lim(Math.round(20 * v + 4 * s) / 20, -2.7, 2.7), x = mv(q.x, key === 'ArrowRight' ? 1 : key === 'ArrowLeft' ? -1 : 0), y = mv(q.y, key === 'ArrowUp' ? 1 : key === 'ArrowDown' ? -1 : 0); insp.pin({ kind: 'pt', id: x + '_' + y, x, y }); }
      else if (st.part === 'A' && st.x === 'kb') { const x1 = cv[1].map.x1, kb = Math.round(a && a.kind === 'kb' ? lim(a.kb + d * x1 / 60, 0, x1) : x1 / 2); insp.pin({ kind: 'kb', id: 'kb' + kb, kb }); }
      else if (st.part === 'A') rounds('rd', rA); else if (st.part === 'C') rounds('rc', rC);
      else if (j === 1) { const e = a && a.kind === 'sl' ? lim(a.e + d, 1, 50) : st.sb.steps; insp.pin({ kind: 'sl', id: 'sl' + e, e }); } else rounds('rb', rB);
      drawAll();
    }
    const SDW = { A: ['Part A · four methods', 'Same clients, same start, same rounds'], B: ['Part B · three methods', 'Who ends at the best line?'], C: ['Part C · three rules', 'Which rule survives how many cheaters?'] };
    function sdIdle() {
      const p = st.part, [kicker, t] = SDW[p];
      return { kicker, title: t, color: C0({ A: 'blue', B: 'teal', C: 'purple' }[p]), body: { A: 'Everything is equal except the method: the points, the starting network, the clients drawn for each round and the local steps. <b>FedAvg</b> only averages. <b>FedProx</b> pulls every client back to the shared model. <b>SCAFFOLD</b> (stochastic controlled averaging) takes out what is special about each client. <b>FedAvgM</b> gives the server momentum.', B: 'The model is one line, so where a method ends can be worked out exactly. Server momentum is left out: it changes how fast FedAvg gets there, not where it ends.', C: 'The secure sum hides every update, so it can only take the mean. The median and the trimmed mean read every update and drop the extreme ones.' }[p],
        rows: { A: () => A.ALL.map(k => [ALG[k], F(sdOf(k).hist[rA].acc, 3)]).concat([['all data in one place', F(ref.pool.acc, 3)]]), B: () => A.THREE.map(k => [`${ALG[k]} settles above the best by`, small(sbCurve(k)[st.sb.steps - 1][1])]), C: () => A.RULE3.map(k => [`${RNAME[k]}, ${pl(st.bad, 'cheater')}`, F(scAll()[k][st.bad].hist[rC].d, 3)]) }[p](), foot: 'Click a method in the table, a place on a picture or a round.' };
    }
    const WHY = { avg: 'Each client walks towards its own best model. The server averages where they end up. When clients differ, that average can miss the best shared model.', prox: 'A pull back to the shared model keeps clients from walking far. It limits the drift, and it also limits the progress of each round.', scaf: 'Each client knows how its gradient usually differs from the average one and takes that out of every step. This costs twice the traffic: the corrections travel too.', mom: `The server keeps ${BETA} of its last move and adds the new one. Pulls that change direction from round to round partly cancel; steady progress adds up.` };
    function sdExplain(s) {
      if (s.kind === 'mth') {
        const k = s.k, col = C0(MS[k][0]);
        if (st.part === 'A') { if (!A.ALL.includes(k)) return null; const R = sdOf(k), h = R.hist[rA], r = reach(R.hist, rA), a = sdOf('avg').hist[rA].acc, L = reps().list, t = A.tally(L)[k]; return { kicker: 'Part A · method', title: NAME[k], color: col, body: WHY[k], tex: k === 'mom' ? [STEP.avg, STEP.mom] : STEP[k], rows: [['accuracy now', F(h.acc, 3)]].concat(k === 'avg' ? [] : [['compared with FedAvg', `${h.acc - a < 0 ? '−' : '+'}${F(100 * Math.abs(h.acc - a), 1)} points`]], rA ? [['drift in this round', F(h.drift, 2)]] : [], [['first right on 90%', r == null ? 'not yet' : `round ${r}`], ['kB per round', F(A.bytes(k, st.s.m), 1)]], L.length > 1 ? [[`best on (of ${L.length} draws)`, t.best], ['lowest of these draws', F(t.min, 3)]] : []), foot: 'Drift: the average distance between the local models and the new shared model.' }; }
        if (st.part === 'B') { if (!A.THREE.includes(k)) return null; const h = sbRun(k).hist[rB]; return { kicker: 'Part B · method', title: NAME[k], color: col, body: WHY[k], tex: STEP[k], rows: [['line now', `(${h.w.map(v => F(v, 3)).join(', ')})`], ['loss above the best', small(Math.max(0, h.gap))]].concat(rB ? [['client drift', F(h.drift, 3)]] : [], [['settles above the best by', small(sbCurve(k)[st.sb.steps - 1][1])]]) }; }
        if (!A.RULE3.includes(k)) return null; const G = scAll()[k]; return { kicker: 'Part C · rule', title: RNAME[k], color: col, body: { mean: 'The masks cancel in the sum, so the server learns the mean and nothing else. One client can move the mean as far as it likes, and nobody can see who.', median: 'For each weight, sort the six numbers and take the mean of the two in the middle. Two cheaters can only shift which honest numbers those are. Three can take the middle over.', trim: 'For each weight, sort the six numbers, drop the largest and the smallest, and average the other four. A second cheater on the same side is not dropped.' }[k], rows: [0, 1, 2, 3].map(b => [b ? pl(b, 'cheater') : 'nobody cheats', ran(G[b].hist[rC]) ? 'ran away' : F(G[b].hist[rC].d, 3)]), foot: `Distance to the best line for the honest clients after round ${rC}. The cheaters send: ${A.ATTACKS[st.kd].toLowerCase()}.` };
      }
      if (s.kind === 'pt') { const p = A.ALL.map(k => A.netProbs(sdOf(k).hist[rA].w, [s.x, s.y])), top = q => q.indexOf(Math.max(...q)), t = p.map(top); return { kicker: 'One place on the maps', title: `At (${F(s.x, 2)}, ${F(s.y, 2)})`, color: C0(CLS[t[2]]), body: t.every(v => v === t[0]) ? `All four methods say class ${t[0] + 1} here.` : 'The methods disagree here.', rows: A.ALL.map((k, i) => [ALG[k], `class ${t[i] + 1}, ${pct(p[i][t[i]], 1)} sure`]) }; }
      if (s.kind === 'rd') { const r = Math.min(s.r, rA); return { kicker: 'All four methods', title: r ? `After round ${r}` : 'Before the first round', color: C0('blue'), body: r ? 'The same clients took part in this round for every method.' : 'All four start from the same random network.', rows: A.ALL.map(k => [`${ALG[k]}: accuracy`, F(sdOf(k).hist[r].acc, 3)]).concat(r ? A.ALL.map(k => [`${ALG[k]}: drift`, F(sdOf(k).hist[r].drift, 2)]) : []) }; }
      if (s.kind === 'kb') return { kicker: 'The same traffic', title: `${int(s.kb)} kB sent`, color: C0('gold'), body: 'SCAFFOLD sends a second list of numbers in both directions, so it gets half as many rounds for the same traffic.', rows: A.ALL.map(k => { const H = sdOf(k).hist, r = Math.min(RA, Math.floor(s.kb / H[1].kb + 1e-6)); return [`${ALG[k]}, round ${r}`, F(H[Math.min(r, rA)].acc, 3)]; }) };
      if (s.kind === 'rb') { const r = Math.min(s.r, rB); return { kicker: 'All three methods', title: r ? `After round ${r}` : 'Before the first round', color: C0('blue'), body: 'A path that stops away from the star has settled in the wrong place.', rows: A.THREE.map(k => [`${ALG[k]}: loss above the best`, small(gapS(k, r))]).concat(A.THREE.map(k => [`${ALG[k]}: line`, `(${sbRun(k).hist[r].w.map(v => F(v, 3)).join(', ')})`])) }; }
      if (s.kind === 'sl') return { kicker: 'After very many rounds', title: `${pl(s.e, 'local step')} per round`, color: C0('teal'), body: 'Each method is followed to the point that a round no longer moves. It is worked out from an equation, not by training.', tex: 'w = Tw + t \\;\\Rightarrow\\; w = (I - T)^{-1} t', rows: A.THREE.map(k => [`${ALG[k]} settles above the best by`, small(sbCurve(k)[s.e - 1][1])]) };
      if (s.kind === 'rc') { const r = Math.min(s.r, rC), G = scAll(); return { kicker: 'All three rules', title: r ? `After round ${r}` : 'Before the first round', color: C0('blue'), body: 'A model that has run away is stopped once one of its numbers passes 20.', rows: A.RULE3.map(k => [`${RNAME[k]}: distance`, F(G[k][st.bad].hist[r].d, 3)]) }; }
      return null;
    }

    sdReady = true;

    /* ---------- link ---------- */
    function save() {
      matchScen(); const sc = curS();
      const df = (v, d) => (v === d ? null : v), a = st.a, b = st.b;
      api.save({ es: df(st.s.steps, 20), ms: df(st.s.m, 8), us: df(st.s.mu, 0.1), ss: df(st.sb.steps, 20), vs: df(st.sb.mu, 1), p: df(st.part, 'A'), mx: df(st.mx, 'classic'), t: df(st.task, 'rings'), al: df(st.al, 0.1), sz: df(st.sz, 'equal'), sd: df(st.sd, 1), x: df(st.x, 'rd'), sh: df(st.sh, 'B'), cl: df(st.cl, 0),
        aa: df(a.A.alg, 'avg'), ea: df(a.A.steps, 20), ma: df(a.A.m, 8), ua: df(a.A.mu, 0.1), ab: df(a.B.alg, 'scaf'), eb: df(a.B.steps, 20), mb: df(a.B.m, 8), ub: df(a.B.mu, 0.1),
        h: df(st.h, 1), lr: df(st.lr, 0.3), bs: df(st.bs, 'A'), ba: df(b.A.alg, 'avg'), sa: df(b.A.steps, 20), va: df(b.A.mu, 1), bb: df(b.B.alg, 'scaf'), sb: df(b.B.steps, 20), vb: df(b.B.mu, 1),
        bad: df(st.bad, 1), kd: df(st.kd, 'push'), hc: df(st.hc, 0.1), dr: df(st.dr, 'no'), ru: df(st.ru, 'median'), cut: df(st.cut, 1), sc: df(st.sc, 1), cu: df(st.cu, 1), sn: st.scn, sv: sc && st.sv >= 0 ? sc.variants[st.sv].key : null });
      paintScen();
    }

    /* ---------- start ---------- */
    scBar = PG.scenarios(body, {
      list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: applyScen, leave: leaveScen, compare: () => 'Train all versions and show them in the same pictures', onCompare: compareAll,
      free: ['Every setting is yours, and two runs, A and B, are compared. Or pick a scenario: it asks one question, with three or four versions side by side.', 'The first four train a small network (Part A), the next two fit one line (Part B), the last three hide or check updates (Part C).'],
      changed: 'You changed a setting: your run is drawn in rose. The versions above are still there: click one to go back to it.'
    });
    enter();
    const offR = PG.onResize(L.stage, () => drawAll()), offT = PG.onTheme(() => drawAll());

    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Train.</b> Every part opens before the first round. Guess which run will end better, then press <i>Train</i>, or <i>Step</i> for one round. Other clients or another method start again at round 0. After a run has ended, a slider shows its new end at once.</li>
<li><b>Scenarios.</b> The bar at the top holds nine ready-made questions, each with three or four versions. Click a version to load its settings, and press <i>Train</i>. All versions you have opened stay in the same pictures, each in its own color, and <i>Compare all</i> adds the rest. <i>Tutorial</i> opens the lesson about it. In Free play every setting is yours, and two runs, A and B, are compared.</li>
<li><b>Part A, train together.</b> Eight clients hold points of three classes and train one small network. Choose how different the clients are (α), then a method, the local steps and the clients per round for runs A and B, and press <i>Train</i>. The maps show the shared models and each client’s local model.</li>
<li><b>Part B, client drift.</b> Four clients fit one line. A line has two weights, so you can watch every local step in the plane, and read off where each method settles.</li>
<li><b>Part C, hide or check.</b> Six clients send updates. Run A hides them with masks that cancel in the sum. Run B reads them all and takes a median or a trimmed mean, which keeps cheaters out.</li>
<li><b>Showdown</b> (tab above the lab). Every method at once, on the same clients and from the same start: four methods in Part A, three in Part B, three server rules in Part C.</li></ul>
<h2>Things to try</h2>
<ul><li>Scenario “Which method helps?”: press <i>Compare all</i>, then <i>Traffic</i>. Is SCAFFOLD still ahead for the same number of kilobytes? Then press <i>New clients</i> and compare again.</li>
<li>Scenario “Stop the drift”: train <i>FedAvg</i>, choose <i>FedProx, μ = 3</i> and press <i>Step</i> a few times: it starts again at round 1. Count the rounds until it is as close as FedAvg.</li>
<li>Showdown, Part A: repeat with 10 draws of clients. SCAFFOLD averages 0.975 and is the best method on 9 of the 10; FedAvg averages 0.872. One draw is not enough to rank methods.</li>
<li>Part A, with the settings it opens with: press <i>Train</i>. FedAvg ends at 0.905 and SCAFFOLD at 0.975, close to the 0.982 of pooled data. Clients that train alone get less than half of the new points right.</li>
<li>Part A: set α to 100, so that all clients have the same mix. FedAvg now reaches 0.980.</li>
<li>Part A: give run A 1 local step instead of 20. After 60 rounds it is only at 0.570: more local work saves rounds.</li>
<li>Part A: press <i>Traffic</i>. SCAFFOLD sends twice as much in every round. Is it still ahead?</li>
<li>Part A: let only 2 clients take part in each round. The curve jumps, and in some rounds a whole class is forgotten.</li>
<li>Part B: compare 1, 20 and 50 local steps of FedAvg. It settles 0, 0.098 and 0.239 above the best loss. Then try FedProx with μ = 1.</li>
<li>Part C: with one cheater and the large push, the secure sum ends 2.06 from the best line, the median 0.04. Add a second and a third cheater.</li>
<li>Part C: choose the small push. No rule finds it, and it does little harm.</li></ul>
<h2>What is simplified</h2>
<ul><li>Everything runs in your browser. No data leaves it, and no real devices take part. The points are made up.</li>
<li>Local training uses all of a client’s points in every step. Real clients use small random batches, and the local work is counted in passes over the data.</li>
<li>The networks are tiny (63 numbers in Part A, 2 in Parts B and C), and all clients are equally fast. Traffic counts only the weights, 4 bytes each, without compression.</li>
<li>FedAvgM uses momentum 0.7, and the learning rate of Part A is fixed at 0.5 for every method. With tuning, the order of the methods can change. SCAFFOLD is weighted by data size here, so that all methods aim at the same goal; the paper weights all clients equally.</li>
<li>The masks come from a simple random number generator. A real protocol uses secret keys that each pair of clients agrees on, and shares them in pieces so that a client that goes silent can be repaired.</li>
<li>Hiding updates is not a guarantee about the finished model. For that you need differential privacy: see the <a href="#play-privacy">Privacy-preserving learning lab</a>.</li></ul>
<h2>References</h2>
<ul><li>H. B. McMahan, E. Moore, D. Ramage, S. Hampson, B. Agüera y Arcas, <a href="https://arxiv.org/abs/1602.05629">Communication-efficient learning of deep networks from decentralized data</a>, AISTATS 2017 (FedAvg).</li>
<li>T. Li and others, <a href="https://arxiv.org/abs/1812.06127">Federated optimization in heterogeneous networks</a>, MLSys 2020 (FedProx).</li>
<li>S. P. Karimireddy and others, <a href="https://arxiv.org/abs/1910.06378">SCAFFOLD: stochastic controlled averaging for federated learning</a>, ICML 2020.</li>
<li>T.-M. H. Hsu, H. Qi, M. Brown, <a href="https://arxiv.org/abs/1909.06335">Measuring the effects of non-identical data distribution for federated visual classification</a>, 2019 (Dirichlet split, FedAvgM).</li>
<li>K. Bonawitz and others, <a href="https://arxiv.org/abs/1611.04482">Practical secure aggregation for federated learning on user-held data</a>, 2016.</li>
<li>D. Yin, Y. Chen, K. Ramchandran, P. Bartlett, <a href="https://arxiv.org/abs/1803.01498">Byzantine-robust distributed learning: towards optimal statistical rates</a>, ICML 2018 (median and trimmed mean).</li></ul>`);

    return { destroy() { dead = true; body.classList.remove('fd-lab'); stopAll(); offR(); offT(); offs.forEach(f => f()); insp.destroy(); scBar.remove(); modeBar.destroy(); } };
  });
})();
