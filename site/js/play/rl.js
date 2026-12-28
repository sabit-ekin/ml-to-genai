/* Grid world lab (#play-rl): paint a world (walls, pits, goals, wind, slip), then solve it with dynamic programming
   (policy evaluation, value iteration, policy iteration) or let an agent learn it (Monte Carlo, SARSA, expected SARSA,
   Q-learning, Dyna-Q), one method alone or two learners side by side on the same world and seed.
   The Inspector shows any cell's Bellman backup or last update with the numbers of the very tables the picture draws
   (rl-algo.js). */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.rl, T = PG.tex, F = PG.fmt;
  const DP = ['pe', 'vi', 'pi'], LEARN = ['mc', 'sarsa', 'esarsa', 'q', 'dyna'];
  const NAMES = { pe: 'Policy evaluation', vi: 'Value iteration', pi: 'Policy iteration', mc: 'Monte Carlo control', sarsa: 'SARSA', esarsa: 'Expected SARSA', q: 'Q-learning', dyna: 'Dyna-Q' };
  const ARW = ['\\uparrow', '\\rightarrow', '\\downarrow', '\\leftarrow'], GLY = ['↑', '→', '↓', '←'];
  const GOALS = [-1, 0.5, 1, 2, 5, 10], PITS = [-100, -50, -20, -10, -5, -2, -1, -0.5];
  const pn = (x, d) => (x < 0 ? `(${T.n(x, d)})` : T.n(x, d));
  const near = (arr, v) => { let b = 0; arr.forEach((a, i) => { if (Math.abs(a - v) < Math.abs(arr[b] - v)) b = i; }); return b; };
  // the explain modes (a tab bar above the lab); Classic is the lab as it always was
  const MIXES = [
    ['classic', 'Classic', 'The grid, the controls and the Inspector, as always.'],
    ['detective', 'Detective', 'Click a cell: its Bellman backup (or its last update) as a block diagram with the numbers, and the parts that add up to its value.'],
    ['story', 'Storyteller', 'Replay one backup, or one step of the agent, one box at a time.'],
    ['showdown', 'Showdown', 'Two learners on the same world with the same seed: where their policies differ, and why.'],
    ['guess', 'Guess first', 'The values and arrows are hidden. Click a cell, guess which way the policy goes there, then see why.']
  ];
  const ACOL = ['blue', 'teal', 'orange', 'purple'];
  // Storyteller: the stages of one backup (dynamic programming) and of one update (learning)
  const DSEQ = ['s', 'a0', 'a1', 'a2', 'a3', 'v'], LSEQ = ['sa', 'env', 'next', 'tgt', 'td', 'new'];
  const STAGE_IDS = {
    // the first id of a stage is the box the Inspector shows at that stage
    s: ['s'], v: ['v', 'wt'], sa: ['sa'], env: ['env'], next: ['next', 'n0', 'n1', 'n2', 'n3'], tgt: ['tgt'], td: ['td', 'old'], new: ['new', 'step', 'wk', 'wr', 'wf', 'wt']
  };
  [0, 1, 2, 3].forEach(a => (STAGE_IDS['a' + a] = ['a' + a, 'q' + a, 'w' + a, 'o' + a + '_0', 'o' + a + '_1', 'o' + a + '_2']));

  PG.register('rl', function (body, api) {
    const P = api.params;
    // the settings of the method and of the world, from link parameters (a shared link or a scenario)
    const parse = P => ({
      preset: A.PRESETS[P.p] ? P.p : 'maze', method: NAMES[P.m] ? P.m : 'q', cmp: NAMES[P.cmp] && LEARN.includes(P.cmp) ? P.cmp : '',
      alpha: P.a != null ? +P.a : 0.5, eps: P.e != null ? +P.e : 0.1, decay: P.dc != null ? +P.dc : 1, n: P.n != null ? +P.n : 10, cap: P.cap != null ? +P.cap : 500,
      pe: P.pe === 'custom' ? 'custom' : 'random', pie: P.pie === 'exact' ? 'exact' : 'sweeps'
    });
    function worldOf(P, preset) {
      let g = A.fromPreset(preset), edited = false;
      if (P.g) { const d = A.decode(P.g, g); if (d) { g = d; edited = true; } }
      if (P.slip != null) g.slip = M.clamp(+P.slip, 0, 0.5);
      if (P.step != null) g.step = +P.step;
      if (P.gam != null) g.gamma = M.clamp(+P.gam, 0, 1);
      if (P.pit != null) g.pitReset = P.pit === 'reset';
      return { g, edited };
    }
    const S0 = A.scenario(P.sn);
    const st = Object.assign(parse(P), {
      view: ['v', 'q', 'n'].includes(P.v) ? P.v : 'v',
      seed: +P.seed || 1, tool: 'inspect', nums: P.nums !== '0', path: P.path !== '0', edited: false,
      // the scenario and its version (an index; -1: the settings were changed by hand), null: free play
      scn: S0 ? S0.key : null, sv: S0 ? Math.max(0, S0.variants.findIndex(v => v.key === P.sv)) : -1,
      // the chart: every episode as a thin line, and for dynamic programming the value of the start or the largest change
      thin: true, dpv: S0 ? 'start' : 'change', yv: S0 && S0.raw ? 'len' : 'ret',
      // the explain mode, its cell (and action in the Q view), replay stage and record, guess and score
      mx: MIXES.some(x => x[0] === P.mx) ? P.mx : 'classic', cell: -1, act: null, rev: -1, srec: null, guess: null, score: [0, 0], sd: null, settled: true
    });
    if (!P.m && !P.p) { st.method = 'sarsa'; st.cmp = 'q'; }
    let { g, edited } = worldOf(P, st.preset); st.edited = edited;
    let mdp = A.build(g);
    // dynamic programming state
    let V = new Float64Array(mdp.n), prevV = null, k = 0, dpHist = [], acts = null, piState = null, peExact = null, lastKind = null, piCur = null;
    // learning state
    let LA = null, LB = null;
    const isDP = () => DP.includes(st.method);
    const mixOn = () => st.mx !== 'classic';
    // a second learner runs in Classic (when "Compare with" is set) and always in Showdown
    const cmpOn = () => !!(st.cmp && LEARN.includes(st.method) && (st.mx === 'classic' || st.mx === 'showdown'));
    // the table's version: every sweep, step, reset or edit changes it, so a revealed guess hides again
    let ver = 0, storyT = 0, diag = null, ready = false;
    // the scenario bar, the kept runs (curve, route and score), the timer of "Compare all", the buttons on the chart, the start's
    // value before the first sweep
    let scBar = null, kept = [], keptN = 0, cmpT = 0, chartTools = null, dpV0 = 0;
    const KEEP_COL = ['gold', 'green', 'rose', 'slate'];

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    const grow = PG.grow(body, { stick: st.mx === 'classic' });   // no scrolling inside; in a mode the lab grows with the panel
    if (!document.getElementById('rl-style')) {
      const s = document.createElement('style'); s.id = 'rl-style';
      s.textContent = '.pg-stage.rl-stage{grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,1fr) 15em}.pg-stage.rl-stage .rl-curve{position:relative}.rl-ct{position:absolute;top:.35em;right:.4em;display:flex;gap:.25em}.rl-ct button{font:600 .74em/1.1 var(--ui);padding:.35em .6em;border:1px solid var(--line);border-radius:5px;background:var(--surface);color:var(--ink);cursor:pointer}.rl-ct button:hover{border-color:var(--iv)}.rl-ct button[aria-pressed="true"]{background:var(--iv-fill);border-color:var(--iv-fill);color:var(--on-maroon)}.rl-ct button[hidden]{display:none}.rl-ct button:disabled{opacity:.45;cursor:default}.pg-stage.rl-stage.rl-two{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.pg-stage.rl-stage .rl-curve{grid-column:1/-1}.rl-opts,.rl-run{display:flex;flex-direction:column;gap:.55em}.rl-opts:empty{display:none}.rl-run .pg-runinfo{height:1.5em;line-height:1.5}'
        + '.rl-q{font:700 1em var(--mono)}.rl-star{color:var(--p-purple);font-weight:700}.rl-sw{display:inline-block;width:.8em;height:.8em;border-radius:2px;background:var(--c);vertical-align:-.1em;margin-right:.3em}.rl-diff{border-left:3px solid var(--p-purple);padding:.1em 0 .1em .6em;margin:.4em 0}'
        + '.rl-metnote{min-height:5.8em}.rl-run .pg-runinfo{flex-basis:100%;min-height:1.3em}'
        // the modes: the grid (and curve) in a fixed-height block, the panel beside it (wide) or under it
        + '.pg-stage.rl-stage.rl-mixs{grid-template-columns:minmax(0,1fr);grid-template-rows:auto auto;align-content:start;align-items:start}'
        + '.rl-left{display:grid;gap:.6em;grid-template-columns:minmax(0,1fr);grid-template-rows:22em 13em;min-width:0}.rl-left.rl-two{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.rl-left .rl-curve{grid-column:1/-1}'
        + '.pg-stage.rl-stage.rl-mixs.rl-side{grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);grid-template-rows:auto}'
        + '.pg-stage.rl-mixs.rl-side .rl-left{position:sticky;top:var(--pg-top);height:min(calc(100vh - 54px - 1.6em),36em);grid-template-rows:minmax(0,1fr) 13em}'
        + '.rl-mixd .pg-gwrap{min-height:15em}.rl-bar2{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .3em;font-size:.9em;color:var(--ink-2)}.rl-cap{min-height:4.4em;margin:.2em 0 .4em;font-size:.92em;line-height:1.45}.rl-mixd .pg-verdict.rl-vs{min-height:5.6em}'
        + '.rl-wr{cursor:pointer}.rl-wr .rl-hit{fill:transparent}.rl-wr:hover .rl-hit{fill:color-mix(in srgb,var(--ink) 7%,transparent)}.rl-wr.on .rl-hit{fill:color-mix(in srgb,var(--p-purple) 16%,transparent)}.rl-wr.dim{opacity:.18}.rl-wz{stroke:var(--ink-2);stroke-dasharray:3 3;opacity:.6}.rl-wc{stroke:var(--ink-2);opacity:.5}'
        + '@media (max-width:520px){:root{--rl-ar:3/4}}'      // the tutorial's double pictures are taller on phones
        + '@media (max-width:760px){.pg-stage.rl-stage{grid-template-rows:none}.pg-stage.rl-stage.rl-two{grid-template-columns:minmax(0,1fr)}.pg-stage.rl-stage .pg-cv.rl-curve{min-height:16em}'
        + '.rl-left,.rl-left.rl-two{grid-template-columns:minmax(0,1fr);grid-template-rows:none}.pg-stage .rl-left .pg-cv{min-height:72vw}.pg-stage .rl-left .pg-cv.rl-curve{min-height:16em}}';
      document.head.appendChild(s);
    }
    L.stage.classList.add('rl-stage');
    const modeBar = PG.modes(body, MIXES, st.mx, v => setMode(v));
    buildScen();

    const gWorld = PG.ui.group(L.rail, 'World');
    const selPreset = PG.ui.select(gWorld, { label: 'Start from', value: st.preset, options: Object.entries(A.PRESETS).map(([key, p]) => [key, p.name]), onChange: v => { st.preset = v; st.edited = false; g = A.fromPreset(v); syncWorldControls(); rebuild(true); } });
    const presetNote = PG.ui.note(gWorld, '');
    PG.ui.seg(gWorld, { label: 'Clicking the grid', value: 'inspect', options: [['inspect', 'Inspect', 'Hover or click to explain'], ['wall', 'Wall', 'Paint or erase walls (drag)'], ['pit', 'Pit', 'Paint or erase pits (drag)'], ['goal', 'Goal', 'Paint or erase goals (drag)'], ['start', 'Start', 'Move the start cell'], ['wind', 'Wind', 'Click a column to cycle its wind 0, 1, 2'], ['arrow', 'Arrow', 'Policy evaluation with your arrows: click a cell to turn its arrow']], onChange: v => { st.tool = v; cvs.forEach(o => (o.c.el.style.cursor = v === 'inspect' ? 'default' : 'crosshair')); } });
    const sGoal = PG.ui.slider(gWorld, { label: 'Reward of a goal', min: 0, max: GOALS.length - 1, step: 1, value: 2, map: i => GOALS[i], unmap: v => near(GOALS, v), fmt: v => (v > 0 ? '+' : '') + v, onChange: v => { setRewards(3, v); } });
    const sPit = PG.ui.slider(gWorld, { label: 'Reward of a pit', min: 0, max: PITS.length - 1, step: 1, value: 6, map: i => PITS[i], unmap: v => near(PITS, v), fmt: v => String(v), onChange: v => { setRewards(2, v); } });

    const gDyn = PG.ui.group(L.rail, 'Dynamics and rewards');
    const sSlip = PG.ui.slider(gDyn, { label: 'Slip (moves go sideways)', min: 0, max: 0.5, step: 0.05, value: g.slip, fmt: v => v.toFixed(2), onChange: v => { g.slip = v; rebuild(); } });
    const sStep = PG.ui.slider(gDyn, { label: 'Reward per step', min: -1, max: 0.2, step: 0.01, value: g.step, fmt: v => v.toFixed(2), onChange: v => { g.step = v; rebuild(); } });
    const sGam = PG.ui.slider(gDyn, { label: 'Discount γ', min: 0.5, max: 1, step: 0.01, value: g.gamma, fmt: v => v.toFixed(2), onChange: v => { g.gamma = v; rebuild(); } });
    const segPit = PG.ui.seg(gDyn, { label: 'A pit', value: g.pitReset ? 'reset' : 'end', options: [['end', 'Ends the episode'], ['reset', 'Sends you to the start']], onChange: v => { g.pitReset = v === 'reset'; rebuild(); } });

    const gMeth = PG.ui.group(L.rail, 'Method');
    const selAlg = PG.ui.select(gMeth, { label: 'Algorithm', value: st.method, options: [['pe', 'Policy evaluation (DP)'], ['vi', 'Value iteration (DP)'], ['pi', 'Policy iteration (DP)'], ['mc', 'Monte Carlo control'], ['sarsa', 'SARSA'], ['esarsa', 'Expected SARSA'], ['q', 'Q-learning'], ['dyna', 'Dyna-Q']], onChange: v => { const fam = isDP(); st.method = v; if (st.sd) delete st.sd.method; if (st.mx === 'showdown' && st.cmp === v) { st.cmp = v === 'q' ? 'sarsa' : 'q'; if (st.sd) delete st.sd.cmp; } methodControls(); if (fam !== isDP()) makeRunner(); buildStage(); resetRun(); insp.pin(null); } });
    // Showdown compares two learners: the dynamic programming entries are switched off there
    const syncAlg = () => [...selAlg.input.options].forEach(o => (o.disabled = st.mx === 'showdown' && DP.includes(o.value)));
    const gOpts = PG.el(gMeth, 'div', 'rl-opts');
    const runBox = PG.el(PG.ui.group(L.rail, 'Run', { run: true }), 'div', 'rl-run');
    const met = PG.ui.metrics(L.rail, ['', '', '']);
    const metNote = PG.ui.note(L.rail, '', 'rl-metnote');
    const gShow = PG.ui.group(L.rail, 'Show');
    const segView = PG.ui.seg(gShow, { value: st.view, options: [['v', 'V(s) + arrows', 'State values and the greedy policy'], ['q', 'Q(s,a)', 'Four triangles per cell, one per action'], ['n', 'Visits', 'How often the agent entered each cell']], onChange: v => { st.view = v; if (v !== 'q') st.act = null; insp.pin(null); save(); draw(); renderMix(); } });
    PG.ui.check(gShow, { label: 'Numbers in the cells', value: st.nums, onChange: v => { st.nums = v; save(); draw(); } });
    PG.ui.check(gShow, { label: 'Greedy path from the start', value: st.path, onChange: v => { st.path = v; save(); draw(); } });
    PG.ui.legend(gShow, [['var(--p-teal)', 'positive value', 1], ['var(--p-rose)', 'negative value', 1], ['var(--p-gold)', 'agent'], ['var(--p-purple)', 'greedy path', 'l']]);

    function syncWorldControls() {
      sSlip.set(g.slip, true); sStep.set(g.step, true); sGam.set(g.gamma, true); segPit.set(g.pitReset ? 'reset' : 'end', true);
      const gr = g.t.map((t, s) => (t === 3 ? g.r[s] : null)).filter(v => v != null), pr = g.t.map((t, s) => (t === 2 ? g.r[s] : null)).filter(v => v != null);
      if (gr.length) sGoal.set(gr[0], true); if (pr.length) sPit.set(pr[0], true);
      presetNote.textContent = st.edited ? 'Edited world. ' + (A.PRESETS[st.preset] ? 'Choose a preset again to restore it.' : '') : A.PRESETS[st.preset].note;
    }
    function setRewards(type, v) { g.t.forEach((t, s) => { if (t === type) g.r[s] = v; }); st.edited = true; rebuild(); }

    // method settings: rebuilt when the method or the mode changes (fixed rail order; the page scrolls, not the rail)
    let sliders = {};
    function methodControls() {
      gOpts.innerHTML = ''; sliders = {};
      const m = st.method;
      if (m === 'pe') {
        PG.ui.seg(gOpts, { label: 'Policy to evaluate', value: st.pe, options: [['random', 'Uniform random'], ['custom', 'Your arrows']], onChange: v => { st.pe = v; if (v === 'custom' && !acts) optimalArrows(); resetRun(); } });
        PG.ui.buttons(gOpts, [{ label: 'Arrows ← an optimal policy', title: 'Set your arrows to a greedy policy of value iteration', onClick: () => { optimalArrows(); st.pe = 'custom'; methodControls(); resetRun(); } }]);
        PG.ui.note(gOpts, 'With "Your arrows", choose the Arrow tool and click cells to turn their arrows; the values re-converge.');
      }
      if (m === 'pi') PG.ui.seg(gOpts, { label: 'Evaluation step', value: st.pie, options: [['sweeps', 'Sweeps until stable'], ['exact', 'Exact linear solve']], onChange: v => { st.pie = v; resetRun(); } });
      if (LEARN.includes(m)) {
        if (m !== 'mc') sliders.alpha = PG.ui.slider(gOpts, { label: 'Step size α', min: 0.01, max: 1, step: 0.01, value: st.alpha, fmt: v => v.toFixed(2), onInput: v => { st.alpha = v; [LA, LB].forEach(l => l && (l.o.alpha = v)); save(); } });
        else PG.ui.note(gOpts, 'Monte Carlo averages returns: its step size is 1 / N(s, a).');
        sliders.eps = PG.ui.slider(gOpts, { label: 'Exploration ε', min: 0, max: 1, step: 0.01, value: st.eps, fmt: v => v.toFixed(2), onInput: v => { st.eps = v; [LA, LB].forEach(l => l && (l.o.eps = v)); save(); } });
        sliders.decay = PG.ui.slider(gOpts, { label: 'ε decay per episode', min: 0.95, max: 1, step: 0.001, value: st.decay, fmt: v => v.toFixed(3), onInput: v => { st.decay = v; [LA, LB].forEach(l => l && (l.o.decay = v)); save(); } });
        if (m === 'dyna' || (cmpOn() && st.cmp === 'dyna')) sliders.n =PG.ui.slider(gOpts, { label: 'Planning steps n (Dyna-Q)', min: 0, max: 50, step: 1, value: st.n, onInput: v => { st.n = v; [LA, LB].forEach(l => l && (l.o.n = v)); save(); } });
        sliders.cap = PG.ui.slider(gOpts, { label: 'Step cap per episode', min: 50, max: 2000, step: 50, value: st.cap, onInput: v => { st.cap = v; [LA, LB].forEach(l => l && (l.o.maxSteps = v)); save(); } });
        // a second learner: in Classic (optional) and in Showdown (always); the single-grid modes leave st.cmp alone
        // with two learners the second one gets its own B card (orange, as on the grid), and the Method group becomes A
        const two = cmpOn(), gB = two ? PG.ui.group(gOpts, st.mx === 'showdown' ? 'Method B (the rival)' : 'Method B', { ab: 'B', color: 'orange' }) : gOpts;
        if (st.mx === 'classic' || st.mx === 'showdown') PG.ui.select(gB, { label: two ? 'Algorithm (same world, same seed)' : 'Compare with (same world, same seed)', value: st.cmp, options: (st.mx === 'showdown' ? [] : [['', 'No second learner']]).concat(LEARN.filter(x => x !== m).map(x => [x, NAMES[x]])), onChange: v => { st.cmp = v; if (st.sd) delete st.sd.cmp; methodControls(); buildStage(); resetRun(); insp.pin(null); } });
        PG.ui.buttons(gOpts, [{ label: '+1 episode', onClick: () => { runner.stop(); runEpisodes(1); } }, { label: '+100', title: 'Run 100 episodes', onClick: () => { runner.stop(); runEpisodes(100); } }, { label: 'New seed', title: 'Restart with another random seed', onClick: () => { st.seed++; resetRun(); } }]);
      }
      if (st.cmp && !LEARN.includes(m) && st.mx === 'classic') st.cmp = '';
      if (cmpOn()) { const gB = gOpts.querySelector('.pg-ab'); gB && PG.ui.note(gB, 'The settings above apply to both learners' + (m === 'mc' || st.cmp === 'mc' ? ' (Monte Carlo has no α: it averages returns).' : '.')); }
      PG.ui.abHead(gMeth, cmpOn() ? 'A' : null, cmpOn() ? 'Method A' : 'Method', 'blue');
    }

    /* ---------- scenarios: ready-made settings with a few versions each; finished runs stay in the chart and on the grid ----------
       A run is { L: a learner } or { D: a sweeper } as rl-algo.js builds it for a link; live() is the one on the page.
       The live run of a version has that version's color, a kept one the same color and a thinner line. */
    function curS() { return A.scenario(st.scn); }
    const verOn = () => st.scn && st.sv >= 0;
    const shortName = v => v.name.replace(/^(Fix|Mistake): /, '');
    const live = () => (isDP() ? { mdp, D: { V, prevV, hist: dpHist, k, kind: lastKind, pi: piState } } : { mdp, L: LA });
    const scoreOf = (s, R) => Object.assign(A.scenarioScore(s, R), { pi: !!(R.D && R.D.pi) });
    function scoreText(s, r) {
      if (!r || r.v == null) return 'not run yet';
      const n = (v, w) => `${v} ${w}${v === 1 ? '' : 's'}`;
      if (s.res === 'avg') return `reward ${F(r.v, Math.abs(r.v) < 10 ? 2 : 1)}`;
      return s.res === 'moves' ? `${r.v} moves` : s.res === 'sweeps' ? n(r.v, r.pi ? 'round' : 'sweep') : `S worth ${F(r.v, 3)}`;
    }
    // everything a finished (or left) run needs to stay in the picture: its curve, its route and its score
    function record(R, id, name, color, s) {
      const dp = !!R.D, h = dp ? R.D.hist.filter(o => !o.imp) : null, q = dp ? x => (R.mdp.out[x] ? A.qRow(R.mdp, R.D.V, x) : [0, 0, 0, 0]) : R.L.qs;
      return { id, name, color, dp, exact: dp && !!R.D.pi && R.D.pi.exact, cells: R.mdp.n, hist: h, ret: dp ? null : R.L.returns.slice(), len: dp ? null : R.L.lengths.slice(), route: A.greedyRoute(R.mdp, q), score: s ? scoreOf(s, R) : null };
    }
    const started = R => (R.D ? R.D.hist.length > 0 : !!R.L && R.L.returns.length > 0);
    const keepRun = (R, i) => { const s = curS(); kept = kept.filter(q => q.id !== 'v' + i).concat([Object.assign(record(R, 'v' + i, shortName(s.variants[i]), PG.SCN_COL[i], s), { run: R, seed: st.seed })]); };
    // the finished run of a version: its card shows this result, so the grid shows it too when you go back to the version
    const runOf = i => { const q = st.mx !== 'guess' && kept.find(x => x.id === 'v' + i); return q && q.seed === st.seed ? q.run : null; };
    // the kept runs to draw: not the version that is on the page right now, and none beside a second learner (its colors are A and B)
    const ghosts = () => (cmpOn() ? [] : kept.filter(q => q.dp === isDP() && !(verOn() && q.id === 'v' + st.sv && started(live()))));
    function buildScen() {
      scBar = PG.scenarios(body, {
        list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: applyScen, leave: leaveScen,
        compare: s => (s.E ? `Run every version for ${s.E} episodes and draw the curves and routes together` : 'Run every version until its values settle and draw the curves and routes together'), onCompare: compareAll,
        free: ['Every setting is yours. Or pick a scenario: it sets up the world and the method for one idea, with three or four versions to compare.', 'Changing a setting later never breaks anything: click the scenario again to get it back.'],
        changed: 'You changed a setting. Press Play, and compare with the versions above; click one to go back to it.'
      });
    }
    function paintScen() { if (scBar) { scBar.paint(); paintResults(); } }
    // the small line under each version: its score, live for the version on the page
    function paintResults() {
      const s = curS(); if (!s || !scBar || !ready) return;
      scBar.results(i => {
        const q = kept.find(x => x.id === 'v' + i), R = live();
        if (i === st.sv && (started(R) || !q)) return scoreText(s, scoreOf(s, R));
        return scoreText(s, q && q.score);
      });
    }
    function stopCompare() { clearTimeout(cmpT); cmpT = 0; if (scBar) scBar.busy(''); }
    function leaveScen() { stopCompare(); st.scn = null; st.sv = -1; kept = kept.filter(q => q.id[0] === 'k'); fitHeights(); save(); draw(); }
    function applyScen(key, vi, fresh) {
      const s = A.scenario(key); if (!s) return;
      runner.stop(); stopCompare();
      if (st.scn === key) { if (verOn() && started(live())) keepRun(live(), st.sv); }
      else { kept = []; st.dpv = 'start'; st.yv = s.raw ? 'len' : 'ret'; }
      const o = A.scenarioSet(s, vi), two = cmpOn(), seed = st.scn === key ? st.seed : s.seed || 1;
      // Showdown compares two learners: it keeps its rival, and a scenario about known rules opens in Classic
      if (st.mx === 'showdown') { if (DP.includes(o.m)) { modeBar.set('classic'); setMode('classic'); } else { o.cmp = st.cmp && st.cmp !== o.m ? st.cmp : o.m === 'q' ? 'sarsa' : 'q'; st.sd = { cmp: '' }; } }
      Object.assign(st, parse(o), { scn: key, sv: vi, seed, guess: null, act: null });
      const w = worldOf(o, st.preset); g = w.g; st.edited = w.edited;
      syncControls(); makeRunner();
      if (two !== cmpOn()) buildStage();
      rebuild(true); if (!fresh) adopt(runOf(vi)); fitHeights(); insp.pin(null);
      runner.el._run.speed(s.variants[vi].speed || s.speed || (isDP() ? 'Normal' : 'Fast'));
    }
    // every control shows the settings again after a scenario changed them
    function syncControls() { selPreset.set(st.preset, true); selAlg.set(st.method, true); syncAlg(); methodControls(); }
    // the versions of one scenario can use different methods with different controls and texts: reserve the room of the tallest,
    // so that the page below never jumps when you switch between them
    function fitHeights() {
      gOpts.style.minHeight = gOpts.style.display = L.insp.style.minHeight = '';
      const s = curS(); if (!s) return;
      const now = [st.method, st.pie], ms = s.variants.map((_, i) => { const o = A.scenarioSet(s, i); return [o.m, o.pie]; }).filter((x, i, a) => a.findIndex(y => y[0] === x[0] && y[1] === x[1]) === i);
      if (ms.length < 2) return;
      let h = 0; for (const [m, pie] of ms) { st.method = m; st.pie = pie; methodControls(); h = Math.max(h, gOpts.getBoundingClientRect().height); }
      [st.method, st.pie] = now; methodControls(); gOpts.style.minHeight = Math.ceil(h) + 'px'; gOpts.style.display = 'flex';   // also with no control in it
      if (window.innerWidth <= 760) L.insp.style.minHeight = '50em';   // on a phone the Inspector grows with its card
    }
    // which version do the settings match? In another world the scenario is over (its curves would compare different things)
    function matchScen(o) {
      const s = curS(); if (!s) return;
      const keys = A.scenarioKeys(st.method).filter(q => q !== 'cmp' || st.mx !== 'showdown'), m = PG.matchScenario(s, o, { set: A.scenarioSet, data: ['p', 'g'], keys, cur: st.sv });
      if (m == null) { st.scn = null; st.sv = -1; kept = []; stopCompare(); } else st.sv = m;
    }
    // run every version from the same seed and draw them together, in small pieces so the page stays alive. The version on the
    // page is adopted at the end, so the grid shows its values and the Inspector explains them.
    function compareAll() {
      const s = curS(); if (!s || cmpT) return;
      runner.stop(); kept = []; applyScen(s.key, Math.max(0, st.sv), true); kept = [];
      scBar.busy('Running…');
      let i = 0, R = null; const mine = st.sv; let own = null;
      const go = () => {
        if (!R) R = A.fromLink(Object.assign({}, A.scenarioSet(s, i), { seed: st.seed }));
        const t0 = performance.now(); let more = true;
        while (more && performance.now() - t0 < 24) { if (R.D) more = R.D.step(); else { R.L.step(); more = R.L.ep < s.E; } }
        if (!more) { keepRun(R, i); if (i === mine) own = R; R = null; i++; draw(); paintResults(); }
        if (i < s.variants.length) cmpT = setTimeout(go, 0); else { stopCompare(); adopt(own); }
      };
      cmpT = setTimeout(go, 30);
    }
    function adopt(R) {
      if (!R) return;
      ver++; st.srec = null; st.rev = -1; stopStory();
      if (R.D) { V = R.D.V; prevV = R.D.prevV; k = R.D.k; dpHist = R.D.hist; lastKind = R.D.kind; piState = R.D.pi; }
      else { LA = R.L; if (cmpOn()) { LB = A.learner(mdp, st.cmp, learnerOpts(), st.seed); while (LB.ep < LA.ep) LB.step(); } }
      frame(true);
    }
    function chartTool(b) {
      const w = b.dataset.c;
      if (w === 'thin') st.thin = !st.thin;
      if (w === 'dpv') st.dpv = st.dpv === 'start' ? 'change' : 'start';
      if (w === 'len') st.yv = st.yv === 'len' ? 'ret' : 'len';
      if (w === 'clear') kept = [];
      if (w === 'keep' && started(live())) {
        keptN++; const m = isDP() ? `γ ${F(g.gamma, 2)}` : st.method === 'mc' ? `ε ${F(st.eps, 2)}` : `α ${F(st.alpha, 2)}, ε ${F(st.eps, 2)}`;
        kept = kept.filter(q => q.id[0] === 'v').concat(kept.filter(q => q.id[0] === 'k').slice(-3), [record(live(), 'k' + keptN, `${keptN}: ${NAMES[st.method]}, ${m}`, KEEP_COL[(keptN - 1) % 4], null)]);
      }
      paintResults(); draw();
    }

    /* ---------- runner ---------- */
    let runner = null;
    function makeRunner() {
      if (runner) runner.stop();
      runBox.innerHTML = '';
      // the rail's runner and the Storyteller's replay never run together; every step changes the table (ver)
      const wrap = f => () => { if (storyT) stopStory(); ver++; return f(); };
      runner = PG.runner(runBox, isDP()
        ? { step: wrap(dpStep), reset: resetRun, draw: frame, toEnd: wrap(dpToEnd), visible: () => cvs.length && cvs[0].c.visible(), speeds: [['Slow', 0.06], ['Normal', 0.25], ['Fast', 2], ['Max', 40]], speed: 1, stepLabel: 'Sweep' }
        : { step: wrap(learnStep), reset: resetRun, draw: frame, toEnd: wrap(() => runEpisodes(200, true)), visible: () => cvs.length && cvs[0].c.visible(), speeds: [['Slow', 0.1], ['Walk', 1], ['Fast', 250], ['Max', 4000]], speed: 1, stepLabel: 'Step' });
    }

    /* ---------- run state ---------- */
    function learnerOpts() { return { alpha: st.alpha, eps: st.eps, decay: st.decay, epsMin: 0, n: st.n, maxSteps: st.cap }; }
    function currentPi() { return piCur || (piCur = st.pe === 'custom' && acts ? A.detPolicy(mdp, acts) : A.randomPolicy(mdp)); }
    function optimalArrows() { const r = A.solveVI(mdp, 1e-10, 20000); acts = new Array(mdp.n).fill(0); for (const s of mdp.S) acts[s] = A.bestSet(A.qRow(mdp, r.V, s))[0]; }
    function resetRun(keepV) {
      if (runner) runner.stop();
      prevV = null; k = 0; dpHist = []; peExact = null; lastKind = null; piCur = null;
      if (!keepV) V = new Float64Array(mdp.n);
      else { const V2 = new Float64Array(mdp.n); for (const s of mdp.S) V2[s] = isFinite(V[s]) ? V[s] : 0; V = V2; }
      piState = st.method === 'pi' ? A.policyIteration(mdp, { exact: st.pie === 'exact' }) : null;
      if (st.method === 'pe') { try { peExact = A.evalExact(mdp, currentPi()); } catch (e) { peExact = null; } }
      LA = LB = null;
      if (LEARN.includes(st.method)) { LA = A.learner(mdp, st.method, learnerOpts(), st.seed); if (cmpOn()) LB = A.learner(mdp, st.cmp, learnerOpts(), st.seed); }
      ver++; st.srec = null; st.rev = -1; stopStory(); dpV0 = g.start >= 0 ? V[g.start] : 0;
      kept = kept.filter(q => q.cells === mdp.n);   // a route of a grid of another size has no place on this one
      if (st.mx === 'guess') prepGuess();
      save(); frame(true);
    }
    function rebuild(fresh) {
      A.fixStart(g); mdp = A.build(g); piCur = null;
      if (acts && acts.length !== mdp.n) acts = null;
      if (st.pe === 'custom' && !acts) optimalArrows();
      validCell();
      const s = insp.pinned, stale = fresh || (s && s.s != null && (s.s >= mdp.n || !mdp.active[s.s])) || (s && s.kind === 'box');
      syncWorldControls(); resetRun(!fresh && isDP() && st.method !== 'pi');
      if (stale) insp.pin(null);   // after the reset, so no redraw meets old tables with the new grid
    }
    // the cell the modes explain: it must be a state with actions (not a wall, pit or terminal cell)
    function validCell() {
      if (st.cell >= 0 && st.cell < mdp.n && mdp.out[st.cell]) return;
      st.cell = g.start >= 0 && mdp.out[g.start] ? g.start : (mdp.S.length ? mdp.S[0] : -1); st.act = null;
    }
    // Guess first asks about a policy that has settled: dynamic programming runs to convergence, a learner trains first
    // (st.settled is false when it cannot settle: infinite values, or no convergence within the time budget)
    function prepGuess() {
      st.settled = true;
      if (st.method === 'pe') { if (peExact) { V = Float64Array.from(peExact); prevV = V; lastKind = 'exact'; } else st.settled = false; }
      else if (isDP()) {
        const t0 = performance.now(); let i = 0, more = true;
        while (more && i++ < 300000 && performance.now() - t0 < 2000) more = dpStep();
        st.settled = st.method === 'pi' ? piState.done && !piState.error : !more;
      } else if (LA && LA.ok() && LA.ep < 300) runEpisodes(300 - LA.ep, true);
    }
    function dpStep() {
      if (st.method === 'pi') {
        if (piState.done) return false;
        const ph = piState.phase; prevV = piState.V; const more = piState.step(); V = piState.V; k = piState.totalSweeps;
        if (ph === 'eval') { lastKind = piState.exact ? 'exact' : 'eval'; if (!piState.exact) dpHist.push({ d: piState.delta, v: V[g.start] }); else { prevV = V; if (!piState.error) dpHist.push({ v: V[g.start] }); } }
        else { lastKind = 'improve'; prevV = V; dpHist.push({ imp: true, changed: piState.changed.length }); }
        return more;
      }
      if (dpHist.length && dpHist[dpHist.length - 1].d <= 1e-10) return false;   // converged: more sweeps change nothing, so they are not counted
      const r = st.method === 'vi' ? A.viSweep(mdp, V) : A.evalSweep(mdp, V, currentPi());
      prevV = V; V = r.V; k++; dpHist.push({ d: r.delta, v: V[g.start] });
      return r.delta > 1e-10 && k < 100000;
    }
    function dpToEnd() { let i = 0; while (dpStep() && i++ < 100000); }
    // in a scenario Play stops after the scenario's number of episodes, so that the versions can be compared; Play again goes on
    function learnStep() { if (!LA.ok()) return false; const e0 = LA.ep, s = curS(); LA.step(); if (LB) LB.step(); return !(s && s.E && LA.ep > e0 && LA.ep === s.E); }
    function runEpisodes(nEp, quiet) {
      ver++; if (!quiet) stopStory();
      if (!LA.ok()) { if (!quiet) frame(true); return; }
      // each learner runs its own n episodes (in lockstep play they share steps, so their episode counts drift apart)
      for (const l of [LA, LB]) { if (!l) continue; const target = l.ep + nEp; let guard = 0; while (l.ep < target && guard++ < 5e6) l.step(); }
      if (!quiet) frame(true);
    }

    /* ---------- stage ---------- */
    let cvs = [], curve = null;
    function buildStage() {
      L.stage.innerHTML = ''; cvs = []; diag = null;
      const two = cmpOn();
      L.stage.className = 'pg-stage rl-stage';
      // Classic: the grids and the curve fill the stage; a mode puts them in a fixed-height block next to the panel
      const host = mixOn() ? PG.el(L.stage, 'div', 'rl-left' + (two ? ' rl-two' : '')) : L.stage;
      L.stage.classList.toggle('rl-two', two && !mixOn());
      L.stage.classList.toggle('rl-mixs', mixOn());
      (two ? ['A', 'B'] : ['A']).forEach(slot => { const c = PG.canvas(host, { label: 'The grid world: values, policy arrows and the agent', drag: true }); cvs.push({ c, slot }); attach(cvs[cvs.length - 1]); });
      curve = PG.canvas(host, { cls: 'rl-curve', label: 'Learning curve or convergence plot' });
      attachCurve();
      if (mixOn()) {
        diag = PG.dpanel(L.stage, { onBox: id => boxClick(id), onHover: id => { if (!hidden()) insp.hover(id ? boxSel(id) : null); } });
        diag.classList.add('rl-mixd');
        diag.addEventListener('click', e => {
          const gs = e.target.closest('[data-guess]'), a = e.target.closest('[data-act]');
          if (gs && diag.contains(gs)) guessClick(+gs.dataset.guess);
          else if (a && diag.contains(a)) story(a.dataset.act);
        });
        sideBySide();
      }
    }
    // a wide stage puts the panel beside the grid, a narrow one under it (Showdown: always under, its two grids need the width)
    const sideBySide = () => { if (diag) L.stage.classList.toggle('rl-side', st.mx !== 'showdown' && L.stage.clientWidth > 860); };
    const learnerOf = slot => (slot === 'B' ? LB : LA);
    const methodOf = slot => (slot === 'B' ? st.cmp : st.method);

    /* ---------- geometry ---------- */
    function geo(f) {
      const wind = g.wind.some(v => v) ? 16 : 0, top = cvs.length > 1 ? 20 : 4, pad = 6;
      const cs = Math.max(6, Math.floor(Math.min((f.w - 2 * pad) / g.W, (f.h - pad - top - wind) / g.H)));
      return { cs, ox: Math.floor((f.w - cs * g.W) / 2), oy: Math.floor(top + (f.h - top - wind - pad - cs * g.H) / 2), wind };
    }
    const cxy = (G, s) => [G.ox + (s % g.W) * G.cs + G.cs / 2, G.oy + Math.floor(s / g.W) * G.cs + G.cs / 2];
    function hit(G, p) {
      const x = Math.floor((p.x - G.ox) / G.cs), y = Math.floor((p.y - G.oy) / G.cs);
      if (x < 0 || y < 0 || x >= g.W || y >= g.H) return null;
      const s = y * g.W + x, [cx, cy] = cxy(G, s), dx = p.x - cx, dy = p.y - cy;
      return { s, x, a: Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 1 : 3) : (dy > 0 ? 2 : 0) };
    }

    /* ---------- values the picture shows ---------- */
    function valuesOf(slot) { if (isDP()) return V; const l = learnerOf(slot); return l && l.Q.length === mdp.n * 4 ? l.V() : new Float64Array(mdp.n); }
    function qOf(slot, s) { if (isDP()) return mdp.out[s] ? A.qRow(mdp, V, s) : [0, 0, 0, 0]; const l = learnerOf(slot); return l && l.Q.length === mdp.n * 4 ? l.qs(s) : [0, 0, 0, 0]; }
    function policyOf(slot, s) {   // the arrows drawn: π for evaluation and policy iteration, greedy otherwise
      if (st.method === 'pe') return currentPi()[s];
      if (st.method === 'pi') return piState ? piState.pi[s] : null;
      const q = qOf(slot, s), B = A.bestSet(q); if (!isDP() && q.every(v => v === q[0])) return [0, 0, 0, 0];
      return [0, 1, 2, 3].map(a => (B.includes(a) ? 1 / B.length : 0));
    }
    function cellName(s) { return `(${(s % g.W) + 1}, ${Math.floor(s / g.W) + 1})`; }

    /* ---------- drawing ---------- */
    function heat(v, vmax, C) { if (!isFinite(v) || Math.abs(v) < 1e-12) return C.surface; return PG.mix(C.surface, v > 0 ? C.teal : C.rose, 0.12 + 0.78 * Math.min(1, Math.abs(v) / vmax)); }
    const fmtV = (v, cs) => { const a = Math.abs(v); return a >= 100 ? v.toFixed(0) : a >= 10 || cs < 40 ? v.toFixed(1) : v.toFixed(2); };
    // the legend of a grid: the same entries for the whole run, so the grid keeps its size
    function setKey(c) {
      const C = PG.col(), hid = hidden(), dp = isDP(), it = [];
      if (!hid) {
        if (st.view === 'n') { if (!dp) it.push({ s: 1, r: 5.2, fill: PG.mix(C.surface, C.blue, 0.7), t: 'visits: stronger for more' }); }
        else {
          it.push({ s: 1, r: 5.2, fill: PG.mix(C.surface, C.teal, 0.7), t: 'value above 0' }, { s: 1, r: 5.2, fill: PG.mix(C.surface, C.rose, 0.7), t: 'value below 0' });
          if (st.path && g.start >= 0) it.push({ s: 'l', stroke: st.scn && !cmpOn() ? C[liveColor()] : C.purple, lw: 2.6, dash: '5 3', t: 'best route it knows' });
          if (st.method === 'pi') it.push({ s: 0, r: 3.5, fill: C.purple, t: 'the best move changed here' });
        }
        if (st.mx === 'showdown' && st.view !== 'n') it.push({ s: 1, r: 6, stroke: C.purple, lw: 2, dash: '4 2.5', t: 'A and B choose differently' });
        if (!dp && st.mx !== 'story') it.push({ s: 0, r: 5, fill: C.gold, stroke: C.ink, t: 'the agent' });
        if (!dp && st.mx === 'story') it.push({ s: 'l', stroke: C.gold, lw: 3, t: 'the move being replayed' });
      }
      if (g.start >= 0) it.unshift({ s: 'ring', r: 6.5, stroke: C.blue, lw: 2, t: 'start' });
      PG.key(c).set(it);
    }
    function drawGrid(o) {
      const c = o.c; if (!c.visible()) return;
      setKey(c);
      const f = c.fit(), ctx = f.ctx, C = PG.col(), G = geo(f), cs = G.cs, slot = o.slot;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      const l0 = isDP() ? null : learnerOf(slot), l = l0 && l0.Q.length === mdp.n * 4 ? l0 : null, Vd = l || isDP() ? valuesOf(slot) : new Float64Array(mdp.n);
      if (Vd.length !== mdp.n) return;
      let vmax = 1e-9; for (const s of mdp.S) vmax = Math.max(vmax, Math.abs(Vd[s]));
      if (st.view === 'q') for (const s of mdp.S) for (const q of qOf(slot, s)) vmax = Math.max(vmax, Math.abs(q));
      let nmax = 1; if (l) for (let s = 0; s < mdp.n; s++) nmax = Math.max(nmax, l.visits[s]);
      // in a mode the selection is the mode's cell (on both grids of a showdown); Guess first hides every value and arrow
      const hid = hidden(), fc = cellNow();
      const sel = mixOn() ? (fc >= 0 ? { kind: 'cell', s: fc, slot } : null) : insp.active(), selS = sel && sel.s != null && (sel.slot || 'A') === slot ? sel.s : -1;
      const fs = Math.max(8, Math.min(13, cs * 0.26));
      for (let s = 0; s < mdp.n; s++) {
        const x0 = G.ox + (s % g.W) * cs, y0 = G.oy + Math.floor(s / g.W) * cs, t = g.t[s];
        if (t === A.WALL) { ctx.fillStyle = C.dark ? PG.mix(C.slate, C.surface, 0.3) : PG.mix(C.slate, C.ink, 0.25); ctx.fillRect(x0, y0, cs, cs); ctx.strokeStyle = PG.rgba(C.surface, 0.18); ctx.lineWidth = 1; ctx.beginPath(); for (let q = 0.25; q < 2; q += 0.5) { ctx.moveTo(x0 + Math.max(0, q - 1) * cs, y0 + Math.min(1, q) * cs); ctx.lineTo(x0 + Math.min(1, q) * cs, y0 + Math.max(0, q - 1) * cs); } ctx.stroke(); continue; }
        if (t === A.PIT || t === A.GOAL) {
          const col = t === A.GOAL ? (g.r[s] >= 0 ? C.green : C.slate) : C.rose;
          ctx.fillStyle = PG.mix(C.surface, col, 0.85); ctx.fillRect(x0, y0, cs, cs);
          if (t === A.PIT) { ctx.beginPath(); ctx.ellipse(x0 + cs / 2, y0 + cs * 0.62, cs * 0.3, cs * 0.12, 0, 0, 7); ctx.fillStyle = PG.rgba(C.ink, 0.35); ctx.fill(); }
          else { ctx.strokeStyle = PG.rgba(C.surface, 0.9); ctx.lineWidth = Math.max(1.5, cs * 0.05); ctx.beginPath(); ctx.moveTo(x0 + cs * 0.2, y0 + cs * 0.62); ctx.lineTo(x0 + cs * 0.2, y0 + cs * 0.14); ctx.lineTo(x0 + cs * 0.44, y0 + cs * 0.23); ctx.lineTo(x0 + cs * 0.2, y0 + cs * 0.32); ctx.stroke(); }
          if (cs >= 18) PG.text(ctx, (g.r[s] > 0 ? '+' : '') + (+g.r[s].toFixed(2)), x0 + cs * (t === A.GOAL ? 0.62 : 0.5), y0 + cs * (t === A.GOAL ? 0.66 : 0.5), { C, bold: true, size: Math.max(9, Math.min(14, cs * 0.3)), align: 'center', color: C.ink, halo: true });
          continue;
        }
        if (!mdp.active[s]) continue;
        if (hid) { ctx.fillStyle = C.surface; ctx.fillRect(x0, y0, cs, cs); continue; }
        if (st.view === 'q' && !mdp.term[s]) {
          const q = qOf(slot, s), cx = x0 + cs / 2, cy = y0 + cs / 2, cor = [[x0, y0], [x0 + cs, y0], [x0 + cs, y0 + cs], [x0, y0 + cs]];
          for (let a = 0; a < 4; a++) {
            const p1 = cor[a], p2 = cor[(a + 1) % 4];
            ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.closePath();
            ctx.fillStyle = heat(q[a], vmax, C); ctx.fill(); ctx.strokeStyle = PG.rgba(C.line, 0.9); ctx.lineWidth = 0.7; ctx.stroke();
            if (st.nums && cs >= 52) { const tx = cx + [0, 1, 0, -1][a] * cs * 0.3, ty = cy + [-1, 0, 1, 0][a] * cs * 0.32; PG.text(ctx, fmtV(q[a], cs), tx, ty, { C, size: Math.max(8, cs * 0.14), align: 'center', color: C.ink }); }
          }
          if (sel && sel.kind === 'tri' && sel.s === s && (sel.slot || 'A') === slot) { const a = sel.a, p1 = cor[a], p2 = cor[(a + 1) % 4]; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.closePath(); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.5; ctx.stroke(); }
        } else if (st.view === 'n' && l) {
          const n = l.visits[s]; ctx.fillStyle = n ? PG.mix(C.surface, C.blue, 0.1 + 0.8 * Math.log(1 + n) / Math.log(1 + nmax)) : C.surface; ctx.fillRect(x0, y0, cs, cs);
          if (st.nums && cs >= 26) PG.text(ctx, String(n), x0 + cs / 2, y0 + cs / 2, { C, size: fs, align: 'center', color: C.ink });
        } else {
          ctx.fillStyle = heat(Vd[s], vmax, C); ctx.fillRect(x0, y0, cs, cs);
          if (!mdp.term[s]) {
            const pi = policyOf(slot, s);
            // one best move: an arrow through the middle of the cell; several: arrows from the middle, longer for a more likely move
            if (pi) for (let a = 0; a < 4; a++) if (pi[a] > 1e-9) { const cx = x0 + cs / 2, cy = y0 + cs / 2, len = cs * (0.14 + 0.22 * Math.sqrt(pi[a])), bk = pi[a] > 0.999 ? len * 0.6 : 0, fw = len - bk * 0.4, dx = [0, 1, 0, -1][a], dy = [-1, 0, 1, 0][a]; PG.arrow(ctx, cx - dx * bk, cy - dy * bk, cx + dx * fw, cy + dy * fw, { color: PG.rgba(C.ink, 0.75), lw: Math.max(1.3, Math.min(3, cs * 0.045)), head: Math.max(4.5, Math.min(11, cs * 0.14)) }); }
            if (st.nums && cs >= 30) PG.text(ctx, fmtV(Vd[s], cs), x0 + 3, y0 + fs * 0.75, { C, size: fs * 0.88, color: C.ink, halo: true });
          }
        }
        if (piState && piState.changed && piState.changed.includes(s) && st.view !== 'n') { ctx.beginPath(); ctx.arc(x0 + cs - 6, y0 + 6, 3.5, 0, 7); ctx.fillStyle = C.purple; ctx.fill(); }
      }
      // wind: a faint upward chevron in each windy column, and its strength under the grid
      g.wind.forEach((w, x) => {
        if (!w) return;
        ctx.fillStyle = PG.rgba(C.blue, 0.08 * w); ctx.fillRect(G.ox + x * cs, G.oy, cs, cs * g.H);
        PG.text(ctx, '↑'.repeat(w), G.ox + x * cs + cs / 2, G.oy + cs * g.H + 9, { C, bold: true, size: 11, align: 'center', color: C.blue });
      });
      // grid lines and start
      ctx.strokeStyle = C.line; ctx.lineWidth = 1;
      ctx.beginPath(); for (let x = 0; x <= g.W; x++) { ctx.moveTo(G.ox + x * cs + 0.5, G.oy); ctx.lineTo(G.ox + x * cs + 0.5, G.oy + g.H * cs); } for (let y = 0; y <= g.H; y++) { ctx.moveTo(G.ox, G.oy + y * cs + 0.5); ctx.lineTo(G.ox + g.W * cs, G.oy + y * cs + 0.5); } ctx.stroke();
      if (g.start >= 0) { const [sx, sy] = cxy(G, g.start); ctx.beginPath(); ctx.arc(sx, sy, cs * 0.36, 0, 7); ctx.strokeStyle = C.blue; ctx.lineWidth = Math.max(1.5, cs * 0.06); ctx.stroke(); if (cs >= 22 && !(st.nums && st.view === 'q' && cs >= 52)) PG.text(ctx, 'S', sx, sy + cs * 0.22, { C, bold: true, size: Math.max(8, cs * 0.2), align: 'center', color: C.blue, halo: true }); }
      // DP: the successor cells of the inspected cell's best action (a mode: the action of the replay stage, or the one clicked)
      let dashA = null;
      if (isDP() && !hid && selS >= 0 && mdp.out[selS]) {
        if (!mixOn()) dashA = sel.kind === 'tri' ? sel.a : 'best';
        else if (st.mx === 'story') dashA = st.rev >= 1 && st.rev <= 4 ? st.rev - 1 : st.rev === 5 ? 'best' : null;
        else dashA = st.act != null ? st.act : 'best';
      }
      if (dashA != null) {
        const src = !mixOn() && sel.kind === 'tri' ? V : prevV || V, b = A.backup(mdp, src, selS), a = dashA === 'best' ? M.argmax(b.map(x => x.q)) : dashA, [x1, y1] = cxy(G, selS);
        b[a].terms.forEach(tm => { const [x2, y2] = cxy(G, tm.fell !== false ? tm.fell : tm.s2); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.strokeStyle = PG.rgba(C.purple, 0.4 + 0.6 * tm.p); ctx.lineWidth = 1 + 3 * tm.p; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]); ctx.beginPath(); ctx.arc(x2, y2, 3 + 3 * tm.p, 0, 7); ctx.fillStyle = C.purple; ctx.fill(); });
      }
      // Showdown: the cells where the two learners' greedy actions share nothing
      if (st.mx === 'showdown' && !hid && LA && LB && st.view !== 'n') {
        ctx.save(); ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.setLineDash([5, 3]);
        for (const s of A.policyDiff(mdp, LA.qs, LB.qs)) { const x0 = G.ox + (s % g.W) * cs, y0 = G.oy + Math.floor(s / g.W) * cs; ctx.strokeRect(x0 + 3, y0 + 3, cs - 6, cs - 6); }
        ctx.restore();
      }
      // Storyteller (learning): the move of the update being replayed
      if (st.mx === 'story' && !isDP() && st.srec && st.rev >= 1 && st.srec.s2 >= 0) {
        const r = st.srec, to = r.fell !== false && r.fell != null ? r.fell : r.s2, [x1, y1] = cxy(G, r.s), [x2, y2] = cxy(G, to);
        if (to !== r.s) PG.arrow(ctx, x1, y1, x2 - (x2 - x1) * 0.25, y2 - (y2 - y1) * 0.25, { color: C.gold, lw: Math.max(2, cs * 0.07), head: Math.max(6, cs * 0.16) });
        else { ctx.beginPath(); ctx.arc(x1, y1 - cs * 0.28, cs * 0.14, 0.3, 2 * Math.PI - 0.3); ctx.strokeStyle = C.gold; ctx.lineWidth = Math.max(2, cs * 0.06); ctx.stroke(); }
      }
      // the greedy routes of the kept runs, side by side in the color of their curves (each a little off the middle of the cells)
      if (!hid && st.path && st.view !== 'n') ghosts().forEach((q, i) => {
        const d = (i - 1.5) * Math.max(3, cs * 0.09); ctx.beginPath();
        q.route.cells.forEach((s, j) => { const [x, y] = cxy(G, s); j ? ctx.lineTo(x + d, y + d) : ctx.moveTo(x + d, y + d); });
        ctx.strokeStyle = PG.rgba(C[q.color], 0.85); ctx.lineWidth = Math.max(2, Math.min(4, cs * 0.05)); ctx.stroke();
      });
      // the greedy path from the start
      if (!hid && st.path && st.view !== 'n' && g.start >= 0) {
        const path = A.greedyPath(mdp, s => qOf(slot, s), g.start, g.W * g.H * 2);
        if (path.length > 1 && (isDP() || (l && l.updates))) {
          ctx.beginPath(); path.forEach((s, i) => { const [x, y] = cxy(G, s); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
          ctx.strokeStyle = PG.rgba(st.scn && !cmpOn() ? C[liveColor()] : C.purple, 0.85); ctx.lineWidth = Math.max(2.4, Math.min(4.5, cs * 0.06)); ctx.setLineDash([Math.min(12, cs * 0.18), Math.min(7, cs * 0.12)]); ctx.stroke(); ctx.setLineDash([]);
        }
      }
      // the agent and the trail of its current episode
      if (!hid && st.mx !== 'story' && l && l.s >= 0) {
        const tr = l.trail.slice(-60);
        ctx.beginPath(); tr.forEach((s, i) => { const [x, y] = cxy(G, s); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.strokeStyle = PG.rgba(C.gold, 0.6); ctx.lineWidth = Math.max(1.5, cs * 0.05); ctx.stroke();
        const [ax, ay] = cxy(G, l.s); ctx.beginPath(); ctx.arc(ax, ay, cs * 0.24, 0, 7); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = sel && sel.kind === 'agent' && sel.slot === slot ? 2.8 : 1.4; ctx.stroke();
      }
      if (selS >= 0 && sel.kind !== 'tri') { const x0 = G.ox + (selS % g.W) * cs, y0 = G.oy + Math.floor(selS / g.W) * cs, mx = mixOn(); ctx.strokeStyle = mx ? C.purple : C.ink; ctx.lineWidth = mx ? 3.5 : 2.5; ctx.strokeRect(x0 + 1.5, y0 + 1.5, cs - 3, cs - 3); }
      if (mixOn() && selS >= 0 && st.act != null && st.view === 'q' && !hid) { const x0 = G.ox + (selS % g.W) * cs, y0 = G.oy + Math.floor(selS / g.W) * cs, cx = x0 + cs / 2, cy = y0 + cs / 2, cor = [[x0, y0], [x0 + cs, y0], [x0 + cs, y0 + cs], [x0, y0 + cs]], p1 = cor[st.act], p2 = cor[(st.act + 1) % 4]; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.closePath(); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.5; ctx.stroke(); }
      // small cells drop their four numbers: the selected cell gets a signed readout beside it (bold: the greedy action)
      if (st.view === 'q' && selS >= 0 && cs < 52 && !hid && mdp.active[selS] && !mdp.term[selS]) {
        const q = qOf(slot, selS), best = A.bestSet(q), flat = q.every(v => v === q[0]), x0 = G.ox + (selS % g.W) * cs, y0 = G.oy + Math.floor(selS / g.W) * cs, bw = 132, bh = 52;
        const sg = v => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(2);
        let bx = x0 + cs + 6; if (bx + bw > f.w - 4) bx = x0 - bw - 6; bx = Math.max(4, bx);
        const by = Math.max(4, Math.min(f.h - bh - 4, y0 + cs / 2 - bh / 2)), mx = bx + bw / 2, my = by + bh / 2;
        ctx.fillStyle = PG.rgba(C.surface, 0.96); ctx.fillRect(bx, by, bw, bh); ctx.strokeStyle = C.ink; ctx.lineWidth = 1; ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, bh - 1);
        [[0, mx, by + 10], [1, bx + bw - 32, my], [2, mx, by + bh - 10], [3, bx + 32, my]].forEach(([a, tx, ty]) => PG.text(ctx, `${GLY[a]} ${sg(q[a])}`, tx, ty, { C, size: 11, mono: true, bold: !flat && best.includes(a), align: 'center', color: C.ink }));
      }
      if (cvs.length > 1) PG.text(ctx, `${slot} · ${NAMES[methodOf(slot)]}${l ? ` · episode ${l.ep}` : ''}`, 8, 11, { C, bold: true, size: 12.5, color: slot === 'A' ? C.blue : C.orange });
      if (st.view === 'n' && !l) PG.text(ctx, 'Visit counts come from a learning agent: choose a learning method.', f.w / 2, G.oy + 14, { C, align: 'center', size: 12.5, halo: true, color: C.ink2 });
      o.G = G;
    }
    /* the chart: the reward (or the moves) of every episode; for dynamic programming the value of the start, or the largest
       change, after every sweep. Kept runs stay in it, each with its name at the end of its curve. */
    const ticks = (lo, hi, n) => { const raw = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(raw))), m = [1, 2, 5, 10].find(q => q * p >= raw * 0.999) * p, o = []; for (let v = Math.ceil(lo / m - 1e-6) * m; v <= hi + m * 1e-6; v += m) o.push(+v.toPrecision(6) || 0); return o; };
    const liveColor = () => (cmpOn() ? 'blue' : verOn() ? PG.SCN_COL[st.sv] : st.scn ? 'teal' : 'blue');
    function rolling(R, n) { const o = []; let s = 0; for (let i = 0; i < R.length; i++) { s += R[i]; if (i >= n) s -= R[i - n]; o.push(s / Math.min(n, i + 1)); } return o; }
    function drawCurve() {
      if (!curve || !curve.visible()) return;
      const f = curve.fit(), ctx = f.ctx, C = PG.col(), dp = isDP(), len = !dp && st.yv === 'len', start = st.dpv === 'start', small = f.w < 520, exact = dp && st.method === 'pi' && piState.exact, gs = ghosts();
      const s0 = curS(), win = s0 && s0.raw ? 1 : 10, LS = dp ? [] : [[LA, liveColor()], [LB, 'orange']].filter(([l]) => l && l.returns.length);
      chartTools.querySelectorAll('[data-c]').forEach(b => { const w = b.dataset.c; if (w === 'thin') { b.hidden = dp || win === 1; b.setAttribute('aria-pressed', String(st.thin)); } if (w === 'len') { b.hidden = dp; b.setAttribute('aria-pressed', String(len)); } if (w === 'dpv') { b.hidden = !dp; b.setAttribute('aria-pressed', String(start)); } if (w === 'clear') b.hidden = !kept.length || cmpOn(); if (w === 'keep') { b.hidden = cmpOn(); b.disabled = !started(live()); } });
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      let x1 = f.w - 14; const x0 = 50, y0 = 58, y1 = f.h - 30, mid = [(x0 + f.w - 14) / 2, (y0 + y1) / 2], title = (t, sub) => { PG.text(ctx, t, 10, small ? 42 : 15, { C, size: 12.5, bold: true }); if (sub && !small) PG.text(ctx, sub, 10, 36, { C, size: 11.5, color: C.ink2 }); };
      const none = t => PG.text(ctx, [t, t.split(': ')[0]], mid[0], mid[1], { C, align: 'center', size: 13, color: C.ink2 });
      curve.X = null;
      // policy iteration with exact evaluation has no sweeps to measure: bars with the number of arrows that turned
      if (exact && !start) {
        const im = dpHist.filter(o => o.imp), mx = Math.max(1, ...im.map(o => o.changed)), bw = Math.min(70, (x1 - x0) / Math.max(4, im.length));
        title('Cells whose arrow turned, per round');
        ctx.strokeStyle = C.ink2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke(); PG.text(ctx, 'round', x1, y1 + 22, { C, size: 11, bold: true, align: 'right', color: C.ink2 });
        if (!im.length) return none('Press Sweep or Play: each press solves for the values or improves once');
        im.forEach((o, i) => { const hh = (y1 - y0 - 8) * o.changed / mx, x = x0 + 8 + i * bw; ctx.fillStyle = C.purple; ctx.fillRect(x, y1 - hh, bw * 0.7, Math.max(1, hh)); PG.text(ctx, String(o.changed), x + bw * 0.35, y1 - hh - 9, { C, size: 12, bold: true, align: 'center' }); PG.text(ctx, String(i + 1), x + bw * 0.35, y1 + 12, { C, size: 11, align: 'center', color: C.ink2, mono: true }); });
        return;
      }
      // the curves: [x, y] with x counted from 1 (0: before the first sweep)
      const dpPts = (h, v0) => (start ? [[0, v0]] : []).concat(h.filter(o => !o.imp).map((o, j) => [j + 1, start ? o.v : o.d])).filter(q => isFinite(q[1]) && (start || q[1] > 0));
      const epPts = R => rolling(R, win).map((v, i) => [i + 1, v]);
      const SR = gs.map(q => ({ name: q.name, c: C[q.color], w: 2.4, pts: dp ? dpPts(q.hist, 0) : epPts(len ? q.len : q.ret) }));
      if (dp && dpHist.length) SR.push({ name: verOn() ? shortName(s0.variants[st.sv]) : '', c: C[liveColor()], w: 3.2, pts: dpPts(dpHist, dpV0), live: true });
      LS.forEach(([l, c], i) => SR.push({ name: cmpOn() ? 'AB'[i] + ' · ' + NAMES[i ? st.cmp : st.method] : verOn() ? shortName(s0.variants[st.sv]) : '', c: C[c], w: 3.2, pts: epPts(len ? l.lengths : l.returns), raw: st.thin && win > 1 ? (len ? l.lengths : l.returns) : null, live: true }));
      // names stand to the right of the curves where there is room for them
      const names = SR.map(q => q.name).filter(Boolean), beside = names.length > 0 && !small;
      if (beside) { ctx.font = `700 12px ${C.font}`; x1 -= Math.max(...names.map(n => ctx.measureText(n).width)) + 12; }
      const log = dp && !start, unit = dp ? (exact && !gs.length ? 'round' : gs.some(q => q.exact) || exact ? 'sweep (policy iteration: round)' : 'sweep') : 'episode';
      title(dp ? (start ? 'Value of the start S' : 'Largest change of a value') : len ? 'Moves per episode' : 'Reward per episode',
        dp ? (start ? 'after every sweep over the cells' : `max |ΔV| of every sweep, log scale${st.method === 'pi' ? '; purple lines: the arrows were improved' : ''}`) : win === 1 ? 'every episode' : (len ? 'moves until the episode ended' : 'sum of its rewards') + (st.thin ? '; thick: average of the last 10' : ', average of the last 10'));
      // the range of the picture
      const ys = SR.flatMap(q => q.pts.map(r => r[1]).concat(q.raw || [])).sort((a, b) => a - b);
      let lo = 0, hi = 1, xe = 10;
      if (ys.length && log) { lo = Math.floor(Math.log10(ys[0])); hi = Math.max(lo + 1, Math.ceil(Math.log10(ys[ys.length - 1]))); }
      else if (ys.length) { lo = dp || len ? Math.min(0, ys[0]) : ys[Math.floor(0.04 * (ys.length - 1))]; hi = Math.max(dp || len ? 0 : -Infinity, ys[ys.length - 1]); if (hi - lo < 1e-9) { lo -= 1; hi += 1; } const pad = (hi - lo) * 0.06; hi += pad; if (lo < 0 || !(dp || len)) lo -= pad; }
      if (SR.length) xe = Math.max(...SR.map(q => q.pts.length ? q.pts[q.pts.length - 1][0] : 2));
      // the value of the start: the axis ends soon after the last curve has settled, not at the last invisible change
      if (dp && start && SR.length) { let e = 6; SR.forEach(q => { const v = q.pts[q.pts.length - 1][1]; q.pts.forEach(r => { if (Math.abs(r[1] - v) > 0.01 * (hi - lo)) e = Math.max(e, r[0] + 1); }); }); xe = Math.min(xe, Math.ceil(e * 1.25)); }
      xe = Math.max(xe, dp ? 2 : 2);
      if (dp && start) SR.forEach(q => { const e = q.pts[q.pts.length - 1]; if ((!q.live || dpHist[dpHist.length - 1].d <= 1e-10) && e[0] < xe) q.pts.push([xe, e[1]]); });   // a settled value stays: its curve goes on to the edge
      const from = dp && start ? 0 : 1, X = v => x0 + (x1 - x0) * (v - from) / (xe - from), Y = v => { const t = ((log ? Math.log10(Math.max(1e-300, v)) : v) - lo) / (hi - lo); return y1 - (y1 - y0) * M.clamp(t, 0, 1); };
      // grid and axes
      ctx.lineWidth = 1;
      if (ys.length) {
        const yt = log ? Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).filter((_, i) => i % Math.ceil((hi - lo + 1) / 6) === 0).map(e => Math.pow(10, e)) : ticks(lo, hi, y1 - y0 > 110 ? 5 : 3);
        yt.forEach(v => { ctx.strokeStyle = PG.rgba(!log && v === 0 ? C.ink2 : C.line, !log && v === 0 ? 0.6 : 0.8); ctx.beginPath(); ctx.moveTo(x0, Y(v)); ctx.lineTo(x1, Y(v)); ctx.stroke(); PG.text(ctx, log ? (v >= 0.01 && v <= 100 ? String(+v.toPrecision(1)) : '1e' + Math.round(Math.log10(v))) : String(v).replace('-', '−'), x0 - 6, Y(v), { C, size: 11, align: 'right', color: C.ink2, mono: true }); });
        const xt = ticks(from, xe, small ? 4 : 7).filter(v => v % 1 === 0); if (from === 1 && xt[0] !== 1 && (!xt.length || X(xt[0]) - x0 > 22)) xt.unshift(1);
        xt.forEach(v => { ctx.strokeStyle = C.ink2; ctx.beginPath(); ctx.moveTo(X(v), y1); ctx.lineTo(X(v), y1 + 4); ctx.stroke(); PG.text(ctx, String(v), X(v), y1 + 12, { C, size: 11, align: 'center', color: C.ink2, mono: true }); });
      }
      ctx.strokeStyle = C.ink2; ctx.beginPath(); ctx.moveTo(x0, y0 - 4); ctx.lineTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke();
      PG.text(ctx, unit, x1, y1 + 23, { C, size: 11, bold: true, align: 'right', color: C.ink2 });
      if (!SR.length) return none(dp ? 'Press Sweep or Play: the curve appears here' : 'Press Play or run some episodes: the curve appears here');
      // the curves, thinned to the width of the picture
      ctx.save(); ctx.beginPath(); ctx.rect(x0, y0 - 5, x1 - x0 + 3, y1 - y0 + 8); ctx.clip();
      const line = (pts, c, w) => { const st1 = Math.max(1, Math.floor(pts.length / 900)); ctx.beginPath(); pts.forEach((q, i) => { if (i % st1 && i !== pts.length - 1) return; i ? ctx.lineTo(X(q[0]), Y(q[1])) : ctx.moveTo(X(q[0]), Y(q[1])); }); ctx.strokeStyle = c; ctx.lineWidth = w; ctx.stroke(); };
      if (dp && st.method === 'pi' && !exact) { let j = 0; dpHist.forEach(o => { if (!o.imp) { j++; return; } ctx.strokeStyle = PG.rgba(C.purple, 0.55); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X(j + 0.5), y0); ctx.lineTo(X(j + 0.5), y1); ctx.stroke(); }); }
      SR.forEach(q => { if (q.raw) line(q.raw.map((v, i) => [i + 1, v]), PG.rgba(q.c, 0.32), 1); });
      SR.forEach(q => { line(q.pts, q.c, q.w); if (q.pts.length < 16) q.pts.forEach(r => { if (dp && start && !q.live && r[0] === xe) return; ctx.beginPath(); ctx.arc(X(r[0]), Y(r[1]), q.live ? 3.6 : 2.8, 0, 7); ctx.fillStyle = q.c; ctx.fill(); }); });
      ctx.restore();
      // names at the ends, moved apart where they would overlap
      const tags = SR.filter(q => q.name).map(q => { const e = q.pts.filter(r => r[0] <= xe).pop(); return { s: q.name, x: X(e[0]), y: Y(e[1]) - (beside ? 0 : 9), c: q.c }; }).sort((a, b) => b.y - a.y);
      tags.forEach((t, i) => { t.y = Math.min(t.y, i ? tags[i - 1].y - 14 : y1 - 8); }); for (let i = tags.length - 1, lim = y0 + 3; i >= 0; i--, lim += 14) if (tags[i].y < lim) tags[i].y = lim;
      tags.forEach(t => { const r = !beside && t.x > x1 - 130; PG.text(ctx, t.s, r ? Math.min(t.x, x1 - 2) : t.x + 6, t.y, { C, size: 12, bold: true, halo: true, color: t.c, align: r ? 'right' : 'left' }); });
      const sel = insp.active();
      if (!dp && sel && sel.kind === 'ep' && LS.length) {
        const x = X(sel.id + 1), rt = x > mid[0]; ctx.strokeStyle = C.purple; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke();
        PG.text(ctx, `episode ${sel.id + 1}: ` + LS.filter(([l]) => sel.id < l.returns.length).map(([l]) => F(l.returns[sel.id], 1) + ` in ${l.lengths[sel.id]} moves`).join(' and '), x + (rt ? -7 : 7), y1 - 12, { C, size: 12, bold: true, halo: true, align: rt ? 'right' : 'left' });
      }
      curve.X = X; curve.from = from; curve.xe = xe; curve.x0 = x0; curve.w = x1 - x0;
    }
    function draw() { cvs.forEach(drawGrid); drawCurve(); }
    let lastRefresh = 0;
    function frame(force) {
      draw(); metrics(); paintResults();
      const now = performance.now();
      if (force === true || !runner || !runner.playing() || now - lastRefresh > 350) { lastRefresh = now; insp.refresh(); renderMix(); }
    }
    function metrics() {
      if (isDP()) {
        const last = dpHist.length ? dpHist[dpHist.length - 1].d : NaN;
        metLabels(['Sweeps', 'max |ΔV|', 'V(start)']);
        met.set(String(k), dpHist.length ? F(last, 2) : '–', F(V[g.start], 3));
        let note = '';
        if (st.method === 'pi') note = piState.error ? piState.error : `Policy iteration: round ${piState.iter + (piState.done ? 0 : 1)}, ${piState.done ? 'done: the policy is stable, so it is optimal' : piState.phase === 'eval' ? 'evaluating the current policy' : 'next: improve the policy (act greedily)'}.${piState.changed.length && !piState.done ? ` The last improvement changed ${piState.changed.length} cells (purple dots).` : ''}`;
        else if (st.method === 'vi') note = dpHist.length && last <= 1e-10 ? `Converged after ${k} sweeps: V satisfies the Bellman optimality equation.` : 'Each sweep backs up every cell once from the previous values.';
        else note = (st.pe === 'custom' ? 'Evaluating your arrows. ' : 'Evaluating the uniform random policy. ') + (peExact ? `The exact value of the start is ${F(peExact[g.start], 3)}.` : 'This policy never ends from some cell, so with γ = 1 its values are infinite.');
        metNote.textContent = note; if (runner) runner.info(st.method === 'pi' ? (piState.done ? 'stable' : piState.phase) : '');
        return;
      }
      metLabels(['Episodes', 'Last return', 'Avg last 20']);
      const R = LA.returns, avg = R.length ? R.slice(-20).reduce((a, b) => a + b, 0) / Math.min(20, R.length) : NaN;
      met.set(String(LA.ep), R.length ? F(R[R.length - 1], 2) : '–', R.length ? F(avg, 2) : '–');
      let note = `${NAMES[st.method]}: ${LA.steps} steps, ε now ${F(LA.epsNow(), 3)}.`;
      const cut = LA.truncated.filter(x => x).length; if (cut) note += ` ${cut} episode${cut === 1 ? '' : 's'} hit the step cap.`;
      if (LB) { const RB = LB.returns, ab = RB.length ? RB.slice(-20).reduce((a, b) => a + b, 0) / Math.min(20, RB.length) : NaN; note += ` B (${NAMES[st.cmp]}): average of the last 20 returns ${F(ab, 2)}.`; }
      metNote.textContent = note; if (runner) runner.info(LA.s >= 0 ? `ep ${LA.ep}, t ${LA.t}` : '');
    }
    function metLabels(ls) { met.el.querySelectorAll('.pg-mt span').forEach((sp, i) => (sp.textContent = ls[i])); }

    /* ---------- pointer ---------- */
    let stroke = null;
    function paintCell(s, x) {
      const tool = st.tool;
      if (tool === 'wind') { g.wind[x] = ((g.wind[x] || 0) + 1) % 3; return true; }
      if (tool === 'start') { if (g.t[s] !== A.EMPTY) return false; g.start = s; return true; }
      if (tool === 'arrow') { if (st.method !== 'pe' || st.pe !== 'custom' || !mdp.out[s]) return false; acts[s] = (acts[s] + 1) % 4; return true; }
      const type = { wall: A.WALL, pit: A.PIT, goal: A.GOAL }[tool];
      if (type == null) return false;
      if (stroke.mode == null) stroke.mode = g.t[s] === type ? 'erase' : 'paint';
      const want = stroke.mode === 'erase' ? (g.t[s] === type ? A.EMPTY : g.t[s]) : type;
      if (g.t[s] === want) return false;
      g.t[s] = want; g.r[s] = want === A.GOAL ? sGoal.get() : want === A.PIT ? sPit.get() : 0;
      return true;
    }
    function afterEdit() {
      if (st.tool === 'arrow') { ver++; stopStory(); st.rev = -1; peExact = null; piCur = null; prevV = null; try { peExact = A.evalExact(mdp, currentPi()); } catch (e) { peExact = null; } dpHist = []; k = 0; if (st.mx === 'guess') prepGuess(); frame(true); save(); return; }
      st.edited = true; rebuild();
    }
    function attach(o) {
      const el = o.c.el;
      const toHit = p => (o.G ? hit(o.G, p) : null);
      const selAt = p => {
        const h = toHit(p); if (!h) return null;
        const l = learnerOf(o.slot);
        if (l && l.s >= 0) { const [ax, ay] = cxy(o.G, l.s); if (Math.hypot(p.x - ax, p.y - ay) < o.G.cs * 0.26) return { kind: 'agent', id: o.slot, slot: o.slot }; }
        if (st.view === 'q' && mdp.out[h.s]) return { kind: 'tri', id: o.slot + (h.s * 4 + h.a), s: h.s, a: h.a, slot: o.slot };
        return { kind: 'cell', id: o.slot + h.s, s: h.s, slot: o.slot };
      };
      PG.pointer(el, {
        down: p => {
          if (st.tool === 'inspect') return false;
          const h = toHit(p); if (!h) return false;
          runner.stop(); stroke = { mode: null, done: new Set([h.s]), changed: false, col: h.x };
          stroke.changed = paintCell(h.s, h.x);
          if (st.tool === 'wind' || st.tool === 'start' || st.tool === 'arrow') { if (stroke.changed) afterEdit(); stroke.changed = false; }
          else if (stroke.changed) { mdp = A.build(g); draw(); }
          return true;
        },
        drag: p => {
          if (!stroke || !['wall', 'pit', 'goal'].includes(st.tool)) return;
          const h = toHit(p); if (!h || stroke.done.has(h.s)) return;
          stroke.done.add(h.s); if (paintCell(h.s, h.x)) { stroke.changed = true; A.fixStart(g); mdp = A.build(g); draw(); }
        },
        up: () => { if (stroke && stroke.changed) afterEdit(); stroke = null; },
        // in a mode a click picks the mode's cell (the panel explains it); hovering the grid explains nothing
        click: p => { if (st.tool !== 'inspect') return; if (mixOn()) { const h = toHit(p); if (h) focusCell(h.s, h.a); return; } const s = selAt(p); insp.toggle(s); draw(); },
        hover: p => { if (st.tool !== 'inspect' || mixOn()) return; insp.hover(selAt(p)); if (!insp.pinned) drawSoon(); },
        leave: () => { if (mixOn()) return; insp.hover(null); drawSoon(); }
      });
      PG.keys(el, { at: 'the grid' });
      el.addEventListener('keydown', e => {
        const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
        if (mixOn()) {   // the arrow keys walk the mode's cell over the states
          if (!d) return; e.preventDefault();
          let x = st.cell % g.W, y = Math.floor(st.cell / g.W);
          for (let i = 0; i < Math.max(g.W, g.H); i++) { x = M.clamp(x + d[0], 0, g.W - 1); y = M.clamp(y + d[1], 0, g.H - 1); const s = y * g.W + x; if (mdp.out[s]) { focusCell(s, null); break; } }
          return;
        }
        const cur = insp.pinned && insp.pinned.s != null ? insp.pinned.s : g.start;
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); insp.pin({ kind: 'cell', id: o.slot + g.start, s: g.start, slot: o.slot }); draw(); }
        else if (d) { e.preventDefault(); const x = M.clamp((cur % g.W) + d[0], 0, g.W - 1), y = M.clamp(Math.floor(cur / g.W) + d[1], 0, g.H - 1), s = y * g.W + x; insp.pin({ kind: 'cell', id: o.slot + s, s, slot: o.slot }); draw(); }
      });
    }
    function attachCurve() {
      chartTools = PG.el(curve.wrap, 'div', 'rl-ct');
      chartTools.innerHTML = '<button type="button" data-c="thin" title="Also draw every single episode as a thin line">Each episode</button><button type="button" data-c="len" title="Draw how many moves each episode took instead of its reward">Moves</button><button type="button" data-c="dpv" title="Draw what the start is worth after every sweep instead of the largest change">Value of S</button><button type="button" data-c="keep" title="Keep this curve in the chart, then change a setting and run again">Keep curve</button><button type="button" data-c="clear" title="Remove the kept curves and routes" hidden>Clear</button>';
      chartTools.addEventListener('click', e => { const b = e.target.closest('button'); if (b) chartTool(b); });
      const sel = p => { if (mixOn() || isDP() || !curve.X || !LA || !LA.returns.length) return null; const i = Math.round((p.x - curve.x0) / curve.w * (curve.xe - 1)); if (i < 0 || i >= Math.max(LA.returns.length, LB ? LB.returns.length : 0)) return null; return { kind: 'ep', id: i }; };
      PG.pointer(curve.el, { click: p => { insp.toggle(sel(p)); draw(); }, hover: p => { insp.hover(sel(p)); if (!insp.pinned) drawSoon(); }, leave: () => { insp.hover(null); drawSoon(); } });
    }
    let dsoon = 0;
    const drawSoon = () => { cancelAnimationFrame(dsoon); dsoon = requestAnimationFrame(draw); };

    /* ---------- Inspector ---------- */
    const IDLE = {
      pe: { tex: ['V_{k+1}(s)=\\sum_a \\pi(a\\mid s)\\sum_{s\'} p(s\'\\mid s,a)\\,\\big[r+\\gamma V_k(s\')\\big]', '(I-\\gamma P_\\pi)\\,V_\\pi=r_\\pi'], body: '<p>Policy evaluation asks: if you follow the policy π forever, how much reward do you collect from each cell? Each sweep replaces every value by the average, over the policy\'s actions and the world\'s outcomes, of the reward plus the discounted value of where you land. The sweeps converge to the exact answer of a linear system.</p>' },
      vi: { tex: ['V_{k+1}(s)=\\max_a \\sum_{s\'} p(s\'\\mid s,a)\\,\\big[r+\\gamma V_k(s\')\\big]'], body: '<p>Value iteration does the same backup but takes the best action instead of the policy\'s average. Values spread outward from the rewards one cell per sweep. When nothing changes any more, V solves the Bellman optimality equation and the arrows (greedy actions) form an optimal policy.</p>' },
      pi: { tex: ['\\text{evaluate: } V_\\pi(s)=\\sum_a\\pi(a\\mid s)\\,Q_\\pi(s,a)', '\\text{improve: } \\pi\'(s)=\\arg\\max_a \\sum_{s\'}p(s\'\\mid s,a)\\big[r+\\gamma V_\\pi(s\')\\big]'], body: '<p>Policy iteration alternates two phases. It evaluates the current policy completely, then improves it by acting greedily with respect to those values. Each improvement can only help, and there are finitely many policies, so it stops after a few rounds with an optimal policy.</p>' },
      mc: { tex: ['G_t=r_{t+1}+\\gamma r_{t+2}+\\gamma^2 r_{t+3}+\\dots', 'Q(s,a)\\leftarrow Q(s,a)+\\tfrac{1}{N(s,a)}\\big[G_t-Q(s,a)\\big]'], body: '<p>Monte Carlo control plays a whole episode with an ε-greedy policy, then, for the first visit of each state-action pair, moves Q toward the return G that actually followed. It needs no model and does not bootstrap, but it learns only when an episode ends.</p>' },
      sarsa: { tex: ['Q(s,a)\\leftarrow Q(s,a)+\\alpha\\big[r+\\gamma Q(s\',a\')-Q(s,a)\\big]'], body: '<p>SARSA (state, action, reward, next state, next action) is temporal-difference (TD) learning on the policy you follow: the target uses the action a\' you will really take next, exploration included. On the cliff it learns the safe path, because it knows it sometimes stumbles.</p>' },
      esarsa: { tex: ['Q(s,a)\\leftarrow Q(s,a)+\\alpha\\Big[r+\\gamma\\sum_{a\'}\\pi(a\'\\mid s\')Q(s\',a\')-Q(s,a)\\Big]'], body: '<p>Expected SARSA replaces the sampled next action by the average over the ε-greedy policy. Same answer as SARSA on average, with less noise in each update.</p>' },
      q: { tex: ['Q(s,a)\\leftarrow Q(s,a)+\\alpha\\big[r+\\gamma \\max_{a\'}Q(s\',a\')-Q(s,a)\\big]'], body: '<p>Q-learning is off-policy temporal-difference (TD) learning: it explores with ε-greedy but its target assumes you act greedily afterwards. It learns the optimal values, so on the cliff it walks the edge (and falls in while exploring).</p>' },
      dyna: { tex: ['\\text{real step: Q-learning update, then } \\hat M(s,a)\\leftarrow(r,s\')', '\\text{n times: pick a seen }(s,a),\\ (r,s\')=\\hat M(s,a),\\ \\text{Q-learning update}'], body: '<p>Dyna-Q learns a model of the world from its own experience (the last outcome seen for each state and action) and replays it: n extra planning updates per real step. With n = 0 it is plain Q-learning. The model remembers only the last outcome, so it is exact only when moves do not slip.</p>' }
    };
    function idle() {
      const m = st.method, c = IDLE[m];
      const rows = [['discount γ', F(g.gamma, 2)], ['reward per step', F(g.step, 2)], ['slip', F(g.slip, 2)], ['states', String(mdp.S.length) + ' (+ ' + (mdp.n - mdp.S.length - g.t.filter(t => t === A.WALL).length) + ' terminal or pits)']];
      if (LEARN.includes(m)) rows.push(['α, ε, decay', `${m === 'mc' ? '1/N' : F(st.alpha, 2)}, ${F(st.eps, 2)}, ${F(st.decay, 3)}`]);
      if (m === 'dyna') rows.push(['planning steps n', String(st.n)]);
      if (m === 'pe' && peExact) rows.push(['exact V(start)', F(peExact[g.start], 4)], ['current V(start)', F(V[g.start], 4)]);
      return { kicker: NAMES[m] + (cmpOn() ? ' vs ' + NAMES[st.cmp] : ''), title: DP.includes(m) ? 'Dynamic programming: the model is known' : 'Learning from experience: no model', body: c.body + '<p>The world is a Markov decision process (MDP): in each cell (state) you pick an action, the world picks the next cell (perhaps with slip and wind) and pays a reward on entering it. Goals and pits that end the episode are terminal: their value is 0.</p>', tex: c.tex, rows, foot: 'Click a cell to see its backup or its last update with the numbers. ' + (st.view === 'q' ? 'In the Q view, click one of the four triangles.' : 'Switch the view to Q(s,a) to inspect single actions.') + (LEARN.includes(m) ? ' Click the yellow agent for its current episode, or the curve for one episode.' : '') };
    }
    const qBars = (q, best, C, label) => (ctx, w, h) => {
      const lo = Math.min(0, ...q), hi = Math.max(0, ...q), rng = Math.max(1e-9, hi - lo), bw = (w - 40) / 4, Y = v => 16 + (h - 34) * (1 - (v - lo) / rng);
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(20, Y(0)); ctx.lineTo(w - 20, Y(0)); ctx.stroke();
      q.forEach((v, a) => { const x = 20 + a * bw + bw * 0.15; ctx.fillStyle = best.includes(a) ? C.purple : PG.rgba(C.blue, 0.7); ctx.fillRect(x, Math.min(Y(v), Y(0)), bw * 0.7, Math.abs(Y(v) - Y(0)) || 1); PG.text(ctx, GLY[a] + ' ' + F(v, 2), x + bw * 0.35, h - 8, { C, size: 10.5, align: 'center', color: C.ink2 }); });
      PG.text(ctx, label, 8, 8, { C, size: 10.5, color: C.ink2 });
    };
    function dpCell(s, sel, C) {
      const src = sel.kind === 'tri' ? V : prevV || V, b = A.backup(mdp, src, s), q = b.map(x => x.q), gam = g.gamma, B = A.bestSet(q);
      const m = st.method, pi = m === 'pe' ? currentPi()[s] : m === 'pi' ? piState.pi[s] : null;
      const kStr = lastKind === 'exact' || lastKind === 'improve' ? 'the current values' : prevV ? `k=${k - 1}` : 'k=0';
      const line = a => `Q(s,${ARW[a]})=` + b[a].terms.map(t => `${T.n(t.p, 2)}\\,[${T.n(t.r, 2)}+${T.n(gam, 2)}\\cdot ${pn(t.v, 3)}]`).join('+') + `=${T.n(q[a], 3)}`;
      const evalPhase = m === 'pe' || (m === 'pi' && lastKind !== 'improve' && !piState.done);
      let tex, body, res;
      if (sel.kind === 'tri') {
        const a = sel.a;
        return { kicker: `Cell ${cellName(s)} · action ${A.ANAME[a]}`, title: `Q(s, ${A.ANAME[a]}) = ${F(q[a], 3)}`, color: C.purple,
          body: `<p>The value of moving ${A.ANAME[a]} from this cell, as the triangle shows it: average, over the possible outcomes, the reward plus γ times the current value of where you land. An outcome that enters a terminal cell counts V = 0.</p>`,
          tex: [line(a)], rows: [['outcome', 'p · (r + γ V)']].concat(b[a].terms.map(t => [`→ ${cellName(t.fell !== false ? t.fell : t.s2)}${t.term ? ' (terminal)' : t.fell !== false ? ' (pit, back to start)' : ''}${t.dirs.length && t.dirs[0] !== a ? ` (slipped ${A.ANAME[t.dirs[0]]})` : ''}`, `${F(t.p, 2)} · (${F(t.r, 2)} + ${F(gam, 2)}·${F(t.v, 3)}) = ${F(t.p * (t.r + gam * t.v), 3)}`])) };
      }
      if (m === 'vi' || (m === 'pi' && !evalPhase)) {
        res = Math.max(...q);
        body = m === 'vi' ? `<p>Value iteration backs up each action from the values of the previous sweep and keeps the best. This gives the value drawn now${prevV ? '' : ' (no sweep yet: this is what the first sweep will give)'}.</p>` : `<p>Improvement: from the values of the current policy, the new policy picks the best action(s) here (the arrows). ${piState.done ? 'Nothing changed anywhere, so the policy is optimal.' : ''}</p>`;
        tex = [0, 1, 2, 3].map(line).concat([`V(s)=\\max_a Q(s,a)=${T.n(res, 3)}\\quad(${B.map(a => ARW[a]).join(',')})`]);
      } else {
        res = pi.reduce((t, p, a) => t + p * q[a], 0);
        body = lastKind === 'exact' ? '<p>Exact evaluation solved the linear system, so V is a fixed point of its own backup: averaging the policy\'s actions\' backups from V gives V again.</p>' : `<p>${m === 'pe' ? (st.pe === 'custom' ? 'Your policy' : 'The random policy') : 'The current policy'} averages its actions' backups (from the values of the previous sweep). This gives the value drawn now${prevV ? '' : ' (no sweep yet: this is what the first sweep will give)'}.</p>`;
        tex = [0, 1, 2, 3].filter(a => pi[a] > 0).map(line).concat([`V(s)=\\sum_a\\pi(a\\mid s)Q(s,a)=` + [0, 1, 2, 3].filter(a => pi[a] > 0).map(a => `${T.n(pi[a], 2)}\\cdot${pn(q[a], 3)}`).join('+') + `=${T.n(res, 3)}`]);
      }
      const rows = [['action', 'Q(s, a)']].concat(q.map((v, a) => [`${GLY[a]} ${A.ANAME[a]}${B.includes(a) ? ' <span class="rl-star">★ greedy</span>' : ''}`, F(v, 4)]));
      rows.push(['value drawn V(s)', F(V[s], 4)]);
      if (m === 'pe' && peExact) rows.push(['exact V_π(s)', F(peExact[s], 4)]);
      return { kicker: `Cell ${cellName(s)} · ${prevV ? 'sweep ' + k : 'before the first sweep'}`, title: `The Bellman backup gives ${F(res, 3)}`, color: C.purple, body: body + `<p>Each line: probability × (reward + γ × value of the next cell, ${kStr}). The purple dashes on the grid lead to the outcomes of the ${sel.kind === 'tri' ? 'chosen' : 'best'} action.</p>`, tex, rows, mini: qBars(q, B, C, 'Q(s, a) of the four actions; purple: greedy') };
    }
    function updateTex(rec, gam) {
      const sa = `Q(${cellName(rec.s)},${ARW[rec.a]})`;
      if (rec.kind === 'mc') return [`G=${T.n(rec.G, 3)}\\ \\text{(return after the first visit${rec.cut ? ', cut off at the cap' : ''})}`, `${sa}\\leftarrow ${pn(rec.old, 3)}+\\tfrac{1}{${rec.Nk}}\\big[${T.n(rec.G, 3)}-${pn(rec.old, 3)}\\big]=${T.n(rec.neu, 3)}`];
      let tgt;
      if (rec.term) tgt = `\\text{target}=r=${T.n(rec.r, 3)}\\quad(s'\\text{ is terminal: bootstrap }0)`;
      else if (rec.kind === 'sarsa') tgt = `\\text{target}=r+\\gamma Q(s',${ARW[rec.a2]})=${T.n(rec.r, 2)}+${T.n(gam, 2)}\\cdot${pn((rec.target - rec.r) / (gam || 1), 3)}=${T.n(rec.target, 3)}`;
      else if (rec.kind === 'esarsa') tgt = `\\text{target}=r+\\gamma\\sum_{a'}\\pi(a'\\mid s')Q(s',a')=${T.n(rec.r, 2)}+${T.n(gam, 2)}\\cdot${pn((rec.target - rec.r) / (gam || 1), 3)}=${T.n(rec.target, 3)}`;
      else tgt = `\\text{target}=r+\\gamma\\max_{a'}Q(s',a')=${T.n(rec.r, 2)}+${T.n(gam, 2)}\\cdot${pn((rec.target - rec.r) / (gam || 1), 3)}=${T.n(rec.target, 3)}`;
      return [tgt, `${sa}\\leftarrow ${pn(rec.old, 3)}+${T.n(rec.alpha, 2)}\\big[${T.n(rec.target, 3)}-${pn(rec.old, 3)}\\big]=${T.n(rec.neu, 3)}`];
    }
    function recText(rec) {
      if (rec.kind === 'mc') return `<p>Episode ${rec.ep + 1} ended after ${rec.len} steps${rec.cut ? ' (cut off at the step cap, so this return stops early and undercounts)' : ''}. Its first visit to this cell with action ${A.ANAME[rec.a]} was at step ${rec.t}; Monte Carlo averaged the return that followed into Q.</p>`;
      if (rec.kind === 'plan') return `<p>A <b>planning</b> update (number ${rec.planOf} after a real step): Dyna-Q replayed its remembered outcome of ${A.ANAME[rec.a]} here (reward ${F(rec.r, 2)}, next cell ${cellName(rec.s2)}).</p>`;
      return `<p>Episode ${rec.ep + 1}, step ${rec.t}: from ${cellName(rec.s)} the agent chose ${A.ANAME[rec.a]}${rec.T && rec.T.probs ? '' : ''}, received ${F(rec.r, 2)} and landed in ${cellName(rec.s2)}${rec.fell !== false && rec.fell != null ? ' (it fell into the pit and went back to the start)' : ''}${rec.term ? ', a terminal cell' : ''}.</p>`;
    }
    function compareTargets(rec, gam) {
      if (!rec.T || rec.term || rec.kind === 'mc' || rec.kind === 'plan' || rec.a2 == null) return '';
      const T3 = rec.T, greedy = T3.probs ? A.bestSet(T3.probs, 1e-12) : [], expl = !greedy.includes(rec.a2);
      return `<div class="rl-diff"><b>The same transition, three targets.</b> Next action a' = ${GLY[rec.a2]} ${A.ANAME[rec.a2]} (${expl ? 'an exploratory, non-greedy move' : 'greedy'}).<br>SARSA: r + γ Q(s', a') = ${F(T3.sarsa, 3)}<br>Q-learning: r + γ max Q(s', ·) = ${F(T3.q, 3)}<br>Expected SARSA: r + γ Σ π Q = ${F(T3.exp, 3)}<br>${Math.abs(T3.sarsa - T3.q) > 1e-9 ? 'They differ because a\' is not the greedy action: SARSA charges you for the exploration you will really do; Q-learning assumes you will act greedily.' : 'Here a\' is greedy, so SARSA and Q-learning agree.'}</div>`;
    }
    const histMini = (h, C, label) => (ctx, w, hh) => {
      if (!h || h.length < 2) { PG.text(ctx, 'Only one update so far.', w / 2, hh / 2, { C, align: 'center', size: 11, color: C.ink2 }); return; }
      const lo = Math.min(...h), hi = Math.max(...h), rg = Math.max(1e-9, hi - lo), X = i => 12 + (w - 24) * i / (h.length - 1), Y = v => 18 + (hh - 30) * (1 - (v - lo) / rg);
      ctx.beginPath(); h.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)))); ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.stroke();
      PG.text(ctx, label, 8, 8, { C, size: 10.5, color: C.ink2 }); PG.text(ctx, F(hi, 2), w - 8, 18, { C, size: 10, align: 'right', color: C.ink2, mono: true }); PG.text(ctx, F(lo, 2), w - 8, hh - 10, { C, size: 10, align: 'right', color: C.ink2, mono: true });
    };
    function learnCell(s, sel, C) {
      const l = learnerOf(sel.slot), gam = g.gamma, q = l.qs(s), B = A.bestSet(q), probs = l.probs(s), meth = methodOf(sel.slot);
      const tag = cvs.length > 1 ? `${sel.slot} · ${NAMES[meth]} · ` : '';
      if (sel.kind === 'tri') {
        const a = sel.a, rec = l.last[s * 4 + a];
        return { kicker: `${tag}Cell ${cellName(s)} · action ${A.ANAME[a]}`, title: `Q(s, ${A.ANAME[a]}) = ${F(q[a], 3)}`, color: C.purple,
          body: rec ? `<p>Last update of this action (update ${rec.n} of ${l.updates}):</p>` + recText(rec) + compareTargets(rec, gam) : '<p>The agent has not tried this action here yet: Q keeps its initial value 0.</p>',
          tex: rec ? updateTex(rec, gam) : null, rows: [['times taken N(s, a)', String(l.NSA[s * 4 + a])], ['probability now (ε-greedy)', F(probs[a], 3)], ['greedy here?', B.includes(a) ? 'yes' : 'no']], mini: rec ? histMini(l.hist[s * 4 + a], C, 'Q(s, a) after each of its updates') : null };
      }
      const rec = l.lastAt[s];
      const rows = [['action', 'Q(s, a) · π(a|s)']].concat(q.map((v, a) => [`${GLY[a]} ${A.ANAME[a]}${B.includes(a) && !q.every(x => x === q[0]) ? ' <span class="rl-star">★</span>' : ''}`, `${F(v, 3)} · ${F(probs[a], 2)}`]));
      rows.push(['visits to this cell', String(l.visits[s])], ['V(s) = max Q', F(Math.max(...q), 3)]);
      if (LB && LA) { const o = sel.slot === 'B' ? LA : LB, qo = o.qs(s); rows.push([`${sel.slot === 'B' ? 'A' : 'B'} (${NAMES[methodOf(sel.slot === 'B' ? 'A' : 'B')]}): V, greedy`, `${F(Math.max(...qo), 3)}, ${A.bestSet(qo).map(a => GLY[a]).join('')}`]); }
      return { kicker: `${tag}Cell ${cellName(s)}`, title: rec ? `Last update here: Q(s, ${A.ANAME[rec.a]}) → ${F(rec.neu, 3)}` : 'Not updated yet', color: C.purple,
        body: rec ? recText(rec) + compareTargets(rec, gam) : '<p>No update has touched this cell yet. Run some steps or episodes.</p>', tex: rec ? updateTex(rec, gam) : null, rows, mini: qBars(q, q.every(x => x === q[0]) ? [] : B, C, 'Q(s, a) of the four actions; purple: greedy') };
    }
    function special(s, C) {
      const t = g.t[s];
      if (t === A.WALL) return { kicker: `Cell ${cellName(s)}`, title: 'A wall', body: '<p>Not a state. A move into a wall (or the edge) leaves you where you are, and you still pay the step reward.</p>' };
      if (t === A.PIT && g.pitReset) return { kicker: `Cell ${cellName(s)}`, title: `A pit: ${F(g.r[s], 2)} and back to the start`, color: C.rose, body: '<p>You never stand here: entering it pays its reward and puts you back on the start cell, so the episode goes on (cliff walking).</p>' };
      if (mdp.term[s]) return { kicker: `Cell ${cellName(s)} · terminal`, title: `${t === A.GOAL ? 'A goal' : 'A pit'}: entering pays ${F(g.r[s], 2)}`, color: t === A.GOAL ? C.green : C.rose, body: '<p>A terminal state ends the episode. Nothing comes after it, so its value is 0 and every backup that lands here uses V = 0 (it does not bootstrap). The reward is paid on the move into it.</p>', tex: 'V(\\text{terminal})=0,\\qquad Q(s,a)=r\\ \\text{for a move that ends here}' };
      return null;
    }
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id && (a.slot || 'A') === (b.slot || 'A'),
      idle: () => (mixOn() ? mixIdle() : idle()),
      explain: sel => {
        const C = PG.col();
        if (mixOn()) {   // a mode explains its own cell and the boxes of its panel; nothing while a guess is open
          if (sel.kind !== 'box' || hidden()) return mixIdle();
          return boxCard(sel, C) || mixIdle();
        }
        if (sel.kind === 'agent') {
          const l = learnerOf(sel.slot); if (!l || l.s < 0) return { title: 'Between episodes', body: '<p>The agent starts its next episode at the start cell.</p>' };
          const rec = l.lastAny;
          return { kicker: `${cvs.length > 1 ? sel.slot + ' · ' : ''}The agent`, title: `Episode ${l.ep + 1}, step ${l.t}: return so far ${F(l.G, 2)}`, color: C.gold,
            body: `<p>It stands in ${cellName(l.s)} and follows ε-greedy with ε = ${F(l.epsNow(), 3)}: the greedy action with probability 1 − ε + ε/4, any other with ε/4 each.</p>` + (rec ? recText(rec) : ''),
            tex: rec ? updateTex(rec, g.gamma) : null, rows: [['sum of rewards so far', F(l.G, 3)], ['steps this episode', String(l.t)], ['step cap', String(l.o.maxSteps)], ['episodes finished', String(l.ep)]] };
        }
        if (sel.kind === 'ep') {
          const i = sel.id, rows = [];
          [[LA, 'A', st.method], [LB, 'B', st.cmp]].forEach(([l, nm, m]) => { if (l && i < l.returns.length) rows.push([`${LB ? nm + ' · ' : ''}${NAMES[m]}`, `${F(l.returns[i], 2)} in ${l.lengths[i]} steps${l.truncated[i] ? ' (cut off)' : ''}`]); });
          return { kicker: `Episode ${i + 1}`, title: 'One point of the learning curve', body: '<p>The sum of all rewards collected in this episode (not discounted). Early episodes are long and costly; as Q improves they get shorter. With ε &gt; 0 the curve never settles completely: the agent keeps exploring.</p>', rows };
        }
        const s = sel.s; if (s == null || s >= mdp.n) return null;
        const sp = special(s, C); if (sp) return sp;
        if (isDP()) return dpCell(s, sel, C);
        if (!learnerOf(sel.slot)) return null;
        return learnCell(s, sel, C);
      },
      onPin: () => draw()
    });

    /* ---------- the explain modes ---------- */
    // Guess first hides the answer until the guess for this cell and this very table (ver) is in
    function hidden() { return st.mx === 'guess' && !(st.guess && st.guess.cell === st.cell && st.guess.ver === ver); }
    // the cell a mode explains (the Storyteller of a learner follows the update it replays)
    function cellNow() { return st.mx === 'story' && !isDP() && st.srec ? st.srec.s : st.cell; }
    const boxSel = id => { const b = id.startsWith('B|'); return { kind: 'box', id: b ? id.slice(2) : id, slot: b ? 'B' : 'A' }; };
    function stopStory() { if (storyT) { clearInterval(storyT); storyT = 0; } }
    function focusCell(s, a) {
      if (!(s >= 0 && s < mdp.n && mdp.out[s])) return;   // walls, pits and terminal cells have no backup
      stopStory();
      st.cell = s; st.act = st.view === 'q' && a != null ? a : null; st.rev = -1;
      if (st.mx === 'story' && !isDP()) st.srec = LA ? LA.lastAt[s] : null;
      insp.pin(null); draw(); renderMix();
    }
    function setMode(v) {
      stopStory(); if (runner) runner.stop();
      const fam = isDP(), m0 = st.method, c0 = st.cmp, hadB = LB;
      // Showdown needs two learners: it switches to them, and gives back what it changed when you leave
      if (st.mx === 'showdown' && v !== 'showdown' && st.sd) { if ('method' in st.sd) st.method = st.sd.method; if ('cmp' in st.sd) st.cmp = st.sd.cmp; st.sd = null; }
      if (v === 'showdown' && st.mx !== 'showdown') {
        st.sd = {};
        if (!LEARN.includes(st.method)) { st.sd.method = st.method; st.method = 'sarsa'; }
        if (!st.cmp || st.cmp === st.method) { st.sd.cmp = st.cmp; st.cmp = st.method === 'q' ? 'sarsa' : 'q'; }
      }
      st.mx = v; st.rev = -1; st.guess = null; st.act = null; st.srec = null;
      modeBar.set(v); grow.stick(v === 'classic');
      selAlg.set(st.method, true); syncAlg(); methodControls();
      if (fam !== isDP()) makeRunner();
      insp.hover(null); validCell();
      buildStage();
      // keep what was learned, unless the method changed or a rival must start from the same seed
      const need = st.method !== m0 || (cmpOn() && (!hadB || hadB.method !== st.cmp || st.cmp !== c0));
      if (need) resetRun();
      else {
        if (!cmpOn()) LB = null;
        if (v === 'guess') prepGuess();
        if (v === 'story' && !isDP() && LA && st.cell >= 0) st.srec = LA.lastAt[st.cell] || null;
        save();
      }
      insp.pin(null);   // after the reset, so the Inspector never explains old tables (or a rival that is gone)
      frame(true);
    }

    /* the panel: block diagrams (SVG, 640 units wide) with clickable boxes, and the parts that add up */
    const head = (t, extra) => `<p class="pg-dh">${t}${extra ? ` <span>· ${extra}</span>` : ''}</p>`;
    // dynamic programming: the backup the picture shows, from the values of the previous sweep (as the Inspector)
    function dpData(s) {
      const m = st.method, evalPhase = m === 'pe' || (m === 'pi' && lastKind !== 'improve' && !piState.done);
      const w = evalPhase ? (m === 'pe' ? currentPi()[s] : piState.pi[s]) : 'max';
      return { s, wmax: !evalPhase, parts: A.backupParts(mdp, prevV || V, s, w) };
    }
    // one row per action, its landings stacked in fixed slots (3 with slip, else 1) so the height depends on settings only
    function dpDiagram(d, o, dim) {
      const D = PG.dg({ sel: o.sel, dim, prefix: o.prefix || '' }), P = d.parts, gam = g.gamma, slots = g.slip > 0 ? 3 : 1;
      const rowH = 32, gap = 4, bh = slots * (rowH + gap) - gap, bgap = 10, top = 26, H = top + 4 * bh + 3 * bgap + 4, mid = top + (4 * bh + 3 * bgap) / 2, yA = a => top + a * (bh + bgap);
      let b = D.lab(39, 14, 'state', 'h') + D.lab(133, 14, 'action', 'h') + D.lab(312, 14, 'landing: p → s′ · r + γ V(s′)', 's') + D.lab(498, 14, 'Q(s, a)', 's') + D.lab(599, 14, d.wmax ? 'max over a' : 'Σ π(a|s) Q', 's');
      P.acts.forEach((x, a) => {
        const y = yA(a), my = y + bh / 2, on = x.w > 0;
        b += D.edge(74, mid, 96, my, on);
        x.terms.forEach((t, j) => { const oy = y + j * (rowH + gap) + rowH / 2; b += D.edge(170, my, 194, oy, on); b += D.edge(430, oy, 454, my, on); });
        b += D.edge(542, my, 562, mid, on);
      });
      b += D.node('s', 4, mid - 26, 70, 52, 'slate', cellName(d.s), d.s === g.start ? 'the start' : 'state s');
      P.acts.forEach((x, a) => {
        const y = yA(a), my = y + bh / 2, best = P.best.includes(a);
        b += D.node('a' + a, 96, my - 22, 74, 44, 'blue', `${GLY[a]} ${A.ANAME[a]}`, d.wmax ? (best ? 'greedy' : 'not kept') : `π = ${F(x.w, 2)}`, st.act === a ? 'cur' : '');
        x.terms.forEach((t, j) => {
          const land = t.fell !== false ? t.fell : t.s2, pit = t.fell !== false || (t.term && g.t[t.s2] === A.PIT);
          const tag = t.fell !== false ? ' pit → S' : t.term ? (g.t[t.s2] === A.GOAL ? ' goal' : ' pit') : t.s2 === d.s ? ' stays' : '';
          b += D.node(`o${a}_${j}`, 194, y + j * (rowH + gap), 236, rowH, pit ? 'rose' : t.term ? 'green' : 'teal', `${F(t.p, 2)} → ${cellName(land)}${tag}${t.dirs.includes(a) ? '' : ' (slip)'}`, `${F(t.r, 2)} + ${F(gam, 2)}·${F(t.v, 2)} = ${F(t.r + gam * t.v, 2)}`);
        });
        b += D.node('q' + a, 454, my - 22, 88, 44, 'purple', `Q(s, ${GLY[a]})`, F(x.q, 3), best ? 'lit' : '');
      });
      b += D.node('v', 562, mid - 26, 74, 52, 'gold', 'V(s)', F(P.total, 3));
      return D.svg(H, b, `Bellman backup of cell ${cellName(d.s)}`);
    }
    // the parts that add up: rows of colored segments, each starting where the last one ended, then the total
    function waterfall(rows, total, tlab, legend, o, dim, blank) {
      const P = o.prefix || '', x0 = 196, x1 = 572, rh = 22, top = 24, H = top + (rows.length + 1) * rh + 4;
      let c = 0, lo = 0, hi = 0;
      rows.forEach(r => r.segs.forEach(([v]) => { c += v; lo = Math.min(lo, c); hi = Math.max(hi, c); }));
      lo = Math.min(lo, total); hi = Math.max(hi, total);
      if (!(hi - lo > 1e-12)) { lo -= 1; hi += 1; }
      const X = v => x0 + (x1 - x0) * (v - lo) / (hi - lo), bar = (a, b2, y, col) => `<rect x="${Math.min(X(a), X(b2)).toFixed(1)}" y="${y + 5}" width="${Math.max(1, Math.abs(X(b2) - X(a))).toFixed(1)}" height="12" rx="2" style="fill:var(--p-${col})"/>`;
      let b = '', lx = 4;
      legend.forEach(([col, t]) => { b += `<rect x="${lx}" y="4" width="10" height="10" rx="2" style="fill:var(--p-${col})"/><text class="pg-lb s" x="${lx + 14}" y="13">${t}</text>`; lx += 30 + t.length * 6.3; });
      if (!blank) b += `<line class="rl-wz" x1="${X(0).toFixed(1)}" y1="${top - 2}" x2="${X(0).toFixed(1)}" y2="${H - 2}"/>`;
      const row = (id, y, label, bars, val) => `<g class="rl-wr${dim && dim.has(id) ? ' dim' : ''}${o.sel === P + id ? ' on' : ''}" data-id="${P}${id}"><rect class="rl-hit" x="0" y="${y}" width="640" height="${rh}" rx="4"/><text class="pg-lb" x="6" y="${y + 15}">${label}</text>${bars}<text class="pg-lb s" x="636" y="${y + 15}" text-anchor="end">${val}</text></g>`;
      c = 0;
      rows.forEach((r, i) => {
        const y = top + i * rh, c0 = c; let bars = '';
        if (!blank) { r.segs.forEach(([v, col]) => { bars += bar(c, c + v, y, col); c += v; }); bars += `<line class="rl-wc" x1="${X(c).toFixed(1)}" y1="${y + 17}" x2="${X(c).toFixed(1)}" y2="${y + rh + 5}"/>`; }
        b += row(r.id, y, r.label, bars, blank ? '–' : F(c - c0, 3));
      });
      const yt = top + rows.length * rh;
      b += row('wt', yt, tlab, blank ? '' : bar(0, total, yt, 'purple'), blank ? '–' : F(total, 3));
      return PG.dg().svg(H, b, 'The parts that add up to the value');
    }
    const dpRows = d => d.parts.acts.map((x, a) => ({ id: 'w' + a, label: `${GLY[a]} ${A.ANAME[a]} · weight ${F(x.w, 2)}`, segs: [[x.rew, 'gold'], [x.fut, 'teal']] }));
    const tdRows = (rec, p) => [{ id: 'wk', label: 'keep (1 − α) · Q_old', segs: [[p ? p.keep : 0, 'slate']] }, { id: 'wr', label: 'α · r (reward)', segs: [[p ? p.rew : 0, 'gold']] }, { id: 'wf', label: rec && rec.kind === 'mc' ? 'α · γ · G′ (what followed)' : 'α · γ · x (bootstrap)', segs: [[p ? p.fut : 0, 'teal']] }];
    // the update record a mode explains: the replayed one (Storyteller), else the last at the cell (and action, in the Q view)
    function recOf(slot) {
      if (st.mx === 'story') return st.srec;
      const l = learnerOf(slot), s = st.cell;
      if (!l || s < 0 || l.Q.length !== mdp.n * 4) return null;
      return st.act != null ? l.last[s * 4 + st.act] : l.lastAt[s];
    }
    // one update as a pipeline: state and action → the world → the next values → bootstrap x → target → error → new Q
    function lDiagram(rec, l, o, dim) {
      const D = PG.dg({ sel: o.sel, dim, prefix: o.prefix || '' }), gam = g.gamma, has = !!rec, p = has ? A.tdParts(rec, gam) : null;
      const kind = has ? rec.kind : { mc: 'mc', esarsa: 'esarsa', sarsa: 'sarsa' }[l.method] || 'q', isMc = kind === 'mc';
      const q2 = has && rec.q2 && !rec.term ? rec.q2 : null, best = q2 ? A.bestSet(q2) : [];
      const used = k => !!q2 && (kind === 'sarsa' ? k === rec.a2 : kind === 'esarsa' ? true : best.includes(k));
      const nt = k => (q2 ? `${GLY[k]} ${F(q2[k], 2)}${kind === 'esarsa' ? ` × ${F(rec.T.probs[k], 2)}` : used(k) ? (kind === 'sarsa' ? '  ← a′' : '  ← max') : ''}` : has && rec.term ? `${GLY[k]} terminal: 0` : isMc ? `${GLY[k]} not used` : `${GLY[k]} –`);
      const land = has ? (isMc ? `step ${rec.t} of ${rec.len}` : rec.fell !== false && rec.fell != null ? 'pit → start' : `→ ${cellName(rec.s2)}${rec.term ? ' end' : ''}`) : '–';
      let b = D.lab(50, 12, 'state, action', 'h') + D.lab(166, 12, 'the world', 'h') + D.lab(295, 12, isMc ? 'not used' : 'old Q(s′, ·)', 's') + D.lab(418, 12, isMc ? 'return G′' : 'bootstrap x', 's') + D.lab(560, 12, 'target = r + γ x', 's');
      b += D.edge(96, 76, 116, 76, has);
      [0, 1, 2, 3].forEach(k => { b += D.edge(216, 76, 236, 34 + 28 * k, has && !isMc); b += D.edge(354, 34 + 28 * k, 372, 76, used(k)); });
      b += D.edge(464, 76, 484, 76, has) + `<path class="pg-e${has ? ' lit' : ''}" d="M560 106 C560 134 234 124 234 152"/>` + D.edge(124, 174, 148, 174, has) + D.edge(320, 174, 344, 174, has) + D.edge(464, 174, 488, 174, has);
      b += D.node('sa', 4, 46, 92, 60, 'slate', has ? `${cellName(rec.s)} ${GLY[rec.a]}` : 's, a', has ? (kind === 'plan' ? 'replayed' : isMc ? 'first visit' : `ε = ${F(rec.eps, 2)}`) : '–');
      b += D.node('env', 116, 46, 100, 60, 'teal', has ? `r = ${F(rec.r, 2)}` : 'r = –', land);
      [0, 1, 2, 3].forEach(k => (b += D.node('n' + k, 236, 22 + 28 * k, 118, 24, ACOL[k], nt(k), null, used(k) ? 'lit' : '')));
      b += D.node('next', 372, 46, 92, 60, 'purple', isMc ? 'return G′' : has && rec.term ? 'terminal' : { q: 'max', plan: 'max', sarsa: 'Q(s′, a′)', esarsa: 'Σ π Q' }[kind], `x = ${has ? F(rec.nx, 3) : '–'}`);
      b += D.node('tgt', 484, 46, 152, 60, 'gold', has ? `${F(rec.r, 2)} + ${F(gam, 2)}·${F(rec.nx, 2)}` : 'r + γ x', `= ${has ? F(rec.target, 3) : '–'}`);
      b += D.lab(4, 144, 'the update', 'h', 'start');
      b += D.node('old', 4, 152, 120, 44, 'slate', 'Q_old(s, a)', has ? F(rec.old, 3) : '–');
      b += D.node('td', 148, 152, 172, 44, 'rose', has ? `δ = ${F(rec.target, 2)} − ${F(rec.old, 2)}` : 'δ = target − Q_old', `= ${has ? F(p.delta, 3) : '–'}`);
      b += D.node('step', 344, 152, 120, 44, 'orange', has ? (isMc ? `α = 1/${rec.Nk}` : `α = ${F(rec.alpha, 2)}`) : 'α', `αδ = ${has ? F(p.step, 3) : '–'}`);
      b += D.node('new', 488, 152, 148, 44, 'green', 'Q_new = Q_old + αδ', has ? F(rec.neu, 3) : '–');
      return D.svg(202, b, 'One update of the action value');
    }
    // the four action values of a cell as bars (Guess first: the answer is the longest bar)
    function qRowSvg(q, best) {
      const lo = Math.min(0, ...q), hi = Math.max(0, ...q), rg = hi - lo > 1e-12 ? hi - lo : 1, x0 = 130, x1 = 572, X = v => x0 + (x1 - x0) * (v - lo) / rg, rh = 22;
      let b = `<line class="rl-wz" x1="${X(0).toFixed(1)}" y1="2" x2="${X(0).toFixed(1)}" y2="${4 * rh + 2}"/>`;
      q.forEach((v, a) => { const y = a * rh + 2, on = best.includes(a); b += `<text class="pg-lb" x="6" y="${y + 15}">${GLY[a]} ${A.ANAME[a]}${on ? ' ★' : ''}</text><rect x="${Math.min(X(0), X(v)).toFixed(1)}" y="${y + 5}" width="${Math.max(1, Math.abs(X(v) - X(0))).toFixed(1)}" height="12" rx="2" style="fill:var(--p-${on ? 'purple' : 'slate'});opacity:${on ? 1 : 0.55}"/><text class="pg-lb s" x="636" y="${y + 15}" text-anchor="end">${F(v, 3)}</text>`; });
      return PG.dg().svg(4 * rh + 6, b, 'The four action values of this cell');
    }
    // the diagram and the parts of one slot at the mode's cell
    function explainBlock(slot, o, dim) {
      const s = cellNow();
      if (isDP()) {
        const d = dpData(s);
        return head(`Bellman backup · <b>cell ${cellName(s)}</b>`, d.wmax ? 'keeps the best action' : 'averages by the policy') + dpDiagram(d, o, dim)
          + head('Why this value · the parts add up') + waterfall(dpRows(d), d.parts.total, 'V(s) = the sum', [['gold', 'reward on the move'], ['teal', 'γ × value where you land'], ['purple', 'V(s)']], o, dim);
      }
      const l = learnerOf(slot), rec = recOf(slot), p = rec ? A.tdParts(rec, g.gamma) : null;
      return head(`${rec && rec.kind === 'plan' ? 'Planning update' : 'Last update'} · <b>${NAMES[methodOf(slot)]}</b>`, rec ? `cell ${cellName(rec.s)}, update ${rec.n}` : `cell ${cellName(s)}, none yet`) + lDiagram(rec, l, o, dim)
        + head('Why Q changed · the parts add up') + waterfall(tdRows(rec, p), rec ? rec.neu : 0, 'Q_new = the sum', [['slate', 'kept'], ['gold', 'reward'], ['teal', 'future'], ['purple', 'Q_new']], o, dim, !rec);
    }
    function route(l) {
      if (!l.updates || g.start < 0) return 'not trained yet';
      const p = A.greedyPath(mdp, l.qs, g.start, g.W * g.H * 2), last = p[p.length - 1], n = p.length - 1;
      if (g.t[last] === A.GOAL) return `${n} moves to the goal`;
      if (g.t[last] === A.PIT) return `into a pit after ${n} moves`;
      return 'never reaches the goal';
    }
    function whyPair(a, b) {
      const S = new Set([a, b]), on = x => S.has(x);
      if ((on('sarsa') || on('esarsa')) && (on('q') || on('dyna'))) return 'Why they differ: SARSA (and expected SARSA) learns the values of the ε-greedy policy it really follows, so it pays for its own exploring slips and keeps away from danger. Q-learning learns the values of the greedy policy, so it takes the shortest route, and while exploring it falls in more often.';
      if (on('mc')) return 'Why they differ: Monte Carlo learns only when an episode ends, from the return that really followed. Temporal-difference (TD) methods learn after every step from their own estimates of the next cell.';
      if (on('dyna') && on('q')) return 'Why they differ: Dyna-Q makes extra planning updates from its memory of the world after every real step, so it needs fewer episodes to learn the same values.';
      if (on('sarsa') && on('esarsa')) return 'Why they differ: expected SARSA averages over the next action instead of sampling it, so its updates are less noisy, with the same values on average.';
      return 'Same world, same seed: the differences come from the update rules alone.';
    }
    function storyCap() {
      const s = cellNow(), i = st.rev;
      if (isDP()) {
        const d = dpData(s), P = d.parts, x = i >= 1 && i <= 4 ? P.acts[i - 1] : null;
        if (i < 0) return `Press Replay or Step › to rebuild the value of cell ${cellName(s)} box by box, from the values of ${prevV ? 'the previous sweep' : 'the start (all zero)'}.`;
        if (i === 0) return `Cell ${cellName(s)}: its new value comes from its four actions.`;
        if (x) return `${GLY[x.a]} ${A.ANAME[x.a]}: ${x.terms.length} possible landing${x.terms.length > 1 ? 's' : ''} (dashed on the grid). Each pays its reward plus γ = ${F(g.gamma, 2)} times the value where it lands: Q = ${F(x.q, 3)}.`;
        return d.wmax ? `Value iteration keeps the best: V(s) = max Q = ${F(P.total, 3)} (${P.best.map(a => GLY[a]).join(' ')}).` : `The policy averages its actions: V(s) = Σ π(a|s) Q(s, a) = ${F(P.total, 3)}.`;
      }
      const r = st.srec;
      if (!r) return 'Press Replay or Step ›: the agent takes its next step, and its update is replayed box by box.';
      const mc = r.kind === 'mc', at = mc ? `1/${r.Nk}` : F(r.alpha, 2);
      if (i < 0) return `The update of ${cellName(r.s)}, ${GLY[r.a]}. Step › replays it box by box; after the last box, Step › moves the agent on.`;
      if (i === 0) return r.kind === 'plan' ? `A planning step: Dyna-Q replays its memory of ${GLY[r.a]} in ${cellName(r.s)}.` : mc ? `The episode is over (${r.len} steps). Its first visit to ${cellName(r.s)} with ${GLY[r.a]} was step ${r.t}.` : `In ${cellName(r.s)} the agent picks ${GLY[r.a]} ${A.ANAME[r.a]} by ε-greedy (ε = ${F(r.eps, 2)}).`;
      if (i === 1) return mc ? `The reward of that step was ${F(r.r, 2)}.` : `The world pays r = ${F(r.r, 2)} and the agent lands in ${r.fell !== false && r.fell != null ? 'a pit, which sends it back to the start' : cellName(r.s2)}${r.term ? ', which ends the episode' : ''}.`;
      if (i === 2) return mc ? `Monte Carlo does not bootstrap: it uses the return that really followed, G′ = ${F(r.nx, 3)}.` : r.term ? 'The next cell is terminal: nothing comes after it, so x = 0.' : r.kind === 'sarsa' ? `SARSA uses the action it will really take next, a′ = ${GLY[r.a2]}: x = Q(s′, a′) = ${F(r.nx, 3)}.` : r.kind === 'esarsa' ? `Expected SARSA averages over its ε-greedy policy: x = Σ π Q = ${F(r.nx, 3)}.` : `It looks ahead greedily: x = max Q(s′, ·) = ${F(r.nx, 3)}.`;
      if (i === 3) return `Target = r + γ x = ${F(r.r, 2)} + ${F(g.gamma, 2)} · ${F(r.nx, 3)} = ${F(r.target, 3)}.`;
      if (i === 4) return `The error δ = target − Q_old = ${F(r.target, 3)} − ${F(r.old, 3)} = ${F(r.target - r.old, 3)}.`;
      return `Q moves the fraction α = ${at} of the way: Q_new = ${F(r.old, 3)} + ${at} · ${F(r.target - r.old, 3)} = ${F(r.neu, 3)}.`;
    }
    function renderMix() {
      if (!diag || !mixOn() || !ready) return;
      const s = cellNow();
      let h = `<p class="pg-note">${MIXES.find(x => x[0] === st.mx)[2]}</p>`;
      if (s < 0 || !mdp.out[s]) { diag.innerHTML = h + '<p class="pg-note">This world has no cell to explain: erase a wall, a pit or a goal.</p>'; return; }
      const pin = insp.pinned && insp.pinned.kind === 'box' ? (insp.pinned.slot === 'B' ? 'B|' : '') + insp.pinned.id : null, o = { sel: pin };
      if (st.mx === 'detective') h += explainBlock('A', o);
      else if (st.mx === 'story') {
        const seq = isDP() ? DSEQ : LSEQ, n = seq.length, dim = new Set(seq.slice(st.rev + 1).flatMap(k => STAGE_IDS[k]));
        h += `<div class="rl-bar2"><button type="button" class="btn primary" data-act="play">${storyT ? 'Pause' : 'Replay'}</button><button type="button" class="btn" data-act="back">‹ Step</button><button type="button" class="btn" data-act="fwd">Step ›</button><button type="button" class="btn" data-act="reset">Reset</button><span>step ${Math.max(0, st.rev + 1)} of ${n}</span></div>`;
        h += `<p class="rl-cap">${storyCap()}</p>` + explainBlock('A', o, dim);
      } else if (st.mx === 'showdown') {
        if (!LA || !LB) h += '<p class="pg-note">Choose a learning method and a rival.</p>';
        else {
          const diff = A.policyDiff(mdp, LA.qs, LB.qs), dir = l => { const B = A.guessAnswer(l.qs(s)); return B ? B.map(a => GLY[a]).join(' ') : 'no preference yet'; };
          const avg = l => (l.returns.length ? F(l.returns.slice(-20).reduce((x, y) => x + y, 0) / Math.min(20, l.returns.length), 2) : '–');
          h += `<div class="pg-verdict" style="--c:var(--p-${diff.length ? 'purple' : 'green'})">${diff.length ? `Their greedy actions disagree at ${diff.length} of ${mdp.S.length} cells (dashed purple frames).` : 'Their greedy actions agree at every cell.'}</div>`;
          h += `<table class="pg-irows"><tr><th></th><td><b style="color:var(--p-blue)">A · ${NAMES[st.method]}</b></td><td><b style="color:var(--p-orange)">B · ${NAMES[st.cmp]}</b></td></tr><tr><th>greedy way at ${cellName(s)}</th><td>${dir(LA)}</td><td>${dir(LB)}</td></tr><tr><th>greedy route from the start</th><td>${route(LA)}</td><td>${route(LB)}</td></tr><tr><th>average return, last 20 episodes</th><td>${avg(LA)}</td><td>${avg(LB)}</td></tr><tr><th>episodes</th><td>${LA.ep}</td><td>${LB.ep}</td></tr></table>`;
          h += `<p class="pg-note" style="margin:.5em 0">${whyPair(st.method, st.cmp)}</p>`;
          h += head(`A · <b>${NAMES[st.method]}</b>`, `last update at ${cellName(s)}`) + lDiagram(recOf('A'), LA, o) + head(`B · <b>${NAMES[st.cmp]}</b>`, `last update at ${cellName(s)}`) + lDiagram(recOf('B'), LB, { sel: pin, prefix: 'B|' });
        }
      } else if (st.mx === 'guess') {
        const q = qOf('A', s), ans = A.guessAnswer(q), who = isDP() ? (st.method === 'pe' ? 'a greedy step on these values' : 'the optimal policy') : `${NAMES[st.method]} after ${LA ? LA.ep : 0} episodes`;
        const verdict = ok => `<div class="pg-verdict" style="--c:var(--p-${ok ? 'green' : 'rose'})">${ok ? 'Right' : 'Not this time'}: from ${cellName(s)}, ${who} goes ${ans ? ans.map(a => `${GLY[a]} ${A.ANAME[a]}`).join(' or ') : 'any way'}. Score ${st.score[0]} of ${st.score[1]}. Click another cell to go on.</div>`;
        const why = head(`The four action values · <b>cell ${cellName(s)}</b>`, 'the policy takes the largest') + qRowSvg(q, ans || []) + explainBlock('A', o);
        if (hidden()) {
          const ask = isDP() ? (st.method === 'pe' ? `Acting greedily on the values of ${st.pe === 'custom' ? 'your arrows' : 'the random policy'}, which way would you go from cell ${cellName(s)}?` : `Which way does the optimal policy go from cell ${cellName(s)}?`) : `After ${LA ? LA.ep : 0} episodes, which way does ${NAMES[st.method]} point from cell ${cellName(s)}?`;
          const card = !st.settled ? `<div class="pg-guess"><p class="pg-gq">${st.method === 'pe' || (piState && piState.error) ? 'This policy never reaches a goal from some cell, so with γ = 1 its values are infinite' : 'The values have not settled yet'}: there is no answer to guess.</p><p class="pg-note">Pick another method or world, or try Detective mode.</p></div>`
            : ans ? PG.guessCard({ question: ask, options: [0, 1, 2, 3].map(a => [String(a), `${GLY[a]} ${A.ANAME[a]}`, ACOL[a]]), score: st.score })
            : `<div class="pg-guess"><p class="pg-gq">All four actions tie at cell ${cellName(s)}: ${isDP() ? 'every way is equally good here' : 'the agent has no preference here yet'}.</p><p class="pg-note">Click another cell (the purple frame marks this one).</p></div>`;
          // the answer is laid out but invisible under the card, so the reveal does not change the lab's height
          h += `<div class="pg-gwrap"><div class="pg-ghide" aria-hidden="true" inert>${verdict(false)}${why}</div>${card}</div>`;
        } else h += `<div class="pg-gwrap">${verdict(ans.includes(st.guess.a))}${why}</div>`;
      }
      diag.innerHTML = h;
    }
    function boxClick(id) {
      if (hidden()) return;
      const b = boxSel(id);
      if (st.mx === 'story') { stopStory(); const seq = isDP() ? DSEQ : LSEQ, i = seq.findIndex(k => STAGE_IDS[k].includes(b.id)); if (i >= 0) st.rev = i; draw(); }
      insp.toggle(b); renderMix();
    }
    function guessClick(a) {
      const s = st.cell;
      if (st.mx !== 'guess' || s < 0 || !mdp.out[s] || !hidden()) return;
      if (!st.settled) return;
      const ans = A.guessAnswer(qOf('A', s)); if (!ans) return;
      st.guess = { cell: s, ver, a }; st.score[1]++; if (ans.includes(a)) st.score[0]++;
      draw(); renderMix(); insp.refresh();
    }
    // Storyteller: Play / ‹ Step / Step › / Reset, one box (stage) every 900 ms; a learner moves on to its next update
    function nextUpdate() {
      if (!LA || !LA.ok()) return;
      const prev = LA.lastAny; let guard = 0;
      while (LA.lastAny === prev && guard++ < 200000) LA.step();   // Monte Carlo learns only when its episode ends
      ver++; st.srec = LA.lastAny || null; if (st.srec) { st.cell = st.srec.s; st.act = null; }
      draw(); metrics();
    }
    function story(act) {
      if (runner) runner.stop();
      const seq = isDP() ? DSEQ : LSEQ, n = seq.length;
      const show = () => { if (st.rev >= 0) insp.pin({ kind: 'box', slot: 'A', id: STAGE_IDS[seq[st.rev]][0] }); else insp.pin(null); draw(); renderMix(); };
      if (act === 'play') {
        if (storyT) { stopStory(); renderMix(); return; }
        if (st.rev >= n - 1 || (!isDP() && !st.srec)) { if (!isDP()) nextUpdate(); st.rev = -1; }
        if (PG.reduced()) { st.rev = n - 1; show(); return; }   // reduced motion: jump to the end
        const tick = () => {
          if (!diag || !diag.isConnected || !cvs.length || !cvs[0].c.visible()) { stopStory(); return; }
          if (st.rev >= n - 1) { if (isDP()) { stopStory(); renderMix(); return; } nextUpdate(); st.rev = -1; }
          st.rev++; show();
          if (isDP() && st.rev >= n - 1) { stopStory(); renderMix(); }
        };
        storyT = setInterval(tick, 900); tick(); return;
      }
      stopStory();
      if (act === 'reset') st.rev = -1;
      if (act === 'back') st.rev = Math.max(-1, st.rev - 1);
      if (act === 'fwd') { if (!isDP() && (st.rev >= n - 1 || !st.srec)) { nextUpdate(); st.rev = 0; } else st.rev = Math.min(n - 1, st.rev + 1); }
      show();
    }
    // the Inspector in a mode with no box chosen: the cell's own card (or why there is none yet)
    function mixIdle() {
      if (!ready) return { kicker: 'Grid world lab', title: 'Getting ready' };
      if (hidden()) return { kicker: 'Guess first', title: 'Make your guess', body: '<p>The Inspector opens after you guess. Click a cell on the grid (or move with the arrow keys), then choose an arrow in the panel.</p>' };
      const s = cellNow(), C = PG.col();
      if (s < 0 || !mdp.out[s]) return { kicker: MIXES.find(x => x[0] === st.mx)[1], title: 'No cell to explain', body: '<p>Click a cell that is not a wall, a pit or a goal.</p>' };
      const sel = { kind: 'cell', id: 'A' + s, s, slot: 'A' }, c = isDP() ? dpCell(s, sel, C) : LA ? learnCell(s, sel, C) : null;
      if (!c) return { title: 'Nothing to explain yet' };
      return Object.assign({}, c, { foot: 'Click any box of the diagram, or any row of the parts that add up, to see its math. Click another cell on the grid to explain it.' });
    }
    // an Inspector card for every box of the panel
    function boxCard(sel, C) {
      const id = sel.id, s = cellNow(), gam = g.gamma;
      if (s < 0 || !mdp.out[s]) return null;
      if (isDP()) {
        const d = dpData(s), P = d.parts, kick = `Cell ${cellName(s)} · ${prevV ? 'sweep ' + k : 'before the first sweep'}`;
        const line = a => `Q(s,${ARW[a]})=` + P.acts[a].terms.map(t => `${T.n(t.p, 2)}\\,[${T.n(t.r, 2)}+${T.n(gam, 2)}\\cdot ${pn(t.v, 3)}]`).join('+') + `=${T.n(P.q[a], 3)}`;
        const used = P.acts.filter(x => x.w > 0);
        const vline = d.wmax ? `V(s)=\\max_a Q(s,a)=${T.n(P.total, 3)}` : `V(s)=\\sum_a\\pi(a\\mid s)\\,Q(s,a)=` + used.map(x => `${T.n(x.w, 2)}\\cdot${pn(x.q, 3)}`).join('+') + `=${T.n(P.total, 3)}`;
        if (id === 's') return { kicker: kick, title: `The state: cell ${cellName(s)}`, color: C.slate, body: `<p>The backup rebuilds this cell's value from its four actions. It reads the values of ${prevV ? 'the previous sweep' : 'the start (all zero)'}, never the ones being written, so every cell of a sweep sees the same old table.</p>`, tex: d.wmax ? 'V_{k+1}(s)=\\max_a\\sum_{s\'}p(s\'\\mid s,a)\\big[r+\\gamma V_k(s\')\\big]' : 'V_{k+1}(s)=\\sum_a\\pi(a\\mid s)\\sum_{s\'}p(s\'\\mid s,a)\\big[r+\\gamma V_k(s\')\\big]', rows: [['value drawn now', F(V[s], 4)], ['this backup gives', F(P.total, 4)]] };
        let m = id.match(/^([aqw])([0-3])$/);
        if (m) {
          const a = +m[2], x = P.acts[a];
          if (m[1] === 'a') return { kicker: kick, title: `Action ${GLY[a]} ${A.ANAME[a]}: ${x.terms.length} possible landing${x.terms.length > 1 ? 's' : ''}`, color: C.blue,
            body: `<p>${g.slip > 0 ? `The move goes the way you chose with probability ${F(1 - g.slip, 2)} and slips to each side with ${F(g.slip / 2, 3)}.` : 'Moves do not slip: the action decides where you land.'}${g.wind.some(v => v) ? ' The wind of the column you leave then pushes you up.' : ''} A move into a wall or the edge leaves you where you are; landings in the same cell are merged.</p><p>${d.wmax ? (P.best.includes(a) ? 'This is a greedy action: value iteration keeps it.' : 'Value iteration does not keep this action: another one is worth more.') : `The policy takes it with probability π = ${F(x.w, 2)}.`}</p>`,
            rows: [['landing', 'probability']].concat(x.terms.map(t => [cellName(t.fell !== false ? t.fell : t.s2) + (t.fell !== false ? ' (pit, back to the start)' : t.term ? ' (terminal)' : ''), F(t.p, 3)])) };
          return { kicker: kick, title: `Q(s, ${A.ANAME[a]}) = ${F(x.q, 3)}`, color: C.purple, body: `<p>The expected value of moving ${A.ANAME[a]}: average over the landings of the reward plus γ times the value where you land. It splits into the reward part R(a) = Σ p r and the future part γ F(a), with F(a) = Σ p V(s′).</p>`,
            tex: [line(a), `R(a)+\\gamma F(a)=${pn(x.R, 3)}+${T.n(gam, 2)}\\cdot${pn(x.F, 3)}=${T.n(x.q, 3)}`], rows: [['reward part R(a)', F(x.R, 4)], ['landing value F(a)', F(x.F, 4)], ['weight w(a) in V(s)', F(x.w, 3)], ['adds to V(s): w R + w γ F', `${F(x.rew, 3)} + ${F(x.fut, 3)} = ${F(x.rew + x.fut, 3)}`]] };
        }
        m = id.match(/^o([0-3])_(\d)$/);
        if (m) {
          const a = +m[1], t = P.acts[a].terms[+m[2]]; if (!t) return null;
          const land = t.fell !== false ? t.fell : t.s2, how = t.dirs.map(dd => (dd === a ? 'the move you chose' : `a slip ${A.ANAME[dd]}`)).join(' or ');
          return { kicker: `Cell ${cellName(s)} · action ${A.ANAME[a]}`, title: `With probability ${F(t.p, 2)} you land in ${cellName(land)}`, color: t.fell !== false || (t.term && g.t[t.s2] === A.PIT) ? C.rose : t.term ? C.green : C.teal,
            body: `<p>This landing comes from ${how}${g.wind[s % g.W] ? ', then the wind pushes you up' : ''}.${t.fell !== false ? ' It is a pit that sends you back to the start, so the value that counts is V(start).' : t.term ? ' The cell ends the episode, so nothing comes after it: V = 0.' : t.s2 === s ? ' You bump into a wall or the edge and stay.' : ''}</p>`,
            tex: `p\\,[r+\\gamma V(s')]=${T.n(t.p, 2)}\\,[${T.n(t.r, 2)}+${T.n(gam, 2)}\\cdot${pn(t.v, 3)}]=${T.n(t.p * (t.r + gam * t.v), 3)}`,
            rows: [['probability p', F(t.p, 3)], ['reward r on entering', F(t.r, 3)], [`V(s′), ${prevV ? 'previous sweep' : 'start: 0'}`, F(t.v, 4)]] };
        }
        if (id === 'v' || id === 'wt') return { kicker: kick, title: `V(s) = ${F(P.total, 3)}`, color: C.gold, body: `<p>${d.wmax ? 'Value iteration keeps the value of the best action (tied best actions share the weight).' : 'The policy averages the values of its actions, weighted by how often it takes each.'} The parts add up: for each action, its weight times (reward part + γ × landing value).</p>`,
          tex: [vline, `\\sum_a w(a)\\big[R(a)+\\gamma F(a)\\big]=` + used.map(x => `${T.n(x.w, 2)}\\,[${pn(x.R, 2)}+${T.n(gam, 2)}\\cdot${pn(x.F, 2)}]`).join('+') + `=${T.n(P.total, 3)}`],
          rows: [['reward now, Σ w R', F(P.acts.reduce((t, x) => t + x.rew, 0), 4)], ['future, γ Σ w F', F(P.acts.reduce((t, x) => t + x.fut, 0), 4)], ['V(s)', F(P.total, 4)]] };
        return null;
      }
      const slot = sel.slot || 'A', l = learnerOf(slot), rec = recOf(slot), tag = `${st.mx === 'showdown' ? slot + ' · ' : ''}${NAMES[methodOf(slot)]} · `;
      if (!l) return null;
      if (!rec) return { kicker: tag + `cell ${cellName(s)}`, title: 'No update here yet', body: '<p>The agent has not updated this cell yet. Run some steps or episodes, or pick a cell it has visited.</p>' };
      const p = A.tdParts(rec, gam), kind = rec.kind, at = kind === 'mc' ? `1/${rec.Nk}` : F(rec.alpha, 2), kick = tag + `cell ${cellName(rec.s)} · update ${rec.n}`;
      if (id === 'sa') return { kicker: kick, title: `State ${cellName(rec.s)}, action ${GLY[rec.a]} ${A.ANAME[rec.a]}`, color: C.slate,
        body: kind === 'plan' ? `<p>A planning update: Dyna-Q picked a pair it had seen, ${cellName(rec.s)} with ${A.ANAME[rec.a]}, and replayed what its model remembers. No real step was taken.</p>` : kind === 'mc' ? `<p>Episode ${rec.ep + 1} ran ${rec.len} steps. Its first visit to ${cellName(rec.s)} with ${A.ANAME[rec.a]} was step ${rec.t}; Monte Carlo learns from it only once the episode is over.</p>` : `<p>The agent was in ${cellName(rec.s)} and chose ${A.ANAME[rec.a]} by ε-greedy with ε = ${F(rec.eps, 3)}: the greedy action with probability 1 − ε + ε/4, each other action with ε/4.</p>`,
        rows: [['times taken here N(s, a)', String(l.NSA[rec.s * 4 + rec.a])], ['probability now (ε-greedy)', F(l.probs(rec.s)[rec.a], 3)]] };
      if (id === 'env') return { kicker: kick, title: `Reward ${F(rec.r, 2)}`, color: C.teal, body: recText(rec) };
      const m = id.match(/^n([0-3])$/);
      if (m || id === 'next') {
        const q2 = rec.q2;
        let body, tex;
        if (kind === 'mc') { body = `<p>Monte Carlo does not bootstrap: it waits for the episode to end and uses the return that really followed this step, G′ = ${F(rec.nx, 3)}${rec.cut ? ' (cut off at the step cap)' : ''}.</p>`; tex = `x=G'=r_{t+2}+\\gamma\\,r_{t+3}+\\dots=${T.n(rec.nx, 3)}`; }
        else if (rec.term) { body = '<p>The next cell is terminal: nothing comes after it, so the update bootstraps x = 0.</p>'; tex = 'x=0'; }
        else {
          const row = `Q(s',\\cdot)=${T.row(q2, 3)}`;
          if (kind === 'sarsa') { body = `<p>SARSA uses the action it will really take next: a′ = ${GLY[rec.a2]} ${A.ANAME[rec.a2]}${A.bestSet(q2).includes(rec.a2) ? ' (greedy)' : ' (an exploring move)'}.</p>`; tex = [row, `x=Q(s',${ARW[rec.a2]})=${T.n(rec.nx, 3)}`]; }
          else if (kind === 'esarsa') { body = '<p>Expected SARSA averages the next values over its ε-greedy policy instead of sampling one action.</p>'; tex = [row, `x=\\sum_{a'}\\pi(a'\\mid s')Q(s',a')=` + q2.map((v, j) => `${T.n(rec.T.probs[j], 3)}\\cdot${pn(v, 2)}`).join('+') + `=${T.n(rec.nx, 3)}`]; }
          else { body = `<p>${kind === 'plan' ? 'A Dyna-Q planning update' : 'Q-learning'} looks ahead greedily: it bootstraps from the best next value, whatever the agent does next.</p>`; tex = [row, `x=\\max_{a'}Q(s',a')=${T.n(rec.nx, 3)}`]; }
          body += '<p>These are the values in the table just before the update (the next cell can be this same cell, after a bump into a wall).</p>';
        }
        return { kicker: kick, title: m ? `Q(s′, ${A.ANAME[+m[1]]}) = ${q2 && !rec.term ? F(q2[+m[1]], 3) : '–'}` : `Bootstrap value x = ${F(rec.nx, 3)}`, color: C.purple, body, tex };
      }
      if (id === 'tgt') return { kicker: kick, title: `Target = ${F(rec.target, 3)}`, color: C.gold, body: '<p>What the update moves Q toward: the reward just received plus γ times the value it bootstraps from.</p>' + compareTargets(rec, gam), tex: `\\text{target}=r+\\gamma x=${T.n(rec.r, 2)}+${T.n(gam, 2)}\\cdot${pn(rec.nx, 3)}=${T.n(rec.target, 3)}` };
      return { kicker: kick, title: `Q(s, ${A.ANAME[rec.a]}): ${F(rec.old, 3)} → ${F(rec.neu, 3)}`, color: C.green,
        body: `<p>The update moves Q the fraction α = ${at} of the way from its old value toward the target. Written as a sum, the new value keeps (1 − α) of the old one and adds α times the reward and α γ times ${kind === 'mc' ? 'the return that followed' : 'the bootstrap value x'}.</p>`,
        tex: updateTex(rec, gam).concat([`(1-\\alpha)\\,Q_{old}+\\alpha r+\\alpha\\gamma x=${pn(p.keep, 3)}+${pn(p.rew, 3)}+${pn(p.fut, 3)}=${T.n(p.total, 3)}`]),
        rows: [['kept (1 − α) Q_old', F(p.keep, 4)], ['α r', F(p.rew, 4)], ['α γ x', F(p.fut, 4)], ['sum = Q_new', F(p.total, 4)], ['error δ = target − Q_old', F(p.delta, 4)], ['step α δ', F(p.step, 4)]] };
    }

    /* ---------- links ---------- */
    function save() {
      const o = { p: st.preset, m: st.method, v: st.view, seed: st.seed, slip: g.slip, step: g.step, gam: g.gamma, pit: g.pitReset ? 'reset' : 'end' };
      if (st.edited) o.g = A.encode(g);
      if (LEARN.includes(st.method)) Object.assign(o, { a: st.alpha, e: st.eps, dc: st.decay, n: st.n, cap: st.cap, cmp: st.cmp });
      if (st.method === 'pe') o.pe = st.pe; if (st.method === 'pi') o.pie = st.pie;
      if (!st.nums) o.nums = 0; if (!st.path) o.path = 0;
      if (st.mx !== 'classic') o.mx = st.mx;   // left out for Classic, so old links open unchanged
      matchScen(o);
      if (st.scn) { o.sn = st.scn; if (st.sv >= 0) o.sv = curS().variants[st.sv].key; }
      api.save(o); paintScen();
    }

    /* ---------- start ---------- */
    if (st.mx === 'showdown') { if (!LEARN.includes(st.method)) st.method = 'sarsa'; if (!st.cmp || st.cmp === st.method) st.cmp = st.method === 'q' ? 'sarsa' : 'q'; selAlg.set(st.method, true); }
    if (st.pe === 'custom') optimalArrows();
    validCell(); syncAlg();
    syncWorldControls(); methodControls(); makeRunner(); buildStage(); ready = true; resetRun(); fitHeights();
    let iw = window.innerWidth;
    const offR = PG.onResize(L.stage, () => { if (iw !== window.innerWidth) { iw = window.innerWidth; fitHeights(); } sideBySide(); draw(); }), offT = PG.onTheme(() => draw());
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Start with a scenario.</b> The bar above the lab sets up the world, the method and every setting for one idea, with three or four versions to compare. Press Play, then click the next version: the finished one stays in the chart and on the grid, in its own color. "Compare all" runs all of them. The small line under a version is its result: what the start is worth, how many sweeps it took, the average reward of the last 20 episodes, or the number of real moves. "Tutorial" opens the lesson that explains the idea. "Free play" gives you back the empty bar; your settings stay.</li>
<li><b>Pick a world and a method.</b> "Start from" loads a classic world. Dynamic programming methods (policy evaluation, value iteration, policy iteration) know the world's rules and sweep over all cells; press Sweep or Play. Learning methods (Monte Carlo, SARSA, expected SARSA, Q-learning, Dyna-Q) do not know the rules: a yellow agent walks the grid and learns from what happens. Step moves it once; Play at "Fast" or "Max" runs many episodes per frame.</li>
<li><b>Inspect.</b> Hover or click a cell. For dynamic programming you see its Bellman backup: every action's probability-weighted sum of reward plus discounted next value, with the numbers. For a learner you see the last update of Q at that cell, and the SARSA, Q-learning and expected SARSA targets of that same transition. In the Q(s,a) view each cell has four triangles, one per action: click one. Click the agent for its episode so far, or the learning curve for one episode. Esc clears a pin. Cells are numbered (column, row) from the top left.</li>
<li><b>Read the chart.</b> For a learner it shows the sum of rewards of every episode (thin) and the average of the last 10 (thick); "Moves" shows how long the episodes were instead. For dynamic programming "Value of S" switches between what the start is worth and the largest change of a sweep. "Keep curve" leaves a run in the picture, with its route, while you try another setting; "Clear" removes the kept runs.</li>
<li><b>Edit the world.</b> Choose a tool (Wall, Pit, Goal, Start, Wind) and click or drag on the grid. Wind cycles a column's upward push 0, 1, 2. The sliders set the goal and pit rewards, the slip probability (moves go to either side), the reward per step and the discount γ. Dynamic programming keeps its values when you edit, so you can watch them re-flow.</li>
<li><b>Compare.</b> With a learning method, "Compare with" runs a second learner on the same world with the same random seed and draws both, with both learning curves.</li>
<li><b>Modes.</b> The tabs above the lab pick a mode. "Classic" is the grid and the Inspector. The other modes add a panel about one cell (click a cell, or move with the arrow keys; the purple frame marks it). <i>Detective</i> draws the cell's Bellman backup as a block diagram (each action, its possible landings with their slip probabilities, r + γ V(s′), the expected value Q, then the max or the policy's average), or for a learner its last update (reward, next values, target, error, new Q), and shows the parts that add up to the value. <i>Storyteller</i> replays that backup, or the agent's next update, one box at a time. <i>Showdown</i> runs two learners on the same world and seed, frames the cells where their greedy actions disagree, and compares their routes and returns. <i>Guess first</i> hides the values and arrows: guess which way the policy goes in a cell, then see why; it keeps your score. Click any box or row for its math in the Inspector.</li>
<li><b>Your own world.</b> The lab's data is the world itself: "Empty 8 × 6 (draw your own)" starts from an empty room, and the Wall, Pit, Goal, Start and Wind tools paint any preset. Edited worlds are saved in the link, so you can share them.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Safe or optimal?</b> Open the scenario “SARSA or Q-learning” and press “Compare all”. Which route does each method take, and which one collects the most reward? Then pick SARSA and set ε decay to 0.98: which route does it learn now?</li>
<li><b>Textbook values.</b> Small 4 × 4 classic, policy evaluation of the uniform random policy, Play until converged. Click cells: do you get −14, −20 and −22? Switch to value iteration: how many sweeps until it stops?</li>
<li><b>Risk.</b> The 4 × 3 world with value iteration. Set the reward per step to −0.04, then −0.4, then 0. Why does the policy next to the pit change, and why does it walk into the wall at 0?</li>
<li><b>Discounting.</b> Four rooms with value iteration at γ = 0.95, then 0.7. Read V(start) and watch how fast the values fade with distance from the goal: what is V two cells from the goal, and why is it γ?</li>
<li><b>Your own scenario.</b> Free play, Four rooms, Q-learning. Play 50 episodes at Fast, press “Keep curve”, choose Dyna-Q with n = 20 and play again. How many episodes does each need before the curve flattens?</li>
<li><b>Find the switch.</b> Scenario “Discount”, version 0.5. Move γ up in small steps: at which value does the arrow in S turn to the large goal? Lesson 3 of the tutorial has the answer.</li>
<li><b>Wind.</b> Windy grid world with SARSA for 200 episodes. Then raise the slip to 0.2: why do the arrows near the goal change?</li>
<li><b>Policy iteration is fast.</b> Maze with traps, policy iteration with exact evaluation: count the rounds (purple dots mark cells whose action changed).</li></ul>
<p>Every algorithm is written from scratch for this page and checked against an independent NumPy model of the same world: the policy evaluation matches the linear solve \\((I-\\gamma P_\\pi)V=r_\\pi\\), value iteration satisfies the Bellman optimality equation and equals policy iteration, and in a world without slip Q-learning converges to the optimal Q.</p>
<h2>What is simplified</h2>
<p>The worlds are tiny (the largest preset has 13 × 13 cells). A learner keeps one number for every cell and move, so nothing it learns carries over to a similar cell; large problems replace this table with a neural network. Every Q value starts at 0. On the cliff, where every move costs something, 0 is too hopeful, so Q-learning tries the other moves even with ε = 0.</p>
<p>The step size α never shrinks, so in a world with slip the Q values do not settle on the true ones. The average of the last 20 returns includes the random exploring moves, so it does not show how good the learned route is on its own. Two learners with the same seed do not have the same luck: they soon go different ways.</p>
<h2>References</h2>
<ul><li>R. S. Sutton and A. G. Barto, <a href="http://incompleteideas.net/book/the-book-2nd.html" target="_blank" rel="noopener">Reinforcement Learning: An Introduction</a>, MIT Press, 2nd ed., 2018. The cliff, the windy grid, the 4 × 4 grid and Monte Carlo control.</li>
<li>S. Russell and P. Norvig, Artificial Intelligence: A Modern Approach, Pearson, 4th ed., 2020. The 4 × 3 world.</li>
<li>R. Bellman, Dynamic Programming, Princeton University Press, 1957. Value iteration.</li>
<li>R. A. Howard, Dynamic Programming and Markov Processes, MIT Press, 1960. Policy iteration.</li>
<li>C. J. C. H. Watkins and P. Dayan, <a href="https://doi.org/10.1007/BF00992698" target="_blank" rel="noopener">Q-learning</a>, Machine Learning, 1992.</li>
<li>G. A. Rummery and M. Niranjan, On-line Q-learning using connectionist systems, Technical report, Cambridge University, 1994. SARSA.</li>
<li>H. van Seijen, H. van Hasselt, S. Whiteson and M. Wiering, <a href="https://doi.org/10.1109/ADPRL.2009.4927542" target="_blank" rel="noopener">A theoretical and empirical analysis of Expected Sarsa</a>, IEEE Symposium on Adaptive Dynamic Programming and Reinforcement Learning, 2009.</li>
<li>R. S. Sutton, <a href="https://doi.org/10.1016/B978-1-55860-141-3.50030-4" target="_blank" rel="noopener">Integrated architectures for learning, planning, and reacting based on approximating dynamic programming</a>, International Conference on Machine Learning, 1990. Dyna-Q.</li></ul>`);
    return { destroy() { runner && runner.stop(); stopCompare(); scBar.remove(); stopStory(); offR(); offT(); insp.destroy(); modeBar.destroy(); cancelAnimationFrame(dsoon); } };
  });
})();
