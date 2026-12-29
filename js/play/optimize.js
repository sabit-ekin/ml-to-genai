/* Optimizer arena (#play-optimize): seven optimizers race on famous loss surfaces, on a contour map or a
   rotatable 3-D surface, with a loss chart and a leaderboard. Click any step to see its update with the numbers;
   hover the map to read the gradient and curvature there. Paths come from optimize-algo.js (tested in node).
   Scenarios (link parameters sn, sv): ready-made cases from optimize-algo.js; every version is computed at once, so the
   small pictures, the loss chart and the bar follow the same step and can be compared.
   Classic opens at step 0: only the landscape and the start. After the first run (seen) a changed setting shows the new
   paths at once; another surface, another scenario or Reset goes back to step 0.
   Modes (tab bar, link parameter mx): Classic (the race), Inside the update (one update as a block diagram with its
   numbers, and the parts that add up to the step), Step by step (the same update box by box), Guess the winner. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.optimize, T = PG.tex, F = PG.fmt, esc = PG.esc;
  const KEYS = ['gd', 'momentum', 'nesterov', 'adagrad', 'rmsprop', 'adam', 'newton'];
  const COLOR = { gd: 'slate', momentum: 'blue', nesterov: 'purple', adagrad: 'green', rmsprop: 'orange', adam: 'rose', newton: 'gold' };
  const NOISE = A.NOISE, DASH = [[], [8, 4], [2, 4], [10, 3, 2, 3]];   // DASH: a line pattern per version, so color is not the only sign
  const RULE = {
    gd: '\\theta_k=\\theta_{k-1}-\\eta\\,g_k',
    momentum: 'v_k=\\mu v_{k-1}+g_k,\\quad \\theta_k=\\theta_{k-1}-\\eta\\,v_k',
    nesterov: 'v_k=\\mu v_{k-1}+g_k,\\quad \\theta_k=\\theta_{k-1}-\\eta\\,(g_k+\\mu v_k)',
    adagrad: 's_k=s_{k-1}+g_k^2,\\quad \\theta_k=\\theta_{k-1}-\\frac{\\eta\\,g_k}{\\sqrt{s_k}+\\epsilon}',
    rmsprop: 's_k=\\rho s_{k-1}+(1-\\rho)g_k^2,\\quad \\theta_k=\\theta_{k-1}-\\frac{\\eta\\,g_k}{\\sqrt{s_k}+\\epsilon}',
    adam: ['m_k=\\beta_1m_{k-1}+(1-\\beta_1)g_k,\\quad v_k=\\beta_2v_{k-1}+(1-\\beta_2)g_k^2', '\\theta_k=\\theta_{k-1}-\\frac{\\eta\\,\\hat m_k}{\\sqrt{\\hat v_k}+\\epsilon},\\quad \\hat m_k=\\frac{m_k}{1-\\beta_1^k},\\ \\hat v_k=\\frac{v_k}{1-\\beta_2^k}'],
    newton: '\\theta_k=\\theta_{k-1}-\\eta\\,(H_k+\\lambda I)^{-1}g_k'
  };
  const WHY = {
    gd: 'Step straight downhill, by the same multiple η of the gradient everywhere. Simple, but slow in narrow valleys: it zig-zags across the steep direction while crawling along the flat one.',
    momentum: 'Keep a running sum v of past gradients (a velocity) and step along it. Consistent directions add up; zig-zags cancel. Too much momentum overshoots.',
    nesterov: 'Like momentum, but the step also looks ahead by adding μ v to the current gradient, which damps overshooting.',
    adagrad: 'Divide each coordinate\'s step by the root of the sum of all its past squared gradients. Steep coordinates get small steps; but the sum only grows, so steps shrink forever.',
    rmsprop: 'Like AdaGrad, but with a decaying average of squared gradients, so the step size can recover when the slope changes.',
    adam: 'Momentum (m) plus RMSProp-style scaling (v), both corrected for starting at zero. Steps are roughly η in size in every coordinate, whatever the gradient\'s scale.',
    newton: 'Use the curvature (the Hessian H) to jump to the minimum of the local quadratic model. One step on a quadratic; attracted to saddles unless damped (here λ is raised until H + λI is positive definite).'
  };
  // the modes: [key, tab label, one-line description shown at the top of the panel (and as the tab's tooltip)]
  const MODES = [
    ['classic', 'Classic', 'The race: every path on the map, the loss chart and the leaderboard.'],
    ['inside', 'Inside the update', 'One update of one optimizer as a block diagram with its real numbers. Every optimizer builds a direction u and a rate r, then steps Δθ = −r ⊙ u. Pick the optimizer and the update (or click a dot on a path); click any box or bar for its math.'],
    ['story', 'Step by step', 'Press Replay and one update unfolds box by box, in the diagram and on the map, with the Inspector narrating each box. Then the next update follows.'],
    ['guess', 'Guess the winner', 'The race is hidden. Guess which optimizer wins, then watch the race. The winner is the first to get within 10⁻³ of the lowest loss; if nobody does, the lowest loss at the end.']
  ];
  // the boxes of one update, in the order Step by step lights them. Top lane: the direction u; bottom lane: the rate r
  const SEQ = { gd: ['th0', 'g', 'r2', 'step', 'th1'], momentum: ['th0', 'g', 'u1', 'r2', 'step', 'th1'], nesterov: ['th0', 'g', 'u1', 'u2', 'r2', 'step', 'th1'], adagrad: ['th0', 'g', 'r1', 'r2', 'step', 'th1'], rmsprop: ['th0', 'g', 'r1', 'r2', 'step', 'th1'], adam: ['th0', 'g', 'u1', 'u2', 'r1', 'r2', 'step', 'th1'], newton: ['th0', 'g', 'r1', 'r2', 'u2', 'step', 'th1'] };
  const PREF = ['adam', 'momentum', 'nesterov', 'rmsprop', 'adagrad', 'newton', 'gd'];
  const TITLE = {
    th0: () => 'θ before', g: () => 'gradient g', step: () => 'step Δθ', th1: () => 'θ after',
    u1: k => (k === 'adam' ? 'mean m' : 'velocity v'),
    u2: k => (k === 'adam' ? 'corrected m̂' : k === 'nesterov' ? 'look-ahead' : 'direction u'),
    r1: k => (k === 'adam' ? 'mean square v' : k === 'newton' ? 'Hessian H' : k === 'adagrad' ? 'sum of g²' : 'average of g²'),
    r2: k => (k === 'newton' ? 'damped H + λI' : k === 'adam' ? 'rate η/√v̂' : k === 'adagrad' || k === 'rmsprop' ? 'rate η/√s' : 'rate η')
  };
  // the "adds up" view: the weight of past gradient j in update k, and the part it contributes (for the Inspector)
  const WF = { gd: 'w=1', momentum: 'w=\\mu^{k-j}', nesterov: 'w=1+\\mu\\ (j=k),\\quad w=\\mu^{k-j+1}\\ (j<k)', adam: 'w=\\frac{(1-\\beta_1)\\,\\beta_1^{k-j}}{1-\\beta_1^{k}}', adagrad: 'w=1', rmsprop: 'w=(1-\\rho)\\,\\rho^{k-j}' };
  const PF = { gd: '-\\eta\\,w\\,g_j', momentum: '-\\eta\\,w\\,g_j', nesterov: '-\\eta\\,w\\,g_j', adam: '-r\\odot w\\,g_j', adagrad: 'w\\,g_j^2', rmsprop: 'w\\,g_j^2' };

  PG.register('optimize', function (body, api) {
    const P = api.params;
    const st = {
      surf: A.SURF[P.s] ? P.s : 'bowl', kappa: +P.kappa || 10, theta: P.theta != null ? +P.theta : 0.5,
      N: +P.n || 150, t: 0, view: P.view === '3d' ? '3d' : '2d', noise: +P.noise || 0, batch: +P.batch || 8,
      on: new Set((P.on || 'gd,momentum,rmsprop,adam').split(',').filter(k => KEYS.includes(k))),
      lr: {}, mu: P.mu != null ? +P.mu : 0.9, b1: P.b1 != null ? +P.b1 : 0.9, b2: P.b2 != null ? +P.b2 : 0.999, rho: P.rho != null ? +P.rho : 0.9, sd: +P.sd || 7,
      sched: A.SCHEDS[P.sc] ? P.sc : 'none', plan: +P.sl > 0 && +P.sl !== (+P.n || 150) ? +P.sl : null,   // the learning-rate schedule and the length of its plan (null: all steps)
      scn: A.scenario(P.sn) ? P.sn : null, sv: -1,   // the scenario and the version shown (−1: changed by hand)
      start: P.x0 != null && P.y0 != null ? [+P.x0, +P.y0] : null, yaw: -0.7, pitch: 0.95,
      // the mode, the optimizer looked inside (io), the box reached in Step by step (rev), the guess and the score
      mx: MODES.some(m => m[0] === P.mx) ? P.mx : 'classic', io: KEYS.includes(P.io) ? P.io : null, rev: -1, guess: null, score: [0, 0]
    };
    // seen: a run in Classic has reached its last step. home: the step Classic was left at. waits: nothing has run yet. upTo: the last
    // step the pictures may show
    let seen = !!api.finished, home = 0;
    const fresh = () => { seen = !!api.finished; home = 0; }, waits = () => st.mx === 'classic' && !seen && !st.t, upTo = () => (st.mx === 'classic' && !seen ? st.t : Infinity);
    const NOTYET = 'not run yet', WAIT = ['Not started yet: press Play', 'Press Play'];
    let S = A.surface(st.surf, { kappa: st.kappa, theta: st.theta }), paths = {}, fmin = 0, field = null, dragStart = false, rot = null;
    let gen = 0, anMemo = null, panelSig = '', storyT = 0, vers = null, strip = null;   // gen: bumped whenever the paths are recomputed

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    const grow = PG.grow(body, { stick: st.mx === 'classic' });   // no scrolling inside: in a mode the lab grows with the panel
    L.stage.classList.add('op-stage');
    if (!document.getElementById('op-style')) {
      const s = document.createElement('style'); s.id = 'op-style';
      s.textContent = '.pg-stage.op-stage{display:grid;grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,1fr);gap:.6em}.op-left{display:grid;grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,1fr) 12.5em;gap:.6em;min-height:0;min-width:0}.op-side{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:.6em;min-height:0}.op-board{font:400 .78em var(--ui);background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:.4em .6em;overflow:hidden;container-type:inline-size}.op-dm2{display:none}@container (max-width:420px){.op-board .op-dm{display:none}.op-board .op-dm2{display:block;font-size:.86em;font-weight:400;color:var(--ink-2)}}.op-board table{width:100%;border-collapse:collapse}.op-board th{font-weight:700;color:var(--ink-2);text-align:left;padding:.15em .3em;vertical-align:bottom;white-space:nowrap}.op-board td{padding:.15em .3em;font-family:var(--mono);font-size:.95em;white-space:nowrap}.op-board tr+tr td{border-top:1px solid var(--line)}.op-board i,.op-rank i,.op-who i{display:inline-block;width:.75em;height:.75em;border-radius:50%;background:var(--c);margin-right:.35em;vertical-align:-.05em}.op-opt .ctl{padding-left:1.6em}.op-sw{display:inline-block;width:.8em;height:.8em;border-radius:50%;background:var(--c)}'
        + '.op-panel{display:none;align-self:start}.pg-stage.op-stage.op-mix{grid-template-rows:auto;align-content:start}.op-mix .op-left{grid-template-rows:22em 8.5em}.op-mix .op-side{grid-template-columns:minmax(0,1fr)}.op-mix .op-board{display:none}.op-mix .op-panel{display:block}'
        + '.pg-stage.op-stage.op-mix.op-wide{grid-template-columns:minmax(0,1fr) minmax(0,1.15fr)}.op-mix.op-wide .op-left{position:sticky;top:var(--pg-top);align-self:start;height:min(calc(100vh - 54px - 1.6em),40em);grid-template-rows:minmax(0,1fr) 8.5em}'
        + '.op-hint{color:var(--ink-2);margin:0 0 .5em;line-height:1.45}.op-who{display:flex;flex-wrap:wrap;gap:.3em;margin:.1em 0 .45em}.op-who .btn{font-size:.85em;padding:.25em .7em}.op-who .btn[aria-pressed="true"]{border-color:var(--c);box-shadow:inset 0 0 0 1px var(--c);background:color-mix(in srgb,var(--c) 14%,var(--surface))}'
        + '.op-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .5em;font-size:.9em;color:var(--ink-2)}.op-wf .pg-n rect{fill:color-mix(in srgb,var(--c) 42%,var(--surface))}.op-wf .pg-n.on rect{fill:color-mix(in srgb,var(--c) 72%,var(--surface))}.op-wrow{cursor:pointer}.op-dim{opacity:.22}'
        + '.op-gbox{min-height:20em}.op-gbox .pg-verdict{min-height:4.6em}.op-rank{width:100%;border-collapse:collapse;font-size:.92em}.op-rank th{text-align:left;color:var(--ink-2);font-weight:700;padding:.2em .35em;vertical-align:bottom}.op-rank td{padding:.2em .35em;border-top:1px solid var(--line);white-space:nowrap}.op-rank td.n{font-family:var(--mono)}.op-empty{color:var(--ink-2);padding:2em 1em;text-align:center}'
        + '.op-ch{display:grid;grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,1fr);gap:.45em;min-width:0;min-height:0}.op-rate{display:none}.op-sch .op-rate{display:block}.op-sch .op-ch{grid-template-rows:minmax(0,1fr) 6.6em}.op-sch:not(.op-mix) .op-left{grid-template-rows:minmax(0,1fr) 18em}.op-mix.op-sch .op-ch{grid-template-columns:repeat(2,minmax(0,1fr));grid-template-rows:minmax(0,1fr)}.op-off{opacity:.45}'
        + '.op-draw{margin-top:.5em}.op-scn .op-left{grid-template-rows:minmax(0,1fr) 16em}.op-scn.op-sch .op-left{grid-template-rows:minmax(0,1fr) 20em}.op-scn .op-board{display:none}.op-scn .op-side{grid-template-columns:minmax(0,1fr) minmax(0,1.75fr)}.op-strip{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.45em;min-width:0;min-height:0}.op-strip[data-n="4"]{grid-template-columns:1fr 1fr;grid-template-rows:1fr 1fr}.op-strip .pg-cv{cursor:pointer;min-height:0;border-bottom:4px solid var(--vc)}.op-strip .pg-cv.on{border-color:var(--vc);box-shadow:0 0 0 1px var(--vc)}'
        + '@media (max-width:760px){.op-scn .op-left,.op-scn.op-sch .op-left,.op-sch:not(.op-mix) .op-left{grid-template-rows:auto auto}.pg-stage.op-sch .op-ch{grid-template-columns:minmax(0,1fr);grid-template-rows:auto auto}.pg-stage.op-stage .op-side .op-rate{min-height:0;height:8.5em}.op-scn .op-side{grid-template-columns:minmax(0,1fr)}.pg-stage.op-scn .op-strip .pg-cv{min-height:0;height:13em}.pg-stage.op-scn .op-strip[data-n="4"] .pg-cv{height:6.3em}.op-scn .op-strip{order:-1}.pg-lab.pg-grow .op-scn ~ .pg-insp{min-height:28em}.pg-stage.op-stage,.pg-stage.op-stage.op-mix{grid-template-rows:auto}.op-left,.op-mix .op-left{grid-template-rows:auto auto}.pg-stage.op-stage .op-map{min-height:72vw}.op-side{grid-template-columns:1fr}.op-side .pg-cv{min-height:50vw}.op-gbox{min-height:27em}}';
      document.head.appendChild(s);
    }
    const left = PG.el(L.stage, 'div', 'op-left');
    const map = PG.canvas(left, { label: 'Loss surface with the optimizer paths', drag: true, cls: 'op-map' });
    const side = PG.el(left, 'div', 'op-side');
    const ch = PG.el(side, 'div', 'op-ch'), chart = PG.canvas(ch, { label: 'Loss against step for each optimizer', caption: 'Loss above the minimum, log scale' });
    const rate = PG.canvas(ch, { label: 'Learning rate against step', caption: 'Learning rate η', cls: 'op-rate' });
    const board = PG.el(side, 'div', 'op-board');
    const modeBar = PG.modes(body, MODES, st.mx, v => setMode(v));

    // the learning-rate chart is there when a schedule is on, or when the open scenario compares schedules
    const schOn = () => st.sched !== 'none' || (scnOn() && curS().variants.some(v => v.set.sc)), planN = () => st.plan || st.N;

    /* ---------- scenarios ---------- */
    const curS = () => (st.scn ? A.scenario(st.scn) : null), scnOn = () => !!st.scn && st.mx === 'classic';
    // the color of an optimizer: its own, or in a scenario the color of the version shown. After a change by hand (sv −1) the
    // versions stay in the chart, so an optimizer whose own color a version has gets one that is free
    const SPARE = ['teal', 'gold', 'rose', 'slate'];
    const colOf = k => {
      if (!st.scn || !st.on.has(k)) return COLOR[k];
      if (st.sv >= 0) return PG.SCN_COL[st.sv];
      const used = PG.SCN_COL.slice(0, curS().variants.length), on = KEYS.filter(q => st.on.has(q)), own = on.filter(q => !used.includes(COLOR[q])).map(q => COLOR[q]);
      if (!used.includes(COLOR[k])) return COLOR[k];
      return SPARE.filter(c => !own.includes(c))[on.filter(q => used.includes(COLOR[q])).indexOf(k)] || COLOR[k];
    };
    // the dot beside an optimizer in the list: the color its curve has. In a scenario one that is switched off gets the color of the
    // version that uses it, and a gray dot if no version does
    const dotOf = k => {
      if (!st.scn || st.on.has(k)) return `var(--p-${colOf(k)})`;
      const S0 = curS(), i = S0.variants.findIndex(v => (v.set.on || S0.set.on || '').split(',').includes(k));
      return i < 0 ? 'var(--line)' : `var(--p-${PG.SCN_COL[i]})`;
    };
    const scBar = PG.scenarios(body, {
      list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: applyScen, leave: () => { leaveScen(); rebuild(); },
      free: ['Every setting is yours: race several optimizers at once. Or pick a scenario: it sets up one idea, with three or four versions to compare.', 'Changing a setting later never breaks anything: click the scenario again to get it back.']
    });
    // every version of the open scenario, run to the end (instant); a new random draw gives all of them the same new seed
    function versions() { const S0 = curS(); if (!S0) return null; const id = st.scn + '|' + st.sd; if (!vers || vers.id !== id) vers = { id, R: S0.variants.map((_, i) => A.fromLink(Object.assign({}, A.scenarioSet(S0, i), S0.fresh ? { sd: st.sd } : {}))) }; return vers.R; }
    function leaveScen() { st.scn = null; st.sv = -1; vers = null; gSx.style.minHeight = ''; }
    // versions on different surfaces have different sliders: keep the room of the tallest, so nothing moves
    function reserve(S0) {
      gSx.style.minHeight = ''; const own = st.surf, all = [...new Set(S0.variants.map((_, i) => A.full(A.scenarioSet(S0, i)).s))]; if (all.length < 2) return;
      const h = Math.max(...all.map(k => { st.surf = k; buildSurfaceControls(); return Math.ceil(gSx.getBoundingClientRect().height); })); st.surf = own; buildSurfaceControls(); gSx.style.minHeight = h + 'px';
    }
    function applyScen(key, i) {
      const S0 = A.scenario(key); if (!S0) return;
      const same = st.scn === key, t = st.t, at0 = same && t < st.N, o = A.scenarioSet(S0, i), q = A.full(o);
      insp.hover(null); insp.pin(null); if (!same) { run.stop(); st.sd = 7; fresh(); }
      if (st.mx === 'guess') { st.mx = 'classic'; modeBar.set('classic'); grow.stick(true); }
      Object.assign(st, { scn: key, sv: i, surf: q.s, N: q.n, on: new Set(q.on.split(',')), start: [q.x0, q.y0], noise: +q.noise || 0, batch: q.batch || st.batch, mu: q.mu === '' ? 0.9 : q.mu, b1: 0.9, b2: 0.999, rho: 0.9, sched: q.sc || 'none', plan: q.sl !== '' && q.sl !== q.n ? q.sl : null });
      if (q.kappa !== '') { st.kappa = q.kappa; st.theta = q.theta; }
      selS.set(st.surf, true); sMu.set(st.mu, true); sB1.set(st.b1, true); sB2.set(st.b2, true); sRho.set(st.rho, true); sN.set(st.N, true); paintSched();
      buildSurfaceControls(); reserve(S0); q.rates.split(',').forEach(u => { const [k, v] = u.split(':'); if (+v !== S.lrs[k]) st.lr[k] = +v; }); optControls();
      rebuild(true);
      if (at0 || (same && focus())) { st.t = M.clamp(t, focus() ? 1 : 0, st.N); scrub.set(st.t, true); draw(); insp.refresh(); }   // another version at the same step
    }
    function buildStrip() {
      const S0 = curS();
      if (strip && (!scnOn() || strip.key !== st.scn)) { strip.el.remove(); strip = null; }
      L.stage.classList.toggle('op-scn', scnOn());
      if (!scnOn() || strip) return;
      const el = PG.el(side, 'div', 'op-strip'); el.dataset.n = S0.variants.length;
      strip = { el, key: st.scn, cv: S0.variants.map((v, i) => {
        const c = PG.canvas(el, { label: `Version ${v.name} (press Enter to choose it)` }); c.wrap.style.setProperty('--vc', `var(--p-${PG.SCN_COL[i]})`);
        PG.pointer(c.el, { click: () => applyScen(st.scn, i) }); c.el.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); applyScen(st.scn, i); } });
        return c; }) };
    }
    // the panel of a mode: block diagram, the parts that add up, the replay buttons or the guess
    const panel = PG.dpanel(L.stage, { onBox: id => boxClick(id), onHover: id => insp.hover(id ? { kind: 'box', id } : null) });
    panel.classList.add('op-panel'); panel.removeAttribute('aria-live');   // the Inspector narrates; the panel redraws while playing

    const gS = PG.ui.group(L.rail, 'Surface');
    const selS = PG.ui.select(gS, { label: 'Loss surface', value: st.surf, options: Object.entries(A.SURF).map(([k, s]) => [k, s.name]), onChange: v => { run.stop(); fresh(); st.surf = v; st.start = null; buildSurfaceControls(); rebuild(true); } });
    const gSx = PG.el(gS, 'div', 'pg-grp-in');
    const segView = PG.ui.seg(gS, { label: 'View', value: st.view, options: [['2d', 'Contour map'], ['3d', '3-D surface']], onChange: v => { st.view = v; save(); draw(); } });
    PG.ui.note(gS, 'Drag the start point (or Shift-click the map) to move it. In 3-D, drag to rotate.');

    const gO = PG.ui.group(L.rail, 'Optimizers');
    const optBox = PG.el(gO, 'div', '');
    const sSc = PG.ui.select(gO, { label: 'Learning-rate schedule (for every optimizer)', value: st.sched, options: Object.entries(A.SCHEDS), onChange: v => { st.sched = v; paintSched(); rebuild(); } });
    const sSl = PG.ui.slider(gO, { label: 'Length of the plan (steps)', min: 10, max: 1000, step: 10, value: planN(), onInput: v => { st.plan = v === st.N ? null : v; rebuild(); } });
    function paintSched() { const off = st.sched === 'none'; sSc.set(st.sched, true); sSl.set(planN(), true); sSl.el.classList.toggle('op-off', off); sSl.el.inert = off; }
    paintSched();
    const gH = PG.ui.group(L.rail, 'Settings shared by the optimizers');
    const sMu = PG.ui.slider(gH, { label: 'Momentum μ', min: 0, max: 0.99, step: 0.01, value: st.mu, fmt: v => v.toFixed(2), onInput: v => { st.mu = v; rebuild(); } });
    const sB1 = PG.ui.slider(gH, { label: 'Adam β₁', min: 0, max: 0.99, step: 0.01, value: st.b1, fmt: v => v.toFixed(2), onInput: v => { st.b1 = v; rebuild(); } });
    const sB2 = PG.ui.slider(gH, { label: 'Adam β₂', min: 0.9, max: 0.9999, step: 0.0001, value: st.b2, fmt: v => v.toFixed(4), onInput: v => { st.b2 = v; rebuild(); } });
    const sRho = PG.ui.slider(gH, { label: 'RMSProp ρ', min: 0, max: 0.999, step: 0.001, value: st.rho, fmt: v => v.toFixed(3), onInput: v => { st.rho = v; rebuild(); } });
    const sN = PG.ui.slider(gH, { label: 'Steps', min: 10, max: 1000, step: 10, value: st.N, onChange: v => { st.N = v; if (st.plan === v) st.plan = null; paintSched(); rebuild(true); } });

    const gR = PG.ui.group(L.rail, 'Run', { run: true });
    const run = PG.runner(gR, {
      speeds: [['Slow', 0.25], ['Normal', 1], ['Fast', 4]], speed: 1,
      step: () => { if (st.t >= st.N) st.t = 0; st.t++; scrub.set(st.t, true); return st.t < st.N; },   // Play at the end replays from step 0
      reset: () => { if (st.mx === 'classic') seen = false; st.t = 0; scrub.set(0, true); },
      toEnd: () => { st.t = st.N; scrub.set(st.N, true); },
      draw: () => { draw(); insp.refresh(); },
      visible: () => map.visible()
    });
    const scrub = PG.ui.slider(gR, { label: 'Show up to step', min: 0, max: st.N, step: 1, value: 0, onInput: v => { run.stop(); stopStory(); st.rev = -1; st.t = v; draw(); insp.refresh(); } });

    function optControls() {
      optBox.innerHTML = '';
      const C = PG.col();
      KEYS.forEach(k => {
        const row = PG.el(optBox, 'div', 'op-opt');
        const chk = PG.ui.check(row, { label: `<span class="op-sw" style="--c:${dotOf(k)}" data-k="${k}"></span> ${A.OPT[k].name}`, value: st.on.has(k), onChange: v => { v ? st.on.add(k) : st.on.delete(k); lrS.el.hidden = !v; rebuild(); } });
        const def = S.lrs[k];
        const lrS = PG.ui.slider(row, { label: 'learning rate η', min: -40, max: 40, step: 1, value: st.lr[k] || def, map: v => +(def * Math.pow(10, v / 20)).toPrecision(2), unmap: v => Math.round(20 * Math.log10(v / def)), fmt: v => String(v), onInput: v => { st.lr[k] = v; rebuild(); } });
        lrS.el.hidden = !st.on.has(k);
        void chk; void C;
      });
    }
    let bDraw = null;
    const paintDraw = () => { if (bDraw) bDraw.disabled = !(st.scn && curS().fresh) && !(st.surf === 'linreg' ? st.batch < 40 : st.noise > 0); };   // nothing random: nothing to draw
    function buildSurfaceControls() {
      gSx.innerHTML = '';
      S = A.surface(st.surf, { kappa: st.kappa, theta: st.theta });
      if (st.surf === 'bowl') {
        PG.ui.slider(gSx, { label: 'Condition number κ', min: 0, max: 40, step: 1, value: st.kappa, map: v => +Math.pow(10, v / 20).toPrecision(2), unmap: v => Math.round(20 * Math.log10(v)), onInput: v => { st.kappa = v; S = A.surface('bowl', { kappa: v, theta: st.theta }); rebuild(true); } });
        PG.ui.slider(gSx, { label: 'Valley angle', min: 0, max: 3.14, step: 0.02, value: st.theta, fmt: v => Math.round(v * 180 / Math.PI) + '°', onInput: v => { st.theta = v; S = A.surface('bowl', { kappa: st.kappa, theta: v }); rebuild(true); } });
      }
      if (st.surf === 'linreg') PG.ui.seg(gSx, { label: 'Batch size (40 = full gradient)', value: String(st.batch), options: [['1', '1'], ['4', '4'], ['8', '8'], ['16', '16'], ['40', '40']], onChange: v => { st.batch = +v; paintDraw(); rebuild(); } });
      else PG.ui.slider(gSx, { label: 'Gradient noise σ', min: 0, max: 1, step: 0.02, value: st.noise, fmt: v => F(v * NOISE[st.surf], 2), onInput: v => { st.noise = v; paintDraw(); rebuild(); } });
      bDraw = PG.ui.buttons(gSx, [{ label: 'New random draw', title: 'Draw other random numbers for the noise or the batches', onClick: () => { st.sd++; rebuild(); } }]).btns[0]; bDraw.parentNode.classList.add('op-draw'); paintDraw();
      st.lr = {};
      optControls();
    }

    /* ---------- computing ---------- */
    const focus = () => st.mx === 'inside' || st.mx === 'story';
    const hidden = () => st.mx === 'guess' && st.guess == null;   // the race is not shown before the guess
    function rebuild(newField) {
      if (!S) S = A.surface(st.surf, { kappa: st.kappa, theta: st.theta });
      if (!st.start) st.start = S.start.slice();
      const hp = { mu: st.mu, b1: st.b1, b2: st.b2, rho: st.rho, eps: 1e-8, damp: 1e-3 };
      paths = {};
      st.on.forEach(k => { paths[k] = A.run(S, k, st.start, st.N, { lr: st.lr[k] || S.lrs[k], hp, noise: S.stochastic ? 0 : st.noise * NOISE[st.surf], batch: S.stochastic ? st.batch : 0, seed: st.sd, sched: st.sched, plan: planN() }); });
      fmin = Math.min(...S.minima.map(m => S.f(m[0], m[1])));
      gen++; anMemo = null; stopStory(); st.rev = -1;
      if (st.mx === 'guess' && st.guess != null) { st.guess = null; run.stop(); }   // a new race: guess again
      syncIO();
      if (newField) { field = null; home = seen ? st.N : 0; }
      st.t = newField ? (focus() ? Math.min(st.N, 8) : st.mx === 'guess' ? st.N : home) : Math.min(st.t, st.N);
      scrub.input.max = st.N; scrub.set(st.t, true);
      save(); layoutMode(); draw(); insp.refresh();
    }
    function save() {
      const o = { s: st.surf, n: st.N, view: st.view, on: [...st.on].join(','), x0: +st.start[0].toFixed(3), y0: +st.start[1].toFixed(3) };
      if (st.surf === 'bowl') { o.kappa = st.kappa; o.theta = st.theta; }
      if (st.surf === 'linreg') o.batch = st.batch; else if (st.noise) o.noise = st.noise;
      if (st.mu !== 0.9) o.mu = st.mu; if (st.b1 !== 0.9) o.b1 = st.b1; if (st.b2 !== 0.999) o.b2 = st.b2; if (st.rho !== 0.9) o.rho = st.rho;
      if (st.sched !== 'none') { o.sc = st.sched; if (st.plan) o.sl = st.plan; }
      if (st.mx !== 'classic') o.mx = st.mx;
      if (focus() && st.io) o.io = st.io;
      const lrs = [...st.on].filter(k => st.lr[k] && st.lr[k] !== S.lrs[k]).map(k => `${k}:${st.lr[k]}`).join(',');   // only the rates the reader changed
      if (lrs) o.lrs = lrs;
      if (st.sd !== 7 && (st.surf === 'linreg' ? st.batch < 40 : st.noise)) o.sd = st.sd;
      if (st.scn) {   // which version of the scenario is this? Another surface ends the scenario
        const v = A.matchVersion(curS(), o, st.sv);
        if (v == null) leaveScen(); else { st.sv = v; o.sn = st.scn; if (v >= 0) o.sv = curS().variants[v].key; if (curS().fresh && st.sd !== 7) o.sd = st.sd; }
      }
      scBar.paint(); optBox.querySelectorAll('.op-sw').forEach(e => e.style.setProperty('--c', dotOf(e.dataset.k)));
      api.save(o);
    }
    const at = (k, t) => { const p = paths[k]; return p ? p[Math.min(t, p.length - 1)] : null; };
    const gap = f => Math.max(1e-12, f - fmin);
    const axes = () => (S.key === 'linreg' ? ['w', 'b'] : ['x', 'y']);
    function boardHTML() {
      const rows = A.rank(paths, fmin, st.t, { by: 'loss' }).rows.map(r => {
        const cur = at(r.k, st.t), dmin = Math.min(...S.minima.map(m => Math.hypot(cur.x[0] - m[0], cur.x[1] - m[1])));
        return { k: r.k, f: waits() ? NaN : r.f, dmin: waits() ? NaN : dmin, status: waits() ? NOTYET : r.div ? 'diverged' : r.hit >= 0 ? `within 10⁻³ at step ${r.hit}` : 'still going' };
      });
      // one line per optimizer, so seven fit without scrolling; a narrow board puts the distance under the loss
      return `<table><tr><th>Optimizer</th><th>Loss at step ${st.t}<span class="op-dm2">distance to min.</span></th><th class="op-dm">Distance to min.</th><th>Status</th></tr>${rows.map(r => `<tr><td><i style="--c:var(--p-${colOf(r.k)})"></i>${A.OPT[r.k].short}</td><td>${F(r.f, 4)}<span class="op-dm2">${F(r.dmin, 3)}</span></td><td class="op-dm">${F(r.dmin, 3)}</td><td style="font-family:var(--ui)">${r.status}</td></tr>`).join('')}</table>`;
    }

    /* ---------- the modes ---------- */
    function setMode(v) {
      stopStory(); run.stop(); if (st.mx === 'classic') home = st.t;
      if (v === 'guess' && st.scn) { fresh(); leaveScen(); ['gd', 'momentum', 'rmsprop', 'adam'].forEach(k => st.on.add(k)); st.mx = v; optControls(); rebuild(); }   // a race needs several optimizers
      st.mx = v; st.rev = -1; st.guess = null; panelSig = '';
      if (v === 'classic') st.t = Math.min(home, st.N);   // back to the reader's own run, or to the start
      modeBar.set(v); grow.stick(v === 'classic');
      if (focus() && (st.t < 1 || st.t >= st.N)) st.t = Math.min(st.N, 8);   // at the end every number is near zero
      scrub.set(st.t, true);
      layoutMode(); insp.hover(null); insp.pin(null);
      save(); draw(); insp.refresh();
    }
    function layoutMode() {
      const mix = st.mx !== 'classic';
      buildStrip();
      L.stage.classList.toggle('op-mix', mix); L.stage.classList.toggle('op-sch', schOn());
      L.stage.classList.toggle('op-wide', mix && L.stage.clientWidth > 1100);   // a wide stage puts the panel beside the map
      run.el.style.display = st.mx === 'story' ? 'none' : '';                    // Step by step has its own Play
      gR.style.visibility = hidden() ? 'hidden' : '';                            // no scrubbing before the guess; keeps its space
    }
    // the optimizer looked inside: kept while it is switched on
    function syncIO() {
      const was = st.io;
      if (!st.io || !st.on.has(st.io)) st.io = PREF.find(k => st.on.has(k)) || null;
      if (was !== st.io && insp) insp.pin(null);
    }
    const curK = () => { const p = st.io && paths[st.io]; return p && p.length > 1 ? M.clamp(st.t, 1, p.length - 1) : 0; };
    function anat() {
      const k = curK(); if (!k) return null;
      if (anMemo && anMemo.gen === gen && anMemo.io === st.io && anMemo.k === k) return anMemo.a;
      const a = A.anatomy(st.io, paths[st.io], k); anMemo = { gen, io: st.io, k, a }; return a;
    }
    // the last step drawn on the map: in Step by step, update k shows up only when its last box is lit
    const shownT = () => { if (st.mx !== 'story' || !st.io) return st.t; const k = curK(); return k && st.rev < SEQ[st.io].length - 1 ? k - 1 : Math.max(st.t, k); };
    function stopStory() { clearInterval(storyT); storyT = 0; }
    function pickIO(k) { if (!st.on.has(k)) return; st.io = k; stopStory(); st.rev = -1; insp.pin(null); save(); draw(); insp.refresh(); }
    function stepK(d) {
      const p = st.io && paths[st.io]; if (!p || p.length < 2) return;
      stopStory(); run.stop(); st.rev = -1; st.t = M.clamp(curK() + d, 1, p.length - 1); scrub.set(st.t, true); draw(); insp.refresh();
    }
    function story(act) {
      const p = st.io && paths[st.io]; if (!p || p.length < 2) return;
      const s = SEQ[st.io], last = s.length - 1, n = p.length - 1;
      const show = () => { scrub.set(st.t, true); if (st.rev >= 0) insp.pin({ kind: 'box', id: s[st.rev] }); else insp.pin(null); draw(); insp.refresh(); };
      const fwd = () => { if (st.rev < last) { st.rev++; return true; } if (curK() < n) { st.t = curK() + 1; st.rev = 0; return true; } return false; };
      if (act === 'play') {
        if (storyT) { stopStory(); draw(); return; }
        if (curK() >= n && st.rev >= last) st.rev = -1;   // Replay the last update
        if (PG.reduced()) { st.rev = last; show(); return; }
        storyT = setInterval(() => { if (!map.visible()) { stopStory(); return; } if (!fwd() || (curK() >= n && st.rev >= last)) stopStory(); show(); }, 900);
        fwd(); show(); return;
      }
      stopStory();
      if (act === 'reset') st.rev = -1;
      if (act === 'fwd') fwd();
      if (act === 'back') { if (st.rev > -1) st.rev--; else if (curK() > 1) { st.t = curK() - 1; st.rev = last; } }
      show();
    }
    function boxClick(id) {
      if (!focus() || !anat()) return;
      if (st.mx === 'story') { stopStory(); const i = SEQ[st.io].indexOf(id); if (i >= 0) { st.rev = i; insp.pin({ kind: 'box', id }); draw(); insp.refresh(); return; } }
      insp.toggle({ kind: 'box', id }); draw();
    }
    function makeGuess(k) {
      if (st.guess != null || !paths[k]) return;
      const R = A.rank(paths, fmin, st.N, { by: 'race' });
      st.guess = k; st.score[1]++; if (R.winners.includes(k)) st.score[0]++;
      layoutMode(); insp.pin(null);
      st.t = 0; scrub.set(0, true); draw(); insp.refresh();
      run.play();   // watch the race (reduced motion: jump to the end)
    }
    // the rail's Play redraws the panel every frame: stop it on press, so the click lands on the box that was pressed
    panel.addEventListener('pointerdown', () => { if (run.playing()) run.stop(); });
    panel.addEventListener('click', e => {
      const b = e.target.closest('[data-act],[data-io],[data-guess]'); if (!b || !panel.contains(b)) return;
      if (b.dataset.guess) { makeGuess(b.dataset.guess); return; }
      if (b.dataset.io) { pickIO(b.dataset.io); return; }
      const act = b.dataset.act;
      if (act === 'kprev' || act === 'knext') stepK(act === 'knext' ? 1 : -1); else story(act);
    });

    /* ---------- the panel ---------- */
    const BX = [2, 110, 218, 326, 434, 542], BW = 96, BH = 54, YT = 44, YM = 86, YB = 128, DH = 240;
    function lines(id, a, nm) {
      const two = v => [`${nm[0]}  ${F(v[0], 3)}`, `${nm[1]}  ${F(v[1], 3)}`];
      if (id === 'th0') return two(a.th0);
      if (id === 'th1') return two(a.th1);
      if (id === 'g') return two(a.g);
      if (id === 'step') return two(a.d);
      if (id === 'u1') return two(a.key === 'adam' ? a.m : a.v);
      if (id === 'u2') return two(a.u);
      if (id === 'r1') return a.key === 'newton' ? [`λ₁  ${F(a.eig[0], 3)}`, `λ₂  ${F(a.eig[1], 3)}`] : two(a.key === 'adam' ? a.v : a.s);
      if (id === 'r2') return a.key === 'newton' ? [`λ  ${F(a.lam, 3)}`, `min eig. ${F(a.minEig, 3)}`] : a.key === 'adam' || a.key === 'adagrad' || a.key === 'rmsprop' ? two(a.r) : [`η  ${+a.lr.toPrecision(3)}`, 'both x and y'];
      return ['', ''];
    }
    // the update as two lanes, direction u on top and rate r below, that meet at the step: same layout for every optimizer
    function diagramSVG(a, o) {
      const D = PG.dg({}), key = a.key, has = new Set(SEQ[key]), nm = axes();
      const cls = id => (o.sel === id ? ' on' : '') + (o.cur === id ? ' cur' : '') + (o.dim && o.dim.has(id) ? ' dim' : '');
      const node = (id, x, y, c) => { const [l1, l2] = lines(id, a, nm), cx = x + BW / 2; return `<g class="pg-n pg-c-${c}${cls(id)}" data-id="${id}"><rect x="${x}" y="${y}" width="${BW}" height="${BH}" rx="6"/><text x="${cx}" y="${y + 17}" text-anchor="middle">${esc(TITLE[id](key))}</text><text class="s" x="${cx}" y="${y + 33}" text-anchor="middle">${esc(l1)}</text><text class="s" x="${cx}" y="${y + 47}" text-anchor="middle">${esc(l2)}</text></g>`; };
      const R = i => BX[i] + BW, Lx = i => BX[i], yt = YT + BH / 2, ym = YM + BH / 2, yb = YB + BH / 2;
      let h = D.lab(BX[0] + BW / 2, 16, 'before', 'h') + D.lab(BX[1] + BW / 2, 16, 'gradient', 'h') + D.lab((BX[2] + BX[3] + BW) / 2, 16, 'direction and rate', 'h') + D.lab(BX[4] + BW / 2, 16, 'step', 'h') + D.lab(BX[5] + BW / 2, 16, 'after', 'h');
      h += D.lab(BX[2], YT - 6, 'direction u', 's', 'start') + D.lab(BX[2], YB + BH + 14, key === 'newton' ? 'curvature' : 'rate r', 's', 'start');
      h += D.edge(R(0), ym, Lx(1), ym);
      if (has.has('u1')) h += D.edge(R(1), ym, Lx(2), yt) + (has.has('u2') ? D.edge(R(2), yt, Lx(3), yt) + D.edge(R(3), yt, Lx(4), ym) : D.edge(R(2), yt, Lx(4), ym));
      else if (has.has('u2')) h += D.edge(R(1), ym, Lx(3), yt) + D.edge(R(3), yt, Lx(4), ym);   // Newton: g goes into the solve
      else h += D.edge(R(1), ym, Lx(4), ym);                                                      // the direction is g itself
      if (has.has('r1')) h += D.edge(R(1), ym, Lx(2), yb) + D.edge(R(2), yb, Lx(3), yb);
      if (key === 'newton') h += `<path class="pg-e" d="M${BX[3] + BW / 2} ${YB} V${YT + BH}"/>`;   // H + λI goes into the solve
      else h += D.edge(R(3), yb, Lx(4), ym);
      h += D.edge(R(4), ym, Lx(5), ym);
      const xa = BX[0] + BW / 2, xb = BX[5] + BW / 2, yl = 214;
      h += `<path class="pg-e" d="M${xa} ${YM + BH} V${yl - 8} Q${xa} ${yl} ${xa + 8} ${yl} H${xb - 8} Q${xb} ${yl} ${xb} ${yl - 8} V${YM + BH}"/>` + D.lab(320, yl + 16, 'θ after = θ before + Δθ', 's');
      const col = colOf(key);
      h += node('th0', BX[0], YM, 'slate') + node('g', BX[1], YM, 'teal');
      if (has.has('u1')) h += node('u1', BX[2], YT, 'purple');
      if (has.has('u2')) h += node('u2', BX[3], YT, 'purple');
      if (has.has('r1')) h += node('r1', BX[2], YB, 'orange');
      if (has.has('r2')) h += node('r2', BX[3], YB, 'orange');
      h += node('step', BX[4], YM, col) + node('th1', BX[5], YM, 'slate');
      return D.svg(DH, h, `Block diagram of update ${a.k} of ${A.OPT[key].name}`);
    }
    // the parts of the step (or of the scale s): the five most recent gradients, the older ones together, the total
    // (grouped by A.partRows, tested); here only the labels
    function wrows(a) {
      return a.rows.map(r => Object.assign({}, r, {
        total: r.kind === 'total',
        label: r.kind === 'eigen' ? `curvature dir. ${r.j0 + 1}` : r.kind === 'term' ? `step ${r.j0}${r.j0 === a.k ? ' (now)' : ''}` : r.kind === 'older' ? (r.n === 1 ? `step ${r.j0}` : `steps ${r.j1}–${r.j0}`) : r.kind === 'total' ? (a.parts.kind === 'scale' ? 'total = s' : 'total = Δθ') : ''
      }));
    }
    const WH = 24 + 7 * 22 + 4;
    function waterfallSVG(a, o) {
      const D = PG.dg({}), rows = wrows(a), nm = axes(), kind = a.parts.kind, pos = kind === 'scale', col = colOf(a.key);
      const pan = [{ x0: 118, w: 170, vx: 352 }, { x0: 362, w: 170, vx: 636 }];
      let h = D.lab(108, 14, kind === 'eigen' ? 'part' : 'gradient from', 'h', 'end');
      pan.forEach((pn, i) => {
        let cum = 0, mx = 1e-300;
        rows.forEach(r => { if (!r.c || r.total) return; mx = Math.max(mx, Math.abs(cum), Math.abs(cum + r.c[i])); cum += r.c[i]; });
        mx = Math.max(mx, Math.abs(rows[6].c[i]));
        pn.z = pos ? pn.x0 : pn.x0 + pn.w / 2; pn.s = (pos ? pn.w : pn.w / 2) / mx;
        h += D.lab(pn.x0 + pn.w / 2 + 32, 14, `${pos ? 's' : 'Δθ'} along ${nm[i]}`, 'h') + `<path class="pg-e" d="M${pn.z} 22 V${WH - 2}"/>`;
      });
      const cum = [0, 0];
      rows.forEach((r, ri) => {
        const y = 24 + ri * 22;
        if (!r.c) {   // empty rows keep the height the same for every optimizer and every step
          if (kind === 'single' && ri === 2) h += D.lab(320, y + 13, 'Gradient descent has no memory: only this step\'s gradient counts.', 's');
          if (kind === 'eigen' && ri === 3) h += D.lab(320, y + 13, 'No memory either: the parts are the two curvature directions of H.', 's');
          return;
        }
        let g = `<g data-id="${r.id}" class="op-wrow"><rect x="0" y="${y}" width="640" height="20" fill="transparent"/>` + D.lab(108, y + 14, esc(r.label), r.total ? '' : 's', 'end');
        pan.forEach((pn, i) => {
          const a0 = r.total ? 0 : cum[i], a1 = r.total ? r.c[i] : cum[i] + r.c[i];
          const x0 = pn.z + pn.s * Math.min(a0, a1), w = Math.max(1.5, pn.s * Math.abs(a1 - a0));
          g += `<g class="pg-n pg-c-${r.total ? 'slate' : col}${o.sel === r.id ? ' on' : ''}"><rect x="${x0.toFixed(1)}" y="${y + 2}" width="${w.toFixed(1)}" height="16" rx="3"/></g>` + D.lab(pn.vx, y + 14, esc(F(r.c[i], 3)), 's', 'end');
        });
        h += g + '</g>';
        if (!r.total) { cum[0] += r.c[0]; cum[1] += r.c[1]; }
      });
      return D.svg(WH, h, 'The parts of the step and their total');
    }
    const wfTitle = a => ({ memory: 'Where the step comes from · <b>the parts add up to Δθ</b>', scale: 'Where the rate comes from · <b>s adds up the squared gradients</b>', single: 'Where the step comes from · <b>this gradient only</b>', eigen: 'The Newton step · <b>split along the curvature directions of H</b>' }[a.parts.kind]);
    function guessHTML() {
      if (st.on.size < 2) return '<p class="op-empty">Switch on at least two optimizers to race.</p>';
      const R = A.rank(paths, fmin, st.N, { by: 'race' }), W = R.winners, C = PG.col(), sh = k => A.OPT[k].short;
      const answer = mask => {
        const names = W.map(sh).join(' and '), top = R.rows[0], ok = W.includes(st.guess);
        const what = !W.length ? 'Nobody wins: every optimizer diverged.' : top.hit >= 0 ? `${names} ${W.length > 1 ? 'tie' : 'wins'}: within 10⁻³ of the lowest loss at step ${top.hit}.` : `Nobody got within 10⁻³ in ${st.N} steps; ${names} ${W.length > 1 ? 'end' : 'ends'} lowest.`;
        const verdict = mask ? '&nbsp;' : `${ok ? 'Right! ' : `Not this time (you picked ${sh(st.guess)}). `}${what} Score ${st.score[0]} of ${st.score[1]}. Move the start or change the surface for a new race.`;
        return `<div class="pg-verdict" style="--c:var(--p-${mask ? 'slate' : ok ? 'green' : 'rose'})">${verdict}</div><table class="op-rank"><tr><th>#</th><th>Optimizer</th><th>Within 10⁻³</th><th>Loss at step ${st.N}</th></tr>${R.rows.map((r, i) => mask ? '<tr><td>–</td><td>–</td><td>–</td><td>–</td></tr>' : `<tr><td>${i + 1}</td><td><i style="--c:var(--p-${colOf(r.k)})"></i>${sh(r.k)}</td><td>${r.div ? 'diverged' : r.hit >= 0 ? `at step ${r.hit}` : 'never'}</td><td class="n">${F(r.f, 4)}</td></tr>`).join('')}</table>`;
      };
      if (st.guess == null) return `<div class="pg-gwrap op-gbox"><div class="pg-ghide" aria-hidden="true" inert>${answer(true)}</div>${PG.guessCard({ question: `Which optimizer wins the race over ${st.N} steps?`, options: [...st.on].map(k => [k, sh(k), colOf(k)]), score: st.score })}</div>`;
      return `<div class="op-gbox">${answer(false)}</div>`;
    }
    function renderPanel() {
      if (st.mx === 'classic') { if (panelSig) { panel.innerHTML = ''; panelSig = ''; } return; }
      const sel = insp.active(), sig = [st.mx, st.io, st.mx === 'guess' ? '' : st.t, st.rev, st.guess, st.score.join(), gen, st.N, sel && sel.kind === 'box' ? sel.id : '', storyT ? 1 : 0].join('|');
      if (sig === panelSig) return;
      panelSig = sig;
      let h = `<p class="op-hint">${MODES.find(m => m[0] === st.mx)[2]}</p>`;
      if (st.mx === 'guess') { panel.innerHTML = h + guessHTML(); return; }
      const a = anat();
      if (!a) { panel.innerHTML = h + `<p class="op-empty">${st.on.size ? 'This path has no updates.' : 'Switch on at least one optimizer.'}</p>`; return; }
      const n = paths[st.io].length - 1, s = SEQ[st.io], last = s.length - 1, o = { sel: sel && sel.kind === 'box' ? sel.id : null };
      h += `<div class="op-who" role="group" aria-label="Optimizer to look inside">${[...st.on].map(k => `<button type="button" class="btn" data-io="${k}" aria-pressed="${k === st.io}" style="--c:var(--p-${colOf(k)})"><i></i>${A.OPT[k].short}</button>`).join('')}</div>`;
      if (st.mx === 'story') {
        o.dim = new Set(s.slice(st.rev + 1)); o.cur = st.rev >= 0 ? s[st.rev] : null;
        h += `<div class="op-bar"><button type="button" class="btn primary" data-act="play">${storyT ? 'Pause' : 'Replay'}</button><button type="button" class="btn" data-act="back">‹ Step</button><button type="button" class="btn" data-act="fwd">Step ›</button><button type="button" class="btn" data-act="reset">Reset</button><span>update ${a.k} of ${n} · box ${st.rev + 1} of ${s.length}</span></div>`;
      } else h += `<div class="op-bar"><button type="button" class="btn" data-act="kprev">‹ Previous update</button><button type="button" class="btn" data-act="knext">Next update ›</button><span>update ${a.k} of ${n}</span></div>`;
      h += `<p class="pg-dh">Block diagram · <b>${esc(A.OPT[st.io].name)}</b> · update ${a.k}</p>` + diagramSVG(a, o);
      const wdim = st.mx === 'story' && st.rev < s.indexOf('step');
      h += `<p class="pg-dh">${wfTitle(a)}</p><div class="op-wf${wdim ? ' op-dim' : ''}">${waterfallSVG(a, o)}</div>`;
      panel.innerHTML = h;
    }

    /* ---------- drawing: the contour map ---------- */
    const ramp = (t, C) => t < 0.5 ? PG.mix(PG.mix(C.surface, C.teal, 0.62), PG.mix(C.surface, C.gold, 0.55), t * 2) : PG.mix(PG.mix(C.surface, C.gold, 0.55), PG.mix(C.surface, C.rose, 0.62), (t - 0.5) * 2);
    // values on a grid over the box: log(f − f_min + c) scaled to [0, 1]
    function fieldGrid(W, H) {
      if (field && field.W === W && field.H === H && field.S === S) return field;
      const b = S.box, G = [], c = (S.key === 'linreg' ? 0.05 : S.key === 'bowl' ? 0.01 : 0.1);
      let lo = Infinity, hi = -Infinity;
      for (let j = 0; j < H; j++) { const row = []; for (let i = 0; i < W; i++) { const x = b.x0 + (b.x1 - b.x0) * i / (W - 1), y = b.y1 - (b.y1 - b.y0) * j / (H - 1); const v = Math.log(Math.max(0, S.f(x, y) - fmin) + c); row.push(v); if (v < lo) lo = v; if (v > hi) hi = v; } G.push(row); }
      field = { W, H, G, lo, hi, S, img: null };
      return field;
    }
    function draw() {
      if (st.mx === 'classic' && st.t >= st.N) seen = true;
      if (!map.visible()) return;
      const C = PG.col();
      // the legend under the map: the paths and the minimum
      PG.key(map).set((hidden() ? [] : [...st.on].map(k => ({ s: 0, r: 5, fill: C[colOf(k)], stroke: C.surface, lw: 1.6, t: A.OPT[k].name })))
        .concat(S.minima.length ? [{ s: st.view === '3d' ? 0 : 'star', fill: C.gold, stroke: C.ink, lw: 1.2, t: S.minima.length > 1 ? 'lowest points' : 'lowest point' }] : []));
      if (st.view === '3d') draw3d(C); else draw2d(C);
      drawChart(C); drawRate(C);
      board.innerHTML = st.mx === 'classic' && !st.scn ? boardHTML() : '';
      if (st.scn) { const V = versions(); scBar.results(i => (waits() ? NOTYET : A.scnResult(curS(), V[i], st.t))); if (strip && strip.key === st.scn) V.forEach((R, i) => drawMini(strip.cv[i], R, i, C)); }
      renderPanel();
    }
    // the paths in drawing order: in Inside and Step by step the one looked inside goes on top, the others faded
    const order = () => (focus() ? [...st.on].sort((a, b) => (a === st.io) - (b === st.io)) : [...st.on]);
    const fade = k => (focus() && k !== st.io ? 0.35 : 1);
    function mapView(f) { return PG.view(S.box, f.w, f.h, { pad: 8, equal: true }); }
    function draw2d(C) {
      const f = map.fit(), ctx = f.ctx, v = mapView(f);
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      const W = 160, H = Math.round(160 * (S.box.y1 - S.box.y0) / (S.box.x1 - S.box.x0)) || 120, g = fieldGrid(W, H);
      if (!g.img || g.dark !== C.dark) {
        const off = document.createElement('canvas'); off.width = W; off.height = H;
        const oc = off.getContext('2d'), img = oc.createImageData(W, H), d = img.data;
        for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { const c = PG.rgb(ramp((g.G[j][i] - g.lo) / (g.hi - g.lo || 1), C)), k = 4 * (j * W + i); d[k] = c[0]; d[k + 1] = c[1]; d[k + 2] = c[2]; d[k + 3] = 255; }
        oc.putImageData(img, 0, 0); g.img = off; g.dark = C.dark;
      }
      ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(g.img, v.X(S.box.x0), v.Y(S.box.y1), v.X(S.box.x1) - v.X(S.box.x0), v.Y(S.box.y0) - v.Y(S.box.y1)); ctx.restore();
      // contour lines at evenly spaced log levels
      ctx.strokeStyle = PG.rgba(C.ink, 0.22); ctx.lineWidth = 1;
      const sx = (v.X(S.box.x1) - v.X(S.box.x0)) / (W - 1), sy = (v.Y(S.box.y0) - v.Y(S.box.y1)) / (H - 1), x0 = v.X(S.box.x0), y0 = v.Y(S.box.y1), lp = (u, w) => u / (u - w);
      ctx.beginPath();
      for (let L2 = 1; L2 < 16; L2++) {
        const lev = g.lo + (g.hi - g.lo) * L2 / 16;
        for (let j = 0; j < H - 1; j++) for (let i = 0; i < W - 1; i++) {
          const a = g.G[j][i] - lev, b = g.G[j][i + 1] - lev, c = g.G[j + 1][i + 1] - lev, d = g.G[j + 1][i] - lev, pts = [];
          if ((a > 0) !== (b > 0)) pts.push([i + lp(a, b), j]); if ((b > 0) !== (c > 0)) pts.push([i + 1, j + lp(b, c)]);
          if ((d > 0) !== (c > 0)) pts.push([i + lp(d, c), j + 1]); if ((a > 0) !== (d > 0)) pts.push([i, j + lp(a, d)]);
          for (let q = 0; q + 1 < pts.length; q += 2) { ctx.moveTo(x0 + pts[q][0] * sx, y0 + pts[q][1] * sy); ctx.lineTo(x0 + pts[q + 1][0] * sx, y0 + pts[q + 1][1] * sy); }
        }
      }
      ctx.stroke();
      // minima
      S.minima.forEach(m => { const px = v.X(m[0]), py = v.Y(m[1]); ctx.beginPath(); for (let i = 0; i < 10; i++) { const r = i % 2 ? 4 : 9, a = -Math.PI / 2 + i * Math.PI / 5; ctx.lineTo(px + r * Math.cos(a), py + r * Math.sin(a)); } ctx.closePath(); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.stroke(); });
      // the other versions of the scenario on the same surface, thin and with their own line pattern
      if (scnOn()) versions().forEach((R, i) => {
        if (i === st.sv || R.S.key !== S.key || (S.key === 'bowl' && (R.q.kappa !== st.kappa || R.q.theta !== st.theta))) return;
        const b = S.box, n = Math.min(st.t, R.path.length - 1); ctx.save(); ctx.beginPath(); ctx.rect(v.X(b.x0), v.Y(b.y1), v.X(b.x1) - v.X(b.x0), v.Y(b.y0) - v.Y(b.y1)); ctx.clip(); ctx.beginPath();
        for (let j = 0; j <= n; j++) { const [x, y] = R.path[j].x; j ? ctx.lineTo(v.X(x), v.Y(y)) : ctx.moveTo(v.X(x), v.Y(y)); if (x < b.x0 || x > b.x1 || y < b.y0 || y > b.y1) break; }   // a run that flies off is followed to the edge
        ctx.setLineDash(DASH[i]); ctx.strokeStyle = PG.rgba(C.surface, 0.7); ctx.lineWidth = 3.4; ctx.stroke(); ctx.strokeStyle = PG.rgba(C[PG.SCN_COL[i]], 0.85); ctx.lineWidth = 1.7; ctx.stroke(); ctx.restore();
      });
      // paths (none before the guess)
      const sel = insp.active(), tS = shownT();
      if (!hidden()) order().forEach(k => {
        const p = paths[k], col = C[colOf(k)], n = Math.min(tS, p.length - 1), clipX = x => M.clamp(x, -1e4, 1e4);
        ctx.globalAlpha = fade(k);
        ctx.beginPath(); for (let i = 0; i <= n; i++) { const px = clipX(v.X(p[i].x[0])), py = clipX(v.Y(p[i].x[1])); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
        ctx.strokeStyle = PG.rgba(C.surface, 0.8); ctx.lineWidth = 4.5; ctx.stroke(); ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.stroke();
        if (n < 160) for (let i = 1; i <= n; i++) { ctx.beginPath(); ctx.arc(v.X(p[i].x[0]), v.Y(p[i].x[1]), 2.2, 0, 7); ctx.fillStyle = col; ctx.fill(); }
        const cur = p[n]; ctx.beginPath(); ctx.arc(v.X(cur.x[0]), v.Y(cur.x[1]), 6, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 2; ctx.stroke();
        ctx.globalAlpha = 1;
      });
      // start marker
      const s0 = st.start, spx = v.X(s0[0]), spy = v.Y(s0[1]);
      ctx.beginPath(); ctx.arc(spx, spy, 8, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.stroke();
      ctx.beginPath(); ctx.arc(spx, spy, 3, 0, 7); ctx.fillStyle = C.ink; ctx.fill();
      PG.text(ctx, 'start', spx + 11, spy - 9, { C, size: 11.5, bold: true, halo: true });
      // the selected step: actual step vs the plain gradient step
      if (!focus() && !hidden() && sel && sel.kind === 'step' && sel.k <= upTo() && paths[sel.opt] && paths[sel.opt][sel.k]) {
        const q = paths[sel.opt][sel.k], prev = paths[sel.opt][sel.k - 1], col = C[colOf(sel.opt)];
        const a = prev.x, lr = q.info.lr, gs = [a[0] - lr * q.info.g[0], a[1] - lr * q.info.g[1]];
        ctx.setLineDash([5, 4]); PG.arrow(ctx, v.X(a[0]), v.Y(a[1]), v.X(gs[0]), v.Y(gs[1]), { color: C.ink, lw: 1.8, head: 8 }); ctx.setLineDash([]);
        PG.arrow(ctx, v.X(a[0]), v.Y(a[1]), v.X(q.x[0]), v.Y(q.x[1]), { color: col, lw: 3.2, head: 10 });
        ctx.beginPath(); ctx.arc(v.X(a[0]), v.Y(a[1]), 9, 0, 7); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke();
      }
      // Inside and Step by step: the update being looked at, drawn as far as the boxes lit so far
      if (focus()) { const a = anat(); if (a) drawUpdate(ctx, v, C, a); }
      if (sel && sel.kind === 'pt') {
        const x = sel.x, g = S.g(x[0], x[1]), gl = Math.hypot(g[0], g[1]) || 1, len = 0.09 * Math.min(S.box.x1 - S.box.x0, S.box.y1 - S.box.y0);
        PG.arrow(ctx, v.X(x[0]), v.Y(x[1]), v.X(x[0] - len * g[0] / gl), v.Y(x[1] - len * g[1] / gl), { color: C.ink, lw: 2.2, head: 8 });
        ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 4, 0, 7); ctx.fillStyle = C.ink; ctx.fill();
      }
      // numbers along the edges, the names of the axes, and which color means a low or a high loss
      const axl = axes(), b = S.box, stp = (b.x1 - b.x0) / (f.w < 420 ? 4 : 6), nice = [0.5, 1, 2, 5].find(q => q >= stp * 0.8) || 5, L0 = v.X(b.x0), R0 = v.X(b.x1), B0 = v.Y(b.y0), T0 = v.Y(b.y1), num = q => String(+q.toFixed(1)).replace('-', '−'), tk = { C, size: 11, halo: true, color: C.ink2, bold: true };
      const near = (x, y) => Math.hypot(v.X(st.start[0]) - x, v.Y(st.start[1]) - y) < 22;   // no number under the start point
      ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.2;
      for (let q = Math.ceil(b.x0 / nice) * nice; q <= b.x1 + 1e-9; q += nice) { const x = v.X(q); if (x < L0 + 26 || x > R0 - 34 || near(x, B0 - 13)) continue; ctx.beginPath(); ctx.moveTo(x, B0); ctx.lineTo(x, B0 - 5); ctx.stroke(); PG.text(ctx, num(q), x, B0 - 13, Object.assign({}, tk, { align: 'center' })); }
      for (let q = Math.ceil(b.y0 / nice) * nice; q <= b.y1 + 1e-9; q += nice) { const y = v.Y(q); if (y < T0 + 30 || y > B0 - 26 || near(L0 + 13, y)) continue; ctx.beginPath(); ctx.moveTo(L0, y); ctx.lineTo(L0 + 5, y); ctx.stroke(); PG.text(ctx, num(q), L0 + 9, y, tk); }
      PG.text(ctx, axl[0] + ' →', R0 - 8, B0 - 13, Object.assign({}, tk, { align: 'right', color: C.ink })); PG.text(ctx, '↑ ' + axl[1], L0 + 7, T0 + 13, Object.assign({}, tk, { color: C.ink }));
      const kw = f.w < 420 ? 40 : 64, kx = R0 - kw - 40, ky = T0 + 8; ctx.fillStyle = PG.rgba(C.surface, 0.86); ctx.fillRect(kx - 66, ky - 3, kw + 101, 18); for (let i = 0; i < kw; i++) { ctx.fillStyle = ramp(i / kw, C); ctx.fillRect(kx + i, ky + 1, 1.3, 10); }
      PG.text(ctx, 'loss: low', kx - 5, ky + 6, { C, size: 11, align: 'right', color: C.ink2, bold: true }); PG.text(ctx, 'high', kx + kw + 5, ky + 6, { C, size: 11, color: C.ink2, bold: true });
      if (hidden()) PG.text(ctx, 'The race is hidden until you guess.', f.w / 2, B0 - 34, { C, size: 12, bold: true, align: 'center', halo: true });
      if (waits() && st.on.size) PG.waitTag(ctx, WAIT, f.w / 2, Math.abs(spy - B0 + 40) < 34 && Math.abs(spx - f.w / 2) < 150 ? T0 + 44 : B0 - 40, C);
    }
    function drawUpdate(ctx, v, C, a) {
      const s = SEQ[a.key], lit = id => st.mx === 'inside' || st.rev >= s.indexOf(id), col = C[colOf(a.key)];
      if (st.mx === 'story' && st.rev < 0) return;
      const P0 = [v.X(a.th0[0]), v.Y(a.th0[1])], P1 = [v.X(a.th1[0]), v.Y(a.th1[1])]; let gLow = false;   // the lower arrow end has its name below, the other one above
      ctx.beginPath(); ctx.arc(P0[0], P0[1], 9, 0, 7); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.stroke();
      if (lit('g')) {
        const gs = [v.X(a.th0[0] - a.lr * a.g[0]), v.Y(a.th0[1] - a.lr * a.g[1])];
        ctx.setLineDash([5, 4]); PG.arrow(ctx, P0[0], P0[1], gs[0], gs[1], { color: C.ink, lw: 1.8, head: 8 }); ctx.setLineDash([]);
        gLow = gs[1] > P1[1]; PG.text(ctx, '−ηg', gs[0] + 8, gs[1] + (gLow ? 12 : -8), { C, size: 11.5, bold: true, halo: true });
      }
      if (lit('step')) {
        PG.arrow(ctx, P0[0], P0[1], P1[0], P1[1], { color: col, lw: 3.2, head: 10 });
        PG.text(ctx, 'Δθ', P1[0] + 9, P1[1] + (gLow ? -10 : 12), { C, size: 11.5, bold: true, halo: true, color: col });
      }
      if (lit('th1')) { ctx.beginPath(); ctx.arc(P1[0], P1[1], 6, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 2; ctx.stroke(); }
    }

    /* ---------- drawing: the small pictures of a scenario ---------- */
    const minis = {};   // the surface of each picture, drawn once per size and theme
    function miniLand(R, w, h, C) {
      const B = R.S.box, s0 = R.path[0].x, near = R.S.minima.slice().sort((p, q) => Math.hypot(p[0] - s0[0], p[1] - s0[1]) - Math.hypot(q[0] - s0[0], q[1] - s0[1]))[0], a = near && Math.abs(near[0] - s0[0]) < (B.x1 - B.x0) * 0.8 ? Math.min(near[0], s0[0]) : B.x0, z1 = near && a !== B.x0 ? Math.max(near[0], s0[0]) : B.x1;
      // a narrow picture shows only the part of the surface between the start and the nearest minimum, so it can be larger
      const bw = Math.min(B.x1 - B.x0, Math.max((B.y1 - B.y0) * w / h, (z1 - a) * 1.3)), bx = M.clamp((a + z1) / 2 - bw / 2, B.x0, B.x1 - bw), b = { x0: bx, x1: bx + bw, y0: B.y0, y1: B.y1 };
      const id = [R.S.key, R.q.kappa, R.q.theta, w, h, bx.toFixed(2), C.dark].join(); if (minis[id]) return minis[id];
      const v = PG.view(b, w, h, { equal: true }), c = R.S.key === 'linreg' ? 0.05 : R.S.key === 'bowl' ? 0.01 : 0.1, z = (x, y) => Math.log(Math.max(0, R.S.f(x, y) - R.low) + c); let lo = Infinity, hi = -Infinity;
      for (let i = 0; i <= 40; i++) for (let j = 0; j <= 40; j++) { const q = z(b.x0 + (b.x1 - b.x0) * i / 40, b.y0 + (b.y1 - b.y0) * j / 40); lo = Math.min(lo, q); hi = Math.max(hi, q); }
      const cv = document.createElement('canvas'), k = 2; cv.width = Math.round(w * k); cv.height = Math.round(h * k); const x = cv.getContext('2d'); x.scale(k, k); x.beginPath(); x.rect(v.X(b.x0), v.Y(b.y1), v.X(b.x1) - v.X(b.x0), v.Y(b.y0) - v.Y(b.y1)); x.clip();
      const t = (p, q) => (z(p, q) - lo) / (hi - lo), pal = Array.from({ length: 65 }, (_, i) => PG.rgb(ramp(i / 64, C))); PG.field(x, v, (p, q) => pal[Math.round(64 * M.clamp(t(p, q), 0, 1))], { res: 2 });
      x.strokeStyle = PG.rgba(C.ink, 0.2); x.lineWidth = 0.8; for (let i = 1; i < 7; i++) PG.contour(x, v, t, i / 7, { step: 3 });
      return (minis[id] = { cv, v });
    }
    function drawMini(c, R, i, C) {
      c.wrap.classList.toggle('on', i === st.sv); if (!c.visible()) return;
      const f = c.fit(), ctx = f.ctx, wide = f.w > 1.5 * f.h, res = waits() ? NOTYET : A.scnResult(curS(), R, st.t), v0 = curS().variants[i], b = R.S.box, ar = (b.x1 - b.x0) / (b.y1 - b.y0), size = 11.5, T1 = (q, x, y, o) => PG.text(ctx, q, x, y, Object.assign({ C, size, bold: true }, o));
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h); ctx.font = `700 ${size}px ${C.font}`;
      const wrap = (q, w) => { if (ctx.measureText(q).width <= w) return [q]; const a = q.split(' '); let k = a.length - 1; while (k > 1 && ctx.measureText(a.slice(0, k).join(' ')).width > w) k--; return [a.slice(0, k).join(' '), a.slice(k).join(' ')]; };
      const name = wide ? [v0.name] : wrap(v0.name, f.w - 12), top = wide ? 22 : 38, bot = wide ? 6 : 36, pw = Math.floor(wide ? Math.min(f.w * 0.62, (f.h - top - bot) * ar) : f.w - 10), ph = Math.floor(wide ? f.h - top - bot : Math.min(f.h - top - bot, pw * 1.25)), y0 = wide ? top : top + (f.h - top - bot - ph) / 2, x0 = wide ? 7 : (f.w - pw) / 2;
      name.forEach((q, j) => T1(q, 7, 12 + 14 * j));
      if (pw < 20 || ph < 14) return;
      const g = miniLand(R, pw, ph, C), v = g.v, n = Math.min(st.t, R.path.length - 1); ctx.drawImage(g.cv, x0, y0, pw, ph);
      ctx.save(); ctx.beginPath(); ctx.rect(x0, y0, pw, ph); ctx.clip(); ctx.translate(x0, y0); ctx.lineJoin = 'round';
      const pt = q => [M.clamp(v.X(q.x[0]), -1e4, 1e4), M.clamp(v.Y(q.x[1]), -1e4, 1e4)], col = C[PG.SCN_COL[i]];
      R.S.minima.forEach(m => { ctx.beginPath(); ctx.arc(v.X(m[0]), v.Y(m[1]), 3.4, 0, 7); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1; ctx.stroke(); });
      ctx.beginPath(); for (let j = 0; j <= n; j++) ctx[j ? 'lineTo' : 'moveTo'](...pt(R.path[j])); ctx.strokeStyle = PG.rgba(C.surface, 0.85); ctx.lineWidth = 3.8; ctx.stroke(); ctx.strokeStyle = col; ctx.lineWidth = 1.9; ctx.stroke();
      [[pt(R.path[0]), C.surface, C.ink, 3.4], [pt(R.path[n]), col, C.surface, 4]].forEach(([q, a, e, z]) => { ctx.beginPath(); ctx.arc(q[0], q[1], z, 0, 7); ctx.fillStyle = a; ctx.fill(); ctx.strokeStyle = e; ctx.lineWidth = 1.4; ctx.stroke(); });
      ctx.restore();
      if (wide) wrap(res, f.w - pw - 20).forEach((q, j) => T1(q, x0 + pw + 8, y0 + ph / 2 - 7 + 15 * j, { color: C.ink2 })); else wrap(res, f.w - 12).forEach((q, j) => T1(q, 7, f.h - 25 + 14 * j, { color: C.ink2 }));
    }

    /* ---------- drawing: the 3-D surface ---------- */
    function proj3(f) {
      const s = Math.min(f.w, f.h) * 0.62, cx = f.w / 2, cy = f.h * 0.56, cy_ = Math.cos(st.yaw), sy_ = Math.sin(st.yaw), cp = Math.cos(st.pitch), sp = Math.sin(st.pitch);
      return (u, w, z) => { const x1 = u * cy_ - w * sy_, y1 = u * sy_ + w * cy_; return { X: cx + s * x1, Y: cy - s * (z * sp * 0.75 - y1 * cp), depth: y1 * sp + z * cp }; };
    }
    const toUW = (x, y) => [(x - S.box.x0) / (S.box.x1 - S.box.x0) - 0.5, (y - S.box.y0) / (S.box.y1 - S.box.y0) - 0.5];
    // 3-D height: log(f − f_min + c3) with a larger offset than the map's, so thin valleys stay smooth on a coarse mesh
    let zr = null;
    function zRange() { if (zr && zr.S === S) return zr; const c = (S.key === 'linreg' ? 0.05 : S.key === 'bowl' ? 0.01 : 0.1) * 10, b = S.box; let lo = Infinity, hi = -Infinity; for (let j = 0; j <= 80; j++) for (let i = 0; i <= 80; i++) { const v = Math.log(Math.max(0, S.f(b.x0 + (b.x1 - b.x0) * i / 80, b.y0 + (b.y1 - b.y0) * j / 80) - fmin) + c); lo = Math.min(lo, v); hi = Math.max(hi, v); } return (zr = { S, c, lo, hi }); }
    function zOf(x, y) { const r = zRange(), v = Math.log(Math.max(0, S.f(x, y) - fmin) + r.c); return 0.55 * M.clamp((v - r.lo) / (r.hi - r.lo || 1), 0, 1.05); }
    function draw3d(C) {
      const f = map.fit(), ctx = f.ctx, pr = proj3(f), g = null;
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      const n = 64, b = S.box, Z = [], Pt = [];
      for (let j = 0; j <= n; j++) { Z.push([]); Pt.push([]); for (let i = 0; i <= n; i++) { const x = b.x0 + (b.x1 - b.x0) * i / n, y = b.y0 + (b.y1 - b.y0) * j / n, z = zOf(x, y, g); Z[j].push(z); Pt[j].push(pr(i / n - 0.5, j / n - 0.5, z)); } }
      const quads = [];
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const a = Pt[j][i], bq = Pt[j][i + 1], c = Pt[j + 1][i + 1], d = Pt[j + 1][i]; quads.push({ a, b: bq, c, d, z: (Z[j][i] + Z[j][i + 1] + Z[j + 1][i + 1] + Z[j + 1][i]) / 4, depth: (a.depth + bq.depth + c.depth + d.depth) / 4, dzx: Z[j][i + 1] - Z[j][i], dzy: Z[j + 1][i] - Z[j][i] }); }
      quads.sort((p, q) => p.depth - q.depth);
      for (const q of quads) {
        const shade = M.clamp(0.82 + 9 * (q.dzx * Math.cos(st.yaw) + q.dzy * Math.sin(st.yaw)), 0.55, 1.15);
        const base = PG.rgb(ramp(M.clamp(q.z / 0.55, 0, 1), C)), col = `rgb(${base.map(v => Math.round(M.clamp(v * shade, 0, 255))).join(',')})`;
        ctx.beginPath(); ctx.moveTo(q.a.X, q.a.Y); ctx.lineTo(q.b.X, q.b.Y); ctx.lineTo(q.c.X, q.c.Y); ctx.lineTo(q.d.X, q.d.Y); ctx.closePath();
        ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = PG.rgba(C.ink, 0.08); ctx.lineWidth = 0.6; ctx.stroke();
      }
      const tS = shownT();
      if (!hidden()) order().forEach(k => {
        const p = paths[k], col = C[colOf(k)], m = Math.min(tS, p.length - 1);
        ctx.globalAlpha = fade(k);
        ctx.beginPath();
        for (let i = 0; i <= m; i++) { const [u, w] = toUW(p[i].x[0], p[i].x[1]); if (Math.abs(u) > 0.6 || Math.abs(w) > 0.6) break; const q = pr(u, w, zOf(p[i].x[0], p[i].x[1], g) + 0.012); i ? ctx.lineTo(q.X, q.Y) : ctx.moveTo(q.X, q.Y); }
        ctx.strokeStyle = PG.rgba(C.surface, 0.85); ctx.lineWidth = 4.5; ctx.stroke(); ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.stroke();
        const cur = p[m], [u, w] = toUW(cur.x[0], cur.x[1]);
        if (Math.abs(u) <= 0.6 && Math.abs(w) <= 0.6) { const q = pr(u, w, zOf(cur.x[0], cur.x[1], g) + 0.012); ctx.beginPath(); ctx.arc(q.X, q.Y, 5.5, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.6; ctx.stroke(); }
        ctx.globalAlpha = 1;
      });
      S.minima.forEach(mm => { const [u, w] = toUW(mm[0], mm[1]); const q = pr(u, w, zOf(mm[0], mm[1], g) + 0.01); ctx.beginPath(); ctx.arc(q.X, q.Y, 5, 0, 7); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.stroke(); });
      PG.text(ctx, hidden() ? 'The race is hidden until you guess. Drag to rotate.' : focus() ? 'Switch the view to the contour map to see the step drawn. Drag to rotate.' : 'Height: log of the loss above its minimum. Drag to rotate.', 10, f.h - 12, { C, size: 11, halo: true, color: C.ink2 });
      if (waits() && st.on.size) PG.waitTag(ctx, WAIT, f.w / 2, f.h - 40, C);
    }

    /* ---------- the learning rate, step by step ---------- */
    // a line for every version, or for the one optimizer that is on; several optimizers have different η, so then in % of each one's η
    function drawRate(C) {
      if (!schOn() || !rate.visible()) return;
      const f = rate.fit(), ctx = f.ctx, pad = { l: 46, r: 10, t: 30, b: 10 }, ks = order(), one = ks.length === 1, tx = { C, size: 11, color: C.ink2, bold: true };
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h); if (!ks.length) return;
      const lr0 = one ? st.lr[ks[0]] || S.lrs[ks[0]] : 100, me = { at: t => A.lrAt(st.sched, lr0, t, planN()), col: one ? C[colOf(ks[0])] : C.ink, dash: [], lw: 2.6, top: lr0 };
      const lines = (scnOn() && one ? versions().map((R, i) => ({ at: t => A.lrAt(R.sched, R.lr, t, R.plan), col: C[PG.SCN_COL[i]], dash: DASH[i], lw: 1.8, top: R.lr, i })).filter(q => q.i !== st.sv) : []).concat(me);
      const top = Math.max(...lines.map(q => q.top)), X = k => pad.l + (f.w - pad.l - pad.r) * k / st.N, Y = v => pad.t + (f.h - pad.t - pad.b) * (1 - v / top), num = v => (one ? String(+v.toPrecision(2)) : Math.round(v) + '%');
      ctx.strokeStyle = C.line; ctx.lineWidth = 1;
      [0, top].forEach(v => { ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(f.w - pad.r, Y(v)); ctx.stroke(); PG.text(ctx, num(v), pad.l - 5, Y(v), Object.assign({}, tx, { align: 'right' })); });
      lines.forEach(q => { ctx.beginPath(); for (let k = 1; k <= st.N; k++) { const y = Y(q.at(k - 1)); k > 1 ? ctx.lineTo(X(k), y) : ctx.moveTo(X(k), y); } ctx.setLineDash(q.dash); ctx.strokeStyle = q.col; ctx.lineWidth = q.lw; ctx.stroke(); ctx.setLineDash([]); });
      const k = Math.max(1, focus() ? curK() || st.t : st.t), v = me.at(k - 1);   // step k uses the rate after k − 1 updates
      ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(k), pad.t); ctx.lineTo(X(k), f.h - pad.b); ctx.stroke(); ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(X(k), Y(v), 4.5, 0, 7); ctx.fillStyle = me.col; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.5; ctx.stroke();
      const cap = rate.wrap.querySelector('.pg-cap');
      PG.text(ctx, [`step ${k}: ${num(v)}`, num(v)], f.w - pad.r, 13, Object.assign({}, tx, { align: 'right', color: C.ink, size: 12, max: f.w - pad.r - (cap ? cap.offsetLeft + cap.offsetWidth + 4 : 4) }));
    }

    /* ---------- the loss chart ---------- */
    let chartGeom = null;
    function drawChart(C) {
      if (!chart.visible()) return;
      const cap = chart.wrap.querySelector('.pg-cap'), f = chart.fit(), ctx = f.ctx, pad = { l: 46, r: 10, t: Math.max(30, cap ? cap.offsetTop + cap.offsetHeight + 8 : 0), b: 24 };   // below a caption of two lines
      ctx.fillStyle = C.surface; ctx.fillRect(0, 0, f.w, f.h);
      if (hidden()) { chartGeom = null; PG.text(ctx, 'The loss curves appear after your guess.', f.w / 2, f.h / 2, { C, size: 12, align: 'center', color: C.ink2 }); return; }
      // the curves: the optimizers that are switched on and, in a scenario, the other versions
      const other = scnOn() ? versions().map((R, i) => ({ p: R.path, gap: q => Math.max(1e-12, q.f - R.low), col: C[PG.SCN_COL[i]], dash: DASH[i], lw: 1.8, a: 0.9, i })).filter(q => q.i !== st.sv) : [];
      const curves = other.concat(order().map(k => ({ p: paths[k], gap: q => gap(q.f), col: C[colOf(k)], dash: [], lw: 2.4, a: fade(k) })));
      let lo = Infinity, hi = -Infinity, first = -Infinity;
      curves.forEach(c => { first = Math.max(first, Math.log10(c.gap(c.p[0]))); c.p.forEach(q => { if (isFinite(q.f)) { const v = Math.log10(c.gap(q)); lo = Math.min(lo, v); hi = Math.max(hi, v); } }); });
      if (!isFinite(lo)) return;
      hi = Math.min(hi, first + 2); lo = Math.max(lo, -6); if (hi - lo < 1) lo = hi - 1;   // a run that flies off, or one at 0.000001, does not squeeze the others
      const X = i => pad.l + (f.w - pad.l - pad.r) * i / st.N, Y = v => pad.t + (f.h - pad.t - pad.b) * (hi - v) / (hi - lo);
      chartGeom = { X, pad, w: f.w };
      ctx.strokeStyle = C.line; ctx.lineWidth = 1;
      const every = Math.max(1, Math.ceil((hi - lo) / Math.max(2, (f.h - pad.t - pad.b) / 22))), lab = e => (e >= -3 && e <= 3 ? String(+Math.pow(10, e).toFixed(3)) : '10' + String(e).replace(/[-0-9]/g, q => '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'['-0123456789'.indexOf(q)])), tx = { C, size: 11, color: C.ink2, bold: true };
      for (let e = Math.ceil(lo); e <= Math.floor(hi); e++) { if ((e + 3) % every) continue; ctx.beginPath(); ctx.moveTo(pad.l, Y(e)); ctx.lineTo(f.w - pad.r, Y(e)); ctx.stroke(); PG.text(ctx, lab(e), pad.l - 5, Y(e), Object.assign({}, tx, { align: 'right', size: e < -3 || e > 3 ? 13 : 11 })); }
      const every2 = [10, 20, 25, 50, 100, 200, 250, 500, 1000].find(q => st.N / q <= (f.w < 260 ? 2.5 : 4.5)) || st.N, last = Math.floor(st.N / every2) * every2;
      for (let n = 0; n <= st.N; n += every2) PG.text(ctx, String(n), X(n), f.h - 9, Object.assign({}, tx, { align: X(n) > f.w - 26 ? 'right' : 'center' }));
      PG.text(ctx, 'step', X(last - every2 / 2) - (last === st.N ? 7 : 0), f.h - 9, Object.assign({}, tx, { align: 'center' }));
      ctx.save(); ctx.beginPath(); ctx.rect(pad.l, pad.t - 1, f.w - pad.l - pad.r, f.h - pad.t - pad.b + 2); ctx.clip();
      const tU = upTo();   // during the first run the curves grow with it
      curves.forEach(c => { ctx.globalAlpha = c.a; ctx.beginPath(); c.p.forEach((q, i) => { if (i > tU || !isFinite(q.f)) return; const yv = Y(M.clamp(Math.log10(c.gap(q)), lo - 1, hi + 1)); i ? ctx.lineTo(X(i), yv) : ctx.moveTo(X(i), yv); }); ctx.setLineDash(c.dash); ctx.strokeStyle = c.col; ctx.lineWidth = c.lw; ctx.stroke(); ctx.setLineDash([]); });
      ctx.restore(); ctx.globalAlpha = 1;
      if (lo < -3 && hi > -3) { ctx.strokeStyle = C.green; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(pad.l, Y(-3)); ctx.lineTo(f.w - pad.r, Y(-3)); ctx.stroke(); ctx.setLineDash([]); PG.text(ctx, '“there”', f.w - pad.r - 3, Y(-3) - 8, { C, size: 11, bold: true, align: 'right', color: C.green, halo: true }); }
      if (waits()) {   // clear of the green line: above it, or below it when there is more room
        const a = pad.t, e = f.h - pad.b, g = lo < -3 && hi > -3 ? Y(-3) : e, ym = g - a >= e - g ? (a + g) / 2 : (g + e) / 2;
        PG.text(ctx, ['Press Play: the loss curves appear here', 'Press Play to see the curves', 'Press Play'], (pad.l + f.w - pad.r) / 2, ym, { C, size: 12, align: 'center', color: C.ink2, halo: true, max: f.w - pad.l - pad.r - 8 });
        return;
      }
      const tL = focus() ? (curK() || st.t) : st.t;
      ctx.strokeStyle = C.ink; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(tL), pad.t); ctx.lineTo(X(tL), f.h - pad.b); ctx.stroke(); ctx.setLineDash([]);
    }

    /* ---------- pointer ---------- */
    function nearestStep(px, py) {
      if (hidden()) return null;
      const f = map.fit(), v = mapView(f), tS = shownT(); let best = null, bd = 9;
      st.on.forEach(k => { const p = paths[k]; for (let i = 1; i <= Math.min(tS, p.length - 1); i++) { const d = Math.hypot(v.X(p[i].x[0]) - px, v.Y(p[i].x[1]) - py); if (d < bd) { bd = d; best = { kind: 'step', opt: k, k: i, id: k + ':' + i }; } } });
      return best;
    }
    PG.pointer(map.el, {
      down: p => {
        if (st.view === '3d') { rot = { x: p.x, y: p.y, yaw: st.yaw, pitch: st.pitch }; return true; }
        const v = mapView(map.fit());
        if (Math.hypot(v.X(st.start[0]) - p.x, v.Y(st.start[1]) - p.y) < 12) { dragStart = true; return true; }
        if (p.e.shiftKey) { st.start = [v.ix(p.x), v.iy(p.y)]; rebuild(); return false; }
        return false;
      },
      drag: p => {
        if (rot) { st.yaw = rot.yaw + (p.x - rot.x) * 0.01; st.pitch = M.clamp(rot.pitch - (p.y - rot.y) * 0.008, 0.15, 1.5); draw(); return; }
        if (dragStart) { const v = mapView(map.fit()); st.start = [M.clamp(v.ix(p.x), S.box.x0, S.box.x1), M.clamp(v.iy(p.y), S.box.y0, S.box.y1)]; rebuild(); }
      },
      up: () => { rot = null; dragStart = false; },
      click: p => {
        if (st.view === '3d') return;
        const s = nearestStep(p.x, p.y), v = mapView(map.fit());
        // Inside and Step by step: a dot on a path picks that optimizer and that update
        if (s && focus()) { st.io = s.opt; st.t = s.k; stopStory(); run.stop(); st.rev = -1; scrub.set(st.t, true); insp.pin(null); save(); draw(); insp.refresh(); return; }
        insp.toggle(s || { kind: 'pt', id: v.ix(p.x).toFixed(3) + ',' + v.iy(p.y).toFixed(3), x: [v.ix(p.x), v.iy(p.y)] });
        draw();
      },
      hover: p => {
        if (st.view === '3d') return;
        const v = mapView(map.fit()), s = nearestStep(p.x, p.y), nearStart = Math.hypot(v.X(st.start[0]) - p.x, v.Y(st.start[1]) - p.y) < 12;
        map.el.style.cursor = nearStart ? 'grab' : s ? 'pointer' : 'crosshair';
        const pt = { kind: 'pt', id: v.ix(p.x).toFixed(2) + ',' + v.iy(p.y).toFixed(2), x: [v.ix(p.x), v.iy(p.y)] };
        insp.hover(focus() ? pt : (s || pt));
        if (!insp.pinned) draw();
      },
      leave: () => { insp.hover(null); if (!insp.pinned) draw(); }
    });
    PG.pointer(chart.el, { click: p => { if (!chartGeom || hidden() || waits()) return; const t = Math.round((p.x - chartGeom.pad.l) / (chartGeom.w - chartGeom.pad.l - chartGeom.pad.r) * st.N); run.stop(); stopStory(); st.rev = -1; st.t = M.clamp(t, focus() ? 1 : 0, st.N); scrub.set(st.t, true); draw(); insp.refresh(); } });
    PG.keys(map.el, { at: 'the map', does: 'Enter picks a path and the left and right arrow keys step along it', quiet: true });
    map.el.addEventListener('keydown', e => {
      if (hidden()) return;
      if (focus()) { if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); stepK(e.key === 'ArrowRight' ? 1 : -1); } return; }
      const s = insp.pinned;
      if (s && s.kind === 'step' && upTo() && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) { e.preventDefault(); const k = M.clamp(s.k + (e.key === 'ArrowRight' ? 1 : -1), 1, Math.min(upTo(), paths[s.opt].length - 1)); insp.pin({ kind: 'step', opt: s.opt, k, id: s.opt + ':' + k }); draw(); }
      else if (e.key === 'Enter' && st.on.size && upTo()) { e.preventDefault(); const k0 = [...st.on][0]; insp.pin({ kind: 'step', opt: k0, k: 1, id: k0 + ':1' }); draw(); }
    });

    /* ---------- Inspector ---------- */
    const vecT = (v, d) => T.vec(v, d == null ? 3 : d);
    function explainStep(sel) {
      const p = paths[sel.opt]; if (!p || !p[sel.k]) return null;
      const q = p[sel.k], prev = p[sel.k - 1], I = q.info, k = sel.k, C = PG.col(), lr = I.lr, hp = I.hp;
      const tex = [], rows = [];
      const th0 = vecT(prev.x), g = vecT(I.g), d = vecT(I.d), th1 = vecT(q.x);
      if (sel.opt === 'gd') tex.push(`\\theta_{${k}}=${th0}-${T.n(lr, 4)}${g}=${th1}`);
      if (sel.opt === 'momentum' || sel.opt === 'nesterov') {
        tex.push(k === 1 ? `v_{1}=g_1=${vecT(I.v)}` : `v_{${k}}=${T.n(hp.mu, 2)}${vecT(I.vPrev)}+${g}=${vecT(I.v)}`);
        tex.push(sel.opt === 'momentum' ? `\\theta_{${k}}=\\theta_{${k - 1}}-${T.n(lr, 4)}\\,v_{${k}}=${th1}` : `\\theta_{${k}}=\\theta_{${k - 1}}-${T.n(lr, 4)}\\,(g_{${k}}+${T.n(hp.mu, 2)}v_{${k}})=${th1}`);
      }
      if (sel.opt === 'adagrad') { tex.push(`s_{${k}}=s_{${k - 1}}+g_{${k}}^2=${vecT(I.s, 4)}`); tex.push(`\\Delta\\theta_i=-\\frac{${T.n(lr, 4)}\\,g_i}{\\sqrt{s_i}+\\epsilon}:\\ ${d}`); }
      if (sel.opt === 'rmsprop') { tex.push(`s_{${k}}=${T.n(hp.rho, 3)}\\,s_{${k - 1}}+${T.n(1 - hp.rho, 3)}\\,g_{${k}}^2=${vecT(I.s, 4)}`); tex.push(`\\Delta\\theta_i=-\\frac{${T.n(lr, 4)}\\,g_i}{\\sqrt{s_i}+\\epsilon}:\\ ${d}`); }
      if (sel.opt === 'adam') {
        tex.push(`m_{${k}}=${vecT(I.m, 4)},\\quad v_{${k}}=${vecT(I.v, 5)}`);
        tex.push(`\\hat m=\\frac{m}{1-${T.n(hp.b1, 3)}^{${k}}}=${vecT(I.mh, 4)},\\quad \\hat v=\\frac{v}{1-${T.n(hp.b2, 4)}^{${k}}}=${vecT(I.vh, 4)}`);
        tex.push(`\\Delta\\theta=-${T.n(lr, 4)}\\frac{\\hat m}{\\sqrt{\\hat v}+\\epsilon}=${d}`);
      }
      if (sel.opt === 'newton') {
        tex.push(`H=${T.mat(I.H, 2)},\\quad \\text{eigenvalues } ${T.n(I.eig[0], 2)},\\ ${T.n(I.eig[1], 2)}`);
        tex.push(`\\lambda=${T.n(I.lam, 3)},\\quad \\Delta\\theta=-${T.n(lr, 2)}(H+\\lambda I)^{-1}g=${d}`);
      }
      const ratio = [0, 1].map(i => Math.abs(I.g[i]) > 1e-12 ? -I.d[i] / I.g[i] : NaN);
      rows.push(['loss before → after', `${F(prev.f, 5)} → ${F(q.f, 5)}`]);
      if (st.sched !== 'none') rows.push([`η at this step (${A.SCHEDS[st.sched]})`, `${+lr.toPrecision(3)}, ${Math.round(100 * lr / I.lr0)}% of ${I.lr0}`]);
      rows.push(['gradient g', `(${F(I.g[0], 3)}, ${F(I.g[1], 3)})`]);
      rows.push(['step Δθ', `(${F(I.d[0], 4)}, ${F(I.d[1], 4)})`]);
      rows.push(['step length', F(Math.hypot(I.d[0], I.d[1]), 4)]);
      rows.push(['effective rate per coordinate −Δθᵢ/gᵢ', `${F(ratio[0], 4)}, ${F(ratio[1], 4)}`]);
      if (I.batch) rows.push(['minibatch (point indices)', I.batch.join(', ')]);
      const body = `<p>${WHY[sel.opt]}</p><p>The dashed arrow is what plain gradient descent with this η would do; the colored arrow is the step this optimizer actually took.</p>` + (I.batch ? '<p>This step used the gradient of a random minibatch, not the full loss: that is why the path wobbles.</p>' : '') + (S.stochastic ? '' : st.noise ? '<p>Gradient noise is on: each gradient has Gaussian noise added.</p>' : '');
      return { kicker: `${A.OPT[sel.opt].name} · step ${k} of ${p.length - 1}`, color: C[colOf(sel.opt)], title: `How step ${k} was computed`, body, tex, rows, foot: 'Left and right arrow keys step through this path while the map has focus.' };
    }
    function explainPoint(sel) {
      const x = sel.x, f = S.f(x[0], x[1]), g = S.g(x[0], x[1]), H = S.h(x[0], x[1]), ev = M.eigSym(H).values;
      const kind = ev[1] > 0 ? 'curves up in every direction (locally a bowl)' : ev[0] < 0 ? 'curves down in every direction (locally a hill)' : 'curves up one way and down the other (locally a saddle)';
      const cond = ev[1] > 0 ? ev[0] / ev[1] : NaN;
      const nm = axes();
      return { kicker: `The point (${nm[0]}, ${nm[1]}) = (${F(x[0], 3)}, ${F(x[1], 3)})`, title: 'Slope and curvature here',
        body: `<p>The arrow points downhill, along −∇f. Here the surface ${kind}.${isFinite(cond) ? ` The curvatures differ by a factor of ${F(cond, 3)} (the local condition number): the larger it is, the more gradient descent zig-zags.` : ''}</p>`,
        tex: [`f=${T.n(f, 4)},\\quad \\nabla f=${T.vec(g, 3)}`, `H=\\nabla^2 f=${T.mat(H, 2)},\\quad \\lambda_{1,2}=${T.n(ev[0], 3)},\\ ${T.n(ev[1], 3)}`],
        rows: [['|∇f|', F(Math.hypot(g[0], g[1]), 4)], ['largest stable GD rate 2/λ_max', ev[0] > 0 ? F(2 / ev[0], 4) : '–']] };
    }
    const classicIdle = () => ({ kicker: S.name, title: 'The race', body: `<p>${S.note}</p><p>All optimizers start at the same point with their own learning rate η. Press Play to start the race, then click any dot on a path to see how that step was computed; hover the map to read the slope and curvature there.</p>${st.sched === 'none' ? '' : `<p>The schedule (${A.SCHEDS[st.sched]}) changes every η from step to step, by a plan of ${planN()} steps.</p>`}`, tex: [...st.on].flatMap(k => RULE[k]) });
    // a mode with no box chosen: the update as a whole, or the guess
    function modeIdle() {
      const C = PG.col();
      if (st.mx === 'guess') {
        if (st.on.size < 2) return { kicker: 'Guess the winner', title: 'Two or more racers', body: '<p>Switch on at least two optimizers under Optimizers.</p>' };
        if (hidden()) return { kicker: 'Guess the winner', title: 'Make your guess', body: '<p>The paths, the loss chart and the leaderboard stay hidden until you guess. You can still hover the map to read the slope and the curvature anywhere, and read each optimizer\'s learning rate in the settings.</p><p>Things to weigh: is the valley narrow (plain gradient descent zig-zags)? Do the slopes differ a lot in size (adaptive rates help)? Does the race start near a saddle or on a plateau?</p>', tex: [...st.on].flatMap(k => RULE[k]) };
        const R = A.rank(paths, fmin, st.N, { by: 'race' }), W = R.winners;
        return { kicker: 'Guess the winner', title: W.length ? `${W.map(k => A.OPT[k].name).join(' and ')} ${W.length > 1 ? 'tie' : 'wins'}` : 'Nobody wins', color: W.length ? C[colOf(W[0])] : C.rose,
          body: `<p>${S.note}</p><p>The first optimizer whose loss comes within 10⁻³ of the lowest loss wins; if nobody gets there in ${st.N} steps, the lowest loss at the end wins. Click any dot on a path to see how that step was computed.</p>`,
          rows: R.rows.map((r, i) => [`${i + 1}. ${A.OPT[r.k].short}`, r.div ? 'diverged' : r.hit >= 0 ? `within 10⁻³ at step ${r.hit}` : `loss ${F(r.f, 4)} at step ${st.N}`]) };
      }
      const a = anat();
      if (!a) return { kicker: 'Inside the update', title: 'No optimizer', body: '<p>Switch on at least one optimizer under Optimizers.</p>' };
      const nt = a.key === 'newton', step = nt ? `-${T.n(a.lr, 3)}\\,u` : `-r\\odot u=-${vecT(a.r, 4)}\\odot${vecT(a.u)}`;
      return { kicker: `${A.OPT[a.key].name} · update ${a.k} of ${paths[a.key].length - 1}`, color: C[colOf(a.key)], title: 'Step = −rate × direction',
        body: `<p>Every optimizer here does the same two things: it builds a <b>direction</b> u (the top lane of the diagram) and a <b>rate</b> r for each coordinate (the bottom lane), then steps Δθ = −r ⊙ u, where ⊙ multiplies coordinate by coordinate.${nt ? ' Newton\'s method builds its direction from the curvature, u = (H + λI)⁻¹ g, and its rate is η.' : ''}</p><p>${WHY[a.key]}</p>`,
        tex: [].concat(RULE[a.key], `\\Delta\\theta=${step}=${vecT(a.d, 4)}`),
        rows: [['loss before → after', `${F(a.f0, 5)} → ${F(a.f1, 5)}`], ['step length', F(a.len, 4)]],
        foot: st.mx === 'story' ? 'Press Play, or Step ›, to light the boxes in order.' : 'Click any box or bar for its math. Click a dot on a path to look inside that update.' };
    }
    function boxCard(id) {
      const a = anat(); if (!a) return null;
      const key = a.key, C = PG.col(), k = a.k, hp = a.hp, mu = T.n(hp.mu, 2), sq = v => v.map(x => x * x);
      const card = (what, title, body, tex, rows) => ({ kicker: `${A.OPT[key].name} · update ${k} · ${what}`, color: C[colOf(key)], title, body: `<p>${body}</p>`, tex, rows });
      if (id[0] === 'p') return partCard(a, id, card);
      if (!SEQ[key].includes(id)) return null;
      if (id === 'th0') return card('position', 'Where this update starts', `The parameters after ${k - 1} update${k === 2 ? '' : 's'}${k === 1 ? ' (the start point)' : ''}. The loss here is ${F(a.f0, 5)}.`, `\\theta_{${k - 1}}=${vecT(a.th0)}`);
      if (id === 'g') return card('gradient', 'The gradient: the slope here', 'The gradient points uphill, so every optimizer moves against it.' + (a.batch ? ` This is the gradient of a random minibatch of ${a.batch.length} points (indices ${a.batch.join(', ')}), not of the whole loss.` : !S.stochastic && st.noise ? ' Gradient noise is on: Gaussian noise was added to the true gradient.' : ''), `g_{${k}}=\\nabla f(\\theta_{${k - 1}})=${vecT(a.g)}`, [['|g|', F(a.gnorm, 4)]]);
      if (id === 'u1' && key === 'adam') return card('first moment', 'The mean m: an average of gradients', 'm mixes the new gradient into a running average that forgets old gradients by a factor β₁ per step. It plays the role of momentum\'s velocity, scaled by 1 − β₁.', `m_{${k}}=\\beta_1 m_{${k - 1}}+(1-\\beta_1)\\,g_{${k}}=${T.n(hp.b1, 3)}${vecT(a.mPrev, 4)}+${T.n(1 - hp.b1, 3)}${vecT(a.g)}=${vecT(a.m, 4)}`);
      if (id === 'u1') return card('velocity', 'The velocity: a running sum of gradients', 'v adds the new gradient to μ times the old velocity. Gradients that keep pointing the same way pile up; gradients that flip sign cancel.' + (k === 1 ? ' At the first update the buffer starts at the gradient itself, as in PyTorch.' : ''), k === 1 ? `v_{1}=g_{1}=${vecT(a.v)}` : `v_{${k}}=\\mu\\,v_{${k - 1}}+g_{${k}}=${mu}${vecT(a.vPrev)}+${vecT(a.g)}=${vecT(a.v)}`);
      if (id === 'u2' && key === 'nesterov') return card('look-ahead', 'Look ahead', 'Nesterov adds μ v once more to the gradient: it steps as if it had already moved along the velocity, so it brakes earlier when the slope turns.', `u=g_{${k}}+\\mu\\,v_{${k}}=${vecT(a.g)}+${mu}${vecT(a.v)}=${vecT(a.u)}`);
      if (id === 'u2' && key === 'adam') return card('bias correction', 'The corrected mean m̂', 'm starts at zero, so its early values are too small. Dividing by 1 − β₁ᵏ fixes that; as k grows the factor goes to 1.', `\\hat m_{${k}}=\\frac{m_{${k}}}{1-\\beta_1^{${k}}}=\\frac{${vecT(a.m, 4)}}{${T.n(a.c1, 4)}}=${vecT(a.mh, 4)}`);
      if (id === 'u2') return card('Newton direction', 'The direction: solve the local quadratic model', 'Solving (H + λI) u = g gives the step to the minimum of the local quadratic model (exactly, when λ = 0). Directions of low curvature get long steps, steep ones short steps.', `u=(H+\\lambda I)^{-1}g=${T.mat(a.Hd, 3)}^{-1}${vecT(a.g)}=${vecT(a.u)}`);
      if (id === 'r1' && key === 'newton') return card('curvature', 'The Hessian H: the curvature here', `H holds the second derivatives. Its eigenvalues are the curvatures along two perpendicular directions: ${a.eig[1] > 0 ? 'both positive, so the surface is a bowl here.' : a.eig[0] < 0 ? 'both negative, so the surface is a hilltop here.' : 'one positive and one negative, so the surface is a saddle here.'}`, [`H=\\nabla^2 f(\\theta_{${k - 1}})=${T.mat(a.H, 3)}`, `\\lambda_1=${T.n(a.eig[0], 3)},\\quad \\lambda_2=${T.n(a.eig[1], 3)}`]);
      if (id === 'r1' && key === 'adam') return card('second moment', 'The mean square v', 'v is a running average of squared gradients, one per coordinate: how large the slope has been lately in each direction, whatever its sign.', `v_{${k}}=\\beta_2 v_{${k - 1}}+(1-\\beta_2)\\,g_{${k}}^2=${T.n(hp.b2, 4)}${vecT(a.vPrev, 5)}+${T.n(1 - hp.b2, 4)}${vecT(sq(a.g), 4)}=${vecT(a.v, 5)}`);
      if (id === 'r1' && key === 'adagrad') return card('sum of squares', 'The sum of squared gradients s', 's adds up every squared gradient so far, one per coordinate. It only grows, so the rate it sets only shrinks.', `s_{${k}}=s_{${k - 1}}+g_{${k}}^2=${vecT(a.sPrev, 4)}+${vecT(sq(a.g), 4)}=${vecT(a.s, 4)}`);
      if (id === 'r1') return card('average of squares', 'The average of squared gradients s', 's forgets old squared gradients by a factor ρ per step, so it tracks how large the slope has been lately in each coordinate.', `s_{${k}}=\\rho\\,s_{${k - 1}}+(1-\\rho)\\,g_{${k}}^2=${T.n(hp.rho, 3)}${vecT(a.sPrev, 4)}+${T.n(1 - hp.rho, 3)}${vecT(sq(a.g), 4)}=${vecT(a.s, 4)}`);
      if (id === 'r2' && key === 'newton') return card('damping', 'Damping: H + λI', `λ is raised until H + λI is positive definite, so the step points downhill even at a saddle or a hilltop (a step that is too long can still end higher). Its smallest eigenvalue is now λ₂ + λ = ${F(a.minEig, 4)}.`, [`\\lambda=${T.n(a.lam, 4)}`, `H+\\lambda I=${T.mat(a.Hd, 3)}`]);
      if (id === 'r2' && key === 'adam') return card('rate', 'A rate for each coordinate', 'The bias-corrected mean square v̂ sets the rate: coordinates with large gradients lately get small rates. So Adam\'s steps are about η long in every coordinate, whatever the scale of the gradient.', [`\\hat v_{${k}}=\\frac{v_{${k}}}{1-\\beta_2^{${k}}}=${vecT(a.vh, 5)}`, `r_i=\\frac{\\eta}{\\sqrt{\\hat v_i}+\\epsilon}=\\frac{${T.n(a.lr, 4)}}{\\sqrt{\\hat v_i}+10^{-8}}:\\ ${vecT(a.r, 4)}`]);
      if (id === 'r2' && (key === 'adagrad' || key === 'rmsprop')) return card('rate', 'A rate for each coordinate', 'Each coordinate gets its own rate: η divided by the root of s. Steep coordinates get small rates, flat ones large rates.', `r_i=\\frac{\\eta}{\\sqrt{s_i}+\\epsilon}=\\frac{${T.n(a.lr, 4)}}{\\sqrt{s_i}+10^{-8}}:\\ ${vecT(a.r, 4)}`);
      if (id === 'r2') return card('rate', 'The learning rate η', 'One rate for every coordinate, set by the slider under the optimizer\'s name.' + (st.sched === 'none' ? '' : ` The schedule (${A.SCHEDS[st.sched]}) then changes it from step to step: this is the η of step ${k}.`), `r=\\eta=${T.n(a.lr, 4)}`);
      if (id === 'step') return card('step', 'The step', 'The colored arrow on the map. The dashed arrow is plain gradient descent, −η g, with the same η: compare the two.', key === 'newton' ? `\\Delta\\theta=-\\eta\\,u=-${T.n(a.lr, 3)}${vecT(a.u)}=${vecT(a.d, 4)}` : `\\Delta\\theta=-r\\odot u=-${vecT(a.r, 4)}\\odot${vecT(a.u)}=${vecT(a.d, 4)}`,
        [['step length', F(a.len, 4)], ['plain gradient step −ηg', `(${F(a.gdStep[0], 4)}, ${F(a.gdStep[1], 4)})`], ['effective rate −Δθᵢ/gᵢ', a.eff.map(e => (e == null ? '–' : F(e, 4))).join(', ')]]);
      if (id === 'th1') return card('new position', 'Where the update lands', `The new parameters. The loss went from ${F(a.f0, 5)} to ${F(a.f1, 5)}${a.f1 > a.f0 ? ': up, so this step overshot.' : '.'}`, `\\theta_{${k}}=\\theta_{${k - 1}}+\\Delta\\theta=${vecT(a.th0)}+${vecT(a.d, 4)}=${vecT(a.th1)}`, [['loss change', F(a.df, 5)]]);
      return null;
    }
    function partCard(a, id, card) {
      const rows = wrows(a), r = rows.find(x => x.id === id); if (!r) return null;
      const kind = a.parts.kind, key = a.key, k = a.k;
      if (r.total) {
        const sum = r.sum;
        return card('the parts add up', kind === 'scale' ? 'The parts add up to s' : 'The parts add up to the step', kind === 'scale' ? 'Add the rows above and you get s, the scale that sets the rate.' : kind === 'eigen' ? 'The two parts add up to the Newton step.' : 'Add the rows above and you get the step Δθ.', null, [['sum of the rows', `(${F(sum[0], 5)}, ${F(sum[1], 5)})`], [kind === 'scale' ? 's' : 'Δθ', `(${F(r.c[0], 5)}, ${F(r.c[1], 5)})`]]);
      }
      if (kind === 'eigen') {
        const t = r.t, i = t.j + 1;
        return card(`part ${i}`, `Along curvature direction ${i}`, 'Newton divides the gradient\'s component along each curvature direction by that direction\'s curvature (plus λ). Flat directions get long steps; steep ones short steps.', [`H e_{${i}}=\\lambda_{${i}}e_{${i}},\\quad e_{${i}}=${vecT(t.e)},\\ \\lambda_{${i}}=${T.n(t.ev, 3)}`, `-\\eta\\,\\frac{e_{${i}}\\cdot g}{\\lambda_{${i}}+\\lambda}\\,e_{${i}}=-${T.n(a.lr, 3)}\\cdot(${T.n(t.w, 4)})\\,e_{${i}}=${vecT(t.c, 4)}`]);
      }
      const what = kind === 'scale' ? 'squared gradient' : 'gradient';
      if (r.t) {
        const t = r.t, gj = paths[key][t.j].info.g;
        return card(`part from step ${t.j}`, `The ${what} from step ${t.j}`, kind === 'single' ? 'Gradient descent uses only the gradient of this step.' : kind === 'scale' ? `Its weight w ${key === 'adagrad' ? 'is 1: AdaGrad never forgets' : 'shrinks by ρ for each step back'}.` : `Its weight w ${key === 'adam' ? 'shrinks by β₁ for each step back; the weights of all past gradients add up to 1' : 'shrinks by μ for each step back'}.`,
          [`${WF[key]}=${T.n(t.w, 5)}\\quad(k=${k},\\ j=${t.j}),\\qquad g_{${t.j}}=${vecT(gj)}`, `${PF[key]}=${vecT(t.c, 4)}`]);
      }
      const j0 = r.j0, j1 = r.j1, sw = r.w;
      return card('older parts', `The ${what}s from steps ${j1} to ${j0}`, `The ${r.n} oldest ${what}s together. Their weights are small: each step back multiplies the weight by ${key === 'adam' ? 'β₁' : key === 'rmsprop' ? 'ρ' : key === 'adagrad' ? '1 (AdaGrad never forgets)' : 'μ'}.`,
        `\\sum_{j=${j1}}^{${j0}} ${PF[key]}=${vecT(r.c, 4)}`, [['gradients in this row', String(r.n)], ['their total weight Σw', F(sw, 5)]]);
    }
    const insp = PG.inspector(L.insp, {
      same: (a, b) => a && b && a.kind === b.kind && a.id === b.id,
      idle: () => (st.mx === 'classic' ? classicIdle() : modeIdle()),
      explain: sel => {
        if (sel.kind === 'pt') return explainPoint(sel);
        if (sel.kind === 'step') return sel.k > upTo() ? classicIdle() : st.mx === 'classic' || (st.mx === 'guess' && !hidden()) ? explainStep(sel) || classicIdle() : modeIdle();
        if (sel.kind === 'box' && focus()) {
          const c = boxCard(sel.id);
          if (!c) return modeIdle();
          if (st.mx === 'story') { const s = SEQ[st.io], i = s.indexOf(sel.id); if (i >= 0) c.kicker = `Box ${i + 1} of ${s.length} · ` + c.kicker; }
          return c;
        }
        return st.mx === 'classic' ? classicIdle() : modeIdle();
      },
      onPin: () => draw()
    });

    /* ---------- start ---------- */
    buildSurfaceControls();
    if (st.scn && P.sv) st.sv = curS().variants.findIndex(v => v.key === P.sv);
    if (P.lrs) { P.lrs.split(',').forEach(t => { const [k, v] = t.split(':'); if (KEYS.includes(k) && +v > 0) st.lr[k] = +v; }); optControls(); }   // the sliders show the rates of the link
    rebuild(true);
    const offR = PG.onResize(L.stage, () => { L.stage.classList.toggle('op-wide', st.mx !== 'classic' && L.stage.clientWidth > 1100); draw(); }), offT = PG.onTheme(() => { field = field && Object.assign(field, { img: null }); draw(); });
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Scenarios.</b> The bar at the top holds twelve ready-made cases. Each one shows a single idea with three or four versions of the same run. The small pictures, the lines under the version names and the loss chart follow the same step, so you can compare them while they play. “There at step 53” means that the loss first came within 0.001 of the lowest one at that step. Click a small picture to open that version. Change anything you like; click the scenario again to get it back, or “Free play” for your own race.</li>
<li><b>Pick a surface</b> and the optimizers to race. Each has its own learning rate η (the slider under its name; the default is a reasonable first value for that surface).</li>
<li><b>Move the start</b> by dragging the white start marker, or Shift-click anywhere on the map. Once the race has run, all paths follow at once.</li>
<li><b>Play and scrub.</b> The lab opens at step 0, with only the landscape and the start. Play runs the race; the "Show up to step" slider jumps to any step, and so does a click on the loss chart once the race has started. After the first full run, a changed setting shows the new paths at once. Another surface, another scenario or Reset goes back to step 0. The chart shows how far the loss is above its lowest value on a log scale, where each grid line is a fixed factor. The green dashed line marks 0.001, the limit for “there”.</li>
<li><b>Learning-rate schedule.</b> Under the optimizers you can choose a plan that changes η during the run: step decay, exponential decay, cosine, warm-up + cosine or one-cycle. It works on every optimizer that is on. The chart “Learning rate η” shows the plan and the rate at the current step; with several optimizers it shows the share of each one's η. “Length of the plan” is the number of steps the plan is made for. After it, η stays at its last value.</li>
<li><b>Random numbers.</b> With gradient noise or small batches, “New random draw” repeats the run with other random numbers.</li>
<li><b>Inspect.</b> Click a dot on a path to pin that step: the Inspector shows the update with every number, and the map draws the actual step (colored arrow) next to what plain gradient descent would have done (dashed arrow). Hover the map for the gradient and the curvature (Hessian eigenvalues) at any point.</li>
<li><b>3-D view.</b> Switch the view to see the same surface in perspective; drag to rotate.</li>
<li><b>Modes.</b> The tabs above the lab pick a mode. <i>Classic</i> is the race. <i>Inside the update</i> opens one update of one optimizer as a block diagram with its real numbers: every optimizer builds a direction u and a rate r for each coordinate and steps Δθ = −r ⊙ u. The bars under the diagram show which past gradients the step is made of (for AdaGrad and RMSProp, which ones make up the scale s; for Newton's method, the two curvature directions), and they add up to the total. <i>Step by step</i> plays the same update one box at a time, in sync with the map. <i>Guess the winner</i> hides the race until you pick the optimizer you think will first get within 10⁻³ of the lowest loss; then the race plays and your score is kept. Click any box or bar for its math.</li></ul>
<h2>Things to try</h2>
<ul><li>Scenario “Narrow valleys”: why does gradient descent zig-zag in the narrow one? Then switch on the other optimizers: which is least affected? Read the "largest stable rate 2/λ_max" on hover.</li>
<li>Scenario “How large a step?”: keep η = 0.3 and raise κ a little at a time. Where does the run start to diverge? Compare η with 2/λ_max.</li>
<li>Scenario “A heavy ball”: which μ between 0.7 and 0.99 arrives in the fewest steps?</li>
<li>Scenario “The long curved valley”: everyone finds the floor quickly; who gets to (1, 1)? Can another η bring momentum there too? Pin late Adam steps and compare m̂ and v̂.</li>
<li>Himmelblau: drag the start around the middle. Which of the four minima does each optimizer pick, and why does momentum sometimes go to a different one?</li>
<li>Scenario “Stuck at the pass”: drag the start a tiny bit off the ridge. How long does plain gradient descent stay near the pass now?</li>
<li>Scenario “A few points per step”: with batches of 1, lower η to 0.02. The path settles closer to the lowest point; what does it cost? Pin steps of the batch-1 path and see the random minibatch each step used.</li>
<li>Scenario “Smaller steps later”: choose Cosine and set the length of the plan to 1000 steps. Why is the end restless again? Then set η to 0.05 and the length to 20. Why does the path stop so early?</li>
<li>Scenario “A gentle start”: with Warm-up + cosine, raise η one notch at a time. Which values still arrive? Does the switch from “arrives” to “diverges” happen only once?</li>
<li>Scenario “Where you start”: move the start and see how the answer changes. Can you find another place that leads to loss 0?</li>
<li>Scenario “The valley, turned”: move the valley angle from 0° to 90° with AdaGrad. At which angles is it better than plain gradient descent?</li>
<li>Inside the update, momentum on the narrow valley: step through the first ten updates and watch the bars. The gradients across the valley flip sign and cancel; the ones along it pile up.</li>
<li>Inside the update, Adam: compare the rate r at update 1 and at update 50. Why are Adam's first steps about η long whatever the gradient?</li></ul>
<p>The update rules follow the PyTorch documentation, and the paths are checked against an independent NumPy implementation.</p>
<h2>What is simplified</h2>
<p>Every surface has two parameters, while a real network has thousands to billions. The suggested learning rates are fixed numbers for each method and surface, so a race compares these settings, not the methods alone. They ignore κ: with its suggested η = ${A.SURF.bowl.lrs.gd}, gradient descent diverges in the narrow valley above κ = 44. The noise slider adds random numbers to the gradient; only the linear regression surface draws real minibatches. The schedules have fixed shapes: step decay halves η five times, cosine ends at 1% of η, warm-up takes 10% of the plan, and one-cycle rises for 30% of it.</p>
<p>The leaderboard counts steps, not time, although a Newton step costs more because it also needs the curvature. Newton takes its step without checking the loss, so it can go uphill: from the opening start on the saddle point, its third step raises the loss from 0.09 to 6.92 before it settles.</p>
<h2>References</h2>
<ul><li>I. Goodfellow, Y. Bengio and A. Courville, <a href="https://www.deeplearningbook.org/" target="_blank" rel="noopener">Deep Learning</a>, MIT Press, 2016. Chapter 8 covers all of these methods.</li>
<li>H. Robbins and S. Monro, <a href="https://doi.org/10.1214/aoms/1177729586" target="_blank" rel="noopener">A stochastic approximation method</a>, Annals of Mathematical Statistics, 1951. Stochastic gradient descent.</li>
<li>B. T. Polyak, <a href="https://doi.org/10.1016/0041-5553(64)90137-5" target="_blank" rel="noopener">Some methods of speeding up the convergence of iteration methods</a>, USSR Computational Mathematics and Mathematical Physics, 1964. Momentum.</li>
<li>I. Sutskever, J. Martens, G. Dahl and G. Hinton, <a href="https://proceedings.mlr.press/v28/sutskever13.html" target="_blank" rel="noopener">On the importance of initialization and momentum in deep learning</a>, International Conference on Machine Learning, 2013. Nesterov momentum for networks.</li>
<li>J. Duchi, E. Hazan and Y. Singer, <a href="https://www.jmlr.org/papers/v12/duchi11a.html" target="_blank" rel="noopener">Adaptive subgradient methods for online learning and stochastic optimization</a>, Journal of Machine Learning Research, 2011. AdaGrad.</li>
<li>T. Tieleman and G. Hinton, <a href="https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf" target="_blank" rel="noopener">Lecture 6 of Neural Networks for Machine Learning</a>, online course, 2012. RMSProp.</li>
<li>D. P. Kingma and J. Ba, <a href="https://arxiv.org/abs/1412.6980" target="_blank" rel="noopener">Adam: a method for stochastic optimization</a>, International Conference on Learning Representations, 2015.</li>
<li>I. Loshchilov and F. Hutter, <a href="https://arxiv.org/abs/1608.03983" target="_blank" rel="noopener">SGDR: stochastic gradient descent with warm restarts</a>, International Conference on Learning Representations, 2017. The cosine schedule.</li>
<li>L. N. Smith and N. Topin, <a href="https://arxiv.org/abs/1708.07120" target="_blank" rel="noopener">Super-convergence: very fast training of neural networks using large learning rates</a>, 2017. The one-cycle policy.</li></ul>`);
    return { destroy() { run.destroy(); stopStory(); offR(); offT(); insp.destroy(); modeBar.destroy(); scBar.remove(); } };
  });
})();
