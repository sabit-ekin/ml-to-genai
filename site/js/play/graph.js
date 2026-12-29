/* Playgrounds · Graph neural network lab (#play-graph).
   Part A, Message passing: one number per node on a small graph you can edit. Run sends the messages into the target node one
     at a time (weight × value), adds them up, then updates every node: one layer. Ledger of the sum, matrix of the weights.
   Part B, Train a classifier: a two-layer graph convolutional network (GCN, A) against a multilayer perceptron (MLP, B) that
     never sees the edges: same features, labeled nodes and starting weights. A mixing slider, and a sweep over many graphs.
   Part C, Too deep: Â^l X as arrows on the nodes (A) against the same stack with a residual connection (B), layer by layer.
   Every part opens before its run: no message sent, nothing trained, layer 0. After a run, edits and sliders show their result at once.
   Modes (link parameter mx): Classic; Inside the math (block diagram with Replay); Guess first.
   The math is graph-algo.js, on top of section 9.3's C10 (js/widgets-ch09.js). An edited graph is part of the link. */
(function () {
  'use strict';
  const A = window.PGA.graph, M = window.PGM, esc = PG.esc, F = PG.fmt, T = PG.tex.n;
  const MIXES = [
    ['classic', 'Classic', ''],
    ['pipe', 'Inside the math', 'A block diagram of the computation with the current numbers. Replay builds it one box at a time; click a box for its math.'],
    ['guess', 'Guess first', 'Make a guess, then the lab runs and shows whether you were right.']
  ];
  const GK = Object.keys(A.GRAPHS), BK = Object.keys(A.BKINDS), LMAX = A.LMAX, DMAX = A.DMAX, SEEDS = 10, SEEDMAX = 40;
  const C0 = n => `var(--p-${n})`, nd = i => 'node ' + (i + 1), pct = v => (isFinite(v) ? Math.round(100 * v) + '%' : '–');
  const sgn = (v, d) => F(v, d == null ? 2 : d), ease = t => t * t * (3 - 2 * t);
  const sci = v => (!isFinite(v) ? '–' : v === 0 ? '0' : v >= 0.001 ? v.toFixed(v < 0.1 ? 4 : 3) : v.toExponential(1).replace(/e([+-]\d+)$/, (m, p) => '·10' + String(+p).replace(/[-\d]/g, c => ({ '-': '⁻' })[c] || '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c])));
  const KSHORT = { gcn: 'GCN', mean: 'mean', sage: 'GraphSAGE' };

  if (!document.getElementById('graph-style')) {
    const s = document.createElement('style'); s.id = 'graph-style';
    s.textContent = '.pg-stage.gr-a{grid-template-columns:minmax(0,1.12fr) minmax(0,1fr);grid-template-rows:auto minmax(0,1.22fr) minmax(0,1fr)}'
      + '.pg-stage.gr-bc{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:minmax(0,1.25fr) minmax(0,1fr)}'
      + '.pg-stage.gr-mix{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:auto;align-content:start}'
      + '.pg-stage.gr-mix.gr-ma{grid-template-columns:minmax(0,1.25fr) minmax(0,1fr)}.pg-stage.gr-mix>.pg-cv{height:19em}.pg-stage .gr-wide,.pg-stage.gr-mix>.pg-dpanel{grid-column:1/-1}.pg-stage.gr-mix>.pg-dpanel{order:-1}'
      + '.gr-tools{grid-column:1/-1;display:flex;flex-wrap:wrap;gap:.35em .7em;align-items:center;font-size:.86em;min-width:0}'
      + '.gr-tools .pg-segw,.gr-tools .btns{margin:0}.gr-tools .pg-seg{margin:0;flex-wrap:nowrap}.gr-tools .btns{display:flex;gap:.3em}.gr-tools .btn{padding:.34em .7em;font-size:.95em}'
      + '.gr-tools .btn:disabled{opacity:.45;cursor:default}'
      + '.gr-say{flex:1 1 100%;font:600 .95em/1.4 var(--ui);color:var(--ink-2);min-height:1.4em}.gr-say b{color:var(--ink)}'
      + '.gr-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em;font-size:.92em;color:var(--ink-2)}'
      + '.gr-lab .pg-runinfo{flex-basis:100%;min-height:1.5em}.pg-note.gr-n2{min-height:2.9em}.pg-note.gr-n3{min-height:4.35em}.pg-note.gr-n4{min-height:5.8em}'
      + '.gr-guess{min-height:22em}.gr-guess .pg-guess{padding:.4em}.gr-verdict{text-align:center;margin:.3em 0 0;min-height:4.4em}'
      + '.gr-guess .btn:disabled{opacity:.5;cursor:default}.gr-guess .btn[aria-pressed=true]{opacity:1;background:color-mix(in srgb,var(--c) 18%,var(--surface));font-weight:700}'
      + '.gr-verdict b.ok{color:var(--good)}.gr-verdict b.no{color:var(--warn)}'
      // the row of pictures that compares the versions of a scenario; Part B is taller than the window, so each chart gets its room
      + '.pg-stage>.pg-cv.gr-cmp{grid-column:1/-1}.pg-cv.gr-cmp[hidden]{display:none}.gr-cmp canvas{cursor:pointer}'
      + '.pg-stage.gr-bc.gr-tb{height:auto;grid-template-rows:25em 19em 18em}.pg-stage.gr-bc.gr-tb.gr-scn{grid-template-rows:16em 25em 19em 18em}.pg-stage.gr-bc.gr-scn:not(.gr-tb){height:auto;grid-template-rows:16em 25em 20em}'
      + '.pg-stage.gr-a.gr-scn{height:auto;grid-template-rows:15em auto 23em 19em}'
      + '@media (max-width:760px){.pg-stage.gr-a,.pg-stage.gr-bc,.pg-stage.gr-bc.gr-tb,.pg-stage.gr-a.gr-scn,.pg-stage.gr-bc.gr-scn:not(.gr-tb),.pg-stage.gr-bc.gr-tb.gr-scn,.pg-stage.gr-mix,.pg-stage.gr-mix.gr-ma{grid-template-columns:minmax(0,1fr);grid-template-rows:auto}'
      + '.pg-stage.gr-a>.pg-cv,.pg-stage.gr-bc>.pg-cv,.pg-stage.gr-mix>.pg-cv{min-height:0;height:78vw}.pg-stage.gr-a>.pg-cv.gr-low,.pg-stage.gr-bc>.pg-cv.gr-low{height:66vw}.pg-stage.gr-a>.pg-cv.gr-cmp,.pg-stage.gr-bc>.pg-cv.gr-cmp{height:104vw}.gr-scnbar .pg-vs .btn{flex:1 1 100%}'
      + '.gr-say{min-height:2.8em}.gr-guess{min-height:27em}.gr-verdict{min-height:8.4em}.pg-stage.gr-mix:not(.gr-g)>.pg-dpanel{min-height:20em}'
      + '.gr-bar span{flex:1 1 100%}.gr-bar .btn span{flex:none}.pg-dpanel>.pg-note{min-height:3em}.gr-guess .btn{white-space:normal;max-width:100%}}';
    document.head.appendChild(s);
  }

  PG.register('graph', function (body, api) {
    const Q = api.params;
    const tenth = v => Math.round(10 * v) / 10;
    const linked = Q.g && String(Q.g).includes('~') ? A.decode(Q.g) : null;
    // the settings of the link (A.settings), the mode, and the scenario: its key and the version the settings match (-1: changed by hand)
    const st = Object.assign(A.settings(Q), {
      mx: MIXES.some(m => m[0] === Q.mx) ? Q.mx : 'classic', tool: 'sel', scn: null, sv: -1,
      rev: -1, guess: null, gObj: null, scored: false, score: { A: [0, 0], B: [0, 0], C: [0, 0] }, gq: { A: 0, B: 0, C: 0 }
    });
    if (linked) st.gk = 'own';
    let dead = false, playT = 0, replayT = 0, sweepT = 0, manyT = 0, sayT = '', scBar = null, noScen = false, cmp = null;
    /* Part A: the graph, its matrix, the layers; ly = the layer being computed, ph = messages arrived so far (its fraction is
       the message in flight; between K and K + 1 every node updates); opened = the first view shows a finished sum */
    let G = linked || A.load(st.gk), base = linked ? 'mix' : st.gk, undo = [], Mx = null, H = [], msg = null, ly = 0, ph = 0, opened = true, was = null, kc = G.target, from = -1, rub = null, moving = false, held = null;
    if (!linked) G.target = kc = st.tg;
    /* Part B: the graph and the two runs; the sweep over mixings; bn = the node shown in the diagram */
    let D = null, TR = null, SW = null, bn = 0;
    /* Part C: graph, features, matrix, layers of A and B, energies, limit, eigenvalues; cn = the node shown in the diagram */
    let CG = null, CX = null, CS = null, HA = [], HB = [], EN = { A: [], B: [] }, LIM = null, EIG = null, cn = 0;
    const guessing = () => st.mx === 'guess', hide = () => guessing() && st.guess == null;
    // Classic opens before the run (instructor, Dec 2026); a new graph, another part, rule or scenario and Reset go back to that.
    // ran: a run of this part has reached its end; from then on edits, sliders and the versions of the scenario show their result at once
    let ran = !!api.finished;
    const fresh = () => st.mx === 'classic' && !ran, anew = () => { ran = !!api.finished; };
    const blank = () => { ran = false; clearTimeout(sweepT); clearTimeout(manyT); manyT = 0; paintScen(); };      // the Reset button
    function ended() { if (!fresh()) return; ran = true; if (st.part === 'B') startSweep(); runMany(); paintScen(); }

    /* ---------- Part A: state ---------- */
    const K = () => msg.list.length;
    function calcA() {
      kc = Math.min(kc, G.pos.length - 1);
      Mx = A.matrix(st.kind, G.pos.length, G.edges, st.self); H = A.layers(Mx, G.x, st.L); ly = Math.min(ly, st.L - 1);
      msg = A.messages(Mx, H[ly], G.target); ph = Math.min(ph, K() + 1);
    }
    function openA() { ly = 0; calcA(); ph = K(); opened = true; }          // the first layer's sum, finished
    const doneA = () => ly === st.L - 1 && ph >= K() + 1;
    function startA() { ly = 0; ph = 0; opened = false; was = null; calcA(); ph = 0; }
    const restA = () => (fresh() ? startA() : openA()), waitA = () => fresh() && !ly && !ph;
    const sumOut = () => !fresh() || ly > 0 || ph >= K();                 // the sum may be named: it is on the picture
    // one frame of the animation, or (from the Step button) one whole message, sum or update
    function stepA(whole1) {
      if (opened || doneA()) { startA(); if (!whole1) return true; }
      const next = Math.floor(ph + 1e-9) + 1; ph = whole1 ? next : Math.min(next, ph + 0.013);   // a message lands exactly on a whole number
      if (ph >= K() + 1) { if (ly < st.L - 1) { ly++; ph = 0; msg = A.messages(Mx, H[ly], G.target); } else { ph = K() + 1; return false; } }
      return true;
    }
    const landed = () => Math.min(K(), Math.floor(ph + 1e-9));
    const valNow = i => { const t = ph > K() ? ease(ph - K()) : 0; return H[ly][i] + t * (H[ly + 1][i] - H[ly][i]); };
    function remember() { undo.push(JSON.stringify({ G, gk: st.gk, base })); if (undo.length > 60) undo.shift(); }
    // every edit goes through here: undo, degrees and weights recomputed, and which weights changed
    function edit(g, text) {
      remember(); runA.stop();
      const old = Mx, same = g.pos.length === G.pos.length; G = g; st.gk = 'own'; from = -1;
      restA(); was = same ? old : null;
      let ch = 0; if (same) for (let i = 0; i < G.pos.length; i++) for (let j = i; j < G.pos.length; j++) if (Math.abs(old[i][j] - Mx[i][j]) > 1e-12 || Math.abs(old[j][i] - Mx[j][i]) > 1e-12) ch++;
      say(text + (same && ch ? ` ${ch} weight${ch === 1 ? '' : 's'} changed, because the degrees changed.` : '')); insp.pin(null); syncA(); save(); refreshA();
    }
    function toggle(u, v) {
      const has = A.hasEdge(G.edges, u, v), g = A.clone(G); g.edges = A.toggleEdge(g.edges, u, v);
      edit(g, `<b>Edge ${Math.min(u, v) + 1}–${Math.max(u, v) + 1} ${has ? 'removed' : 'added'}.</b>`);
    }
    function addAt(p) {
      if (G.pos.length >= A.NMAX) { say(`The lab stops at ${A.NMAX} nodes, so the matrix stays readable.`); return; }
      const n = G.pos.length; edit(A.addNode(G, p, 1), `<b>Node ${n + 1} added</b> with value 1 and no edges yet. Use Edge to connect it.`); kc = n;
    }
    function removeAt(i) {
      if (G.pos.length <= A.NMIN) { say(`The lab keeps at least ${A.NMIN} nodes.`); return; }
      edit(A.removeNode(G, i), `<b>Node ${i + 1} removed</b>; later nodes moved down one number.`);
    }
    function setTarget(i, pin) { runA.stop(); G.target = kc = i; was = null; restA(); syncA(); save(); if (pin) insp.pin({ kind: 'node', id: 'n' + i, i }); refreshA(); }
    function loadG(key) { runA.stop(); G = A.load(key); st.gk = base = key; kc = G.target; from = -1; was = null; anew(); restA(); insp.pin(null); syncA(); save(); refreshA(); }

    /* ---------- Part B: state ---------- */
    // guessing rounds: mixing and a graph seed whose two accuracies are close to their average over 60 graphs (seeds 1 to 10 are kept for the "other graphs")
    const GMU = [0.1, 0.6, 1, 0.3], GSD = [49, 28, 46, 19];
    const optB = () => (guessing() ? { kind: 'two', mu: GMU[st.gq.B % 4], sig: 0.6, nl: 4, deg: 4, seed: GSD[st.gq.B % 4] } : { kind: st.bk, mu: st.mu, sig: st.sig, nl: st.nl, deg: st.deg, seed: st.sd });
    function buildB(full) {
      runB.stop(); const o = optB(); D = A.makeB(o); TR = A.newPair(D, o.seed); if (full) while (!doneB()) A.stepPair(TR);
      bn = Math.max(0, D.lab.indexOf(false));
    }
    const doneB = () => A.epoch(TR) >= A.EPOCHS, waitB = () => fresh() && !A.epoch(TR);
    const lastB = m => TR[m].hist[TR[m].hist.length - 1];
    const swKey = () => [st.bk, st.sig, st.nl, st.deg].join('|');
    function startSweep(more) {
      clearTimeout(sweepT); if (dead || guessing() || fresh()) return;
      const key = swKey();
      if (!SW || SW.key !== key) SW = { key, o: { kind: st.bk, sig: st.sig, nl: st.nl, deg: st.deg }, goal: SEEDS, at: 0, g: A.MIXES.map(() => []), m: [] };
      if (more) SW.goal = Math.min(SEEDMAX, SW.goal + SEEDS);
      const go = () => {
        if (dead || !SW) return;
        if (manyT) { sweepT = setTimeout(go, 120); return; }            // the graphs of the scenario first
        const t0 = performance.now(), nm = A.MIXES.length, total = SW.goal * nm;
        while (SW.at < total && performance.now() - t0 < 14) {
          const s = Math.floor(SW.at / nm), k = SW.at % nm, r = A.sweepOne(SW.o, A.MIXES[k], s + 1, SW.m[s]);
          SW.m[s] = r.mlp; SW.g[k].push(r.gcn); SW.at++;
        }
        if (st.part === 'B') { paintSweepNote(); drawSweep(); if (SW.at >= total) insp.refresh(); }
        if (SW.at < total) sweepT = setTimeout(go, 24);
      };
      if (SW.at < SW.goal * A.MIXES.length) sweepT = setTimeout(go, 200);
    }
    const mean = a => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN);
    const swN = () => (SW && !fresh() ? Math.floor(SW.at / A.MIXES.length) : 0), swAt = k => ({ g: SW.g[k].slice(0, swN()), m: SW.m.slice(0, swN()) });   // finished graphs only

    /* ---------- Part C: state ---------- */
    // st.l is the layer on the picture. to: the layer a waiting or running stack goes to (the setting of the link and of a version); null: st.l itself is the setting
    let to = null;
    const lastL = () => { const s = curS(); return (s && st.sv >= 0 ? setOf(s, st.sv).l : DMAX) || DMAX; }, setL = () => (to == null ? st.l : to), waitC = () => fresh() && !st.l;
    function stepC(one) {
      if (to == null) { if (one && st.l < DMAX) { if (++st.l < DMAX) return true; ended(); return false; } to = lastL(); if (st.l >= to) { st.l = one ? 1 : 0; return true; } }   // after the end: one layer more, or from the start again
      if (++st.l < to) return true;
      to = null; ended(); return false;
    }
    function moveL(v) { runC.stop(); to = null; st.l = v; if (v >= DMAX) ended(); sD.set(v, true); save(); refreshC(); }
    const optC = () => (guessing() ? (st.gq.C % 2 ? { k: 'mix', res: 'prev', al: 0.5 } : { k: 'mix', res: 'input', al: 0.2 }) : { k: st.ck, res: st.res, al: st.al });
    function buildC() {
      const o = optC(); CG = o.k === 'own' ? A.clone(held ? held.G : G) : A.load(o.k); CX = A.featC(CG, o.k === 'own' ? null : A.GRAPHS[o.k].X2);
      const n = CG.pos.length; CS = A.sparse(A.matrix('gcn', n, CG.edges, true)); LIM = A.limit(CG, CX); EIG = A.eigs(CG);
      HA = A.propagate(CS, CX, DMAX, 'none', 0); HB = A.propagate(CS, CX, DMAX, o.res, o.al); EN = { A: HA.map(h => A.energy(CS, h)), B: HB.map(h => A.energy(CS, h)) }; cn = Math.min(cn, n - 1);
    }

    /* ---------- scenarios: ready-made settings, each with a few versions to compare ---------- */
    const curS = () => A.scenario(st.scn), PKEYS = { A: ['gk', 'tg', 'kind', 'self', 'L'], B: ['bk', 'mu', 'sig', 'nl', 'deg'], C: ['ck', 'res', 'al'] };
    const setOf = (s, i) => A.settings(A.scenarioSet(s, i));
    // which version do the settings match? In another part of the lab, or on your own graph, the scenario is over. The seed is free, and so is the layer shown, except where the layer is the idea
    function matchScen() {
      const s = curS(); if (!s || noScen) return;
      if (guessing() || (st.part === 'A' && st.gk === 'own') || (st.part === 'C' && st.ck === 'own')) { dropScen(); return; }
      const m = PG.matchScenario(s, Object.assign({}, st, { tg: G.target, l: setL() }), { set: setOf, data: ['part'], keys: ['part'].concat(PKEYS[st.part], s.key === 'deep' ? ['l'] : []), cur: st.sv });
      if (m == null) dropScen(); else if (m !== st.sv) { st.sv = m; paintScen(); drawCmp(); }
    }
    function dropScen() { clearTimeout(manyT); manyT = 0; st.scn = null; st.sv = -1; stageScen(); if (scBar) scBar.paint(); }
    function leaveScen() { dropScen(); save(); drawAll(); }
    function stageScen() {
      const cls = st.mx === 'classic', on = !!curS() && cls; if (cmp) cmp.wrap.hidden = !on;
      L.stage.classList.toggle('gr-scn', on); L.stage.classList.toggle('gr-tb', cls && st.part === 'B'); grow.stick(cls && !on && st.part !== 'B');
    }
    // keep: link parameters that only change the view or the random start (an open link brings them along)
    function applyScen(key, vi, keep) {
      const s = A.scenario(key); if (!s) return;
      const again = st.scn === key, set = A.scenarioSet(s, vi); if (keep) ['l', 'sd'].forEach(k => { if (keep[k] != null) set[k] = keep[k]; });
      const n = A.settings(set), old = st.part; if (again && !(keep && keep.sd != null)) n.sd = st.sd;
      stopAll(); noScen = true;
      if (guessing()) { leaveGuess(); st.mx = 'classic'; modeBar.set('classic'); D = null; }
      insp.pin(null); if (!again) anew();                       // unpin first: it redraws the stage, which is still the old part's
      Object.assign(st, n, { scn: key, sv: vi, rev: -1 }); to = fresh() ? st.l || DMAX : null;
      if (st.part === 'A') { G = A.load(st.gk); base = st.gk; undo = []; from = -1; was = null; G.target = kc = st.tg; restA(); say(''); }
      else if (st.part === 'B') buildB(!fresh()); else buildC();
      sMu.set(st.mu, true); selBK.set(st.bk, true); sDeg.set(st.deg, true); sSg.set(st.sig, true); sNl.set(st.nl, true); selCG.set(st.ck, true); sD.set(st.l, true);
      noScen = false; show(); if (!again || old !== st.part || !cv.length || L.stage.classList.contains('gr-mix') !== (st.mx !== 'classic')) buildStage(); else stageScen();
      save(); refresh(); paintDiag(); runMany(); paintScen(); drawCmp();
    }
    // Part B: both networks on the graphs 1 to A.MANY of every version, in small pieces so the page stays alive. The MLP never sees the edges, so its result holds for every mixing and degree
    const MANY = {}, MLPS = {}, manyKey = o => [o.bk, o.sig, o.nl, o.deg, o.mu].join('|'), many = o => MANY[manyKey(o)] || (MANY[manyKey(o)] = { g: [], m: [] });
    function runMany() {
      clearTimeout(manyT); manyT = 0; const s = curS(); if (!s || s.pic !== 'many' || fresh()) return;
      const O = s.variants.map((_, i) => setOf(s, i)), order = [st.sv].concat(O.map((_, i) => i).filter(i => i !== st.sv)).filter(i => i >= 0);
      const go = () => {
        manyT = 0; if (dead || curS() !== s) return;
        const t0 = performance.now(); let left = true;
        while (performance.now() - t0 < 24) {
          const i = order.find(k => many(O[k]).g.length < A.MANY); if (i == null) { left = false; break; }
          const o = O[i], q = many(o), sd = q.g.length + 1, mk = [o.bk, o.sig, o.nl, sd].join('|'), r = A.sweepOne({ kind: o.bk, sig: o.sig, nl: o.nl, deg: o.deg }, o.mu, sd, MLPS[mk]);
          MLPS[mk] = r.mlp; q.g.push(r.gcn); q.m.push(r.mlp);
        }
        paintScen(); drawCmp(); if (left) manyT = setTimeout(go, 0);
      };
      manyT = setTimeout(go, 20);
    }
    // Part A: every node after each layer; Part C: features and energies of A (and B) by layer
    const seriesA = o => { const g = A.load(o.gk); return A.layers(A.matrix(o.kind, g.pos.length, g.edges, o.self), g.x, o.L); };
    const DEEP = {}, deepOf = o => { const k = [o.ck, o.res, o.al].join('|'); if (DEEP[k]) return DEEP[k]; const g = A.load(o.ck), X = A.featC(g, A.GRAPHS[o.ck].X2), S = A.sparse(A.matrix('gcn', g.pos.length, g.edges, true)), a = A.propagate(S, X, DMAX, 'none', 0), b = A.propagate(S, X, DMAX, o.res, o.al); return (DEEP[k] = { g, X, a, b, eA: a.map(h => A.energy(S, h)), eB: b.map(h => A.energy(S, h)) }); };
    function resultTxt(s, i) {
      if (fresh()) return s.pic === 'many' ? 'not trained yet' : 'not run yet';
      const o = setOf(s, i);
      if (s.pic === 'value') { const h = seriesA(o).map(q => q[o.tg]); return s.key === 'reach' ? `from layer ${h.findIndex(v => v !== 0)}` : s.key === 'loops' ? `${F(h[5], 2)}, ${F(h[6], 2)}` : `hub ${F(h[1], 3)}`; }
      if (s.pic === 'many') { const q = many(o); return q.g.length < A.MANY ? 'training…' : `A ${pct(mean(q.g))} B ${pct(mean(q.m))}`; }
      const q = deepOf(o); return s.pic === 'arrows' ? `cosine ${F(A.meanCos(q.a[o.l]), 2)}` : `${s.two ? 'B' : 'A'} ${sci((s.two ? q.eB : q.eA)[o.l])}`;
    }
    function paintScen() { if (!scBar) return; scBar.paint(); const s = curS(); if (s) scBar.results(i => resultTxt(s, i)); }
    function buildScen() {
      scBar = PG.scenarios(body, {
        list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: (k, i) => applyScen(k, i), leave: leaveScen,
        free: ['Every setting is yours. Or pick a scenario: it sets up one idea, with two to four versions side by side.', 'Press Play or Train: then the results of all versions appear below their names and in the pictures.'],
        changed: 'You changed a setting. Compare with the versions above, or click one to go back to it.'
      });
      scBar.el.classList.add('gr-scnbar');
    }

    // shrink factor of B when it adds back the last layer: every eigenvalue λ below 1 becomes (1 − α) λ + α
    const rateB = () => { const a = optC().al, v = EIG.values.filter(x => x < 1 - 1e-9); return v.length ? Math.max(...v.map(x => Math.abs((1 - a) * x + a))) : 0; };

    /* ---------- layout and rail ---------- */
    const L = PG.layout(body), grow = PG.grow(body, { stick: st.mx === 'classic' }), modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    body.classList.add('gr-lab');
    const gPart = PG.ui.group(L.rail, 'Part', { lead: true });
    const segPart = PG.ui.seg(gPart, { label: '', value: st.part, options: [['A', 'A · Message passing', 'One node adds up messages from its neighbors'], ['B', 'B · Train a classifier', 'A network that sees the edges against one that does not'], ['C', 'C · Too deep', 'What many layers do to the features']], onChange: v => setPart(v) });
    const partNote = PG.ui.note(gPart, '', 'gr-n2');
    const guard = f => () => { if (hide()) { guessNudge(); return false; } return f(); };
    const seen = () => !!L.stage.offsetParent;

    /* Part A */
    const gRunA = PG.ui.group(L.rail, 'Run · send the messages', { run: true });
    const runA = PG.runner(gRunA, { speeds: [['Slow', 1], ['Normal', 2], ['Fast', 6]], speed: 1, visible: seen,
      step: guard(() => stepA(!runA.playing())), reset: () => { blank(); startA(); }, toEnd: guard(() => { ly = st.L - 1; opened = false; was = null; calcA(); ph = K() + 1; }),
      draw: () => { if (doneA()) ended(); refreshA(); if (guessing() && doneA()) reveal(); } });
    const metA = PG.ui.metrics(gRunA, ['Sum so far', 'Weights add to']);
    const gAgg = PG.ui.group(L.rail, 'Aggregation');
    const segK = PG.ui.seg(gAgg, { label: 'How neighbors are combined', value: st.kind, options: [['gcn', 'GCN', 'Graph convolutional network: divide by the square roots of both degrees'], ['mean', 'Mean', 'Plain average over the node and its neighbors'], ['sage', 'GraphSAGE', 'Half the node itself, half the mean of its neighbors']], onChange: v => { st.kind = v; anew(); aggChanged(); } });
    const noteK = PG.ui.note(gAgg, '', 'gr-n3');
    const chkS = PG.ui.check(gAgg, { label: 'Self-loops (A + I): count the node itself', value: st.self, onChange: v => { st.self = v; aggChanged(); } });
    const sL = PG.ui.slider(gAgg, { label: 'Layers to run', min: 1, max: LMAX, value: st.L, onInput: v => { runA.stop(); st.L = v; restA(); save(); refreshA(); } });
    function aggChanged() { runA.stop(); was = null; restA(); insp.pin(null); syncA(); save(); refreshA(); }
    const gGr = PG.ui.group(L.rail, 'Graph (made up)');
    const selG = PG.ui.select(gGr, { label: 'Start from', value: st.gk, options: GK.map(k => [k, A.GRAPHS[k].name]).concat([['own', 'Edited graph']]), onChange: v => { if (v !== 'own') { undo = []; loadG(v); say(''); } } });
    let sliding = false;
    const sV = PG.ui.slider(gGr, { label: 'Value of the target node', min: -A.VMAX, max: A.VMAX, step: 0.1, value: 0, fmt: v => F(v, 1), onInput: v => { if (!sliding) { remember(); sliding = true; } runA.stop(); G.x[G.target] = tenth(v); st.gk = 'own'; was = null; restA(); selG.set('own', true); btnU.disabled = false; refreshA(); }, onChange: () => { sliding = false; syncA(); save(); } });
    PG.ui.note(gGr, 'Edit the graph with the tools above the picture.');

    /* Part B */
    const gRunB = PG.ui.group(L.rail, 'Run · train both networks', { run: true });
    const runB = PG.runner(gRunB, { playLabel: 'Train', stepLabel: '10 epochs', speeds: [['Slow', 0.25], ['Normal', 1], ['Fast', 3]], speed: 1, visible: seen,
      step: guard(() => { if (doneB()) TR = A.newPair(D, optB().seed); const k = runB.playing() ? 1 : 10; for (let i = 0; i < k && !doneB(); i++) A.stepPair(TR); return !doneB(); }),
      reset: () => { blank(); TR = A.newPair(D, optB().seed); }, toEnd: guard(() => { if (doneB()) TR = A.newPair(D, optB().seed); while (!doneB()) A.stepPair(TR); }),
      draw: () => { if (doneB()) ended(); refreshB(); if (guessing() && doneB()) reveal(); } });
    const tabB = PG.el(gRunB, 'div', 'pg-abt');
    const gBA = PG.ui.group(L.rail, 'GCN · sees the edges', { ab: 'A', color: 'blue' }), noteBA = PG.ui.note(gBA, '');
    const gBB = PG.ui.group(L.rail, 'MLP · edge-blind', { ab: 'B', color: 'purple' }), noteBB = PG.ui.note(gBB, '');
    const gGB = PG.ui.group(L.rail, 'Graph (made up)');
    const changedB = () => { buildB(!fresh()); insp.pin(null); save(); refreshB(); startSweep(); };
    const sMu = PG.ui.slider(gGB, { label: 'Mixing: edges between classes', min: 0, max: 10, value: 0, map: v => v / 10, unmap: v => Math.round(10 * v), fmt: pct, onInput: v => { st.mu = v; changedB(); } });
    const noteMu = PG.ui.note(gGB, '', 'gr-n2');
    const selBK = PG.ui.select(gGB, { label: 'Kind', value: st.bk, options: BK.map(k => [k, A.BKINDS[k].name]), onChange: v => { st.bk = v; anew(); changedB(); } });
    const sDeg = PG.ui.slider(gGB, { label: 'Edges per node (average)', min: 2, max: 8, value: st.deg, onInput: v => { st.deg = v; changedB(); } });
    PG.ui.buttons(gGB, [{ label: 'New graph', title: 'Draw new features, edges, labeled nodes and starting weights', onClick: () => { st.sd = st.sd % 999 + 1; anew(); changedB(); } }]);
    const gFB = PG.ui.group(L.rail, 'Features and labels');
    const sSg = PG.ui.slider(gFB, { label: 'Feature signal', min: 0, max: 2, step: 0.1, value: st.sig, fmt: v => v.toFixed(1), onInput: v => { st.sig = tenth(v); changedB(); } });
    const sNl = PG.ui.slider(gFB, { label: 'Labeled nodes per class', min: 1, max: 10, value: st.nl, onInput: v => { st.nl = v; changedB(); } });
    PG.ui.note(gFB, 'Distance of each class center from 0, in units of the noise. At 0 the features say nothing.');
    const gSw = PG.ui.group(L.rail, 'Many graphs, every mixing');
    const noteSw = PG.ui.note(gSw, '', 'gr-n3');
    const btnSw = PG.ui.buttons(gSw, [{ label: `${SEEDS} more graphs`, title: 'Train both networks on more made-up graphs at every mixing', onClick: () => startSweep(true) }]).btns[0];

    /* Part C */
    const gRunC = PG.ui.group(L.rail, 'Run · layer by layer', { run: true });
    const runC = PG.runner(gRunC, { stepLabel: 'Next layer', speeds: [['Slow', 0.03], ['Normal', 0.08], ['Fast', 0.3]], speed: 1, visible: seen,
      step: guard(() => stepC(!runC.playing())), reset: () => { blank(); to = lastL(); st.l = 0; }, toEnd: guard(() => { st.l = to || lastL(); to = null; ended(); }),
      draw: () => { sD.set(st.l, true); save(); refreshC(); if (guessing() && st.l >= DMAX) reveal(); } });
    const metC = PG.ui.metrics(gRunC, ['Energy A', 'Energy B']);
    const sD = PG.ui.slider(gRunC, { label: 'Layers l', min: 0, max: DMAX, value: st.l, onInput: v => { if (hide()) { sD.set(st.l, true); guessNudge(); return; } moveL(v); } });
    const gCA = PG.ui.group(L.rail, 'Plain stacking', { ab: 'A', color: 'blue' }), noteCA = PG.ui.note(gCA, '');
    const gCB = PG.ui.group(L.rail, 'Residual connection', { ab: 'B', color: 'purple' });
    const changedC = () => { buildC(); save(); refreshC(); };
    const segR = PG.ui.seg(gCB, { label: 'What each layer adds back', value: st.res, options: [['input', 'The input X', 'H = (1 − α) Â H + α X'], ['prev', 'The last layer', 'H = (1 − α) Â H + α H']], onChange: v => { st.res = v; changedC(); } });
    const sAl = PG.ui.slider(gCB, { label: 'Share added back α', min: 0, max: 0.9, step: 0.05, value: st.al, fmt: v => v.toFixed(2), onInput: v => { st.al = Math.round(20 * v) / 20; changedC(); } });
    const noteCB = PG.ui.note(gCB, '', 'gr-n3');
    const gGC = PG.ui.group(L.rail, 'Graph (made up)');
    const selCG = PG.ui.select(gGC, { label: 'Graph', value: st.ck, options: GK.map(k => [k, A.GRAPHS[k].name]).concat([['own', 'The graph of Part A']]), onChange: v => { st.ck = v; insp.pin(null); anew(); settle(); save(); refreshC(); } });
    const noteGC = PG.ui.note(gGC, '', 'gr-n3');
    const groups = { A: [gRunA, gAgg, gGr], B: [gRunB, gBA, gBB, gGB, gFB, gSw], C: [gRunC, gCA, gCB, gGC] };
    const hidden = [gAgg, gGr, gGB, gFB, gSw, gGC];              // a guessing round sets these itself

    /* ---------- stage ---------- */
    let cv = [], diag = null, offs = [], sayEl = null, segT = null, btnU = document.createElement('button');
    const say = t => { sayT = t; if (sayEl) sayEl.innerHTML = t || TOOLS[st.tool]; };
    const TOOLS = {
      sel: 'Click a node to make it the target; drag to move it.', edge: 'Click two nodes, or drag from one to the other: adds the edge, or removes it.',
      add: 'Click an empty place to add a node with value 1.', del: 'Click a node or an edge to remove it.'
    };
    function buildStage() {
      offs.forEach(f => f()); offs = []; L.stage.innerHTML = ''; sayEl = null;
      const cls = st.mx === 'classic', c = (label, o) => { const x = PG.canvas(L.stage, Object.assign({ label }, o)); cv.push(x); };
      L.stage.className = 'pg-stage ' + (cls ? (st.part === 'A' ? 'gr-a' : 'gr-bc') : 'gr-mix' + (guessing() ? ' gr-g' : '') + (st.part === 'A' ? ' gr-ma' : ''));
      cv = []; cmp = null;
      if (cls) {                                                   // the versions of a scenario side by side, hidden in free play
        const q = cmp = PG.canvas(L.stage, { label: 'The versions of the scenario side by side', cls: 'gr-cmp' }), k = e => { const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key], s = curS(); if (!d || !s) return; e.preventDefault(); applyScen(s.key, M.clamp(Math.max(0, st.sv) + d, 0, s.variants.length - 1)); };
        offs.push(PG.pointer(q.el, { hover: () => {}, leave: () => {}, click: p => { const i = (q.map || []).findIndex(b => p.x >= b.x && p.x < b.x + b.w && p.y >= b.y && p.y < b.y + b.h); if (i >= 0 && i !== st.sv) applyScen(st.scn, i); } }));
        q.el.addEventListener('keydown', k); offs.push(() => q.el.removeEventListener('keydown', k));
      }
      if (st.part === 'A') {
        if (cls) {
          const bar = PG.el(L.stage, 'div', 'gr-tools');
          segT = PG.ui.seg(bar, { label: '', value: st.tool, options: [['sel', 'Select'], ['edge', 'Edge'], ['add', 'Add node'], ['del', 'Remove']], onChange: v => { st.tool = v; from = -1; rub = null; say(''); drawAll(); } });
          segT.el.querySelector('[role=radiogroup]').setAttribute('aria-label', 'Editing tool');
          const b = PG.ui.buttons(bar, [{ label: 'Undo', onClick: () => doUndo() }, { label: 'Reset graph', title: 'Back to the graph you started from', onClick: () => { undo = []; loadG(base); say('<b>Graph reset.</b>'); } }]).btns;
          btnU = b[0]; btnU.disabled = !undo.length;
          sayEl = PG.el(bar, 'div', 'gr-say'); sayEl.setAttribute('aria-live', 'polite'); say(sayT);
        }
        c('Graph', { drag: true, cls: cls ? 'gr-wide' : '' }); c('The sum of the messages', { cls: 'gr-low' }); if (cls) c('The weights as a matrix', { cls: 'gr-low' });
      } else {
        c(st.part === 'B' ? 'Predictions of the graph network' : 'Plain stacking'); c(st.part === 'B' ? 'Predictions of the edge-blind network' : 'With a residual connection');
        if (cls && st.part === 'C') { c('Energy per layer', { cls: 'gr-low' }); c('Feature 1 against the root of the degree', { cls: 'gr-low' }); }
        if (cls && st.part === 'B') { c('Test accuracy by epoch', { cls: 'gr-low' }); c('Training loss by epoch', { cls: 'gr-low' }); c('Accuracy against mixing', { cls: 'gr-low gr-wide' }); cv = [cv[0], cv[1], cv[2], cv[4], cv[3]]; }   // 2 accuracy, 3 mixing, 4 loss
      }
      stageScen();
      diag = null;
      if (!cls) { diag = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => { if (st.mx === 'pipe') insp.hover(id && id.startsWith('gr') ? { kind: 'box', id: id.slice(2) } : null); } }); diag.addEventListener('click', onPanelBtn); }
      cv.forEach((q, j) => {
        const h = { hover: p => { insp.hover(pick(j, p)); drawAll(); }, leave: () => { insp.hover(null); drawAll(); }, click: p => onClick(j, p) };
        if (st.part === 'A' && j === 0 && cls) Object.assign(h, { down: p => downA(p), drag: p => dragA(p), up: p => upA(p) });
        offs.push(PG.pointer(q.el, h));
        PG.keys(q.el);
        const k = e => onKey(j, e), f = () => drawAll(); q.el.addEventListener('keydown', k); q.el.addEventListener('focus', f); q.el.addEventListener('blur', f);
        offs.push(() => { q.el.removeEventListener('keydown', k); q.el.removeEventListener('focus', f); q.el.removeEventListener('blur', f); });
      });
    }
    function doUndo() { if (!undo.length) return; const u = JSON.parse(undo.pop()); runA.stop(); G = u.G; st.gk = u.gk; base = u.base; from = -1; was = null; kc = G.target; restA(); insp.pin(null); say('<b>Undone.</b>'); syncA(); save(); refreshA(); }
    /* editing with the pointer: a press on a node starts a drag (Select moves it, Edge draws a line) */
    function downA(p) { const i = nodeAt(p); moving = false; if (i < 0 || st.tool === 'add' || st.tool === 'del') return false; dragI = i; return true; }
    let dragI = -1;
    function dragA(p) {
      if (dragI < 0) return; const m = cv[0].map;
      if (st.tool === 'edge') { rub = { i: dragI, x: p.x, y: p.y }; drawAll(); return; }
      if (!moving) { remember(); moving = true; runA.stop(); }
      G.pos[dragI] = [M.clamp(m.ix(p.x), 0, 1), M.clamp(m.iy(p.y), 0, 1)]; drawAll();
    }
    function upA(p) {
      const i = dragI; dragI = -1;
      if (moving) { moving = false; st.gk = 'own'; say(`<b>Node ${i + 1} moved.</b> Its place changes nothing in the math: only the edges count.`); syncA(); save(); drawAll(); }
      if (rub) { rub = null; const j = nodeAt(p); if (j >= 0 && j !== i) toggle(i, j); else drawAll(); }
    }
    function onClick(j, p) {
      const s = pick(j, p);
      if (st.part === 'A' && j === 0 && st.mx === 'classic' && st.tool !== 'sel') {
        const i = nodeAt(p), m = cv[0].map;
        if (st.tool === 'add') { if (i < 0) addAt([M.clamp(m.ix(p.x), 0, 1), M.clamp(m.iy(p.y), 0, 1)]); return; }
        if (st.tool === 'del') { if (i >= 0) removeAt(i); else if (s && s.kind === 'edge') toggle(s.u, s.v); return; }
        if (i >= 0) pickEnd(i); else { from = -1; say(''); drawAll(); }
        return;
      }
      if (hide()) return;
      if (s && s.kind === 'node' && s.i !== G.target && !guessing()) { setTarget(s.i, true); return; }
      if (s && s.kind === 'bnode') bn = s.i; if (s && s.kind === 'cnode') cn = s.i;
      insp.toggle(s); paintDiag(); drawAll();
    }
    function pickEnd(i) { if (from < 0) { from = i; say(`<b>Node ${i + 1}</b> chosen. Now the other end.`); drawAll(); } else if (from === i) { from = -1; say(''); drawAll(); } else toggle(from, i); }
    const DIR = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    const nextIn = (pos, i, d) => { let best = i, bs = Infinity; pos.forEach((p, j) => { if (j === i) return; const dx = p[0] - pos[i][0], dy = p[1] - pos[i][1], al = dx * d[0] + dy * d[1], off = Math.abs(dx * d[1]) + Math.abs(dy * d[0]); if (al > 1e-6 && al + 2 * off < bs) { bs = al + 2 * off; best = j; } }); return best; };
    function onKey(j, e) {
      const d = DIR[e.key], go = e.key === 'Enter' || e.key === ' ';
      if (st.part === 'A' && j === 0 && (e.key === 'Delete' || e.key === 'Backspace') && st.mx === 'classic') { e.preventDefault(); removeAt(kc); return; }
      if (!d && !go) return; e.preventDefault(); if (hide()) { guessNudge(); return; }
      const a = insp.pinned, dd = d ? d[0] - d[1] : 0, move = (cur, lo, hi) => Math.max(lo, Math.min(hi, cur + dd));
      if (st.part === 'A') {
        if (j === 0) {
          if (d && e.shiftKey && st.mx === 'classic') { remember(); st.gk = 'own'; G.pos[kc] = [M.clamp(G.pos[kc][0] + 0.03 * d[0], 0, 1), M.clamp(G.pos[kc][1] + 0.05 * d[1], 0, 1)]; syncA(); save(); }
          else if (d) { kc = nextIn(G.pos, kc, d); if (st.tool === 'sel') insp.pin({ kind: 'node', id: 'n' + kc, i: kc }); }
          else if (st.mx === 'classic' && st.tool === 'edge') { pickEnd(kc); return; }
          else if (st.mx === 'classic' && st.tool === 'add') { addAt(A.freeSpot(G)); return; }
          else if (st.mx === 'classic' && st.tool === 'del') { removeAt(kc); return; }
          else if (!guessing()) { setTarget(kc, true); return; }
        } else if (j === 1) { let at = a && a.kind === 'msg' ? msg.list.findIndex(q => q.j === a.j) : a && a.kind === 'sum' ? K() : -1; at = M.clamp(at + (d ? d[0] + d[1] : 0), 0, K()); insp.pin(at === K() ? { kind: 'sum', id: 's' } : { kind: 'msg', id: 'm' + msg.list[at].j, j: msg.list[at].j }); }
        else { const n = G.pos.length; let i = a && a.kind === 'cell' ? a.i : G.target, k = a && a.kind === 'cell' ? a.j : G.target; if (d) { i = M.clamp(i + d[1], 0, n - 1); k = M.clamp(k + d[0], 0, n - 1); } insp.pin({ kind: 'cell', id: i + '-' + k, i, j: k }); }
      } else if (st.part === 'B') {
        if (j < 2) { if (d) bn = nextIn(D.pos, bn, d); insp.pin({ kind: 'bnode', id: 'b' + bn, i: bn }); paintDiag(); }
        else if (j === 2 || j === 4) { const ep = move(a && a.kind === 'epoch' ? a.e : A.epoch(TR), 0, A.epoch(TR)); insp.pin({ kind: 'epoch', id: 'e' + ep, e: ep }); }
        else { const k = move(a && a.kind === 'mixing' ? a.k : Math.round(10 * st.mu), 0, 10); insp.pin({ kind: 'mixing', id: 'x' + k, k }); }
      } else if (j < 2) { if (d) cn = nextIn(CG.pos, cn, d); insp.pin({ kind: 'cnode', id: 'c' + cn, i: cn }); paintDiag(); }
      else if (j === 2) { if (d) moveL(move(st.l, 0, DMAX)); insp.pin({ kind: 'energy', id: 'E' }); }
      else { cn = move(cn, 0, CG.pos.length - 1); insp.pin({ kind: 'cnode', id: 'c' + cn, i: cn }); }
      drawAll();
    }

    /* ---------- drawing helpers ---------- */
    const focused = j => cv[j] && document.activeElement === cv[j].el && cv[j].el.matches(':focus-visible');
    const line = (ctx, x0, y0, x1, y1, col, lw, dash) => { ctx.save(); ctx.setLineDash(dash || []); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); ctx.restore(); };
    const path = (ctx, pts, col, lw, dash) => { ctx.save(); ctx.setLineDash(dash || []); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.stroke(); ctx.restore(); };
    const ring = (ctx, x, y, r, col, lw, dash) => { ctx.save(); ctx.setLineDash(dash || []); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.stroke(); ctx.restore(); };
    const box = (ctx, x, y, w, h, r) => { ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, w, h, r); else ctx.rect(x, y, w, h); };   // a path with round corners
    function pill(ctx, C, t, x, y, col, o) {   // a small label with a colored edge, kept inside the canvas
      o = o || {}; ctx.font = `700 ${o.size || 11}px ${C.mono}`; const w = ctx.measureText(t).width + 10, h = (o.size || 11) + (o.sub ? 21 : 7);
      x = Math.max(w / 2 + 2, Math.min((o.W || 1e9) - w / 2 - 2, x)); if (o.H) y = Math.max(h / 2 + 24, Math.min(o.H - h / 2 - 2, y));
      box(ctx, x - w / 2, y - h / 2, w, h, 4); ctx.fillStyle = o.fill ? col : C.surface; ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.stroke();
      PG.text(ctx, t, x, y + (o.sub ? -6.5 : 0.5), { C, size: o.size || 11, bold: true, mono: true, align: 'center', color: o.fill ? C.surface : C.ink });
      if (o.sub) PG.text(ctx, o.sub, x, y + 7.5, { C, size: 11, align: 'center', color: C.ink2 });
    }
    const paintVal = (C, v) => PG.mix(C.surface, v < 0 ? C.blue : C.orange, 0.12 + 0.5 * Math.min(1, Math.abs(v) / A.VMAX));
    function hatch(ctx, x, y, w, h, col) { ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip(); ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.beginPath(); for (let q = x - h; q < x + w; q += 5) { ctx.moveTo(q, y + h); ctx.lineTo(q + h, y); } ctx.stroke(); ctx.restore(); }
    function drawAll() {
      if (!cv.length) return;
      if (st.part === 'A') { if (msg) { drawGraph(); drawLedger(); if (cv[2]) drawMatrix(); } }
      else if (st.part === 'B') { if (TR) { drawNet(0); drawNet(1); if (cv[2]) { drawCurves(2); drawCurves(4); drawSweep(); } } }
      else if (HA.length) { drawArrows(0); drawArrows(1); if (cv[2]) { drawEnergy(); drawRoot(); } }
      drawCmp();
    }

    /* ---------- the versions of a scenario side by side: the same axes for all, the chosen one outlined ---------- */
    function drawCmp() {
      const s = curS(), c = cmp; if (!s || !c || !c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), V = s.variants, O = V.map((_, i) => setOf(s, i)), narrow = w < 560, cols = narrow ? Math.min(2, V.length) : V.length, rows = Math.ceil(V.length / cols);
      ctx.clearRect(0, 0, w, h);
      const axis = s.pic === 'arrows' ? 4 : 44, gx = narrow ? 8 : 12, top = 21, pw = (w - axis - 8 - gx * (cols - 1)) / cols, ph = (h - top - 6) / rows, tick = (t, x, y, al) => PG.text(ctx, t, x, y, { C, size: 11, align: al || 'center', color: C.ink2 });
      const heads = { value: ['Value of every node after each layer (thick line: the target)', 'Value after each layer, thick: target'], many: [`Test accuracy on ${A.MANY} graphs, one dot each; the bar is the mean, the ring the graph below`, `Test accuracy, ${A.MANY} graphs; bar: mean`], arrows: ['The arrows of A after so many layers (dashed: the start)', 'Arrows of A (dashed: the start)'], energy: ['Energy after each layer, on a log scale', 'Energy after each layer, log scale'] }[s.pic];
      ctx.font = `700 12px ${C.font}`; PG.text(ctx, ctx.measureText(heads[0]).width > w - 16 ? heads[1] : heads[0], 8, 11, { C, size: 12, bold: true });
      const SA = s.pic === 'value' ? O.map(seriesA) : null, all = SA ? SA.flat(2) : [], lo = SA ? Math.min(...all) : 0, hi = SA ? Math.max(...all) : 1;
      c.map = V.map((v, i) => {
        const col = i % cols, row = Math.floor(i / cols), x = axis + col * (pw + gx), y = top + row * ph, on = i === st.sv, hue = C[PG.SCN_COL[i]], o = O[i], b = { l: x + 6, r: x + pw - 8, t: y + 46, b: y + ph - 24 }, hy = b.b - b.t;
        box(ctx, x - 3, y, pw + 4, ph - 3, 7); ctx.fillStyle = PG.rgba(hue, on ? 0.1 : 0.03); ctx.fill(); ctx.strokeStyle = on ? hue : C.line; ctx.lineWidth = on ? 2 : 1; ctx.stroke();
        ctx.fillStyle = hue; ctx.fillRect(x + 4, y + 7, 4, 13); PG.text(ctx, v.name, x + 13, y + 14, { C, size: 12.5, bold: true });
        if (fresh()) { PG.text(ctx, resultTxt(s, i), x + pw / 2, (b.t + b.b) / 2, { C, size: 12, align: 'center', color: C.ink2 }); return { x, y, w: pw, h: ph }; }
        const grid = (Y, L) => L.forEach(([q, t]) => { line(ctx, b.l, Y(q), b.r, Y(q), PG.rgba(C.line, 0.9), 1); if (!col) tick(t, axis - 7, Y(q), 'right'); });
        // up to two results under the name, each with its marker
        const two = L => { let q = x + 8; L.forEach(([t, cl, m]) => { PG.marker(ctx, q, y + 32, 4, m, cl); PG.text(ctx, t, q + 8, y + 32, { C, size: 11.5, bold: true, color: cl }); ctx.font = `700 11.5px ${C.font}`; q += ctx.measureText(t).width + 22; }); };
        if (s.pic === 'value') {
          const S = SA[i], Lm = S.length - 1, X = l => b.l + 5 + (b.r - b.l - 10) * l / Lm, Y = q => b.b - hy * (q - lo) / (hi - lo || 1), step = hi - lo > 1.6 && hy < 90 ? 1 : 0.5, L = []; for (let q = Math.ceil(lo / step) * step; q <= hi + 1e-9; q += step) L.push([q, F(q, step < 1 ? 1 : 0)]);
          grid(Y, L); for (let l = 0; l <= Lm; l++) tick(String(l), X(l), b.b + 11);
          S[0].forEach((_, j) => { if (j !== o.tg) path(ctx, S.map((q, l) => [X(l), Y(q[j])]), PG.rgba(C.slate, 0.55), 1.3); });
          path(ctx, S.map((q, l) => [X(l), Y(q[o.tg])]), C.teal, 2.8); S.forEach((q, l) => PG.marker(ctx, X(l), Y(q[o.tg]), 3.8, 0, C.teal, C.surface, 1));
          const first = S.findIndex(q => q[o.tg] !== 0); if (s.key === 'reach') { line(ctx, X(first), b.t, X(first), b.b, C.gold, 2, [4, 3]); PG.marker(ctx, X(first), Y(S[first][o.tg]), 5.5, 0, C.gold, C.ink, 1.5); }
          two([[s.key === 'reach' ? `arrives in layer ${first}` : s.key === 'loops' ? `layers 5, 6: ${F(S[5][o.tg], 2)}, ${F(S[6][o.tg], 2)}` : `layer 1: ${F(S[1][o.tg], 3)}`, C.teal, 0]]);
        } else if (s.pic === 'many') {
          const q = many(o), y0 = 0.15, Y = p => b.b + 10 - (hy + 10) * (Math.max(y0, p) - y0) / (1 - y0), K0 = A.BKINDS[o.bk].K; grid(Y, [[0.25, '25%'], [0.5, '50%'], [0.75, '75%'], [1, '100%']]);
          line(ctx, b.l, Y(1 / K0), b.r, Y(1 / K0), C.ink2, 1.3, [2, 4]);
          [['g', C.blue, 0], ['m', C.purple, 1]].forEach(([k, cl, m]) => {
            const x0 = b.l + (b.r - b.l) * (m ? 0.74 : 0.26), sp = Math.min(30, 0.2 * (b.r - b.l)); q[k].forEach((p, sd) => { const px = x0 + sp * (((sd * 7) % A.MANY) / (A.MANY - 1) * 2 - 1); PG.marker(ctx, px, Y(p), 3.1, m, PG.rgba(cl, 0.6)); if (sd + 1 === st.sd) ring(ctx, px, Y(p), 6, C.ink, 1.5); });
            if (q[k].length) line(ctx, x0 - sp - 5, Y(mean(q[k])), x0 + sp + 5, Y(mean(q[k])), cl, 3.4);
          });
          if (q.g.length) two([[`A ${pct(mean(q.g))}`, C.blue, 0], [`B ${pct(mean(q.m))}`, C.purple, 1]]); if (q.g.length < A.MANY) tick(`${q.g.length} of ${A.MANY}`, (b.l + b.r) / 2, b.b + 1);
        } else {
          const q = deepOf(o);
          if (s.pic === 'arrows') {
            const B = { l: x + 16, r: x + pw - 34, t: y + 66, b: y + ph - 18 }, H = q.a[o.l], P = q.g.pos.map(p => [B.l + (B.r - B.l) * p[0], B.t + (B.b - B.t) * p[1]]), k = 27 / Math.max(...q.X.map(r => Math.hypot(...r)));
            q.g.edges.forEach(([u, z]) => line(ctx, ...P[u], ...P[z], PG.rgba(C.slate, 0.4), 1.2));
            P.forEach(([px, py], j) => { line(ctx, px, py, px + k * q.X[j][0], py - k * q.X[j][1], PG.rgba(C.slate, 0.8), 1.3, [3, 3]); PG.arrow(ctx, px, py, px + k * H[j][0], py - k * H[j][1], { color: C.blue, lw: 2.6, head: 8 }); PG.marker(ctx, px, py, 3, 0, C.surface, C.slate, 1.5); });
            two([[`mean cosine ${F(A.meanCos(H), 2)}`, C.blue, 0]]);
          } else {
            const X = l => b.l + (b.r - b.l) * l / DMAX, lg = e => (e > 0 ? Math.max(LO, Math.log10(e)) : LO), Y = e => b.t + hy * Math.min(0, lg(e)) / LO; grid(Y, [[1, '1'], [1e-4, '10⁻⁴'], [1e-8, '≤10⁻⁸']]); [0, 16, 32].forEach((l, j) => tick(String(l), X(l), b.b + 11, ['left', 'center', 'right'][j]));
            if (s.two) path(ctx, q.eB.map((e, l) => [X(l), Y(e)]), C.purple, 2.6, [7, 4]); path(ctx, q.eA.map((e, l) => [X(l), Y(e)]), C.blue, 2.4);
            line(ctx, X(o.l), b.t, X(o.l), b.b, C.gold, 2.4); PG.marker(ctx, X(o.l), Y(q.eA[o.l]), 4.6, 0, C.blue, C.surface, 1.3); if (s.two) PG.marker(ctx, X(o.l), Y(q.eB[o.l]), 4.6, 1, C.purple, C.surface, 1.3);
            two(s.two ? [[`B ${sci(q.eB[o.l])}`, C.purple, 1]] : [[`layer ${o.l}: ${sci(q.eA[o.l])}`, C.blue, 0]]);
          }
        }
        return { x, y, w: pw, h: ph };
      });
      c.el.setAttribute('aria-label', `The versions of “${s.name}” side by side: ${V.map((v, i) => `${v.name}: ${resultTxt(s, i)}`).join('; ')}. Left and right choose a version.`);
    }

    /* ---------- Part A: drawing ---------- */
    function drawGraph() {
      const c = cv[0]; if (!c.visible()) return;
      { const C = PG.col(), nd = (col, t) => ({ s: 0, r: 5.6, fill: PG.mix(C.surface, col, 0.5), stroke: col, lw: 1.6, t }); PG.key(c).set([nd(C.orange, 'positive value'), nd(C.blue, 'negative value'), { s: 'ring', stroke: C.gold, lw: 3, t: 'target node' }, { s: 'l', stroke: C.slate, lw: 2.4, dash: '4 3', t: 'message to come' }, { s: 'l', stroke: C.teal, lw: 3.6, t: 'message arrived' }]); }
      const { ctx, w, h } = c.fit(), C = PG.col(), n = G.pos.length, t = G.target, hd = hide(), sel = insp.active();
      ctx.clearRect(0, 0, w, h);
      const nar = w < 470, r = nar ? 17.5 : Math.max(15, Math.min(21, 0.075 * Math.min(w, 1.4 * h))), px = nar ? 10 : 30, b = { l: r + px, r: w - r - px, t: 30 + r, b: h - r - 20 };   // narrow: numbers instead of "node 4"
      const X = p => b.l + (b.r - b.l) * p[0], Y = p => b.t + (b.b - b.t) * p[1];
      c.map = { r, X, Y, ix: x => (x - b.l) / (b.r - b.l), iy: y => (y - b.t) / (b.b - b.t) };
      const P = G.pos.map(p => [X(p), Y(p)]), got = landed(), fl = ph < K() ? ph - Math.floor(ph) : 0;
      const state = {}; msg.list.forEach((m, k) => (state[m.j] = k < got ? 2 : k === got && fl > 0 ? 1 : 0));
      const hot = (u, v) => sel && ((sel.kind === 'edge' && ((sel.u === u && sel.v === v) || (sel.u === v && sel.v === u))) || (sel.kind === 'msg' && ((u === t && v === sel.j) || (v === t && u === sel.j))) || (sel.kind === 'cell' && ((sel.i === u && sel.j === v) || (sel.i === v && sel.j === u))));
      G.edges.forEach(([u, v]) => {
        const o = u === t ? v : v === t ? u : -1, s = o >= 0 ? state[o] : 0;
        if (hot(u, v)) line(ctx, ...P[u], ...P[v], PG.rgba(C.gold, 0.55), 11);
        line(ctx, ...P[u], ...P[v], o < 0 ? PG.rgba(C.slate, 0.55) : s === 2 ? C.teal : C.slate, o < 0 ? 1.4 : s === 2 ? 4 : 2.4, o >= 0 && s < 2 ? [6, 4] : []);
      });
      if (rub) line(ctx, ...P[rub.i], rub.x, rub.y, C.gold, 3, [6, 4]);
      // the target's own message: a loop on the side with the most room
      let loop = null;
      if (state[t] != null) {
        const nb = A.neighbors(G, t).map(j => Math.atan2(P[j][1] - P[t][1], P[j][0] - P[t][0]));
        const cand = [-90, -45, -135, 0, 180, 45, 135].map(a => a * Math.PI / 180), gap = a => (Math.sin(a) > 0.1 ? 0.5 : 1) * (nb.length ? Math.min(...nb.map(q => Math.abs(Math.atan2(Math.sin(a - q), Math.cos(a - q))))) : 3);   // the name is below the node
        const inside = a => { const x = P[t][0] + 2.6 * r * Math.cos(a), y = P[t][1] + 2.6 * r * Math.sin(a); return x > 34 && x < w - 34 && y > 30 && y < h - 12; };
        const a = cand.filter(inside).sort((p, q) => gap(q) - gap(p))[0] || -Math.PI / 2, lr = 0.72 * r, d = r + 0.45 * lr;
        loop = { x: P[t][0] + d * Math.cos(a), y: P[t][1] + d * Math.sin(a), a, lr };
        ring(ctx, loop.x, loop.y, lr, state[t] === 2 ? C.teal : C.slate, state[t] === 2 ? 4 : 2.4, state[t] === 2 ? [] : [5, 4]);
      }
      // "(target)" is left out when a weight box would cover it: the gold ring and the title say which node it is
      const at = (j, k) => P[j][k] + 0.47 * (P[t][k] - P[j][k]), covered = msg.list.some(m => m.j !== t && Math.abs(at(m.j, 0) - P[t][0]) < 72 && Math.abs(at(m.j, 1) - P[t][1] - r - 14) < 26);
      P.forEach(([x, y], i) => {
        const v = valNow(i);
        if (i === t) ring(ctx, x, y, r + 5, C.gold, 4);
        if (sel && sel.kind === 'node' && sel.i === i) ring(ctx, x, y, r + 9, C.ink, 1.6);
        if (i === from || (focused(0) && i === kc)) ring(ctx, x, y, r + 9, i === from ? C.gold : C.ink, 2, [4, 3]);
        ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.fillStyle = paintVal(C, v); ctx.fill(); ctx.strokeStyle = v < 0 ? C.blue : C.orange; ctx.lineWidth = 1.8; ctx.stroke();
        PG.text(ctx, hd && ly + ph > 0 ? '?' : sgn(v), x, y + 0.5, { C, size: 12, bold: true, align: 'center' });
        PG.text(ctx, nar ? String(i + 1) : i === t && !covered ? `node ${i + 1} (target)` : `node ${i + 1}`, x, y + r + (i === t ? 14 : 11), { C, size: 11, align: 'center', halo: true, color: i === t ? C.ink : C.ink2, bold: i === t });
      });
      // weights on the edges into the target, and the message in flight
      const S = '×', wt = (i, j) => (hd ? '?' : F(Mx[i][j], 3));
      msg.list.forEach((m, k) => {
        const chg = was && Math.abs(was[t][m.j] - m.w) > 1e-12, txt = nar ? wt(t, m.j).replace(/^0/, '') : S + wt(t, m.j), col = chg ? C.gold : k < got ? C.teal : C.slate, o = { W: w, H: h, sub: chg && !hd ? 'was ' + F(was[t][m.j], 3).replace(/^0/, '') : '' };
        if (m.j === t) { const e = 1.0 * loop.lr + (o.sub ? 21 : 15); pill(ctx, C, txt, loop.x + (e + 14) * Math.cos(loop.a), loop.y + e * Math.sin(loop.a), col, o); }
        else { const q = P[m.j]; pill(ctx, C, txt, q[0] + 0.47 * (P[t][0] - q[0]), q[1] + 0.47 * (P[t][1] - q[1]), col, o); }
      });
      if (fl > 0 && !hd) {
        const m = msg.list[got], e = ease(fl), q = m.j === t ? [loop.x + loop.lr * Math.cos(loop.a), loop.y + loop.lr * Math.sin(loop.a)] : P[m.j];
        pill(ctx, C, `${F(m.w, 3)} × ${sgn(m.x)} = ${sgn(m.p, 3)}`, q[0] + e * (P[t][0] - q[0]), q[1] + e * (P[t][1] - q[1]) - 1, C.teal, { W: w, H: h, fill: true, size: 12 });
      }
      const phase = ph > K() ? (doneA() ? `Layer ${ly + 1} done: every node has its new value` : `Layer ${ly + 1}: every node takes its sum`) : got === K() ? `Layer ${ly + 1}: ${K() === 1 ? 'the message' : `all ${K()} messages`} arrived at node ${t + 1}` : `Layer ${ly + 1} of ${st.L}: ${got} of ${K()} messages arrived`;
      if (waitA()) PG.waitTag(ctx, ['No message sent yet: press Play', 'Press Play'], w / 2, 15, C); else PG.text(ctx, phase, 10, 14, { C, size: 12, bold: true, halo: true });
      if (!hd && !waitA() && w > 440) PG.text(ctx, `sum ${F(sumNow(), 3)}`, w - 10, 14, { C, size: 12, bold: true, mono: true, align: 'right', color: C.purple, halo: true });
      c.pts = P; c.loop = loop;
      c.el.setAttribute('aria-label', `A graph of ${n} nodes and ${G.edges.length} edges; the target is node ${t + 1} with ${A.degree(G, t)} neighbors. ${phase}. ${hd ? '' : `Sum so far ${F(sumNow(), 3)}.`} Arrow keys move between nodes, Enter makes a node the target or uses the chosen tool, Shift and an arrow key move the node, Delete removes it.`);
    }
    const sumNow = () => { const g = landed(); return g ? msg.list[g - 1].to : 0; };
    function drawLedger() {
      const c = cv[1]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), hd = hide(), got = landed(), sel = insp.active(), k = K(), t = G.target;
      ctx.clearRect(0, 0, w, h);
      const y0 = 40, rh = Math.min(27, (h - y0 - 8) / (k + 1)), narrow = w < 300, xl = 8, xp = narrow ? 54 : 62, x0 = xp + 98, x1 = w - 48;
      PG.text(ctx, `Layer ${ly + 1}: the sum at node ${t + 1}`, 10, 14, { C, size: 12, bold: true });
      PG.text(ctx, 'from', xl, 31, { C, size: 11, color: C.ink2 }); PG.text(ctx, 'weight × value', xp, 31, { C, size: 11, color: C.ink2 });
      if (hd) { PG.text(ctx, 'Guess first: the numbers', w / 2, h / 2, { C, size: 12.5, align: 'center', color: C.ink2 }); PG.text(ctx, 'appear when you answer.', w / 2, h / 2 + 18, { C, size: 12.5, align: 'center', color: C.ink2 }); c.map = null; c.el.setAttribute('aria-label', 'The sum of the messages, hidden until you guess.'); return; }
      const ends = [0].concat(msg.list.map(m => m.to)); let lo = Math.min(...ends), hi = Math.max(...ends); if (hi - lo < 1e-9) { hi += 1; }
      const X = v => x0 + (x1 - x0) * (v - lo) / (hi - lo);
      line(ctx, X(0), y0 - 2, X(0), y0 + rh * (k + 1) - 2, C.line, 1.4); PG.text(ctx, '0', X(0), 31, { C, size: 11, align: 'center', color: C.ink2 });
      msg.list.forEach((m, i) => {
        const y = y0 + i * rh, on = i < got, wt = waitA(), bh = Math.min(15, rh - 4), a = X(Math.min(m.from, m.to)), bw = Math.max(1.5, Math.abs(X(m.to) - X(m.from))), col = m.p < 0 ? C.rose : C.teal, hot = sel && sel.kind === 'msg' && sel.j === m.j;
        if (hot) { ctx.fillStyle = PG.rgba(C.gold, 0.2); ctx.fillRect(3, y, w - 6, rh); }
        PG.text(ctx, m.j === t ? 'itself' : nd(m.j), xl, y + rh / 2, { C, size: 11, color: on ? C.ink : C.ink2 });
        PG.text(ctx, `${F(m.w, 3)} × ${sgn(m.x)}`, xp, y + rh / 2, { C, size: 11, mono: true, color: on ? C.ink : C.ink2 });
        if (!on) { PG.text(ctx, i === got && !wt ? 'on its way' : '…', X(0) + 5 > x1 - 40 ? x1 - 40 : X(0) + 5, y + rh / 2, { C, size: 11, color: C.ink2 }); return; }
        ctx.fillStyle = PG.rgba(col, m.p < 0 ? 0.18 : 0.6); ctx.fillRect(a, y + (rh - bh) / 2, bw, bh); if (m.p < 0) hatch(ctx, a, y + (rh - bh) / 2, bw, bh, col); ctx.strokeStyle = col; ctx.lineWidth = 1.3; ctx.strokeRect(a, y + (rh - bh) / 2, bw, bh);
        PG.text(ctx, (m.p >= 0 ? '+' : '') + sgn(m.p), w - 6, y + rh / 2, { C, size: 11, mono: true, bold: true, align: 'right', color: col });
        if (i < k) line(ctx, X(m.to), y + (rh + bh) / 2, X(m.to), y + rh + (rh - bh) / 2, C.ink2, 1, [2, 2]);
      });
      const y = y0 + k * rh, s = sumNow(), bh = Math.min(16, rh - 3), hot = sel && sel.kind === 'sum'; line(ctx, 6, y, w - 6, y, C.line, 1.2);
      if (hot) { ctx.fillStyle = PG.rgba(C.gold, 0.2); ctx.fillRect(3, y + 1, w - 6, rh); }
      PG.text(ctx, got === k ? 'new value' : 'sum so far', xl, y + rh / 2 + 1, { C, size: 11, bold: true }); PG.text(ctx, narrow ? '' : `weights: ${F(msg.wsum, 3)}`, xp + 12, y + rh / 2 + 1, { C, size: 11, color: C.ink2 });
      const a = X(Math.min(0, s)), bw = Math.max(1.5, Math.abs(X(s) - X(0))); ctx.fillStyle = PG.rgba(C.purple, 0.55); ctx.fillRect(a, y + (rh - bh) / 2 + 1, bw, bh); ctx.strokeStyle = C.purple; ctx.lineWidth = 1.6; ctx.strokeRect(a, y + (rh - bh) / 2 + 1, bw, bh);
      PG.text(ctx, waitA() ? '–' : sgn(s), w - 6, y + rh / 2 + 1, { C, size: 11.5, mono: true, bold: true, align: 'right', color: C.purple });
      c.map = { y0, rh };
      c.el.setAttribute('aria-label', `The sum at node ${t + 1}: ${msg.list.slice(0, got).map(m => `${m.j === t ? 'itself' : nd(m.j)} ${F(m.w, 3)} times ${sgn(m.x)}`).join(', ') || 'no message yet'}; sum ${F(s, 3)}. Arrow keys step through the messages.`);
    }
    function drawMatrix() {
      const c = cv[2]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), n = G.pos.length, t = G.target, sel = insp.active();
      ctx.clearRect(0, 0, w, h);
      const x0 = 24, y0 = 46, sw = 46, cw = Math.min(52, (w - x0 - sw - 8) / n), ch = Math.min(30, (h - y0 - 8) / n), mx = Math.max(...Mx.map(q => Math.max(...q)));
      PG.text(ctx, !st.self && st.kind !== 'sage' ? [`Weights, ${KSHORT[st.kind]}, no self-loops`, `Weights, ${KSHORT[st.kind]}, no loops`, `Weights, ${KSHORT[st.kind]}`] : st.kind === 'gcn' ? 'Weights Â' : `Weights, ${KSHORT[st.kind]}`, 10, 14, { C, size: 12, bold: true, max: w - 30 - PG.wide(ctx, 'to ↓   from →', 11, false, C) }); PG.text(ctx, 'to ↓   from →', w - 8, 14, { C, size: 11, align: 'right', color: C.ink2 });
      for (let j = 0; j < n; j++) { PG.text(ctx, String(j + 1), x0 + (j + 0.5) * cw, y0 - 9, { C, size: 11, align: 'center', color: C.ink2 }); PG.text(ctx, String(j + 1), x0 - 7, y0 + (j + 0.5) * ch, { C, size: 11, align: 'right', bold: j === t, color: j === t ? C.ink : C.ink2 }); }
      PG.text(ctx, 'row sum', w - 6, y0 - 9, { C, size: 11, align: 'right', color: C.ink2 });
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const v = Mx[i][j], x = x0 + j * cw, y = y0 + i * ch, chg = was && Math.abs(was[i][j] - v) > 1e-12;
          ctx.fillStyle = v ? PG.mix(C.surface, C.teal, 0.12 + 0.5 * v / mx) : C.sunk; box(ctx, x + 0.9, y + 0.9, cw - 1.8, ch - 1.8, 3.5); ctx.fill();
          if (v && cw > 20 && ch > 12) PG.text(ctx, cw > 33 ? F(v, 2) : F(v, 2).replace(/^0/, ''), x + cw / 2, y + ch / 2 + 0.5, { C, size: 11, align: 'center' });
          if (chg) { ctx.strokeStyle = C.gold; ctx.lineWidth = 2; ctx.setLineDash([4, 2]); ctx.strokeRect(x + 2, y + 2, cw - 4, ch - 4); ctx.setLineDash([]); }
          if (sel && ((sel.kind === 'cell' && sel.i === i && sel.j === j) || (sel.kind === 'msg' && i === t && j === sel.j) || (sel.kind === 'edge' && ((i === sel.u && j === sel.v) || (i === sel.v && j === sel.u))))) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.strokeRect(x + 1, y + 1, cw - 2, ch - 2); }
        }
        const s = Mx[i].reduce((q, v) => q + v, 0); PG.text(ctx, F(s, 2), w - 6, y0 + (i + 0.5) * ch, { C, size: 11, mono: true, align: 'right', bold: i === t, color: i === t ? C.ink : C.ink2 });
      }
      ctx.strokeStyle = C.gold; ctx.lineWidth = 2.6; box(ctx, x0 - 0.5, y0 + t * ch, n * cw + 1, ch, 5); ctx.stroke();
      c.map = { x0, y0, cw, ch, n };
      c.el.setAttribute('aria-label', `The ${n} by ${n} matrix of weights. Row ${t + 1}, the target, adds to ${F(msg.wsum, 3)}. Arrow keys move from cell to cell.`);
    }

    /* ---------- Part B: drawing ---------- */
    const CLS = C => [C.orange, C.teal, C.gold];
    function drawNet(j) {
      const c = cv[j]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), R = TR[j ? 'B' : 'A'], cc = CLS(C), sel = insp.active(), acc = lastB(j ? 'B' : 'A').acc, wt = waitB();
      ctx.clearRect(0, 0, w, h);
      const b = { l: 12, r: w - 12, t: 50, b: h - 26 }, X = p => b.l + (b.r - b.l) * p[0], Y = p => b.t + (b.b - b.t) * p[1], P = D.pos.map(p => [X(p), Y(p)]), r = Math.max(4.6, Math.min(6.4, w / 58));
      const s = sel && sel.kind === 'bnode' ? sel.i : -1, faint = j ? 0.28 : 1;
      D.edges.forEach(([u, v]) => { const x = D.y[u] !== D.y[v], on = s === u || s === v; line(ctx, ...P[u], ...P[v], PG.rgba(x ? C.rose : C.slate, on ? 0.95 : 0.42 * faint), on ? 2 : 1, x ? [4, 3] : []); });
      P.forEach(([x, y], i) => {
        const k = wt ? D.y[i] : M.argmax(R.F.P[i]), ok = k === D.y[i];
        if (i === s) ring(ctx, x, y, r + 7, C.ink, 2);
        if (wt && !D.lab[i]) { PG.marker(ctx, x, y, r, 0, C.surface, C.slate, 1.6); return; }   // before training: the labeled nodes, and the ones to predict
        PG.marker(ctx, x, y, r, k, cc[k], C.surface, 1);
        if (D.lab[i]) ring(ctx, x, y, r + 3, C.ink, 1.8);
        else if (!ok) { ctx.strokeStyle = C.surface; ctx.lineWidth = 4; const q = r * 0.75, cross = () => { ctx.beginPath(); ctx.moveTo(x - q, y - q); ctx.lineTo(x + q, y + q); ctx.moveTo(x + q, y - q); ctx.lineTo(x - q, y + q); ctx.stroke(); }; cross(); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; cross(); }
      });
      PG.abBadge(ctx, j ? 'B' : 'A', 8, 15, j ? C.purple : C.blue, j ? 'MLP' : 'GCN', { C });
      if (!wt) PG.text(ctx, `test ${pct(acc)}`, w - 10, 15, { C, size: 13, bold: true, align: 'right' });
      for (let k = 0; k < D.K; k++) {                                        // the region of each true class
        const org = D.kind === 'org', cx = D.K === 2 ? [0.24, 0.76][k] : org ? (k + 0.5) / 3 : [0.22, 0.78, 0.5][k], top = D.K === 2 || org || k === 2, yy = top ? 36 : b.t + (b.b - b.t) * 0.47 - 9;
        const lx = b.l + (b.r - b.l) * (top && D.K === 3 && !org ? 0.5 : cx), t = org ? `dept. ${k + 1}` : `class ${k + 1}`; ctx.font = `600 11px ${C.font}`; const tw = ctx.measureText(t).width;
        PG.marker(ctx, lx - tw / 2 - 5, yy, 4.2, k, cc[k], C.surface, 0.8); PG.text(ctx, t, lx + 5, yy, { C, size: 11, align: 'center', halo: true, color: C.ink2 });
      }
      const y = h - 11; ring(ctx, 16, y, 5, C.ink, 1.8); PG.text(ctx, 'labeled', 26, y, { C, size: 11, color: C.ink2 }); PG.text(ctx, '✕ wrong', 78, y, { C, size: 11, color: C.ink2 });
      if (!j && w > 250) { line(ctx, w - 122, y, w - 100, y, C.rose, 1.6, [4, 3]); PG.text(ctx, 'between classes', w - 10, y, { C, size: 11, align: 'right', color: C.ink2 }); } else if (j) PG.text(ctx, 'edges not used', w - 10, y, { C, size: 11, align: 'right', color: C.ink2 });
      if (wt) PG.waitTag(ctx, ['Not trained yet: press Train', 'Press Train'], w / 2, (b.t + b.b) / 2, C);
      c.pts = P;
      c.el.setAttribute('aria-label', `${j ? 'B, the edge-blind network' : 'A, the graph network'}: ${D.n} nodes in ${D.K} classes, ${wt ? `placed by the true class. Only the ${D.train} labeled nodes are colored: the network is not trained yet.` : `colored and shaped by the predicted class, placed by the true class. Test accuracy ${pct(acc)} at epoch ${A.epoch(TR)}.`} Arrow keys move between nodes.`);
    }
    // j = 2: test accuracy; j = 4: training loss on a log scale, where a loss that is still falling near 0 stays visible
    function drawCurves(j) {
      const c = cv[j]; if (!c || !c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), sel = insp.active(), loss = j === 4, b = { l: 44, r: w - 44, t: 34, b: h - 34 }, ep = A.epoch(TR), get = q => (loss ? q.loss : q.acc);
      ctx.clearRect(0, 0, w, h);
      const X = e => b.l + (b.r - b.l) * e / A.EPOCHS, all = loss ? TR.A.hist.concat(TR.B.hist).map(q => Math.max(1e-6, q.loss)) : [], e1 = loss ? Math.log10(Math.max(1, ...all) * 1.15) : 0, e0 = loss ? Math.min(-1, Math.log10(Math.min(...all) * 0.8)) : 0;
      const Y = v => (loss ? b.t + (b.b - b.t) * (e1 - Math.max(e0, Math.log10(Math.max(1e-6, v)))) / (e1 - e0) : b.b - (b.b - b.t) * v), grid = (v, t) => { line(ctx, b.l, Y(v), b.r, Y(v), C.line, 1); PG.text(ctx, t, b.l - 6, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); };
      if (loss) { let last = 1e9; for (let k = Math.floor(e0); k <= e1; k++) for (const m of [1, 3]) { const v = m * 10 ** k, y = Y(v); if (Math.log10(v) >= e0 && Math.log10(v) <= e1 && last - y > 17) { grid(v, String(+v.toPrecision(1))); last = y; } } } else [0, 0.25, 0.5, 0.75, 1].forEach(v => grid(v, pct(v)));
      [0, 50, 100, 150, 200].forEach(e => { line(ctx, X(e), b.b, X(e), b.b + 4, C.line, 1); PG.text(ctx, String(e), X(e), b.b + 12, { C, size: 11, align: 'center', color: C.ink2 }); }); PG.text(ctx, 'epoch', b.r, h - 8, { C, size: 11, align: 'right', color: C.ink2 });
      PG.text(ctx, loss ? (w > 330 ? 'Loss on the labeled nodes, log scale' : 'Training loss, log scale') : 'Test accuracy', 10, 14, { C, size: 12, bold: true });
      if (!loss) { const y = Y(1 / D.K); line(ctx, b.l, y, b.r, y, C.ink2, 1.2, [2, 4]); PG.text(ctx, '··· guessing', b.l, h - 8, { C, size: 11, color: C.ink2 }); }
      if (waitB()) { PG.text(ctx, 'Press Train to fill this chart', (b.l + b.r) / 2, (b.t + b.b) / 2 + 9, { C, size: 12, align: 'center', color: C.ink2, halo: true }); c.map = null; c.el.setAttribute('aria-label', `${loss ? 'Loss on the labeled nodes' : 'Test accuracy'} by epoch: empty until you press Train.`); return; }
      [['B', C.purple, [7, 4]], ['A', C.blue, []]].forEach(([k, col, d]) => path(ctx, TR[k].hist.map((v, e) => [X(e), Y(get(v))]), col, 2.6, d));
      const e = sel && sel.kind === 'epoch' ? Math.min(sel.e, ep) : ep; if (e < A.EPOCHS) line(ctx, X(e), b.t, X(e), b.b, C.ink2, 1, [3, 3]);
      const E = [['A', C.blue, 0], ['B', C.purple, 1]].map(([k, col, m]) => { const v = get(TR[k].hist[e]); PG.marker(ctx, X(e), Y(v), 5, m, col, C.surface, 1.4); return { col, y: Y(v), t: `${k} ${loss ? (v >= 0.1 ? F(v, 2) : F(v, 3)) : pct(v)}` }; }).sort((p, q) => p.y - q.y);
      if (E[1].y - E[0].y < 15) { const m = M.clamp((E[0].y + E[1].y) / 2, b.t + 4, b.b - 9); E[0].y = m - 7.5; E[1].y = m + 7.5; }   // the two values never overlap
      const left = X(e) > b.r - 60; E.forEach(q => PG.text(ctx, left ? q.t.slice(2) : q.t, X(e) + 8, q.y, { C, size: 11.5, bold: true, color: q.col, halo: true }));
      PG.text(ctx, sel && sel.kind === 'epoch' ? `epoch ${e}` : 'A solid, B dashed', w - 8, 14, { C, size: 11, align: 'right', color: C.ink2 });
      c.map = { l: b.l, r: b.r };
      c.el.setAttribute('aria-label', `${loss ? 'Loss on the labeled nodes' : 'Test accuracy'} over ${ep} epochs. Now A ${loss ? F(lastB('A').loss, 3) : pct(lastB('A').acc)}, B ${loss ? F(lastB('B').loss, 3) : pct(lastB('B').acc)}. Arrow keys step through the epochs.`);
    }
    function drawSweep() {
      const c = cv[3]; if (!c || st.part !== 'B' || !c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), sel = insp.active(), b = { l: 40, r: w - 20, t: 32, b: h - 34 }, lo = 0.2;
      ctx.clearRect(0, 0, w, h);
      const X = m => b.l + (b.r - b.l) * m, Y = v => b.b - (b.b - b.t) * (Math.max(lo, v) - lo) / (1 - lo), n = swN();
      [0.2, 0.4, 0.6, 0.8, 1].forEach(v => { line(ctx, b.l, Y(v), b.r, Y(v), C.line, 1); PG.text(ctx, pct(v), b.l - 5, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); });
      [0, 0.25, 0.5, 0.75, 1].forEach(v => PG.text(ctx, pct(v), X(v), b.b + 11, { C, size: 11, align: 'center', color: C.ink2 }));
      PG.text(ctx, w > 300 ? 'Test accuracy, mean of many graphs' : 'Mean test accuracy', 10, 14, { C, size: 12, bold: true }); PG.text(ctx, `${n} done`, b.r + 4, 14, { C, size: 11, align: 'right', color: C.ink2 });
      PG.text(ctx, 'edges between classes →', b.r, h - 8, { C, size: 11, align: 'right', color: C.ink2 });
      line(ctx, X(st.mu), b.t, X(st.mu), b.b, C.gold, 5); PG.text(ctx, 'you', X(st.mu) + (st.mu > 0.85 ? -5 : 5), b.b - 8, { C, size: 11, align: st.mu > 0.85 ? 'right' : 'left', color: C.ink2, halo: true });
      if (n) {
        const g = SW.g.map((q, k) => mean(swAt(k).g)), m = mean(swAt(0).m), pts = g.map((v, k) => [X(A.MIXES[k]), Y(v), v]).filter(q => isFinite(q[2]));
        line(ctx, X(0), Y(m), X(1), Y(m), C.purple, 2.2, [6, 4]); path(ctx, pts, C.blue, 2.2);
        pts.forEach((p, k) => PG.marker(ctx, p[0], p[1], sel && sel.kind === 'mixing' && sel.k === k ? 6.5 : 4, 0, C.blue, sel && sel.kind === 'mixing' && sel.k === k ? C.ink : C.surface, 1.4));
        PG.marker(ctx, X(0), Y(m), 4, 1, C.purple, C.surface, 1.2); PG.marker(ctx, X(1), Y(m), 4, 1, C.purple, C.surface, 1.2);
        if (isFinite(g[2])) PG.text(ctx, 'A', X(0.2) + 8, Y(g[2]) - 11, { C, size: 12, bold: true, color: C.blue, halo: true }); PG.text(ctx, 'B', X(0.2) + 8, Y(m) + 11, { C, size: 12, bold: true, color: C.purple, halo: true });
      } else PG.text(ctx, !fresh() ? 'training…' : w > 330 ? 'After your first training, both networks train on many graphs' : 'Fills after your first training', (b.l + b.r) / 2, (b.t + b.b) / 2, { C, size: 12, align: 'center', color: C.ink2, halo: true });
      c.map = b;
      c.el.setAttribute('aria-label', n ? `Mean test accuracy against mixing over ${n} graphs. A from no mixing to full mixing: ${SW.g.map((q, k) => pct(mean(swAt(k).g))).join(', ')}; B ${pct(mean(swAt(0).m))} at every mixing. Arrow keys step through the mixings.` : `Mean test accuracy against mixing, ${fresh() ? 'empty until your first training has ended' : 'being computed'}.`);
    }

    /* ---------- Part C: drawing ---------- */
    function drawArrows(j) {
      const c = cv[j]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), Hs = j ? HB : HA, V = Hs[st.l], col = j ? C.purple : C.blue, sel = insp.active(), o = optC();
      ctx.clearRect(0, 0, w, h);
      const pad = 42, b = { l: pad - 14, r: w - pad, t: 70, b: h - 42 }, P = CG.pos.map(p => [b.l + (b.r - b.l) * p[0], b.t + (b.b - b.t) * p[1]]);
      const mx = Math.max(1e-9, ...CX.map(q => Math.hypot(...q)), ...Hs[Math.min(st.l, DMAX)].map(q => Math.hypot(...q))), k = 36 / mx, s = sel && sel.kind === 'cnode' ? sel.i : -1;
      CG.edges.forEach(([u, v]) => line(ctx, ...P[u], ...P[v], PG.rgba(C.slate, 0.45), 1.4));
      P.forEach(([x, y], i) => {
        if (i === s) ring(ctx, x, y, 11, C.ink, 2);
        if (st.l) line(ctx, x, y, x + k * CX[i][0], y - k * CX[i][1], PG.rgba(C.slate, 0.8), 1.6, [3, 3]);
        ctx.beginPath(); ctx.arc(x, y, 5, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = C.slate; ctx.lineWidth = 1.8; ctx.stroke();
        const len = Math.hypot(...V[i]); if (len * k > 2) PG.arrow(ctx, x, y, x + k * V[i][0], y - k * V[i][1], { color: col, lw: 3, head: 9 });
        PG.text(ctx, String(i + 1), x - 8, y + 11, { C, size: 11, align: 'center', color: C.ink2, halo: true });
      });
      PG.abBadge(ctx, j ? 'B' : 'A', 8, 15, col, j ? (o.res === 'input' ? 'adds back the input' : 'adds back the last layer') : 'plain stacking', { C });
      if (w > 270) PG.text(ctx, `layer ${st.l}`, w - 10, 15, { C, size: 12.5, bold: true, align: 'right' });
      if (waitC()) PG.waitTag(ctx, ['Only the start: press Play', 'Press Play'], w / 2, 40, C); else PG.text(ctx, `mean cosine between nodes ${F(A.meanCos(V), 3)}`, 10, 35, { C, size: 11.5, color: C.ink2 });
      line(ctx, 12, h - 11, 32, h - 11, C.slate, 1.6, [3, 3]); PG.text(ctx, 'start (layer 0)', 38, h - 11, { C, size: 11, color: C.ink2 });
      c.pts = P;
      c.el.setAttribute('aria-label', `${j ? 'B, with a residual connection' : 'A, plain stacking'}: each node carries an arrow made of its two features, at layer ${st.l}. Mean cosine between nodes ${F(A.meanCos(V), 3)}, energy ${sci(EN[j ? 'B' : 'A'][st.l])}. Arrow keys move between nodes.`);
    }
    const LO = -8;
    function drawEnergy() {
      const c = cv[2]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), b = { l: 44, r: w - 12, t: 32, b: h - 34 }, sel = insp.active();
      ctx.clearRect(0, 0, w, h);
      const X = l => b.l + (b.r - b.l) * l / DMAX, lg = v => (v > 0 ? Math.max(LO, Math.log10(v)) : LO), Y = v => b.t + (b.b - b.t) * (0 - Math.min(0, lg(v))) / -LO;
      [[1, '1'], [1e-2, '0.01'], [1e-4, '10⁻⁴'], [1e-6, '10⁻⁶'], [1e-8, '≤10⁻⁸']].forEach(([v, t]) => { line(ctx, b.l, Y(v), b.r, Y(v), C.line, 1); PG.text(ctx, t, b.l - 5, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); });
      [0, 8, 16, 24, 32].forEach(l => PG.text(ctx, String(l), X(l), b.b + 11, { C, size: 11, align: 'center', color: C.ink2 }));
      PG.text(ctx, w > 300 ? 'Energy: how different neighbors are' : 'Energy of the features', 10, 14, { C, size: 12, bold: true }); PG.text(ctx, 'layer →', b.r, h - 8, { C, size: 11, align: 'right', color: C.ink2 });
      line(ctx, X(st.l), b.t, X(st.l), b.b, C.gold, sel && sel.kind === 'energy' ? 6 : 4);
      [['B', C.purple, [6, 4], 1], ['A', C.blue, [], 0]].forEach(([k, col, d, m]) => { const q = EN[k].slice(0, fresh() ? st.l + 1 : DMAX + 1).map((v, l) => [X(l), Y(v), v]).filter(p => isFinite(p[2])); path(ctx, q, col, 2.4, d); if (isFinite(EN[k][st.l])) PG.marker(ctx, X(st.l), Y(EN[k][st.l]), 5, m, col, C.surface, 1.4); });
      if (waitC()) PG.text(ctx, 'Press Play: each layer adds a point', (b.l + b.r) / 2, (b.t + b.b) / 2, { C, size: 12, align: 'center', color: C.ink2, halo: true });
      const ln = fresh() ? Math.min(20, st.l) : 20, la = X(ln), at = k => Y(EN[k][ln]), ya = at('A'), yb = at('B'), near = Math.abs(ya - yb) < 24;
      PG.text(ctx, 'A', la, Math.min(b.b - 8, ya + 13), { C, size: 12, bold: true, color: C.blue, halo: true }); PG.text(ctx, 'B', near ? la + 16 : la, yb - 12, { C, size: 12, bold: true, color: C.purple, halo: true });
      c.map = b;
      c.el.setAttribute('aria-label', `Energy per layer on a log scale. At layer ${st.l}: A ${sci(EN.A[st.l])}, B ${sci(EN.B[st.l])}. Arrow keys change the layer.`);
    }
    function drawRoot() {
      const c = cv[3]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), b = { l: 40, r: w - 14, t: 50, b: h - 34 }, d = A.dt(CG), sel = insp.active(), all = CX.concat(HA[st.l], HB[st.l]).map(q => q[0]);
      ctx.clearRect(0, 0, w, h);
      const x1 = Math.sqrt(Math.max(...d)) * 1.08, lo = Math.min(0, ...all) * 1.08, hi = Math.max(0.1, ...all) * 1.08, X = v => b.l + (b.r - b.l) * v / x1, Y = v => b.b - (b.b - b.t) * (v - lo) / (hi - lo);
      line(ctx, b.l, Y(0), b.r, Y(0), C.ink2, 1); line(ctx, b.l, b.t, b.l, b.b, C.line, 1);
      [lo, hi].forEach(v => { const q = v / 1.08; if (Math.abs(q) > 0.05) PG.text(ctx, F(q, 1), b.l - 5, Y(q), { C, size: 11, align: 'right', color: C.ink2 }); }); PG.text(ctx, '0', b.l - 5, Y(0), { C, size: 11, align: 'right', color: C.ink2 });
      [...new Set(d)].sort((p, q) => p - q).forEach((q, i, a) => { if (i && X(Math.sqrt(q)) - X(Math.sqrt(a[i - 1])) < 19) return; PG.text(ctx, '√' + q, X(Math.sqrt(q)), b.b + 11, { C, size: 11, align: 'center', color: C.ink2 }); });
      PG.text(ctx, w > 300 ? 'Feature 1 against √(degree + 1)' : 'Feature 1 and the degree', 10, 14, { C, size: 12, bold: true }); PG.text(ctx, '√(degree + 1) →', b.r, h - 8, { C, size: 11, align: 'right', color: C.ink2 });
      ctx.save(); ctx.beginPath(); ctx.rect(b.l, b.t, b.r - b.l, b.b - b.t); ctx.clip(); if (!waitC()) LIM.dir.forEach(q => line(ctx, X(0), Y(0), X(x1), Y(q[0] * x1), C.green, 2.2, [9, 3, 2, 3])); ctx.restore();
      line(ctx, 12, 33, 34, 33, C.green, 2.2, [9, 3, 2, 3]); PG.text(ctx, LIM.k > 1 ? `limits of A (${LIM.k} parts)` : 'limit of A', 40, 33, { C, size: 11, color: C.ink2 });
      const s = sel && sel.kind === 'cnode' ? sel.i : -1;
      d.forEach((q, i) => { PG.marker(ctx, X(Math.sqrt(q)) + 5, Y(HB[st.l][i][0]), i === s ? 6.5 : 4, 1, PG.rgba(C.purple, 0.75), i === s ? C.ink : C.surface, 1.3); PG.marker(ctx, X(Math.sqrt(q)) - 3, Y(HA[st.l][i][0]), i === s ? 6.5 : 4.4, 0, C.blue, i === s ? C.ink : C.surface, 1.3); });
      PG.marker(ctx, w - 76, 33, 4.4, 0, C.blue); PG.text(ctx, 'A', w - 68, 33, { C, size: 11, color: C.ink2 }); PG.marker(ctx, w - 42, 33, 4, 1, C.purple); PG.text(ctx, 'B', w - 34, 33, { C, size: 11, color: C.ink2 });
      c.pts = d.map((q, i) => [X(Math.sqrt(q)) - 3, Y(HA[st.l][i][0])]);
      c.el.setAttribute('aria-label', `Feature 1 of every node against the square root of its degree plus one, at layer ${st.l}. The points of A approach a line through zero. Arrow keys step through the nodes.`);
    }

    /* ---------- what is under the pointer ---------- */
    const near = (pts, p, r) => { let best = -1, bd = r; (pts || []).forEach((q, i) => { const d = Math.hypot(q[0] - p.x, q[1] - p.y); if (d < bd) { bd = d; best = i; } }); return best; };
    function nodeAt(p) { const c = cv[0]; return c && c.pts && c.map ? near(c.pts, p, c.map.r + 7) : -1; }
    function pick(j, p) {
      const c = cv[j]; if (!c || hide()) return null;
      if (st.part === 'A') {
        if (j === 0) {
          const i = nodeAt(p); if (i >= 0) return { kind: 'node', id: 'n' + i, i };
          const t = G.target; if (c.loop && Math.abs(Math.hypot(p.x - c.loop.x, p.y - c.loop.y) - c.loop.lr) < 7) return { kind: 'msg', id: 'm' + t, j: t };
          let best = null, bd = 8; if (c.pts) G.edges.forEach(([u, v]) => { const [ax, ay] = c.pts[u], [bx, by] = c.pts[v], q = M.clamp(((p.x - ax) * (bx - ax) + (p.y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2 || 1), 0, 1), d = Math.hypot(p.x - ax - q * (bx - ax), p.y - ay - q * (by - ay)); if (d < bd) { bd = d; best = [u, v]; } });
          return best ? { kind: 'edge', id: best.join('-'), u: best[0], v: best[1] } : null;
        }
        const m = c.map; if (!m) return null;
        if (j === 1) { const k = Math.floor((p.y - m.y0) / m.rh); return k < 0 || k > K() ? null : k === K() ? { kind: 'sum', id: 's' } : { kind: 'msg', id: 'm' + msg.list[k].j, j: msg.list[k].j }; }
        const i = Math.floor((p.y - m.y0) / m.ch), k = Math.floor((p.x - m.x0) / m.cw); if (i < 0 || i >= m.n || k < 0) return null;
        return k < m.n ? { kind: 'cell', id: i + '-' + k, i, j: k } : { kind: 'row', id: 'r' + i, i };
      }
      if (st.part === 'B') {
        if (j < 2) { const i = near(c.pts, p, 13); return i < 0 ? null : { kind: 'bnode', id: 'b' + i, i }; }
        const m = c.map; if (!m) return null; const f = (p.x - m.l) / (m.r - m.l); if (f < -0.04 || f > 1.04) return null;
        if (j === 2 || j === 4) { const e = Math.round(M.clamp(f, 0, 1) * A.EPOCHS); return { kind: 'epoch', id: 'e' + e, e: Math.min(e, A.epoch(TR)) }; }
        const k = Math.round(10 * M.clamp(f, 0, 1)); return { kind: 'mixing', id: 'x' + k, k };
      }
      if (j === 2) return { kind: 'energy', id: 'E' };
      const i = near(c.pts, p, j === 3 ? 12 : 24); return i < 0 ? null : { kind: 'cnode', id: 'c' + i, i };
    }

    /* ---------- Inspector ---------- */
    const dn = i => { const d = A.degree(G, i); return st.self ? d + 1 : d; };
    // the weight of the message j → i as a formula with its numbers
    function weightTex(i, j) {
      const w = Mx[i][j], a = `${i + 1}${j + 1}`, sub = G.pos.length > 9 ? `${i + 1},${j + 1}` : a;
      if (!w) return `w_{${sub}} = 0`;
      if (!A.degree(G, i) && (!st.self || st.kind === 'sage')) return `w_{${sub}} = 1`;
      if (st.kind === 'sage') return i === j ? `w_{${sub}} = \\tfrac12` : `w_{${sub}} = \\frac12\\cdot\\frac{1}{d_{${i + 1}}} = \\frac12\\cdot\\frac{1}{${A.degree(G, i)}} = ${T(w, 3)}`;
      const d = st.self ? '\\tilde d' : 'd';
      if (st.kind === 'mean') return `w_{${sub}} = \\frac{1}{${d}_{${i + 1}}} = \\frac{1}{${dn(i)}} = ${T(w, 3)}`;
      return `${st.self ? '\\hat A' : 'w'}_{${sub}} = \\frac{1}{\\sqrt{${d}_{${i + 1}}\\,${d}_{${j + 1}}}} = \\frac{1}{\\sqrt{${dn(i)}\\cdot ${dn(j)}}} = ${T(w, 3)}`;
    }
    const FORM = { gcn: '\\mathbf h^{\\text{new}} = \\hat A\\,\\mathbf h,\\quad \\hat A = \\tilde D^{-1/2}(A+I)\\,\\tilde D^{-1/2}', mean: '\\mathbf h^{\\text{new}} = \\tilde D^{-1}(A+I)\\,\\mathbf h', sage: 'h_i^{\\text{new}} = \\tfrac12 h_i + \\tfrac12\\cdot\\frac{1}{d_i}\\sum_{j\\in\\mathcal N(i)} h_j' };
    const FORM0 = { gcn: '\\mathbf h^{\\text{new}} = D^{-1/2} A\\,D^{-1/2}\\,\\mathbf h', mean: '\\mathbf h^{\\text{new}} = D^{-1} A\\,\\mathbf h' };
    const formA = () => (st.self || st.kind === 'sage' ? FORM[st.kind] : FORM0[st.kind]);
    const dText = () => (st.self ? 'degree + 1, d̃' : 'degree d');
    function idle() {
      if (st.part === 'A') {
        const t = G.target;
        if (hide()) return { kicker: 'Part A · guess first', title: 'What will the messages add up to?', color: C0('teal'), body: 'Every neighbor sends its value times a weight. In a graph convolutional network (GCN) the weight is one over the square root of the product of the two degrees, each counted with the node itself. Answer the question above; then this panel shows the numbers.', tex: FORM.gcn };
        const out = sumOut();
        return { kicker: 'Part A · message passing', title: `How node ${t + 1} gets its new value`, color: C0('teal'),
          body: `A graph neural network (GNN) updates a node from its neighbors. ${st.kind === 'gcn' ? 'In a graph convolutional network (GCN) each neighbor' : st.kind === 'mean' ? 'With the mean, each node of the neighborhood' : 'In this GraphSAGE layer the node itself and the mean of its neighbors count half each; every neighbor'} sends <b>weight × value</b>, and the node adds the messages up. All nodes do this at once: that is one layer. Here node ${t + 1} gets ${K()} message${K() === 1 ? '' : 's'}, and its weights add to ${F(msg.wsum, 3)}.`,
          tex: [formA(), `h_{${t + 1}}^{\\text{new}} = \\sum_j w_{${t + 1}j}\\,h_j${out ? ` = ${T(msg.sum, 3)}` : ''}`],
          rows: msg.list.slice(0, 7).map(m => [m.j === t ? 'from itself' : 'from ' + nd(m.j), `${F(m.w, 3)} × ${sgn(m.x)}${out ? ` = ${sgn(m.p, 3)}` : ''}`]).concat(K() > 7 ? [['and more', String(K() - 7)]] : []),
          foot: 'Simplified: one number per node, no weight matrix and no activation, so you see the aggregation alone. Click a node, an edge, a bar or a cell.' };
      }
      if (st.part === 'B') {
        if (!TR) return null;
        if (hide()) return { kicker: 'Part B · guess first', title: 'Do the edges help here?', color: C0('blue'), body: `${D.n} made-up nodes with two noisy features each; only ${D.train} have a label. <b>A</b> is a graph convolutional network (GCN): it mixes each node with its neighbors before both of its layers. <b>B</b> is a multilayer perceptron (MLP) with the same layers and the same start, but it never sees an edge.`, rows: [['edges within a class', `${D.same} of ${D.edges.length}`]], foot: 'Dashed edges join different classes. This graph was picked as a typical one: one graph alone can go either way.' };
        return { kicker: 'Part B · node classification', title: 'Same features, with and without the edges', color: C0('blue'),
          body: `${D.n} made-up nodes, ${D.K} classes, two noisy features each. Only ${D.train} nodes have a label; the other ${D.n - D.train} are the test. <b>A</b> is a graph convolutional network (GCN): it mixes neighbors before each of its two layers. <b>B</b> is a multilayer perceptron (MLP): the same network with \\(\\hat A\\) replaced by \\(I\\), so it never sees an edge. Both start from the same weights.`,
          tex: ['\\text{A:}\\; H = \\mathrm{ReLU}(\\hat A X W_1^{\\top} + \\mathbf b_1)', '\\text{A:}\\; P = \\mathrm{softmax}(\\hat A H W_2^{\\top} + \\mathbf b_2)'],
          rows: [['test accuracy A', waitB() ? '–' : pct(lastB('A').acc)], ['test accuracy B', waitB() ? '–' : pct(lastB('B').acc)], ['edges within a class', `${D.same} of ${D.edges.length}`], ['epoch', `${A.epoch(TR)} of ${A.EPOCHS}`]],
          foot: waitB() ? 'The place of a node shows its true class. Color and shape show the prediction once you press Train; now only the labeled nodes have a color.' : 'The place of a node shows its true class; color and shape show the prediction. ' + (st.mx === 'classic' ? 'Click a node, an epoch or a point of the mixing curve.' : 'Click a node.') };
      }
      if (!CG) return null;
      if (hide()) return { kicker: 'Part C · guess first', title: 'What do many layers do?', color: C0('blue'), body: `Each arrow is a node’s two features. Every layer replaces them by a weighted sum over the node and its neighbors. A does only that; B also adds back part of ${optC().res === 'input' ? 'the input' : 'the last layer'}. There are no weights to learn and no activation.`, tex: ['H^{(l)} = \\hat A H^{(l-1)}'], foot: 'The energy measures how much neighbors still differ, relative to the size of the features. The layers run when you answer.' };
      return { kicker: 'Part C · over-smoothing', title: waitC() ? 'What do many layers do?' : 'Every layer mixes; many layers blur', color: C0('blue'),
        body: `No weights and no activation here, only the repeated mixing \\(\\hat A^{\\,l} X\\). Each arrow is a node’s two features. ${waitC() ? 'Guess first: after many layers of A, will the arrows grow, shrink to zero, or turn toward each other? Will they all have the same length, or will it depend on the node? Then press Play.' : LIM.k === 1 ? 'On this connected graph the arrows of A turn toward one common direction, and their lengths approach a multiple of \\(\\sqrt{\\tilde d}\\): not all equal, but set by the degree alone.' : `This graph has ${LIM.k} separate parts: the arrows of A turn toward one direction per part, with lengths set by \\(\\sqrt{\\tilde d}\\).`} B adds part of ${optC().res === 'input' ? 'the input' : 'the last layer'} back at every layer.`,
        tex: ['E(H) = \\frac{\\operatorname{tr}\\bigl(H^{\\top}(I-\\hat A)H\\bigr)}{\\lVert H\\rVert^2}'],
        rows: [['layer', st.l], ['energy A', sci(EN.A[st.l])], ['energy B', sci(EN.B[st.l])], ['mean cosine A / B', `${F(A.meanCos(HA[st.l]), 3)} / ${F(A.meanCos(HB[st.l]), 3)}`]],
        foot: 'Here \\(\\tilde d\\) is the degree plus one. A real network also has weights and activations, which can slow the drift or speed it up. Click a node or the energy curve.' };
    }
    const nbRows = i => { const q = A.neighbors(D, i), n = Array(D.K).fill(0); q.forEach(j => n[D.y[j]]++); return { q, n }; };
    function explain(s) {
      if (s.kind === 'box') return boxCard(s.id);
      if (st.part === 'A') {
        const t = G.target, n = G.pos.length;
        if (hide() || [s.i, s.j, s.u, s.v].some(v => v != null && v >= n)) return idle();
        if (s.kind === 'node') {
          const m = A.messages(Mx, H[ly], s.i);
          if (!sumOut()) return { kicker: 'Layer 1', title: `Node ${s.i + 1} holds ${sgn(H[0][s.i])}`, color: C0('orange'), body: `Node ${s.i + 1} has ${A.degree(G, s.i)} neighbor${A.degree(G, s.i) === 1 ? '' : 's'}. Press Play: the messages arrive one at a time, and the node adds them up.`, rows: m.list.map(q => [q.j === s.i ? 'itself' : nd(q.j), `${F(q.w, 3)} × ${sgn(q.x)}`]), foot: s.i === t ? 'This is the target node (gold ring).' : 'Click it, or press Enter, to make it the target.' };
          return { kicker: `Layer ${ly + 1}`, title: `Node ${s.i + 1}: ${sgn(H[ly][s.i])} becomes ${sgn(m.sum, 3)}`, color: C0('orange'),
            body: `Node ${s.i + 1} has ${A.degree(G, s.i)} neighbor${A.degree(G, s.i) === 1 ? '' : 's'}${st.self && st.kind !== 'sage' ? ` and counts itself, so \\(\\tilde d = ${dn(s.i)}\\)` : ''}. ${!A.degree(G, s.i) ? 'No neighbor sends anything, so it keeps its own value.' : `Its weights add to ${F(m.wsum, 3)}${Math.abs(m.wsum - 1) < 1e-9 ? ': this is an average.' : ': a weighted sum, not an average, so the result can leave the range of the values.'}`}`,
            tex: `h_{${s.i + 1}}^{\\text{new}} = \\sum_j w_{${s.i + 1}j}\\,h_j = ${T(m.sum, 3)}`, rows: m.list.map(q => [q.j === s.i ? 'itself' : nd(q.j), `${F(q.w, 3)} × ${sgn(q.x)} = ${sgn(q.p, 3)}`]), foot: s.i === t ? 'This is the target node (gold ring).' : 'Click it, or press Enter, to make it the target.' };
        }
        if (s.kind === 'msg' || s.kind === 'cell') {
          const i = s.kind === 'msg' ? t : s.i, j = s.j, w = Mx[i][j], x = H[ly][j], chg = was && Math.abs(was[i][j] - w) > 1e-12;
          if (!w) return { kicker: 'Weight', title: `No message from node ${j + 1} to node ${i + 1}`, color: C0('slate'), body: i === j ? 'Self-loops are off, so a node does not count its own value.' : `They share no edge, so the weight is 0. News from node ${j + 1} can still arrive through nodes in between, one edge per layer.`, tex: `w_{${i + 1},${j + 1}} = 0` };
          return { kicker: `Message into node ${i + 1}`, title: i === j ? `Node ${i + 1} counts itself` : `Node ${j + 1} sends ${sgn(w * x, 3)}`, color: C0('teal'),
            body: st.kind === 'gcn' ? `The weight uses the ${dText()} of <b>both</b> ends. A neighbor with many edges is turned down, because it speaks to everyone. Add an edge at either end and this weight drops.` : st.kind === 'mean' ? `Every member of the neighborhood of node ${i + 1} has the same weight, whatever its own degree.` : i === j ? 'The node keeps half of its own value.' : `The neighbors of node ${i + 1} share the other half equally.`,
            tex: [weightTex(i, j), `${T(w, 3)}\\times ${T(x, 2)} = ${T(w * x, 3)}`], rows: [[`degree of node ${i + 1}`, A.degree(G, i)]].concat(i === j ? [] : [[`degree of node ${j + 1}`, A.degree(G, j)]], [['value sent', sgn(x)]]).concat(chg ? [['weight before the edit', F(was[i][j], 3)]] : []), foot: st.kind === 'gcn' ? 'The matrix is symmetric: the weight is the same in both directions.' : 'This matrix is not symmetric in general: compare the cell across the diagonal.' };
        }
        if (s.kind === 'edge') {
          const has = A.hasEdge(G.edges, s.u, s.v); if (!has) return idle();
          return { kicker: 'Edge', title: `Nodes ${s.u + 1} and ${s.v + 1} exchange values`, color: C0('teal'), body: 'An edge carries a message each way in every layer.', tex: [weightTex(s.u, s.v), weightTex(s.v, s.u)], rows: [[`${s.v + 1} → ${s.u + 1}`, `${F(Mx[s.u][s.v], 3)} × ${sgn(H[ly][s.v])} = ${sgn(Mx[s.u][s.v] * H[ly][s.v], 3)}`], [`${s.u + 1} → ${s.v + 1}`, `${F(Mx[s.v][s.u], 3)} × ${sgn(H[ly][s.u])} = ${sgn(Mx[s.v][s.u] * H[ly][s.u], 3)}`]], foot: 'The Edge tool removes it. Then compare the weights that stay.' };
        }
        if (s.kind === 'sum' && !sumOut()) return idle();
        const i = s.kind === 'row' ? s.i : t, m = A.messages(Mx, H[ly], i);
        return { kicker: s.kind === 'row' ? 'Row sum' : 'The new value', title: s.kind === 'row' ? `The weights of node ${i + 1} add to ${F(m.wsum, 3)}` : `Node ${i + 1} gets ${F(m.sum, 3)}`, color: C0('purple'),
          body: st.kind === 'gcn' ? 'With the GCN weights a row need not add to 1. It adds to more than 1 when a node has more neighbors than its neighbors do, on balance. So the layer is a weighted sum, not a mean, yet repeated layers cannot blow up: no eigenvalue of this matrix is larger than 1 in size.' : 'These weights add to 1, so the new value is a weighted average and stays between the smallest and largest value it collects.',
          tex: st.kind === 'gcn' ? `\\sum_j w_{${i + 1}j} = ${A.degree(G, i) || st.self ? `\\frac{1}{\\sqrt{${dn(i)}}}\\sum_{j} \\frac{1}{\\sqrt{${st.self ? '\\tilde d' : 'd'}_j}} = ` : ''}${T(m.wsum, 3)}` : `\\sum_j w_{${i + 1}j} = ${T(m.wsum, 3)}`, rows: [['messages', m.list.length]].concat(sumOut() ? [['sum of weight × value', F(m.sum, 4)]] : []) };
      }
      if (st.part === 'B') {
        if (s.kind === 'bnode') {
          if (s.i >= D.n) return idle();
          const i = s.i, { q, n } = nbRows(i), a = TR.A.F, b = TR.B.F, ka = M.argmax(a.P[i]), kb = M.argmax(b.P[i]), v = (k, P) => `${k === D.y[i] ? 'right' : 'wrong'}: class ${k + 1}, ${pct(P[i][k])}`;
          return { kicker: D.lab[i] ? 'Labeled node (training)' : 'Test node', title: `Node ${i + 1}, true class ${D.y[i] + 1}`, color: C0('orange'),
            body: `B sees only this node’s own two features. A first mixes them with its ${q.length} neighbor${q.length === 1 ? '' : 's'}: ${n[D.y[i]]} of the same class, ${q.length - n[D.y[i]]} of another. ${q.length && n[D.y[i]] / q.length > 0.5 ? 'Most neighbors agree, so mixing averages the noise away.' : 'Most neighbors do not share its class, so mixing pulls it the wrong way or tells it little.'}`,
            tex: [`\\mathbf x_{${i + 1}} = (${T(D.X[i][0], 2)},\\ ${T(D.X[i][1], 2)})`, `(\\hat A X)_{${i + 1}} = (${T(a.P1[i][0], 2)},\\ ${T(a.P1[i][1], 2)})`],
            rows: waitB() ? [['A says', 'not trained yet'], ['B says', 'not trained yet']] : [['A says', v(ka, a.P)], ['B says', v(kb, b.P)], ['class scores A', a.Z2[i].map(z => F(z, 2)).join(', ')], ['class scores B', b.Z2[i].map(z => F(z, 2)).join(', ')]], foot: D.lab[i] ? 'Labeled nodes are left out of the test accuracy.' : 'Its true class never enters the training.' };
        }
        if (s.kind === 'epoch') {
          if (waitB()) return idle();
          const e = Math.min(s.e, A.epoch(TR)), a = TR.A.hist[e], b = TR.B.hist[e];
          return { kicker: `Epoch ${e}`, title: 'Learning from the labeled nodes only', color: C0('blue'), body: `The loss counts the ${D.train} labeled nodes; the accuracy counts the ${D.n - D.train} others. A small loss with a flat accuracy means the network has memorized its few labels.`, tex: '\\mathcal L = -\\frac{1}{|\\mathcal T|}\\sum_{i\\in\\mathcal T}\\log P_{i,\\,y_i}', rows: [['test accuracy A / B', `${pct(a.acc)} / ${pct(b.acc)}`], ['loss A / B', `${F(a.loss, 3)} / ${F(b.loss, 3)}`]], foot: `Both use the Adam optimizer with learning rate ${A.LR} on all labeled nodes at once.` };
        }
        if (s.kind === 'mixing') {
          if (!swN()) return idle();
          const { g, m } = swAt(s.k), win = g.filter((v, i) => v > m[i]).length, tie = g.filter((v, i) => v === m[i]).length, ga = mean(g), gb = mean(m), d = Math.abs(ga - gb) < 0.02 ? 0 : ga - gb, mu = A.MIXES[s.k];
          return { kicker: 'Many graphs', title: `${pct(mu)} of the edges between classes: ${d ? (d > 0 ? 'A' : 'B') + ' is ahead on average' : 'about equal on average'}`, color: C0(d > 0 ? 'blue' : d < 0 ? 'purple' : 'slate'),
            body: `Both networks were trained on ${g.length} made-up graphs with this mixing. B’s line is flat because its data never change: only the edges do. ${!d ? 'What the edges tell and what the mixing blurs about cancel here.' : d < 0 ? 'Here neighbors say too little about the class, or mostly disagree, and mixing blurs the classes.' : D.K === 2 && mu > 0.5 ? 'With two classes, “my neighbors are the other class” is a pattern too, and A can learn it.' : 'Enough neighbors share the class, so averaging over them removes noise.'}`,
            rows: [['mean accuracy A', F(ga, 3)], ['mean accuracy B', F(gb, 3)], ['graphs where A wins', `${win} of ${g.length}${tie ? `, ${tie} tied` : ''}`], ['lowest, highest A', `${pct(Math.min(...g))}, ${pct(Math.max(...g))}`]], foot: 'The test set of one graph is small, so single runs scatter. Use the averages.' };
        }
        return idle();
      }
      if (s.kind === 'cnode') {
        if (s.i >= CG.pos.length) return idle();
        if (waitC()) return { kicker: 'Layer 0', title: `Node ${s.i + 1}, degree ${A.dt(CG)[s.i] - 1}`, color: C0('blue'), body: 'This is where the node starts: its arrow is made of its two features. Press Play and watch every layer mix it with its neighbors.', rows: [['start', `(${F(CX[s.i][0], 2)}, ${F(CX[s.i][1], 2)})`]] };
        const i = s.i, d = A.dt(CG)[i], a = HA[st.l][i], b = HB[st.l][i], lim = LIM.H[i], vv = v => `(${T(v[0], 3)},\\ ${T(v[1], 3)})`;
        return { kicker: `Layer ${st.l}`, title: `Node ${i + 1}, degree ${d - 1}`, color: C0('blue'), body: `Stacked without end, the features of A at this node approach \\(\\sqrt{\\tilde d}\\) times one shared vector \\(\\mathbf c\\)${LIM.k > 1 ? ' of its part of the graph' : ''}. What is left of the node is its degree.`,
          tex: [`\\mathbf h_{${i + 1}}^{A} = ${vv(a)}`, `\\mathbf h_{${i + 1}}^{B} = ${vv(b)}`, `\\text{limit of A} = \\sqrt{${d}}\\;\\mathbf c = ${vv(lim)}`], rows: [['start', `(${F(CX[i][0], 2)}, ${F(CX[i][1], 2)})`], ['shared vector c', `(${LIM.dir[LIM.of[i]].map(v => F(v, 3)).join(', ')})`], ['distance of A to its limit', sci(Math.hypot(a[0] - lim[0], a[1] - lim[1]))]] };
      }
      if (s.kind === 'energy') return { kicker: `Layer ${st.l}`, title: 'How much neighbors still differ', color: C0('blue'),
        body: `The energy compares \\(\\mathbf h_i/\\sqrt{\\tilde d_i}\\) across every edge and divides by the size of the features. It is 0 exactly when each feature is a multiple of \\(\\sqrt{\\tilde d}\\) in every connected part. In the long run the difference from that limit shrinks by \\(|\\lambda|\\) per layer, the largest eigenvalue size of \\(\\hat A\\) below 1.`,
        tex: ['E(H) = \\frac{1}{\\lVert H\\rVert^2}\\sum_{\\{i,j\\}\\in\\text{edges}} \\left\\lVert \\frac{\\mathbf h_i}{\\sqrt{\\tilde d_i}} - \\frac{\\mathbf h_j}{\\sqrt{\\tilde d_j}}\\right\\rVert^2'], rows: [['energy A', sci(EN.A[st.l])], ['energy B', sci(EN.B[st.l])], ['at the start', sci(EN.A[0])], ['shrink factor |λ|', F(EIG.rate, 3)], ['connected parts', LIM.k]],
        foot: optC().res === 'input' ? 'With α above 0, B settles at \\(\\alpha\\,(I-(1-\\alpha)\\hat A)^{-1}X\\), which keeps a share of the input.' : `Adding back the last layer turns the shrink factor of B into ${F(rateB(), 3)}. The limit stays the same.` };
      return idle();
    }

    restA();                                                   // the Inspector explains the current state at once
    const insp = PG.inspector(L.insp, { explain, idle, onPin: () => drawAll() });

    /* ---------- Inside the math ---------- */
    const ORD = { A: ['x', 'adj', 'deg', 'wt', 'msg', 'sum', 'all'], B: ['x', 'a1', 'h1', 'a2', 'pa', 'hb', 'pb', 'loss'], C: ['x', 'mix', 'plain', 'res', 'ea', 'eb'] };
    function paintDiag() {
      if (!diag) return; if (guessing()) { paintGuess(); return; }
      const ord = ORD[st.part], sel = insp.pinned && insp.pinned.kind === 'box' ? 'gr' + insp.pinned.id : null, dim = new Set(st.rev >= 0 ? ord.slice(st.rev + 1) : []), N = PG.dg({ sel, dim, prefix: 'gr' });
      const v2 = v => `(${F(v[0], 2)}, ${F(v[1], 2)})`; let s = '', Ht = 200, label = '', note = '';
      if (st.part === 'A') {
        const t = G.target, sage = st.kind === 'sage';
        s += N.edge(136, 40, 170, 40, true) + N.edge(302, 40, 336, 40, true) + N.edge(468, 40, 502, 40, true) + `<path class="pg-e lit" d="M568 64 V96 H70 V132"/>` + N.edge(136, 156, 170, 156, true) + N.edge(302, 156, 336, 156, true);
        s += N.node('x', 4, 16, 132, 48, 'orange', 'values h', `node ${t + 1} holds ${sgn(H[ly][t])}`) + N.node('adj', 170, 16, 132, 48, 'slate', st.self && !sage ? 'A + I' : 'A', `${K()} message${K() === 1 ? '' : 's'} in`) + N.node('deg', 336, 16, 132, 48, 'gold', st.self && !sage ? 'degree + 1' : 'degree', `node ${t + 1}: ${sage ? A.degree(G, t) : dn(t)}`) + N.node('wt', 502, 16, 132, 48, 'teal', st.kind === 'gcn' ? 'weights Â' : 'weights', `add to ${F(msg.wsum, 3)}`);
        s += N.node('msg', 4, 132, 132, 48, 'teal', 'weight × value', `${K()} terms`) + N.node('sum', 170, 132, 132, 48, 'purple', 'add them up', F(msg.sum, 3)) + N.node('all', 336, 132, 132, 48, 'blue', 'all nodes at once', `layer ${ly + 1} of ${st.L}`);
        s += N.lab(556, 152, 'a trained layer', 's') + N.lab(556, 168, 'adds W, b and φ', 's'); label = 'One layer of message passing at the target node'; note = `Numbers for node ${t + 1} at layer ${ly + 1}, ${A.KINDS[st.kind]}. Click a node in the picture to change the target.`;
      } else if (st.part === 'B') {
        const i = bn, a = TR.A.F, b = TR.B.F, big = (P, k) => `class ${k + 1}: ${pct(P[k])}`; Ht = 206;
        s += N.edge(116, 104, 140, 48, true) + N.edge(246, 48, 268, 48, true) + N.edge(374, 48, 396, 48, true) + N.edge(502, 48, 524, 48, true) + N.edge(116, 104, 268, 160, true) + N.edge(374, 160, 524, 160, true) + `<path class="pg-e lit" d="M579 72 V80 M579 136 V128"/>`;
        s += N.node('x', 4, 80, 112, 48, 'orange', `x of node ${i + 1}`, v2(D.X[i])) + N.node('a1', 140, 24, 106, 48, 'teal', 'mix: Â X', v2(a.P1[i])) + N.node('h1', 268, 24, 106, 48, 'blue', 'W₁, ReLU', `${A.HID} units`) + N.node('a2', 396, 24, 106, 48, 'teal', 'mix: Â H', `${A.degree(D, i)} neighbors`) + N.node('pa', 524, 24, 110, 48, 'blue', 'A: softmax', big(a.P[i], M.argmax(a.P[i])));
        s += N.node('hb', 268, 136, 106, 48, 'purple', 'W₁, ReLU', `${A.HID} units`) + N.node('pb', 524, 136, 110, 48, 'purple', 'B: softmax', big(b.P[i], M.argmax(b.P[i]))) + N.node('loss', 524, 80, 110, 48, 'rose', 'loss A | B', `${F(lastB('A').loss, 2)} | ${F(lastB('B').loss, 2)}`) + N.lab(180, 180, 'no mixing', 's', 'middle', 'purple');
        label = 'The two networks for one node'; note = `Node ${i + 1} (${D.lab[i] ? 'labeled' : 'test'}), true class ${D.y[i] + 1}, epoch ${A.epoch(TR)}. Click another node in a picture.`;
      } else {
        const l = Math.max(1, st.l), o = optC(), i = cn, m = A.mul(CS, HB[l - 1])[i];
        s += N.edge(146, 104, 176, 104, true) + N.edge(318, 104, 348, 48, true) + N.edge(318, 104, 348, 160, true) + N.edge(490, 48, 516, 48, true) + N.edge(490, 160, 516, 160, true);
        s += N.node('x', 4, 80, 142, 48, 'orange', `layer ${l - 1}, node ${i + 1}`, `B ${v2(HB[l - 1][i])}`) + N.node('mix', 176, 80, 142, 48, 'teal', 'mix: Â H', `B ${v2(m)}`) + N.node('plain', 348, 24, 142, 48, 'blue', 'A: keep it', v2(HA[l][i])) + N.node('res', 348, 136, 142, 48, 'purple', `B: ${F(1 - o.al, 2)} mix + ${F(o.al, 2)} ${o.res === 'input' ? 'X' : 'H'}`, v2(HB[l][i])) + N.node('ea', 516, 24, 118, 48, 'rose', 'energy A', sci(EN.A[l])) + N.node('eb', 516, 136, 118, 48, 'rose', 'energy B', sci(EN.B[l]));
        label = 'One layer of Part C, plain and with a residual connection'; note = `Layer ${l}, node ${i + 1}. A and B each mix their own features; the boxes on the left show B’s.`;
      }
      diag.innerHTML = `<div class="gr-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶&#xFE0E;</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous box">‹</button><button type="button" class="btn" data-act="next" aria-label="Next box">›</button><span>${st.rev >= 0 ? `Step ${st.rev + 1} of ${ord.length}` : 'Click a box, or Replay to go through it in order.'}</span></div>${N.svg(Ht, s, label)}<p class="pg-note">${note}</p>`;
    }
    function stopReplay() { clearInterval(replayT); replayT = 0; }
    function onPanelBtn(e) {
      const btn = e.target.closest('[data-act]'); if (!btn) return; const n = ORD[st.part].length, act = btn.dataset.act;
      if (act === 'replay') {
        if (replayT) { stopReplay(); paintDiag(); return; }
        if (PG.reduced()) { st.rev = n - 1; showRev(); return; }
        st.rev = 0; replayT = setInterval(() => { if (st.rev >= n - 1 || dead || !seen()) { stopReplay(); paintDiag(); return; } st.rev++; showRev(); }, 2200); showRev(); return;
      }
      stopReplay(); st.rev = M.clamp((st.rev < 0 ? (act === 'next' ? -1 : n) : st.rev) + (act === 'next' ? 1 : -1), 0, n - 1); showRev();
    }
    function showRev() { insp.pin({ kind: 'box', id: ORD[st.part][st.rev] }); paintDiag(); }
    function onBox(id) { if (!id.startsWith('gr') || st.mx !== 'pipe') return; stopReplay(); const k = id.slice(2); st.rev = -1; insp.toggle({ kind: 'box', id: k }); paintDiag(); }
    function boxCard(id) {
      const c = (kicker, title, color, body, tex, rows) => ({ kicker, title, color: C0(color), body, tex, rows });
      if (st.part === 'A') {
        const t = G.target, i = t + 1, sage = st.kind === 'sage', nb = A.neighbors(G, t).map(j => j + 1).join(', ') || 'none';
        return { x: c('Input', 'One number per node', 'orange', 'In a real network every node holds a vector of features. One number is enough to see how the graph moves them.', `h_{${i}} = ${T(H[ly][t], 3)}`),
          adj: c('Who sends', st.self && !sage ? 'The edges, plus a self-loop' : 'The edges', 'slate', `Row ${i} of the adjacency matrix marks the neighbors of node ${i}: ${nb}. ${sage ? 'GraphSAGE treats the node itself separately.' : st.self ? 'Adding \\(I\\) once makes the node one of its own senders, so it does not forget its value.' : 'Self-loops are off: the node’s own value is ignored.'}`, st.self && !sage ? '\\tilde A = A + I' : 'A_{ij} = 1 \\text{ if } i \\text{ and } j \\text{ share an edge}'),
          deg: c('Count', 'The degrees', 'gold', 'The degrees are counted again after every edit, so one new edge changes the weights around both of its ends.', sage ? `d_{${i}} = ${A.degree(G, t)}` : `${st.self ? '\\tilde d' : 'd'}_{${i}} = ${dn(t)}`),
          wt: c('Normalize', 'The weights', 'teal', st.kind === 'gcn' ? 'Divide each entry by the square roots of both degrees. The scale stays under control and the matrix stays symmetric, but a row need not add to 1.' : st.kind === 'mean' ? 'Divide each row by its degree: every row adds to 1.' : 'Half for the node, half shared equally by its neighbors. In the real GraphSAGE layer two learned matrices take the place of the two halves.', msg.list.length > 1 ? weightTex(t, msg.list[1].j) : weightTex(t, msg.list[0].j), [['row sum', F(msg.wsum, 3)]]),
          msg: c('Send', 'Weight × value', 'teal', 'One message per sender.', null, msg.list.map(m => [m.j === t ? 'itself' : nd(m.j), `${F(m.w, 3)} × ${sgn(m.x)} = ${sgn(m.p, 3)}`])),
          sum: c('Aggregate', 'Add the messages', 'purple', 'A sum does not depend on the order of the neighbors, so renumbering the nodes changes nothing.', `h_{${i}}^{\\text{new}} = ${T(msg.sum, 4)}`),
          all: c('Repeat', 'Every node, then every layer', 'blue', `The matrix form does this for all ${G.pos.length} nodes at once. After ${ly + 1} layer${ly ? 's' : ''} a node has heard from nodes up to ${ly + 1} edge${ly ? 's' : ''} away.`, formA(), H[ly + 1].slice(0, 8).map((v, j) => [nd(j), `${sgn(H[ly][j])} → ${sgn(v)}`])) }[id] || idle();
      }
      if (st.part === 'B') {
        const i = bn, a = TR.A.F, b = TR.B.F, { q, n } = nbRows(i), vec = v => v.map(z => F(z, 2)).join(', ');
        return { x: c('Input', `Two features of node ${i + 1}`, 'orange', `Each class has its own center, ${F(optB().sig, 1)} from zero, and every feature gets noise with standard deviation 1. One node alone says little.`, `\\mathbf x = (${T(D.X[i][0], 3)},\\ ${T(D.X[i][1], 3)})`),
          a1: c('A only', 'Mix the neighbors’ features', 'teal', `Node ${i + 1} has ${q.length} neighbors, ${n[D.y[i]]} of its own class. Mixing them averages noise away if they agree.`, `(\\hat A X)_{${i + 1}} = (${T(a.P1[i][0], 3)},\\ ${T(a.P1[i][1], 3)})`),
          h1: c('A', 'A dense layer shared by all nodes', 'blue', `The same ${A.HID} × 2 matrix at every node, then the rectified linear unit (ReLU).`, 'H = \\mathrm{ReLU}(\\hat A X W_1^{\\top} + \\mathbf b_1)', [['active units', `${a.H1[i].filter(v => v > 0).length} of ${A.HID}`]]),
          a2: c('A only', 'Mix once more', 'teal', 'The second mixing brings in neighbors of neighbors: two layers see two edges far.', '\\hat A H'),
          pa: c('A', 'Class probabilities', 'blue', `The graph network’s answer for node ${i + 1}; the true class is ${D.y[i] + 1}.`, 'P = \\mathrm{softmax}(\\hat A H W_2^{\\top} + \\mathbf b_2)', [['scores', vec(a.Z2[i])], ['probabilities', vec(a.P[i])]]),
          hb: c('B', 'The same layer without mixing', 'purple', 'Replace \\(\\hat A\\) by \\(I\\) and the graph is gone. The number of parameters is the same, and so are their starting values.', 'H = \\mathrm{ReLU}(X W_1^{\\top} + \\mathbf b_1)', [['active units', `${b.H1[i].filter(v => v > 0).length} of ${A.HID}`]]),
          pb: c('B', 'Class probabilities', 'purple', `The edge-blind answer for node ${i + 1}; the true class is ${D.y[i] + 1}.`, 'P = \\mathrm{softmax}(H W_2^{\\top} + \\mathbf b_2)', [['scores', vec(b.Z2[i])], ['probabilities', vec(b.P[i])]]),
          loss: c('Train', 'Only the labeled nodes count', 'rose', `The mean cross-entropy over the ${D.train} labeled nodes. In A its gradient also flows back through \\(\\hat A\\), so unlabeled neighbors shape the training through their features.`, '\\mathcal L = -\\frac{1}{|\\mathcal T|}\\sum_{i\\in\\mathcal T}\\log P_{i,\\,y_i}', [['A', F(lastB('A').loss, 4)], ['B', F(lastB('B').loss, 4)]]) }[id] || idle();
      }
      const l = Math.max(1, st.l), o = optC(), i = cn, v = x => `(${F(x[0], 3)}, ${F(x[1], 3)})`;
      return { x: c('Input', `Node ${i + 1} after layer ${l - 1}`, 'orange', 'Two features per node, drawn as an arrow.', null, [['A', v(HA[l - 1][i])], ['B', v(HB[l - 1][i])]]),
        mix: c('Mix', 'One more round with the neighbors', 'teal', 'The same matrix \\(\\hat A\\) at every layer. The parts of the features that differ from the limit shrink; the common part stays.', '\\hat A H^{(l-1)}', [['A', v(HA[l][i])], ['B', v(A.mul(CS, HB[l - 1])[i])]]),
        plain: c('A', 'Take the mixed features as they are', 'blue', 'After \\(l\\) layers this is the \\(l\\)-th power of \\(\\hat A\\) times the input.', 'H^{(l)} = \\hat A H^{(l-1)} = \\hat A^{\\,l} X'),
        res: c('B', o.res === 'input' ? 'Add back a share of the input' : 'Add back a share of the last layer', 'purple', o.res === 'input' ? 'Every layer is reminded of what the node started with, so the node cannot be blurred away completely.' : 'This is the usual skip connection, scaled so the features do not grow. Without weights the limit stays the same: the skip only changes how fast the features drift there.', o.res === 'input' ? 'H^{(l)} = (1-\\alpha)\\,\\hat A H^{(l-1)} + \\alpha X' : 'H^{(l)} = (1-\\alpha)\\,\\hat A H^{(l-1)} + \\alpha H^{(l-1)}', [['α', F(o.al, 2)]]),
        ea: c('Measure', 'Energy of A', 'rose', 'How much neighbors still differ, relative to the size of the features.', 'E(H) = \\frac{\\operatorname{tr}(H^{\\top}(I-\\hat A)H)}{\\lVert H\\rVert^2}', [[`layer ${l}`, sci(EN.A[l])], ['start', sci(EN.A[0])]]),
        eb: c('Measure', 'Energy of B', 'rose', o.res === 'input' && o.al > 0 ? 'It levels off instead of falling to 0.' : 'It keeps falling.', null, [[`layer ${l}`, sci(EN.B[l])]].concat(l === DMAX ? [] : [[`layer ${DMAX}`, sci(EN.B[DMAX])]])) }[id] || idle();
    }

    /* ---------- Guess first ---------- */
    const GA = [
      { g: 'path3', q: 'Every node starts at 1. After one GCN layer, can a node hold more than 1?', opts: [['yes', 'Yes', 'teal'], ['no', 'No, an average of ones is 1', 'orange']], ans: () => (Math.max(...H[1]) > 1 + 1e-9 ? 'yes' : 'no'),
        why: () => `Node 2 gets ${F(H[1][1], 3)} = 1/3 + 2/√6. Its weights add to ${F(msg.wsum, 3)}: the GCN layer is a weighted sum, not an average.` },
      { g: 'mix', edge: [0, 1], q: 'We add an edge between nodes 1 and 2. What happens to the weight of node 1’s message to node 3?', opts: [['up', 'It grows', 'orange'], ['same', 'It stays the same', 'slate'], ['down', 'It shrinks', 'teal']], ans: () => { const d = Mx[2][0] - held.w0; return d > 1e-12 ? 'up' : d < -1e-12 ? 'down' : 'same'; },
        why: () => `Node 1 now has degree 2, so its weight went from ${F(held.w0, 3)} to ${F(Mx[2][0], 3)}. An edge that does not touch node 3 still changes what node 3 hears.` },
      { g: 'star', q: 'The hub holds 0 and its five leaves hold 1. Which layer gives the hub the larger value: GCN or the plain mean?', opts: [['gcn', 'GCN', 'teal'], ['same', 'The same', 'slate'], ['mean', 'The mean', 'orange']], ans: () => { const m = A.layers(A.matrix('mean', 6, G.edges, true), G.x, 1)[1][0], g = H[1][0]; return Math.abs(m - g) < 1e-9 ? 'same' : g > m ? 'gcn' : 'mean'; },
        why: () => `GCN gives ${F(H[1][0], 3)}, the mean ${F(A.layers(A.matrix('mean', 6, G.edges, true), G.x, 1)[1][0], 3)}. Leaves have low degree, so GCN gives each of them a large weight, 1/√12.` }
    ];
    function guessQ() {
      if (st.part === 'A') { const g = GA[st.gq.A % GA.length]; return { q: g.q, opts: g.opts, ans: g.ans, why: g.why }; }
      if (st.part === 'B') {
        const o = optB();
        return { q: `Two classes; ${pct(o.mu)} of the edges join different classes. After ${A.EPOCHS} epochs, which network is better on the test nodes of this graph?`, opts: [['A', 'A: GCN, sees the edges', 'blue'], ['tie', 'Within 3 points', 'slate'], ['B', 'B: MLP, edge-blind', 'purple']],
          ans: () => { const d = lastB('A').acc - lastB('B').acc; return Math.abs(d) <= 0.03 ? 'tie' : d > 0 ? 'A' : 'B'; },
          why: () => { let a = 0, b = 0; for (let s = 1; s <= 10; s++) { const r = A.sweepOne(o, o.mu, s); a += r.gcn / 10; b += r.mlp / 10; } return `Test accuracy: A ${pct(lastB('A').acc)}, B ${pct(lastB('B').acc)}. Over 10 other graphs with this mixing: A ${pct(a)}, B ${pct(b)}.`; } };
      }
      if (st.gq.C % 2 === 0) return { q: `A stacks ${DMAX} plain layers. What will its arrows look like?`, opts: [['same', 'Same direction, same length', 'orange'], ['deg', 'Same direction, longer at nodes with more neighbors', 'teal'], ['zero', 'All shrunk to zero', 'slate']],
        ans: () => { const len = HA[DMAX].map(v => Math.hypot(...v)), d = A.dt(CG), mx = Math.max(...len); if (mx < 0.01) return 'zero'; return A.meanCos(HA[DMAX]) > 0.99 && mx - Math.min(...len) > 0.1 * mx && len.every((v, i) => len.every((u, j) => d[i] <= d[j] || v > u)) ? 'deg' : 'same'; },
        why: () => { const d = A.dt(CG), len = HA[DMAX].map(v => Math.hypot(...v)), i = d.indexOf(Math.max(...d)), j = d.indexOf(Math.min(...d)); return `Mean cosine ${F(A.meanCos(HA[DMAX]), 3)}. The length follows √(degree + 1): ${F(len[i], 2)} at node ${i + 1} (degree ${d[i] - 1}), ${F(len[j], 2)} at node ${j + 1} (degree ${d[j] - 1}).`; } };
      return { q: `Now B adds back half of the last layer at every step. After ${DMAX} layers, where is its energy?`, opts: [['stay', 'It levels off above zero', 'teal'], ['later', 'Still falling toward zero, only later than A', 'orange'], ['up', 'Higher than at the start', 'slate']],
        ans: () => { const E = EN.B, far = A.energy(CS, A.propagate(CS, CX, 400, 'prev', 0.5)[400]); return E[DMAX] > E[0] ? 'up' : far < 1e-6 ? 'later' : 'stay'; }, why: () => `Energy at layer ${DMAX}: A ${sci(EN.A[DMAX])}, B ${sci(EN.B[DMAX])}, from ${sci(EN.B[0])}. This skip slows the drift. Adding back the input is what stops it.` };
    }
    const guessDone = () => (st.part === 'A' ? doneA() : st.part === 'B' ? doneB() : st.l >= DMAX);
    // a new round: its own graph and settings, nothing computed yet; the student's settings wait in `held`
    function roundStart() {
      st.guess = null; st.gObj = null; st.scored = false; insp.pin(null);
      if (st.part === 'A') { const g = GA[st.gq.A % GA.length]; G = A.load(g.g); st.kind = 'gcn'; st.self = true; st.L = 1; kc = G.target; was = null; startA(); held.w0 = Mx[2] ? Mx[2][0] : 0; }
      else if (st.part === 'B') buildB(false); else { buildC(); to = null; st.l = 0; sD.set(0, true); }
    }
    function enterGuess() { if (!held) held = { G, gk: st.gk, kind: st.kind, self: st.self, L: st.L, l: setL() }; roundStart(); }
    function leaveGuess() { if (!held) return; G = held.G; st.gk = held.gk; st.kind = held.kind; st.self = held.self; st.L = held.L; st.l = held.l; to = null; held = null; sD.set(st.l, true); kc = G.target; was = null; openA(); buildC(); D = TR = null; }   // Part B trains again with the student's settings when it is shown
    function paintGuess() {
      if (!diag || !guessing()) return;
      const g = st.gObj || guessQ(), done = guessDone(); let v;
      if (st.guess != null && done) { const a = g.ans(), ok = a === st.guess; v = `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b> The answer: ${esc(g.opts.find(o => o[0] === a)[1])}. ${g.text || (g.text = g.why())}<br><button type="button" class="btn primary" data-next="1">Next question</button>`; }
      else v = st.guess != null ? 'Running… If it has stopped, press its button to go on.' : 'Pick an answer. The run starts when you do.';
      diag.innerHTML = `<div class="gr-guess">${PG.guessCard({ question: esc(g.q), options: g.opts, score: st.score[st.part] })}<div class="gr-verdict" aria-live="polite">${v}</div></div>`;
      diag.querySelectorAll('[data-guess]').forEach(b => {
        if (st.guess != null) { b.disabled = true; if (b.dataset.guess === st.guess) b.setAttribute('aria-pressed', 'true'); }
        b.onclick = () => {
          if (st.guess != null) return; st.guess = b.dataset.guess; st.gObj = g;
          if (st.part === 'A') { const r = GA[st.gq.A % GA.length]; if (r.edge) { const old = Mx; G.edges = A.toggleEdge(G.edges, ...r.edge); startA(); was = old; } }
          paintGuess(); refresh(); clearTimeout(playT); playT = setTimeout(() => { if (!dead) ({ A: runA, B: runB, C: runC })[st.part].play(); }, 60);
        };
      });
      const nx = diag.querySelector('[data-next]'); if (nx) nx.onclick = () => { st.gq[st.part]++; roundStart(); refresh(); paintDiag(); };
    }
    function guessNudge() { const v = diag && diag.querySelector('.gr-verdict'); if (v) v.innerHTML = '<b class="no">Guess first:</b> pick an answer above, and the lab starts.'; }
    function reveal() { if (!guessing() || st.guess == null || !guessDone()) return; if (!st.scored) { st.scored = true; const sc = st.score[st.part]; sc[1]++; if (st.gObj.ans() === st.guess) sc[0]++; } paintGuess(); insp.refresh(); }

    /* ---------- rail texts ---------- */
    function syncA() {
      segK.set(st.kind, true); chkS.set(st.self, true); chkS.el.hidden = st.kind === 'sage'; sL.set(st.L, true);
      selG.set(st.gk, true); [...selG.input.options].forEach(o => { if (o.value === 'own') o.disabled = st.gk !== 'own'; }); btnU.disabled = !undo.length;
      sV.el.querySelector('label').textContent = `Value of node ${G.target + 1}, the target`; sV.set(G.x[G.target], true);
      noteK.innerHTML = { gcn: `Graph convolutional network (GCN), section 9.3: weight = 1/√(a·b), where a and b are the ${st.self ? 'degrees plus one' : 'degrees'} of the two ends.`, mean: 'Every member of the neighborhood counts the same: the weights of a node add to 1.', sage: 'Half the node itself, half the mean of its neighbors. The real layer learns the two parts.' }[st.kind];
    }
    function paintRail() {
      if (st.part === 'A') { const h = hide(); metA.set(h ? '?' : waitA() ? '–' : F(sumNow(), 3), h ? '?' : F(msg.wsum, 3)); runA.info(opened && !guessing() ? `Layer 1 is shown finished.` : waitA() ? 'No message sent yet.' : doneA() ? `Done: ${st.L} layer${st.L === 1 ? '' : 's'}.` : `Layer ${ly + 1}: ${landed()} of ${K()} messages.`); }
      else if (st.part === 'B') {
        const a = lastB('A'), b = lastB('B'), row = (l, n, c, q) => `<tr><th><span class="pg-abb" style="--abc:var(--p-${c})">${l}</span> ${n}</th><td>${waitB() ? '–' : pct(q.acc)}</td><td>${waitB() ? '–' : F(q.loss, 3)}</td></tr>`;
        tabB.innerHTML = `<table><tr><th></th><td>test acc.</td><td>loss</td></tr>${row('A', 'GCN', 'blue', a)}${row('B', 'MLP', 'purple', b)}</table>`; runB.info(waitB() ? 'Not trained yet.' : `Epoch ${A.epoch(TR)} of ${A.EPOCHS}.`);
        const np = 2 * A.HID + A.HID + A.HID * D.K + D.K; noteBA.innerHTML = `Graph convolutional network: two layers, ${np} parameters, neighbors mixed with Â before each.`; noteBB.innerHTML = `Multilayer perceptron: the same ${np} parameters and the same start, but Â = I.`;
        noteMu.innerHTML = `In this graph ${D.edges.length - D.same} of ${D.edges.length} edges (${pct(1 - D.hom)}) join different classes.`; sDeg.el.hidden = st.bk === 'org'; paintSweepNote();
      } else {
        const o = optC(); metC.set(waitC() ? '–' : sci(EN.A[st.l]), waitC() ? '–' : sci(EN.B[st.l])); runC.info(waitC() ? 'Not run yet.' : st.l === DMAX ? `${DMAX} layers.` : `Layer ${st.l} of ${DMAX}.`);
        noteCA.innerHTML = 'Each layer: H ← Â H, with no weights and no activation.'; segR.set(o.res, true); sAl.set(o.al, true);
        noteCB.innerHTML = hide() || waitC() ? `H ← ${F(1 - o.al, 2)} Â H + ${F(o.al, 2)} ${o.res === 'input' ? 'X' : 'H'}` : o.al === 0 ? 'With α = 0 nothing is added back: B equals A.' : o.res === 'input' ? `H ← ${F(1 - o.al, 2)} Â H + ${F(o.al, 2)} X. The input returns at every layer, so the energy stops falling.` : `H ← ${F(1 - o.al, 2)} Â H + ${F(o.al, 2)} H. ${rateB() > EIG.rate + 1e-9 ? 'This slows the drift' : 'On this graph it does not slow the drift'}; the limit stays the same.`;
        segR.el.style.pointerEvents = sAl.el.style.pointerEvents = guessing() ? 'none' : ''; segR.el.inert = sAl.el.inert = guessing();
        noteGC.innerHTML = `${CG.pos.length} nodes, ${CG.edges.length} edges, ${LIM.k === 1 ? 'connected' : LIM.k + ' separate parts'}. ${st.ck === 'notes' ? 'Features X as in section 9.3.' : 'Features made up: arrows point right on the left side, up on the right side, plus noise.'}`;
      }
    }
    function paintSweepNote() {
      const n = swN(), k = Math.round(10 * st.mu);
      noteSw.innerHTML = n ? `At ${pct(st.mu)} mixing, mean of ${n} graph${n === 1 ? '' : 's'}: A ${pct(mean(swAt(k).g))}, B ${pct(mean(swAt(k).m))}.${n >= SW.goal ? '' : ' Still training…'}` : fresh() ? 'After your first training, both networks train on made-up graphs at eleven mixings.' : 'Training both networks on made-up graphs at eleven mixings…';
      btnSw.disabled = !SW || fresh() || n < SW.goal || SW.goal >= SEEDMAX;
    }
    function refreshA() { if (st.part !== 'A') return; paintRail(); drawAll(); insp.refresh(); if (st.mx === 'pipe') paintDiag(); }
    function refreshB() { if (st.part !== 'B') return; paintRail(); drawAll(); insp.refresh(); if (st.mx === 'pipe') paintDiag(); }
    function refreshC() { if (st.part !== 'C') return; paintRail(); drawAll(); insp.refresh(); if (st.mx === 'pipe') paintDiag(); }
    const refresh = () => ({ A: refreshA, B: refreshB, C: refreshC })[st.part]();

    /* ---------- part and mode ---------- */
    function show() {
      segPart.set(st.part, true);
      Object.keys(groups).forEach(k => groups[k].forEach(g => (g.hidden = k !== st.part || (guessing() && hidden.includes(g)))));
      partNote.innerHTML = { A: 'A node adds up messages from its neighbors. Change the graph and watch the weights change.', B: 'Do the edges help? Train a network that uses them (A) and one that cannot (B).', C: guessing() ? 'Each layer mixes neighbors. What is left of a node after many layers?' : 'Each layer mixes neighbors. Stack many and the nodes start to look alike.' }[st.part];
      settle(); if (st.part === 'A') syncA(); else if (st.part === 'B') startSweep();
    }
    // the part as it opens: before its run in Classic, finished in Inside the math; after a run it stays as it is
    function settle() {
      const w = fresh(), keep = ran || guessing();
      if (st.part === 'A') { if (!keep || !Mx) restA(); }
      else if (st.part === 'B') { if (!keep || !D) buildB(!w && !guessing()); }
      else { buildC(); if (!keep) { if (w) { to = to || lastL(); st.l = 0; } else { st.l = to || st.l; to = null; } sD.set(st.l, true); } }
    }
    function stopAll() { runA.stop(); runB.stop(); runC.stop(); clearTimeout(playT); clearTimeout(sweepT); clearTimeout(manyT); manyT = 0; stopReplay(); }
    function setPart(v) { if (v === st.part) return; stopAll(); insp.pin(null); st.part = v; st.rev = -1; anew(); if (guessing()) roundStart(); show(); buildStage(); save(); refresh(); paintDiag(); }
    function setMix(v) {
      stopAll(); const old = st.mx; st.mx = v; st.rev = -1; st.guess = null; modeBar.set(v); insp.pin(null);
      if (v === 'guess') { dropScen(); enterGuess(); } else if (old === 'guess') leaveGuess();
      show(); buildStage(); save(); refresh(); paintDiag(); if (v !== 'guess') runMany();
    }
    function save() {
      matchScen(); const s = curS(), g = held ? held.G : G, gk = held ? held.gk : st.gk, h = held || st, own = gk === 'own', l = held ? held.l : setL();
      api.save({ p: st.part === 'A' ? null : st.part, mx: st.mx === 'classic' ? null : st.mx,
        g: own ? A.encode(g) : gk === 'mix' ? null : gk, t: !own && g.target !== A.GRAPHS[gk].target ? g.target + 1 : null, k: h.kind === 'gcn' ? null : h.kind, sl: h.self ? null : 0, L: h.L === 3 ? null : h.L,
        d: st.bk === 'two' ? null : st.bk, mu: st.mu === 0.1 ? null : st.mu, sg: st.sig === 0.6 ? null : st.sig, nl: st.nl === 4 ? null : st.nl, dg: st.deg === 4 ? null : st.deg, sd: st.sd === 4 ? null : st.sd,
        gc: st.ck === 'two' ? null : st.ck, rs: st.res === 'input' ? null : st.res, al: st.al === 0.2 ? null : st.al, l: l === DMAX ? null : l, sn: s ? s.key : null, sv: s && st.sv >= 0 ? s.variants[st.sv].key : null });
    }

    /* ---------- start ---------- */
    const s0 = guessing() ? null : A.scenario(Q.sn), v0 = s0 ? s0.variants.findIndex(v => v.key === Q.sv) : -1;
    buildScen(); sMu.set(st.mu, true); restA(); if (fresh()) to = st.l || DMAX;
    if (s0 && v0 >= 0) applyScen(s0.key, v0, Q);
    else { if (s0) st.scn = s0.key; if (guessing()) enterGuess(); show(); buildStage(); refresh(); paintDiag(); save(); runMany(); paintScen(); }   // a scenario with settings changed by hand keeps them
    const offR = PG.onResize(L.stage, () => drawAll()), offT = PG.onTheme(() => drawAll());

    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Run it.</b> Every part opens before its run. Guess what will happen, then press <i>Play</i> or <i>Train</i>. Another graph, rule or part starts before its run again. After a run, sliders and edits show their result at once.</li>
<li><b>Scenarios.</b> Ten ready-made cases, each with two to four versions. After your first run the pictures side by side show all versions at once; click one to open it below. Cases with training show the mean of 20 made-up graphs. Change any setting and the lab tells you that you left the version; <i>Free play</i> ends the scenario.</li>
<li><b>Part A, message passing.</b> The node with the gold ring is the target. <i>Play</i> or <i>Step</i> sends the messages into it one at a time, weight × value; then every node takes its sum and the next layer starts. The ledger adds the messages up; the matrix holds every weight. Use the tools above the picture to move, add, connect and remove nodes. On the keyboard, arrow keys choose a node, Enter uses the tool, Shift and an arrow key move the node, and Delete removes it.</li>
<li><b>Part B, train a classifier.</b> A graph convolutional network (GCN) and a multilayer perceptron (MLP) learn from the same few labeled nodes, with the same features and the same starting weights. Two charts show the test accuracy and the loss after every epoch; click a chart to read both networks at one epoch. When the training has ended, the wide chart at the bottom repeats it on many graphs, from no mixing between classes to nothing but mixing.</li>
<li><b>Part C, too deep.</b> Each arrow is a node’s two features. <i>Play</i> stacks layers: A plain, B with a residual connection.</li>
<li><b>Inspect.</b> Hover or click a node, an edge, a bar, a cell or a curve. An edited graph is part of the link you copy.</li></ul>
<h2>Things to try</h2>
<ul><li>Open the scenario “How far news travels” and guess, before you press Play, in which layer nodes 2, 3 and 4 hear of node 1.</li>
<li>Open “Good and bad edges” and put the four versions in order: where do the edges help most, and where do they hurt? Then press Train.</li>
<li>Part A: connect nodes 1 and 2 with the Edge tool. Neither end is the target, yet their messages to node 3 get lighter, from 0.316 to 0.258.</li>
<li>Part A: choose the path of three, all ones, set the layers to 1 and press Play. The middle node becomes 1.150, more than any value it collects. Switch to Mean and press Play again: it stays at 1.</li>
<li>Part A: choose the four-node graph of section 9.3, set the layers to 1 and press Play. The nodes end at 0.62, 0.62, 1.25 and 1.35, the first column of the worked example there.</li>
<li>Part B: press Train, then move the mixing slider from 10% to 70%. Averaged over 20 graphs (press “10 more graphs” once), the GCN falls from 87% to 51% while the MLP stays at 60%.</li>
<li>Part B: now go to 100%. With two classes the GCN recovers to 74%, because “my neighbors are the other class” is also a pattern. With three communities (press Train again) it does not: 36% against 45%.</li>
<li>Part C: press Play, then let B add back the last layer instead of the input. The energy falls again, only later. Adding back the input is what stops it.</li></ul>
<h2>What is simplified</h2>
<p>All graphs, features and labels are made up. Part A has one number per node, no weight matrix and no activation. A node that receives no message keeps its value, and the GraphSAGE layer uses fixed halves where the real one learns two matrices. Part B trains for ${A.EPOCHS} epochs with the Adam optimizer, with no validation set, dropout or weight decay. Its guessing rounds use graphs picked because their accuracies are close to the average over 60 graphs; other graphs scatter around it. Part C has no weights at all, so it shows the smoothing that comes from the graph alone; a trained deep network can behave differently.</p>
<h2>References</h2>
<p>T. Kipf, M. Welling, <i>Semi-supervised classification with graph convolutional networks</i>, International Conference on Learning Representations (ICLR), 2017. W. Hamilton, R. Ying, J. Leskovec, <i>Inductive representation learning on large graphs</i> (GraphSAGE), NeurIPS, 2017. Q. Li, Z. Han, X.-M. Wu, <i>Deeper insights into graph convolutional networks for semi-supervised learning</i>, AAAI, 2018. M. Chen, Z. Wei, Z. Huang, B. Ding, Y. Li, <i>Simple and deep graph convolutional networks</i> (adding back the input), ICML, 2020.</p>`);

    return { destroy() { dead = true; stopAll(); scBar.remove(); offR(); offT(); offs.forEach(f => f()); insp.destroy(); modeBar.destroy(); } };
  });
})();
