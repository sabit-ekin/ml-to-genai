/* The tutorial of the Grid world lab: the content only (tutorial.js lays it out). Every picture and number is computed here with
   rl-algo.js on the same worlds, seeds and settings the "Show it in the lab" buttons open, so tutorial and lab agree.
   The learners are run exactly as the lab's "+1 episode" and "+100" buttons run them: step by step until the episode count is reached. */
(function () {
  'use strict';
  const A = window.PGA.rl, K = PG.tut, { f, par, same, N, W, rd } = K, once = K.memo();
  const GLY = ['↑', '→', '↓', '←'], DX = [0, 1, 0, -1], DY = [-1, 0, 1, 0];
  // the worlds of the examples: a preset of the lab and what is changed in it
  const WORLD = {
    small: { p: 'rn43', gamma: 0.9 }, still: { p: 'rn43', gamma: 0.9, slip: 0 }, room: { p: 'empty', gamma: 0.9 }, cliff: { p: 'cliff' }, windy: { p: 'windy' }
  };
  const mdp = w => once('w' + w, () => { const o = Object.assign({}, WORLD[w]), g = A.fromPreset(o.p); delete o.p; return A.build(Object.assign(g, o)); });
  const LS = { a: 0.5, e: 0.1, dc: 1, n: 10, cap: 500 };   // the settings of the learners, as link parameters
  // the lab settings (link parameters) of method m in world w
  function preset(w, m, more) {
    const g = mdp(w).g, o = { p: WORLD[w].p, m, v: 'v', seed: 1, slip: g.slip, step: g.step, gam: g.gamma, pit: g.pitReset ? 'reset' : 'end' };
    if (['mc', 'sarsa', 'esarsa', 'q', 'dyna'].includes(m)) Object.assign(o, LS);
    return Object.assign(o, more || {});
  }
  const NAME = { mc: 'Monte Carlo', sarsa: 'SARSA', esarsa: 'Expected SARSA', q: 'Q-learning', dyna: 'Dyna-Q' };
  const SEED = { mc: 15, cliff: 316, dyna: 109, table: 1 };   // chosen so that the followed step is short and its rounded numbers add up

  /* ---------- the runs ---------- */
  const learner = (w, m, seed, n) => A.learner(mdp(w), m, { alpha: LS.a, eps: LS.e, decay: LS.dc, epsMin: 0, n: n == null ? LS.n : n, maxSteps: LS.cap }, seed);
  // a learner after E episodes (what the lab holds after Reset and E episodes)
  const after = (w, m, seed, E, n) => once(['L', w, m, seed, E, n].join(), () => { const L = learner(w, m, seed, n); while (L.ep < E) L.step(); return L; });
  const last20 = L => { const R = L.returns.slice(-20); return R.reduce((a, b) => a + b, 0) / R.length; };   // the lab's tile "Avg last 20"
  const policy = (m, L) => { const pi = new Array(m.n).fill(null); m.S.forEach(s => { const q = L.qs(s), B = A.bestSet(q); pi[s] = q.every(v => v === q[0]) ? null : [0, 1, 2, 3].map(a => (B.includes(a) ? 1 / B.length : 0)); }); return pi; };
  const routeOf = (m, L) => { const p = A.greedyPath(m, L.qs, m.g.start, m.g.W * m.g.H * 2); return { cells: p, moves: p.length - 1, goal: m.g.t[p[p.length - 1]] === A.GOAL }; };
  const best = w => once('vi' + w, () => { const m = mdp(w), hist = [new Float64Array(m.n)]; for (;;) { const r = A.viSweep(m, hist[hist.length - 1]); hist.push(r.V); if (!(r.delta > 1e-10)) break; } const V = hist[hist.length - 1]; return { V, hist, sweeps: hist.length - 1, pi: A.greedyPolicy(m, V) }; });   // the stop rule of the lab
  const at = (w, x, y) => (y - 1) * mdp(w).g.W + x - 1, name = (m, s) => `(${s % m.g.W + 1}, ${Math.floor(s / m.g.W) + 1})`;   // cells are named (column, row) as in the lab

  /* ---------- drawing ---------- */
  // the grid as the lab draws it. o = { V (colors), vmax, nums, pi (arrows), on (outlined cell), crop: [x, y, columns, rows], box: [x, y, w, h], S: 'ring' }
  function grid(ctx, w, h, C, m, o) {
    o = o || {}; const g = m.g, [cx, cy, nx, ny] = o.crop || [0, 0, g.W, g.H], [bx, by, bw, bh] = o.box || [0, 0, w, h];
    const cs = Math.min((bw - 6) / nx, (bh - 6) / ny), ox = bx + (bw - cs * nx) / 2, oy = by + (bh - cs * ny) / 2, X = s => ox + (s % g.W - cx + 0.5) * cs, Y = s => oy + (Math.floor(s / g.W) - cy + 0.5) * cs;
    let vm = o.vmax || 1e-9; if (o.V && !o.vmax) m.S.forEach(s => (vm = Math.max(vm, Math.abs(o.V[s]))));
    for (let y = cy; y < cy + ny; y++) for (let x = cx; x < cx + nx; x++) {
      const s = y * g.W + x, x0 = X(s) - cs / 2, y0 = Y(s) - cs / 2, t = g.t[s];
      if (t === A.WALL) { ctx.fillStyle = C.dark ? PG.mix(C.slate, C.surface, 0.3) : PG.mix(C.slate, C.ink, 0.25); ctx.fillRect(x0, y0, cs, cs); if (o.words && cs > 40) PG.text(ctx, 'wall', X(s), Y(s), { C, size: 12, bold: true, align: 'center', color: C.surface }); }
      else if (t === A.GOAL || t === A.PIT) {
        const goal = t === A.GOAL; ctx.fillStyle = PG.mix(C.surface, goal ? C.green : C.rose, 0.6); ctx.fillRect(x0, y0, cs, cs);
        if (goal) { ctx.strokeStyle = C.ink; ctx.lineWidth = Math.max(1.3, cs * 0.04); ctx.beginPath(); ctx.moveTo(x0 + cs * 0.24, y0 + cs * 0.82); ctx.lineTo(x0 + cs * 0.24, y0 + cs * 0.18); ctx.lineTo(x0 + cs * 0.56, y0 + cs * 0.31); ctx.lineTo(x0 + cs * 0.24, y0 + cs * 0.44); ctx.stroke(); }
        else if (cs < 40) { ctx.strokeStyle = C.ink; ctx.lineWidth = Math.max(1, cs * 0.05); ctx.beginPath(); ctx.moveTo(x0 + cs * 0.3, y0 + cs * 0.3); ctx.lineTo(x0 + cs * 0.7, y0 + cs * 0.7); ctx.moveTo(x0 + cs * 0.7, y0 + cs * 0.3); ctx.lineTo(x0 + cs * 0.3, y0 + cs * 0.7); ctx.stroke(); }
        if (cs >= 40) { PG.text(ctx, `${g.r[s] > 0 ? '+' : ''}${f(g.r[s], 0)}`, x0 + cs * (goal ? 0.62 : 0.5), y0 + cs * (goal ? 0.6 : o.words ? 0.38 : 0.5), { C, bold: true, size: 14, align: 'center' }); if (o.words) PG.text(ctx, goal ? 'goal' : 'pit', x0 + cs * (goal ? 0.62 : 0.5), y0 + cs * (goal ? 0.82 : 0.66), { C, size: 12, bold: true, align: 'center' }); }
      } else {
        const v = o.V ? o.V[s] : 0; ctx.fillStyle = Math.abs(v) < 1e-12 ? C.surface : PG.mix(C.surface, v > 0 ? C.teal : C.rose, 0.1 + 0.55 * Math.min(1, Math.abs(v) / vm)); ctx.fillRect(x0, y0, cs, cs);
        const p = o.pi && o.pi[s]; if (p) p.forEach((q, a) => { if (q > 1e-9) { const len = cs * (0.14 + 0.2 * Math.sqrt(q)), y1 = Y(s) + (o.nums && cs >= 44 ? cs * 0.12 : 0); PG.arrow(ctx, X(s), y1, X(s) + DX[a] * len, y1 + DY[a] * len, { color: C.ink, lw: Math.max(1.1, cs * 0.035), head: Math.max(4, cs * 0.12) }); } });
        if (o.nums && o.V && cs >= 44) PG.text(ctx, f(v), x0 + 4, y0 + 10, { C, size: 12, mono: true });
      }
    }
    ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); for (let i = 0; i <= nx; i++) { ctx.moveTo(ox + i * cs, oy); ctx.lineTo(ox + i * cs, oy + ny * cs); } for (let i = 0; i <= ny; i++) { ctx.moveTo(ox, oy + i * cs); ctx.lineTo(ox + nx * cs, oy + i * cs); } ctx.stroke();
    const inS = g.start % g.W >= cx && g.start % g.W < cx + nx && Math.floor(g.start / g.W) >= cy && Math.floor(g.start / g.W) < cy + ny;
    if (inS && cs >= 24) { if (o.S === 'ring' && cs >= 50) { ctx.beginPath(); ctx.arc(X(g.start), Y(g.start), cs * 0.3, 0, 7); ctx.strokeStyle = C.blue; ctx.lineWidth = 2.4; ctx.stroke(); } PG.text(ctx, 'S', X(g.start) + cs / 2 - 8, Y(g.start) + cs / 2 - 9, { C, bold: true, size: 12, align: 'center', color: C.blue }); }
    const v = { X, Y, cs, frame(s, col, lw, dash) { ctx.strokeStyle = col; ctx.lineWidth = lw || 3; ctx.setLineDash(dash || []); ctx.strokeRect(X(s) - cs / 2 + 1.5, Y(s) - cs / 2 + 1.5, cs - 3, cs - 3); ctx.setLineDash([]); }, agent(s, r) { ctx.beginPath(); ctx.arc(X(s), Y(s), r || cs * 0.2, 0, 7); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.5; ctx.stroke(); },
      path(P, col, lw, dash) { ctx.strokeStyle = col; ctx.lineWidth = lw || 3; ctx.setLineDash(dash || []); ctx.beginPath(); P.forEach((s, i) => (i ? ctx.lineTo(X(s), Y(s)) : ctx.moveTo(X(s), Y(s)))); ctx.stroke(); ctx.setLineDash([]); },
      move(s, t, col, lw, k) { k = k == null ? 0.3 : k; const dx = X(t) - X(s), dy = Y(t) - Y(s); PG.arrow(ctx, X(s) + dx * k, Y(s) + dy * k, X(t) - dx * k, Y(t) - dy * k, { color: col, lw: lw || 3, head: Math.max(7, cs * 0.15) }); } };
    if (o.on != null) v.frame(o.on, C.ink, 3);
    return v;
  }

  /* ---------- the lessons, step by step ---------- */
  // Every step: name (t), what happens (d), picture (draw, alt), formula (tex) and the same step in numbers (n). ok: the shown arithmetic holds.
  // the best trip without slips: its rewards, and the return from each of its cells, computed from the end
  const TRIP = () => once('trip', () => { const m = mdp('still'), b = best('still'), P = A.greedyPath(m, s => A.qRow(m, b.V, s), m.g.start), r = P.slice(1).map(s => (m.g.t[s] === A.GOAL ? m.g.r[s] : m.g.step)), G = []; for (let i = r.length - 1; i >= 0; i--) G[i] = r[i] + m.gamma * (G[i + 1] || 0); return { m, b, P, r, G }; });
  const STEPS = {
    vi() {
      const m = mdp('small'), b = best('small'), s = at('small', 3, 1), V1 = b.hist[1], V2 = b.hist[2], B = A.backup(m, V1, s), q = B.map(x => x.q), T = B[1].terms, gam = m.gamma, g = m.g;
      const goal = T.find(t => t.term), stay = T.find(t => t.s2 === s), down = T.find(t => t !== goal && t !== stay), part = t => t.p * (t.r + gam * t.v), calc = t => W(`${f(t.p, 1)} · (${f(t.r)} + ${gam} · ${par(t.v)}) = ${f(part(t))}`);
      const okT = t => same(t.p * (t.r + gam * rd(t.v, 2)), part(t), 2), pic = (V, o) => (ctx, w, h, C) => grid(ctx, w, h, C, m, Object.assign({ V, nums: true, on: s, vmax: 1 }, o || {}));
      return { s, V2, q, ok: okT(stay) && okT(down) && same(rd(part(goal), 2) + rd(part(stay), 2) + rd(part(down), 2), q[1], 2) && same(V2[s], q[1], 9), loop: { from: 2, to: 3, ask: 'Did any value still change?', back: 'Yes: do another sweep', on: 'no' }, list: [
        { t: 'Start', d: 'Every cell is worth 0.', alt: 'The world with all values 0', tex: 'V_0(s)=0', draw: pic(b.hist[0]),
          n: [`Follow the outlined cell ${N(name(m, s))}, next to the goal.`, 'Moves <b>slip</b> here: 80% go where you want, 10% to each side.'] },
        { t: 'Look ahead', d: 'For every move, average over the cells where it can land.', alt: 'The three places where the move right can end', tex: "\\begin{gathered}Q(s,a)=\\\\[2pt]\\textstyle\\sum_{s'}p\\,[\\,r+\\gamma V_k(s')\\,]\\end{gathered}",
          draw: (ctx, w, h, C) => {   // the two rows around the cell, enlarged: to the goal, down, or up against the edge and back
            const v = grid(ctx, w, h, C, m, { V: V1, nums: true, on: s, vmax: 1, crop: [1, 0, 3, 2] }), x = v.X(s), y = v.Y(s), c = v.cs, go = (x0, y0, x1, y1, lw) => PG.arrow(ctx, x + c * x0, y + c * y0, x + c * x1, y + c * y1, { color: C.purple, lw, head: 9 }), T2 = (t, dx, dy) => PG.text(ctx, t, x + c * dx, y + c * dy, { C, size: 12, bold: true, align: 'center' });
            go(-0.2, 0.06, 0.6, 0.06, 4); T2('80%', -0.08, 0.21); go(0.32, 0.18, 0.32, 0.66, 2.2); T2('10%', 0.11, 0.39);
            ctx.beginPath(); ctx.moveTo(x + c * 0.26, y - c * 0.06); ctx.lineTo(x + c * 0.26, y - c * 0.42); ctx.lineTo(x + c * 0.39, y - c * 0.42); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.2; ctx.stroke(); go(0.39, -0.42, 0.39, -0.1, 2.2); T2('10%', 0.04, -0.17);
          },
          n: [`After sweep 1 this cell holds ${N(f(V1[s]))}, every other ${N(f(V1[down.s2]))}. Now sweep 2, move →. Into the goal: ${W(`${f(goal.p, 1)} · ${f(goal.r, 0)} = ${f(part(goal))}`)}`, `Slip up, into the edge, so it stays: ${calc(stay)}`, `Slip down: ${calc(down)}`] },
        { t: 'Keep the best', d: 'The largest of the four becomes the new value.', alt: 'The values after the second sweep', tex: 'V_{k+1}(s)=\\max_a\\,Q(s,a)', draw: pic(V2, { pi: A.greedyPolicy(m, V2) }),   // the lab draws the arrows of the current values
          n: [`Add the three parts: ${W(`${f(part(goal))} + ${f(part(stay))} − ${f(-part(down))} = ${f(q[1])}`)}`, `The other moves: ↑ ${N(f(q[0]))}, ↓ ${N(f(q[2]))}, ← ${N(f(q[3]))}. The best is →.`] },
        { t: 'Done', d: 'Point the arrow in every cell at its best move.', alt: 'The final values and the best arrows', tex: '\\pi(s)=\\arg\\max_a\\,Q(s,a)', draw: pic(b.V, { pi: b.pi }),
          n: [`After ${b.sweeps} sweeps the changes are too small to matter (below 10⁻¹⁰), and the lab stops. The start S is worth ${N(f(b.V[g.start]))}.`, 'These arrows are a <b>best policy</b>: no other policy is worth more in any cell.'] }] };
    },
    pi() {
      const m = mdp('small'), b = best('small'), R = once('piruns', () => { const st = A.policyIteration(m, { exact: true }), H = []; for (;;) { st.step(); const V = st.V, old = st.pi, q = m.out.map((o, s) => (o ? A.qRow(m, V, s) : null)), more = st.step(); H.push({ V, old, pi: st.pi, q, changed: st.changed.slice() }); if (!more) break; } return H; });
      const s = R[1].changed[0], q = R[0].q[s], q2 = R[1].q[s], a1 = A.bestSet(q)[0], a2 = A.bestSet(q2)[0], g = m.g, dots = (ctx, v, L, C) => L.forEach(t => { ctx.beginPath(); ctx.arc(v.X(t) + v.cs / 2 - 9, v.Y(t) - v.cs / 2 + 10, 4.5, 0, 7); ctx.fillStyle = C.purple; ctx.fill(); });
      const pic = (V, pi, L) => (ctx, w, h, C) => { const v = grid(ctx, w, h, C, m, { V, nums: !!V, pi, on: s, vmax: 1 }); if (L) dots(ctx, v, L, C); };
      return { R, s, ok: same(q.reduce((t, x) => t + rd(x, 2), 0) / 4, R[0].V[s], 2) && R[1].changed.length === 1 && R[2].changed.length === 1 && R.length === 4 && R[3].changed.length === 0 && b.V.every((v, i) => Math.abs(v - R[3].V[i]) < 1e-8), loop: { from: 2, to: 3, ask: 'Did any arrow change?', back: 'Yes: evaluate the new policy', on: 'no' }, list: [
        { t: 'Start', d: 'Take any policy. Here: all four moves with the same chance.', alt: 'Four arrows in every cell', tex: '\\pi(a\\mid s)=\\tfrac14', draw: pic(null, R[0].old),
          n: [`This is the <b>uniform random</b> policy. Follow the outlined cell ${N(name(m, s))}.`] },
        { t: 'Evaluate', d: 'What is each cell worth if you follow this policy?', alt: 'The values of the random policy', tex: '\\begin{gathered}V_\\pi(s)=\\\\[2pt]\\textstyle\\sum_a\\pi(a\\mid s)\\,Q_\\pi(s,a)\\end{gathered}', draw: pic(R[0].V, R[0].old),
          n: [`The average of its four moves: ${W(`(${q.map((v, i) => (i ? `− ${f(-v)}` : f(v))).join(' ')}) / 4 = ${f(R[0].V[s])}`)}`, 'Each value needs the values of its neighbors. So repeat this average over all cells until it settles, or solve all equations at once.'] },
        { t: 'Improve', d: 'In every cell, turn the arrow to the best move.', alt: 'One arrow in every cell, with dots on the changed cells', tex: "\\pi'(s)=\\arg\\max_a\\,Q_\\pi(s,a)", draw: pic(R[0].V, R[0].pi, R[0].changed),
          n: [`${GLY.map((G, a) => `${G} ${N(f(q[a]))}`).join(', ')}. The best is ${GLY[a1]}.`, `All ${R[0].changed.length} arrows change (purple dots).`] },
        { t: 'Done', d: 'No arrow changes: the policy is a best one.', alt: 'The final arrows and values', tex: "\\pi'=\\pi", draw: pic(R[3].V, R[3].pi),
          n: [`Round 2 turns only the arrow in ${N(name(m, s))}: with the new values, ${GLY[a2]} is worth ${N(f(q2[a2]))} and ${GLY[a1]} ${N(f(q2[a1]))}.`, `Round 3 turns ${N(name(m, R[2].changed[0]))}, round 4 none. S is worth ${N(f(R[3].V[g.start]))}, as with value iteration.`] }] };
    },
    mc() {
      const m = mdp('small'), g = m.g, D = once('mcrun', () => { const L = learner('small', 'mc', SEED.mc); while (L.ep < 2) L.step(); const first = []; for (;;) { const x = L.step(); first.push(x); if (x.ended) break; } return { tr: first, last: L.last.slice(), len: L.lengths.slice() }; });
      const s = at('small', 1, 1), k = s * 4 + 1, rec = D.last[k], tr = D.tr, G = []; for (let i = tr.length - 1; i >= 0; i--) G[i] = tr[i].r + m.gamma * (G[i + 1] || 0);
      const i = tr.findIndex(x => x.s === s), cells = tr.map(x => x.s).concat(tr[tr.length - 1].s2), E = 300, L = after('small', 'mc', SEED.mc, E), opt = best('small'), pi = policy(m, L), wrong = m.S.filter(t => !A.bestSet(L.qs(t)).some(a => opt.pi[t][a] > 0)), e = LS.e;
      return { rec, tr, L, wrong, ok: rec.Nk === 2 && rec.ep === 2 && same(rec.G, G[i], 9) && same(g.step + m.gamma * rd(G[i + 1], 2), G[i], 2) && same(rd(rec.old, 2) + (rd(rec.G, 2) - rd(rec.old, 2)) / 2, rec.neu, 2) && wrong.every(t => Math.floor(t / g.W) === 2), loop: { from: 1, to: 3, ask: 'More episodes to play?', back: 'Yes: do steps 1 to 3 again', on: 'no' }, list: [
        { t: 'Play', d: 'Walk until the trip ends. Mostly take the best-known move, sometimes any move: <b>ε-greedy</b>.', alt: 'One trip from the start to the goal', tex: '\\begin{gathered}\\text{best move: }1-\\varepsilon+\\tfrac{\\varepsilon}{4}\\\\[2pt]\\text{each other: }\\tfrac{\\varepsilon}{4}\\end{gathered}',
          draw: (ctx, w, h, C) => { const v = grid(ctx, w, h, C, m, { on: s }); v.path(cells.slice(0, -1), C.gold, 4); tr.forEach(x => v.move(x.s, x.s2, C.ink, 2.2, 0.28)); v.agent(cells[0], v.cs * 0.15); },
          n: [`ε (epsilon) = ${e}: a single best move has the chance ${N(f(1 - e + e / 4, 3))}, each other one ${N(f(e / 4, 3))}. Moves that tie for best share the 1 − ε equally.`, `Episode 3 (seed ${SEED.mc}) takes ${tr.length} moves. Follow cell ${N(name(m, s))}, move →.`] },
        { t: 'Look back', d: 'From the end backward, add up what followed each move.', alt: 'The return written into every cell of the trip', tex: 'G_t=r_{t+1}+\\gamma\\,G_{t+1}',
          draw: (ctx, w, h, C) => { const v = grid(ctx, w, h, C, m, { on: s }); tr.forEach((x, j) => { PG.text(ctx, f(G[j]), v.X(x.s), v.Y(x.s) - v.cs * 0.14, { C, bold: true, size: 13, align: 'center', color: C.ink }); const y = v.Y(x.s) + v.cs * 0.2; PG.arrow(ctx, v.X(x.s) - DX[x.a] * v.cs * 0.14, y - DY[x.a] * v.cs * 0.12, v.X(x.s) + DX[x.a] * v.cs * 0.14, y + DY[x.a] * v.cs * 0.12, { color: C.ink2, lw: 1.8, head: 6 }); }); },
          n: [`The move after it had the return ${N(f(G[i + 1]))}. So here: ${W(`${f(g.step)} + ${m.gamma} · ${f(G[i + 1])} = ${f(G[i])}`)}`] },
        { t: 'Average', d: 'The value of a move is the mean of all its returns so far.', alt: 'The earlier return, this return and their mean', tex: '\\begin{gathered}Q(s,a)\\leftarrow Q(s,a)\\\\[2pt]+\\tfrac{1}{N}\\,[\\,G-Q(s,a)\\,]\\end{gathered}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [{ name: '1st return', v: rec.old, color: C.slate }, { name: '2nd return', v: rec.G, color: C.gold }, { name: 'mean Q', v: rec.neu, color: C.orange, on: true }], { max: 1, name: 78 }),
          n: [`The second episode with this move, so N = 2: ${W(`${f(rec.old)} + ½ · (${f(rec.G)} − ${f(rec.old)}) = ${f(rec.neu)}`)}`, 'If a trip repeats a move in the same cell, only the first time counts (<b>first visit</b>).'] },
        { t: 'Done', d: 'The best-known move of every cell is the policy.', alt: 'The learned values and arrows', tex: 'V(s)=\\max_a\\,Q(s,a)', draw: (ctx, w, h, C) => { const v = grid(ctx, w, h, C, m, { V: L.V(), nums: true, pi, vmax: 1 }); wrong.forEach(t => v.frame(t, C.rose, 2.5, [5, 3])); },
          n: [`After ${E} episodes, ${m.S.length - wrong.length} of the ${m.S.length} arrows are best ones. The ${wrong.length} others (dashed) are off its usual route, so it tried them too little.`, `S: ${N(f(L.V()[g.start]))}, below the best possible ${N(f(opt.V[g.start]))}: exploring costs, and the poor first trips stay in the mean.`] }] };
    },
    td() {
      const m = mdp('cliff'), g = m.g, E = 100, S = after('cliff', 'sarsa', SEED.cliff, E), Q = after('cliff', 'q', SEED.cliff, E), s = at('cliff', 9, 3), r = S.lastAt[s], rs = routeOf(m, S), rq = routeOf(m, Q), x = r.q2, aq = A.bestSet(x)[0], neuQ = r.old + r.alpha * (r.T.q - r.old), crop = [7, 1, 4, 3];
      const upd = (t, v) => W(`${f(r.old)} + ${LS.a} · (${f(t)} + ${f(-r.old)}) = ${f(v)}`), okU = (t, v) => same(rd(r.old, 2) + LS.a * (rd(t, 2) - rd(r.old, 2)), v, 2) && same(r.r + rd(t === r.target ? r.nx : x[aq], 2), t, 2);
      return { s, r, rs, rq, S, Q, neuQ, ok: r.a === 1 && r.a2 === 2 && !A.bestSet(x).includes(2) && r.old < 0 && okU(r.target, r.neu) && okU(r.T.q, neuQ) && rs.goal && rq.goal && rs.moves > rq.moves, loop: { from: 1, to: 3, ask: 'Keep learning?', back: 'Yes: go on from the next cell', on: 'no' }, list: [
        { t: 'Move', d: 'Take one ε-greedy step and see what the world answers.', alt: 'A part of the cliff world with the step from one cell to the next', tex: "s,\\ a\\ \\longrightarrow\\ r,\\ s'",
          draw: (ctx, w, h, C) => { const v = grid(ctx, w, h, C, m, { crop, on: s }); v.move(s, r.s2, C.gold, 4, 0.26); v.agent(s, v.cs * 0.17); PG.text(ctx, 's', v.X(s) - v.cs * 0.33, v.Y(s) - v.cs * 0.3, { C, bold: true, size: 14, align: 'center' }); PG.text(ctx, 's′', v.X(r.s2) + v.cs * 0.3, v.Y(r.s2) - v.cs * 0.3, { C, bold: true, size: 14, align: 'center' }); v.frame(r.s2, C.purple, 2.5, [5, 3]); },
          n: [`From ${N(name(m, s))} the agent goes →, pays ${N(f(r.r, 0))} and lands in ${N(name(m, r.s2))}, right above the cliff.`, `Its table said ${N(`Q = ${f(r.old)}`)} for this move.`] },
        { t: 'Look ahead', d: 'Take one value x from the next cell.', alt: 'The four values of the next cell, and which one each method takes', tex: "\\begin{gathered}\\text{SARSA: }x=Q(s',a')\\\\[2pt]\\text{Q-learning: }x=\\max_a Q(s',a)\\end{gathered}",
          draw: (ctx, w, h, C) => { const c = Math.min(h - 10, w * 0.58), X = 6, Y = (h - c) / 2, P = [[X, Y], [X + c, Y], [X + c, Y + c], [X, Y + c]], o = [X + c / 2, Y + c / 2], mx = Math.max(...x.map(Math.abs)); x.forEach((q, a) => { const p = P[a], z = P[(a + 1) % 4]; ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(p[0], p[1]); ctx.lineTo(z[0], z[1]); ctx.closePath(); ctx.fillStyle = PG.mix(C.surface, C.rose, 0.08 + 0.5 * Math.abs(q) / mx); ctx.fill(); ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.stroke(); });
            x.forEach((q, a) => PG.text(ctx, `${GLY[a]} ${f(q)}`, o[0] + DX[a] * c * 0.29, o[1] + DY[a] * c * 0.35, { C, size: 12, bold: a === aq || a === r.a2, align: 'center' }));
            [[aq, C.orange, 'Q-learning', 'the best'], [r.a2, C.blue, 'SARSA', 'the next a′']].forEach(([a, col, t, u]) => { const y = o[1] + DY[a] * c * 0.35; PG.arrow(ctx, X + c + 8, y, o[0] + c * 0.27, y, { color: col, lw: 2.4 }); PG.text(ctx, t, X + c + 11, y - 8, { C, bold: true, size: 12, color: col }); PG.text(ctx, u, X + c + 11, y + 8, { C, size: 11.5, color: C.ink2 }); }); },
          n: [`The next move a′ happens to be a random one: ${GLY[r.a2]}, off the cliff. <b>SARSA</b> takes its value, ${N(f(r.nx))}.`, `<b>Q-learning</b> counts on the best move, ${GLY[aq]}: ${N(f(x[aq]))}.`] },
        { t: 'Update', d: 'Go a part α of the way from the old value to the <b>target</b> r + γx.', alt: 'The old value, the target and the new value of both methods', tex: '\\begin{gathered}Q(s,a)\\leftarrow Q(s,a)\\\\[2pt]+\\alpha\\,[\\,r+\\gamma x-Q(s,a)\\,]\\end{gathered}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [{ name: 'old', v: r.old, color: C.slate }, { name: 'SARSA target', v: r.target, color: C.blue, on: false }, { name: 'SARSA new', v: r.neu, color: C.blue, on: true }, { name: 'Q-l. target', v: r.T.q, color: C.orange, on: false }, { name: 'Q-l. new', v: neuQ, color: C.orange, on: true }], { name: 86, num: 48 }),
          n: [`SARSA: target ${W(`${f(r.r, 0)} + ${par(r.nx)} = ${f(r.target)}`)}, new ${upd(r.target, r.neu)}`, `Q-learning would get the target ${N(f(r.T.q))}, new ${upd(r.T.q, neuQ)}`] },
        { t: 'Done', d: 'Follow the best-known moves from S.', alt: 'Two routes: SARSA goes around, Q-learning goes along the edge', tex: '\\pi(s)=\\arg\\max_a\\,Q(s,a)',
          draw: (ctx, w, h, C) => { const H = h / 2; [[S, rs, 'SARSA', C.blue, null], [Q, rq, 'Q-learning', C.orange, [7, 4]]].forEach(([L, p, t, col, dash], j) => { PG.text(ctx, `${t}: ${p.moves} moves`, 6, j * H + 10, { C, bold: true, size: 12, color: col }); const v = grid(ctx, w, h, C, m, { V: L.V(), vmax: 60, box: [0, j * H + 17, w, H - 18] }); v.path(p.cells, col, 3.2, dash); ctx.beginPath(); ctx.arc(v.X(g.start), v.Y(g.start), 4.5, 0, 7); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4; ctx.stroke(); }); },
          n: [`After ${E} episodes each, <b>SARSA</b> walks around (${rs.moves} moves) and <b>Q-learning</b> along the edge (${rq.moves}).`, 'Bad surprises like this one made SARSA avoid the edge.'] }] };
    },
    dyna() {
      const m = mdp('room'), g = m.g, one = after('room', 'dyna', SEED.dyna, 1), real = one.lastAny, s = at('room', 6, 6), r = one.lastAt[s], D = after('room', 'dyna', SEED.dyna, 2), Q = after('room', 'q', SEED.dyna, 2), good = L => m.S.filter(t => L.V()[t] > 1e-12), gd = good(D), gq = good(Q), first = L => L.lengths.slice(0, 10).reduce((a, b) => a + b, 0);
      const D10 = after('room', 'dyna', SEED.dyna, 10), Q10 = after('room', 'q', SEED.dyna, 10), known = one.seen.map(k => [Math.floor(k / 4), k % 4]), tiny = (ctx, v, C, [t, a], on) => PG.arrow(ctx, v.X(t) + DX[a] * v.cs * 0.08, v.Y(t) + DY[a] * v.cs * 0.08, v.X(t) + DX[a] * v.cs * 0.4, v.Y(t) + DY[a] * v.cs * 0.4, { color: on ? C.purple : C.ink2, lw: on ? 3 : 1.5, head: on ? 8 : 5 });
      return { r, real, one, gd, gq, ok: real.term && r.kind === 'plan' && r.s2 === real.s && real.old === 0 && same(real.neu, 0.5, 9) && same(r.r + m.gamma * rd(real.neu, 2), r.target, 9) && same(rd(r.old, 2) + LS.a * (rd(r.target, 2) - rd(r.old, 2)), r.neu, 9), loop: { from: 1, to: 3, ask: 'Keep learning?', back: 'Yes: make the next real move', on: 'no' }, list: [
        { t: 'Move', d: 'One real step, and one Q-learning update.', alt: 'The first trip, ending at the goal', tex: '\\begin{gathered}Q(s,a)\\leftarrow Q(s,a)\\\\[2pt]+\\alpha\\,[\\,r+\\gamma x-Q(s,a)\\,]\\end{gathered}',
          draw: (ctx, w, h, C) => { const v = grid(ctx, w, h, C, m, { on: real.s }); v.path(one.trail, PG.rgba(C.gold, 0.75), 2.6); v.move(real.s, real.s2, C.ink, 3, 0.2); v.agent(real.s, v.cs * 0.2); },
          n: [`The last move of the first trip: from ${N(name(m, real.s))} into the goal. ${W(`0 + ${LS.a} · (1 − 0) = ${f(real.neu)}`)}`, `It took ${one.lengths[0]} moves to get here.`] },
        { t: 'Remember', d: 'Write down what this move did: its reward and where it led.', alt: 'An arrow for every move the agent remembers', tex: "\\hat M(s,a)\\leftarrow(r,\\,s')",
          draw: (ctx, w, h, C) => { const v = grid(ctx, w, h, C, m, {}); known.forEach(k => tiny(ctx, v, C, k, false)); tiny(ctx, v, C, [real.s, real.a], true); },
          n: [`This memory is the <b>model</b>. After ${one.lengths[0]} moves it holds ${known.length} pairs of cell and move (arrows).`, 'The newest one is purple.'] },
        { t: 'Replay', d: 'Do this n times: pick a remembered pair at random and update it once.', alt: 'The corner with the goal, enlarged: a replayed move, one cell before the goal move',tex: "\\begin{gathered}(r,\\,s')=\\hat M(s,a)\\\\[2pt]\\text{the update of step 1}\\end{gathered}",
          draw: (ctx, w, h, C) => { const v = grid(ctx, w, h, C, m, { V: one.V(), vmax: 1, on: s, nums: true, crop: [4, 3, 4, 3] }); v.move(s, r.s2, C.purple, 4, 0.26); },
          n: [`Here n = ${LS.n}. One replay picks ${N(name(m, s))} →. It leads to the cell now worth ${N(f(real.neu))}: target ${W(`${f(r.r)} + ${m.gamma} · ${f(real.neu)} = ${f(r.target)}`)}`, `Its old value was ${N(f(r.old))}, from one earlier move. New: ${W(`${f(r.old)} + ${LS.a} · (${f(r.target)} + ${f(-r.old)}) = ${f(r.neu, 3)}`)}, or about ${N(f(r.neu))}.`] },
        { t: 'Result', d: 'Good news travels back from the goal after few real moves.', alt: 'The values after two episodes, with the cells Q-learning knows framed', rule: 'teal: worth more than 0', draw: (ctx, w, h, C) => { const v = grid(ctx, w, h, C, m, { V: D.V(), vmax: 1, pi: policy(m, D).map((p, t) => (gd.includes(t) ? p : null)) }); gq.forEach(t => v.frame(t, C.blue, 3)); },
          n: [`After 2 episodes, ${gd.length} cells are teal. Q-learning without replay has ${gq.length} (blue frames).`, `Real moves in 10 episodes: ${N(String(first(D10)))} with replay, ${N(String(first(Q10)))} without.`] }] };
    }
  };
  // one trip, its return added up from the end (lesson 1)
  const RETURN = () => {
    const t = TRIP(), m = t.m, g = m.g, n = t.r.length, line = i => W(`${f(t.r[i])} + ${m.gamma} · ${i === n - 2 ? '1' : f(t.G[i + 1])} = ${f(t.G[i])}`);
    return { ok: t.r.every((r, i) => i === n - 1 || same(r + m.gamma * rd(t.G[i + 1], 2), t.G[i], 2)) && same(t.G[0], t.b.V[g.start], 9), alt: 'The return from every cell of the trip', intro: `The return of that trip with γ = ${m.gamma}. Work from the end backward, one move at a time.`,
      draw: (ctx, w, h, C) => { const v = grid(ctx, w, h, C, m, {}); t.P.slice(0, -1).forEach((s, i) => { PG.text(ctx, f(t.G[i]), v.X(s), v.Y(s) - (i ? 0 : v.cs * 0.12), { C, bold: true, size: 11.5, align: 'center' }); }); },
      steps: [`The last move enters the goal: ${N('+1')}.`, `One move before: ${line(n - 2)}.`, `Two more: ${line(n - 3)} and ${line(n - 4)}.`, `The first move, from S: ${line(0)}.`],
      so: `So S is worth ${N(f(t.G[0]))} on this route. In the lab the tile V(start) shows it as ${N(f(t.b.V[g.start], 3))}, because no route does better.` };
  };
  // the average of the last 10 returns, as the thick line of the lab's learning curve
  const smooth = R => { let s = 0; return R.map((r, i) => { s += r; if (i >= 10) s -= R[i - 10]; return s / Math.min(10, i + 1); }); };
  const JUDGE = () => {
    const k = STEPS.td(), a = smooth(k.S.returns), b = smooth(k.Q.returns), lo = -150;
    return { alt: 'Learning curves of SARSA and Q-learning on the cliff', intro: `SARSA against Q-learning on the cliff: the two agents of lesson 5 (seed ${SEED.cliff}). The curves average the last 10 episodes.`,
      draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 1, x1: a.length, y0: lo, y1: 0 }, { x: 'episode', y: 'sum of rewards', xt: [[1, '1'], [50, '50']], yt: [[lo, f(lo, 0)], [-75, '−75'], [0, '0']] }); K.clip(ctx, w, v.Y(lo) + 1, () => { K.line(ctx, v, b.map((y, i) => [i + 1, y]), C.orange, 2, [5, 3]); K.line(ctx, v, a.map((y, i) => [i + 1, y]), C.blue, 2.2); }); },
      steps: [`${K.dot('blue', 'SARSA')} (solid): mean of the last 20 sums ${N(f(last20(k.S)))}.`, `${K.dot('orange', 'Q-learning')} (dashed): ${N(f(last20(k.Q)))}. It keeps falling off while it explores.`, `But without exploring, its route costs ${k.rq.moves}, and SARSA’s costs ${k.rs.moves}.`],
      so: 'Q-learning found the shorter route but earned less in the last 20 episodes. Which one is better depends on whether the falls are real.' };
  };
  const TAB = { small: 'Slippery world', room: 'Empty room', cliff: 'Cliff', windy: 'Wind' }, COLS = [['mc', 'orange'], ['sarsa', 'teal'], ['esarsa', 'purple'], ['q', 'blue'], ['dyna', 'green']];
  const cell = (w, m) => after(w, m, SEED.table, 100), score = (w, m) => last20(cell(w, m)), top = w => Math.max(...COLS.map(([m]) => score(w, m)));
  const moves10 = n => after('room', n ? 'dyna' : 'q', SEED.dyna, 10, n).lengths.reduce((a, b) => a + b, 0);
  const startWorth = (w, gam) => once('g' + w + gam, () => { const g = A.clone(mdp(w).g); g.gamma = gam; const m = A.build(g); return A.solveVI(m, 1e-12).V[g.start]; });

  /* ---------- the lessons ---------- */
  const T = {
    title: 'Learning to act, from zero',
    lead: 'No notes needed. The pictures are real runs, and every button opens the same world in the lab above.',
    lab: s => ({ vi: 'vi', pi: 'pi', pe: 'pi', mc: 'mc', sarsa: 'td', esarsa: 'td', q: 'td', dyna: 'dyna' }[s.m]),
    lessons: [
      { id: 'start', short: 'Start here', title: 'What reinforcement learning does', color: 'slate', aspect: '4/3',
        def: '<b>Reinforcement learning (RL)</b> means learning which action to take by trying things and collecting rewards. Nobody shows the right answer: after every move the learner only gets a number.',
        idea: 'The learner is the <b>agent</b>. Here it lives in a grid. The cell it stands in is its <b>state</b>. Its <b>action</b> is one of four moves: up, right, down or left. In this lesson every move goes where you aim. Every move pays a <b>reward</b>, and the agent wants to collect as much as it can.',
        film: () => { const t = TRIP(), m = t.m; return [
          [(ctx, w, h, C) => { const v = grid(ctx, w, h, C, m, { words: true, S: 'ring' }); v.agent(m.g.start); }, `<b>The world.</b> The agent (gold) starts at S. The goal and the pit end the trip. Every other move costs ${f(-m.g.step)}.`, 'The small world with its start, wall, pit and goal'],
          [(ctx, w, h, C) => { const v = grid(ctx, w, h, C, m, {}); t.P.slice(0, -1).forEach((s, i) => { const up = t.P[i + 1] === s - m.g.W, x = v.X(s), y = v.Y(s), c = v.cs; if (up) PG.arrow(ctx, x - c * 0.3, y + c * 0.3, x - c * 0.3, y - c * 0.36, { color: C.gold, lw: 4, head: 11 }); else PG.arrow(ctx, x - c * 0.3, y + c * 0.2, x + c * 0.38, y + c * 0.2, { color: C.gold, lw: 4, head: 11 }); if (c >= 50) PG.text(ctx, (t.r[i] > 0 ? '+' : '') + f(t.r[i], t.r[i] === 1 ? 0 : 2), x + (up ? c * 0.12 : 0), y - (up ? 0 : c * 0.14), { C, bold: true, size: 12.5, align: 'center' }); }); }, `<b>One trip</b>, called an <b>episode</b>: ${t.r.length} moves. Each pays ${f(m.g.step)}, the last one +1.`, 'One trip from the start to the goal'],
          [(ctx, w, h, C) => grid(ctx, w, h, C, m, { V: t.b.V, nums: true, pi: t.b.pi, vmax: 1 }), '<b>The answer.</b> A <b>policy</b> says which way to go in every cell (arrows). The <b>value</b> of a cell is the total you can expect from there.', 'The best arrows and the value of every cell']]; },
        how: ['<b>Settings:</b> choose a world and a method. In Run, <b>Reset</b>, then <b>Play</b>, or one <b>Sweep</b> or <b>Step</b>, shows it working.', '<b>Picture:</b> teal cells are worth more than 0, rose cells less. Goals and pits show the reward for entering, not a value. The purple dashes follow the arrows from S, as if every move went where it aims.', '<b>Inspector:</b> click a cell to see its calculation. Cells are named (column, row) from the top left, so S is (1, 3).', '<b>Tabs on top:</b> Detective draws one calculation as boxes, Storyteller replays it, Showdown compares two learners, and Guess first tests you.'],
        tex: 'G_t=r_{t+1}+\\gamma\\,r_{t+2}+\\gamma^2\\,r_{t+3}+\\dots',
        sym: 'The total is called the <b>return</b> \\(G_t\\): all rewards \\(r\\) after step \\(t\\), added up. The <b>discount</b> \\(\\gamma\\) (gamma), a number from 0 to 1, makes later rewards count less: one more factor \\(\\gamma\\) for every move you wait.',
        work: RETURN, set: preset('still', 'vi'), run: 'Slow',
        watch: 'Slip, the chance that a move goes sideways, is set to 0 here (the note under the world describes slip 0.20). The lab works out the value of every cell. At the end the tile V(start) shows 0.519, the return of the trip in the lesson.',
        ask: ['What happens with a smaller γ?', () => `Rewards that are far away fade. With γ = 0.5 the start is worth ${f(startWorth('still', 0.5))} instead of ${f(startWorth('still', 0.9))}: a goal ${TRIP().r.length} moves away no longer pays for the walk. With γ near 1 the agent looks far ahead.`] },

      { id: 'vi', short: 'Value iteration', title: 'Value iteration', color: 'blue', aspect: '4/3',
        def: '<b>Value iteration</b> finds the best value of every cell by repeating one small calculation until the values settle. It must know the <b>rules</b> of the world: where each move can end, how likely that is, and what it pays.',
        idea: 'A cell is worth the reward of its best move plus the discounted value of where that move ends. This calculation is the <b>Bellman backup</b> of the cell. Doing it once in every cell is a <b>sweep</b>, and with every sweep the news of the goal spreads one cell further.',
        sym: '\\(s\\) is the cell, \\(a\\) a move, \\(s\'\\) a cell where it can end and \\(p\\) the probability of that. \\(r\\) is the reward and \\(\\gamma\\) the discount, here 0.9. \\(V_k(s)\\) is the value after \\(k\\) sweeps, and \\(Q(s,a)\\) the value of one move. Goals and pits end the trip, so nothing is added after them. The chart in the lab shows max |ΔV|, the largest change of a sweep.',
        choose: 'the <b>discount γ</b> and the world: its rewards and its <b>slip</b>, the chance to go sideways',
        pick: () => `Take γ close to 1 when far rewards matter. Here S is worth ${f(startWorth('small', 0.7))}, ${f(startWorth('small', 0.9))} and ${f(startWorth('small', 1))} for γ = 0.7, 0.9 and 1. With γ below 1 the values settle. With γ = 1 they can grow forever, for example if every step pays a positive reward.`,
        good: 'a best policy, when you know the rules and can list all cells', bad: 'unknown rules; worlds with far too many states, such as chess',
        set: preset('small', 'vi'), run: 'Slow', watch: 'Teal spreads from the goal, one cell per sweep, and the change in the chart shrinks. For the numbers of the lesson: Reset, press Sweep twice, then click cell (3, 1).',
        ask: ['Why is S worth less here than in lesson 1?', () => `The best trip there was worth ${f(best('still').V[mdp('still').g.start])}, here S is worth ${f(best('small').V[mdp('small').g.start])}. The only difference is the slip. Some moves go sideways, which costs time and sometimes ends in the pit. A value is an average over all these cases.`] },

      { id: 'pi', short: 'Policy iteration', title: 'Policy iteration', color: 'purple', aspect: '4/3',
        def: '<b>Policy iteration</b> starts with any policy, measures how good it is, improves every arrow, and repeats. The measuring part is called <b>policy evaluation</b>.',
        idea: 'Value iteration improves numbers; this method improves <b>arrows</b>. It also needs the rules of the world. Methods that compute with known rules are called <b>dynamic programming (DP)</b>.',
        sym: '\\(\\pi\\) (pi) is the policy, and \\(\\pi(a\\mid s)\\) the chance that it takes move \\(a\\) in cell \\(s\\). \\(V_\\pi\\) and \\(Q_\\pi\\) are the values if you follow \\(\\pi\\) from then on; \\(Q_\\pi(s,a)\\) is one backup, as in lesson 2. arg max means “the move with the largest value”. \\(\\pi\'\\) is the improved policy.',
        choose: '<b>how to evaluate</b>: with repeated sweeps, or with one <b>exact linear solve</b> (one equation per cell, all solved together)',
        pick: () => `The exact solve is handy for small worlds: here ${STEPS.pi().R.length} rounds, against ${best('small').sweeps} sweeps of value iteration. But one solve is far more work than one sweep, so large worlds use sweeps.`,
        good: 'a best policy in few rounds; measuring a policy you already have', bad: 'unknown rules; many states',
        set: preset('small', 'pi', { pie: 'exact' }), run: 'Slow', watch: 'The lab evaluates, then improves, in turns. The bars count the arrows that changed: 9, 1, 1, 0. For step 2 of the lesson: Reset, press Sweep once and click cell (3, 3).',
        ask: ['Can I measure a policy without improving it?', () => 'Yes. Choose “Policy evaluation” as the algorithm. It measures the uniform random policy or your own arrows: pick “Your arrows”, then the Arrow tool, and click cells to turn them.'] },

      { id: 'mc', short: 'Monte Carlo', title: 'Monte Carlo control', color: 'orange', aspect: '4/3',
        def: '<b>Monte Carlo control</b> learns from complete trips. It plays an episode, looks at the return that followed each move, and averages. The name comes from the casino: it learns from random samples.',
        idea: 'From here on the agent does <b>not</b> know the rules. It only has a table \\(Q(s,a)\\): how good was move \\(a\\) in cell \\(s\\) so far? At first every entry is 0.',
        sym: '\\(G_t\\) is the return after step \\(t\\), and \\(N\\) counts how many returns this cell and move have so far, at most one per episode. (“Times taken” in the Inspector also counts repeats.) With the factor \\(1/N\\), the update gives their mean. \\(\\varepsilon\\) is the chance of a random move: that is how the agent <b>explores</b>.',
        choose: '<b>ε</b>, how often to explore, and the <b>step cap</b>, which cuts off endless trips',
        pick: () => 'Common values of ε are 0.05 to 0.2. With 0 the agent can get stuck with the first thing that worked. With a large ε it sees more of the world but earns less on the way.',
        good: 'short trips; it uses real returns, not guesses', bad: 'long or endless trips: it learns nothing until a trip ends or is cut off, and a cut-off trip misses the rewards that would have followed',
        set: preset('small', 'mc', { seed: SEED.mc }), watch: 'Scroll down to Method. Press “+1 episode” three times, then click cell (1, 1): the Inspector shows the average of step 3. For step 4: Reset, then press “+100” three times.',
        ask: ['Why not always take the best-known move?', () => 'The table is wrong at first. An agent that tries nothing else can repeat its first lucky route and miss a better one. Trying new things is <b>exploration</b>, using what you know is <b>exploitation</b>, and ε sets the mix.'] },

      { id: 'td', short: 'SARSA, Q-learning', title: 'Learning after every move', color: 'teal', aspect: '4/3',
        def: 'The methods <b>SARSA</b> (state, action, reward, state, action) and <b>Q-learning</b> do not wait for the end of a trip. They update after every move, from the reward and from their own estimate of the next cell. This is <b>temporal-difference (TD)</b> learning.',
        idea: () => `The world is now a cliff: a move costs 1, a step off the edge costs 100 and puts you back at S. The two methods differ in one detail: <b>which next move they count on</b>. The step shown is one from SARSA’s run with seed ${SEED.cliff}.`,
        sym: '\\(a\'\\) is the move the agent really makes next in \\(s\'\\). \\(x\\) is the borrowed estimate: using a guess to improve a guess is called <b>bootstrapping</b>. \\(\\alpha\\) (alpha) is the <b>step size</b>, here 0.5, and \\(\\gamma\\) is 1. The part in brackets, target minus old value, is the <b>error</b> \\(\\delta\\). If \\(s\'\\) ends the trip, \\(x=0\\).',
        facts: () => [['SARSA', '<b>on-policy</b>: it learns the value of what it really does, random moves included, so it keeps a distance'], ['Q-learning', '<b>off-policy</b>: it learns the value of the best moves, whatever it does while exploring'], ['Expected SARSA', `takes the average over all next moves, weighted by their ε-greedy chances. Its target here is ${N(f(STEPS.td().r.T.exp))}, with less luck in it`], ['You choose', '<b>α</b> and <b>ε</b>. A large α learns fast but jumps around: take a smaller one when moves slip. An <b>ε decay</b> below 1 lowers ε after every episode']],
        set: preset('cliff', 'sarsa', { cmp: 'q', seed: SEED.cliff }), watch: 'Scroll down to Method and press “+100”. A is SARSA, B is Q-learning, and the purple dashes are their routes. Click cell (9, 3) in A: the Inspector shows the update of the lesson, with all three targets.',
        ask: ['Would they still differ if the agent never explored?', () => 'Their targets would agree. Without random moves, the next move \\(a\'\\) is the best-known one, so from the same table both take the same \\(x\\). Two runs can still drift apart, because SARSA picks its next move before the update and Q-learning after it.'] },

      { id: 'dyna', short: 'Dyna-Q', title: 'Dyna-Q', color: 'green', aspect: '4/3',
        def: '<b>Dyna-Q</b> is Q-learning with a memory. It writes down what every move did, and between real moves it replays these memories. Learning from replayed moves is called <b>planning</b>.',
        idea: 'A real move can be slow or costly: think of a robot. Replaying a memory costs almost nothing. The world here is an empty room of 8 × 6 cells without slip, and the goal is in the corner.',
        sym: '\\(\\hat M\\) is the learned <b>model</b>: for each cell and move, the last reward \\(r\\) and next cell \\(s\'\\) it saw. \\(x=\\max_a Q(s\',a)\\) as in Q-learning, or 0 at the goal. \\(n\\) is the number of <b>planning steps</b> after each real move. With \\(n=0\\), Dyna-Q is Q-learning.',
        choose: '<b>n</b>, the number of replays per real move',
        pick: () => `More replays usually save real moves, with less and less gain, but single runs vary. With seed ${SEED.dyna} the first 10 episodes take ${moves10(0)}, ${moves10(5)}, ${moves10(10)} and ${moves10(50)} real moves for n = 0, 5, 10 and 50.`,
        good: 'worlds where real moves are expensive', bad: 'worlds with chance: this memory keeps only the last outcome and treats it as certain',
        set: preset('room', 'dyna', { cmp: 'q', seed: SEED.dyna }), watch: 'Scroll down to Method, press “+1 episode” and click cell (6, 6) in A, the Dyna-Q grid: a planning update made it 0.195. Press it again: teal spreads much faster in A than in B, Q-learning.',
        ask: ['What if the world changes after the agent learned it?', () => 'The memory is then wrong until the agent tries that move again and overwrites the old entry. Replaying a wrong memory teaches wrong values, so Dyna-Q still needs to explore.'] },

      { id: 'choose', short: 'Judge and choose', title: 'Is it good, and which method?', color: 'gold', aspect: '4/3',
        def: '<b>Judging a learner</b> means asking two things: how much reward does it collect <b>while it learns</b>, and how good is the <b>policy it ends with</b>? The two can disagree.',
        idea: 'Five learners in four worlds, 100 episodes each. The number is the average sum of rewards in the last 20 episodes, and higher is better. The picture shows the learned route from S. Click one to open it in the lab, then press “+100”.',
        table: {
          note: 'One run each, with seed 1, α = 0.5, ε = 0.1 and n = 10. A green frame is within 10% of the best in its row. Other seeds give other numbers. In the medians of 40 seeds, expected SARSA stays best on the cliff and Dyna-Q in the wind, while in the slippery world only Dyna-Q stands apart, as the worst (unlike this single run). The route follows the best-known moves, each to its most likely cell. If it stops halfway, it came back to a cell it had been in; a real trip may still get out by a slip or a random move. Monte Carlo often gets stuck in endless trips on the cliff and in the wind: they are cut off after 500 moves.',
          rows: Object.keys(TAB).map(k => [k, TAB[k]]), cols: COLS.map(([m, c]) => [m, NAME[m], c]), metric: 'average sum of rewards', show: s => f(s), hi: (s, w) => s >= top(w) - 0.1 * Math.abs(top(w)), score,
          draw: (w, m) => (ctx, W2, h, C) => { const L = cell(w, m), M2 = mdp(w), v = grid(ctx, W2, h, C, M2, { V: L.V() }), p = routeOf(M2, L).cells; v.path(p, C.ink, 2.2); ctx.beginPath(); ctx.arc(v.X(p[0]), v.Y(p[0]), 3.2, 0, 7); ctx.fillStyle = C.blue; ctx.fill(); },
          set: (w, m) => preset(w, m, { seed: SEED.table }), watch: (w, m) => `${NAME[m]}, world “${TAB[w]}”. Scroll down to Method and press “+100”: the tile Avg last 20 shows ${f(score(w, m))}, as in the table. Then try “New seed” and “+100” again.`
        },
        tex: '\\frac{1}{20}\\sum_{\\text{last 20}}(r_1+r_2+\\dots)',
        sym: 'This is the tile <b>Avg last 20</b>: add up the rewards of an episode, without discount, and take the mean over the last 20 episodes. The lab calls this sum “return” too, but nothing is discounted in it. The chart under the grid, the <b>learning curve</b>, shows this sum for every episode.',
        work: JUDGE,
        tree: { q: 'Do you know the rules: where every move can end, and what it pays?', ways: [
          ['Yes', 'What do you want?', [['The value of one policy', 'Policy evaluation', 'purple'], ['The best policy, simple sweeps', 'Value iteration', 'blue'], ['The best policy, few rounds', 'Policy iteration', 'purple']]],
          ['No', 'What matters most?', [['Reward while learning', 'SARSA, expected SARSA', 'teal'], ['The best route in the end', 'Q-learning', 'blue'], ['Few real moves, no slip', 'Dyna-Q', 'green'], ['Short trips, real returns only', 'Monte Carlo', 'orange']]]] },
        own: '<b>Your own world:</b> start from “Empty 8 × 6” and paint walls, pits, goals and wind with the tools. Run every setting with a few seeds before you believe a difference. If a curve jumps around, lower α. If the route never reaches the goal, raise ε or play more episodes.',
        set: preset('cliff', 'sarsa', { cmp: 'q', seed: SEED.cliff, mx: 'showdown' }), watch: 'This is the Showdown tab. Under Method, press “+100”, then read the table under the two grids: routes and average sums of rewards (“average return”) side by side. Dashed purple frames mark cells where the two disagree.',
        ask: ['Why can the shorter route have the worse average?', () => { const k = STEPS.td(); return `In the last 20 episodes the agent still explores. On a route right next to the cliff, one random move in the wrong direction costs 100. Here that gives ${f(last20(k.Q))} for Q-learning and ${f(last20(k.S))} for SARSA. Switch exploring off after learning, and the shorter route wins: −${k.rq.moves} against −${k.rs.moves}.`; }] }
    ],
    words: [['agent', 'the learner that moves through the world; the yellow dot'], ['state', 'the situation the agent is in; here the cell'], ['action', 'one of the four moves'], ['reward', 'the number a move pays, given when you enter a cell'], ['return', 'all rewards that follow, added up, later ones discounted'], ['Last return, Avg last 20', 'tiles with the plain sum of rewards of an episode, without discount: the last one, and the mean of the last 20'], ['discount γ', 'the factor that makes later rewards count less'], ['episode', 'one trip from S to an end'], ['terminal', 'a cell that ends the episode, such as the goal; its value is 0'], ['Markov decision process (MDP)', 'the full description of such a world: states, actions, probabilities, rewards and discount'], ['policy', 'the rule that picks a move in every cell; the arrows'], ['greedy', 'taking the move with the largest known value'], ['greedy path', 'the route from S when every move is greedy and ends in its most likely cell; the purple dashes'], ['V(s)', 'the value of a cell: the return you can expect from it'], ['Q(s, a)', 'the value of making move a in cell s; the lab draws four triangles per cell'], ['visits', 'how often the agent entered a cell'], ['slip', 'the chance that a move goes sideways, half of it to each side'], ['wind', 'a push upward by 0, 1 or 2 cells in a column'], ['reward per step', 'what every ordinary move pays, usually a small cost'], ['a pit that resets', 'it pays its penalty and puts you back at S, and the episode goes on'], ['dynamic programming (DP)', 'methods that compute with the known rules'], ['Bellman backup', 'the calculation of a new value from the values of the next cells'], ['landing', 'a cell where a move can end'], ['sweep', 'one backup in every cell'], ['max |ΔV|', 'the largest change of any value in a sweep'], ['converged, stable', 'nothing changes any more'], ['exact linear solve', 'finding the values of a policy by solving one equation per cell, all together'], ['ε-greedy', 'mostly the best-known move, sometimes a random one'], ['ε decay', 'a factor that lowers ε after every episode; 1 keeps it fixed'], ['step size α', 'how far one update moves the old value toward the target'], ['target', 'the number an update moves toward: r + γ x'], ['bootstrap', 'to use your own estimate of the next cell in the target; the x'], ['error δ', 'the target minus the old value'], ['temporal-difference (TD) learning', 'updating after every move from the next estimate'], ['on-policy, off-policy', 'learning about the moves you really make, or about the best ones'], ['model', 'knowledge of what each move does'], ['planning update', 'an update from memory, without a real move'], ['step cap', 'the number of moves after which an episode is cut off'], ['seed', 'the number that fixes the random choices, so a run can be repeated'], ['Compare with, rival', 'a second learner (B) in the same world, with the same seed'], ['N(s, a)', 'how often move a was made in cell s'], ['learning curve', 'the sum of rewards of every episode: thin line each episode, thick line the average of the last 10'], ['log scale', 'every step on the axis is a factor, not a difference, so tiny changes stay visible'], ['V(s) + arrows, Q(s, a), Visits', 'the three views of the grid, under Show'], ['★ in the Inspector', 'the greedy move of this cell'], ['π(a|s)', 'the chance that the agent takes move a in cell s'], ['Slow, Normal, Walk, Fast, Max', 'the speed of Play'], ['New seed', 'starts again with other random choices'], ['Pinned, clear', 'the Inspector stays on the clicked cell until you clear it'], ['the parts that add up', 'the bars in the Detective tab that split a value into reward and future']]
  };
  T.lessons.forEach(l => { l.steps = STEPS[l.id]; });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = [TRIP, STEPS.vi, STEPS.pi, STEPS.mc, STEPS.td, STEPS.dyna].concat(Object.keys(TAB).flatMap(w => COLS.map(([m]) => () => cell(w, m))), [0, 5, 10, 50].map(n => () => moves10(n)), () => { startWorth('small', 0.7); startWorth('small', 1); startWorth('still', 0.5); });
  (window.PG_TUT = window.PG_TUT || {}).rl = T;
})();
