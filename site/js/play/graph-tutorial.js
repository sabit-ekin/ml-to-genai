/* The tutorial of the Graph neural network lab: the content only (tutorial.js lays it out). Every picture and number is computed here
   with graph-algo.js on the same graphs, seeds and settings the "Show it in the lab" buttons open, so tutorial and lab agree.
   Lessons 2, 3, 4 and 9 follow node 3 of the lab's small irregular graph; lessons 1 and 7 follow node 8 of the lab's graph of 60 nodes. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.graph, K = PG.tut, { f, par, same, rd, N, W } = K, once = K.memo();
  const pct = v => Math.round(100 * v) + '%', T3 = 2;                       // T3 = node 3, counted from 0
  const add = (L, d) => L.map((v, i) => (i ? (v < 0 ? ` − ${f(-v, d)}` : ` + ${f(v, d)}`) : f(v, d))).join('');   // a sum with real minus signs
  const okSum = (L, s, d) => same(L.reduce((t, v) => t + rd(v, d), 0), s, d);

  /* ---------- the runs ---------- */
  const g = A.load('mix'), nG = g.pos.length;                                // the lab's first graph: 7 nodes, target node 3
  const mat = (k, self) => once('m' + k + self, () => A.matrix(k, nG, g.edges, self !== false));
  const lay = (k, L) => once('h' + k + L, () => A.layers(mat(k), g.x, L));
  const msgs = k => once('s' + k, () => A.messages(mat(k), g.x, T3));
  const nbs = A.neighbors(g, T3), dt = A.dt(g);
  // Part B exactly as the lab opens it: seed 4 draws the graph and the starting weights; both networks train for 200 epochs
  const SEED = 4, OPT = { kind: 'two', mu: 0.1, sig: 0.6, nl: 4, deg: 4, seed: SEED }, V8 = 7, LN = 9;   // V8 = node 8 (a test node), LN = node 10, its labeled neighbor
  const copy = o => JSON.parse(JSON.stringify(o));
  const runB = () => once('B', () => {
    const D = A.makeB(OPT), P = A.newPair(D, SEED), first = { N: copy(P.A.N), F: P.A.F };
    A.stepPair(P); const one = copy(P.A.N); while (A.epoch(P) < A.EPOCHS) A.stepPair(P);
    const last = R => { const wrong = D.y.map((c, i) => i).filter(i => !D.lab[i] && M.argmax(R.F.P[i]) !== D.y[i]), n = D.n - D.train; return { F: R.F, hist: R.hist, wrong, n, right: n - wrong.length, acc: R.hist[R.hist.length - 1].acc, loss: R.hist[R.hist.length - 1].loss }; };
    return { D, first, one, A: last(P.A), B: last(P.B) };
  });
  // the lab's panel "Many graphs, every mixing": graphs with seeds 1 to 10, both networks trained on each
  const CASES = {
    a: { name: '10% between classes', K: 'two', sig: 0.6, mu: 0.1 }, b: { name: '70% between', K: 'two', sig: 0.6, mu: 0.7 }, c: { name: '100% between', K: 'two', sig: 0.6, mu: 1 },
    d: { name: '3 classes, 100% between', K: 'three', sig: 0.6, mu: 1 }, e: { name: 'Clear features, 10% between', K: 'two', sig: 2, mu: 0.1 }
  };
  const one = (k, s) => once(['sw', k, s].join(), () => { const q = CASES[k], same0 = k === 'b' || k === 'c' ? one('a', s).mlp : null; return A.sweepOne({ kind: q.K, sig: q.sig, nl: 4, deg: 4 }, q.mu, s, same0); });
  const TEN = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], accs = (k, m) => TEN.map(s => one(k, s)[m]), mean = L => L.reduce((s, v) => s + v, 0) / L.length, avg = (k, m) => mean(accs(k, m));
  const linkOf = k => { const q = CASES[k], o = { p: 'B' }; if (q.K !== 'two') o.d = q.K; if (q.mu !== 0.1) o.mu = q.mu; if (q.sig !== 0.6) o.sg = q.sig; return o; };
  // Part C on the graph of Part A: 32 layers, plain (A) and with 20% of the input added back (B)
  const AL = 0.2, DEEP = 32;
  const deep = () => once('C', () => {
    const X = A.featC(g), S = A.sparse(mat('gcn')), HA = A.propagate(S, X, DEEP, 'none', 0), HB = A.propagate(S, X, DEEP, 'input', AL), HP = A.propagate(S, X, DEEP, 'prev', AL), e = H => H.map(h => A.energy(S, h));
    return { X, S, HA, HB, EA: e(HA), EB: e(HB), EP: e(HP), lim: A.limit(g, X), rate: A.eigs(g).rate };
  });

  // the scenarios of Parts A and B: a hub with five leaves without and with self-loops; the graphs with seeds 1 to 20 at 10% mixing for 2, 4 and 8 edges per node
  const star = () => once('star', () => { const q = A.load('star'), run = self => A.layers(A.matrix('mean', 6, q.edges, self), q.x, 60); return { g: q, no: run(false).slice(0, 7), yes: run(true) }; });
  const TW = Array.from({ length: A.MANY }, (_, i) => i + 1), deg = (d, s) => (d === 4 && s <= 10 ? one('a', s) : once(['dg', d, s].join(), () => A.sweepOne({ kind: 'two', sig: 0.6, nl: 4, deg: d }, 0.1, s, d === 4 ? null : deg(4, s).mlp)));
  // the area of the bell curve up to z, by Simpson's rule
  const cdf = z => { const n = 200, k = z / n; let s = 0; for (let i = 0; i <= n; i++) s += (i === 0 || i === n ? 1 : i % 2 ? 4 : 2) * Math.exp(-((i * k) ** 2) / 2); return 0.5 + s * k / 3 / Math.sqrt(2 * Math.PI); };
  // a scenario of the lab as the example of a lesson
  const scn = (key, v) => { const s = A.scenario(key); return Object.assign(A.scenarioSet(s, s.variants.findIndex(q => q.key === v)), { sn: key, sv: v }); };

  /* ---------- drawing ---------- */
  const CLS = C => [C.orange, C.teal, C.gold], paint = (C, v) => PG.mix(C.surface, v < 0 ? C.blue : C.orange, 0.12 + 0.5 * Math.min(1, Math.abs(v) / A.VMAX));
  function pill(ctx, C, s, x, y, col) { ctx.font = `700 11px ${C.font}`; const w = ctx.measureText(s).width + 8; ctx.beginPath(); ctx.rect(x - w / 2, y - 8.5, w, 17); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.stroke(); PG.text(ctx, s, x, y + 0.5, { C, size: 11, bold: true, align: 'center' }); }
  // the small graph. o = { val: i => text in the node, tone: i => a number that colors it, on: [strong nodes], edge(u, v) => [color, width, dash], into: { j: text on the edge j → node 3 }, col, arrows, self: text on the own loop }
  function net(ctx, w, h, C, o) {
    const r = Math.min(17, w / 13.5), pad = r + 6, X = p => pad + (w - 2 * pad) * p[0], Y = p => pad + (h - 2 * pad - 12) * p[1], P = g.pos.map(p => [X(p), Y(p)]), t = P[T3], col = o.col || C.teal, soft = i => o.on && !o.on.includes(i);
    g.edges.forEach(([u, v]) => { const hot = o.into && (u === T3 || v === T3), e = (o.edge && o.edge(u, v)) || [hot ? col : PG.rgba(C.slate, 0.5), hot ? 2.6 : 1.4]; ctx.beginPath(); ctx.setLineDash(e[2] || []); ctx.moveTo(...P[u]); ctx.lineTo(...P[v]); ctx.strokeStyle = e[0]; ctx.lineWidth = e[1]; ctx.stroke(); ctx.setLineDash([]); });
    if (o.self) { ctx.beginPath(); ctx.arc(t[0], t[1] - r * 1.4, r * 0.72, 0, 7); ctx.strokeStyle = col; ctx.lineWidth = 2.6; ctx.stroke(); }
    if (o.arrows) nbs.forEach(j => { const d = Math.hypot(P[j][0] - t[0], P[j][1] - t[1]), a = [(P[j][0] - t[0]) / d, (P[j][1] - t[1]) / d]; PG.arrow(ctx, t[0] + a[0] * (r + 14), t[1] + a[1] * (r + 14), t[0] + a[0] * (r + 4), t[1] + a[1] * (r + 4), { color: col, lw: 2.6, head: 9 }); });
    P.forEach(([x, y], i) => {
      ctx.globalAlpha = soft(i) ? 0.35 : 1;
      if (i === T3) { ctx.beginPath(); ctx.arc(x, y, r + 3.5, 0, 7); ctx.strokeStyle = C.gold; ctx.lineWidth = 3.4; ctx.stroke(); }
      const v = o.tone ? o.tone(i) : 0; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.fillStyle = o.tone ? paint(C, v) : PG.mix(C.surface, col, 0.16); ctx.fill(); ctx.strokeStyle = o.tone ? (v < 0 ? C.blue : C.orange) : col; ctx.lineWidth = 1.7; ctx.stroke();
      PG.text(ctx, o.val(i), x, y + 0.5, { C, size: 11, bold: true, align: 'center' }); PG.text(ctx, i === T3 && !o.into ? 'node 3' : String(i + 1), x, y + r + (i === T3 ? 12 : 8), { C, size: 11, bold: i === T3, align: 'center', halo: true, color: i === T3 ? C.ink : C.ink2 }); ctx.globalAlpha = 1;
    });
    if (o.into) nbs.forEach(j => { if (o.into[j]) pill(ctx, C, o.into[j], P[j][0] + 0.45 * (t[0] - P[j][0]), P[j][1] + 0.45 * (t[1] - P[j][1]), col); });
    if (o.self) pill(ctx, C, o.self, t[0], t[1] - r * 2.5, col);
  }
  // any small graph. o = { val, tone (as above), self: a loop at every node, edge(u, v), col, bare: small nodes }
  function small(ctx, w, h, C, G, o) {
    const r = o.bare ? Math.min(12, w / 18) : Math.min(17, w / 13.5), pad = r + (o.self ? 16 : 8), P = G.pos.map(p => [pad + (w - 2 * pad) * p[0], pad + (h - 2 * pad) * p[1]]);
    G.edges.forEach(([u, v]) => { const e = (o.edge && o.edge(u, v)) || [PG.rgba(C.slate, 0.6), 1.8]; ctx.beginPath(); ctx.moveTo(...P[u]); ctx.lineTo(...P[v]); ctx.strokeStyle = e[0]; ctx.lineWidth = e[1]; ctx.stroke(); });
    P.forEach(([x, y], i) => {
      if (o.self) { ctx.beginPath(); ctx.arc(x + r * 0.95, y - r * 0.95, r * 0.6, 0, 7); ctx.strokeStyle = C.teal; ctx.lineWidth = 2.2; ctx.stroke(); }
      const v = o.tone ? o.tone(i) : 0; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.fillStyle = o.tone ? paint(C, 2 * v) : PG.mix(C.surface, o.col, 0.16); ctx.fill(); ctx.strokeStyle = o.tone ? C.orange : o.col; ctx.lineWidth = 1.7; ctx.stroke(); PG.text(ctx, o.val(i), x, y + 0.5, { C, size: 11, bold: true, align: 'center' });
    });
  }
  const ledger = (m, col, d) => (ctx, w, h, C) => K.hbars(ctx, w, h, C, m.list.map(q => ({ name: q.j === T3 ? 'itself' : 'node ' + (q.j + 1), v: q.p, text: f(q.p, d), color: q.p < 0 ? C.rose : C[col] })).concat({ name: 'sum', v: m.sum, text: f(m.sum, d), color: C.purple, on: true }), { name: 50, num: 44, zero: true });
  // the graph of 60 nodes, placed and colored as in the lab. o = { cls: i => class or −1 (gray), cross: [wrong nodes], ring: node, only: nodes and edges that stay strong }
  function big(ctx, w, h, C, D, o) {
    const p = 13, X = q => p + (w - 2 * p) * q[0], Y = q => p + (h - 2 * p) * q[1], P = D.pos.map(q => [X(q), Y(q)]), r = Math.max(3.2, w / 62), cc = CLS(C), far = i => o.only && !o.only.includes(i);
    D.edges.forEach(([u, v]) => { const x = D.y[u] !== D.y[v], on = o.ring != null && (u === o.ring || v === o.ring) && o.only; ctx.beginPath(); ctx.setLineDash(x && o.truth ? [4, 3] : []); ctx.moveTo(...P[u]); ctx.lineTo(...P[v]); ctx.strokeStyle = PG.rgba(x && o.truth ? C.rose : C.slate, on ? 1 : o.only ? 0.14 : o.faint ? 0.16 : 0.42); ctx.lineWidth = on ? 2.4 : 1; ctx.stroke(); });
    ctx.setLineDash([]);
    P.forEach(([x, y], i) => {
      const k = o.cls(i); ctx.globalAlpha = far(i) ? 0.22 : 1; PG.marker(ctx, x, y, k < 0 ? r * 0.85 : r * 1.1, Math.max(0, k), k < 0 ? PG.mix(C.surface, C.slate, 0.55) : cc[k], C.surface, 1); ctx.globalAlpha = 1;
      if (o.lab && D.lab[i]) { ctx.beginPath(); ctx.arc(x, y, r + 3, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.7; ctx.stroke(); }
    });
    (o.cross || []).forEach(i => { const [x, y] = P[i], q = r * 0.95, go = () => { ctx.beginPath(); ctx.moveTo(x - q, y - q); ctx.lineTo(x + q, y + q); ctx.moveTo(x + q, y - q); ctx.lineTo(x - q, y + q); ctx.stroke(); }; ctx.strokeStyle = C.surface; ctx.lineWidth = 4.4; go(); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; go(); });
    if (o.ring != null) { const [x, y] = P[o.ring]; ctx.beginPath(); ctx.arc(x, y, r + 6, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.6; ctx.stroke(); }
    return P;
  }
  // the two features of every node as arrows, as in Part C; dashed: the start
  function arrows(ctx, w, h, C, H, col) {
    const k0 = deep(), pad = 26, X = p => 14 + (w - 14 - pad - 14) * p[0], Y = p => pad + 12 + (h - 2 * pad - 16) * p[1], k = Math.min(36, w / 6.4) / Math.max(...k0.X.map(q => Math.hypot(...q)));
    g.edges.forEach(([u, v]) => { ctx.beginPath(); ctx.moveTo(X(g.pos[u]), Y(g.pos[u])); ctx.lineTo(X(g.pos[v]), Y(g.pos[v])); ctx.strokeStyle = PG.rgba(C.slate, 0.4); ctx.lineWidth = 1.3; ctx.stroke(); });
    g.pos.forEach((p, i) => {
      const x = X(p), y = Y(p), s = k0.X[i], v = H[i];
      if (H !== k0.X) { ctx.beginPath(); ctx.setLineDash([3, 3]); ctx.moveTo(x, y); ctx.lineTo(x + k * s[0], y - k * s[1]); ctx.strokeStyle = PG.rgba(C.slate, 0.85); ctx.lineWidth = 1.5; ctx.stroke(); ctx.setLineDash([]); }
      if (i === T3) { ctx.beginPath(); ctx.arc(x, y, 9, 0, 7); ctx.strokeStyle = C.gold; ctx.lineWidth = 3; ctx.stroke(); }
      ctx.beginPath(); ctx.arc(x, y, 4.5, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = C.slate; ctx.lineWidth = 1.7; ctx.stroke();
      PG.arrow(ctx, x, y, x + k * v[0], y - k * v[1], { color: col, lw: 2.8, head: 8 }); PG.text(ctx, String(i + 1), x - 2, y + 17, { C, size: 11, bold: i === T3, align: 'center', color: i === T3 ? C.ink : C.ink2, halo: true });
    });
  }

  /* ---------- the lessons, step by step ---------- */
  // Every step: name (t), what happens (d), picture (draw, alt), formula (tex) and the same step in numbers (n). ok: the shown arithmetic holds.
  const names = L => L.map(j => j + 1).join(', ').replace(/, (\d+)$/, ' and $1');
  const hops = (a, b) => { const d = g.pos.map(() => -1), q = [a]; d[a] = 0; while (q.length) { const u = q.shift(); A.neighbors(g, u).forEach(v => { if (d[v] < 0) { d[v] = d[u] + 1; q.push(v); } }); } return d[b]; };
  const STEPS = {
    mean() {
      const m = msgs('mean'), H = lay('mean', 2), into = {}; m.list.forEach(q => (into[q.j] = f(q.p)));
      const two = g.pos.map((_, i) => i).filter(i => hops(T3, i) === 2);
      return { m, H, ok: m.list.length === 5 && m.list.every(q => same(q.w, 0.2, 9) && same(0.2 * rd(q.x, 2), q.p, 2)) && okSum(m.list.map(q => q.p), m.sum, 2) && same(H[1][T3], m.sum, 9) && two.length === 2, loop: { from: 2, to: 4, ask: 'Another layer?', back: 'Yes: send the new values' }, list: [
        { t: 'Start', d: 'Every node holds a number. The gold ring marks the <b>target</b>, the node you follow.', alt: 'Seven nodes with their values; node 3 has a gold ring', tex: 'h_1,\\ h_2,\\ \\dots,\\ h_n',
          draw: (ctx, w, h, C) => net(ctx, w, h, C, { val: i => f(g.x[i]), tone: i => g.x[i] }),
          n: [`Follow <b>node 3</b>. It holds ${N(f(g.x[T3]))}.`, `Its edges lead to nodes ${names(nbs)}: these are its <b>neighbors</b>.`] },
        { t: 'Send', d: 'Every neighbor sends its value times a weight. The node also sends to itself.', alt: 'Four messages on their way to node 3', tex: 'w_{ij}=\\frac{1}{d_i+1}',
          draw: (ctx, w, h, C) => net(ctx, w, h, C, { val: i => f(g.x[i]), tone: i => g.x[i], on: [T3].concat(nbs), into, arrows: true }),
          n: [`4 neighbors and itself make 5 senders. Each has the weight ${N('1 / 5 = 0.2')}. Nodes 6 and 7 have no edge to node 3: weight 0.`, m.list.map(q => `${q.j === T3 ? 'Itself' : 'Node ' + (q.j + 1)}: ${N(`0.2 · ${par(q.x)} = ${f(q.p)}`)}`).join('<br>')] },
        { t: 'Add up', d: 'The sum of the messages is the new value.', alt: 'The five messages as bars and their sum', tex: 'h_i^{\\text{new}}=\\sum_j w_{ij}\\,h_j', draw: ledger(m, 'teal', 2),
          n: [`${W(`${add(m.list.map(q => q.p), 2)} = ${f(m.sum)}`)}`, '\\(\\sum_j\\) means: add up over all senders \\(j\\). The weights add up to 1, so this is an <b>average</b> of the five values.'] },
        { t: 'All at once', d: 'Every node does the same at the same moment. That is one <b>layer</b>.', alt: 'The graph with the new values after one layer', tex: '\\mathbf h^{\\text{new}}=\\tilde D^{-1}(A+I)\\,\\mathbf h',
          draw: (ctx, w, h, C) => net(ctx, w, h, C, { val: i => f(H[1][i]), tone: i => H[1][i] }),
          n: [`Node 3 goes from ${N(f(H[0][T3]))} to ${N(f(H[1][T3]))}, and node 4 from ${N(f(H[0][3]))} to ${N(f(H[1][3]))}.`, `With a second layer, news from nodes ${names(two)}, two edges away, reaches node 3. It then holds ${N(f(H[2][T3]))}.`] }] };
    },
    gcn() {
      const S = mat('gcn'), m = msgs('gcn'), H = lay('gcn', 1), into = {}; m.list.forEach(q => (into[q.j] = f(q.w, 3)));
      const calc = q => N(`${f(q.x)} / √(${dt[T3]} · ${dt[q.j]}) = ${f(q.p, 3)}`), w3 = m.list.map(q => q.w);
      return { m, H, ok: m.list.every(q => same(q.x / Math.sqrt(dt[T3] * dt[q.j]), q.p, 9)) && okSum(m.list.map(q => q.p), m.sum, 3) && okSum(w3, m.wsum, 3), loop: { from: 2, to: 4, ask: 'Another layer?', back: 'Yes: same weights, new values' }, list: [
        { t: 'Count', d: 'Count the edges of every node, and add 1 for the node itself.', alt: 'The graph with the degree plus one in every node', tex: '\\tilde d_i=d_i+1',
          draw: (ctx, w, h, C) => net(ctx, w, h, C, { val: i => String(dt[i]), col: C.blue }),
          n: [`Node 3 has ${dt[T3] - 1} edges, so its number is ${N(`${dt[T3] - 1} + 1 = ${dt[T3]}`)}.`, `Its neighbors: ${nbs.map(j => `node ${j + 1} has ${N(String(dt[j]))}`).join(', ')}.`] },
        { t: 'Weigh', d: 'Divide by the square roots of the counts at <b>both</b> ends.', alt: 'The weights on the edges into node 3; a neighbor with few edges gets a larger one', tex: '\\hat A_{ij}=\\frac{1}{\\sqrt{\\tilde d_i\\,\\tilde d_j}}',
          draw: (ctx, w, h, C) => net(ctx, w, h, C, { val: i => String(dt[i]), col: C.blue, on: [T3].concat(nbs), into, edge: (u, v) => (u === T3 || v === T3 ? [C.blue, 14 * S[u][v]] : null) }),
          n: [`Node 1: ${N(`1 / √(${dt[T3]} · ${dt[0]}) = ${f(S[T3][0], 3)}`)}`, `Node 4: ${N(`1 / √(${dt[T3]} · ${dt[3]}) = ${f(S[T3][3], 3)}`)}`, 'Node 4 has more edges, so its voice is turned down. Without an edge the weight is 0.'] },
        { t: 'Add up', d: 'Weight times value, added over the neighbors and the node itself.', alt: 'The five weighted messages as bars and their sum', tex: 'h_i^{\\text{new}}=\\sum_j \\hat A_{ij}\\,h_j', draw: ledger(m, 'blue', 3),
          n: [m.list.map(q => `${q.j === T3 ? 'Itself' : 'Node ' + (q.j + 1)}: ${calc(q)}`).join('<br>'), `Sum: ${W(`${add(m.list.map(q => q.p), 3)} = ${f(m.sum, 3)}`)}`] },
        { t: 'All at once', d: 'One table holds every weight. Row 3 belongs to node 3.', alt: 'The table of weights, seven by seven, with row 3 outlined', tex: '\\begin{gathered}\\mathbf h^{\\text{new}}=\\hat A\\,\\mathbf h\\\\[2pt]\\hat A=\\tilde D^{-1/2}(A+I)\\tilde D^{-1/2}\\end{gathered}',
          draw: (ctx, w, h, C) => { const v = K.heat(ctx, w, h, C, S, { color: C.blue, rows: S.map((_, i) => String(i + 1)), cols: S.map((_, i) => String(i + 1)), pl: 20, max: 0.75 }); S[T3].forEach((q, j) => { if (q) PG.text(ctx, f(q).replace(/^0/, ''), v.X(j), v.Y(T3), { C, size: 11, bold: true, align: 'center' }); }); ctx.strokeStyle = C.gold; ctx.lineWidth = 3; ctx.strokeRect(v.X(0) - v.cw / 2 - 1, v.Y(T3) - v.ch / 2 - 1, v.cw * nG + 1, v.ch + 1); },
          n: [`Row 3 adds up to ${W(`${add(w3, 3)} = ${f(m.wsum, 3)}`)}, not to 1. So this is a <b>weighted sum</b>, not an average.`, 'Empty cell: no edge, no message.'] }] };
    },
    sage() {
      const m = msgs('sage'), nv = nbs.map(j => g.x[j]), s = nv.reduce((a, b) => a + b, 0), mn = s / nv.length, own = g.x[T3], q = { gcn: msgs('gcn'), mean: msgs('mean'), sage: m }, mine = k => q[k].list[0].w, into = {}; nbs.forEach(j => (into[j] = '¼'));
      return { ok: same(m.sum, own / 2 + mn / 2, 9) && same(rd(own / 2, 4) + rd(mn / 2, 4), m.sum, 4) && same(mn, rd(mn, 3), 9) && same(rd(s, 2) / 4, mn, 4) && ['gcn', 'mean', 'sage'].every(k => q[k].list[0].j === T3), q, list: [
        { t: 'Keep half', d: 'Half of the new value comes from the node itself.', alt: 'Node 3 alone, with a loop marked one half', tex: '\\tfrac12\\,h_i',
          draw: (ctx, w, h, C) => net(ctx, w, h, C, { val: i => f(g.x[i]), tone: i => g.x[i], on: [T3], col: C.purple, self: '½' }),
          n: [`Node 3 holds ${N(f(own))}, so it keeps ${N(`½ · ${f(own)} = ${f(own / 2)}`)}.`] },
        { t: 'Ask around', d: 'Take the plain mean of the neighbors, without the node.', alt: 'The four neighbors of node 3, each with weight one quarter', tex: '\\frac{1}{d_i}\\sum_{j\\in\\mathcal N(i)} h_j',
          draw: (ctx, w, h, C) => net(ctx, w, h, C, { val: i => f(g.x[i]), tone: i => g.x[i], on: nbs, into, arrows: true, col: C.teal }),
          n: [`${W(`(${add(nv, 2)}) / ${nv.length} = ${f(mn, 3)}`)}`, `Half of it counts: ${N(`½ · ${f(mn, 3)} = ${f(mn / 2, 4)}`)}.`] },
        { t: 'Combine', d: 'Add the two halves.', alt: 'Two bars, itself and neighbors, and their sum', tex: '\\begin{gathered}h_i^{\\text{new}}=\\tfrac12\\,h_i\\\\+\\tfrac12\\cdot\\tfrac{1}{d_i}\\textstyle\\sum_{j\\in\\mathcal N(i)}h_j\\end{gathered}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [{ name: 'itself', v: own / 2, text: f(own / 2, 3), color: C.purple }, { name: 'neighbors', v: mn / 2, text: f(mn / 2, 3), color: C.teal }, { name: 'sum', v: m.sum, text: f(m.sum, 3), color: C.slate, on: true }], { name: 68, num: 46 }),
          n: [`${W(`${f(own / 2, 4)} + ${f(mn / 2, 4)} = ${f(m.sum, 4)}`)}, which the lab shows as ${N(f(m.sum, 3))}.`, 'The weights add up to 1: again an average.'] },
        { t: 'Compare', d: 'The same node under all three rules. How loud is its own voice?', alt: 'Stacked bars of the weights: the share of the node itself is 0.2, 0.2 and 0.5', rule: 'weight of the node itself',
          draw: (ctx, w, h, C) => { const R = [['GCN', 'gcn'], ['mean', 'mean'], ['GraphSAGE', 'sage']], x0 = 8, k = (w - 20) / 1.3, rh = (h - 26) / 3; R.forEach(([t, key], i) => { const y = 8 + i * rh; let x = x0; PG.text(ctx, t, x0, y + 9, { C, size: 12, bold: true }); PG.text(ctx, `new: ${f(q[key].sum, 3)}`, w - 8, y + 9, { C, size: 11.5, align: 'right' }); q[key].list.forEach((z, j) => { const bw = k * z.w, bh = Math.min(26, rh - 30); ctx.fillStyle = j ? PG.rgba(C.teal, 0.4) : C.purple; ctx.fillRect(x, y + 20, bw - 1.5, bh); if (!j) PG.text(ctx, f(z.w, 1), x + bw / 2, y + 20 + bh / 2, { C, size: 12, bold: true, align: 'center', color: C.surface }); x += bw; }); }); const y = h - 10; ctx.fillStyle = C.purple; ctx.fillRect(8, y - 5, 10, 10); PG.text(ctx, 'itself', 22, y, { C, size: 11 }); ctx.fillStyle = PG.rgba(C.teal, 0.4); ctx.fillRect(68, y - 5, 10, 10); PG.text(ctx, 'neighbors', 82, y, { C, size: 11 }); },
          n: [`Itself: ${N(f(mine('gcn'), 1))} (GCN), ${N(f(mine('mean'), 1))} (mean), ${N(f(mine('sage'), 1))} (GraphSAGE).`, `New values: ${N(f(q.gcn.sum, 3))}, ${N(f(q.mean.sum, 3))} and ${N(f(m.sum, 3))}.`] }] };
    },
    loops() {
      const s = star(), no = s.no, yes = s.yes, hub = 0, leaf = 1, gap = H => H.map(h => h[hub] - h[leaf]), G = gap(yes), end = 10 / 16;
      const pic = (H, l, self) => (ctx, w, h, C) => small(ctx, w, h, C, s.g, { val: i => f(H[l][i]), tone: i => H[l][i], self });
      return { s, G, ok: no.every((h, l) => h[hub] === l % 2 && h[leaf] === (l + 1) % 2) && G.every((q, l) => !l || same(q, -G[l - 1] / 3, 9)) && same(yes[1][hub], 5 / 6, 9) && same(yes[1][leaf], 0.5, 9) && [hub, leaf].every(i => same(yes[60][i], end, 9)), loop: { from: 1, to: 2, ask: 'Another layer?', back: 'Yes: swap again', on: 'no' }, list: [
        { t: 'Start', d: 'A hub holds 0. Its five neighbors, the leaves, hold 1.', alt: 'A star: the hub in the middle holds 0, five leaves around it hold 1', tex: 'h_{\\text{hub}}=0,\\quad h_{\\text{leaf}}=1', draw: pic(no, 0),
          n: ['The rule of this lesson is the plain mean of lesson 2, but at first <b>without</b> the node itself.'] },
        { t: 'Swap', d: 'Every node takes the mean of its neighbors only.', alt: 'After one layer the hub holds 1 and all leaves hold 0', tex: 'h_i^{\\text{new}}=\\frac{1}{d_i}\\sum_{j\\in\\mathcal N(i)}h_j', draw: pic(no, 1),
          n: [`Hub: ${N('(1 + 1 + 1 + 1 + 1) / 5 = 1')}.`, `Leaf: its only neighbor is the hub, so ${N('0 / 1 = 0')}.`, 'The next layer swaps them back. This goes on forever.'] },
        { t: 'Count yourself', d: 'Now every node also sends its value to itself: a <b>self-loop</b>.', alt: 'The star with a loop at the hub, after one layer: the hub holds 0.83, the leaves 0.50', tex: 'h_i^{\\text{new}}=\\frac{1}{d_i+1}\\Bigl(h_i+\\sum_{j\\in\\mathcal N(i)}h_j\\Bigr)', draw: pic(yes, 1, true),
          n: [`Hub: ${N(`(0 + 5 · 1) / 6 = ${f(yes[1][hub], 3)}`)}.`, `Leaf: ${N(`(1 + 0) / 2 = ${f(yes[1][leaf], 3)}`)}.`] },
        { t: 'Settle', d: 'The difference between hub and leaf gets smaller at every layer.', alt: 'The hub and the leaves over six layers: both curves swing with smaller and smaller steps toward 0.625', tex: 'h_{\\text{hub}}-h_{\\text{leaf}}\\;\\to\\;-\\tfrac13\\,(h_{\\text{hub}}-h_{\\text{leaf}})',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 6, y0: 0, y1: 1.02 }, { x: 'layer', y: 'value', xt: [[0, '0'], [2, '2'], [4, '4']], yt: [[0, '0'], [0.5, '0.5'], [1, '1']] }); K.seg(ctx, v, [0, end], [6, end], C.gold, 2, [4, 3]); [[leaf, C.orange, 1], [hub, C.teal, 0]].forEach(([i, col, m]) => { const P = yes.slice(0, 7).map((q, l) => [l, q[i]]); K.line(ctx, v, P, col, 2.6); P.forEach(p => PG.marker(ctx, v.X(p[0]), v.Y(p[1]), 4, m, col, C.surface, 1)); }); PG.text(ctx, 'hub', v.X(0.35), v.Y(0.12), { C, size: 12, bold: true, color: C.teal, halo: true }); PG.text(ctx, 'leaf', v.X(0.35), v.Y(0.96), { C, size: 12, bold: true, color: C.orange, halo: true }); },
          n: [`The difference after 0, 1, 2, 3 layers: ${N(G.slice(0, 4).map(q => f(q, 3).replace('-', '−')).join(', '))}. Each is −1/3 of the one before.`, `Both end at ${N(`10 / 16 = ${f(end, 3)}`)}: a mean in which every node counts with its number of edges plus 1. The hub counts 6 · 0, the five leaves 2 · 1 each.`] }] };
    },
    reach() {
      const c = A.load('chain'), n = c.pos.length, H = once('chain', () => A.layers(A.matrix('gcn', n, c.edges, true), c.x, 6)), first = i => H.findIndex(h => h[i] !== 0), p = 1 / Math.sqrt(6), hop = [1, 2, 3, 4].map(L => once('see' + L, () => { let s = new Set([V8]); for (let l = 0; l < L; l++) { const q = new Set(s); s.forEach(u => A.neighbors(runB().D, u).forEach(v => q.add(v))); s = q; } return s.size; }));
      const grid = (rows, mark) => (ctx, w, h, C) => { const v = K.heat(ctx, w, h - 16, C, H.slice(0, rows).map(r => r.map(q => Math.sign(q) * Math.sqrt(Math.abs(q)))), { rows: H.slice(0, rows).map((_, l) => 'layer ' + l), cols: c.x.map((_, i) => String(i + 1)), pl: 48, color: C.orange, neg: C.blue, max: 1, on: mark }); PG.text(ctx, 'node →', w - 5, v.Y(rows - 1) + v.ch / 2 + 10, { C, size: 11, align: 'right', color: C.ink2 }); };
      return { H, hop, ok: [1, 2, 3].every(i => first(i) === i) && same(H[1][1], p, 9) && same(H[3][3], p / 9, 9) && same(rd(p, 3) / 9, H[3][3], 3) && first(6) === 1 && hop[3] < 60, loop: { from: 1, to: 2, ask: 'Another layer?', back: 'Yes: one edge farther', on: 'no' }, list: [
        { t: 'Start', d: 'Eight nodes in a row. Only the two ends hold a number.', alt: 'One row of eight cells: the first is orange, the last blue, the others empty', tex: '\\mathbf h=(1,0,0,0,0,0,0,-1)', draw: grid(1),
          n: [`Node 1 holds ${N('1')}, node 8 holds ${N('−1')}, the others 0. Follow <b>node 4</b>.`] },
        { t: 'One layer', d: 'News moves along one edge, not farther.', alt: 'Two rows: after one layer nodes 2 and 7 have a value too', tex: 'h_2=\\hat A_{21}\\,h_1=\\frac{1}{\\sqrt{2\\cdot 3}}', draw: grid(2, [[1, 1]]),
          n: [`Node 2 now holds ${N(`1 / √(2 · 3) = ${f(H[1][1], 3)}`)}.`, 'Node 3 has no neighbor with a number yet. It stays at exactly 0.'] },
        { t: 'More layers', d: 'Every layer adds one edge. The colored part grows like a triangle from each end.', alt: 'Seven rows for layers 0 to 6; the color reaches node 4 in the row of layer 3', tex: '\\begin{gathered}(\\hat A^{L})_{ij}=0\\ \\text{ if node } j\\text{ is}\\\\ \\text{more than } L \\text{ edges away}\\end{gathered}', draw: grid(7, [[3, 3]]),
          n: [`Node 4 is 3 edges from node 1. It hears of it in layer 3, and only softly: ${N(`${f(p, 3)} · 1/3 · 1/3 = ${f(H[3][3], 3)}`)}.`, 'Each stop on the way divides the message again.'] },
        { t: 'How many?', d: 'In a graph with many links the number of nodes in reach grows fast.', alt: 'Bars: the number of nodes in reach of node 8 after one to four layers, out of 60', rule: 'L layers see L edges far', draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, hop.map((q, i) => ({ name: i ? `${i + 1} layers` : '1 layer', v: q, text: String(q), color: C.blue, on: i === 1 })), { name: 58, num: 26, max: 60 }),
          n: [`In the graph of 60 nodes, node 8 sees ${N(String(hop[0]))} nodes with one layer (itself included), ${N(String(hop[1]))} with two, ${N(String(hop[2]))} with three and ${N(String(hop[3]))} with four.`, 'So two or three layers are often enough.'] }] };
    },
    votes() {
      const sg = 0.6, best = n => cdf(sg * Math.sqrt(n)), bell = (m, s) => x => Math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * Math.sqrt(2 * Math.PI)), acc = d => mean(TW.map(s => deg(d, s).gcn)), mlp = mean(TW.map(s => deg(4, s).mlp));
      const bells = n => (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -3, x1: 3, y0: 0, y1: 1 }, { x: 'feature', xt: [[-2, '−2'], [0, '0'], [2, '2']] }), sd = 1 / Math.sqrt(n), F2 = [[-sg, C.orange, 0], [sg, C.teal, 1]]; F2.forEach(([m, col]) => { ctx.beginPath(); ctx.moveTo(v.X(-3), v.Y(0)); for (let x = -3; x <= 3.001; x += 0.05) ctx.lineTo(v.X(x), v.Y(bell(m, sd)(x))); ctx.lineTo(v.X(3), v.Y(0)); ctx.closePath(); ctx.fillStyle = PG.rgba(col, 0.22); ctx.fill(); K.curve(ctx, v, bell(m, sd), col, 2.6); }); K.seg(ctx, v, [0, 0], [0, 1], C.ink2, 1.4, [4, 3]); F2.forEach(([m, col, k]) => PG.text(ctx, 'class ' + (k + 1), k ? w - 10 : 28, 12, { C, size: 11.5, bold: true, align: k ? 'right' : 'left', color: col })); };
      return { acc, mlp, best, ok: same(best(1), 0.7257, 3) && [2, 4, 8].every((d, i, L) => !i || acc(d) > acc(L[i - 1])), list: [
        { t: 'One node', d: 'A feature is the center of its class plus noise. The two classes overlap.', alt: 'Two wide bell curves around minus 0.6 and 0.6 that overlap a lot', tex: 'x_i=\\pm s+\\varepsilon_i,\\quad \\varepsilon_i\\sim\\mathcal N(0,1)', draw: bells(1),
          n: [`The signal is ${N(`s = ${sg}`)}, the noise has size 1.`, `Cut in the middle: even if you knew both centers, only ${N(pct(best(1)))} of the nodes would fall on the right side.`] },
        { t: 'Average', d: 'Average a node with 4 neighbors of its class. The centers stay, the noise shrinks.', alt: 'The same two bell curves, now narrow, with little overlap', tex: '\\text{noise of a mean of } n:\\ \\frac{1}{\\sqrt n}', draw: bells(5),
          n: [`Five values: the noise falls to ${N(`1 / √5 = ${f(1 / Math.sqrt(5), 3)}`)}.`, `Now ${N(pct(best(5)))} fall on the right side.`] },
        { t: 'More votes', d: 'Every neighbor of the same class is one more vote.', alt: 'A rising curve: the share on the right side against the number of neighbors, with dots at 0, 2, 4 and 8', tex: '\\text{right}=\\Phi\\bigl(s\\,\\sqrt{d+1}\\,\\bigr)',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 9, y0: 0.5, y1: 1 }, { x: 'neighbors', y: 'right side', xt: [[0, '0'], [2, '2'], [4, '4']], yt: [[0.5, '50%'], [0.75, '75%'], [1, '100%']] }); K.curve(ctx, v, d => best(d + 1), C.blue, 2.6); K.dots(ctx, v, [0, 2, 4, 8].map(d => [d, best(d + 1)]), C.blue, { r: 5, stroke: C.ink }); },
          n: [`0, 2, 4 and 8 neighbors: ${N([0, 2, 4, 8].map(d => pct(best(d + 1))).join(', '))}.`, `With no signal, ${N('s = 0')}, the formula gives 50% for any number of votes.`] },
        { t: 'In the lab', d: 'The trained networks do not know the centers, and 10% of the edges lead to the other class.', alt: 'Bars of the mean test accuracy: without edges, and with 2, 4 and 8 edges per node', rule: 'mean test accuracy of 20 graphs',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [{ name: 'no edges', v: mlp, text: pct(mlp), color: C.purple }].concat([2, 4, 8].map(d => ({ name: d + ' edges', v: acc(d), text: pct(acc(d)), color: C.blue, on: d === 4 }))), { name: 62, num: 36, max: 1 }),
          n: [`MLP: ${N(pct(mlp))}. GCN with about 2, 4 and 8 edges per node: ${N([2, 4, 8].map(d => pct(acc(d))).join(', '))}.`, 'The GCN mixes twice, so it also collects votes from neighbors of neighbors.'] }] };
    },
    shape() {
      const G = ['star', 'mix', 'two'].map(k => Object.assign({ k }, once('sh' + k, () => { const q = A.load(k), X = A.featC(q, A.GRAPHS[k].X2), S = A.sparse(A.matrix('gcn', q.pos.length, q.edges, true)), H = A.propagate(S, X, 16, 'none', 0), L = A.limit(q, X).H, d = H.map(h => Math.sqrt(h.reduce((t, r, i) => t + r.reduce((u, v, j) => u + (v - L[i][j]) ** 2, 0), 0))); return { g: q, d: d.map(v => v / d[0]), rate: A.eigs(q).rate }; })));
      const two = G[2].g, cut = once('cut', () => A.eigs(Object.assign({}, two, { edges: two.edges.filter(([u, v]) => !(u === 4 && v === 9)) })).rate), plus = once('plus', () => A.eigs(Object.assign({}, two, { edges: two.edges.concat([[2, 5]]) })).rate), NAMES = ['one hub', 'seven nodes', 'two groups'], cols = C => [C.orange, C.teal, C.blue], half = r => Math.log(0.5) / Math.log(r);
      return { G, cut, plus, half, ok: G.every(q => same(q.d[10] / q.d[9], q.rate, 2)) && G[0].rate < G[1].rate && G[1].rate < G[2].rate && same(cut, 0.5, 6) && plus < G[2].rate, list: [
        { t: 'Three graphs', d: 'How many edges lie between the two nodes that are farthest apart?', alt: 'Two groups of five nodes, joined by a single edge drawn thick and gold', tex: '\\text{longest way: } 2,\\ 3,\\ 5\\ \\text{edges}', draw: (ctx, w, h, C) => small(ctx, w, h, C, two, { val: i => String(i + 1), col: C.blue, bare: true, edge: (u, v) => (u === 4 && v === 9 ? [C.gold, 5] : null) }),
          n: [`One hub with five leaves: ${N('2')}. The graph of seven nodes: ${N('3')}. Two groups of five: ${N('5')}.`, 'The picture shows the two groups. Only one edge, the <b>bridge</b> between nodes 5 and 10, joins them.'] },
        { t: 'Measure', d: 'How far is every layer from the blurred end state of lesson 9?', alt: 'Three falling curves over 16 layers: one hub falls fastest, two groups slowest', tex: '\\frac{\\lVert H^{(l)}-H^{(\\infty)}\\rVert}{\\lVert H^{(0)}-H^{(\\infty)}\\rVert}',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 16, y0: 0, y1: 1 }, { x: 'layer', y: 'distance left', xt: [[0, '0'], [8, '8']], yt: [[0, '0'], [0.5, '0.5'], [1, '1']] }); G.forEach((q, i) => { K.line(ctx, v, q.d.map((y, l) => [l, y]), cols(C)[i], 2.8, [[], [7, 4], [2, 3]][i]); PG.marker(ctx, v.X(8), v.Y(q.d[8]), 4.5, i, cols(C)[i], C.surface, 1); }); [2, 1, 0].forEach((i, k) => { PG.text(ctx, NAMES[i], w - 10, 13 + 15 * k, { C, size: 11.5, bold: true, align: 'right', color: cols(C)[i] }); PG.marker(ctx, w - 88, 13 + 15 * k, 4, i, cols(C)[i], C.surface, 1); }); },
          n: [`After 8 layers there is left: ${G.map((q, i) => `${NAMES[i]} ${N(q.d[8] < 0.01 ? f(100 * q.d[8], 1) + '%' : pct(q.d[8]))}`).join(', ')}.`] },
        { t: 'One number', d: 'After a few layers the distance shrinks by the same factor every time.', alt: 'Bars of the shrink factor: 0.50, 0.74 and 0.94', tex: '\\begin{gathered}\\lVert H^{(l+1)}-H^{(\\infty)}\\rVert\\\\ \\approx|\\lambda|\\,\\lVert H^{(l)}-H^{(\\infty)}\\rVert\\end{gathered}', draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, G.map((q, i) => ({ name: NAMES[i], v: q.rate, text: f(q.rate, 3), color: cols(C)[i], on: i === 2 })), { name: 84, num: 42, max: 1 }),
          n: [`Layers until half of the distance is gone, ${N('ln 0.5 / ln |λ|')}: ${N(G.map(q => f(half(q.rate), 1)).join(', '))}.`, 'You find |λ| in the Inspector of Part C when you click the energy curve.'] },
        { t: 'The bridge', d: 'The narrow place sets the speed.', alt: 'Bars of the shrink factor of the two groups: without the bridge 0.50, with one bridge 0.94, with two 0.86', rule: 'shrink factor of the two groups', draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [{ name: 'cut', v: cut, text: f(cut, 3), color: C.slate }, { name: 'one bridge', v: G[2].rate, text: f(G[2].rate, 3), color: C.blue, on: true }, { name: 'two bridges', v: plus, text: f(plus, 3), color: C.teal }], { name: 84, num: 42, max: 1 }),
          n: [`Without the bridge each group blurs on its own, with factor ${N(f(cut, 3))}, but the groups never meet.`, `One more edge, from node 3 to node 6, lowers the factor from ${N(f(G[2].rate, 3))} to ${N(f(plus, 3))}.`] }] };
    },
    train() {
      const R = runB(), D = R.D, x = D.X[V8], P1 = R.A.F.P1[V8], c = D.y[V8], nb = A.neighbors(D, V8), z0 = R.first.F.Z2[V8], p0 = R.first.F.P[V8], p9 = R.A.F.P[V8], q0 = R.first.F.P[LN][D.y[LN]], cen = [[-0.8, -0.6], [0.8, 0.6]].map(q => q.map(v => v * OPT.sig)), dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), H = R.A.hist, at = v => N(`(${f(v[0])}, ${f(v[1])})`);
      const sm = z => { const e = z.map(v => Math.exp(rd(v, 2))); return e[c] / (e[0] + e[1]); };
      const w0 = R.first.N.W2, w1 = R.one.W2, cell = once('cell', () => { for (let u = 0; u < w0.length; u++) for (let k = 0; k < w0[0].length; k++) if (w0[u][k] > 0.1 && Math.abs(Math.abs(w1[u][k] - w0[u][k]) - A.LR) < 1e-5 && same(rd(w0[u][k], 2) + Math.sign(w1[u][k] - w0[u][k]) * A.LR, w1[u][k], 2)) return [u, k]; return null; });
      const [u, k] = cell || [0, 0], up = w1[u][k] > w0[u][k];
      return { R, nb, ok: !!cell && !D.lab[V8] && D.lab[LN] && nb.includes(LN) && same(sm(z0), p0[c], 2) && same(-Math.log(rd(q0, 3)), -Math.log(q0), 3) && [x, P1].every(q => same(dist(q.map(v => rd(v, 2)), cen[c].map(v => rd(v, 2))), dist(q, cen[c]), 1)) && M.argmax(p9) === c && M.argmax(R.B.F.P[V8]) !== c, loop: { from: 3, to: 4, ask: 'Epochs left?', back: 'Yes: predict again', on: 'no' }, list: [
        { t: 'Start', d: `${D.n} nodes, but only ${D.train} have a label.`, alt: 'A graph of 60 nodes; eight labeled ones are colored, node 8 is ringed', tex: '\\mathbf x_i,\\quad y_i\\ \\text{for } i\\in\\mathcal T',
          draw: (ctx, w, h, C) => big(ctx, w, h, C, D, { cls: i => (D.lab[i] ? D.y[i] : -1), lab: true, ring: V8 }),
          n: [`Follow <b>node 8</b> (thick ring). It has no label.`, `Its two features are ${at(x)}.`, 'Circle: class 1. Square: class 2. Gray: unknown.'] },
        { t: 'Mix', d: 'Mix every node with its neighbors, with the GCN weights.', alt: 'The features of node 8 and its neighbors in the plane; mixing moves node 8 toward the center of its class', tex: '\\hat A X',
          draw: (ctx, w, h, C) => { const all = nb.map(j => D.X[j]).concat([x, P1], cen), lo = i => Math.min(...all.map(q => q[i])) - 0.45, hi = i => Math.max(...all.map(q => q[i])) + 0.45, v = PG.view({ x0: lo(0), x1: hi(0), y0: lo(1), y1: hi(1) }, w, h, { equal: true, pad: 14 }), cc = CLS(C);
            nb.forEach(j => { K.seg(ctx, v, D.X[j], P1, PG.rgba(C.slate, 0.55), 1.2, [3, 3]); PG.marker(ctx, v.X(D.X[j][0]), v.Y(D.X[j][1]), 5, D.y[j], cc[D.y[j]], C.surface, 1); });
            cen.forEach((q, j) => { const a = v.X(q[0]), b = v.Y(q[1]); ctx.strokeStyle = cc[j]; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(a - 7, b); ctx.lineTo(a + 7, b); ctx.moveTo(a, b - 7); ctx.lineTo(a, b + 7); ctx.stroke(); });
            PG.arrow(ctx, v.X(x[0]), v.Y(x[1]), v.X(P1[0]), v.Y(P1[1]), { color: C.ink, lw: 2.6, head: 9 }); PG.marker(ctx, v.X(x[0]), v.Y(x[1]), 5, c, cc[c], C.surface, 1); K.ring(ctx, v, x, C, 9); PG.text(ctx, '8', v.X(x[0]) - 13, v.Y(x[1]) + 10, { C, bold: true, size: 13, halo: true, align: 'center' });
            PG.text(ctx, 'feature 1 →', w - 6, h - 9, { C, size: 11, align: 'right', color: C.ink2 }); PG.text(ctx, '↑ feature 2', 6, 10, { C, size: 11, color: C.ink2 }); },
          n: [`Node 8 moves from ${at(x)} to ${at(P1)}.`, `Each feature is mixed on its own, as in lesson 3. This is the first of the two mixes in step 3.`, `The + marks are the centers ${at(cen[0])} and ${at(cen[1])} around which the lab drew the features, with noise. The distance to the right center falls from ${N(f(dist(x, cen[c]), 1))} to ${N(f(dist(P1, cen[c]), 1))}.`] },
        { t: 'Predict', d: 'Two layers turn the mixed features into class probabilities.', alt: 'The network as boxes: mix, first weights, mix, second weights, probabilities', tex: '\\begin{gathered}H=\\varphi(\\hat A XW_1^{\\top}+\\mathbf b_1)\\\\Z=\\hat A HW_2^{\\top}+\\mathbf b_2\\\\P=\\operatorname{softmax}(Z)\\end{gathered}',
          draw: (ctx, w, h, C) => { const B = [['mix  Â', C.teal], ['W₁, b₁, ReLU: 8 units', C.orange], ['mix  Â', C.teal], ['W₂, b₂: 2 scores', C.orange], ['softmax: 2 probabilities', C.purple]], bh = Math.min(28, (h - 16) / 7), gap = (h - 14 - bh * 5) / 4, bw = Math.min(172, w - 24); B.forEach(([s, col], i) => { const y = 7 + i * (bh + gap); K.box(ctx, (w - bw) / 2, y, bw, bh, s, col, C); if (i < 4) PG.arrow(ctx, w / 2, y + bh + 1, w / 2, y + bh + gap - 2, { color: C.ink2, lw: 1.8, head: 6 }); }); },
          n: [`Training starts from random weights. They give node 8 the scores ${N(f(z0[0]))} and ${N(f(z0[1]))}. The probability of class ${c + 1}: ${W(`e^${f(z0[c])} / (e^${f(z0[0])} + e^${f(z0[1])}) = ${f(p0[c])}`)}`] },
        { t: 'Learn', d: `Score the ${D.train} labeled nodes, then nudge all weights to lower the loss.`, alt: 'The loss on the labeled nodes over 200 epochs', tex: '\\mathcal L=-\\frac{1}{|\\mathcal T|}\\sum_{i\\in\\mathcal T}\\ln P_{i,\\,y_i}',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: A.EPOCHS, y0: 0, y1: 0.8 }, { x: 'epoch', y: 'loss of A', xt: [[0, '0'], [100, '100']], yt: [[0, '0'], [0.4, '0.4'], [0.8, '0.8']] }); K.line(ctx, v, H.map((q, e) => [e, q.loss]), C.orange, 2.6); K.dots(ctx, v, [[0, H[0].loss], [A.EPOCHS, H[A.EPOCHS].loss]], C.orange, { r: 5, stroke: C.ink }); },
          n: [`At the start node 10, a labeled neighbor of node 8, gets probability ${N(f(q0, 3))} for its true class: loss ${N(`−ln ${f(q0, 3)} = ${f(-Math.log(q0), 3)}`)}. The mean over all ${D.train} is ${N(f(H[0].loss, 3))}.`, `First update of one weight in W₂: ${W(`${f(w0[u][k])} ${up ? '+' : '−'} ${A.LR} = ${f(w1[u][k])}`)}. The loss falls to ${N(f(H[1].loss, 3))}.`] },
        { t: 'Done', d: 'The unlabeled nodes are the test.', alt: 'The predictions of the graph network; wrong ones are crossed out', tex: `\\frac{${R.A.right}}{${R.A.n}}=${pct(R.A.acc).replace('%', '\\%')}\\text{ right}`,
          draw: (ctx, w, h, C) => big(ctx, w, h, C, D, { cls: i => M.argmax(R.A.F.P[i]), lab: true, ring: V8, cross: R.A.wrong, faint: true }),
          n: [`After ${A.EPOCHS} epochs the loss is ${N(f(R.A.loss, 3))}. Node 8 gets class ${c + 1} with ${N(f(100 * p9[c], 2) + '%')}: right.`, `${R.A.wrong.length} test nodes are wrong (crosses).`] }] };
    },
    depth() {
      const k = deep(), { HA, HB, EA, EB } = k, cos = H => A.meanCos(H), at = v => N(`(${f(v[0])}, ${f(v[1])})`), num = EA.map((e, l) => e * A.norm2(HA[l])), c = k.lim.dir[0], last = HA[DEEP][T3], len = i => Math.hypot(...HA[DEEP][i]), mix = A.mul(k.S, HB[DEEP - 1])[T3], b = HB[DEEP][T3], pw = v => { const [m, e] = v.toExponential(0).split('e'); return `${m} · 10<sup>−${-e}</sup>`; };
      const row = l => W(`${f(num[l], 3)} / ${f(A.norm2(HA[l]), 3)} = ${f(EA[l], 3)}`), okRow = l => same(rd(num[l], 3) / rd(A.norm2(HA[l]), 3), EA[l], 3), lo = 5, small = dt.indexOf(Math.min(...dt));
      return { k, ok: k.lim.k === 1 && okRow(0) && okRow(1) && EA.every((e, l) => !l || e < EA[l - 1]) && [0, 1].every(j => same(Math.sqrt(dt[T3]) * rd(c[j], 3), last[j], 2) && same((1 - AL) * rd(mix[j], 2) + AL * rd(k.X[T3][j], 2), b[j], 2)) && Math.abs(EB[DEEP] - EB[DEEP - 1]) < 1e-6, loop: { from: 2, to: 3, ask: 'Another layer?', back: 'Yes: mix again', on: 'no' }, list: [
        { t: 'Start', d: 'Now every node holds two features, drawn as an arrow.', alt: 'Seven nodes with arrows in different directions', tex: 'H^{(0)}=X', draw: (ctx, w, h, C) => arrows(ctx, w, h, C, k.X, C.blue),
          n: [`Node 3 (gold ring): ${at(k.X[T3])}, new made-up values.`, `The arrows differ. Their <b>mean cosine</b>, over all pairs of nodes, is ${N(f(cos(k.X), 3))}; 1 would mean the same direction everywhere.`] },
        { t: 'Mix', d: 'One GCN layer without learned weights. Dashed: the start.', alt: 'The arrows after one layer, already closer in direction', tex: 'H^{(l)}=\\hat A\\,H^{(l-1)}', draw: (ctx, w, h, C) => arrows(ctx, w, h, C, HA[1], C.blue),
          n: [`Node 3 moves to ${at(HA[1][T3])}.`, `The mean cosine rises to ${N(f(cos(HA[1]), 3))}: the nodes start to look alike.`] },
        { t: 'Measure', d: 'The <b>energy</b> says how much neighbors still differ.', alt: 'The energy falls with every layer, on a scale where each line is 100 times smaller', tex: '\\begin{gathered}E=\\frac{1}{\\lVert H\\rVert^2}\\sum_{\\text{edges}}\\\\\\Bigl\\lVert\\tfrac{\\mathbf h_i}{\\sqrt{\\tilde d_i}}-\\tfrac{\\mathbf h_j}{\\sqrt{\\tilde d_j}}\\Bigr\\rVert^2\\end{gathered}',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: DEEP, y0: -10, y1: 0 }, { x: 'layer', y: 'energy', xt: [[0, '0'], [16, '16']], yt: [[0, '1'], [-2, '0.01'], [-4, '.0001']] }); [-2, -4, -6, -8].forEach(y => K.seg(ctx, v, [0, y], [DEEP, y], C.line, 1)); K.line(ctx, v, EA.map((e, l) => [l, Math.log10(e)]), C.blue, 2.6); K.dots(ctx, v, [[0, Math.log10(EA[0])], [DEEP, Math.log10(EA[DEEP])]], C.blue, { r: 4.5, stroke: C.ink }); },
          n: [`The sum over the ${g.edges.length} edges, divided by the total size:`, `Start: ${row(0)}<br>Layer 1: ${row(1)}`, 'On this graph it falls at every layer. Each gray line is 100 times smaller than the one above.'] },
        { t: 'Too deep', d: `After ${DEEP} layers all arrows point almost the same way: <b>over-smoothing</b>.`, alt: 'All arrows almost parallel after 32 layers, longer at nodes with more edges', tex: '\\mathbf h_i\\to\\sqrt{\\tilde d_i}\\;\\mathbf c', draw: (ctx, w, h, C) => arrows(ctx, w, h, C, HA[DEEP], C.blue),
          n: [`The energy is about ${N(pw(EA[DEEP]))}. The shared vector is ${N(`c = (${f(c[0], 3)}, ${f(c[1], 3)})`)}. It follows from the start features and the degrees.`, `Node 3: ${W(`√${dt[T3]} · c = (${f(last[0])}, ${f(last[1])})`)}`, 'In the limit only the number of edges tells nodes apart, by the length.'] },
        { t: 'Repair', d: 'Add a part α of the input back at every layer: a <b>residual connection</b>.', alt: 'With the input added back the arrows keep different directions', tex: '\\begin{gathered}H^{(l)}=(1-\\alpha)\\,\\hat A H^{(l-1)}\\\\+\\,\\alpha X\\end{gathered}', draw: (ctx, w, h, C) => arrows(ctx, w, h, C, HB[DEEP], C.purple),
          n: [`α = ${AL}. Node 3, feature 1, layer ${DEEP}: ${W(`${1 - AL} · ${f(mix[0])} + ${AL} · ${f(k.X[T3][0])} = ${f(b[0])}`)}. Here ${N(f(mix[0]))} comes from mixing layer ${DEEP - 1}.`, `The energy stays at ${N(f(EB[DEEP], 4))}, and the mean cosine at ${N(f(cos(HB[DEEP]), 3))}.`] }] };
    }
  };
  // one node, two answers (lesson 1)
  const TWO = () => {
    const R = runB(), D = R.D, nb = A.neighbors(D, V8), c = D.y[V8], mine = nb.filter(j => D.y[j] === c).length, pB = R.B.F.P[V8], pA = R.A.F.P[V8], kB = M.argmax(pB);
    return { ok: kB !== c && M.argmax(pA) === c, alt: 'Node 8 and its four neighbors, the rest of the graph faint', intro: 'One node, two answers: <b>node 8</b> (ringed). Its true class is 2, the squares.',
      draw: (ctx, w, h, C) => big(ctx, w, h, C, D, { cls: i => D.y[i], ring: V8, only: [V8].concat(nb), truth: true }),
      steps: [`Its own two features are ${N(`(${f(D.X[V8][0])}, ${f(D.X[V8][1])})`)}, close to the middle between the classes.`, `The MLP sees only these and says class ${kB + 1}, with ${N(f(100 * pB[kB], 0) + '%')}. That is wrong.`, `Node 8 has ${nb.length} neighbors, and ${mine} of them are in class ${c + 1}. The GCN mixes them in and says class ${c + 1}, with ${N(f(100 * pA[c], 2) + '%')}.`],
      so: `Over all ${R.A.n} nodes without a label, the GCN gets ${R.A.right} right (${pct(R.A.acc)}) and the MLP ${R.B.right} (${pct(R.B.acc)}).` };
  };
  // ten graphs at 70% mixing: a single one can mislead (lesson 11)
  const JUDGE = () => {
    const a = accs('b', 'gcn'), b = accs('b', 'mlp'), win = TEN.filter((_, i) => a[i] > b[i]), n = A.NB - 8;
    return { ok: win.length > 0 && win.length < 5 && same(Math.round(a[0] * n) / n, a[0], 9), alt: 'Accuracy of both networks on ten graphs, joined in pairs', intro: 'Can you trust one graph? The second column, 70% between classes, graph by graph.',
      draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0.3, x1: 10.7, y0: 0.2, y1: 0.9 }, { x: 'graph', y: 'test accuracy', xt: [[1, '1'], [5, '5']], yt: [[0.2, '20%'], [0.5, '50%'], [0.8, '80%']] }); TEN.forEach((s, i) => { K.seg(ctx, v, [s, a[i]], [s, b[i]], C.line, 2); PG.marker(ctx, v.X(s), v.Y(a[i]), 4.2, 0, C.blue, C.surface, 1); PG.marker(ctx, v.X(s), v.Y(b[i]), 4, 1, C.purple, C.surface, 1); }); },
      steps: [`Graph 1: ${K.dot('blue', 'GCN')} ${N(`${Math.round(a[0] * n)} / ${n} = ${pct(a[0])}`)}, ${K.dot('purple', 'MLP')} ${N(`${Math.round(b[0] * n)} / ${n} = ${pct(b[0])}`)}. The edges seem to help.`, `All ten: the mean is ${N(pct(mean(a)))} for the GCN and ${N(pct(mean(b)))} for the MLP.`, `The GCN wins on ${win.length} of the 10 graphs.`],
      so: 'So here the edges hurt, and graph 1 alone would have told you the opposite. Train on several graphs, or with several seeds, before you decide.' };
  };
  const strip = (k, m) => (ctx, w, h, C) => {   // ten accuracies as dots, their mean as a bar; bottom 20%, top 100%
    const L = accs(k, m), Y = v => h - 7 - (h - 14) * (v - 0.2) / 0.8, col = m === 'gcn' ? C.blue : C.purple, ch = Y(1 / A.BKINDS[CASES[k].K].K);
    ctx.strokeStyle = C.ink2; ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(3, ch); ctx.lineTo(w - 3, ch); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = PG.rgba(col, 0.28); ctx.fillRect(6, Y(mean(L)) - 2.5, w - 12, 5); L.forEach((v, i) => PG.marker(ctx, 9 + (w - 18) * i / 9, Y(v), Math.max(2.6, w / 32), m === 'gcn' ? 0 : 1, col, C.surface, 0.8));
  };

  /* ---------- the lessons ---------- */
  const noSelf = () => A.layers(mat('gcn', false), g.x, 1)[1][T3], path = k => { const q = A.load('path3'); return A.layers(A.matrix(k, 3, q.edges, true), q.x, 1)[1][1]; };
  const STEPS_ = () => once('stvotes', STEPS.votes);
  const T = {
    title: 'Graph neural networks, from zero',
    lead: 'No notes needed. The pictures are real runs, and every button opens the same graph and settings in the lab above.',
    lab: s => (s.sn && T.lessons.some(l => (l.scn || []).includes(s.sn)) ? T.lessons.find(l => (l.scn || []).includes(s.sn)).id : s.p === 'B' ? 'train' : s.p === 'C' ? 'depth' : { mean: 'mean', sage: 'sage' }[s.k] || 'gcn'),
    lessons: [
      { id: 'start', short: 'Start here', title: 'What a graph neural network does', color: 'slate', aspect: '4/3',
        def: 'A <b>graph</b> is a set of things, the <b>nodes</b>, and the links between them, the <b>edges</b>. A <b>graph neural network (GNN)</b> learns from both: from what each node is like, and from whom it is linked to.',
        idea: 'Papers that cite each other, sensors along roads and atoms in a molecule are all graphs. Each node has some measurements, its <b>features</b>. Often only a few nodes have a <b>label</b>, the answer you want. The task here is <b>node classification</b>: find the class of all the other nodes.',
        film: () => { const R = runB(), D = R.D, res = (r, faint) => (ctx, w, h, C) => big(ctx, w, h, C, D, { cls: i => M.argmax(r.F.P[i]), lab: true, cross: r.wrong, ring: V8, faint }); return [
          [(ctx, w, h, C) => big(ctx, w, h, C, D, { cls: i => (D.lab[i] ? D.y[i] : -1), lab: true, ring: V8 }), `<b>The question.</b> ${D.n} nodes, ${D.edges.length} edges, ${D.train} labels (thin rings). Circle: class 1. Square: class 2. Gray: unknown. Thick ring: node 8, your example.`, 'A graph with eight labeled nodes'],
          [res(R.B, true), `<b>Without the edges.</b> A multilayer perceptron (MLP), a plain network, gets ${pct(R.B.acc)} right. Shapes now show its predictions, crosses its mistakes.`, 'The predictions of the plain network, with many crosses'],
          [res(R.A), `<b>With the edges.</b> A graph convolutional network (GCN) gets ${pct(R.A.acc)} right from the same labels.`, 'The predictions of the graph network, with few crosses']]; },
        how: ['<b>Parts:</b> A sends messages on a small graph you can edit. B trains the two networks. C stacks many layers.', '<b>Run:</b> <b>Play</b> or <b>Train</b> goes on by itself. The button next to it moves on a little: one message, 10 epochs or one layer. <b>Reset</b> starts over.', '<b>Inspector:</b> hover or click a node, an edge, a bar or a curve to see its numbers.', '<b>Tabs on top:</b> Inside the math draws the calculation as boxes, and Guess first tests you.'],
        work: TWO, set: { p: 'B' }, run: 'Normal',
        watch: () => `Both networks learn from the same 8 labels (black rings). The left one sees the edges. At epoch 200 it has ${pct(runB().A.acc)} of the test nodes right, the other ${pct(runB().B.acc)}. Hover over a node to compare their answers: node 8 is at the right, a little below the middle.`,
        ask: ['The left half of the picture is class 1, the right half class 2. Does the network see that?', () => 'No. The lab places the nodes by their true class, only so that you can see mistakes. The networks get the features, the 8 labels and, for the GCN, the edges. You may move the nodes in Part A: no number changes.'] },

      { id: 'mean', short: 'Message passing', title: 'Message passing, with a plain mean', color: 'teal', choose: 'the rule for the weights, and the number of <b>layers</b>',
        def: '<b>Message passing</b> means that every node collects the values of its neighbors, combines them into one, and takes the result as its new value.',
        idea: 'Think of people who keep changing their opinion to the average of their friends’ opinions and their own. Here each node holds one number, so you can follow every message. The lab calls this rule <b>Mean</b>.',
        sym: '\\(h_i\\) is the value of node \\(i\\), and \\(w_{ij}\\) the weight of the message from node \\(j\\) to node \\(i\\). The formula holds for the neighbors and for node \\(i\\) itself; for all other nodes the weight is 0. \\(d_i\\) is the <b>degree</b> of node \\(i\\), its number of neighbors; the \\(+1\\) is the node itself. In the table form, \\(A\\) has a 1 for every edge, \\(I\\) has a 1 for every node itself, and \\(\\tilde D^{-1}\\) divides row \\(i\\) by \\(d_i+1\\). A table times \\(\\mathbf h\\) gives the weighted sum of each row.',
        pick: () => 'One layer brings news from one edge away, two layers from two. Start with two.',
        good: 'any number of neighbors, in any order; values stay in their range', bad: 'telling a node with 2 neighbors from one with 20: a mean hides the count',
        set: { k: 'mean', L: 1 }, run: 'Normal',
        watch: () => `The messages reach node 3 one at a time, and the bars add them up. The tile “Sum so far” ends at ${f(msgs('mean').sum, 3)}. Then every node takes its new value. For a second layer, set “Layers to run” to 2 and press Play.`,
        ask: ['How many layers until node 1 hears from node 7?', () => `Three. The shortest way from node 7 to node 1 goes over nodes 5 and 3, which is ${hops(0, 6)} edges, and news travels one edge per layer.`] },

      { id: 'gcn', short: 'Graph convolution', title: 'The graph convolutional network (GCN)', color: 'blue', choose: '<b>self-loops</b> (the node counts itself) and the number of layers',
        def: 'A <b>graph convolutional network (GCN)</b> passes messages with weights that depend on the number of edges at both ends. A neighbor that is linked to many others counts less.',
        idea: 'Someone who talks to everybody tells you less about you than someone who talks to only a few. The degrees set the weights, so nothing has to be learned for them.',
        sym: '\\(\\tilde d_i\\) is the degree of node \\(i\\) plus 1, and \\(\\hat A_{ij}\\) (say “A hat”) the weight of the message from \\(j\\) to \\(i\\). It is 0 without an edge. Node \\(i\\) itself is one of the senders \\(j\\). \\(\\hat A\\) is the table of all weights, and the two \\(\\tilde D^{-1/2}\\) divide row \\(i\\) by \\(\\sqrt{\\tilde d_i}\\) and column \\(j\\) by \\(\\sqrt{\\tilde d_j}\\). A trained layer also has learned weights \\(W\\) (lesson 7).',
        pick: () => `Leave self-loops on. Without them node 3 ignores its own value, the counts are the plain degrees, and it gets ${f(noSelf(), 3)} instead of ${f(msgs('gcn').sum, 3)}.`,
        good: 'graphs where neighbors are usually alike; few weights to learn', bad: 'graphs where neighbors differ; many layers',
        set: { L: 1 }, run: 'Normal',
        watch: () => `The same graph with GCN weights. The tile “Sum so far” ends at ${f(msgs('gcn').sum, 3)}, and “Weights add to” says ${f(msgs('gcn').wsum, 3)}. Then take the Edge tool and connect nodes 1 and 2: their weights to node 3 fall.`,
        ask: ['Three nodes in a row all hold 1. Can the middle one get more than 1?', () => `Yes. Its two neighbors have only one edge each, so they speak loudly: 1/3 + 2/√6 = ${f(path('gcn'), 3)}. With the plain mean it stays at ${f(path('mean'), 0)}. Repeating the layer still cannot blow the values up: this table never makes the total size, the sum of all squared values, larger.`] },

      { id: 'sage', scn: ['rule'], short: 'GraphSAGE', title: 'GraphSAGE, and three rules compared', color: 'purple', choose: 'one of the three rules, under <b>Aggregation</b>',
        def: '<b>GraphSAGE</b> (sample and aggregate) treats the node itself and its neighbors separately, and then combines the two. <b>Aggregation</b> is the name for turning many messages into one.',
        idea: 'With the other two rules a node with many neighbors nearly drowns in them. Here its own voice counts half, whether it has 1 neighbor or 100.',
        sym: '\\(\\mathcal N(i)\\) is the set of neighbors of node \\(i\\), without the node itself, and \\(d_i\\) their number. A node without neighbors keeps its whole value. The two halves are a simplification of this lab. The real layer learns two tables of weights, one for the node and one for the mean of its neighbors, and on large graphs it uses only a random <b>sample</b> of the neighbors.',
        pick: () => `Look at how much the own value should count. For node 3 that is ${f(msgs('gcn').list[0].w, 1)}, ${f(msgs('mean').list[0].w, 1)} or ${f(msgs('sage').list[0].w, 1)}. If neighbors are often of another class, a strong own voice is worth a try. This lab does not measure it.`,
        good: 'keeping what is special about a node; very large graphs', bad: 'counting neighbors: like the plain mean, it hides how many there are',
        own: '<b>Not in this lab:</b> a <b>graph attention network (GAT)</b> computes the weight of every neighbor from the features of both ends, so the weights are learned. A <b>graph isomorphism network (GIN)</b> adds the neighbors up without dividing, so it can count them.',
        set: scn('rule', 'sage'), run: 'Normal',
        watch: () => 'Another graph, where the three rules differ even more: a hub that holds 0, with five neighbors that hold 1. The hub keeps half of its 0 and takes half of the mean 1, so it holds 0.500 after layer 1. When the run has ended, click the versions GCN and Mean above the picture: 1.443 and 0.833.',
        ask: ['A node has 99 neighbors. How much does its own value count under each rule?', () => 'With the mean and with GCN, its own weight is 1/100 = 0.01. With GraphSAGE as in this lab it stays 0.5.'] },

      { id: 'loops', scn: ['loops'], short: 'Self-loops', title: 'Self-loops: count yourself too', color: 'orange', aspect: '4/3', choose: 'the box <b>Self-loops (A + I)</b>, under Aggregation',
        def: 'A <b>self-loop</b> is an edge from a node to itself. With it, the node’s own value is one of the messages it adds up.',
        idea: 'Imagine friends who copy the mean mood of their friends and forget their own. In a group around one person, everybody swaps moods with that person, every day, forever. If all of them also count their own mood, the group calms down.',
        sym: '\\(\\mathcal N(i)\\) is the set of neighbors of node \\(i\\), and \\(d_i\\) their number. With the self-loop there are \\(d_i+1\\) messages. As a table: \\(A\\) has a 1 for every edge, and \\(A+I\\) also a 1 for every node itself.',
        pick: () => 'Leave self-loops on. Turn them off only to see what they do.',
        good: 'every rule that treats the node as one of its neighbors; it also stops the swapping', bad: 'nothing here, but in GraphSAGE the node already has a place of its own, so the loop is not needed',
        set: scn('loops', 'no'), run: 'Fast',
        watch: () => 'Watch the hub during the run. When it ends, the pictures on top fill: the thick line in the first one is the hub. It jumps between 0 and 1 and never settles. Click the version With: the jumps get smaller, and hub and leaves end close to 0.625.',
        ask: ['Does every graph swap forever without self-loops?', () => 'No. It takes a graph whose nodes split into two sides, with edges only between the sides. The star is one, a row of nodes too. One triangle is enough to break it: then the values settle even without self-loops, as long as the graph is connected.'] },

      { id: 'reach', scn: ['reach'], short: 'How far news travels', title: 'One layer, one edge', color: 'teal', aspect: '4/3', choose: 'the number of <b>layers</b>',
        def: 'The nodes that can change the value of a node are its <b>receptive field</b>. With \\(L\\) layers these are all nodes at most \\(L\\) edges away.',
        idea: 'A rumor that is told once a day along the street needs three days to reach the third house. Before that, nobody there can know it. A graph network with two layers never hears of a node three edges away, however long you train it.',
        sym: '\\(\\hat A\\) is the table of GCN weights from lesson 3, and \\(\\hat A^{L}\\) the table applied \\(L\\) times. Its entry in row \\(i\\), column \\(j\\) says how much of the start value of node \\(j\\) arrives at node \\(i\\).',
        pick: () => 'Ask how far away the useful information is, in edges. Take that many layers, and no more without a reason: lesson 9 shows the price.',
        good: 'graphs where the answer is one to three edges away', bad: 'long chains and narrow bridges: the news arrives, but very weak',
        set: scn('reach', 'n4'), run: 'Fast',
        watch: () => 'Node 4 has the gold ring. When the run ends, the pictures on top fill. The thick line of node 4 stays at exactly 0 for two layers and leaves it in layer 3, at the gold mark. Click Target node 2 and Target node 3: one and two layers.',
        ask: ['Node 4 also gets news of the −1 at node 8. When?', () => 'In layer 4, because node 8 is four edges away. Node 4 is closer to node 1, so its value stays positive in all six layers of this run.'] },

      { id: 'train', scn: ['labels'], short: 'Training', title: 'Training on a few labels', color: 'orange', choose: `the graph, the <b>feature signal</b> and the <b>labeled nodes per class</b>. Fixed in this lab: 2 layers, ${A.HID} hidden units, learning rate ${A.LR}, ${A.EPOCHS} epochs`,
        def: 'To <b>train</b> a graph network means to adjust its weights so that the <b>loss</b>, a number for how wrong it is on the labeled nodes, gets smaller. The nodes without a label help too: their features flow in through the edges.',
        idea: 'Up to now nothing was learned. A trained layer mixes first, then multiplies by a table of weights \\(W\\), the same for every node. You are back on the 60 made-up nodes of lesson 1. Now see how node 8 gets its answer.',
        sym: () => `\\(X\\) holds the features, one row per node; \\(\\hat A\\) is the table of lesson 3. \\(W_1, W_2, \\mathbf b_1, \\mathbf b_2\\) are learned, and \\(\\top\\) flips a table. \\(\\varphi\\) is the <b>ReLU</b> (rectified linear unit), which turns negative numbers into 0. \\(Z\\) holds the scores, and \\(P\\) the probabilities. \\(e\\approx 2.718\\), and \\(\\ln\\) is the logarithm that undoes \\(e^x\\). \\(\\mathcal T\\) is the set of labeled nodes, and \\(y_i\\) the true class. An <b>epoch</b> is one round of steps 3 and 4. The update rule is <b>Adam</b>; its first step moves a weight by the learning rate, ${A.LR}, almost exactly.`,
        pick: () => { const k = runB(); return `In your own network, compare settings on labeled nodes that you keep out of training, and use the test once. More epochs need not help: here the test accuracy is ${pct(k.A.hist[50].acc)} at epoch 50 and ${pct(k.A.acc)} at epoch 200. That is a look, not a way to choose.`; },
        good: 'few labels, when linked nodes tend to share a class', bad: 'edges that say nothing about the class',
        set: scn('labels', 'l4'), run: 'Slow',
        watch: () => `Two charts: the test accuracy and the loss of both networks. A ends at ${pct(runB().A.acc)} and loss ${f(runB().A.loss, 3)}. Node 8 is at the right, a little below the middle, ringed in step 5 of the lesson. Click it to compare its features with the mixed ones. When the training has ended, the versions above the pictures show what happens with 1 and with 10 labels per class, over 20 graphs.`,
        ask: ['The MLP reaches almost the same loss. Why is it so much worse on the test?', () => { const k = runB(); return `Its loss ends at ${f(k.B.loss, 3)}, the GCN’s at ${f(k.A.loss, 3)}: both learn the 8 labeled nodes almost perfectly. But the features are noisy, and the MLP learned that noise by heart. It gets ${k.B.right} of ${k.B.n} test nodes right, the GCN ${k.A.right}. Mixing with neighbors averages much of the noise away.`; }] },

      { id: 'votes', scn: ['degree', 'signal'], short: 'Neighbors as votes', title: 'Why mixing helps: neighbors are votes', color: 'green', aspect: '4/3', choose: 'the <b>feature signal</b> and the number of <b>edges per node</b>',
        def: 'Averaging the features of nodes that share a class keeps what they have in common and <b>cancels the noise</b>. This is why mixing with neighbors can help.',
        idea: 'One thermometer can be off by a lot. The mean of five in the same room is much better, because their errors go in different directions. Neighbors of the same class are like thermometers in the same room.',
        sym: '\\(s\\) is the feature signal, the distance of a class center from 0. \\(\\varepsilon_i\\) is random noise from a bell curve with mean 0 and size 1. \\(d\\) is the number of neighbors, all of the same class. \\(\\Phi(z)\\) is the share of the bell curve below \\(z\\). The steps use one feature, measured along the line that joins the two centers.',
        pick: () => 'Train the network without edges first. If it is already good, as with a signal of 2 (96% in the lab), the edges have little to add. If the features are weak, neighbors of the same class are worth a lot.',
        good: 'weak features, many neighbors of the same class', bad: 'neighbors of other classes: their votes pull the mean to the wrong side',
        set: scn('degree', 'd8'), run: 'Normal',
        watch: () => `When the training has ended, the pictures on top fill: every dot is one graph. With 8 edges per node A has ${pct(STEPS_().acc(8))} on average, with 2 edges ${pct(STEPS_().acc(2))}. B never sees an edge, so it stays at ${pct(STEPS_().mlp)}. Then open the scenario Features or edges.`,
        ask: ['With no signal at all, the scenario still gives A 68%. Where does that come from?', () => 'From the edges alone. The features are pure noise, but mixing makes linked nodes look alike. Most edges stay inside a class, so each class gets its own blurred noise, and the eight labels tell which is which. The network without edges can only guess.'] },

      { id: 'depth', scn: ['deep', 'skip'], short: 'Too many layers', title: 'Too many layers: over-smoothing', color: 'rose', choose: 'the number of layers, and the share <b>α</b> that is added back',
        def: '<b>Over-smoothing</b> is what happens when a graph network has too many layers: every layer mixes neighbors, until the nodes can hardly be told apart.',
        idea: 'Mixing a little removes noise. Mixing again and again also removes what you wanted to know. You are back on the small graph, with node 3, and there are no learned weights here: you see the effect of the mixing alone.',
        sym: () => `\\(H^{(l)}\\) holds the features after layer \\(l\\), one row \\(\\mathbf h_i\\) per node, and \\(X\\) is the input. \\(\\lVert\\cdot\\rVert\\) is the length, and \\(\\lVert H\\rVert^2\\) all numbers squared and added. The sum runs over the edges \\((i,j)\\); dividing by \\(\\sqrt{\\tilde d_i}\\) makes nodes with many and few edges comparable. \\(\\mathbf c\\) is one vector shared by the whole graph; a graph in separate parts has one for each part. The <b>shrink factor</b> \\(|\\lambda|\\) in the Inspector, here ${f(deep().rate, 3)}, says how fast the differences die out.`,
        pick: () => `Two or three layers are a good start. If you need more, add the input back. A larger α keeps more of the start: at α = 0.5 the energy after ${DEEP} layers is ${f(once('E5', () => A.energy(deep().S, A.propagate(deep().S, deep().X, DEEP, 'input', 0.5)[DEEP])), 3)}, at α = ${AL} it is ${f(deep().EB[DEEP], 3)}.`,
        good: 'a few layers: they average noise away', bad: 'many layers: far nodes are reached, but all look alike',
        set: scn('skip', 'input'), run: 'Normal',
        watch: () => `Left, plain stacking: the arrows turn into one direction, and energy A keeps falling. Right, with the input added back: energy B levels off at ${f(deep().EB[DEEP], 4)}. The scenario Too many layers shows the arrows of another graph after 2, 8 and 32 layers.`,
        ask: ['What if you add back the last layer instead of the input?', () => { const k = deep(); return `That is the usual skip connection. On this graph it slows the drift but does not stop it: at layer 8 the energy is ${f(k.EP[8], 4)} instead of ${f(k.EA[8], 4)}, and it keeps falling. Adding back the input stops the fall. A trained network also has weights and activations, which can slow the drift or speed it up.`; }] },

      { id: 'shape', scn: ['shape'], short: 'Hubs and bridges', title: 'Which graph blurs fastest?', color: 'blue', aspect: '4/3', choose: 'the <b>graph</b> of Part C',
        def: 'How fast the nodes become alike depends on the shape of the graph. One number says it: the <b>shrink factor</b> \\(|\\lambda|\\), the part of the difference that is left after one more layer.',
        idea: 'In a small room everybody soon knows the same news. In two rooms with one narrow door it takes much longer, and the door decides how long.',
        sym: '\\(H^{(l)}\\) holds the features after \\(l\\) layers, and \\(H^{(\\infty)}\\) the end state, in which only the number of edges tells nodes apart. \\(\\lVert\\cdot\\rVert\\) is the size of a table: all numbers squared, added up, and the root of that. \\(\\lambda\\) is the largest <b>eigenvalue</b> of the weights \\(\\hat A\\) below 1, by size: the pattern in the features that dies out last is multiplied by it at every layer.',
        pick: () => 'You rarely choose the graph. But look at it before you choose the depth: with a hub that everybody is linked to, a few layers are already too many. With narrow bridges you can go deeper, and you need to.',
        good: 'a guess of how many layers a graph can take', bad: 'a trained network: its weights and activations change the speed',
        set: scn('shape', 'two'),
        watch: () => 'The three pictures have the same axes. At layer 8, the gold line, the energy of the hub graph is more than 2000 times smaller than that of the two groups. In the picture of A the two groups still point in different directions.',
        ask: ['So is a narrow bridge a good thing?', () => 'Not really. It slows the blurring, but it also slows the news. What one group knows reaches the other late and weak, because everything has to go through one edge. An extra edge between the groups helps the news and speeds up the blurring.'] },

      { id: 'choose', scn: ['mix'], short: 'Do the edges help?', title: 'Do the edges help, and which layer?', color: 'gold',
        def: 'A graph network is worth it only if the <b>edges carry information</b> that the features do not already give. The fair test is a network that has everything except the edges.',
        idea: '<b>Mixing</b> in this lab is the share of edges between classes that you ask for; the random graph comes close to it. Both networks were trained on ten made-up graphs in five situations. Every dot is one graph, and the number is the mean test accuracy.',
        table: {
          note: 'Graphs with seeds 1 to 10, 60 nodes, 4 edges per node on average, 4 labels per class, 200 epochs. Feature signal 0.6, but 2 for the clear features. The lab opens the graph of seed 4 (you cannot type a seed), so its tiles differ from these means. The scores are test scores: a look, not a choice. Bottom of a picture: 20%, top: 100%. Dashed: guessing. Green: ahead by at least 2 points. Only GCN and MLP are trained in this lab, so the table says nothing about the plain mean or GraphSAGE.',
          rows: [['gcn', 'GCN, sees the edges'], ['mlp', 'MLP, does not']], cols: Object.keys(CASES).map(k => [k, CASES[k].name, { a: 'green', b: 'rose', c: 'teal', d: 'orange', e: 'slate' }[k]]), metric: 'mean test accuracy',
          show: v => pct(v), score: (m, k) => avg(k, m), hi: (v, m, k) => v >= avg(k, m === 'gcn' ? 'mlp' : 'gcn') + 0.02, draw: (m, k) => strip(k, m), set: (m, k) => linkOf(k),
          watch: (m, k) => `${CASES[k].name}. The two graphs above are one example. The table’s numbers are under “Many graphs, every mixing”: wait until 10 graphs are done, and it says A ${pct(avg(k, 'gcn'))}, B ${pct(avg(k, 'mlp'))}.`
        },
        tex: '\\text{same-class share}=\\frac{\\text{same-class edges}}{\\text{all edges}}',
        sym: () => { const D = runB().D; const q = D.edges.filter(([u, v]) => D.lab[u] && D.lab[v]), s = q.filter(([u, v]) => D.y[u] === D.y[v]).length; return `It is also called <b>homophily</b>. With all true classes, the graph of lesson 7 has ${D.same}/${D.edges.length} = ${f(D.hom)}. On your own graph you can count only edges with a label at both ends. Lesson 7 has ${q.length} of those, which gives ${s}/${q.length} = ${f(s / q.length)}: far too few edges to trust.`; },
        work: JUDGE,
        tree: { q: 'Do linked nodes tell you something about each other?', ways: [
          ['Yes', 'How are they related?', [['Mostly the same class', 'GCN', 'blue'], ['2 classes, nearly all opposite', 'GCN', 'blue'], ['Something in between', 'Compare with MLP', 'gold'], ['Useful nodes are far away', 'More layers + input', 'rose']]],
          ['No, or not sure', 'What else do you have?', [['Features that settle it', 'MLP', 'slate'], ['Weak features', 'Train both, compare', 'gold'], ['No edges at all', 'MLP', 'slate']]]] },
        own: '<b>On your own data:</b> deciding what counts as an edge often matters more than the layer. Keep some labeled nodes aside for the choice of settings, and others for the final test. This lab has no such extra set: it only shows the accuracy on its unlabeled nodes. GraphSAGE and the plain mean are worth trying next to GCN; this lab does not train them.',
        set: scn('mix', 'm50'), watch: () => `Now about half of the edges join different classes, so a neighbor says nothing. Over 20 graphs A has 57% and B 60%. The wide chart at the bottom goes through all mixings; at 70%, over ten graphs, A has ${pct(avg('b', 'gcn'))} and B ${pct(avg('b', 'mlp'))}. Then click the version 100% between and see A recover.`,
        ask: ['With two classes and 100% between them, the GCN is good again. How?', () => `“All my neighbors are of the other class” is a clear pattern too, and the network can learn it: ${pct(avg('c', 'gcn'))} against ${pct(avg('c', 'mlp'))}. With three classes, “not mine” leaves two answers open, and the GCN falls behind: ${pct(avg('d', 'gcn'))} against ${pct(avg('d', 'mlp'))}.`] }
    ],
    words: [['node', 'one thing in the graph; also called a vertex'], ['edge', 'a link between two nodes; here it works in both directions'], ['neighbor', 'a node that shares an edge with this one'], ['degree', 'the number of edges at a node'], ['target', 'the node whose messages Part A shows; click a node to change it'], ['self-loop (A + I)', 'the node counts as its own neighbor'], ['adjacency matrix A', 'the table with a 1 for every edge and a 0 elsewhere'], ['to ↓ from →', 'how to read the table of weights: the row is the receiver, the column the sender'], ['row sum', 'the weights of all messages into one node, added up'], ['aggregation', 'turning many messages into one value'], ['layer', 'one round of messages for all nodes'], ['activation', 'a simple curve after each layer, here the ReLU, which turns negative numbers into 0'], ['unit', 'one output number of a layer; the lab’s hidden layer has 8'], ['parameters', 'all numbers that training adjusts'], ['epoch', 'one round of training on all labeled nodes'], ['loss', 'how wrong the network is on the labeled nodes; here the cross-entropy, −ln of the probability given to the true class'], ['softmax', 'turns scores into probabilities that add up to 1'], ['Adam', 'an update rule that adapts the step size for every weight'], ['test accuracy (test acc.)', 'the part of the unlabeled nodes that get their true class'], ['guessing', 'the dotted line in the accuracy charts: one over the number of classes'], ['ring (scenarios)', 'in the pictures side by side: the graph that is shown below'], ['receptive field', 'all nodes whose values can reach a node through the layers'], ['bridge', 'the only edge between two parts of a graph'], ['seed', 'the number that fixes which random graph and starting weights are drawn'], ['mixing', 'the share of edges between different classes'], ['two or three communities', 'made-up graphs with one group of nodes per class'], ['edge-blind', 'the network that never sees an edge, here the MLP'], ['class scores', 'the two or three numbers per node before the softmax'], ['you, done', 'in the plot of many graphs: the mixing you have set, and how many graphs are finished'], ['feature signal','the distance of the class centers from 0, measured in units of the noise; at 0 the features say nothing'], ['organization chart', 'a made-up graph where everyone after the first three heads reports to one person; the departments are the classes'], ['energy', 'how much neighbors still differ, compared with the size of the features'], ['tr (trace)', 'the sum of the diagonal of a table; the lab writes the energy with it, and it gives the same number'], ['cosine', '1 when two arrows point the same way, 0 at a right angle'], ['eigenvalue λ', 'how much a table stretches one of its special directions'], ['Feature 1 against √(degree + 1)', 'a plot with one dot per node; over-smoothed nodes lie on one straight line'], ['limit of A', 'that line, where plain stacking ends: the square root of degree plus one, times a shared vector'], ['connected part', 'nodes that can reach each other over edges'], ['residual connection', 'adding an earlier layer, or the input, back to the result']]
  };
  T.lessons.forEach(l => { if (STEPS[l.id]) l.steps = () => once('st' + l.id, STEPS[l.id]); });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = [runB, deep].concat(Object.keys(CASES).flatMap(k => TEN.map(s => () => one(k, s))), [4, 2, 8].flatMap(d => TW.map(s => () => deg(d, s))), Object.keys(STEPS).map(k => () => once('st' + k, STEPS[k])));
  T._check = { runB, deep, avg, accs, STEPS, TWO, JUDGE };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).graph = T;
})();
