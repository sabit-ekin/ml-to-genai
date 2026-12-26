/* Playgrounds · Graph neural network lab: the lab's math (pure, no DOM). In node: require this file (it loads
   ../widgets-ch09.js, whose C10 holds section 9.3's graph math). In the browser: window.PGA.graph.

   Notation of section 9.3: Â = D̃^(−1/2) (A + I) D̃^(−1/2), one row of H per node, and a layer is
     H' = φ(Â H Wᵀ + b)   with one row of W per output unit (other texts write the matrix as S and the layer as φ(S H W)).

   Part A, message passing on a small editable graph (one number per node):
     GRAPHS, clone, addNode, removeNode, toggleEdge (C10), encode / decode (the graph in the link)
     matrix(kind, n, edges, self)   'gcn' and 'mean' are C10.propMatrix ('sym', 'mean'); 'sage' = ½ I + ½ (mean of the neighbors)
     messages(M, x, i)              the terms of row i: [{ j, w, x, p }], their sum and the sum of the weights
     layers(M, x, L)                x, M x, M² x, …
   Part B, a two-layer node classifier: makeB (made-up graphs with adjustable mixing), initNet, forward, lossGrad, adamStep,
     evalNet, trainPair, sweepOne. The multilayer perceptron (MLP) is the same network with Â replaced by I.
   Part C, depth without weights: propagate (plain, or with a residual connection), energy, meanCos, components, limit, eigs. */
(function (root, factory) {
  const node = typeof module !== 'undefined' && module.exports;
  const C10 = node ? require('../widgets-ch09.js') : root.C10;
  const M = node ? require('./pgmath.js') : root.PGM;
  const A = factory(C10, M);
  if (node) module.exports = A; else { root.PGA = root.PGA || {}; root.PGA.graph = A; }
})(typeof window !== 'undefined' ? window : globalThis, function (C10, M) {
  'use strict';
  const A = { C10 };
  const copy = o => JSON.parse(JSON.stringify(o));

  /* ---------------- Part A: small graphs ---------------- */
  A.NMAX = 12; A.NMIN = 2; A.VMAX = 3;
  const N4 = C10.GRAPHS.notes, C8 = C10.GRAPHS.chain, T10 = C10.GRAPHS.two;
  // x: the number each node holds in Part A; X2: two features per node for Part C (only section 9.3's graph has its own)
  A.GRAPHS = {
    mix: { name: 'Small irregular graph', target: 2, pos: [[0.1, 0.24], [0.14, 0.8], [0.4, 0.5], [0.66, 0.18], [0.7, 0.74], [0.93, 0.42], [0.93, 0.9]],
      edges: [[0, 2], [1, 2], [2, 3], [2, 4], [3, 4], [3, 5], [4, 5], [4, 6]], x: [2, -1, 1, 3, 0.5, -2, 1.5] },
    notes: { name: 'The four-node graph of section 9.3', target: 2, pos: N4.pos, edges: N4.edges, x: N4.x, X2: [[1, 0], [0, 1], [1, 1], [2, 0]] },
    path3: { name: 'A path of three, all ones', target: 1, pos: [[0.14, 0.55], [0.5, 0.4], [0.86, 0.55]], edges: [[0, 1], [1, 2]], x: [1, 1, 1] },
    star: { name: 'A hub with five leaves', target: 0, pos: [[0.5, 0.5], [0.5, 0.1], [0.88, 0.36], [0.76, 0.88], [0.24, 0.88], [0.12, 0.36]], edges: [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5]], x: [0, 1, 1, 1, 1, 1] },
    two: { name: 'Two communities of five', target: 4, pos: T10.pos, edges: T10.edges, x: T10.x },
    chain: { name: 'A chain of eight', target: 1, pos: C8.pos, edges: C8.edges, x: C8.x }
  };
  A.load = key => { const g = A.GRAPHS[key] || A.GRAPHS.mix; return copy({ pos: g.pos, edges: g.edges, x: g.x, target: g.target }); };
  A.clone = copy;
  A.toggleEdge = C10.toggleEdge; A.hasEdge = (e, u, v) => C10.hasEdge(e, u, v) >= 0;
  A.degree = (g, i) => g.edges.filter(e => e[0] === i || e[1] === i).length;
  A.neighbors = (g, i) => g.edges.filter(e => e[0] === i || e[1] === i).map(e => (e[0] === i ? e[1] : e[0])).sort((a, b) => a - b);
  A.addNode = function (g, p, v) { if (g.pos.length >= A.NMAX) return g; const q = copy(g); q.pos.push(p.slice()); q.x.push(v == null ? 1 : v); return q; };
  A.removeNode = function (g, i) {
    if (g.pos.length <= A.NMIN) return g;
    const q = copy(g), f = k => (k > i ? k - 1 : k);
    q.pos.splice(i, 1); q.x.splice(i, 1);
    q.edges = q.edges.filter(e => e[0] !== i && e[1] !== i).map(e => [f(e[0]), f(e[1])]);
    q.target = g.target === i ? Math.min(i, q.pos.length - 1) : f(g.target);
    return q;
  };
  // the place in the box farthest from every node (for "Add a node" without a click)
  A.freeSpot = function (g) { let best = [0.5, 0.5], bd = -1; for (let a = 1; a < 20; a++) for (let b = 1; b < 12; b++) { const p = [a / 20, b / 12], d = Math.min(...g.pos.map(q => Math.hypot(1.6 * (q[0] - p[0]), q[1] - p[1]))); if (d > bd + 1e-9) { bd = d; best = p; } } return best; };
  // link: nodes "x.y.v" (hundredths, tenths) joined by _, then ~ and the edges "u.v"
  A.encode = g => g.pos.map((p, i) => [Math.round(100 * p[0]), Math.round(100 * p[1]), Math.round(10 * g.x[i])].join('.')).join('_') + '~' + g.edges.map(e => e.join('.')).join('_') + '~' + g.target;
  A.decode = function (s) {
    const part = String(s || '').split('~'); if (part.length !== 3) return null;
    const int = t => (/^-?\d{1,3}$/.test(t) ? +t : NaN), pos = [], x = [];
    for (const t of part[0].split('_')) { const v = t.split('.').map(int); if (v.length !== 3 || v.some(Number.isNaN)) return null; pos.push([M.clamp(v[0] / 100, 0, 1), M.clamp(v[1] / 100, 0, 1)]); x.push(M.clamp(v[2] / 10, -A.VMAX, A.VMAX)); }
    if (pos.length < A.NMIN || pos.length > A.NMAX) return null;
    let edges = [];
    if (part[1]) for (const t of part[1].split('_')) { const v = t.split('.').map(int); if (v.length !== 2 || v.some(k => !(k >= 0 && k < pos.length)) || v[0] === v[1]) return null; if (C10.hasEdge(edges, v[0], v[1]) < 0) edges.push(v); }
    const t = int(part[2]);
    return { pos, x, edges, target: t >= 0 && t < pos.length ? t : 0 };
  };

  /* ---------------- Part A: one round of message passing ---------------- */
  A.KINDS = { gcn: 'GCN: degree-normalized sum', mean: 'Mean of the neighborhood', sage: 'GraphSAGE mean' };
  // C10.propMatrix keeps the value of a node that receives no message (it matters only without self-loops)
  A.matrix = function (kind, n, edges, self) {
    if (kind === 'sage') return C10.propMatrix(n, edges, 'mean', false).map((r, i) => r.map((v, j) => 0.5 * v + (i === j ? 0.5 : 0)));
    return C10.propMatrix(n, edges, kind === 'mean' ? 'mean' : 'sym', self !== false);
  };
  A.messages = function (Mx, x, i) {
    const ord = Mx[i].map((_, j) => j).filter(j => j !== i && Mx[i][j] !== 0);
    if (Mx[i][i] !== 0) ord.unshift(i);                     // the node's own message first
    let s = 0;
    const list = ord.map(j => { const p = Mx[i][j] * x[j], from = s; s += p; return { j, w: Mx[i][j], x: x[j], p, from, to: s }; });
    return { list, sum: s, wsum: list.reduce((t, m) => t + m.w, 0) };
  };
  A.layers = function (Mx, x, L) { const H = [x.slice()]; for (let l = 0; l < L; l++) H.push(C10.matVec(Mx, H[l])); return H; };

  /* ---------------- Part B: made-up graphs with labels ---------------- */
  // Three independent random streams (features, edges, labeled nodes), so the mixing slider changes the edges only: the
  // features, the labeled nodes and therefore the whole MLP run stay exactly the same.
  A.NB = 60; A.EPOCHS = 200; A.HID = 8; A.LR = 0.02;
  A.BKINDS = { two: { name: 'Two communities', K: 2 }, three: { name: 'Three communities', K: 3 }, org: { name: 'Organization chart, three departments', K: 3 } };
  const DIRS = { 2: [[-0.8, -0.6], [0.8, 0.6]], 3: [[-0.866, -0.5], [0.866, -0.5], [0, 1]] };
  A.makeB = function (o) {
    o = Object.assign({ kind: 'two', mu: 0.1, sig: 0.6, nl: 4, deg: 4, seed: 1 }, o);
    const kind = A.BKINDS[o.kind] ? o.kind : 'two', K = A.BKINDS[kind].K, n = A.NB;
    const rx = M.rng(1000 + 7 * o.seed), re = M.rng(5000 + 7 * o.seed), rl = M.rng(9000 + 7 * o.seed);
    const y = Array.from({ length: n }, (_, i) => i % K);
    const X = y.map(c => DIRS[K][c].map(m => o.sig * m + rx.normal()));
    const by = Array.from({ length: K }, (_, c) => y.map((_, i) => i).filter(i => y[i] === c));
    const edges = [], seen = new Set(), key = (u, v) => (u < v ? u * n + v : v * n + u);
    const push = (u, v) => { if (u === v || seen.has(key(u, v))) return false; seen.add(key(u, v)); edges.push([u, v]); return true; };
    let level = null;
    if (kind === 'org') {                                    // everyone after the three heads reports to one earlier person
      level = new Array(n).fill(0); const reports = new Array(n).fill(0);
      push(0, 1); push(1, 2); push(0, 2);
      for (let i = K; i < n; i++) {
        const cross = re() < o.mu, c = cross ? (y[i] + 1 + re.int(K - 1)) % K : y[i];
        const open = by[c].filter(j => j < i && reports[j] < 3), m = open.length ? open[0] : by[c][0];
        push(i, m); reports[m]++; level[i] = level[m] + 1;
      }
    } else {
      const m = Math.round(n * o.deg / 2);
      for (let e = 0; e < m; e++) {                          // the first n edges start at every node once: nobody is left out
        const u = e < n ? e : re.int(n);
        for (let t = 0; t < 40; t++) {
          const cross = re() < o.mu, c = cross ? (y[u] + 1 + re.int(K - 1)) % K : y[u];
          if (push(u, by[c][re.int(by[c].length)])) break;
        }
      }
    }
    const lab = new Array(n).fill(false);
    by.forEach(ids => rl.shuffle(ids.slice()).slice(0, o.nl).forEach(i => (lab[i] = true)));   // the same number per class
    const same = edges.filter(([u, v]) => y[u] === y[v]).length;
    return { kind, K, n, X, y, edges, lab, level, pos: layoutB(kind, K, by, n, level), same, hom: edges.length ? same / edges.length : NaN, train: lab.filter(Boolean).length };
  };
  // positions in [0, 1]²: one region per TRUE class, so a wrong color stands out
  function layoutB(kind, K, by, n, level) {
    const pos = new Array(n);
    if (kind === 'org') {
      const top = Math.max(...level);
      by.forEach((ids, c) => {
        for (let l = 0; l <= top; l++) {
          const row = ids.filter(i => level[i] === l), k = row.length;
          row.forEach((i, q) => (pos[i] = [(c + (k === 1 ? 0.5 : 0.09 + 0.82 * q / (k - 1))) / 3, M.clamp(0.06 + 0.88 * l / Math.max(1, top) + (k > 5 ? (q % 2 ? 0.045 : -0.045) : 0), 0.02, 0.98)]));
        }
      });
      return pos;
    }
    const C = K === 2 ? [[0.24, 0.5, 0.23, 0.47], [0.76, 0.5, 0.23, 0.47]] : [[0.22, 0.73, 0.21, 0.26], [0.78, 0.73, 0.21, 0.26], [0.5, 0.24, 0.24, 0.23]];
    by.forEach((ids, c) => ids.forEach((i, q) => { const r = Math.sqrt((q + 0.5) / ids.length), a = 2.39996 * q; pos[i] = [C[c][0] + C[c][2] * r * Math.cos(a), C[c][1] + C[c][3] * r * Math.sin(a)]; }));
    return pos;
  }
  A.sparse = Mx => Mx.map(r => { const o = []; r.forEach((w, j) => { if (w) o.push([j, w]); }); return o; });
  A.gcnS = D => A.sparse(C10.propMatrix(D.n, D.edges, 'sym', true));
  A.idS = n => Array.from({ length: n }, (_, i) => [[i, 1]]);
  const mul = (S, H) => S.map(r => { const o = new Array(H[0].length).fill(0); for (const [j, w] of r) { const h = H[j]; for (let k = 0; k < o.length; k++) o[k] += w * h[k]; } return o; });
  A.mul = mul;

  /* ---------------- Part B: the two-layer network ---------------- */
  // W: one row per output unit. Z = P Wᵀ + b with P = Â H (or P = H for the MLP).
  const dense = (P, W, b) => P.map(p => W.map((w, u) => { let s = b[u]; for (let k = 0; k < p.length; k++) s += w[k] * p[k]; return s; }));
  A.initNet = function (d, h, K, seed) {
    const r = M.rng(300 + 13 * seed), g = (o, i) => { const s = Math.sqrt(6 / (o + i)); return Array.from({ length: o }, () => Array.from({ length: i }, () => s * (2 * r() - 1))); };   // Glorot uniform
    return { W1: g(h, d), b1: new Array(h).fill(0), W2: g(K, h), b2: new Array(K).fill(0) };
  };
  A.forward = function (S, X, N) {
    const P1 = mul(S, X), Z1 = dense(P1, N.W1, N.b1), H1 = Z1.map(r => r.map(v => (v > 0 ? v : 0))), P2 = mul(S, H1), Z2 = dense(P2, N.W2, N.b2);
    return { P1, Z1, H1, P2, Z2, P: Z2.map(M.softmax) };
  };
  // mean cross-entropy over the labeled nodes only, and its gradient (Â is symmetric, so the same S carries it back)
  A.lossGrad = function (S, X, y, lab, N, noGrad) {
    const F = A.forward(S, X, N), m = lab.filter(Boolean).length || 1; let loss = 0;
    const G2 = F.Z2.map((z, i) => { if (!lab[i]) return z.map(() => 0); loss += (M.logsumexp(z) - z[y[i]]) / m; return F.P[i].map((p, k) => (p - (k === y[i] ? 1 : 0)) / m); });
    if (noGrad) return { F, loss };
    const dW = (G, P) => G[0].map((_, u) => P[0].map((_, k) => { let s = 0; for (let i = 0; i < G.length; i++) if (G[i][u]) s += G[i][u] * P[i][k]; return s; }));
    const db = G => G[0].map((_, u) => { let s = 0; for (const g of G) s += g[u]; return s; });
    const back = G2.map(g => N.W2[0].map((_, k) => { let s = 0; for (let u = 0; u < g.length; u++) s += g[u] * N.W2[u][k]; return s; }));
    const G1 = mul(S, back).map((g, i) => g.map((v, k) => (F.Z1[i][k] > 0 ? v : 0)));
    return { F, loss, g: { W1: dW(G1, F.P1), b1: db(G1), W2: dW(G2, F.P2), b2: db(G2) } };
  };
  A.adamInit = N => ({ t: 0, m: zeroLike(N), v: zeroLike(N) });
  const zeroLike = N => ({ W1: N.W1.map(r => r.map(() => 0)), b1: N.b1.map(() => 0), W2: N.W2.map(r => r.map(() => 0)), b2: N.b2.map(() => 0) });
  A.adamStep = function (N, g, S, lr) {
    S.t++; const c1 = 1 - Math.pow(0.9, S.t), c2 = 1 - Math.pow(0.999, S.t);
    const up = (p, q, m, v) => { for (let k = 0; k < p.length; k++) { m[k] = 0.9 * m[k] + 0.1 * q[k]; v[k] = 0.999 * v[k] + 0.001 * q[k] * q[k]; p[k] -= lr * (m[k] / c1) / (Math.sqrt(v[k] / c2) + 1e-8); } };
    ['W1', 'W2'].forEach(k => N[k].forEach((r, i) => up(r, g[k][i], S.m[k][i], S.v[k][i])));
    ['b1', 'b2'].forEach(k => up(N[k], g[k], S.m[k], S.v[k]));
  };
  A.accuracy = function (P, y, lab) { let n = 0, ok = 0; P.forEach((p, i) => { if (!lab[i]) { n++; ok += M.argmax(p) === y[i] ? 1 : 0; } }); return n ? ok / n : NaN; };
  // A = GCN, B = MLP: the same features, labeled nodes and starting weights
  A.newPair = function (D, wseed) {
    const mk = S => { const R = { S, N: A.initNet(D.X[0].length, A.HID, D.K, wseed), ep: 0, hist: [] }; R.opt = A.adamInit(R.N); note(R, D); return R; };
    return { D, A: mk(A.gcnS(D)), B: mk(A.idS(D.n)) };
  };
  function note(R, D) { const q = A.lossGrad(R.S, D.X, D.y, D.lab, R.N, true); R.F = q.F; R.hist.push({ loss: q.loss, acc: A.accuracy(q.F.P, D.y, D.lab) }); }
  function stepRun(R, D, quiet) { const q = A.lossGrad(R.S, D.X, D.y, D.lab, R.N); A.adamStep(R.N, q.g, R.opt, A.LR); R.ep++; if (!quiet) note(R, D); }
  A.stepPair = function (T) { stepRun(T.A, T.D); stepRun(T.B, T.D); return T; };
  A.epoch = T => T.A.ep;
  const finalAcc = (S, D, wseed) => { const R = { S, N: A.initNet(D.X[0].length, A.HID, D.K, wseed), ep: 0, hist: [] }; R.opt = A.adamInit(R.N); for (let e = 0; e < A.EPOCHS; e++) stepRun(R, D, true); note(R, D); return R.hist[0].acc; };
  A.MIXES = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1];
  // one graph of the mixing sweep; the MLP never sees the edges, so its accuracy for a seed holds for every mixing
  A.sweepOne = function (o, mu, seed, mlp) {
    const D = A.makeB(Object.assign({}, o, { mu, seed }));
    return { gcn: finalAcc(A.gcnS(D), D, seed), mlp: mlp == null ? finalAcc(A.idS(D.n), D, seed) : mlp };
  };

  /* ---------------- Part C: depth without weights ---------------- */
  // two features per node, as arrows: they turn from right (left side of the picture) to up (right side), plus seeded noise
  A.featC = function (g, X2) {
    if (X2 && X2.length === g.pos.length) return copy(X2);
    const r = M.rng(77);
    return g.pos.map(p => { const a = (5 + 80 * M.clamp((p[0] - 0.25) / 0.5, 0, 1) + 22 * (r() - 0.5)) * Math.PI / 180, l = 0.8 + 0.5 * r(); return [l * Math.cos(a), l * Math.sin(a)]; });
  };
  // res: 'none' H ← Â H; 'input' H ← (1 − α) Â H + α X; 'prev' H ← (1 − α) Â H + α H
  A.propagate = function (S, X, L, res, alpha) {
    const H = [X.map(r => r.slice())];
    for (let l = 0; l < L; l++) { const P = mul(S, H[l]), R = res === 'input' ? X : H[l]; H.push(res === 'none' || !res ? P : P.map((p, i) => p.map((v, k) => (1 - alpha) * v + alpha * R[i][k]))); }
    return H;
  };
  A.norm2 = H => H.reduce((s, r) => s + r.reduce((t, v) => t + v * v, 0), 0);
  // E(H) = tr(Hᵀ (I − Â) H) / ‖H‖²: 0 when every feature column is a multiple of √d̃ (per connected part)
  A.energy = function (S, H) { const q = A.norm2(H); if (!(q > 1e-300)) return NaN; const P = mul(S, H); let s = 0; H.forEach((r, i) => r.forEach((v, k) => (s += v * (v - P[i][k])))); return Math.max(0, s / q); };
  A.meanCos = function (H) { let s = 0, m = 0; const len = H.map(r => Math.hypot(...r)); for (let i = 0; i < H.length; i++) for (let j = i + 1; j < H.length; j++) if (len[i] > 1e-150 && len[j] > 1e-150) { s += M.dot(H[i], H[j]) / (len[i] * len[j]); m++; } return m ? s / m : NaN; };
  A.dt = g => C10.degrees(C10.adjacency(g.pos.length, g.edges, true));
  A.components = function (n, edges) {
    const c = new Array(n).fill(-1); let k = 0;
    for (let i = 0; i < n; i++) if (c[i] < 0) { const q = [i]; c[i] = k; while (q.length) { const u = q.pop(); edges.forEach(([a, b]) => { const v = a === u ? b : b === u ? a : -1; if (v >= 0 && c[v] < 0) { c[v] = k; q.push(v); } }); } k++; }
    return { of: c, k };
  };
  // the limit of Â^l X: in each connected part, row i → √d̃_i · Σ_j √d̃_j x_j / Σ_j d̃_j
  A.limit = function (g, X) {
    const d = A.dt(g), C = A.components(g.pos.length, g.edges);
    const dir = Array.from({ length: C.k }, (_, c) => { const ids = d.map((_, i) => i).filter(i => C.of[i] === c), t = ids.reduce((s, i) => s + d[i], 0); return X[0].map((_, k) => ids.reduce((s, i) => s + Math.sqrt(d[i]) * X[i][k], 0) / t); });
    return { dir, H: d.map((q, i) => dir[C.of[i]].map(v => Math.sqrt(q) * v)), k: C.k, of: C.of };
  };
  // eigenvalues of Â, largest first; rate = the largest |λ| below the 1s (one per connected part): the drift shrinks by it
  A.eigs = function (g) { const v = M.eigSym(C10.propMatrix(g.pos.length, g.edges, 'sym', true)).values, k = A.components(g.pos.length, g.edges).k, rest = v.slice(k); return { values: v, rate: rest.length ? Math.max(...rest.map(Math.abs)) : 0 }; };

  /* ---------------- the settings in a link, and the scenarios ---------------- */
  A.LMAX = 6; A.DMAX = 32;
  // link parameters → settings, with the lab's defaults for what is missing or not allowed. gk: the graph of Part A, ck of Part C, bk the kind of Part B; tg: the target node, from 0
  A.settings = function (Q) {
    const num = (v, lo, hi, d) => { const x = +v; return v != null && v !== '' && isFinite(x) ? Math.max(lo, Math.min(hi, x)) : d; }, whole = (v, lo, hi, d) => Math.round(num(v, lo, hi, d)), tenth = v => Math.round(10 * v) / 10, has = (o, k) => typeof k === 'string' && Object.prototype.hasOwnProperty.call(o, k);
    const gk = has(A.GRAPHS, Q.g) ? Q.g : 'mix', G = A.GRAPHS[gk];
    return {
      part: ['A', 'B', 'C'].includes(Q.p) ? Q.p : 'A', gk, tg: Q.t == null ? G.target : whole(Q.t, 1, G.pos.length, G.target + 1) - 1, kind: has(A.KINDS, Q.k) ? Q.k : 'gcn', self: String(Q.sl) !== '0', L: whole(Q.L, 1, A.LMAX, 3),
      bk: has(A.BKINDS, Q.d) ? Q.d : 'two', mu: tenth(num(Q.mu, 0, 1, 0.1)), sig: tenth(num(Q.sg, 0, 2, 0.6)), nl: whole(Q.nl, 1, 10, 4), deg: whole(Q.dg, 2, 8, 4), sd: whole(Q.sd, 1, 999, 4),
      ck: Q.gc === 'own' || has(A.GRAPHS, Q.gc) ? Q.gc : 'two', res: Q.rs === 'prev' ? 'prev' : 'input', al: Math.round(20 * num(Q.al, 0, 0.9, 0.2)) / 20, l: whole(Q.l, 0, A.DMAX, A.DMAX)
    };
  };
  // the graphs a scenario of Part B is judged on: seeds 1 to MANY, each with its own features, edges, labels and starting weights
  A.MANY = 20;
  /* set: link parameters of all versions; variants: what each version changes. pic: what the pictures side by side show:
     'value' (every node after each layer), 'many' (test accuracy on many graphs), 'arrows' (Part C, network A), 'energy' (A alone, or A and B).
     Every number in the texts is checked in tools/play_tests/test_graph.py. */
  A.SCENARIOS = [
    { key: 'rule', name: 'Three rules', color: 'teal', notes: '9.3', pic: 'value', set: { g: 'star', L: 3 },
      watch: 'A hub holds 0, its five neighbors hold 1. What does the hub hold after one layer? Three rules, three answers.',
      variants: [
        { key: 'gcn', name: 'GCN', set: {}, see: 'In a graph convolutional network (GCN) each message is divided by the roots of both degrees: 5 × 0.289 = 1.443, more than any value in the graph.' },
        { key: 'mean', name: 'Mean', set: { k: 'mean' }, see: 'The average over the hub and its neighbors: 5 ÷ 6 = 0.833. An average never leaves the range of the values.' },
        { key: 'sage', name: 'GraphSAGE', set: { k: 'sage' }, see: 'Half the hub itself, half the mean of its neighbors: ½ · 0 + ½ · 1 = 0.500. The node counts as much as all its neighbors together.' }] },
    { key: 'loops', name: 'Self-loops', color: 'orange', notes: '9.3', pic: 'value', set: { g: 'star', k: 'mean', L: 6 },
      watch: 'The same hub with the mean rule and six layers. Should a node count its own value too?',
      variants: [
        { key: 'no', name: 'Without', set: { sl: '0' }, see: 'The hub takes the value of its neighbors and they take the value of the hub. They swap 0 and 1 at every layer and never settle.' },
        { key: 'yes', name: 'With', set: {}, see: 'Every node keeps a part of itself. The swings shrink from layer to layer, and all nodes end close to 0.625.' }] },
    { key: 'reach', name: 'How far news travels', color: 'blue', notes: '9.3', pic: 'value', set: { g: 'chain', L: 6 },
      watch: 'Eight nodes in a row. Node 1 holds 1, node 8 holds −1, the others 0. After how many layers does the target hear of node 1?',
      variants: [
        { key: 'n2', name: 'Target node 2', set: { t: 2 }, see: 'One edge away: the news arrives in layer 1.' },
        { key: 'n3', name: 'Target node 3', set: { t: 3 }, see: 'Two edges away: the value is exactly 0 after layer 1 and changes in layer 2.' },
        { key: 'n4', name: 'Target node 4', set: { t: 4 }, see: 'Three edges away: nothing before layer 3. A network with L layers sees L edges far, and no farther. The −1 of node 8 needs four layers.' }] },
    { key: 'mix', name: 'Good and bad edges', color: 'rose', notes: '9.3', pic: 'many', set: { p: 'B' },
      watch: 'A sees the edges, B does not. How many edges join different classes? The percentages are means over 20 made-up graphs.',
      variants: [
        { key: 'm10', name: '10% between', set: {}, see: 'Most neighbors share the class, so mixing them removes noise. The edges help a lot: 87% against 60%.' },
        { key: 'm50', name: '50% between', set: { mu: 0.5 }, see: 'Now a neighbor says nothing about the class. Mixing only blurs the features: 57% with the edges, 60% without.' },
        { key: 'm100', name: '100% between', set: { mu: 1 }, see: 'Every edge joins the two classes. “My neighbors are the other class” is a pattern too, and A learns it: 74% against 60%.' },
        { key: 'three', name: '3 classes, 100%', set: { mu: 1, d: 'three' }, see: 'With three classes, “not my class” leaves two choices. The edges hurt here: 36% with them, 45% without.' }] },
    { key: 'labels', name: 'Few labels', color: 'gold', notes: '9.3', pic: 'many', set: { p: 'B' },
      watch: 'Labels cost money. How many labeled nodes does each class need? A sees the edges, B does not. Means over 20 graphs.',
      variants: [
        { key: 'l1', name: '1 per class', set: { nl: 1 }, see: 'Two labels in all. A still gets 82% right on average, B 59%. But single graphs differ a lot: A runs from 40% to 98%.' },
        { key: 'l4', name: '4 per class', set: {}, see: 'A 87%, B 60%. Three more labels per class help the bad cases of A most: its worst graph has 69%.' },
        { key: 'l10', name: '10 per class', set: { nl: 10 }, see: 'A 89%, B 64%. A gains little on average, but it is reliable now: no graph is below 80%.' }] },
    { key: 'signal', name: 'Features or edges', color: 'purple', notes: '9.3', pic: 'many', set: { p: 'B' },
      watch: 'A node has its own features and its neighbors. When do the edges add something? Means over 20 graphs.',
      variants: [
        { key: 's0', name: 'No signal', set: { sg: 0 }, see: 'The features are pure noise, so B can only guess: 49%. A reaches 68% with nothing but the edges and eight labels.' },
        { key: 's06', name: 'Weak signal', set: {}, see: 'The features help a little (B 60%) and the edges a lot more (A 87%).' },
        { key: 's2', name: 'Clear signal', set: { sg: 2 }, see: 'The features alone are enough: B 96%, A 98%. Here a graph network is hardly worth the trouble.' }] },
    { key: 'degree', name: 'How many neighbors', color: 'green', notes: '9.3', pic: 'many', set: { p: 'B' },
      watch: 'More neighbors of the same class mean more votes. 10% of the edges join different classes. Means over 20 graphs.',
      variants: [
        { key: 'd2', name: '2 edges', set: { dg: 2 }, see: 'About two neighbors per node: A 76%, B 60%.' },
        { key: 'd4', name: '4 edges', set: {}, see: 'About four neighbors per node: A 87%. B stays at 60%, because it never sees an edge.' },
        { key: 'd8', name: '8 edges', set: { dg: 8 }, see: 'About eight neighbors per node: A 98%. The more noisy neighbors you average, the less noise is left.' }] },
    { key: 'deep', name: 'Too many layers', color: 'rose', notes: '9.3', pic: 'arrows', set: { p: 'C' },
      watch: 'Each arrow is a node’s two features. Every layer mixes them with the neighbors. Look at A, the plain stack.',
      variants: [
        { key: 'l2', name: '2 layers', set: { l: 2 }, see: 'The left group still points right, the right group up. The mean cosine between nodes is 0.70; it was 0.62 at the start.' },
        { key: 'l8', name: '8 layers', set: { l: 8 }, see: 'The groups turn toward each other: mean cosine 0.83.' },
        { key: 'l32', name: '32 layers', set: {}, see: 'All arrows point almost the same way: mean cosine 0.99. This is over-smoothing. Only about 10 degrees still separate the groups, and every further layer takes more of it.' }] },
    { key: 'skip', name: 'Residual connections', color: 'purple', notes: '9.3', pic: 'energy', two: true, set: { p: 'C', gc: 'mix' },
      watch: 'The energy says how different neighbors still are. B adds something back at every layer. What stops the fall?',
      variants: [
        { key: 'none', name: 'Nothing', set: { al: 0 }, see: 'B is the same as A. After 32 layers less than a millionth of the energy is left.' },
        { key: 'last', name: 'The last layer', set: { rs: 'prev', al: 0.5 }, see: 'Each layer keeps half of the layer before. The energy falls more slowly, but it still goes to 0.' },
        { key: 'input', name: 'The input', set: {}, see: 'Each layer adds 20% of the first features. The energy stops falling at 0.028 and stays there.' }] },
    { key: 'shape', name: 'Which graph blurs faster', color: 'slate', notes: '9.3', pic: 'energy', set: { p: 'C', l: 8 },
      watch: 'The same plain mixing for eight layers on three graphs. Where do the nodes become alike first?',
      variants: [
        { key: 'star', name: 'One hub', set: { gc: 'star' }, see: 'Every node is at most two edges from every other. Each layer halves the distance to the blurred end state.' },
        { key: 'mix', name: 'Seven nodes', set: { gc: 'mix' }, see: 'Longer paths, slower mixing: about 74% of the distance to the end state survives a layer.' },
        { key: 'two', name: 'Two groups', set: { gc: 'two' }, see: 'One bridge joins the two groups, so news crosses slowly: about 94% of the distance survives a layer.' }] }
  ];
  A.scenario = key => A.SCENARIOS.find(s => s.key === key) || null;
  A.scenarioSet = (s, v) => Object.assign({}, s.set, s.variants[v].set);
  return A;
});
