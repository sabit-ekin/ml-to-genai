/* Playgrounds · Federated learning lab: the lab's math (pure, no DOM). In node: require this file. In the browser:
   window.PGA.federated.

   Part A, eight clients train one small network (2 inputs, H tanh units, 3 classes) on points in the plane.
     dirichlet(r, a)             one draw of class shares from Dirichlet(a, a, a) (gamma draws, Marsaglia and Tsang)
     makeA({task, alpha, sizes, seed})  the clients' points (class shares drawn per client, labels drawn from them), and test points
     netInit, netProbs, netGrad, netLoss, netAcc    the network; netGrad is the full gradient of the mean cross-entropy
     runA(D, {alg, steps, mu, beta, m, rounds})     FedAvg, FedProx, SCAFFOLD (option II), server momentum, or no averaging
     bytes(alg, m)               kilobytes sent in one round, counted from the vectors that travel (4 bytes per number)
   Part B, four clients fit one line (2 weights), so every loss is a bowl and every local step is an affine map.
     makeB(h)                    data, H_k and b_k (gradient of client k: H_k w − b_k), the clients' optima and the pooled optimum
     runB(P, {alg, steps, mu, lr, rounds}), fixedB(P, o)   the path, and the point where FedAvg or FedProx settles
   Part C, six clients send updates of the same kind of line fit.
     maskRound(U, seed, drop)    pairwise masks that cancel in the sum, on whole numbers modulo R
     aggregate(rule, U)          mean, coordinate-wise median, trimmed mean
     runC(o)                     rounds with cheating clients, one aggregation rule
   SCENARIOS, scenario(key), scenarioSet(s, i), scenarioKeys(s, set), scenarioResult(s, i, {sd, sc})   the ready-made cases of the bar above the lab */
(function (root, factory) {
  const node = typeof module !== 'undefined' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else { root.PGA = root.PGA || {}; root.PGA.federated = A; }
})(typeof window !== 'undefined' ? window : globalThis, function (M) {
  'use strict';
  const A = {};
  const sum = a => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; };
  const dist = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2; return Math.sqrt(s); };
  const norm = a => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * a[i]; return Math.sqrt(s); };
  A.dist = dist; A.norm = norm;

  /* ---------------- Part A: data split over the clients ---------------- */
  A.K = 8; A.NC = 3; A.H = 10; A.LR = 0.5; A.ROUNDS = 60;
  A.P = 2 * A.H + A.H + A.H * A.NC + A.NC;                                  // number of weights and biases
  A.TASKS = { arms: 'Three arms', blobs: 'Three blobs', rings: 'Three rings' };
  A.ALPHAS = [0.05, 0.1, 0.3, 1, 3, 10, 100];
  A.SIZES = { equal: [60, 60, 60, 60, 60, 60, 60, 60], uneven: [160, 100, 70, 50, 40, 30, 20, 10] };
  A.NTEST = 600;
  // one draw from Gamma(a, 1), as a logarithm: for tiny a the number itself would be 0
  function logGamma1(r, a) {
    if (a < 1) return logGamma1(r, a + 1) + Math.log(Math.max(1e-300, r())) / a;
    const d = a - 1 / 3, c = 1 / Math.sqrt(9 * d);
    for (;;) {
      const x = r.normal(), v = (1 + c * x) ** 3; if (v <= 0) continue;
      if (Math.log(Math.max(1e-300, r())) < 0.5 * x * x + d - d * v + d * Math.log(v)) return Math.log(d * v);
    }
  }
  A.dirichlet = function (r, a) { const g = a.map(v => logGamma1(r, v)), m = Math.max(...g), e = g.map(v => Math.exp(v - m)), s = sum(e); return e.map(v => v / s); };
  // one point of class c
  function point(task, c, r) {
    if (task === 'blobs') { const t = Math.PI / 2 + c * 2 * Math.PI / 3; return [1.15 * Math.cos(t) + 0.55 * r.normal(), 1.15 * Math.sin(t) + 0.55 * r.normal()]; }
    if (task === 'rings') { const t = 2 * Math.PI * r(), q = [0.35, 1.2, 2.05][c] + 0.17 * r.normal(); return [q * Math.cos(t), q * Math.sin(t)]; }
    const q = 0.25 + 1.95 * r(), t = c * 2 * Math.PI / 3 + 0.9 * q + 0.2 * r.normal(); return [q * Math.cos(t), q * Math.sin(t)];
  }
  A.point = point;
  A.makeA = function (o) {
    const r = M.rng(o.seed * 101 + 7), sizes = A.SIZES[o.sizes], prior = [o.alpha, o.alpha, o.alpha];
    const clients = sizes.map(n => {
      const q = A.dirichlet(r, prior), X = [], y = [];
      for (let i = 0; i < n; i++) { const u = r(); let c = 0, s = q[0]; while (u > s && c < A.NC - 1) s += q[++c]; y.push(c); X.push(point(o.task, c, r)); }
      const count = [0, 1, 2].map(c => y.filter(v => v === c).length);
      return { q, X, y, n, count };
    });
    const t = M.rng(o.seed * 101 + 53), test = { X: [], y: [] };
    for (let i = 0; i < A.NTEST; i++) { const c = i % 3; test.y.push(c); test.X.push(point(o.task, c, t)); }
    const n = sum(sizes), pooled = { X: [].concat(...clients.map(c => c.X)), y: [].concat(...clients.map(c => c.y)), n };
    return { o, clients, test, pooled, n, sizes, share: sizes.map(v => v / n) };
  };

  /* ---------------- the network: w = [input weights (H × 2), hidden biases (H), output weights (3 × H), output biases (3)] ---------------- */
  A.netInit = function (seed) { const r = M.rng(seed * 13 + 5), H = A.H, w = new Float64Array(A.P); for (let j = 0; j < 2 * H; j++) w[j] = r.normal() / Math.SQRT2 * 1.2; for (let j = 0; j < H; j++) w[2 * H + j] = 0.6 * r.normal(); for (let j = 0; j < 3 * H; j++) w[3 * H + j] = r.normal() / Math.sqrt(H); return w; };
  const hid = new Float64Array(64);
  function forward(w, x, p) {                                              // fills hid and p (class probabilities)
    const H = A.H, o1 = 3 * H, o2 = 6 * H; let mx = -Infinity;
    for (let j = 0; j < H; j++) hid[j] = Math.tanh(w[2 * j] * x[0] + w[2 * j + 1] * x[1] + w[2 * H + j]);
    for (let c = 0; c < 3; c++) { let z = w[o2 + c]; for (let j = 0; j < H; j++) z += w[o1 + c * H + j] * hid[j]; p[c] = z; if (z > mx) mx = z; }
    let s = 0; for (let c = 0; c < 3; c++) s += (p[c] = Math.exp(p[c] - mx)); for (let c = 0; c < 3; c++) p[c] /= s;
    return p;
  }
  A.netProbs = (w, x) => Array.from(forward(w, x, [0, 0, 0]));
  const P3 = [0, 0, 0];
  A.netClass = function (w, x) { const p = forward(w, x, P3); return p[0] >= p[1] && p[0] >= p[2] ? 0 : p[1] >= p[2] ? 1 : 2; };
  A.netLoss = function (w, D) { let s = 0; for (let i = 0; i < D.X.length; i++) s -= Math.log(Math.max(1e-300, forward(w, D.X[i], P3)[D.y[i]])); return s / D.X.length; };
  A.netAcc = function (w, D) { let s = 0; for (let i = 0; i < D.X.length; i++) if (A.netClass(w, D.X[i]) === D.y[i]) s++; return s / D.X.length; };
  A.netGrad = function (w, D, g) {
    const H = A.H, o1 = 3 * H, o2 = 6 * H, n = D.X.length; g = g || new Float64Array(A.P); g.fill(0);
    for (let i = 0; i < n; i++) {
      const x = D.X[i], p = forward(w, x, P3); p[D.y[i]] -= 1;             // p is now the output error
      for (let c = 0; c < 3; c++) { g[o2 + c] += p[c]; for (let j = 0; j < H; j++) g[o1 + c * H + j] += p[c] * hid[j]; }
      for (let j = 0; j < H; j++) { let e = 0; for (let c = 0; c < 3; c++) e += p[c] * w[o1 + c * H + j]; e *= 1 - hid[j] * hid[j]; g[2 * j] += e * x[0]; g[2 * j + 1] += e * x[1]; g[2 * H + j] += e; }
    }
    for (let j = 0; j < A.P; j++) g[j] /= n;
    return g;
  };

  /* ---------------- Part A: the rounds ---------------- */
  A.ALGS = { avg: 'FedAvg', prox: 'FedProx', scaf: 'SCAFFOLD', mom: 'FedAvgM', alone: 'No averaging' };
  // numbers that travel in one round: the model goes down and comes back; SCAFFOLD sends a second vector of the same size both ways
  A.vectors = alg => (alg === 'alone' ? 0 : alg === 'scaf' ? 4 : 2);
  A.bytes = (alg, m) => A.vectors(alg) * m * A.P * 4 / 1000;
  // m of the K clients, drawn without replacement; the same draw for every algorithm with the same seed
  A.sampleClients = function (r, m, K) { const a = Array.from({ length: K }, (_, i) => i); for (let i = 0; i < m; i++) { const j = i + Math.floor(r() * (K - i)); [a[i], a[j]] = [a[j], a[i]]; } return a.slice(0, m).sort((x, y) => x - y); };
  // weights of the average: n_k over the sampled clients only (McMahan et al., corrected pseudo-code)
  A.lambdas = (sizes, S) => { const t = sum(S.map(k => sizes[k])); return S.map(k => sizes[k] / t); };
  A.startA = function (D, o) {
    const w = A.netInit(D.o.seed), zero = () => new Float64Array(A.P);
    const s = { D, o, r: M.rng(D.o.seed * 77 + 3), hist: [{ w, S: [], ws: [], lam: [], kb: 0 }], c: zero(), ci: D.clients.map(zero), v: zero(), own: o.alg === 'alone' ? D.clients.map(() => w.slice()) : null };
    return s;
  };
  // local training of client k from the global model w: `steps` full-batch gradient steps
  A.localA = function (D, k, w, o, c, ck) {
    const y = w.slice(), g = new Float64Array(A.P), lr = o.lr || A.LR;
    for (let t = 0; t < o.steps; t++) {
      A.netGrad(y, D.clients[k], g);
      for (let j = 0; j < A.P; j++) y[j] -= lr * (g[j] + (o.alg === 'prox' ? o.mu * (y[j] - w[j]) : 0) + (o.alg === 'scaf' ? c[j] - ck[j] : 0));
    }
    return y;
  };
  A.roundA = function (s) {
    const { D, o } = s, last = s.hist[s.hist.length - 1], w = last.w, P = A.P, lr = o.lr || A.LR;
    const S = o.alg === 'alone' ? D.clients.map((_, k) => k) : A.sampleClients(s.r, o.m, D.clients.length), lam = A.lambdas(D.sizes, S);
    const ws = S.map(k => A.localA(D, k, s.own ? s.own[k] : w, o, s.c, s.ci[k]));
    const nw = new Float64Array(P);
    if (s.own) { s.own = ws; nw.set(w); }
    else {
      const d = new Float64Array(P); ws.forEach((y, i) => { for (let j = 0; j < P; j++) d[j] += lam[i] * (y[j] - w[j]); });
      if (o.alg === 'mom') for (let j = 0; j < P; j++) d[j] = s.v[j] = o.beta * s.v[j] + d[j];
      for (let j = 0; j < P; j++) nw[j] = w[j] + d[j];
      if (o.alg === 'scaf') {                                                // option II; the server's c stays the size-weighted mean of the clients' c_k
        const dc = new Float64Array(P);
        S.forEach((k, i) => { const ck = s.ci[k], y = ws[i]; for (let j = 0; j < P; j++) { const nc = ck[j] - s.c[j] + (w[j] - y[j]) / (o.steps * lr); dc[j] += D.share[k] * (nc - ck[j]); ck[j] = nc; } });
        for (let j = 0; j < P; j++) s.c[j] += dc[j];
      }
    }
    s.hist.push({ w: nw, S, ws, lam, kb: last.kb + A.bytes(o.alg, S.length) });
    return s;
  };
  const score = (s, h) => {
    const D = s.D;
    if (s.own) { const a = h.ws.length ? h.ws.map(v => A.netAcc(v, D.test)) : D.clients.map(() => A.netAcc(h.w, D.test)); h.alone = a; h.acc = sum(a) / a.length; h.loss = h.ws.length ? sum(h.ws.map((v, i) => D.share[i] * A.netLoss(v, D.clients[i]))) : A.netLoss(h.w, D.pooled); h.drift = 0; return; }
    h.acc = A.netAcc(h.w, D.test); h.loss = A.netLoss(h.w, D.pooled);
    h.drift = h.ws.length ? sum(h.ws.map((v, i) => h.lam[i] * dist(v, h.w))) : 0;
  };
  A.runA = function (D, o) { const s = A.startA(D, o), R = o.rounds || A.ROUNDS; score(s, s.hist[0]); for (let t = 0; t < R; t++) { A.roundA(s); score(s, s.hist[t + 1]); } return s; };
  // the reference: the same network from the same start, trained on all points in one place
  A.pooledA = function (D, steps) { const w = A.netInit(D.o.seed), g = new Float64Array(A.P); for (let t = 0; t < (steps || 1500); t++) { A.netGrad(w, D.pooled, g); for (let j = 0; j < A.P; j++) w[j] -= A.LR * g[j]; } return { w, acc: A.netAcc(w, D.test), loss: A.netLoss(w, D.pooled) }; };
  // the first round after which accuracy has reached the goal, or null
  A.firstRound = (s, goal) => { const i = s.hist.findIndex((h, j) => j && h.acc >= goal); return i < 0 ? null : i; };

  /* ---------------- 2 × 2 helpers ---------------- */
  const mv = (H, w) => [H[0][0] * w[0] + H[0][1] * w[1], H[1][0] * w[0] + H[1][1] * w[1]];
  const solve = (H, b) => { const d = H[0][0] * H[1][1] - H[0][1] * H[1][0]; return [(b[0] * H[1][1] - b[1] * H[0][1]) / d, (H[0][0] * b[1] - H[1][0] * b[0]) / d]; };
  A.mv = mv; A.solve = solve;

  /* ---------------- Part B: one line, four clients ---------------- */
  // Client k measures at its own places x (centre CX, half-width WX) and its line differs from the common one by h times (DS, DI).
  // The curvatures H_k therefore differ, and so do the optima: both are needed for FedAvg to settle in the wrong place.
  A.B = { n: [40, 30, 20, 30], CX: [-0.9, 0.9, 0.1, 1.2], WX: [0.7, 0.5, 1.6, 0.4], DS: [1.1, -0.9, 0.5, -1.2], DI: [0.9, 0.7, -1.3, -0.4], slope: 0.8, icpt: 0.5, noise: 0.25 };
  A.stat = function (pts) {                                                  // H = mean of x̃x̃ᵀ and b = mean of x̃y with x̃ = (x, 1); loss = ½ wᵀHw − bᵀw + ½ mean y²
    const n = pts.length; let sxx = 0, sx = 0, sxy = 0, sy = 0, syy = 0; pts.forEach(([x, y]) => { sxx += x * x; sx += x; sxy += x * y; sy += y; syy += y * y; });
    return { n, H: [[sxx / n, sx / n], [sx / n, 1]], b: [sxy / n, sy / n], yy: syy / n };
  };
  A.quad = (q, w) => { const g = mv(q.H, w); return 0.5 * (w[0] * g[0] + w[1] * g[1]) - q.b[0] * w[0] - q.b[1] * w[1] + 0.5 * q.yy; };
  A.quadGrad = (q, w) => { const g = mv(q.H, w); return [g[0] - q.b[0], g[1] - q.b[1]]; };
  A.makeB = function (h, seed) {
    const S = A.B, r = M.rng((seed || 1) * 31 + 2);
    const clients = S.n.map((n, k) => { const pts = []; for (let i = 0; i < n; i++) { const x = S.CX[k] * h + (S.WX[k] * h + 1.5 * (1 - h)) * (2 * (i + 0.5) / n - 1), y = (S.slope + h * S.DS[k]) * x + S.icpt + h * S.DI[k] + S.noise * r.normal(); pts.push([x, y]); } const q = A.stat(pts); q.pts = pts; q.opt = solve(q.H, q.b); return q; });
    return A.poolB(clients, h);
  };
  A.poolB = function (clients, h) {
    const n = sum(clients.map(c => c.n)), lam = clients.map(c => c.n / n), H = [[0, 0], [0, 0]], b = [0, 0]; let yy = 0;
    clients.forEach((c, k) => { for (let i = 0; i < 2; i++) { b[i] += lam[k] * c.b[i]; for (let j = 0; j < 2; j++) H[i][j] += lam[k] * c.H[i][j]; } yy += lam[k] * c.yy; });
    const pool = { n, H, b, yy }; pool.opt = solve(H, b); pool.min = A.quad(pool, pool.opt);
    return { h, clients, lam, pool, opt: pool.opt };
  };
  // the local path of client k: every point after 0, 1, …, steps gradient steps
  A.pathB = function (P, k, w, o, c, ck) {
    const q = P.clients[k], path = [w.slice()]; let y = w.slice();
    for (let t = 0; t < o.steps; t++) { const g = A.quadGrad(q, y); y = [0, 1].map(j => y[j] - o.lr * (g[j] + (o.alg === 'prox' ? o.mu * (y[j] - w[j]) : 0) + (o.alg === 'scaf' ? c[j] - ck[j] : 0))); path.push(y); }
    return path;
  };
  A.runB = function (P, o) {
    const K = P.clients.length, zero = () => [0, 0]; let c = zero(), ci = P.clients.map(zero);
    const rec = (w, x) => Object.assign({ w, gap: A.quad(P.pool, w) - P.pool.min, d: dist(w, P.opt) }, x), hist = [rec(o.w0 ? o.w0.slice() : [-1.5, -1], { paths: null, c, ci })];
    for (let t = 0; t < o.rounds; t++) {
      const w = hist[t].w, paths = P.clients.map((_, k) => A.pathB(P, k, w, o, c, ci[k])), ys = paths.map(p => p[p.length - 1]);
      const nw = [0, 1].map(j => sum(ys.map((y, k) => P.lam[k] * y[j]))), used = { c, ci };
      if (o.alg === 'scaf') { const nc = ci.map((ck, k) => [0, 1].map(j => ck[j] - c[j] + (w[j] - ys[k][j]) / (o.steps * o.lr))); c = [0, 1].map(j => c[j] + sum(nc.map((v, k) => P.lam[k] * (v[j] - ci[k][j])))); ci = nc; }
      hist.push(rec(nw, { paths, ys, from: w, c: used.c, ci: used.ci, drift: sum(ys.map((y, k) => P.lam[k] * dist(y, nw))) }));
    }
    return { o, hist, K };
  };
  // One round of FedAvg or FedProx is an affine map w → Tw + t. It settles where w = Tw + t. SCAFFOLD settles at the optimum.
  A.fixedB = function (P, o) {
    if (o.alg === 'scaf') return P.opt.slice();
    const f = w => { const ys = P.clients.map((_, k) => { const p = A.pathB(P, k, w, o); return p[p.length - 1]; }); return [0, 1].map(j => sum(ys.map((y, k) => P.lam[k] * y[j]))); };
    const t = f([0, 0]), a = f([1, 0]), b = f([0, 1]);
    return solve([[1 - (a[0] - t[0]), -(b[0] - t[0])], [-(a[1] - t[1]), 1 - (b[1] - t[1])]], t);
  };
  A.STEPS = [1, 2, 5, 10, 20, 50];
  A.HS = [0, 0.1, 0.3, 0.6];
  A.MUS = [0, 0.01, 0.1, 0.3, 1, 3];

  /* ---------------- Part C: secure sum against robust averages ---------------- */
  // numbers travel as whole thousandths, and only the last six digits are kept (modulo R = 1,000,000)
  A.C = { K: 6, R: 1000000, SCALE: 1000, steps: 5, lr: 0.2, rounds: 30, w0: [-1.5, -1], LOST: 20 };
  A.makeC = function (seed, h) {                                             // six clients, all measuring the same line with a small difference of their own
    const r = M.rng(seed * 57 + 11), n = 20, clients = [];
    for (let k = 0; k < A.C.K; k++) { const ds = h * r.normal(), di = h * r.normal(), pts = []; for (let i = 0; i < n; i++) { const x = -1.5 + 3 * r(); pts.push([x, (0.8 + ds) * x + 0.5 + di + 0.25 * r.normal()]); } const q = A.stat(pts); q.pts = pts; q.opt = solve(q.H, q.b); clients.push(q); }
    return clients;
  };
  const mod = (a, R) => ((a % R) + R) % R;
  A.mod = mod;
  A.encode = x => mod(Math.round(x * A.C.SCALE), A.C.R);
  A.decode = q => (q >= A.C.R / 2 ? q - A.C.R : q) / A.C.SCALE;              // numbers in the upper half stand for negative ones
  // Every pair u < v shares a random number per coordinate: u adds it, v subtracts it. drop = a client that goes silent after the
  // masks are agreed; recovered = the others reveal the numbers they shared with it, so the server can take them out again.
  A.maskRound = function (U, seed, drop, recovered) {
    const R = A.C.R, K = U.length, D = U[0].length, r = M.rng(seed * 991 + 17), pair = [];
    for (let u = 0; u < K; u++) { pair.push([]); for (let v = 0; v < K; v++) pair[u].push(new Array(D).fill(0)); }
    for (let u = 0; u < K; u++) for (let v = u + 1; v < K; v++) for (let j = 0; j < D; j++) { const s = Math.floor(r() * R); pair[u][v][j] = s; pair[v][u][j] = mod(-s, R); }
    const plain = U.map(x => x.map(A.encode)), mask = pair.map(p => Array.from({ length: D }, (_, j) => mod(sum(p.map(q => q[j])), R))), sent = plain.map((q, u) => q.map((v, j) => mod(v + mask[u][j], R)));
    const on = U.map((_, u) => u).filter(u => u !== drop), raw = Array.from({ length: D }, (_, j) => mod(sum(on.map(u => sent[u][j])), R));
    const left = Array.from({ length: D }, (_, j) => (drop == null ? 0 : mod(sum(on.map(u => pair[u][drop][j])), R)));     // masks shared with the silent client: nothing cancels them
    const total = raw.map((v, j) => (recovered ? mod(v - left[j], R) : v)), ok = drop == null || !!recovered;
    return { pair, plain, mask, sent, on, raw, left, total, ok, mean: total.map(v => A.decode(v) / on.length) };
  };
  A.RULES = { mean: 'Mean', median: 'Median', trim: 'Trimmed mean' };
  A.aggregate = function (rule, U, cut) {
    const D = U[0].length;
    return Array.from({ length: D }, (_, j) => { const v = U.map(x => x[j]).sort((a, b) => a - b), n = v.length;
      if (rule === 'median') return n % 2 ? v[(n - 1) / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
      if (rule === 'trim') { const c = Math.min(cut == null ? 1 : cut, Math.ceil(n / 2) - 1); return sum(v.slice(c, n - c)) / (n - 2 * c); }
      return sum(v) / n; });
  };
  A.ATTACKS = { flip: 'Reversed, ×3', push: 'Same large push', sly: 'Small push' };
  // what a cheating client sends instead of its honest update u; spread = the honest updates' standard deviations
  A.cheat = function (kind, u, honest) {
    if (kind === 'flip') return u.map(v => -3 * v);
    if (kind === 'push') return [4, -4];
    return u.map((_, j) => { const v = honest.map(x => x[j]), m = sum(v) / v.length, s = Math.sqrt(sum(v.map(x => (x - m) ** 2)) / v.length); return m + (j ? -1 : 1) * (1.5 * s + 0.05); });
  };
  // o: clients, bad (how many of the last clients cheat), kind, rule, cut, secure (the mean is computed from masked whole numbers), drop, recovered, seed
  A.runC = function (o) {
    const cl = o.clients, K = cl.length, good = cl.map((_, k) => k).filter(k => k < K - o.bad), target = A.poolB(good.map(k => cl[k]), 0).opt;
    const P = { clients: cl }, L = { alg: 'avg', steps: A.C.steps, lr: A.C.lr }, hist = [{ w: A.C.w0.slice(), d: dist(A.C.w0, target) }];
    for (let t = 0; t < (o.rounds || A.C.rounds); t++) {
      const w = hist[t].w, near = w.every(v => Math.abs(v) < A.C.LOST), hon = cl.map((_, k) => { const p = A.pathB(P, k, w, L); return p[p.length - 1].map((v, j) => v - w[j]); });
      const U = hon.map((u, k) => (k < K - o.bad ? u : A.cheat(o.kind, u, good.map(g => hon[g]))));
      let sec = null, up;
      if (o.secure) { sec = A.maskRound(U, o.seed * 100 + t, o.drop, o.recovered); up = sec.ok ? sec.mean : [0, 0]; }                       // a round whose masks do not cancel is thrown away
      else up = A.aggregate(o.rule, U.filter((_, k) => k !== o.drop), o.cut);
      const nw = near ? w.map((v, j) => v + up[j]) : w.slice();
      hist.push({ w: nw, from: w, U, honest: hon, sec, up, d: dist(nw, target) });
    }
    return { o, hist, target, good };
  };

  /* ---------------- Showdown: every method on the same clients ---------------- */
  A.ALL = ['avg', 'prox', 'scaf', 'mom'];                                     // Part A
  A.THREE = ['avg', 'prox', 'scaf'];                                          // Part B
  // final accuracy of the four methods on one draw of clients; every method starts from the same network and draws the same clients per round
  A.drawAll = (D, o) => { const r = {}; A.ALL.forEach(k => { const s = A.runA(D, Object.assign({}, o, { alg: k })); r[k] = s.hist[s.hist.length - 1].acc; }); return r; };
  // mean of the final accuracy, the lowest one, and on how many draws the method was best (ties count for everybody)
  A.tally = function (list) {
    const o = {}; A.ALL.forEach(k => { const v = list.map(r => r[k]); o[k] = { mean: v.length ? sum(v) / v.length : NaN, min: v.length ? Math.min(...v) : NaN, best: list.filter(r => r[k] >= Math.max(...A.ALL.map(q => r[q])) - 1e-12).length }; });
    return o;
  };
  // loss above the best shared line where a method settles
  A.settleGap = (P, o) => Math.max(0, A.quad(P.pool, A.fixedB(P, o)) - P.pool.min);
  // the three rules of Part C (the mean through masked sums) with 0 to 3 cheaters: grid[rule][cheaters] = a finished run.
  // Trimming 2 at each end of six numbers leaves the middle two, which is the median, so that rule is not listed twice.
  A.RULE3 = ['mean', 'median', 'trim'];
  A.rules = (clients, kind, seed) => { const o = {}; A.RULE3.forEach(rule => { o[rule] = [0, 1, 2, 3].map(bad => A.runC({ clients, bad, kind, rule, cut: 1, seed, secure: rule === 'mean' })); }); return o; };

  /* ---------------- scenarios: ready-made cases. The settings have the names of the lab's link parameters ----------------
     Parts A and B: a version is run A (run B is hidden while a scenario is open). Part C: a version is the run named by `ab`. */
  A.DEF = {
    A: { p: 'A', t: 'rings', al: 0.1, sz: 'equal', aa: 'avg', ea: 20, ma: 8, ua: 0.1, ab: 'scaf', sh: 'A' },
    B: { p: 'B', h: 1, lr: 0.3, ba: 'avg', sa: 20, va: 1, bb: 'scaf', bs: 'A' },
    C: { p: 'C', bad: 1, kd: 'push', hc: 0.1, dr: 'no', ru: 'median', cut: 1 }
  };
  A.SCENARIOS = [
    { key: 'mix', name: 'Alike or different?', color: 'teal', part: 'A', notes: '7.8', watch: 'Eight clients, plain FedAvg. Only one thing changes: how different the mix of classes is from client to client.', base: {}, variants: [
      { key: 'same', name: 'Alike', set: { al: 100 }, see: 'Every client holds all three classes. After ten rounds the model is right on more than 90%.' },
      { key: 'some', name: 'Different', set: { al: 0.3 }, see: 'Most clients have one main class. It gets there too, in more than twenty rounds.' },
      { key: 'very', name: 'Very different', set: { al: 0.1 }, see: 'Some clients see a single class. Training is slow, and with some draws of clients it stays far behind.' }] },
    { key: 'steps', name: 'Work more, send less', color: 'gold', part: 'A', notes: '7.8', watch: 'Same clients, same 60 rounds, same traffic. How much should a client train before it sends its weights?', base: { al: 1 }, variants: [
      { key: 's1', name: '1 local step', set: { ea: 1 }, see: 'Every trip brings one small step. After 60 rounds the model is still poor.' },
      { key: 's5', name: '5 local steps', set: { ea: 5 }, see: 'Five times the work for the same traffic, and a better model.' },
      { key: 's20', name: '20 local steps', set: { ea: 20 }, see: 'The best of the three here. These clients are not too different.' }] },
    { key: 'cure', name: 'Which method helps?', color: 'purple', part: 'A', notes: '7.8', watch: 'Very different clients, and four ways to train them. Which one comes close to pooled data?', base: {}, variants: [
      { key: 'avg', name: 'FedAvg', set: { aa: 'avg' }, see: 'Only averages. The clients pull apart, and the model stays behind.' },
      { key: 'prox', name: 'FedProx', set: { aa: 'prox' }, see: 'A leash on every client. It walks less far, so here it is even slower.' },
      { key: 'mom', name: 'FedAvgM', set: { aa: 'mom' }, see: 'Momentum on the server. Much faster, for the same traffic.' },
      { key: 'scaf', name: 'SCAFFOLD', set: { aa: 'scaf', ab: 'avg' }, see: 'Corrects every local step. Close to pooled data, for twice the traffic.' }] },
    { key: 'few', name: 'Who takes part?', color: 'rose', part: 'A', notes: '7.8', watch: 'The server asks only some of the eight very different clients in each round. Look at how much the curve jumps.', base: {}, variants: [
      { key: 'm8', name: 'All 8', set: { ma: 8 }, see: 'Everybody has a say in every round. The curve is calm.' },
      { key: 'm2', name: '2 of 8', set: { ma: 2 }, see: 'A quarter of the traffic. Whole classes are forgotten and learned again.' },
      { key: 'm1', name: '1 of 8', set: { ma: 1 }, see: 'The model follows whoever came last. It gains and loses classes all the time.' },
      { key: 'fix', name: '2, SCAFFOLD', set: { ma: 2, aa: 'scaf', ab: 'avg' }, see: 'Each client remembers how it differs from the others. Two now get past 90%.' }] },
    { key: 'drift', name: 'How far may they walk?', color: 'orange', part: 'B', notes: '7.8', watch: 'Four clients fit one line with FedAvg. The more steps they take alone, the further the path ends from the star.', base: {}, variants: [
      { key: 'e1', name: '1 step', set: { sa: 1 }, see: 'Slow at first, but it ends at the star.' },
      { key: 'e5', name: '5 steps', set: { sa: 5 }, see: 'Fast, and it stops just beside the star.' },
      { key: 'e20', name: '20 steps', set: { sa: 20 }, see: 'Close after one round. More rounds do not bring it closer.' },
      { key: 'e50', name: '50 steps', set: { sa: 50 }, see: 'The clients walk even further towards their own best lines. The average misses the shared one.' }] },
    { key: 'leash', name: 'Stop the drift', color: 'green', part: 'B', notes: '7.8', watch: 'Twenty local steps every time. Which method still ends at the star, and which one is slow?', base: {}, variants: [
      { key: 'none', name: 'FedAvg', set: { ba: 'avg' }, see: 'No protection. It settles in the wrong place.' },
      { key: 'soft', name: 'FedProx, μ = 1', set: { ba: 'prox', va: 1 }, see: 'A soft leash. The mistake is about eight times smaller.' },
      { key: 'hard', name: 'FedProx, μ = 3', set: { ba: 'prox', va: 3 }, see: 'A short leash. It ends closer still, but the first rounds are slow.' },
      { key: 'corr', name: 'SCAFFOLD', set: { ba: 'scaf', bb: 'avg' }, see: 'The corrections remove the cause. It ends at the star.' }] },
    { key: 'cheat', name: 'One client cheats', color: 'slate', part: 'C', ab: 'B', notes: '7.8', watch: 'Client 6 sends the same large push in every round. Which average lets it through? The versions are run B.', base: {}, variants: [
      { key: 'none', name: 'Nobody, mean', set: { bad: 0, ru: 'mean' }, see: 'Without a cheater, the mean is all you need.' },
      { key: 'mean', name: 'Mean', set: { ru: 'mean' }, see: 'One client out of six is enough to pull the line away.' },
      { key: 'trim', name: 'Trimmed mean', set: { ru: 'trim' }, see: 'The largest and the smallest number are left out. The cheater is gone.' },
      { key: 'med', name: 'Median', set: { ru: 'median' }, see: 'The middle does not care how large the push is.' }] },
    { key: 'many', name: 'How many cheaters?', color: 'rose', part: 'C', ab: 'B', notes: '7.8', watch: 'The median looks safe with one cheater out of six. Now more of them send the same push. The versions are run B.', base: {}, variants: [
      { key: 'b1', name: '1 cheats', set: { bad: 1 }, see: 'The two middle numbers are honest.' },
      { key: 'b2', name: '2 cheat', set: { bad: 2 }, see: 'Still honest in the middle, only a little to one side.' },
      { key: 'b3', name: '3 cheat', set: { bad: 3 }, see: 'Half of the clients cheat. The middle is half theirs, and the line is pulled far away.' }] },
    { key: 'silent', name: 'A client goes silent', color: 'blue', part: 'C', ab: 'A', notes: '7.8', watch: 'The updates are hidden by masks that cancel in the sum. Then client 1 loses its connection. The versions are run A.', base: { bad: 0 }, variants: [
      { key: 'all', name: 'All answer', set: { dr: 'no' }, see: 'The masks cancel, and the line is learned.' },
      { key: 'lost', name: 'One is silent', set: { dr: 'lost' }, see: 'Its masks stay in the sum. Every round is thrown away, and nothing is learned.' },
      { key: 'rec', name: 'Repaired', set: { dr: 'rec' }, see: 'The others give the missing masks away. The five that answered train on.' }] }
  ];
  A.scenario = k => A.SCENARIOS.find(s => s.key === k) || null;
  A.scenarioSet = (s, i) => Object.assign({}, A.DEF[s.part], s.base, s.variants[i].set);
  // the settings that decide whether a version still holds; μ and the cut count only where they are used
  A.scenarioKeys = (s, o) => (s.part === 'A' ? ['p', 't', 'al', 'sz', 'aa', 'ea', 'ma'].concat(o.aa === 'prox' ? ['ua'] : []) : s.part === 'B' ? ['p', 'h', 'lr', 'ba', 'sa'].concat(o.ba === 'prox' ? ['va'] : []) : ['p', 'bad', 'kd', 'hc', 'dr', 'ru'].concat(o.ru === 'trim' ? ['cut'] : []));
  // the finished run of version i; sd: the draw of clients in Part A, sc: in Part C
  A.scenarioRun = function (s, i, o) {
    const q = A.scenarioSet(s, i); o = o || {};
    if (s.part === 'A') return A.runA(A.makeA({ task: q.t, alpha: q.al, sizes: q.sz, seed: o.sd || 1 }), { alg: q.aa, steps: q.ea, m: q.ma, mu: q.ua, beta: 0.7, rounds: A.ROUNDS });
    if (s.part === 'B') return A.runB(A.makeB(q.h, o.sb), { alg: q.ba, steps: q.sa, mu: q.va, lr: q.lr, rounds: 40 });
    return A.runC({ clients: A.makeC(o.sc || 1, q.hc), bad: q.bad, kind: q.kd, seed: o.sc || 1, drop: q.dr === 'no' ? null : 0, recovered: q.dr === 'rec', rule: s.ab === 'A' ? 'mean' : q.ru, secure: s.ab === 'A', cut: q.cut });
  };
  // what the bar and the Inspector say about a finished run
  A.summary = function (part, r) {
    const h = r.hist, e = h[h.length - 1];
    if (part === 'A') { const tail = h.slice(-20).map(q => q.acc), f = A.firstRound(r, 0.9); return { acc: e.acc, lo: Math.min(...tail), hi: Math.max(...tail), first: f, kb: e.kb, kbFirst: f == null ? null : h[f].kb }; }
    if (part === 'B') return { gap: Math.max(0, e.gap), early: Math.max(0, h[5].gap), drift: e.drift };
    return { d: e.d, ran: e.w.some(v => Math.abs(v) >= A.C.LOST) };
  };
  A.scenarioResult = (s, i, o) => A.summary(s.part, A.scenarioRun(s, i, o));
  return A;
});
