/* Playgrounds · Privacy-preserving learning lab: the lab's math (pure, no DOM). In node: require this file (it loads
   ../widgets-ch07c.js for its side effect and reads globalThis.Widgets.c7pvlib). In the browser: window.PGA.privacy.

   Part A, one count released with noise (add/remove neighbors, so the count has sensitivity 1).
     PEOPLE, counts(target)        the made-up table and its count with and without one person
     lapScale(eps)                 b = Δ₁/ε, pure ε-differential privacy
     gaussDelta(eps, r)            the exact δ of the Gaussian mechanism with r = Δ₂/σ (Balle and Wang, 2018):
                                   Φ(r/2 − ε/r) − e^ε Φ(−r/2 − ε/r)
     gaussSigma(eps, delta)        the smallest σ that meets it (bisection); classicSigma is √(2 ln(1.25/δ))/ε
     gaussEps(r, delta)            the exact ε for a given r (k releases of one count are one release with r√k)
     release(mech, scale, c, u)    c + noise at the quantile u, so two mechanisms can share the same random number
     logRatio(mech, scale, x, c1, c0)  log of density(x | c1) / density(x | c0)
   Part B, federated averaging on section 7.8's data and rounds (c7pvlib: fedData, fedTest, fedRound, central, drift).
     fedSetup(h), fedRun(setup, steps, weighted, rounds), invert(g) (one record read back from its own gradient)
   Part C, DP-SGD on logistic regression with more weights than the data can pin down.
     dpData(o), dpRun(data, o), gradsAt(data, run, t), logRho(alpha, q, sigma), accountant(q, sigma, delta), roc(...)
   Scenarios: SCENARIOS (settings by link key), scenario(key), scenarioSet(s, i), scenarioKeys(s), scenarioResult(s, i, seeds). */
(function (root, factory) {
  const node = typeof module !== 'undefined' && module.exports;
  let L;
  if (node) { require('../widgets-ch07c.js'); L = globalThis.Widgets.c7pvlib; } else L = root.Widgets && root.Widgets.c7pvlib;
  const M = node ? require('./pgmath.js') : root.PGM;
  const A = factory(L, M);
  if (node) module.exports = A; else { root.PGA = root.PGA || {}; root.PGA.privacy = A; }
})(typeof window !== 'undefined' ? window : globalThis, function (L, M) {
  'use strict';
  const A = { L };
  const S2PI = Math.sqrt(2 * Math.PI);

  /* ---------------- the normal distribution ---------------- */
  // log of the upper tail P(Z > x) for x ≥ 0: a series near 0, a continued fraction further out
  function logTail(x) {
    if (x < 2.5) {
      let t = x, s = x; for (let k = 1; k < 200 && Math.abs(t) > 1e-18 * Math.abs(s); k++) { t *= x * x / (2 * k + 1); s += t; }
      return Math.log(0.5 - s * Math.exp(-x * x / 2) / S2PI);
    }
    let f = 0; for (let k = 160; k >= 1; k--) f = k / (x + f);      // 1/(x + 1/(x + 2/(x + 3/(x + …
    return -x * x / 2 - Math.log(S2PI) - Math.log(x + f);
  }
  A.logPhi = x => (x <= 0 ? logTail(-x) : Math.log1p(-Math.exp(logTail(x))));
  A.phi = x => (x <= 0 ? Math.exp(logTail(-x)) : 1 - Math.exp(logTail(x)));
  // inverse of the normal cumulative distribution: bisection for a start, then Newton steps
  A.ppf = function (u) {
    if (u <= 0) return -Infinity; if (u >= 1) return Infinity;
    if (u > 0.5) return -A.ppf(1 - u);
    let lo = -40, hi = 0; for (let i = 0; i < 24; i++) { const m = (lo + hi) / 2; if (A.phi(m) < u) lo = m; else hi = m; }
    let x = (lo + hi) / 2; for (let i = 0; i < 4; i++) x -= (A.phi(x) - u) * S2PI * Math.exp(x * x / 2);
    return x;
  };

  /* ---------------- Part A: a count, two neighbors, two mechanisms ---------------- */
  A.PEOPLE = [['Ana', 1], ['Ben', 0], ['Cho', 1], ['Dev', 1], ['Eli', 0], ['Fay', 0], ['Gus', 1], ['Hana', 0], ['Ivo', 1], ['Jun', 1]];
  A.counts = target => { const w = A.PEOPLE.reduce((s, p) => s + p[1], 0); return { with: w, without: w - A.PEOPLE[target][1], answer: A.PEOPLE[target][1] }; };
  A.DELTA1 = 1;                                                      // adding or removing one person moves a count by at most 1
  A.lapScale = eps => A.DELTA1 / eps;
  A.gaussDelta = (eps, r) => (r <= 0 ? 0 : A.phi(r / 2 - eps / r) - Math.exp(eps + A.logPhi(-r / 2 - eps / r)));
  A.gaussSigma = function (eps, delta) {                             // δ grows with r = 1/σ
    let lo = 1e-8, hi = 1; while (A.gaussDelta(eps, hi) < delta) hi *= 2;
    for (let i = 0; i < 80; i++) { const m = (lo + hi) / 2; if (A.gaussDelta(eps, m) < delta) lo = m; else hi = m; }
    return 1 / lo;
  };
  A.classicSigma = (eps, delta) => Math.sqrt(2 * Math.log(1.25 / delta)) / eps;
  A.gaussEps = function (r, delta) {
    if (A.gaussDelta(0, r) <= delta) return 0;
    let lo = 0, hi = 1; while (A.gaussDelta(hi, r) > delta) hi *= 2;
    for (let i = 0; i < 70; i++) { const m = (lo + hi) / 2; if (A.gaussDelta(m, r) > delta) lo = m; else hi = m; }
    return hi;
  };
  A.scaleOf = (mech, eps, delta) => (mech === 'lap' ? A.lapScale(eps) : A.gaussSigma(eps, delta));
  A.sdOf = (mech, scale) => (mech === 'lap' ? Math.SQRT2 * scale : scale);
  A.release = (mech, scale, c, u) => c + (mech === 'lap' ? L.laplace({ u: () => u }, scale) : scale * A.ppf(u));
  A.density = (mech, scale, x, c) => (mech === 'lap' ? Math.exp(-Math.abs(x - c) / scale) / (2 * scale) : Math.exp(-0.5 * ((x - c) / scale) ** 2) / (scale * S2PI));
  A.logRatio = (mech, scale, x, c1, c0) => (mech === 'lap' ? (Math.abs(x - c0) - Math.abs(x - c1)) / scale : ((x - c0) ** 2 - (x - c1) ** 2) / (2 * scale * scale));
  // K uniforms for the table with the person and K for the table without: the same ones drive both mechanisms
  A.uniforms = function (K, seed) { const r = M.rng(seed), w = [], o = []; const u = () => { let v = 0; while (v <= 1e-12 || v >= 1 - 1e-12) v = r(); return v; }; for (let i = 0; i < K; i++) { w.push(u()); o.push(u()); } return { with: w, without: o }; };
  A.running = function (xs) { let s = 0; return xs.map((x, i) => (s += x) / (i + 1)); };
  // the density at x of the average of k Laplace releases with scale b around c. The sum of k draws is the difference of two
  // Gamma(k) variables, which gives e^(−|s|) / Γ(k)² · Σ_j C(k−1, j) |s|^j Γ(2k−1−j) / 2^(2k−1−j)
  A.meanDensity = function (b, k, x, c) {
    const s = Math.abs(x - c) * k / b, ls = Math.log(s), lf = [0]; for (let i = 1; i < 2 * k; i++) lf.push(lf[i - 1] + Math.log(i));   // lf[i] = log i!
    const t = []; for (let j = 0; j < k; j++) if (s > 0 || !j) t.push(lf[k - 1] - lf[j] - lf[k - 1 - j] + (j ? j * ls : 0) + lf[2 * k - 2 - j] - (2 * k - 1 - j) * Math.LN2);
    return Math.exp(M.logsumexp(t) - s - 2 * lf[k - 1]) * k / b;
  };
  // the attacker who starts at 50:50 and multiplies the likelihood ratios of the releases seen so far
  A.posterior = llr => (llr > 0 ? 1 / (1 + Math.exp(-llr)) : Math.exp(llr) / (1 + Math.exp(llr)));

  /* ---------------- Part B: federated averaging (section 7.8's data) ---------------- */
  A.STEPS = L.STEPS;
  A.fedSetup = function (h) {
    const clients = L.fedData(h), test = L.fedTest(h), pooled = [].concat(...clients), cen = L.central(clients);
    return { h, clients, test, pooled, sizes: clients.map(c => c.length), ones: clients.map(c => c.filter(p => p.y).length), cen, cenAcc: L.accuracy(cen, test), cenLoss: L.logLoss(cen, pooled) };
  };
  A.fedRun = function (S, steps, weighted, rounds) {
    const lam = L.fedWeights(S.sizes, weighted), rec = (w, ws, from) => ({ w, ws, from, acc: L.accuracy(w, S.test), gap: L.logLoss(w, S.pooled) - S.cenLoss, drift: ws ? L.drift(ws, w, lam) : 0, alone: ws ? ws.map(v => L.accuracy(v, S.test)) : null, dist: Math.hypot(...w.map((v, j) => v - S.cen[j])) });
    const hist = [rec([0, 0, 0], null, null)];
    for (let r = 0; r < rounds; r++) { const from = hist[r].w, q = L.fedRound(from, S.clients, steps, weighted); hist.push(rec(q.w, q.ws, from)); }
    return { steps, weighted, lam, hist };
  };
  // one record's logistic gradient is (σ(z) − y)·(x₁, x₂, 1): the last entry undoes the factor and the record falls out
  A.invert = g => (Math.abs(g[2]) < 1e-14 ? null : { x: [g[0] / g[2], g[1] / g[2]], y: g[2] < 0 ? 1 : 0 });

  /* ---------------- Part C: DP-SGD and its accountant ---------------- */
  // log of A_α = Σ C(α, i) q^i (1 − q)^(α − i) exp((i² − i)/(2σ²)); the Rényi divergence is ρ_α = log A_α / (α − 1)
  A.rho = function (alpha, q, sigma) {
    if (q <= 0) return 0; if (sigma <= 0) return Infinity;
    if (q >= 1) return alpha / (2 * sigma * sigma);
    const lq = Math.log(q), l1 = Math.log1p(-q), t = []; let lc = 0;
    for (let i = 0; i <= alpha; i++) { t.push(lc + i * lq + (alpha - i) * l1 + (i * i - i) / (2 * sigma * sigma)); lc += Math.log(alpha - i) - Math.log(i + 1); }
    return Math.max(0, M.logsumexp(t)) / (alpha - 1);
  };
  A.ALPHAS = Array.from({ length: 63 }, (_, i) => i + 2).concat([72, 80, 96, 128, 192, 256, 512]);
  // accountant(q, σ, δ).at(T) → { eps, alpha }: the smallest T ρ_α + log(1/δ)/(α − 1) over the listed α
  A.accountant = function (q, sigma, delta) {
    const R = A.ALPHAS.map(a => A.rho(a, q, sigma)), ld = Math.log(1 / delta);
    return { q, sigma, delta, rho: R, at(T) {
      if (T <= 0) return { eps: 0, alpha: null, rho: 0 };
      let b = { eps: Infinity, alpha: null, rho: Infinity };
      A.ALPHAS.forEach((a, i) => { const e = T * R[i] + ld / (a - 1); if (e < b.eps) b = { eps: e, alpha: a, rho: R[i] }; });
      return b;
    } };
  };
  // the largest advantage (TPR − FPR) an (ε, δ) guarantee allows a fixed membership test
  A.advCap = (eps, delta) => (isFinite(eps) ? Math.min(1, (Math.expm1(eps) + 2 * delta) / (Math.exp(eps) + 1)) : 1);

  // members and non-members from the same distribution: x = (±sep·v + noise)/√d with unit-norm direction v, plus a constant 1
  A.dpData = function (o) {
    const r = M.rng(o.seed), d = o.d, sc = 1 / Math.sqrt(d);
    const draw = n => { const X = [], y = []; for (let i = 0; i < n; i++) { const t = r() < 0.5 ? 1 : 0, x = new Float64Array(d + 1); for (let j = 0; j < d; j++) x[j] = ((t ? 1 : -1) * o.sep / Math.sqrt(d) + r.normal()) * sc; x[d] = 1; X.push(x); y.push(t); } return { X, y }; };
    return { d, n: o.n, mem: draw(o.n), non: draw(o.m) };
  };
  // the lab's setting: 200 features for 100 people, so the plain model can fit every member
  A.SET = { d: 200, m: 1000, sep: 1.6, lr: 4, T: 150, n: 100, q: 0.2, sigma: 2, C: 0.5, delta: 1e-4 };
  A.makeC = (n, seed) => A.dpData({ n, d: A.SET.d, m: A.SET.m, sep: A.SET.sep, seed });
  A.pairC = (D, o) => { const b = Object.assign({ lr: A.SET.lr, T: A.SET.T }, o); return { A: A.dpRun(D, Object.assign({}, b, { priv: false })), B: A.dpRun(D, Object.assign({}, b, { priv: true })) }; };
  A.attack = (D, w) => { const E = A.evalAt(D, w); return { E, R: A.roc(E.mem.loss, E.non.loss) }; };
  const dot = (a, b) => { let s = 0; for (let j = 0; j < a.length; j++) s += a[j] * b[j]; return s; };
  const softplus = t => (t > 0 ? t + Math.log1p(Math.exp(-t)) : Math.log1p(Math.exp(t)));
  A.lossOf = (w, x, y) => { const z = dot(w, x); return softplus(z) - y * z; };
  A.gradOf = (w, x, y) => { const e = M.sigmoid(dot(w, x)) - y; return Array.from(x, v => e * v); };
  // SGD on Poisson batches; o.priv clips each gradient to C and adds N(0, σ²C²I) to the sum. Both divide by qn.
  A.dpRun = function (D, o) {
    const n = D.n, p = D.d + 1, rb = M.rng(o.seed * 7 + 1), rz = M.rng(o.seed * 7 + 2), W = [new Float64Array(p)], batches = [], noise = [];
    for (let t = 0; t < o.T; t++) {
      const idx = []; for (let i = 0; i < n; i++) if (rb() < o.q) idx.push(i);
      const w = W[t], s = new Float64Array(p); let zn = 0;
      for (const i of idx) {
        const x = D.mem.X[i], e = M.sigmoid(dot(w, x)) - D.mem.y[i], len = Math.abs(e) * Math.sqrt(dot(x, x)), k = o.priv ? Math.min(1, o.C / (len || 1)) : 1;
        for (let j = 0; j < p; j++) s[j] += k * e * x[j];
      }
      const z = new Float64Array(p);
      for (let j = 0; j < p; j++) { const g = rz.normal(); if (o.priv) { z[j] = o.sigma * o.C * g; zn += z[j] * z[j]; } }
      const nw = new Float64Array(p); for (let j = 0; j < p; j++) nw[j] = w[j] - o.lr * (s[j] + z[j]) / (o.q * n);
      W.push(nw); batches.push(idx); noise.push({ z, len: Math.sqrt(zn), sum: Math.sqrt(dot(s, s)) });
    }
    return { W, batches, noise, o };
  };
  // the per-example gradients of step t (0-based), their lengths and clip factors, and a length-true picture in the plane:
  // horizontal = the part along the batch's summed gradient, vertical = the length of everything else (sign from the first feature)
  A.gradsAt = function (D, run, t) {
    const w = run.W[t], C = run.o.C, G = run.batches[t].map(i => { const g = A.gradOf(w, D.mem.X[i], D.mem.y[i]); return { i, y: D.mem.y[i], g, len: Math.sqrt(dot(g, g)) }; });
    const s = new Array(D.d + 1).fill(0); G.forEach(q => q.g.forEach((v, j) => (s[j] += v)));
    const sl = Math.sqrt(dot(s, s)) || 1;
    G.forEach(q => { const a = dot(q.g, s) / sl, b = Math.sqrt(Math.max(0, q.len * q.len - a * a)); q.p = [a, q.g[0] >= 0 ? b : -b]; q.k = Math.min(1, C / (q.len || 1)); });
    return G;
  };
  A.evalAt = function (D, w) {
    const f = S => { const loss = S.X.map((x, i) => A.lossOf(w, x, S.y[i])); let ok = 0; S.X.forEach((x, i) => (ok += (dot(w, x) > 0 ? 1 : 0) === S.y[i] ? 1 : 0)); return { loss, acc: ok / S.y.length, mean: M.mean(loss) }; };
    return { mem: f(D.mem), non: f(D.non) };
  };
  // loss-threshold membership test: say "member" when loss ≤ τ. Tied losses enter together.
  A.roc = function (mem, non) {
    const all = mem.map(v => [v, 1]).concat(non.map(v => [v, 0])).sort((a, b) => a[0] - b[0]), P = mem.length, N = non.length;
    const pts = [{ fpr: 0, tpr: 0, tau: -Infinity }]; let tp = 0, fp = 0, auc = 0, best = pts[0];
    for (let i = 0; i < all.length;) {
      const v = all[i][0], t0 = tp, f0 = fp; while (i < all.length && all[i][0] === v) { if (all[i][1]) tp++; else fp++; i++; }
      auc += (fp - f0) * (tp + t0) / 2; const q = { fpr: fp / N, tpr: tp / P, tau: v }; pts.push(q); if (q.tpr - q.fpr > best.tpr - best.fpr) best = q;
    }
    return { pts, auc: auc / (P * N), adv: best.tpr - best.fpr, best };
  };
  /* ---------------- guess-first answers, all read from a finished run ---------------- */
  A.sureBucket = p => (p < 0.6 ? 'coin' : p < 0.9 ? 'lean' : p < 0.99 ? 'likely' : 'sure');
  A.closerBucket = (gapA, gapB) => (Math.abs(gapA - gapB) < 5e-4 ? 'same' : gapA < gapB ? 'A' : 'B');
  A.aloneBucket = (acc, alone) => (acc - alone < 0.02 ? 'same' : acc - alone <= 0.1 ? 'some' : 'lots');
  A.advBucket = (plain, priv, luck) => (priv <= luck + 0.03 ? 'gone' : priv < plain - 0.02 ? 'less' : 'same');
  A.epsBucket = ratio => (ratio < 1.5 ? 'little' : ratio <= 2.5 ? 'double' : 'more');
  // what the best threshold scores by luck alone: members and non-members with the same loss distribution
  A.chanceAdv = function (P, N, reps, seed) { const r = M.rng(seed), out = []; for (let k = 0; k < reps; k++) { const a = [], b = []; for (let i = 0; i < P; i++) a.push(r()); for (let i = 0; i < N; i++) b.push(r()); out.push(A.roc(a, b).adv); } return M.mean(out); };

  /* ---------------- scenarios: ready-made settings with a few versions; the keys are the lab's link parameters ---------------- */
  A.KOPEN = 100;                                                     // a finished Part A shows 100 releases, or fewer when a run is shorter (k)
  const DEF = A.DEF = { A: { p: 'A', e: 1, d: 5, who: 0, in: 1, k: 1000 }, C: { p: 'C', n: 100, q: 0.2, sg: 2, C: 0.5, dc: 4, mv: 'roc' } };
  A.SCENARIOS = [
    { key: 'eps', name: 'How much noise?', color: 'blue', part: 'A', notes: '7.8', mech: 'lap', free: ['k'], watch: 'One answer is published. A small ε means a lot of noise, and little to learn about Ana. Look at how far the two curves overlap.', base: { k: 1 }, variants: [
      { key: 'tiny', name: 'ε = 0.1', set: { e: 0.1 }, see: 'The noise is far larger than the count. Nobody learns anything, and the answer is useless.' },
      { key: 'half', name: 'ε = 0.5', set: { e: 0.5 }, see: 'A rough number. A 50:50 guess about Ana becomes 62% at most.' },
      { key: 'one', name: 'ε = 1', set: { e: 1 }, see: 'The answer is usable. The attacker can get to 73% at most.' },
      { key: 'big', name: 'ε = 5', set: { e: 5 }, see: 'Almost exact, and it can almost give Ana away.' }] },
    { key: 'many', name: 'Ask again and again', color: 'rose', part: 'A', notes: '7.8', mech: 'lap', watch: 'The same question, with fresh noise every time. The attacker averages the answers, and the budget adds up.', base: { e: 0.5 }, variants: [
      { key: 'k1', name: '1 answer', set: { k: 1 }, see: 'One noisy number. The budget spent is 0.5.' },
      { key: 'k10', name: '10 answers', set: { k: 10 }, see: 'The noise in the average is three times smaller. The budget is 5 already.' },
      { key: 'k100', name: '100 answers', set: { k: 100 }, see: 'The noise averages out, and in most runs Ana is found out. The budget is 50: no protection left.' }] },
    { key: 'split', name: 'Split one budget', color: 'gold', part: 'A', notes: '7.8', mech: 'lap', watch: 'A total budget of 1 for the same count: one good answer, or several poorer ones?', base: {}, variants: [
      { key: 's1', name: '1 answer, ε = 1', set: { e: 1, k: 1 }, see: 'The whole budget in one answer: the least noise.' },
      { key: 's2', name: '2 answers, ε = 0.5', set: { e: 0.5, k: 2 }, see: 'Even the average of both is noisier than the one good answer.' },
      { key: 's5', name: '5 answers, ε = 0.2', set: { e: 0.2, k: 5 }, see: 'Each answer costs little and says little.' },
      { key: 's10', name: '10 answers, ε = 0.1', set: { e: 0.1, k: 10 }, see: 'The average has three times the noise of one good answer, at the same price.' }] },
    { key: 'delta', name: 'How small is δ?', color: 'purple', part: 'A', notes: '7.8', mech: 'gauss', watch: 'Gaussian noise may break the bound, with a probability set by δ. A smaller δ needs more noise. Look at the plot “Gaussian”, on the right.', base: {}, variants: [
      { key: 'd2', name: 'δ = 0.01', set: { d: 2 }, see: 'Little noise, and the striped zones, where the bound fails, are easy to reach.' },
      { key: 'd5', name: 'δ = 10⁻⁵', set: { d: 5 }, see: 'Twice the noise. The striped zones move out to where few releases land.' },
      { key: 'd8', name: 'δ = 10⁻⁸', set: { d: 8 }, see: 'δ is a thousand times smaller again, for only a third more noise.' }] },
    { key: 'noise', name: 'The price of noise', color: 'orange', part: 'C', notes: '7.8', watch: 'Private training adds noise to every step. More noise means a smaller ε, and a model that is right less often.', base: {}, variants: [
      { key: 'n0', name: 'No noise', set: { sg: 0 }, see: 'As good as plain training, but ε is infinite: no promise at all.' },
      { key: 'n1', name: 'Noise σ = 1', set: { sg: 1 }, see: 'Some accuracy is gone, and ε is 19: a promise on paper only.' },
      { key: 'n2', name: 'Noise σ = 2', set: { sg: 2 }, see: 'ε falls to 6.8. New people are classified worse.' },
      { key: 'n4', name: 'Noise σ = 4', set: { sg: 4 }, see: 'ε is 3.0. With only 100 people, little is left of the model.' }] },
    { key: 'clip', name: 'Where to clip?', color: 'teal', part: 'C', notes: '7.8', watch: 'The noise grows with the clipping length C. Too short, and the gradients say nothing. Too long, and the noise drowns them. ε is the same in all four.', base: {}, variants: [
      { key: 'c1', name: 'C = 0.1', set: { C: 0.1 }, see: 'Most gradients are cut to the same tiny length. The model learns next to nothing.' },
      { key: 'c2', name: 'C = 0.2', set: { C: 0.2 }, see: 'Many are cut, but the noise is small as well. The best of the four.' },
      { key: 'c5', name: 'C = 0.5', set: { C: 0.5 }, see: 'Fewer cuts and more noise. A little worse.' },
      { key: 'c20', name: 'C = 2', set: { C: 2 }, see: 'Nothing is cut, and the noise is ten times that of C = 0.2.' }] },
    { key: 'attack', name: 'Who was in the data?', color: 'green', part: 'C', notes: '7.8', watch: 'An attacker sees how wrong the model is about a person, and guesses who was in the training data. Which protection stops this?', base: { mv: 'loss' }, variants: [
      { key: 'none', name: 'No protection', set: { sg: 0, C: 2 }, see: 'The loss of members is far lower than that of new people. The attacker’s edge is large.' },
      { key: 'cut', name: 'Clipping only', set: { sg: 0 }, see: 'Clipping alone changes nothing. The members still stand out.' },
      { key: 'some', name: 'Noise σ = 2', set: { sg: 2 }, see: 'The members stand out less, but the attacker still has an edge.' },
      { key: 'strong', name: 'Noise σ = 8', set: { sg: 8 }, see: 'The edge is close to luck. The price is a model that is little better than a coin.' }] },
    { key: 'people', name: 'More people', color: 'slate', part: 'C', notes: '7.8', watch: 'The noise is the same, whether 100 or 800 people train the model. Each step divides it by the size of the batch.', base: {}, variants: [
      { key: 'p1', name: '100 people', set: { n: 100 }, see: 'The noise is large next to what 20 people per step can say.' },
      { key: 'p2', name: '200 people', set: { n: 200 }, see: 'Same noise, same ε, twice the signal.' },
      { key: 'p4', name: '400 people', set: { n: 400 }, see: 'The private model is close to the plain one, and the attack is weaker.' },
      { key: 'p8', name: '800 people', set: { n: 800 }, see: 'Privacy costs almost nothing here. The attacker is left with little more than luck.' }] }
  ];
  A.scenario = key => A.SCENARIOS.find(s => s.key === key) || null;
  A.scenarioSet = (s, i) => Object.assign({}, DEF[s.part], s.base, s.variants[i].set);
  // the settings that tell the versions apart from other settings; the random numbers and the view (mv) are free
  A.scenarioKeys = s => Object.keys(DEF[s.part]).filter(k => k !== 'mv' && !(s.free || []).includes(k));
  // what the lab shows for version i after its run; o = { sa, sc }: the random numbers of Part A and of Part C
  A.scenarioResult = function (s, i, o) {
    const q = A.scenarioSet(s, i), seeds = Object.assign({ sa: 4, sc: 1 }, o);
    if (s.part === 'A') {
      const c = A.counts(q.who), delta = Math.pow(10, -q.d), scale = A.scaleOf(s.mech, q.e, delta), sd = A.sdOf(s.mech, scale), k = Math.min(A.KOPEN, q.k), U = A.uniforms(k, seeds.sa).with; let l = 0;
      U.forEach(u => (l += A.logRatio(s.mech, scale, A.release(s.mech, scale, c.with, u), c.with, c.without)));
      return { part: 'A', mech: s.mech, eps: q.e, k, scale, sd, left: sd / Math.sqrt(k), spent: k * q.e, sure: A.posterior(l), limit: A.posterior(k * q.e) };   // limit: the most a Laplace attacker can reach
    }
    const D = A.makeC(q.n, seeds.sc), P = A.pairC(D, { q: q.q, sigma: q.sg, C: q.C, seed: seeds.sc }), a = A.attack(D, P.A.W[A.SET.T]), b = A.attack(D, P.B.W[A.SET.T]);
    return { part: 'C', eps: A.accountant(q.q, q.sg, Math.pow(10, -q.dc)).at(A.SET.T).eps, acc: b.E.non.acc, edge: b.R.adv, plain: { acc: a.E.non.acc, edge: a.R.adv } };
  };
  return A;
});
