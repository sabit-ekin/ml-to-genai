/* Playgrounds · Evaluation and overfitting lab: the lab's math (pure, no DOM). In node: require this file (it loads
   ../widgets-ch04c.js, which exports C9). In the browser: window.PGA.evaluate, on top of window.C9.

   Part A, one threshold. A case is called positive when its score is at least the threshold t (section 4.4).
     makeA(seed)            made-up inspection data: two logistic regression models (A sees one measurement, B sees three),
                            really fitted by Newton's method on a balanced training set, scored on the same held-out cases
     curve(y, s)            one entry per distinct score, highest first: thresholds t, counts tp and fp of the cases with
                            score >= t; entry 0 is t = Infinity (no alarms)
     rates(c, t)            the counts at any threshold, TPR and FPR
     outcome(tpr, fpr, pi, cfn, cfp)   precision, recall, F1, expected cost and expected cell shares when a share pi of
                            the cases is positive and the score distribution of each class stays as it is
     auc(c), prPoints(c, pi), ap(c, pi)   trapezoid AUC (= Mann-Whitney, ties count 1/2); precision-recall points; average
                            precision, the step sum (no trapezoids)
     costs(c, pi, cfn, cfp) expected cost at every distinct threshold and the lowest one (ties: the fewest alarms)
     ruleT(cfn, cfp)        C_FP / (C_FP + C_FN); shiftT(...) the same rule for a score calibrated at another prevalence
     prepareA(labels, values)   your table → { y, s } or { error }
   Part B, polynomial degree on y = sin(2πx) + noise (C9: sample, polyFit, kfold):
     dataB, foldFit, cvSummary, oneSE; bvInit / bvAdd (one fresh training set at a time) / bvAt (grid averages and each x)
     picks(...)             the degree cross-validation picks for one shuffle of the folds after another
   Part C, C9.trainer on noisy moons: netData, netRun, netTest, surface. */
(function (root, factory) {
  const node = typeof module !== 'undefined' && module.exports;
  const A = node ? factory(require('../widgets-ch04c.js'), require('./pgmath.js')) : factory(root.C9, root.PGM);
  if (node) module.exports = A; else { root.PGA = root.PGA || {}; root.PGA.evaluate = A; }
})(typeof window !== 'undefined' ? window : globalThis, function (C9, M) {
  'use strict';
  const A = { C9 };
  const sig = z => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
  A.sig = sig;

  /* ---------------- Part A: two fitted models ---------------- */
  // Three made-up measurements of a part; class 1 = defective. Given the class, each is normal with standard deviation 1
  // and its mean is SHIFT[j] higher for a defective part. Model A sees measurement 1, model B all three.
  A.SHIFT = [1.2, 1, 1]; A.N_TRAIN = 400; A.N_POS = 200; A.N_NEG = 200;
  // logistic regression without a penalty, by Newton's method: X rows of features, returns [bias, weights…]
  A.fitLogit = function (X, y) {
    const p = X[0].length + 1, w = new Array(p).fill(0);
    for (let it = 0; it < 50; it++) {
      const g = new Array(p).fill(0), H = M.zeros(p, p);
      for (let i = 0; i < X.length; i++) {
        const r = [1].concat(X[i]), q = sig(M.dot(w, r));
        for (let a = 0; a < p; a++) { g[a] += (q - y[i]) * r[a]; for (let b = 0; b < p; b++) H[a][b] += q * (1 - q) * r[a] * r[b]; }
      }
      const d = M.solve(H, g); let m = 0;
      for (let a = 0; a < p; a++) { w[a] -= d[a]; m = Math.max(m, Math.abs(d[a])); }
      if (m < 1e-12) break;
    }
    return w;
  };
  A.makeA = function (seed) {
    const r = M.rng(4000 + (seed || 1));
    const draw = (n1, n0) => { const X = [], y = []; for (let i = 0; i < n1 + n0; i++) { const c = i < n1 ? 1 : 0; X.push(A.SHIFT.map(d => c * d + r.normal())); y.push(c); } return { X, y }; };
    const tr = draw(A.N_TRAIN / 2, A.N_TRAIN / 2), te = draw(A.N_POS, A.N_NEG);
    const wA = A.fitLogit(tr.X.map(v => [v[0]]), tr.y), wB = A.fitLogit(tr.X, tr.y);
    const sc = (w, v) => sig(w[0] + v.reduce((s, u, j) => s + w[j + 1] * u, 0));
    return { y: te.y, X: te.X, sA: te.X.map(v => sc(wA, [v[0]])), sB: te.X.map(v => sc(wB, v)), wA, wB, train: tr };
  };

  /* ---------------- Part A: thresholds, rates, curves ---------------- */
  A.curve = function (y, s) {
    const ord = s.map((_, i) => i).sort((a, b) => s[b] - s[a] || a - b), t = [Infinity], tp = [0], fp = [0];
    let P = 0, N = 0;
    ord.forEach(i => {
      if (s[i] !== t[t.length - 1]) { t.push(s[i]); tp.push(P); fp.push(N); }
      if (y[i]) P++; else N++;
      tp[tp.length - 1] = P; fp[fp.length - 1] = N;
    });
    return { t, tp, fp, P, N, n: s.length, lo: t[t.length - 1], hi: t[1] };
  };
  // the last entry with t[k] >= thr: every case scored at least thr is called positive
  A.indexAt = function (c, thr) { let lo = 0, hi = c.t.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (c.t[m] >= thr) lo = m; else hi = m - 1; } return lo; };
  A.rates = function (c, thr) { const k = A.indexAt(c, thr); return { k, tp: c.tp[k], fp: c.fp[k], fn: c.P - c.tp[k], tn: c.N - c.fp[k], tpr: c.tp[k] / c.P, fpr: c.fp[k] / c.N }; };
  // shares of all cases when a share pi is positive; precision is NaN when nothing is called positive
  A.outcome = function (tpr, fpr, pi, cfn, cfp) {
    const tp = pi * tpr, fn = pi * (1 - tpr), fp = (1 - pi) * fpr, tn = (1 - pi) * (1 - fpr), al = tp + fp;
    return { tp, fn, fp, tn, alarms: al, prec: al > 0 ? tp / al : NaN, rec: tpr, f1: 2 * tp + fp + fn > 0 ? 2 * tp / (2 * tp + fp + fn) : NaN, acc: tp + tn, cost: (cfn || 0) * fn + (cfp || 0) * fp };
  };
  A.auc = c => { let a = 0; for (let k = 1; k < c.t.length; k++) a += (c.fp[k] - c.fp[k - 1]) * (c.tp[k] + c.tp[k - 1]) / 2; return a / (c.P * c.N); };
  // k = 1 … (k = 0 raises no alarm: its precision is undefined)
  A.prPoints = (c, pi) => c.t.slice(1).map((t, j) => { const k = j + 1, o = A.outcome(c.tp[k] / c.P, c.fp[k] / c.N, pi); return { k, t, r: o.rec, p: o.prec }; });
  A.ap = (c, pi) => { let s = 0, last = 0; A.prPoints(c, pi).forEach(q => { s += (q.r - last) * q.p; last = q.r; }); return s; };
  A.costs = function (c, pi, cfn, cfp) {
    const v = c.t.map((_, k) => A.outcome(c.tp[k] / c.P, c.fp[k] / c.N, pi, cfn, cfp).cost);
    let k = 0; v.forEach((q, i) => { if (q < v[k] - 1e-12) k = i; });
    return { v, k, t: c.t[k], min: v[k], max: Math.max(...v) };
  };
  A.ruleT = (cfn, cfp) => cfp / (cfp + cfn);
  // a probability q that is calibrated where a share pi0 is positive, used where the share is pi: alarm when
  // odds(q) · odds(pi) / odds(pi0) >= C_FP / C_FN
  A.shiftT = function (cfn, cfp, pi, pi0) { const o = cfp / cfn * ((1 - pi) / pi) * (pi0 / (1 - pi0)); return o / (1 + o); };

  /* ---------------- Part A: your table ---------------- */
  A.prepareA = function (labels, values) {
    const rows = [];
    for (let i = 0; i < labels.length; i++) if (isFinite(labels[i]) && isFinite(values[i])) rows.push([+labels[i], +values[i]]);
    if (rows.length < 10) return { error: `The lab needs at least 10 rows with a number in both columns; this table has ${rows.length}.` };
    const lv = [...new Set(rows.map(r => r[0]))].sort((a, b) => a - b), notes = [];
    if (lv.length < 2) return { error: `The label column holds only the value ${lv[0]}: the lab needs cases of both classes.` };
    if (lv.length > 2) return { error: `The label column holds ${lv.length} different values (${lv.slice(0, 4).join(', ')}${lv.length > 4 ? ', …' : ''}). The label must be 0 or 1. Did you pick the score column as the label?` };
    if (!(lv[0] === 0 && lv[1] === 1)) notes.push(`The label takes the values ${lv[0]} and ${lv[1]}; ${lv[1]} counts as positive.`);
    const y = rows.map(r => (r[0] === lv[1] ? 1 : 0)), s = rows.map(r => r[1]), n1 = y.reduce((a, b) => a + b, 0), n0 = y.length - n1;
    const lo = Math.min(...s), hi = Math.max(...s);
    if (!(hi > lo)) return { error: `Every row has the same score (${lo}), so no threshold can tell the classes apart.` };
    if (Math.min(n1, n0) < 5) notes.push(`Only ${Math.min(n1, n0)} case${Math.min(n1, n0) === 1 ? '' : 's'} of one class: its rates move in big jumps.`);
    const prob = lo >= 0 && hi <= 1;
    if (!prob) notes.push('The score goes outside 0 to 1, so it is not a probability: the rule C_FP / (C_FP + C_FN) is not drawn.');
    const c = A.curve(y, s);
    if (A.auc(c) < 0.5) notes.push(`The area under the ROC curve is ${A.auc(c).toFixed(2)}, below 0.5: high scores go with the other class. Is the label coded the other way round?`);
    return { y, s, n: y.length, n1, n0, share: n1 / y.length, prob, notes };
  };
  // made-up tables for "Your data": a rare fault with a probability, and an alarm score in its own units with many ties
  A.csv = function (which) {
    const r = M.rng(which === 'score' ? 78 : 77), out = [which === 'score' ? 'leak,pressure_drop_kPa' : 'bearing_fault,predicted_prob'];
    for (let i = 0; i < 500; i++) {
      if (which === 'score') { const y = r() < 0.2 ? 1 : 0; out.push(y + ',' + Math.max(0, Math.round((y ? 9 : 5) + 2.6 * r.normal()))); }
      else { const y = r() < 0.08 ? 1 : 0, z = -2.44 + 2 * (y ? 2 : 0) - 2 + 2 * r.normal(); out.push(y + ',' + sig(z).toFixed(4)); }
    }
    return out.join('\n') + '\n';
  };

  /* ---------------- Part A: guess first ---------------- */
  // rounds: a detector's recall, its false alarm rate and the prevalence; every count out of 1,000 cases is whole
  A.ROUNDS = [[0.9, 0.1, 0.01], [0.9, 0.1, 0.5], [0.95, 0.05, 0.04], [0.8, 0.01, 0.1]];
  A.round = function (i) {
    const [tpr, fpr, pi] = A.ROUNDS[i % A.ROUNDS.length], P = Math.round(1000 * pi), N = 1000 - P, tp = Math.round(P * tpr), fp = Math.round(N * fpr);
    const prec = A.outcome(tpr, fpr, pi).prec;
    return { tpr, fpr, pi, P, N, tp, fn: P - tp, fp, tn: N - fp, prec, ans: prec < 0.2 ? 'low' : prec <= 0.8 ? 'mid' : 'high' };
  };

  /* ---------------- Part B: cross-validation ---------------- */
  A.MAXD = 10; A.DEGS = Array.from({ length: A.MAXD + 1 }, (_, d) => d); A.N_MIN = 24;
  // section 4.5's data: seed 2 is the set its playground opens with (n = 40, σ = 0.3)
  A.dataB = function (n, sigma, seed) { const r = C9.mulberry32(300 + seed), d = C9.sample(n, sigma, r, C9.gaussian(r)); return { n, sigma, x: d.x, y: d.y }; };
  A.foldsB = (n, k, seed) => C9.kfold(n, k, C9.mulberry32(700 + seed));
  A.KS = n => [2, 3, 4, 5, 8, 10, 20].filter(k => k < n).concat([n]);
  // every degree trained without fold f and scored on it: [{ c, score }]
  A.foldFit = (D, fold) => A.DEGS.map(d => C9.holdout(D.x, D.y, d, fold));
  // losses[f][d] → per degree the mean and the standard error over the folds scored so far
  A.cvSummary = function (losses) {
    return A.DEGS.map(d => { const v = losses.map(r => r[d]), sd = v.length > 1 ? C9.sdev(v) : NaN; return { deg: d, n: v.length, mean: C9.mean(v), sd, se: sd / Math.sqrt(v.length) }; });
  };
  // the one-standard-error rule: rows [{ deg, mean, se }] from simplest to most complex
  A.oneSE = function (rows) {
    let b = 0; rows.forEach((r, i) => { if (r.mean < rows[b].mean) b = i; });
    const se = rows[b].se, line = rows[b].mean + (isFinite(se) ? se : 0);
    const p = rows.findIndex(r => r.mean <= line);
    return { best: rows[b].deg, pick: rows[p].deg, line, se };
  };
  A.truthErrors = function (D) { const g = C9.grid(100); return A.DEGS.map(d => { const c = C9.polyFit(D.x, D.y, d); return { c, train: C9.mse(c, D.x, D.y), test: C9.testError(c, D.sigma, g) }; }); };
  A.cvAll = function (D, folds) { const rows = A.cvSummary(folds.map(f => A.foldFit(D, f).map(q => q.score))); return Object.assign({ rows }, A.oneSE(rows)); };
  A.picks = function (D, k, reps, seed) { const out = []; for (let r = 0; r < reps; r++) out.push(A.cvAll(D, A.foldsB(D.n, k, seed + r)).best); return out; };

  /* ---------------- Part B: bias and variance ---------------- */
  // the same random stream as C9.bvRun, so the grid averages after K sets equal bvRun({ sets: K }) for every degree
  A.G = 50; A.gridX = C9.grid(A.G);
  A.bvInit = function (n, sigma, seed) {
    const r = C9.mulberry32(seed || 7);
    return { n, sigma, K: 0, rnd: r, g: C9.gaussian(r), sets: [], fits: A.DEGS.map(() => []), preds: A.DEGS.map(() => []) };
  };
  A.bvAdd = function (S) {
    const d = C9.sample(S.n, S.sigma, S.rnd, S.g);
    S.sets.push(d); S.K++;
    A.DEGS.forEach(k => { const c = C9.polyFit(d.x, d.y, k); S.fits[k].push(c); S.preds[k].push(C9.predictGrid(c, A.gridX)); });
    return S;
  };
  A.bvStats = (S, deg) => C9.bvStats(S.preds[deg], A.gridX, S.sigma);
  /* at each grid x: avg, variance (divisor K − 1), raw = (avg − truth)² − variance / K (unbiased for bias²) and
     bias2 = max(0, raw). raw + variance is exactly the mean of (fit − truth)² over the K fits. */
  A.bvAt = function (S, deg) {
    const P = S.preds[deg], K = S.K, noise = S.sigma * S.sigma, out = [];
    for (let j = 0; j < A.G; j++) {
      let s = 0; for (let k = 0; k < K; k++) s += P[k][j];
      const avg = s / K, f = C9.truth(A.gridX[j]); let q = 0, e = 0;
      for (let k = 0; k < K; k++) { q += (P[k][j] - avg) ** 2; e += (P[k][j] - f) ** 2; }
      const variance = K > 1 ? q / (K - 1) : NaN, gap2 = (avg - f) ** 2, raw = K > 1 ? gap2 - variance / K : NaN, bias2 = K > 1 ? Math.max(0, raw) : NaN;
      out.push({ x: A.gridX[j], truth: f, avg, gap2, variance, raw, bias2, noise, total: bias2 + variance + noise, mse: e / K });
    }
    return out;
  };

  /* ---------------- Part C: a small network ---------------- */
  A.MAXIT = 1500; A.EVERY = 10; A.H = 24; A.LR = 0.03; A.BOX = { x0: -1.9, x1: 2.9, y0: -1.6, y1: 2.1 };
  A.WDS = [0, 0.01, 0.03, 0.1, 0.3];
  // section 8.1's data (60 training points, 300 validation points, noise 0.3, by data seed) and 2,000 test points
  A.netData = (seed, n, noise) => ({ train: C9.moons(n, noise, 10 + seed), val: C9.moons(300, noise, 500 + seed), test: C9.moons(2000, noise, 900 + seed) });
  A.netRun = (D, o) => { o = o || {}; return C9.trainer({ train: D.train, val: D.val, hidden: A.H, lr: A.LR, maxIt: A.MAXIT, every: A.EVERY, patience: Math.round((o.patience || 150) / A.EVERY), seed: 5, rate: o.rate || 0, wd: o.wd || 0, early: !!o.early }); };
  A.netTest = (net, D) => C9.mlpLoss(net, D.test.X, D.test.y, D.test.n);
  // P(class 1) on an nx × ny grid over BOX, top row first
  A.surface = function (net, nx, ny) {
    const b = A.BOX, P = new Float64Array(2 * nx * ny);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { P[2 * (j * nx + i)] = b.x0 + (i + 0.5) / nx * (b.x1 - b.x0); P[2 * (j * nx + i) + 1] = b.y1 - (j + 0.5) / ny * (b.y1 - b.y0); }
    return C9.mlpForward(net, P, nx * ny, null)[net.W.length];
  };
  A.prob = (net, x, y) => C9.mlpForward(net, Float64Array.from([x, y]), 1, null)[net.W.length][0];
  // guess first: how far the plain network's test accuracy moves between its lowest validation loss and the last step
  A.plainStory = function (seed) {
    const D = A.netData(seed, 60, 0.3), R = A.netRun(D).step(A.MAXIT), a = A.netTest(R.bestNet, D), b = A.netTest(R.net, D);
    return { bestIt: R.bestIt, best: R.best, last: R.va[R.va.length - 1], ratio: R.va[R.va.length - 1] / R.best, acc0: a.acc, acc1: b.acc, te0: a.loss, te1: b.loss };
  };
  A.accBucket = d => (d < -0.1 ? 'fell' : Math.abs(d) <= 0.05 ? 'same' : 'mid');
  return A;
});
