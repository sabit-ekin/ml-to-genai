/* Classifier studio: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node
   against scikit-learn. Each model: fit(X, y, K, params) → { proba(x) → [p_0..p_K-1], explain(x) → the numbers
   behind that prediction }. The page (classify.js) draws and explains from these same objects. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).classify = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const { dot, zeros, solve, inv, det, softmax, sigmoid, logsumexp, argmax, rng } = M;
  const oneHot = (y, K) => y.map(c => { const v = zeros(K); v[c] = 1; return v; });
  const counts = (y, K, w) => { const c = zeros(K); y.forEach((v, i) => (c[v] += w ? w[i] : 1)); return c; };

  /* ---------- logistic regression (polynomial features, L2, Newton's method) ---------- */
  // features up to degree d of (x1, x2), without the constant (the bias is separate)
  function polyFeatures(x, d) {
    const f = [];
    for (let t = 1; t <= d; t++) for (let a = t; a >= 0; a--) f.push(Math.pow(x[0], a) * Math.pow(x[1], t - a));
    return f;
  }
  function polyNames(d) {
    const n = [];
    for (let t = 1; t <= d; t++) for (let a = t; a >= 0; a--) { const b = t - a; n.push([a ? 'x_1' + (a > 1 ? '^' + a : '') : '', b ? 'x_2' + (b > 1 ? '^' + b : '') : ''].join('')); }
    return n;
  }
  // minimizes (1/n) Σ cross-entropy + (λ/2) ||w||² (no penalty on the biases). Binary: one weight vector and σ;
  // K > 2: one vector per class and softmax (like scikit-learn's multinomial logistic regression).
  // balance 'balanced': a point of class c counts n / (K n_c) times, so every class has the same total weight
  function fitLogistic(X, y, K, p) {
    const d = p.degree || 1, lam = Math.max(p.lambda == null ? 1e-3 : p.lambda, 1e-6), F = X.map(x => polyFeatures(x, d)), n = X.length, m = F[0].length;
    const nc = counts(y, K), sw = p.balance === 'balanced' ? y.map(c => n / (K * nc[c])) : null;
    const C = K === 2 ? 1 : K, D = m + 1, P = C * D;   // parameters: per output [w_1..w_m, b]
    let th = zeros(P);
    const phi = i => F[i].concat([1]);
    const scores = (t, f) => { const s = []; for (let c = 0; c < C; c++) s.push(dot(t.slice(c * D, c * D + D), f)); return s; };
    const loss = t => {
      let L = 0;
      for (let i = 0; i < n; i++) { const s = scores(t, phi(i)), u = sw ? sw[i] : 1; if (K === 2) { const z = s[0]; L += u * (y[i] ? Math.log1p(Math.exp(-Math.abs(z))) + Math.max(0, -z) : Math.log1p(Math.exp(-Math.abs(z))) + Math.max(0, z)); } else L += u * (logsumexp(s) - s[y[i]]); }
      let R = 0; for (let c = 0; c < C; c++) for (let j = 0; j < m; j++) R += t[c * D + j] ** 2;
      return L / n + 0.5 * lam * R;
    };
    // p.upTo (training step by step): stop after that many Newton steps; the full fit's path is the same
    let it = 0, Lcur = loss(th);
    const maxIt = p.upTo == null ? 60 : Math.min(60, p.upTo);
    for (; it < maxIt; it++) {
      const g = zeros(P), H = zeros(P, P);
      for (let i = 0; i < n; i++) {
        const f = phi(i), s = scores(th, f), pr = K === 2 ? [sigmoid(s[0])] : softmax(s), u = sw ? sw[i] : 1;
        for (let c = 0; c < C; c++) {
          const r = u * (pr[c] - (K === 2 ? y[i] : (y[i] === c ? 1 : 0)));
          for (let a = 0; a < D; a++) g[c * D + a] += r * f[a] / n;
          for (let c2 = 0; c2 < C; c2++) {
            const w = u * (K === 2 ? pr[0] * (1 - pr[0]) : pr[c] * ((c === c2 ? 1 : 0) - pr[c2]));
            if (w === 0) continue;
            for (let a = 0; a < D; a++) for (let b = 0; b < D; b++) H[c * D + a][c2 * D + b] += w * f[a] * f[b] / n;
          }
        }
      }
      for (let c = 0; c < C; c++) for (let j = 0; j < m; j++) { g[c * D + j] += lam * th[c * D + j]; H[c * D + j][c * D + j] += lam; }
      for (let k = 0; k < P; k++) H[k][k] += 1e-10;   // the softmax Hessian is singular along the shared bias direction
      if (Math.sqrt(dot(g, g)) < 1e-9) break;
      const step = solve(H, g);
      let a = 1, nt, Ln;
      for (let ls = 0; ls < 40; ls++) { nt = th.map((v, k) => v - a * step[k]); Ln = loss(nt); if (Ln <= Lcur - 1e-4 * a * dot(g, step)) break; a *= 0.5; }
      if (Lcur - Ln < 1e-14) { th = nt; Lcur = Ln; break; }
      th = nt; Lcur = Ln;
    }
    const W = [], b = [];
    for (let c = 0; c < C; c++) { W.push(th.slice(c * D, c * D + m)); b.push(th[c * D + m]); }
    const model = {
      kind: 'logreg', K, degree: d, lambda: lam, balance: sw ? 'balanced' : 'none', W, b, iters: it, loss: Lcur, names: polyNames(d),
      proba(x) { const f = polyFeatures(x, d), s = W.map((w, c) => dot(w, f) + b[c]); return K === 2 ? [1 - sigmoid(s[0]), sigmoid(s[0])] : softmax(s); },
      explain(x) { const f = polyFeatures(x, d), z = W.map((w, c) => dot(w, f) + b[c]); return { features: f, z, proba: model.proba(x), terms: W.map(w => w.map((v, j) => v * f[j])) }; }
    };
    return model;
  }

  /* ---------- k-nearest neighbors ---------- */
  // p.unit: 'mm' = x₁ is written in units ten times smaller (its numbers are ten times larger), 'std' = both features divided by
  // their standard deviation over the training points. unit = the factors on (x₁, x₂); the plane is drawn in the old units.
  function fitKNN(X, y, K, p) {
    const k = Math.min(p.k || 5, X.length), metric = p.metric || 'euclid', weights = p.weights || 'uniform', big = p.unit === 'mm' ? 10 : 1;
    const sd = j => { const m = X.reduce((s, x) => s + x[j], 0) / X.length; return Math.sqrt(X.reduce((s, x) => s + (x[j] - m) ** 2, 0) / X.length) || 1; };
    const unit = p.unit === 'std' ? [1 / sd(0), 1 / sd(1)] : [big, 1], [u0, u1] = unit;
    const dist = metric === 'manhattan' ? (a, b) => u0 * Math.abs(a[0] - b[0]) + u1 * Math.abs(a[1] - b[1]) : (a, b) => Math.hypot(u0 * (a[0] - b[0]), u1 * (a[1] - b[1]));
    const neighbors = x => X.map((xi, i) => ({ i, d: dist(x, xi) })).sort((a, b) => a.d - b.d || a.i - b.i).slice(0, k);
    const model = {
      kind: 'knn', K, k, metric, weights, unit, units: p.unit || 'same',
      neighbors,
      proba(x) { const nb = neighbors(x), v = zeros(K); let s = 0; for (const t of nb) { const w = weights === 'distance' ? (t.d === 0 ? 1e12 : 1 / t.d) : 1; v[y[t.i]] += w; s += w; } return v.map(q => q / s); },
      explain(x) { const nb = neighbors(x); return { neighbors: nb.map(t => ({ i: t.i, d: t.d, c: y[t.i], w: weights === 'distance' ? (t.d === 0 ? Infinity : 1 / t.d) : 1 })), proba: model.proba(x) }; }
    };
    return model;
  }

  /* ---------- Gaussian naive Bayes ---------- */
  function fitGNB(X, y, K) {
    const n = X.length, mu = zeros(K, 2), va = zeros(K, 2), nc = counts(y, K);
    X.forEach((x, i) => { mu[y[i]][0] += x[0]; mu[y[i]][1] += x[1]; });
    for (let c = 0; c < K; c++) { mu[c][0] /= nc[c]; mu[c][1] /= nc[c]; }
    X.forEach((x, i) => { const c = y[i]; va[c][0] += (x[0] - mu[c][0]) ** 2; va[c][1] += (x[1] - mu[c][1]) ** 2; });
    // scikit-learn's var_smoothing: add 1e-9 × the largest feature variance
    const allv = [0, 1].map(j => { const m = X.reduce((s, x) => s + x[j], 0) / n; return X.reduce((s, x) => s + (x[j] - m) ** 2, 0) / n; });
    const eps = 1e-9 * Math.max(...allv);
    for (let c = 0; c < K; c++) { va[c][0] = va[c][0] / nc[c] + eps; va[c][1] = va[c][1] / nc[c] + eps; }
    const prior = nc.map(v => v / n);
    const ll = (x, c, j) => -0.5 * Math.log(2 * Math.PI * va[c][j]) - (x[j] - mu[c][j]) ** 2 / (2 * va[c][j]);
    const model = {
      kind: 'gnb', K, mu, va, prior,
      joint: x => prior.map((p, c) => Math.log(p) + ll(x, c, 0) + ll(x, c, 1)),
      proba(x) { return softmax(model.joint(x)); },
      explain(x) { return { logPrior: prior.map(Math.log), ll: prior.map((_, c) => [ll(x, c, 0), ll(x, c, 1)]), joint: model.joint(x), proba: model.proba(x) }; }
    };
    return model;
  }

  /* ---------- linear and quadratic discriminant analysis ---------- */
  function classStats(X, y, K) {
    const nc = counts(y, K), mu = zeros(K, 2), S = Array.from({ length: K }, () => zeros(2, 2));
    X.forEach((x, i) => { mu[y[i]][0] += x[0]; mu[y[i]][1] += x[1]; });
    for (let c = 0; c < K; c++) { mu[c][0] /= nc[c]; mu[c][1] /= nc[c]; }
    X.forEach((x, i) => { const c = y[i], a = x[0] - mu[c][0], b = x[1] - mu[c][1]; S[c][0][0] += a * a; S[c][0][1] += a * b; S[c][1][1] += b * b; });
    S.forEach(s => (s[1][0] = s[0][1]));
    return { nc, mu, S };
  }
  // LDA: one covariance shared by all classes, Σ = 1/(n − K) Σ_c Σ_{i in c} (x_i − μ_c)(x_i − μ_c)ᵀ (the pooled estimate)
  function fitLDA(X, y, K) {
    const n = X.length, { nc, mu, S } = classStats(X, y, K), Sig = zeros(2, 2);
    S.forEach(s => { for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) Sig[a][b] += s[a][b] / (n - K); });
    const Si = inv(Sig), prior = nc.map(v => v / n);
    const wv = mu.map(m => [Si[0][0] * m[0] + Si[0][1] * m[1], Si[1][0] * m[0] + Si[1][1] * m[1]]);
    const w0 = mu.map((m, c) => -0.5 * dot(m, wv[c]) + Math.log(prior[c]));
    const model = {
      kind: 'lda', K, mu, Sigma: Sig, prior, w: wv, w0,
      delta: x => wv.map((w, c) => dot(w, x) + w0[c]),
      proba(x) { return softmax(model.delta(x)); },
      explain(x) { return { delta: model.delta(x), proba: model.proba(x) }; }
    };
    return model;
  }
  // QDA: a covariance per class (divisor n_c − 1), shrunk toward the identity: (1 − r) Σ_c + r I
  function fitQDA(X, y, K, p) {
    const n = X.length, r = p.reg == null ? 0.01 : p.reg, { nc, mu, S } = classStats(X, y, K);
    const Sig = S.map((s, c) => s.map((row, a) => row.map((v, b) => (1 - r) * v / Math.max(1, nc[c] - 1) + (a === b ? r : 0))));
    const Si = Sig.map(inv), ld = Sig.map(det), prior = nc.map(v => v / n);
    const parts = x => mu.map((m, c) => { const d0 = x[0] - m[0], d1 = x[1] - m[1], q = d0 * (Si[c][0][0] * d0 + Si[c][0][1] * d1) + d1 * (Si[c][1][0] * d0 + Si[c][1][1] * d1); return { logdet: Math.log(ld[c]), maha: q, logPrior: Math.log(prior[c]) }; });
    const model = {
      kind: 'qda', K, mu, Sigma: Sig, prior,
      delta: x => parts(x).map(t => -0.5 * t.logdet - 0.5 * t.maha + t.logPrior),
      proba(x) { return softmax(model.delta(x)); },
      explain(x) { return { parts: parts(x), delta: model.delta(x), proba: model.proba(x) }; }
    };
    return model;
  }

  /* ---------- decision trees (CART), with sample weights ---------- */
  const gini = (c, s) => { if (s <= 0) return 0; let g = 1; for (const v of c) g -= (v / s) ** 2; return g; };
  const entropy = (c, s) => { if (s <= 0) return 0; let h = 0; for (const v of c) if (v > 0) h -= (v / s) * Math.log2(v / s); return h; };
  // grows a classification tree on rows idx. o: { K, criterion, maxDepth, minLeaf, maxFeatures, rng, w }
  function growTree(X, y, idx, o) {
    const imp = o.criterion === 'entropy' ? entropy : gini, K = o.K, w = o.w;
    let nid = 0;
    const node = (ids, depth) => {
      const c = counts(ids.map(i => y[i]), K, w ? ids.map(i => w[i]) : null), s = c.reduce((a, b) => a + b, 0);
      const nd = { id: nid++, n: ids.length, wsum: s, counts: c, impurity: imp(c, s), depth };
      if (depth >= o.maxDepth || ids.length < 2 * (o.minLeaf || 1) || nd.impurity <= 1e-12) return nd;
      let feats = [0, 1];
      if (o.maxFeatures === 1 && o.rng) feats = [o.rng() < 0.5 ? 0 : 1];
      let best = null;
      for (const f of feats) {
        const srt = ids.slice().sort((a, b) => X[a][f] - X[b][f] || a - b), L = zeros(K), R = c.slice();
        let sl = 0;
        for (let t = 0; t < srt.length - 1; t++) {
          const i = srt[t], wi = w ? w[i] : 1;
          L[y[i]] += wi; R[y[i]] -= wi; sl += wi;
          const nl = t + 1, nr = srt.length - nl;
          if (X[srt[t + 1]][f] - X[i][f] < 1e-12 || nl < (o.minLeaf || 1) || nr < (o.minLeaf || 1)) continue;
          const sr = s - sl, after = (sl / s) * imp(L, sl) + (sr / s) * imp(R, sr), gain = nd.impurity - after;
          if (!best || gain > best.gain + 1e-12) best = { f, thr: (X[i][f] + X[srt[t + 1]][f]) / 2, gain, after };
        }
      }
      if (!best) return nd;
      nd.feature = best.f; nd.threshold = best.thr; nd.gain = best.gain; nd.after = best.after;
      nd.left = node(ids.filter(i => X[i][best.f] <= best.thr), depth + 1);
      nd.right = node(ids.filter(i => X[i][best.f] > best.thr), depth + 1);
      return nd;
    };
    const rootN = node(idx, 0);
    rootN.size = nid;
    return rootN;
  }
  const leafOf = (t, x) => { const path = [t]; while (t.left) { t = x[t.feature] <= t.threshold ? t.left : t.right; path.push(t); } return path; };
  const leafProba = t => { const s = t.wsum; return t.counts.map(v => v / s); };
  const treeDepth = t => (t.left ? 1 + Math.max(treeDepth(t.left), treeDepth(t.right)) : 0);
  const treeLeaves = t => (t.left ? treeLeaves(t.left) + treeLeaves(t.right) : 1);
  // the leaf rectangles of a tree inside a box, for drawing the regions
  function treeRects(t, box) {
    const out = [];
    const go = (nd, b) => { if (!nd.left) { out.push({ box: b, node: nd }); return; } const l = b.slice(), r = b.slice(); if (nd.feature === 0) { l[1] = Math.min(l[1], nd.threshold); r[0] = Math.max(r[0], nd.threshold); } else { l[3] = Math.min(l[3], nd.threshold); r[2] = Math.max(r[2], nd.threshold); } go(nd.left, l); go(nd.right, r); };
    go(t, box.slice());
    return out;
  }
  // the same tree with only its first k splits, counted level by level (breadth first), as if it were grown one split at a time
  function firstSplits(t, k) {
    const root = Object.assign({}, t), queue = [root];
    let used = 0;
    while (queue.length) {
      const nd = queue.shift();
      if (!nd.left) continue;
      if (used >= k) { delete nd.left; delete nd.right; delete nd.feature; delete nd.threshold; delete nd.gain; delete nd.after; continue; }
      used++;
      nd.left = Object.assign({}, nd.left); nd.right = Object.assign({}, nd.right);
      queue.push(nd.left, nd.right);
    }
    return root;
  }
  const treeSplits = t => (t.left ? 1 + treeSplits(t.left) + treeSplits(t.right) : 0);
  function fitTree(X, y, K, p) {
    let tree = growTree(X, y, X.map((_, i) => i), { K, criterion: p.criterion || 'gini', maxDepth: p.maxDepth == null ? 4 : p.maxDepth, minLeaf: p.minLeaf || 1 });
    if (p.upTo != null) tree = firstSplits(tree, p.upTo);   // training step by step: one split at a time
    const model = {
      kind: 'tree', K, tree, depth: treeDepth(tree), leaves: treeLeaves(tree), splits: treeSplits(tree),
      proba: x => leafProba(leafOf(tree, x).pop()),
      explain: x => { const path = leafOf(tree, x); return { path, proba: leafProba(path[path.length - 1]) }; },
      rects: box => treeRects(tree, box)
    };
    return model;
  }

  /* ---------- random forest: bootstrap samples, one random feature tried per split ---------- */
  function fitForest(X, y, K, p) {
    // p.upTo: only the first trees (each tree draws its sample from the same stream, so they match the full forest's)
    const r = rng(p.seed || 7), T = p.upTo == null ? p.trees || 25 : Math.min(p.trees || 25, Math.max(1, p.upTo)), n = X.length, trees = [];
    for (let t = 0; t < T; t++) {
      const idx = Array.from({ length: n }, () => r.int(n));
      trees.push({ tree: growTree(X, y, idx, { K, criterion: p.criterion || 'gini', maxDepth: p.maxDepth == null ? 6 : p.maxDepth, minLeaf: p.minLeaf || 1, maxFeatures: p.maxFeatures == null ? 1 : p.maxFeatures, rng: r }), boot: idx });
    }
    const model = {
      kind: 'forest', K, trees,
      perTree: x => trees.map(t => leafProba(leafOf(t.tree, x).pop())),
      proba(x) { const ps = model.perTree(x), v = zeros(K); ps.forEach(q => q.forEach((a, c) => (v[c] += a / ps.length))); return v; },
      explain(x) { const ps = model.perTree(x); return { perTree: ps, votes: counts(ps.map(argmax), K), proba: model.proba(x) }; }
    };
    return model;
  }

  /* ---------- AdaBoost (SAMME) on decision stumps ---------- */
  function fitAdaBoost(X, y, K, p) {
    const n = X.length, M = p.upTo == null ? p.rounds || 30 : Math.min(p.rounds || 30, Math.max(1, p.upTo)), lr = p.lr || 1, depth = p.depth || 1;
    let w = new Array(n).fill(1 / n);
    const stumps = [];
    for (let m = 0; m < M; m++) {
      const tree = growTree(X, y, X.map((_, i) => i), { K, criterion: 'gini', maxDepth: depth, minLeaf: 1, w });
      const pred = X.map(x => argmax(leafOf(tree, x).pop().counts));
      let err = 0; pred.forEach((c, i) => { if (c !== y[i]) err += w[i]; });
      const ws = w.reduce((a, b) => a + b, 0); err /= ws;
      if (err <= 0) { stumps.push({ tree, alpha: 1, err: 0, w: w.slice() }); break; }
      if (err >= 1 - 1 / K) { if (!stumps.length) stumps.push({ tree, alpha: 1, err, w: w.slice() }); break; }
      const alpha = lr * (Math.log((1 - err) / err) + Math.log(K - 1));
      stumps.push({ tree, alpha, err, w: w.slice() });
      w = w.map((v, i) => (pred[i] !== y[i] ? v * Math.exp(alpha) : v));
      const s = w.reduce((a, b) => a + b, 0); w = w.map(v => v / s);
    }
    const asum = stumps.reduce((s, t) => s + t.alpha, 0);
    // weighted votes v_c = Σ α_m [h_m(x) = c]. scikit-learn's SAMME score codes each vote as +α for the predicted class
    // and −α/(K − 1) for the others, divides by Σ α, and turns the scores into probabilities with softmax(score / (K − 1))
    const votes = x => { const v = zeros(K); stumps.forEach(st => (v[argmax(leafOf(st.tree, x).pop().counts)] += st.alpha)); return v; };
    const code = x => votes(x).map(vc => (vc - (asum - vc) / (K - 1)) / asum);
    const model = {
      kind: 'ada', K, stumps, weights: w,
      votes,
      code,
      proba(x) { return softmax(code(x).map(a => a / (K - 1))); },
      explain(x) { return { rounds: stumps.map(st => ({ c: argmax(leafOf(st.tree, x).pop().counts), alpha: st.alpha, err: st.err, tree: st.tree })), votes: votes(x), code: code(x), asum, proba: model.proba(x) }; }
    };
    return model;
  }

  /* ---------- gradient boosting with log loss (Friedman), regression trees with Newton leaf values ---------- */
  function regTree(X, r, hden, idx, maxDepth, K) {
    // splits by squared error on the residuals r; leaf value Σ r / Σ hden (one Newton step), × (K−1)/K for K > 2
    const node = (ids, depth) => {
      const n = ids.length; let sr = 0; for (const i of ids) sr += r[i];
      let sh = 0; for (const i of ids) sh += hden[i];
      const nd = { n, value: (K > 2 ? (K - 1) / K : 1) * (Math.abs(sh) < 1e-150 ? 0 : sr / sh), mean: sr / n, depth };
      if (depth >= maxDepth || n < 2) return nd;
      let best = null;
      for (const f of [0, 1]) {
        const srt = ids.slice().sort((a, b) => X[a][f] - X[b][f] || a - b);
        let sl = 0;
        for (let t = 0; t < n - 1; t++) {
          sl += r[srt[t]];
          if (X[srt[t + 1]][f] - X[srt[t]][f] < 1e-12) continue;
          const nl = t + 1, nr = n - nl, ml = sl / nl, mr = (sr - sl) / nr, imp = nl * nr / n * (ml - mr) ** 2;   // Friedman's improvement
          if (!best || imp > best.imp + 1e-12) best = { f, thr: (X[srt[t]][f] + X[srt[t + 1]][f]) / 2, imp };
        }
      }
      if (!best || best.imp <= 0) return nd;
      nd.feature = best.f; nd.threshold = best.thr; nd.gain = best.imp;
      nd.left = node(ids.filter(i => X[i][best.f] <= best.thr), depth + 1);
      nd.right = node(ids.filter(i => X[i][best.f] > best.thr), depth + 1);
      return nd;
    };
    return node(idx, 0);
  }
  function fitGBoost(X, y, K, p) {
    const n = X.length, Mx = p.upTo == null ? p.rounds || 40 : Math.min(p.rounds || 40, p.upTo), lr = p.lr == null ? 0.3 : p.lr, depth = p.depth || 2, nc = counts(y, K), idx = X.map((_, i) => i);
    const C = K === 2 ? 1 : K;
    const F0 = K === 2 ? [Math.log(nc[1] / nc[0])] : nc.map(v => Math.log(v / n));
    const F = X.map(() => F0.slice()), stages = [];
    for (let m = 0; m < Mx; m++) {
      const st = [];
      const P = F.map(f => (K === 2 ? [sigmoid(f[0])] : softmax(f)));
      for (let c = 0; c < C; c++) {
        const yc = y.map(v => (K === 2 ? v : (v === c ? 1 : 0)));
        const r = idx.map(i => yc[i] - P[i][c]), h = idx.map(i => K === 2 ? P[i][0] * (1 - P[i][0]) : Math.abs(r[i]) * (1 - Math.abs(r[i])));
        const t = regTree(X, r, h, idx, depth, K);
        st.push(t);
      }
      stages.push(st);
      for (let i = 0; i < n; i++) for (let c = 0; c < C; c++) F[i][c] += lr * leafOf(st[c], X[i]).pop().value;
    }
    const score = (x, upto) => { const f = F0.slice(); const M = upto == null ? stages.length : upto; for (let m = 0; m < M; m++) for (let c = 0; c < C; c++) f[c] += lr * leafOf(stages[m][c], x).pop().value; return f; };
    const toP = f => (K === 2 ? [1 - sigmoid(f[0]), sigmoid(f[0])] : softmax(f));
    const model = {
      kind: 'gboost', K, F0, lr, stages,
      score,
      proba: x => toP(score(x)),
      explain(x) { const steps = stages.map(st => st.map(t => leafOf(t, x).pop().value)); return { F0, lr, steps, F: score(x), proba: toP(score(x)) }; }
    };
    return model;
  }

  /* ---------- support vector machine: SMO with second-order working-set selection (as in LIBSVM) ---------- */
  function kernelFn(p) {
    const g = p.gamma == null ? 1 : p.gamma, deg = p.degree || 3, c0 = p.coef0 == null ? 1 : p.coef0;
    if (p.kernel === 'rbf') return (a, b) => Math.exp(-g * ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2));
    if (p.kernel === 'poly') return (a, b) => Math.pow(g * (a[0] * b[0] + a[1] * b[1]) + c0, deg);
    return (a, b) => a[0] * b[0] + a[1] * b[1];
  }
  // binary SVM, labels s in {−1, +1}; returns α, b and the solver trace. f(x) = Σ α_i s_i K(x_i, x) + b
  function smo(X, s, C, kern, tol, maxIter) {
    const n = X.length, TAU = 1e-12, Kc = X.map(a => X.map(b => kern(a, b)));
    const alpha = zeros(n), G = new Array(n).fill(-1);   // G = Q α − e, Q_ij = s_i s_j K_ij
    const up = t => (s[t] === 1 ? alpha[t] < C : alpha[t] > 0), low = t => (s[t] === 1 ? alpha[t] > 0 : alpha[t] < C);
    let it = 0, gap = Infinity;
    for (; it < (maxIter == null ? 100000 : maxIter); it++) {
      let Gmax = -Infinity, i = -1;
      for (let t = 0; t < n; t++) { const v = -s[t] * G[t]; if (up(t) && v >= Gmax) { Gmax = v; i = t; } }
      let Gmax2 = -Infinity, j = -1, objMin = Infinity;
      for (let t = 0; t < n; t++) {
        if (!low(t)) continue;
        const v = -s[t] * G[t]; if (-v >= Gmax2) Gmax2 = -v;
        if (i < 0) continue;
        const b = Gmax - v;
        if (b > 0) { let a = Kc[i][i] + Kc[t][t] - 2 * Kc[i][t]; if (a <= 0) a = TAU; const o = -(b * b) / a; if (o <= objMin) { objMin = o; j = t; } }
      }
      gap = Gmax + Gmax2;
      if (gap < tol || j < 0) break;
      const Qii = Kc[i][i], Qjj = Kc[j][j], Qij = s[i] * s[j] * Kc[i][j], ai = alpha[i], aj = alpha[j];
      if (s[i] !== s[j]) {
        let q = Qii + Qjj + 2 * Qij; if (q <= 0) q = TAU;
        const delta = (-G[i] - G[j]) / q, diff = ai - aj;
        alpha[i] += delta; alpha[j] += delta;
        if (diff > 0) { if (alpha[j] < 0) { alpha[j] = 0; alpha[i] = diff; } } else if (alpha[i] < 0) { alpha[i] = 0; alpha[j] = -diff; }
        if (diff > 0) { if (alpha[i] > C) { alpha[i] = C; alpha[j] = C - diff; } } else if (alpha[j] > C) { alpha[j] = C; alpha[i] = C + diff; }
      } else {
        let q = Qii + Qjj - 2 * Qij; if (q <= 0) q = TAU;
        const delta = (G[i] - G[j]) / q, sum = ai + aj;
        alpha[i] -= delta; alpha[j] += delta;
        if (sum > C) { if (alpha[i] > C) { alpha[i] = C; alpha[j] = sum - C; } } else if (alpha[j] < 0) { alpha[j] = 0; alpha[i] = sum; }
        if (sum > C) { if (alpha[j] > C) { alpha[j] = C; alpha[i] = sum - C; } } else if (alpha[i] < 0) { alpha[i] = 0; alpha[j] = sum; }
      }
      const di = alpha[i] - ai, dj = alpha[j] - aj;
      for (let t = 0; t < n; t++) G[t] += s[i] * s[t] * Kc[i][t] * di + s[j] * s[t] * Kc[j][t] * dj;
    }
    // ρ: the average of s_i G_i over free vectors (else the middle of the feasible interval); b = −ρ
    let nf = 0, sf = 0, ub = Infinity, lb = -Infinity;
    for (let t = 0; t < n; t++) {
      const yG = s[t] * G[t];
      if (alpha[t] > 1e-12 && alpha[t] < C - 1e-12) { nf++; sf += yG; }
      else if (alpha[t] <= 1e-12) { if (s[t] === -1) ub = Math.min(ub, yG); else lb = Math.max(lb, yG); }
      else { if (s[t] === 1) ub = Math.min(ub, yG); else lb = Math.max(lb, yG); }
    }
    const rho = nf > 0 ? sf / nf : (ub + lb) / 2;
    let dualObj = 0; for (let a = 0; a < n; a++) { if (!alpha[a]) continue; dualObj -= alpha[a]; for (let b = 0; b < n; b++) if (alpha[b]) dualObj += 0.5 * alpha[a] * alpha[b] * s[a] * s[b] * Kc[a][b]; }
    return { alpha, b: -rho, iters: it, gap, dual: dualObj, converged: gap < tol };
  }
  function fitSVM(X, y, K, p) {
    const C = p.C == null ? 1 : p.C, kern = kernelFn(p), tol = p.tol || 1e-4, pairs = [];
    for (let a = 0; a < K; a++) for (let b = a + 1; b < K; b++) {
      const ids = X.map((_, i) => i).filter(i => y[i] === a || y[i] === b);
      // p.upTo: stop each one-vs-one solver after that many SMO iterations (training step by step)
      const Xs = ids.map(i => X[i]), s = ids.map(i => (y[i] === b ? 1 : -1)), r = smo(Xs, s, C, kern, tol, p.upTo);
      const sv = []; r.alpha.forEach((al, t) => { if (al > 1e-9) sv.push({ i: ids[t], coef: al * s[t], alpha: al, bound: al >= C - 1e-9 }); });
      pairs.push({ a, b, sv, bias: r.b, iters: r.iters, gap: r.gap, converged: r.converged, dual: r.dual });
    }
    const f = (pr, x) => { let v = pr.bias; for (const t of pr.sv) v += t.coef * kern(X[t.i], x); return v; };
    const model = {
      kind: 'svm', K, C, pairs, kern,
      decision: x => pairs.map(pr => f(pr, x)),
      // binary: f > 0 means class 1. K > 2: one-vs-one votes (ties go to the lower class, as in LIBSVM)
      predict(x) { if (K === 2) return f(pairs[0], x) > 0 ? 1 : 0; const v = zeros(K); pairs.forEach(pr => (v[f(pr, x) > 0 ? pr.b : pr.a] += 1)); return argmax(v); },
      // a soft score for shading the picture (not a calibrated probability): σ(2f) for two classes, soft votes for more
      proba(x) {
        if (K === 2) { const q = sigmoid(2 * f(pairs[0], x)); return [1 - q, q]; }
        const v = zeros(K); pairs.forEach(pr => { const q = sigmoid(2 * f(pr, x)); v[pr.b] += q; v[pr.a] += 1 - q; }); return v.map(a => a / pairs.length);   // one vote per pair of classes, so the shares add up to 1
      },
      explain(x) { return { pairs: pairs.map(pr => ({ a: pr.a, b: pr.b, bias: pr.bias, f: f(pr, x), terms: pr.sv.map(t => ({ i: t.i, coef: t.coef, k: kern(X[t.i], x), contrib: t.coef * kern(X[t.i], x), bound: t.bound })).sort((u, v) => Math.abs(v.contrib) - Math.abs(u.contrib)) })), pred: model.predict(x) }; }
    };
    return model;
  }

  const MODELS = {
    logreg: { name: 'Logistic regression', fit: fitLogistic },
    knn: { name: 'k-nearest neighbors', fit: fitKNN },
    gnb: { name: 'Gaussian naive Bayes', fit: fitGNB },
    lda: { name: 'Linear discriminant analysis', fit: fitLDA },
    qda: { name: 'Quadratic discriminant analysis', fit: fitQDA },
    tree: { name: 'Decision tree', fit: fitTree },
    forest: { name: 'Random forest', fit: fitForest },
    ada: { name: 'AdaBoost', fit: fitAdaBoost },
    gboost: { name: 'Gradient boosting', fit: fitGBoost },
    svm: { name: 'Support vector machine', fit: fitSVM }
  };
  const predict = (m, x) => (m.predict ? m.predict(x) : argmax(m.proba(x)));
  const accuracy = (m, X, y) => (X.length ? X.reduce((s, x, i) => s + (predict(m, x) === y[i] ? 1 : 0), 0) / X.length : NaN);
  const logLoss = (m, X, y) => (X.length ? -X.reduce((s, x, i) => s + Math.log(Math.max(1e-15, m.proba(x)[y[i]])), 0) / X.length : NaN);

  // training step by step: how many steps a full fit took, and what one step is. Fitting with { upTo: k } stops after k
  // of them. k-NN, naive Bayes, LDA and QDA have no steps: they are fitted in one pass (null).
  const STEP = { logreg: 'Newton step', tree: 'Split', forest: 'Tree', ada: 'Round', gboost: 'Round', svm: 'SMO iteration' };
  function trainSteps(m) {
    if (!m || !STEP[m.kind]) return null;
    const total = m.kind === 'logreg' ? m.iters : m.kind === 'tree' ? m.splits : m.kind === 'forest' ? m.trees.length
      : m.kind === 'ada' ? m.stumps.length : m.kind === 'gboost' ? m.stages.length : Math.max(...m.pairs.map(q => q.iters));
    return { total, unit: STEP[m.kind], first: m.kind === 'forest' || m.kind === 'ada' ? 1 : 0 };
  }

  /* ---------- the lab's settings as link parameters: the page, the tutorial and the tests build the same runs ---------- */
  // the default settings of each method (the page writes them as a_<name>)
  const HPDEF = {
    logreg: { degree: 1, lambda: 0.001, balance: 'none' }, knn: { k: 7, weights: 'uniform', metric: 'euclid', unit: 'same' }, gnb: {}, lda: {}, qda: { reg: 0.01 },
    tree: { maxDepth: 4, minLeaf: 1, criterion: 'gini' }, forest: { trees: 25, maxDepth: 6, maxFeatures: '1' }, ada: { rounds: 30, lr: 1, depth: 1 },
    gboost: { rounds: 40, lr: 0.3, depth: 2 }, svm: { kernel: 'rbf', C: 1, gamma: 4, degree: 3 }
  };
  // points of a made-up shape. share = percent of class B (two classes only; 50 = both classes alike): the same shape, with
  // more points of A and only the first few of B, n points in all
  function makeData(o) {
    const n = +o.n, share = o.share == null || o.share === '' ? 50 : +o.share;
    const D = M.data2d(o.d, { n: share < 50 ? 2 * (n - Math.round(n * share / 100)) : n, noise: +o.noise, seed: +o.seed });
    if (share >= 50 || D.k > 2) return share < 50 ? M.data2d(o.d, { n, noise: +o.noise, seed: +o.seed }) : D;
    let left = Math.round(n * share / 100);
    const keep = D.y.map(c => c === 0 || left-- > 0);
    return { X: D.X.filter((_, i) => keep[i]), y: D.y.filter((_, i) => keep[i]), k: D.k };
  }
  // the held-out points: each point is a test point with a chance of 30%
  const splitTest = (n, seed, hold) => { const r = rng(seed * 31 + 7); return Array.from({ length: n }, () => !!hold && r() < 0.3); };
  const fitParams = (m, p) => { const q = Object.assign({}, p); if (m === 'forest' && q.maxFeatures != null) q.maxFeatures = +q.maxFeatures; return q; };
  function fromLink(o) {
    const D = makeData(o), test = splitTest(D.X.length, +o.seed, !!+o.hold), all = D.X.map((_, i) => i), tr = all.filter(i => !test[i]), te = all.filter(i => test[i]), hp = {};
    Object.keys(HPDEF[o.m]).forEach(k => { const d = HPDEF[o.m][k], v = o['a_' + k]; hp[k] = v == null ? d : typeof d === 'number' ? +v : v; });
    const at = ids => [ids.map(i => D.X[i]), ids.map(i => D.y[i])], [Xt, Yt] = at(tr), m = MODELS[o.m].fit(Xt, Yt, D.k, fitParams(o.m, hp));
    return { D, test, tr, te, hp, m, scores: scoresOf(m, Xt, Yt, ...at(te)) };
  }
  // accuracy on both parts, and the share of the class-B points of the test part that are found (the recall of B)
  function scoresOf(m, Xt, Yt, Xv, Yv) {
    const b = Xv.filter((_, i) => Yv[i] === 1), a = Xv.filter((_, i) => Yv[i] === 0), found = (P, c) => P.filter(x => predict(m, x) === c).length;
    return { train: accuracy(m, Xt, Yt), test: accuracy(m, Xv, Yv), lossT: logLoss(m, Xt, Yt), loss: logLoss(m, Xv, Yv), nB: b.length, foundB: found(b, 1), nA: a.length, foundA: found(a, 0) };
  }

  /* ---------- scenarios: ready-made cases for the bar above the lab, the tutorial and the tests ---------- */
  const SCN_DEF = { d: 'moons', n: 120, noise: 0.5, seed: 1, share: '', hold: 1 };
  // by: what the small line under a version shows: 'acc' (default, right on new points), 'loss', or 'rare' (class B found).
  // sweep: [setting of the method in set.m, its values, name, log scale]: the curve beside the versions
  const SCENARIOS = [
    { key: 'line', name: 'Straight line', color: 'blue', notes: '4.3', set: { d: 'circles', noise: 0.3, m: 'logreg' }, sweep: ['degree', [1, 2, 3, 4, 5, 6], 'polynomial degree'],
      watch: 'One class surrounds the other. Logistic regression draws a straight line, and no straight line can close a ring.',
      variants: [{ key: 'one', name: 'Fails: degree 1', set: {}, see: 'The line cuts through both classes. On new points it is not much better than tossing a coin.' },
        { key: 'two', name: 'Fix: degree 2', set: { a_degree: 2 }, see: 'With x₁², x₁x₂ and x₂² as extra measurements, the same method can draw a closed curve.' },
        { key: 'knn', name: 'Fix: k-NN', set: { m: 'knn' }, see: 'Another way out: k-nearest neighbors has no fixed shape, so it follows the ring by itself.' }] },
    { key: 'k', name: 'Choosing k', color: 'teal', notes: '4.7', set: { m: 'knn' }, sweep: ['k', [1, 3, 5, 7, 9, 11, 15, 19, 23, 27, 31, 35, 41], 'neighbors k'],
      watch: 'k-nearest neighbors (k-NN) lets the k closest training points vote. The curve shows what k does to the training points and to new points.',
      variants: [{ key: 'one', name: 'Too small: k = 1', set: { a_k: 1 }, see: 'Every training point decides alone, so noisy points make islands. Training is perfect, new points are not.' },
        { key: 'good', name: 'Good: k = 7', set: { a_k: 7 }, see: 'Seven votes cancel most of the noise, and the boundary still follows the moons.' },
        { key: 'big', name: 'Too large: k = 41', set: { a_k: 41 }, see: 'Almost half of the training points vote everywhere, so the tips of the moons are outvoted.' }] },
    { key: 'unit', name: 'Units', color: 'gold', notes: '4.7', set: { d: 'circles', noise: 0.3, m: 'knn' },
      watch: 'k-NN compares distances. Here the numbers of x₁ are ten times larger, as after a change from centimeters to millimeters. Click a place on the plane to see its neighbors.',
      variants: [{ key: 'mm', name: 'Breaks: x₁ × 10', set: { a_unit: 'mm' }, see: 'x₁ decides almost alone: the neighbors lie in a narrow upright strip, and the ring breaks up.' },
        { key: 'std', name: 'Fix: standardize', set: { a_unit: 'std' }, see: 'Each measurement is divided by its own standard deviation, so both count alike, whatever the units.' },
        { key: 'tree', name: 'No problem: a tree', set: { m: 'tree' }, see: 'A tree cuts one measurement at a time and only asks “larger or smaller?”, so units do not matter to it.' }] },
    { key: 'tree', name: 'Deep tree', color: 'orange', notes: '4.8', set: { d: 'overlap', noise: 0.3, seed: 3, m: 'tree' }, sweep: ['maxDepth', [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 'maximum depth'],
      watch: 'The two classes overlap, so nobody can be right everywhere. Compare the training accuracy with the accuracy on new points.',
      variants: [{ key: 'deep', name: 'Overfits: depth 12', set: { a_maxDepth: 12 }, see: 'The tree cuts until every box is pure. It learns single noisy points by heart.' },
        { key: 'cut', name: 'Fix: depth 3', set: { a_maxDepth: 3 }, see: 'Three questions at most: it is worse on the training points and usually better on new ones.' },
        { key: 'forest', name: 'Fix: 100 trees', set: { m: 'forest', a_trees: 100, a_maxDepth: 12 }, see: 'A random forest averages 100 deep trees. Their mistakes differ, so they partly cancel.' }] },
    { key: 'rounds', name: 'Boosting rounds', color: 'green', notes: '4.9', by: 'loss', set: { d: 'overlap', noise: 0.3, m: 'gboost' }, sweep: ['rounds', [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150], 'boosting rounds', true],
      watch: 'Every round adds one small tree that repairs mistakes. The log loss counts how sure the model was: a confident mistake costs a lot, and lower is better.',
      variants: [{ key: 'few', name: 'Too few: 1', set: { a_rounds: 1 }, see: 'One small tree with a small say. The colors are pale: the model is unsure everywhere.' },
        { key: 'good', name: 'Good: 10', set: { a_rounds: 10 }, see: 'Close to the lowest log loss on new points. Stopping here is called early stopping.' },
        { key: 'many', name: 'Too many: 150', set: { a_rounds: 150 }, see: 'The trees now repair noise. The model is very sure, also where it is wrong.' }] },
    { key: 'clouds', name: 'Class clouds', color: 'purple', notes: '4.11', set: { d: 'xor', noise: 0.3, seed: 18, m: 'gnb' },
      watch: 'Three methods draw one bell-shaped cloud per class. Here each class sits in two opposite corners, so its cloud has to be long and tilted.',
      variants: [{ key: 'gnb', name: 'Fails: naive Bayes', set: {}, see: 'Its clouds cannot tilt. Both classes get almost the same round cloud in the middle.' },
        { key: 'lda', name: 'Fails: LDA', set: { m: 'lda' }, see: 'Linear discriminant analysis gives both classes one common shape, so its boundary is a straight line.' },
        { key: 'qda', name: 'Fix: QDA', set: { m: 'qda' }, see: 'Quadratic discriminant analysis gives each class its own tilt, and the clouds cross.' }] },
    { key: 'C', name: 'SVM penalty C', color: 'rose', notes: '4.10', set: { m: 'svm' }, sweep: ['C', [0.01, 0.032, 0.1, 0.32, 1, 3.2, 10, 32, 100, 320, 1000], 'penalty C', true],
      watch: 'A support vector machine (SVM) wants a wide street between the classes. C is the price of every point in the street or on the wrong side.',
      variants: [{ key: 'low', name: 'Too small: 0.01', set: { a_C: 0.01 }, see: 'Mistakes cost next to nothing, so the machine hardly tries. Almost every point is a support vector.' },
        { key: 'good', name: 'Good: 1', set: { a_C: 1 }, see: 'A wide street that ignores a few noisy points.' },
        { key: 'high', name: 'Too large: 1000', set: { a_C: 1000 }, see: 'Every mistake is very expensive, so the boundary bends around single points.' }] },
    { key: 'gamma', name: 'SVM kernel width', color: 'slate', notes: '4.10', set: { m: 'svm' }, sweep: ['gamma', [0.1, 0.2, 0.4, 0.71, 1.3, 2.2, 4, 7.1, 13, 22, 40, 71, 100], 'kernel γ', true],
      watch: 'γ says how fast the influence of a training point fades with distance. A large γ means a short reach.',
      variants: [{ key: 'low', name: 'Too small: 0.1', set: { a_gamma: 0.1 }, see: 'Every point reaches across the whole plane, so the boundary is almost a straight line.' },
        { key: 'good', name: 'Good: 4', set: { a_gamma: 4 }, see: 'The reach fits the size of the moons.' },
        { key: 'high', name: 'Too large: 100', set: { a_gamma: 100 }, see: 'Each point only colors its own surroundings. The rest of the plane is a pale guess.' }] },
    { key: 'rare', name: 'A rare class', color: 'green', notes: '4.14', by: 'rare', set: { d: 'overlap', n: 300, noise: 0.3, seed: 20, share: 10, m: 'logreg' },
      watch: 'Only one point in ten is of class B. A model that nearly always says A has a high accuracy, and misses most of what you are looking for.',
      variants: [{ key: 'plain', name: 'Misses class B', set: {}, see: 'All points weigh the same, so the many points of A push the line far into class B.' },
        { key: 'bal', name: 'Fix: class weights', set: { a_balance: 'balanced' }, see: 'Each point of B now weighs roughly ten times as much. Far more of B is found, at the price of false alarms in A.' }] }
  ];
  const scenario = key => SCENARIOS.find(s => s.key === key) || null;
  // the full settings of version i, as link parameters: the data, the method and all settings of that method
  function scenarioSet(s, i) {
    const o = Object.assign({}, SCN_DEF, s.set, s.variants[i].set), out = {};
    Object.keys(o).forEach(k => { if (!k.startsWith('a_') && o[k] !== '') out[k] = o[k]; });
    Object.entries(HPDEF[o.m]).forEach(([k, d]) => { out['a_' + k] = o['a_' + k] == null ? d : o['a_' + k]; });
    return out;
  }
  const hpOf = o => Object.fromEntries(Object.keys(HPDEF[o.m]).map(k => [k, o['a_' + k]]));
  // 1,000 new points of the same made-up shape: a far steadier score than some 36 held-out points (only made-up data allow this)
  const fresh = o => makeData(Object.assign({}, o, { n: 1000, seed: +o.seed + 5000 }));
  // the method of a scenario with one setting changed, scored on the training points and on new points
  const sweepAt = (s, x, Xt, Yt, K, N) => { const o = scenarioSet(s, 0), m = MODELS[s.set.m].fit(Xt, Yt, K, fitParams(s.set.m, Object.assign(hpOf(Object.assign(o, { m: s.set.m })), { [s.sweep[0]]: x }))); return Object.assign({ x }, scoresOf(m, Xt, Yt, N.X, N.y)); };

  return { SCN_DEF, SCENARIOS, scenario, scenarioSet, hpOf, fresh, sweepAt, HPDEF, makeData, splitTest, fitParams, fromLink, scoresOf, MODELS, predict, accuracy, logLoss, trainSteps, firstSplits, polyFeatures, polyNames, growTree, leafOf, treeRects, smo, kernelFn, gini, entropy, oneHot };
});
