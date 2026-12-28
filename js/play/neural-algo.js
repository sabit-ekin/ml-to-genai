/* Neural network lab: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node
   against NumPy (forward pass, gradients by finite differences, PyTorch's optimizer formulas).

   A network is a stack of fully connected layers: a⁰ = the input features, z^l = W^l a^(l-1) + b^l,
   a^l = f(z^l) for the hidden layers and one output unit: σ(z^L) with binary cross-entropy (classification)
   or z^L itself with ½(ŷ − y)² (regression). Both give δ^L = ∂L/∂z^L = ŷ − y.
   Weights are nested arrays W[l][j][i] (layer l = 1..L, unit j of layer l, unit i of layer l − 1);
   W[0] and b[0] are unused so that the index matches the math.
   The page (neural.js) draws and explains from these same objects: neuronTerms, edgeInfo, phases, and for the
   explain modes anatomy (the forward pass and the output sum split into parts) and sgdOne (one step on one example). */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).neural = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const { rng, sigmoid } = M;

  /* ---------- input features ---------- */
  const FEATURES = [
    { key: 'x1', label: 'x₁', tex: 'x_1', f: x => x[0] },
    { key: 'x2', label: 'x₂', tex: 'x_2', f: x => x[1] },
    { key: 'x1sq', label: 'x₁²', tex: 'x_1^2', f: x => x[0] * x[0] },
    { key: 'x2sq', label: 'x₂²', tex: 'x_2^2', f: x => x[1] * x[1] },
    { key: 'x1x2', label: 'x₁x₂', tex: 'x_1x_2', f: x => x[0] * x[1] },
    { key: 'sin1', label: 'sin x₁', tex: '\\sin(\\pi x_1)', f: x => Math.sin(Math.PI * x[0]) },
    { key: 'sin2', label: 'sin x₂', tex: '\\sin(\\pi x_2)', f: x => Math.sin(Math.PI * x[1]) }
  ];
  const FEAT = Object.fromEntries(FEATURES.map(f => [f.key, f]));
  const features = (x, keys) => keys.map(k => FEAT[k].f(x));

  /* ---------- activations: f(z) and f'(z) ---------- */
  const LEAK = 0.01;   // PyTorch's default negative slope
  const ACTS = {
    relu: { name: 'ReLU', f: z => (z > 0 ? z : 0), df: z => (z > 0 ? 1 : 0), tex: '\\max(0,z)', dtex: '\\mathbb 1[z>0]' },
    leaky: { name: 'Leaky ReLU', f: z => (z > 0 ? z : LEAK * z), df: z => (z > 0 ? 1 : LEAK), tex: '\\max(0.01z,\\,z)', dtex: '1\\text{ if }z>0\\text{ else }0.01' },
    tanh: { name: 'tanh', f: z => Math.tanh(z), df: z => { const t = Math.tanh(z); return 1 - t * t; }, tex: '\\tanh z', dtex: '1-\\tanh^2 z' },
    sigmoid: { name: 'Sigmoid', f: z => sigmoid(z), df: z => { const s = sigmoid(z); return s * (1 - s); }, tex: '\\sigma(z)=\\frac{1}{1+e^{-z}}', dtex: '\\sigma(z)\\,(1-\\sigma(z))' },
    linear: { name: 'Linear', f: z => z, df: () => 1, tex: 'z', dtex: '1' }
  };

  /* ---------- initialization: weights ~ N(0, std²), biases 0 ---------- */
  const INITS = {
    xavier: { name: 'Xavier / Glorot', std: (fi, fo) => Math.sqrt(2 / (fi + fo)), tex: '\\sigma^2=\\frac{2}{n_\\text{in}+n_\\text{out}}' },
    he: { name: 'He (Kaiming)', std: fi => Math.sqrt(2 / fi), tex: '\\sigma^2=\\frac{2}{n_\\text{in}}' },
    small: { name: 'Small random', std: () => 0.01, tex: '\\sigma=0.01' },
    zeros: { name: 'Zeros', std: () => 0, tex: 'w=0' },
    large: { name: 'Large random', std: () => 1.5, tex: '\\sigma=1.5' }
  };
  function initWeights(fi, fo, kind, r) {
    const s = INITS[kind].std(fi, fo), W = [];
    for (let j = 0; j < fo; j++) { const row = []; for (let i = 0; i < fi; i++) row.push(s ? s * r.normal() : 0); W.push(row); }
    return W;
  }

  /* ---------- regression targets on the plane (values roughly in [-1, 1]) ---------- */
  const REG = {
    bump: { name: 'Bump', f: x => 2 * Math.exp(-3 * (x[0] * x[0] + x[1] * x[1])) - 1 },
    saddle: { name: 'Saddle', f: x => 1.6 * x[0] * x[1] },
    wave: { name: 'Wave', f: x => Math.sin(2.5 * x[0]) * Math.cos(2 * x[1]) },
    ring: { name: 'Ripple', f: x => Math.cos(5 * Math.hypot(x[0], x[1])) },
    plane: { name: 'Tilted plane', f: x => 0.7 * x[0] - 0.4 * x[1] }
  };
  const CLS_DATA = { circles: 'Circles', xor: 'XOR', spiral: 'Spirals', moons: 'Two moons', blobs: 'Two blobs', stripes: 'Stripes', overlap: 'Overlapping', linear: 'Linear with noise' };

  // { X, y, isTest } for a task ('cls' or 'reg') and a dataset name
  function makeData(o) {
    const n = o.n || 200, noise = o.noise == null ? 0.15 : o.noise, seed = o.seed || 1;
    let X, y;
    if (o.task === 'reg') {
      const r = rng(seed * 17 + 5), f = (REG[o.data] || REG.bump).f; X = []; y = [];
      for (let i = 0; i < n; i++) { const x = [1.96 * r() - 0.98, 1.96 * r() - 0.98]; X.push(x); y.push(f(x) + 0.5 * noise * r.normal()); }
    } else { const D = M.data2d(CLS_DATA[o.data] ? o.data : 'circles', { n, noise, seed }); X = D.X; y = D.y; }
    return { X, y, isTest: splitTest(X.length, seed, o.testFrac == null ? 0.3 : o.testFrac) };
  }
  // which of n points are held out for testing (the same draw for made-up data and for a table)
  function splitTest(n, seed, frac) {
    const rs = rng((seed || 1) * 31 + 7), isTest = [];
    for (let i = 0; i < n; i++) isTest.push(rs() < frac);
    if (n && isTest.every(t => t)) isTest[0] = false;
    return isTest;
  }

  /* ---------- the network ---------- */
  // sizes = [n_in, h_1, …, h_k, 1]
  function createNet(o) {
    const sizes = [o.nIn].concat(o.hidden || [], [1]), r = rng((o.seed || 1) * 7919 + 13), W = [null], b = [null];
    for (let l = 1; l < sizes.length; l++) { W.push(initWeights(sizes[l - 1], sizes[l], o.init || 'xavier', r)); b.push(new Array(sizes[l]).fill(0)); }
    return { sizes, W, b, act: o.act || 'tanh', task: o.task || 'cls', init: o.init || 'xavier', norm: o.norm === 'layer' ? 'layer' : 'none' };
  }
  const L_ = net => net.sizes.length - 1;
  const outF = (net, z) => (net.task === 'reg' ? z : sigmoid(z));
  // layer normalization (Ba et al., 2016) without the learned scale and shift: the sums z of one hidden layer, for one example,
  // are shifted and scaled to mean 0 and variance 1 before the activation: n = (z − mean) / √(var + ε), ε = 1e-5 as in PyTorch.
  const LN_EPS = 1e-5, normed = net => net.norm === 'layer';
  function layerNorm(z) {
    const k = z.length; let m = 0; for (const v of z) m += v / k;
    let q = 0; for (const v of z) q += (v - m) * (v - m) / k;
    const sd = Math.sqrt(q + LN_EPS); return { n: z.map(v => (v - m) / sd), mean: m, sd };
  }
  // the chain rule through layerNorm: ∂L/∂z from g = ∂L/∂n
  function layerNormBack(ln, g) {
    const k = g.length; let mg = 0, mn = 0; for (let j = 0; j < k; j++) { mg += g[j] / k; mn += g[j] * ln.n[j] / k; }
    return g.map((v, j) => (v - mg - ln.n[j] * mn) / ln.sd);
  }
  // forward pass for one input vector a0. masks[l][j] (hidden layers only) are inverted-dropout multipliers
  // (0 or 1/(1 − p)); without masks this is the evaluation pass.
  function forward(net, a0, masks) {
    const L = L_(net), f = ACTS[net.act].f, a = [a0], z = [null], ln = normed(net) ? [null] : null;
    for (let l = 1; l <= L; l++) {
      const Wl = net.W[l], bl = net.b[l], prev = a[l - 1], zl = new Array(Wl.length), al = new Array(Wl.length);
      for (let j = 0; j < Wl.length; j++) {
        let s = bl[j]; const row = Wl[j]; for (let i = 0; i < row.length; i++) s += row[i] * prev[i];
        zl[j] = s;
        if (l === L) al[j] = outF(net, s);
        else al[j] = masks && masks[l] ? f(s) * masks[l][j] : f(s);
      }
      if (ln && l < L) { const q = layerNorm(zl); ln.push(q); for (let j = 0; j < al.length; j++) al[j] = f(q.n[j]) * (masks && masks[l] ? masks[l][j] : 1); }
      z.push(zl); a.push(al);
    }
    return { a, z, masks: masks || null, ln };   // ln[l] = { n, mean, sd }: the normalized sums, with layer normalization only
  }
  const predict = (net, a0) => forward(net, a0).a[L_(net)][0];
  // the loss of one example from its output pre-activation z (stable form for cross-entropy)
  function lossZ(net, z, y) {
    if (net.task === 'reg') { const d = z - y; return 0.5 * d * d; }
    return Math.log1p(Math.exp(-Math.abs(z))) + Math.max(0, z) - y * z;
  }
  // δ^l = ∂L/∂z^l for every layer of one example, from a forward cache
  function backward(net, c, y) {
    const L = L_(net), df = ACTS[net.act].df, d = new Array(L + 1).fill(null);
    d[L] = [c.a[L][0] - y];
    for (let l = L - 1; l >= 1; l--) {
      const Wn = net.W[l + 1], dn = d[l + 1], dl = new Array(net.sizes[l]);
      for (let j = 0; j < dl.length; j++) {
        let s = 0; for (let k = 0; k < dn.length; k++) s += Wn[k][j] * dn[k];
        const m = c.masks && c.masks[l] ? c.masks[l][j] : 1;
        dl[j] = s * m * df(c.ln ? c.ln[l].n[j] : c.z[l][j]);
      }
      d[l] = c.ln ? layerNormBack(c.ln[l], dl) : dl;
    }
    return d;
  }
  const l2Sum = net => { let s = 0; for (let l = 1; l < net.W.length; l++) for (const row of net.W[l]) for (const w of row) s += w * w; return s; };
  // data loss (mean over the examples, no penalty, no dropout)
  function dataLoss(net, F, Y) {
    if (!F.length) return NaN;
    let s = 0; for (let n = 0; n < F.length; n++) s += lossZ(net, forward(net, F[n]).z[L_(net)][0], Y[n]);
    return s / F.length;
  }
  // the objective that training minimizes on a batch (dropout off): mean loss + (λ/2) Σ w² (weights only)
  const objective = (net, F, Y, l2) => dataLoss(net, F, Y) + 0.5 * (l2 || 0) * l2Sum(net);
  function accuracy(net, F, Y) {
    if (!F.length) return NaN;
    let ok = 0; for (let n = 0; n < F.length; n++) ok += ((predict(net, F[n]) > 0.5 ? 1 : 0) === Y[n]) ? 1 : 0;
    return ok / F.length;
  }
  // coefficient of determination R² (regression)
  function r2(net, F, Y) {
    if (!F.length) return NaN;
    const m = Y.reduce((s, v) => s + v, 0) / Y.length; let ss = 0, st = 0;
    for (let n = 0; n < F.length; n++) { const d = predict(net, F[n]) - Y[n]; ss += d * d; st += (Y[n] - m) * (Y[n] - m); }
    return st > 0 ? 1 - ss / st : NaN;
  }
  const zerosLike = net => net.W.map(Wl => (Wl ? Wl.map(r => r.map(() => 0)) : null));
  const zerosLikeB = net => net.b.map(bl => (bl ? bl.map(() => 0) : null));
  // inverted dropout masks for one example: keep with probability 1 − p, scale kept units by 1/(1 − p)
  function dropMasks(net, p, r) {
    if (!(p > 0)) return null;
    const L = L_(net), m = [null];
    for (let l = 1; l < L; l++) m.push(net.W[l].map(() => (r() < p ? 0 : 1 / (1 - p))));
    return m;
  }
  // batch gradient: gData = mean over the batch of δ_j a_i (bias: mean δ_j); g = gData + λ W.
  // Also the statistics the page shows: per-unit mean |δ| and per-layer mean |∂L/∂W| (data part).
  function batchGrad(net, F, Y, o) {
    o = o || {};
    const L = L_(net), gW = zerosLike(net), gb = zerosLikeB(net), dAbs = zerosLikeB(net), n = F.length;
    let loss = 0;
    for (let e = 0; e < n; e++) {
      const masks = o.drop > 0 ? dropMasks(net, o.drop, o.rng) : null;
      const c = forward(net, F[e], masks), d = backward(net, c, Y[e]);
      loss += lossZ(net, c.z[L][0], Y[e]);
      for (let l = 1; l <= L; l++) {
        const al = c.a[l - 1], dl = d[l];
        for (let j = 0; j < dl.length; j++) { const dj = dl[j]; gb[l][j] += dj / n; dAbs[l][j] += Math.abs(dj) / n; const row = gW[l][j]; for (let i = 0; i < al.length; i++) row[i] += dj * al[i] / n; }
      }
    }
    const lam = o.l2 || 0, g = gW.map((Gl, l) => (Gl ? Gl.map((r, j) => r.map((v, i) => v + lam * net.W[l][j][i])) : null));
    const layerAbs = gW.map(Gl => { if (!Gl) return null; let s = 0, k = 0; for (const r of Gl) for (const v of r) { s += Math.abs(v); k++; } return s / k; });
    return { gData: gW, g, gb, deltaAbs: dAbs, layerAbs, loss: loss / n, l2: lam };
  }

  /* ---------- optimizers (PyTorch's formulas; L2 enters the gradient like weight_decay) ---------- */
  // SGD:       w ← w − η g
  // momentum:  u ← μ u + g ;  w ← w − η u                      (μ = 0.9, dampening 0)
  // RMSProp:   v ← ρv + (1−ρ)g² ;  w ← w − η g/(√v + ε)          (ρ = 0.9 as in section 7.6; PyTorch's default is 0.99)
  // Adam:      m ← β₁m + (1−β₁)g ; v ← β₂v + (1−β₂)g² ; m̂ = m/(1−β₁ᵗ) ; v̂ = v/(1−β₂ᵗ) ; w ← w − η m̂/(√v̂ + ε)
  const OPT_DEF = { mu: 0.9, rho: 0.9, b1: 0.9, b2: 0.999, eps: 1e-8 };
  const OPTS = { sgd: 'SGD', momentum: 'Momentum', rmsprop: 'RMSProp', adam: 'Adam' };
  function optInit(net, kind) {
    return { kind: kind || 'sgd', t: 0, mW: zerosLike(net), vW: zerosLike(net), mb: zerosLikeB(net), vb: zerosLikeB(net), dW: zerosLike(net), db: zerosLikeB(net), lr: 0 };
  }
  // one update of a single parameter; returns [new m, new v, applied change]
  function optScalar(kind, w, g, m, v, t, lr, h) {
    if (kind === 'momentum') { const u = h.mu * m + g; return [u, 0, -lr * u]; }
    if (kind === 'rmsprop') { const v2 = h.rho * v + (1 - h.rho) * g * g; return [0, v2, -lr * g / (Math.sqrt(v2) + h.eps)]; }
    if (kind === 'adam') {
      const m2 = h.b1 * m + (1 - h.b1) * g, v2 = h.b2 * v + (1 - h.b2) * g * g;
      const mh = m2 / (1 - Math.pow(h.b1, t)), vh = v2 / (1 - Math.pow(h.b2, t));
      return [m2, v2, -lr * mh / (Math.sqrt(vh) + h.eps)];
    }
    return [0, 0, -lr * g];
  }
  function optStep(net, S, g, gb, lr, hyper) {
    const h = Object.assign({}, OPT_DEF, hyper || {});
    S.t++; S.lr = lr; S.h = h;
    for (let l = 1; l < net.W.length; l++) {
      for (let j = 0; j < net.W[l].length; j++) {
        for (let i = 0; i < net.W[l][j].length; i++) {
          const r = optScalar(S.kind, net.W[l][j][i], g[l][j][i], S.mW[l][j][i], S.vW[l][j][i], S.t, lr, h);
          S.mW[l][j][i] = r[0]; S.vW[l][j][i] = r[1]; S.dW[l][j][i] = r[2]; net.W[l][j][i] += r[2];
        }
        const r = optScalar(S.kind, net.b[l][j], gb[l][j], S.mb[l][j], S.vb[l][j], S.t, lr, h);
        S.mb[l][j] = r[0]; S.vb[l][j] = r[1]; S.db[l][j] = r[2]; net.b[l][j] += r[2];
      }
    }
  }

  // the length of the whole gradient (all weights and biases together), and clipping by that norm as PyTorch does it:
  // g ← g · min(1, c / (‖g‖ + 1e-6))
  function gradNorm(g, gb) { let s = 0; for (let l = 1; l < g.length; l++) { for (const r of g[l]) for (const v of r) s += v * v; for (const v of gb[l]) s += v * v; } return Math.sqrt(s); }
  const clipScale = (norm, c) => (c > 0 ? Math.min(1, c / (norm + 1e-6)) : 1);

  /* ---------- learning-rate schedules (section 7.7): the rate of step t (from 0) when the schedule lasts N steps ---------- */
  const SCHEDS = { none: 'Constant', step: 'Step decay', cosine: 'Cosine', warmcos: 'Warm-up + cosine' };
  const SCH = { gamma: 0.5, drops: 5, min: 0.01, warm: 0.1 };   // halve 5 times; end at 1% of η; warm up during the first 10%
  function lrAt(kind, lr, t, N) {
    if (!kind || kind === 'none') return lr;
    N = Math.max(1, N);
    if (kind === 'step') return lr * Math.pow(SCH.gamma, Math.min(SCH.drops, Math.floor(SCH.drops * t / N + 1e-9)));
    const cos = p => lr * (SCH.min + (1 - SCH.min) * 0.5 * (1 + Math.cos(Math.PI * Math.min(1, p))));
    if (kind === 'cosine') return cos(t / N);
    const Tw = Math.max(1, Math.round(SCH.warm * N));
    return t < Tw ? lr * (t + 1) / Tw : cos((t - Tw) / Math.max(1, N - Tw));
  }

  /* ---------- the trainer: data, network, optimizer, minibatches, history ---------- */
  // cfg: { X, y, isTest, task, feats, hidden, act, init, seed, opt, lr, batch, l2, drop } and, all off when left out:
  // norm ('layer'), clip (largest gradient norm), sched (a key of SCHEDS) with schedE (its length in epochs),
  // augment (how far training points are moved at random, each time they are used), patience (early stopping, in epochs)
  function trainer(cfg) {
    const T = { cfg: Object.assign({}, cfg) };
    T.F = cfg.X.map(x => features(x, cfg.feats));
    T.train = cfg.X.map((_, i) => i).filter(i => !cfg.isTest[i]);
    T.test = cfg.X.map((_, i) => i).filter(i => cfg.isTest[i]);
    T.net = createNet({ nIn: cfg.feats.length, hidden: cfg.hidden, act: cfg.act, init: cfg.init, seed: cfg.seed, task: cfg.task, norm: cfg.norm });
    T.opt = optInit(T.net, cfg.opt);
    T.shuf = rng((cfg.seed || 1) * 104729 + 1); T.drng = rng((cfg.seed || 1) * 1299709 + 3); T.arng = rng((cfg.seed || 1) * 15485863 + 5);
    T.best = null; T.stopped = null; T.from = 0;   // early stopping: the best network so far, the stop, the epoch from which it waits
    T.iter = 0; T.epoch = 0; T.pos = 0; T.order = T.shuf.shuffle(T.train.slice()); T.last = null; T.hist = []; T.diverged = false;
    T.steps = [];   // one entry per step: { e: epochs so far (a fraction), loss: of its batch, norm: ‖g‖ before clipping, lr }
    const sub = idx => [idx.map(i => T.F[i]), idx.map(i => cfg.y[i])];
    T.losses = () => { const [Ft, Yt] = sub(T.train), [Fv, Yv] = sub(T.test); return { train: dataLoss(T.net, Ft, Yt), test: Fv.length ? dataLoss(T.net, Fv, Yv) : NaN }; };
    T.scores = () => { const f = cfg.task === 'reg' ? r2 : accuracy, [Ft, Yt] = sub(T.train), [Fv, Yv] = sub(T.test); return { train: f(T.net, Ft, Yt), test: Fv.length ? f(T.net, Fv, Yv) : NaN }; };
    T.record = () => { const s = T.losses(); T.hist.push({ epoch: T.epoch, iter: T.iter, train: s.train, test: s.test }); watch(); if (T.hist.length > 1200) T.hist = T.hist.filter((_, k) => k % 2 === 0 || k === T.hist.length - 1); };
    // settings that do not need a new network: lr, batch, l2, drop, opt (a new optimizer starts with empty state)
    T.set = o => { if (o.opt && o.opt !== T.cfg.opt) T.opt = optInit(T.net, o.opt); Object.assign(T.cfg, o); };
    T.batchSize = () => Math.max(1, Math.min(T.cfg.batch || 10, T.train.length));
    T.perEpoch = () => T.train.length / T.batchSize();   // steps per epoch (may be a fraction)
    T.lrNow = () => lrAt(T.cfg.sched, T.cfg.lr, T.iter, (T.cfg.schedE || 40) * T.perEpoch());
    // data augmentation: a new copy of training point i, moved by a normal random number (spread `augment`) in both directions; same label
    // (the newest copy of every point is kept in T.copies, for the picture)
    T.copies = {}; T.jitter = i => { const s = T.cfg.augment; return (T.copies[i] = cfg.X[i].map(v => v + s * T.arng.normal())); };
    // early stopping: keep the network of the epoch with the lowest test loss. After `patience` epochs without a new low, go back to it
    const watch = () => { const h = T.hist[T.hist.length - 1]; if (T.cfg.patience > 0 && isFinite(h.test) && (!T.best || h.test < T.best.test)) T.best = { epoch: h.epoch, test: h.test, W: T.net.W.map(Wl => Wl && Wl.map(r => r.slice())), b: T.net.b.map(q => q && q.slice()) }; };
    const stopNow = () => {
      if (!(T.cfg.patience > 0) || !T.best || T.epoch - Math.max(T.best.epoch, T.from) < T.cfg.patience) return false;
      T.net.W = T.best.W.map(Wl => Wl && Wl.map(r => r.slice())); T.net.b = T.best.b.map(q => q && q.slice());
      T.opt = optInit(T.net, T.cfg.opt); T.stopped = { at: T.epoch, best: T.best.epoch }; return true;
    };
    // points added, deleted or put back while training: the network, the optimizer and the curves stay, and the epoch goes on.
    // A point is known by its array, so X must reuse the arrays of the points that stay. New training points take a random place
    // among those the epoch has still to use. Early stopping starts to watch again, since the test loss may be over other points
    T.setData = (X, y, isTest) => {
      const at = new Map(X.map((x, i) => [x, i])), old = new Set(cfg.X), now = q => q.map(i => at.get(cfg.X[i])).filter(i => i != null && !isTest[i]);
      const used = now(T.order.slice(0, T.pos)), next = now(T.order.slice(T.pos));
      cfg = Object.assign({}, cfg, { X, y, isTest }); Object.assign(T.cfg, { X, y, isTest });
      T.F = X.map(x => features(x, cfg.feats));
      T.train = X.map((_, i) => i).filter(i => !isTest[i]); T.test = X.map((_, i) => i).filter(i => isTest[i]);
      T.train.forEach(i => { if (!old.has(X[i])) next.splice(Math.floor(T.shuf() * (next.length + 1)), 0, i); });
      T.order = used.concat(next); T.pos = used.length; T.copies = {}; T.best = null; T.stopped = null; T.from = T.epoch;
    };
    T.step = () => {
      if (!T.train.length) return false;
      if (T.stopped) { T.stopped = null; T.from = T.epoch; }   // going on after a stop: the waiting starts again
      const B = T.batchSize(), idx = [];
      for (let k = 0; k < B; k++) {
        if (T.pos >= T.order.length) { T.pos = 0; T.epoch++; T.order = T.shuf.shuffle(T.train.slice()); T.record(); }
        idx.push(T.order[T.pos++]);
      }
      const Fb = T.cfg.augment > 0 ? idx.map(i => features(T.jitter(i), cfg.feats)) : idx.map(i => T.F[i]), Yb = idx.map(i => cfg.y[i]);
      const G = batchGrad(T.net, Fb, Yb, { l2: T.cfg.l2, drop: T.cfg.drop, rng: T.drng });
      G.norm = gradNorm(G.g, G.gb); G.scale = clipScale(G.norm, T.cfg.clip);
      const k = G.scale, lr = T.lrNow();
      optStep(T.net, T.opt, k < 1 ? G.g.map(Gl => Gl && Gl.map(q => q.map(v => k * v))) : G.g, k < 1 ? G.gb.map(q => q && q.map(v => k * v)) : G.gb, lr);
      G.idx = idx; G.iter = T.iter; T.last = G; T.iter++;
      T.steps.push({ e: T.epoch + T.pos / T.order.length, loss: G.loss, norm: G.norm, lr });
      if (T.steps.length > 6000) T.steps = T.steps.filter((_, q) => q % 2 === 0 || q === T.steps.length - 1);
      if (T.pos >= T.order.length) { T.pos = 0; T.epoch++; T.order = T.shuf.shuffle(T.train.slice()); T.record(); }
      if (!isFinite(G.loss) || T.net.W.some(Wl => Wl && Wl.some(r => r.some(v => !isFinite(v))))) { T.diverged = true; return false; }
      if (stopNow()) return false;
      return true;
    };
    T.record();
    return T;
  }

  /* ---------- what the Inspector shows (plain data, tested against NumPy) ---------- */
  // unit j of layer l for one example: the terms w_i a_i, the bias, z and a
  function neuronTerms(net, c, l, j) {
    const prev = c.a[l - 1], row = net.W[l][j];
    return { terms: row.map((w, i) => ({ i, w, a: prev[i], prod: w * prev[i] })), b: net.b[l][j], z: c.z[l][j], a: c.a[l][j], ln: c.ln && c.ln[l] ? { n: c.ln[l].n[j], mean: c.ln[l].mean, sd: c.ln[l].sd } : null };
  }
  // one weight after the last training step: its gradient parts and the optimizer's numbers
  function edgeInfo(T, l, j, i) {
    const net = T.net, S = T.opt, G = T.last, w = net.W[l][j][i];
    if (!G || !S.t) return { w, ready: false };   // no step yet, or a new optimizer has not stepped yet
    const dw = S.dW[l][j][i], wBefore = w - dw, gData = G.gData[l][j][i], l2part = G.l2 * wBefore, gSum = gData + l2part, scale = G.scale == null ? 1 : G.scale, g = scale < 1 ? scale * gSum : gSum, h = S.h || OPT_DEF;
    // gSum = the gradient of the objective; g = what the optimizer got (smaller when clipping was active: g = scale · gSum)
    const o = { ready: true, w, wBefore, dw, gData, l2part, gSum, scale, norm: G.norm, g, l2: G.l2, kind: S.kind, lr: S.lr, t: S.t };
    if (S.kind === 'momentum') { o.u = S.mW[l][j][i]; o.uPrev = (o.u - g) / h.mu; o.mu = h.mu; }
    if (S.kind === 'rmsprop') { o.v = S.vW[l][j][i]; o.rho = h.rho; o.eps = h.eps; o.vPrev = (o.v - (1 - h.rho) * g * g) / h.rho; }
    if (S.kind === 'adam') {
      const m = S.mW[l][j][i], v = S.vW[l][j][i];
      Object.assign(o, { m, v, b1: h.b1, b2: h.b2, eps: h.eps, mPrev: (m - (1 - h.b1) * g) / h.b1, vPrev: (v - (1 - h.b2) * g * g) / h.b2, mhat: m / (1 - Math.pow(h.b1, S.t)), vhat: v / (1 - Math.pow(h.b2, S.t)) });
      o.step = S.lr * o.mhat / (Math.sqrt(o.vhat) + h.eps);
    } else o.step = -dw;
    return o;
  }
  // backpropagation for one example as a list of phases: input, forward per layer, output loss,
  // backward δ per layer (from the output down), and the weight gradients δ^l (a^(l-1))ᵀ
  function phases(net, a0, y) {
    const L = L_(net), c = forward(net, a0), d = backward(net, c, y), df = ACTS[net.act].df, out = [];
    out.push({ type: 'input', l: 0, a: c.a[0] });
    for (let l = 1; l <= L; l++) out.push({ type: 'fwd', l, z: c.z[l], a: c.a[l], aPrev: c.a[l - 1], ln: c.ln && l < L ? c.ln[l] : null });
    out.push({ type: 'loss', l: L, yhat: c.a[L][0], y, loss: lossZ(net, c.z[L][0], y), delta: d[L] });
    for (let l = L - 1; l >= 1; l--) {
      const back = c.z[l].map((_, j) => { let s = 0; for (let k = 0; k < d[l + 1].length; k++) s += net.W[l + 1][k][j] * d[l + 1][k]; return s; });
      const fp = (c.ln ? c.ln[l].n : c.z[l]).map(df);
      out.push({ type: 'bwd', l, back, fp, delta: d[l], deltaNext: d[l + 1], ln: c.ln ? c.ln[l] : null, dn: c.ln ? back.map((v, j) => v * fp[j]) : null });   // dn = ∂L/∂n, before the way back through the normalization
    }
    const grads = [null]; for (let l = 1; l <= L; l++) grads.push(d[l].map(dj => c.a[l - 1].map(ai => dj * ai)));
    out.push({ type: 'grad', l: 1, grads, deltas: d, acts: c.a });
    return { list: out, cache: c, deltas: d };
  }
  // the forward pass at one input as the explain modes draw it: every unit's z and a, every connection's flow
  // w_ji a_i (what it adds to the sum z_j of the unit it feeds), and the output's sum split into its parts:
  // z^L = b + Σ_j w_j a_j over the last hidden layer (the features themselves when there is no hidden layer)
  function anatomy(net, a0) {
    const L = L_(net), c = forward(net, a0), flow = [null];
    for (let l = 1; l <= L; l++) flow.push(net.W[l].map(row => row.map((w, i) => w * c.a[l - 1][i])));
    const b = net.b[L][0], parts = flow[L][0].map((v, j) => ({ j, w: net.W[L][0][j], a: c.a[L - 1][j], c: v }));
    // each part's share of all the evidence |b| + Σ|w_j a_j| (the shares, bias included, add up to 1)
    const tot = parts.reduce((s, p) => s + Math.abs(p.c), Math.abs(b));
    parts.forEach(p => (p.share = tot > 0 ? Math.abs(p.c) / tot : 0));
    return { z: c.z, a: c.a, flow, out: { b, bShare: tot > 0 ? Math.abs(b) / tot : 0, parts, sum: parts.reduce((s, p) => s + p.c, b), z: c.z[L][0], yhat: c.a[L][0] } };
  }
  // who contributes at one input: how much the output sum z falls when one neuron is switched off (its output set to 0) or one
  // connection is cut. node[l][j] and edge[l][j][i] are z − z(without it): above 0 it pushes z up (toward class B), below 0
  // down. In the last hidden layer this is exactly w_j a_j. share = |change| / Σ|changes| over its column (or weight layer)
  function contrib(net, a0) {
    const L = L_(net), f = ACTS[net.act].f, ln = normed(net), c = forward(net, a0), z0 = c.z[L][0];
    const out = (l, z) => ((ln ? layerNorm(z).n : z).map(f));   // the outputs of hidden layer l from its sums
    const rest = (l, a) => {   // the output sum when layer l gives the outputs a
      for (let k = l + 1; ; k++) { const z = net.W[k].map((row, j) => { let s = net.b[k][j]; for (let i = 0; i < row.length; i++) s += row[i] * a[i]; return s; }); if (k === L) return z[0]; a = out(k, z); }
    };
    const node = [], edge = [null];
    for (let l = 0; l < L; l++) node.push(c.a[l].map((v, j) => { if (l === L - 1) return net.W[L][0][j] * v; const a = c.a[l].slice(); a[j] = 0; return z0 - rest(l, a); }));
    for (let l = 1; l <= L; l++) edge.push(net.W[l].map((row, j) => row.map((w, i) => { const t = w * c.a[l - 1][i]; if (l === L) return t; const z = c.z[l].slice(); z[j] -= t; return z0 - rest(l, out(l, z)); })));
    const shares = v => { const s = v.reduce((q, d) => q + Math.abs(d), 0); return v.map(d => (s > 1e-12 && isFinite(s) ? Math.abs(d) / s : 0)); };
    return { z: z0, b: net.b[L][0], yhat: c.a[L][0], node, edge, share: node.map(shares), edgeShare: edge.map(E => { if (!E) return null; const s = shares(E.flat()), n = E[0].length; return E.map((_, j) => s.slice(j * n, j * n + n)); }) };
  }
  // shares as whole percentages that add up to 100 (the largest remainders are rounded up); all zero stays all zero
  function percents(share) {
    const p = share.map(s => Math.floor(100 * s + 1e-9)), left = Math.round(100 * share.reduce((q, s) => q + s, 0)) - p.reduce((q, v) => q + v, 0);
    share.map((s, j) => [100 * s - p[j], j]).sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, Math.max(0, left)).forEach(q => p[q[1]]++);
    return p;
  }
  // one plain gradient descent step on a single example, on a copy of the network (the live one is untouched):
  // w ← w − η δ_j a_i, b ← b − η δ_j (no batch, no optimizer state, no penalty). Output and loss before and after.
  function sgdOne(net, a0, y, lr) {
    const L = L_(net), c = forward(net, a0), d = backward(net, c, y), net2 = { sizes: net.sizes.slice(), act: net.act, task: net.task, init: net.init, norm: net.norm, W: [null], b: [null] };
    let maxStep = 0;
    for (let l = 1; l <= L; l++) {
      net2.W.push(net.W[l].map((row, j) => row.map((w, i) => { const s = lr * d[l][j] * c.a[l - 1][i]; maxStep = Math.max(maxStep, Math.abs(s)); return w - s; })));
      net2.b.push(net.b[l].map((v, j) => { maxStep = Math.max(maxStep, Math.abs(lr * d[l][j])); return v - lr * d[l][j]; }));
    }
    const c2 = forward(net2, a0);
    return { net: net2, lr, maxStep, before: { z: c.z[L][0], yhat: c.a[L][0], loss: lossZ(net, c.z[L][0], y) }, after: { z: c2.z[L][0], yhat: c2.a[L][0], loss: lossZ(net2, c2.z[L][0], y) } };
  }
  // a fast evaluator for drawing (preallocated buffers, no garbage): run(x) fills acts[l][j] for every layer
  // (acts[0] = the features) and returns the output. Same numbers as forward(); checked in the tests.
  function compile(net, keys) {
    const L = L_(net), f = ACTS[net.act].f, fs = keys.map(k => FEAT[k].f), acts = net.sizes.map(n => new Float64Array(n)), ln = normed(net);
    const run = x => {
      const a0 = acts[0]; for (let i = 0; i < fs.length; i++) a0[i] = fs[i](x);
      for (let l = 1; l <= L; l++) {
        const Wl = net.W[l], bl = net.b[l], prev = acts[l - 1], cur = acts[l];
        for (let j = 0; j < Wl.length; j++) { let s = bl[j]; const row = Wl[j]; for (let i = 0; i < row.length; i++) s += row[i] * prev[i]; cur[j] = l === L ? outF(net, s) : ln ? s : f(s); }
        if (ln && l < L) {   // as layerNorm, without garbage
          const k = cur.length; let m = 0, q = 0; for (let j = 0; j < k; j++) m += cur[j] / k; for (let j = 0; j < k; j++) q += (cur[j] - m) * (cur[j] - m) / k;
          const sd = Math.sqrt(q + LN_EPS); for (let j = 0; j < k; j++) cur[j] = f((cur[j] - m) / sd);
        }
      }
      return acts[L][0];
    };
    return { run, acts };
  }
  // what the gradients of the last step say: { state, text } with state none | zero | vanishing | exploding | healthy
  function health(T) {
    const G = T.last, Lx = L_(T.net); if (!G) return { state: 'none', text: 'No training step yet.' };
    const la = G.layerAbs.slice(1), mx = Math.max(...la), big = v => (v >= 1e4 ? v.toExponential(0).replace('e+', 'e') : Math.round(v).toLocaleString('en-US')), ratio = la[0] / la[Lx - 1];
    if (!isFinite(mx)) return { state: 'exploding', text: 'Exploding: the gradients are no longer numbers.' };
    if (mx > 5) return { state: 'exploding', text: `Exploding: the mean gradient reaches ${big(mx)} in a layer.` };
    if (Lx < 2) return { state: 'healthy', text: 'Healthy: one layer of weights, nothing to pass through.' };
    if (!(la[0] > 0)) return { state: 'zero', text: 'No gradient at all reaches the first layer.' };
    if (ratio < 1e-2) return { state: 'vanishing', text: `Vanishing: W¹ gets a gradient ${big(1 / ratio)} times smaller than the last layer.` };
    if (mx < 1e-5 && G.loss > 0.1) return { state: 'vanishing', text: 'Vanishing: the gradients of every layer are close to 0, and the loss is still high.' };
    if (ratio > 1e2) return { state: 'exploding', text: `Growing backward: the gradient of W¹ is ${big(ratio)} times larger than that of the last layer.` };
    return { state: 'healthy', text: 'Healthy: the layers get gradients of similar size.' };
  }

  /* ---------- the ready-made scenarios (one source for the page, the tutorial and the tests) ----------
     set / variants[].set = link parameters of the lab on top of SCN_DEF. E = epochs behind “Compare all” (none: no comparison),
     cmp = which loss is compared, log = the loss chart opens on a log scale, stop = Play stops after that many epochs.
     Every claim is checked over several starting weights in tools/play_tests/test_neural.py. */
  const SCN_DEF = { task: 'cls', d: 'circles', n: 200, noise: 0.15, test: 0.3, seed: 9, ws: 1, f: 'x1,x2', h: '4-4', act: 'tanh', init: 'xavier', opt: 'sgd', lr: 0.1, bs: 10, l2: 0, drop: 0, nm: 'none', cl: 0, sd: 'none', se: 60, au: 0, es: 0 };
  const NOISY = { d: 'overlap', noise: 0.3, n: 100, test: 0.5, seed: 3, h: '8-8', act: 'relu', init: 'he', opt: 'adam', lr: 0.01 };
  const SCENARIOS = [
    { key: 'backprop', name: 'Backpropagation', color: 'rose', notes: '7.1', bp: true, set: { h: '3-3', ws: 151, lr: 0.3 },
      watch: 'One point goes forward through the network, then its error δ travels back. Press Next and watch the numbers under the neurons.',
      variants: [{ key: 'tanh', name: 'tanh', set: {}, see: 'Each layer multiplies the error by its weights and by the slope of tanh.' },
        { key: 'sigmoid', name: 'Sigmoid', set: { act: 'sigmoid' }, see: 'Same weights, but the slope of a sigmoid is at most 0.25, so δ shrinks at every layer.' },
        { key: 'relu', name: 'ReLU', set: { act: 'relu' }, see: 'The slope is 1 or 0: δ passes unchanged, or stops where a neuron is off.' }] },
    { key: 'under', name: 'Underfitting', color: 'blue', notes: '7.3', E: 100, cmp: 'train', set: { d: 'spiral', opt: 'adam', lr: 0.03 },
      watch: 'The network is too simple for the shape. Training loss and test loss both stay high, close together.',
      variants: [{ key: 'none', name: 'No hidden layer', set: { h: 'none' }, see: 'Only one straight line: more training does not help.' },
        { key: 'two', name: '2 neurons', set: { h: '2' }, see: 'Two cuts are still too few for the spirals. A lucky start can get far, most do not.' },
        { key: 'fix', name: 'Fix: two layers of 8', set: { h: '8-8' }, see: 'Enough neurons to bend the boundary, so both curves fall.' }] },
    { key: 'over', name: 'Overfitting', color: 'green', notes: '8.1', E: 300, cmp: 'test', set: NOISY,
      watch: 'A large network and only 50 noisy training points. Watch the dashed test loss: it falls, turns and rises while the training loss keeps falling.',
      variants: [{ key: 'big', name: 'Overfits', set: {}, see: 'The boundary bends around single points. The gap between the curves is the overfitting.' },
        { key: 'l2', name: 'Fix: L2 penalty', set: { l2: 0.01 }, see: 'Large weights now cost something, so the boundary stays simple and the test loss stays low.' },
        { key: 'small', name: 'Fix: 2 neurons', set: { h: '2' }, see: 'Too few neurons to follow single points. The training loss stays higher, and the test loss stays low.' }] },
    { key: 'regul', name: 'Regularization', color: 'purple', notes: '8.1', E: 300, cmp: 'test', set: NOISY,
      watch: 'The network that overfits, and three ways to help it without making it smaller. Compare the test losses.',
      variants: [{ key: 'none', name: 'Nothing', set: {}, see: 'The test loss turns after about 20 epochs and keeps rising.' },
        { key: 'drop', name: 'Dropout', set: { drop: 0.3 }, see: 'Neurons are switched off at random during training. The test loss rises later and less.' },
        { key: 'stop', name: 'Early stopping', set: { es: 10 }, see: 'No new lowest test loss for 10 epochs: training stops and goes back to the best network.' },
        { key: 'aug', name: 'Augmentation', set: { au: 0.2 }, see: 'Each point is moved a little every time it is used (the faint marks), so it cannot be learned by heart.' }] },
    { key: 'epochs', name: 'Epochs', color: 'teal', notes: '7.3', set: NOISY,
      watch: 'An epoch is one pass over the training points. Press Play: each version stops by itself after its number of epochs.',
      variants: [{ key: 'few', name: '4 epochs', stop: 4, set: {}, see: 'Too early: both losses are still falling.' },
        { key: 'right', name: '15 epochs', stop: 15, set: {}, see: 'About right: the test loss is near its lowest point. Stopping here is called early stopping.' },
        { key: 'many', name: '300 epochs', stop: 300, set: {}, see: 'Too long: the training loss still falls, but the test loss has been rising for a long time.' }] },
    { key: 'batch', name: 'Batch size', color: 'purple', notes: '7.2', E: 40, cmp: 'train', batch: true, set: { d: 'moons', h: '8', lr: 0.1 },
      watch: 'The same number of epochs with three batch sizes. The thin line is the loss of each batch: the smaller the batch, the more it jumps.',
      variants: [{ key: 'one', name: 'Stochastic (1 point)', set: { bs: 1 }, see: 'One update per point: many noisy steps in every epoch.' },
        { key: 'mini', name: 'Mini-batch (10 points)', set: { bs: 10 }, see: 'The usual compromise: less noise, and still many steps in every epoch.' },
        { key: 'all', name: 'Full batch', set: { bs: 'all' }, see: 'One smooth update per epoch, so after the same number of epochs it has learned the least.' }] },
    { key: 'lr', name: 'Learning rate', color: 'gold', notes: '7.3', E: 60, cmp: 'train', set: { h: '4-4', ws: 1 },
      watch: 'The shape of the loss curve tells you whether the learning rate η fits.',
      variants: [{ key: 'low', name: 'Too small: 0.01', set: { lr: 0.01 }, see: 'The curve is almost flat: the steps are too short to get anywhere.' },
        { key: 'good', name: 'Good: 0.3', set: { lr: 0.3 }, see: 'A steady fall that levels off near 0.' },
        { key: 'high', name: 'Too large: 3', set: { lr: 3 }, see: 'The steps jump over the valley, so the loss leaps up and down.' }] },
    { key: 'vanish', name: 'Vanishing gradients', color: 'orange', notes: '7.4', E: 60, cmp: 'train', set: { h: '8-8-8-8', act: 'sigmoid', lr: 0.3 },
      watch: 'Four hidden layers. Compare the gradient bars: when W¹ is far below W⁵, the first layers hardly learn.',
      variants: [{ key: 'sigmoid', name: 'Vanishes: sigmoid', set: {}, see: 'Slopes of at most 0.25 multiply up, so almost nothing reaches W¹ and the loss stays flat.' },
        { key: 'tanh', name: 'Fix: tanh', set: { act: 'tanh' }, see: 'The slope of tanh reaches 1 in the middle: the bars are level and the loss falls.' },
        { key: 'relu', name: 'Fix: ReLU and He', set: { act: 'relu', init: 'he' }, see: 'Slope 1 for positive sums, with starting weights of the right size.' }] },
    { key: 'explode', name: 'Exploding gradients', color: 'rose', notes: '7.4', E: 80, cmp: 'train', log: true, batch: true, slow: true, set: { task: 'reg', d: 'wave', h: '8-8-8-8', act: 'leaky', init: 'large', lr: 0.03, ws: 13 },
      watch: 'Large starting weights in a deep network. Press Step a few times and watch the ◆ marks: the error grows from layer to layer on its way back.',
      variants: [{ key: 'large', name: 'Explodes', set: {}, see: 'Huge gradients make huge steps, which make larger gradients. Within a few steps the loss is no longer a number.' },
        { key: 'clip', name: 'Fix: clip gradients', set: { cl: 5 }, see: 'A gradient longer than 5 is shortened to 5. The start is still bad, but the steps stay safe and the network learns.' },
        { key: 'he', name: 'Fix: He weights', set: { init: 'he' }, see: 'Starting weights of the right size: the gradients never explode. This repairs the cause.' }] },
    { key: 'init', name: 'Initialization', color: 'slate', notes: '7.5', E: 80, cmp: 'train', set: { h: '8-8-8-8' },
      watch: 'Only the random starting weights differ. Look at the small pictures in the network before you press Play.',
      variants: [{ key: 'zeros', name: 'Zeros', set: { init: 'zeros' }, see: 'All neurons are the same and get no gradient, so nothing is learned.' },
        { key: 'small', name: 'Too small', set: { init: 'small' }, see: 'The signal fades from layer to layer, and the gradients are almost 0.' },
        { key: 'xavier', name: 'Xavier', set: {}, see: 'The signal keeps its size through all layers, and the loss falls.' },
        { key: 'large', name: 'Too large', set: { init: 'large' }, see: 'Hard on/off pictures: most neurons start on the flat ends of tanh. This one still learns, with a rougher path.' }] },
    { key: 'norm', name: 'Normalization', color: 'blue', notes: '7.5', E: 60, cmp: 'train', set: { h: '8-8-8-8', init: 'small', opt: 'adam', lr: 0.003 },
      watch: 'Starting weights that are far too small. Layer normalization rescales the sums of every hidden layer to mean 0 and variance 1.',
      variants: [{ key: 'off', name: 'Without', set: {}, see: 'The signal fades before it reaches the output, and the loss does not move.' },
        { key: 'ln', name: 'Layer normalization', set: { nm: 'layer' }, see: 'Same weights, but every layer passes on a signal of a healthy size, so the network learns.' }] },
    { key: 'opt', name: 'Optimizers', color: 'purple', notes: '7.6', E: 80, cmp: 'train', set: { d: 'spiral', h: '8-8', lr: 0.01 },
      watch: 'Four optimizers with the same start and the same learning rate. Press Compare all to see the four curves together.',
      variants: [{ key: 'sgd', name: 'SGD', set: {}, see: 'The plain step: slow here, because many gradients are small.' },
        { key: 'momentum', name: 'Momentum', set: { opt: 'momentum' }, see: 'Steps in the same direction add up, like a rolling ball.' },
        { key: 'rmsprop', name: 'RMSProp', set: { opt: 'rmsprop' }, see: 'Every weight gets its own step size, from the recent size of its gradients.' },
        { key: 'adam', name: 'Adam', set: { opt: 'adam' }, see: 'Momentum and RMSProp together.' }] },
    { key: 'sched', name: 'Schedules', color: 'gold', notes: '7.7', E: 60, cmp: 'train', log: true, set: { task: 'reg', d: 'wave', h: '8-8', opt: 'adam', lr: 0.1, se: 60 },
      watch: 'A large learning rate is quick at first and restless at the end. A schedule lowers it during 60 epochs (the thin gold line).',
      variants: [{ key: 'none', name: 'Constant', set: {}, see: 'The loss keeps jumping and does not settle.' },
        { key: 'step', name: 'Step decay', set: { sd: 'step' }, see: 'The rate is halved five times, and the curve calms down.' },
        { key: 'cosine', name: 'Cosine', set: { sd: 'cosine' }, see: 'A smooth way down to 1% of the start.' },
        { key: 'warmcos', name: 'Warm-up + cosine', set: { sd: 'warmcos' }, see: 'Short steps first, while the random weights sort themselves out, then a cosine.' }] }
  ];
  const scenario = key => SCENARIOS.find(s => s.key === key) || null;
  // the full settings of one version of a scenario, as link parameters
  const scenarioSet = (s, v) => Object.assign({}, SCN_DEF, s.set, s.variants[v].set);
  // a trainer for link parameters (made-up data only): what the page builds for the same link
  function fromLink(o) {
    const s = Object.assign({}, SCN_DEF, o), D = makeData({ task: s.task, data: s.d, n: +s.n, noise: +s.noise, seed: +s.seed, testFrac: +s.test });
    return trainer({ X: D.X, y: D.y, isTest: D.isTest, task: s.task, feats: s.f.split(','), hidden: s.h === 'none' ? [] : String(s.h).split('-').map(Number), act: s.act, init: s.init, seed: +s.ws, opt: s.opt, lr: +s.lr, batch: s.bs === 'all' ? 1e9 : +s.bs, l2: +s.l2 || 0, drop: +s.drop || 0, norm: s.nm, clip: +s.cl || 0, sched: s.sd, schedE: +s.se, augment: +s.au || 0, patience: +s.es || 0 });
  }
  const paramCount = sizes => { let s = 0; for (let l = 1; l < sizes.length; l++) s += sizes[l] * (sizes[l - 1] + 1); return s; };

  return { FEATURES, FEAT, features, ACTS, LEAK, INITS, initWeights, REG, CLS_DATA, makeData, splitTest, anatomy, contrib, percents, sgdOne, createNet, forward, predict, lossZ, backward, dataLoss, objective, l2Sum, accuracy, r2, dropMasks, batchGrad, OPT_DEF, OPTS, optInit, optStep, layerNorm, layerNormBack, LN_EPS, gradNorm, clipScale, SCHEDS, SCH, lrAt, trainer, neuronTerms, edgeInfo, phases, compile, paramCount, health, SCN_DEF, SCENARIOS, scenario, scenarioSet, fromLink };
});
