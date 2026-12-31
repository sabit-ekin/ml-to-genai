/* Playgrounds · World of neurons: the network the 3-D world shows (pure, no DOM). In node: require this file. In the browser:
   window.PGA.world.

   A plain multi-layer perceptron reads 8 x 8 handwritten digits (vaegan-digits.js: 1,000 training and 200 held-out pictures):
     layer 0        the 64 pixels, brightness in [0, 1]
     layers 1 .. H  hidden neurons: z = w · a(previous layer) + b, a = f(z) with ReLU, tanh or sigmoid
     layer H + 1    ten answers: scores z, probabilities p = softmax(z)
   Loss: cross-entropy. Training: Adam on small batches. Weights sit in flat arrays, W[l][j * nIn + i] = from i to j; W[0] is unused,
   so every array is indexed by the layer it leads INTO. Everything the world draws and every number in its cards comes from
   forward(), backward() and trainer() below. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = node ? factory(require('./pgmath.js'), require('./vaegan-digits.js')) : factory(root.PGM, root.PG_DIGITS);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).world = A;
})(typeof window !== 'undefined' ? window : globalThis, function (M, D) {
  'use strict';
  const { rng } = M, F64 = n => new Float64Array(n);
  const NTRAIN = D.train.n, NTEST = D.test.n, SIDE = D.side, NPIX = SIDE * SIDE;
  const OUT = 10;   // answers

  /* ---------- activations ---------- */
  const sig = z => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
  const ACT = {
    relu: { name: 'ReLU', f: z => (z > 0 ? z : 0), df: z => (z > 0 ? 1 : 0), tex: '\\max(0, z)' },
    tanh: { name: 'tanh', f: Math.tanh, df: z => 1 - Math.tanh(z) ** 2, tex: '\\tanh(z)' },
    sigmoid: { name: 'sigmoid', f: sig, df: z => sig(z) * (1 - sig(z)), tex: '\\sigma(z)' }
  };

  /* ---------- pictures ---------- */
  const cache = {};
  function images(set) {
    if (cache[set]) return cache[set];
    const s = D[set], X = [], y = [];
    for (let i = 0; i < s.n; i++) { X.push(D.image(s, i)); y.push(+s.y[i]); }
    return (cache[set] = { X, y, n: s.n });
  }
  // A drawing as the data set makes its pictures (Alpaydin and Kaynak): crop to the ink, scale it to 32 x 32, count the dark
  // cells of every 4 x 4 block (0 to 16) and divide by 16. ink: Uint8Array of n x n cells, 1 = ink. No ink: null
  function fromDrawing(ink, n) {
    let x0 = n, x1 = -1, y0 = n, y1 = -1;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (ink[y * n + x]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    if (x1 < 0) return null;
    // one scale for both directions, set by the longer side, so a 1 stays thin; centered
    const w = x1 - x0 + 1, h = y1 - y0 + 1, s = Math.max(w, h) / 32, cx = (x0 + x1 + 1) / 2, cy = (y0 + y1 + 1) / 2, out = F64(NPIX), K = 3;
    for (let v = 0; v < 32; v++) for (let u = 0; u < 32; u++) {
      let c = 0;
      for (let q = 0; q < K; q++) for (let p = 0; p < K; p++) { const X = Math.floor(cx + (u + (p + 0.5) / K - 16) * s), Y = Math.floor(cy + (v + (q + 0.5) / K - 16) * s); if (X >= 0 && Y >= 0 && X < n && Y < n) c += ink[Y * n + X]; }
      if (2 * c >= K * K) out[(v >> 2) * 8 + (u >> 2)] += 1 / 16;
    }
    return out;
  }
  // the same picture with random brightness added (spread s) and cut back to [0, 1]
  function noisy(x, s, seed) { if (!s) return Float64Array.from(x); const r = rng(9000 + (seed || 1)); return Float64Array.from(x, v => Math.max(0, Math.min(1, v + s * r.normal()))); }

  /* ---------- the network ---------- */
  const DEF = { hidden: [72, 48, 28], act: 'relu', lr: 0.003, seed: 1, batch: 20 };
  function create(o) {
    o = Object.assign({}, DEF, o);
    const sizes = [NPIX, ...o.hidden, OUT], LAYERS = sizes.length - 1, r = rng(100 + o.seed), W = [null], b = [null];
    for (let l = 1; l <= LAYERS; l++) {
      const a = sizes[l - 1], c = sizes[l], w = F64(a * c);
      // He's spread for ReLU, Glorot's for the others and for the output layer
      const sd = o.act === 'relu' && l < LAYERS ? Math.sqrt(2 / a) : Math.sqrt(2 / (a + c));
      for (let i = 0; i < w.length; i++) w[i] = sd * r.normal();
      W.push(w); b.push(F64(c));
    }
    return { sizes, L: LAYERS, W, b, act: o.act };
  }
  const copy = N => ({ sizes: N.sizes.slice(), L: N.L, W: N.W.map(w => w && w.slice()), b: N.b.map(v => v && v.slice()), act: N.act });
  const nWeights = N => N.W.reduce((s, w) => s + (w ? w.length : 0), 0), nParams = N => nWeights(N) + N.b.reduce((s, v) => s + (v ? v.length : 0), 0);
  const key = (l, j) => l + ':' + j;

  // x → { z, a, p }: z[l][j] the sum of neuron j of layer l, a[l][j] what it sends on (a[0] = x), a[N.L] = p the probabilities.
  // off: a Set of key(l, j): these neurons are silenced, they send 0 whatever they receive
  function forward(N, x, off) {
    const LAYERS = N.L, f = ACT[N.act].f, z = [null], a = [Float64Array.from(x)];
    if (off && off.size) for (let i = 0; i < NPIX; i++) if (off.has(key(0, i))) a[0][i] = 0;
    for (let l = 1; l <= LAYERS; l++) {
      const n = N.sizes[l - 1], m = N.sizes[l], w = N.W[l], A = a[l - 1], Z = F64(m), H = F64(m);
      for (let j = 0; j < m; j++) { let s = N.b[l][j]; for (let i = 0, q = j * n; i < n; i++) s += w[q + i] * A[i]; Z[j] = s; if (l < LAYERS) H[j] = off && off.has(key(l, j)) ? 0 : f(s); }
      if (l === LAYERS) { const p = M.softmax(Array.from(Z)); for (let j = 0; j < m; j++) H[j] = p[j]; }
      z.push(Z); a.push(H);
    }
    return { z, a, p: a[LAYERS], guess: M.argmax(a[LAYERS]) };
  }
  // the loss and its slopes for one picture with the right answer y: d[l][j] = ∂L/∂z of every neuron.
  // The slope for a weight is d[l][j] · a[l-1][i], for a bias d[l][j]
  function backward(N, F, y, off) {
    const LAYERS = N.L, df = ACT[N.act].df, d = Array(LAYERS + 1).fill(null);
    d[LAYERS] = Float64Array.from(F.p, (p, j) => p - (j === y ? 1 : 0));
    for (let l = LAYERS - 1; l >= 1; l--) {
      const n = N.sizes[l], m = N.sizes[l + 1], w = N.W[l + 1], g = F64(n);
      for (let j = 0; j < m; j++) { const v = d[l + 1][j]; for (let i = 0, q = j * n; i < n; i++) g[i] += w[q + i] * v; }
      for (let i = 0; i < n; i++) g[i] = off && off.has(key(l, i)) ? 0 : g[i] * df(F.z[l][i]);
      d[l] = g;
    }
    return { d, loss: -Math.log(Math.max(1e-300, F.p[y])) };
  }

  // the slope of the loss for every pixel, from the blame B of backward(): ∂L/∂x_i = Σ_j w_ji · d_j of layer 1
  function toPixels(N, B) { const g = F64(NPIX), w = N.W[1], d = B.d[1]; for (let j = 0; j < d.length; j++) if (d[j]) for (let i = 0, q = j * NPIX; i < NPIX; i++) g[i] += w[q + i] * d[j]; return g; }

  /* ---------- training: Adam (β₁ 0.9, β₂ 0.999) on small batches; an epoch shows every training picture once ---------- */
  function trainer(o) {
    o = Object.assign({}, DEF, o);
    const N = o.net || create(o), LAYERS = N.L, T = images('train'), r = rng(500 + o.seed), mk = () => ({ W: N.W.map(w => w && F64(w.length)), b: N.b.map(v => v && F64(v.length)) });
    const g = mk(), m = mk(), s = mk(), order = Array.from({ length: T.n }, (_, i) => i), per = Math.ceil(T.n / o.batch);
    const S = { N, o, step: 0, epoch: 0, per, hist: [], last: null };
    r.shuffle(order);
    S.next = () => {
      const k = S.step % per; if (S.step && k === 0) r.shuffle(order);
      const idx = order.slice(k * o.batch, (k + 1) * o.batch); let L = 0, ok = 0;
      for (let l = 1; l <= LAYERS; l++) { g.W[l].fill(0); g.b[l].fill(0); }
      for (const i of idx) {
        const F = forward(N, T.X[i]), B = backward(N, F, T.y[i]); L += B.loss; ok += F.guess === T.y[i];
        for (let l = 1; l <= LAYERS; l++) { const n = N.sizes[l - 1], A = F.a[l - 1], G = g.W[l], d = B.d[l]; for (let j = 0; j < d.length; j++) { const v = d[j]; if (!v) continue; g.b[l][j] += v; for (let i2 = 0, q = j * n; i2 < n; i2++) G[q + i2] += v * A[i2]; } }
      }
      S.step++; S.epoch = S.step / per;
      const c1 = 1 - Math.pow(0.9, S.step), c2 = 1 - Math.pow(0.999, S.step), inv = 1 / idx.length;
      const upd = (w, G, m1, s1) => { for (let i = 0; i < w.length; i++) { const v = G[i] * inv; m1[i] = 0.9 * m1[i] + 0.1 * v; s1[i] = 0.999 * s1[i] + 0.001 * v * v; w[i] -= o.lr * (m1[i] / c1) / (Math.sqrt(s1[i] / c2) + 1e-8); } };
      for (let l = 1; l <= LAYERS; l++) { upd(N.W[l], g.W[l], m.W[l], s.W[l]); upd(N.b[l], g.b[l], m.b[l], s.b[l]); }
      S.last = { loss: L * inv, acc: ok * inv, idx }; S.hist.push(L * inv);
      return S.last;
    };
    S.run = n => { for (let i = 0; i < n; i++) S.next(); return S; };
    return S;
  }
  // share of right answers and mean loss on a set
  function evaluate(N, set, off) {
    const T = images(set); let ok = 0, L = 0; const wrong = [];
    for (let i = 0; i < T.n; i++) { const F = forward(N, T.X[i], off); if (F.guess === T.y[i]) ok++; else wrong.push(i); L -= Math.log(Math.max(1e-300, F.p[T.y[i]])); }
    return { acc: ok / T.n, loss: L / T.n, wrong, n: T.n };
  }

  /* ---------- what one neuron does ---------- */
  // the parts of z[l][j]: one { i, w, a, c = w·a } per input, in the order given by `by` ('size': largest |c| first)
  function parts(N, F, l, j, by) {
    const n = N.sizes[l - 1], w = N.W[l], P = [];
    for (let i = 0; i < n; i++) P.push({ i, w: w[j * n + i], a: F.a[l - 1][i], c: w[j * n + i] * F.a[l - 1][i] });
    if (by !== 'index') P.sort((p, q) => Math.abs(q.c) - Math.abs(p.c) || p.i - q.i);
    return P;
  }
  // where its output goes: { j, w, c } for every neuron of the next layer
  function goes(N, F, l, i) {
    if (l >= N.L) return [];
    const n = N.sizes[l], w = N.W[l + 1], P = [];
    for (let j = 0; j < N.sizes[l + 1]; j++) P.push({ j, w: w[j * n + i], c: w[j * n + i] * F.a[l][i] });
    return P.sort((p, q) => Math.abs(q.c) - Math.abs(p.c) || Math.abs(q.w) - Math.abs(p.w));
  }
  // every hidden neuron's output for every training picture (computed once per trained network): [l] → n pictures × m neurons
  function survey(N) {
    const LAYERS = N.L, T = images('train'), R = N.sizes.map((m, l) => (l ? F64(T.n * m) : null));
    for (let q = 0; q < T.n; q++) { const F = forward(N, T.X[q]); for (let l = 1; l <= LAYERS; l++) R[l].set(F.a[l], q * N.sizes[l]); }
    return {
      best(l, j, k) { const m = N.sizes[l]; return Array.from({ length: T.n }, (_, q) => q).sort((a, b) => R[l][b * m + j] - R[l][a * m + j] || a - b).slice(0, k).map(q => ({ q, a: R[l][q * m + j], y: T.y[q] })); },
      // mean output for each digit
      byDigit(l, j) { const m = N.sizes[l], s = F64(10), c = F64(10); for (let q = 0; q < T.n; q++) { s[T.y[q]] += R[l][q * m + j]; c[T.y[q]]++; } return Array.from(s, (v, k) => v / c[k]); },
      // share of the training pictures for which the neuron sends (almost) nothing
      silent(l, j) { const m = N.sizes[l]; let k = 0; for (let q = 0; q < T.n; q++) if (Math.abs(R[l][q * m + j]) < 1e-9) k++; return k / T.n; }
    };
  }
  // hidden neurons that send 0 for every training picture
  const dead = (N, S) => { S = S || survey(N); const L = []; for (let l = 1; l < N.L; l++) for (let j = 0; j < N.sizes[l]; j++) if (S.silent(l, j) === 1) L.push([l, j]); return L; };
  // how many hidden neurons send (almost) nothing for this picture
  const quiet = (N, F) => { let k = 0; for (let l = 1; l < N.L; l++) for (let j = 0; j < N.sizes[l]; j++) if (Math.abs(F.a[l][j]) < 1e-9) k++; return k; };
  // all hidden neurons, the one whose silence costs the most held-out accuracy first
  function important(N) {
    const L = []; for (let l = 1; l < N.L; l++) for (let j = 0; j < N.sizes[l]; j++) L.push({ l, j, loss: evaluate(N, 'test', new Set([key(l, j)])).loss });
    return L.sort((a, b) => b.loss - a.loss);
  }
  // held-out pictures by how sure the network is: { i, y, guess, p, gap: first minus second probability }
  function ranking(N) {
    const T = images('test');
    return T.X.map((x, i) => { const F = forward(N, x), s = Array.from(F.p).sort((a, b) => b - a); return { i, y: T.y[i], guess: F.guess, p: s[0], gap: s[0] - s[1] }; }).sort((a, b) => a.gap - b.gap || a.i - b.i);
  }

  /* ---------- the route of the guided ride: one pixel → one neuron in every hidden layer → the answer ---------- */
  // it starts from the answer and picks, layer by layer, the neuron that adds the most to the next one
  function route(N, F) {
    const best = (l, j) => { let k = 0, v = -Infinity; const n = N.sizes[l - 1]; for (let i = 0; i < n; i++) { const c = N.W[l][j * n + i] * F.a[l - 1][i]; if (c > v) { v = c; k = i; } } return k; };
    const R = [F.guess]; for (let l = N.L; l >= 1; l--) R.unshift(best(l, R[0]));
    return R;
  }

  return { OUT, NPIX, SIDE, NTRAIN, NTEST, ACT, DEF, sig, images, fromDrawing, noisy, create, copy, nWeights, nParams, key, forward, backward, toPixels, trainer, evaluate, parts, goes, survey, dead, quiet, important, ranking, route };
});
