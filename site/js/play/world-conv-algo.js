/* Playgrounds · World of neurons, the convolutional network (pure, no DOM). In node: require this file. In the browser:
   window.PGA['world-conv'].

   The same 8 x 8 digits as the main world (world-algo.js), read by a small convolutional network:
     x   1 x 8 x 8    the picture
     z1  C1 x 8 x 8   z1[k, r, c] = b1[k] + Σ_u Σ_v w1[k, u, v] · x[r + u - 1, c + v - 1], zero outside the picture; a1 = max(0, z1)
     p1  C1 x 4 x 4   the largest of every 2 x 2 block of a1
     z2  C2 x 4 x 4   the same with filters that are 3 x 3 x C1 weights deep; a2 = max(0, z2)
     p2  C2 x 2 x 2   the largest of every 2 x 2 block of a2
     s   10           ten scores from all numbers of p2, p = softmax(s)
   As in every deep learning library the filter is not flipped. Loss: cross-entropy. Training: Adam on batches of 20, for
   500 steps like the main world, with a learning rate of its own. Arrays are flat: maps [k * n * n + r * n + c], filters w1[k * 9 + u * 3 + v],
   w2[k * C1 * 9 + m * 9 + u * 3 + v], w3[j * nIn + i]. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = node ? factory(require('./pgmath.js'), require('./world-algo.js')) : factory(root.PGM, root.PGA.world);
  if (node) module.exports = A; else (root.PGA = root.PGA || {})['world-conv'] = A;
})(typeof window !== 'undefined' ? window : globalThis, function (M, D) {
  'use strict';
  const { rng } = M, F64 = n => new Float64Array(n), S = 8, K = 3;
  const DEF = { c1: 6, c2: 12, lr: 0.01, seed: 1, batch: 20 }, STEPS = 500;

  function create(o) {
    o = Object.assign({}, DEF, o);
    const { c1, c2 } = o, r = rng(300 + o.seed), fill = (n, sd) => { const w = F64(n); for (let i = 0; i < n; i++) w[i] = sd * r.normal(); return w; };
    const nIn = c2 * 4;
    return { c1, c2, nIn, w1: fill(c1 * 9, Math.sqrt(2 / 9)), b1: F64(c1), w2: fill(c2 * c1 * 9, Math.sqrt(2 / (9 * c1))), b2: F64(c2), w3: fill(10 * nIn, Math.sqrt(2 / (nIn + 10))), b3: F64(10) };
  }
  const KEYS = ['w1', 'b1', 'w2', 'b2', 'w3', 'b3'];
  const copy = N => Object.assign({}, N, ...KEYS.map(k => ({ [k]: N[k].slice() })));
  const nParams = N => KEYS.reduce((s, k) => s + N[k].length, 0);

  // m maps of n x n → k maps of n x n (3 x 3 filters, a rim of zeros around the maps)
  function conv(x, m, n, w, b, k) {
    const y = F64(k * n * n);
    for (let q = 0; q < k; q++) for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      let s = b[q];
      for (let i = 0; i < m; i++) for (let u = 0; u < 3; u++) { const R = r + u - 1; if (R < 0 || R >= n) continue; for (let v = 0; v < 3; v++) { const C = c + v - 1; if (C >= 0 && C < n) s += w[(q * m + i) * 9 + u * 3 + v] * x[(i * n + R) * n + C]; } }
      y[(q * n + r) * n + c] = s;
    }
    return y;
  }
  const relu = z => z.map(v => (v > 0 ? v : 0));
  // the largest of every 2 x 2 block, and where it stood
  function pool(a, k, n) {
    const h = n / 2, y = F64(k * h * h), at = new Int32Array(k * h * h);
    for (let q = 0; q < k; q++) for (let r = 0; r < h; r++) for (let c = 0; c < h; c++) { let b = -Infinity, w = 0; for (let u = 0; u < 2; u++) for (let v = 0; v < 2; v++) { const i = (q * n + 2 * r + u) * n + 2 * c + v; if (a[i] > b) { b = a[i]; w = i; } } const o = (q * h + r) * h + c; y[o] = b; at[o] = w; }
    return { y, at };
  }
  function forward(N, x) {
    const z1 = conv(x, 1, S, N.w1, N.b1, N.c1), a1 = relu(z1), q1 = pool(a1, N.c1, S), z2 = conv(q1.y, N.c1, S / 2, N.w2, N.b2, N.c2), a2 = relu(z2), q2 = pool(a2, N.c2, S / 2), s = F64(10);
    for (let j = 0; j < 10; j++) { let t = N.b3[j]; for (let i = 0; i < N.nIn; i++) t += N.w3[j * N.nIn + i] * q2.y[i]; s[j] = t; }
    const p = Float64Array.from(M.softmax(Array.from(s)));
    return { x, z1, a1, p1: q1.y, at1: q1.at, z2, a2, p2: q2.y, at2: q2.at, s, p, guess: M.argmax(p) };
  }
  // the slopes of the loss for one picture with the right answer y, added to g (the same arrays as the network)
  function backward(N, F, y, g) {
    const { c1, c2, nIn } = N, d3 = F64(10), dp2 = F64(nIn), n2 = S / 2;
    for (let j = 0; j < 10; j++) { const d = F.p[j] - (j === y ? 1 : 0); d3[j] = d; g.b3[j] += d; for (let i = 0; i < nIn; i++) { g.w3[j * nIn + i] += d * F.p2[i]; dp2[i] += d * N.w3[j * nIn + i]; } }
    const back = (dy, at, z, x, m, n, w, gw, gb, k) => {   // through one pooling, one ReLU and one convolution
      const dz = F64(z.length), dx = F64(m * n * n); dy.forEach((v, i) => { if (z[at[i]] > 0) dz[at[i]] += v; });
      for (let q = 0; q < k; q++) for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
        const d = dz[(q * n + r) * n + c]; if (!d) continue; gb[q] += d;
        for (let i = 0; i < m; i++) for (let u = 0; u < 3; u++) { const R = r + u - 1; if (R < 0 || R >= n) continue; for (let v = 0; v < 3; v++) { const C = c + v - 1; if (C < 0 || C >= n) continue; const e = (q * m + i) * 9 + u * 3 + v, f = (i * n + R) * n + C; gw[e] += d * x[f]; dx[f] += d * w[e]; } }
      }
      return dx;
    };
    const dp1 = back(dp2, F.at2, F.z2, F.p1, c1, n2, N.w2, g.w2, g.b2, c2); back(dp1, F.at1, F.z1, F.x, 1, S, N.w1, g.w1, g.b1, c1);
    return -Math.log(Math.max(1e-300, F.p[y]));
  }
  const zeros = N => { const g = {}; KEYS.forEach(k => { g[k] = F64(N[k].length); }); return g; };

  function trainer(o) {
    o = Object.assign({}, DEF, o);
    const N = o.net || create(o), T = D.images('train'), r = rng(500 + o.seed), g = zeros(N), m = zeros(N), s = zeros(N), order = Array.from({ length: T.n }, (_, i) => i), per = Math.ceil(T.n / o.batch);
    const Q = { N, o, step: 0, per, hist: [], last: null }; r.shuffle(order);
    Q.next = () => {
      const k = Q.step % per; if (Q.step && k === 0) r.shuffle(order); const idx = order.slice(k * o.batch, (k + 1) * o.batch); let L = 0, ok = 0; KEYS.forEach(q => g[q].fill(0));
      for (const i of idx) { const F = forward(N, T.X[i]); L += backward(N, F, T.y[i], g); ok += F.guess === T.y[i]; }
      Q.step++; const c1 = 1 - Math.pow(0.9, Q.step), c2 = 1 - Math.pow(0.999, Q.step), inv = 1 / idx.length;
      KEYS.forEach(q => { const w = N[q], G = g[q], m1 = m[q], s1 = s[q]; for (let i = 0; i < w.length; i++) { const v = G[i] * inv; m1[i] = 0.9 * m1[i] + 0.1 * v; s1[i] = 0.999 * s1[i] + 0.001 * v * v; w[i] -= o.lr * (m1[i] / c1) / (Math.sqrt(s1[i] / c2) + 1e-8); } });
      Q.last = { loss: L * inv, acc: ok * inv, idx }; Q.hist.push(L * inv); return Q.last;
    };
    Q.run = n => { for (let i = 0; i < n; i++) Q.next(); return Q; };
    return Q;
  }

  // the picture moved by dx columns and dy rows; what leaves the frame is lost, the new cells are empty
  function shift(x, dx, dy) { const o = F64(S * S); for (let r = 0; r < S; r++) for (let c = 0; c < S; c++) { const R = r - dy, C = c - dx; if (R >= 0 && R < S && C >= 0 && C < S) o[r * S + c] = x[R * S + C]; } return o; }
  const MOVES = [[-1, 0], [1, 0], [0, -1], [0, 1]];
  // share of the held-out pictures that read(x) → digit gets right: as they are, and moved by one pixel (mean of the four directions)
  function moved(read) {
    const T = D.images('test'); let a = 0, b = 0;
    T.X.forEach((x, i) => { a += read(x) === T.y[i]; MOVES.forEach(([dx, dy]) => { b += read(shift(x, dx, dy)) === T.y[i]; }); });
    return { still: a / T.n, moved: b / (4 * T.n), n: T.n };
  }
  const evaluate = (N, set) => { const T = D.images(set || 'test'); let k = 0; T.X.forEach((x, i) => { k += forward(N, x).guess === T.y[i]; }); return k / T.n; };

  // the nine products behind one tile of the first maps: { w, x, c, r, q } (r, q: the pixel, or out: beyond the rim), their sum, the bias
  function nine(N, x, k, r, c) {
    const P = []; let s = 0;
    for (let u = 0; u < 3; u++) for (let v = 0; v < 3; v++) { const R = r + u - 1, C = c + v - 1, out = R < 0 || C < 0 || R >= S || C >= S, w = N.w1[k * 9 + u * 3 + v], a = out ? 0 : x[R * S + C]; P.push({ w, x: a, c: w * a, r: R, q: C, out }); s += w * a; }
    return { P, sum: s, b: N.b1[k], z: s + N.b1[k], a: Math.max(0, s + N.b1[k]) };
  }
  // the region { r0, r1, c0, c1 } of each layer before it that one tile (r, c) of layer 'a1' | 'p1' | 'a2' | 'p2' can see
  function field(layer, r, c) {
    const o = {}; let b = { r0: r, r1: r, c0: c, c1: c }; const cut = (q, n) => ({ r0: Math.max(0, q.r0), r1: Math.min(n - 1, q.r1), c0: Math.max(0, q.c0), c1: Math.min(n - 1, q.c1) });
    const big = q => ({ r0: 2 * q.r0, r1: 2 * q.r1 + 1, c0: 2 * q.c0, c1: 2 * q.c1 + 1 }), rim = q => ({ r0: q.r0 - 1, r1: q.r1 + 1, c0: q.c0 - 1, c1: q.c1 + 1 });
    if (layer === 'p2') { b = big(b); o.a2 = b; layer = 'a2'; } if (layer === 'a2') { b = cut(rim(b), 4); o.p1 = b; layer = 'p1'; } if (layer === 'p1') { b = big(b); o.a1 = b; } o.x = cut(rim(b), 8);
    return o;
  }
  return { S, K, DEF, STEPS, KEYS, create, copy, nParams, zeros, conv, pool, forward, backward, trainer, shift, MOVES, moved, evaluate, nine, field };
});
