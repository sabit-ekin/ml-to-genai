/* Playgrounds · Sequence models lab: the algorithms (pure, no DOM). Browser: window.PGA.sequence; node: module.exports.
   Three recurrent cells with the names and equations of section 9.2, their backpropagation through time, global-norm
   clipping, Adam and plain gradient descent, and the two tasks of the lab.

   Every cell is a set of rows [weights on h_(t-1) | weights on x_t | bias], one row per hidden unit and block:
     rnn   h_t = tanh(W_h h_(t-1) + W_x x_t + b)                                             block h
     lstm  f, i, o = σ(W [h_(t-1), x_t] + b),  g = tanh(W_g [h_(t-1), x_t] + b_g)            blocks f, i, g, o
           c_t = f ⊙ c_(t-1) + i ⊙ g,   h_t = o ⊙ tanh(c_t)
     gru   z, r = σ(W [h_(t-1), x_t] + b),  n = tanh(W_n [r ⊙ h_(t-1), x_t] + b_n)           blocks z, r, n
           h_t = z ⊙ h_(t-1) + (1 − z) ⊙ n        (reset gate before the matrix product, as in 9.2)
   The output layer is one row [v | bias] per output: a logit (Part A) or the next value (Part C).
   All numbers of a net sit in one Float64Array net.p, so clipping, the optimizers and the tests see one long vector. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./pgmath.js'));
  else { root.PGA = root.PGA || {}; root.PGA.sequence = factory(root.PGM); }
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  /* ---------- exp and tanh from +, −, × and ÷ only ----------
     Math.exp and Math.tanh may differ in the last bit from one browser to the next, and an exploding run turns that bit
     into another outcome. These give the same bits everywhere, so a link and a seed always show the same run. */
  const LN2H = 0.693147180369123816490, LN2L = 1.90821492927058770002e-10, INV = Float64Array.from({ length: 15 }, (_, i) => 1 / i), P2 = new Float64Array(2200);
  P2[1100] = 1; for (let i = 1; i < 1100; i++) { P2[1100 + i] = P2[1099 + i] * 2; P2[1100 - i] = P2[1101 - i] / 2; }   // 2^i at 1100 + i
  const em1 = r => { let s = 1; for (let i = 14; i > 1; i--) s = 1 + r * INV[i] * s; return r * s; };   // e^r − 1 for |r| ≤ 0.35
  function exp(x) { if (!(x > -745)) return x !== x ? x : 0; if (x > 709.7) return Infinity; const k = Math.floor(x / 0.6931471805599453 + 0.5); return (1 + em1(x - k * LN2H - k * LN2L)) * P2[1100 + k]; }
  function tanh(x) { const a = x < 0 ? -x : x; if (a !== a) return a; if (a > 22) return x < 0 ? -1 : 1; const e = a < 0.17 ? em1(2 * a) : exp(2 * a) - 1, v = e / (e + 2); return x < 0 ? -v : v; }
  const sig = z => { if (z >= 0) return 1 / (1 + exp(-z)); const e = exp(z); return e / (1 + e); };
  const CELLS = { rnn: { name: 'RNN', long: 'plain recurrent neural network', blocks: ['h'] }, lstm: { name: 'LSTM', long: 'long short-term memory', blocks: ['f', 'i', 'g', 'o'] }, gru: { name: 'GRU', long: 'gated recurrent unit', blocks: ['z', 'r', 'n'] } };

  /* ---------- a net: one cell and its output layer ---------- */
  // o: { cell, nx, nh, ny, act ('tanh' or 'linear', rnn only) }
  function shape(o) {
    const cell = CELLS[o.cell] ? o.cell : 'rnn', nx = o.nx || 1, nh = o.nh || 8, ny = o.ny || 1, w = nh + nx + 1, off = {};
    let n = 0; CELLS[cell].blocks.forEach(b => { off[b] = n; n += nh * w; }); off.y = n; n += ny * (nh + 1);
    return { cell, nx, nh, ny, w, off, n, act: o.act || 'tanh', p: new Float64Array(n) };
  }
  // weights uniform in ±1/√n_h, biases 0, except the bias of the gate that keeps the state (f of the LSTM, z of the
  //   GRU), which starts at o.fb (1). o.gain multiplies the recurrent weights: the "large recurrent weights" switch
  function init(o) {
    const net = shape(o), r = M.rng(o.seed || 1), a = 1 / Math.sqrt(net.nh), gain = o.gain == null ? 1 : o.gain, fb = o.fb == null ? 1 : o.fb;
    // the output layer first: with the same seed and size, A and B start from the same output layer
    for (let k = 0; k < net.ny; k++) for (let j = 0; j < net.nh; j++) net.p[net.off.y + k * (net.nh + 1) + j] = a * (2 * r() - 1);
    CELLS[net.cell].blocks.forEach(b => {
      for (let j = 0; j < net.nh; j++) {
        const q = net.off[b] + j * net.w;
        for (let k = 0; k < net.nh; k++) net.p[q + k] = gain * a * (2 * r() - 1);
        for (let k = 0; k < net.nx; k++) net.p[q + net.nh + k] = a * (2 * r() - 1);
        net.p[q + net.w - 1] = b === 'f' || b === 'z' ? fb : 0;
      }
    });
    return net;
  }
  // one row of a block, split into its parts (for the Inspector and the tests)
  function row(net, b, j) { const q = net.off[b] + j * (b === 'y' ? net.nh + 1 : net.w); return { wh: Array.from(net.p.subarray(q, q + net.nh)), wx: b === 'y' ? [] : Array.from(net.p.subarray(q + net.nh, q + net.nh + net.nx)), b: net.p[q + (b === 'y' ? net.nh : net.w - 1)] }; }

  /* ---------- forward: one sequence, every state kept ---------- */
  function space(net, T) {
    const S = { T, x: null, h: new Float64Array((T + 1) * net.nh), y: new Float64Array(T * net.ny), gh: new Float64Array((T + 1) * net.nh) };
    if (net.cell === 'lstm') { S.c = new Float64Array((T + 1) * net.nh); S.gc = new Float64Array((T + 1) * net.nh); }
    CELLS[net.cell].blocks.forEach(b => { if (b !== 'h') S[b] = new Float64Array((T + 1) * net.nh); });
    S.d = {}; CELLS[net.cell].blocks.forEach(b => (S.d[b] = new Float64Array((T + 1) * net.nh)));
    return S;
  }
  // rows are indexed by t = 0..T (t = 0 is the start state, zeros unless given); x_t is x[(t − 1) n_x ...], y_t is y[(t − 1) n_y ...]
  function step(net, S, t) {
    const { p, nh, nx, w, off } = net, h = S.h, x = S.x, u = (t - 1) * nh, v = t * nh, xo = (t - 1) * nx;
    const lin = (b, j) => { let q = off[b] + j * w, s = p[q + w - 1]; for (let k = 0; k < nh; k++) s += p[q + k] * h[u + k]; for (let k = 0; k < nx; k++) s += p[q + nh + k] * x[xo + k]; return s; };
    if (net.cell === 'rnn') { for (let j = 0; j < nh; j++) { const z = lin('h', j); h[v + j] = net.act === 'linear' ? z : tanh(z); } }
    else if (net.cell === 'lstm') {
      for (let j = 0; j < nh; j++) {
        const f = (S.f[v + j] = sig(lin('f', j))), i = (S.i[v + j] = sig(lin('i', j))), g = (S.g[v + j] = tanh(lin('g', j))), o = (S.o[v + j] = sig(lin('o', j)));
        const c = (S.c[v + j] = f * S.c[u + j] + i * g); h[v + j] = o * tanh(c);
      }
    } else {
      for (let j = 0; j < nh; j++) { S.z[v + j] = sig(lin('z', j)); S.r[v + j] = sig(lin('r', j)); }
      for (let j = 0; j < nh; j++) {
        let q = off.n + j * w, s = p[q + w - 1]; for (let k = 0; k < nh; k++) s += p[q + k] * S.r[v + k] * h[u + k]; for (let k = 0; k < nx; k++) s += p[q + nh + k] * x[xo + k];
        S.n[v + j] = tanh(s);
      }
      for (let j = 0; j < nh; j++) h[v + j] = S.z[v + j] * h[u + j] + (1 - S.z[v + j]) * S.n[v + j];
    }
    out(net, S, t);
  }
  function out(net, S, t) { const { p, nh, ny, off } = net, v = t * nh; for (let k = 0; k < ny; k++) { const q = off.y + k * (nh + 1); let s = p[q + nh]; for (let j = 0; j < nh; j++) s += p[q + j] * S.h[v + j]; S.y[(t - 1) * ny + k] = s; } }
  function forward(net, x, T, S, h0, c0) {
    S = S || space(net, T); S.x = x;
    for (let j = 0; j < net.nh; j++) { S.h[j] = h0 ? h0[j] : 0; if (S.c) S.c[j] = c0 ? c0[j] : 0; }
    for (let t = 1; t <= T; t++) step(net, S, t);
    return S;
  }

  /* ---------- backward: backpropagation through time ----------
     dy[(t − 1) n_y + k] = ∂ℓ/∂(output k at step t). Adds the parameter gradient to G and leaves in S
       gh[t] = ∂ℓ/∂h_t   (its own output, plus everything that comes back from step t + 1)
       gc[t] = ∂ℓ/∂c_t   (LSTM: through h_t and through c_(t+1))
       d[block][t]       the error signal at the input of each block's σ or tanh */
  function backward(net, S, dy, G) {
    const { p, nh, nx, ny, w, off } = net, T = S.T, h = S.h, x = S.x, gh = S.gh, gc = S.gc, D = S.d;
    gh.fill(0); if (gc) gc.fill(0);
    const back = new Float64Array(nh);
    for (let t = T; t >= 1; t--) {
      const u = (t - 1) * nh, v = t * nh, xo = (t - 1) * nx;
      for (let k = 0; k < ny; k++) { const e = dy[(t - 1) * ny + k]; if (e === 0) continue; const q = off.y + k * (nh + 1); for (let j = 0; j < nh; j++) { gh[v + j] += p[q + j] * e; G[q + j] += e * h[v + j]; } G[q + nh] += e; }
      const send = (b, inR) => {   // error at the block's input → its weights, and back to h_(t-1)
        const d = D[b];
        if (inR) back.fill(0);
        for (let j = 0; j < nh; j++) {
          const e = d[v + j], q = off[b] + j * w; if (e === 0) continue;
          for (let k = 0; k < nh; k++) { if (inR) { G[q + k] += e * S.r[v + k] * h[u + k]; back[k] += p[q + k] * e; } else { G[q + k] += e * h[u + k]; gh[u + k] += p[q + k] * e; } }
          for (let k = 0; k < nx; k++) G[q + nh + k] += e * x[xo + k];
          G[q + w - 1] += e;
        }
      };
      if (net.cell === 'rnn') { for (let j = 0; j < nh; j++) D.h[v + j] = gh[v + j] * (net.act === 'linear' ? 1 : 1 - h[v + j] * h[v + j]); send('h'); }
      else if (net.cell === 'lstm') {
        for (let j = 0; j < nh; j++) {
          const a = v + j, th = tanh(S.c[a]), g = gh[a];
          gc[a] += g * S.o[a] * (1 - th * th);
          const c = gc[a];
          D.f[a] = c * S.c[u + j] * S.f[a] * (1 - S.f[a]); D.i[a] = c * S.g[a] * S.i[a] * (1 - S.i[a]); D.g[a] = c * S.i[a] * (1 - S.g[a] * S.g[a]); D.o[a] = g * th * S.o[a] * (1 - S.o[a]);
          gc[u + j] += c * S.f[a];
        }
        send('f'); send('i'); send('g'); send('o');
      } else {
        for (let j = 0; j < nh; j++) { const a = v + j; D.n[a] = gh[a] * (1 - S.z[a]) * (1 - S.n[a] * S.n[a]); D.z[a] = gh[a] * (h[u + j] - S.n[a]) * S.z[a] * (1 - S.z[a]); }
        send('n', true);
        for (let j = 0; j < nh; j++) { const a = v + j; D.r[a] = back[j] * h[u + j] * S.r[a] * (1 - S.r[a]); gh[u + j] += gh[a] * S.z[a] + back[j] * S.r[a]; }
        send('z'); send('r');
      }
    }
    return G;
  }
  const normAt = (a, t, nh) => { let s = 0; for (let j = 0; j < nh; j++) s += a[t * nh + j] * a[t * nh + j]; return Math.sqrt(s); };

  /* ---------- clipping and the optimizers ---------- */
  const norm = g => { let s = 0; for (let i = 0; i < g.length; i++) s += g[i] * g[i]; return Math.sqrt(s); };
  // g ← g · min(1, C/‖g‖), in place; returns the norm before clipping
  function clip(g, C) { const n = norm(g); if (n > C) { const k = C / n; for (let i = 0; i < g.length; i++) g[i] *= k; } return n; }
  const optInit = n => ({ m: new Float64Array(n), v: new Float64Array(n), t: 0, q1: 1, q2: 1 });   // q1, q2: β₁ᵗ and β₂ᵗ
  function adam(p, g, o, lr, b1, b2, eps) {
    b1 = b1 == null ? 0.9 : b1; b2 = b2 == null ? 0.999 : b2; eps = eps == null ? 1e-8 : eps; o.t++;
    const c1 = 1 - (o.q1 *= b1), c2 = 1 - (o.q2 *= b2);
    for (let i = 0; i < p.length; i++) { o.m[i] = b1 * o.m[i] + (1 - b1) * g[i]; o.v[i] = b2 * o.v[i] + (1 - b2) * g[i] * g[i]; p[i] -= lr * (o.m[i] / c1) / (Math.sqrt(o.v[i] / c2) + eps); }
  }
  function sgd(p, g, lr) { for (let i = 0; i < p.length; i++) p[i] -= lr * g[i]; }

  /* ---------- Part A: remember the first symbol ----------
     x_1 = +1 or −1 decides the answer (1 or 0); x_2 ... x_T are distractors, uniform in [−s, s]. */
  function firstBatch(T, B, s, seed) {
    const r = M.rng(seed), X = new Float64Array(B * T), y = new Float64Array(B);
    for (let b = 0; b < B; b++) { y[b] = r() < 0.5 ? 0 : 1; X[b * T] = y[b] ? 1 : -1; for (let t = 1; t < T; t++) X[b * T + t] = s * (2 * r() - 1); }
    return { X, y, T, B };
  }
  const bce = (z, y) => Math.max(z, 0) - z * y + Math.log1p(Math.exp(-Math.abs(z)));
  // one batch: mean loss, share right and, when G is given, the gradient of the mean loss
  function firstLoss(net, D, G, S) {
    const { X, y, T, B } = D; S = S || space(net, T);
    let L = 0, ok = 0; const dy = G ? new Float64Array(T * net.ny) : null;
    for (let b = 0; b < B; b++) {
      forward(net, X.subarray(b * T, (b + 1) * T), T, S);
      const z = S.y[T - 1]; L += bce(z, y[b]) / B; if ((z > 0 ? 1 : 0) === y[b]) ok++;
      if (G) { dy[T - 1] = (sig(z) - y[b]) / B; backward(net, S, dy, G); }
    }
    return { loss: L, acc: ok / B };
  }
  // for every step t: the mean over the sequences of D of ‖∂ℓ/∂h_t‖ (and ‖∂ℓ/∂c_t‖), ℓ = the loss of that one sequence;
  //   index 0 is step 1. Raw: nothing is clipped here
  function gradByStep(net, D, S) {
    const { X, y, T, B } = D, G = new Float64Array(net.n), dy = new Float64Array(T); S = S || space(net, T);
    const h = new Array(T).fill(0), c = net.cell === 'lstm' ? new Array(T).fill(0) : null;
    for (let b = 0; b < B; b++) {
      forward(net, X.subarray(b * T, (b + 1) * T), T, S); dy[T - 1] = sig(S.y[T - 1]) - y[b]; backward(net, S, dy, G);
      for (let t = 1; t <= T; t++) { h[t - 1] += normAt(S.gh, t, net.nh) / B; if (c) c[t - 1] += normAt(S.gc, t, net.nh) / B; }
    }
    return { h, c };
  }

  /* ---------- Part C: forecast the next value ----------
     The net reads z_1 ... z_t and its output at step t is the forecast of z_(t+1); the loss is the mean squared error over
     the window. Values are scaled with the mean and standard deviation of the training part only. */
  const WAVES = { sine: 'Noisy sine, period 20', two: 'Two sines, periods 20 and 7', steps: 'Noisy square wave, period 24' };
  function wave(kind, n, noise, seed) {
    const r = M.rng(seed), f = t => (kind === 'two' ? Math.sin(2 * Math.PI * t / 20) + 0.6 * Math.sin(2 * Math.PI * t / 7 + 1) : kind === 'steps' ? (Math.floor(t / 12) % 2 ? -1 : 1) : Math.sin(2 * Math.PI * t / 20));
    const clean = [], v = []; for (let t = 0; t < n; t++) { clean.push(f(t)); v.push(clean[t] + noise * r.normal()); }
    return { v, clean };
  }
  function scaler(train) { const m = train.reduce((s, q) => s + q, 0) / train.length, sd = Math.sqrt(train.reduce((s, q) => s + (q - m) ** 2, 0) / train.length) || 1; return { m, sd, to: q => (q - m) / sd, from: z => m + sd * z }; }
  // the first `share` of the series trains, the rest tests; nothing of the test part is used before it is forecast
  function prepare(v, share) {
    const nt = Math.round((share || 0.7) * v.length), sc = scaler(v.slice(0, nt)), z = Float64Array.from(v, sc.to);
    return { v, z, nt, n: v.length, sc };
  }
  // B windows of L inputs from the training part; the last target is inside it too
  function windows(P, L, B, seed) {
    if (P.nt - L < 1) throw new Error('the training part is shorter than one window');
    const r = M.rng(seed), at = []; for (let b = 0; b < B; b++) at.push(r.int(P.nt - L));
    return { at, L, B };
  }
  function waveLoss(net, P, W, G, S) {
    const { at, L, B } = W; S = S || space(net, L); let E = 0; const dy = new Float64Array(L);
    for (const a of at) {
      forward(net, P.z.subarray(a, a + L), L, S);
      for (let t = 0; t < L; t++) { const e = S.y[t] - P.z[a + t + 1]; E += e * e / (L * B); dy[t] = 2 * e / (L * B); }
      if (G) backward(net, S, dy, G);
    }
    return E;
  }
  // forecasts one step ahead: pred[t] is the forecast of z[t] made from z[0..t−1] (pred[0] is not defined)
  function oneStep(net, P) {
    const S = forward(net, P.z, P.n), pred = new Array(P.n).fill(NaN); for (let t = 1; t < P.n; t++) pred[t] = S.y[t - 1];
    return { pred, S };
  }
  // free-running: the state after z[0..o−1] (kept in S), then H forecasts, each fed back as the next input
  function freeRun(net, S, o, H) {
    const nh = net.nh, out = []; let q = S.y[o - 1];
    const R = space(net, H); R.x = new Float64Array(H);
    for (let j = 0; j < nh; j++) { R.h[j] = S.h[o * nh + j]; if (R.c) R.c[j] = S.c[o * nh + j]; }
    out.push(q);
    for (let k = 1; k < H; k++) { R.x[k - 1] = q; step(net, R, k); q = R.y[k - 1]; out.push(q); }
    return out;
  }
  // mean absolute error (own units) of the free-running forecasts at horizon 1..H, over every origin of the test part
  //   that has the value; the "last value" baseline repeats z[o−1]
  function byHorizon(net, P, S, H) {
    const m = new Array(H).fill(0), nv = new Array(H).fill(0), k = new Array(H).fill(0);
    for (let o = P.nt; o < P.n; o++) {
      const h = Math.min(H, P.n - o), f = net ? freeRun(net, S, o, h) : null;
      for (let q = 0; q < h; q++) { if (f) m[q] += Math.abs(f[q] - P.z[o + q]) * P.sc.sd; nv[q] += Math.abs(P.z[o - 1] - P.z[o + q]) * P.sc.sd; k[q]++; }
    }
    return { model: m.map((s, q) => s / k[q]), naive: nv.map((s, q) => s / k[q]), k };
  }

  // mean absolute error of the one-step forecasts over the test part, and of repeating the last value
  function oneStepError(P, pred) { let m = 0, nv = 0; for (let t = P.nt; t < P.n; t++) { m += Math.abs(pred[t] - P.z[t]); nv += Math.abs(P.z[t - 1] - P.z[t]); } const k = P.sc.sd / (P.n - P.nt); return { model: m * k, naive: nv * k }; }
  // your own series: a clear message when it cannot be used, else prepare() plus the window length L and the horizon H
  const MIN_ROWS = 40;
  function own(v, share) {
    if (v.some(q => typeof q !== 'number' || !isFinite(q))) return { error: 'Some values are not numbers. The series needs one number in every row.' };
    if (v.length < MIN_ROWS) return { error: `The series has ${v.length} usable values; this lab needs at least ${MIN_ROWS}, since the first 70% train and the rest test.` };
    const nt = Math.round((share || 0.7) * v.length), tr = v.slice(0, nt), lo = Math.min(...tr), hi = Math.max(...tr);
    if (!(hi - lo > 1e-12 * Math.max(1, Math.abs(hi)))) return { error: 'The first 70% of the series is one constant value, so there is nothing to learn from it.' };
    return sizes(prepare(v, share));
  }
  function sizes(P) { P.L = Math.min(30, Math.floor(P.nt / 2)); P.H = Math.min(30, P.n - P.nt); return P; }
  // two made-up tables: a daily cycle, and a random walk, where the last value is the best forecast there is
  function sample(kind) {
    const r = M.rng(kind === 'walk' ? 12 : 21), v = []; let w = 50;
    for (let t = 0; t < 240; t++) { if (kind === 'walk') { w += 1.5 * r.normal(); v.push(+w.toFixed(2)); } else v.push(+(62 + 18 * Math.sin(2 * Math.PI * (t - 8) / 24) + 6 * Math.sin(4 * Math.PI * (t - 3) / 24) + 3 * r.normal()).toFixed(1)); }
    return v;
  }
  const csv = kind => (kind === 'walk' ? 'day,price\n' : 'hour,load_kW\n') + sample(kind).map((q, i) => `${i + 1},${q}`).join('\n') + '\n';

  /* ---------- Part B: inside a cell ---------- */
  // every term of the sum at the input of block b (or of the output layer, b = 'y') of unit j at step t, its sum z and
  //   the value after the activation. In the candidate of the GRU, h_(t-1) is first multiplied by the reset gate
  function terms(net, S, t, b, j) {
    const R = row(net, b, j), out = [], u = (b === 'y' ? t : t - 1) * net.nh;
    R.wh.forEach((w, k) => { const v = S.h[u + k] * (b === 'n' ? S.r[t * net.nh + k] : 1); out.push({ from: 'h', k, w, v, p: w * v }); });
    R.wx.forEach((w, k) => { const v = S.x[(t - 1) * net.nx + k]; out.push({ from: 'x', k, w, v, p: w * v }); });
    const z = out.reduce((s, q) => s + q.p, R.b);
    return { terms: out, b: R.b, z, a: b === 'y' ? z : b === 'h' ? (net.act === 'linear' ? z : tanh(z)) : b === 'g' || b === 'n' ? tanh(z) : sig(z) };
  }
  // hand-set cells with one unit and two inputs, a value v and a write flag w: the gated cells store v where w = 1 and
  //   keep it afterwards (gates near 0 or 1); the plain RNN has no gate, so every value pushes its state
  function hand(cell) {
    const net = shape({ cell, nx: 2, nh: 1, ny: 1 }), set = (b, wh, wv, ww, bias) => net.p.set([wh, wv, ww, bias], net.off[b]);
    if (net.cell === 'rnn') set('h', 1.5, 1, 0, 0);
    else if (net.cell === 'lstm') { set('f', 0, 0, -10, 5); set('i', 0, 0, 10, -5); set('g', 0, 1.5, 0, 0); set('o', 0, 0, 0, 4); }
    else { set('z', 0, 0, -10, 5); set('r', 0, 0, 0, -4); set('n', 1, 1.5, 0, 0); }
    net.p.set([1, 0], net.off.y);
    return net;
  }
  const HAND_V = [0.8, -0.3, 0.5, -0.6, 0.2, 0.4, -0.9, 0.3, 0.7, -0.2, 0.5, -0.4], HAND_W = [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0];
  const handSeq = () => { const x = new Float64Array(24); HAND_V.forEach((v, t) => { x[2 * t] = v; x[2 * t + 1] = HAND_W[t]; }); return { x, T: 12 }; };

  /* ---------- the settings the page opens with (the tests check the claims at exactly these) ---------- */
  const DEF = {
    van: { ca: 'rnn', cb: 'lstm', T: 30, nh: 8, s: 1, B: 32, opt: 'adam', lr: 0.003, gain: 1, fb: 1, ka: 1, kb: 1, C: 1, seed: 2 },   // vanishing: RNN against LSTM
    exp: { ca: 'rnn', cb: 'rnn', T: 30, nh: 8, s: 1, B: 32, opt: 'sgd', lr: 0.1, gain: 5, fb: 1, ka: 0, kb: 1, C: 1, seed: 2 },       // exploding: the same RNN without and with clipping
    wave: { ca: 'rnn', cb: 'lstm', nh: 8, B: 16, opt: 'adam', lr: 0.01, C: 1, fb: 1, gain: 1, seed: 1, n: 240, noise: 0.2, ds: 4 }
  };
  const STEPS = { van: 300, exp: 400, wave: 300 }, OK = 0.95;   // training steps on opening; "remembers" = this share right on 200 held-out sequences
  const TEST = { B: 200, seed: 99991 }, PROBE = { B: 32, seed: 5 };

  /* ---------- a training run (one net; A and B get the same batches because the seed of batch number i is the same) ---------- */
  // o: { task: 'first' or 'wave', cell, nh, seed, gain, fb, lr, opt: 'adam' or 'sgd', C (0: no clipping), B, T, s, P, L }
  function trainer(o) {
    const net = init({ cell: o.cell, nh: o.nh, nx: 1, ny: 1, seed: o.seed, gain: o.gain, fb: o.fb });
    return { o, net, opt: optInit(net.n), it: 0, G: new Float64Array(net.n), S: space(net, o.task === 'wave' ? o.L : o.T), loss: [], gn: [], dead: false };
  }
  const batchSeed = (o, it) => 7919 * o.seed + 31 * it + 101;
  function trainStep(R) {
    if (R.dead) return false;
    const o = R.o; R.G.fill(0);
    const L = o.task === 'wave' ? waveLoss(R.net, o.P, windows(o.P, o.L, o.B, batchSeed(o, R.it)), R.G, R.S) : firstLoss(R.net, firstBatch(o.T, o.B, o.s, batchSeed(o, R.it)), R.G, R.S).loss;
    const n = o.C > 0 ? clip(R.G, o.C) : norm(R.G);
    if (!isFinite(L) || !isFinite(n)) { R.dead = true; return false; }   // the run has blown up: nothing sensible is left to update
    if (o.opt === 'sgd') sgd(R.net.p, R.G, o.lr); else adam(R.net.p, R.G, R.opt, o.lr);
    R.it++; R.loss.push(L); R.gn.push(n);
    return true;
  }

  // the running mean over the last k values, for drawing the loss of single batches
  function smooth(v, k) { const out = []; let s = 0; v.forEach((q, i) => { s += q; if (i >= k) s -= v[i - k]; out.push(s / Math.min(i + 1, k)); }); return out; }

  /* ---------- settings: link parameters → everything the lab needs; the page, the scenarios and the tests share this ---------- */
  const LRS = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1], CS = [0.1, 0.3, 1, 3, 10], OWN = ['own', 'sload', 'swalk'];
  function settings(Q, tables) {   // tables: the data panel is there, so the lab may open its sample tables and your own
    const KEYS = Object.keys(CELLS), DW = DEF.wave, num = (v, lo, hi, d) => { const x = +v; return v != null && v !== '' && isFinite(x) ? Math.max(lo, Math.min(hi, x)) : d; };
    const whole = (v, lo, hi, d) => Math.round(num(v, lo, hi, d)), oneOf = (v, l, d) => (l.includes(v) ? v : d), near = (v, l, d) => { const x = num(v, 0, 1e9, d); return l.reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a)); };
    const su = Q.su === 'exp' ? 'exp' : 'van', D0 = DEF[su], flag = (v, d) => (v == null ? d : +(String(v) === '1'));
    return {
      part: oneOf(Q.p, ['A', 'B', 'C'], 'A'), su,
      ca: oneOf(Q.ca, KEYS, D0.ca), cb: oneOf(Q.cb, KEYS, D0.cb), T: whole(Q.T, 4, 60, D0.T), nh: whole(Q.nh, 4, 16, D0.nh), s: Math.round(10 * num(Q.s, 0, 1.5, D0.s)) / 10,
      opt: oneOf(Q.opt, ['adam', 'sgd'], D0.opt), lr: near(Q.lr, LRS, D0.lr), gain: Math.round(2 * num(Q.gn, 0.5, 7, D0.gain)) / 2, fb: Math.round(2 * num(Q.fb, 0, 3, D0.fb)) / 2,
      ka: flag(Q.ka, D0.ka), kb: flag(Q.kb, D0.kb), C: near(Q.C, CS, D0.C), seed: whole(Q.sd, 1, 999, D0.seed),
      q: whole(Q.q, 0, 7, 0), hm: Q.hm === 'flip' ? 'flip' : 'h', gs: Q.gs === 'rel' ? 'rel' : 'raw', cu: oneOf(Q.cu, ['acc', 'loss', 'gn'], su === 'exp' ? 'gn' : 'acc'), dg: Q.dg === 'A' ? 'A' : 'B',
      w: oneOf(Q.w, ['hand', 'A', 'B'], 'hand'), hc: oneOf(Q.hc, KEYS, 'lstm'), t: whole(Q.t, 1, 60, 2), j: whole(Q.j, 0, 15, 0), b: typeof Q.b === 'string' ? Q.b : 'f',
      d: oneOf(Q.d, Object.keys(WAVES).concat(tables ? OWN : []), 'sine'), nz: Math.round(20 * num(Q.nz, 0, 0.6, DW.noise)) / 20, ds: whole(Q.ds, 1, 999, DW.ds),
      wa: oneOf(Q.wa, KEYS, DW.ca), wb: oneOf(Q.wb, KEYS, DW.cb), o: whole(Q.o, 0, 400, 0), vw: Q.vw === 'one' ? 'one' : 'free'
    };
  }
  // what trainer() needs for network w ('A' or 'B') of Part A, and of Part C on the prepared series P
  const firstCfg = (o, w) => ({ task: 'first', cell: w === 'A' ? o.ca : o.cb, nh: o.nh, seed: o.seed, T: o.T, s: o.s, B: DEF.van.B, lr: o.lr, opt: o.opt, C: (w === 'A' ? o.ka : o.kb) ? o.C : 0, fb: o.fb, gain: o.gain });
  const waveCfg = (o, w, P) => { const D = DEF.wave; return { task: 'wave', cell: w === 'A' ? o.wa : o.wb, nh: D.nh, seed: D.seed, P, L: P.L, B: D.B, lr: D.lr, opt: D.opt, C: D.C, fb: D.fb, gain: D.gain }; };
  // the made-up series of the settings, ready for training; noise: the mean absolute error of a perfect forecast (null: not known)
  function seriesOf(o) {
    if (o.d === 'sload' || o.d === 'swalk') return Object.assign(sizes(prepare(sample(o.d.slice(1)), 0.7)), { noise: null });
    return Object.assign(sizes(prepare(wave(o.d, DEF.wave.n, o.nz, o.ds).v, 0.7)), { noise: o.nz * Math.sqrt(2 / Math.PI) });
  }

  /* ---------- scenarios: ready-made settings with a few versions each (PG.scenarios) ----------
     set: link parameters of the scenario; a version adds its own. E: training steps of "Compare all" (0: nothing to train).
     Every count over 20 random starts in the texts is checked in tools/play_tests/test_sequence.py with the seeds 1 to 20. */
  const SCENARIOS = [
    { key: 'delay', name: 'Fading memory', color: 'rose', notes: '9.2', E: STEPS.van, set: { p: 'A', su: 'van' },
      watch: 'The first input is the answer. The longer the sequence, the longer a network must remember it. A is a plain recurrent neural network (RNN), B a long short-term memory (LSTM).',
      variants: [{ key: 't8', name: 'T = 8', set: { T: 8 }, see: 'A short wait. Both networks learned the task in all of 20 random starts.' },
        { key: 't20', name: 'T = 20', set: { T: 20 }, see: 'Most plain RNNs only guess now: 2 of 20 random starts learned the task. The LSTM learned it in all 20.' },
        { key: 't30', name: 'T = 30', set: { T: 30 }, see: 'The RNN learned it in none of 20 random starts, the LSTM in 18. The learning signal of the RNN fades long before it reaches step 1.' },
        { key: 't60', name: 'T = 60', set: { T: 60 }, see: 'Too long for both: after 300 training steps the RNN learned it in none of 20 random starts, the LSTM in 1.' }] },
    { key: 'clip', name: 'Exploding gradient', color: 'orange', notes: '7.4', E: STEPS.exp, set: { p: 'A', su: 'exp', cu: 'loss' },
      watch: 'The same RNN twice. Its recurrent weights start five times larger than usual, and it learns by plain gradient descent. A takes every gradient as it is, B clips it to length C. “Gradient size” above the chart shows the jumps.',
      variants: [{ key: 'c1', name: 'Clip at 1', set: { C: 1 }, see: 'A learned the task in 11 of 20 random starts, B in 18. One huge step can ruin a run, and clipping prevents it.' },
        { key: 'c01', name: 'Clip at 0.1', set: { C: 0.1 }, see: 'Now no step of B is longer than 0.01. It learned the task in 12 of 20 random starts: too much clipping slows learning down.' },
        { key: 'c10', name: 'Clip at 10', set: { C: 10 }, see: 'A generous limit lets steps through that are still too large. B learned the task in 15 of 20 random starts.' },
        { key: 'adam', name: 'Adam', set: { opt: 'adam', lr: 0.003 }, see: 'Adam divides every step by the usual size of the gradient. A and B both learned the task in 16 of 20 random starts, without and with clipping.' }] },
    { key: 'gain', name: 'Start weights', color: 'gold', notes: '7.4', E: STEPS.van, set: { p: 'A', su: 'van' },
      watch: 'The recurrent weights multiply the state at every step. Here they start larger than usual, and T = 30. A is an RNN, B an LSTM. Can the plain RNN remember after all?',
      variants: [{ key: 'x1', name: 'As usual', set: { gn: 1 }, see: 'The signal of the RNN fades on its way back. It learned the task in none of 20 random starts.' },
        { key: 'x3', name: '3 × larger', set: { gn: 3 }, see: 'The signal reaches step 1. Now the RNN learned the task in all of 20 random starts. It could always remember; training did not find the way.' },
        { key: 'x7', name: '7 × larger', set: { gn: 7 }, see: 'Too much of it: gradients can explode, and the RNN learned the task in only 13 of 20 random starts.' }] },
    { key: 'gates', name: 'Write and keep', color: 'blue', notes: '9.2', E: 0, set: { p: 'B', w: 'hand', t: 6 },
      watch: 'Three cells, set by hand, get the same order: store the value when the write flag is up, else keep it. Follow the 0.8 of step 1 up to step 6. The next flag comes at step 7.',
      variants: [{ key: 'rnn', name: 'RNN', set: { hc: 'rnn', b: 'h' }, see: 'No gates. Every input pushes the only memory, flag or not. At step 6 nothing in the state tells you that it began with 0.8.' },
        { key: 'lstm', name: 'LSTM', set: { hc: 'lstm', b: 'f' }, see: 'The forget gate stays at 0.99 and the input gate at 0.01 until the next flag. After step 6 the cell state has kept 97% of its value.' },
        { key: 'gru', name: 'GRU', set: { hc: 'gru', b: 'z' }, see: 'The gated recurrent unit (GRU) does it with one gate: keep 99%, take 1% of the new value. After step 6 the state has kept 97% of its value.' }] },
    { key: 'cells', name: 'LSTM or GRU', color: 'purple', notes: '9.2', E: STEPS.van, set: { p: 'A', su: 'van', cb: 'gru' },
      watch: 'Two cells with gates. The GRU (gated recurrent unit) has a quarter fewer weights than the LSTM (long short-term memory) of the same size. Does it remember as well?',
      variants: [{ key: 'rg', name: 'RNN and GRU', set: { ca: 'rnn', T: 20 }, see: 'At T = 20 the GRU learned the task in all of 20 random starts, the plain RNN in 2. Its update gate protects the state.' },
        { key: 'lg', name: 'LSTM and GRU', set: { ca: 'lstm', T: 20 }, see: 'A draw at T = 20: both learned the task in all of 20 random starts. Here the smaller cell is enough.' },
        { key: 'long', name: 'Longer: T = 30', set: { ca: 'lstm', T: 30 }, see: 'The LSTM learned it in 18 of 20 random starts, the GRU in 5. That is not the last word: the next scenario brings the GRU to 20.' }] },
    { key: 'bias', name: 'Open the gates', color: 'teal', notes: '9.2', E: STEPS.van, set: { p: 'A', su: 'van', ca: 'lstm', cb: 'gru' },
      watch: 'The start bias of the keep gate decides how much memory survives one step before any training. A is an LSTM, B a GRU, T = 30.',
      variants: [{ key: 'b0', name: 'Bias 0', set: { fb: 0 }, see: 'σ(0) = 0.50: half of the memory is lost at every step. Neither network learned the task in any of 20 random starts.' },
        { key: 'b1', name: 'Bias 1', set: { fb: 1 }, see: 'σ(1) = 0.73 stays per step. The LSTM learned the task in 18 of 20 random starts, the GRU in 5.' },
        { key: 'b2', name: 'Bias 2', set: { fb: 2 }, see: 'σ(2) = 0.88 stays per step. Both learned the task in all of 20 random starts. One start value made the difference.' }] },
    { key: 'loud', name: 'Distractors', color: 'slate', notes: '9.2', E: STEPS.van, set: { p: 'A', su: 'van' },
      watch: 'The inputs after the first one mean nothing, but each of them pushes the memory. How loud may they be? A is an RNN, B an LSTM, T = 30.',
      variants: [{ key: 's0', name: 'Silence', set: { s: 0 }, see: 'Only zeros follow. Even so the RNN learned the task in just 8 of 20 random starts: its signal fades without any help. The LSTM learned it in all 20.' },
        { key: 's1', name: 'Noise', set: { s: 1 }, see: 'Random numbers between −1 and 1. The RNN learned the task in none of 20 random starts, the LSTM in 18.' },
        { key: 's15', name: 'Loud noise', set: { s: 1.5 }, see: 'Many distractors are now larger than the answer. After 300 training steps the LSTM learned the task in only 4 of 20 random starts.' }] },
    { key: 'ahead', name: 'Far ahead', color: 'green', notes: '9.7', E: STEPS.wave, rel: true, set: { p: 'C' },
      watch: 'The networks run free: every forecast is the next input. The dotted line only repeats the last value. The numbers are the errors 10 steps ahead, in standard deviations of the series.',
      variants: [{ key: 'sine', name: 'Sine', set: { d: 'sine' }, see: 'Ten steps are half a period, and there the last value is upside down. The networks know the wave and miss by a fifth of that or less.' },
        { key: 'two', name: 'Two sines', set: { d: 'two' }, see: 'Two periods at once, 20 and 7 steps. Ten steps ahead both networks still miss by less than a third of what the last value does.' },
        { key: 'steps', name: 'Square wave', set: { d: 'steps' }, see: 'Long flat parts, then a jump. To forecast the jump a network must count the steps since the last one. Both beat the last value.' },
        { key: 'walk', name: 'Random walk', set: { d: 'swalk' }, see: 'Every step is pure chance. One step ahead the last value beats both networks: there is no pattern to learn.' }] },
    { key: 'floor', name: 'Noise floor', color: 'teal', notes: '9.7', E: STEPS.wave, set: { p: 'C', d: 'sine' },
      watch: 'One sine wave with more and more noise. The green line is the error of a perfect forecast, since nobody can know the noise in advance. The numbers are the errors one step ahead.',
      variants: [{ key: 'n0', name: 'No noise', set: { nz: 0 }, see: 'One step ahead both networks are almost perfect. Further ahead their small errors add up. After a whole period, 20 steps, the last value is exact.' },
        { key: 'n02', name: 'Some noise', set: { nz: 0.2 }, see: 'Both networks come close to the green line at 0.16. The rest of their error is noise, not a mistake.' },
        { key: 'n05', name: 'Much noise', set: { nz: 0.5 }, see: 'The errors grow to about 0.4, and the green line grows with them. On average no forecast can be better than that line.' }] }
  ];
  const scenario = key => SCENARIOS.find(s => s.key === key) || null, scenarioSet = (s, v) => Object.assign({}, s.set, s.variants[v].set);

  return { smooth, LRS, CS, OWN, settings, firstCfg, waveCfg, seriesOf, SCENARIOS, scenario, scenarioSet, M, exp, tanh, sig, CELLS, shape, init, row, space, step, forward, backward, normAt, norm, clip, optInit, adam, sgd, firstBatch, bce, firstLoss, gradByStep, WAVES, wave, scaler, prepare, sizes, own, MIN_ROWS, sample, csv, windows, waveLoss, oneStep, oneStepError, freeRun, byHorizon, terms, hand, handSeq, DEF, STEPS, OK, TEST, PROBE, batchSeed, trainer, trainStep };
});
