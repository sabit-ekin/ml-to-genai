/* Playgrounds · Activation function lab: the lab's math (pure, no DOM). In node: require this file (it loads pgmath.js);
   in the browser it is window.PGA.activation. Tested against NumPy and SciPy in tools/play_tests/test_activation.py.
   Five parts, one per tab of the lab:
     FUN            the functions with their exact slopes
     bank, trainer  neurons of one input added up: ŷ(x) = c + Σ v f(w x + b), fitted to a target curve with Adam
     deep           the size of the signal and of the gradient through many layers of random weights
     nextNeuron     a neuron that learns two weights from the outputs of the layer before it
     output         scores → outputs of the last layer (linear, sigmoid, softmax with a temperature), loss and gradient */
(function (root, factory) {
  const M = typeof module === 'object' && module.exports ? require('./pgmath.js') : root.PGM, A = factory(M);
  if (typeof module === 'object' && module.exports) module.exports = A; else (root.PGA = root.PGA || {}).activation = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const sig = M.sigmoid;

  /* ---------- the normal distribution (for GELU) ---------- */
  // erfc by its power series near 0 and by a continued fraction in the tails: about 14 correct digits
  function erfc(x) {
    if (x < 0) return 2 - erfc(-x);
    if (x < 2.2) { let t = x, s = x; for (let n = 1; n < 80; n++) { t *= -x * x / n; const d = t / (2 * n + 1); s += d; if (Math.abs(d) < 1e-17 * Math.abs(s)) break; } return 1 - 2 / Math.sqrt(Math.PI) * s; }
    let f = 0; for (let k = 90; k > 0; k--) f = k / 2 / (x + f);
    return Math.exp(-x * x) / Math.sqrt(Math.PI) / (x + f);
  }
  const Phi = z => 0.5 * erfc(-z / Math.SQRT2), phi = z => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);

  /* ---------- the functions: f(z), its slope df(z); p = { al: slope of leaky ReLU for z < 0, ae: α of ELU } ---------- */
  const LEAK = 0.01, ELU = 1, P0 = { al: LEAK, ae: ELU };
  // at a corner or jump the slope is not defined: like the usual software, the value for z ≤ 0 is used (0, or the leaky slope), and 0 for the step
  const FUN = {
    lin: { name: 'Linear', long: 'linear (no activation)', f: z => z, df: () => 1, tex: 'z', dtex: '1', range: 'all numbers', smax: 1 },
    step: { name: 'Step', long: 'step function', f: z => (z >= 0 ? 1 : 0), df: () => 0, tex: '1\\text{ if }z\\ge 0,\\text{ else }0', dtex: '0\\quad(z\\ne 0)', range: '0 or 1', smax: 0 },
    sigmoid: { name: 'Sigmoid', long: 'sigmoid', f: sig, df: z => sig(z) * sig(-z), tex: '\\frac{1}{1+e^{-z}}', dtex: '\\sigma(z)\\,(1-\\sigma(z))', range: '0 to 1', smax: 0.25 },
    tanh: { name: 'tanh', long: 'hyperbolic tangent (tanh)', f: Math.tanh, df: z => { const c = Math.cosh(z); return isFinite(c) ? 1 / (c * c) : 0; }, tex: '\\tanh z', dtex: '1-\\tanh^2 z', range: '−1 to 1', smax: 1 },
    relu: { name: 'ReLU', long: 'rectified linear unit (ReLU)', f: z => (z > 0 ? z : 0), df: z => (z > 0 ? 1 : 0), tex: '\\max(0,\\,z)', dtex: '1\\text{ if }z>0,\\text{ else }0', range: '0 and up', smax: 1 },
    leaky: { name: 'Leaky ReLU', long: 'leaky ReLU', f: (z, p) => (z > 0 ? z : p.al * z), df: (z, p) => (z > 0 ? 1 : p.al), tex: 'z\\text{ if }z>0,\\text{ else }\\alpha z', dtex: '1\\text{ if }z>0,\\text{ else }\\alpha', range: 'all numbers', smax: 1 },
    elu: { name: 'ELU', long: 'exponential linear unit (ELU)', f: (z, p) => (z > 0 ? z : p.ae * Math.expm1(z)), df: (z, p) => (z > 0 ? 1 : p.ae * Math.exp(z)), tex: 'z\\text{ if }z>0,\\text{ else }\\alpha(e^z-1)', dtex: '1\\text{ if }z>0,\\text{ else }\\alpha e^z', range: '−α and up', smax: 1 },
    gelu: { name: 'GELU', long: 'Gaussian error linear unit (GELU)', f: z => z * Phi(z), df: z => Phi(z) + z * phi(z), tex: 'z\\,\\Phi(z)', dtex: '\\Phi(z)+z\\,\\phi(z)', range: '−0.17 and up', smax: 1.129 },
    silu: { name: 'SiLU', long: 'sigmoid linear unit (SiLU), also called Swish', f: z => z * sig(z), df: z => { const s = sig(z); return s * (1 + z * (1 - s)); }, tex: 'z\\,\\sigma(z)', dtex: '\\sigma(z)\\,(1+z(1-\\sigma(z)))', range: '−0.28 and up', smax: 1.0998 },
    softplus: { name: 'Softplus', long: 'softplus', f: z => (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z))), df: sig, tex: '\\ln(1+e^z)', dtex: '\\sigma(z)', range: 'above 0', smax: 1 }
  };
  const KEYS = Object.keys(FUN);
  const fun = (k, p) => { const q = Object.assign({}, P0, p), F = FUN[k]; return { f: z => F.f(z, q), df: z => F.df(z, q) }; };
  const FLAT = 0.05;   // the lab calls a place flat when the slope is below this (as in section 6.3)
  // where |f'| < FLAT on [a, b]: a list of intervals, found on a fine grid
  function flat(k, a, b, p) {
    const F = fun(k, p), n = 1200, out = []; let from = null;
    for (let i = 0; i <= n; i++) { const z = a + (b - a) * i / n, on = Math.abs(F.df(z)) < FLAT; if (on && from == null) from = z; if (!on && from != null) { out.push([from, z]); from = null; } }
    if (from != null) out.push([from, b]); return out;
  }
  // the lowest value of a function that dips below 0 (GELU, SiLU), by golden-section search on [−4, 0]
  function lowest(k, p) { const F = fun(k, p), g = (Math.sqrt(5) - 1) / 2; let a = -4, b = 0; for (let i = 0; i < 90; i++) { const c = b - g * (b - a), d = a + g * (b - a); if (F.f(c) < F.f(d)) b = d; else a = c; } const z = (a + b) / 2; return { z, a: F.f(z) }; }

  /* ---------- neurons added up ---------- */
  const XR = 3;   // x runs from −3 to 3
  const TARGET = {
    wave: { name: 'Wave', f: x => Math.sin(1.5 * x) }, hill: { name: 'Hill', f: x => 1.6 * Math.exp(-x * x) - 0.5 }, vee: { name: 'V shape', f: x => Math.abs(x) - 1.5 },
    jump: { name: 'Switch at 1', f: x => (x >= 1 ? 1 : 0) }, ramp: { name: 'Ramp', f: x => Math.max(0, x) }, line: { name: 'Straight line', f: x => 0.6 * x }
  };
  const gridX = n => Array.from({ length: n }, (_, i) => -XR + 2 * XR * (i + 0.5) / n);
  // the starting neurons { w, b, v }[] and c. start: 'spread' random corners all over the range, 'off' a sum that is negative for every x, 'left' a corner at x = −1
  function bank(K, start, seed) {
    const r = M.rng(1000 + seed), N = [];
    for (let k = 0; k < K; k++) {
      if (start === 'off') N.push({ w: 1, b: -5, v: 1 });
      else if (start === 'left') N.push({ w: 1.5, b: 1.5, v: 1 });
      else { const s = k % 2 ? -1 : 1, w = s * (0.8 + 0.8 * r()), at = -XR + 2 * XR * (k + 0.15 + 0.7 * r()) / K; N.push({ w, b: -w * at, v: 0.35 * r.normal() }); }
    }
    return { N, c: 0 };
  }
  const neuronAt = (q, F, x) => { const z = q.w * x + q.b, a = F.f(z); return { z, a, part: q.v * a, slope: F.df(z) }; };
  const bankAt = (B, F, x) => { let s = B.c; for (const q of B.N) s += q.v * F.f(q.w * x + q.b); return s; };
  function bankGrad(B, F, X, Y) {   // mean squared error and its gradient
    const n = X.length, g = { N: B.N.map(() => ({ w: 0, b: 0, v: 0 })), c: 0 }; let L = 0;
    for (let i = 0; i < n; i++) {
      const x = X[i], zs = B.N.map(q => q.w * x + q.b), as = zs.map(F.f); let s = B.c; as.forEach((a, k) => (s += B.N[k].v * a));
      const e = s - Y[i], d = 2 * e / n; L += e * e / n; g.c += d;
      B.N.forEach((q, k) => { const u = d * q.v * F.df(zs[k]); g.N[k].v += d * as[k]; g.N[k].w += u * x; g.N[k].b += u; });
    }
    return { L, g };
  }
  const flatten = B => B.N.flatMap(q => [q.w, q.b, q.v]).concat([B.c]);
  const unflat = v => ({ N: Array.from({ length: (v.length - 1) / 3 }, (_, k) => ({ w: v[3 * k], b: v[3 * k + 1], v: v[3 * k + 2] })), c: v[v.length - 1] });
  // o = { act, p, K, target, start, seed, lr, B (own starting neurons) } → a trainer: Adam on the mean squared error of 60 points
  function trainer(o) {
    const F = fun(o.act, o.p), X = gridX(60), Y = X.map(TARGET[o.target].f), B0 = o.B || bank(o.K, o.start, o.seed);
    const T = { F, X, Y, o, B: unflat(flatten(B0)), k: 0, hist: [], m: null, s: null };
    const look = () => { const q = bankGrad(T.B, F, X, Y); T.g = q.g; T.L = q.L; T.hist.push(q.L); };
    T.reset = () => { T.B = unflat(flatten(B0)); T.k = 0; T.hist = []; T.m = flatten(B0).map(() => 0); T.s = T.m.slice(); look(); };
    T.step = () => {
      const v = flatten(T.B), g = flatten({ N: T.g.N, c: T.g.c }), t = ++T.k;
      for (let i = 0; i < v.length; i++) { T.m[i] = 0.9 * T.m[i] + 0.1 * g[i]; T.s[i] = 0.999 * T.s[i] + 0.001 * g[i] * g[i]; v[i] -= o.lr * (T.m[i] / (1 - 0.9 ** t)) / (Math.sqrt(T.s[i] / (1 - 0.999 ** t)) + 1e-8); }
      T.B = unflat(v); look();
    };
    // a neuron is off when its slope is 0 for every point: no gradient reaches its weight and bias
    T.off = k => X.every(x => F.df(T.B.N[k].w * x + T.B.N[k].b) === 0);
    T.corners = () => T.B.N.map(q => (q.w ? -q.b / q.w : NaN));
    T.reset(); return T;
  }
  // the best straight line through the target points, as a comparison
  function bestLine(target) { const X = gridX(60), Y = X.map(TARGET[target].f), mx = M.mean(X), my = M.mean(Y); let a = 0, b = 0; X.forEach((x, i) => { a += (x - mx) * (Y[i] - my); b += (x - mx) ** 2; }); const w = a / b, c = my - w * mx; return { w, c, L: M.mean(X.map((x, i) => (w * x + c - Y[i]) ** 2)) }; }

  /* ---------- many layers ---------- */
  const WIDTH = 100, BATCH = 20;
  const rms = v => { let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i]; return Math.sqrt(s / v.length); };
  // o = { act, p, gain, L, seed }: L layers of 100 neurons, no biases, weights with spread gain/√100, 20 random inputs of size 1.
  // a[l] = the outputs of layer l (l = 0: the input), g[l] = the gradient with respect to them; the gradient starts at the last layer with size 1
  function deep(o) {
    const F = fun(o.act, o.p), n = WIDTH, m = BATCH, r = M.rng(7000 + o.seed), W = [], a = [], sl = [];
    let x = new Float64Array(n * m).map(() => r.normal()); a.push(x);
    for (let l = 1; l <= o.L; l++) {
      const w = new Float64Array(n * n), s = o.gain / Math.sqrt(n), y = new Float64Array(n * m), d = new Float64Array(n * m); for (let i = 0; i < n * n; i++) w[i] = s * r.normal();
      for (let b = 0; b < m; b++) for (let j = 0; j < n; j++) { let z = 0; const J = j * n, B = b * n; for (let i = 0; i < n; i++) z += w[J + i] * x[B + i]; y[B + j] = F.f(z); d[B + j] = F.df(z); }
      W.push(w); a.push(y); sl.push(d); x = y;
    }
    const g = new Array(o.L + 1); let e = new Float64Array(n * m).map(() => r.normal()); g[o.L] = e;
    for (let l = o.L; l >= 1; l--) {
      const w = W[l - 1], d = sl[l - 1], y = new Float64Array(n * m);
      for (let b = 0; b < m; b++) for (let j = 0; j < n; j++) { const u = e[b * n + j] * d[b * n + j], J = j * n, B = b * n; if (u) for (let i = 0; i < n; i++) y[B + i] += w[J + i] * u; }
      g[l - 1] = e = y;
    }
    return { o, W, a, g, sl, sig: a.map(rms), grad: g.map(rms), slope: sl.map(rms) };
  }
  const INITS = { small: ['Small', 0.5], xavier: ['Xavier', 1], he: ['He', Math.SQRT2], large: ['Large', 2] };
  // how a change over many layers is called: the ratio of the last value to the first one along the way
  const verdict = q => (!(q > 0) || q < 1e-3 ? 'vanishes' : q > 1e3 ? 'explodes' : 'stays');

  /* ---------- the next neuron: two weights learned from the outputs of two neurons ---------- */
  const TRUE_U = [1, -1], NEAR = 0.1;
  // o = { act, p, center, seed, n }: inputs a = f(z), z normal with spread 1 (minus the average when center), target t = u*·a without noise.
  // One example per step, squared error ½(u·a − t)², rate 1 / mean of |a|² (from 4,000 draws), so every function gets a step that fits its size.
  function nextNeuron(o) {
    const F = fun(o.act, o.p), pre = M.rng(99), big = Array.from({ length: 4000 }, () => F.f(pre.normal())), mu = M.mean(big), sq = M.mean(big.map(v => (v - (o.center ? mu : 0)) ** 2));
    const r = M.rng(300 + o.seed), eta = 1 / (2 * sq), u = [0, 0], path = [{ u: [0, 0], dist: Math.SQRT2 }]; let hit = -1;
    for (let k = 1; k <= o.n; k++) {
      const a = [0, 1].map(() => F.f(r.normal()) - (o.center ? mu : 0)), t = TRUE_U[0] * a[0] + TRUE_U[1] * a[1], e = u[0] * a[0] + u[1] * a[1] - t, d = [-eta * e * a[0], -eta * e * a[1]];
      u[0] += d[0]; u[1] += d[1]; const dist = Math.hypot(u[0] - TRUE_U[0], u[1] - TRUE_U[1]); if (hit < 0 && dist < NEAR) hit = k;
      path.push({ u: u.slice(), a, t, e, d, dist });
    }
    // the curvature of the mean loss: E[a aᵀ] has the eigenvalues var + 2 mean² (along (1, 1)) and var (along (1, −1))
    const m = o.center ? 0 : mu, v = sq - m * m;
    return { o, eta, mean: m, vari: v, eig: [v + 2 * m * m, v], path, hit };
  }

  /* ---------- the output layer ---------- */
  const TASK = {
    num: { name: 'A number', out: 'lin', labels: ['price'], ask: 'What is the house worth, in units of 100,000 dollars?', y: [3], z: [2.1] },
    yes: { name: 'Yes or no', out: 'sigmoid', labels: ['spam'], ask: 'Is this email spam?', y: [1], z: [2] },
    one: { name: 'One of three', out: 'softmax', labels: ['cat', 'dog', 'bird'], ask: 'Which one animal is in the picture?', y: [1, 0, 0], z: [2, 1, 0.1] },
    tags: { name: 'Several tags', out: 'sigmoid', labels: ['beach', 'sunset', 'people'], ask: 'Which of these tags fit the photo? More than one may.', y: [1, 1, 0], z: [2, 1, -1.5] }
  };
  const outF = (kind, z, T) => (kind === 'softmax' ? M.softmax(z.map(v => v / T)) : kind === 'sigmoid' ? z.map(v => sig(v / T)) : z.slice());
  // loss and its gradient with respect to the scores z. softmax: cross-entropy; sigmoid: one yes/no cross-entropy per output, added; linear: half the squared error
  function outLoss(kind, z, y, T) {
    const q = outF(kind, z, T), s = z.map(v => v / T);
    const L = kind === 'softmax' ? M.logsumexp(s) - y.reduce((a, t, k) => a + t * s[k], 0) : kind === 'sigmoid' ? s.reduce((a, v, k) => a + FUN.softplus.f(v) - y[k] * v, 0) : z.reduce((a, v, k) => a + 0.5 * (v - y[k]) ** 2, 0);
    return { q, L, g: q.map((v, k) => (v - y[k]) / (kind === 'lin' ? 1 : T)) };
  }

  /* ---------- the ready-made scenarios (one source for the page, the tutorial and the tests) ----------
     set / variants[].set = link parameters of the lab on top of SCN_DEF. mx = the tab. E = steps behind “Compare all” (none: the
     results need no run). Every claim is checked in tools/play_tests/test_activation.py, over five random starts where there is one. */
  const SCN_DEF = { mx: 'curve', f: 'sigmoid,tanh,relu', z: 1, r: 6, al: LEAK, ae: ELU, a: 'relu', k: 4, tg: 'wave', st: 'spread', lr: 0.03, nw: '', g: 1.41, L: 30, ct: 0, ot: 'one', of: 'softmax', T: 1, s: '2,1,0.1', y: '1,0,0', ws: 1 };
  const SCENARIOS = [
    { key: 'flat', name: 'Flat ends', color: 'blue', notes: '6.3', set: { z: 5 },
      watch: 'The marker stands at z = 5. Look at the lower chart: how much slope is left there? Training multiplies by it.',
      variants: [{ key: 'sigmoid', name: 'Sigmoid', set: { f: 'sigmoid' }, see: 'The curve is nearly flat: a change of z hardly changes the output, so the neuron hardly learns. This is called saturation.' },
        { key: 'tanh', name: 'tanh', set: { f: 'tanh' }, see: 'Even flatter at 5. Near 0 its slope is 1, four times that of the sigmoid.' },
        { key: 'relu', name: 'ReLU', set: { f: 'relu' }, see: 'The slope is 1 for every positive z, however large. The flat side is on the left.' }] },
    { key: 'switch', name: 'On or off', color: 'rose', notes: '6.3', E: 400, set: { mx: 'sum', k: 1, tg: 'jump', st: 'left', a: 'step' },
      watch: 'The neuron has to switch on at x = 1, but it starts with its switch at x = −1. Press Play: can it move the switch?',
      variants: [{ key: 'step', name: 'Step', set: {}, see: 'The slope of a step is 0, so its weight and bias get no gradient. The switch stays at −1 forever.' },
        { key: 'sigmoid', name: 'Sigmoid', set: { a: 'sigmoid' }, see: 'A soft switch has a slope. It moves to 1 and becomes steeper.' }] },
    { key: 'linear', name: 'No activation', color: 'slate', notes: '6.3', E: 400, set: { mx: 'sum', k: 8, tg: 'vee', a: 'lin' },
      watch: 'The target is a V. Neurons without an activation are straight lines, and lines added up are one line.',
      variants: [{ key: 'two', name: '2 linear neurons', set: { k: 2 }, see: 'The best line through a V is flat. The loss stops far from 0.' },
        { key: 'eight', name: '8 linear neurons', set: {}, see: 'Four times as many neurons, the same line and the same loss.' },
        { key: 'relu', name: 'Fix: ReLU', set: { k: 4, a: 'relu' }, see: 'With bends, 4 neurons follow the V almost exactly.' }] },
    { key: 'bends', name: 'Build a curve', color: 'orange', notes: '6.3', E: 1200, set: { mx: 'sum', tg: 'wave', a: 'relu', ws: 30 },
      watch: 'Every ReLU neuron adds one bend. The colored lines are the single neurons, the thick line is their sum.',
      variants: [{ key: 'two', name: '2 bends', set: { k: 2 }, see: 'Three straight pieces at most: too few for the wave.' },
        { key: 'four', name: '4 bends', set: { k: 4 }, see: 'Closer, but the corners are easy to see.' },
        { key: 'ten', name: '10 bends', set: { k: 10 }, see: 'Enough short pieces to look like a curve.' }] },
    { key: 'dead', name: 'Dead ReLU', color: 'gold', notes: '6.3', E: 400, set: { mx: 'sum', k: 1, tg: 'ramp', st: 'off', a: 'relu' },
      watch: 'This neuron starts with a sum z below 0 for every x. A single ReLU could draw the ramp exactly. Will it?',
      variants: [{ key: 'relu', name: 'Dead: ReLU', set: {}, see: 'Output 0 and slope 0 at every point: no gradient, no repair. Only the constant c moves.' },
        { key: 'leaky', name: 'Fix: leaky ReLU', set: { a: 'leaky', al: 0.1 }, see: 'A small slope of 0.1 on the left is enough to bring the neuron back.' },
        { key: 'elu', name: 'Fix: ELU', set: { a: 'elu' }, see: 'The curved left side still has some slope, so the neuron comes back.' },
        { key: 'start', name: 'Fix: better start', set: { st: 'left' }, see: 'The same ReLU with a bias that leaves it on for some points: it learns at once.' }] },
    { key: 'smooth', name: 'Sharp or smooth', color: 'purple', notes: '6.3', set: { r: 2.5, z: -0.8 },
      watch: 'Close to z = 0. Compare the corner of ReLU with its smooth relatives, and the jump in the lower chart.',
      variants: [{ key: 'relu', name: 'ReLU', set: { f: 'relu' }, see: 'A corner at 0: the slope jumps from 0 to 1.' },
        { key: 'softplus', name: 'Softplus', set: { f: 'relu,softplus' }, see: 'A rounded ReLU. Its slope is exactly the sigmoid, and its output is never 0.' },
        { key: 'gelu', name: 'GELU', set: { f: 'relu,gelu' }, see: 'Smooth, with a small dip below 0. The usual choice in transformers.' },
        { key: 'silu', name: 'SiLU (Swish)', set: { f: 'relu,silu' }, see: 'Like GELU with a wider dip: z times the sigmoid of z.' }] },
    { key: 'center', name: 'Not centered', color: 'teal', notes: '6.3', E: 100, set: { mx: 'next', a: 'sigmoid' },
      watch: 'The next neuron learns two weights from two outputs. The goal ★ needs one weight up and the other one down.',
      variants: [{ key: 'sigmoid', name: 'Sigmoid', set: {}, see: 'All inputs are positive, so both weights move up together or down together. The path zigzags.' },
        { key: 'tanh', name: 'Fix: tanh', set: { a: 'tanh' }, see: 'Outputs on both sides of 0: the weights can move in any direction.' },
        { key: 'shift', name: 'Fix: subtract the average', set: { ct: 1 }, see: 'The same sigmoid, moved to average 0. This is one idea behind normalization layers.' }] },
    { key: 'deep', name: 'Through 30 layers', color: 'orange', notes: '7.4', set: { mx: 'deep' },
      watch: 'The gradient walks from the last layer back to the first. At every layer it is multiplied by the slope of the activation.',
      variants: [{ key: 'sigmoid', name: 'Sigmoid', set: { a: 'sigmoid', g: 1 }, see: 'Slopes of at most 0.25, thirty times: nothing arrives at the first layers.' },
        { key: 'tanh', name: 'tanh', set: { a: 'tanh', g: 1 }, see: 'Slopes close to 1 near the middle: signal and gradient fade only slowly.' },
        { key: 'relu', name: 'ReLU', set: { a: 'relu', g: 1.41 }, see: 'Half of the slopes are 0, half are 1. Weights a little larger (He) make up for the lost half.' }] },
    { key: 'start', name: 'Matching weights', color: 'green', notes: '7.5', set: { mx: 'deep', a: 'relu' },
      watch: 'ReLU in 30 layers with three sizes of starting weights. The spread of the weights is gain / √100.',
      variants: [{ key: 'xavier', name: 'Gain 1 (Xavier)', set: { g: 1 }, see: 'ReLU removes half of the signal at every layer, and nothing makes up for it: it fades.' },
        { key: 'he', name: 'Gain 1.41 (He)', set: { g: 1.41 }, see: 'The square of 1.41 is about 2. It cancels the lost half, so the size stays.' },
        { key: 'large', name: 'Gain 2', set: { g: 2 }, see: 'Too large: signal and gradient grow at every layer until they explode.' }] },
    { key: 'out', name: 'Output layer', color: 'purple', notes: '6.4', set: { mx: 'out' },
      watch: 'The last layer has to speak the language of the answer. Four questions, and the function that fits each one.',
      variants: [{ key: 'num', name: 'A number', set: { ot: 'num', of: 'lin', s: '2.1', y: '3' }, see: 'No activation: a price may be any number, so the score is the answer.' },
        { key: 'yes', name: 'Yes or no', set: { ot: 'yes', of: 'sigmoid', s: '2', y: '1' }, see: 'Sigmoid: one score becomes one probability.' },
        { key: 'one', name: 'One of three', set: {}, see: 'Softmax: three probabilities that share 1. More for the cat is less for the others.' },
        { key: 'tags', name: 'Several tags', set: { ot: 'tags', of: 'sigmoid', s: '2,1,-1.5', y: '1,1,0' }, see: 'One sigmoid for each tag: beach and sunset can both be likely.' }] },
    { key: 'temp', name: 'Temperature', color: 'rose', notes: '6.3', set: { mx: 'out' },
      watch: 'Softmax divides the scores by a temperature T first. The scores stay the same, only the confidence changes.',
      variants: [{ key: 'one', name: 'T = 1', set: {}, see: 'The plain softmax.' },
        { key: 'cold', name: 'Cold: T = 0.3', set: { T: 0.3 }, see: 'The differences grow: the largest score takes almost everything.' },
        { key: 'hot', name: 'Hot: T = 5', set: { T: 5 }, see: 'The differences shrink: the three classes become almost equally likely. The order stays.' }] }
  ];
  const scenario = key => SCENARIOS.find(s => s.key === key) || null;
  const scenarioSet = (s, v) => Object.assign({}, SCN_DEF, s.set, s.variants[v].set);
  const trainerFrom = o => trainer({ act: o.a, p: { al: +o.al, ae: +o.ae }, K: +o.k, target: o.tg, start: o.st, seed: +o.ws, lr: +o.lr, B: o.nw ? parseBank(o.nw) : null });
  const nextFrom = (o, n) => nextNeuron({ act: o.a, p: { al: +o.al, ae: +o.ae }, center: +o.ct === 1, seed: +o.ws, n });
  const deepFrom = o => deep({ act: o.a, p: { al: +o.al, ae: +o.ae }, gain: +o.g, L: +o.L, seed: +o.ws });
  // own neurons in a link: w_b_v~w_b_v~c
  const bankText = B => B.N.map(q => [q.w, q.b, q.v].map(v => +v.toFixed(2)).join('_')).concat([String(+B.c.toFixed(2))]).join('~');
  function parseBank(t) { const p = String(t).split('~'), c = +p.pop(), N = p.map(s => { const [w, b, v] = s.split('_').map(Number); return { w, b, v }; }); return N.length && N.length <= 12 && isFinite(c) && N.every(q => isFinite(q.w) && isFinite(q.b) && isFinite(q.v)) ? { N, c } : null; }

  return { erfc, Phi, phi, FUN, KEYS, P0, LEAK, ELU, fun, FLAT, flat, lowest, XR, TARGET, gridX, bank, neuronAt, bankAt, bankGrad, flatten, unflat, trainer, bestLine, WIDTH, BATCH, deep, INITS, verdict, rms, TRUE_U, NEAR, nextNeuron,
    TASK, outF, outLoss, SCN_DEF, SCENARIOS, scenario, scenarioSet, trainerFrom, nextFrom, deepFrom, bankText, parseBank };
});
