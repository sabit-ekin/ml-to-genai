/* Playgrounds · Loss function lab: the lab's math (pure, no DOM). In node: require this file (it loads pgmath.js);
   in the browser it is window.PGA.loss. Tested against NumPy, SciPy and scikit-learn in tools/play_tests/test_loss.py.
     REG   losses of a residual r = prediction − truth        CLS   losses of a score z with the truth y (0 or 1)
     fitReg   the best constant or line for each loss          fitCls  the best boundary for each loss (small L2 penalty)
     descend  gradient descent on one single prediction        path    the boundary learned step by step with Adam
   p = { d: δ of Huber, t: τ of the quantile loss, ga: γ of focal, ep: ε of label smoothing } */
(function (root, factory) {
  const M = typeof module === 'object' && module.exports ? require('./pgmath.js') : root.PGM, A = factory(M);
  if (typeof module === 'object' && module.exports) module.exports = A; else (root.PGA = root.PGA || {}).loss = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const P0 = { d: 1, t: 0.9, ga: 2, ep: 0.1 };
  const sig = z => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
  const soft = z => (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)));   // ln(1 + eᶻ)
  const logit = p => Math.log(p / (1 - p));

  /* ---------- losses for numbers: f(r), slope g(r), second slope h(r) ---------- */
  const REG = {
    sq: { name: 'Squared', long: 'squared error', f: r => r * r, g: r => 2 * r, h: () => 2 },
    abs: { name: 'Absolute', long: 'absolute error', f: Math.abs, g: r => Math.sign(r), h: () => 0 },
    huber: { name: 'Huber', long: 'Huber loss', f: (r, p) => (Math.abs(r) <= p.d ? r * r / 2 : p.d * (Math.abs(r) - p.d / 2)), g: (r, p) => Math.max(-p.d, Math.min(p.d, r)), h: (r, p) => (Math.abs(r) <= p.d ? 1 : 0) },
    lcosh: { name: 'Log-cosh', long: 'log-cosh loss', f: r => Math.abs(r) + Math.log1p(Math.exp(-2 * Math.abs(r))) - Math.LN2, g: Math.tanh, h: r => 1 - Math.tanh(r) ** 2 },
    quant: { name: 'Quantile', long: 'quantile loss', f: (r, p) => (r < 0 ? -p.t * r : (1 - p.t) * r), g: (r, p) => (r < 0 ? -p.t : r > 0 ? 1 - p.t : 0), h: () => 0 }
  };
  /* ---------- losses for two classes: z is the score, y the truth, s = ±1 its sign, q = σ(s z) the probability given to the truth ---------- */
  const CLS = {
    ce: { name: 'Cross-entropy', long: 'cross-entropy', f: (z, y) => soft(y ? -z : z), g: (z, y) => (y ? -sig(-z) : sig(z)), h: z => sig(z) * sig(-z) },
    sqp: { name: 'Squared (on p)', long: 'squared error on the probability', f: (z, y) => sig(y ? -z : z) ** 2, g: (z, y) => (y ? -2 : 2) * sig(y ? -z : z) * sig(z) * sig(-z), h: (z, y) => { const p = sig(z), v = p * sig(-z); return 2 * v * v + 2 * (p - y) * v * (1 - 2 * p); } },
    hinge: { name: 'Hinge', long: 'hinge loss', f: (z, y) => Math.max(0, 1 - (y ? z : -z)), g: (z, y) => ((y ? z : -z) < 1 ? (y ? -1 : 1) : 0), h: () => 0 },
    focal: { name: 'Focal', long: 'focal loss', f: (z, y, p) => { const s = y ? z : -z; return sig(-s) ** p.ga * soft(-s); }, g: (z, y, p) => { const s = y ? z : -z, q = sig(s), o = sig(-s) ** p.ga; return (y ? 1 : -1) * -o * (p.ga * q * soft(-s) + sig(-s)); } },
    soft: { name: 'Smoothed', long: 'cross-entropy with label smoothing', f: (z, y, p) => soft(z) - aim(y, p.ep) * z, g: (z, y, p) => sig(z) - aim(y, p.ep), h: z => sig(z) * sig(-z) },
    zo: { name: 'Right or wrong', long: '0-1 loss', f: (z, y) => ((y ? z : -z) > 0 ? 0 : 1), g: () => 0, h: () => 0 }
  };
  // label smoothing: the target is 1 − ε/2 or ε/2 instead of 1 or 0
  const aim = (y, ep) => (y ? 1 - ep / 2 : ep / 2);
  CLS.focal.h = (z, y, p) => (CLS.focal.g(z + 1e-4, y, p) - CLS.focal.g(z - 1e-4, y, p)) / 2e-4;
  const REGK = Object.keys(REG), CLSK = Object.keys(CLS);

  /* ---------- one prediction, moved by gradient descent: x ← x − η · slope ---------- */
  function descend(kind, k, o) {   // o = { x, y, eta, n, p } → every position, the start included
    const L = (kind === 'reg' ? REG : CLS)[k], p = o.p || P0, X = [o.x];
    for (let i = 0, x = o.x; i < o.n; i++) { x -= o.eta * (kind === 'reg' ? L.g(x, p) : L.g(x, o.y, p)); X.push(x); }
    return X;
  }

  /* ---------- smallest value of a smooth function of a few numbers: Newton steps with a damping μ that grows until the value falls ---------- */
  function minimize(fgh, th, tol) {
    let c = fgh(th, true), mu = 1e-4;
    for (let it = 0; it < 300; it++) {
      if (Math.max(...c.g.map(Math.abs)) < (tol || 1e-11)) break;
      let ok = false;
      for (let t = 0; t < 40 && !ok; t++) {
        let s = null; const H = c.H.map((r, i) => r.map((v, j) => v + (i === j ? mu : 0)));
        // the damped matrix must point downhill
        try { s = M.solve(H, c.g.map(v => -v)); } catch (e) { s = null; }
        if (s && M.dot(s, c.g) < 0) { const n = th.map((v, i) => v + s[i]), J = fgh(n, false).J; if (J < c.J) { th = n; ok = true; } }
        mu = ok ? Math.max(1e-12, mu / 10) : mu * 8 + 1e-12;
      }
      if (!ok) break; c = fgh(th, true);
    }
    return { th, J: fgh(th, false).J, g: Math.max(...c.g.map(Math.abs)) };
  }

  /* ---------- the best constant or line for a list of points [x, y] ----------
     A line is written ŷ = h + w (x − XM): w is its slope, h its height in the middle of the picture. */
  const XM = 5;
  const meanLoss = (k, p, X, w, h) => X.reduce((s, q) => s + REG[k].f(h + w * (q[0] - XM) - q[1], p), 0) / X.length;
  // the value that has the share t of the sorted numbers below it (the middle of the range when several fit)
  function quantile(v, t) { const s = v.slice().sort((a, b) => a - b), k = t * s.length, r = Math.round(k); return Math.abs(k - r) < 1e-9 ? (s[Math.max(0, r - 1)] + s[Math.min(s.length - 1, r)]) / 2 : s[Math.floor(k)]; }
  function fitReg(k, p, X, model) {
    const line = model === 'line' && X.some(q => q[0] !== X[0][0]);
    if (k === 'sq') {
      const n = X.length, mx = X.reduce((s, q) => s + q[0], 0) / n, my = X.reduce((s, q) => s + q[1], 0) / n; if (!line) return { w: 0, h: my };
      const w = X.reduce((s, q) => s + (q[0] - mx) * (q[1] - my), 0) / X.reduce((s, q) => s + (q[0] - mx) ** 2, 0); return { w, h: my + w * (XM - mx) };
    }
    if (k === 'abs' || k === 'quant') {
      const t = k === 'abs' ? 0.5 : p.t; if (!line) return { w: 0, h: quantile(X.map(q => q[1]), t) };
      // a best line runs through two of the points: try every pair, and average the winners when several are equally good
      let best = Infinity, S = [];
      for (let i = 0; i < X.length; i++) for (let j = 0; j < i; j++) {
        if (X[i][0] === X[j][0]) continue; const w = (X[i][1] - X[j][1]) / (X[i][0] - X[j][0]), h = X[i][1] + w * (XM - X[i][0]); let J = 0;
        for (let m = 0; m < X.length; m++) { const r = h + w * (X[m][0] - XM) - X[m][1]; J += r < 0 ? -t * r : (1 - t) * r; if (J > best + 1e-9) break; }
        if (J < best - 1e-9) { best = J; S = [[w, h]]; } else if (J <= best + 1e-9) S.push([w, h]);
      }
      return { w: S.reduce((s, q) => s + q[0], 0) / S.length, h: S.reduce((s, q) => s + q[1], 0) / S.length, ties: S.length };
    }
    const L = REG[k], a = fitReg('abs', p, X, model), n = X.length;   // Huber and log-cosh: start from the robust line
    const r = minimize((th, full) => {
      let J = 0; const g = [0, 0], H = [[0, 0], [0, 0]];
      X.forEach(q => { const u = line ? q[0] - XM : 0, r = th[1] + th[0] * u - q[1]; J += L.f(r, p) / n; if (!full) return; const d = L.g(r, p) / n, c = L.h(r, p) / n; g[0] += d * u; g[1] += d; H[0][0] += c * u * u; H[0][1] += c * u; H[1][0] += c * u; H[1][1] += c; });
      return { J, g, H };
    }, [a.w, a.h]);
    return { w: line ? r.th[0] : 0, h: r.th[1], g: r.g };
  }

  /* ---------- the best boundary: score z = w₁x₁ + w₂x₂ + b, points [x₁, x₂, y] ----------
     J = average of weight · loss + λ/2 (w₁² + w₂²). The weight is cw for class B (y = 1) and 1 for class A. The small λ keeps the
     weights finite when the classes can be separated. */
  const LAM = 0.01, scoreOf = (t, q) => t[0] * q[0] + t[1] * q[1] + t[2];
  const costCls = (k, p, cw, X, t) => X.reduce((s, q) => s + (q[2] ? cw : 1) * CLS[k].f(scoreOf(t, q), q[2], p), 0) / X.length + LAM / 2 * (t[0] ** 2 + t[1] ** 2);
  // the hinge has a corner: it is replaced by a parabola of width e around it, and e shrinks to almost 0
  const roundHinge = e => ({ f: (z, y) => { const u = 1 - (y ? z : -z); return u <= 0 ? 0 : u < e ? u * u / (2 * e) : u - e / 2; }, g: (z, y) => { const u = 1 - (y ? z : -z); return (y ? -1 : 1) * Math.max(0, Math.min(1, u / e)); }, h: (z, y) => { const u = 1 - (y ? z : -z); return u > 0 && u < e ? 1 / e : 0; } });
  function fgh(L, p, cw, X) {
    const n = X.length;
    return (t, full) => {
      let J = LAM / 2 * (t[0] ** 2 + t[1] ** 2); const g = [LAM * t[0], LAM * t[1], 0], H = [[LAM, 0, 0], [0, LAM, 0], [0, 0, 0]];
      for (const q of X) { const z = scoreOf(t, q), c = (q[2] ? cw : 1) / n; J += c * L.f(z, q[2], p); if (!full) continue; const d = c * L.g(z, q[2], p), h = c * L.h(z, q[2], p), v = [q[0], q[1], 1]; for (let i = 0; i < 3; i++) { g[i] += d * v[i]; for (let j = 0; j < 3; j++) H[i][j] += h * v[i] * v[j]; } }
      return { J, g, H };
    };
  }
  function fitCls(k, p, cw, X) {
    if (k === 'zo') return null;   // no slope, so nothing to follow
    if (k === 'hinge') { let t = minimize(fgh(CLS.ce, p, cw, X), [0, 0, 0], 1e-8).th, r = null; for (const e of [1, 0.3, 0.1, 0.03, 0.01, 1e-3, 1e-4]) { r = minimize(fgh(roundHinge(e), p, cw, X), t, 1e-9); t = r.th; } return { t, J: costCls(k, p, cw, X, t), g: r.g }; }
    if (k === 'ce' || k === 'soft') { const r = minimize(fgh(CLS[k], p, cw, X), [0, 0, 0]); return { t: r.th, J: r.J, g: r.g }; }
    // these two are not bowls: start from the cross-entropy boundary, from half of it and from zero, and keep the lowest
    const c = minimize(fgh(CLS.ce, p, cw, X), [0, 0, 0], 1e-8).th;
    return [c, c.map(v => v / 2), [0, 0, 0]].map(s => minimize(fgh(CLS[k], p, cw, X), s)).map(r => ({ t: r.th, J: r.J, g: r.g })).sort((a, b) => a.J - b.J)[0];
  }
  // the same boundary learned from w = 0 with Adam (all points in every step): the numbers after every step
  const ETA = 0.1, STEPS = 300;
  function path(k, p, cw, X, n) {
    let t = [0, 0, 0]; const F = fgh(CLS[k], p, cw, X), m = [0, 0, 0], v = [0, 0, 0], T = [t];
    for (let i = 1; i <= (n || STEPS); i++) { const g = F(t, true).g; t = t.map((u, j) => { m[j] = 0.9 * m[j] + 0.1 * g[j]; v[j] = 0.999 * v[j] + 0.001 * g[j] * g[j]; return u - ETA * (m[j] / (1 - 0.9 ** i)) / (Math.sqrt(v[j] / (1 - 0.999 ** i)) + 1e-8); }); T.push(t); }
    return T;
  }
  // how a boundary does on the points: right answers, class B found, false alarms
  function judge(t, X) { let ok = 0, tp = 0, fp = 0, pos = 0; X.forEach(q => { const b = scoreOf(t, q) > 0; ok += b === !!q[2]; pos += q[2]; tp += b && q[2]; fp += b && !q[2]; }); return { ok, tp, fp, pos, n: X.length }; }
  const angle = (a, b) => { const c = (a[0] * b[0] + a[1] * b[1]) / (Math.hypot(a[0], a[1]) * Math.hypot(b[0], b[1])); return Math.acos(Math.max(-1, Math.min(1, c))) * 180 / Math.PI; };

  /* ---------- data ---------- */
  const r1 = v => Math.round(v * 10) / 10, lim = (v, a, b) => Math.max(a, Math.min(b, v));
  const DR = {   // points [x, y] in the box 0 … 10; mark: the point that Play moves
    clean: { name: 'Sensor, no glitch', xl: 'time (hours)', yl: 'reading', mark: 10, make: s => { const r = M.rng(s || 5); return Array.from({ length: 12 }, (_, i) => [r1(0.6 + 0.8 * i), r1(lim(2 + 0.6 * (0.6 + 0.8 * i) + 0.45 * r.normal(), 0.2, 9.8))]); } },
    glitch: { name: 'Sensor with one glitch', xl: 'time (hours)', yl: 'reading', mark: 10, make: s => { const X = DR.clean.make(s); X[10] = [X[10][0], 0.5]; return X; } },
    eight: { name: 'Eight values', xl: 'number of the measurement', yl: 'value', mark: 7, make: () => [2.4, 3.2, 2, 3.6, 2.7, 4.1, 3, 9].map((y, i) => [i + 1.5, y]) },
    price: { name: 'House prices', xl: 'size of the house', yl: 'price', mark: 30, make: s => { const r = M.rng(s || 4); return Array.from({ length: 40 }, (_, i) => { const x = 0.8 + 8.6 * (i + 0.5) / 40; return [r1(x), r1(lim(1 + 0.6 * x + 0.24 * x * r.normal(), 0.2, 9.8))]; }); } }
  };
  const DC = {   // points [x₁, x₂, y] in the box −4 … 4
    room: { name: 'Two groups', make: s => { const r = M.rng(s || 8); return Array.from({ length: 16 }, (_, i) => { const y = i % 2, s = y ? 1 : -1; return [r1(1.7 * s + 0.65 * r.normal()), r1(0.9 * s + 0.75 * r.normal()), y]; }); } },
    label: { name: 'One wrong label', make: s => DC.room.make(s).concat([[3.2, 2.6, 0]]) },
    rare: { name: 'Rare class B', make: s => { const r = M.rng(s || 4), X = Array.from({ length: 54 }, () => [r1(lim(-0.7 + 1.25 * r.normal(), -3.8, 3.8)), r1(lim(-0.3 + 1.25 * r.normal(), -3.8, 3.8)), 0]); for (let i = 0; i < 6; i++) X.push([r1(1.3 + 0.8 * r.normal()), r1(0.8 + 0.8 * r.normal()), 1]); return X; } },
    mixed: { name: 'Overlapping', make: () => { const r = M.rng(11); return Array.from({ length: 40 }, (_, i) => { const y = i % 2, s = y ? 1 : -1; return [r1(lim(0.9 * s + 1.1 * r.normal(), -3.8, 3.8)), r1(lim(0.5 * s + 1.1 * r.normal(), -3.8, 3.8)), y]; }); } }
  };
  const ptsText = X => X.map(q => q.map(v => +v.toFixed(1)).join('_')).join('~');
  function parsePts(t, cls) {
    const m = cls ? 3 : 2, X = String(t || '').split('~').map(s => s.split('_').map(Number)), a = cls ? -4 : 0, b = cls ? 4 : 10;
    return X.length >= 2 && X.length <= 80 && X.every(q => q.length === m && q.every(isFinite) && q[0] >= a && q[0] <= b && q[1] >= a && q[1] <= b && (!cls || q[2] === 0 || q[2] === 1)) && (!cls || new Set(X.map(q => q[2])).size === 2) ? X : null;
  }

  // how many points pull on a boundary: the ones where the loss still has a slope (a hinge point exactly on its margin counts)
  const pulls = (k, p, X, t) => X.filter(q => (k === 'hinge' ? (q[2] ? 1 : -1) * scoreOf(t, q) < 1.001 : CLS[k].g(scoreOf(t, q), q[2], p) !== 0)).length;

  /* ---------- the ready-made scenarios (one source for the page, the tutorial and the tests) ----------
     set / variants[].set = link parameters of the lab on top of SCN_DEF. fo = the loss in focus; the versions of one scenario are
     drawn together. E = steps of gradient descent behind the results. Every claim is checked in tools/play_tests/test_loss.py. */
  const SCN_DEF = { mx: 'curve', kd: 'reg', fr: 'sq,abs,huber', fc: 'ce,sqp', fo: '', r: 2, z: -2, ax: 'z', y: 1, d: 1, t: 0.9, ga: 2, ep: 0.1, eta: 0.4, md: 'line', dr: 'glitch', pr: '', dc: 'room', pc: '', cw: 1, me: '' };
  const SCENARIOS = [
    { key: 'outlier', name: 'One outlier', color: 'blue', notes: '6.4', set: { mx: 'line', dr: 'glitch', fr: 'sq,abs,huber' },
      watch: 'A sensor sent one wrong reading, near the bottom right. Which line follows it, and which one ignores it?',
      variants: [{ key: 'sq', name: 'Squared', set: { fo: 'sq' }, see: 'A big error becomes huge when it is squared. The line tilts toward one bad point and fits the good ones worse.' },
        { key: 'abs', name: 'Fix: absolute', set: { fo: 'abs' }, see: 'The bad point pulls no harder than any other one. The line stays with the eleven good readings.' },
        { key: 'huber', name: 'Fix: Huber', set: { fo: 'huber' }, see: 'Squared for small errors, straight for large ones: smooth, and still hard to fool.' }] },
    { key: 'middle', name: 'Mean or median', color: 'teal', notes: '6.4', set: { mx: 'line', md: 'const', dr: 'eight', fr: 'sq,abs' },
      watch: 'The model may say only one number for all eight values. Seven of them lie between 2 and 4.1, one is 9.',
      variants: [{ key: 'sq', name: 'Squared: the mean', set: { fo: 'sq' }, see: 'Squared error always chooses the mean. The 9 pulls it up, above six of the eight values.' },
        { key: 'abs', name: 'Absolute: the median', set: { fo: 'abs' }, see: 'Absolute error chooses the median: as many values above as below. It hardly notices how far away the 9 is.' }] },
    { key: 'price', name: 'A price range', color: 'gold', notes: '6.4', set: { mx: 'line', dr: 'price', fr: 'quant' },
      watch: 'One line cannot say how uncertain a price is. Three lines can: a low one, a middle one and a high one.',
      variants: [{ key: 'low', name: 'Low: τ = 0.1', set: { t: 0.1 }, see: 'Too high costs nine times as much as too low, so the line stays below most prices.' },
        { key: 'mid', name: 'Middle: τ = 0.5', set: { t: 0.5 }, see: 'Too high and too low cost the same: half the absolute error, so this is the median line.' },
        { key: 'high', name: 'High: τ = 0.9', set: { t: 0.9 }, see: 'Too low costs nine times as much as too high. About nine of ten prices lie below the line.' }] },
    { key: 'corner', name: 'Near the target', color: 'orange', notes: '6.4', E: 30, set: { kd: 'reg', r: 3.3, eta: 0.4, fr: 'sq,abs,huber' },
      watch: 'Every loss moves its own prediction toward the truth, with the same step size. Press Play and look at the last steps.',
      variants: [{ key: 'sq', name: 'Squared', set: { fo: 'sq' }, see: 'The slope shrinks together with the error: big steps far away, tiny steps near the goal.' },
        { key: 'abs', name: 'Absolute', set: { fo: 'abs' }, see: 'The slope is always 1, so every step is equally long. It jumps over the goal, back and forth, forever.' },
        { key: 'huber', name: 'Huber', set: { fo: 'huber' }, see: 'Equal steps from far away, smaller and smaller steps near the goal. It arrives.' }] },
    { key: 'sure', name: 'Sure but wrong', color: 'rose', notes: '6.4', set: { kd: 'cls', ax: 'p', z: -4.6, y: 1, fc: 'ce,sqp,zo' },
      watch: 'The truth is class B, but the model gives B only 1%. How much does this mistake cost? Drag p from left to right.',
      variants: [{ key: 'ce', name: 'Cross-entropy', set: { fo: 'ce' }, see: 'Very expensive. Each time p becomes ten times smaller, 2.3 is added, without a limit.' },
        { key: 'sqp', name: 'Squared (on p)', set: { fo: 'sqp' }, see: 'It can never cost more than 1. At 1% or at 10%, the price is nearly the same.' },
        { key: 'zo', name: 'Right or wrong', set: { fo: 'zo' }, see: 'Every mistake costs 1. This is what accuracy counts, but it has no slope to learn from.' }] },
    { key: 'stuck', name: 'Tiny gradient', color: 'purple', notes: '6.4', E: 100, set: { kd: 'cls', ax: 'z', z: -6, y: 1, eta: 1, fc: 'ce,sqp' },
      watch: 'The model is wrong and very sure: its score is −6, the truth is class B. Press Play. Who corrects the mistake?',
      variants: [{ key: 'ce', name: 'Cross-entropy', set: { fo: 'ce' }, see: 'The gradient is prediction minus truth, almost −1: a strong push exactly when it is needed.' },
        { key: 'sqp', name: 'Squared (on p)', set: { fo: 'sqp' }, see: 'The flat end of the sigmoid multiplies the gradient by almost 0. After 100 steps it is still wrong.' }] },
    { key: 'easy', name: 'Easy examples', color: 'gold', notes: '6.4', set: { kd: 'cls', ax: 'p', z: 2.2, y: 1, fc: 'ce,focal' },
      watch: 'This example is easy: the model gives the right class 90%. How much should it still count?',
      variants: [{ key: 'ce', name: 'Cross-entropy', set: { fo: 'ce' }, see: 'It still costs 0.105. A hundred thousand easy examples together can drown a few hard ones.' },
        { key: 'two', name: 'Focal, γ = 2', set: { fo: 'focal', ga: 2 }, see: 'The focal loss multiplies by (1 − p)². Here that makes the cost 100 times smaller.' },
        { key: 'five', name: 'Focal, γ = 5', set: { fo: 'focal', ga: 5 }, see: 'An easy example costs nothing any more. The hard ones, on the left, still count.' }] },
    { key: 'never', name: 'Never 100% sure', color: 'teal', notes: '6.4', E: 300, set: { kd: 'cls', ax: 'z', z: 0, y: 1, eta: 1, fc: 'ce,soft' },
      watch: 'The prediction starts at 50% and the truth is class B. Press Play: does the score ever stop growing?',
      variants: [{ key: 'ce', name: 'Cross-entropy', set: { fo: 'ce' }, see: 'It never stops: only an infinite score would cost 0. The model becomes surer and surer.' },
        { key: 'ten', name: 'Label smoothing, ε = 0.1', set: { fo: 'soft', ep: 0.1 }, see: 'The target is 95% instead of 100%. The lowest point lies at a score of 2.94, and there it stops.' },
        { key: 'more', name: 'Label smoothing, ε = 0.3', set: { fo: 'soft', ep: 0.3 }, see: 'The target is 85%, so the score stops earlier, at 1.73.' }] },
    { key: 'room', name: 'A safety margin', color: 'green', notes: '4.10', set: { mx: 'bound', dc: 'room', fc: 'ce,hinge' },
      watch: 'Both boundaries separate the two groups. But which points decide where the boundary lies?',
      variants: [{ key: 'ce', name: 'Cross-entropy', set: { fo: 'ce' }, see: 'Every point still costs a little, even the far ones, so every point pulls.' },
        { key: 'hinge', name: 'Hinge', set: { fo: 'hinge' }, see: 'Beyond the margin the loss is exactly 0. Only the few points on the margin hold the boundary.' }] },
    { key: 'label', name: 'A wrong label', color: 'rose', notes: '6.4', set: { mx: 'bound', dc: 'label', fc: 'ce,hinge,sqp' },
      watch: 'One point at the top right carries the wrong label. How far does each boundary turn because of it?',
      variants: [{ key: 'ce', name: 'Cross-entropy', set: { fo: 'ce' }, see: 'The cost of a sure mistake has no limit, so one wrong label turns the whole boundary.' },
        { key: 'hinge', name: 'Hinge', set: { fo: 'hinge' }, see: 'It also grows without a limit, so the wrong label pulls hard here too.' },
        { key: 'sqp', name: 'Fix: squared (on p)', set: { fo: 'sqp' }, see: 'No point can cost more than 1. The boundary gives this one up and stays with the others.' }] },
    { key: 'rare', name: 'A rare class', color: 'orange', notes: '4.4', set: { mx: 'bound', dc: 'rare', fc: 'ce' },
      watch: 'Class B is rare: 6 of 60 points. The model may ignore it and still be right almost every time.',
      variants: [{ key: 'plain', name: 'Cross-entropy', set: {}, see: 'Ninety percent right, but it misses five of the six rare points.' },
        { key: 'weight', name: 'Fix: weight B by 9', set: { cw: 9 }, see: 'A missed B now costs nine times as much. All six are found, and more A points raise a false alarm.' },
        { key: 'focal', name: 'Focal, γ = 2', set: { fc: 'focal' }, see: 'It looks away from easy points, but it does not favor the rare class. Here it finds no more than before.' }] }
  ];
  const scenario = key => SCENARIOS.find(s => s.key === key) || null;
  const scenarioSet = (s, v) => Object.assign({}, SCN_DEF, s.set, s.variants[v].set);
  // the loss in focus and its settings, from link parameters
  const focusOf = o => { const cls = o.mx === 'bound' || (o.mx === 'curve' && o.kd === 'cls'), L = String(cls ? o.fc : o.fr).split(','); return { cls, k: L.includes(o.fo) ? o.fo : L[0], p: { d: +o.d, t: +o.t, ga: +o.ga, ep: +o.ep }, cw: cls && o.mx === 'bound' ? +o.cw : 1 }; };

  return { P0, REG, CLS, REGK, CLSK, sig, soft, logit, aim, descend, minimize, XM, meanLoss, quantile, fitReg, LAM, scoreOf, costCls, fitCls, ETA, STEPS, path, judge, angle, pulls, DR, DC, ptsText, parsePts, SCN_DEF, SCENARIOS, scenario, scenarioSet, focusOf };
});
