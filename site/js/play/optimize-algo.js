/* Optimizer arena: loss surfaces and optimizers, with no DOM (tested in node by tools/check_playgrounds.py).
   Update rules follow the PyTorch documentation (torch.optim.SGD with momentum/nesterov, Adagrad, RMSprop, Adam),
   so the numbers the Inspector shows are the ones a deep-learning library would compute. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).optimize = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';

  /* ---------- surfaces: f, gradient, Hessian ---------- */
  // a linear-regression loss L(w, b) = mean((w x_i + b − y_i)²) on 40 seeded points: the only surface with a real
  // minibatch gradient (stochastic gradient descent samples a batch of points each step)
  const REG = (() => { const r = M.rng(11), X = [], Y = []; for (let i = 0; i < 40; i++) { const x = 4 * r() - 2; X.push(x); Y.push(1.5 * x - 0.8 + 0.6 * r.normal()); } return { X, Y }; })();
  function regMoments(idx) {
    let sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0; const n = idx.length;
    for (const i of idx) { const x = REG.X[i], y = REG.Y[i]; sx += x; sy += y; sxx += x * x; sxy += x * y; syy += y * y; }
    return { sx: sx / n, sy: sy / n, sxx: sxx / n, sxy: sxy / n, syy: syy / n };
  }
  const ALL = REG.X.map((_, i) => i), RM = regMoments(ALL);
  const regLoss = (m, w, b) => w * w * m.sxx + 2 * w * b * m.sx + b * b - 2 * w * m.sxy - 2 * b * m.sy + m.syy;
  const regGrad = (m, w, b) => [2 * (w * m.sxx + b * m.sx - m.sxy), 2 * (w * m.sx + b - m.sy)];

  function bowl(kappa, theta) {
    // f = ½ (u² + κ v²) / κ^0.5 in coordinates rotated by θ: condition number κ (ratio of the curvatures)
    const c = Math.cos(theta), s = Math.sin(theta), a = 1, b = kappa, sc = 1 / Math.sqrt(kappa);
    const H = [[sc * (a * c * c + b * s * s), sc * (a - b) * c * s], [sc * (a - b) * c * s, sc * (a * s * s + b * c * c)]];
    return {
      f: (x, y) => 0.5 * (H[0][0] * x * x + 2 * H[0][1] * x * y + H[1][1] * y * y),
      g: (x, y) => [H[0][0] * x + H[0][1] * y, H[0][1] * x + H[1][1] * y],
      h: () => H
    };
  }
  const SURF = {
    bowl: { name: 'Narrow valley (quadratic)', box: { x0: -3, x1: 3, y0: -2, y1: 2 }, start: [-2.6, 1.4], minima: [[0, 0]], lrs: { gd: 0.3, momentum: 0.03, nesterov: 0.03, adagrad: 1, rmsprop: 0.1, adam: 0.2, newton: 1 }, params: true,
      note: 'A quadratic bowl whose curvatures differ by the condition number κ. Plain gradient descent zig-zags across the narrow direction; momentum and adaptive methods fix that in different ways.' },
    rosenbrock: { name: 'Rosenbrock banana', box: { x0: -2, x1: 2, y0: -1, y1: 3 }, start: [-1.5, 2.5], minima: [[1, 1]], lrs: { gd: 0.001, momentum: 0.0005, nesterov: 0.0005, adagrad: 0.5, rmsprop: 0.01, adam: 0.05, newton: 1 },
      f: (x, y) => (1 - x) ** 2 + 100 * (y - x * x) ** 2,
      g: (x, y) => [-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)],
      h: (x, y) => [[2 - 400 * (y - x * x) + 800 * x * x, -400 * x], [-400 * x, 200]],
      note: 'f = (1 − x)² + 100(y − x²)². Finding the curved valley is easy; following it to the minimum at (1, 1) is hard because the valley floor is almost flat.' },
    beale: { name: 'Beale', box: { x0: -4.5, x1: 4.5, y0: -4.5, y1: 4.5 }, start: [0.7, 1.4], minima: [[3, 0.5]], lrs: { gd: 0.0005, momentum: 0.0001, nesterov: 0.0001, adagrad: 0.3, rmsprop: 0.01, adam: 0.05, newton: 1 },
      f: (x, y) => (1.5 - x + x * y) ** 2 + (2.25 - x + x * y * y) ** 2 + (2.625 - x + x * y ** 3) ** 2,
      g: (x, y) => { const a = 1.5 - x + x * y, b = 2.25 - x + x * y * y, c = 2.625 - x + x * y ** 3; return [2 * a * (y - 1) + 2 * b * (y * y - 1) + 2 * c * (y ** 3 - 1), 2 * a * x + 4 * b * x * y + 6 * c * x * y * y]; },
      h: (x, y) => { const a = 1.5 - x + x * y, b = 2.25 - x + x * y * y, c = 2.625 - x + x * y ** 3; const hxx = 2 * (y - 1) ** 2 + 2 * (y * y - 1) ** 2 + 2 * (y ** 3 - 1) ** 2; const hxy = 2 * x * (y - 1) + 2 * a + 4 * x * y * (y * y - 1) + 4 * b * y + 6 * x * y * y * (y ** 3 - 1) + 6 * c * y * y; const hyy = 2 * x * x + 8 * x * x * y * y + 4 * b * x + 18 * x * x * y ** 4 + 12 * c * x * y; return [[hxx, hxy], [hxy, hyy]]; },
      note: 'Steep walls and flat plateaus: gradients range over many orders of magnitude, so a single learning rate is either too small on the plateau or too large near the walls. Minimum at (3, 0.5).' },
    himmelblau: { name: 'Himmelblau (four minima)', box: { x0: -5, x1: 5, y0: -5, y1: 5 }, start: [-0.3, -0.9], minima: [[3, 2], [-2.805118, 3.131312], [-3.779310, -3.283186], [3.584428, -1.848126]], lrs: { gd: 0.01, momentum: 0.003, nesterov: 0.003, adagrad: 0.5, rmsprop: 0.05, adam: 0.1, newton: 1 },
      f: (x, y) => (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2,
      g: (x, y) => [4 * x * (x * x + y - 11) + 2 * (x + y * y - 7), 2 * (x * x + y - 11) + 4 * y * (x + y * y - 7)],
      h: (x, y) => [[12 * x * x + 4 * y - 42, 4 * x + 4 * y], [4 * x + 4 * y, 4 * x + 12 * y * y - 26]],
      note: 'Four equally good minima. Which one an optimizer reaches depends on where it starts and on its momentum: drag the start point and watch them split.' },
    saddle: { name: 'Saddle point', box: { x0: -2, x1: 2, y0: -2, y1: 2 }, start: [-1.8, 0.002], minima: [[0, 1], [0, -1]], lrs: { gd: 0.1, momentum: 0.03, nesterov: 0.03, adagrad: 0.3, rmsprop: 0.03, adam: 0.05, newton: 1 },
      f: (x, y) => 0.5 * x * x + 0.25 * y ** 4 - 0.5 * y * y,
      g: (x, y) => [x, y ** 3 - y],
      h: (x, y) => [[1, 0], [0, 3 * y * y - 1]],
      note: 'f = x²/2 + y⁴/4 − y²/2 has a saddle at the origin and minima at (0, ±1). Starting almost on the ridge, plain gradient descent lingers near the saddle; noise and momentum escape faster. Pure Newton\'s method would jump to the saddle (the Hessian is not positive definite there); the damped version here adds λI to make every step point downhill, though a step can still be too long.' },
    rastrigin: { name: 'Rastrigin (many local minima)', box: { x0: -5.12, x1: 5.12, y0: -5.12, y1: 5.12 }, start: [-4.3, 3.6], minima: [[0, 0]], lrs: { gd: 0.002, momentum: 0.001, nesterov: 0.001, adagrad: 0.3, rmsprop: 0.02, adam: 0.05, newton: 1 },
      f: (x, y) => 20 + x * x - 10 * Math.cos(2 * Math.PI * x) + y * y - 10 * Math.cos(2 * Math.PI * y),
      g: (x, y) => [2 * x + 20 * Math.PI * Math.sin(2 * Math.PI * x), 2 * y + 20 * Math.PI * Math.sin(2 * Math.PI * y)],
      h: (x, y) => [[2 + 40 * Math.PI * Math.PI * Math.cos(2 * Math.PI * x), 0], [0, 2 + 40 * Math.PI * Math.PI * Math.cos(2 * Math.PI * y)]],
      note: 'An egg-crate of local minima around one global minimum at the origin. Every local method gets trapped somewhere; this is why random restarts and noise matter in non-convex problems.' },
    linreg: { name: 'Linear regression loss (minibatches)', box: { x0: -2, x1: 4, y0: -3, y1: 2 }, start: [-1.5, 1.5], minima: null, lrs: { gd: 0.1, momentum: 0.03, nesterov: 0.03, adagrad: 0.5, rmsprop: 0.03, adam: 0.1, newton: 1 }, stochastic: true,
      f: (w, b) => regLoss(RM, w, b), g: (w, b) => regGrad(RM, w, b), h: () => [[2 * RM.sxx, 2 * RM.sx], [2 * RM.sx, 2]],
      note: 'The mean squared error of a line y = w x + b on 40 points, as a function of the two parameters w and b. With a batch size below 40, each step uses the gradient of a random minibatch: stochastic gradient descent.' }
  };
  (() => { const H = SURF.linreg.h(), det = H[0][0] * H[1][1] - H[0][1] ** 2; const g0 = regGrad(RM, 0, 0); SURF.linreg.minima = [[-(H[1][1] * g0[0] - H[0][1] * g0[1]) / det, -(-H[0][1] * g0[0] + H[0][0] * g0[1]) / det]]; })();
  function surface(key, o) {
    o = o || {};
    const s = SURF[key];
    if (key === 'bowl') { const b = bowl(o.kappa || 10, o.theta == null ? 0.5 : o.theta); return Object.assign({ key }, s, b); }
    return Object.assign({ key }, s);
  }

  /* ---------- optimizers ---------- */
  const OPT = {
    gd: { name: 'Gradient descent', short: 'GD', hp: {} },
    momentum: { name: 'Momentum', short: 'Momentum', hp: { mu: 0.9 } },
    nesterov: { name: 'Nesterov momentum', short: 'Nesterov', hp: { mu: 0.9 } },
    adagrad: { name: 'AdaGrad', short: 'AdaGrad', hp: { eps: 1e-8 } },
    rmsprop: { name: 'RMSProp', short: 'RMSProp', hp: { rho: 0.9, eps: 1e-8 } },
    adam: { name: 'Adam', short: 'Adam', hp: { b1: 0.9, b2: 0.999, eps: 1e-8 } },
    newton: { name: 'Newton\'s method', short: 'Newton', hp: { damp: 1e-3 } }
  };
  // one step of optimizer `key` from θ with gradient g (and Hessian H for Newton). state is updated in place.
  // returns the step taken and the intermediate quantities (for the Inspector)
  function step(key, th, g, st, hp, lr, H) {
    const t = (st.t = (st.t || 0) + 1), d = [0, 0], info = { t, g: g.slice() };
    if (key === 'gd') { for (let i = 0; i < 2; i++) d[i] = -lr * g[i]; }
    else if (key === 'momentum' || key === 'nesterov') {
      const mu = hp.mu, v = st.v || (st.v = [0, 0]);
      info.vPrev = v.slice();
      for (let i = 0; i < 2; i++) v[i] = t === 1 ? g[i] : mu * v[i] + g[i];   // PyTorch: the buffer starts at the first gradient
      info.v = v.slice();
      for (let i = 0; i < 2; i++) d[i] = -lr * (key === 'nesterov' ? g[i] + mu * v[i] : v[i]);
    } else if (key === 'adagrad') {
      const s = st.s || (st.s = [0, 0]);
      info.sPrev = s.slice();
      for (let i = 0; i < 2; i++) { s[i] += g[i] * g[i]; d[i] = -lr * g[i] / (Math.sqrt(s[i]) + hp.eps); }
      info.s = s.slice();
    } else if (key === 'rmsprop') {
      const s = st.s || (st.s = [0, 0]);
      info.sPrev = s.slice();
      for (let i = 0; i < 2; i++) { s[i] = hp.rho * s[i] + (1 - hp.rho) * g[i] * g[i]; d[i] = -lr * g[i] / (Math.sqrt(s[i]) + hp.eps); }
      info.s = s.slice();
    } else if (key === 'adam') {
      const m = st.m || (st.m = [0, 0]), v = st.v || (st.v = [0, 0]), mh = [0, 0], vh = [0, 0];
      info.mPrev = m.slice(); info.vPrev = v.slice();
      for (let i = 0; i < 2; i++) {
        m[i] = hp.b1 * m[i] + (1 - hp.b1) * g[i]; v[i] = hp.b2 * v[i] + (1 - hp.b2) * g[i] * g[i];
        mh[i] = m[i] / (1 - Math.pow(hp.b1, t)); vh[i] = v[i] / (1 - Math.pow(hp.b2, t));
        d[i] = -lr * mh[i] / (Math.sqrt(vh[i]) + hp.eps);
      }
      Object.assign(info, { m: m.slice(), v: v.slice(), mh, vh });
    } else if (key === 'newton') {
      // damped Newton: solve (H + λI) d = −g, raising λ until H + λI is positive definite (so the step goes downhill)
      let lam = hp.damp, Hd;
      const ev = M.eigSym(H).values;
      if (ev[1] <= 0) lam = -ev[1] + Math.max(hp.damp, 0.1 * Math.abs(ev[0]) + 1e-6);
      Hd = [[H[0][0] + lam, H[0][1]], [H[1][0], H[1][1] + lam]];
      const s = M.solve(Hd, g);
      d[0] = -lr * s[0]; d[1] = -lr * s[1];
      Object.assign(info, { H, lam, eig: ev, newtonDir: [-s[0], -s[1]] });
    }
    info.d = d;
    return info;
  }

  // run optimizer key on surface S from start for n steps. o: { lr, hp, noise, batch, seed }
  /* ---------- learning-rate schedules: the names and formulas of notes 7.7 and of the Neural network lab ----------
     t: how many updates came before this one (0, 1, 2, …); N: the length of the plan. After the plan the rate stays where it ended. */
  const SCHEDS = { none: 'Constant', step: 'Step decay', exp: 'Exponential decay', cosine: 'Cosine', warmcos: 'Warm-up + cosine', onecycle: 'One-cycle' };
  const SCH = { gamma: 0.5, drops: 5, min: 0.01, warm: 0.1, up: 0.3, low: 0.1 };   // halve 5 times; end at 1% of η; warm up during the first 10%; one-cycle: rise from 10% during the first 30%
  function lrAt(kind, lr, t, N) {
    if (!kind || kind === 'none') return lr;
    N = Math.max(1, N);
    if (kind === 'step') return lr * Math.pow(SCH.gamma, Math.min(SCH.drops, Math.floor(SCH.drops * t / N + 1e-9)));
    if (kind === 'exp') return lr * Math.pow(SCH.min, Math.min(1, t / N));   // η e^(−kt) with k = ln(100) / N
    const cos = p => lr * (SCH.min + (1 - SCH.min) * 0.5 * (1 + Math.cos(Math.PI * Math.min(1, p))));
    if (kind === 'cosine') return cos(t / N);
    if (kind === 'onecycle') {
      const up = Math.max(1, Math.round(SCH.up * N));
      return t < up ? lr * (SCH.low + (1 - SCH.low) * 0.5 * (1 - Math.cos(Math.PI * t / up))) : cos((t - up) / Math.max(1, N - up));
    }
    const Tw = Math.max(1, Math.round(SCH.warm * N));
    return t < Tw ? lr * (t + 1) / Tw : cos((t - Tw) / Math.max(1, N - Tw));
  }

  // o: { lr, hp, noise, batch, seed } and, constant when left out, sched (a key of SCHEDS) with plan (its length in steps, n when left out)
  function run(S, key, start, n, o) {
    o = o || {};
    const hp = Object.assign({}, OPT[key].hp, o.hp || {}), lr0 = o.lr == null ? S.lrs[key] : o.lr;
    const r = M.rng(o.seed || 1), st = {}, path = [{ x: start.slice(), f: S.f(start[0], start[1]) }];
    let th = start.slice();
    for (let k = 0; k < n; k++) {
      const lr = lrAt(o.sched, lr0, k, o.plan || n);
      let g, batch = null;
      if (S.stochastic && o.batch && o.batch < REG.X.length) {
        batch = r.shuffle(ALL.slice()).slice(0, o.batch).sort((a, b) => a - b);
        g = regGrad(regMoments(batch), th[0], th[1]);
      } else g = S.g(th[0], th[1]);
      if (o.noise) g = [g[0] + o.noise * r.normal(), g[1] + o.noise * r.normal()];
      const H = key === 'newton' ? (S.stochastic && batch ? (m => [[2 * m.sxx, 2 * m.sx], [2 * m.sx, 2]])(regMoments(batch)) : S.h(th[0], th[1])) : null;
      const info = step(key, th, g, st, hp, lr, H);
      info.batch = batch; info.lr = lr; info.lr0 = lr0; info.hp = hp;
      th = [th[0] + info.d[0], th[1] + info.d[1]];
      const f = S.f(th[0], th[1]);
      path.push({ x: th.slice(), f, info });
      if (!isFinite(f) || Math.abs(th[0]) > 1e6 || Math.abs(th[1]) > 1e6) { path.diverged = k + 1; break; }
    }
    return path;
  }

  /* ---------- inside one update: every optimizer is step = −rate ⊙ direction ---------- */
  // anatomy(key, path, k): update k (1 … path.length − 1) of optimizer key on a path from run(), as data for the
  // block diagram, the Inspector and the "adds up" view. u = the direction, r = the rate per coordinate, d = −r ⊙ u
  // (Newton: d = −η u with u = (H + λI)⁻¹ g). parts: the step (or AdaGrad's / RMSProp's scale s) as a sum of terms:
  //   kind 'memory' (momentum, Nesterov, Adam): one term per past gradient g_j, weight w_j
  //   kind 'scale' (AdaGrad, RMSProp): s as a sum of weighted squared gradients w_j g_j²
  //   kind 'single' (gradient descent): only this step's gradient
  //   kind 'eigen' (Newton): the step along each eigenvector of H
  function anatomy(key, path, k) {
    const q = path[k], prev = path[k - 1], I = q.info, hp = I.hp, lr = I.lr, g = I.g, t = I.t;
    const a = { key, k, th0: prev.x.slice(), th1: q.x.slice(), f0: prev.f, f1: q.f, g: g.slice(), lr, hp, d: I.d.slice(), batch: I.batch, r: [lr, lr] };
    const G = j => path[j].info.g;   // the gradient used by update j
    let terms = [], kind = 'memory', total = a.d;
    if (key === 'gd') { a.u = g.slice(); kind = 'single'; terms = [{ j: k, w: 1, c: a.d.slice() }]; }
    else if (key === 'momentum' || key === 'nesterov') {
      a.vPrev = I.vPrev.slice(); a.v = I.v.slice();
      a.u = key === 'nesterov' ? g.map((gi, i) => gi + hp.mu * a.v[i]) : a.v.slice();
      // v_k = Σ_j μ^(k−j) g_j (the buffer starts at g_1); Nesterov's g_k + μ v_k weighs g_k by 1 + μ and g_j by μ^(k−j+1)
      for (let j = k; j >= 1; j--) { const w = key === 'nesterov' ? (j === k ? 1 + hp.mu : Math.pow(hp.mu, k - j + 1)) : Math.pow(hp.mu, k - j); terms.push({ j, w, c: G(j).map(x => -lr * w * x) }); }
    } else if (key === 'adagrad' || key === 'rmsprop') {
      a.sPrev = I.sPrev.slice(); a.s = I.s.slice(); a.u = g.slice();
      a.r = a.s.map(s => lr / (Math.sqrt(s) + hp.eps));
      kind = 'scale'; total = a.s;
      for (let j = k; j >= 1; j--) { const w = key === 'adagrad' ? 1 : (1 - hp.rho) * Math.pow(hp.rho, k - j); terms.push({ j, w, c: G(j).map(x => w * x * x) }); }
    } else if (key === 'adam') {
      Object.assign(a, { mPrev: I.mPrev.slice(), vPrev: I.vPrev.slice(), m: I.m.slice(), v: I.v.slice(), mh: I.mh.slice(), vh: I.vh.slice() });
      a.c1 = 1 - Math.pow(hp.b1, t); a.c2 = 1 - Math.pow(hp.b2, t);
      a.u = a.mh.slice(); a.r = a.vh.map(v => lr / (Math.sqrt(v) + hp.eps));
      // m̂_k = Σ_j w_j g_j with w_j = (1 − β₁) β₁^(k−j) / (1 − β₁^k): a weighted average (the weights add up to 1)
      for (let j = k; j >= 1; j--) { const w = (1 - hp.b1) * Math.pow(hp.b1, k - j) / a.c1; terms.push({ j, w, c: G(j).map((x, i) => -a.r[i] * w * x) }); }
    } else if (key === 'newton') {
      a.H = I.H.map(r => r.slice()); a.lam = I.lam; a.eig = I.eig.slice();
      a.Hd = [[a.H[0][0] + a.lam, a.H[0][1]], [a.H[1][0], a.H[1][1] + a.lam]];
      a.u = M.solve(a.Hd, g);
      const E = M.eigSym(a.H); a.vecs = [0, 1].map(i => [E.vectors[0][i], E.vectors[1][i]]);
      kind = 'eigen';
      // (H + λI)⁻¹ g = Σ_i (e_i · g) / (λ_i + λ) e_i: the step splits along the two curvature directions
      terms = a.vecs.map((e, i) => { const w = (e[0] * g[0] + e[1] * g[1]) / (E.values[i] + a.lam); return { j: i, w, ev: E.values[i], e, c: e.map(x => -lr * w * x) }; });
    }
    a.parts = { kind, terms, total: total.slice() };
    // the numbers the Inspector shows next to the step
    a.gdStep = g.map(x => -lr * x);                                            // what plain gradient descent would do
    a.eff = [0, 1].map(i => (Math.abs(g[i]) > 1e-12 ? -a.d[i] / g[i] : null));  // effective rate per coordinate
    a.len = Math.hypot(a.d[0], a.d[1]); a.gnorm = Math.hypot(g[0], g[1]); a.df = a.f1 - a.f0;
    if (key === 'newton') a.minEig = a.eig[1] + a.lam;                           // smallest eigenvalue of H + λI
    a.rows = partRows(a.parts);
    return a;
  }
  // the "adds up" view as seven rows: the five most recent parts, the older ones together, then the total
  // (Newton: the two eigen-directions). n = how many parts a row holds, w = their total weight, c = their sum.
  function partRows(P) {
    const T = P.terms, rows = [], row = (id, ts, kind) => ({ id, kind, t: ts.length === 1 ? ts[0] : null, n: ts.length, j0: ts[0].j, j1: ts[ts.length - 1].j, w: ts.reduce((s, t) => s + t.w, 0), c: [0, 1].map(i => ts.reduce((s, t) => s + t.c[i], 0)) });
    if (P.kind === 'eigen') T.forEach((t, i) => rows.push(row('p' + i, [t], 'eigen')));
    else {
      for (let i = 0; i < Math.min(5, T.length); i++) rows.push(row('p' + i, [T[i]], 'term'));
      if (T.length > 5) rows.push(row('p5', T.slice(5), 'older'));
    }
    while (rows.length < 6) rows.push({ id: null, kind: 'empty', c: null });
    rows.push({ id: 'ptot', kind: 'total', c: P.total.slice(), sum: [0, 1].map(i => rows.reduce((s, r) => s + (r.c ? r.c[i] : 0), 0)) });
    return rows;
  }

  // rank(paths, fmin, t, o): the optimizers at step t. o.by 'loss' (lowest loss first, the leaderboard) or 'race'
  // (first to come within o.tol of the lowest loss; diverged last; nobody there → lowest loss). winners: the keys tied first.
  function rank(paths, fmin, t, o) {
    o = o || {}; const tol = o.tol == null ? 1e-3 : o.tol, big = v => (isFinite(v) ? v : 1e300);
    const rows = Object.keys(paths).map(k => {
      const p = paths[k], n = Math.min(t, p.length - 1); let hit = -1;
      for (let i = 0; i <= n; i++) if (p[i].f - fmin < tol) { hit = i; break; }
      return { k, f: p[n].f, x: p[n].x, hit, div: !!(p.diverged && t >= p.diverged) };
    });
    if (o.by !== 'race') { rows.sort((a, b) => big(a.f) - big(b.f)); return { rows, winners: rows.length ? [rows[0].k] : [], tol }; }
    const key = r => [r.div ? 1 : 0, r.hit < 0 ? 1e9 : r.hit, big(r.f)];
    rows.sort((a, b) => { const A = key(a), B = key(b); for (let i = 0; i < 3; i++) if (A[i] !== B[i]) return A[i] - B[i]; return 0; });
    const top = rows[0];
    const winners = !top || top.div ? [] : rows.filter(r => !r.div && r.hit === top.hit && (top.hit >= 0 || Math.abs(big(r.f) - big(top.f)) <= 1e-12 * (1 + Math.abs(big(top.f))))).map(r => r.k);
    return { rows, winners, tol };
  }

  /* ---------- scenarios: ready-made cases for the bar above the lab, one idea each, with versions to compare ----------
     set holds link parameters (see full below for what is left out); a version's set goes on top. show: what the small result
     line says: 'hit' (first step within 0.001 of the lowest loss, or how far above it), 'avg' (average over the second half),
     'loss' (the loss at the end). fresh: a new random draw keeps the scenario; its texts hold for every draw (tested). */
  const NOISE = { bowl: 1, rosenbrock: 20, beale: 5, himmelblau: 20, saddle: 0.5, rastrigin: 20, linreg: 0 };   // the noise slider goes from 0 to 1 times this
  const NEAR = 1e-3, SCENARIOS = [
    { key: 'rate', name: 'How large a step?', color: 'slate', show: 'hit', set: { s: 'bowl', kappa: 40, x0: -1.9, y0: 0.5, n: 100, on: 'gd' },
      watch: 'Plain gradient descent in a narrow valley, three times. Only the learning rate η, which sets how long the steps are, changes.',
      variants: [{ key: 'small', name: 'η = 0.03', set: { lrs: 'gd:0.03' }, see: 'Too small. The path is smooth, but the steps along the valley are tiny. After 100 steps it is still on its way.' },
        { key: 'good', name: 'η = 0.3', set: {}, see: 'About right. It jumps from wall to wall, but every jump is a little shorter than the last, and it arrives.' },
        { key: 'large', name: 'η = 0.34', set: { lrs: 'gd:0.34' }, see: 'Too large. Every jump lands higher up the other wall. The loss grows without limit: the run diverges.' }] },
    { key: 'valley', name: 'Narrow valleys', color: 'teal', show: 'hit', set: { s: 'bowl', x0: -1.9, y0: 0.5, n: 100, on: 'gd' },
      watch: 'Plain gradient descent with the same start and the same η in three valleys. κ (“kappa”) says how many times steeper the walls curve than the floor.',
      variants: [{ key: 'round', name: 'Round, κ = 1', set: { kappa: 1 }, see: 'A round bowl. Downhill points straight at the lowest point, so the path is a straight line.' },
        { key: 'ten', name: 'Oval, κ = 10', set: { kappa: 10 }, see: 'Downhill now points mostly across the valley. The path bends, and it needs more steps.' },
        { key: 'forty', name: 'Narrow, κ = 40', set: { kappa: 40 }, see: 'The path zig-zags between the walls and gains little along the floor. It needs the most steps of the three.' }] },
    { key: 'ball', name: 'A heavy ball', color: 'blue', show: 'hit', set: { s: 'bowl', kappa: 40, x0: -1.9, y0: 0.5, n: 300, on: 'momentum' },
      watch: 'Momentum gives the walker a velocity, like a heavy ball. μ (“mu”) says how much velocity is kept after each step. η is the same in all three.',
      variants: [{ key: 'none', name: 'No memory, μ = 0', set: { mu: 0 }, see: 'This is plain gradient descent. With this small η it creeps along the valley and does not arrive in 300 steps.' },
        { key: 'good', name: 'μ = 0.9', set: { mu: 0.9 }, see: 'Slopes that keep pointing along the valley add up. The ball speeds up, swings a little past the lowest point and settles.' },
        { key: 'heavy', name: 'Too heavy, μ = 0.99', set: { mu: 0.99 }, see: 'The ball hardly slows down. It shoots past the lowest point again and again, and is still swinging after 300 steps.' }] },
    { key: 'saddle', name: 'Stuck at the pass', color: 'gold', show: 'hit', fresh: 1, set: { s: 'saddle', x0: -1.8, y0: 0, n: 150 },
      watch: 'A saddle point is like a mountain pass: the slope is zero there, but it is not the lowest point. The start lies exactly on the ridge that leads to the pass.',
      variants: [{ key: 'gd', name: 'Plain', set: { on: 'gd' }, see: 'On the ridge there is no slope to the side. The path runs to the pass, and there the slope is zero, so it stops for good.' },
        { key: 'mom', name: 'Momentum', set: { on: 'momentum' }, see: 'Momentum swings past the pass and comes back, but only along the ridge. Without a slope to the side, it stays too.' },
        { key: 'noise', name: 'Plain, with noise', set: { on: 'gd', noise: 0.1 }, see: 'Now every slope has a small random error. That pushes the path off the ridge, and from there it runs down to one of the two lowest points.' }] },
    { key: 'batch', name: 'A few points per step', color: 'purple', show: 'avg', fresh: 1, set: { s: 'linreg', x0: -1.4, y0: 1.5, n: 150, on: 'gd' },
      watch: 'Fitting a line to 40 points. Each step may use all points or only a few random ones, a batch. The result is the average over the second half of the run.',
      variants: [{ key: 'all', name: 'All 40 points', set: { batch: 40 }, see: 'The exact slope: a smooth path that settles at the lowest point. But every step has to look at all the data.' },
        { key: 'eight', name: 'Batch of 8', set: { batch: 8 }, see: 'A rough slope for a fifth of the work. The path trembles, and it stays close to the lowest point.' },
        { key: 'one', name: 'Batch of 1', set: { batch: 1 }, see: 'One point per step: the cheapest step and the roughest slope. The path keeps wandering around the lowest point and does not settle.' }] },
    { key: 'settle', name: 'Smaller steps later', color: 'teal', show: 'last', fresh: 1, set: { s: 'linreg', x0: -1.4, y0: 1.5, n: 150, batch: 4, on: 'gd' },
      watch: 'Rough slopes again: 4 random points per step. A learning-rate schedule changes η during the run. The result is the average over the last 20 steps.',
      variants: [{ key: 'big', name: 'Constant 0.32', set: { lrs: 'gd:0.32' }, see: 'Fast, then restless. It is close to the lowest point after a few steps, but every rough slope kicks it away again.' },
        { key: 'small', name: 'Constant 0.01', set: { lrs: 'gd:0.01' }, see: 'Calm, but slow. With steps this small, 150 of them are not enough.' },
        { key: 'step', name: 'Step decay', set: { lrs: 'gd:0.32', sc: 'step' }, see: 'η starts at 0.32 and is halved every 30 steps. Quick at the start, and the smaller the steps get, the calmer the path.' },
        { key: 'cosine', name: 'Cosine', set: { lrs: 'gd:0.32', sc: 'cosine' }, see: 'η falls along a cosine wave, from 0.32 to almost zero. No cuts to plan, and it ends about as low as step decay.' }] },
    { key: 'uneven', name: 'A rate per direction', color: 'orange', show: 'hit', set: { s: 'bowl', kappa: 40, theta: 0, x0: -2.4, y0: 1.2, n: 100 },
      watch: 'The valley lies along x: the slope is gentle along x and steep along y. AdaGrad and RMSProp give each direction its own learning rate.',
      variants: [{ key: 'gd', name: 'One rate: plain', set: { on: 'gd' }, see: 'One η for both directions. It is almost too large for y, where the path zig-zags, and small for x.' },
        { key: 'ada', name: 'AdaGrad', set: { on: 'adagrad' }, see: 'It divides each direction by the size of all its past slopes. Both directions now move alike, and the path goes almost straight to the goal.' },
        { key: 'rms', name: 'RMSProp', set: { on: 'rmsprop' }, see: 'It divides by the recent slopes only. It arrives before plain descent too, but then it keeps jittering: near the end its steps do not shrink.' }] },
    { key: 'turned', name: 'The valley, turned', color: 'rose', show: 'hit', set: { s: 'bowl', kappa: 40, x0: -2.4, y0: 1.2, n: 150 },
      watch: 'The same valley, first along x and then turned by 29 degrees. AdaGrad has one rate for x and one for y, and nothing for the directions between them.',
      variants: [{ key: 'along', name: 'AdaGrad, along x', set: { on: 'adagrad', theta: 0 }, see: 'The valley fits the two rates: one for the floor, one for the walls. A few steps are enough.' },
        { key: 'slanted', name: 'AdaGrad, turned', set: { on: 'adagrad', theta: 0.5 }, see: 'Now both x and y have a share of the steep walls, so both rates get small. The gain is gone.' },
        { key: 'plain', name: 'Plain, turned', set: { on: 'gd', theta: 0.5 }, see: 'Plain gradient descent does not care how the valley lies. In the turned valley it needs fewer steps than AdaGrad.' }] },
    { key: 'dips', name: 'Where you start', color: 'green', show: 'loss', set: { s: 'rastrigin', n: 40, on: 'gd' },
      watch: 'An egg box with many dips. Only the one in the middle has loss 0. The same method and the same η start at four places.',
      variants: [{ key: 'near', name: 'In the middle', set: { x0: 0.3, y0: 0.2 }, see: 'The start already lies in the deepest dip, so downhill leads to loss 0.' },
        { key: 'one', name: 'One dip away', set: { x0: 1.2, y0: -0.8 }, see: 'Downhill leads to the bottom of the dip next to it. The slope there is zero, so the path stops: a local minimum.' },
        { key: 'two', name: 'Two dips away', set: { x0: 2.2, y0: -1.1 }, see: 'Another start, another dip, and a higher loss. Nothing tells the method that a better place exists.' },
        { key: 'far', name: 'Far out', set: { x0: -4.3, y0: 3.6 }, see: 'Far from the middle even the bottom of a dip has a large loss. The path stops there all the same.' }] },
    { key: 'newton', name: 'Use the curvature', color: 'gold', show: 'hit', set: { n: 100 },
      watch: 'Newton’s method measures the slope and also how it changes, the curvature. From both it works out where the bottom should be, and jumps there.',
      variants: [{ key: 'gdv', name: 'Plain, valley', set: { s: 'bowl', kappa: 40, x0: -1.9, y0: 0.5, on: 'gd' }, see: 'Plain descent knows only the slope. It zig-zags for many steps.' },
        { key: 'nv', name: 'Newton, valley', set: { s: 'bowl', kappa: 40, x0: -1.9, y0: 0.5, on: 'newton' }, see: 'This valley has the same curvature everywhere, so the guess is right at once: one step.' },
        { key: 'gdp', name: 'Plain, plateau', set: { s: 'beale', x0: 0.7, y0: 1.4, on: 'gd' }, see: 'The Beale surface has steep walls and a flat part. η must be tiny for the walls, so the flat part takes very long.' },
        { key: 'np', name: 'Newton, plateau', set: { s: 'beale', x0: 0.7, y0: 1.4, on: 'newton' }, see: 'The curvature changes from place to place, so every jump is only a guess. A few jumps are still enough.' }] },
    { key: 'curved', name: 'The long curved valley', color: 'rose', show: 'hit', set: { s: 'rosenbrock', x0: -1.5, y0: 2.5, n: 1000 },
      watch: 'The Rosenbrock surface: a valley that bends, with an almost flat floor. Four methods, each with the η the lab suggests for it, 1000 steps.',
      variants: [{ key: 'gd', name: 'Plain', set: { on: 'gd' }, see: 'It finds the floor of the valley quickly and then hardly moves: the slope along the floor is tiny.' },
        { key: 'mom', name: 'Momentum', set: { on: 'momentum' }, see: 'Small slopes that point the same way add up. It gets most of the way around the bend.' },
        { key: 'rms', name: 'RMSProp', set: { on: 'rmsprop' }, see: 'Dividing by the size of the slope makes small slopes count. It moves on steadily, but it is not there after 1000 steps.' },
        { key: 'adam', name: 'Adam', set: { on: 'adam' }, see: 'A memory of the slopes and a rate for each direction together. Here it is the only one of the four that arrives.' }] },
    { key: 'warm', name: 'A gentle start', color: 'gold', show: 'hit', set: { s: 'rosenbrock', x0: -1.5, y0: 2.5, n: 500, on: 'momentum' },
      watch: 'Momentum in the same curved valley. At the start the walls are very steep, and a large η throws the path out. Further along they are gentler.',
      variants: [{ key: 'small', name: 'Constant 0.001', set: { lrs: 'momentum:0.001' }, see: 'Small enough for the steep walls. Safe, but 500 steps are not enough to arrive.' },
        { key: 'cosine', name: 'Cosine', set: { lrs: 'momentum:0.0028', sc: 'cosine' }, see: 'It starts with the full η of 0.0028. The steep walls throw it out within a few steps: the run diverges.' },
        { key: 'warmcos', name: 'Warm-up + cosine', set: { lrs: 'momentum:0.0028', sc: 'warmcos' }, see: 'The same η, but it grows from tiny to full size during the first 50 steps. By then the walls are gentler. It arrives first.' },
        { key: 'onecycle', name: 'One-cycle', set: { lrs: 'momentum:0.0028', sc: 'onecycle' }, see: 'A longer rise, over 150 steps, then a long way down to almost zero. It survives too, and arrives a little later.' }] }
  ];
  const scenario = k => SCENARIOS.find(s => s.key === k), HPS = { mu: 0.9, b1: 0.9, b2: 0.999, rho: 0.9 };
  // the link parameters of version i, complete: opening them gives the version
  const scenarioSet = (s, i) => Object.assign({}, s.set, (s.variants[i] || s.variants[0]).set);
  // link parameters with everything filled in, as the page does. Parameters that do not count for this run are blank
  function full(o) {
    const s = SURF[o.s] ? o.s : 'bowl', S = SURF[s], on = (o.on || 'gd,momentum,rmsprop,adam').split(',').filter(k => OPT[k]), lr = {}, num = (v, d) => (v == null || v === '' ? d : +v), has = (...k) => k.some(q => on.includes(q));
    String(o.lrs || '').split(',').forEach(t => { const [k, v] = t.split(':'); if (OPT[k] && +v > 0) lr[k] = +v; });
    const noise = s === 'linreg' ? 0 : num(o.noise, 0), batch = s === 'linreg' ? num(o.batch, 8) : 0;
    return { s, kappa: s === 'bowl' ? num(o.kappa, 10) : '', theta: s === 'bowl' ? num(o.theta, 0.5) : '', noise, batch, sc: SCHEDS[o.sc] && o.sc !== 'none' ? o.sc : '', sl: SCHEDS[o.sc] && o.sc !== 'none' ? num(o.sl, num(o.n, 150)) : '', sd: noise || (batch && batch < REG.X.length) ? num(o.sd, 7) : '', x0: num(o.x0, S.start[0]), y0: num(o.y0, S.start[1]), n: num(o.n, 150),
      on: on.join(','), rates: on.map(k => `${k}:${lr[k] || S.lrs[k]}`).join(','), mu: has('momentum', 'nesterov') ? num(o.mu, HPS.mu) : '', b1: has('adam') ? num(o.b1, HPS.b1) : '', b2: has('adam') ? num(o.b2, HPS.b2) : '', rho: has('rmsprop') ? num(o.rho, HPS.rho) : '' };
  }
  // the version of scenario s that link parameters o show: its number, −1 (changed by hand), null (a surface this scenario does not have)
  function matchVersion(s, o, cur) {
    const id = q => { const f = full(q); if (s.fresh) f.sd = ''; return JSON.stringify(f); }, me = id(o), all = s.variants.map((_, i) => i);
    if (!all.some(i => full(scenarioSet(s, i)).s === full(o).s)) return null;
    const hit = (cur >= 0 ? [cur] : []).concat(all).find(i => id(scenarioSet(s, i)) === me);
    return hit == null ? -1 : hit;
  }
  // the run a set of link parameters stands for: the first optimizer that is switched on
  function fromLink(o) {
    const q = full(o), S = surface(q.s, { kappa: q.kappa || 10, theta: q.theta === '' ? 0.5 : q.theta }), k = q.on.split(',')[0], lr = +q.rates.split(',')[0].split(':')[1], low = Math.min(...S.minima.map(m => S.f(m[0], m[1])));
    const path = run(S, k, [q.x0, q.y0], q.n, { lr, hp: { mu: q.mu === '' ? HPS.mu : q.mu, b1: q.b1 || HPS.b1, b2: q.b2 || HPS.b2, rho: q.rho === '' ? HPS.rho : q.rho, eps: 1e-8, damp: 1e-3 }, noise: q.noise * NOISE[q.s], batch: q.batch, seed: q.sd || 7, sched: q.sc, plan: q.sl });
    return { q, S, k, lr, path, low, n: q.n, sched: q.sc, plan: q.sl, last: path.slice(-20).reduce((a, p) => a + p.f - low, 0) / Math.min(20, path.length), hit: path.findIndex(p => p.f - low < NEAR), avg: (T => T.reduce((a, p) => a + p.f - low, 0) / T.length)(path.slice(Math.floor(q.n / 2) + 1)) };
  }
  const short = v => (v > 9999 ? 'far' : v >= 100 ? String(Math.round(v)) : v < 0.00005 ? '0' : v < 0.001 ? String(+v.toFixed(4)) : String(+v.toPrecision(2)));
  // the small line under a version at step t (at most 17 characters)
  function scnResult(s, R, t) {
    const p = R.path, k = Math.min(t == null ? R.n : t, p.length - 1), q = p[k], end = t == null || t >= R.n;
    if (p.diverged && k >= p.length - 1) return 'diverged';
    if (s.show === 'loss') return `loss ${q.f.toFixed(2)}`;
    if (s.show === 'avg' && end) return `${R.avg.toFixed(3)} above min.`;
    if (s.show === 'last' && end) return `${R.last.toFixed(4)} above min.`;
    if (s.show === 'hit' && R.hit >= 0 && k >= R.hit) return `there at step ${R.hit}`;
    return `${short(q.f - R.low)} above min.`;
  }

  return { SURF, OPT, surface, step, run, anatomy, partRows, rank, REG, regMoments, regLoss, regGrad, NOISE, SCHEDS, SCH, lrAt, SCENARIOS, scenario, scenarioSet, full, matchVersion, fromLink, scnResult };
});
