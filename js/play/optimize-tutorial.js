/* The tutorial of the Optimizer arena: the content only (tutorial.js lays it out). It teaches the ideas from zero, so the
   lab can be used without the notes. Every path, picture and number is computed here with optimize-algo.js, on the same
   surface, start, learning rates and seed the "Show it in the lab" buttons open, so the tutorial and the lab always agree.
   One position runs through the lessons on the slanted valley: the start P. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.optimize, K = PG.tut, { rd, same, N, W } = K;
  const f2 = v => K.f(v, 2), f3 = v => K.f(v, 3), p2 = v => K.par(v, 2);
  const KEYS = ['gd', 'momentum', 'nesterov', 'adagrad', 'rmsprop', 'adam', 'newton'];
  // colors, noise scale, shared settings and seed as in optimize.js
  const COLOR = { gd: 'slate', momentum: 'blue', nesterov: 'purple', adagrad: 'green', rmsprop: 'orange', adam: 'rose', newton: 'gold' };
  const HP = { mu: 0.9, b1: 0.9, b2: 0.999, rho: 0.9, eps: 1e-8, damp: 1e-3 }, SEED = 7, SADDLE_NOISE = 0.5, GOAL = 1e-3;
  // the starts: P on the slanted valley, V on the straight one, Q on the regression loss, R on the saddle; chosen so that
  // the rounded numbers on the page give the rounded results
  const P = [-1.9, 0.5], V = [-2.4, 1.2], Q = [-1.4, 1.5], R = [-1.5, 0.1], NARROW = 40, WIDE = 10, LONG = 1000;

  /* ---------- the runs ---------- */
  const once = K.memo();
  // a surface; the valley (bowl) has a condition number κ and an angle θ (0.5, slanted, unless given)
  const surf = (s, kappa, theta) => { const id = [s, kappa || 10, theta == null ? 0.5 : theta].join(); return once('s' + id, () => Object.assign(A.surface(s, { kappa: kappa || 10, theta: theta == null ? 0.5 : theta }), { id })); };
  const low = S => once('low' + S.id, () => Math.min(...S.minima.map(m => S.f(m[0], m[1]))));
  // run optimizer k: o = { s, kappa, theta, x (start), n, lr, batch, noise (the size σ) }
  const run = (k, o) => { const S = surf(o.s || 'bowl', o.kappa, o.theta), x = o.x || S.start; return once(['r', k, S.id, x, o.n, o.lr, o.batch, o.noise].join('|'), () => A.run(S, k, x.slice(), o.n, { lr: o.lr || S.lrs[k], hp: HP, noise: o.noise || 0, batch: S.stochastic ? o.batch : 0, seed: SEED })); };
  const valley = (k, kappa, n, lr) => run(k, { kappa: kappa || NARROW, x: P, n: n || 150, lr });
  const hit = (p, S) => p.findIndex(q => q.f - low(S) < GOAL);   // the lab's "within 10⁻³ at step …"
  const steps = (k, kappa, lr) => hit(valley(k, kappa, LONG, lr), surf('bowl', kappa || NARROW));
  const last = p => p[p.length - 1];
  // the straight valley of the AdaGrad and RMSProp lesson (angle 0, start V)
  const straight = (k, n) => run(k, { kappa: NARROW, theta: 0, x: V, n: n || 150 }), stepsV = k => hit(straight(k, LONG), surf('bowl', NARROW, 0));
  const words = n => (n < 0 ? 'more than 1000' : String(n));

  /* ---------- drawing ---------- */
  const FULL = { x0: -3, x1: 3, y0: -2.25, y1: 2.25 }, zoom = (x, hw) => ({ x0: x[0] - hw, x1: x[0] + hw, y0: x[1] - hw * 0.75, y1: x[1] + hw * 0.75 });
  // the colors and the evenly spaced log levels of the lab's map
  const ramp = (t, C) => t < 0.5 ? PG.mix(PG.mix(C.surface, C.teal, 0.62), PG.mix(C.surface, C.gold, 0.55), t * 2) : PG.mix(PG.mix(C.surface, C.gold, 0.55), PG.mix(C.surface, C.rose, 0.62), (t - 0.5) * 2);
  const off = S => (S.key === 'linreg' ? 0.05 : S.key === 'bowl' ? 0.01 : 0.1);
  const range = S => once('range' + S.id, () => { let lo = Infinity, hi = -Infinity; const b = S.box, m = low(S); for (let j = 0; j <= 60; j++) for (let i = 0; i <= 60; i++) { const v = Math.log(Math.max(0, S.f(b.x0 + (b.x1 - b.x0) * i / 60, b.y0 + (b.y1 - b.y0) * j / 60) - m) + off(S)); lo = Math.min(lo, v); hi = Math.max(hi, v); } return { lo, hi }; });
  // the map of S in the box shown; o = { lines, faint, star }
  function land(ctx, w, h, C, S, box, o) {
    o = o || {}; const v = PG.view(box, w, h, { equal: true }), r = range(S), m = low(S), t = (x, y) => (Math.log(Math.max(0, S.f(x, y) - m) + off(S)) - r.lo) / (r.hi - r.lo);
    const pal = []; for (let i = 0; i <= 64; i++) pal.push(PG.rgb(PG.mix(C.surface, ramp(i / 64, C), 0.75)));
    PG.field(ctx, v, (x, y) => pal[Math.round(64 * M.clamp(t(x, y), 0, 1))]);
    const L = o.lines || 12; ctx.lineWidth = 1; ctx.strokeStyle = PG.rgba(C.ink, o.faint || 0.24);
    for (let i = 1; i < L; i++) PG.contour(ctx, v, t, i / L, { step: w < 120 ? 4 : 5 });
    if (o.star !== false) S.minima.forEach(q => star(ctx, v.X(q[0]), v.Y(q[1]), w < 120 ? 4.5 : 8, C));
    return v;
  }
  function star(ctx, x, y, r, C) { ctx.beginPath(); for (let i = 0; i < 10; i++) { const q = i % 2 ? r * 0.45 : r, a = -Math.PI / 2 + i * Math.PI / 5; ctx.lineTo(x + q * Math.cos(a), y + q * Math.sin(a)); } ctx.closePath(); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.stroke(); }
  // a path up to step n: o = { dots, dash, lw, end }
  function trace(ctx, v, p, n, col, C, o) {
    o = o || {}; const X = p.slice(0, n + 1).map(q => [M.clamp(q.x[0], -50, 50), M.clamp(q.x[1], -50, 50)]), lw = o.lw || 2.2;
    K.line(ctx, v, X, PG.rgba(C.surface, 0.85), lw + 2.4); K.line(ctx, v, X, col, lw, o.dash);
    if (o.dots) X.forEach((x, i) => { if (i) { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), o.dots === true ? 2.4 : o.dots, 0, 7); ctx.fillStyle = col; ctx.fill(); } });
    if (o.end !== false) { const x = X[X.length - 1]; ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 4.2, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.5; ctx.stroke(); }
  }
  // an arrow from data point a by d (with a light edge so it reads on the map)
  function arrow(ctx, v, a, d, col, C, o) {
    o = o || {}; const x0 = v.X(a[0]), y0 = v.Y(a[1]), x1 = v.X(a[0] + d[0]), y1 = v.Y(a[1] + d[1]), lw = o.lw || 3;
    PG.arrow(ctx, x0, y0, x1, y1, { color: PG.rgba(C.surface, 0.85), lw: lw + 2.6, head: 13 });
    ctx.setLineDash(o.dash || []); PG.arrow(ctx, x0, y0, x1, y1, { color: col, lw, head: 10 }); ctx.setLineDash([]);
  }
  const say = (ctx, s, x, y, C, o) => PG.text(ctx, s, x, y, Object.assign({ C, bold: true, size: 12, halo: true }, o || {}));
  function here(ctx, v, x, C, s, dx, dy, align) { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 6.5, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.4; ctx.stroke(); ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 2.4, 0, 7); ctx.fillStyle = C.ink; ctx.fill(); if (s) say(ctx, s, v.X(x[0]) + (dx == null ? 11 : dx), v.Y(x[1]) + (dy == null ? -11 : dy), C, { align }); }
  const len = a => Math.hypot(a[0], a[1]), unit = (a, l) => a.map(q => q * l / (len(a) || 1)), neg = a => a.map(q => -q);
  // the legend line under a picture of several paths: a short line in the color and dash of each
  function key(ctx, w, h, C, items) { const tight = w < 190, z = tight ? 11 : 12, a = tight ? 10 : 16, gap = tight ? 6 : 10; ctx.font = `700 ${z}px ${C.font}`; const tw = items.map(q => ctx.measureText(q[0]).width + a + 4 + gap), all = tw.reduce((p, b) => p + b, 0) - gap; let x = Math.max(3, (w - all) / 2); ctx.fillStyle = PG.rgba(C.surface, 0.88); ctx.fillRect(0, h - 20, w, 20); items.forEach(([s, col, dash], i) => { ctx.beginPath(); ctx.setLineDash(dash || []); ctx.moveTo(x, h - 10); ctx.lineTo(x + a, h - 10); ctx.strokeStyle = col; ctx.lineWidth = 2.8; ctx.stroke(); ctx.setLineDash([]); PG.text(ctx, s, x + a + 4, h - 10, { C, bold: true, size: z }); x += tw[i]; }); }
  // the surface seen from the side: the lab's 3-D view, turned so that you look along the valley; height = log of the loss
  function hill(ctx, w, h, C, S) {
    const n = 40, b = S.box, yaw = 0.8, pitch = 0.85, s = Math.min(w, h) * 0.78, r = range(S), c3 = off(S) * 10, lo = Math.log(c3), hi = Math.log(Math.exp(r.hi) - off(S) + c3), Z = [], T = [];
    const pr = (u, q, z) => { const x1 = u * Math.cos(yaw) - q * Math.sin(yaw), y1 = u * Math.sin(yaw) + q * Math.cos(yaw); return [w / 2 + s * x1, h * 0.6 - s * (z * Math.sin(pitch) * 0.75 - y1 * Math.cos(pitch)), y1 * Math.sin(pitch) + z * Math.cos(pitch)]; };
    const zOf = (x, y) => 0.55 * M.clamp((Math.log(S.f(x, y) - low(S) + c3) - lo) / (hi - lo), 0, 1), at = (x, y, up) => pr((x - b.x0) / (b.x1 - b.x0) - 0.5, (y - b.y0) / (b.y1 - b.y0) - 0.5, zOf(x, y) + (up || 0));
    for (let j = 0; j <= n; j++) { Z.push([]); T.push([]); for (let i = 0; i <= n; i++) { const x = b.x0 + (b.x1 - b.x0) * i / n, y = b.y0 + (b.y1 - b.y0) * j / n; Z[j].push(zOf(x, y)); T[j].push(at(x, y)); } }
    const F4 = []; for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const q = [T[j][i], T[j][i + 1], T[j + 1][i + 1], T[j + 1][i]]; F4.push({ q, z: (Z[j][i] + Z[j + 1][i + 1]) / 2, k: M.clamp(0.84 + 5 * ((Z[j][i + 1] - Z[j][i]) * Math.cos(yaw) + (Z[j + 1][i] - Z[j][i]) * Math.sin(yaw)), 0.6, 1.12), dep: q.reduce((a, p) => a + p[2], 0) }); }
    F4.sort((p, q) => p.dep - q.dep).forEach(({ q, z, k }) => { const c = PG.rgb(ramp(z / 0.55, C)).map(a => Math.round(M.clamp(a * k, 0, 255))); ctx.beginPath(); q.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.closePath(); ctx.fillStyle = ctx.strokeStyle = `rgb(${c})`; ctx.lineWidth = 0.7; ctx.fill(); ctx.stroke(); });
    return at;
  }

  /* ---------- text ---------- */
  const at = x => N(`(${f2(x[0])}, ${f2(x[1])})`), NM = ['x', 'y'];
  const swatch = (k, s) => K.dot(COLOR[k], s);
  const stop = 'Any steps left?';   // the lab runs the number of steps you set; it does not test the slope

  /* ---------- the methods, step by step ---------- */
  const STEPS = {
    gd() {
      const S = surf('bowl', NARROW), p = valley('gd'), q = p[1], g = q.info.g, eta = q.info.lr, n = steps('gd'), ok = [0, 1].every(i => same(P[i] - eta * rd(g[i], 2), q.x[i], 2));
      const pic = f => (ctx, w, h, C) => f(ctx, land(ctx, w, h, C, S, FULL), C, w, h);
      return { ok, loop: { from: 2, to: 3, ask: stop, back: 'Yes: do steps 2 and 3 again', on: 'no' }, list: [
        { t: 'Start', d: 'Put the parameters anywhere on the map.', alt: 'The narrow valley from above with the start point', tex: '\\theta_0=(x_0,\\,y_0)',
          draw: pic((ctx, v, C) => { here(ctx, v, P, C, 'start'); say(ctx, 'lowest point', v.X(0) + 12, v.Y(0) + 13, C); }),
          n: [`The start is ${at(P)}. The loss there is ${N(f2(p[0].f))}.`, 'The star marks the lowest point, with loss 0.'] },
        { t: 'Slope', d: 'Measure the gradient where you stand. It points uphill.', alt: 'The gradient points uphill, its opposite downhill', tex: 'g_k=\\nabla f(\\theta_{k-1})',
          draw: pic((ctx, v, C) => { arrow(ctx, v, P, unit(g, 1.25), C.ink2, C, { dash: [5, 4], lw: 2.2 }); arrow(ctx, v, P, unit(neg(g), 1.25), C.slate, C); here(ctx, v, P, C); const u = unit(g, 1.25); say(ctx, 'g, uphill', v.X(P[0] + u[0]) + 15, v.Y(P[1] + u[1]) + 4, C); say(ctx, '−g, downhill', v.X(P[0] - u[0]) + 9, v.Y(P[1] - u[1]), C); }),
          n: [`${N(`g = (${f2(g[0])}, ${f2(g[1])})`)}`, 'Along x the slope is negative: go right to lower the loss. Along y it is positive: go down.'] },
        { t: 'Step', d: 'Move against the gradient, by η times its size.', alt: 'The first step jumps across the valley', tex: '\\theta_k=\\theta_{k-1}-\\eta\\,g_k',
          draw: pic((ctx, v, C) => { arrow(ctx, v, P, q.info.d, C.slate, C); here(ctx, v, P, C); here(ctx, v, q.x, C, 'after step 1', 10, 4); }),
          n: [`Here η = ${eta}.`, ...[0, 1].map(i => W(`${NM[i]}: ${f2(P[i])} − ${eta} · ${p2(g[i])} = ${f2(q.x[i])}`)), `It crossed the floor. The loss falls from ${N(f2(p[0].f))} to ${N(f2(q.f))}.`] },
        { t: 'Done', d: 'Close to the lowest point the slope fades, and so do the steps.', alt: 'The whole path zig-zags down the valley', tex: '\\nabla f(\\theta)\\approx 0',
          draw: pic((ctx, v, C) => { trace(ctx, v, p, n, C.slate, C, { dots: true }); here(ctx, v, P, C, 'start'); }),
          n: [`After ${n} steps the loss is below 0.001.`, 'Most of the way was <b>zig-zag</b>: big moves across the valley, small ones along it.'] }] };
    },
    noise() {
      const S = surf('linreg'), o = b => ({ s: 'linreg', x: Q, n: 150, batch: b }), p = run('gd', o(1)), full = run('gd', o(40)), q = p[1], id = q.info.batch[0], x = A.REG.X[id], y = A.REG.Y[id], e = Q[0] * x + Q[1] - y, g = q.info.g, G = S.g(Q[0], Q[1]), eta = q.info.lr, e2 = rd(Q[0] * rd(x, 2) + Q[1] - rd(y, 2), 2);
      const ok = same(e2, e, 2) && same(2 * e2 * rd(x, 2), g[0], 2) && same(2 * e2, g[1], 2) && [0, 1].every(i => same(Q[i] - eta * rd(g[i], 2), q.x[i], 2));
      const box = { x0: -3, x1: 4, y0: -2.95, y1: 2.3 }, pic = f => (ctx, w, h, C) => { const v = land(ctx, w, h, C, S, box); f(ctx, v, C, w, h); say(ctx, 'w →', w - 6, h - 9, C, { align: 'right', size: 11 }); say(ctx, '↑ b', 6, 11, C, { size: 11 }); };
      return { ok, loop: { from: 1, to: 3, ask: 'Any steps left?', back: 'Yes: draw a new batch', on: 'no' }, list: [
        { t: 'Draw', d: 'Pick a few data points at random: the batch. Here only one.', alt: 'Forty data points, the current line, and the drawn point ringed', tex: '\\hat y=w\\,x+b',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -2.1, x1: 2.1, y0: -5, y1: 5 }, { x: 'x', y: 'y' }); K.clip(ctx, w, h, () => { K.dots(ctx, v, A.REG.X.map((a, i) => [a, A.REG.Y[i]]), C.ink2, { r: 2.6, alpha: 0.5 }); K.seg(ctx, v, [-2.1, Q[0] * -2.1 + Q[1]], [2.1, Q[0] * 2.1 + Q[1]], C.purple, 2.6); K.seg(ctx, v, [x, y], [x, y + e], C.rose, 2.6, [4, 3]); K.dots(ctx, v, [[x, y]], C.purple, { r: 4 }); K.ring(ctx, v, [x, y], C, 8); }); say(ctx, 'error', v.X(x) + 9, v.Y(y + e * 0.55), C, { color: C.rose }); say(ctx, 'the line now', v.X(-1.95), v.Y(4.75), C, { color: C.purple }); },
          n: [`The line now has w = ${f2(Q[0])}, b = ${f2(Q[1])}.`, `The drawn point is ${at([x, y])}.`, W(`error: ${f2(Q[0])} · ${f2(x)} + ${f2(Q[1])} − ${p2(y)} = ${f2(e)}`)] },
        { t: 'Slope', d: 'Use the slope of the batch, not of all the data.', alt: 'The slope from one point and the slope from all points point in different directions', tex: 'g_k=\\frac{2}{B}\\sum_{i\\in\\text{batch}}(\\hat y_i-y_i)\\begin{bmatrix}x_i\\\\1\\end{bmatrix}',
          draw: pic((ctx, v, C) => { arrow(ctx, v, Q, unit(neg(G), 1.9), C.ink, C, { dash: [5, 4], lw: 2.2 }); arrow(ctx, v, Q, unit(neg(g), 1.9), C.purple, C); here(ctx, v, Q, C); const a = unit(neg(G), 1.9), b = unit(neg(g), 1.9); say(ctx, 'all 40', v.X(Q[0] + a[0]) + 8, v.Y(Q[1] + a[1]) - 3, C); say(ctx, '1 point', v.X(Q[0] + b[0]) + 9, v.Y(Q[1] + b[1]) + 8, C, { color: C.purple }); }),
          n: ['Top row: the slope for w. Bottom row: the slope for b.', W(`w: 2 · ${f2(e)} · ${f2(x)} = ${f2(g[0])}`), W(`b: 2 · ${f2(e)} = ${f2(g[1])}`), `All 40 points say ${at(G)}. One point is cheap, but here it is wrong about w.`] },
        { t: 'Step', d: 'Step against it, as before.', alt: 'The first twelve steps wander toward the lowest point', tex: '\\theta_k=\\theta_{k-1}-\\eta\\,g_k',
          draw: pic((ctx, v, C) => { trace(ctx, v, p, 12, C.purple, C, { dots: true }); here(ctx, v, Q, C); say(ctx, 'step 1', v.X(q.x[0]) - 9, v.Y(q.x[1]) + 3, C, { align: 'right', color: C.purple }); }),
          n: [`Here η = ${eta}.`, W(`w: ${f2(Q[0])} − ${eta} · ${f2(g[0])} = ${f2(q.x[0])}`), W(`b: ${f2(Q[1])} − ${eta} · ${f2(g[1])} = ${f2(q.x[1])}`), `The picture shows 12 steps. The draws are random but repeatable (seed ${SEED}, as in the lab).`] },
        { t: 'Done', d: 'It gets close, then keeps wandering.', alt: 'The noisy path with batch 1 and the smooth path with all points', tex: '\\text{noise}\\ \\Rightarrow\\ \\text{no rest}',
          draw: (ctx, w, h, C) => { const v = land(ctx, w, h, C, S, box); trace(ctx, v, p, 150, C.purple, C, { lw: 1.4 }); trace(ctx, v, full, 150, C.ink, C, { dash: [5, 4], lw: 2 }); here(ctx, v, Q, C); key(ctx, w, h, C, [['batch 1', C.purple], ['all 40', C.ink, [4, 3]]]); },
          n: [`Loss after 150 steps: ${N(K.f(last(p).f, 4))} with 1 point and ${N(K.f(last(full).f, 4))} with all 40.`, `The lowest possible loss is ${N(K.f(low(S), 4))}, because no line fits all the points.`] }] };
    },
    momentum() {
      const S = surf('bowl', WIDE), p = valley('momentum', WIDE), k = 8, q = p[k], I = q.info, x = p[k - 1].x, eta = I.lr, mu = HP.mu, gd = valley('gd', WIDE), box = zoom([-0.6, -0.72], 1.5);
      const ok = [0, 1].every(i => same(mu * rd(I.vPrev[i], 3) + rd(I.g[i], 2), I.v[i], 2) && same(-eta * rd(I.v[i], 2), I.d[i], 2)), sc = eta, pic = f => (ctx, w, h, C) => f(ctx, land(ctx, w, h, C, S, box), C, w, h);
      return { ok, loop: { from: 1, to: 3, ask: stop, back: 'Yes: do steps 1 to 3 again', on: 'no' }, list: [
        { t: 'Slope', d: 'Measure the gradient where you stand.', alt: 'The path so far has crossed the floor, and the slope points back', tex: 'g_k=\\nabla f(\\theta_{k-1})',
          draw: pic((ctx, v, C) => { trace(ctx, v, p, k - 1, C.blue, C, { dots: true, end: false }); arrow(ctx, v, x, unit(neg(I.g), 0.6), C.ink, C, { dash: [5, 4], lw: 2.2 }); here(ctx, v, x, C); const u = unit(neg(I.g), 0.6); say(ctx, 'downhill', v.X(x[0] + u[0]) - 9, v.Y(x[1] + u[1]) - 9, C, { align: 'right' }); }),
          n: [`This lesson uses a wider valley, κ = ${WIDE}. Follow update ${k}, at ${at(x)}. The path has crossed the valley floor.`, `${N(`g = (${f2(I.g[0])}, ${f2(I.g[1])})`)}: downhill is now back up the map.`] },
        { t: 'Velocity', d: 'Keep 0.9 of the old velocity and add the new slope.', alt: 'The old velocity and the new slope add up to the new velocity', tex: 'v_k=\\mu\\,v_{k-1}+g_k',
          draw: pic((ctx, v, C) => { const a = I.vPrev.map(z => -sc * mu * z), b = I.g.map(z => -sc * z), m = 4, A1 = a.map(z => z * m), B1 = b.map(z => z * m), end = [x[0] + A1[0], x[1] + A1[1]]; arrow(ctx, v, x, A1, C.teal, C, { lw: 2.6 }); arrow(ctx, v, end, B1, C.ink, C, { dash: [4, 3], lw: 2 }); arrow(ctx, v, x, [A1[0] + B1[0], A1[1] + B1[1]], C.blue, C, { lw: 3.4 }); here(ctx, v, x, C); say(ctx, 'old', v.X(end[0]) - 14, v.Y(end[1]) + 4, C, { color: C.teal, align: 'right' }); say(ctx, 'slope', v.X(end[0] + B1[0] / 2) + 10, v.Y(end[1] + B1[1] / 2) + 6, C); say(ctx, 'new', v.X(end[0] + B1[0]) + 9, v.Y(end[1] + B1[1]) - 8, C, { color: C.blue }); }),
          n: [...[0, 1].map(i => W(`${NM[i]}: ${mu} · ${K.par(I.vPrev[i], 3)} + ${p2(I.g[i])} = ${f2(I.v[i])}`)), 'The new slope only brakes it. (The arrows show −v, the way it moves, 4 times as long as the step.)'] },
        { t: 'Step', d: 'Move against the velocity.', alt: 'The step goes on past the floor', tex: '\\theta_k=\\theta_{k-1}-\\eta\\,v_k',
          draw: (ctx, w, h, C) => { const v = land(ctx, w, h, C, S, zoom([-0.72, -1], 0.62)); trace(ctx, v, p, k - 1, C.blue, C, { dots: 3, end: false }); arrow(ctx, v, x, I.d, C.blue, C, { lw: 3.4 }); here(ctx, v, x, C); say(ctx, 'update 8', v.X(q.x[0]) + 8, v.Y(q.x[1]) + 2, C, { color: C.blue }); },
          n: [`Here η = ${eta}.`, W(`Δx = −${eta} · ${p2(I.v[0])} = ${f2(I.d[0])}`), W(`Δy = −${eta} · ${p2(I.v[1])} = ${f2(I.d[1])}`), `The loss rises from ${N(f2(p[k - 1].f))} to ${N(f2(q.f))}: it <b>overshoots</b>, like a rolling ball.`] },
        { t: 'Done', d: 'It swings back and rolls into the lowest point.', alt: 'The curved path of momentum and the path of gradient descent with the same rate', tex: '\\nabla f(\\theta)\\approx 0',
          draw: (ctx, w, h, C) => { const v = land(ctx, w, h, C, S, FULL), slow = valley('gd', WIDE, 150, eta); trace(ctx, v, slow, steps('momentum', WIDE), C.slate, C, { lw: 3 }); trace(ctx, v, p, steps('momentum', WIDE), C.blue, C, { dots: 1.8 }); here(ctx, v, P, C); key(ctx, w, h, C, [['momentum', C.blue], ['plain', C.slate]]); },
          n: [`The loss is below 0.001 for the first time after ${steps('momentum', WIDE)} steps, then swings a few more times. Plain descent needs ${steps('gd', WIDE, eta)} with the same η, and ${steps('gd', WIDE)} with the η the lab suggests for it, ${gd[1].info.lr}.`] }] };
    },
    adaptive() {
      const S = surf('bowl', NARROW, 0), k = 8, p = straight('rmsprop'), a = straight('adagrad'), q = p[k], I = q.info, x = p[k - 1].x, eta = I.lr, r = I.s.map(s => eta / (Math.sqrt(s) + HP.eps)), box = zoom([-1.25, 0.3], 1.35), J = a[k].info;
      const ok = [0, 1].every(i => same(0.9 * rd(I.sPrev[i], 3) + 0.1 * rd(I.g[i], 3) ** 2, I.s[i], 3) && same(eta / Math.sqrt(rd(I.s[i], 3)), r[i], 2) && same(-rd(r[i], 2) * rd(I.g[i], 3), I.d[i], 2)), pic = f => (ctx, w, h, C) => f(ctx, land(ctx, w, h, C, S, box), C, w, h);
      return { ok, loop: { from: 1, to: 3, ask: stop, back: 'Yes: do steps 1 to 3 again', on: 'no' }, list: [
        { t: 'Slope', d: 'Measure the gradient. One direction is usually much steeper.', alt: 'The path so far and the slope, which is steeper along y', tex: 'g_k=\\nabla f(\\theta_{k-1})',
          draw: pic((ctx, v, C) => { trace(ctx, v, p, k - 1, C.orange, C, { dots: true, end: false }); arrow(ctx, v, x, neg(I.g).map(z => z * 0.5), C.ink, C, { dash: [5, 4], lw: 2.2 }); here(ctx, v, x, C); say(ctx, 'downhill', v.X(x[0]) + 14, v.Y(x[1] - 0.5 * I.g[1]) - 2, C); }),
          n: [`This valley (κ = ${NARROW}) lies straight along x, and the start is ${at(V)}. Follow update ${k} of RMSProp, at ${at(x)}.`, `${N(`g = (${f3(I.g[0])}, ${f3(I.g[1])})`)}: ${K.f(Math.abs(I.g[1] / I.g[0]), 0)} times as steep along y.`] },
        { t: 'Remember', d: 'Keep a record s of the squared slopes, one number per direction.', alt: 'The record s along y: AdaGrad only grows, RMSProp comes down again', tex: '\\begin{gathered}s_k=\\rho\\,s_{k-1}+(1-\\rho)\\,g_k^2\\\\\\text{AdaGrad: }s_k=s_{k-1}+g_k^2\\end{gathered}',
          draw: (ctx, w, h, C) => { const lg = z => Math.log10(z), T = [...Array(40)].map((_, i) => i + 1), v = K.axes(ctx, w, h, C, { x0: 1, x1: 40, y0: -2, y1: 2.6 }, { x: 'step', y: 's along y (log scale)', yt: [[-2, '0.01'], [0, '1'], [2, '100']], xt: [[8, '8']] }); K.clip(ctx, w, h, () => { K.line(ctx, v, T.map(t => [t, lg(a[t].info.s[1])]), C.green, 2.6, [6, 4]); K.line(ctx, v, T.map(t => [t, Math.max(-2, lg(p[t].info.s[1]))]), C.orange, 2.6); K.ring(ctx, v, [k, lg(I.s[1])], C, 6); }); say(ctx, 'AdaGrad', v.X(24), v.Y(lg(J.s[1])) + 13, C, { color: C.green, align: 'center' }); say(ctx, 'RMSProp', v.X(20), v.Y(-0.35), C, { color: C.orange, align: 'center' }); },
          n: [...[0, 1].map(i => W(`${NM[i]}: 0.9 · ${f3(I.sPrev[i])} + 0.1 · ${K.par(I.g[i], 3)}² = ${f3(I.s[i])}`)), 'RMSProp forgets old slopes. AdaGrad adds them all up, so its s can only grow.'] },
        { t: 'Step', d: 'Divide η by √s. The steep direction gets the smaller rate.', alt: 'The step of RMSProp and the plain step with the same rate', tex: '\\begin{gathered}r=\\frac{\\eta}{\\sqrt{s_k}+\\epsilon}\\\\\\theta_k=\\theta_{k-1}-r\\odot g_k\\end{gathered}',
          draw: pic((ctx, v, C) => { const d = neg(I.g).map(z => z * eta), m = 5; arrow(ctx, v, x, d.map(z => z * m), C.ink, C, { dash: [5, 4], lw: 2.2 }); arrow(ctx, v, x, I.d.map(z => z * m), C.orange, C, { lw: 3.4 }); here(ctx, v, x, C); say(ctx, 'plain, −ηg', v.X(x[0] + d[0] * m) - 12, v.Y(x[1] + d[1] * m) - 4, C, { align: 'right' }); say(ctx, 'RMSProp', v.X(x[0] + I.d[0] * m) + 4, v.Y(x[1] + I.d[1] * m) + 14, C, { color: C.orange }); }),
          n: [W(`rates: ${eta} / √${f3(I.s[0])} = ${f2(r[0])}, ${eta} / √${f3(I.s[1])} = ${f2(r[1])}`), W(`Δx = −${f2(r[0])} · ${K.par(I.g[0], 3)} = ${f2(I.d[0])}`), W(`Δy = −${f2(r[1])} · ${K.par(I.g[1], 3)} = ${f2(I.d[1])}`), '(Arrows drawn 5 times as long.)'] },
        { t: 'Done', d: 'No zig-zag: it moves across the valley and along it at the same time.', alt: 'The paths of AdaGrad and RMSProp', tex: '\\nabla f(\\theta)\\approx 0',
          draw: (ctx, w, h, C) => { const v = land(ctx, w, h, C, S, FULL); trace(ctx, v, a, stepsV('adagrad'), C.green, C, { lw: 2.6, dash: [6, 4], dots: 2.6 }); trace(ctx, v, p, stepsV('rmsprop'), C.orange, C, { dots: 2 }); here(ctx, v, V, C); key(ctx, w, h, C, [['AdaGrad', C.green, [4, 3]], ['RMSProp', C.orange]]); },
          n: [`Steps to a loss below 0.001: ${stepsV('adagrad')} for AdaGrad (η = ${a[1].info.lr}) and ${stepsV('rmsprop')} for RMSProp (η = ${eta}). Plain descent needs ${stepsV('gd')} (η = ${straight('gd')[1].info.lr}).`] }] };
    },
    adam() {
      const S = surf('bowl', NARROW), p = valley('adam'), q = p[1], I = q.info, g = I.g, eta = I.lr, box = zoom([-1.05, -0.2], 1.4), pic = f => (ctx, w, h, C) => f(ctx, land(ctx, w, h, C, S, box), C, w, h);
      const ok = [0, 1].every(i => same(0.1 * rd(g[i], 2), I.m[i], 3) && same(0.001 * rd(g[i], 2) ** 2, I.v[i], 4) && same(rd(I.m[i], 3) / 0.1, I.mh[i], 2) && same(rd(I.v[i], 4) / 0.001, I.vh[i], 1) && same(-eta * rd(I.mh[i], 2) / Math.sqrt(rd(I.vh[i], 1)), I.d[i], 2));
      const T = [...Array(30)].map((_, i) => i + 1), plot = (ctx, w, h, C, fixed) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 30, y0: -3.5, y1: 8.5 }, { x: 'step', y: 'along y', yt: [[0, '0'], [5, '5']], xt: [[1, '1']] }); K.seg(ctx, v, [0, 0], [30, 0], C.line, 1.2); K.line(ctx, v, T.map(t => [t, p[t].info.g[1]]), C.ink2, 2, [4, 3]); K.line(ctx, v, T.map(t => [t, p[t].info.m[1]]), fixed ? PG.rgba(C.teal, 0.45) : C.teal, 2.6); if (fixed) K.line(ctx, v, T.map(t => [t, p[t].info.mh[1]]), C.rose, 2.8); K.ring(ctx, v, [1, fixed ? I.mh[1] : I.m[1]], C, 5.5); return v; };
      return { ok, loop: { from: 1, to: 4, ask: stop, back: 'Yes: do steps 1 to 4 again', on: '' }, list: [
        { t: 'Slope', d: 'Measure the gradient where you stand.', alt: 'The start point and the downhill direction', tex: 'g_k=\\nabla f(\\theta_{k-1})',
          draw: pic((ctx, v, C) => { const u = unit(neg(g), 0.95); arrow(ctx, v, P, u, C.ink, C, { dash: [5, 4], lw: 2.2 }); here(ctx, v, P, C, 'start'); say(ctx, 'downhill', v.X(P[0] + u[0]) + 9, v.Y(P[1] + u[1]), C); }),
          n: [`Back in the slanted valley, κ = ${NARROW}. Follow update 1, from the start ${at(P)}.`, N(`g = (${f2(g[0])}, ${f2(g[1])})`)] },
        { t: 'Two averages', d: 'm averages the slopes, v averages their squares. Both start at 0.', alt: 'The slope along y and its average m, which starts far too low', tex: '\\begin{gathered}m_k=\\beta_1 m_{k-1}+(1-\\beta_1)\\,g_k\\\\v_k=\\beta_2 v_{k-1}+(1-\\beta_2)\\,g_k^2\\end{gathered}',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C, false); say(ctx, 'slope g', v.X(5.5), v.Y(6.9), C, { color: C.ink2 }); say(ctx, 'average m', v.X(13), v.Y(3.1), C, { color: C.teal }); },
          n: [W(`m: 0.1 · ${p2(g[0])} = ${f3(I.m[0])}, 0.1 · ${f2(g[1])} = ${f3(I.m[1])}`), W(`v: 0.001 · ${p2(g[0])}² = ${K.f(I.v[0], 4)}, 0.001 · ${f2(g[1])}² = ${K.f(I.v[1], 4)}`), 'Both are far too small, because they started at 0.'] },
        { t: 'Correct', d: 'Divide by the share of the average that is filled so far.', alt: 'The corrected average starts at the slope itself', tex: '\\hat m_k=\\frac{m_k}{1-\\beta_1^k},\\quad\\hat v_k=\\frac{v_k}{1-\\beta_2^k}',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C, true); say(ctx, 'corrected m̂', v.X(9), v.Y(5.4), C, { color: C.rose }); },
          n: [`At step 1 the shares are ${N('1 − 0.9 = 0.1')} and ${N('1 − 0.999 = 0.001')}.`, W(`m̂: ${f3(I.m[0])} / 0.1 = ${f2(I.mh[0])}, ${f3(I.m[1])} / 0.1 = ${f2(I.mh[1])}`), W(`v̂: ${K.f(I.v[0], 4)} / 0.001 = ${K.f(I.vh[0], 1)}, ${K.f(I.v[1], 4)} / 0.001 = ${K.f(I.vh[1], 1)}`)] },
        { t: 'Step', d: 'Direction from m̂, size from √v̂.', alt: 'Adam steps diagonally, the plain step is much longer', tex: '\\theta_k=\\theta_{k-1}-\\frac{\\eta\\,\\hat m_k}{\\sqrt{\\hat v_k}+\\epsilon}',
          draw: pic((ctx, v, C) => { arrow(ctx, v, P, neg(g).map(z => z * eta), C.ink, C, { dash: [5, 4], lw: 2.2 }); arrow(ctx, v, P, I.d, C.rose, C, { lw: 3.4 }); here(ctx, v, P, C); say(ctx, 'plain, −ηg', v.X(P[0] - eta * g[0]) + 8, v.Y(P[1] - eta * g[1]) - 4, C); say(ctx, 'Adam', v.X(P[0] + I.d[0]) + 9, v.Y(P[1] + I.d[1]) - 6, C, { color: C.rose }); }),
          n: [`Here η = ${eta}.`, W(`Δx = −${eta} · ${p2(I.mh[0])} / √${K.f(I.vh[0], 1)} = ${f2(I.d[0])}`), W(`Δy = −${eta} · ${f2(I.mh[1])} / √${K.f(I.vh[1], 1)} = ${f2(I.d[1])}`), 'The first step is about η long along x and along y, steep or not. (Only a slope of almost zero gives less.)'] }] };
    },
    newton() {
      const S = surf('bowl', NARROW), p = valley('newton'), q = p[1], a = once('newtonParts', () => A.anatomy('newton', p, 1)), T = a.parts.terms, L = a.eig, lam = a.lam, cur = L.map(l => l + lam), sl = T.map(t => Math.abs(t.w) * (t.ev + lam)), dist = T.map(t => Math.abs(t.w)), g = a.g;
      const ok = T.every((t, i) => same(rd(sl[i], 3) / rd(cur[i], 3), dist[i], 2) && same(L[i] + lam, cur[i], 3)) && [0, 1].every(i => same(P[i] + rd(q.info.d[i], 2), q.x[i], 2)), E = T.map(t => t.c), mid = [P[0] + E[0][0], P[1] + E[0][1]], pic = f => (ctx, w, h, C) => f(ctx, land(ctx, w, h, C, S, FULL), C, w, h);
      return { ok, loop: { from: 1, to: 3, ask: stop, back: 'Yes: do steps 1 to 3 again', on: 'no' }, list: [
        { t: 'Slope', d: 'Measure the gradient, and split it: across the valley and along it.', alt: 'The slope across the valley is large, the slope along it small', tex: 'g_k=\\nabla f(\\theta_{k-1})',
          draw: pic((ctx, v, C) => { arrow(ctx, v, P, unit(E[0], 1.25), C.rose, C); arrow(ctx, v, P, unit(E[1], 0.75), C.teal, C, { lw: 2.6 }); here(ctx, v, P, C); const u = unit(E[0], 1.25), z = unit(E[1], 0.75); say(ctx, 'steep', v.X(P[0] + u[0]) + 10, v.Y(P[1] + u[1]) + 4, C, { color: C.rose }); say(ctx, 'gentle', v.X(P[0] + z[0]) + 8, v.Y(P[1] + z[1]) - 5, C, { color: C.teal }); }),
          n: [`At the start ${at(P)}: ${N(`g = (${f2(g[0])}, ${f2(g[1])})`)}.`, `Its slope is ${N(f3(sl[0]))} across the valley and ${N(f3(sl[1]))} along it.`] },
        { t: 'Curvature', d: 'Ask how fast the slope itself changes. That is the Hessian H.', alt: 'Cross-sections: a sharp bend across the valley, a gentle one along it', tex: 'H_k=\\nabla^2 f(\\theta_{k-1})',
          draw: (ctx, w, h, C) => { const v = PG.view({ x0: -1.7, x1: 1.7, y0: -0.35, y1: 4.3 }, w, h, { pad: 6 }); K.curve(ctx, v, t => { const y = L[0] * t * t / 2; return y < 4 ? y : NaN; }, C.rose, 3); K.curve(ctx, v, t => L[1] * t * t / 2, C.teal, 3, [7, 4]); star(ctx, v.X(0), v.Y(0), 8, C); say(ctx, 'across', v.X(0.86), v.Y(2.0), C, { color: C.rose }); say(ctx, 'along', v.X(1.12), v.Y(0.55), C, { color: C.teal }); },
          n: [`The two curvatures (the <b>eigenvalues</b> of H) are ${N(f3(L[0]))} across and ${N(f3(L[1]))} along.`, `The lab adds a little damping, λ = ${lam}, so they become ${N(f3(cur[0]))} and ${N(f3(cur[1]))}.`] },
        { t: 'Divide', d: 'Slope divided by curvature is the distance to the bottom. The small λ makes the step a tiny bit shorter.', alt: 'Two legs: across the valley, then along it, to the lowest point', tex: '\\theta_k=\\theta_{k-1}-\\eta\\,(H_k+\\lambda I)^{-1}g_k',
          draw: pic((ctx, v, C) => { arrow(ctx, v, P, E[0], C.rose, C); arrow(ctx, v, mid, E[1], C.teal, C); here(ctx, v, P, C); say(ctx, f2(dist[0]), v.X(P[0] + E[0][0] / 2) - 9, v.Y(P[1] + E[0][1] / 2) + 6, C, { align: 'right', color: C.rose }); say(ctx, f2(dist[1]), v.X(mid[0] + E[1][0] / 2) + 5, v.Y(mid[1] + E[1][1] / 2) + 13, C, { color: C.teal }); }),
          n: [W(`across: ${f3(sl[0])} / ${f3(cur[0])} = ${f2(dist[0])}`), W(`along: ${f3(sl[1])} / ${f3(cur[1])} = ${f2(dist[1])}`), 'A gentle slope can still be far from the bottom. The curvature tells.'] },
        { t: 'Done', d: 'On a perfect bowl, one jump is enough.', alt: 'One jump of Newton’s method and the zig-zag of gradient descent', tex: '\\nabla f(\\theta)\\approx 0',
          draw: (ctx, w, h, C) => { const v = land(ctx, w, h, C, S, FULL), z = valley('gd'); trace(ctx, v, z, steps('gd'), C.slate, C, { lw: 1.6 }); arrow(ctx, v, P, q.info.d, C.gold, C, { lw: 3.6 }); here(ctx, v, P, C); key(ctx, w, h, C, [['Newton', C.gold], ['plain', C.slate]]); },
          n: [`Turned back into x and y, the two moves give ${N('+' + f2(q.info.d[0]))} and ${N(f2(q.info.d[1]))}.`, W(`x: ${f2(P[0])} + ${f2(q.info.d[0])} = ${f2(q.x[0])}`), W(`y: ${f2(P[1])} − ${f2(-q.info.d[1])} = ${f2(q.x[1])}`), `One step instead of ${steps('gd')}. With λ = 0 it would land exactly on the star.`] }] };
    }
  };

  /* ---------- the worked examples beside or under the charts ---------- */
  const WORK = {
    // what a gradient is: nudge one parameter and see how the loss changes
    start() {
      const S = surf('bowl', NARROW), g = S.g(...P), f0 = S.f(...P), f1 = [0, 1].map(i => { const x = P.slice(); x[i] += 0.01; return S.f(...x); }), df = f1.map(f => rd(rd(f, 3) - rd(f0, 3), 3));
      return { ok: [0, 1].every(i => rd(df[i] / 0.01, 1) === rd(g[i], 1)), alt: 'The start point with a nudge to the right and a nudge up',
        draw: (ctx, w, h, C) => { const v = land(ctx, w, h, C, S, zoom(P, 0.85)); arrow(ctx, v, P, [0.42, 0], C.teal, C); arrow(ctx, v, P, [0, 0.36], C.rose, C); here(ctx, v, P, C); say(ctx, 'nudge x', v.X(P[0]) + 16, v.Y(P[1]) + 17, C, { color: C.teal }); say(ctx, 'nudge y', v.X(P[0]) - 8, v.Y(P[1] + 0.36) - 12, C, { color: C.rose }); },
        intro: `<b>The gradient in numbers.</b> Stand at ${at(P)}, where the loss is ${N(f3(f0))}, and nudge one parameter at a time by 0.01.`,
        steps: [`Nudge x: the loss becomes ${N(f3(f1[0]))}. Change per unit: ${W(`${f3(df[0])} / 0.01 = ${K.f(df[0] / 0.01, 1)}`)}.`, `Nudge y: the loss becomes ${N(f3(f1[1]))}. Change per unit: ${W(`${f3(df[1])} / 0.01 = ${K.f(df[1] / 0.01, 1)}`)}.`],
        so: `Put the two slopes together and you have the <b>gradient</b>, here about ${N(`(${K.f(df[0] / 0.01, 1)}, ${K.f(df[1] / 0.01, 1)})`)}. It points uphill, so plain gradient descent moves against it. Methods with a memory can move uphill for a moment.` };
    },
    // why one rate is fine in one valley and too large in another
    gd() {
      const eta = 0.3, ks = [40, 50], lam = ks.map(k => surf('bowl', k)).map(S => M.eigSym(S.h()).values[0]), fac = lam.map(l => 1 - eta * l), D = ks.map(k => valley('gd', k).slice(0, 13).map(q => -Math.sin(0.5) * q.x[0] + Math.cos(0.5) * q.x[1]));
      return { ok: fac.every((f, i) => same(1 - eta * rd(lam[i], 2), f, 2)) && lam.every(l => same(2 / rd(l, 2), 2 / l, 2)), alt: 'Distance from the valley floor over the steps: shrinking for κ = 40, growing for κ = 50',
        draw: (ctx, w, h, C) => { const m = Math.max(...D.flat().map(Math.abs)) * 1.1, v = K.axes(ctx, w, h, C, { x0: 0, x1: 12, y0: -m, y1: m }, { x: '', y: 'distance, step by step' }); K.seg(ctx, v, [0, 0], [12, 0], C.ink2, 1); K.line(ctx, v, D[1].map((d, i) => [i, d]), C.rose, 2, [5, 3]); K.line(ctx, v, D[0].map((d, i) => [i, d]), C.slate, 2.4); key(ctx, w, h, C, [['κ = 40', C.slate], ['κ = 50', C.rose, [4, 3]]]); },
        intro: '<b>Why the same η can fail.</b> Across a valley like this, every step multiplies the distance from the floor by 1 − ηλ. Here λ is the curvature: how sharply the walls bend.',
        steps: [`κ = 40: λ = ${f2(lam[0])}, so ${W(`1 − ${eta} · ${f2(lam[0])} = ${f2(fac[0])}`)}. The minus sign means the other wall, a little closer.`, `κ = 50: λ = ${f2(lam[1])}, so ${W(`1 − ${eta} · ${f2(lam[1])} = ${f2(fac[1])}`)}. Every step lands further out.`],
        so: `So η must stay below 2/λ: for κ = 50 that is ${W(`2 / ${f2(lam[1])} = ${f2(2 / lam[1])}`)}, for our κ = 40 it is ${W(`2 / ${f2(lam[0])} = ${f2(2 / lam[0])}`)}. Point at the map in the lab: the Inspector shows this limit. It is exact for a bowl and a guide elsewhere.` };
    },
    // the same update with one change
    momentum() {
      const S = surf('bowl', WIDE), k = 8, p = valley('nesterov', WIDE), m = valley('momentum', WIDE), I = p[k].info, u = [0, 1].map(i => I.g[i] + HP.mu * I.v[i]), eta = I.lr;
      const across = q => -Math.sin(0.5) * q.x[0] + Math.cos(0.5) * q.x[1], over = r => -Math.min(...r.slice(0, 60).map(across));
      return { ok: [0, 1].every(i => same(rd(I.g[i], 2) + HP.mu * rd(I.v[i], 2), u[i], 2) && same(-eta * rd(u[i], 2), I.d[i], 2)), alt: 'The paths of momentum and Nesterov momentum: Nesterov swings less far',
        draw: (ctx, w, h, C) => { const v = land(ctx, w, h, C, S, { x0: -2.4, x1: 0.8, y0: -1.75, y1: 0.95 }); trace(ctx, v, m, 25, C.blue, C, { lw: 2.2 }); trace(ctx, v, p, 25, C.purple, C, { dots: 1.8 }); here(ctx, v, P, C); key(ctx, w, h, C, [['momentum', C.blue], ['Nesterov', C.purple]]); },
        intro: `<b>Nesterov momentum</b> keeps the same velocity, but steps along ${N('g + μv')} instead of v. It counts the newest slope more, as if it had already moved ahead, so it brakes sooner. Its own update ${k}, at ${at(p[k - 1].x)}:`,
        steps: [`Slope ${at(I.g)}, velocity ${at(I.v)}.`, `Look ahead: ${W(`${f2(I.g[0])} + 0.9 · ${p2(I.v[0])} = ${f2(u[0])}`)} and ${W(`${f2(I.g[1])} + 0.9 · ${p2(I.v[1])} = ${f2(u[1])}`)}.`, `Step: ${W(`−${eta} · ${p2(u[0])} = ${f2(I.d[0])}`)} and ${W(`−${eta} · ${p2(u[1])} = ${f2(I.d[1])}`)}.`],
        so: `Momentum swings ${N(f2(over(m)))} past the valley floor, Nesterov only ${N(f2(over(p)))}. In a narrower valley (κ = 40) that saves steps: ${steps('nesterov')} against ${steps('momentum')}.` };
    },
    // the update the lab opens on
    adam() {
      const S = surf('bowl', NARROW), k = 8, p = valley('adam'), I = p[k].info, c = [1 - HP.b1 ** k, 1 - HP.b2 ** k], eta = I.lr;
      return { ok: same(rd(I.m[0], 3) / rd(c[0], 3), I.mh[0], 2) && same(-eta * rd(I.mh[0], 2) / Math.sqrt(rd(I.vh[0], 1)), I.d[0], 2), alt: 'The path of Adam: diagonal, a small overshoot, then into the lowest point',
        draw: (ctx, w, h, C) => { const v = land(ctx, w, h, C, S, { x0: -2.4, x1: 0.8, y0: -1.75, y1: 0.95 }); trace(ctx, v, p, steps('adam'), C.rose, C, { dots: 1.8 }); here(ctx, v, P, C); K.ring(ctx, v, p[k].x, C, 7); say(ctx, 'update 8', v.X(p[k].x[0]) + 10, v.Y(p[k].x[1]) - 9, C); },
        intro: `<b>Later, at update ${k},</b> both averages have a memory. These are the numbers the lab opens on, along x.`,
        steps: [`The share is now ${W(`1 − 0.9⁸ = ${f3(c[0])}`)}, so ${W(`m̂ = ${f3(I.m[0])} / ${f3(c[0])} = ${f2(I.mh[0])}`)}.`, `v̂ is ${N(K.f(I.vh[0], 1))}. The step is ${W(`−${eta} · ${p2(I.mh[0])} / √${K.f(I.vh[0], 1)} = ${f2(I.d[0])}`)}.`, `The slope itself is only ${N(f2(I.g[0]))} by now. Its memory keeps Adam moving.`],
        so: `Adam runs a little past the floor, turns, and gets below 0.001 after ${steps('adam')} steps.` };
    },
    // pure Newton walks into a saddle; the damped one of the lab does not
    newton() {
      const S = surf('saddle'), g = S.g(...R), H = S.h(...R), pure = [0, 1].map(i => R[i] - g[i] / H[i][i]), p = run('newton', { s: 'saddle', x: R, n: 100 }), I = p[1].info, box = { x0: -2, x1: 2, y0: -2, y1: 2 };
      const ok = [0, 1].every(i => same(R[i] - rd(g[i], 3) / rd(H[i][i], 2), pure[i], 2) && same(R[i] - rd(g[i], 3) / rd(H[i][i] + I.lam, 2), p[1].x[i], 2));
      return { ok, alt: 'On a saddle, pure Newton jumps to the pass in the middle; the damped step goes toward a lowest point',
        draw: (ctx, w, h, C) => { const v = land(ctx, w, h, C, S, box); arrow(ctx, v, R, [pure[0] - R[0], pure[1] - R[1]], C.ink, C, { dash: [5, 4], lw: 2.2 }); arrow(ctx, v, R, I.d, C.gold, C, { lw: 3.4 }); here(ctx, v, R, C); say(ctx, 'pure', v.X(pure[0]) - 4, v.Y(pure[1]) + 14, C, { align: 'center' }); say(ctx, 'damped', v.X(p[1].x[0]) - 10, v.Y(p[1].x[1]) - 11, C, { align: 'center' }); },
        intro: `<b>When it fails: a saddle.</b> A mountain pass goes up one way and down the other. Its slope is zero, but it is not a lowest point. Start at ${at(R)}, with slope ${N(`(${f3(g[0])}, ${f3(g[1])})`)} and curvatures ${N(`${f2(H[0][0])}`)} and ${N(f2(H[1][1]))}.`,
        steps: [`Pure Newton (not in the lab): ${W(`x: ${f2(R[0])} − (${f3(g[0])}) / ${f2(H[0][0])} = ${f2(pure[0])}`)} and ${W(`y: ${f2(R[1])} − (${f3(g[1])}) / (${f2(H[1][1])}) = ${f2(pure[1])}`)}. That is almost exactly the pass, at (0, 0).`,
          `The lab adds λ = ${f2(I.lam)}, so that both curvatures become positive: ${W(`y: ${f2(R[1])} − (${f3(g[1])}) / ${f2(H[1][1] + I.lam)} = ${f2(p[1].x[1])}`)}.`],
        so: `Damping points the step downhill. The step can still be too long, so the loss may rise for a moment. From this start, the damped run gets within 0.001 of the lowest loss after ${hit(p, S)} steps.` };
    },
    // the price of an optimizer: how much it must store
    choose() {
      const rows = [['Plain', 0, '0', 'slate'], ['Momentum', 4, '4 MB', 'blue'], ['Adam', 8, '8 MB', 'rose'], ['Newton', 4e6, '4 TB', 'gold']];
      return { ok: 1e6 * 4 / 1e6 === rows[1][1] && 1e6 * 1e6 * 4 / 1e12 === 4, alt: 'Extra memory for a million parameters: nothing, 4 megabytes, 8 megabytes, 4 terabytes',
        draw: (ctx, w, h, C) => { K.hbars(ctx, w, h - 16, C, rows.map(([name, v, text, c]) => ({ name, v: v ? Math.log10(1 + v) : 0, text, color: C[c] })), { name: 80, num: 40 }); PG.text(ctx, 'extra memory, log scale', w / 2, h - 11, { C, size: 11, align: 'center', color: C.ink2 }); },
        intro: '<b>Fewest steps is not cheapest.</b> A small neural network has about a million parameters. Count what each method must remember, at 4 bytes per number.',
        steps: ['Momentum, AdaGrad and RMSProp keep one number per parameter: 1 million, or 4 megabytes (MB).', 'Adam keeps two, m and v: 8 MB.', `Newton keeps a table with a row and a column per parameter: ${W('1,000,000 × 1,000,000 = 10¹²')} numbers, or 4 terabytes (TB).`],
        so: 'So Newton’s method is for a few parameters. Large models need the cheap methods, such as momentum or Adam.' };
    }
  };
  const PICK = {
    gd() { const r = [0.03, 0.11, 0.3, 0.34].map(e => [e, steps('gd', NARROW, e), valley('gd', NARROW, LONG, e).diverged]); return `Raise η until the loss keeps growing, then go back a little. In this valley η = ${r[0][0]} needs ${words(r[0][1])} steps, ${r[1][0]} needs ${words(r[1][1])}, ${r[2][0]} needs ${words(r[2][1])}, and ${r[3][0]} ${r[3][2] ? 'runs away (it <b>diverges</b>)' : `needs ${words(r[3][1])}`}.`; },
    noise() { const S = surf('linreg'), gap = b => { const p = run('gd', { s: 'linreg', x: Q, n: 150, batch: b }).slice(-50); return p.reduce((s, q) => s + q.f - low(S), 0) / 50; }; return `Larger batches wander less but cost more per step. In this run, over the last 50 steps, the loss stays on average ${f3(gap(1))} above the lowest for batch 1, ${f3(gap(4))} for 4 and ${f3(gap(16))} for 16. To settle fully, lower η as you go.`; },
    momentum() { const n = [0, 0.5, 0.9, 0.98].map(mu => once('mu' + mu, () => hit(A.run(surf('bowl', WIDE), 'momentum', P.slice(), LONG, { lr: 0.03, hp: Object.assign({}, HP, { mu }), seed: SEED }), surf('bowl', WIDE)))); return `Start at μ = 0.9. Here, with η = 0.03, μ = 0, 0.5, 0.9 and 0.98 need ${n.slice(0, 3).map(words).join(', ')} and ${words(n[3])} steps: too much memory swings back and forth.`; },
    adaptive: () => 'Start with ρ = 0.9 and change η first. For RMSProp, η is roughly the size of a step in every direction, so think of how far you want to move at a time.',
    adam: () => 'Keep β₁ = 0.9 and β₂ = 0.999 and change only η. For neural networks people usually start at 0.001. The lab uses larger values, because its maps are a few units wide.',
    newton: () => 'η = 1 is the full jump. Take it smaller if the surface is far from a bowl. The lab raises λ by itself when a curvature is not positive.'
  };

  /* ---------- the race (first lesson) and the comparison (last lesson) ---------- */
  const RACE = ['gd', 'momentum', 'rmsprop', 'adam'], SHORT = { gd: 'plain', momentum: 'momentum', rmsprop: 'RMSProp', adam: 'Adam' };
  const film = () => { const S = surf('bowl', NARROW); return [
    [(ctx, w, h, C) => { const at3 = hill(ctx, w, h, C, S), a = at3(0, 0, 0.01), b = at3(P[0], P[1], 0.015); star(ctx, a[0], a[1], 8, C); ctx.beginPath(); ctx.arc(b[0], b[1], 5, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.stroke(); say(ctx, 'start', b[0] + 9, b[1] - 9, C); }, '<b>The surface.</b> Two parameters, x and y. The height is the loss (on a log scale). This one is a narrow valley.', 'A narrow valley seen from the side'],
    [(ctx, w, h, C) => { const v = land(ctx, w, h, C, S, FULL, { faint: 0.45 }); here(ctx, v, P, C, 'start'); say(ctx, 'lowest', v.X(0) + 11, v.Y(0) + 14, C); }, '<b>The map.</b> The same valley from above. Along a <b>contour line</b> the loss stays the same. The star is the lowest point.', 'The same valley as a contour map'],
    [(ctx, w, h, C) => { const v = land(ctx, w, h, C, S, FULL, { star: false }); [[-2, 1.4], [-0.9, 1.5], [0.3, 1.6], [1.6, 1.9], [-1.8, -1.9], [-0.5, -1.7], [0.7, -1.3], [1.9, -0.7]].forEach(x => { const g = S.g(...x); arrow(ctx, v, x, unit(neg(g), 0.62), C.ink, C, { lw: 2 }); }); star(ctx, v.X(0), v.Y(0), 8, C); }, '<b>The slope.</b> The arrows point <b>downhill</b>, straight across the contour lines. They hardly point at the star: that is the difficulty.', 'Arrows point downhill at eight places'],
    [(ctx, w, h, C) => { const v = land(ctx, w, h, C, S, { x0: -2.35, x1: 0.75, y0: -1.8, y1: 0.75 }); RACE.forEach((k, i) => trace(ctx, v, valley(k, NARROW, 100), 100, C[COLOR[k]], C, { lw: [1.4, 1.8, 2.6, 2.6][i], dash: [null, null, [8, 4], [2, 4]][i], end: false })); here(ctx, v, P, C); star(ctx, v.X(0), v.Y(0), 8, C); }, `<b>The race.</b> Four optimizers, one start: ${RACE.map(k => `<span style="white-space:nowrap">${swatch(k, SHORT[k])}</span>`).join(', ')}. Each takes its own way down.`, 'Four paths from the same start']]; };
  // every method on four surfaces, 1000 steps, the lab's start (P in the valley) and learning rates
  const ROWS = { bowl: 'Narrow valley', rosenbrock: 'Curved valley', beale: 'Plateau and walls', saddle: 'Saddle' };
  const COLS = { gd: 'Plain', momentum: 'Momen\u00ADtum', nesterov: 'Neste\u00ADrov', adagrad: 'AdaGrad', rmsprop: 'RMSProp', adam: 'Adam', newton: 'Newton' };
  const long = (s, k) => run(k, s === 'bowl' ? { kappa: NARROW, x: P, n: LONG } : { s, n: LONG }), surfOf = s => surf(s, s === 'bowl' ? NARROW : undefined);
  const setOf = (s, on, more) => Object.assign(s === 'bowl' ? { s, kappa: NARROW, theta: 0.5, x0: P[0], y0: P[1], on } : { s, on }, more || {});
  const KAPPAS = [1, 10, 40, 50], RATES = [[0.03, 'too small'], [0.3, 'good'], [0.34, 'too large']];

  /* ---------- the lessons ---------- */
  const FAMILY = { gd: 'gd', momentum: 'momentum', nesterov: 'momentum', adagrad: 'adaptive', rmsprop: 'adaptive', adam: 'adam', newton: 'newton' };
  const T = {
    title: 'Optimizers, from zero',
    lead: 'How a model learns by walking downhill, and seven ways to walk. Every number is from a real run, and every button opens the same run in the lab above.',
    lab(s) {   // the lab's settings → the lesson that fits them
      if ((s.mx === 'inside' || s.mx === 'story') && FAMILY[s.io]) return FAMILY[s.io];
      if ((s.s === 'linreg' && +(s.batch || 8) < 40) || +s.noise > 0) return 'noise';
      const on = String(s.on || '').split(',').filter(k => FAMILY[k]), fam = [...new Set(on.map(k => FAMILY[k]))].filter(f => f !== 'gd');
      return !on.length ? null : !fam.length ? 'gd' : fam.length === 1 ? fam[0] : on.length === KEYS.length ? 'choose' : 'start';
    },
    lessons: [
      { id: 'start', short: 'Start here', title: 'What an optimizer does', color: 'teal', aspect: '4/3',
        def: 'A model has adjustable numbers, its <b>parameters</b>. The <b>loss</b> is one number that says how wrong the model is. An <b>optimizer</b> is a rule that changes the parameters, step by step, to make the loss small.',
        idea: 'With two parameters you can draw the loss as a landscape, the <b>loss surface</b>. The optimizer cannot see the landscape. It only feels the slope under its feet, the <b>gradient</b>, and takes a step. The <b>learning rate</b> η (“eta”) sets how large the steps are.',
        film,
        how: ['<b>Settings:</b> choose a loss surface, switch optimizers on, and set the η of each. In Run, <b>Reset</b>, then <b>Play</b> or <b>Step</b>. “Show up to step” jumps.', '<b>Pictures:</b> the map with the paths, how far the loss is above its lowest value at every step, and a leaderboard with the loss itself. Drag the white start marker to move it.', '<b>Inspector:</b> click a dot on a path to see how that step was computed. Point at any other place for its slope and curvature.', '<b>Tabs on top:</b> Inside the update opens one step as a diagram, Step by step replays it, and Guess the winner tests you.'],
        table: { metric: 'result', note: 'The learning rate decides a lot. The same start and the same rule (the next lesson) with three values of η, 100 steps each: it creeps, it arrives, or it jumps further out every time (it <b>diverges</b>). Click a picture to open it in the lab.',
          rows: [['v', 'η']], cols: RATES.map(([e, s]) => [String(e), `${e}, ${s}`, e === 0.3 ? 'green' : 'rose']),
          score: (_, e) => { const p = valley('gd', NARROW, 100, +e); return p.diverged ? -1 : Math.max(0, hit(p, surf('bowl', NARROW))); }, show: s => (s < 0 ? 'diverges' : s ? `there at step ${s}` : 'not there yet'), hi: s => s > 0,
          draw: (_, e) => (ctx, w, h, C) => { const v = land(ctx, w, h, C, surf('bowl', NARROW), FULL, { lines: 9 }); trace(ctx, v, valley('gd', NARROW, 100, +e), +e > 0.316 ? 16 : 100, C.slate, C, { lw: 1.9, end: +e < 0.1 }); here(ctx, v, P, C); },
          set: (_, e) => setOf('bowl', 'gd', Object.assign({ n: 100 }, +e === 0.3 ? {} : { lrs: 'gd:' + e })),   // 0.3 is the lab's own value: it is not in the link
          watch: (_, e) => ({ 0.03: 'η = 0.03: no zig-zag, but tiny steps along the valley. After 100 steps it is still on its way.', 0.3: 'η = 0.3: it zig-zags, and arrives. The leaderboard says when it got within 10⁻³ (0.001).', 0.34: 'η = 0.34: every jump lands further out, and the leaderboard says “diverged”.' })[+e] + ' Move the learning rate slider and compare.' },
        set: setOf('bowl', RACE.join(), { n: 100 }), run: 'Slow',
        watch: 'Four optimizers leave the same start. One zig-zags, one swings, two go diagonally. Then click any dot on a path and read the Inspector.',
        ask: ['Real models have millions of parameters. Does this still help?', () => 'Yes. The rules are the same with any number of parameters: one slope, and one step, for each. Only the picture is limited to two. Narrow valleys, flat places and passes are found in large models too.'] },

      { id: 'gd', short: 'Gradient descent', title: 'Gradient descent', color: 'slate', aspect: '4/3', choose: '<b>η</b>, the learning rate',
        def: '<b>Gradient descent</b> (GD in the lab, “plain” in the pictures here) measures the slope and takes a step straight downhill, again and again. The step is the slope times the learning rate η.',
        idea: 'Steep place, long step. Flat place, short step. The other methods in this lab are changes to this one rule.',
        sym: '\\(\\theta\\) (“theta”) holds the parameters, here \\((x, y)\\), and \\(\\theta_k\\) is where they are after step \\(k\\). \\(f\\) is the loss and \\(\\nabla f\\) its gradient: one slope per parameter. \\(g_k\\) is the gradient used in step \\(k\\).',
        good: 'round bowls; simple and cheap', bad: 'narrow valleys, where it zig-zags; flat places, where it crawls',
        table: { metric: 'result', note: 'The same start and the same η = 0.3 in four valleys. κ (“kappa”), the <b>condition number</b>, is the largest curvature divided by the smallest: the larger, the narrower the valley. Click a picture to open it in the lab.',
          rows: [['v', 'η = 0.3']], cols: KAPPAS.map(k => [String(k), k === 1 ? 'Round, κ = 1' : `κ = ${k}`, k === 50 ? 'rose' : 'slate']),
          score: (_, k) => { const p = valley('gd', +k); return p.diverged ? -1 : hit(p, surf('bowl', +k)); }, show: s => (s < 0 ? 'diverges' : `${s} steps`), hi: s => s >= 0,
          draw: (_, k) => (ctx, w, h, C) => { const v = land(ctx, w, h, C, surf('bowl', +k), FULL, { lines: 9 }); trace(ctx, v, valley('gd', +k), +k === 50 ? 14 : 60, C.slate, C, { lw: 1.9, end: false }); here(ctx, v, P, C); },
          set: (_, k) => setOf('bowl', 'gd', { kappa: +k, n: 150 }), watch: (_, k) => (+k === 50 ? 'κ = 50: the same η is now too large. Every jump lands further out, and the leaderboard says “diverged”. Lower η until it settles.' : `κ = ${k}. Read the leaderboard, then move the condition number κ and watch the path change.`) },
        set: setOf('bowl', 'gd', { n: 60 }), run: 'Slow',
        watch: 'The path jumps from wall to wall and creeps along the valley. When it is done, raise η a little: beyond 0.316 it flies off.',
        ask: ['The arrow is the steepest way down. Why does it not lead straight to the lowest point?', () => 'Because in a narrow valley the steepest way down points almost straight across, not along the floor. In a round bowl (κ = 1) it leads to the lowest point from everywhere.'] },

      { id: 'noise', short: 'Noisy slopes', title: 'Stochastic gradient descent', color: 'purple', aspect: '4/3', choose: 'the <b>batch size</b> B, and η',
        def: '<b>Stochastic gradient descent (SGD)</b> is gradient descent with a slope estimated from a few randomly drawn data points, a <b>batch</b> or minibatch, instead of all of them. Stochastic means random.',
        idea: 'The loss of a real model is an average over all its data. Here a line y = wx + b is fitted to 40 made-up points, so the two parameters are w and b. Using a few points per step gives a rough slope, but a very cheap one.',
        sym: '\\(\\hat y_i\\) is the prediction of the line for point \\(i\\), and \\(y_i\\) the true value. \\(B\\) is the number of points in the batch. The loss is the mean squared error over the 40 points. \\(\\theta=(w,b)\\).',
        good: 'large data: many cheap steps instead of a few expensive ones', bad: 'it keeps wandering while η stays the same',
        set: { s: 'linreg', on: 'gd', batch: 1, x0: Q[0], y0: Q[1], n: 150 }, run: 'Slow',
        watch: 'Every step uses one random data point, so the path wanders. When it is done, set the batch size to 40: the path becomes smooth.',
        ask: ['Is noise only a problem?', () => { const S = surf('saddle'), n = z => hit(run('gd', { s: 'saddle', n: 150, noise: z }), S); return `No. A little noise can push you out of a bad place. On the lab’s saddle point surface, plain gradient descent needs ${n(0)} steps. With the gradient noise slider at σ = ${f2(0.2 * SADDLE_NOISE)}, which adds a random amount to every slope, it needs ${n(0.2 * SADDLE_NOISE)} (one run, seed ${SEED}; another random draw gives another number).`; }] },

      { id: 'momentum', short: 'Momentum', title: 'Momentum and Nesterov momentum', color: 'blue', aspect: '4/3', choose: '<b>μ</b> (“mu”), how much velocity is kept, and η',
        def: '<b>Momentum</b> gives the walker a <b>velocity</b>: a running sum of past slopes, in which older ones count less and less. Each step follows the velocity, not only the newest slope.',
        idea: 'Think of a heavy ball. Slopes that keep pointing the same way add up, and it speeds up. Slopes that flip from side to side cancel. The price is that a ball cannot stop at once.',
        sym: '\\(v_k\\) is the velocity after step \\(k\\); the first one is the first slope. \\(\\mu\\) is the momentum, here 0.9. This is the form used in PyTorch, a Python library for neural networks. Some books write \\(\\beta\\) for \\(\\mu\\), or multiply \\(g_k\\) by \\(1-\\mu\\) (then η must be larger).',
        good: 'narrow valleys and long gentle slopes; noise averages out', bad: 'overshooting: it swings past the lowest point when μ or η is large',
        set: setOf('bowl', 'gd,momentum,nesterov', { kappa: WIDE, n: 60, mx: 'inside', io: 'momentum' }),
        watch: 'Update 8, as in the lesson. The dashed arrow is the plain step, the colored one the real step. The bars show how much every past slope still contributes.',
        ask: ['How strong can the velocity get?', () => `If the slope stays the same, the sum 1 + 0.9 + 0.9² + … comes to ${K.f(1 / (1 - HP.mu), 0)}. So on a long even slope momentum moves ${K.f(1 / (1 - HP.mu), 0)} times as fast as plain descent with the same η. If the slope flips every step, the sum 1 − 0.9 + 0.9² − … is only ${f2(1 / (1 + HP.mu))}.`] },

      { id: 'adaptive', short: 'AdaGrad, RMSProp', title: 'AdaGrad and RMSProp', color: 'orange', aspect: '4/3', choose: '<b>η</b>, and for RMSProp <b>ρ</b> (“rho”), how slowly it forgets',
        def: '<b>AdaGrad</b> (adaptive gradient) and <b>RMSProp</b> (root mean square propagation) give <b>every parameter its own learning rate</b>. Parameters with large slopes get small rates, and those with small slopes get large ones.',
        idea: 'In a narrow valley one direction is steep and the other is gentle, so one η cannot suit both. These methods remember how steep each direction has been, and divide by it.',
        sym: '\\(s_k\\) is the record of squared slopes and \\(r\\) the rate, both with one number per parameter. \\(\\odot\\) means “multiply number by number”. \\(\\rho\\) is 0.9 here. \\(\\epsilon\\) (“epsilon”), 0.00000001, only prevents division by zero.',
        good: 'parameters with slopes of very different size, such as those of inputs that are rarely used', bad: 'AdaGrad: its rates only shrink, so it can stall. RMSProp: with a fixed η it keeps jittering near the end',
        note: 'AdaGrad: Duchi, Hazan and Singer, Journal of Machine Learning Research 12 (2011). RMSProp: Tieleman and Hinton, lecture 6.5 of Neural Networks for Machine Learning (2012).',
        set: setOf('bowl', 'gd,adagrad,rmsprop', { theta: 0, x0: V[0], y0: V[1], n: 100, mx: 'inside', io: 'rmsprop' }),
        watch: 'Update 8 of RMSProp, as in the lesson. The lower lane builds the rate: x and y get different ones. In the loss chart, RMSProp jumps up again near step 80: that is the jitter.',
        ask: ['Do they always beat plain descent?', () => { const n = k => hit(run(k, { kappa: NARROW, theta: 0.5, x: V, n: LONG }), surf('bowl', NARROW)); return `No. They set one rate for x and one for y, so they help most when the valley lies along x or y, as here. In a slanted valley every slope mixes the two, and the gain is lost. Turned by 29°, from the same start, plain descent needs ${n('gd')} steps, RMSProp ${n('rmsprop')} and AdaGrad ${n('adagrad')}. To see it in the lab, open the Classic tab, set “Valley angle” to 29° and Steps to 150, and read the leaderboard.`; }] },

      { id: 'adam', short: 'Adam', title: 'Adam', color: 'rose', aspect: '4/3', choose: '<b>η</b>. The memories β₁ and β₂ usually stay as they are',
        def: '<b>Adam</b> (adaptive moment estimation) combines the last two ideas: a <b>memory of the slopes</b>, like momentum, and a <b>rate for every parameter</b>, like RMSProp.',
        idea: 'Keep two running averages, one of the slopes and one of their squares. Both start at zero, so they are too small at first. Adam corrects that, and then steps.',
        sym: '\\(m_k\\) is the average slope (the <b>first moment</b>) and \\(v_k\\) the average squared slope (the <b>second moment</b>); this \\(v\\) is not a velocity. \\(\\beta_1=0.9\\) and \\(\\beta_2=0.999\\) say how much is kept. The hats \\(\\hat m,\\hat v\\) mark the corrected values: this is <b>bias correction</b>.',
        good: 'a good first choice for neural networks; works with little tuning', bad: 'not always the fastest: a well-tuned momentum can beat it',
        note: 'Adam: Kingma and Ba, International Conference on Learning Representations (2015), <a href="https://arxiv.org/abs/1412.6980" target="_blank" rel="noopener">arXiv:1412.6980</a>.',
        set: setOf('bowl', 'gd,adam', { n: 100, mx: 'inside', io: 'adam' }),
        watch: 'This is update 8. Press Reset in Run to see update 1, the one in the lesson’s steps 1 to 4: both averages are tiny, and the correction repairs them. Then press “Next update”.',
        ask: ['What would happen without the correction?', () => { const I = valley('adam')[1].info, raw = Math.abs(I.lr * I.m[0] / (Math.sqrt(I.v[0]) + HP.eps)); return `At step 1, m is 10 times too small, but √v is about ${K.f(1 / Math.sqrt(1 - HP.b2), 0)} times too small. The first step would be ${f2(raw)} long in each direction instead of ${f2(Math.abs(I.d[0]))}: about ${K.f(raw / Math.abs(I.d[0]), 1)} times too long.`; }] },

      { id: 'newton', short: 'Newton', title: 'Newton’s method', color: 'gold', aspect: '4/3', choose: '<b>η</b> (1 is the full jump); the lab sets the damping λ',
        def: '<b>Newton’s method</b> uses the slope and also the <b>curvature</b>: how fast the slope changes. From both it works out where the bottom should be, and jumps there.',
        idea: 'Near any point, a smooth surface looks a little like a bowl (the lab says “local quadratic model”). If you know how steep and how curved the bowl is, you can compute its lowest point.',
        sym: '\\(H\\) is the <b>Hessian</b>, the table of all second derivatives: it holds the curvature in every direction. \\(I\\) has ones on its diagonal, and \\(\\lambda\\) (“lambda”) is here the <b>damping</b>, a number added to every curvature. \\((\\;)^{-1}\\) is the inverse: multiplying \\(g\\) by it divides the slope by the curvature, direction by direction.',
        good: 'few parameters, near a smooth lowest point', bad: 'saddles and hilltops without damping; many parameters, because H gets huge',
        set: setOf('bowl', 'gd,newton', { n: 60 }), run: 'Slow',
        watch: () => `Newton lands almost on the star in one step, while plain descent zig-zags. Then choose the surface “Saddle point” and press Reset and Play. The lab starts closer to the ridge than the lesson does, so Newton needs ${hit(long('saddle', 'newton'), surfOf('saddle'))} steps there.`,
        ask: ['Does it always need only one step?', () => { const n = s => hit(long(s, 'newton'), surfOf(s)); return `No, only on a perfect bowl (with η = 1 and almost no damping). On the curved Rosenbrock valley the lab’s damped version needs ${n('rosenbrock')} steps, and on the Beale surface ${n('beale')}.`; }] },

      { id: 'choose', short: 'Which one?', title: 'Which optimizer should you use?', color: 'green',
        def: '<b>Choosing an optimizer</b> means weighing three things: how many steps it needs, what one step costs, and how much tuning it asks for. No method wins everywhere.',
        idea: 'Seven methods on four surfaces, 1000 steps each. “Step” is the first step with a loss less than 0.001 above the lowest one. Where that never happened, you see how far above it the loss was at the end. Click a picture to open it in the lab.',
        table: { metric: 'result', rows: Object.entries(ROWS), cols: KEYS.map(k => [k, COLS[k], COLOR[k]]),
          score: (s, k) => { const p = long(s, k), h = hit(p, surfOf(s)); return h >= 0 ? h : -(last(p).f - low(surfOf(s))); }, show: s => (s >= 0 ? `step ${s}` : `+${f2(-s)}`), hi: s => s >= 0,
          draw: (s, k) => (ctx, w, h, C) => { const S = surfOf(s), b = S.key === 'bowl' ? { x0: -3, x1: 3, y0: -3, y1: 3 } : S.box, v = land(ctx, w, h, C, S, b, { lines: 7 }), p = long(s, k), x = p[0].x; trace(ctx, v, p, LONG, C[COLOR[k]], C, { lw: 2.2, end: false }); ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 3, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.stroke(); },
          set: (s, k) => setOf(s, k, { n: LONG }), watch: (s, k) => `${A.OPT[k].name} on the surface “${surfOf(s).name}”, 1000 steps. The leaderboard says when it got within 10⁻³ (0.001). Press Reset and Play to watch it, or switch on a second optimizer.`,
          get note() { const p = long('bowl', 'rmsprop'); return `In the lab the curved valley is called Rosenbrock and the plateau Beale. One example, not a ranking. Each method uses the η the lab suggests for that surface (from ${surf('beale').lrs.momentum} to 1), and other values change the results. Getting there is not the same as staying: RMSProp keeps jittering, and in the narrow valley its loss after 1000 steps is ${f3(last(p).f)}.`; } },
        tree: { q: 'How many parameters do you have?', ways: [
          ['A few', 'What does the surface look like?', [['A bowl, nearly', 'Newton', 'gold'], ['Unknown', 'Adam', 'rose']]],
          ['Many', 'What matters to you?', [['A quick, solid start', 'Adam', 'rose'], ['Time to tune η', 'Momentum, Nesterov', 'blue'], ['Rarely used inputs', 'AdaGrad', 'green']]]] },
        own: '<b>On your own model:</b> begin with Adam. Tune η first, in steps of about 3 times (0.001, 0.003, 0.01). Watch the loss curve: if it keeps growing or swings widely, try a smaller η; if it falls slowly, try a larger one. Keep a run with momentum and compare the two on validation data (data not used for training). With batches, lower η toward the end.',
        set: setOf('rosenbrock', KEYS.join(), { n: LONG }), run: 'Fast',
        watch: 'All seven in the curved valley. Everyone reaches the floor quickly; the hard part is following it to the star. Read the leaderboard at the end.',
        ask: ['Does a good optimizer always find the lowest point?', () => { const S = surf('rastrigin'), e = KEYS.map(k => last(run(k, { s: 'rastrigin', n: LONG })).f), H = surf('himmelblau'), end = k => last(run(k, { s: 'himmelblau', n: 150 })).x; return `No. They follow the slope, so they stop in a nearby dip, a <b>local minimum</b>. On the lab’s egg-box surface (Rastrigin), whose lowest loss is ${K.f(low(S), 0)}, all seven end at ${K.f(Math.min(...e), 1)} or more. On Himmelblau’s surface, with four equally good minima, plain descent ends at ${at(end('gd'))} and Adam at ${at(end('adam'))}, from the same start.`; }] }
    ],
    words: [['loss', 'how wrong the model is, as one number; smaller is better'], ['parameter', 'a number of the model that learning may change'], ['minimum', 'a lowest point; global: the lowest of all; local: lower than everything near it'], ['contour line', 'a line along which the loss stays the same'], ['gradient g, ∇f', 'the slope in every direction; it points uphill'], ['|∇f|', 'the size of the gradient: how steep it is here'], ['learning rate η', 'the number that turns a slope into a step'], ['step length', 'how far one update moves the parameters'], ['effective rate', '−Δθ / g for each parameter: the η that would give the same step in plain gradient descent; negative means it moved uphill, a dash means the slope is zero'], ['Δθ', 'the step: the change of the parameters'], ['direction u and rate r', 'the two parts of every update in the lab’s diagram: Δθ = −r ⊙ u'], ['condition number κ', 'the largest curvature divided by the smallest; large means a narrow valley; “local” means at the place you point at'], ['valley angle', 'how the valley lies on the map'], ['curvature', 'how fast the slope changes'], ['eigenvalues λ₁, λ₂', 'the curvatures along the two main directions; for a bowl both are positive'], ['positive definite', 'curving up in every direction'], ['Hessian H', 'the table of second derivatives'], ['2/λ_max', 'the largest learning rate with which gradient descent stays stable in a bowl'], ['diverged', 'the path ran away; the numbers became huge'], ['batch, minibatch', 'the data points used for one step'], ['gradient noise σ', 'a random amount of typical size σ added to every slope'], ['velocity v', 'momentum’s running sum of slopes; the lab also calls it the buffer'], ['look-ahead', 'Nesterov’s direction, g + μv'], ['mean m, mean square v', 'Adam’s two averages; v̂ and m̂ are corrected'], ['sum of g², average of g²', 'the record s of AdaGrad and of RMSProp'], ['parts add up', 'the bars in the lab: what every past slope adds to the step, or to s'], ['damping λ', 'a number added to all curvatures so that Newton’s step points downhill'], ['log scale', 'equal distances multiply the value by the same number; 1e-3 means 0.001 and 1e-2 is 10 times as much; the lab’s loss chart shows the loss minus its lowest value this way'], ['within 10⁻³', 'the loss is less than 0.001 above the lowest; the lab names the first such step, and the run goes on'], ['distance to min.', 'how far the parameters are from the nearest lowest point'], ['still going', 'not yet within 10⁻³'], ['saddle point', 'a pass: up one way, down the other, with zero slope in the middle'], ['ridge', 'the line on a saddle that leads to the pass; a small push to the side sends you down'], ['plateau', 'a nearly flat place'], ['non-convex', 'not one single bowl: it can have several dips and passes'], ['3-D surface', 'the same map with the loss drawn as height; drag to turn it'], ['Rosenbrock, Beale, Himmelblau, Rastrigin', 'well-known test surfaces for optimizers: a curved valley, steep walls with a flat part, four equal minima, and an egg box full of dips'], ['quadratic', 'a surface with the same curvature everywhere: a perfect bowl or valley'], ['PyTorch', 'a Python library for neural networks; the lab uses its update rules']]
  };
  T.lessons.forEach(l => { l.steps = STEPS[l.id]; l.pick = PICK[l.id]; l.work = WORK[l.id]; });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = KEYS.map(k => () => { steps(k); steps(k, WIDE); valley(k); valley(k, WIDE); stepsV(k); }).concat(Object.keys(ROWS).map(s => () => KEYS.forEach(k => long(s, k))), KAPPAS.map(k => () => { valley('gd', k); range(surf('bowl', k)); }), ['linreg', 'saddle', 'rosenbrock', 'beale'].map(s => () => range(surf(s))),
    ['rastrigin', 'himmelblau'].map(s => () => KEYS.forEach(k => run(k, { s, n: s === 'rastrigin' ? LONG : 150 }))), Object.keys(PICK).map(k => () => PICK[k]()), Object.keys(STEPS).map(k => () => STEPS[k]()), Object.keys(WORK).map(k => () => WORK[k]()));
  (window.PG_TUT = window.PG_TUT || {}).optimize = T;
})();
