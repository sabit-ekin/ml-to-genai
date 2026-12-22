/* The tutorial of the Regression lab: the content only (tutorial.js lays it out). Every picture and number is computed here with
   regression-algo.js, on the same points, seeds and settings the "Show it in the lab" buttons open. Signs and names follow the lab:
   the residual is y − ŷ, β is the weight of a standardized feature, model A is blue, model B orange, the true curve green and dashed. */
(function () {
  'use strict';
  const A = window.PGA.regression, K = PG.tut, { f, N, W, same, rd } = K, once = K.memo();
  const BOX = { x0: -1.06, x1: 1.06, y0: -1.5, y1: 1.5 };
  // the defaults of regression.js (DEF) and the settings a method really uses (relevant), so a link holds nothing the lab would drop
  const DEF = { method: 'ols', basis: 'poly', degree: 1, centers: 8, width: 0.25, lambda: 0.01, rho: 0.5, epsilon: 1.35, alpha: 1e-4, k: 5, weights: 'uniform', maxDepth: 3, minLeaf: 1 };
  const LIN = ['ols', 'ridge', 'lasso', 'enet', 'huber'], PEN = ['ridge', 'lasso', 'enet'];
  const used = h => ['method'].concat(LIN.includes(h.method) ? ['basis'].concat(h.basis === 'rbf' ? ['centers', 'width'] : ['degree']) : [], PEN.includes(h.method) ? ['lambda'] : [], h.method === 'enet' ? ['rho'] : [], h.method === 'huber' ? ['epsilon', 'alpha'] : [], h.method === 'knn' ? ['k', 'weights'] : [], h.method === 'tree' ? ['maxDepth', 'minLeaf'] : []);
  // the made-up data of the lessons
  const DATA = { line: { d: 'linear', n: 30, noise: 0.2, seed: 2 }, lone: { d: 'leverage', n: 30, noise: 0.2, seed: 2 }, wave: { d: 'sine', n: 15, noise: 0.2, seed: 2 }, wave30: { d: 'sine', n: 30, noise: 0.2, seed: 2 }, out: { d: 'outliers', n: 30, noise: 0.1, seed: 2 } };
  // the link parameters of the lab: dataset s, lower panel, model A and (two overlaid models) model B
  function preset(s, panel, a, b) {
    const o = Object.assign({}, s, { view: b ? 'overlay' : 'one', panel });
    [['a', a], ['b', b]].forEach(([p, h]) => { if (h) { const g = Object.assign({}, DEF, h); used(g).forEach(k => (o[p + '_' + k] = g[k])); } });
    return o;
  }

  /* ---------- the fits, as the lab makes them ---------- */
  const pts = s => once('d' + JSON.stringify(s), () => A.makeData(s.d, { n: s.n, noise: s.noise, seed: s.seed }));
  const par = h => Object.assign({}, DEF, h, { maxIt: h.method === 'lasso' || h.method === 'enet' ? 20000 : 1500, tol: 1e-10 });
  const fit = (s, h) => once('f' + JSON.stringify([s, h]), () => A.fit(pts(s).x, pts(s).y, par(h)));
  const fresh = s => once('t' + s.d + s.noise, () => A.makeData(s.d, { n: 300, noise: s.noise, seed: 99991, clean: true }));   // the lab's fresh test points
  const train = (s, h) => A.mse(fit(s, h), pts(s).x, pts(s).y), test = (s, h) => A.mse(fit(s, h), fresh(s).x, fresh(s).y);
  const cv = (s, h) => once('c' + JSON.stringify([s, h]), () => A.cvMSE(pts(s).x, pts(s).y, Object.assign(par(h), { maxIt: 400, tol: 1e-8 }), 5, 5));
  const slope = m => m.beta[0] / m.sd[0];
  const truth = s => x => A.trueF(s.d, x);
  const mean = a => a.reduce((t, v) => t + v, 0) / a.length;
  const sup = j => (j ? 'x' + String(j + 1).split('').map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join('') : 'x');
  const list = a => (a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1]);

  /* ---------- drawing ---------- */
  function plot(ctx, w, h, C, box) {
    const v = PG.view(box || BOX, w, h, { pad: 3 });
    ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, v.Y(0)); ctx.lineTo(w, v.Y(0)); ctx.moveTo(v.X(0), 0); ctx.lineTo(v.X(0), h); ctx.stroke();
    return v;
  }
  function curve(ctx, v, g, col, lw, dash) {   // over the x range of the lab, −1 to 1
    ctx.beginPath(); for (let i = 0; i <= 240; i++) { const x = -1 + i / 120, y = Math.max(-40, Math.min(v.h + 40, v.Y(g(x)))); i ? ctx.lineTo(v.X(x), y) : ctx.moveTo(v.X(x), y); }
    ctx.strokeStyle = col; ctx.lineWidth = lw || 2.6; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]);
  }
  const trueLine = (ctx, v, s, C) => curve(ctx, v, truth(s), C.green, 1.8, [5, 4]);
  const dots = (ctx, v, s, C, o) => { const D = pts(s); K.dots(ctx, v, D.x.map((x, i) => [x, D.y[i]]), (o && o.col) || C.slate, Object.assign({ r: Math.max(2.2, v.w / 80) }, o)); };
  const ring = (ctx, v, s, i, C, r) => K.ring(ctx, v, [pts(s).x[i], pts(s).y[i]], C, r || 7);
  const stems = (ctx, v, s, m, C, only) => pts(s).x.forEach((x, i) => { if (only == null || only === i) K.seg(ctx, v, [x, pts(s).y[i]], [x, m.predict(x)], C.rose, only === i ? 3 : 1.4); });
  const post = (ctx, v, x, C) => K.seg(ctx, v, [x, v.b.y0], [x, v.b.y1], C.ink2, 1.3, [3, 3]);
  const spot = (ctx, v, x, y, col, C, r) => { ctx.beginPath(); ctx.arc(v.X(x), v.Y(y), r || 5, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 2.6; ctx.stroke(); };
  const say = (ctx, s, x, y, col, C, align) => PG.text(ctx, s, x, y, { C, size: 11.5, bold: true, halo: true, color: col, align });
  const f3 = v => f(v, 3), f4 = v => f(v, 4), p3 = v => K.par(v, 3), p2 = v => K.par(v, 2);

  /* ---------- the settings of the lessons ---------- */
  const OLS1 = { method: 'ols', degree: 1 }, CUBE = { method: 'ols', degree: 3 }, WILD = { method: 'ols', degree: 12 }, LAM = 0.016, LASSO = { method: 'lasso', degree: 12, lambda: LAM };
  const HUB = { method: 'huber', degree: 1 }, TREE = { method: 'tree', maxDepth: 3 }, KNN = { method: 'knn', k: 5 }, Q = 0.35, K1 = { method: 'knn', k: 1 }, K15 = { method: 'knn', k: 15 };
  const GRID = Array.from({ length: 101 }, (_, i) => -1 + i / 50), XB = 0.42, JB = 71;
  const bv = h => once('bv' + JSON.stringify(h), () => A.biasVariance('sine', par(h), { n: 30, noise: 0.2, R: 50, seed: 2, grid: GRID, fixedX: false }));   // as the lab's Bias–variance panel
  const lams = [-46, -44, -42, -40, -38, -36, -34, -32, -30, -28, -26, -24, -22, -20].map(v => +Math.pow(10, v / 20).toPrecision(2));   // positions of the lab's λ slider, 0.005 to 0.1

  /* ---------- the charts ---------- */
  const STEPS = {
    start() {
      const s = DATA.line, D = pts(s), m = fit(s, OLS1), w = slope(m), b = m.predict(0), n = D.x.length, M = train(s, OLS1);
      const good = i => { const x = rd(D.x[i], 2), y = rd(D.y[i], 2), p = rd(m.fitted[i], 2), r = rd(m.resid[i], 2); return Math.abs(D.x[i]) < 0.8 && D.x.every((v, j) => j === i || Math.hypot(v - D.x[i], D.y[j] - D.y[i]) > 0.1) && Math.abs(m.resid[i]) > 0.25 && same(rd(w, 2) * x + rd(b, 2), p, 2) && same(y - p, r, 2) && same(r * r, m.resid[i] ** 2, 2); };
      const i = K.pickBest(n, good, i => Math.abs(m.resid[i] - 0.4)), x = D.x[i], y = D.y[i], r = m.resid[i];
      const names = (ctx, wd, h, C) => { PG.text(ctx, 'x →', wd - 6, h - 10, { C, size: 11.5, align: 'right', color: C.ink2 }); PG.text(ctx, '↑ y', 6, 12, { C, size: 11.5, color: C.ink2 }); };
      return { i, ok: i >= 0 && same(rd(m.rss, 3) / n, M, 4), list: [
        { t: 'Points', d: 'Collect examples: an input x and its known answer y.', alt: 'Thirty points and one ringed', tex: '(x_1,y_1),\\ \\dots,\\ (x_n,y_n)',
          draw: (ctx, wd, h, C) => { const v = plot(ctx, wd, h, C); dots(ctx, v, s, C); ring(ctx, v, s, i, C); names(ctx, wd, h, C); },
          n: [`Here n = ${n}. Follow the ringed point: ${N(`x = ${f(x)}`)}, ${N(`y = ${f(y)}`)}.`] },
        { t: 'Line', d: 'A line gives a prediction ŷ (“y hat”) for every x.', alt: 'The fitted line and the prediction at the ringed point', tex: '\\hat y=w\\,x+b',
          draw: (ctx, wd, h, C) => { const v = plot(ctx, wd, h, C); dots(ctx, v, s, C, { alpha: 0.45 }); curve(ctx, v, m.predict, C.blue); post(ctx, v, x, C); ring(ctx, v, s, i, C); spot(ctx, v, x, m.fitted[i], C.blue, C); say(ctx, 'ŷ', v.X(x) + 9, v.Y(m.fitted[i]) + 13, C.blue, C); },
          n: [`At the ringed x: ${W(`ŷ = ${f(w)} · ${p2(x)} ${b < 0 ? '−' : '+'} ${f(Math.abs(b))} = ${f(m.fitted[i])}`)}`] },
        { t: 'Residual', d: 'How far is the true answer above or below the line?', alt: 'The residual of the ringed point, thick, and all others', tex: 'r_i=y_i-\\hat y_i',
          draw: (ctx, wd, h, C) => { const v = plot(ctx, wd, h, C); stems(ctx, v, s, m, C); stems(ctx, v, s, m, C, i); curve(ctx, v, m.predict, C.blue); dots(ctx, v, s, C); ring(ctx, v, s, i, C); say(ctx, 'r', v.X(x) - 8, v.Y((y + m.fitted[i]) / 2) + 1, C.rose, C, 'right'); },
          n: [`${W(`r = ${f(y)} − ${p2(m.fitted[i])} = ${f(r)}`)}`, `The line is ${r > 0 ? 'too low' : 'too high'} here. A residual of 0 would be a perfect prediction.`] },
        { t: 'Error', d: 'Square all residuals and take the mean: the <b>mean squared error</b> (MSE).', alt: 'Every residual drawn as a square', tex: '\\text{MSE}=\\frac1n\\sum_{i=1}^{n}r_i^2',
          draw: (ctx, wd, h, C) => { const v = plot(ctx, wd, h, C); D.x.forEach((q, j) => { const a = v.Y(D.y[j]), c = v.Y(m.fitted[j]), z = Math.abs(a - c), left = v.X(q) + z > wd - 4; ctx.fillStyle = PG.rgba(C.rose, j === i ? 0.45 : 0.18); ctx.strokeStyle = C.rose; ctx.lineWidth = j === i ? 2 : 0.8; ctx.beginPath(); ctx.rect(v.X(q) - (left ? z : 0), Math.min(a, c), z, z); ctx.fill(); ctx.stroke(); }); curve(ctx, v, m.predict, C.blue); dots(ctx, v, s, C); ring(ctx, v, s, i, C); },
          n: [`The ringed square: ${W(`${p2(r)}² = ${f(r * r)}`)}`, `All ${n} squares: ${W(`${f3(m.rss)} / ${n} = ${f4(M)}`)}. This is the tile <b>Train MSE</b>.`] }] };
    },

    ls() {
      const s = DATA.lone, D = pts(s), n = D.x.length, i = n - 1, m = fit(s, OLS1), xb = mean(D.x), yb = mean(D.y), dx = D.x.map(x => x - xb), dy = D.y.map(y => y - yb), Sxy = dx.reduce((t, v, j) => t + v * dy[j], 0), Sxx = dx.reduce((t, v) => t + v * v, 0), w = Sxy / Sxx, b = yb - w * xb;
      const mo = once('lone-out', () => A.fit(D.x.slice(0, i), D.y.slice(0, i), par(OLS1))), h = m.lev[i], r = m.resid[i], cook = m.cook[i], q = v => rd(v, 3);
      const ok = same(w, slope(m), 9) && same(q(q(D.x[i]) - q(xb)) * q(q(D.y[i]) - q(yb)), dx[i] * dy[i], 2) && same(q(Sxy) / q(Sxx), w, 3) && same(q(yb) - q(w) * q(xb), b, 3) && same(1 / n + q(dx[i]) ** 2 / q(Sxx), h, 3) && same(q(D.y[i]) - q(m.fitted[i]), r, 3) && same(q(r) ** 2 / (2 * rd(m.s2, 4)) * q(h) / (1 - q(h)) ** 2, cook, 2);
      const mid = (ctx, v, C) => { K.seg(ctx, v, [xb, BOX.y0], [xb, BOX.y1], C.gold, 1.6, [6, 4]); K.seg(ctx, v, [BOX.x0, yb], [BOX.x1, yb], C.gold, 1.6, [6, 4]); PG.marker(ctx, v.X(xb), v.Y(yb), 6, 1, C.gold, C.ink, 1.6); };
      return { i, slopes: [w, slope(mo)], ok, list: [
        { t: 'Middle', d: 'The best line goes through the mean point of the data.', alt: 'The points and the mean point', tex: '(\\bar x,\\ \\bar y)',
          draw: (ctx, wd, hh, C) => { const v = plot(ctx, wd, hh, C); mid(ctx, v, C); dots(ctx, v, s, C); ring(ctx, v, s, i, C); },
          n: [`The gold square: ${N(`(${f3(xb)}, ${f3(yb)})`)}.`, `Follow the ringed point, alone on the right: ${N(`(${f3(D.x[i])}, ${f3(D.y[i])})`)}.`] },
        { t: 'Slope', d: 'Each point votes with a rectangle: its way across times its way up from the middle.', alt: 'One rectangle per point, from the middle to the point', tex: '\\begin{gathered}w=S_{xy}/S_{xx}\\\\S_{xy}=\\textstyle\\sum(x_i-\\bar x)(y_i-\\bar y)\\\\S_{xx}=\\textstyle\\sum(x_i-\\bar x)^2\\end{gathered}',
          draw: (ctx, wd, hh, C) => { const v = plot(ctx, wd, hh, C); D.x.forEach((x, j) => { const up = dx[j] * dy[j] > 0; ctx.beginPath(); ctx.rect(v.X(Math.min(x, xb)), v.Y(Math.max(D.y[j], yb)), Math.abs(dx[j]) * v.sx, Math.abs(dy[j]) * v.sy); ctx.fillStyle = PG.rgba(up ? C.teal : C.rose, j === i ? 0.4 : 0.1); ctx.fill(); if (j === i) { ctx.strokeStyle = C.rose; ctx.lineWidth = 1.8; ctx.stroke(); } }); mid(ctx, v, C); dots(ctx, v, s, C); ring(ctx, v, s, i, C); },
          n: [`The ringed vote: ${W(`${f3(dx[i])} · ${p3(dy[i])} ≈ ${f(dx[i] * dy[i])}`)}, a vote for a falling line (${K.dot('rose')}).`, `All votes: ${W(`w = ${f3(Sxy)} / ${f3(Sxx)} = ${f3(w)}`)}`] },
        { t: 'Line', d: 'Slope and middle fix the line. No other line has a smaller MSE.', alt: 'The least squares line and the residual of the ringed point', tex: 'b=\\bar y-w\\,\\bar x',
          draw: (ctx, wd, hh, C) => { const v = plot(ctx, wd, hh, C); stems(ctx, v, s, m, C, i); curve(ctx, v, m.predict, C.blue); dots(ctx, v, s, C); PG.marker(ctx, v.X(xb), v.Y(yb), 6, 1, C.gold, C.ink, 1.6); ring(ctx, v, s, i, C); say(ctx, 'r', v.X(D.x[i]) - 14, v.Y(0.05) + 4, C.rose, C); },
          n: [W(`b = ${f3(yb)} − ${f3(w)} · ${p3(xb)} = ${f3(b)}`), `The ringed point: ${W(`r = ${f3(D.y[i])} − ${p3(m.fitted[i])} = ${f3(r)}`)}`] },
        { t: 'Leverage', d: 'How strong is the pull of a point? It depends on how far its x is from the middle.', alt: 'The points, larger where the leverage is higher', tex: 'h_i=\\frac1n+\\frac{(x_i-\\bar x)^2}{S_{xx}}',
          draw: (ctx, wd, hh, C) => { const v = plot(ctx, wd, hh, C), R = j => 1.2 + 24 * m.lev[j]; curve(ctx, v, m.predict, PG.rgba(C.blue, 0.5), 2); D.x.forEach((x, j) => K.dots(ctx, v, [[x, D.y[j]]], j === i ? C.blue : C.slate, { r: R(j), alpha: 0.8 })); ring(ctx, v, s, i, C, R(i) + 3); },
          n: [W(`h = 1/${n} + ${f3(dx[i])}² / ${f3(Sxx)} = ${f3(h)}`), `The mean is ${N(`2/${n} = ${f3(2 / n)}`)}. The ringed point has ${f(h * n / 2, 1)} times that.`] },
        { t: 'Leave it out', d: 'Fit again without the point. A large change means an <b>influential</b> point.', alt: 'The line with and without the ringed point, and the true line', tex: 'D_i=\\frac{r_i^2}{2\\,s^2}\\cdot\\frac{h_i}{(1-h_i)^2}',
          draw: (ctx, wd, hh, C) => { const v = plot(ctx, wd, hh, C); curve(ctx, v, m.predict, C.blue); curve(ctx, v, mo.predict, PG.rgba(C.rose, 0.45), 6); trueLine(ctx, v, s, C); dots(ctx, v, s, C, { alpha: 0.6 }); ring(ctx, v, s, i, C); say(ctx, 'with', wd - 6, v.Y(m.predict(1)) + 14, C.blue, C, 'right'); say(ctx, 'without', wd - 52, v.Y(mo.predict(0.62)) - 14, C.rose, C, 'right'); },
          n: [`The slope goes from ${N(f3(w))} to ${N(f3(slope(mo)))}. The true slope is ${N('0.7')} (dashed green).`, `Cook’s distance, with ${N(`s² = ${f3(m.s2)}`)}: ${N(`D = ${f(cook, 2)}`)}, far above the rule of thumb ${N(`4/${n} = ${f(4 / n, 2)}`)}.`] }] };
    },

    curves() {
      const s = DATA.wave, D = pts(s), m = fit(s, CUBE), T = m.terms(Q), y = m.predict(Q), t2 = T.map(t => rd(t.beta, 2) * rd(t.z, 2)), H = ['teal', 'purple', 'orange'];
      const cx = once('cx', () => A.complexityCurve(D.x, D.y, par(CUBE), { preset: 'sine', noise: 0.2 })).rows, best = cx.reduce((a, r) => (r.cv < a.cv ? r : a)), at = d => cx[d - 1];
      const ok = T.every((t, j) => same(t2[j], t.term, 2)) && same(rd(m.b0, 2) + T.reduce((a, t) => a + rd(t.term, 2), 0), y, 2) && best.v === 3 && same(Q * Q, T[1].phi, 9);
      return { ok, best, cx, list: [
        { t: 'Features', d: 'Make new inputs from x: its powers x² and x³.', alt: 'The curves x, x squared and x cubed with their values at one place', tex: '\\phi(x)=(x,\\ x^2,\\ x^3)',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C, { x0: -1.06, x1: 1.06, y0: -1.15, y1: 1.15 }); post(ctx, v, Q, C); [0, 1, 2].forEach(j => { curve(ctx, v, x => x ** (j + 1), C[H[j]], 2.4, [null, [7, 4], [2, 4]][j]); spot(ctx, v, Q, Q ** (j + 1), C[H[j]], C, 4); }); say(ctx, 'x', v.X(0.68) - 8, v.Y(0.68) - 7, C.teal, C, 'right'); say(ctx, 'x²', v.X(-0.7) + 6, v.Y(0.49) - 6, C.purple, C); say(ctx, 'x³', v.X(0.7) + 8, v.Y(0.34) + 8, C.orange, C); },
          n: [`New data: ${D.x.length} points around a sine wave.`, `Follow the place ${N(`x = ${Q}`)}: ${N(`x² = ${f4(T[1].phi)}`)}, ${N(`x³ = ${f4(T[2].phi)}`)}.`] },
        { t: 'Weigh', d: 'Put each feature on the same scale (z), then give it a weight β.', alt: 'The three weighted features as curves', tex: '\\beta_j\\,z_j(x)',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C, { x0: -1.06, x1: 1.06, y0: -3, y1: 3 }); post(ctx, v, Q, C); [0, 1, 2].forEach(j => { curve(ctx, v, x => m.terms(x)[j].term, C[H[j]], 2.4, [null, [7, 4], [2, 4]][j]); spot(ctx, v, Q, T[j].term, C[H[j]], C, 4); }); },
          n: [`Weight β times scaled value z at ${N(`x = ${Q}`)}:`].concat(T.map((t, j) => `${K.dot(H[j], ['x', 'x²', 'x³'][j])}: ${W(`${f(t.beta)} · ${p2(t.z)} = ${f(t.term)}`)}`)) },
        { t: 'Add', d: 'The sum, plus the intercept b, is the curve.', alt: 'The points, the fitted cubic and the true curve', tex: '\\hat y=b+\\sum_j\\beta_j\\,z_j(x)',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); post(ctx, v, Q, C); trueLine(ctx, v, s, C); curve(ctx, v, m.predict, C.blue); dots(ctx, v, s, C); spot(ctx, v, Q, y, C.blue, C); },
          n: [W(`ŷ = ${f(m.b0)}${T.map(t => ` ${t.term < 0 ? '−' : '+'} ${f(Math.abs(t.term))}`).join('')} = ${f(y)}`), `The true curve (dashed green) is at ${N(f(truth(s)(Q)))} there.`] },
        { t: 'Too few, too many', d: 'One feature is too stiff. Twelve chase the noise.', alt: 'A straight line and a wild curve of degree twelve', rule: 'underfitting: misses the shape<br>overfitting: learns the noise',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); curve(ctx, v, fit(s, OLS1).predict, C.gold, 2.6, [8, 4]); curve(ctx, v, fit(s, WILD).predict, C.rose, 2.4); dots(ctx, v, s, C); },
          n: [`${K.dot('gold', 'degree 1')}: Train MSE ${N(f4(at(1).train))}.`, `${K.dot('rose', 'degree 12')}: Train MSE only ${N(f4(at(12).train))}, but ${N(f4(at(12).test))} on fresh points.`] },
        { t: 'Choose', d: 'The training error never rises with the degree. Here the error on fresh points turns up again.', alt: 'Training and test error against the degree', rule: 'take the degree with the lowest 5-fold CV error',
          draw: (ctx, w, h, C) => { const L = Math.log10, v = K.axes(ctx, w, h, C, { x0: 0.5, x1: 12.5, y0: L(0.018), y1: L(0.45) }, { x: 'degree', y: 'MSE', xt: [[1, '1'], [3, '3'], [6, '6'], [12, '12']], yt: [[L(0.03), '.03'], [L(0.1), '.1'], [L(0.3), '.3']] }); ctx.fillStyle = PG.rgba(C.gold, 0.28); ctx.fillRect(v.X(2.5), v.Y(v.b.y1), v.sx, v.sy * (v.b.y1 - v.b.y0)); [['train', C.blue, 0, null], ['test', C.green, 2, [5, 3]]].forEach(([k, col, c, dash]) => { K.line(ctx, v, cx.map(r => [r.v, L(r[k])]), col, 2.2, dash); K.dots(ctx, v, cx.map(r => [r.v, L(r[k])]), col, { r: 3, cls: () => c }); }); say(ctx, 'fresh', v.X(8.2), v.Y(L(0.12)), C.green, C, 'center'); say(ctx, 'training', v.X(6), v.Y(L(0.0245)), C.blue, C, 'center'); },
          n: [`5-fold CV for degree 1, 3 and 5: ${N(f3(at(1).cv))}, ${N(f3(at(3).cv))} and ${N(f3(at(5).cv))}.`, `Take degree ${best.v} (gold band).`] }] };
    },

    shrink() {
      const s = DATA.wave, D = pts(s), m = fit(s, LASSO), wild = fit(s, WILD), n = D.x.length, u = m.Z.reduce((t, z, i) => t + z[0] * m.yc[i], 0) / n, S = (v, l) => Math.sign(v) * Math.max(Math.abs(v) - l, 0);
      const pull = j => m.Z.reduce((t, z, i) => t + z[j] * (m.resid[i] + m.beta[j] * z[j]), 0) / n, zero = m.beta.map((b, j) => j).filter(j => m.beta[j] === 0), j0 = zero[0], live = m.beta.map((b, j) => j).filter(j => m.beta[j] !== 0), big = Math.max(...wild.beta.map(Math.abs));
      const la = S(u, LAM), ri = u / (1 + LAM), q = v => rd(v, 4), first = A.fit(D.x, D.y, Object.assign(par(LASSO), { upTo: 1 })).beta[0];
      const ok = same(first, la, 9) && same(q(u) - LAM, la, 3) && same(q(u) / (1 + LAM), ri, 3) && zero.every(j => Math.abs(pull(j)) <= LAM + 1e-6) && live.every(j => Math.abs(S(pull(j), LAM) - m.beta[j]) < 1e-6);
      return { ok, live, loop: { from: 3, to: 4, ask: 'Did a weight still change noticeably?', back: 'Yes: go through all weights again', on: 'no' }, list: [
        { t: 'Too free', d: 'Twelve powers of x and no limit on the weights.', alt: 'The wild curve of degree twelve without a penalty', tex: '\\hat y=b+\\sum_{j=1}^{12}\\beta_j\\,z_j',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); trueLine(ctx, v, s, C); curve(ctx, v, wild.predict, C.blue); dots(ctx, v, s, C); },
          n: [`The same ${n} points as in lesson 3.`, `Huge weights that cancel each other: the largest is ${N(f(big, 0))}.`, `Test MSE: ${N(f4(test(s, WILD)))}.`] },
        { t: 'Price', d: 'Add a price for weights: the <b>penalty</b>. λ says how high it is.', alt: 'What a weight costs: lasso, ridge and elastic net', tex: '\\tfrac{1}{2n}\\textstyle\\sum_i r_i^2+\\lambda\\sum_j\\text{price}(\\beta_j)',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -1.1, x1: 1.1, y0: 0, y1: 1.15 }, { x: 'weight β', y: 'price' }); [[b => Math.abs(b), C.purple, null], [b => Math.abs(b) / 2 + b * b / 4, C.gold, [2, 4]], [b => b * b / 2, C.teal, [7, 4]]].forEach(([g, col, dash]) => K.curve(ctx, v, g, col, 2.6, dash)); },
          n: [`${K.dot('purple', '<b>Lasso</b>')}: ${N('|β|')}`, `${K.dot('teal', '<b>Ridge</b>')} (dashed): ${N('β²/2')}`, `${K.dot('gold', '<b>Elastic net</b>')} (dotted): a mix of both`] },
        { t: 'Pull', d: 'Take one weight. How strongly do the errors ask for its feature?', alt: 'What is left to explain against the feature x', tex: 'u_j=\\frac1n\\sum_i z_{ij}\\,r_i',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -2, x1: 2, y0: -1.5, y1: 1.5 }, { x: 'z of x', y: 'error left' }); K.curve(ctx, v, x => u * x, C.purple, 2.6); K.dots(ctx, v, m.Z.map((z, i) => [z[0], m.yc[i]]), C.slate, { r: 3 }); say(ctx, `slope u = ${f3(u)}`, v.X(1.95), v.Y(-1.2), C.purple, C, 'right'); },
          n: [`Start with all weights at 0, and take the feature x: ${N(`u = ${f4(u)}`)}.`] },
        { t: 'Shrink', d: 'Make the pull smaller. For lasso, a pull between −λ and λ gives a weight of exactly 0.', alt: 'The new weight against the pull, with the flat zone of the lasso', tex: '|\\beta_j|=\\max(|u_j|-\\lambda,\\,0)',
          draw: (ctx, w, h, C) => { const e = 0.05, v = K.axes(ctx, w, h, C, { x0: -e, x1: e, y0: -e, y1: e }, { x: 'pull u', y: 'new weight' }); ctx.fillStyle = PG.rgba(C.purple, 0.14); ctx.fillRect(v.X(-LAM), v.Y(e), 2 * LAM * v.sx, 2 * e * v.sy); K.curve(ctx, v, x => x / (1 + LAM), C.teal, 2, [7, 4]); K.curve(ctx, v, x => S(x, LAM), C.purple, 3); spot(ctx, v, pull(j0), 0, C.purple, C, 5); say(ctx, sup(j0), v.X(pull(j0)), v.Y(0) + 16, C.ink, C, 'center'); say(ctx, 'flat: 0', v.X(0), v.Y(0.041), C.purple, C, 'center'); },
          n: [`Lasso: ${W(`${f4(u)} − ${LAM} ≈ ${f3(la)}`)}`, `Ridge divides by 1 + λ: ${W(`${f4(u)} / ${1 + LAM} ≈ ${f3(ri)}`)}`, `At the end ${sup(j0)} has a pull of ${N(f3(pull(j0)))}, inside ±${LAM}: weight 0.`] },
        { t: 'Done', d: 'A calm curve from the same twelve features.', alt: 'The lasso curve and the true curve', tex: '\\beta_j=0\\ \\Rightarrow\\ x^j\\text{ is off}',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); trueLine(ctx, v, s, C); curve(ctx, v, m.predict, C.blue); dots(ctx, v, s, C); },
          n: [`Only ${live.length} of 12 weights are left: ${list(live.map(sup))}.`, `Test MSE: ${N(f4(test(s, LASSO)))} instead of ${N(f4(test(s, WILD)))}.`] }] };
    },

    huber() {
      const s = DATA.out, D = pts(s), n = D.x.length, at = k => once('hub' + k, () => A.fit(D.x, D.y, Object.assign(par(HUB), { upTo: k }))), m0 = at(0), m1 = at(1), m = fit(s, HUB), q = v => rd(v, 3), lim = a => a.epsilon * a.sigma;
      const fine = (a, i) => same(q(D.y[i]) - q(a.fitted[i]), a.resid[i], 3) && same(q(lim(a)) / q(Math.abs(a.resid[i])), a.weights[i], 2) && same(1.35 * rd(a.sigma, 5), lim(a), 3);
      const i = [n - 1, n - 2].find(i => fine(m0, i) && fine(m, i)), k = i == null ? n - 1 : i, low = m.weights.filter(w => w < 1).length, band = (ctx, v, a, C) => { ctx.beginPath(); [[-1, 1], [1, 1], [1, -1], [-1, -1]].forEach(([x, g]) => ctx.lineTo(v.X(x), v.Y(a.predict(x) + g * lim(a)))); ctx.closePath(); ctx.fillStyle = PG.rgba(C.blue, 0.13); ctx.fill(); };
      const faded = (ctx, v, a, C) => D.x.forEach((x, j) => { ctx.beginPath(); ctx.arc(v.X(x), v.Y(D.y[j]), 3.6, 0, 7); ctx.fillStyle = PG.rgba(C.slate, 0.12 + 0.85 * a.weights[j]); ctx.fill(); ctx.strokeStyle = C.slate; ctx.lineWidth = 1.2; ctx.stroke(); });
      return { i: k, low, w: Array.from(m.weights).sort((a, b) => a - b), m, ok: i != null && same(slope(m0), slope(fit(s, OLS1)), 3), loop: { from: 2, to: 3, ask: 'Did the line or σ still change noticeably?', back: 'Yes: do steps 2 and 3 again', on: 'no' }, list: [
        { t: 'Start', d: 'Begin with the least squares line. The outliers pull it down.', alt: 'The least squares line pulled down by two outliers', tex: 'r_i=y_i-\\hat y_i',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); trueLine(ctx, v, s, C); stems(ctx, v, s, m0, C, k); curve(ctx, v, m0.predict, C.orange); dots(ctx, v, s, C); ring(ctx, v, s, k, C); },
          n: [`New data: ${n} points with noise ${s.noise} (lesson 1 had ${DATA.line.noise}) and two outliers.`, `Slope ${N(f3(slope(m0)))}. The true slope is ${N('0.7')} (dashed green).`, `The ringed outlier: ${W(`r = ${f3(D.y[k])} − ${p3(m0.fitted[k])} = ${f3(m0.resid[k])}`)}`] },
        { t: 'Weigh', d: 'Points inside the band count fully. The farther outside, the less a point counts.', alt: 'The band around the line and faded points outside it', tex: 'w_i=\\min\\Bigl(1,\\ \\frac{\\varepsilon\\sigma}{|r_i|}\\Bigr)',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); band(ctx, v, m0, C); curve(ctx, v, m0.predict, C.orange); faded(ctx, v, m0, C); ring(ctx, v, s, k, C); },
          n: [`The band is ${W(`εσ = 1.35 · ${f(m0.sigma, 5)} ${'≈ ' + f3(lim(m0))}`)} wide on each side.`, `The ringed point: ${W(`w = ${f3(lim(m0))} / ${f3(Math.abs(m0.resid[k]))} = ${f(m0.weights[k])}`)}`] },
        { t: 'Fit again', d: 'Least squares with these weights, then a new σ. The tiny penalty α is left out below.', alt: 'The line turns toward the main group of points', tex: '\\min_{w,\\,b}\\ \\sum_i w_i\\,r_i^2',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); curve(ctx, v, m0.predict, C.orange, 2, [7, 4]); curve(ctx, v, m1.predict, C.blue); faded(ctx, v, m0, C); ring(ctx, v, s, k, C); },
          n: [`After one round the slope is ${N(f3(slope(m1)))}.`, `σ goes from ${N(f3(m0.sigma))} to ${N(f3(m1.sigma))}, so the band gets narrower.`] },
        { t: 'Done', d: 'The line follows the many, not the few.', alt: 'The Huber line, the least squares line and the true line', tex: '\\hat y=w\\,x+b',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); trueLine(ctx, v, s, C); band(ctx, v, m, C); curve(ctx, v, m0.predict, C.orange, 2, [7, 4]); curve(ctx, v, m.predict, C.blue); faded(ctx, v, m, C); ring(ctx, v, s, k, C); },
          n: [`After ${m.iters} rounds: slope ${N(f3(slope(m)))}, ${N(`σ = ${f(m.sigma, 5)}`)}. The ringed point has ${W(`w = ${f3(lim(m))} / ${f3(Math.abs(m.resid[k]))} = ${f(m.weights[k])}`)}.`, `Test MSE: ${N(f4(test(s, HUB)))}, against ${N(f4(test(s, OLS1)))} for least squares (fresh points, no outliers).`] }] };
    },

    local() {
      const s = DATA.wave30, D = pts(s), n = D.x.length, m = fit(s, TREE), R = m.root, one = once('stump', () => A.fit(D.x, D.y, par({ method: 'tree', maxDepth: 1 }))), leaf = m.leafOf(Q), path = m.path(Q), q = v => rd(v, 3), sse = a => { const c = mean(a); return a.reduce((t, v) => t + (v - c) ** 2, 0); };
      const cuts = once('cuts', () => { const X = D.x.slice().sort((a, b) => a - b); return X.slice(1).map((x, j) => (x + X[j]) / 2).map(t => [t, sse(D.y.filter((_, i) => D.x[i] <= t)) + sse(D.y.filter((_, i) => D.x[i] > t))]); }), low = cuts.reduce((a, c) => (c[1] < a[1] ? c : a));
      const cutsAt = (ctx, v, nd, C, deep) => { if (!nd.left || nd.depth >= deep) return; K.seg(ctx, v, [nd.threshold, BOX.y0], [nd.threshold, BOX.y1], C.ink2, 1.2, [4, 4]); cutsAt(ctx, v, nd.left, C, deep); cutsAt(ctx, v, nd.right, C, deep); };
      return { path, ok: same(low[0], R.threshold, 9) && same(low[1], R.left.sse + R.right.sse, 9) && same(q(R.left.sse) + q(R.right.sse), low[1], 3), loop: { from: 2, to: 3, ask: `Is the depth still below ${m.maxDepth}?`, back: 'Yes: cut every group that has enough points', on: 'no' }, list: [
        { t: 'Start', d: 'One group with all points. It predicts their mean.', alt: 'The points and a flat line at their mean', tex: '\\text{SSE}=\\sum_i(y_i-\\bar y)^2',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); curve(ctx, v, () => R.value, C.blue); dots(ctx, v, s, C); post(ctx, v, Q, C); spot(ctx, v, Q, R.value, C.blue, C); },
          n: [`New data: ${n} points around the sine wave.`, `Their mean is ${N(f3(R.value))}. The sum of squared errors (SSE) is ${N(f3(R.sse))}.`, `Follow the place ${N(`x = ${Q}`)} (dashed).`] },
        { t: 'Try every cut', d: 'Cut the x axis at t. How much error is left on the two sides?', alt: 'The error left against the place of the cut, with the lowest one marked', tex: '\\min_t\\ \\text{SSE}_{x\\le t}+\\text{SSE}_{x>t}',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -1.06, x1: 1.06, y0: 0, y1: 14.5 }, { x: 'cut at t', y: 'error left', yt: [[0, '0'], [5, '5'], [10, '10']] }); K.line(ctx, v, cuts, C.orange, 2.4); spot(ctx, v, low[0], low[1], C.ink, C, 6); say(ctx, `t = ${f3(low[0])}`, v.X(low[0]) + 4, v.Y(low[1]) + 17, C.ink, C, 'center'); },
          n: [`Lowest at ${N(`t = ${f3(R.threshold)}`)}: ${W(`${f3(R.left.sse)} + ${f3(R.right.sse)} = ${f3(low[1])}`)}, down from ${N(f3(R.sse))}.`] },
        { t: 'Cut', d: 'Each side predicts its own mean.', alt: 'Two flat pieces, one on each side of the cut', tex: '\\hat y=\\bar y_{\\text{left}}\\ \\text{or}\\ \\bar y_{\\text{right}}',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); cutsAt(ctx, v, R, C, 1); curve(ctx, v, one.predict, C.blue); dots(ctx, v, s, C); spot(ctx, v, Q, one.predict(Q), C.blue, C); },
          n: [`Left: ${R.left.n} points, mean ${N(f3(R.left.value))}. Right: ${R.right.n} points, mean ${N(f3(R.right.value))}.`, `Our place goes right.`] },
        { t: 'Predict', d: 'Follow the cuts to the last group, the <b>leaf</b>. Its mean is the prediction.', alt: 'The staircase of the finished tree and the leaf of the followed place', tex: '\\hat y(x)=\\bar y_{\\text{leaf}(x)}',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); ctx.fillStyle = PG.rgba(C.purple, 0.16); ctx.fillRect(v.X(leaf.lo), 0, (leaf.hi - leaf.lo) * v.sx, h); trueLine(ctx, v, s, C); curve(ctx, v, m.predict, C.blue); K.dots(ctx, v, D.x.map((x, i) => [x, D.y[i]]), i => (m.leafOf(D.x[i]) === leaf ? C.purple : C.slate), { r: 3.4 }); spot(ctx, v, Q, leaf.value, C.blue, C); },
          n: [`${Q} is ${list(path.slice(0, -1).map(p => N(`${Q <= p.threshold ? '≤' : '>'} ${f3(p.threshold)}`)))}. The later cuts were found the same way.`, `That leaf (${K.dot('purple')}) has ${leaf.n} points with mean ${N(`ŷ = ${f3(leaf.value)}`)}. The true value is ${N(f3(truth(s)(Q)))}.`] }] };
    },

    judge() {
      const s = DATA.wave30, a = bv(K1), b = bv(K15), F0 = a.f[JB], tot = r => r.bias2[JB] + r.var[JB] + r.noise[JB], q = v => rd(v, 4), sum = r => same(q(r.bias2[JB]) + q(r.var[JB]) + q(r.noise[JB]), tot(r), 4), b5 = bv(KNN), sd = r => Math.sqrt(r.var[JB]);
      const line = r => W(`${f4(r.bias2[JB])} + ${f4(r.var[JB])} + ${f4(r.noise[JB])} = ${f4(tot(r))}`);
      const fan = (ctx, v, r, col, C) => { r.preds.forEach(p => K.line(ctx, v, p.map((y, j) => [GRID[j], y]), PG.rgba(col, 0.16), 1)); };
      const avg = (ctx, v, r, col) => K.line(ctx, v, r.mean.map((y, j) => [GRID[j], y]), col, 2.8);
      return { a, b, b5, ok: sum(a) && sum(b) && sum(b5) && same((rd(b.mean[JB], 3) - rd(F0, 3)) ** 2, b.bias2[JB], 3) && Math.abs(GRID[JB] - XB) < 1e-9, list: [
        { t: 'Repeat', d: 'Draw 50 new sets of 30 points from the same true curve. Fit the model to each.', alt: 'Fifty jagged curves of the nearest neighbor', tex: '\\hat y_1(x),\\ \\dots,\\ \\hat y_{50}(x)',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); fan(ctx, v, a, C.blue, C); trueLine(ctx, v, s, C); post(ctx, v, XB, C); },
          n: [`${K.dot('blue', 'k-NN, k = 1')}: 50 nervous curves around the true one (dashed green).`, `Follow the place ${N(`x = ${XB}`)}.`] },
        { t: 'Bias', d: 'Average the 50 predictions. Is the average wrong?', alt: 'Fifty calm curves, their average, and the gap to the true curve', tex: '\\text{bias}^2=\\bigl(\\overline{\\hat y}(x)-f(x)\\bigr)^2',
          draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); fan(ctx, v, b, C.orange, C); trueLine(ctx, v, s, C); avg(ctx, v, b, C.orange); K.seg(ctx, v, [XB, b.mean[JB]], [XB, F0], C.ink, 3.4); say(ctx, 'bias', v.X(XB) + 8, v.Y((b.mean[JB] + F0) / 2), C.ink, C); },
          n: [`${K.dot('orange', 'k = 15')} is too stiff: ${W(`(${f3(b.mean[JB])} − ${f3(F0)})² = ${f3(b.bias2[JB])}`)}`, `k = 1 comes closer to the truth on average here: bias² ${N(f3(a.bias2[JB]))}.`] },
        { t: 'Variance', d: 'How much do the 50 predictions at this place differ from each other?', alt: 'The fifty predictions at one place for k = 1 and k = 15', tex: '\\text{var}=\\overline{\\bigl(\\hat y-\\overline{\\hat y}\\bigr)^2}',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 2, y0: 0, y1: 1.6 }, { y: `ŷ at x = ${XB}`, yt: [[0, '0'], [0.5, '.5'], [1, '1'], [1.5, '1.5']] }); K.seg(ctx, v, [0, F0], [2, F0], C.green, 1.8, [5, 4]); [[a, C.blue, 0.5, 'k = 1', 0], [b, C.orange, 1.5, 'k = 15', 1]].forEach(([r, col, x, name, cls]) => { K.dots(ctx, v, r.preds.map((p, j) => [x + 0.32 * (((j * 7) % 11) / 10 - 0.5), p[JB]]), col, { r: 2.8, alpha: 0.65, cls: () => cls }); K.seg(ctx, v, [x - 0.3, r.mean[JB]], [x + 0.3, r.mean[JB]], C.ink, 2.4); say(ctx, name, v.X(x), h - 9, col, C, 'center'); }); },
          n: [`${K.dot('blue', 'k = 1')}: variance ${N(f3(a.var[JB]))}. One noisy neighbor decides alone.`, `${K.dot('orange', 'k = 15')}: ${N(f3(b.var[JB]))}. An average of 15 is steadier.`] },
        { t: 'Add up', d: 'The expected error on a new point has three parts.', alt: 'Stacked bars of noise, squared bias and variance for three values of k', tex: '\\text{bias}^2+\\text{var}+\\sigma^2',
          draw: (ctx, w, h, C) => { const rows = [['k = 1', a], ['k = 5', b5], ['k = 15', b]], L = 48, sx = (w - L - 10) / Math.max(...rows.map(r => tot(r[1]))), rh = (h - 34) / 3; rows.forEach(([name, r], i) => { let x = L; const y = 28 + i * rh; [[r.noise[JB], C.slate], [r.bias2[JB], C.gold], [r.var[JB], C.purple]].forEach(([q2, col]) => { ctx.fillStyle = PG.rgba(col, 0.85); ctx.fillRect(x, y, Math.max(0, q2 * sx - 1), rh * 0.68); x += q2 * sx; }); PG.text(ctx, name, L - 6, y + rh * 0.34, { C, size: 12, bold: true, align: 'right' }); }); [['noise', C.slate, 0], ['bias²', C.gold, 1], ['variance', C.purple, 2]].forEach(([t, col, i]) => { const x = 8 + i * (w > 200 ? 62 : 56); ctx.fillStyle = col; ctx.fillRect(x, 8, 9, 9); PG.text(ctx, t, x + 12, 13, { C, size: 11 }); }); },
          n: [`k = 5: ${line(b5)}`, `The same sum is ${N(f4(tot(a)))} for k = 1 and ${N(f4(tot(b)))} for k = 15.`] }] };
    }
  };

  /* ---------- worked examples ---------- */
  const WORK = {
    ls() {
      const s = DATA.lone, D = pts(s), full = fit(s, OLS1), T = once('gd', () => A.trainSteps(full)), at = k => once('gd' + k, () => A.fit(D.x, D.y, Object.assign(par(OLS1), { upTo: k }))), B = [0, 1, 2, 3].map(k => at(k).beta[0]), end = at(T.total).beta[0];
      return { ok: same(rd(end, 3) / rd(full.sd[0], 3), slope(at(T.total)), 2) && same(T.eta, 0.5, 6), alt: 'The line after 0, 1, 2, 3 and all gradient steps', intro: '<b>The Train button</b> does not use the formula. It learns in small steps, the way large models do: <b>gradient descent</b>.',
        draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C, { x0: -1.06, x1: 1.06, y0: -1.1, y1: 1.1 }); dots(ctx, v, s, C, { alpha: 0.35 }); [0, 1, 2, 3].forEach(k => curve(ctx, v, at(k).predict, PG.rgba(C.blue, 0.25 + 0.15 * k), 1.8)); curve(ctx, v, at(T.total).predict, C.blue, 3); },
        steps: ['Start with the weight β = 0: a flat line at the mean of y.', `Every <b>gradient step</b> moves β downhill on the error. With the learning rate ${N('η = 0.5')} each step goes half of the way that is left: ${W(`${B.map(f3).join(' → ')} → …`)}`],
        so: `After ${T.total} steps β = ${N(f3(end))}. It is the weight of the <b>standardized</b> x (mean 0, spread 1), as the lab shows it. Divide by the spread of x, ${N(f3(full.sd[0]))}, to get the slope: ${N(f(end / full.sd[0]))}.` };
    },
    curves() {
      const s = DATA.wave, h = { method: 'ols', basis: 'rbf', centers: 5, width: 0.4 }, m = fit(s, h), c = m.fm.centers, s2 = m.fm.width, j = 3, phi = m.fm.phi(Q)[j];
      return { ok: same(Math.exp(-((Q - c[j]) ** 2) / (2 * s2 * s2)), phi, 9) && same(Math.exp(-(rd(Q - c[j], 2) ** 2) / (2 * s2 * s2)), phi, 2), alt: 'Five bumps and the curve they add up to', intro: `<b>Another kind of feature: the radial basis function (RBF).</b> It is a bump, high near its center c and low far away. Here: ${c.length} bumps with width s = ${s2}.`,
        draw: (ctx, w, hh, C) => { const v = plot(ctx, w, hh, C); c.forEach((q, k) => curve(ctx, v, x => 0.7 * m.fm.phi(x)[k] - 1.4, C.P[(k + 2) % 8], 1.6)); curve(ctx, v, m.predict, C.blue); dots(ctx, v, s, C); },
        steps: [`At x = ${Q}, the bump centered at ${f(c[j], 1)} has the height ${W(`e^(−(${Q} − ${f(c[j], 1)})² / (2 · ${s2}²)) = ${f(phi)}`)}`, 'Then as before: standardize, weigh, add.'],
        so: `Test MSE ${N(f4(test(s, h)))}, a little more than the ${N(f4(test(s, CUBE)))} of degree 3. Bumps act locally, so one far point cannot bend the whole curve as easily as a high power of x can.` };
    },
    shrink() {
      const s = DATA.wave, D = pts(s), P = once('path', () => A.coefPath(D.x, D.y, par(LASSO))), m = fit(s, LASSO), L = Math.log10;
      return { alt: 'Every weight of the lasso against λ', intro: '<b>How to read the Coefficients panel.</b> One line is one weight. From left to right the price λ goes up.',
        draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -4, x1: 0, y0: -2, y1: 2.2 }, { x: 'λ (log scale) →', y: 'weight β' }); ctx.save(); ctx.beginPath(); ctx.rect(v.X(-4), v.Y(2.2), v.X(0) - v.X(-4), v.Y(-2) - v.Y(2.2)); ctx.clip(); m.beta.forEach((_, j) => K.line(ctx, v, P.lams.map((l, t) => [L(l), P.B[t][j]]), C.P[(j + 2) % 8], 1.7)); ctx.restore(); K.seg(ctx, v, [L(LAM), -2], [L(LAM), 2.2], C.ink, 2); },
        steps: ['Far left, almost no price: many weights, some large.', `${N(`λ = ${LAM}`)} is the vertical line: ${m.nonzero} weights are left.`, 'Far right, a very high price: all weights are 0, and the curve is a flat line at the mean of y.'],
        so: 'Ridge shrinks the weights as a group, but rarely makes one exactly 0. In the lab, drag the marker on this line to change λ.' };
    },
    huber() {
      const k = STEPS.huber(), m = k.m, u = Math.abs(m.resid[k.i]) / m.sigma, e = 1.35, sq = u * u, hu = 2 * e * u - e * e, u1 = rd(u, 2);
      return { ok: same(2 * e * u1 - rd(e * e, 2), hu, 0) && same(u1 * u1, sq, 0), alt: 'The squared cost and the Huber cost of a residual', intro: '<b>Why it works: a gentler cost.</b> Least squares charges the square of a residual. Huber does that only for small ones, and continues with a straight line.',
        draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -4, x1: 4, y0: 0, y1: 10 }, { x: 'r / σ', y: 'cost' }); K.clip(ctx, w, h, () => { K.line(ctx, v, Array.from({ length: 81 }, (_, i) => -4 + i / 10).filter(x => x * x <= 10.4).map(x => [x, x * x]), C.orange, 2.4, [7, 4]); K.curve(ctx, v, x => (Math.abs(x) <= e ? x * x : 2 * e * Math.abs(x) - e * e), C.blue, 3); }); [-e, e].forEach(x => K.seg(ctx, v, [x, 0], [x, 10], C.ink2, 1.2, [3, 3])); say(ctx, '±ε', v.X(0), v.Y(8.8), C.ink2, C, 'center'); },
        steps: [`The ringed outlier is ${N(f(u))} times σ away from the line, far outside this picture.`, `Squared cost (${K.dot('orange', 'dashed')}): ${W(`${f(u)}² ≈ ${f(sq, 0)}`)}`, `Huber cost (${K.dot('blue')}): ${W(`2 · 1.35 · ${f(u)} − 1.35² ≈ ${f(hu, 0)}`)}`],
        so: 'With the smaller cost it no longer pays to bend the whole line for one point.' };
    },
    local() {
      const s = DATA.wave30, D = pts(s), m = fit(s, KNN), e = m.explain(Q).neighbors, y = m.predict(Q), far = e[e.length - 1].d;
      return { ok: same(e.reduce((t, v) => t + rd(v.y, 3), 0) / e.length, y, 3), alt: 'The five nearest points of the followed place', intro: `<b>k-nearest neighbors (k-NN)</b> needs no training. To predict at ${N(`x = ${Q}`)}, with k = ${m.k}:`,
        draw: (ctx, w, h, C) => { const v = plot(ctx, w, h, C); ctx.fillStyle = PG.rgba(C.purple, 0.16); ctx.fillRect(v.X(Q - far), 0, 2 * far * v.sx, h); curve(ctx, v, m.predict, C.blue, 2); const nb = new Set(e.map(t => t.i)); K.dots(ctx, v, D.x.map((x, i) => [x, D.y[i]]), i => (nb.has(i) ? C.purple : C.slate), { r: 3 }); spot(ctx, v, Q, y, C.blue, C, 4.5); },
        steps: [`Find the ${m.k} points whose x is nearest (${K.dot('purple')}). The farthest of them is ${N(f3(far))} away.`, `Average their y: ${W(`(${e.map(t => f3(t.y)).join(' + ')}) / ${m.k} = ${f3(y)}`)}`],
        so: `ŷ = ${N(f3(y))}, and the true value is ${N(f3(truth(s)(Q)))}. With the setting “1 / distance”, nearer neighbors count more.` };
    }
  };

  /* ---------- how to pick a setting, and the table ---------- */
  const low = (vals, g) => vals.reduce((a, v) => (g(v) < g(a) ? v : a));
  const PICK = {
    shrink() { const g = l => cv(DATA.wave, Object.assign({}, LASSO, { lambda: l })), b = low(lams, g); return `Take the λ with the lowest 5-fold cross-validation (CV) error. Of the slider positions from ${lams[0]} to ${lams[lams.length - 1]}, that is ${b} here: ${f3(g(b))}, against ${f3(g(0.05))} for λ = 0.05.`; },
    local() { const g = k => cv(DATA.wave30, { method: 'knn', k }), t = d => cv(DATA.wave30, { method: 'tree', maxDepth: d }), ks = Array.from({ length: 24 }, (_, i) => i + 1), ds = Array.from({ length: 10 }, (_, i) => i + 1), b = low(ks, g), c = low(ds, t); return `Lowest 5-fold CV error, in the lab under Error vs complexity. On these points: k = ${b} (${f3(g(b))}), and depth ${c} for the tree (${f3(t(c))}). Our tree of depth 3 has ${f3(t(3))}.`; }
  };
  const ROWS = { linear: ['Line', 1], outliers: ['Outliers', 1], sine: ['Sine', 5], step: ['Step', 7] };
  const COLS = [['ols', 'Least squares', 'blue'], ['ridge', 'Ridge', 'teal'], ['lasso', 'Lasso', 'purple'], ['enet', 'Elastic net', 'gold'], ['huber', 'Huber', 'rose'], ['knn', 'k-NN', 'orange'], ['tree', 'Tree', 'green']];
  const rowData = d => ({ d, n: 40, noise: 0.2, seed: 3 }), cell = (d, m) => (LIN.includes(m) ? { method: m, degree: ROWS[d][1] } : m === 'knn' ? KNN : { method: 'tree', maxDepth: 3, minLeaf: 5 });
  const score = (d, m) => test(rowData(d), cell(d, m)), rowMin = d => Math.min(...COLS.map(c => score(d, c[0])));

  /* ---------- the lessons ---------- */
  const T = {
    title: 'Regression, from zero',
    lead: 'No notes needed. The pictures are real fits on made-up points, and every button opens the same fit in the lab above.',
    lab(s) {   // the lab's settings (what api.save wrote) → the lesson that fits them
      const m = s.a_method || 'ols', deg = s.a_degree == null ? 1 : +s.a_degree;
      if (s.panel === 'bv') return 'judge';
      if (m === 'huber') return 'huber';
      if (PEN.includes(m)) return 'shrink';
      if (!LIN.includes(m)) return 'local';
      if (s.a_basis === 'rbf' || deg > 1) return 'curves';
      return s.d === 'linear' ? 'start' : 'ls';
    },
    lessons: [
      { id: 'start', short: 'Start here', title: 'Predict a number', color: 'slate', aspect: '4/3',
        def: '<b>Regression</b> means predicting a number from other numbers, such as a price from a size. It is a kind of <b>supervised learning</b>: learning from examples whose answers are known.',
        idea: 'Each point is one example. A <b>model</b> is a line or a curve that gives an answer for every x. A good one passes close to the points, and also close to points it has never seen.',
        sym: '\\(w\\) is the <b>slope</b>: how much \\(\\hat y\\) grows when \\(x\\) grows by 1. \\(b\\) is the <b>intercept</b>: \\(\\hat y\\) at \\(x=0\\). \\(\\sum\\) means “add up over all points”. Squaring makes misses above and below count alike, and large misses count much more.',
        facts: () => [['Train MSE', 'the error on the points you see'], ['Cross-validation (CV)', 'the tile 5-fold CV MSE. Cut the points into five parts, predict each part with a model fitted to the other four, and average. An estimate for new points.'], ['Test MSE', `the error on 300 fresh points. The lab can draw them because this data is made up: a true line (dashed green) plus noise σ = 0.2. So about σ² = ${f(0.2 ** 2)} of error stays, whatever the model.`]],
        how: ['<b>Settings:</b> choose the data and a method. <b>Train</b> fits the model step by step, <b>Step</b> moves it on a little, <b>Reset</b> goes back to the start.', '<b>Picture:</b> the model is blue, a second one orange, and residuals are red. Drag a point and the fit follows.', '<b>Inspector:</b> click a point or any place to see its numbers.', '<b>Lower panel:</b> residuals, weights (Coefficients), bias and variance, or the error for simple to flexible models.', '<b>Tabs on top:</b> Detective takes one prediction apart, Step by step builds it, Showdown compares two models, Guess first tests you.'],
        set: preset(DATA.line, 'resid', OLS1), watch: () => '',
        ask: ['Can the test error be lower than the training error?', () => `Yes, by luck. Here it is ${f4(test(DATA.line, OLS1))} against ${f4(train(DATA.line, OLS1))}: these 30 points happen to be a bit noisier than usual. On average over many samples, least squares does better on its own points, because they were used to choose the line.`] },

      { id: 'ls', short: 'Least squares', title: 'Least squares', color: 'blue', aspect: '1.1',
        def: '<b>Least squares</b> chooses the line with the smallest mean squared error on the points. For this there is a formula.',
        idea: 'Every point pulls the line toward itself. A point far to the side pulls hardest, like a child at the end of a seesaw. Here one lonely point sits far to the right, well below the true line.',
        sym: '\\(\\bar x\\) and \\(\\bar y\\) are the means. \\(h_i\\) is the <b>leverage</b>, from \\(1/n\\) to 1: the share of its own answer in its own prediction. <b>Cook’s distance</b> \\(D_i\\) joins the residual and the leverage: how much all predictions move without the point. \\(s^2\\) is the sum of squared residuals divided by \\(n-2\\), and the 2 counts slope and intercept.',
        facts: [['You choose', 'nothing for a straight line'], ['What to check', 'the residuals. No pattern: a line is fine. A bend: add features (lesson 3). A few very long ones: try Huber (lesson 5).'], ['Good at', 'straight trends; exact, very fast and easy to explain', 'g'], ['Struggles with', 'curves, outliers, lonely points far to the side', 'b']],
        set: preset(DATA.lone, 'resid', OLS1), watch: 'Large points have high leverage; a red ring marks a large Cook’s distance. Drag the lonely point up and down. Then press Train: a flat line turns into the least squares line.',
        ask: ['Is a point with high leverage always bad?', () => { const k = STEPS.ls(); return `No. If it lies near the line of the others, it makes the fit more certain. It is harmful when its answer is wrong or follows another rule. Here it pulls the slope from ${f3(k.slopes[1])} down to ${f3(k.slopes[0])}.`; }] },

      { id: 'curves', short: 'Curves', title: 'Curves from features', color: 'teal', aspect: '1.1',
        def: 'A <b>feature</b> is an input made from the original one, such as x². Least squares on features gives a curve. With powers of x this is <b>polynomial regression</b>, and the highest power is the <b>degree</b>.',
        idea: 'The recipe does not change: weights times inputs, added up. Only the inputs are new. More features make the model more flexible, and that can help or hurt.',
        sym: '\\(\\phi(x)\\) is the list of features. \\(z_j\\) is feature \\(j\\) after <b>standardizing</b>: subtract its mean over the points and divide by its spread, so all features have the same scale. \\(\\beta_j\\) is its weight, the lab’s <b>coefficient</b>. From here on, \\(b\\) is the prediction where all \\(z_j\\) are 0, which need not be at \\(x=0\\).',
        facts: [['You choose', 'the kind of feature and how many: the degree, or the number and width of the bumps'], ['How to pick', 'the lowest 5-fold CV error (last step). It uses only your own points, while a test on fresh points needs new data.'], ['Good at', 'smooth curves', 'g'], ['Struggles with', 'jumps; places with few points; high degrees near the edges and beyond', 'b']],
        set: preset(DATA.wave, 'cx', CUBE), watch: 'The chart below shows the errors for every degree. Click degree 1, then 12, and watch the curve. Turn on “Each term β·z(x)” to see the parts.',
        ask: ['The model draws a curve. Why is it called a linear model?', () => 'Because it is linear in the weights: the prediction is a weighted sum of features. That is why the same least squares method still finds the best weights, however bent the features are.'] },

      { id: 'shrink', short: 'Ridge and lasso', title: 'Ridge, lasso and elastic net', color: 'purple', aspect: '1.1',
        def: '<b>Regularization</b> adds a price for large weights to the error, so the model stays calm. <b>Ridge</b>, <b>lasso</b> and <b>elastic net</b> are three price lists.',
        idea: 'Keep all twelve features, but make each weight earn its place: it may only be large if it lowers the error enough. The lasso goes further and switches weak features off.',
        sym: () => '\\(\\lambda\\) (lambda) is the strength of the penalty. \\(u_j\\) is the pull on weight \\(j\\), \\(z_{ij}\\) is feature \\(j\\) of point \\(i\\), and \\(r_i\\) is what the other features leave unexplained. The new weight keeps the sign of the pull. One pass over all weights is a <b>sweep</b>, and the method is called coordinate descent. (To train ridge, the lab uses gradient descent.) The elastic net has a second setting ρ, the lasso’s share of the price: ρ = 1 is the lasso.',
        choose: 'the method and <b>λ</b> (and ρ for the elastic net)', good: 'many features and few points. Lasso: shows which features matter. Elastic net: features that are much alike', bad: 'a λ that is too large: the curve becomes too flat',
        set: preset(DATA.wave, 'coef', LASSO), watch: 'Drag the λ marker in the chart below. Far to the right, fewer weights are left and the curve gets flatter. On the way, a weight can also switch back on. Then switch the method to ridge.',
        ask: ['Why are the features standardized first?', () => 'The price depends on the size of the weight. A feature with small numbers needs a large weight and would pay more, only because of its units. On the same scale all features pay the same price. The intercept b pays nothing.'] },

      { id: 'huber', short: 'Outliers', title: 'Outliers and Huber regression', color: 'rose', aspect: '4/3',
        def: '<b>Huber regression</b> fits a line but gives points far from it a smaller weight. An <b>outlier</b> is a point that does not follow the pattern of the others. A method that outliers cannot move much is called <b>robust</b>.',
        idea: 'Squaring makes one large miss count like very many small ones, so least squares bends toward outliers. Huber asks: is this residual much larger than usual? Then the point counts less.',
        sym: '\\(\\sigma\\) (sigma) is the usual size of a residual, estimated together with the line. \\(\\varepsilon\\) (epsilon) says how many \\(\\sigma\\) are still normal. \\(w_i\\) is the weight of point \\(i\\) in the fit (not the slope \\(w\\)). One round of steps 2 and 3 is a <b>reweighting round</b>.',
        facts: () => { const k = STEPS.huber(); return [['You choose', '<b>ε</b>, the threshold (and α, a small ridge penalty that you can leave alone)'], ['How to pick', `Start with 1.35, the usual value. A larger ε trusts more points and comes closer to least squares. Here ${k.low} of ${pts(DATA.out).x.length} points count less than fully: the two outliers at most ${f(k.w[1])}, the others at least ${f(k.w[2])}.`], ['Good at', 'data with a few wrong or strange answers', 'g'], ['Struggles with', 'outliers far to the side: they can pull the line so close that their residual looks normal', 'b']]; },
        set: preset(DATA.out, 'resid', HUB, OLS1), run: 'Normal', watch: 'Model A (blue) is Huber, model B (orange) is least squares. Faded points count less. In the lower panel, points whose blue residual is beyond the ±εσ lines lose weight.',
        ask: ['Why not delete the outliers?', () => 'Sometimes that is right, when you know that a value is an error. But an outlier can also be the most interesting point. Huber needs no yes or no: every point stays, with a weight you can look up. Try to find out where an outlier comes from.'] },

      { id: 'local', short: 'Neighbors and trees', title: 'Local models: trees and neighbors', color: 'orange', aspect: '4/3',
        def: 'A <b>local model</b> has no formula for the whole curve. It predicts the mean answer of some training points near x. A <b>regression tree</b> cuts x into pieces first; <b>k-nearest neighbors</b> takes the k closest points.',
        idea: 'No idea what shape the curve has? Ask the points around you. The two methods differ only in who counts as a neighbor. First the tree, step by step:',
        sym: '\\(t\\) is the <b>threshold</b> of a cut. The <b>SSE</b> is the sum of squared errors around the mean of a group. The first group is the <b>root</b>, and a group that is not cut again is a <b>leaf</b>. The <b>depth</b> is the number of cuts from the root to the leaf.',
        facts: () => [['You choose', 'tree: the <b>maximum depth</b> and the <b>minimum points per leaf</b>. Neighbors: <b>k</b> and the kind of average'], ['How to pick', PICK.local()], ['Good at', 'many shapes; trees also find jumps and give rules you can read', 'g'], ['Struggles with', 'few points. With a tree or an equal average, the curve is a staircase and stays flat beyond the data', 'b']],
        set: preset(DATA.wave30, 'resid', TREE, KNN), run: 'Slow', watch: 'Model A (blue) is the tree, one level of cuts at a time. Model B (orange) is k-NN. Click a place on the plot: the Inspector lists the cuts and the neighbors.',
        ask: ['What happens with k = 1, or with a very deep tree?', () => `Both can repeat every training answer, noise included: the Train MSE can fall to 0. With k = 1 the Test MSE is ${f4(test(DATA.wave30, K1))} here, against ${f4(test(DATA.wave30, KNN))} with k = 5. The next lesson says why.`] },

      { id: 'judge', short: 'Judge and choose', title: 'Is it good, and which model?', color: 'gold', aspect: '1.5',
        def: 'The expected error on new points has three parts. <b>Bias</b>: the model is wrong even on average. <b>Variance</b>: the answer depends on which points you happened to get. <b>Noise</b>: the scatter nobody can predict.',
        idea: 'A stiff model has high bias, a very flexible one has high variance, and the best is usually in between. To see both, the lab repeats the whole experiment 50 times. Here with k-nearest neighbors on the sine wave:',
        sym: '\\(f\\) is the true curve and a bar means the average over the 50 fits. \\(\\sigma^2\\) is the noise variance. The 50 sets come from the lab’s random numbers with seed 2, the same sets for every k. The lab draws the three parts for every x under Bias–variance, and can do so only because it knows the true curve.',
        facts: [['High bias', 'training and CV error are both well above the noise: try a more flexible model'], ['High variance', 'low training error, much higher CV error: more points, more penalty or a simpler model']],
        table: { metric: 'Test MSE', show: v => f3(v), hi: (v, d) => v <= 1.1 * rowMin(d),
          note: 'Models fitted to 40 points, Test MSE on 300 fresh ones without outliers. Lower is better; green is within 10% of the best for that data. A look, not a choice: this is one sample (seed 3), and other samples have other winners. Settings picked by hand: degree 1 for line and outliers, 5 for sine, 7 for step, λ = 0.01, ρ = 0.5, ε = 1.35, k = 5, depth 3 with at least 5 points per leaf. Click a number to open it.',
          rows: Object.keys(ROWS).map(d => [d, ROWS[d][0]]), cols: COLS, score, set: (d, m) => preset(rowData(d), 'resid', cell(d, m)),
          watch: (d, m) => `${COLS.find(c => c[0] === m)[1]} on “${ROWS[d][0].toLowerCase()}”. Look for a pattern in the residuals below: a pattern means that the model misses something.` },
        tree: { q: 'Fit a line first. What do the residuals look like?', ways: [
          ['No pattern', 'Any far-off points?', [['No', 'Least squares', 'blue'], ['A few', 'Huber', 'rose']]],
          ['A pattern', 'What shape is it?', [['A smooth curve', 'Polynomial or RBF', 'teal'], ['Smooth, many features', 'Ridge or lasso', 'purple'], ['Jumps', 'Tree', 'green'], ['Unknown, many points', 'k-NN', 'orange']]]] },
        own: '<b>On your own data:</b> press “Your data…” to paste or open a table, and pick the number to predict and one input. Compare models by the 5-fold CV error; the lab makes test points only for its made-up data. To test your final choice once, keep some rows aside before you start. Prefer the simpler model when two are close. Do not predict far outside the range of your x values.',
        set: preset(DATA.wave30, 'bv', K1, K15), watch: 'Thin lines: the 50 fits of k = 1 (blue) and k = 15 (orange). Click the chart below near x = 0.42 to see bias², variance and noise for both.',
        ask: ['Is the model with the lowest training error the best?', () => `No. k = 1 has a training error of 0, and the largest variance of the three. At x = ${XB} the best of them is k = 5: a little bias, much less variance. Judge a model on points it was not fitted to.`] }
    ],
    words: [['standardized', 'rescaled to mean 0 and spread 1'], ['spread (standard deviation)', 'the usual distance of the values from their mean'], ['coefficient', 'the weight β of a standardized feature'], ['intercept', 'the constant part b of a prediction'], ['noise σ, noise band', 'the made-up scatter around the true curve; the band covers two σ on each side'], ['growing noise', 'a dataset where the scatter gets larger to the right'], ['gradient step', 'one small move of the weights that lowers the error'], ['learning rate η', 'how far a gradient step goes; the lab uses η = 0.5/L, where L is the steepest curvature of the error'], ['sweep', 'one pass over all weights of the lasso or elastic net'], ['reweighting round', 'new weights for the points, then a new fit (Huber)'], ['level', 'all cuts of a tree at the same depth'], ['effective degrees of freedom', 'about how many free numbers the model uses; larger means more flexible'], ['more features than points', 'with more features than points many curves fit exactly; the lab shows the one with the smallest weights'], ['badly conditioned', 'features so alike that gradient descent needs very many steps'], ['leverage', 'how far the features of a point are from those of the others'], ['Cook’s distance', 'how much all predictions move when the point is left out'], ['block diagram', 'in Detective and Step by step: the method drawn as boxes, from x to ŷ'], ['waterfall', 'bars that start at the intercept and add one term after the other until they reach ŷ'], ['S(u, t)', 'the lasso’s shrink rule: move u toward 0 by t, and stop at 0'], ['classification and regression trees (CART)', 'the method that grows the tree, cut by cut'], ['change in the fit','the prediction at a point with it minus the prediction without it'], ['influence','the mean squared change of all predictions when a point is left out'], ['down-weighted', 'counting less than fully in the Huber fit'], ['radial basis function (RBF)', 'a bump-shaped feature with a center and a width'], ['L1, L2', 'two price lists for weights: absolute values (lasso) and squares (ridge)'], ['L1 share ρ', 'the lasso’s part in the elastic net'], ['coordinate descent', 'improving one weight at a time while the others wait'], ['coefficient path', 'every weight drawn against λ'], ['root, leaf', 'the first group of a tree, and a group that is not cut again'], ['share, pull', 'in Detective: how much of the average one neighbor makes up, and how far it moves the prediction'], ['◆', 'the place where Detective and the other tabs explain the prediction'], ['New sample', 'draws new points from the same true curve'], ['Inspect, + Add, Erase', 'what a click on the plot does: show the numbers, add a point, or remove one'], ['Download CSV', 'saves the points as a table of comma-separated values (CSV)'], ['two models', 'overlaid in one picture, or side by side in two'], ['fully trained', 'the dashed blue curve during a run: the exact fit. With high degrees, training can stop (after 300 steps) before it gets there'], ['rescaled units', 'your own table is fitted on a scale from −0.9 to 0.9; the MSE tiles are in the original units of y, squared'], ['the rival', 'in Showdown: model B'], ['lock in', 'in Guess first: fix your guess and see the answer'], ['gap','in Showdown: the distance between the two curves'], ['fold', 'one of the five parts in cross-validation'], ['fresh test points', '300 new points from the true curve that no model was fitted to'], ['underfitting, overfitting', 'too stiff to follow the pattern; so flexible that it follows the noise'], ['principal component', 'one new column that keeps as much of the spread of many columns as possible; for your own tables']]
  };
  T.lessons.forEach(l => { l.steps = STEPS[l.id]; if (l.choose) l.pick = PICK[l.id]; if (WORK[l.id]) l.work = WORK[l.id]; if (typeof l.sym === 'function') l.sym = l.sym(); });
  T.lessons[0].watch = 'The blue line is the fit and the red segments are the residuals. Click a point to read ŷ and r. Then drag one and watch the three error tiles.';
  // the fits behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = [() => bv(K1), () => bv(KNN), () => bv(K15)].concat(Object.keys(ROWS).map(d => () => rowMin(d)), Object.keys(WORK).map(k => () => WORK[k]()), Object.keys(PICK).map(k => () => PICK[k]()), Object.keys(STEPS).map(k => () => STEPS[k]()));
  T._check = { DATA, STEPS, WORK, PICK, fit, train, test, cv, bv, score, preset };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).regression = T;
})();
