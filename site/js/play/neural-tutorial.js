/* The tutorial of the Neural network lab: the content only (tutorial.js lays it out). Lessons 2 to 5 follow one small network
   (two inputs, three hidden neurons, one output) and one training point, the one the lab has pinned when the example opens, so the
   numbers here are the numbers on the lab's screen. Every network is built and trained by neural-algo.js on the same data, seeds and
   settings the “Show it in the lab” buttons open. Trained numbers belong to a number of steps, which the lab shows in its Run row. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.neural, K = PG.tut, { f, par, rd, same, N, W } = K, once = K.memo();

  /* ---------- the settings (link parameters of the lab) ---------- */
  const DEF = { task: 'cls', d: 'circles', n: 200, noise: 0.15, test: 0.3, seed: 1, ws: 1, f: 'x1,x2', h: '4-4', act: 'tanh', init: 'xavier', opt: 'adam', lr: 0.03, bs: 10 };
  const set = o => Object.assign({}, DEF, o);
  // the network of lessons 2 to 5. Seeds: chosen so that the rounded numbers on the page give the rounded results on the page (ok below)
  const BASE = { seed: 9, ws: 151, h: '3', opt: 'sgd', lr: 0.3 };
  const DEEP = { seed: 9, h: '8-8-8-8', act: 'sigmoid', opt: 'sgd', lr: 0.3 }, DEEPOK = Object.assign({}, DEEP, { act: 'relu', init: 'he' });
  const OVER = { d: 'overlap', noise: 0.3, n: 100, test: 0.5, seed: 3, h: '8-8', act: 'relu', init: 'he', lr: 0.01 };
  // exploding gradients: the first version of the lab's scenario. Starting weights 13: one of the draws in which the error grows at every layer
  const BOOM = A.scenarioSet(A.scenario('explode'), 0), BSTEPS = 1000; ['l2', 'drop', 'nm', 'cl', 'sd', 'se'].forEach(k => delete BOOM[k]);   // (switched off, as in the lab)
  const STEPS = 1000, OSTEPS = 2000;   // training steps behind the pictures (OSTEPS: the lesson on overfitting)

  /* ---------- the runs ---------- */
  function trainer(o) {   // as rebuild() in neural.js
    const s = set(o), D = A.makeData({ task: s.task, data: s.d, n: s.n, noise: s.noise, seed: s.seed, testFrac: s.test });
    return A.trainer({ X: D.X, y: D.y, isTest: D.isTest, task: s.task, feats: s.f.split(','), hidden: s.h === 'none' ? [] : s.h.split('-').map(Number), act: s.act, init: s.init, seed: s.ws, opt: s.opt, lr: s.lr, batch: s.bs, l2: s.l2 || 0, drop: s.drop || 0, norm: s.nm || 'none', clip: s.cl || 0 });
  }
  // the network after `steps` training steps, never changed afterwards; path = the weight (l, j, i) after every step
  const run = (o, steps, watch) => once(JSON.stringify([set(o), steps, watch || 0]), () => {
    const T = trainer(o), w = () => T.net.W[watch[0]][watch[1]][watch[2]], path = watch ? [w()] : null;
    for (let k = 0; k < steps; k++) { if (!T.step()) break; if (path) path.push(w()); }
    const X = T.cfg.X, y = T.cfg.y; let best = T.hist[0]; T.hist.forEach(h => { if (h.test < best.test) best = h; });
    return { T, net: T.net, X, y, isTest: T.cfg.isTest, loss: T.losses(), score: T.scores(), last: T.last, hist: T.hist, best, epoch: T.epoch, path };
  });
  const J = 0, I = 1;                                      // the followed weight: from input x₂ (I) to the first hidden neuron (J)
  const start = () => run(BASE, 0), one = () => run(BASE, 1), end = () => run(BASE, STEPS, [1, J, I]);
  const FEATS = ['x1', 'x2'], sg = M.sigmoid, slope = a => 1 - a * a;
  // everything about the followed point in the untrained network: forward pass, error signals, gradients
  const P = () => once('point', () => { const r = start(), i = r.T.train[0], x = r.X[i], net = r.net, c = A.forward(net, x), d = A.backward(net, c, r.y[i]); return { i, x, y: r.y[i], net, z: c.z, a: c.a, d, W: net.W, p: c.a[2][0], L: A.lossZ(net, c.z[2][0], r.y[i]) }; });
  // the loss of the followed point when the followed weight is moved by h and nothing else changes
  function nudged(h) { const q = P(), W = q.W.map(L => L && L.map(r => r.slice())); W[1][J][I] += h; const n = Object.assign({}, q.net, { W }); return A.lossZ(n, A.forward(n, q.x).z[2][0], q.y); }

  /* ---------- text ---------- */
  const at = p => N(`(${f(p[0])}, ${f(p[1])})`), pct = v => Math.round(100 * v) + '%', p1 = v => (100 * v).toFixed(1) + '%';
  const sci = v => (v > 0 ? v.toExponential(1).replace('-', '\u2212') : '0'), int = n => n.toLocaleString('en-US');
  const H = j => 'h¹' + '₁₂₃₄₅₆₇₈'[j], A_ = () => K.dot('blue', 'A (blue circles)'), B_ = () => K.dot('orange', 'B (orange squares)');

  /* ---------- drawing ---------- */
  const BOX = { x0: -1, x1: 1, y0: -1, y1: 1 }, view = (w, h) => PG.view(BOX, w, h, { equal: true, pad: 3 });
  // t in [−1, 1] as in the lab: orange positive, blue negative, the surface at 0
  const paint = C => { const s = PG.rgb(C.surface), p = PG.rgb(C.orange), n = PG.rgb(C.blue); return (t, amp) => { const c = t >= 0 ? p : n, a = Math.min(1, Math.abs(t)) * (amp || 1); return s.map((v, k) => v + (c[k] - v) * a); }; };
  function shade(ctx, v, net, C) {   // the output over the plane, with the boundary p = ½
    const cp = A.compile(net, FEATS), col = paint(C); PG.field(ctx, v, (x, y) => col(2 * cp.run([x, y]) - 1, 0.6), { res: v.w < 130 ? 2 : 3 });
    ctx.strokeStyle = PG.rgba(C.ink, 0.75); ctx.lineWidth = v.w < 130 ? 1.4 : 2; PG.contour(ctx, v, (x, y) => cp.run([x, y]), 0.5, { step: v.w < 130 ? 3 : 5 });
  }
  function points(ctx, v, r, C, o) {   // class A circles, class B squares; training points filled, test points hollow, as in the lab
    o = o || {}; const s = o.r || Math.max(1.4, v.w / 75);
    r.X.forEach((x, i) => { if (o.only && !o.only(i)) return; const c = C.cls[r.y[i]], t = r.isTest[i]; ctx.globalAlpha = o.alpha ? o.alpha(i) : 1; PG.marker(ctx, v.X(x[0]), v.Y(x[1]), s, r.y[i], t ? C.surface : c, t ? c : PG.rgba(C.surface, 0.9), t ? Math.max(1, s * 0.5) : 0.8); }); ctx.globalAlpha = 1;
  }
  const map = (r, o) => (ctx, w, h, C) => { o = o || {}; const v = view(w, h); if (!o.plain) shade(ctx, v, r.net, C); if (w > 130 || o.dots) points(ctx, v, r, C, o); if (o.more) o.more(ctx, v, C); };
  // what every neuron of a network puts out over the plane, on a coarse grid (the small tiles of the lab)
  const G = 22, grids = new WeakMap();
  function tiles(net) {
    if (grids.has(net)) return grids.get(net);
    const cp = A.compile(net, FEATS), v = net.sizes.map(n => Array.from({ length: n }, () => new Float64Array(G * G)));
    for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) { cp.run([-1 + 2 * (i + 0.5) / G, 1 - 2 * (j + 0.5) / G]); v.forEach((L, l) => L.forEach((m, u) => (m[j * G + i] = cp.acts[l][u]))); }
    const last = net.sizes.length - 1, out = v.map((L, l) => L.map(m => { const mx = Math.max(...m.map(Math.abs), 1e-12); return m.map(q => (l === last ? 2 * q - 1 : q / mx)); }));
    grids.set(net, out); return out;
  }
  const rrect = (ctx, x, y, s) => { const r = s * 0.2; ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + s, y, x + s, y + s, r); ctx.arcTo(x + s, y + s, x, y + s, r); ctx.arcTo(x, y + s, x, y, r); ctx.arcTo(x, y, x + s, y, r); ctx.closePath(); };   // round corners, as in the lab
  function tile(ctx, x, y, s, m, C) {
    const c = document.createElement('canvas'); c.width = c.height = G; const o = c.getContext('2d'), im = o.createImageData(G, G), col = paint(C);
    m.forEach((t, k) => { const q = col(t); im.data.set([q[0], q[1], q[2], 255], 4 * k); }); o.putImageData(im, 0, 0); ctx.imageSmoothingEnabled = true; ctx.save(); rrect(ctx, x, y, s); ctx.clip(); ctx.drawImage(c, x, y, s, s); ctx.restore();
  }
  // the network as the lab draws it: a tile per neuron, a line per weight (orange solid positive, blue dashed negative).
  // o = { x: the point (a small ring in every tile), upto: last layer already computed, val(l, j) and valCol(l, j, C): the number under a tile,
  //       edge(l, j, i, C) → { w, col, dash } or null (faint), on: [[l, j], …] (thick frames), hot: [l, j, i] (the followed weight) }
  const netPic = (net, o) => (ctx, w, h, C) => {
    o = o || {}; const S = net.sizes, nc = S.length, rows = Math.max(...S), T = tiles(net), left = 24, right = 12, top = 24, gap = o.val ? 19 : 8;
    const s = Math.min(48, (w - left - right) / (nc + (nc - 1) * 0.72), (h - top - 6 - rows * gap) / rows), X = l => left + l * (w - left - right - s) / (nc - 1), y0 = n => top + (h - top - 4 - n * (s + gap)) / 2, Y = (l, j) => y0(S[l]) + j * (s + gap), upto = o.upto == null ? nc : o.upto;
    for (let l = 1; l < nc; l++) for (let j = 0; j < S[l]; j++) for (let i = 0; i < S[l - 1]; i++) {
      const v = net.W[l][j][i], e = o.edge ? o.edge(l, j, i, C) : { w: Math.min(5, 0.5 + 1.6 * Math.abs(v)), col: v >= 0 ? C.orange : C.blue, dash: v < 0 };
      ctx.beginPath(); ctx.moveTo(X(l - 1) + s, Y(l - 1, i) + s / 2); ctx.lineTo(X(l), Y(l, j) + s / 2);
      ctx.strokeStyle = e ? PG.rgba(e.col, 0.85) : C.line; ctx.lineWidth = e ? e.w : 1; ctx.setLineDash(e && e.dash ? [5, 4] : []); ctx.lineCap = 'butt'; ctx.stroke(); ctx.setLineDash([]);
    }
    for (let l = 0; l < nc; l++) {
      const tight = nc > 3 && (w - left - right - s) / (nc - 1) < 58;   // the lab shortens the names in the same way
      PG.text(ctx, l === 0 ? (tight ? 'In' : 'Input') : l === nc - 1 ? (tight ? 'Out' : 'Output') : nc > 3 ? (tight ? 'H' : 'Hidden ') + l : 'Hidden', Math.max(20, Math.min(w - 22, X(l) + s / 2)), 11, { C, size: 11, bold: true, align: 'center' });
      for (let j = 0; j < S[l]; j++) {
        const x = X(l), y = Y(l, j), lit = l <= upto, on = (o.on || []).some(q => q[0] === l && q[1] === j);
        if (lit) tile(ctx, x, y, s, T[l][j], C); else { ctx.fillStyle = C.sunk; rrect(ctx, x, y, s); ctx.fill(); PG.text(ctx, '?', x + s / 2, y + s / 2, { C, size: 13, color: C.ink2, align: 'center' }); }
        ctx.strokeStyle = on ? C.ink : C.ink2; ctx.lineWidth = on ? 3 : 1.2; rrect(ctx, x, y, s); ctx.stroke();
        if (lit && o.x) { ctx.beginPath(); ctx.arc(x + s * (o.x[0] + 1) / 2, y + s * (1 - o.x[1]) / 2, 3.2, 0, 7); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.stroke(); }
        if (l === 0) PG.text(ctx, ['x₁', 'x₂'][j], x - 5, y + s / 2, { C, size: 12, bold: true, align: 'right' });
        const t = o.val && o.val(l, j); if (t) PG.text(ctx, t, Math.max(20, Math.min(w - 21, x + s / 2)), y + s + 9, { C, size: 11.5, mono: true, bold: true, align: 'center', color: o.valCol ? o.valCol(l, j, C) : C.ink });
      }
    }
    if (o.hot) { const [l, j, i] = o.hot, x0 = X(l - 1) + s, y0_ = Y(l - 1, i) + s / 2, x1 = X(l), y1 = Y(l, j) + s / 2; ctx.beginPath(); ctx.arc((x0 + x1) / 2, (y0_ + y1) / 2, 8, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.stroke(); }
  };
  // training (solid) and test loss (dashed) per epoch, as in the lab
  const curves = (r, o) => (ctx, w, h, C) => {
    o = o || {}; const e = r.hist[r.hist.length - 1].epoch, mx = o.max || Math.max(...r.hist.map(q => Math.max(q.train, q.test))) * 1.08, v = K.axes(ctx, w, h, C, { x0: 0, x1: e, y0: 0, y1: mx }, { x: 'epochs', y: 'loss', yt: o.yt, xt: [[e > 100 ? 100 * Math.floor(e / 100) : 10 * Math.floor(e / 10)].map(q => [q, String(q)])[0]].concat(o.best ? [[r.best.epoch, String(r.best.epoch)]] : []) });
    if (o.best) K.seg(ctx, v, [r.best.epoch, 0], [r.best.epoch, mx], C.ink2, 1.2, [2, 3]);
    K.line(ctx, v, r.hist.map(q => [q.epoch, q.test]), C.rose, 2.4, [6, 4]); K.line(ctx, v, r.hist.map(q => [q.epoch, q.train]), C.teal, 2.4);
    if (o.best) K.ring(ctx, v, [r.best.epoch, r.best.test], C, 6);
    (o.tags || []).forEach(([s, x, y, c]) => PG.text(ctx, s, v.X(x * e), v.Y(y * mx), { C, size: 12, bold: true, halo: true, color: C[c] }));
  };

  /* ---------- the lessons, step by step ---------- */
  const STEP = {
    neuron() {
      const q = P(), E = end(), x = q.x, w = q.W[1][J], z = q.z[1][J], a = q.a[1][J], w2 = E.net.W[1][J], b2 = E.net.b[1][J], c2 = A.forward(E.net, x), z2 = c2.z[1][J], a2 = c2.a[1][J], X2 = x.map(v => rd(v, 2));
      const ok = same(rd(w[0], 2) * X2[0] + rd(w[1], 2) * X2[1], z, 2) && same(Math.tanh(rd(z, 2)), a, 2) && same(rd(w2[0], 2) * X2[0] + rd(w2[1], 2) * X2[1] + rd(b2, 2), z2, 2) && same(Math.tanh(rd(z2, 2)), a2, 2) && q.net.b[1][J] === 0;
      const cut = (ctx, v, W, b, col, lw, dash) => { const P = []; for (let t = -1.2; t <= 1.21; t += 0.1) { const n = Math.hypot(W[0], W[1]), u = [W[0] / n, W[1] / n]; P.push([-b / n * u[0] - t * 1.5 * u[1], -b / n * u[1] + t * 1.5 * u[0]]); } K.line(ctx, v, P, col, lw, dash); };
      return { ok, list: [
        { t: 'Read', d: 'The neuron receives the numbers of one point.', alt: 'The points of two classes and the ringed point with its two coordinates', tex: 'x=(x_1,\\ x_2)',
          draw: (ctx, wd, h, C) => { const v = view(wd, h); points(ctx, v, start(), C, { alpha: () => 0.35 }); K.seg(ctx, v, [-1, 0], [1, 0], C.ink2, 1); K.seg(ctx, v, [0, -1], [0, 1], C.ink2, 1); K.seg(ctx, v, [0, x[1]], x, C.ink, 2, [5, 3]); K.seg(ctx, v, [x[0], 0], x, C.ink, 2, [5, 3]); PG.marker(ctx, v.X(x[0]), v.Y(x[1]), 5, q.y, C.cls[q.y]); K.ring(ctx, v, x, C, 9); PG.text(ctx, `x₁ = ${f(x[0])}`, v.X(x[0]) - 6, v.Y(0) + 13, { C, size: 12, bold: true, halo: true }); PG.text(ctx, `x₂ = ${f(x[1])}`, v.X(0) - 6, v.Y(x[1]), { C, size: 12, bold: true, halo: true, align: 'right' }); },
          n: [`Follow the ringed point at ${at(x)}. It belongs to class ${A_()}.`] },
        { t: 'Add up', d: 'Multiply every input by its weight, add the products, add the bias.', alt: 'Two inputs with their weights and the bias, added up in one neuron', tex: 'z=w_1x_1+w_2x_2+b',
          draw: (ctx, wd, h, C) => {
            const X0 = 0.17 * wd, X1 = 0.78 * wd, Y = [0.2 * h, 0.5 * h, 0.83 * h], r = 0.115 * wd, it = [['x₁', f(x[0]), w[0], C.orange], ['x₂', f(x[1]), w[1], C.orange], ['bias', 'b', 0, C.slate]];
            it.forEach(([n, t, v, c], i) => { ctx.beginPath(); ctx.moveTo(X0 + r, Y[i]); ctx.lineTo(X1 - r - 2, Y[1]); ctx.strokeStyle = c; ctx.lineWidth = i === 2 ? 1.5 : 1 + 2.2 * Math.abs(v); ctx.stroke(); K.node(ctx, X0, Y[i], r, '', c, C); PG.text(ctx, n, X0, Y[i] - (i === 2 ? 0 : 7), { C, size: 12, bold: true, align: 'center' }); if (i < 2) PG.text(ctx, t, X0, Y[i] + 8, { C, size: 11.5, mono: true, align: 'center' }); });
            [[`× ${f(w[0])}`, 0.46, 0.27], [`× ${f(w[1])}`, 0.44, 0.44], [`+ ${f(0)}`, 0.5, 0.76]].forEach(([s, a1, b1]) => PG.text(ctx, s, a1 * wd, b1 * h, { C, size: 12, mono: true, bold: true, halo: true, align: 'center' }));
            K.node(ctx, X1, Y[1], r * 1.35, '', C.blue, C, { on: true }); PG.text(ctx, 'z', X1, Y[1] - 8, { C, size: 13, bold: true, align: 'center' }); PG.text(ctx, f(z), X1, Y[1] + 9, { C, size: 12.5, bold: true, mono: true, align: 'center' });
          },
          n: [`${W(`z = ${f(w[0])} · ${f(x[0])} + ${f(w[1])} · ${f(x[1])} + ${f(0)} = ${f(z)}`)}`, 'The starting weights are random numbers, and every bias starts at 0.'] },
        { t: 'Bend', d: 'Send the sum through a curve, the activation function.', alt: 'The tanh curve with the sum z and the activation a of the ringed point', tex: 'a=f(z)=\\tanh(z)',
          draw: (ctx, wd, h, C) => { const v = K.axes(ctx, wd, h, C, { x0: -3.2, x1: 3.2, y0: -1.15, y1: 1.15 }, { x: 'sum z', y: 'activation a', yt: [[-1, '−1'], [0, '0'], [1, '1']], xt: [[-2, '−2'], [0, '0'], [2, '2']] }); K.seg(ctx, v, [-3.2, 0], [3.2, 0], C.line, 1); K.curve(ctx, v, Math.tanh, C.blue, 3); K.seg(ctx, v, [z, -1.15], [z, a], C.ink, 1.8, [4, 3]); K.seg(ctx, v, [-3.2, a], [z, a], C.ink, 1.8, [4, 3]); K.dots(ctx, v, [[z, a]], C.blue, { r: 5 }); K.ring(ctx, v, [z, a], C, 8); K.tag(ctx, v, `a = ${f(a)}`, [z, a], C, 6, 20); },
          n: [`${W(`a = tanh(${f(z)}) = ${f(a)}`)}. This <b>activation</b> is what the neuron passes on.`, 'tanh squeezes any sum into the range from −1 to 1.'] },
        { t: 'Learn', d: 'Training moves the weights and the bias, and with them the cut z = 0.', alt: 'What the trained neuron puts out over the plane, with its cut before and after training', tex: 'w_1x_1+w_2x_2+b=0',
          draw: (ctx, wd, h, C) => { const v = view(wd, h), cp = A.compile(E.net, FEATS), col = paint(C); PG.field(ctx, v, (p, r) => { cp.run([p, r]); return col(cp.acts[1][J], 0.6); }); points(ctx, v, E, C, { alpha: () => 0.75, r: v.w / 95 }); cut(ctx, v, w, 0, C.ink, 2, [6, 4]); cut(ctx, v, w2, b2, C.ink, 3); K.ring(ctx, v, x, C, 8); PG.text(ctx, 'before', v.X(-0.97), v.Y(0.13), { C, size: 12, bold: true, halo: true }); PG.text(ctx, 'after', v.X(-0.97), v.Y(-0.6), { C, size: 12, bold: true, halo: true }); },
          n: [`After ${int(STEPS)} training steps: ${W(`z = ${par(w2[0])} · ${f(x[0])} + ${f(w2[1])} · ${f(x[1])} + ${f(b2)} = ${f(z2)}`)}, and tanh gives ${N(f(a2))}.`, 'Color: orange where a is positive, blue where it is negative.'] }] };
    },
    forward() {
      const q = P(), [z1, a1] = [q.z[1], q.a[1]], v = q.W[2][0], z = q.z[2][0], x = q.x, X2 = x.map(t => rd(t, 2)), S = s => ({ x, upto: s, val: (l, j) => (l <= s ? f(q.a[l][j], l === 2 ? 3 : 2) : ''), edge: (l, j, i, C) => (l === s ? { w: Math.min(5, 0.6 + 2 * Math.abs(q.W[l][j][i])), col: q.W[l][j][i] >= 0 ? C.orange : C.blue, dash: q.W[l][j][i] < 0 } : null) });
      const ok = q.y === 0 && z1.every((t, j) => same(rd(q.W[1][j][0], 2) * X2[0] + rd(q.W[1][j][1], 2) * X2[1], t, 2) && same(Math.tanh(rd(t, 2)), a1[j], 2)) && same(a1.reduce((s, t, j) => s + rd(t, 2) * rd(v[j], 2), 0), z, 2) && same(sg(rd(z, 2)), q.p, 3) && same(-Math.log(1 - rd(q.p, 3)), q.L, 3);
      return { ok, list: [
        { t: 'Enter', d: 'The two numbers of the point become the input layer.', alt: 'The network with only the input layer computed', tex: 'a^{(0)}=(x_1,\\ x_2)', draw: netPic(q.net, S(0)),
          n: [`The same point as in lesson 2: ${at(x)}. Its true class is ${A_()}.`, 'The small ring in every picture marks this point.'] },
        { t: 'Hidden layer', d: 'Three neurons read the same inputs, each with its own weights.', alt: 'The network with the hidden layer computed', tex: 'a^{(1)}=f\\bigl(W^{(1)}a^{(0)}+b^{(1)}\\bigr)', draw: netPic(q.net, S(1)),
          n: [`${H(0)}: sum ${N(f(z1[0]))}, tanh gives ${N(f(a1[0]))}.`, `${H(1)}: sum ${N(f(z1[1]))}, gives ${N(f(a1[1]))}. ${H(2)}: sum ${N(f(z1[2]))}, gives ${N(f(a1[2]))}.`] },
        { t: 'Output', d: 'One last neuron adds up the three results. The sigmoid σ turns its sum into a probability.', alt: 'The network with the output computed', tex: '\\begin{gathered}z^{(2)}=W^{(2)}a^{(1)}+b^{(2)}\\\\ \\hat y=\\sigma(z^{(2)})=\\tfrac{1}{1+e^{-z^{(2)}}}\\end{gathered}', draw: netPic(q.net, S(2)),
          n: [W(`z = ${a1.map((t, j) => `${par(v[j])} · ${par(t)}`).join(' + ')} = ${f(z)}`), `${W(`p(B) = σ(${f(z)}) = ${f(q.p, 3)}`)}: the network says B, ${pct(q.p)} sure.`] },
        { t: 'Loss', d: 'Compare with the true class. The loss is large when the network is sure and wrong.', alt: 'The loss of a point of class A for every probability', tex: '\\begin{gathered}L=-\\bigl[y\\log\\hat y\\\\ +(1-y)\\log(1-\\hat y)\\bigr]\\end{gathered}',
          draw: (ctx, wd, h, C) => { const g = K.axes(ctx, wd, h, C, { x0: 0, x1: 1, y0: 0, y1: 3.4 }, { x: 'p(B)', y: 'loss, true class A', xt: [[0, '0'], [0.5, '0.5']], yt: [[0, '0'], [1, '1'], [2, '2'], [3, '3']] }); K.curve(ctx, g, p => (p < 0.966 ? -Math.log(1 - p) : NaN), C.teal, 3); K.seg(ctx, g, [q.p, 0], [q.p, q.L], C.ink, 1.8, [4, 3]); K.seg(ctx, g, [0, q.L], [q.p, q.L], C.ink, 1.8, [4, 3]); K.dots(ctx, g, [[q.p, q.L]], C.teal, { r: 5 }); K.ring(ctx, g, [q.p, q.L], C, 8); K.tag(ctx, g, `L = ${f(q.L, 3)}`, [q.p, q.L], C, -84, -12); },
          n: [`Class A means y = 0, so ${W(`L = −log(1 − ${f(q.p, 3)}) = ${f(q.L, 3)}`)}.`, 'With p(B) near 0 the loss would be near 0. The network is not trained yet, so this answer is only luck.'] }] };
    },
    backprop() {
      const q = P(), v = q.W[2][0][J], dL = q.d[2][0], d1 = q.d[1][J], a = q.a[1][J], sl = slope(a), x = q.x[I], g = d1 * x, h = 0.1, Lp = nudged(h), Lm = nudged(-h), num = (Lp - Lm) / (2 * h), w = q.W[1][J][I];
      const ok = same(rd(q.p, 3) - q.y, dL, 3) && same(1 - rd(a, 3) ** 2, sl, 3) && same(rd(v, 3) * rd(dL, 3) * rd(sl, 3), d1, 3) && same(rd(d1, 3) * rd(x, 3), g, 3) && same((rd(Lp, 4) - rd(Lm, 4)) / (2 * h), g, 3) && Math.abs(num - g) < 2e-4;
      const back = { x: q.x, on: [[1, J]], val: (l, j) => (l ? f(q.d[l][j], l === 2 ? 3 : 3) : ''), valCol: (l, j, C) => C.rose, edge: (l, j, i, C) => (l === 2 ? { w: 0.8 + 6 * Math.abs(q.W[2][0][i] * dL), col: C.rose } : null) };
      const grads = q.d[1].flatMap(d => q.x.map(t => Math.abs(d * t))).concat(q.a[1].map(t => Math.abs(dL * t))), gm = Math.max(...grads);
      const grad = { x: q.x, on: [[1, J]], hot: [1, J, I], edge: (l, j, i, C) => { const t = q.d[l][j] * q.a[l - 1][i]; return { w: 0.5 + 6 * Math.abs(t) / gm, col: t >= 0 ? C.orange : C.blue, dash: t < 0 }; }, val: (l, j) => (l === 1 && j === J ? f(d1, 3) : l === 0 && j === I ? f(x) : ''), valCol: (l, j, C) => (l === 1 ? C.rose : C.ink) };
      return { ok, g, list: [
        { t: 'Error', d: 'Start at the output: how far is the answer from the truth?', alt: 'A line from 0 to 1 with the true answer and the output, and the error between them', tex: '\\delta^{(2)}=\\frac{\\partial L}{\\partial z^{(2)}}=\\hat y-y',
          draw: (ctx, wd, hh, C) => { const X = t => 0.1 * wd + 0.8 * wd * t, y = 0.56 * hh; ctx.strokeStyle = C.ink2; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(0), y); ctx.lineTo(X(1), y); ctx.stroke(); [0, 0.5, 1].forEach(t => { ctx.beginPath(); ctx.moveTo(X(t), y - 5); ctx.lineTo(X(t), y + 5); ctx.stroke(); PG.text(ctx, String(t), X(t), y + 18, { C, size: 11.5, align: 'center', color: C.ink2 }); });
            PG.marker(ctx, X(0), y, 7, 0, C.blue); K.node(ctx, X(q.p), y, 8, '', C.orange, C, { on: true, fill: 1 }); PG.arrow(ctx, X(0) + 4, y - 30, X(q.p), y - 30, { color: C.rose, lw: 3.5, head: 10 }); PG.text(ctx, `δ = ${f(dL, 3)}`, X(q.p / 2), y - 48, { C, size: 14, bold: true, align: 'center', color: C.rose }); PG.text(ctx, 'true: y = 0', X(0) - 12, y + 42, { C, size: 12, bold: true }); PG.text(ctx, `output ŷ = ${f(q.p, 3)}`, X(1) + 6, y + 42 + 20, { C, size: 12, bold: true, align: 'right' }); PG.text(ctx, 'p(B)', X(1), y - 16, { C, size: 11.5, align: 'right', color: C.ink2 }); },
          n: [`${W(`δ = ${f(q.p, 3)} − ${q.y} = ${f(dL, 3)}`)}. Positive: the sum z is too high and should go down.`] },
        { t: 'Send it back', d: 'Each hidden neuron gets the error times its weight, times the slope of its activation.', alt: 'The error signals of the hidden neurons', tex: '\\delta^{(1)}=\\bigl(W^{(2)\\top}\\delta^{(2)}\\bigr)\\odot f\'(z^{(1)})', draw: netPic(q.net, back),
          n: [`Neuron ${H(J)} (thick frame) sends its result with weight ${N(f(v, 3))}. The slope of tanh there is ${W(`1 − a² = 1 − ${f(a, 3)}² = ${f(sl, 3)}`)}.`, W(`δ = ${f(v, 3)} · ${f(dL, 3)} · ${f(sl, 3)} = ${f(d1, 3)}`)] },
        { t: 'Gradient', d: 'For every weight: the error at its end times the number it carries.', alt: 'The network with lines as wide as the gradient of each weight', tex: '\\frac{\\partial L}{\\partial w_{ji}}=\\delta_j\\,a_i', draw: netPic(q.net, grad),
          n: [`Follow the ringed weight, from x₂ to ${H(J)}: ${W(`${f(d1, 3)} · ${f(x, 3)} = ${f(g, 3)}`)}.`, 'Wide lines: weights that matter most for this point. Blue dashed: a negative gradient.'] },
        { t: 'Check', d: 'Move this one weight a little and run forward again. The loss must change as predicted.', alt: 'The loss of the point as the followed weight changes, with the slope at its value', tex: '\\frac{L(w+0.1)-L(w-0.1)}{0.2}',
          draw: (ctx, wd, hh, C) => { const R = 1.6, Y = [-R, -0.8, 0, 0.8, R].map(nudged), lo = Math.min(...Y) - 0.02, hi = Math.max(...Y) + 0.04, c = K.axes(ctx, wd, hh, C, { x0: w - R, x1: w + R, y0: lo, y1: hi }, { x: `weight w`, y: 'loss L', xt: [[w, f(w)]], yt: [[q.L, f(q.L)]] }); K.curve(ctx, c, t => nudged(t - w), C.rose, 3); K.line(ctx, c, [[w - 1.1, q.L - 1.1 * g], [w + 1.1, q.L + 1.1 * g]], C.ink, 1.8, [6, 4]); K.dots(ctx, c, [[w - h, Lm], [w + h, Lp]], C.rose, { r: 3.5 }); K.ring(ctx, c, [w, q.L], C, 9); PG.text(ctx, `slope ${f(g, 3)}`, c.X(w) + 8, c.Y(q.L) + 24, { C, size: 12.5, bold: true, halo: true }); },
          n: [`${W(`(${f(Lp, 4)} − ${f(Lm, 4)}) / 0.2 = ${f(num, 3)}`)}, as in step 3 (to three decimals).`, `This check needs two more forward passes for every weight. Backpropagation finds all ${A.paramCount(q.net.sizes)} gradients in one pass back.`] }] };
    },
    train() {
      const S = start(), O = one(), E = end(), G1 = O.last, w0 = S.net.W[1][J][I], g = G1.g[1][J][I], w1 = O.net.W[1][J][I], lr = BASE.lr, idx = G1.idx, inB = i => idx.includes(i), Ls = idx.map(i => A.lossZ(S.net, A.forward(S.net, S.X[i]).z[2][0], S.y[i])), B = idx.length, gm = Math.max(...G1.g.flat(2).filter(v => v != null).map(Math.abs));
      const ok = !inB(P().i) && same(rd(w0, 4) - lr * rd(g, 4), w1, 4) && same(Ls.reduce((s, v) => s + v, 0) / B, G1.loss, 9) && same(Ls.reduce((s, v) => s + rd(v, 2), 0) / B, G1.loss, 2);
      return { ok, loop: { from: 1, to: 4, ask: 'Did the held-out loss reach a new low in the last few epochs?', back: 'Yes: take the next batch', on: 'no' }, list: [
        { t: 'Batch', d: `Draw ${B} training points at random.`, alt: 'The points, with the ten of the first batch marked', rule: `batch size B = ${B}`,
          draw: (ctx, w, h, C) => { const v = view(w, h); points(ctx, v, S, C, { alpha: i => (inB(i) ? 1 : 0.22) }); idx.forEach(i => K.ring(ctx, v, S.X[i], C, 6)); },
          n: [`There are ${S.T.train.length} training points. One pass over all of them is an <b>epoch</b>.`, `The other ${S.T.test.length} points are held out for testing.`] },
        { t: 'Forward', d: 'Run every point through the network and average the losses.', alt: 'The losses of the ten points and their mean', tex: 'J=\\frac1B\\sum_{b=1}^{B}L_b',
          draw: (ctx, w, h, C) => { const mx = Math.max(...Ls) * 1.25, v = K.axes(ctx, w, h, C, { x0: 0, x1: B, y0: 0, y1: mx }, { x: 'points of the batch', y: 'loss', yt: [[0, '0'], [1, '1']] }); Ls.forEach((q, k) => { ctx.fillStyle = PG.rgba(C.cls[S.y[idx[k]]], 0.8); ctx.fillRect(v.X(k + 0.15), v.Y(q), v.X(0.7) - v.X(0), v.Y(0) - v.Y(q)); PG.marker(ctx, v.X(k + 0.5), v.Y(0) - 9, 3.4, S.y[idx[k]], C.surface, C.ink, 1.2); }); K.seg(ctx, v, [0, G1.loss], [B, G1.loss], C.ink, 2, [6, 4]); PG.text(ctx, `mean ${f(G1.loss)}`, v.X(B) - 2, v.Y(mx) + 7, { C, size: 12.5, bold: true, halo: true, align: 'right' }); },
          n: [`The mean loss of this first batch is ${N(`J = ${f(G1.loss)}`)}.`, 'One bar per point. The mark in each bar shows the true class.'] },
        { t: 'Backward', d: 'Backpropagation gives a gradient per point. Average them.', alt: 'The network with lines as wide as the mean gradient', tex: 'g=\\frac1B\\sum_{b=1}^{B}\\delta_j\\,a_i',
          draw: netPic(S.net, { on: [[1, J]], hot: [1, J, I], edge: (l, j, i, C) => { const t = G1.g[l][j][i]; return { w: 0.5 + 6 * Math.abs(t) / gm, col: t >= 0 ? C.orange : C.blue, dash: t < 0 }; } }),
          n: [`For the weight from lesson 4 the average is ${N(`g = ${f(g, 4)}`)}. Lesson 4 had ${N(f(P().d[1][J] * P().x[I], 3))}, from one other point.`] },
        { t: 'Update', d: 'Move every weight and bias a small step against its gradient.', alt: 'The followed weight over all training steps', tex: 'w\\leftarrow w-\\eta\\,g',
          draw: (ctx, w, h, C) => { const Q = E.path, lo = Math.min(...Q), hi = Math.max(...Q), v = K.axes(ctx, w, h, C, { x0: 0, x1: STEPS, y0: lo - 0.3, y1: hi + 0.4 }, { x: 'steps', y: 'the weight w', xt: [[0, '0'], [STEPS, int(STEPS)]].slice(0, 1), yt: [[w0, f(w0, 1)], [Q[STEPS], f(Q[STEPS], 1)]] }); K.line(ctx, v, Q.map((q, k) => [k, q]), C.purple, 3); K.ring(ctx, v, [STEPS, Q[STEPS]], C, 5); },
          n: [W(`w = ${f(w0, 4)} − ${lr} · ${f(g, 4)} = ${f(w1, 4)}`), `A tiny move. After ${int(STEPS)} of them (picture) the weight is ${N(f(E.path[STEPS]))}.`] },
        { t: 'Stop', d: 'Keep the network that had the lowest loss on held-out points.', alt: 'Training and test loss over the epochs', rule: 'small loss on points it never trained on', draw: curves(E, { yt: [[0, '0'], [0.5, '0.5']], tags: [['test (dashed)', 0.42, 0.72, 'rose'], ['training', 0.1, 0.3, 'teal']] }),
          n: [`After ${int(STEPS)} steps (epoch ${E.epoch}) the training loss is ${N(f(E.loss.train))}, down from ${N(f(S.loss.train))}.`, `The test loss, ${N(f(E.loss.test))}, is still falling. It rose for a moment at epoch ${E.hist.find((h, k) => k && h.test > E.hist[k - 1].test).epoch}, so do not stop at the first rise. The lab runs until you press Pause.`] }] };
    },
    vanish() {
      const R = run(DEEP, 1), Q = run(DEEPOK, 1), S0 = run(DEEP, 0), R2 = run(DEEP, STEPS), Q2 = run(DEEPOK, STEPS), L = 5, mean = r => r.reduce((s, v) => s + v, 0) / r.length, d = [1, 2, 3, 4, 5].map(l => mean(R.last.deltaAbs[l])), g = R.last.layerAbs, k = Q.last.layerAbs;
      const i = S0.T.train[0], c = A.forward(S0.net, S0.X[i]), j = K.pickBest(8, j => same(rd(c.a[4][j], 2) * (1 - rd(c.a[4][j], 2)), c.a[4][j] * (1 - c.a[4][j]), 2), () => 0), a = c.a[4][j];
      const rows = (v, lab, text, col, max) => (ctx, w, h, C) => K.hbars(ctx, w, h, C, [5, 4, 3, 2, 1].map(l => ({ name: lab(l), v: v(l), text: text(l), color: C[col(l)] })), { name: 66, num: 58, max: max || Math.max(...[1, 2, 3, 4, 5].map(v)) });
      const wl = l => (l === 5 ? 'W⁵ (last)' : l === 1 ? 'W¹ (first)' : 'W' + '⁰¹²³⁴⁵'[l]), log = q => l => Math.log10(q[l]) + 6, top = Math.max(log(g)(L), log(k)(L));   // steps 3 and 4 share one scale
      const ratio = r => Math.round(r[L] / r[1]);
      return { ok: j >= 0 && rd(d[4] / d[3], 0) >= 2, list: [
        { t: 'Slope', d: 'Going back through a neuron multiplies the error by the slope of its activation.', alt: 'The slopes of sigmoid and tanh', tex: "\\sigma'(z)=\\sigma(z)\\bigl(1-\\sigma(z)\\bigr)\\le\\tfrac14",
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -4.5, x1: 4.5, y0: 0, y1: 1.12 }, { x: 'sum z', y: 'slope', yt: [[0.25, '0.25'], [1, '1']], xt: [[0, '0']] }); K.seg(ctx, v, [-4.5, 0.25], [4.5, 0.25], C.line, 1.2); K.curve(ctx, v, z => slope(Math.tanh(z)), C.blue, 2.4, [6, 4]); K.curve(ctx, v, z => sg(z) * (1 - sg(z)), C.orange, 3.4); PG.text(ctx, 'tanh', v.X(0.9), v.Y(0.72), { C, size: 12.5, bold: true, color: C.blue }); PG.text(ctx, 'sigmoid', v.X(1.7), v.Y(0.31), { C, size: 12.5, bold: true, color: C.orange, halo: true }); },
          n: [`A sigmoid neuron of hidden layer 4 puts out ${N(`a = ${f(a)}`)}. Its slope: ${W(`${f(a)} · (1 − ${f(a)}) = ${f(a * (1 - a))}`)}.`, 'The slope of a sigmoid is never above 0.25.'] },
        { t: 'Shrink', d: 'Every layer multiplies again, by weights and slopes. Small factors pile up.', alt: 'The mean size of the error in each layer, shrinking to almost nothing', tex: "\\delta^{(l)}=\\bigl(W^{(l+1)\\top}\\delta^{(l+1)}\\bigr)\\odot f'(z^{(l)})", draw: rows(l => d[l - 1], l => (l === 5 ? 'output' : 'hidden ' + l), l => d[l - 1].toFixed(d[l - 1] >= 0.001 ? 3 : 4), () => 'rose'),
          n: [`Mean size of δ in the first batch. From the output to hidden layer 4 it falls from ${N(f(d[4], 2))} to ${N(f(d[3], 3))}.`, `At hidden layer 1 only ${N(d[0].toFixed(4))} is left.`] },
        { t: 'Vanish', d: 'So the first layers get almost no gradient and barely learn.', alt: 'The gradient per layer on a log scale, sigmoid network', tex: '\\frac{\\partial L}{\\partial W^{(l)}}=\\delta^{(l)}\\,a^{(l-1)\\top}', draw: rows(log(g), wl, l => sci(g[l]), l => (l < 2 ? 'rose' : 'teal'), top),
          n: [`The gradient of W¹ is about ${int(100 * Math.round(ratio(g) / 100))} times smaller than that of W⁵.`, `After ${int(STEPS)} steps of SGD with η = ${DEEP.lr} the loss is still ${N(f(R2.loss.train))}, and ${pct(R2.score.test)} of the test points are right: no better than a coin toss.`] },
        { t: 'Repair', d: 'Use ReLU, whose slope is 1 for positive sums, with starting weights of the right size.', alt: 'The gradient per layer on a log scale, ReLU network', tex: '\\sigma^2_{\\text{weights}}=\\frac{2}{n_\\text{in}}\\ \\ \\text{(He)}', draw: rows(log(k), wl, l => sci(k[l]), () => 'teal', top),
          n: [`Same network, same data. Now the gradient of W¹ is only about ${ratio(k)} times smaller than that of W⁵.`, `After ${int(STEPS)} steps the loss is ${Q2.loss.train < 0.001 ? 'below ' + N('0.001') : N(f(Q2.loss.train, 3))}, and ${pct(Q2.score.test)} of the test points are right.`] }] };
    },
    explode() {
      const R0 = run(BOOM, 0), R = run(BOOM, 1), B = run(BOOM, 6), CL = run(with_(BOOM, { cl: 5 }), BSTEPS), HE = run(with_(BOOM, { init: 'he' }), BSTEPS), mean = r => r.reduce((s, v) => s + Math.abs(v), 0) / r.length;
      const c = R0.T.train.map(i => A.forward(R0.net, R0.X[i])), a = [0, 1, 2, 3, 4].map(l => mean(c.flatMap(q => q.a[l]))), d = [1, 2, 3, 4, 5].map(l => mean(R.last.deltaAbs[l]));
      const S = B.T.steps, big = v => (v >= 1e4 ? '10' + String(Math.floor(Math.log10(v))).replace(/\d/g, q => '⁰¹²³⁴⁵⁶⁷⁸⁹'[q]) : int(Math.round(v))), g = R.last.norm, sc = run(with_(BOOM, { cl: 5 }), 1).last.scale, k5 = 5 / Math.round(g);
      const lay = l => (l === 0 ? 'input' : l === 5 ? 'output' : 'hidden ' + l), bars = (ls, v, text, col, o) => (ctx, w, h, C) => K.hbars(ctx, w, h, C, ls.map(l => ({ name: lay(l), v: v[l], text: text(v[l]), color: C[col] })), Object.assign({ name: 66, num: 44 }, o));
      const dd = [0].concat(d), logc = (r, col, name) => (ctx, w, h, C) => { const e = r.hist[r.hist.length - 1].epoch, v = K.axes(ctx, w, h, C, { x0: 0, x1: e, y0: -2.2, y1: 4.2 }, { x: 'epochs', y: 'training loss, log scale', yt: [[-2, '0.01'], [0, '1'], [2, '100'], [4, '10⁴']], xt: [[60, '60']] }); K.line(ctx, v, r.hist.map(q => [q.epoch, Math.log10(q.train)]), C[col], 2.8); PG.text(ctx, name, v.X(0.42 * e), v.Y(1.2), { C, size: 12.5, bold: true, color: C[col], halo: true }); };
      const fin = S.filter(q => isFinite(q.loss));
      return { ok: a.every((v, l) => !l || v > a[l - 1]) && d.every((v, l) => !l || v < d[l - 1]) && B.T.diverged && fin.length === 3 && same(k5, sc, 5), list: [
        { t: 'Too large', d: 'With large starting weights, the numbers grow on their way forward.', alt: 'The mean size of the results in each layer, growing from the input to hidden layer 4', tex: 'z^{(l)}=W^{(l)}a^{(l-1)}+b^{(l)}', draw: bars([4, 3, 2, 1, 0], a, v => f(v, v < 10 ? 2 : 1), 'purple'),
          n: [`Mean size of the results. The inputs have ${N(f(a[0]))}, hidden layer 4 already ${N(f(a[4], 1))}.`, `The answers should lie between about −1 and 1, so the first loss is ${N(int(Math.round(R0.loss.train)))}.`] },
        { t: 'Grow', d: 'The error grows as well, on its way back through the same large weights.', alt: 'The mean size of the error in each layer, growing from the output to hidden layer 1', tex: "\\delta\\leftarrow\\bigl(W^{\\top}\\delta\\bigr)\\odot f'(z)", draw: bars([5, 4, 3, 2, 1], dd, v => int(Math.round(v)), 'rose'),
          n: [`Mean size of δ in the first batch: ${N(int(Math.round(d[4])))} at the output, ${N(int(Math.round(d[0])))} at hidden layer 1.`, 'A weight gradient is δ times an activation. Here both are large.'] },
        { t: 'Explode', d: 'A huge gradient makes a huge step. The next gradient is larger still.', alt: 'The loss of the first three batches as bars on a log scale, then not a number', tex: 'w\\leftarrow w-\\eta\\,\\frac{\\partial L}{\\partial w}',
          draw: (ctx, w, h, C) => { const top = Math.log10(fin[2].loss); K.hbars(ctx, w, h, C, [1, 2, 3, 4].map(k => { const v = S[k - 1] && S[k - 1].loss, on = isFinite(v); return { name: 'step ' + k, v: on ? Math.log10(v) : top, text: on ? big(v) : 'too big', color: on ? C.orange : C.rose }; }), { name: 50, num: 56, max: top }); },
          n: [`The loss of each batch, on a log scale: about ${N(big(fin[0].loss))}, then ${N(big(fin[1].loss))}, then ${N(big(fin[2].loss))}.`, `After step ${B.T.iter} the computer can no longer write the numbers. The lab shows <b class="lit">NaN</b>: not a number.`] },
        { t: 'Clip', d: 'If the whole gradient is longer than a limit c, shorten it to c.', alt: 'The training loss with clipping falls from thousands to almost nothing', tex: 'g\\leftarrow g\\cdot\\min\\!\\Bigl(1,\\ \\frac{c}{\\lVert g\\rVert}\\Bigr)', draw: logc(CL, 'teal', 'clipped at 5'),
          n: [`Step 1: the length is ${N(int(Math.round(g)))}. With c = 5 all gradients are multiplied by ${W(`5 / ${int(Math.round(g))} = ${k5.toFixed(5)}`)}. The direction stays.`, `After ${int(BSTEPS)} steps the loss is ${N(f(CL.loss.train, 3))}.`] },
        { t: 'Start right', d: 'Better still: starting weights of the right size, so that nothing grows.', alt: 'The training loss with He starting weights starts low and falls', tex: '\\sigma^2_{\\text{weights}}=\\frac{2}{n_\\text{in}}\\ \\ \\text{(He)}', draw: logc(HE, 'green', 'He weights'),
          n: [`For 8 inputs, He draws weights with a spread of ${W('√(2 / 8) = 0.5')}. “Large random” uses 1.5.`, `The first loss is only ${N(f(HE.hist[0].train))}. After ${int(BSTEPS)} steps it is ${N(f(HE.loss.train, 3))}.`] }] };
    },
    overfit() {
      const O = run(OVER, OSTEPS), L2 = run(Object.assign({}, OVER, { l2: 0.01 }), OSTEPS), DR = run(Object.assign({}, OVER, { drop: 0.3 }), OSTEPS), pr = (r, i) => A.predict(r.net, r.X[i]);
      const i = K.pickBest(O.X.length, i => O.isTest[i] && (pr(O, i) > 0.5) !== (O.y[i] === 1) && (pr(L2, i) > 0.5) === (O.y[i] === 1) && Math.max(...O.X[i].map(Math.abs)) < 0.85, i => -Math.abs(pr(O, i) - pr(L2, i))), x = O.X[i], own = (r, d) => { const p = pr(r, i); return N((p > 0.995 || p < 0.005 ? p.toFixed(3) : f(p, d || 2))); };
      // the dropout masks of the first batch, drawn as the trainer draws them (same generator, one mask per point and layer).
      // Shown: the point of the batch in which both an active neuron is switched off and an active neuron stays on
      const F0 = run(Object.assign({}, OVER, { drop: 0.3 }), 0), F1 = run(Object.assign({}, OVER, { drop: 0.3 }), 1), rng = M.rng(1299709 + 3);
      const draws = F1.last.idx.map(e => { const m = A.dropMasks(F0.net, 0.3, rng)[1], a = A.forward(F0.net, F0.X[e]).a[1]; return { m, a, s: Math.min(Math.max(...a.map((v, j) => (m[j] ? 0 : v))), Math.max(...a.map((v, j) => (m[j] ? v : 0)))) }; });
      const exact = draws.filter(q => q.a.every((v, j) => !q.m[j] || same(rd(v, 2) / 0.7, v * q.m[j], 2)));   // every rounded a / 0.7 gives the number shown
      const { m: mask, a: act } = (exact.length ? exact : draws).reduce((b, q) => (q.s > b.s ? q : b)), used = act.map((v, j) => v * mask[j]);
      const j = K.pickBest(8, j => mask[j] > 0 && act[j] > 0.05 && same(rd(act[j], 2) / 0.7, used[j], 2), j => -act[j]), ring = (ctx, v, C) => { PG.marker(ctx, v.X(x[0]), v.Y(x[1]), 5, O.y[i], C.surface, C.cls[O.y[i]], 2.4); K.ring(ctx, v, x, C, 10); };
      const cl = O.y[i] ? 'B' : 'A';
      return { ok: i >= 0 && j >= 0, i, list: [
        { t: 'Hold out', d: 'Keep some points away from training. They play the part of new data.', alt: 'Filled training points and hollow test points', rule: 'train on some points, test on the others', draw: map(O, { plain: true, more: ring }),
          n: [`${O.T.train.length} filled points to train on, ${O.T.test.length} hollow points to test. The classes overlap.`, 'In this lab they also help you choose settings: a <b>validation set</b>. A final score needs a third set.', `Follow the ringed test point, class ${cl}.`] },
        { t: 'Overfit', d: 'A large network trained for long bends around single training points.', alt: 'A ragged boundary that follows single points', rule: 'low training loss, high test loss', draw: map(O, { more: ring }),
          n: [`New set-up: two layers of 8 ReLU neurons, Adam with η = ${OVER.lr}, ${int(OSTEPS)} steps.`, `Training loss ${N(f(O.loss.train))}, test loss ${N(f(O.loss.test))}.`, `The ringed point gets ${W(`p(B) = ${own(O)}`)}: sure and wrong.`] },
        { t: 'Read the curves', d: 'The test loss falls, turns and rises, while the training loss keeps falling.', alt: 'The training loss falls while the test loss turns and rises', rule: 'keep the network from the lowest point', draw: curves(O, { best: true, yt: [[0, '0'], [1, '1'], [2, '2']], tags: [['test', 0.45, 0.72, 'rose'], ['training', 0.55, 0.17, 'teal']] }),
          n: [`The test loss was lowest, ${N(f(O.best.test))}, at epoch ${O.best.epoch} (ringed). Wait a few epochs to be sure, then keep that network: <b>early stopping</b>.`] },
        { t: 'L2 penalty', d: 'Add a price for large weights. This discourages overly complicated boundaries.', alt: 'A simpler boundary with the penalty', tex: 'J+\\frac{\\lambda}{2}\\sum w^2', draw: map(L2, { more: ring }),
          n: [`With ${N('λ = 0.01')} the test loss is ${N(f(L2.loss.test))}.`, `The ringed point now gets ${W(`p(B) = ${own(L2)}`)}: right, and less sure.`] },
        { t: 'Dropout', d: 'For each point of a batch, switch every hidden neuron off with probability p. Scale up the others.', alt: 'The eight neurons of the first hidden layer, some switched off', tex: '\\tilde a_j=\\begin{cases}0&\\text{off}\\\\ \\frac{a_j}{1-p}&\\text{on}\\end{cases}',
          draw: (ctx, w, h, C) => { const r = Math.min(10, h / 26), top = 24, dy = (h - top - 6) / 8, x0 = 0.2 * w, x1 = 0.62 * w; PG.text(ctx, 'layer 1', x0, 11, { C, size: 11.5, bold: true, align: 'center' }); PG.text(ctx, 'passed on', x1 + 12, 11, { C, size: 11.5, bold: true, align: 'center' });
            act.forEach((v, q) => { const y = top + (q + 0.5) * dy, off = !mask[q]; PG.text(ctx, f(v), x0 - 13, y, { C, size: 11.5, mono: true, align: 'center', color: C.ink2 }); K.node(ctx, x0 + 20, y, r * 0.8, '', C.green, C, { fill: Math.min(1, 0.1 + v) }); PG.arrow(ctx, x0 + 34, y, x1 - 16, y, { color: off ? C.line : C.ink2, lw: 1.5, head: 6 });
              if (off) { ctx.strokeStyle = C.rose; ctx.lineWidth = 2.6; ctx.beginPath(); ctx.moveTo(x1 - r * 0.7, y - r * 0.7); ctx.lineTo(x1 + r * 0.7, y + r * 0.7); ctx.moveTo(x1 + r * 0.7, y - r * 0.7); ctx.lineTo(x1 - r * 0.7, y + r * 0.7); ctx.stroke(); } else K.node(ctx, x1, y, r * 0.8, '', C.green, C, { fill: Math.min(1, 0.1 + v), on: q === j });
              PG.text(ctx, off ? 'off' : f(used[q]), x1 + 32, y, { C, size: 11.5, mono: true, bold: q === j, align: 'center', color: off ? C.rose : C.ink }); }); },
          n: [`${N('p = 0.3')}, one point of the first batch: ${mask.filter(v => !v).length} of 8 are off. The thick one passes on ${W(`${f(act[j])} / 0.7 = ${f(used[j])}`)}.`, `After training, all are on. Test loss: ${N(f(DR.loss.test))}.`] }] };
    }
  };

  /* ---------- the last lesson: sizes of networks ---------- */
  const SHAPES = [['blobs', 'Two blobs'], ['circles', 'Two rings'], ['xor', 'XOR'], ['spiral', 'Spirals']], SIZES = [['none', 'no hidden layer', 'slate'], ['2', '2 neurons', 'blue'], ['4', '4 neurons', 'teal'], ['8', '8 neurons', 'purple'], ['8-8', '8 and 8', 'orange']];
  const cell = (d, h) => ({ d, h, seed: 9, ws: 3 }), size = (d, h) => run(cell(d, h), STEPS), sname = h => (h === 'none' ? 'No hidden layer' : h === '8-8' ? 'Two layers of 8 neurons' : `${h} hidden neurons`);
  const COUNT = () => {
    const net = size('spiral', '8-8').net, S = net.sizes, per = [1, 2, 3].map(l => S[l] * (S[l - 1] + 1)), tot = A.paramCount(S);
    return { ok: per.reduce((s, v) => s + v, 0) === tot, alt: 'A network with 2 inputs, two hidden layers of 8 neurons and one output', intro: 'How many numbers does training have to find? The network with two hidden layers of 8 neurons:',
      draw: (ctx, w, h, C) => { const X = l => 0.12 * w + 0.253 * w * l, Y = (l, j) => 26 + (h - 34) * ((j + 0.5) / 8 + (8 - S[l]) / 16); for (let l = 1; l < 4; l++) for (let j = 0; j < S[l]; j++) for (let i = 0; i < S[l - 1]; i++) { ctx.beginPath(); ctx.moveTo(X(l - 1), Y(l - 1, i)); ctx.lineTo(X(l), Y(l, j)); ctx.strokeStyle = PG.rgba(C.ink2, 0.35); ctx.lineWidth = 0.9; ctx.stroke(); } S.forEach((n, l) => { PG.text(ctx, String(n), X(l), 12, { C, size: 13, bold: true, align: 'center' }); for (let j = 0; j < n; j++) K.node(ctx, X(l), Y(l, j), 6, '', [C.slate, C.purple, C.purple, C.orange][l], C, { fill: 0.5 }); }); },
      steps: [`First hidden layer: every neuron has 2 weights and a bias. ${W(`8 · (2 + 1) = ${per[0]}`)}`, `Second hidden layer: 8 weights and a bias each. ${W(`8 · (8 + 1) = ${per[1]}`)}`, `Output: ${W(`1 · (8 + 1) = ${per[2]}`)}`],
      so: `Together ${N(`${per.join(' + ')} = ${tot}`)} parameters, for ${size('spiral', '8-8').T.train.length} training points. The lab shows this count in the tile Parameters.` };
  };
  const loss = (o, k, d) => f(run(o, k).loss.train, d == null ? 2 : d), with_ = (b, o) => Object.assign({}, b, o);

  /* ---------- the lessons ---------- */
  const FIRST = { h: '4-4' }, FSTEPS = 300;   // the lab's settings on a first visit
  const T = {
    title: 'Neural networks, from zero',
    lead: 'No notes needed. The networks in the pictures are trained by the lab’s own code, and every button opens the same network in the lab above.',
    lab: s => {
      const layers = s.h === 'none' ? 0 : String(s.h || '').split('-').length;
      return s.mx === 'detective' ? 'forward' : s.mx === 'story' ? 'backprop' : +s.l2 || +s.drop || s.d === 'overlap' ? 'overfit' : s.init === 'large' && layers >= 4 || +s.cl ? 'explode' : layers >= 4 ? 'vanish' : s.d === 'spiral' || s.d === 'xor' ? 'choose' : String(s.h) === '3' && s.opt === 'sgd' ? 'train' : s.d === 'circles' && String(s.h) === '4-4' ? 'start' : 'train';
    },
    lessons: [
      { id: 'start', short: 'Start here', title: 'What a neural network does', color: 'slate',
        def: 'A <b>neural network</b> is a chain of small calculators, called <b>neurons</b>, that turns some input numbers into an answer. It learns from examples: training changes its numbers until the answers fit. The kind in this lab is a <b>multilayer perceptron (MLP)</b>.',
        idea: 'Neurons stand in <b>layers</b>. Every line between two neurons is a <b>weight</b>: how strongly one listens to the other. Here the input is the position of a point, and the answer is its class.',
        film: () => { const S = run(FIRST, 0), E = run(FIRST, FSTEPS); return [
          [map(S, { plain: true }), `<b>The examples</b> (“Circles” in the lab). Made-up points of class ${A_()} and class ${B_()}. Filled points train the network, hollow ones test it.`],
          [map(S, { dots: true }), `<b>Before training.</b> The weights are random. ${p1(S.score.test)} of the test points are right, about as good as guessing.`],
          [netPic(E.net), '<b>Inside, once trained.</b> Every small picture is one neuron: its result at every place of the plane. Orange is positive, blue is negative. In the output, orange is above ½ and blue below. Wide lines are large weights.'],
          [map(E, { dots: true }), `<b>After ${FSTEPS} steps.</b> The color is the answer: orange for B, blue for A. ${p1(E.score.test)} of the test points are right.`]]; },
        how: ['<b>Run:</b> Play trains the network, Step makes one training step, Reset starts again from the same random weights. The tiles show the loss (the average mistake) and the accuracy.',
          '<b>Network picture:</b> press − or + above a hidden layer to change its size. Orange solid lines are positive weights, blue dashed lines negative ones.',
          '<b>Output over the plane:</b> click a point to <b>pin</b> it. The numbers in the network are then for this point. The line across the map is where the answer changes. A thick outline marks a training point that the network gets wrong.',
          '<b>Inspector:</b> click a neuron, a line, a point or a chart, and it explains the numbers behind it.',
          '<b>Scenarios:</b> the bar above the lab opens ready-made cases, such as overfitting or exploding gradients, with versions to compare.',
          '<b>Tabs on top:</b> Detective shows every number of one calculation, Storyteller replays how the network learns from one point, Guess first tests you.'],
        set: set(FIRST), run: '5×',
        watch: 'Watch the line on the map close around the orange squares, and the loss curve fall. Then click a small picture in the network.',
        ask: ['What can a network without a hidden layer do?', () => `From x₁ and x₂ it can only draw one straight line. On these two rings that is not enough: ${pct(run({ h: 'none' }, STEPS).score.test)} of the test points are right after ${int(STEPS)} steps. The hidden layers make the curves. Try it: press “− layer” twice, then Play.`] },

      { id: 'neuron', short: 'One neuron', title: 'One neuron: add up, then bend', color: 'blue', choose: 'the <b>activation function</b> of the hidden neurons',
        def: 'A <b>neuron</b> multiplies each input by a weight, adds the products and a <b>bias</b>, and sends the sum through a curve, its <b>activation function</b>. The bias is one more number that the neuron learns.',
        idea: 'The network here has three hidden neurons. We open the first one. It reads only x₁ and x₂, so its sum is zero along a straight line. That makes <b>one cut</b> through the plane: positive on one side, negative on the other.',
        sym: () => '', pick: () => 'Start with ReLU or tanh. ReLU suits deep networks, because its slope is 1 for every positive sum (lesson 6).',
        good: 'one straight cut: this side or that side', bad: 'anything curved, if it reads only x₁ and x₂: that takes several neurons together',
        how: () => 0,
        set: set(BASE),
        watch: 'The lab has pinned the same point. Click the top picture under “Hidden 1”: the Inspector shows the sum and the tanh of this lesson. Then press Play and watch its cut move.',
        ask: ['Why bend at all? What if the activation is linear?', () => { const L = run({ seed: 9, ws: 3, act: 'linear' }, STEPS); return `Then the layers melt together: a weighted sum of weighted sums is again one weighted sum, so from x₁ and x₂ any number of layers draws one straight line. Trained with Adam at η = 0.03, two layers of 4 linear neurons get ${pct(L.score.test)} of the test points of the two rings right after ${int(STEPS)} steps. With tanh the same network gets ${pct(run({ seed: 9, ws: 3 }, STEPS).score.test)}. The straight line of lesson 1 scored differently because its points and starting weights were different.`; }] },

      { id: 'forward', short: 'Forward pass', title: 'The forward pass: from a point to a probability', color: 'teal', choose: 'the number of <b>hidden layers</b> and of <b>neurons</b> in each, and the input features',
        def: 'The <b>forward pass</b> runs one point through the network, layer by layer, from the input to the answer. The <b>loss</b> then says with one number how bad the answer is.',
        idea: 'Every layer works with the results of the layer before it. Here the answer is <b>p(B)</b>, the probability that the point belongs to class B. Above ½ the network says B, otherwise A.',
        sym: '\\(a^{(l)}\\) holds the results of layer \\(l\\), and \\(a^{(0)}\\) is the input. \\(W^{(l)}\\) is the table of weights into layer \\(l\\), \\(b^{(l)}\\) its biases, and \\(f\\) the activation. \\(\\hat y\\) is the answer. The true class \\(y\\) is 0 for A and 1 for B. \\(\\log\\) is the natural logarithm, and this loss is called <b>cross-entropy</b>.',
        facts: () => [['You choose', 'the number of <b>layers</b> and <b>neurons</b> (lesson 9), and the <b>input features</b>'], ['Input features', 'Besides x₁ and x₂ you can feed in ready-made curves such as x₁², x₁x₂ or sin x₁. Then the hidden layers have less to build.'],
          ['Predict a number', 'Choose <b>Regress</b> under Task. The output is then the sum z itself, and the loss is half the squared error, ½(ŷ − y)². The tiles show R²: 1 is a perfect fit.']],
        set: set(with_(BASE, { mx: 'detective' })),
        watch: 'The panel shows the same calculation, box by box, for the point under the diamond ◆. Here a line shows weight times incoming result: orange adds, blue subtracts. Drag ◆ to another place.',
        ask: ['What is the loss of a network that answers ½ for every point?', () => `${W(`−log(½) = ${f(Math.LN2, 3)}`)}, whatever the class. The loss alone does not tell you the accuracy: a network that gives every true class a little more than ½ has nearly the same loss, and every point right. Our untrained network starts at ${N(f(start().loss.train, 3))} on the training points.`] },

      { id: 'backprop', scn: ['backprop'], short: 'Backpropagation', title: 'Backpropagation: who caused the error?', color: 'rose',
        def: '<b>Backpropagation</b> finds, for every weight, how much the loss would change if that weight grew a little. This number is the <b>gradient</b> of the weight.',
        idea: 'The error starts at the output and travels <b>back</b> through the same weights. Each step multiplies by one simple factor. That is the <b>chain rule</b> of calculus.',
        sym: '\\(\\delta\\) (delta) is the <b>error signal</b> of a neuron: how the loss changes with its sum \\(z\\). \\(f\'\\) is the slope of the activation, \\(\\odot\\) multiplies entry by entry, and \\(\\top\\) turns the table of weights around, because we walk back. \\(\\partial L/\\partial w\\) means how much \\(L\\) changes per small change of \\(w\\). \\(w_{ji}\\) is the weight from neuron \\(i\\) to neuron \\(j\\).',
        facts: () => { const u = A.sgdOne(P().net, P().x, P().y, BASE.lr); return [['Reading a gradient', 'Positive: a larger weight makes the loss worse, so the weight should go down. Negative: it should go up. Near 0: moving this weight a little changes almost nothing.'],
          ['Good at', 'all gradients at once, exactly, for about the work of a few forward passes', 'g'], ['Struggles with', 'many layers with small slopes: the signal can fade away (lesson 6)', 'b'],
          ['One step', `Move every weight and every bias by −0.3 times its gradient (0.3 is the learning rate η of lesson 5). For this point p(B) falls from ${N(f(u.before.yhat, 3))} to ${N(f(u.after.yhat, 3))}, and the loss from ${N(f(u.before.loss, 3))} to ${N(f(u.after.loss, 3))}.`]]; },
        set: set(with_(BASE, { mx: 'story' })),
        watch: 'Press Replay in the panel. The network runs forward, then the rose error signals travel back. The last step moves all weights and biases once, on a copy: compare p(B) before and after.',
        ask: ['The gradient of a weight is −0.2. Should the weight go up or down?', () => 'Up. The gradient says that the loss falls when the weight grows. Gradient descent moves against the gradient, and minus a negative number is a step up.'] },

      { id: 'train', short: 'Training', title: 'The training loop', color: 'purple',
        def: '<b>Training</b> repeats four small steps, hundreds or thousands of times: take a few points, run forward, run backward, move the weights. The plain version is called <b>stochastic gradient descent (SGD)</b>.',
        idea: 'Think of walking downhill in fog. The gradient tells you the slope under your feet, and the <b>learning rate</b> η (eta) sets the length of your step.',
        sym: '\\(B\\) is the number of points in the batch, \\(L_b\\) the loss of point \\(b\\) and \\(J\\) their mean. \\(g\\) is the mean gradient of one weight, and \\(\\eta\\) is the learning rate.',
        facts: () => [['You choose', '<b>η</b>, the <b>batch size</b>, the <b>optimizer</b>, and when to stop'],
          ['How to pick η', `Try values 3 to 10 times apart. Training loss after ${int(STEPS)} steps here: ${[0.001, 0.3, 3].map(lr => `${N(loss(with_(BASE, { lr }), STEPS, 3))} for η = ${lr}`).join(', ')}. Too small hardly moves. SGD on this small network stands even 3, but the optimizer Adam (next row) does not: it jumps about and ends at ${N(loss(with_(BASE, { opt: 'adam', lr: 3 }), STEPS, 3))}.`],
          ['Optimizers', 'In the lab: “Method”. <b>SGD</b> takes the plain step. <b>Momentum</b> keeps 0.9 of its last move, like a rolling ball. <b>RMSProp</b> and <b>Adam</b> scale the step of every weight by its recent gradients, so tiny gradients still give useful steps.'],
          ['Batch size', 'Small batches: quick, noisy steps. “all”: one smooth step per epoch.']],
        set: set(BASE), run: '1×',
        watch: 'The loss hardly moves at first, then falls, and the boundary closes. “step” in the Run row counts the updates. Click a line in the network to see its gradient and its last step.',
        ask: ['Why not use all points for every step?', () => `You can: choose “all” and press Reset. With dropout (lesson 8) off, every step then uses each of the ${start().T.train.length} training points once, but it costs more than 10 times the work. A batch of 10 gives a rough gradient, and the network takes many more steps in the same time.`] },

      { id: 'vanish', scn: ['vanish'], short: 'Vanishing gradients', title: 'When the gradient vanishes', color: 'orange',
        def: 'A <b>vanishing gradient</b> is an error signal that shrinks at every layer on its way back, until the first layers receive almost nothing and stop learning.',
        idea: 'Deep networks have many layers, and the signal is multiplied at each one. Here: four hidden layers of 8 <b>sigmoid</b> neurons. The bars show how much arrives.',
        sym: '\\(\\sigma(z)\\) is the sigmoid, a curve from 0 to 1. \\(l\\) counts the layers. \\(\\sigma^2_{\\text{weights}}\\) is the variance (squared spread) of the random starting weights, and \\(n_\\text{in}\\) the number of inputs of a neuron. In steps 3 and 4 a bar is the average size of the gradients in one layer, for the first batch; 5.8e−5 means 0.000058. The bars share one <b>log scale</b>: each time a gradient is 10 times smaller, its bar loses the same length.',
        facts: () => { const Z = run(with_(DEEP, { act: 'tanh', init: 'zeros' }), 1).last.layerAbs; return [['You choose', 'the <b>activation</b> and the <b>initialization</b>, the rule for the random starting weights'],
          ['How to pick', '<b>He</b> for ReLU and leaky ReLU, <b>Xavier</b> for tanh. They keep the signal about the same size from layer to layer. Xavier is also the usual start for sigmoid, but there the small slope still shrinks the signal, as you see here.'],
          ['Zeros', `Without dropout (lesson 8), all neurons of a layer stay twins. With tanh, W¹ to W⁵ all get a gradient of ${Z.slice(1).every(v => v === 0) ? 'exactly 0' : 'almost 0'}.`, 'b'],
          ['Too small or large', 'Small random: the signal fades. Large random: tanh and sigmoid work on their flat ends, and with other activations the gradients can <b>explode</b> (lesson 7).', 'b']]; },
        set: set(DEEP), run: '1×',
        watch: 'Look at the gradient bars at the bottom right: W¹ is far below W⁵, and the loss settles near 0.69. For the numbers of the lesson, press Reset and Step once. Then set Activation to ReLU and Initialization to He, and press Play.',
        ask: ['Does a better optimizer help?', () => { const a = run(with_(DEEP, { opt: 'adam', lr: 0.03 }), 250), b = run(with_(DEEP, { opt: 'adam', lr: 0.03 }), STEPS), c = run(with_(DEEP, { opt: 'adam', lr: 0.03, init: 'small' }), STEPS); return `Often. Adam scales up tiny gradients. With η = 0.03 this sigmoid network has a loss of ${N(f(a.loss.train))} after 250 steps and ${b.loss.train < 0.01 ? 'less than ' + N('0.01') : N(f(b.loss.train))} after ${int(STEPS)}. It is no cure for everything: with small random starting weights it still has ${N(f(c.loss.train))} after ${int(STEPS)} steps. Good starting weights and ReLU repair the cause.`; }] },

      { id: 'explode', scn: ['explode'], short: 'Exploding gradients', title: 'When the gradient explodes', color: 'rose',
        def: 'An <b>exploding gradient</b> is an error signal that grows from layer to layer on its way back, until one step throws the weights so far away that the network breaks.',
        idea: 'The opposite of lesson 6. Here: four hidden layers of 8 <b>leaky ReLU</b> neurons that learn to predict a number, with starting weights about three times too large.',
        sym: '\\(l\\) counts the layers, and \\(\\eta\\) is the learning rate. In step 2 the error \\(\\delta\\) of one layer turns into the error of the layer before it. \\(g\\) stands for all gradients of the network in one long list. \\(\\lVert g\\rVert\\) is its length: square every number, add, take the root. \\(c\\) is the limit you choose. 10¹² means a 1 with 12 zeros.',
        facts: () => { const t = o => f(run(with_(BOOM, o), BSTEPS).loss.train, 3); return [['You choose', 'the <b>initialization</b>, and the limit <b>c</b> under “Clip gradients at length”'],
          ['How to pick c', `Look at the usual length in the Inspector (click the gradient bars) and set c a little above it. Training loss here after ${int(BSTEPS)} steps: ${[1, 5, 20].map(cl => `${N(t({ cl }))} for c = ${cl}`).join(', ')}.`],
          ['Bad sign', 'the loss jumps to huge numbers or shows <span class="lit">NaN</span> within a few steps', 'b'],
          ['Also helps', `<b>Layer normalization</b> rescales the sums of every layer, so they cannot grow. Loss here: ${N(t({ nm: 'layer' }))}.`, 'g']]; },
        set: set(with_(BOOM, { sn: 'explode', sv: 'large' })), run: 'Slow',
        watch: 'The scenario “Exploding gradients” is open. For the numbers of the lesson, press Reset, then Step, one step at a time. Then click “Fix: clip gradients” or “Fix: He weights” in the bar above and press Play.',
        ask: ['Is it enough to lower the learning rate?', () => { const s = lr => run(with_(BOOM, { lr }), BSTEPS), a = s(0.01), b = s(0.001); return `Smaller steps can keep the network alive, but the cause stays. With η = 0.01 it ${a.T.diverged ? `still breaks, after ${a.T.iter} steps` : `ends at a loss of ${N(f(a.loss.train, 3))}`}. With η = 0.001 it ${b.T.diverged ? `breaks as well, after ${b.T.iter} steps` : `survives, and the loss after ${int(BSTEPS)} steps is ${N(f(b.loss.train, 3))}`}. With He weights and the larger η = 0.03 the loss is ${N(f(run(with_(BOOM, { init: 'he' }), BSTEPS).loss.train, 3))}.`; }] },

      { id: 'overfit', scn: ['over'], short: 'Overfitting', title: 'Overfitting, and how to stop it', color: 'green',
        def: '<b>Overfitting</b> means that a network learns the training points by heart, noise included, and gets worse on new points.',
        idea: 'What counts is the loss on points the network has never seen. Three remedies: stop earlier, keep the weights small (<b>L2</b>), or switch off neurons at random (<b>dropout</b>).',
        sym: '\\(J\\) is the mean loss, \\(\\lambda\\) (lambda) the price of large weights, and \\(\\sum w^2\\) the sum of all squared weights, without the biases. \\(a_j\\) is the result of neuron \\(j\\), \\(\\tilde a_j\\) what it passes on for this point during training, and \\(p\\) the dropout rate.',
        facts: () => { const t = l2 => f(run(with_(OVER, l2 ? { l2 } : {}), OSTEPS).loss.test); return [['You choose', '<b>λ</b> and the <b>dropout rate p</b>; also fewer neurons or fewer steps'],
          ['How to pick λ', `Try values 3 to 10 times apart and compare the loss on the held-out points. Here it is ${N(t(0))} without a penalty, ${N(t(0.003))} for λ = 0.003, ${N(t(0.01))} for 0.01, and ${N(t(0.1))} for 0.1, which is so strong that it shrinks all weights to almost 0.`],
          ['Good sign', 'training and test loss stay close together', 'g'], ['Bad sign', 'the dashed test curve turns up while the solid one falls', 'b'], ['More data', 'helps too: noise is harder to learn by heart']]; },
        set: set(OVER), run: '5×',
        watch: `The dashed test loss turns up while the training loss falls. After about ${int(OSTEPS)} steps press Pause. Then set L2 penalty λ to 0.01, press Reset and Play again.`,
        ask: ['If you pick λ by the test loss, is that loss still a fair score?', () => 'Not quite. You chose the value that happened to suit these points, so the score is a little too good. In real work you use three sets: one to train, one to choose settings (the validation set), and a test set that you open once, at the end. The lab has only two, to keep it simple.'] },

      { id: 'choose', short: 'Choose a network', title: 'How large should the network be?', color: 'gold',
        def: '<b>Choosing a network</b> means finding the smallest one that does well on held-out points. Too small, and it cannot bend enough. Too large, and it is slower and overfits more easily.',
        idea: `Five networks on four shapes, each trained for ${int(STEPS)} steps with tanh and Adam (η = 0.03). The number is the <b>test accuracy</b>: the share of held-out points that get the right class. Click a picture to open it in the lab.`,
        table: {
          rows: SHAPES, cols: SIZES, metric: 'test accuracy', show: s => pct(s), hi: s => s >= 0.95,
          score: (d, h) => size(d, h).score.test, draw: (d, h) => map(size(d, h), { dots: true, r: 1.5 }), set: (d, h) => set(cell(d, h)),
          watch: (d, h) => `${sname(h)}, on “${SHAPES.find(s => s[0] === d)[1]}”. Press Play. After about ${int(STEPS)} steps you see the picture of the table. “New random weights” shows how much luck is in it.`,
          note: 'A look, not a choice: one sample (seed 9) and one set of starting weights (seed 3). Other seeds give other numbers, above all for the small networks. XOR (exclusive or) puts each class in two opposite corners. A green frame marks 95% or more.'
        },
        tex: '\\text{parameters}=\\sum_{l=1}^{L} n_l\\,(n_{l-1}+1)',
        sym: '\\(n_l\\) is the number of neurons in layer \\(l\\), \\(n_0\\) the number of inputs and \\(L\\) the number of layers with weights. The +1 is the bias. The <b>parameters</b> are all weights and biases.',
        tree: { q: 'Is the training loss low?', ways: [
          ['No', 'What do the charts show?', [['Gradient of W¹ tiny', 'ReLU with He', 'orange'], ['The loss explodes', 'He, or clip', 'rose'], ['The loss jumps about', 'Smaller η', 'purple'], ['Neither, loss is flat', 'More neurons', 'blue']]],
          ['Yes', 'And the test loss?', [['Much higher', 'L2 or dropout', 'green'], ['Turned up again', 'Stop earlier', 'rose'], ['Low too', 'Done', 'teal']]]] },
        own: '<b>On your own data:</b> press “Your data…” to load a table with two classes. Start with one hidden layer of 4 to 8 neurons and Adam with η = 0.01 or 0.03. Train a network without a hidden layer as well. If the large one is not clearly better on the held-out points, keep the small one. For a fair final score, keep some rows out of the lab and test on them once.',
        set: set({ d: 'spiral', h: '8-8', seed: 9, ws: 3 }), run: '5×',
        watch: `Two layers of 8 neurons on the spirals. The first hidden layer makes straight cuts, the second already has curves. After about ${int(STEPS)} steps, press “− layer” and train again.`,
        ask: ['Is a larger network always better?', () => { const s = h => pct(size('blobs', h).score.test), a = run(OVER, OSTEPS), b = run(with_(OVER, { h: '2' }), OSTEPS); return `No. On the two blobs a single straight line is enough: ${s('none')} without a hidden layer, ${s('8-8')} with two. On the overlapping points of lesson 8, one hidden layer of 2 neurons ends with a test loss of ${N(f(b.loss.test))}, and the large network with ${N(f(a.loss.test))}.`; }] }
    ],
    words: [['activation', 'the number a neuron passes on, after its curve; also short for the curve itself'], ['accuracy', 'the share of points that get the right class'], ['Adam', 'adaptive moment estimation, an optimizer that gives every weight its own step size'], ['backward', 'from the output to the input: the direction of the error signals'], ['batch (minibatch)', 'the few training points used for one step'], ['bias', 'a number added to the weighted sum; it shifts the cut of a neuron'], ['classify', 'answer with a class, A or B'], ['clipping', 'shortening a gradient that is longer than a chosen limit; its direction stays'], ['convergence', 'the loss has stopped falling, so training can end'], ['dead neuron', 'a ReLU neuron that puts out 0 everywhere and no longer learns'], ['decision boundary', 'the line where p(B) is ½ and the answer changes'], ['depth and width', 'the number of layers, and the number of neurons in a layer'], ['epoch', 'one pass over all training points'], ['exploding gradient', 'an error signal that grows from layer to layer on its way back'], ['features', 'the numbers that go into the network; x₁² or sin x₁ are features made from x₁'], ['full batch', 'every step uses all training points'], ['gradient', 'how fast the loss changes when a weight grows'], ['held out', 'kept away from training, to test with'], ['hidden layer', 'a layer between input and output'], ['h¹₂', 'hidden layer 1, neuron 2'], ['initialization', 'the rule for the random starting weights'], ['layer normalization', 'shifting and scaling the sums of a layer to mean 0 and variance 1, for every point'], ['leaky ReLU', 'like ReLU, but negative sums keep a slope of 0.01'], ['NaN', 'not a number: what the computer shows when a result is too large to write or has no meaning'], ['New random weights', 'a button that starts again from other starting weights, on the same points'], ['New sample', 'a button that draws other points from the same shape'], ['noise', 'random shifts added to the made-up points'], ['optimizer', 'the rule that turns gradients into steps'], ['output sum', 'the sum z of the last neuron: the bias plus one part (weight × activation) per neuron before it'], ['parameters', 'all weights and biases together'], ['pinned', 'chosen by a click, and kept until the next one'], ['principal components', 'new axes that squeeze many columns into two; for your own tables'], ['R²', 'coefficient of determination: 1 is a perfect fit, 0 is no better than the mean'], ['regress', 'answer with a number'], ['RMSProp', 'root mean square propagation, an optimizer that divides each step by the recent size of the gradient'], ['saturated', 'on the flat end of tanh or sigmoid, where the slope is almost 0'], ['schedule', 'a plan that changes the learning rate during training'], ['seed', 'the number that fixes the random draws, so that a run can be repeated'], ['share of all |parts|', 'how much of the output sum one part makes up, signs ignored'], ['sin x₁', 'in this lab: sin(πx₁)'], ['Step through', 'a button that walks one point forward and the error back, one layer at a time'], ['target', 'the true answer y'], ['Xavier (Glorot), He (Kaiming)', 'two rules for the size of the starting weights, named after their authors'], ['◆', 'the place that the panel explains; drag it on the plane']]
  };

  // the five activation functions, for one positive and one negative sum
  const z0 = () => P().z[1][J], ACT = [['relu', 'ReLU', '(rectified linear unit) keeps positive sums and turns negative ones into 0'], ['leaky', 'Leaky ReLU', 'lets 1% of a negative sum through, so the neuron can still learn'], ['tanh', 'tanh', 'squeezes every sum into −1 to 1'], ['sigmoid', 'Sigmoid', 'squeezes every sum into 0 to 1; the output neuron uses it for the probability'], ['linear', 'Linear', 'changes nothing, so the layer adds no curve']];
  T.lessons.forEach(l => { if (STEP[l.id]) l.steps = STEP[l.id]; });
  const L = id => T.lessons.find(l => l.id === id);
  L('neuron').how = ACT.map(([k, name, text]) => () => { const z = rd(z0(), 2); return `<b>${name}</b> ${text}. ${N(f(z))} becomes ${N(f(A.ACTS[k].f(z)))}, and ${N(f(-z))} becomes ${N(f(A.ACTS[k].f(-z)))}.`; });   // from the printed sum
  L('neuron').sym = '\\(x_1, x_2\\) are the inputs, \\(w_1, w_2\\) the <b>weights</b>, \\(b\\) the <b>bias</b>, \\(z\\) the sum and \\(a\\) the <b>activation</b>. In the lab this neuron is called h¹₁: hidden layer 1, neuron 1. Its small picture shows \\(a\\) at every place. The cut is where \\(z = 0\\). Without a bias, every cut would have to pass through the middle.';
  L('choose').work = COUNT;

  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  const W_ = (o, k, w) => () => run(o, k, w);
  T.warm = [start, one, end, W_(FIRST, 0), W_(FIRST, FSTEPS), W_({ h: 'none' }, STEPS), W_({ seed: 9, ws: 3, act: 'linear' }, STEPS), W_({ seed: 9, ws: 3 }, STEPS), W_(with_(BASE, { lr: 0.001 }), STEPS), W_(with_(BASE, { lr: 0.3 }), STEPS), W_(with_(BASE, { lr: 3 }), STEPS), W_(with_(BASE, { opt: 'adam', lr: 3 }), STEPS),
    W_(DEEP, 0), W_(DEEP, 1), W_(DEEPOK, 1), W_(DEEP, STEPS), W_(DEEPOK, STEPS), W_(with_(DEEP, { act: 'tanh', init: 'zeros' }), 1), W_(with_(DEEP, { opt: 'adam', lr: 0.03 }), 250), W_(with_(DEEP, { opt: 'adam', lr: 0.03 }), STEPS), W_(with_(DEEP, { opt: 'adam', lr: 0.03, init: 'small' }), STEPS),
    W_(BOOM, 0), W_(BOOM, 1), W_(BOOM, 6), W_(with_(BOOM, { lr: 0.01 }), BSTEPS), W_(with_(BOOM, { lr: 0.001 }), BSTEPS), W_(with_(BOOM, { init: 'he' }), BSTEPS), W_(with_(BOOM, { nm: 'layer' }), BSTEPS), W_(with_(BOOM, { cl: 1 }), BSTEPS), W_(with_(BOOM, { cl: 5 }), BSTEPS), W_(with_(BOOM, { cl: 20 }), BSTEPS),
    W_(OVER, OSTEPS), W_(with_(OVER, { drop: 0.3 }), OSTEPS), W_(with_(OVER, { h: '2' }), OSTEPS)]
    .concat([0.003, 0.01, 0.1].map(l2 => W_(with_(OVER, { l2 }), OSTEPS)), SHAPES.flatMap(([d]) => SIZES.map(([h]) => () => size(d, h))), Object.keys(STEP).map(k => () => STEP[k]()));
  T._check = { run, P, STEP, COUNT, size, set, BASE, DEEP, DEEPOK, OVER, BOOM, nudged };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).neural = T;
})();
