/* The tutorial of the Evaluation and overfitting lab: the content only (tutorial.js lays it out). Every number and picture is
   computed here with evaluate-algo.js on the data, seeds and settings the "Show it in the lab" buttons open: the made-up parts
   of Part A (cases 5), data set 8 with fold shuffle 1 in Part B, and the point sets 1 and 2 in Part C. */
(function () {
  'use strict';
  const A = window.PGA.evaluate, C9 = A.C9, K = PG.tut, { f, par, rd, same, N, W } = K, once = K.memo();
  const SA = 5, T0 = 0.5, CFN = 10, CFP = 1, PI = 0.1, RARE = 0.02;      // Part A: the lab's defaults, and the rare fault of lesson 3
  const NB = 24, SG = 0.3, SD = 8, KF = 5, FS = 1, D3 = 3, D10 = 10;     // Part B: the lab's defaults
  const XJ = 12, SETS = 60;                                              // Part B, bias and variance: the place x = 0.25; the buttons open the lab with 60 sets
  const PAT = 150, RATE = 0.4, WD = 0.1;                                 // Part C: patience, dropout rate, weight decay
  const KIND = { plain: ['plain', 'blue', {}], drop: ['dropout', 'orange', { rate: RATE }], wd: ['weight decay', 'teal', { wd: WD }], es: ['early stop', 'purple', { early: true, patience: PAT }] };
  const int = v => Math.round(v).toLocaleString('en-US'), pct = (v, d) => (100 * v).toFixed(d == null ? 1 : d) + '%', sum = L => L.reduce((s, v) => s + v, 0);
  const range = n => Array.from({ length: n }, (_, i) => i);

  /* ---------- the runs ---------- */
  const parts = () => once('parts', () => { const d = A.makeA(SA); return { d, A: A.curve(d.y, d.sA), B: A.curve(d.y, d.sB) }; });
  const at = (m, t, pi) => { const c = parts()[m], r = A.rates(c, t); return Object.assign({ c, r }, { o: A.outcome(r.tpr, r.fpr, pi, CFN, CFP) }); };
  // the part we follow: defective, missed by model A at t = 0.5, caught by model B, and its sum works with the printed digits
  const part = () => once('part', () => {
    const { d } = parts(), [b, w] = d.wA, z = i => rd(b, 3) + rd(w, 3) * rd(d.X[i][0], 3);
    const i = K.pickBest(A.N_POS, q => d.sA[q] < T0 && d.sB[q] > 0.55 && same(z(q), b + w * d.X[q][0], 3) && same(A.sig(rd(z(q), 3)), d.sA[q], 3), q => Math.abs(d.sB[q] - 0.6));
    return { i, x: d.X[i][0], b, w, z: b + w * d.X[i][0], sA: d.sA[i], sB: d.sB[i] };
  });
  const draws = () => once('draws', () => range(20).map(s => { const d = A.makeA(s + 1); return [A.auc(A.curve(d.y, d.sA)), A.auc(A.curve(d.y, d.sB))]; }));
  const DB = () => once('DB', () => A.dataB(NB, SG, SD)), folds = () => once('folds', () => A.foldsB(NB, KF, FS));
  const fits = () => once('fits', () => folds().map(q => A.foldFit(DB(), q)));          // [fold][degree] = { c, score }
  const cv = () => once('cv', () => { const rows = A.cvSummary(fits().map(r => r.map(q => q.score))); return Object.assign({ rows }, A.oneSE(rows)); });
  const truth = () => once('truth', () => A.truthErrors(DB())), gridT = C9.grid(100);     // as in the lab: each degree fitted to all points
  const trainOn = (fold, deg) => { const D = DB(), c = fits()[fold][deg].c, I = range(NB).filter(i => !folds()[fold].includes(i)); return C9.mse(c, I.map(i => D.x[i]), I.map(i => D.y[i])); };
  const miss = (fold, deg) => folds()[fold].map(i => { const p = C9.polyEval(fits()[fold][deg].c, DB().x[i]); return { i, x: DB().x[i], y: DB().y[i], p, e: DB().y[i] - p, s: (DB().y[i] - p) ** 2 }; });
  // what one split promises and what it delivers: the winner of one fold, and of the mean of five, on 200 data sets
  const luck = () => once('luck', () => {
    const s = [0, 0, 0, 0], n = 200;
    for (let q = 1; q <= n; q++) {
      const D = A.dataB(NB, SG, q), F = A.foldsB(NB, KF, FS), L = F.map(g => A.foldFit(D, g)), one = L[0].reduce((a, b) => (b.score < a.score ? b : a)), R = A.oneSE(A.cvSummary(L.map(r => r.map(v => v.score))));
      s[0] += one.score; s[1] += C9.testError(one.c, SG, gridT); s[2] += C9.mean(L.map(r => r[R.best].score)); s[3] += C9.testError(C9.polyFit(D.x, D.y, R.best), SG, gridT);
    }
    return s.map(v => v / n);
  });
  const twins = () => once('twins', () => { const D = DB(), two = v => Float64Array.from([...v, ...v]); return A.cvAll({ n: 2 * NB, sigma: SG, x: two(D.x), y: two(D.y) }, A.foldsB(2 * NB, KF, FS)); });
  const BV = n => { const S = once('BV', () => A.bvInit(NB, SG, 7)); while (S.K < (n || SETS)) A.bvAdd(S); return S; };
  const bvS = d => once('bvs' + d, () => A.bvStats(BV(), d)), bvX = d => once('bvx' + d, () => A.bvAt(BV(), d));
  const pts = sc => once('pts' + sc, () => A.netData(sc, 60, 0.3));
  const net = (sc, k, it) => { const R = once('net' + sc + k, () => A.netRun(pts(sc), KIND[k][2])); it = it || A.MAXIT; if (!R.done && R.it < it) R.step(it - R.it); return R; };
  const test = (sc, k) => once('test' + sc + k, () => A.netTest(net(sc, k).net, pts(sc)));

  /* ---------- drawing ---------- */
  const label = (ctx, C, s, x, y, o) => PG.text(ctx, s, x, y, Object.assign({ C, size: 11 }, o));
  const hatch = (ctx, x, y, w, h, color) => { ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip(); ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.beginPath(); for (let q = x - h; q < x + w; q += 7) { ctx.moveTo(q, y + h); ctx.lineTo(q + h, y); } ctx.stroke(); ctx.restore(); };
  const box = (ctx, x, y, w, h, color, a, bad, on, C) => { ctx.fillStyle = PG.rgba(color, a); ctx.fillRect(x, y, w, h); if (bad) hatch(ctx, x, y, w, h, PG.rgba(color, 0.55)); ctx.strokeStyle = on ? C.ink : color; ctx.lineWidth = on ? 2.6 : 1.3; ctx.strokeRect(x, y, w, h); };
  // the four outcomes as a table; a hatched cell is a mistake, as in the lab
  const matrix = (v, on) => (ctx, w, h, C) => {
    const side = w > 235, l = side ? 62 : 8, t = 26, cw = (w - l - 8) / 2, ch = (h - t - 8) / 2;   // no room for the row names: the cells say it
    ['alarm', 'pass'].forEach((s, i) => label(ctx, C, s, l + (i + 0.5) * cw, 13, { align: 'center', color: C.ink2 }));
    if (side) [['defective', C.orange], ['good', C.teal]].forEach(([s, c], j) => label(ctx, C, s, l - 5, t + (j + 0.5) * ch, { align: 'right', bold: true, color: c }));
    [['caught', C.orange, 0], ['missed', C.orange, 1], ['false alarm', C.teal, 1], ['cleared', C.teal, 0]].forEach(([s, c, bad], q) => {
      const x = l + (q % 2) * cw + 2, y = t + (q > 1 ? ch : 0) + 2; box(ctx, x, y, cw - 4, ch - 4, c, bad ? 0.1 : 0.3, bad, q === on, C);
      label(ctx, C, int(v[q]), x + cw / 2 - 2, y + ch / 2 - 10, { align: 'center', bold: true, size: 19, halo: true }); label(ctx, C, s, x + cw / 2 - 2, y + ch / 2 + 11, { align: 'center', halo: true, size: 11.5 });
    });
  };
  // two groups as long bars, the alarms solid and the rest pale: items = [{ name, n, of, color, a, b }]
  const shares = items => (ctx, w, h, C) => items.forEach((q, i) => {
    const y = h * (i ? 0.62 : 0.16), x = 10, W_ = w - 20, a = W_ * q.n / q.of, bh = h * 0.13, col = C[q.color];
    label(ctx, C, q.name, x, y - 11, { bold: true, size: 12, color: col }); box(ctx, x, y, a, bh, col, q.bad ? 0.75 : 0.35, !q.bad, false, C); box(ctx, x + a, y, W_ - a, bh, col, 0.1, q.bad, false, C);
    label(ctx, C, q.a, x, y + bh + 12, { bold: true }); label(ctx, C, q.b, x, y + bh + 27, { color: C.ink2 });
  });
  // the two histograms of the lab: share of each class in 25 score bins, with the threshold
  const hist = m => (ctx, w, h, C) => {
    const { d } = parts(), s = m === 'A' ? d.sA : d.sB, H = [0, 1].map(c => { const v = new Array(25).fill(0); s.forEach((q, i) => { if (d.y[i] === c) v[Math.min(24, Math.floor(25 * q))] += 1 / 200; }); return v; });
    const top = Math.max(...H.flat()) * 1.3, v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: 0, y1: top }, { x: 'score', xt: [[0, '0'], [T0, 't = 0.5'], [1, '1']] }), y0 = v.Y(0);
    ctx.fillStyle = PG.rgba(C.slate, 0.12); ctx.fillRect(v.X(T0), 26, v.X(1) - v.X(T0), y0 - 26);
    [[H[0], C.teal, [5, 3]], [H[1], C.orange, []]].forEach(([q, col, dash]) => {
      ctx.fillStyle = PG.rgba(col, 0.28); const P = [[0, 0]]; q.forEach((u, i) => { ctx.fillRect(v.X(i / 25), v.Y(u), v.X(0.04) - v.X(0), y0 - v.Y(u)); P.push([i / 25, u], [(i + 1) / 25, u]); }); P.push([1, 0]); K.line(ctx, v, P, col, 1.8, dash);
    });
    K.seg(ctx, v, [T0, 0], [T0, top * 0.93], C.ink, 2.4);
    label(ctx, C, '◂ pass', v.X(T0) - 6, 15, { align: 'right', color: C.ink2 }); label(ctx, C, 'alarm ▸', v.X(T0) + 6, 15, { color: C.ink2 });
    label(ctx, C, 'good', v.X(0.06), v.Y(top * 0.86), { bold: true, color: C.teal }); label(ctx, C, 'defective', v.X(0.99), v.Y(top * 0.86), { bold: true, color: C.orange, align: 'right' });
    const p = part(), px = v.X(m === 'A' ? p.sA : p.sB); PG.marker(ctx, px, y0 - 9, 5, 1, C.orange, C.ink, 2.4);
  };
  // Part B: the plane of the points. o = { fold, deg, train, held, err, on, c (own coefficients), truth }
  const plane = o => (ctx, w, h, C) => {
    const D = DB(), v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: -2.1, y1: 2.1 }, { x: 'x', y: 'y' }), H = o.fold == null ? [] : folds()[o.fold], c = o.c || (o.deg == null ? null : fits()[o.fold][o.deg].c);
    ctx.save(); ctx.beginPath(); ctx.rect(v.X(0), v.Y(2.1), v.X(1) - v.X(0), v.Y(-2.1) - v.Y(2.1)); ctx.clip();   // a high degree leaves the plot at the edges
    if (o.truth) K.curve(ctx, v, C9.truth, C.slate, 1.7, [5, 4]);
    if (o.err) H.forEach(i => K.seg(ctx, v, [D.x[i], D.y[i]], [D.x[i], C9.polyEval(c, D.x[i])], C.rose, i === o.on ? 4 : 2.2));
    if (c) K.curve(ctx, v, x => C9.polyEval(c, x), C.blue, 2.6);
    ctx.restore();
    range(NB).forEach(i => { const held = H.includes(i); if (held ? o.held === false : o.train === false) return; PG.marker(ctx, v.X(D.x[i]), v.Y(D.y[i]), held ? 5 : 3.6, held ? 1 : 0, held ? C.gold : C.teal, C.surface, 1); });
    if (o.on != null) K.ring(ctx, v, [D.x[o.on], D.y[o.on]], C, 9);
    if (o.key) { let x = v.X(0) + 8; o.key.forEach(([s, col, cls]) => { PG.marker(ctx, x, h - 34, 4.5, cls, C[col], C.surface, 1); label(ctx, C, s, x + 8, h - 34, { halo: true }); ctx.font = `600 11px ${C.font}`; x += 24 + ctx.measureText(s).width; }); }
  };
  // the error against the degree. series = [[values, color, dash, name, where the name goes]], o = { se, line, best, pick, top }
  const byDegree = (series, o) => (ctx, w, h, C) => {
    const top = o.top || 0.8, v = K.axes(ctx, w, h, C, { x0: -0.5, x1: 10.5, y0: 0, y1: top }, { x: 'polynomial degree', y: 'error', xt: [0, 3, 5, 10].map(q => [q, String(q)]), yt: [0, top / 2, top].map(q => [q, f(q, 1)]) });
    ctx.save(); ctx.beginPath(); ctx.rect(v.X(-0.5), v.Y(top) - 1, v.X(10.5) - v.X(-0.5), v.Y(0) - v.Y(top) + 2); ctx.clip();
    if (o.line) K.seg(ctx, v, [-0.5, o.line], [10.5, o.line], C.gold, 1.8, [6, 3]);
    series(C).forEach(([q, col, dash]) => { K.line(ctx, v, q.map((y, d) => [d, y]), col, 2.3, dash); if (!dash) q.forEach((y, d) => { if (o.se) K.seg(ctx, v, [d, y - o.se[d]], [d, y + o.se[d]], col, 1.4); PG.marker(ctx, v.X(d), v.Y(y), 3.2, 0, col); }); });
    ctx.restore();
    const q0 = series(C)[0][0];
    if (o.best != null) { ctx.beginPath(); ctx.arc(v.X(o.best), v.Y(q0[o.best]), 8.5, 0, 7); ctx.strokeStyle = C.green; ctx.lineWidth = 2.6; ctx.stroke(); }
    if (o.pick != null) { ctx.strokeStyle = C.gold; ctx.lineWidth = 2.6; ctx.strokeRect(v.X(o.pick) - 9, v.Y(q0[o.pick]) - 9, 18, 18); }
    series(C).forEach(([, col, , name, p]) => { if (name) label(ctx, C, name, v.X(p[0]), v.Y(p[1]), { color: col, bold: true, halo: true }); });
    (o.notes || []).forEach(([s, x, y, k]) => label(ctx, C, s, v.X(x), v.Y(y), { bold: true, halo: true, color: C[k] }));
  };
  // the 60 fits of one degree, their average, and the gap to the truth at one x
  const many = (deg, o) => (ctx, w, h, C) => {
    const S = BV(), z = bvX(deg), q = z[XJ], v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: -2.1, y1: 2.1 }, { x: 'x', y: 'y' });
    ctx.save(); ctx.beginPath(); ctx.rect(v.X(0), v.Y(2.1), v.X(1) - v.X(0), v.Y(-2.1) - v.Y(2.1)); ctx.clip();
    S.fits[deg].slice(0, SETS).forEach(c => K.curve(ctx, v, x => C9.polyEval(c, x), PG.rgba(C.blue, 0.22), 1));
    K.curve(ctx, v, C9.truth, C.ink, 1.9, [6, 4]);
    if (o.avg) K.line(ctx, v, z.map(p => [p.x, p.avg]), C.gold, 3);
    if (o.gap) { K.seg(ctx, v, [q.x, q.avg], [q.x, q.truth], C.rose, 4.5); }
    ctx.restore();
    if (o.gap) { PG.marker(ctx, v.X(q.x), v.Y(q.avg), 4.8, 0, C.gold, C.ink, 1.4); PG.marker(ctx, v.X(q.x), v.Y(q.truth), 4.6, 1, C.surface, C.ink, 1.7); label(ctx, C, 'gap', v.X(q.x) + 9, v.Y((q.avg + q.truth) / 2), { bold: true, size: 12, halo: true, color: C.rose }); }
    (o.notes || []).forEach(([s, x, y, k]) => label(ctx, C, s, v.X(x), v.Y(y), { bold: true, halo: true, color: C[k] }));
  };
  // Part C: what a network says everywhere, with the training points
  const NX = 48, NY = 37;
  const regions = (sc, k) => (ctx, w, h, C) => {
    const R = net(sc, k), P = once('surf' + sc + k, () => A.surface(R.net, NX, NY)), b = A.BOX, v = PG.view(b, w, h), c0 = PG.rgb(C.orange), c1 = PG.rgb(C.teal), bg = PG.rgb(C.surface), D = pts(sc).train;
    const g = (x, y) => { const u = Math.max(0, Math.min(NX - 1.001, (x - b.x0) / (b.x1 - b.x0) * NX - 0.5)), t = Math.max(0, Math.min(NY - 1.001, (b.y1 - y) / (b.y1 - b.y0) * NY - 0.5)), i = u | 0, j = t | 0, a = u - i, e = t - j; return (P[j * NX + i] * (1 - a) + P[j * NX + i + 1] * a) * (1 - e) + (P[(j + 1) * NX + i] * (1 - a) + P[(j + 1) * NX + i + 1] * a) * e; };
    PG.field(ctx, v, (x, y) => { const p = g(x, y), q = p >= 0.5 ? c1 : c0, a = 0.06 + 0.32 * Math.abs(2 * p - 1); return bg.map((z, i) => z + (q[i] - z) * a); });
    ctx.strokeStyle = C.ink; ctx.lineWidth = 2; PG.contour(ctx, v, g, 0.5, { step: 5 });
    const r = Math.max(2.2, w / 62); range(D.n).forEach(i => PG.marker(ctx, v.X(D.X[2 * i]), v.Y(D.X[2 * i + 1]), r, D.y[i], D.y[i] ? C.teal : C.orange, C.surface, 1));
  };
  // training (dashed) and validation loss (solid) against the step
  const losses = (R, o) => (ctx, w, h, C) => {
    const v = K.axes(ctx, w, h, C, { x0: 0, x1: o.x1, y0: 0, y1: o.top }, { x: 'step', y: 'loss', xt: o.xt, yt: [0, o.top / 2, o.top].map(q => [q, f(q, 1)]) }), I = range(R.its.length).filter(i => R.its[i] <= o.x1);
    if (o.wait) { ctx.fillStyle = PG.rgba(C.gold, 0.2); ctx.fillRect(v.X(R.bestIt), v.Y(o.top), v.X(R.bestIt + PAT) - v.X(R.bestIt), v.Y(0) - v.Y(o.top)); label(ctx, C, `${PAT} steps`, v.X(R.bestIt + PAT / 2), v.Y(o.top) + 10, { align: 'center', bold: true }); label(ctx, C, 'without a better one', v.X(R.bestIt + PAT / 2), v.Y(o.top) + 25, { align: 'center' }); }
    if (o.tr) K.line(ctx, v, I.map(i => [R.its[i], Math.min(o.top, R.tr[i])]), C.blue, 1.9, [3, 4]);
    if (o.va) K.line(ctx, v, I.map(i => [R.its[i], Math.min(o.top, R.va[i])]), C.purple, 2.5);
    if (o.best) { PG.marker(ctx, v.X(R.bestIt), v.Y(R.best), 5.5, 1, C.surface, C.ink, 2.4); label(ctx, C, `step ${R.bestIt}`, v.X(R.bestIt) + 10, v.Y(R.best) + 13, { bold: true, halo: true }); }
    (o.notes || []).forEach(([s, x, y, k]) => label(ctx, C, s, v.X(x), v.Y(y), { bold: true, halo: true, color: C[k] }));
  };

  /* ---------- the lessons, step by step ---------- */
  const STEPS = {
    start() {
      const M = miss(0, D10), q = M.reduce((a, b) => (b.s > a.s ? b : a)), L10 = fits()[0][D10].score, L3 = fits()[0][D3].score, t10 = trainOn(0, D10), t3 = trainOn(0, D3), m = M.length;
      return { ok: same(rd(q.y, 3) - rd(q.p, 3), q.e, 3) && same(rd(q.e, 3) ** 2, q.s, 2) && same(sum(M.map(u => rd(u.s, 2))) / m, L10, 2) && t10 < t3 && L10 > L3, q, list: [
        { t: 'Set aside', d: `Lock ${m} of the ${NB} points away. The model must not see them.`, alt: '24 points, five of them held out', draw: plane({ fold: 0, on: q.i, key: [['for fitting', 'teal', 0], ['held out', 'gold', 1]] }), rule: `${NB} points = ${NB - m} to fit + ${m} held out`,
          n: [`Follow the ringed point: ${N(`x = ${f(q.x, 3)}`)}, ${N(`y = ${f(q.y, 3)}`)}.`, 'The points are made up: a sine wave plus random noise.'] },
        { t: 'Fit', d: `Bend a curve as close as possible to the ${NB - m} others.`, alt: 'A degree 10 curve fitted to the 19 points', draw: plane({ fold: 0, deg: D10, held: false }), tex: `\\min_w\\sum_{i\\,\\in\\,\\text{fit}}(y_i-\\hat y_i)^2`,
          n: [`The curve is a <b>polynomial</b> of degree ${D10}: it has ${D10 + 1} numbers \\(w\\) to choose.`, `Its mean squared error on these ${NB - m} points, the <b>training error</b>, is only ${N(f(t10))}.`] },
        { t: 'Check', d: `Now predict the ${m} held-out points and measure the misses.`, alt: 'The held-out points and their distance to the curve', draw: plane({ fold: 0, deg: D10, train: false, err: true, on: q.i }), tex: `L=\\frac1m\\sum_{i\\,\\in\\,\\text{held out}}(y_i-\\hat y_i)^2`,
          n: [`Our point: ${W(`${f(q.y, 3)} − ${par(q.p, 3)} = ${f(q.e, 3)}`)}. Squared: ${N(f(q.s))}.`, `All ${m}: ${W(`(${M.map(u => f(u.s)).join(' + ')}) / ${m} = ${f(L10)}`)}`] },
        { t: 'Compare', d: 'Do the same with a stiffer curve, degree 3.', alt: 'Bars: training and held-out error of degree 3 and degree 10', rule: 'judge by the held-out error',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h - 22, C, [['3, fitted', t3, C.teal], ['3, held out', L3, C.gold], ['10, fitted', t10, C.teal], ['10, held out', L10, C.gold]].map(([name, v, color], i) => ({ name, v, color, on: i % 2 === 1 })), { name: 80, num: 36 }) || label(ctx, C, 'error of degree 3 and degree 10', w / 2, h - 14, { align: 'center', color: C.ink2 }),
          n: [`Degree ${D10} fits its own points better: ${N(f(t10))} against ${N(f(t3))}.`, `On the held-out points it is worse: ${N(f(L10))} against ${N(f(L3))}. It <b>overfits</b>.`] }] };
    },
    threshold() {
      const p = part(), { r, c } = at('A', T0, PI), P = parts(), z = rd(p.b, 3) + rd(p.w, 3) * rd(p.x, 3);
      return { ok: p.i >= 0 && same(z, p.z, 3) && same(1 / (1 + Math.exp(-rd(p.z, 3))), p.sA, 3) && r.tp + r.fn === 200 && r.fp + r.tn === 200, p, r,
        loop: { from: 2, to: 4, ask: 'Do you want to catch more?', back: 'Yes: lower t and count again', on: '' }, list: [
          { t: 'Score', d: 'The model turns the measurement of a part into a score from 0 to 1.', alt: 'The score rises with the measurement', tex: 's=\\frac{1}{1+e^{-(b+w\\,x)}}',
            draw: (ctx, w, h, C) => { const X = P.d.X.map(q => q[0]), v = K.axes(ctx, w, h, C, { x0: Math.min(...X) - 0.1, x1: Math.max(...X) + 0.1, y0: 0, y1: 1 }, { x: 'measurement x', y: 'score s', yt: [[0, '0'], [0.5, '0.5'], [1, '1']] }); K.curve(ctx, v, q => A.sig(p.b + p.w * q), C.blue, 2.4); [0, 1].forEach(k => X.forEach((q, i) => { if (P.d.y[i] === k && i % 4 === 0) PG.marker(ctx, v.X(q), v.Y(k ? 0.95 : 0.05) + ((i * 7) % 11 - 5), 2.4, k, PG.rgba(k ? C.orange : C.teal, 0.6)); })); label(ctx, C, 'really defective', v.X(v.b.x0) + 7, v.Y(0.84), { bold: true, color: C.orange }); label(ctx, C, 'really good', v.X(v.b.x1), v.Y(0.17), { bold: true, color: C.teal, align: 'right' }); K.seg(ctx, v, [p.x, 0], [p.x, p.sA], C.ink2, 1.3, [3, 3]); PG.marker(ctx, v.X(p.x), v.Y(p.sA), 5.4, 1, C.orange, C.ink, 2.4); },
            n: [`Follow one defective part with ${N(`x = ${f(p.x, 3)}`)}:`, W(`${f(p.b, 3)} + ${f(p.w, 3)} · ${f(p.x, 3)} = ${f(p.z, 3)}`), `Its score is ${N(`s = ${f(p.sA, 3)}`)}.`] },
          { t: 'Compare', d: 'At or above the threshold t: alarm. Below: the part passes.', alt: 'The scores of good and defective parts as two histograms, cut by the threshold', tex: 's\\ge t\\ \\Rightarrow\\ \\text{alarm}', draw: hist('A'),
            n: [`${N(`${f(p.sA, 3)} < ${f(T0, 1)}`)}, so our part passes. It is defective: a mistake.`, 'The bars show how many parts of each kind get each score.'] },
          { t: 'Count', d: 'Sort all parts into four boxes: two right, two wrong.', alt: 'The four outcomes, counted', draw: matrix([r.tp, r.fn, r.fp, r.tn], 1), rule: '2 truths × 2 decisions = 4 outcomes',
            n: [`${c.P} defective and ${c.N} good parts, none used for fitting. Our part is one of the ${r.fn} missed ones.`, 'Hatched: the mistakes. This table is the <b>confusion matrix</b>.'] },
          { t: 'Rates', d: 'Divide by the size of each group.', alt: 'Bars: the share of each group that raises an alarm', tex: '\\begin{gathered}\\text{TPR}=\\frac{\\text{caught}}{\\text{defective}}\\\\[3pt] \\text{FPR}=\\frac{\\text{false alarms}}{\\text{good}}\\end{gathered}',
            draw: shares([{ name: 'defective', color: 'orange', n: r.tp, of: c.P, a: `${pct(r.tpr)} alarm`, b: `${pct(1 - r.tpr)} missed (hatched)`, bad: true }, { name: 'good', color: 'teal', n: r.fp, of: c.N, a: `${pct(r.fpr)} alarm (hatched)`, b: `${pct(1 - r.fpr)} cleared` }]),
            n: [`<b>Recall</b> or true positive rate (TPR): ${N(`${r.tp} / ${c.P} = ${f(r.tpr, 3)}`)}`, `False positive rate (FPR): ${N(`${r.fp} / ${c.N} = ${f(r.fpr, 3)}`)}`] }] };
    },
    cost() {
      const { r, o, c } = at('A', T0, RARE), T = 1e4, P = T * RARE, G = T - P, v = [o.tp, o.fn, o.fp, o.tn].map(q => Math.round(T * q)), al = v[0] + v[2], k = A.costs(c, RARE, CFN, CFP), rule = A.ruleT(CFN, CFP), at100 = Math.round(100 * o.prec);
      return { ok: same(r.tpr * P, v[0], 6) && same(rd(r.fpr, 3) * G, v[2], 6) && same(v[0] / al, o.prec, 3) && same(2 * v[0] / (2 * v[0] + v[1] + v[2]), o.f1, 3) && same(CFN * v[1] + CFP * v[2], T * o.cost, 6) && same(at('A', rd(k.t, 4), RARE).o.cost, k.min, 9), v, k,
        loop: { from: 2, to: 4, ask: 'Is another threshold cheaper?', back: 'Yes: move t and count again', on: '' }, list: [
          { t: 'Weigh', d: 'How common is the fault where you use the model? That share is the prevalence π.', alt: '100 squares, two of them defective', tex: '\\text{defective}=\\pi\\cdot 10{,}000',
            draw: (ctx, w, h, C) => { const s = Math.min(w - 20, h - 40) / 10, x0 = (w - 10 * s) / 2; range(100).forEach(i => PG.marker(ctx, x0 + (i % 10 + 0.5) * s, 10 + (Math.floor(i / 10) + 0.5) * s, s * 0.3, i < 100 * RARE ? 1 : 0, i < 100 * RARE ? C.orange : PG.rgba(C.teal, 0.45), i < 100 * RARE ? C.ink : null, 1.6)); label(ctx, C, `each mark is ${T / 100} parts`, w / 2, h - 13, { align: 'center', color: C.ink2 }); },
            n: [`Here ${N(`π = ${pct(RARE, 0)}`)}. Of ${int(T)} parts, ${W(`${f(RARE)} · ${int(T)} = ${int(P)}`)} are defective and ${int(G)} are good.`, 'That it is 200 again, as in the last lesson, is chance.'] },
          { t: 'Expect', d: 'The two rates of the last lesson say how many of each kind raise an alarm.', alt: 'The four outcomes expected out of 10,000 parts', tex: '\\begin{gathered}\\text{caught}=\\text{TPR}\\cdot\\text{defective}\\\\ \\text{false}=\\text{FPR}\\cdot\\text{good}\\end{gathered}', draw: matrix(v, 2),
            n: [W(`${f(r.tpr, 3)} · ${int(P)} = ${int(v[0])}`) + ' caught', W(`${f(r.fpr, 3)} · ${int(G)} = ${int(v[2])}`) + ' false alarms', `Together ${int(al)} alarms.`] },
          { t: 'Trust', d: 'Which share of the alarms is real? That is the precision.', alt: '100 alarms, about five of them real', tex: '\\text{precision}=\\frac{\\text{caught}}{\\text{all alarms}}',
            draw: (ctx, w, h, C) => { const s = Math.min(w - 20, h - 40) / 10, x0 = (w - 10 * s) / 2; range(100).forEach(i => { const real = i < at100; PG.marker(ctx, x0 + (i % 10 + 0.5) * s, 10 + (Math.floor(i / 10) + 0.5) * s, s * 0.32, real ? 1 : 2, real ? C.orange : PG.rgba(C.teal, 0.55), real ? C.ink : null, 1.6); }); label(ctx, C, `of 100 alarms, about ${at100} are real`, w / 2, h - 13, { align: 'center', bold: true, size: 11.5 }); },
            n: [W(`${int(v[0])} / ${int(al)} = ${f(o.prec, 3)}`), 'The model did not change. The good parts are so many that their false alarms fill the list.'] },
          { t: 'Price', d: 'Give each mistake a price. Then try all thresholds and look for the lowest total.', alt: 'The expected cost at every threshold with the lowest point', tex: `\\text{cost}=C_{FN}\\cdot\\text{missed}+C_{FP}\\cdot\\text{false}`,
            draw: (ctx, w, h, C) => {
              const V = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: 0, y1: 1e4 }, { x: 'threshold t', y: 'cost per 10,000', xt: [[0, '0'], [0.5, '0.5'], [1, '1']], yt: [[0, '0'], [5000, '5k'], [1e4, '10k']] }), L = [[1, T * k.v[0]]];
              for (let i = 1; i < c.t.length; i++) L.push([c.t[i], T * k.v[i - 1]], [c.t[i], T * k.v[i]]); L.push([0, T * k.v[k.v.length - 1]]); K.line(ctx, V, L, C.rose, 2.4);
              const cr = T * at('A', rule, RARE).o.cost, X = V.X(rule), Y = V.Y(cr); ctx.beginPath(); ctx.moveTo(X, Y - 8); ctx.lineTo(X + 7, Y); ctx.lineTo(X, Y + 8); ctx.lineTo(X - 7, Y); ctx.closePath(); ctx.fillStyle = C.surface; ctx.fill(); ctx.strokeStyle = C.gold; ctx.lineWidth = 2.4; ctx.stroke(); label(ctx, C, 'rule', X + 12, Y, { bold: true, halo: true });
              K.seg(ctx, V, [T0, 0], [T0, 6500], C.ink2, 1.3, [3, 3]); PG.marker(ctx, V.X(T0), V.Y(T * o.cost), 5.4, 0, C.rose, C.ink, 2); label(ctx, C, `t = 0.5: ${int(T * o.cost)}`, V.X(T0) + 5, V.Y(T * o.cost) - 17, { bold: true, halo: true });
              const mx = V.X(k.t), my = V.Y(T * k.min); ctx.beginPath(); ctx.moveTo(mx, my - 2); ctx.lineTo(mx - 7, my - 14); ctx.lineTo(mx + 7, my - 14); ctx.closePath(); ctx.fillStyle = C.green; ctx.fill(); label(ctx, C, `lowest: ${int(T * k.min)}`, V.X(0.99), my + 14, { align: 'right', bold: true, halo: true });
            },
            n: [`A miss costs ${CFN}, a false alarm ${CFP}: ${W(`${CFN} · ${v[1]} + ${CFP} · ${int(v[2])} = ${int(T * o.cost)}`)}`, `Cheapest: ${N(`t = ${f(k.t, 4)}`)} with ${N(int(T * k.min))}.`] }] };
    },
    roc() {
      const p = part(), P = parts(), { d } = P, c = P.B, kp = A.indexAt(c, p.sB), r = at('B', T0, PI).r, aA = A.auc(P.A), aB = A.auc(c), pairs = Math.round(aB * c.P * c.N), pA = A.ap(P.A, PI), pB = A.ap(c, PI);
      const ord = range(400).sort((a, b) => d.sB[b] - d.sB[a]), rank = ord.indexOf(p.i), tp = c.tp[kp], fp = c.fp[kp];
      const frame = (ctx, w, h, C, x, y) => K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: 0, y1: 1 }, { x, y, xt: [[0, '0'], [0.5, '0.5'], [1, '1']], yt: [[0, '0'], [0.5, '0.5'], [1, '1']] });
      const roc = q => q.t.map((_, i) => [q.fp[i] / q.N, q.tp[i] / q.P]), pr = q => { const L = A.prPoints(q, PI), O = [[0, L[0].p]]; L.forEach((u, i) => { if (i) O.push([L[i - 1].r, u.p]); O.push([u.r, u.p]); }); return O; };
      return { ok: p.i >= 0 && rank < 200 && c.t.length === 401 && tp + fp === rank + 1 && same(pairs / (c.P * c.N), aB, 3) && pB > pA && aB > aA, aA, aB, pA, pB,
        loop: { from: 1, to: 2, ask: 'Is a part left?', back: 'Yes: lower t to the next score', on: 'no' }, list: [
          { t: 'Sort', d: 'Line the parts up by score, highest first. Lower the threshold past one part after another.', alt: 'The 200 parts with the highest scores', rule: 'highest score first',
            draw: (ctx, w, h, C) => { const n = 16, s = (w - 14) / n, ro = Math.ceil(200 / n), sy = Math.min(s, (h - 34) / ro); ord.slice(0, 200).forEach((i, q) => { const x = 7 + (q % n + 0.5) * s, y = 7 + (Math.floor(q / n) + 0.5) * sy; PG.marker(ctx, x, y, sy * 0.36, d.y[i], d.y[i] ? C.orange : PG.rgba(C.teal, 0.7)); if (q === rank) { ctx.beginPath(); ctx.arc(x, y, sy * 0.72, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.4; ctx.stroke(); } }); label(ctx, C, 'read row by row; first 200 of 400', w / 2, h - 13, { align: 'center', color: C.ink2 }); },
            n: [`Model B sees three measurements. It gives our part about ${N(f(p.sB, 3))} instead of ${N(f(p.sA, 3))}.`, `That is place ${rank + 1} of 400 (ringed).`] },
          { t: 'Walk', d: 'A defective part: one step up. A good part: one step to the right.', alt: 'The ROC curve of model B with our part and the threshold 0.5', tex: `\\uparrow\\ \\tfrac{1}{${c.P}}\\qquad\\rightarrow\\ \\tfrac{1}{${c.N}}`,
            draw: (ctx, w, h, C) => { const v = frame(ctx, w, h, C, 'false positive rate', 'recall'); K.seg(ctx, v, [0, 0], [1, 1], C.ink2, 1.2, [4, 4]); K.line(ctx, v, roc(c), PG.rgba(C.purple, 0.35), 2); K.line(ctx, v, roc(c).slice(0, kp + 1), C.purple, 3); PG.marker(ctx, v.X(fp / c.N), v.Y(tp / c.P), 5.4, 1, C.orange, C.ink, 2.4); label(ctx, C, 'our part', v.X(fp / c.N) + 11, v.Y(tp / c.P) + 5, { bold: true, halo: true }); label(ctx, C, 'no skill', v.X(0.6), v.Y(0.47), { color: C.ink2, halo: true }); },
            n: [`Down to our part, with it: ${tp} of ${c.P} caught, ${fp} of ${c.N} false alarms.`, `The point is ${N(`(${f(fp / c.N, 3)}, ${f(tp / c.P, 3)})`)}. For B at ${N('t = 0.5')} it is ${N(`(${f(r.fpr, 3)}, ${f(r.tpr, 3)})`)}.`] },
          { t: 'Area', d: 'One number for all thresholds: the area under the curve (AUC).', alt: 'The ROC curves of model A and B with the area under B', tex: '\\begin{gathered}\\text{AUC}=\\Pr(s_{+}>s_{-})\\\\ +\\ \\tfrac12\\Pr(s_{+}=s_{-})\\end{gathered}',
            draw: (ctx, w, h, C) => { const v = frame(ctx, w, h, C, 'false positive rate', 'recall'); ctx.beginPath(); ctx.moveTo(v.X(0), v.Y(0)); roc(c).forEach(q => ctx.lineTo(v.X(q[0]), v.Y(q[1]))); ctx.lineTo(v.X(1), v.Y(0)); ctx.closePath(); ctx.fillStyle = PG.rgba(C.purple, 0.14); ctx.fill(); K.seg(ctx, v, [0, 0], [1, 1], C.ink2, 1.2, [4, 4]); K.line(ctx, v, roc(P.A), C.blue, 2.4); K.line(ctx, v, roc(c), C.purple, 2.6, [7, 4]); label(ctx, C, `B ${f(aB, 3)}`, v.X(0.97), v.Y(0.36), { align: 'right', bold: true, size: 13, color: C.purple, halo: true }); label(ctx, C, `A ${f(aA, 3)}`, v.X(0.97), v.Y(0.2), { align: 'right', bold: true, size: 13, color: C.blue, halo: true }); },
            n: [`Pair every defective part with every good one: ${W(`${c.P} · ${c.N} = ${int(c.P * c.N)}`)} pairs.`, `In ${int(pairs)} of them B scores the defective part higher: ${N(f(aB, 3))}. For A it is ${N(f(aA, 3))}.`] },
          { t: 'Precision view', d: 'Plot precision against recall. This view shows what a rare fault does to the alarms.', alt: 'The precision-recall curves of model A and B', tex: '\\text{AP}=\\sum_n(R_n-R_{n-1})\\,P_n',
            draw: (ctx, w, h, C) => { const v = frame(ctx, w, h, C, 'recall', 'precision'); K.seg(ctx, v, [0, PI], [1, PI], C.ink2, 1.2, [4, 4]); K.line(ctx, v, pr(P.A), C.blue, 2.4); K.line(ctx, v, pr(c), C.purple, 2.6, [7, 4]); label(ctx, C, `B ${f(pB, 3)}`, v.X(0.97), v.Y(0.9), { align: 'right', bold: true, size: 13, color: C.purple, halo: true }); label(ctx, C, `A ${f(pA, 3)}`, v.X(0.97), v.Y(0.76), { align: 'right', bold: true, size: 13, color: C.blue, halo: true }); label(ctx, C, 'no skill = π', v.X(0.03), v.Y(PI) + 9, { color: C.ink2, halo: true }); },
            n: [`Back at the lab’s default ${N(`π = ${pct(PI, 0)}`)}, not the ${pct(RARE, 0)} of the last lesson, the <b>average precision (AP)</b>, the area counted in steps, is ${N(f(pA, 3))} for A and ${N(f(pB, 3))} for B.`, `Random alarms would get about ${N(f(PI, 2))}.`] }] };
    },
    cv() {
      const L = fits().map(r => r[D3].score), R = cv(), r3 = R.rows[D3], b = R.rows[R.best], M = miss(0, D3), m = M.length, sq = Math.sqrt(KF), L4 = L.map(v => rd(v, 4));
      return { ok: same(sum(M.map(u => rd(u.s, 2))) / m, L[0], 2) && same(L4.reduce((a, v) => a + v, 0) / KF, r3.mean, 4) && same(Math.sqrt(sum(L4.map(v => (v - sum(L4) / KF) ** 2)) / (KF - 1)), r3.sd, 4) && same(rd(r3.sd, 4) / sq, r3.se, 4) && same(rd(b.mean, 4) + rd(b.se, 4), R.line, 4) && rd(r3.mean, 4) <= rd(R.line, 4) && R.pick === D3, R, L,
        loop: { from: 2, to: 3, ask: 'Is a fold left?', back: 'Yes: hold out the next one', on: 'no' }, list: [
          { t: 'Cut', d: `Shuffle the points and cut them into k = ${KF} folds.`, alt: 'Five rows: which points each fold holds out', rule: 'every point is held out once',
            draw: (ctx, w, h, C) => { const l = 42, cw = (w - l - 6) / NB, ch = (h - 40) / KF; folds().forEach((q, i) => { label(ctx, C, `fold ${i + 1}`, l - 5, 8 + (i + 0.5) * ch, { align: 'right', bold: i === 0 }); range(NB).forEach(j => { ctx.fillStyle = q.includes(j) ? C.gold : PG.rgba(C.teal, 0.25); ctx.fillRect(l + j * cw, 8 + i * ch + 3, Math.max(1, cw - 1.2), ch - 6); }); }); label(ctx, C, `${NB} points; gold: held out`, w / 2, h - 14, { align: 'center', color: C.ink2 }); },
            n: [W(`${folds().map(q => q.length).join(' + ')} = ${NB}`)] },
          { t: 'Fit', d: `Hold out one fold. Fit to the ${KF - 1} others.`, alt: 'A degree 3 curve fitted without fold 1', draw: plane({ fold: 0, deg: D3 }), tex: '\\min_w\\sum_{i\\,\\notin\\,\\text{fold}}(y_i-\\hat y_i)^2',
            n: [`Follow degree ${D3} and fold 1: ${NB - m} points fit the curve, ${m} wait.`] },
          { t: 'Score', d: 'Measure the error on the fold the curve never saw.', alt: 'The held-out points and their distance to the curve', draw: plane({ fold: 0, deg: D3, train: false, err: true }), tex: 'L_f=\\frac1m\\sum_{i\\,\\in\\,\\text{fold}}(y_i-\\hat y_i)^2',
            n: [W(`(${M.map(u => f(u.s)).join(' + ')}) / ${m} = ${f(L[0])}`)] },
          { t: 'Average', d: 'Take the mean of the five losses, and how much they scatter.', alt: 'Bars: the loss of degree 3 on the five folds', tex: '\\begin{gathered}\\text{CV}=\\frac1k\\sum_f L_f\\\\ \\text{SE}=s/\\sqrt k\\end{gathered}',
            draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, L.map((v, i) => ({ name: `fold ${i + 1}`, v, color: C.gold })).concat([{ name: 'mean', v: r3.mean, color: C.blue, on: true }]), { name: 48, num: 34, max: Math.max(...L) }),
            n: [W(`(${L.map(v => f(v, 4)).join(' + ')}) / ${KF} = ${f(r3.mean, 4)}`), `Standard error (SE) of degree ${D3}: ${W(`${f(r3.sd, 4)} / √${KF} = ${f(r3.se, 4)}`)}`] },
          { t: 'Choose', d: 'Do this for all degrees. Take the lowest, or a simpler one that is about as good.', alt: 'The mean loss of every degree with the lowest and the chosen one marked', tex: '\\text{CV}(d)\\le\\text{lowest}+\\text{SE}',
            draw: byDegree(C => [[R.rows.map(q => q.mean), C.blue]], { se: R.rows.map(q => q.se), line: R.line, best: R.best, pick: R.pick }),
            n: [`Lowest (○): degree ${R.best}. The line is its mean plus its own SE: ${W(`${f(b.mean, 4)} + ${f(b.se, 4)} = ${f(R.line, 4)}`)}`, `Degree ${R.pick} (□) has ${N(f(r3.mean, 4))}: under the line and simpler.`] }] };
    },
    bias() {
      const S = BV(), q = bvX(1)[XJ], T = A.DEGS.map(bvS), best = T.reduce((b, v, d) => (v.total < T[b].total ? d : b), 0), set = S.sets[0], c0 = S.fits[1][0], g = rd(q.avg, 4) - rd(q.truth, 4), p0 = C9.polyEval(c0, q.x), b1 = g * g - rd(q.variance, 4) / S.K;
      const bars = (ctx, w, h, C) => {
        const top = 0.6, v = K.axes(ctx, w, h, C, { x0: -0.5, x1: 10.5, y0: 0, y1: top }, { x: 'polynomial degree', y: 'error', xt: [0, 3, 5, 10].map(u => [u, String(u)]), yt: [0, 0.3, 0.6].map(u => [u, f(u, 1)]) }), bw = v.sx * 0.72;
        T.forEach((t, d) => { let y = 0; [['noise', C.slate], ['variance', C.purple], ['bias2', C.rose]].forEach(([k, col]) => { const a = v.Y(y), b = v.Y(Math.min(top, y + t[k])); if (a - b > 0.4) { ctx.fillStyle = PG.rgba(col, 0.5); ctx.fillRect(v.X(d) - bw / 2, b, bw, a - b); if (k === 'variance') hatch(ctx, v.X(d) - bw / 2, b, bw, a - b, col); ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.strokeRect(v.X(d) - bw / 2, b, bw, a - b); } y += t[k]; }); });
        const mx = v.X(best), my = v.Y(T[best].total); ctx.beginPath(); ctx.moveTo(mx, my - 4); ctx.lineTo(mx - 7, my - 16); ctx.lineTo(mx + 7, my - 16); ctx.closePath(); ctx.fillStyle = C.green; ctx.fill();
        [['bias²', C.rose, 0.55], ['variance', C.purple, 0.47], ['noise', C.slate, 0.39]].forEach(([s, col, y]) => { ctx.fillStyle = PG.rgba(col, 0.6); ctx.fillRect(v.X(5.1), v.Y(y) - 5, 10, 10); if (s === 'variance') hatch(ctx, v.X(5.1), v.Y(y) - 5, 10, 10, col); label(ctx, C, s, v.X(5.1) + 15, v.Y(y), { bold: true }); });
      };
      return { ok: S.K === SETS && q.x === 0.25 && same(b1, q.bias2, 4) && same(rd(q.bias2, 3) + rd(q.variance, 3) + rd(q.noise, 3), q.total, 3) && best === D3, best, T, q,
        loop: { from: 1, to: 2, ask: `Fewer than ${SETS} training sets?`, back: 'Yes: draw another one', on: 'no' }, list: [
          { t: 'Draw', d: `Make a fresh training set of ${NB} points and fit a straight line (degree 1).`, alt: 'One training set with its fitted line', tex: 'y=\\sin(2\\pi x)+\\text{noise}',
            draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: -2.1, y1: 2.1 }, { x: 'x', y: 'y' }); K.curve(ctx, v, C9.truth, C.ink, 1.9, [6, 4]); K.curve(ctx, v, x => C9.polyEval(c0, x), C.blue, 2.6); range(NB).forEach(i => PG.marker(ctx, v.X(set.x[i]), v.Y(set.y[i]), 3.6, 0, C.teal, C.surface, 1)); K.seg(ctx, v, [q.x, -2.1], [q.x, 2.1], C.ink2, 1.1, [2, 3]); PG.marker(ctx, v.X(q.x), v.Y(p0), 4.6, 0, C.blue, C.ink, 1.8); label(ctx, C, 'truth', v.X(0.42), v.Y(1.25), { bold: true, halo: true }); label(ctx, C, `x = ${f(q.x)}`, v.X(q.x) + 5, v.Y(-1.8), { halo: true }); },
            n: [`Follow the place ${N(`x = ${f(q.x)}`)}. The first line says ${N(f(p0, 3))} there.`, `The truth is ${N(f(q.truth, 3))}. We know it only because the lab made the data.`] },
          { t: 'Repeat', d: 'Another set gives another line. Draw them all on top of each other.', alt: 'Sixty fitted lines and the true curve', tex: '\\hat f_1,\\ \\hat f_2,\\ \\dots,\\ \\hat f_K', draw: many(1, { notes: [['60 lines', 0.62, 1.35, 'blue']] }),
            n: [`${S.K} lines. They lie close together, so the <b>variance</b> is small: ${N(f(q.variance, 4))} at our x. Add the squared distances from the average line and divide by K − 1 = ${S.K - 1}.`] },
          { t: 'Split the error', d: 'Compare the average line with the truth. The gap that stays is the bias.', alt: 'The average line, the truth and the gap at x = 0.25', tex: '\\text{bias}^2\\approx(\\bar f-f)^2-\\frac{\\text{variance}}{K}', draw: many(1, { avg: true, gap: true, notes: [['average', 0.6, 0.55, 'gold']] }),
            n: [`At our x the average of the ${S.K} lines says ${N(f(q.avg, 4))}.`, W(`(${f(q.avg, 4)} − ${f(q.truth, 4)})² − ${f(q.variance, 4)} / ${S.K} = ${f(q.bias2, 4)}`), `An average of only ${S.K} lines still wobbles a little. The part variance / K takes that wobble away.`] },
          { t: 'Add up', d: 'Bias², variance and noise give the expected error. Do it for all degrees.', alt: 'Stacked bars: bias squared, variance and noise for every degree', tex: '\\text{error}=\\text{bias}^2+\\text{var}+\\sigma^2', draw: bars,
            n: [`Degree 1 at our x: ${W(`${f(q.bias2, 3)} + ${f(q.variance, 3)} + ${f(q.noise, 3)} = ${f(q.total, 3)}`)}`, `The bars are averages over x. Lowest (▼): degree ${best} with ${N(f(T[best].total, 3))}.`] }] };
    },
    net() {
      const E = net(1, 'es'), P = net(1, 'plain'), i0 = E.its.indexOf(E.bestIt), last = E.its.length - 1, e = test(1, 'es'), t = test(1, 'plain'), i1 = 1;
      return { ok: E.stopped && E.it === E.bestIt + PAT && P.its[i0] === E.its[i0] && same(P.va[i0], E.va[i0], 9) && [1, 2].every(s => ['plain', 'drop', 'wd'].every(k => { const R = net(s, k); return R.va[R.va.length - 1] > net(s, 'es').best; })), E, P, e, t,
        loop: { from: 1, to: 3, ask: `Was there a better check in the last ${PAT} steps?`, back: 'Yes: train on', on: 'no' }, list: [
          { t: 'Train', d: `Take ${A.EVERY} training steps. They aim to lower the loss on the training points.`, alt: 'The training loss falls', tex: 'w\\leftarrow w-\\eta\\cdot\\text{(Adam step)}', draw: losses(P, { x1: 325, top: 1.6, xt: [[0, '0'], [150, '150'], [300, '300']], tr: true, notes: [['training loss', 95, 0.45, 'blue']] }),
            n: [`The <b>loss</b> is a price for wrong and unsure answers. 60 points train the network.`, `Training loss: ${N(f(E.tr[0], 3))} at step 0, ${N(f(E.tr[i0], 3))} at step ${E.its[i0]}, ${N(f(E.tr[last], 3))} at step ${E.its[last]}.`] },
          { t: 'Check', d: 'Measure the loss on 300 validation points. The network does not train on them.', alt: 'The validation loss falls and then rises', tex: '\\ell=-\\log\\hat p(\\text{right class})', draw: losses(P, { x1: 325, top: 1.6, xt: [[0, '0'], [150, '150'], [300, '300']], tr: true, va: true, best: true, notes: [['validation', 12, 1.12, 'purple'], ['training', 200, 0.17, 'blue']] }),
            n: [`Step ${E.its[i0]}: ${N(f(E.va[i0], 3))}. Step ${E.its[last]}: ${N(f(E.va[last], 3))}.`, 'It turns up while the training loss still falls. That is <b>overfitting</b>.'] },
          { t: 'Remember', d: 'Is it more than 0.0001 below the best so far? Then keep a copy of the weights.', alt: 'The wait of 150 steps after the best check', rule: 'keep the weights of the best check', draw: losses(E, { x1: 210, top: 1.6, xt: [[0, '0'], [E.bestIt, String(E.bestIt)], [E.it, String(E.it)]], va: true, best: true, wait: true }),
            n: [`Best check: step ${E.bestIt}. No better one follows for ${PAT} steps. That wait is the <b>patience</b>.`, W(`${E.bestIt} + ${PAT} = ${E.it}`)] },
          { t: 'Stop and test', d: 'Put the copy back. Then measure once on 2,000 test points.', alt: 'The regions of the network that stopped early', rule: 'validation stops, test only measures', draw: regions(1, 'es'),
            n: [`Test loss: ${N(f(e.loss, 3))}. The network that trained all ${int(A.MAXIT)} steps has ${N(f(t.loss, 3))}.`, `Their accuracy is close: ${N(pct(e.acc))} and ${N(pct(t.acc))}. The long run is not wrong more often, but far too sure when it is.`] }] };
    },
    rare() {
      const c = cells(2), f1 = A.full(scn('rare', 2)), r = A.rates(parts().B, T0), all = 1e4, P = all * f1.pi, G = all - P, acc = num('rare', 2).acc, bars = its => (ctx, w, h, C) => K.hbars(ctx, w, h, C, its(C), { name: 56, num: 40, max: 1 });
      return { ok: same(c[0] + c[1], P, 6) && same((c[0] + c[3]) / all, acc, 9) && same(r.tpr * P, c[0], 6) && same(r.fpr * G, c[2], 6), list: [
        { t: 'Count the groups', d: '10,000 parts, 1 in 100 defective.', alt: 'Two bars: 100 defective and 9,900 good parts', tex: 'P=\\pi\\cdot 10{,}000', draw: bars(C => [{ name: 'defective', v: P / all, color: C.orange, text: int(P) }, { name: 'good', v: G / all, color: C.teal, text: int(G) }]), n: [`${N(int(P))} defective, ${N(int(G))} good. The second group will decide the accuracy.`] },
        { t: 'Sort them', d: 'Model B at t = 0.5 decides each part.', alt: 'The four counts of model B', tex: '\\mathrm{TP}=\\mathrm{TPR}\\cdot P,\\quad \\mathrm{FP}=\\mathrm{FPR}\\cdot N', draw: matrix(c, 0), n: [W(`${f(r.tpr, 3)} · ${int(P)} = ${int(c[0])} caught`), W(`${f(r.fpr, 3)} · ${int(G)} = ${int(c[2])} false alarms`)] },
        { t: 'Accuracy', d: 'Add the two right cells and divide by all parts.', alt: 'The two right cells are highlighted', tex: '\\text{accuracy}=\\dfrac{\\mathrm{TP}+\\mathrm{TN}}{10{,}000}', draw: matrix(c, 3), n: [W(`(${int(c[0])} + ${int(c[3])}) / 10,000 = ${f(acc, 3)}`), 'Nearly all of it comes from the good parts.'] },
        { t: 'Compare', d: 'Put it next to the answer “never defective”.', alt: 'Bars: the accuracy of never an alarm, model A and model B', rule: 'always ask what doing nothing scores', draw: bars(C => ['never', 'model A', 'model B'].map((name, i) => ({ name, v: num('rare', i).acc, color: [C.blue, C.orange, C.green][i] }))), n: [`Doing nothing: ${N(f(num('rare', 0).acc, 3))}. Both models look worse, and only they find anything.`] }] };
    },
    leak() {
      const { d, i, one, two } = pair(), m = q => sum(q.map(z => z.score)) / NB, D = DB();
      return { ok: one.every((q, k) => q.score < two[k].score) && one[i].score < two[i].score / 1.5, list: [
        { t: 'Pick a row', d: 'Its twin has exactly the same x and y.', alt: 'The points with one marked', tex: '(x_i,y_i)=(x_{i+24},y_{i+24})', draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: -2.1, y1: 2.1 }, { x: 'x', y: 'y' }); range(NB).forEach(k => { PG.marker(ctx, v.X(D.x[k]) + 6, v.Y(D.y[k]), 3, 0, C.teal, C.surface, 1); PG.marker(ctx, v.X(D.x[k]), v.Y(D.y[k]), k === i ? 6 : 3, k === i ? 1 : 0, k === i ? C.gold : C.teal, C.surface, 1); }); }, n: [`The gold row: x = ${N(f(D.x[i]))}, y = ${N(f(D.y[i]))}. We fit degree ${d}.`] },
        { t: 'Hold out both', d: 'Neither the row nor its twin helps to fit.', alt: 'The curve fitted without both rows and its gap to the point', tex: 'e^2=(y_i-\\hat f(x_i))^2', draw: gapPic(true), n: [`Squared gap: ${N(f(two[i].score, 3))}. That is how the curve does on a point it has not seen.`] },
        { t: 'Leave the twin in', d: 'Now only one of the two rows is held out.', alt: 'The curve fitted with the twin and its smaller gap', tex: '\\text{the twin pulls }\\hat f\\text{ toward }y_i', draw: gapPic(false), n: [`Squared gap: ${N(f(one[i].score, 3))}. The curve was pulled toward the answer it is tested on.`] },
        { t: 'All points', d: `Do the same for all ${NB} points and take the mean.`, alt: 'Two bars: the mean squared gap without and with the twin in training', rule: 'a twin in training always shrinks the gap', draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [{ name: 'both out', v: m(two), color: C.blue }, { name: 'twin in', v: m(one), color: C.orange }], { name: 62, num: 42 }), n: [`Mean: ${N(f(m(two), 3))} honest, ${N(f(m(one), 3))} with the leak. Every one of the ${NB} gaps gets smaller.`] }] };
    },
    plan() {
      const R = cv(), T = truth(), r = R.rows[R.pick], c = T[R.pick].c, gap = sum(Array.from(gridT, x => (C9.polyEval(c, x) - C9.truth(x)) ** 2)) / gridT.length;
      return { ok: R.pick === D3 && T[R.pick].test < T[R.best].test && [R.pick, R.best].every(d => R.rows[d].mean > T[d].test) && same(rd(gap, 4) + SG * SG, T[R.pick].test, 4), list: [
        { t: 'Split', d: 'Keep test data away before you do anything else.', alt: 'All data split into data for choosing and a locked test set', rule: 'first split, then look',
          draw: (ctx, w, h, C) => { const x = 12, W_ = w - 24; K.box(ctx, x, 12, W_, h * 0.2, ['all your data'], C.slate, C); PG.arrow(ctx, x + W_ * 0.33, 14 + h * 0.2, x + W_ * 0.33, h * 0.42, { color: C.ink2 }); PG.arrow(ctx, x + W_ * 0.84, 14 + h * 0.2, x + W_ * 0.84, h * 0.42, { color: C.ink2 }); K.box(ctx, x, h * 0.44, W_ * 0.66, h * 0.4, ['fit and choose', 'with folds'], C.teal, C); K.box(ctx, x + W_ * 0.7, h * 0.44, W_ * 0.3, h * 0.4, ['test', 'once'], C.rose, C); label(ctx, C, 'for example 80%', x + W_ * 0.33, h - 14, { align: 'center', color: C.ink2 }); label(ctx, C, '20%', x + W_ * 0.85, h - 14, { align: 'center', color: C.ink2 }); },
          n: [`In Part B the ${NB} points are for fitting and choosing. The lab knows the true curve, so it can work out the test error itself.`] },
        { t: 'Choose', d: 'Compare the candidates with cross-validation.', alt: 'The cross-validated error of every degree', tex: '\\text{CV}(d)=\\frac1k\\sum_f L_f(d)', draw: byDegree(C => [[R.rows.map(q => q.mean), C.blue]], { se: R.rows.map(q => q.se), line: R.line, best: R.best, pick: R.pick }),
          n: [`11 degrees, ${KF} folds: ${W(`11 · ${KF} = ${11 * KF}`)} fits.`, `The one-standard-error rule takes degree ${R.pick}, at ${N(`${f(r.mean, 3)} ± ${f(r.se, 3)}`)}.`] },
        { t: 'Refit', d: 'Fit the chosen model once more, now to all the data except the test set.', alt: 'The degree 3 curve fitted to all 24 points', tex: '\\hat f=\\text{fit on all }24', draw: plane({ c, truth: true }),
          n: [`Training error on all ${NB} points: ${N(f(T[R.pick].train, 3))} (lesson 1 fitted only 19). Do not report this one. The dashed line is the truth.`] },
        { t: 'Test once', d: 'Measure on the test data. Report this number and change nothing after it.', alt: 'The cross-validated and the true test error of every degree; either one can be higher', tex: '\\text{test error}=\\text{mean}\\,(\\hat f-f)^2+\\sigma^2', draw: byDegree(C => [[R.rows.map(q => q.mean), C.blue, null, 'CV', [8.7, 0.17]], [T.map(q => q.test), C.rose, [8, 4], 'true', [6.1, 0.52]]], {}),
          n: [`Degree ${R.pick}: ${W(`${f(gap, 4)} + ${f(SG * SG, 4)} = ${f(T[R.pick].test, 4)}`)}. The winner of the folds, degree ${R.best}: ${N(f(T[R.best].test, 3))}.`, `With only ${NB} points the cross-validated value was a rough guess, here too high for both.`] }] };
    }
  };

  /* ---------- worked examples ---------- */
  const REAL = () => {   // two models on 20 fresh draws
    const L = draws(), a = L.map(q => q[0]), b = L.map(q => q[1]), g = L.map(q => q[1] - q[0]), now = L[SA - 1], lo = v => f(Math.min(...v)), hi = v => f(Math.max(...v)), wins = g.filter(v => v > 0).length;
    return { ok: wins === 20 && same(rd(now[1], 3) - rd(now[0], 3), g[SA - 1], 3), alt: 'AUC of both models on 20 draws',
      draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: 0.7, y1: 1 }, { y: 'AUC', yt: [[0.7, '0.7'], [0.85, '0.85'], [1, '1']] }); L.forEach((q, i) => { K.seg(ctx, v, [0.25, q[0]], [0.75, q[1]], i === SA - 1 ? C.ink : PG.rgba(C.slate, 0.45), i === SA - 1 ? 2.6 : 1.1); }); L.forEach(q => { PG.marker(ctx, v.X(0.25), v.Y(q[0]), 3.4, 0, C.blue); PG.marker(ctx, v.X(0.75), v.Y(q[1]), 3.4, 1, C.purple); }); label(ctx, C, 'A', v.X(0.25), h - 11, { align: 'center', bold: true, size: 12, color: C.blue }); label(ctx, C, 'B', v.X(0.75), h - 11, { align: 'center', bold: true, size: 12, color: C.purple }); },
      intro: '<b>Is the difference real, or luck?</b> Another sample gives other scores. So look at the difference again and again.',
      steps: [`These parts: ${W(`${f(now[1], 3)} − ${f(now[0], 3)} = ${f(g[SA - 1], 3)}`)} for B.`, `Draw new parts and fit both models again, ${L.length} times (the button <b>New cases</b> does one draw; these are the lab’s draws 1 to ${L.length}, ours is draw ${SA}). A moves between ${N(lo(a))} and ${N(hi(a))}, B between ${N(lo(b))} and ${N(hi(b))}.`, `Compare the two on the <b>same</b> parts each time. The gap stays between ${N(lo(g))} and ${N(hi(g))}. B wins ${wins} of ${L.length} times.`],
      so: 'A gap that keeps its sign from draw to draw is hard to explain by luck. With your own data you cannot draw new cases. Pick rows at random with replacement instead (the <b>bootstrap</b>, not in this lab) and look at the gap each time.' };
  };
  const LUCK = () => {   // one split alone
    const F = fits().map(r => { const b = r.reduce((q, v, d) => (v.score < r[q].score ? d : q), 0); return { b, s: r[b].score, t: C9.testError(r[b].c, SG, gridT) }; }), w4 = F.reduce((q, v, i) => (v.s < F[q].s ? i : q), 0), L = luck(), kinds = new Set(F.map(q => q.b)).size;
    return { ok: F.every(q => q.s < 1) && L[0] < L[1], alt: 'What each fold promises and what its winner delivers', F, L,
      draw: (ctx, w, h, C) => { const rh = (h - 30) / KF, l = 66, mx = Math.max(...F.map(q => q.t)), W_ = w - l - 12; F.forEach((q, i) => { const y = 5 + i * rh; label(ctx, C, `degree ${q.b}`, l - 5, y + rh / 2, { align: 'right', bold: i === w4 }); ctx.fillStyle = C.gold; ctx.fillRect(l, y + 3, Math.max(2, W_ * q.s / mx), rh / 2 - 4); ctx.fillStyle = PG.rgba(C.rose, 0.75); ctx.fillRect(l, y + rh / 2, W_ * q.t / mx, rh / 2 - 4); }); ctx.fillStyle = C.gold; ctx.fillRect(8, h - 19, 9, 9); label(ctx, C, 'promised', 21, h - 14); ctx.fillStyle = C.rose; ctx.fillRect(84, h - 19, 9, 9); label(ctx, C, 'true error', 97, h - 14); },
      intro: '<b>Why not one split?</b> Let every fold choose alone, as if it were your only validation set.',
      steps: [`The five folds choose degrees ${F.map(q => q.b).join(', ')}: ${kinds} different answers from the same ${NB} points.`, `Fold ${w4 + 1} promises an error of ${N(f(F[w4].s))} with degree ${F[w4].b}. The true error of that curve is ${N(f(F[w4].t))}: its average error on new points, known because the lab made the data.`, `Repeat this on the lab’s data sets 1 to 200 (ours is ${SD}). The winner of one split promises ${N(f(L[0]))} on average and gives ${N(f(L[1]))}. The winner of five folds promises ${N(f(L[2]))} and gives ${N(f(L[3]))} after a refit on all points.`],
      so: 'The best of many tries is partly lucky, so its own loss is usually too low. The more settings you try on few points, the more luck is in the winner.' };
  };
  const WILD = () => {   // degree 10: right on average, but scattered
    const a = bvS(1), b = bvS(D10);
    return { ok: b.bias2 < b.variance && a.bias2 > a.variance && [a, b].every(q => same(rd(q.bias2, 4) + rd(q.variance, 4) + rd(q.noise, 4), q.total, 4)), alt: 'Sixty curves of degree 10', draw: many(D10, { avg: true }),
      intro: `<b>Degree ${D10} fails in the other way.</b> The picture shows ${SETS} curves of degree ${D10} and their average (thick).`,
      steps: [`Degree 1, bias² + variance + noise, averaged over x: ${W(`${f(a.bias2, 4)} + ${f(a.variance, 4)} + ${f(a.noise, 4)} = ${f(a.total, 4)}`)}. Mostly bias: the line cannot bend.`, `Degree ${D10}: ${W(`${f(b.bias2, 4)} + ${f(b.variance, 4)} + ${f(b.noise, 4)} = ${f(b.total, 4)}`)}. Almost no bias, but much variance: each curve follows its own noise.`],
      so: 'More data shrinks the variance. It does not remove the bias of a model that is too stiff.' };
  };
  const BRAKES = () => {   // dropout and weight decay in numbers
    const D = pts(1), start = A.netRun(D), h = Array.from(C9.mlpForward(start.net, D.train.X, D.train.n, null)[1].slice(0, A.H)), mask = Array.from(C9.makeMasks(start.net, D.train.n, RATE, C9.mulberry32(5 + 77))[0].slice(0, A.H)), kept = mask.filter(v => v > 0).length, keep = 1 - RATE;
    const j = K.pickBest(A.H, q => mask[q] > 0 && h[q] > 0.3 && same(rd(h[q], 2) / keep, h[q] / keep, 2) && same(keep * rd(h[q] / keep, 2), h[q], 2), q => Math.abs(h[q] - 1)), sh = 1 - A.LR * WD;
    return { ok: j >= 0 && kept > 0 && kept < A.H, kept, alt: 'The 24 units of the first layer, some switched off',
      draw: (ctx, w, hh, C) => { const s = (w - 16) / 4, sy = (hh - 34) / 6; mask.forEach((v, i) => { const x = 8 + (i % 4 + 0.5) * s, y = 6 + (Math.floor(i / 4) + 0.5) * sy, r = Math.min(s, sy) * 0.38; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = v ? PG.rgba(C.orange, 0.65) : C.surface; ctx.fill(); ctx.strokeStyle = i === j ? C.ink : v ? C.orange : C.slate; ctx.lineWidth = i === j ? 3 : 1.5; ctx.stroke(); if (!v) { ctx.beginPath(); ctx.moveTo(x - r * 0.6, y - r * 0.6); ctx.lineTo(x + r * 0.6, y + r * 0.6); ctx.moveTo(x + r * 0.6, y - r * 0.6); ctx.lineTo(x - r * 0.6, y + r * 0.6); ctx.stroke(); } }); label(ctx, C, `${kept} of ${A.H} units kept`, w / 2, hh - 13, { align: 'center', bold: true }); },
      intro: '<b>Two other brakes.</b> They make it harder to learn single points by heart.',
      steps: [`<b>Dropout</b> switches each hidden unit off with chance ${N(`p = ${RATE}`)}, anew in every training step. The picture is the first step, for the first point.`, `The ringed unit puts out ${N(f(h[j]))} and stays with chance ${W(`1 − ${RATE} = ${f(keep, 1)}`)}. If it stays, it is made larger: ${W(`${f(h[j])} / ${f(keep, 1)} = ${f(h[j] / keep)}`)}. So the average stays the same: ${W(`${f(keep, 1)} · ${f(h[j] / keep)} = ${f(h[j])}`)}. In checks nothing is dropped.`, `<b>Weight decay</b> with ${N(`λ = ${WD}`)} pulls every weight toward 0 in each step: ${W(`1 − ${A.LR} · ${WD} = ${f(sh, 3)}`)} times its size, besides the training step.`],
      so: 'Large weights make sharp borders. Both brakes keep them smoother and combine with early stopping.' };
  };
  /* ---------- the lessons on scenarios: rare and leak ---------- */
  // version i of a scenario: its link, and the numbers the lab shows for it
  const scn = (k, i) => Object.assign(A.scenarioSet(A.scenario(k), i), { sn: k, sv: A.scenario(k).variants[i].key }), num = (k, i) => once('num' + k + i, () => A.measure(A.full(scn(k, i))));
  const cells = i => { const f = A.full(scn('rare', i)), c = parts()[f.m], r = A.rates(c, f.t), o = A.outcome(r.tpr, r.fpr, f.pi, CFN, CFP); return [o.tp, o.fn, o.fp, o.tn].map(v => 1e4 * v); };
  const RARER = () => {   // balanced accuracy: the mean of the two rates
    const v = [1, 2].map(i => { const f = A.full(scn('rare', i)), r = A.rates(parts()[f.m], f.t); return { a: r.tpr, b: 1 - r.fpr, m: (r.tpr + 1 - r.fpr) / 2, acc: num('rare', i).acc }; });
    return { ok: v.every(q => same((rd(q.a, 3) + rd(q.b, 3)) / 2, q.m, 3)) && same(0.01 * rd(v[1].a, 3) + 0.99 * rd(v[1].b, 3), v[1].acc, 3), v, alt: 'Bars: accuracy and balanced accuracy of the three choices',
      draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [['never', 0.5, C.blue], ['model A', v[0].m, C.orange], ['model B', v[1].m, C.green]].map(([name, q, color], i) => ({ name, v: q, color, on: i === 2 })), { name: 56, num: 36, max: 1 }),
      intro: '<b>A fairer number.</b> Average the two groups with equal weight, however rare one of them is. This is the <b>balanced accuracy</b>:',
      steps: [`Never an alarm: 0 of the defective and all of the good parts are right. ${W('(0 + 1) / 2 = 0.5')}, like a coin.`, `Model B: ${N(f(v[1].a, 3))} of the defective and ${N(f(v[1].b, 3))} of the good parts. ${W(`(${f(v[1].a, 3)} + ${f(v[1].b, 3)}) / 2 = ${f(v[1].m, 3)}`)}`, `The plain accuracy of B weighs the groups by their size: ${W(`0.01 · ${f(v[1].a, 3)} + 0.99 · ${f(v[1].b, 3)} = ${f(v[1].acc, 3)}`)}. The defective parts hardly count.`],
      so: 'If one class is rare, do not report accuracy alone. Show recall and precision, or the four counts.' };
  };
  // the table with every row twice: mode 1, the folds do not know it; mode 2, twins stay together
  const rows2 = m => once('rows2' + m, () => { const R = A.rowsB(DB(), m); return { R, F: A.foldsRows(R, KF, FS, m) }; });
  const isTwin = (F, i) => F[0].includes((i + NB) % (2 * NB));
  const twinPlane = m => (ctx, w, h, C) => {
    const { R, F } = rows2(m), v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: -2.1, y1: 2.1 }, { x: 'x', y: 'y' });
    range(R.n).forEach(i => { const held = F[0].includes(i), x = v.X(R.x[i]) + (i >= NB ? 7 : 0), y = v.Y(R.y[i]), leak = held && !isTwin(F, i); if (leak) { ctx.beginPath(); ctx.arc(v.X(R.x[i]) + 3.5, y, 11, 0, 7); ctx.strokeStyle = C.rose; ctx.lineWidth = 2.4; ctx.stroke(); } PG.marker(ctx, x, y, held ? 4.4 : 3.2, held ? 1 : 0, held ? C.gold : C.teal, C.surface, 0.8); });
    label(ctx, C, m === 1 ? 'ringed: its twin trains' : 'twins together', v.X(0) + 6, h - 34, { bold: true, halo: true, color: m === 1 ? C.rose : C.ink });
  };
  // one point of the copied table: held out alone (its twin trains) or with its twin; the squared gap at degree d
  const pair = () => once('pair', () => { const { R } = rows2(1), d = num('leak', 1).best, one = range(NB).map(i => A.foldFit(R, [i])[d]), two = range(NB).map(i => A.foldFit(R, [i, i + NB])[d]), i = range(NB).filter(k => two[k].score < 1.2).reduce((b, k) => (two[k].score - one[k].score > two[b].score - one[b].score ? k : b)); return { d, i, one, two }; });
  const gapPic = both => (ctx, w, h, C) => { const { i, one, two } = pair(), D = DB(), q = (both ? two : one)[i], v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: -2.1, y1: 2.1 }, { x: 'x', y: 'y' }), col = both ? C.blue : C.orange;
    ctx.save(); ctx.beginPath(); ctx.rect(v.X(0), v.Y(2.1), v.X(1) - v.X(0), v.Y(-2.1) - v.Y(2.1)); ctx.clip(); K.curve(ctx, v, x => C9.polyEval(q.c, x), col, 2.5); ctx.restore(); K.seg(ctx, v, [D.x[i], D.y[i]], [D.x[i], C9.polyEval(q.c, D.x[i])], C.rose, 2.4);
    range(NB).forEach(k => PG.marker(ctx, v.X(D.x[k]), v.Y(D.y[k]), k === i ? 6 : 3, k === i ? 1 : 0, k === i ? C.gold : C.teal, C.surface, 1)); if (!both) PG.marker(ctx, v.X(D.x[i]) + 9, v.Y(D.y[i]), 4.2, 0, C.teal, C.surface, 1); };
  const winner = i => (ctx, w, h, C) => { const q = num('leak', i), v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: -2.1, y1: 2.1 }, { x: 'x', y: 'y' }), c = truth()[q.best].c; ctx.save(); ctx.beginPath(); ctx.rect(v.X(0), v.Y(2.1), v.X(1) - v.X(0), v.Y(-2.1) - v.Y(2.1)); ctx.clip(); K.curve(ctx, v, C9.truth, C.ink2, 1.8, [5, 4]); K.curve(ctx, v, x => C9.polyEval(c, x), i ? C.orange : C.blue, 2.6); ctx.restore(); range(NB).forEach(k => PG.marker(ctx, v.X(DB().x[k]), v.Y(DB().y[k]), 3, 0, C.teal, C.surface, 0.8)); label(ctx, C, `degree ${q.best}`, v.X(0.98), 14, { bold: true, align: 'right', color: i ? C.orange : C.blue }); };
  const TWINS = () => {   // a leak: copies of a point in two folds
    const R = cv(), Q = twins(), T = truth(), { F } = rows2(1), n = F.map(q => q.filter(i => !q.includes((i + NB) % (2 * NB))).length), G = num('leak', 2);
    return { ok: Q.rows[Q.best].mean < R.rows[R.best].mean && T[Q.best].test > T[R.best].test && same(G.cv, R.rows[R.best].mean, 9) && same(num('leak', 1).cv, Q.rows[Q.best].mean, 9), Q, alt: 'The cross-validated error without and with copied rows',
      draw: byDegree(C => [[R.rows.map(q => q.mean), C.blue], [Q.rows.map(q => q.mean), C.orange, [5, 3]]], { notes: [['honest', 1.1, 0.5, 'blue'], ['copies', 5, 0.06, 'orange']] }),
      intro: `<b>The leak in numbers.</b> The table holds each of the ${NB} points twice, so ${2 * NB} rows are shuffled into ${KF} folds:`,
      steps: [`In fold 1, ${n[0]} of the ${F[0].length} held-out rows have their twin among the training rows. Over all folds it is ${sum(n)} of ${2 * NB}.`, `The lowest cross-validated error falls from ${N(f(R.rows[R.best].mean, 3))} to ${N(f(Q.rows[Q.best].mean, 3))}. It looks better.`, `The winner moves from degree ${R.best} to degree ${Q.best}. Its true error is ${N(f(T[Q.best].test, 3))} instead of ${N(f(T[R.best].test, 3))}: worse.`],
      so: `Nothing new was learned from the copies. With both twins in the same fold the error is ${f(G.cv, 3)} again, as without copies.` };
  };

  const set1 = { plain: { r: 0, es: 0 }, drop: { r: RATE, es: 0 }, wd: { r: 0, wd: WD, es: 0 }, es: { r: 0 } };
  const T = {
    title: 'Is the model any good on new data?',
    lead: 'A good result on the data a model was fitted to says little. This tutorial shows how to measure a model honestly, how to choose a threshold and a model size, and how to notice overfitting. The three Parts of the lab use three made-up problems, so each lesson says which one it follows.',
    // the lab's settings → the lesson that fits; a missing setting is the lab's default
    lab(s) {
      const l = s.sn && T.lessons.find(q => (q.scn || []).includes(s.sn)); if (l) return l.id;
      const v = (k, d) => (s[k] == null || s[k] === '' ? d : +s[k]);
      if (s.p === 'C') return 'net';
      if (s.p === 'B') return s.w === 'bv' ? 'bias' : v('te', 0) === 1 ? 'plan' : v('g', 3) === D10 ? 'start' : 'cv';
      if (s.m === 'B' || s.c === 'pr') return 'roc';
      return v('pi', PI) !== PI || v('fn', CFN) !== CFN || v('fp', CFP) !== CFP ? 'cost' : 'threshold';
    },
    lessons: [
      { id: 'start', short: 'Start here', title: 'Good on old data, bad on new data', color: 'blue',
        def: '<b>Evaluating</b> a model means measuring how well it does on cases it has not seen. A model <b>overfits</b> when it is much better on the data it was fitted to than on new data.',
        idea: 'A student who learns last year’s answers by heart gets full marks on last year’s exam. The new exam shows what was understood. So keep some data back and test on it.',
        sym: '\\(y_i\\) is the measured value of point \\(i\\) and \\(\\hat y_i\\) (“y hat”) the value the curve predicts. \\(m\\) is the number of held-out points. The mean of the squared misses is the <b>mean squared error</b>; the lab calls it the <b>loss</b>. Lower is better. \\(\\sum\\) adds up over the points, and \\(\\min_w\\) means: choose the numbers \\(w\\) that make the sum smallest.',
        facts: [['Training set', 'the data the model is fitted to'], ['Validation set', 'held-out data you use to <b>choose</b>: the degree, the threshold, when to stop'], ['Test set', 'held-out data you use <b>once, at the end</b>, for the number you report']],
        how: ['<b>Part</b> switches between three problems. <b>A</b>: a threshold for a yes-or-no decision. <b>B</b>: how bendy a curve should be. <b>C</b>: a small network.', '<b>Run</b> plays the computation: Sweep, Run or Train. <b>Step</b> does one piece, <b>Reset</b> starts over. The tiles below show the main numbers.', '<b>Click</b> a bar, a cell, a point or a curve. The <b>Inspector</b> on the right writes out its math with the current numbers.', '<b>Scenarios</b>: the bar above the lab opens ready-made cases with three or four versions and compares them in a chart.', '<b>Tabs</b>: Classic is the full lab. Inside the math shows the computation as boxes with a Replay. Guess first asks you before it runs.'],
        set: { p: 'B', g: D10 }, watch: () => `Part B, a curve of degree ${D10}. The five gold squares were held out: error ${f(fits()[0][D10].score, 3)}. The lab calls them fold 1; lesson 6 explains folds and the 1-SE rule. Click the far left one to read its miss. The dotted training curve on the right uses all ${NB} points, so it differs from our ${f(trainOn(0, D10))}. Then set the degree to 3.`,
        ask: ['Is the curve with the lowest training error the best one?', () => { const T_ = truth(); return `No. With more degrees a curve can always get at least as close to its own points: fitted to all ${NB} points, the training error falls from ${f(T_[D3].train, 3)} at degree ${D3} to ${f(T_[D10].train, 3)} at degree ${D10}. But the noise in those points is not in the new ones. Judge by data that was held out.`; }] },

      { id: 'threshold', scn: ['thr'], short: 'Threshold', title: 'One threshold, four outcomes', color: 'orange',
        def: 'A <b>threshold</b> is the score at which a model starts to say yes. At or above it the case raises an <b>alarm</b> (it is called positive); below it the case passes.',
        idea: 'Part A inspects parts from a factory. Some are defective. The model does not know which; it gives each part a score. The scores of good and defective parts overlap, so no threshold here is free of mistakes.',
        sym: '\\(x\\) is the measurement, \\(w\\) and \\(b\\) are the two numbers the model learned (<b>logistic regression</b>), \\(e\\) is about 2.718, \\(s\\) is the score and \\(t\\) the threshold. The four boxes have names: caught = true positive (TP), missed = false negative (FN), false alarm = false positive (FP), cleared = true negative (TN).',
        choose: 'the threshold t, with the slider or by dragging its line in the histogram',
        pick: () => { const r = at('A', 0.3, PI).r; return `Lower t catches more and raises more false alarms. At t = 0.3 the recall is ${f(r.tpr, 3)}, but ${f(r.fpr, 3)} of the good parts are flagged too. Which one is better depends on the next lesson.`; },
        good: 'changing the behavior of a finished model without training it again', bad: 'scores that overlap: t only trades one kind of mistake for the other',
        set: scn('thr', 1), watch: () => { const r = at('A', T0, PI).r; return `The scenario “Move the threshold” is open: Part A, model A. Recall is ${f(r.tpr, 3)}. Click the threshold line to read ${r.tp}/200 and ${r.fp}/200 in the Inspector, then drag it to the left, or click a version above. (The table counts 10,000 parts; the next lesson says how.)`; },
        note: 'The parts are made up. Model A was fitted to 400 other parts, half of them defective. The 400 parts here are held out.',
        ask: ['Would our missed part be caught at t = 0.4? At t = 0.3?', () => { const o = at('A', T0, PI).r, s = part().sA, say = t => { const r = at('A', t, PI).r; return `At ${f(t, 1)}: ${s >= t ? 'yes' : 'no'}, ${f(s, 3)} is ${s >= t ? 'above' : 'below'} it. ${r.tp - o.tp} more defective parts than at 0.5 are caught, and ${r.fp - o.fp} more good parts raise a false alarm.`; }; return `${say(0.4)} ${say(0.3)}`; }] },

      { id: 'cost', scn: ['cost'], short: 'Rare faults and cost', title: 'What is an alarm worth?', color: 'rose',
        def: 'The <b>precision</b> is the share of alarms that are real. It depends on the <b>prevalence</b>: how common the fault is where you use the model.',
        idea: 'The held-out parts were half defective. A real line may have 2 defective parts in 100. The same model with the same threshold then gives mostly false alarms.',
        sym: () => { const o = at('A', T0, RARE).o; return `\\(\\pi\\) is the prevalence. \\(C_{FN}\\) is the cost of a miss and \\(C_{FP}\\) the cost of a false alarm, in any unit. <b>F1</b> (a balance of precision and recall) is \\(2\\,\\text{TP}/(2\\,\\text{TP}+\\text{FP}+\\text{FN})\\), here ${f(o.f1, 3)}. The lab reweights the two groups; it assumes that good and defective parts still look the same.`; },
        choose: 'the prevalence π, the two costs, and then the threshold',
        pick: () => `Try the thresholds on validation data and take the cheapest (▼ in the lab). The rule ◇, \\(C_{FP}/(C_{FP}+C_{FN})\\) = ${f(A.ruleT(CFN, CFP), 3)}, is right only for scores that are true probabilities at your π (<b>calibrated</b>). These models learned from parts of which half were defective, so at ${pct(RARE, 0)} the rule is a bad choice: it costs ${int(1e4 * at('A', A.ruleT(CFN, CFP), RARE).o.cost)}.`,
        good: 'decisions where the two mistakes have different prices', bad: 'costs or a prevalence that you only guess: try several values',
        set: scn('cost', 1), watch: () => { const k = A.costs(parts().A, RARE, CFN, CFP); return `The scenario “Price of a miss” is open: Part A at π = ${pct(RARE, 0)}: precision ${f(at('A', T0, RARE).o.prec, 3)}. The line in the lower strip is the cost. Press “Go to the lowest cost” in the rail: ${int(1e4 * k.min)}. Then compare the rule and the corrected rule in the bar above.`; },
        note: 'The cheapest threshold is found on the same parts that measure its cost, so its cost is a little too good.',
        ask: ['A model that never raises an alarm: how accurate is it here?', () => { const k = A.costs(parts().A, RARE, CFN, CFP), o = at('A', T0, RARE).o; return `It is right for ${pct(1 - RARE, 0)} of the parts, and model A at t = 0.5 only for ${pct(o.acc)}. Even its cost is lower: ${int(1e4 * k.v[0])} against ${int(1e4 * o.cost)}. But it finds nothing. For rare faults, accuracy says little.`; }] },

      { id: 'roc', scn: ['views'], short: 'Compare two models', title: 'Comparing models at all thresholds', color: 'purple',
        def: 'The <b>receiver operating characteristic (ROC) curve</b> shows the recall and the false positive rate of a model at all thresholds. A better ranking gives a curve closer to the top left corner.',
        idea: 'Two models at one threshold are hard to compare, because their scores mean different things. So compare whole curves. Model A sees one measurement of a part, model B sees three.',
        sym: '\\(s_{+}\\) is the score of a random defective part and \\(s_{-}\\) of a random good one; \\(\\Pr\\) is the chance. Parts with equal scores (a tie) enter together, which can give a slanted step; our parts have no ties. \\(R_n\\) and \\(P_n\\) are recall and precision at the \\(n\\)-th threshold. The dashed line <b>no skill</b> is a model that guesses. The badges <b>A</b> and <b>B</b> have the same colors in the whole Part.',
        facts: [['AUC', '0.5: guessing. 1: all defective parts score above all good ones. It does not change with the prevalence.'], ['AP', 'changes with the prevalence. Use this view when the fault is rare and people must check the alarms.'], ['Good at', 'comparing rankings before you choose a threshold', 'g'], ['Struggles with', 'curves that cross: then look at the part of the curve you will use', 'b']],
        work: REAL, set: { m: 'B', sn: 'views', sv: 'tenth' }, run: 'Normal', watch: () => `The scenario “Two views of a model” is open. The threshold sweeps from high to low and draws both curves. At the end: AUC ${f(A.auc(parts().A), 3)} for A and ${f(A.auc(parts().B), 3)} for B. Click PR above the curve for the precision view, then “1 in 100” in the bar above: only this view reacts.`,
        ask: ['Can the model with the higher AUC be the worse choice?', () => 'Yes. The AUC counts all thresholds, also ones you would never use. If only 5 false alarms in 100 good parts are allowed, compare the recall at that point.'] },

      { id: 'rare', scn: ['rare'], short: 'Accuracy misleads', title: 'When accuracy misleads', color: 'orange', aspect: '4/3',
        def: '<b>Accuracy</b> is the share of all cases that are decided right. When one class is rare, it mostly says how common the other class is.',
        idea: 'Suppose 1 part in 100 is defective. Somebody sells you a machine that never raises an alarm. It is right 99 times out of 100, and it is useless.',
        film: () => [[(ctx, w, h, C) => { const s = Math.min((w - 20) / 20, (h - 16) / 5), x0 = (w - 20 * s) / 2, y0 = (h - 5 * s) / 2; range(100).forEach(i => PG.marker(ctx, x0 + (i % 20 + 0.5) * s, y0 + (Math.floor(i / 20) + 0.5) * s, s * (i === 47 ? 0.42 : 0.3), i === 47 ? 1 : 0, i === 47 ? C.orange : PG.rgba(C.teal, 0.45), i === 47 ? C.ink : null, 1.6)); }, '<b>100 parts</b>, one of them defective.'],
          [matrix(cells(0), 1), `<b>Never an alarm.</b> 10,000 parts: all ${int(cells(0)[1])} defective ones are missed. Accuracy ${N(pct(num('rare', 0).acc, 0))}.`],
          [matrix(cells(2), 2), `<b>Model B</b> finds ${int(cells(2)[0])} of the 100 and raises ${int(cells(2)[2])} false alarms. Accuracy ${N(pct(num('rare', 2).acc, 0))}.`],
          [(ctx, w, h, C) => { const c = parts().B, r = A.rates(c, T0), v = K.axes(ctx, w, h, C, { x0: 0, x1: 0.55, y0: 0.4, y1: 1 }, { x: 'share defective', y: 'accuracy', xt: [[0, '0'], [0.25, '25%'], [0.5, '50%']], yt: [[0.5, '.5'], [0.75, '.75'], [1, '1']] }); K.line(ctx, v, [[0, 1], [0.5, 0.5]], C.blue, 2.6); K.line(ctx, v, [[0, 1 - r.fpr], [0.5, (r.tpr + 1 - r.fpr) / 2]], C.green, 2.6, [7, 4]); label(ctx, C, 'model B', v.X(0.3), v.Y(0.9), { bold: true, color: C.green, halo: true }); label(ctx, C, 'never an alarm', v.X(0.05), v.Y(0.62), { bold: true, color: C.blue, halo: true }); }, 'The accuracy of both, against the share of defective parts. On the left, doing nothing wins.']],
        facts: () => [['First question', 'what accuracy does the most common answer get? Compare with that number, not with 50%', 'g'], ['Look at', 'recall (how many are found) and precision (how many alarms are real), or at the four counts'], ['Warning sign', 'a very high accuracy together with a rare class', 'b'], ['Accuracy is fine', 'when the classes are about equally common and both mistakes cost the same']],
        work: RARER, set: scn('rare', 0), watch: () => `The scenario “Accuracy misleads” is open. Accuracy ${pct(num('rare', 0).acc, 0)}, recall 0. Click model A and model B: the accuracy bar gets shorter while the recall bar grows.`,
        ask: ['Can you make a classifier with 100% recall just as easily?', () => 'Yes: raise an alarm for every part. Recall is 100% and precision equals the share of defective parts, here 1%. One number alone can always be fooled, so look at two.'] },

      { id: 'cv', scn: ['split'], short: 'Cross-validation', title: 'Cross-validation: every point gets a turn', color: 'teal',
        def: '<b>Cross-validation</b> splits the data into k parts, called <b>folds</b>. Each fold is held out once while the model is fitted to the others. The mean of the k losses estimates the error on new data.',
        idea: 'One small held-out set can be lucky or unlucky. With folds, all points help to fit and all points help to judge, and no point judges a curve that it helped to fit.',
        sym: '\\(L_f\\) is the loss on fold \\(f\\), \\(s\\) the standard deviation of the \\(k\\) losses (how much they scatter: add the squared distances from the mean, divide by \\(k-1\\), take the root), and \\(d\\) the degree. The <b>one-standard-error rule</b> (1-SE rule) takes the simplest degree whose mean is under the dashed line. In the lab, the dotted curve is the training error of fits to all points; gray curves are other shuffles.',
        choose: 'the number of folds k, and what you compare (here: degrees 0 to 10)',
        pick: () => { const p = A.picks(DB(), KF, 20, 1), c = A.DEGS.map(d => [d, p.filter(q => q === d).length]).filter(q => q[1]); return `k = 5 or 10 is common. k = n is <b>leave-one-out</b>: one point per fold, slow for large data. The shuffle matters too: in the lab’s shuffles 1 to 20 the lowest mean was at degree ${c.map(([d, n]) => `${d} (${n}×)`).join(', ')}.`; },
        good: 'small tables, where one validation set would be too small', bad: 'large networks (k trainings), and rows that belong together',
        work: LUCK, set: scn('split', 1), run: 'Slow', watch: () => `The scenario “One split is luck” is open. Each fold is held out once and adds a row to the table. Degree ${D3} on fold 1 has loss ${f(fits()[0][D3].score)}. At the end degree ${cv().best} has the lowest mean and the 1-SE rule takes degree ${cv().pick}. Then click “One split” above and press Reshuffle a few times.`,
        note: 'The folds share training points, so their losses are not independent and the standard error is only a rough guide.',
        ask: ['After choosing, which of the five curves do you use?', () => 'None of them. They were only there to judge the degree. Fit the chosen degree once more to all the points and use that curve.'] },

      { id: 'leak', scn: ['leak'], short: 'Leakage', title: 'Copied rows: a leak', color: 'rose', aspect: '4/3',
        def: 'A <b>data leak</b> gives the model information during fitting that it will not have on new cases. The test then looks better than the model is.',
        idea: 'You hold out a question for the exam, but a copy of it is in the homework. A good mark on that question proves nothing. In a table the copies can be equal rows, two photos of one person, or two readings of one machine.',
        film: () => [[twinPlane(1), `<b>Every row twice,</b> shuffled into ${KF} folds. Gold squares are held out in fold 1. If only one twin is held out, the other one trains.`],
          [winner(1), `<b>The winner with the leak.</b> Cross-validation says ${N(f(num('leak', 1).cv, 3))}. The true error is ${N(f(num('leak', 1).truth, 3))}.`],
          [twinPlane(2), '<b>The fix.</b> Both copies always go into the same fold. No held-out point has a twin among the others.'],
          [winner(2), `<b>The winner without the leak.</b> It says ${N(f(num('leak', 2).cv, 3))}; the true error is ${N(f(num('leak', 2).truth, 3))}.`]],
        facts: () => [['How to notice it', 'a result that is too good, or much better than in use. Search for equal and almost equal rows', 'b'], ['The fix', 'split by group (person, machine, day), never by row', 'g'], ['Not the fix', 'more folds. With leave-one-out every held-out row has its twin in training', 'b'], ['In this lab', '“Every row twice?” in the rail of Part B switches the copies on. The curve itself stays the same: only the judging changes']],
        work: TWINS, set: Object.assign(scn('leak', 1), { g: 7 }), watch: () => `The scenario “Copied rows” is open. The blue curve is what cross-validation says, the dashed red one the true error. In the left plot some gold squares have a green twin right beside them. Then click the fix in the bar above.`,
        ask: ['Every row was copied, so the folds hold twice as many rows. Does the fitted curve change?', () => 'No. Least squares with every point counted twice has the same best curve. That is why the true error of each degree stays the same: the leak damages the choice of the degree and the number you report.'] },

      { id: 'bias', scn: ['flex'], short: 'Bias and variance', title: 'Why the error curve is a U', color: 'gold',
        def: '<b>Bias</b> is the error that stays when you average the model over many training sets: it cannot bend to the truth. <b>Variance</b> is how much the model changes from one training set to the next.',
        idea: 'Imagine you could collect the training data again and again. A stiff model gives nearly the same wrong curve each time. A bendy one is right on average, but each single curve is far off somewhere.',
        sym: '\\(K\\) is the number of training sets (new draws, the same each time you open the lab), \\(\\hat f_k\\) the curve fitted to set \\(k\\) (here \\(k\\) counts sets, not folds), \\(\\bar f\\) the average of all the curves, and \\(f\\) the truth, \\(\\sin(2\\pi x)\\). \\(\\sigma\\) = 0.3 is the size of the noise. Its square, 0.09, stays with any model. The bias² is an estimate; the lab writes 0 when it comes out below 0. In the lab the purple bar “±1 SD” (standard deviation) is the spread of the curves at the chosen x.',
        choose: 'the degree, the number of points n and the noise σ',
        pick: () => { const T_ = A.DEGS.map(bvS); return `Too stiff (here degree 0 to 2): the bias is large. The variance grows with the degree: ${f(T_[3].variance, 3)} at degree 3, ${f(T_[10].variance, 3)} at degree 10. Take the lowest sum.`; },
        good: 'understanding what to change: a bendier model against bias, more data or a brake against variance', bad: 'real data: without the truth you cannot split the error like this',
        work: WILD, set: Object.assign(scn('flex', 0), { x: XJ }), watch: () => `The scenario “Bias and variance” is open: ${SETS} straight lines, each from its own training set. The lower chart splits the error along x; the line marks x = 0.25. Click “Too bendy: 10” above and watch the purple part. Run adds more sets, so the numbers move a little.`,
        ask: ['Training and held-out error are both high. More data or a bendier model?', () => `A bendier model, unless the data are only very noisy. Both high points to bias, and more data does not remove it. A low training error with a high held-out error points to variance: more data or a simpler model often helps. An unlucky split can look the same, so check other splits first.`] },

      { id: 'net', scn: ['net'], short: 'Stop overfitting', title: 'A network that stops in time', color: 'green', aspect: '6/5',
        def: '<b>Regularization</b> is anything that holds a model back from learning its training points by heart. <b>Early stopping</b> is one way: stop training when the validation loss no longer gets better.',
        idea: () => `Part C trains two copies of a small network from the same start. It separates two classes of points, circles and squares. Network A trains all ${int(A.MAXIT)} steps. Network B may use early stopping, dropout and weight decay. In its pictures the marks are the training points. The background is the predicted class, stronger where the network is surer; on the border line both classes get 50%.`,
        sym: () => `A network is a formula with many adjustable numbers, the weights \\(w\\); each training step nudges them to lower the loss. \\(\\eta\\) is the learning rate, ${A.LR}, and <b>Adam</b> a common rule for the nudges. \\(\\hat p(\\text{right class})\\) is the chance the network gives to the true class and \\(\\log\\) the natural logarithm; the lab counts a chance below 10⁻¹² as 10⁻¹², so the loss stays finite. The plotted loss is the mean over all points. The network has two hidden layers of ${A.H} units: ${3 * A.H + (A.H + 1) * A.H + A.H + 1} learned numbers for 60 points.`,
        choose: 'the brakes of network B: dropout rate p, weight decay λ, early stopping and its patience',
        pick: () => { const E = [1, 2].map(s => net(s, 'es').best); return `Compare the brakes on validation loss, not on test loss. Early stopping is a good first try: it costs no extra training. Its validation loss, ${E.map(v => f(v, 3)).join(' and ')} on the two point sets, is the lowest of the four finished networks.`; },
        good: 'networks with many more weights than they need', bad: 'a model that is too small already: a brake makes it worse',
        table: { rows: [['1', 'Point set 1'], ['2', 'Point set 2']], cols: Object.keys(KIND).map(k => [k, KIND[k][0], KIND[k][1]]), metric: 'test loss', draw: (s, k) => regions(+s, k), score: (s, k) => test(+s, k).loss, show: v => f(v, 3), hi: (v, s) => v <= Math.min(...Object.keys(KIND).map(k => test(+s, k).loss)) + 1e-12,
          set: (s, k) => Object.assign({ p: 'C' }, set1[k], +s > 1 ? { sc: +s } : {}), watch: (s, k) => (k === 'plain' ? `Point set ${s} with no brake at all: networks A and B are the same.` : `Point set ${s}. Network A is plain, B uses ${{ drop: `dropout ${RATE}`, wd: `weight decay ${WD}`, es: 'early stopping' }[k]}. When training ends, the table in the rail shows a test loss of ${f(test(+s, k).loss, 3)} for B and ${f(test(+s, 'plain').loss, 3)} for A.`),
          note: 'Point set 2 is a second draw of points. The numbers: the loss on 2,000 test points after training with one brake at a time; lower is better. This is a look, not a choice: the lab shows test results all the time, but in real work you look once, after all choices. Click a picture to open it.' },
        work: BRAKES, set: scn('net', 0), run: 'Slow', watch: () => { const E = net(1, 'es'); return `The scenario “Stop overfitting” is open. Solid lines: validation loss. A (blue) turns up while its dotted training loss falls. B stops at step ${E.it} and goes back to ${E.bestIt}. At the end compare the test loss: ${f(test(1, 'plain').loss, 3)} for A, ${f(test(1, 'es').loss, 3)} for B. The bar above opens the other brakes.`; },
        ask: ['Is the validation loss of the best step a fair number to report?', () => `Not quite. The validation points chose the step, so their loss is a little too good for it. The 2,000 test points did not choose the step: here the test loss of B is ${f(test(1, 'es').loss, 3)}. It stays a fair number only if you do not use it to choose the brake either.`] },

      { id: 'plan', short: 'Make a plan', title: 'Which plan for which data?', color: 'slate',
        def: 'An <b>evaluation plan</b> says, before you start, which data fits the model, which data chooses, and which data gives the final number.',
        idea: 'The splits must copy the way the model will be used. If it will meet new machines, test on machines it has not seen. If it will predict tomorrow, test on later days.',
        sym: `\\(\\text{CV}(d)\\) is the cross-validated error of degree \\(d\\), \\(L_f\\) the loss on fold \\(f\\). \\(\\hat f\\) is the fitted curve and \\(f\\) the truth: square their distance and take the mean over x. \\(\\sigma^2\\) = ${f(SG * SG)} is the noise in every new measurement. Lesson 8 gave degree 3 an error of 0.110; that was the average over 60 training sets, this is one set. With real data you do not know the truth, so you measure this error on the test rows.`,
        how: ['<b>Leak: copies and groups.</b> The same person, machine or photo is on both sides of a split. <b>Spot it:</b> search for equal rows and count the groups in each fold (lesson 7).', '<b>Leak: preparing before splitting.</b> Means, scales or chosen columns were computed from all rows. <b>Spot it:</b> the test rows were touched before the last step.', '<b>Leak: a column from the future.</b> A repair code that is written after the fault. <b>Spot it:</b> a result that is too good, and one column that explains almost all of it.'],
        tree: { q: 'Do rows belong together, or follow each other in time?', ways: [
          ['No', 'How many rows?', [['A few hundred or fewer', 'folds + test set', 'teal'], ['Many thousands', 'three fixed sets', 'blue'], ['One class is rare', 'same share in each', 'rose']]],
          ['Yes', 'What ties them?', [['Same person or machine', 'groups stay whole', 'purple'], ['Time', 'test on later rows', 'orange']]]] },
        own: '<b>Trying many settings?</b> Do all of it with the folds or the validation set. If you want to compare whole methods, put a second set of folds around the first one (<b>nested cross-validation</b>, not in this lab). <b>Your own scores:</b> in Part A press “Your data…” and load a table with a 0 or 1 label and a score. It stays in your browser. With few cases, a difference of one or two points of accuracy is often luck.',
        set: { p: 'B', te: 1 }, watch: () => `The dashed red line is now the true test error, known because the data are made up. It is lowest at degree ${truth().reduce((b, v, d, a) => (v.test < a[b].test ? d : b), 0)}. Press Reshuffle and New data set: how often does cross-validation find a good degree?`,
        ask: ['The test result is disappointing. May you change the model and test again?', () => 'You may, but then the test set has helped to choose, and its next result is probably too good. It has become a validation set. For an honest number you need new test data.'] }
    ],
    words: [['leak', 'information that reaches the model while it is fitted but is missing on new cases'], ['balanced accuracy', 'the mean of the share right among the positives and among the negatives'], ['case', 'one row of data: a part, a machine, a point'], ['label', 'the true answer for a case; positive (1) is the class you look for'], ['held out', 'kept away from fitting'], ['score', 'a number a model gives; higher means more likely positive'], ['alarm', 'the decision “positive”: the score is at or above the threshold'], ['recall', 'the share of the positives that are caught; also true positive rate or TPR'], ['false positive rate (FPR)', 'the share of the negatives that raise an alarm'], ['precision', 'the share of the alarms that are real; undefined when there are none'], ['F1', 'the harmonic mean of precision and recall'], ['accuracy', 'the share of all cases that are decided right'], ['prevalence π', 'the share of positive cases where the model is used'], ['expected cost', 'the average price of the mistakes, here per 10,000 cases'], ['▼ and ◇', 'the cheapest threshold on these cases, and the rule for calibrated scores'], ['calibrated', 'of the cases with score 0.8, about 80% are positive'], ['bin', 'one bar of a histogram: the cases whose scores fall into the same narrow range'], ['tie', 'two cases with the same score; no threshold can separate them'], ['ROC curve', 'recall against false positive rate at all thresholds'], ['PR curve', 'precision against recall at all thresholds'], ['AUC', 'the area under the ROC curve'], ['AP', 'average precision: the area under the PR curve, added up in steps'], ['no skill', 'what random guessing would give'], ['polynomial degree', 'the highest power of x in the curve; a higher degree bends more'], ['loss', 'the price for errors; lower is better. Part B: mean squared error. Part C: cross-entropy'], ['cross-entropy', 'the mean of minus the logarithm of the chance given to the right class'], ['fold', 'one of the k parts in cross-validation'], ['standard error (SE)', 'how far a mean may be off by chance, roughly'], ['Reshuffle', 'the same points, cut into new folds'], ['noise σ', 'the random part of the data that no model can predict'], ['𝔼 and Var', 'the average over many random draws, and the variance over them'], ['weights and biases', 'the learned numbers of a network; a bias here is a number added to a sum, not the bias of lesson 6'], ['avoidable part','the error without the noise: bias² + variance'], ['network', 'layers of units; each adds up weighted inputs'], ['hidden unit', 'one unit between input and output'], ['ReLU', 'rectified linear unit: negative sums become 0'], ['sigmoid', 'the S-shaped function that turns a number into a chance'], ['dropout', 'switching random units off while training'], ['weight decay λ', 'pulling all weights a little toward 0 in each step'], ['patience', 'how long early stopping waits for a better check'], ['generalization gap', 'validation loss minus training loss'], ['length of all weights', 'the square root of the sum of their squares; small means a smooth network']]
  };
  T.lessons.forEach(l => { if (STEPS[l.id]) l.steps = STEPS[l.id]; });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = [parts, part, draws, fits, cv, truth, luck, twins].concat([15, 30, 45, 60].map(n => () => BV(n)), () => A.DEGS.forEach(bvS), () => [1, D10].forEach(bvX),
    [1, 2].flatMap(s => Object.keys(KIND).flatMap(k => [300, 600, 900, 1200, 1500].map(it => () => net(s, k, it)).concat(() => test(s, k)))), [REAL, LUCK, WILD, BRAKES, TWINS, RARER, () => [0, 1, 2].forEach(i => num('leak', i)), () => T.lessons.forEach(l => l.film && l.film())], Object.keys(STEPS).map(k => () => STEPS[k]()));
  T._check = { scn, num, RARER, STEPS, REAL, LUCK, WILD, BRAKES, TWINS, luck, draws, twins, cv, truth, bvS, bvX, net, test, part };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).evaluate = T;
})();
