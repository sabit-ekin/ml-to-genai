/* The tutorial of the Explainability lab: the content only (tutorial.js lays it out). It teaches how to explain a trained
   model from zero, so the lab can be used without the notes. Every picture and every number is computed here with
   explain-algo.js, on the same table, shuffles, background rows and samples as the lab, so the tutorial and the lab agree.
   Test row 2 (index 1) is followed through the lessons about the methods; the lessons that belong to a scenario use its own
   settings and rows, through A.measure. */
(function () {
  'use strict';
  const K = PG.tut, M = window.PGM, A = window.PGA.explain, { f, N, W, same, rd } = K, once = K.memo();
  const f1 = v => f(v, 1), f2 = v => f(v, 2), f3 = v => f(v, 3), par = (v, d) => K.par(v, d == null ? 2 : d), sg = v => (v >= 0 ? '+' : '') + f2(v);
  const Q = 1, ROW = Q + 1, NREP = 20, NBG = 60, NS = 300, PSEED = 11, BSEED = 17, LSEED = 23, GI = 22;   // seeds and sizes as in explain.js; GI: the followed grid value
  const X3 = ['x₁', 'x₂', 'x₃'];

  /* ---------- the runs ---------- */
  const key = o => (o && o.copy ? 'c' : '') + (o && o.leak ? 'l' : '');
  const lab = (kind, o) => once(['lab', kind, key(o)].join(), () => { const D = A.makeData(o || {}), m = A.model(kind, D, { k: 10 }); m.train(1e9); return { D, m, P: A.permIdx(D.Xte.length, NREP, PSEED), BG: A.background(D.Xtr, NBG, BSEED) }; });
  // the importance over the lab's 20 shuffles, in four parts of five (k-nearest neighbors is slow)
  const part = (kind, o, p) => once(['pi', kind, key(o), p].join(), () => { const L = lab(kind, o); return A.permImportance(L.m, L.D.Xte, L.D.yte, L.P.slice(5 * p, 5 * p + 5)); });
  const imp = (kind, o) => once(['imp', kind, key(o)].join(), () => { const q = [0, 1, 2, 3].map(p => part(kind, o, p)), all = q[0].imp.map((_, j) => q.flatMap(s => s.imp[j])); return { base: q[0].base, imp: all, mean: all.map(M.mean) }; });
  const r2 = (kind, o) => once(['r2', kind, key(o)].join(), () => { const L = lab(kind, o); return A.r2(L.m, L.D.Xte, L.D.yte); });
  const shap = kind => once('shap' + kind, () => { const L = lab(kind === 'rule' ? 'boost' : kind); return A.shapley(kind === 'rule' ? { predict: A.truth } : L.m, L.D.Xte[Q], L.BG); });
  const pdOf = kind => once('pd' + kind, () => { const L = lab(kind), grid = A.pdGrid(L.D.Xte, 1, 25); return A.pd(L.m, L.D.Xte, 1, grid); });
  const draws = s => once('U' + s, () => A.limeDraw(NS, 3, s));
  const lime = (kind, width, seed) => once(['lime', kind, width, seed].join(), () => { const L = lab(kind); return A.lime(L.m, L.D.Xte[Q], L.D, { U: draws(seed || LSEED), width: width || WID }); });
  const WID = +A.kernelWidth(3).toPrecision(2);   // the lab's default kernel width for three features
  // the scenarios of the lab: all settings of version i, its numbers (A.measure), its table and model, its link
  const sf = (k, i) => A.full(A.scenarioSet(A.scenario(k), i)), sm = (k, i) => A.measure(k, sf(k, i)), sw = (k, i) => A.world(sf(k, i));
  const im = (k, i) => { const p = A.importance(sf(k, i)); return { base: p.base, imp: p.imp, mean: p.mean }; };
  const scn = (k, i, more) => Object.assign({ sn: k, sv: A.scenario(k).variants[i].key }, A.scenarioSet(A.scenario(k), i), more || {});
  const allPhi = () => once('allphi', () => { const L = lab('boost'); return L.D.Xte.map(x => A.shapley(L.m, x, L.BG).phi); });
  // x3 over five tables of the lab (New table)
  const FIVE = i => once('five' + i, () => [0, 1, 2, 3, 4].map(ds => A.importance(Object.assign(sf('train', i), { ds })).mean[2]));
  const T0 = () => lab('boost'), shuf = () => once('one', () => { const L = T0(); return A.shuffleOnce(L.m, L.D.Xte, L.D.yte, 0, L.P[0]); });
  const before = () => once('pred', () => { const L = T0(); return L.m.predictAll(L.D.Xte); });

  /* ---------- drawing ---------- */
  const T = (ctx, s, x, y, C, o) => PG.text(ctx, s, x, y, Object.assign({ C, size: 12 }, o || {}));
  const spot = (ctx, x, y, r, col) => { ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = col; ctx.fill(); };
  const line = (ctx, x0, y0, x1, y1, col, lw, dash) => { ctx.beginPath(); ctx.setLineDash(dash || []); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.strokeStyle = col; ctx.lineWidth = lw || 1.5; ctx.stroke(); ctx.setLineDash([]); };
  const ringAt = (ctx, x, y, C, r) => { ctx.beginPath(); ctx.arc(x, y, r || 7, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.4; ctx.stroke(); };
  // truth across, prediction up; the diagonal is perfect. The followed row is ringed and its error is the thick line.
  const YB = { x0: -13, x1: 13, y0: -13, y1: 13 }, TICK = [[-10, '−10'], [0, '0'], [10, '10']];
  const fitPic = pred => (ctx, w, h, C) => {
    const y = T0().D.yte, p = pred(), v = K.axes(ctx, w, h, C, YB, { x: 'true y', y: 'prediction', yt: TICK });
    K.seg(ctx, v, [-13, -13], [13, 13], C.ink2, 1.3, [5, 4]);
    y.forEach((t, i) => spot(ctx, v.X(t), v.Y(p[i]), 2.4, PG.rgba(C.teal, 0.6)));
    K.seg(ctx, v, [y[Q], p[Q]], [y[Q], y[Q]], C.rose, 3); spot(ctx, v.X(y[Q]), v.Y(p[Q]), 3.4, C.teal); ringAt(ctx, v.X(y[Q]), v.Y(p[Q]), C);
    T(ctx, `row ${ROW}`, v.X(y[Q]) - 11, v.Y(p[Q]) - 11, C, { bold: true, halo: true, align: 'right' });
  };
  // importance bars with one dot per shuffle under each bar, as in the lab
  const impPic = (get, o) => (ctx, w, h, C) => {
    const I = get(), n = I.mean.length, nm = o.names, x0 = o.nw || 30, x1 = w - 46, max = o.max || Math.max(...I.imp.flat()) * 1.03, rh = Math.min(62, (h - 14) / n), y0 = (h - rh * n) / 2, S = v => x0 + (x1 - x0) * v / max;   // a negative rise lies left of the line
    line(ctx, x0, y0, x0, y0 + rh * n, C.ink2, 1.2);
    I.mean.forEach((v, j) => {
      const y = y0 + j * rh, bh = rh * 0.42, hot = o.hot && o.hot.includes(j);
      ctx.fillStyle = PG.rgba(hot ? C.rose : C.teal, 0.85); { const bw = Math.max(1.5, Math.abs(S(v) - x0)); ctx.fillRect(v < 0 ? x0 - bw : x0, y + rh * 0.12, bw, bh); }
      if (o.dots !== false) I.imp[j].forEach((t, r) => spot(ctx, S(t), y + rh * 0.12 + bh + 6 + (r * 7) % 5, 1.9, C.ink2));
      T(ctx, nm[j], x0 - 5, y + rh * 0.12 + bh / 2, C, { bold: true, align: 'right' }); T(ctx, f2(v), w - 5, y + rh * 0.12 + bh / 2, C, { mono: true, align: 'right', size: 11.5, bold: true });
    });
  };
  // from the average prediction, one share per feature, to the prediction
  const fallPic = () => (ctx, w, h, C) => {
    const S = shap('boost'), rows = 5, rh = (h - 12) / rows, x0 = 62, x1 = w - 48, lo = -2.6, hi = 0.25, X = v => x0 + (x1 - x0) * (v - lo) / (hi - lo);
    let c = S.base; const end = (k, name, v) => { const y = 6 + (k + 0.5) * rh; line(ctx, X(v), 6, X(v), h - 6, C.line, 1, [3, 3]); spot(ctx, X(v), y, 5, C.ink); T(ctx, name, x0 - 8, y, C, { bold: true, align: 'right' }); T(ctx, f2(v), w - 5, y, C, { mono: true, bold: true, size: 11.5, align: 'right' }); };
    end(0, 'average', S.base); end(4, `row ${ROW}`, S.fx);
    S.phi.forEach((p, j) => {
      const y = 6 + (j + 1.5) * rh, a = X(Math.min(c, c + p)), b = X(Math.max(c, c + p)), bh = rh * 0.46;
      ctx.fillStyle = PG.rgba(C.blue, p < 0 ? 0.16 : 0.85); ctx.fillRect(a, y - bh / 2, Math.max(1.5, b - a), bh);
      if (p < 0) { ctx.setLineDash([4, 3]); ctx.strokeStyle = C.blue; ctx.lineWidth = 1.6; ctx.strokeRect(a, y - bh / 2, b - a, bh); ctx.setLineDash([]); }
      line(ctx, X(c + p), y + bh / 2, X(c + p), y + rh - bh / 2, C.ink2, 1, [2, 2]);
      T(ctx, X3[j], x0 - 8, y, C, { align: 'right' }); T(ctx, sg(p), w - 5, y, C, { mono: true, size: 11.5, align: 'right', color: C.blue, bold: true }); c += p;
    });
  };
  const sampleBox = { x0: -3.6, x1: 3.6, y0: -3.6, y1: 3.6 };
  // the samples of LIME in the plane of x₁ and x₂: a circle for an answer of 0 or more, a square for a negative one
  const samplePic = weigh => (ctx, w, h, C) => {
    const L = lime('boost'), x = T0().D.Xte[Q], ab = near(), v = K.axes(ctx, w, h, C, sampleBox, { x: 'x₁', y: 'x₂' });
    L.Zs.forEach((z, i) => { ctx.globalAlpha = weigh ? 0.12 + 0.75 * L.w[i] : 0.6; PG.marker(ctx, v.X(z[0]), v.Y(z[1]), weigh ? 1.4 + 4 * L.w[i] : 2.9, L.ys[i] < 0 ? 1 : 0, weigh ? C.purple : L.ys[i] < 0 ? C.orange : C.blue); }); ctx.globalAlpha = 1;
    ab.forEach((i, t) => { const z = L.Zs[i]; if (weigh) K.seg(ctx, v, x, z, C.ink, 1.4, [4, 3]); spot(ctx, v.X(z[0]), v.Y(z[1]), 3.6, C.ink); K.tag(ctx, v, 'ab'[t], z, C, 7, -9); });
    PG.marker(ctx, v.X(x[0]), v.Y(x[1]), 6, 2, C.gold, C.ink, 1.8); T(ctx, `row ${ROW}`, v.X(x[0]) - 6, v.Y(x[1]) + 16, C, { bold: true, halo: true, align: 'center' });
  };
  // one near and one far sample whose rounded distances give the rounded weights on the page
  const near = () => once('near', () => {
    const L = lime('boost'), x = T0().D.Xte[Q], wt = d => Math.sqrt(Math.exp(-d * d / (WID * WID))), ok = i => same(wt(rd(L.dist[i], 2)), L.w[i], 2) && Math.abs(L.Zs[i][0]) < 3 && Math.abs(L.Zs[i][1]) < 3 && Math.hypot(L.Zs[i][0] - x[0], L.Zs[i][1] - x[1]) > 0.6;
    return [K.pickBest(NS, ok, i => Math.abs(L.dist[i] - 0.9)), K.pickBest(NS, ok, i => Math.abs(L.dist[i] - 2.8) + (L.Zs[i][0] < 0.5 ? 9 : 0))];
  });

  /* ---------- the lessons, step by step ---------- */
  const STEPS = {
    start() {
      const { D } = T0(), x = D.Xte[Q], y = D.yte[Q], S = shap('boost'), I = imp('boost'), r = rd(3 * rd(x[0], 2) + 2 * rd(x[0], 2) * rd(x[1], 2), 2);
      return { ok: same(r, A.truth(x), 2) && same(S.fx, before()[Q], 9), list: [
        { t: 'Table', d: 'Three features and a number y to predict.', alt: 'The first eight test rows', tex: 'y=3x_1+2x_1x_2+\\varepsilon',
          draw: `<p><b>The first eight test rows</b></p><table><tr><th>row</th>${X3.map(s => `<th class="r">${s}</th>`).join('')}<th class="r">y</th></tr>${[0, 1, 2, 3, 4, 5, 6, 7].map(i => `<tr${i === Q ? ' class="on"' : ''}><td>${i + 1}</td>${D.Xte[i].map(v => `<td class="r">${f1(v)}</td>`).join('')}<td class="r">${f1(D.yte[i])}</td></tr>`).join('')}</table>`,
          n: ['We made this table, so we know its rule. x₂ acts only through x₁, and x₃ plays no part.', `Row ${ROW}: ${W(`3 · (${f2(x[0])}) + 2 · (${f2(x[0])}) · (${f2(x[1])}) = ${f2(r)}`)}. With the noise ε, y is ${N(f2(y))}.`] },
        { t: 'Train', d: `The model learns from ${D.Xtr.length} rows. ${D.Xte.length} other rows are held out to test it.`, alt: 'Prediction against true value for the test rows, with row 2 ringed', tex: 'f(x)\\approx y', draw: fitPic(before),
          n: [`On the dashed line, prediction and truth are equal. Test R² (the coefficient of determination) is ${N(f3(r2('boost')))}. A perfect model has 1.`, `Row ${ROW} (ringed): the model says ${N(f2(S.fx))}.`] },
        { t: 'Global question', d: 'What does the whole model rely on?', alt: 'Importance bars: x1 long, x2 shorter, x3 near zero', rule: 'Spoil one column.<br>How much worse does it get?', draw: impPic(() => imp('boost'), { names: X3 }),
          n: [`x₁ counts most (${N(f2(I.mean[0]))}), then x₂ (${N(f2(I.mean[1]))}). x₃ is near zero. This fits the rule.`, 'Lessons 2 to 6 show how.'] },
        { t: 'Local question', d: `Why this answer for row ${ROW}?`, alt: 'From the average prediction to the prediction of row 2 in three shares', rule: 'average + one share per feature = prediction', draw: fallPic(),
          n: [`x₁ pulls the answer down by ${N(f2(-S.phi[0]))}, and x₂ gives back ${N(f2(S.phi[1]))}.`, 'Lessons 7 to 10 show how.'] }] };
    },
    perm() {
      const { D, P } = T0(), o = shuf(), I = imp('boost'), y = D.yte[Q], a = o.before[Q], b = o.after[Q], from = P[0][Q] + 1, err = (p, q) => rd(rd(p, 1) - rd(q, 1), 1), v = I.imp[0];
      return { ok: same(err(a, y), a - y, 1) && same(err(b, y), b - y, 1) && same(rd(o.shuf, 3) - rd(o.base, 3), o.imp, 3) && same(o.imp, v[0], 9) && same(o.base, I.base, 9),
        lo: Math.min(...v), hi: Math.max(...v), loop: { from: 2, to: 3, ask: `Fewer than ${NREP} shuffles so far?`, back: 'Yes: shuffle again', on: 'no' }, list: [
        { t: 'Measure the error', d: 'Predict all test rows with the real values.', alt: 'Prediction against truth, close to the diagonal', tex: '\\mathrm{MSE}=\\frac1m\\sum_{i}\\bigl(f(x_i)-y_i\\bigr)^2', draw: fitPic(before),
          n: [`Row ${ROW} is off by ${W(`${f1(a)} − (${f1(y)}) = ${f1(a - y)}`)}.`, `Square this for all ${D.Xte.length} rows and average. This mean squared error (MSE) is ${N(f3(o.base))}.`] },
        { t: 'Shuffle one column', d: 'Mix up x₁. Everything else stays.', alt: 'y against x1 before and after the shuffle: the pattern is gone', tex: 'x_{ij}\\ \\leftarrow\\ x_{\\pi(i)\\,j}',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -3.2, x1: 3.2, y0: -13, y1: 13 }, { x: 'x₁', y: 'y', yt: TICK }); D.Xte.forEach((x, i) => { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(D.yte[i]), 2.6, 0, 7); ctx.strokeStyle = PG.rgba(C.ink2, 0.55); ctx.lineWidth = 1.1; ctx.stroke(); spot(ctx, v.X(o.Xs[i][0]), v.Y(D.yte[i]), 2.4, PG.rgba(C.teal, 0.75)); }); const Y = v.Y(y); PG.arrow(ctx, v.X(D.Xte[Q][0]), Y, v.X(o.Xs[Q][0]) - 6, Y, { color: C.ink, lw: 2.4 }); ringAt(ctx, v.X(o.Xs[Q][0]), Y, C); T(ctx, '○ before', v.X(-3.1), v.Y(11.3), C, { halo: true }); T(ctx, '● after', v.X(3.1), v.Y(-11.3), C, { halo: true, color: C.teal, bold: true, align: 'right' }); },
          n: [`Row ${ROW} gets the x₁ of row ${from}: ${N(f2(D.Xte[Q][0]))} becomes ${N(f2(o.Xs[Q][0]))}. Its y stays.`, 'Before, y rose with x₁. Now the link is gone.'] },
        { t: 'Measure again', d: 'Same model, spoiled column. How much worse?', alt: 'Prediction against truth after the shuffle: far from the diagonal', tex: '\\mathrm{MSE}_{\\text{shuffled}}-\\mathrm{MSE}', draw: fitPic(() => shuf().after),
          n: [`Row ${ROW} is now off by ${W(`${f1(b)} − (${f1(y)}) = ${f1(b - y)}`)}, the thick line.`, `All rows: ${W(`${f3(o.shuf)} − ${f3(o.base)} = ${f3(o.imp)}`)}. This is the rise from one shuffle.`] },
        { t: 'Average', d: 'The mean rise is the importance.', alt: 'Importance bars with one dot per shuffle', tex: 'I_j=\\frac1R\\sum_{r=1}^{R}\\bigl(\\mathrm{MSE}_j^{(r)}-\\mathrm{MSE}\\bigr)', draw: impPic(() => imp('boost'), { names: X3 }),
          n: [`After ${NREP} shuffles of each column: x₁ ${N(f2(I.mean[0]))}, x₂ ${N(f2(I.mean[1]))}, x₃ ${N(f2(I.mean[2]))}.`, 'Each dot is one shuffle. Below 0 means that shuffling x₃ made the test error a little smaller. So x₃ does not help the model here.'] }] };
    },
    pd() {
      const { D } = T0(), R = pdOf('boost'), z = R.grid[GI], c = R.ice.map(q => q[GI]), p = before(), four = [0, 1, 2, 3], m4 = M.mean(four.map(i => c[i])), end = q => q[q.length - 1] - q[0], up = R.ice.filter((_, i) => D.Xte[i][0] > 0), dn = R.ice.filter((_, i) => D.Xte[i][0] <= 0), U = M.mean(up.map(end)), V = M.mean(dn.map(end)), x2 = D.Xte.map(x => x[1]);
      const side = (i, C) => (D.Xte[i][0] > 0 ? C.teal : C.rose);
      return { ok: same(four.reduce((s, i) => s + rd(c[i], 2), 0) / 4, m4, 2) && same((up.length * rd(U, 2) + dn.length * rd(V, 2)) / 100, end(R.pd), 2) && x2.filter(t => t >= R.grid[0] && t <= R.grid[24]).length === 90, U, V, fall: end(R.pd),
        loop: { from: 1, to: 3, ask: 'Is a value of the grid left?', back: 'Yes: take the next one', on: 'no' }, list: [
        { t: 'Pick a value', d: 'Choose a value z for x₂ from a grid.', alt: 'How often each value of x2 occurs, with the grid and the chosen value', tex: 'z\\in\\{z_1,\\,\\dots,\\,z_{25}\\}',
          draw: (ctx, w, h, C) => { const n = 13, bin = new Array(n).fill(0), lo = -3.25, st = 0.5; x2.forEach(t => bin[Math.max(0, Math.min(n - 1, Math.floor((t - lo) / st)))]++); const top = Math.max(...bin), v = K.axes(ctx, w, h, C, { x0: lo, x1: lo + n * st, y0: 0, y1: top * 1.25 }, { x: 'x₂', y: 'rows' }); bin.forEach((b, i) => { ctx.fillStyle = PG.rgba(C.slate, 0.35); ctx.fillRect(v.X(lo + i * st) + 1, v.Y(b), st * v.sx - 2, v.Y(0) - v.Y(b)); }); R.grid.forEach(g => line(ctx, v.X(g), v.Y(0), v.X(g), v.Y(0) - 8, C.orange, 1.4)); line(ctx, v.X(z), v.Y(0), v.X(z), v.Y(top * 1.05), C.orange, 3); T(ctx, `z = ${f2(z)}`, v.X(z), v.Y(top * 1.16), C, { bold: true, align: 'center' }); },
          n: [`25 values from ${N(f2(R.grid[0]))} to ${N(f2(R.grid[24]))}. The middle 90% of the test rows lie there.`, `We take number ${GI + 1}: ${N(`z = ${f2(z)}`)}.`] },
        { t: 'Set it in every row', d: 'Overwrite x₂ with z. Keep the other features.', alt: 'Four rows move to the same value of x2 and get new predictions', tex: 'f\\bigl(z,\\ x^{(i)}_{-j}\\bigr)',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -2.1, x1: 2.3, y0: -9, y1: 7 }, { x: 'x₂', y: 'prediction', yt: [[-5, '−5'], [0, '0'], [5, '5']] }); line(ctx, v.X(z), v.Y(-9), v.X(z), v.Y(7), C.orange, 1.6, [5, 4]); four.forEach(i => { const on = i === Q; PG.arrow(ctx, v.X(x2[i]), v.Y(p[i]), v.X(z) - 5, v.Y(c[i]), { color: on ? C.ink : side(i, C), lw: on ? 2.6 : 1.6 }); PG.marker(ctx, v.X(x2[i]), v.Y(p[i]), 3.6, D.Xte[i][0] > 0 ? 0 : 1, side(i, C)); PG.marker(ctx, v.X(z), v.Y(c[i]), 3.6, D.Xte[i][0] > 0 ? 0 : 1, side(i, C)); T(ctx, String(i + 1), v.X(z) + 9, v.Y(c[i]) + (i === 0 || i === 3 ? 6 : -6), C, { bold: true }); }); },
          n: [`Row ${ROW}: x₂ goes from ${N(f2(x2[Q]))} to ${N(f2(z))}, and the prediction from ${N(f2(p[Q]))} to ${N(f2(c[Q]))}.`, `Row 1 goes the other way: ${N(f2(p[0]))} to ${N(f2(c[0]))}.`] },
        { t: 'Average', d: 'The mean prediction is one point of the curve.', alt: 'The predictions of all 100 rows with x2 set to z, and their mean', tex: '\\mathrm{PD}_j(z)=\\frac1m\\sum_{i=1}^{m}f\\bigl(z,\\,x^{(i)}_{-j}\\bigr)',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 101, y0: -15, y1: 15 }, { x: 'row 1 to 100', y: 'prediction', yt: TICK }); c.forEach((q, i) => { ctx.globalAlpha = 0.75; PG.marker(ctx, v.X(i + 1), v.Y(q), 2.4, D.Xte[i][0] > 0 ? 0 : 1, side(i, C)); ctx.globalAlpha = 1; }); K.seg(ctx, v, [0, R.pd[GI]], [101, R.pd[GI]], C.orange, 3.2); ringAt(ctx, v.X(ROW), v.Y(c[Q]), C, 6); T(ctx, 'x₁ above 0', v.X(98), v.Y(13.2), C, { bold: true, align: 'right', color: C.teal, halo: true }); T(ctx, 'x₁ below 0', v.X(98), v.Y(-13), C, { bold: true, align: 'right', color: C.rose, halo: true }); },
          n: [`Rows 1 to 4 only: ${W(`(${f2(c[0])} − ${f2(-c[1])} + ${f2(c[2])} − ${f2(-c[3])}) / 4 = ${f2(m4)}`)}`, `All ${c.length} rows: ${N(`PD(${f2(z)}) = ${f3(R.pd[GI])}`)}, the thick line.`] },
        { t: 'Read the curves', d: 'Thick: the average. Thin: one ICE curve per row.', alt: 'Thin curves that rise for x1 above 0 and fall for x1 below 0, and a thick average that hardly moves', tex: '\\mathrm{ICE}_i(z)=f\\bigl(z,\\ x^{(i)}_{-j}\\bigr)',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: R.grid[0], x1: R.grid[24], y0: -15, y1: 15 }, { x: 'x₂', y: 'prediction', yt: TICK }); R.ice.forEach((q, i) => K.line(ctx, v, q.map((t, g) => [R.grid[g], t]), PG.rgba(side(i, C), 0.35), 1)); K.line(ctx, v, R.ice[Q].map((t, g) => [R.grid[g], t]), C.ink, 2.2, [6, 3]); K.line(ctx, v, R.pd.map((t, g) => [R.grid[g], t]), C.orange, 3.6); T(ctx, 'x₁ above 0', v.X(R.grid[24]) - 3, v.Y(13.2), C, { bold: true, align: 'right', color: C.teal, halo: true }); T(ctx, 'x₁ below 0', v.X(R.grid[24]) - 3, v.Y(-13), C, { bold: true, align: 'right', color: C.rose, halo: true }); },
          n: [`From left to right, the ${up.length} rows with x₁ above 0 rise by ${N(f2(U))} on average. The other ${dn.length} fall by ${N(f2(-V))}.`, `The thick curve only goes from ${N(f2(R.pd[0]))} to ${N(f2(R.pd[24]))}: up and down nearly cancel. Dashed: row ${ROW}.`] }] };
    },
    shap() {
      const L = T0(), S = shap('boost'), tab = A.table(S, 0), g = tab.map(t => rd(rd(t.vSj, 2) - rd(t.vS, 2), 2)), six = rd((2 * g[0] + g[1] + g[2] + 2 * g[3]) / 6, 6), nm = ['nobody', 'x₂', 'x₃', 'x₂ and x₃'], bp = once('bp', () => L.BG.map(b => L.m.predict(b))), gap = S.fx - S.base;
      const orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0]], gainOf = o => tab.findIndex(t => t.S.join() === o.slice(0, o.indexOf(0)).sort().join()), byOrder = A.shapleyOrders(L.m, L.D.Xte[Q], L.BG).phi;
      return { ok: tab.every((t, k) => same(g[k], t.gain, 2)) && same(six, S.phi[0], 2) && same(rd(S.fx, 3) - rd(S.base, 3), gap, 3) && same(S.phi.reduce((s, p) => s + rd(p, 2), rd(S.base, 2)), S.fx, 2) && byOrder.every((p, j) => same(p, S.phi[j], 9)) && same(M.mean(bp), S.base, 9),
        loop: { from: 2, to: 3, ask: 'Is a feature left?', back: 'Yes: do the same for it', on: 'no' }, list: [
        { t: 'Start from the average', d: 'Nobody has joined, so we know nothing about the row.', alt: 'The predictions of 60 background rows, their average, and the prediction of row 2', tex: 'v(\\varnothing)=\\mathrm{E}f',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: -12, y1: 12 }, { y: 'prediction', yt: TICK }); bp.forEach((p, i) => spot(ctx, v.X(0.06 + 0.42 * ((i * 37) % NBG) / NBG), v.Y(p), 2.5, PG.rgba(C.slate, 0.6))); K.seg(ctx, v, [0, S.base], [1, S.base], C.blue, 2.4); T(ctx, 'average', v.X(0.98), v.Y(S.base) - 10, C, { bold: true, align: 'right', color: C.blue }); spot(ctx, v.X(0.62), v.Y(S.fx), 4, C.ink); T(ctx, `row ${ROW}`, v.X(0.62) + 9, v.Y(S.fx) + 8, C, { bold: true, halo: true }); T(ctx, `${NBG} background rows`, v.X(0.03), v.Y(-11), C, { size: 11, color: C.ink2 }); },
          n: [`The average prediction over ${NBG} training rows, the <b>background</b>, is ${N(f3(S.base))}.`, `Left to share: ${W(`${f3(S.fx)} − (${f3(S.base)}) = ${f3(gap)}`)}`] },
        { t: 'Let x₁ join', d: `Fix x₁ at its value in row ${ROW}. What changes, given who is there already?`, alt: 'Four arrows: the average prediction before and after x1 joins each group of features', tex: 'v(S\\cup\\{j\\})-v(S)',
          draw: (ctx, w, h, C) => { const x0 = 16, x1 = w - 16, lo = -3.7, hi = 0.35, X = v => x0 + (x1 - x0) * (v - lo) / (hi - lo), rh = (h - 10) / 4; tab.forEach((t, k) => { const y = 5 + k * rh; T(ctx, 'already there: ' + nm[k], 8, y + 12, C, { color: C.ink2, size: 11.5 }); T(ctx, sg(g[k]), w - 8, y + 12, C, { mono: true, bold: true, align: 'right', color: C.blue }); const Y = y + rh * 0.62; line(ctx, x0, Y, x1, Y, C.line, 1); PG.arrow(ctx, X(t.vS), Y, X(t.vSj) + 5, Y, { color: C.blue, lw: 3 }); spot(ctx, X(t.vS), Y, 4.5, C.slate); spot(ctx, X(t.vSj), Y, 4.5, C.blue); }); },
          n: [`Gray dot: the average prediction before. Blue dot: after. Nobody there: ${W(`${f2(tab[0].vSj)} − (${f2(tab[0].vS)}) = ${f2(g[0])}`)}`, `x₂ there: ${W(`${f2(tab[1].vSj)} − (${f2(tab[1].vS)}) = ${f2(g[1])}`)}. With x₂ in place, x₁ pulls down much less: the two act together.`] },
        { t: 'Average over all orders', d: 'Every order of joining counts the same.', alt: 'The six orders of three features, with what x1 adds in each', tex: '\\begin{gathered}\\varphi_j=\\sum_{j\\notin S}w_S\\bigl[v(S\\cup\\{j\\})-v(S)\\bigr]\\\\ w_S=\\frac{|S|!\\,(d-|S|-1)!}{d!}\\end{gathered}',
          draw: (ctx, w, h, C) => { const rh = (h - 28) / 6, s = Math.min(26, rh * 0.8), x0 = 8; T(ctx, 'order of joining', x0, 11, C, { size: 11, color: C.ink2 }); T(ctx, 'x₁ adds', w - 8, 11, C, { size: 11, color: C.ink2, align: 'right' }); orders.forEach((o, r) => { const y = 22 + r * rh; o.forEach((j, k) => { const x = x0 + k * (s + 5), on = j === 0; ctx.fillStyle = on ? C.blue : PG.mix(C.surface, C.slate, 0.16); ctx.fillRect(x, y, s, s); ctx.strokeStyle = on ? C.blue : C.slate; ctx.lineWidth = 1.2; ctx.strokeRect(x, y, s, s); T(ctx, X3[j], x + s / 2, y + s / 2, C, { align: 'center', bold: on, color: on ? C.surface : C.ink }); }); T(ctx, f2(g[gainOf(o)]), w - 8, y + s / 2, C, { mono: true, bold: true, align: 'right', color: C.blue, size: 13 }); const bx = x0 + 3 * (s + 5) + 4, bw = (w - 62 - bx) * -g[gainOf(o)] / 3.6; ctx.fillStyle = PG.rgba(C.blue, 0.4); ctx.fillRect(bx, y + s * 0.28, Math.max(2, bw), s * 0.44); }); },
          n: [`${W(`(2 · (${f2(g[0])}) − ${f2(-g[1])} − ${f2(-g[2])} + 2 · (${f2(g[3])})) / 6 = ${f2(S.phi[0])}`)}`, 'x₁ comes first in 2 of 6 orders, so that group has the weight 2/6 (0.333 in the lab).'] },
        { t: 'Add up', d: 'The average plus all shares is the prediction, exactly.', alt: 'From the average to the prediction of row 2 in three shares', tex: '\\mathrm{E}f+\\sum_{j}\\varphi_j=f(x)', draw: fallPic(),
          n: [`${W(`${f2(S.base)} − ${f2(-S.phi[0])} + ${f2(S.phi[1])} + ${f2(S.phi[2])} = ${f2(S.fx)}`)}`, 'Dashed bars pull the prediction down, solid bars push it up.'] }] };
    },
    lime() {
      const { D, m } = T0(), L = lime('boost'), S = shap('boost'), x = D.Xte[Q], ab = near(), con = rd(L.beta[0], 2) * rd(rd(x[0], 2) - rd(L.mu[0], 2), 2), mid0 = L.b0 + L.beta.reduce((s, b, j) => s + b * L.mu[j], 0);
      return { ok: ab.every(i => i >= 0) && same(L.contrib.reduce((s, c) => s + rd(c, 2), rd(mid0, 2)), L.local, 2) && same(con, L.contrib[0], 2) && same(rd(L.beta[1], 2) * rd(rd(x[1], 2) - rd(L.mu[1], 2), 2), L.contrib[1], 2) && L.ok, ab, list: [
        { t: 'Try many rows', d: 'Invent rows and ask the model about each.', alt: 'The made-up rows in the plane of x1 and x2, with row 2, a near row a and a far row b', tex: 'z_i\\ \\to\\ f(z_i)', draw: samplePic(false),
          n: [`${NS} made-up rows, spread like the training rows.`, `${K.dot('blue', 'Circles')}: the model answers 0 or more. ${K.dot('orange', 'Squares')}: less than 0. For <b>a</b> it says ${N(f2(L.ys[ab[0]]))}, for <b>b</b> ${N(f2(L.ys[ab[1]]))}.`] },
        { t: 'Weigh by nearness', d: `Rows close to row ${ROW} count more.`, alt: 'The same rows, larger and darker when they are close to row 2', tex: 'w_i=\\sqrt{e^{-d_i^2/\\sigma^2}}', draw: samplePic(true),
          n: ab.map((i, t) => `<b>${'ab'[t]}</b> is ${N(f2(L.dist[i]))} away: ${W(`√e^(−${f2(L.dist[i])}² / ${f1(WID)}²) = ${f2(L.w[i])}`)}`).concat(`Here σ = ${f1(WID)}, the lab’s default. x₃ counts in the distance too, though the picture cannot show it.`) },
        { t: 'Fit a straight line', d: 'Large weights pull the line harder.', alt: 'The answers of the model along x1, with the weighted line through them', tex: '\\begin{gathered}\\min_{b_0,\\,\\beta}\\ \\sum_i w_i\\,r_i^2\\\\ r_i=f(z_i)-b_0-\\beta^{\\top}z_i\\end{gathered}',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -3.3, x1: 3.3, y0: -11, y1: 11 }, { x: 'x₁', y: 'prediction', yt: TICK }); L.Zs.forEach((z, i) => { if (Math.abs(L.ys[i]) < 10.6 && Math.abs(z[0]) < 3.2) spot(ctx, v.X(z[0]), v.Y(L.ys[i]), 1.4 + 3.6 * L.w[i], PG.rgba(C.purple, 0.12 + 0.6 * L.w[i])); }); K.line(ctx, v, [-3.2, 3.2].map(t => [t, L.local + L.beta[0] * (t - x[0])]), C.purple, 3); PG.marker(ctx, v.X(x[0]), v.Y(L.fx), 6, 2, C.gold, C.ink, 1.8); T(ctx, `row ${ROW}`, v.X(x[0]), v.Y(L.fx) - 17, C, { bold: true, halo: true, align: 'center' }); T(ctx, `slope ${f2(L.beta[0])}`, v.X(3.1), v.Y(-9), C, { bold: true, align: 'right', color: C.purple, halo: true }); },
          n: [`One slope per feature: x₁ ${N(f2(L.beta[0]))}, x₂ ${N(f2(L.beta[1]))}, x₃ ${N(f2(L.beta[2]))}.`, `It is a rough copy. At row ${ROW} the line says ${N(f2(L.local))}, the model ${N(f2(L.fx))}.`] },
        { t: 'Contributions', d: 'Slope times (value minus mean).', alt: 'The contributions of LIME next to the Shapley values', tex: '\\beta_j\\,(x_j-\\bar x_j)',
          draw: (ctx, w, h, C) => { const mid = w * 0.6, len = w * 0.34, rh = (h - 26) / 3, X = v => mid + len * v / 2.3; T(ctx, 'Shapley', 8, 12, C, { bold: true, color: C.blue }); T(ctx, 'LIME (dashed)', w - 8, 12, C, { bold: true, color: C.purple, align: 'right' }); line(ctx, mid, 24, mid, h - 6, C.ink2, 1.2); X3.forEach((s, j) => { const y = 28 + j * rh, bh = rh * 0.3; T(ctx, s, 22, y + bh + 2, C, { bold: true, align: 'right' }); [[S.phi[j], C.blue], [L.contrib[j], C.purple]].forEach(([q, col], t) => { const a = Math.min(mid, X(q)), Y = y + t * (bh + 4), bw = Math.max(1.5, Math.abs(X(q) - mid)); ctx.fillStyle = PG.rgba(col, t ? 0.16 : 0.85); ctx.fillRect(a, Y, bw, bh); if (t) { ctx.setLineDash([4, 3]); ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.strokeRect(a, Y, bw, bh); ctx.setLineDash([]); } T(ctx, sg(q), q < 0 ? mid + 5 : mid - 5, Y + bh / 2, C, { mono: true, size: 11, align: q < 0 ? 'left' : 'right', color: col, bold: true }); }); }); },
          n: [`x₁: ${W(`${f2(L.beta[0])} · (${f2(x[0])} − (${f2(L.mu[0])})) = ${f2(L.contrib[0])}`)}`, `x₂: ${W(`${f2(L.beta[1])} · (${f2(x[1])} − (${f2(L.mu[1])})) = ${f2(L.contrib[1])}`)}, since minus times minus is plus.`, `At the mean of all features the line says ${N(f2(mid0))}. Add all three contributions to get the answer of the <b>line</b>, not of the model: ${W(`${f2(mid0)} − ${f2(-L.contrib[0])} + ${f2(L.contrib[1])} − ${f2(-L.contrib[2])} = ${f2(L.local)}`)}`] }] };
    },
    train() {
      const a = sm('train', 0), b = sm('train', 1), c = sm('train', 2), { D, m } = sw('train', 0), o = A.shuffleOnce(m, D.Xtr, D.ytr, 2, A.permIdx(D.Xtr.length, NREP, PSEED)[0]), moved = o.after.filter((v, i) => Math.abs(v - o.before[i]) > 1e-9).length, self = m.predictAll(D.Xtr);
      return { a, b, c, moved, ok: self.every((v, i) => same(v, D.ytr[i], 9)) && a.base < 1e-9, list: [
        { t: 'A model with a perfect memory', d: 'k-nearest neighbors with k = 1 copies the y of the most similar training row.', alt: 'Prediction against truth for the training rows: all on the diagonal', tex: 'f(x_i)=y_i\\ \\text{ on training rows}',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, YB, { x: 'true y', y: 'prediction', yt: TICK }); K.seg(ctx, v, [-13, -13], [13, 13], C.ink2, 1.3, [5, 4]); D.ytr.forEach((t, i) => spot(ctx, v.X(t), v.Y(self[i]), 2.6, PG.rgba(C.blue, 0.6))); },
          n: ['For a training row, the most similar row is the row itself. So it gets its own y back, noise included.', `R² on the training rows: ${N(f3(a.r2))}. On held-out rows: ${N(f3(b.r2))}.`] },
        { t: 'Shuffle the training rows', d: 'x₃ plays no part in y. Yet it gets a bar.', alt: 'Importance on the training rows: x1 long, x2 shorter, and a small bar for x3', rule: 'MSE on training rows, shuffled<br>− MSE on training rows', draw: impPic(() => im('train', 0), { names: X3, max: 34, dots: false, hot: [2] }),
          n: [`Importance of x₃: ${N(f2(a.imp[2]))}.`, `With a wrong x₃, a row no longer finds itself. In the first shuffle, ${N(moved)} of ${D.Xtr.length} training rows get the y of another row, so the error rises.`] },
        { t: 'Shuffle held-out rows', d: 'Same model, but rows it has never seen.', alt: 'Importance on the held-out rows: x3 is close to zero', rule: 'MSE on held-out rows, shuffled<br>− MSE on held-out rows', draw: impPic(() => im('train', 1), { names: X3, max: 34, dots: false, hot: [2] }),
          n: [`Now x₃ gets only ${N(f2(b.imp[2]))}. It never helped on new rows.`, 'This is the question we usually ask: what helps on new data?'] },
        { t: 'Compare', d: 'Average over 10 neighbors, and the memory is gone.', alt: 'The importance of x3 in the three cases', rule: 'A bar on training rows only<br>is a sign of memorizing.', draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [{ name: 'k = 1, training', v: a.imp[2], text: f2(a.imp[2]), color: C.blue }, { name: 'k = 1, held out', v: b.imp[2], text: f2(b.imp[2]), color: C.orange }, { name: 'k = 10, training', v: c.imp[2], text: f2(c.imp[2]), color: C.green }], { name: 104, num: 40 }),
          n: [`With k = 10, one row is only a tenth of the answer. x₃ gets ${N(f2(c.imp[2]))} on the training rows, too.`, `Its training R² is ${N(f3(c.r2))}, not perfect. It did not store the noise.`] }] };
    },
    fool() {
      const a = sm('copy', 0), b = sm('copy', 1), p = sm('copy', 2), { D } = sw('copy', 1), col = j => D.Xte.map(r => r[j]), cc = A.corr(col(0), col(3)), n4 = X3.concat('copy'), max = 26, names = { names: n4, max, nw: 38, dots: false };
      return { a, b, p, cc, ok: b.imp[0] < 0.6 * a.imp[0] && p.imp[0] > 0.9 * a.imp[0], list: [
        { t: 'x₁ alone', d: 'Three separate columns. None repeats another.', alt: 'Importance without a copy: x1 has the longest bar', tex: 'y=3x_1+2x_1x_2+\\varepsilon', draw: impPic(() => im('copy', 0), { names: X3, max, nw: 38, dots: false }),
          n: [`Here we use k-nearest neighbors with k = 10. Importance of x₁: ${N(f2(a.imp[0]))}.`, `Test R²: ${N(f3(a.r2))}.`] },
        { t: 'Add a near-copy', d: 'A second sensor measures almost the same thing.', alt: 'Importance with a near-copy of x1: both bars are short', tex: 'x_1+\\text{small noise}', draw: impPic(() => im('copy', 1), Object.assign({ hot: [0, 3] }, names)),
          n: [`x₁ falls to ${N(f2(b.imp[0]))}, and the copy gets ${N(f2(b.imp[3]))}. Shuffle one, and the other still finds similar rows.`, `The model is as good as before: test R² ${N(f3(b.r2))}.`] },
        { t: 'Shuffle both together', d: 'Move the pair as one column. Now there is no way around.', alt: 'Importance with the pair shuffled together: two long bars', tex: '(x_{i1},x_{i4})\\leftarrow(x_{\\pi(i)1},x_{\\pi(i)4})', draw: impPic(() => im('copy', 2), Object.assign({ hot: [0, 3] }, names)),
          n: [`The pair is worth ${N(f2(p.imp[0]))}, about as much as x₁ alone.`, 'It is one number for both columns. Do not add the two bars.'] },
        { t: 'Find such pairs', d: 'Plot one column against the other.', alt: 'The copy against x1: almost a straight line', rule: 'Correlation near 1 or −1?<br>Then treat them as one.',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, sampleBox, { x: 'x₁', y: 'copy' }); D.Xte.forEach(x => spot(ctx, v.X(x[0]), v.Y(x[3]), 2.6, PG.rgba(C.rose, 0.65))); T(ctx, `correlation ${f(cc, 3)}`, v.X(-3.3), v.Y(3), C, { bold: true, halo: true }); },
          n: [`Correlation of x₁ and its copy in the test rows: ${N(f3(cc))}.`, 'Drop one of the two, or always shuffle them together.'] }] };
    },
    leak() {
      const a = sm('leak', 0), b = sm('leak', 1), c = sm('leak', 2), { D } = sw('leak', 1), n4 = X3.concat('leak'), max = 27, col = j => D.Xte.map(r => r[j]), cl = A.corr(col(3), D.yte), c1 = A.corr(col(0), D.yte), names = { names: n4, max, nw: 38, dots: false, hot: [3] };
      return { a, b, c, cl, c1, ok: b.imp[3] === Math.max(...b.imp) && c.imp[3] === Math.max(...c.imp), list: [
        { t: 'The honest table', d: 'Only what is known before y.', alt: 'Importance without the leak', tex: 'y=3x_1+2x_1x_2+\\varepsilon', draw: impPic(() => im('leak', 0), { names: X3, max, nw: 38, dots: false }),
          n: [`The trees use x₁ (${N(f2(a.imp[0]))}) and x₂ (${N(f2(a.imp[1]))}).`, `Test R²: ${N(f3(a.r2))}.`] },
        { t: 'Add a leak', d: 'A column that was written down after y was known.', alt: 'Importance with a leak: only the leak has a long bar', tex: 'y+\\text{small noise}', draw: impPic(() => im('leak', 1), names),
          n: [`The leak takes almost everything: ${N(f2(b.imp[3]))}. x₁ drops to ${N(f2(b.imp[0]))}.`, `Test R² looks great: ${N(f3(b.r2))}. Yet the model is useless when you need it, before y is known.`] },
        { t: 'Try another model', d: 'The linear model does the same.', alt: 'Importance for the linear model with the leak: again only the leak', rule: 'Changing the model<br>does not remove a leak.', draw: impPic(() => im('leak', 2), names),
          n: [`Leak ${N(f2(c.imp[3]))}, x₁ ${N(f2(c.imp[0]))}. Test R²: ${N(f3(c.r2))}.`, 'The bars are correct. They say what the model uses, not whether it should.'] },
        { t: 'Check the columns', d: 'Too good to be true? Look at the data.', alt: 'y against the leak: almost a straight line', rule: 'Would I know this value<br>when I need the prediction?',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, YB, { x: 'leak', y: 'y', yt: TICK }); D.Xte.forEach((x, i) => spot(ctx, v.X(x[3]), v.Y(D.yte[i]), 2.6, PG.rgba(C.rose, 0.65))); T(ctx, `correlation ${f(cl, 3)}`, v.X(-12), v.Y(11), C, { bold: true, halo: true }); },
          n: [`Correlation with y: leak ${N(f3(cl))}, x₁ ${N(f3(c1))}.`, 'Numbers this close to 1 are a reason to ask how the column was made.'] }] };
    },
    rows() {
      const { D } = T0(), I = im('row', 0), r = [0, 1, 2].map(i => sm('row', i)), at = [0, 1, 2].map(i => sf('row', i).row), all = allPhi(), pos = all.map((p, i) => [p[1], D.Xte[i]]), mean = M.mean(all.map(p => p[1])), size = M.mean(all.map(p => Math.abs(p[1]))), eff = r.map(q => 2 * q.x[0] * q.x[1]), PC = ['blue', 'orange', 'green'];
      return { r, at, mean, size, ok: r[0].phi[1] > 0.5 && Math.abs(r[1].phi[1]) < 0.2 && r[2].phi[1] < -0.5, list: [
        { t: 'One number for the model', d: 'The importance of x₂ comes from all test rows together.', alt: 'Importance bars with x2 marked', rule: 'Global: how much does the<br>model rely on x₂?', draw: impPic(() => I, { names: X3, dots: false, hot: [1] }),
          n: [`Importance of x₂: ${N(f2(I.mean[1]))}. The model needs it.`, 'It does not say in which direction x₂ pushes, or in which rows.'] },
        { t: 'Pick three rows', d: 'x₂ is above 1 in each of them. Only x₁ differs much.', alt: 'The three chosen rows in the plane of x1 and x2', tex: '2x_1x_2',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, sampleBox, { x: 'x₁', y: 'x₂' }); D.Xte.forEach(x => spot(ctx, v.X(x[0]), v.Y(x[1]), 2, PG.rgba(C.slate, 0.45))); line(ctx, v.X(0), v.Y(-3.6), v.X(0), v.Y(3.6), C.ink2, 1, [4, 3]); r.forEach((q, i) => { spot(ctx, v.X(q.x[0]), v.Y(q.x[1]), 6, C[PC[i]]); T(ctx, `row ${at[i] + 1}`, v.X(q.x[0]), v.Y(q.x[1]) - 15 - (i === 1 ? 14 : 0), C, { bold: true, halo: true, align: 'center', color: C[PC[i]] }); }); },
          n: r.map((q, i) => `Row ${at[i] + 1}: x₁ = ${N(f2(q.x[0]))}, x₂ = ${N(f2(q.x[1]))}. In the rule, the product adds ${N(f2(eff[i]))}.`) },
        { t: 'The share of x₂', d: 'One Shapley value per row.', alt: 'The Shapley value of x2 in the three rows: positive, near zero, negative', tex: '\\varphi_2', draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, r.map((q, i) => ({ name: `row ${at[i] + 1}`, v: q.phi[1], text: sg(q.phi[1]), color: C[PC[i]] })), { name: 58, num: 44, zero: true }),
          n: [`Row ${at[0] + 1} goes up by ${N(f2(r[0].phi[1]))}, row ${at[2] + 1} goes down by ${N(f2(-r[2].phi[1]))}.`, `In row ${at[1] + 1} the same feature does almost nothing: ${N(f2(r[1].phi[1]))}.`] },
        { t: 'All rows at once', d: 'One dot per test row: its x₂ and the share of x₂.', alt: 'Shapley value of x2 against x2 for all test rows: rising for x1 above 0, falling for x1 below 0', rule: 'Many local answers<br>make a global picture.',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -3.2, x1: 3.2, y0: -3.2, y1: 3.2 }, { x: 'x₂', y: 'share of x₂', yt: [[-2, '−2'], [0, '0'], [2, '2']] }); K.seg(ctx, v, [-3.2, 0], [3.2, 0], C.ink2, 1.2, [5, 4]); pos.forEach(([p, x]) => { ctx.globalAlpha = 0.75; PG.marker(ctx, v.X(x[1]), v.Y(p), 3, x[0] > 0 ? 0 : 1, x[0] > 0 ? C.teal : C.rose); ctx.globalAlpha = 1; }); T(ctx, '● x₁ above 0', v.X(-3), v.Y(2.95), C, { bold: true, color: C.teal, halo: true }); T(ctx, '■ x₁ below 0', v.X(3.1), v.Y(2.95), C, { bold: true, align: 'right', color: C.rose, halo: true }); },
          n: [`The shares nearly cancel: their mean is ${N(f2(mean))}. Their mean size, without the sign, is ${N(f2(size))}.`, 'Average the sizes, not the shares, when you want one number.'] }] };
    },
    stable() {
      const d = [0, 1, 2].map(i => sm('draws', i)), q = [0, 1, 2].map(i => sm('width', i)), at = sf('draws', 0).row + 1, tru = d[0].tru, x = d[0].x;
      // 20 slopes per line, one dot each, for one feature; the dashed line is the slope of the rule
      const dots = (rows, ax, box) => (ctx, w, h, C) => {
        const x0 = 74, x1 = w - 10, X = v => x0 + (x1 - x0) * (v - box[0]) / (box[1] - box[0]), top = 22, bot = 32, rh = (h - top - bot) / rows.length, tx = X(tru[ax]);
        line(ctx, x0, h - bot, x1, h - bot, C.ink2, 1.2); for (let v = Math.ceil(box[0]); v <= box[1]; v++) { line(ctx, X(v), top, X(v), h - bot, PG.rgba(C.line, 0.7), 1); T(ctx, f(v, 0), X(v), h - bot + 10, C, { size: 11, align: 'center', color: C.ink2 }); }
        line(ctx, tx, top - 4, tx, h - bot, C.ink, 1.8, [5, 3]); T(ctx, 'true', tx, 9, C, { bold: true, size: 11, align: 'center' }); T(ctx, `slope for ${X3[ax]}`, x1, h - 9, C, { size: 11, align: 'right', color: C.ink2 });
        rows.forEach(([name, r, col], k) => { const y = top + (k + 0.5) * rh; T(ctx, name, x0 - 8, y, C, { bold: true, size: 11.5, align: 'right', color: C[col] }); (ax ? r.s2 : r.s1).forEach((v, i) => spot(ctx, X(v), y + ((i * 7) % 5 - 2) * Math.min(5, rh * 0.1), 3.2, PG.rgba(C[col], 0.6))); });
      };
      const S1 = [2, 6], S2 = [-0.6, 2.4];
      return { d, q, at, tru, ok: same(3 + 2 * rd(x[1], 2), tru[0], 2) && same(2 * rd(x[0], 2), tru[1], 2) && d[0].sd[0] > 2 * d[1].sd[0], list: [
        { t: 'Ask 20 times', d: `Explain row ${at} with 50 samples. Draw new samples and do it again.`, alt: '20 slopes for x1 from 50 samples each, spread widely', tex: '\\beta^{(1)},\\,\\dots,\\,\\beta^{(20)}', draw: dots([['50', d[0], 'blue']], 0, S1),
          n: [`Each dot is one run. The slope for x₁ lies between ${N(f2(Math.min(...d[0].s1)))} and ${N(f2(Math.max(...d[0].s1)))}.`, 'The model and the row never changed. Only the random samples did.'] },
        { t: 'Take more samples', d: 'The dots move together.', alt: 'The slopes for x1 with 50, 300 and 600 samples: the spread shrinks', tex: '\\text{spread}\\ \\propto\\ 1/\\sqrt{n}', draw: dots([['50', d[0], 'blue'], ['300', d[1], 'orange'], ['600', d[2], 'green']], 0, S1),
          n: [`Spread (standard deviation): ${N(f2(d[0].sd[0]))}, ${N(f2(d[1].sd[0]))} and ${N(f2(d[2].sd[0]))}.`, `They gather around ${N(f2(d[2].mean[0]))}, not around the true ${N(f2(tru[0]))}. More samples cannot repair that.`] },
        { t: 'Make “near” smaller', d: 'Kernel width 0.51 instead of 1.3, with 600 samples.', alt: 'The slopes for x2 with a narrow and the default width: narrow is closer to the true slope and more spread', tex: 'w_i=\\sqrt{e^{-d_i^2/\\sigma^2}}', draw: dots([['σ = 0.51', q[0], 'blue'], ['σ = 1.3', q[1], 'orange']], 1, S2),
          n: [`Mean slope for x₂: ${N(f2(q[0].mean[1]))} at 0.51 and ${N(f2(q[1].mean[1]))} at 1.3. The true one is ${W(`2x₁ = 2 · ${f2(x[0])} = ${f2(tru[1])}`)}.`, `The price: only about ${N(f(q[0].ess, 0))} samples count, not ${N(f(q[1].ess, 0))}, so the dots spread more.`] },
        { t: 'Make “near” huge', d: 'At width 6 every sample counts almost the same.', alt: 'The slopes for x2 with three widths: the wide one is near zero', rule: 'Narrow: closer, but shaky.<br>Wide: calm, but not about this row.', draw: dots([['σ = 0.51', q[0], 'blue'], ['σ = 1.3', q[1], 'orange'], ['σ = 6', q[2], 'green']], 1, S2),
          n: [`The dots agree, but on ${N(f2(q[2].mean[1]))}: x₂ seems to do almost nothing.`, 'The line now fits the whole table, where the ups and downs of x₂ cancel. Agreement alone does not make an answer right.'] }] };
    }
  };

  /* ---------- the last lesson: one feature, four tools, three models ---------- */
  const TOOL = {
    imp: { name: 'Importance', color: 'teal', v: k => imp(k).mean[1], all: k => imp(k).mean, max: 21 },
    pd: { name: 'Partial depen\u00ADdence', color: 'orange', v: k => { const p = pdOf(k).pd; return p[p.length - 1] - p[0]; } },
    shap: { name: 'Shapley', color: 'blue', v: k => shap(k).phi[1], all: k => shap(k).phi, max: 4 },
    lime: { name: 'LIME', color: 'purple', v: k => lime(k).contrib[1], all: k => lime(k).contrib, max: 4 }
  };
  const MODEL = { linear: 'Linear', boost: 'Trees', knn: 'k-NN' };
  const cellPic = (k, t) => (ctx, w, h, C) => {
    const q = TOOL[t], col = C[q.color];
    if (t === 'pd') { const R = pdOf(k), v = PG.view({ x0: R.grid[0], x1: R.grid[24], y0: -14, y1: 14 }, w, h, { pad: 4 }); K.clip(ctx, w, h, () => { R.ice.forEach((c, i) => { if (i % 3 === 1) K.line(ctx, v, c.map((y, g) => [R.grid[g], y]), PG.rgba(C.slate, 0.4), 0.9); }); K.line(ctx, v, R.pd.map((y, g) => [R.grid[g], y]), col, 3); }); return; }
    const z = q.all(k), two = t !== 'imp', x0 = two ? w / 2 : 6, S = (two ? w / 2 - 5 : w - 12) / q.max, rh = h / 3; line(ctx, x0, 4, x0, h - 4, C.ink2, 1);
    z.forEach((v, j) => { const bw = Math.max(1.5, Math.abs(v) * S); ctx.fillStyle = PG.rgba(j === 1 ? col : C.slate, j === 1 ? 0.95 : 0.35); ctx.fillRect(v < 0 ? x0 - bw : x0, (j + 0.24) * rh, bw, rh * 0.52); });
  };
  const RULE = () => {
    const I = imp('boost'), want = [26, 8, 0], rule = once('ruleimp', () => { const L = T0(); return A.permImportance({ predict: A.truth }, L.D.Xte, L.D.yte, L.P).mean; });
    return { rule, ok: 2 * (9 + 4) === 26 && 4 * 2 === 8, alt: 'Importance by the rule and by the trees', intro: '<b>What should the importance be?</b> Here the rule is known, and x₁, x₂ and x₃ are independent with mean 0 and variance (the squared spread) 1. So we can work it out for a model that has learned the rule perfectly.',
      draw: (ctx, w, h, C) => { const rh = (h - 26) / 3, x0 = 26, S = (w - x0 - 40) / 26; T(ctx, 'rule (upper)', 6, 11, C, { bold: true, color: C.gold, size: 11.5 }); T(ctx, 'trees (lower)', w - 6, 11, C, { bold: true, color: C.teal, size: 11.5, align: 'right' }); X3.forEach((s, j) => { const y = 24 + j * rh, bh = rh * 0.32; T(ctx, s, x0 - 5, y + bh, C, { bold: true, align: 'right' }); [[want[j], C.gold, f(want[j], 0)], [I.mean[j], C.teal, f1(I.mean[j])]].forEach(([v, c, t], k) => { const bw = Math.max(1.5, v * S), Y = y + k * (bh + 2); ctx.fillStyle = PG.rgba(c, 0.85); ctx.fillRect(x0, Y, bw, bh); T(ctx, t, x0 + bw + 4, Y + bh / 2, C, { mono: true, size: 11 }); }); }); },
      steps: [`<b>Shuffle x₁.</b> The answer changes by (3 + 2x₂) times the change of x₁. Squared, (3 + 2x₂) is ${N('9 + 4 = 13')} on average. The squared change of x₁ is ${N('1 + 1 = 2')} on average, one variance for the old value and one for the new. So the error rises by ${N('13 · 2 = 26')}.`, `<b>Shuffle x₂.</b> The answer changes by 2x₁ times the change of x₂: ${N('4 · 2 = 8')}.`, '<b>Shuffle x₃.</b> Nothing changes: 0.'],
      so: `These are averages over endless rows. On our 100 test rows the rule itself gives ${rule.map(v => N(f1(v))).join(', ')}, and the trees ${I.mean.map(v => N(f1(v))).join(', ')}. The order is right. The sizes are smaller, because the trees learned the rule only in part.` };
  };
  const PICK = {
    perm: () => { const p = STEPS.perm(); return `One shuffle is noisy: for x₁, single rises run from ${f2(p.lo)} to ${f2(p.hi)}. Take ten or more, and look at the spread before you compare two features. The lab uses the same ${NREP} shuffles in every run, so your numbers match these.`; },
    shap: () => `Use typical rows as background. The lab takes ${NBG} training rows, drawn at random once and then kept. Another background gives another average to start from, so say which one you used.`,
    lime: () => { const R = w => { const b = [0, 1, 2, 3, 4].map(s => lime('boost', w, LSEED + s).beta[0]); return `${f2(Math.min(...b))} to ${f2(Math.max(...b))}`; }; return `Compare two values of σ on the same samples. Then press New samples and compare both again. Keep a σ at which the slopes stay about the same. Over the lab’s first five sets of samples, the slope of x₁ runs from ${R(0.51)} at σ = 0.51, and from ${R(WID)} at σ = ${f1(WID)}.`; }
  };

  /* ---------- the lessons ---------- */
  const TUT = {
    title: 'Explaining a model, from zero',
    lead: 'What does a trained model rely on, and why did it give this answer? No notes needed: the numbers come from the lab’s own calculations, and every button opens the same example in the lab above.',
    // the lab's settings → the lesson that fits them
    lab: s => ({ perm: 'perm', shap: 'shap', lime: 'lime', guess: 'choose' }[s.mx] || (s.sn && TUT.lessons.find(l => (l.scn || []).includes(s.sn)) || {}).id || (+s.lk ? 'leak' : +s.cp ? 'fool' : s.pr ? 'train' : s.m && s.m !== 'boost' ? 'choose' : +s.w || +s.ns ? 'stable' : +s.f ? 'pd' : 'start')),
    lessons: [
      { id: 'start', short: 'Start here', title: 'Why did the model say that?', color: 'slate',
        def: '<b>Explaining a model</b> means finding out what it relies on. A <b>global</b> explanation describes the whole model. A <b>local</b> explanation describes one single prediction.',
        idea: 'A trained model gives a number, not a reason. But we can question it: change an input and see how the answer moves. Here the table is made up and its rule is known, so you can check whether the explanations are right.',
        facts: () => [['Linear', 'adds up weight times feature. It cannot use a product such as x₁x₂.'], ['Trees', `${lab('boost').m.steps} small decision trees in a row, called <b>boosted trees</b>. Each one corrects what is still wrong. The lessons use this model.`], ['k-NN', '(k-nearest neighbors) averages y over the k most similar training rows.']],
        how: ['<b>Run</b> trains the model, then shuffles every column until there are 20 shuffles. Before that, the model has learned nothing, and every feature gets 0.', '<b>Pictures:</b> the top row is global, the bottom row is local. Click a bar, a curve or a row.', '<b>Inspector:</b> the formula behind the thing you clicked, in numbers. In the settings, <b>A</b> is Shapley and <b>B</b> is LIME (Local Interpretable Model-agnostic Explanations).', '<b>Tabs on top:</b> Inside Shapley, Shuffle replay and LIME up close each take one method apart. Guess first tests you.'],
        set: { row: Q }, run: 'Slow',
        watch: `While trees are added, the bars are a preview from three shuffles. Then the count rises to 20. Wait for “Done”. The top row describes the whole model, the bottom row explains row ${ROW}. Click any bar and read the Inspector.`,
        ask: ['Why not read the model itself?', () => 'Sometimes you can. A linear model with three features is its own explanation: three weights and a constant. Forty trees added together are too much to read. The methods here never look inside the model. They give it rows and read its predictions, so the kind of model does not matter. Such methods are called <b>model-agnostic</b>. Permutation importance also needs the true answers.'] },

      { id: 'perm', short: 'Permutation importance', title: 'Permutation importance', color: 'teal', choose: 'the number of shuffles, and the error measure (here the MSE)',
        def: '<b>Permutation importance</b> is the rise in a model’s error when one column is shuffled. A large rise means that the model relies on this column.',
        idea: 'Shuffling keeps the values of a column but puts them in the wrong rows, so they no longer tell anything about y. The model is <b>not</b> trained again.',
        sym: '\\(f\\) is the trained model, \\(x_i\\) test row number \\(i\\), \\(y_i\\) its true value and \\(m\\) the number of test rows. \\(\\sum\\) means: add up. MSE is the <b>mean squared error</b>. \\(j\\) is the shuffled column, \\(x_{ij}\\) its value in row \\(i\\), and \\(\\pi(i)\\) is the row whose value lands in row \\(i\\). \\(r\\) counts the shuffles, from 1 to \\(R\\).',
        good: 'a first look at a model, using only its predictions and the true answers', bad: 'columns that carry the same information (lesson 4). It also does not say whether a feature pushes up or down.',
        set: { mx: 'perm' }, run: 'Normal', watch: `Wait for “Done”, then press Replay under the bars. It walks through the first shuffle of x₁. Row ${ROW} is the second line of the table. Then pick x₂ and x₃.`,
        ask: ['With the linear model, the importance of x₂ is about 0. So does x₂ not matter?', () => `In the rule it does, through the product x₁x₂. A linear model has no place for a product. Here it learned only a tiny weight for x₂, so the importance rounds to 0. The trees can use it and give it ${f2(imp('boost').mean[1])}. Importance describes this model, not the world.`] },

      { id: 'train', short: 'Which rows?', title: 'Which rows do you shuffle?', color: 'blue',
        def: 'Importance on <b>training rows</b> shows what the model learned, noise included. Importance on <b>held-out rows</b> shows what helps on rows it has never seen.',
        idea: 'A model can learn its training rows by heart. This is called <b>overfitting</b>. On these rows even a useless column seems to matter, because it helps the model to recognize them. We watch \\(x_3\\), which plays no part in y.',
        sym: '\\(f(x_i)\\) is the prediction for training row \\(i\\) and \\(y_i\\) its true value. \\(k\\) is the number of neighbors that k-nearest neighbors (k-NN) averages. MSE is the mean squared error.',
        facts: () => { const r = i => `${f2(Math.min(...FIVE(i)))} to ${f2(Math.max(...FIVE(i)))}`; return [['Held-out rows', 'Use them to ask which columns help on new data. This is the usual choice.', 'g'], ['Training rows', 'Use them next to the held-out rows. A column that counts only here was used to memorize.'], ['Luck stays', `Over five tables (press New table), x₃ gets ${r(1)} on held-out rows and ${r(0)} on training rows. A small bar on 100 rows can be chance.`, 'b']]; },
        scn: ['train'], set: scn('train', 0), watch: 'Look at the bar of x₃ in the first picture. Then click the version “Held-out rows”. The chart at the bottom compares all three versions. Press New table to see how much of it is luck.',
        ask: ['The training R² is perfect. Is that not good?', () => { const s = STEPS.train(); return `No. The model stored the noise, too. On held-out rows, k = 1 has R² ${f3(s.b.r2)}, and k = 10 has ${f3(A.r2(sw('train', 2).m, sw('train', 2).D.Xte, sw('train', 2).D.yte))}. Judge a model, and its explanation, on rows it has not seen.`; }] },

      { id: 'fool', short: 'Near-copies', title: 'Two columns that say the same', color: 'teal',
        def: 'A <b>near-copy</b> is a column that carries almost the same information as another one. The two share the credit, so each looks less important than it is.',
        idea: 'Many real tables have such pairs: height in two units, two sensors side by side, income and tax. We add a near-copy of \\(x_1\\) to the table and watch its importance. The rule for y never changes.',
        sym: '<b>Correlation</b> measures how well two columns follow a straight line together. It runs from −1 (a perfect falling line) to 1 (a perfect rising line). At 0 there is no straight-line link, but there can be another one. \\(\\pi(i)\\) is the row whose values land in row \\(i\\), and column 4 is the copy.',
        facts: () => [['Look for pairs', 'Compute the correlation of every two columns, and look at the ones near 1 or −1.'], ['Then', 'drop one column of the pair, or shuffle both together.', 'g'], ['Rows that cannot exist', 'Shuffle one column of a pair, and you build rows that never occur. Between linked features, distrust every method that mixes values.', 'b']],
        scn: ['copy'], set: scn('copy', 1), watch: 'Two short bars, one for x₁ and one for the copy. Click the version “Shuffled together”: both bars show the full importance of the pair. The chart at the bottom keeps all three versions.',
        ask: ['Do all models share the credit evenly?', () => { const p = imp('boost', { copy: true }).mean; return `No. The boosted trees choose one column at every split and here they mostly take x₁: it falls from ${f2(imp('boost').mean[0])} to ${f2(p[0])}, and the copy gets only ${f2(p[3])}. In another table the split can look different. So a low bar never proves that a column is useless.`; }] },

      { id: 'leak', short: 'A leak', title: 'A column that already knows the answer', color: 'rose',
        def: 'A <b>leak</b> is a column that already contains the answer. The model leans on it, the test score looks great, and the model fails when you use it for real.',
        idea: 'An explanation is about the <b>model</b>, not about the world. The bars below are all correct: they say what each model relies on. The danger is in what we conclude from them.',
        sym: '\\(\\varepsilon\\) is the noise. R² is the coefficient of determination: 1 is perfect. The lab calls the leak a <b>leaky column</b>. An example: a hospital predicts who will be readmitted, and one column is the ward used at the readmission.',
        facts: () => [['Warning signs', 'one column far above all others, and a score that is too good.'], ['What to do', 'Ask when each column is recorded. Remove what comes after the answer.', 'g'], ['Cause and effect', 'Even without a leak, a feature can be important because it goes along with the real cause. Changing it in the world may change nothing.', 'b']],
        scn: ['leak'], set: scn('leak', 1), watch: 'One bar is left. Click “Clean table” to see what the model used before, then “Leak, linear model”. In the chart at the bottom, compare the test R² of the three versions.',
        ask: ['The test R² is best with the leak. Why does the test not warn us?', () => { const s = STEPS.leak(); return `Because the test rows contain the leak too. R² goes from ${f3(s.a.r2)} to ${f3(s.b.r2)}, but only because of that column. When you use the model for real, y is not known yet, so the column is empty. The score cannot tell you this. You have to know where the column comes from.`; }] },

      { id: 'pd', short: 'Partial dependence', title: 'Partial dependence, on average and row by row', color: 'orange',
        def: 'A <b>partial dependence plot (PDP)</b> shows how the average prediction moves when one feature takes different values. The curves of the single rows behind it are called <b>individual conditional expectation (ICE)</b> curves.',
        idea: 'Importance says how much a feature counts. This plot says <b>how</b> it acts. Give every row the same value of one feature, average the predictions, then try the next value. We follow \\(x_2\\).',
        sym: '\\(j\\) is the chosen feature, here \\(x_2\\), and \\(z\\) the value it gets. \\(x^{(i)}_{-j}\\) means row \\(i\\) without feature \\(j\\). \\(m\\) is the number of test rows. PD is the partial dependence, the thick curve. The small ticks on the axis in the lab are <b>deciles</b>: about a tenth of the rows lies between two neighbors. Read the curve only where there are rows.',
        facts: () => [['Parallel thin curves', 'The feature acts the same way in every row. The thick curve is enough.'], ['Curves that fan out or cross', 'An <b>interaction</b>: what the feature does depends on another feature. The thick curve alone misleads.'], ['Good at', 'showing the direction and the shape of an effect', 'g'], ['Struggles with', 'features that move together: it builds rows that never occur, such as a tall person who weighs 20 kg', 'b']],
        scn: ['hide'], set: scn('hide', 1, { row: Q }), watch: `Top right: the thick orange curve is the average, and the dashed purple one is row ${ROW}. Point at the thick curve to see one average. Then click the version “Linear model, x₂”: its thin curves are parallel.`,
        ask: ['The thick curve changes little. Can we leave x₂ out?', () => { const p = STEPS.pd(); return `No. Shuffling x₂ raises the error by ${f2(imp('boost').mean[1])}, so the model does use it. It pushes some rows up (${f2(p.U)}) and others down (${f2(-p.V)}), and the average hides both. Look at the thin curves too.`; }] },

      { id: 'shap', short: 'Shapley values', title: 'Shapley values: a fair share', color: 'blue', choose: 'the row to explain, and the background rows',
        def: 'A <b>Shapley value</b> is the fair share of one feature in one prediction. All shares together make up exactly the difference between this prediction and the average prediction.',
        idea: 'Think of the features as players who join a team one after the other. What a player adds can depend on who is already there. So let them join in <b>every order</b>, and average what each one adds.',
        sym: '\\(S\\) is a <b>coalition</b>: the features that have joined. \\(v(S)\\) is the average prediction over the background rows when the features in \\(S\\) are set to the values of the explained row \\(x\\). \\(\\varnothing\\) means nobody, and \\(S\\cup\\{j\\}\\) is \\(S\\) with feature \\(j\\) added. The sum runs over all coalitions without \\(j\\). \\(w_S\\) is the fraction of the orders in which exactly \\(S\\) comes before \\(j\\). \\(|S|\\) is the size of \\(S\\), \\(d\\) the number of features, \\(3!=3\\cdot 2\\cdot 1\\) and \\(0!=1\\). \\(\\mathrm{E}f\\) is the average prediction, also called the <b>base</b>.',
        good: 'shares that add up exactly, even when features act together', bad: () => `many features. Three have ${2 ** 3} coalitions, but 20 have ${(2 ** 20).toLocaleString('en-US')}. The library SHAP (SHapley Additive exPlanations) estimates the values, or uses shortcuts for trees.`,
        set: { mx: 'shap', row: Q }, run: 'Normal', watch: () => `Wait for “Done”, then press Replay. The four coalitions without x₁ are added one by one until φ = ${f(shap('boost').phi[0], 4)}. The lab rounds only for display, so last digits can differ. Then press x₂: what does it add when x₁ is there?`,
        ask: ['The rule multiplies x₁ and x₂. Who gets the credit for the product?', () => { const r = shap('rule').phi, b = shap('boost').phi, L = T0(), p = A.shapley({ predict: x => 2 * x[0] * x[1] }, L.D.Xte[Q], L.BG).phi; return `Both, but not in equal parts. For the product 2x₁x₂ alone, x₁ gets ${f2(p[0])} and x₂ gets ${f2(p[1])} in row ${ROW}. The split depends on the row and on the background. For the whole rule, the same recipe gives the shares ${f2(r[0])}, ${f2(r[1])} and ${f2(r[2])}. The trees give ${f2(b[0])}, ${f2(b[1])} and ${f2(b[2])}, which is close.`; }] },

      { id: 'rows', short: 'Global and local', title: 'One feature, three different answers', color: 'purple',
        def: 'A <b>global</b> number says how much the model relies on a feature over all rows. A <b>local</b> number says what the feature does in one row. Both can be right and look very different.',
        idea: 'We take three test rows in which \\(x_2\\) is high, and ask for its Shapley value in each. The rule contains \\(2x_1x_2\\), so the effect of \\(x_2\\) depends on \\(x_1\\).',
        sym: '\\(\\varphi_2\\) is the Shapley value of \\(x_2\\): its share in the prediction of one row, compared with the average prediction. The lab calls it φ. Above 0 it pushes the prediction up, below 0 down.',
        facts: () => [['Global question', '“Which columns does the model need?” Use the importance, or the mean size of the Shapley values.'], ['Local question', '“Why this prediction?” Use the Shapley values of that row.'], ['A common mistake', 'telling one person “x₂ is important for the model, so it decided your case”. In this row it may have done nothing.', 'b']],
        scn: ['row'], set: scn('row', 0), watch: 'Bottom left: the bar of x₂ pushes the prediction up. Click the versions “It does nothing” and “It pushes down”. The importance at the top left stays the same, because the model is the same.',
        ask: ['Why does x₂ not get exactly the value of the product?', () => { const s = STEPS.rows(), r = s.r[0]; return `Row ${s.at[0] + 1}: the product 2x₁x₂ is ${f2(2 * r.x[0] * r.x[1])}, and the share of x₂ is ${f2(r.phi[1])}. The product belongs to both features, so x₁ gets a part of it. The Shapley value also starts from the average prediction, not from 0. And the trees learned the rule only in part.`; }] },

      { id: 'lime', short: 'LIME', title: 'LIME: a straight line nearby', color: 'purple', choose: 'the <b>kernel width σ</b> and the number of samples',
        def: '<b>LIME</b> (Local Interpretable Model-agnostic Explanations) explains one prediction with a simple model, here a <b>straight line</b> that imitates the complicated model near one row.',
        idea: 'A complicated model is hard to describe everywhere. Close to one row, a simple line may be good enough. Its slopes are the explanation.',
        sym: '\\(z_i\\) is a made-up row (a <b>sample</b>) and \\(w_i\\) its weight. \\(d_i\\) is its distance to the explained row in <b>standard units</b>: 1 means one standard deviation. \\(\\sigma\\) is the <b>kernel width</b>, and \\(e\\approx 2.718\\). \\(b_0\\) and \\(\\beta\\) are the constant and the slopes of the line. \\(\\beta^{\\top}z_i\\) means: each slope times its feature, added up. \\(r_i\\) is what the line gets wrong. \\(\\min\\) means: pick the line with the smallest sum. \\(x_j\\) is the value of feature \\(j\\) in the explained row, and \\(\\bar x_j\\) is the mean of feature \\(j\\) in the training rows. With several features the “line” is really a flat plane.',
        good: 'a quick look near one row, also for text and images', bad: 'staying the same: the answer depends on σ and on the random samples',
        set: { mx: 'lime', row: Q }, run: 'Normal', watch: `Big dots are close to row ${ROW} and pull the line. The dashed curve is the model when only x₁ changes. Drag Kernel width and press New samples. The bars below compare LIME with Shapley.`,
        ask: ['What goes wrong with a very narrow or a very wide kernel?', () => { const n = lime('boost', 0.2), l = lime('boost'), w = lime('boost', 4); return `Narrow: few samples count. At σ = 0.2 the weights are worth only about ${f1(n.ess)} full samples of ${NS}. Slopes from so few are not reliable, so below 4 the lab shows “no fit”. At σ = ${f1(WID)} it is ${f(l.ess, 0)}. Wide: far samples count almost as much as near ones (${f(w.ess, 0)} at σ = 4), so the line says less about this row. The slope of x₂ goes from ${f2(l.beta[1])} at σ = ${f1(WID)} to ${f2(w.beta[1])} at σ = 4.`; }] },

      { id: 'stable', short: 'Is LIME stable?', title: 'Ask LIME twice', color: 'orange', choose: 'the number of samples and the kernel width σ',
        def: 'An explanation is <b>stable</b> if you get nearly the same one when you ask again. LIME uses random samples, so you have to check this.',
        idea: 'Repeat LIME with new samples and look at the spread of its slopes. Then change the kernel width. The rule is known here, so we can also check whether the slopes are right: at a row, the slope of \\(3x_1+2x_1x_2\\) along \\(x_1\\) is \\(3+2x_2\\), and along \\(x_2\\) it is \\(2x_1\\).',
        sym: '\\(\\beta^{(1)}\\) is the slope from the first run and \\(\\beta^{(20)}\\) the one from the last. \\(n\\) is the number of samples, and \\(\\propto\\) means: grows and shrinks with. \\(\\sigma\\) is the kernel width, \\(d_i\\) the distance of sample \\(i\\) and \\(w_i\\) its weight. The <b>true</b> slope is the slope of the rule at this row. The trees learned the rule only in part.',
        good: 'a check that takes a second: press New samples a few times', bad: 'telling right from wrong: a calm answer can still be far from the truth',
        scn: ['draws', 'width'], set: scn('draws', 0), watch: 'Bottom right: press New samples a few times and watch the dashed LIME bars jump, while the Shapley bars stay. Then click “600 samples” and try again. The scenario “How near is near?” does the same with the width.',
        ask: ['Does Shapley have this problem?', () => `Not here. The lab adds up all ${2 ** 3} coalitions exactly, so asking again gives the same numbers. But the background rows are a random choice as well, and programs for many features only estimate the values from random coalitions. Then the same check is due.`] },

      { id: 'choose', short: 'Pick a tool', title: 'Which tool for which question?', color: 'gold',
        def: '<b>Choosing an explanation</b> starts with the question. Do you ask about the whole model or about one prediction? Do you want to know how much, or in which direction?',
        idea: 'Back to the first table: three features, no copy, no leak. We look at one feature, \\(x_2\\), with four tools on three models (k-NN with k = 10). The number under each picture is what the tool says about \\(x_2\\). Click a picture to open it in the lab, then press Run.',
        table: { metric: 'x₂', rows: Object.keys(MODEL).map(k => [k, MODEL[k]]), cols: Object.keys(TOOL).map(t => [t, TOOL[t].name, TOOL[t].color]),
          score: (k, t) => TOOL[t].v(k), show: v => sg(rd(v, 2) === 0 ? 0 : v), hi: () => false, draw: cellPic,
          set: (k, t) => Object.assign({ row: Q, f: 1 }, k === 'boost' ? {} : { m: k }, k === 'knn' ? { k: 10 } : {}, t === 'shap' || t === 'lime' ? { mx: t } : {}),
          watch: (k, t) => `${{ linear: 'The linear model', boost: 'The boosted trees', knn: 'k-nearest neighbors' }[k]}: press <b>Run</b> first. ${{ imp: 'Then read the bar of x₂ at the top left.', pd: 'Then look at the thin and the thick curves at the top right.', shap: 'Then press the button x₂ and Replay.', lime: 'Then click x₂ in the lower chart: the upper one shows the line along x₂.' }[t]}`,
          note: () => `The strong bar is x₂, the pale bars are x₁ (above) and x₃ (below). Importance: rise of the MSE. Partial dependence: change of the average prediction over the grid. Shapley and LIME: the Shapley value and the LIME contribution of x₂ in row ${ROW}. Test R²: linear ${f2(r2('linear'))}, trees ${f2(r2('boost'))}, k-NN ${f2(r2('knn'))}. This is a look, not a way to choose a model: choose on validation data. For the linear model every tool says about 0: it has no place for the product. The tools are right about the model, and the model is wrong about the world.` },
        tree: { q: 'What do you ask about?', ways: [
          ['The whole model', 'What do you want to know?', [['Which columns count', 'Permutation importance', 'teal'], ['Direction and shape', 'Partial dependence', 'orange'], ['Do rows differ?', 'ICE curves', 'orange']]],
          ['One prediction', 'What do you need?', [['Exact shares, few features', 'Shapley values', 'blue'], ['A quick look nearby', 'LIME', 'purple'], ['What if one value changes?', 'its ICE curve', 'orange']]]] },
        own: '<b>On your own table:</b> press “Your data…” and choose the number to predict. The lab keeps at most five other columns: one you pick, and those that correlate most with that number in the training rows. Check the test R² first: explaining a bad model tells you little about the data. Then look at the columns (lessons 4 and 5), at the importance, at the curves of the top features, and last at single rows. Use two tools. Where they disagree, look closer.',
        set: { m: 'linear', f: 1, row: Q }, run: 'Slow',
        watch: 'The first table again, without copy and leak, but with a linear model. All four plots say that x₂ hardly counts, although it is in the rule. Now press Trees, then Run, and compare.',
        ask: ['Two good models give different explanations. Which one is right?', () => `Each can be right about its own model. The trees and k-NN predict almost equally well here (test R² ${f2(r2('boost'))} and ${f2(r2('knn'))}), but x₂ gets the importance ${f2(imp('boost').mean[1])} in one and ${f2(imp('knn').mean[1])} in the other. If several good models agree on a feature, that is a stronger hint about the data. It is still not a proof of cause and effect.`] }
    ],
    words: [['Step, Reset', 'Step does one piece of the run (one tree, or one shuffle of every column); Reset goes back to the untrained model'], ['Slow, Normal, Fast', 'the speed of the run; the result is the same'], ['min to max of the shuffles', 'the thin line on an importance bar: from the smallest to the largest single rise'], ['feature', 'an input column of the table'], ['target (y)', 'the number to predict'], ['held-out or test rows', 'rows the model did not see in training'], ['prediction f(x)', 'the answer of the model for the row x'], ['test R² (coefficient of determination)', '1 is perfect, 0 is no better than always saying the mean'], ['test MSE (mean squared error)', 'the average of the squared errors on the test rows'], ['noise', 'random changes that no model can predict'], ['shuffles', 'the tile counts how often every column has been shuffled'], ['spread (standard deviation)', 'how far values typically lie from their mean'], ['ridge regression', 'the linear model of the lab; a small penalty keeps the weights from growing too large'], ['gradient step', 'a small change of the weights that lowers the error; one Step of the linear model does ten'], ['depth-2 tree', 'a tree that asks two questions in a row, such as “is x₁ below 0.5?”'], ['neighbors k', 'how many similar rows k-NN averages'], ['PD(z)', 'partial dependence: the average prediction with one feature set to z'], ['decile', 'one of nine values that cut the sorted data into ten equal parts'], ['interaction', 'the effect of one feature depends on another'], ['coalition', 'a group of features that have joined'], ['∅ (none)', 'the empty coalition'], ['background', 'typical rows that fill in the features which have not joined'], ['base, E f', 'the average prediction over the background rows'], ['efficiency', 'the property that the base and all Shapley values add up to the prediction'], ['waterfall', 'the chart that goes from the base to the prediction, one share at a time'], ['weight × gain', 'in Inside Shapley: what a feature adds to a coalition, times the fraction of the orders'], ['kernel', 'the rule that turns a distance into a weight'], ['Default width', '0.75 · √d for d features, the default of the lime package'], ['samples that count', 'the effective number of samples: 300 equal weights count as 300, a few large ones as a few'], ['weighted R²', 'how well the line of LIME fits the nearby samples; 1 is perfect'], ['New table', 'draws another table by the same rule'], ['Training rows', 'in the settings: shuffle the rows the model was trained on, not the held-out ones'], ['Shuffle x₁ and its copy together', 'each row keeps a matching pair of values'], ['overfitting', 'the model fits the noise of its training rows, too'], ['no fit', 'too few samples count for reliable slopes, so the lab hides them'], ['LIME contribution', 'slope times (value minus training mean) for one feature'], ['validation data', 'rows set aside for comparing models, so that the test rows are used once, at the end'], ['near-copy', 'x₁ plus a little noise'], ['leaky column', 'y plus a little noise, recorded after the fact'], ['mean ± spread', 'in the Inspector: the importance and the standard deviation of the single shuffles']]
  };
  TUT.lessons.forEach(l => { l.steps = STEPS[l.id]; l.pick = PICK[l.id]; if (l.table) l.work = RULE; });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  const CL = [undefined, { copy: true }];
  TUT.warm = CL.map(o => () => imp('boost', o)).concat(() => imp('linear'), [0, 1, 2, 3].map(p => () => part('knn', null, p)), ['linear', 'boost', 'knn'].flatMap(k => [() => pdOf(k), () => shap(k), () => lime(k)]), () => PICK.lime(), [0, 1, 2].map(i => () => sm('train', i)), [0, 1, 2].map(i => () => sm('copy', i)), () => sm('leak', 1), allPhi, () => FIVE(0), () => FIVE(1), Object.keys(STEPS).map(k => () => STEPS[k]()), RULE);
  TUT._check = { STEPS, RULE, imp, r2, shap, pdOf, lime, near, FIVE, allPhi };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).explain = TUT;
})();
