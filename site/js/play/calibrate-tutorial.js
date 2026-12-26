/* The tutorial of the Calibration and conformal lab: the content only (tutorial.js lays it out). It teaches from zero what an honest
   probability is, how to measure and repair one, and how to give a range with a hit rate, so the lab can be used without the notes.
   Every picture and every number is computed here with calibrate-algo.js, on the same made-up data, seeds and settings the
   "Show it in the lab" buttons open (500 validation rows with seed 11, 2,000 test rows with seed 99), so tutorial and lab agree. */
(function () {
  'use strict';
  const K = PG.tut, A = window.PGA.calibrate, { f, N, W, same, rd } = K, once = K.memo();
  const f1 = v => f(v, 1), f2 = v => f(v, 2), f3 = v => f(v, 3), f4 = v => f(v, 4), int = v => v.toLocaleString('en-US'), pc = v => f1(100 * v) + '%', plus = v => (v < 0 ? '− ' : '+ ') + f3(Math.abs(v));
  const sig = A.sig, mean = a => a.reduce((s, v) => s + v, 0) / a.length;

  /* ---------- the runs: part A ---------- */
  const data = kind => once('data' + kind, () => ({ V: A.makeA(kind, 500, A.VAL_SEED), T: A.makeA(kind, A.N_TEST, A.TEST_SEED) }));
  const fitOn = V => ({ T: A.fitT(V.z, V.y), P: A.fitPlatt(V.z, V.y), I: A.fitIso(V.z.map(sig), V.y) });
  const fits = kind => once('fits' + kind, () => fitOn(data(kind).V));
  const ev = (kind, m, M, bn) => once(['ev', kind, m, M, bn].join(), () => A.metrics(A.apply(m, fits(kind), data(kind).T.z), data(kind).T.y, M || 10, bn || 'width'));
  // rows of the test set that a map sends to 0 or 1, how many of them are wrong, and what these add to the mean log loss
  const ends = (p, y) => { let n = 0, bad = 0; p.forEach((v, i) => { if (v === 0 || v === 1) { n++; bad += v !== y[i]; } }); return { n, bad, cost: -bad * Math.log(A.EPS) / p.length }; };
  const SMALL = () => once('small', () => { const F = fitOn(A.makeA('under', 50, A.VAL_SEED)), T = data('under').T, ll = m => A.metrics(A.apply(m, F, T.z), T.y, 10).logloss; return { F, ends: ends(A.apply('iso', F, T.z), T.y), iso: ll('iso'), temp: ll('temp'), raw: ll('none') }; });
  // the odd shape with the 2,000 validation rows of its scenario (lesson 5)
  const WARP = () => once('warp2', () => fitOn(A.makeA('warp', 2000, A.VAL_SEED))), isoW = p => A.mapper('iso', WARP())(A.logit(Math.max(0.0005, Math.min(0.9995, p))));
  const evW = m => once('evw' + m, () => A.metrics(A.apply(m, WARP(), data('warp').T.z), data('warp').T.y, 10, 'width'));
  const ENDS = () => once('ends', () => ends(A.apply('iso', WARP(), data('warp').T.z), data('warp').T.y));
  // the timid model with nv validation rows: the mean log loss on the test rows over 20 validation draws (lesson 6)
  const NS = [50, 100, 200, 500, 1000, 2000], LUCK = n => once('luck' + n, () => { const T = data('under').T, o = { temp: [], iso: [] }; for (let s = 0; s < 20; s++) { const F = fitOn(A.makeA('under', n, A.VAL_SEED + 1000 * s)); Object.keys(o).forEach(m => o[m].push(A.metrics(A.apply(m, F, T.z), T.y, 10).logloss)); } return { temp: mean(o.temp), iso: mean(o.iso), worse: o.iso.filter(v => v > ev('under', 'none').logloss).length }; });
  // the ECE of the true chances, which no model can beat (lesson 3)
  const MS = [3, 5, 10, 15, 25], BEST = (M, n) => once(['best', M, n].join(), () => { const T = data('over').T, k = n || T.y.length; return A.metrics(T.z.slice(0, k).map(z => A.truth('over', sig(z))), T.y.slice(0, k), M, 'width').ece; });
  // a scenario of the lab: its link, and the numbers of its versions
  const scn = (key, i, more) => { const s = A.scenario(key); const o = Object.assign({ sn: key, sv: s.variants[i].key }, A.scenarioSet(s, i), more || {}); Object.keys(o).forEach(k => { if (o[k] == null) delete o[k]; }); return o; };
  const VER = (key, i) => once(['ver', key, i].join(), () => A.measure(A.full(A.scenarioSet(A.scenario(key), i))));
  const DR = d => once('dr' + d, () => A.runB(A.secModel(), A.secSplit(200, 0, d), 0.1, 'abs'));
  const TRUE = kind => once('true' + kind, () => { const T = data(kind).T; return A.metrics(T.z.map(z => A.truth(kind, sig(z))), T.y, 10).ece; });
  // lesson 1: the followed test example, one whose rounded numbers give the rounded probability
  const ONE = () => once('one', () => { const z = data('over').T.z, i = K.pickBest(z.length, i => { const p = sig(z[i]), e = Math.exp(-z[i]); return p >= 0.7 && p < 0.8 && same(Math.exp(-rd(z[i], 2)), e, 2) && same(1 / (1 + rd(e, 2)), p, 2); }, i => Math.abs(sig(z[i]) - 0.75)); return { i, z: z[i], p: sig(z[i]) }; });
  // lesson 4: what the maps make of a raw 0.90
  const P9 = 0.9, NINE = () => once('nine', () => { const F = fits('shift'), z = A.logit(P9), t = 1 / F.T.beta, u = z / t, v = F.P.a * z + F.P.b; return { z, t, u, a: F.P.a, b: F.P.b, v, pt: sig(u), pp: sig(v), tru: A.truth('shift', P9) }; });
  const valLL = () => once('valLL', () => { const V = data('shift').V, F = fits('shift'); return [A.nllT(V.z, V.y, 1), A.nllT(V.z, V.y, 1 / F.T.beta), A.plattNLL(V.z, V.y, F.P.a, F.P.b)]; });
  const nll = () => once('nll', () => { const V = data('shift').V, o = []; for (let i = 0; i <= 60; i++) { const g = -0.2 + 1.2 * i / 60; o.push([g, A.nllT(V.z, V.y, 10 ** g)]); } return o; });
  // lesson 5: pool adjacent violators on the first ten validation rows, stopped after n scores
  const TEN = n => once('ten' + n, () => { const V = data('warp').V, S = A.isoInit(V.z.slice(0, 10).map(sig), V.y.slice(0, 10)); A.isoStep(S, n); return S; });
  /* ---------- the runs: part B ---------- */
  const model = () => once('model', A.secModel), AL = 0.1;
  const run = (n, s, mode) => { const sp = A.secSplit(n, s); return A.runB(model(), sp, AL, mode); };
  const B20 = () => once('b20', () => run(20, 0, 'abs')), B200 = mode => once('b200' + mode, () => run(200, 0, mode));
  // the coverage of splits 1 to 1,000, as Repeat draws them; 250 at a time
  const part = (n, mode, q) => once(['part', n, mode, q].join(), () => { const o = []; for (let s = 250 * q; s < 250 * (q + 1); s++) { const r = run(n, s, mode); o.push([r.cov, r.covL, r.covR, r.width]); } return o; });
  const many = (n, mode) => once(['many', n, mode].join(), () => { const o = [0, 1, 2, 3].flatMap(q => part(n, mode, q)), c = o.map(r => r[0]); return { c, cov: mean(c), L: mean(o.map(r => r[1])), R: mean(o.map(r => r[2])), width: mean(o.map(r => r[3])), below: A.shareBelow(c, 1 - AL), lo: Math.min(...c), hi: Math.max(...c) }; });
  // the same recipe for classes: score = 1 − probability of the right class (validation rows), sets for the test rows
  const SETS = () => once('sets', () => { const { V, T } = data('over'), s = V.z.map((z, i) => 1 - (V.y[i] ? sig(z) : sig(-z))), q = A.quantile(s, AL), p = T.z.map(sig); let hit = 0, both = 0; p.forEach((v, i) => { const one = v >= 1 - q, zero = 1 - v >= 1 - q; hit += T.y[i] ? one : zero; both += one && zero; }); return { q, k: A.kOf(s.length, AL), n: s.length, p, hit: hit / p.length, both: both / p.length }; });

  /* ---------- drawing ---------- */
  const T01 = [[0, '0'], [0.5, '0.5'], [1, '1']], UNIT = { x0: 0, x1: 1, y0: 0, y1: 1 };
  const say = (ctx, s, x, y, C, o) => PG.text(ctx, s, x, y, Object.assign({ C, size: 12, bold: true, halo: true }, o || {}));
  const unit = (ctx, w, h, C, x, y) => { const v = K.axes(ctx, w, h, C, UNIT, { x, y, xt: T01, yt: T01 }); K.seg(ctx, v, [0, 0], [1, 1], C.ink2, 1.3, [5, 4]); return v; };
  const mark = (ctx, v, x, y, C, color, shape, r) => PG.marker(ctx, v.X(x), v.Y(y), r || 5.5, shape || 0, color, C.ink, 1.8);
  // bars up to the share of 1s and the gap boxes, as in the lab. on = the bin that stands out
  function relBars(ctx, v, bins, C, on) {
    bins.forEach((q, i) => {
      if (!q.n) return; const x0 = v.X(q.lo) + 1, bw = v.X(q.hi) - v.X(q.lo) - 2, hot = on == null || on === i, y1 = v.Y(q.frac), yb = v.Y(0), t = v.Y(Math.max(q.conf, q.frac)), g = Math.abs(v.Y(q.conf) - y1), col = q.conf > q.frac ? C.rose : C.gold;
      ctx.fillStyle = PG.rgba(C.blue, hot ? 0.42 : 0.14); ctx.fillRect(x0, y1, bw, yb - y1); ctx.fillStyle = PG.rgba(col, hot ? 0.5 : 0.2); ctx.fillRect(x0, t, bw, g);
      if (hot) { ctx.strokeStyle = C.blue; ctx.lineWidth = 1.4; ctx.strokeRect(x0, y1, bw, yb - y1); ctx.strokeStyle = col; ctx.setLineDash([3, 2]); ctx.strokeRect(x0, t, bw, g); ctx.setLineDash([]); }
    });
  }
  const relLine = (ctx, v, bins, C, color, shape, dash, r) => { const p = bins.filter(q => q.n).map(q => [q.conf, q.frac]); K.line(ctx, v, p, color, 2, dash); p.forEach(q => PG.marker(ctx, v.X(q[0]), v.Y(q[1]), r || 4, shape, color, C.surface, 1.2)); };
  const curveOf = (kind, m) => { const g = A.mapper(m, fits(kind)); return p => g(A.logit(Math.max(0.0005, Math.min(0.9995, p)))); };
  // the axes of a calibration map, with the diagonal (no change) and the true chance
  const mapAxes = (ctx, w, h, C, kind) => { const v = unit(ctx, w, h, C, 'raw probability p', 'after the map'); K.curve(ctx, v, p => A.truth(kind, p), C.green, 2.4, [9, 3, 2, 3]); return v; };
  // part B: the model's curve with a frame of its own
  const bandAxes = (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 10, y0: -2.5, y1: 9.5 }, { x: 'input x', y: 'output y', xt: [[0, '0'], [5, '5'], [10, '10']], yt: [[0, '0'], [4, '4'], [8, '8']] }); return v; };
  const band = (ctx, v, half, C, color, dash) => { const m = model(), xs = Array.from({ length: 61 }, (_, i) => i / 6), up = xs.map(x => [x, m.mu(x) + half(x)]), dn = xs.map(x => [x, m.mu(x) - half(x)]); if (!dash) { ctx.beginPath(); up.concat(dn.slice().reverse()).forEach((p, i) => (i ? ctx.lineTo(v.X(p[0]), v.Y(p[1])) : ctx.moveTo(v.X(p[0]), v.Y(p[1])))); ctx.closePath(); ctx.fillStyle = PG.rgba(color, 0.16); ctx.fill(); } K.line(ctx, v, up, color, 1.8, dash); K.line(ctx, v, dn, color, 1.8, dash); };
  const muLine = (ctx, v, C) => K.curve(ctx, v, model().mu, C.ink, 2.4);

  // hit rates of many bands as shares, in bins of one percent
  const covAxes = (ctx, w, h, C, top) => { const v = K.axes(ctx, w, h, C, { x0: 0.69, x1: 1.025, y0: 0, y1: top }, { x: 'hit rate of a band', y: 'share of the draws', xt: [[0.7, '70%'], [0.8, '80%'], [0.9, '90%'], [1, '100%']] }); K.seg(ctx, v, [0.9, 0], [0.9, top], C.ink, 1.5, [5, 4]); return v; };
  const covHist = (ctx, v, cs, color, dash) => { const H = new Array(31).fill(0); cs.forEach(c => { H[Math.max(0, Math.min(30, Math.floor((c - 0.69) * 100 + 1e-9)))] += 1 / cs.length; }); H.forEach((n, i) => { if (!n) return; const x = v.X(0.69 + i / 100), bw = v.sx * 0.01 - 1; ctx.fillStyle = PG.rgba(color, 0.45); ctx.fillRect(x + 0.5, v.Y(n), bw, v.Y(0) - v.Y(n)); ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.setLineDash(dash ? [3, 2] : []); ctx.strokeRect(x + 0.5, v.Y(n), bw, v.Y(0) - v.Y(n)); ctx.setLineDash([]); }); };

  /* ---------- the lessons, step by step ---------- */
  const STEPS = {
    start() {
      const o = ONE(), { T } = data('over'), p = T.z.map(sig), b = ev('over', 'none').bins[7], ones = Math.round(b.n * b.frac), e = Math.exp(-o.z), inB = v => v >= 0.7 && v < 0.8;
      return { ok: o.i >= 0 && same(1 / (1 + rd(e, 2)), o.p, 2) && same(ones / b.n, b.frac, 3) && b.idx.includes(o.i), b, ones, list: [
        { t: 'Score', d: 'The model reads one example and gives a number.', alt: 'A histogram of 2,000 scores, with the followed example marked', tex: 'z\\in(-\\infty,\\infty)',
          draw: (ctx, w, h, C) => { const H = new Array(16).fill(0); T.z.forEach(z => { H[Math.max(0, Math.min(15, Math.floor(z + 8)))]++; }); const v = K.axes(ctx, w, h, C, { x0: -8, x1: 8, y0: 0, y1: Math.max(...H) * 1.22 }, { x: 'score z', y: 'how many examples', xt: [[-5, '−5'], [0, '0'], [5, '5']] }); H.forEach((n, i) => { ctx.fillStyle = PG.rgba(C.slate, 0.42); ctx.fillRect(v.X(i - 8) + 0.5, v.Y(n), v.X(1) - v.X(0) - 1, v.Y(0) - v.Y(n)); }); K.seg(ctx, v, [o.z, 0], [o.z, Math.max(...H) * 1.08], C.purple, 3); say(ctx, `z = ${f2(o.z)}`, v.X(o.z) + 6, v.Y(Math.max(...H) * 1.12), C, { color: C.purple }); },
          n: [`Follow one test example. Its score is ${N(`z = ${f2(o.z)}`)}.`, 'Above 0 speaks for class 1 (say, “spam”), below 0 for class 0.'] },
        { t: 'Probability', d: 'An S-shaped curve turns the score into a number from 0 to 1.', alt: 'The sigmoid curve, with the score going up to it and across to the probability', tex: 'p=\\sigma(z)=\\frac{1}{1+e^{-z}}',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -6, x1: 6, y0: 0, y1: 1.08 }, { x: 'score z', y: 'probability p', xt: [[-5, '−5'], [0, '0'], [5, '5']], yt: T01 }); K.curve(ctx, v, sig, C.ink, 2.4); K.seg(ctx, v, [o.z, 0], [o.z, o.p], C.purple, 2, [4, 3]); K.seg(ctx, v, [o.z, o.p], [-6, o.p], C.purple, 2, [4, 3]); mark(ctx, v, o.z, o.p, C, C.purple); say(ctx, `p = ${f2(o.p)}`, v.X(-5.6), v.Y(o.p) - 11, C, { color: C.purple }); },
          n: [`${W(`e^(−${f2(o.z)}) = ${f2(e)}`)}`, `${W(`1 / (1 + ${f2(e)}) = ${f2(o.p)}`)}`, 'The model says: “75% sure that this is class 1.”'] },
        { t: 'Gather', d: 'One example cannot test a promise. Collect all with a similar p.', alt: 'All 2,000 test examples as dots, with those between 0.7 and 0.8 highlighted', tex: '0.7\\le p<0.8',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, UNIT, { x: 'probability p', y: '2,000 test examples', xt: [[0, '0'], [0.5, '0.5'], [0.7, '0.7'], [0.8, '0.8'], [1, '1']].filter(t => t[0] !== 0.5) }); ctx.fillStyle = PG.rgba(C.gold, 0.25); ctx.fillRect(v.X(0.7), v.Y(1), v.X(0.8) - v.X(0.7), v.Y(0) - v.Y(1)); p.forEach((q, i) => { const on = inB(q); ctx.beginPath(); ctx.arc(v.X(q), v.Y((i + 0.5) / p.length), on ? 1.9 : 1.1, 0, 7); ctx.fillStyle = on ? C.purple : PG.rgba(C.slate, 0.45); ctx.fill(); }); K.ring(ctx, v, [o.p, (o.i + 0.5) / p.length], C, 6); },
          n: [`${N(b.n)} examples lie in this strip. Their average is ${N(`p = ${f3(b.conf)}`)}.`, 'Our example (ring) is one of them. Such a strip is called a <b>bin</b>.'] },
        { t: 'Count', d: 'How many of them really are class 1?', alt: `${b.n} marks: ${ones} circles for class 1 and ${b.n - ones} squares for class 0`, tex: `\\frac{${ones}}{${b.n}}=${b.frac.toFixed(3)}`,
          draw: (ctx, w, h, C) => { const nc = 15, u = (w - 20) / nc, y0 = 30; for (let i = 0; i < b.n; i++) PG.marker(ctx, 10 + (i % nc + 0.5) * u, y0 + (Math.floor(i / nc) + 0.5) * u * 1.02, u * 0.33, i < ones ? 0 : 1, i < ones ? C.teal : C.orange); say(ctx, `class 1: ${ones}`, 12, 15, C, { color: C.teal }); say(ctx, `class 0: ${b.n - ones}`, w - 12, 15, C, { color: C.orange, align: 'right' }); },
          n: [`Promised: about ${N('75%')}. Came true: ${N(`${Math.round(100 * b.frac)}%`)}.`, 'The model promised too much. It is <b>overconfident</b> here.'] }] };
    },
    ece() {
      const m = ev('over', 'none'), b = m.bins, q = b[9], ones = Math.round(q.n * q.frac), gap = Math.abs(q.gap), sh = b.map(x => x.w * Math.abs(x.gap)), g4 = rd(q.conf, 4) - rd(q.frac, 4);   // g4: the gap of the printed numbers
      return { ok: same(ones / q.n, q.frac, 4) && Math.abs(g4 - gap) < 1e-4 && same(q.n / m.n * rd(g4, 4), sh[9], 4) && same(sh.reduce((s, v) => s + rd(v, 4), 0), m.ece, 4), m, sh, list: [
        { t: 'Cut', d: 'Cut 0 to 1 into M bins of equal width and sort the test examples into them.', alt: 'A histogram of the test examples in ten bins; the last one is highlighted', tex: 'm=\\min(M,\\ \\lfloor pM\\rfloor+1)',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: 0, y1: 560 }, { x: 'probability p', y: 'examples in the bin', xt: T01, yt: [[0, '0'], [250, '250'], [500, '500']] }); b.forEach((x, i) => { ctx.fillStyle = PG.rgba(i === 9 ? C.teal : C.slate, i === 9 ? 0.8 : 0.4); ctx.fillRect(v.X(x.lo) + 1, v.Y(x.n), v.X(x.hi) - v.X(x.lo) - 2, v.Y(0) - v.Y(x.n)); }); say(ctx, String(q.n), v.X(0.95), v.Y(q.n) - 9, C, { align: 'center', mono: true }); },
          n: [`Here ${N('M = 10')}. An example with ${N('p = 0.96')} goes to bin ${W('⌊9.6⌋ + 1 = 10')}.`, `Bin 10 is the fullest: ${N(q.n)} of ${int(m.n)}.`] },
        { t: 'Compare', d: 'In each bin: the average promise against the share that came true.', alt: 'The reliability diagram, with the last bin highlighted', tex: '|\\text{frac}(B_m)-\\text{conf}(B_m)|',
          draw: (ctx, w, h, C) => { const v = unit(ctx, w, h, C, 'mean p in the bin', 'share of class 1'); relBars(ctx, v, b, C, 9); say(ctx, 'gap', v.X(0.88), v.Y(0.93), C, { align: 'right', color: C.rose }); },
          n: [`Promise, <b>conf</b>: ${N(f4(q.conf))}. Came true, <b>frac</b>: ${W(`${ones} / ${q.n} = ${f4(q.frac)}`)}.`, `Gap: ${W(`${f4(q.conf)} − ${f4(q.frac)} = ${f4(g4)}`)}`] },
        { t: 'Weight', d: 'A bin counts as much as its share of the examples.', alt: 'Ten rectangles: width is the share of the examples, height is the gap', tex: '\\frac{|B_m|}{n}\\cdot\\text{gap}_m',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: 0, y1: 0.225 }, { x: 'share of the examples', y: 'gap', xt: T01, yt: [[0, '0'], [0.1, '0.1'], [0.2, '0.2']] }); let x = 0; b.forEach((r, i) => { const g = Math.abs(r.gap); ctx.fillStyle = PG.rgba(i === 9 ? C.teal : C.slate, i === 9 ? 0.75 : i % 2 ? 0.5 : 0.3); ctx.fillRect(v.X(x) + 0.5, v.Y(g), v.X(r.w) - v.X(0) - 1, v.Y(0) - v.Y(g)); x += r.w; }); say(ctx, 'bin 10', v.X(1 - q.w / 2), v.Y(gap) - 9, C, { align: 'center' }); },
          n: [`${W(`${q.n} / ${int(m.n)} · ${f4(g4)} = ${f4(sh[9])}`)}`, 'Width times height: the area of the marked box.'] },
        { t: 'Add up', d: 'Add the areas of all bins.', alt: 'Ten bars, the part of every bin in the error', tex: '\\begin{gathered}\\text{ECE}=\\\\ \\sum_{m=1}^{M}\\frac{|B_m|}{n}\\,\\text{gap}_m\\end{gathered}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, sh.map((s, i) => ({ name: `bin ${i + 1}`, v: s, text: f4(s), color: i === 9 ? C.teal : C.slate, on: i === 9 ? true : undefined })), { name: 50, num: 50 }),
          n: [`The ten parts add up to ${N(`ECE = ${f4(m.ece)}`)}.`, `On average, the promise and the outcome of a bin are ${N(f3(m.ece))} apart.`] }] };
    },
    scale() {
      const q = NINE(), L = valLL(), R = ev('shift', 'none'), a = ev('shift', 'temp'), b = ev('shift', 'platt'), tz = 0.55 * rd(q.z, 3) - 0.9;
      return { ok: same(sig(rd(tz, 2)), q.tru, 2) && same(Math.log(9), q.z, 3) && same(rd(q.z, 3) / rd(q.t, 3), q.u, 2) && same(sig(rd(q.u, 2)), q.pt, 2) && same(rd(q.a, 3) * rd(q.z, 3) + rd(q.b, 3), q.v, 2) && same(sig(rd(q.v, 2)), q.pp, 2), R, a, b, list: [
        { t: 'Back to the score', d: 'The model says 0.90. Undo the S-curve to get its score.', alt: 'The diagonal means no change; the green dashed curve is the true chance, far below it at 0.90', tex: 'z=\\ln\\frac{p}{1-p}',
          draw: (ctx, w, h, C) => { const v = mapAxes(ctx, w, h, C, 'shift'); K.seg(ctx, v, [P9, P9], [P9, q.tru], C.rose, 2.4); mark(ctx, v, P9, P9, C, C.slate, 2); mark(ctx, v, P9, q.tru, C, C.green); say(ctx, 'no change', v.X(0.64), v.Y(0.78), C, { align: 'right', bold: false }); say(ctx, 'true chance', v.X(0.98), v.Y(0.12), C, { align: 'right', color: C.green }); },
          n: [`${W(`ln(0.90 / 0.10) = ${f3(q.z)}`)}. This number is called the <b>logit</b>.`, `The true chance is only ${N(f2(q.tru))}. We know it because the lab made the labels with ${W(`σ(0.55 z − 0.9) = σ(${f2(tz)})`)}.`] },
        { t: 'Temperature', d: 'Divide every score by one number T.', alt: 'The log loss for each temperature; it is lowest near 2.4', tex: '\\hat p=\\sigma(z/T)',
          draw: (ctx, w, h, C) => { const P = nll(), v = K.axes(ctx, w, h, C, { x0: -0.2, x1: 1, y0: 0.57, y1: 0.76 }, { x: 'T (log scale)', y: 'log loss on validation', xt: [[0, '1'], [Math.log10(2), '2'], [Math.log10(5), '5'], [1, '10']], yt: [[0.6, '0.6'], [0.7, '0.7']] }); K.clip(ctx, w, h, () => K.line(ctx, v, P.filter(p => p[1] <= 0.76), C.blue, 2.6)); mark(ctx, v, 0, L[0], C, C.slate, 2); mark(ctx, v, Math.log10(q.t), L[1], C, C.blue); say(ctx, 'raw', v.X(0) + 10, v.Y(L[0]) - 4, C); say(ctx, `T = ${f3(q.t)}`, v.X(Math.log10(q.t)), v.Y(L[1]) - 16, C, { align: 'center', color: C.blue }); },
          n: [`The lowest log loss on the validation rows is at ${N(`T = ${f3(q.t)}`)}.`, `${W(`${f3(q.z)} / ${f3(q.t)} = ${f2(q.u)}`)}`, `${W(`σ(${f2(q.u)}) = ${f2(q.pt)}`)}. Softer, still too high.`] },
        { t: 'Platt', d: 'Stretch the score and shift it: two numbers, a and b.', alt: 'The two fitted maps against the true chance; Platt follows it, temperature does not', tex: '\\hat p=\\sigma(a z+b)',
          draw: (ctx, w, h, C) => { const v = mapAxes(ctx, w, h, C, 'shift'); K.curve(ctx, v, curveOf('shift', 'temp'), C.blue, 2.2); K.curve(ctx, v, curveOf('shift', 'platt'), C.purple, 2.4, [7, 4]); mark(ctx, v, P9, q.pt, C, C.blue); mark(ctx, v, P9, q.pp, C, C.purple, 1); say(ctx, 'temperature', v.X(0.04), v.Y(0.62), C, { color: C.blue }); say(ctx, 'Platt', v.X(0.98), v.Y(0.12), C, { align: 'right', color: C.purple }); },
          n: [`Fitted: ${W(`a = ${f3(q.a)}, b = ${f3(q.b)}`)}.`, `${W(`${f3(q.a)} · ${f3(q.z)} ${plus(q.b)} = ${f2(q.v)}`)}`, `${W(`σ(${f2(q.v)}) = ${f2(q.pp)}`)}. That is close to the true ${N(f2(q.tru))}.`] },
        { t: 'Check', d: 'Judge both on test rows that no fit has seen.', alt: 'Reliability lines on the test set: Platt lies near the diagonal, temperature below it', rule: 'closer to the diagonal is better',
          draw: (ctx, w, h, C) => { const v = unit(ctx, w, h, C, 'mean p in the bin', 'share of class 1'); relLine(ctx, v, a.bins, C, C.blue, 0, []); relLine(ctx, v, b.bins, C, C.purple, 1, [7, 4]); say(ctx, 'Platt', v.X(0.36), v.Y(0.52), C, { align: 'right', color: C.purple }); say(ctx, 'temperature', v.X(0.98), v.Y(0.1), C, { align: 'right', color: C.blue }); },
          n: [`ECE raw: ${N(f3(R.ece))}`, `${K.dot('blue', 'temperature')}: ${N(f3(a.ece))}`, `${K.dot('purple', 'Platt')}: ${N(f3(b.ece))}`] }] };
    },
    iso() {
      const V = data('warp').V, F = WARP().I, S5 = TEN(5), S10 = TEN(10), S = TEN(10), g = isoW(0.6), tr = A.truth('warp', 0.6), y = S.m, val = A.isoValues(S10), bl = S10.blocks[1];
      // rows in order of p; blocks as thick lines at their mean; ring = the row that arrives
      const rows = (St, o) => (ctx, w, h, C) => {
        const v = K.axes(ctx, w, h, C, { x0: 0.4, x1: 10.6, y0: -0.1, y1: 1.18 }, { x: 'row, sorted by p', y: 'label', xt: [[1, '1'], [5, '5'], [10, '10']], yt: [[0, '0'], [1, '1']] }), n = St ? St.next : 0;
        y.forEach((l, i) => { ctx.globalAlpha = !St || i < n || i === o.next ? 1 : 0.3; PG.marker(ctx, v.X(i + 1), v.Y(l), 5, l ? 0 : 1, l ? C.teal : C.orange, C.surface, 1); ctx.globalAlpha = 1; });
        if (St) St.blocks.forEach(b => K.seg(ctx, v, [b.lo + 0.62, b.sum / b.w], [b.hi + 1.38, b.sum / b.w], C.rose, 4));
        if (o.next != null) { K.ring(ctx, v, [o.next + 1, y[o.next]], C, 9); PG.arrow(ctx, v.X(5.1), v.Y(0.9), v.X(5.85), v.Y(0.16), { color: C.ink, lw: 2 }); say(ctx, 'goes down', v.X(6.1), v.Y(0.55), C); }
        if (o.lab) say(ctx, f2(bl.sum / bl.w), v.X(7), v.Y(bl.sum / bl.w) - 12, C, { align: 'center', color: C.rose, mono: true });
      };
      return { ok: same(0.1 + 0.8 * 0.6 ** 3, tr, 3) && S.xs.length === 10 && S5.blocks.length === 2 && y[4] === 1 && y[5] === 0 && bl.w === 5 && bl.sum === 1 && S10.blocks.length === 3 && val[9] === 1, F, g, tr,
        loop: { from: 2, to: 3, ask: 'Is a row left?', back: 'Yes: take the next one', on: 'no' }, list: [
        { t: 'Sort', d: 'Put the validation rows in order of their raw p.', alt: 'Ten rows in order: four zeros, a one, four zeros, a one', tex: 'p_1\\le p_2\\le\\dots\\le p_n',
          draw: rows(null, {}),
          n: ['Ten rows, to see it by hand: the first ten in the lab’s data, then sorted.', `Their p: ${W(S.xs.map(f2).join(', '))}`, `Their labels: ${W(y.join(', '))}`] },
        { t: 'Take the next', d: 'Is it higher than the block before it? Then fine.', alt: 'The first five rows as two steps; row six arrives with label 0, below the step at 1', rule: 'steps may only go up',
          draw: rows(S5, { next: 5 }),
          n: ['Rows 1 to 4 are all 0: one block at height 0. Row 5 is 1: up, fine.', 'Row 6 is 0. That goes <b>down</b>: a violation.'] },
        { t: 'Pool', d: 'Merge the two blocks into their mean. Look back again.', alt: 'All ten rows as three steps at 0, 0.20 and 1', tex: '\\frac{\\text{ones in the block}}{\\text{rows in the block}}',
          draw: rows(S10, { lab: true }),
          n: [`Rows 5 and 6: ${W('(1 + 0) / 2 = 0.50')}`, `Rows 7, 8 and 9 are 0 too, so the block sinks: ${W('1/3 = 0.33, 1/4 = 0.25, 1/5 = 0.20')}`, 'Row 10 is 1: a new block.'] },
        { t: 'Read the map', d: 'The same with all 2,000 rows gives the calibration map.', alt: 'The fitted staircase of 2,000 rows follows the true chance', rule: 'raw p → height of the curve',
          draw: (ctx, w, h, C) => { const v = mapAxes(ctx, w, h, C, 'warp'); K.curve(ctx, v, isoW, C.rose, 2.6); K.seg(ctx, v, [0.6, 0], [0.6, g], C.ink2, 1.4, [3, 3]); mark(ctx, v, 0.6, g, C, C.rose); say(ctx, 'isotonic', v.X(0.56), v.Y(0.43), C, { align: 'right', color: C.rose }); say(ctx, 'true chance', v.X(0.98), v.Y(0.12), C, { align: 'right', color: C.green }); },
          n: [`${N(F.blocks.length)} blocks are left. A raw ${N('0.60')} becomes ${N(f3(g))}. The true chance, by the lab’s rule: ${W(`0.1 + 0.8 · 0.60³ = ${f3(tr)}`)}.`, 'Inside a block the map is flat. Between two blocks it is a straight line.'] }] };
    },
    bins() {
      const e = (m, M) => ev('over', m, M).ece, col = ['blue', 'orange', 'green'], b25 = ev('over', 'temp', 25).bins, small = Math.min(...b25.filter(q => q.n).map(q => q.n));
      const dia = (M, i) => (ctx, w, h, C) => { const v = unit(ctx, w, h, C, 'mean p in the bin', 'share of class 1'); relBars(ctx, v, ev('over', 'temp', M).bins, C, null); say(ctx, `ECE ${f3(e('temp', M))}`, v.X(0.04), v.Y(0.93), C, { color: C[col[i]] }); };
      return { ok: e('temp', 3) < e('temp', 10) && e('temp', 10) < e('temp', 25) && BEST(3) < BEST(10) && BEST(10) < BEST(25), list: [
        { t: 'Three wide bins', d: 'Take lesson 1’s network, repaired by a temperature. Cut its promises into 3 bins.', alt: 'A reliability diagram with three wide bins, almost on the diagonal', tex: 'M=3', draw: dia(3, 0),
          n: [`Hardly any gap: ${N(`ECE = ${f3(e('temp', 3))}`)}.`, 'But one bin now mixes 0.35 and 0.65. If one is too high and the other too low, they cancel.'] },
        { t: 'Ten bins', d: 'The same examples, sorted into 10 bins.', alt: 'The same diagram with ten bins and small gaps', tex: 'M=10', draw: dia(10, 1),
          n: [`${N(`ECE = ${f3(e('temp', 10))}`)}. Nothing about the model has changed.`, 'More bins show more detail of the curve.'] },
        { t: 'Twenty-five bins', d: 'Now 25 narrow bins.', alt: 'The same diagram with 25 bins; the bars jump up and down', tex: 'M=25', draw: dia(25, 2),
          n: [`${N(`ECE = ${f3(e('temp', 25))}`)}: higher again.`, `The bars jump. The smallest bin holds only ${N(small)} of the 2,000 examples, so a few lucky ones move it.`] },
        { t: 'How low can it go?', d: 'We know the true chances here. Even they do not get an ECE of 0.', alt: 'The calibration error against the number of bins, for the raw network, the repaired one and the true chances', rule: 'a perfect model has<br>an ECE above 0, too',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 1, x1: 27, y0: 0, y1: 0.142 }, { x: 'number of bins M', y: 'ECE', xt: MS.filter(M => M !== 5).map(M => [M, String(M)]), yt: [[0, '0'], [0.05, '0.05'], [0.1, '0.10']] }); [[M => e('none', M), C.slate, 2], [M => e('temp', M), C.blue, 0], [M => BEST(M), C.green, 1]].forEach(([g, c, sh]) => { K.line(ctx, v, MS.map(M => [M, g(M)]), c, 2.2, sh === 1 ? [6, 4] : null); MS.forEach(M => PG.marker(ctx, v.X(M), v.Y(g(M)), 4, sh, c, C.surface, 1)); }); say(ctx, 'raw', v.X(26), v.Y(0.105), C, { align: 'right' }); say(ctx, 'repaired', v.X(14), v.Y(0.055), C, { align: 'right', color: C.blue }); say(ctx, 'true chances', v.X(26), v.Y(0.016), C, { align: 'right', color: C.green }); },
          n: [`${K.dot('green', 'True chances')}: ${N(f3(BEST(3)))}, ${N(f3(BEST(10)))} and ${N(f3(BEST(25)))} with 3, 10 and 25 bins. All of it is luck.`, `So the repaired network, ${N(f3(e('temp', 10)))} with 10 bins, is as good as it can get. The raw one, ${N(f3(e('none', 10)))}, is not.`] }] };
    },
    few() {
      const s = SMALL(), V = A.makeA('under', 50, A.VAL_SEED), ones = V.y.reduce((a, v) => a + v, 0), I = s.F.I, B = I.blocks, last = B[B.length - 1], from = I.xs[last.lo], t = 1 / s.F.T.beta, big = VER('few', 2).ll, one = -Math.log(A.EPS), under = [p => A.truth('under', p)];
      const g = m => p => A.mapper(m, s.F)(A.logit(Math.max(0.0005, Math.min(0.9995, p))));
      const base = (ctx, w, h, C) => { const v = unit(ctx, w, h, C, 'raw probability p', 'after the map'); K.curve(ctx, v, under[0], C.green, 2.2, [9, 3, 2, 3]); return v; };
      return { ok: last.sum === last.w && data('under').T.z.filter(z => sig(z) >= rd(from, 4)).length === s.ends.n && s.iso > s.raw && s.temp < s.raw && big < s.raw && same(s.ends.bad * rd(one, 1) / 2000, s.ends.cost, 3), list: [
        { t: 'Fifty rows', d: 'A timid model, and only 50 validation rows to repair it.', alt: 'Fifty rows by raw probability, class 1 on top and class 0 at the bottom, with the true chance as a dashed curve', rule: 'p too close to 0.5',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: -0.12, y1: 1.12 }, { x: 'raw probability p', y: 'label', xt: T01, yt: [[0, '0'], [1, '1']] }); K.curve(ctx, v, under[0], C.green, 2.2, [9, 3, 2, 3]); V.z.forEach((z, i) => PG.marker(ctx, v.X(sig(z)), v.Y(V.y[i]) + (i % 3 - 1) * 5, 4, V.y[i] ? 0 : 1, V.y[i] ? C.teal : C.orange, C.surface, 1)); say(ctx, 'true chance', v.X(0.6), v.Y(0.45), C, { color: C.green }); },
          n: [`${N(ones)} of the 50 are class 1 (circles), ${N(50 - ones)} are class 0 (squares).`, 'The green curve is the true chance. The two methods below must guess it from these 50 rows.'] },
        { t: 'Staircase', d: 'Isotonic regression pools neighbors, as in lesson 5.', alt: 'The staircase from 50 rows against the true chance of the underconfident model', tex: '\\frac{\\text{ones in the block}}{\\text{rows in the block}}',
          draw: (ctx, w, h, C) => { const v = base(ctx, w, h, C); K.curve(ctx, v, g('iso'), C.rose, 2.6); say(ctx, 'isotonic', v.X(0.6), v.Y(0.25), C, { color: C.rose }); },
          n: [`Only ${N(B.length)} blocks. The last one holds ${N(last.w)} rows, from ${N(`p = ${f4(from)}`)} up.`, 'All of these rows are class 1. So the map says 100% there.'] },
        { t: 'One number', d: 'Temperature scaling uses the same 50 rows to find one number.', alt: 'The temperature curve lies almost on the true chance', tex: '\\hat p=\\sigma(z/T)',
          draw: (ctx, w, h, C) => { const v = base(ctx, w, h, C); K.curve(ctx, v, g('temp'), C.blue, 2.6); say(ctx, 'temperature', v.X(0.97), v.Y(0.3), C, { align: 'right', color: C.blue }); },
          n: [`Fitted: ${N(`T = ${f3(t)}`)}, below 1, so it sharpens. The lab made the labels with 0.55.`, 'The shape is given. The 50 rows only choose how steep it is.'] },
        { t: 'The price', d: 'Judge the maps on 2,000 test rows, by the log loss.', alt: 'Bars of the log loss: isotonic from 50 rows is the worst, temperature is the best', tex: '-\\frac1n\\sum_i\\ln q_i',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [{ name: 'raw', v: s.raw, text: f3(s.raw), color: C.slate }, { name: 'isotonic, 50', v: s.iso, text: f3(s.iso), color: C.rose }, { name: 'temp., 50', v: s.temp, text: f3(s.temp), color: C.blue }, { name: 'isotonic, 2,000', v: big, text: f3(big), color: C.rose }], { name: 96, num: 46 }),
          n: [`${N(s.ends.n)} test rows get the 100%, and ${N(s.ends.bad)} of them are class 0. Each costs ${N(f1(one))}: together ${W(`${s.ends.bad} · ${f1(one)} / 2,000 = ${f3(s.ends.cost)}`)}.`, `That makes isotonic worse than no map: ${N(f3(s.iso))} against ${N(f3(s.raw))}. Temperature brings ${N(f3(s.temp))}.`] }] };
    },
    band() {
      const r = B20(), m = model(), i = r.cal.findIndex(c => c.s === r.q), c = r.cal[i], x = 5, yh = m.mu(x), hit = r.pts.filter(p => p.ok).length, lo = yh - r.q, hi = yh + r.q;
      return { ok: r.k === 19 && i >= 0 && same(rd(c.y, 4) - rd(m.mu(c.x), 4), c.s, 4) && same(rd(yh, 2) - rd(r.q, 2), lo, 2) && same(rd(yh, 2) + rd(r.q, 2), hi, 2) && same(hit / 300, r.cov, 3), r, i, c, list: [
        { t: 'Miss', d: 'Let the trained model predict 20 new points. How far off is it?', alt: 'The curve of the model and 20 points with their distances to it', tex: 's_i=|y_i-\\hat y_i|',
          draw: (ctx, w, h, C) => { const v = bandAxes(ctx, w, h, C); r.cal.forEach((p, j) => K.seg(ctx, v, [p.x, p.y], [p.x, m.mu(p.x)], j === i ? C.purple : PG.rgba(C.orange, 0.8), j === i ? 4 : 2)); muLine(ctx, v, C); r.cal.forEach((p, j) => PG.marker(ctx, v.X(p.x), v.Y(p.y), j === i ? 5.5 : 3.4, 0, j === i ? C.purple : C.surface, j === i ? C.ink : C.slate, 1.6)); say(ctx, 'model', v.X(2.2), v.Y(7.2), C, { align: 'center' }); },
          n: [`These 20 are the <b>calibration points</b>. The marked one: measured ${N(f4(c.y))}, predicted ${N(f4(m.mu(c.x)))}.`, `Its <b>score</b>: ${W(`|${f4(c.y)} − ${f4(m.mu(c.x))}| = ${f4(c.s)}`)}`] },
        { t: 'Sort and pick', d: 'Sort the 20 scores and take number k.', alt: 'Twenty scores as bars from small to large; number 19 is highlighted', tex: 'k=\\lceil (n+1)(1-\\alpha)\\rceil',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0.3, x1: 20.7, y0: 0, y1: 3.7 }, { x: 'rank', y: 'score s', xt: [[1, '1'], [10, '10'], [19, '19']], yt: [[0, '0'], [1, '1'], [2, '2'], [3, '3']] }); r.scores.forEach((s, j) => { const on = j === r.k - 1; ctx.fillStyle = on ? C.purple : PG.rgba(C.orange, 0.55); ctx.fillRect(v.X(j + 1) - v.sx * 0.38, v.Y(s), v.sx * 0.76, v.Y(0) - v.Y(s)); }); K.seg(ctx, v, [0.3, r.q], [19, r.q], C.purple, 1.6, [4, 3]); say(ctx, `q̂ = ${f3(r.q)}`, v.X(10), v.Y(r.q) - 10, C, { align: 'center', color: C.purple }); },
          n: [`We accept 10% misses: ${N('α = 0.10')}.`, `${W('(20 + 1) · 0.90 = 18.9')}, rounded up: ${N('k = 19')}.`, `Score number 19 is ${N(f3(r.q))}: our marked point. This is the <b>threshold q̂</b>.`] },
        { t: 'Band', d: 'Go up and down by q̂ from every new prediction.', alt: 'The band around the curve, with the range at x = 5', tex: '[\\hat y-\\hat q,\\ \\hat y+\\hat q]',
          draw: (ctx, w, h, C) => { const v = bandAxes(ctx, w, h, C); band(ctx, v, () => r.q, C, C.blue); muLine(ctx, v, C); K.seg(ctx, v, [x, lo], [x, hi], C.purple, 4); mark(ctx, v, x, yh, C, C.purple); say(ctx, f2(hi), v.X(x) + 8, v.Y(hi) - 9, C, { mono: true }); say(ctx, f2(lo), v.X(x) + 8, v.Y(lo) + 11, C, { mono: true }); },
          n: [`A new input ${N('x = 5')}: the model says ${N(f2(yh))}. The threshold, rounded, is ${N(f2(r.q))}.`, `${W(`${f2(yh)} − ${f2(r.q)} = ${f2(lo)}`)}`, `${W(`${f2(yh)} + ${f2(r.q)} = ${f2(hi)}`)}`] },
        { t: 'Check', d: 'Count how many of 300 fresh points fall inside.', alt: 'Three hundred test points: circles inside the band, squares outside', tex: '\\text{coverage}=\\frac{\\text{inside}}{\\text{all}}',
          draw: (ctx, w, h, C) => { const v = bandAxes(ctx, w, h, C); band(ctx, v, () => r.q, C, C.blue); muLine(ctx, v, C); r.pts.forEach(p => PG.marker(ctx, v.X(p.x), v.Y(p.y), p.ok ? 2.2 : 4, p.ok ? 0 : 1, p.ok ? PG.rgba(C.teal, 0.75) : C.rose, p.ok ? null : C.ink, 1)); },
          n: [`${W(`${hit} / 300 = ${pc(r.cov)}`)}. We aimed for at least 90%.`, `Teal dots are inside. The ${300 - hit} rose squares are outside. With only 20 scores the result depends a lot on luck: see the next lesson.`] }] };
    },
    promise() {
      const a = B200('abs'), b = B200('scaled'), Ma = many(200, 'abs'), Mb = many(200, 'scaled'), m = model(), hit = Math.round(300 * a.cov), h2 = b.q * m.sig(2), h9 = b.q * m.sig(9);
      return { ok: a.k === 181 && same(hit / 300, a.cov, 3) && same(rd(b.q, 3) * rd(m.sig(2), 3), h2, 2) && same(rd(b.q, 3) * rd(m.sig(9), 3), h9, 2) && Ma.cov >= 0.9 - 0.005, a, b, Ma, Mb,
        loop: { from: 1, to: 2, ask: 'Below 1,000 splits?', back: 'Yes: draw again', on: '' }, list: [
        { t: 'One split', d: 'Draw 200 calibration points and 300 test points. Count the hits.', alt: 'The coverage of the first twelve splits as dots around the 90 percent line', tex: '\\text{coverage}=\\frac{\\text{inside}}{300}',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0.79, x1: 1.02, y0: 12.7, y1: 0.3 }, { x: 'coverage', y: 'split', xt: [[0.8, '80%'], [0.9, '90%'], [1, '100%']], yt: [[1, '1'], [6, '6'], [12, '12']] }); K.seg(ctx, v, [0.9, 0.3], [0.9, 12.7], C.ink, 1.6, [5, 4]); Ma.c.slice(0, 12).forEach((c, i) => { K.seg(ctx, v, [0.9, i + 1], [c, i + 1], PG.rgba(c < 0.9 ? C.rose : C.blue, 0.5), 2); PG.marker(ctx, v.X(c), v.Y(i + 1), i ? 4 : 6, c < 0.9 ? 1 : 0, c < 0.9 ? C.rose : C.blue, i ? C.surface : C.ink, i ? 1 : 2); }); },
          n: [`Split 1: ${W(`${hit} / 300 = ${pc(a.cov)}`)}.`, 'The next splits land elsewhere. A rose square is a split below 90%.'] },
        { t: 'Many splits', d: 'Repeat 1,000 times. The average is what the guarantee is about.', alt: 'A histogram of the coverage of 1,000 splits, centered at 90 percent', tex: '\\frac{k}{n+1}\\ \\ge\\ 1-\\alpha',
          draw: (ctx, w, h, C) => { const H = new Array(26).fill(0); Ma.c.forEach(c => { H[Math.max(0, Math.min(25, Math.floor((c - 0.75) * 100 + 1e-9)))]++; }); const v = K.axes(ctx, w, h, C, { x0: 0.75, x1: 1.01, y0: 0, y1: Math.max(...H) * 1.2 }, { x: 'coverage', y: 'how many splits', xt: [[0.8, '80%'], [0.9, '90%'], [1, '100%']] }); H.forEach((n, i) => { const lo = 0.75 + i / 100; ctx.fillStyle = PG.rgba(lo < 0.8999 ? C.rose : C.blue, 0.6); ctx.fillRect(v.X(lo) + 0.5, v.Y(n), v.sx * 0.01 - 1, v.Y(0) - v.Y(n)); }); K.seg(ctx, v, [0.9, 0], [0.9, Math.max(...H) * 1.12], C.ink, 1.8, [5, 4]); },
          n: [`${W(`k / (n + 1) = ${a.k} / 201 = ${f3(a.expected)}`)}`, `Mean of the 1,000 splits: ${N(f3(Ma.cov))}.`, `But ${N(pc(Ma.below))} of the splits are below 90%.`] },
        { t: 'Where are the misses?', d: 'Split the test points at x = 5 and count each half.', alt: 'Bars: coverage in the left and the right half of the inputs, against 90 percent', rule: 'noise grows with x,<br>the band does not',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 2, y0: 0.6, y1: 1.04 }, { y: 'coverage, split 1', yt: [[0.6, '60%'], [0.8, '80%'], [1, '100%']] }); [['x below 5', a.covL], ['x above 5', a.covR]].forEach(([s, c], i) => { ctx.fillStyle = PG.rgba(c < 0.9 ? C.rose : C.blue, 0.65); ctx.fillRect(v.X(i + 0.18), v.Y(c), v.sx * 0.64, v.Y(0.6) - v.Y(c)); say(ctx, pc(c), v.X(i + 0.5), v.Y(c) + 13, C, { align: 'center', mono: true, halo: false }); say(ctx, s, v.X(i + 0.5), v.Y(0.6) + 12, C, { align: 'center', bold: false, halo: false }); }); K.seg(ctx, v, [0, 0.9], [2, 0.9], C.ink, 1.6, [5, 4]); },
          n: [`Split 1: ${N(pc(a.covL))} on the left, ${N(pc(a.covR))} on the right.`, `Over 1,000 splits: ${N(pc(Ma.L))} and ${N(pc(Ma.R))}. A good average can hide a weak spot.`] },
        { t: 'Scale the band', d: 'Measure each miss in units of the error the model expects there.', alt: 'The scaled band, narrow on the left and wide on the right, with the same-width band dashed', tex: 's_i=\\frac{|y_i-\\hat y_i|}{\\hat\\sigma(x_i)}',
          draw: (ctx, w, h, C) => { const v = bandAxes(ctx, w, h, C); band(ctx, v, t => b.q * m.sig(t), C, C.purple); band(ctx, v, () => a.q, C, C.blue, [4, 4]); muLine(ctx, v, C); [[2, h2], [9, h9]].forEach(([t, s]) => K.seg(ctx, v, [t, m.mu(t) - s], [t, m.mu(t) + s], C.ink, 3)); },
          n: [`Now the band is ${W('ŷ ± q̂ · σ̂(x)')} with ${N(`q̂ = ${f3(b.q)}`)}.`, `At x = 2: ${W(`± ${f3(b.q)} · ${f3(m.sig(2))} = ± ${f2(h2)}`)}`, `At x = 9: ${W(`± ${f3(b.q)} · ${f3(m.sig(9))} = ± ${f2(h9)}`)}`, `The halves, over 1,000 splits: ${N(pc(Mb.L))} and ${N(pc(Mb.R))}.`] }] };
    },
    drift() {
      const a = DR(0), b = DR(1), c = DR(2), m = model(), V = [0, 1, 2].map(i => VER('drift', i)), hit = r => Math.round(300 * r.cov);
      const pts = (r, side) => (ctx, w, h, C) => { const v = bandAxes(ctx, w, h, C); if (side) { ctx.fillStyle = PG.rgba(C.gold, 0.16); ctx.fillRect(v.X(A.X_NEW), v.Y(9.5), v.X(10) - v.X(A.X_NEW), v.Y(-2.5) - v.Y(9.5)); } band(ctx, v, () => r.q, C, side === 2 ? C.green : C.blue); muLine(ctx, v, C); if (side) r.pts.forEach(p => PG.marker(ctx, v.X(p.x), v.Y(p.y), p.ok ? 2.2 : 3.8, p.ok ? 0 : 1, p.ok ? PG.rgba(C.teal, 0.75) : C.rose, p.ok ? null : C.ink, 1)); else r.cal.forEach(p => PG.marker(ctx, v.X(p.x), v.Y(p.y), 2.6, 0, PG.rgba(C.slate, 0.8), null, 1)); };
      return { ok: a.q === b.q && c.q > a.q && same(hit(b) / 300, b.cov, 3) && same(hit(c) / 300, c.cov, 3) && Math.abs(V[0].cov - 0.9) < 0.01 && V[1].cov < 0.82 && Math.abs(V[2].cov - 0.9) < 0.01, list: [
        { t: 'Calibrate', d: 'As in the last two lessons: 200 calibration points from everywhere give q̂.', alt: 'Two hundred calibration points over all inputs, and the band they give', tex: '[\\hat y-\\hat q,\\ \\hat y+\\hat q]', draw: pts(a, 0),
          n: [`${N(`q̂ = ${f3(a.q)}`)}. Half of the points are from the quiet left side.`, `New points from the same source: ${N(pc(V[0].cov))} inside, on average over 200 draws.`] },
        { t: 'The data change', d: 'From now on, only inputs above 6 arrive. The band stays.', alt: 'The same band with new points only on the right side; many are outside', rule: 'same band,<br>other points', draw: pts(b, 1),
          n: [`${W(`${hit(b)} / 300 = ${pc(b.cov)}`)} of this batch are inside. The noise is larger on this side.`, 'Nothing in the calculation has failed. It just does not know about the change.'] },
        { t: 'Not bad luck', d: 'Draw everything 200 times, with and without the change.', alt: 'Histograms of the hit rate: around 90 percent with the same source, around 79 percent with new inputs', tex: '\\frac{k}{n+1}\\ \\text{needs the same source}',
          draw: (ctx, w, h, C) => { const v = covAxes(ctx, w, h, C, 0.32); covHist(ctx, v, V[0].covs, C.blue, false, 1); covHist(ctx, v, V[1].covs, C.orange, true, 1); say(ctx, 'same source', v.X(0.985), v.Y(0.285), C, { align: 'right', color: C.blue }); say(ctx, 'only x > 6', v.X(0.7), v.Y(0.2), C, { color: C.orange }); },
          n: [`Mean hit rate: ${N(pc(V[0].cov))} before and ${N(pc(V[1].cov))} after the change.`, 'The guarantee is not broken. Its condition is no longer met.'] },
        { t: 'Calibrate again', d: 'Collect 200 calibration points from the new source. Keep the model.', alt: 'A wider band around the right side, with most new points inside', tex: '\\hat q_{\\text{new}}>\\hat q', draw: pts(c, 2),
          n: [`Now ${N(`q̂ = ${f3(c.q)}`)}: a wider band.`, `${W(`${hit(c)} / 300 = ${pc(c.cov)}`)} in this batch, and ${N(pc(V[2].cov))} on average. The promise holds again.`] }] };
    }
  };
  // what a wrong promise costs (lesson 1); the two prices are made up
  const DECIDE = () => {
    const { b, ones } = STEPS.start(), chk = 7, miss = 10, all = b.n * chk, none = ones * miss;
    return { ok: b.conf > chk / miss && b.frac < chk / miss && all > none, alt: 'Cost of the two decisions for the 149 examples',
      draw: (ctx, w, h, C) => { say(ctx, 'total cost', 8, 14, C); K.hbars(ctx, w, h + 14, C, [{ name: 'check', v: all, text: int(all), color: C.rose }, { name: 'leave', v: none, text: int(none), color: C.teal }], { name: 46, num: 48 }); },
      intro: '<b>Why does it matter?</b> Say class 1 is a defect. Checking a part costs 7. Missing a defect costs 10. (Both prices are made up.) Checking pays when the chance of a defect is above 7 / 10 = 0.70.',
      steps: [`The model promises ${N(f3(b.conf))} for these ${b.n} parts, so you check them all: ${W(`${b.n} · 7 = ${int(all)}`)}.`, `Only ${ones} are defects. Leaving them alone costs ${W(`${ones} · 10 = ${int(none)}`)}.`],
      so: 'The promise was too high, and that led to the more expensive decision.' };
  };
  // the price of 0% and 100% (lesson 5)
  const SURE = () => {
    const e = ENDS(), I = evW('iso').logloss, P = evW('platt').logloss, one = -Math.log(A.EPS);
    return { ok: same(e.bad * rd(one, 1) / 2000, e.cost, 3) && P < I && I - e.cost < P, alt: 'Mean log loss of Platt and of isotonic, with the part that comes from broken 0% and 100% promises',
      draw: (ctx, w, h, C) => { say(ctx, 'mean log loss', 8, 14, C); const x0 = 62, sx = (w - x0 - 50) / I, bh = Math.min(26, h / 6); [['Platt', P, 0, C.purple], ['isotonic', I, e.cost, C.rose]].forEach(([n, v, c, col], i) => { const y = 32 + (i + 0.5) * (h - 62) / 2; PG.text(ctx, n, x0 - 5, y, { C, size: 11, align: 'right' }); ctx.fillStyle = PG.rgba(col, 0.6); ctx.fillRect(x0, y - bh / 2, sx * (v - c), bh); if (c) { ctx.fillStyle = C.orange; ctx.fillRect(x0 + sx * (v - c), y - bh / 2, sx * c, bh); } PG.text(ctx, f3(v), x0 + sx * v + 5, y, { C, size: 11, mono: true }); }); say(ctx, 'orange: broken promises', w - 6, h - 12, C, { align: 'right', size: 11, color: C.orange }); },
      intro: '<b>The price of “never” and “always”.</b> A block with only zeros says 0%, a block with only ones says 100%. That happens at the two ends.',
      steps: [`Here ${N(e.n)} test rows get such a promise. ${N(e.bad)} of them break it.`, `The lab counts 0% as 0.000001, so each of these costs ${W(`−ln(0.000001) = ${f1(one)}`)}.`, `Spread over all test rows: ${W(`${e.bad} · ${f1(one)} / 2,000 = ${f3(e.cost)}`)}.`],
      so: `This small part is why Platt keeps the lower log loss, ${N(f3(P))} against ${N(f3(I))}, though isotonic has the lower calibration error. If a wrong “never” is expensive for you, keep the map away from 0 and 1, for example between 0.01 and 0.99.` };
  };
  // how many rows are enough (lesson 6)
  const ENOUGH = () => {
    const R = NS.map(LUCK), raw = ev('under', 'none').logloss, a = R[0], z = R[R.length - 1];
    return { ok: R.every(r => r.temp < raw && r.temp < r.iso) && a.worse === 20 && z.worse === 0 && z.iso < raw && a.iso > raw, alt: 'Mean log loss against the number of validation rows, for isotonic, temperature and the raw model',
      draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: Math.log10(42), x1: Math.log10(2300), y0: 0.38, y1: 0.88 }, { x: 'validation rows (log)', y: 'mean log loss', xt: [[Math.log10(50), '50'], [Math.log10(200), '200'], [3, '1,000']], yt: [[0.5, '0.5'], [0.7, '0.7']] }); K.seg(ctx, v, [Math.log10(42), raw], [Math.log10(2300), raw], C.slate, 1.8, [5, 4]); [['temp', C.blue, 0], ['iso', C.rose, 1]].forEach(([m, col, sh]) => { const q = NS.map((n, i) => [Math.log10(n), R[i][m]]); K.line(ctx, v, q, col, 2.4); q.forEach(t => PG.marker(ctx, v.X(t[0]), v.Y(t[1]), 4, sh, col, C.surface, 1)); }); say(ctx, 'isotonic', v.X(Math.log10(75)), v.Y(0.78), C, { color: C.rose }); say(ctx, 'raw', v.X(Math.log10(2200)), v.Y(raw) - 10, C, { align: 'right', bold: false }); say(ctx, 'temperature', v.X(Math.log10(50)), v.Y(0.425), C, { color: C.blue, size: 11 }); },
      intro: '<b>How many rows are enough?</b> One set of 50 rows could be bad luck. So draw the validation rows 20 times for each size, and take the mean log loss.',
      steps: [`With 50 rows, isotonic is worse than no map in all ${N('20')} draws. Its mean is ${N(f3(a.iso))}, raw has ${N(f3(raw))}.`, `With 500 rows it is still worse in ${N(R[3].worse)} of 20 draws, and with 2,000 in ${N('none')}.`, `Temperature gets ${N(f3(a.temp))} with 50 rows and ${N(f3(z.temp))} with 2,000. It hardly needs more.`],
      so: 'With few rows, take temperature or Platt. The staircase needs many rows, so that luck in single rows averages out. A thousand or more is common advice.' };
  };
  // how much a single bin can jump (lesson 3)
  const JUMP = () => {
    const G = [[3, 1], [10, 5], [25, 12]].map(([M, i]) => { const b = ev('over', 'temp', M).bins[i]; return { M, n: b.n, se: Math.sqrt(0.25 / b.n) }; });
    return { ok: G[0].n > G[1].n && G[1].n > G[2].n, alt: 'The typical jump of the middle bin with 3, 10 and 25 bins',
      draw: (ctx, w, h, C) => { say(ctx, 'jump of the middle bin', 8, 14, C); K.hbars(ctx, w, h + 12, C, G.map((g, i) => ({ name: `${g.M} bins`, v: g.se, text: f3(g.se), color: [C.blue, C.orange, C.green][i] })), { name: 54, num: 46 }); },
      intro: '<b>How big is the luck in one bin?</b> Say a bin holds n examples and the true chance is 0.5. Then the share of class 1 jumps around 0.5, typically by √(0.25 / n).',
      steps: G.map(g => `With ${g.M} bins, the middle one holds ${N(g.n)} examples: ${W(`√(0.25 / ${g.n}) = ${f3(g.se)}`)}`),
      so: `The ECE adds up the sizes of the gaps, so luck never cancels. With only 200 test rows and 10 bins, even the true chances get ${N(f3(BEST(10, 200)))}; with 2,000 rows they get ${N(f3(BEST(10)))}. Report the bins <b>and</b> the number of test rows.` };
  };
  // noticing it (lesson 9)
  const NOTICE = () => {
    const a = VER('drift', 0), r = DR(1), hit = Math.round(300 * r.cov);
    return { ok: same(hit / 300, r.cov, 3) && r.cov < a.lo, alt: 'The hit rates of 200 bands with the same source, and the hit rate of the new batch far to the left',
      draw: (ctx, w, h, C) => { const v = covAxes(ctx, w, h, C, 0.32); covHist(ctx, v, a.covs, C.blue, false, 1); K.seg(ctx, v, [r.cov, 0], [r.cov, 0.24], C.orange, 3); say(ctx, 'new batch', v.X(r.cov), v.Y(0.265), C, { align: 'center', color: C.orange }); say(ctx, 'as usual', v.X(1.015), v.Y(0.17), C, { align: 'right', color: C.blue }); },
      intro: '<b>How would you notice?</b> The band looks the same as before. Only the true values of new points can tell. So measure some of them and count.',
      steps: [`A batch of 300 new points: ${W(`${hit} / 300 = ${pc(r.cov)}`)} are inside.`, `With the same source, 9 of 10 batches land between ${N(pc(a.lo))} and ${N(pc(a.hi))}.`, `${N(pc(r.cov))} is outside this range. That is a reason to look at the data.`],
      so: 'Look at the inputs, too: here every new x is above 6, and you can see that without a single true value. A change in the inputs is the first warning, but it does not say how bad the band has become.' };
  };
  // log loss, the cost behind the fits (lesson 4)
  const COST = () => {
    const L = valLL(), q = NINE();
    return { ok: same(-Math.log(0.9), 0.105, 3) && same(-Math.log(0.1), 2.303, 3), alt: 'Mean log loss on the validation rows: raw, temperature, Platt',
      draw: (ctx, w, h, C) => { say(ctx, 'mean log loss', 8, 14, C); K.hbars(ctx, w, h + 16, C, [{ name: 'raw', v: L[0], text: f3(L[0]), color: C.slate }, { name: 'temp.', v: L[1], text: f3(L[1]), color: C.blue }, { name: 'Platt', v: L[2], text: f3(L[2]), color: C.purple }], { name: 42 }); },
      intro: '<b>What does the fit make small?</b> The <b>log loss</b>: the price of a probability once the answer is known.',
      steps: [`The model says 0.90 and the answer is class 1: ${W('−ln 0.90 = 0.105')}. Cheap.`, `It says 0.90 and the answer is class 0: ${W('−ln(1 − 0.90) = 2.303')}. Expensive.`, `Take the mean over all validation rows, and look for the T (or the a and b) that makes it smallest. The lab uses <b>Newton steps</b>: jumps that use the slope and the bend of the curve.`],
      so: `One Platt fit covers temperature too: with b = 0 and a above 0 it is the same as T = 1 / a. So on the rows it was fitted on, Platt cannot cost more. Here: ${N(`${f3(L[2])} against ${f3(L[1])}`)}.` };
  };
  // the recipe for classes (lesson 7)
  const CLASSES = () => {
    const s = SETS(), cut = 1 - s.q;
    return { ok: same(1 - rd(s.q, 3), cut, 3) && s.k === 451, alt: 'The test examples by probability, in three zones: only class 0, both classes, only class 1',
      draw: (ctx, w, h, C) => { const H = new Array(20).fill(0); s.p.forEach(p => { H[Math.min(19, Math.floor(p * 20))]++; }); const v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: 0, y1: Math.max(...H) * 1.3 }, { x: 'p of class 1', xt: [[0, '0'], [1, '1']] }); [[0, cut, C.orange], [cut, 1 - cut, C.gold], [1 - cut, 1, C.teal]].forEach(([a, b, c]) => { ctx.fillStyle = PG.rgba(c, 0.28); ctx.fillRect(v.X(a), v.Y(v.b.y1), v.X(b) - v.X(a), v.Y(0) - v.Y(v.b.y1)); }); H.forEach((n, i) => { ctx.fillStyle = PG.rgba(C.ink2, 0.55); ctx.fillRect(v.X(i / 20) + 0.5, v.Y(n), v.sx / 20 - 1, v.Y(0) - v.Y(n)); }); say(ctx, '{0}', v.X(cut / 2), 18, C, { align: 'center' }); say(ctx, '{0, 1}', v.X(0.5), 18, C, { align: 'center' }); say(ctx, '{1}', v.X(1 - cut / 2), 18, C, { align: 'center' }); },
      intro: '<b>And for classes?</b> The same recipe gives a <b>prediction set</b>: a list of labels. The lab has no picture for this, so here it is for lesson 1’s classifier.',
      steps: [`Score of a row: ${W('1 − probability of its right class')}. A sure and wrong answer scores high.`, `${int(s.n)} validation rows give ${N(`k = ${s.k}`)} and ${N(`q̂ = ${f3(s.q)}`)}.`, `Keep every label with a probability of at least ${W(`1 − ${f3(s.q)} = ${f3(cut)}`)}.`],
      so: `On the 2,000 test rows, the right label is in the set ${N(pc(s.hit))} of the time. The price: ${N(pc(s.both))} of the sets hold both labels, which means “I don’t know”.` };
  };
  // calibrated is not the same as useful (lesson 10)
  const LAZY = () => {
    const { V, T } = data('over'), r = mean(V.y), c = once('lazy', () => A.metrics(T.y.map(() => r), T.y, 10)), raw = ev('over', 'none'), t = ev('over', 'temp');
    const G = [['ECE', e => e.ece], ['log loss', e => e.logloss]], S = [['raw', raw, 'slate'], ['lazy', c, 'orange'], ['temp.', t, 'blue']];
    return { c, r, alt: 'ECE and log loss of three forecasters: raw, lazy and temperature',
      draw: (ctx, w, h, C) => G.forEach(([name, get], g) => { const y0 = g * h / 2, mx = Math.max(...S.map(s => get(s[1]))); say(ctx, name, 8, y0 + 13, C); S.forEach(([s, e, col], i) => { const y = y0 + 33 + i * (h / 2 - 34) / 2.7, bw = (w - 48 - 46) * get(e) / mx; PG.text(ctx, s, 44, y, { C, size: 11, align: 'right' }); ctx.fillStyle = PG.rgba(C[col], 0.75); ctx.fillRect(48, y - 6, Math.max(2, bw), 12); PG.text(ctx, f3(get(e)), 52 + bw, y, { C, size: 11, mono: true }); }); }),
      intro: `<b>A lazy forecaster</b> says ${N(f3(r))} for every example of the overconfident network: the share of class 1 in the validation rows.`,
      steps: [`Its ECE is ${N(f3(c.ece))}. Temperature scaling only reaches ${N(f3(t.ece))}. By this number, lazy wins.`, `Its log loss is ${N(f3(c.logloss))}, against ${N(f3(t.logloss))}. Lazy is the worst of the three.`],
      so: 'A useful forecast is honest <b>and sharp</b>: it moves away from the average toward 0 and 1. ECE sees only the first part. Log loss and the Brier score see both.' };
  };

  /* ---------- the lessons ---------- */
  const KIND = { over: 'Too sure', under: 'Too timid', shift: 'Too sure, biased', warp: 'Odd shape' }, MET = { none: 'No map', temp: 'Temp. scaling', platt: 'Platt', iso: 'Isotonic' }, HC = { none: 'slate', temp: 'blue', platt: 'purple', iso: 'rose' };
  // link settings of a table cell, without the lab's defaults (which it leaves out of the link)
  const cellSet = (k, m) => { const s = {}; if (k !== 'over') s.d = k; if (m !== 'temp') s.ma = m; if (m !== 'none') s.mb = 'none'; return s; };
  const T = {
    title: 'Calibration and uncertainty, from zero',
    lead: 'When a model says “90% sure”, can you believe it? No notes needed: the numbers come from the lab’s own calculations, and every button opens the same example in the lab above.',
    // the lab's settings (defaults are left out) → the lesson that fits them
    lab: s => (s.sn && T.lessons.find(l => (l.scn || []).includes(s.sn)) || {}).id || (s.p === 'B' ? (+s.dr ? 'drift' : null) : s.ma === 'base' ? 'choose' : null) || (s.p === 'B' ? (+s.nc >= 200 || s.sc === 'scaled' ? 'promise' : 'band') : s.mx === 'guess' ? 'choose' : s.ma === 'none' ? 'ece' : s.ma === 'iso' || s.d === 'warp' ? 'iso' : s.ma === 'platt' || s.mb === 'platt' || s.d === 'shift' || s.d === 'under' ? 'scale' : 'start'),
    lessons: [
      { id: 'start', short: 'Start here', title: 'A probability is a promise', color: 'slate',
        def: 'A model is <b>calibrated</b> when its probabilities come true as often as they say. Of all the times it says 70%, about 70% really happen.',
        idea: 'A <b>classifier</b> decides between classes, here class 1 and class 0, such as spam and no spam. It also says how sure it is. People act on that number, so it should mean what it says. Here is how to test it.',
        sym: '\\(z\\) is the <b>score</b> and \\(p\\) the <b>probability</b> of class 1. \\(\\sigma\\) (sigma) is the <b>sigmoid</b>, the S-shaped curve, and \\(e\\approx2.718\\) is a fixed number. \\(z\\in(-\\infty,\\infty)\\) says that a score can be any number. The lab calls these the raw score and the raw probability, because nothing has been repaired yet. Its classifiers and labels are made up, so we know the true chances.',
        how: ['<b>Part:</b> A checks and repairs probabilities. B puts a range around a prediction.', '<b>Run:</b> <b>Fit</b> (part A) repairs the probabilities, <b>Repeat</b> (part B) draws new data. <b>Step</b> or <b>One split</b> does one round, <b>Reset</b> starts over. The tiles below show the main results.', '<b>Pictures and Inspector:</b> click a bar, a curve or a point. The Inspector on the right shows its formula with the numbers of this moment.', '<b>Tabs on top:</b> Inside the math shows the calculation as boxes, with a Replay. Guess first asks you before it runs.'],
        work: DECIDE, scn: ['sure'], set: scn('sure', 0), watch: () => { const s = STEPS.start(); return `In the first picture, click the bar between 0.7 and 0.8: ${s.b.n} examples, promise ${f3(s.b.conf)}, came true ${f3(s.b.frac)}. Then click the version “Fitted temperature” above the pictures, and the bars move to the diagonal. Lesson 4 explains how.`; },
        ask: ['The model says 75% and the example turns out to be class 0. Was the model wrong?', () => 'You cannot tell from one example. A 75% promise allows one miss in four. Only many examples with a similar probability can show whether the promise holds.'] },

      { id: 'ece', short: 'Measure the gap', title: 'Reliability diagram and calibration error', color: 'teal',
        def: 'A <b>reliability diagram</b> compares promise and outcome, bin by bin. The <b>expected calibration error (ECE)</b> turns the whole picture into one number: the average gap.',
        idea: 'Do what lesson 1 did for one strip, but for all of them. If the model is honest, every bar ends near the diagonal. Follow the last bin, where the model is most sure.',
        sym: '\\(B_m\\) is bin number \\(m\\) and \\(|B_m|\\) the number of examples in it. \\(M\\) is the number of bins and \\(n\\) the number of test examples. <b>conf</b> is the mean probability in the bin, <b>frac</b> the share of class 1. The half brackets \\(\\lfloor\\cdot\\rfloor\\) mean “round down”, and min puts p = 1 into the last bin. Around a difference, the bars |…| mean its size without the sign. \\(\\sum\\) means “add up over all bins”. Empty bins count as 0.',
        facts: () => { const e = (M, b) => f3(ev('over', 'none', M, b).ece); return [['Bar below the diagonal', 'class 1 came less often than promised (rose gap in the lab)'], ['Bar above it', 'class 1 came more often than promised (gold gap)'], ['You choose', `the number of bins <b>M</b>, and <b>equal width</b> or <b>equal count</b> (the same number of examples in each bin, give or take one)`], ['How to pick', '10 or 15 bins are common. Bins with few examples give shaky bars, and equal count avoids those.'], ['Watch out', `The ECE depends on the bins: ${e(10)} with 10, ${e(10, 'count')} with 10 of equal count (see the next lesson). And a bin shows only its average: too high and too low can cancel inside it.`, 'b'], ['In the lab', 'the faint gray bars at the bottom show how many examples a bin holds, and a larger marker means more examples']]; },
        set: { ma: 'none' }, watch: () => `Map A is set to “No calibration”, so the blue bars show the raw model. Click the last bar and read its part of the ECE, ${f4(STEPS.ece().sh[9])}. Then move the slider Bins M: the ECE changes, the model does not.`,
        ask: ['The first bin promises 4%, but class 1 came 20% of the time. Is the model too careful there?', () => { const b = ev('over', 'none').bins[0]; return `No, it is too sure, this time of class 0. It says ${f3(b.conf)} for class 1, which is about ${Math.round(100 * (1 - b.conf))}% for class 0, but only ${Math.round(100 * (1 - b.frac))}% are class 0. The Inspector writes “Underconfident here”, and that is about class 1 only. An overconfident model has bars above the diagonal on the left and below it on the right.`; }] },

      { id: 'bins', short: 'How many bins?', title: 'The number of bins changes the ECE', color: 'orange',
        def: 'The ECE is a measurement, and <b>the bins are part of the instrument</b>. With other bins, the same model gets another number.',
        idea: 'Nobody gives you the right number of bins. So keep the model and the 2,000 test examples as they are, and change only the bins. Watch what the ECE does.',
        sym: '\\(M\\) is the number of bins. “Repaired” is the overconfident network after temperature scaling, which lesson 4 explains. The <b>true chances</b> are the probabilities that the lab used to draw the labels. With real data nobody knows them.',
        scn: ['bins'],
        facts: () => [['Few bins', 'hide gaps: too high and too low in one bin cancel', 'b'], ['Many bins', 'show luck: a bin with few examples jumps', 'b'], ['How to pick', '10 or 15 bins are common. With few test examples, take fewer.'], ['Always say', 'the number of bins, equal width or equal count, and the number of test examples', 'g'], ['Without bins', 'the log loss and the Brier score need no bins (lesson 10). Look at them, too.', 'g']],
        work: JUMP, set: scn('bins', 2),
        watch: () => `The diagram has 25 bins and an ECE of ${f3(ev('over', 'temp', 25).ece)}. Click the versions “10 bins” and “3 bins”. In the chart at the bottom only the ECE changes: the log loss and the accuracy stay the same.`,
        ask: ['One paper reports an ECE of 0.02 with 5 bins, another 0.04 with 25 bins. Which model is better calibrated?', () => `You cannot tell. Our repaired network gets ${f3(ev('over', 'temp', 5).ece)} with 5 bins and ${f3(ev('over', 'temp', 25).ece)} with 25, and it is one and the same model. Compare on the same test examples with the same bins.`] },

      { id: 'scale', short: 'Temperature, Platt', title: 'Repair with one or two numbers', color: 'blue',
        def: 'A <b>calibration map</b> repairs the probabilities after training. The model stays as it is. <b>Temperature scaling</b> divides every score by one number. <b>Platt scaling</b> multiplies it by one number and adds another.',
        idea: 'Fit the map on rows the model was not trained on, the <b>validation set</b>. Then judge it on other rows, the <b>test set</b>. Here is a new classifier, “Overconfident and biased” in the lab: too sure, and leaning toward class 1. Follow a raw probability of 0.90.',
        sym: '\\(\\hat p\\) is the repaired probability. \\(T\\) is the <b>temperature</b>, \\(a\\) the stretch and \\(b\\) the shift. \\(\\ln\\) is the natural logarithm. \\(T>1\\) softens (toward 0.5), \\(T<1\\) sharpens (toward 0 and 1). In the lab, A is solid blue and B dashed purple.',
        facts: () => { const s = STEPS.scale(); return [['Good at', 'small validation sets: one or two numbers are easy to fit', 'g'], ['Temperature cannot', 'move the middle: 0.5 stays 0.5. So it cannot repair a model that leans to one class.', 'b'], ['Accuracy', `the share of right answers when 0.5 decides. Temperature never changes it. Platt can: here from ${N(f3(s.R.acc))} to ${N(f3(s.b.acc))}.`], ['More than two classes', 'temperature works too: divide all class scores by T before the softmax, which turns several scores into probabilities. Chatbots use the same division when they pick a word.']]; },
        work: COST, scn: ['lean'], set: scn('lean', 1, { mb: 'platt' }), run: 'Slow',
        watch: () => { const s = STEPS.scale(); return `Map A is temperature, map B is Platt. After the fit, the tiles show ${f3(s.R.ece)} raw, ${f3(s.a.ece)} for A and ${f3(s.b.ece)} for B. In “calibration maps”, click near p = 0.90 to see both results. Then use the arrow keys.`; },
        ask: ['Why not fit T on the training rows?', () => 'The model has already seen their answers, so it looks better there than it is. Its probabilities seem honest, T usually comes out too close to 1, and the probabilities for new data stay too sure. The validation rows must be new to the model.'],
        note: 'The lab fits a and b by plain logistic regression on the score. Platt’s original version also moves the labels slightly away from 0 and 1, which helps with very few rows.' },

      { id: 'iso', short: 'Isotonic', title: 'Isotonic regression', color: 'rose',
        def: '<b>Isotonic regression</b> fits a staircase that may only go up. It assumes no formula, only that a higher raw probability never means a lower chance.',
        idea: 'Some models bend in a way that no S-curve follows, such as the lab’s classifier “Not a sigmoid shape”, used here. Then let the data draw the map. The method is called <b>pool adjacent violators (PAV)</b>: walk through the sorted rows, and merge neighbors that go down.',
        choose: 'nothing: no numbers to set, but it needs more rows',
        sym: 'A <b>block</b> is a group of neighbors that share one height, the mean of their labels. Blocks of equal height are merged as well. In step 4 the green dashed line is the true chance. Below the first row and above the last one, the map stays flat.',
        scn: ['odd'], work: SURE, pick: () => 'Hold back some validation rows, fit the maps on the others, and compare on the rows you held back. If isotonic is not clearly better, keep the simpler map. Use the test rows once, at the end.',
        good: () => `odd shapes. Here the ECE falls from ${N(f3(evW('none').ece))} to ${N(f3(evW('iso').ece))}, against ${N(f3(evW('platt').ece))} with Platt`,
        bad: () => `the two ends, where the map says 0% or 100% (see the example below), and few rows (see the next lesson)`,
        set: scn('odd', 1, { mb: null }), run: 'Slow',
        watch: () => `Map B, dashed purple, is isotonic. Fit takes many rows per step, and the staircase grows from left to right. At the end the rail says ${WARP().I.blocks.length} blocks. Click near p = 0.60 in “calibration maps” to compare it with Platt and the true chance.`,
        ask: ['What happens if the raw order of the examples is wrong?', () => 'These maps are not made to repair that. Temperature and isotonic never turn the order around, and Platt does so only when its a comes out negative, a sign that the score points the wrong way. If the model ranks a bad part below a good one, only a better model helps.'] },

      { id: 'few', short: 'Few rows', title: 'Few rows: take the simple map', color: 'gold',
        def: 'A map with <b>few numbers</b> needs few rows. A map that can take <b>any shape</b> needs many, because it also learns the luck in the rows.',
        idea: 'Isotonic regression won on the odd shape, with 2,000 validation rows. Often you have far fewer. Here is the lab’s “Underconfident model”, whose probabilities stay too close to 0.5, with only 50 validation rows. Which map would you trust?',
        sym: '\\(\\hat p\\) is the repaired probability, \\(z\\) the raw score and \\(T\\) the temperature. \\(q_i\\) is the probability that the map gives to the right class of test row \\(i\\), and \\(n\\) is the number of test rows. The lab counts 0% as 0.000001 in the log loss, so a broken 100% promise costs 13.8.',
        scn: ['few'],
        facts: [['One or two numbers', 'temperature and Platt: good from about 50 rows on', 'g'], ['Any rising shape', 'isotonic: wait for a thousand rows or more', 'b'], ['The same story', 'as with every model in this course: more freedom needs more data. This is <b>overfitting</b>.'], ['Watch the ends', 'a block with only ones says 100%, and that is where it hurts'], ['Not sure?', 'try both on rows you held back, and keep the simpler map if they are about equal']],
        work: ENOUGH, set: scn('few', 0),
        watch: () => `Look at “calibration maps”: the blue staircase has ${SMALL().F.I.blocks.length} blocks and jumps to 100%. Then click “Temperature, 50” and “Isotonic, 2,000”, and compare the log loss in the chart at the bottom. The button “New examples” draws other rows.`,
        ask: ['The staircase has a low error on its own 50 rows. Why is it bad on the test rows?', () => 'It was built to fit these 50 rows, with their luck. No other rising map has a lower log loss on them. On new rows that luck is gone, and the blocks that say 0% or 100% are punished. So never judge a map on the rows it was fitted on.'] },

      { id: 'band', short: 'Conformal bands', title: 'A range with a hit rate', color: 'purple',
        def: '<b>Split conformal prediction</b> puts a range around a prediction, so that the truth falls inside at least 90% of the time, on average (or another rate that you choose). It works with any trained model, as long as the new points come from the same source as the points you measured the errors on.',
        idea: 'So far the model chose a class. Now it predicts a number, and one number does not say how far off it may be. So measure the errors on points the model has not seen, and use them as a ruler. Follow the marked point: it will set the ruler.',
        sym: '\\(\\hat y\\) is the model’s prediction and \\(y\\) the measured value. \\(s_i\\) is the score of calibration point \\(i\\), \\(n\\) their number. \\(\\alpha\\) (alpha) is the <b>miss rate</b> you accept. The half brackets \\(\\lceil\\cdot\\rceil\\) mean “round up”. (A score here is an error, not the z of lesson 1.)',
        facts: () => { const r = B20(); return [['Why n + 1?', `The new point is one more score. If it comes from the same source and no two scores are equal, it is equally likely to take any of the 21 places in the order. The first 19 places are inside the band: ${W(`19 / 21 = ${f3(r.expected)}`)}.`], ['You choose', '<b>α</b>. A smaller α gives a wider band, or the same one while k stays the same.'], ['How to pick n', `You need at least 1/α − 1 points: ${N('9')} for α = 0.10, ${N('19')} for 0.05, ${N('99')} for 0.01. With fewer, k is larger than n, and the lab makes the band infinite (q̂ = ∞).`], ['The model', 'a smooth curve, fitted to 200 made-up points. The lab calls it “Section 8.3’s model”.']]; },
        work: CLASSES, scn: ['npts'], set: scn('npts', 1, { cal: 1 }),
        watch: () => { const r = B20(); return `The circles are the 20 calibration points. The staircase below shows their sorted scores and q̂ = ${f3(r.q)}. Click the band at x = 5 and compare with the lesson. Then click the version “n = 5”: the band becomes infinite, because 5 points are too few for 90%. The chart at the bottom shows how much the hit rate jumps with 5, 20 and 200 points.`; },
        ask: ['Why not take the 90% point of the 20 scores, number 18?', () => { const s = B20().scores; return `It comes out a little too small. Number 18 (${f3(s[17])}) would hold a new point only ${W(`18 / 21 = ${f3(18 / 21)}`)} of the time, on average. The + 1 closes that gap. With many points the difference is tiny.`; }] },

      { id: 'promise', short: 'The guarantee', title: 'What the guarantee means', color: 'orange',
        def: '<b>Coverage</b> is the share of true values inside their range. Conformal prediction guarantees it <b>on average</b>: over many draws of the calibration and the test points, it is at least 1 − α.',
        idea: 'On average is not every time, and it is not everywhere. Here are 200 calibration points instead of 20. The lab draws new points again and again: a <b>split</b> is one such draw.',
        sym: '\\(\\hat\\sigma(x)\\) is the error the model expects at \\(x\\): a straight line, fitted to the sizes of its training errors. (It has nothing to do with the sigmoid σ.) <b>Same width</b> is band A in the lab, blue. <b>Scaled</b> is band B, dashed purple. The formula in step 2 holds when k is at most n and no two scores are equal. Equal scores can only raise the average.',
        facts: () => { const a = many(20, 'abs'), b = many(200, 'abs'), c = many(200, 'scaled'); return [['It needs', '<b>exchangeable</b> points: calibration and new points come from the same source, in no special order. The model may be good or bad.', 'g'], ['It breaks', `when the new data differ. If all new points had x above 5, the same-width band would hold only about ${N(pc(b.R))}. The next lesson shows such a case.`, 'b'], ['How to pick n', `More points, less luck: single splits range from ${N(pc(a.lo))} to ${N(pc(a.hi))} with n = 20, and from ${N(pc(b.lo))} to ${N(pc(b.hi))} with n = 200.`], ['Which score?', `Scaled when the noise changes with x. Its band is also narrower here, ${N(f2(c.width))} against ${N(f2(b.width))} from bottom to top, on average. A poor σ̂ makes it wider in the wrong places.`]]; },
        scn: ['width'], set: scn('width', 0), run: 'Normal',
        watch: () => { const m = many(200, 'abs'); return `Each split adds one count to the histogram on the right. After 1,000 splits the tile Mean A shows ${pc(m.cov)}, and still ${pc(m.below)} of the splits fall below 90%. Most misses, the rose squares, are on the right. Then click the version “Scaled width”.`; },
        ask: ['Your band covers 87% of one new batch of 300 points. Is the method broken?', () => { const c = many(200, 'abs').c, s = c.filter(v => v <= 0.87 + 1e-9).length / c.length; return `Not necessarily. In these 1,000 splits, ${pc(s)} had a coverage of 87% or less, though everything was right. Each of them drew new calibration points. If one band stays low batch after batch, its calibration points were unlucky or the data have changed. New calibration points help in both cases.`; }] },

      { id: 'drift', short: 'The data change', title: 'When the data change', color: 'rose',
        def: 'The guarantee holds for new points from <b>the same source</b> as the calibration points. When the source changes, the promise is void, and the calculation does not notice. Such a change is often called <b>drift</b> or distribution shift.',
        idea: 'A sensor moves to a hotter room, or a hospital gets other patients. The model is the same, the band is the same, and only the inputs differ. Here the new inputs are all above 6, where the noise is large.',
        sym: '\\([\\hat y-\\hat q,\\ \\hat y+\\hat q]\\) is the band: the prediction, down and up by the threshold \\(\\hat q\\). \\(\\hat q_{\\text{new}}\\) is the threshold from the new calibration points. \\(k\\) is the rank of the score that you pick, and \\(n\\) the number of calibration points. The new inputs lie in the gold strip.',
        scn: ['drift'],
        facts: () => { const a = once('scdr', () => A.measure(A.full({ p: 'B', nc: 200, sc: 'scaled', dr: 1 }))); return [['Not a bug', 'the method did what it promised, for another source'], ['Calibrate again', 'with fresh points from the new source. The model may stay.', 'g'], ['A better score helps', `the scaled band knows that the noise grows. With the same change it still holds ${N(pc(a.cov))} on average.`, 'g'], ['It cannot save you', 'when the relation between x and y itself changes. Then the model must be trained again.', 'b'], ['Part A, too', 'a calibration map holds only for data like its validation rows', 'b']]; },
        work: NOTICE, set: scn('drift', 1),
        watch: () => `All test points are to the right of the gold line. The tile Mean A shows ${pc(VER('drift', 1).cov)}. Then click “Fix: calibrate again”: the band gets wider, and the mean goes back to ${pc(VER('drift', 2).cov)}.`,
        ask: ['After the change, could the hit rate also go up?', () => `Yes. If only the quiet inputs on the left arrived, the band would be too wide for them. In lesson 8, the left half had ${pc(many(200, 'abs').L)}. That is safe but wasteful. Either way the 90% no longer means what it says.`] },

      { id: 'choose', short: 'Judge and choose', title: 'Is it good, and which method?', color: 'gold',
        def: '<b>Judging a probability</b> takes two questions. Is it <b>calibrated</b>: does it come true as often as it says? And is it <b>sharp</b>: does it dare to go near 0 and 1?',
        idea: 'Four classifiers and four choices of a map. The number is the ECE on the test rows, lower is better. The closer a line is to the diagonal, the better promise and outcome agree. Click a picture to open it in the lab, then press Fit.',
        table: {
          note: () => `The lab calls these four, in this order: Overconfident network, Underconfident model, Overconfident and biased, Not a sigmoid shape. 500 validation rows, 2,000 test rows, 10 bins of equal width, one fixed data set each (the lab has no seed to set). This is a look, not a choice: choose on validation rows. A green frame means an ECE below 0.03. Do not rank those: even the true chances get ${f3(Math.min(...Object.keys(KIND).map(TRUE)))} to ${f3(Math.max(...Object.keys(KIND).map(TRUE)))} on these rows, because every bin has some luck in it.`,
          rows: Object.entries(KIND), cols: Object.keys(MET).map(m => [m, MET[m], HC[m]]), metric: 'ECE', show: s => f3(s), hi: s => s < 0.03, score: (k, m) => ev(k, m).ece,
          draw: (k, m) => (ctx, w, h, C) => { const v = PG.view({ x0: 0, x1: 1, y0: 0, y1: 1 }, w, h, { pad: 6 }); K.seg(ctx, v, [0, 0], [1, 1], C.ink2, 1.2, [4, 3]); relLine(ctx, v, ev(k, m).bins, C, C[HC[m]], 0, [], 2.4); },
          set: cellSet, watch: (k, m) => (m === 'none' ? `${A.KINDS[k].name}, no map: the tile ECE A shows ${f3(ev(k, m).ece)}. Choose a method under Map A, then press Fit.` : `${A.KINDS[k].name}, with ${A.METHODS[m]} as map A. Press Fit: the tile ECE A goes from ${f3(ev(k, 'none').ece)} to ${f3(ev(k, m).ece)}. Map B is the raw model.`)
        },
        tex: '\\begin{gathered}\\text{Brier}=\\frac1n\\sum_i(\\hat p_i-y_i)^2\\\\[2pt] \\text{log loss}=-\\frac1n\\sum_i\\ln q_i\\end{gathered}',
        sym: '\\(\\sum_i\\) now adds up over all \\(n\\) test examples. \\(y_i\\) is 1 or 0, the true class. \\(q_i\\) is the probability given to the right class: \\(\\hat p_i\\) for class 1, \\(1-\\hat p_i\\) for class 0. Both measures are <b>proper</b>: on average, you do best by saying what you really believe. The lab keeps probabilities a tiny step (0.000001) away from 0 and 1 in the log loss, because ln 0 has no finite value.',
        work: LAZY,
        tree: { q: 'What do you need from the model?', ways: [
          ['An honest probability', 'What is wrong with it?', [['Only too sure, or too timid', 'Temperature', 'blue'], ['It also leans to one class', 'Platt', 'purple'], ['An odd shape, and many rows', 'Isotonic', 'rose']]],
          ['A range or a list', 'What does it predict?', [['A number, even noise', 'Same width', 'blue'], ['A number, uneven noise', 'Scaled width', 'purple'], ['A class', 'Prediction set', 'teal']]]] },
        own: '<b>Your own data:</b> press “Your data…” in the lab. Part A needs a column with the true label (0 or 1) and one with the probability or score. Half the rows fit the maps, the other half test them. Part B needs a measured value and an input or a prediction. Look at the diagram first, then at the ECE and the log loss. If two maps come out about equal, take the simpler one. If you choose the map by these test numbers, check it once more on new rows.',
        scn: ['lazy'], set: scn('lazy', 2), watch: () => `This is the lazy forecaster. The first picture has one dot, close to the diagonal, and the tile ECE A shows ${f3(LAZY().c.ece)}. Now compare the log loss of the three versions in the chart at the bottom: lazy has the highest. For a small test of what you learned, open the tab Guess first.`,
        ask: ['Can a model have high accuracy and bad calibration?', () => { const r = ev('under', 'none'), t = ev('under', 'temp'); return `Yes. The underconfident model has the highest raw accuracy of the four, ${f3(r.acc)}, with an ECE of ${f3(r.ece)}. Temperature brings the ECE to ${f3(t.ece)} and leaves the accuracy as it is. The two are different questions.`; }] }
    ],
    words: [['calibration', 'whether probabilities come true as often as they say'], ['score z, logit', 'the number before the S-curve; any size, positive or negative'], ['raw', 'the model’s own output, before any repair'], ['overconfident, underconfident', 'too close to 0 and 1, or too close to 0.5'], ['validation set', 'rows used to fit the map; the model has not seen them'], ['test set', 'rows used only to judge'], ['bin', 'a group of examples with similar probabilities'], ['conf, frac', 'the mean probability in a bin, and its share of class 1'], ['drift', 'the new data come from another source than the old ones'], ['ECE', 'expected calibration error: the average gap, weighted by the size of the bins'], ['Brier score', 'the mean squared distance between the probability and the answer (0 or 1)'], ['log loss, NLL', 'the mean of −ln(probability of the right class); also called negative log-likelihood'], ['Acc. (accuracy)', 'the share of right answers when 0.5 decides'], ['proper score', 'a score that is best, on average, for honest probabilities'], ['sharp', 'far from the average, close to 0 or 1'], ['calibration map', 'a curve that turns a raw probability into a repaired one'], ['Map A, Map B', 'two maps side by side: A solid blue, B dashed purple'], ['p̂', 'a repaired probability'], ['ideal map, true chance', 'the best possible map, known only because the data are made up'], ['ticks at the edges of the maps', 'validation rows: class 1 on top, class 0 at the bottom'], ['Newton step', 'one jump of the fit toward the lowest log loss'], ['β = 1/T', 'the number the lab really fits for the temperature'], ['Fit T on validation', 'finds T at once; the slider lets you set it by hand'], ['blocks, pools', 'steps of the staircase, and how often two were merged'], ['equal width, equal count', 'bins of the same width, or with the same number of examples (give or take one)'], ['validation examples', 'a slider: how many rows the maps are fitted on, 50 to 2,000'], ['conformal prediction', 'ranges or sets with a guaranteed average hit rate'], ['calibration points n', 'the points whose errors set the width of the band; ○ in the picture'], ['nonconformity score', 'how badly a point fits the prediction, such as |y − ŷ|'], ['miss rate α', 'the share of misses you accept; the aim is 1 − α'], ['k, q̂', 'the rank to pick, and the score with that rank'], ['staircase of sorted scores', 'its height is the share of scores up to that size; the marker is q̂'], ['coverage', 'the share of true values inside the band'], ['split', 'one draw of calibration and test points'], ['Mean A, Mean B', 'the average coverage over all splits so far'], ['left half, right half', 'test points with a small x, and with a large x'], ['σ̂(x)', 'the size of error the model expects at x; not the sigmoid σ'], ['exchangeable', 'any order of the points is equally likely, as with independent draws from one source'], ['prediction set', 'a list of classes that holds the right one often enough'], ['Section 8.3’s model', 'a polynomial of degree 5 (a smooth curve with six numbers), fitted to 200 made-up points whose noise grows with x'], ['its process as a table, Power forecasts', 'two made-up tables for part B: 400 rows of x and y, and 300 predictions with measured values'], ['Spam filter, Defect detector', 'two made-up tables for part A: 600 probabilities, and 600 scores'], ['support vector machine (SVM) margin', 'a score from a classifier that gives no probabilities; Platt scaling was made for it'], ['The second column is', 'for your own table in part B: an input x, or a finished prediction ŷ'], ['Slow, Normal, Fast', 'the speed of Run'], ['Download CSV', 'saves the test rows with their results as a table (comma-separated values)'], ['Pinned', 'the Inspector stays on the thing you clicked; Esc clears it']]
  };
  T.lessons.forEach(l => { l.steps = STEPS[l.id]; });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = Object.keys(KIND).flatMap(k => [() => fits(k), () => Object.keys(MET).forEach(m => ev(k, m)), () => TRUE(k)])
    .concat([SMALL, nll, valLL, SETS, ONE, WARP, () => ['none', 'platt', 'iso'].forEach(evW)], NS.map(n => () => LUCK(n)), [0, 1, 2].flatMap(i => [() => VER('drift', i), () => DR(i)]), [0, 1, 2, 3].flatMap(q => [() => part(200, 'abs', q), () => part(200, 'scaled', q), () => part(20, 'abs', q)]), T.lessons.filter(l => l.steps).map(l => () => l.steps()));
  T._check = { STEPS, COST, CLASSES, LAZY, SURE, ENOUGH, JUMP, NOTICE, LUCK, NS, BEST, VER, DR, evW, WARP, fits, ev, TRUE, SMALL, NINE, ONE, many, B20, B200, SETS, TEN };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).calibrate = T;
})();
