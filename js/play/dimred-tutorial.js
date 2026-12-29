/* The tutorial of the Dimensionality reduction lab: the content only (tutorial.js lays it out). It teaches the ideas from
   zero, so the lab can be used without the notes. Every picture and every number is computed here with dimred-algo.js on the
   same data, seeds and settings the “Show it in the lab” buttons open. The ringed point is the one the lab's modes start
   from (focus), so the Detective tab shows the same numbers for it. */
(function () {
  'use strict';
  const A = window.PGA.dimred, K = PG.tut, { f, par, rd, same, N, W, dot } = K, once = K.memo();
  const n = 150, KN = 10, MAXIT = 1000, EXIT = 100, SNAPS = [0, 25], IT = 25;   // as KT, MAXIT and EXIT in dimred.js; IT = the t-SNE round of the t-SNE lesson (early: from about round 50 on, browsers differ in the last digits)
  const NAME = { pca: 'PCA', mds: 'Classical MDS', iso: 'Isomap', tsne: 't-SNE' }, COLOR = { pca: 'blue', mds: 'teal', iso: 'purple', tsne: 'orange' }, METHODS = Object.keys(NAME);
  // the four datasets. Roll: seed 58 is a sample where k = 6 links the sheet well and k = 7 adds one short circuit
  const SETS = {
    roll: { name: 'Swiss roll (3‑D)', seed: 58, ik: 6, perp: 30 }, scurve: { name: 'S‑curve (3‑D)', seed: 2, ik: 8, perp: 30 },
    clusters10: { name: 'Clusters (10‑D)', seed: 5, ik: 8, perp: 12 }, digits: { name: 'Digits (64‑D)', seed: 14, ik: 8, perp: 30 }
  };
  // the lab settings (link parameters) of method m on dataset d
  const preset = (d, m, more) => Object.assign({ d, n, noise: 0.3, seed: SETS[d].seed, m, k: KN, ik: SETS[d].ik, perp: SETS[d].perp, lr: 100, ex: 12, init: 'random', rk: 2, md: 'l2' }, more || {});

  /* ---------- the runs (as dimred.js makes them) ---------- */
  const data = d => once('d' + d, () => {
    const D = A.makeData(d, { n, noise: 0.3, seed: SETS[d].seed }), D2 = A.sqdist(D.X), ord = A.neighborOrder(D2, n); let i = 0;
    if (D.t) for (let j = 1; j < n; j++) if (Math.abs(D.t[j] - 0.3) < Math.abs(D.t[i] - 0.3)) i = j;   // defaultFocus of the lab's modes
    return Object.assign(D, { D2, ord, i });
  });
  const pca = d => once('pca' + d, () => A.pca(data(d).X));
  const align = (Y, d) => { const P = pca(d).Y; for (let c = 0; c < 2; c++) if (Y.reduce((s, y, i) => s + y[c] * P[i][c], 0) < 0) Y.forEach(y => (y[c] = -y[c])); return Y; };
  const mds = (d, l1) => once('mds' + d + (l1 || ''), () => { const r = A.classicalMDS(l1 ? A.sqManhattan(data(d).X) : data(d).D2, n, 2); align(r.Y, d); return r; });
  const iso = (d, k) => once('iso' + d + (k || SETS[d].ik), () => { const r = A.isomap(data(d).D2, n, k || SETS[d].ik); align(r.Y, d); r.short = jumps(data(d), r); return r; });
  // links that jump between layers of the sheet (the rule of fitIso in dimred.js)
  function jumps(D, r) {
    if (!D.sheet) return []; const s0 = D.sheet.map(q => q[0]), len = Math.max(...s0) - Math.min(...s0), out = [];
    r.adj.forEach((mp, i) => mp.forEach((w, j) => { if (j > i) { const s = flat(D, i, j); if (s > 2.5 * w && s > 0.08 * len) out.push([i, j]); } })); return out;
  }
  const flat = (D, i, j) => Math.hypot(D.sheet[i][0] - D.sheet[j][0], D.sheet[i][1] - D.sheet[j][1]);
  // t-SNE runs on demand and in pieces: tsne(d, 200) makes sure that 200 rounds are done
  function tsne(d, upto) {
    const T = once('ts' + d, () => ({ P: A.tsneP(data(d).D2, n, SETS[d].perp), st: A.tsneInit(n, { seed: SETS[d].seed * 7 + 3 }), snap: {} })), st = T.st, to = upto == null ? MAXIT : upto;
    for (;;) { if (SNAPS.includes(st.iter)) T.snap[st.iter] = Float64Array.from(st.Y); if (st.iter >= to) break; A.tsneStep(st, T.P.P, { lr: 100, exag: 12, exagIters: EXIT }); }
    return T;
  }
  const pairs = Y => Array.from({ length: n }, (_, i) => [Y[2 * i], Y[2 * i + 1]]);
  const mapOf = (d, m) => (m === 'pca' ? pca(d).Y : m === 'mds' ? mds(d).Y : m === 'iso' ? iso(d).Y : once('tsY' + d, () => pairs(tsne(d).st.Y)));
  // the two scores of the lab for any map of dataset d
  const near = (d, i) => data(d).ord.order[i].slice(0, KN);
  const scoreY = (d, Y) => { const e = A.knnLists(A.sqdist(Y), n, KN), D = data(d); return { knn: e, trust: A.trustworthiness(D.ord.rank, n, e, KN), kept: A.preservation(D.ord.order.map(o => o.slice(0, KN)), e) }; };
  const score = (d, m) => once('q' + d + m, () => scoreY(d, mapOf(d, m)));
  const diff = (d, m, i) => A.neighborDiff(near(d, i), score(d, m).knn[i]);
  const T3 = v => v.toFixed(3), pct = v => (100 * v).toFixed(0) + '%', pc1 = v => (100 * v).toFixed(1) + '%';   // as the lab's tiles print them
  const len = v => Math.sqrt(v.reduce((s, q) => s + q * q, 0)), list = (v, d) => N(`(${v.map(q => f(q, d)).join(', ')})`), sum = v => v.reduce((s, q) => s + q, 0);
  const share = (d, k) => sum(pca(d).ratio.slice(0, k));

  // the scenarios of the lab: version v of scenario k, the run the page itself shows (each is computed once for both), and the settings that open it
  const vi = (k, v) => A.scenario(k).variants.findIndex(q => q.key === v), SC = (k, v) => A.version(k, vi(k, v)).run;
  const open = (k, v) => Object.assign({}, A.scenarioSet(A.scenario(k), vi(k, v)), { sn: k, sv: v });
  const facts = (k, v) => once(`gf${k}/${v}`, () => A.groupFacts(SC(k, v).Y, SC(k, v).B.D.labels)), inData = (k, v) => once('gd' + k, () => A.groupFacts(SC(k, v).B.D.X, SC(k, v).B.D.labels));
  const kept = (k, v) => N(pct(SC(k, v).q.pres)), no = id => T.lessons.findIndex(l => l.id === id) + 1;

  /* ---------- drawing ---------- */
  const ramp = (C, t) => { const s = [C.blue, C.teal, C.green, C.gold, C.orange, C.rose], x = Math.max(0, Math.min(1, t)) * 5, k = Math.min(4, Math.floor(x)); return PG.mix(s[k], s[k + 1], x - k); };
  const classCol = (C, c) => [C.blue, C.orange, C.teal, C.purple, C.gold, C.rose, C.green, C.slate, PG.mix(C.blue, C.ink, 0.45), PG.mix(C.orange, C.ink, 0.45)][c % 10];
  const colorOf = (D, C) => i => (D.t ? ramp(C, D.t[i]) : classCol(C, D.labels[i]));
  const shape = D => (D.t ? null : i => D.labels[i] % 3);   // groups also differ in shape
  const text = (ctx, C, s, x, y, o) => PG.text(ctx, s, x, y, Object.assign({ C, size: 11.5, halo: true }, o || {}));
  const circle = (ctx, x, y, C, r) => { ctx.beginPath(); ctx.arc(x, y, r || 7, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.4; ctx.stroke(); };
  const line = (ctx, a, b, color, lw, dash) => { ctx.beginPath(); ctx.setLineDash(dash || []); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.strokeStyle = color; ctx.lineWidth = lw || 1.5; ctx.stroke(); ctx.setLineDash([]); };
  // the lab's 3-D view at its starting angle: P(point) → [x, y, depth]
  function view3(D, w, h) {
    const mu = [0, 1, 2].map(j => sum(D.X.map(x => x[j])) / D.X.length), R = Math.max(...D.X.map(x => len(x.map((v, j) => v - mu[j])))), s = 0.46 * Math.min(w, h) / R, ca = Math.cos(0.45), sa = Math.sin(0.45), cb = Math.cos(0.8), sb = Math.sin(0.8);
    return p => { const x = p[0] - mu[0], y = p[1] - mu[1], z = p[2] - mu[2], z1 = -sa * x + ca * z; return [w / 2 + s * (ca * x + sa * z), h / 2 - s * (cb * y - sb * z1), (sb * y + cb * z1) / R]; };
  }
  function cloud(ctx, w, h, C, D, o) {   // the points in 3-D, far to near; o = { alpha, under(P), over(P) }
    o = o || {}; const P = view3(D, w, h), Q = D.X.map(P), col = colorOf(D, C); if (o.under) o.under(P, Q);
    ctx.globalAlpha = o.alpha || 1; Q.map((_, i) => i).sort((a, b) => Q[a][2] - Q[b][2]).forEach(i => { const near = (Q[i][2] + 1) / 2; ctx.beginPath(); ctx.arc(Q[i][0], Q[i][1], 2.1 + 1.3 * near, 0, 7); ctx.fillStyle = PG.mix(col(i), C.surface, 0.5 * (1 - near)); ctx.fill(); }); ctx.globalAlpha = 1;
    if (o.over) o.over(P, Q);
  }
  const viewOf = (Y, w, h, pad) => { const x = Y.map(y => y[0]), y = Y.map(q => q[1]); return PG.view({ x0: Math.min(...x), x1: Math.max(...x), y0: Math.min(...y), y1: Math.max(...y) }, w, h, { equal: true, pad: pad == null ? 14 : pad }); };
  function flatMap(ctx, w, h, C, D, Y, o) {   // a 2-D map in the lab's colors; o = { alpha, under(v), over(v), r, pad, zoom: the points to fill the picture with }
    o = o || {}; const v = viewOf(o.zoom ? o.zoom.map(i => Y[i]) : Y, w, h, o.pad), draw = () => { if (o.under) o.under(v); K.dots(ctx, v, Y, colorOf(D, C), { r: o.r || Math.max(1.5, w / 80), alpha: o.alpha, cls: shape(D) }); if (o.over) o.over(v); };
    if (o.zoom) K.clip(ctx, w, h, draw); else draw(); return v;
  }
  // an 8 × 8 image: ink on paper, or blue for plus and orange for minus
  function img8(ctx, C, v, x, y, s, two, max) {
    const c = s / 8, mx = max || (two ? Math.max(...v.map(Math.abs)) : 1);
    v.forEach((q, t) => { ctx.fillStyle = PG.mix(C.surface, two ? (q < 0 ? C.orange : C.blue) : C.ink, Math.min(1, Math.max(0, (two ? Math.abs(q) : q) / mx))); ctx.fillRect(x + (t % 8) * c, y + Math.floor(t / 8) * c, c + 0.4, c + 0.4); });
    ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(x, y, s, s);
  }
  // the digits map with the little images themselves as marks, in the color of their digit
  function stamp(ctx, C, D, i, x, y, s) { const c = s / 8, col = classCol(C, D.labels[i]); D.X[i].forEach((q, t) => { if (q > 0.25) { ctx.globalAlpha = Math.min(1, q); ctx.fillStyle = col; ctx.fillRect(x - s / 2 + (t % 8) * c, y - s / 2 + Math.floor(t / 8) * c, c + 0.2, c + 0.2); } }); ctx.globalAlpha = 1; }
  // the map of one version of a scenario
  const mapPic = (k, v, o) => (ctx, w, h, C) => { const q = SC(k, v); flatMap(ctx, w, h, C, q.B.D, q.Y, typeof o === 'function' ? o(q, C, ctx) : o); };
  // four named squares, two by two: [[name, draw(x, y, s)], …]
  function four(ctx, w, h, C, L) { const s = Math.min((w - 30) / 2, (h - 62) / 2), x0 = (w - 2 * s - 12) / 2; L.forEach(([name, d], q) => { const x = x0 + (q % 2) * (s + 12), y = 22 + (q >> 1) * (s + 24); text(ctx, C, name, x + s / 2, y - 10, { align: 'center', bold: true }); d(x, y, s); }); }
  // a table of numbers for all points, in the order of the sheet (every third point), as colored cells
  function grid(ctx, w, h, C, D, val, o) {
    const ids = D.X.map((_, i) => i).sort((a, b) => D.t[a] - D.t[b]).filter((i, q) => q % 3 === 0 || i === D.i || (o.marks || []).some(k => k[0] === i)), m = ids.length, x0 = 20, s = (Math.min(w, h) - x0 - 6) / m, mx = Math.max(...ids.flatMap(i => ids.map(j => Math.abs(val(i, j)))));
    ids.forEach((i, r) => ids.forEach((j, c) => { const q = val(i, j); ctx.fillStyle = PG.mix(C.surface, q < 0 ? C.orange : o.color, Math.abs(q) / mx); ctx.fillRect(x0 + c * s, x0 + r * s, s + 0.3, s + 0.3); }));
    ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(x0, x0, m * s, m * s); const r = ids.indexOf(D.i); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.strokeRect(x0, x0 + r * s - 1, m * s, s + 2);
    ids.forEach((i, q) => { ctx.fillStyle = ramp(C, D.t[i]); ctx.fillRect(x0 + q * s, 6, s + 0.3, 8); ctx.fillRect(6, x0 + q * s, 8, s + 0.3); });
    // the cells the captions name: a box in the outlined row and its letter below
    (o.marks || []).forEach(([p, name]) => { const c = ids.indexOf(p), x = x0 + c * s; ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.strokeRect(x - 2, x0 + r * s - 3, s + 4, s + 6); text(ctx, C, name, x + s / 2, x0 + r * s + s + 14, { bold: true, size: 13, align: 'center' }); });
  }
  const links = (ctx, C, pos, r, lw) => { ctx.beginPath(); r.adj.forEach((mp, i) => mp.forEach((_, j) => { if (j > i) { ctx.moveTo(pos(i)[0], pos(i)[1]); ctx.lineTo(pos(j)[0], pos(j)[1]); } })); ctx.strokeStyle = PG.rgba(C.ink2, 0.35); ctx.lineWidth = lw || 0.8; ctx.stroke(); };
  const poly = (ctx, P, color, lw) => { ctx.beginPath(); P.forEach((p, q) => (q ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.stroke(); };
  const tag = (ctx, C, s, p, dx, dy) => text(ctx, C, s, p[0] + (dx == null ? 10 : dx), p[1] + (dy == null ? -9 : dy), { bold: true, size: 13 });

  /* ---------- the lessons, step by step ---------- */
  // the roll: the ringed point i, its nearest point j, and the point e with the longest detour (the lab picks the same one)
  const roll = () => once('rollpts', () => {
    const D = data('roll'), i = D.i, r = iso('roll'), g = j => r.G[i * n + j], s = j => Math.sqrt(D.D2[i * n + j]); let e = -1, best = -1;
    for (let j = 0; j < n; j++) if (j !== i && g(j) - s(j) > best) { best = g(j) - s(j); e = j; }
    return { D, i, j: D.ord.order[i][0], e, straight: s(e), walk: g(e), path: A.path(r.pred, n, i, e), s };
  });
  const apart = (Y, i, j) => Math.hypot(Y[i][0] - Y[j][0], Y[i][1] - Y[j][1]);
  const STEPS = {
    start() {
      const D = data('digits'), i = D.i, x = D.X[i], Y = pca('digits').Y, d = diff('digits', 'pca', i), px = K.pickBest(64, t => x[t] < 0.995, t => -x[t]), q = m => score('digits', m);
      const small = (ctx, v, C) => D.X.forEach((_, j) => stamp(ctx, C, D, j, v.X(Y[j][0]), v.Y(Y[j][1]), 12));
      return { ok: d.kept.length + d.lost.length === KN, list: [
        { t: 'Measure', d: 'Write every item as a list of numbers.', alt: 'An image of a zero made of 8 by 8 pixels, one pixel outlined', tex: 'x=(x_1,\\,x_2,\\,\\dots,\\,x_{64})',
          draw: (ctx, w, h, C) => { const s = Math.min(w, h) - 28; img8(ctx, C, x, 14, 14, s); ctx.strokeStyle = C.orange; ctx.lineWidth = 3; ctx.strokeRect(14 + (px % 8) * s / 8, 14 + Math.floor(px / 8) * s / 8, s / 8, s / 8); },
          n: [`This small image of a ${D.labels[i]} has 8 × 8 = 64 pixels, so 64 numbers from 0 to 1. The outlined pixel is ${N(f(x[px]))}.`, 'We say: a point in 64 dimensions. (The images are made up for this lab.)'] },
        { t: 'Draw a map', d: 'Give every item a place in the plane. Similar items should land close.', alt: 'A map of 150 small digit images, the followed one ringed', tex: 'x\\in\\mathbb R^{64}\\ \\longrightarrow\\ y\\in\\mathbb R^{2}',
          draw: (ctx, w, h, C) => { const v = viewOf(Y, w, h); small(ctx, v, C); circle(ctx, v.X(Y[i][0]), v.Y(Y[i][1]), C, 10); },
          n: [`${n} images, ${n} places. The ringed one is our ${D.labels[i]}, now only two numbers: ${list(Y[i], 1)}.`, `This map was made by principal component analysis (PCA), see lesson ${no('pca')}.`] },
        { t: 'Compare neighbors', d: `Find its ${KN} nearest items in the data, and again on the map.`, alt: 'Lines from the ringed image to kept, lost and new neighbors', tex: `\\underbrace{${d.kept.length}}_{\\text{kept}}+\\underbrace{${d.lost.length}}_{\\text{lost}}=${KN}`,
          draw: (ctx, w, h, C) => K.clip(ctx, w, h, () => { const L = d.lost.concat(d.added, d.kept), v = viewOf(L.concat(i).map(j => Y[j]), w, h, 20), at = j => [v.X(Y[j][0]), v.Y(Y[j][1])]; K.dots(ctx, v, Y.filter((_, j) => j !== i && !L.includes(j)), C.ink2, { r: 2.4, alpha: 0.4 }); d.lost.forEach(j => line(ctx, at(i), at(j), C.rose, 1.8)); d.added.forEach(j => line(ctx, at(i), at(j), C.gold, 2.2, [4, 3])); d.kept.forEach(j => line(ctx, at(i), at(j), C.green, 3.6)); L.concat(i).forEach(j => stamp(ctx, C, D, j, ...at(j), 20)); circle(ctx, ...at(i), C, 13); }),
          n: ['The map around our image, enlarged.', `${dot('green', 'Kept')} (thick): ${d.kept.length} are near in both.<br>${dot('rose', 'Lost')} (thin): ${d.lost.length} are near in the data only.<br>${dot('gold', 'New')} (dashed): ${d.added.length} are near on the map only.`] },
        { t: 'Score', d: 'Average the share of kept neighbors over all items.', alt: 'Bars: the share of neighbors kept by the four methods', tex: `\\frac{\\text{kept}}{k}=\\frac{${d.kept.length}}{${KN}}=${f(d.kept.length / KN, 2)}`,
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, METHODS.map(m => ({ name: m === 'mds' ? 'MDS' : NAME[m], v: q(m).kept, text: pct(q(m).kept), color: C[COLOR[m]], on: m === 'pca' })), { name: 58, max: 1 }),
          n: [`That is our ${D.labels[i]}. Over all images the PCA map keeps ${N(pct(q('pca').kept))} of the neighbors. The map of t-SNE (t-distributed stochastic neighbor embedding, lesson ${no('tsne')}) keeps ${N(pct(q('tsne').kept))}.`] }] };
    },
    pca() {
      const { D, i } = roll(), p = pca('roll'), x = D.X[i], xc = x.map((v, t) => v - p.mean[t]), w1 = p.comps[0], ax = 'xyz'.split(''), S = p.cov, dg = S.map((r, t) => r[t]), z = p.Z[i], by = sum(w1.map((v, t) => rd(v, 2) * rd(xc[t], 2)));
      const tip = (P, j, s) => P(p.mean.map((v, t) => v + s * 1.6 * Math.sqrt(p.values[j]) * p.comps[j][t]));
      return { ok: xc.every((v, t) => same(rd(x[t], 2) - rd(p.mean[t], 2), v, 2)) && same(by, z[0], 1) && same(sum(p.comps[1].map((v, t) => rd(v, 2) * rd(xc[t], 2))), z[1], 1) && same(sum(dg.map(v => rd(v, 1))), p.total, 1) && same((rd(p.values[0], 1) + rd(p.values[1], 1)) / rd(p.total, 1), share('roll', 2), 3), list: [
        { t: 'Center', d: 'Subtract the mean, so that the middle of the cloud becomes zero.', alt: 'The Swiss roll in 3-D, its mean marked with a cross and one ringed point', tex: 'x-\\mu',
          draw: (ctx, w, h, C) => cloud(ctx, w, h, C, D, { alpha: 0.75, over: (P, Q) => { const m = P(p.mean); line(ctx, m, Q[i], C.ink, 2); line(ctx, [m[0] - 6, m[1] - 6], [m[0] + 6, m[1] + 6], C.ink, 2.6); line(ctx, [m[0] - 6, m[1] + 6], [m[0] + 6, m[1] - 6], C.ink, 2.6); tag(ctx, C, 'μ', m, 8, 12); circle(ctx, Q[i][0], Q[i][1], C); } }),
          n: [`The ringed point is ${list(x)}, the mean is ${list(p.mean)}.`, `The difference: ${list(xc)}.`] },
        { t: 'Measure the spread', d: 'How much does each measurement vary, and which ones vary together?', alt: 'The covariance matrix as a table of nine colored numbers', tex: '\\begin{gathered}S=\\tfrac{1}{n-1}\\textstyle\\sum_i(x_i-\\mu)\\\\(x_i-\\mu)^{\\top}\\end{gathered}',
          draw: (ctx, w, h, C) => K.heat(ctx, w, h, C, S, { rows: ax, cols: ax, pl: 22, num: 1, color: C.blue, neg: C.orange, on: [[0, 0], [1, 1], [2, 2]] }),
          n: [`The outlined numbers are the variances of x, y and z. Together: ${W(`${dg.map(v => f(v, 1)).join(' + ')} = ${f(p.total, 1)}`)}.`, 'The others say how two measurements move together.'] },
        { t: 'Find the directions', d: 'PC1 follows the largest spread. PC2 follows the largest spread left, at a right angle.', alt: 'The roll with the plane of PC1 and PC2', tex: 'S\\,w_j=\\lambda_j\\,w_j',
          draw: (ctx, w, h, C) => cloud(ctx, w, h, C, D, { alpha: 0.5, over: P => { const pt = (a, b) => P(p.mean.map((v, t) => v + 1.6 * a * Math.sqrt(p.values[0]) * p.comps[0][t] + 1.6 * b * Math.sqrt(p.values[1]) * p.comps[1][t])), o = P(p.mean); ctx.beginPath(); [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach((q, k) => { const u = pt(...q); k ? ctx.lineTo(u[0], u[1]) : ctx.moveTo(u[0], u[1]); }); ctx.closePath(); ctx.fillStyle = PG.rgba(C.blue, 0.13); ctx.fill(); ctx.strokeStyle = PG.rgba(C.blue, 0.6); ctx.lineWidth = 1.2; ctx.stroke(); [C.blue, C.orange].forEach((c, j) => { const e = tip(P, j, 1); PG.arrow(ctx, o[0], o[1], e[0], e[1], { color: c, lw: 3.4, head: 10 }); text(ctx, C, 'PC' + (j + 1), Math.max(18, Math.min(w - 18, e[0])), Math.max(10, Math.min(h - 10, e[1] + (e[1] > o[1] ? 13 : -13))), { bold: true, size: 13, align: 'center' }); }); } }),
          n: [`Variance along them: ${N(`λ₁ = ${f(p.values[0], 1)}`)}, ${N(`λ₂ = ${f(p.values[1], 1)}`)}, ${N(`λ₃ = ${f(p.values[2], 1)}`)}.`, `Two of them keep ${W(`(${f(p.values[0], 1)} + ${f(p.values[1], 1)}) / ${f(p.total, 1)} = ${pc1(share('roll', 2))}`)} of the variance.`] },
        { t: 'Project', d: 'Drop every point straight onto the plane of PC1 and PC2. That is the map.', alt: 'The PCA map: the roll seen from its open end, still rolled up', tex: 'z_j=w_j^{\\top}(x-\\mu)',
          draw: (ctx, w, h, C) => flatMap(ctx, w, h, C, D, p.Y, { under: v => { line(ctx, [4, v.Y(0)], [w - 4, v.Y(0)], C.line, 1.2); line(ctx, [v.X(0), 4], [v.X(0), h - 4], C.line, 1.2); }, over: v => { text(ctx, C, 'PC1 →', w - 6, v.Y(0) - 9, { align: 'right', bold: true }); text(ctx, C, '↑ PC2', v.X(0) + 5, 11, { bold: true }); circle(ctx, v.X(p.Y[i][0]), v.Y(p.Y[i][1]), C); } }),
          n: [`${N('z₁')} = ${W(w1.map((v, t) => `${par(v)}·${par(xc[t])}`).join(' + ') + ` = ${f(z[0], 1)}`)}, and ${N(`z₂ = ${f(z[1], 1)}`)}.`, `Here PC1 is ${N(`w₁ = ${list(w1)}`)}; z₂ uses PC2, ${N(`w₂ = ${list(p.comps[1])}`)}, in the same way.`, 'We look into the roll from its open end. It is still rolled up, and the width of the sheet is gone.'] }] };
    },
    rebuild() {
      const D = data('digits'), p = pca('digits'), i = REB, x = D.X[i], z = p.Z[i], k = 10, sq = v => sum(v.map(q => q * q)), all = sq(z), kept = sq(z.slice(0, k)), lost = sq(z.slice(k)), back = q => p.reconstruct(z, q), k90 = K90();
      return { ok: same(rd(kept, 2) + rd(lost, 2), all, 2) && same(rd(lost, 2) / rd(all, 2), lost / all, 2), loop: { from: 3, to: 4, ask: 'Is it too blurred?', back: 'Yes: keep more components', on: '' }, list: [
        { t: 'Learn the patterns', d: 'Find the average image and the principal components of all images.', alt: 'The average image and the first three components as images', tex: '\\mu,\\ w_1,\\ w_2,\\ \\dots,\\ w_k',
          draw: (ctx, w, h, C) => four(ctx, w, h, C, [['average μ', (a, b, s) => img8(ctx, C, p.mean, a, b, s)]].concat([0, 1, 2].map(j => [`w${'₁₂₃'[j]}`, (a, b, s) => img8(ctx, C, p.comps[j], a, b, s, true)]))),
          n: [`Each component is itself an image with 64 numbers: ${dot('blue', 'blue')} above zero, ${dot('orange', 'orange')} below. With a positive score, blue adds ink and orange takes it away. A negative score does the opposite.`] },
        { t: 'Score', d: 'Ask how much of each component this image holds.', alt: 'Bars: the first ten scores of the image', tex: 'z_j=w_j^{\\top}(x-\\mu)',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, z.slice(0, k).map((v, j) => ({ name: 'z' + (j + 1), v, color: v < 0 ? C.orange : C.blue })), { name: 34, zero: true }),
          n: [`Our image is a ${D.labels[i]}. We keep ${N(`k = ${k}`)} scores in place of its 64 numbers.`, `The first is ${N(f(z[0]))}, the second ${N(f(z[1]))}.`] },
        { t: 'Rebuild', d: 'Start from the average and add each component in its amount.', alt: 'The original image and three rebuilt versions', tex: '\\hat x=\\mu+\\sum_{j=1}^{k}z_j\\,w_j',
          draw: (ctx, w, h, C) => four(ctx, w, h, C, [['original', (a, b, s) => img8(ctx, C, x, a, b, s)]].concat([2, 10, 30].map(q => [`k = ${q}`, (a, b, s) => { img8(ctx, C, back(q), a, b, s); if (q === k) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2.4; ctx.strokeRect(a, b, s, s); } }]))),
          n: [`With 2 scores it is a blur. With ${k} you can read it, and with 30 it is close to the original.`] },
        { t: 'Check the loss', d: 'What is missing is exactly the scores you dropped.', alt: 'Curve: the share of variance kept grows with k', tex: '\\lVert x-\\hat x\\rVert^2=\\sum_{j>k}z_j^2',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 40, y0: 0, y1: 1 }, { x: 'components kept, k', y: 'share of variance', xt: [[2, '2'], [10, '10'], [k90, String(k90)], [30, '30'], [40, '40']], yt: [[0, '0'], [0.5, '50%'], [0.9, '90%']] }), P = Array.from({ length: 41 }, (_, q) => [q, share('digits', q)]); K.seg(ctx, v, [0, 0.9], [k90, 0.9], C.ink2, 1.2, [4, 3]); K.seg(ctx, v, [k90, 0], [k90, 0.9], C.ink2, 1.2, [4, 3]); K.line(ctx, v, P, C.green, 2.6); K.dots(ctx, v, [P[k]], C.green, { r: 5, stroke: C.ink }); text(ctx, C, `${pc1(P[k][1])}`, v.X(k) + 8, v.Y(P[k][1]) + 13, { bold: true, size: 13 }); },
          n: [`Squared size of ${N('x − μ')}: ${W(`${f(all)} = ${f(kept)} kept + ${f(lost)} lost`)}. That is ${W(`${f(lost)} / ${f(all)} = ${pct(lost / all)}`)} lost.`, `Over all images k = ${k} keeps ${N(pc1(share('digits', k)))} of the variance.`] }] };
    },
    mds() {
      const { D, i, j, e, straight, s } = roll(), r = mds('roll'), Y = r.Y, c = A.centerParts(D.D2, n, i, j), v1 = Y[i][0] / Math.sqrt(r.values[0]), flatD = apart(Y, i, e), sq = K.pickBest(n, q => q !== i, q => apart(Y, i, q) - s(q)), top = [0, 1, 2, 3].map(q => { const v = r.ritz[q]; return v > 1e-6 * r.ritz[0] ? v : 0; }), two = (r.values[0] + r.values[1]) / r.trace;
      return { ok: same(rd(s(j), 4) ** 2, c.d2, 2) && same((n - 1) * rd(pca('roll').values[0], 2), r.values[0], 0) && same(-0.5 * (rd(c.d2, 2)- rd(c.ri, 2) - rd(c.rj, 2) + rd(c.g, 2)), c.b, 2) && same(Math.sqrt(rd(r.values[0], 0)) * rd(v1, 4), Y[i][0], 2) && Y.every((y, q) => apart([y, pca('roll').Y[q]], 0, 1) < 1e-6), list: [
        { t: 'Distances', d: 'Write down how far every two points are apart. Forget the rest.', alt: 'A part of the table of distances, in the order of the sheet', tex: '\\delta_{ij}=\\lVert x_i-x_j\\rVert',
          draw: (ctx, w, h, C) => grid(ctx, w, h, C, D, (a, b) => Math.sqrt(D.D2[a * n + b]), { color: C.teal, marks: [[j, 'a'], [e, 'b']] }),
          n: ['About every third point is drawn, in the order of the sheet. Strong color: far apart.', `Outlined row, the ringed point: its nearest point <b>a</b> is ${N(f(s(j), 4))} away, a far point <b>b</b> is ${N(f(straight))}.`] },
        { t: 'Center', d: 'Turn distances into agreement: do two points lie on the same side of the middle?', alt: 'The centered table B', tex: '\\begin{gathered}B_{ij}=-\\tfrac12\\bigl(\\delta_{ij}^2\\\\-\\,r_i-r_j+g\\bigr)\\end{gathered}',
          draw: (ctx, w, h, C) => grid(ctx, w, h, C, D, (a, b) => r.B[a * n + b], { color: C.teal, marks: [[j, 'a']] }),
          n: [`${dot('teal', 'Teal')}: same side. ${dot('orange', 'Orange')}: opposite sides.`, `Ringed point and <b>a</b>: ${W(`${f(s(j), 4)}² = ${f(c.d2)}`)}, row means ${N(f(c.ri))} and ${N(f(c.rj))}, mean of all ${N(f(c.g))}.`, W(`−½ · (${f(c.d2)} − ${f(c.ri)} − ${f(c.rj)} + ${f(c.g)}) = ${f(c.b)}`)] },
        { t: 'Keep two', d: 'Split B into its patterns (eigenvectors) and keep the two strongest.', alt: 'Bars: three eigenvalues, the third is small', tex: 'B\\,v_c=\\lambda_c\\,v_c',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, top.map((v, q) => ({ name: 'λ' + '₁₂₃₄'[q], v, text: f(v, 0), color: q < 2 ? C.teal : C.slate, on: q < 2 })), { name: 28, num: 46 }),
          n: [`The two hold ${N(pc1(two))} of the total, as in lesson ${no('pca')}. Each λ is n − 1 times the one there (n = ${n} points): ${W(`${n - 1} · ${f(pca('roll').values[0])} = ${f(r.values[0], 0)}`)}.`, 'Only three are not zero, because the points have three measurements.'] },
        { t: 'Place', d: 'Stretch each kept pattern. Its numbers are the places on the map.', alt: 'The MDS map: the same picture as PCA', tex: 'y_{ic}=\\sqrt{\\lambda_c}\\,v_{ic}',
          draw: (ctx, w, h, C) => flatMap(ctx, w, h, C, D, Y, { over: v => { const at = q => [v.X(Y[q][0]), v.Y(Y[q][1])]; line(ctx, at(i), at(e), C.ink, 1.6, [5, 4]); circle(ctx, ...at(i), C); circle(ctx, ...at(e), C, 5); tag(ctx, C, 'b', at(e)); } }),
          n: [`The ringed point: ${W(`√${f(r.values[0], 0)} · ${par(v1, 4)} = ${f(Y[i][0])}`)}, and on the second axis ${N(f(Y[i][1]))}.`, 'This is the PCA map again. With straight-line distances the two always agree (one may be mirrored).'] },
        { t: 'Check', d: 'Plot distances on the map against the true ones (Shepard diagram). Here: one pair in five.', alt: 'Shepard diagram: all dots on or below the diagonal', tex: '\\lVert y_i-y_j\\rVert\\ \\text{against}\\ \\delta_{ij}',
          draw: (ctx, w, h, C) => { const top = 26, v = K.axes(ctx, w, h, C, { x0: 0, x1: top, y0: 0, y1: top }, { x: 'distance in the data', y: 'on the map', xt: [[0, '0'], [10, '10'], [20, '20']], yt: [[0, '0'], [10, '10'], [20, '20']] }), P = []; for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b += 5) P.push([Math.sqrt(D.D2[a * n + b]), apart(Y, a, b)]); K.dots(ctx, v, P, C.teal, { r: 1.1, alpha: 0.5 }); K.seg(ctx, v, [0, 0], [top, top], C.ink2, 1.4, [5, 4]); [[straight, flatD, 'b'], [s(sq), apart(Y, i, sq), 'c']].forEach(q => { K.dots(ctx, v, [q], C.gold, { r: 5, stroke: C.ink }); tag(ctx, C, q[2], [v.X(q[0]), v.Y(q[1])], 9, q[2] === 'c' ? -5 : 11); }); },
          n: [`From the ringed point to <b>b</b> nothing is lost: ${N(f(flatD))}. A point <b>c</b> at the other edge of the sheet is ${N(f(s(sq)))} away in the data, but only ${N(f(apart(Y, i, sq)))} on the map.`, 'No dot is above the line: a shadow never makes a distance longer.'] }] };
    },
    iso() {
      const { D, i, e, straight, walk, path } = roll(), r = iso('roll'), bad = iso('roll', r.k + 1), Y = r.Y, nb = Array.from(r.adj[i].keys()), true2 = flat(D, i, e), [a, b] = bad.short[0], w2 = bad.G[i * n + e], p2 = A.path(bad.pred, n, i, e), qb = scoreBad();
      return { ok: bad.short.length === 1 && r.short.length === 0 && r.pieces === 1 && same(rd(walk, 2) / rd(straight, 2), walk / straight, 1), loop: { from: 1, to: 4, ask: 'Does a link jump between the layers?', back: 'Yes: choose a smaller k', on: '' }, list: [
        { t: 'Link neighbors', d: 'Join every point to its k nearest points.', alt: 'The roll as a net of links between neighbors', rule: 'link two points if one is among the k nearest of the other',
          draw: (ctx, w, h, C) => cloud(ctx, w, h, C, D, { under: (P, Q) => links(ctx, C, q => Q[q], r, 1), over: (P, Q) => { nb.forEach(q => line(ctx, Q[i], Q[q], C.purple, 3)); circle(ctx, Q[i][0], Q[i][1], C, 5); } }),
          n: [`${N(`k = ${r.k}`)} gives ${r.edges} links. The ringed point has ${nb.length} (thick lines).`, 'Short links stay on the sheet.'] },
        { t: 'Walk', d: 'Measure the shortest walk along the links, for every two points.', alt: 'The walk along the roll and the straight line across it', tex: '\\begin{gathered}d_G(i,j)=\\min_{\\text{walks}}\\\\ \\text{sum of link lengths}\\end{gathered}',
          draw: (ctx, w, h, C) => cloud(ctx, w, h, C, D, { alpha: 0.45, over: (P, Q) => { line(ctx, Q[i], Q[e], C.ink, 2, [6, 4]); poly(ctx, path.map(q => Q[q]), C.purple, 3.4); circle(ctx, Q[i][0], Q[i][1], C); circle(ctx, Q[e][0], Q[e][1], C, 5); tag(ctx, C, 'b', Q[e]); } }),
          n: [`To <b>b</b> it is ${N(f(straight))} straight through the air (dashed).`, `Along the sheet it is ${path.length - 1} links and ${N(f(walk))}, which is ${W(`${f(walk)} / ${f(straight)} = ${f(walk / straight, 1)}`)} times as far.`] },
        { t: 'Lay it flat', d: `Give these walking distances to MDS (lesson ${no('mds')}). It draws the map.`, alt: 'The Isomap map: the sheet unrolled, colors in order', tex: '\\begin{gathered}B_{ij}=-\\tfrac12\\bigl(d_G(i,j)^2\\\\-\\,r_i-r_j+g\\bigr)\\end{gathered}',
          draw: (ctx, w, h, C) => flatMap(ctx, w, h, C, D, Y, { under: v => links(ctx, C, q => [v.X(Y[q][0]), v.Y(Y[q][1])], r, 0.8), over: v => { const at = q => [v.X(Y[q][0]), v.Y(Y[q][1])]; poly(ctx, path.map(at), C.purple, 2.6); circle(ctx, ...at(i), C); circle(ctx, ...at(e), C, 5); tag(ctx, C, 'b', at(e), -4, -14); } }),
          n: [`The sheet is unrolled, and the colors are in order. The map keeps the walk to <b>b</b> almost exactly: ${N(f(apart(Y, i, e)))} against ${N(f(walk))}.`, `On the flat sheet this roll was made from, it is ${N(f(true2))}. A walk from point to point zigzags, so it comes out longer.`] },
        { t: 'Look for a short circuit', d: 'One link between two layers gives many walks a shortcut, and the map folds.', alt: 'The folded map with one more neighbor, the bad link marked', tex: `\\begin{gathered}d_G(i,b):\\\\ ${rd(walk, 2).toFixed(2)}\\ \\to\\ ${rd(w2, 2).toFixed(2)}\\end{gathered}`,
          draw: (ctx, w, h, C) => flatMap(ctx, w, h, C, D, bad.Y, { under: v => links(ctx, C, q => [v.X(bad.Y[q][0]), v.Y(bad.Y[q][1])], bad, 0.8), over: v => { const at = q => [v.X(bad.Y[q][0]), v.Y(bad.Y[q][1])]; line(ctx, at(a), at(b), C.rose, 4); circle(ctx, ...at(i), C); circle(ctx, ...at(e), C, 5); tag(ctx, C, 'b', at(e)); } }),
          n: [`${N(`k = ${bad.k}`)} adds more links. One of them (${dot('rose', 'thick')}), ${N(f(bad.adj[a].get(b)))} long, joins two layers.`, `The walk to <b>b</b> now takes ${p2.length - 1} links, and trustworthiness falls from ${N(T3(score('roll', 'iso').trust))} to ${N(T3(qb.trust))}.`] }] };
    },
    tsne() {
      const D = data('clusters10'), T = tsne('clusters10'), P = T.P, i = D.i, j = D.ord.order[i][0], d = Math.sqrt(D.D2[i * n + j]), sg = P.sigma[i], wt = q => Math.exp(-(q * q) / (2 * sg * sg)), dist = D.X.map((_, q) => Math.sqrt(D.D2[i * n + q])), tot = sum(dist.filter((_, q) => q !== i).map(wt));
      const Y0 = pairs(T.snap[0]), Y1 = pairs(T.snap[IT]), pt = A.tsnePoint(P, T.snap[IT], n, i, 12), row = pt.rows[0], att = pt.attract.map(v => -v), rep = pt.repel.map(v => -v), all = pt.grad.map(v => -v), YE = mapOf('clusters10', 'tsne'), kl0 = A.tsneKL(P.P, T.snap[0], n), grp = D.labels[i];
      return { ok: row.j === j && same(Math.exp(-(rd(d, 2) ** 2) / (2 * rd(sg, 2) ** 2)), wt(d), 2) && same(rd(wt(d), 2) / rd(tot, 2), row.pc, 2) && [0, 1].every(c => same(rd(att[c], 3) + rd(rep[c], 3), all[c], 3)), loop: { from: 3, to: 4, ask: `Fewer than ${MAXIT.toLocaleString('en-US')} rounds?`, back: 'Yes: compare and move again', on: 'no' }, list: [
        { t: 'Ask the data', d: 'Put a bell on the point. Near points get a high probability of being its neighbor.', alt: 'A bell curve over the distances from the ringed point', tex: 'p_{j|i}=\\frac{e^{-d_{ij}^2/2\\sigma_i^2}}{\\sum_{a\\ne i}e^{-d_{ia}^2/2\\sigma_i^2}}',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 6, y0: 0, y1: 1 }, { x: 'distance in the data', y: 'height of the bell', xt: [[0, '0'], [2, '2'], [4, '4'], [6, '6']], yt: [[0, '0'], [1, '1']] }); K.curve(ctx, v, wt, C.teal, 2.4); dist.forEach((q, k) => { if (k !== i && q <= 6) K.dots(ctx, v, [[q, wt(q)]], classCol(C, D.labels[k]), { r: 3.2, cls: () => D.labels[k] % 3 }); }); K.seg(ctx, v, [d, 0], [d, wt(d)], C.ink, 1.4, [3, 3]); K.dots(ctx, v, [[d, wt(d)]], C.teal, { r: 5, stroke: C.ink }); text(ctx, C, '#' + j, v.X(d) + 9, v.Y(wt(d)) - 7, { bold: true }); },
          n: [`From point #${i} the nearest is #${j}, ${N(f(d))} away. The bell has width ${N(`σ = ${f(sg)}`)}.`, W(`e^(−${f(d)}² / (2 · ${f(sg)}²)) = ${f(wt(d))}`), `The heights of all ${n - 1} other points, #${j} included, add up to ${N(f(tot))}, so ${W(`p = ${f(wt(d))} / ${f(tot)} = ${f(row.pc)}`)}.`] },
        { t: 'Start anywhere', d: 'Scatter all points in a tiny random cloud on the map.', alt: 'A random cloud: the five groups are mixed', tex: 'q_{j|i}=\\frac{1/(1+m_{ij}^2)}{\\sum_{a\\ne i}1/(1+m_{ia}^2)}',
          draw: (ctx, w, h, C) => flatMap(ctx, w, h, C, D, Y0, { over: v => circle(ctx, v.X(Y0[i][0]), v.Y(Y0[i][1]), C) }),
          n: [`The cloud is far smaller than it looks: its spread is only ${Math.sqrt(sum(Array.from(T.snap[0]).map(v => v * v)) / (2 * n)).toFixed(4)}. So the ${n - 1} others are almost equally near: ${W(`q = 1 / ${n - 1} = ${f(1 / (n - 1), 3)}`)}.`, 'Colors and shapes show the five true groups. t-SNE never sees them.'] },
        { t: 'Compare', d: 'For each point: which neighbors in the data are still too far on the map?', alt: 'Pairs of bars, data against map, for the five nearest points', tex: 'p_{j|i}\\ \\text{against}\\ q_{j|i}',
          draw: (ctx, w, h, C) => { const L = pt.rows.slice(0, 5), rh = (h - 34) / 5, x0 = 42, mx = Math.max(...L.map(q => Math.max(q.pc, q.qc))), B = (v, y, c) => { const bw = Math.max(1.5, (w - x0 - 40) * v / mx); ctx.fillStyle = c; ctx.fillRect(x0, y, bw, rh * 0.32); text(ctx, C, f(v), x0 + bw + 4, y + rh * 0.17, { size: 11, mono: true }); }; L.forEach((q, k) => { const y = 28 + k * rh; text(ctx, C, '#' + q.j, x0 - 6, y + rh * 0.36, { align: 'right', bold: !k }); B(q.pc, y, C.teal); B(q.qc, y + rh * 0.38, C.orange); }); ctx.fillStyle = C.teal; ctx.fillRect(10, 8, 9, 9); text(ctx, C, 'p, data', 23, 13); ctx.fillStyle = C.orange; ctx.fillRect(w / 2, 8, 9, 9); text(ctx, C, 'q, map', w / 2 + 13, 13); },
          n: [`Round ${IT}. For #${j} the data says ${N(f(row.pc))}, but the map only ${N(f(row.qc))}. It is too far away: pull.`] },
        { t: 'Move', d: 'Neighbors that are too far pull. All points push a little.', alt: 'The map around the followed point with the pull on the ringed point', tex: '\\begin{gathered}F_i=4\\textstyle\\sum_j(\\alpha p_{ij}-q_{ij})\\\\ \\cdot\\,w_{ij}\\,(y_j-y_i)\\end{gathered}',
          draw: (ctx, w, h, C) => flatMap(ctx, w, h, C, D, Y1, { alpha: 0.75, r: 3.6, pad: 26, zoom: near('clusters10', i).sort((a, b) => apart(Y1, i, a) - apart(Y1, i, b)).slice(0, KN - 1).concat(i), under: v => near('clusters10', i).forEach(q => line(ctx, [v.X(Y1[i][0]), v.Y(Y1[i][1])], [v.X(Y1[q][0]), v.Y(Y1[q][1])], C.teal, q === j ? 2.6 : 1.4, [4, 3])), over: v => { const at = q => [v.X(Y1[q][0]), v.Y(Y1[q][1])], o = at(i), L = 50 / Math.hypot(...all); K.dots(ctx, v, near('clusters10', i).map(q => Y1[q]), C.blue, { r: 4.6, stroke: C.ink }); PG.arrow(ctx, o[0], o[1], o[0] + L * all[0], o[1] - L * all[1], { color: C.ink, lw: 3.6, head: 11 }); circle(ctx, ...o, C); text(ctx, C, '#' + j, at(j)[0] + 9, at(j)[1] - 2, { bold: true }); } }),
          n: [`Our point, enlarged. ${dot('teal', 'Dashed')}: its ${KN} true neighbors. Arrow: the force, with α = 12.`, `Pull ${list(att, 3)}<br>Push ${list(rep, 3)}<br>Sum ${list(all, 3)}`] },
        { t: 'Done', d: 'Most neighbors are near each other again.', alt: 'Five separate groups', tex: 'C=\\sum_{i\\ne j}p_{ij}\\,\\ln\\frac{p_{ij}}{q_{ij}}',
          draw: (ctx, w, h, C) => flatMap(ctx, w, h, C, D, YE, { over: v => circle(ctx, v.X(YE[i][0]), v.Y(YE[i][1]), C) }),
          n: [`The mismatch C falls from ${N(f(kl0, 3))} at the start to ${N(f(T.st.kl, 3))}.`, `All five groups are apart, and ${N(pct(score('clusters10', 'tsne').kept))} of the neighbors are kept. Trustworthiness is ${N(T3(score('clusters10', 'tsne').trust))}.`] }], grp };
    }
  };
  const KS = [3, 4, 6, 8, 9, 10, 12, 15, 18, 22, 25], isoAt = k => once('kk' + k, () => { const r = A.fromLink(Object.assign(open('graph', 'good'), { ik: k }), SC('graph', 'good').B); return { kept: r.q.pres, short: r.short.length }; }), keptAt = k => isoAt(k).kept, firstBad = () => KS.find(k => k > 6 && isoAt(k).short > 0);
  Object.assign(STEPS, {
    scale() {
      const a = SC('scale', 'raw'), b = SC('scale', 'std'), D = a.B.D, S = b.B.D, sd = a.B.pca.cov.map((q, j) => Math.sqrt(q[j])), mu = a.B.pca.mean, nm = ['petal length', 'petal width', 'leaf width', 'height', 'soil water'], x = D.X[0], z = S.X[0], j = 0, w1 = a.B.pca.comps[0];
      return { ok: same((rd(x[j], 2) - rd(mu[j], 2)) / rd(sd[j], 2), z[j], 1) && Math.abs(w1[3]) > 0.95 && facts('scale', 'std').same > 0.9 && facts('scale', 'raw').same < 0.45, list: [
        { t: 'Compare the spreads', d: 'How much does each measurement vary, in its own unit?', alt: 'Bars: the standard deviation of the five measurements, two are very long', tex: 's_j=\\sqrt{S_{jj}}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, nm.map((q, t) => ({ name: q, v: sd[t], text: f(sd[t], sd[t] > 10 ? 0 : 1), color: t > 2 ? C.orange : C.teal, on: t > 2 })), { name: 84 }),
          n: [`${dot('orange', 'Height')} (in mm) and ${dot('orange', 'soil water')} (in g) have the largest numbers. The three ${dot('teal', 'small ones')} are in cm.`, 'These bars are standard deviations, the square roots of the variances.'] },
        { t: 'PCA as measured', d: 'The first direction follows the largest numbers.', alt: 'The PCA map of the raw numbers: three kinds mixed', tex: `w_1\\approx(0,\\,0,\\,0,\\,${f(w1[3])},\\,${f(w1[4])})`.replace(/−/g, '-'),
          draw: mapPic('scale', 'raw'),
          n: [`PC1 is almost only the height. The colors and shapes show the three kinds: only ${N(pct(facts('scale', 'raw').same))} of the neighbors on the map are of the same kind.`] },
        { t: 'Standardize', d: 'Subtract the mean, then divide by the standard deviation. The unit is gone.', alt: 'Bars: the five standardized numbers of one plant', tex: 'z_j=\\frac{x_j-\\mu_j}{s_j}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, nm.map((q, t) => ({ name: q, v: z[t], text: f(z[t], 1), color: z[t] < 0 ? C.orange : C.blue })), { name: 84, zero: true }),
          n: [`One plant. Its petal length: ${W(`(${f(x[j])} − ${f(mu[j])}) / ${f(sd[j])} = ${f(z[j], 1)}`)}.`, 'Now all five measurements can be compared.'] },
        { t: 'PCA again', d: 'No unit decides alone. The measurements that vary together come first.', alt: 'The PCA map of the standardized numbers: three separate kinds', tex: 'S\\,w_j=\\lambda_j\\,w_j',
          draw: mapPic('scale', 'std'),
          n: [`${N(pct(facts('scale', 'std').same))} of the neighbors are now of the same kind. PC1 mixes the two petal sizes and the leaf width, because they grow together from kind to kind.`] }] };
    },
    graph() {
      const q = v => SC('graph', v), net = v => mapPic('graph', v, (R, C, ctx) => ({ under: u => { const at = j => [u.X(R.Y[j][0]), u.Y(R.Y[j][1])]; links(ctx, C, at, R.fit, 0.7); }, over: u => R.short.forEach(([a, b], t) => { if (t % 3 === 0) line(ctx, [u.X(R.Y[a][0]), u.Y(R.Y[a][1])], [u.X(R.Y[b][0]), u.Y(R.Y[b][1])], C.rose, 1.1); }), r: 1.6 }));
      return { ok: q('few').fit.pieces > 1 && q('good').fit.pieces === 1 && !q('good').short.length && q('many').short.length > 20, list: [
        { t: 'Too few', d: 'With k = 3 the net has holes and falls apart.', alt: 'The Isomap map with three neighbors: thin threads and holes', rule: 'walks have to go around the holes',
          draw: net('few'), n: [`${N(q('few').fit.edges)} links in ${N(q('few').fit.pieces)} pieces. The lab joins the pieces at their closest points.`, `The map keeps ${kept('graph', 'few')} of the neighbors.`] },
        { t: 'Enough', d: 'With k = 6 the net is in one piece, and every link stays on the sheet.', alt: 'The Isomap map with six neighbors: a straight strip', rule: 'walks follow the sheet',
          draw: net('good'), n: [`${N(q('good').fit.edges.toLocaleString('en-US'))} links and no short circuit.`, `The strip is straight, and ${kept('graph', 'good')} of the neighbors are kept.`] },
        { t: 'Too many', d: 'With k = 25 some links jump over to the next layer.', alt: 'The Isomap map with 25 neighbors: a ring with many short circuits', rule: 'walks take the bridges',
          draw: net('many'), n: [`${N(q('many').short.length)} links (${dot('rose')}, one in three is drawn) cross the gap. The strip folds into a ring.`, `Only ${kept('graph', 'many')} of the neighbors are kept.`] },
        { t: 'Find the range', d: 'Draw the score for many k. Look for the plateau, and for the drop.', alt: 'Curve: neighbors kept against k, high in the middle, low on both sides', tex: '\\text{neighbors kept against }k',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 26, y0: 0, y1: 1 }, { x: 'neighbors in the graph, k', y: 'neighbors kept', xt: [[3, '3'], [6, '6'], [10, '10'], [15, '15'], [25, '25']], yt: [[0, '0'], [0.5, '50%'], [1, '100%']] }), P = KS.map(k => [k, keptAt(k)]); K.line(ctx, v, P, C.purple, 2.6); K.dots(ctx, v, P, C.purple, { r: 3.4 }); K.dots(ctx, v, P.filter(q => [3, 6, 25].includes(q[0])), C.gold, { r: 5.5, stroke: C.ink }); },
          n: ['Marked: the three maps before.', `The first short circuit comes at ${N('k = ' + firstBad())} and costs a lot at once: ${N(pct(keptAt(firstBad())))} are kept, after ${N(pct(keptAt(KS[KS.indexOf(firstBad()) - 1])))} at k = ${KS[KS.indexOf(firstBad()) - 1]}.`] }] };
    },
    tune() {
      const near2 = (v, c) => { const g = facts('start', v); return [0, 1, 2, 3, 4].filter(q => q !== c).reduce((a, b) => (g.gap(c, b) < g.gap(c, a) ? b : a)); }, moved = [0, 1, 2, 3, 4].find(c => near2('one', c) !== near2('two', c)), a = near2('one', moved), b = near2('two', moved), col = c => dot(['blue', 'orange', 'teal', 'purple', 'gold'][c]);
      return { ok: moved != null && SC('perp', 'mid').q.pres > SC('perp', 'low').q.pres && SC('perp', 'mid').q.pres > SC('perp', 'high').q.pres, list: [
        { t: 'Too low', d: 'With perplexity 2 every point holds on to about two others.', alt: 'The t-SNE map with perplexity 2: many small clumps', tex: '\\text{perplexity}_i=2^{H_i}',
          draw: mapPic('perp', 'low'), n: ['The five groups crumble into small clumps. The clumps mean nothing.', `The map keeps ${kept('perp', 'low')} of the 10 nearest neighbors.`] },
        { t: 'About one group', d: 'With 30 a point sees the rest of its own group.', alt: 'The t-SNE map with perplexity 30: five tight groups', tex: 'H_i=-\\sum_j p_{j|i}\\log_2 p_{j|i}',
          draw: mapPic('perp', 'mid'), n: [`Five clean groups, and ${kept('perp', 'mid')} of the neighbors kept: the best of the three.`] },
        { t: 'Higher', d: 'With 45 a point must also count points of other groups.', alt: 'The t-SNE map with perplexity 45: five groups, a little looser', tex: '45\\gt 30-1',
          draw: mapPic('perp', 'high'), n: ['A point has only 29 others in its own group, so some neighbors must come from outside.', `The groups survive, and ${kept('perp', 'high')} of the neighbors are kept.`] },
        { t: 'Start again', d: 'Perplexity 15, from two different random clouds.', alt: 'Two maps with the same five groups in other places', rule: 'same data, same settings, other first places',
          draw: (ctx, w, h, C) => ['one', 'two'].forEach((v, t) => { const s = Math.min(w, h / 2 - 20), y = t * h / 2; text(ctx, C, `start ${t + 1}`, 8, y + 12, { bold: true }); ctx.save(); ctx.translate((w - s) / 2, y + 16); const q = SC('start', v); flatMap(ctx, s, s, C, q.B.D, q.Y, { pad: 8, r: 1.8 }); ctx.restore(); if (!t) line(ctx, [8, h / 2], [w - 8, h / 2], C.line, 1); }),
          n: [`The same five groups in other places. The nearest group to ${col(moved)} was ${col(a)}, now it is ${col(b)}.`, 'So do not read anything into who stands next to whom.'] }] };
    },
    unsaid() {
      const s = facts('sizes', 'tsne').wide, sd = inData('sizes', 'tsne').wide, g = facts('gaps', 'low'), gd = inData('gaps', 'low'), P = facts('gaps', 'pca');
      return { ok: sd[1] / sd[0] > 5 && s[1] / s[0] < 1.2 && gd.gap(1, 2) / gd.gap(0, 1) > 3.8 && g.gap(1, 2) / g.gap(0, 1) < 1.2, list: [
        { t: 'Clumps from nothing', d: 'One round cloud, no groups. Perplexity 3 draws clumps anyway.', alt: 'A t-SNE map of a round cloud with many small clumps', rule: 'try a higher perplexity: clumps that vanish were never there',
          draw: mapPic('cloud', 'low'), n: ['150 points from one bell in ten dimensions. The color is the first measurement, from low to high.', 'Every point pulls its three nearest neighbors close, and that is all you see.'] },
        { t: 'Sizes', d: 'One group is much wider than the other. The map does not show it.', alt: 'Two groups that look equally wide on the map', tex: `\\frac{\\text{width 2}}{\\text{width 1}}:\\ ${rd(sd[1] / sd[0], 1).toFixed(1)}\\ \\to\\ ${rd(s[1] / s[0], 1).toFixed(1)}`,
          draw: mapPic('sizes', 'tsne'), n: [`In the data the ${dot('orange')} group is ${W(`${f(sd[1])} / ${f(sd[0])} = ${f(sd[1] / sd[0], 1)}`)} times as wide.`, `On the map: ${W(`${f(s[1])} / ${f(s[0])} = ${f(s[1] / s[0], 1)}`)}.`] },
        { t: 'Gaps', d: 'Three groups on a line, the third one far away. On the map all gaps look alike.', alt: 'Three groups with about equal gaps on the map', tex: `\\frac{\\text{gap 2–3}}{\\text{gap 1–2}}:\\ ${rd(gd.gap(1, 2) / gd.gap(0, 1), 1).toFixed(1)}\\ \\to\\ ${rd(g.gap(1, 2) / g.gap(0, 1), 1).toFixed(1)}`,
          draw: mapPic('gaps', 'low'), n: [`In the data the gap from ${dot('orange')} to ${dot('teal')} is ${W(`${f(gd.gap(1, 2), 1)} / ${f(gd.gap(0, 1), 1)} = ${f(gd.gap(1, 2) / gd.gap(0, 1), 1)}`)} times the gap from ${dot('blue')} to ${dot('orange')}.`, `On the map it is ${N(f(g.gap(1, 2) / g.gap(0, 1), 1))} times.`] },
        { t: 'Look again with PCA', d: 'PCA does not bend space, so sizes and gaps stay honest.', alt: 'The PCA map: two groups close together, the third far away', tex: 'z=w^{\\top}(x-\\mu)',
          draw: mapPic('gaps', 'pca'), n: [`The same three groups. Here the second gap is ${W(`${f(P.gap(1, 2), 1)} / ${f(P.gap(0, 1), 1)} = ${f(P.gap(1, 2) / P.gap(0, 1), 1)}`)} times the first, as in the data.`] }] };
    },
    bend() {
      const q = (k, v) => SC(k, v), Y = (k, v) => mapPic(k, v);
      return { ok: q('flat', 'pca').q.pres > q('flat', 'iso').q.pres && q('roll', 'iso').q.pres > q('roll', 'pca').q.pres + 0.2, list: [
        { t: 'Flat, with PCA', d: 'Ten measurements, but the points lie on a tilted flat sheet.', alt: 'The PCA map of the flat sheet: a clean strip', rule: 'PCA turns the sheet until we look straight at it',
          draw: Y('flat', 'pca'), n: [`Two components are enough. ${kept('flat', 'pca')} of the neighbors are kept.`] },
        { t: 'Flat, with Isomap', d: 'The walk from point to point zigzags, so it is a little too long.', alt: 'The Isomap map of the flat sheet: nearly the same strip', rule: 'more work, and no gain',
          draw: Y('flat', 'iso'), n: [`Nearly the same map, with ${kept('flat', 'iso')} of the neighbors.`] },
        { t: 'Rolled, with PCA', d: 'No way of turning the roll makes it flat.', alt: 'The PCA map of the roll: a spiral', rule: 'the front and back edge fall together',
          draw: Y('roll', 'pca'), n: [`Only ${kept('roll', 'pca')} are kept. The new neighbors come from far away, across the width of the sheet.`] },
        { t: 'Rolled, with Isomap', d: 'It follows the sheet and unrolls it.', alt: 'The Isomap map of the roll: a straight strip', rule: 'distance along the sheet, not through the air',
          draw: Y('roll', 'iso'), n: [`${kept('roll', 'iso')} are kept, and the colors are in order.`] }] };
    }
  });
  const REB = 1;   // the image followed in “Compress and rebuild”: the second one in the lab's strip
  const K90 = () => { let k = 1; while (share('digits', k) < 0.9) k++; return k; };
  const scoreBad = () => once('qbad', () => scoreY('roll', iso('roll', SETS.roll.ik + 1).Y));
  // how wide the groups are (root-mean-square distance to their middle) in the data and on a map
  const widths = (d, Y) => { const D = data(d); return Array.from({ length: D.K }, (_, c) => { const q = Y.filter((_, i) => D.labels[i] === c), mu = q[0].map((_, t) => sum(q.map(y => y[t])) / q.length); return Math.sqrt(sum(q.map(y => sum(y.map((v, t) => (v - mu[t]) ** 2)))) / q.length); }); };
  // the correlation between all distances in the data and on a map
  const corr = (d, m) => once('corr' + d + m, () => { const D = data(d), Y = mapOf(d, m), a = [], b = []; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { a.push(Math.sqrt(D.D2[i * n + j])); b.push(apart(Y, i, j)); } const ma = sum(a) / a.length, mb = sum(b) / b.length; return sum(a.map((v, k) => (v - ma) * (b[k] - mb))) / Math.sqrt(sum(a.map(v => (v - ma) ** 2)) * sum(b.map(v => (v - mb) ** 2))); });
  // trustworthiness, worked out for the PCA map of the roll (the lesson on judging)
  const SCORE = () => {
    const { D, i } = roll(), Y = pca('roll').Y, q = score('roll', 'pca'), d = diff('roll', 'pca', i), rk = (a, b) => D.ord.rank[a * n + b], R = d.added.map(j => rk(i, j)).sort((a, b) => a - b), pen = sum(R.map(r => r - KN)), all = sum(q.knn.map((l, a) => sum(l.map(j => Math.max(0, rk(a, j) - KN))))), M = n * KN * (2 * n - 3 * KN - 1);
    return { ok: same(1 - 2 * all / M, q.trust, 9), alt: 'The PCA map of the roll with the false neighbors of the ringed point', intro: `The ringed point on the PCA map of the roll, enlarged. It has ${d.added.length} new neighbors (${dot('gold', 'dashed')}).`,
      draw: (ctx, w, h, C) => flatMap(ctx, w, h, C, D, Y, { alpha: 0.5, r: 4, pad: 24, zoom: q.knn[i].concat(i), over: v => { const at = j => [v.X(Y[j][0]), v.Y(Y[j][1])]; d.added.forEach(j => { line(ctx, at(i), at(j), C.gold, 2, [4, 3]); K.dots(ctx, v, [Y[j]], colorOf(D, C)(j), { r: 5, stroke: C.ink }); }); circle(ctx, ...at(i), C, 8); } }),
      steps: [`In the data they rank ${W(R.map(r => r + 'th').join(', ').replace(/1th/g, '1st').replace(/2th/g, '2nd').replace(/3th/g, '3rd').replace(/11st/g, '11th').replace(/12nd/g, '12th').replace(/13rd/g, '13th'))} by distance.`, `Each costs its rank minus ${KN}. Together: ${N(pen)}.`, `All ${n} points together cost ${N(all)}. ${W(`T = 1 − 2 · ${all} / ${M.toLocaleString('en-US')} = ${T3(q.trust)}`)}`],
      so: 'One point can have several false neighbors while the score is still close to 1. Compare maps of the same data, and do not read 0.96 as “96% right”.' };
  };
  const PICK = {
    pca: () => `Look at the variance the components keep. But a high share is no proof of a good map: here two keep ${pc1(share('roll', 2))}, and only ${pct(score('roll', 'pca').kept)} of the neighbors stay.`,
    rebuild: () => `Take the smallest k that keeps enough variance, often 90%: here ${N(`k = ${K90()}`)}. Or stop where the bars of the <b>scree chart</b> (variance of each component) become flat.`,
    mds: () => 'Euclidean (straight line) is the usual choice. Manhattan adds up the sizes of all differences, without minus signs. One large difference then dominates the many small ones less.',
    iso: () => { const p = k => once('pieces' + k, () => A.componentsOf(A.knnGraph(data('roll').D2, n, k).adj).count), one = [3, 4, 5, 6].find(k => p(k) === 1); return `Start small and raise k until the net is in one piece, here from ${N(`k = ${one}`)}. Then watch for a sudden change of the map: that is often a short circuit.`; },
    tsne: () => 'Usually 5 to 50, and smaller than the groups you expect. Try several values and trust only what you see each time.'
  };

  /* ---------- the lessons ---------- */
  const T = {
    title: 'Dimensionality reduction, from zero',
    lead: 'No notes needed. The pictures are real runs on 150 to 300 points, and every button opens the same run in the lab above.',
    lab: s => (A.scenario(s.sn) ? T.lessons.find(l => (l.scn || []).includes(s.sn)).id : s.mx === 'showdown' || s.mx === 'guess' ? 'choose' : s.m === 'pca' && s.d === 'digits' ? 'rebuild' : s.m),
    lessons: [
      { id: 'start', short: 'Start here', title: 'What a flat map can keep', color: 'slate',
        def: '<b>Dimensionality reduction</b> describes every item with fewer numbers, while keeping what matters. With two numbers per item you can draw a map and look at the data.',
        idea: 'A photo has thousands of pixels, a machine hundreds of sensors. Nobody can look at so many numbers. A flat map can be looked at, but it cannot keep everything. So ask of every map: <b>what did it keep, and what did it lose?</b>',
        sym: () => `<b>Dimension</b> means the number of measurements per item. The map is also called an <b>embedding</b>. In the formulas, 64 numbers (\\(\\mathbb R^{64}\\)) become 2 (\\(\\mathbb R^2\\)), and \\(k=10\\) is how many neighbors we check. Near means a small straight-line distance. The lab shows two scores for a map. <b>Neighbors kept</b> is the average share of step 4. <b>Trustworthiness</b> asks the reverse question: are the neighbors on the map true ones? It is 1 when there is no false neighbor (lesson ${no('choose')}).`,
        facts: [['PCA', 'tries to keep the spread: the widest view of the data'], ['MDS', '(multidimensional scaling) tries to keep the distances between points'], ['Isomap', 'tries to keep the distances along a curved sheet'], ['t-SNE', 'tries to keep the near neighbors']],
        how: ['<b>Settings:</b> choose the data and a method. Then press <b>Play</b>: t-SNE moves its points step by step, the other three are done at once.', '<b>Pictures:</b> left the data (drag to turn it), right the map, below it all four maps and a strip with charts. Click any point.', '<b>Inspector:</b> says which neighbors the point kept, lost and gained, with the numbers of the method.', '<b>Tabs on top:</b> Detective explains one point, Storyteller replays a method, Showdown compares two, and Guess first tests you.'],
        set: preset('digits', 'pca'),
        watch: 'Four maps of the same images. Click a digit in the large map: green lines go to kept neighbors, red to lost ones, dashed gold to new ones. Then click the small t-SNE map.',
        ask: ['Can a flat map ever keep all distances?', () => 'Only if the data is really flat. In space, four points can all be equally far from each other: the corners of a pyramid with triangles on all sides. On paper only three can. So every method has to choose what to keep.'] },

      { id: 'pca', short: 'PCA', title: 'Principal component analysis (PCA)', color: 'blue',
        def: '<b>Principal component analysis (PCA)</b> finds the directions in which the data spreads most, and draws the data along the first two. These directions are the <b>principal components</b>: PC1, PC2 and so on.',
        idea: 'Think of a shadow on a wall. PCA turns the cloud until its shadow is as wide as possible. New data now, with only three measurements, so that you can see it: a <b>Swiss roll</b>, a flat sheet rolled up. The color says where on the sheet a point lies.',
        sym: '\\(x\\) is one point (here three measurements: x, y, z), \\(\\mu\\) the mean of all \\(n\\) points. \\(S\\) is the <b>covariance matrix</b>. A direction \\(w_j\\) that \\(S\\) only stretches is an <b>eigenvector</b>. The factor \\(\\lambda_j\\), its <b>eigenvalue</b>, is the variance along it. The numbers in \\(w_j\\) are called <b>loadings</b>. \\(z_j\\) is the <b>score</b>: the place of the point along \\(w_j\\) (not a grade for the map, as in the first lesson). \\(\\sum_i\\) means: add up over all points. \\(w_j^{\\top}(x-\\mu)\\) means: multiply number by number, then add up. Each cell of \\(S\\) multiplies the differences of two measurements, adds this up over all points and divides by \\(n-1\\).',
        choose: 'how many components to keep; a map uses two', good: 'a first look at any data; fast; the axes have a meaning; new points can be added', bad: 'curved shapes; measurements in different units (next lesson)',
        set: preset('roll', 'pca', { mx: 'detective' }),
        watch: () => `The same ringed point, #${data('roll').i} in the lab. Click the boxes of the diagram from left to right to see the four steps with its numbers. The bars below add up to its place.`,
        ask: ['Why does PCA not unroll the roll?', () => `PCA can only turn the cloud and flatten it. It cannot bend anything. Here it looks into the roll from its open end, so points from both edges of the sheet land on top of each other. Of the ${KN} nearest neighbors of the ringed point, ${diff('roll', 'pca', data('roll').i).kept.length} are still near on the map.`] },

      { id: 'scale', scn: ['scale'], short: 'Scale first', title: 'Units matter: scale first', color: 'gold',
        def: '<b>Standardizing</b> gives every measurement mean 0 and variance 1. Without it, the measurement with the largest numbers decides the map.',
        idea: 'Is a plant 0.6 m, 60 cm or 600 mm tall? It is the same plant. But PCA only sees the numbers, and 600 varies much more than 0.6. New data: <b>200 made-up plants of three kinds</b>, with five measurements in mixed units.',
        sym: '\\(x_j\\) is measurement \\(j\\) of one plant. \\(\\mu_j\\) is the mean of this measurement over all plants, and \\(s_j\\) its <b>standard deviation</b>, the square root of the variance. \\(z_j\\) is the standardized value: how many standard deviations the plant lies above or below the mean.',
        facts: () => [['Standardize', 'when the measurements have different units, or very different spreads', 'g'],
          ['Leave as they are', 'when all numbers have the same unit and their size matters, such as the pixels of an image'],
          ['In numbers', `Neighbors of the same kind on the map: ${N(pct(facts('scale', 'raw').same))} as measured, ${N(pct(facts('scale', 'std').same))} standardized. By pure chance it would be about one third.`, 'g'],
          ['Watch out', 'It also makes a measurement that is only noise as large as the others. It cannot tell useful from useless.', 'b']],
        set: open('scale', 'raw'),
        watch: 'The scenario “Scale first” is open. Click the first bar of the variance chart: PC1 is almost only the height. Then choose the version “Standardized”.',
        ask: ['Does this concern only PCA?', () => 'No. MDS, Isomap and t-SNE all start from distances, and a distance adds up the squared differences of all measurements. The one with the large numbers fills the sum. Clustering and nearest neighbors have the same problem.'] },

      { id: 'rebuild', scn: ['dims'], short: 'Compress and rebuild', title: 'Compress and rebuild with PCA', color: 'green',
        def: '<b>Reconstruction</b> rebuilds an item from only a few PCA scores. If the result looks right, those few numbers were enough. That is <b>compression</b>.',
        idea: `Back to the images of the first lesson, but now we follow a ${REB}. Every image is the average image plus some patterns, each in its own amount. The first patterns matter most. Keep them, and drop the rest.`,
        sym: () => `\\(w_j\\) and \\(z_j\\) are the components and scores of lesson ${no('pca')}, \\(k\\) is how many you keep, and \\(\\hat x\\) is the rebuilt image. \\(\\lVert\\cdot\\rVert^2\\) means: square all numbers and add them up. Software often finds the same components with the <b>singular value decomposition (SVD)</b> of the centered table: its right singular vectors are the \\(w_j\\), and its singular values \\(s_j\\) give the variances, \\(\\lambda_j=s_j^2/(n-1)\\).`,
        choose: '<b>k</b>, the number of components kept (the map still shows the first two)', good: 'storing less; removing noise; giving a model fewer inputs', bad: 'fine details that few items share: they sit in the components you drop',
        set: preset('digits', 'pca', { rk: 10 }),
        watch: `Look at the strip under the maps: images on top, rebuilt ones below. The image of the lesson, a ${REB}, is the second. Move “Components kept, k” down to 2, then up to 30.`,
        ask: ['How much space does k = 10 save here?', () => `The table has ${n} × 64 = ${(n * 64).toLocaleString('en-US')} numbers. Now you store ${n} × 10 scores, 10 components of 64 numbers and the average: ${(n * 10).toLocaleString('en-US')} + 640 + 64 = ${(n * 10 + 704).toLocaleString('en-US')}. The more images you have, the more you save.`] },

      { id: 'mds', short: 'MDS', title: 'Classical multidimensional scaling (MDS)', color: 'teal',
        def: '<b>Classical multidimensional scaling (MDS)</b> draws a map from a table of distances. It never needs the measurements themselves.',
        idea: () => `Suppose you only know how far every two cities are apart. That is enough to draw them on a map. MDS does this for any items. We go back to the roll and the ringed point of lesson ${no('pca')}.`,
        sym: '\\(\\delta_{ij}\\) is the distance between points \\(i\\) and \\(j\\). \\(r_i\\) is the mean of row \\(i\\) of the squared distances, \\(g\\) the mean of all of them. \\(B\\) is the centered table. \\(v_c\\) is an <b>eigenvector</b> of \\(B\\), a pattern with one number \\(v_{ic}\\) per point, and \\(\\lambda_c\\) its strength. \\(y_i\\) is the place on the map.',
        choose: 'the <b>distance</b>: Euclidean or Manhattan', good: 'data that comes as distances or ratings of how alike things are', bad: 'curved shapes (the straight line cuts through the air); very large tables',
        set: preset('roll', 'mds', { mx: 'detective' }),
        watch: 'Click “Center B” in the diagram: it shows the same calculation for the ringed point. The Classic tab has the Shepard diagram under the maps.',
        ask: ['If it draws the PCA map, why use it?', () => { const m = mds('roll', true); return `Because it works when you have no measurements, and with other distances too. With Manhattan distances the map changes. Some eigenvalues then drop below zero (the lowest is ${f(Math.min(...m.ritz), 0)} here, the highest ${f(m.ritz[0], 0)}), which means that no points in ordinary space have exactly these distances. Isomap, the next lesson, also feeds MDS another distance.`; }] },

      { id: 'iso', short: 'Isomap', title: 'Isomap', color: 'purple',
        def: '<b>Isomap</b> (isometric mapping) measures distance <b>along the data</b>, from neighbor to neighbor, and gives these distances to MDS.',
        idea: () => `An ant on the rolled sheet cannot jump to the next layer. It has to walk along the paper. Isomap measures that walk, so it can unroll the sheet. Same roll, ringed point and point b as in lesson ${no('mds')}.`,
        sym: () => `The net of links is the <b>neighbor graph</b>, and each link has a length. \\(d_G(i,j)\\) is the <b>geodesic distance</b>: the shortest walk in the net, found with <b>Dijkstra’s algorithm</b>. \\(r_i\\), \\(r_j\\) and \\(g\\) are the means of lesson ${no('mds')}. The lab marks short circuits in red. It can do so only because these sheets are made up and the true flat sheet is known.`,
        choose: '<b>k</b>, the neighbors in the graph (not the 10 neighbors of the scores, and not the k of compress and rebuild)', good: 'one smooth, curved sheet with enough points on it', bad: 'separate groups; noise and gaps; a single wrong link',
        set: preset('roll', 'iso', { mx: 'detective' }),
        watch: () => `The purple path is the walk to b, “longest detour” in the lab. Shift-click b on the map to hold it, or the lab picks a new one. Then set “Neighbors in the graph, k” to ${SETS.roll.ik + 1}: a red link appears, and the map folds.`,
        ask: ['How do you see on real data that the map is good?', () => `Compare distances on the map with the walks. The lab gives the <b>residual variance</b>: 0 means that they grow together in a perfect line. It does not notice when a wrong link has already shortened the walks a little, so look at the map too. Here it is ${f(iso('roll').resVar, 3)} for k = ${SETS.roll.ik} and ${f(iso('roll', SETS.roll.ik + 1).resVar, 3)} with the short circuit.`] },

      { id: 'graph', scn: ['graph'], short: 'Neighbors in the graph', title: 'How many neighbors in the graph?', color: 'teal',
        def: 'Isomap has one setting that decides everything: <b>k</b>, the number of neighbors each point is linked to.',
        idea: 'Think of the links as roads on the sheet. With too few roads you make long detours, or cannot get there at all. With too many, one road is a bridge to the next layer, and everybody takes it. A new sample of the roll, with 300 points.',
        sym: 'k counts links per point. <b>Neighbors kept</b> is the score of the first lesson: the share of the 10 nearest points that stay near on the map.',
        facts: () => [['Raise k', `until the net is in one piece. Here ${N('k = 3')} leaves ${N(SC('graph', 'few').fit.pieces)} pieces.`],
          ['Then stop', 'before the first bridge. On real data you see it as a sudden change of the map from one k to the next.', 'g'],
          ['More points help', 'Neighbors are then closer together, so links stay on the sheet for a larger k.', 'g'],
          ['Watch out', 'A sheet whose layers nearly touch, or a noisy one, has no good k.', 'b']],
        set: open('graph', 'many'),
        watch: 'The scenario “Neighbors in the graph” is open with k = 25. Turn the 3-D view: the red links cross the gap between two layers. Then click the other two versions.',
        ask: ['Why does one bad link spoil the whole map, and not just two points?', () => 'Every shortest walk between the two layers now goes over this link. So the distances of very many pairs become too short at once, and MDS has to pull the two parts of the sheet together.'] },

      { id: 'tsne', short: 't-SNE', title: 't-SNE', color: 'orange',
        def: '<b>t-SNE</b> (t-distributed stochastic neighbor embedding) moves the points on the map, step by step, so that <b>near neighbors in the data</b> also come close on the map, as well as possible. Large distances are not kept.',
        idea: `First ask the data: who is whose neighbor? Then let neighbors pull each other together on the map, while all points push each other away. New data here: ${n} points with 10 measurements each, drawn from five groups.`,
        sym: '\\(d_{ij}\\) is a distance in the data, \\(m_{ij}\\) one on the map, and \\(e\\approx 2.718\\). \\(p_{j|i}\\) and \\(q_{j|i}\\) say how likely point \\(i\\) picks \\(j\\) as its neighbor, in the data and on the map. It cannot pick itself. The width \\(\\sigma_i\\) is set for each point so that it has about as many neighbors as the <b>perplexity</b> says. Steps 4 and 5 use one number per pair: \\(p_{ij}=(p_{j|i}+p_{i|j})/(2n)\\) and \\(q_{ij}=w_{ij}/\\sum_{a\\ne b}w_{ab}\\), with \\(w_{ij}=1/(1+m_{ij}^2)\\). In rounds 1 to 100, \\(\\alpha=12\\) makes the pull stronger, so that groups form first (<b>early exaggeration</b>). Later \\(\\alpha=1\\). \\(F_i\\) is the force; the lab’s <b>gradient</b> is the same with the opposite sign. \\(C\\) is the mismatch, the <b>Kullback–Leibler (KL) divergence</b>, and ln the natural logarithm.',
        choose: '<b>perplexity</b>, about how many neighbors count (12 here)', good: 'showing groups in data with many measurements', bad: 'sizes and gaps, which mean little; another start can give another picture (Reset repeats the same start); new points cannot be added',
        set: preset('clusters10', 'tsne'), run: 'Slow', watch: 'Five groups form out of a random cloud. The curve under the maps is the mismatch: it falls once early exaggeration (the shaded part) ends.',
        ask: ['One group in the data is much wider than the others. Can you find it on the map?', () => { const a = widths('clusters10', data('clusters10').X), b = widths('clusters10', mapOf('clusters10', 'tsne')); return `No. In the data the widest group is ${f(Math.max(...a) / Math.min(...a), 1)} times as wide as the narrowest. On the t-SNE map this ratio is only ${f(Math.max(...b) / Math.min(...b), 1)}: all groups look about equally wide. Each point gets its own bell width, so wide and narrow groups are treated alike. The gaps between groups are not to scale either.`; }] },

      { id: 'tune', scn: ['perp', 'start'], short: 'Perplexity and start', title: 'Perplexity, and starting again', color: 'rose',
        def: 'The <b>perplexity</b> says about how many neighbors each point counts. The <b>start</b> is where the points stand before the first round. Both change the map.',
        idea: 'Never trust a single t-SNE map. Draw it with several perplexities and from several starts. <b>What stays is probably in the data. What changes comes from the method.</b> New sample: 150 points, five groups of 30.',
        sym: '\\(p_{j|i}\\) is the probability from the t-SNE lesson that point \\(i\\) picks \\(j\\). \\(H_i\\) is the <b>entropy</b>: how open the choice is, in bits. If a point picks among 30 others with equal chance, the perplexity is exactly 30. \\(\\log_2\\) is the logarithm to base 2.',
        facts: () => [['Perplexity', 'Try a few values from 5 to 50, and stay below the size of the groups you expect.', 'g'],
          ['Start', `Two random starts keep ${kept('start', 'one')} and ${kept('start', 'two')} of the neighbors. The maps are equally good, and still look different.`],
          ['Start from PCA', 'gives the same map every time, and often a sensible order of the groups. scikit-learn does this by default.', 'g'],
          ['Watch out', 'Choosing the prettiest map of ten is not a result. Show more than one.', 'b']],
        set: open('perp', 'low'), run: 'Normal',
        watch: 'The scenario “Perplexity” is open and runs with perplexity 2. At the end the small maps show all three versions. Then open the scenario “Another start”, press Play and look for a group with the same neighbor on every map.',
        ask: ['Can the mismatch C tell you the best perplexity?', () => `Not directly. A larger perplexity spreads the probabilities more evenly, which are easier to copy, so C gets smaller by itself: here it is ${N(f(SC('perp', 'low').ts.kl))}, ${N(f(SC('perp', 'mid').ts.kl))} and ${N(f(SC('perp', 'high').ts.kl))} for 2, 30 and 45. But the map that keeps the most neighbors is the one in the middle. Compare C only between runs with the same perplexity.`] },

      { id: 'unsaid', scn: ['cloud', 'sizes', 'gaps'], short: 'What it does not say', title: 'What a t‑SNE map does not say', color: 'slate',
        def: 'A t-SNE map answers one question: <b>who is near whom?</b> The size of a group, the gap between two groups and even a small clump can come from the method, not from the data.',
        idea: 'The best test is data where you know the truth. Three cases: a cloud with <b>no groups</b>, two groups of <b>very different width</b>, and three groups with <b>very different gaps</b>. Look at what the map makes of them.',
        sym: 'The <b>width</b> of a group is the root of the mean squared distance of its points to their center. A <b>gap</b> is the distance between two centers.',
        facts: () => [['You may say', 'These points belong together: they stay together at several perplexities.', 'g'],
          ['Do not say', '“This group is more varied”, “these two groups are more alike”, or “the axis means …”.', 'b'],
          ['Check with PCA', `Its widths and gaps are real, seen from one side. Here PCA draws the wide group ${N(f(facts('sizes', 'pca').wide[1] / facts('sizes', 'pca').wide[0], 1))} times as wide, and in the data it is ${N(f(inData('sizes', 'pca').wide[1] / inData('sizes', 'pca').wide[0], 1))} times.`],
          ['Check with the data', 'Go back to the measurements: do they really differ between the groups?', 'g']],
        set: open('sizes', 'tsne'), run: 'Normal',
        watch: 'The scenario “Size means little” is open. When the run ends, compare the large map with the small PCA map below it. Then open “Gaps mean little” and “No groups at all”, and press Play there.',
        ask: ['Why does t-SNE make both groups equally wide?', () => 'Each point gets its own bell, so wide that it covers the same number of neighbors. In the narrow group the bells are narrow, in the wide one they are wide. After that, every point has the same kind of neighborhood, and the map can only show that.'] },

      { id: 'bend', scn: ['roll', 'flat'], short: 'Flat or curved?', title: 'Is the data flat or curved?', color: 'purple',
        def: 'Data is <b>flat</b> if it lies near a plane inside its space, and <b>curved</b> if it lies on a bent sheet. PCA is enough for the first kind. The second needs a method that follows the sheet.',
        idea: 'Many measurements do not mean that the data is complicated. Ten measurements can hide a plain flat sheet, and three can hide a roll. <b>Start with PCA</b>, and ask whether another method keeps clearly more.',
        sym: '<b>Neighbors kept</b> is the score of the first lesson. The <b>share of variance</b> is how much of the spread the first two components hold.',
        facts: () => [['Sign of flat data', `Two components hold nearly all the variance: ${N(pc1(sum(SC('flat', 'pca').B.pca.ratio.slice(0, 2))))} on the tilted sheet, ${N(pc1(sum(SC('roll', 'pca').B.pca.ratio.slice(0, 2))))} on the roll.`],
          ['Sign of curved data', 'Isomap or t-SNE keeps many more neighbors than PCA.', 'g'],
          ['If both agree', 'take PCA. It is fast, its axes have a meaning, and new points can be added.', 'g'],
          ['Watch out', 'A curved method on flat data does not fail. It is only a little worse and harder to explain.', 'b']],
        set: open('roll', 'iso'),
        watch: 'The scenario “Rolled-up sheet” is open. Click the four versions and follow the colors. Then open “Flat after all”, where the simplest method wins.',
        ask: ['The roll has only 3 measurements, the tilted sheet 10. Which one is harder?', () => `The roll. PCA keeps ${kept('roll', 'pca')} of the neighbors there, and ${kept('flat', 'pca')} on the tilted sheet. What counts is the shape, not the number of measurements.`] },

      { id: 'choose', short: 'Judge and choose', title: 'Is the map good, and which method?', color: 'gold',
        def: '<b>Judging a map</b> means asking which neighbors on it are true. <b>Trustworthiness</b> is 1 when every near neighbor on the map is also near in the data, and falls with every false one.',
        idea: 'Every method on four datasets. The number is the trustworthiness, and the best of each row is marked. Click a picture to open it in the lab.',
        table: {
          metric: 'trustworthiness', show: T3, note: () => `One example, not a ranking: ${n} points each. Roll, clusters and digits are those of the lessons, the S‑curve is new. Isomap uses k = 6 on the roll and k = 8 elsewhere, t-SNE perplexity 12 on the clusters and 30 elsewhere. Other settings and samples give other scores. Clicking a picture loads the same random sample in the lab (seeds ${Object.values(SETS).map(s => s.seed).join(', ')}, from top to bottom). PCA and classical MDS draw the same map here, so they tie.`,
          rows: Object.keys(SETS).map(d => [d, SETS[d].name]), cols: METHODS.map(m => [m, m === 'mds' ? 'MDS' : NAME[m], COLOR[m]]),
          draw: (d, m) => (ctx, w, h, C) => flatMap(ctx, w, h, C, data(d), mapOf(d, m), { pad: 6, r: Math.max(1.4, w / 62) }), score: (d, m) => score(d, m).trust, hi: (s, d) => T3(s) === T3(Math.max(...METHODS.map(m => score(d, m).trust))),
          set: (d, m) => preset(d, m), watch: (d, m) => `${NAME[m]} on “${SETS[d].name}”. ${m === 'tsne' ? 'Wait until the 1,000 rounds are done. ' : ''}Click a point and see which neighbors it kept.`
        },
        tex: '\\begin{gathered}T=1-\\frac{2}{M}\\sum_{i}\\sum_{j\\in U_i}(r_{ij}-k)\\\\ M=nk\\,(2n-3k-1)\\end{gathered}',
        sym: `\\(U_i\\) are the new neighbors of point \\(i\\): among its \\(k=${KN}\\) nearest on the map, but not in the data. \\(r_{ij}\\) is the rank of \\(j\\) in the data: 1 for the nearest point, 2 for the next. \\(M\\) scales the score, so that the worst case is 0 (for \\(k\\lt n/2\\)).`,
        own: '<b>On your own data:</b> press “Your data…”. The lab needs measurements, one row per item: at least 40 rows (it uses up to 500) and two number columns. It cannot read a table of distances. It gives every column mean 0 and variance 1, so no unit decides alone. Look at PCA first. Then try t-SNE with two or three perplexities, and believe only what stays. Check a group you see with the original measurements before you report it.',
        tree: { q: 'What do you want from the map?', ways: [
          ['Distances, axes', 'What is the data like?', [['Anything, first look', 'PCA', 'blue'], ['Only a table of distances', 'MDS', 'teal'], ['One curved sheet', 'Isomap', 'purple']]],
          ['Who is near whom', 'What will you do with it?', [['Look for groups', 't-SNE', 'orange'], ['Compare sizes and gaps', 'PCA', 'blue'], ['Add new points later', 'PCA', 'blue']]]] },
        set: preset('roll', 'iso', { mx: 'showdown', mb: 'pca' }),
        watch: 'Isomap (A) against PCA (B) on the same roll. The lists show which neighbors of the ringed point each map keeps. Click a number under “disagree most”.',
        ask: ['t-SNE scores high in every row. Why not always use it?', () => `The score looks only at the ${KN} nearest neighbors. On the clusters, take all pairs of points and compare distances in the data and on the map: the correlation is ${f(corr('clusters10', 'pca'))} for PCA and ${f(corr('clusters10', 'tsne'))} for t-SNE (1 means that both rise together in a perfect line). The lab does not show this number. t-SNE has no axes to explain, and you cannot add new points. Use it to look, and check what you see with the data.`] }
    ],
    words: [['dimension', 'the number of measurements per item'], ['embedding, map', 'the places of all items in the plane'], ['neighbors kept', 'the average share of near neighbors that stay near on the map'], ['trustworthiness', 'a score that falls with every false neighbor on the map; 1 is best'], ['variance', 'how spread out numbers are: the squared distances from the mean, added up and divided by n − 1'], ['covariance', 'how much two measurements move together'], ['Variance, 2 PCs', 'the share of all variance that the first two principal components keep'], ['eigenvector, eigenvalue', 'a direction that a table of numbers (a matrix) only stretches, and by how much'], ['loading', 'how much one measurement counts in a principal component'], ['score z', 'the place of a point along a principal component'], ['scree chart', 'bars with the variance of each component'], ['reconstruction error', 'the squared distance between an item and its rebuilt version'], ['Euclidean distance', 'the length of the straight line'], ['Manhattan distance', 'the sizes of all differences, added up without minus signs; also called city-block'], ['double centering, B', 'taking row, column and total means out of the squared distances'], ['trace (tr)', 'the sum of the numbers on the diagonal of a matrix'], ['positive semidefinite', 'a matrix with no eigenvalue below zero'], ['Lanczos estimate', 'an eigenvalue found with a fast method that gets the largest ones first'], ['Shepard diagram', 'all distances on the map plotted against the true ones; on the diagonal they agree'], ['geodesic', 'the shortest walk along the neighbor graph'], ['hop', 'one link of such a walk'], ['pieces', 'parts of the neighbor graph with no link between them; the lab joins them at their closest points'], ['short circuit', 'a link that jumps between two layers'], ['residual variance', '1 minus the squared correlation of map distances and walks; 0 means a perfect line, whatever the scale'], ['perplexity', 'about how many neighbors each point counts in t-SNE'], ['Gaussian width σ', 'how wide the bell of a point is; small where points are dense'], ['Student-t', 'the curve 1/(1 + distance²) used on the map; it falls slowly, so groups can sit far apart'], ['KL divergence', 'how badly the neighbors on the map match those in the data; 0 is perfect'], ['Z', 'the sum that makes all q add up to 1'], ['learning rate η', 'how far the points move in one round'], ['momentum', 'keeping part of the last move, so the points roll on'], ['gain', 'a factor that grows while a point keeps moving in one direction'], ['early exaggeration α', 'a stronger pull in the first 100 rounds'], ['iteration', 'one round of t-SNE: compare, then move'], ['start from random or PCA', 'the first places on the t-SNE map: a random cloud, or a tiny copy of the PCA map'], ['relative spread', 'how wide a selected group is compared with all points'], ['Swiss roll, S-curve', 'made-up flat sheets, bent in space'], ['standardized', 'shifted and scaled to mean 0 and variance 1'], ['standard deviation', 'the square root of the variance: the usual distance from the mean, in the unit of the numbers'], ['far gap', 'how many times as large the gap to the far group looks, compared with the gap between the two near ones'], ['same kind, same group', 'the share of near neighbors on the map that belong to the same group as the point'], ['No steps to run', 'PCA, MDS and Isomap are solved at once; only t-SNE moves step by step'], ['New random start', 'starts t-SNE again from another random cloud, with the same data and settings'], ['effective neighbors', 'how many neighbors the bell of a point really covers; t-SNE sets this to the perplexity'], ['neighbors compared, k', 'how many nearest points the lab checks for “neighbors kept” and the colored lines; trustworthiness stays at 10'], ['J', 'the matrix that takes the means out of the rows and columns of a table'], ['New sample', 'draws new random points of the same kind'], ['Noise', 'how far the points are pushed off the perfect shape at random'], ['First three principal components', 'the left picture when the data has more than three measurements: a 3-D view along PC1, PC2 and PC3'], ['Slow, Normal, Fast', 'how many rounds of t-SNE run per moment; the result is the same'], ['Rotate, Select', 'what dragging in the 3-D view does; Shift-drag always selects'], ['Lasso, Rectangle', 'two ways to select many points: draw around them, or pull a box over them'], ['Projection lines', 'thin lines from each point to its place on the plane of PC1 and PC2'], ['k-NN graph', 'k-nearest-neighbor graph: another name for the neighbor graph'], ['Block diagram', 'the boxes in Detective and Storyteller: one box per step of the method; click one for its numbers'], ['inner end, outer end', 'the two ends of the rolled sheet'], ['rival', 'the second method, B, in Showdown'], ['phase', 'which part of the t-SNE run you are in: early exaggeration or normal'], ['Iris, Wine, Breast cancer', 'three real tables that come with the lab: flowers, wines and tumors, each with measurements and a group']]
  };
  T.lessons.forEach(l => { l.steps = STEPS[l.id]; l.pick = PICK[l.id]; if (l.table) l.work = SCORE; });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = Object.keys(SETS).flatMap(d => [() => pca(d), () => { mds(d); iso(d); }].concat([200, 400, 600, 800, 1000].map(k => () => tsne(d, k)), () => METHODS.forEach(m => score(d, m))))
    .concat(['roll/pca', 'roll/iso', 'flat/pca', 'flat/iso', 'graph/few', 'graph/many', 'scale/raw', 'scale/std', 'sizes/pca', 'gaps/pca'].map(q => () => SC(...q.split('/'))), KS.map(k => () => keptAt(k)))
    // t-SNE runs in pieces of 40 milliseconds: a piece that is not needed any more returns at once
    .concat(['perp/low', 'perp/mid', 'perp/high', 'start/one', 'start/two', 'cloud/low', 'sizes/tsne', 'gaps/low'].flatMap(q => { const [k, v] = q.split('/'); return Array.from({ length: 14 }, () => () => A.version(k, vi(k, v)).next(40)); }))
    .concat(() => { iso('roll', SETS.roll.ik + 1); scoreBad(); mds('roll', true); }, () => { corr('clusters10', 'pca'); corr('clusters10', 'tsne'); }, Object.keys(STEPS).map(k => () => STEPS[k]()), () => { SCORE(); PICK.iso(); });
  T._check = { data, pca, mds, iso, tsne, mapOf, score, roll, STEPS, SCORE, PICK, preset, widths, corr, SETS };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).dimred = T;
})();
