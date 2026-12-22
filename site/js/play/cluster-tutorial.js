/* The tutorial of the Clustering lab: the content only (tutorial.js lays it out). It teaches the ideas from zero, so the
   lab can be used without the notes. Every picture and every score is computed here with cluster-algo.js, on the same
   points, seeds and settings the "Show it in the lab" buttons open, so the picture and the lab always agree. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.cluster, F = PG.fmt;
  const ORDER = ['kmeans', 'gmm', 'dbscan', 'agglo', 'meanshift', 'spectral'];   // the order of cluster.js (it seeds the runs)
  const NAME = { kmeans: 'k-means', gmm: 'Gaussian mixture', dbscan: 'DBSCAN', agglo: 'Agglomerative', meanshift: 'Mean shift', spectral: 'Spectral' };
  const COLOR = { kmeans: 'blue', gmm: 'purple', dbscan: 'teal', agglo: 'orange', meanshift: 'rose', spectral: 'green' };
  const BOX = { x0: -1, x1: 1, y0: -1, y1: 1 }, SEED = 4, REG = 1e-3;
  // one sensible setting per dataset, chosen by hand; the same numbers go into the lab's link
  const SETS = {
    blobs: { name: 'Round groups', k: 3, eps: 0.18, mp: 5, link: 'ward', bw: 0.2, g: 40 },
    aniso: { name: 'Stretched groups', k: 3, eps: 0.16, mp: 5, link: 'ward', bw: 0.15, g: 40 },
    moons: { name: 'Two moons', k: 2, eps: 0.12, mp: 5, link: 'single', bw: 0.2, g: 40 },
    circles: { name: 'Two rings', k: 2, eps: 0.18, mp: 5, link: 'single', bw: 0.15, g: 40 }
  };
  const USES = { kmeans: ['k'], gmm: ['k'], dbscan: ['eps', 'mp'], agglo: ['link', 'k'], meanshift: ['bw'], spectral: ['g', 'k'] };
  // the lab settings (link parameters) of method m on dataset d
  function preset(d, m, more) {
    const s = SETS[d], o = { d, n: 240, noise: 0.2, seed: SEED, m, view: 'one', k: s.k };
    USES[m].forEach(k => (o[k] = s[k]));
    return Object.assign(o, more || {});
  }

  /* ---------- the runs ---------- */
  const memo = {}, once = (key, f) => (key in memo ? memo[key] : (memo[key] = f()));
  // the Iris flowers of the lab's Real data menu (data/samples/iris.csv: petal length and width in millimeters, 50 setosa,
  // 50 versicolor, 50 virginica), placed in the plane by the lab's own code; axes turn plane units back into centimeters
  const PETALS = '14,2 14,2 13,2 15,2 14,2 17,4 14,3 15,2 14,2 15,1 15,2 16,2 14,1 11,1 12,2 15,4 13,4 14,3 17,3 15,3 17,2 15,4 10,2 17,5 19,2 16,2 16,4 15,2 14,2 16,2 16,2 15,4 15,1 14,2 15,2 12,2 13,2 14,1 13,2 15,2 13,3 13,3 13,2 16,6 19,4 14,3 16,2 14,2 15,2 14,2 47,14 45,15 49,15 40,13 46,15 45,13 47,16 33,10 46,13 39,14 35,10 42,15 40,10 47,14 36,13 44,14 45,15 41,10 45,15 39,11 48,18 40,13 49,15 47,12 43,13 44,14 48,14 50,17 45,15 35,10 38,11 37,10 39,12 51,16 45,15 45,16 47,15 44,13 41,13 40,13 44,12 46,14 40,12 33,10 42,13 42,12 42,13 43,13 30,11 41,13 60,25 51,19 59,21 56,18 58,22 66,21 45,17 63,18 58,18 61,25 51,20 53,19 55,21 50,20 51,24 53,23 55,18 67,22 69,23 50,15 57,23 49,20 67,20 49,18 57,21 60,18 48,18 49,18 56,21 58,16 61,19 64,20 56,22 51,15 56,14 61,23 56,24 55,18 48,18 54,21 56,24 51,23 51,19 59,23 57,25 52,23 50,19 52,20 54,23 51,18';
  const KINDS = ['setosa', 'versicolor', 'virginica'];
  const iris = () => { const cm = PETALS.split(' ').map(s => s.split(',').map(v => v / 10)); const b = PGA.data.build({ header: ['petal length (cm)', 'petal width (cm)', 'species'], rows: cm.map((r, i) => [String(r[0]), String(r[1]), KINDS[Math.floor(i / 50)]]) }, { kind: 'points', label: 2, x: 0, y: 1, maxClasses: 8, maxRows: 400, seed: 1 }); return { X: b.X, y: b.y, cm }; };
  const data = d => once('d' + d, () => d === 'iris' ? iris() : A.makeData(d, { n: 240, noise: 0.2, seed: SEED }));
  const rngOf = m => M.rng(SEED * 7919 + ORDER.indexOf(m) * 13 + 1);   // as rngFor in cluster.js
  function lloyd(P, C0) {   // the half-steps of k-means, kept: [labels, centers] after every round
    const hist = []; let C = C0, l = null;
    for (let t = 0; t < 1000; t++) {
      const a = A.kmAssign(P, C);
      if (l && a.labels.every((v, i) => v === l[i])) break;
      l = a.labels; const next = A.kmUpdate(P, l, C).C; hist.push({ labels: l, from: C, to: next }); C = next;
    }
    return { labels: l, C, C0, hist };
  }
  function treeColors(L) {   // as cluster.js: going down the tree the larger part keeps its color
    const n = L.n, col = new Int32Array(2 * n - 1), size = id => (id < n ? 1 : L.Z[id - n][3]); let next = 1;
    for (let s = n - 2; s >= 0; s--) { const z = L.Z[s], big = size(z[0]) >= size(z[1]) ? z[0] : z[1], small = big === z[0] ? z[1] : z[0]; col[big] = col[n + s]; col[small] = next++; }
    return col;
  }
  const RUN = {
    kmeans: (X, s) => lloyd(X, A.seed(X, s.k, 'plusplus', rngOf('kmeans')).C),
    gmm(X, s) {
      const G0 = A.gmmInit(X, A.seed(X, s.k, 'plusplus', rngOf('gmm')).C), hist = []; let G = G0, prev = null;
      for (let t = 0; t < 600; t++) { const e = A.gmmE(X, G); hist.push({ G, R: e.R }); if (prev != null && Math.abs(e.ll - prev) < 1e-5 * X.length) break; prev = e.ll; G = A.gmmM(X, e.R, REG); }
      const last = hist[hist.length - 1]; return { labels: last.R.map(g => M.argmax(g)), G: last.G, hist };
    },
    dbscan: (X, s) => A.dbscan(X, s.eps, s.mp),
    agglo(X, s) {
      const L = A.linkage(X, s.link), lay = A.dendroLayout(L), col = treeColors(L), at = k => A.cutTree(L, k, lay.order).top.map(id => col[id]);
      return { L, lay, col, at, labels: at(s.k), k: s.k };
    },
    meanshift: (X, s) => A.meanShift(X, s.bw),
    spectral(X, s) { const E = A.spectralEmbed(X, s.g, s.k), r = lloyd(E.Y, A.seed(E.Y, s.k, 'plusplus', rngOf('spectral')).C); return { E, labels: r.labels, C: r.C }; }
  };
  const run = (d, m, alt) => once([d, m, JSON.stringify(alt || 0)].join(), () => RUN[m](data(d).X, Object.assign({}, SETS[d], alt)));
  const ariOf = (d, m, alt) => A.ari(data(d).y, run(d, m, alt).labels);
  const silOf = (d, m) => A.silhouette(data(d).X, run(d, m).labels).mean;

  /* ---------- drawing ---------- */
  const cc = (c, C) => (c == null || c < 0 ? C.ink2 : C.P[c % 8]);
  const view = (w, h) => PG.view(BOX, w, h, { equal: true, pad: 3 });
  function dots(ctx, v, X, labels, C, o) {
    o = o || {}; const r = o.r || Math.max(1.3, v.w / 85);
    X.forEach((x, i) => {
      const px = v.X(x[0]), py = v.Y(x[1]), l = labels ? labels[i] : -2;
      if (l === -1) { ctx.beginPath(); ctx.moveTo(px - r, py - r); ctx.lineTo(px + r, py + r); ctx.moveTo(px + r, py - r); ctx.lineTo(px - r, py + r); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.3; ctx.stroke(); return; }
      ctx.beginPath(); ctx.arc(px, py, r, 0, 7); ctx.globalAlpha = o.alpha || 1; ctx.fillStyle = l === -2 ? C.ink2 : cc(l, C); ctx.fill(); ctx.globalAlpha = 1;
    });
  }
  function center(ctx, x, y, col, C, s) {
    ctx.beginPath(); ctx.arc(x, y, s, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x - s * 0.55, y); ctx.lineTo(x + s * 0.55, y); ctx.moveTo(x, y - s * 0.55); ctx.lineTo(x, y + s * 0.55); ctx.strokeStyle = C.surface; ctx.stroke();
  }
  const cs = v => Math.max(4.5, v.w / 30);
  const cells = (ctx, v, K, C) => { const cols = K.map((_, c) => PG.rgb(cc(c, C))); PG.field(ctx, v, (x, y) => { let b = 0, bd = Infinity; K.forEach((m, c) => { const d = (x - m[0]) ** 2 + (y - m[1]) ** 2; if (d < bd) { bd = d; b = c; } }); const q = cols[b]; return [q[0], q[1], q[2], 42]; }); };
  // a picture = (ctx, w, h, C) => draw; plain result of method m on dataset d
  const result = (d, m, alt) => (ctx, w, h, C) => { const v = view(w, h); dots(ctx, v, data(d).X, run(d, m, alt).labels, C); };
  const raw = d => (ctx, w, h, C) => dots(ctx, view(w, h), data(d).X, null, C);

  /* ---------- text and marks ---------- */
  const f2 = v => F(Math.abs(v) < 0.005 ? 0 : v, 2).replace('-', '\u2212'), f3 = v => F(v, 3), rd = (v, n) => Math.round(v * 10 ** n) / 10 ** n, same = (a, b, n) => Math.abs(rd(a, n) - rd(b, n)) < 1e-9;
  const dist = (a, b) => Math.sqrt(M.dist2(a, b)), at = p => `<span class="n">(${f2(p[0])}, ${f2(p[1])})</span>`, N = s => `<span class="n">${s}</span>`, W = s => `<span class="n w">${s}</span>`;
  const HUE = ['blue', 'orange', 'teal', 'purple', 'gold', 'rose', 'green', 'slate'], dot = c => `<i class="dt" style="--d:var(--p-${HUE[c % 8]})"></i>${HUE[c % 8]}`;
  const inside = x => Math.max(Math.abs(x[0]), Math.abs(x[1])) < 0.8;
  const par = v => (v < 0 ? `(${f2(v)})` : f2(v));
  const ring = (ctx, v, x, C, r) => { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), r || 7, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.stroke(); };
  const seg = (ctx, v, a, b, col, lw, dash) => { ctx.beginPath(); ctx.setLineDash(dash || []); ctx.moveTo(v.X(a[0]), v.Y(a[1])); ctx.lineTo(v.X(b[0]), v.Y(b[1])); ctx.strokeStyle = col; ctx.lineWidth = lw || 2; ctx.stroke(); ctx.setLineDash([]); };
  const tag = (ctx, v, s, x, C, dx, dy) => PG.text(ctx, s, v.X(x[0]) + (dx == null ? 11 : dx), v.Y(x[1]) + (dy == null ? -10 : dy), { C, bold: true, size: 13, halo: true });
  const pickBest = (n, ok, cost) => { let b = -1, bc = Infinity; for (let i = 0; i < n; i++) if (ok(i)) { const c = cost(i); if (c < bc) { bc = c; b = i; } } return b; };
  const irisK = k => run('iris', 'kmeans', { k }), irisSil = k => once('irissil' + k, () => A.elbow(data('iris').X, 4, SEED, 3))[k - 1].sil;
  // every cluster of the flowers: size, mean petal in cm, most common species (kind) and how many have it (top)
  const groupsOf = r => r.C.map((_, c) => { const id = r.labels.map((l, i) => i).filter(i => r.labels[i] === c), D = data('iris'), mean = j => id.reduce((s, i) => s + D.cm[i][j], 0) / id.length, cnt = KINDS.map((_, k) => id.filter(i => D.y[i] === k).length), kind = M.argmax(cnt); return { c, n: id.length, len: mean(0), wid: mean(1), kind, top: cnt[kind] }; });
  const names = (ctx, w, h, C) => { PG.text(ctx, 'petal length →', w - 6, h - 10, { C, size: 11, align: 'right', color: C.ink2 }); PG.text(ctx, '↑ petal width', 6, 12, { C, size: 11, color: C.ink2 }); };
  /* ---------- the methods, step by step ---------- */
  // One column per step: name (t), what happens (d), picture (draw, alt), formula (tex) and the same step in numbers (n).
  // loop = { from, to, ask, back, on }: the question after step `to`, the way back to step `from`, and the label of the way on.
  // Every number is computed on the runs above. Where a step shows its arithmetic, the point is one for which the
  // rounded numbers on the page give the rounded result on the page, so a reader can check it by hand.
  const clip = (ctx, w, h, f) => { ctx.save(); ctx.beginPath(); ctx.rect(0, 0, w, h); ctx.clip(); f(); ctx.restore(); };
  const colorAt = (r, id) => r.col[A.cutTree(r.L, r.k, r.lay.order).top[r.L.members[id][0]]];
  const STEPS = {
    kmeans() {
      const X = data('blobs').X, r = run('blobs', 'kmeans'), h = r.hist[0], K = h.from, D = X.map(x => K.map(m => M.dist2(x, m))), srt = d => d.slice().sort((a, b) => a - b);
      const by = (x, m) => rd(rd(x[0], 2) - rd(m[0], 2), 2) ** 2 + rd(rd(x[1], 2) - rd(m[1], 2), 2) ** 2;
      const i = pickBest(X.length, i => inside(X[i]) && srt(D[i])[1] / srt(D[i])[0] > 1.6 && K.every((m, c) => same(by(X[i], m), D[i][c], 2)), i => srt(D[i])[1] / srt(D[i])[0]), x = X[i], c = h.labels[i], m = K[c], cnt = h.labels.filter(l => l === c).length;
      const J0 = A.inertiaOf(X, h.labels, K), J1 = A.inertiaOf(X, h.labels, h.to), J2 = A.inertiaOf(X, r.labels, r.C), marks = (ctx, v, Q, C) => Q.forEach((q, k) => center(ctx, v.X(q[0]), v.Y(q[1]), cc(k, C), C, cs(v)));
      return { i, loop: { from: 2, to: 3, ask: 'Did any point change its cluster?', back: 'Yes: do steps 2 and 3 again', on: 'no' }, list: [
        { t: 'Start', d: 'Pick k starting centers.', alt: 'Gray points and three starting centers', tex: '\\mu_1,\\ \\mu_2,\\ \\dots,\\ \\mu_k',
          draw: (ctx, w, hh, C) => { const v = view(w, hh); dots(ctx, v, X, null, C, { alpha: 0.55 }); marks(ctx, v, K, C); ring(ctx, v, x, C); },
          n: [`Here k = 3. The ${dot(c)} center starts at ${at(m)}.`, `Follow the ringed point at ${at(x)}.`] },
        { t: 'Assign', d: 'Every point joins its nearest center.', alt: 'The ringed point and its distances to the three centers', tex: 'c_i=\\arg\\min_k\\,\\lVert x_i-\\mu_k\\rVert^2',
          draw: (ctx, w, hh, C) => { const v = view(w, hh); dots(ctx, v, X, h.labels, C, { alpha: 0.4 }); K.forEach((q, k) => seg(ctx, v, x, q, cc(k, C), k === c ? 3 : 1.6, k === c ? null : [5, 4])); marks(ctx, v, K, C); ring(ctx, v, x, C); },
          n: [`Squared distance to ${dot(c)}: ${W(`(${f2(x[0])} − ${par(m[0])})² + (${f2(x[1])} − ${par(m[1])})² = ${f2(D[i][c])}`)}`, `${K.map((_, k) => k).filter(k => k !== c).map(k => `${dot(k)} ${N(f2(D[i][k]))}`).join(', ')}. The smallest wins: ${dot(c)}.`] },
        { t: 'Move', d: 'Every center goes to the mean of its points.', alt: 'The centers move to the means of their points', tex: '\\mu_k=\\frac{1}{n_k}\\sum_{i:\\,c_i=k}x_i',
          draw: (ctx, w, hh, C) => { const v = view(w, hh); dots(ctx, v, X, h.labels, C, { alpha: 0.5 }); h.to.forEach((q, k) => { const f = K[k]; if (Math.hypot(v.X(q[0]) - v.X(f[0]), v.Y(q[1]) - v.Y(f[1])) > 9) PG.arrow(ctx, v.X(f[0]), v.Y(f[1]), v.X(q[0]), v.Y(q[1]), { color: C.ink, lw: 2 }); }); marks(ctx, v, h.to, C); ring(ctx, v, x, C); },
          n: [`${dot(c)} has ${cnt} points. Their mean is ${at(h.to[c])}, the new center.`, `The total J falls from ${N(f2(J0))} to ${N(f2(J1))}.`] },
        { t: 'Done', d: 'The k clusters, each with its region.', alt: 'The three final clusters and their regions', tex: 'J=\\sum_{i}\\lVert x_i-\\mu_{c_i}\\rVert^2',
          draw: (ctx, w, hh, C) => { const v = view(w, hh); cells(ctx, v, r.C, C); dots(ctx, v, X, r.labels, C); marks(ctx, v, r.C, C); ring(ctx, v, x, C); },
          n: [`After ${r.hist.length} rounds nothing changes, and J = ${N(f2(J2))}.`, `The ringed point ends in ${dot(r.labels[i])}.`] }] };
    },
    gmm() {
      const X = data('aniso').X, r = run('aniso', 'gmm'), H = r.hist, G = H[0].G, V = X.map(x => A.gmmWhy(x, G)), big = g => Math.max(...g);
      const ok = i => { const d = V[i].dens.map(q => rd(q, 2)), s = d.reduce((a, b) => a + b, 0); return inside(X[i]) && d.every(q => q >= 0.05) && V[i].gamma.every((g, c) => same(d[c] / s, g, 2)) && Math.abs(V[i].gamma.reduce((a, g) => a + rd(g, 2), 0) - 1) < 1e-9; };
      const i = pickBest(X.length, ok, i => Math.abs(big(V[i].gamma) - 0.6)), x = X[i], w = V[i], end = A.gmmWhy(x, r.G).gamma, c = M.argmax(w.gamma), s = w.dens.reduce((a, q) => a + rd(q, 2), 0), e = M.argmax(end), G1 = H[1].G, nk = G1.pi[c] * X.length;
      const soft = (ctx, v, R, C) => { const cols = R[0].map((_, c) => PG.rgb(cc(c, C))), rad = Math.max(1.3, v.w / 85); X.forEach((x, i) => { const q = [0, 1, 2].map(j => Math.round(R[i].reduce((s, g, c) => s + g * cols[c][j], 0))); ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), rad, 0, 7); ctx.fillStyle = `rgb(${q})`; ctx.fill(); }); };
      const clouds = (ctx, v, G, C) => G.mu.forEach((m, c) => [1, 2].forEach(k => { PG.ellipse(ctx, v, m, G.S[c], k); ctx.fillStyle = PG.rgba(cc(c, C), 0.1); ctx.fill(); ctx.strokeStyle = cc(c, C); ctx.lineWidth = k === 1 ? 2.2 : 1.2; ctx.stroke(); }));
      const scene = (g, R) => (ctx, wd, h, C) => clip(ctx, wd, h, () => { const v = view(wd, h); clouds(ctx, v, g, C); if (R) soft(ctx, v, R, C); else dots(ctx, v, X, null, C, { alpha: 0.55 }); ring(ctx, v, x, C); });
      return { i, loop: { from: 2, to: 3, ask: 'Did the fit (log-likelihood) still get clearly better?', back: 'Yes: do steps 2 and 3 again', on: 'no' }, list: [
        { t: 'Start', d: 'Place K round clouds of the same size.', alt: 'Three round clouds over gray points', tex: '\\pi_k,\\ \\mu_k,\\ \\Sigma_k', draw: scene(G),
          n: [`Here K = 3, and every cloud has the weight ${N('π = 1/3')}.`, `Follow the ringed point at ${at(x)}.`] },
        { t: 'E-step', d: 'Each cloud claims a share of every point. Mixed colors are shared points.', alt: 'Points colored by their shares', tex: '\\gamma_{ik}=\\frac{\\pi_k\\,\\mathcal N(x_i\\mid\\mu_k,\\Sigma_k)}{\\sum_j\\pi_j\\,\\mathcal N(x_i\\mid\\mu_j,\\Sigma_j)}', draw: scene(G, H[0].R),
          n: [`Heights at the point: ${w.dens.map((q, k) => `${dot(k)} ${N(f2(q))}`).join(', ')}. Sum: ${N(f2(s))}. The equal weights cancel.`, `Shares: ${w.gamma.map((g, k) => `${dot(k)} ${N(k === c ? `${f2(w.dens[c])} / ${f2(s)} = ${f2(g)}` : f2(g))}`).join(', ')}.`] },
        { t: 'M-step', d: 'Each cloud moves and stretches to fit its shares.', alt: 'The clouds after the first M-step', tex: '\\mu_k=\\frac{\\sum_i\\gamma_{ik}\\,x_i}{\\sum_i\\gamma_{ik}}', draw: scene(G1, H[0].R),
          n: [`The shares of ${dot(c)} add up to ${N(F(nk, 1))} points, so its weight becomes ${N(`${F(nk, 1)} / ${X.length} = ${f2(G1.pi[c])}`)}.`, `Its center moves from ${at(G.mu[c])} to ${at(G1.mu[c])}. Its shape is fitted with the same shares.`] },
        { t: 'Done', d: 'The largest share gives the color.', alt: 'Three long clouds that fit the three groups', tex: 'c_i=\\arg\\max_k\\,\\gamma_{ik}', draw: scene(r.G, H[H.length - 1].R),
          n: [`EM stops after ${H.length - 1} rounds. The shares are now ${end.map((g, k) => `${dot(k)} ${N(f2(g))}`).join(', ')}.`, big(end) > 0.95 ? `The clouds changed shape, and the point is almost fully ${HUE[e]}.` : `The point is still shared, mostly ${HUE[e]}.`] }] };
    },
    dbscan() {
      const X = data('aniso').X, r = run('aniso', 'dbscan'), s = SETS.aniso, near = i => Math.min(...X.map((y, j) => (r.core[j] && j !== i ? dist(X[i], y) : Infinity)));
      const b = pickBest(X.length, i => r.role[i] === 'border' && r.nb[i].length < s.mp, i => Math.hypot(...X[i])), o = pickBest(X.length, i => r.role[i] === 'noise' && dist(X[i], X[b]) > 0.4, i => Math.hypot(...X[i]));
      const a = pickBest(X.length, i => r.core[i] && Math.min(dist(X[i], X[b]), dist(X[i], X[o])) > 0.4, i => Math.abs(r.nb[i].length - 12)), three = [['A', a], ['B', b], ['C', o]], q = i => r.nb[i].length, pts = n => `${n} point${n === 1 ? '' : 's'}`, num = k => r.role.filter(v => v === k).length;
      const half = Math.round(r.trace.length * 0.3), part = X.map(() => -2), e = r.trace[half - 1], z = r.trace[0].i; r.trace.slice(0, half).forEach(t => (part[t.i] = t.c));
      const tags = (ctx, v, C) => three.forEach(([n, i]) => tag(ctx, v, n, X[i], C, 5, -9)), circle = (ctx, v, i, col, fill, dash) => { ctx.beginPath(); ctx.arc(v.X(X[i][0]), v.Y(X[i][1]), s.eps * v.sx, 0, 7); if (fill) { ctx.fillStyle = PG.rgba(col, 0.16); ctx.fill(); } ctx.strokeStyle = col; ctx.lineWidth = 1.8; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]); };
      const filled = (ctx, v, C) => X.forEach((x, i) => { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), Math.max(1.3, v.w / 85), 0, 7); if (r.core[i]) { ctx.fillStyle = C.ink2; ctx.fill(); } else { ctx.strokeStyle = C.orange; ctx.lineWidth = 1.8; ctx.stroke(); } });
      return { pts: [a, b, o], near, loop: { from: 2, to: 3, ask: 'Is a core point still without a cluster?', back: 'Yes: start the next cluster', on: 'no' }, list: [
        { t: 'Count', d: 'Draw a circle of radius ε around every point. With at least minPts points inside, it is a core point.', alt: 'The circles of three points A, B and C', tex: '\\bigl|\\{x_j:\\lVert x_i-x_j\\rVert\\le\\varepsilon\\}\\bigr|\\ge\\text{minPts}',
          draw: (ctx, w, h, C) => { const v = view(w, h); three.forEach(([, i]) => circle(ctx, v, i, C.teal, true)); filled(ctx, v, C); tags(ctx, v, C); },
          n: [`ε = ${f2(s.eps)}, minPts = ${s.mp}. The center counts too.`, `<b>A</b> has ${pts(q(a))}: core. <b>B</b> has ${q(b)} and <b>C</b> has ${q(o)}: not core (drawn as open dots).`] },
        { t: 'Start', d: 'Begin a new cluster at a core point that has none.', alt: 'The first cluster starts at one core point', tex: 'x_i\\ \\text{core, no cluster yet}',
          draw: (ctx, w, h, C) => { const v = view(w, h); dots(ctx, v, X, null, C, { alpha: 0.5 }); circle(ctx, v, z, cc(0, C), true); dots(ctx, v, [X[z]], [0], C, { r: 5 }); ring(ctx, v, X[z], C, 8); },
          n: [`${num('core')} of the ${X.length} points are core points.`, `The first cluster, ${dot(0)}, starts at the ringed one, ${at(X[z])}.`] },
        { t: 'Spread', d: 'A core point pulls in everyone in its circle. Only core points pass the cluster on.', alt: 'A cluster spreading from point to point', tex: 'x_i\\ \\text{core},\\ \\lVert x_i-x_j\\rVert\\le\\varepsilon\\ \\Rightarrow\\ x_j\\ \\text{joins}',
          draw: (ctx, w, h, C) => { const v = view(w, h); dots(ctx, v, X, part, C); circle(ctx, v, e.i, cc(e.c, C), false, [5, 3]); tags(ctx, v, C); },
          n: [`Here ${half} points have joined so far.`, `<b>B</b> is not core, but a core point is ${N(f2(near(b)))} away, inside ε. It will join as a <b>border</b> point and stop there.`] },
        { t: 'Done', d: 'Points that were never reached are noise (×).', alt: 'Three clusters, with noise points as crosses', tex: 'x_i\\ \\text{not reached}\\ \\Rightarrow\\ \\text{noise}',
          draw: (ctx, w, h, C) => { const v = view(w, h); dots(ctx, v, X, r.labels, C); tags(ctx, v, C); },
          n: [`<b>C</b>: the nearest core point is ${N(f2(near(o)))} away, outside ε, so C is <b>noise</b>.`, `In all: ${r.clusters} clusters, ${num('border')} border and ${num('noise')} noise points. You never said how many clusters.`] }] };
    },
    agglo() {
      const X = data('moons').X, r = run('moons', 'agglo'), n = X.length, L = r.L, lay = r.lay, Z = L.Z, mem = (s, c) => L.members[Z[s][c]], S = [mem(n - 2, 0), mem(n - 2, 1)], one = A.linkDist(X, S[0], S[1], 'single'), far = A.linkDist(X, S[0], S[1], 'complete').d, avg = A.linkDist(X, S[0], S[1], 'average').d;
      const d2 = (p, q) => [Math.abs(rd(rd(p[0], 2) - rd(q[0], 2), 2)), Math.abs(rd(rd(p[1], 2) - rd(q[1], 2), 2))], good = (s, pr) => same(Math.hypot(...d2(X[pr[0]], X[pr[1]])), Z[s][2], 2);
      // one join in the middle of the work, with a pair whose rounded coordinates give the rounded distance
      let s = -1, pr = null; for (let t = n - 25; t > n - 90 && s < 0; t--) { const q = A.linkDist(X, mem(t, 0), mem(t, 1), 'single').pair; if (good(t, q) && inside(X[q[0]]) && Math.min(...d2(X[q[0]], X[q[1]])) > 0.015) { s = t; pr = q; } }
      const p = X[pr[0]], q = X[pr[1]], dd = d2(p, q), h1 = Z[n - 2][2], h0 = Z[n - 3][2], left = n - s;
      const at_ = k => (ctx, w, h, C, more) => { const v = view(w, h), l = r.at(k), cnt = {}; l.forEach(c => (cnt[c] = (cnt[c] || 0) + 1)); dots(ctx, v, X, l.map(c => (cnt[c] === 1 ? -2 : c)), C); if (more) more(v); };
      const pair = (ctx, v, u, w, C) => { seg(ctx, v, u, w, C.ink, 2.6); [u, w].forEach(x => ring(ctx, v, x, C, 4.5)); };
      const tree = done => (ctx, w, h, C) => {   // the joins 0 … done in color, the later ones faint; the whole tree also gets the cut
        const m = n - r.k, top = Z[n - 2][2], cut = (Z[m - 1][2] + Z[m][2]) / 2, PX = x => 4 + x / (n - 1) * (w - 8), PY = y => h - 5 - y / (top * 1.08) * (h - 12);
        Z.forEach((z, t) => { ctx.lineWidth = t === done ? 3 : 1.1; ctx.strokeStyle = t === done ? C.maroon : t > done ? C.line : t < m ? cc(colorAt(r, n + t), C) : C.ink2; ctx.beginPath(); ctx.moveTo(PX(lay.x[z[0]]), PY(lay.y[z[0]])); ctx.lineTo(PX(lay.x[z[0]]), PY(z[2])); ctx.lineTo(PX(lay.x[z[1]]), PY(z[2])); ctx.lineTo(PX(lay.x[z[1]]), PY(lay.y[z[1]])); ctx.stroke(); });
        if (done > n) { ctx.setLineDash([6, 4]); ctx.lineWidth = 2; ctx.strokeStyle = C.maroon; ctx.beginPath(); ctx.moveTo(2, PY(cut)); ctx.lineTo(w - 2, PY(cut)); ctx.stroke(); ctx.setLineDash([]); }
      };
      return { s, h0, h1, ok: s >= 0 && good(n - 2, one.pair) && same(one.d, h1, 6), loop: { from: 2, to: 3, ask: 'Is more than one cluster left?', back: 'Yes: join again', on: 'no' }, list: [
        { t: 'Start', d: 'Every point is its own cluster.', alt: 'The gray points', tex: '\\{x_1\\},\\ \\{x_2\\},\\ \\dots,\\ \\{x_n\\}', draw: raw('moons'), n: [`${n} points, so ${n} clusters.`] },
        { t: 'Find', d: 'Look for the two closest clusters.', alt: 'Many small clusters and the closest pair', tex: 'd(A,B)=\\min_{a\\in A,\\,b\\in B}\\lVert a-b\\rVert',
          draw: (ctx, w, h, C) => at_(left)(ctx, w, h, C, v => pair(ctx, v, p, q, C)),
          n: [`After ${s} joins, ${left} clusters are left. The closest pair (ringed): ${at(p)} and ${at(q)}.`, `${W(`√(${f2(dd[0])}² + ${f2(dd[1])}²) = ${f2(Z[s][2])}`)}`] },
        { t: 'Join', d: 'Make them one cluster, and write the join in the tree.', alt: 'The tree so far, with this join marked', tex: 'A\\cup B\\ \\text{ at height }\\ d(A,B)', draw: tree(s),
          n: [`${left} clusters become ${left - 1}.`, `This join (thick line) sits at height ${N(f2(Z[s][2]))}. The faint joins come later.`] },
        { t: 'Cut', d: 'Cut the finished tree where the gap is tall.', alt: 'The full tree with the cut line', tex: `${F(h0, 2)}<\\text{cut}<${F(h1, 2)}`, draw: tree(n + 1),
          n: [`The last join is at ${N(f2(h1))}, the one before at ${N(f2(h0))}. That jump says the last two clusters are really apart.`] },
        { t: 'Done', d: `The cut crosses ${r.k} branches: ${r.k} clusters.`, alt: 'Two moons in two colors and the closest pair between them', tex: 'd(A,B)>\\text{cut}',
          draw: (ctx, w, h, C) => at_(r.k)(ctx, w, h, C, v => pair(ctx, v, X[one.pair[0]], X[one.pair[1]], C)),
          n: [`${S[0].length} and ${S[1].length} points, ${N(f2(h1))} apart at the closest pair, more than the cut: they stay apart.`, `By other linkages: ${N(f2(avg))} (average) or ${N(f2(far))} (complete).`] }] };
    },
    meanshift() {
      const X = data('blobs').X, h = SETS.blobs.bw, r = run('blobs', 'meanshift'), w = d => Math.exp(-d * d / (2 * h * h)), others = i => [0.5, 1, 2].map(t => pickBest(X.length, j => j !== i && same(w(rd(dist(X[i], X[j]), 2)), w(dist(X[i], X[j])), 2), j => Math.abs(dist(X[i], X[j]) - t * h)));
      const i = pickBest(X.length, i => inside(X[i]) && others(i).every((j, t) => j >= 0 && Math.abs(dist(X[i], X[j]) - [0.5, 1, 2][t] * h) < 0.03), i => -M.dist2(X[i], r.modes[r.labels[i]].at)), z = X[i], J = others(i), y = A.msWhy(z, X, h, 3), pk = r.modes[r.labels[i]].at;
      const land = (ctx, v, C) => { const q = PG.rgb(C.rose), top = once('kde', () => Math.max(...X.map(x => A.kde(x, X, h)))); PG.field(ctx, v, (x, y) => [q[0], q[1], q[2], Math.min(170, 170 * A.kde([x, y], X, h) / top)], { res: 6 }); };
      const path = (ctx, v, j, T) => { ctx.beginPath(); ctx.moveTo(v.X(X[j][0]), v.Y(X[j][1])); for (let t = 1; t < T; t++) ctx.lineTo(v.X(r.P[t][2 * j]), v.Y(r.P[t][2 * j + 1])); ctx.stroke(); };
      return { i, loop: { from: 2, to: 3, ask: 'Did any walker still move?', back: 'Yes: do steps 2 and 3 again', on: 'no' }, list: [
        { t: 'Start', d: 'Put a walker on every point. Dense places are hills (darker).', alt: 'The points on a landscape of density', tex: 'z=x_i',
          draw: (ctx, wd, hh, C) => { const v = view(wd, hh); land(ctx, v, C); dots(ctx, v, X, null, C, { alpha: 0.7 }); ring(ctx, v, z, C); },
          n: [`Follow the ringed walker, which starts at ${at(z)}.`, `The window is ${N(`h = ${f2(h)}`)} wide.`] },
        { t: 'Weigh', d: 'Every walker looks at all points. Near ones count more.', alt: 'The ringed walker and three points a, b and c', tex: 'w_i=e^{-\\lVert z-x_i\\rVert^2/(2h^2)}',
          draw: (ctx, wd, hh, C) => { const v = view(wd, hh); dots(ctx, v, X, null, C, { alpha: 0.35 }); J.forEach((j, t) => { seg(ctx, v, z, X[j], C.rose, 1.4, [4, 3]); dots(ctx, v, [X[j]], [5], C, { r: 4 }); tag(ctx, v, 'abc'[t], X[j], C, t === 2 ? 2 : 6, t === 2 ? 14 : -8); }); ring(ctx, v, z, C, 6); },
          n: J.map((j, t) => `<b>${'abc'[t]}</b> is ${N(f2(dist(z, X[j])))} away: weight ${N(f2(w(dist(z, X[j]))))}.`) },
        { t: 'Move', d: 'Every walker steps to the weighted mean, which is uphill.', alt: 'The paths of all walkers going uphill', tex: 'z\\leftarrow\\frac{\\sum_i w_i\\,x_i}{\\sum_i w_i}',
          draw: (ctx, wd, hh, C) => { const v = view(wd, hh); land(ctx, v, C); ctx.lineWidth = 1; ctx.strokeStyle = PG.rgba(C.ink, 0.3); X.forEach((_, j) => path(ctx, v, j, Math.min(4, r.P.length))); ctx.lineWidth = 2; ctx.strokeStyle = C.ink; path(ctx, v, i, r.P.length); PG.arrow(ctx, v.X(z[0]), v.Y(z[1]), v.X(y.m[0]), v.Y(y.m[1]), { color: C.ink, lw: 2.8 }); ring(ctx, v, z, C, 6); },
          n: [`The weighted mean of all ${X.length} points is ${at(y.m)}. The walker moves there, a step of ${N(f2(y.move))}.`, 'Thin lines: the first three steps of every walker, the start of its <b>trajectory</b>.'] },
        { t: 'Done', d: 'Same peak, same cluster.', alt: 'Three clusters and their peaks', tex: 'z_i\\approx z_j\\ \\Rightarrow\\ \\text{same cluster}',
          draw: (ctx, wd, hh, C) => { const v = view(wd, hh); dots(ctx, v, X, r.labels, C); r.modes.forEach((m, c) => center(ctx, v.X(m.at[0]), v.Y(m.at[1]), cc(c, C), C, cs(v))); ring(ctx, v, z, C, 6); },
          n: [`The walker stops on the peak at ${at(pk)}, with ${r.modes[r.labels[i]].count - 1} others.`, `${r.modes.length} peaks, so ${r.modes.length} clusters. You never said how many.`] }] };
    },
    spectral() {
      const D = data('circles'), X = D.X, g = SETS.circles.g, r = run('circles', 'spectral'), Y = r.E.Y, deg = r.E.deg, w = d => Math.exp(-g * d * d), fine = (i, j, n) => same(w(rd(dist(X[i], X[j]), 2)), w(dist(X[i], X[j])), n);
      const out = Math.hypot(...X[D.y.indexOf(0)]) > Math.hypot(...X[D.y.indexOf(1)]) ? 0 : 1, mate = i => pickBest(X.length, j => j !== i && D.y[j] === out && fine(i, j, 2), j => Math.abs(dist(X[i], X[j]) - 0.08)), cross = i => pickBest(X.length, j => D.y[j] !== out, j => dist(X[i], X[j]));
      const i = pickBest(X.length, i => D.y[i] === out && inside(X[i]) && mate(i) >= 0 && Math.abs(dist(X[i], X[mate(i)]) - 0.08) < 0.03 && fine(i, cross(i), 3), i => Math.abs(X[i][1] - 0.4)), a = mate(i), b = cross(i), da = dist(X[i], X[a]), db = dist(X[i], X[b]), Lij = j => -w(dist(X[i], X[j])) / Math.sqrt(deg[i] * deg[j]);
      const links = once('links', () => { const o = []; for (let i = 0; i < X.length; i++) for (let j = 0; j < i; j++) { const w = Math.exp(-g * M.dist2(X[i], X[j])); if (w > 0.25) o.push([i, j, w]); } return o; });
      const order = X.map((_, j) => j).sort((p, q) => (D.y[p] === out) - (D.y[q] === out) || Math.atan2(X[p][1], X[p][0]) - Math.atan2(X[q][1], X[q][0])), inner = D.y.filter(l => l !== out).length;
      const xs = Y.map(p => p[0]), ys = Y.map(p => p[1]), lo = v => Math.min(...v), hi = v => Math.max(...v), mark = (ctx, v, C) => { [a, b].forEach((j, t) => tag(ctx, v, 'ab'[t], X[j], C, t ? -14 : 8, t ? 10 : -9)); ring(ctx, v, X[i], C, 7); };
      return { i, ok: same(-rd(w(da), 3) / Math.sqrt(rd(deg[i], 2) * rd(deg[a], 2)), Lij(a), 2), list: [
        { t: 'Link', d: 'Link all points. The closer, the stronger (only strong links are drawn).', alt: 'Two rings of linked points', tex: 'w_{ij}=e^{-\\gamma\\lVert x_i-x_j\\rVert^2}',
          draw: (ctx, wd, h, C) => { const v = view(wd, h); links.forEach(([i, j, q]) => { ctx.beginPath(); ctx.moveTo(v.X(X[i][0]), v.Y(X[i][1])); ctx.lineTo(v.X(X[j][0]), v.Y(X[j][1])); ctx.strokeStyle = PG.rgba(C.green, 0.15 + 0.6 * q); ctx.lineWidth = 0.6 + 1.6 * q; ctx.stroke(); }); dots(ctx, v, X, null, C, { r: Math.max(1.1, wd / 120) }); seg(ctx, v, X[i], X[b], C.ink, 1.4, [4, 3]); mark(ctx, v, C); },
          n: [`From the ringed point, with γ = ${g}.`, `<b>a</b>, same ring: ${W(`e^(−${g} · ${f2(da)}²) = ${f2(w(da))}`)}`, `<b>b</b>, other ring: ${W(`e^(−${g} · ${f2(db)}²) = ${f3(w(db))}`)}`] },
        { t: 'Table', d: 'Write all links in a table W, and scale it by the total link strength of each point.', alt: 'The table of links: two separate blocks, one per ring', tex: 'L=I-D^{-1/2}\\,W D^{-1/2}',
          draw: (ctx, wd, h, C) => { const n = X.length, p = 16, s = (Math.min(wd, h) - p - 4) / n; ctx.fillStyle = C.green; for (let u = 0; u < n; u++) for (let v = 0; v < n; v++) { if (u === v) continue; const q = Math.exp(-g * M.dist2(X[order[u]], X[order[v]])); if (q > 0.04) { ctx.globalAlpha = q; ctx.fillRect(p + v * s, p + u * s, Math.max(1, s), Math.max(1, s)); } } ctx.globalAlpha = 1; ctx.strokeStyle = C.ink2; ctx.lineWidth = 1; ctx.strokeRect(p, p, n * s, n * s); [[0, inner, 'inner ring'], [inner, n, 'outer ring']].forEach(([f, t, name]) => { ctx.strokeRect(p + f * s, p + f * s, (t - f) * s, (t - f) * s); PG.text(ctx, name, p + (f + t) / 2 * s, 8, { C, size: 11, align: 'center', color: C.ink2 }); }); },
          n: ['One row and one column per point, sorted by ring. Two blocks: almost no links between the rings.', `The links of the ringed point add up to ${N(f2(deg[i]))}, those of <b>a</b> to ${N(f2(deg[a]))}. Their entry in L: ${W(`−${f3(w(da))} / √(${f2(deg[i])} · ${f2(deg[a])}) = ${f2(Lij(a))}`)}. For <b>b</b> it is almost 0.`] },
        { t: 'Redraw', d: 'k eigenvectors of L give every point new coordinates, scaled to length 1.', alt: 'The redrawn points: two clumps', tex: 'L\\,u=\\lambda\\,u,\\qquad y_i=\\frac{u_i}{\\lVert u_i\\rVert}',
          draw: (ctx, wd, h, C) => { const p = 24, sx = Math.max(hi(xs) - lo(xs), 0.2), sy = Math.max(hi(ys) - lo(ys), 0.2), s = Math.min((wd - 2 * p) / sx, (h - 2 * p) / sy), mx = (hi(xs) + lo(xs)) / 2, my = (hi(ys) + lo(ys)) / 2; Y.forEach((q, j) => { ctx.beginPath(); ctx.arc(wd / 2 + (q[0] - mx) * s, h / 2 - (q[1] - my) * s, Math.max(2.4, wd / 60), 0, 7); ctx.fillStyle = PG.rgba(C.ink2, 0.5); ctx.fill(); }); [[a, 'ringed, a'], [b, 'b']].forEach(([j, s2]) => { const px = wd / 2 + (Y[j][0] - mx) * s, py = h / 2 - (Y[j][1] - my) * s, right = px > wd / 2; PG.text(ctx, s2, px + (right ? -12 : 12), py, { C, bold: true, size: 13, halo: true, align: right ? 'right' : 'left' }); }); },
          n: [`Ringed point ${at(Y[i])}, <b>a</b> ${at(Y[a])}, <b>b</b> ${at(Y[b])}.`, 'Every ring lands in its own clump.'] },
        { t: 'k-means', d: 'Run k-means on the redrawn points, then color the old picture.', alt: 'The two rings in two colors', tex: 'c_i=\\arg\\min_k\\,\\lVert y_i-\\mu_k\\rVert^2',
          draw: (ctx, wd, h, C) => { const v = view(wd, h); dots(ctx, v, X, r.labels, C); mark(ctx, v, C); },
          n: [`After redrawing, the ringed point is ${N(f2(dist(Y[i], Y[a])))} from <b>a</b> and ${N(f2(dist(Y[i], Y[b])))} from <b>b</b>.`, 'That is easy for k-means: two rings, two clusters.'] }] };
    },
    real() {
      const D = data('iris'), X = D.X, r = irisK(3), G = groupsOf(r), rank = G.slice().sort((a, b) => a.len - b.len), size = ['Small', 'Medium', 'Large'], odd = X.map((_, i) => i).filter(i => D.y[i] !== G[r.labels[i]].kind), len = D.cm.map(c => c[0]), lo = Math.min(...len), hi = Math.max(...len);
      const i = pickBest(X.length, i => same(1.8 * (len[i] - lo) / (hi - lo) - 0.9, X[i][0], 6), i => Math.abs(len[i] - 5)), scene = f => (ctx, w, h, C) => { f(ctx, view(w, h), C, w); names(ctx, w, h, C); };
      return { i, G, mixed: odd.length, loop: { from: 2, to: 3, ask: 'Do the groups make sense?', back: 'No: change the method or the setting', on: 'yes' }, list: [
        { t: 'Prepare', d: 'Choose measurements that matter, and stretch both to the same range, so neither decides alone.', alt: 'The flowers as gray points', tex: "x'=1.8\\,\\frac{x-\\min}{\\max-\\min}-0.9", draw: scene((ctx, v, C) => { dots(ctx, v, X, null, C, { alpha: 0.6 }); ring(ctx, v, X[i], C); }),
          n: [`Petals are ${N(F(lo, 1))} to ${N(F(hi, 1))} cm long. The ringed flower: ${W(`1.8 · (${F(len[i], 1)} − ${F(lo, 1)}) / (${F(hi, 1)} − ${F(lo, 1)}) − 0.9 = ${f2(X[i][0])}`)}`] },
        { t: 'Pick a setting', d: 'Try several k and compare the mean silhouette (lesson 8).', alt: 'The flowers in two clusters', tex: '\\bar s=\\frac1n\\sum_i s_i', draw: scene((ctx, v, C) => dots(ctx, v, X, irisK(2).labels, C)),
          n: [`k = 2 (shown): ${N(f2(irisSil(2)))}, k = 3: ${N(f2(irisSil(3)))}, k = 4: ${N(f2(irisSil(4)))}.`, 'It prefers 2: small petals and the rest. But 3 is a useful finer split.'] },
        { t: 'Cluster and name', d: 'Run k-means, then describe each group in the original units.', alt: 'The flowers in three clusters with their centers', tex: '\\text{mean length}\\times\\text{mean width}', draw: scene((ctx, v, C) => { dots(ctx, v, X, r.labels, C, { alpha: 0.6 }); r.C.forEach((q, k) => center(ctx, v.X(q[0]), v.Y(q[1]), cc(k, C), C, cs(v))); }),
          n: rank.map((g, q) => `${dot(g.c)}: ${g.n} flowers, ${N(`${F(g.len, 1)} × ${F(g.wid, 1)}`)} cm. <b>${size[q]} petals.</b>`) },
        { t: 'Use and check', d: 'Compare with knowledge the method never saw. Here: the true species.', alt: 'The flowers colored by species, with mismatches ringed', tex: `\\frac{${X.length - odd.length}}{${X.length}}=${F((X.length - odd.length) / X.length, 2)}\\ \\text{match}`, draw: scene((ctx, v, C, w) => { const of = KINDS.map((_, k) => G.find(g => g.kind === k).c); dots(ctx, v, X, D.y.map(k => of[k]), C); odd.forEach(j => ring(ctx, v, X[j], C, Math.max(4, w / 45))); }),
          n: rank.map(g => `${dot(g.c)}: ${g.top === g.n ? `all ${g.n}` : `${g.top} of ${g.n}`} are ${KINDS[g.kind]}.`).concat(`${odd.length} of ${X.length} flowers (ringed) had landed in another group.`) }] };
    }
  };
  // one silhouette, worked out (the lesson on judging)
  const SCORE = () => {
      const X = data('moons').X, y = data('moons').y, r = run('moons', 'dbscan'), S = A.silhouette(X, r.labels), val = (a, b) => (b - a) / Math.max(a, b), neg = S.s.filter(v => v < 0).length;
      const i = pickBest(X.length, i => r.labels[i] >= 0 && S.s[i] < -0.1 && same(val(rd(S.a[i], 2), rd(S.b[i], 2)), S.s[i], 2), i => S.s[i]), a = S.a[i], b = S.b[i], big = Math.max(a, b), oth = r.labels.find(l => l >= 0 && l !== r.labels[i]);
      return { i, tab: 'One score, in numbers', alt: 'The ringed point near the end of its moon', intro: `The silhouette of the ringed point at ${at(X[i])}. DBSCAN got both moons right.`,
        draw: (ctx, w, h, C) => { const v = view(w, h); dots(ctx, v, X, r.labels, C, { alpha: 0.6 }); dots(ctx, v, [X[i]], [r.labels[i]], C, { r: 4.5 }); ring(ctx, v, X[i], C, 8); },
        steps: [`Average distance to the rest of its own moon, ${dot(r.labels[i])}: ${N(`a = ${f2(a)}`)}.`,
          `Average distance to the other moon, ${dot(oth)}: ${N(`b = ${f2(b)}`)}.`,
          `${W(`s = (${f2(b)} − ${f2(a)}) / ${f2(big)} = ${f2(S.s[i])}`)}. It is below 0, because the far end of its own moon is far away.`],
        so: `The point is in the right group all the same. ${neg} of the ${X.length} points score below 0 here: on curved groups, do not trust this score alone.` };
  };
  const ELBOW = () => once('elbow', () => A.elbow(data('blobs').X, 4, SEED, 3));   // as the lab's elbow chart
  // Bayesian information criterion of the best of three fits with K clouds: −2 log-likelihood + (6K − 1) ln n
  const BIC = K => once('bic' + K, () => { const X = data('aniso').X; let top = -Infinity; for (let s = 0; s < 3; s++) { let G = A.gmmInit(X, A.seed(X, K, 'plusplus', M.rng(100 + s)).C), old = -Infinity; for (let t = 0; t < 300; t++) { const e = A.gmmE(X, G); if (Math.abs(e.ll - old) < 1e-4) break; old = e.ll; G = A.gmmM(X, e.R, REG); } top = Math.max(top, old); } return -2 * top + (6 * K - 1) * Math.log(X.length); });
  const peaks = h => run('blobs', 'meanshift', { bw: h }).modes.length;
  const PICK = {
    kmeans() { const e = ELBOW(); return `Try several k and stop where the inertia stops falling fast, the <b>elbow</b>. Here it is ${F(e[1].inertia, 1)}, ${F(e[2].inertia, 1)} and ${F(e[3].inertia, 1)} for k = 2, 3 and 4, so take 3. In the lab: Linked view, Elbow and silhouette.`; },
    gmm: () => `More clouds almost always fit better, so the fit alone cannot choose K. The Bayesian information criterion (BIC) adds a charge for every cloud, and the lowest value wins. Here it is ${[2, 3, 4].map(k => F(BIC(k), 0)).join(', ').replace(/, (\S+)$/, ' and $1')} for K = 2, 3 and 4. (The lab does not show it.)`,
    dbscan: () => 'Start with minPts = 5 for points in a plane, and more for noisy data. For ε, look at the k-distance plot below the points in the lab: put the line at the bend, just under the steep part made by the outliers.',
    agglo() { const w = STEPS.agglo(); return `Cut the tree where the gap between two joins is tallest: here between ${f2(w.h0)} and ${f2(w.h1)}. Take Ward linkage for compact groups, and single linkage for long ones with clear space between them.`; },
    meanshift: () => `Try several h and keep a number of peaks that stays the same over a wide range. Here h = 0.15, 0.2 and 0.3 ${new Set([0.15, 0.2, 0.3].map(peaks)).size === 1 ? `all give ${peaks(0.2)}` : `give ${[0.15, 0.2, 0.3].map(peaks).join(', ')}`} peaks.`,
    // the rule (reach below half the gap) was checked on rings and moons, four samples each: 1/√γ from 0.22 to 0.45 of the gap always gave ARI 1.00
    spectral() { const z = once('ringgap', () => A.linkage(data('circles').X, 'single').Z), gap = z[z.length - 1][2], reach = g => f2(1 / Math.sqrt(g)), g = SETS.circles.g; return `A link fades to 0.37 at the distance 1/√γ. Keep that below about half the gap between the groups, here ${f2(gap)}. γ = ${g} (${reach(g)}) separates the rings; γ = 20 (${reach(20)}) mixes them. A γ far too large breaks groups into pieces.`; }
  };

  /* ---------- the lessons ---------- */
  const T = {
    title: 'Clustering, from zero',
    lead: 'No labels, no notes needed. The pictures are real runs, and every button opens the same run in the lab above.',
    lab: s => s.m,   // the lab's settings → which lesson fits them
    lessons: [
      { id: 'start', short: 'Start here', title: 'What clustering does', color: 'slate',
        def: '<b>Clustering</b> means sorting things into groups of similar ones without being told the groups. It is a kind of <b>unsupervised learning</b>: learning from data that has no labels.',
        idea: 'Each point is one thing you measured, such as a flower or a customer, and its position is its measurements. Each method has its own idea of what a group is, so the same points can get different answers.',
        how: ['<b>Settings:</b> choose the data and a method. In Run, <b>Reset</b>, then <b>Play</b> or <b>Step</b>, shows it working.', '<b>Picture:</b> every color is one cluster. Click any point.', '<b>Inspector:</b> says why that point is in its cluster, with the numbers.', '<b>Tabs on top:</b> Detective explains one point, Storyteller replays a method, Showdown compares two, and Guess first tests you.'],
        film: () => [[raw('moons'), '<b>The points.</b> No labels, just positions.'], [result('moons', 'kmeans'), '<b>k-means</b> cuts them into two halves around two centers.'], [result('moons', 'dbscan'), '<b>DBSCAN</b> follows the two dense curves.']],
        set: preset('moons', 'kmeans', { view: 'two', mb: 'dbscan', eps: SETS.moons.eps, mp: 5 }),
        watch: 'One set of points, two answers. Points with a ring are where the methods disagree. Click one and read the Inspector.',
        ask: ['Why is there no accuracy score?', () => 'Accuracy compares answers with true labels, and here there are none. Cluster 1 and cluster 2 are only names: swap them and the grouping is the same. The made-up shapes in this lab do know their true groups, so the lab can score a grouping in another way (lesson 8).'] },

      { id: 'kmeans', short: 'k-means', title: 'k-means', color: COLOR.kmeans, choose: '<b>k</b>, the number of clusters',
        def: '<b>k-means</b> splits the points into k clusters and tries to keep every point close to the mean of its cluster. You choose the number k.',
        idea: 'Give every cluster a <b>center</b>. A point belongs to the nearest one. Two simple steps, assign and move, take turns until nothing changes.',
        sym: '\\(x_i\\) is point number \\(i\\), \\(c_i\\) its cluster, \\(\\mu_k\\) the center of cluster \\(k\\) and \\(n_k\\) its number of points. The bars \\(\\lVert\\cdot\\rVert\\) mean distance, and arg min means “the k with the smallest value”. \\(J\\) is the <b>inertia</b>: all squared distances to the centers, added up. No step can make it larger.',
        good: 'round groups of similar size; very fast', bad: 'long or curved groups, outliers, an unlucky start',
        set: preset('blobs', 'kmeans'), run: 'Slow', watch: 'Colors change, then centers move, in turns. The inertia curve below the points never goes up.',
        ask: ['Can other starting centers give another result?', () => 'Yes. k-means stops when it cannot improve, and that may not be the best answer. Press New seeds a few times and keep the run with the lowest inertia.'] },

      { id: 'gmm', short: 'Gaussian mixture', title: 'Gaussian mixture (EM)', color: COLOR.gmm, choose: '<b>K</b>, the number of clouds',
        def: 'A <b>Gaussian mixture</b> describes the data as K bell-shaped clouds (Gaussians) added together, and gives every point a probability for each cloud. The recipe that fits the clouds is called expectation–maximization (EM).',
        idea: 'Every cluster is a <b>soft cloud</b> that can stretch and tilt. A point may belong partly to several clouds.',
        sym: 'A cloud has a weight \\(\\pi_k\\), a center \\(\\mu_k\\) and a shape \\(\\Sigma_k\\) (its spread and tilt); \\(\\mathcal N\\) is its height at the point. \\(\\gamma_{ik}\\) is the <b>responsibility</b>: the share of point \\(i\\) that cloud \\(k\\) claims. The shares of a point add up to 1.',
        good: 'stretched or overlapping groups; gives probabilities', bad: 'curved groups; an unlucky start',
        set: preset('aniso', 'gmm'), run: 'Medium', watch: 'Three round clouds turn into three long ones. Then press Reset and Step once: points between two clouds are shared. Click one to see its shares.',
        ask: ['What does k-means leave out, compared with this?', () => `The shares and the shapes: in k-means a point belongs to one cluster only, and only the distance to the center counts. On these stretched groups the match with the true groups (1 is perfect) is ${f2(ariOf('aniso', 'gmm'))} here and ${f2(ariOf('aniso', 'kmeans'))} for k-means.`] },

      { id: 'dbscan', short: 'DBSCAN', title: 'DBSCAN', color: COLOR.dbscan, choose: '<b>ε</b>, the radius, and <b>minPts</b>, the crowd size',
        def: '<b>DBSCAN</b> (density-based spatial clustering of applications with noise) builds clusters where many points are packed close together, and calls the lonely points <b>noise</b>.',
        idea: 'A cluster is a <b>crowd</b>, in any shape. It grows from neighbor to neighbor and stops where the crowd ends.',
        sym: '\\(|\\{\\dots\\}|\\) counts the points in the circle, the point itself included. <b>Core</b> points build the cluster. <b>Border</b> points join, but do not pass it on. The rest is <b>noise</b>.',
        good: 'any shape without gaps; finds the number of clusters; marks outliers', bad: 'groups of different density: one ε cannot fit them all',
        set: preset('aniso', 'dbscan'), run: 'Medium', watch: 'The cluster spreads from neighbor to neighbor. When it is done, drag the ε line in the chart below the points.',
        ask: ['What if ε is too large, or too small?', () => 'Too large: the circles reach across the gaps and the groups merge into one. Too small: the groups break into pieces and many points become noise.'] },

      { id: 'agglo', short: 'Agglomerative', title: 'Agglomerative clustering', color: COLOR.agglo, choose: 'the <b>linkage</b>, and where to cut (<b>k</b>)',
        def: '<b>Agglomerative clustering</b> works from the bottom up: it starts with every point alone and keeps <b>joining the two closest clusters</b>. It is a kind of hierarchical clustering, which means clusters inside clusters.',
        idea: 'The joins form a tree, the <b>dendrogram</b>. Cut it low for many small clusters, or high for a few large ones.',
        sym: '\\(d(A,B)\\) is the <b>linkage</b>: how far apart two clusters \\(A\\) and \\(B\\) are. Shown here is <b>single</b> linkage, the distance of the closest pair. Complete: the farthest pair. Average: the mean over all pairs. Ward: join the two that raise the inertia least.',
        good: 'groups inside groups; seeing every scale at once', bad: 'large tables (slow); a join is never undone',
        set: preset('moons', 'agglo'), run: 'Medium', watch: 'Small clusters join into larger ones while the tree below grows. Then drag the dashed cut line.',
        ask: ['What does Ward linkage do with the moons?', () => `Ward likes compact, round clusters, so it cuts across the moons. The match with the true groups falls from ${f2(ariOf('moons', 'agglo'))} with single linkage to ${f2(ariOf('moons', 'agglo', { link: 'ward' }))}.`] },

      { id: 'meanshift', short: 'Mean shift', title: 'Mean shift', color: COLOR.meanshift, choose: '<b>h</b>, the width of the window',
        def: '<b>Mean shift</b> finds the places where the points are densest, called peaks, and makes one cluster per peak.',
        idea: 'See the points as a landscape with <b>hills</b> where they are dense. Every point walks uphill, and points that reach the same peak belong together.',
        sym: '\\(z\\) is a walker; the points \\(x_i\\) stay where they are. \\(w_i\\) is the weight of point \\(i\\), and \\(h\\) is the <b>bandwidth</b>. A peak is called a <b>mode</b>.',
        good: 'finding the number of clusters by itself', bad: 'rings and long curves; the answer depends on h',
        set: preset('blobs', 'meanshift'), run: 'Medium', watch: 'Every point climbs to a peak. The number of peaks is the number of clusters.',
        ask: ['What happens with a smaller h, or a larger one?', () => { const n = h => run('blobs', 'meanshift', { bw: h }).modes.length; return `A narrow window can turn small bumps into hills, and a wide one can melt hills together. On these points h = 0.08 gives ${n(0.08)} clusters, h = 0.2 gives ${n(0.2)} and h = 0.4 gives ${n(0.4)}.`; }] },

      { id: 'spectral', short: 'Spectral', title: 'Spectral clustering', color: COLOR.spectral, choose: '<b>k</b>, and <b>γ</b>, how fast links fade',
        def: '<b>Spectral clustering</b> treats the points as a network of links, and finds the parts of the network that hold together. The name comes from the spectrum, the eigenvalues of a matrix.',
        idea: '<b>Being connected</b> matters more than being near a center. Link the points, redraw them so that strongly linked ones land together, then run k-means on the new picture.',
        sym: '\\(w_{ij}\\) is the link between two different points, and \\(W\\) the table of all links. \\(D\\) (a diagonal table) holds the total link strength of every point, and \\(I\\) has ones on its diagonal. The \\(k\\) <b>eigenvectors</b> \\(u\\) are the ones with the smallest eigenvalues \\(\\lambda\\): think of them as patterns that barely change between linked points. \\(u_i\\) collects their values at point \\(i\\).',
        good: 'rings, moons and other connected shapes', bad: 'large tables (slow); a γ that does not fit',
        set: preset('circles', 'spectral'), run: 'Slow', watch: 'The chart below shows the redrawn points: k-means works there, and the colors appear in the plane.',
        ask: ['Why not run k-means on the rings directly?', () => `Both rings have the same middle, so the nearest center says nothing about the ring. The match with the true groups is ${f2(Math.abs(ariOf('circles', 'kmeans')) < 0.005 ? 0 : ariOf('circles', 'kmeans'))} for k-means and ${f2(ariOf('circles', 'spectral'))} for spectral clustering.`] },

      { id: 'choose', short: 'Judge and choose', title: 'Is it good, and which method?', color: 'gold',
        def: '<b>Judging a clustering</b> means asking how well the groups hold together, and whether they match something you know. The <b>adjusted Rand index (ARI)</b> compares them with true groups. The <b>silhouette</b> needs no true groups.',
        idea: 'Every method on four shapes. The number is the ARI: 1 for a perfect match and about 0 for chance. It asks which pairs of points belong together, so the names of the clusters do not matter. Click a picture to open it in the lab.',
        table: {
          note: 'One example, not a ranking: the settings were picked by hand for each shape (agglomerative uses Ward linkage in the first two rows and single linkage in the last two), and other settings or samples give other scores. DBSCAN marks noise with ×; the ARI counts it as one more group.',
          rows: Object.keys(SETS).map(d => [d, SETS[d].name]), cols: ORDER.map(m => [m, NAME[m].replace('Agglom', 'Agglo\u00ADm'), COLOR[m]]),
          draw: (d, m) => result(d, m), score: (d, m) => ariOf(d, m), set: (d, m) => preset(d, m),
          watch: (d, m) => `${NAME[m]} on “${SETS[d].name.toLowerCase()}”. Click a point that looks wrong and read the Inspector.`
        },
        tex: 's_i=\\frac{b_i-a_i}{\\max(a_i,\\,b_i)}',
        sym: 'No true groups to compare with? Try the <b>silhouette</b>. \\(a_i\\) is the average distance from a point to the rest of its cluster, \\(b_i\\) the smallest average distance to another cluster. Near 1: a tight, separate cluster. Below 0: another cluster is closer on average. The lab shows the mean over all points, without noise.',
        own: '<b>On your own data:</b> first put all measurements on a similar scale, or the one with the largest numbers decides everything. Try two methods, change the settings a little, and trust the groups that stay. Then look at what the points of a group have in common.',
        tree: { q: 'Do you know how many groups there are?', ways: [
          ['Yes', 'What shape are they?', [['Round', 'k-means', 'blue'], ['Stretched, overlapping', 'Gaussian mixture', 'purple'], ['Rings and curves', 'Spectral', 'green']]],
          ['No', 'What do you expect?', [['Any shape, outliers', 'DBSCAN', 'teal'], ['Groups inside groups', 'Agglomerative', 'orange'], ['Hills of points', 'Mean shift', 'rose']]]] },
        watch: 'Go back to the tutorial for the table: every method on four shapes, and how to choose.',
        ask: ['Does the higher silhouette always win?', () => { const a = silOf('moons', 'kmeans'), b = silOf('moons', 'dbscan'); return `No: it prefers round clusters, and a curved group can be right with many negative scores. On the two moons, k-means has the ${a > b ? 'higher' : 'lower'} silhouette (${f2(a)} against ${f2(b)} for DBSCAN), but the match with the true groups is ${f2(ariOf('moons', 'kmeans'))} against ${f2(ariOf('moons', 'dbscan'))}. Always look at the picture too.`; }] },

      { id: 'real', short: 'Real data', title: 'A real example: iris flowers', color: 'slate',
        def: '<b>Clustering in practice</b> is more than running a method. You prepare the measurements, pick a setting, name the groups and check them.',
        idea: 'So far the points were made up. Here are 150 real iris flowers, each measured twice: petal <b>length</b> and petal <b>width</b>. Are there natural kinds?',
        note: 'Data: Fisher, R. (1936). Iris. UCI Machine Learning Repository, <a href="https://doi.org/10.24432/C56C76" target="_blank" rel="noopener">doi:10.24432/C56C76</a>, CC BY 4.0.',
        set: { d: 'iris', seed: SEED, m: 'kmeans', view: 'one', k: 3 },
        watch: 'Real flowers, k = 3. Click one to see its distances, or tick “Shapes show the true groups” to see the species. For your own table, press “Your data…”.',
        ask: ['Without the species names, how would you know that 3 is right?', () => `You would not know for sure. The silhouette alone says 2, because two of the species overlap. Clustering suggests groups; whether they are useful is for you to check, with knowledge or data the method did not use.`] }
    ],
    words: [['cluster', 'a group of points the method puts together'], ['center (centroid)', 'the mean of the points of a cluster'], ['inertia', 'the sum of squared distances from the points to their centers'], ['k-means++', 'a way to pick starting centers that are spread out'], ['converged', 'nothing changes any more, so the method has stopped'], ['half-step', 'half of a k-means round: assign the points, or move the centers'], ['Voronoi cell', 'all places closer to one center than to any other; the shaded regions of k-means'], ['component', 'one cloud of a Gaussian mixture'], ['responsibility', 'the share of a point that one cloud claims'], ['log-likelihood', 'how well the clouds explain the points; higher is better'], ['covariance floor', 'a small number that keeps a cloud from shrinking to a line or a point'], ['core point', 'a point with enough neighbors within ε'], ['ε-disk', 'the circle of radius ε around a point'], ['noise', 'points that belong to no cluster'], ['eigenvector', 'a direction that a table of numbers (a matrix) only stretches; the eigenvalue says how much'], ['affinity', 'the strength of the link between two points'], ['Laplacian', 'the table L that spectral clustering builds from all the links'], ['embedding', 'the redrawn points of spectral clustering'], ['principal components', 'new axes that keep as much of the spread as possible; for tables with many columns'], ['density', 'how closely the points are packed around a place'], ['contingency table', 'a table that counts how many points two groupings share, group by group'], ['linkage', 'the rule for the distance between two clusters'], ['dendrogram', 'the tree of all joins'], ['mode', 'a peak of the density'], ['kernel', 'the rule that turns a distance into a weight'], ['trajectory', 'the path a walker takes to its peak'], ['silhouette', 'a score from −1 to 1 that needs no true groups'], ['adjusted Rand index (ARI)', 'the match of two groupings; 1 is identical, about 0 is chance'], ['outlier', 'a point far from all others']]
  };
  T.lessons.forEach(l => { l.steps = STEPS[l.id]; l.pick = PICK[l.id]; if (l.table) l.work = SCORE; });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = Object.keys(SETS).flatMap(d => ORDER.map(m => () => run(d, m)))
    .concat(() => irisSil(4), ELBOW, [2, 3, 4].map(k => () => BIC(k)), [0.08, 0.15, 0.3, 0.4].map(h => () => peaks(h)), () => run('moons', 'agglo', { link: 'ward' }), Object.keys(PICK).map(k => () => PICK[k]()), Object.keys(STEPS).map(k => () => STEPS[k]()), SCORE);
  T._check = { ariOf, silOf, preset, SETS, ORDER, run, STEPS, SCORE, PICK };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).cluster = T;
})();
