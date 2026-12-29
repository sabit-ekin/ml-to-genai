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

  // the scenarios of the lab: version v of scenario k, run exactly as the page runs it, and the settings that open it
  const vi = (k, v) => A.scenario(k).variants.findIndex(q => q.key === v);
  const SC = (k, v) => once(`sc${k}/${v}`, () => A.fromLink(A.scenarioSet(A.scenario(k), vi(k, v))));
  const open = (k, v) => Object.assign({ view: 'one' }, A.scenarioSet(A.scenario(k), vi(k, v)), A.scenario(k).side ? { side: A.scenario(k).side } : {}, { sn: k, sv: v });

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
  // one version of a scenario: its points, the centers of k-means (with their regions) or the clouds of a mixture
  const pic = (r, more) => (ctx, w, h, C) => {
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, w, h); ctx.clip(); const v = view(w, h);
    if (r.C) cells(ctx, v, r.C, C);
    dots(ctx, v, r.X, r.labels, C);
    if (r.G) r.G.mu.forEach((m, c) => { PG.ellipse(ctx, v, m, r.G.S[c], 2); ctx.strokeStyle = cc(c, C); ctx.lineWidth = 2.2; ctx.stroke(); });
    if (r.C) r.C.forEach((m, c) => center(ctx, v.X(m[0]), v.Y(m[1]), cc(c, C), C, cs(v)));
    if (more) more(ctx, v, C); ctx.restore();
  };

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
  const no = id => T.lessons.findIndex(l => l.id === id) + 1;   // lesson numbers in the texts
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
    /* ----- the lessons about one difficulty each: the runs of the lab's scenarios ----- */
    unlucky() {
      const r = SC('start', 'random'), b = SC('start', 'best'), X = r.X, y = r.y, k = 8;
      const own = Array.from({ length: k }, (_, g) => r.C0.filter(c => y[X.findIndex(x => M.dist2(x, c) === 0)] === g).length), none = own.filter(v => !v).length, two = own.filter(v => v > 1).length;
      const all = once('starts', () => ['random', 'plusplus'].map(init => A.bestStart(X, 'kmeans', { k, init, reg: REG, ns: 10 }, t => A.startRng(1, 0, 'kmeans', t)).all)), ok = a => a.filter(v => v < b.inertia * 1.05).length;
      const c1 = b.C0[0], P = A.seedProbs(X, [c1], 'plusplus'), home = y[X.findIndex(x => M.dist2(x, c1) === 0)], out = P.reduce((s, p, i) => s + (y[i] !== home ? p : 0), 0), pm = Math.max(...P);
      const shared = r.C.map((_, c) => new Set(y.filter((g, i) => r.labels[i] === c)).size).filter(v => v > 1).length;
      return { own, all, out, list: [
        { t: 'Bad luck', d: 'Draw eight points at random and use them as starting centers.', alt: 'Eight starting centers, some groups with two and some with none', tex: '\\mu_1,\\ \\dots,\\ \\mu_8\\ \\text{at random}',
          draw: (ctx, w, h, C) => { const v = view(w, h); dots(ctx, v, X, null, C, { alpha: 0.55 }); r.C0.forEach((m, c) => center(ctx, v.X(m[0]), v.Y(m[1]), cc(c, C), C, cs(v))); },
          n: [`${two === 1 ? 'One group starts' : `${two} groups start`} with two centers or more, and ${none === 1 ? 'one group' : `${none} groups`} with none.`] },
        { t: 'Stuck', d: 'k-means runs until nothing changes. A spare center cannot jump over to where it is needed.', alt: 'The final clusters: one center between two groups', tex: `J=${F(r.inertia, 2)}`, draw: pic(r),
          n: [`${shared === 1 ? 'One center serves' : `${shared} centers serve`} two groups or more.`, `The best result we know has J = ${N(f2(b.inertia))}.`] },
        { t: 'Spread out', d: '<b>k-means++</b> draws one center at a time. Far points (large dots) have a high chance to be next.', alt: 'The first center and the chance of every point to be the second one', tex: 'P(x_i)=\\frac{D(x_i)^2}{\\sum_j D(x_j)^2}',
          draw: (ctx, w, h, C) => { const v = view(w, h); X.forEach((x, i) => { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), 1 + 4.5 * Math.sqrt(P[i] / pm), 0, 7); ctx.fillStyle = PG.rgba(C.orange, 0.65); ctx.fill(); }); center(ctx, v.X(c1[0]), v.Y(c1[1]), C.blue, C, cs(v)); },
          n: ['\\(D(x_i)\\) is the distance to the nearest center so far.', `The second center falls in another group with a chance of ${N(F(100 * out, 1) + '%')}.`] },
        { t: 'Repeat', d: 'Run ten starts, and keep the one with the lowest inertia.', alt: 'The inertia of ten random and ten k-means++ starts', tex: '\\min\\,(J^{(1)},\\ \\dots,\\ J^{(10)})',
          draw: (ctx, w, h, C) => { const mx = Math.max(...all.flat()) * 1.08, x0 = 26, X0 = v => x0 + (w - x0 - 8) * v / mx; PG.text(ctx, '0', x0, h - 8, { C, size: 11, align: 'center', color: C.ink2 }); PG.text(ctx, 'inertia J →', w - 6, h - 8, { C, size: 11, align: 'right', color: C.ink2 }); ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, 4); ctx.lineTo(x0, h - 18); ctx.lineTo(w - 4, h - 18); ctx.stroke();
            all.forEach((a, q) => { const y0 = q ? h * 0.56 : h * 0.12, hh = h * 0.32; PG.text(ctx, q ? 'k-means++' : 'random', x0 + 4, y0 - 7, { C, size: 11.5, bold: true, color: q ? C.orange : C.blue }); a.forEach((v, i) => { ctx.beginPath(); ctx.arc(X0(v), y0 + 6 + (hh - 12) * i / 9, 3.6, 0, 7); ctx.fillStyle = q ? C.orange : C.blue; ctx.fill(); }); }); },
          n: [`All eight groups found: ${N(`${ok(all[0])} of 10`)} random starts and ${N(`${ok(all[1])} of 10`)} with k-means++.`] }] };
    },
    howmany() {
      const E = once('five', () => A.elbow(SC('k', 'few').X, 8, SEED, 3)), three = ['few', 'right', 'many'].map(v => SC('k', v)), u = SC('none', 'km'), d = three.map(r => r.C.length), num = r => `J = ${N(f2(r.inertia))}, mean silhouette ${N(f2(r.sil))}.`;
      return { E, list: [
        { t: 'Try several k', d: 'The inertia (blue) always falls. The mean silhouette (orange) has a top.', alt: 'Inertia and silhouette for k from 1 to 8', tex: 'k=1,\\ 2,\\ \\dots,\\ 8',
          draw: (ctx, w, h, C) => { const x0 = 12, x1 = w - 12, y0 = 26, y1 = h - 22, X0 = k => x0 + (x1 - x0) * (k - 0.5) / 8, Yi = v => y1 - (y1 - y0) * v / E[0].inertia, Ys = v => y1 - (y1 - y0) * v, cw = (x1 - x0) / 8;
            ctx.fillStyle = PG.rgba(C.gold, 0.28); ctx.fillRect(X0(5) - cw / 2, y0, cw, y1 - y0); ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke();
            [[E.map(e => [X0(e.k), Yi(e.inertia)]), C.blue], [E.slice(1).map(e => [X0(e.k), Ys(e.sil)]), C.orange]].forEach(([a, col]) => { ctx.beginPath(); a.forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.strokeStyle = col; ctx.lineWidth = 2.6; ctx.stroke(); a.forEach(q => { ctx.beginPath(); ctx.arc(q[0], q[1], 3.2, 0, 7); ctx.fillStyle = col; ctx.fill(); }); });
            E.forEach(e => PG.text(ctx, String(e.k), X0(e.k), h - 10, { C, size: 11.5, align: 'center', bold: e.k === 5, color: e.k === 5 ? C.ink : C.ink2 })); PG.text(ctx, '● inertia', x0, 11, { C, size: 11.5, bold: true, color: C.blue }); PG.text(ctx, '● silhouette', x1, 11, { C, size: 11.5, bold: true, align: 'right', color: C.orange }); },
          n: [`From k = 4 to 5 the inertia still falls by ${N(f2(E[3].inertia - E[4].inertia))}, from 5 to 6 only by ${N(f2(E[4].inertia - E[5].inertia))}. This bend is called the <b>elbow</b>.`] },
        { t: 'Too few', d: 'Neighbors that differ share one center.', alt: 'Five groups in three clusters', tex: `k=${d[0]}`, draw: pic(three[0]), n: [num(three[0])] },
        { t: 'Right', d: 'One center for every group.', alt: 'Five groups in five clusters', tex: `k=${d[1]}`, draw: pic(three[1]), n: [num(three[1])] },
        { t: 'Too many', d: 'Round groups are cut into pieces.', alt: 'Five groups in eight clusters', tex: `k=${d[2]}`, draw: pic(three[2]), n: [num(three[2])] },
        { t: 'Nothing there', d: 'Points without any groups. k-means cuts them anyway.', alt: 'Evenly spread points cut into four pieces', tex: 'k=4', draw: pic(u), n: [num(u), 'Tidy pieces are no proof of groups.'] }] };
    },
    limits() {
      const a = SC('spread', 'km'), g = SC('spread', 'gmm'), l = SC('long', 'km'), lb = SC('long', 'best'), o = SC('outliers', 'km'), od = SC('outliers', 'db'), X = a.X;
      // a point of the wide group that k-means gives to the narrow one, and whose rounded distances give the same answer
      const wide = M.argmax([0, 1].map(k => X.reduce((s, x, i) => s + (a.y[i] === k ? M.dist2(x, M.meanVec(X.filter((_, j) => a.y[j] === k))) : 0), 0))), cN = M.argmax([0, 1].map(c => a.labels.filter((v, i) => v === c && a.y[i] !== wide).length)), cW = 1 - cN, D = i => a.C.map(m => dist(X[i], m));
      const i = pickBest(X.length, i => a.y[i] === wide && a.labels[i] === cN && rd(D(i)[cW], 2) - rd(D(i)[cN], 2) > 0.03, i => Math.abs(X[i][1] - a.C[cN][1]) + Math.abs(D(i)[cW] - D(i)[cN])), d = D(i), wrong = a.y.filter((v, j) => v === wide && a.labels[j] === cN).length;
      const far = o.y.map((v, j) => j).filter(j => o.y[j] === 2), alone = M.argmax([0, 1].map(c => far.filter(j => o.labels[j] === c).length)), size = o.labels.filter(v => v === alone).length;
      return { i, wrong, far: far.length, size, list: [
        { t: 'Unequal spread', d: 'The border runs halfway between the centers, even if one group is much wider.', alt: 'A wide and a narrow group, with points of the wide one in the wrong cluster', tex: '\\lVert x-\\mu_n\\rVert<\\lVert x-\\mu_w\\rVert',
          draw: pic(a, (ctx, v, C) => { a.C.forEach((m, c) => seg(ctx, v, X[i], m, cc(c, C), 2.2, c === cN ? null : [5, 4])); ring(ctx, v, X[i], C); }),
          n: [`The ringed point belongs to the wide group, but the narrow center is closer: ${N(f2(d[cN]))} against ${N(f2(d[cW]))}.`, `${wrong} points of the wide group are lost this way.`] },
        { t: 'Long groups', d: 'A round region cannot follow a long, tilted group.', alt: 'Three long groups cut across by k-means', tex: '\\lVert x-\\mu_k\\rVert\\ \\text{ignores the shape}', draw: pic(l), n: [`Match with the true groups: ${N(f2(l.ari))} (1 is perfect, 0 is chance).`] },
        { t: 'Outliers', d: 'Squared distances make far points count a lot, so they can win a center for themselves.', alt: 'One center sits on a few far points and the two groups share the other', tex: 'J=\\sum_i\\lVert x_i-\\mu_{c_i}\\rVert^2', draw: pic(o), n: [`One center serves only ${size} of the ${o.X.length} points. The two real groups share the other.`] },
        { t: 'Fix: clouds', d: 'A <b>Gaussian mixture</b> gives every group its own width and tilt.', alt: 'Three long clouds on the three long groups', tex: '\\mathcal N(x\\mid\\mu_k,\\Sigma_k)', draw: pic(lb), n: [`Long groups: ${N(f2(l.ari))} becomes ${N(f2(lb.ari))}, with the best of ten starts.`, `Wide and narrow: ${N(f2(a.ari))} becomes ${N(f2(g.ari))}.`] },
        { t: 'Fix: noise', d: '<b>DBSCAN</b> may leave points out of every cluster.', alt: 'Two groups, and the far points as crosses', tex: '\\text{few neighbors}\\Rightarrow\\text{noise}', draw: pic(od), n: [`Outliers: ${N(f2(o.ari))} becomes ${N(f2(od.ari))}. ${od.noise} points are noise (×).`] }] };
    },
    radius() {
      const v3 = ['small', 'good', 'large'].map(v => SC('eps', v)), X = v3[0].X, kd = A.kDistance(X, 5).sort((p, q) => q - p), e = v3.map(r => +r.s.eps), under = e.map(q => kd.filter(v => v <= q).length), ds = SC('dens', 'small'), dl = SC('dens', 'large'), kq = A.kDistance(ds.X, 5), med = g => { const a = kq.filter((_, i) => ds.y[i] === g).sort((p, q) => p - q); return a[a.length >> 1]; }, m = [0, 1, 2].map(med);
      return { m, under, list: [
        { t: 'Look at gaps', d: 'For every point: how far is its 5th nearest point, itself included? Sort these distances.', alt: 'The sorted distances with three possible values of the radius', tex: '\\text{core}\\iff d_5(x_i)\\le\\varepsilon',
          draw: (ctx, w, h, C) => { const mx = 0.4, x0 = 8, x1 = w - 8, y0 = 8, y1 = h - 20, Y = q => y1 - (y1 - y0) * q / mx; ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke();
            e.forEach((q, j) => { const col = C[PG.SCN_COL[j]]; ctx.beginPath(); ctx.moveTo(x0, Y(q)); ctx.lineTo(x1, Y(q)); ctx.setLineDash([6, 4]); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke(); ctx.setLineDash([]); PG.text(ctx, `ε = ${f2(q)}`, x1, Y(q) - 9, { C, size: 11.5, bold: true, align: 'right', color: col, halo: true }); });
            ctx.beginPath(); kd.forEach((q, j) => { const x = x0 + (x1 - x0) * j / (kd.length - 1); j ? ctx.lineTo(x, Y(q)) : ctx.moveTo(x, Y(q)); }); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.6; ctx.stroke(); PG.text(ctx, 'points, sorted →', x1, h - 9, { C, size: 11, align: 'right', color: C.ink2 }); },
          n: [`Core points: ${e.map((q, j) => `${N(under[j])} for ε = ${f2(q)}`).join(', ')}, of ${X.length}.`] },
        { t: 'Too small', d: 'The circles do not reach the next point, so the moons break.', alt: 'The moons in many small pieces', tex: `\\varepsilon=${f2(e[0])}`, draw: pic(v3[0]), n: [`${v3[0].clusters} clusters, and ${v3[0].noise} points are noise.`] },
        { t: 'Good', d: 'Just above the flat part of the curve.', alt: 'Two moons in two colors', tex: `\\varepsilon=${f2(e[1])}`, draw: pic(v3[1]), n: [`${v3[1].clusters} clusters, ${v3[1].noise ? v3[1].noise : 'no'} noise.`] },
        { t: 'Too large', d: 'The circles reach over the gap between the moons.', alt: 'Both moons in one color', tex: `\\varepsilon=${f2(e[2])}`, draw: pic(v3[2]), n: [v3[2].clusters === 1 ? 'One cluster: everything is connected.' : `${v3[2].clusters} clusters.`] },
        { t: 'Two densities', d: 'Dense groups need a small ε, a sparse group a large one. No single ε fits both.', alt: 'A dense pair of groups and a sparse group that is mostly noise', tex: `\\varepsilon=${f2(+ds.s.eps)}`, draw: pic(ds), n: [`Typical 5th distance: ${N(f3(m[0]))} and ${N(f3(m[1]))} in the dense groups, ${N(f3(m[2]))} in the sparse one.`, `With ε = ${f2(+dl.s.eps)} the two dense groups become one.`] }] };
    },
    chain() {
      const [s, a, w] = ['single', 'average', 'ward'].map(v => SC('chain', v)), X = s.X, half = [0, 1].map(k => w.labels.map((_, i) => i).filter(i => (w.labels[i] === w.labels[0] ? 0 : 1) === k)), D = m => A.linkDist(X, half[0], half[1], m), near = D('single'), sizes = r => [...new Set(r.labels)].map(c => r.labels.filter(v => v === c).length).sort((p, q) => q - p), S = [s, a, w].map(sizes);
      const two = (ctx, v, C) => dots(ctx, v, X, w.labels.map(c => (c === w.labels[0] ? 0 : 1)), C);
      return { S, near, list: [
        { t: 'The question', d: 'How far apart are these two clusters? A thin line of points runs between them.', alt: 'Two groups, a thin line of points and the closest pair', tex: 'd(A,B)=\\ ?',
          draw: (ctx, wd, h, C) => { const v = view(wd, h); two(ctx, v, C); seg(ctx, v, X[near.pair[0]], X[near.pair[1]], C.ink, 3); near.pair.forEach(i => ring(ctx, v, X[i], C, 5)); },
          n: [`Closest pair (ringed): ${N(f2(near.d))}. Mean of all pairs: ${N(f2(D('average').d))}. Farthest pair: ${N(f2(D('complete').d))}.`] },
        { t: 'Single', d: 'Only the closest pair counts. The line ties the groups together: <b>chaining</b>.', alt: 'Almost all points in one cluster', tex: '\\min_{a\\in A,\\,b\\in B}\\lVert a-b\\rVert', draw: pic(s), n: [`Two clusters with ${N(S[0][0])} and ${N(S[0][1])} point${S[0][1] === 1 ? '' : 's'}. Match with the true groups: ${N(f2(s.ari))}.`] },
        { t: 'Average', d: 'The mean over all pairs. A few points in between hardly change it.', alt: 'The two groups in two colors', tex: '\\frac{1}{|A|\\,|B|}\\sum_{a,\\,b}\\lVert a-b\\rVert', draw: pic(a), n: [`${N(S[1][0])} and ${N(S[1][1])} points. Match: ${N(f2(a.ari))}.`] },
        { t: 'Ward', d: 'Join the two clusters that raise the inertia least.', alt: 'The two groups in two colors', tex: '\\sqrt{\\frac{2\\,|A|\\,|B|}{|A|+|B|}}\\,\\lVert\\mu_A-\\mu_B\\rVert', draw: pic(w), n: [`${N(S[2][0])} and ${N(S[2][1])} points. Match: ${N(f2(w.ari))}.`] }] };
    },
    real() {
      const D = data('iris'), X = D.X, r = irisK(3), G = groupsOf(r), rank = G.slice().sort((a, b) => a.len - b.len), size = ['Small', 'Medium', 'Large'], odd = X.map((_, i) => i).filter(i => D.y[i] !== G[r.labels[i]].kind), len = D.cm.map(c => c[0]), lo = Math.min(...len), hi = Math.max(...len);
      const i = pickBest(X.length, i => same(1.8 * (len[i] - lo) / (hi - lo) - 0.9, X[i][0], 6), i => Math.abs(len[i] - 5)), scene = f => (ctx, w, h, C) => { f(ctx, view(w, h), C, w); names(ctx, w, h, C); };
      return { i, G, mixed: odd.length, loop: { from: 2, to: 3, ask: 'Do the groups make sense?', back: 'No: change the method or the setting', on: 'yes' }, list: [
        { t: 'Prepare', d: 'Choose measurements that matter, and stretch both to the same range, so neither decides alone.', alt: 'The flowers as gray points', tex: "x'=1.8\\,\\frac{x-\\min}{\\max-\\min}-0.9", draw: scene((ctx, v, C) => { dots(ctx, v, X, null, C, { alpha: 0.6 }); ring(ctx, v, X[i], C); }),
          n: [`Petals are ${N(F(lo, 1))} to ${N(F(hi, 1))} cm long. The ringed flower: ${W(`1.8 · (${F(len[i], 1)} − ${F(lo, 1)}) / (${F(hi, 1)} − ${F(lo, 1)}) − 0.9 = ${f2(X[i][0])}`)}`] },
        { t: 'Pick a setting', d: 'Try several k and compare the mean silhouette (lesson ' + no('choose') + ').', alt: 'The flowers in two clusters', tex: '\\bar s=\\frac1n\\sum_i s_i', draw: scene((ctx, v, C) => dots(ctx, v, X, irisK(2).labels, C)),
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
    lab: s => { const l = s.sn && T.lessons.find(l => (l.scn || []).includes(s.sn)); return l ? l.id : s.m; },   // the lab's settings → which lesson fits them
    lessons: [
      { id: 'start', short: 'Start here', title: 'What clustering does', color: 'slate',
        def: '<b>Clustering</b> means sorting things into groups of similar ones without being told the groups. It is a kind of <b>unsupervised learning</b>: learning from data that has no labels.',
        idea: 'Each point is one thing you measured, such as a flower or a customer, and its position is its measurements. Each method has its own idea of what a group is, so the same points can get different answers.',
        how: ['<b>Settings:</b> choose the data and a method. In Run, <b>Play</b> or <b>Step</b> shows it working, and <b>Reset</b> goes back to the start.', '<b>Picture:</b> every color is one cluster. Click any point.', '<b>Inspector:</b> says why that point is in its cluster, with the numbers.', '<b>Tabs on top:</b> Detective explains one point, Storyteller replays a method, Showdown compares two, and Guess first tests you.'],
        film: () => [[raw('moons'), '<b>The points.</b> No labels, just positions.'], [result('moons', 'kmeans'), '<b>k-means</b> cuts them into two halves around two centers.'], [result('moons', 'dbscan'), '<b>DBSCAN</b> follows the two dense curves.']],
        set: preset('moons', 'kmeans', { view: 'two', mb: 'dbscan', eps: SETS.moons.eps, mp: 5 }),
        watch: 'One set of points, two answers. Points with a ring are where the methods disagree. Click one and read the Inspector.',
        ask: ['Why is there no accuracy score?', () => 'Accuracy compares answers with true labels, and here there are none. Cluster 1 and cluster 2 are only names: swap them and the grouping is the same. The made-up shapes in this lab do know their true groups, so the lab can score a grouping in another way (lesson ' + no('choose') + ').'] },

      { id: 'kmeans', short: 'k-means', title: 'k-means', color: COLOR.kmeans, choose: '<b>k</b>, the number of clusters',
        def: '<b>k-means</b> splits the points into k clusters and tries to keep every point close to the mean of its cluster. You choose the number k.',
        idea: 'Give every cluster a <b>center</b>. A point belongs to the nearest one. Two simple steps, assign and move, take turns until nothing changes.',
        sym: '\\(x_i\\) is point number \\(i\\), \\(c_i\\) its cluster, \\(\\mu_k\\) the center of cluster \\(k\\) and \\(n_k\\) its number of points. The bars \\(\\lVert\\cdot\\rVert\\) mean distance, and arg min means “the k with the smallest value”. \\(J\\) is the <b>inertia</b>: all squared distances to the centers, added up. No step can make it larger.',
        good: 'round groups of similar size; very fast', bad: () => `long or curved groups and outliers (lesson ${no('limits')}), an unlucky start (lesson ${no('unlucky')})`,
        set: preset('blobs', 'kmeans'), run: 'Slow', watch: 'Colors change, then centers move, in turns. The inertia curve below the points never goes up.',
        ask: ['Can other starting centers give another result?', () => 'Yes. k-means stops when it cannot improve, and that may not be the best answer. The next lesson shows how that happens and what to do.'] },

      { id: 'unlucky', scn: ['start'], short: 'Unlucky start', title: 'An unlucky start', color: 'rose',
        def: 'A <b>local minimum</b> is a result that no single step can improve, although a better one exists. k-means can end in one, and where the centers <b>start</b> decides it.',
        idea: 'Eight clear groups, eight centers. If two centers start in the same group, another group has none. Two habits help: <b>spread the starts</b>, and <b>try several</b>.',
        sym: '\\(D(x_i)\\) is the distance from point \\(i\\) to the nearest center chosen so far, and \\(P(x_i)\\) the chance that this point is drawn next. \\(J\\) is the inertia, and \\(J^{(1)}\\) the inertia of the first run.',
        facts: () => { const N100 = once('starts60', () => ['random', 'plusplus'].map(init => A.bestStart(SC('start', 'best').X, 'kmeans', { k: 8, init, reg: REG, ns: 60 }, t => A.startRng(1, 0, 'kmeans', t)).all.filter(v => v < SC('start', 'best').inertia * 1.05).length)); return [['You choose', 'the <b>starting centers</b> (Random or k-means++) and the <b>number of starts</b>'],
          ['How to pick', 'k-means++ and about 10 starts is a good habit. It costs ten times the work, and k-means is fast.'],
          ['In numbers', `Of 60 starts on these points, ${N(N100[0])} random ones and ${N(N100[1])} with k-means++ found all eight groups.`, 'g'],
          ['Watch out', 'The lowest inertia is the best of the runs you made. It does not say that k is right (next lesson).', 'b']]; },
        set: open('start', 'random'), run: 'Slow',
        watch: 'The scenario “Unlucky start” is open. Press Reset, then Play. Then press New seeds a few times: the inertia jumps between a few values. Compare with “Fix: best of 10”.',
        ask: ['Why does k-means not move the spare center to the lonely group?', () => 'A center only moves to the mean of its own points. The lonely group belongs to a center that is already in balance between two groups, and nothing pulls the spare one over. Every small step would make the inertia larger first.'] },

      { id: 'howmany', scn: ['k', 'none'], short: 'How many clusters?', title: 'How many clusters, or none at all?', color: 'gold',
        def: '<b>Choosing k</b> means trying several numbers of clusters and comparing the results. The inertia alone cannot decide, because it falls with every extra center.',
        idea: 'Look for the k where the inertia <b>stops falling fast</b> and the silhouette is <b>highest</b>. And stay suspicious: k-means gives k clusters even when there are no groups.',
        sym: '\\(k\\) is the number of clusters and \\(J\\) the inertia. The <b>silhouette</b> of a point compares the distance to its own cluster with the distance to the next one: near 1 is good, near 0 means between two clusters. The lesson “Is it good, and which method?” near the end works one out.',
        facts: () => { const u = once('flat', () => A.elbow(SC('none', 'km').X, 8, SEED, 3)), E = STEPS.howmany().E, top = a => a.slice(1).reduce((x, y) => (y.sil > x.sil ? y : x)); return [['How to pick k', 'Bend of the inertia, top of the silhouette, and a look at the picture. If they disagree, ask which k is useful for your question.'],
          ['Good sign', `a clear top: here the best mean silhouette is ${N(f2(top(E).sil))}, at k = ${top(E).k}`, 'g'],
          ['Bad sign', `no bend, and a low, flat silhouette: on the points without groups the best is only ${N(f2(top(u).sil))}`, 'b'],
          ['Another check', 'Take a new sample. Real groups stay; accidental pieces move.']]; },
        set: open('k', 'few'),
        watch: 'The scenario “How many clusters?” is open. Click other values of k in the chart below the points. Then open the scenario “No groups at all” and do the same.',
        ask: ['What would the inertia be if every point had its own center?', () => 'Zero: every point would sit on its center. It would be a perfect score and a useless result. That is why the inertia alone cannot choose k.'] },

      { id: 'limits', scn: ['spread', 'outliers', 'long'], short: 'Where k-means fails', title: 'Where k-means goes wrong', color: 'orange',
        def: 'Every method has <b>assumptions</b>, things it takes for granted. k-means assumes round groups of about the same width, and that every point belongs to some group.',
        idea: 'Break an assumption, and k-means still answers with confidence. Three examples, and the two methods of the next lessons that repair them.',
        sym: '\\(\\mu_n\\) and \\(\\mu_w\\) are the centers of the narrow and the wide group in step 1. \\(\\mathcal N\\) is a bell-shaped cloud with its own center \\(\\mu_k\\) and shape \\(\\Sigma_k\\). The match with the true groups is the adjusted Rand index (ARI).',
        facts: () => { const t = SC('outliers', 'three'); return [['How to notice', 'Plot the points with their clusters. A border that cuts through a dense area is a warning.', 'g'],
          ['More clusters?', `For the outliers, k = 3 repairs the two groups (match ${N(f2(t.ari))}). But now the outliers look like a group of their own, and with one more far point you may need k = 4.`],
          ['Scale first', 'Groups can also look long because one measurement has larger numbers. Put all measurements on a similar scale before you start.']]; },
        set: open('spread', 'km'),
        watch: 'The scenario “Unequal spread” is open. Click “Fix: Gaussian mixture” and compare the border. Then try the scenarios “Long groups” and “Outliers”.',
        ask: ['Should outliers simply be deleted?', () => 'Look at them first. An outlier can be a typing error, or the most interesting point of the table, such as a fraud. Marking it as noise keeps it visible without letting it move the clusters.'] },

      { id: 'gmm', short: 'Gaussian mixture', title: 'Gaussian mixture (EM)', color: COLOR.gmm, choose: '<b>K</b>, the number of clouds',
        def: 'A <b>Gaussian mixture</b> describes the data as K bell-shaped clouds (Gaussians) added together, and gives every point a probability for each cloud. The recipe that fits the clouds is called expectation–maximization (EM).',
        idea: 'Every cluster is a <b>soft cloud</b> that can stretch and tilt. A point may belong partly to several clouds.',
        sym: 'A cloud has a weight \\(\\pi_k\\), a center \\(\\mu_k\\) and a shape \\(\\Sigma_k\\) (its spread and tilt); \\(\\mathcal N\\) is its height at the point. \\(\\gamma_{ik}\\) is the <b>responsibility</b>: the share of point \\(i\\) that cloud \\(k\\) claims. The shares of a point add up to 1.',
        good: 'stretched or overlapping groups; gives probabilities', bad: 'curved groups; an unlucky start, so run it several times (Number of starts, Best of 10)',
        set: preset('aniso', 'gmm'), run: 'Medium', watch: 'Three round clouds turn into three long ones. Then press Reset and Step once: points between two clouds are shared. Click one to see its shares.',
        ask: ['What does k-means leave out, compared with this?', () => `The shares and the shapes: in k-means a point belongs to one cluster only, and only the distance to the center counts. On these stretched groups the match with the true groups (1 is perfect) is ${f2(ariOf('aniso', 'gmm'))} here and ${f2(ariOf('aniso', 'kmeans'))} for k-means.`] },

      { id: 'dbscan', short: 'DBSCAN', title: 'DBSCAN', color: COLOR.dbscan, choose: '<b>ε</b>, the radius, and <b>minPts</b>, the crowd size',
        def: '<b>DBSCAN</b> (density-based spatial clustering of applications with noise) builds clusters where many points are packed close together, and calls the lonely points <b>noise</b>.',
        idea: 'A cluster is a <b>crowd</b>, in any shape. It grows from neighbor to neighbor and stops where the crowd ends.',
        sym: '\\(|\\{\\dots\\}|\\) counts the points in the circle, the point itself included. <b>Core</b> points build the cluster. <b>Border</b> points join, but do not pass it on. The rest is <b>noise</b>.',
        good: 'any shape without gaps; finds the number of clusters; marks outliers', bad: () => `groups of different density: one ε cannot fit them all (lesson ${no('radius')})`,
        set: preset('aniso', 'dbscan'), run: 'Medium', watch: 'The cluster spreads from neighbor to neighbor. When it is done, drag the ε line in the chart below the points.',
        ask: ['What if ε is too large, or too small?', () => 'Too large: the circles reach across the gaps and the groups merge into one. Too small: the groups break into pieces and many points become noise.'] },

      { id: 'radius', scn: ['eps', 'dens'], short: 'The radius ε', title: 'The right radius for DBSCAN', color: 'teal',
        def: 'The <b>radius ε</b> decides what counts as close. It is the one setting of DBSCAN that needs care, and a small change can merge or break clusters.',
        idea: 'Measure the usual gap between neighbors, and choose ε a little above it. That works when all groups are <b>equally dense</b>. If they are not, no single radius is right.',
        sym: '\\(d_5(x_i)\\) is the distance from point \\(i\\) to its 5th nearest point, itself included, because minPts is 5. The symbol \\(\\iff\\) means “exactly when”.',
        facts: () => { const g = SC('dens', 'gmm'), l = SC('dens', 'large'); return [['You choose', '<b>ε</b> (and minPts, usually 5 in a plane)'],
          ['How to pick', 'Take the bend of the sorted curve: above the long flat part, below the steep end on the left.'],
          ['Two densities', `Use a method without a radius. A Gaussian mixture with 3 clouds matches the true groups with ${N(f2(g.ari))}; DBSCAN with the large ε reaches ${N(f2(l.ari))}.`, 'g'],
          ['Struggles with', 'tables with many columns: there, all distances become similar, and no radius separates near from far', 'b']]; },
        set: open('eps', 'small'),
        watch: 'The scenario “The radius ε” is open. Drag the ε line in the chart below the points slowly up, and watch the pieces join. Then open “Dense and sparse” and look for one ε that fits all three groups.',
        ask: ['DBSCAN found one large cluster. Does that mean there are no groups?', () => 'Not yet. Lower ε first: the circles may just be too large. If the cluster only crumbles into noise and never splits into clear parts, then there are probably no separate groups.'] },

      { id: 'agglo', short: 'Agglomerative', title: 'Agglomerative clustering', color: COLOR.agglo, choose: 'the <b>linkage</b>, and where to cut (<b>k</b>)',
        def: '<b>Agglomerative clustering</b> works from the bottom up: it starts with every point alone and keeps <b>joining the two closest clusters</b>. It is a kind of hierarchical clustering, which means clusters inside clusters.',
        idea: 'The joins form a tree, the <b>dendrogram</b>. Cut it low for many small clusters, or high for a few large ones.',
        sym: '\\(d(A,B)\\) is the <b>linkage</b>: how far apart two clusters \\(A\\) and \\(B\\) are. Shown here is <b>single</b> linkage, the distance of the closest pair. Complete: the farthest pair. Average: the mean over all pairs. Ward: join the two that raise the inertia least.',
        good: 'groups inside groups; seeing every scale at once', bad: 'large tables (slow); a join is never undone; chains (next lesson)',
        set: preset('moons', 'agglo'), run: 'Medium', watch: 'Small clusters join into larger ones while the tree below grows. Then drag the dashed cut line.',
        ask: ['What does Ward linkage do with the moons?', () => `Ward likes compact, round clusters, so it cuts across the moons. The match with the true groups falls from ${f2(ariOf('moons', 'agglo'))} with single linkage to ${f2(ariOf('moons', 'agglo', { link: 'ward' }))}.`] },

      { id: 'chain', scn: ['chain'], short: 'Linkage and chains', title: 'Linkage, and how chains form', color: 'purple',
        def: 'The <b>linkage</b> is the rule that turns many point-to-point distances into one distance between two clusters. The same points with another linkage can give another tree.',
        idea: 'With <b>single</b> linkage, a few points in a row are a bridge: cluster after cluster is tied on. This is <b>chaining</b>. It ruins compact groups, and it is exactly what rings and moons need.',
        sym: '\\(A\\) and \\(B\\) are two clusters, \\(a\\) and \\(b\\) points in them, \\(|A|\\) is the number of points in \\(A\\), and \\(\\mu_A\\) their mean.',
        facts: () => [['You choose', 'the <b>linkage</b>'],
          ['Compact groups', `Ward or average. Here they match the true groups with ${N(f2(SC('chain', 'ward').ari))} and ${N(f2(SC('chain', 'average').ari))}.`, 'g'],
          ['Rings and curves', `Single, if the space between the groups is empty. On the two rings it reaches ${N(f2(SC('curve', 'single').ari))}.`, 'g'],
          ['Warning sign', 'one huge cluster and a few single points: that is chaining', 'b']],
        set: open('chain', 'single'), run: 'Medium',
        watch: 'The scenario “Linkage and chains” is open. Press Reset, then Play, and watch one cluster swallow the points one by one. Then click “Ward linkage” and compare the two trees.',
        ask: ['Could you save single linkage by asking for more clusters?', () => { const { y, L } = SC('chain', 'single'), c = once('chaincut', () => { for (let k = 2; k <= 30; k++) { const l = A.cutTree(L, k).top, v = A.ari(y, l); if (v > 0.5) return { k, v, tiny: [...new Set(l)].filter(t => l.filter(q => q === t).length <= 5).length }; } return null; }); return c ? `Only late. Up to k = ${c.k - 1} the match stays near 0, because the extra clusters are stray points at the edge. At k = ${c.k} the bridge finally breaks and the match jumps to ${N(f2(c.v))}, but ${c.tiny} of the ${c.k} clusters have five points or fewer.` : 'Not here: even with 30 clusters the extra ones are stray points at the edge.'; }] },

      { id: 'meanshift', scn: ['bw'], short: 'Mean shift', title: 'Mean shift', color: COLOR.meanshift, choose: '<b>h</b>, the width of the window',
        def: '<b>Mean shift</b> finds the places where the points are densest, called peaks, and makes one cluster per peak.',
        idea: 'See the points as a landscape with <b>hills</b> where they are dense. Every point walks uphill, and points that reach the same peak belong together.',
        sym: '\\(z\\) is a walker; the points \\(x_i\\) stay where they are. \\(w_i\\) is the weight of point \\(i\\), and \\(h\\) is the <b>bandwidth</b>. A peak is called a <b>mode</b>.',
        good: 'finding the number of clusters by itself', bad: 'rings and long curves; the answer depends on h',
        set: open('bw', 'good'), run: 'Medium', watch: 'Every point climbs to a peak. The number of peaks is the number of clusters.',
        ask: ['What happens with a smaller h, or a larger one?', () => { const n = h => run('blobs', 'meanshift', { bw: h }).modes.length; return `A narrow window can turn small bumps into hills, and a wide one can melt hills together. On these points h = 0.08 gives ${n(0.08)} clusters, h = 0.2 gives ${n(0.2)} and h = 0.4 gives ${n(0.4)}.`; }] },

      { id: 'spectral', scn: ['curve'], short: 'Spectral', title: 'Spectral clustering', color: COLOR.spectral, choose: '<b>k</b>, and <b>γ</b>, how fast links fade',
        def: '<b>Spectral clustering</b> treats the points as a network of links, and finds the parts of the network that hold together. The name comes from the spectrum, the eigenvalues of a matrix.',
        idea: '<b>Being connected</b> matters more than being near a center. Link the points, redraw them so that strongly linked ones land together, then run k-means on the new picture.',
        sym: '\\(w_{ij}\\) is the link between two different points, and \\(W\\) the table of all links. \\(D\\) (a diagonal table) holds the total link strength of every point, and \\(I\\) has ones on its diagonal. The \\(k\\) <b>eigenvectors</b> \\(u\\) are the ones with the smallest eigenvalues \\(\\lambda\\): think of them as patterns that barely change between linked points. \\(u_i\\) collects their values at point \\(i\\).',
        good: 'rings, moons and other connected shapes', bad: 'large tables (slow); a γ that does not fit',
        set: open('curve', 'spectral'), run: 'Slow', watch: 'The chart below shows the redrawn points: k-means works there, and the colors appear in the plane.',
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
    words: [['cluster', 'a group of points the method puts together'], ['center (centroid)', 'the mean of the points of a cluster'], ['inertia', 'the sum of squared distances from the points to their centers'], ['k-means++', 'a way to pick starting centers that are spread out'], ['local minimum', 'a result that no small step can improve, although a better one exists'], ['elbow', 'the bend where the inertia stops falling fast'], ['converged', 'nothing changes any more, so the method has stopped'], ['half-step', 'half of a k-means round: assign the points, or move the centers'], ['Voronoi cell', 'all places closer to one center than to any other; the shaded regions of k-means'], ['component', 'one cloud of a Gaussian mixture'], ['responsibility', 'the share of a point that one cloud claims'], ['log-likelihood', 'how well the clouds explain the points; higher is better'], ['covariance floor', 'a small number that keeps a cloud from shrinking to a line or a point'], ['core point', 'a point with enough neighbors within ε'], ['ε-disk', 'the circle of radius ε around a point'], ['noise', 'points that belong to no cluster'], ['eigenvector', 'a direction that a table of numbers (a matrix) only stretches; the eigenvalue says how much'], ['affinity', 'the strength of the link between two points'], ['Laplacian', 'the table L that spectral clustering builds from all the links'], ['embedding', 'the redrawn points of spectral clustering'], ['principal components', 'new axes that keep as much of the spread as possible; for tables with many columns'], ['density', 'how closely the points are packed around a place'], ['contingency table', 'a table that counts how many points two groupings share, group by group'], ['linkage', 'the rule for the distance between two clusters'], ['dendrogram', 'the tree of all joins'], ['chaining', 'single linkage ties clusters together along a row of points'], ['mode', 'a peak of the density'], ['kernel', 'the rule that turns a distance into a weight'], ['trajectory', 'the path a walker takes to its peak'], ['silhouette', 'a score from −1 to 1 that needs no true groups'], ['adjusted Rand index (ARI)', 'the match of two groupings; 1 is identical, about 0 is chance'], ['outlier', 'a point far from all others']]
  };
  T.lessons.forEach(l => { l.steps = STEPS[l.id]; l.pick = PICK[l.id]; if (l.table) l.work = SCORE; });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = Object.keys(SETS).flatMap(d => ORDER.map(m => () => run(d, m)))
    .concat(...A.SCENARIOS.map(s => s.variants.map(v => () => SC(s.key, v.key))), () => irisSil(4), ELBOW, [2, 3, 4].map(k => () => BIC(k)), [0.08, 0.15, 0.3, 0.4].map(h => () => peaks(h)), () => run('moons', 'agglo', { link: 'ward' }), Object.keys(PICK).map(k => () => PICK[k]()), Object.keys(STEPS).map(k => () => STEPS[k]()), T.lessons.filter(l => typeof l.facts === 'function').map(l => () => l.facts()), SCORE);
  T._check = { ariOf, silOf, preset, SETS, ORDER, run, STEPS, SCORE, PICK, SC, open };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).cluster = T;
})();
