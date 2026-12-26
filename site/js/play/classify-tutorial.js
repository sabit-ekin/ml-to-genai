/* The tutorial of the Classifier studio: the content only (tutorial.js lays it out). One sample of points (two moons) and one
   place ◆ = (0.15, 0.10), where the lab's explain modes start, go through every lesson, so each method answers the same question.
   Every picture and number is computed here with classify-algo.js from the settings object that the example puts in the lab's link:
   the same points, the same held-out points and the same settings, so the tutorial and the lab agree. */
(function () {
  'use strict';
  const M = window.PGM, A = window.PGA.classify, U = PG.tut, { f, par, same, N, W, rd } = U, once = U.memo();
  const Q = [0.15, 0.1];                       // ◆ of the explain modes (classify.js: st.q)
  const ORDER = ['logreg', 'lda', 'gnb', 'qda', 'knn', 'tree', 'forest', 'ada', 'gboost', 'lin', 'svm'];
  // the lab's default settings (HPDEF in classify-algo.js); 'lin' is the SVM with a straight kernel
  const DEF = Object.assign({ lin: { kernel: 'linear', C: 1, gamma: 4, degree: 3 } }, A.HPDEF);
  const NAME = { logreg: 'Logistic regression', lda: 'LDA', gnb: 'Naive Bayes', qda: 'QDA', knn: 'k-nearest neighbors', tree: 'Decision tree', forest: 'Random forest', ada: 'AdaBoost', gboost: 'Gradient boosting', lin: 'Linear SVM', svm: 'Kernel SVM' };
  const SHAPES = { blobs3: 'Three blobs', moons: 'Two moons', circles: 'Circles', xor: 'XOR' };
  // the link parameters of method m on dataset d; hp = settings that differ from the defaults
  function preset(d, m, hp, more) {
    const o = { d, n: 120, noise: 0.5, seed: 1, hold: 1, view: 'one', m: m === 'lin' ? 'svm' : m };
    for (const [k, v] of Object.entries(Object.assign({}, DEF[m], hp))) o['a_' + k] = v;
    return Object.assign(o, more);
  }

  /* ---------- the runs: always from a link ---------- */
  const data = s => once(['d', s.d, s.n, s.noise, s.seed, s.share].join(), () => {
    const D = A.makeData(s), test = A.splitTest(D.X.length, s.seed, s.hold);
    const all = D.X.map((_, i) => i); return { X: D.X, y: D.y, K: D.k, test, tr: all.filter(i => !test[i]), te: all.filter(i => test[i]) };
  });
  const fit = (s, upTo) => once('f' + JSON.stringify([s, upTo]), () => {
    const D = data(s), p = {}; Object.keys(s).forEach(k => { if (k.startsWith('a_')) p[k.slice(2)] = s[k]; });
    if (p.maxFeatures) p.maxFeatures = +p.maxFeatures;
    if (upTo != null) p.upTo = upTo;
    return A.MODELS[s.m].fit(D.tr.map(i => D.X[i]), D.tr.map(i => D.y[i]), D.K, p);   // the model numbers the training points 0, 1, …: D.tr[i] is the lab's number
  });
  const right = (s, ids, upTo) => { const D = data(s), m = fit(s, upTo); return ids.filter(i => A.predict(m, D.X[i]) === D.y[i]).length; };
  const acc = (s, part, upTo) => once('a' + JSON.stringify([s, part, upTo]), () => right(s, data(s)[part], upTo) / data(s)[part].length);
  const lossOf = (s, upTo) => { const D = data(s); return A.logLoss(fit(s, upTo), D.tr.map(i => D.X[i]), D.tr.map(i => D.y[i])); };
  const pc = v => (100 * v).toFixed(1) + '%', TR = (s, k) => N(pc(acc(s, 'tr', k))), TE = (s, k) => N(pc(acc(s, 'te', k)));
  // the probabilities of a model on R × R places of the plane, for the shading and the boundary
  const grid = (s, R, upTo) => once('g' + JSON.stringify([s, R, upTo]), () => { const m = fit(s, upTo), P = []; for (let j = 0; j < R; j++) for (let i = 0; i < R; i++) P.push(m.proba([-1 + 2 * i / (R - 1), 1 - 2 * j / (R - 1)])); return { R, P }; });
  // where val(p) changes sign: line pieces [x0, y0, x1, y1] in data units
  function edges(g, val) {
    const R = g.R, V = g.P.map(val), at = (i, j) => [-1 + 2 * i / (R - 1), 1 - 2 * j / (R - 1)], out = [], lp = (a, b) => a / (a - b);
    for (let j = 0; j < R - 1; j++) for (let i = 0; i < R - 1; i++) {
      const a = V[j * R + i], b = V[j * R + i + 1], c = V[(j + 1) * R + i + 1], d = V[(j + 1) * R + i], q = [];
      if ((a > 0) !== (b > 0)) q.push(at(i + lp(a, b), j));
      if ((b > 0) !== (c > 0)) q.push(at(i + 1, j + lp(b, c)));
      if ((d > 0) !== (c > 0)) q.push(at(i + lp(d, c), j + 1));
      if ((a > 0) !== (d > 0)) q.push(at(i, j + lp(a, d)));
      for (let k = 0; k + 1 < q.length; k += 2) out.push([...q[k], ...q[k + 1]]);
    }
    return out;
  }
  const border = (s, R, upTo) => once('b' + JSON.stringify([s, R, upTo]), () => { const g = grid(s, R, upTo), K = g.P[0].length; return Array.from({ length: K === 2 ? 1 : K }, (_, c) => edges(g, p => p[c] - Math.max(...p.filter((_, k) => k !== c)))).flat(); });

  /* ---------- drawing ---------- */
  const BOX = { x0: -1, x1: 1, y0: -1, y1: 1 }, view = (w, h) => PG.view(BOX, w, h, { equal: true, pad: 3 });
  // the plane colored as in the lab: more color where the model is more sure
  function shade(ctx, v, g, C) {
    const R = g.R, K = g.P[0].length, off = document.createElement('canvas'), cl = C.cls.map(PG.rgb), sf = PG.rgb(C.surface); off.width = off.height = R;
    const oc = off.getContext('2d'), img = oc.createImageData(R, R);
    g.P.forEach((p, i) => { const a = 0.14 + 0.44 * (Math.max(...p) - 1 / K) / (1 - 1 / K); for (let q = 0; q < 3; q++) img.data[4 * i + q] = sf[q] + (p.reduce((s, z, c) => s + z * cl[c][q], 0) - sf[q]) * a; img.data[4 * i + 3] = 255; });
    oc.putImageData(img, 0, 0);
    const x = v.X(-1), y = v.Y(1), S = v.X(1) - x, cw = S / (R - 1); ctx.save(); ctx.beginPath(); ctx.rect(x, y, S, S); ctx.clip(); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, x - cw / 2, y - cw / 2, R * cw, R * cw); ctx.restore();
  }
  // the pieces joined end to end, so that a dashed line shows its dashes
  function chain(E) {
    const key = p => p[0].toFixed(7) + ',' + p[1].toFixed(7), at = new Map(), used = new Set(), out = [];
    E.forEach((e, i) => [[e[0], e[1]], [e[2], e[3]]].forEach(p => { const k = key(p); if (!at.has(k)) at.set(k, []); at.get(k).push(i); }));
    const grow = p => { const path = []; for (;;) { const i = (at.get(key(p)) || []).find(j => !used.has(j)); if (i == null) return path; used.add(i); const e = E[i], a = [e[0], e[1]]; p = key(a) === key(p) ? [e[2], e[3]] : a; path.push(p); } };
    E.forEach((e, i) => { if (used.has(i)) return; used.add(i); const a = [e[0], e[1]], b = [e[2], e[3]]; out.push(grow(a).reverse().concat([a, b], grow(b))); });
    return out;
  }
  const lines = (ctx, v, E, color, lw, dash) => { ctx.beginPath(); ctx.setLineDash(dash || []); ctx.lineJoin = 'round'; chain(E).forEach(P => P.forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](v.X(p[0]), v.Y(p[1])))); ctx.strokeStyle = color; ctx.lineWidth = lw || 1.8; ctx.stroke(); ctx.setLineDash([]); };
  const map = (ctx, v, s, C, upTo, R) => { shade(ctx, v, grid(s, R || 54, upTo), C); lines(ctx, v, border(s, R || 54, upTo), C.ink, 1.8); };
  // points by their number in the lab; hollow = held out for the test
  function pts(ctx, v, s, ids, C, o) {
    o = o || {}; const D = data(s), r = o.r || Math.max(1.6, v.w / 75);
    ids.forEach(i => { const c = D.y[i], x = v.X(D.X[i][0]), y = v.Y(D.X[i][1]), R = o.size ? o.size(i) : r; ctx.globalAlpha = o.alpha || 1; if (o.hollow) PG.marker(ctx, x, y, R, c, C.surface, C.cls[c], 1.7); else PG.marker(ctx, x, y, R, c, C.cls[c], PG.rgba(C.surface, 0.9), 0.8); }); ctx.globalAlpha = 1;
  }
  const dia = (ctx, v, C, q) => { const x = v.X((q || Q)[0]), y = v.Y((q || Q)[1]), r = 7.5; ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); ctx.fillStyle = C.ink; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.6; ctx.stroke(); };
  const rect = (ctx, v, b, color, lw, dash, fill) => { const x = v.X(b[0]), y = v.Y(b[3]), w = v.X(b[1]) - x, h = v.Y(b[2]) - y; if (fill) { ctx.fillStyle = fill; ctx.fillRect(x, y, w, h); } if (color) { ctx.setLineDash(dash || []); ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.strokeRect(x, y, w, h); ctx.setLineDash([]); } };
  // a small picture for a tile (the kit's tiles take text only): the regions, the boundary, the points, ◆ and perhaps the clouds
  function mini(s, label, clouds) {
    const g = grid(s, 41), D = data(s), R = g.R, X = x => rd(50 + 49 * x, 1), Y = y => rd(50 - 49 * y, 1), hue = ['blue', 'orange', 'teal'], cw = 98 / (R - 1); let h = '';
    for (let j = 0; j < R; j++) for (let i = 0; i < R;) { const c = M.argmax(g.P[j * R + i]); let e = i; while (e < R && M.argmax(g.P[j * R + e]) === c) e++; const x0 = Math.max(1, 1 + (i - 0.5) * cw), x1 = Math.min(99, 1 + (e - 0.5) * cw), y0 = Math.max(1, 1 + (j - 0.5) * cw), y1 = Math.min(99, 1 + (j + 0.5) * cw); h += `<rect x="${rd(x0, 2)}" y="${rd(y0, 2)}" width="${rd(x1 - x0, 2)}" height="${rd(y1 - y0 + 0.15, 2)}" fill="var(--p-${hue[c]})" fill-opacity=".22"/>`; i = e; }
    h += D.tr.map(i => { const x = X(D.X[i][0]), y = Y(D.X[i][1]); return D.y[i] ? `<rect x="${rd(x - 1.3, 1)}" y="${rd(y - 1.3, 1)}" width="2.6" height="2.6" fill="var(--p-orange)"/>` : `<circle cx="${x}" cy="${y}" r="1.5" fill="var(--p-blue)"/>`; }).join('');
    (clouds || []).forEach(([m, S], c) => { const L = M.cholesky(S), p = Array.from({ length: 41 }, (_, t) => { const a = Math.PI * t / 20, u = Math.cos(a), w = Math.sin(a); return `${X(m[0] + 1.5 * L[0][0] * u)} ${Y(m[1] + 1.5 * (L[1][0] * u + L[1][1] * w))}`; }); h += `<path d="M${p.join('L')}Z" fill="none" stroke="var(--p-${hue[c]})" stroke-width="2"/>`; });
    h += `<path d="${border(s, 41).map(e => `M${X(e[0])} ${Y(e[1])}L${X(e[2])} ${Y(e[3])}`).join('')}" stroke="var(--ink)" stroke-width="1.5" fill="none"/><path d="M${X(Q[0])} ${Y(Q[1]) - 4.6}l4.6 4.6-4.6 4.6-4.6-4.6z" fill="var(--ink)" stroke="var(--surface)"/>`;
    return `<svg viewBox="0 0 100 100" width="122" height="122" role="img" aria-label="${label}" style="flex:none;border:1px solid var(--line);border-radius:6px;background:var(--surface)">${h}</svg>`;
  }
  const tile = (s, name, text, clouds) => `<div style="display:flex;flex-wrap:wrap;gap:8px 12px">${mini(s, `The regions of ${name}`, clouds)}<div style="flex:1 1 9.5em">${text}</div></div>`;

  /* ---------- text ---------- */
  const cl = c => `<b style="white-space:nowrap;color:color-mix(in srgb,var(--p-${['blue', 'orange', 'teal'][c]}) 72%,var(--ink))">${['●', '■', '▲'][c]} ${'ABC'[c]}</b>`;
  const at = (p, n) => N(`(${f(p[0], n)}, ${f(p[1], n)})`), as = (p, n) => p.map(v => rd(v, n)), count = (s, c, part) => data(s)[part].filter(i => data(s).y[i] === c).length;
  const S = {   // one link per lesson
    start: preset('moons', 'logreg'), logreg: preset('moons', 'logreg'), knn: preset('moons', 'knn', null, { mx: 'detective' }), bayes: preset('moons', 'gnb', null, { mx: 'detective' }),
    tree: preset('moons', 'tree', { maxDepth: 3 }), boost: preset('moons', 'ada'), svm: preset('moons', 'svm')
  };
  // the versions of a scenario (classify-algo.js), and the link that opens it in the lab
  const SC = (k, i) => Object.assign({ view: 'one' }, A.scenarioSet(A.scenario(k), i)), scn = (k, i) => Object.assign(SC(k, i), { sn: k, sv: A.scenario(k).variants[i].key });
  Object.assign(S.knn, { sn: 'k', sv: 'good' }); Object.assign(S.svm, { sn: 'C', sv: 'good' });
  // the score on 1,000 new points of the same shape, as in the bar above the lab
  const fresh = s => once('N' + [s.d, s.noise, s.seed, s.share].join(), () => A.fresh(s)), onNew = s => once('n' + JSON.stringify(s), () => { const D = data(s), N = fresh(s); return A.scoresOf(fit(s), D.tr.map(i => D.X[i]), D.tr.map(i => D.y[i]), N.X, N.y); }), NW = s => N(pc(onNew(s).test));
  const sweep = k => once('sw' + k, () => { const s = A.scenario(k), D = data(SC(k, 0)), N = fresh(SC(k, 0)); return s.sweep[1].map(x => A.sweepAt(s, x, D.tr.map(i => D.X[i]), D.tr.map(i => D.y[i]), D.K, N)); }), at_ = (k, x) => sweep(k).find(q => q.x === x);
  const LIN = preset('moons', 'lin');

  /* ---------- the charts ---------- */
  const STEPS = {
    start() {
      const s = S.start, D = data(s), m = fit(s), p = m.proba(Q), all = D.X.map((_, i) => i), ok = right(s, D.te), okT = right(s, D.tr), wrong = D.te.filter(i => A.predict(m, D.X[i]) !== D.y[i]);
      return { list: [
        { t: 'Collect', d: 'Points whose class is known.', alt: 'Two moons of labeled points', tex: '(x_1,\\,x_2),\\ y',
          draw: (ctx, w, h, C) => { const v = view(w, h); pts(ctx, v, s, all, C); },
          n: [`${D.X.length} points: ${all.filter(i => !D.y[i]).length} of class ${cl(0)} and ${all.filter(i => D.y[i]).length} of class ${cl(1)}.`, 'The points are made up: two bent shapes plus random noise. Each has two measurements, x₁ (across) and x₂ (up).'] },
        { t: 'Hold out', d: 'Hide some points for a test later.', alt: 'The held-out points are hollow', rule: 'train on the filled points,<br>test on the hollow ones',
          draw: (ctx, w, h, C) => { const v = view(w, h); pts(ctx, v, s, D.tr, C); pts(ctx, v, s, D.te, C, { hollow: true }); },
          n: [`${D.tr.length} training points stay. ${D.te.length} test points are set aside: each point had a 30% chance.`] },
        { t: 'Train', d: 'The method fits a boundary to the training points.', alt: 'The plane in two colors with a straight boundary', rule: 'blue side: say A<br>orange side: say B',
          draw: (ctx, w, h, C) => { const v = view(w, h); map(ctx, v, s, C); pts(ctx, v, s, D.tr, C); },
          n: [`Here it is a straight line, by logistic regression.`, `Right on ${okT} of ${D.tr.length} training points: ${TR(s)}.`] },
        { t: 'Predict', d: 'A new place ◆ gets a class and a probability.', alt: 'The place ◆ near the boundary', tex: 'P(A\\mid x)+P(B\\mid x)=1',
          draw: (ctx, w, h, C) => { const v = view(w, h); map(ctx, v, s, C); dia(ctx, v, C); U.tag(ctx, v, `P(B) = ${f(p[1])}`, Q, C, 10, 16); },
          n: [`◆ is at ${at(Q)}, on the B side.`, `P(B) = ${N(f(p[1]))} and P(A) = ${N(f(p[0]))}: not very sure, because the line is near.`] },
        { t: 'Test', d: 'Ask about the hidden points, and count.', alt: 'The test points, with the wrong ones ringed', tex: '\\text{accuracy}=\\frac{\\text{right}}{\\text{all}}',
          draw: (ctx, w, h, C) => { const v = view(w, h); map(ctx, v, s, C); pts(ctx, v, s, D.te, C, { hollow: true }); wrong.forEach(i => U.ring(ctx, v, D.X[i], C, 7)); },
          n: [`${ok} of ${D.te.length} are right: ${N(`${ok} / ${D.te.length} = ${pc(ok / D.te.length)}`)}. The ${wrong.length} wrong ones are ringed.`] }] };
    },
    logreg() {
      const s = S.logreg, D = data(s), T = fit(s).iters, par1 = k => { const m = fit(s, k); return { w: m.W[0], b: m.b[0], z: m.explain(Q).z[0], p: m.proba(Q)[1] }; }, a = par1(1), e = par1(T), L = Array.from({ length: T + 1 }, (_, k) => lossOf(s, k));
      const sum = (o, n) => rd(o.b, n) + rd(rd(o.w[0], n) * Q[0], n) + rd(rd(o.w[1], n) * Q[1], n), sg = (v, n) => (v < 0 ? `− ${f(-v, n)}` : `+ ${f(v, n)}`);
      const add = (o, n) => W(`${f(o.b, n)} ${sg(o.w[0] * Q[0], n)} ${sg(o.w[1] * Q[1], n)} = ${f(o.z, n)}`);
      const ok = [a, e].every(o => same(sum(o, 3), o.z, 3) && same(o.w[0] * Q[0], rd(o.w[0], 3) * Q[0], 3) && same(M.sigmoid(rd(o.z, 3)), o.p, 3));
      return { ok, loop: { from: 2, to: 4, ask: 'Do the weights still change?', back: 'Yes: do steps 2 to 4 again', on: 'no' }, list: [
        { t: 'Start', d: 'All weights are 0. Every place is a coin toss.', alt: 'The points on a plane without a boundary', tex: 'w_1=w_2=b=0',
          draw: (ctx, w, h, C) => { const v = view(w, h); shade(ctx, v, grid(s, 54, 0), C); pts(ctx, v, s, D.tr, C); dia(ctx, v, C); },
          n: [`P(B) = ${N(f(par1(0).p))} everywhere, also at ◆ ${at(Q)}.`] },
        { t: 'Score', d: 'Add up the weighted measurements.', alt: 'The boundary after one step, with the arrow of the weights', tex: 'z=b+w_1x_1+w_2x_2',
          draw: (ctx, w, h, C) => { const v = view(w, h), q = a.w[0] ** 2 + a.w[1] ** 2, o = [-a.b * a.w[0] / q, -a.b * a.w[1] / q], l = 0.42 / Math.sqrt(q); map(ctx, v, s, C, 1); PG.arrow(ctx, v.X(o[0]), v.Y(o[1]), v.X(o[0] + l * a.w[0]), v.Y(o[1] + l * a.w[1]), { color: C.purple, lw: 3, head: 10 }); U.tag(ctx, v, 'z = 0', [-0.92, -0.22], C, 0, -12); U.tag(ctx, v, 'z > 0', [o[0] + l * a.w[0], o[1] + l * a.w[1]], C, 8, 8); dia(ctx, v, C); },
          n: [`After one round: w₁\u00a0=\u00a0${N(f(a.w[0], 3))}, w₂\u00a0=\u00a0${N(f(a.w[1], 3))}, b\u00a0=\u00a0${N(f(a.b, 3))}.`, `At ◆: z = ${add(a, 3)}`] },
        { t: 'Squash', d: 'The S-shaped sigmoid turns z into a probability.', alt: 'The sigmoid curve with ◆ on it', tex: 'P(B\\mid x)=\\frac{1}{1+e^{-z}}',
          draw: (ctx, w, h, C) => { const v = U.axes(ctx, w, h, C, { x0: -6, x1: 6, y0: 0, y1: 1.08 }, { x: 'score z', y: 'P(B)', xt: [[-4, '−4'], [0, '0'], [4, '4']], yt: [[0, '0'], [0.5, '0.5'], [1, '1']] }); U.seg(ctx, v, [-6, 0.5], [6, 0.5], C.line, 1.4, [4, 4]); U.curve(ctx, v, M.sigmoid, C.blue, 3); U.seg(ctx, v, [a.z, 0], [a.z, a.p], C.ink2, 1.4, [4, 3]); dia(ctx, v, C, [a.z, a.p]); },
          n: [`At ◆: z = ${N(f(a.z, 3))} gives P(B) = ${N(f(a.p, 3))}.`, 'Above 0.5 means class B, the same as z > 0. An exact tie goes to A.'] },
        { t: 'Adjust', d: 'Measure the mistakes on the training points, and change the weights to make them smaller.', alt: 'The log loss falls with every round', tex: '\\begin{gathered}L=-\\frac1n\\sum_i\\ln P(y_i\\mid x_i)\\end{gathered}',
          draw: (ctx, w, h, C) => { const v = U.axes(ctx, w, h, C, { x0: 0, x1: T, y0: 0, y1: 0.75 }, { x: 'round', y: 'log loss L', xt: L.map((_, k) => [k, String(k)]), yt: [[0, '0'], [0.3, '0.3'], [0.6, '0.6']] }); U.line(ctx, v, L.map((q, k) => [k, q]), C.blue, 2.6); U.dots(ctx, v, L.map((q, k) => [k, q]), C.blue, { r: 3.6 }); U.ring(ctx, v, [1, L[1]], C, 7); },
          n: [`This round: L falls from ${N(f(L[0], 3))} to ${N(f(L[1], 3))}. The next: ${N(f(L[2], 3))}.`] },
        { t: 'Done', d: 'The line with the lowest loss plus weight penalty.', alt: 'The final boundary and its shading', tex: 'P(B\\mid x)\\gt 0.5\\ \\Rightarrow\\ B',
          draw: (ctx, w, h, C) => { const v = view(w, h); map(ctx, v, s, C); pts(ctx, v, s, D.tr, C); dia(ctx, v, C); },
          n: [`After ${T} rounds L = ${N(f(L[T], 3))}.`, `At ◆: z = ${add(e, 3)}, so P(B) = ${N(f(e.p, 3))}.`] }] };
    },
    knn() {
      const s = S.knn, D = data(s), m = fit(s), nb = m.neighbors(Q).map(t => ({ i: D.tr[t.i], d: t.d })), k = nb.length, votes = [0, 1].map(c => nb.filter(t => D.y[t.i] === c).length), far = nb[k - 1].d, p = m.proba(Q), win = M.argmax(p);
      const df = i => D.X[i].map((v, j) => rd(Q[j] - rd(v, 2), 2)), good = t => same(Math.hypot(...df(t.i)), t.d, 2), z = nb[U.pickBest(k, r => good(nb[r]) && Math.min(...df(nb[r].i).map(Math.abs)) >= 0.03, r => -nb[r].d)], Z = 0.25;
      return { ok: !!z && same(votes[win] / k, p[win], 2), list: [
        { t: 'Store', d: 'Keep all training points. Nothing to train.', alt: 'The training points and the place ◆', rule: 'the data is the model',
          draw: (ctx, w, h, C) => { const v = view(w, h); pts(ctx, v, s, D.tr, C); dia(ctx, v, C); },
          n: [`${D.tr.length} training points, ${count(s, 0, 'tr')} ${cl(0)} and ${count(s, 1, 'tr')} ${cl(1)}.`, `Which class should ◆ at ${at(Q)} get?`] },
        { t: 'Measure', d: 'Find the distance from ◆ to every training point.', alt: 'Lines from ◆ to the training points', tex: 'd_i=\\sqrt{(x_1-x_{i1})^2+(x_2-x_{i2})^2}',
          draw: (ctx, w, h, C) => { const v = view(w, h); D.tr.forEach(i => U.seg(ctx, v, Q, D.X[i], PG.rgba(C.ink2, 0.28), 0.8)); pts(ctx, v, s, D.tr, C); rect(ctx, v, [Q[0] - Z, Q[0] + Z, Q[1] - Z, Q[1] + Z], C.ink, 2, [5, 4]); dia(ctx, v, C); },
          n: [`To the point <b>a</b> at ${at(D.X[z.i])}:`, W(`√((${f(Q[0])} − ${par(D.X[z.i][0])})² + (${f(Q[1])} − ${par(D.X[z.i][1])})²) = ${f(z.d)}`), 'The dashed square is enlarged in step 3.'] },
        { t: `Take the ${k} nearest`, d: `Here k = ${k}. The rest is ignored.`, alt: 'The nearest points inside a circle, enlarged', tex: 'N_k(x)=\\text{the }k\\text{ nearest points}',
          draw: (ctx, w, h, C) => U.clip(ctx, w, h, () => { const v = PG.view({ x0: Q[0] - Z, x1: Q[0] + Z, y0: Q[1] - Z, y1: Q[1] + Z }, w, h, { equal: true, pad: 3 }); nb.forEach(t => U.seg(ctx, v, Q, D.X[t.i], C.cls[D.y[t.i]], 2.2)); ctx.beginPath(); ctx.arc(v.X(Q[0]), v.Y(Q[1]), far * v.sx, 0, 7); ctx.setLineDash([5, 4]); ctx.strokeStyle = C.purple; ctx.lineWidth = 2; ctx.stroke(); ctx.setLineDash([]); pts(ctx, v, s, D.tr, C, { r: 6 }); U.tag(ctx, v, 'a', D.X[z.i], C, 9, -9); dia(ctx, v, C); }),
          n: [`Their distances: ${W(nb.map(t => f(t.d)).join(', '))}.`, `In the circle: ${votes[0]} ${cl(0)} and ${votes[1]} ${cl(1)}.`] },
        { t: 'Vote', d: 'Every neighbor has one equal vote. The most votes win.', alt: 'The regions of k-nearest neighbors', tex: 'P(c\\mid x)=\\frac{\\text{votes for }c}{k}',
          draw: (ctx, w, h, C) => { const v = view(w, h); map(ctx, v, s, C); pts(ctx, v, s, D.tr, C); dia(ctx, v, C); },
          n: [`P(${'AB'[win]}) = ${N(`${votes[win]} / ${k} = ${f(p[win])}`)}. ◆ gets class ${cl(win)}.`, 'The same question, asked at every place, gives the colored map.'] }] };
    },
    bayes() {
      const s = S.bayes, D = data(s), m = fit(s), e = m.explain(Q), pr = m.prior, H = [0, 1].map(c => e.ll[c].map(Math.exp)), J = e.joint.map(Math.exp), P = e.proba, sd = m.va.map(v => v.map(Math.sqrt)), win = M.argmax(P), r3 = v => rd(v, 3);
      const ok = [0, 1].every(c => same(r3(pr[c]) * r3(H[c][0]) * r3(H[c][1]), J[c], 3) && same(count(s, c, 'tr') / D.tr.length, pr[c], 3) && [0, 1].every(j => { const [mu, sg] = as([m.mu[c][j], sd[c][j]], 4); return same(Math.exp(-((Q[j] - mu) ** 2) / (2 * sg * sg)) / (sg * Math.sqrt(2 * Math.PI)), H[c][j], 3); })) && same(r3(J[win]) / (r3(J[0]) + r3(J[1])), P[win], 3);
      return { ok, list: [
        { t: 'Describe', d: 'Find the mean (×) and the spread of each class, for each measurement.', alt: 'Two bell-shaped clouds, one per class', tex: '\\mu_{c1},\\ \\sigma_{c1},\\ \\mu_{c2},\\ \\sigma_{c2}',
          draw: (ctx, w, h, C) => U.clip(ctx, w, h, () => { const v = view(w, h); pts(ctx, v, s, D.tr, C, { alpha: 0.45 }); [0, 1].forEach(c => { [1, 2].forEach(k => { PG.ellipse(ctx, v, m.mu[c], [[m.va[c][0], 0], [0, m.va[c][1]]], k); ctx.fillStyle = PG.rgba(C.cls[c], 0.1); ctx.fill(); ctx.strokeStyle = C.cls[c]; ctx.lineWidth = k === 1 ? 2.4 : 1.3; ctx.stroke(); }); const x = v.X(m.mu[c][0]), y = v.Y(m.mu[c][1]); ctx.beginPath(); ctx.moveTo(x - 6, y - 6); ctx.lineTo(x + 6, y + 6); ctx.moveTo(x + 6, y - 6); ctx.lineTo(x - 6, y + 6); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.6; ctx.stroke(); }); dia(ctx, v, C); }),
          n: [0, 1].map(c => `${cl(c)}: mean ${at(m.mu[c], 4)}, spread ${at(sd[c], 4)}.`) },
        { t: 'Look up', d: 'How high is each bell curve at ◆? A height is a density, not a probability: it can be above 1.', alt: 'The bell curves of both classes for x₁ and for x₂', tex: 'p(x_j\\mid c)=\\frac{e^{-(x_j-\\mu_{cj})^2/2\\sigma_{cj}^2}}{\\sigma_{cj}\\sqrt{2\\pi}}',
          draw: (ctx, w, h, C) => [0, 1].forEach(j => {
            const y0 = j * h / 2, hh = h / 2, g = c => x => Math.exp(-((x - m.mu[c][j]) ** 2) / (2 * m.va[c][j])) / (sd[c][j] * Math.sqrt(2 * Math.PI)), top = 1.62, b = { x0: -1.25, x1: 1.25, y0: 0, y1: top };
            const v = { X: x => 8 + (x - b.x0) / 2.5 * (w - 16), Y: y => y0 + hh - 20 - y / top * (hh - 28), b };
            U.seg(ctx, v, [-1.25, 0], [1.25, 0], C.ink2, 1.2); [0, 1].forEach(c => { U.curve(ctx, v, g(c), C.cls[c], 2.6, c ? [7, 4] : null); const x = 'AB'[c], X0 = m.mu[c][j]; PG.text(ctx, x, v.X(X0), v.Y(g(c)(X0)) + 14, { C, bold: true, size: 13, align: 'center', color: C.cls[c] }); });
            U.seg(ctx, v, [Q[j], 0], [Q[j], 1.45], C.ink, 1.4, [3, 3]); [0, 1].forEach(c => PG.marker(ctx, v.X(Q[j]), v.Y(H[c][j]), 4.5, c, C.cls[c], C.ink, 1.4)); PG.text(ctx, `◆ ${j ? 'x₂' : 'x₁'} = ${f(Q[j])}`, v.X(Q[j]), y0 + hh - 9, { C, size: 11.5, bold: true, align: 'center' });
          }),
          n: ['x₁', 'x₂'].map((x, j) => `${x} = ${N(f(Q[j]))}: ${cl(0)} ${N(f(H[0][j], 3))}, ${cl(1)} ${N(f(H[1][j], 3))}.`) },
        { t: 'Multiply', d: 'Also count how common each class is (its prior π).', alt: 'The factors and the products as bars', tex: '\\pi_c\\cdot p(x_1\\mid c)\\cdot p(x_2\\mid c)',
          draw: (ctx, w, h, C) => U.hbars(ctx, w, h, C, [0, 1].flatMap(c => [['π', pr[c]], ['p(x₁)', H[c][0]], ['p(x₂)', H[c][1]], ['product', J[c]]].map(([t, q], i) => ({ name: `${'AB'[c]} ${t}`, v: q, text: f(q, 3), color: C.cls[c], on: i === 3 }))), { name: 72, num: 44 }),
          n: [0, 1].map(c => `${cl(c)}: ${W(`${f(pr[c], 3)} × ${f(H[c][0], 3)} × ${f(H[c][1], 3)} = ${f(J[c], 3)}`)}`) },
        { t: 'Share', d: 'Divide by the sum. The larger share wins.', alt: 'The regions of naive Bayes', tex: 'P(c\\mid x)=\\frac{\\text{product of }c}{\\text{sum of all products}}',
          draw: (ctx, w, h, C) => { const v = view(w, h); map(ctx, v, s, C); pts(ctx, v, s, D.tr, C); dia(ctx, v, C); },
          n: [`P(${'AB'[win]}) = ${W(`${f(J[win], 3)} / (${f(J[0], 3)} + ${f(J[1], 3)}) = ${f(P[win], 3)}`)}`, `◆ gets class ${cl(win)}.`] }] };
    },
    tree() {
      const s = S.tree, D = data(s), m = fit(s), t = m.tree, ex = m.explain(Q), path = ex.path, leaf = path[path.length - 1], n = D.tr.length, x = j => ['x₁', 'x₂'][j], B = [-1, 1, -1, 1];
      // the gain of every cut of the first box, along both axes, with the lab's own Gini
      const curve = j => once('cut' + j, () => { const o = D.tr.slice().sort((a, b) => D.X[a][j] - D.X[b][j]), out = []; for (let k = 1; k < o.length; k++) { const a = D.X[o[k - 1]][j], b = D.X[o[k]][j]; if (b - a < 1e-12) continue; const c = q => [0, 1].map(z => q.filter(i => D.y[i] === z).length); out.push([(a + b) / 2, A.gini([count(s, 0, 'tr'), count(s, 1, 'tr')], n) - k / n * A.gini(c(o.slice(0, k)), k) - (n - k) / n * A.gini(c(o.slice(k)), n - k)]); } return out; });
      const best = Math.max(...curve(0).concat(curve(1)).map(q => q[1])), L = t.left, R = t.right, ab = q => `${q.counts[0]} ${cl(0)}, ${q.counts[1]} ${cl(1)}`;
      const ok = same(best, t.gain, 9) && same(rd(t.impurity, 4) - L.n / n * rd(L.impurity, 4) - R.n / n * rd(R.impurity, 4), t.gain, 4) && same(1 - (t.counts[0] / n) ** 2 - (t.counts[1] / n) ** 2, t.impurity, 9);
      const boxes = (ctx, v, C, q, own) => q.rects(B).forEach(({ box, node }) => { const c = M.argmax(node.counts), pure = node.counts[c] / node.n; rect(ctx, v, box, PG.rgba(C.ink, 0.6), 1.3, null, PG.rgba(C.cls[c], 0.08 + 0.32 * (pure - 0.5) * 2)); if (own && node === own) own.box = box; });
      return { ok, loop: { from: 2, to: 3, ask: 'Is a box still mixed, and the depth below the maximum?', back: 'Yes: cut it too', on: 'no' }, list: [
        { t: 'Start', d: 'All training points sit in one mixed box.', alt: 'All points in one box', tex: 'G=1-\\sum_c p_c^2',
          draw: (ctx, w, h, C) => { const v = view(w, h); rect(ctx, v, B, C.ink, 2); pts(ctx, v, s, D.tr, C); dia(ctx, v, C); },
          n: [`${ab(t)} in ${n} points.`, W(`1 − (${t.counts[0]}/${n})² − (${t.counts[1]}/${n})² = ${f(t.impurity, 4)}`)] },
        { t: 'Search', d: 'Try every cut on both axes. Keep the one that lowers the impurity most.', alt: 'The gain of every cut along both axes', tex: '\\begin{gathered}\\Delta=G-\\frac{n_L}{n}G_L-\\frac{n_R}{n}G_R\\end{gathered}',
          draw: (ctx, w, h, C) => { const v = U.axes(ctx, w, h, C, { x0: -1, x1: 1, y0: 0, y1: best * 1.25 }, { x: 'place of the cut', y: 'gain Δ', xt: [[-1, '−1'], [0, '0'], [1, '1']], yt: [[0, '0'], [0.1, '0.1'], [0.2, '0.2']] }); U.line(ctx, v, curve(0), C.purple, 1.8, [5, 3]); U.line(ctx, v, curve(1), C.green, 2.6); U.ring(ctx, v, [t.threshold, t.gain], C, 6); U.tag(ctx, v, 'best', [t.threshold, t.gain], C, 9, -9); U.tag(ctx, v, 'x₂', curve(1).reduce((a, q) => (Math.abs(q[0] - 0.4) < Math.abs(a[0] - 0.4) ? q : a)), C, 9, -2); U.tag(ctx, v, 'x₁', [-0.62, best * 0.55], C, -8, 0); },
          n: [`Best: ${x(t.feature)} at ${N(f(t.threshold, 3))}. Below it ${L.n} points with G = ${N(f(L.impurity, 4))}, above it ${R.n} with ${N(f(R.impurity, 4))}.`, W(`Δ = ${f(t.impurity, 4)} − ${L.n}/${n} · ${f(L.impurity, 4)} − ${R.n}/${n} · ${f(R.impurity, 4)} = ${f(t.gain, 4)}`)] },
        { t: 'Cut', d: 'One box becomes two, each less mixed.', alt: 'The first cut makes two boxes', rule: `${x(t.feature)} ≤ ${f(t.threshold, 3)} ?<br>yes: below, no: above`,
          draw: (ctx, w, h, C) => { const v = view(w, h); boxes(ctx, v, C, fit(s, 1)); U.seg(ctx, v, [-1, t.threshold], [1, t.threshold], C.ink, 3); pts(ctx, v, s, D.tr, C); dia(ctx, v, C); },
          n: [`Below: ${ab(L)}. ◆ is here.`, `Above: ${ab(R)}.`] },
        { t: 'Boxes', d: 'The final boxes are called leaves. Each takes its majority class.', alt: 'The final boxes, with the box of ◆ outlined', tex: 'P(c\\mid x)=\\frac{n_c\\text{ in the box}}{n\\text{ in the box}}',
          draw: (ctx, w, h, C) => { const v = view(w, h); boxes(ctx, v, C, m, leaf); pts(ctx, v, s, D.tr, C); rect(ctx, v, leaf.box, C.ink, 3.2); dia(ctx, v, C); },
          n: [`${m.splits} cuts, ${m.leaves} leaves, depth ${m.depth}.`, `The box of ◆ holds ${ab(leaf)}: P(B) = ${N(`${leaf.counts[1]} / ${leaf.n} = ${f(ex.proba[1])}`)}.`] },
        { t: 'Ask', d: 'To classify a new place, follow the questions down.', alt: 'The tree of questions with the path of ◆', rule: 'yes: go left<br>no: go right',
          draw: (ctx, w, h, C) => {
            let k = 0; const pos = new Map(), put = q => { if (q.left) { put(q.left); put(q.right); pos.set(q, (pos.get(q.left) + pos.get(q.right)) / 2); } else pos.set(q, k++); }; put(t);
            const X = q => 20 + pos.get(q) / (k - 1) * (w - 40), Y = q => 26 + q.depth / m.depth * (h - 66), on = new Set(path);
            const link = q => { if (!q.left) return; [q.left, q.right].forEach(c => { ctx.beginPath(); ctx.moveTo(X(q), Y(q)); ctx.lineTo(X(c), Y(c)); ctx.strokeStyle = on.has(q) && on.has(c) ? C.ink : C.ink2; ctx.lineWidth = on.has(q) && on.has(c) ? 3.4 : 1.1; ctx.stroke(); link(c); }); }; link(t);
            const nodes = q => { if (q.left) { nodes(q.left); nodes(q.right); const s1 = `${x(q.feature)} ≤ ${f(q.threshold, 3)}`; ctx.font = `700 11.5px ${C.font}`; const tw = ctx.measureText(s1).width + 10, bx = Math.max(2, Math.min(w - tw - 2, X(q) - tw / 2)); ctx.fillStyle = C.surface; ctx.fillRect(bx, Y(q) - 10, tw, 20); ctx.strokeStyle = on.has(q) ? C.ink : C.ink2; ctx.lineWidth = on.has(q) ? 2 : 1; ctx.strokeRect(bx, Y(q) - 10, tw, 20); PG.text(ctx, s1, bx + tw / 2, Y(q) + 0.5, { C, bold: true, size: 11.5, align: 'center' }); } else { const c = M.argmax(q.counts); U.node(ctx, X(q), Y(q), 12, 'AB'[c], C.cls[c], C, { on: q === leaf }); } }; nodes(t);
            PG.text(ctx, `◆ ${leaf.counts[0]} A, ${leaf.counts[1]} B`, X(leaf), Y(leaf) + 24, { C, bold: true, size: 11.5, align: 'center' });
          },
          n: path.slice(0, -1).map((q, i) => `${x(q.feature)} = ${N(f(Q[q.feature]))} ≤ ${N(f(q.threshold, 3))}? <b>${path[i + 1] === q.left ? 'Yes' : 'No'}</b>.`).concat(`◆ gets class ${cl(M.argmax(leaf.counts))}.`) }] };
    },
    boost() {
      const s = S.boost, D = data(s), m = fit(s), n = D.tr.length, g = m.stumps[0], w1 = m.stumps[1].w, say = (q, x) => M.argmax(A.leafOf(q.tree, x).pop().counts), bad = D.tr.map((i, k) => k).filter(k => say(g, D.X[D.tr[k]]) !== D.y[D.tr[k]]), nb = bad.length;
      // the followed training point: wrong in the first round, right in the end, away from the border of the picture
      const k0 = bad[U.pickBest(nb, j => { const X = D.X[D.tr[bad[j]]], v = m.votes(X); return Math.max(Math.abs(X[0]), Math.abs(X[1])) < 0.85 && A.predict(m, X) === D.y[D.tr[bad[j]]] && same(rd(v[0], 2) + rd(v[1], 2), v[0] + v[1], 2); }, j => Math.hypot(D.X[D.tr[bad[j]]][0] - 0.3, D.X[D.tr[bad[j]]][1] - 0.1))], id = D.tr[k0], z = D.X[id], y = D.y[id], V = m.votes(z), good = [...Array(n).keys()].find(k => !bad.includes(k));
      const ok = k0 != null && m.votes(as(z, 3)).every((v, c) => same(v, V[c], 2)) && same(nb / n, g.err, 9) && same(Math.log((n - nb) / nb), g.alpha, 6) && same(0.5 / nb, w1[k0], 6) && same(0.5 / (n - nb), w1[good], 6);
      const cut = (ctx, v, C) => { A.treeRects(g.tree, [-1, 1, -1, 1]).forEach(({ box, node }) => rect(ctx, v, box, null, 0, null, PG.rgba(C.cls[M.argmax(node.counts)], 0.18))); U.seg(ctx, v, g.tree.feature ? [-1, g.tree.threshold] : [g.tree.threshold, -1], g.tree.feature ? [1, g.tree.threshold] : [g.tree.threshold, 1], C.ink, 2.4); };
      return { ok, id, loop: { from: 2, to: 3, ask: 'Are there rounds left?', back: 'Yes: fit the next stump to the new weights', on: 'no' }, list: [
        { t: 'Start', d: 'Every training point weighs the same.', alt: 'All points at the same size', tex: 'w_i=\\frac1n',
          draw: (ctx, w, h, C) => { const v = view(w, h); pts(ctx, v, s, D.tr, C); U.ring(ctx, v, z, C, 9); },
          n: [`${N(`1 / ${n} = ${f(1 / n, 3)}`)} each.`, `Follow the ringed ${cl(y)} at ${at(z, 3)}.`] },
        { t: 'Fit a stump', d: 'A stump is a tree with one cut. ε is the weight of the points it gets wrong.', alt: 'One cut, with the wrong points ringed', tex: '\\varepsilon=\\sum_{i\\ \\text{wrong}}w_i',
          draw: (ctx, w, h, C) => { const v = view(w, h); cut(ctx, v, C); pts(ctx, v, s, D.tr, C); bad.forEach(k => { const q = D.X[D.tr[k]]; ctx.beginPath(); ctx.arc(v.X(q[0]), v.Y(q[1]), 5.8, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4; ctx.stroke(); }); U.ring(ctx, v, z, C, 9); },
          n: [`Round 1 cuts ${['x₁', 'x₂'][g.tree.feature]} at ${N(f(g.tree.threshold, 3))}. ${nb} of ${n} points are wrong. Our ringed point is one of them.`, N(`ε = ${nb} / ${n} = ${f(g.err, 3)}`)] },
        { t: 'Reweigh', d: 'The stump gets a say α. The points it got wrong become heavier.', alt: 'The wrong points are now drawn larger', tex: '\\begin{gathered}\\alpha=\\eta\\,\\ln\\frac{1-\\varepsilon}{\\varepsilon}\\\\ w_i\\leftarrow w_i\\,e^{\\alpha}\\ \\text{if wrong}\\end{gathered}',
          draw: (ctx, w, h, C) => { const v = view(w, h), of = new Map(D.tr.map((i, k) => [i, w1[k]])), r0 = Math.max(1.6, v.w / 75); pts(ctx, v, s, D.tr, C, { size: i => r0 * Math.sqrt(of.get(i) * n), alpha: 0.85 }); U.ring(ctx, v, z, C, 9); },
          n: [`With η = 1: ${N(`α = ln(${n - nb} / ${nb}) = ${f(g.alpha, 3)}`)}.`, `This α always gives the wrong points half of the total weight: ${N(`0.5 / ${nb} = ${f(w1[k0], 3)}`)} each. Our ringed point is one of them. The others: ${N(`0.5 / ${n - nb} = ${f(w1[good], 3)}`)}.`] },
        { t: 'Vote', d: 'All stumps vote, each with its own say.', alt: 'The final regions of AdaBoost', tex: 'v_c=\\sum_{m\\ \\text{says}\\ c}\\alpha_m',
          draw: (ctx, w, h, C) => { const v = view(w, h); map(ctx, v, s, C, null, 100); pts(ctx, v, s, D.tr, C); U.ring(ctx, v, z, C, 9); },
          n: [`After ${m.stumps.length} rounds, at our point: ${cl(0)} ${N(f(V[0]))}, ${cl(1)} ${N(f(V[1]))}. It is right now.`, `Training accuracy: ${TR(s, 1)} with one stump, ${TR(s)} with all.`] }] };
    },
    svm() {
      const s = S.svm, D = data(s), m = fit(s), e = m.explain(Q).pairs[0], sv = m.pairs[0].sv, cap = sv.filter(t => t.bound).length, up = e.terms.filter(t => t.contrib > 0).reduce((a, t) => a + t.contrib, 0), dn = e.terms.filter(t => t.contrib < 0).reduce((a, t) => a + t.contrib, 0), win = e.f > 0 ? 1 : 0, gm = s.a_gamma;
      const lm = fit(LIN).pairs[0], w = [0, 1].map(j => lm.sv.reduce((q, t) => q + t.coef * D.X[D.tr[t.i]][j], 0)), wide = 2 / Math.hypot(...w), okL = right(LIN, D.tr);
      // one support vector to follow in step 2: at a middle distance, with rounded numbers that check
      const far = t => Math.hypot(...D.X[D.tr[t.i]].map((q, j) => q - Q[j])), K = t => Math.exp(-gm * far(t) ** 2), a = sv[U.pickBest(sv.length, i => same(Math.exp(-gm * rd(far(sv[i]), 2) ** 2), K(sv[i]), 2), i => Math.abs(far(sv[i]) - 0.42))], ax = D.X[D.tr[a.i]];
      const val = p => 0.5 * Math.log(p[1] / p[0]), street = L => [-1, 1].map(q => once('st' + L.m + L.a_kernel + q, () => edges(grid(L, 54), p => val(p) - q))).flat();   // the lab shades σ(2f), so f = ½ ln(p/(1 − p))
      const road = (ctx, v, C, L) => { lines(ctx, v, border(L, 54), C.ink, 2.4); lines(ctx, v, street(L), C.ink, 1.5, [5, 4]); };
      return { ok: same(rd(e.bias, 3) + rd(up, 3) + rd(dn, 3), e.f, 3) && !!a && same(Math.hypot(...as(ax, 3).map((q, j) => q - Q[j])), far(a), 2), a, wide, loop: null, list: [
        { t: 'Wide street', d: 'Find a line with a wide street around it, and pay a price for every point in the street or on the wrong side.', alt: 'A straight boundary with a dashed street', tex: '\\begin{gathered}f(x)=w_1x_1+w_2x_2+b\\\\ \\text{street: }-1\\lt f\\lt 1\\end{gathered}',
          draw: (ctx, W0, h, C) => { const v = view(W0, h); road(ctx, v, C, LIN); pts(ctx, v, s, D.tr, C); dia(ctx, v, C); },
          n: [`A straight street is ${N(f(wide))} wide here. The moons do not fit it, so many points pay. The setting C is the price.`, `Right on ${okL} of ${D.tr.length} training points.`] },
        { t: 'Similarity', d: 'To let the street bend, compare places with a kernel K: 1 for the same place, near 0 far away.', alt: 'The similarity to one training point fades with distance', tex: 'K(x_i,x)=e^{-\\gamma\\lVert x_i-x\\rVert^2}',
          draw: (ctx, W0, h, C) => { const v = view(W0, h), q = PG.rgb(C.cls[D.y[D.tr[a.i]]]); PG.field(ctx, v, (x, y) => [q[0], q[1], q[2], 170 * Math.exp(-gm * ((x - ax[0]) ** 2 + (y - ax[1]) ** 2))], { res: 4 }); pts(ctx, v, s, D.tr, C, { alpha: 0.4 }); U.seg(ctx, v, ax, Q, C.ink, 2, [5, 4]); pts(ctx, v, s, [D.tr[a.i]], C, { r: 6 }); U.tag(ctx, v, 'a', ax, C, 9, -9); dia(ctx, v, C); },
          n: [`From <b>a</b> at ${at(ax, 3)} to ◆ the distance is ${N(f(far(a)))}.`, `With γ = ${gm}: ${N(`K = e^(−${gm} · ${f(far(a))}²) = ${f(K(a))}`)}.`] },
        { t: 'Support vectors', d: 'Training gives each point a weight α. Points well outside the street get 0.', alt: 'The curved street, with the support vectors ringed', tex: '0\\le\\alpha_i\\le C',
          draw: (ctx, W0, h, C) => { const v = view(W0, h); road(ctx, v, C, s); pts(ctx, v, s, D.tr, C, { alpha: 0.9 }); sv.forEach(t => { const q = D.X[D.tr[t.i]]; ctx.beginPath(); ctx.arc(v.X(q[0]), v.Y(q[1]), 6, 0, 7); ctx.setLineDash(t.bound ? [2, 2] : []); ctx.strokeStyle = t.bound ? C.rose : C.ink; ctx.lineWidth = 1.6; ctx.stroke(); ctx.setLineDash([]); }); },
          n: [`${sv.length} of ${D.tr.length} points have α above 0: the ringed <b>support vectors</b>. The others could be erased.`, `${cap} of them (dashed rings) are at the cap α = C = ${s.a_C}: in the street or on the wrong side.`] },
        { t: 'Decide', d: 'Add up the support vectors, each weighted by α and similarity.', alt: 'The final regions, with lines from ◆ to its strongest support vectors', tex: 'f(x)=b+\\sum_i\\alpha_i\\,y_i\\,K(x_i,x)',
          draw: (ctx, W0, h, C) => { const v = view(W0, h); map(ctx, v, s, C); pts(ctx, v, s, D.tr, C); e.terms.slice(0, 6).forEach(t => U.seg(ctx, v, Q, D.X[D.tr[t.i]], C.cls[t.contrib > 0 ? 1 : 0], 2)); dia(ctx, v, C); },
          n: [`At ◆ the ${cl(1)} vectors add ${N(f(up, 3))}, the ${cl(0)} vectors ${N(f(dn, 3))}, and b = ${N(f(e.bias, 3))}.`, `${W(`f = ${f(e.bias, 3)} + ${f(up, 3)} − ${f(-dn, 3)} = ${f(e.f, 3)}`)}, ${win ? 'above' : 'below'} 0: class ${cl(win)}.`] }] };
    }
  };

  /* ---------- how to pick, and the variants ---------- */
  const mo = (m, hp) => preset('moons', m, hp), cov = m => (m.va ? m.va.map(v => [[v[0], 0], [0, v[1]]]) : m.kind === 'lda' ? m.mu.map(() => m.Sigma) : m.Sigma), clouds = s => { const m = fit(s); return m.mu.map((q, c) => [q, cov(m)[c]]); };
  // the test log loss of gradient boosting after every round (the lab shows the log loss of the training points only)
  const BOOST = () => once('boost', () => { const s = mo('gboost', { rounds: 150 }), D = data(s), m = fit(s), T = [1, 5, 10, 20, 40, 80, 150]; return T.map(k => [k, -D.te.reduce((a, i) => { const p = M.sigmoid(m.score(D.X[i], k)[0]); return a + Math.log(D.y[i] ? p : 1 - p); }, 0) / D.te.length]); });
  const PICK = {
    logreg: () => { const a = mo('logreg', { degree: 6 }), b = mo('logreg', { degree: 6, lambda: 0.00001 }); return `Start with degree 1, a straight line: ${TE(S.logreg)} on the test points here. If the training accuracy is poor too, raise the degree so the line can bend. A large λ holds the bending back: degree 6 gives ${TE(a)} with λ = 0.001 and ${TE(b)} with λ = 0.00001.`; },
    knn: () => `Try several and compare them on points that were not used for training. On the test points here, k = 1 gives ${TE(mo('knn', { k: 1 }))}, k = 7 gives ${TE(mo('knn'))} and k = 41 gives ${TE(mo('knn', { k: 41 }))}. Too small copies the noise (<b>overfitting</b>); too large smooths the moons away (<b>underfitting</b>).`,
    tree: () => { const a = mo('tree', { maxDepth: 1 }), b = mo('tree', { maxDepth: 3 }), c = mo('tree', { maxDepth: 12 }); return `Take the smallest depth that does well on points the tree has not seen. Training and test here: ${TR(a)} and ${TE(a)} at depth 1, ${TR(b)} and ${TE(b)} at depth 3, ${TR(c)} and ${TE(c)} without a real limit (depth 12). The lab’s default, depth 4, gets ${TE(mo('tree'))} in the test.`; },
    svm: () => { const a = mo('svm'), b = mo('svm', { C: 10 }), c = mo('svm', { gamma: 100 }); return `Try values ten times apart, for example C = 1, 10, 100. Test accuracy here with γ = 4: ${TE(a)} for C = 1 and ${TE(b)} for C = 10. With C = 1 and γ = 100, each point mostly sees its nearest neighbors: ${fit(c).pairs[0].sv.length} support vectors, ${TR(c)} in training, ${TE(c)} in the test.`; }
  };
  const best = d => Math.max(...ORDER.map(m => acc(preset(d, m), 'te')));


  /* ---------- the pictures of the scenario lessons ---------- */
  const seen = (s, o) => (ctx, w, h, C) => { o = o || {}; const v = view(w, h); if (o.plain) { ctx.strokeStyle = C.line; ctx.strokeRect(v.X(-1), v.Y(1), v.X(1) - v.X(-1), v.Y(-1) - v.Y(1)); } else map(ctx, v, s, C, null, o.R || 80); pts(ctx, v, s, data(s).tr, C, { alpha: o.alpha, r: o.r }); if (o.more) o.more(ctx, v, C); };
  // the seven neighbors of a place, and the line that encloses all places as near as the last one
  const near = (s, q) => (ctx, v, C) => { const m = fit(s), D = data(s), nb = m.neighbors(q), far = nb[nb.length - 1].d; ctx.save(); ctx.beginPath(); ctx.rect(v.X(-1), v.Y(1), v.X(1) - v.X(-1), v.Y(-1) - v.Y(1)); ctx.clip(); ctx.beginPath(); ctx.ellipse(v.X(q[0]), v.Y(q[1]), far / m.unit[0] * v.sx, far / m.unit[1] * v.sy, 0, 0, 7); ctx.fillStyle = PG.rgba(C.purple, 0.16); ctx.fill(); ctx.strokeStyle = C.purple; ctx.lineWidth = 2.2; ctx.stroke(); ctx.restore(); nb.forEach(t => U.ring(ctx, v, D.X[D.tr[t.i]], C, 6)); dia(ctx, v, C, q); };
  const cloudsOn = s => (ctx, v, C) => { ctx.save(); ctx.beginPath(); ctx.rect(v.X(-1), v.Y(1), v.X(1) - v.X(-1), v.Y(-1) - v.Y(1)); ctx.clip(); clouds(s).forEach(([m, Z], c) => [1, 2].forEach(k => { PG.ellipse(ctx, v, m, Z, k); ctx.strokeStyle = C.cls[c]; ctx.lineWidth = k === 1 ? 3 : 1.6; ctx.stroke(); })); ctx.restore(); };
  // training (dashed) and new points (solid) along the setting of a scenario
  const curve2 = (k, o) => (ctx, w, h, C) => { const S_ = sweep(k), u = o.log ? Math.log : x => x, v = U.axes(ctx, w, h, C, { x0: u(S_[0].x), x1: u(S_[S_.length - 1].x), y0: o.y0, y1: o.y1 }, { x: o.x, y: o.y, xt: o.xt.map(x => [u(x), String(x)]), yt: o.yt }); U.line(ctx, v, S_.map(q => [u(q.x), q[o.tr]]), C.ink2, 2, [5, 4]); U.line(ctx, v, S_.map(q => [u(q.x), q[o.te]]), C.rose, 2.8); U.tag(ctx, v, 'training', [u(o.a[0]), o.a[1]], C, 0, 0); U.tag(ctx, v, 'new points', [u(o.b[0]), o.b[1]], C, 0, 0); };
  // the ring in the plane of the squares: there a straight line does it (the same logistic regression, on x₁² and x₂²)
  const SQ = () => once('sq', () => { const s = SC('line', 0), D = data(s), N = fresh(s), q = p => p.map(v => v * v), m = A.MODELS.logreg.fit(D.tr.map(i => q(D.X[i])), D.tr.map(i => D.y[i]), 2, { degree: 1, lambda: 0.001 }); return { m, acc: A.accuracy(m, N.X.map(q), N.y) }; });
  const squares = (ctx, w, h, C) => { const s = SC('line', 0), D = data(s), { m } = SQ(), v = U.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: 0, y1: 1 }, { x: 'x₁ squared', y: 'x₂ squared', xt: [[0, '0'], [0.5, '0.5'], [1, '1']], yt: [[0, '0'], [0.5, '0.5'], [1, '1']] }), y = x => -(m.b[0] + m.W[0][0] * x) / m.W[0][1], x1 = -m.b[0] / m.W[0][0]; D.tr.forEach(i => PG.marker(ctx, v.X(D.X[i][0] ** 2), v.Y(D.X[i][1] ** 2), 3.2, D.y[i], C.cls[D.y[i]], PG.rgba(C.surface, 0.9), 0.8)); U.seg(ctx, v, [0, y(0)], [x1, 0], C.ink, 2.6); };
  // the place of the units lesson: k-NN is right with standardized numbers and wrong with x₁ × 10
  const UQ = () => once('uq', () => { const a = fit(SC('unit', 0)), b = fit(SC('unit', 1)); let best = null; for (let i = -14; i <= 14; i++) for (let j = -14; j <= 14; j++) { const q = [i / 20, j / 20], r = Math.hypot(...q), pa = a.proba(q), pb = b.proba(q), d = Math.min(pa[1], pb[0]); if (r > 0.6 && r < 0.75 && (!best || d > best.d + 1e-9)) best = { q, d, pa, pb }; } return best; });
  const RB = (ctx, w, h, C) => { const a = onNew(SC('rare', 0)), b = onNew(SC('rare', 1)); U.hbars(ctx, w, h, C, [['all, 1', a.test, 'blue'], ['all, 2', b.test, 'orange'], ['A, 1', a.foundA / a.nA, 'blue'], ['A, 2', b.foundA / b.nA, 'orange'], ['B, 1', a.foundB / a.nB, 'blue'], ['B, 2', b.foundB / b.nB, 'orange']].map(([name, v, c]) => ({ name, v, text: pc(v), color: C[c] })), { name: 40, num: 46 }); };
  const corr = Z => Z[0][1] / Math.sqrt(Z[0][0] * Z[1][1]);

  /* ---------- the worked examples of the scenario lessons ---------- */
  const htab = (head, rows) => `<table style="width:100%;border-collapse:collapse;font:600 13px/1.5 var(--ui);text-align:center">${[head].concat(rows).map((r, i) => `<tr>${r.map((c, j) => `<${i && j ? 'td' : 'th'} style="padding:6px 4px;border-bottom:1px solid var(--line)">${c}</${i && j ? 'td' : 'th'}>`).join('')}</tr>`).join('')}</table>`;
  const WORK = {
    // the score of degree 2 at a place in the ring and in the middle
    bend: () => {
      const s = SC('line', 1), m = fit(s), P = [[0, 0.1], [0.6, 0.6]], E = P.map(p => m.explain(p)), names = ['x₁', 'x₂', 'x₁²', 'x₁x₂', 'x₂²'], w = m.W[0];
      const ok = m.names.length === 5, z = (p, e) => W(`${f(m.b[0])} ${e.terms[0].map(t => (rd(t, 2) < 0 ? `− ${f(-t)}` : `+ ${f(Math.abs(t))}`)).join(' ')} ≈ ${f(e.z[0])}`);
      return { ok, alt: 'The closed boundary with one place inside and one outside', intro: 'What does the method do with the squares? It still adds up, now with five measurements:',
        draw: seen(s, { alpha: 0.45, more: (ctx, v, C) => P.forEach((p, i) => { dia(ctx, v, C, p); U.tag(ctx, v, 'ab'[i], p, C, 11, -9); }) }),
        steps: [`The weights after training: ${names.map((n, j) => `${n}: ${N(f(w[j]))}`).join(', ')}. The bias is ${N(f(m.b[0]))}. The squares have the large negative weights: far from the center means “not B”.`,
          `Place a at ${at(P[0])}: z = ${z(P[0], E[0])}, so P(B) = ${N(f(E[0].proba[1], 3))}.`, `Place b at ${at(P[1])}: z = ${z(P[1], E[1])}, so P(B) = ${N(f(E[1].proba[1], 3))}.`],
        so: 'The sum is the same as before. Only the list of measurements is longer.' };
    },
    unit: () => {
      const { q } = UQ(), s = SC('unit', 1), D = data(s), a = D.tr.map(i => ({ i, d: D.X[i].map((v, j) => v - q[j]) })), side = a.filter(t => Math.abs(t.d[1]) < 0.08 && Math.abs(t.d[0]) > 0.2).sort((x, y) => Math.abs(x.d[0]) - Math.abs(y.d[0]))[0], up = a.filter(t => Math.abs(t.d[0]) < 0.06 && Math.abs(t.d[1]) > 0.3).sort((x, y) => Math.abs(x.d[1]) - Math.abs(y.d[1]))[0];
      const dist = (t, u) => W(`√((${u === 1 ? '' : u + ' · '}${f(Math.abs(t.d[0]), 3)})² + ${f(Math.abs(t.d[1]), 3)}²) = ${f(Math.hypot(u * t.d[0], t.d[1]), 3)}`), d = (t, u) => Math.hypot(u * t.d[0], t.d[1]);
      return { ok: d(side, 1) < d(up, 1) && d(side, 10) > d(up, 10), alt: 'The place ◆ with one point beside it and one point above or below it', intro: 'Two training points, one beside ◆ and one above or below it. Which one is nearer?',
        draw: seen(s, { plain: true, alpha: 0.35, more: (ctx, v, C) => { [[side, 'a'], [up, 'b']].forEach(([t, n]) => { U.seg(ctx, v, q, D.X[t.i], C.purple, 2.4); U.ring(ctx, v, D.X[t.i], C, 7); U.tag(ctx, v, n, D.X[t.i], C, 10, -9); }); dia(ctx, v, C, q); } }),
        steps: [`Same scale. To a: ${dist(side, 1)}. To b: ${dist(up, 1)}. Point a is nearer.`, `x₁ × 10. To a: ${dist(side, 10)}. To b: ${dist(up, 10)}. Now b is nearer.`],
        so: 'Nothing moved. Only the unit of one measurement changed, and with it the order of the neighbors.' };
    },
    tilt: () => {
      const p = [0.5, 0.5], g = SC('clouds', 0), q = SC('clouds', 2), h = s => { const m = fit(s), D = data(s), c = clouds(s); return c.map(([mu, Z], k) => { const det = Z[0][0] * Z[1][1] - Z[0][1] ** 2, a = p[0] - mu[0], b = p[1] - mu[1]; return Math.exp(-(Z[1][1] * a * a - 2 * Z[0][1] * a * b + Z[0][0] * b * b) / (2 * det)) / (2 * Math.PI * Math.sqrt(det)) * count(s, k, 'tr') / D.tr.length; }); };
      const G = h(g), Q2 = h(q), share = v => v[1] / (v[0] + v[1]), pg = fit(g).proba(p)[1], pq = fit(q).proba(p)[1];
      const line = v => W(`${f(v[1], 3)} / (${f(v[0], 3)} + ${f(v[1], 3)}) ≈ ${f(share(v))}`);
      return { ok: same(share(G), pg, 2) && same(share(Q2), pq, 2), alt: 'The tilted clouds with a place in the upper right corner', intro: `How sure is each method at the place ${at(p)}, in the upper right corner? Multiply the height of each cloud there by the share of its class, then compare:`,
        draw: seen(q, { alpha: 0.4, more: (ctx, v, C) => { cloudsOn(q)(ctx, v, C); dia(ctx, v, C, p); } }),
        steps: [`Naive Bayes: ${N(f(G[0], 3))} for ${cl(0)} and ${N(f(G[1], 3))} for ${cl(1)}. P(B) = ${line(G)}.`, `QDA: ${N(f(Q2[0], 3))} for ${cl(0)} and ${N(f(Q2[1], 3))} for ${cl(1)}. P(B) = ${line(Q2)}.`],
        so: 'Round clouds on top of each other say “I do not know”. Tilted clouds give a clear answer.' };
    },
    fit: () => {
      const s = SC('tree', 0), m = fit(s), D = data(s), Z = fresh(s), leafs = [], go = n => { if (n.left) { go(n.left); go(n.right); } else leafs.push(n); }; go(m.tree);
      const small = new Set(leafs.filter(n => n.n <= 2)), T_ = { in: [0, 0], out: [0, 0] }; Z.X.forEach((x, i) => { const n = m.explain(x).path.pop(), k = small.has(n) ? 'in' : 'out'; T_[k][1]++; if (M.argmax(n.counts) === Z.y[i]) T_[k][0]++; });
      const line = k => W(`${T_[k][0]} of ${T_[k][1]} = ${pc(T_[k][0] / T_[k][1])}`);
      return { ok: T_.in[0] / T_.in[1] < T_.out[0] / T_.out[1], alt: 'The deep tree with its smallest boxes outlined', intro: `The tree of depth 12 has ${leafs.length} boxes. How good are its smallest ones, built around one or two training points?`,
        draw: seen(s, { alpha: 0.5, more: (ctx, v, C) => m.rects([-1, 1, -1, 1]).forEach(({ box, node }) => { if (small.has(node)) rect(ctx, v, box, C.ink, 2.6); }) }),
        steps: [`${small.size} of the ${leafs.length} boxes hold only one or two training points (outlined).`, `New points that fall into them: ${line('in')} right.`, `New points in the other boxes: ${line('out')} right.`],
        so: 'The private boxes help the training accuracy and nothing else. A smaller depth never makes them.' };
    },
    rare: () => {
      const T2 = [0, 1].map(i => { const r = onNew(SC('rare', i)); return { hit: r.foundB, miss: r.nB - r.foundB, fa: r.nA - r.foundA, ok: r.foundA }; }), b = T2[1], a = T2[0];
      return { ok: b.hit + b.miss === a.hit + a.miss, alt: 'A table of true and predicted classes', intro: `Count all four cases on the new points. The table shows version 2, balanced weights:`,
        draw: htab(['', 'says A', 'says B'], [[`true ${cl(0)}`, b.ok, b.fa], [`true ${cl(1)}`, b.miss, b.hit]]),
        steps: [`Found, or <b>recall</b>: of the true B, how many does it call B? ${W(`${b.hit} / (${b.hit} + ${b.miss}) = ${pc(b.hit / (b.hit + b.miss))}`)}. With equal weights: ${W(`${a.hit} / (${a.hit} + ${a.miss}) = ${pc(a.hit / (a.hit + a.miss))}`)}.`,
          `Trust, or <b>precision</b>: of the points it calls B, how many are B? ${W(`${b.hit} / (${b.hit} + ${b.fa}) = ${pc(b.hit / (b.hit + b.fa))}`)}. With equal weights: ${W(`${a.hit} / (${a.hit} + ${a.fa}) = ${pc(a.hit / (a.hit + a.fa))}`)}.`],
        so: 'You trade one for the other. Which side matters more depends on what a missed case costs.' };
    }
  };

  /* ---------- the lessons ---------- */
  const LESSON = { logreg: 'logreg', knn: 'knn', gnb: 'bayes', lda: 'bayes', qda: 'bayes', tree: 'tree', forest: 'boost', ada: 'boost', gboost: 'boost', svm: 'svm' };
  const T = {
    title: 'Classification, from zero',
    lead: 'Ten methods, one set of points and one question: which class belongs at the place ◆? The pictures are real runs, and every button opens the same run in the lab above.',
    lab: s => { const l = s.sn && T.lessons.find(q => (q.scn || []).includes(s.sn)); return l ? l.id : s.view === 'all' ? 'choose' : LESSON[s.m] || null; },
    lessons: [
      { id: 'start', short: 'Start here', title: 'What a classifier does', color: 'slate', steps: STEPS.start,
        def: '<b>Classification</b> means learning from examples with known classes how to give new things a class. It is a kind of <b>supervised learning</b>: learning from data that has the answers.',
        idea: 'Each point is one thing you measured, such as a flower or a part from a machine, and its class is what it is. The method (the <b>model</b>) divides the whole plane between the classes. The line between them is the <b>decision boundary</b>.',
        sym: '\\(x=(x_1,x_2)\\) is a point and \\(y\\) its class. \\(P(B\\mid x)\\) is read “the probability of class B, given the place \\(x\\)”.',
        how: ['<b>Left:</b> choose the data and a model. In the Run box, press <b>Reset</b>, then <b>Train</b> or <b>Step</b>, to watch it learn. The tiles below show the accuracy.', '<b>Picture:</b> stronger color means more sure. Hollow points are held out. A dark outline marks a training point the model gets wrong.', '<b>Inspector:</b> click a point or an empty place, and it explains the prediction with the numbers. Drag a point to move it.', '<b>Scenarios:</b> the bar above the lab opens ready-made cases, such as an overfitted tree, with versions to compare. Each version is also scored on 1,000 new points.', '<b>Tabs on top:</b> Detective explains the place ◆, Storyteller replays it, Explorer maps the methods, Showdown compares two, Guess first tests you.'],
        set: S.start, watch: 'The line of step 3. Compare the two accuracy tiles on the left with steps 3 and 5. Then click near the line and far from it: the probabilities change.',
        ask: ['Which accuracy should you report, training or test?', () => `The test accuracy, ${TE(S.start)} here. The model has already seen the answers of the training points, so ${TR(S.start)} says how well it fits them, not how well it does on new ones.`] },

      { id: 'logreg', short: 'Logistic regression', title: 'Logistic regression', color: 'blue', steps: STEPS.logreg, pick: PICK.logreg,
        def: '<b>Logistic regression</b> adds up the measurements, each times a weight, and turns the sum into a probability. Despite its name it is a classifier.',
        idea: 'Find the straight line that separates the classes best. Far from the line the model is sure, and on the line it is 50:50. Training starts with no idea and improves the weights round by round.',
        sym: '\\(w_1,w_2\\) are the <b>weights</b>, \\(b\\) the <b>bias</b> and \\(z\\) the <b>score</b>. \\(L\\) is the <b>log loss</b>: the mean of \\(-\\ln\\) of the probability given to the true class, small when the model is sure and right. Each round is a <b>Newton step</b>: it uses the slope and the curvature of the loss. Training lowers \\(L\\) plus the penalty \\(\\frac{\\lambda}{2}\\lVert w\\rVert^2\\), which keeps the weights small (here \\(\\lVert w\\rVert^2=w_1^2+w_2^2\\)). The lab’s tile shows \\(L\\) alone.',
        choose: 'the <b>polynomial degree</b> (2 and up adds x₁², x₁x₂ … as new measurements) and the <b>penalty λ</b>', good: 'classes that a line nearly separates; fast; clear weights; gives probabilities', bad: 'curved classes, unless you raise the degree',
        set: S.logreg, run: 'Slow', watch: 'The boundary swings into place in a few Newton steps, and the Log loss tile falls. The purple arrow points to class B.',
        ask: ['◆ is near the tip of the A moon. Why does this model say B?', () => `A straight line cannot follow a curved moon. The best line leaves the tip of the A moon on the B side, and gives B ${N(f(fit(S.logreg).proba(Q)[1]))} at ◆. The k-nearest neighbors of lesson 4 say A.`] },

      { id: 'bend', work: WORK.bend, scn: ['line'], short: 'Curved boundaries', title: 'When a straight line is not enough', color: 'teal',
        def: 'A <b>polynomial feature</b> is a new measurement computed from the ones you have, such as x₁² or x₁x₂. With a few of them, a method that only knows straight lines can draw curves.',
        idea: 'Here class B sits in the middle and class A all around it. No straight line can separate a ring from its center. What tells the classes apart is the distance from the center, and squares measure distance.',
        film: () => [
          [seen(SC('line', 0), { plain: true }), `<b>The points.</b> ${cl(1)} in the middle, ${cl(0)} around it (“Circles” in the lab).`],
          [seen(SC('line', 0)), `<b>Degree 1.</b> The best straight line gets ${NW(SC('line', 0))} of 1,000 new points right. A coin gets about half.`],
          [squares, `<b>The trick.</b> The same points, drawn by x₁² and x₂². Now a straight line separates them: ${N(pc(SQ().acc))} right on new points.`],
          [seen(SC('line', 1)), `<b>Degree 2.</b> Back in the plane, a straight line in the squares is a closed curve: ${NW(SC('line', 1))} right on new points.`]],
        facts: () => [['You choose', 'the <b>polynomial degree</b>: 1 uses x₁ and x₂; 2 adds x₁², x₁x₂ and x₂²; every step up adds more'],
          ['How to pick', `Raise it until new points stop getting better. Right on new points here: ${[1, 2, 3, 6].map(x => `${N(pc(at_('line', x).test))} for degree ${x}`).join(', ')}.`],
          ['Good at', 'known shapes: if you expect a circle, give the method the squares', 'g'], ['Struggles with', 'many measurements: 10 of them have 55 squares and products, and most are of no use', 'b']],
        set: scn('line', 0), run: 'Slow', watch: 'The scenario “Straight line” is open. The line turns and moves, but it cannot close. Click “Fix: degree 2” in the bar above, then press Train again.',
        ask: ['Must you always invent such features yourself?', () => `No. k-nearest neighbors follows the ring from x₁ and x₂ alone, with ${NW(SC('line', 2))} right on new points. Kernels, forests and neural networks also build their own curves. Logistic regression with a few good features stays easier to explain.`] },

      { id: 'knn', scn: ['k'], short: 'Nearest neighbors', title: 'k-nearest neighbors (k-NN)', color: 'teal', steps: STEPS.knn, pick: PICK.knn,
        def: '<b>k-nearest neighbors</b> gives a new place the class that most of its k closest training points have. You choose the number k.',
        idea: 'Things that are alike sit close together, so ask the neighbors. There is no training: all the work happens when you ask a question.',
        sym: '\\(x_{i1}\\) and \\(x_{i2}\\) are the two measurements of training point \\(i\\), \\(d_i\\) is its distance to the place \\(x\\), and \\(N_k(x)\\) is the set of the \\(k\\) nearest points. This straight-line distance is called <b>Euclidean</b>. <b>Manhattan</b> distance adds the steps across and up instead. With 1 / distance votes, a class gets its share of the total weight instead of its share of \\(k\\).',
        choose: '<b>k</b>; the <b>votes</b> (equal, or 1 / distance so that closer points count more); the <b>distance</b>', good: 'any shape of boundary; nothing to train', bad: 'large tables (slow answers); measurements on different scales; many columns',
        set: S.knn, watch: 'Detective, with ◆ at the same place. The diagram shows the seven neighbors and their votes. Drag ◆ and watch the votes change. Then click “Too small: k = 1” in the bar above.',
        ask: ['Why is the training accuracy with k = 1 a perfect 100% here?', () => `Every training point is its own nearest neighbor, so it votes for itself. (Two points at the same place with different classes would break this.) The test shows the truth: ${TE(mo('knn', { k: 1 }))} for k = 1 and ${TE(mo('knn'))} for k = 7.`] },

      { id: 'unit', work: WORK.unit, scn: ['unit'], short: 'Same units', title: 'Measurements on one scale', color: 'gold',
        def: 'To <b>standardize</b> a measurement means to divide it by its <b>standard deviation</b>, its typical spread. After that, all measurements count alike.',
        idea: 'A distance adds up differences. If x₁ is written in millimeters and x₂ in centimeters, the numbers of x₁ are ten times larger, and so are its differences. The points have not changed, but the neighbors have.',
        film: () => { const { q, pa, pb } = UQ(), a = SC('unit', 0), b = SC('unit', 1), v = p => `${Math.round(7 * p[0])} ${cl(0)}, ${Math.round(7 * p[1])} ${cl(1)}`; return [
          [seen(b, { plain: true, more: near(b, q) }), `<b>Same scale.</b> The 7 nearest points of ◆ at ${at(q)}: ${v(pb)}. ◆ gets ${cl(M.argmax(pb))}, like the points around it.`],
          [seen(a, { plain: true, more: near(a, q) }), `<b>x₁ × 10.</b> A step sideways now counts ten times. The 7 nearest lie in a thin strip: ${v(pa)}. ◆ gets ${cl(M.argmax(pa))}.`],
          [seen(a), `<b>The result, x₁ × 10.</b> The ring breaks up into stripes: ${NW(a)} right on new points.`],
          [seen(b), `<b>Standardized.</b> The ring is back: ${NW(b)} right on new points, whatever the units were.`]]; },
        facts: () => [['You choose', 'under “Numbers of x₁”: as drawn, × 10, or standardize'],
          ['Do it for', 'methods that use distances or sums of all measurements: k-NN, support vector machines, and penalties on weights', 'b'], ['Not needed for', `trees and forests. They look at one measurement at a time, and a cut at 5 cm is the same cut at 50 mm. The tree of the scenario gets ${NW(SC('unit', 2))} on new points in any unit.`, 'g'],
          ['In formulas', () => { const m = fit(SC('unit', 1)); return `x₁ is divided by ${N(f(1 / m.unit[0]))} and x₂ by ${N(f(1 / m.unit[1]))} here. Often the mean is subtracted too; that does not change any distance.`; }]],
        set: scn('unit', 0), watch: 'The scenario “Units” is open. Click a place in the picture: the dashed ellipse holds its seven neighbors. Then click “Fix: standardize” above and compare.',
        ask: ['Which points should the standard deviation come from?', () => 'Only from the training points. The same two numbers then rescale every test point and every new point. If test points take part, a little knowledge about them leaks into the model.'] },

      { id: 'bayes', short: 'Bayes classifiers', title: 'Bayes classifiers: a cloud for every class', color: 'purple', steps: STEPS.bayes,
        def: 'A <b>Bayes classifier</b> describes how the points of each class are spread, and then asks which class most likely produced the new point. This way of turning the question around is <b>Bayes’ rule</b>.',
        idea: 'Draw a bell-shaped cloud (a <b>Gaussian</b>) around each class. The class whose cloud is densest at ◆ wins, with a bonus for common classes. The chart shows <b>naive Bayes</b>, the simplest kind; the tiles below show its two relatives.',
        sym: '\\(c\\) is a class, \\(j\\) says which measurement, \\(\\mu\\) is a mean and \\(\\sigma\\) a <b>standard deviation</b> (the spread). \\(\\pi_c\\) is the <b>prior</b>, the share of class \\(c\\) among the training points; in \\(\\sqrt{2\\pi}\\), \\(\\pi\\) is the number 3.14. The result \\(P(c\\mid x)\\) is the <b>posterior</b>. The lab adds logarithms instead of multiplying; the winner is the same.',
        facts: [['You choose', 'how the clouds may look: the three kinds below. The third also has a <b>shrinkage r</b>, which pulls its clouds toward circles'], ['Good at', 'small tables; classes shaped like clouds; training in one pass, without steps', 'g'], ['Struggles with', 'classes that are not cloud-shaped, such as these moons', 'b']],
        how: [
          () => tile(S.bayes, 'naive Bayes', `<b>Naive Bayes</b> treats the measurements as independent inside a class, so its clouds cannot tilt.<br>P(B) at ◆: ${N(f(fit(S.bayes).proba(Q)[1], 3))}<br>Test: ${TE(S.bayes)}`, clouds(S.bayes)),
          () => tile(mo('lda'), 'linear discriminant analysis', `<b>Linear discriminant analysis (LDA)</b> gives all classes one shared shape, which may tilt. The boundary between two classes is a straight line.<br>P(B) at ◆: ${N(f(fit(mo('lda')).proba(Q)[1], 3))}<br>Test: ${TE(mo('lda'))}`, clouds(mo('lda'))),
          () => tile(mo('qda'), 'quadratic discriminant analysis', `<b>Quadratic discriminant analysis (QDA)</b> gives each class its own shape. The boundary can curve.<br>P(B) at ◆: ${N(f(fit(mo('qda')).proba(Q)[1], 3))}<br>Test: ${TE(mo('qda'))}`, clouds(mo('qda')))],
        set: S.bayes, watch: () => { const e = fit(S.bayes).explain(Q); return `Detective, with ◆ at the same place. The bars further down compare B with A on a log scale: orange pushes toward B, blue toward A. They add up to ${f(e.joint[1] - e.joint[0], 3)}, the log-odds, which is the same as P(B) = ${pc(e.proba[1])}.`; },
        ask: ['What does “naive” cost?', () => { const p = ['gnb', 'lda', 'qda'].map(k => fit(mo(k)).proba(Q)[1]); return `If two measurements rise together inside a class, the true cloud is tilted, and naive Bayes cannot draw it. Here the clouds tilt very little, so the three nearly agree at ◆: ${N(p.map(v => f(v, 3)).join(', '))} for B. All three miss the curve of the moons.`; }] },

      { id: 'tilt', work: WORK.tilt, scn: ['clouds'], short: 'Tilted clouds', title: 'Does the cloud fit the class?', color: 'purple',
        def: 'Every method makes an <b>assumption</b> about the shape of the classes. If the assumption is wrong, more points do not help.',
        idea: 'Here each class sits in two opposite corners. Lesson 6 drew three kinds of clouds, and only one of them can be long and tilted.',
        film: () => { const g = SC('clouds', 0), l = SC('clouds', 1), q = SC('clouds', 2), o = s => ({ alpha: 0.4, more: cloudsOn(s) }); return [
          [seen(g, { plain: true }), `<b>The points.</b> ${cl(0)} and ${cl(1)} each fill two opposite corners (“XOR” in the lab, for “exclusive or”).`],
          [seen(g, o(g)), `<b>Naive Bayes</b> cannot tilt its clouds. Both end up in the middle, one on the other: ${NW(g)} right on new points.`],
          [seen(l, o(l)), `<b>Linear discriminant analysis (LDA)</b> uses one shape for both classes, so the boundary is a straight line: ${NW(l)}.`],
          [seen(q, o(q)), `<b>Quadratic discriminant analysis (QDA)</b> tilts each cloud its own way: ${NW(q)}.`]]; },
        facts: () => { const c = clouds(SC('clouds', 2)).map(z => corr(z[1])); return [['Tilt in numbers', `The <b>correlation</b> says how much x₁ and x₂ rise together, from −1 to 1. QDA finds ${N(f(c[0]))} for ${cl(0)} and ${N(f(c[1]))} for ${cl(1)}. Naive Bayes sets both to 0.`],
          ['Simple assumptions', 'need few points and rarely overfit', 'g'], ['Wrong assumptions', 'fail quietly: the training accuracy is low too, so always look at it', 'b'], ['You choose', 'the method. The plane shows the clouds: the rings are one and two standard deviations wide']]; },
        set: scn('clouds', 0), watch: 'The scenario “Class clouds” is open. Compare the rings of the two classes, then click “Fix: QDA” above and watch them cross.',
        ask: ['Would ten times as many points help naive Bayes here?', () => { const s = Object.assign(SC('clouds', 0), { n: 1200 }); return `No. With 1,200 points instead of 120, ${NW(s)} of the new points are right. The clouds get more precise, but they still cannot tilt.`; }] },

      { id: 'tree', short: 'Decision tree', title: 'Decision tree', color: 'orange', steps: STEPS.tree, pick: PICK.tree,
        def: 'A <b>decision tree</b> asks one yes-or-no question after another, each about one measurement, until it reaches an answer.',
        idea: 'Cut the plane into boxes, one straight cut at a time, so that every box holds mostly one class. <b>Impurity</b> says how mixed a box is: 0 means a single class.',
        sym: '\\(p_c\\) is the share of class \\(c\\) in a box and \\(G\\) the <b>Gini impurity</b>. \\(\\Delta\\) is the <b>gain</b> of a cut; \\(n_L,G_L\\) and \\(n_R,G_R\\) are the size and impurity of its two parts. <b>Entropy</b> is another measure of the same idea. The <b>depth</b> is the number of questions on the longest path.',
        choose: 'the <b>maximum depth</b>, the <b>minimum points per leaf</b>, and Gini or entropy', good: 'rules a person can read; measurements on any scale', bad: 'slanted or smooth boundaries; small changes in the data can change the whole tree',
        set: S.tree, run: 'Slow', watch: 'One split is added at a time, and the boxes appear. Then click a place: the Inspector lists the questions on its path.',
        ask: ['Why not cut until every box is pure?', () => { const a = mo('tree', { maxDepth: 12 }); return `Then the tree also learns the noise. Depth 12 makes ${fit(a).leaves} leaves and gets ${TR(a)} in training, but ${TE(a)} in the test, ${acc(a, 'te') > acc(S.tree, 'te') ? 'against' : 'no better than'} ${TE(S.tree)} for the ${fit(S.tree).leaves} leaves of depth 3.`; }] },

      { id: 'boost', short: 'Forests and boosting', title: 'Many trees: forests and boosting', color: 'green', steps: STEPS.boost,
        def: 'An <b>ensemble</b> combines many small models into one strong one. A <b>random forest</b> averages trees that were grown apart. <b>Boosting</b> adds trees one after another, each trained to fix what the earlier ones got wrong.',
        idea: 'One tree is shaky, but many different trees rarely make the same mistake. The chart shows <b>AdaBoost</b> (adaptive boosting), where hard points get heavier. The tiles below compare it with the other two.',
        sym: '\\(w_i\\) is the weight of point \\(i\\), \\(\\varepsilon\\) the <b>error</b> of a stump and \\(\\alpha\\) its <b>say</b>. The <b>learning rate</b> \\(\\eta\\) scales every say: below 1 the steps are smaller, above 1 larger. The formula for \\(\\alpha\\) is for two classes and an error between 0 and 0.5; for \\(K\\) classes the lab adds \\(\\ln(K-1)\\) to the logarithm, which is 0 for two. After each update the weights are rescaled to add up to 1.',
        facts: [['You choose', 'the number of <b>trees</b> or <b>rounds</b>, their <b>depth</b>, and <b>η</b> for boosting'], ['How to pick', () => { const b = BOOST(), lo = b.reduce((a, q) => (q[1] < a[1] ? q : a)), hi = b[b.length - 1]; return `In a forest, more trees make the average steadier, and 100 is often enough. In boosting, too many rounds can overfit: for gradient boosting (depth 2, η = 0.3), the log loss on the test points is ${N(f(lo[1]))} after ${lo[0]} rounds and ${N(f(hi[1]))} after ${hi[0]}. (The lab’s tile shows the training loss.)`; }], ['Good at', 'tables with many kinds of measurements; strong results with little tuning', 'g'], ['Struggles with', 'being explained: you cannot read hundreds of trees', 'b']],
        how: [
          () => tile(mo('forest'), 'a random forest', `<b>Random forest:</b> each tree gets its own random draw of the points (a <b>bootstrap sample</b>) and may use one random measurement per cut. Then all ${mo('forest').a_trees} are averaged.<br>Training ${TR(mo('forest'))}, test ${TE(mo('forest'))}`),
          () => tile(S.boost, 'AdaBoost', `<b>AdaBoost:</b> ${S.boost.a_rounds} stumps in a row, each on reweighted points, with a weighted vote.<br>Training ${TR(S.boost)}, test ${TE(S.boost)}`),
          () => tile(mo('gboost'), 'gradient boosting', `<b>Gradient boosting:</b> starts from the class shares. Each small tree makes its cuts from what is still missing, the <b>residual</b> y − p. Each leaf then corrects the score, scaled by η.<br>Training ${TR(mo('gboost'))}, test ${TE(mo('gboost'))}`)],
        set: S.boost, run: 'Normal', watch: 'One stump is added per round, and the boundary becomes a staircase. Choose Random forest or Gradient boosting under Method, then press Train.',
        ask: ['Why does each tree of a forest see different points?', () => 'If all trees saw the same points and measurements, they would be the same tree, and averaging would change nothing. The random draws make them differ, so their mistakes partly cancel.'] },

      { id: 'fit', work: WORK.fit, scn: ['tree', 'rounds'], short: 'Overfitting', title: 'Too simple, too complex', color: 'rose',
        def: '<b>Overfitting</b> means learning the noise of the training points by heart. <b>Underfitting</b> is the opposite: too simple to see the pattern.',
        idea: 'The two classes overlap here, so nobody can be right everywhere. A deep tree still gets every training point right, by cutting a private box around the noisy ones. New points do not follow those boxes.',
        film: () => { const a = Object.assign(SC('tree', 0), { a_maxDepth: 1 }), b = SC('tree', 1), c = SC('tree', 0), t = s => { const r = onNew(s); return `training ${N(pc(r.train))}, new points ${N(pc(r.test))}`; }; return [
          [seen(a), `<b>Depth 1.</b> One cut: ${t(a)}.`], [seen(b), `<b>Depth 3.</b> A few large boxes: ${t(b)}.`], [seen(c), `<b>Depth 12.</b> ${fit(c).leaves} boxes, some for one point: ${t(c)}.`],
          [curve2('tree', { x: 'maximum depth', y: 'right', y0: 0.6, y1: 1, xt: [1, 3, 6, 9, 12], yt: [[0.6, '60%'], [0.8, '80%'], [1, '100%']], tr: 'train', te: 'test', a: [7.6, 0.93], b: [2.6, 0.655] }), '<b>The two curves.</b> Training keeps rising with the depth. New points stop getting better early, and the gap between the curves grows.']]; },
        facts: () => { const r = [1, 10, 150].map(x => at_('rounds', x)), fo = onNew(SC('tree', 2)), d = onNew(SC('tree', 0)); return [['Limit it', 'a smaller depth, more points per leaf, fewer rounds, a stronger penalty: all of them keep a model simple'],
          ['Average it', `100 deep trees, each on its own random draw, get ${N(pc(fo.test))} on new points; a single one gets ${N(pc(d.test))}.`, 'g'],
          ['Stop early', `In gradient boosting every round repairs mistakes, and in the end it repairs noise. The scenario “Boosting rounds” shows the log loss on new points: ${r.map((q, i) => `${N(f(q.loss))} after ${[1, 10, 150][i]} round${i ? 's' : ''}`).join(', ')}.`],
          ['Bad sign', 'the training score is far better than the score on new points', 'b']]; },
        set: scn('tree', 0), run: 'Normal', watch: 'The scenario “Deep tree” is open. Watch the boxes get smaller and smaller, then click the two fixes above. The chart below the picture shows where each version stands.',
        ask: ['Why does the lab use 1,000 new points and not only the test points?', () => { const n = data(SC('tree', 0)).te.length; return `With ${n} test points, one point more or less changes the accuracy by ${N(pc(1 / n))}, so luck can turn the order around. New points are free here because the lab makes up the data. In a real project they are not, and cross-validation is the way out: every point serves as a test point once.`; }] },

      { id: 'svm', scn: ['C', 'gamma'], short: 'Support vector machine', title: 'Support vector machine (SVM)', color: 'rose', steps: STEPS.svm, pick: PICK.svm,
        def: 'A <b>support vector machine</b> looks for a boundary with a wide street between the classes and few points in it. Only the points at the edge of the street, in it, or on the wrong side decide where it goes.',
        idea: 'A wide street, called the <b>margin</b>, leaves room for new points. If a straight street does not fit, a <b>kernel</b> lets it bend.',
        sym: '\\(f(x)\\) is the score, and \\(f=0\\) is the boundary. \\(\\lVert x_i-x\\rVert\\) is the distance between two places. Here \\(y_i\\) is +1 for class B and −1 for class A. This kernel is the <b>radial basis function (RBF)</b>; the linear kernel keeps the street straight, and the polynomial one gives smooth curves. The score is not a probability, so the lab shows no log loss.',
        choose: 'the <b>kernel</b>; <b>C</b>, the price of points in the street or on the wrong side; <b>γ</b>, how fast similarity fades', good: 'clear or curved boundaries with few points; many columns', bad: 'very large tables (slow); it gives scores, not probabilities',
        set: S.svm, run: 'Normal', watch: 'The solver changes two weights α at a time, and the ringed support vectors settle. Then click “Too large: 1000” in the bar above, or open the scenario “SVM kernel width” and compare its three pictures.',
        ask: ['What happens if you erase a point that is not a support vector?', () => 'Nothing: its α is 0, so it adds nothing to any score, and the best street stays the same. Try it: choose Erase under “Clicking the plane” and click a filled point without a ring.'] },

      { id: 'rare', work: WORK.rare, scn: ['rare'], short: 'A rare class', title: 'When one class is rare', color: 'green',
        def: 'A dataset is <b>imbalanced</b> when one class has far fewer points than the other, like faulty parts among good ones. <b>Class weights</b> make each rare point count more in training.',
        idea: 'One point in ten is of class B. A lazy model that always answers A is right nine times out of ten, and useless. So look at each class on its own: how many of its points are found?',
        film: () => { const a = SC('rare', 0), b = SC('rare', 1), t = s => { const r = onNew(s); return `${N(pc(r.test))} right on new points, but it finds ${W(`${r.foundB} of ${r.nB}`)} points of ${cl(1)}`; }; return [
          [seen(a, { r: 2.4 }), `<b>1. Equal weights.</b> The line gives almost the whole plane to ${cl(0)}: ${t(a)}.`], [seen(b, { r: 2.4 }), `<b>2. Balanced weights.</b> The line moves toward ${cl(0)}: ${t(b).replace(', but', ', and')}.`],
          [RB, '<b>Side by side.</b> Right among all points, among A and among B. Version 2 has the lower accuracy. For finding class B it is the better model.']]; },
        facts: () => { const s = SC('rare', 1), n = data(s).tr.length, c = [0, 1].map(k => count(s, k, 'tr')); return [['The weights', `Each class gets half of the total weight. With ${c[0]} ${cl(0)} and ${c[1]} ${cl(1)} in training, a point of B weighs ${W(`${n} / (2 · ${c[1]}) = ${f(n / (2 * c[1]))}`)} and a point of A ${W(`${n} / (2 · ${c[0]}) = ${f(n / (2 * c[0]))}`)}.`],
          ['The price', `false alarms: ${W(`${onNew(s).nA - onNew(s).foundA} of ${onNew(s).nA}`)} new points of A are now called B, against ${onNew(SC('rare', 0)).nA - onNew(SC('rare', 0)).foundA} before`, 'b'],
          ['Use it when', 'missing a rare case costs more than a false alarm', 'g'], ['Careful', 'the probabilities no longer say how common class B really is']]; },
        set: scn('rare', 0), run: 'Slow', watch: 'The scenario “A rare class” is open. Most orange squares lie on the blue side. Click “Fix: class weights” above and compare the bars “A found” and “B found”.',
        ask: ['Is an accuracy above 90% good here?', () => { const N_ = fresh(SC('rare', 0)), z = N_.y.filter(c => !c).length / N_.y.length; return `Compare it with the simplest rule. “Always A” gets ${N(pc(z))} on the same new points without looking at them. The model with equal weights gets ${NW(SC('rare', 0))}, so it has hardly learned more than that.`; }] },

      { id: 'choose', short: 'Judge and choose', title: 'Is it good, and which method?', color: 'gold',
        def: '<b>Judging a classifier</b> means measuring how often it is right on points it has never seen. No method is best on every dataset, so try a few.',
        idea: 'Every method on four shapes, with the default settings of the lab. The number is the <b>test accuracy</b>. Click a picture to open it in the lab.',
        facts: [['Training accuracy', 'shows whether the method can follow the shape at all. Close to 100% can also mean it learned the noise by heart.'], ['Test accuracy', 'is the honest score, as long as you did not use the test points to choose the method. A training score far above it is a sign of <b>overfitting</b>. This page compares on test points only to explore.'], ['Log loss', 'also counts how sure the model was: a confident mistake costs a lot. Lower is better.']],
        table: {
          metric: 'test accuracy', show: v => pc(v), hi: (v, d) => v >= best(d) - 1e-9, rows: Object.entries(SHAPES),
          cols: [['logreg', 'Logistic regr.', 'blue'], ['lda', 'LDA', 'purple'], ['gnb', 'Naive Bayes', 'purple'], ['qda', 'QDA', 'purple'], ['knn', 'k-NN', 'teal'], ['tree', 'Decision tree', 'orange'], ['forest', 'Random forest', 'green'], ['ada', 'AdaBoost', 'green'], ['gboost', 'Gradient boosting', 'green'], ['lin', 'Linear SVM', 'rose'], ['svm', 'Kernel SVM', 'rose']],
          get note() { const k = data(preset('moons', 'knn')).te.length; return `Green: the best score on that shape. One small example, not a ranking: each shape has only ${k} test points, so one point is worth ${N(pc(1 / k))}, and another sample or other settings change the order. XOR (“exclusive or”) means that opposite corners share a class.`; },
          draw: (d, m) => (ctx, w, h, C) => { const s = preset(d, m), v = view(w, h); map(ctx, v, s, C, null, 26); pts(ctx, v, s, data(s).tr, C, { r: 1.5 }); },
          score: (d, m) => acc(preset(d, m), 'te'), set: (d, m) => preset(d, m),
          watch: (d, m) => `${NAME[m]} on “${SHAPES[d]}”. Compare the Train accuracy and Test accuracy tiles, then look for hollow points on the wrong side: these are the test mistakes. Training mistakes, if there are any, have a dark outline.`
        },
        tree: { q: 'Can a straight line nearly separate the classes?', ways: [
          ['Yes', 'What matters to you?', [['Probabilities, clear weights', 'Logistic regression', 'blue'], ['Few points, cloud-shaped classes', 'LDA', 'purple'], ['A wide margin', 'Linear SVM', 'rose']]],
          ['No', 'What matters to you?', [['Rules a person can read', 'Decision tree', 'orange'], ['Smooth curves, few points', 'Kernel SVM or k-NN', 'rose'], ['A table with many columns', 'Forest, boosting', 'green']]]] },
        own: '<b>On your own data:</b> press “Your data…” and choose the class column and two measurements. The lab puts them on one scale, which k-NN and SVM need (lesson 5). Hold out a test set first and put it away. Choose the method and its settings with <b>cross-validation</b>: split the other points into parts, let each part judge once, and average the scores (the lab does not do this for you). Keep a complex method only if it is clearly better there. Use the test set once, at the end. Then look at the mistakes: which points are they, and why? The plane shows only two columns, so a real project with more columns can do better than this picture.',
        set: preset('moons', 'svm', null, { view: 'all' }), watch: 'All ten methods on the two moons (the SVM with its RBF kernel). The number in each corner is the test accuracy. Click a picture to open that method.',
        ask: ['On the two moons, is k-NN really better than the kernel SVM?', () => { const a = preset('moons', 'knn'), b = preset('moons', 'svm'), n = data(a).te.length, d = right(a, data(a).te) - right(b, data(b).te); return `You cannot tell. ${TE(a)} against ${TE(b)} is a difference of ${d} test point${Math.abs(d) === 1 ? '' : 's'} out of ${n}. Use more points, or average over many splits with cross-validation.`; }] }
    ],
    words: [
      ['scenario', 'a ready-made case in the bar above the lab, with versions to compare'], ['new points', '1,000 fresh points of the same made-up shape. They score the versions of a scenario; training never sees them'], ['class (label)', 'the answer you want to predict: A, B or C in this lab'], ['model', 'the method after it has learned from the training points'], ['decision boundary', 'where the predicted class changes'], ['confidence shading', 'stronger color where the model is more sure'],
      ['held-out points', 'test points, drawn hollow; training never sees them'], ['misclassified', 'the model gives the wrong class'], ['noise', 'random scatter; the Noise slider moves the points off their shape'], ['overfitting', 'learning the noise of the training points: good in training, worse in the test'], ['underfitting', 'too simple to follow the shape: poor in both'],
      ['feature φ', 'a number the model uses: a measurement, or one computed from it such as x₁²'], ['standardize', 'divide a measurement by its standard deviation, so that units do not matter'], ['class weights', 'how much a point counts in training. Balanced: every class has the same total weight'], ['degree', 'the highest power among the features; also a setting of the polynomial kernel'], ['bias', 'the part of a score that does not depend on the point'], ['L2 penalty λ', 'a price on large weights, which keeps the boundary smooth'], ['sigmoid σ', 'the S-shaped curve from a score to a probability'], ['softmax', 'the same for one score per class: turns two or more scores into probabilities that add up to 1'], ['log-odds', 'ln(P(B) / P(A)); above 0 means B is more likely'], ['log loss', 'the mean of −ln of the probability of the true class; lower is better'], ['Newton step', 'one round of training that uses the slope and the curvature of the loss'],
      ['Gaussian', 'the bell curve; in the plane, a cloud drawn as an ellipse'], ['covariance Σ', 'the spread and tilt of a cloud; log|Σ| (log det) measures its size'], ['Mahalanobis distance d²', 'the squared distance to a class mean, measured in the cloud’s own spread'], ['likelihood', 'how well a class explains the point: the height of its bell curve there'], ['log prior ratio', 'ln(prior of B / prior of A): the head start of the more common class'], ['conic', 'a circle, ellipse, parabola or hyperbola, the shapes a QDA boundary can take'], ['axis-aligned', 'not tilted: its sides or axes run straight across and straight up'], ['δ', 'the score of a class in LDA and QDA'], ['shrinkage r', 'pulls each QDA cloud toward a circle; helps with few points'],
      ['root, node, leaf', 'the first question, any question, and a final box of a tree'], ['Gini, entropy', 'two measures of how mixed a box is; 0 is pure'], ['split, threshold', 'one cut of a box, and the value where it cuts'], ['parent', 'the box before a cut'], ['minimum points per leaf', 'a cut is not allowed if it would leave a box with fewer training points than this'], ['features tried per split', 'how many measurements a tree of the forest may choose from at each cut'], ['bootstrap sample', 'as many points as the training set, drawn at random; some come twice, some not at all'], ['stump', 'a tree with a single cut'], ['round', 'one more tree in boosting'], ['residual', 'the true answer (0 or 1) minus the predicted probability'],
      ['support vectors (SV)', 'the points with α above 0; dashed rings are at the cap C'], ['margin', 'the street between the dashed lines f = −1 and f = 1'], ['kernel', 'a rule for how similar two places are'], ['penalty C', 'the price of points in the street or on the wrong side; a large C fits the training points more tightly'], ['kernel γ', 'how fast similarity fades with distance; a larger γ means a narrower reach'], ['SMO iteration', 'one step of the SVM solver, sequential minimal optimization, which changes two α at a time'], ['one-vs-one', 'with three classes, one SVM for each pair of classes; they vote'],
      ['block diagram', 'the boxes and arrows in Detective: how the prediction at ◆ is built. Click a box for its math'], ['evidence', 'the bars in Detective: a starting value plus pieces that push toward one class. The same idea is behind SHAP values (Shapley additive explanations)'], ['Showdown', 'Model B is the rival; purple marks the places where the two disagree'], ['Compare two', 'two models on the same points; a purple ring marks a point where they disagree'], ['Draw your own', 'an empty plane: choose + A, + B or + C under “Clicking the plane” and click'], ['principal components (PC1, PC2)', 'two new axes that keep as much of the spread of many columns as possible'], ['datasets', 'all shapes in the Dataset menu are made up by the lab. In Overlapping the classes mix, so no method can be always right; Linear with noise has a straight border; Spirals and Stripes are hard shapes'], ['New sample', 'draws new random points of the same shape'], ['Download CSV', 'saves the points as a table (comma-separated values)']
    ]
  };
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  const shown = [S.start, S.knn, S.bayes, S.svm, LIN], small = [S.bayes, mo('lda'), mo('qda'), mo('forest'), S.boost, mo('gboost')];
  T.warm = shown.map(s => () => border(s, 54)).concat(() => border(S.boost, 100), [0, 1].map(k => () => border(S.logreg, 54, k)), small.map(s => () => mini(s, '')), Object.keys(STEPS).map(k => () => STEPS[k]()), Object.keys(PICK).map(k => () => PICK[k]()), BOOST,
    Object.keys(SHAPES).flatMap(d => ORDER.map(m => () => { const s = preset(d, m); border(s, 26); acc(s, 'te'); })));
  T.warm = T.warm.concat(['line', 'unit', 'clouds', 'tree', 'rounds', 'rare'].flatMap(k => A.scenario(k).variants.map((_, i) => () => { const s = SC(k, i); border(s, 80); onNew(s); })), ['line', 'tree', 'rounds'].map(k => () => sweep(k)), UQ, SQ, T.lessons.filter(l => l.film).map(l => () => l.film()), Object.values(WORK));
  T._check = { SC, scn, onNew, WORK, UQ, SQ, sweep, S, STEPS, PICK, BOOST, preset, data, fit, acc, lossOf, Q };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).classify = T;
})();
