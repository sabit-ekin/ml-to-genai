/* The tutorial of the Convolution lab: the content only (tutorial.js lays it out). It teaches convolution from zero, so the
   lab can be used without the notes. Every picture and every number is computed here with cnn-algo.js, on the same pictures,
   seeds and settings the "Show it in the lab" buttons open, so the tutorial and the lab always agree.
   One output pixel, y(7, 17) of the digit 3, is followed through lessons 1, 2 and 8. A lesson with scn: ['key'] teaches that
   scenario of the lab, and its example opens it. */
(function () {
  'use strict';
  const K = PG.tut, A = window.PGA.cnn, { f, N, W, same, rd } = K, once = K.memo();
  const KER = A.KERNELS, SX = KER.sobelx.k, SY = KER.sobely.k, Q = [7, 17], B = -1;   // Q: the followed output pixel, B: the bias of lesson 2
  const scn = (key, v, more) => { const s = A.scenario(key); return Object.assign({}, A.scenarioSet(s, v), { sn: key, sv: s.variants[v].key }, more); };   // the link settings of one version of a scenario
  const f1 = v => f(v, 1), f2 = v => f(v, 2), int = v => v.toLocaleString('en-US'), par = v => (v < 0 ? `(${f2(v)})` : f2(v)), at = (r, c) => N(`(${r}, ${c})`), sq = n => `${n} × ${n}`;
  const bare = s => s.replace(/^(−?)0\./, '$1.');   // 0.67 → .67 inside small cells, as the lab writes it

  /* ---------- the runs ---------- */
  const pic = name => once('img' + name, () => A.makeImage(name, 1).ch[0]);
  const conv = (name, k, o) => once(['y', name, k, JSON.stringify(o || 0)].join(), () => A.conv2d(pic(name), KER[k].k, o));
  const D3 = () => pic('d3');
  const ONE = () => once('one', () => A.explainPixel([D3()], [SX], { bias: B }, Q[0], Q[1], { relu: true, pool: 'max' }));
  const relu3 = () => once('relu3', () => A.relu2d(conv('d3', 'sobelx', { bias: B })));
  // the same without a bias, as in the first map of the CNN pipeline: lessons 8 and 9
  const ONE0 = () => once('one0', () => A.explainPixel([D3()], [SX], {}, Q[0], Q[1], { relu: true, pool: 'max' }));
  const relu0 = () => once('relu0', () => A.relu2d(conv('d3', 'sobelx')));
  const right = k => once('right' + k, () => A.shiftRight(A.makeImage('d3', 1), k));
  const relu0R = () => once('relu0R', () => A.relu2d(A.conv2d(right(1).ch[0], SX)));
  const pipe3 = k => once('pipe3' + k, () => A.pipeline(right(k).ch[0], { bank: 6, pad: 'valid', pool: 'max', psize: 2 }));
  const CHANGE = () => once('change', () => pipe3(0).stages.map((t, i) => A.rel(t.maps, pipe3(1).stages[i].maps)));   // how much 1 pixel to the right changes each stage
  // lesson 4: the noise left by the four kernels of the scenario
  const LEFT = () => once('left', () => A.scenario('blur').variants.map((_, i) => A.measure(A.scenario('blur'), i, { ch: [pic('grain')] }, { ch: [pic('grain0')] }).v));
  const COLOR = () => once('color', () => A.makeImage('color', 1).ch);
  const RG = () => once('rg', () => A.conv2dMulti(COLOR(), [1, -1, 0].map(g => KER.gauss.k.map(r => r.map(v => v * g)))));
  const positive = m => m.flat().filter(v => v > 1e-9).length;
  const WIDE = { stride: 2, dilation: 2, pad: A.padAmount('same', 3, 2) }, QW = [4, 9];   // lesson 6: the settings, and the followed output
  // lesson 10: the lab's own start (seed 5, six images of 14 × 14), then `steps` steps of gradient descent
  const start = (images, lr) => A.learnInit({ target: SX, images, lr, beta: 0, useBias: true, seed: 5, n: 6, size: 14 });
  const off = s => Math.max(...s.W.flat().map((w, i) => Math.abs(w - s.T.flat()[i])));   // the lab's Max |w − w*|
  const FOUND = () => once('found', () => { const s = start('noise', 0.25); while (off(s) >= 1e-3 && s.step < 200) A.learnStep(s); return s; });
  const DIGITS = () => once('digits', () => { const s = start('shapes', 0.25), n = FOUND().step; while (s.step < n) A.learnStep(s); return s; });
  const BLOW = () => once('blow', () => { const s = start('shapes', 0.63); for (let t = 0; t < 6; t++) A.learnStep(s); return s.hist; });
  const NET = () => once('net', () => A.pipeline(pic('lE'), { bank: 6, pad: 'valid', pool: 'max', psize: 2 }));
  const nWeights = P => ({ c1: P.cfg.nb * 9, c2: P.b2.length * (P.cfg.nb * 9 + 1) });

  /* ---------- drawing ---------- */
  // a map as crisp pixels: gray = the picture (0 is the page color, 1 is full ink), div = signed numbers (blue +, orange −), as in the lab
  const off2 = document.createElement('canvas');
  const mixer = (a, b) => { const p = PG.rgb(a), q = PG.rgb(b); return t => p.map((v, i) => v + (q[i] - v) * Math.max(0, Math.min(1, t))); };
  function paint(ctx, m, x, y, s, C, kind, max) {
    const h = m.length, w = m[0].length, g = mixer(C.surface, C.ink), p = mixer(C.surface, kind && kind[0] === '#' ? kind : C.blue), n = mixer(C.surface, C.orange), v1 = max || A.absMax(m) || 1;
    off2.width = w; off2.height = h; const oc = off2.getContext('2d'), im = oc.createImageData(w, h);
    m.forEach((row, r) => row.forEach((v, c) => { const q = kind === 'gray' ? g(v) : v >= 0 ? p(v / v1) : n(-v / v1), k = 4 * (r * w + c); im.data[k] = q[0]; im.data[k + 1] = q[1]; im.data[k + 2] = q[2]; im.data[k + 3] = 255; }));
    oc.putImageData(im, 0, 0); ctx.save(); ctx.imageSmoothingEnabled = false; ctx.drawImage(off2, 0, 0, w, h, x, y, s, s * h / w); ctx.restore();
  }
  const frame = (ctx, x, y, w, h, color, lw, dash) => { ctx.setLineDash(dash || []); ctx.strokeStyle = color; ctx.lineWidth = lw || 2; ctx.strokeRect(x, y, w, h || w); ctx.setLineDash([]); };
  // a small table of numbers. o = { gray, max, d (digits), text(v, r, c) → [lines], on: [[r, c]] }
  function cells(ctx, M, x, y, cs, C, o) {
    o = o || {}; const max = o.max || Math.max(...M.flat().map(Math.abs), 1e-9);
    M.forEach((row, r) => row.forEach((v, c) => {
      ctx.fillStyle = o.gray ? PG.mix(C.surface, C.ink, 0.42 * v) : PG.mix(C.surface, v < 0 ? C.orange : C.blue, 0.5 * Math.min(1, Math.abs(v) / max)); ctx.fillRect(x + c * cs, y + r * cs, cs - 1, cs - 1);
      const L = o.text ? o.text(v, r, c) : [bare(f(v, o.d == null ? 2 : o.d))], big = o.size || Math.max(11, Math.min(17, cs * 0.3));
      L.forEach((s, i) => PG.text(ctx, s, x + (c + 0.5) * cs - 0.5, y + (r + 0.5) * cs + (i - (L.length - 1) / 2) * 17, { C, mono: true, bold: i === L.length - 1, size: L.length > 1 && i === 0 ? 11 : big, align: 'center' }));
    }));
    frame(ctx, x - 0.5, y - 0.5, M[0].length * cs, M.length * cs, C.line, 1); (o.on || []).forEach(([r, c]) => frame(ctx, x + c * cs - 0.5, y + r * cs - 0.5, cs, cs, C.ink, 2.6));
  }
  const cut = (m, r, c, n) => Array.from({ length: n }, (_, a) => Array.from({ length: n }, (_, b) => m[r + a][c + b]));
  // the window (r, c, size k) on a picture drawn with cell size s, and a magnifier at (lx, ly) that shows its numbers
  function lens(ctx, m, r, c, k, s, lx, ly, cs, C, o) {
    const x = c * s, y = r * s, e = k * s, L = k * cs, left = lx < x; ctx.strokeStyle = PG.rgba(o.color, 0.6); ctx.lineWidth = 1.2; ctx.beginPath();
    [[y, ly], [y + e, ly + L]].forEach(([a, b]) => { ctx.moveTo(left ? x : x + e, a); ctx.lineTo(left ? lx + L : lx, b); }); ctx.stroke();
    cells(ctx, cut(m, r, c, k), lx, ly, cs, C, o); frame(ctx, lx - 1, ly - 1, L + 1, L + 1, o.color, 2.4); frame(ctx, x, y, e, e, o.color, 2.4);
  }
  const note = (ctx, s, x, y, C, o) => PG.text(ctx, s, x, y, Object.assign({ C, size: 12, bold: true, halo: true }, o || {}));
  // a signed or positive map that fills the picture, with outputs outlined: marks = [[i, j, label, dx, dy], …]
  const mapPic = (get, marks, o) => (ctx, w, h, C) => { const m = get(), s = w / m.length; paint(ctx, m, 0, 0, w, C, 'div', o && o.max); marks.forEach(([i, j, t, dx, dy]) => { frame(ctx, j * s - 1, i * s - 1, s + 2, s + 2, C.ink, 2.4); if (t) { const x = j * s + s / 2 + (dx || 0) * w, y = i * s + s / 2 + (dy || 0) * w; if (dx || dy) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(j * s + (dx < 0 ? -1 : s + 1), i * s + s / 2); ctx.lineTo(x + (dx < 0 ? 4 : -4), y); ctx.stroke(); } note(ctx, t, x, y, C, { mono: true, align: dx < 0 ? 'right' : 'left', size: 13 }); } }); };

  /* ---------- the lessons, step by step ---------- */
  const STEPS = {
    start() {
      const y = conv('d3', 'sobelx'), e = A.convAt(D3(), SX, {}, Q[0], Q[1]), r0 = Q[0] - 1, c0 = Q[1] - 2, m = y.length;
      return { ok: m === A.outSize(28, 3, 1, 0, 1) && same(e.dot, y[Q[0]][Q[1]], 6), loop: null, list: [
        { t: 'Picture', d: 'A small picture of the digit 3.', alt: 'The digit 3 with a small square marked on its right side', tex: '28\\times 28=784\\text{ numbers}',
          draw: (ctx, w, h, C) => { const s = w / 28; paint(ctx, D3(), 0, 0, w, C, 'gray'); frame(ctx, c0 * s, r0 * s, 6 * s, 6 * s, C.gold, 3); },
          n: ['Every pixel is one number. 0 is empty background, 1 is full ink.', 'The next step looks into the marked square.'] },
        { t: 'Numbers', d: 'The marked square, as the computer sees it.', alt: 'The 36 numbers of the marked square, with a window of 9 of them outlined', tex: '0\\le x_{r,c}\\le 1',
          draw: (ctx, w, h, C) => { const s = (w - 8) / 6; cells(ctx, cut(D3(), r0, c0, 6), 4, 4, s, C, { gray: true, size: Math.max(11, Math.min(13, s * 0.32)) }); frame(ctx, 4 + 2 * s, 4 + s, 3 * s, 3 * s, C.purple, 3); },
          n: [`Rows and columns count from 0. The first number in the purple window is ${N(`x(${Q[0]}, ${Q[1]}) = ${f2(D3()[Q[0]][Q[1]])}`)}.`] },
        { t: 'Kernel', d: 'A 3 × 3 table of weights: the pattern to look for.', alt: 'The Sobel x kernel: minus on the left, plus on the right', tex: 'w_{u,v}\\quad(3\\times 3)',
          draw: (ctx, w, h, C) => { const s = w * 0.24; cells(ctx, SX, (w - 3 * s) / 2, w * 0.07, s, C, { d: 0 }); note(ctx, 'left: minus', w * 0.14, w * 0.89, C, { color: C.orange }); note(ctx, 'right: plus', w * 0.86, w * 0.89, C, { color: C.blue, align: 'right' }); },
          n: ['This one is called <b>Sobel x</b>. It gives a large number where the left side is small and the right side is large.'] },
        { t: 'Feature map', d: 'Slide the kernel over the picture and write one number per place.', alt: 'The feature map: blue on left edges, orange on right edges', tex: `${m}\\times ${m}\\text{ outputs}`,
          draw: mapPic(() => y, [[Q[0], Q[1], f2(y[Q[0]][Q[1]]), -0.13, 0.08]]),
          n: [`${K.dot('blue', 'Blue')} is positive: a left edge of the ink. ${K.dot('orange', 'Orange')} is negative: a right edge.`, `The purple window gave the marked ${N(f2(y[Q[0]][Q[1]]))}. The largest size on the map is ${N(f2(A.absMax(y)))}.`] }] };
    },
    pixel() {
      const e = ONE(), [i, j] = Q, T = e.terms, p = T.map(t => t.w * rd(t.x, 2)), rows = [0, 1, 2].map(a => p.slice(3 * a, 3 * a + 3).reduce((s, v) => s + v, 0)), g = e.groups.map(q => q.sum);
      const row = a => T.slice(3 * a, 3 * a + 3).map(t => f2(t.x)).join(', ');
      return { ok: rows.every((s, a) => same(s, g[a], 2)) && same(rows.reduce((s, v) => s + rd(v, 2), 0), e.dot, 2) && same(rd(e.dot, 2) + B, e.total, 2),
        loop: { from: 1, to: 4, ask: 'Is there a place left?', back: 'Yes: slide on by one pixel and repeat', on: '' }, list: [
        { t: 'Place', d: 'Put the window on nine pixels.', alt: 'The digit 3 with the window, and its nine numbers enlarged', tex: 'x_{i+u,\\,j+v}',
          draw: (ctx, w, h, C) => { const s = w / 28; paint(ctx, D3(), 0, 0, w, C, 'gray'); lens(ctx, D3(), i, j, 3, s, 0.02 * w, 0.36 * w, 0.135 * w, C, { gray: true, color: C.purple }); },
          n: [`Output ${at(i, j)}: the window’s top left corner is on pixel ${at(i, j)}.`, `Its rows: ${W([0, 1, 2].map(row).join(' | '))}`] },
        { t: 'Multiply', d: 'Every weight times the pixel under it.', alt: 'Nine products of weight and pixel', tex: 'w_{u,v}\\;x_{i+u,\\,j+v}',
          draw: (ctx, w, h, C) => { const s = (w - 8) / 3; cells(ctx, [0, 1, 2].map(a => T.slice(3 * a, 3 * a + 3).map(t => t.prod)), 4, 4, s, C, { size: 15, text: (v, a, b) => { const t = T[3 * a + b]; return [`${f(t.w, 0)} · ${f2(t.x)}`, f2(v)]; } }); },
          n: ['Weight · pixel, and below it the product. The middle weights are 0, so the middle column does not count.'] },
        { t: 'Add', d: 'Add the nine products and the bias b.', alt: 'The three row sums and the bias add up to the total', tex: 'z=b+\\sum_{u,v}w_{u,v}\\,x_{i+u,\\,j+v}',
          draw: (ctx, w, h, C) => { const items = g.map((v, a) => [`row ${a + 1}`, v, C.blue]).concat([['bias b', B, C.orange]]), x0 = w * 0.27, sc = w * 0.5 / e.dot, rh = w / 5.4; let c = 0; items.forEach(([s, v, col], q) => { const y = 8 + q * rh, a = Math.min(c, c + v), z = c + v; note(ctx, s, x0 - 8, y + rh * 0.4, C, { align: 'right', bold: false }); ctx.fillStyle = PG.rgba(col, 0.75); ctx.fillRect(x0 + a * sc, y + rh * 0.12, Math.max(2, Math.abs(v) * sc), rh * 0.56); note(ctx, f2(v), w - 6, y + rh * 0.4, C, { mono: true, bold: false, align: 'right' }); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(x0 + z * sc, y + rh * 0.68); ctx.lineTo(x0 + z * sc, y + rh * 1.12); ctx.stroke(); ctx.setLineDash([]); c = z; }); const y = 8 + 4 * rh; note(ctx, 'z', x0 - 8, y + rh * 0.4, C, { align: 'right' }); ctx.fillStyle = PG.rgba(C.purple, 0.85); ctx.fillRect(x0, y + rh * 0.12, c * sc, rh * 0.56); note(ctx, f2(c), w - 6, y + rh * 0.4, C, { mono: true, align: 'right' }); },
          n: [`Row 1: ${W(`${f2(p[0])} + ${f2(p[1])} + ${f2(p[2])} = ${f2(g[0])}`)}`, `All three rows: ${W(`${f2(g[0])} + ${f2(g[1])} + ${f2(g[2])} = ${f2(e.dot)}`)}`, `In this lesson b = ${f(B, 0)}: ${W(`z = ${f2(e.dot)} − ${f(-B, 0)} = ${f2(e.total)}`)}`] },
        { t: 'Keep and write', d: 'Negative numbers become 0. Write the result in the map.', alt: 'The feature map after the bias and the ReLU, with the output marked', tex: 'y_{i,j}=\\max(0,\\,z)',
          draw: mapPic(relu3, [[i, j, f2(e.act), -0.13, 0.08]]),
          n: [`${W(`max(0, ${f2(e.total)}) = ${f2(e.act)}`)}`, 'Do this at every place, and the map is full.'] }] };
    },
    kernels() {
      const x = pic('scene'), y = conv('scene', 'sobelx'), F = [17, 16], E = [17, 12], a = x[17][13], b = x[17][15], v = y[E[0]][E[1]], patch = (q, lab) => (ctx, w, h, C) => { const s = w / 28; paint(ctx, x, 0, 0, w, C, 'gray'); lens(ctx, x, q[0], q[1], 3, s, 0.58 * w, 0.06 * w, 0.13 * w, C, { gray: true, color: C.purple }); note(ctx, lab, 0.06 * w, 0.72 * w, C); };
      const right = [17, 23];
      return { ok: same(4 * rd(b, 2) - 4 * rd(a, 2), v, 2) && Math.abs(y[F[0]][F[1]]) < 1e-9 && same(y[right[0]][right[1]], -v, 6), list: [
        { t: 'Read the signs', d: 'Where is the kernel minus, where plus?', alt: 'The Sobel x kernel', tex: 'y=\\text{right}-\\text{left}',
          draw: (ctx, w, h, C) => { const s = w * 0.24; cells(ctx, SX, (w - 3 * s) / 2, w * 0.07, s, C, { d: 0 }); note(ctx, 'left: minus', w * 0.14, w * 0.89, C, { color: C.orange }); note(ctx, 'right: plus', w * 0.86, w * 0.89, C, { color: C.blue, align: 'right' }); },
          n: ['Sobel x is right minus left. The middle row counts double.'] },
        { t: 'Add the weights', d: 'The sum tells what a flat area gives.', alt: 'The window inside the square, where all pixels are equal', tex: '\\sum_{u,v} w_{u,v}=0\\ \\Rightarrow\\ y=0', draw: patch(F, 'flat'),
          n: [`${W('−1 − 2 − 1 + 1 + 2 + 1 = 0')}`, `Inside the square all nine pixels are ${N(f2(x[18][17]))}, so left and right cancel: ${N(`y = ${f(0, 0)}`)}.`] },
        { t: 'Meet an edge', d: 'Now the two sides differ.', alt: 'The window on the left edge of the square', tex: 'y=4\\,x_{\\text{right}}-4\\,x_{\\text{left}}', draw: patch(E, 'edge'),
          n: [`The background is ${N(f2(a))}, the square ${N(f2(b))}. All three rows are the same, so 1 + 2 + 1 = 4 times each side:`, `${W(`y = 4 · ${f2(b)} − 4 · ${f2(a)} = ${f2(v)}`)}`] },
        { t: 'Read the map', d: 'Large numbers mark the pattern.', alt: 'The map of Sobel x: blue left edges, orange right edges, nothing on the top and bottom of the square', rule: 'plus: left edge<br>minus: right edge',
          draw: mapPic(() => y, [[E[0], E[1], f2(v), -0.1, 0.08], [right[0], right[1], '', 0, 0]]),
          n: [`Left edge ${N(f2(v))}, right edge ${N(f2(y[right[0]][right[1]]))}.`, 'The top and bottom of the square are missing: there, left and right are equal. Sobel y finds those.'] }] };
    },
    blur() {
      const x = pic('grain'), P = [9, 2], p = cut(x, P[0], P[1], 3).flat(), sum = p.reduce((a, v) => a + rd(v, 2), 0), mean = p.reduce((a, v) => a + v, 0) / 9, L = LEFT();
      const names = ['As it is', 'Blur 3 × 3', 'Blur 5 × 5', 'Sharpen'], kers = ['identity', 'box', 'box5', 'sharpen'], cols = ['slate', 'orange', 'green', 'purple'], fac = kers.map(k => Math.sqrt(KER[k].k.flat().reduce((a, w) => a + w * w, 0)));
      const row = 13, prof = [0, 1, 2].map(i => A.conv2d(pic('grain0'), KER[kers[i]].k, { pad: i === 2 ? 2 : 1 })[row]), tops = prof.map(r => Math.max(...r));
      return { ok: same(sum / 9, mean, 2) && p.every(v => Math.abs(v - 0.2) > Math.abs(mean - 0.2)) && fac.every((q, i) => Math.abs(q * L[0] / L[i] - 1) < 0.15), prof, fac, L, list: [
        { t: 'Noise', d: 'Every pixel is a little wrong.', alt: 'A pale digit 3 with noise, and nine pixels of its background enlarged', tex: 'x=\\text{true value}+\\text{error}',
          draw: (ctx, w, h, C) => { const s = w / 28; paint(ctx, x, 0, 0, w, C, 'gray'); lens(ctx, x, P[0], P[1], 3, s, 0.52 * w, 0.42 * w, 0.15 * w, C, { gray: true, color: C.purple }); },
          n: [`This part of the background should be ${N(f2(0.2))} everywhere. Its nine pixels are ${W(p.map(f2).join(', '))}.`] },
        { t: 'Average', d: 'The mean of nine: errors up and errors down cancel.', alt: 'Nine errors up and down, and their small mean', tex: 'y=\\tfrac19\\sum_{u,v}x_{i+u,\\,j+v}',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -0.6, x1: 10.2, y0: 0, y1: 0.4 }, { y: 'value', x: 'nine pixels, then their mean', yt: [[0, '0'], [0.2, '0.2'], [0.4, '0.4']] }); K.seg(ctx, v, [-0.6, 0.2], [10.2, 0.2], C.ink2, 1.4, [4, 3]); p.concat([mean]).forEach((q, i) => { const X = i < 9 ? i : 9.6, bw = i < 9 ? 0.32 : 0.4; ctx.fillStyle = PG.rgba(i < 9 ? C.purple : C.orange, 0.85); const y0 = Math.min(v.Y(q), v.Y(0.2)); ctx.fillRect(v.X(X - bw), y0, v.X(X + bw) - v.X(X - bw), Math.max(2.5, Math.abs(v.Y(q) - v.Y(0.2)))); }); },
          n: [`${W(`${f2(sum)} / 9 = ${f2(sum / 9)}`)}. That is much closer to ${N(f2(0.2))} than any of the nine.`] },
        { t: 'How much is left?', d: 'The kernel’s own numbers tell it.', alt: 'The noise left after each kernel', tex: '\\text{noise}_y=\\text{noise}_x\\cdot\\sqrt{\\textstyle\\sum w^2}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, names.map((n, i) => ({ name: n, v: L[i], text: f(L[i], 3), color: C[cols[i]] })), { name: 0.34 * w, num: 46 }),
          n: [`Blur 3 × 3: ${W('√(9 · (1/9)²) = 1/3')}. Blur 5 × 5: ${N('1/5')}.`, `Sharpen: ${W(`√(5² + 4 · 1²) = √29 = ${f1(fac[3])}`)}. It makes the noise larger. The bars are measured on the picture.`] },
        { t: 'The price', d: 'A blur softens the strokes too.', alt: 'One row of the picture without noise: the blurs make the stroke lower and wider', rule: 'less noise,<br>softer edges',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 8, x1: 26, y0: 0, y1: 0.9 }, { x: 'column', y: `row ${row}`, xt: [[10, '10'], [15, '15'], [20, '20']], yt: [[0.2, '0.2'], [0.8, '0.8']] }); prof.forEach((r, i) => K.line(ctx, v, r.map((q, c) => [c, q]).slice(8, 27), C[cols[i]], 2.6)); },
          n: [`One row through the 3, without the noise: ${K.dot('slate', 'as it is')}, ${K.dot('orange', '3 × 3')}, ${K.dot('green', '5 × 5')}.`, `The top of the stroke falls from ${N(f2(tops[0]))} to ${N(f2(tops[1]))} and ${N(f2(tops[2]))}, and the stroke gets wider.`] }] };
    },
    color() {
      const X = COLOR(), y = RG(), at3 = [['red disc', 8, 8, 'rose'], ['yellow bar', 22, 19, 'gold'], ['green square', 17, 8, 'green']], val = at3.map(([, r, c]) => y[r][c]), G = KER.gauss.k, ch = at3.map(([, r, c]) => X.map(m => m[r + 1][c + 1]));
      const flat = at3.every(([, r, c]) => X.every(m => cut(m, r, c, 3).flat().every(v => v === m[r][c]))), cn = ['rose', 'green', 'blue'], nm = ['red', 'green', 'blue'];
      return { ok: flat && val.every((v, i) => same(rd(ch[i][0], 2) - rd(ch[i][1], 2), v, 2)), val, list: [
        { t: 'Three tables', d: 'One table of numbers for each color.', alt: 'The red, green and blue tables of a picture with four shapes', tex: 'x^{(1)},\\;x^{(2)},\\;x^{(3)}',
          draw: (ctx, w, h, C) => { const u = w / 2 - 20, pos = [[(w - u) / 2, 16], [2, u + 34], [w - u - 2, u + 34]]; X.forEach((m, q) => { const [a, b] = pos[q]; note(ctx, nm[q], a + u / 2, b - 9, C, { align: 'center', halo: false, color: C[cn[q]] }); paint(ctx, m, a, b, u, C, C[cn[q]], 1); frame(ctx, a, b, u, u, C.line, 1); }); },
          n: [`Red disc, green square, blue triangle, yellow bar. The bar is in two tables: yellow light is red (${N(f2(ch[1][0]))}) plus green (${N(f2(ch[1][1]))}).`] },
        { t: 'Three kernels', d: 'Every table gets its own nine weights.', alt: 'A blur kernel times 1 for red, times minus 1 for green, and times 0 for blue', tex: 'w^{(c)}=g_c\\cdot w',
          draw: (ctx, w, h, C) => { const s = Math.min(28, (h - 36) / 9), H = 3 * s + 10; [1, -1, 0].forEach((g, q) => { const y0 = 6 + q * (H + 2); cells(ctx, G.map(r => r.map(v => 16 * v * g)), w - 3 * s - 8, y0, s, C, { max: 4, d: 0 }); note(ctx, nm[q], 6, y0 + s, C, { color: C[cn[q]], halo: false }); note(ctx, `gain ${f(g, 0)}`, 6, y0 + s + 17, C, { mono: true, bold: false, halo: false }); }); },
          n: ['Here all three are the same blur (its weights are the numbers shown, divided by 16), times a gain: 1 for red, −1 for green, 0 for blue. The kernel asks: more red than green?'] },
        { t: 'Add', d: 'Three sums, one number.', alt: 'The result inside the disc, the bar and the square', tex: 'y_{i,j}=\\sum_{c=1}^{3}\\sum_{u,v}w^{(c)}_{u,v}\\,x^{(c)}_{i+u,\\,j+v}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, at3.map(([n, , , col], i) => ({ name: n, v: val[i], text: f2(val[i]), color: C[col] })), { name: 0.4 * w, num: 42, zero: true }),
          n: [`Inside a shape all nine pixels are equal, so the blur keeps the value. Disc: ${W(`${f2(ch[0][0])} − ${f2(ch[0][1])} = ${f2(val[0])}`)}. Bar: ${W(`${f2(ch[1][0])} − ${f2(ch[1][1])} = ${f2(val[1])}`)}. Square: ${W(`${f2(ch[2][0])} − ${f2(ch[2][1])} = ${f2(val[2])}`)}.`] },
        { t: 'One map', d: 'Three tables in, one feature map out.', alt: 'The map of red minus green: the disc is blue, the square orange, the bar almost empty', rule: '3 channels → 1 map',
          draw: (ctx, w, h, C) => paint(ctx, y, 0, 0, w, C, 'div', 1),
          n: [`${K.dot('blue', 'Blue')} is more red than green, ${K.dot('orange', 'orange')} more green than red. The yellow bar has nearly the same of both, so it almost disappears.`] }] };
    },
    shape() {
      const x = D3(), y = conv('d3', 'sobelx', WIDE), [i, j] = QW, { stride: s, dilation: d, pad: p } = WIDE, span = d * 2 + 1, top = 28 + 2 * p - d * 2 - 1, m = y.length, r = i * s - p, c = j * s - p, e = A.convAt(x, SX, WIDE, i, j), np = 28 + 2 * p;
      const taps = (ctx, i, j, u, col, fill) => { for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) { const X = (j * s + b * d) * u, Y = (i * s + a * d) * u; if (fill) { ctx.fillStyle = PG.rgba(col, 0.45); ctx.fillRect(X, Y, u, u); } } frame(ctx, j * s * u, i * s * u, span * u, span * u, col, fill ? 2.6 : 2, fill ? null : [4, 3]); };
      const board = (ctx, w, C) => { const u = w / np; ctx.fillStyle = C.sunk; ctx.fillRect(0, 0, w, w); paint(ctx, x, p * u, p * u, 28 * u, C, 'gray'); frame(ctx, p * u, p * u, 28 * u, 28 * u, C.ink2, 1.2); return u; };
      return { ok: m === Math.floor(top / s) + 1 && same(e.dot, y[i][j], 6) && same(e.terms.reduce((q, t) => q + t.w * rd(t.x, 2), 0), e.dot, 2), list: [
        { t: 'Spread: dilation d', d: 'Read pixels d apart instead of neighbors.', alt: 'Nine pixels, two apart, inside a square of five by five', tex: '\\text{span}=d\\,(k-1)+1',
          draw: (ctx, w, h, C) => { const u = (w - 8) / 7, M = cut(x, r - 1, c - 1, 7), hit = (a, b) => a % 2 === 1 && b % 2 === 1; M.forEach((row, a) => row.forEach((v, b) => { ctx.fillStyle = PG.mix(C.surface, C.ink, 0.42 * v); ctx.fillRect(4 + b * u, 4 + a * u, u - 1, u - 1); if (hit(a, b) && a < 6 && b < 6) { frame(ctx, 4 + b * u + 1, 4 + a * u + 1, u - 3, u - 3, C.purple, 2.6); PG.text(ctx, bare(f2(v)), 4 + (b + 0.5) * u, 4 + (a + 0.5) * u, { C, mono: true, bold: true, size: 11, align: 'center' }); } })); frame(ctx, 4 + u, 4 + u, 5 * u, 5 * u, C.purple, 1.6, [4, 3]); },
          n: [`k = 3 and d = ${d}: the nine pixels span ${W(`${d} · (3 − 1) + 1 = ${span}`)} pixels.`, 'Still nine weights. The gaps are skipped.'] },
        { t: 'Pad: padding p', d: 'Put p rings of zeros around the picture.', alt: 'The picture with two rings of zeros, and the first window in the corner', tex: 'n+2p',
          draw: (ctx, w, h, C) => { const u = board(ctx, w, C); taps(ctx, 0, 0, u, C.purple, true); note(ctx, 'zeros', w * 0.5, p * u / 2 + 0.5, C, { align: 'center', size: 11, halo: false }); },
          n: [`p = ${p} gives ${W(`28 + 2 · ${p} = ${np}`)} rows.`, `The first window starts at row ${N(f(-p, 0))}, in the zeros, so its middle pixel is the corner of the picture.`] },
        { t: 'Jump: stride s', d: 'Move the window s pixels at a time.', alt: 'One dot per window position, and two neighboring windows', tex: '\\text{first row}=i\\,s-p',
          draw: (ctx, w, h, C) => { const u = board(ctx, w, C); ctx.fillStyle = C.teal; for (let a = 0; a < m; a++) for (let b = 0; b < m; b++) { ctx.beginPath(); ctx.arc((b * s + d + 0.5) * u, (a * s + d + 0.5) * u, Math.max(1.5, u * 0.26), 0, 7); ctx.fill(); } taps(ctx, i, j, u, C.purple, true); taps(ctx, i, j + 1, u, C.orange, false); },
          n: [`One dot per window. With s = ${s}, the next one (dashed) starts ${s} pixels on.`, `Output ${at(i, j)} starts at row ${W(`${i} · ${s} − ${p} = ${r}`)} and column ${W(`${j} · ${s} − ${p} = ${c}`)}.`] },
        { t: 'Count', d: 'How many windows fit? That is the output size m.', alt: 'The output map with 14 by 14 pixels', tex: 'm=\\left\\lfloor\\frac{n+2p-d(k-1)-1}{s}\\right\\rfloor+1',
          draw: mapPic(() => y, [[i, j, f2(y[i][j]), -0.16, 0.12]]),
          n: [`${W(`28 + ${2 * p} − ${2 * d} − 1 = ${top}`)}`, `${W(`⌊${top} / ${s}⌋ + 1 = ${Math.floor(top / s)} + 1 = ${m}`)}, so the map is ${sq(m)}.`, `The marked output, right minus left in step 1: ${W(`${[0, 1, 2].map(a => `${a === 1 ? '2 · ' : ''}(${f2(e.terms[3 * a + 2].x)} − ${f2(e.terms[3 * a].x)})`).join(' + ')} = ${f2(y[i][j])}`)}`] }] };
    },
    padding() {
      const x = pic('gradient'), G = KER.gauss5.k, M = ['valid', 'same', 'full'], pads = M.map(m => A.padAmount(m, 5, 1)), Y = pads.map(p => A.conv2d(x, G, { pad: p })), sz = Y.map(y => y.length), row = 6, rim = Y[1][row][27], cs = [0, 1, 2, 3, 4].map(b => G.reduce((a, r) => a + r[b], 0));
      const uses = q => Math.min(q + 1, 5, 28 - q), used = Array.from({ length: 28 }, (_, r) => Array.from({ length: 28 }, (_, c) => uses(r) * uses(c)));   // windows of the valid setting that read pixel (r, c)
      return { ok: same(cs[0] + cs[1] + cs[2], rim, 9) && same(11 / 16, rim, 9) && sz.join() === '24,28,32', used, rim, sz, list: [
        { t: 'The border problem', d: 'Without padding, border pixels are read less often.', alt: 'How many windows read each pixel: 1 in the corner, 25 in the middle', tex: 'm=n-k+1',
          draw: (ctx, w, h, C) => { const s = w / 28; paint(ctx, used, 0, 0, w, C, 'div', 32); frame(ctx, 0, 0, 5 * s, 5 * s, C.purple, 2.6); note(ctx, 'corner: 1 window', 5.6 * s, 2.6 * s, C, { size: 12.5 }); note(ctx, 'middle: 25 windows', w / 2, w / 2, C, { align: 'center', size: 12.5 }); },
          n: [`A 5 × 5 window fits ${W(`28 − 5 + 1 = ${sz[0]}`)} times. The corner pixel is in one window, a pixel in the middle in ${N(used[14][14])}.`] },
        { t: 'Add zeros', d: 'Two rings of zeros give every pixel its own window.', alt: 'The picture with two rings of zeros and a window centered on its right border', tex: 'p=\\tfrac{k-1}{2}=2',
          draw: (ctx, w, h, C) => { const u = w / 32; ctx.fillStyle = C.sunk; ctx.fillRect(0, 0, w, w); paint(ctx, x, 2 * u, 2 * u, 28 * u, C, 'gray'); frame(ctx, 2 * u, 2 * u, 28 * u, 28 * u, C.ink2, 1.2); frame(ctx, 27 * u, row * u, 5 * u, 5 * u, C.purple, 2.8); note(ctx, 'zeros', w / 2, 32 * u - u * 1.05, C, { align: 'center', size: 11, halo: false }); },
          n: ['This is “same” padding. The marked window is centered on the last column, so two of its five columns lie on zeros.'] },
        { t: 'What the zeros do', d: 'They pull the rim down.', alt: 'One row of the picture and of its map: the map drops at the right border', tex: `y_{\\text{rim}}=\\tfrac{1+4+6}{16}\\cdot 1=${f2(rim).replace('−', '-')}`,
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 10, x1: 27.6, y0: 0, y1: 1.1 }, { x: 'column', y: `row ${row}`, xt: [[10, '10'], [15, '15'], [20, '20'], [27, '27']], yt: [[0, '0'], [0.5, '0.5'], [1, '1']] }); K.line(ctx, v, x[row].map((q, c) => [c, q]).slice(10), C.slate, 2.4, [5, 4]); K.line(ctx, v, Y[1][row].map((q, c) => [c, q]).slice(10), C.orange, 2.8); K.dots(ctx, v, [[27, rim]], C.orange, { r: 5 }); note(ctx, f2(rim), v.X(26.4), v.Y(0.56), C, { align: 'right', mono: true }); },
          n: [`${K.dot('slate', 'Picture')} and ${K.dot('orange', 'map')}. The five columns of this blur weigh ${W('1, 4, 6, 4, 1')} sixteenths. The last two meet zeros, so only ${W('11/16')} of the bright value is left.`] },
        { t: 'Three sizes', d: 'Valid, same and full.', alt: 'Three squares around each other: 24, 28 and 32 pixels wide', tex: 'm=n+2p-k+1',
          draw: (ctx, w, h, C) => { const u = w / 34, c = ['blue', 'orange', 'green']; [2, 1, 0].forEach(i => { const o = (34 - sz[i]) / 2 * u; ctx.fillStyle = PG.rgba(C[c[i]], 0.16); ctx.fillRect(o, o, sz[i] * u, sz[i] * u); frame(ctx, o, o, sz[i] * u, sz[i] * u, C[c[i]], 2.6); }); M.forEach((m, i) => note(ctx, `${m}, p = ${pads[i]}: ${sq(sz[i])}`, w / 2, w * (0.36 + 0.14 * i), C, { align: 'center', size: 13, color: C[c[i]] })); },
          n: M.map((m, i) => `${m[0].toUpperCase() + m.slice(1)}: ${W(`28 + 2 · ${pads[i]} − 5 + 1 = ${sz[i]}`)}.`) }] };
    },
    pool() {
      const q = ONE0().pool, v = q.cells.map(c => c.v), { I, J } = q, avg = v.reduce((a, b) => a + b, 0) / 4, P = A.pool2d(relu0(), { size: 2, stride: 2, type: 'max' }), rf = [{ k: 3, s: 1, p: 0, d: 1 }, { k: 2, s: 2, p: 0, d: 1 }], bx = A.rfBox(rf, I, J), n = A.rfSize(rf);
      return { ok: same(v.reduce((a, b) => a + rd(b, 2), 0) / 4, avg, 2) && same(P[I][J], q.value, 9) && bx.r1 - bx.r0 + 1 === n, avg, v, q,
        loop: { from: 1, to: 2, ask: 'Is a window left?', back: 'Yes: next one', on: 'no' }, list: [
        { t: 'Cut', d: 'Cut the map into windows of 2 × 2.', alt: 'The feature map cut into two by two windows, one enlarged', tex: `y_{2I+u,\\;2J+v}`,
          draw: (ctx, w, h, C) => { const m = relu0(), s = w / 26; paint(ctx, m, 0, 0, w, C, 'div'); ctx.strokeStyle = PG.rgba(C.ink2, 0.22); ctx.lineWidth = 0.7; ctx.beginPath(); for (let t = 2; t < 26; t += 2) { ctx.moveTo(t * s, 0); ctx.lineTo(t * s, w); ctx.moveTo(0, t * s); ctx.lineTo(w, t * s); } ctx.stroke(); lens(ctx, m, 2 * I, 2 * J, 2, s, 0.04 * w, 0.42 * w, 0.17 * w, C, { color: C.gold, max: 4 }); },
          n: [`This is the map of lesson 1, after a ReLU. Window ${at(I, J)} holds ${W(v.map(f2).join(', '))}.`] },
        { t: 'Keep one number', d: 'The largest (max pooling) or the mean (average pooling).', alt: 'Four numbers, their maximum and their average', tex: '\\begin{gathered}\\max_{u,v}\\ y_{2I+u,\\,2J+v}\\\\ \\text{or}\\ \\ \\tfrac14\\sum_{u,v}y_{2I+u,\\,2J+v}\\end{gathered}',
          draw: (ctx, w, h, C) => { const s = w * 0.24, x = (w - 2 * s) / 2; cells(ctx, [v.slice(0, 2), v.slice(2)], x, w * 0.05, s, C, { max: 4, on: [[q.win >> 1, q.win % 2]] }); const y = w * 0.72, bw = w * 0.42, bh = w * 0.23; [[0.27, 'max', q.value], [0.73, 'average', avg]].forEach(([cx, s2, z], t) => { PG.arrow(ctx, w * (0.5 + (cx - 0.5) * 0.4), w * 0.56, w * cx, y - 4, { color: C.ink2, lw: 1.8 }); K.box(ctx, w * cx - bw / 2, y, bw, bh, [s2, f2(z)], t ? C.teal : C.gold, C); }); },
          n: [`Max: ${N(f2(q.value))}.`, `Average: ${W(`(${v.map(f2).join(' + ')}) / 4 = ${f2(avg)}`)}`] },
        { t: 'Smaller map', d: 'One number per window: a quarter of the pixels.', alt: 'The pooled map with 13 by 13 pixels', tex: 'm=\\left\\lfloor\\frac{26-2}{2}\\right\\rfloor+1=13',
          draw: mapPic(() => P, [[I, J, f2(P[I][J]), -0.16, 0.12]]),
          n: [`${W('26 · 26 = 676')} numbers become ${W('13 · 13 = 169')}. No weights are needed.`, 'The edges are still there, only coarser.'] },
        { t: 'Look back', d: 'Which pixels of the picture can change this number?', alt: 'The digit 3 with a square of four by four pixels', tex: `\\begin{gathered}r=r_{\\text{before}}+(k-1)\\cdot\\text{jump}\\\\ =3+(2-1)\\cdot 1=${n}\\end{gathered}`,
          draw: (ctx, w, h, C) => { const s = w / 28; paint(ctx, D3(), 0, 0, w, C, 'gray'); ctx.fillStyle = PG.rgba(C.purple, 0.3); ctx.fillRect(bx.c0 * s, bx.r0 * s, n * s, n * s); frame(ctx, bx.c0 * s, bx.r0 * s, n * s, n * s, C.purple, 2.6); note(ctx, sq(n), bx.c0 * s - 6, (bx.r1 + 0.7) * s, C, { align: 'right', size: 13 }); },
          n: [`Rows ${bx.r0} to ${bx.r1} and columns ${bx.c0} to ${bx.c1}: a <b>receptive field</b> of ${sq(n)}.`, 'One pixel before pooling saw only 3 × 3.'] }] };
    },
    shift() {
      const a = relu0(), b = relu0R(), P0 = A.pool2d(a, { size: 2, stride: 2, type: 'max' }), P1 = A.pool2d(b, { size: 2, stride: 2, type: 'max' }), ch = CHANGE(), L0 = pipe3(0).stages[5].maps[1], L4 = pipe3(4).stages[5].maps[1], pc = v => `${Math.round(100 * v)}%`;
      const stay = [6, 6], jump = [4, 8], part = (m, [I, J]) => [0, 1].map(r => m[2 * I + r].slice(2 * J, 2 * J + 4));
      // the same two pooling windows before and after the shift, with the largest number of each window outlined
      const pair = w0 => (ctx, w, h, C) => { const s = w * 0.19, x = (w - 4 * s) / 2; [[a, 'in place', 0.05], [b, '1 pixel to the right', 0.54]].forEach(([m, t, y], q) => { const M = part(m, w0), on = [0, 2].map(c => { let best = [0, c]; [[0, c + 1], [1, c], [1, c + 1]].forEach(e => { if (M[e[0]][e[1]] > M[best[0]][best[1]]) best = e; }); return best; }); note(ctx, t, x, y * w, C, { halo: false }); cells(ctx, M, x, (y + 0.045) * w, s, C, { max: 4, on }); [0, 1].forEach(c => frame(ctx, x + 2 * c * s - 0.5, (y + 0.045) * w - 0.5, 2 * s, 2 * s, C.gold, 2.6, [5, 3])); }); };
      const same5 = pipe3(0).stages[5].maps.every((m, c) => m.every((r, i) => r.every((v, j) => j > 3 || Math.abs(pipe3(4).stages[5].maps[c][i][j + 1] - v) < 1e-12)));
      return { ok: P0[stay[0]][stay[1]] === P1[stay[0]][stay[1]] && P0[jump[0]][jump[1]] === P1[jump[0]][jump[1] + 1] && P1[jump[0]][jump[1]] < P0[jump[0]][jump[1]] && same5 && ch[5] < ch[2] / 2, ch, same5, list: [
        { t: 'Shift', d: 'Move the 3 one pixel to the right.', alt: 'The first feature map before and after the shift: blue where the edges were, orange outlines where they are now', tex: 'x\'_{r,c}=x_{r,\\,c-1}',
          draw: (ctx, w, h, C) => { const s = w / 26; paint(ctx, a, 0, 0, w, C, 'div', 4); ctx.strokeStyle = C.orange; ctx.lineWidth = 1.6; b.forEach((r, i) => r.forEach((v, j) => { if (v > 2) ctx.strokeRect(j * s + 1, i * s + 1, s - 2, s - 2); })); },
          n: [`The left edges of the 3 after the ReLU, ${K.dot('blue', 'before')} and ${K.dot('orange', 'after')} the shift (outlined: above 2). The strokes are thin, so 1 pixel changes this layer by ${N(pc(ch[2]))}.`] },
        { t: 'Lucky: it stays', d: 'The strongest number is still in its window.', alt: 'Two pooling windows before and after the shift: the first maximum stays in its window', tex: '\\max\\ \\text{unchanged}', draw: pair(stay),
          n: [`The left window keeps its largest number: ${W(`${f2(P0[stay[0]][stay[1]])} → ${f2(P1[stay[0]][stay[1]])}`)}. The pooled map does not notice the shift here.`] },
        { t: 'Unlucky: it moves on', d: 'The strongest number enters the next window.', alt: 'Two pooling windows before and after the shift: the maximum moves from the left into the right window', tex: '\\max\\ \\text{changes window}', draw: pair(jump),
          n: [`Left window: ${W(`${f2(P0[jump[0]][jump[1]])} → ${f2(P1[jump[0]][jump[1]])}`)}. Right window: ${W(`${f2(P0[jump[0]][jump[1] + 1])} → ${f2(P1[jump[0]][jump[1] + 1])}`)}.`, 'With windows of 2, a shift by 1 crosses a border about every second time.'] },
        { t: 'Layer by layer', d: 'Pool, combine, pool again: the change gets smaller.', alt: 'The change after each layer', tex: '\\text{change}=\\frac{\\lVert y\'-y\\rVert}{\\lVert y\\rVert}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [['ReLU 1', 2, 'blue'], ['pool 1', 3, 'gold'], ['conv 2', 4, 'purple'], ['pool 2', 5, 'gold']].map(([n, i, c]) => ({ name: n, v: ch[i], text: pc(ch[i]), color: C[c] })), { max: 0.7, name: 0.28 * w, num: 42 }),
          n: ['y is a layer before the shift, y′ after it. The double bars mean: square all numbers, add them, take the root.', `After the last pooling the change is only ${N(pc(ch[5]))}.`] },
        { t: 'Four pixels', d: 'A large shift is not forgiven. It is passed on.', alt: 'One of the last maps before and after a shift by four pixels: the same numbers, one column further right', tex: '4\\,/\\,(2\\cdot 2)=1',
          draw: (ctx, w, h, C) => { const u = w * 0.4; [[L0, 'in place', 0.09], [L4, 'shifted by 4', 0.58]].forEach(([m, t, y]) => { note(ctx, t, w * 0.04, (y - 0.04) * w, C, { halo: false }); paint(ctx, m, w * 0.04, y * w, u, C, 'div', A.absMax(L0)); frame(ctx, w * 0.04, y * w, u, u, C.line, 1); }); frame(ctx, w * 0.04, 0.09 * w, u * 0.8, u, C.purple, 2.6); frame(ctx, w * 0.04 + u * 0.2, 0.58 * w, u * 0.8, u, C.purple, 2.6); note(ctx, 'same', w * 0.52, 0.29 * w, C, { color: C.purple }); note(ctx, 'numbers', w * 0.52, 0.29 * w + 17, C, { color: C.purple }); PG.arrow(ctx, w * 0.6, 0.29 * w + 30, w * 0.52, 0.76 * w, { color: C.purple, lw: 1.8 }); },
          n: ['Two poolings with stride 2 make one last pixel out of 4 picture pixels. So the last maps are the old ones, moved by exactly 1.'] }] };
    },
    learn() {
      const s = once('s0', () => start('noise', 0.25)), g = once('g0', () => A.lossGrad(s.X, s.Y, s.W, s.b)), a = 1, b = 2, w0 = s.W[a][b], G = g.gW[a][b], end = FOUND(), w1 = end.Ws[1][a][b], sum = G * g.M, E = g.E[0], L = end.hist;
      const good = (i, j) => { const y = s.Y[0][i][j], e = E[i][j], x = s.X[0][i + a][j + b]; return Math.abs(x) > 0.4 && same(rd(y + e, 2) - rd(y, 2), e, 2) && same(rd(e, 2) * rd(x, 2), e * x, 2) && Math.abs(e * x + 0.9) < 0.6; };
      const pos = once('pos', () => { const o = []; for (let i = 2; i < 10; i++) for (let j = 2; j < 10; j++) if (good(i, j)) o.push([i, j]); return o[K.pickBest(o.length, () => true, q => -Math.abs(E[o[q][0]][o[q][1]]))]; }), [i, j] = pos || [0, 0], e = E[i][j], y = s.Y[0][i][j], x = s.X[0][i + a][j + b];
      const grid = (M, title, max, d) => (ctx, w, h, C) => { const u = (w - 12) / 3.35; note(ctx, title, w / 2, 0.07 * w, C, { align: 'center' }); cells(ctx, M, (w - 3 * u) / 2, 0.14 * w, u, C, { max, d, size: 14, on: [[a, b]] }); };
      return { ok: !!pos && same(rd(sum, 1) / g.M, G, 3) && same(rd(w0, 3) - 0.25 * rd(G, 3), w1, 3) && end.step < 200, pos, end,
        loop: { from: 2, to: 4, ask: 'Are the errors still large?', back: 'Yes: do steps 2 to 4 again', on: 'no' }, list: [
        { t: 'Start', d: 'Nine small random weights.', alt: 'Nine random weights close to zero', tex: 'w\\approx 0,\\quad b=0', draw: grid(s.W, 'weights w', 2),
          n: ['A hidden kernel made the right answers y. We only see pictures and answers.', `Follow the outlined weight: ${N(f(w0, 3))}.`] },
        { t: 'Compare', d: 'Convolve, and subtract the right answer.', alt: 'The map of errors for the first training picture', tex: 'e=\\hat y-y',
          draw: (ctx, w, h, C) => { const u = w / 12; paint(ctx, E, 0, 0, w, C, 'div'); frame(ctx, j * u, i * u, u, u, C.ink, 2.6); },
          n: [`The errors on the first training picture. At the marked place: ${W(`${f2(y + e)} − ${par(y)} = ${f2(e)}`)}`] },
        { t: 'Gradient', d: 'How does the loss change with each weight?', alt: 'The nine gradients', tex: '\\frac{\\partial L}{\\partial w_{u,v}}=\\frac1M\\sum e\\,x', draw: grid(g.gW, 'gradient', A.absMax(g.gW)),
          n: ['∂L/∂w is how much L changes per unit change of w, for a tiny change.', `The marked error times the pixel under this weight: ${W(`${f2(e)} · ${par(x)} = ${f2(e * x)}`)}`, `Add this for all M = ${g.M} places: ${W(`${f1(sum)} / ${g.M} = ${f(G, 3)}`)}`] },
        { t: 'Update', d: 'Step against the gradient.', alt: 'The nine weights after one step', tex: 'w\\leftarrow w-\\eta\\,\\frac{\\partial L}{\\partial w}', draw: grid(end.Ws[1], 'after 1 step', 2),
          n: [`With η = 0.25: ${W(`${f(w0, 3)} − 0.25 · (${f(G, 3)}) = ${f(w1, 3)}`)}`, `The loss falls from ${N(f2(L[0]))} to ${N(f2(L[1]))}.`] },
        { t: 'Found', d: 'The weights match the hidden kernel.', alt: 'The loss falling over the steps, on a scale of powers of ten', tex: 'L=\\frac{1}{2M}\\sum e^2',
          draw: (ctx, w, h, C) => { const lg = Math.log10, lo = lg(L[L.length - 1]) - 0.3, v = K.axes(ctx, w, h, C, { x0: 0, x1: end.step, y0: lo, y1: 0.6 }, { x: 'step', y: 'loss L', xt: [[0, '0'], [40, '40'], [80, '80']], yt: [[0, '1'], [-2, '0.01'], [-4, '10⁻⁴'], [-6, '10⁻⁶']] }); K.line(ctx, v, L.map((q, t) => [t, lg(q)]), C.rose, 2.6); },
          n: [`At step ${end.step}, every weight is within 0.001. The outlined one is ${N(f2(end.W[a][b]))}. It is Sobel x.`, 'From one label of the loss axis to the next, the loss is 100 times smaller.'] }] };
    },
    net() {
      const P = NET(), S = P.stages, nw = nWeights(P), I = 2, J = 2, ch = 1, z5 = S[5].maps[ch][I][J], up = A.pipelineAt(P, 5, ch, I, J), win = up.e.cells[up.e.win], c2 = A.pipelineAt(P, 4, ch, win.r, win.c), pc = c2.e.perChannel, bias = c2.e.bias, L = A.layersTo(P, 5), r = A.rfSteps(L.filter(l => l.k > 1)), bx = up.box;
      // the maps of one stage in small frames with names; sel = [map, box] marks what the followed pixel reads
      const wall = (s, cols, names, sel) => (ctx, w, h, C) => { const M = S[s].maps, rows = Math.ceil(M.length / cols), g = 6, u = Math.min((w - g * (cols + 1)) / cols, (w - 18 * rows - g) / rows), x0 = (w - cols * u - (cols - 1) * g) / 2, y0 = (w - rows * (u + 18)) / 2, max = Math.max(...M.map(A.absMax)); M.forEach((m, c) => { const x = x0 + (c % cols) * (u + g), y = y0 + 17 + Math.floor(c / cols) * (u + 18), q = u / m.length; paint(ctx, m, x, y, u, C, 'div', max); frame(ctx, x, y, u, u, C.line, 1); note(ctx, names[c], x + u / 2, y - 8, C, { align: 'center', size: 11, bold: false, halo: false }); if (sel && (sel[0] < 0 || sel[0] === c)) { const b = sel[1]; frame(ctx, x + b.c0 * q, y + b.r0 * q, (b.c1 - b.c0 + 1) * q, (b.r1 - b.r0 + 1) * q, C.purple, 2.4); } }); };
      const n1 = ['left', 'right', 'top', 'bottom', 'spots', 'blur'], n2 = ['all edges', 'horizontal', 'vertical', 'random'], inBox = { r0: win.r, r1: win.r + 2, c0: win.c, c1: win.c + 2 };
      const kept = [2, 3], tot = pc.reduce((q, v) => q + rd(v, 2), 0) + bias;
      return { ok: r[r.length - 1].r === bx.r1 - bx.r0 + 1 && same(tot, z5, 2) && same(c2.value, z5, 9), P, nw, rf: r, pc, list: [
        { t: 'Conv 1', d: 'Six kernels, so six maps.', alt: 'Six feature maps of the letter E', tex: `28-3+1=${S[1].maps[0].length}`, draw: wall(1, 3, n1),
          n: [`Each map looks for one thing, such as left edges. Size: ${W(`6 × ${S[1].maps[0].length} × ${S[1].maps[0].length}`)}.`, `Weights: ${W(`6 · 9 = ${nw.c1}`)}. Each pixel sees 3 × 3.`] },
        { t: 'ReLU and pool', d: 'Negatives become 0, then 2 × 2 max pooling.', alt: 'The six pooled maps, with a three by three window marked on each', tex: `${S[2].maps[0].length}\\,/\\,2=${S[3].maps[0].length}`, draw: wall(3, 3, n1, [-1, inBox]),
          n: [`Size: ${W(`6 × ${S[3].maps[0].length} × ${S[3].maps[0].length}`)}. Each pixel sees ${sq(r[1].r)}.`, 'The purple windows are what the next step reads.'] },
        { t: 'Conv 2', d: 'Add up windows on all six maps, then ReLU.', alt: 'Four maps of the second layer', tex: '\\begin{gathered}z_{i,j}=b+\\\\ \\sum_{c=1}^{6}\\sum_{u,v}w^{(c)}_{u,v}\\,h^{(c)}_{i+u,\\,j+v}\\end{gathered}', draw: wall(4, 2, n2, [ch, { r0: win.r, r1: win.r, c0: win.c, c1: win.c }]),
          n: [`“Horizontal” adds a top edge (${N(f2(pc[2]))}) and a bottom edge (${N(f2(pc[3]))}), and takes off ${N(f2(-(rd(pc[0], 2) + rd(pc[1], 2) + bias)))} for side edges and the bias: ${N(f2(c2.value))}.`, `These maps are ${W(`${S[3].maps[0].length} − 3 + 1 = ${S[4].maps[0].length}`)} wide.`, `Weights: ${W(`4 · (6 · 9 + 1) = ${nw.c2}`)}. Sees ${sq(r[2].r)}.`] },
        { t: 'Pool again', d: 'Keep the strongest response nearby.', alt: 'The four final maps of five by five pixels', tex: `\\left\\lfloor\\frac{${S[4].maps[0].length}-2}{2}\\right\\rfloor+1=${S[5].maps[0].length}`, draw: wall(5, 2, n2, [ch, { r0: I, r1: I, c0: J, c1: J }]),
          n: [`Size: ${W(`4 × ${S[5].maps[0].length} × ${S[5].maps[0].length}`)}. The marked pixel is ${N(f2(z5))}.`, 'The three rows of “horizontal” are the three bars of the E. “Vertical” found its spine.'] },
        { t: 'Look back', d: 'What part of the letter did the marked pixel see?', alt: 'The letter E with a square of ten by ten pixels around its middle bar', tex: `\\begin{gathered}r=1+${r.map(t => `${t.k - 1}\\cdot ${t.jump}`).slice(0, 2).join('+')}\\\\ +\\,${r.map(t => `${t.k - 1}\\cdot ${t.jump}`).slice(2).join('+')}=${r[3].r}\\end{gathered}`,
          draw: (ctx, w, h, C) => { const s = w / 28, n = r[3].r; paint(ctx, pic('lE'), 0, 0, w, C, 'gray'); ctx.fillStyle = PG.rgba(C.purple, 0.22); ctx.fillRect(bx.c0 * s, bx.r0 * s, n * s, n * s); frame(ctx, bx.c0 * s, bx.r0 * s, n * s, n * s, C.purple, 2.6); note(ctx, sq(n), (bx.c1 + 2) * s, (bx.r1 + 0.6) * s, C, { size: 13 }); },
          n: [`The receptive field grew ${W(r.map(t => t.r).join(' → '))} pixels.`, 'Every kernel is still 3 × 3. But neighbors on a map are 2 picture pixels apart after the first pooling, and 4 apart after the second.'] }] };
    }
  };
  // the same output size with three kinds of layer: the numbers of weights (without biases)
  const COUNT = () => {
    const out = 26 * 26, dense = 784 * out, local = 9 * out, shared = 9;
    return { alt: 'Weights on a scale of powers of ten: dense, local and shared', intro: `<b>Only nine weights?</b> The map needs ${W(`26 · 26 = ${out}`)} numbers from 784 pixels. Compare three ways to make them (biases left out).`,
      draw: (ctx, w, h, C) => { const lg = Math.log10, L = [['dense', dense, C.slate], ['local', local, C.teal], ['shared', shared, C.blue]], x = 8, bw = w - 16; L.forEach(([n, v, c], i) => { const y = 14 + i * h * 0.29; note(ctx, n, x, y, C, { halo: false }); PG.text(ctx, int(v), w - 8, y, { C, size: 11.5, mono: true, align: 'right' }); ctx.fillStyle = PG.rgba(c, 0.85); ctx.fillRect(x, y + 9, bw * lg(v) / lg(dense), h * 0.09); }); PG.text(ctx, 'bars: powers of ten', x, h - 9, { C, size: 11, color: C.ink2 }); },
      steps: [`<b>Dense layer:</b> every output has its own weight for every pixel. ${W(`784 · ${int(out)} = ${int(dense)}`)}`, `<b>Look only at a window:</b> nine pixels per output. ${W(`9 · ${int(out)} = ${int(local)}`)}`, `<b>Share:</b> use the same nine weights at every place: ${N(shared)} in all. This is a convolution.`],
      so: 'Sharing works because an edge looks the same everywhere in a picture. A larger picture needs no more weights.' };
  };
  const size = (s, mode, d) => A.outSize(28, 3, s, A.padAmount(mode, 3, d || 1), d || 1);

  /* ---------- the lessons ---------- */
  const TAB = [['gauss', 'Gaussian blur', 'teal'], ['sobelx', 'Sobel x', 'blue'], ['sobely', 'Sobel y', 'purple'], ['laplace', 'Laplacian', 'rose'], ['sharpen', 'Sharpen', 'green'], ['emboss', 'Emboss', 'gold']];
  const cell = k => ({ m: 'conv', img: 'd3', k, s: 1, pad: 'valid', d: 1 });
  const T = {
    title: 'Convolution, from zero',
    lead: 'How a computer finds edges and shapes in a picture. No notes needed: the numbers come from the lab’s own calculations, and every button opens the same example in the lab above.',
    // the lab's settings → the lesson that fits them
    lab: s => {
      const by = s.sn && T.lessons.find(l => (l.scn || []).includes(s.sn)); if (by) return by.id;
      if (s.mx) return s.mx === 'detective' || s.mx === 'story' ? (s.pl ? 'pool' : 'pixel') : 'kernels';
      if (s.m === 'learn') return 'learn';
      if (+s.sh > 0) return 'shift';
      if (s.m === 'net') return 'net';
      if (+s.s > 1 || +s.d > 1) return 'shape';
      if (s.img === 'color') return 'color';
      if (s.img === 'grain' || ['box', 'box5', 'gauss', 'gauss5', 'sharpen'].includes(s.k)) return 'blur';
      if (s.pad && s.pad !== 'valid') return 'padding';
      return s.k && s.k !== 'sobelx' ? 'kernels' : 'start';
    },
    lessons: [
      { id: 'start', short: 'Start here', title: 'What a convolution does', color: 'slate',
        def: 'A <b>convolution</b> slides a small table of weights, the <b>kernel</b>, over a picture. At every place it answers one question: how much does this spot look like my pattern? The answers form a new picture, the <b>feature map</b>.',
        idea: 'To a computer, a picture is a table of numbers. A kernel is a small pattern detector. Many networks that recognize faces, road signs or tumors are built from such detectors.',
        how: ['<b>View and Run:</b> View picks a part: Convolve, the pipeline of a small CNN (convolutional neural network), or Learn a kernel. In Run, <b>Play</b> slides the window, <b>Step</b> moves it once and <b>Reset</b> starts over.', '<b>Picture:</b> the input on the left, the feature map on the right. Paint on the input with the brush. Click a map pixel to see its window.', '<b>Inspector:</b> shows every product behind the pixel you clicked.', '<b>Tabs and scenarios:</b> Inside a pixel opens one calculation, Step by step replays it, Showdown compares two kernels, and Guess first tests you. The scenarios above the picture are ready-made cases, and most lessons open one.'],
        set: cell('sobelx'), run: 'Medium', watch: 'The purple window slides over the 3 and fills the map. When it is done, click a blue or an orange pixel and read the Inspector.',
        ask: ['The picture has 28 rows. Why does the map have only 26?', () => `The whole window must fit inside the picture. A window of 3 rows can start at row 0, 1, and so on up to row 25. That makes ${size(1, 'valid')} places. Lesson 7 shows how to keep all 28.`] },

      { id: 'pixel', scn: ['relu'], short: 'One output pixel', title: 'One output pixel, in numbers', color: 'purple', choose: 'the weights, the <b>bias b</b>, and whether to use the <b>ReLU</b>',
        def: 'One <b>output pixel</b> is a <b>weighted sum</b>: nine pixels, each multiplied by its weight, then added up. A fixed number, the <b>bias</b>, is added at the end.',
        idea: 'The sum is large when large pixels meet positive weights and small pixels meet negative ones. That is what “looks like the pattern” means.',
        sym: '\\(x\\) is the picture, \\(w\\) the kernel, \\(b\\) the bias and \\(y\\) the feature map. \\((i,j)\\) is the row and column of the output. \\(u\\) and \\(v\\) run over 0, 1, 2 inside the window. The formulas are for a window that moves one pixel at a time, without padding; lesson 6 changes that. (In the lab’s sums they are called \\(a\\) and \\(b\\); that \\(b\\) is not the bias. When you click a weight or a product, the lab counts from 1, so our \\(w_{0,0}\\) is \\(w_{1,1}\\) there.) \\(\\max(0,z)\\) is the <b>rectified linear unit (ReLU)</b>.',
        pick: () => `Start with b = 0. A negative bias hides weak answers: here b = ${f(B, 0)} cuts the positive outputs from ${positive(conv('d3', 'sobelx'))} to ${positive(conv('d3', 'sobelx', { bias: B }))} of 676 (tiny rounding errors count as 0).`,
        good: 'finding a small pattern anywhere in the picture with the same nine weights', bad: 'the same pattern turned or much larger: that needs other kernels, or more layers',
        set: (({ m, ...s }) => s)(scn('relu', 2, { mx: 'detective', q: Q.join(',') })),
        watch: `Output pixel (${Q.join(', ')}) again: the patch, the kernel, the products and the sums. Click a product to read it. Then open the tab Classic and switch between the three versions of the scenario: No ReLU, ReLU, and ReLU with bias −1.`,
        ask: ['What comes out where the window sees only background?', () => `All nine products are 0, so only the bias is left: z = ${f(B, 0)}. The ReLU turns that into 0. The pixel stays silent, which is what we want in an empty place.`],
        note: 'In mathematics, “convolution” flips the kernel first. Deep learning libraries and this lab do not flip it (the exact name is cross-correlation). The usual name is still convolution.' },

      { id: 'kernels', scn: ['edges'], short: 'What kernels find', title: 'What different kernels find', color: 'orange',
        def: 'The weights decide what a kernel finds. A <b>blur</b> averages neighbors, an <b>edge detector</b> subtracts one side from the other, and <b>sharpen</b> makes a pixel stand out from its neighbors.',
        idea: 'You can read a kernel before you run it. Look at the signs, then add up the weights. Here is <b>Sobel x</b> on a picture with a circle and a square.',
        facts: () => [['Weights add up to 0', 'With bias 0, flat areas give 0. Sobel, Prewitt, Laplacian and Outline find <b>changes</b>.'], ['Weights add up to 1', 'With bias 0, flat areas keep their value. Blur, Sharpen and Emboss give a <b>changed picture</b>.'], ['You choose', 'a ready kernel, or drag the numbers under the picture to make your own'], ['Color pictures', 'have three channels (red, green, blue). Here each one uses the same kernel times its own number, the <b>gain</b>, and the three sums are added. In a trained network, each channel has its own weights.']],
        sym: '“Brighter” in the lab means a <b>larger number</b>, which is drawn with more ink here. A kernel gives its strongest answer where the picture has the same layout as its signs, and the opposite sign for the opposite layout.',
        table: { note: 'Six kernels on the same digit. Blue is positive, orange is negative, the page color is 0. Each map is colored by its own largest size, the number below it (the tile “Largest |y|” in the lab). Click a map to open it.',
          rows: [['d3', 'Digit 3, largest |y|']], cols: TAB, metric: 'largest size', show: s => f2(s), hi: () => false, score: (r, k) => A.absMax(conv('d3', k)), draw: (r, k) => (ctx, w, h, C) => paint(ctx, conv('d3', k), 0, 0, w, C, 'div'),
          set: (r, k) => cell(k), watch: (r, k) => `${KER[k].name}: this kernel ${KER[k].what}. Click a pixel of the map and read its products.` },
        set: (({ m, ...s }) => s)(scn('edges', 0, { mx: 'showdown', kb: 'sobely', q: '17,12' })),
        watch: 'Kernel A is Sobel x, kernel B is Sobel y. At the chosen pixel, on the left edge of the square, only A answers. A map “fires” where it is above half of its own largest value. The tab Classic shows the three versions of the scenario side by side.',
        ask: ['How do you change Sobel x so that a right edge gives a positive number?', () => 'Change every sign. Then a right edge of the ink gives a positive number and a left edge a negative one. After a ReLU, which removes the negative side, you need both versions. That is why the small network in the lab has pairs of edge kernels.'] },

      { id: 'blur', scn: ['blur'], short: 'Blur and sharpen', title: 'Blur and sharpen: what happens to noise', color: 'green', choose: 'the kind of blur and its <b>size</b>',
        def: 'A <b>blur</b> replaces every pixel by an average of its neighborhood. <b>Sharpen</b> does the opposite: it adds the difference between a pixel and its neighbors.',
        idea: 'A photo taken in the dark has <b>noise</b>: every pixel is a little too large or too small, at random. An average lets these errors cancel. A difference lets them pile up.',
        sym: '“noise” is the typical size of the errors (their standard deviation), before (\\(x\\)) and after (\\(y\\)) the kernel. The formula holds when the errors of neighboring pixels have nothing to do with each other. Here they come from a random number for each pixel. In the lab, the number under each version is the noise left: the map of the noisy picture minus the map of the same picture without noise.',
        pick: () => 'Start with 3 × 3. Use 5 × 5 when the noise is strong and the things you look for are large. A Gaussian blur, with more weight in the middle, keeps strokes a little sharper than a box of the same size.',
        good: 'quiet pictures before you look for edges; hiding small details', bad: 'thin lines and small text: a blur removes them together with the noise',
        set: scn('blur', 1),
        watch: 'The strip under the picture shows all four kernels side by side. Click Sharpen: every speck of the background gets stronger. Then click Blur 5×5 and compare the strokes.',
        ask: ['How large must a box blur be to bring the noise down to a tenth?', () => '10 × 10 pixels: it averages 100 pixels, and √(100 · (1/100)²) = 1/10. That is more than a third of this picture’s width, so not much of the 3 would be left. Halving the noise costs four times as many pixels.'] },

      { id: 'color', scn: ['color'], short: 'Color pictures', title: 'Color pictures: three tables at once', color: 'rose',
        def: 'A color picture has three <b>channels</b>: one table of numbers each for red, green and blue. A kernel for color pictures has weights for all three, and adds the three results into <b>one</b> feature map.',
        idea: 'So a kernel can ask about colors, not only about shapes. Our example asks: where is more red than green?',
        sym: '\\(c\\) counts the channels: 1 is red, 2 is green, 3 is blue. \\(x^{(c)}\\) is the table of one channel and \\(w^{(c)}\\) its 3 × 3 kernel. In this lab all three kernels are the same kernel \\(w\\) times a number \\(g_c\\), the <b>gain</b>. In a trained network all 27 weights are free.',
        facts: () => [['Weights', `A 3 × 3 kernel on a color picture has ${W('3 · 9 = 27')} weights, and one bias.`], ['Later layers', 'have more channels, one for every map of the layer before. The same rule holds: one kernel for each map, then add.'], ['1 × 1 kernels', 'are useful too. They look at one place only and mix its channels.'], ['All gains 1', 'adds the three tables. Every bright color gives a large number, so the colors can no longer be told apart.', 'b']],
        set: scn('color', 2),
        watch: 'The disc is strongly positive, the green square negative, and the yellow bar almost gone. Switch to Red only: the bar comes back, because yellow contains red. Then try the three gains yourself.',
        ask: ['Which gains find only the blue triangle?', () => { const X = COLOR(), v = (r, c) => f2(X[2][r][c]); return `0, 0 and 1. In the blue table the triangle has ${v(18, 21)}, and everything else, the background too, has ${v(0, 0)}. A bias of −${v(0, 0)} brings the rest to 0.`; }] },

      { id: 'shape', scn: ['stride', 'wide'], short: 'Stride and dilation', title: 'Stride, padding and dilation', color: 'teal',
        def: 'Three settings decide where the window goes. <b>Dilation</b> spreads its pixels, <b>padding</b> adds zeros around the picture, and <b>stride</b> is how far it jumps. Together they set the size of the map.',
        idea: 'The weights do not change. Only the places where they are used do. Here all three are on: k = 3, d = 2, p = 2, s = 2.',
        sym: '\\(n\\) is the size of the picture (28), \\(k\\) the size of the kernel and \\(m\\) the size of the map, each counted along one side. The half brackets \\(\\lfloor\\cdot\\rfloor\\) mean “round down”: a window that does not fit is dropped. The sizes on the right are for a 3 × 3 kernel with dilation 1, and stride 1 unless it says otherwise.',
        facts: () => [['Valid', `p = 0. The map shrinks: 28 → ${size(1, 'valid')}.`], ['Same', `p = ⌊d(k − 1)/2⌋. With stride 1 and an odd k the size stays: 28 → ${size(1, 'same')}.`], ['Full', `p = d(k − 1). Every overlap counts: 28 → ${size(1, 'full')}.`], ['Stride 2', `cuts the size about in half: 28 → ${size(2, 'same')} with same padding, ${size(2, 'valid')} without. Less work later, less detail.`, 'g'], ['Watch out', 'zeros next to a non-zero border look like an edge, and each dilated window skips the pixels in its gaps.', 'b']],
        set: scn('stride', 1), run: 'Slow',
        watch: 'The window jumps two pixels at a time and starts in the zeros. Under the picture, the lab works out the same size formula. Set dilation to 2 as well: that is the example of this lesson. The scenario “A wider view” compares dilation with a larger kernel.',
        ask: ['Set dilation 1, stride 3 and no padding. Is every pixel of the picture used?', () => { const m = size(3, 'valid'), last = (m - 1) * 3 + 2; return `No. The map has ⌊(28 − 3) / 3⌋ + 1 = ${m} rows. The last window starts at row ${(m - 1) * 3} and ends at row ${last}, so row 27, the last one, is not read. The same happens to the last column.`; }] },

      { id: 'padding', scn: ['padding'], short: 'Padding', title: 'What padding does to the border', color: 'purple', choose: '<b>valid</b>, <b>same</b> or <b>full</b>',
        def: '<b>Padding</b> puts rings of zeros around the picture before the kernel slides over it. It decides how large the map is, and what the pixels at the border mean.',
        idea: 'A window needs neighbors on every side, but a border pixel has none on one side. We can skip it, or invent the missing neighbors. Zeros are the usual invention, and they leave a trace.',
        sym: '\\(n = 28\\) is the size of the picture, \\(k = 5\\) the size of the kernel, \\(p\\) the number of rings and \\(m\\) the size of the map. These formulas are for stride 1 and dilation 1. The kernel is the 5 × 5 Gaussian blur of the lab; its 25 weights add up to 1.',
        pick: () => 'Same padding is the usual choice inside a network: the size stays, so you can stack as many layers as you like. Valid never mixes in zeros, but every layer cuts off a rim. Full is rare.',
        good: 'same: deep networks, and pictures whose border is empty anyway', bad: 'same: a bright picture right up to its border, because the zeros look like a dark frame',
        set: scn('padding', 1),
        watch: 'The right rim of the map is paler than the picture, although the picture is bright there. In the strip, compare the size and the rim of the three versions. Then click a pixel of the last column and count its zeros.',
        ask: ['Ten layers of 5 × 5 kernels with valid padding. What is left of a 28 × 28 picture?', () => 'Nothing. Every layer cuts off 4 rows and 4 columns: 28, 24, 20, 16, 12, 8, 4. After six layers the map is 4 × 4, and a 5 × 5 window no longer fits. With same padding every layer keeps 28 × 28.'] },

      { id: 'pool', scn: ['pool'], short: 'Pooling', title: 'Pooling and the receptive field', color: 'gold', choose: '<b>max</b> or <b>average</b>, and the window size',
        def: '<b>Pooling</b> shrinks a map: each small window becomes one number. The <b>receptive field</b> of a pixel is the part of the original picture that can change it.',
        idea: 'After an edge detector, the exact pixel matters less than the news that there is an edge around here. So keep one number per window.',
        sym: '\\((I,J)\\) is the pooled pixel. Its window starts at row \\(2I\\), column \\(2J\\), because the windows are 2 wide and 2 apart. So \\(u\\) and \\(v\\) are only 0 or 1 here. \\(r\\) is the side of the receptive field, \\(k\\) the window size of this layer. The <b>jump</b> is how many picture pixels lie between two neighbors of the map: all earlier strides multiplied, here 1.',
        pick: () => 'Take max after a ReLU: it passes on the strongest answer. Average gives a smoother map. A 2 × 2 window with stride 2 is the usual choice.',
        good: 'less work in later layers; small shifts matter less; later kernels see a larger part of the picture', bad: 'tasks that need the exact position, such as outlining an object',
        set: scn('pool', 0),
        watch: () => `The top map after the first pooling is the pooled map of this lesson. Click its pixel in row ${ONE0().pool.I}, column ${ONE0().pool.J} (counted from 0) and read the four numbers in the Inspector. Then switch to Average 2×2 and look at the strip: the answers get weaker.`,
        ask: ['What does max pooling forget?', () => { const v = STEPS.pool().v; return `Where in the window the largest number was. Put ${f2(Math.max(...v))} in any other corner of this window and the result is the same. If it moves into the next window, the result does change, so pooling forgives small shifts only.`; }] },

      { id: 'shift', scn: ['shift'], short: 'A shifted picture', title: 'What if the picture moves a little?', color: 'orange',
        def: 'A convolution treats every place alike: when the picture moves, the feature map moves with it (<b>equivariance</b>). Pooling adds a little forgiveness: after a small move, many pooled numbers stay the same (<b>invariance</b>, but only a part of it).',
        idea: 'A 3 is a 3, even when it is written one pixel further to the right. Does the network see the same? Follow the shift through the layers.',
        sym: '\\(x_{r,c}\\) is the picture (row \\(r\\), column \\(c\\)) and \\(x\'\\) the shifted one. A change of 0% means the layer is the same as before, 100% that the difference is as large as the layer itself. The percentages are for all maps of a layer together. Conv 2 is taken after its ReLU.',
        facts: () => { const ch = CHANGE(); return [['Why it shrinks', `From ${Math.round(100 * ch[2])}% to ${Math.round(100 * ch[5])}% here. Pooling keeps numbers whose window did not change, and wide patterns overlap with themselves after a small shift.`], ['More poolings', 'forgive larger shifts, but the exact position is lost', 'g'], ['Not perfect', 'a number that crosses a window border still jumps', 'b'], ['Another way', 'train with shifted copies of the pictures (data augmentation), so that the network learns to ignore the shift']]; },
        set: scn('shift', 1),
        watch: 'Compare the last columns in the strip. Then switch to 4 pixels right: the last maps are the old ones, one column further to the right. The slider “Shift the picture to the right” tries every shift from 0 to 6.',
        ask: ['The change after 4 pixels is larger than after 1. Has the network lost the 3?', () => 'No. The numbers are all still there, one column further right, as step 5 shows. We compare place by place, so a moved map counts as a change. A last layer that looks at all places at once, for example by taking the largest number of each map, would hardly notice.'] },

      { id: 'learn', scn: ['learn'], short: 'Learning a kernel', title: 'Learning a kernel from examples', color: 'rose',
        def: '<b>Learning a kernel</b> means finding the weights from examples instead of choosing them. <b>Gradient descent</b> does it: measure the errors, then change every weight a little so that the total error, the <b>loss</b>, goes down. This works when the change is small enough.',
        idea: 'A kernel is hidden. We get six small pictures of random noise (14 × 14, numbers from −1 to 1) and the maps it makes from them. Can nine random weights become the hidden kernel?',
        sym: '\\(\\hat y\\) is our map and \\(y\\) the right one. \\(x\\) is the pixel that the weight touched. \\(L\\) is the loss, half the mean squared error. \\(M\\) counts the output pixels of all six pictures: 6 · 12 · 12 = 864. The lab shows three of the six. \\(\\eta\\) (eta) is the size of a step. The bias \\(b\\) is updated in the same way as the weights. In the lab, \\(w^*\\) is the hidden kernel; tick “Reveal” to see it.',
        facts: () => { const h = BLOW(); return [['You choose', 'the <b>learning rate η</b>, the <b>momentum β</b> (it keeps part of the last step) and the training pictures'], ['How to pick η', `Raise it until the loss jumps up, then go back. On digits and letters η = 0.25 works, but with η = 0.63 the loss goes from ${f1(h[0])} to ${int(Math.round(h[6]))} in 6 steps.`], ['Learns fast from', 'pictures with a lot of variety, such as noise: they test every weight', 'g'], ['Learns slowly from', 'smooth pictures: neighbors are almost equal, so the weights are hard to tell apart', 'b']]; },
        set: scn('learn', 0), run: 'Slow',
        watch: 'The nine weights drift to their final values while the loss falls. Each thin line in a cell is the path of that weight. Press Compare all to see the four versions in one chart: noise, digits, digits with momentum, and a learning rate that is too large. To see the numbers of this lesson, press Reset and click the learned weight in the middle row, on the right.',
        ask: ['Do the digits and letters teach it as fast?', () => { const n = FOUND().step; return `No. After the same ${n} steps on digits and letters, the worst weight is still off by ${f2(off(DIGITS()))}, against less than 0.001 with noise. In a drawing, neighboring pixels are mostly equal, so many different kernels give almost the same map.`; }] },

      { id: 'net', short: 'A small network', title: 'From one kernel to a network', color: 'blue',
        def: 'A <b>convolutional neural network (CNN)</b> stacks convolution layers, with a ReLU and often pooling in between. Early layers tend to find edges. Later ones combine them into larger shapes.',
        idea: 'Follow the letter E through the lab’s small network. Its kernels are set by hand, not trained, so that you can check what each map means. Only the fourth kernel of step 3 has random weights, for comparison.',
        sym: '\\(h^{(c)}\\) is pooled map number \\(c\\), and \\(w^{(c)}\\) the 3 × 3 weights that read it, so \\(u\\) and \\(v\\) run over 0, 1, 2 again. The second layer has 6 input maps and 4 output maps: 4 kernels of 3 × 3 × 6 weights, and 4 biases. The first layer has no biases in this lab. Conv is short for convolution layer.',
        facts: () => { const w = nWeights(NET()), n = 4 * 25; return [['In total', `${w.c1} + ${w.c2} = ${w.c1 + w.c2} weights and biases. A dense layer (every pixel connected to every output) that makes the ${W(`6 · 676 = ${int(4056)}`)} numbers of step 1 needs ${W(`784 · ${int(4056)} = ${int(784 * 4056)}`)}.`],['To name the letter', `add one small dense layer at the end, from the ${W(`4 · 5 · 5 = ${n}`)} final numbers to one score per letter. For 26 letters: ${W(`${n} · 26 + 26 = ${int(n * 26 + 26)}`)} more. The lab leaves it out.`], ['Training', 'all weights are learned together, with the steps of lesson 10 carried back through every layer (backpropagation).']]; },
        tree: { q: 'What should the layer do?', ways: [
          ['Find', 'How large is the pattern?', [['A few pixels', '3 × 3 kernel', 'blue'], ['Larger', 'more layers', 'purple']]],
          ['Shrink', 'What should the map keep?', [['The strongest', 'max pool', 'gold'], ['The mean', 'average pool', 'teal'], ['Let it learn', 'stride 2', 'green']]],
          ['Widen', 'What may a wider view cost?', [['More weights', '5 × 5 kernel', 'rose'], ['Skipped pixels', 'dilation 2', 'orange'], ['Less detail', 'pool earlier', 'gold']]]] },
        own: '<b>A good first design:</b> 3 × 3 kernels, same padding, stride 1, then a ReLU and 2 × 2 max pooling. Repeat, and use more kernels each time the maps get smaller. Stop when the receptive field covers the thing you want to recognize. Then compare designs on pictures the network has not seen.',
        set: { m: 'net', img: 'lE', bank: 6, np: 'valid', pool: 'max', ps: 2 },
        watch: 'The E goes through the network from left to right (after the ReLU, every map has its own color). In the last column, click the middle pixel of the second map from the top: it is our 6.03, and purple squares show everything it saw. Then choose another letter or paint your own.',
        ask: ['One 5 × 5 kernel or two 3 × 3 layers?', () => { const a = A.rfSize([{ k: 5 }]), b = A.rfSize([{ k: 3 }, { k: 3 }]); return `Both see ${a} × ${b} pixels. With one map in and one out, the 5 × 5 kernel has 25 weights and the two small ones have 18 together. The two layers can also have a ReLU between them, so they can find patterns that one weighted sum cannot. That is why stacks of 3 × 3 kernels are common.`; }] }
    ],
    words: [['pixel', 'one small square of a picture, stored as a number'], ['input', 'the picture that goes into a layer'], ['output, feature map', 'the table of numbers that one kernel makes'], ['kernel (filter)', 'the small table of weights that slides over the picture'], ['weight', 'a number that a pixel is multiplied by'], ['weight sharing', 'using the same weights at every place'], ['bias b', 'one number added to every output of a kernel'], ['window, patch', 'the pixels under the kernel at one place'], ['tap', 'one of the places in the window where a weight reads a pixel'], ['ReLU', 'rectified linear unit: keeps positive numbers, turns negative ones into 0'], ['channel', 'one table of a stack, such as red, green or blue, or one of several feature maps'], ['gain', 'in the lab, a number that the kernel is multiplied by for one color channel'], ['products each', 'how many weight × pixel products one output needs'], ['largest |y|', 'the largest size of an output, whatever its sign'], ['fires', 'in the Showdown: is above half of the largest value of its own map'], ['difference kernel', 'kernel A minus kernel B; it gives the difference of their two outputs before the ReLU'], ['evidence', 'in Inside a pixel: the products, largest first, then the bias; together they add up to z, the number before the ReLU'], ['Prewitt x', 'like Sobel x, but all three rows count the same'], ['Laplacian', 'the four neighbors minus four times the middle: finds spots and thin lines'], ['Outline', 'eight times the middle minus its eight neighbors: finds edges in every direction'], ['Emboss', 'a difference along the diagonal plus the pixel itself; looks like a relief'], ['Identity', 'a kernel that copies the picture'], ['box blur, Gaussian blur', 'a plain average, and an average in which the middle counts more'], ['noise', 'random errors on the pixels; its size here is the standard deviation of the errors'], ['equivariance', 'the picture moves and the map moves along with it'], ['invariance', 'the picture moves and the result stays the same'], ['scenario', 'a ready-made case above the lab, with two to four versions to compare'], ['cross-correlation', 'the exact name of a convolution that does not flip the kernel'], ['jump', 'how many picture pixels lie between two neighbors of a map'], ['epoch, step', 'here one step uses all six training pictures'], ['loss', 'one number for how wrong the maps are; 0 is perfect'], ['log scale', 'an axis on which equal distances mean equal factors; in the lab, each line is ten times the one below it'], ['gradient', 'how fast the loss changes when a weight changes'], ['central difference', 'a check of the gradient: move the weight a little both ways and compare the loss'], ['momentum β', 'keeps part of the last step, so steps in the same direction add up'], ['diverged', 'the loss grew without limit; use a smaller learning rate'], ['Max |w − w*|', 'the error of the worst weight; the lab shows it when you reveal the hidden kernel'], ['final maps', 'the number and size of the maps after the last layer'], ['dense layer', 'a layer in which every input is connected to every output with its own weight'], ['Brush, Eraser, Inspect', 'what the pointer does on the input: adds ink, removes it, or explains the pixel you click; Brush size sets how wide it paints'], ['Your image, Clear', 'use a picture of your own, or start from an empty one'], ['5 × 5 and Custom kernels', 'a wider window with 25 weights, and a kernel whose numbers you set yourself'], ['Custom padding p', 'the number of rings of zeros, when you choose Custom instead of Valid, Same or Full'], ['multiplications', 'the products of all outputs together: outputs times products each'], ['kernels in the first layer', 'how many maps the small network makes first: 4 edge maps, or 6 with spots and blur'], ['pool window 3 × 3, stride 3', 'keeps one number out of nine, so maps shrink faster'], ['Learn a bias too', 'lets b change along with the nine weights; the hidden kernel has none, so b ends near 0'], ['New random start', 'makes new starting weights and new training pictures; Reset repeats the current start'], ['Guess first', 'a quiz: pick the map that a kernel makes, or what it finds, then see the answer'], ['Invert', 'swaps empty and ink: x becomes 1 − x'], ['Redraw by another hand', 'the same digit or letter with a new random slant and wobble; the lab draws them, they are not a dataset']]
  };
  T.lessons.forEach(l => { l.steps = STEPS[l.id]; if (l.id === 'pixel') l.work = COUNT; });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = TAB.map(([k]) => () => conv('d3', k)).concat(FOUND, DIGITS, BLOW, NET, LEFT, CHANGE, Object.keys(STEPS).map(k => () => STEPS[k]()));
  T._check = { STEPS, COUNT, conv, start, off, FOUND, DIGITS, BLOW, NET, size, positive };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).cnn = T;
})();
