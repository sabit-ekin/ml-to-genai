/* The tutorial of the Neural network designer: the content only (tutorial.js lays it out). Shapes, weights and advice are computed
   here with designer-algo.js for the same designs the "Show it in the lab" buttons open. Scores and loss curves come from A.REF:
   full trainings from random start 1, which test_designer.py repeats (a page that trained them all would stand still). */
(function () {
  'use strict';
  const A = window.PGA.designer, NET = A.NET, K = PG.tut, { f, same, N, W, par } = K, once = K.memo(), num = A.num, R = A.REF;
  const pc = (v, d) => (100 * v).toFixed(d == null ? 1 : d) + '%', sum = a => a.reduce((s, v) => s + v, 0);
  const pcol = (C, c) => (c === 'maroon' ? C.maroon : C[c]);
  // the designs of the scenarios, counted
  const S = (k, v) => once(k + v, () => { const s = A.scenario(k), i = s.variants.findIndex(x => x.key === v), q = A.fromLink(A.scenarioSet(s, i)); return Object.assign(q, { c: A.compute(q.a, q.d), name: s.variants[i].name }); });
  const set = (k, v, mx) => { const s = A.scenario(k); return Object.assign({}, A.scenarioSet(s, s.variants.findIndex(x => x.key === v)), { sn: k, sv: v, mx }); };
  const adv = (o, part) => A.propose(A.tidy(Object.assign({}, A.START, o))).cards.find(x => x.part === part);
  const data = (id, n) => once('d' + id, () => NET.make(id, n, 1));

  /* ---------- drawing ---------- */
  const T = (ctx, C, s, x, y, o) => PG.text(ctx, s, x, y, Object.assign({ C, size: 12 }, o || {}));
  // the blocks of a design from top to bottom: name on the left, a number or shape on the right
  function stack(ctx, w, h, C, q, right, on) {
    const L = q.c.rows, n = L.length, rh = Math.min(34, (h - 8) / n), y0 = (h - rh * n) / 2;
    L.forEach((r, i) => {
      const col = pcol(C, r.t === 'out' ? 'maroon' : A.LAYERS[r.t].color), y = y0 + i * rh; ctx.beginPath(); ctx.roundRect(6, y + 2, w - 12, rh - 4, 6); ctx.fillStyle = PG.mix(C.surface, col, 0.17); ctx.fill(); ctx.strokeStyle = on === i ? C.ink : col; ctx.lineWidth = on === i ? 2.6 : 1.5; ctx.stroke();
      T(ctx, C, r.t === 'out' ? 'Output' : A.LAYERS[r.t].short(r.L), 13, y + rh / 2, { bold: true }); T(ctx, C, right(r, i), w - 13, y + rh / 2, { align: 'right', mono: true, size: 11.5 });
    });
  }
  const shapeR = r => A.shapeText(r.out), weightR = r => num(r.p + r.frozen);
  // loss after each epoch; list = [[scenario, version, 'train' or 'val', color, dash]]
  function curves(ctx, w, h, C, list, o) {
    const get = (k, v) => R[k].v[v].h, x1 = o.x1 || Math.max(...list.map(q => get(q[0], q[1]).slice(-1)[0][0])), v = K.axes(ctx, w, h, C, { x0: 0, x1, y0: 0, y1: o.y1 }, { x: 'epochs', y: 'loss', xt: [0, x1 * 0.4, x1 * 0.8].map(e => [e, String(Math.round(e))]), yt: o.yt.map(e => [e, String(e)]) });
    K.clip(ctx, w, h, () => list.forEach(([k, vr, part, col, dash]) => K.line(ctx, v, get(k, vr).filter(e => e[0] <= x1).map(e => [e[0], Math.min(o.y1, e[part === 'train' ? 1 : 2])]), C[col], 2.5, dash)));
    (o.names || []).forEach(([s, x, y, col]) => T(ctx, C, s, v.X(x), v.Y(y), { bold: true, halo: true, color: C[col], size: 11.5 }));
  }
  // names of the simple models, and bars for them and the versions of a scenario
  const BN = { const: 'Constant guess', linear: 'Linear model', trees: 'Boosted trees', nb: 'Naive Bayes' };
  const scores = (k, m) => Object.keys(R[k].base).map(b => ({ name: BN[b], v: R[k].base[b][m], color: 'slate', on: false })).concat(Object.keys(R[k].v).map((v, i) => ({ name: S(k, v).name, v: R[k].v[v].s[m], color: PG.SCN_COL[i], on: true })));
  // K.hbars with room for the longest name and number, measured
  const hbars = (ctx, w, h, C, L, o) => { const wide = (k, font) => { ctx.font = font; return Math.max(...L.map(q => ctx.measureText(q[k]).width)); }; K.hbars(ctx, w, h, C, L, Object.assign({}, o, { name: Math.ceil(wide('name', '700 12px "Noto Sans", sans-serif')) + 9, num: Math.ceil(wide('text', '700 12px "JetBrains Mono", monospace')) + 8 })); };
  const bars = (ctx, w, h, C, list, show, o) => hbars(ctx, w, h, C, list.map(q => ({ name: q.name, v: q.v, text: show(q.v), color: C[q.color], on: q.on })), o);
  const tab = (head, rows) => `<table><tr>${head.map(x => `<th>${x}</th>`).join('')}</tr>${rows.map(r => `<tr>${r.map((x, i) => `<td${i ? '' : ' style="white-space:nowrap"'}>${x}</td>`).join('')}</tr>`).join('')}</table>`;
  function digit(ctx, x, y, s, D, id, C) { const q = s / 8; for (let a = 0; a < 8; a++) for (let b = 0; b < 8; b++) { ctx.fillStyle = PG.mix(C.surface, C.ink, Math.max(0, Math.min(1, D.X[id][a * 8 + b]))); ctx.fillRect(x + b * q, y + a * q, q + 0.4, q + 0.4); } ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(x, y, s, s); }
  // one window of three motion signals
  function wave(ctx, w, h, C, D, id, o) {
    const x0 = 8, x1 = w - 8, X = t => x0 + (x1 - x0) * t / 31, col = [C.blue, C.orange, C.green], g = (h - 30) / 3;
    (o.box || []).forEach(([a, b, c]) => { ctx.fillStyle = PG.rgba(C[c], 0.22); ctx.fillRect(X(a) - 3, 6, X(b) - X(a) + 6, h - 30); ctx.strokeStyle = C[c]; ctx.lineWidth = 1.8; ctx.strokeRect(X(a) - 3, 6, X(b) - X(a) + 6, h - 30); });
    for (let c = 0; c < 3; c++) { ctx.beginPath(); for (let t = 0; t < 32; t++) { const y = 6 + g * (c + 0.5) - Math.max(-2.4, Math.min(2.4, D.X[id][t * 3 + c])) * g * 0.2; t ? ctx.lineTo(X(t), y) : ctx.moveTo(X(t), y); } ctx.strokeStyle = col[c]; ctx.lineWidth = 2; ctx.stroke(); }
    T(ctx, C, o.text, w / 2, h - 11, { align: 'center', bold: true });
  }
  const KIND = ['slate', 'blue', 'rose', 'gold'];
  function graph(ctx, w, h, C, D, id, o) {
    const n = 12, s = D.links[id], r = Math.min(w, h - 22) / 2 - 16, P = a => [w / 2 + 1.25 * r * Math.cos(2 * Math.PI * a / n), (h - 20) / 2 + r * Math.sin(2 * Math.PI * a / n)];
    for (let a = 0; a < n; a++) for (let b = 0; b < a; b++) if (s[a * n + b] > 0) { const on = o.at === a || o.at === b; ctx.beginPath(); ctx.moveTo(...P(a)); ctx.lineTo(...P(b)); ctx.strokeStyle = on ? C.ink : PG.rgba(C.ink2, o.at == null ? 0.8 : 0.35); ctx.lineWidth = on ? 3 : 1.6; if (!o.nolinks) ctx.stroke(); }
    for (let a = 0; a < n; a++) { const k = [0, 1, 2, 3].find(c => D.X[id][a * 4 + c] > 0.5); K.node(ctx, ...P(a), 10, String(k + 1), C[KIND[k]], C, { fill: 0.4, on: o.at === a, size: 11.5 }); }
    T(ctx, C, o.text, w / 2, h - 11, { align: 'center', bold: true });
  }

  /* ---------- the lessons, step by step ---------- */
  const STEPS = {
    ask() {
      const kinds = [['table', 'Table', 'blue'], ['image', 'Picture', 'teal'], ['text', 'Text', 'orange'], ['series', 'Time series', 'green'], ['graph', 'Graph', 'purple']], fam = k => adv({ kind: k, pre: 'no' }, 'family').value;
      const goals = [['number', 'A number'], ['two', 'Two classes'], ['many', 'Many classes'], ['multi', 'Several labels']], ns = ['100', '1000', '10000'], lay = n => adv({ n }, 'layers').value;
      const dev = [['laptop', 'Laptop'], ['phone', 'Phone'], ['chip', 'Tiny chip']], cnt = d => { const a = A.tidy(Object.assign({}, A.START, { kind: 'image', goal: 'two', px: '64', n: '10000', pre: 'no', dev: d })); return A.compute(a, A.propose(a).d); };
      return { ok: new Set(kinds.map(k => fam(k[0]))).size === 5 && cnt('chip').params < cnt('laptop').params && new Set(ns.map(lay)).size === 3, list: [
        { t: 'Look at the data', d: 'What does one example look like?', alt: 'A type of network for five kinds of data', rule: 'The data decide the type of network.', draw: tab(['One example', 'Type of network'], kinds.map(([k, n, c]) => [K.dot(c, n), fam(k)])),
          n: ['A picture has neighbors, a text has an order, a graph has links. Each type of network makes use of one of these.', 'The table comes from the lab’s own rules, with no pretrained network.'] },
        { t: 'Look at the answer', d: 'What should come out?', alt: 'Output function and loss for four kinds of answers', rule: 'The answer decides output and loss.', draw: tab(['Answer', 'Output', 'Loss'], goals.map(([g, n]) => [n, adv({ goal: g }, 'out').value, adv({ goal: g }, 'loss').value])),
          n: ['These two belong together. A wrong pair trains badly or not at all, and Python often gives no error. Lesson 2 shows why.'] },
        { t: 'Count the examples', d: 'More examples can teach more weights.', alt: 'Layers proposed for four numbers of examples', rule: 'The examples decide the size.', draw: tab(['Rows in the table', 'Layers'], ns.map(n => [num(+n), lay(n)])),
          n: ['With few examples, a large network learns them by heart. This is called <b>overfitting</b>.', 'The sizes are a rule of thumb. Start there, then try half and double.'] },
        { t: 'Check your limits', d: 'Where will the network run?', alt: 'Weights and multiply-adds for three devices', rule: 'The limits can rule out a design.', draw: tab(['Device', 'Weights', 'Work'], dev.map(([k, n]) => [n, num(cnt(k).params), A.human(cnt(k).macs)])),
          n: ['Pictures of 64 × 64 pixels, two classes, 10,000 examples. Work means multiply-adds for one picture: one weight times one input, added to a sum.'] }] };
    },
    output() {
      const z = [2, 1, -1], e = z.map(Math.exp), E = sum(e), p = e.map(v => v / E), e2 = p.map(Math.exp), p2 = e2.map(v => v / sum(e2)), CL = ['class 1', 'class 2', 'class 3'], bar = (v, d) => (ctx, w, h, C) => hbars(ctx, w, h, C, v.map((q, i) => ({ name: CL[i], v: q, text: d ? pc(q) : f(q, 0), color: C[['teal', 'orange', 'gold'][i]], on: i === 0 })), { max: d ? 1 : undefined });
      const L = -Math.log(p[0]), L2 = -Math.log(p2[0]), best = -Math.log(Math.E / (Math.E + 2));
      return { ok: same(sum(p), 1, 9) && same(+f(e[0], 2) + +f(e[1], 2) + +f(e[2], 2), E, 2) && best > 0.5, L, best, list: [
        { t: 'Scores', d: 'The last layer gives one score per class.', alt: 'Three scores: 2, 1 and minus 1', tex: 'z=(2,\\,1,\\,-1)', draw: bar(z), n: ['A score can be any number, also negative. Larger means more likely.', 'The number of classes sets the size of this layer. You cannot choose it.'] },
        { t: 'Softmax', d: 'Make all scores positive and let them add up to 1.', alt: 'The three probabilities after softmax', tex: 'p_c=\\frac{e^{z_c}}{\\sum_j e^{z_j}}', draw: bar(p, 1),
          n: [`The powers: ${W(`${e.map(v => f(v, 2)).join(' + ')} = ${f(E, 2)}`)}`, `Class 1: ${W(`${f(e[0], 2)} / ${f(E, 2)} = ${f(p[0], 3)}`)}`] },
        { t: 'Loss', d: 'Look only at the probability of the true class.', alt: 'The cross-entropy loss as a curve over the probability of the true class', tex: 'L=-\\log p_{\\text{true}}', draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: 0, y1: 4 }, { x: 'p of the true class', y: 'loss', xt: [[0, '0'], [0.5, '0.5'], [1, '1']], yt: [[0, '0'], [2, '2'], [4, '4']] }); K.clip(ctx, w, h, () => K.curve(ctx, v, x => (x < 0.018 ? NaN : -Math.log(x)), C.rose, 2.6)); PG.marker(ctx, v.X(p[0]), v.Y(L), 5.5, 0, C.teal, C.ink, 1.5); T(ctx, C, `loss ${f(L, 2)}`, v.X(p[0]), v.Y(L) - 15, { align: 'center', bold: true, halo: true }); },
          n: [`If class 1 is true: ${W(`−log ${f(p[0], 3)} = ${f(-Math.log(+f(p[0], 3)), 2)}`)}.`, 'This is <b>cross-entropy</b>. Being sure and wrong costs most.'] },
        { t: 'The trap', d: 'Softmax twice makes every answer weak.', alt: 'The probabilities after a second softmax are nearly equal', rule: 'PyTorch’s cross-entropy already contains softmax. Give it the scores.', draw: bar(p2, 1),
          n: [`A second softmax turns ${N(pc(p[0]))} into ${N(pc(p2[0]))}, and the loss grows from ${N(f(L, 2))} to ${N(f(L2, 2))}.`, `Even a perfect answer would keep a loss of ${N(f(best, 2))}. There is no error message. The lab’s code hands over the scores.`] }] };
    },
    house() {
      const p = S('house', 'plan'), b = S('house', 'big'), o = S('house', 'none'), n = R.house.train, r = R.house, H = r.v.big.h, z = H[H.length - 1];
      return { ok: p.c.params === (8 + 1) * 16 + (16 + 1) * 1 && o.c.params === 9 && n === p.c.r.train && z[2] > 4 * z[1] && r.base.linear.rmse < r.v.plan.s.rmse && r.v.plan.s.rmse < r.v.big.s.rmse, list: [
        { t: 'Count the weights', d: 'Every input meets every unit, plus one bias per unit.', alt: 'The two layers of the proposal with their weights', tex: '(\\text{in}+1)\\cdot\\text{out}', draw: (ctx, w, h, C) => stack(ctx, w, h, C, p, r => `${weightR(r)} weights`),
          n: [`Hidden layer: ${W('(8 + 1) · 16 = 144')}. Output: ${W('(16 + 1) · 1 = 17')}. Together ${N(num(p.c.params))}.`, 'A <b>bias</b> is a weight that is added without an input.'] },
        { t: 'Compare with the data', d: 'How many weights share one training house?', alt: 'Trainable weights for three designs next to 210 training houses', tex: '\\frac{\\text{weights}}{\\text{training examples}}', draw: (ctx, w, h, C) => { const L = [['Training houses', n, 'slate'], [o.name, o.c.params, 'green'], [p.name, p.c.params, 'blue'], [b.name, b.c.params, 'orange']]; hbars(ctx, w, h, C, L.map(([name, v, c]) => ({ name, v: Math.log10(v), text: num(v), color: C[c] })), null); },
          n: [`300 houses, but only ${N(n)} train. The others choose the best epoch or test.`, `The large network has ${W(`${num(b.c.params)} / ${n} = ${f(b.c.params / n, 0)}`)} weights for each. The bars grow by the same length for every factor of ten.`] },
        { t: 'Watch two curves', d: 'Training loss falls. Validation loss tells the truth.', alt: 'Training and validation loss of the large network', rule: 'A wide gap means the network learned the houses by heart.', draw: (ctx, w, h, C) => curves(ctx, w, h, C, [['house', 'big', 'train', 'teal'], ['house', 'big', 'val', 'rose', [6, 4]]], { y1: 0.5, yt: [0, 0.2, 0.4], names: [['validation', 45, 0.21, 'rose'], ['training', 45, 0.05, 'teal']] }),
          n: [`The large network after ${z[0]} epochs: training ${N(f(z[1], 3))}, validation ${N(f(z[2], 3))}.`, '<b>Validation</b> examples are never used to change a weight.'] },
        { t: 'Compare with simple models', d: 'The error on 2,000 new houses, in thousands.', alt: 'Typical error of simple models and three networks', rule: 'No simple model, no proof that the network helps.', draw: (ctx, w, h, C) => bars(ctx, w, h, C, scores('house', 'rmse'), v => f(v, 1)),
          n: [`Linear regression wins with ${N(f(r.base.linear.rmse, 1))}. The proposal gets ${N(f(r.v.plan.s.rmse, 1))}, the large network ${N(f(r.v.big.s.rmse, 1))}.`, 'So the honest advice for this table is: do not start with a neural network.'] }] };
    },
    digits() {
      const D = data('digits', 1000), id = D.test.find(i => D.y[i] === 0), c = S('digits', 'conv'), dn = S('digits', 'dense'), r = R.digits, FL = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], out = [];
      for (let a = 0; a < 6; a++) { out.push([]); for (let b = 0; b < 6; b++) { let s = 0; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += FL[i][j] * D.X[id][(a + i) * 8 + b + j]; out[a].push(s); } }
      const bl = c.c.rows[2];
      return { ok: c.c.rows[0].p === (3 * 3 * 1 + 1) * 16 && bl.p === (3 * 3 * 16 + 1) * 32 && dn.c.rows[1].p === (64 + 1) * 64 && r.v.conv.s.acc > r.v.dense.s.acc && r.v.sig.s.acc < r.base.linear.acc, list: [
        { t: 'Slide a filter', d: 'The same nine weights look at every place.', alt: 'A digit, and where its left and right edges are', tex: '(3\\cdot 3\\cdot 1+1)\\cdot 16=160', draw: (ctx, w, h, C) => { const s = Math.min(w / 2 - 14, h - 32), y = (h - 20 - s) / 2; digit(ctx, 8, y, s, D, id, C); ctx.strokeStyle = C.rose; ctx.lineWidth = 2.6; ctx.strokeRect(8 + s / 8, y + s / 4, 3 * s / 8, 3 * s / 8); K.heat(ctx, w, h, C, out, { x: w - s - 12, y: y - 4, w: s + 8, h: s + 8 }); T(ctx, C, 'picture', 8 + s / 2, y + s + 13, { align: 'center', bold: true }); T(ctx, C, 'edges', w - 8 - s / 2, y + s + 13, { align: 'center', bold: true }); },
          n: ['This filter was set by hand: right column minus left column. Teal: darker on the right. Orange: darker on the left.', `A network learns its own filters. Sixteen of them need ${N(160)} weights.`] },
        { t: 'Shrink and repeat', d: 'Pooling keeps the largest of four neighbors.', alt: 'The shapes through the network with convolutions', tex: '(3\\cdot 3\\cdot 16+1)\\cdot 32=4{,}640', draw: (ctx, w, h, C) => stack(ctx, w, h, C, c, shapeR),
          n: ['Read a shape as maps × height × width. The picture gets smaller, and the number of maps grows.', `In all ${N(num(c.c.params))} weights. The dense network has ${N(num(dn.c.params))}, so the size is not what makes the difference.`] },
        { t: 'Avoid deep sigmoids', d: 'Each sigmoid shrinks the learning signal.', alt: 'Loss curves: the network with four sigmoid layers learns slowly', tex: '0.25^4\\approx 0.004', draw: (ctx, w, h, C) => curves(ctx, w, h, C, [['digits', 'conv', 'train', 'blue'], ['digits', 'sig', 'train', 'green', [6, 4]]], { x1: 55, y1: 2.6, yt: [0, 1, 2], names: [['four sigmoids', 14, 2.1, 'green'], ['convolutions', 6, 0.35, 'blue']] }),
          n: ['The slope of a sigmoid is at most 0.25. On the way back through four of them, the signal shrinks to 0.004 or less of its size, apart from the weights.', 'ReLU has slope 1 wherever it is on. This is why it is the usual choice.'] },
        { t: 'Compare', d: `How many of ${r.test} new digits are right?`, alt: 'Accuracy of simple models and three networks', rule: 'Neighbors matter, so filters win.', draw: (ctx, w, h, C) => bars(ctx, w, h, C, scores('digits', 'acc'), v => pc(v), { max: 1 }),
          n: [`Convolutions ${N(pc(r.v.conv.s.acc))}, dense layers ${N(pc(r.v.dense.s.acc))}. The model without a hidden layer already gets ${N(pc(r.base.linear.acc))}.`, `Four sigmoid layers reach ${N(pc(r.v.sig.s.acc))}: deeper, and worse than no hidden layer.`] }] };
    },
    motion() {
      const D = data('motion', 1000), ids = [0, 1, 2].map(k => D.test.find(i => D.y[i] === k)), q = S('motion', 'conv'), dn = S('motion', 'dense'), g = S('motion', 'gru'), r = R.motion, c0 = q.c.rows[0];
      return { ok: c0.p - c0.np === (5 * 3 + 1) * 8 && dn.c.rows[1].p === (32 * 3 + 1) * 32 && r.v.conv.s.acc > r.v.dense.s.acc && r.v.gru.s.acc > r.v.dense.s.acc && r.base.linear.acc < 0.4, list: [
        { t: 'Look at a window', d: 'Three signals over 32 moments. Which one moves first?', alt: 'One window of the motion data', tex: '32\\cdot 3=96\\ \\text{numbers}', draw: (ctx, w, h, C) => wave(ctx, w, h, C, D, ids[0], { text: 'here the first signal leads' }), n: ['The movement can start at any moment. Only the order of the signals counts.', 'The signals are made up, with noise.'] },
        { t: 'Dense layers', d: 'Every moment has its own weights.', alt: 'A window with early and late moments marked in different colors', tex: '(96+1)\\cdot 32=3{,}104', draw: (ctx, w, h, C) => wave(ctx, w, h, C, D, ids[1], { text: 'other weights at every place', box: [[2, 6, 'rose'], [13, 17, 'gold'], [24, 28, 'purple']] }), n: ['What the network learns about moment 5 does not help it at moment 20.', `So it needs more examples. Here it is right on ${N(pc(r.v.dense.s.acc))}.`] },
        { t: 'Filters over time', d: 'A filter of 5 moments slides along.', alt: 'A window with the same filter at three places', tex: '(5\\cdot 3+1)\\cdot 8=128', draw: (ctx, w, h, C) => wave(ctx, w, h, C, D, ids[1], { text: 'the same weights at every place', box: [[2, 6, 'teal'], [13, 17, 'teal'], [24, 28, 'teal']] }), n: ['The average over time at the end asks: did it happen anywhere?', `Another way is a GRU (gated recurrent unit): it reads moment by moment and keeps a memory of ${g.c.rows[0].out.d[1]} numbers.`] },
        { t: 'Compare', d: 'Right answers on 2,000 new windows.', alt: 'Accuracy of simple models and three networks', rule: 'If it can happen anywhere, share the weights.', draw: (ctx, w, h, C) => bars(ctx, w, h, C, scores('motion', 'acc'), v => pc(v), { max: 1 }),
          n: [`The linear model is hardly better than guessing: ${N(pc(r.base.linear.acc))} for three classes.`, `Work per window: ${N(num(q.c.macs))} multiply-adds with filters, ${N(num(g.c.macs))} with the GRU. Its 32 steps must also wait for each other.`] }] };
    },
    spam() {
      const D = data('spam', 1000), id = D.test.find(i => D.y[i] === 1), t = Array.from(D.X[id]).slice(0, 20), b = S('spam', 'bag'), g = S('spam', 'gru'), r = R.spam, V = [[0.9, -0.4], [-0.2, 0.8], [0.5, 0.2]], av = [0, 1].map(j => sum(V.map(v => v[j])) / 3), wd = [...new Set(t.filter(x => x > 0))].slice(0, 3).map(x => NET.WORDS[x]);
      return { ok: b.c.rows[0].p === 5000 * 16 && same(av[0], 0.4, 9) && same(av[1], 0.2, 9) && r.base.nb.acc > r.v.bag.s.acc && r.base.nb.acc > r.v.gru.s.acc && wd.length === 3, list: [
        { t: 'Words become numbers', d: 'A table holds one vector for each word.', alt: 'The words of one message as chips', tex: '5{,}000\\cdot 16=80{,}000', draw: `<p>${t.map(x => (x ? K.tok(NET.WORDS[x], x <= 25 ? 'orange' : x <= 50 ? 'teal' : 'slate') : '')).join('')}</p><p>${K.dot('orange', 'more often in spam')}<br>${K.dot('teal', 'more often in other mail')}</p>`, n: ['This table is called an <b>embedding</b>. Its numbers are learned like all other weights.', `It holds ${N(num(b.c.rows[0].p))} of the ${N(num(b.c.params))} weights.`] },
        { t: 'Average', d: 'Add up the vectors and divide by their number.', alt: 'Three word vectors and their average', tex: '\\bar{\\mathbf v}=\\frac1T\\sum_t \\mathbf v_t', draw: tab(['Word', 'v₁', 'v₂'], wd.map((s, i) => [s, f(V[i][0], 1), f(V[i][1], 1)]).concat([['<b>average</b>', `<b>${f(av[0], 1)}</b>`, `<b>${f(av[1], 1)}</b>`]])),
          n: [`${W(`(${V.map(v => par(v[0], 1)).join(' + ')}) / 3 = ${f(av[0], 1)}`)}`, 'An example with two made-up numbers per word. The order of the words is lost: “not good, bad” equals “not bad, good”.'] },
        { t: 'Or read in order', d: 'A GRU updates a memory after every word.', alt: 'Multiply-adds of the two networks', tex: `\\frac{${A.tnum(g.c.macs)}}{${A.tnum(b.c.macs)}}\\approx ${f(g.c.macs / b.c.macs, 0)}`, draw: (ctx, w, h, C) => hbars(ctx, w, h, C, [{ name: 'Average', v: b.c.macs, text: num(b.c.macs), color: C.blue }, { name: 'GRU', v: g.c.macs, text: num(g.c.macs), color: C.orange }], null), n: ['GRU stands for gated recurrent unit. It can use the order, but it needs about 100 times as many multiply-adds here.', 'More work is worth it only if the order carries the answer.'] },
        { t: 'Compare', d: 'Right answers on 2,000 new messages.', alt: 'Accuracy of simple models and two networks', rule: 'Few texts: count words first, or use a pretrained model.', draw: (ctx, w, h, C) => bars(ctx, w, h, C, scores('spam', 'acc'), v => pc(v), { max: 1 }),
          n: [`Naive Bayes only counts words and wins with ${N(pc(r.base.nb.acc))}. Average: ${N(pc(r.v.bag.s.acc))}, GRU: ${N(pc(r.v.gru.s.acc))}.`, `With ${r.train} training messages there are more than 100 weights for each. A pretrained model has seen far more text, but it does not fit into this page.`] }] };
    },
    molecule() {
      const D = data('ring', 1000), id = D.test.find(i => D.y[i] === 1), s = D.links[id], n = 12, deg = a => sum([...Array(n).keys()].map(b => (s[a * n + b] > 0 ? 1 : 0))), k = a => [0, 1, 2, 3].find(c => D.X[id][a * 4 + c] > 0.5), at = [...Array(n).keys()].find(a => k(a) === 2 && [...Array(n).keys()].some(b => s[a * n + b] > 0 && k(b) === 1)), nb = [...Array(n).keys()].filter(b => s[at * n + b] > 0), mix = [0, 1, 2, 3].map(c => sum(nb.map(b => s[at * n + b] * D.X[id][b * 4 + c])));
      const G = S('molecule', 'gcn'), one = S('molecule', 'one'), no = S('molecule', 'atoms'), r = R.molecule;
      return { ok: at != null && deg(at) === nb.length && G.c.params === no.c.params && G.c.rows[0].p === (4 + 1) * 32 && G.c.rows[1].p === (32 + 1) * 32 && r.v.gcn.s.acc > r.v.one.s.acc && r.v.one.s.acc > r.v.atoms.s.acc && Math.abs(r.v.atoms.s.acc - r.base.linear.acc) < 0.01, list: [
        { t: 'Read the graph', d: 'Twelve atoms of four kinds, and the links between them.', alt: 'A made-up molecule with twelve atoms', rule: 'Is a kind 3 atom linked to a kind 2 atom?', draw: (ctx, w, h, C) => graph(ctx, w, h, C, D, id, { text: 'the answer here is yes' }), n: ['These molecules are made up. The question can only be answered with the links.'] },
        { t: 'Mix with neighbors', d: 'Each atom adds up its own numbers and those of its neighbors.', alt: 'One atom and its neighbors marked', tex: '\\mathbf h_i=\\sum_j s_{ij}\\,\\mathbf x_j', draw: (ctx, w, h, C) => graph(ctx, w, h, C, D, id, { at, text: `the framed atom and ${nb.length - 1} neighbor${nb.length > 2 ? 's' : ''}` }), n: [`Kinds 1 to 4 of the framed atom before: ${W('(0, 0, 1, 0)')}, after: ${W(`(${mix.map(v => f(v, 2)).join(', ')})`)}.`, 'The number for kind 2 is no longer 0: it has seen its neighbor. The weights s get smaller for atoms with many links.'] },
        { t: 'Then a small layer', d: 'The same weights for every atom, twice. Then average.', alt: 'The layers of the graph network with their weights', tex: '(4+1)\\cdot 32=160', draw: (ctx, w, h, C) => stack(ctx, w, h, C, G, r => `${weightR(r)} weights`), n: [`${W(`160 + ${num(33 * 32)} + 33 = ${num(G.c.params)}`)} weights. The number of atoms does not appear, so the network can read molecules of any size.`] },
        { t: 'Compare', d: 'Right answers on 2,000 new molecules.', alt: 'Accuracy of simple models and three networks', rule: 'Without links, only the counts of the atoms are left.', draw: (ctx, w, h, C) => bars(ctx, w, h, C, scores('molecule', 'acc'), v => pc(v), { max: 1 }),
          n: [`Links ignored: ${N(pc(r.v.atoms.s.acc))}, no better than the linear model on atom counts. One graph layer: ${N(pc(r.v.one.s.acc))}. Two: ${N(pc(r.v.gcn.s.acc))}.`, `Two graph layers and the version without links have the same ${N(num(G.c.params))} weights.`] }] };
    },
    scans() {
      const q = ['scratch', 'head', 'last', 'all'].map(v => S('scans', v)), n = q[0].c.r.train, w0 = q[0].c.trainable / n, hd = q[1], ns = ['100', '1000', '10000', '100000'], start = (n, pre) => adv({ kind: 'image', goal: 'two', px: '224', n, pre }, 'start').value;
      return { ok: hd.c.trainable === 512 + 1 && n === 210 && q[3].c.trainable === q[3].c.params && start('100', 'near') !== start('100000', 'far'), list: [
        { t: 'From scratch', d: 'All weights must be learned from your few pictures.', alt: 'Trainable weights of four designs on a scale where each step is ten times more', tex: `\\frac{${A.tnum(q[0].c.trainable)}}{${n}}\\approx ${A.tnum(Math.round(w0))}`, draw: (ctx, w, h, C) => hbars(ctx, w, h, C, [{ name: 'Training scans', v: Math.log10(n), text: num(n), color: C.slate }].concat(q.map((x, i) => ({ name: x.name, v: Math.log10(x.c.trainable), text: x.c.trainable < 1e4 ? num(x.c.trainable) : A.human(x.c.trainable), color: C[PG.SCN_COL[i]] }))), null),
          n: [`300 scans leave ${N(n)} for training. That is about ${N(num(Math.round(w0)))} weights for each scan, even in a modest network.`] },
        { t: 'Borrow a network', d: 'ResNet-18 learned its weights from over a million photos.', alt: 'The pretrained network with a new output layer', rule: 'Edges and textures look alike in most pictures.', draw: (ctx, w, h, C) => stack(ctx, w, h, C, hd, shapeR), n: ['Its early layers find edges and textures. That helps with scans too, although it has never seen one.', `It turns each scan into ${N(512)} numbers.`] },
        { t: 'Replace the output', d: 'A new last layer gives your answer.', alt: 'Share of the weights that train', tex: '(512+1)\\cdot 1=513', draw: (ctx, w, h, C) => hbars(ctx, w, h, C, [{ name: 'Frozen', v: hd.c.frozen, text: A.human(hd.c.frozen), color: C.rose }, { name: 'Trains', v: hd.c.trainable, text: num(hd.c.trainable), color: C.blue }], null), n: ['<b>Frozen</b> means that these weights do not change. Only the new layer learns.', `That is ${W(`513 / ${n} = ${f(513 / n, 1)}`)} weights for each scan.`] },
        { t: 'Then let more move', d: 'With more data, or less similar data, train more layers.', alt: 'What the lab proposes for four numbers of pictures', rule: 'Few pictures: freeze. Many pictures: train more.', draw: tab(['Scans', 'Similar to photos', 'Different'], ns.map(k => [num(+k), start(k, 'near'), start(k, 'far')])), n: ['Weights that are already good get tiny steps: a small learning rate for the old part, a larger one for the new layer.', 'The limits in this table are rules of thumb.'] }] };
    },
    chip() {
      const l = S('chip', 'light'), c = S('chip', 'conv'), x = S('chip', 'flat'), base = 3 * 3 * 8 * 16 + 16, dw = 3 * 3 * 8 + 8, pw = 8 * 16 + 16, bud = 256000;
      return { ok: c.c.rows[1].p - c.c.rows[1].np === base && base === 1168 && l.c.rows[1].p - l.c.rows[1].np === dw + pw && x.c.rows[3].p - x.c.rows[3].np === (4096 + 1) * 128 && x.c.mem8 > bud && c.c.mem8 < bud, dw, pw, base, list: [
        { t: 'A normal filter', d: 'Each of 16 filters looks at all 8 maps.', alt: 'The layers with normal convolutions and their weights', tex: '(3\\cdot 3\\cdot 8+1)\\cdot 16=1{,}168', draw: (ctx, w, h, C) => stack(ctx, w, h, C, c, r => `${weightR(r)} weights`, 1), n: ['Height × width × maps in, plus one bias, for each map out.', 'The picture also counts 32 weights for normalization in this layer: a scale and a shift for each of the 16 maps.'] },
        { t: 'A light filter', d: 'First each map on its own, then mix the maps.', alt: 'Weights of a normal and a light convolution', tex: '80+144=224', draw: (ctx, w, h, C) => hbars(ctx, w, h, C, [{ name: 'Normal', v: base, text: num(base), color: C.orange }, { name: 'Light', v: dw + pw, text: num(dw + pw), color: C.blue }], null), n: [`Each map alone: ${W(`(3 · 3 + 1) · 8 = ${dw}`)}. Mixing: ${W(`(8 + 1) · 16 = ${pw}`)}.`, `Same shapes in and out, with about ${N('1/' + f(base / (dw + pw), 0))} of the weights.`] },
        { t: 'Do not flatten', d: 'A long list into a dense layer is very expensive.', alt: 'The layers of the version with flatten and a dense layer', tex: '(4{,}096+1)\\cdot 128=524{,}416', draw: (ctx, w, h, C) => stack(ctx, w, h, C, x, r => `${weightR(r)} weights`, 3), n: [`${W('16 · 16 · 16 = 4,096')} numbers go in. This one layer holds ${N(pc(x.c.rows[3].p / x.c.params))} of all weights.`, 'The average over the picture gives one number per map and needs no weights at all.'] },
        { t: 'Does it fit?', d: 'With 8-bit numbers, each weight takes one byte.', alt: 'Bytes of weights for three designs next to the limit of 256 KB', rule: 'Weights and working memory must both fit.', draw: (ctx, w, h, C) => hbars(ctx, w, h, C, [['Limit', bud, 'slate'], [l.name, l.c.mem8, 'blue'], ['Normal', c.c.mem8, 'orange'], [x.name, x.c.mem8, 'green']].map(([name, v, k]) => ({ name, v, text: A.bytes(v), color: C[k] })), null), n: [`The proposal takes ${N(A.bytes(l.c.mem8))}, flatten + dense ${N(A.bytes(x.c.mem8))}.`, `While it runs, the chip also keeps the outputs of a layer: here up to ${N(A.bytes(l.c.peak))}.`] }] };
    },
    fraud() {
      const r = R.fraud, w = r.v.weights.s, p = r.v.plain.s, neg = 2058, pos = 42, t = r.base.trees;
      return { ok: neg + pos === r.train && neg / pos === 49 && w.found / w.total > 0.8 && same(w.found / w.alarms, w.precision, 3) && same(p.found / p.alarms, p.precision, 3) && r.base.const.acc === 0.98 && p.ap > w.ap && w.total === 80, list: [
        { t: 'Count the classes', d: 'One payment in 50 is a fraud.', alt: 'Normal and fraudulent payments in the training data', tex: '\\frac{4{,}000-80}{4{,}000}=98\\%', draw: (ctx, W0, h, C) => { const n = 25, m = 20, s = Math.min((W0 - 12) / n, (h - 30) / m), x0 = (W0 - s * n) / 2; for (let i = 0; i < n * m; i++) { const on = i % 50 === 31; ctx.fillStyle = on ? C.rose : PG.rgba(C.slate, 0.3); ctx.fillRect(x0 + (i % n) * s + 0.5, 4 + Math.floor(i / n) * s + 0.5, s - 1.2, s - 1.2); } T(ctx, C, '10 of 500 are frauds', W0 / 2, h - 11, { align: 'center', bold: true }); },
          n: ['The test data have 4,000 payments with 80 frauds.', 'A program that always says “no fraud” is right on 98% and finds nothing. So accuracy is the wrong judge.'] },
        { t: 'Weigh the errors', d: 'Let each fraud count more in the loss.', alt: 'The weight of a fraud and a normal payment in the loss', tex: '\\frac{2{,}058}{42}=49', draw: (ctx, W0, h, C) => hbars(ctx, W0, h, C, [{ name: 'Normal', v: 1, text: '1', color: C.slate }, { name: 'Fraud', v: 49, text: '49', color: C.rose }], null), n: [`The training part has ${N(num(neg))} normal payments and ${N(pos)} frauds. With weight 49 both groups count the same.`, 'The network then gives an alarm much earlier.'] },
        { t: 'Count the alarms', d: 'How many frauds are found, and how many alarms are true?', alt: 'Alarms and frauds found with and without class weights', tex: '\\begin{gathered}\\text{recall}=\\frac{\\text{found}}{\\text{all frauds}}\\\\[3pt]\\text{precision}=\\frac{\\text{found}}{\\text{alarms}}\\end{gathered}', draw: tab(['', 'Weights', 'Plain'], [['Frauds', w.total, p.total], ['Alarms', w.alarms, p.alarms], ['Found', w.found, p.found], ['<b>Recall</b>', pc(w.recall), pc(p.recall)], ['<b>Precision</b>', pc(w.precision), pc(p.precision)]]),
          n: [`With weights: ${W(`${w.found} / ${w.total} = ${pc(w.found / w.total)}`)} are found, but only ${W(`${w.found} / ${w.alarms} = ${pc(w.found / w.alarms)}`)} of the alarms are true.`, `Plain: ${W(`${p.found} / ${p.total} = ${pc(p.found / p.total)}`)} and ${W(`${p.found} / ${p.alarms} = ${pc(p.found / p.alarms, 0)}`)}.`] },
        { t: 'Judge the ranking', d: 'Average precision looks at all alarm levels at once.', alt: 'Average precision of simple models and two networks', rule: 'Choose the metric before you train.', draw: (ctx, W0, h, C) => bars(ctx, W0, h, C, scores('fraud', 'ap').slice(0, 5), v => pc(v)), n: [`Class weights do not rank the payments better: ${N(pc(w.ap))} against ${N(pc(p.ap))}. They mostly move the alarm level.`, `Boosted trees rank best here with ${N(pc(t.ap))}. This is a table, so that is no surprise.`] }] };
    }
  };

  /* ---------- the last lesson: the simple model, the proposal and the best version side by side ---------- */
  const TASK = [['spam', 'Spam or not', 'nb'], ['digits', 'Digits', 'linear'], ['motion', 'Motion', 'linear'], ['molecule', 'Molecules', 'linear']], first = k => A.scenario(k).variants[0].key, pickV = (k, sg) => Object.keys(R[k].v).reduce((a, b) => (sg * R[k].v[b].s.acc > sg * R[k].v[a].s.acc ? b : a)), ver = (k, m) => (m === 'worst' ? pickV(k, -1) : m === 'best' ? pickV(k, 1) : first(k));
  const cell = (k, m) => (m === 'simple' ? R[k].base[TASK.find(t => t[0] === k)[2]].acc : R[k].v[ver(k, m)].s.acc);
  const LS = [
    ['ask', { short: 'From problem to design', title: 'Start with the problem, not with the network', color: 'blue',
      def: 'A <b>network design</b> is the list of all choices you make before training: the layers and their sizes, the output, the loss, and how to train. A <b>weight</b> is a number inside the network that training changes.',
      idea: 'Nobody can tell you the best network for your data in advance. But four questions rule out most of the bad ones. Ask them in this order.',
      set: { mx: 'ask', kind: 'image', goal: 'two', n: '300', px: '224', pre: 'far' }, watch: 'The answers describe 300 scans with two classes. Change “A picture” to “A table row” and watch the number of weights on the left and the questions that turn gray. Then open the Proposal.',
      ask: ['You have 500 rows in a table. Should you design a deep network?', () => `The lab says: ${adv({ n: '300' }, 'verdict').value.toLowerCase()}. ${adv({ n: '300' }, 'verdict').why} Lesson 3 tries it.`] }],
    ['output', { short: 'Output and loss', title: 'The output function and the loss belong together', color: 'teal',
      def: 'The <b>output function</b> turns the last numbers of the network into an answer, for example into probabilities. The <b>loss</b> measures how wrong the answer is. Training makes the loss small.',
      idea: 'Three classes, one example, and the true class is class 1. Follow the three scores to the loss.',
      sym: '\\(z_c\\) is the score of class \\(c\\), \\(p_c\\) its probability, \\(e\\approx 2.718\\), and \\(\\log\\) is the natural logarithm.',
      facts: [['A number', 'no output function, mean squared error'], ['Two classes', 'sigmoid, binary cross-entropy'], ['One of many', 'softmax, cross-entropy'], ['Several labels', 'one sigmoid for each label, binary cross-entropy. Softmax would be wrong: it lets only one label be likely.', 'b']],
      set: { mx: 'edit', kind: 'table', goal: 'multi', n: '3000', ou: 'softmax' }, watch: 'Several labels can be true at once, but the output is softmax. Read the finding under Check on the left, then press its repair button.',
      ask: ['Why does the size of the output layer never appear as a choice?', () => 'It follows from your question: one number for a number or two classes, one per class for many classes, one per label for several labels.'] }],
    ['house', { short: 'Small tables', title: 'House prices: does a network pay off?', color: 'gold', scn: ['house'],
      def: 'A <b>baseline</b> is a simple model that you train first. Your network must beat it, or you do not need the network.',
      idea: 'Three hundred houses, eight columns, one price. Count the weights, watch the curves, then compare with models that train in a second.',
      set: set('house', 'plan', 'try'), run: 'Normal', watch: 'The proposal is training. When it stops, look at the bars: is the blue one shorter than linear regression? Then press “Compare all”.',
      ask: ['When would a network on a table be worth a try?', () => `With many more rows. For 100,000 rows the lab says “${adv({ n: '100000' }, 'verdict').value}”. Even then, train boosted trees first and compare.`] }],
    ['digits', { short: 'Pictures', title: 'Digits: filters that slide over the picture', color: 'blue', scn: ['digits'],
      def: 'A <b>convolution</b> is a layer whose small filters slide over the picture. The same few weights look at every place.',
      idea: 'A dense layer sees a list of 64 numbers and does not know which pixels are neighbors. A filter does.',
      set: set('digits', 'conv', 'edit'), watch: 'Click the blocks from left to right and read the formula for the weights on the right. Then open the version “Deep with sigmoids” and use the repair button.',
      ask: ['Dense layers have fewer weights here. Why are they not better?', () => 'The number of weights is not everything. A filter that finds an edge in one place finds it everywhere. A dense layer must learn that again for each place, and 700 pictures are few for that.'] }],
    ['motion', { short: 'Time series', title: 'Motion signals: a pattern that can start at any time', color: 'teal', scn: ['motion'],
      def: 'A <b>time series</b> is a list of measurements in order. Networks for it share their weights over time: with filters that slide, or with a memory that is updated step by step.',
      idea: 'The same idea as for pictures, with time in place of space. What must be found is the same at every moment, so the weights should be the same too.',
      set: set('motion', 'conv', 'try'), run: 'Normal', watch: 'The version with filters is training. Look at the test windows at the bottom while the marks turn green. Then press “Compare all”: the GRU needs the most time.',
      ask: ['Would a random split into training and test be fine for daily sales?', () => `Not if you predict the future. For time series with a number to predict, the lab proposes: ${adv({ kind: 'series', goal: 'number' }, 'split').value.toLowerCase()}. Otherwise the network sees days that lie after the ones it is tested on.`] }],
    ['spam', { short: 'Texts', title: 'Spam: average the words, or read them in order?', color: 'orange', scn: ['spam'],
      def: 'An <b>embedding</b> is a table with one vector of numbers for each word. It is the first layer of most networks for text.',
      idea: 'A thousand short messages. Compare a network that ignores the order with one that reads word by word, and both with plain counting.',
      sym: '\\(T\\) is the number of words, \\(\\mathbf v_t\\) the vector of word number \\(t\\). Naive Bayes counts how often each word appears in each class.',
      set: set('spam', 'bag', 'plan'), watch: 'Read the banner and the card “Start from”. Then open Ask, allow a pretrained model, and see what changes in the proposal.',
      ask: ['Why does the GRU not win, although it can use the order?', () => 'In these made-up messages the words matter much more than their order. The GRU pays for an ability that it hardly needs, and it has few examples to learn from.'] }],
    ['molecule', { short: 'Graphs', title: 'Molecules: let the links do the work', color: 'green', scn: ['molecule'],
      def: 'A <b>graph</b> is a set of nodes with links between them. In a <b>graph network</b> each node mixes its numbers with those of its neighbors.',
      idea: 'The nodes have no first and no last, so a list or a picture does not fit. The links are part of the data.',
      sym: '\\(\\mathbf x_j\\) holds the numbers of atom \\(j\\), and \\(s_{ij}\\) is the weight of the link between \\(i\\) and \\(j\\). It is 0 without a link. Each atom is also linked to itself.',
      set: set('molecule', 'atoms', 'try'), run: 'Slow', watch: 'This version ignores the links. It has as many weights as the proposal, but the loss gets stuck. Press “Compare all” and look at the bars.',
      ask: ['What does a second graph layer add?', () => 'After one layer an atom knows its neighbors. After two, it also knows something about the neighbors of its neighbors. Too many layers make all atoms look alike.'] }],
    ['scans', { short: 'Pretrained networks', title: 'Few pictures: borrow a network that has already learned', color: 'rose', scn: ['scans'],
      def: '<b>Transfer learning</b> means starting from a network that was trained on other data. A <b>pretrained</b> network brings its weights with it.',
      idea: 'Three hundred scans are far too few for a large network, unless most of its weights are already good.',
      set: set('scans', 'head', 'edit'), watch: 'Click the pretrained block. The panel on the right shows how many of its weights are frozen. Change “Training” and watch the memory for training on the left.',
      ask: ['Why does the lab not train these versions?', () => `One picture costs ${A.human(S('scans', 'head').c.macs)} multiply-adds here, and the pretrained weights would have to be downloaded. A web page is the wrong place, so the lab shows sizes and no scores. The code in Take away runs on a computer with a graphics card.`] }],
    ['chip', { short: 'Tiny devices', title: 'A tiny chip: every weight counts', color: 'slate', scn: ['chip'],
      def: 'A <b>memory budget</b> is the space a network may use. On a small chip, it decides the design more than the accuracy does.',
      idea: 'A camera should wake up when it sees a person. The whole network must fit into 256 KB (kilobytes, 1,000 bytes each). Compare three ways to build it.',
      set: set('chip', 'flat', 'edit'), watch: 'Look at the blue bars: one block holds almost all weights. Press the first repair button under Check and compare the size on the left.',
      ask: ['Does the smaller network also work well?', () => 'The lab cannot know. It counts sizes, and this camera problem is not trained here. In practice you train the small and the normal version and check what the saved memory costs in accuracy.'] }],
    ['fraud', { short: 'Rare classes', title: 'Rare fraud: the metric decides what you get', color: 'purple', scn: ['fraud'],
      def: 'A <b>metric</b> is the number you use to judge the finished network. <b>Recall</b> is the share of frauds that are found; <b>precision</b> is the share of alarms that are true.',
      idea: 'When one class is rare, a network can look excellent and be useless. Follow the counts.',
      set: set('fraud', 'weights', 'try'), run: 'Slow', watch: 'When the training stops, switch “Judge by” from average precision to accuracy, recall and precision. The best model changes with the question.',
      ask: ['Which version should a bank take?', () => 'It depends on the costs. If a missed fraud is expensive and a false alarm only means a short check, take the one with many alarms. If alarms block customers, take the careful one. You can also move the alarm level of either network after training.'] }],
    ['choose', { short: 'Judge and choose', title: 'Is the network better, and what do you try next?', color: 'gold',
      def: '<b>Choosing a design</b> means comparing a few candidates on validation data and testing only the winner.',
      idea: 'Four problems from this lab. The proposal is a start, not a guarantee. Look where it wins and where it does not.',
      table: { rows: TASK.map(t => [t[0], t[1]]), cols: [['simple', 'Simple model', 'slate'], ['plan', 'Proposal', 'blue'], ['best', 'Best version', 'green'], ['worst', 'Weakest version', 'orange']], metric: 'right', score: cell, show: s => pc(s), hi: (s, k) => s >= Math.max(...['simple', 'best'].map(m => cell(k, m))) - 1e-9,
        note: 'Share of right answers on test data; green is the best for that problem. Trained once, from random start 1. Your browser can differ in the last digit. Click a cell to open that problem in the lab.',
        set: (k, m) => set(k, ver(k, m), 'try'), watch: (k, m) => `${A.scenario(k).watch} Press “Compare all” to train every version${m === 'simple' ? ', and compare them with the gray bars of the simple models' : ''}.` },
      tree: { q: 'What do the two loss curves show?', ways: [
        ['Both high', 'Too weak. First try', [['Learning', 'other step size', 'orange'], ['Size', 'more units', 'teal'], ['Type', 'better fit', 'purple']]],
        ['A wide gap', 'Too free. First try', [['Data', 'more examples', 'blue'], ['Brakes', 'dropout, decay', 'rose'], ['Start', 'pretrained', 'green']]]] },
      own: '<b>In practice:</b> train the simple model first. Then train the proposal, change one thing at a time, and keep what lowers the validation loss. Look at the test data once, at the end. If the network does not beat the simple model clearly, keep the simple model: it is easier to explain, faster and cheaper.',
      set: { mx: 'plan', kind: 'series', goal: 'seq', n: '10000' }, watch: 'A new problem: predict the next 12 values of a time series. Read the cards one by one. Which choices follow from the math, and which are rules of thumb? The panel on the right tells you.',
      ask: ['Why not test every candidate on the test data?', () => 'If you pick the best of many on the test data, part of its lead is luck, and the score looks better than it is. Validation data are for choosing, test data for one honest final number.'] }]
  ];
  const TUT = {
    title: 'From your problem to a network',
    lead: 'You need no experience with neural networks. Eleven short lessons follow the order of the lab: understand the problem, choose the parts, count, train and compare. Each one opens its example in the lab above.',
    lessons: LS.map(([id, l]) => Object.assign({ id, aspect: '4/3' }, l, STEPS[id] ? { steps: () => once('steps' + id, STEPS[id]) } : { aspect: '2/1' })),
    lab(s) {
      const byScn = LS.find(([, l]) => l.scn && l.scn.includes(s.sn)); if (byScn) return byScn[0]; if (!s.mx || s.mx === 'ask') return 'ask'; if (s.goal === 'multi') return 'output'; if (s.goal === 'seq' || s.goal === 'gen') return 'choose'; if (s.dev === 'chip') return 'chip';
      return s.kind === 'image' ? (s.pre === 'no' ? 'digits' : 'scans') : s.kind === 'text' ? 'spam' : s.kind === 'series' ? 'motion' : s.kind === 'graph' ? 'molecule' : s.goal === 'two' && s.bal === 'rare' ? 'fraud' : 'house';
    },
    words: [['example', 'one item of your data: a row, a picture, a text, a window of a time series or a graph'], ['class', 'one of the possible answers, such as “spam”'], ['layer', 'one step of the network: numbers in, numbers out'], ['weight', 'a number inside the network that training changes'], ['bias', 'a weight that is added without an input'], ['shape', 'how the numbers of an example are arranged, such as 16 × 8 × 8'], ['multiply-add', 'one weight times one input, added to a sum; the unit of work'], ['activation function', 'a bend between two layers, such as ReLU (rectified linear unit): it keeps positive numbers and sets negative ones to 0'], ['loss', 'how wrong the network is; training makes it small'], ['epoch', 'one pass over all training examples'], ['batch', 'the examples used for one training step'], ['learning rate', 'the size of a training step'], ['training, validation, test', 'three parts of the data: to learn, to choose, and to judge once at the end'], ['overfitting', 'the network learns its examples by heart and does badly on new ones'], ['baseline', 'a simple model that your network must beat'], ['dropout', 'switches off random units during training, against overfitting'], ['weight decay', 'pulls all weights a little towards 0 in every step'], ['early stopping', 'keep the weights from the epoch with the lowest validation loss'], ['pretrained', 'a network that has already learned from other data'], ['frozen', 'weights that do not change during training'], ['recall, precision', 'share of the rare cases that are found, share of the alarms that are true']],
    warm: [() => data('digits', 1000), () => data('motion', 1000), () => data('spam', 1000), () => data('ring', 1000)].concat(Object.keys(STEPS).map(k => () => once('steps' + k, STEPS[k])))
  };
  (window.PG_TUT = window.PG_TUT || {}).designer = TUT;
})();
