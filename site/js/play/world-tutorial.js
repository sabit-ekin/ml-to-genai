/* The tutorial of the World of neurons: the content only (tutorial.js lays it out). Every number on the page is computed here by
   world-algo.js, from the same network that “Show it in the lab” opens (500 training steps, start 1). */
(function () {
  'use strict';
  const A = window.PGA.world, K = PG.tut, { f, rd, same, N: Num, W } = K, once = K.memo(), STEPS = 500;
  const HID = [24, 16], HL = HID.length, OUT = HL + 1;   // the lab's own network: hidden layers, the last of them, the answers
  const TEST = () => A.images('test');

  /* ---------- the runs ---------- */
  const net = s => once('n' + s, () => A.trainer({ hidden: HID, act: 'relu', lr: 0.002, seed: 1 }).run(s)), T0 = () => net(STEPS), N0 = () => T0().N;
  const F0 = () => once('F0', () => A.forward(N0(), TEST().X[0])), R0 = () => once('R0', () => A.route(N0(), F0()));
  const acc = s => once('a' + s, () => A.evaluate(net(s).N, 'test').acc);
  // the picture of “How it learns”: the first of the least certain ones that the network gets wrong
  const HARD = () => once('hard', () => { const N = N0(), q = A.ranking(N).find(r => r.guess !== r.y), x = TEST().X[q.i], F = A.forward(N, x), B = A.backward(N, F, q.y), n = N.sizes[HL]; let i = 0; for (let k = 0; k < n; k++) if (F.a[HL][k] > F.a[HL][i]) i = k; return { q, x, F, B, i, a: F.a[HL][i], d: B.d[OUT][q.y], w: N.W[OUT][q.y * n + i] }; });
  const STEP = h => once('step' + h, () => { const H = HARD(), N = A.copy(N0()); for (let l = 1; l <= N.L; l++) { const n = N.sizes[l - 1]; H.B.d[l].forEach((d, j) => { N.b[l][j] -= h * d; for (let i = 0; i < n; i++) N.W[l][j * n + i] -= h * d * H.F.a[l - 1][i]; }); } return A.forward(N, H.x); });
  const silent = () => once('sil', () => { const z = F0().z[2]; let k = 0; z.forEach((v, j) => { if (v < 0 && v < z[k]) k = j; }); return { j: k, z: z[k] }; });
  // held-out accuracy with one hidden neuron silenced, one layer at a time (the sweep is slow)
  const sweep = l => once('sw' + l, () => Array.from({ length: N0().sizes[l] }, (_, j) => ({ l, j, acc: A.evaluate(N0(), 'test', new Set([A.key(l, j)])).acc })));
  const ALL = () => once('all', () => HID.map((_, k) => k + 1).flatMap(sweep).sort((p, q) => p.acc - q.acc)), safe = () => ALL().filter(q => q.acc >= acc(STEPS)).length;
  const halfOff = () => once('half', () => { const s = new Set(); for (let l = 1; l < OUT; l++) for (let j = 0; j < N0().sizes[l]; j += 2) s.add(A.key(l, j)); return A.evaluate(N0(), 'test', s).acc; });
  const SURV = () => once('surv', () => A.survey(N0()));
  const pc = (v, d) => f(100 * v, d == null ? 1 : d) + '%', pp = (v, d) => (v < 1 && v > 0.9995 ? '>99.9%' : pc(v, d)), low = v => v.toFixed(5), nm = (l, j) => `${l}.${j + 1}`;

  /* ---------- the pictures ---------- */
  // 64 numbers as 8 x 8 tiles: ink (0..1, light to dark) or signed (blue up, orange down)
  const tiles = (V, o) => (ctx, w, h, C) => {
    o = o || {}; const X = V(), s = Math.min(w, h) - 16, x0 = (w - s) / 2, y0 = (h - s) / 2, c = s / 8, m = Math.max(1e-9, ...Array.from(X, Math.abs));
    for (let i = 0; i < 64; i++) { const v = X[i], t = Math.abs(v) / (o.ink ? 1 : m); ctx.fillStyle = o.ink ? PG.mix(C.surface, C.ink, 0.05 + 0.85 * t) : PG.rgba(v < 0 ? C.orange : C.blue, 0.05 + 0.9 * t); ctx.fillRect(x0 + (i & 7) * c + 0.5, y0 + (i >> 3) * c + 0.5, c - 1, c - 1); }
    if (o.mark) { const i = o.mark(); ctx.strokeStyle = C.maroon; ctx.lineWidth = 3; ctx.strokeRect(x0 + (i & 7) * c, y0 + (i >> 3) * c, c, c); }
  };
  const row = (l, j) => () => { const n = N0().sizes[l - 1]; return N0().W[l].slice(j * n, (j + 1) * n); };
  const push = (l, j) => () => { const r = row(l, j)(), a = F0().a[l - 1]; return Array.from(r, (w, i) => w * a[i]); };
  // the whole network, a few neurons per layer
  const whole = (ctx, w, h, C) => {
    const X = [0.1, 0.37, 0.64, 0.92].map(v => v * w), H = [6, 6, 4, 4], col = [C.slate, C.teal, C.purple, C.gold], Y = (l, k) => h * 0.46 + (k - (H[l] - 1) / 2) * Math.min(24, h * 0.13), r = Math.min(7, w * 0.028);
    for (let l = 0; l < 3; l++) for (let a = 0; a < H[l]; a++) for (let b = 0; b < H[l + 1]; b++) { ctx.beginPath(); ctx.moveTo(X[l], Y(l, a)); ctx.lineTo(X[l + 1], Y(l + 1, b)); ctx.strokeStyle = PG.rgba((a * 7 + b * 5 + l) % 3 ? C.blue : C.orange, 0.3); ctx.lineWidth = 1; ctx.stroke(); }
    X.forEach((x, l) => { for (let k = 0; k < H[l]; k++) { if (l) K.node(ctx, x, Y(l, k), r, '', col[l], C); else { ctx.fillStyle = PG.mix(C.surface, C.ink, [0.8, 0.3, 0.6, 0.15, 0.7, 0.4][k]); ctx.fillRect(x - r, Y(l, k) - r, 2 * r, 2 * r); } } });
    [[X[0], 'picture'], [(X[1] + X[2]) / 2, 'hidden'], [X[3], 'answer']].forEach(([x, s]) => PG.text(ctx, s, clampX(x, w), h - 14, { C, size: 12, align: 'center', color: C.ink2 }));
  };
  const clampX = (x, w) => Math.max(26, Math.min(w - 26, x));
  // one neuron: signals → sum → curve
  const neuron = (ctx, w, h, C) => {
    const x = w * 0.56, y = h * 0.47, r = Math.min(w, h) * 0.19;
    [-2, -1, 0, 1, 2].forEach((k, i) => { const up = i !== 1 && i !== 4, y0 = y + k * h * 0.16; PG.arrow(ctx, w * 0.08, y0, x - r - 5, y + k * r * 0.35, { color: up ? C.blue : C.orange }); });
    K.node(ctx, x, y, r, 'Σ', C.purple, C, { size: 20 }); PG.arrow(ctx, x + r + 2, y, w - 8, y, { color: C.gold });
    PG.text(ctx, 'signals in', w * 0.2, h - 14, { C, size: 12, align: 'center', color: C.ink2 }); PG.text(ctx, 'one out', w - 32, h - 14, { C, size: 12, align: 'center', color: C.ink2 });
  };
  const probs = (F, o) => (ctx, w, h, C) => { const P = F().p, top = Array.from(P, (p, k) => [p, k]).sort((a, b) => b[0] - a[0]).slice(0, 4); K.hbars(ctx, w, h, C, top.map(([p, k]) => ({ name: String(k), v: p, text: pp(p, 1), color: o && o.y === k ? C.green : o && o.y != null ? C.slate : C.gold, on: true })), { name: 24, max: 1, num: 52 }); };
  const relu = (z, name) => (ctx, w, h, C) => {
    const v = K.axes(ctx, w, h, C, { x0: -4, x1: 4, y0: -0.4, y1: 4 }, { x: 'sum z', y: 'output a', xt: [[-4, '−4'], [0, '0'], [4, '4']], yt: [[0, '0'], [4, '4']] });
    K.line(ctx, v, [[-4, 0], [0, 0], [4, 4]], C.purple, 3.4); const q = Math.max(-4, z()), a = Math.max(0, z()); K.seg(ctx, v, [q, 0], [q, a], C.gold, 2, [4, 3]); K.dots(ctx, v, [[q, a]], C.gold, { r: 7, stroke: C.ink });
    if (name) K.tag(ctx, v, name(), [q, a], C, q > 1 ? -62 : -14, -16);
  };
  const curve = (s, wt) => (ctx, w, h, C) => {
    const H = T0().hist, v = K.axes(ctx, w, h, C, { x0: 0, x1: STEPS * 1.08, y0: 0, y1: 2.6 }, { x: 'step', y: 'loss', xt: [[0, '0'], [250, '250'], [STEPS, String(STEPS)]], yt: [[0, '0'], [2, '2']] }), P = []; let e = H[0];
    H.forEach((q, i) => { e += (q - e) * 0.15; P.push([i, e]); }); K.line(ctx, v, P, C.line, 2.4); if (s > 0) K.line(ctx, v, P.slice(0, s), C.maroon, 3); K.dots(ctx, v, [P[Math.min(s, P.length - 1)]], C.gold, { r: 6.5, stroke: C.ink });
  };
  // the blame of the last hidden layer's busiest neurons and the answers' own
  const back = (ctx, w, h, C) => {
    const H = HARD(), y = H.q.y, g = H.q.guess, top = Array.from(H.F.a[HL], (a, i) => [a, i]).sort((p, q) => q[0] - p[0]).slice(0, 5), X = [w * 0.24, w * 0.76], Y = k => h * 0.45 + (k - 2) * h * 0.165, YA = [h * 0.26, h * 0.64], M = Math.max(...top.map(t => t[0]));
    top.forEach(([a, i], k) => [y, g].forEach((d, q) => { const up = H.B.d[OUT][d] * a < 0; ctx.beginPath(); ctx.moveTo(X[1], YA[q]); ctx.lineTo(X[0], Y(k)); ctx.strokeStyle = PG.rgba(up ? C.green : C.rose, 0.85); ctx.lineWidth = 1 + 4 * a / M; ctx.setLineDash(up ? [] : [6, 4]); ctx.stroke(); })); ctx.setLineDash([]);
    top.forEach(([, i], k) => K.node(ctx, X[0], Y(k), Math.min(15, h * 0.075), nm(HL, i), C.purple, C, { size: 11 })); [y, g].forEach((d, q) => K.node(ctx, X[1], YA[q], 17, String(d), q ? C.rose : C.green, C, { size: 15 }));
    PG.text(ctx, `layer ${HL}`, X[0], h - 12, { C, size: 12, align: 'center', color: C.ink2 }); PG.text(ctx, 'answers', X[1], h - 12, { C, size: 12, align: 'center', color: C.ink2 });
  };
  const digits = (l, j) => (ctx, w, h, C) => { const V = SURV().byDigit(l, j), v = K.axes(ctx, w, h, C, { x0: -0.6, x1: 9.6, y0: 0, y1: Math.max(...V) * 1.08 }, { x: '', y: 'mean output', xt: V.reduce((o, _, d) => (d % 3 ? o : o.concat([[d, String(d)]])), []) }), bw = 0.72 * v.sx; V.forEach((q, d) => { ctx.fillStyle = PG.rgba(C.teal, 0.85); ctx.fillRect(v.X(d) - bw / 2, v.Y(q), bw, v.Y(0) - v.Y(q)); }); };
  // the first pictures of the test set in rows, the wrong ones framed
  const reads = s => (ctx, w, h, C) => { const n = 5, c = Math.min(w, h) / n, x0 = (w - n * c) / 2, y0 = (h - n * c) / 2, N = net(s).N; for (let q = 0; q < n * n; q++) { const x = TEST().X[q], X = x0 + (q % n) * c + 3, Y = y0 + Math.floor(q / n) * c + 3, p = (c - 6) / 8, ok = A.forward(N, x).guess === TEST().y[q]; for (let i = 0; i < 64; i++) { ctx.fillStyle = PG.mix(C.surface, C.ink, 0.04 + 0.8 * x[i]); ctx.fillRect(X + (i & 7) * p, Y + (i >> 3) * p, p + 0.4, p + 0.4); } ctx.strokeStyle = ok ? C.green : C.rose; ctx.lineWidth = 2.2; ctx.strokeRect(X - 1, Y - 1, c - 4, c - 4); } };
  const right25 = s => { let k = 0; for (let q = 0; q < 25; q++) if (A.forward(net(s).N, TEST().X[q]).guess === TEST().y[q]) k++; return k; };

  /* ---------- worked examples ---------- */
  const eqs = (a, b, n) => (same(a, b, n) ? '=' : '≈');
  const WAY = () => { const [i, j] = R0(), a = F0().a[0][i], w = row(1, j)()[i]; return { i, j, a, w, c: a * w }; };
  const CONN = () => { const q = WAY(), p = rd(q.a, 2) * rd(q.w, 2); return { ok: same(p, q.c, 1), draw: tiles(() => F0().a[0], { ink: true, mark: () => q.i }), alt: 'The picture with one pixel marked',
    intro: `The marked pixel sends ${Num(f(q.a))}. Its connection to neuron ${nm(1, q.j)} has the weight ${Num(f(q.w))}.`, steps: [`What arrives: ${W(`${f(q.a)} · ${f(q.w)} ${eqs(p, q.c, 2)} ${f(q.c)}`)}.`, `If the pixel were empty: ${W(`0 · ${f(q.w)} = 0`)}. Nothing arrives.`, `If the weight were −${f(q.w)}: ${W(`${f(q.a)} · (−${f(q.w)}) ${eqs(p, q.c, 2)} −${f(q.c)}`)}. The same signal would push down.`], so: 'The pixel decides how much is sent. The weight decides what it means for the neuron at the other end.' }; };
  const SUM = () => { const { j } = WAY(), P = A.parts(N0(), F0(), 1, j), b = N0().b[1][j], z = F0().z[1][j], t = P.slice(0, 3).map(p => p.c), rest = P.slice(3).reduce((s, p) => s + p.c, 0), s = t.concat([rest, b]).reduce((u, v) => u + rd(v, 2), 0); return { ok: Math.abs(s - z) < 0.03, draw: tiles(push(1, j)), alt: 'What arrives from every pixel',
    intro: `The picture shows what arrives at neuron ${nm(1, j)} from each of the 64 pixels.`, steps: [`The three strongest: ${W(t.map(v => f(v)).join(' + '))}.`, `The other 61 together: ${Num(f(rest))}.`, `The bias, a number the neuron adds by itself: ${Num(f(b))}.`, `The sum: ${W(`${t.map(v => f(v)).join(' + ')} + ${K.par(rest)} + ${K.par(b)} ${eqs(s, z, 2)} ${f(z)}`)}.`], so: `The sum is z ${eqs(rd(z, 2), z, 6)} ${f(z)}. In the world this is where the bead comes to rest.` }; };
  const SOFT = () => { const Z = F0().z[OUT], P = F0().p, o = Array.from(Z, (z, k) => [z, k]).sort((a, b) => b[0] - a[0]).slice(0, 2), e = o.map(q => Math.exp(rd(q[0], 2) - rd(o[0][0], 2))), rest = Array.from(Z).reduce((s, z, k) => (o.some(q => q[1] === k) ? s : s + Math.exp(z - o[0][0])), 0), t = 1 + rd(e[1], 5) + rd(rest, 5); return { ok: same(e[0] / t, P[o[0][1]], 3), draw: probs(F0), alt: 'The four highest probabilities',
    intro: `The two highest scores are ${Num(f(o[0][0]))} for ${o[0][1]} and ${Num(f(o[1][0]))} for ${o[1][1]}. The other eight are lower still.`, steps: [`Only differences count: ${W(`${f(o[1][0])} − ${f(o[0][0])} = ${f(rd(o[1][0], 2) - rd(o[0][0], 2))}`)}.`, `Take e to that power: ${W(`e⁰ = 1 and e to the ${f(rd(o[1][0], 2) - rd(o[0][0], 2))} ≈ ${low(e[1])}`)}. The other eight give ${Num(low(rest))} together.`, `The share of ${o[0][1]}: ${W(`1 ÷ (1 + ${low(e[1])} + ${low(rest)}) ≈ ${f(e[0] / t, 4)}`)}.`], so: `The network gives ${o[0][1]} a probability of ${P[o[0][1]] > 0.9995 ? 'more than 99.9%' : pc(P[o[0][1]], 1)}. A lead of ${f(rd(o[0][0], 2) - rd(o[1][0], 2), 1)} points is a landslide.` }; };
  const SLOPE = () => { const H = HARD(), p = rd(H.F.p[H.q.y], 2), g = H.a * H.d, r = rd(H.a, 2) * rd(H.d, 2), lr = 0.001, up = -lr * rd(g, 2); return { ok: Math.abs(r - g) < 0.05, draw: back, alt: 'Green lines should grow, rose broken lines should shrink',
    intro: `The picture is a ${H.q.y}, but the network says ${H.q.guess}. Neuron ${nm(HL, H.i)} sends ${Num(f(H.a))} to the answer ${H.q.y}.`, steps: [`Mistake of the answer ${H.q.y}: ${W(`p − 1 = ${f(p)} − 1 = ${f(rd(p - 1, 2))}`)}.`, `Slope of the weight: ${W(`${f(H.a)} · (${f(H.d)}) ${eqs(r, g, 2)} ${f(g)}`)}.`, `One plain step with learning rate 0.001: ${W(`−0.001 · (${f(g)}) ≈ +${f(up, 4)}`)}.`], so: `The weight grows from ${f(H.w, 4)} to ${f(rd(H.w, 4) + rd(up, 4), 4)}. Small, but all ${A.nParams(N0()).toLocaleString('en-US')} numbers move at the same time.` }; };

  const LAB = { signal: 'conn', learn: 'blame', hunt: 'one', time: 'train', duo: 'train', fool: 'blame', conv: 'layers', words: 'start' }, LAST = { deep: 4 };   // the layer of the answers where it is not 3
  const T = {
    title: 'How a network thinks, from the inside',
    lead: 'Nine short lessons, one idea each. You need no earlier knowledge: every word is explained where it first appears, and every number comes from the network in the world above. Start with lesson 1, or pick the one you need.',
    lab: s => { if (LAB[s.mx]) return LAB[s.mx]; if (s.ln === 'w') return 'train'; const g = String(s.go || '').split('.'); if (g[0] === 'layer') return 'layers'; if (g[0] === 'neuron' || g[0] === 'inside') return +g[1] === (LAST[s.h || 'small'] || 3) ? 'answer' : +g[1] === 1 ? 'sum' : +g[1] ? 'gate' : 'conn'; return 'start'; },
    lessons: [
      { id: 'start', short: 'Start here', title: 'What this world is', color: 'slate',
        def: 'A <b>neural network</b> is a machine for turning numbers into other numbers. It is built from many small, equal parts, the <b>neurons</b>, in <b>layers</b>. The lines between them are the <b>connections</b>.',
        idea: () => `The world above is one real network. It reads handwritten digits. It has ${N0().sizes.slice(1).reduce((a, b) => a + b)} neurons and ${A.nWeights(N0()).toLocaleString('en-US')} connections, and it really computes: the brightness of every neuron, the color of every line and every number come from its calculations.`,
        film: () => [[tiles(() => F0().a[0], { ink: true }), '<b>The picture.</b> 8 × 8 pixels. Each is a number from 0 (empty) to 1 (full of ink).'], [whole, '<b>The layers.</b> The numbers pass two hidden layers. “Hidden” only means: neither input nor answer.'], [neuron, '<b>One neuron.</b> It adds up everything that arrives and sends one number on.'], [probs(F0), '<b>The answers.</b> Ten neurons, one for each digit. The highest probability wins.']],
        how: ['<b>Cinema:</b> the world starts with it and shows a larger network than yours. Lean back and watch. A click ends it.', '<b>Explore:</b> click a neuron to fly there, click it again to go in. Drag to look around. Scroll or pinch to move. Esc steps out.', '<b>Follow the signal:</b> a guided ride from one pixel to the answer.', '<b>How it learns:</b> the way back, from the mistake to the weights.', '<b>Missions:</b> five things to find.', '<b>More:</b> experiments and other worlds, among them a network of sliding filters and a transformer, stage by stage from the text to the next word.','<b>The card on the right</b> shows the formula of the place where you are, with its real numbers.'],
        set: { tr: STEPS }, watch: 'The network is trained. Drag to turn the world, then click any bright neuron. The map at the lower left shows where you are.',
        ask: ['Do real brains look like this?', () => 'No. The idea was inspired by nerve cells, but an artificial neuron is only a small formula: multiply, add, bend. The round shape, the skin and the light are ours, to make the numbers visible.'] },

      { id: 'conn', short: 'Connections', title: 'A connection multiplies', color: 'blue',
        def: 'Every connection has one number, its <b>weight</b>. Whatever travels through the connection is multiplied by it.',
        idea: 'A <b>positive</b> weight (blue) lets the signal push the next neuron up. A <b>negative</b> weight (orange, broken line) turns it into a push down. A weight near 0 lets almost nothing through.',
        film: () => { const q = WAY(); return [[tiles(() => F0().a[0], { ink: true, mark: () => q.i }), `<b>The sender.</b> The marked pixel sends ${f(q.a)}.`], [tiles(row(1, q.j), { mark: () => q.i }), `<b>The weights of neuron ${nm(1, q.j)}.</b> One per pixel. ${K.dot('blue', 'up')}, ${K.dot('orange', 'down')}. The marked one is ${f(q.w)}.`], [tiles(push(1, q.j), { mark: () => q.i }), `<b>What arrives.</b> Pixel times weight. Empty pixels send nothing, so their weights do not matter now.`]]; },
        tex: 'c_{ji} = w_{ji}\\,a_i', sym: '\\(a_i\\) is what neuron or pixel \\(i\\) sends, \\(w_{ji}\\) the weight from \\(i\\) to \\(j\\), and \\(c_{ji}\\) what arrives at \\(j\\).', work: CONN,
        set: { tr: STEPS, mx: 'signal' }, watch: 'Press Next until you ride through the connection and stop at the ring. Turn the weight with the slider and read what the network says now. Undo your change in the card on the right.',
        ask: ['The network was trained. Which numbers did the training change?', () => 'Only the weights and one more number per neuron, the bias (lesson 3). The number of neurons and the lines between them stay as they were built.'] },

      { id: 'sum', short: 'Adding up', title: 'A neuron adds everything up', color: 'purple',
        def: 'A <b>neuron</b> adds up all signals that arrive and one number of its own, the <b>bias</b>. The result is called <b>z</b>.',
        idea: 'So a neuron asks one question: how well does what I see fit my weights? In the first layer you can look at the answer: the weights form a picture of what the neuron hopes to find.',
        film: () => { const { j } = WAY(); return [[tiles(row(1, j)), `<b>Its wish list.</b> ${K.dot('blue', 'Blue')}: “I want ink here.” ${K.dot('orange', 'Orange')}: “No ink, please.”`], [tiles(() => F0().a[0], { ink: true }), '<b>What it sees.</b> The picture of this example.'], [tiles(push(1, j)), `<b>Wish times picture.</b> More blue than orange, so the sum is positive: ${f(F0().z[1][j])}.`]]; },
        tex: 'z_j = \\sum_i w_{ji}\\,a_i + b_j', sym: '\\(\\sum_i\\) means: add this up for all inputs \\(i\\). \\(b_j\\) is the bias. A positive bias makes the neuron easy to wake, a negative one makes it hard.', work: SUM,
        set: () => ({ tr: STEPS, go: `inside.1.${WAY().j + 1}` }), watch: 'You are inside the neuron of this lesson. Press “Add it up”: every signal pushes the bead, the strongest first. Then look back at the wall where they arrive.',
        ask: ['Two different pictures can give the same sum. Is that a problem?', () => 'It is a limit of one neuron: it reports only a single number. That is why a layer has many neurons with different weights. Together they can still tell the pictures apart.'] },

      { id: 'gate', short: 'The gate', title: 'The curve decides what leaves', color: 'orange',
        def: 'An <b>activation function</b> turns the sum z into the output a. Here it is <b>ReLU</b> (rectified linear unit): below zero nothing leaves, above zero the sum passes unchanged.',
        idea: 'You see it as a gate. If the bead rests left of zero, the gate is shut and the neuron is <b>silent</b>. Without this bend, all layers together could do no more than one single layer.',
        film: () => { const { j } = WAY(), s = silent(); return [[relu(() => F0().z[1][j], () => `a = ${f(F0().a[1][j])}`), `<b>Open.</b> Neuron ${nm(1, j)}: the sum ${f(F0().z[1][j])} is positive and passes.`], [relu(() => s.z, () => 'a = 0'), `<b>Shut.</b> Neuron ${nm(2, s.j)}: the sum ${f(s.z)} is negative, so 0 leaves.`]]; },
        tex: 'a = \\max(0, z)', sym: '\\(\\max(0, z)\\) is the larger of 0 and \\(z\\).',
        facts: () => [['Silent now', `${A.quiet(N0(), F0())} of the ${HID.reduce((a, b) => a + b)} hidden neurons send 0 for this picture.`], ['Good side', 'only a part of the network works on each picture, and the slope of an open gate is 1, which makes learning easy', 'g'], ['Bad side', () => `some neurons can get stuck: ${A.dead(N0(), SURV()).length} of them are silent for all 1,000 training pictures. They get no slope and cannot learn their way back.`, 'b'], ['Other curves', 'Open “Build another network” and choose tanh or sigmoid. Then no gate is ever fully shut.']],
        set: () => ({ tr: STEPS, go: `inside.2.${silent().j + 1}` }), watch: 'This neuron is silent. The bead rests on the left, the gate is shut and no light goes out. Step outside and compare it with a bright neighbor.',
        ask: ['A neuron sends 0. Does that mean it has nothing to say?', () => 'No. “What I look for is not here” is information too, and the next layer is built to use it. The same neuron may be loud for another digit.'] },

      { id: 'layers', short: 'Layers', title: 'Many neurons side by side', color: 'teal',
        def: 'A <b>layer</b> is a group of neurons that all receive the same signals, each with its own weights. A <b>deep</b> network has several layers, one after the other.',
        idea: 'The first layer compares the picture with simple patterns. The next layer does not see the picture at all. It sees only how well those patterns fit, and combines them.',
        film: () => { const t = Array.from(F0().a[1], (a, j) => [a, j]).sort((p, q) => q[0] - p[0]).slice(0, 3); return t.map(([a, j]) => [tiles(row(1, j)), `<b>Neuron ${nm(1, j)}</b> sends ${f(a)} for this picture.`]).concat([[digits(HL, ALL()[0].j), `<b>Neuron ${nm(HL, ALL()[0].j)}</b>, deeper inside: its mean output for each digit. It answers to some digits and not to others.`]]); },
        tex: '\\mathbf a^{(l)} = f\\!\\left(\\mathbf W^{(l)}\\,\\mathbf a^{(l-1)} + \\mathbf b^{(l)}\\right)', sym: 'All neurons of layer \\(l\\) in one line. \\(\\mathbf a^{(l)}\\) lists their outputs, \\(\\mathbf W^{(l)}\\) is a table with one row of weights per neuron, \\(\\mathbf b^{(l)}\\) lists the biases, \\(f\\) is the curve.',
        facts: () => { const s = N0().sizes; return [['Layer 1', `${s[1]} neurons × ${s[0]} inputs = ${(s[0] * s[1]).toLocaleString('en-US')} weights`], ['Layer 2', `${s[2]} × ${s[1]} = ${(s[2] * s[1]).toLocaleString('en-US')}`], ['Answers', `${s[3]} × ${s[2]} = ${s[3] * s[2]}`], ['All together', `${A.nWeights(N0()).toLocaleString('en-US')} weights and ${s[1] + s[2] + s[3]} biases: ${A.nParams(N0()).toLocaleString('en-US')} numbers that can learn`, 'g']]; },
        set: { tr: STEPS, go: 'layer.1' }, watch: 'All neurons of this ring see the same picture. Click several and compare their wish lists in the card. Then press “Layer →” and go deeper.',
        ask: ['Can we say in words what every deep neuron looks for?', () => 'Usually not. Some answer clearly to a few digits, most to a mixture. Finding out what the parts of large networks do is a field of research of its own, called interpretability.'] },

      { id: 'answer', short: 'The answer', title: 'From ten scores to one answer', color: 'gold',
        def: '<b>Softmax</b> turns the ten scores of the last layer into <b>probabilities</b>: numbers between 0 and 1 that add up to 1.',
        idea: 'It takes e to the power of each score and divides by the sum. A small lead in the scores becomes a clear lead in the probabilities.',
        film: () => { const Z = F0().z[OUT], P = F0().p, top = Array.from(Z, (z, k) => [z, k]).sort((a, b) => b[0] - a[0]).slice(0, 4), g = top[0][1]; let r = 0; Z.forEach((v, k) => { if (k !== g) r += Math.exp(v); });
          return [[(ctx, w, h, C) => K.hbars(ctx, w, h, C, top.map(([z, k]) => ({ name: String(k), v: z, text: f(z), on: true })), { name: 24, num: 48 }), '<b>The scores.</b> The four highest sums z. They can be any numbers, also negative ones.'], [probs(F0), '<b>The probabilities.</b> After softmax the leader has almost everything.'],
            [(ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: -4, x1: 13, y0: 0, y1: 1.1 }, { x: `score of ${g}`, y: 'probability', xt: [[-4, '−4'], [4, '4'], [12, '12']], yt: [[0, '0'], [1, '1']] }), q = z => Math.exp(z) / (Math.exp(z) + r); K.curve(ctx, v, q, C.purple, 3.4); K.dots(ctx, v, [[Z[g], P[g]]], C.gold, { r: 7, stroke: C.ink }); }, `<b>The curve of answer ${g},</b> if the other nine scores stay as they are. This is what you see inside that neuron.`]]; },
        tex: 'p_j = \\frac{e^{z_j}}{\\sum_k e^{z_k}}', sym: '\\(z_j\\) is the score of digit \\(j\\), \\(p_j\\) its probability, \\(e\\approx 2.718\\).', work: SOFT,
        facts: () => [['Adds up to 1', 'so more for one digit always means less for the others'], ['Good at', 'choosing one of several classes', 'g'], ['Struggles with', 'saying “none of these”: there is no eleventh answer', 'b']],
        own: '<b>Sure is not the same as right.</b> The network shares 100% among the ten digits, whatever you show it. Draw a letter or a cat: it will still name a digit, often with confidence.',
        set: () => ({ tr: STEPS, go: `inside.${OUT}.${F0().guess + 1}` }), watch: 'You are inside the winning answer. The curve shows its probability if only its own score changed. Step out and look at the ten bars.',
        ask: ['Why not simply take the highest score?', () => 'For the final answer you could, and it would be the same digit. The probabilities are needed for training: they tell how wrong a wrong answer is.'] },

      { id: 'train', short: 'Training', title: 'How the weights find their values', color: 'green',
        def: '<b>Training</b> means: show a picture, measure the mistake, move every weight a little so that the mistake shrinks, and repeat. The size of the mistake is called the <b>loss</b>.',
        idea: 'At the start all weights are random and the network guesses. Nobody tells a neuron what to look for. The patterns you see in the weights appear by themselves, because they make the loss smaller.',
        film: () => [[reads(0), `<b>Step 0.</b> ${right25(0)} of these 25 new digits are right (green frame). On all 200: ${pc(acc(0))}.`], [reads(100), `<b>Step 100.</b> ${right25(100)} of 25. On all 200: ${pc(acc(100))}.`], [reads(STEPS), `<b>Step ${STEPS}.</b> ${right25(STEPS)} of 25. On all 200: ${pc(acc(STEPS))}.`], [curve(STEPS), '<b>The loss</b> falls fast at first, then slowly.']],
        facts: () => [['One step', '20 pictures at a time (a mini-batch), then one small change of all weights'], ['One epoch', `${T0().per} steps: every one of the 1,000 training pictures was used once`], ['New digits', 'The accuracy is measured on 200 other pictures that are never used for training.', 'g'], ['Learning rate', 'How large each step is. Choose “Far too fast” under “Build another network” and see what happens.', 'b']],
        set: { ln: 'w' }, run: 'Normal', watch: 'The lines now show the weights themselves. Watch them grow out of a gray fog while the loss falls. Then open “Watch it grow” under More and drag the time line back and forth.',
        ask: ['Would a second training from another random start give the same weights?', () => 'No. The accuracy would be about the same, but other neurons would do other jobs. Compare two of them in “Two worlds” under More.'] },

      { id: 'blame', short: 'Going back', title: 'Every weight gets its share of the blame', color: 'rose',
        def: '<b>Backpropagation</b> computes for every weight how the loss would change if this weight grew a little. This number is the <b>slope</b> or <b>gradient</b>.',
        idea: 'It starts at the answers, where the mistake is known, and walks backward through the same connections. Each neuron collects blame from the neurons it talked to, in proportion to the weights.',
        film: () => { const H = HARD(), y = H.q.y; return [[tiles(() => H.x, { ink: true }), `<b>A hard one.</b> It is a ${y}.`], [probs(() => H.F, { y }), `<b>The mistake.</b> The right answer ${y} got only ${pc(H.F.p[y], 0)}.`], [back, `<b>The way back.</b> ${K.dot('green', 'Whole line: grow')}. ${K.dot('rose', 'Broken line: shrink')}. The thicker, the more.`], [probs(() => STEP(0.001), { y }), `<b>After one small step,</b> 0.001 × slope for every weight: ${pc(STEP(0.001).p[y], 0)}.`]]; },
        tex: '\\frac{\\partial L}{\\partial w_{ji}} = \\delta_j\\,a_i', sym: '\\(L\\) is the loss. \\(\\delta_j\\) is the blame of neuron \\(j\\): the slope of \\(L\\) with respect to its sum \\(z_j\\). For an answer it is \\(p_j - 1\\) if \\(j\\) is right and \\(p_j\\) if not.', work: SLOPE,
        own: '<b>What the lab uses.</b> It averages the slopes of 20 pictures and lets Adam, a common optimizer, choose a suitable step for each weight. The direction comes from the slopes, as in this example.',
        set: { tr: STEPS, mx: 'learn' }, watch: 'The picture is one the network gets wrong or is least sure about. Press Next and watch the blame run from the answers back to the picture. The same slopes can be turned against the network: try “Fool the network” under More.',
        ask: ['Which weights get no slope at all?', () => 'Those whose sender was silent (a = 0) and those that lead into a silent neuron. They had no part in this answer, so there is nothing to blame them for.'] },

      { id: 'one', short: 'One of many', title: 'How important is one neuron?', color: 'purple',
        def: 'To <b>silence</b> (or ablate) a neuron means to set its output to 0 and look at what changes. It is a simple test of what a part does.',
        idea: () => `It depends on the neuron. For ${safe()} of the ${ALL().length} hidden neurons, silencing that one alone does not lower the accuracy on new digits at all. The most important one takes ${pc(acc(STEPS) - ALL()[0].acc, 0).replace('%', '')} percentage points with it.`,
        film: () => { const q = ALL()[0]; return [[digits(q.l, q.j), `<b>The most important one,</b> neuron ${nm(q.l, q.j)}: its mean output for each digit.`], [(ctx, w, h, C) => K.hbars(ctx, w, h, C, [['all', acc(STEPS), C.teal], ['one off', q.acc, C.gold], ['half off', halfOff(), C.rose]].map(([name, v, color]) => ({ name, v, text: pc(v), color, on: true })), { name: 58, max: 1, num: 50 }), `<b>Right on new digits:</b> with all neurons, without neuron ${nm(q.l, q.j)}, and without every second hidden neuron.`], [(ctx, w, h, C) => { const L = ALL(), lo = Math.floor(L[0].acc * 20) / 20, v = K.axes(ctx, w, h, C, { x0: 0, x1: L.length * 1.08, y0: lo, y1: 1 }, { x: 'neurons, sorted', y: 'right without it', yt: [[lo, pc(lo, 0)], [1, '100%']], xt: [[0, '1'], [L.length, String(L.length)]] }); K.seg(ctx, v, [0, acc(STEPS)], [L.length, acc(STEPS)], C.ink2, 1.4, [5, 4]); K.line(ctx, v, L.map((u, i) => [i + 0.5, u.acc]), C.purple, 3); }, '<b>All of them,</b> one at a time. The broken line is the full network.']]; },
        facts: () => [['Size matters', 'This network is small, so there are few others to step in. In “72 · 48 · 28” many neurons do similar work, and most of them can be missing one at a time without much harm.', 'g'], ['Limits', `Without every second hidden neuron only ${pc(halfOff())} are right.`, 'b'], ['Careful', 'Silencing shows that a neuron matters. It does not say in words what the neuron does.']],
        set: { tr: STEPS, mx: 'hunt' }, watch: 'Five missions. The last one asks you to change the answer by silencing a single neuron. “Hint” helps, “Next mission” skips.',
        ask: ['Real applications use this. Where?', () => 'In pruning: parts that hardly matter are removed, so the network becomes smaller and faster. In research, silencing is used to find out which parts of a large network a behavior depends on.'] }
    ],
    words: [['Activation function', 'the curve that turns the sum of a neuron into its output'], ['Bias', 'a number every neuron adds to its sum'], ['Epoch', 'one pass through all training pictures'], ['Gradient, slope', 'how the loss changes when one weight grows a little'], ['Hidden layer', 'a layer between the input and the answers'], ['Loss', 'one number for how wrong the answer is; 0 is perfect'], ['Neuron', 'multiply, add, bend: one small formula'], ['Output', 'the number a neuron sends on, a'], ['Softmax', 'turns scores into probabilities that add up to 1'], ['Weight', 'the number of a connection; it multiplies what passes through']],
    warm: [T0, F0, SURV, () => sweep(2), () => sweep(1), halfOff, () => acc(0), () => acc(100), HARD, () => STEP(0.001)]
  };
  T.lessons.forEach(l => { const g = l.set; let v = null; Object.defineProperty(l, 'set', { get: () => v || (v = Object.assign({ h: 'small' }, typeof g === 'function' ? g() : g)), enumerable: true }); });
  (window.PG_TUT = window.PG_TUT || {}).world = T;
})();
