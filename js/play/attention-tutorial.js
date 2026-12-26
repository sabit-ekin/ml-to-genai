/* The tutorial of the Attention lab: the content only (tutorial.js lays it out). One small model runs through all lessons: the
   task Reverse, one block, two heads, width 16, seed 1, learning rate 0.01. One place is followed: position 1 of the input, whose
   answer stands at position 4. Lessons 2 to 4 show it before training, because the lab opens an example untrained, so the numbers on the
   page are the numbers in the lab. The trained pictures come from short runs of the lab's own trainer, N steps each. */
(function () {
  'use strict';
  const A = window.PGA.attention, M = window.PGM, K = PG.tut, { f, par, rd, same, N, W } = K, once = K.memo();
  const X = '495768', XS = [...X].map(Number), n = XS.length, I = 1, J = n - 1 - I;   // I looks, J is where its answer stands
  const RX = [8, 5, 7, 6, 9, 4];                                                       // the same digits shuffled: the 9 stands elsewhere and needs another answer
  const LR = 0.01,STEPS_N = 60, SLOW = 0.001;                                         // the lab evaluates every 10 steps, so STEPS_N is a multiple of 10
  const BASE = { task: 'reverse', d: 16, lr: LR }, set = more => Object.assign({}, BASE, { x: X }, more);

  /* ---------- the runs: made as in rebuild() of attention.js, advanced in pieces ---------- */
  const ROWS = [['copy', 'Copy'], ['reverse', 'Reverse'], ['induction', 'Repeat a pattern'], ['max', 'Running maximum']];
  const COLS = [['all', 'Places, sees all', 'blue'], ['none', 'No places, sees all', 'orange'], ['mask', 'Places, causal mask', 'purple']];
  const cellCfg = (t, c) => ({ task: t, pos: c === 'none' ? 'none' : 'learned', causal: c === 'mask' });
  const CFG = { slow: { task: 'reverse', pos: 'learned', causal: false } };
  ROWS.forEach(([t]) => COLS.forEach(([c]) => (CFG[t + c] = cellCfg(t, c))));
  const runs = {}, MAIN = 'reverseall';
  function upTo(id, steps) {
    let r = runs[id];
    if (!r) {
      const tr = A.Trainer(Object.assign({ T: n, d: 16, H: 2, L: 1, mlp: 2 }, CFG[id]), { seed: 1, lr: id === 'slow' ? SLOW : LR, batch: 32, nEval: 100 });
      r = runs[id] = { tr, snap: { 0: tr.m.forward(XS) }, place: [] };
      if (id === MAIN) r.place.push(Array.from(tr.m.posRow(I)));
      if (id === 'reversenone') r.flip = tr.m.forward(RX);  // before training, like snap[0]
    }
    const m = r.tr.m, main = id === MAIN;
    while (m.steps() < steps) {
      r.tr.step(); const s = m.steps();
      if (main) r.place.push(Array.from(m.posRow(I)));
      if (s === STEPS_N || (main && s % 10 === 0)) r.tr.record();
      if (s === STEPS_N || (main && s % 20 === 0)) r.snap[s] = m.forward(XS);
    }
    return r;
  }
  const done = id => upTo(id, STEPS_N), last = id => { const h = done(id).tr.hist; return h[h.length - 1]; };
  const before = () => upTo(MAIN, 0).snap[0], after = () => done(MAIN).snap[STEPS_N];   // the same input, before and after training
  const start = () => upTo(MAIN, 0).tr.hist[0];
  const pats = id => once('pats' + id, () => { const t = done(id).tr; return A.headPatterns(t.m, t.evalSet.slice(0, 60))[0]; });   // 60 sequences, as the lab's card of a head
  // the test of lesson 10: the attention output is set to zero, the rest of the trained model stays (the lab's button under View)
  const without = id => once('without' + id, () => { const t = done(id).tr; return t.m.evaluate(t.evalSet, { noAtt: true }); });

  // the runs behind the lessons that follow a scenario of the lab: the same settings, trained as far as “Compare all” does
  const SR = {}, digs = s => [...s].map(Number);
  function sc(key, v, steps) {
    const S = A.scenario(key), id = key + v, o = A.scenarioSet(S, v), to = steps == null ? S.E : steps;
    if (!SR[id]) { const tr = A.fromLink(o); SR[id] = { tr, o, x: digs(o.x), f0: tr.m.forward(digs(o.x)) }; }
    const r = SR[id]; while (r.tr.m.steps() < to) { r.tr.step(); if (r.tr.m.steps() % 10 === 0) r.tr.record(); }
    return r;
  }
  const scAcc = (k, v) => { const h = sc(k, v).tr.hist; return h[h.length - 1].acc; };
  const scPat = (k, v) => once(`pat ${k}${v}`, () => { const t = sc(k, v).tr; return A.headPatterns(t.m, t.evalSet.slice(0, 60))[0]; });
  const scSee = (k, v, x) => once(`see ${k}${v}${x}`, () => sc(k, v).tr.m.forward(digs(x)));
  // the settings that open version v of a scenario (what the lab leaves out of its links is left out here as well)
  const scSet = (key, v, more) => { const S = A.scenario(key), o = Object.assign(A.scenarioSet(S, v), { sn: key, sv: S.variants[v].key }, more); Object.keys(o).forEach(k => { if (o[k] === '' || (k === 'seed' && +o[k] === 1)) delete o[k]; }); return o; };
  const BROKEN = '495425', WHOLE = '495495', NEW = '258316';   // the broken and the whole pattern of lesson 8, and other digits for lesson 9

  /* ---------- text ---------- */
  const pct = p => (p > 0 && p < 0.005 ? '< 1%' : (100 * p).toFixed(p > 0.995 && p < 1 ? 1 : 0) + '%'), pc1 = p => (100 * p).toFixed(1) + '%';   // as in the lab, but a tiny share is not called 0%
  const am = p => M.argmax(p), sum = L => L.reduce((s, v) => s + v, 0), len = v => Math.sqrt(sum(v.map(t => t * t)));
  const row = (Z, i, d) => Array.from(Z.subarray(i * d, (i + 1) * d)), at = j => `${j} · ${XS[j]}`;   // position · digit, as on the lab's boxes
  const right = F_ => F_.probs.filter((p, i) => am(p) === XS[n - 1 - i]).length;
  const int = v => v.toLocaleString('en-US');

  /* ---------- drawing ---------- */
  const label = (ctx, C, s, x, y, o) => PG.text(ctx, s, x, y, Object.assign({ C, size: 11 }, o));
  const HEAD = C => [C.blue, C.orange, C.teal, C.purple];                     // the colors of the heads in the lab
  function hatch(ctx, C, x, y, s) {
    ctx.save(); ctx.beginPath(); ctx.rect(x, y, s, s); ctx.clip(); ctx.fillStyle = C.sunk; ctx.fillRect(x, y, s, s);
    ctx.strokeStyle = PG.rgba(C.ink2, 0.35); ctx.lineWidth = 1; for (let q = -s; q < s; q += 5) { ctx.beginPath(); ctx.moveTo(x + q, y + s); ctx.lineTo(x + q + s, y); ctx.stroke(); } ctx.restore();
  }
  // an attention map as in the lab: rows look, columns are looked at. o = { num, names, mask, row, cell, xs (other digits) }
  function map(ctx, C, x, y, s, a, col, o) {
    o = o || {}; const cs = s / n, gp = cs > 14 ? 1 : 0.5;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const v = a[i * n + j], px = x + j * cs, py = y + i * cs;
      ctx.beginPath(); ctx.roundRect ? ctx.roundRect(px + gp, py + gp, cs - 2 * gp, cs - 2 * gp, Math.min(5, cs * 0.18)) : ctx.rect(px + gp, py + gp, cs - 2 * gp, cs - 2 * gp);
      if (o.mask && j > i) { ctx.save(); ctx.clip(); hatch(ctx, C, px, py, cs); ctx.restore(); continue; }
      ctx.fillStyle = PG.mix(C.sunk, col, Math.pow(v, 0.75)); ctx.fill();
      if (o.num) label(ctx, C, String(Math.round(100 * v)), px + cs / 2, py + cs / 2 + 0.5, { align: 'center', color: v > 0.5 ? C.surface : C.ink });
    }
    if (o.names) (o.xs || XS).forEach((t, q) => { label(ctx, C, String(t), x - 9, y + (q + 0.5) * cs, { mono: true, size: 12, align: 'center', bold: q === o.row }); label(ctx, C, String(t), x + (q + 0.5) * cs, y - 9, { mono: true, size: 12, align: 'center', bold: o.cell && q === o.cell[1] }); });
    if (o.row != null) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.strokeRect(x, y + o.row * cs, s, cs); }
    if (o.cell) { ctx.strokeStyle = C.ink; ctx.lineWidth = 3; ctx.strokeRect(x + o.cell[1] * cs, y + o.cell[0] * cs, cs, cs); }
    return cs;
  }
  // one map that fills the picture, with the names of its two sides
  const bigMap = (a, h, o) => (ctx, w, hh, C) => { const s = Math.min(w - 52, hh - 46), x = (w - s) / 2 + 12, y = 34; map(ctx, C, x, y, s, a(), HEAD(C)[h], Object.assign({ num: true, names: true }, o)); label(ctx, C, 'looks at (key)', x + s / 2, 10, { align: 'center', color: C.ink2 }); ctx.save(); ctx.translate(10, y + s / 2); ctx.rotate(-Math.PI / 2); label(ctx, C, 'who looks (query)', 0, 0, { align: 'center', color: C.ink2 }); ctx.restore(); };
  // vectors as rows of small bars, positive up, as in the lab's Inspector: [[name, numbers, color, group], …]; rows of one group share a scale
  const vecs = (list, o) => (ctx, w, h, C) => {
    o = o || {}; const rh = (h - 8) / list.length, mx = {}; list.forEach(q => { const g = q[3] || 'x'; mx[g] = Math.max(mx[g] || 1e-9, ...q[1].map(Math.abs)); });
    list.forEach(([name, v, c, g], r) => {
      const y = 4 + r * rh, mid = y + 17 + (rh - 19) / 2, bw = (w - 20) / v.length, s = (rh - 21) / 2 / mx[g || 'x'];
      label(ctx, C, name, 10, y + 9, { bold: true, size: 11.5 }); ctx.strokeStyle = C.ink2; ctx.lineWidth = 0.8; ctx.beginPath(); ctx.moveTo(8, mid); ctx.lineTo(w - 8, mid); ctx.stroke();
      v.forEach((t, k) => { ctx.fillStyle = C[c]; const b = t * s; ctx.fillRect(10 + k * bw + 1, Math.min(mid, mid - b), Math.max(1, bw - 2), Math.max(0.8, Math.abs(b))); if (k === o.on) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.strokeRect(10 + k * bw + 0.5, Math.min(mid, mid - b) - 1, bw - 1, Math.abs(b) + 2); } });
    });
  };
  // the same row twice: a pair of bars per key. two = [[name, weights, color], …]; hidden = keys behind the mask in the second row
  const pairs = (two, hidden) => (ctx, w, h, C) => {
    const top = 24, rh = (h - top - 6) / n, x = 48, bw = w - x - 48;
    two.forEach(([name, , c], q) => { const lx = q ? w / 2 + 8 : 10; ctx.fillStyle = PG.rgba(C[c], q ? 0.95 : 0.45); ctx.fillRect(lx, 7, 11, 9); label(ctx, C, name, lx + 16, 12, { size: 11.5 }); });
    for (let j = 0; j < n; j++) {
      const y = top + j * rh; label(ctx, C, at(j), x - 6, y + rh / 2, { mono: true, size: 12, align: 'right', bold: j === J });
      two.forEach(([, a, c], q) => { const hh = rh * 0.38, yy = y + rh * (q ? 0.5 : 0.1); if (q && hidden && hidden(j)) { label(ctx, C, 'hidden', x + 2, yy + hh / 2, { color: C.ink2 }); return; } ctx.fillStyle = PG.rgba(C[c], q ? 0.95 : 0.45); ctx.fillRect(x, yy, Math.max(1.5, bw * a[j]), hh); label(ctx, C, pct(a[j]), x + 5 + bw * a[j], yy + hh / 2 + 0.5, { mono: true, bold: q === 1 }); });
    }
  };
  const digits = (p, y, col) => (ctx, w, h, C) => {   // the probability of every digit; the right one is outlined, the favorite is strong
    const x0 = 14, bw = (w - 28) / 10, y1 = h - 40, H = y1 - 34, mx = Math.max(...p), b = am(p);
    p.forEach((v, c) => { const x = x0 + c * bw, hh = Math.max(1, H * v / mx); ctx.fillStyle = PG.rgba(C[col], c === b ? 0.95 : 0.4); ctx.fillRect(x + 2, y1 - hh, bw - 4, hh); if (c === y) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.strokeRect(x + 1, y1 - hh - 1, bw - 2, hh + 2); } label(ctx, C, String(c), x + bw / 2, y1 + 11, { mono: true, size: 12, align: 'center', bold: c === y || c === b }); if (c === b || c === y) label(ctx, C, pct(v), Math.max(18, Math.min(w - 18, x + bw / 2)), y1 - hh - 11, { mono: true, size: 12, align: 'center', bold: true }); });
    label(ctx, C, 'outlined: the right digit', w / 2, h - 11, { align: 'center', color: C.ink2 });
  };
  const chip = (ctx, C, x, y, s, t, c, o) => { o = o || {}; ctx.fillStyle = PG.mix(C.surface, c, 0.16); ctx.fillRect(x, y, s, s); ctx.strokeStyle = o.on ? C.ink : c; ctx.lineWidth = o.on ? 2.6 : 1.3; ctx.strokeRect(x, y, s, s); label(ctx, C, String(t), x + s / 2, y + s / 2 + 0.5, { mono: true, bold: true, size: 14, align: 'center' }); if (o.wrong) { ctx.strokeStyle = C.rose; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.moveTo(x + 3, y + s - 3); ctx.lineTo(x + s - 3, y + 3); ctx.stroke(); } };

  // two maps, one above the other, each with a title: [[title, weights, color, options], …]
  const twoMaps = list => (ctx, w, h, C) => { const s = Math.min(w - 60, (h - 88) / 2); list.forEach(([t, a, c, o], q) => { const y0 = 38 + q * (s + 46), x0 = (w - s) / 2 + 6; label(ctx, C, t, w / 2, y0 - 27, { bold: true, size: 12, align: 'center' }); map(ctx, C, x0, y0, s, a, C[c], Object.assign({ names: true, num: s / n >= 21 }, o)); }); };
  // digits in a row with arcs from some places to one place: o = { arcs: [[from, to, color]], y: answers below, on: position }
  const strip = (v, o) => (ctx, w, h, C) => {
    const cw = (w - 16) / v.length, s = Math.min(30, cw - 5), X_ = j => 8 + (j + 0.5) * cw, y0 = h * 0.36, y1 = h - 40 - s;
    label(ctx, C, 'input, with its positions', w / 2, 12, { align: 'center', color: C.ink2 });
    (o.arcs || []).forEach(([a, b, c, dash]) => { const xa = X_(a), xb = X_(b), up = Math.min(y0 - 44, 16 + 17 * Math.abs(a - b)); ctx.beginPath(); ctx.moveTo(xa, y0 - 18); ctx.bezierCurveTo(xa, y0 - 18 - up, xb, y0 - 18 - up, xb, y0 - 20); ctx.strokeStyle = C[c]; ctx.lineWidth = 2.6; ctx.setLineDash(dash ? [5, 4] : []); ctx.stroke(); ctx.setLineDash([]); PG.arrow(ctx, xb, y0 - 26, xb, y0 - 17, { color: C[c], lw: 2.6 }); });
    v.forEach((q, j) => {
      label(ctx, C, String(j), X_(j), y0 - 9, { align: 'center', color: C.ink2, bold: j === o.on }); chip(ctx, C, X_(j) - s / 2, y0, s, q, C.slate, { on: j === o.on });
      const t = o.y[j]; if (t == null) { label(ctx, C, '–', X_(j), y1 + s / 2, { align: 'center', color: C.ink2 }); return; }
      PG.arrow(ctx, X_(j), y0 + s + 3, X_(j), y1 - 3, { color: j === o.on ? C.ink : C.ink2, lw: j === o.on ? 2.4 : 1.2 }); chip(ctx, C, X_(j) - s / 2, y1, s, t, C.green, { on: j === o.on });
    });
    label(ctx, C, 'target: the right answer', w / 2, h - 14, { align: 'center', color: C.ink2 });
  };
  // the share of right answers over the training steps: [[history, name, color], …]
  const curves = list => (ctx, w, h, C) => {
    const e = list[0][0][list[0][0].length - 1].s, v = K.axes(ctx, w, h, C, { x0: 0, x1: 1.07 * e, y0: 0, y1: 1.05 }, { x: 'training step', y: 'right answers', xt: [[0, '0'], [e / 2, String(e / 2)], [e, String(e)]], yt: [[0.5, '50%'], [1, '100%']] });
    list.forEach(([H, name, c], q) => { K.line(ctx, v, H.map(r => [r.s, r.acc]), C[c], 2.8); const r = H[Math.round(H.length * 0.62)]; label(ctx, C, name, v.X(r.s), v.Y(r.acc) + (q ? 16 : -13), { bold: true, size: 12, align: 'center', halo: true, color: C[c] }); });
  };

  /* ---------- the lessons, step by step ---------- */
  const STEPS = {
    heads() {
      const R1 = sc('heads', 0), R2 = sc('heads', 1), P1 = scPat('heads', 0)[0], P2 = scPat('heads', 1), x = R1.x, t = A.TASKS.compare, lab = t.outLabels(n), y = t.target(x).map(v => (v < 0 ? null : lab[v])), F1 = scSee('heads', 0, x.join('')), F2 = scSee('heads', 1, x.join('')), hl = P2[0].prev > P2[1].prev ? 0 : 1, hr = 1 - hl, a = [0, 1, 2].map(v => scAcc('heads', v));
      return { ok: x[I - 1] < x[I + 1] && P2[hl].best === 'prev' && P2[hr].best === 'next' && a[0] < 0.85 && a[1] > 0.95 && a[2] > 0.95, hl, hr, list: [
        { t: 'The question', d: 'Is the left neighbor smaller or larger than the right one?', alt: 'Six digits; two arcs lead from both neighbors to position 1', tex: 'y_i=\\begin{cases}\\lt&x_{i-1}\\lt x_{i+1}\\\\=&x_{i-1}=x_{i+1}\\\\\\gt&x_{i-1}\\gt x_{i+1}\\end{cases}', draw: strip(x, { arcs: [[I - 1, I, 'blue'], [I + 1, I, 'orange']], y, on: I }),
          n: [`Position ${I} stands between ${x[I - 1]} and ${x[I + 1]}. ${W(`${x[I - 1]} < ${x[I + 1]}`)}, so the answer is ${N('&lt;')}.`, 'The two ends have only one neighbor. They are not scored.'] },
        { t: 'One average', d: 'A head hands back one mix of the values. An even mix hides who stood where.', alt: 'Two pairs of digits in opposite order give the same average', tex: '\\mathbf o_i=\\alpha_{\\text{left}}\\mathbf v_{\\text{left}}+\\alpha_{\\text{right}}\\mathbf v_{\\text{right}}',
          draw: (ctx, w, h, C) => { const s = 34, H = h / 2; [[x[I - 1], x[I + 1], '<'], [x[I + 1], x[I - 1], '>']].forEach(([p, q, r], k) => { const yy = k * H + H / 2 - s / 2, x0 = w / 2 - 86; label(ctx, C, w < 200 ? `${p}, ${q}: the answer is ${r}` : `left ${p}, right ${q}: the answer is ${r}`, w / 2, yy - 16, { align: 'center', bold: true, size: 12 }); chip(ctx, C, x0, yy, s, p, C.blue); label(ctx, C, '+', x0 + 43, yy + s / 2, { align: 'center', size: 15 }); chip(ctx, C, x0 + 52, yy, s, q, C.orange); PG.arrow(ctx, x0 + 92, yy + s / 2, x0 + 122, yy + s / 2, { color: C.ink, lw: 2 }); chip(ctx, C, x0 + 128, yy - 5, 44, f((p + q) / 2, 1), C.rose); }); },
          n: [`Pretend that the value of a digit is the digit itself. Then half and half gives ${W(`½ · ${x[I - 1]} + ½ · ${x[I + 1]} = ${f((x[I - 1] + x[I + 1]) / 2, 1)}`)} in both orders.`, 'The answers differ, but the mix is the same.'] },
        { t: 'One head', d: 'So a single head mostly picks one neighbor and guesses the rest.', alt: 'The attention map of the only head: one dark line beside the diagonal', tex: '\\alpha_{i,\\,i-1}\\ \\text{or}\\ \\alpha_{i,\\,i+1}\\ \\text{near }1', draw: bigMap(() => F1.layers[0].att[0], 0, { row: I, xs: x }),
          n: [`After ${A.scenario('heads').E} steps. On average the head gives ${N(pct(P1.prev))} to the left neighbor and ${N(pct(P1.next))} to the right one.`, `Right answers: ${N(pc1(a[0]))}`] },
        { t: 'Two heads', d: 'Two heads look at both neighbors and hand back two separate mixes.', alt: 'The attention maps of two heads: one looks to the left, the other to the right', tex: '[\\mathbf o^{(1)}_i;\\mathbf o^{(2)}_i]=[\\mathbf v_{\\text{left}};\\mathbf v_{\\text{right}}]',
          draw: twoMaps([0, 1].map(q => [`head ${q + 1}`, F2.layers[0].att[q], q ? 'orange' : 'blue', { row: I, xs: x }])),
          n: [`Head ${hl + 1} looks left (${N(pct(P2[hl].prev))} on average), head ${hr + 1} looks right (${N(pct(P2[hr].next))}).`, 'Nobody gave them these jobs. They split the work by themselves.'] },
        { t: 'Compare', d: 'Same width, same number of weights, same random start.', alt: 'Bars: right answers with one, two and four heads', rule: 'two things to fetch: two heads', draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, a.map((v, q) => ({ name: ['1 head', '2 heads', '4 heads'][q], v, text: pct(v), color: [C.blue, C.orange, C.green][q] })), { name: 60, num: 48, max: 1 }),
          n: [`Right answers after ${A.scenario('heads').E} steps: ${a.map(v => N(pc1(v))).join(', ')}.`] }] };
    },
    scale() {
      const R0 = sc('scale', 0, 0), dk = R0.tr.m.cfg.dk, off = R0.f0, on = sc('scale', 1, 0).f0, big = A_ => [0, 1, 2, 3, 4, 5].map(i => Math.max(...row(A_, i, n))), r = am(big(off.layers[0].att[0])), a = row(off.layers[0].att[0], r, n), b = row(on.layers[0].att[0], r, n), t = am(a), g = v => v * (1 - v), H = [0, 1].map(v => sc('scale', v).tr.hist), e = [0, 1].map(v => scAcc('scale', v)), sD = [4, 8, 16, 32];
      return { ok: a[t] > 0.97 && b[t] < a[t] && g(b[t]) > 3 * g(a[t]) && e[1] > e[0] + 0.15 && am(b) === t && same(g(rd(a[t], 3)), g(a[t]), 2) && same(g(rd(b[t], 3)), g(b[t]), 2), r, t, dk, list: [
        { t: 'Add up', d: 'The score is a sum of products. More products give larger sums.', alt: 'Bars: the usual size of q·k grows with the number of products', tex: '\\text{usual size of }\\mathbf q\\cdot\\mathbf k=\\sqrt{d_k}', draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, sD.map(d => ({ name: `d_k = ${d}`, v: Math.sqrt(d), text: f(Math.sqrt(d)), color: C.orange, on: d === dk })), { name: 62, num: 44 }),
          n: [`This holds when the numbers in q and k are random, with mean 0 and spread 1. Our head has ${W(`d<sub>k</sub> = ${dk}`)}, so ${W(`√${dk} = ${f(Math.sqrt(dk))}`)}.`, 'Dividing by √d<sub>k</sub> brings the usual size back to 1.'] },
        { t: 'Too sharp', d: 'Softmax turns large differences into almost all or nothing.', alt: 'The shares of six keys with and without the division', tex: '\\alpha_j=\\frac{e^{s_j}}{\\sum_l e^{s_l}}', draw: pairs([['divided', b, 'slate'], ['not divided', a, 'orange']]),
          n: [`The same untrained model, position ${r}, the same digits.`, `The largest share goes from ${N(pct(b[t]))} to ${N(pct(a[t]))} when you leave out the division.`] },
        { t: 'No signal', d: 'Near 0 or 100% the share hardly reacts to its score, so there is little to learn from.', alt: 'The curve of the slope against the share, with two dots', tex: '\\frac{\\partial\\alpha_j}{\\partial s_j}=\\alpha_j(1-\\alpha_j)',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 1.08, y0: 0, y1: 0.29 }, { x: 'share α', y: 'how much it reacts', xt: [[0, '0'], [0.5, '50%'], [1, '100%']], yt: [[0, '0'], [0.25, '0.25']] }); K.line(ctx, v, Array.from({ length: 101 }, (_, q) => [q / 100, g(q / 100)]), C.slate, 2.4); [[b[t], 'divided', C.ink2], [a[t], 'not divided', C.orange]].forEach(([q, s, c]) => { K.dots(ctx, v, [[q, g(q)]], c, { r: 6 }); label(ctx, C, s, v.X(q) - 10, v.Y(g(q)) - (q === a[t] ? 9 : 0), { bold: true, size: 12, align: q > 0.35 ? 'right' : 'left', halo: true, color: c }); }); },
          n: [`Divided: ${W(`${f(b[t], 3)} · (1 − ${f(b[t], 3)}) = ${f(g(b[t]), 3)}`)}`, `Not divided: ${W(`${f(a[t], 3)} · (1 − ${f(a[t], 3)}) = ${f(g(a[t]), 3)}`)}`] },
        { t: 'Train both', d: 'Same task, same start. Only the division differs.', alt: 'Two curves of right answers; with the division the curve climbs faster', rule: 'softer start, faster learning', draw: curves([[H[1], 'divided', 'slate'], [H[0], 'not divided', 'orange']]),
          n: [`Task Sort, ${A.scenario('scale').E} steps: ${N(pc1(e[0]))} right without the division, ${N(pc1(e[1]))} with it.`] }] };
    },
    peek() {
      const P = 3, W0 = digs(WHOLE), B0 = digs(BROKEN), y = A.TASKS.induction.target(W0).map(v => (v < 0 ? null : v)), open = scSee('peek', 0, WHOLE), mask = scSee('peek', 1, WHOLE), po = scSee('peek', 0, BROKEN).probs[P], pm = scSee('peek', 1, BROKEN).probs[P], best = F_ => { const m = F_.layers[0].att.map(a => a[P * n + P + 1]), k = F_.layers[0].att.map(a => a[P * n + 1]); return { next: am(m), back: am(k), vNext: Math.max(...m), vBack: Math.max(...k) }; }, bo = best(open), bm = best(mask), a = [scAcc('peek', 0), scAcc('peek', 1)];
      return { ok: am(po) === B0[P + 1] && am(pm) === W0[P + 1] && bo.vNext > 0.5 && bm.vBack > 0.5 && Math.min(...a) > 0.97, list: [
        { t: 'The task', d: 'Three digits repeat. Say at each place which digit comes next.', alt: 'The digits 4 9 5 4 9 5 and the target below: the next digit', tex: 'y_i=x_{i+1}', draw: strip(W0, { arcs: [[1, P, 'teal']], y, on: P }),
          n: [`At position ${P} the digit ${W0[P]} comes for the second time. The first time ${N(W0[1])} came next, so the answer is ${N(W0[P + 1])}.`, 'The arc shows the honest way: look back at what came next before.'] },
        { t: 'The cheat', d: 'Without a mask, the next digit stands in plain sight. The model just looks there.', alt: 'The attention map without a mask: position 3 looks at position 4', rule: 'look one step ahead', draw: bigMap(() => open.layers[0].att[bo.next], bo.next, { row: P, cell: [P, P + 1], xs: W0 }),
          n: [`Head ${bo.next + 1}, trained without a mask for ${A.scenario('peek').E} steps: position ${P} gives ${N(pct(bo.vNext))} to position ${P + 1}, which holds the answer.`] },
        { t: 'The mask', d: 'With the mask the future is hidden. The model has to find the pattern.', alt: 'The attention map with a mask: position 3 looks back at position 1', tex: 's_{ij}=-\\infty\\ \\text{ for } j>i', draw: bigMap(() => mask.layers[0].att[bm.back], bm.back, { row: P, cell: [P, 1], xs: W0, mask: true }),
          n: [`Head ${bm.back + 1}: position ${P} gives ${N(pct(bm.vBack))} to position 1, two places back.`, `The test does not show the difference: ${N(pc1(a[0]))} right without the mask, ${N(pc1(a[1]))} with it.`] },
        { t: 'Catch it', d: 'Break the pattern on purpose and ask both models again.', alt: 'Bars: the probability of the digits 2 and 9 for both models', rule: 'change the input, watch the answer',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [['no mask', po, B0[P + 1], C.blue], ['no mask', po, W0[P + 1], C.blue], ['mask', pm, B0[P + 1], C.orange], ['mask', pm, W0[P + 1], C.orange]].map(([s, p, d, c]) => ({ name: `${s ? s + ': ' : ''}${d}`, v: p[d], text: pct(p[d]), color: c, on: am(p) === d })), { name: 74, num: 48, max: 1 }),
          n: [`Input ${N([...BROKEN].join(' '))}: after 4 now comes ${B0[P + 1]}, not ${W0[P + 1]}.`, `Without the mask the model says ${N(am(po))}: it looked. With the mask it says ${N(am(pm))}: it uses the pattern.`] }] };
    },
    look() {
      const x2 = digs(NEW), S = 3, big = (v, i) => { const m = Math.max(...v.slice(0, i + 1)); return v.indexOf(m); }, R = [X, NEW].map(v => scSee('look', 0, v)), Mx = [X, NEW].map(v => scSee('look', 1, v)), pr = scPat('look', 0), pm = scPat('look', 1), pb = scPat('look', 2), top = (p, k) => p.reduce((b, q) => (q[k] > b[k] ? q : b)), hr = top(pr, 'mirror').h, hm = top(pm, 'source').h, hb = top(pb, 'back').h, B = scSee('look', 2, WHOLE), at_ = (F_, h, i, j) => F_.layers[0].att[h][i * n + j], j1 = big(XS, S), j2 = big(x2, S), am_ = (F_, h, i) => am(row(F_.layers[0].att[h], i, n));
      return { ok: am_(R[0], hr, I) === J && am_(R[1], hr, I) === J && am_(Mx[0], hm, S) === j1 && am_(Mx[1], hm, S) === j2 && j1 !== j2 && am_(B, hb, 3) === 1, list: [
        { t: 'By place', d: 'Reverse: with new digits the dark cells stay where they are.', alt: 'Two maps of the same head for two inputs: the same dark line', rule: 'same place, any digit', draw: twoMaps([[`input ${X}`, R[0].layers[0].att[hr], 'blue', { cell: [I, J] }], [`input ${NEW}`, R[1].layers[0].att[hr], 'blue', { cell: [I, J], xs: x2 }]]),
          n: [`Outlined: position ${I} looks at position ${J} both times, with ${N(pct(at_(R[0], hr, I, J)))} and ${N(pct(at_(R[1], hr, I, J)))}.`] },
        { t: 'By content', d: 'Running maximum: the dark cells follow the largest digit so far.', alt: 'Two maps of the same head for two inputs: the dark column moves', rule: 'same digit, any place', draw: twoMaps([[`input ${X}`, Mx[0].layers[0].att[hm], 'orange', { cell: [S, j1], mask: true }], [`input ${NEW}`, Mx[1].layers[0].att[hm], 'orange', { cell: [S, j2], xs: x2, mask: true }]]),
          n: [`Outlined: position ${S}. First the largest digit so far is ${XS[j1]} at position ${j1} (${N(pct(at_(Mx[0], hm, S, j1)))}), then ${x2[j2]} at position ${j2} (${N(pct(at_(Mx[1], hm, S, j2)))}).`] },
        { t: 'Look back', d: 'Repeat a pattern: look at the digit that came next the first time.', alt: 'The map of Repeat a pattern: a dark line two places left of the diagonal', rule: 'always two places back', draw: bigMap(() => B.layers[0].att[hb], hb, { row: 3, cell: [3, 1], xs: digs(WHOLE), mask: true }),
          n: [`Position 3 gives ${N(pct(at_(B, hb, 3, 1)))} to position 1.`, 'The pattern here always has three digits, so the place is enough. In large language models, <b>induction heads</b> find the earlier copy by its content.'] },
        { t: 'Name it', d: 'Average over many inputs to see which rule a head follows.', alt: 'Bars: how well the best head of each task fits its rule', tex: '\\text{score}=\\text{average share}', draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [['mirrored place', pr[hr].mirror, C.blue], ['largest digit', pm[hm].source, C.orange], ['two back', pb[hb].back, C.green]].map(([s, v, c]) => ({ name: s, v, text: pct(v), color: c })), { name: 96, num: 44, max: 1 }),
          n: [`60 test sequences each, after ${A.scenario('look').E} steps, the clearest head of each model.`, 'These are the numbers under the versions of the scenario (the lab uses 30 sequences, so they can differ a little).'] }] };
    },
    start() {
      const f0 = before(), f1 = after(), a = f1.layers[0].att[0], p = f1.probs[I], y = XS[J], e0 = start(), e1 = last(MAIN);
      return { ok: am(p) === y && right(f1) === n, loop: { from: 2, to: 4, ask: 'Still training?', back: 'Yes: adjust the model and try again', on: '' }, list: [
        { t: 'Read', d: 'The model gets six digits. Its task: write them backwards.', alt: 'Six input digits, each joined by a line to its place in the reversed answer', tex: 'y_i=x_{n-1-i}',
          draw: (ctx, w, h, C) => {
            const cw = (w - 16) / n, s = Math.min(28, cw - 5), X_ = j => 8 + (j + 0.5) * cw, y0 = 46, y1 = h - 46 - s; label(ctx, C, 'input, with its positions', w / 2, 12, { align: 'center', color: C.ink2 });
            for (let j = 0; j < n; j++) { const i = n - 1 - j, on = i === I; ctx.beginPath(); ctx.moveTo(X_(j), y0 + s); ctx.lineTo(X_(i), y1); ctx.strokeStyle = on ? C.blue : PG.rgba(C.ink2, 0.35); ctx.lineWidth = on ? 3.2 : 1.2; ctx.stroke(); }
            for (let j = 0; j < n; j++) { label(ctx, C, String(j), X_(j), y0 - 10, { align: 'center', color: C.ink2, bold: j === J }); chip(ctx, C, X_(j) - s / 2, y0, s, XS[j], C.slate, { on: j === J }); chip(ctx, C, X_(j) - s / 2, y1, s, XS[n - 1 - j], C.green, { on: j === I }); label(ctx, C, String(j), X_(j), y1 + s + 11, { align: 'center', color: C.ink2, bold: j === I }); }
            label(ctx, C, 'target: the right answer', w / 2, h - 11, { align: 'center', color: C.ink2 });
          },
          n: [`Positions count from 0, so with ${N(`n = ${n}`)} the last one is ${n - 1}.`, `Follow position ${I}. Its answer stands at position ${W(`${n - 1} − ${I} = ${J}`)}: the digit ${N(y)}.`] },
        { t: 'Look', d: 'Every position decides how much to look at every other one.', alt: 'The attention map of head 1 after training: a dark line from the lower left to the upper right', tex: '\\alpha_{ij}\\ge0,\\quad\\sum_j\\alpha_{ij}=1',
          draw: bigMap(() => a, 0, { row: I, cell: [I, J] }),
          n: [`An <b>attention map</b>, in rounded percent, after ${STEPS_N} training steps. Row = who looks, column = where. The model has two <b>heads</b>, two separate attention calculations; this is head 1.`, `Outlined: position ${I} (digit ${XS[I]}) gives ${N(pct(a[I * n + J]))} to position ${J} (digit ${y}).`] },
        { t: 'Answer', d: 'Every position gives each digit a probability. The largest one is its answer.', alt: 'Bars: the probability of every digit at position 1', tex: `\\hat y_i=\\text{digit with the largest }p_i`, draw: digits(p, y, 'green'),
          n: [`Position ${I} says ${N(y)} with ${N(pct(p[y]))}. That is right.`] },
        { t: 'Check', d: 'Compare the answers with the target, before and after training.', alt: 'The target and the answers before and after training; wrong digits are crossed out', tex: '\\text{accuracy}=\\frac{\\text{right answers}}{\\text{all answers}}',
          draw: (ctx, w, h, C) => { const cw = (w - 16) / n, s = Math.min(28, cw - 5), rh = (h - 10) / 3; [['target', XS.map((_, i) => XS[n - 1 - i])], ['before training', f0.probs.map(am)], [`after ${STEPS_N} steps`, f1.probs.map(am)]].forEach(([t, v], r) => { const y0 = 6 + r * rh; label(ctx, C, t, 10, y0 + 10, { bold: true, size: 12 }); v.forEach((q, i) => { const ok = q === XS[n - 1 - i]; chip(ctx, C, 8 + (i + 0.5) * cw - s / 2, y0 + 22, s, q, r ? (ok ? C.green : C.rose) : C.slate, { on: i === I, wrong: !ok }); }); }); },
          n: [`This input: ${right(f0)} of ${n} right before, ${right(f1)} of ${n} after.`, `On 100 test sequences: ${N(pc1(e0.acc))} before, ${N(pc1(e1.acc))} after.`] }] };
    },
    query() {
      const F0 = before(), e = A.explainQuery(F0, 0, 0, I), c = A.explainCell(F0, 0, 0, I, J), dk = c.dk, a = c.alphas, s = c.scores, Z = sum(s.map(Math.exp)), prod = c.q.map((v, k) => v * c.k[k]);
      const others = a.map((_, j) => j).filter(j => j !== J).sort((p, q) => a[q] - a[p]), show = [J, others[0], others[1]].sort((p, q) => p - q), V = c.values, rest = V[0].map((_, k) => sum(V.map((v, t) => (show.includes(t) ? 0 : a[t] * v[k]))));
      const good = k => same(sum(show.map(t => rd(a[t], 2) * rd(V[t][k], 2))) + rd(rest[k], 2), c.out[k], 2), k = K.pickBest(dk, good, q => -Math.abs(c.out[q])), a1 = A.explainQuery(after(), 0, 0, I);
      const ok = k >= 0 && same(sum(prod.map(v => rd(v, 2))), c.dot, 2) && same(rd(c.dot, 2) / rd(Math.sqrt(dk), 2), s[J], 2) && same(rd(Math.exp(rd(s[J], 2)), 2), Math.exp(s[J]), 2) && same(rd(Math.exp(s[J]), 2) / rd(Z, 2), a[J], 2) && e.top !== J && a1.top === J;
      return { ok, k, e, loop: { from: 1, to: 4, ask: 'Has every position asked?', back: 'No: the next position makes its query', on: 'yes' }, list: [
        { t: 'Prepare', d: 'Every position makes three vectors: a query, a key and a value.', alt: 'Three rows of eight bars: a query, a key and a value', tex: '\\begin{gathered}\\mathbf q=W_Q\\,\\tilde{\\mathbf x},\\ \\ \\mathbf k=W_K\\,\\tilde{\\mathbf x}\\\\ \\mathbf v=W_V\\,\\tilde{\\mathbf x}\\end{gathered}',
          draw: vecs([[`query of position ${I} (${XS[I]})`, c.q, 'blue', 'qk'], [`key of position ${J} (${XS[J]})`, c.k, 'teal', 'qk'], [`value of position ${J} (${XS[J]})`, c.v, 'green', 'v']]),
          n: [`${dk} numbers each. <b>Query:</b> what position ${I} looks for. <b>Key:</b> what position ${J} offers. <b>Value:</b> what it hands over.`, `Each is a weighted sum of the ${F0.d} numbers in x̃; ${dk} because ${F0.H} heads share ${F0.d}.`] },
        { t: 'Score', d: 'Multiply query and key number by number, add up, and scale.', alt: 'Bars: the eight products of query and key', tex: 's_{ij}=\\frac{\\mathbf q_i\\cdot\\mathbf k_j}{\\sqrt{d_k}}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, prod.map((v, q) => ({ name: `no. ${q}`, v, color: v < 0 ? C.orange : C.blue })), { name: 44, zero: true }),
          n: [`The ${dk} products add up to ${N(f(c.dot))}.`, `Scaled: ${W(`${f(c.dot)} / √${dk} = ${f(s[J])}`)}`] },
        { t: 'Weigh', d: 'Softmax turns the scores of all keys into shares that add up to 1.', alt: 'Bars: the share of every key', tex: '\\alpha_{ij}=\\frac{e^{s_{ij}}}{\\sum_{l}e^{s_{il}}}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, a.map((v, j) => ({ name: at(j), v, text: f(v, 3), color: C.blue, on: j === J })), { name: 48, num: 46, zero: false }),
          n: [`In the picture, ${N(at(J))} means position ${J}, digit ${XS[J]}.`, `Key ${J}: ${W(`e^${f(s[J])} = ${f(Math.exp(s[J]))}`)}. The same for all six keys adds up to ${N(f(Z))}.`, W(`${f(Math.exp(s[J]))} / ${f(Z)} = ${f(a[J])}`)] },
        { t: 'Mix', d: 'Add up the values, each times its share.', alt: 'The weighted values and their sum', tex: '\\mathbf o_i=\\sum_{j}\\alpha_{ij}\\,\\mathbf v_j',
          draw: vecs(show.map(t => [`${f(a[t])} × value ${t}`, V[t].map(v => v * a[t]), 'teal']).concat([[`${n - 3} others`, rest, 'slate'], ['sum: the output', c.out, 'green']]), { on: k }),
          n: [`Number ${k} (outlined):`, W(show.map(t => `${f(a[t])}·${par(V[t][k])}`).join(' + ') + ` + ${par(rest[k])} = ${f(c.out[k])}`), `${N(f(rest[k]))} is the other ${n - 3} keys together.`] },
        { t: 'After training', d: 'The same four steps, with learned numbers in the three tables.', alt: 'The shares of the six keys before and after training', rule: 'same steps, better W', draw: pairs([['before', a, 'slate'], ['after', a1.keys.map(q => q.alpha), 'blue']]),
          n: [`Key ${J} holds the answer. Its share goes from ${N(pct(a[J]))} to ${N(pct(a1.keys[J].alpha))} in ${STEPS_N} steps.`, `So the sum is now almost only the value of position ${J}.`] }] };
    },
    order() {
      const F0 = before(), free = upTo('reversenone', 0), rx = RX, I2 = RX.indexOf(XS[I]), P0 = free.snap[0].probs, P1 = free.flip.probs, d = F0.d, t = XS[I];
      const e = row(F0.E, I, d), p = row(F0.PE, I, d), x = row(F0.X0, I, d), dims = e.map((_, k) => k).filter(k => same(rd(e[k], 2) + rd(p[k], 2), x[k], 2)).slice(0, 4), k0 = dims[0];
      const FM = upTo(MAIN, 0) && once('masked', () => A.createModel({ task: 'reverse', T: n, d: 16, H: 2, L: 1, mlp: 2, pos: 'learned', causal: false }, 1).forward(XS, { causal: true })), A0 = A.explainQuery(F0, 0, 0, I), B0 = A.explainQuery(FM, 0, 0, I), s = A0.keys.map(q => q.score), E = [0, 1].map(j => Math.exp(s[j]));
      const equal = P0.every((q, i) => q.every((v, c) => Math.abs(v - P1[RX.indexOf(XS[i])][c]) < 1e-9));
      return { ok: equal && RX[n - 1 - I2] !== XS[J] && dims.length === 4 && [0, 1].every(j => same(Math.exp(rd(s[j], 2)), E[j], 2)) && same(rd(E[0], 2) / (rd(E[0], 2) + rd(E[1], 2)), B0.keys[0].alpha, 2) && B0.keys[J].alpha === 0, k0, p, list: [
        { t: 'Shuffle', d: 'Without places, a new order changes nothing for a digit.', alt: 'The same digits in two orders: every digit gets the same answer', rule: 'new order, same answer per digit',
          draw: (ctx, w, h, C) => { const cw = (w - 16) / n, s_ = Math.min(27, cw - 5), H = h / 2; [[XS, P0], [rx, P1]].forEach(([v, P], r) => { const y0 = r * H; label(ctx, C, r ? 'the same digits, shuffled' : 'input', 10, y0 + 12, { bold: true, size: 12 }); v.forEach((q, i) => { const cx = 8 + (i + 0.5) * cw, on = q === t; chip(ctx, C, cx - s_ / 2, y0 + 22, s_, q, C.slate, { on }); PG.arrow(ctx, cx, y0 + 24 + s_, cx, y0 + 38 + s_, { color: on ? C.ink : C.ink2, lw: on ? 2.4 : 1.2 }); chip(ctx, C, cx - s_ / 2, y0 + 41 + s_, s_, am(P[i]), C.gold, { on }); }); }); },
          n: [`Another model: no position vectors, untrained. Outlined: the digit ${t} gets the answer ${N(am(P0[I]))} with ${N(pct(Math.max(...P0[I])))}, at position ${I} and at position ${I2}.`, `Reverse asks for ${XS[J]} in the first input and ${RX[n - 1 - I2]} in the second. One answer cannot be right for both.`] },
        { t: 'Add the place', d: 'Give every position its own vector and add it to the vector of the digit.', alt: 'Four numbers of the digit vector plus the position vector give the sum', tex: `\\mathbf x^{(0)}_{${I}}=\\mathbf e_{${t}}+\\mathbf p_{${I}}`,
          draw: (ctx, w, h, C) => K.heat(ctx, w, h, C, [e, p, x].map(v => dims.map(k => v[k])), { rows: ['digit', '+ place', '= sum'], cols: dims.map(k => `no. ${k}`), pl: 52, num: 2, max: 1.9 * Math.max(...dims.flatMap(k => [e[k], p[k], x[k]].map(Math.abs))), color: C.gold, neg: C.blue, y: Math.max(0, (h - 24 - 3 * (w - 56) / 4) / 2) }),
          n: [`Four of the ${d} numbers for digit ${t} at position ${I}. Number ${k0}: ${W(`${par(e[k0])} + ${par(p[k0])} = ${f(x[k0])}`)}`, 'Now the same digit differs from place to place.'] },
        { t: 'Hide the future', d: 'A causal mask sets the scores of all later keys to minus infinity.', alt: 'A grid with the cells right of the diagonal hatched', tex: 's_{ij}=-\\infty\\ \\text{ for } j>i',
          draw: (ctx, w, h, C) => { const s_ = Math.min(w - 52, h - 46), x0 = (w - s_) / 2 + 12, y0 = 34, cs = s_ / n; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const px = x0 + j * cs, py = y0 + i * cs; if (j > i) hatch(ctx, C, px, py, cs); else { ctx.fillStyle = PG.mix(C.surface, C.blue, i === I ? 0.3 : 0.12); ctx.fillRect(px, py, cs, cs); } ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(px, py, cs, cs); if (i === I && j <= i) label(ctx, C, f(s[j], 1), px + cs / 2, py + cs / 2, { mono: true, align: 'center', bold: true }); }
            for (let q = 0; q < n; q++) { label(ctx, C, String(q), x0 - 9, y0 + (q + 0.5) * cs, { size: 12, align: 'center', bold: q === I }); label(ctx, C, String(q), x0 + (q + 0.5) * cs, y0 - 9, { size: 12, align: 'center' }); }
            ctx.strokeStyle = C.ink; ctx.lineWidth = 2.4; ctx.strokeRect(x0, y0 + I * cs, s_, cs); label(ctx, C, 'position looked at', x0 + s_ / 2, 10, { align: 'center', color: C.ink2 }); ctx.save(); ctx.translate(10, y0 + s_ / 2); ctx.rotate(-Math.PI / 2); label(ctx, C, 'position that looks', 0, 0, { align: 'center', color: C.ink2 }); ctx.restore(); },
          n: [`Hatched: hidden. Position ${I} keeps the scores of position 0 and of itself: ${N(f(s[0]))} and ${N(f(s[1]))}.`] },
        { t: 'Share again', d: 'Softmax shares the 100% among the keys that are left.', alt: 'The shares of the six keys without and with the mask', tex: '\\alpha_{ij}=\\frac{e^{s_{ij}}}{\\sum_{l\\le i}e^{s_{il}}}', draw: pairs([['no mask', A0.keys.map(q => q.alpha), 'slate'], ['mask', B0.keys.map(q => q.alpha), 'purple']], j => j > I),
          n: [W(`e^${f(s[0])} = ${f(E[0])}, e^${f(s[1])} = ${f(E[1])}`), `Key 0: ${W(`${f(E[0])} / (${f(E[0])} + ${f(E[1])}) = ${f(B0.keys[0].alpha)}`)}`, `Key ${J}, where the answer stands, gets nothing. With this mask position ${I} can only guess.`] }] };
    },
    block() {
      const F0 = before(), T0 = A.explainToken(F0, I), B = T0.blocks[0], d = F0.d, x = B.ln1.xin, mu = B.ln1.mu, sd = Math.sqrt(B.ln1.v + A.LN_EPS), xh = B.ln1.xhat, a = B.attOut, mid = B.afterAtt, u = B.mlpOut, out = B.afterMlp, L = F0.layers[0], pre = row(L.Hpre, I, 2 * d), act = row(L.Hact, I, 2 * d), hi = am(act), z = T0.logits, y = XS[J], Z = sum(z.map(Math.exp)), ez = Math.exp(z[y]);
      const good = q => same((rd(x[q], 2) - rd(mu, 2)) / rd(sd, 2), xh[q], 2) && same(rd(x[q], 2) + rd(a[q], 2), mid[q], 2) && same(rd(mid[q], 2) + rd(u[q], 2), out[q], 2), k = K.pickBest(d, good, q => -Math.min(Math.abs(x[q]), Math.abs(a[q]), Math.abs(u[q])));
      return { ok: k >= 0 && same(rd(ez, 2) / rd(Z, 2), T0.probs[y], 2) && same(Math.exp(rd(z[y], 2)), ez, 2) && am(T0.probs) !== y, k, loop: { from: 1, to: 4, ask: 'Another block?', back: 'Yes: do steps 1 to 4 again', on: 'no' }, list: [
        { t: 'Normalize', d: 'Bring the numbers of the vector to a standard size.', alt: 'The 16 numbers before and after layer norm', tex: '\\hat x_k=\\frac{x_k-\\mu}{\\sqrt{\\sigma^2+10^{-5}}}', draw: vecs([['before: x', x, 'slate'], ['after: standard size', xh, 'teal']], { on: k }),
          n: [`Position ${I}, number ${k} (outlined):`, W(`(${f(x[k])} − ${par(mu)}) / ${f(sd)} = ${f(xh[k])}`)] },
        { t: 'Look, twice', d: 'Two heads look at the same time, each with its own tables.', alt: 'The attention maps of the two heads, before training', tex: '\\mathbf a=W_O\\,[\\mathbf o^{(1)};\\mathbf o^{(2)}]+\\mathbf b_O',
          draw: (ctx, w, h, C) => { const s = Math.min(w - 74, (h - 50) / 2); L.att.forEach((m, q) => { const y0 = 21 + q * (s + 26), x0 = (w - s) / 2; label(ctx, C, `head ${q + 1}`, x0, y0 - 9, { bold: true, size: 12 }); map(ctx, C, x0, y0, s, m, HEAD(C)[q], { row: I }); }); },
          n: [`Each head hands back ${F0.dk} numbers. Side by side that is ${F0.H} × ${F0.dk} = ${d}, and ${N('W<sub>O</sub>')} mixes them.`, `Lengths: ${N(f(len(B.heads[0])))} and ${N(f(len(B.heads[1])))} go in, ${N(f(len(a)))} comes out.`] },
        { t: 'Add', d: 'Add the result to the vector. Nothing is overwritten.', alt: 'The vector, the attention output and their sum', tex: "\\mathbf x'=\\mathbf x+\\mathbf a", draw: vecs([['x', x, 'slate'], ['+ attention', a, 'purple'], ['= x′', mid, 'teal']], { on: k }),
          n: [`Number ${k}: ${W(`${f(x[k])} + ${par(a[k])} = ${f(mid[k])}`)}`, `Length: ${N(f(len(x)))} → ${N(f(len(mid)))}`] },
        { t: 'Think, add', d: 'Normalize again. A small network works on this position alone.', alt: 'The GELU curve with the 32 hidden units as dots', tex: "\\begin{gathered}\\mathbf x''=\\mathbf x'+\\\\ \\text{MLP}(\\text{LN}_2(\\mathbf x'))\\end{gathered}",
          draw: (ctx, w, h, C) => { const lo = Math.floor(Math.min(...pre)), up = Math.ceil(Math.max(...pre)), v = K.axes(ctx, w, h, C, { x0: lo, x1: up, y0: -0.5, y1: up }, { x: 'into the unit', y: 'out of the unit', xt: [[0, '0'], [up, String(up)]], yt: [[0, '0'], [up, String(up)]] }); K.seg(ctx, v, [lo, 0], [up, 0], C.line, 1); K.curve(ctx, v, A.gelu, C.teal, 2.4); pre.forEach((q, r) => { ctx.beginPath(); ctx.arc(v.X(q), v.Y(act[r]), 3, 0, 7); ctx.fillStyle = PG.rgba(C.orange, 0.55); ctx.fill(); }); K.ring(ctx, v, [pre[hi], act[hi]], C, 6); },
          n: [`${d} numbers → ${2 * d} units → ${d} numbers. Ringed unit: ${N(f(pre[hi]))} in, ${N(f(act[hi]))} out.`, `Number ${k}: ${W(`${f(mid[k])} + ${par(u[k])} = ${f(out[k])}`)}`] },
        { t: 'Answer', d: 'Normalize once more, give each digit a score, and take the softmax.', alt: 'Bars: the probability of every digit before training', tex: "\\begin{gathered}\\mathbf z=W_{\\text{out}}\\,\\text{LN}_f(\\mathbf x'')+\\mathbf b_{\\text{out}}\\\\ p_c=e^{z_c}/\\textstyle\\sum_{c'}e^{z_{c'}}\\end{gathered}", draw: digits(T0.probs, y, 'teal'),
          n: [`Right digit ${y}: ${W(`e^${f(z[y])} / ${f(Z)} = ${f(T0.probs[y])}`)}`, `The favorite is ${N(am(T0.probs))}. That is wrong, because nothing is trained yet.`] }] };
    },
    learn() {
      const R = done(MAIN), H = R.tr.hist, p = before().probs.map((q, i) => q[XS[n - 1 - i]]), e0 = H[0], e1 = H[H.length - 1], k = STEPS_.order().k0, tr = R.place.map(v => v[k]), step = tr[1] - tr[0], m = R.snap, col = 'orange';
      return { ok: same(-Math.log(rd(p[I], 3)), -Math.log(p[I]), 2) && same(Math.abs(step), LR, 5) && same(rd(tr[0], 3) + (step < 0 ? -LR : LR), tr[1], 3) && e1.s === STEPS_N, loop: { from: 1, to: 4, ask: 'Paused, or at step 4,000?', back: `No: take 32 new sequences and do steps 1 to 4 again`, on: 'yes' }, list: [
        { t: 'Answer', d: 'Let the model answer. How likely did it think the right digits are?', alt: 'Bars: the probability of the right digit at every position', tex: 'p_i(y_i)', draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, p.map((v, i) => ({ name: `pos. ${i}`, v, text: f(v, 3), color: C[col], on: i === I })), { name: 52, num: 46 }),
          n: [`Before training, on our input. Position ${I} gives the right digit ${XS[J]} only ${N(f(p[I], 3))}.`] },
        { t: 'Measure', d: 'Turn each probability into a penalty and take the average: the loss.', alt: 'The curve of the penalty with the six positions as dots', tex: '\\mathcal L=-\\frac1N\\sum_i\\ln p_i(y_i)',
          draw: (ctx, w, h, C) => { const up = Math.ceil(Math.max(...p.map(v => -Math.log(v)))), v = K.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: 0, y1: up }, { x: 'probability of the right digit', y: 'penalty', xt: [[0, '0'], [0.5, '0.5'], [1, '1']], yt: [[0, '0'], [up, String(up)]] }); K.clip(ctx, w, h, () => K.line(ctx, v, Array.from({ length: 100 }, (_, q) => { const t = Math.exp(-up) + (1 - Math.exp(-up)) * (q / 99) ** 2; return [t, -Math.log(t)]; }), C.slate, 2.2)); K.dots(ctx, v, p.map(q => [q, -Math.log(q)]), C[col], { r: 4 }); K.ring(ctx, v, [p[I], -Math.log(p[I])], C, 7); },
          n: [`Position ${I}: ${W(`−ln ${f(p[I], 3)} = ${f(-Math.log(p[I]))}`)}`, `Average over 100 other test sequences: ${N(f(e0.loss, 3))}, the tile <b>Loss</b> at step 0.`] },
        { t: 'Adjust', d: 'Move every learned number a little, so that the loss falls over time.', alt: 'One learned number over the training steps', tex: 'w\\leftarrow w-\\eta\\,\\frac{\\hat m}{\\sqrt{\\hat v}+\\varepsilon}',
          draw: (ctx, w, h, C) => { const lo = Math.min(...tr), hi = Math.max(...tr), g = 0.12 * (hi - lo), v = K.axes(ctx, w, h, C, { x0: 0, x1: STEPS_N, y0: lo - g, y1: hi + g }, { x: 'training step', y: 'value of the number', xt: [[0, '0'], [STEPS_N, String(STEPS_N)]], yt: [[tr[0], f(tr[0])], [tr[STEPS_N], f(tr[STEPS_N])]] }); K.line(ctx, v, tr.map((q, s) => [s, q]), C[col], 2.4); K.dots(ctx, v, [[0, tr[0]], [STEPS_N, tr[STEPS_N]]], C[col], { r: 4.5 }); },
          n: [`Number ${k} of the place vector ${N(`p<sub>${I}</sub>`)}, first step: ${W(`${f(tr[0], 3)} ${step < 0 ? '−' : '+'} ${LR} = ${f(tr[1], 3)}`)}. The slope is ${step < 0 ? 'positive, so the number goes down' : 'negative, so the number goes up'}.`, `After ${STEPS_N} steps it is ${N(f(tr[STEPS_N], 3))}.`] },
        { t: 'Check', d: 'Every 10 steps, test on 100 fixed sequences, drawn apart from the training ones.', alt: 'The loss falls and the accuracy rises over the training steps', tex: '\\text{accuracy}=\\frac{\\text{right}}{\\text{all}}',
          draw: (ctx, w, h, C) => { const mx = Math.max(...H.map(q => q.loss)) * 1.08, v = K.axes(ctx, w, h, C, { x0: 0, x1: STEPS_N, y0: 0, y1: 1.05 }, { x: 'training step', xt: [[0, '0'], [STEPS_N / 2, String(STEPS_N / 2)], [STEPS_N, String(STEPS_N)]] }); K.line(ctx, v, H.map(q => [q.s, q.loss / mx]), C.blue, 2.4, [6, 4]); K.line(ctx, v, H.map(q => [q.s, q.acc]), C.green, 2.6); K.dots(ctx, v, H.map(q => [q.s, q.acc]), C.green, { r: 3.4 }); label(ctx, C, 'loss', v.X(12), v.Y(H[1].loss / mx) - 10, { bold: true, size: 12, halo: true }); label(ctx, C, 'accuracy', v.X(STEPS_N) - 2, v.Y(0.86), { bold: true, size: 12, align: 'right', halo: true }); },
          n: [`Loss: ${N(f(e0.loss, 3))} → ${N(f(e1.loss, 3))}`, `Right digits: ${N(pc1(e0.acc))} → ${N(pc1(e1.acc))}`, `Reading once through 32 new sequences and adjusting is one <b>step</b>.`] },
        { t: 'The map', d: 'Nobody told the model where to look. The pattern grew from the loss alone.', alt: 'The attention map of head 1 at four moments of the training', rule: 'lower loss, sharper map',
          draw: (ctx, w, h, C) => { const s = Math.min((w - 26) / 2, (h - 48) / 2), x0 = (w - 2 * s - 10) / 2; [0, 20, 40, 60].forEach((t, q) => { const x = x0 + (q % 2) * (s + 10), y = 20 + Math.floor(q / 2) * (s + 23); label(ctx, C, `step ${t}`, x, y - 9, { bold: true, size: 11.5 }); map(ctx, C, x, y, s, m[t].layers[0].att[0], C.blue, { row: I }); }); },
          n: [`Row ${I} gives key ${J}: ${[0, 20, 40, 60].map(t => N(pct(m[t].layers[0].att[0][I * n + J]))).join(', ')}.`] }] };
    },
    maps() {
      const P = pats(MAIN)[0], Q = pats('copyall')[0], eR = last(MAIN), eC = last('copyall'), oR = without(MAIN), oC = without('copyall'), cr = done('copyall').snap[STEPS_N].layers[0].att[0], q = A.explainQuery(done('copyall').snap[STEPS_N], 0, 0, I);
      return { ok: P.best === 'mirror' && eC.acc > 0.99 && oC.acc > 0.9 && oR.acc < 0.5, P, Q, list: [
        { t: 'Average', d: 'One input can mislead. Average the map of a head over many inputs.', alt: 'The average attention map of head 1 on Reverse', tex: '\\bar\\alpha_{ij}=\\frac1S\\sum_{s=1}^{S}\\alpha^{(s)}_{ij}', draw: bigMap(() => P.mean, 0, { names: false, row: I, cell: [I, J] }),
          n: [`Reverse, head 1, ${N('S = 60')} test sequences. Row ${I} looks at column ${J} with ${N(pct(P.mean[I * n + J]))} on average.`, `To see it: open the example of lesson 1, pause near step ${STEPS_N} and click the title of head 1.`] },
        { t: 'Name it', d: 'In every input, add up the shares that fit a simple pattern. Then average.', alt: 'Bars: how well six simple patterns fit the head', tex: '\\frac1{S\\,n}\\sum_{s,\\,i}\\ \\sum_{j\\,\\in\\,\\text{pattern}}\\alpha^{(s)}_{ij}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [['mirrored', P.mirror], ['own place', P.self], ['previous', P.prev], ['first', P.first], ['same digit', P.same], ['answer digit', P.source]].map(([s, v]) => ({ name: s, v, text: pct(v), color: C.rose, on: v === P.mirror })), { name: 78, num: 40 }),
          n: [`The mirrored position gets ${N(pct(P.mirror))} on average, so the lab calls this head “mirrored position”.`, 'The answer digit fits as well: in Reverse it always stands at the mirrored position.'] },
        { t: 'Doubt it', d: 'A model with the same settings learned Copy. Its answers are right as well.', alt: 'The attention map of head 1 on the task Copy', rule: 'right answers ≠ a telling map', draw: bigMap(() => cr, 0, { row: I }),
          n: [`Copy needs only the own digit. Yet position ${I} looks most at position ${q.top} (${N(pct(q.amax))}), and only ${N(pct(q.keys[I].alpha))} at itself.`, `Right digits: ${N(pc1(eC.acc))}.`] },
        { t: 'Test it', d: 'Switch the attention off in the trained model and see what breaks.', alt: 'Accuracy with and without attention for Reverse and Copy', tex: '\\mathbf a_i=\\mathbf 0\\ \\text{ for all } i',
          draw: (ctx, w, h, C) => { K.hbars(ctx, w, h, C, [['Reverse', eR.acc, C.blue], ['… without', oR.acc, C.rose], ['Copy', eC.acc, C.blue], ['… without', oC.acc, C.rose]].map(([s, v, c]) => ({ name: s, v, text: pct(v), color: c })), { name: 74, num: 44, max: 1 }); },
          n: [`Reverse falls from ${N(pc1(eR.acc))} to ${N(pc1(oR.acc))}: it needs its attention.`, `Copy ${oC.acc === eC.acc ? 'stays at' : `goes from ${N(pc1(eC.acc))} to`} ${N(pc1(oC.acc))}: its map did not explain the answers.`] }] };
    }
  };
  const STEPS_ = {}; Object.keys(STEPS).forEach(id => (STEPS_[id] = () => once('steps ' + id, STEPS[id])));

  /* ---------- the last lesson: a table of runs and one ceiling worked out ---------- */
  const acc = (t, c) => last(t + c).acc;
  const thumb = (t, c) => (ctx, w, h, C) => { const s = Math.min((w - 14) / 2, h - 10), x = (w - 2 * s - 6) / 2, y = (h - s) / 2; pats(t + c).forEach((p, q) => map(ctx, C, x + q * (s + 6), y, s, p.mean, HEAD(C)[q], { mask: c === 'mask' })); };
  const cellSet = (t, c) => { const o = { task: t, d: 16, lr: LR }; if (c === 'none') o.pos = 'none'; const m = c === 'mask'; if (m !== A.TASKS[t].causal) o.mask = m ? '1' : '0'; return o; };
  const WATCH = { copy: 'Copy needs no attention: press Train, and every setting learns it.', reverse: 'Press Train. Reverse needs the places and a view of the whole input.', induction: 'Press Train. The scored positions ask for the next digit of the repeated pattern.', max: 'Press Train. Every position asks for the largest digit so far.' };
  const ceiling = () => {
    const see = Array.from({ length: n }, (_, i) => n - 1 - i <= i), k = see.filter(Boolean).length, c = (k * 100 + (n - k) * 10) / n;
    return { alt: 'The cells where the answers stand: three are visible and three are hidden by the mask',
      draw: (ctx, w, h, C) => { const s = Math.min(w, h) - 22, x = (w - s) / 2 + 8, y = 19, cs = s / n; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const px = x + j * cs, py = y + i * cs; if (j > i) hatch(ctx, C, px, py, cs); else { ctx.fillStyle = C.surface; ctx.fillRect(px, py, cs, cs); } ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(px, py, cs, cs); if (j === n - 1 - i) { ctx.fillStyle = PG.mix(C.surface, see[i] ? C.green : C.rose, 0.4); ctx.fillRect(px + 1, py + 1, cs - 2, cs - 2); label(ctx, C, see[i] ? '✓' : '?', px + cs / 2, py + cs / 2 + 0.5, { align: 'center', bold: true, size: 11.5 }); } } for (let q = 0; q < n; q++) { label(ctx, C, String(q), x - 9, y + (q + 0.5) * cs, { align: 'center' }); label(ctx, C, String(q), x + (q + 0.5) * cs, y - 9, { align: 'center' }); } },
      intro: '<b>The best accuracy to expect</b> for Reverse with a causal mask. The marked cell of each row is where its answer stands.',
      steps: [`Positions ${see.map((v, i) => (v ? i : -1)).filter(i => i >= 0).join(', ')} can see their answer (✓). They can get ${N('100%')}.`, `Positions ${see.map((v, i) => (v ? -1 : i)).filter(i => i >= 0).join(', ')} cannot (?). The digits are random, so any guess is right in ${N('10%')} of the cases.`, `Average: ${W(`(${k} · 100 + ${n - k} · 10) / ${n} = ${c}%`)}`],
      so: `The trained model reached ${pc1(acc('reverse', 'mask'))} on the 100 test sequences. Lucky guesses move this a point or two up or down, but it stays near ${c}%: the information is missing.`, c };
  };

  /* ---------- the lessons ---------- */
  const has = v => v != null && v !== '';
  const fits = s => {
    const L = has(s.sn) && T.lessons.find(l => (l.scn || []).includes(s.sn)); if (L) return L.id;
    if (has(s.mx) && s.mx !== 'classic') return { detective: 'query', story: 'block', guess: 'maps', showdown: s.rv === 'mask' ? 'order' : s.rv === 'head' ? 'block' : 'query' }[s.mx] || 'start';
    if (s.task === 'copy') return 'maps';
    if (has(s.task) && s.task !== 'reverse') return 'choose';
    return s.pos === 'none' ? 'choose' : has(s.mask) || s.pos === 'sin' ? 'order' : +s.L === 2 || +s.H === 4 ? 'block' : s.view === 'lines' ? 'learn' : 'start';
  };
  const nPar = H => A.createModel({ task: 'reverse', T: n, d: 16, H, L: 1, mlp: 2, pos: 'learned' }, 1).nParams();
  const T = {
    title: 'How attention learns, from zero',
    lead: 'A transformer is the kind of network behind chatbots and translators. Here you train a very small one yourself, on a task so simple that you know the right answer. All lessons follow the same six digits.',
    lab: fits,
    lessons: [
      { id: 'start', short: 'Start here', title: 'A small transformer learns to reverse', color: 'slate',
        def: 'A <b>transformer</b> is a network that reads a sequence and lets every position collect information from other positions. This collecting is called <b>attention</b>.',
        idea: 'The model starts with random numbers and knows nothing. It practices on random digits, and you watch <b>where every position looks</b>. When it has learned the task, you can see the solution in the picture.',
        sym: '\\(x\\) is the input, \\(y\\) the <b>target</b> (the right answer) and \\(\\hat y\\) the model’s answer. \\(n\\) is the number of digits. Each digit is a <b>token</b>, one piece of the input. \\(\\alpha_{ij}\\) is the <b>attention weight</b>: the share that position \\(i\\) gives to position \\(j\\). \\(\\sum_j\\) means: add up over all positions \\(j\\).',
        facts: [['Our example', 'width 16 (numbers per position), learning rate 0.01. A fresh lab has 32 and 0.003, so it shows other numbers.'], ['Tasks', '<b>Reverse</b>, <b>Sort</b>, <b>Copy</b>, <b>Count occurrences</b> (how often is this digit in the input?), <b>Running maximum</b> (the largest digit so far), <b>Repeat a pattern</b> (what comes next?) and <b>Compare the neighbors</b> (is the left one smaller or larger than the right one?)'], ['Data', 'random digits, new ones in every step. The tiles use 100 fixed test sequences, every 10 steps.']],
        how: ['<b>Scenarios:</b> the bar above the lab. Each one sets up an idea with two or three versions. <b>Compare all</b> trains them and draws their curves together.', '<b>Run:</b> <b>Train</b> starts the learning, <b>Step</b> does one step, <b>Reset</b> goes back to the untrained model. The four tiles show how good it is.', '<b>Pictures:</b> on top the input, the prediction and the target. In the middle one map per head. Below the curves of loss and accuracy.', '<b>Inspector:</b> click a digit, a cell, a prediction, a head’s title or a curve to see its numbers. You can type your own digits.', '<b>Tabs on top:</b> Detective draws one query with its numbers, Storyteller replays it, Showdown compares two settings, and Guess first tests you.'],
        set: set(), run: 'Slow', watch: () => `The digits under the input turn green when they are right. In both maps a dark line grows from the lower left to the upper right. After about ${STEPS_N} steps the task is learned.`,
        ask: ['One line of code can reverse digits. Why train a network?', () => 'Because here you know the right answer and the right place to look, so you can check what the network does. In translation or chat the same parts are at work, but nobody can tell you in advance what the map should look like.'] },

      { id: 'query', short: 'One query', title: 'One query: how attention is calculated', color: 'blue',
        def: '<b>Attention</b> compares what one position looks for (its <b>query</b>) with what every position offers (its <b>key</b>). The better they match, the more of that position’s <b>value</b> it takes.',
        idea: () => `Think of a library: your question is the query, the titles are the keys, the books are the values. We follow position ${I} in head 1, <b>before any training</b>. Where it looks is still random, but the calculation is the same as later.`,
        sym: '\\(\\tilde{\\mathbf x}\\) is the vector (list of numbers) of a position after layer norm (lesson 4). \\(W_Q\\), \\(W_K\\) and \\(W_V\\) are tables of learned numbers. \\(i\\) looks, \\(j\\) is looked at. The dot \\(\\cdot\\) multiplies two vectors number by number and adds. \\(d_k\\) is how many numbers a query has. \\(e\\) is the number 2.718…, and \\(l\\) runs over all keys. The lab turns the tables on their side and writes \\(\\tilde{\\mathbf x}W_Q\\): the same numbers. Rounded percentages can miss 100 by a little. In the computer all positions ask at once.',
        facts: [['On the boxes', '<b>q·k</b> is the sum of products, <b>s</b> the scaled score, <b>α</b> the share, and ‖ ‖ the length of a vector'], ['Part', 'how far the weighted value points along the output o. A negative part points against it. All parts add up to ‖o‖.'], ['Good at', 'fetching information from any distance in one step', 'g'], ['Struggles with', 'long inputs: every position is compared with every other one, so twice the length means four times the scores', 'b']],
        set: set({ mx: 'detective', qi: I }), watch: () => `The row of key ${J} shows the numbers of the lesson: q·k, s and α. Click a box for its formula. Then press Train and watch almost all of the weight move to key ${J}.`,
        ask: ['Why divide by √d<sub>k</sub>?', () => { const F0 = before(), c = A.explainCell(F0, 0, 0, I, 0), t = M.argmax(c.alphas), b = A.softmaxRow(c.scores.map(v => v * Math.sqrt(c.dk))); return `The more products you add, the further apart the sums usually lie, and softmax turns large differences into almost all or nothing. The division keeps the spread about the same for every d<sub>k</sub>. Without the division the largest share here would be ${f(b[t])} instead of ${f(c.alphas[t])}. Lesson 7 trains a model without the division to see what that costs.`; }] },

      { id: 'order', scn: ['mask', 'places'], short: 'Places and masks', title: 'Knowing the place, hiding the future', color: 'gold',
        def: 'A <b>position vector</b> tells the model where a digit stands. A <b>causal mask</b> forbids a position to look at later ones.',
        idea: 'Attention compares contents, not places. By itself it sees a bag of digits. So the place is <b>added</b> to the vector, and where the future must stay secret, the mask <b>removes</b> keys.',
        sym: '\\(\\mathbf e\\) is the learned vector of a digit, the <b>token embedding</b>. \\(\\mathbf p_i\\) is the vector of position \\(i\\). \\(\\mathbf x^{(0)}\\) is what enters the first block. Because \\(e^{-\\infty}=0\\), a hidden key gets the share 0. Step 1 is exact for every model without position vectors and without a mask, trained or not (the lab calls it permutation-equivariant).',
        facts: [['You choose', '<b>Position information:</b> <b>Learned</b> (one trained vector per position), <b>Sinusoidal</b> (fixed waves of different speeds, nothing to learn) or <b>None</b>. <b>Causal mask:</b> on or off.'], ['Mask on', 'the model reads from left to right, like one that writes text (<b>decoder-style</b>)', 'g'], ['Mask off', 'every position sees the whole input (<b>bidirectional</b>)', 'g'], ['Struggles with', 'any task whose answer stands behind the mask', 'b']],
        set: set({ sn: 'mask', sv: 'all', mx: 'showdown', rv: 'mask', qi: I }), watch: () => `A is the model without a mask, B the same one with a mask. The hatched cells are hidden. Compare the two bars of each key: from key ${I + 1} on, B has 0%. Then choose the tab Classic and press “Compare all” in the bar above. The scenario “Word order” does the same for the position vectors.`,
        ask: ['Why would you hide the future on purpose?', () => 'A model that writes text must predict the next word. If it could see that word during training, it could copy it and would not have to learn anything about language. Lesson 8 catches a small model doing exactly that.'] },

      { id: 'block', short: 'Heads and blocks', title: 'From one head to the whole model', color: 'teal',
        def: 'A <b>transformer block</b> holds one attention layer with several <b>heads</b> and one small network, a <b>multilayer perceptron (MLP)</b>. Each adds its result to the vector of the position.',
        idea: () => `The vector is like a notebook: every layer reads it and <b>adds a note</b>. The notebook that runs through the model is the <b>residual stream</b>. Here is position ${I}, still before training, from its vector to its answer.`,
        sym: '\\(\\mu\\) is the mean of the numbers in a vector and \\(\\sigma\\) their spread. <b>Layer norm (LN)</b> does step 1 and then multiplies by a learned gain and adds a learned bias, which start at 1 and 0. The tiny \\(10^{-5}\\) prevents a division by zero. \\([\\,;\\,]\\) joins vectors. \\(W_O\\) and \\(W_{\\text{out}}\\) are learned tables; the biases \\(\\mathbf b\\) are learned too and start at 0. The units of the MLP bend their input with the <b>Gaussian error linear unit (GELU)</b>, the curve in step 4. \\(z_c\\) is the score of digit \\(c\\).',
        facts: () => [['You choose', `<b>Blocks</b> 1 or 2, <b>Heads per block</b> 1, 2 or 4, <b>Model width</b> d<sub>model</sub> 16 or 32, <b>MLP width</b> 2 or 4 times d. This model has ${N(int(nPar(2)))} trainable weights (learned numbers).`], ['How to pick', 'start small. One block and two heads are enough for these tasks with six digits. Add a block when a task needs two looks, one after the other.'], ['Good at', 'heads can look for different things at the same time', 'g'], ['Struggles with', 'more width and blocks mean more numbers to train, so every step takes longer', 'b']],
        set: set({ mx: 'story', qi: I }), watch: 'Press Replay, or Step › for one stage at a time. The last stage shows the two heads, W_O and the adding: compare the lengths with steps 2 and 3 of the lesson.',
        ask: ['Do more heads mean more learned numbers?', () => `No. The heads share the width: 16 numbers are cut into 2 pieces of 8, or 4 pieces of 4. ${new Set([1, 2, 4].map(nPar)).size === 1 ? `With 1, 2 or 4 heads this model has the same ${int(nPar(2))} trainable weights.` : ''} More heads look at more things, but each one with fewer numbers.`] },

      { id: 'heads', scn: ['heads'], short: 'One head or several', title: 'One head or several?', color: 'purple',
        def: 'One head hands back <b>one weighted average</b>. Several heads hand back several, so a position can collect different things at the same time.',
        idea: 'Some answers need two digits at once. Here a position compares its left neighbor with its right one. A new task, a new random start (seed 3), otherwise the same small model.',
        sym: '\\(x_{i-1}\\) and \\(x_{i+1}\\) are the neighbors of position \\(i\\). \\(\\mathbf v\\) is what a neighbor hands over, \\(\\alpha\\) its share, \\(\\mathbf o_i\\) the mix a head hands back. \\([\\,;\\,]\\) writes two mixes one after the other. Step 2 simplifies: real values are vectors that also know a little about the place, so an uneven mix can hold a bit more. That is how one head gets more than half of the answers right.',
        facts: () => [['You choose', '<b>Heads per block</b>: 1, 2 or 4'], ['How to pick', 'count the different things a position has to fetch at once. Have at least that many heads.'], ['Price', `none in weights: the heads share the width, so this model has ${N(int(sc('heads', 0, 0).tr.m.nParams()))} trainable weights with 1, 2 or 4 heads`, 'g'], ['Struggles with', 'too many heads for the width: 16 numbers in 4 heads leave each query only 4', 'b']],
        set: scSet('heads', 1), watch: 'The scenario “Number of heads” is open, with two heads. Press Train and watch one dark line grow on each side of the diagonal. Then press “Compare all”.',
        ask: ['Could a second block replace the second head?', () => 'Often, yes. The first block fetches one neighbor and writes it into the vector, the second block fetches the other one. Two heads do it at the same time, in one block. Large models use both: many heads and many blocks.'] },

      { id: 'learn', short: 'How it learns', title: 'Training: from random to right', color: 'orange',
        def: '<b>Training</b> means: let the model answer, measure how wrong it is, and change its numbers so that it is a little less wrong. The measure is called the <b>loss</b>.',
        idea: 'A right answer with high probability costs almost nothing. A right answer that the model thought unlikely costs a lot. After many small corrections the loss is low, and the attention map has found its pattern.',
        sym: '\\(p_i(y_i)\\) is the probability of the right digit at position \\(i\\). \\(N\\) counts the scored positions and \\(\\ln\\) is the natural logarithm. This loss is called <b>cross-entropy</b>. \\(w\\) is a learned number and \\(\\eta\\) the <b>learning rate</b>. The <b>slope</b> says how the loss changes when \\(w\\) grows. \\(\\hat m\\) and \\(\\hat v\\) are running averages of the slope and of its square, corrected because they start at 0. This method is called <b>Adam</b>. \\(\\varepsilon\\) is a tiny constant. In the first step nearly every number moves by about \\(\\eta\\). Very large slopes are shortened first.',
        facts: () => [['You choose', 'the <b>learning rate</b>: how far the numbers move in one step'], ['How to pick', `with ${LR} the model has ${pc1(last(MAIN).acc)} right after ${STEPS_N} steps, with ${SLOW} only ${pc1(last('slow').acc)}. Go up until the loss starts to jump, then take a smaller one.`], ['Tiles', '<b>Token accuracy</b> counts right digits. <b>Sequence accuracy</b> counts inputs with every digit right.'], ['New random start', 'other first numbers (the next seed), so another path. You cannot type a seed. Examples here use seed 1.']],
        set: set({ view: 'lines' }), run: 'Slow', watch: 'Lines instead of maps: left who looks, right where. A tangle of lines turns into one clean cross. Below, the loss falls on the left and the right answers rise on the right. Click a curve to read a step.',
        ask: ['The loss starts above the dashed line “guessing: ln 10”. What does that mean?', () => `A model that gives each of the ten digits 10% has the loss ln 10 = ${f(Math.log(10), 3)}. The untrained model starts at ${f(start().loss, 3)}, which is worse: its random numbers make it prefer some digits, and these are mostly wrong.`] },

      { id: 'scale', scn: ['scale'], short: 'Scaling the scores', title: 'Why the scores are scaled down', color: 'gold',
        def: '<b>Scaling</b> divides every score by √d<sub>k</sub> before the softmax. It keeps the shares soft at the start, so that every key can still be learned about.',
        idea: 'A share of nearly 100% looks like a decision. But before training the numbers are random, so it is a decision about nothing, and a very sharp one is hard to undo. Here: the task Sort, one head, width 32.',
        sym: '\\(d_k\\) is how many numbers a query has. \\(s_j\\) is the score of key \\(j\\) and \\(\\alpha_j\\) its share. \\(\\partial\\alpha_j/\\partial s_j\\) says how much the share changes when its score changes a little. It is at most 0.25, at a share of 50%. When it is near 0, the correction of the score is near 0 as well.',
        facts: [['You choose', '<b>Divide the scores by √d<sub>k</sub></b> under Model. Everybody leaves it on; here you may switch it off.'], ['Matters most', 'when d<sub>k</sub> is large: with 512 numbers the scores would be about 23 times as large', 'b'], ['Not the same', '“Without the √d<sub>k</sub> scaling (inference only)” under View changes a model that was trained <b>with</b> the division'], ['Good sign', 'a soft, pale map before training', 'g']],
        set: scSet('scale', 0), watch: 'The scenario “Scaling the scores” is open, without the division. Look at the map before you train: many rows give almost everything to one key. Now click “Fix: with division” and look again. Then press “Compare all”.',
        ask: ['Can the model without the division learn the task at all?', () => { const e = [0, 1].map(v => scAcc('scale', v)); return `Yes, only more slowly. After ${A.scenario('scale').E} steps it has ${pc1(e[0])} right, the other one ${pc1(e[1])}. With more steps it goes on learning. In a large model, with bigger vectors and many blocks, the loss of learning signal is much more serious.`; }] },

      { id: 'peek', scn: ['peek'], short: 'A model that cheats', title: 'A model that cheats, and how the mask stops it', color: 'orange',
        def: '<b>Peeking</b> means that a model reads the answer from the future instead of learning how to find it.',
        idea: 'A model learns whatever lowers the loss. If the answer stands in plain sight, reading it is the easiest way. The accuracy looks perfect, but the model cannot do the job for which you built it.',
        sym: '\\(x_{i+1}\\) is the next digit and \\(y_i\\) the target. \\(s_{ij}=-\\infty\\) gives a later key the share 0, as in lesson 3. Only positions 2 to 4 are scored: before them the pattern is not complete, and after them nothing comes.',
        facts: [['You choose', '<b>Causal mask</b> on or off'], ['Good for', 'every model that writes: chatbots, code, music', 'g'], ['Warning sign', 'results that are too good to be true. Somewhere the answer has leaked into the input.', 'b'], ['By chance', 'without a mask, some random starts look back instead, and others look ahead. Nothing decides between the two. Try <b>New random start</b>.']],
        set: scSet('peek', 0), watch: 'The scenario “Cheating” is open, with a broken pattern as input. Press Train and read the answer at position 3: it becomes 2. Click “Fix: causal mask” and train again: it becomes 9.',
        ask: ['The lab marks the 9 as wrong and the 2 as right. Is that not the wrong way round?', () => 'The lab compares with the digit that really comes next, and that is 2. But nobody can know this from the digits before it. The honest answer is the one the pattern suggests, 9. This is why one score is never the whole story.'] },

      { id: 'look', scn: ['look'], short: 'Place or content', title: 'Looking for a place, looking for a content', color: 'blue',
        def: 'A head can choose keys <b>by their place</b> (“the mirrored position”) or <b>by their content</b> (“the largest digit”). The task decides which.',
        idea: 'Queries and keys are made from the digit <b>and</b> its place. Training decides which of the two counts. You can find out without reading any weights: change the digits and see whether the map moves.',
        sym: 'Outlined cells: the place a query looks at most. The score in step 4 is the share a head gives to the keys that the rule names, averaged over inputs. “Largest digit” counts every copy of the largest digit so far.',
        facts: [['By place', 'Reverse. The digits do not matter for where to look.', 'g'], ['By content', 'Running maximum. The same query looks elsewhere when the digits change.', 'g'], ['Can be both', 'Sort: which place to look at depends on all digits together'], ['How to test', 'click a digit in the strip and type another one. The answer and the maps follow at once.']],
        set: scSet('look', 1), watch: () => `The scenario “Place or content” is open at Running maximum. Press Train. Then type ${NEW} into the box Sequence: the dark column moves. Do the same with “By place: Reverse”: the line stays.`,
        ask: ['How does a head find “the largest so far” without comparing all digits step by step?', () => 'The keys do the work. A large digit learns a key that gives a high score with every query, a small digit one with a low score. Softmax then gives almost everything to the highest score among the digits it may see. All comparisons happen at once.'] },

      { id: 'maps', scn: ['why'], short: 'Reading maps', title: 'What a map tells you, and what it does not', color: 'rose',
        def: 'An attention map shows <b>where a head looks</b>. It does not prove <b>why the model answers</b> as it does.',
        idea: 'The answer can also come through the residual stream, which carries the position’s own digit past the attention. So read the map as a hint, and test the hint.',
        sym: () => `\\(S\\) is the number of sequences and \\(\\alpha^{(s)}\\) the map for sequence \\(s\\). A pattern names the keys that count for query \\(i\\), such as “the mirrored position”. For “same digit” these keys change from input to input. Step 4 sets the output of the attention layer to zero after training. In the lab: “Attention switched off” under View. All runs here: ${STEPS_N} steps, seed 1.`,
        facts: [['Names in the lab', '<b>mirrored</b>, <b>own</b>, <b>previous</b> or <b>first position</b>, <b>same token</b>, <b>answer token</b> (wherever it stands), and <b>looks back</b> for the repeated pattern. A name needs at least 45%.'], ['Spread evenly', 'the head looks everywhere about equally: its <b>entropy</b> is above 85% of the maximum'], ['Mixed', 'no simple pattern fits'], ['Practice', 'the tab <b>Guess first</b> asks you where a query looks, and counts your score. Train first.']],
        set: scSet('why', 2), run: 'Slow', watch: 'The scenario “Map or reason?” is open at Copy, which is learned very fast. But do the maps show a diagonal, where every position looks at itself? Now tick “Attention switched off” under View: the answers stay right. Do the same with “Needed: Reverse”.',
        note: 'Read more: Jain and Wallace (2019), Attention is not Explanation, <a href="https://arxiv.org/abs/1902.10186" target="_blank" rel="noopener">arXiv:1902.10186</a>, and the reply by Wiegreffe and Pinter (2019), Attention is not not Explanation, <a href="https://arxiv.org/abs/1908.04626" target="_blank" rel="noopener">arXiv:1908.04626</a>. The transformer: Vaswani et al. (2017), <a href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noopener">arXiv:1706.03762</a>.',
        ask: ['Then why look at maps at all?', () => `They give you a good first idea to test. On Reverse the map says “mirrored position”, and switching the attention off confirms that the model depends on it: it falls to ${pc1(without(MAIN).acc)}, about as good as guessing one of ten digits.`] },

      { id: 'choose', short: 'Choosing', title: 'Which setting for which task?', color: 'green',
        def: 'Before you train, ask <b>what the answer depends on</b>: on the place of a digit, on digits that come later, or only on the digit itself.',
        idea: () => `Each cell is one model, trained for ${STEPS_N} steps: the average maps of its two heads, and its token accuracy on 100 test sequences. Click a cell to open that setting, then press Train.`,
        aspect: '1.7',
        table: { draw: thumb, rows: ROWS, cols: COLS, metric: 'token accuracy', score: acc, show: s => pc1(s), hi: s => s >= 0.95, set: cellSet, watch: t => WATCH[t],
          note: () => `Width 16, two heads, one block, learning rate ${LR}, seed 1. One run each: a look, not a contest. In Repeat a pattern test inputs also occur in training, because few patterns exist. Reverse without places still beats guessing: the model knows which digits are there, but not where. Repeat a pattern without a mask can peek at the next digit. Running maximum with neither places nor mask cannot know what “so far” means. With a mask it needs no places; that run is not shown. Sort and Count need more steps, so they are not shown.` },
        work: ceiling,
        tree: { q: 'Does the answer depend on where a digit stands?', ways: [
          ['yes', 'May a position see later digits?', [['yes: Reverse, Sort', 'positions, no mask', 'blue'], ['no: Repeat a pattern', 'positions, causal mask', 'purple']]],
          ['no', 'Does it need the other digits?', [['yes: Count occurrences, or Running maximum with its mask', 'no positions needed', 'orange'], ['no: Copy', 'no attention needed', 'slate']]]] },
        own: '<b>When a model gets stuck,</b> first ask whether it can see what it needs. Work out the best accuracy to expect, as in the example. Only then change the learning rate, the heads or the width. And repeat the run with <b>New random start</b>: one lucky run proves little.',
        set: set({ pos: 'none' }), run: 'Slow', watch: 'Reverse without places. The accuracy stays near one third, however long it trains. Then choose Learned under Position information and train again.',
        ask: ['Running maximum has a causal mask in the lab. Why is it natural there?', () => 'The answer at a position is the largest digit <b>so far</b>, so later digits must not count. The mask removes them, and nothing has to be learned about it. Without the mask the model must learn to ignore them, from the position vectors.'] }
    ],
    words: [['token', 'one piece of the input; here a digit'], ['sequence', 'tokens in a fixed order'], ['position', 'the place in the sequence, counted from 0'], ['target', 'the right answer'], ['vector', 'a list of numbers'], ['‖x‖, length', 'the size of a vector: the square root of the sum of its squared numbers'], ['query, key, value (Q, K, V)', 'what a position looks for, what it offers, and what it hands over'], ['attention weight (α)', 'the share one position gives another'], ['head', 'one attention calculation with its own tables'], ['softmax', 'turns scores into positive shares that add up to 1'], ['heat map', 'a table drawn as colored cells; darker means more attention'], ['bidirectional', 'every position sees the whole input'], ['causal mask (M)', 'hides later positions; decoder-style models use it'], ['sinusoidal', 'position vectors made of sine and cosine waves'], ['d<sub>model</sub>, d', 'how many numbers the vector of a position has'], ['d<sub>k</sub>', 'how many numbers a query has: d divided by the number of heads'], ['layer norm (LN₁, LN₂)', 'brings the numbers of a vector to a standard size, before attention and before the MLP'], ['multilayer perceptron (MLP)', 'a small network that works on every position alone'], ['GELU', 'Gaussian error linear unit, a smooth version of the rectified linear unit (ReLU)'], ['residual stream', 'the vector of a position on its way through the model; layers only add to it'], ['pre-norm', 'the layer norm stands before each layer, not after it'], ['concatenate', 'write vectors one after another'], ['training step', 'one round of answering, measuring and adjusting on 32 new sequences; the lab stops at 4,000'], ['Adam', 'the method that decides how far each number moves'], ['learning rate', 'the usual size of one move'], ['loss (cross-entropy)', 'the average of −ln of the probability given to the right answer'], ['chance loss', 'the loss of a model that gives all answers the same probability'], ['evaluation sequences', 'the 100 fixed test inputs, drawn apart from the training inputs; the same digits can turn up in both'], ['inference only', 'a change made when the trained model answers, without new training'], ['rival B', 'in Showdown, the same model with one change; A is the model as trained'], ['temperature (τ)', 'divides every score: above 1 the shares become more even, below 1 sharper'], ['entropy', 'how spread out a row is, in nats: 0 when one key gets everything, ln 6 when six keys share equally'], ['score span', 'the largest minus the smallest score in a row'], ['total variation distance', 'how different two rows are: 0 the same, 1 no overlap'], ['saturate', 'softmax gives almost everything to one key'], ['scenario', 'ready-made settings for one idea, with versions to compare'], ['peeking', 'reading the answer from a later position'], ['one-hot', 'one entry is 1 and all others are 0'], ['permutation', 'a new order of the same things'], ['induction head', 'a head that finds an earlier copy of the pattern and looks at what came next'], ['seed', 'the number that fixes the random start']]
  };
  T.lessons.forEach(l => { if (STEPS_[l.id]) l.steps = STEPS_[l.id]; });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = [MAIN, 'copyall', 'slow'].concat(Object.keys(CFG).filter(id => ![MAIN, 'copyall', 'slow'].includes(id))).flatMap(id => [20, 40, STEPS_N].map(s => () => upTo(id, s))).concat(ROWS.flatMap(([t]) => COLS.map(([c]) => () => pats(t + c))), [() => without(MAIN), () => without('copyall')],
    ['heads', 'scale', 'peek', 'look'].flatMap(k => { const s = A.scenario(k); return s.variants.flatMap((_, v) => Array.from({ length: s.E / 25 }, (_q, q) => () => sc(k, v, 25 * (q + 1)))).concat(s.variants.map((_, v) => () => scPat(k, v))); }), Object.values(STEPS_));
  T._check = { STEPS: STEPS_, sc, scSet, upTo, last, before, after, pats, without, acc, ceiling, XS, I, J, CFG };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).attention = T;
})();
