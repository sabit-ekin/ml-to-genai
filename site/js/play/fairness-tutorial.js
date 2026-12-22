/* The tutorial of the Fairness and bias lab: the content only (tutorial.js lays it out). Two made-up groups of loan applicants go
   through every lesson, and one crowd is followed: the 300 of group B's 1,000 applicants who would repay. Every picture and number is
   computed here with fairness-algo.js from the settings object that the example puts in the lab's link, so tutorial and lab agree.
   Colors as in the lab: group A blue, circle, solid; group B purple, square, dashed; would repay orange, would not teal, mistakes hatched. */
(function () {
  'use strict';
  const A = window.PGA.fairness, U = PG.tut, { f, same, rd, N, W } = U, once = U.memo(), KEYS = A.KEYS;

  /* ---------- the examples: the link parameters; the lab's defaults are left out ---------- */
  const SET = {
    start: { ta: 0.5 }, rates: { mx: 'pipe' }, thresholds: { lk: 0, tb: 0.405 }, criteria: { p: 'B', cr: 'dp' }, conflict: { p: 'C' }, fix: { p: 'B' }, choose: { d: 'loan' }
  };
  // what the lab builds from a link (fairness.js: st, mkG, resA, sol, fullC)
  const groups = s => once('g' + JSON.stringify([s.sc, s.pa, s.pb, s.da, s.db, s.sh]), () => {
    const S = A.SCEN[s.sc || 'sec'], z = (v, d) => (v == null ? d : v), sh = z(s.sh, S.B.share);
    return { A: A.norm({ mid: S.A.mid, sd: S.A.sd, d: z(s.da, S.A.d), base: z(s.pa, S.A.base), share: 1 - sh }), B: A.norm({ mid: S.B.mid, sd: S.B.sd, d: z(s.db, S.B.d), base: z(s.pb, S.B.base), share: sh }) };
  });
  const cuts = (s, ta, tb) => { const g = groups(s); return A.result(g.A, g.B, A.cut(ta), A.cut(tb)); };
  const partA = s => { const ta = s.ta == null ? 0.5 : s.ta; return cuts(s, ta, s.lk === 0 ? s.tb : ta); };
  const solve = (c, s) => once('s' + c + JSON.stringify(s || {}), () => { const g = groups(s || {}); return A.solve(c, g.A, g.B); });
  const partC = s => { const z = (v, d) => (v == null ? d : v), tp = z(s.tp, 0.8), fp = z(s.fp, 0.2), a = z(s.qa, 0.2), b = z(s.qb, 0.8); return { tp, fp, qa: a, qb: b, a: A.full({ base: a }, tp, fp), b: A.full({ base: b }, tp, fp) }; };
  // The most accurate pair of thresholds with equal precision. The lab has no such search: this one is ours (precision rises with the threshold here).
  const equalPpv = () => once('ppv', () => {
    const g = groups({}), at = (q, v) => { let lo = -1, hi = 2; for (let i = 0; i < 50; i++) { const m = (lo + hi) / 2; if (A.rates(q, m).ppv < v) lo = m; else hi = m; } return (lo + hi) / 2; };
    const val = v => { const ta = at(g.A, v), tb = at(g.B, v); return Object.assign(A.result(g.A, g.B, A.cut(ta), A.cut(tb)), { ta, tb }); };
    let lo = 0.5, hi = 1, best = null; for (let r = 0; r < 4; r++) { let bv = lo; for (let i = 1; i < 40; i++) { const v = lo + (hi - lo) * i / 40, q = val(v); if (!best || q.acc > best.acc) { best = q; bv = v; } else if (q.acc === best.acc) bv = v; } const d = (hi - lo) / 40; bv = best.a.ppv; lo = bv - d; hi = bv + d; }
    return best;
  });
  // the same rules at the thresholds as printed (4 decimals), so that a reader who enters them gets the printed rates; ok = they round like the lab's own
  const printed = k => once('p' + k, () => { const q = k === 'ppv' ? equalPpv() : solve(k), ta = rd(k === 'ppv' ? q.ta : q.polA[0].t, 4), tb = rd(k === 'ppv' ? q.tb : q.polB[0].t, 4), r = cuts({}, ta, tb); return Object.assign({}, r, { ta, tb, ok: KEYS.every(c => pt(r.gap[c]) === pt(q.gap[c])) && p1(r.acc) === p1(q.acc) }); });
  // the made-up table “Equipment loans” of the lab, with its two largest branches, at the threshold the lab picks for it
  const loans = () => once('loans', () => {
    const rows = A.csv('loan').trim().split('\n').slice(1).map(l => l.split(',')), names = [...new Set(rows.map(r => r[0]))];
    const P = A.pair(A.prepare(rows.map(r => +r[2]), rows.map(r => +r[1]), { levels: names, g: rows.map(r => names.indexOf(r[0])) }), 0, 1), r = A.solve('one', P.A, P.B), cnt = (g, q) => Object.fromEntries(['tp', 'fn', 'fp', 'tn'].map(k => [k, Math.round(g.n * q[k])]));
    return { P, r, a: cnt(P.A, r.a), b: cnt(P.B, r.b) };
  });

  /* ---------- text ---------- */
  const p1 = v => f(100 * v, 1) + '%', p0 = v => f(100 * v, 0) + '%', pt = v => f(100 * v, 1), n1 = v => f(1000 * v, 1), t3 = v => f(v, 3), t4 = v => f(v, 4);   // n1: people out of 1,000
  const tone = (c, s) => `<b style="white-space:nowrap;color:color-mix(in srgb,var(--p-${c}) 72%,var(--ink))">${s}</b>`, gA = tone('blue', '● A'), gB = tone('purple', '■ B');
  const pc = (v, w, d) => same(100 * v, w, d == null ? 1 : d);   // the share v prints as the percentage w
  const frac = (a, b) => W(`${a} / ${b}`);

  /* ---------- drawing ---------- */
  const INFO = { sel: 'Selection rate', tpr: 'TPR', fpr: 'FPR', ppv: 'Precision' }, PEAK = 2.15;
  function hatch(ctx, x, y, w, h, color, gap) { ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip(); ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.beginPath(); for (let q = x - h; q < x + w; q += gap || 7) { ctx.moveTo(q, y + h); ctx.lineTo(q + h, y); } ctx.stroke(); ctx.restore(); }
  const badge = (ctx, C, g, x, y, s) => PG.abBadge(ctx, g, x, y, g === 'A' ? C.blue : C.purple, s, { C, r: 9, size: 12 });
  // the score curves of one group (height: how common), its threshold and the mistakes; r = the place on the canvas; o = { t, bad, ticks, old }
  function dens(ctx, C, r, g, o) {
    const X = s => r.x + s * r.w, base = r.y + r.h, Y = v => base - v / PEAK * r.h, xs = Array.from({ length: 101 }, (_, i) => i / 100);
    if (o.t != null) { ctx.fillStyle = PG.rgba(C.slate, 0.12); ctx.fillRect(X(o.t), r.y, X(1) - X(o.t), r.h); }
    [['neg', C.teal, [5, 3], 1 - g.base], ['pos', C.orange, [], g.base]].forEach(([k, col, dash, w]) => {
      const P = xs.map(s => [X(s), Y(w * A.pdf(s, g[k][0], g[k][1]))]), body = () => { ctx.beginPath(); ctx.moveTo(P[0][0], base); P.forEach(q => ctx.lineTo(q[0], q[1])); ctx.lineTo(P[100][0], base); ctx.closePath(); };
      body(); ctx.fillStyle = PG.rgba(col, 0.2); ctx.fill();
      if (o.t != null && o.bad) { const x0 = k === 'neg' ? X(o.t) : X(0), x1 = k === 'neg' ? X(1) : X(o.t); ctx.save(); ctx.beginPath(); ctx.rect(x0, r.y, x1 - x0, r.h); ctx.clip(); body(); ctx.clip(); hatch(ctx, x0, r.y, x1 - x0, r.h, col, 6); ctx.restore(); }
      ctx.beginPath(); ctx.setLineDash(dash); P.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]))); ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.stroke(); ctx.setLineDash([]);
    });
    ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(X(0), base); ctx.lineTo(X(1), base); ctx.stroke();
    if (o.ticks) { [[0, 'left'], [0.5, 'center'], [1, 'right']].forEach(([v, al]) => PG.text(ctx, String(v), X(v), base + 10, { C, size: 11, align: al, color: C.ink2 })); PG.text(ctx, 'score', X(0.25), base + 10, { C, size: 11, align: 'center', color: C.ink2 }); }
    const bar = (t, w, d) => { ctx.setLineDash(d); ctx.beginPath(); ctx.moveTo(X(t), r.y); ctx.lineTo(X(t), base); ctx.strokeStyle = C.ink; ctx.lineWidth = w; ctx.stroke(); ctx.setLineDash([]); };
    if (o.old != null) { bar(o.old, 1.2, [3, 3]); const y = r.y + 0.12 * r.h; PG.arrow(ctx, X(o.old), y, X(o.t) + (o.t < o.old ? 2 : -2), y, { color: C.ink, lw: 2, head: 7 }); }
    if (o.t != null) bar(o.t, 2.4, []);
    return { X, Y, base };
  }
  // groups A and B one above the other, each with its threshold
  const pairPic = (s, ta, tb, o) => (ctx, w, h, C) => {
    const G = groups(s), rh = (h - 22) / 2; o = o || {};
    [['A', ta], ['B', tb]].forEach(([g, t], k) => { const y = k * rh; dens(ctx, C, { x: 8, y: y + 22, w: w - 16, h: rh - 26 }, G[g], { t, bad: true, ticks: k === 1, old: k && o.old != null ? o.old : null }); badge(ctx, C, g, 6, y + 11, ''); PG.text(ctx, `t = ${t}`, w - 8, y + 11, { C, bold: true, size: 12, align: 'right' }); });
  };
  // 1,000 people as areas: the width is the base rate, the part below the thick line is approved. o = { den: cells that count, num: cells on top of the fraction, text(cell) }
  function mosaic(ctx, C, r, q, o) {
    const xs = r.x + r.w * q.base, bt = r.y + r.h, yT = bt - r.h * q.tpr, yF = bt - r.h * q.fpr, x1 = r.x + r.w;
    const cell = { fn: [r.x, r.y, xs - r.x, yT - r.y, C.orange, 1], tp: [r.x, yT, xs - r.x, bt - yT, C.orange, 0], tn: [xs, r.y, x1 - xs, yF - r.y, C.teal, 0], fp: [xs, yF, x1 - xs, bt - yF, C.teal, 1] };
    Object.entries(cell).forEach(([k, [x, y, w, h, col, bad]]) => {
      const on = !o.den || o.den.includes(k), top = o.num && o.num.includes(k);
      ctx.fillStyle = PG.rgba(col, on ? (top ? 0.55 : 0.2) : 0.05); ctx.fillRect(x, y, w, h); if (bad && on) hatch(ctx, x, y, w, h, PG.rgba(col, 0.55));
      ctx.strokeStyle = on ? col : C.line; ctx.lineWidth = 1.2; ctx.strokeRect(x, y, w, h);
    });
    ctx.beginPath(); ctx.moveTo(r.x, yT); ctx.lineTo(xs, yT); ctx.lineTo(xs, yF); ctx.lineTo(x1, yF); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.6; ctx.stroke();
    if (o.text) Object.entries(cell).forEach(([k, [x, y, w, h]]) => { if (o.den && !o.den.includes(k)) return; [].concat(o.text(k)).forEach((s, i, L) => PG.text(ctx, s, x + w / 2, y + h / 2 + (i - (L.length - 1) / 2) * 14, { C, bold: true, size: 12, align: 'center', halo: true })); });
  }
  // the four rates of both groups on one scale from 0 to 100%: circle A, square B, the line between them is the gap
  const gaps = (r, keep) => (ctx, w, h, C) => KEYS.forEach((k, i) => {
    const rh = (h - 8) / 4, y = 4 + i * rh, on = (keep || []).includes(k), l = 16, X = v => l + (w - 2 * l) * v, ym = y + rh * 0.68, eq = r.gap[k] < 5e-4, col = eq ? C.good : C.rose;
    if (on) { ctx.fillStyle = PG.rgba(C.green, 0.14); ctx.fillRect(4, y + 1, w - 8, rh - 2); }
    PG.text(ctx, INFO[k], 10, y + 12, { C, size: 12, bold: true }); PG.text(ctx, eq ? 'equal ✓' : `gap ${pt(r.gap[k])}`, w - 10, y + 12, { C, size: 12, bold: true, align: 'right', color: col });
    ctx.strokeStyle = C.line; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(0), ym); ctx.lineTo(X(1), ym); ctx.stroke();
    ctx.strokeStyle = col; ctx.lineWidth = 4; ctx.beginPath(); ctx.moveTo(X(r.a[k]), ym); ctx.lineTo(X(r.b[k]), ym); ctx.stroke();
    PG.marker(ctx, X(r.b[k]), ym, eq ? 8.5 : 6, 1, C.purple, C.surface, 1.4); PG.marker(ctx, X(r.a[k]), ym, eq ? 5 : 6, 0, C.blue, C.surface, 1.4);
  });
  const TK = [[0, '0'], [0.5, '0.5'], [1, '1']];
  // the ROC plane: both curves, and o.more(ctx, v, C) on top; o.reach shades what both groups can reach
  const roc = (G, o) => (ctx, w, h, C) => {
    const v = U.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: 0, y1: 1 }, { x: 'FPR', y: 'TPR', xt: TK, yt: TK }), low = G.A.d < G.B.d ? G.A : G.B;
    if (o.reach) { ctx.beginPath(); ctx.moveTo(v.X(0), v.Y(0)); A.hullPts(low).forEach(q => ctx.lineTo(v.X(q[0]), v.Y(q[1]))); ctx.lineTo(v.X(1), v.Y(1)); ctx.closePath(); ctx.fillStyle = PG.rgba(C.green, 0.18); ctx.fill(); }
    U.seg(ctx, v, [0, 0], [1, 1], C.ink2, 1.1, [4, 4]);
    U.line(ctx, v, A.hullPts(G.B), C.purple, 2.4, [7, 4]); U.line(ctx, v, A.hullPts(G.A), C.blue, 2.4); o.more(ctx, v, C);
  };
  const mark = (ctx, v, C, g, q, big) => PG.marker(ctx, v.X(q.fpr), v.Y(q.tpr), big || 6.5, g === 'A' ? 0 : 1, g === 'A' ? C.blue : C.purple, C.ink, 1.6);
  const two = r => (ctx, v, C) => { U.seg(ctx, v, [r.a.fpr, r.a.tpr], [r.b.fpr, r.b.tpr], C.rose, 2.4); const near = Math.hypot(r.a.fpr - r.b.fpr, r.a.tpr - r.b.tpr) < 0.05; mark(ctx, v, C, 'B', r.b, near ? 8.5 : 0); mark(ctx, v, C, 'A', r.a, near ? 5 : 0); if (near) { U.tag(ctx, v, 'A and B', [r.b.fpr, r.b.tpr], C, 12, 13); return; } U.tag(ctx, v, 'A', [r.a.fpr, r.a.tpr], C, 9, 12); U.tag(ctx, v, 'B', [r.b.fpr, r.b.tpr], C, 9, 12); };

  /* ---------- the charts ---------- */
  const STEPS = {
    start() {
      const G = groups(SET.start), r = partA(SET.start), t = 0.5, s = 0.53, dia = (ctx, C, v) => { const x = v.X(s), y = v.base - 11, q = 7; ctx.beginPath(); ctx.moveTo(x, y - q); ctx.lineTo(x + q, y); ctx.lineTo(x, y + q); ctx.lineTo(x - q, y); ctx.closePath(); ctx.fillStyle = C.ink; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.6; ctx.stroke(); };
      const one = (o, more) => (ctx, w, h, C) => { const v = dens(ctx, C, { x: 8, y: 40, w: w - 16, h: h - 64 }, G.B, Object.assign({ ticks: true }, o)); badge(ctx, C, 'B', 6, 13, ''); more(ctx, v, C, w); dia(ctx, C, v); }, names = (ctx, v, C) => { PG.text(ctx, 'would not repay', v.X(0.4) - 8, v.Y(2) - 8, { C, size: 12, bold: true, align: 'center', color: C.teal, halo: true }); PG.text(ctx, 'would repay', v.X(0.82), v.Y(0.62), { C, size: 12, bold: true, align: 'center', color: C.orange, halo: true }); };
      const miss = [1 - r.a.tpr, 1 - r.b.tpr], hs = [G.B.base * A.pdf(s, G.B.pos[0], G.B.pos[1]), (1 - G.B.base) * A.pdf(s, G.B.neg[0], G.B.neg[1])], h3 = hs.map(v => rd(v, 3));
      return { ok: pc(h3[0] / (h3[0] + h3[1]), 100 * A.posterior(G.B, s)) && same(rd(100 * miss[1], 1) - rd(100 * miss[0], 1), 100 * r.gap.tpr, 1), list: [
        { t: 'Score', d: 'A model gives every applicant a number.', alt: 'The scores of group B: two overlapping bell curves, with one applicant marked', rule: 'higher score = <br>more likely to repay', draw: one({}, names),
          n: [`Follow one applicant ◆ of group B with score ${N(s)}. There the orange curve is ${N(t3(hs[0]))} high and the teal one ${N(t3(hs[1]))}.`, `${W(`${t3(hs[0])} / (${t3(hs[0])} + ${t3(hs[1])}) = ${p1(A.posterior(G.B, s))}`)} of B’s applicants with this score would repay.`] },
        { t: 'Cut', d: 'One line, the threshold t, turns scores into decisions.', alt: 'The same curves with the threshold at 0.5', tex: '\\hat y=1\\iff s\\ge t', draw: one({ t }, (ctx, v, C, w) => { PG.text(ctx, 'denied', v.X(t) - 7, 30, { C, size: 12, bold: true, align: 'right' }); PG.text(ctx, 'approved', v.X(t) + 7, 30, { C, size: 12, bold: true }); }),
          n: [`Here t = ${N(t)}. ◆ has ${N(`${s} ≥ ${t}`)}, so ◆ is approved.`, 'The rule does not look at the group.'] },
        { t: 'Check', d: 'Compare each decision with what would really happen.', alt: 'The mistakes on both sides of the threshold are hatched', rule: 'hatched = a mistake', draw: one({ t, bad: true }, (ctx, v, C) => { PG.text(ctx, 't', v.X(t), 30, { C, size: 13, bold: true, align: 'center' }); }),
          n: ['Orange, left of the line: would repay, but denied.', 'Teal, right of the line: would not repay, but approved.'] },
        { t: 'Compare', d: 'Do the mistakes fall on both groups alike?', alt: 'Both groups with the same threshold', tex: '\\text{gap}=|\\,\\text{rate}_A-\\text{rate}_B\\,|', draw: pairPic(SET.start, t, t),
          n: [`Denied, of those who would repay: ${gA} ${N(p1(miss[0]))}, ${gB} ${N(p1(miss[1]))}.`, `The gap is ${N(pt(r.gap.tpr))} percentage points, with one rule for all.`] }] };
    },
    rates() {
      const r = partA(SET.rates), a = r.a, b = r.b, v = k => rd(1000 * b[k], 1), u = k => rd(1000 * a[k], 1), S = o => (ctx, w, h, C) => { mosaic(ctx, C, { x: 8, y: 26, w: w - 16, h: h - 34 }, b, Object.assign({ text: k => (o.den ? [n1(b[k])] : [k.toUpperCase(), n1(b[k])]) }, o)); PG.text(ctx, 'would repay', 8, 13, { C, size: 11.5, bold: true, color: C.orange }); PG.text(ctx, 'would not', w - 8, 13, { C, size: 11.5, bold: true, align: 'right', color: C.teal }); };
      const Q = [['tpr', ['tp'], ['tp', 'fn']], ['fpr', ['fp'], ['fp', 'tn']], ['sel', ['tp', 'fp'], ['tp', 'fp', 'fn', 'tn']], ['ppv', ['tp'], ['tp', 'fp']]], sum = (z, K) => K.reduce((q, k) => q + z(k), 0);
      const ok = Q.every(([k, n, d]) => pc(sum(v, n) / sum(v, d), 100 * b[k]) && pc(sum(u, n) / sum(u, d), 100 * a[k])) && same(sum(v, ['tp', 'fn']), 1000 * b.base, 1) && same(sum(v, ['fp', 'tn']), 1000 * (1 - b.base), 1);
      const line = (k, n, d) => [`${gB}: ${W(`${n.length > 1 ? `(${n.map(q => f(v(q), 1)).join(' + ')})` : f(v(n[0]), 1)} / ${d.length > 2 ? '1,000' : d.length > 1 && k === 'ppv' ? `(${d.map(q => f(v(q), 1)).join(' + ')})` : f(sum(v, d), 0)} = ${p1(b[k])}`)}`, `${gA}: ${N(p1(a[k]))}`];
      return { ok, list: [
        { t: 'Count', d: 'Sort 1,000 applicants of B into four boxes.', alt: 'The four outcomes of group B as areas', tex: '\\begin{gathered}TP+FN+FP+TN\\\\=1{,}000\\end{gathered}', draw: S({}),
          n: [`${N(f(1000 * b.base, 0))} would repay, ${N(f(1000 * (1 - b.base), 0))} would not.`, 'Each box is an area under B’s curves at t = 0.5 (lesson 1), times 1,000. Below the thick line: approved.'] },
        { t: 'TPR', d: 'True positive rate (TPR): of those who would repay, the share approved.', alt: 'True positives out of all who would repay', tex: '\\frac{TP}{TP+FN}', draw: S({ num: ['tp'], den: ['tp', 'fn'] }), n: line(...Q[0]) },
        { t: 'FPR', d: 'False positive rate (FPR): of those who would not repay, the share approved.', alt: 'False positives out of all who would not repay', tex: '\\frac{FP}{FP+TN}', draw: S({ num: ['fp'], den: ['fp', 'tn'] }), n: line(...Q[1]) },
        { t: 'Selection', d: 'Selection rate: of everyone, the share approved.', alt: 'All approved out of everyone', tex: '\\frac{TP+FP}{\\text{all}}', draw: S({ num: ['tp', 'fp'], den: ['tp', 'fp', 'fn', 'tn'] }), n: line(...Q[2]) },
        { t: 'Precision', d: 'Of the approved, the share who would repay.', alt: 'True positives out of all approved', tex: '\\frac{TP}{TP+FP}', draw: S({ num: ['tp'], den: ['tp', 'fp'] }), n: line(...Q[3]) }] };
    },
    thresholds() {
      const G = groups({}), t = 0.5, lo = SET.thresholds.tb, hi = rd(A.match('fpr', G.A, t, G.B), 4), r0 = cuts({}, t, t), r1 = partA(SET.thresholds), r2 = cuts({}, t, hi), z = (k, x) => rd((x - G.A[k][0]) / G.A[k][1], 4), m = (g, k) => f(G[g][k][0]), sd = g => f(G[g].sd);
      const move = (k, T) => W(`${m('B', k)} ${z(k, t) < 0 ? '−' : '+'} ${f(Math.abs(z(k, t)))} · ${sd('B')} = ${t3(T)}`), ok = same(G.B.pos[0] + z('pos', t) * G.B.sd, lo, 6) && same(G.B.neg[0] + z('neg', t) * G.B.sd, hi, 6) && r1.gap.tpr < 5e-4 && r2.gap.fpr < 5e-4 && same(z('pos', t), rd(z('pos', t), 2), 4);
      return { ok, r0, r1, r2, hi, list: [
        { t: 'One rule', d: 'Both groups get the same threshold.', alt: 'Both groups with the threshold 0.5', tex: 't_A=t_B', draw: pairPic({}, t, t),
          n: [`TPR: ${gA} ${N(p1(r0.a.tpr))}, ${gB} ${N(p1(r0.b.tpr))}.`, `FPR: ${gA} ${N(p1(r0.a.fpr))}, ${gB} ${N(p1(r0.b.fpr))}.`, `Overall accuracy ${N(p1(r0.acc))}: half of all applicants are in A, half in B.`] },
        { t: 'Lower B’s', d: 'Move B’s line until both groups have the same TPR.', alt: 'The threshold of group B moves left', tex: '\\begin{gathered}\\mathrm{TPR}_A=\\mathrm{TPR}_B\\end{gathered}', draw: pairPic({}, t, lo, { old: t }),
          n: [`A’s line is ${W(`(${m('A', 'pos')} − ${f(t)}) / ${sd('A')} = ${f(Math.abs(z('pos', t)))}`)} standard deviations (SD) below its orange mean. Put B’s there too: ${move('pos', lo)}.`, `TPR ${N(p1(r1.b.tpr))} in both. But B’s FPR rises to ${N(p1(r1.b.fpr))}, and accuracy falls to ${N(p1(r1.acc))}.`] },
        { t: 'Or raise it', d: 'Move B’s line until both groups have the same FPR.', alt: 'The threshold of group B moves right', tex: '\\begin{gathered}\\mathrm{FPR}_A=\\mathrm{FPR}_B\\end{gathered}', draw: pairPic({}, t, hi, { old: t }),
          n: [`Now measure from the teal mean: ${move('neg', hi)}.`, `FPR ${N(p1(r2.b.fpr))} in both, accuracy ${N(p1(r2.acc))}. But ${N(p1(1 - r2.b.tpr))} of B’s applicants who would repay are now denied.`] },
        { t: 'See them all', d: 'Draw every possible threshold of each group as one curve.', alt: 'The ROC curves of both groups with three thresholds of group B', rule: 'one threshold = one point',
          draw: roc(G, { more: (ctx, v, C) => { const q = r0.a; U.seg(ctx, v, [0, q.tpr], [r1.b.fpr, q.tpr], C.ink2, 1.3, [3, 3]); U.seg(ctx, v, [q.fpr, 0], [q.fpr, q.tpr], C.ink2, 1.3, [3, 3]); [[r1.b, lo], [r0.b, t], [r2.b, hi]].forEach(([b, x]) => { mark(ctx, v, C, 'B', b, 5.5); U.tag(ctx, v, t3(x).replace(/0+$/, ''), [b.fpr, b.tpr], C, 10, 10); }); mark(ctx, v, C, 'A', q); U.tag(ctx, v, 'A', [q.fpr, q.tpr], C, -16, -8); } }),
          n: ['B’s point slides along the dashed curve. It can share A’s height (TPR) or A’s place across (FPR).', 'It cannot reach A’s point: B’s curve runs below A’s, except at the two corners.'] }] };
    },
    criteria() {
      const dp = printed('dp'), eo = printed('eo'), pp = printed('ppv'), od = solve('odds'), c = [dp, eo, od], rep = r => rd(1000 * r.b.tp, 1), left = r => { const k = KEYS.slice().sort((x, y) => r.gap[y] - r.gap[x])[0]; return `Largest gap left: ${k === 'tpr' || k === 'fpr' ? INFO[k] : INFO[k].toLowerCase()}, ${N(pt(r.gap[k]))} points.`; };
      const ok = dp.ok && eo.ok && pp.ok && dp.gap.sel < 5e-4 && eo.gap.tpr < 5e-4 && od.gap.tpr < 5e-4 && od.gap.fpr < 5e-4 && pp.gap.ppv < 5e-4 && c.concat(pp).every(r => pc(rep(r) / 300, 100 * r.b.tpr));
      const who = r => `Of B’s 300 who would repay, ${N(f(rep(r), 1))} are approved: ${N(p1(r.b.tpr))}.`, acc = r => `Accuracy ${N(p1(r.acc))}.`, ts = r => `${gA} ${N(t4(r.ta))}, ${gB} ${N(t4(r.tb))}`;
      return { ok, dp, eo, od, pp, list: [
        { t: 'Demographic parity', d: 'Look at everyone. The same share is approved.', alt: 'Gaps under demographic parity: the selection rates are equal', tex: 'q_A=q_B', draw: gaps(dp, KEYS.slice(0, 1)), n: [`Thresholds ${ts(dp)}: ${N(p1(dp.a.sel))} of both groups are approved. ${acc(dp)}`, who(dp), left(dp)] },
        { t: 'Equal opportunity', d: 'Look at those who would repay. The same share is approved.', alt: 'Gaps under equal opportunity: the true positive rates are equal', tex: '\\mathrm{TPR}_A=\\mathrm{TPR}_B', draw: gaps(eo, ['tpr']), n: [`Thresholds ${ts(eo)}: TPR ${N(p1(eo.a.tpr))} in both. ${acc(eo)}`, who(eo), left(eo)] },
        { t: 'Equalized odds', d: 'Look at both kinds of people, each on its own.', alt: 'Gaps under equalized odds: both error rates are equal', tex: '\\begin{gathered}\\mathrm{TPR}_A=\\mathrm{TPR}_B\\\\\\mathrm{FPR}_A=\\mathrm{FPR}_B\\end{gathered}', draw: gaps(od, ['tpr', 'fpr']), n: [`TPR ${N(p1(od.a.tpr))} and FPR ${N(p1(od.a.fpr))} in both. ${acc(od)} It takes a lottery in A (lesson 6).`, who(od), left(od)] },
        { t: 'Equal precision', d: 'Look at the approved. The same share would repay.', alt: 'Gaps under equal precision', tex: '\\frac{TP_A}{TP_A+FP_A}=\\frac{TP_B}{TP_B+FP_B}', draw: gaps(pp, ['ppv']), n: [`Thresholds ${ts(pp)}: precision ${N(p1(pp.a.ppv))} in both. ${acc(pp)}`, who(pp), left(pp)] }] };
    },
    conflict() {
      const q = partC(SET.conflict), T = k => ({ a: Math.round(1000 * q.a[k]), b: Math.round(1000 * q.b[k]) }), tp = T('tp'), fp = T('fp'), odd = p => p / (1 - p), lr = q.tp / q.fp;
      const ok = [['a', q.qa], ['b', q.qb]].every(([g, p]) => same(1000 * p * q.tp, tp[g], 6) && same(1000 * (1 - p) * q.fp, fp[g], 6) && pc(tp[g] / (tp[g] + fp[g]), 100 * q[g].ppv) && same(rd(odd(p), 2) * rd(lr, 2), tp[g] / fp[g], 6));
      const both = text => (ctx, w, h, C) => ['A', 'B'].forEach((g, k) => { const rh = h / 2, z = k ? q.b : q.a; badge(ctx, C, g, 6, k * rh + 12, `${p0(z.base)} would repay`); if (text) mosaic(ctx, C, { x: 8, y: k * rh + 25, w: w - 16, h: rh - 31 }, z, { text: c => (c === 'tp' || c === 'fp' ? String(Math.round(1000 * z[c])) : ''), den: ['tp', 'fp', 'fn', 'tn'], num: ['tp', 'fp'] }); else { const y = k * rh + 25, H = rh - 31, W0 = w - 16; [[8, W0 * z.base, C.orange, z.base], [8 + W0 * z.base, W0 * (1 - z.base), C.teal, 1 - z.base]].forEach(([x, ww, col, s]) => { ctx.fillStyle = PG.rgba(col, 0.25); ctx.fillRect(x, y, ww, H); ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.strokeRect(x, y, ww, H); PG.text(ctx, String(Math.round(1000 * s)), x + ww / 2, y + H / 2, { C, size: 13, bold: true, align: 'center' }); }); } });
      return { ok, q, list: [
        { t: 'Two base rates', d: 'In A few would repay, in B most would.', alt: 'Two groups, one with 20% and one with 80% who would repay', tex: `\\pi_A=${q.qa},\\quad \\pi_B=${q.qb}`, draw: both(false), n: [`Of 1,000 applicants, ${N(1000 * q.qa)} would repay in ${gA} and ${N(1000 * q.qb)} in ${gB}.`] },
        { t: 'Same mistakes', d: 'Both groups get the same TPR and the same FPR.', alt: 'The approved part of both groups, below the thick line', tex: '\\begin{gathered}TP=\\pi\\cdot\\mathrm{TPR}\\\\FP=(1-\\pi)\\cdot\\mathrm{FPR}\\end{gathered}', draw: both(true), n: [`TPR ${N(p0(q.tp))}, FPR ${N(p0(q.fp))}. Below the thick line: approved.`].concat([['a', gA, q.qa], ['b', gB, q.qb]].map(([g, s, p]) => `${s}: ${W(`${1000 * p} · ${q.tp} = ${tp[g]}`)} right, ${W(`${rd(1000 * (1 - p), 0)} · ${q.fp} = ${fp[g]}`)} wrong.`)) },
        { t: 'Approved only', d: 'Now look at the approved. How many would repay?', alt: 'The approved of each group, split into right and wrong', tex: '\\text{precision}=\\frac{TP}{TP+FP}',
          draw: (ctx, w, h, C) => ['a', 'b'].forEach((g, k) => { const rh = h / 2, y = k * rh + 30, H = rh - 58, W0 = w - 20, s = q[g].ppv; badge(ctx, C, 'AB'[k], 8, k * rh + 15, `${tp[g] + fp[g]} approved`); ctx.fillStyle = PG.rgba(C.orange, 0.55); ctx.fillRect(10, y, W0 * s, H); ctx.fillStyle = PG.rgba(C.teal, 0.25); ctx.fillRect(10 + W0 * s, y, W0 * (1 - s), H); hatch(ctx, 10 + W0 * s, y, W0 * (1 - s), H, C.teal); ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4; ctx.strokeRect(10, y, W0, H); PG.text(ctx, `${tp[g]} right`, 10, y + H + 13, { C, size: 12, bold: true, color: C.orange }); PG.text(ctx, `${fp[g]} wrong`, w - 10, y + H + 13, { C, size: 12, bold: true, align: 'right', color: C.teal }); }),
          n: [['a', gA], ['b', gB]].map(([g, s]) => `${s}: ${W(`${tp[g]} / (${tp[g]} + ${fp[g]}) = ${p1(q[g].ppv)}`)}`).concat('An approval is right far more often in B.') },
        { t: 'Why', d: 'Count the right approvals per wrong one.', alt: 'Precision rises with the base rate', tex: '\\frac{TP}{FP}=\\frac{\\pi}{1-\\pi}\\cdot\\frac{\\mathrm{TPR}}{\\mathrm{FPR}}',
          draw: (ctx, w, h, C) => { const v = U.axes(ctx, w, h, C, { x0: 0, x1: 1, y0: 0, y1: 1 }, { x: 'base rate π', y: 'precision', xt: [[0, '0'], [0.2, '0.2'], [0.8, '0.8']], yt: TK }), P = []; for (let i = 0; i <= 100; i++) P.push([i / 100, i ? A.ppv(i / 100, q.tp, q.fp) : 0]); U.line(ctx, v, P, C.rose, 2.6); [['A', q.qa, q.a.ppv], ['B', q.qb, q.b.ppv]].forEach(([g, x, y], j) => { U.seg(ctx, v, [x, 0], [x, y], C.ink2, 1.2, [3, 3]); PG.marker(ctx, v.X(x), v.Y(y), 6.5, j, j ? C.purple : C.blue, C.ink, 1.6); PG.text(ctx, `${g} ${p1(y)}`, v.X(x) + (j ? -9 : 11), v.Y(y) + (j ? -9 : 9), { C, bold: true, size: 13, halo: true, align: j ? 'right' : 'left' }); }); },
          n: [['a', gA, q.qa], ['b', gB, q.qb]].map(([g, s, p]) => `${s}: ${W(`${f(odd(p), p < 0.5 ? 2 : 0)} · ${f(lr, 0)} = ${f(tp[g] / fp[g], 0)}`)} right per wrong one.`).concat(`The first factor comes from the base rate: ${W(`${q.qa} / ${rd(1 - q.qa, 1)}`)} in A, ${W(`${q.qb} / ${rd(1 - q.qb, 1)}`)} in B. The second, ${W(`${q.tp} / ${q.fp} = ${f(lr, 0)}`)}, is the same in both.`) }] };
    },
    fix() {
      const G = groups({}), one = solve('one'), eo = printed('eo'), od = solve('odds'), S4 = { db: 2.5 }, G4 = groups(S4), inf = solve('one', S4), pol = od.polA, P = pol.map(c => A.point(G.A, c.t)), mix = k => pol.reduce((s, c, i) => s + rd(rd(c.w, 3) * rd(P[i][k], 3), 9), 0);
      const ok = same(mix('tpr'), od.a.tpr, 3) && same(mix('fpr'), od.a.fpr, 3) && pol.length === 2, g2 = r => `Gaps: TPR ${N(pt(r.gap.tpr))}, FPR ${N(pt(r.gap.fpr))} points.`, acc = r => `Accuracy ${N(p1(r.acc))}.`, lot = k => W(`${pol.map((c, i) => `${t3(c.w)} · ${t3(P[i][k])}`).join(' + ')} = ${t3(od.a[k])}`);
      return { ok, one, eo, od, inf, list: [
        { t: 'Measure', d: 'Start from the most accurate single threshold.', alt: 'ROC curves with the points of both groups far apart', rule: 'thick line = how far apart<br>the error rates are', draw: roc(G, { more: two(one) }), n: [`t = ${N(t3(one.t))} for both.`, g2(one), acc(one)] },
        { t: 'Own thresholds', d: 'Give each group its own, here with equal TPR.', alt: 'Both points at the same height', tex: '\\mathrm{TPR}_A=\\mathrm{TPR}_B', draw: roc(G, { more: two(eo) }), n: [`${gA} ${N(t4(eo.ta))}, ${gB} ${N(t4(eo.tb))}.`, g2(eo), acc(eo)] },
        { t: 'Add a lottery', d: 'Bring A down to a point that B can reach too (green).', alt: 'A mixes two thresholds to reach the point of B', tex: '\\begin{gathered}\\mathrm{TPR}_A=\\\\w_1\\mathrm{TPR}_1+w_2\\mathrm{TPR}_2\\end{gathered}',
          draw: roc(G, { reach: true, more: (ctx, v, C) => { U.seg(ctx, v, [P[0].fpr, P[0].tpr], [P[1].fpr, P[1].tpr], C.blue, 1.8, [4, 3]); P.forEach((q, i) => { PG.marker(ctx, v.X(q.fpr), v.Y(q.tpr), 5, 0, C.surface, C.blue, 2.2); PG.text(ctx, p0(pol[i].w), v.X(q.fpr) + 10, v.Y(q.tpr) + (i ? 13 : 8), { C, size: 12, bold: true, halo: true }); }); mark(ctx, v, C, 'B', od.b, 9.5); mark(ctx, v, C, 'A', od.a, 5); U.tag(ctx, v, 'A and B', [od.b.fpr, od.b.tpr], C, 14, 6); } }),
          n: [`For ${N(p1(pol[0].w))} of A, chosen by lot, t = ${N(t3(pol[0].t))}. For the rest t = ${N(t3(pol[1].t))}.`, `TPR: ${lot('tpr')}`, `${g2(od)} ${acc(od)}`] },
        { t: 'Better scores', d: 'Collect better information on B, so its scores separate more.', alt: 'The curve of group B now lies close to that of group A', tex: 'd_B:\\ ' + f(G.B.d) + '\\to ' + f(S4.db), draw: roc(G4, { more: two(inf) }), n: [`B’s curve now lies on A’s. One threshold again, t = ${N(t3(inf.t))}.`, g2(inf), `${acc(inf)} The selection gap stays: ${N(pt(inf.gap.sel))} points, because the base rates differ.`] }] };
    }
  };
  // an audit in whole numbers, on the lab's made-up table
  const AUDIT = () => {
    const L = loans(), { a, b, r, P } = L, [nA, nB] = P.names, t = r.polA[0].t, se = Math.sqrt(r.b.tpr * (1 - r.b.tpr) / (b.tp + b.fn)), row = (x, y, k) => W(`${x} / ${y} = ${p1(r[k[0]][k[1]])}`);
    const ok = pc((a.tp + a.fp) / P.A.n, 100 * r.a.sel) && pc((b.tp + b.fp) / P.B.n, 100 * r.b.sel) && pc(b.tp / (b.tp + b.fn), 100 * r.b.tpr) && pc(a.tp / (a.tp + a.fn), 100 * r.a.tpr) && pc(b.fp / (b.fp + b.tn), 100 * r.b.fpr) && pc(a.fp / (a.fp + a.tn), 100 * r.a.fpr) && pc(b.tp / (b.tp + b.fp), 100 * r.b.ppv) && pc(a.tp / (a.tp + a.fp), 100 * r.a.ppv);
    return { ok, L, alt: `The four rates of ${nA} and ${nB}`, draw: gaps(r), intro: `<b>A small audit.</b> A made-up table of loans: branch ${nA} (A, ${P.A.n} rows) and branch ${nB} (B, ${P.B.n} rows). One threshold, ${N(t)}: the most accurate one on these rows.`,
      steps: [`Selected, of all rows: ${nA} ${row(a.tp + a.fp, P.A.n, ['a', 'sel'])}, ${nB} ${row(b.tp + b.fp, P.B.n, ['b', 'sel'])}.`, `TPR, of those who repaid: ${nA} ${row(a.tp, a.tp + a.fn, ['a', 'tpr'])}, ${nB} ${row(b.tp, b.tp + b.fn, ['b', 'tpr'])}.`, `FPR, of those who did not: ${nA} ${row(a.fp, a.fp + a.tn, ['a', 'fpr'])}, ${nB} ${row(b.fp, b.fp + b.tn, ['b', 'fpr'])}.`, `Precision, of the selected: ${nA} ${row(a.tp, a.tp + a.fp, ['a', 'ppv'])}, ${nB} ${row(b.tp, b.tp + b.fp, ['b', 'ppv'])}.`],
      so: `Report all of them, with the counts. ${nB}’s TPR rests on ${b.tp + b.fn} rows: its standard error, a typical chance error, is about ${N(pt(se))} points if the threshold is fixed. Here it was picked on the same rows, so check it on new ones.` };
  };

  /* ---------- the lessons ---------- */
  const RULES = [['one', 'One thresh\u00ADold', 'slate'], ['free', 'Best per group', 'blue'], ['dp', 'Demogr. parity', 'gold'], ['eo', 'Equal opport.', 'teal'], ['odds', 'Equal\u00ADized odds', 'green']];
  const T = {
    title: 'Fairness of decisions, from zero',
    lead: 'A score, a threshold and two groups. The numbers show what each idea of fairness asks for, and what it leaves open. All applicants and groups are made up.',
    // all of Part B leads to lesson 4: lessons 4 and 6 both ask the reader to change the criterion there, and the guide bar stays open only while the lesson is the same
    lab: s => { const on = (v, d) => (v == null || v === '' ? d : String(v)); if (on(s.p, 'A') === 'C') return 'conflict'; if (on(s.d, 'made') !== 'made') return 'choose'; if (on(s.p, 'A') === 'B') return 'criteria'; return on(s.lk, '1') === '0' ? 'thresholds' : on(s.mx, 'classic') === 'pipe' ? 'rates' : 'start'; },
    lessons: [
      { id: 'start', short: 'Start here', title: 'A score, a threshold, a decision', color: 'slate',
        def: 'A <b>decision from a score</b> approves everyone whose score reaches a line, the <b>threshold</b>. <b>Group fairness</b> asks whether the results of that rule are alike for different groups of people.',
        idea: 'A lender asks: would this applicant repay? The model’s score is only a guess, so any threshold here makes some mistakes. The question here is <b>who</b> gets them.',
        sym: '\\(s\\) is the score, \\(t\\) the threshold and \\(\\hat y=1\\) means “approve”. The curves show how common each score is: <b>orange</b> for those who would repay, <b>teal</b> and dashed for those who would not. Each curve is sized by how many people it holds: in B 30% under orange, 70% under teal. A difference of two percentages is counted in <b>percentage points</b>.',
        facts: [['The groups', 'A and B are invented and stand for no real people. In A half of the applicants would repay, in B 30%. The model also separates B’s applicants less well.'], ['Simplified', 'The lab knows the true outcome of everyone. In real life you rarely learn whether a denied applicant would have repaid.']],
        how: ['<b>Run:</b> <i>Sweep</i> moves the threshold (Part A), <i>Search</i> tries rules (Part B), <i>Draw</i> adds applicants (Part C). Step does one step at a time.', '<b>Picture:</b> group A is blue with circles, group B purple with squares. In Parts A and C hatched areas are mistakes. (The green area in Part B is not: see lesson 6.)', '<b>Inspector:</b> click a curve, a box, a bar or a point. It explains it with the current numbers.', '<b>Parts and tabs:</b> A sets thresholds, B compares criteria, C shows why they conflict. The tab Inside the math draws the computation, Guess first tests you.'],
        set: SET.start,
        watch: 'One threshold, two groups. Drag the black line and watch the hatched areas. Then click a curve at any score: the Inspector says how many people with that score would repay.',
        ask: ['The rule is the same for everyone. Why are the mistakes not?', () => { const g = groups({}); return `Because the scores are spread differently. In A the two curves lie ${f(g.A.d, 1)} standard deviations (the usual measure of spread) apart, in B only ${f(g.B.d, 1)}. So B’s curves overlap more, and at t = 0.5 a larger part of each curve is on the wrong side of the line.`; }] },

      { id: 'rates', short: 'Four rates', title: 'Four outcomes, four rates', color: 'orange',
        def: 'A <b>confusion matrix</b> counts the four possible outcomes of a yes-or-no decision. A <b>rate</b> divides some of these counts by the size of a crowd, and each rate has its own crowd.',
        idea: 'Two people can look at the same decisions and report different numbers, because one asks “of those who would repay” and the other “of those approved”. In each picture the crowd is colored, and the part that is counted is darker.',
        sym: '<b>True positives (TP)</b>: would repay, approved. <b>False negatives (FN)</b>: would repay, denied. <b>False positives (FP)</b>: would not repay, approved. <b>True negatives (TN)</b>: would not repay, denied.',
        facts: () => { const r = partA(SET.rates), b = r.b, v = k => f(1000 * b[k], 1); return [['Decimals?', 'The numbers are averages over many batches of 1,000 applicants, so they need not be whole. The boxes in the lab are rounded.'], ['Base rate π', `the share who would repay: ${N(p0(r.a.base))} in A, ${N(p0(b.base))} in B`], ['Accuracy', `all right decisions: ${W(`(${v('tp')} + ${v('tn')}) / 1,000 = ${p1(b.acc)}`)} in B, ${N(p1(r.a.acc))} in A`]]; },
        set: SET.rates,
        watch: 'The tab Inside the math. Click the boxes from left to right: scores, cut, TPR and FPR, base rate, selection and precision, gaps. The Inspector fills in each formula for both groups.',
        ask: ['Can the TPR be high and the precision low?', () => { const r = cuts({}, 0.5, SET.thresholds.tb); return `Yes. If B’s threshold is lowered to ${SET.thresholds.tb}, ${p1(r.b.tpr)} of those who would repay are approved. But so many others are approved too that only ${p1(r.b.ppv)} of the approved would repay.`; }] },

      { id: 'thresholds', short: 'Two thresholds', title: 'A threshold for each group', color: 'blue',
        def: '<b>Group thresholds</b> give each group its own line. Moving one line can make <b>one</b> error rate equal in both groups.',
        idea: 'Keep A’s threshold at 0.5 and move only B’s. A lower line lets in more people of both kinds. A higher line keeps out more people of both kinds.',
        sym: '<b>SD</b> is the standard deviation, the spread of a bell curve: 0.12 in A and 0.14 in B. The means are 0.65 (orange) and 0.35 (teal) in A, 0.58 and 0.40 in B. The last picture shows the <b>receiver operating characteristic (ROC)</b> curves: a low threshold is at the top right, a high one at the bottom left. The dashed diagonal is a coin toss.',
        facts: () => { const G = groups({}), t = rd(A.match('sel', G.A, 0.5, G.B), 4), r = cuts({}, 0.5, t); return [['You choose', 'which rate is equal'], ['In the lab', '<b>One per group</b> gives each group a line. <b>Equal TPR</b>, <b>Equal FPR</b> and <b>Equal selection</b> move B’s line for you.'], ['Equal selection', `B at ${N(t4(t))} (the lab shows ${N(t3(t))}): ${N(p1(r.b.sel))} approved in both groups, but the TPR gap is ${N(pt(r.gap.tpr))} points and the FPR gap ${N(pt(r.gap.fpr))}`], ['Keep in mind', 'Using a person’s group to pick a threshold may be unlawful in some settings. The lab does not answer that question.', 'b']]; },
        set: SET.thresholds,
        watch: 'B’s threshold is 0.405. In the chart of rates the TPR says “equal ✓”, the FPR does not. Now press Equal FPR and compare both gaps and the overall accuracy.',
        ask: ['Of the three settings, which has the highest accuracy?', () => { const k = STEPS.thresholds(), d = c => f(1000 * Math.abs(k.r2.b[c] - k.r0.b[c]), 0); return `Equal FPR, with ${p1(k.r2.acc)}. Compared with t = 0.5, the higher line stops, of 1,000 applicants of B, ${d('fp')} wrong approvals and adds ${d('fn')} wrong denials: fewer mistakes in total. It also denies the most applicants of B who would repay: ${p1(1 - k.r2.b.tpr)}. Accuracy does not show who carries the mistakes.`; }] },

      { id: 'criteria', short: 'Criteria', title: 'What should be equal?', color: 'teal',
        def: 'A <b>fairness criterion</b> says what must be the same in every group, usually a rate. Each criterion looks at its own crowd of people.',
        idea: 'Four criteria, one after the other, on the same two groups. Each time you see the <b>most accurate</b> rule that keeps the marked rate equal. Follow B’s 300 of 1,000 applicants who would repay.',
        sym: '\\(q\\) is the selection rate, the share of a group that is approved. In the pictures ● is group A and ■ group B, each line runs from 0 to 100%, and the green row is what the criterion asks for. Equal precision is also called <b>predictive parity</b>.',
        facts: () => { const G = groups({}), z = 0.6; return [['Calibration', `asks that you can read a score as a chance, in every group: of the applicants with score ${N(z)}, ${N(p0(z))} would repay. Here it is ${N(p1(A.posterior(G.A, z)))} in A and ${N(p1(A.posterior(G.B, z)))} in B. (Lab: Part A, click the curves at ${z}.)`], ['In the lab', 'Part B: pick a <b>criterion</b> or click a row of the table. The chart on the right shows the accuracy along the search, and the cost against the best threshold per group (each group’s own most accurate one, nothing equalized).'], ['Not in the lab', 'Equal precision has no entry in that menu. The two thresholds come from a search made for this page.']]; },
        set: SET.criteria,
        watch: 'Demographic parity: a 0 ✓ under Selection gap. Click the other rows of the table and compare the accuracy. Equal opportunity has its 0 ✓ under TPR gap, Equalized odds under TPR gap and FPR gap. The first two rows have none.',
        ask: ['Can one threshold for both groups satisfy a criterion?', () => { const r = solve('one', { sc: 'same' }), d = solve('dp', { sc: 'same' }); return `Yes, when the score curves are the same. The lab has such a pair (Source: same score curves, different base rates): there one threshold gives a TPR of ${p1(r.a.tpr)} and an FPR of ${p1(r.a.fpr)} in both groups. But the selection rates are ${p1(r.a.sel)} and ${p1(r.b.sel)}, and making them equal opens a TPR gap of ${pt(d.gap.tpr)} points.`; }] },

      { id: 'conflict', short: 'Why not all', title: 'Why they cannot all hold', color: 'rose',
        def: 'The <b>base rate</b> is the share of a group whose true outcome is positive. When base rates differ, equal error rates and equal precision exclude each other, apart from a few special cases.',
        idea: 'Take two new groups whose base rates are far apart, and give them exactly the same error rates. Then count the approved.',
        sym: '\\(\\pi\\) is the base rate. In the formulas of step 2, \\(TP\\) and \\(FP\\) are shares of the group; the numbers below them are out of 1,000 applicants. The formula in step 4 needs a base rate between 0 and 1 and an FPR above 0.',
        facts: () => { const q = partC({ tp: 0.95, fp: 0.05 }), z = partC({}), need = z.qa / (1 - z.qa) * (1 - z.b.ppv) / z.b.ppv * z.tp; return [['Exceptions', 'The conflict is gone if the base rates are the same. It is also gone if nobody is approved by mistake (FPR = 0, TPR above 0: precision 100%), or if only mistakes are approved (TPR = 0, FPR above 0: precision 0%). If both are 0, nobody is approved and there is no precision.'], ['A better model', `makes it smaller. With TPR 95% and FPR 5% the precision is ${N(p1(q.a.ppv))} in A and ${N(p1(q.b.ppv))} in B.`], ['The other way', `Keep both TPRs at ${p0(z.tp)}. To get B’s 16 right approvals per wrong one, A’s FPR would have to be ${W(`0.25 · ${z.tp} / 16 = ${f(100 * need, 2)}%`)} instead of ${p0(z.fp)}. Then the FPRs differ.`]]; },
        note: 'This conflict of precision and error rates: Chouldechova, Fair prediction with disparate impact, Big Data, 2017. A related result for calibrated scores: Kleinberg, Mullainathan and Raghavan, Inherent trade-offs in the fair determination of risk scores, 2016.',
        set: SET.conflict, run: 'Normal',
        watch: 'Applicants are drawn one after another. The diamonds are the rates counted so far, the bars the expected ones. Only 300 are drawn per group, so the diamonds can end beside the bars. Then press “Better model” and “No false approvals” under Try to close the gap.',
        ask: ['Could the shares of approved people at least be equal here?', () => { const z = partC({}); return `Not with these error rates: ${p1(z.a.sel)} of A and ${p1(z.b.sel)} of B are approved. With different base rates, equal TPR, equal FPR and equal selection rates hold together only when TPR = FPR, which means the decision tells nothing about who would repay: approve nobody, everybody, or by a coin toss.`; }] },

      { id: 'fix', short: 'Closing gaps', title: 'Three ways to close a gap', color: 'green',
        def: '<b>Mitigation</b> means changing a system so that a chosen gap between groups gets smaller. You can change the thresholds, mix them by lot, or improve the scores.',
        idea: 'In the pictures a thick line joins the two groups. A shorter line means more similar error rates. Back to the first two groups, the ones with base rates of 50% and 30%.',
        sym: '\\(w_1, w_2\\) are the chances of the two thresholds in the lottery; they add up to 1. \\(\\mathrm{TPR}_1, \\mathrm{TPR}_2\\) are A’s rates at these thresholds (the hollow points). A group can reach every point between its curve and the diagonal if it may use lotteries. The <b>green region</b> is what both groups can reach. \\(d\\) is the <b>separation</b>: the distance between the two means of a group in standard deviations, in B (0.58 − 0.40) / 0.14 = 1.29.',
        facts: () => { const o = solve('one'), r = solve('odds'); return [['The search', 'For step 3 the lab goes through the FPRs from 0 to 100%. At each one it takes the highest TPR that both groups can reach, and it keeps the most accurate point.'], ['Accuracy by group', `From step 1 to step 3 the accuracy goes from ${N(p1(o.a.acc))} to ${N(p1(r.a.acc))} in A, and from ${N(p1(o.b.acc))} to ${N(p1(r.b.acc))} in B.`], ['A lottery', `In A, scores from ${N(t3(r.polA[0].t))} are approved and scores below ${N(t3(r.polA[1].t))} denied. In between, ${N(p1(r.polA[1].w))} are approved, by lot: two people with the same score can get different decisions. B has one threshold, ${N(t4(r.polB[0].t))}. The rates are expected values; one real batch scatters around them.`], ['Not in the lab', 'The lab trains no model. In practice one can also collect more data, repair wrong labels, or give a group more weight in training.']]; },
        note: 'Equal opportunity, equalized odds and the lottery: Hardt, Price and Srebro, Equality of opportunity in supervised learning, Advances in Neural Information Processing Systems, 2016.',
        set: SET.fix, run: 'Normal',
        watch: 'Search goes through the FPRs for equalized odds and stops at the most accurate rule. The hollow blue points are A’s lottery. For step 4, choose “One threshold for all” and slide B’s Separation d to 2.5.',
        ask: ['Why is A made worse, and not B made better?', () => { const G = groups({}), h = solve('free'); return `A new threshold moves B along its curve, and a lottery moves it below the curve. Neither lifts the curve. Even its own most accurate threshold brings B only to ${p1(h.b.acc)} accuracy. Only better scores lift the curve, and then A loses little.`; }] },

      { id: 'choose', short: 'Choose', title: 'Which criterion for which decision?', color: 'gold',
        def: '<b>Choosing a criterion</b> means saying which people should be compared. The numbers show what each choice costs and leaves open. They do not make the choice: it is a judgment about values.',
        idea: 'What does each criterion need, and what does it leave open? The table compares the five rules of the lab on our two groups. Accuracy is in percent, gaps are in percentage points. Click a number to open the rule in the lab.',
        facts: [['Demographic parity', 'needs no recorded outcomes, so it can be checked when they are missing or doubtful. It says nothing about who in a group is approved.'], ['Equal opportunity', 'looks at the people a wrong denial hurts. It needs outcomes you can trust. The FPR may differ.'], ['Equalized odds', 'looks at both kinds of mistakes. It may need a lottery and can lower the accuracy of one group.'], ['Equal precision,<br>calibration', 'let whoever uses the decision or the score read it the same way in each group. The error rates may differ.']],
        table: {
          rows: [['acc', 'Accuracy'], ['sel', 'Selection gap'], ['tpr', 'TPR gap'], ['fpr', 'FPR gap'], ['ppv', 'Precision gap']], cols: RULES,
          score: (k, c) => { const r = solve(c); return k === 'acc' ? r.acc : r.gap[k]; }, show: (v, k) => (k === 'acc' ? p1(v) : v < 5e-4 ? '0 ✓' : pt(v)), hi: (v, k) => k !== 'acc' && v < 5e-4, metric: '',
          set: (k, c) => (c === 'odds' ? { p: 'B' } : { p: 'B', cr: c }), watch: (k, c) => `${A.CRIT[c].name}. The Inspector lists the rule and the rates of both groups; the marked row of the table shows the gaps.`,
          note: 'Each rule here is the most accurate of its kind. “Best per group” gives each group the threshold with the fewest mistakes and equalizes nothing, so no other rule in the table can have a higher accuracy. Other groups give other numbers.'
        },
        tree: { q: 'What should be the same in both groups?', ways: [
          ['The chance', 'Among which people?', [['Everyone', 'Demographic parity', 'gold'], ['Those who would repay', 'Equal opportunity', 'teal'], ['Each kind on its own', 'Equalized odds', 'green']]],
          ['The rule', 'Which part of it?', [['The cut itself', 'One threshold', 'slate'], ['What an approval means', 'Equal precision', 'purple'], ['What a score means', 'Calibration', 'blue']]]] },
        own: '<b>On your own data:</b> press “Your data…” in Part A or B. The table needs an outcome (0 or 1), a score and a group column, and stays in your browser. Choose the criterion before you look at the results, with the people who are affected, and write down why. Then check two things no rate can show: were the outcomes recorded fairly, and who is missing from the table? Labels can carry the bias of past decisions.',
        set: SET.choose,
        watch: 'The made-up loan table, one threshold for both branches. Compare the boxes with the audit in the lesson. Under Rows you can choose the third branch, West.',
        ask: ['Is there one fair answer?', () => 'No criterion is “the fair one”. Reasonable people can want different things to be equal, and lesson 5 shows that you usually cannot have all of them. What you can do is measure every gap, name the criterion you use, and say what it costs and to whom.'] }
    ],
    words: [['score', 'the number a model gives a person; higher means more likely positive'], ['threshold', 'the score from which a person is approved'], ['outcome', 'what really happens: here, would repay or would not'], ['positive, negative', 'the two outcomes; positive is the one the score looks for, here “would repay”'], ['base rate π', 'the share of a group whose outcome is positive'], ['selection rate', 'the share of a group that is approved'], ['true positive rate (TPR)', 'of the positives, the share approved'], ['false negative rate', 'of the positives, the share denied; 1 minus the TPR'], ['false positive rate (FPR)', 'of the negatives, the share approved'], ['precision', 'of the approved, the share that is positive'], ['accuracy', 'the share of right decisions; “Overall” weighs the groups by their share of all applicants'], ['gap', 'the difference between the groups, in percentage points'], ['equal ✓, 0 ✓', 'the gap is below 0.05 points'], ['confusion matrix', 'the counts of TP, FN, FP and TN'], ['ROC curve', 'TPR against FPR for all thresholds of a group'], ['area', 'the area under the ROC curve: the chance that a random positive scores higher than a random negative (ties count one half); 0.5 is guessing'], ['f₁, f₀', 'in the Inspector: the heights of the two score curves before they are multiplied by the shares π and 1 − π'], ['Φ', 'in the Inspector: the share of a bell curve to the left of a point'], ['separation d', 'the distance between the mean scores of positives and negatives in standard deviations'], ['demographic parity', 'equal selection rates'], ['equal opportunity', 'equal true positive rates'], ['equalized odds', 'equal true positive rates and equal false positive rates'], ['predictive parity', 'equal precision'], ['calibration within groups', 'in every group, a score of 0.7 means that 70% are positive, and so on for every score'], ['both groups can reach', 'the green region of the ROC plane: above the diagonal and under both curves (for a table: under both hulls)'], ['“dotted: … selected”', 'in Part B under demographic parity, the dotted lines join the points of a group with the same selection rate; the label gives that rate'], ['“if TPR = FPR”', 'the dashed line in Part C: a decision that tells nothing, so the precision equals the base rate (if anybody is approved)'], ['nobody approved: 0/0', 'the precision has no value, because there is no approved person to count'], ['lottery (by lot)', 'a random choice between two or more thresholds'], ['expected rate', 'the average over very many people or draws'], ['drawn so far ◆', 'the rate counted on the applicants drawn in Part C'], ['hull', 'for a table: the outer edge of the steps of its ROC curve, which lotteries can reach'], ['ties', 'rows with the same score; no threshold can separate them'], ['mitigation', 'a change that makes a gap smaller']]
  };
  T.lessons.forEach(l => { l.steps = STEPS[l.id]; if (l.table) l.work = AUDIT; });
  // the solutions behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = RULES.map(([c]) => () => solve(c)).concat(() => solve('one', { db: 2.5 }), () => solve('one', { sc: 'same' }), () => solve('dp', { sc: 'same' }), equalPpv, loans);
  T._check = { SET, STEPS, AUDIT, solve, partA, partC, cuts, equalPpv, groups, loans };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).fairness = T;
})();
