/* Playgrounds · Fairness and bias lab: the lab's math (pure, no DOM). In node: require this file (it loads ../widgets-ch01.js
   for its side effect and reads globalThis.Widgets.c1lib). In the browser: window.PGA.fairness.

   Everybody has a score s and a true outcome y (1 = positive, e.g. would repay). A group is one of
     norm(p)          normal scores given the outcome, both with the same standard deviation, as in section 1.4 (c1lib.GROUPS)
     table(y, s, …)   the rows of a table: a step ROC curve (one point per distinct score, "approve when s >= t") and its
                      upper convex hull
   A policy is a list [{ w, t }]: with probability w use threshold t (t = Infinity approves nobody). One entry = a plain cut.
   Rates are EXPECTED rates: over the group's score distribution (or its rows) and over the lottery.

     point(g, t), ratesOf(g, policy), full(g, tpr, fpr)   the rates of one group (NaN where the denominator is 0)
     result(A, B, polA, polB)                             both groups, overall accuracy and the four gaps
     match(kind, A, tA, B)                                the threshold that gives B the same rate as A
     at(crit, A, B, u), solve(crit, A, B)                 one candidate and the most accurate solution of a criterion:
         one   one threshold for both          u = position on the score axis
         free  the best threshold per group    u = position on the score axis
         dp    equal selection rates           u = the common selection rate
         eo    equal true positive rates       u = the common TPR
         odds  equal TPR and equal FPR         u = the common FPR (the TPR is the lower of the two hulls)
       On a concave ROC curve or hull the accuracy is a concave function of u for dp, eo and odds, so a zero of the slope
       (normal scores) or the best corner (tables) is the global best.
     interior(g, f, r)    a point under a group's hull as a mixture of thresholds with the narrowest band decided by lot
     ppv, npv, people     Part C: same error rates, different base rates
     differ(polA, polB, lo, hi)   Detective: the score ranges where the group changes the decision
     near(g, s, k)        Detective: the share of positives at score s (normal scores), or among the k closest rows of a table
     prepare, csv         your table and the made-up ones */
(function (root, factory) {
  const node = typeof module !== 'undefined' && module.exports;
  let L;
  if (node) { require('../widgets-ch01.js'); L = globalThis.Widgets.c1lib; } else L = root.Widgets && root.Widgets.c1lib;
  const M = node ? require('./pgmath.js') : root.PGM;
  const A = factory(L, M);
  if (node) module.exports = A; else { root.PGA = root.PGA || {}; root.PGA.fairness = A; }
})(typeof window !== 'undefined' ? window : globalThis, function (L, M) {
  'use strict';
  const A = { L }, TINY = 1e-12;

  /* ---------------- the normal tail, accurate far out (c1lib.Phi is good to 1.5e-7, too rough for ratios of tails) ---------------- */
  function erfc(x) {
    if (x < 0) return 2 - erfc(-x);
    if (x > 27) return 0;
    if (x < 2.5) { let term = x, sum = x; for (let n = 1; n < 80; n++) { term *= 2 * x * x / (2 * n + 1); sum += term; if (term < 1e-17 * sum) break; } return 1 - 2 / Math.sqrt(Math.PI) * Math.exp(-x * x) * sum; }
    let f = x; for (let k = 70; k > 0; k--) f = x + (k / 2) / f;
    return Math.exp(-x * x) / Math.sqrt(Math.PI) / f;
  }
  const tail = z => (z === Infinity ? 0 : z === -Infinity ? 1 : 0.5 * erfc(z / Math.SQRT2));   // P(Z > z)
  A.tail = tail; A.pdf = L.pdf;

  /* ---------------- groups ---------------- */
  // mid: halfway between the two means; sd; d: the distance between the means in standard deviations; base; share of all applicants
  A.norm = p => ({ kind: 'norm', mid: p.mid, sd: p.sd, d: p.d, base: p.base, share: p.share, neg: [p.mid - p.d * p.sd / 2, p.sd], pos: [p.mid + p.d * p.sd / 2, p.sd] });
  // section 1.4's two groups, copied (never changed) from c1lib
  const fromSec = g => ({ mid: (g.neg[0] + g.pos[0]) / 2, sd: g.pos[1], d: (g.pos[0] - g.neg[0]) / g.pos[1], base: g.base, share: g.share });
  A.SCEN = {
    sec: { name: 'Section 1.4’s loan case (made up)', A: fromSec(L.GROUPS.A), B: fromSec(L.GROUPS.B) },
    same: { name: 'Same score curves, different base rates (made up)', A: fromSec(L.GROUPS.A), B: Object.assign(fromSec(L.GROUPS.A), { base: 0.2 }) },
    equal: { name: 'Same base rate, less information on B (made up)', A: fromSec(L.GROUPS.A), B: Object.assign(fromSec(L.GROUPS.B), { base: 0.5 }) }
  };
  // rows of a table: thresholds from high to low, one per distinct score, after t = Infinity (nobody approved)
  A.table = function (y, s, share) {
    const ord = s.map((_, i) => i).sort((a, b) => s[b] - s[a]), n = y.length, P = y.reduce((a, v) => a + v, 0), N = n - P;
    const t = [Infinity], tp = [0], fp = [0]; let a = 0, b = 0;
    ord.forEach((i, k) => { if (y[i]) a++; else b++; if (k === n - 1 || s[ord[k + 1]] !== s[i]) { t.push(s[i]); tp.push(a); fp.push(b); } });
    const g = { kind: 'table', n, P, N, base: P / n, share: share == null ? 0.5 : share, t, tp, fp, tpr: tp.map(v => (P ? v / P : NaN)), fpr: fp.map(v => (N ? v / N : NaN)), y, s, lo: s[ord[n - 1]], hi: s[ord[0]] };
    g.ok = P > 0 && N > 0; g.hull = g.ok ? hullOf(g) : null;
    return g;
  };
  // upper convex hull of the ROC points, corners only: indices into t
  function hullOf(g) {
    const h = [], X = g.fp, Y = g.tp;      // whole numbers, so the turns are exact
    for (let i = 0; i < g.t.length; i++) {
      while (h.length > 1) { const p = h[h.length - 2], q = h[h.length - 1]; if ((X[q] - X[p]) * (Y[i] - Y[p]) - (Y[q] - Y[p]) * (X[i] - X[p]) >= 0) h.pop(); else break; }
      h.push(i);
    }
    return h;
  }
  A.usable = g => g.kind === 'norm' || g.ok;

  /* ---------------- rates ---------------- */
  // index of the last ROC point whose threshold is >= t: the rows with s >= t
  A.indexAt = function (g, t) { let lo = 0, hi = g.t.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (g.t[m] >= t) lo = m; else hi = m - 1; } return lo; };
  A.point = function (g, t) {
    if (g.kind === 'norm') return { tpr: tail((t - g.pos[0]) / g.pos[1]), fpr: tail((t - g.neg[0]) / g.neg[1]) };
    const k = A.indexAt(g, t); return { tpr: g.tpr[k], fpr: g.fpr[k] };
  };
  // tp, fn, fp, tn: shares of the group (they add to 1)
  A.full = function (g, tpr, fpr) {
    const p = g.base, tp = p > 0 ? p * tpr : 0, fp = p < 1 ? (1 - p) * fpr : 0, sel = tp + fp, tn = 1 - p - fp;
    return { tpr, fpr, sel, ppv: sel > 0 ? tp / sel : NaN, npv: sel < 1 ? tn / (1 - sel) : NaN, acc: tp + tn, tp, fn: p - tp, fp, tn, base: p };
  };
  A.rates = (g, t) => { const q = A.point(g, t); return A.full(g, q.tpr, q.fpr); };
  A.ratesOf = function (g, pol) { let a = 0, b = 0; pol.forEach(c => { const q = A.point(g, c.t); a += c.w * q.tpr; b += c.w * q.fpr; }); return A.full(g, a, b); };
  A.KEYS = ['sel', 'tpr', 'fpr', 'ppv'];
  A.result = function (GA, GB, polA, polB) {
    const a = A.ratesOf(GA, polA), b = A.ratesOf(GB, polB), gap = {};
    A.KEYS.forEach(k => (gap[k] = Math.abs(a[k] - b[k])));
    return { polA, polB, a, b, gap, acc: GA.share * a.acc + GB.share * b.acc };
  };
  A.cut = t => [{ w: 1, t }];
  // the probability that a policy approves somebody with score s
  A.chance = (pol, s) => pol.reduce((q, c) => q + (s >= c.t ? c.w : 0), 0);
  // Detective: the ranges [lo, hi) of scores where two policies treat the same score differently
  A.differ = function (pa, pb, lo, hi) {
    const cuts = [lo, hi].concat([...pa, ...pb].map(c => c.t).filter(t => t > lo && t < hi)).sort((a, b) => a - b), o = [];
    for (let i = 0; i + 1 < cuts.length; i++) {
      if (cuts[i + 1] - cuts[i] <= 1e-7 * (hi - lo)) continue;
      const m = (cuts[i] + cuts[i + 1]) / 2; if (Math.abs(A.chance(pa, m) - A.chance(pb, m)) < 1e-6) continue;
      const q = o[o.length - 1]; if (q && Math.abs(q.hi - cuts[i]) <= 2e-7 * (hi - lo)) q.hi = cuts[i + 1]; else o.push({ lo: cuts[i], hi: cuts[i + 1] });
    }
    return o;
  };
  // the share of positives near score s: exact for normal scores, counted on the k rows with the closest scores in a table
  A.near = function (g, s, k) {
    if (g.kind === 'norm') return A.posterior(g, s);
    const r = g.srt || (g.srt = g.s.map((v, i) => [v, g.y[i]]).sort((a, b) => a[0] - b[0])), n = r.length; k = Math.min(k, n);
    let i = 0, j = n; while (i < j) { const m = (i + j) >> 1; if (r[m][0] < s) i = m + 1; else j = m; }
    let a = i, b = i; while (b - a < k) { if (b >= n || (a > 0 && s - r[a - 1][0] <= r[b][0] - s)) a--; else b++; }
    let p = 0; for (let q = a; q < b; q++) p += r[q][1]; return p / k;
  };
  // the same policy as bands of scores from the top: everyone in [lo, hi) is approved with probability p (thresholds fall along pol)
  A.bands = function (pol) { const o = []; let p = pol.reduce((s, c) => s + c.w, 0), hi = Infinity; pol.forEach(c => { if (c.t < hi) o.push({ lo: c.t, hi, p }); p -= c.w; hi = c.t; }); return o; };
  // area under the ROC curve
  A.auc = function (g) { if (g.kind === 'norm') return tail(-g.d / Math.SQRT2); let a = 0; for (let i = 1; i < g.t.length; i++) a += (g.fpr[i] - g.fpr[i - 1]) * (g.tpr[i] + g.tpr[i - 1]) / 2; return a; };
  // the share of positives among the people with score s (normal scores)
  A.posterior = (g, s) => { const o = g.base / (1 - g.base) * lr(g, s); return isFinite(o) ? o / (1 + o) : 1; };
  const lr = (g, t) => (g.d === 0 ? 1 : Math.exp(g.d * (t - g.mid) / g.sd));       // likelihood ratio = slope of the ROC curve

  /* ---------------- inverses: a point of the ROC curve (normal) or the hull (table) with a given rate ---------------- */
  const span = g => [g.mid - g.sd * (g.d / 2 + 12), g.mid + g.sd * (g.d / 2 + 12)];
  function invert(g, f, v) {          // f falls with t
    if (v <= 0) return Infinity; if (v >= 1) return -Infinity;
    let [lo, hi] = span(g); for (let i = 0; i < 70; i++) { const m = (lo + hi) / 2; if (f(m) > v) lo = m; else hi = m; }
    return (lo + hi) / 2;
  }
  const RATE = { tpr: (g, t) => A.point(g, t).tpr, fpr: (g, t) => A.point(g, t).fpr, sel: (g, t) => A.rates(g, t).sel };
  // for a table: walk along the hull until the rate reaches v; between two corners, mix them
  function onHull(g, key, v) {
    const val = i => (key === 'sel' ? (g.tp[i] + g.fp[i]) / g.n : g[key][i]), h = g.hull;
    let k = 0;
    if (key === 'fpr') { while (k < h.length - 1 && val(h[k + 1]) <= v + TINY) k++; if (k === h.length - 1 || Math.abs(val(h[k]) - v) <= TINY) return A.cut(g.t[h[k]]); k++; }   // straight up at the same FPR is free
    else { while (k < h.length - 1 && val(h[k]) < v - TINY) k++; if (k === 0 || Math.abs(val(h[k]) - v) <= TINY) return A.cut(g.t[h[k]]); }
    const a = val(h[k - 1]), b = val(h[k]), w = (v - a) / (b - a);
    return [{ w: 1 - w, t: g.t[h[k - 1]] }, { w, t: g.t[h[k]] }];
  }
  A.having = (g, key, v) => (g.kind === 'norm' ? A.cut(invert(g, t => RATE[key](g, t), v)) : onHull(g, key, v));
  // the plain threshold for B whose rate is closest to A's (exactly equal for normal scores)
  A.match = function (key, GA, tA, GB) {
    const v = A.rates(GA, tA)[key];
    if (!isFinite(v)) return NaN;
    if (GB.kind === 'norm') return invert(GB, t => RATE[key](GB, t), v);
    let best = 0, bd = Infinity;
    for (let i = 0; i < GB.t.length; i++) { const r = A.rates(GB, GB.t[i]), d = Math.abs(r[key] - v); if (d < bd - TINY) { bd = d; best = i; } }
    return GB.t[best];
  };

  /* ---------------- a point under the curve: a mixture of thresholds ----------------
     Many mixtures reach the same (FPR, TPR). This one keeps the band of scores decided by lot as small as possible (counted
     in people): for normal scores the best chord of the curve through the point, for tables a corner of the hull and a point
     on an edge across from it. */
  A.interior = function (g, f, r) {
    if (f <= TINY && r <= TINY) return A.cut(Infinity);
    if (f >= 1 - TINY && r >= 1 - TINY) return A.cut(-Infinity);
    const edge = A.having(g, 'fpr', f), top = A.ratesOf(g, edge).tpr;
    if (r >= top - 1e-10) return edge;
    if (g.kind === 'norm') {
      const tF = edge[0].t, tR = invert(g, t => RATE.tpr(g, t), r), low = span(g)[0];
      const chord = t2 => {          // from the strict threshold t2 through the point to the lenient threshold t1
        const U = A.point(g, t2), cr = (x, y) => (f - U.fpr) * (y - r) - (r - U.tpr) * (x - f);
        if (cr(1, 1) >= 0) return null;
        let lo = low, hi = tF; for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2, V = A.point(g, m); if (cr(V.fpr, V.tpr) > 0) hi = m; else lo = m; }
        const t1 = (lo + hi) / 2, V = A.point(g, t1), w = (r - U.tpr) / (V.tpr - U.tpr);
        return { t1, t2, w, band: A.rates(g, t1).sel - A.rates(g, t2).sel };
      };
      const val = t2 => { const c = chord(t2); return c ? c.band : Infinity; }, K = 60, W = 5 * g.sd;
      let b = 1, bv = Infinity; for (let i = 1; i <= K; i++) { const v = val(tR + W * i / K); if (v < bv) { bv = v; b = i; } }
      let lo = tR + W * (b - 1) / K, hi = tR + W * (b + 1) / K; const q = (Math.sqrt(5) - 1) / 2;
      for (let i = 0; i < 40; i++) { const x1 = hi - q * (hi - lo), x2 = lo + q * (hi - lo); if (val(x1) < val(x2)) hi = x2; else lo = x1; }
      const c = chord((lo + hi) / 2) || chord(tR + W * b / K);
      return c ? [{ w: 1 - c.w, t: c.t2 }, { w: c.w, t: c.t1 }] : [{ w: 1 - r, t: Infinity }, { w: r, t: -Infinity }];
    }
    const h = g.hull, pt = k => [g.fpr[h[k]], g.tpr[h[k]]], sel = k => (g.tp[h[k]] + g.fp[h[k]]) / g.n;
    let best = null;
    for (let i = 0; i < h.length; i++) {
      const [x0, y0] = pt(i), dx = f - x0, dy = r - y0; if (Math.abs(dx) + Math.abs(dy) < TINY) continue;
      for (let j = 0; j < h.length - 1; j++) {
        if (j === i || j + 1 === i) continue;
        const [x1, y1] = pt(j), [x2, y2] = pt(j + 1), ex = x2 - x1, ey = y2 - y1, det = dx * ey - dy * ex; if (Math.abs(det) < 1e-15) continue;
        const la = ((x1 - x0) * ey - (y1 - y0) * ex) / det, mu = ((x1 - x0) * dy - (y1 - y0) * dx) / det;
        if (la < 1 - 1e-9 || mu < -1e-9 || mu > 1 + 1e-9) continue;
        const m = Math.min(1, Math.max(0, mu)), used = [[i, 1 - 1 / la], [j, (1 - m) / la], [j + 1, m / la]].filter(u => u[1] > 1e-10).sort((a, b) => a[0] - b[0]);
        const band = sel(used[used.length - 1][0]) - sel(used[0][0]);
        if (!best || band < best.band - TINY) best = { band, used };
      }
    }
    if (!best) return [{ w: 1 - r, t: Infinity }, { w: r, t: g.t[g.t.length - 1] }];
    const tot = best.used.reduce((s, u) => s + u[1], 0);
    return best.used.map(([k, w]) => ({ w: w / tot, t: g.t[h[k]] }));
  };

  /* ---------------- criteria ---------------- */
  A.CRIT = {
    one: { name: 'One threshold for all', same: 'the threshold', keys: [] },
    free: { name: 'Best threshold per group', same: 'nothing', keys: [] },
    dp: { name: 'Demographic parity', same: 'the selection rate', keys: ['sel'] },
    eo: { name: 'Equal opportunity', same: 'the TPR', keys: ['tpr'] },
    odds: { name: 'Equalized odds', same: 'the TPR and the FPR', keys: ['tpr', 'fpr'] }
  };
  // the score axis of a pair of groups
  A.axis = function (GA, GB) { if (GA.kind === 'norm') return { lo: 0, hi: 1 }; const lo = Math.min(GA.lo, GB.lo), hi = Math.max(GA.hi, GB.hi), p = 0.03 * (hi - lo || 1); return { lo: lo - p, hi: hi + p }; };
  A.at = function (crit, GA, GB, u) {
    if (crit === 'one' || crit === 'free') { const x = A.axis(GA, GB), t = x.lo + u * (x.hi - x.lo); return Object.assign(A.result(GA, GB, A.cut(t), A.cut(t)), { u, t }); }
    let pa, pb;
    if (crit === 'odds') {
      pa = A.having(GA, 'fpr', u); pb = A.having(GB, 'fpr', u);
      const ra = A.ratesOf(GA, pa).tpr, rb = A.ratesOf(GB, pb).tpr;
      if (ra > rb + 1e-10) pa = A.interior(GA, u, rb); else if (rb > ra + 1e-10) pb = A.interior(GB, u, ra);
    } else { const key = crit === 'dp' ? 'sel' : 'tpr'; pa = A.having(GA, key, u); pb = A.having(GB, key, u); }
    return Object.assign(A.result(GA, GB, pa, pb), { u });
  };
  // the accuracy only (fast: no mixture is worked out), for the search curve
  A.accAt = function (crit, GA, GB, u) {
    if (crit === 'odds') { const r = Math.min(A.ratesOf(GA, A.having(GA, 'fpr', u)).tpr, A.ratesOf(GB, A.having(GB, 'fpr', u)).tpr); return GA.share * A.full(GA, r, u).acc + GB.share * A.full(GB, r, u).acc; }
    return A.at(crit, GA, GB, u).acc;
  };
  const rootDown = f => {            // zero of a falling function on (0, 1); the ends when it does not change sign
    if (f(1e-10) <= 0) return 0; if (f(1 - 1e-10) >= 0) return 1;
    let lo = 0, hi = 1; for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (f(m) > 0) lo = m; else hi = m; } return (lo + hi) / 2;
  };
  function bestCut(gs, x) {          // the single threshold with the highest accuracy over the groups gs (weights: their shares)
    const W = t => gs.reduce((s, g) => s + g.share * A.rates(g, t).acc, 0);
    if (gs[0].kind === 'table') { let bt = Infinity, bv = W(Infinity); [...new Set([].concat(...gs.map(g => g.t)))].sort((a, b) => b - a).forEach(t => { const v = W(t); if (v > bv + TINY) { bv = v; bt = t; } }); return bt; }
    const lo = Math.min(...gs.map(g => span(g)[0])), hi = Math.max(...gs.map(g => span(g)[1])), K = 1200, h = (hi - lo) / K; let b = 0, bv = -1;
    for (let i = 0; i <= K; i++) { const v = W(lo + i * h); if (v > bv) { bv = v; b = i; } }
    let a = lo + (b - 1) * h, c = lo + (b + 1) * h; const q = (Math.sqrt(5) - 1) / 2;
    for (let i = 0; i < 60; i++) { const x1 = c - q * (c - a), x2 = a + q * (c - a); if (W(x1) > W(x2)) c = x2; else a = x1; }
    const t = (a + c) / 2, v = W(t), none = W(Infinity), all = W(-Infinity);
    return none >= v ? Infinity : all >= v ? -Infinity : t;
  }
  const uOf = (GA, GB, t) => { const x = A.axis(GA, GB); return t === Infinity ? 1 : t === -Infinity ? 0 : Math.max(0, Math.min(1, (t - x.lo) / (x.hi - x.lo))); };
  A.solve = function (crit, GA, GB) {
    const gs = [GA, GB], done = (u, r) => Object.assign(r, { u, crit });
    if (crit === 'one') { const t = bestCut(gs); return done(uOf(GA, GB, t), Object.assign(A.result(GA, GB, A.cut(t), A.cut(t)), { t })); }
    if (crit === 'free') {
      const tb = g => (g.kind === 'table' ? bestCut([g]) : g.d > 0 ? g.mid + g.sd * Math.log((1 - g.base) / g.base) / g.d : g.base > 0.5 ? -Infinity : Infinity);
      const ta = tb(GA), tc = tb(GB); return done(uOf(GA, GB, ta), Object.assign(A.result(GA, GB, A.cut(ta), A.cut(tc)), { uB: uOf(GA, GB, tc) }));
    }
    if (GA.kind === 'norm') {
      let u;
      if (crit === 'dp') u = rootDown(s => gs.reduce((v, g) => v + g.share * (2 * A.posterior(g, invert(g, t => RATE.sel(g, t), s)) - 1), 0));
      else if (crit === 'eo') u = rootDown(r => gs.reduce((v, g) => v + g.share * (g.base - (1 - g.base) / lr(g, invert(g, t => RATE.tpr(g, t), r))), 0));
      else {                          // both curves are Φ(d + Φ⁻¹(f)): the one with the smaller d lies below everywhere
        const g = GA.d <= GB.d ? GA : GB, need = gs.reduce((v, h) => v + h.share * (1 - h.base), 0) / gs.reduce((v, h) => v + h.share * h.base, 0);
        u = g.d > 0 ? A.point(g, g.mid + g.sd * Math.log(need) / g.d).fpr : need >= 1 ? 0 : 1;
      }
      return done(u, A.at(crit, GA, GB, u));
    }
    const cand = new Set(); const key = { dp: 'sel', eo: 'tpr', odds: 'fpr' }[crit];
    gs.forEach(g => g.hull.forEach(i => cand.add(key === 'sel' ? (g.tp[i] + g.fp[i]) / g.n : g[key][i])));
    if (crit === 'odds') A.crossings(GA, GB).forEach(f => cand.add(f));
    let bu = 0, bv = -1; [...cand].sort((a, b) => a - b).forEach(u => { const v = A.accAt(crit, GA, GB, u); if (v > bv + TINY) { bv = v; bu = u; } });
    return done(bu, A.at(crit, GA, GB, bu));
  };
  // where the two hulls cross (FPR values)
  A.crossings = function (GA, GB) {
    const top = (g, f) => A.ratesOf(g, A.having(g, 'fpr', f)).tpr, fs = [...new Set([].concat(...[GA, GB].map(g => g.hull.map(i => g.fpr[i]))))].sort((a, b) => a - b), out = [];
    for (let i = 1; i < fs.length; i++) { const f0 = fs[i - 1], f1 = fs[i], a = top(GA, f0) - top(GB, f0), b = top(GA, f1) - top(GB, f1); if (a * b < 0) out.push(f0 + (f1 - f0) * a / (a - b)); }
    return out;
  };
  // the upper edge of what both groups can reach, as points (f, r); and one group's own hull
  A.hullPts = g => (g.kind === 'norm' ? Array.from({ length: 161 }, (_, i) => { const p = A.point(g, g.mid + g.sd * (g.d / 2 + 5) * (1 - i / 80)); return [p.fpr, p.tpr]; }) : g.hull.map(i => [g.fpr[i], g.tpr[i]]));

  /* ---------------- Part C: the same error rates, different base rates ---------------- */
  A.ppv = (p, tpr, fpr) => { const a = p * tpr, b = (1 - p) * fpr; return a + b > 0 ? a / (a + b) : NaN; };
  A.npv = (p, tpr, fpr) => { const a = (1 - p) * (1 - fpr), b = p * (1 - tpr); return a + b > 0 ? a / (a + b) : NaN; };
  // n made-up people: outcome y with probability p, approved with probability TPR or FPR; u, v place the dot in its box
  A.people = function (seed, n, p, tpr, fpr) { const r = M.rng(seed), out = []; for (let i = 0; i < n; i++) { const y = r() < p ? 1 : 0, a = r() < (y ? tpr : fpr) ? 1 : 0; out.push({ y, a, u: r(), v: r() }); } return out; };
  A.count = function (ps, n) { let tp = 0, fn = 0, fp = 0, tn = 0; for (let i = 0; i < n; i++) { const q = ps[i]; if (q.y) { if (q.a) tp++; else fn++; } else if (q.a) fp++; else tn++; } const d = (a, b) => (b ? a / b : NaN); return { n, tp, fn, fp, tn, tpr: d(tp, tp + fn), fpr: d(fp, fp + tn), sel: d(tp + fp, n), ppv: d(tp, tp + fp) }; };

  /* ---------------- your table ----------------
     labels, scores: numbers; group: { levels, g } as PGA.data.build gives it. Returns { levels: [{ name, y, s, n, P }] from the
     largest group to the smallest, notes } or { error }. */
  A.prepare = function (labels, scores, group) {
    const notes = [], lv = v => [...new Set(v)].sort((a, b) => a - b);
    if (!group) return { error: 'Choose a column that holds the group of each row.' };
    let a = lv(labels);
    if (a.length < 2) return { error: `The outcome column holds only the value ${a[0]}: the lab needs both outcomes.` };
    if (a.length > 2) return { error: `The outcome column holds ${a.length} different values (${a.slice(0, 4).join(', ')}${a.length > 4 ? ', …' : ''}). It must be 0 or 1: 1 = the positive outcome.`, swap: lv(scores).length === 2 };
    if (!(a[0] === 0 && a[1] === 1)) notes.push(`The outcome takes the values ${a[0]} and ${a[1]}; ${a[1]} counts as the positive outcome.`);
    const levels = group.levels.map(name => ({ name: String(name), y: [], s: [] }));
    labels.forEach((v, i) => { const l = levels[group.g[i]]; l.y.push(v === a[1] ? 1 : 0); l.s.push(scores[i]); });
    levels.forEach(l => { l.n = l.y.length; l.P = l.y.reduce((p, q) => p + q, 0); });
    levels.sort((p, q) => q.n - p.n);
    if (levels[1].n < 5) return { error: `Two groups with at least 5 rows each are needed; the second largest group here (${levels[1].name}) has ${levels[1].n}.` };
    return { levels, notes };
  };
  A.pair = function (prep, i, j) {
    const a = prep.levels[i], b = prep.levels[j], n = a.n + b.n, notes = [];
    [a, b].forEach(l => {
      if (!l.P || l.P === l.n) notes.push(`Group “${l.name}” has no ${l.P ? 'negative' : 'positive'} outcomes, so its ${l.P ? 'FPR' : 'TPR'} is undefined (–).`);
      else if (Math.min(l.P, l.n - l.P) < 20) notes.push(`Group “${l.name}” has only ${Math.min(l.P, l.n - l.P)} ${l.P < l.n - l.P ? 'positive' : 'negative'} outcomes: its rates are rough.`);
    });
    const GA = A.table(a.y, a.s, a.n / n), GB = A.table(b.y, b.s, b.n / n);
    if (GA.ok && GB.ok && A.auc(GA) < 0.5 && A.auc(GB) < 0.5) notes.push('In both groups the positives have the lower scores. The lab approves high scores: check the score’s direction.');
    return { A: GA, B: GB, names: [a.name, b.name], notes };
  };
  A.csv = function (which) {
    const r = M.rng(which === 'service' ? 77 : 41), rows = [];
    const add = (n, name, p, m0, m1, sd, whole) => { for (let i = 0; i < n; i++) { const y = r() < p ? 1 : 0, s = (y ? m1 : m0) + sd * r.normal(); rows.push([name, whole ? Math.max(0, Math.min(20, Math.round(s))) : Math.max(0.01, Math.min(0.99, s)).toFixed(3), y]); } };
    if (which === 'service') { add(320, 'plant 1', 0.3, 7, 12.5, 2.8, true); add(240, 'plant 2', 0.5, 8.5, 11.5, 3.1, true); r.shuffle(rows); return 'plant,urgency_score,needed_repair\n' + rows.map(q => q.join(',')).join('\n') + '\n'; }
    add(420, 'North', 0.55, 0.36, 0.66, 0.13); add(300, 'South', 0.35, 0.42, 0.58, 0.14); add(130, 'West', 0.45, 0.4, 0.62, 0.13); r.shuffle(rows);
    return 'branch,model_score,repaid\n' + rows.map(q => q.join(',')).join('\n') + '\n';
  };
  return A;
});
