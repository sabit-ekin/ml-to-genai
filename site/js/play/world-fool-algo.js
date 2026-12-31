/* Playgrounds · World of neurons · Fool the network: which few pixels turn one digit into another for the network (pure, no DOM).
   In node: require this file. In the browser: window.PGA['world-fool'].

   The search is greedy, with the exact answer of the network as its judge. For a target digit t:
     1. slopes: g_i = ∂L_t/∂x_i of the loss for the answer t (world-algo.js: toPixels). A pixel with g_i < 0 should get more ink, one
        with g_i > 0 less. What the slope promises for a pixel is |g_i| · (how far this pixel may still move)
     2. the TRY pixels with the largest promise are tried one after the other, each moved as far as allowed, and the network is asked
     3. the pixel after which the target leads by the most (score of t minus the best other score) is kept; repeat until the network
        says t or the pixels are used up
     4. on success, every kept pixel that is not needed after all is put back, and the rest is applied in the order that helps most
   A pixel moves by at most `strength` and stays between 0 (empty) and 1 (full of ink). */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./world-algo.js') : root.PGA.world, node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {})['world-fool'] = A;
})(typeof window !== 'undefined' ? window : globalThis, function (W, M) {
  'use strict';
  const TRY = 14, clip = v => Math.max(0, Math.min(1, v));
  // how far the target leads: its score minus the best other one. Above 0 the network says t
  const lead = (F, t) => { const z = F.z[F.z.length - 1]; let b = -Infinity; for (let k = 0; k < z.length; k++) if (k !== t && z[k] > b) b = z[k]; return z[t] - b; };
  const slopes = (N, F, t) => W.toPixels(N, W.backward(N, F, t));
  const changed = (x0, x) => { const L = []; for (let i = 0; i < x.length; i++) if (Math.abs(x[i] - x0[i]) > 1e-9) L.push(i); return L; };
  const ink = (x0, x) => { let s = 0; for (let i = 0; i < x.length; i++) s += Math.abs(x[i] - x0[i]); return s; };

  // the next pixel for target t: { i, v: its new value, lead, F } or null when no pixel helps
  function next(N, x0, x, t, strength) {
    const F = W.forward(N, x), g = slopes(N, F, t), L = [];
    for (let i = 0; i < x.length; i++) { if (Math.abs(x[i] - x0[i]) > 1e-9) continue; const v = clip(x0[i] + (g[i] < 0 ? strength : -strength)), p = Math.abs(g[i] * (v - x[i])); if (p > 0) L.push({ i, v, p }); }
    L.sort((a, b) => b.p - a.p || a.i - b.i); let best = null; const now = lead(F, t);
    for (const c of L.slice(0, TRY)) { const y = Float64Array.from(x); y[c.i] = c.v; const G = W.forward(N, y), m = lead(G, t); if (!best || m > best.lead) best = { i: c.i, v: c.v, lead: m, F: G }; }
    return best && best.lead > now + 1e-9 ? best : null;
  }
  // the whole search from the picture x0: { ok, path: [{ i, v }] in order, x, F, asked: networks computed }
  function find(N, x0, t, o) {
    const s = o.strength, x = Float64Array.from(x0); let F = W.forward(N, x), asked = 1, set = [];
    while (F.guess !== t && set.length < o.max) { const c = next(N, x0, x, t, s); asked += TRY + 1; if (!c) break; x[c.i] = c.v; F = c.F; set.push({ i: c.i, v: c.v }); }
    const ok = F.guess === t;
    if (ok) for (const c of set.slice()) { if (set.length < 2) break; const y = Float64Array.from(x); y[c.i] = x0[c.i]; asked++; if (W.forward(N, y).guess === t) { x[c.i] = x0[c.i]; set = set.filter(q => q !== c); } }
    // the order: each time the pixel that brings the target forward the most
    const path = [], y = Float64Array.from(x0), rest = set.slice();
    while (rest.length) { let b = 0, m = -Infinity; rest.forEach((c, k) => { const old = y[c.i]; y[c.i] = c.v; const q = lead(W.forward(N, y), t); asked++; y[c.i] = old; if (q > m) { m = q; b = k; } }); const c = rest.splice(b, 1)[0]; y[c.i] = c.v; path.push(c); }
    return { ok, path, x, F: W.forward(N, x), asked };
  }
  // a random change of the same size: as many pixels, each moved by the same amount as one of the chosen ones, up or down where there is room
  function random(x0, x, seed) {
    const r = M.rng(700 + seed), d = changed(x0, x).map(i => Math.abs(x[i] - x0[i])).sort((a, b) => b - a), y = Float64Array.from(x0), used = new Set();
    for (const a of d) {
      const L = []; for (let i = 0; i < x0.length; i++) if (!used.has(i)) { if (x0[i] + a <= 1 + 1e-9) L.push([i, a]); if (x0[i] - a >= -1e-9) L.push([i, -a]); }
      if (!L.length) continue; const [i, q] = L[Math.min(L.length - 1, Math.floor(r() * L.length))]; y[i] = clip(x0[i] + q); used.add(i);
    }
    return y;
  }
  // n such random changes: how many leave the answer as it was, and how many hit the target
  function randoms(N, x0, x, t, n) { const g0 = W.forward(N, x0).guess; let same = 0, hit = 0; for (let k = 0; k < n; k++) { const g = W.forward(N, random(x0, x, k)).guess; same += g === g0; hit += g === t; } return { n, same, hit }; }

  // before and after: every hidden neuron with what it sent and sends now, the largest change (measured against the brightest of its
  // layer) first, and how much every layer has changed, as a share of its size: |a' − a| / |a|
  function compare(N, F0, F1) {
    const L = [], grow = [];
    for (let l = 0; l <= N.L; l++) {
      let d = 0, s = 0, m = 1e-9; const a = F0.a[l], b = F1.a[l]; for (let j = 0; j < a.length; j++) { d += (b[j] - a[j]) ** 2; s += a[j] ** 2; m = Math.max(m, Math.abs(a[j]), Math.abs(b[j])); }
      grow.push(s > 0 ? Math.sqrt(d / s) : 0);
      if (l && l < N.L) for (let j = 0; j < a.length; j++) L.push({ l, j, a: a[j], b: b[j], d: b[j] - a[j], r: Math.abs(b[j] - a[j]) / m });
    }
    L.sort((p, q) => q.r - p.r || p.l - q.l || p.j - q.j);
    const on = L.filter(p => Math.abs(p.a) < 1e-9 && Math.abs(p.b) >= 1e-9).length, off = L.filter(p => Math.abs(p.a) >= 1e-9 && Math.abs(p.b) < 1e-9).length;
    return { list: L, grow, on, off };
  }
  // what changed at the inputs of neuron (l, j): { i, w, a, b, c: w · (b − a) }, the largest first
  function reasons(N, F0, F1, l, j) { const n = N.sizes[l - 1], w = N.W[l], P = []; for (let i = 0; i < n; i++) { const a = F0.a[l - 1][i], b = F1.a[l - 1][i]; P.push({ i, w: w[j * n + i], a, b, c: w[j * n + i] * (b - a) }); } return P.sort((p, q) => Math.abs(q.c) - Math.abs(p.c) || p.i - q.i); }

  return { TRY, lead, slopes, changed, ink, next, find, random, randoms, compare, reasons };
});
