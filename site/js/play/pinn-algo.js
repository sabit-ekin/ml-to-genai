/* Playgrounds · Physics-informed networks: the lab's math.
   The network, its loss, its hand-written gradients and Adam all come from section 9.4 (window.C9P in
   js/widgets-ch09b.js, loaded first through the catalog's `scripts`), so the lab and the section train the very
   same model. This file only adds what the lab needs on top:
     setup(o)       the measurements, collocation points and networks for a run (forward or inverse, made-up or yours)
     terms(net, R)  the three parts of the loss of one network now (data, equation, start conditions)
     at(net, t, R)  u, u', u'' and the residual at one time, for the Inspector
     prepare(t, u)  your table → scaled time in [0, 1], scaled displacement, and a stiffness from the zero crossings
     dataRMSE, exactRMSE
   Pure (no DOM). In node: require this file (it requires ../widgets-ch09b.js). In the browser: window.PGA.pinn. */
(function (root, factory) {
  const C = typeof module !== 'undefined' && module.exports ? require('../widgets-ch09b.js') : root.C9P;
  const A = factory(C);
  if (typeof module !== 'undefined' && module.exports) module.exports = A;
  else { root.PGA = root.PGA || {}; root.PGA.pinn = A; }
})(typeof window !== 'undefined' ? window : globalThis, function (P) {
  'use strict';
  const A = { P };
  // physics weights λ the slider steps through (0 = physics off)
  A.LAMS = [0, 0.001, 0.01, 0.1, 1, 10];
  A.H = 32;            // tanh units, as in 9.4
  A.STEPS = P.STEPS;   // 30,000 Adam steps with the learning rate decaying from 1e-2 to 5e-4 (never change P.STEPS: 9.4 shares it)

  /* o: { problem 'fwd' | 'inv', lam, nd, reach, nc, noise, seed, ext }
     ext (your table, from prepare): { t, u, k } in scaled units; then there is no exact curve and no start conditions.
     Returns R = { problem, data {t, u}, colloc, k, c, ic, nets [A data only, B with physics] or [one learning c], lam } */
  /* Optional, for the scenarios: k (stiffness of the made-up spring), ca (the damping written into B's equation; the spring itself
     always has c = 3), cr (the collocation points reach from 0 to cr), ns (seed of the start weights). */
  A.setup = function (o) {
    const inv = o.problem === 'inv', ext = o.ext || null, k = ext ? ext.k : o.k || P.K, seed = o.seed == null ? 7 : o.seed, ns = o.ns || 1;
    const data = ext ? { t: Float64Array.from(ext.t), u: Float64Array.from(ext.u) } : P.data(o.nd, o.reach, o.noise, seed);
    if (!ext && k !== P.K) { const clean = P.data(o.nd, o.reach, 0, seed); data.u = data.u.map((u, i) => P.truth(data.t[i], P.C, k) + (u - clean.u[i])); }   // another spring, the same noise
    const colloc = P.linspace(0, o.cr || P.T, Math.max(2, o.nc | 0));
    const lam = inv ? Math.max(o.lam, A.LAMS[1]) : o.lam;   // the damping is learned only through the equation, so the inverse problem needs λ > 0
    const nets = inv ? [P.net(A.H, ns, true)] : [P.net(A.H, ns, false), P.net(A.H, ns, false)];
    return { problem: inv ? 'inv' : 'fwd', data, colloc, k, c: o.ca == null ? P.C : o.ca, ic: !ext, ext: !!ext, lam, nets };
  };
  // the loss options of network i (A, the data-only network of the forward problem, has λ = 0)
  A.opts = (R, i) => ({ data: R.data, colloc: R.colloc, k: R.k, c: R.c, ic: R.ic, lam: R.problem === 'fwd' && i === 0 ? 0 : R.lam });
  // n Adam steps of every network (stops at A.STEPS); returns the steps done
  A.train = function (R, n) {
    let done = 0;
    for (; done < n && R.nets[0].it < A.STEPS; done++) R.nets.forEach((net, i) => P.step(net, A.opts(R, i)));
    return done;
  };
  A.finished = R => R.nets[0].it >= A.STEPS;
  // the parts of the loss now: L = Ld + λ (Lr + Lic)
  A.terms = function (net, R, i) {
    const o = A.opts(R, i == null ? 1 : i), lg = P.lossGrad(net, Object.assign({}, o, { lam: o.lam > 0 ? o.lam : 1 }));
    return { Ld: lg.Ld, Lr: lg.Lr, Lic: o.ic ? lg.Lic : 0, lam: o.lam, L: lg.Ld + o.lam * (lg.Lr + (o.ic ? lg.Lic : 0)) };
  };
  // the network and its equation residual at one time
  A.at = function (net, t, R) {
    const [u, du, d2] = P.evalNet(net, t), c = net.cc == null ? R.c : net.cc;
    return { t, u, du, d2, c, k: R.k, r: (d2 + c * du + R.k * u) / R.k };
  };
  A.dataRMSE = function (net, data) {
    let s = 0;
    for (let i = 0; i < data.t.length; i++) { const e = P.evalNet(net, data.t[i])[0] - data.u[i]; s += e * e; }
    return Math.sqrt(s / Math.max(1, data.t.length));
  };
  // the exact motion of the spring of a run, and the root-mean-square distance of a network from it over [a, b] (the whole second by default)
  A.truth = (t, R) => P.truth(t, P.C, R ? R.k : P.K);
  A.exactRMSE = function (net, R, a, b) {
    if (a == null && (!R || R.k === P.K)) return P.error(net);
    const m = 201, t0 = a || 0, t1 = b == null ? P.T : b; let s = 0;
    for (let i = 0; i < m; i++) { const t = t0 + (t1 - t0) * i / (m - 1), e = P.evalNet(net, t)[0] - A.truth(t, R); s += e * e; }
    return Math.sqrt(s / m);
  };

  /* ---------- settings: one reading of the link parameters for the page, the scenarios, the tutorial and the tests ---------- */
  const num = (v, lo, hi, d) => { const x = +v; return v != null && v !== '' && isFinite(x) ? Math.max(lo, Math.min(hi, x)) : d; };
  A.settings = function (q) {
    const inv = q.pr === 'inv';
    return { pr: inv ? 'inv' : 'fwd', lamI: Math.round(num(q.lam, 0, A.LAMS.length - 1, 4)), nc: Math.round(num(q.nc, 2, 80, 60)), nd: Math.round(num(q.nd, 2, 30, inv ? 15 : 10)), reach: num(q.reach, 0.1, 1, inv ? 1 : 0.36), noise: num(q.noise, 0, 0.3, inv ? 0.05 : 0),
      cr: num(q.cr, 0.1, 1, 1), ca: num(q.ca, 0, 12, P.C), k: Math.round(num(q.k, 50, 1000, P.K)), sd: Math.round(num(q.sd, 1, 99, 1)) };
  };
  // settings → the options of A.setup. Start sd = 1 is the lab's own: start weights with seed 1 and noise with seed 7, as in 9.4
  A.runOpts = s => ({ problem: s.pr, lam: A.LAMS[s.lamI], nd: s.nd, reach: s.reach, nc: s.nc, noise: s.noise, cr: s.cr, ca: s.pr === 'inv' ? null : s.ca, k: s.k, ns: s.sd, seed: 6 + s.sd });

  /* ---------- scenarios: one idea each, with versions to compare ----------
     lo: what the panel at the lower right shows first. Every claim holds for five random starts (tools/play_tests/test_pinn.py). */
  A.SCENARIOS = [
    { key: 'law', name: 'Points or law', color: 'blue', notes: '9.4', lo: 'res', set: { pr: 'fwd', reach: 0.36 }, watch: 'Measurements stop after 0.36 s. How did the motion go on? The numbers are errors over the whole second.', variants: [
      { key: 'points', name: 'Points only', set: { lam: 0, nd: 10 }, see: 'With λ = 0, B is the same network as A. Both hit the ten points, then run away: nothing tells them about springs.' },
      { key: 'both', name: 'Points and law', set: { lam: 4, nd: 10 }, see: 'B also pays for breaking the equation, at 21 times over the whole second. It keeps swinging like the real mass.' },
      { key: 'two', name: 'Law, two points', set: { lam: 4, nd: 2 }, see: 'Two points are enough for B. The start and the law already fix the motion. A has only the two points.' }] },
    { key: 'weight', name: 'How much law', color: 'purple', notes: '9.4', lo: 'err', set: { pr: 'fwd', nd: 10, reach: 0.36 }, watch: 'The physics weight λ says how much the law counts against the points. Compare the errors of B.', variants: [
      { key: 'small', name: 'λ = 0.001', set: { lam: 1 }, see: 'The law hardly counts. B swings past the points, but clearly not like the real mass.' },
      { key: 'one', name: 'λ = 1', set: { lam: 4 }, see: 'Now the law pulls hard enough, and B follows the exact motion to the end.' },
      { key: 'ten', name: 'λ = 10', set: { lam: 5 }, see: 'Also good. Once λ is large enough, more weight brings little here, because this law is exactly right.' }] },
    { key: 'checks', name: 'How many checks', color: 'teal', notes: '9.4', lo: 'res', set: { pr: 'fwd', lam: 4, nd: 10, reach: 0.36 }, watch: 'B’s equation is checked only at the ▲. How many does a second with more than two swings need?', variants: [
      { key: 'two', name: '2 checks', set: { nc: 2 }, see: 'At both ▲ the residual is almost 0, so the loss is happy. Between them B is free, and it is far off.' },
      { key: 'six', name: '6 checks', set: { nc: 6 }, see: 'Much better, but B still slips between the ▲.' },
      { key: 'many', name: '21 checks', set: { nc: 21 }, see: 'Eight ▲ in every swing leave no room to cheat. A check costs no measurement, only computing time.' }] },
    { key: 'where', name: 'Where to check', color: 'green', notes: '9.4', lo: 'res', set: { pr: 'fwd', lam: 4, nd: 10, reach: 0.36 }, watch: 'The same 21 checks and the same points, but the last ▲ lies earlier or later.', variants: [
      { key: 'early', name: 'Up to 0.36 s', set: { cr: 0.36 }, see: 'The law is checked only where we measured. After that B is as free as A, and it leaves the exact motion.' },
      { key: 'mid', name: 'Up to 0.7 s', set: { cr: 0.7 }, see: 'B is right up to the last ▲ and leaves the exact motion after it.' },
      { key: 'all', name: 'Whole second', set: { cr: 1 }, see: 'Checks over the whole second keep B right to the end. Put the ▲ where you need the answer.' }] },
    { key: 'points', name: 'How many points', color: 'orange', notes: '9.4', lo: 'err', set: { pr: 'fwd', lam: 4, reach: 1, noise: 0 }, watch: 'Exact points, spread over the whole second. How many does each network need?', variants: [
      { key: 'five', name: '5 points', set: { nd: 5 }, see: 'Too few for A: it draws a smooth curve through them that misses the swings. B fills the gaps with the law.' },
      { key: 'eight', name: '8 points', set: { nd: 8 }, see: 'A finds the swings, but its error is still at least ten times that of B.' },
      { key: 'twelve', name: '12 points', set: { nd: 12 }, see: 'With enough exact points A is good too. The law helps most where measurements are few.' }] },
    { key: 'noise', name: 'Noisy points', color: 'gold', notes: '9.4', lo: 'err', set: { pr: 'fwd', lam: 4, nd: 20, reach: 1 }, watch: 'Twenty points over the whole second, with more and more measurement error σ.', variants: [
      { key: 'none', name: 'No noise', set: { noise: 0 }, see: 'Both networks are good. The law is not needed here.' },
      { key: 'some', name: 'σ = 0.1', set: { noise: 0.1 }, see: 'A bends toward every point. B may not, because no spring moves like that. Its error is smaller.' },
      { key: 'much', name: 'σ = 0.2', set: { noise: 0.2 }, see: 'A follows the noise. B fits the points worse, and is still closer to the truth.' }] },
    { key: 'wrong', name: 'Wrong law', color: 'rose', notes: '9.4', lo: 'err', set: { pr: 'fwd', lam: 4, nd: 20, reach: 1, noise: 0 }, watch: 'The spring has the damping 3. What if B is told another number? A does not know any law.', variants: [
      { key: 'right', name: 'Told c = 3', set: { ca: 3 }, see: 'The law fits the points, and both parts of the loss get small.' },
      { key: 'none', name: 'Told c = 0', set: { ca: 0 }, see: 'B is told that there is no damper. Points and law pull in two directions, and now A is better than B.' },
      { key: 'much', name: 'Told c = 9', set: { ca: 9 }, see: 'Far too much damping: B’s swings are too small, and it misses the points. A stays good.' }] },
    { key: 'stiff', name: 'Faster springs', color: 'slate', notes: '9.4', lo: 'err', set: { pr: 'fwd', lam: 4, nd: 10, reach: 0.36 }, watch: 'A stiffer spring swings faster. Same network, same training, same law.', variants: [
      { key: 'soft', name: 'k = 100', set: { k: 100 }, see: 'About one and a half swings in the second. B gets them almost exactly.' },
      { key: 'nine', name: 'k = 225', set: { k: 225 }, see: 'The spring of this lab, with more than two swings. Still good.' },
      { key: 'fast', name: 'k = 900', set: { k: 900 }, see: 'Almost five swings. B knows the law, but 30,000 steps are not enough: such networks learn slow curves first.' }] },
    { key: 'damp', name: 'Unknown damping', color: 'green', notes: '9.4', lo: 'c', set: { pr: 'inv', lam: 4, nd: 15, reach: 1 }, watch: 'Nobody tells the network the damping. It learns c from 15 points. The true value is 3.', variants: [
      { key: 'none', name: 'No noise', set: { noise: 0 }, see: 'c settles very close to the true 3. The points contain the damping, although nobody measured it.' },
      { key: 'some', name: 'σ = 0.05', set: { noise: 0.05 }, see: 'A little noise in the points becomes a small error in c.' },
      { key: 'much', name: 'σ = 0.2', set: { noise: 0.2 }, see: 'Four times the noise: c can now be far off. Press “New start” for other noise.' }] },
    { key: 'more', name: 'More measurements', color: 'blue', notes: '9.4', lo: 'c', set: { pr: 'inv', lam: 4, reach: 1, noise: 0.1 }, watch: 'Unknown damping again, always with the noise σ = 0.1. Do more points help?', variants: [
      { key: 'five', name: '5 points', set: { nd: 5 }, see: 'Five noisy points say little about c. Other noise gives a very different answer.' },
      { key: 'fifteen', name: '15 points', set: { nd: 15 }, see: 'Closer on average, but a single run can still be off.' },
      { key: 'thirty', name: '30 points', set: { nd: 30 }, see: 'The errors of 30 points cancel better. Press “New start” a few times: c now moves the least.' }] }
  ];
  // 21 collocation points unless a version says otherwise: enough for this spring, easy to see, and the numbers of the tutorial
  A.SCENARIOS.forEach(s => { s.set = Object.assign({ nc: 21 }, s.set); });
  A.scenario = key => A.SCENARIOS.find(s => s.key === key) || null;
  A.scenarioSet = (s, v) => Object.assign({}, s.set, s.variants[v].set);

  /* your table: rows of (time, displacement). Sorted by time; time shifted to start at 0 and divided by its span S, so
     it runs over [0, 1]; displacement divided by its largest size M. In scaled time τ = (t − t0)/S the equation
     u'' + c u' + k u = 0 becomes u_ττ + (c S) u_τ + (k S²) u = 0, so the lab learns c S and uses k S².
     The stiffness comes from the zero crossings: they are half a period π/ω apart, and k ≈ ω² (the damping shifts it by
     c²/4, small for a lightly damped spring). Returns { t, u, k, S, t0, M, omega, crossings, notes } or { error }. */
  A.prepare = function (tt, uu) {
    const rows = [];
    for (let i = 0; i < tt.length; i++) if (isFinite(tt[i]) && isFinite(uu[i])) rows.push([+tt[i], +uu[i]]);
    rows.sort((a, b) => a[0] - b[0]);
    const notes = [];
    if (rows.length < 6) return { error: 'The lab needs at least 6 rows with a number for time and for displacement.' };
    const t0 = rows[0][0], S = rows[rows.length - 1][0] - t0;
    if (!(S > 0)) return { error: 'Every row has the same time; the time column must run forward.' };
    const M = Math.max(...rows.map(r => Math.abs(r[1])));
    if (!(M > 0)) return { error: 'Every displacement is 0, so there is nothing to fit.' };
    const t = rows.map(r => (r[0] - t0) / S), u = rows.map(r => r[1] / M);
    const z = [];
    for (let i = 1; i < t.length; i++) if (u[i - 1] * u[i] < 0) z.push(t[i - 1] + (t[i] - t[i - 1]) * u[i - 1] / (u[i - 1] - u[i]));
    if (z.length < 3) return { error: `The displacement ${z.length ? `crosses 0 only ${z.length === 1 ? 'once' : 'twice'}` : 'never crosses 0'}. The lab reads the stiffness from the crossings, so it needs a motion that swings through 0 at least three times (equilibrium at 0).` };
    const omega = Math.PI * (z.length - 1) / (z[z.length - 1] - z[0]);
    let k = omega * omega;
    if (k > 1600) { notes.push('The motion swings more than about six times in the window; the small network cannot follow that many, so the stiffness was capped. Use a shorter stretch of time.'); k = 1600; }
    return { t, u, k, S, t0, M, omega, crossings: z.length, notes };
  };
  // the learned scaled damping c S back in the table's units, and the stiffness k S² back too
  A.unscaleC = (cs, S) => cs / S;
  A.unscaleK = (ks, S) => ks / (S * S);
  // a made-up table for "Your data": a spring with other numbers than the lab's (c = 5 per s, k = 400 per s², 0.8 s, 40 rows, noise 0.04)
  A.springCSV = function () {
    const c = 5, k = 400, d = c / 2, w = Math.sqrt(k - d * d), lines = ['time_s,displacement_cm'];
    let a = 11;
    const rnd = () => { a = (a * 16807) % 2147483647; return a / 2147483647; };
    for (let i = 0; i < 40; i++) {
      const t = 0.8 * i / 39, u = 2.5 * Math.exp(-d * t) * (Math.cos(w * t) + (d / w) * Math.sin(w * t)) + 0.04 * (rnd() + rnd() + rnd() - 1.5) * 2;
      lines.push(t.toFixed(4) + ',' + u.toFixed(4));
    }
    return lines.join('\n') + '\n';
  };
  return A;
});
