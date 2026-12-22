/* Playgrounds · VAE and GAN lab: the lab's math (pure, no DOM). In node: require this file (it loads pgmath.js,
   generative-algo.js and vaegan-digits.js itself). In the browser: window.PGA.vaegan.

   Part A, a variational autoencoder (VAE) with a 2-number code, trained on 1,000 handwritten digits (8 x 8 pixels in [0, 1]):
     vae(o)                 encoder 64-48-24-(mu, log sigma^2), decoder 2-24-48-64, SiLU hidden layers, sigmoid output.
                            lossAt(x, eps, grads)   z = mu + exp(log sigma^2 / 2) eps; loss = rec + beta KL
                            step() one minibatch, epoch() all 1,000 images once, evaluate(X, bank)
     Reconstruction = Bernoulli cross-entropy SUMMED over the 64 pixels, in nats per image; KL in nats per image, in closed form.
     Only beta = 1 is the standard negative evidence lower bound. Averaging over the pixels instead of summing would divide
     the reconstruction by 64, which trains the same model as beta = 64.
   Part B, a generative adversarial network (GAN) on a ring of eight clusters, on top of the generative lab's gan():
     ganRun(o)              the run plus a snapshot of both networks every EVERY generator steps, so any step can be shown again
     lossesAt(a)            both generator losses and their slopes dL/da for a discriminator logit a
     cover(samples)         which clusters are covered (rule: COVER_SD, COVER_SHARE)
   Showdown: ringVae(o)     a VAE on the ring of Part B, with the same noise vectors, the same steps and the same snapshots
     dStar(p, q), pData(x), kde(samples, h, x)  the best discriminator p_data / (p_data + p_g) */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = node ? factory(require('./pgmath.js'), require('./generative-algo.js'), require('./vaegan-digits.js'))
    : factory(root.PGM, root.PGA && root.PGA.generative, root.PG_DIGITS);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).vaegan = A;
})(typeof window !== 'undefined' ? window : globalThis, function (M, G, D) {
  'use strict';
  const { rng, sigmoid } = M, softplus = G.softplus;

  /* ================= digits ================= */
  const Xtr = Array.from({ length: D.train.n }, (_, i) => D.image(D.train, i)), ytr = [...D.train.y].map(Number);
  const Xte = Array.from({ length: D.test.n }, (_, i) => D.image(D.test, i)), yte = [...D.test.y].map(Number);
  const NP = 64;

  /* ================= Part A: the variational autoencoder ================= */
  // KL( N(mu, diag exp(lv)) || N(0, I) ) = 1/2 sum (mu^2 + exp(lv) - 1 - lv), per code number and in total
  const klDims = (mu, lv) => mu.map((m, j) => 0.5 * (m * m + Math.exp(lv[j]) - 1 - lv[j]));
  const kl = (mu, lv) => klDims(mu, lv).reduce((s, v) => s + v, 0);
  // Bernoulli cross-entropy summed over the pixels, from the logits a: sum softplus(a) - x a = -sum x log p + (1 - x) log(1 - p)
  function recon(x, a) { let s = 0; for (let j = 0; j < x.length; j++) s += softplus(a[j]) - x[j] * a[j]; return s; }
  const LV_MIN = -14, LV_MAX = 10;             // log sigma^2 is kept in this range, so beta = 0 stays finite

  // a dense network with SiLU hidden layers (linear output), with typed buffers: fast enough to train while the page loads
  function dense(sizes, seed) {
    const r = rng(seed), L = sizes.length - 1, W = [], b = [], gW = [], gb = [], z = [], s = [], a = [], d = [];
    for (let l = 0; l < L; l++) {
      const ni = sizes[l], no = sizes[l + 1], sc = Math.sqrt(2 / ni) * (l === L - 1 ? 0.5 : 1);
      W.push(Float64Array.from({ length: ni * no }, () => sc * r.normal())); b.push(new Float64Array(no));
      gW.push(new Float64Array(ni * no)); gb.push(new Float64Array(no));
      z.push(new Float64Array(no)); s.push(new Float64Array(no)); a.push(new Float64Array(no)); d.push(new Float64Array(no));
    }
    const x0 = new Float64Array(sizes[0]), dx = new Float64Array(sizes[0]);
    return {
      sizes, W, b, gW, gb,
      forward(x) {
        x0.set(x);
        let inp = x0;
        for (let l = 0; l < L; l++) {
          const ni = sizes[l], no = sizes[l + 1], w = W[l], zl = z[l], sl = s[l], al = a[l], bl = b[l], last = l === L - 1, n4 = ni - (ni % 4);
          for (let o = 0, k = 0; o < no; o++) {
            let s0 = 0, s1 = 0, s2 = 0, s3 = 0, i = 0;
            for (; i < n4; i += 4, k += 4) { s0 += w[k] * inp[i]; s1 += w[k + 1] * inp[i + 1]; s2 += w[k + 2] * inp[i + 2]; s3 += w[k + 3] * inp[i + 3]; }
            for (; i < ni; i++, k++) s0 += w[k] * inp[i];
            const v = bl[o] + s0 + s1 + s2 + s3; zl[o] = v;
            if (last) al[o] = v; else { sl[o] = 1 / (1 + Math.exp(-v)); al[o] = v * sl[o]; }
          }
          inp = al;
        }
        return a[L - 1];                       // a live buffer: copy it to keep it
      },
      // adds dLoss/dparams for the last forward() and returns dLoss/dinput (a live buffer), or null when noInput
      backward(dout, noInput) {
        d[L - 1].set(dout);
        for (let l = L - 1; l >= 0; l--) {
          const ni = sizes[l], no = sizes[l + 1], w = W[l], g = gW[l], inp = l ? a[l - 1] : x0, dl = d[l], dn = l ? d[l - 1] : dx, skip = !l && noInput;
          if (l < L - 1) { const zl = z[l], sl = s[l]; for (let o = 0; o < no; o++) dl[o] *= sl[o] * (1 + zl[o] * (1 - sl[o])); }
          dn.fill(0);
          for (let o = 0, k = 0; o < no; o++) {
            const q = dl[o]; gb[l][o] += q;
            if (skip) for (let i = 0; i < ni; i++, k++) g[k] += q * inp[i];
            else for (let i = 0; i < ni; i++, k++) { g[k] += q * inp[i]; dn[i] += q * w[k]; }
          }
        }
        return noInput ? null : dx;
      },
      params() { const p = []; for (let l = 0; l < L; l++) p.push([W[l], gW[l]], [b[l], gb[l]]); return p; }
    };
  }

  const VAE = { hidden: [48, 24], lr: 7e-3, batch: 20, open: 40, cap: 200 };   // open: epochs trained when the lab opens
  function vae(o) {
    o = o || {};
    const seed = o.seed || 1, X = o.X || Xtr, nx = X[0].length, h = o.hidden || VAE.hidden, B = o.batch || VAE.batch;
    const E = dense([nx].concat(h, [4]), seed * 11 + 1), Dn = dense([2].concat(h.slice().reverse(), [nx]), seed * 11 + 2);
    const optE = G.adam(E, { lr: o.lr || VAE.lr }), optD = G.adam(Dn, { lr: o.lr || VAE.lr }), r = rng(seed * 11 + 3);
    const order = X.map((_, i) => i), da = new Float64Array(nx);
    let pos = X.length;
    const v = {
      E, Dn, seed, beta: o.beta == null ? 1 : o.beta, batch: B, it: 0, ep: 0, hist: [],
      encode(x) { const e = E.forward(x); return { mu: [e[0], e[1]], lv: [e[2], e[3]].map(q => Math.max(LV_MIN, Math.min(LV_MAX, q))) }; },
      decode: z => Float64Array.from(Dn.forward(z), sigmoid),
      // one image with a given eps: z = mu + exp(lv / 2) eps; with grads, backpropagates the loss into both networks
      lossAt(x, eps, grads) {
        const e = E.forward(x), raw = [e[2], e[3]], mu = [e[0], e[1]], lv = raw.map(q => Math.max(LV_MIN, Math.min(LV_MAX, q))), sd = lv.map(q => Math.exp(0.5 * q));
        const z = [mu[0] + sd[0] * eps[0], mu[1] + sd[1] * eps[1]], a = Dn.forward(z), rec = recon(x, a), k = klDims(mu, lv), K = k[0] + k[1];
        const out = { mu, lv, sd, z, rec, kl: K, klDims: k, loss: rec + v.beta * K };
        if (grads) {
          for (let j = 0; j < nx; j++) da[j] = sigmoid(a[j]) - x[j];
          const dz = Dn.backward(da), g0 = dz[0], g1 = dz[1];
          out.dz = [g0, g1];
          out.dmu = [g0 + v.beta * mu[0], g1 + v.beta * mu[1]];
          out.dlv = [0, 1].map(j => (raw[j] === lv[j] ? out.dz[j] * 0.5 * sd[j] * eps[j] + v.beta * 0.5 * (Math.exp(lv[j]) - 1) : 0));
          E.backward([out.dmu[0], out.dmu[1], out.dlv[0], out.dlv[1]], true);
        }
        return out;
      },
      // one minibatch (images in a new random order every epoch); returns true when it finished an epoch
      step() {
        if (pos >= X.length) { r.shuffle(order); pos = 0; }
        const n = Math.min(B, X.length - pos);
        for (let q = 0; q < n; q++) v.lossAt(X[order[pos + q]], [r.normal(), r.normal()], true);
        optE.step(n); optD.step(n); pos += n; v.it++;
        if (pos >= X.length) { v.ep++; return true; }
        return false;
      },
      epoch() { while (!v.step()); return v.ep; },
      // held-out averages (nats per image) with a fixed eps per image, and every code
      evaluate(Xs, bank) {
        let R = 0, K0 = 0, K1 = 0; const codes = [];
        Xs.forEach((x, i) => { const q = v.lossAt(x, bank[i % bank.length], false); R += q.rec; K0 += q.klDims[0]; K1 += q.klDims[1]; codes.push({ mu: q.mu, lv: q.lv, sd: q.sd, rec: q.rec, kl: q.kl }); });
        const n = Xs.length; return { ep: v.ep, rec: R / n, kl: (K0 + K1) / n, klDims: [K0 / n, K1 / n], loss: (R + v.beta * (K0 + K1)) / n, nelbo: (R + K0 + K1) / n, codes };
      }
    };
    return v;
  }
  const epsBank = (n, seed) => { const r = rng(seed || 5); return Array.from({ length: n }, () => [r.normal(), r.normal()]); };
  // how far the means spread: root mean square standard deviation of the two code numbers
  function spread(codes) {
    const n = codes.length, v = [0, 1].map(j => { const m = codes.reduce((s, c) => s + c.mu[j], 0) / n; return codes.reduce((s, c) => s + (c.mu[j] - m) ** 2, 0) / n; });
    return Math.sqrt((v[0] + v[1]) / 2);
  }
  // the guessing game's buckets for (spread now) / (spread at beta = 1)
  const spreadWord = q => (q < 0.5 ? 'collapse' : q > 1.5 ? 'spread' : 'same');
  // the best the decoder can do without a code: one image for everything, the mean training image
  const meanImage = X => { const m = new Float64Array(X[0].length); X.forEach(x => x.forEach((p, j) => (m[j] += p / X.length))); return m; };
  const xlogy = (x, y) => (x === 0 ? 0 : x * Math.log(y));
  const crossEntropy = (x, p) => { let s = 0; for (let j = 0; j < x.length; j++) { const q = Math.max(1e-9, Math.min(1 - 1e-9, p[j])); s -= xlogy(x[j], q) + xlogy(1 - x[j], 1 - q); } return s; };
  const avg = (X, f) => X.reduce((s, x) => s + f(x), 0) / X.length;
  const MEAN = meanImage(Xtr), REC_MEAN = avg(Xte, x => crossEntropy(x, MEAN));
  // gray pixels cost something even when copied exactly: their own entropy (the floor of the reconstruction term)
  const REC_FLOOR = avg(Xte, x => crossEntropy(x, x));

  const lerp = (a, b, t) => Array.from(a, (v, j) => (1 - t) * v + t * b[j]);
  // the training digit closest in pixels (Euclidean distance)
  function nearest(img) { let b = Infinity, bi = 0; Xtr.forEach((x, i) => { let s = 0; for (let j = 0; j < NP && s < b; j++) { const q = x[j] - img[j]; s += q * q; } if (s < b) { b = s; bi = i; } }); return { i: bi, y: ytr[bi], d: Math.sqrt(b) }; }

  const BETAS = [0, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 8, 64];

  /* ================= Part B: generator against discriminator ================= */
  const EVERY = 25, STEPS = 3000, CAP = 6000, COVER_SD = 3, COVER_SHARE = 0.02;
  const RING = G.target('ring', 800, 1), CENTERS = G.ringCenters(), SD = G.RING_S, ZBANK = G.noiseBank(1000, 77).map(q => q.z);
  const PRESETS = {
    even: { name: 'Balanced', loss: 'ns', lrG: 0.001, lrD: 0.003, kD: 1 },
    strong: { name: 'Strong discriminator', loss: 'ns', lrG: 0.001, lrD: 0.01, kD: 3 },
    stall: { name: 'Strong discriminator, minimax loss', loss: 'mm', lrG: 0.001, lrD: 0.01, kD: 3 },
    chase: { name: 'Fast generator, slow discriminator', loss: 'ns', lrG: 0.005, lrD: 0.0002, kD: 1 }
  };
  // a cluster is covered when at least 2% of the samples have it as their nearest center AND lie within 3 standard
  // deviations of that center (generative-algo.js: ringModes); near = the share of samples close to any center
  function cover(S) { const m = G.ringModes(S), n = S.length, thr = Math.max(1, COVER_SHARE * n); return { n, counts: m.counts, need: thr, on: m.counts.map(c => c >= thr), covered: m.covered, near: m.quality }; }

  // for a discriminator logit a on a fake, D = sigmoid(a): the discriminator's loss on it, and both generator losses with dL/da
  function lossesAt(a) { const d = sigmoid(a); return { a, D: d, lossD: softplus(a), ns: { loss: softplus(-a), slope: d - 1 }, mm: { loss: -softplus(a), slope: -d }, ratio: Math.exp(-a) }; }
  const logit = p => Math.log(p / (1 - p));

  const dStar = (p, q) => (p + q > 0 ? p / (p + q) : NaN);
  const g2 = (x, c, s) => Math.exp(-((x[0] - c[0]) ** 2 + (x[1] - c[1]) ** 2) / (2 * s * s)) / (2 * Math.PI * s * s);
  const pData = x => CENTERS.reduce((s, c) => s + g2(x, c, SD), 0) / 8;
  const kde = (S, h, x) => S.reduce((s, c) => s + g2(x, c, h), 0) / S.length;

  function ganRun(o) {
    const cfg = { loss: o.loss === 'mm' ? 'mm' : 'ns', lrG: o.lrG, lrD: o.lrD, hidden: 24, batch: 32, seed: o.seed || 1 }, kD = o.kD || 1;
    const g = G.gan(cfg), see = G.gan(cfg);     // g trains; see shows any snapshot
    const copy = net => net.W.concat(net.b).map(w => Float64Array.from(w)), put = (net, s) => net.W.concat(net.b).forEach((w, i) => w.set(s[i]));
    const run = { cfg, kD, it: 0, snaps: [], see, g, at: -1 };
    let acc = null;
    function snap() {
      const samples = ZBANK.map(z => g.gen(z)), n = acc ? acc.n : 0;
      let s;
      if (n) s = { lossD: acc.lossD / n, lossG: acc.lossG / n, dReal: acc.dReal / n, dFake: acc.dFake / n };
      else {   // before training: averages over the ring and the 1,000 fixed noise vectors
        const ar = RING.map(x => g.D.forward(x)[0]), af = samples.map(x => lossesAt(g.D.forward(x)[0])), m = (l, f) => l.reduce((q, v) => q + f(v), 0) / l.length;
        s = { lossD: m(ar, a => softplus(-a)) + m(af, q => q.lossD), lossG: m(af, q => q[cfg.loss].loss), dReal: m(ar, sigmoid), dFake: m(af, q => q.D) };
      }
      const c = cover(samples);
      run.snaps.push(Object.assign(s, { it: run.it, xy: Float64Array.from(samples.flatMap(x => [x[0], x[1]])), G: copy(g.G), D: copy(g.D), cover: c, covered: c.covered, near: c.near })); acc = null;
    }
    snap();
    // n more generator steps, each after kD discriminator steps; the numbers of a snapshot are averages over the EVERY steps before it
    run.advance = n => {
      for (let i = 0; i < n && run.it < CAP; i++) {
        const h = g.step(RING, kD); run.it++;
        if (!acc) acc = { n: 0, lossD: 0, lossG: 0, dReal: 0, dFake: 0 };
        acc.n++; for (const k of ['lossD', 'lossG', 'dReal', 'dFake']) acc[k] += h[k];
        if (run.it % EVERY === 0) snap();
      }
      g.hist.length = 0;
      return run.it < CAP;
    };
    // load snapshot k into the viewing networks; samples = the 1,000 fixed noise vectors through that generator
    run.show = k => {
      k = Math.max(0, Math.min(run.snaps.length - 1, k)); const s = run.snaps[k];
      if (run.at !== k) { put(see.G, s.G); put(see.D, s.D); run.at = k; run.samples = ZBANK.map((z, i) => [s.xy[2 * i], s.xy[2 * i + 1]]); }
      return s;
    };
    return run;
  }
  /* ================= Showdown: a VAE on the ring that the GANs learn ================= */
  // encoder 2-24-24-(mu, log sigma^2), decoder 2-24-24-2 whose output is the mean of a Gaussian with standard deviation s
  // in both directions. Loss of one point = |x - mean|^2 / (2 s^2) + KL, the negative ELBO without its constant 2 log(s) + log(2 pi).
  // A sample = decoder(z) + s * noise with z ~ N(0, I). It uses the 1,000 noise vectors of the GANs, and a snapshot every EVERY steps.
  const RV = { hidden: [24, 24], lr: 0.01, batch: 32, s: 0.08, list: [0.05, 0.08, 0.15, 0.3] }, XNOISE = G.noiseBank(1000, 78).map(q => q.z);
  function ringVae(o) {
    o = o || {};
    const seed = o.seed || 1, s = o.s || RV.s, E = dense([2].concat(RV.hidden, [4]), seed * 13 + 1), Dn = dense([2].concat(RV.hidden, [2]), seed * 13 + 2);
    const optE = G.adam(E, { lr: o.lr || RV.lr }), optD = G.adam(Dn, { lr: o.lr || RV.lr }), r = rng(seed * 13 + 3), clip = q => Math.max(LV_MIN, Math.min(LV_MAX, q));
    const run = { s, it: 0, snaps: [], E, Dn };
    let acc = null;
    run.lossAt = (x, eps, grads) => {
      const e = E.forward(x), raw = [e[2], e[3]], mu = [e[0], e[1]], lv = raw.map(clip), sd = lv.map(q => Math.exp(0.5 * q)), z = [mu[0] + sd[0] * eps[0], mu[1] + sd[1] * eps[1]], m = Array.from(Dn.forward(z));
      const rec = ((x[0] - m[0]) ** 2 + (x[1] - m[1]) ** 2) / (2 * s * s), K = kl(mu, lv);
      if (grads) { const dz = Array.from(Dn.backward([(m[0] - x[0]) / (s * s), (m[1] - x[1]) / (s * s)])); E.backward([dz[0] + mu[0], dz[1] + mu[1]].concat([0, 1].map(j => (raw[j] === lv[j] ? dz[j] * 0.5 * sd[j] * eps[j] + 0.5 * (Math.exp(lv[j]) - 1) : 0))), true); }
      return { mu, lv, sd, z, mean: m, rec, kl: K, loss: rec + K };
    };
    run.gen = (z, e) => { const m = Dn.forward(z); return [m[0] + s * e[0], m[1] + s * e[1]]; };
    function snap() {
      const S = ZBANK.map((z, i) => run.gen(z, XNOISE[i])), c = cover(S), n = acc ? acc.n : 0;
      run.snaps.push({ it: run.it, xy: Float64Array.from(S.flatMap(x => x)), cover: c, covered: c.covered, near: c.near, rec: n ? acc.rec / n : NaN, kl: n ? acc.kl / n : NaN }); acc = null;
    }
    snap();
    run.advance = n => {
      for (let i = 0; i < n && run.it < CAP; i++) {
        if (!acc) acc = { n: 0, rec: 0, kl: 0 };
        for (let q = 0; q < RV.batch; q++) { const h = run.lossAt(RING[r.int(RING.length)], [r.normal(), r.normal()], true); acc.n++; acc.rec += h.rec; acc.kl += h.kl; }
        optE.step(RV.batch); optD.step(RV.batch); run.it++;
        if (run.it % EVERY === 0) snap();
      }
      return run.it < CAP;
    };
    run.samples = k => { const s0 = run.snaps[Math.max(0, Math.min(run.snaps.length - 1, k))]; return ZBANK.map((z, i) => [s0.xy[2 * i], s0.xy[2 * i + 1]]); };
    return run;
  }

  const modeWord = c => (c <= 3 ? 'few' : c <= 6 ? 'some' : 'most');

  return { D, Xtr, ytr, Xte, yte, NP, kl, klDims, recon, dense, VAE, vae, epsBank, spread, spreadWord, MEAN, REC_MEAN, REC_FLOOR, crossEntropy, lerp, nearest, BETAS,
    EVERY, STEPS, CAP, COVER_SD, COVER_SHARE, RING, CENTERS, SD, ZBANK, PRESETS, cover, lossesAt, logit, dStar, pData, kde, ganRun, RV, XNOISE, ringVae, modeWord, sigmoid, softplus };
});
