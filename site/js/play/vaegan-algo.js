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
  // o.code = how many numbers the code has (2: a map). o.noise = false: a plain autoencoder. It decodes the mean itself, so it has
  // no clouds, no KL (reported as 0) and no beta. It still draws the noise, so the images come in the same order as in the VAE.
  function vae(o) {
    o = o || {};
    const seed = o.seed || 1, X = o.X || Xtr, nx = X[0].length, h = o.hidden || VAE.hidden, B = o.batch || VAE.batch, nz = o.code || 2, noise = o.noise !== false;
    const E = dense([nx].concat(h, [2 * nz]), seed * 11 + 1), Dn = dense([nz].concat(h.slice().reverse(), [nx]), seed * 11 + 2);
    const optE = G.adam(E, { lr: o.lr || VAE.lr }), optD = G.adam(Dn, { lr: o.lr || VAE.lr }), r = rng(seed * 11 + 3);
    const order = X.map((_, i) => i), da = new Float64Array(nx), J = Array.from({ length: nz }, (_, j) => j), ZERO = J.map(() => 0), clip = q => Math.max(LV_MIN, Math.min(LV_MAX, q));
    const draw = () => J.map(() => r.normal()), sum = l => l.reduce((s, q) => s + q, 0);
    let pos = X.length, acc = 0;
    const v = {
      E, Dn, seed, code: nz, noise, seen: NaN, beta: !noise ? 0 : o.beta == null ? 1 : o.beta, batch: B, it: 0, ep: 0, hist: [],
      encode(x) { const e = E.forward(x); return { mu: J.map(j => e[j]), lv: J.map(j => clip(e[nz + j])) }; },
      decode: z => Float64Array.from(Dn.forward(z), sigmoid),
      // one image with a given eps: z = mu + exp(lv / 2) eps; with grads, backpropagates the loss into both networks
      lossAt(x, eps, grads) {
        const e = E.forward(x), raw = J.map(j => e[nz + j]), mu = J.map(j => e[j]), lv = raw.map(clip), sd = noise ? lv.map(q => Math.exp(0.5 * q)) : ZERO.slice();
        const z = mu.map((m, j) => m + sd[j] * eps[j]), a = Dn.forward(z), rec = recon(x, a), k = noise ? klDims(mu, lv) : ZERO.slice(), K = sum(k);
        const out = { mu, lv, sd, z, rec, kl: K, klDims: k, loss: rec + v.beta * K };
        if (grads) {
          for (let j = 0; j < nx; j++) da[j] = sigmoid(a[j]) - x[j];
          out.dz = Array.from(Dn.backward(da));
          out.dmu = J.map(j => out.dz[j] + v.beta * mu[j]);
          out.dlv = J.map(j => (noise && raw[j] === lv[j] ? out.dz[j] * 0.5 * sd[j] * eps[j] + v.beta * 0.5 * (Math.exp(lv[j]) - 1) : 0));
          E.backward(out.dmu.concat(out.dlv), true);
        }
        return out;
      },
      // one minibatch (images in a new random order every epoch); returns true when it finished an epoch
      step() {
        if (pos >= X.length) { r.shuffle(order); pos = 0; }
        const n = Math.min(B, X.length - pos);
        for (let q = 0; q < n; q++) acc += v.lossAt(X[order[pos + q]], draw(), true).rec;
        optE.step(n); optD.step(n); pos += n; v.it++;
        if (pos >= X.length) { v.ep++; v.seen = acc / X.length; acc = 0; return true; }   // seen: the mean rebuild error of the training pictures during this epoch
        return false;
      },
      epoch() { while (!v.step()); return v.ep; },
      // held-out averages (nats per image) with a fixed eps per image, and every code
      evaluate(Xs, bank) {
        let R = 0; const codes = [], K = ZERO.slice();
        Xs.forEach((x, i) => { const q = v.lossAt(x, bank[i % bank.length], false); R += q.rec; q.klDims.forEach((k, j) => (K[j] += k)); codes.push({ mu: q.mu, lv: q.lv, sd: q.sd, rec: q.rec, kl: q.kl }); });
        const n = Xs.length, Ks = sum(K); return { ep: v.ep, rec: R / n, kl: Ks / n, klDims: K.map(k => k / n), loss: (R + v.beta * Ks) / n, nelbo: (R + Ks) / n, codes };
      }
    };
    return v;
  }
  const epsBank = (n, seed, nz) => { const r = rng(seed || 5); return Array.from({ length: n }, () => Array.from({ length: nz || 2 }, () => r.normal())); };
  // how far the means spread: root mean square standard deviation of the code numbers
  function spread(codes) {
    const n = codes.length, v = codes[0].mu.map((_, j) => { const m = codes.reduce((s, c) => s + c.mu[j], 0) / n; return codes.reduce((s, c) => s + (c.mu[j] - m) ** 2, 0) / n; });
    return Math.sqrt(v.reduce((s, q) => s + q, 0) / v.length);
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

  /* ================= settings, and what the scenarios measure ================= */
  const CODES = [2, 4, 8, 16], COUNTS = [50, 100, 200, 500, 1000], LRS = [1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2];
  // the first n training digits. An epoch always shows 1,000 pictures, so with fewer digits each one comes up more often
  const POOL = {}, pool = n => (n >= Xtr.length ? Xtr : POOL[n] || (POOL[n] = Array.from({ length: Xtr.length }, (_, i) => Xtr[i % n])));
  const vaeOf = o => vae({ seed: o.s, beta: o.b, code: o.cn, noise: !o.ae, X: pool(o.n) });
  // 1,000 codes drawn from the prior: how many have no held-out code within GAP?
  const GAP = 0.5, PRIOR = {}, priorDraws = nz => PRIOR[nz] || (PRIOR[nz] = epsBank(1000, 77, nz));
  const nearestCode = (z, codes) => codes.reduce((b, c) => Math.min(b, c.mu.reduce((s, m, j) => s + (m - z[j]) ** 2, 0)), Infinity) ** 0.5;
  const gaps = codes => { const Z = priorDraws(codes[0].mu.length); return Z.filter(z => nearestCode(z, codes) > GAP).length / Z.length; };
  const used = ev => ev.klDims.filter(k => k > 0.1).length;      // code numbers that carry information: a KL above 0.1 nats
  // the average of a snapshot value over the last 10 snapshots (250 steps) up to number k: losses jump from one snapshot to the next
  const lossMean = (snaps, k, key) => { const l = snaps.slice(Math.max(1, k - 9), k + 1); return l.length ? l.reduce((s, q) => s + q[key], 0) / l.length : snaps[0][key]; };
  // link parameters -> settings. p: part; b: beta; cn: numbers in the code; ae: 1 = no noise; n: training digits; s: start;
  // la ga da ka (and lb gb db kb): loss, learning rates of G and D, D steps per G step of run A (and B), or pa, pb: a preset
  const near = (v, list, d) => { const x = v == null || v === '' || !isFinite(+v) ? d : +v; return list.reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a)); };
  const whole = (v, lo, hi, d) => (v == null || v === '' || !isFinite(+v) ? d : Math.round(Math.max(lo, Math.min(hi, +v))));
  function settings(q) {
    const net = (k, d) => { const has = Object.prototype.hasOwnProperty.call(PRESETS, q['p' + k]), p = PRESETS[has ? q['p' + k] : d], l = q['l' + k]; return { loss: l === 'mm' || l === 'ns' ? l : p.loss, lrG: near(q['g' + k], LRS, p.lrG), lrD: near(q['d' + k], LRS, p.lrD), kD: whole(q['k' + k], 1, 5, p.kD) }; };
    return { part: q.p === 'B' ? 'B' : 'A', b: near(q.b, BETAS, 1), cn: near(q.cn, CODES, 2), ae: String(q.ae) === '1', n: near(q.n, COUNTS, 1000), s: whole(q.s, 1, 99, 1), a: net('a', 'even'), bb: net('b', 'strong'), sb: whole(q.sb, 1, 99, 1) };
  }

  /* ---------- scenarios: one idea each, with versions to compare ----------
     Part A versions train for 40 epochs, Part B versions for `steps` generator steps (3,000 unless it says otherwise).
     pic: what the small pictures show beside the map (new: digits drawn from the prior; copy: held-out digits and their copies;
     seen: two training digits and two new ones). view: what the page shows first (dr: draws from the prior on the map; lc: the
     learning curve; cv and sy: the two charts of Part B). Every claim holds for five starts, or says "usually" (tools/play_tests/test_vaegan.py). */
  const SCENARIOS = [
    { key: 'holes', name: 'Holes in the map', color: 'orange', notes: '12.2', pic: 'new', view: { dr: true }, set: { p: 'A' }, watch: 'To make new digits, draw random codes from the prior and decode them. The number: how many draws land in a gap, far from every stored digit.', variants: [
      { key: 'ae', name: 'Autoencoder', set: { ae: 1 }, see: 'Every digit is one point, wherever it helps the copy most. Many draws land in a gap, and there the decoder draws something it never learned.' },
      { key: 'noise', name: 'Noise, no pull', set: { b: 0 }, see: 'Digits are clouds now, but nothing holds them near the center. They drift apart, and the circle has gaps again.' },
      { key: 'vae', name: 'VAE, β = 1', set: { b: 1 }, see: 'Clouds and a pull to the prior: the codes fill the circle and few draws land in a gap. The price is a slightly blurrier copy.' }] },
    { key: 'pull', name: 'Too weak, too strong', color: 'rose', notes: '12.2', pic: 'copy', set: { p: 'A' }, watch: 'β is the weight of the KL, the pull to the prior. The numbers: rebuild error, then KL. Each version lowers one at the price of the other.', variants: [
      { key: 'weak', name: 'β = 0.1', set: { b: 0.1 }, see: 'The best copies of the three, but the codes cost most, and many lie outside the circle where new codes are drawn.' },
      { key: 'one', name: 'β = 1', set: { b: 1 }, see: 'The standard VAE. Error + KL is the lowest of the three.' },
      { key: 'strong', name: 'β = 4', set: { b: 4 }, see: 'Collapse: every digit gets the same code, the KL is 0, and all copies are one average picture.' }] },
    { key: 'size', name: 'Size of the code', color: 'purple', notes: '12.2', pic: 'copy', set: { p: 'A' }, watch: 'How many numbers should a code have? Each result shows the rebuild error and how many numbers are used. The map shows the two used most.', variants: [
      { key: 'two', name: '2 numbers', set: { cn: 2, b: 1 }, see: 'Both numbers are used. The copies are blurry, but the map shows everything.' },
      { key: 'many', name: '16 numbers', set: { cn: 16, b: 1 }, see: 'Hardly better! At β = 1 most numbers are not worth their KL, so the network leaves them at pure noise.' },
      { key: 'free', name: '16, β = 0.1', set: { cn: 16, b: 0.1 }, see: 'With a weaker pull more numbers are used, and the copies get clearly sharper. Size and pull work together.' }] },
    { key: 'few', name: 'Few examples', color: 'gold', notes: '12.2', pic: 'seen', set: { p: 'A', b: 1 }, watch: 'The same network and the same number of training steps, but fewer different digits. The numbers: the error on digits it has seen, then on new ones.', variants: [
      { key: 'fifty', name: '50 digits', set: { n: 50 }, see: 'Learned by heart: seen digits come back sharp. New ones come out about as badly as one average picture for all (27.2).' },
      { key: 'some', name: '200 digits', set: { n: 200 }, see: 'The gap between seen and new digits is much smaller.' },
      { key: 'all', name: '1,000 digits', set: { n: 1000 }, see: 'New digits come back almost as well as seen ones. The model has learned digits, not a list.' }] },
    { key: 'loss', name: 'Who is winning?', color: 'blue', notes: '12.3', res: 'loss', view: { cv: 'vs', sy: 'near' }, set: { p: 'B', la: 'ns', ga: 1e-3 }, watch: 'Perfect fakes would give D a loss of log 4 ≈ 1.39. Is a loss near 1.39 a good sign? The numbers: the loss of D, and the share of samples near a cluster.', variants: [
      { key: 'weak', name: 'Weak D', set: { da: 2e-4, ka: 1 }, see: 'The loss is closest to log 4, yet the samples are the worst of the three. This D is too slow to see how bad the fakes are.' },
      { key: 'even', name: 'Balanced', set: { da: 3e-3, ka: 1 }, see: 'The loss is a little lower, and the samples are far better. Look at the samples, not at the loss.' },
      { key: 'strong', name: 'Strong D', set: { da: 1e-2, ka: 3 }, see: 'D wins, so its loss is the lowest. Samples can still be good one by one, but often whole clusters are missing.' }] },
    { key: 'modes', name: 'Mode collapse', color: 'green', notes: '12.3', set: { p: 'B', la: 'ns', ga: 1e-3 }, watch: 'A generator that forgets whole clusters. Take away the advantage of D, one step at a time.', variants: [
      { key: 'strong', name: 'Strong D', set: { da: 1e-2, ka: 3 }, see: 'D learns ten times as fast and takes three steps for each step of G. Usually G survives in a few clusters only.' },
      { key: 'steps', name: '1 step of D', set: { da: 1e-2, ka: 1 }, see: 'One step of D for each step of G. Usually more clusters are covered, but from some starts still not all.' },
      { key: 'rate', name: 'Slower D, too', set: { da: 3e-3, ka: 1 }, see: 'D also learns more slowly: the balanced setting. It covers 7 or 8 clusters from almost every start.' }] },
    { key: 'push', name: 'Two losses for G', color: 'teal', notes: '12.3', res: 'near', steps: 1000, view: { sy: 'near' }, set: { p: 'B', ga: 1e-3 }, watch: 'Only 1,000 steps. How fast does G get going? The number: samples near a cluster.', variants: [
      { key: 'mm', name: 'Minimax', set: { la: 'mm', da: 1e-2, ka: 3 }, see: 'D is sure that most of the fakes are fake. There the minimax loss is flat, so they are hardly pushed.' },
      { key: 'ns', name: 'Non-saturating', set: { la: 'ns', da: 1e-2, ka: 3 }, see: 'The same strong D, but this loss is steepest when D is sure. G gets going much faster.' },
      { key: 'mild', name: 'Minimax, mild D', set: { la: 'mm', da: 3e-3, ka: 1 }, see: 'With a weaker D the fakes are not so hopeless, and the minimax loss pushes too.' }] },
    { key: 'rate', name: 'Learning rates', color: 'slate', notes: '12.3', set: { p: 'B', la: 'ns', ka: 1 }, watch: 'Both networks slower or faster, always with D ahead of G. Watch the clusters covered over time.', variants: [
      { key: 'slow', name: 'Ten times less', set: { ga: 1e-4, da: 3e-4 }, see: 'Nothing is wrong, it just takes long. After 3,000 steps hardly any sample has reached a cluster.' },
      { key: 'good', name: 'Balanced', set: { ga: 1e-3, da: 3e-3 }, see: 'The clusters are found one after the other and then kept.' },
      { key: 'fast', name: 'Up to ten times', set: { ga: 1e-2, da: 2e-2 }, see: 'Quick at first, but it never settles: clusters are lost and found again until the end.' }] }
  ];
  const scenario = key => SCENARIOS.find(s => s.key === key) || null, scenarioSet = (s, v) => Object.assign({}, s.set, s.variants[v].set), stepsOf = s => (s && s.steps) || STEPS;

  return { lossMean, CODES, COUNTS, LRS, pool, vaeOf, GAP, priorDraws, nearestCode, gaps, used, settings, SCENARIOS, scenario, scenarioSet, stepsOf, D, Xtr, ytr, Xte, yte, NP, kl, klDims, recon, dense, VAE, vae, epsBank, spread, spreadWord, MEAN, REC_MEAN, REC_FLOOR, crossEntropy, lerp, nearest, BETAS,
    EVERY, STEPS, CAP, COVER_SD, COVER_SHARE, RING, CENTERS, SD, ZBANK, PRESETS, cover, lossesAt, logit, dStar, pData, kde, ganRun, RV, XNOISE, ringVae, modeWord, sigmoid, softplus };
});
