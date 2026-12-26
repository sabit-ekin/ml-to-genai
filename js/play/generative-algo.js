/* Diffusion and generative lab: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node.
   Targets (2-D shapes), a Gaussian mixture fitted by EM, kernel density sampling, small multilayer perceptrons
   with Adam (used by the GAN, the VAE and the diffusion noise predictor), DDPM / DDIM samplers with an exact
   ("oracle") score, a smoothed oracle or a trained network, and two sample-quality measures.
   The page (generative.js) draws and explains from these same objects. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).generative = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';
  const { rng, logsumexp } = M;

  /* ---------- targets: 2-D shapes with roughly unit spread, inside [-2, 2]^2 ---------- */
  const TARGETS = { ring: 'Ring of 8 Gaussians', moons: 'Two moons', spiral: 'Spiral', checker: 'Checkerboard', swiss: 'Swiss roll', smiley: 'Smiley' };
  const RING_R = 1.5, RING_S = 0.08;
  const ringCenters = () => Array.from({ length: 8 }, (_, k) => [RING_R * Math.cos(2 * Math.PI * k / 8), RING_R * Math.sin(2 * Math.PI * k / 8)]);
  function target(name, n, seed) {
    const r = rng(seed || 1), X = [];
    const g = s => s * r.normal();
    for (let i = 0; i < n; i++) {
      if (name === 'ring') { const c = ringCenters()[i % 8]; X.push([c[0] + g(RING_S), c[1] + g(RING_S)]); }
      else if (name === 'moons') {
        const t = Math.PI * r(), up = i % 2 === 0;
        const a = up ? Math.cos(t) : 1 - Math.cos(t), b = up ? Math.sin(t) : 0.5 - Math.sin(t);
        X.push([1.25 * (a - 0.5) + g(0.06), 1.25 * (b - 0.25) + g(0.06)]);
      } else if (name === 'spiral') {
        const arm = i % 2, t = 0.15 + 0.85 * Math.sqrt(r()), ang = 3.1 * Math.PI * t + arm * Math.PI, rad = 1.75 * t;
        X.push([rad * Math.cos(ang) + g(0.05), rad * Math.sin(ang) + g(0.05)]);
      } else if (name === 'checker') {
        // a 4 x 4 board on [-1.6, 1.6]^2: points fill the 8 dark squares uniformly
        const sq = r.int(8), row = Math.floor(sq / 2), col = 2 * (sq % 2) + (row % 2);
        X.push([-1.6 + 0.8 * (col + r()), -1.6 + 0.8 * (row + r())]);
      } else if (name === 'swiss') {
        const t = 1.5 * Math.PI * (1 + 2 * r());
        X.push([t * Math.cos(t) / 7.5 + g(0.04), t * Math.sin(t) / 7.5 + g(0.04)]);
      } else {   // smiley: face outline, two eyes, a mouth
        const u = r();
        if (u < 0.5) { const a = 2 * Math.PI * r(); X.push([1.55 * Math.cos(a) + g(0.04), 1.55 * Math.sin(a) + g(0.04)]); }
        else if (u < 0.68) { const s = r() < 0.5 ? -1 : 1; X.push([0.52 * s + g(0.1), 0.5 + g(0.1)]); }
        else { const a = Math.PI * (1.15 + 0.7 * r()); X.push([0.9 * Math.cos(a) + g(0.04), 0.9 * Math.sin(a) + 0.05 + g(0.04)]); }
      }
    }
    return X;
  }

  /* ---------- sample-quality measures ---------- */
  // energy distance, V-statistic (all n^2 pairs, the zero diagonal included): E = 2 mean|X - Y| - mean|X - X'| - mean|Y - Y'|
  function energy(Xa, Xb) {
    if (!Xa.length || !Xb.length) return NaN;
    const md = (P, Q) => { let s = 0; for (const p of P) for (const q of Q) s += Math.hypot(p[0] - q[0], p[1] - q[1]); return s / (P.length * Q.length); };
    return 2 * md(Xa, Xb) - md(Xa, Xa) - md(Xb, Xb);
  }
  // modes of the ring covered: a sample belongs to the nearest center if within 3 standard deviations;
  // a mode counts as covered when it holds at least 2% of the samples
  function ringModes(Xs) {
    const C = ringCenters(), cnt = new Array(8).fill(0);
    let good = 0;
    for (const x of Xs) {
      let b = 0, bd = Infinity;
      C.forEach((c, k) => { const d = Math.hypot(x[0] - c[0], x[1] - c[1]); if (d < bd) { bd = d; b = k; } });
      if (bd < 3 * RING_S) { cnt[b]++; good++; }
    }
    const thr = Math.max(1, 0.02 * Xs.length);
    return { covered: cnt.filter(v => v >= thr).length, counts: cnt, quality: Xs.length ? good / Xs.length : NaN };
  }
  // the share of samples within d of some training point (d = 0.01, 1% of the data's spread: a near copy)
  function copies(Xs, Xt, d) { d = d || 0.01; return Xs.length && Xt.length ? nearestDist(Xs, Xt).filter(o => o.d < d).length / Xs.length : NaN; }
  // distance from each sample to its nearest training point (memorization check)
  function nearestDist(Xs, Xt) {
    return Xs.map(x => { let bd = Infinity, bi = -1; Xt.forEach((t, i) => { const d = Math.hypot(x[0] - t[0], x[1] - t[1]); if (d < bd) { bd = d; bi = i; } }); return { d: bd, i: bi }; });
  }

  /* ---------- 2 x 2 helpers ---------- */
  const inv2 = S => { const d = S[0][0] * S[1][1] - S[0][1] * S[1][0]; return [[S[1][1] / d, -S[0][1] / d], [-S[1][0] / d, S[0][0] / d]]; };
  const det2 = S => S[0][0] * S[1][1] - S[0][1] * S[1][0];
  const chol2 = S => { const a = Math.sqrt(Math.max(S[0][0], 1e-300)), b = S[1][0] / a; return [[a, 0], [b, Math.sqrt(Math.max(S[1][1] - b * b, 1e-300))]]; };
  function logN2(x, m, S) { const P = inv2(S), d0 = x[0] - m[0], d1 = x[1] - m[1]; return -Math.log(2 * Math.PI) - 0.5 * Math.log(det2(S)) - 0.5 * (d0 * (P[0][0] * d0 + P[0][1] * d1) + d1 * (P[1][0] * d0 + P[1][1] * d1)); }

  /* ---------- Gaussian mixture fitted by expectation-maximization (full covariances) ---------- */
  // init: { weights, means, covs } or a seed for k-means++ style starting means (covariances = data covariance / K)
  function gmmInit(X, K, seed) {
    const r = rng(seed || 1), n = X.length, means = [X[r.int(n)].slice()];
    while (means.length < K) {
      const d2 = X.map(x => Math.min(...means.map(m => (x[0] - m[0]) ** 2 + (x[1] - m[1]) ** 2)));
      const s = d2.reduce((a, b) => a + b, 0);
      let u = r() * s, j = 0; while (j < n - 1 && (u -= d2[j]) > 0) j++;
      means.push(X[j].slice());
    }
    const C = M.cov(X), f = 1 / Math.max(1, K);
    return { weights: new Array(K).fill(1 / K), means, covs: means.map(() => [[C[0][0] * f + 1e-3, C[0][1] * f], [C[1][0] * f, C[1][1] * f + 1e-3]]) };
  }
  function gmmLogResp(X, g) {
    return X.map(x => { const l = g.means.map((m, k) => Math.log(g.weights[k]) + logN2(x, m, g.covs[k])), z = logsumexp(l); return { l: l.map(v => v - z), z }; });
  }
  function gmmLogLik(X, g) { return X.length ? gmmLogResp(X, g).reduce((s, r) => s + r.z, 0) / X.length : NaN; }
  // one E step and one M step; reg is added to the diagonal of every covariance (scikit-learn's reg_covar)
  function gmmStep(X, g, reg) {
    reg = reg == null ? 1e-6 : reg;
    const R = gmmLogResp(X, g).map(r => r.l.map(Math.exp)), K = g.means.length, n = X.length;
    const Nk = new Array(K).fill(0); R.forEach(r => r.forEach((v, k) => (Nk[k] += v)));
    const nk = Nk.map(v => v + 10 * 2.220446049250313e-16);   // as in scikit-learn
    const means = nk.map((s, k) => { let a = 0, b = 0; X.forEach((x, i) => { a += R[i][k] * x[0]; b += R[i][k] * x[1]; }); return [a / s, b / s]; });
    const covs = means.map((m, k) => { let a = 0, b = 0, c = 0; X.forEach((x, i) => { const d0 = x[0] - m[0], d1 = x[1] - m[1], w = R[i][k]; a += w * d0 * d0; b += w * d0 * d1; c += w * d1 * d1; }); return [[a / nk[k] + reg, b / nk[k]], [b / nk[k], c / nk[k] + reg]]; });
    return { weights: nk.map(v => v / n), means, covs };
  }
  // sample with fixed random numbers per sample (u for the component, z for the Gaussian), so the samples move smoothly while EM runs
  function gmmSample(g, noise) {
    const cum = []; let s = 0; g.weights.forEach(w => cum.push((s += w)));
    const L = g.covs.map(chol2);
    return noise.map(({ u, z }) => {
      let k = 0; while (k < cum.length - 1 && u * s > cum[k]) k++;
      const l = L[k];
      return { x: [g.means[k][0] + l[0][0] * z[0], g.means[k][1] + l[1][0] * z[0] + l[1][1] * z[1]], comp: k };
    });
  }
  const gmmExplain = (g, x) => { const l = g.means.map((m, k) => Math.log(g.weights[k]) + logN2(x, m, g.covs[k])), z = logsumexp(l); return { logJoint: l, logDensity: z, resp: l.map(v => Math.exp(v - z)) }; };

  /* ---------- kernel density estimate with a Gaussian kernel of bandwidth h ---------- */
  // a sample from the KDE = a training point picked uniformly + h × standard normal noise
  function kdeSample(X, h, noise) { return X.length ? noise.map(({ u, z }) => { const j = Math.min(X.length - 1, Math.floor(u * X.length)); return { x: [X[j][0] + h * z[0], X[j][1] + h * z[1]], src: j }; }) : []; }
  function kdeLogDensity(X, h, x) { const l = X.map(t => -Math.log(2 * Math.PI * h * h) - ((x[0] - t[0]) ** 2 + (x[1] - t[1]) ** 2) / (2 * h * h)); return logsumexp(l) - Math.log(X.length); }
  function kdeExplain(X, h, x) { const l = X.map(t => -((x[0] - t[0]) ** 2 + (x[1] - t[1]) ** 2) / (2 * h * h)), z = logsumexp(l); return { logDensity: kdeLogDensity(X, h, x), share: l.map(v => Math.exp(v - z)) }; }
  // the fixed random numbers of N samples: u ~ U(0, 1), z ~ N(0, I)
  const noiseBank = (N, seed) => { const r = rng(seed || 1); return Array.from({ length: N }, () => ({ u: r(), z: [r.normal(), r.normal()] })); };

  /* ---------- small multilayer perceptron with backpropagation, and Adam ---------- */
  const ACTS = {
    tanh: { f: v => Math.tanh(v), d: (v, a) => 1 - a * a },
    relu: { f: v => (v > 0 ? v : 0), d: v => (v > 0 ? 1 : 0) },
    lrelu: { f: v => (v > 0 ? v : 0.2 * v), d: v => (v > 0 ? 1 : 0.2) },
    silu: { f: v => v / (1 + Math.exp(-v)), d: v => { const s = 1 / (1 + Math.exp(-v)); return s * (1 + v * (1 - s)); } }
  };
  // sizes [in, h1, ..., out]; hidden layers use act, the output layer is linear. He/Xavier-style initialization.
  function mlp(sizes, act, seed) {
    const r = rng(seed || 1), A = ACTS[act || 'tanh'], L = sizes.length - 1;
    const W = [], b = [], gW = [], gb = [], z = [], a = [];
    for (let l = 0; l < L; l++) {
      const nin = sizes[l], nout = sizes[l + 1], s = Math.sqrt((act === 'tanh' ? 1 : 2) / nin) * (l === L - 1 ? 0.5 : 1);
      W.push(Float64Array.from({ length: nin * nout }, () => s * r.normal())); b.push(new Float64Array(nout));
      gW.push(new Float64Array(nin * nout)); gb.push(new Float64Array(nout));
      z.push(new Float64Array(nout)); a.push(new Float64Array(nout));
    }
    const x0 = new Float64Array(sizes[0]);
    const net = {
      sizes, act: act || 'tanh', W, b, gW, gb,
      // forward pass; keeps the activations for the next backward()
      forward(x) {
        for (let i = 0; i < sizes[0]; i++) x0[i] = x[i];
        let inp = x0;
        for (let l = 0; l < L; l++) {
          const nin = sizes[l], nout = sizes[l + 1], Wl = W[l], zl = z[l], al = a[l], last = l === L - 1;
          for (let o = 0; o < nout; o++) { let s = b[l][o]; const off = o * nin; for (let i = 0; i < nin; i++) s += Wl[off + i] * inp[i]; zl[o] = s; al[o] = last ? s : A.f(s); }
          inp = al;
        }
        return Array.from(a[L - 1]);
      },
      // backward pass for the last forward(): adds dLoss/dparams into gW, gb (unless noParams) and returns dLoss/dx
      backward(dout, noParams) {
        let d = Float64Array.from(dout);
        for (let l = L - 1; l >= 0; l--) {
          const nin = sizes[l], nout = sizes[l + 1], Wl = W[l], inp = l ? a[l - 1] : x0, last = l === L - 1;
          if (!last) for (let o = 0; o < nout; o++) d[o] *= A.d(z[l][o], a[l][o]);
          const dn = new Float64Array(nin);
          for (let o = 0; o < nout; o++) {
            const off = o * nin, g = d[o];
            if (g === 0) continue;
            if (!noParams) { gb[l][o] += g; for (let i = 0; i < nin; i++) gW[l][off + i] += g * inp[i]; }
            for (let i = 0; i < nin; i++) dn[i] += g * Wl[off + i];
          }
          d = dn;
        }
        return Array.from(d);
      },
      zero() { gW.forEach(g => g.fill(0)); gb.forEach(g => g.fill(0)); },
      params() { const p = []; for (let l = 0; l < L; l++) { p.push([W[l], gW[l]]); p.push([b[l], gb[l]]); } return p; },
      count: () => W.reduce((s, w) => s + w.length, 0) + b.reduce((s, v) => s + v.length, 0)
    };
    return net;
  }
  function adam(net, o) {
    o = o || {};
    const P = net.params(), m = P.map(([w]) => new Float64Array(w.length)), v = P.map(([w]) => new Float64Array(w.length));
    let t = 0;
    return {
      lr: o.lr || 1e-3, b1: o.b1 == null ? 0.9 : o.b1, b2: o.b2 == null ? 0.999 : o.b2, eps: 1e-8,
      get t() { return t; },
      // one step with the gradients in the net, divided by scale (the batch size); then zero them
      step(scale) {
        t++; const k = 1 / (scale || 1), c1 = 1 - Math.pow(this.b1, t), c2 = 1 - Math.pow(this.b2, t);
        P.forEach(([w, g], j) => { const mj = m[j], vj = v[j]; for (let i = 0; i < w.length; i++) { const gi = g[i] * k; mj[i] = this.b1 * mj[i] + (1 - this.b1) * gi; vj[i] = this.b2 * vj[i] + (1 - this.b2) * gi * gi; w[i] -= this.lr * (mj[i] / c1) / (Math.sqrt(vj[i] / c2) + this.eps); g[i] = 0; } });
      }
    };
  }

  /* ---------- generative adversarial network: G: z in R^2 -> x, D: x -> logit ---------- */
  const softplus = v => (v > 0 ? v + Math.log1p(Math.exp(-v)) : Math.log1p(Math.exp(v)));
  function gan(o) {
    o = o || {};
    const H = o.hidden || 32, G = mlp([2, H, H, 2], o.act || 'lrelu', (o.seed || 1) * 7 + 1), D = mlp([2, H, H, 1], o.act || 'lrelu', (o.seed || 1) * 7 + 2);
    const optG = adam(G, { lr: o.lrG || 1e-3, b1: 0.5 }), optD = adam(D, { lr: o.lrD || 1e-3, b1: 0.5 });
    const r = rng((o.seed || 1) * 7 + 3);
    const sig = M.sigmoid;
    const g = {
      G, D, optG, optD, loss: o.loss || 'ns', batch: o.batch || 64, it: 0, hist: [],
      gen: z => G.forward(z),
      d: x => sig(D.forward(x)[0]),
      // dLossG/dx at a generated point x, through D only (the arrow on a fake point is minus this)
      genGrad(x) {
        const a = D.forward(x)[0], p = sig(a), dl = g.loss === 'ns' ? p - 1 : -p;   // ns: -log D;  minimax: log(1 - D)
        return { logit: a, D: p, dLda: dl, grad: D.backward([dl], true), lossG: g.loss === 'ns' ? softplus(-a) : -softplus(a) };
      },
      // one discriminator step on a batch of real points and fresh fakes: minimize -log D(x) - log(1 - D(G(z)))
      dStep(X) {
        if (!X.length) return null;
        const B = g.batch; let L = 0, dr = 0, df = 0;
        for (let k = 0; k < B; k++) {
          const x = X[r.int(X.length)], a = D.forward(x)[0]; L += softplus(-a); dr += sig(a); D.backward([sig(a) - 1]);
          const f = G.forward([r.normal(), r.normal()]), af = D.forward(f)[0]; L += softplus(af); df += sig(af); D.backward([sig(af)]);
        }
        optD.step(B); g.it++;
        const s = { lossD: L / B, dReal: dr / B, dFake: df / B };
        g.last = Object.assign(g.last || {}, s); return s;
      },
      // one generator step: non-saturating -log D(G(z)) or minimax log(1 - D(G(z)))
      gStep() {
        const B = g.batch; let L = 0;
        for (let k = 0; k < B; k++) {
          const f = G.forward([r.normal(), r.normal()]), e = g.genGrad(f);
          L += e.lossG; G.backward(e.grad);
        }
        optG.step(B);
        const s = { lossG: L / B };
        g.last = Object.assign(g.last || {}, s); return s;
      },
      step(X, kD) { let s; for (let i = 0; i < (kD || 1); i++) s = g.dStep(X); const t = g.gStep(); g.hist.push({ it: g.it, lossD: s ? s.lossD : NaN, lossG: t.lossG, dReal: s ? s.dReal : NaN, dFake: s ? s.dFake : NaN }); if (g.hist.length > 4000) g.hist.splice(0, g.hist.length - 4000); return g.hist[g.hist.length - 1]; }
    };
    return g;
  }

  /* ---------- variational autoencoder: encoder x -> (mu, log sigma^2) in R^2, decoder z -> x ---------- */
  function vae(o) {
    o = o || {};
    const H = o.hidden || 32, E = mlp([2, H, H, 4], o.act || 'tanh', (o.seed || 1) * 11 + 1), Dn = mlp([2, H, H, 2], o.act || 'tanh', (o.seed || 1) * 11 + 2);
    const optE = adam(E, { lr: o.lr || 2e-3 }), optD = adam(Dn, { lr: o.lr || 2e-3 });
    const r = rng((o.seed || 1) * 11 + 3);
    const v = {
      E, Dn, optE, optD, beta: o.beta == null ? 1 : o.beta, sx: o.sx || 0.1, batch: o.batch || 64, it: 0, hist: [],
      encode(x) { const h = E.forward(x); return { mu: [h[0], h[1]], lv: [h[2], h[3]] }; },
      decode: z => Dn.forward(z),
      // the training loss of one point with a given eps (reparameterization z = mu + sigma * eps) and its gradients
      lossAt(x, eps, grads) {
        const h = E.forward(x), mu = [h[0], h[1]], lv = [h[2], h[3]], sd = lv.map(l => Math.exp(0.5 * l));
        const z = [mu[0] + sd[0] * eps[0], mu[1] + sd[1] * eps[1]], xh = Dn.forward(z);
        const s2 = v.sx * v.sx, rec = ((xh[0] - x[0]) ** 2 + (xh[1] - x[1]) ** 2) / (2 * s2);
        const kl = 0.5 * (mu[0] ** 2 + mu[1] ** 2 + Math.exp(lv[0]) + Math.exp(lv[1]) - 2 - lv[0] - lv[1]);
        const out = { mu, lv, sd, z, xh, rec, kl, loss: rec + v.beta * kl, elbo: -rec - Math.log(2 * Math.PI * s2) - kl };
        if (grads) {
          const dz = Dn.backward([(xh[0] - x[0]) / s2, (xh[1] - x[1]) / s2]);
          const dmu = [dz[0] + v.beta * mu[0], dz[1] + v.beta * mu[1]];
          const dlv = [0, 1].map(j => dz[j] * 0.5 * sd[j] * eps[j] + v.beta * 0.5 * (Math.exp(lv[j]) - 1));
          E.backward([dmu[0], dmu[1], dlv[0], dlv[1]]); out.dmu = dmu; out.dlv = dlv;
        }
        return out;
      },
      step(X) {
        if (!X.length) return null;
        const B = v.batch; let L = 0, R = 0, K = 0;
        for (let k = 0; k < B; k++) { const x = X[r.int(X.length)], e = v.lossAt(x, [r.normal(), r.normal()], true); L += e.loss; R += e.rec; K += e.kl; }
        optE.step(B); optD.step(B); v.it++;
        const s = { it: v.it, loss: L / B, rec: R / B, kl: K / B, elbo: -(R + K) / B - Math.log(2 * Math.PI * v.sx * v.sx) };
        v.hist.push(s); if (v.hist.length > 4000) v.hist.splice(0, v.hist.length - 4000);
        return s;
      }
    };
    return v;
  }

  /* ---------- diffusion: schedules ---------- */
  // linear: beta from 1e-4 to 0.02 at T = 1000, scaled by 1000 / T (so any T ends near pure noise);
  // cosine: alphabar(t) = f(t) / f(0), f(t) = cos^2(((t/T + s) / (1 + s)) * pi / 2), s = 0.008, beta capped at 0.999.
  // Arrays are indexed by t = 0..T with abar[0] = 1 (beta[0], alpha[0] unused).
  function schedule(T, kind) {
    const beta = new Array(T + 1).fill(0), alpha = new Array(T + 1).fill(1), abar = new Array(T + 1).fill(1);
    if (kind === 'cosine') {
      const s = 0.008, f = t => Math.cos(((t / T + s) / (1 + s)) * Math.PI / 2) ** 2;
      for (let t = 1; t <= T; t++) { beta[t] = Math.min(1 - f(t) / f(t - 1), 0.999); }
    } else {
      const k = 1000 / T, b0 = 1e-4 * k, b1 = 0.02 * k;
      for (let t = 1; t <= T; t++) beta[t] = Math.min(T === 1 ? b1 : b0 + (b1 - b0) * (t - 1) / (T - 1), 0.999);
    }
    for (let t = 1; t <= T; t++) { alpha[t] = 1 - beta[t]; abar[t] = abar[t - 1] * alpha[t]; }
    // posterior variance of q(x_{t-1} | x_t, x_0): beta~_t = (1 - abar_{t-1}) / (1 - abar_t) * beta_t
    const post = beta.map((b, t) => (t ? (1 - abar[t - 1]) / (1 - abar[t]) * b : 0));
    return { T, kind: kind || 'linear', beta, alpha, abar, post };
  }
  // the time steps the sampler visits: S + 1 roughly even integers from T down to 0
  function timesteps(T, S) {
    S = Math.max(1, Math.min(S, T)); const out = [];
    for (let i = S; i >= 0; i--) { const t = Math.round(i * T / S); if (!out.length || out[out.length - 1] !== t) out.push(t); }
    return out;
  }
  // forward noising: x_t = sqrt(abar) x0 + sqrt(1 - abar) eps
  const noisy = (x0, eps, ab) => [Math.sqrt(ab) * x0[0] + Math.sqrt(1 - ab) * eps[0], Math.sqrt(ab) * x0[1] + Math.sqrt(1 - ab) * eps[1]];

  /* ---------- score models ---------- */
  // the noised training set is a Gaussian mixture: p_t(x) = 1/N sum_i N(x; sqrt(abar) mu_i, s^2 I), s^2 = abar h^2 + 1 - abar
  // (h = 0: the exact oracle of the empirical data; h > 0: each training point blurred by a Gaussian of width h first)
  function mixScore(X, ab, h, x) {
    const q = Math.sqrt(ab), s2 = ab * h * h + (1 - ab), N = X.length;
    let mx = -Infinity, top = -1; const l = new Float64Array(N);
    for (let i = 0; i < N; i++) { const d0 = x[0] - q * X[i][0], d1 = x[1] - q * X[i][1]; l[i] = -(d0 * d0 + d1 * d1) / (2 * s2); if (l[i] > mx) { mx = l[i]; top = i; } }
    let Z = 0, m0 = 0, m1 = 0;
    for (let i = 0; i < N; i++) { const w = Math.exp(l[i] - mx); Z += w; m0 += w * X[i][0]; m1 += w * X[i][1]; }
    m0 /= Z; m1 /= Z;   // the weighted mean of the training points (the posterior mean of x0 given x_t, for h = 0)
    const score = [-(x[0] - q * m0) / s2, -(x[1] - q * m1) / s2];
    return { score, s2, mean0: [m0, m1], logp: mx + Math.log(Z) - Math.log(N) - Math.log(2 * Math.PI * s2), maxW: 1 / Z, top };
  }
  function mixLogDensity(X, ab, h, x) { return mixScore(X, ab, h, x).logp; }
  // the network's input: x_t and features of the noise level u = sqrt(1 - abar_t), so it works for any schedule
  const tFeat = ab => { const u = Math.sqrt(1 - ab), f = [u]; for (let k = 1; k <= 3; k++) f.push(Math.sin(k * Math.PI * u), Math.cos(k * Math.PI * u)); return f; };
  function epsNet(o) {
    o = o || {};
    const H = o.hidden || 64, net = mlp([2 + 7, H, H, 2], o.act || 'silu', (o.seed || 1) * 13 + 1), opt = adam(net, { lr: o.lr || 2e-3 }), r = rng((o.seed || 1) * 13 + 2);
    const e = {
      net, opt, batch: o.batch || 64, it: 0, hist: [],
      eps: (x, ab) => net.forward([x[0], x[1]].concat(tFeat(ab))),
      // one Adam step on || eps - eps_theta(sqrt(abar) x0 + sqrt(1 - abar) eps, t) ||^2 with t uniform in 1..T
      step(X, sch) {
        if (!X.length) return null;
        const B = e.batch; let L = 0;
        for (let k = 0; k < B; k++) {
          const x0 = X[r.int(X.length)], t = 1 + r.int(sch.T), ab = sch.abar[t], ep = [r.normal(), r.normal()], xt = noisy(x0, ep, ab);
          const p = e.eps(xt, ab), d0 = p[0] - ep[0], d1 = p[1] - ep[1];
          L += d0 * d0 + d1 * d1; net.backward([2 * d0, 2 * d1]);
        }
        opt.step(B); e.it++;
        const s = { it: e.it, loss: L / B }; e.hist.push(s); if (e.hist.length > 6000) e.hist.splice(0, e.hist.length - 6000);
        return s;
      }
    };
    return e;
  }
  // a score model: { eps(x, abar), score(x, abar) } with eps = -sqrt(1 - abar) score
  function scoreModel(kind, o) {
    if (kind === 'net') return { kind, eps: (x, ab) => o.net.eps(x, ab), score: (x, ab) => { const e = o.net.eps(x, ab), s = Math.sqrt(1 - ab); return [-e[0] / s, -e[1] / s]; } };
    const h = kind === 'smooth' ? o.h : 0;
    return { kind, h, eps: (x, ab) => { const s = mixScore(o.X, ab, h, x).score, k = Math.sqrt(1 - ab); return [-k * s[0], -k * s[1]]; }, score: (x, ab) => mixScore(o.X, ab, h, x).score };
  }

  /* ---------- samplers ---------- */
  // one reverse step from t to s < t (s = the next visited step). With skipped steps the update uses the
  // respaced alpha' = abar_t / abar_s and beta' = 1 - alpha'; when s = t - 1 these are the usual alpha_t, beta_t.
  // DDPM: x_s = (x_t - beta' / sqrt(1 - abar_t) eps) / sqrt(alpha') + sigma z, sigma^2 = (1 - abar_s) / (1 - abar_t) beta'
  // DDIM (eta = 0): x0^ = (x_t - sqrt(1 - abar_t) eps) / sqrt(abar_t), x_s = sqrt(abar_s) x0^ + sqrt(1 - abar_s) eps
  function stepCoef(sch, t, s) {
    const abT = sch.abar[t], abS = sch.abar[s], al = abT / abS, be = 1 - al;
    return { t, s, abT, abS, alpha: al, beta: be, c1: 1 / Math.sqrt(al), c2: be / Math.sqrt(1 - abT), sigma: Math.sqrt(Math.max(0, (1 - abS) / (1 - abT) * be)) };
  }
  function reverseStep(sampler, c, x, eps, z) {
    const x0 = [(x[0] - Math.sqrt(1 - c.abT) * eps[0]) / Math.sqrt(c.abT), (x[1] - Math.sqrt(1 - c.abT) * eps[1]) / Math.sqrt(c.abT)];
    if (sampler === 'ddim') return { x: [Math.sqrt(c.abS) * x0[0] + Math.sqrt(1 - c.abS) * eps[0], Math.sqrt(c.abS) * x0[1] + Math.sqrt(1 - c.abS) * eps[1]], x0 };
    return { x: [c.c1 * (x[0] - c.c2 * eps[0]) + c.sigma * z[0], c.c1 * (x[1] - c.c2 * eps[1]) + c.sigma * z[1]], x0 };
  }
  // run the sampler on N particles; stores every step: path[k][i] = particle i after k steps (path[0] = x_T),
  // and for each step k the eps used, the noise z drawn and the coefficients, so the Inspector can rebuild each step exactly
  function sample(o) {
    const sch = o.sch, ts = timesteps(sch.T, o.steps), r = rng(o.seed || 1), N = o.N;
    const xT = o.xT || Array.from({ length: N }, () => [r.normal(), r.normal()]);
    const rz = rng(o.zseed != null ? o.zseed : (o.seed || 1) * 101 + 5);   // the DDPM noise z has its own stream
    const path = [xT.map(p => p.slice())], eps = [], zs = [], x0s = [], coef = [];
    let cur = xT.map(p => p.slice());
    for (let k = 0; k + 1 < ts.length; k++) {
      const c = stepCoef(sch, ts[k], ts[k + 1]), E = [], Z = [], X0 = [], nxt = [];
      for (let i = 0; i < cur.length; i++) {
        const e = o.model.eps(cur[i], c.abT), z = [rz.normal(), rz.normal()], st = reverseStep(o.sampler, c, cur[i], e, z);
        E.push(e); Z.push(z); X0.push(st.x0); nxt.push(st.x);
      }
      eps.push(E); zs.push(Z); x0s.push(X0); coef.push(c); path.push(nxt); cur = nxt;
    }
    return { ts, path, eps, zs, x0s, coef, sampler: o.sampler, final: cur };
  }
  // DDIM run backwards (x_0 -> x_T): x_t = sqrt(abar_t) x0^(x_s) + sqrt(1 - abar_t) eps(x_s), eps evaluated at the previous point
  function ddimInvert(model, sch, steps, X0) {
    const ts = timesteps(sch.T, steps).reverse();
    let cur = X0.map(p => p.slice());
    for (let k = 0; k + 1 < ts.length; k++) {
      const s = ts[k], t = ts[k + 1], abS = sch.abar[s], abT = sch.abar[t];
      cur = cur.map(x => { const e = model.eps(x, abS), x0 = [(x[0] - Math.sqrt(1 - abS) * e[0]) / Math.sqrt(abS), (x[1] - Math.sqrt(1 - abS) * e[1]) / Math.sqrt(abS)]; return [Math.sqrt(abT) * x0[0] + Math.sqrt(1 - abT) * e[0], Math.sqrt(abT) * x0[1] + Math.sqrt(1 - abT) * e[1]]; });
    }
    return cur;
  }

  /* ---------- the explain modes: one step taken apart, two runs compared, a guessing game ---------- */
  // one reverse step written as a sum of three vectors: x_s = keep + remove + noise
  // DDPM: keep = c1 x_t, remove = -c1 c2 eps, noise = sigma z (mean = keep + remove);
  // DDIM: keep = sqrt(abar_s / abar_t) x_t, remove = (sqrt(1 - abar_s) - sqrt(abar_s (1 - abar_t) / abar_t)) eps, noise = 0.
  // post = the DDPM mean written as the posterior mean of q(x_s | x_t, x0^): a x0^ + b x_t
  function stepParts(sampler, c, x, eps, z) {
    const ddim = sampler === 'ddim';
    const k1 = ddim ? Math.sqrt(c.abS / c.abT) : c.c1, k2 = ddim ? Math.sqrt(1 - c.abS) - Math.sqrt(c.abS * (1 - c.abT) / c.abT) : -c.c1 * c.c2, s = ddim ? 0 : c.sigma;
    const keep = [k1 * x[0], k1 * x[1]], remove = [k2 * eps[0], k2 * eps[1]], noise = [s * z[0], s * z[1]];
    const mean = [keep[0] + remove[0], keep[1] + remove[1]], sum = [mean[0] + noise[0], mean[1] + noise[1]];
    const x0 = [(x[0] - Math.sqrt(1 - c.abT) * eps[0]) / Math.sqrt(c.abT), (x[1] - Math.sqrt(1 - c.abT) * eps[1]) / Math.sqrt(c.abT)];
    const post = { a: Math.sqrt(c.abS) * c.beta / (1 - c.abT), b: Math.sqrt(c.alpha) * (1 - c.abS) / (1 - c.abT) };
    return { k1, k2, sigma: s, keep, remove, noise, mean, sum, x0, post };
  }
  // forward noising written as a sum: x_t = signal + noise, signal = sqrt(abar) x0, noise = sqrt(1 - abar) eps
  function fwdParts(x0, eps, ab) {
    const a = Math.sqrt(ab), b = Math.sqrt(1 - ab), signal = [a * x0[0], a * x0[1]], noise = [b * eps[0], b * eps[1]];
    return { a, b, signal, noise, sum: [signal[0] + noise[0], signal[1] + noise[1]] };
  }
  // two runs from the same starting noise: the distance between the endpoints of each pair, its mean, and the share of pairs farther than thr apart
  function pairStats(PA, PB, thr) {
    const n = Math.min(PA.length, PB.length), d = [];
    for (let i = 0; i < n; i++) d.push(Math.hypot(PA[i][0] - PB[i][0], PA[i][1] - PB[i][1]));
    return { d, mean: n ? d.reduce((s, v) => s + v, 0) / n : NaN, far: n ? d.filter(v => v > thr).length / n : NaN, thr };
  }
  // a multiple-choice question: particle i ends at finals[i]; three decoys are the endpoints of other particles, each at least
  // minSep from the answer and from each other (the closest-to-that rule relaxes if the run has too few far-apart endpoints).
  // The order is shuffled by seed. Returns { opts: [[x, y] x 4], ids: [particle of each option], answer: index of the right one }.
  function guessOptions(finals, i, seed, minSep) {
    const r = rng(seed || 1), n = finals.length, picks = [i];
    const far = (j, sep) => picks.every(p => Math.hypot(finals[j][0] - finals[p][0], finals[j][1] - finals[p][1]) >= sep);
    const order = Array.from({ length: n }, (_, j) => j); for (let j = n - 1; j > 0; j--) { const q = r.int(j + 1); [order[j], order[q]] = [order[q], order[j]]; }
    for (let sep = minSep || 0.5; picks.length < Math.min(4, n) && sep > 1e-6; sep /= 2) for (const j of order) { if (picks.length >= 4) break; if (!picks.includes(j) && far(j, sep)) picks.push(j); }
    for (const j of order) { if (picks.length >= Math.min(4, n)) break; if (!picks.includes(j)) picks.push(j); }
    const slots = picks.map((p, k) => [r(), k]).sort((a, b) => a[0] - b[0]).map(s => picks[s[1]]);
    return { ids: slots, opts: slots.map(p => finals[p].slice()), answer: slots.indexOf(i) };
  }

  /* ---------- scenarios: ready-made cases for the bar above the lab (generative.js), its tutorial and the tests ----------
     set / variants[].set = settings of the lab, named as in its link, on top of SCN_DEF: t = shape, n = training points, m = method,
     K, h, lrd, lrg, kd, loss, beta, dn = its settings; T, S, sc, sm, bw, sp = diffusion (steps, sampling steps, schedule, score,
     smoothing, sampler); cmp = the right panel. E = training rounds or steps (0: nothing to train).
     main = the number under each version, bars = the measures drawn side by side, chart 'own' = open the method's own chart. */
  const NS = 300;   // new points per run
  const SCN_DEF = { t: 'ring', n: 300, seed: 1, m: 'diff', K: 8, h: 0.1, lrd: 0.001, lrg: 0.001, kd: 1, loss: 'ns', beta: 1, dn: 1, proc: 'rev', T: 50, S: 50, sc: 'cosine', sm: 'smooth', bw: 0.1, sp: 'ddpm', cmp: 'off' };
  const SCENARIOS = [
    { key: 'copy', name: 'Copy or blur?', color: 'orange', notes: '12.1', set: { t: 'smiley', m: 'kde' }, main: 'copies', bars: ['copies', 'off'],
      watch: 'Kernel density makes a new point by nudging a training point. The width h sets the size of the nudge. Watch the copies, and the face.',
      variants: [
        { key: 'tiny', name: 'Tiny nudge', set: { h: 0.01 }, see: 'The face is sharp, but about 4 in 10 new points are near copies: closer than 0.01 to a training point.' },
        { key: 'fair', name: 'Fair nudge', set: { h: 0.1 }, see: 'Few near copies, no more than fresh points of the true face have by chance. Eyes, mouth and outline are still there.' },
        { key: 'huge', name: 'Huge nudge', set: { h: 0.5 }, see: 'Almost no copies, but no face either. The new points lie far from the lines of the true shape.' }] },
    { key: 'clouds', name: 'How many clouds?', color: 'purple', notes: '12.1', set: { m: 'gmm' }, main: 'inside', bars: ['inside', 'E'],
      watch: 'A Gaussian mixture explains the points with K clouds, and draws new points from them. The ring has 8 groups. How many new points land in a group?',
      variants: [
        { key: 'one', name: 'One cloud', set: { K: 1 }, see: 'One cloud must cover the whole ring. Most new points land where the training data has nothing.' },
        { key: 'three', name: 'Three clouds', set: { K: 3 }, see: 'Each cloud has to cover several groups, so many new points fall into the gaps between them.' },
        { key: 'eight', name: 'Eight clouds', set: { K: 8 }, see: 'Enough clouds for every group, and with this start each group gets one. Nearly all new points land inside a group.' }] },
    { key: 'collapse', name: 'Mode collapse', color: 'rose', notes: '12.3', set: { m: 'gan' }, E: 1500, main: 'modes', bars: ['modes'], curve: true,
      watch: 'A generative adversarial network (GAN) can settle on a few kinds of points and forget the rest. Train, and count the groups the fakes reach.',
      variants: [
        { key: 'fast', name: 'Fast generator', set: { lrd: 0.00032, lrg: 0.0032 }, see: 'The generator learns ten times faster than the discriminator. After 1,500 rounds the fakes miss most of the 8 groups.' },
        { key: 'equal', name: 'Equal speed', set: { lrd: 0.001, lrg: 0.001 }, see: 'With equal learning rates the fakes spread out and reach more groups.' },
        { key: 'judge', name: 'Fast discriminator', set: { lrd: 0.002, lrg: 0.001 }, see: 'The discriminator learns twice as fast as the generator. After 1,500 rounds the fakes reach all 8 groups.' }] },
    { key: 'pull', name: 'How strong a pull?', color: 'green', notes: '12.2', set: { t: 'moons', m: 'vae' }, E: 1000, main: 'E', bars: ['E', 'miss'],
      watch: 'A variational autoencoder (VAE) pulls all codes toward the middle; β sets how hard. Train, and compare the new points and the copies.',
      variants: [
        { key: 'weak', name: 'Weak, β = 0.02', set: { beta: 0.02 }, see: 'The best copies, but the worst new points. The codes leave gaps, and a random code often falls into one.' },
        { key: 'mid', name: 'Balanced, β = 1', set: { beta: 1 }, see: 'The copies miss a little more, and the new points follow the moons much better.' },
        { key: 'strong', name: 'Strong, β = 10', set: { beta: 10 }, see: 'The codes crowd together, and the decoder can hardly tell the points apart. The copies miss by the most.' }] },
    { key: 'schedule', name: 'Fast or slow fade', color: 'teal', notes: '12.4', main: 'inside', bars: ['inside', 'E'], chart: 'own',
      watch: 'The noise schedule says how much of a point is left at each step t. The way back is short here: 5 steps. Which schedule copes better?',
      variants: [
        { key: 'lin5', name: 'Linear, 5 steps', set: { sc: 'linear', S: 5 }, see: 'Linear wipes out most of the shape early. Five big steps cannot bring it back: few particles reach a group.' },
        { key: 'cos5', name: 'Cosine, 5 steps', set: { sc: 'cosine', S: 5 }, see: 'Cosine keeps the shape visible longer. The same five steps now bring more than half of the particles into a group.' },
        { key: 'lin50', name: 'Linear, 50 steps', set: { sc: 'linear', S: 50 }, see: 'With 50 small steps the linear schedule works too. The schedule matters most when the steps are few.' }] },
    { key: 'steps', name: 'How many steps?', color: 'blue', notes: '12.4', main: 'inside', bars: ['inside', 'E'],
      watch: 'Diffusion cleans noise step by step, and every step runs the denoiser once more. How many steps are enough?',
      variants: [
        { key: 's1', name: '1 step', set: { S: 1 }, see: 'One jump lands on the average of all training points. Every particle ends in the empty middle.' },
        { key: 's5', name: '5 steps', set: { S: 5 }, see: 'The ring appears, but many particles stop between the groups.' },
        { key: 's10', name: '10 steps', set: { S: 10 }, see: 'Now about 9 in 10 particles reach a group.' },
        { key: 's50', name: '50 steps', set: { S: 50 }, see: 'Five times the work of 10 steps, and nearly the same result on this small problem.' }] },
    { key: 'fresh', name: 'Noise on the way', color: 'gold', notes: '12.4', set: { cmp: 'z' }, main: 'far', bars: ['far', 'len'],
      watch: 'The right panel repeats the run from the same start, with other random numbers on the way. Do the particles land in the same places?',
      variants: [
        { key: 'ddpm', name: 'New noise (DDPM)', set: { sp: 'ddpm' }, see: 'Every step adds a little new noise. The paths zigzag, and about 9 in 10 particles land somewhere else in the second run.' },
        { key: 'ddim', name: 'No noise (DDIM)', set: { sp: 'ddim' }, see: 'Nothing is added. The paths are short and smooth, and every particle lands in exactly the same place again.' }] },
    { key: 'heart', name: 'Learned by heart', color: 'slate', notes: '12.6', set: { n: 40 }, main: 'copies', bars: ['copies', 'inside'],
      watch: 'Only 40 training points. A model that knows them by heart looks perfect and makes little that is new. Watch the share of near copies.',
      variants: [
        { key: 'exact', name: 'Exact formula', set: { sm: 'oracle' }, see: 'The best denoiser for these 40 points leads many particles back to them: at least 1 in 5 is a near copy.' },
        { key: 'soft', name: 'Smoothed formula', set: { sm: 'smooth' }, see: 'Each training point is blurred a little first. Hardly any near copies, and the 8 groups are still clear.' },
        { key: 'net', name: 'Trained network', set: { sm: 'net' }, E: 2000, see: 'A small network after 2,000 training steps. Hardly any near copies, but more than half of its points still miss the groups.' }] },
    { key: 'methods', name: 'Four methods', color: 'orange', notes: '12.6', main: 'inside', bars: ['inside', 'E'],
      watch: 'Four methods learn the same ring. Compare their new points side by side. This is one easy shape in two dimensions, not a ranking.',
      variants: [
        { key: 'gmm', name: 'Mixture', set: { m: 'gmm' }, see: 'Eight clouds for eight groups. This shape is made for a Gaussian mixture.' },
        { key: 'gan', name: 'GAN', set: { m: 'gan', lrd: 0.002, lrg: 0.001 }, E: 1500, see: 'After 1,500 rounds the fakes reach the groups, but some still lie on the way from one group to the next.' },
        { key: 'vae', name: 'VAE', set: { m: 'vae' }, E: 1000, see: 'The decoder bends one smooth cloud of codes into a ring. It fills the gaps too: after 1,000 steps, less than half of its points lie inside a group.' },
        { key: 'diff', name: 'Diffusion', set: {}, see: 'Fifty small steps bring most particles into a group. The denoiser here is a formula, not a trained network.' }] }
  ];
  const scenario = key => SCENARIOS.find(s => s.key === key) || null;
  const scenarioSet = (s, i) => Object.assign({}, SCN_DEF, s.set, (s.variants[i] || s.variants[0]).set);
  const scenarioRounds = (s, i) => { const e = s.variants[i].E; return e != null ? e : s.E || 0; };

  // the points and the random numbers of a setting, seeded as in the lab
  const seeds = (set, x, z) => ({ seed: 31 * set.seed + 7 + 104729 * (x || 0), zseed: 977 * set.seed + 7919 * (z || 0) + 13 });
  function dataOf(set) {
    const s = +set.seed;
    return { X: target(set.t, +set.n, s), Xe: target(set.t, 400, 9000 + s), bank: noiseBank(NS, 1000 + s), bank2: noiseBank(NS, 2000 + s), dense: target(set.t, 3000, 6000 + s), sch: schedule(+set.T, set.sc) };
  }
  function gmmFit(X, K, seed) {   // EM to convergence, as the lab runs it
    let g = gmmInit(X, Math.min(K, X.length), seed), ll = gmmLogLik(X, g), it = 0;
    while (it < 400) { g = gmmStep(X, g, 1e-6); it++; const l = gmmLogLik(X, g), stop = Math.abs(l - ll) < 1e-7; ll = l; if (stop) break; }
    return { g, ll, it };
  }
  // the network of a setting, not trained yet (null: the method has none)
  function netOf(set) {
    if (set.m === 'gan') return gan({ seed: +set.seed, lrD: +set.lrd, lrG: +set.lrg, loss: set.loss });
    if (set.m === 'vae') return vae({ seed: +set.seed, beta: +set.beta });
    return set.m === 'diff' && set.sm === 'net' ? epsNet({ seed: +set.seed }) : null;
  }
  const trainOne = (set, D, net) => (set.m === 'gan' ? net.step(D.X, +set.kd) : set.m === 'vae' ? net.step(D.X) : net.step(D.X, D.sch));
  const rounds = (set, net) => (net ? (set.m === 'gan' ? net.optG.t : net.it) : 0);
  // the new points of a setting. o = { x, z }: how often new starting noise and new step noise were drawn
  function newPoints(set, D, net, o) {
    o = o || {};
    if (set.m === 'kde') return { G: kdeSample(D.X, +set.h, D.bank).map(s => s.x) };
    if (set.m === 'gmm') { const f = gmmFit(D.X, +set.K, +set.seed); return { G: gmmSample(f.g, D.bank).map(s => s.x), gmm: f }; }
    if (set.m === 'gan') return { G: D.bank.map(b => net.gen(b.z)) };
    if (set.m === 'vae') return { G: D.bank.map((b, i) => { const q = net.decode(b.z), e = D.bank2[i].z; return +set.dn ? [q[0] + net.sx * e[0], q[1] + net.sx * e[1]] : q; }) };
    const run = sample(Object.assign({ sch: D.sch, steps: +set.S, N: NS, sampler: set.sp, model: scoreModel(set.sm, { X: D.X, h: +set.bw, net }) }, seeds(set, o.x, o.z)));
    return { G: run.final, run };
  }
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  // how far a rebuilt training point lies from the original, on average (the code is the center of its cloud)
  const vaeMiss = (v, X) => mean(X.map(x => { const q = v.decode(v.encode(x).mu); return Math.hypot(q[0] - x[0], q[1] - x[1]); }));
  const pathLength = run => mean(run.final.map((_, i) => { let s = 0; for (let k = 1; k < run.path.length; k++) s += Math.hypot(run.path[k][i][0] - run.path[k - 1][i][0], run.path[k][i][1] - run.path[k - 1][i][1]); return s; }));
  // every measure of one run: E energy distance, copies, inside / modes (the ring), off = mean distance to the nearest of 3,000 points
  // of the true shape, miss (VAE), far / len (diffusion that runs twice), ll (mixture)
  function measure(set, D, net, o) {
    const p = newPoints(set, D, net, o), G = p.G, rm = set.t === 'ring' ? ringModes(G) : null;
    const r = { G, E: energy(G, D.Xe), copies: copies(G, D.X), off: mean(nearestDist(G, D.dense).map(q => q.d)), it: rounds(set, net) };
    if (rm) { r.inside = rm.quality; r.modes = rm.covered; }
    if (p.gmm) r.ll = p.gmm.ll;
    if (set.m === 'vae') r.miss = vaeMiss(net, D.X);
    if (set.cmp === 'z' && p.run) {
      const b = newPoints(set, D, net, { x: o && o.x, z: ((o && o.z) || 0) + 1 });
      r.far = pairStats(G, b.G, 0.25).far; r.len = pathLength(p.run); r.G2 = b.G; r.run = p.run; r.run2 = b.run;
    }
    return r;
  }
  // how the measures are named and written
  const pc = v => `${Math.round(100 * v)}%`;
  const MEASURES = {
    copies: { name: 'Near copies', unit: '%', show: pc, small: v => `${pc(v)} copies`, good: 'low' },
    inside: { name: 'New points inside a group', unit: '%', show: pc, small: v => `${pc(v)} inside`, good: 'high' },
    modes: { name: 'Groups reached', max: 8, show: v => String(v), small: v => `${v} of 8 groups`, good: 'high' },
    E: { name: 'Energy distance', show: v => v.toFixed(v < 0.1 ? 3 : 2), small: v => `energy ${v.toFixed(v < 0.1 ? 3 : 2)}`, good: 'low' },
    off: { name: 'Distance to the true shape', show: v => v.toFixed(2), small: v => `${v.toFixed(2)} from shape`, good: 'low' },
    miss: { name: 'Copies miss by', show: v => v.toFixed(2), small: v => `misses by ${v.toFixed(2)}`, good: 'low' },
    far: { name: 'Particles that land elsewhere', unit: '%', show: pc, small: v => `${pc(v)} elsewhere`, good: '' },
    len: { name: 'Length of a path', show: v => v.toFixed(1), small: v => `path ${v.toFixed(1)}`, good: '' }
  };
  // one version as a job: call step() until left is 0, then result(). track = groups reached every 50 rounds (GAN on the ring)
  const TRACK = 50, trackPoint = (D, net) => [net.optG.t, ringModes(D.bank.map(b => net.gen(b.z))).covered];
  function scenarioJob(s, i) {
    const set = scenarioSet(s, i), D = dataOf(set), net = netOf(set), track = [];
    const j = { set, D, net, track, left: scenarioRounds(s, i),
      step() { if (j.left <= 0) return false; trainOne(set, D, net); j.left--; if (s.curve && net.optG.t % TRACK === 0) track.push(trackPoint(D, net)); return j.left > 0; },
      result: () => Object.assign(measure(set, D, net), { net, track }) };
    return j;
  }
  function scenarioResult(s, i) { const j = scenarioJob(s, i); while (j.left > 0) j.step(); return j.result(); }
  // points as a short text and back: two base-36 digits per coordinate, 0.01 apart, from -6.48 to 6.47 (the tutorial keeps the
  // pictures of its long training runs in this form)
  const pack = P => P.map(p => [0, 1].map(j => Math.max(0, Math.min(1295, Math.round(100 * p[j]) + 648)).toString(36).padStart(2, '0')).join('')).join('');
  const unpack = s => Array.from({ length: s.length / 4 }, (_, i) => [0, 2].map(j => (parseInt(s.substr(4 * i + j, 2), 36) - 648) / 100));
  // the same measures for a fresh sample of the true shape: the yardstick
  const yardstick = set => { const D = dataOf(set), G = target(set.t, NS, 7000 + (+set.seed)), rm = set.t === 'ring' ? ringModes(G) : null; return { G, E: energy(G, D.Xe), copies: copies(G, D.X), off: mean(nearestDist(G, D.dense).map(q => q.d)), inside: rm ? rm.quality : NaN, modes: rm ? rm.covered : NaN }; };

  return { NS, SCN_DEF, SCENARIOS, scenario, scenarioSet, scenarioRounds, scenarioJob, scenarioResult, dataOf, gmmFit, netOf, trainOne, newPoints, measure, MEASURES, TRACK, trackPoint, yardstick, pack, unpack, vaeMiss, pathLength,
    TARGETS, RING_R, RING_S, ringCenters, target, energy, ringModes, nearestDist, copies, inv2, det2, chol2, logN2,
    gmmInit, gmmStep, gmmLogLik, gmmLogResp, gmmSample, gmmExplain, kdeSample, kdeLogDensity, kdeExplain, noiseBank,
    ACTS, mlp, adam, softplus, gan, vae, schedule, timesteps, noisy, mixScore, mixLogDensity, tFeat, epsNet, scoreModel,
    stepCoef, reverseStep, sample, ddimInvert, stepParts, fwdParts, pairStats, guessOptions };
});
