/* Playgrounds · Neural network designer, the Try step: a small trainer, built-in data and simple baselines (pure, no DOM).
   In node: require this file. In the browser: window.PGA.designernet. The designer turns a design into a list of steps:
     { op: 'dense', a, b, rep }           y = W x + bias, on each of rep positions
     { op: 'conv', a, b, h, w, kh, kw, s} channels first, padding = half the filter
     { op: 'pool' | 'mean' | 'last' | 'swap' | 'mix' | 'emb' | 'gru' | 'norm' | 'act' | 'drop', … }
   Everything follows PyTorch's conventions (batch normalization's running variance, the GRU's two biases, Adam and AdamW,
   weighted cross-entropy divides by the sum of the weights), so tools/check_designer_torch.py can compare outputs and
   gradients with PyTorch directly. One array holds a whole batch: example after example. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = node ? factory(require('./pgmath.js'), require('./vaegan-digits.js')) : factory(root.PGM, root.PG_DIGITS);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).designernet = A;
})(typeof window !== 'undefined' ? window : globalThis, function (M, DIGITS) {
  'use strict';
  const { rng } = M, F64 = n => new Float64Array(n), sig = z => 1 / (1 + Math.exp(-z)), softplus = z => (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)));
  const PATIENCE = 10, LEAK = 0.01;

  /* ================= layers: forward(x, B, train) → y, backward(gy) → gx ================= */
  const dot = (w, p, x, q, n) => { let s = 0, i = 0; for (const m = n - 3; i < m; i += 4) s += w[p + i] * x[q + i] + w[p + i + 1] * x[q + i + 1] + w[p + i + 2] * x[q + i + 2] + w[p + i + 3] * x[q + i + 3]; for (; i < n; i++) s += w[p + i] * x[q + i]; return s; };
  const param = n => ({ w: F64(n), g: F64(n) });
  function fill(p, kind, fanIn, fanOut, r) {
    const sd = kind === 'he' ? Math.sqrt(2 / fanIn) : 0.02, u = Math.sqrt(6 / (fanIn + fanOut));
    for (let i = 0; i < p.w.length; i++) p.w[i] = kind === 'zeros' ? 0 : kind === 'xavier' ? u * (2 * r() - 1) : sd * r.normal();
  }
  // the normal distribution function, for GELU
  const erf = x => { const t = 1 / (1 + 0.5 * Math.abs(x)), y = 1 - t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))); return x >= 0 ? y : -y; };
  const Phi = z => 0.5 * (1 + erf(z / Math.SQRT2)), phi = z => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
  const ACTS = {
    relu: [z => (z > 0 ? z : 0), z => (z > 0 ? 1 : 0)], leaky: [z => (z > 0 ? z : LEAK * z), z => (z > 0 ? 1 : LEAK)], tanh: [Math.tanh, z => 1 - Math.tanh(z) ** 2],
    sigmoid: [sig, z => sig(z) * (1 - sig(z))], gelu: [z => z * Phi(z), z => Phi(z) + z * phi(z)]
  };
  const OPS = {
    dense(o, ini, r) {
      const { a, b, rep } = o, W = param(a * b), c = param(b); fill(W, ini, a, b, r); let X, n;
      return { params: [W, c], out: b * rep,
        forward(x, B) { X = x; n = B * rep; const y = F64(n * b), w = W.w; for (let i = 0; i < n; i++) for (let j = 0; j < b; j++) y[i * b + j] = c.w[j] + dot(w, j * a, x, i * a, a); return y; },
        backward(g) { const gx = F64(n * a), w = W.w; for (let i = 0; i < n; i++) for (let j = 0; j < b; j++) { const v = g[i * b + j]; if (!v) continue; c.g[j] += v; const p = j * a, q = i * a; for (let k = 0; k < a; k++) { W.g[p + k] += v * X[q + k]; gx[q + k] += v * w[p + k]; } } return gx; } };
    },
    conv(o, ini, r) {   // every filter position becomes one row of a table; the rest is a dense layer on these rows
      const { a, b, h, w, kh, kw, s } = o, ph = kh >> 1, pw = kw >> 1, sh = h > 1 ? s : 1, H = Math.floor((h + 2 * ph - kh) / sh) + 1, Wd = Math.floor((w + 2 * pw - kw) / s) + 1, K = param(a * b * kh * kw), c = param(b), L = a * kh * kw, at = new Int32Array(H * Wd * L);
      fill(K, ini, L, b * kh * kw, r); let B, P;
      for (let y = 0, q = 0; y < H; y++) for (let x = 0; x < Wd; x++) for (let i = 0; i < a; i++) for (let u = 0; u < kh; u++) for (let v = 0; v < kw; v++, q++) { const yi = y * sh + u - ph, xi = x * s + v - pw; at[q] = yi < 0 || yi >= h || xi < 0 || xi >= w ? -1 : (i * h + yi) * w + xi; }
      const cells = H * Wd, one = a * h * w;
      return { params: [K, c], out: b * cells,
        forward(x, n) {
          B = n; P = F64(B * cells * L); const y = F64(B * b * cells), k = K.w;
          for (let q = 0; q < B; q++) for (let i = 0, p = q * cells * L; i < at.length; i++, p++) if (at[i] >= 0) P[p] = x[q * one + at[i]];
          for (let q = 0; q < B; q++) for (let z = 0; z < cells; z++) { const p = (q * cells + z) * L; for (let j = 0; j < b; j++) y[(q * b + j) * cells + z] = c.w[j] + dot(k, j * L, P, p, L); }
          return y;
        },
        backward(g) {
          const gx = F64(B * one), k = K.w, gk = K.g, row = F64(L);
          for (let q = 0; q < B; q++) for (let z = 0; z < cells; z++) {
            const p = (q * cells + z) * L; let any = false;
            for (let j = 0; j < b; j++) { const v = g[(q * b + j) * cells + z]; if (!v) continue; c.g[j] += v; if (!any) { row.fill(0); any = true; } const m = j * L; for (let i = 0; i < L; i++) { gk[m + i] += v * P[p + i]; row[i] += v * k[m + i]; } }
            if (any) for (let i = 0, t = z * L; i < L; i++, t++) if (at[t] >= 0) gx[q * one + at[t]] += row[i];
          }
          return gx;
        } };
    },
    pool(o) {
      const { c, h, w, kh, kw } = o, H = Math.floor(h / kh), W = Math.floor(w / kw); let at, nx;
      return { params: [], out: c * H * W,
        forward(x, B) { nx = x.length; const y = F64(B * c * H * W); at = new Int32Array(y.length); for (let n = 0, q = 0; n < B * c; n++) for (let i = 0; i < H; i++) for (let j = 0; j < W; j++, q++) { let best = -Infinity, bi = 0; for (let u = 0; u < kh; u++) for (let v = 0; v < kw; v++) { const p = (n * h + i * kh + u) * w + j * kw + v; if (x[p] > best) { best = x[p]; bi = p; } } y[q] = best; at[q] = bi; } return y; },
        backward(g) { const gx = F64(nx); for (let q = 0; q < g.length; q++) gx[at[q]] += g[q]; return gx; } };
    },
    mean(o) {
      const { ch, pos, first } = o, ix = (c, p) => (first ? c * pos + p : p * ch + c); let B;
      return { params: [], out: ch,
        forward(x, n) { B = n; const y = F64(B * ch); for (let i = 0; i < B; i++) for (let c = 0; c < ch; c++) { let s = 0; for (let p = 0; p < pos; p++) s += x[i * ch * pos + ix(c, p)]; y[i * ch + c] = s / pos; } return y; },
        backward(g) { const gx = F64(B * ch * pos); for (let i = 0; i < B; i++) for (let c = 0; c < ch; c++) for (let p = 0; p < pos; p++) gx[i * ch * pos + ix(c, p)] = g[i * ch + c] / pos; return gx; } };
    },
    last(o) {
      const { t, f } = o; let B;
      return { params: [], out: f, forward(x, n) { B = n; const y = F64(B * f); for (let i = 0; i < B; i++) for (let j = 0; j < f; j++) y[i * f + j] = x[i * t * f + (t - 1) * f + j]; return y; },
        backward(g) { const gx = F64(B * t * f); for (let i = 0; i < B; i++) for (let j = 0; j < f; j++) gx[i * t * f + (t - 1) * f + j] = g[i * f + j]; return gx; } };
    },
    swap(o) {   // r rows of c numbers → c rows of r numbers
      const { r, c } = o, go = (x, r, c) => { const n = r * c, y = F64(x.length); for (let q = 0; q < x.length; q += n) for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) y[q + j * r + i] = x[q + i * c + j]; return y; };
      return { params: [], out: r * c, forward: x => go(x, r, c), backward: g => go(g, c, r) };
    },
    mix(o) {   // each node takes the weighted mean of its neighbors and itself; the links come with the batch
      const { n, f } = o; let S, B; const go = x => { const y = F64(x.length); for (let q = 0; q < B; q++) { const A = S[q], z = q * n * f; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const v = A[i * n + j]; if (v) for (let k = 0; k < f; k++) y[z + i * f + k] += v * x[z + j * f + k]; } } return y; };
      return { params: [], out: n * f, forward(x, b, train, aux) { S = aux; B = b; return go(x); }, backward: go };   // the link matrix is symmetric
    },
    emb(o, ini, r) {
      const { v, f, t } = o, W = param(v * f); for (let i = 0; i < v * f; i++) W.w[i] = r.normal(); let X;
      return { params: [W], out: t * f, forward(x) { X = x; const y = F64(x.length * f); for (let i = 0; i < x.length; i++) for (let k = 0; k < f; k++) y[i * f + k] = W.w[x[i] * f + k]; return y; },
        backward(g) { for (let i = 0; i < X.length; i++) for (let k = 0; k < f; k++) W.g[X[i] * f + k] += g[i * f + k]; return null; } };
    },
    gru(o, ini, r) {   // weights stacked as PyTorch stacks them: reset, update, new content
      const { a, b: n, t } = o, U = param(3 * n * a), V = param(3 * n * n), bu = param(3 * n), bv = param(3 * n), lim = 1 / Math.sqrt(n);
      for (const p of [U, V, bu, bv]) for (let i = 0; i < p.w.length; i++) p.w[i] = lim * (2 * r() - 1);
      let X, B, H, R, Z, N, Q;   // Q: V_n h + b, before the reset gate
      return { params: [U, V, bu, bv], out: t * n,
        forward(x, m) {
          X = x; B = m; H = F64(B * (t + 1) * n); R = F64(B * t * n); Z = F64(B * t * n); N = F64(B * t * n); Q = F64(B * t * n); const y = F64(B * t * n);
          for (let q = 0; q < B; q++) for (let s = 0; s < t; s++) {
            const xi = (q * t + s) * a, h = (q * (t + 1) + s) * n, e = (q * t + s) * n;
            for (let j = 0; j < n; j++) {
              const m = n + j, l = 2 * n + j, v = bv.w[l] + dot(V.w, l * n, H, h, n);
              R[e + j] = sig(bu.w[j] + bv.w[j] + dot(U.w, j * a, x, xi, a) + dot(V.w, j * n, H, h, n)); Z[e + j] = sig(bu.w[m] + bv.w[m] + dot(U.w, m * a, x, xi, a) + dot(V.w, m * n, H, h, n));
              Q[e + j] = v; N[e + j] = Math.tanh(bu.w[l] + dot(U.w, l * a, x, xi, a) + R[e + j] * v);
              H[h + n + j] = (1 - Z[e + j]) * N[e + j] + Z[e + j] * H[h + j]; y[e + j] = H[h + n + j];
            }
          }
          return y;
        },
        backward(gy) {
          const gx = F64(B * t * a);
          for (let q = 0; q < B; q++) {
            let dh = F64(n);
            for (let s = t - 1; s >= 0; s--) {
              const xi = (q * t + s) * a, h = (q * (t + 1) + s) * n, e = (q * t + s) * n, prev = F64(n);
              for (let j = 0; j < n; j++) {
                const d = dh[j] + gy[e + j], z = Z[e + j], rr = R[e + j], nn = N[e + j], dn = d * (1 - z) * (1 - nn * nn), dz = d * (H[h + j] - nn) * z * (1 - z), dr = dn * Q[e + j] * rr * (1 - rr);
                prev[j] += d * z;
                for (let g = 0; g < 3; g++) {
                  const v = g === 0 ? dr : g === 1 ? dz : dn; if (!v) continue; const row = g * n + j, vv = g === 2 ? v * rr : v; bu.g[row] += v; bv.g[row] += vv;
                  for (let k = 0; k < a; k++) { U.g[row * a + k] += v * X[xi + k]; gx[xi + k] += v * U.w[row * a + k]; }
                  for (let k = 0; k < n; k++) { V.g[row * n + k] += vv * H[h + k]; prev[k] += vv * V.w[row * n + k]; }
                }
              }
              dh = prev;
            }
          }
          return gx;
        } };
    },
    norm(o) {   // batch normalization: one mean per channel over the batch; layer normalization: one per example (whole) or per position
      const { kind, ch, pos, first, whole } = o, G = param(ch), b = param(ch), eps = 1e-5, sz = ch * pos, bn = kind === 'bn', run = { mean: F64(ch), var: F64(ch).fill(1) };
      G.w.fill(1);
      const chan = Int32Array.from({ length: sz }, (_, k) => (first ? Math.floor(k / pos) : k % ch)), spot = Int32Array.from({ length: sz }, (_, k) => (first ? k % pos : Math.floor(k / ch)));
      let B, xh, sd, tr, each;   // each: how many numbers share one mean
      const group = (q, k) => (bn ? chan[k] : whole ? q : q * pos + spot[k]);
      return { params: [G, b], out: sz, run: bn ? run : null,
        forward(x, n, train) {
          B = n; tr = train || !bn; const N = bn ? ch : whole ? B : B * pos, m = F64(N), v = F64(N), y = F64(x.length); each = x.length / N; xh = F64(x.length); sd = F64(N);
          if (tr) {
            for (let q = 0, i = 0; q < B; q++) for (let k = 0; k < sz; k++, i++) m[group(q, k)] += x[i]; for (let g = 0; g < N; g++) m[g] /= each;
            for (let q = 0, i = 0; q < B; q++) for (let k = 0; k < sz; k++, i++) { const g = group(q, k), e = x[i] - m[g]; v[g] += e * e; } for (let g = 0; g < N; g++) v[g] /= each;
            if (bn) for (let g = 0; g < N; g++) { run.mean[g] += 0.1 * (m[g] - run.mean[g]); run.var[g] += 0.1 * (v[g] * each / Math.max(1, each - 1) - run.var[g]); }
          } else { m.set(run.mean); v.set(run.var); }
          for (let g = 0; g < N; g++) sd[g] = Math.sqrt(v[g] + eps);
          for (let q = 0, i = 0; q < B; q++) for (let k = 0; k < sz; k++, i++) { const g = group(q, k), c = chan[k]; xh[i] = (x[i] - m[g]) / sd[g]; y[i] = G.w[c] * xh[i] + b.w[c]; }
          return y;
        },
        backward(g0) {
          const N = sd.length, gx = F64(g0.length), a = F64(N), e = F64(N);
          for (let q = 0, i = 0; q < B; q++) for (let k = 0; k < sz; k++, i++) { const g = group(q, k), c = chan[k], h = g0[i] * G.w[c]; G.g[c] += g0[i] * xh[i]; b.g[c] += g0[i]; gx[i] = h; a[g] += h; e[g] += h * xh[i]; }
          for (let q = 0, i = 0; q < B; q++) for (let k = 0; k < sz; k++, i++) { const g = group(q, k); gx[i] = (tr ? gx[i] - a[g] / each - xh[i] * e[g] / each : gx[i]) / sd[g]; }
          return gx;
        } };
    },
    act(o) { const [f, df] = ACTS[o.kind]; let X; return { params: [], forward(x) { X = x; return x.map(f); }, backward(g) { const y = F64(g.length); for (let i = 0; i < g.length; i++) y[i] = g[i] * df(X[i]); return y; } }; },
    drop(o, ini, r) { let K; return { params: [], forward(x, B, train) { K = null; if (!train || !o.p) return x; K = F64(x.length); const y = F64(x.length); for (let i = 0; i < x.length; i++) { K[i] = r() < o.p ? 0 : 1 / (1 - o.p); y[i] = x[i] * K[i]; } return y; }, backward(g) { return K ? g.map((v, i) => v * K[i]) : g; } }; }
  };
  function build(steps, ini, seed) {
    const r = rng(seed), layers = steps.map(s => OPS[s.op](s, ini, r)), params = layers.flatMap(l => l.params);
    return { layers, params, count: params.reduce((s, p) => s + p.w.length, 0),
      forward(x, B, train, aux) { for (const l of layers) x = l.forward(x, B, train, aux); return x; },
      backward(g) { for (let i = layers.length - 1; i >= 0 && g; i--) g = layers[i].backward(g); },
      zero() { for (const p of params) p.g.fill(0); },
      save: () => params.map(p => p.w.slice()).concat(layers.filter(l => l.run).flatMap(l => [l.run.mean.slice(), l.run.var.slice()])),
      load(s) { params.forEach((p, i) => p.w.set(s[i])); let k = params.length; layers.filter(l => l.run).forEach(l => { l.run.mean.set(s[k++]); l.run.var.set(s[k++]); }); } };
  }

  /* ================= losses on the raw scores z, U per example ================= */
  function lossOf(kind, z, y, U, cw) {
    const B = z.length / U, g = F64(z.length); let L = 0;
    if (kind === 'ce') {
      let W = 0; for (let i = 0; i < B; i++) W += cw ? cw[y[i]] : 1;
      for (let i = 0; i < B; i++) { let m = -Infinity, s = 0; for (let j = 0; j < U; j++) m = Math.max(m, z[i * U + j]); for (let j = 0; j < U; j++) s += Math.exp(z[i * U + j] - m); const w = (cw ? cw[y[i]] : 1) / W; for (let j = 0; j < U; j++) g[i * U + j] = w * (Math.exp(z[i * U + j] - m) / s - (j === y[i] ? 1 : 0)); L += w * (Math.log(s) + m - z[i * U + y[i]]); }
    } else for (let i = 0; i < z.length; i++) {
      const t = U === 1 ? y[i] : y[Math.floor(i / U)][i % U], n = z.length, e = z[i] - t;
      if (kind === 'bce') { const pw = cw ? cw[1] / cw[0] : 1; L += (pw * t * softplus(-z[i]) + (1 - t) * softplus(z[i])) / n; g[i] = ((1 - t) * sig(z[i]) - pw * t * (1 - sig(z[i]))) / n; }
      else if (kind === 'mse') { L += e * e / n; g[i] = 2 * e / n; } else if (kind === 'mae') { L += Math.abs(e) / n; g[i] = Math.sign(e) / n; } else { const a = Math.abs(e); L += (a <= 1 ? 0.5 * e * e : a - 0.5) / n; g[i] = (a <= 1 ? e : Math.sign(e)) / n; }
    }
    return { L, g };
  }
  function optimizer(params, kind, wd) {
    const m = params.map(p => F64(p.w.length)), v = params.map(p => F64(p.w.length)); let t = 0;
    return lr => {
      t++; const c1 = 1 - 0.9 ** t, c2 = 1 - 0.999 ** t;
      params.forEach((p, q) => { const { w, g } = p, a = m[q], b = v[q]; for (let i = 0; i < w.length; i++) {
        let d = g[i];
        if (kind === 'adam' || kind === 'adamw') { if (wd) { if (kind === 'adamw') w[i] -= lr * wd * w[i]; else d += wd * w[i]; } a[i] = 0.9 * a[i] + 0.1 * d; b[i] = 0.999 * b[i] + 0.001 * d * d; w[i] -= lr * (a[i] / c1) / (Math.sqrt(b[i] / c2) + 1e-8); }
        else { if (wd) d += wd * w[i]; if (kind === 'mom') { a[i] = 0.9 * a[i] + d; d = a[i]; } w[i] -= lr * d; }
      } });
    };
  }
  // the learning rate of epoch e (from 0) of E, as the generated PyTorch code sets it
  function lrAt(sd, lr, e, E) {
    if (sd === 'cosine') return lr * (1 + Math.cos(Math.PI * e / E)) / 2;
    if (sd === 'warm') { const w = Math.max(1, Math.round(E / 20)); return e < w ? lr * (0.1 + 0.9 * e / w) : lr * (1 + Math.cos(Math.PI * (e - w) / (E - w))) / 2; }
    return lr;
  }

  /* ================= training ================= */
  // o: { steps, data (from makeData), d: the design, seed }
  function trainer(o) {
    const { data: D, d } = o, seed = o.seed || 1, net = build(o.steps, d.ini, seed * 7 + 1), step = optimizer(net.params, d.op, d.wd), r = rng(seed * 7 + 2), U = D.U ? D.U(d) : 1, nx = D.X[0].length, tr = D.train;
    const cw = d.cw && D.K ? (() => { const n = new Array(D.K).fill(0); tr.forEach(i => n[D.y[i]]++); return n.map(v => tr.length / (D.K * v)); })() : null;
    const T = { net, epoch: 0, it: 0, hist: [], best: Infinity, bestEpoch: 0, done: false, diverged: false, lr: d.lr, perEpoch: Math.ceil(tr.length / d.bs), cw };
    const X0 = net.count, target = i => (D.mu != null ? (Array.isArray(D.y[i]) || D.y[i].length ? Array.from(D.y[i], v => (v - D.mu) / D.sd) : (D.y[i] - D.mu) / D.sd) : D.y[i]);
    const gather = (ids, change) => {
      const x = new (D.ids ? Int32Array : Float64Array)(ids.length * nx);
      ids.forEach((i, q) => { if (change && D.side) { const s = D.side, dy = r.int(3) - 1, dx = r.int(3) - 1; for (let a = 0; a < s; a++) for (let b = 0; b < s; b++) { const u = a - dy, v = b - dx; x[q * nx + a * s + b] = u >= 0 && v >= 0 && u < s && v < s ? D.X[i][u * s + v] : 0; } } else x.set(D.X[i], q * nx); });
      return { x, y: ids.map(target), aux: D.links ? ids.map(i => D.links[i]) : null };
    };
    T.scores = ids => { const out = F64(ids.length * U); for (let q = 0; q < ids.length; q += 100) { const b = ids.slice(q, q + 100), g = gather(b); out.set(net.forward(g.x, b.length, false, g.aux), q * U); } return out; };
    T.lossOn = ids => lossOf(d.lo, T.scores(ids), ids.map(target), U, cw).L;
    const some = tr.slice(0, 400);
    const note = () => { const a = T.lossOn(some), b = T.lossOn(D.val); T.hist.push({ e: T.epoch, train: a, val: b, lr: T.lr }); if (!isFinite(a) || !isFinite(b)) { T.diverged = T.done = true; return; } if (b < T.best) { T.best = b; T.bestEpoch = T.epoch; keep = net.save(); } };
    let keep = net.save(), order = [], at = 0, bad = 0, plat = Infinity, scale = 1;
    note();
    T.step = () => {
      if (T.done) return false;
      if (at === 0) order = r.shuffle ? r.shuffle(tr.slice()) : shuffle(tr.slice(), r);
      T.lr = scale * lrAt(d.sd, d.lr, T.epoch, d.ep);
      const ids = order.slice(at, at + d.bs), g = gather(ids, d.aug); at += d.bs;
      net.zero(); const z = net.forward(g.x, ids.length, true, g.aux), l = lossOf(d.lo, z, g.y, U, cw); net.backward(l.g); step(T.lr); T.it++;
      if (at >= tr.length) {
        at = 0; T.epoch++; note(); if (T.done) return false;
        const v = T.hist[T.hist.length - 1].val;
        if (d.sd === 'plateau') { if (v < plat * (1 - 1e-4)) { plat = v; bad = 0; } else if (++bad > 5) { scale *= 0.5; bad = 0; } }
        if (T.epoch >= d.ep || (d.es && T.epoch - T.bestEpoch >= PATIENCE)) { T.done = true; T.stopped = T.epoch < d.ep; T.last = T.lossOn(D.test); net.load(keep); return false; }
      }
      return true;
    };
    T.params = X0;
    // predictions on the test part: probabilities, or numbers in their own units. While training: the weights as they are now
    T.predict = ids => { const z = T.scores(ids); if (D.K) return ids.map((_, i) => (U === 1 ? [1 - sig(z[i]), sig(z[i])] : soft(z.slice(i * U, i * U + U)))); return ids.map((_, i) => (U === 1 ? z[i] * D.sd + D.mu : Array.from(z.slice(i * U, i * U + U), v => v * D.sd + D.mu))); };
    T.test = () => score(D, T.predict(D.test), D.test);
    return T;
  }
  const soft = z => { const m = Math.max(...z), e = Array.from(z, v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
  function shuffle(a, r) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  function run(o) { const T = trainer(o); while (T.step()); return T; }

  /* ================= scores ================= */
  // average precision: the mean of the precision at each hit, from the highest score down (ties share a step)
  function avgPrecision(p, y) {
    const o = p.map((_, i) => i).sort((a, b) => p[b] - p[a]), P = y.reduce((s, v) => s + v, 0); let tp = 0, seen = 0, ap = 0;
    for (let i = 0; i < o.length;) { let j = i, t = 0; while (j < o.length && p[o[j]] === p[o[i]]) t += y[o[j++]]; tp += t; seen = j; ap += (t / P) * (tp / seen); i = j; }
    return ap;
  }
  function score(D, P, ids) {
    const n = ids.length;
    if (!D.K) { let s = 0, a = 0, m = 0; ids.forEach((i, q) => { const t = [].concat(Array.from(D.y[i].length ? D.y[i] : [D.y[i]])), p = [].concat(P[q]); t.forEach((v, k) => { s += (p[k] - v) ** 2; a += Math.abs(p[k] - v); m++; }); }); return { rmse: Math.sqrt(s / m), mae: a / m, n }; }
    const pick = P.map(p => (D.K === 2 ? (p[1] > 0.5 ? 1 : 0) : M.argmax(p))), y = ids.map(i => D.y[i]), out = { acc: pick.filter((v, q) => v === y[q]).length / n, n }, f = [];
    for (let c = 0; c < D.K; c++) { const tp = pick.filter((v, q) => v === c && y[q] === c).length, fp = pick.filter((v, q) => v === c && y[q] !== c).length, fn = y.filter((v, q) => v === c && pick[q] !== c).length; f.push(tp ? 2 * tp / (2 * tp + fp + fn) : 0); if (c === 1 && D.K === 2) Object.assign(out, { recall: tp / (tp + fn), precision: tp + fp ? tp / (tp + fp) : 0, alarms: tp + fp, found: tp, total: tp + fn, ap: avgPrecision(P.map(p => p[1]), y) }); }
    out.f1 = f.reduce((a, b) => a + b, 0) / D.K;
    return out;
  }

  /* ================= built-in data ================= */
  const parts = (n, r) => { const o = shuffle(Array.from({ length: n }, (_, i) => i), r), a = Math.round(0.7 * n), b = Math.round(0.85 * n); return [o.slice(0, a), o.slice(a, b), o.slice(b)]; };
  const byOrder = (n, a, b) => [Array.from({ length: a }, (_, i) => i), Array.from({ length: b }, (_, i) => a + i), Array.from({ length: n - a - b }, (_, i) => a + b + i)];
  // mean 0 and spread 1 for each of f columns, from the training part only
  function standardize(X, tr, f) { const m = F64(f), s = F64(f); let n = 0; for (const i of tr) for (let k = 0; k < X[i].length; k++) m[k % f] += X[i][k]; n = tr.length * X[0].length / f; for (let k = 0; k < f; k++) m[k] /= n; for (const i of tr) for (let k = 0; k < X[i].length; k++) s[k % f] += (X[i][k] - m[k % f]) ** 2; for (let k = 0; k < f; k++) s[k] = Math.sqrt(s[k] / n) || 1; return X.map(x => Float64Array.from(x, (v, k) => (v - m[k % f]) / s[k % f])); }
  const target = D => { const v = D.train.flatMap(i => Array.from(D.y[i].length ? D.y[i] : [D.y[i]])); D.mu = v.reduce((a, b) => a + b, 0) / v.length; D.sd = Math.sqrt(v.reduce((s, x) => s + (x - D.mu) ** 2, 0) / v.length); return D; };
  const nTr = n => Math.round(0.7 * n), nVal = n => Math.round(0.15 * n), BIG = 2000;   // made-up data get a large test part, so scores are steady
  function houses(n, seed) {
    const r = rng(seed * 101 + 1), N = nTr(n) + nVal(n) + BIG, X = [], y = [];
    for (let i = 0; i < N; i++) {
      const area = 60 + 140 * r(), rooms = Math.max(1, Math.round(area / 32 + r.normal() * 0.8)), age = 80 * r(), km = 1 + 24 * r(), garden = r() < 0.4 ? 0 : 400 * r(), state = 1 + Math.floor(5 * r()), school = 10 * r(), noise = 40 + 35 * r();
      X.push([area, rooms, age, km, garden, state, school, noise]);
      y.push(60 + 1.5 * area * (1 + 0.6 * Math.exp(-km / 6)) + 6 * rooms - 0.6 * age + (age > 60 ? 25 : 0) + 0.08 * garden + 12 * state + 4 * school - 0.7 * (noise - 40) + 22 * r.normal());
    }
    const [a, b, c] = byOrder(N, nTr(n), nVal(n)); return target({ X: standardize(X, a, 8), raw: X, y, train: a, val: b, test: c });
  }
  function fraud(n, seed) {
    const r = rng(seed * 103 + 2), N = nTr(n) + nVal(n) + 4000, X = [], y = [];
    for (let i = 0; i < N; i++) {
      const f = i % 50 === 7 ? 1 : 0, way = r();   // 2% frauds of two kinds: large and far away, or many small ones at night
      const z = () => r.normal();
      X.push(f ? (way < 0.5 ? [2.0 + 0.8 * z(), 1.8 + 0.9 * z(), z(), 0.5 + z(), z(), z(), 0.8 + z(), z()] : [-0.8 + 0.6 * z(), z(), 1.9 + 0.7 * z(), 1.6 + 0.9 * z(), z(), 0.8 + z(), z(), z()]) : Array.from({ length: 8 }, z)); y.push(f);
    }
    const [a, b, c] = byOrder(N, nTr(n), nVal(n)); return { X: standardize(X, a, 8), y, K: 2, U: d => (d.ou === 'softmax' ? 2 : 1), train: a, val: b, test: c };
  }
  function csv(text, label) { const L = text.trim().split(/\r?\n/).slice(1).map(s => s.split(',')), names = [...new Set(L.map(v => v[label]))]; return { X: L.map(v => Float64Array.from(v.filter((_, i) => i !== label), Number)), y: L.map(v => names.indexOf(v[label])), names }; }
  const TEXT = {};   // the real tables, once their files are loaded
  function table(id, seed, f, K, first) { const t = csv(TEXT[id], f); if (first && t.names[0] !== first) t.y = t.y.map(v => 1 - v); const [a, b, c] = parts(t.X.length, rng(seed * 107 + 3)); return { X: standardize(t.X, a, f), y: t.y, K, U: d => (K === 2 && d.ou !== 'softmax' ? 1 : K), train: a, val: b, test: c }; }
  function digits(n, seed, only) {
    const X = [], y = [], take = (s, i) => { const c = +s.y[i]; if (only && !only.includes(c)) return; X.push(DIGITS.image(s, i)); y.push(only ? only.indexOf(c) : c); };
    for (let i = 0; i < DIGITS.train.n; i++) take(DIGITS.train, i); const m = Math.min(n, X.length), m0 = X.length; for (let i = 0; i < DIGITS.test.n; i++) take(DIGITS.test, i);
    const o = shuffle(Array.from({ length: m0 }, (_, i) => i), rng(seed * 109 + 4)), a = nTr(m), b = nVal(m), rest = o.slice(a + b);
    return { X, y, side: 8, K: only ? 2 : 10, U: d => (only && d.ou !== 'softmax' ? 1 : only ? 2 : 10), train: o.slice(0, a), val: o.slice(a, a + b), test: rest.concat(Array.from({ length: X.length - m0 }, (_, i) => m0 + i)) };
  }
  // words: 25 that spam likes, 25 that friends like, 50 that everyone uses; word 0 is "unknown"
  const WORDS = ['?'].concat('free win prize cash click offer urgent winner claim bonus credit loan deal cheap limited account verify password reward guarantee money discount subscribe exclusive refund'.split(' '), 'lunch meeting homework tomorrow thanks mom class project coffee train dinner weekend notes book birthday library lab game photo music call late home friend team'.split(' '), 'the a to you your i we is it on in for and of my me at this that be will can have get now today please just so with from are do not if or up out here new time one see go back all day week send need let know'.split(' '));
  function spam(n, seed) {
    const r = rng(seed * 113 + 5), N = nTr(n) + nVal(n) + BIG, X = [], y = [];
    for (let i = 0; i < N; i++) { const s = i % 2; y.push(s); X.push(Int32Array.from({ length: 20 }, () => { const u = r(); return u < 0.02 ? 0 : u < 0.17 ? (s ? 1 : 26) + r.int(25) : u < 0.21 ? (s ? 26 : 1) + r.int(25) : 51 + r.int(WORDS.length - 51); })); }
    const [a, b, c] = byOrder(N, nTr(n), nVal(n)); return { X, y, ids: true, V: WORDS.length, K: 2, U: d => (d.ou === 'softmax' ? 2 : 1), train: a, val: b, test: c };
  }
  // three signals, 32 moments. A push shows first in one signal and 5 moments later in another: which one comes first tells the kind
  function motion(n, seed, K) {
    const r = rng(seed * 127 + 6), N = nTr(n) + nVal(n) + BIG, X = [], y = [], bump = u => (Math.abs(u) < 3 ? Math.cos(Math.PI * u / 6) ** 2 : 0);
    for (let i = 0; i < N; i++) { const c = i % K, t0 = 4 + Math.floor(18 * r()), x = F64(96), lag = [[0, 5], [5, 0], [2, 2]][c]; for (let t = 0; t < 32; t++) { x[t * 3] = 2 * bump(t - t0 - lag[0]) + 0.45 * r.normal(); x[t * 3 + 1] = 2 * bump(t - t0 - lag[1]) + 0.45 * r.normal(); x[t * 3 + 2] = 0.45 * r.normal() + 0.5 * Math.sin(t / 3 + i); } X.push(x); y.push(c); }
    const [a, b, c] = byOrder(N, nTr(n), nVal(n)); return { X: standardize(X, a, 3), y, K, T: 32, C: 3, U: d => (K === 2 && d.ou !== 'softmax' ? 1 : K), train: a, val: b, test: c };
  }
  // the daily demand of 40 shops, with a season of 12 steps; train on the first part of the time, test on the last
  function demand(n, seed, H) {
    const r = rng(seed * 131 + 7), shops = 40, T = 32, len = Math.ceil(n / shops) + 60, X = [], y = [], a = [], b = [], c = [];
    for (let s = 0; s < shops; s++) {
      const lev = 60 + 60 * r(), amp = 8 + 18 * r(), ph = 12 * r(), v = []; let e = 0;
      for (let t = 0; t < len + T + H + 60; t++) { e = 0.75 * e + 4 * r.normal(); v.push(lev + amp * Math.sin(2 * Math.PI * (t + ph) / 12) + 0.35 * amp * Math.cos(4 * Math.PI * (t + ph) / 12) + e); }
      const W = v.length - T - H, c1 = Math.round(0.55 * W), c2 = Math.round(0.68 * W);
      for (let t = 0; t < W; t++) { const to = t < c1 - T - H ? a : t >= c1 && t < c2 - T - H ? b : t >= c2 ? c : null; if (!to) continue; to.push(X.length); X.push(Float64Array.from(v.slice(t, t + T))); y.push(H === 1 ? v[t + T] : v.slice(t + T, t + T + H)); }
    }
    const raw = X.map(x => x.slice()), tr = shuffle(a, r).slice(0, nTr(n)), va = b.length ? shuffle(b, r).slice(0, Math.max(40, nVal(n))) : a.slice(nTr(n), nTr(n) + 40);
    return target({ X: standardize(X, tr, 1), raw, y, T, C: 1, H, U: () => H, train: tr, val: va, test: shuffle(c, r).slice(0, BIG) });
  }
  // made-up molecules: 12 atoms of 4 kinds on a random tree with two extra links. Does a nitrogen (2) sit next to an oxygen (1)?
  function molecules(n, seed, count) {
    const r = rng(seed * 137 + 8), N = nTr(n) + nVal(n) + BIG, X = [], y = [], links = [], raw = [];
    while (X.length < N) {
      const kind = Array(12).fill(0); let nO = 1 + r.int(3), nN = 1 + r.int(3); while (nO) { const i = r.int(12); if (!kind[i]) { kind[i] = 1; nO--; } } while (nN) { const i = r.int(12); if (!kind[i]) { kind[i] = 2; nN--; } } for (let i = 0; i < 12; i++) if (!kind[i] && r() < 0.35) kind[i] = 3;
      const E = new Set(); for (let i = 1; i < 12; i++) E.add(Math.max(0, i - 1 - r.int(3)) * 12 + i); for (let q = 0; q < 2; q++) { const i = r.int(12), j = r.int(12); if (i !== j) E.add(Math.min(i, j) * 12 + Math.max(i, j)); }
      const ed = [...E].map(e => [Math.floor(e / 12), e % 12]), k = ed.filter(([i, j]) => kind[i] * kind[j] === 2 && kind[i] + kind[j] === 3).length;
      if (!count && (k > 0 ? 1 : 0) !== X.length % 2) continue;   // half yes, half no
      const A = F64(144), g = F64(12).fill(1); ed.forEach(([i, j]) => { A[i * 12 + j] = A[j * 12 + i] = 1; g[i]++; g[j]++; }); for (let i = 0; i < 12; i++) A[i * 13] = 1; for (let i = 0; i < 12; i++) for (let j = 0; j < 12; j++) A[i * 12 + j] /= Math.sqrt(g[i] * g[j]);
      const x = F64(48); kind.forEach((v, i) => (x[i * 4 + v] = 1)); X.push(x); y.push(count ? k : k > 0 ? 1 : 0); links.push(A); raw.push({ kind, ed });
    }
    const [a, b, c] = byOrder(N, nTr(n), nVal(n)), D = { X, y, links, raw, nodes: 12, train: a, val: b, test: c }; return count ? target(D) : Object.assign(D, { K: 2, U: d => (d.ou === 'softmax' ? 2 : 1) });
  }
  const CC = 'UCI Machine Learning Repository, CC BY 4.0';
  const DATA = {
    houses: { name: 'made-up house prices', about: '8 columns: area, rooms, age, distance, garden, condition, school and noise. The price is in thousands.', sizes: { d: 8 }, max: 3000, unit: 'thousand', make: houses, trees: 1 },
    fraud: { name: 'made-up payments', about: '8 columns. 1 payment in 50 is a fraud, of two different kinds.', sizes: { d: 8 }, max: 3000, make: fraud, trees: 1, yes: 'fraud' },
    tumors: { name: 'breast tumors (real data)', about: '569 tumors with 30 measurements each: malignant or benign?', sizes: { d: 30 }, max: 569, file: 'data/samples/breast-cancer.csv', cite: 'Wolberg et al. (1993), Breast Cancer Wisconsin (Diagnostic), ' + CC, make: (n, s) => table('tumors', s, 30, 2, 'benign'), trees: 1, yes: 'malignant' },
    wine: { name: 'wines (real data)', about: '178 wines with 13 measurements each: which of 3 growers?', sizes: { d: 13, k: 3 }, max: 178, file: 'data/samples/wine.csv', cite: 'Aeberhard and Forina (1992), Wine, ' + CC, make: (n, s) => table('wine', s, 13, 3), trees: 1 },
    digits: { name: 'handwritten digits (real data)', about: 'Up to 1,000 pictures of 8 × 8 pixels: which digit, 0 to 9?', sizes: { px: 8, ch: 1, k: 10 }, max: 1000, cite: 'Alpaydin and Kaynak (1998), Optical Recognition of Handwritten Digits, ' + CC, make: digits },
    'three-eight': { name: 'the digits 3 and 8 (real data)', about: '200 pictures of 8 × 8 pixels: is it an 8?', sizes: { px: 8, ch: 1 }, max: 200, cite: 'Alpaydin and Kaynak (1998), Optical Recognition of Handwritten Digits, ' + CC, make: (n, s) => digits(n, s, [3, 8]), yes: '8' },
    spam: { name: 'made-up messages', about: 'Messages of 20 words from a list of ' + WORDS.length + ': spam or not?', sizes: { len: 20, vocab: WORDS.length }, max: 3000, make: spam, yes: 'spam' },
    motion: { name: 'made-up motion signals', about: '32 moments of 3 signals. Which signal moves first: the first, the second, or both together?', sizes: { t: 32, c: 3, k: 3 }, max: 1500, make: (n, s) => motion(n, s, 3) },
    motion2: { name: 'made-up motion signals', about: '32 moments of 3 signals. Does the second signal move first?', sizes: { t: 32, c: 3 }, max: 1500, make: (n, s) => motion(n, s, 2), yes: 'second first' },
    demand: { name: 'made-up daily demand', about: '40 shops with a season of 12 steps. From 32 steps, predict the next one.', sizes: { t: 32, c: 1 }, max: 3000, unit: 'items', make: (n, s) => demand(n, s, 1) },
    demand12: { name: 'made-up daily demand', about: '40 shops with a season of 12 steps. From 32 steps, predict the next 12.', sizes: { t: 32, c: 1 }, max: 3000, unit: 'items', make: (n, s) => demand(n, s, 12) },
    ring: { name: 'made-up molecules', about: '12 atoms of 4 kinds with links. Is a nitrogen next to an oxygen?', sizes: { nodes: 12, f: 4 }, max: 2000, make: (n, s) => molecules(n, s, false), yes: 'yes' },
    links: { name: 'made-up molecules', about: '12 atoms of 4 kinds with links. How many nitrogen-oxygen links are there?', sizes: { nodes: 12, f: 4 }, max: 2000, unit: 'links', make: (n, s) => molecules(n, s, true) }
  };
  const ready = id => !DATA[id].file || !!TEXT[id];
  const make = (id, n, seed) => Object.assign(DATA[id].make(Math.max(100, Math.min(n, DATA[id].max)), seed || 1), { id });

  /* ================= simple models to beat ================= */
  // gradient boosting as in scikit-learn: 100 trees of depth 3, step 0.1, Friedman's split rule, one Newton step per leaf
  function boost(X, y, K, o) {
    o = Object.assign({ rounds: 100, depth: 3, rate: 0.1 }, o); const n = X.length, f = X[0].length, C = !K || K === 2 ? 1 : K, order = Array.from({ length: f }, (_, k) => Array.from({ length: n }, (_, i) => i).sort((a, b) => X[a][k] - X[b][k] || a - b));
    const F0 = !K ? [M.mean(y)] : K === 2 ? [Math.log(M.mean(y) / (1 - M.mean(y)))] : Array.from({ length: K }, (_, c) => Math.log(y.filter(v => v === c).length / n)), F = Array.from({ length: n }, () => F0.slice()), trees = [], where = new Int32Array(n);
    const grow = (r, h) => {
      let next = 1; where.fill(0);
      const node = (id, sorted, depth) => {
        const ids = sorted[0], m = ids.length; let S = 0, Hs = 0; for (const i of ids) { S += r[i]; Hs += h[i]; }
        const nd = { v: (K > 2 ? (K - 1) / K : 1) * (Math.abs(Hs) < 1e-150 ? 0 : S / Hs) }; if (depth >= o.depth || m < 2) return nd;
        let best = null;
        for (let k = 0; k < f; k++) { const q = sorted[k]; let sl = 0; for (let t = 0; t < m - 1; t++) { sl += r[q[t]]; const a = X[q[t]][k], b = X[q[t + 1]][k]; if (b - a < 1e-7) continue; const nl = t + 1, nr = m - nl, g = nl * nr / m * (sl / nl - (S - sl) / nr) ** 2; if (!best || g > best.g + 1e-12) best = { g, k, cut: (a + b) / 2 }; } }
        if (!best || best.g <= 1e-12) return nd;
        const go = i => X[i][best.k] <= best.cut; nd.k = best.k; nd.cut = best.cut; nd.l = node(next++, sorted.map(q => q.filter(go)), depth + 1); nd.r = node(next++, sorted.map(q => q.filter(i => !go(i))), depth + 1); return nd;
      };
      return node(0, order, 0);
    };
    const leaf = (t, x) => { while (t.l) t = x[t.k] <= t.cut ? t.l : t.r; return t.v; };
    for (let q = 0; q < o.rounds; q++) {
      const P = K > 2 ? F.map(soft) : null, st = [];
      for (let c = 0; c < C; c++) { const r = F64(n), h = F64(n).fill(1); for (let i = 0; i < n; i++) { if (!K) r[i] = y[i] - F[i][0]; else { const p = K === 2 ? sig(F[i][0]) : P[i][c], t = K === 2 ? y[i] : y[i] === c ? 1 : 0; r[i] = t - p; h[i] = K === 2 ? p * (1 - p) : Math.abs(r[i]) * (1 - Math.abs(r[i])); } } st.push(grow(r, h)); }
      trees.push(st); for (let i = 0; i < n; i++) for (let c = 0; c < C; c++) F[i][c] += o.rate * leaf(st[c], X[i]);
    }
    return x => { const s = F0.slice(); for (const st of trees) for (let c = 0; c < C; c++) s[c] += o.rate * leaf(st[c], x); return !K ? s[0] : K === 2 ? [1 - sig(s[0]), sig(s[0])] : soft(s); };
  }
  // least squares with a tiny ridge, on standardized columns; Y may have several outputs
  function leastSquares(X, Y) {
    const f = X[0].length + 1, H = Y[0].length || 1, G = Array.from({ length: f }, () => new Array(f).fill(0)), R = Array.from({ length: H }, () => new Array(f).fill(0));
    X.forEach((x, i) => { const v = [...x, 1]; for (let a = 0; a < f; a++) { for (let b = 0; b < f; b++) G[a][b] += v[a] * v[b]; for (let h = 0; h < H; h++) R[h][a] += v[a] * (H === 1 && !Y[i].length ? Y[i] : Y[i][h]); } }); for (let a = 0; a < f - 1; a++) G[a][a] += 1e-3;
    const W = R.map(b => M.solve(G, b)), one = !Y[0].length; return x => { const o = W.map(w => { let s = w[f - 1]; for (let k = 0; k < f - 1; k++) s += w[k] * x[k]; return s; }); return one ? o[0] : o; };
  }
  // logistic or softmax regression with a small L2 penalty: full-batch Newton for two classes, gradient steps for more
  function logistic(X, y, K) {
    const n = X.length, f = X[0].length, lam = 1 / n;
    if (K === 2) { let w = new Array(f + 1).fill(0); for (let it = 0; it < 12; it++) { const g = new Array(f + 1).fill(0), H = Array.from({ length: f + 1 }, () => new Array(f + 1).fill(0)); for (let i = 0; i < n; i++) { const v = [...X[i], 1], p = sig(M.dot(w, v)), s = p * (1 - p); for (let a = 0; a <= f; a++) { g[a] += (p - y[i]) * v[a]; if (s > 1e-12) for (let b = 0; b <= f; b++) H[a][b] += s * v[a] * v[b]; } } for (let a = 0; a <= f; a++) { if (a < f) { g[a] += lam * n * w[a]; H[a][a] += lam * n; } H[a][a] += 1e-9; } const st = M.solve(H, g); w = w.map((q, a) => q - st[a]); if (Math.max(...st.map(Math.abs)) < 1e-9) break; } return x => { const p = sig(M.dot(w, [...x, 1])); return [1 - p, p]; }; }
    const net = build([{ op: 'dense', a: f, b: K, rep: 1 }], 'zeros', 1), up = optimizer(net.params, 'adam', 0), x = F64(n * f); X.forEach((v, i) => x.set(v, i * f));
    for (let it = 0; it < 400; it++) { net.zero(); const l = lossOf('ce', net.forward(x, n), y, K); net.backward(l.g); const W = net.params[0]; for (let i = 0; i < W.w.length; i++) W.g[i] += lam * W.w[i]; up(0.05); }
    return v => soft(net.forward(Float64Array.from(v), 1));
  }
  // naive Bayes on word counts, with one added to every count
  function naiveBayes(X, y, K, V) { const C = Array.from({ length: K }, () => new Array(V).fill(1)), P = new Array(K).fill(0); X.forEach((x, i) => { P[y[i]]++; for (const w of x) C[y[i]][w]++; }); const T = C.map(c => c.reduce((a, b) => a + b, 0)), L = C.map((c, k) => c.map(v => Math.log(v / T[k]))); return x => soft(P.map((p, k) => { let s = Math.log(p / X.length); for (const w of x) s += L[k][w]; return s; })); }
  function baselines(D) {
    const at = (Z, ids) => ids.map(i => Z[i]), y = at(D.y, D.train), out = [], add = (key, name, f, Z) => out.push({ key, name, score: score(D, D.test.map(i => f((Z || D.X)[i])), D.test) }), info = DATA[D.id];
    if (D.K) { const c = new Array(D.K).fill(0); y.forEach(v => c[v]++); const p = c.map(v => v / y.length); add('const', D.K === 2 && D.id === 'fraud' ? 'Always “no fraud”' : 'Most common class', () => p); }
    else if (D.T) { const S = 12; add('naive', 'Last value', x => (D.H === 1 ? x[31] : Array(D.H).fill(x[31])), D.raw); add('season', 'Same as last season', x => (D.H === 1 ? x[32 - S] : Array.from({ length: D.H }, (_, h) => x[32 - S + h])), D.raw); }
    else add('const', 'Always the mean', () => D.mu);
    if (D.ids) { add('nb', 'Naive Bayes', naiveBayes(at(D.X, D.train), y, D.K, D.V)); return out; }
    let Z = D.X, name = D.K ? 'Logistic regression' : 'Linear regression';
    if (D.links) { Z = D.X.map(x => { const c = [0, 0, 0, 0]; x.forEach((v, i) => (c[i % 4] += v)); return c.slice(1); }); name = 'Atom counts, linear'; }
    if (D.T && D.K) { Z = standardize(D.X.map(x => { const m = [0, 0, 0], s = [0, 0, 0]; x.forEach((v, i) => (m[i % 3] += v / 32)); x.forEach((v, i) => (s[i % 3] += (v - m[i % 3]) ** 2 / 32)); return m.concat(s.map(Math.sqrt)); }), D.train, 6); name = 'Mean and spread, linear'; }
    add('linear', name, D.K ? logistic(at(Z, D.train), y, D.K) : leastSquares(at(Z, D.train), y), Z);
    if (info.trees) add('trees', 'Boosted trees', boost(at(D.X, D.train), y, D.K || 0));
    return out;
  }

  return { PATIENCE, OPS, build, lossOf, optimizer, lrAt, trainer, run, score, avgPrecision, DATA, TEXT, WORDS, ready, make, boost, leastSquares, logistic, naiveBayes, baselines, ACTS };
});
