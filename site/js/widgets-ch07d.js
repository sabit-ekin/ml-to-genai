/* Chapter 7 simulations and computed figures, part 4 (Dec 2026). Drawn with js/sim-kit.js.
     c7blame  Playground: nudge one weight and measure the slope; compare with one backward pass (7.1)
     c7tape   Explainer: what loss.backward() records and how it walks back (7.1)
     c7noise  Playground: mini-batch gradients as a cloud around the full gradient (7.2)
     c7cliff  Playground: gradient clipping at a cliff (7.4)
     c7twins  Playground: two neurons that start equal stay equal (7.5)
     c7bn     Explainer: batch normalization, one operation at a time (7.5)
     c7mem    Playground: what momentum remembers (7.6)
     c7fig    computed figures, chosen with data-fig
   Pure logic lives in W.c7dlib so it can be tested with node. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  const sig = v => 1 / (1 + Math.exp(-v));

  /* ---- c7blame: the 2-3-1 network of 6.2 and 7.1. p = W1 (row by row), b1, W2, b2; loss = cross-entropy for y = 0 ---- */
  const P0 = [1, -1, 0.5, 0.5, -1, 2, 0.5, -1, -1, 1, -2, 3, 0.5];
  const X0 = [2, 1];
  function net(p) {
    const z = [0, 1, 2].map(j => p[2 * j] * X0[0] + p[2 * j + 1] * X0[1] + p[6 + j]), a = z.map(v => Math.max(0, v));
    const z2 = p[9] * a[0] + p[10] * a[1] + p[11] * a[2] + p[12], y = sig(z2);
    return { z, a, z2, y, J: -Math.log(1 - y) };
  }
  function backward(p) {
    const f = net(p), d2 = f.y, d1 = f.z.map((v, j) => (v > 0 ? p[9 + j] * d2 : 0)), g = [];
    for (let j = 0; j < 3; j++) g.push(d1[j] * X0[0], d1[j] * X0[1]);
    return g.concat(d1, f.a.map(a => d2 * a), [d2]);
  }
  const nudge = (p, i, e) => { const q = p.slice(); q[i] += e; return (net(q).J - net(p).J) / e; };

  /* ---- c7cliff: a gentle slope that ends at a wall, seen from the side ---- */
  const CL = { a: 0.12, h: 3, k: 14, eta: 1, w0: -2, T: 24 };
  const cJ = w => CL.a * (w - 4) ** 2 + CL.h * sig(CL.k * (w - 3));
  const cG = w => { const s = sig(CL.k * (w - 3)); return 2 * CL.a * (w - 4) + CL.h * CL.k * s * (1 - s); };
  function cliffRun(c) { const o = [CL.w0]; for (let t = 0, w = CL.w0; t < CL.T; t++) { let g = cG(w); if (Math.abs(g) > c) g = Math.sign(g) * c; w -= CL.eta * g; o.push(w); } return o; }

  /* ---- c7twins: y = v1 tanh(w1 x + b1) + v2 tanh(w2 x + b2) + c, full-batch gradient descent on 25 points ---- */
  const TX = Array.from({ length: 25 }, (_, i) => -3 + i * 0.25), TY = TX.map(x => 1.6 * Math.exp(-x * x) - 0.3);
  const TW = { same: [0.6, 0.2, 0.6, 0.2, 0.5, 0.5, 0], near: [0.6, 0.2, 0.61, 0.2, 0.5, 0.5, 0], diff: [0.6, 0.2, -0.4, 0.5, 0.5, 0.4, 0], zero: [0, 0, 0, 0, 0, 0, 0] };
  const twinOut = (p, x) => p[4] * Math.tanh(p[0] * x + p[1]) + p[5] * Math.tanh(p[2] * x + p[3]) + p[6];
  function twinRun(p0, n = 1200, eta = 0.3) {
    let p = p0.slice(); const P = [p], L = [];
    for (let t = 0; t <= n; t++) {
      const g = [0, 0, 0, 0, 0, 0, 0]; let l = 0;
      TX.forEach((x, i) => {
        const a = Math.tanh(p[0] * x + p[1]), b = Math.tanh(p[2] * x + p[3]), e = p[4] * a + p[5] * b + p[6] - TY[i], d = 2 * e / TX.length;
        l += e * e / TX.length; const da = d * p[4] * (1 - a * a), db = d * p[5] * (1 - b * b);
        g[0] += da * x; g[1] += da; g[2] += db * x; g[3] += db; g[4] += d * a; g[5] += d * b; g[6] += d;
      });
      L.push(l); if (t < n) { p = p.map((v, i) => v - eta * g[i]); P.push(p); }
    }
    return { P, L };
  }

  /* ---- c7bn ---- */
  function bnorm(z, g, b) { const m = z.reduce((s, v) => s + v, 0) / z.length, v = z.reduce((s, x) => s + (x - m) ** 2, 0) / z.length, sd = Math.sqrt(v), h = z.map(x => (x - m) / sd); return { m, v, sd, c: z.map(x => x - m), h, o: h.map(x => g * x + b) }; }

  /* ---- c7mem ---- */
  const vel = (g, b) => { let v = 0; return g.map(x => (v = b * v + x)); };

  /* ---- schedules, with the numbers used in Section 7.7 ---- */
  const S = {
    step: t => 0.1 * Math.pow(0.5, Math.floor(t / 60)), exp: t => 0.1 * Math.exp(-0.01 * t), inv: t => 0.1 / (1 + t / 30),
    cos: t => 0.05 * (1 + Math.cos(Math.PI * t / 300)), warm: t => (t < 30 ? 0.1 * (t + 1) / 30 : 0.05 * (1 + Math.cos(Math.PI * (t - 30) / 270))),
    one: t => (t < 90 ? 0.004 + (0.1 - 0.004) * (1 - Math.cos(Math.PI * t / 90)) / 2 : 0.05 * (1 + Math.cos(Math.PI * (t - 90) / 210)))
  };
  // reduce on plateau: patience 3, factor 0.5, on a made-up validation curve
  const PL = [0.9, 0.72, 0.6, 0.53, 0.49, 0.47, 0.475, 0.472, 0.478, 0.42, 0.395, 0.38, 0.384, 0.381, 0.386, 0.355, 0.345, 0.342];
  function plateau(L, p = 3, f = 0.5) { let best = Infinity, wait = 0, e = 0.1; const o = []; L.forEach(v => { o.push(e); if (v < best) { best = v; wait = 0; } else if (++wait >= p) { e *= f; wait = 0; } }); return o; }

  W.c7dlib = { P0, net, backward, nudge, cJ, cG, cliffRun, TW, twinRun, twinOut, bnorm, vel, S, PL, plateau };
  if (typeof module !== 'undefined' && module.exports) module.exports = W.c7dlib;
  if (typeof document === 'undefined') return;

  const K = root.Kit, { num, f1, lin, curve, poly } = K;
  const txt = (x, y, t, cls = 'sm', a = 'middle') => `<text x="${f1(x)}" y="${f1(y)}" text-anchor="${a}" class="${cls}">${t}</text>`;

  /* ================= c7blame ================= */
  W.c7blame = function (el) {
    const ui = K.bench(el, 'The network of Section 6.2: x = (2, 1), target 0. Click a connection or a bias.');
    const s = K.svg(ui.vis, 620, 380, '', 18), g = backward(P0), J0 = net(P0).J, NM = ['w₁₁', 'w₁₂', 'w₂₁', 'w₂₂', 'w₃₁', 'w₃₂', 'b₁', 'b₂', 'b₃', 'v₁', 'v₂', 'v₃', 'b'];
    let sel = 0, eps = 0.1, seen = new Map(), runs = 1, job = null;
    const IN = [[70, 110], [70, 270]], HI = [[285, 65], [285, 190], [285, 315]], OUT = [475, 190];
    const pick = K.select(ui.panel, 'Parameter', NM.map((n, i) => `${n} = ${num(P0[i], 1)}`), 0, i => { halt(); sel = i; one(); });
    ui.panel.append(K.mk('div', 'kit-lab', 'Size of the nudge ε'));
    K.seg(ui.panel, 'Size of the nudge', ['1', '0.1', '0.001'], 1, i => { halt(); eps = [1, 0.1, 0.001][i]; seen = new Map(); runs = 1; one(); });
    const [bAll] = K.btns(ui.panel, [['Nudge all 13', true, () => all()], ['One backward pass', false, () => { halt(); seen = new Map(g.map((v, i) => [i, [v, 1]])); mode = 'back'; draw(); }]]);
    const m = K.metrics(ui.panel, ['ΔJ / ε', 'Exact slope', 'Forward passes']), n = K.note(ui.panel, 7);
    let mode = 'one';
    function one() { mode = 'one'; if (!seen.has(sel)) runs++; seen.set(sel, [nudge(P0, sel, eps), 0]); draw(); }
    function halt() { clearTimeout(job); job = null; }
    function all() {
      halt(); mode = 'all'; seen = new Map(); runs = 1; sel = 0;
      const step = () => { seen.set(sel, [nudge(P0, sel, eps), 0]); runs++; pick.set(sel); draw(); if (sel < 12) { sel++; job = setTimeout(step, el.offsetParent ? 330 : 0); } else job = null; };
      if (K.reduced()) { for (sel = 0; sel < 13; sel++) { seen.set(sel, [nudge(P0, sel, eps), 0]); runs++; } sel = 12; pick.set(12); draw(); } else step();
    }
    const col = v => (Math.abs(v) < 5e-7 ? 'slate' : v > 0 ? 'orange' : 'blue');
    function edge(i, a, b, t) {
      const on = seen.has(i), v = on ? seen.get(i)[0] : 0, x = a[0] + (b[0] - a[0]) * t, y = a[1] + (b[1] - a[1]) * t, d = Math.hypot(b[0] - a[0], b[1] - a[1]), u = [(b[0] - a[0]) / d, (b[1] - a[1]) / d];
      return `<g class="hit p-${on ? col(v) : 'slate'}" data-i="${i}"><line x1="${f1(a[0] + 24 * u[0])}" y1="${f1(a[1] + 24 * u[1])}" x2="${f1(b[0] - 24 * u[0])}" y2="${f1(b[1] - 24 * u[1])}" class="ps" style="stroke-width:${i === sel && mode !== 'back' ? 5 : on ? 3 : 1.6};opacity:${on ? 1 : 0.55}"/><line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" style="stroke:transparent;stroke-width:18"/>${on ? `<text x="${f1(x)}" y="${f1(y - 5)}" text-anchor="middle" class="pt sm halo" style="font-weight:700">${num(v)}</text>` : ''}</g>`;
    }
    const bias = (i, c) => { const on = seen.has(i), v = on ? seen.get(i)[0] : 0; return `<g class="hit p-${on ? col(v) : 'slate'}" data-i="${i}"><rect x="${c[0] - 30}" y="${c[1] + 26}" width="60" height="21" rx="6" class="pf" style="stroke-width:${i === sel && mode !== 'back' ? 3 : 1.2}"/>${txt(c[0], c[1] + 41, on ? num(v) : NM[i], 'pt sm')}</g>`; };
    function draw() {
      const f = net(P0), node = (c, t, p) => `<g class="p-${p}"><circle cx="${c[0]}" cy="${c[1]}" r="24" class="pf"/>${txt(c[0], c[1] + 5, t, 'ink sm')}</g>`;
      let h = '';
      HI.forEach((b, j) => { h += edge(2 * j, IN[0], b, j === 0 ? 0.5 : j === 1 ? 0.36 : 0.24) + edge(2 * j + 1, IN[1], b, j === 2 ? 0.5 : j === 1 ? 0.36 : 0.24) + edge(9 + j, b, OUT, 0.5); });
      h += IN.map((c, i) => node(c, X0[i], 'slate')).join('') + HI.map((c, j) => node(c, num(f.a[j], 1), 'teal')).join('') + node(OUT, num(f.y, 3), 'purple') + HI.map((c, j) => bias(6 + j, c)).join('') + bias(12, OUT);
      h += `<g class="p-purple">${K.arrow(501, 190, 536, 190, 2.4, 9)}<rect x="538" y="166" width="76" height="48" rx="8" class="pf"/>${txt(576, 185, 'loss J', 'pt sm')}${txt(576, 205, num(J0, 3), 'ink h')}</g>`;
      h += txt(70, 372, 'input', 'sm') + txt(285, 376, '', 'sm') + `<g class="p-orange">${txt(330, 372, 'orange: J rises', 'pt sm', 'start')}</g><g class="p-blue">${txt(450, 372, 'blue: J falls', 'pt sm', 'start')}</g>`;
      s.set(h);
      const v = seen.get(sel), est = nudge(P0, sel, eps);
      if (mode === 'back') {
        m.set('all 13', 'all 13', '1'); n.innerHTML = '<b>One forward pass, one backward pass.</b> Every slope at once, and exact. The cost is about two to three forward passes, for this network and for one with 109,386 parameters.';
      } else {
        m.set(num(v ? v[0] : est, 3), num(g[sel], 3), String(runs));
        const off = Math.abs(est - g[sel]);
        n.innerHTML = job == null && mode === 'all' ? `<b>13 slopes, ${runs} forward passes</b>: one for the loss itself and one per parameter. The image network of Section 6.2 would need 109,387, for a single step of gradient descent.`
          : `<b>${NM[sel]}: ${num(P0[sel], 1)} → ${num(P0[sel] + eps, eps < 0.1 ? 3 : 1)}.</b> The loss goes from ${num(J0, 4)} to ${num(J0 + est * eps, 4)}. ${Math.abs(g[sel]) < 1e-9 ? (Math.abs(est) < 1e-9 ? 'Nothing changes: this neuron is off (its z is −1), so its weights get no blame.' : 'The neuron is off, so the exact slope is 0. A nudge this large switches it on. Try a smaller ε.') : off > 0.02 ? 'A nudge this large follows the curve of the loss, not its slope. Try a smaller ε.' : 'The measured slope agrees with the exact one.'}`;
      }
      s.label(`The 2-3-1 network with loss ${num(J0, 3)}. ${seen.size} of 13 slopes known.`);
    }
    s.el.addEventListener('click', e => { const h = e.target.closest('.hit'); if (!h) return; halt(); sel = +h.dataset.i; pick.set(sel); if (mode === 'back') { mode = 'one'; seen = new Map(); runs = 1; } one(); });
    one(); return { redraw() {}, destroy: halt, all: bAll };
  };

  /* ================= c7tape ================= */
  W.c7tape = function (el) {
    const ui = K.bench(el, 'J = (wx + b − y)² with x = 3, b = 1, y = 5. The library writes a tape, then reads it backward.');
    const s = K.svg(ui.vis, 620, 350, '', 17.5); let k = 0, w = 2;
    const sl = K.slider(ui.panel, 'Weight w', { min: -1, max: 3, step: 0.5, value: 2, fmt: v => num(v, 1) }, v => { w = v; draw(); });
    const ks = K.slider(ui.panel, 'Step', { min: 0, max: 8, step: 1, value: 0, fmt: v => `${v} of 8` }, v => { k = v; draw(); });
    const go = d => { k = Math.max(0, Math.min(8, k + d)); ks.set(k); draw(); };
    K.btns(ui.panel, [['Next step', true, () => go(1)], ['Previous', false, () => go(-1)], ['Start over', false, () => go(-8)]]);
    const n = K.note(ui.panel, 7.6);
    function draw() {
      const p = w * 3, z = p + 1, r = z - 5, L = r * r, gr = 2 * r, N = v => num(v, Number.isInteger(+v.toFixed(6)) ? 0 : 1);
      const rows = [['p = w · x', p, '∂p/∂w = x = 3', gr, 3], ['s = p + b', z, '∂s/∂p = ∂s/∂b = 1', gr, 1], ['r = s − y', r, '∂r/∂s = 1', gr, 1], ['J = r²', L, `∂J/∂r = 2r = ${N(gr)}`, 1, gr]];
      const back = k - 4; let h = `<g class="p-blue">${txt(120, 24, 'forward: compute and record', 'pt h')}</g><g class="p-orange">${txt(540, 24, 'backward', 'pt h')}</g>` + txt(62, 50, 'operation', 'sm') + txt(196, 50, 'value', 'sm') + txt(350, 50, 'its own derivative', 'sm') + txt(540, 50, '∂J/∂(result)', 'sm');
      rows.forEach((q, i) => {
        const y = 62 + i * 50, on = k > i, hot = k === i + 1, bon = back >= 4 - i, bhot = back === 4 - i;
        h += `<g class="p-blue" style="opacity:${on ? 1 : 0.28}"><rect x="8" y="${y}" width="450" height="42" rx="8" class="pf" style="stroke-width:${hot ? 3.4 : 1.2}"/>${txt(20, y + 27, q[0], 'ink mono', 'start')}${txt(196, y + 27, on ? N(q[1]) : '?', 'ink h')}${txt(350, y + 27, on ? q[2] : '', 'ink sm')}</g>`;
        h += `<g class="p-orange" style="opacity:${bon ? 1 : 0.28}"><rect x="478" y="${y}" width="124" height="42" rx="8" class="pf" style="stroke-width:${bhot ? 3.4 : 1.2}"/>${txt(540, y + 27, bon ? N(q[3]) : '?', 'ink h')}</g>`;
        if (i < 3) h += `<g class="p-orange" style="opacity:${back >= 4 - i ? 1 : 0.25}">${K.arrow(616, y + 74, 616, y + 24, 2, 7)}</g>`;
      });
      const done = k === 8;
      h += `<g class="p-green" style="opacity:${done ? 1 : 0.28}"><rect x="8" y="276" width="594" height="58" rx="10" class="pf" style="stroke-width:${done ? 3 : 1.2}"/>${txt(160, 300, 'w.grad = ∂J/∂p · x', 'ink sm')}${txt(160, 322, done ? `${N(gr)} · 3 = ${N(3 * gr)}` : '?', 'pt h')}${txt(440, 300, 'b.grad = ∂J/∂s · 1', 'ink sm')}${txt(440, 322, done ? N(gr) : '?', 'pt h')}</g>`;
      s.set(h); s.label(`Tape of four operations. Step ${k} of 8.`);
      n.innerHTML = ['<b>Your code</b> is one line: J = (w·x + b − y)². Press Next step and watch the library run it.',
        `<b>Multiply.</b> p = ${N(p)}. The library stores the operation and its inputs. A product knows its own derivative: ∂p/∂w is the other factor, x.`,
        `<b>Add b.</b> s = ${N(z)}. A sum passes a change on unchanged: its derivative is 1.`, `<b>Subtract y.</b> r = ${N(r)}. Derivative 1 again.`,
        `<b>Square.</b> J = ${N(L)}. Its derivative is 2r = ${N(gr)}. The forward pass is done and the tape has four rows.`,
        '<b>Backward starts at the end.</b> ∂J/∂J = 1: a change in J changes J by the same amount.',
        `<b>One row up.</b> Take the number below (1) times that row's own derivative (${N(gr)}): ∂J/∂r = ${N(gr)}.`, `<b>One row up.</b> ${N(gr)} · 1 = ${N(gr)}. The subtraction changes nothing.`,
        `<b>Last rows.</b> ${N(gr)} · 1 = ${N(gr)}, and at the leaves w.grad = ${N(3 * gr)}, b.grad = ${N(gr)}. ${gr === 0 ? 'The prediction is exact, so every gradient is 0.' : 'Nobody derived a formula for the whole expression.'}`][k];
    }
    draw(); return { redraw() {}, destroy() {}, sl };
  };

  /* ================= c7noise ================= */
  W.c7noise = function (el) {
    const D = root.GD.data, w0 = 0.6, b0 = 0.6, G = D.x.map((x, i) => { const e = w0 * x + b0 - D.y[i]; return [2 * e * x, 2 * e]; }), N = G.length;
    const mean = [0, 1].map(k => G.reduce((s, g) => s + g[k], 0) / N), sd = Math.sqrt(G.reduce((s, g) => s + (g[0] - mean[0]) ** 2 + (g[1] - mean[1]) ** 2, 0) / N);
    const ui = K.bench(el, 'Each dot is the gradient one mini-batch gives, at the same weights. The arrow is the gradient of all 40 points.');
    const s = K.svg(ui.vis, 560, 360, '', 18); let e = 0, seed = 7; const BS = [1, 2, 4, 8, 16, 32];
    K.slider(ui.panel, 'Batch size', { min: 0, max: 5, step: 1, value: 0, fmt: v => BS[v] }, v => { e = v; draw(); });
    K.btns(ui.panel, [['Draw 100 new batches', true, () => { seed++; draw(); }]]);
    const m = K.metrics(ui.panel, ['Spread measured', 'σ / √batch', 'Pointing uphill']), n = K.note(ui.panel, 6.6);
    const xs = G.map(g => g[0]), ys = G.map(g => g[1]), pad = (a, b) => [a - 0.07 * (b - a), b + 0.07 * (b - a)];
    const [xa, xb] = pad(Math.min(0, ...xs), Math.max(0, ...xs)), [ya, yb] = pad(Math.min(0, ...ys), Math.max(0, ...ys)), X = lin(xa, xb, 20, 540), Y = lin(ya, yb, 330, 20);
    function draw() {
      const B = BS[e], r = K.rng(1000 * seed + B), pts = [];
      for (let q = 0; q < 100; q++) { const a = [0, 0]; for (let i = 0; i < B; i++) { const g = G[Math.floor(r.u() * N)]; a[0] += g[0] / B; a[1] += g[1] / B; } pts.push(a); }
      const sp = Math.sqrt(pts.reduce((t, a) => t + (a[0] - mean[0]) ** 2 + (a[1] - mean[1]) ** 2, 0) / 100), th = sd / Math.sqrt(B), good = pts.filter(a => a[0] * mean[0] + a[1] * mean[1] > 0).length;
      s.set(`<path d="M${f1(X(xa))} ${f1(Y(0))}H${f1(X(xb))}M${f1(X(0))} ${f1(Y(ya))}V${f1(Y(yb))}" class="axis"/>${txt(24, Y(0) - 7, 'slope along w', 'sm', 'start')}${txt(X(0) + (X(0) > 280 ? -7 : 7), 32, 'slope along b', 'sm', X(0) > 280 ? 'end' : 'start')}
        <g class="p-blue">${pts.map(a => `<circle cx="${f1(X(a[0]))}" cy="${f1(Y(a[1]))}" r="5" class="pd" style="opacity:.42"/>`).join('')}</g>
        <g class="p-orange">${K.arrow(X(0), Y(0), X(mean[0]), Y(mean[1]), 4, 14)}</g>`);
      s.label(`100 mini-batch gradients with batch size ${B}, spread ${num(sp)}.`);
      m.set(num(sp), num(th), `${good} of 100`);
      n.innerHTML = B === 1 ? '<b>One example at a time.</b> Single gradients scatter widely. Their average is still the arrow: noisy, but not biased.'
        : `<b>${B} examples per batch.</b> The spread is about ${num(Math.sqrt(B), 1)} times smaller than with one example, for ${B} times the work. ${B >= 16 ? 'Averaging more now buys little: four times the batch only halves the noise.' : 'Double the batch and the variance halves.'}`;
    }
    draw(); return { redraw() {}, destroy() {} };
  };

  /* ================= c7cliff ================= */
  W.c7cliff = function (el) {
    const ui = K.bench(el, 'A gentle slope that ends at a wall, seen from the side. Learning rate 1, 24 steps.');
    const s = K.svg(ui.vis, 600, 360, '', 18), CS = [0.25, 0.5, 1, 2, Infinity]; let ci = 4, t = CL.T;
    K.slider(ui.panel, 'Clip the gradient at c', { min: 0, max: 4, step: 1, value: 4, fmt: v => (v === 4 ? 'off' : CS[v]) }, v => { ci = v; play.stop(); t = CL.T; draw(); });
    const ts = K.slider(ui.panel, 'Step', { min: 0, max: CL.T, step: 1, value: CL.T }, v => { play.stop(); t = v; draw(); });
    let acc = 0;
    const [pb] = K.btns(ui.panel, [['Play', true, () => { if (play.on) { play.stop(); return; } if (K.reduced()) { t = CL.T; ts.set(t); draw(); return; } if (t >= CL.T) t = 0; ts.set(t); acc = 0; draw(); play.start(); }]]);
    const play = K.player(el, dt => { acc += dt; if (acc < 0.3) return true; acc = 0; t++; ts.set(t); draw(); return t < CL.T; }, on => { pb.textContent = on ? 'Pause' : 'Play'; });
    const m = K.metrics(ui.panel, ['Weight w', 'Loss', 'Largest step']), n = K.note(ui.panel, 6.8);
    const X = lin(-2.6, 3.7, 30, 580), Y = lin(0, 4.8, 325, 20);
    function draw() {
      const R = cliffRun(CS[ci]), P = R.slice(0, t + 1), w = R[t], back = R.map((v, i) => (i && v < R[i - 1] ? R[i - 1] - v : 0)), big = Math.max(...R.slice(1, t + 1).map((v, i) => Math.abs(v - R[i])), 0), wall = R.findIndex((v, i) => i && back[i] > 1);
      s.set(`<path d="M30 325H580" class="axis"/>${txt(570, 345, 'weight w', 'sm', 'end')}${txt(580, 24, 'loss, seen from the side', 'sm', 'end')}
        <g class="p-slate"><path d="${curve(cJ, -2.6, 3.7, X, Y, 260)}" class="ps thick"/></g>
        <g class="p-${ci === 4 ? 'rose' : 'green'}">${P.slice(1).map((v, i) => { const a = [X(P[i]), Y(cJ(P[i]))], b = [X(v), Y(cJ(v))], far = Math.abs(v - P[i]) > 1 && v < P[i]; return `<path d="M${f1(a[0])} ${f1(a[1])}Q${f1((a[0] + b[0]) / 2)} ${f1(Math.min(a[1], b[1]) - (far ? 90 : 22))} ${f1(b[0])} ${f1(b[1])}" class="ps${far ? ' thick' : ' thin'}" style="fill:none;opacity:${far ? 1 : 0.55}"/>`; }).join('')}
        ${P.map((v, i) => `<circle cx="${f1(X(v))}" cy="${f1(Y(cJ(v)))}" r="${i === t ? 9 : 4}" class="pd" style="opacity:${i === t ? 1 : 0.5}"/>`).join('')}</g>`);
      s.label(`Gradient descent at a wall after ${t} steps: w = ${num(w)}, loss ${num(cJ(w))}.`);
      m.set(num(w), num(cJ(w)), num(big));
      n.innerHTML = t === 0 ? '<b>Start.</b> The minimum lies just in front of the wall. Press Play.'
        : ci === 4 ? (wall > 0 && t >= wall ? `<b>Thrown back.</b> At step ${wall} the point sat on the wall, where the slope is ${num(cG(R[wall - 1]))} and points back. One update moved it ${num(back[wall])} units, and the loss went from ${num(cJ(R[wall - 1]))} to ${num(cJ(R[wall]))}.` : '<b>All is well</b> on the gentle part. The wall comes next.')
          : `<b>Clipped at ${CS[ci]}.</b> No step is longer than η · c = ${CS[ci]}. ${CS[ci] <= 0.5 ? 'The wall can push the point back only a little' + (CS[ci] === 0.25 ? ', but the walk down is slower too.' : '.') : 'It is thrown back less far than without clipping, but still too far. Try a smaller c.'}`;
    }
    draw(); return { redraw() {}, destroy() { play.destroy(); } };
  };

  /* ================= c7twins ================= */
  W.c7twins = function (el) {
    const ui = K.bench(el, 'Two hidden tanh neurons learn a bump. Left: the weights of each neuron. Right: what the network computes.');
    const s = K.svg(ui.vis, 640, 340, '', 17), KEY = ['same', 'near', 'diff', 'zero'], runs = {}; let k = 'same', t = 0; const MAX = 1200;
    ui.panel.append(K.mk('div', 'kit-lab', 'The two neurons start'));
    K.seg(ui.panel, 'Starting weights', ['Equal', 'Almost equal', 'Different', 'All zero'], 0, i => { k = KEY[i]; play.stop(); t = 0; ts.set(0); draw(); });
    const ts = K.slider(ui.panel, 'Training step', { min: 0, max: MAX, step: 10, value: 0 }, v => { play.stop(); t = v; draw(); });
    const [pb] = K.btns(ui.panel, [['Train', true, () => { if (play.on) { play.stop(); return; } if (K.reduced()) { t = MAX; ts.set(t); draw(); return; } if (t >= MAX) t = 0; play.start(); }]]);
    const play = K.player(el, dt => { t = Math.min(MAX, t + Math.max(2, Math.round(dt * 260))); ts.set(t); draw(); return t < MAX; }, on => { pb.textContent = on ? 'Pause' : 'Train'; });
    const m = K.metrics(ui.panel, ['Loss', 'Neuron 1 (w, b)', 'Neuron 2 (w, b)']), n = K.note(ui.panel, 5.6);
    const X = lin(-2.2, 2.4, 25, 290), Y = lin(-1.3, 3, 300, 25), X2 = lin(-3, 3, 350, 625), Y2 = lin(-0.7, 1.5, 300, 25);
    function draw() {
      const R = runs[k] || (runs[k] = twinRun(TW[k], MAX)), p = R.P[t], path = (a, b) => { const o = []; for (let i = 0; i <= t; i += Math.max(1, Math.floor(t / 120))) o.push([X(R.P[i][a]), Y(R.P[i][b])]); o.push([X(p[a]), Y(p[b])]); return poly(o); }, tw = k === 'same' || k === 'zero';
      s.set(`<path d="M25 ${f1(Y(0))}H290M${f1(X(0))} 300V25M350 ${f1(Y2(0))}H625" class="axis"/>${txt(157, 328, 'weight w of a hidden neuron', 'sm')}${txt(X(0) + 6, 36, 'bias b', 'sm', 'start')}${txt(487, 328, 'input x', 'sm')}
        <g class="p-blue"><path d="${path(0, 1)}" class="ps thick" style="fill:none;opacity:.6"/><circle cx="${f1(X(p[0]))}" cy="${f1(Y(p[1]))}" r="12" class="pf" style="stroke-width:3.4"/></g>
        <g class="p-orange"><path d="${path(2, 3)}" class="ps ${tw ? 'dash' : 'thick'}" style="fill:none;opacity:.7"/><circle cx="${f1(X(p[2]))}" cy="${f1(Y(p[3]))}" r="6" class="pd"/></g>
        <g class="p-slate">${TX.map((x, i) => `<circle cx="${f1(X2(x))}" cy="${f1(Y2(TY[i]))}" r="4" class="pd" style="opacity:.6"/>`).join('')}</g>
        <g class="p-green"><path d="${curve(x => twinOut(p, x), -3, 3, X2, Y2, 90)}" class="ps thick" style="fill:none"/></g>`);
      s.label(`Training step ${t}: loss ${num(R.L[t], 4)}.`);
      m.set(num(R.L[t], 4), `${num(p[0], 1)}, ${num(p[1], 1)}`, `${num(p[2], 1)}, ${num(p[3], 1)}`);
      n.innerHTML = { same: '<b>Equal.</b> Same weights, same gradient, same update. They move as one, and one neuron cannot make a bump: the loss stops near 0.24.', near: '<b>Almost equal:</b> 0.60 and 0.61. The tiny difference is enough. At first they move together, then they separate and the loss drops.', diff: '<b>Different.</b> One neuron takes the left side of the bump, the other the right side. The loss goes to almost 0.', zero: '<b>All zero.</b> Every gradient except the output bias is 0. The network can only learn the average: a flat line, loss 0.31.' }[k];
    }
    draw(); return { redraw() {}, destroy() { play.destroy(); } };
  };

  /* ================= c7bn ================= */
  W.c7bn = function (el) {
    const ui = K.bench(el, 'One unit, a batch of four examples. Every row is the row above after one operation.');
    const s = K.svg(ui.vis, 600, 360, '', 18), Z = [2, 4, 6, 8], C = ['blue', 'teal', 'gold', 'rose']; let k = 0, sh = 0, sc = 1, g = 1, b = 0;
    K.seg(ui.panel, 'Step', ['Batch', '− mean', '÷ spread', 'γ, β'], 0, i => { k = i; draw(); });
    K.slider(ui.panel, 'Shift the batch', { min: -6, max: 6, step: 1, value: 0, fmt: v => num(v, 0) }, v => { sh = v; draw(); });
    K.slider(ui.panel, 'Stretch the batch', { min: 0.5, max: 2, step: 0.25, value: 1, fmt: v => '× ' + num(v) }, v => { sc = v; draw(); });
    const G = K.slider(ui.panel, 'Learned scale γ', { min: 0, max: 3, step: 0.5, value: 1, fmt: v => num(v, 1) }, v => { g = v; draw(); }), B = K.slider(ui.panel, 'Learned shift β', { min: -4, max: 4, step: 0.5, value: 0, fmt: v => num(v, 1) }, v => { b = v; draw(); });
    const n = K.note(ui.panel, 5.6), X = lin(-10, 15, 120, 585);
    function draw() {
      const z = Z.map(v => 5 + (v - 5) * sc + sh), q = bnorm(z, g, b), R = [['z', z], ['z − μ', q.c], ['ẑ = (z − μ)/σ', q.h], ['γẑ + β', q.o]];
      G.disable(k < 3); B.disable(k < 3);
      let h = '';
      R.forEach((r, i) => {
        const y = 48 + i * 84, on = i <= k;
        h += `<g style="opacity:${on ? 1 : 0.22}"><path d="M120 ${y}H585" class="axis"/>${[-10, -5, 0, 5, 10, 15].map(v => `<path d="M${f1(X(v))} ${y - 4}V${y + 4}" class="axis"/>${txt(X(v), y + 22, num(v, 0), 'sm')}`).join('')}${txt(6, y + 5, r[0], i === k ? 'h ink' : 'ink sm', 'start')}`;
        if (on) { r[1].forEach((v, j) => { h += `<g class="p-${C[j]}"><circle cx="${f1(X(v))}" cy="${y}" r="8" class="pd"/>${i < k ? `<path d="M${f1(X(v))} ${y + 10}L${f1(X(R[i + 1][1][j]))} ${y + 72}" class="ps thin dash" style="opacity:.7"/>` : ''}</g>`; }); if (i === 0) h += `<g class="p-slate"><path d="M${f1(X(q.m))} ${y - 24}V${y + 8}" class="ps dash"/>${txt(X(q.m), y - 29, `μ = ${num(q.m, 1)}`, 'pt sm')}</g>`; }
        h += '</g>';
      });
      s.set(h); s.label(`Batch ${z.map(v => num(v, 1)).join(', ')} normalized to ${q.h.map(v => num(v)).join(', ')}.`);
      n.innerHTML = [`<b>The batch.</b> μ = ${num(q.m, 1)}, variance ${num(q.v)}, σ = ${num(q.sd)}. Move the sliders: this is what a change in the layer before does.`, `<b>Subtract the mean.</b> The batch is centered on 0, wherever it was before.`,
        `<b>Divide by σ = ${num(q.sd)}.</b> ẑ = (${q.h.map(v => num(v)).join(', ')}). Shift or stretch the batch: this row does not move.`, `<b>Scale and shift again,</b> with two numbers the network learns: γ = ${num(g, 1)}, β = ${num(b, 1)}. The next layer sees a spread of ${num(g, 1)} around ${num(b, 1)}, whatever happens upstream.`][k];
    }
    draw(); return { redraw() {}, destroy() {} };
  };

  /* ================= c7mem ================= */
  W.c7mem = function (el) {
    const r = K.rng(11), T = 30, SEQ = [Array(T).fill(1), Array.from({ length: T }, (_, i) => (i % 2 ? -1 : 1)), Array.from({ length: T }, () => 0.4 + 0.9 * r.n()), Array.from({ length: T }, (_, i) => (i < 15 ? 1 : 0))];
    const ui = K.bench(el, 'Bars: the gradient at each step. Line: the velocity v = βv + g that momentum steps along.');
    const s = K.svg(ui.vis, 600, 350, '', 18); let q = 0, b = 0.9;
    ui.panel.append(K.mk('div', 'kit-lab', 'The gradients'));
    K.seg(ui.panel, 'Gradients', ['Same way', 'Flipping', 'Noisy', 'Then zero'], 0, i => { q = i; draw(); });
    K.slider(ui.panel, 'Momentum β', { min: 0, max: 0.95, step: 0.05, value: 0.9, fmt: v => num(v) }, v => { b = v; draw(); });
    const m = K.metrics(ui.panel, ['Last gradient', 'Last velocity', 'Limit']), n = K.note(ui.panel, 7);
    function draw() {
      const g = SEQ[q], v = vel(g, b), top = Math.max(1.3, ...v) * 1.12, lo = Math.min(-1.3, ...v) * 1.12, bot = q === 0 || q === 3 ? -0.12 * top : lo, X = i => 40 + i * 18.6, Y = lin(bot, top, 325, 25);
      const lim = q === 0 ? 1 / (1 - b) : null;
      s.set(`<path d="M30 ${f1(Y(0))}H590" class="axis"/>${[top > 6 ? 5 : 1, top > 12 ? 10 : top > 6 ? 0 : 0].filter(Boolean).map(a => `<path d="M30 ${f1(Y(a))}H590" class="grid"/>${txt(24, Y(a) + 5, a, 'sm', 'end')}`).join('')}
        <g class="p-slate">${g.map((a, i) => `<rect x="${f1(X(i) - 5)}" y="${f1(Math.min(Y(0), Y(a)))}" width="10" height="${f1(Math.abs(Y(a) - Y(0)))}" class="pd" style="opacity:.55"/>`).join('')}</g>
        ${lim ? `<g class="p-orange"><path d="M30 ${f1(Y(lim))}H590" class="ps dash"/>${txt(586, Y(lim) - 6, `1/(1 − β) = ${num(lim, 1)}`, 'pt sm', 'end')}</g>` : ''}
        <g class="p-blue"><path d="${poly(v.map((a, i) => [X(i), Y(a)]))}" class="ps thick" style="fill:none"/>${v.map((a, i) => `<circle cx="${f1(X(i))}" cy="${f1(Y(a))}" r="4" class="pd"/>`).join('')}</g>${txt(586, 344, 'step', 'sm', 'end')}`);
      s.label(`Momentum with beta ${num(b)}: last velocity ${num(v[T - 1])}.`);
      m.set(num(g[T - 1]), num(v[T - 1]), q === 0 ? num(1 / (1 - b), 1) : q === 1 ? '± ' + num(1 / (1 + b)) : q === 3 ? '0' : '–');
      n.innerHTML = [`<b>Same way every step.</b> The gradients add up to ${num(1 / (1 - b), 1)} times a single one. This is the floor of the ravine: momentum speeds up.`,
        `<b>Flipping every step.</b> The gradients cancel: v ends up swinging between ±${num(1 / (1 + b))}. These are the walls of the ravine: momentum calms the zigzag.`,
        '<b>Noisy, but slightly positive on average.</b> Single gradients often point the wrong way. The velocity rarely does, because it averages about 1/(1 − β) of them.',
        `<b>The gradient stops at step 15.</b> The velocity keeps going and fades by the factor β per step. This is how momentum crosses a flat stretch, and why it can overshoot a minimum.`][q];
    }
    draw(); return { redraw() {}, destroy() {} };
  };

  /* ================= computed figures ================= */
  const ax = (x0, y0, x1, y1) => `<path d="M${x0} ${y1}V${y0}H${x1}" class="axis" style="fill:none"/>`;
  function rate(x0, w, name, c, fns, top = 0.11, y0 = 170, y1 = 30) {   // one small learning-rate plot over 300 steps
    const X = lin(0, 300, x0, x0 + w), Y = lin(0, top, y0, y1);
    return `${ax(x0, y0, x0 + w, y1 - 6)}<g class="p-${c}">${txt(x0 + w / 2, y1 - 12, name, 'pt h')}${fns.map(([f, d]) => `<path d="${curve(f, 0, 299.9, X, Y, 300)}" class="ps thick${d ? ' dash' : ''}" style="fill:none"/>`).join('')}</g>`;
  }
  const FIGS = {
    shuffle: { w: 742, h: 190, max: 10.5, label: 'Twelve samples in three batches. In file order each batch holds one class; after shuffling every batch is mixed.', draw() {
      const cls = ['blue', 'orange', 'green'], sorted = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], sh = [1, 0, 2, 0, 2, 1, 0, 1, 0, 2, 1, 2];
      const row = (y, a, t, u) => txt(8, y + 26, t, 'h ink', 'start') + a.map((c, i) => `<g class="p-${cls[c]}"><rect x="${150 + i * 34 + Math.floor(i / 4) * 24}" y="${y}" width="30" height="38" rx="6" class="pf"/>${txt(165 + i * 34 + Math.floor(i / 4) * 24, y + 25, 'ABC'[c], 'pt h')}</g>`).join('') + [0, 1, 2].map(b => `<path d="M${148 + b * 160} ${y + 46}v5h138v-5" class="axis" style="fill:none"/>`).join('') + u.split('|').map((v, i) => txt(626, y + 16 + 18 * i, v, 'sm', 'start')).join('');
      return row(14, sorted, 'File order', 'each batch sees|one class only') + row(104, sh, 'Shuffled', 'each batch is a|small sample of all') + [0, 1, 2].map(b => txt(217 + b * 160, 180, `batch ${b + 1}`, 'sm')).join('');
    } },
    patience: { w: 640, h: 215, max: 11, label: 'Validation losses 0.90, 0.70, 0.60, 0.65, 0.62, 0.61. The best is epoch 3; after three epochs without improvement training stops.', draw() {
      const v = [0.9, 0.7, 0.6, 0.65, 0.62, 0.61], X = i => 90 + i * 92, Y = lin(0.55, 0.92, 170, 25);
      return `${ax(50, 175, 600, 15)}${txt(590, 24, 'validation loss', 'sm', 'end')}${v.map((a, i) => txt(X(i), 196, `epoch ${i + 1}`, 'sm')).join('')}
        <g class="p-green"><path d="M50 ${f1(Y(0.6))}H590" class="ps dash thin"/></g><g class="p-blue"><path d="${poly(v.map((a, i) => [X(i), Y(a)]))}" class="ps thick" style="fill:none"/></g>
        ${v.map((a, i) => `<g class="p-${i === 2 ? 'green' : i > 2 ? 'rose' : 'blue'}"><circle cx="${X(i)}" cy="${f1(Y(a))}" r="${i === 2 ? 9 : 6}" class="pd"/>${txt(X(i) + (i === 1 ? 26 : i ? 0 : 28), Y(a) + (i > 1 ? -13 : 0), num(a), 'pt sm')}${i > 2 ? txt(X(i), Y(a) - 32, `wait ${i - 2}`, 'pt h') : ''}</g>`).join('')}
        <g class="p-green">${txt(X(2), Y(0.6) - 32, 'save', 'pt h')}</g><g class="p-rose">${txt(X(5) + 46, Y(0.61) - 32, 'stop', 'pt h', 'start')}</g>`;
    } },
    limits: { w: 760, h: 190, max: 10, label: 'Four small pictures: a ravine with a zigzag path, a plateau, a saddle, and two weights with very different gradients.', draw() {
      const T = ['Ravine', 'Plateau', 'Saddle', 'One rate for all'], C = ['orange', 'gold', 'teal', 'purple'], x = i => 10 + i * 190; let h = '';
      T.forEach((t, i) => { h += `<g class="p-${C[i]}">${txt(x(i) + 85, 20, t, 'pt h')}</g><rect x="${x(i)}" y="32" width="170" height="122" rx="8" style="fill:var(--sunk)"/>`; });
      h += `<g class="p-slate">${[[78, 46], [60, 32], [40, 19], [18, 8]].map(([a, b]) => `<ellipse cx="95" cy="93" rx="${a}" ry="${b}" class="ps thin" style="fill:none"/>`).join('')}</g>`;
      // gradient descent on J = (w1² + 24 w2²)/2 with rate 0.078: the steep coordinate flips sign at every step
      const P = [[-3.7, 1.25]]; for (let i = 0; i < 12; i++) { const [a, b] = P[i]; P.push([a * (1 - 0.078), b * (1 - 0.078 * 24)]); }
      h += `<g class="p-orange"><path d="${poly(P.map(([a, b]) => [95 + a * 18, 93 + b * 30]))}" class="ps" style="fill:none"/><circle cx="${f1(95 + P[0][0] * 18)}" cy="${f1(93 + P[0][1] * 30)}" r="5" class="pd"/></g>`;
      h += `<g class="p-gold"><path d="M208 56C232 60 236 84 262 86H326C344 86 346 120 362 142" class="ps thick" style="fill:none"/><circle cx="296" cy="79" r="7" class="pd"/>${K.arrow(306, 72, 322, 72, 2.2, 7)}</g>`;
      h += `<g class="p-teal"><path d="M404 60Q475 142 546 60" class="ps thick" style="fill:none"/><path d="M432 142Q475 60 518 142" class="ps thick dash" style="fill:none"/><circle cx="475" cy="101" r="7" class="pd"/></g>`;
      h += `<g class="p-purple"><rect x="616" y="48" width="34" height="96" rx="4" class="pf"/><rect x="694" y="141" width="34" height="3" class="pd"/>${txt(633, 101, '10', 'pt h')}${txt(711, 134, '0.01', 'pt h')}</g>`;
      return h + txt(95, 176, 'fast across, slow along') + txt(285, 176, 'tiny slope, tiny step') + txt(475, 176, 'flat, not a minimum') + txt(665, 176, 'gradients of two weights');
    } },
    adaptive: { w: 700, h: 190, max: 10.5, label: 'With gradients of constant size 1, the AdaGrad step falls like one over the square root of t; the RMSProp step settles at eta.', draw() {
      const X = lin(1, 100, 60, 440), Y = lin(0, 1.3, 160, 16), rms = t => 1 / Math.sqrt(1 - Math.pow(0.9, t));   // RMSProp starts above the plot (3.2 at step 1): its average starts at 0
      return `${ax(60, 160, 445, 14)}${txt(440, 180, 'step t', 'sm', 'end')}${txt(436, 24, 'step length ÷ η', 'sm', 'end')}${[1, 0.5, 0.1].map(v => txt(52, Y(v) + 5, v, 'sm', 'end')).join('')}
        <g class="p-rose"><path d="${curve(t => 1 / Math.sqrt(t), 1, 100, X, Y, 200)}" class="ps thick" style="fill:none"/>${txt(462, Y(0.1) + 2, 'AdaGrad: 1/√t', 'pt h', 'start')}${txt(462, Y(0.1) - 18, '0.1 after 100 steps', 'pt sm', 'start')}</g>
        <g class="p-green"><path d="${curve(rms, 8.6, 100, X, Y, 200)}" class="ps thick" style="fill:none"/>${txt(462, Y(1) + 5, 'RMSProp: settles at 1', 'pt h', 'start')}${txt(462, Y(1) + 24, 'the average forgets', 'pt sm', 'start')}</g>`;
    } },
    bias: { w: 660, h: 190, max: 9.5, label: 'For a constant gradient of 1 the raw average m starts at 0.1 and needs about 30 steps to reach 0.96. The corrected average is 1 from the first step.', draw() {
      const X = lin(1, 40, 60, 400), Y = lin(0, 1.15, 160, 20);
      return `${ax(60, 160, 405, 14)}${txt(400, 180, 'step t', 'sm', 'end')}${[1, 0.5, 0.1].map(v => txt(52, Y(v) + 5, v, 'sm', 'end')).join('')}
        <g class="p-green"><path d="M${X(1)} ${f1(Y(1))}H${X(40)}" class="ps thick"/>${txt(420, Y(1) - 2, 'corrected: m ÷ (1 − 0.9ᵗ)', 'pt h', 'start')}</g>
        <g class="p-orange"><path d="${curve(t => 1 - Math.pow(0.9, t), 1, 40, X, Y, 100)}" class="ps thick" style="fill:none"/><circle cx="${X(1)}" cy="${f1(Y(0.1))}" r="6" class="pd"/>${txt(420, Y(0.72), 'raw average m', 'pt h', 'start')}${txt(420, Y(0.72) + 20, 'starts at 0.1, a tenth of', 'pt sm', 'start')}${txt(420, Y(0.72) + 38, 'the only gradient seen', 'pt sm', 'start')}</g>`;
    } },
    decays: { w: 720, h: 200, max: 10.5, label: 'Step, exponential and inverse-time decay from 0.1 over 300 steps, ending at 0.0063, 0.0050 and 0.0091.', draw() {
      const end = (x, f, c) => `<g class="p-${c}">${txt(x + 205, 158, num(f(299), 4), 'pt h', 'end')}</g>`;
      return rate(20, 205, 'Step', 'blue', [[S.step]]) + rate(262, 205, 'Exponential', 'orange', [[S.exp]]) + rate(504, 205, 'Inverse-time', 'teal', [[S.inv]]) + end(20, S.step, 'blue').replace('158', '150') + end(262, S.exp, 'orange').replace('158', '150') + end(504, S.inv, 'teal').replace('158', '146') + [20, 262, 504].map(x => txt(x + 102, 192, 'step 0 to 300', 'sm')).join('');
    } },
    cosine: { w: 640, h: 200, max: 10.5, label: 'Cosine annealing from 0.1 to 0 over 300 steps, with 0.085, 0.05 and 0.015 at the quarters. The dashed line is a straight ramp.', draw() {
      const X = lin(0, 300, 60, 560), Y = lin(0, 0.11, 165, 20);
      return `${ax(60, 165, 575, 14)}${txt(52, Y(0.1) + 5, 'η₀', 'ink h', 'end')}${txt(52, 170, 'η min', 'ink sm', 'end')}<g class="p-slate"><path d="M60 ${f1(Y(0.1))}L560 165" class="ps dash thin"/></g>
        <g class="p-purple"><path d="${curve(S.cos, 0, 300, X, Y, 120)}" class="ps thick" style="fill:none"/>${[[75, 'T/4'], [150, 'T/2'], [225, '3T/4']].map(([t]) => `<circle cx="${X(t)}" cy="${f1(Y(S.cos(t)))}" r="6" class="pd"/>${t === 225 ? txt(X(t) - 8, Y(S.cos(t)) + 17, num(S.cos(t), 3), 'pt h', 'end') : txt(X(t) + 12, Y(S.cos(t)) - 8, num(S.cos(t), 3), 'pt h', 'start')}`).join('')}</g>${[[0, '0'], [75, 'T/4'], [150, 'T/2'], [225, '3T/4'], [300, 'T']].map(([t, l]) => txt(X(t), 186, l, 'sm')).join('')}`;
    } },
    warm: { w: 640, h: 200, max: 10.5, label: 'The rate rises in a straight line for the first 30 steps, then follows a cosine down to 0 at step 300.', draw() {
      const X = lin(0, 300, 60, 600), Y = lin(0, 0.11, 165, 20);
      return `<g class="p-gold"><rect x="60" y="14" width="${f1(X(30) - 60)}" height="151" class="pf" style="stroke:none"/></g>${ax(60, 165, 610, 14)}${txt(52, Y(0.1) + 5, 'η₀', 'ink h', 'end')}
        <g class="p-gold"><path d="${curve(S.warm, 0, 29.9, X, Y, 30)}" class="ps thick" style="fill:none"/>${txt(X(30) + 14, 150, 'warm-up, Tw steps', 'pt h', 'start')}</g><g class="p-purple"><path d="${curve(S.warm, 30, 300, X, Y, 120)}" class="ps thick" style="fill:none"/>${txt(X(185), 62, 'main schedule', 'pt h', 'start')}</g>${txt(605, 186, 'step', 'sm', 'end')}`;
    } },
    plateau: { w: 680, h: 215, max: 11.5, label: 'Made-up validation loss over 18 epochs. After three epochs without a new best, the learning rate is halved, twice.', draw() {
      const e = plateau(PL), X = i => 60 + i * 34, Y = lin(0.3, 0.92, 120, 18), Y2 = lin(0, 0.11, 200, 145), cut = e.map((v, i) => i && v < e[i - 1] ? i : 0).filter(Boolean);
      return `${ax(50, 124, 650, 10)}${ax(50, 200, 650, 140)}${txt(646, 26, 'validation loss', 'sm', 'end')}${txt(646, 160, 'learning rate', 'sm', 'end')}
        ${cut.map(c => `<g class="p-gold"><rect x="${X(c - 3) - 12}" y="12" width="92" height="188" class="pf" style="stroke:none"/>${txt(X(c - 2), 26, 'no new best', 'pt sm')}</g>`).join('')}
        <g class="p-blue"><path d="${poly(PL.map((v, i) => [X(i), Y(v)]))}" class="ps thick" style="fill:none"/>${PL.map((v, i) => `<circle cx="${X(i)}" cy="${f1(Y(v))}" r="4" class="pd"/>`).join('')}</g>
        <g class="p-purple"><path d="${e.map((v, i) => `${i ? 'V' + f1(Y2(v)) : 'M' + (X(0) - 10) + ' ' + f1(Y2(v))}H${X(i) + 24}`).join('')}" class="ps thick" style="fill:none"/>${txt(X(1), Y2(0.1) + 20, '0.1', 'pt sm')}${txt(X(11), Y2(0.05) - 7, '0.05', 'pt sm')}${txt(X(16), Y2(0.025) - 7, '0.025', 'pt sm')}</g>`;
    } },
    onecycle: { w: 640, h: 200, max: 10.5, label: 'One-cycle: the rate climbs from 0.004 to 0.1 in the first third, then follows a cosine down to almost 0.', draw() {
      const X = lin(0, 300, 60, 600), Y = lin(0, 0.115, 165, 20);
      return `${ax(60, 165, 610, 14)}<g class="p-slate"><path d="M60 ${f1(Y(0.06))}H600" class="ps dash thin"/>${txt(600, Y(0.06) - 7, 'highest safe constant rate', 'pt sm', 'end')}</g><g class="p-orange"><path d="${curve(S.one, 0, 300, X, Y, 160)}" class="ps thick" style="fill:none"/><circle cx="${X(90)}" cy="${f1(Y(0.1))}" r="6" class="pd"/>${txt(X(90) + 14, Y(0.1) - 2, 'maximum', 'pt h', 'start')}${txt(66, 142, '', 'pt sm', 'start')}</g>${txt(X(45), 186, 'first third: rise', 'sm')}${txt(X(195), 186, 'the rest: descend', 'sm')}`;
    } },
    range: { w: 660, h: 200, max: 10, label: 'Learning-rate range test, a sketch: the loss is flat for tiny rates, falls, then blows up. Pick a rate about three times below the blow-up.', draw() {
      const X = lin(-4, 0, 60, 560), J = u => 1 - 0.72 / (1 + Math.exp(-4.6 * (u + 2.15))) + Math.exp(9 * (u + 0.62)), Y = lin(0, 1.5, 165, 20), pick = -0.75 - Math.log10(3);
      return `${ax(60, 165, 575, 14)}${txt(66, 24, 'loss', 'sm', 'start')}${[-4, -3, -2, -1, 0].map(v => txt(X(v), 186, ['0.0001', '0.001', '0.01', '0.1', '1'][v + 4], 'sm')).join('')}${txt(650, 186, 'rate η', 'sm', 'end')}
        <g class="p-blue"><path d="${curve(J, -4, -0.56, X, Y, 140)}" class="ps thick" style="fill:none"/></g>
        <g class="p-rose"><path d="M${f1(X(-0.75))} 20V165" class="ps dash"/>${txt(X(-0.75) + 42, 60, 'blows up', 'pt h', 'start')}</g><g class="p-green"><path d="M${f1(X(pick))} 20V165" class="ps"/><circle cx="${f1(X(pick))}" cy="${f1(Y(J(pick)))}" r="7" class="pd"/>${txt(X(pick) - 8, 42, 'start here: ÷ 3', 'pt h', 'end')}</g>`;
    } }
  };
  W.c7fig = function (el) { return K.figure(el, FIGS[el.dataset.fig]); };
})();
