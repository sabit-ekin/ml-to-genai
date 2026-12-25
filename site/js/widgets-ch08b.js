/* Chapter 8 simulations and computed figures, part 2 (Dec 2026). Drawn with js/sim-kit.js.
     c8drop   Playground: dropout masks, one training step at a time (8.1)
     c8aug    Playground: which changes keep the label? (8.1)
     c8fig    computed figures, chosen with data-fig: path, puzzle, fits
   Pure logic lives in W.c8blib so it can be tested with node. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  const K = root.Kit || (typeof require !== 'undefined' ? require('./sim-kit.js') : null);

  /* ---- c8drop: six hidden units feeding one neuron ---- */
  const A = [1.2, 0.4, 2.0, 0.8, 1.6, 0.6], V = [1, -2, 0.5, 1.5, -1, 2];
  const drop = (m, p) => A.map((a, i) => (m[i] ? a / (1 - p) : 0));
  const dot = a => a.reduce((s, x, i) => s + x * V[i], 0);

  /* ---- a quadratic bowl, steep along one axis, for early stopping: the exact path of gradient flow and of L2 ---- */
  const LAM = [6, 0.5], OPT = [1, 1.6];
  const flow = t => OPT.map((o, i) => o * (1 - Math.exp(-LAM[i] * t))), ridge = l => OPT.map((o, i) => o * LAM[i] / (LAM[i] + l));

  /* ---- fits: minimum-norm least squares with p cosine features on n = 8 points ---- */
  // (uneven spacing, as real samples have: that is what makes the forced fit at p = n swing)
  const FX = [0.03, 0.16, 0.24, 0.46, 0.54, 0.68, 0.89, 0.96], target = x => 0.6 * Math.sin(2.2 * Math.PI * x) + 0.3 * x;
  const NOISE = [0.12, -0.16, 0.1, 0.18, -0.14, 0.08, -0.18, 0.13], FY = FX.map((x, i) => target(x) + NOISE[i]);
  // feature k has weight 1 / (1 + k): higher frequencies cost more norm, so the smallest solution is a smooth one
  const phi = (x, p) => Array.from({ length: p }, (_, k) => Math.cos(Math.PI * k * x) / (1 + k));
  function solve(M, b) {
    const n = b.length, a = M.map((r, i) => r.concat(b[i]));
    for (let i = 0; i < n; i++) {
      let q = i; for (let r = i + 1; r < n; r++) if (Math.abs(a[r][i]) > Math.abs(a[q][i])) q = r;
      [a[i], a[q]] = [a[q], a[i]];
      for (let r = i + 1; r < n; r++) { const f = a[r][i] / a[i][i]; for (let c = i; c <= n; c++) a[r][c] -= f * a[i][c]; }
    }
    const x = Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) { let s = a[i][n]; for (let c = i + 1; c < n; c++) s -= a[i][c] * x[c]; x[i] = s / a[i][i]; }
    return x;
  }
  function fit(p) {
    const P = FX.map(x => phi(x, p)), n = FX.length;
    let w;
    if (p <= n) { const G = Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => P.reduce((s, r) => s + r[i] * r[j], 0))); w = solve(G, Array.from({ length: p }, (_, i) => P.reduce((s, r, k) => s + r[i] * FY[k], 0))); }
    else { const G = P.map(r => P.map(q => r.reduce((s, v, i) => s + v * q[i], 0))), c = solve(G, FY); w = Array.from({ length: p }, (_, i) => c.reduce((s, v, k) => s + v * P[k][i], 0)); }
    const f = x => phi(x, p).reduce((s, v, i) => s + v * w[i], 0);
    let test = 0; for (let i = 0; i <= 200; i++) test += (f(i / 200) - target(i / 200)) ** 2 / 201;
    return { f, w, norm: Math.sqrt(w.reduce((s, v) => s + v * v, 0)), train: FX.reduce((s, x, i) => s + (f(x) - FY[i]) ** 2, 0) / n, test };
  }
  W.c8blib = { A, V, drop, dot, flow, ridge, OPT, LAM, fit, FX, FY, target };
  if (typeof module !== 'undefined' && module.exports) module.exports = W.c8blib;
  if (typeof document === 'undefined') return;

  const { num, f1, lin, curve, poly } = K;
  const txt = (x, y, t, cls = 'sm', a = 'middle') => `<text x="${f1(x)}" y="${f1(y)}" text-anchor="${a}" class="${cls}">${t}</text>`;

  /* ================= c8drop ================= */
  W.c8drop = function (el) {
    const ui = K.bench(el, 'Six hidden units feed one neuron. In training each unit is switched off at random.');
    const s = K.svg(ui.vis, 600, 360, '', 18); let p = 0.5, m = [1, 0, 1, 1, 0, 1], test = false, hist = [], r = K.rng(5);
    const full = dot(A);
    K.seg(ui.panel, 'Mode', ['Training', 'Test'], 0, i => { test = !!i; draw(); });
    K.slider(ui.panel, 'Dropout rate p', { min: 0, max: 0.8, step: 0.1, value: 0.5, fmt: v => num(v, 1) }, v => { p = v; hist = []; next(1); });
    const bs = K.btns(ui.panel, [['Next step', true, () => next(1)], ['500 steps', false, () => next(500)]]);
    const M = K.metrics(ui.panel, ['Units on', 'Input z now', 'Average z']), n = K.note(ui.panel, 7);
    function next(k) { for (let q = 0; q < k; q++) { m = A.map(() => (r.u() >= p ? 1 : 0)); hist.push(dot(drop(m, p))); } draw(); }
    function draw() {
      const on = test ? A.map(() => 1) : m, a = test ? A : drop(m, p), z = dot(a), avg = hist.reduce((q, v) => q + v, 0) / (hist.length || 1), O = [340, 175];
      bs.forEach(b => { b.disabled = test; });
      const X = lin(-10, 18, 420, 590), bins = Array(14).fill(0); hist.forEach(v => { const b = Math.floor((v + 10) / 2); if (b >= 0 && b < 14) bins[b]++; }); const top = Math.max(1, ...bins);
      s.set(`${txt(110, 22, 'hidden units', 'sm')}${txt(505, 60, test ? 'no randomness at test time' : `z over ${hist.length} step${hist.length === 1 ? '' : 's'}`, 'sm')}
        ${A.map((_, i) => { const y = 55 + i * 52; return `<g class="p-${on[i] ? 'blue' : 'slate'}" style="opacity:${on[i] ? 1 : 0.35}"><line x1="133" y1="${y}" x2="${O[0] - 30}" y2="${O[1]}" class="ps${on[i] ? '' : ' dash'}" style="stroke-width:${on[i] ? 2.4 : 1.2}"/><circle cx="110" cy="${y}" r="22" class="pf"/>${txt(110, y + 5, num(a[i], 1), 'ink sm')}${on[i] ? '' : `<path d="M97 ${y - 13}L123 ${y + 13}M123 ${y - 13}L97 ${y + 13}" class="ps thick"/>`}</g>${txt(200, y + (175 - y) * 0.36 - 5, num(V[i], 1), 'sm halo')}`; }).join('')}
        <g class="p-purple"><circle cx="${O[0]}" cy="${O[1]}" r="32" class="pf"/>${txt(O[0], O[1] + 6, num(z, 1), 'ink h')}</g>
        <path d="M420 260H590" class="axis"/>${[-10, 0, 10].map(v => txt(X(v), 280, num(v, 0), 'sm')).join('')}
        ${test ? '' : `<g class="p-purple">${bins.map((b, i) => (b ? `<rect x="${f1(X(-10 + 2 * i) + 1)}" y="${f1(260 - 170 * b / top)}" width="10" height="${f1(170 * b / top)}" class="pd" style="opacity:.55"/>` : '')).join('')}</g>`}
        <g class="p-green"><path d="M${f1(X(full))} 75V264" class="ps${test ? ' thick' : ' dash'}"/>${txt(505, 304, `without dropout: ${num(full, 1)}`, 'pt sm')}</g>`);
      s.label(`${test ? 'Test' : 'Training'}: ${on.filter(Boolean).length} of 6 units on, z = ${num(z, 1)}.`);
      M.set(`${on.filter(Boolean).length} of 6`, num(z, 1), test ? '–' : hist.length ? num(avg, 2) : '–');
      n.innerHTML = test ? `<b>Test: every unit, unchanged.</b> No mask and no scaling. z = ${num(full, 1)}, the value the next layer saw on average in training.`
        : p === 0 ? '<b>Rate 0:</b> nothing is dropped, so every step gives the same z.'
          : `<b>Survivors are multiplied by 1/(1 − ${num(p, 1)}) = ${num(1 / (1 - p))}.</b> ${hist.length < 100 ? 'z jumps from step to step. Press 500 steps and watch the average.' : `After ${hist.length} steps the average is ${num(avg)}, close to ${num(full, 1)}: the scaling keeps the expected input the same.`}`;
    }
    next(1); return { redraw() {}, destroy() {} };
  };

  /* ================= c8aug ================= */
  const SIX = ['..###...', '.#......', '#.......', '####....', '#...#...', '#...#...', '.###....', '........'], OPS = ['Shift', 'Rotate', 'Flip', 'Noise'];
  W.c8aug = function (el) {
    const ui = K.bench(el, 'One image of a 6 and one second of a sound. Change them; does the label survive?');
    const s = K.svg(ui.vis, 600, 340, '', 17), r = K.rng(3), N = Array.from({ length: 64 }, () => r.n()), NS = Array.from({ length: 121 }, () => r.n()); let op = 0, a = 2;
    K.seg(ui.panel, 'Change', OPS, 0, i => { op = i; draw(); });
    const sl = K.slider(ui.panel, 'How much', { min: 0, max: 8, step: 1, value: 2, fmt: v => ['0 pixels', '0°', 'no', '0'][op] && [`${num(v / 2, 1)} pixels`, `${num(v * 22.5, v % 2 ? 1 : 0)}°`, v ? 'left ↔ right' : 'no', num(v * 0.06)][op] }, v => { a = v; draw(); });
    const n = K.note(ui.panel, 8.5);
    const wave = t => Math.sin(2 * Math.PI * 5 * t) * Math.exp(-3.2 * t) * (t < 0 ? 0 : 1);
    function draw() {
      sl.set(a); const C = 26, dx = op === 0 ? a / 2 : 0, rot = op === 1 ? a * 22.5 : 0, flip = op === 2 && a > 0, sg = op === 3 ? a * 0.06 : 0;
      const cells = (x0, tf, noise) => `<g transform="translate(${x0} 60)"><rect width="${8 * C}" height="${8 * C}" style="fill:var(--sunk)"/><svg x="0" y="0" width="${8 * C}" height="${8 * C}" viewBox="0 0 ${8 * C} ${8 * C}"><g transform="${tf}">${SIX.map((row, y) => [...row].map((c, x) => { const v = Math.max(0, Math.min(1, (c === '#' ? 1 : 0) + (noise ? noise * 2 * N[y * 8 + x] : 0))); return v > 0.02 ? `<rect x="${(x + 1.5) * C}" y="${(y + 0.5) * C}" width="${C + 0.4}" height="${C + 0.4}" style="fill:var(--ink);opacity:${v.toFixed(2)}"/>` : ''; }).join('')).join('')}</g></svg></g>`;
      const mid = 4 * C, tf = `translate(${f1(dx * C)} 0)${rot ? ` rotate(${rot} ${mid} ${mid})` : ''}${flip ? ` translate(${8 * C} 0) scale(-1 1)` : ''}`;
      const Y = lin(-1.3, 1.3, 250, 70), T = lin(0, 1, 480, 592), sig = t => { const u = flip ? 1 - t : t - (op === 0 ? a * 0.05 : 0); return wave(u) + sg * 2 * NS[Math.round(t * 120)]; };
      s.set(`${txt(104, 48, 'original', 'h ink')}${txt(342, 48, 'changed', 'h ink')}${cells(0, 'translate(0 0)', 0)}<g class="p-gold">${K.arrow(213, 164, 233, 164, 3, 9)}</g>${cells(238, tf, sg)}
        ${txt(536, 48, 'a sound', 'h ink')}<path d="M480 ${Y(0)}H592" class="axis"/><g class="p-teal"><path d="${poly(Array.from({ length: 121 }, (_, i) => [T(i / 120), Y(op === 1 ? wave(i / 120) : sig(i / 120))]))}" class="ps" style="fill:none"/></g>${txt(536, 282, op === 1 ? 'nothing to rotate' : flip ? 'played backward' : op === 0 ? 'starts later' : 'added noise', 'sm')}`);
      const big = op === 0 ? a > 4 : op === 1 ? a >= 3 : op === 2 ? a > 0 : a > 5, half = op === 1 && a === 8;
      s.label(`${OPS[op]}: ${big ? 'the label may no longer hold' : 'the label is kept'}.`);
      n.innerHTML = a === 0 ? '<b>Unchanged.</b> Move the slider.' : [
        big ? '<b>Too far.</b> Part of the digit has left the image. A model cannot learn from what is not there.' : '<b>Label kept.</b> A 6 is a 6 wherever it stands, and a sound is the same sound a moment later.',
        half ? '<b>Label broken.</b> Upside down, a 6 is a 9. Train on this with the label 6 and you teach the model a mistake.' : big ? '<b>Risky for digits.</b> People do not write a 6 at this angle, and toward 180° it becomes a 9. For photos taken from above, any angle is fine.' : '<b>Label kept.</b> Handwriting is slanted all the time. Ten to twenty degrees is a common choice.',
        '<b>Label broken for digits:</b> a mirrored 6 is not a digit. For photos of cats, flips are standard. The sound is now played backward, and speech in reverse is no longer speech.',
        big ? '<b>Too much.</b> If you cannot read it, neither can the label be trusted.' : '<b>Label kept.</b> Real sensors are noisy, so noisy copies prepare the model for them.'][op];
    }
    draw(); return { redraw() {}, destroy() {} };
  };

  /* ================= computed figures ================= */
  const FIGS = {
    path: { w: 700, h: 230, max: 12, label: 'Level curves of a loss that is steep along w1 and flat along w2. Gradient descent from the origin settles w1 first and w2 much later, next to the solutions of an L2 penalty.', draw() {
      const X = lin(-0.25, 1.75, 40, 400), Y = lin(-0.35, 2.3, 215, 12), lev = [0.15, 0.6, 1.4], pf = [], pr = [];
      for (let i = 0; i <= 80; i++) { const t = 7 * (i / 80) ** 3; pf.push(flow(t)); pr.push(ridge(300 * (1 - i / 80) ** 7)); }
      const at = p => [X(p[0]), Y(p[1])], S = [[0.35, 'early: steep direction learned'], [1.6, 'stop here'], [7, 'late: flat direction too']];
      return `<g class="p-slate">${lev.map(l => `<ellipse cx="${f1(X(OPT[0]))}" cy="${f1(Y(OPT[1]))}" rx="${f1(Math.sqrt(2 * l / LAM[0]) * 180)}" ry="${f1(Math.sqrt(2 * l / LAM[1]) * 76.6)}" class="ps thin" style="fill:none;opacity:.6"/>`).join('')}</g>
        <path d="M${f1(X(0))} 215V12M40 ${f1(Y(0))}H400" class="axis"/>${txt(398, Y(0) + 17, 'w₁ (steep)', 'sm halo', 'end')}${txt(X(0) - 6, 26, 'w₂ (flat)', 'sm', 'end')}
        <g class="p-orange"><path d="${poly(pr.map(at))}" class="ps dash" style="fill:none"/></g><g class="p-blue"><path d="${poly(pf.map(at))}" class="ps thick" style="fill:none"/>${S.map(([t], i) => { const q = at(flow(t)); return `<circle cx="${f1(q[0])}" cy="${f1(q[1])}" r="${i === 1 ? 9 : 6}" class="pd"/>${txt(q[0] + (i === 1 ? 16 : 14), q[1] + 5, i + 1, 'pt h', 'start')}`; }).join('')}</g>
        <g class="p-blue">${txt(440, 52, 'gradient descent from 0', 'pt h', 'start')}</g>${S.map((q, i) => txt(440, 76 + 22 * i, `${i + 1}  ${q[1]}`, 'sm', 'start')).join('')}<g class="p-orange">${txt(440, 162, 'L2 penalty, λ from large to 0', 'pt h', 'start')}</g>${txt(440, 184, 'a similar path', 'sm', 'start')}`;
    } },
    puzzle: { w: 700, h: 180, max: 10, label: 'One training image next to a block of 220 weights: 11 million weights for 50,000 images.', draw() {
      let g = ''; for (let i = 0; i < 220; i++) g += `<rect x="${230 + (i % 22) * 13}" y="${20 + Math.floor(i / 22) * 13}" width="10" height="10" rx="2" class="pd" style="opacity:.75"/>`;
      return `<g class="p-gold"><rect x="70" y="50" width="70" height="70" rx="8" class="pf"/><circle cx="92" cy="72" r="7" class="pd"/><path d="M76 114L100 86L114 100L122 92L134 114Z" class="pd"/></g>${txt(105, 146, '1 training image', 'h ink')}<g class="p-purple">${g}</g>${txt(372, 170, '220 weights', 'h ink')}${txt(545, 70, '11,000,000 weights', 'ink', 'start')}${txt(545, 92, '÷ 50,000 images', 'ink', 'start')}<g class="p-purple">${txt(545, 120, '= 220 per image', 'pt h', 'start')}</g>`;
    } },
    fits: { w: 760, h: 265, max: 15, label: 'The same eight noisy points fitted with 4, 8 and 200 features. With 8 the curve is forced through every point and swings far from the true curve; with 200 the smallest solution also passes through every point and stays close to it.', draw() {
      return [[4, 'p = 4 < n', 'blue', 'misses the points'], [8, 'p = 8 = n', 'rose', 'one solution, forced'], [200, 'p = 200 > n', 'green', 'smallest of many']].map(([p, t, c, u], k) => {
        const x0 = 10 + k * 254, F = fit(p), X = lin(0, 1, x0, x0 + 232), Y = lin(-1.05, 1.25, 210, 30), id = `c8clip${k}`;
        return `<clipPath id="${id}"><rect x="${x0}" y="28" width="232" height="184"/></clipPath><rect x="${x0}" y="28" width="232" height="184" rx="6" style="fill:var(--sunk)"/><g clip-path="url(#${id})"><g class="p-slate"><path d="${curve(target, 0, 1, X, Y, 80)}" class="ps thin dash" style="fill:none"/></g><g class="p-${c}"><path d="${curve(F.f, 0, 1, X, Y, 240)}" class="ps thick" style="fill:none"/></g>${FX.map((x, i) => `<circle cx="${f1(X(x))}" cy="${f1(Y(FY[i]))}" r="4.5" style="fill:var(--ink)"/>`).join('')}</g><g class="p-${c}">${txt(x0 + 116, 19, t, 'pt h')}</g>${txt(x0 + 116, 233, u, 'ink sm')}${txt(x0 + 116, 253, `test error ${num(F.test, F.test > 1 ? 1 : 3)}`, 'sm')}`;
      }).join('');
    } }
  };
  W.c8fig = function (el) { return K.figure(el, FIGS[el.dataset.fig]); };
})();
