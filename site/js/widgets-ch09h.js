/* Chapter 9 simulations and computed figures, part 2 (Dec 2026). Drawn with js/sim-kit.js.
     c9stride Playground: which cells does the filter visit, and how often? (9.1)
     c9field  Playground: build a stack of layers and see the receptive field (9.1)
     c9shift  Playground: shift the input; what moves and what stays? (9.1)
     c9hops   Playground: how far does k layers of message passing reach? (9.3)
     c9fig    computed figures, chosen with data-fig: shuffle, bank, order, fade, twoway, graphs, renumber
   Pure logic lives in W.c9hlib so it can be tested with node. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  const K = root.Kit || (typeof require !== 'undefined' ? require('./sim-kit.js') : null);

  /* ---- stride and padding along one axis ---- */
  const outSize = (n, k, s, p) => (n + 2 * p < k ? 0 : Math.floor((n + 2 * p - k) / s) + 1);
  // cover[i] = number of windows that contain input cell i
  function cover(n, k, s, p) { const c = Array(n).fill(0), o = outSize(n, k, s, p); for (let w = 0; w < o; w++) for (let j = 0; j < k; j++) { const i = w * s + j - p; if (i >= 0 && i < n) c[i]++; } return c; }
  /* ---- receptive field: layers are [kernel, stride] ---- */
  function field(layers) { let r = 1, j = 1; const h = [[1, 1]]; layers.forEach(([k, s]) => { r += (k - 1) * j; j *= s; h.push([r, j]); }); return h; }
  /* ---- shift: a short pattern in a signal of 16 samples ---- */
  const PAT = [1, 3, 1], N = 16, KER = [-1, 2, -1];
  function shift(at) {
    const x = Array(N).fill(0); PAT.forEach((v, i) => { x[at + i] = v; });
    const c = Array.from({ length: N - 2 }, (_, i) => Math.max(0, KER.reduce((s, w, q) => s + w * x[i + q], 0)));
    const pool = Array.from({ length: Math.floor(c.length / 2) }, (_, i) => Math.max(c[2 * i], c[2 * i + 1]));
    const tmpl = Array(N).fill(0); PAT.forEach((v, i) => { tmpl[2 + i] = v; });
    return { x, c, pool, max: Math.max(...c), dense: x.reduce((s, v, i) => s + v * tmpl[i], 0) };
  }
  /* ---- graphs for the hop counter: node positions and edges ---- */
  const G = {
    chain: { p: Array.from({ length: 12 }, (_, i) => [45 + (i % 6) * 100, i < 6 ? 95 : 235]).map((q, i) => (i < 6 ? q : [545 - (i - 6) * 100, 235])), e: Array.from({ length: 11 }, (_, i) => [i, i + 1]) },
    grid: { p: Array.from({ length: 12 }, (_, i) => [105 + (i % 4) * 128, 60 + Math.floor(i / 4) * 105]), e: [] },
    hubs: { p: [[180, 165], [410, 165], [70, 70], [55, 165], [75, 262], [180, 285], [190, 45], [400, 45], [520, 70], [540, 165], [520, 262], [405, 285]], e: [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [1, 7], [1, 8], [1, 9], [1, 10], [1, 11]] }
  };
  for (let i = 0; i < 12; i++) { if (i % 4 < 3) G.grid.e.push([i, i + 1]); if (i < 8) G.grid.e.push([i, i + 4]); }
  function hops(g, from) { const d = Array(12).fill(-1); d[from] = 0; let q = [from]; while (q.length) { const a = q.shift(); g.e.forEach(([u, v]) => { const b = u === a ? v : v === a ? u : -1; if (b >= 0 && d[b] < 0) { d[b] = d[a] + 1; q.push(b); } }); } return d; }
  W.c9hlib = { outSize, cover, field, shift, hops, G };
  if (typeof module !== 'undefined' && module.exports) module.exports = W.c9hlib;
  if (typeof document === 'undefined') return;

  const { num, f1, lin, poly } = K;
  const txt = (x, y, t, cls = 'sm', a = 'middle') => `<text x="${f1(x)}" y="${f1(y)}" text-anchor="${a}" class="${cls}">${t}</text>`;

  /* ================= c9stride ================= */
  W.c9stride = function (el) {
    const ui = K.bench(el, 'The filter hops over the input. Darker cells are visited more often.');
    const s = K.svg(ui.vis, 600, 350, '', 17.5); let n = 7, k = 3, st = 2, p = 0, w = 0;
    const chg = f => v => { f(v); w = 0; draw(); };
    K.slider(ui.panel, 'Input n', { min: 5, max: 9, step: 1, value: 7 }, chg(v => { n = v; }));
    K.slider(ui.panel, 'Kernel k', { min: 1, max: 5, step: 1, value: 3 }, chg(v => { k = v; }));
    K.slider(ui.panel, 'Stride s', { min: 1, max: 4, step: 1, value: 2 }, chg(v => { st = v; }));
    K.slider(ui.panel, 'Padding p', { min: 0, max: 2, step: 1, value: 0 }, chg(v => { p = v; }));
    K.btns(ui.panel, [['Next position', true, () => { const o = outSize(n, k, st, p); w = (w + 1) % Math.max(1, o * o); draw(); }]]);
    const M = K.metrics(ui.panel, ['Output size', 'Corner visits', 'Most visits']), nt = K.note(ui.panel, 6.4);
    function draw() {
      const o = outSize(n, k, st, p), T = n + 2 * p, C = Math.min(32, 300 / T), x0 = 175 - T * C / 2, y0 = 175 - T * C / 2, c = cover(n, k, st, p), mx = Math.max(1, ...c) ** 2;
      const wx = (w % o) * st, wy = Math.floor(w / o) * st, c2 = Math.min(30, 170 / Math.max(1, o)), u0 = 480 - o * c2 / 2, v0 = 175 - o * c2 / 2;
      let a = '', b = '', miss = 0;
      for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) { const inn = i >= p && i < n + p && j >= p && j < n + p, v = inn ? c[i - p] * c[j - p] : 0; if (inn && !v) miss++; a += inn ? `<rect x="${f1(x0 + j * C)}" y="${f1(y0 + i * C)}" width="${f1(C - 2)}" height="${f1(C - 2)}" rx="3" class="${v ? 'pd' : ''}" style="${v ? `opacity:${(0.15 + 0.75 * v / mx).toFixed(2)}` : 'fill:none;stroke:var(--warn);stroke-width:2'}"/>${v ? '' : txt(x0 + j * C + C / 2 - 1, y0 + i * C + C / 2 + 4, '×', 'sm')}` : `<rect x="${f1(x0 + j * C)}" y="${f1(y0 + i * C)}" width="${f1(C - 2)}" height="${f1(C - 2)}" rx="3" style="fill:none;stroke:var(--gray);stroke-dasharray:3 3"/>`; }
      for (let i = 0; i < o * o; i++) b += `<rect x="${f1(u0 + (i % o) * c2)}" y="${f1(v0 + Math.floor(i / o) * c2)}" width="${f1(c2 - 2)}" height="${f1(c2 - 2)}" rx="3" class="${i === w ? 'pd' : 'pf'}"/>`;
      s.set(`<g class="p-blue">${a}</g><g class="p-orange"><rect x="${f1(x0 + wx * C - 2)}" y="${f1(y0 + wy * C - 2)}" width="${f1(k * C + 2)}" height="${f1(k * C + 2)}" rx="5" class="ps thick" style="fill:none"/>${K.arrow(345, 175, 380, 175, 3, 9)}${b}</g>${txt(175, 345, `input ${n} × ${n}${p ? `, ${p} ring${p > 1 ? 's' : ''} of zeros` : ''}`, 'ink sm')}${txt(480, 345, `output ${o} × ${o}`, 'ink sm')}`);
      const left = Math.max(0, (n + 2 * p - k) % st - p), top = Math.max(...c);
      s.label(`Input ${n}, kernel ${k}, stride ${st}, padding ${p}: output ${o} by ${o}; ${miss} input cells are never visited.`);
      M.set(`${o} × ${o}`, String(c[0] * c[0]), String(top * top));
      nt.innerHTML = `<b>⌊(${n} + ${2 * p} − ${k})/${st}⌋ + 1 = ${o}.</b> ` + (miss ? (st > k ? `The stride is larger than the kernel, so ${miss} cells are skipped (×). Nothing downstream can know what they held.` : `${left} row${left > 1 ? 's' : ''} and column${left > 1 ? 's' : ''} do not fit at the end: ${miss} cells are never read (×).`) : c.every(v => v === top) ? 'Every cell is read equally often.' : c[0] < top ? `A corner cell is read ${c[0] ** 2 === 1 ? 'once' : `${c[0] ** 2} times`}, the busiest cell ${top ** 2} times. ${p < 2 ? 'Padding helps the border.' : 'The padding helped the border.'}` : 'The cells are not read equally often: the stride decides which ones fall under two windows.');
    }
    draw(); return { redraw() {}, destroy() {} };
  };

  /* ================= c9field ================= */
  W.c9field = function (el) {
    const ui = K.bench(el, 'One cell at the top. Which input cells can it see? Add layers and find out.');
    const s = K.svg(ui.vis, 600, 340, '', 17), T = { c3: [3, 1, 'conv 3', 'blue'], c5: [5, 1, 'conv 5', 'teal'], p2: [2, 2, 'pool 2', 'gold'] }, MAX = 32; let L = ['c3', 'c3'];
    const add = t => { if (L.length < 5 && field([...L, t].map(q => T[q]))[L.length + 1][0] <= MAX) { L.push(t); draw(); } };
    const b1 = K.btns(ui.panel, [['+ conv 3', true, () => add('c3')], ['+ conv 5', true, () => add('c5')], ['+ pool 2', true, () => add('p2')]]);
    const b2 = K.btns(ui.panel, [['Remove', false, () => { L.pop(); draw(); }], ['LeNet', false, () => { L = ['c5', 'p2', 'c5', 'p2']; draw(); }], ['Three 3 × 3', false, () => { L = ['c3', 'c3', 'c3']; draw(); }]]);
    const M = K.metrics(ui.panel, ['Sees', 'Jump', 'Weights']), nt = K.note(ui.panel, 8);
    function draw() {
      const h = field(L.map(t => T[t])), n = L.length, R = h[n][0], U = Math.min(26, 520 / Math.max(R + 2, 9)), Y = i => 300 - i * (250 / Math.max(3, n));
      let cur = [0], g = ''; const rows = [[0]];
      for (let i = n; i > 0; i--) { const [k] = T[L[i - 1]], j = h[i - 1][1], next = new Set(); cur.forEach(x => { for (let q = 0; q < k; q++) { const y = x + (q - (k - 1) / 2) * j; next.add(+y.toFixed(3)); g += `<g class="p-${T[L[i - 1]][3]}"><line x1="${f1(330 + x * U)}" y1="${f1(Y(i))}" x2="${f1(330 + y * U)}" y2="${f1(Y(i - 1))}" class="ps" style="opacity:.35;stroke-width:1.4"/></g>`; } }); cur = [...next].sort((a, b) => a - b); rows.unshift(cur); }
      const cell = (x, y, sz, cls) => `<rect x="${f1(330 + x * U - sz / 2)}" y="${f1(y - sz / 2)}" width="${f1(sz)}" height="${f1(sz)}" rx="3" class="${cls}"/>`;
      s.set(`${g}${rows.map((r, i) => `<g class="p-${i ? T[L[i - 1]][3] : 'orange'}">${r.map(x => cell(x, Y(i), Math.min(U - 2, 20), 'pd')).join('')}${txt(4, Y(i) + 5, i ? T[L[i - 1]][2] : 'input', 'pt h', 'start')}</g>`).join('')}${txt(330, 332, `${R} input cells wide`, 'ink h')}`);
      s.label(`${n} layers: ${L.map(t => T[t][2]).join(', ') || 'none'}. The top cell sees ${R} by ${R} input cells.`);
      const w = L.reduce((q, t) => q + (t === 'p2' ? 0 : T[t][0] ** 2), 0);
      M.set(`${R} × ${R}`, String(h[n][1]), String(w));
      b1.forEach((b, i) => { const t = ['c3', 'c5', 'p2'][i]; b.disabled = n >= 5 || field([...L, t].map(q => T[q]))[n + 1][0] > MAX; }); b2[0].disabled = !n;
      const key = L.join(), last = n ? T[L[n - 1]] : null;
      nt.innerHTML = !n ? '<b>No layers.</b> A cell of the input sees only itself.' : key === 'c3,c3,c3' ? '<b>Same view, fewer weights.</b> Three 3 × 3 layers see 7 × 7 with 27 weights per channel pair. One 7 × 7 filter needs 49.' : key === 'c5,p2,c5,p2' ? '<b>LeNet:</b> 1 → 5 → 6 → 14 → 16. The second conv 5 adds 8, not 4, because its inputs are already 2 pixels apart.'
        : `<b>${last[2]} added ${last[0] - 1} × ${h[n - 1][1]} = ${h[n][0] - h[n - 1][0]}</b> to the view: (k − 1) times the jump below it.${L.includes('p2') ? ' After a pool every step counts double.' : ' Add a pool and the next layer counts double.'}`;
    }
    draw(); return { redraw() {}, destroy() {} };
  };

  /* ================= c9shift ================= */
  W.c9shift = function (el) {
    const ui = K.bench(el, 'Slide the bump along the input. What moves with it, and what stays put?');
    const s = K.svg(ui.vis, 600, 350, '', 17.5); let at = 2;
    const sl = K.slider(ui.panel, 'Bump starts at', { min: 0, max: 13, step: 1, value: 2 }, v => { at = v; draw(); });
    K.btns(ui.panel, [['Shift by 1', true, () => { at = (at + 1) % 14; sl.set(at); draw(); }], ['Back to 2', false, () => { at = 2; sl.set(2); draw(); }]]);
    const M = K.metrics(ui.panel, ['Global max', 'Dense neuron', 'Shift']), nt = K.note(ui.panel, 9.5), A = shift(2);
    const row = (v, y, w, c, t, x0) => `${txt(4, y - 30, t, 'ink sm', 'start')}<g class="p-${c}">${v.map((q, i) => `<rect x="${f1(x0 + i * w + 1)}" y="${f1(y - q * 9)}" width="${f1(w - 2)}" height="${f1(Math.max(1.5, q * 9))}" rx="2" class="pd"/>`).join('')}</g><path d="M${x0} ${y + 1}H${f1(x0 + v.length * w)}" class="axis"/>`;
    function draw() {
      const q = shift(at), d = at - 2, U = 27;
      s.set(`${row(q.x, 70, U, 'blue', 'input', 150)}${row(q.c, 150, U, 'teal', 'convolution', 150 + U)}${row(q.pool, 230, 2 * U, 'gold', '2-wide max pool', 150 + U)}
        ${txt(4, 280, 'global max', 'ink sm', 'start')}<g class="p-green"><rect x="150" y="266" width="${f1(q.max * 30)}" height="18" rx="4" class="pd"/>${txt(158 + q.max * 30, 280, num(q.max, 0), 'pt h', 'start')}</g>
        ${txt(4, 322, 'dense neuron', 'ink sm', 'start')}<g class="p-rose"><rect x="150" y="308" width="${f1(Math.max(2, q.dense * 11))}" height="18" rx="4" class="pd"/>${txt(158 + q.dense * 11, 322, num(q.dense, 0), 'pt h', 'start')}</g>`);
      s.label(`Bump at ${at}. Global maximum ${q.max}; dense neuron ${q.dense}.`);
      M.set(String(q.max), String(q.dense), `${d > 0 ? '+' : ''}${num(d, 0)}`);
      const same = q.pool.join() === A.pool.join();
      nt.innerHTML = d === 0 ? '<b>Start.</b> The dense neuron was tuned to a bump at exactly this place: its answer is 11. Now shift the input.'
        : `<b>Convolution moved by ${num(Math.abs(d), 0)} too: equivariant.</b> The global max is still ${num(q.max, 0)}: invariant. The dense neuron fell from 11 to ${num(q.dense, 0)}. ${same ? 'The small pool did not notice this shift.' : 'The small pool changed: it hides some shifts by one step, not all.'}`;
    }
    draw(); return { redraw() {}, destroy() {} };
  };

  /* ================= c9hops ================= */
  W.c9hops = function (el) {
    const ui = K.bench(el, 'Each layer passes messages one edge further. Click a node to ask what it knows.');
    const s = K.svg(ui.vis, 600, 330, '', 17), names = [['grid', 'Streets'], ['chain', 'Pipeline'], ['hubs', 'Hubs']]; let g = 'grid', k = 1, from = 0;
    K.seg(ui.panel, 'Graph', names.map(q => q[1]), 0, i => { g = names[i][0]; from = g === 'hubs' ? 2 : 0; draw(); });
    const sl = K.slider(ui.panel, 'Layers k', { min: 0, max: 11, step: 1, value: 1 }, v => { k = v; draw(); });
    const M = K.metrics(ui.panel, ['Nodes seen', 'Farthest node', 'Layers for all']), nt = K.note(ui.panel, 7.5);
    s.el.style.cursor = 'pointer';
    s.el.addEventListener('click', e => { const [x, y] = s.at(e); let b = -1, bd = 900; G[g].p.forEach((q, i) => { const d = (q[0] - x) ** 2 + (q[1] - y) ** 2; if (d < bd) { bd = d; b = i; } }); if (b >= 0) { from = b; draw(); } });
    K.btns(ui.panel, [['Next node', false, () => { from = (from + 1) % 12; draw(); }], ['One more layer', true, () => { k = (k + 1) % 12; sl.set(k); draw(); }]]);
    function draw() {
      const q = G[g], d = hops(q, from), seen = d.filter(v => v <= k).length, far = Math.max(...d), all = Math.max(...q.p.map((_, i) => Math.max(...hops(q, i))));
      s.set(`${q.e.map(([a, b]) => { const on = d[a] <= k && d[b] <= k; return `<g class="p-${on ? 'teal' : 'slate'}"><line x1="${q.p[a][0]}" y1="${q.p[a][1]}" x2="${q.p[b][0]}" y2="${q.p[b][1]}" class="ps" style="stroke-width:${on ? 4 : 1.6};opacity:${on ? 0.8 : 0.45}"/></g>`; }).join('')}${q.p.map((c, i) => { const on = d[i] <= k, me = i === from; return `<g class="p-${me ? 'orange' : on ? 'teal' : 'slate'}"><circle cx="${c[0]}" cy="${c[1]}" r="21" style="fill:var(--surface)"/><circle cx="${c[0]}" cy="${c[1]}" r="21" class="${me ? 'pd' : 'pf'}" style="${on ? '' : 'opacity:.45'}"/><text x="${c[0]}" y="${c[1] + 5}" text-anchor="middle" class="h" style="fill:${me ? 'var(--surface)' : 'var(--ink)'}">${d[i]}</text></g>`; }).join('')}${txt(300, 324, 'number = edges from the orange node', 'sm')}`);
      s.label(`${names.find(z => z[0] === g)[1]} graph. With ${k} layers the chosen node sees ${seen} of 12 nodes.`);
      M.set(`${seen} of 12`, `${far} edge${far > 1 ? 's' : ''}`, String(all));
      nt.innerHTML = k === 0 ? '<b>No message passing:</b> the node knows only itself. This is a dense layer applied node by node.'
        : seen === 12 ? `<b>The node now hears from the whole graph.</b> ${g === 'hubs' ? 'Two hubs make every trip short: three layers are enough for everyone.' : g === 'chain' ? 'A pipeline needs many layers, and many layers blur the nodes together. Long chains are hard for message passing.' : 'More layers add no new nodes, only more averaging.'}`
          : `<b>${k} layer${k > 1 ? 's' : ''}, ${k} edge${k > 1 ? 's' : ''}.</b> The ${12 - seen} gray node${12 - seen > 1 ? 's' : ''} cannot influence this answer, whatever the weights are.`;
    }
    draw(); return { redraw() {}, destroy() {} };
  };

  /* ================= computed figures ================= */
  const SIX = ['..###...', '.#......', '#.......', '####....', '#...#...', '#...#...', '.###....', '........'];
  const box = (x, y, w, h, t, c = 'pf', r = 8) => `<rect x="${f1(x)}" y="${f1(y)}" width="${f1(w)}" height="${f1(h)}" rx="${r}" class="${c}"/>${t ? txt(x + w / 2, y + h / 2 + 5, t, 'ink h') : ''}`;
  const perm = (n, seed) => { const r = K.rng(seed), a = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(r.u() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
  const FOUR = { p: [[45, 35], [45, 125], [130, 80], [215, 80]], e: [[0, 1], [0, 2], [1, 2], [2, 3]] };
  const FIGS = {
    shuffle: { w: 700, h: 170, max: 9.5, label: 'A small image of a 6 and the same pixels shuffled. A dense layer learns equally well from both; a person and a convolution do not.', draw() {
      const v = SIX.join('').split('').map(c => c === '#'), q = perm(64, 4), im = (x0, f) => `<rect x="${x0}" y="12" width="128" height="128" style="fill:var(--sunk)"/>${v.map((_, i) => (f(i) ? `<rect x="${x0 + (i % 8) * 16}" y="${12 + Math.floor(i / 8) * 16}" width="16.3" height="16.3" style="fill:var(--ink)"/>` : '')).join('')}`;
      return `${im(60, i => v[i])}${im(262, i => v[q[i]])}<g class="p-gold">${K.arrow(200, 76, 250, 76, 3, 10)}</g>${txt(124, 160, 'the image', 'ink sm')}${txt(326, 160, 'same shuffle for every image', 'ink sm')}<g class="p-rose">${txt(440, 62, 'dense layer: no difference', 'pt h', 'start')}</g><g class="p-teal">${txt(440, 96, 'convolution: needs the left one', 'pt h', 'start')}</g>`;
    } },
    bank: { w: 720, h: 165, max: 9.5, label: 'An image with 3 channels goes through 16 filters, each 3 by 3 by 3, and gives 16 feature maps, one per filter.', draw() {
      const st = (x, y, n, w, cs) => Array.from({ length: n }, (_, i) => `<g class="p-${cs[i % cs.length]}"><rect x="${x + i * 9}" y="${y + i * 9}" width="${w}" height="${w}" rx="5" style="fill:var(--surface)"/><rect x="${x + i * 9}" y="${y + i * 9}" width="${w}" height="${w}" rx="5" class="pf"/></g>`).join('');
      const f = [['purple', 20], ['orange', 60], ['green', 118]];
      return `${st(40, 20, 3, 80, ['rose', 'green', 'blue'])}${txt(90, 150, '3 channels in', 'ink sm')}${f.map(([c, y]) => st(232, y - 8, 3, 18, [c]) + `<g class="p-${c}">${K.arrow(165, 65, 222, y + 8, 2, 8)}${K.arrow(282, y + 8, 370, y + 8, 2, 8)}</g>`).join('')}${txt(250, 104, '⋮', 'ink h')}${txt(326, 104, '⋮', 'ink h')}${txt(252, 163, '16 filters, 3 × 3 × 3', 'ink sm')}${Array.from({ length: 8 }, (_, i) => `<g class="p-${['purple', 'orange', 'teal', 'gold', 'blue', 'rose', 'slate', 'green'][i]}"><rect x="${392 + i * 11}" y="${14 + i * 5}" width="70" height="70" rx="5" style="fill:var(--surface)"/><rect x="${392 + i * 11}" y="${14 + i * 5}" width="70" height="70" rx="5" class="pf"/></g>`).join('')}${txt(466, 150, '16 maps out', 'ink sm')}${txt(570, 62, '27 weights + 1 bias', 'ink sm', 'start')}${txt(570, 84, '× 16 filters', 'ink sm', 'start')}<g class="p-purple">${txt(570, 110, '= 448', 'pt h', 'start')}</g>`;
    } },
    order: { w: 720, h: 165, max: 9.5, label: 'Two signals made of the same 60 readings in a different order. The histogram, mean and spread are identical; only the order tells a decaying knock from noise.', draw() {
      const v = Array.from({ length: 60 }, (_, i) => Math.sin(i * 0.9) * Math.exp(-i / 16)), q = perm(60, 9), Y = lin(-1, 1, 118, 22), m = v.reduce((a, b) => a + b, 0) / 60, sd = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / 60);
      const pl = (x0, f, c, t) => { const X = lin(0, 59, x0, x0 + 300); return `<path d="M${x0} 70H${x0 + 300}" class="axis"/><g class="p-${c}"><path d="${poly(v.map((_, i) => [X(i), Y(f(i))]))}" class="ps" style="fill:none"/>${txt(x0 + 150, 138, t, 'pt h')}</g>${txt(x0 + 150, 158, `mean ${num(m)}, standard deviation ${num(sd)}`, 'sm')}`; };
      return pl(30, i => v[i], 'blue', 'a knock that dies out') + pl(390, i => v[q[i]], 'rose', 'the same 60 readings, shuffled');
    } },
    fade: { w: 720, h: 150, max: 9, label: 'The gradient travels back through the steps. With factor 0.5 per step it is 1, 0.5, 0.25, 0.13, 0.06, 0.03; with factor 1.5 it grows to 7.6.', draw() {
      const X = i => 645 - i * 112, lane = (y, f, c) => Array.from({ length: 6 }, (_, i) => { const v = f ** i; return `<g class="p-${c}">${i < 5 ? `<path d="M${X(i) - 30} ${y}H${X(i + 1) + 36}" class="ps" style="stroke-width:${f1(Math.max(1, Math.min(14, 5 * v * f)))};opacity:.7"/>` : ''}${box(X(i) - 28, y - 16, 56, 32, '')}${txt(X(i), y + 5, num(v, v < 1 ? 2 : 1), 'ink h')}</g>`; }).join('');
      return `${Array.from({ length: 6 }, (_, i) => txt(X(i), 18, i ? `${i} back` : 'last step', 'sm')).join('')}${lane(52, 0.5, 'blue')}${lane(106, 1.5, 'rose')}<g class="p-blue">${txt(4, 57, '× 0.5', 'pt h', 'start')}</g><g class="p-rose">${txt(4, 111, '× 1.5', 'pt h', 'start')}</g>${txt(365, 146, 'size of the gradient on its way back', 'sm')}`;
    } },
    twoway: { w: 720, h: 200, max: 11, label: 'A bidirectional RNN: a forward chain and a backward chain over the same four inputs, joined at each step. Beside it, two stacked RNN layers.', draw() {
      const X = i => 60 + i * 80, Z = i => 430 + i * 80; let g = '';
      for (let i = 0; i < 4; i++) {
        g += `<g class="p-slate">${box(X(i) - 22, 160, 44, 28, '')}${box(Z(i) - 22, 160, 44, 28, '')}</g>${txt(X(i), 179, `x${'₁₂₃₄'[i]}`, 'ink')}${txt(Z(i), 179, `x${'₁₂₃₄'[i]}`, 'ink')}<g class="p-blue">${box(X(i) - 30, 108, 30, 28, '')}${box(Z(i) - 22, 108, 44, 28, '')}</g><g class="p-orange">${box(X(i) + 4, 72, 30, 28, '')}</g><g class="p-teal">${box(Z(i) - 22, 56, 44, 28, '')}</g>`;
        g += `<g class="p-slate"><path d="M${X(i) - 10} 160V138M${X(i) + 18} 160V102M${Z(i)} 160V138M${Z(i)} 108V86" class="ps thin"/></g>`;
        g += `<g class="p-purple">${box(X(i) - 26, 20, 56, 28, '')}<path d="M${X(i) - 14} 108V50M${X(i) + 18} 72V50" class="ps thin"/></g><g class="p-green"><path d="M${Z(i)} 56V38" class="ps thin"/><circle cx="${Z(i)}" cy="30" r="8" class="pf"/></g>`;
        if (i < 3) g += `<g class="p-blue">${K.arrow(X(i) + 1, 122, X(i + 1) - 32, 122, 2.4, 7)}${K.arrow(Z(i) + 23, 122, Z(i + 1) - 24, 122, 2.4, 7)}</g><g class="p-orange">${K.arrow(X(i + 1) + 3, 86, X(i) + 36, 86, 2.4, 7)}</g><g class="p-teal">${K.arrow(Z(i) + 23, 70, Z(i + 1) - 24, 70, 2.4, 7)}</g>`;
      }
      return `${g}${txt(180, 14.5, 'bidirectional', 'ink h')}${txt(550, 14.5, 'stacked', 'ink h')}<g class="p-blue">${txt(338, 127, 'forward', 'pt sm', 'start')}</g><g class="p-orange">${txt(338, 91, 'backward', 'pt sm', 'start')}</g>`;
    } },
    graphs: { w: 760, h: 144, max: 8, label: 'Four small graphs: a molecule, a citation network, a road network and a communication network.', draw() {
      const D = [['molecule', 'rose', [[40, 30], [85, 30], [108, 68], [85, 106], [40, 106], [17, 68], [150, 68]], [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0], [2, 6]]], ['citations', 'blue', [[25, 30], [80, 22], [140, 38], [45, 75], [100, 70], [70, 112], [135, 105]], [[3, 0], [3, 1], [4, 1], [4, 2], [5, 3], [5, 4], [6, 4], [6, 2]]], ['roads', 'gold', [[20, 25], [80, 25], [145, 25], [20, 68], [80, 68], [145, 68], [20, 110], [80, 110], [145, 110]], [[0, 1], [1, 2], [3, 4], [4, 5], [6, 7], [7, 8], [0, 3], [3, 6], [1, 4], [4, 7], [2, 5]]], ['network', 'teal', [[80, 65], [25, 30], [25, 100], [80, 15], [80, 115], [140, 40], [140, 92]], [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [5, 6]]]];
      return D.map(([t, c, p, e], k) => { const x = 20 + k * 188; return `<g class="p-${c}">${e.map(([a, b]) => (t === 'citations' ? (() => { const u = p[a], v = p[b], l = Math.hypot(v[0] - u[0], v[1] - u[1]); return K.arrow(x + u[0], u[1], x + v[0] - 11 * (v[0] - u[0]) / l, v[1] - 11 * (v[1] - u[1]) / l, 2, 7); })() : `<line x1="${x + p[a][0]}" y1="${p[a][1]}" x2="${x + p[b][0]}" y2="${p[b][1]}" class="ps"/>`)).join('')}${p.map((q, i) => `<circle cx="${x + q[0]}" cy="${q[1]}" r="${t === 'network' && !i ? 13 : 9}" class="pd"/>`).join('')}${txt(x + 82, 138, t, 'pt h')}</g>`; }).join('');
    } },
    renumber: { w: 720, h: 170, max: 10, label: 'The same four-node graph numbered in two ways gives two different adjacency matrices.', draw() {
      const one = (x0, id, c) => { const A = Array.from({ length: 4 }, () => Array(4).fill(0)); FOUR.e.forEach(([a, b]) => { A[id[a] - 1][id[b] - 1] = A[id[b] - 1][id[a] - 1] = 1; }); return `<g class="p-${c}">${FOUR.e.map(([a, b]) => `<line x1="${x0 + FOUR.p[a][0] * 0.72}" y1="${FOUR.p[a][1]}" x2="${x0 + FOUR.p[b][0] * 0.72}" y2="${FOUR.p[b][1]}" class="ps"/>`).join('')}${FOUR.p.map((p, i) => `<circle cx="${x0 + p[0] * 0.72}" cy="${p[1]}" r="17" style="fill:var(--surface)"/><circle cx="${x0 + p[0] * 0.72}" cy="${p[1]}" r="17" class="pf"/>${txt(x0 + p[0] * 0.72, p[1] + 5, id[i], 'ink h')}`).join('')}${A.map((r, i) => r.map((v, j) => `<rect x="${x0 + 190 + j * 26}" y="${28 + i * 26}" width="24" height="24" rx="3" class="${v ? 'pd' : 'pf'}" style="${v ? '' : 'opacity:.35'}"/><text x="${x0 + 202 + j * 26}" y="${45 + i * 26}" text-anchor="middle" class="sm" style="fill:${v ? 'var(--surface)' : 'var(--ink-2)'}">${v}</text>`).join('')).join('')}</g>`; };
      return `${one(10, [1, 2, 3, 4], 'blue')}${one(390, [3, 1, 4, 2], 'orange')}${txt(355, 85, '=', 'ink h')}${txt(180, 160, 'one numbering', 'sm')}${txt(560, 160, 'another numbering: same graph, other matrix', 'sm')}`;
    } }
  };
  W.c9fig = function (el) { return K.figure(el, FIGS[el.dataset.fig]); };
})();
