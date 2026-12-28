/* Chapter 6 simulations and computed figures, part 3 (Dec 2026). Drawn with js/sim-kit.js.
     c6digit  Playground: draw a digit and watch it move through a trained 64-12-10 network (6.2)
     c6fold   Explainer: a trained hidden layer bends the plane until one straight line separates two classes (6.2)
     c6tent   Playground: folds multiply with depth, pieces only add up with width (6.2)
     c6stack  Playground: stacked layers with and without an activation (6.3)
     c6soft   Playground: softmax, from logits to probabilities (6.3)
     c6noise  Explainer: a noise model and the loss it becomes (6.4)
     c6fig    computed figures, chosen with data-fig
   Pure logic lives in W.c6clib so it can be tested with node. */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});

  /* ---- c6digit: weights of a 64-12-10 ReLU network, times 20 and rounded. Trained with scikit-learn on the UCI
     handwritten digits (1,437 images, plus shifted and thicker copies); 95% correct on the 360 images kept aside. ---- */
  const ints = s => s.trim().split(/\s+/).map(Number);
  const W1 = [
    '0 -5 -9 -1 4 -1 -14 -6 4 6 -4 3 5 -3 -3 -1 -1 -7 -9 -12 -7 -4 8 6 -2 -8 -6 -3 -12 -6 -2 8 5 -2 5 -4 -1 8 11 11 8 15 10 1 7 11 14 11 2 14 11 6 6 3 3 -1 -4 2 0 1 4 -2 -3 -1',
    '2 9 15 6 -1 0 4 1 6 11 7 1 1 0 -1 3 2 -1 2 -1 3 8 5 2 -2 1 5 2 7 10 8 5 -5 -1 0 8 6 2 5 4 -4 -17 -13 -9 -13 -10 -5 0 -1 -13 -5 -5 -12 -15 -12 -3 -1 4 0 4 -1 -6 3 2',
    '0 -1 2 7 6 -2 6 6 -5 -6 9 -1 -7 -9 -2 0 -2 0 10 6 -19 -16 -12 -3 2 3 6 7 -5 -9 -3 -6 3 3 9 9 -4 -8 -5 -2 -2 5 13 10 0 -7 0 5 -1 -2 9 10 5 -2 0 12 1 -6 7 7 9 0 -4 3',
    '-1 -3 -6 -5 -5 -3 1 0 -2 -3 1 -8 -6 3 4 1 0 3 -1 7 3 -1 -8 -5 2 1 2 16 17 8 8 -3 0 -1 -4 2 10 12 11 -1 -2 -5 -9 -7 6 7 5 1 0 -3 -5 -3 4 3 1 4 2 -1 -8 -8 3 -1 -6 2',
    '0 -8 -14 -11 -5 -2 -6 0 -1 -10 -5 -5 -6 -10 -11 -3 -1 2 -2 8 4 -5 -11 -2 3 7 8 14 6 -3 -4 -1 3 5 8 9 8 4 -2 -3 0 2 1 8 12 4 -7 -3 0 3 1 2 8 3 1 2 3 -2 -2 -1 -4 0 6 4',
    '-1 -8 -3 4 0 3 5 3 -4 0 3 1 -4 0 1 1 0 3 6 -5 -10 -4 -2 0 4 7 7 0 -2 0 5 4 11 8 7 3 1 3 -1 5 5 10 14 16 6 0 2 2 1 3 8 3 0 -3 2 2 0 -7 0 1 3 2 4 4',
    '-1 2 6 0 6 -4 1 -2 -3 1 8 10 0 0 -1 -7 5 7 11 4 -1 -3 -4 -2 9 10 4 -4 -8 0 5 13 7 3 -3 -12 -11 -1 -1 9 0 -10 -10 -10 -3 -6 -3 1 1 -2 -2 9 8 1 6 0 1 0 9 4 8 2 -5 0',
    '-1 -1 -2 -4 5 2 -12 -12 0 10 11 -2 -4 1 2 0 5 8 9 4 -4 6 6 5 5 5 8 12 1 5 0 5 3 1 9 3 -3 0 5 4 2 -3 2 -9 -10 5 8 11 -1 4 0 -6 2 10 11 -1 -7 -5 6 4 0 4 -1 -11',
    '3 13 20 15 10 9 6 -3 4 7 4 5 10 11 15 7 -3 -3 -1 1 -6 -7 -7 -4 -6 -7 -2 1 0 -4 -10 -9 -8 1 -3 0 8 2 10 3 -3 -5 -4 -9 2 9 4 9 -2 -7 1 -4 -8 -5 -7 -3 -3 10 8 6 4 2 -8 -10',
    '0 11 9 3 4 3 1 6 7 9 4 11 7 7 0 1 2 3 -3 2 9 15 9 3 -9 -10 -13 0 11 0 -6 -10 -14 -15 -7 3 3 -8 -20 -16 -3 0 -1 4 -5 -11 -10 -9 4 6 2 3 9 14 13 11 4 8 7 10 9 6 12 10',
    '0 -3 1 -4 -2 4 -4 1 -2 2 -3 6 13 16 8 1 4 -1 -2 6 9 5 7 3 8 4 6 4 -4 1 7 11 8 8 2 -1 -5 8 5 8 1 4 5 0 -5 5 0 -2 -3 5 1 -5 -7 -7 -7 -10 -3 -2 -3 -5 -5 -4 -11 -8',
    '-1 -4 -5 -3 -2 -3 -3 -1 1 5 5 -2 2 6 5 3 2 -2 1 7 6 14 18 7 1 -1 5 12 8 10 13 9 1 1 -1 4 9 6 -1 1 2 12 9 4 7 -1 -5 -5 -1 8 6 2 -12 -16 -14 -9 -4 -1 -9 -6 -4 -13 -13 -3'].map(ints);
  const B1 = ints('6 8 -3 1 3 6 6 2 6 3 -3 8'), B2 = ints('8 9 -4 7 6 10 7 9 -7 -2');
  const W2 = [
    '15 -15 -16 -21 -16 14 22 12 -10 -14 16 0', '-24 -21 19 15 16 -9 -1 -11 -15 7 22 6', '13 -8 4 -20 -18 2 6 -19 -3 24 -15 -15', '9 0 -18 -12 -4 -18 -9 5 26 6 -14 -15',
    '18 18 0 12 18 7 -2 -7 -23 -24 -2 23', '-28 -3 9 13 -13 4 14 -2 22 -17 6 -14', '9 -9 13 15 14 17 -15 9 -14 -13 -20 -22', '6 24 -14 -10 -10 10 -20 -26 11 -11 15 22',
    '-13 -17 4 -1 -5 4 -15 9 -1 7 0 12', '-9 21 -31 -5 0 -13 12 21 2 -6 6 6'].map(ints);
  // one test image per digit, 8 x 8 cells, gray level 0 to 16 written 0 to g
  const DIG = ['0019fb0000bg8e6002ga099001g4088004g4088001g51b3000ccaa00001ad300', '007e2000002g6000002f9000002gc000002gg5000003dd00006cegc5005ggggf', '00ag800004gdg30000c1b6000000c8000000e5000007g640005gggg400bf9860',
    '009ggc0002g89g000180de00000dg5000008ef50000009e000960bf0008ggg60', '0007a000003f500000bb022005e21d7007f28g3003egg8000007g0000006g200', '07gggb2005gc861009g1000002gf3000005ge1000002ga00017dg30004fg6000',
    '0009d000003f400000cb000000gb840000fg8c5000ed01f1008c04g20008cda1', '01dggc0003c6be0000009c00019fgg9002cfe550005f100000b9000000f30000', '005cd20003gegd1004g9gc10019gf10001dgg50003g5cg0003f7ec00006gd300',
    '003de40000dceg0001g3eg4001e9gg6000284b9000220ca000ee4b900048bg90'].map(s => s.split('').map(c => parseInt(c, 17) / 16));
  const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
  function digitNet(x) {
    const h = W1.map((w, j) => Math.max(0, w.reduce((s, v, i) => s + v * x[i], 0) / 20 + B1[j] / 20));
    const z = W2.map((w, k) => w.reduce((s, v, j) => s + v * h[j], 0) / 20 + B2[k] / 20);
    return { h, z, p: softmax(z) };
  }

  /* ---- c6fold: a 2-2-1 tanh network trained to separate two nested arcs (all 40 points correct) ---- */
  const F = { W: [[3.69, -3.64], [3.69, 3.64]], b: [-2.35, 2.35], v: [-7.76, 7.76], c: -7.29 };
  const arc = (k, t) => [t, 0.9 * t * t + (k ? -0.15 : -0.75)];
  // position of an input x at stage s: 0 input, 1 after W, 2 after + b, 3 after tanh; fractions are in between
  function foldAt(x, s) {
    const wx = [F.W[0][0] * x[0] + F.W[0][1] * x[1], F.W[1][0] * x[0] + F.W[1][1] * x[1]];
    if (s <= 1) return [x[0] + s * (wx[0] - x[0]), x[1] + s * (wx[1] - x[1])];
    const z = [wx[0] + F.b[0], wx[1] + F.b[1]];
    if (s <= 2) return [wx[0] + (s - 1) * F.b[0], wx[1] + (s - 1) * F.b[1]];
    return z.map(v => v + (s - 2) * (Math.tanh(v) - v));
  }
  const foldScore = x => { const h = foldAt(x, 3); return F.v[0] * h[0] + F.v[1] * h[1] + F.c; };
  // the output neuron's line, pulled back to the input plane
  function foldLine() {
    const pts = [], det = F.W[0][0] * F.W[1][1] - F.W[0][1] * F.W[1][0], d = -F.c / F.v[1];
    for (let i = 0; i <= 160; i++) {
      const h1 = -0.99995 + (1 - d - 0.0001 + 0.99995) * (0.5 - 0.5 * Math.cos(Math.PI * i / 160)), h2 = h1 + d;
      if (Math.abs(h2) >= 1) continue;
      const u = Math.atanh(h1) - F.b[0], v = Math.atanh(h2) - F.b[1];
      pts.push([(F.W[1][1] * u - F.W[0][1] * v) / det, (-F.W[1][0] * u + F.W[0][0] * v) / det]);
    }
    return pts;
  }

  /* ---- c6tent, c6stack, c6noise ---- */
  const relu = z => Math.max(0, z), tent = x => 2 * relu(x) - 4 * relu(x - 0.5);
  const tentK = (x, k) => { for (let i = 0; i < k; i++) x = tent(x); return x; };
  function stackNet(L, seed, width = 6) {   // 1 input, L weight layers, 1 output
    const K = root.Kit || require('./sim-kit.js'), r = K.rng(seed), sizes = [1]; for (let i = 1; i < L; i++) sizes.push(width); sizes.push(1);
    const Ls = []; for (let i = 0; i < L; i++) Ls.push({ W: Array.from({ length: sizes[i + 1] }, () => Array.from({ length: sizes[i] }, () => r.n() * Math.sqrt(2 / sizes[i]))), b: Array.from({ length: sizes[i + 1] }, () => r.n() * 0.9) });
    return (x, act) => { let a = [x]; Ls.forEach((l, i) => { a = l.W.map((w, j) => { const z = w.reduce((s, v, k) => s + v * a[k], 0) + l.b[j]; return i === L - 1 ? z : act(z); }); }); return a[0]; };
  }
  function pieces(f, x0, x1, n = 4000) {     // straight pieces of a piecewise-linear f, counted from changes of slope
    const h = (x1 - x0) / n; let last = null, c = 1, run = 0;
    for (let i = 0; i < n; i++) { const s = (f(x0 + (i + 1) * h) - f(x0 + i * h)) / h; if (last !== null && Math.abs(s - last) > 1e-6 * (1 + Math.abs(s))) { if (!run) c++; run = 1; } else run = 0; last = s; }
    return c;
  }
  const NOISE = {
    gauss: { p: r => Math.exp(-r * r / 2) / Math.sqrt(2 * Math.PI), k: 0.5 * Math.log(2 * Math.PI) },
    laplace: { p: r => Math.exp(-Math.abs(r)) / 2, k: Math.log(2) }
  };
  W.c6clib = { digitNet, DIG, foldAt, foldScore, foldLine, arc, tentK, stackNet, pieces, NOISE, softmax };
  if (typeof document === 'undefined') return;
  const K = root.Kit, { f1, num, lin, curve, poly } = K;

  /* =============================== c6digit =============================== */
  W.c6digit = function (el) {
    const ui = K.bench(el, 'A trained network: 64 pixels, 12 hidden neurons, 10 outputs. Draw in the grid, or pick a digit.');
    const s = K.svg(ui.vis, 620, 400, '', 17.5), cs = 25, gx = 8, gy = 100, hx = 330, ox = 500;
    s.el.style.touchAction = 'pan-y';
    const hy = j => 32 + j * 30.5, oy = k => 40 + k * 36;
    let x = DIG[3].slice(), net = digitNet(x), sel = -1, stage = 3, paint = false, keys = null;
    ui.panel.append(K.mk('div', 'kit-lab', 'Load a handwritten digit'));
    const pick = K.seg(ui.panel, 'Load a handwritten digit', '0123456789'.split(''), 3, k => { x = DIG[k].slice(); update(); go(); });
    const P = K.player(el, (() => { let hold = 0; return dt => { hold += dt; const st = Math.min(3, hold / 0.9); if (st !== stage) { stage = st; draw(); } if (st >= 3) { hold = 0; return false; } }; })());
    const go = () => { if (K.reduced()) { stage = 3; draw(); return; } stage = 0; draw(); P.start(); };
    K.btns(ui.panel, [['Send it through', true, go], ['Clear and draw', false, () => { P.stop(); stage = 3; x = x.map(() => 0); pick.set(-1); update(); }]]);
    const m = K.metrics(ui.panel, ['Prediction', 'Probability', 'Active hidden']);
    const n = K.note(ui.panel, 6.2);
    function update() { net = digitNet(x); draw(); }
    function draw() {
      const e1 = Math.min(1, stage), e2 = Math.min(1, Math.max(0, stage - 1)), e3 = Math.min(1, Math.max(0, stage - 2)), hm = Math.max(1e-6, ...net.h);
      let o = `<text x="${gx}" y="${gy - 34}" class="h ink">Input: 8 × 8 pixels</text><text x="${gx}" y="${gy - 14}" class="sm">${sel < 0 ? 'draw here' : 'what neuron ' + (sel + 1) + ' looks for'}</text>`;
      for (let i = 0; i < 64; i++) {
        const cx = gx + (i % 8) * cs, cy = gy + (i >> 3) * cs, v = x[i];
        o += `<rect x="${cx}" y="${cy}" width="${cs - 1}" height="${cs - 1}" rx="3" style="fill:color-mix(in srgb, var(--ink) ${Math.round(v * 100)}%, var(--sunk));stroke:var(--line);stroke-width:.6"/>`;
        if (sel >= 0) { const w = W1[sel][i] / 20; o += `<rect x="${cx + 5}" y="${cy + 5}" width="${cs - 11}" height="${cs - 11}" rx="2" style="fill:var(--p-${w > 0 ? 'blue' : 'orange'});opacity:${f1(Math.min(1, Math.abs(w)) * 10) / 10}"/>`; }
      }
      net.h.forEach((a, j) => {   // the 64 weights of a neuron drawn as one band
        const on = a / hm, y = hy(j), op = (0.07 + 0.4 * on * e1) * (sel < 0 || sel === j ? 1 : 0.25);
        o += `<path d="M${gx + 8 * cs} ${gy + 2}L${hx - 12} ${y}L${gx + 8 * cs} ${gy + 8 * cs - 2}Z" style="fill:var(--p-blue);opacity:${op * 0.22}"/>`;
      });
      net.z.forEach((_, k) => net.h.forEach((a, j) => {
        const w = W2[k][j] / 20, c = Math.abs(w * a) / 3.5;
        if (sel >= 0 && sel !== j) return;
        if (c > 0.04) o += `<path d="M${hx + 12} ${hy(j)}L${ox - 12} ${oy(k)}" style="stroke:var(--p-${w > 0 ? 'blue' : 'orange'});stroke-width:${f1(0.6 + 3 * Math.min(1, c))};opacity:${f1(Math.min(0.75, 0.15 + c) * e2 * 10) / 10};fill:none"/>`;
      }));
      net.h.forEach((a, j) => { const q = Math.round(100 * a / hm * e1); o += `<g class="p-blue hit" data-h="${j}"><circle cx="${hx}" cy="${hy(j)}" r="12" class="ps" style="fill:color-mix(in srgb, var(--p-blue) ${q}%, var(--surface));stroke-width:${sel === j ? 4 : 1.6}"/><rect x="${hx - 22}" y="${hy(j) - 15}" width="44" height="30" fill="transparent"/></g>`; });
      const best = net.p.indexOf(Math.max(...net.p));
      net.p.forEach((p, k) => {
        const win = k === best && e3 >= 1, w = 74 * p * e3;
        o += `<g class="p-${win ? 'green' : 'slate'}"><circle cx="${ox}" cy="${oy(k)}" r="13" class="pf"/><text x="${ox}" y="${oy(k) + 5}" text-anchor="middle" class="h ink">${k}</text><rect x="${ox + 20}" y="${oy(k) - 8}" width="${f1(Math.max(1, w))}" height="16" rx="3" class="pd"/></g>`;
      });
      o += `<text x="${hx}" y="395" text-anchor="middle" class="sm">12 hidden (ReLU)</text><text x="${ox + 40}" y="${oy(9) + 32}" text-anchor="middle" class="sm">10 outputs (softmax)</text>`;
      s.set(o);
      const act = net.h.filter(a => a > 0).length, ink = x.some(v => v > 0);
      (keys || s).label(`A digit network. ${ink ? 'It reads the drawing as ' + best + ' with probability ' + num(net.p[best]) : 'The grid is empty'}.`);
      m.set(ink ? String(best) : '–', ink ? num(net.p[best]) : '–', act + ' of 12');
      if (sel >= 0) n.innerHTML = `<b>Hidden neuron ${sel + 1}</b>, activation ${num(net.h[sel])}. Blue pixels push it up, orange ones push it down. Nobody chose this pattern: training did. Click it again to let go.`;
      else if (stage < 1) n.innerHTML = '<b>Layer 1.</b> Each hidden neuron takes a weighted sum of all 64 pixels, adds its bias and applies ReLU.';
      else if (stage < 2) n.innerHTML = `<b>Layer 2.</b> Each output takes a weighted sum of the 12 activations. Blue lines add evidence, orange lines remove it.`;
      else if (stage < 3) n.innerHTML = '<b>Softmax.</b> Ten scores become ten probabilities that sum to 1.';
      else if (!ink) n.innerHTML = 'Draw a digit with the mouse, a finger or a pen. The whole network runs again after every stroke.';
      else { const o2 = net.p.map((p, k) => [p, k]).sort((a, b) => b[0] - a[0]); n.innerHTML = `It says <b>${best}</b>; second choice ${o2[1][1]} (${num(o2[1][0])}). That took 888 multiplications. Click a hidden neuron to see the pattern it looks for, or draw something that is not a digit: it still has to answer.`; }
    }
    const cell = e => { const q = s.at(e), c = Math.floor((q[0] - gx) / cs), r = Math.floor((q[1] - gy) / cs); return c >= 0 && c < 8 && r >= 0 && r < 8 ? [r, c] : null; };
    const dab = e => { const q = cell(e); if (q) dabAt(q); };
    const dabAt = q => { const [r, c] = q; x[r * 8 + c] = 1; [[0, 1], [0, -1], [1, 0], [-1, 0]].forEach(([a, b]) => { const R = r + a, C = c + b; if (R >= 0 && R < 8 && C >= 0 && C < 8) x[R * 8 + C] = Math.max(x[R * 8 + C], 0.3); }); pick.set(-1); update(); };
    s.el.addEventListener('pointerdown', e => {
      const h = e.target.closest('[data-h]'); if (h) { sel = sel === +h.dataset.h ? -1 : +h.dataset.h; draw(); return; }
      if (!cell(e)) return; e.preventDefault(); P.stop(); stage = 3; sel = -1; paint = true; try { s.el.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ } dab(e);
    });
    s.el.addEventListener('pointermove', e => { if (paint) dab(e); });
    ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(t => s.el.addEventListener(t, () => { paint = false; }));
    s.el.addEventListener('touchstart', e => { const t = e.touches[0]; if (t && cell(t)) e.preventDefault(); }, { passive: false });   // drawing must not scroll the page
    let kc = [3, 3];           // the square the keys are on: row, column
    keys = root.GD.keys(s.el, {
      text: 'Arrow keys move over the 8 × 8 grid, Enter draws there.',
      at() {
        const M = s.el.getScreenCTM(), b = s.el.getBoundingClientRect(), k = M.a;
        return [M.e - b.left + k * (gx + (kc[1] + 0.5) * cs - 0.5), M.f - b.top + k * (gy + (kc[0] + 0.5) * cs - 0.5), k * cs / 2 + 2];
      },
      move(dx, dy, big) { const k = big ? 4 : 1; kc = [Math.max(0, Math.min(7, kc[0] - dy * k)), Math.max(0, Math.min(7, kc[1] + dx * k))]; },
      act() { P.stop(); stage = 3; sel = -1; dabAt(kc); },
      say() { const best = net.p.indexOf(Math.max(...net.p)); return `Row ${kc[0] + 1}, column ${kc[1] + 1}, ${x[kc[0] * 8 + kc[1]] > 0.5 ? 'drawn' : 'empty'}. ${x.some(v => v > 0) ? 'It reads ' + best : 'The grid is empty'}`; }
    });
    K.seg(ui.panel, 'Show the weights of one hidden neuron', ['Drawing'].concat(Array.from({ length: 12 }, (_, j) => String(j + 1))), 0, i => { sel = i - 1; draw(); }).box.style.fontSize = '.8em';
    draw();
    const io = K.whenSeen(el, go);
    return { redraw() {}, onSlide() { go(); }, destroy() { io.disconnect(); P.destroy(); } };
  };

  /* =============================== c6fold =============================== */
  W.c6fold = function (el) {
    const ui = K.bench(el, 'Two arcs that no straight line separates, and a trained layer of two tanh neurons.');
    const s = K.svg(ui.vis, 560, 420, '', 18);
    const STG = ['Input', 'Turn, stretch', 'Shift', 'Squash'], TX = [
      '<b>Input plane.</b> The rose arc curls around the blue one, so no straight line separates them. The green curve is what the finished network will draw.',
      '<b>Multiply by W.</b> The plane turns and stretches. Straight lines stay straight, so the arcs are still tangled. (The picture is zoomed out to fit.)',
      '<b>Add the bias b.</b> The whole plane slides. Still nothing a single line could not have done before.',
      '<b>Apply tanh.</b> Now space bends: everything far away is squeezed against the edges of a square. The arcs come apart, and the output neuron needs <b>one straight line</b>.'];
    const ln = foldLine(), hv = [1.25, 7.2, 7.2, 1.18];
    let t = 0;
    const sl = K.slider(ui.panel, 'Move through the layer', { min: 0, max: 3, step: 0.01, value: 0, fmt: v => STG[Math.round(v)] }, v => { P.stop(); t = v; draw(); });
    const sg = K.seg(ui.panel, 'Stage', STG, 0, i => { P.stop(); t = i; sl.set(t); draw(); });
    const P = K.player(el, dt => { const near = Math.abs(t - Math.round(t)) < 0.02; hold = near ? hold + dt : 0; if (near && hold < 0.7 && t < 3) { return; } t = Math.min(3, t + dt * 0.55 + (near ? 0.021 : 0)); sl.set(t); draw(); return t < 3; });
    let hold = 0;
    const replay = () => { if (K.reduced()) { t = 3; sl.set(t); draw(); return; } t = 0; hold = 0; sl.set(0); draw(); P.start(); };
    K.btns(ui.panel, [['Replay', true, replay]]);
    const n = K.note(ui.panel, 8.2);
    const m = K.metrics(ui.panel, ['On the right side of the green line']); m.set([0, 1].reduce((c, k) => { for (let i = 0; i < 20; i++) c += (foldScore(arc(k, -1 + 2 * i / 19)) > 0) === !!k; return c; }, 0) + ' of 40');
    function draw() {
      const i = Math.min(2, Math.floor(t)), fr = t - i, v = hv[i] * Math.pow(hv[i + 1] / hv[i], fr), S = 200 / v, X = q => 280 + S * q[0], Y = q => 210 - S * q[1];
      const line = (pts, cls) => `<path d="${poly(pts.map(p => { const q = foldAt(p, t); return [X(q), Y(q)]; }))}" class="${cls}"/>`;
      let o = '<defs><clipPath id="c6foldclip"><rect x="60" y="5" width="440" height="410" rx="8"/></clipPath></defs><rect x="60" y="5" width="440" height="410" rx="8" style="fill:var(--sunk)"/><g clip-path="url(#c6foldclip)"><g class="p-slate">';
      for (let g = -6; g <= 6; g++) { const c = g * 0.2, A = [], B = []; for (let k = 0; k <= 40; k++) { const u = -1.2 + 2.4 * k / 40; A.push([c, u]); B.push([u, c]); } o += line(A, 'ps thin') + line(B, 'ps thin'); }
      o += `</g><g class="p-green">${line(ln, 'ps thick')}</g>`;
      [0, 1].forEach(k => { o += `<g class="p-${k ? 'blue' : 'rose'}">`; for (let j = 0; j < 20; j++) { const q = foldAt(arc(k, -1 + 2 * j / 19), t); o += `<circle cx="${f1(X(q))}" cy="${f1(Y(q))}" r="6.5" class="pd" style="stroke:var(--surface);stroke-width:1.5"/>`; } o += '</g>'; });
      o += '</g>';
      s.set(o); s.label('Stage: ' + STG[Math.round(t)]);
      const r = Math.round(t); sg.set(r); n.innerHTML = TX[r];
    }
    draw(); const io = K.whenSeen(el, replay);
    return { redraw() {}, onSlide() { replay(); }, destroy() { io.disconnect(); P.destroy(); } };
  };

  /* =============================== c6tent =============================== */
  W.c6tent = function (el) {
    const ui = K.bench(el, 'Each layer applies the same fold, made of two ReLU units, to the output of the layer before.');
    const s = K.svg(ui.vis, 580, 400, '', 18);
    let k = 1, shown = 1;
    const sl = K.slider(ui.panel, 'Layers k', { min: 1, max: 7, value: 1 }, v => { k = v; P.stop(); shown = k; draw(); });
    const P = K.player(el, dt => { shown = Math.min(k, shown + dt * 1.6); draw(); return shown < k; });
    K.btns(ui.panel, [['Add a layer', true, () => { k = k >= 7 ? 1 : k + 1; sl.set(k); if (K.reduced() || k === 1) { shown = k; draw(); } else { shown = k - 1; P.start(); } }]]);
    const m = K.metrics(ui.panel, ['Straight pieces', 'Units, deep', 'Units, one layer']);
    const n = K.note(ui.panel, 8);
    function draw() {
      const X = lin(0, 1, 50, 560), Y = lin(0, 1, 235, 25), b = Math.floor(shown), fr = shown - b, N = 1024;
      let d = ''; for (let i = 0; i <= N; i++) { const x = i / N, y0 = tentK(x, b), y = fr ? y0 + fr * (tent(y0) - y0) : y0; d += (i ? 'L' : 'M') + f1(X(x)) + ' ' + f1(Y(y)); }
      const deep = 2 * k, wide = Math.pow(2, k) - 1, bx = lin(0, 127, 0, 400);
      s.set(`<path d="M50 20V235H565" class="axis"/><text x="42" y="${Y(1) + 5}" text-anchor="end" class="sm">1</text><text x="42" y="240" text-anchor="end" class="sm">0</text><text x="560" y="255" text-anchor="end" class="sm">input x from 0 to 1</text>
        <g class="p-purple"><path d="${d}" class="ps"/></g>
        <text x="10" y="300" class="h ink">Deep</text><g class="p-purple"><rect x="105" y="283" width="${f1(bx(deep))}" height="24" rx="4" class="pd"/><text x="${f1(115 + bx(deep))}" y="301" class="pt h">${deep} units in ${k} layer${k > 1 ? 's' : ''}</text></g>
        <text x="10" y="346" class="h ink">One layer</text><g class="p-orange"><rect x="105" y="329" width="${f1(bx(wide))}" height="24" rx="4" class="pd"/><text x="${f1(k > 5 ? 95 + bx(wide) : 115 + bx(wide))}" y="${k > 6 ? 375 : 347}" ${k > 5 ? 'text-anchor="end"' : ''} class="h ${k > 5 && k < 7 ? '' : 'pt'}" ${k === 6 ? 'style="fill:var(--surface)"' : ''}>${wide} unit${wide > 1 ? 's' : ''}</text></g>`);
      s.label(`${k} layers of two units make ${Math.pow(2, k)} straight pieces. One hidden layer needs ${wide} units for the same curve.`);
      m.set(String(Math.pow(2, k)), String(deep), String(wide));
      n.innerHTML = k === 1 ? '<b>One fold.</b> Two ReLU units fold the interval in half: 2 pieces. For this curve depth has no advantage yet. Add a layer.' : k <= 2 ? '<b>A fold of a fold.</b> The second layer folds what the first one already folded, so the pieces double: 4.' :
        `<b>Each layer doubles the pieces; each extra unit in one layer adds at most one.</b> ${Math.pow(2, k)} pieces need ${deep} units when stacked and at least ${wide} side by side.`;
    }
    draw(); return { redraw() {}, destroy() { P.destroy(); } };
  };

  /* =============================== c6stack =============================== */
  W.c6stack = function (el) {
    const ui = K.bench(el, 'A network with random weights: one input x, layers of six units, one output.');
    const s = K.svg(ui.vis, 580, 390, '', 18), ACT = [z => z, relu, Math.tanh], NM = ['none', 'ReLU', 'tanh'];
    let L = 3, a = 0, seed = 7;
    ui.panel.append(K.mk('div', 'kit-lab', 'Activation between the layers'));
    K.seg(ui.panel, 'Activation between the layers', ['None', 'ReLU', 'Tanh'], 0, i => { a = i; draw(); });
    K.slider(ui.panel, 'Layers with weights', { min: 1, max: 8, value: 3 }, v => { L = v; draw(); });
    K.btns(ui.panel, [['New random weights', true, () => { seed += 1; draw(); }]]);
    const m = K.metrics(ui.panel, ['Weights and biases', 'Straight pieces']); const n = K.note(ui.panel, 7);
    function draw() {
      const net = stackNet(L, seed), f = x => net(x, ACT[a]), xs = [], ys = []; for (let i = 0; i <= 400; i++) { xs.push(-3 + 6 * i / 400); ys.push(f(xs[i])); }
      let lo = Math.min(...ys), hi = Math.max(...ys); const c = (lo + hi) / 2, h = Math.max(0.4, (hi - lo) / 2) * 1.12; lo = c - h; hi = c + h;
      const X = lin(-3, 3, 20, 560), Y = lin(lo, hi, 285, 15);
      const bx = Math.min(58, 420 / (L + 1)); let row = '';
      for (let i = 0; i < L; i++) { const x = 90 + i * (bx + 6); row += `<g class="p-blue"><rect x="${x}" y="332" width="${bx - 14}" height="36" rx="5" class="pf"/><text x="${x + (bx - 14) / 2}" y="355" text-anchor="middle" class="pt sm">W${i + 1}</text></g>`; if (i < L - 1) row += a ? `<g class="p-orange"><circle cx="${x + bx - 4}" cy="350" r="8" class="pd"/></g>` : `<path d="M${x + bx - 13} 350h18" class="axis"/>`; }
      s.set(`<rect x="20" y="15" width="540" height="270" rx="8" style="fill:var(--sunk)"/><path d="M${X(0)} 15V285" class="grid"/><text x="555" y="304" text-anchor="end" class="sm">input x, from −3 to 3</text><g class="p-${a ? 'purple' : 'slate'}"><path d="${poly(xs.map((x, i) => [X(x), Y(ys[i])]))}" class="ps thick"/></g><text x="20" y="355" class="h ink">Layers</text>${row}`);
      const par = L === 1 ? 2 : 12 + (L - 2) * 42 + 7, slope = f(1) - f(0), b0 = f(0), pc = a === 2 ? 'smooth curve' : String(a ? pieces(f, -3, 3) : 1);
      s.label(a ? `With ${NM[a]} the output is a bent curve.` : 'Without an activation the output is a straight line.');
      m.set(String(par), pc);
      n.innerHTML = L === 1 ? '<b>One layer</b> has nothing between layers, so it is a straight line with or without the activation. Add layers.' :
        a === 0 ? `<b>${L} layers, ${par} parameters, and still a straight line:</b> y = ${num(slope)}x ${b0 < 0 ? '−' : '+'} ${num(Math.abs(b0))}. Two numbers could replace all of them.` :
        a === 1 ? '<b>Every ReLU can add a corner.</b> The output is made of straight pieces, and the next layer can bend each of them again.' : '<b>Tanh bends smoothly.</b> The curve now has turns that no straight line, and no stack of linear layers, can follow.';
    }
    draw(); return { redraw() {}, destroy() {} };
  };

  /* =============================== c6soft =============================== */
  W.c6soft = function (el) {
    const ui = K.bench(el, 'Three logits become three probabilities: exponentiate, then divide by the sum.');
    const s = K.svg(ui.vis, 600, 330, '', 17), CL = ['cat', 'dog', 'bird'], CO = ['blue', 'orange', 'teal'];
    let z = [2, 1, 0.1];
    const sl = CL.map((c, i) => K.slider(ui.panel, `Logit of “${c}”`, { min: -5, max: 8, step: 0.1, value: z[i], fmt: v => num(v, 1) }, v => { z[i] = v; draw(); }));
    const put = v => { z = v; sl.forEach((q, i) => q.set(z[i])); draw(); };
    K.btns(ui.panel, [['Add 1 to all three', true, () => { if (Math.max(...z) <= 7) put(z.map(v => +(v + 1).toFixed(1))); else put([2, 1, 0.1]); }], ['Double all three', false, () => { const d = z.map(v => +(2 * v).toFixed(1)); if (d.every(v => v <= 8 && v >= -5)) put(d); else put([2, 1, 0.1]); }], ['Reset', false, () => put([2, 1, 0.1])]]);
    const n = K.note(ui.panel, 5.8); let last = null;
    function draw() {
      const e = z.map(Math.exp), sum = e.reduce((a, b) => a + b, 0), p = e.map(v => v / sum), em = Math.max(...e); let o = '';
      [['logit z', 60], ['exponential, e to the z', 215], ['probability p', 420]].forEach(([t, x]) => { o += `<text x="${x}" y="22" class="h ink">${t}</text>`; });
      CL.forEach((c, i) => {
        const y = 45 + i * 84, x0 = 118, zw = 5 * Math.abs(z[i]);
        o += `<g class="p-${CO[i]}"><text x="6" y="${y + 33}" class="pt h">${c}</text><path d="M${x0} ${y}v52" class="axis"/><rect x="${f1(z[i] < 0 ? x0 - zw : x0)}" y="${y + 8}" width="${f1(Math.max(1, zw))}" height="36" rx="4" class="pf"/><text x="${x0}" y="${y + 68}" text-anchor="middle" class="ink">${num(z[i], 1)}</text>
          <rect x="215" y="${y + 8}" width="${f1(Math.max(1, 150 * e[i] / em))}" height="36" rx="4" class="pf"/><text x="215" y="${y + 68}" class="ink">${K.sci(e[i])}</text>
          <rect x="420" y="${y + 8}" width="${f1(Math.max(1, 165 * p[i]))}" height="36" rx="4" class="pd"/><text x="420" y="${y + 68}" class="h ink">${num(p[i], 3)}</text></g>`;
      });
      o += `<text x="215" y="318" class="sm">sum = ${K.sci(sum)}</text><text x="420" y="318" class="sm">sum = 1</text>`;
      s.set(o); s.label('Probabilities ' + p.map((v, i) => CL[i] + ' ' + num(v, 3)).join(', '));
      const same = last && last.p.every((v, i) => Math.abs(v - p[i]) < 1e-6) && last.z.some((v, i) => Math.abs(v - z[i]) > 1e-6), srt = p.slice().sort((a, b) => b - a), w = p.indexOf(srt[0]);
      n.innerHTML = same ? '<b>Nothing changed on the right.</b> Adding the same number to every logit multiplies every exponential by the same factor, and the division cancels it. Only differences matter.' :
        srt[0] - srt[1] < 0.02 ? '<b>A tie.</b> Equal logits share the probability equally.' : `<b>“${CL[w]}” wins with ${num(srt[0], 3)}.</b> ${srt[0] > 0.95 ? 'A gap of a few units in the logits is already near-certainty, because the exponential stretches it.' : 'The largest logit always wins; the exponential decides by how much. Try doubling all three.'}`;
      last = { z: z.slice(), p };
    }
    draw(); return { redraw() {}, destroy() {} };
  };

  /* =============================== c6noise =============================== */
  W.c6noise = function (el) {
    const ui = K.bench(el, 'Left: how probable each error is under a noise model. Right: minus its logarithm, the loss.');
    const s = K.svg(ui.vis, 640, 330, '', 17); let k = 'gauss', r = 2;
    ui.panel.append(K.mk('div', 'kit-lab', 'What you believe about the noise'));
    K.seg(ui.panel, 'Noise model', ['Bell-shaped (Gaussian)', 'Heavy tails (Laplace)'], 0, i => { k = i ? 'laplace' : 'gauss'; draw(); });
    K.slider(ui.panel, 'Error r of one prediction', { min: -4, max: 4, step: 0.1, value: 2, fmt: v => num(v, 1) }, v => { r = v; draw(); });
    const m = K.metrics(ui.panel, ['Density at r', 'Minus its log', 'Loss']); const n = K.note(ui.panel, 7);
    function draw() {
      const N = NOISE[k], g = k === 'gauss', X = lin(-4.2, 4.2, 30, 295), X2 = lin(-4.2, 4.2, 355, 620), Y = lin(0, 0.52, 270, 40), Y2 = lin(0, 9.6, 270, 40), nl = x => -Math.log(N.p(x)), c = g ? 'blue' : 'teal';
      s.set(`<g><path d="M30 270H295M${X(0)} 270V35M355 270H620M${X2(0)} 270V35" class="axis"/></g>
        <text x="162" y="22" text-anchor="middle" class="h ink">probability density of r</text><text x="488" y="22" text-anchor="middle" class="h ink">−ln of it</text>
        <g class="p-${c}"><path d="${curve(N.p, -4.2, 4.2, X, Y, 168)}L295 270L30 270Z" class="pf" style="stroke:none"/><path d="${curve(N.p, -4.2, 4.2, X, Y, 168)}" class="ps thick"/><path d="${curve(nl, -4.2, 4.2, X2, Y2, 168)}" class="ps thick"/></g>
        <g class="p-rose"><path d="M${f1(X(r))} 270V${f1(Y(N.p(r)))}M${f1(X2(r))} 270V${f1(Y2(nl(r)))}" class="ps"/><circle cx="${f1(X(r))}" cy="${f1(Y(N.p(r)))}" r="7" class="pd"/><circle cx="${f1(X2(r))}" cy="${f1(Y2(nl(r)))}" r="7" class="pd"/></g>
        <g class="p-gold">${K.arrow(302, 150, 346, 150, 3, 11)}<text x="324" y="138" text-anchor="middle" class="pt sm">−ln</text></g>
        ${[-4, -2, 0, 2, 4].map(v => `<text x="${X(v)}" y="290" text-anchor="middle" class="sm">${num(v, 0)}</text><text x="${X2(v)}" y="290" text-anchor="middle" class="sm">${num(v, 0)}</text>`).join('')}<text x="162" y="314" text-anchor="middle" class="sm">error r = prediction − target</text><text x="488" y="314" text-anchor="middle" class="sm">error r</text>`);
      const L = g ? r * r / 2 : Math.abs(r); s.label(`${g ? 'Gaussian' : 'Laplace'} noise. At error ${num(r, 1)} the loss is ${num(L)}.`);
      m.set(num(N.p(r), 4), num(nl(r)), num(L));
      n.innerHTML = g ? `−ln of the bell curve is a parabola: <b>r²/2 + ${num(N.k, 3)}</b>. The constant does not depend on the model, so drop it: <b>squared error</b>. An error of 4 is nearly impossible under this belief, so it is charged heavily (8.00).`
        : `−ln of the Laplace density is a V: <b>|r| + ${num(N.k, 3)}</b>. Drop the constant: <b>absolute error</b>. Large errors are expected now and then, so an error of 4 costs only 4.00, not 8.00.`;
    }
    draw(); return { redraw() {}, destroy() {} };
  };

  /* =============================== computed figures =============================== */
  const sig = z => 1 / (1 + Math.exp(-z));
  const block = (c, x, y, w, h, t, sub) => `<g class="p-${c}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="4" class="pf"/>${Array.from({ length: Math.round(h / 22) - 1 }, (_, i) => `<path d="M${x} ${y + 22 * (i + 1)}h${w}" class="ps" style="stroke-width:.7"/>`).join('')}${Array.from({ length: Math.round(w / 22) - 1 }, (_, i) => `<path d="M${x + 22 * (i + 1)} ${y}v${h}" class="ps" style="stroke-width:.7"/>`).join('')}<text x="${x + w / 2}" y="${y - 12}" text-anchor="middle" class="pt h">${t}</text><text x="${x + w / 2}" y="${y + h + 20}" text-anchor="middle" class="sm">${sub}</text></g>`;
  const mini = (x, w, c, t, fn, dfn, foot, y0 = -1.2, y1 = 1.4, top = 34, bot = 150) => {
    const X = lin(-4, 4, x + 8, x + w - 8), Y = lin(y0, y1, bot, top);
    return `<g class="p-${c}"><rect x="${x}" y="${top - 6}" width="${w}" height="${bot - top + 12}" rx="8" style="fill:var(--sunk)"/><path d="M${x + 8} ${f1(Y(0))}H${x + w - 8}M${X(0)} ${top}V${bot}" class="grid"/>${dfn ? `<path d="${curve(dfn, -4, 4, X, Y, 160)}" class="ps dash" style="stroke-width:2"/>` : ''}<path d="${curve(fn, -4, 4, X, Y, 320)}" class="ps thick"/><text x="${x + w / 2}" y="18" text-anchor="middle" class="pt h">${t}</text>${foot.map((q, i) => `<text x="${x + w / 2}" y="${bot + 28 + i * 18}" text-anchor="middle" class="sm ink">${q}</text>`).join('')}</g>`;
  };
  const FIGS = {
    shapes: { w: 760, h: 196, label: 'Layer with 3 inputs and 4 neurons: a 4 by 3 weight matrix times 3 inputs, plus 4 biases, gives 4 pre-activations, then 4 activations.', draw: () =>
      block('teal', 60, 50, 66, 88, 'W', '4 × 3') + '<text x="150" y="99" text-anchor="middle" class="h ink">·</text>' + block('blue', 172, 61, 22, 66, 'a', '3 inputs') + '<text x="235" y="99" text-anchor="middle" class="h ink">+</text>' + block('gold', 270, 50, 22, 88, 'b', '4') + '<text x="330" y="99" text-anchor="middle" class="h ink">=</text>' + block('purple', 368, 50, 22, 88, 'z', '4') + `<g class="p-orange">${K.arrow(420, 94, 490, 94, 3, 11)}<text x="455" y="80" text-anchor="middle" class="pt h">f</text></g>` + block('green', 520, 50, 22, 88, 'a, new', '4 outputs')
      + '<text x="590" y="84" class="sm">3 columns meet 3 inputs.</text><text x="590" y="106" class="sm">4 rows give 4 outputs.</text>' },
    want: { w: 760, h: 200, label: 'Identity stacks collapse; the step has slope zero; the sigmoid is flat at both ends; ReLU has slope one for positive inputs.', draw: () =>
      mini(5, 178, 'slate', 'Identity', z => z / 3, z => 1 / 3, ['not nonlinear:', 'layers collapse']) + mini(195, 178, 'rose', 'Step', z => z >= 0 ? 1 : 0, z => 0, ['slope 0 everywhere:', 'nothing to follow']) + mini(385, 178, 'gold', 'Sigmoid', sig, z => sig(z) * (1 - sig(z)), ['slope small,', 'flat at both ends']) + mini(575, 178, 'green', 'ReLU', z => relu(z) / 3, z => z > 0 ? 1 / 3 : 0, ['constant slope for z > 0,', 'cheap']) },
    smooth: { w: 760, h: 185, label: 'Step, sigmoid and tanh, each with its slope drawn dashed.', max: 11, draw: () =>
      mini(10, 236, 'slate', 'Step', z => z >= 0 ? 1 : 0, z => 0, ['slope 0']) + mini(262, 236, 'gold', 'Sigmoid', sig, z => sig(z) * (1 - sig(z)), ['slope at most 0.25']) + mini(514, 236, 'teal', 'Tanh', Math.tanh, z => 1 - Math.tanh(z) ** 2, ['slope at most 1']) },
    chain: { w: 760, h: 190, label: 'The best gradient that can pass through five sigmoid layers: 1, 0.25, 0.0625, 0.0156, 0.0039, 0.00098. Through active ReLU units it stays 1.', max: 11, draw: () => {
      let o = '<text x="8" y="66" class="h ink">Sigmoid</text><text x="8" y="146" class="h ink">ReLU, active</text>';
      for (let i = 0; i <= 5; i++) { const v = Math.pow(0.25, i), x = 690 - i * 108, h = 46 * Math.pow(v, 0.28); o += `<g class="p-orange"><rect x="${x - 23}" y="${f1(62 - h / 2)}" width="46" height="${f1(h)}" rx="4" class="${i ? 'pf' : 'pd'}"/></g><text x="${x}" y="104" text-anchor="middle" class="sm ink">${i < 4 ? num(v, i < 3 ? [0, 2, 4][i] : 4) : num(v, 4)}</text><g class="p-green"><rect x="${x - 23}" y="119" width="46" height="46" rx="4" class="${i ? 'pf' : 'pd'}"/></g><text x="${x}" y="184" text-anchor="middle" class="sm ink">1</text>`; if (i) o += `<text x="${x + 54}" y="67" text-anchor="middle" class="sm">←</text><text x="${x + 54}" y="147" text-anchor="middle" class="sm">←</text>`; }
      return o + '<text x="690" y="24" text-anchor="middle" class="sm">output</text><text x="150" y="24" text-anchor="middle" class="sm">5 layers back</text>'; } },
    residuals: { w: 760, h: 210, label: 'Left: predictions on a line, with the error of each point drawn as a stick. Right: the average loss as one point on the cost curve.', max: 12, draw: () => {
      const xs = [0.6, 1.4, 2.2, 3, 3.8, 4.6], ys = [1.3, 1.1, 2.4, 2.2, 3.5, 3.1], w = 0.4, w2 = 0.68, b = 0.4, X = lin(0, 5, 40, 330), Y = lin(0, 4, 180, 15), C = u => xs.reduce((q, x, i) => q + (u * x + b - ys[i]) ** 2, 0) / 6, X2 = lin(0.1, 1.1, 440, 740), Y2 = lin(0, 3.2, 180, 15);
      return `<path d="M40 15V180H335M440 15V180H745" class="axis"/><g class="p-blue"><path d="M${X(0)} ${f1(Y(b))}L${X(5)} ${f1(Y(5 * w + b))}" class="ps thick"/></g><g class="p-rose">${xs.map((x, i) => `<path d="M${f1(X(x))} ${f1(Y(ys[i]))}V${f1(Y(w * x + b))}" class="ps thick"/>`).join('')}</g><g class="p-slate">${xs.map((x, i) => `<circle cx="${f1(X(x))}" cy="${f1(Y(ys[i]))}" r="6" class="pd"/>`).join('')}</g><text x="190" y="203" text-anchor="middle" class="sm">each stick: one loss</text><g class="p-gold">${K.arrow(348, 95, 415, 95, 3, 11)}<text x="381" y="82" text-anchor="middle" class="pt sm">average</text></g><g class="p-purple"><path d="${curve(C, 0.12, 1.09, X2, Y2)}" class="ps thick"/></g><g class="p-rose"><circle cx="${f1(X2(w))}" cy="${f1(Y2(C(w)))}" r="8" class="pd"/><text x="${f1(X2(w) + 14)}" y="${f1(Y2(C(w)) - 6)}" class="pt sm">this line: ${num(C(w))}</text></g><text x="592" y="203" text-anchor="middle" class="sm">cost L for every slope θ</text>`; } },
    squares: { w: 760, h: 176, label: 'Errors of 0.5, 1, 2 and 6 drawn as lengths and as squares. The square of the error of 6 has 36 times the area of the square of 1.', max: 10, draw: () => {
      const u = 23; let x = 60, o = '<text x="4" y="166" class="sm">|r|</text><text x="4" y="110" class="sm">r²</text>';
      [0.5, 1, 2, 6].forEach((r, i) => { const w = r * u, c = ['teal', 'blue', 'gold', 'rose'][i]; o += `<g class="p-${c}"><rect x="${x}" y="${145 - w}" width="${w}" height="${w}" class="pf"/>${r >= 2 ? Array.from({ length: r - 1 }, (_, k) => `<path d="M${x + (k + 1) * u} ${145 - w}v${w}M${x} ${145 - (k + 1) * u}h${w}" class="ps" style="stroke-width:.6"/>`).join('') : ''}<path d="M${x} 162h${w}" class="ps" style="stroke-width:7"/><text x="${x + w + 10}" y="${r === 6 ? 80 : 141}" class="pt h">${r * r}</text><text x="${x + w + 10}" y="167" class="sm">${r}</text></g>`; x += w + 88; });
      return o + `<text x="${x - 36}" y="60" class="sm ink">One error of 6 has the area</text><text x="${x - 36}" y="80" class="sm ink">of 36 errors of 1.</text>`; } },
    ce: { w: 760, h: 190, label: 'Probabilities 0.7, 0.2 and 0.1 against a one-hot label. Only the bar of the true class counts: minus the log of 0.7 is 0.357, of 0.1 is 2.303.', max: 11, draw: () => {
      const p = [0.7, 0.2, 0.1], side = (x0, t, c) => `<text x="${x0}" y="20" class="h ink">Class ${t + 1} is correct</text>` + p.map((v, i) => `<g class="p-${i === t ? c : 'slate'}" ${i === t ? '' : 'opacity=".45"'}><rect x="${x0 + i * 62}" y="${f1(150 - 140 * v)}" width="44" height="${f1(140 * v)}" rx="3" class="${i === t ? 'pd' : 'pf'}"/><text x="${x0 + 22 + i * 62}" y="${f1(143 - 140 * v)}" text-anchor="middle" class="sm ink">${v}</text><text x="${x0 + 22 + i * 62}" y="170" text-anchor="middle" class="sm">${i === t ? 'y = 1' : 'y = 0'}</text></g>`).join('') + `<g class="p-${c}"><text x="${x0 + 205}" y="86" class="sm">−ln ${p[t]}</text><text x="${x0 + 205}" y="116" class="pt xl">${num(-Math.log(p[t]), 3)}</text></g>`;
      return side(20, 0, 'green') + side(410, 2, 'rose'); } }
  };
  W.c6fig = function (el) { return K.figure(el, FIGS[el.dataset.fig]); };
})();
