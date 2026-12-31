/* Playgrounds · World of neurons: the mode "Transformer". A small, real GPT (gpt-weights.js, gpt-algo.js: 4 blocks, 4 heads, trained on this
   course's notes) as a tower that is read from the bottom up. The text lies on the ground, every token is a column. Going up: token
   embedding, position, four blocks (normalize, query/key/value, attention, shortcut, normalize, feed-forward, shortcut), the output layer
   and the probabilities of the next token. "Walk through the stages" goes through them one by one; in stages 4 to 8 one block stands open
   and the others stay closed. "Write the next word" sends the chosen token back to the ground and the tower grows by one column.
   Every cell, bar, brightness and number comes from the model's own forward pass on the tokens in the row (at most MAX of them).
   Link: xp = prompt, xh = head, xc = c (draw by chance), xq = stage 1..11, xb = open block 1..4, xs = the token followed (0..; the older
   form token.block opens stage 6 there). A typed prompt never goes into the link. */
(function () {
  'use strict';
  const MAX = 16, TOP = 8, WRITE = 60, DX = 6, G0 = -36, SEEN = 0.04, TRAIL = 24, HB = 6.4, PB = 8;   // HB, PB: height of a bar of 100% (attention, output)
  const PROMPTS = ['A large language model predicts the next', 'We compare queries, keys and', 'The learning rate is too', 'The gradient of the loss tells', 'The network learns the'];
  // the four heads, one color each: the plain link colors pos, ink, gold and c3; c4 is the pale one of the streams
  const HEAD = ['blue', 'teal', 'purple', 'rose'], GAPS = [5, 10, 11, 12], PALE = 13;
  const COL = {
    night: { h: [[0.16, 0.50, 1.0], [0.05, 0.86, 0.72], [0.62, 0.30, 1.0], [1.0, 0.24, 0.50]], street: [0.50, 0.66, 1.0], neu: [1.0, 0.74, 0.24], pale: [0.62, 0.74, 1.0], plus: [0.22, 0.56, 1.0], minus: [1.0, 0.46, 0.14] },
    day: { h: [[0.145, 0.388, 0.922], [0.059, 0.561, 0.518], [0.486, 0.227, 0.929], [0.839, 0.2, 0.424]], street: [0.36, 0.45, 0.62], neu: [0.788, 0.541, 0], pale: [0.42, 0.50, 0.66], plus: [0.12, 0.37, 0.90], minus: [0.86, 0.33, 0.03] }
  };
  // the stages in their order. go: the button that leads there
  const STAGES = [
    { k: 'tok', t: 'Pieces of text', s: 'tokens', go: 'the text' }, { k: 'emb', t: 'Embedding', s: '128 numbers each', go: 'embedding' }, { k: 'pos', t: '+ Position', s: 'its place in the text', go: 'position' },
    { k: 'norm', t: 'Normalize', s: 'layer normalization', go: 'into the block' }, { k: 'qkv', t: 'Query, key, value', s: 'three short lists', go: 'query, key, value' }, { k: 'att', t: 'Attention', s: 'who looks at whom', go: 'attention' },
    { k: 'add', t: '+ Shortcut', s: 'residual connection', go: 'the shortcut' }, { k: 'ffn', t: 'Feed-forward', s: 'a neural network (MLP)', go: 'feed-forward' }, { k: 'rest', t: 'All four blocks', s: 'the same steps, own weights', go: 'all blocks' },
    { k: 'out', t: 'Output layer', s: 'a score for each token', go: 'output layer' }, { k: 'prob', t: 'Probabilities', s: 'softmax', go: 'probabilities' }];
  const AT = Object.fromEntries(STAGES.map((s, i) => [s.k, i])), inBlock = s => s >= AT.norm && s <= AT.ffn;
  // how brightly each floor of the tower shines in each stage; what is not named: LOW below the stage, HIGH above it
  const LOW = 0.26, HIGH = 0.05, SHINE = {
    all: { tok: 1, emb: 0.8, pos: 0.7, sum: 0.8, b0: 1, b1: 1, b2: 1, b3: 1, lnf: 0.9, prob: 1 },
    tok: { tok: 1 }, emb: { tok: 0.9, emb: 1 }, pos: { emb: 0.8, pos: 0.9, sum: 1 }, norm: { sum: 0.6, ln1: 1 }, qkv: { ln1: 0.7, qkv: 1 }, att: { qkv: 0.85, bar: 1, out: 1 },
    add: { ln1: 0.12, qkv: 0.12, bar: 0.18, out: 0.9, add1: 1 }, ffn: { add1: 0.7, ln2: 0.8, neu: 1, add2: 1 }, rest: { b0: 1, b1: 1, b2: 1, b3: 1 }, out: { lnf: 1, prob: 0.9 }, prob: { lnf: 0.5, prob: 1 }
  };
  function css() {
    if (document.getElementById('world-words-style')) return;
    const s = document.createElement('style'); s.id = 'world-words-style'; s.textContent = `
.wo-l.wx-w>span{font:600 15px/1.1 var(--ui);padding:.12em .3em;border-radius:5px}.wo-l.wx-w.new{color:var(--p-gold)}.wo-l.wx-w.part>span::before{content:"";display:inline-block;width:.42em;height:.16em;margin-right:.12em;vertical-align:.28em;background:currentColor;opacity:.55}
.wo-l.wx-w.on>span{background:var(--p-gold);color:#0b0d15;text-shadow:none}.wo[data-sky="day"] .wo-l.wx-w.on>span{color:#fff}
.wo-l.wx-w.tilt>span{font-size:13px;transform:translate(-100%,-50%) rotate(-52deg);transform-origin:100% 50%}
.wo-l.wx-id>span{font:600 12px/1 var(--mono);opacity:.85}
.wo-l.wx-f>span{transform:translate(-100%,-50%);display:grid;grid-template-columns:auto auto;column-gap:.55em;align-items:center;justify-items:end;text-align:right;white-space:normal;width:max-content;max-width:190px;font:700 15px/1.2 var(--ui)}.wo[data-tw="in"] .wo-l.wx-f>span{max-width:172px}.wo-l.wx-f i{grid-row:1/3;grid-column:2;font:700 13px/1 var(--mono);font-style:normal;min-width:1.9em;padding:.42em .3em;text-align:center;border-radius:99px;border:1.5px solid color-mix(in srgb,currentColor 55%,transparent);text-shadow:none}.wo-l.wx-f b,.wo-l.wx-f small{grid-column:1}.wo-l.wx-f small{font:500 12.5px/1.25 var(--ui)}
.wo-l.wx-f.now{color:var(--p-gold)}.wo-l.wx-f.now i{background:var(--p-gold);color:#0b0d15;border-color:var(--p-gold)}.wo[data-sky="day"] .wo-l.wx-f.now i{color:#fff}
.wo-l.wx-r>span{transform:translate(0,-50%);text-align:left;font:600 13.5px/1.25 var(--ui)}.wo-l.wx-r small{font:400 12.5px/1.25 var(--ui)}
.wo-l.wx-b>span{font:600 14px/1.2 var(--ui);transform:translate(-50%,-100%)}.wo-l.wx-b b{display:block;font:700 13px/1.2 var(--mono)}.wo-l.wx-b.win>span{color:var(--p-gold);font-size:17px}
.wo-l.wx-n>span{font:700 12.5px/1 var(--mono);color:var(--c);background:var(--glass);border-radius:5px;padding:.2em .35em;text-shadow:none}.wo-l.wx-q>span{font:700 13px/1 var(--ui)}
.wo-l.wx-fly>span{font:700 26px/1 var(--ui);color:var(--p-gold);text-shadow:0 0 18px color-mix(in srgb,var(--p-gold) 80%,transparent),0 0 4px rgba(0,0,0,.6)}.wo[data-sky="day"] .wo-l.wx-fly>span{text-shadow:0 0 10px #fff,0 0 3px #fff}
.wo-cap .wx-t{display:block;font-weight:600}.wo-cap .wx-say{display:block;margin-top:.15em}
.wx-own{display:flex;gap:6px;margin-top:6px}.wx-own input{flex:1;min-width:0;font:400 13.5px/1.3 var(--ui);padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--surface);color:var(--ink);-webkit-user-select:text;user-select:text}
.wx-map{display:flex;flex-direction:column-reverse;gap:3px}.wx-map button{display:flex;gap:.55em;align-items:center;width:100%;text-align:left;font:600 13px/1.2 var(--ui);color:var(--ink);background:none;border:1px solid color-mix(in srgb,var(--ink) 22%,transparent);border-radius:7px;padding:.34em .55em;cursor:pointer}.wx-map button i{flex:none;font:700 11.5px/1 var(--mono);font-style:normal;color:var(--ink-2);min-width:1.4em}.wx-map button:hover{border-color:var(--ink-2)}
.wx-map button[aria-current]{background:var(--p-gold);border-color:var(--p-gold);color:#0b0d15}.wo[data-sky="day"] .wx-map button[aria-current]{color:#fff}.wx-map button[aria-current] i{color:inherit}
.wx-blk{display:flex;flex-direction:column-reverse;gap:3px;border:1.5px solid var(--p-purple);border-radius:9px;padding:5px}.wx-blk .wx-bh{display:flex;align-items:center;gap:4px;font:600 12.5px/1.2 var(--ui)}.wx-blk .wx-bh span{margin-right:auto}.wx-map .wx-bh button{width:auto;padding:.3em .6em;font-size:12px}.wx-map .wx-bh button[aria-pressed="true"]{background:var(--iv-fill);border-color:var(--iv-fill);color:var(--on-maroon)}
.wx-leg{display:grid;gap:4px;margin:0;padding:0;list-style:none;font:400 13px/1.35 var(--ui)}.wx-leg li{display:flex;gap:.6em;align-items:center}.wx-leg i{flex:none;width:18px;height:4px;border-radius:2px;background:var(--c)}
.wo-mod .wx-note{font-size:12.5px;color:var(--ink-2)}.wo-mod .pg-sel select{width:100%;max-width:100%}
.wx-str{margin:.35em 0 .8em}.wx-str span{display:block;font:600 12.5px/1.4 var(--ui);color:var(--ink-2)}.wx-str svg{display:block;width:100%;height:auto;stroke:none}.wx-sh{display:grid;grid-template-columns:minmax(3.5em,auto) 1fr 3em 3.4em;gap:3px 8px;align-items:center;font:600 12.5px/1.3 var(--ui);margin:.4em 0 .7em}.wx-sh em{font:500 12.5px/1.3 var(--mono);font-style:normal;text-align:right}.wx-sh u{display:block;height:8px;border-radius:2px;background:var(--c);min-width:1px;text-decoration:none}.wx-sh .hd{font:500 12px/1.3 var(--ui);color:var(--ink-2)}
.wx-mx{display:flex;gap:12px;align-items:center;margin:.3em 0 .6em}.wx-mx svg{flex:none;width:124px;height:124px;stroke:none}.wx-mx p{margin:0;font-size:13px}
@media (max-width:760px),(max-height:500px){.wx-own input{font-size:16px}.wo-l.wx-f>span{font-size:12px;column-gap:.35em}.wo-l.wx-f i{font-size:11px;min-width:1.7em;padding:.35em .2em}.wo-l.wx-f small{display:none}.wo-l.wx-f>span,.wo[data-tw="in"] .wo-l.wx-f>span{max-width:104px}.wo-l.wx-w>span{font-size:13px}.wo-l.wx-w.tilt>span{font-size:11.5px}.wo-l.wx-b>span,.wo-l.wx-b b{font-size:12px}.wo-l.wx-n>span{font-size:11px}.wo-l.wx-r>span{font-size:12px}}`;
    document.head.appendChild(s);
  }
  let model = null;

  window.WorldMods = window.WorldMods || {};
  window.WorldMods.words = ctx => {
    const A = window.PGA.gpt, { E, S3, PG, esc, cam, still, snd, clamp, mix, smooth, F, wo } = ctx; css();
    if (!model) model = A.load(window.PG_GPT_WEIGHTS);
    const tk = model.tokenizer, { H, L: B, d: D, dk: DK, F: NF, V } = model.cfg;
    const st = { pr: 0, own: null, head: -1, chance: false, s: -1, b: 0, i: null };            // s: stage (−1: the whole tower), b: block that opens, i: the token followed (null: the last one)
    let text = [], nPrompt = 0, row = [], f = null, top = [], sees = [], r = null;          // text: all ids; row: those in the picture
    let ph = 'rest', pt = 0, pick = 0, auto = false, fresh = 'all', fy = 1e9, slid = false, morph = 1, sky = 'night';
    let R = {}, Bk = [], S = null, hits = [], homeWas = null, running = false, awake = 1, mapEl = null, small = false, win = null;   // win: the columns that a narrow screen shows
    const lvl = {}, n = () => row.length, X = i => (i - (n() - 1) / 2) * DX, col = () => COL[sky], foc = () => (st.i == null || st.s >= AT.rest ? n() - 1 : Math.min(st.i, n() - 1)), open = () => (inBlock(st.s) ? st.b : -1);
    const show = id => { const s = tk.isUnk(id) ? '?' : tk.strs[id].trim(); return s || '␣'; }, part = k => k > 0 && /^[a-z0-9]/i.test(tk.strs[row[k].id] || '');   // the rest of a word gets a small dash in front
    const q = id => `“${esc(show(id))}”`, me = () => q(row[foc()].id), rng = seed => { let a = seed | 0; return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; };
    const words = () => (st.own != null ? st.own : PROMPTS[st.pr]), alpha = (b, h, i, j) => f.layers[b].att[h][i * f.n + j], shows = h => st.head < 0 || st.head === h, poke = () => { awake = 1; };
    // the head that is explained: the picked one, or the one with the strongest look at another piece
    function headOf(b, i) { if (st.head >= 0) return st.head; let m = -1, k = 0; for (let h = 0; h < H; h++) for (let j = 0; j < Math.max(1, i); j++) if (alpha(b, h, i, j) > m) { m = alpha(b, h, i, j); k = h; } return k; }
    const topLook = (b, h, i) => { let k = 0; for (let j = 1; j <= i; j++) if (alpha(b, h, i, j) > alpha(b, h, i, k)) k = j; return k; };

    /* ---------- the model ---------- */
    function compute() {
      const from = Math.max(0, text.length - MAX); row = text.slice(from).map((id, k) => ({ id, neu: from + k >= nPrompt }));
      f = A.forward(model, row.map(t => t.id)); top = A.topTokens(A.logitsAt(f, f.n - 1), TOP);
      sees = A.lens(model, f, f.n - 1, { top: 1 }).filter(s => s.part === 'mlp').map(s => s.top[0]);   // what the output layer would say after each block
    }
    function reset() { text = tk.encode(words()); if (!text.length) text = tk.encode(PROMPTS[0]); nPrompt = text.length; r = rng(7 + st.pr); st.s = -1; st.i = null; auto = false; ph = 'rest'; slid = false; morph = 1; compute(); }

    /* ---------- the scene ---------- */
    const outW = () => Math.max((n() - 1) * DX, 34) + 2, shownBars = () => (small ? 5 : TOP), bx = k => (k - (shownBars() - 1) / 2) * outW() / shownBars();
    const zMax = () => Math.max(1, top[0].z), tall = k => mix(clamp(top[k].z / zMax(), 0.02, 1) * PB * 0.8, Math.max(0.12, PB * top[k].p), morph);
    // most stages show the followed token and its neighbors only, so that the plates are large; attention needs all columns
    const cols = () => (wo.clientWidth <= 760 ? 5 : wo.clientWidth < 1200 && wo.clientWidth > wo.clientHeight ? 4 : 6);
    function setWin() { const k = st.s < 0 ? 'all' : STAGES[st.s].k, c = cols(); win = null; if (['emb', 'pos', 'norm', 'qkv', 'add', 'ffn'].includes(k) && n() > c) { const a = clamp(foc() - c + 2, 0, n() - c); win = [a, a + c - 1]; } }
    function plan() {   // the height of every floor; an open block takes more room than a closed one
      setWin(); const o = open(); let y = G0; R = { tok: y, emb: y + 5, pos: y + 9, sum: y + 13 }; y += 16.2; Bk = [];
      for (let b = 0; b < B; b++) {
        if (b === o) { R.ln1 = y + 3; R.qkv = y + 8.2; R.bar = y + 12.4; R.out = y + 22.6; R.add1 = y + 26.8; R.ln2 = y + 31; R.neu = y + 35.4; R.add2 = y + 39.8; Bk.push({ y0: y, y1: y + 42.2 }); y += 43.8; }
        else { Bk.push({ y0: y, y1: y + 8.8, lo: y + 0.9, hi: y + 5.2, neu: y + 7 }); y += 10; }
      }
      R.lnf = y + 1.8; R.prob = y + 8; R.top = R.prob + PB + 3;
    }
    const arc = k => { const a = [bx(k), R.prob + tall(k) + 1.5, 0], b = [X(n()), R.tok + 1, 0], w = outW() / 2 + 7; return t => { const s = Math.sin(Math.PI * t); return [mix(a[0], b[0], t) + (w - mix(a[0], b[0], 0.5)) * s, mix(a[1], b[1], t), 9 * s]; }; };
    function build(s) {
      sky = s; small = wo.clientWidth <= 760; plan();
      const N = n(), last = N - 1, C = col(), i0 = foc(), o = open(), balls = [], tiles = [], links = [], mt = [], mb = [], ml = [], half = (N - 1) / 2 * DX + 3.9; hits = [];
      const T = (x, y, z, sx, sy, sz, c, fl, i, v, p, a) => { tiles.push({ x, y, z, sx, sy, sz, c }); mt.push({ fl, i, v, p: p || 'n', y, a: a == null ? 1 : a }); };
      const Lk = (a, b, bow, w, gap, fl, i, v, sig, p) => { links.push({ a, b, bow, w, seed: ((links.length * 37) % 97) / 97, gap }); ml.push({ fl, i, v, sig, y: (a[1] + b[1]) / 2, p: p || 'n' }); };
      // a list of numbers as a plate that faces the visitor: blue cells for positive, flat orange ones for negative numbers
      const scale = (M, w, from, len) => { const v = []; for (let i = 0; i < N; i++) for (let k = 0; k < len; k++) v.push(Math.abs(M[i * w + from + k])); v.sort((a, b) => a - b); return v[Math.floor(v.length * 0.96)] || 1; };
      const plate = (fl, x, y, M, at, m, i, nx, ny, pi, p) => {
        for (let k = 0; k < nx * ny; k++) { const v = M[at + k], cx = k % nx, cy = Math.floor(k / nx), pl = v >= 0; T(x + (cx - (nx - 1) / 2) * pi, y + ((ny - 1) / 2 - cy) * pi, 0, pi * 0.42, pi * (pl ? 0.42 : 0.17), 0.12, pl ? C.plus : C.minus, fl, i, 0.2 + 0.8 * Math.pow(Math.min(1, Math.abs(v) / m), 0.7), p); }
        T(x, y, -0.35, nx * pi / 2 + 0.16, ny * pi / 2 + 0.16, 0.12, C.street, fl, i, 0.04, p, 0.6);
      };
      const floor = (fl, y, M, only) => { const m = scale(M, D, 0, 32); for (let i = 0; i < N; i++) if (only == null || only === i) { plate(fl, X(i), y, M, i * D, m, i, 8, 4, 0.57); hits.push({ p: [X(i), y, 0], r: 1.7, l: 1, j: i, s: AT[{ emb: 'emb', pos: 'pos', sum: 'pos', ln1: 'norm', out: 'att', add1: 'add', ln2: 'ffn', add2: 'ffn', lnf: 'out' }[fl]] }); } };
      const up = (x, a, b, fl, i, v, z) => Lk([x, a, z || 0], [x, b, z || 0], 0, 0.13, PALE, fl, i, v == null ? 0.7 : v, 0.4);

      // the token that is followed: a pillar of light behind its column
      const yTop = i0 === last ? R.lnf + 1.4 : Bk[B - 1].y1; T(X(i0), (R.tok - 1 + yTop) / 2, -3.3, 2.8, (yTop - R.tok + 1) / 2, 0.1, C.neu, 'pillar', i0, 0.07, 'x', 0.35);
      for (let i = 0; i < N; i++) { T(X(i), R.tok, 0, 2.7, 0.95, 0.3, row[i].neu ? C.neu : C.street, 'tok', i, 0.26); hits.push({ p: [X(i), R.tok, 0], r: 2, l: 0, j: i, s: 0 }); up(X(i), R.tok + 0.9, R.emb - 1.4, 'emb', i); up(X(i) - 1, R.emb + 1.4, R.sum - 1.4, 'sum', i, 0.5, -1.2); up(X(i) + 1, R.pos + 1.4, R.sum - 1.4, 'sum', i); up(X(i), R.sum + 1.4, Bk[0].y0 + 0.8, 'sum', i); }
      floor('emb', R.emb, f.E); floor('pos', R.pos, f.P); floor('sum', R.sum, f.x0);
      for (let b = 0; b < B; b++) {
        const K = Bk[b], Lb = f.layers[b], fl = 'b' + b, z = 3.4, frame = b === o ? 'frame' : fl;
        for (const y of [K.y0, K.y1]) T(0, y, 0, half, 0.14, z, C.h[2], frame, 0, 0.3, 'x', 0.8); for (const x of [-half, half]) for (const zz of [-z, z]) T(x, (K.y0 + K.y1) / 2, zz, 0.1, (K.y1 - K.y0) / 2, 0.1, C.h[2], frame, 0, 0.45, 'x');
        if (b !== o) {
          hits.push({ p: [0, (K.y0 + K.y1) / 2, 0], r: 4, l: 8, j: b }); T(0, (K.hi + K.neu) / 2 - 0.1, 0, half - 0.3, 0.05, 0.06, C.h[2], fl, 0, 0.5, 'x');
          for (let i = 0; i < N; i++) {
            up(X(i) - 2.8, K.y0 + 0.2, K.y1 - 0.2, fl, i, 0.35, -1); if (b < B - 1) up(X(i), K.y1 + 0.1, Bk[b + 1].y0 - 0.1, fl, i); T(X(i), K.lo, 0, 0.5, 0.14, 0.5, C.street, fl, i, 0.5); T(X(i), K.hi, 0, 0.5, 0.14, 0.5, C.street, fl, i, 0.5);
            const act = Lb.act.subarray(i * NF, i * NF + 6), m = scale(Lb.act, NF, 0, 24); for (let k = 0; k < 6; k++) { balls.push({ x: X(i) + (k - 2.5) * 0.85, y: K.neu + (k % 2 ? 0.3 : -0.3), z: 0, r: 0.5, c: C.h[1] }); mb.push({ fl, i, v: 0.15 + 0.85 * clamp(act[k] / m, 0, 1), y: K.neu }); }
            for (let h = 0; h < H; h++) for (let j = 0; j <= i; j++) { const a = Lb.att[h][i * N + j]; if (a < (i === i0 ? SEEN : 0.16)) continue; Lk([X(j), K.lo + 0.15, 1.5 - h], [X(i), K.hi - 0.15, 1.5 - h], 2.4, 0.16, GAPS[h], fl, i, i === i0 ? 1.15 : 0.34, a, 'h' + h); }
          }
          continue;
        }
        // the open block
        floor('ln1', R.ln1, Lb.ln1.Y); floor('out', R.out, Lb.attOut); floor('add1', R.add1, Lb.xMid); floor('ln2', R.ln2, Lb.ln2.Y); floor('add2', R.add2, Lb.xout);
        const hs = headOf(b, i0), at = hs * DK, mq = scale(Lb.Q, D, at, DK), mk = scale(Lb.K, D, at, DK), mv = scale(Lb.V, D, at, DK), ma = scale(Lb.act, NF, 0, 24);
        for (let i = 0; i < N; i++) {
          const x = X(i), side = x - 3;
          [[Lb.Q, mq, 'q', -1.86], [Lb.K, mk, 'k', 0], [Lb.V, mv, 'v', 1.86]].forEach(([M, m, p, dx]) => { plate('qkv', x + dx, R.qkv, M, i * D + at, m, i, 4, 8, 0.4, p); Lk([x, R.ln1 + 1.4, 0], [x + dx, R.qkv - 1.85, 0], 1, 0.1, PALE, 'qkv', i, 0.6, 0.35, p); });
          hits.push({ p: [x, R.qkv, 0], r: 1.9, l: 1, j: i, s: AT.qkv }, { p: [x, R.bar + 1, 0], r: 1.9, l: 1, j: i, s: AT.att }, { p: [x, R.neu, 0], r: 1.9, l: 1, j: i, s: AT.ffn });
          up(x, K.y0 + 0.2, R.ln1 - 1.4, 'ln1', i); up(x, R.out + 1.4, R.add1 - 1.4, 'add1', i); up(x, R.add1 + 1.4, R.ln2 - 1.4, 'ln2', i); up(x, R.ln2 + 1.4, R.neu - 1.4, 'neu', i); up(x, R.neu + 1.4, R.add2 - 1.4, 'add2', i); up(x, R.add2 + 1.4, K.y1 - 0.1, 'add2', i);
          for (const [a, c, fl2] of [[K.y0 + 0.2, R.add1, 'add1'], [R.add1, R.add2, 'add2']]) { const y0 = a === R.add1 ? a + 1.4 : a, y1 = c - 1.4; Lk([x, y0, -0.8], [side, y0 + 2.6, -0.8], 1.3, 0.15, PALE, fl2, i, 1, 0.3, 's'); Lk([side, y0 + 2.6, -0.8], [side, y1 - 1.6, -0.8], 0, 0.15, PALE, fl2, i, 1, 0.3, 's'); Lk([side, y1 - 1.6, -0.8], [x - 0.8, y1, -0.4], 0.8, 0.15, PALE, fl2, i, 1, 0.3, 's'); }
          for (let k = 0; k < 24; k++) { balls.push({ x: x + (k % 8 - 3.5) * 0.62, y: R.neu + (1 - Math.floor(k / 8)) * 0.92, z: 0, r: 0.42, c: C.h[1] }); mb.push({ fl: 'neu', i, v: 0.1 + 0.9 * clamp(Lb.act[i * NF + k] / ma, 0, 1), y: R.neu }); }
          T(x, R.bar - 0.12, 0, 2.5, 0.08, 0.5, C.street, 'bar', i, 0.3, i <= i0 ? 'n' : 'm');
          if (i > i0) continue;
          Lk([X(i0) - 1.86, R.qkv + 1.8, 0.5], [x, R.bar - 0.3, 0.5], 1.2, 0.1, PALE, 'bar', i, 0.75, 0.3, 'x');
          for (let h = 0; h < H; h++) { const a = Lb.att[h][i0 * N + i], xx = x + (h - 1.5) * 1.2, hh = Math.max(0.05, a * HB); T(xx, R.bar + hh / 2, 0, 0.5, hh / 2, 0.5, C.h[h], 'bar', i, 0.8, 'h' + h); if (a >= SEEN) Lk([xx, R.bar + hh + 0.1, 0], [X(i0), R.out - 1.4, 0], 3.2, 0.2, GAPS[h], 'out', i, 1.2, a, 'h' + h); }
        }
      }
      // the top: only the last column goes on
      up(X(last), Bk[B - 1].y1 + 0.1, R.lnf - 1.4, 'lnf', last); floor('lnf', R.lnf, f.lnf.Y, last);
      S = { bar: tiles.length }; for (let k = 0; k < TOP; k++) { const on = k < shownBars(); T(on ? bx(k) : 0, R.prob, 0, Math.min(1.7, outW() / shownBars() * 0.32), 0.1, 0.9, C.neu, 'prob', last, on ? 0.66 : 0, 'o' + k, on ? 1 : 0); if (on) { hits.push({ p: [bx(k), R.prob + 1, 0], r: 1.8, l: 9, j: k }); Lk([X(last), R.lnf + 1.4, 0], [bx(k), R.prob - 0.2, 0], 3.6, 0.2, PALE, 'prob', last, 0.7, 0.08 + 0.8 * Math.pow(top[k].p, 0.8), 'o' + k); } }
      T(0, R.prob - 0.15, 0, outW() / 2 + 0.6, 0.08, 1.4, C.street, 'prob', last, 0.35, 'x');
      const go = ph === 'pick' || ph === 'fly' ? arc(pick) : null; S.trail = balls.length; for (let k = 0; k < TRAIL; k++) { const p = go ? go(k / (TRAIL - 1)) : [0, -90, 0]; balls.push({ x: p[0], y: p[1], z: p[2], r: 0.9, c: C.neu }); }
      Object.assign(S, { mt, mb, ml }); for (const m of [...mt, ...mb, ...ml]) if (lvl[m.fl] == null) lvl[m.fl] = 0; poke(); return { balls, tiles, links, rings: [] };
    }
    const rebuild = () => { E.build(build(sky)); fill(0, true); };

    /* ---------- the camera ---------- */
    const phone = () => wo.clientWidth <= 760, low = () => wo.clientHeight <= 500;
    // a tablet held upright: the panels stand side by side at the top, so a stage gets the whole width below them (the whole tower stays beside the panel)
    const upright = () => !phone() && wo.clientHeight > wo.clientWidth && mapEl && !wo.classList.contains('noui');
    function area() { if (!upright() || st.s < 0) return Object.assign({}, ctx.free('stage')); const H = wo.clientHeight, p = mapEl.closest('.wo-mod'), a = p.offsetTop + p.offsetHeight + 10, b = H - (ctx.capEl ? ctx.capEl.offsetHeight : 0) - 24; return { x: 0, y: 1 - (a + b) / H, fx: 0.97, fy: Math.max(0.2, (b - a) / H), asp: wo.clientWidth / H, own: true }; }
    const sideNames = () => !phone() && !low() && !(upright() && st.s < 0);
    const mid = [0, 0]; let mids = false;
    function shift() { const f = area(), g = f.own ? f : ctx.free('stage'); if (!upright()) { mids = false; return null; } if (still || !mids) { mid[0] = g.x; mid[1] = g.y; mids = true; } else { mid[0] += (g.x - mid[0]) * 0.07; mid[1] += (g.y - mid[1]) * 0.07; } return { shift: [mid[0], mid[1]] }; }
    function home() {
      if (!R.top) plan(); const k = st.s < 0 ? 'all' : STAGES[st.s].k, W = wo.clientWidth, fr = area(), wideTop = k === 'out' || k === 'prob';
      // room for the names of the floors: left of the tower, and in the whole tower also to the right of it
      const lf = (phone() ? 108 : low() ? 112 : st.s < 0 || k === 'rest' ? 200 : 178) / W, rt = (k === 'all' || k === 'rest') && sideNames() ? 176 / W : 0; fr.fx = Math.max(0.2, fr.fx - lf - rt);
      const y = { all: [R.tok - 4, R.top + 0.5], tok: [R.tok - 5, R.emb + 2], emb: [R.tok - 3.4, R.emb + 2.4], pos: [R.tok - 2.6, R.sum + 2.2], norm: [R.sum - 2, R.ln1 + 2.4], qkv: [R.ln1 - 3.4, R.qkv + 2.4], att: [R.qkv - 3.6, R.out + 1.6], add: [Bk[st.b].y0 - 2.4, R.add1 + 1.8], ffn: [R.add1 - 3.2, R.add2 + 2], rest: [Bk[0].y0 - 3, Bk[B - 1].y1 + 1], out: [R.lnf - 4, R.top], prob: [R.lnf - 2, R.top] }[k];
      setWin(); let x0 = -(n() - 1) / 2 * DX - 4.4, x1 = -x0 - 0.6; if (wideTop) { x1 = Math.max(outW() / 2 + 0.6, X(n() - 1) + 2.4); x0 = -outW() / 2 - 0.6; } else if (win) { x0 = X(win[0]) - 4.3; x1 = X(win[1]) + 3.4; }
      if (lf && !rt && !win && !wideTop) x1 += 3.5;   // the frames of the blocks stand out at the right
      const c = { yaw: k === 'all' || k === 'rest' ? 1.26 : 1.38, pit: k === 'all' || k === 'rest' ? 0.15 : 0.17, fov: 34, t: [0, 0, 0] }, P = [];
      for (const a of [x0, x1]) for (const b of y) for (const z of [-1.5, 1.5]) P.push([a, b, z]);
      homeWas = ctx.fit(c, P, fr); homeWas.d = Math.max(homeWas.d, 30); const sh = (lf - rt) * W / 2 * 2 * homeWas.d * Math.tan(c.fov * Math.PI / 360) / wo.clientHeight; homeWas.t = [homeWas.t[0] - Math.sin(c.yaw) * sh, homeWas.t[1], homeWas.t[2] - Math.cos(c.yaw) * sh];   /* the tower moves aside for the names */ return Object.assign({}, homeWas, { t: homeWas.t.slice() });
    }
    const near = () => { const h = homeWas; return h && Math.abs(cam.yaw - h.yaw) < 0.3 && Math.abs(cam.pit - h.pit) < 0.18 && Math.abs(Math.log(cam.d / h.d)) < 0.2; };
    const stage = {
      build, home, min: 8, max: 280, get calm() { return ph !== 'rest'; },
      pick(x, y) { if (ph !== 'rest') return null;
        if (st.s < 0 || st.s >= AT.out) for (let k = 0; k < shownBars(); k++) { const a = ctx.proj([bx(k), R.prob - 0.6, 0]), b = ctx.proj([bx(k), R.prob + tall(k), 0]), c = ctx.proj([bx(k) + outW() / shownBars() / 2, R.prob, 0]); if (a && b && c && Math.abs(x - a[0]) < c[0] - a[0] && y < a[1] + 4 && y > b[1] - 40) return hits.find(h => h.l === 9 && h.j === k); }
        const h = ctx.pickFrom(hits.filter(h => h.l !== 8), x, y); if (h) return h;
        for (const h8 of hits) if (h8.l === 8) { const K = Bk[h8.j], w = (n() - 1) / 2 * DX + 3, a = ctx.proj([-w, K.y0, 0]), b = ctx.proj([w, K.y1, 0]); if (a && b && x > a[0] && x < b[0] && y < Math.max(a[1], b[1]) && y > Math.min(a[1], b[1])) return h8; }
        return null; },
      draw() { const C = col(), pal = Object.assign({}, S3.SKY[sky], { pos: C.h[0], neg: C.minus, gold: C.h[2], ink: C.h[1], c3: C.h[3], c4: C.pale }); return Object.assign({ pal, linksUp: true, bloom: 0.26, gain: 1, fog: Math.max(240, cam.d * 3), dots: 2, wide: 1 }, shift()); }
    };

    /* ---------- what lights up ---------- */
    function shine(fl) {   // the light a floor should have now
      if (fl === 'pillar') return 1; const s = st.s, k = s < 0 ? 'all' : STAGES[s].k, m = SHINE[k]; if (fl === 'frame') return s < 0 ? 1 : 0.6; if (fl in m) return m[fl]; if (s < 0) return 0.8;
      const yOf = fl[0] === 'b' && fl !== 'bar' ? Bk[+fl[1]].y0 : R[fl], here = { tok: R.tok, emb: R.emb, pos: R.sum, norm: R.ln1, qkv: R.qkv, att: R.out, add: R.add1, ffn: R.add2, rest: Bk[B - 1].y0, out: R.lnf, prob: R.prob }[k]; return yOf < here ? LOW : HIGH;
    }
    function fill(dt, now) {
      if (!S) return; const N = n(), last = N - 1, i0 = foc(), k = st.s < 0 ? 'all' : STAGES[st.s].k, e = now || still ? 1 : 1 - Math.exp(-dt * 5), busy = ph === 'pick' || ph === 'fly', hv = ctx.hov; let moving = false;
      for (const fl in lvl) { if (fl !== 'frame' && fl !== 'pillar' && !(fl in R) && !/^b\d$/.test(fl)) continue; const t = shine(fl), v = lvl[fl]; if (Math.abs(t - v) > 0.004) moving = true; lvl[fl] = mix(v, t, e); }
      const mt = st.s === AT.out ? 0 : 1; if (Math.abs(mt - morph) > 0.002) { morph = now || still ? mt : mix(morph, mt, 1 - Math.exp(-dt * 4)); moving = true; } else morph = mt;
      const bars = TOP; for (let b = 0; b < bars; b++) { const h = b < shownBars() ? tall(b) : 0.01; E.bar(S.bar + b, null, 0, R.prob + h / 2, h / 2); }
      const front = fy < 1e8, reach = (i, y) => (!front || (fresh !== 'all' && i !== last) ? 1 : smooth(y - 1.2, y + 1.4, fy)), flash = (i, y) => (front && (fresh === 'all' || i === last) ? Math.exp(-(((fy - y) / 2.2) ** 2)) : 0);
      // how much a token counts: the followed one shines, in the attention stage also what it can look at
      const F0 = {}, tf = (p, i) => { const key = p + i; if (key in F0) return F0[key]; let v = i === i0 ? 1 : st.s < 0 ? 0.8 : k === 'rest' ? 0.6 : k === 'tok' ? 0.9 : 0.66;
        if (win && p !== 'x' && p[0] !== 'h' && p[0] !== 'o' && (i < win[0] || i > win[1])) v = 0; else if (p === 'x') v = 1; else if (p === 'm') v = 0.15; else if (p[0] === 'h') v = shows(+p[1]) ? 1 : 0.03; else if (p[0] === 'o') { const b = +p[1]; v = busy ? (b === pick ? 1.3 : 0.25) : hv && hv.l === 9 && hv.j === b ? 1.35 : 1; }
        else if (k === 'att' && p === 'q') v = i === i0 ? 1 : 0.1; else if (k === 'att' && (p === 'k' || p === 'v')) v = i <= i0 ? 0.85 : 0.08; else if ((k === 'add' || k === 'ffn') && p === 's') v = i === i0 ? 1.3 : 0.28; else if (k === 'att' && p === 'n' && i !== i0) v = 0.3; return (F0[key] = v); };
      const T = E.tiles, Bl = E.balls, L = E.links;
      S.mt.forEach((m, t) => { const g = lvl[m.fl], c = tf(m.p, m.i), re = reach(m.i, m.y), o = t * 4; T[o] = clamp(m.v * g * c + (m.p === 'x' ? 0 : flash(m.i, m.y) * 0.35), 0, 1.2); T[o + 1] = 0; T[o + 2] = m.a * re * (0.25 + 0.75 * Math.min(1, g * 1.3)) * (m.p === 'x' ? 1 : c === 0 ? 0 : 0.3 + 0.7 * Math.min(1, c * 1.4)); T[o + 3] = 0; });
      S.mb.forEach((m, t) => { const g = lvl[m.fl], c = tf('n', m.i), o = t * 4; Bl[o] = clamp(m.v * g * c + flash(m.i, m.y) * 0.5, 0, 1.2); Bl[o + 1] = 0; Bl[o + 2] = reach(m.i, m.y) * (0.2 + 0.8 * g) * (c ? 0.4 + 0.6 * c : 0); Bl[o + 3] = 0; });
      S.ml.forEach((m, t) => { const g = lvl[m.fl], c = m.p[0] === 'h' && m.fl !== 'out' ? tf(m.p, 0) : tf(m.p, m.i), o = t * 4, v = m.v * g * c * reach(m.i, m.y); L[o] = 1; L[o + 1] = clamp(m.sig + flash(m.i, m.y) * 0.3, 0, 1); L[o + 2] = v < 0.012 ? 0 : v; L[o + 3] = 0; });
      for (let j = 0; j < TRAIL; j++) { const d = ph === 'fly' ? ease(pt) * (TRAIL - 1) - j : -1, v = d > -0.5 ? Math.exp(-Math.max(0, d) * 0.28) : 0, o = (S.trail + j) * 4; Bl[o] = v * 1.2; Bl[o + 1] = v * 0.5; Bl[o + 2] = v < 0.03 ? 0 : v; Bl[o + 3] = 0; }
      E.push(); if (moving || front || busy) awake = 0.3;
    }
    const ease = t => t * t * (3 - 2 * t);

    /* ---------- from stage to stage ---------- */
    const said = () => { ctx.say(); ctx.refreshCard(); paintMap(); ctx.save(); };
    function goTo(s, o) {   // o: { i: token, b: block, stay: the camera stays }
      o = o || {}; auto = false; if (ph === 'wave') { ph = 'rest'; fy = 1e9; } if (ph !== 'rest') return; fy = 1e9; const was = open(); st.s = clamp(s, -1, STAGES.length - 1); if (o.b != null) st.b = o.b; if (o.i !== undefined) st.i = o.i === n() - 1 ? null : o.i;
      if (open() !== was) for (const k of ['ln1', 'qkv', 'bar', 'out', 'add1', 'ln2', 'neu', 'add2', 'b0', 'b1', 'b2', 'b3', 'frame']) lvl[k] = 0;   // what was just taken apart or put together lights up anew
      wo.dataset.tw = inBlock(st.s) ? 'in' : ''; ctx.nocard(st.s < 0); if (st.s < 0) wo.classList.remove('showcard'); snd.note(st.s + 2, 0.06); said(); rebuild2(); if (!o.stay) { const h = home(); fill(0.001, still); if (still) Object.assign(cam, h); else ctx.fly(h, 1.5); }
    }
    const rebuild2 = () => { E.build(build(sky)); fill(0.001, still); };
    const follow = i => { st.i = i === n() - 1 ? null : i; snd.note(i, 0.06); rebuild2(); said(); if (win) ctx.fly(home(), 0.8); poke(); };

    /* ---------- writing: pick → fly → land → the light climbs the tower ---------- */
    function choose() { if (!st.chance) return 0; let u = r() * top.reduce((s, t) => s + t.p, 0); for (let k = 0; k < TOP; k++) { u -= top[k].p; if (u < 0) return k; } return 0; }
    const full = () => text.length - nPrompt >= WRITE;
    function write(k) {
      if (ph !== 'rest' || full()) return; const from = st.s; st.s = -1; st.i = null; fy = 1e9; morph = 1; ctx.nocard(); wo.classList.remove('showcard'); pick = k == null ? choose() : k; if (pick >= shownBars()) small = false;
      ph = 'pick'; pt = 0; rebuild2(); snd.note(pick + 3, 0.06); said(); if (still) { land(); return; } if (from >= 0 || (!near() && !auto)) ctx.fly(home(), 1.2);
    }
    function land() {
      const wasFull = n() === MAX; text.push(top[pick].id); snd.chord([0, 4, 7]); compute(); slid = wasFull; fresh = wasFull ? 'all' : 'last'; ph = still ? 'rest' : 'wave'; fy = still ? 1e9 : G0 - 2; pt = 0;
      // the row is centered, so every column moves by half a place (by a whole one when the first token drops out): the camera moves with it
      const dx = wasFull ? -DX : -DX / 2, keep = near(), fl = ctx.flight; if (!wasFull) { cam.t = [cam.t[0] + dx, cam.t[1], cam.t[2]]; if (fl) { fl.from.t = [fl.from.t[0] + dx, fl.from.t[1], fl.from.t[2]]; fl.to.t = [fl.to.t[0] + dx, fl.to.t[1], fl.to.t[2]]; } }
      rebuild(); if (keep || still) { const h = home(); if (still) Object.assign(cam, h); else ctx.fly(Object.assign(h, { yaw: cam.yaw, pit: cam.pit }), 1.5); } said();
    }
    function keep(v) { auto = v; if (still && v) { for (let k = 0; k < 5 && !full(); k++) write(); auto = false; } else if (v && ph === 'rest') write(); said(); }

    /* ---------- the words at the foot ---------- */
    const story = () => { const s = tk.decode(text.slice(0, nPrompt)), w = tk.decode(text.slice(nPrompt)), M = phone() || low() ? 72 : 120, room = Math.max(16, M - w.length), a = s.length > room ? '… ' + s.slice(-room).replace(/^\S*\s/, '') : s, b = w.length > M ? '…' + w.slice(1 - M) : w; return `<span class="wx-t">${w.length > M ? '' : esc(a)}${b ? `<b>${esc(b)}</b>` : ''}</span>`; };
    const spread = (o, i) => Math.sqrt(o.VAR[i]), sure = p => ctx.pct(p);
    function stageText(s) {
      const i = foc(), b = st.b, Lb = f.layers[b], h = headOf(b, i), j = topLook(b, h, i), p = top[0];
      switch (STAGES[s].k) {
        case 'tok': return [`The text is cut into ${n()} pieces`, `Each piece is a <b>token</b>: a word or a part of a word. A small dash marks the rest of a word. The model knows ${V} tokens and gives each a number. ${me()} is number <b>${row[i].id}</b>.`];
        case 'emb': return [`${me()} becomes 128 numbers`, `Number ${row[i].id} picks row ${row[i].id} of a big table. This row is the <b>embedding</b> of ${me()}. Training filled the table. Blue cells are positive, flat orange cells negative. The plates show the first 32 of 128.`];
        case 'pos': return ['The place in the text is added', `So far ${me()} has the same numbers at every place. A second table has a row for each place. The row for place <b>${i + 1}</b> is added, number by number. The sum goes up into the first block.`];
        case 'norm': return [`Block ${b + 1} begins: normalize`, `<b>Layer normalization</b> shifts and scales the 128 numbers of each piece to an average of 0 and a spread of 1. Two learned lists then tune them. For ${me()} the spread was ${F(spread(Lb.ln1, i), 2)}.`];
        case 'qkv': return ['Three short lists for every piece', `Learned weights make a <b>query</b> (what it looks for), a <b>key</b> (what it offers) and a <b>value</b> (what it passes on). Four heads do this side by side, with 32 numbers per list. You see head ${h + 1}.`];
        case 'att': return [i === 0 ? `${me()} can only look at itself` : `${me()} looks at ${j === i ? 'itself' : q(row[j].id)} most: ${sure(alpha(b, h, i, j))}`, `The query of ${me()} is compared with the key of every piece up to itself. <b>Softmax</b> turns the scores into shares, the bars. Each value sends its share up. ${i < n() - 1 ? 'Later pieces are hidden.' : 'Later pieces would be hidden.'}`];
        case 'add': return ['The result is added, not swapped in', `The four heads are joined and mixed into 128 numbers. They are added to what ${me()} was before. The line at the side of each column carries the old numbers past the attention step: the <b>shortcut</b>, or residual connection.`];
        case 'ffn': return ['Now each piece on its own', `Normalized again, the 128 numbers of ${me()} run through a small network with ${NF} neurons, the <b>feed-forward network</b> or multilayer perceptron (MLP). ${A.explainMLP(model, f, b, i, 1).active} of them give a positive output. The result is added too.`];
        case 'rest': return ['Four blocks, one after the other', `Every block does the same steps with its own weights. With every block the pieces know more of the text. After block 1 the best guess would be ${q(sees[0].id)} with ${sure(sees[0].p)}, after block ${B} it is ${q(sees[B - 1].id)} with <b>${sure(sees[B - 1].p)}</b>.`];
        case 'out': return [`A score for each of the ${V} tokens`, `Only the last column goes on. It is normalized once more and compared with the embedding of every token the model knows. The better the match, the higher the score, the <b>logit</b>. You see the best ${shownBars()}.`];
        default: return [`${q(p.id)} is the likeliest next piece: ${sure(p.p)}`, `<b>Softmax</b> turns all ${V} scores into probabilities that add up to 100%. One piece is chosen and goes back to the ground as part of the text. Then everything runs again. Click a bar to choose it yourself.`];
      }
    }
    function say() {
      if (!f) return null; const s = st.s;
      if (s >= 0) {
        const [t, p] = stageText(s), nx = STAGES[s + 1], b = [nx ? { t: `Next: ${nx.go} →`, on: true, f: () => goTo(s + 1) } : { t: 'Write the next word', on: true, no: full(), f: () => write() }, { t: '← Back', no: s === 0, f: () => goTo(s - 1) }];
        if (s === AT.qkv || s === AT.att) b.push({ t: 'Next head', f: () => { st.head = (headOf(st.b, foc()) + 1) % H; paintHeads(); rebuild2(); said(); } }); if (s === AT.att && foc() > 0) b.push({ t: '← Piece', f: () => side(-1) });
        b.push({ t: 'Whole tower', f: () => goTo(-1) }); return { k: `Stage ${s + 1} of ${STAGES.length} · ${STAGES[s].t.replace('+ ', '')}`, t, p, b };
      }
      const cap = (t, p, b) => ({ k: 'Transformer', t, p: `${story()}<span class="wx-say">${p}</span>`, b }), p1 = top[0], wr = text.length > nPrompt;
      const more = [{ t: 'Walk through the stages', on: !auto && !wr, no: ph === 'pick' || ph === 'fly', f: () => goTo(0) }, { t: 'Write the next word', on: !auto && wr, no: ph !== 'rest' || full(), f: () => write() }, auto ? { t: 'Stop', on: true, f: () => { auto = false; said(); } } : { t: 'Keep writing', no: ph !== 'rest' || full(), f: () => keep(true) }]; if (wr) more.push({ t: 'Start again', no: ph !== 'rest', f: () => again() });
      if (ph === 'pick' || ph === 'fly') return cap(`It writes ${q(top[pick].id)}`, st.chance ? `Drawn by chance among the ${TOP} likeliest. This one had ${sure(top[pick].p)}.` : pick ? `Your choice. The model gave it ${sure(top[pick].p)}.` : `The likeliest piece, ${sure(top[pick].p)}. It goes back to the ground and becomes part of the text.`, more);
      if (ph === 'wave' && wr) return cap(`${q(row[n() - 1].id)} is now part of the text`, slid ? `The ground has room for ${MAX} pieces, so the first one dropped out. Now every column is computed again.` : 'Its own column climbs through all stages. The older columns stay as they are: they cannot see it.', more);
      if (full()) return cap('That is enough for one text', `${WRITE} pieces written, one at a time. The model is tiny and has read only this course, so its text sounds right but often means little.`, more);
      return cap(`${wr ? 'Next' : 'What comes next'}? ${q(p1.id)}, ${sure(p1.p)} sure`, wr ? 'Write on, or click a bar at the top to choose the next piece yourself. Or walk through the stages with this longer text.' : 'Read the tower from the bottom up. The text becomes numbers, four blocks work on them, and at the top stands the next piece. Click any floor to go there.', more);
    }

    /* ---------- the card: the real numbers of the followed token ---------- */
    const hex = c => `var(--p-${c})`;
    function strip(name, v, cols) { const m = Math.max(...v.map(Math.abs)) || 1, w = cols || 32, u = 10, hgt = Math.ceil(v.length / w) * u; return `<div class="wx-str"><span>${name}</span><svg viewBox="0 0 ${w * u} ${hgt}" role="img" aria-label="${v.length} numbers, positive blue, negative orange">${v.map((a, k) => { const o = (0.12 + 0.88 * Math.pow(Math.abs(a) / m, 0.7)).toFixed(2), pl = a >= 0; return `<rect x="${k % w * u + 0.6}" y="${Math.floor(k / w) * u + (pl ? 0.6 : 3)}" width="8.8" height="${pl ? 8.8 : 4}" fill="${hex(pl ? 'blue' : 'orange')}" opacity="${o}"/>`; }).join('')}</svg></div>`; }
    const vec = (M, i, w) => Array.from(M.subarray(i * (w || D), (i + 1) * (w || D))), num = (v, k) => F(v, k == null ? 2 : k);
    function explain() {
      if (st.s < 0 || !f) return null; const i = foc(), b = st.b, Lb = f.layers[b], h = headOf(b, i), k = STAGES[st.s].k, id = row[i].id, C = { kicker: `Stage ${st.s + 1} · ${inBlock(st.s) ? `block ${b + 1}` : STAGES[st.s].t.replace('+ ', '')}`, color: 'var(--p-gold)' }, foot = 'Click another column to follow another piece.';
      if (k === 'tok') return Object.assign(C, { title: 'From text to numbers', body: '<p>Each piece and its number in the list:</p>', rows: row.map((t, j) => [`${part(j) ? '-' : ''}${esc(show(t.id))}`, j === i ? `<b>${t.id}</b>` : String(t.id)]), foot: `The list has ${V} entries. Frequent words have an entry of their own, rare ones are put together from parts.` });
      if (k === 'emb') return Object.assign(C, { title: `The embedding of ${me()}`, body: `<p>Row ${id} of a table with ${V} rows and ${D} columns:</p>${strip(`All ${D} numbers`, vec(f.E, i))}`, rows: vec(f.E, i).slice(0, 4).map((v, j) => [`Number ${j + 1}`, num(v)]), foot });
      if (k === 'pos') { const e = vec(f.E, i), p = vec(f.P, i), x = vec(f.x0, i); return Object.assign(C, { title: `${me()} at place ${i + 1}`, body: strip(`Embedding of ${me()}`, e) + strip(`+ row for place ${i + 1}`, p) + strip('= sum', x), rows: [0, 1, 2].map(j => [`Number ${j + 1}`, `${num(e[j], 3)} ${p[j] < 0 ? '−' : '+'} ${num(Math.abs(p[j]), 3)} ${PG.eq(+e[j].toFixed(3) + +p[j].toFixed(3), x[j], 3)} ${num(x[j], 3)}`]), foot }); }
      if (k === 'norm') { const o = A.explainLN(f, 'ln1', b, i); return Object.assign(C, { title: `Normalizing ${me()}`, body: strip('Before', o.x) + strip('After', o.y), tex: '\\hat x=\\frac{x-\\text{average}}{\\text{spread}},\\quad y=g\\,\\hat x+b', rows: [['Average before', num(o.mu, 3)], ['Spread before', num(Math.sqrt(o.v), 3)], ['Number 1, before', num(o.x[0], 3)], ['Number 1, scaled', num(o.xhat[0], 3)], ['Number 1, after g and b', num(o.y[0], 3)]], foot: 'The lists g and b are learned, one number for each of the 128 places.' }); }
      if (k === 'qkv' || k === 'att') {
        const j = topLook(b, h, i), c = A.explainCell(f, b, h, i, j);
        if (k === 'qkv') return Object.assign(C, { kicker: `Stage 5 · block ${b + 1} · head ${h + 1}`, color: hex(HEAD[h]), title: `Query, key and value of ${me()}`, body: strip('Query: what it looks for', c.q, 16) + strip('Key: what it offers', A.explainCell(f, b, h, i, i).k, 16) + strip('Value: what it passes on', A.explainCell(f, b, h, i, i).v, 16), tex: 'q=W_Q\\,y+b_Q', foot: `Each list has ${DK} numbers. Key and value are made in the same way with weights of their own.` });
        const list = Array.from({ length: i + 1 }, (_, t) => t), M = f.n, u = 100 / M;
        return Object.assign(C, { kicker: `Stage 6 · block ${b + 1} · head ${h + 1}`, color: hex(HEAD[h]), title: `Where ${me()} looks`,
          body: `<div class="wx-sh" style="--c:${hex(HEAD[h])}"><span class="hd">Piece</span><span></span><em class="hd">score</em><em class="hd">share</em>${list.map(t => `<span>${part(t) ? '-' : ''}${esc(show(row[t].id))}</span><u style="width:${(100 * alpha(b, h, i, t)).toFixed(1)}%"></u><em>${num(c.scores[t], 1)}</em><em>${sure(alpha(b, h, i, t))}</em>`).join('')}</div><div class="wx-mx"><svg viewBox="0 0 100 100" role="img" aria-label="Table of all shares of this head. The upper right half is empty: later pieces are hidden.">${Array.from({ length: M * M }, (_, t) => { const a = Math.floor(t / M), e = t % M; return e > a ? `<circle cx="${((e + 0.5) * u).toFixed(1)}" cy="${((a + 0.5) * u).toFixed(1)}" r="${(u * 0.09).toFixed(1)}" fill="var(--ink-2)"/>` : `<rect x="${(e * u + u * 0.06).toFixed(1)}" y="${(a * u + u * 0.06).toFixed(1)}" width="${(u * 0.88).toFixed(1)}" height="${(u * 0.88).toFixed(1)}" fill="${hex(a === i ? 'gold' : HEAD[h])}" opacity="${(0.1 + 0.9 * alpha(b, h, a, e)).toFixed(2)}"/>`; }).join('')}</svg><p>All pieces at once: each row is one piece that looks, each column one it looks at. Dots are hidden, because they come later.</p></div>`,
          tex: '\\text{score}=\\frac{q\\cdot k}{\\sqrt{32}},\\quad \\text{share}=\\text{softmax}', rows: [[`q · k for ${q(row[j].id)}`, num(c.dot, 1)], ['Divided by √32', num(c.scaled, 2)], ['Share after softmax', sure(c.alpha)]], foot });
      }
      if (k === 'add') { const x = vec(Lb.xin, i), a = vec(Lb.attOut, i), y = vec(Lb.xMid, i); return Object.assign(C, { title: `${me()} before and after attention`, body: strip('Before, by the shortcut', x) + strip('+ what attention found', a) + strip('= sum', y), rows: [0, 1, 2].map(j => [`Number ${j + 1}`, `${num(x[j], 3)} ${a[j] < 0 ? '−' : '+'} ${num(Math.abs(a[j]), 3)} ${PG.eq(+x[j].toFixed(3) + +a[j].toFixed(3), y[j], 3)} ${num(y[j], 3)}`]), foot: 'Because every block only adds, slopes also find a direct way back in training.' }); }
      if (k === 'ffn') { const o = A.explainMLP(model, f, b, i, 5), x = vec(Lb.xMid, i), a = vec(Lb.mlpOut, i), y = vec(Lb.xout, i); return Object.assign(C, { title: `${me()} in the feed-forward network`, body: `${strip(`The ${NF} neurons`, o.act, 64)}${strip('What it adds', a)}`, tex: '128\\;\\to\\;512\\;\\to\\;128', rows: [['Neurons with a positive output', `${o.active} of ${NF}`], ['The neuron that adds most', `number ${o.top[0].u + 1}: ${num(o.top[0].act)}`], ['Number 1', `${num(x[0], 3)} ${a[0] < 0 ? '−' : '+'} ${num(Math.abs(a[0]), 3)} ${PG.eq(+x[0].toFixed(3) + +a[0].toFixed(3), y[0], 3)} ${num(y[0], 3)}`]], foot: 'The activation function is GELU, a smooth relative of ReLU. In the tower stand the first 24 neurons of each piece.' }); }
      if (k === 'rest') return Object.assign(C, { title: 'What the model would say after each block', body: '<p>Here the output layer reads the last column early. This is a way to look inside. The model itself uses only the last block.</p>', rows: sees.map((t, j) => [`After block ${j + 1}`, `${q(t.id)} ${sure(t.p)}`]), foot: 'GPT-2 (small) has 12 such blocks, with 768 numbers for each piece.' });
      if (k === 'out') return Object.assign(C, { title: 'The highest scores', body: strip('The last column, normalized', vec(f.lnf.Y, n() - 1)), tex: '\\text{score}_t=y\\cdot e_t', rows: top.map(t => [esc(show(t.id)), num(t.z)]), foot: `The vector e is the embedding of token t from stage 2: the same table is used again at the end.` });
      const a = top[0], c = top[1], sum = top.reduce((s, t) => s + t.p, 0);
      return Object.assign(C, { title: 'From scores to probabilities', body: `<p>A score that is ${num(a.z - c.z)} higher makes ${q(a.id)} ${num(a.p / c.p, 1)} times as likely as ${q(c.id)}.</p>`, tex: `p_t=\\frac{e^{\\text{score}_t}}{\\text{sum over all ${V}}}`, rows: [...top.map(t => [esc(show(t.id)), sure(t.p)]), ['All others together', sure(Math.max(0, 1 - sum))]], foot: st.chance ? 'It now draws by chance among these eight.' : 'It now takes the likeliest one. “By chance” in the controls makes the text less predictable.' });
    }

    /* ---------- names in the picture ---------- */
    function labels() {
      const N = n(), s = st.s, k = s < 0 ? 'all' : STAGES[s].k, i0 = foc(), last = N - 1, busy = ph === 'pick' || ph === 'fly', a = ctx.proj([X(0), R.tok, 0]), b = N > 1 ? ctx.proj([X(1), R.tok, 0]) : null, px = a && b ? Math.abs(b[0] - a[0]) : 99, tilt = px < (phone() ? 48 : 66), g1 = ctx.proj([X(0), R.emb, 0]), g2 = ctx.proj([X(0), R.pos, 0]), tight = g1 && g2 && Math.abs(g1[1] - g2[1]) < (s < 0 ? 26 : 34), seen = y => (fy < 1e8 && fresh === 'all' ? smooth(y - 1, y + 2, fy) : 1);
      // the words: on the ground, or below the floors of the stage
      const yw = { all: R.tok, tok: R.tok, emb: R.tok, pos: R.tok, norm: R.sum, qkv: R.ln1, att: R.qkv, add: Bk[st.b].y0 + 0.9, ffn: R.add1, rest: Bk[0].y0 + 0.8, out: null, prob: null }[k], ground = yw === R.tok, off = { norm: -2.5, qkv: -2.5, att: -2.5, add: -2, ffn: -2.5, rest: -2 }[k] || 0;
      if (yw != null) for (let i = win ? win[0] : 0; i <= (win ? win[1] : last); i++) { const on = i === i0, hv = ctx.hov && ctx.hov.l < 2 && ctx.hov.j === i, re = fy < 1e8 && (fresh === 'all' || i === last) ? smooth(R.tok - 1, R.tok + 1, fy) : 1; ctx.lab('w' + i, tilt ? [X(i) + 0.6, yw + (ground ? -1.3 : off - 0.7), 0.4] : [X(i), yw + off, 0.4], esc(show(row[i].id)), `wx-w${row[i].neu ? ' new' : ''}${part(i) ? ' part' : ''}${(on && s >= 0) || hv ? ' on' : ''}${tilt ? ' tilt' : ''}`, { op: re * (s >= 0 && !on && k !== 'tok' ? (k === 'att' && i > i0 ? 0.35 : 0.85) : 1) }); if ((k === 'tok' || k === 'emb') && !tilt) ctx.lab('id' + i, [X(i), R.tok - 1.75, 0.4], String(row[i].id), 'wx-id', { c: 'var(--ink-2)' }); }
      if (win && yw != null && px > 75) { const ye = k === 'emb' ? yw - 1.75 : yw + off; if (win[0] > 0) ctx.lab('e0', [X(win[0]) - DX * 0.52, ye, 0.4], '…', 'wx-w', { op: 0.7 }); if (win[1] < last) ctx.lab('e1', [X(win[1]) + DX * 0.52, ye, 0.4], '…', 'wx-w', { op: 0.7 }); }
      if (busy && ph === 'fly') { const p = arc(pick)(ease(pt)); ctx.lab('fly', p, esc(show(top[pick].id)), 'wx-fly', { dy: -16 }); }
      // the names of the floors, at the left
      const xl = win ? X(win[0]) - 4 : -(N - 1) / 2 * DX - 4.6, xo = -outW() / 2 - 1.2, floorName = (key, y, nr, t, sub, now, x) => { if (tight) sub = ''; const o = seen(y); if (o > 0.03) ctx.lab('f' + key, [x == null ? xl : x, y, 0], `<i>${nr}</i><b>${t}</b>${sub ? `<small>${sub}</small>` : ''}`, `wx-f${now ? ' now' : ''}`, { op: o * (busy ? 0.4 : s >= 0 && !now ? 0.75 : 1), box: small ? [90, 15] : [180, sub ? 31 : 20] }); };
      const nm = j => STAGES[j], put = (j, y, x) => floorName(nm(j).k, y, j + 1, nm(j).t, nm(j).s, j === s, x);
      if (s < 0 || k === 'rest') {
        if (s < 0) { put(0, R.tok - 1); put(1, R.emb); put(2, R.pos + 2); } Bk.forEach((K, j) => floorName('b' + j, (K.y0 + K.y1) / 2, j ? 9 : '4–8', `Block ${j + 1}`, j ? 'the same again' : 'shown in stages 4 to 8', k === 'rest')); if (s < 0) { put(9, R.lnf); put(10, R.prob + 2.2, Math.min(xl, xo)); }
        if (sideNames()) { const xr = (N - 1) / 2 * DX + 4.6, K = Bk[0]; [['Self-attention', 'pieces look at each other', (K.lo + K.hi) / 2], ['Feed-forward', 'each piece on its own', K.neu + 0.4]].forEach(([t, u, y], j) => { if (seen(y) > 0.03 && !busy) ctx.lab('r' + j, [xr, y, 0], `${t}<small>${u}</small>`, 'wx-r', { op: seen(y), dx: 14, dy: j ? -14 : 8 }); }); }
      } else {
        const rows = { tok: [0], emb: [0, 1], pos: [1, 2], norm: [3], qkv: [3, 4], att: [4, 5], add: [5, 6], ffn: [6, 7], out: [9, 10], prob: [9, 10] }[k], Y = [R.tok, R.emb, R.pos, R.ln1, R.qkv, R.bar + 1.4, R.add1, R.neu, 0, R.lnf, R.prob + 2.2]; rows.sort((x, y) => (y === s) - (x === s)).forEach(j => put(j, Y[j], k === 'out' || k === 'prob' ? xo : null));
        const more = (key, y, t, u) => floorName('m' + key, y, '=', t, u, false); if (k === 'pos' || k === 'norm') more('s', R.sum, 'Sum', 'goes into block 1'); if (k === 'att' || k === 'add') more('o', R.out, 'Heads joined', '128 numbers again'); if (k === 'ffn') { floorName('mn', R.ln2, '·', 'Normalize', 'once more', false); floorName('ms', R.add2, '+', 'Shortcut', 'added again', false); }
        if (k === 'qkv' || k === 'att') [['Q', -1.86, 'query'], ['K', 0, 'key'], ['V', 1.86, 'value']].forEach(([t, dx, w]) => { for (let i = win ? win[0] : 0; i <= (win ? win[1] : last); i++) if ((i === i0 || k === 'att') && px > 30 && (t !== 'Q' || i === i0) && i <= i0) ctx.lab('q' + t + i, [X(i) + dx, R.qkv + 2.3, 0.3], k === 'qkv' && px > 120 ? w : t, 'wx-q', { op: i === i0 ? 1 : 0.7 }); });
        if (k === 'att') { const h = headOf(st.b, i0), Lh = Array.from({ length: i0 + 1 }, (_, j) => j).sort((x, y) => alpha(st.b, h, i0, y) - alpha(st.b, h, i0, x)); Lh.slice(0, small ? 3 : 6).forEach(j => { const v = alpha(st.b, h, i0, j); if (v >= 0.03) ctx.lab('n' + j, [X(j) + (h - 1.5) * 1.2, R.bar + v * HB + 0.75, 0.6], ctx.pct(v), 'wx-n', { c: hex(HEAD[h]), box: small ? [34, 18] : [42, 22] }); }); for (let j = i0 + 1; j < N; j++) ctx.lab('x' + j, [X(j), R.bar + 0.9, 0], small ? '×' : 'hidden', 'wx-id', { op: 0.75 }); }
      }
      if (s < 0 || s >= AT.out) { const o = seen(R.prob + 2); if (o > 0.03) for (let j = 0; j < shownBars(); j++) { if (ph === 'fly' && j === pick) continue; const t = top[j], mine = busy && j === pick; ctx.lab('b' + j, [bx(j), R.prob + tall(j) + 0.3, 0], `${esc(show(t.id))}<b>${s === AT.out ? F(t.z, 1) : ctx.pct(t.p)}</b>`, `wx-b${mine ? ' win' : ''}`, { op: o * (busy && !mine ? 0.3 : 1) }); } }
    }

    /* ---------- the clock ---------- */
    function frame(dt) {
      if (!f || !S) return; const v = auto ? 1.5 : 1; if (cols() !== frame.c && ph === 'rest') { frame.c = cols(); if (frame.once) { rebuild2(); ctx.fly(home(), 0.6); } frame.once = true; }   // the window was turned
      if (ph === 'pick') { pt += dt * v / 0.6; if (pt >= 1) { ph = 'fly'; pt = 0; said(); } } else if (ph === 'fly') { pt += dt * v / 1.35; if (pt >= 1) { land(); return; } }
      else if (fy < 1e8) { fy += dt * v * (R.top + 4 - G0) / (fresh === 'all' ? 3.6 : 2.2); if (fy > R.top + 2) { fy = 1e9; poke(); if (ph === 'wave') { ph = 'rest'; pt = 0; if (full()) auto = false; said(); } } }
      else if (auto) { pt += dt; if (pt > 0.3) write(); }
      const hv = ctx.hov ? ctx.hov.l * 100 + ctx.hov.j : -1; if (hv !== frame.hv) { frame.hv = hv; poke(); }
      if (awake > 0 || ph !== 'rest' || fy < 1e8) { awake -= dt; fill(dt); }
    }

    /* ---------- the controls ---------- */
    function again() { reset(); fresh = 'all'; fy = still ? 1e9 : G0 - 2; ctx.nocard(); wo.classList.remove('showdeck', 'showcard'); rebuild(); const h = home(); if (still) Object.assign(cam, h); else ctx.fly(h, 1.4); said(); }
    function side(d) { if (st.s < 0 || st.s >= AT.rest || ph !== 'rest') return false; const i = clamp(foc() + d, 0, n() - 1); if (i !== foc()) follow(i); return true; }
    let headSeg = null; const paintHeads = () => { if (headSeg) headSeg.querySelectorAll('button').forEach(b => { const v = b.dataset.v != null ? b.dataset.v : b.value; if (v !== '') b.setAttribute('aria-pressed', String(v) === String(st.head)); }); };
    function paintMap() { if (!mapEl) return; mapEl.querySelectorAll('[data-s]').forEach(b => { if (+b.dataset.s === st.s) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current'); }); mapEl.querySelectorAll('[data-b]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.b === st.b)); }
    function controls() {
      const p = ctx.panel('A small GPT'), sec = () => ctx.el(p, 'section', ''); let own = null;
      const a = sec(); PG.ui.select(a, { label: 'The text it continues', value: String(st.own != null ? 0 : st.pr), options: PROMPTS.map((t, k) => [String(k), t]), onChange: v => { st.pr = +v; st.own = null; own.value = ''; again(); } });
      const f1 = ctx.el(a, 'form', 'wx-own', `<input type="text" maxlength="160" autocomplete="off" spellcheck="false" aria-label="Your own text" placeholder="Or type your own"><button type="submit" class="btn">Use it</button>`); own = f1.querySelector('input'); if (st.own != null) own.value = st.own;
      f1.addEventListener('submit', e => { e.preventDefault(); const t = own.value.trim(); if (!t || !tk.encode(t).length) return; st.own = t; a.querySelector('select').value = ''; own.blur(); again(); });
      const bt = j => `<button type="button" data-s="${j}"><i>${j + 1}</i>${STAGES[j].t}</button>`, m = sec(); m.innerHTML = `<h3>Stages, bottom to top</h3><div class="wx-map">${[0, 1, 2].map(bt).join('')}<div class="wx-blk"><div class="wx-bh"><span>Block</span>${Array.from({ length: B }, (_, b) => `<button type="button" data-b="${b}" aria-label="Open block ${b + 1}">${b + 1}</button>`).join('')}</div>${[3, 4, 5, 6, 7].map(bt).join('')}</div>${[8, 9, 10].map(bt).join('')}</div>`; mapEl = m.querySelector('.wx-map');
      mapEl.addEventListener('click', e => { const s = e.target.closest('[data-s]'), b = e.target.closest('[data-b]'); if (s) { wo.classList.remove('showdeck'); goTo(+s.dataset.s); } else if (b) { wo.classList.remove('showdeck'); goTo(inBlock(st.s) ? st.s : AT.att, { b: +b.dataset.b }); } });
      const more = ctx.el(p, 'details', '', '<summary>More settings</summary>'), b = ctx.el(more, 'div', ''); headSeg = b; PG.ui.seg(b, { label: 'Heads shown', value: String(st.head), options: [['-1', 'All'], ['0', '1'], ['1', '2'], ['2', '3'], ['3', '4']], onChange: v => { st.head = +v; rebuild2(); said(); } });
      ctx.el(b, 'ul', 'wx-leg', HEAD.map((c, h) => `<li style="--c:var(--p-${c})"><i></i>Head ${h + 1}</li>`).join('') + '<li style="--c:var(--p-gold)"><i></i>Written by the model</li>').style.margin = '8px 0';
      PG.ui.seg(ctx.el(more, 'div', ''), { label: 'How it chooses', value: st.chance ? 'c' : 'b', options: [['b', 'The likeliest'], ['c', 'By chance']], onChange: v => { st.chance = v === 'c'; said(); } });
      ctx.el(more, 'p', 'wx-note', `The ground holds the last ${MAX} pieces. Your own text stays in this browser. The model has ${model.nParams.toLocaleString('en-US')} weights, trained only on the notes of this course. A chatbot works in the same way, with billions of weights and far more text.`).style.marginTop = '8px'; paintMap();
    }
    const digit = (v, a, b) => { const k = /^\d{1,2}$/.test(String(v)) ? +v : NaN; return k >= a && k <= b ? k : null; };

    return {
      start(a) {
        a = a || {}; st.pr = clamp(parseInt(a.xp, 10) || 0, 0, PROMPTS.length - 1); st.own = null; st.head = digit(a.xh, 1, H) == null ? -1 : +a.xh - 1; st.chance = a.xc === 'c'; st.b = digit(a.xb, 1, B) == null ? 0 : +a.xb - 1; running = true;
        sky = ctx.st.sky; reset(); const old = /^(\d{1,2})\.([1-4])$/.exec(a.xs || ''), s = old ? AT.att : digit(a.xq, 1, STAGES.length) == null ? -1 : +a.xq - 1, i = old ? +old[1] : digit(a.xs, 0, MAX - 1); if (old) st.b = +old[2] - 1;
        st.s = s; st.i = i != null && i < n() - 1 ? i : null; controls(); ctx.nocard(s < 0); fresh = 'all'; fy = still || s >= 0 ? 1e9 : G0 - 9; morph = s === AT.out ? 0 : 1; ctx.stage(stage); if (still) Object.assign(cam, home()); fill(0, true);
      },
      stop() { running = false; delete wo.dataset.tw; auto = false; ph = 'rest'; fy = 1e9; mapEl = headSeg = null; },
      say, explain, labels, frame,
      hear: () => ({ layers: Array.from({ length: B + 1 }, (_, l) => { const y = l ? Bk[l - 1].y0 + 4 : R.emb; return clamp(0.12 + (fy < 1e8 ? Math.exp(-(((fy - y) / 6) ** 2)) : (st.s < 0 ? 0.1 : (l === 0 ? st.s < 3 : inBlock(st.s) && l === st.b + 1) ? 0.4 : 0)), 0, 1); }), sure: top[0] ? top[0].p : 0, solo: null }),
      hit(h) { if (ph !== 'rest') return true; if (h.l === 9) write(h.j); else if (h.l === 8) goTo(AT.att, { b: h.j }); else if (h.s === st.s || (st.s >= 0 && h.l === 0)) { if (st.s < AT.rest) follow(h.j); else goTo(h.s, { i: h.j }); } else goTo(h.s, { i: h.s >= AT.rest ? undefined : h.j }); return true; },
      back() { if (st.s >= 0) { goTo(-1); return true; } if (auto) { auto = false; said(); return true; } return false; },
      enter() { if (ph !== 'rest') return true; if (st.s < 0) goTo(0); else if (st.s < STAGES.length - 1) goTo(st.s + 1); else write(); return true; },
      key(e) { if (e.key === 'PageDown') { if (ph === 'rest') { if (st.s < STAGES.length - 1) goTo(st.s + 1); } } else if (e.key === 'PageUp') { if (ph === 'rest' && st.s >= 0) goTo(st.s - 1); } else return false; e.preventDefault(); return true; },
      side, sky(s) { sky = s; fill(0, true); },
      save: () => ({ xp: st.own == null && st.pr ? st.pr : null, xh: st.head >= 0 ? st.head + 1 : null, xc: st.chance ? 'c' : null, xq: st.s >= 0 ? st.s + 1 : null, xb: st.b ? st.b + 1 : null, xs: st.i != null && st.s >= 0 && st.own == null && text.length === nPrompt ? st.i : null }),
      destroy() { running = false; },
      get state() { return { ph, fy, s: st.s, stage: st.s < 0 ? 'all' : STAGES[st.s].k, b: st.b, i: foc(), auto, n: n(), text: tk.decode(text), written: text.length - nPrompt, top, row, slid, running, f, sees, morph, tiles: S && S.mt.length, links: S && S.ml.length, balls: S && S.mb.length }; }
    };
  };
})();
