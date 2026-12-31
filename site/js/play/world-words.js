/* Playgrounds · World of neurons: the mode "Transformer". A small, real GPT (gpt-weights.js, gpt-algo.js: 4 blocks, 4 heads, trained on this
   course's notes) as a city of light. Every token of the sentence is a street that runs through the four blocks (the residual stream);
   attention is light that runs from the tokens looked at to the token that looks, one storey for each head. At the end the last street
   opens into the likeliest next tokens. "Write the next word" picks one, it flies back to the row, and the city grows by one street.
   Every width, brightness, bar and number comes from the model's own forward pass on the tokens in the row (at most MAX of them).
   Link: xp = prompt, xh = head, xc = c (draw by chance), xs = token.block looked at. A typed prompt never goes into the link. */
(function () {
  'use strict';
  const MAX = 16, TOP = 8, WRITE = 60, GX = 19, DZ = 4.6, FLOOR = [2.3, 4.7, 7.1, 9.5], SEEN = 0.02, TRAIL = 26;
  const X = l => (l - 2) * GX - 9, XB = X(4) + 11, LEN = 30, BY = k => 17.5 - k * 2.9, ZB = 10;   // the bars stand to the right of the last street, ZB nearer to the visitor
  const PROMPTS = ['A large language model predicts the next', 'We compare queries, keys and', 'The learning rate is too', 'The gradient of the loss tells', 'The network learns the'];
  // the four heads, one color each; the engine draws at most four plain link colors: pos, ink, gold and c3
  const HEAD = ['blue', 'teal', 'purple', 'rose'], GAPS = [5, 10, 11, 12];
  const COL = {
    night: { h: [[0.16, 0.50, 1.0], [0.05, 0.86, 0.72], [0.62, 0.30, 1.0], [1.0, 0.24, 0.50]], street: [0.50, 0.66, 1.0], neu: [1.0, 0.74, 0.24] },
    day: { h: [[0.145, 0.388, 0.922], [0.059, 0.561, 0.518], [0.486, 0.227, 0.929], [0.839, 0.2, 0.424]], street: [0.36, 0.45, 0.62], neu: [0.788, 0.541, 0] }
  };
  function css() {
    if (document.getElementById('world-words-style')) return;
    const s = document.createElement('style'); s.id = 'world-words-style'; s.textContent = `
.wo-l.wx-w{font:600 14px/1.15 var(--ui)}.wo-l.wx-w>span{transform:translate(-100%,-50%);padding:.1em .3em;border-radius:5px;transition:color .2s}.wo-l.wx-w.new{color:var(--p-gold)}.wo-l.wx-w.part>span::before{content:"";display:inline-block;width:.42em;height:.16em;margin-right:.12em;vertical-align:.28em;background:currentColor;opacity:.55}
.wo-l.wx-w.on>span{background:var(--c,var(--p-gold));color:#0b0d15;text-shadow:none}.wo[data-sky="day"] .wo-l.wx-w.on>span{color:#fff}
.wo-l.wx-w.tilt{font-size:12.5px}.wo-l.wx-w.tilt>span{transform:translate(-100%,-50%) rotate(-58deg);transform-origin:100% 50%}
.wo-l.wx-b>span{transform:translate(0,-50%);display:inline-flex;gap:.55em;align-items:baseline}.wo-l.wx-b b{font:600 13px/1 var(--mono);opacity:.9}.wo-l.wx-b.win{font-size:16px;color:var(--p-gold)}.wo-l.wx-b.win>span{font-size:inherit}
.wo-l.wx-n>span{font:700 12.5px/1 var(--mono);color:var(--c);background:var(--glass);border-radius:5px;padding:.2em .35em;text-shadow:none}
.wo-l.wx-fly>span{font:700 26px/1 var(--ui);color:var(--p-gold);text-shadow:0 0 18px color-mix(in srgb,var(--p-gold) 80%,transparent),0 0 4px rgba(0,0,0,.6)}.wo[data-sky="day"] .wo-l.wx-fly>span{text-shadow:0 0 10px #fff,0 0 3px #fff}
.wo-cap .wx-t{display:block;font-weight:600}.wo-cap .wx-say{display:block;min-height:3em;margin-top:.15em}
.wx-own{display:flex;gap:6px;margin-top:6px}.wx-own input{flex:1;min-width:0;font:400 13.5px/1.3 var(--ui);padding:.5em .6em;border:1px solid var(--line);border-radius:8px;background:var(--surface);color:var(--ink);-webkit-user-select:text;user-select:text}
.wx-leg{display:grid;gap:4px;margin:0;padding:0;list-style:none;font:400 13px/1.35 var(--ui)}.wx-leg li{display:flex;gap:.6em;align-items:center}.wx-leg i{flex:none;width:18px;height:4px;border-radius:2px;background:var(--c)}
.wo-mod .wx-note{font-size:12.5px;color:var(--ink-2)}.wo-mod .pg-sel select{width:100%;max-width:100%}
@media (max-height:500px){.wo-l.wx-w.tilt,.wo-l.wx-b,.wo-l.wx-b b{font-size:11px}}
@media (max-width:760px),(max-height:500px){.wx-own input{font-size:16px}.wo-cap .wx-say{min-height:2.8em}}`;
    document.head.appendChild(s);
  }
  let model = null;

  window.WorldMods = window.WorldMods || {};
  window.WorldMods.words = ctx => {
    const A = window.PGA.gpt, { E, S3, PG, esc, cam, still, snd, clamp, mix, smooth, F, wo } = ctx; css();
    if (!model) model = A.load(window.PG_GPT_WEIGHTS);
    const tk = model.tokenizer, H = model.cfg.H, B = model.cfg.L;
    const st = { pr: 0, own: null, head: -1, chance: false };
    let text = [], nPrompt = 0, row = [], f = null, top = [], r = null;                     // text: all ids; row: those in the picture
    let sel = null, ph = 'rest', pt = 0, pick = 0, auto = false, fresh = 'all', wv = 9, slid = false, ride = null, sky = 'night';
    let S = null, atts = [], cur = null, hits = [], homeWas = null, running = false;
    const n = () => row.length, Z = i => (i - (n() - 1) / 2) * DZ, col = () => COL[sky];
    const show = id => { const s = tk.isUnk(id) ? '?' : tk.strs[id].trim(); return s || '␣'; }, part = k => k > 0 && /^[a-z0-9]/i.test(tk.strs[row[k].id] || '');   // the rest of a word gets a small dash in front
    const q = id => `“${esc(show(id))}”`, rng = seed => { let a = seed | 0; return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; };
    const words = () => (st.own != null ? st.own : PROMPTS[st.pr]);
    const alpha = (b, h, i, j) => f.layers[b].att[h][i * f.n + j];

    /* ---------- the model ---------- */
    function compute() {
      const from = Math.max(0, text.length - MAX); row = text.slice(from).map((id, k) => ({ id, neu: from + k >= nPrompt }));
      f = A.forward(model, row.map(t => t.id)); top = A.topTokens(A.logitsAt(f, f.n - 1), TOP);
      // how much each block changed a token: the length of what it added, next to the length of the vector (0..1 for the glow)
      f.grow = f.layers.map(L => Float64Array.from({ length: f.n }, (_, i) => { let a = 0, x = 0; for (let k = 0; k < f.d; k++) { const o = L.xout[i * f.d + k]; a += (o - L.xin[i * f.d + k]) ** 2; x += o * o; } return Math.min(1, Math.sqrt(a / x)); }));
    }
    function reset() {
      text = tk.encode(words()); if (!text.length) text = tk.encode(PROMPTS[0]); nPrompt = text.length; r = rng(7 + st.pr); sel = null; ride = null; auto = false; ph = 'rest'; slid = false; compute();
    }

    /* ---------- the scene ---------- */
    // the point of bar k at the share u: to the right of the last street, or on an upright screen a board behind the city that faces the visitor
    let board = false; const upright = () => wo.clientWidth < wo.clientHeight;
    const low = () => wo.clientHeight <= 500, by = k => (low() ? 24 - k * 5 : BY(k));   // a phone held sideways: more room between the bars
    const bar = (k, u) => (board ? [X(B) + 7, 46 - k * 4.5, Z(n() - 1) - 44 + 22 * u] : [XB + LEN * u, by(k), Z(n() - 1) + ZB]);
    // where a word flies: from its bar, high over the city, to the next free place in the row
    function arc(k) { const a = bar(k, top[k].p), b = [X(0), 0.6, Z(n() - 1) + DZ]; return t => [mix(a[0], b[0], t), mix(a[1], b[1], t) + 11 * Math.sin(Math.PI * t), mix(a[2], b[2], t)]; }
    function build(s) {
      sky = s; const N = n(), C = col(), balls = [], tiles = [], links = [], half = (N - 1) / 2 * DZ, c = i => (row[i].neu ? C.neu : C.street); hits = [];
      for (let l = 0; l <= B; l++) for (let i = 0; i < N; i++) { balls.push({ x: X(l), y: 0, z: Z(i), r: 1.0, c: c(i) }); hits.push({ p: [X(l), l ? 0 : 0.2, Z(i)], r: 1.7, l, j: i }); }
      const go = ph === 'pick' || ph === 'fly' ? arc(pick) : null;   // the tail of the word that flies back: pearls of light along its way
      for (let k = 0; k < TRAIL; k++) { const p = go ? go(k / (TRAIL - 1)) : [0, -90, 0]; balls.push({ x: p[0], y: p[1], z: p[2], r: 1.0, c: C.neu }); }
      for (let l = 0; l < B; l++) for (let i = 0; i < N; i++) tiles.push({ x: X(l) + GX / 2, y: 0, z: Z(i), sx: GX / 2 - 1.3, sy: 0.22, sz: 0.6, c: c(i) });
      for (let l = 0; l <= B; l++) for (let i = 0; i < N; i++) tiles.push({ x: X(l), y: 5.6, z: Z(i), sx: 0.1, sy: 4.5, sz: 0.1, c: c(i) });
      for (let l = 0; l <= B; l++) for (let i = 0; i < N; i++) for (let h = 0; h < H; h++) tiles.push({ x: X(l), y: FLOOR[h], z: Z(i), sx: 0.36, sy: 0.36, sz: 0.36, c: C.h[h] });
      for (let l = 0; l <= B; l++) tiles.push({ x: X(l), y: -1.5, z: 0, sx: 0.35, sy: 0.12, sz: half + 2.2, c: C.street });
      board = upright(); const beam = (k, u, w, c) => { const p = bar(k, u / 2), len = Math.max(0.12, (board ? 22 : LEN) * u / 2); tiles.push({ x: p[0], y: p[1], z: p[2], sx: board ? w : len, sy: w, sz: board ? len : w, c }); };
      top.forEach((t, k) => beam(k, t.p, 0.86, C.neu)); top.forEach((t, k) => beam(k, 1, 0.98, C.street));
      atts = [];
      for (let b = 0; b < B; b++) for (let h = 0; h < H; h++) for (let i = 0; i < N; i++) for (let j = 0; j <= i; j++) {
        const a = alpha(b, h, i, j); if (a < SEEN) continue; const e = { a: [X(b) + 0.4, FLOOR[h], Z(j)], b: [X(b + 1) - 0.4, FLOOR[h], Z(i)], bow: 9.5, w: 0.17, seed: ((b * 31 + h * 17 + i * 7 + j * 13) % 97) / 97, gap: GAPS[h] };
        atts.push({ b, h, i, j, a, e }); links.push(e);
      }
      top.forEach((t, k) => links.push({ a: [X(B) + 0.8, 0, Z(N - 1)], b: bar(k, 0), bow: board ? 3 : 5.5, w: 0.26, seed: k / 8, gap: 5 }));
      S = { nb: balls.length, nt: tiles.length, na: atts.length, street: 0, post: B * N, port: B * N + (B + 1) * N, rail: B * N + (B + 1) * N * (1 + H), bar: B * N + (B + 1) * N * (1 + H) + B + 1 }; S.ghost = S.bar + TOP;
      cur = { v: new Float32Array(atts.length), s: new Float32Array(atts.length), cold: true };
      return { balls, tiles, links, rings: [] };
    }
    const rebuild = () => { E.build(build(sky)); fill(0, true); };
    function home() {
      const fr = ctx.free('stage'), tall = fr.asp * fr.fx < 1.05, N = Math.max(n(), 8), w = (N - 1) / 2 * DZ, c = tall ? { yaw: 0.34, pit: 0.62, fov: 44, t: [0, 0, 0] } : { yaw: low() ? 0.6 : 0.74, pit: low() ? 0.5 : 0.38, fov: 32, t: [0, 0, 0] }, P = [];
      if (sel) { const z0 = Z(0), z1 = Math.max(Z(sel.i), z0 + DZ * 5); for (const y of [-2, 12]) P.push([X(sel.b) - (tall ? 9 : 7), Math.min(y, 6), z0], [X(sel.b) - (tall ? 9 : 5), y, z1], [X(sel.b + 1) + 3, y + 1, z0], [X(sel.b + 1) + (tall ? 4 : 9), y + 1, z1]);
        if (!upright() || wo.clientWidth <= 760) return ctx.fit(c, P, fr);   // one block fills the picture
        // a tablet held upright: the panels stand left and right, so the block goes into the room under them
        const Ht = wo.clientHeight, foot = Ht - (ctx.capEl ? ctx.capEl.offsetHeight : 180) - 52, head = Math.min(foot - 260, Math.max(...[...wo.querySelectorAll('.wo-mod,.wo-card')].map(e => e.offsetTop + e.offsetHeight)) + 16), v = ctx.fit(c, P, Object.assign({}, fr, { fx: 0.86, fy: (foot - head) / Ht }));
        const mid = Ht / 2 * (1 - fr.y), up = ((head + foot) / 2 - mid) / Ht * 2 * Math.tan(v.fov * Math.PI / 360) * v.d; v.t = [v.t[0] + Math.sin(v.pit) * Math.cos(v.yaw) * up, v.t[1] + Math.cos(v.pit) * up, v.t[2] - Math.sin(v.pit) * Math.sin(v.yaw) * up]; return v; }
      for (const y of [-1, 11]) for (const s of [-1, 1]) { P.push([X(0) - (tall ? 11 : 5), y < 0 ? y : 5, s * w]); P.push([X(B), y, s * w]); }
      if (upright()) P.push([X(0) - 13, -1, -w - 5], [X(B) + 7, 57, Z(n() - 1) - 37], [X(B) + 7, 47, Z(n() - 1) + 3]);
      else { const zl = Z(n() - 1) + ZB, xe = XB + LEN * Math.max(top[0].p, 0.35) + (low() ? 38 : 15); P.push([XB, by(0) + (low() ? 1 : 5), zl], [xe, by(0) + 1, zl], [xe, by(TOP - 1) - 1, zl]); }
      homeWas = ctx.fit(c, P, fr); return Object.assign({}, homeWas, { t: homeWas.t.slice() });
    }
    const near = () => { const h = homeWas; return h && Math.abs(cam.yaw - h.yaw) < 0.3 && Math.abs(cam.pit - h.pit) < 0.18 && Math.abs(Math.log(cam.d / h.d)) < 0.2; };
    const stage = {
      build, home, min: 5, max: 230, get calm() { return !!ride || ph !== 'rest'; },
      pick(x, y) {
        if (ride || ph !== 'rest') return null;
        // a bar is hit anywhere in its row, its words included; the rows are close together, so the nearest one counts
        if (wv > 4.5 && !sel) { let best = null, bd = 1e9; for (let k = 0; k < TOP; k++) { const a = ctx.proj(bar(k, 0)), b = ctx.proj(bar(k, top[k].p)); if (!a || !b || x < a[0] - 12 || x > b[0] + 88) continue; const u = clamp((x - a[0]) / ((b[0] - a[0]) || 1), 0, 1), d = Math.abs(y - mix(a[1], b[1], u)); if (d < bd) { bd = d; best = { p: bar(k, 0), r: 1.3, l: 9, j: k }; } } if (best && bd < 13) return best; }
        return ctx.pickFrom(hits, x, y);
      },
      // the engine knows four plain link colors, but takes the last one from the same place as the second (pal.ink). It reads that place twice for
      // one picture: first for links of kind 10, then for kind 12, so a getter can hand out head 2 and then head 4
      draw() {
        const C = col(), pal = Object.assign({}, S3.SKY[sky], { pos: C.h[0], neg: C.neu, gold: C.h[2] }); let k = 0; Object.defineProperty(pal, 'ink', { get: () => (k++ ? C.h[3] : C.h[1]) });
        return { pal, bloom: 0.36, gain: ride ? 0.5 : 1, fog: Math.max(200, cam.d * 2.6), dots: 3, wide: 1 };
      }
    };

    /* ---------- what lights up: called for every picture ---------- */
    const wave = (i, l) => (fresh === 'all' || i === n() - 1 ? smooth(l - 0.4, l + 0.05, wv) : 1), puls = l => (wv < 6 ? Math.exp(-(((wv - l) * 2.6) ** 2)) : 0);
    const open = h => st.head < 0 || st.head === h, ease = t => t * t * (3 - 2 * t);
    function fill(dt, now) {
      const N = n(), e = now || still ? 1 : 1 - Math.exp(-dt * 9), last = N - 1, set = (T, k, v, hv, d) => { T[k * 4] = v; T[k * 4 + 1] = hv; T[k * 4 + 2] = d; T[k * 4 + 3] = 0; }, hv = ctx.hov;
      const seenBy = sel ? Array.from({ length: N }, (_, j) => (j <= sel.i ? Math.max(...[0, 1, 2, 3].filter(open).map(h => alpha(sel.b, h, sel.i, j))) : 0)) : null;
      const lit = i => (sel ? (i === sel.i ? 1 : 0.16) : i === last ? 1 : 0.5);
      for (let l = 0; l <= B; l++) for (let i = 0; i < N; i++) {
        const w = wave(i, l), p = fresh === 'all' || i === last ? puls(l) : 0, k = l * N + i, g = l ? f.grow[l - 1][i] : 0.55, on = hv && hv.l === l && hv.j === i ? 1 : 0, src = sel && l === sel.b ? seenBy[i] : 0, me = sel && i === sel.i && (l === sel.b + 1 || l === sel.b) ? 1 : 0;
        set(E.balls, k, clamp(g * lit(i) + p * 0.7 + src * 0.9 + me * 0.3, 0, 1.2), Math.max(on, me * 0.8), w * (sel ? (i === sel.i || src > 0.05 ? 1 : 0.4) : 1));
        if (l < B) set(E.tiles, S.street + k, clamp(0.42 * lit(i) + (fresh === 'all' || i === last ? puls(l + 0.5) : 0) * 0.8, 0, 1), 0, smooth(l, l + 0.6, wv) * (fresh === 'all' || i === last ? 1 : 0) + (fresh !== 'all' && i !== last ? 1 : 0));
        set(E.tiles, S.post + k, 0.14 * lit(i) + p * 0.4, 0, w * (sel && i !== sel.i && src < 0.05 ? 0.35 : 0.8));
        for (let h = 0; h < H; h++) { const o = open(h), a = sel ? (l === sel.b && i <= sel.i ? alpha(sel.b, h, sel.i, i) : l === sel.b + 1 && i === sel.i ? 0.9 : 0) : 0.35; set(E.tiles, S.port + k * H + h, o ? clamp(0.12 + a + p * 0.6, 0, 1) : 0, 0, w * (o ? (sel && a < 0.03 ? 0.3 : 1) : 0.12)); }
      }
      for (let l = 0; l <= B; l++) set(E.tiles, S.rail + l, 0.16 + puls(l) * 0.8, 0, fresh === 'all' ? smooth(l - 0.4, l, wv) * 0.8 : 0.8);
      const rv = smooth(4.1, 4.7, wv), busy = ph === 'pick' || ph === 'fly', dimB = sel ? 0.25 : 1;
      top.forEach((t, k) => {
        const len = Math.max(0.24, LEN * t.p) * rv, mine = busy && k === pick, on = hv && hv.l === 9 && hv.j === k ? 1 : 0; if (!board) E.bar(S.bar + k, XB + len / 2, len / 2);
        set(E.tiles, S.bar + k, mine ? 1.1 : busy ? 0.2 : 0.62 + 0.3 * on, on, rv > 0.01 ? (board ? rv : 1) * dimB * (busy && !mine ? 0.4 : 1) : 0); set(E.tiles, S.ghost + k, 0, on * 0.6, rv * 0.35 * dimB * (busy && !mine ? 0.4 : 1));
        const q4 = (S.na + k) * 4, v = Math.pow(t.p, 0.7); E.links[q4] = -1; E.links[q4 + 1] = -v; E.links[q4 + 2] = smooth(3.9, 4.5, wv) * dimB * (busy && !mine ? 0.25 : 0.9); E.links[q4 + 3] = 0;
      });
      for (let q0 = 0; q0 < S.na; q0++) {
        const a = atts[q0]; let v = 0;
        if (open(a.h)) { if (ride) v = ride.k === q0 ? 1.4 : a.i === sel.i && a.b === sel.b ? 0.35 : 0; else if (sel) v = a.i === sel.i ? (a.b === sel.b ? 1.25 : 0.14) : 0; else v = a.i === last ? 1 : st.head < 0 ? 0.26 : 0.6; }
        const nw = fresh === 'all' || a.i === last, g = nw ? smooth(a.b + 0.15, a.b + 0.8, wv) : 1, p = nw ? puls(a.b + 0.55) : 0; v *= g;
        cur.v[q0] = cur.cold ? v : mix(cur.v[q0], v, e); const s = clamp(a.a * (1 + 0.8 * p), 0, 1), k = q0 * 4; E.links[k] = 1; E.links[k + 1] = s; E.links[k + 2] = cur.v[q0] < 0.004 ? 0 : cur.v[q0]; E.links[k + 3] = 0;
      }
      cur.cold = false;
      for (let k = 0; k < TRAIL; k++) { const d = ph === 'fly' ? ease(pt) * (TRAIL - 1) - k : -1, v = d > -0.5 ? Math.exp(-Math.max(0, d) * 0.28) : 0; set(E.balls, (B + 1) * N + k, v * 1.2, v * 0.5, v < 0.03 ? 0 : v); }
      E.push();
    }

    /* ---------- writing: pick → fly → grow → the wave ---------- */
    function choose() { if (!st.chance) return 0; let u = r() * top.reduce((s, t) => s + t.p, 0); for (let k = 0; k < TOP; k++) { u -= top[k].p; if (u < 0) return k; } return 0; }
    function write(k) {
      if (ph !== 'rest' || text.length - nPrompt >= WRITE) return; if (ride) endRide(true); if (sel) clear(true);
      if (wv < 4.9) wv = 9; pick = k == null ? choose() : k; ph = 'pick'; pt = 0; rebuild(); snd.note(pick + 3, 0.06); said();
      if (still) { land(); return; }
      if (!near() && !auto) ctx.fly(home(), 1.0);
    }
    function land() {
      const full = n() === MAX; text.push(top[pick].id); snd.chord([0, 4, 7]); compute(); slid = full; fresh = full ? 'all' : 'last'; ph = still ? 'rest' : 'wave'; wv = still ? 9 : -0.3; pt = 0;
      // the row is centered, so every street moves by half a place (by a whole one when the first token drops out): the camera moves with it
      const dz = full ? -DZ : -DZ / 2, keep = near(), fl = ctx.flight; cam.t = [cam.t[0], cam.t[1], cam.t[2] + dz]; if (fl) { fl.from.t = [fl.from.t[0], fl.from.t[1], fl.from.t[2] + dz]; fl.to.t = [fl.to.t[0], fl.to.t[1], fl.to.t[2] + dz]; }
      rebuild(); if (keep || still) { const h = home(); if (still) Object.assign(cam, h); else if (Math.abs(Math.log(h.d / cam.d)) > 0.004 || Math.hypot(h.t[0] - cam.t[0], h.t[2] - cam.t[2]) > 0.3) ctx.fly(Object.assign(h, { yaw: cam.yaw, pit: cam.pit }), 1.5); } said();
    }
    const full = () => text.length - nPrompt >= WRITE;
    function keep(v) { auto = v; if (still && v) { for (let k = 0; k < 5 && !full(); k++) write(); auto = false; } else if (v && ph === 'rest') write(); said(); }

    /* ---------- looking at one token ---------- */
    // the looks of token i in block b, the largest first
    const looks = (i, b) => { const o = []; for (let h = 0; h < H; h++) if (open(h)) for (let j = 0; j <= i; j++) o.push({ h, j, a: alpha(b, h, i, j) }); return o.sort((x, y) => y.a - x.a); };
    function select(i, b, move) { ride = null; auto = false; const t = looks(i, b)[0]; sel = { i, b, h: t.h, j: t.j }; if (wv < 5) wv = 9; snd.note(i, 0.06); ctx.nocard(false); said(); if (!move || move !== 'stay') ctx.fly(home(), 1.5); }
    function clear(quiet) { ride = null; sel = null; ctx.nocard(); wo.classList.remove('showcard'); if (!quiet) said(); ctx.fly(home(), quiet ? 0.9 : 1.6); }
    const said = () => { ctx.say(); ctx.refreshCard(); ctx.save(); };
    // the camera's angles for an eye and a point it looks at
    const poseOf = (eye, to, fov) => { const d = Math.hypot(to[0] - eye[0], to[1] - eye[1], to[2] - eye[2]) || 1, v = to.map((t, k) => (t - eye[k]) / d); return { t: to, d, yaw: Math.atan2(-v[2], v[0]), pit: -Math.asin(clamp(v[1], -1, 1)), fov }; };
    const along = t => { const e = ride.e, a = S3.bez(e, clamp(t - 0.12, 0, 1)), b = S3.bez(e, clamp(t + 0.10, 0, 1)), back = t < 0.12 ? (0.12 - t) * GX : 0, on = t > 0.90 ? (t - 0.90) * GX : 0; return poseOf([a[0] - back, a[1] + 0.85, a[2]], [b[0] + on, b[1] + 0.1, b[2]], 72); };
    function rideOn(h, j) {
      if (h != null) { sel.h = h; sel.j = j; } const k = atts.findIndex(a => a.b === sel.b && a.i === sel.i && a.h === sel.h && a.j === sel.j); if (k < 0) return;
      ride = { k, e: atts[k].e, t: 0, go: false, step: 0 }; wo.classList.remove('showcard'); if (still) { ride.t = 0.5; ride.step = 2; Object.assign(cam, along(0.35)); ride.go = false; said(); return; }
      ctx.fly(along(0), 1.9, () => { if (ride) { ride.go = true; snd.whoosh(4.5); } }); said();
    }
    function endRide(quiet) { ride = null; if (quiet) return; ctx.fly(home(), 1.8); said(); }

    /* ---------- the words ---------- */
    const story = () => { const s = tk.decode(text.slice(0, nPrompt)), w = tk.decode(text.slice(nPrompt)), M = wo.clientWidth < 700 || low() ? 72 : 120, room = Math.max(16, M - w.length), a = s.length > room ? '… ' + s.slice(-room).replace(/^\S*\s/, '') : s, b = w.length > M ? '…' + w.slice(1 - M) : w; return `<span class="wx-t">${w.length > M ? '' : esc(a)}${b ? `<b>${esc(b)}</b>` : ''}</span>`; };
    const cap = (t, p, b) => ({ k: 'Transformer', t, p: `${story()}<span class="wx-say">${p}</span>`, b });
    function say() {
      const p1 = top[0];
      if (ride) {
        const c = A.explainCell(f, sel.b, sel.h, sel.i, sel.j), me = q(row[sel.i].id), it = q(row[sel.j].id), T = [`It starts at ${it}. The key of ${it} says what it has to offer, the query of ${me} what it is looking for. Their match has the score <b>${F(c.scaled, 2)}</b>.`,
          `All matches of ${me} are turned into shares that add up to 100%. This one gets <b>${ctx.pct(c.alpha)}</b>.`, `So <b>${ctx.pct(c.alpha)}</b> of the value of ${it}, 32 numbers, arrives and is added to the street of ${me}.`];
        return cap(`Along the light from ${it} to ${me}`, still ? T.slice(0, 2).join(' ') : T[ride.step], [{ t: 'Step back', on: true, f: () => endRide() }]);
      }
      if (sel) {
        const t = looks(sel.i, sel.b)[0], me = q(row[sel.i].id), own = t.j === sel.i;
        return cap(`${me} looks at ${own ? 'itself' : q(row[t.j].id)} most: ${ctx.pct(t.a)}`, sel.i === 0 ? 'It is the first piece of the text, so there is nothing before it: it can only look at itself.' : `Block ${sel.b + 1}, head ${t.h + 1}. It can look at itself and at the ${sel.i === 1 ? 'piece' : sel.i + ' pieces'} before it, never at what comes after.`,
          [{ t: 'Fly along this look', on: true, f: () => rideOn(t.h, t.j) }, { t: sel.b < B - 1 ? `On to block ${sel.b + 2}` : 'Back to block 1', f: () => select(sel.i, (sel.b + 1) % B) }, { t: '← Piece', no: sel.i === 0, f: () => side(-1) }, { t: 'Piece →', no: sel.i === n() - 1, f: () => side(1) }, { t: 'Show all', f: () => clear() }]);
      }
      const wr = text.length > nPrompt, more = [{ t: 'Write the next word', on: !auto, no: ph !== 'rest' || full(), f: () => write() }, auto ? { t: 'Stop', on: true, f: () => { auto = false; said(); } } : { t: 'Keep writing', no: ph !== 'rest' || full(), f: () => keep(true) }, { t: 'Start again', no: !wr || ph !== 'rest', f: () => again() }];
      if (ph === 'pick' || ph === 'fly') return cap(`It writes ${q(top[pick].id)}`, st.chance ? `Drawn by chance among the ${TOP} likeliest. This one had ${ctx.pct(top[pick].p)}.` : pick ? `Your choice. The model gave it ${ctx.pct(top[pick].p)}.` : `The likeliest piece, ${ctx.pct(top[pick].p)}. It flies back and becomes part of the text.`, more);
      if (ph === 'wave') return cap(`${q(row[n() - 1].id)} is now part of the text`, slid ? `The row has room for ${MAX} pieces, so the first one dropped out. Now every street is computed again.` : 'Its own street runs through the four blocks and looks back at the others. The old streets stay as they are: they cannot see it.', more);
      if (full()) return cap('That is enough for one text', `${WRITE} pieces written, one at a time. The model is tiny and has read only this course, so its text sounds right but often means little.`, more);
      return cap(`${wr ? 'Next' : 'What comes next'}? ${q(p1.id)}, ${ctx.pct(p1.p)} sure`, wr ? `${p1.p > 0.5 ? 'The model is quite sure here.' : p1.p < 0.12 ? 'Many pieces could follow, so no bar is long.' : 'A few pieces are likely.'} Write on, or click a bar to choose the next piece yourself.` : 'Every street is one piece of the text. Light runs to it from the pieces it looks at. Click a street to see its looks, or a bar to choose what comes next.', more);
    }
    function explain() {
      if (!sel) return null; const c = A.explainCell(f, sel.b, sel.h, sel.i, sel.j), me = q(row[sel.i].id), it = sel.i === sel.j ? 'itself' : q(row[sel.j].id), L = looks(sel.i, sel.b).slice(0, 5), hc = h => `var(--p-${HEAD[h]})`;
      const e = Math.exp(c.scaled), sum = c.Zshift * Math.exp(c.maxShift), D = sum < 100 ? 2 : 0, big = sum >= 1e5;
      return { kicker: `Block ${sel.b + 1} · head ${sel.h + 1}`, color: hc(sel.h), title: `${me} looks at ${it}`,
        body: `<p>Every piece of text asks a question, its <b>query</b>. It also holds up a sign, its <b>key</b>, and carries a message, its <b>value</b>. The better a key matches the query, the more of that value arrives.</p><p>The strongest looks here:</p><ul class="wo-lst">${L.map(t => `<li><button type="button" data-wx="${t.h},${t.j}" style="--c:${hc(t.h)}" title="Fly along this look"><span>${q(row[t.j].id)}${t.j === sel.i ? ' (itself)' : ''} · head ${t.h + 1}</span><b>${ctx.pct(t.a)}</b></button></li>`).join('')}</ul>`,
        tex: big ? `\\text{share}=\\frac{e^{${F(c.scaled, 2).replace('−', '-')}}}{\\text{sum for all ${sel.i + 1}}}=${c.alpha.toFixed(2)}` : `\\text{share}=\\frac{e^{${F(c.scaled, 2).replace('−', '-')}}}{\\text{sum for all ${sel.i + 1}}}=\\frac{${e.toFixed(D)}}{${sum.toFixed(D)}}${(+e.toFixed(D) / +sum.toFixed(D)).toFixed(2) === c.alpha.toFixed(2) ? '=' : '\\approx'}${c.alpha.toFixed(2)}`,
        rows: [['Query · key, divided by √32', F(c.scaled, 2)], ['Share of the look', ctx.pct(c.alpha)], ['Pieces it may look at', String(sel.i + 1)]], foot: 'The shares of one head add up to 100%. The four heads look at the same time, each for something else.' };
    }

    /* ---------- names and numbers in the picture ---------- */
    function labels(small) {
      const N = n(), last = N - 1, W = wo.clientWidth, tilt = (Math.cos(cam.yaw) > 0.88 || (low() && !sel)) && !ride, sb = sel ? looks(sel.i, sel.b) : null, best = {}; if (sb) sb.forEach(t => { if (!best[t.j]) best[t.j] = t; });
      for (let i = 0; i < N; i++) {
        const w = wave(i, 0); if (w < 0.05) continue; const on = sel && sel.i === i, hv = ctx.hov && ctx.hov.l < 9 && ctx.hov.j === i, a = sel ? (best[i] ? best[i].a : 0) : 1;
        if (ride || (sel && i > sel.i)) continue; const p = [X(sel ? sel.b : 0) - 1.7, -0.2, Z(i)];   // the names stand where the looks start
        ctx.lab('w' + i, p, esc(show(row[i].id)), `wx-w${row[i].neu ? ' new' : ''}${part(i) ? ' part' : ''}${on || hv ? ' on' : ''}${tilt ? ' tilt' : ''}`, { op: w * (sel && !on ? clamp(0.3 + a * 2, 0, 1) : 1), c: 'var(--p-gold)' });
      }
      if (sel) {
        if (!ride) { ctx.lab('me', [X(sel.b + 1) + 1, 11.4, Z(sel.i)], `<b>${esc(show(row[sel.i].id))}</b> looks back`, 'tag', { c: 'var(--p-gold)' });
          let m = 0; for (const j of Object.keys(best)) { const t = best[j]; if (t.a < 0.06 || ++m > 9) continue; ctx.lab('n' + j, [X(sel.b), FLOOR[t.h] + 0.9, Z(+j)], ctx.pct(t.a), 'wx-n', { dy: -6, c: `var(--p-${HEAD[t.h]})` }); } }
        else { ctx.lab('ra', [X(sel.b), FLOOR[sel.h] + 1.7, Z(sel.j)], `${esc(show(row[sel.j].id))} <small>its key and value</small>`, 'tag', { c: `var(--p-${HEAD[sel.h]})` }); ctx.lab('rb', [X(sel.b + 1), FLOOR[sel.h] + 1.7, Z(sel.i)], `${esc(show(row[sel.i].id))} <small>its query</small>`, 'tag', { c: 'var(--p-gold)' }); }
      }
      if (ride) return;
      const zf = Z(0) - 2.5; for (let l = 1; l <= B; l++) { const g = fresh === 'all' ? smooth(l - 0.6, l - 0.2, wv) : 1; if (g > 0.05) ctx.lab('B' + l, [X(l - 0.5), 13.4, zf], `Block ${l}`, 'big', { op: g * (sel && sel.b !== l - 1 ? 0.35 : 1), box: small ? [62, 18] : [92, 26] }); }
      const rv = smooth(4.3, 4.8, wv), busy = ph === 'pick' || ph === 'fly'; if (rv > 0.03) top.forEach((t, k) => { if (ph === 'fly' && k === pick) return; const mine = busy && k === pick; ctx.lab('b' + k, bar(k, t.p), `<span>${esc(show(t.id))}</span><b>${ctx.pct(t.p)}</b>`, `wx-b${mine ? ' win' : ''}`, { dx: small ? 9 : 16, op: rv * (sel ? 0.25 : busy && !mine ? 0.3 : 1) }); });
      if (ph === 'fly') { const p = arc(pick)(ease(pt)); ctx.lab('fly', p, esc(show(top[pick].id)), 'wx-fly', { dy: -16 }); }
      if ((W > 1000 || board) && !sel && rv > 0.03 && !busy) ctx.lab('NT', bar(board ? -1.2 : -1.6, board ? 0.4 : 0.16), 'Next piece', 'big', { op: rv, box: [130, 26] });
    }

    /* ---------- the clock ---------- */
    function frame(dt) {
      if (!f) return; const v = auto ? 1.55 : 1; if (board !== upright()) { rebuild(); if (!ride) ctx.fly(home(), 0.6); }   // the window was turned
      if (ph === 'pick') { pt += dt * v / 0.55; if (pt >= 1) { ph = 'fly'; pt = 0; said(); } }
      else if (ph === 'fly') { pt += dt * v / 1.15; if (pt >= 1) land(); }
      else if (ph === 'wave') { wv += dt * v * 5.2 / (fresh === 'all' ? 2.0 : 1.7); if (wv >= 5) { ph = 'rest'; wv = 5; pt = 0; if (full()) auto = false; said(); } }
      else if (wv < 9) { const was = wv; wv += dt * 5.2 / 2.6; if (was < 5 && wv >= 5) wv = 9; }
      else if (auto) { pt += dt; if (pt > 0.3) write(); }
      if (ph === 'rest' && auto && wv >= 5 && wv < 9) wv = 9;
      if (ride && ride.go) {
        ride.t = Math.min(1, ride.t + dt / 7.5); const p = along(ride.t), k = 1 - Math.exp(-dt * 7); let y = p.yaw; while (y - cam.yaw > Math.PI) y -= 2 * Math.PI; while (y - cam.yaw < -Math.PI) y += 2 * Math.PI;
        cam.t = p.t; cam.d = p.d; cam.yaw = mix(cam.yaw, y, k); cam.pit = mix(cam.pit, p.pit, k); cam.fov = mix(cam.fov, p.fov, k); const s = ride.t < 0.34 ? 0 : ride.t < 0.68 ? 1 : 2; if (s !== ride.step) { ride.step = s; snd.note(4 + s * 2, 0.05); ctx.say(); } if (ride.t >= 1) endRide();
      }
      fill(dt);
    }

    /* ---------- the controls ---------- */
    function again() { reset(); fresh = 'all'; wv = still ? 9 : -0.4; ctx.nocard(); wo.classList.remove('showdeck', 'showcard'); rebuild(); const h = home(); if (still) Object.assign(cam, h); else ctx.fly(h, 1.4); said(); }
    function side(d) { if (!sel) return false; const i = clamp(sel.i + d, 0, n() - 1); if (i !== sel.i) select(i, sel.b); return true; }
    function controls() {
      const p = ctx.panel('A small GPT'), sec = () => ctx.el(p, 'section', ''); let own = null;
      const a = sec(); PG.ui.select(a, { label: 'The text it continues', value: String(st.own != null ? 0 : st.pr), options: PROMPTS.map((t, k) => [String(k), t]), onChange: v => { st.pr = +v; st.own = null; own.value = ''; again(); } });
      const f1 = ctx.el(a, 'form', 'wx-own', `<input type="text" maxlength="160" autocomplete="off" spellcheck="false" aria-label="Your own text" placeholder="Or type your own"><button type="submit" class="btn">Use it</button>`); own = f1.querySelector('input'); if (st.own != null) own.value = st.own;
      f1.addEventListener('submit', e => { e.preventDefault(); const t = own.value.trim(); if (!t || !tk.encode(t).length) return; st.own = t; a.querySelector('select').value = ''; own.blur(); again(); });
      ctx.el(a, 'p', 'wx-note', `The row shows the last ${MAX} pieces. Your own text stays in this browser.`).style.marginTop = '6px';
      const b = sec(); PG.ui.seg(b, { label: 'Heads', value: String(st.head), options: [['-1', 'All'], ['0', '1'], ['1', '2'], ['2', '3'], ['3', '4']], onChange: v => { st.head = +v; if (sel) select(sel.i, sel.b); else said(); } });
      ctx.el(b, 'ul', 'wx-leg', HEAD.map((c, h) => `<li style="--c:var(--p-${c})"><i></i>Head ${h + 1}</li>`).join('') + '<li style="--c:var(--p-gold)"><i></i>Written by the model</li>').style.marginTop = '8px';
      const c = sec(); PG.ui.seg(c, { label: 'How it chooses', value: st.chance ? 'c' : 'b', options: [['b', 'The likeliest'], ['c', 'By chance']], onChange: v => { st.chance = v === 'c'; said(); } });
      ctx.el(sec(), 'p', 'wx-note', `${model.nParams.toLocaleString('en-US')} weights, trained only on the notes of this course. A chatbot works the same way, with billions of weights and far more text.`);
    }
    const onCard = e => { const b = e.target.closest && e.target.closest('[data-wx]'); if (!b || !sel || ph !== 'rest') return; const [h, j] = b.dataset.wx.split(',').map(Number); rideOn(h, j); };

    return {
      start(a) {
        a = a || {}; st.pr = clamp(parseInt(a.xp, 10) || 0, 0, PROMPTS.length - 1); st.own = null; st.head = ['1', '2', '3', '4'].includes(String(a.xh)) ? +a.xh - 1 : -1; st.chance = a.xc === 'c'; running = true;
        sky = ctx.st.sky; controls(); ctx.nocard(); reset(); fresh = 'all'; wv = still ? 9 : -1.4; wo.addEventListener('click', onCard); ctx.stage(stage); if (still) Object.assign(cam, home());
        const s = /^(\d+)\.([1-4])$/.exec(a.xs || ''); if (s && +s[1] < n()) select(+s[1], +s[2] - 1); fill(0, true);
      },
      stop() { running = false; auto = false; ride = null; sel = null; ph = 'rest'; wo.removeEventListener('click', onCard); },
      say, explain, labels, frame,
      hear: () => ({ layers: Array.from({ length: B + 1 }, (_, l) => clamp(0.12 + puls(l), 0, 1)), sure: top[0] ? top[0].p : 0, solo: ride ? { v: atts[ride.k].a, up: 0.4 } : null }),
      hit(h) { if (ph !== 'rest' || ride) return true; if (h.l === 9) write(h.j); else select(h.j, Math.max(0, h.l - 1)); return true; },
      back() { if (ride) { endRide(); return true; } if (sel) { clear(); return true; } if (auto) { auto = false; said(); return true; } return false; },
      enter() { if (ride) return true; if (sel) rideOn(sel.h, sel.j); else write(); return true; },
      side, sky(s) { sky = s; },
      save: () => ({ xp: st.own == null && st.pr ? st.pr : null, xh: st.head >= 0 ? st.head + 1 : null, xc: st.chance ? 'c' : null, xs: sel && st.own == null && text.length === nPrompt ? `${sel.i}.${sel.b + 1}` : null }),
      destroy() { running = false; wo.removeEventListener('click', onCard); },
      get state() { return { ph, wv, sel, ride, auto, n: n(), text: tk.decode(text), written: text.length - nPrompt, top, row, slid, running, atts: atts.length }; }
    };
  };
})();
