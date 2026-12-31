/* Playgrounds · World of neurons, the convolutional network: a scene of its own in the 3-D world (a guest of world.js, see "guests" there).
   The network is world-conv-algo.js. From left to right: the picture, six filters of 3 x 3 weights, their six maps, the maps after pooling,
   twelve maps of a second layer, pooled again, ten answers.

   A run ("slide") has phases: 0 the filters slide over the picture, 1 pooling, 2 the second filters slide, 3 pooling, 4 the answers, 5 done.
   The window, its frame and the lines that follow it are the engine's "inside" set (E.inner), whose places may change in every picture;
   everything else stands still and only changes its brightness. */
(function () {
  'use strict';
  window.WorldMods = window.WorldMods || {};
  window.WorldMods.conv = ctx => {
    const C = window.PGA['world-conv'], { A, S3, E, el, wo, cam, st, clamp, mix, still } = ctx, C1 = C.DEF.c1, C2 = C.DEF.c2, TESTX = A.images('test');
    const f2 = v => ctx.F(Math.abs(v) < 0.005 ? 0 : v, 2), sg = v => (v >= 0 || Math.abs(v) < 0.005 ? '+' : '') + f2(v), COUNT = [64, 16, 16, 4, 1], DONE = 5;
    if (!document.getElementById('world-conv-style')) {
      const s = document.createElement('style'); s.id = 'world-conv-style'; s.textContent = `
.wo.cv-on .wo-card{display:none!important}.wo.noui .cv-calc{display:none!important}.wo .cv-sec{border-top:1px solid color-mix(in srgb,var(--ink) 13%,transparent);padding-top:10px}.wo .cv-sec .wo-row{margin-top:7px}
.cv-pic{display:grid;grid-template-columns:78px 1fr;gap:11px;align-items:center;font:500 13px/1.4 var(--ui)}.cv-pic canvas{width:78px;height:78px;border-radius:9px;border:1px solid var(--line)}.cv-pic b{font:700 28px/1 var(--ui);color:var(--p-gold);margin-right:.15em}
.cv-dir{display:grid;grid-template-columns:repeat(5,1fr);gap:5px;margin-top:7px}.wo .cv-dir .btn{padding:.5em 0;font-size:14px}.cv-row{display:flex;justify-content:space-between;gap:.6em;font:500 13px/1.45 var(--ui)}.cv-row b{font-family:var(--mono)}
.cv-fil{display:grid;grid-template-columns:repeat(6,1fr);gap:5px}.cv-fil button{padding:3px;border:2px solid transparent;border-radius:8px;background:color-mix(in srgb,var(--sunk) 75%,transparent);cursor:pointer}.cv-fil button[aria-pressed="true"]{border-color:var(--p-gold)}.cv-fil svg{display:block;width:100%;height:auto}
.cv-live{display:block;margin-top:.25em;font:600 12.5px/1.5 var(--mono);color:var(--p-gold);min-height:1.5em;white-space:nowrap}.cv-calc{position:absolute;z-index:3;right:12px;top:70px;width:324px;max-height:calc(100% - 84px);overflow:auto;scrollbar-width:thin;padding:13px 15px 14px;background:color-mix(in srgb,var(--surface) 93%,transparent)}.cv-calc h3{margin:0;font:600 12px/1.3 var(--head);letter-spacing:.12em;text-transform:uppercase;color:var(--p-gold)}.cv-calc h2{margin:.2em 0 .5em;font:700 16px/1.3 var(--ui)}.cv-calc p{margin:.55em 0 0;font:400 13.5px/1.48 var(--ui)}
.cv-g{display:grid;grid-template-columns:1fr auto 1fr auto 1fr;gap:4px;align-items:center}.cv-g>i{font:600 15px/1 var(--ui);color:var(--ink-2);font-style:normal}.cv-g div{display:grid;grid-template-columns:repeat(3,1fr);gap:2px}.cv-g span{display:grid;place-items:center;aspect-ratio:1;border-radius:4px;font:600 10px/1 var(--mono);letter-spacing:-.04em;border:1px solid transparent}.cv-g small{font:600 11px/1.6 var(--ui);color:var(--ink-2);text-align:center}
.cv-sum{margin-top:.6em;font:600 13px/1.6 var(--mono);color:var(--ink)}.cv-sum b{color:var(--p-gold);font-size:15px}.cv-bar{display:grid;grid-template-columns:8.2em 1fr 3.2em;gap:8px;align-items:center;font:500 12.5px/1.5 var(--ui);margin-top:4px}.cv-bar i{display:block;height:10px;border-radius:5px;background:var(--c)}.cv-bar u{text-decoration:none;display:block;border-radius:5px;background:color-mix(in srgb,var(--ink) 12%,transparent)}.cv-bar b{font-family:var(--mono);text-align:right}
@media (max-width:1180px){.cv-calc{width:290px}.cv-g span{font-size:9px}}@media (max-width:760px){.cv-calc{display:none;top:108px;left:6px;right:6px;width:auto;z-index:5;max-height:calc(100% - 122px)}.wo.showcard .cv-calc{display:block}.cv-g span{font-size:12px}}
@media (max-height:500px){.cv-calc{display:none;top:58px;right:var(--sr);left:auto;width:min(340px,48%);max-height:calc(100% - 64px);z-index:5}.wo.showcard .cv-calc{display:block}}`;
      document.head.appendChild(s);
    }

    /* ---------- places ---------- */
    const X = { px: -46, fil: -33, a1: -19, p1: 0, a2: 15, p2: 29, out: 44 }, RING = { fil: 8.6, a1: 12.2, p1: 8.8, a2: 13, p2: 8.6, out: 7.4 }, PIT = { px: 2.3, fil: 1.75, a1: 1.16, p1: 1.6, a2: 1.38, p2: 1.7 };
    const ring = (k, n, R) => { const t = Math.PI * (2 * k + 1) / n; return [R * Math.cos(t), R * Math.sin(t)]; };   // [up, right]
    const spot = (L, k, r, c) => { const n = { px: 8, fil: 3, a1: 8, p1: 4, a2: 4, p2: 2 }[L], [y, z] = L === 'px' ? [0, 0] : ring(k, L === 'a2' || L === 'p2' ? C2 : C1, RING[L]), q = PIT[L]; return [X[L], y + ((n - 1) / 2 - r) * q, z + (c - (n - 1) / 2) * q]; };
    const outAt = k => { const t = k * Math.PI / 5; return [X.out, RING.out * Math.cos(t), RING.out * Math.sin(t)]; };
    // every tile: { L: layer, k: map, r, c, p: place, r0: half size }. off[L] = index of the first tile of the layer
    const T0 = [], off = {}, SIZE = { px: [1, 8], fil: [C1, 3], a1: [C1, 8], p1: [C1, 4], a2: [C2, 4], p2: [C2, 2] }, CODE = { px: 0, fil: 1, a1: 2, p1: 3, a2: 4, p2: 5, out: 6 };
    for (const L of ['px', 'fil', 'a1', 'p1', 'a2', 'p2']) { off[L] = T0.length; const [m, n] = SIZE[L]; for (let k = 0; k < m; k++) for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) T0.push({ L, k, row: r, col: c, i: (k * n + r) * n + c, p: spot(L, k, r, c), r: PIT[L] * 0.5, l: CODE[L], j: T0.length }); }
    const NT = T0.length, NEG = NT, MIN = NT + 54, BAR = NT + 108, TILES = NT + 118, OUTS = Array.from({ length: 10 }, (_, k) => ({ L: 'out', k, p: outAt(k), r: 1.5, l: 6, j: k })), SPOTS = T0.concat(OUTS);
    const at = (L, k, r, c) => off[L] + (k * SIZE[L][1] + r) * SIZE[L][1] + c;
    // lines that stand still: the four tiles of a block to their pooled tile, first maps to second maps, the last numbers to the answers
    const LK = []; const lk = (a, b, w, bow, o) => LK.push(Object.assign({ a: [a[0] + 0.3, a[1], a[2]], b: [b[0] - 0.3, b[1], b[2]], w, bow }, o));
    const pools = (K, La, Lb, m, n) => { const s = LK.length; for (let k = 0; k < m; k++) for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) for (let q = 0; q < 4; q++) lk(spot(La, k, 2 * r + (q >> 1), 2 * c + (q & 1)), spot(Lb, k, r, c), 0.045, 6, { K, k, r, c, q }); return s; };
    const L1 = pools('p', 'a1', 'p1', C1, 4), L2 = LK.length; for (let q = 0; q < C2; q++) for (let m = 0; m < C1; m++) { const a = ring(m, C1, RING.p1), b = ring(q, C2, RING.a2); lk([X.p1, ...a], [X.a2, ...b], 0.10, 5, { K: 'm', q, m }); }
    const L3 = pools('q', 'a2', 'p2', C2, 2), L4 = LK.length; for (let j = 0; j < 10; j++) for (let i = 0; i < C2 * 4; i++) lk(spot('p2', i >> 2, (i >> 1) & 1, i & 1), [X.out - 1.4, ...outAt(j).slice(1)], 0.055, 6, { K: 'o', j, i });
    const col = (sky, l) => S3.SKY[sky].tint[l];
    function build(sky) {
      const pal = S3.SKY[sky], cl = { px: col(sky, 0), a1: col(sky, 1), p1: col(sky, 2), a2: col(sky, 3), p2: col(sky, 4) }, tiles = T0.map(t => { const h = t.r * 0.86; return { x: t.p[0], y: t.p[1], z: t.p[2], sx: t.L === 'px' ? 0.38 : 0.2, sy: h, sz: h, c: t.L === 'fil' ? pal.pos : cl[t.L] }; });
      const F0 = T0.slice(off.fil, off.fil + 54), h = PIT.fil * 0.43; F0.forEach(t => tiles.push({ x: t.p[0], y: t.p[1], z: t.p[2], sx: 0.2, sy: h, sz: h, c: pal.neg }));
      F0.forEach(t => tiles.push({ x: t.p[0] - 0.28, y: t.p[1], z: t.p[2], sx: 0.05, sy: 0.09, sz: h * 0.52, c: sky === 'day' ? [0.15, 0.1, 0.08] : [1, 0.95, 0.9] }));   // a minus sign: the second cue next to the color
      OUTS.forEach(o => tiles.push({ x: o.p[0] + 3, y: o.p[1], z: o.p[2], sx: 0.01, sy: 0.55, sz: 0.55, c: col(sky, 5) }));
      let s = 7; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
      return { balls: OUTS.map(o => ({ x: o.p[0], y: o.p[1], z: o.p[2], r: 1.5, c: col(sky, 5) })), tiles, links: LK.map(q => ({ a: q.a, b: q.b, bow: q.bow, w: q.w, seed: rnd(), gap: 7 })), rings: [['a1', 19.4, 1], ['p1', 14.2, 2], ['a2', 17.6, 3], ['p2', 12, 4], ['out', 10.4, 5]].map(([L, r, c]) => ({ x: X[L], r, c: col(sky, c) })) };
    }

    /* ---------- the network and what it computes ---------- */
    let T = null, F = null, x = null, y = null, dx = 0, dy = 0, sum12 = null, mx = {}, dense = null, cmp = null;
    const fresh = () => { T = C.trainer({ seed: 1 }); cmp = null; }, trained = () => T.step > 0;
    const val = {}, big = a => { let m = 1e-9; for (const v of a) { const q = Math.abs(v); if (q > m) m = q; } return m; };
    function compute() {
      x = dx || dy ? C.shift(ctx.x, dx, dy) : ctx.x; y = ctx.y; F = C.forward(T.N, x); const N = T.N;
      ['a1', 'p1', 'a2', 'p2'].forEach(L => { mx[L] = big(F[L]); }); mx.w1 = big(N.w1); val.px = x; ['a1', 'p1', 'a2', 'p2'].forEach(L => { val[L] = F[L].map(v => Math.pow(v / mx[L], 0.8)); });
      sum12 = new Float64Array(C2 * C1);   // what map m sends to map q in total, over all places
      for (let q = 0; q < C2; q++) for (let m = 0; m < C1; m++) { let s = 0; for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) for (let u = -1; u < 2; u++) for (let v = -1; v < 2; v++) if (r + u >= 0 && r + u < 4 && c + v >= 0 && c + v < 4) s += N.w2[(q * C1 + m) * 9 + (u + 1) * 3 + v + 1] * F.p1[(m * 4 + r + u) * 4 + c + v]; sum12[q * C1 + m] = s; }
      links(); paintPic();
    }
    function denseNow() { if (!trained()) return null; if (!dense) dense = ctx.trainedNet(); return A.forward(dense.N, x); }

    /* ---------- the run ---------- */
    let phase = DONE, pos = 0, k = 0, q2 = 0, play = false, clock = 0, sel = null, follow = false, train = null, where = 'home', hold = 0, dirty = true, on = false, grab = null, busy = false;
    const winAt = [0, 0], lit = new Float32Array(TILES), flash = new Float32Array(TILES), val2 = new Float32Array(TILES), dim = new Float32Array(TILES).fill(1), hov = new Float32Array(TILES);
    const rowcol = () => (phase === 0 ? [pos >> 3, pos & 7] : [pos >> 2, pos & 3]);
    // has the run reached this tile yet?
    const seen = t => { if (t.L === 'px' || t.L === 'fil') return true; const p = { a1: 0, p1: 1, a2: 2, p2: 3 }[t.L]; return phase > p || (phase === p && t.row * SIZE[t.L][1] + t.col <= pos); };
    function setPhase(p) { phase = p; pos = 0; if (p === 2) { q2 = 0; for (let q = 1; q < C2; q++) if (mapSum(q) > mapSum(q2)) q2 = q; } if (p === DONE) { play = false; hold = 0; if (follow) view('home'); say(); } else if (follow) view(p === 0 ? 'front' : p < 3 ? 'mid' : 'end'); winAt[0] = rowcol()[0]; winAt[1] = rowcol()[1]; dirty = true; if (p && p < DONE) say(); }
    const mapSum = q => { let s = 0; for (let i = 0; i < 16; i++) s += F.a2[q * 16 + i]; return s; };
    function tileOn() {   // the new tiles of this step light up
      const [r, c] = rowcol(), L = ['a1', 'p1', 'a2', 'p2'][phase]; if (!L) return; const [m] = SIZE[L]; for (let i = 0; i < m; i++) { const w = phase === 3 ? at(L, i, pos >> 1, pos & 1) : at(L, i, r, c); flash[w] = 1; }
      if (phase === 0) { const v = F.a1[(k * 8 + r) * 8 + c] / mx.a1; if (v > 0.12) ctx.snd.note(11 - r, 0.01 + 0.05 * v); } dirty = true;
    }
    function advance() { pos++; if (pos >= COUNT[phase]) setPhase(phase + 1); if (phase < DONE) tileOn(); calc(); }
    function slide(from) { if (train) return; sel = null; follow = !still; play = !still; clock = 0; setPhase(0); pos = from || 0; if (still) view('front'); tileOn(); calc(); say(); }
    function step(d) { play = false; sel = null; if (phase !== 0) { setPhase(0); pos = d > 0 ? 0 : 63; } else pos = (pos + d + 64) % 64; tileOn(); calc(); say(); ctx.save(); }
    const speed = () => (phase === 0 ? 3 + 11 * Math.min(1, pos / 14) : [0, 14, 4.5, 4, 0.7][phase]);

    /* ---------- the camera ---------- */
    const box = (L, R) => { const o = []; for (let i = 0; i < 8; i++) o.push([X[L], R * Math.sin(i * Math.PI / 4), R * Math.cos(i * Math.PI / 4)]); return o; };
    // a tablet held upright: the panels stand side by side at the top, so the scene gets the whole width below them
    const upright = () => wo.clientWidth > 760 && wo.clientHeight > wo.clientWidth && panel && panel.offsetHeight && !wo.classList.contains('noui');
    function area() { if (!upright()) return ctx.free('stage'); const H = wo.clientHeight, a = panel.offsetTop + panel.offsetHeight + 10, b = H - (ctx.capEl ? ctx.capEl.offsetHeight : 0) - 24; return { x: 0, y: 1 - (a + b) / H, fx: 0.97, fy: Math.max(0.2, (b - a) / H), asp: wo.clientWidth / H, own: true }; }
    const mid = [0, 0]; let mids = false;
    function shift() { const f = area(); if (!f.own) { mids = false; return null; } if (still || !mids) { mid[0] = f.x; mid[1] = f.y; mids = true; } else { mid[0] += (f.x - mid[0]) * 0.07; mid[1] += (f.y - mid[1]) * 0.07; } return { shift: [mid[0], mid[1]] }; }
    const tall = () => { const f = area(); return f.asp * f.fx < 0.72; };
    const rim = (L, m) => { const e = SIZE[L][1] - 0.2, a = -0.8; return [[a, a], [a, e], [e, a], [e, e]].map(([r, c]) => spot(L, m, r, c)); };   // the outer corners of a map, with some air
    const POSES = {
      home: () => { const n = tall(); return ctx.fit({ yaw: n ? 0.62 : 0.94, pit: n ? 0.26 : 0.17, fov: 42, t: [0, 0, 0] }, [...box('px', 12.5), ...box('a1', 22), ...box('a2', 19), ...box('out', 10.6).map(p => [p[0] + 5, p[1], p[2]])], area()); },
      front: () => ctx.fit({ yaw: tall() ? 0.72 : 0.98, pit: 0.12, fov: 44, t: [0, 0, 0] }, [...box('px', tall() ? 15.5 : 13), ...box('a1', 23)], area()),
      mid: () => ctx.fit({ yaw: tall() ? 0.72 : 0.98, pit: 0.12, fov: 46, t: [0, 0, 0] }, [...box('a1', 20), ...box('p1', 14), ...box('a2', 20)], area()),
      end: () => ctx.fit({ yaw: tall() ? 0.72 : 0.98, pit: 0.12, fov: 46, t: [0, 0, 0] }, [...box('a2', 16), ...box('p2', 12), ...box('out', 11).map(p => [p[0] + 6, p[1], p[2]])], area()),
      filter: () => { const P = [...rim('a1', k), ...rim('fil', k)]; const m = [0, 1, 2].map(i => (Math.min(...P.map(p => p[i])) + Math.max(...P.map(p => p[i]))) / 2); return ctx.fit({ yaw: 0.60, pit: 0.06, fov: 46, t: m }, P.map(p => [p[0], p[1] + (p[1] > m[1] ? 1.6 : -1.2), p[2]]), area()); },
      map: () => { const P = rim(sel.L, sel.k); return ctx.fit({ yaw: 0.45, pit: 0.05, fov: 46, t: P[0] }, [...P, ...P.map(p => [p[0] - 5, p[1] * 1.25, p[2] * 1.25])], area()); }
    };
    let steered = false, size = '';
    const room = () => { const q = area(); return [wo.clientWidth, wo.clientHeight, q.x.toFixed(2), q.fx.toFixed(2)].join(); };
    function view(w) { where = w; steered = false; size = room(); ctx.fly(POSES[w](), still ? 0.1 : w === 'home' ? 2.2 : 1.7); }

    /* ---------- what stands still: brightness of the lines ---------- */
    let LD = null;
    function links() {
      if (!F || !on || !E.links || E.links.length !== LK.length * 4) return; const D = E.links, m12 = big(sum12), N = T.N, sl = sel; let mo = 1e-9; for (let j = 0; j < 10; j++) for (let i = 0; i < C2 * 4; i++) mo = Math.max(mo, Math.abs(N.w3[j * C2 * 4 + i] * F.p2[i]));
      const fld = sl && sl.fld;
      LK.forEach((o, i) => {
        let w = 1, s = 0, v = 0;
        if (o.K === 'p' || o.K === 'q') { const one = o.K === 'p', n = one ? 4 : 2, P = one ? F.p1 : F.p2, at0 = one ? F.at1 : F.at2, j = (o.k * n + o.r) * n + o.c, me = at0[j] === (o.k * 2 * n + 2 * o.r + (o.q >> 1)) * 2 * n + 2 * o.c + (o.q & 1); s = P[j] / (one ? mx.p1 : mx.p2); v = me && s > 0.02 ? 1 : 0; const p = one ? 1 : 3; if (phase < p || (phase === p && o.r * n + o.c > pos)) v = 0;
          if (sl) { const Lb = one ? 'p1' : 'p2', hit = (sl.L === Lb && sl.k === o.k && sl.row === o.r && sl.col === o.c) || (one && fld && fld.p1 && inBox(fld.p1, o.r, o.c)); v = hit ? (me ? 1.4 : 0.35) : 0; if (hit) s = Math.max(s, 0.3); } }
        else if (o.K === 'm') { w = s = sum12[o.q * C1 + o.m] / m12; v = Math.abs(s) > 0.12 && phase > 1 ? (phase === 2 && o.q !== q2 ? 0.25 : 1) : 0; if (sl) v = sl.L === 'a2' && sl.k === o.q ? 1 : 0; }
        else { w = N.w3[o.j * C2 * 4 + o.i] * F.p2[o.i] / mo; s = w; v = phase > 3 && Math.abs(w) > 0.06 ? 1 : 0; if (sl) v = sl.L === 'out' ? (sl.k === o.j ? 1.3 : 0) : sl.L === 'p2' ? ((sl.k * 2 + sl.row) * 2 + sl.col === o.i ? 1.3 : 0) : 0; }
        D[i * 4] = w || 1e-6; D[i * 4 + 1] = Math.sign(s) * Math.pow(Math.abs(s), 0.8); D[i * 4 + 2] = v; D[i * 4 + 3] = 0;
      });
      LD = D; E.push();
    }
    const inBox = (b, r, c) => r >= b.r0 && r <= b.r1 && c >= b.c0 && c <= b.c1;

    /* ---------- what moves: the window, its frame and the lines through the filter ---------- */
    const FAR = [0, -4000, 0], NS = 150, NW = 36, HID = { a: FAR, b: FAR, bow: 0, w: 0.01, seed: 0, gap: 0 };
    function setInner() {
      E.inner({ c: FAR, r: 6, col: S3.SKY[st.sky].tint[1], ports: [{ p: FAR, r: 0.001 }], streams: Array.from({ length: NS }, () => HID), wires: Array.from({ length: NW }, () => HID), beads: 1, val: 0, off: 0, to: [0, 0, 0] });
      E.inP.fill(0); E.inB.set([...FAR, 0.001, 1, 1, 1]); E.inBv.fill(0);
    }
    function moving(t) {
      const S = [], SV = [], W = [], WV = [], N = T.N, pulse = still ? 1 : 1 + 0.25 * Math.sin(t * 6);
      const st1 = (a, b, bow, w, w0, s, v) => { if (S.length < NS && v > 0) { S.push({ a, b, bow, w, seed: (S.length * 0.618) % 1, gap: 0 }); SV.push(w0 || 1e-6, clamp(s, -1, 1), v, 0); } };
      const frame = (L, m, r, c, h, w, gap, dx0) => { const q = PIT[L], [px, py, pz] = spot(L, m, r, c), a = h * q, e = px + (dx0 == null ? -0.6 : dx0), P = [[e, py + a, pz - a], [e, py + a, pz + a], [e, py - a, pz + a], [e, py - a, pz - a]]; for (let i = 0; i < 4; i++) if (W.length < NW) { W.push({ a: P[i], b: P[(i + 1) % 4], bow: 0, w, seed: 0, gap }); WV.push(0.95, 0, pulse, 0); } };
      const rc = rowcol(), [r, c] = [winAt[0], winAt[1]];
      if (sel && sel.L !== 'out' && sel.L !== 'px' && sel.L !== 'fil') {
        const s = sel, me = spot(s.L, s.k, s.row, s.col), f = s.fld; frame(s.L, s.k, s.row, s.col, 0.62, 0.07, 11);
        const reg = (L, m, b) => { const q = PIT[L], a = spot(L, m, b.r0, b.c0), z = spot(L, m, b.r1, b.c1), P = [[a[0] - 0.6, a[1] + q / 2, a[2] - q / 2], [a[0] - 0.6, a[1] + q / 2, z[2] + q / 2], [a[0] - 0.6, z[1] - q / 2, z[2] + q / 2], [a[0] - 0.6, z[1] - q / 2, a[2] - q / 2]]; for (let i = 0; i < 4; i++) if (W.length < NW) { W.push({ a: P[i], b: P[(i + 1) % 4], bow: 0, w: L === 'px' ? 0.11 : 0.06, seed: 0, gap: 11 }); WV.push(0.95, 0, pulse, 0); } };
        reg('px', 0, f.x); if (f.p1) for (let m = 0; m < C1; m++) reg('p1', m, f.p1); else if (f.a1) reg('a1', s.k, f.a1);
        if (s.L === 'p1') { const b = f.a1; for (let R = f.x.r0; R <= f.x.r1; R++) for (let Q = f.x.c0; Q <= f.x.c1; Q++) st1(spot('px', 0, R, Q), spot('a1', s.k, clamp(R, b.r0, b.r1), clamp(Q, b.c0, b.c1)), 9, 0.05, 1, 0.25 + 0.75 * x[R * 8 + Q], 0.9); }
        else if (s.L === 'a2' || s.L === 'p2') {
          const q = s.L === 'a2' ? null : F.at2[(s.k * 2 + s.row) * 2 + s.col], R0 = s.L === 'a2' ? s.row : (q >> 2) & 3, C0 = s.L === 'a2' ? s.col : q & 3, to = spot('a2', s.k, R0, C0); let cm = 1e-9; const L = [];
          for (let m = 0; m < C1; m++) for (let u = -1; u < 2; u++) for (let v = -1; v < 2; v++) { const R = R0 + u, Q = C0 + v; if (R < 0 || Q < 0 || R > 3 || Q > 3) continue; const w = N.w2[(s.k * C1 + m) * 9 + (u + 1) * 3 + v + 1], g = w * F.p1[(m * 4 + R) * 4 + Q]; cm = Math.max(cm, Math.abs(g)); L.push([spot('p1', m, R, Q), w, g]); }
          L.forEach(([p, w, g]) => st1(p, to, 5, 0.06, w, g / cm, Math.abs(g) / cm > 0.04 ? 1.1 : 0.2));
          let bm = 0, bv = -1; for (let m = 0; m < C1; m++) { let v = 0; L.forEach(([p, , g], i) => { if (p[1] && Math.floor(i / (L.length / C1)) === m) v += Math.abs(g); }); if (v > bv) { bv = v; bm = m; } }
          for (let i = 0; i < 64; i++) if (inBox(f.x, i >> 3, i & 7) && x[i] > 0.15) st1(spot('px', 0, i >> 3, i & 7), spot('a1', bm, i >> 3, i & 7), 9, 0.05, 1, x[i], 0.7);
        }
      } else if (phase === 0) {
        frame('px', 0, r, c, 1.5, 0.13, 11, -0.9); frame('a1', k, r, c, 0.6, 0.08, 11);
        const cy = clamp(r, -1, 8), cz = clamp(c, -1, 8);
        for (let m = 0; m < C1; m++) { const me = m === k, to = spot('a1', m, cy, cz), P = C.nine(N, x, m, rc[0], rc[1]); let i = 0, cm = 1e-9; P.P.forEach(p => { cm = Math.max(cm, Math.abs(p.c)); });
          for (let u = -1; u < 2; u++) for (let v = -1; v < 2; v++, i++) { const p = P.P[i]; if (p.out) continue; const f = spot('fil', m, u + 1, v + 1); st1(spot('px', 0, cy + u, cz + v), [f[0] - 0.3, f[1], f[2]], 4.5, me ? 0.07 : 0.035, 1, p.x, me ? 0.45 + p.x : 0.16 * p.x); st1([f[0] + 0.3, f[1], f[2]], [to[0] - 0.3, to[1], to[2]], 4.5, me ? 0.08 : 0.035, p.w, p.c / cm, me ? 0.3 + Math.abs(p.c) / cm : 0.16 * p.x); } }
      } else if (phase === 2) {
        const to = spot('a2', q2, r, c), L = []; let cm = 1e-9; for (let m = 0; m < C1; m++) { frame('p1', m, r, c, 1.5, 0.05, 11); for (let u = -1; u < 2; u++) for (let v = -1; v < 2; v++) { const R = rc[0] + u, Q = rc[1] + v; if (R < 0 || Q < 0 || R > 3 || Q > 3) continue; const w = N.w2[(q2 * C1 + m) * 9 + (u + 1) * 3 + v + 1], g = w * F.p1[(m * 4 + R) * 4 + Q]; cm = Math.max(cm, Math.abs(g)); L.push([spot('p1', m, r + u, c + v), w, g]); } } frame('a2', q2, r, c, 0.62, 0.08, 11);
        L.forEach(([p, w, g]) => st1(p, to, 5, 0.06, w, g / cm, 0.2 + Math.abs(g) / cm));
      }
      while (S.length < NS) { S.push(HID); SV.push(1e-6, 0, 0, 0); } while (W.length < NW) { W.push(HID); WV.push(1e-6, 0, 0, 0); }
      E.innerPlace('S', S); E.innerPlace('W', W); E.inS.set(SV); E.inW.set(WV); E.innerPush();
    }

    /* ---------- every picture ---------- */
    function frame(dt, now) {
      if (!on || !F) return;
      if (!steered && !grab && size) { const q = room(); if (q !== size) view(where); }
      if (train) {   // the network learns: a few steps for every picture on the screen
        const t0 = performance.now(), n = train === 'fast' ? 12 : 2; for (let i = 0; i < n && T.step < C.STEPS && performance.now() - t0 < 24; i++) T.next(); compute(); meters();
        if (T.step >= C.STEPS) { train = null; acc = C.evaluate(T.N); compute(); meters(); filters(); ctx.snd.chord([0, 2, 4, 7, 9]); ctx.save(); slide(); }
        else if (T.step % 24 < n) { filters(); say(); }
      } else if (play && phase < DONE && !ctx.flight) { clock += dt * speed(); let g = 0; while (clock >= 1 && phase < DONE && g++ < 4) { clock -= 1; advance(); } } else if (play && phase < DONE && where !== 'home') clock = 0;
      const [r, c] = rowcol(), e = still || grab ? 1 : 1 - Math.exp(-dt * 16); winAt[0] = mix(winAt[0], r, e); winAt[1] = c < winAt[1] - 3 ? c : mix(winAt[1], c, e);
      if (dirty) { paint(); links(); dirty = false; }
      const u = still ? 1 : 1 - Math.exp(-dt * 11), D = E.tiles, h = ctx.hov; if (!D || D.length !== TILES * 4) return;
      for (let i = 0; i < TILES; i++) { lit[i] += (val2[i] - lit[i]) * u; flash[i] *= Math.exp(-dt * 4.5); const q = i * 4; D[q] = Math.min(1.25, lit[i] * (1 + 0.8 * flash[i])); D[q + 1] = hov[i] + 0.9 * flash[i]; D[q + 2] = dim[i]; D[q + 3] = 0; }
      if (h && h.L && h.L !== 'out') D[h.j * 4 + 1] += 0.9;
      for (let i = 0; i < 10; i++) { const p = phase > 3 ? F.p[i] : 0, b = BAR + i; lit[b] += (p - lit[b]) * u * 0.5; const len = 0.02 + 5.5 * lit[b]; D[b * 4] = 0.25 + 0.75 * lit[b]; D[b * 4 + 1] = 0; D[b * 4 + 2] = lit[b] > 0.004 ? 1 : 0; E.bar(b, OUTS[i].p[0] + 1.7 + len, len); const q = i * 4; E.balls[q] = 0.05 + lit[b]; E.balls[q + 1] = (h && h.L === 'out' && h.k === i ? 1.2 : 0) + (sel && sel.L === 'out' && sel.k === i ? 0.8 : 0); E.balls[q + 2] = 1; E.balls[q + 3] = 0; }
      const R = E.rings; ['a1', 'p1', 'a2', 'p2', 'out'].forEach((L, i) => { R[i * 4 + 3] = (sel ? 0.2 : 0.45) + (phase === i ? 0.4 : 0); }); moving(now);
    }
    // the values the tiles go to, and which of them step back
    function paint() {
      const run = phase < DONE && !sel, [wr, wc] = rowcol(), N = T.N;
      for (let i = 0; i < NT; i++) {
        const t = T0[i]; let v = 0, d = 1, h = 0;
        if (t.L === 'fil') { const w = N.w1[t.k * 9 + t.row * 3 + t.col], a = 0.12 + 0.88 * Math.abs(w) / mx.w1, me = t.k === k; d = sel ? (sel.L === 'a1' || sel.L === 'p1' ? (sel.k === t.k ? 1 : 0.2) : sel.L === 'px' || sel.L === 'out' ? 0.6 : 0.5) : run && phase === 0 && !me ? 0.45 : run && phase > 0 ? 0.6 : 1; const pos0 = w >= 0; val2[i] = a; dim[i] = pos0 ? d : 0; hov[i] = me && !sel ? 0.5 : 0; const n = NEG + i - off.fil, m = MIN + i - off.fil; val2[n] = a; dim[n] = pos0 ? 0 : d; hov[n] = hov[i]; val2[m] = 1; dim[m] = pos0 ? 0 : d; continue; }
        v = seen(t) ? val[t.L][t.i] : 0;
        if (run) {
          if (t.L === 'px') { d = 1; if (phase === 0 && Math.abs(t.row - wr) < 2 && Math.abs(t.col - wc) < 2) h = 1; else if (phase > 0) d = 0.75; }
          else if (t.L === 'a1') { d = phase === 0 && t.k !== k ? 0.62 : 1; if (phase === 0 && t.k === k && t.row === wr && t.col === wc) h = 1.2; if (phase === 0 && !seen(t)) d *= 0.75; }
          else if (t.L === 'p1') { if (phase === 2 && Math.abs(t.row - wr) < 2 && Math.abs(t.col - wc) < 2) h = 0.9; } else if (t.L === 'a2') { if (phase === 2) { d = t.k === q2 ? 1 : 0.6; if (t.k === q2 && t.row === wr && t.col === wc) h = 1.2; } }
        } else if (sel) {
          const f = sel.fld, same = t.L === sel.L && t.k === sel.k && t.row === sel.row && t.col === sel.col; d = 0.16;
          if (same) { d = 1; h = 1.2; } else if (f) { if (t.L === 'px') d = inBox(f.x, t.row, t.col) ? 1 : 0.22; else if (f[t.L] && inBox(f[t.L], t.row, t.col) && (t.L === 'p1' || t.L === 'a1' ? sel.L === 'a2' || sel.L === 'p2' || t.k === sel.k : t.k === sel.k)) { d = 1; h = 0.25; } else if (t.L === sel.L && t.k === sel.k) d = 0.7; }
          else if (sel.L === 'out') d = t.L === 'p2' ? 1 : 0.35;
        }
        val2[i] = v; dim[i] = d; hov[i] = h;
      }
    }

    /* ---------- choosing ---------- */
    function pickMap(t, stay) {   // a tile of a first map: the window goes there
      k = t.k; sel = null; play = false; if (phase !== 0) { phase = 0; } pos = t.row * 8 + t.col; follow = false; if (!stay) { winAt[0] = t.row; winAt[1] = t.col; } tileOn(); filters(); calc(); dirty = true; say(); ctx.save();
    }
    function choose(t) {
      if (t.L === 'fil') { if (t.k === k && where !== 'filter') { view('filter'); follow = false; } setFilter(t.k); return; }
      if (t.L === 'a1') { if (phase === 0 && t.k === k && t.row * 8 + t.col === pos) { follow = false; view('filter'); } pickMap(t); return; }
      if (t.L === 'px') { pickMap({ k, row: t.row, col: t.col }); return; }
      const again = sel && sel.j === t.j && sel.L === t.L; phase = DONE; play = false; follow = false; sel = Object.assign({}, t, { fld: t.L === 'out' ? null : C.field(t.L, t.row, t.col) }); if (again && t.L !== 'out') view('map'); else if (where !== 'home') view('home');
      ctx.snd.note(t.j, 0.06); dirty = true; calc(); say();
    }
    function setFilter(n) { k = (n + C1) % C1; sel = null; filters(); dirty = true; if (where === 'filter') view('filter'); calc(); say(); ctx.save(); }

    /* ---------- the words and the numbers ---------- */
    const N9 = () => { const [r, c] = rowcol(); return C.nine(T.N, x, k, r, c); };
    let acc = null, panel = null, calcEl = null;
    const B = { again: () => ({ t: '▶&#xFE0E; Slide the filters', on: true, f: () => slide() }), move: { t: 'Move the digit →', f: () => move(1, 0) }, two: { t: 'Compare two networks', f: () => compare() } };
    function say() { if (on) { ctx.say(); live(); } }
    function words() {
      const n = C.nParams(T.N).toLocaleString('en-US'), kk = 'Convolutional network';
      if (train) return { k: kk, t: `Learning: ${T.step} of ${C.STEPS} steps`, p: 'Watch the filters. They begin as random numbers and turn into small patterns: edges, corners, strokes.', b: [] };
      if (cmp === 'wait') return { k: kk, t: 'Two networks read 1,000 pictures', p: 'The 200 test digits, and every one of them moved by one pixel in four directions.', b: [] };
      if (!trained() && phase === DONE && !sel) return { k: kk, t: 'Six small filters instead of thousands of weights', p: `Each filter is a window of 3 × 3 weights that slides over the whole picture. This network has ${n} numbers to learn, and they are still random.`, b: [{ t: '▶&#xFE0E; Train it', on: true, f: () => learn('slow') }, { t: 'Use a trained one', f: () => learn('fast') }, { t: 'Slide the filters', f: () => slide() }] };
      if (sel && sel.L === 'out') { const j = sel.k; return { k: kk, t: `The answer ${j}: ${ctx.pct(F.p[j])}`, p: `It adds up all ${C2 * 4} numbers of the last maps, each with a weight of its own. Blue lines vote for ${j}, broken orange lines against it.`, b: [{ t: 'See everything', on: true, f: clear }, B.again()].map((b, i) => (i ? Object.assign(b, { on: false }) : b)) }; }
      if (sel) {
        const f = sel.fld.x, h = f.r1 - f.r0 + 1, w = f.c1 - f.c0 + 1, v = F[sel.L][sel.i], what = { p1: 'keeps the largest of the four tiles before it', a2: `looks at 3 × 3 tiles in all ${C1} maps before it`, p2: 'keeps the largest of the four tiles before it' }[sel.L];
        return { k: kk, t: `This tile sees ${h === 8 && w === 8 ? 'the whole picture' : `${h} × ${w} pixels of the picture`}`, p: `It ${what}, and those looked at tiles before them. The frame on the picture is all it can see. Deeper tiles see more. Its value now: <b>${f2(v)}</b>.`, b: [{ t: 'See everything', on: true, f: clear }, { t: 'Fly to this map', f: () => view('map') }] };
      }
      if (phase < DONE && play) return { k: kk, t: ['The same nine weights visit every place', 'Pooling: the largest of four stays', `Second filters look at all ${C1} maps at once`, 'Pooling once more', 'The last numbers vote for a digit'][phase], p: ['At each stop: nine products, one sum, one tile of the map. All six filters do this side by side.<span class="cv-live"></span>', 'Four tiles become one. The map gets smaller, and a small move of the digit changes less.', 'They combine simple patterns into larger ones: an edge here and a corner there.', 'What is left: is the pattern somewhere in this quarter of the picture?', `Only here every number has a weight of its own: ${T.N.w3.length} of them.`][phase], b: [{ t: 'Pause', on: true, f: () => { play = false; if (phase) setPhase(0); follow = false; calc(); say(); } }, { t: 'Next filter', f: () => setFilter(k + 1), no: phase > 0 }, { t: 'Skip to the answer', f: () => { follow = false; setPhase(DONE); view('home'); calc(); say(); } }] };
      if (phase === 0) { const q = N9(), [r, c] = rowcol(); return { k: `Filter ${k + 1} of ${C1} · row ${r + 1}, column ${c + 1}`, t: `Nine products and the bias: ${f2(q.z)}`, p: `${q.P.map((p, i) => (i ? (p.c < -0.005 ? ' − ' : ' + ') + f2(Math.abs(p.c)) : f2(p.c))).join('')} ${q.b < 0 ? '−' : '+'} ${f2(Math.abs(q.b))} (bias). ${q.z > 0.005 ? 'Above zero, so the tile lights up.' : 'Not above zero, so the tile stays dark (ReLU).'}`, b: [{ t: '▶&#xFE0E; Go on', on: true, no: still, f: () => { play = true; follow = !still; view('front'); say(); } }, { t: '← Step', f: () => step(-1) }, { t: 'Step →', f: () => step(1) }, { t: 'Next filter', f: () => setFilter(k + 1) }, { t: 'Answer', f: () => { setPhase(DONE); view('home'); calc(); say(); } }] }; }
      if (cmp && cmp.show) { const c = cmp.conv, d = cmp.dense; return { k: 'Moved by one pixel', t: `${ctx.pct(c.moved)} right against ${ctx.pct(d.moved)}`, p: `Both read the digits well where they are: ${ctx.pct(c.still)} and ${ctx.pct(d.still)}. ${c.moved > d.moved ? 'After a move the convolutional network keeps more, because its maps move along.' : 'This time the filters did not help.'} It is not safe either: its last layer has a weight for every place. Training with moved pictures helps both.`, b: [Object.assign(B.again(), { t: 'Slide the filters' }), B.move, { t: 'Close', f: () => { cmp.show = false; calc(); say(); } }] }; }
      const D = dx || dy ? denseNow() : null, right = y == null ? '' : F.guess === y ? 'That is right. ' : `It is really a <b>${y}</b>. `;
      if (D) return { k: 'The digit has moved', t: `Every map moved along. It reads ${F.guess}, ${ctx.pct(F.p[F.guess])} sure`, p: `${right}The same filter found the same pattern one step further, with no new weight. The dense network of the main world meets other weights there and reads <b>${D.guess}</b>, ${ctx.pct(D.p[D.guess])} sure.`, b: [Object.assign(B.two, { on: true }), Object.assign({}, B.move, { t: 'Move on →' }), { t: 'Back in place', f: () => move(0, 0, true) }, Object.assign(B.again(), { on: false })] };
      return { k: kk, t: `It reads: ${F.guess}, ${ctx.pct(F.p[F.guess])} sure`, p: `${right}${trained() ? `${n} numbers learned this, against ${A.nParams(ctx.N).toLocaleString('en-US')} in the dense network. ` : ''}${ctx.TOUCH ? 'Tap' : 'Click'} any tile to see what it looks at.`, b: [B.again(), trained() ? B.move : { t: 'Train it', f: () => learn('slow') }, { t: 'Next picture', f: () => ctx.nextPic(1) }, ...(trained() ? [Object.assign({}, B.two, { on: false })] : [])] };
    }
    function clear() { sel = null; dirty = true; if (where !== 'home') view('home'); calc(); say(); }
    function move(a, b, home) {
      if (home) dx = dy = 0; else { dx = clamp(dx + a, -2, 2); dy = clamp(dy + b, -2, 2); } if (cmp) cmp.show = false; sel = null; play = false; compute(); setPhase(DONE); if (where !== 'home' && where !== 'front') view('home'); T0.forEach((t, i) => { if ((t.L === 'px' || t.L === 'a1') && val[t.L][t.i] > 0.2) flash[i] = 0.8; }); dirty = true; ctx.snd.note(4 + dx, 0.05); if (trained() && !dense) setTimeout(() => { if (on) { denseNow(); paintPic(); say(); } }, 30); calc(); say(); ctx.save();
    }
    function compare() {
      if (busy || !trained()) return; busy = true; sel = null; play = false; setPhase(DONE); cmp = 'wait'; say();
      setTimeout(() => { busy = false; if (!on) { cmp = null; return; } denseNow(); const N = T.N, M = dense.N; cmp = { show: true, conv: C.moved(q => C.forward(N, q).guess), dense: C.moved(q => A.forward(M, q).guess), sizes: M.sizes }; calc(); say(); }, 60);
    }
    function learn(how) { if (train) return; if (trained()) { fresh(); acc = null; } cmp = null; sel = null; play = false; setPhase(DONE); train = how; if (where !== 'home') view('home'); compute(); calc(); say(); }
    /* the numbers on the right */
    const mixc = (v, m, c) => `background:color-mix(in srgb,var(${v >= 0 ? '--p-blue' : '--p-orange'}) ${Math.round(75 * Math.min(1, Math.abs(v) / m))}%,transparent)${v < -0.005 ? ';border-color:var(--p-orange);border-style:dashed' : ''}`;
    let calcKey = '';
    function live() { const e = phase === 0 && play && wo.querySelector('.cv-live'); if (e) { const q = N9(); e.textContent = `${f2(q.sum)} ${q.b < 0 ? '−' : '+'} ${f2(Math.abs(q.b))} = ${f2(q.z)} → tile ${f2(q.a)}`; } }
    function calc() {
      if (!calcEl) return; live();
      if (cmp && cmp.show && phase === DONE && !sel) { const bar = (n, v, c) => `<div class="cv-bar"><span>${n}</span><u><i style="width:${100 * v}%;--c:var(${c})"></i></u><b>${ctx.pct(v)}</b></div>`; calcKey = 'cmp'; calcEl.innerHTML = `<h3>200 test digits</h3><h2>Right answers</h2>${bar('Convolutional', cmp.conv.still, '--p-teal')}${bar('Dense', cmp.dense.still, '--p-slate')}<h2 style="margin-top:.9em">After a move by one pixel</h2>${bar('Convolutional', cmp.conv.moved, '--p-teal')}${bar('Dense', cmp.dense.moved, '--p-slate')}<p>Mean of the four directions. Ink that leaves the frame is lost, so a few digits are harder for both.</p><p>Both learned from the same 1,000 pictures, and none of those was moved. Dense: ${cmp.dense.n && cmp.sizes.join(' → ')}.</p>`; return; }
      if (sel && sel.L !== 'out') {
        calcKey = 'see'; const row = (L, t, n) => `<div class="cv-row"${L === sel.L ? ' style="color:var(--p-gold)"' : ''}><span>${t}</span><b>${n} × ${n}</b></div>`;
        calcEl.innerHTML = `<h3>What a tile can see</h3><h2>Deeper tiles see more</h2>${row('a1', 'First maps', 3)}${row('p1', 'After pooling', 4)}${row('a2', 'Second maps', 8)}${row('p2', 'After pooling again', 10)}<p>In pixels of the picture. This is called the receptive field. At the rim a part of it hangs over the edge, so the frame can be smaller.</p><p>Every filter is only 3 × 3. Stacking them, with pooling between, is what makes the view grow.</p>`; return;
      }
      if (sel || phase !== 0) {
        calcKey = 'txt'; const N = T.N, d1 = 64 * ctx.N.sizes[1] + ctx.N.sizes[1]; calcEl.innerHTML = `<h3>Shared weights</h3><h2>One filter, 64 places</h2><p style="margin-top:0">A dense neuron needs a weight for every pixel. A filter uses the same nine everywhere.</p><div class="cv-row" style="margin-top:.7em"><span>First layer here: 6 × (9 + 1)</span><b>${N.w1.length + N.b1.length}</b></div><div class="cv-row"><span>First dense layer: ${ctx.N.sizes[1]} × (64 + 1)</span><b>${d1.toLocaleString('en-US')}</b></div><div class="cv-row"><span>All of this network</span><b>${C.nParams(N).toLocaleString('en-US')}</b></div><div class="cv-row"><span>All of the dense one</span><b>${A.nParams(ctx.N).toLocaleString('en-US')}</b></div><p>It uses them again and again: the first layer still takes ${(64 * 9 * C1).toLocaleString('en-US')} products${64 * 9 * C1 < 64 * ctx.N.sizes[1] ? `, against ${(64 * ctx.N.sizes[1]).toLocaleString('en-US')} in the dense one` : ''}.</p>`; return;
      }
      const q = N9(), [r, c] = rowcol(); if (calcKey !== 'g') { const g = n => `<div data-g="${n}">${'<span></span>'.repeat(9)}</div>`; calcEl.innerHTML = `<h3></h3><h2></h2><div class="cv-g">${g('x')}<i>×</i>${g('w')}<i>=</i>${g('c')}<small>pixels</small><span></span><small>filter</small><span></span><small>products</small></div><div class="cv-sum"></div><p></p>`; calcKey = 'g'; }
      calcEl.querySelector('h3').textContent = `Filter ${k + 1} of ${C1}`; calcEl.querySelector('h2').textContent = `Row ${r + 1}, column ${c + 1}`; const cm = Math.max(0.3, ...q.P.map(p => Math.abs(p.c)));
      const put = (n, f) => calcEl.querySelectorAll(`[data-g="${n}"] span`).forEach((s, i) => { const [t, y0] = f(q.P[i]); s.textContent = t; s.style.cssText = y0; });
      put('x', p => (p.out ? ['–', 'opacity:.45'] : [f2(p.x), `background:color-mix(in srgb,var(--ink) ${Math.round(62 * p.x)}%,transparent);color:${p.x > 0.5 ? 'var(--bg)' : 'var(--ink)'}`])); put('w', p => [f2(p.w), mixc(p.w, mx.w1)]); put('c', p => [f2(p.c), mixc(p.c, cm)]);
      calcEl.querySelector('.cv-sum').innerHTML = `sum ${f2(q.sum)} ${q.b < 0 ? '−' : '+'} ${f2(Math.abs(q.b))} = ${f2(q.z)}<br>max(0, ${f2(q.z)}) = <b>${f2(q.a)}</b>`;
      calcEl.querySelector('p').textContent = q.P.some(p => p.out) ? 'The window hangs over the rim. Outside the picture there is nothing: these places count as zero.' : 'The number in the last line is the brightness of the tile in the map.';
    }
    /* the controls on the left */
    function filters() { if (!panel) return; const N = T.N, m = big(N.w1); panel.querySelector('.cv-fil').innerHTML = Array.from({ length: C1 }, (_, i) => `<button type="button" data-f="${i}" aria-pressed="${i === k}" aria-label="Filter ${i + 1}"><svg viewBox="0 0 30 30" aria-hidden="true">${Array.from(N.w1.slice(i * 9, i * 9 + 9), (w, q) => `<rect x="${(q % 3) * 10 + 0.5}" y="${Math.floor(q / 3) * 10 + 0.5}" width="9" height="9" rx="1.5" fill="var(${w >= 0 ? '--p-blue' : '--p-orange'})" fill-opacity="${(0.08 + 0.92 * Math.abs(w) / m).toFixed(2)}"/>${w < 0 ? `<path d="M${(q % 3) * 10 + 2.6} ${Math.floor(q / 3) * 10 + 5}h4.800" stroke="var(--ink)" stroke-width="1.3"/>` : ''}`).join('')}</svg></button>`).join(''); }
    let met = null;
    function meters() { if (met) met.set(acc == null ? '–' : ctx.pct(acc), T.last ? f2(T.last.loss) : '–'); }
    function paintPic() {
      if (!panel) return; const c = panel.querySelector('canvas').getContext('2d'); for (let i = 0; i < 64; i++) { const v = x[i]; c.fillStyle = `rgb(${Math.round(10 + 190 * v)},${Math.round(14 + 215 * v)},${Math.round(26 + 229 * v)})`; c.fillRect((i & 7) * 20, (i >> 3) * 20, 19, 19); }
      const D = dense ? denseNow() : null; panel.querySelector('.say').innerHTML = `Reads <b>${F.guess}</b> ${ctx.pct(F.p[F.guess])}<br>${y == null ? 'your drawing' : F.guess === y ? 'and it is right' : `but it is a ${y}`}${D ? `<br>Dense: <strong>${D.guess}</strong>, ${ctx.pct(D.p[D.guess])}` : ''}`; panel.querySelector('[data-mv]').textContent = dx || dy ? `Moved: ${dx ? `${Math.abs(dx)} ${dx > 0 ? 'right' : 'left'}` : ''}${dx && dy ? ', ' : ''}${dy ? `${Math.abs(dy)} ${dy > 0 ? 'down' : 'up'}` : ''}` : 'Move it by one pixel';
    }
    function makePanel() {
      panel = ctx.panel('Train the network'); const row = el(panel, 'div', 'wo-row', '<button type="button" class="btn primary" data-a="train">▶&#xFE0E; Train</button><button type="button" class="btn" data-a="fast" title="Train at full speed">Trained</button><button type="button" class="btn" data-a="new">Reset</button>'); row.style.marginTop = '0'; met = ctx.PG.ui.metrics(panel, ['Right on new digits', 'Loss now']);
      el(panel, 'div', 'cv-sec', `<div class="cv-pic"><canvas width="160" height="160" role="img" aria-label="The picture the network reads"></canvas><div class="say"></div></div><div class="wo-row"><button type="button" class="btn" data-a="prev" aria-label="Previous picture">◀&#xFE0E;</button><button type="button" class="btn" data-a="next" aria-label="Next picture">▶&#xFE0E;</button><button type="button" class="btn" data-a="two">Compare two networks</button></div><p data-mv style="margin-top:9px"></p><div class="cv-dir"><button type="button" class="btn" data-mvx="-1,0" aria-label="Left">←&#xFE0E;</button><button type="button" class="btn" data-mvx="1,0" aria-label="Right">→&#xFE0E;</button><button type="button" class="btn" data-mvx="0,-1" aria-label="Up">↑&#xFE0E;</button><button type="button" class="btn" data-mvx="0,1" aria-label="Down">↓&#xFE0E;</button><button type="button" class="btn" data-mvx="home" aria-label="Back in place">0</button></div>`);
      el(panel, 'div', 'cv-sec', '<h3>The six filters</h3><div class="cv-fil"></div><p style="margin-top:7px"><span style="color:var(--p-blue)">Blue</span> wants ink there. <span style="color:var(--p-orange)">Orange with a minus</span> wants none.</p>');
      panel.addEventListener('click', e => { const a = e.target.closest('[data-a]'), m = e.target.closest('[data-mvx]'), f = e.target.closest('[data-f]'); if (f) { setFilter(+f.dataset.f); return; } if (train) { if (a && a.dataset.a === 'new') { train = null; reset(); } return; }
        if (m) { if (m.dataset.mvx === 'home') move(0, 0, true); else move(...m.dataset.mvx.split(',').map(Number)); } if (!a) return; const q = a.dataset.a; if (q === 'train') learn('slow'); else if (q === 'fast') learn('fast'); else if (q === 'new') reset(); else if (q === 'two') { if (trained()) compare(); else learn('fast'); } else ctx.nextPic(q === 'next' ? 1 : -1); });
    }
    function reset() { fresh(); acc = null; cmp = null; train = null; sel = null; play = false; setPhase(DONE); compute(); filters(); meters(); calc(); say(); ctx.save(); }

    /* ---------- the window can be dragged over the picture ---------- */
    // the core finds the map; seen from the side its tiles overlap, so the tile is the one whose middle is nearest on the screen
    function pick(a, b) { const h = ctx.pickFrom(SPOTS, a, b); if (!h || h.L === 'out') return h; const n = SIZE[h.L][1], s = off[h.L] + h.k * n * n; let best = h, d = Infinity; for (let i = s; i < s + n * n; i++) { const q = ctx.proj(T0[i].p), e = Math.hypot(q[0] - a, q[1] - b); if (e < d) { d = e; best = T0[i]; } } return best; }
    const pixelAt = e => { const r = ctx.cv.getBoundingClientRect(), h = pick(e.clientX - r.left, e.clientY - r.top); return h && h.L === 'px' ? h : null; };
    const down = e => { if (!on || grab || train || e.target !== ctx.cv || e.button > 0 || !ctx.view() || ctx.flight) return; if (sel || phase !== 0) return; const h = pixelAt(e); if (!h) return; e.stopPropagation(); e.preventDefault(); grab = { id: e.pointerId }; try { ctx.cv.setPointerCapture(e.pointerId); } catch (x0) { /* gone already */ } wo.classList.add('wo-live'); pickMap({ k, row: h.row, col: h.col }, true); };
    const drag = e => { if (!grab || e.pointerId !== grab.id) return; e.stopPropagation(); const h = pixelAt(e); if (h && h.row * 8 + h.col !== pos) pickMap({ k, row: h.row, col: h.col }, true); };
    const up = e => { if (grab && e.pointerId === grab.id) { grab = null; e.stopPropagation(); } };
    const loose = e => { if (e.target === ctx.cv && !grab) { follow = false; steered = true; } };   // whoever turns the world by hand steers alone from then on
    const ears = [['pointerdown', down], ['pointermove', drag], ['pointerup', up], ['pointercancel', up]];

    /* ---------- the mode ---------- */
    fresh();
    return {
      start(arg) {
        arg = arg || {}; on = true; dx = clamp(+arg.cx || 0, -2, 2); dy = clamp(+arg.cy || 0, -2, 2); k = clamp((+arg.cf || k + 1) - 1, 0, C1 - 1); sel = null; train = null; play = false; phase = DONE; pos = 0; cmp = null; where = 'home'; follow = false; steered = false; size = ''; dense = null; val2.fill(0); lit.fill(0); flash.fill(0);
        if (+arg.cn && !trained()) { T.run(Math.min(C.STEPS, +arg.cn)); } acc = trained() ? C.evaluate(T.N) : null; wo.classList.add('cv-on'); makePanel(); calcEl = el(wo, 'aside', 'cv-calc wo-p'); calcEl.setAttribute('aria-label', 'The numbers'); calcKey = '';
        ears.forEach(([n, f]) => wo.addEventListener(n, f, true)); wo.addEventListener('wheel', loose, { capture: true, passive: true }); wo.addEventListener('pointerdown', loose);
        ctx.stage({ build, home: POSES.home, pick, min: 6, max: 200, draw: () => Object.assign({ close: 1, inside: 0, dots: 2, fog: 260, gain: 1, ap: 0 }, shift()) }); setInner(); compute(); filters(); meters(); size = room();
        if (arg.cp != null && arg.cp !== '') { phase = 0; pos = clamp(+arg.cp - 1, 0, 63); winAt[0] = pos >> 3; winAt[1] = pos & 7; where = 'front'; ctx.fly(POSES.front(), 1.6); } dirty = true; calc();
      },
      stop() { on = false; play = false; train = null; grab = null; ears.forEach(([n, f]) => wo.removeEventListener(n, f, true)); wo.removeEventListener('wheel', loose, { capture: true }); wo.removeEventListener('pointerdown', loose); wo.classList.remove('cv-on'); if (calcEl) calcEl.remove(); calcEl = panel = met = null; if (T.step && T.step < C.STEPS) fresh(); },
      say: () => (F ? words() : null), frame,
      thought() { if (!on) return; if (cmp) cmp.show = false; compute(); dirty = true; if (phase === 0 && play) setPhase(DONE); T0.forEach((t, i) => { if (t.L === 'px' && val.px[t.i] > 0.2) flash[i] = 0.7; }); calc(); },
      sky() { setInner(); LD = null; dirty = true; }, hit(h) { if (!train) choose(h); return true; },
      back() { if (sel || where !== 'home' || phase !== DONE) { play = false; follow = false; if (phase !== DONE) setPhase(DONE); clear(); if (where !== 'home') view('home'); return true; } return false; },
      enter() { if (!train) { if (phase === 0 && !play && !still) { play = true; say(); } else slide(); } return true; }, side(d) { setFilter(k + d); return true; },
      key(e) { if (e.key === ' ') { if (!train) { if (play) { play = false; if (phase) setPhase(0); calc(); say(); } else if (phase === 0 && !still) { play = true; say(); } else slide(); } return true; } if (e.key === ',' || e.key === '.') { if (!train) step(e.key === '.' ? 1 : -1); return true; } return false; },
      labels(small) {
        const N = [['px', 'The picture', '64 pixels', 11.4], ['fil', '6 filters', '3 × 3 weights', 13.4], ['a1', '6 maps', '8 × 8', 20.6], ['p1', 'Pooled', '4 × 4', 15.4], ['a2', '12 maps', '4 × 4', 18.8], ['p2', 'Pooled', '2 × 2', 13.4], ['out', 'The answers', '10 digits', 12.4]];
        (small ? [0, 6, 2, 4] : [0, 6, 2, 4, 1, 3, 5]).forEach(i => { const [L, t, s, h] = N[i]; if (where === 'filter' || where === 'map') return; ctx.lab('cv' + L, [X[L], h, 0], `${t}${small ? '' : `<small>${s}</small>`}`, 'big', { box: small ? [86, 20] : [118, 42] }); });
        for (let i = 0; i < 10; i++) { const p = phase > 3 ? F.p[i] : 0, g = phase > 3 && i === F.guess; ctx.lab('cd' + i, OUTS[i].p, `${i}${p > 0.02 && !small ? `<small>${ctx.pct(p)}</small>` : ''}`, 'dig' + (g && trained() ? ' win' : ''), { op: g ? 1 : 0.55 + 0.45 * p }); }
        if (phase === 0 && !sel) { const [r, c] = rowcol(), q = N9(); ctx.lab('cw', spot('a1', k, winAt[0], winAt[1]), `<b>${f2(q.a)}</b>`, 'tag', { dy: -24, c: 'var(--p-gold)' }); }
        const h = ctx.hov; if (h && h.L && !play && !train) { const v = h.L === 'px' ? x[h.i] : h.L === 'fil' ? T.N.w1[h.i] : h.L === 'out' ? F.p[h.k] : F[h.L][h.i]; ctx.lab('ch', [h.p[0], h.p[1] + (h.L === 'out' ? 2.4 : PIT[h.L] * 0.9), h.p[2]], `${{ px: 'Pixel', fil: `Filter ${h.k + 1}, weight`, a1: `Map ${h.k + 1}`, p1: `Pooled map ${h.k + 1}`, a2: `Map ${h.k + 1}, layer 2`, p2: `Pooled map ${h.k + 1}`, out: `Answer ${h.k}` }[h.L]}<small>${h.L === 'out' ? ctx.pct(v) : f2(v)}</small>`, 'tag', { dy: -16, c: 'var(--p-gold)' }); }
      },
      hear() { if (!F) return null; const m = a => { let s = 0; for (const v of a) s += v; return s / a.length; }, o = { layers: [m(x), phase > 0 || pos ? 1.4 * m(val.a1) * (phase ? 1 : pos / 64) : 0, phase > 1 ? m(val.p1) : 0, phase > 2 ? 1.4 * m(val.a2) : 0, phase > 3 ? m(val.p2) : 0, phase > 3 ? 0.75 * F.p[F.guess] : 0].map(v => clamp(v, 0, 1)), sure: F.p[F.guess], solo: null }; if (phase === 0 && !sel) { const q = N9(); o.solo = { v: q.a / mx.a1, up: clamp(q.z / mx.a1, -1, 1) }; } return o; },
      save: () => ({ cf: k ? k + 1 : null, cx: dx || null, cy: dy || null, cn: T.step >= C.STEPS ? T.step : null, cp: phase === 0 && !play ? pos + 1 : null }),
      _t: { get s() { return { phase, pos, k, play, sel, train, where, step: T.step, acc, cmp, dx, dy, guess: F && F.guess, follow }; }, slide, step, move, compare, learn, choose, SPOTS, at, get F() { return F; }, get T() { return T; }, get x() { return x; } }
    };
  };
})();
