/* World of neurons · "Enter with a headset": the digit network around the visitor, in a virtual reality (VR) headset (WebXR, no library).
   window.WorldMods.vr = ctx => tool; world.js opens it from the menu, only where the browser says that a headset is possible.

   Three spaces. Room: meters, y up, the floor at 0, as the headset reports it. World: the units of world-scene.js. In between stands the rig:
     room = k · turn(world − o, th)        k: meters per unit, o: the world point under the middle of the room, th: the turn about the upright axis
   The scene is drawn in world units (E.drawViews), so all shaders see the numbers they know; only the rig changes when the visitor travels.
   Nobody flies here: every journey is a short dark moment and a new rig. That is what keeps stomachs calm.

   What the visitor does goes the same way as on the page: ctx.go, ctx.stepOut and the buttons under the words. This file only watches where
   the page's visitor is (ctx.V) and puts the headset there, so tours and missions work in the headset too. */
(function () {
  'use strict';
  const M = (window.WorldMods = window.WorldMods || {}), PI = Math.PI;
  const V3 = `#version 300 es
precision highp float; precision highp int;
`;
  // one small program for everything that belongs to the visitor and not to the network. uM: 0 picture, 1 beam, 2 ring, 3 floor, 4 cover, 5 glow
  const VS = V3 + `in vec2 aQ; uniform mat4 uVP; uniform vec3 uO,uA,uB; uniform vec4 uUV; uniform int uM; out vec2 vQ,vU;
void main(){ vQ=aQ; vU=mix(uUV.xy,uUV.zw,vec2(aQ.x,-aQ.y)*.5+.5); gl_Position=uM==4?vec4(aQ,0.,1.):uVP*vec4(uO+uA*aQ.x+uB*aQ.y,1.); }`;
  const FS = V3 + `in vec2 vQ,vU; uniform sampler2D uS; uniform vec4 uCol; uniform vec4 uC; uniform float uV; uniform int uM; out vec4 o;
void main(){ float a=1.,r=length(vQ);
 if(uM==0){ o=texture(uS,vU)*uCol.a; return; }
 if(uM==1) a=smoothstep(1.,.2,abs(vQ.x))*smoothstep(1.,-.6,vQ.y);
 if(uM==2){ float w=fwidth(r)*1.5; a=smoothstep(.022+w,.012,abs(r-.86)); }
 if(uM==3){ float w=fwidth(r*4.)*1.2,q=abs(fract(r*4.+.5)-.5); vec2 e=abs(vQ),f=fwidth(vQ)*1.2; a=max(smoothstep(.02+w,.0,q),max(smoothstep(.004+f.x,0.,e.x),smoothstep(.004+f.y,0.,e.y)))*smoothstep(1.,.35,r); }
 if(uM==4){ float q=length((vQ+uC.zw)*uC.xy); a=max(uCol.a,uV*smoothstep(.42,.95,q)); o=vec4(uCol.rgb*a,a); return; }
 if(uM==5) a=exp(-r*r*5.)*smoothstep(1.,.7,r);
 a*=uCol.a; o=vec4(uCol.rgb*a,a); }`;

  M.vr = ctx => {
    const { E, S3, V, wo, st, clamp, smooth } = ctx, gl = E.gl, hook = () => wo._world || {};
    const inner = () => ctx.inner || hook().inner || null, runner = () => ctx.run || hook().run || null;   // see "guests" in world.js
    const dt3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], add = (a, b, k) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k], sub = (a, b) => add(a, b, -1);
    const nrm = a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }, crs = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const turn = (v, a) => { const c = Math.cos(a), s = Math.sin(a); return [c * v[0] + s * v[2], v[1], c * v[2] - s * v[0]]; };   // about the upright axis; adds a to the direction atan2(−z, x)
    const head2 = f => Math.atan2(-f[2], f[0]), dirOf = a => [Math.cos(a), 0, -Math.sin(a)], wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
    function mul(a, b) { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3]; return o; }

    /* ---------- the rig ---------- */
    const rig = { k: 0.05, th: 0, o: [0, 0, 0] };
    const toWorld = p => add(rig.o, turn(p, -rig.th), 1 / rig.k), toRoom = p => turn(sub(p, rig.o), rig.th).map(v => v * rig.k), dirW = d => turn(d, -rig.th), dirR = d => turn(d, rig.th);
    let head = { p: [0, 1.6, 0], f: [0, 0, -1] };   // the middle between the eyes, in the room
    const headYaw = () => (Math.hypot(head.f[0], head.f[2]) > 0.05 ? head2(head.f) : headYaw.last || PI / 2);
    // put the visitor's head at the world point e, looking along yaw (the way of looking up or down stays the visitor's own)
    function put(e, yaw, k) { rig.k = k; rig.th = headYaw() - yaw; rig.o = sub(e, turn(head.p, -rig.th).map(v => v / k)); }
    const aim = () => (ctx.flight ? ctx.flight.to : ctx.cam);
    // a good place to stand for where the page's visitor is: how large the world is there and where the thing to look at stands
    function place() {
      const G = ctx.G, l = V.l, lev = V.lev, yaw = aim().yaw; let c, k, d, y = 0, a = yaw, e;
      if (lev === 'inside') { const R = G.r[l]; c = G.pos[l][V.j]; k = 2.2 / R; a = Math.cos(yaw) < 0 ? PI : 0; d = 0.55 * R; y = -0.05; if (a) c = add(c, [-0.3 * R, 0, 0], 1); }   // a room 4.4 m across
      else if (lev === 'neuron') { const r = G.r[l]; c = G.pos[l][V.j]; k = l ? 0.34 / r : 0.3; d = l ? r * 5.4 : 6; y = -0.15; a = clamp(wrap(yaw), -1.2, 1.2); }                            // a neuron as large as a big ball
      else if (lev === 'ride' && V.i != null) { const q = G.ends(l, V.i, V.j); c = S3.bez(q, 0.5); k = 0.08; d = 17; y = -0.1; a = PI / 2; }                                              // beside the connection
      else if (lev === 'layer') { c = [G.X[l], 0, 0]; k = 0.1; d = 17; y = -0.1; a = l === ctx.N.L ? 2.3 : 0.6; }                                                                      // in the corridor between two layers
      else { c = [0, 0, 0]; k = 0.05; d = 48; y = -0.35; a = 0.85; }                                                                                                                   // outside: 4.6 m from the picture to the answers
      e = add(c, dirOf(a), -d); e[1] = c[1] - y / k; put(e, a, k); hangPanel();
    }
    const keyOf = () => `${V.lev}.${V.l}.${V.j}.${V.i}${V.lev === 'inside' ? (Math.cos(aim().yaw) < 0 ? 'b' : 'f') : ''}.${ctx.G.X.length}`;
    let at = '', dark = 1, going = null, vig = 0, force = false;
    // the dark moment: 0.16 s out, the new place, 0.3 s in
    function travel(dt) {
      if (!going && (force || keyOf() !== at)) { going = true; force = false; }
      if (going) { dark = Math.min(1, dark + dt / 0.16); if (dark >= 1) { place(); at = keyOf(); going = null; force = false; hot = null; } } else dark = Math.max(0, dark - dt / 0.3);
    }

    /* ---------- things of its own on the graphics card, made again when the browser took them away ---------- */
    let kit = null; const PW = 1024, PH = 820, TW = 1024, TH = 64, SLOTS = 24;
    function things() {
      if (kit && kit.gen === E.gen) return kit; const K = E.kit, p = K.prog(VS, FS), q = K.buf(new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]));
      const tex = (w, h) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, Math.floor(Math.log2(Math.max(w, h))) + 1, gl.RGBA8, w, h); [[gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]].forEach(([a, b]) => gl.texParameteri(gl.TEXTURE_2D, a, b)); return t; };
      gl.activeTexture(gl.TEXTURE0); kit = { gen: E.gen, p, va: K.vao(p, [['aQ', q, 2]]), panel: tex(PW, PH), tags: tex(TW, TH * SLOTS) }; tags.clear(); pan.sig = null; return kit;
    }
    function upload(t, y, cv) { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, y, gl.RGBA, gl.UNSIGNED_BYTE, cv); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); }
    const sheet = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c.getContext('2d'); };
    const token = n => getComputedStyle(wo).getPropertyValue(n).trim(), rgb = h => { const v = parseInt(h.slice(1), 16); return [(v >> 16) / 255, (v >> 8 & 255) / 255, (v & 255) / 255]; };
    let look = null;
    function colors() { if (look && look.sky === st.sky) return look; const ui = token('--ui') || 'sans-serif'; return (look = { sky: st.sky, ui, head: token('--head') || ui, surface: token('--surface'), ink: token('--ink'), ink2: token('--ink-2'), line: token('--line'), gold: token('--p-gold'), maroon: token('--maroon'), on: token('--on-maroon') }); }

    /* ---------- small texts in the world ---------- */
    const tags = new Map(); let tagN = 0, tg = null, tagDirty = false;   // text → { slot, w (share of the width), used }
    function tag(b, t, plate) {
      const key = `${st.sky}|${plate ? 1 : 0}|${b}|${t || ''}`; let q = tags.get(key); if (q) { q.used = tagN; return q; }
      let slot = tags.size; if (slot >= SLOTS) { let old = null; tags.forEach((v, k) => { if (v.used < tagN && (!old || v.used < tags.get(old).used)) old = k; }); if (!old) return null; slot = tags.get(old).slot; tags.delete(old); }
      tg = tg || sheet(TW, TH); const c = colors(), f1 = `700 40px ${c.ui}`, f2 = `500 34px ${c.ui}`; tg.clearRect(0, 0, TW, TH); tg.font = f1; const w1 = tg.measureText(b).width; tg.font = f2; const w2 = t ? tg.measureText(t).width + 16 : 0, w = Math.min(TW - 2, w1 + w2 + 44);
      if (plate) { tg.fillStyle = c.surface; tg.strokeStyle = c.gold; tg.lineWidth = 2.5; tg.beginPath(); tg.roundRect(2, 2, w - 4, TH - 4, 14); tg.globalAlpha = 0.9; tg.fill(); tg.globalAlpha = 1; tg.stroke(); } else { tg.shadowColor = st.sky === 'day' ? '#fff' : '#000'; tg.shadowBlur = 9; }
      tg.textBaseline = 'middle'; tg.fillStyle = plate ? c.ink : st.sky === 'day' ? '#1b1f2a' : '#fff'; for (let i = 0; i < (plate ? 1 : 2); i++) { tg.font = f1; tg.fillText(b, 22, TH / 2 + 2); if (t) { tg.font = f2; tg.fillText(t, 22 + w1 + 16, TH / 2 + 2, TW - w1 - 60); } } tg.shadowBlur = 0;
      upload(things().tags, slot * TH, tg.canvas); tagDirty = true; q = { slot, w: w / TW, used: tagN }; tags.set(key, q); return q;
    }
    // the texts of this moment: [world point, tag, height in degrees, opacity]
    function texts() {
      tagN++; const L = [], { N, G, FW, F, A } = ctx, say = (p, b, t, plate, deg, op) => { const q = tag(b, t, plate); if (q) L.push({ p, q, deg: deg || 2.6, op: op == null ? 1 : op }); };
      if (V.lev === 'world' || V.lev === 'layer') for (let l = 0; l <= N.L; l++) say([G.X[l], l === 0 ? 11.6 : l === N.L ? 11.2 : 17.2, 0], ctx.lname(l), l === 0 ? '64 pixels' : l === N.L ? '10 digits' : N.sizes[l] + ' neurons', false, 2.6, V.lev === 'world' || l === V.l ? 1 : 0.55);
      if (V.lev === 'world' || V.l >= N.L - 1 || V.lev === 'neuron' && V.l === N.L) for (let k = 0; k < 10; k++) if (V.lev !== 'inside') { const q = G.pos[N.L][k], p = FW.p[k]; say(add(q, nrm(sub(eyeW, q)), G.r[N.L] * 1.02), String(k), V.lev !== 'world' && p > 0.02 ? ctx.pct(p) : '', false, V.lev === 'world' ? 2.6 : 3.2, FW.guess === k ? 1 : 0.7); }
      const what = (l, j) => (l === N.L ? `probability ${ctx.pct(FW.p[j])}` : l === 0 ? `brightness ${F(FW.a[0][j])}` : `sends ${F(FW.a[l][j])}`), over = (l, j) => { const q = G.pos[l][j]; say([q[0], q[1] + (l ? G.r[l] * 1.35 : 1.5) + 0.012 / rig.k, q[2]], ctx.Nm(l, j), what(l, j), true); };
      if (V.lev === 'neuron') over(V.l, V.j); if (hot && hot.n && !(V.lev === 'neuron' && hot.n.l === V.l && hot.n.j === V.j)) over(hot.n.l, hot.n.j);
      const I = inner();
      if (V.lev === 'inside' && I && I.S && I.S.bead) {
        const S = I.S, up = 0.075 / rig.k;
        say(add(S.bead, [0, -up, 0], 1.3), 'sum z =', F(I.z), true); say(add(S.tip, [0, up, 0], 1), V.l === N.L ? 'p =' : 'output a =', F(I.a), true); say(S.T([0, S.RAIL, -S.WIDE]), F(-I.zm, 1), '', false, 1.8); say(S.T([0, S.RAIL, S.WIDE]), F(I.zm, 1), '', false, 1.8);
        say(S.T([0.9, 0.26, 0]), I.open > 0.03 ? (V.l === N.L ? 'to the answer' : V.l + 1 === N.L ? 'to the answers' : `to layer ${V.l + 1}`) : 'the gate is closed', '', false); say(S.T([-0.35, -0.80, 0]), 'bias', ctx.sg(I.b), true);
        if (I.add && I.add.last) { const p = I.add.last; say(S.T([0, S.RAIL + S.HIGH * 1.35, 0]), ctx.Nm(V.l - 1, p.i), `${F(p.a)} × ${F(p.w)} = ${ctx.sg(p.c)}`, true); }
        if (Math.cos(aim().yaw) < 0) I.P.slice(0, 5).forEach(p => { if (Math.abs(p.c) > 1e-6) say(S.T(S.loc[p.i].map(v => v * 0.95)), ctx.sg(p.c), '', true, 1.8); });
      }
      if (V.lev === 'ride' && ctx.trip) { const t = ctx.trip, w = N.W[t.l][t.j * N.sizes[t.l - 1] + t.i]; say(add(S3.bez(t.e, 0.485), [0, 0.12 / rig.k, 0], 1), 'weight', F(w), true); }
      return L;
    }

    /* ---------- the panel: the words at the foot of the page and their buttons ---------- */
    const pan = { a: [0, 1.2, -1], c: [0, 1, -1], x: [1, 0, 0], y: [0, 1, 0], n: [0, 0, 1], sig: null, btn: [], h: PH, show: 0, off: 0 }, PM = 0.82 / PW; let pg = null;
    // it hangs in the room like a desk, below the view and a little to the left, where both eyes see all of it, and turns its face to the visitor.
    // a: the middle of its upper edge; a longer text makes it grow downward
    function hangPanel() { const d = dirOf(headYaw() + 0.22), a = add(head.p, d, 1.12); a[1] = head.p[1] - 0.36; const c = add(head.p, d, 1.0); c[1] = head.p[1] - 0.56; pan.a = a; pan.n = nrm(sub(head.p, c)); pan.x = nrm(crs([0, 1, 0], pan.n)); pan.y = crs(pan.n, pan.x); pan.show = 0; pan.off = 0; hem(); }
    const hem = () => { pan.c = add(pan.a, pan.y, -pan.h * PM / 2); };
    const speak = s => s.replace(/\b(Click|Tap) any neuron[^.]*\./g, 'Point at any neuron and pull the trigger, or pinch, to go there. Do it again to go inside.').replace(/\b(Click|Tap)\b/g, 'Choose').replace(/\b(click|tap|clicking|tapping)\b/g, m => (m.length > 5 ? 'choosing' : 'choose')).replace(/\uFE0E/g, '').replace(/\s+/g, ' ').trim();
    function words() {
      const g = s => { const e = ctx.capEl && ctx.capEl.querySelector(s); return e ? speak(e.textContent) : ''; }, B = ctx.capEl ? [...ctx.capEl.querySelectorAll('button[data-i]')].map(e => ({ t: speak(e.textContent), no: e.disabled, on: e.classList.contains('primary'), f: () => e.click() })) : [], sl = ctx.capEl && ctx.capEl.querySelector('input[type=range]');
      if (sl) { const by = d => () => { sl.value = clamp(+sl.value + d, -1, 1); sl.dispatchEvent(new Event('input', { bubbles: true })); pan.sig = null; }, o = ctx.capEl.querySelector('output'); B.unshift({ t: 'Weight −', f: by(-0.1) }, { t: 'Weight +', f: by(0.1) }); if (o) B.note = o.textContent; }
      const own = []; if (V.lev !== 'world') own.push({ t: 'Step out', f: out }); own.push({ t: st.sky === 'night' ? 'Daylight' : 'Night', f: () => { ctx.setSky(st.sky === 'night' ? 'day' : 'night'); } }, { t: 'Back to the page', f: () => end() });
      return { k: g('.k'), t: g('h2'), p: g('p') + (B.note ? ` Now ${B.note}.` : ''), b: B, own };
    }
    function drawPanel() {
      const w = words(), over = hot && hot.b != null ? hot.b : -1, sig = JSON.stringify([st.sky, over, w.k, w.t, w.p, w.b.map(b => [b.t, b.no]), w.own.map(b => b.t)]); if (sig === pan.sig) return; pan.sig = sig;
      pg = pg || sheet(PW, PH); const c = colors(), g = pg, X = 44, W = PW - 2 * X; g.clearRect(0, 0, PW, PH);
      const wrapT = (t, w) => { const L = []; let s = ''; t.split(' ').forEach(q => { const n = s ? s + ' ' + q : q; if (g.measureText(n).width > w && s) { L.push(s); s = q; } else s = n; }); if (s) L.push(s); return L; };
      // first measure, then draw; long words get smaller letters
      let f = 1, plan; const measure = () => { const P = { y: 40, L: [], B: [] }; const put2 = (font, col, size, lead, T) => { g.font = font; wrapT(T, W).forEach(s => { P.L.push([font, col, s, P.y]); P.y += size * lead; }); };
        if (w.k) put2(`600 ${26 * f}px ${c.head}`, c.gold, 26 * f, 1.5, w.k.toUpperCase()); put2(`700 ${42 * f}px ${c.ui}`, c.ink, 42 * f, 1.25, w.t); P.y += 10 * f; put2(`400 ${32 * f}px ${c.ui}`, c.ink, 32 * f, 1.42, w.p); P.y += 18 * f;
        const row = (list, small) => { let x = X; const h = 62 * f; g.font = `600 ${28 * f}px ${c.ui}`; list.forEach(b => { const bw = Math.min(W, g.measureText(b.t).width + 44 * f); if (x + bw > X + W && x > X) { x = X; P.y += h + 12 * f; } P.B.push({ x, y: P.y, w: bw, h, b, small }); x += bw + 12 * f; }); if (list.length) P.y += h + 16 * f; };
        row(w.b); P.line = P.y; P.y += 14 * f; row(w.own, true); P.y += 14; return P; };
      for (let i = 0; i < 6; i++) { plan = measure(); if (plan.y <= PH) break; f *= 0.92; }
      const H = Math.min(PH, plan.y); pan.h = H; hem(); g.beginPath(); g.roundRect(3, 3, PW - 6, H - 6, 30); g.fillStyle = c.surface; g.globalAlpha = 0.95; g.fill(); g.globalAlpha = 1; g.strokeStyle = c.line; g.lineWidth = 3; g.stroke();
      g.textBaseline = 'top'; plan.L.forEach(([font, col, s, y]) => { g.font = font; g.fillStyle = col; g.fillText(s, X, y); }); g.fillStyle = c.line; g.fillRect(X, plan.line, W, 2);
      pan.btn = plan.B; plan.B.forEach((q, i) => { g.beginPath(); g.roundRect(q.x, q.y, q.w, q.h, 14); g.globalAlpha = q.b.no ? 0.4 : 1; if (q.b.on) { g.fillStyle = c.maroon; g.fill(); } g.lineWidth = i === over ? 6 : 2.5; g.strokeStyle = i === over ? c.gold : q.b.on ? c.maroon : c.ink2; g.stroke(); g.font = `600 ${28 * f}px ${c.ui}`; g.fillStyle = q.b.on ? c.on : c.ink; g.textBaseline = 'middle'; g.fillText(q.b.t, q.x + 22 * f, q.y + q.h / 2 + 2, q.w - 30 * f); g.globalAlpha = 1; });
      const t = things(); upload(t.panel, 0, g.canvas); gl.generateMipmap(gl.TEXTURE_2D);
    }
    function mind(dt) { pan.show = Math.min(1, pan.show + dt * 4); const a = Math.abs(wrap(headYaw() - head2(sub(pan.c, head.p)))), far = Math.hypot(pan.c[0] - head.p[0], pan.c[2] - head.p[2]) > 2.2; pan.off = a > 1.2 || far ? pan.off + dt : 0; if (pan.off > 1.2) hangPanel(); }   // left behind: it comes along

    /* ---------- pointing ---------- */
    // what a ray (room: origin and direction) meets first: { t (m), p (world), b: button | n: { l, j } } or null
    function meet(o, d) {
      let best = null; { const q = dt3(d, pan.n), t = dt3(sub(pan.c, o), pan.n) / (q || 1e-9); if (t > 0 && q < 0) { const h = sub(add(o, d, t), pan.c), x = dt3(h, pan.x) / PM + PW / 2, y = PH / 2 - dt3(h, pan.y) / PM - (PH - pan.h) / 2; if (x > 0 && x < PW && y > 0 && y < pan.h) { const b = pan.btn.findIndex(b => x >= b.x - 5 && x <= b.x + b.w + 5 && y >= b.y - 6 && y <= b.y + b.h + 6); return { t, p: toWorld(add(o, d, t)), panel: true, b: b < 0 || pan.btn[b].b.no ? null : b }; } } }
      if (V.lev === 'inside' || V.lev === 'ride') return null; const G = ctx.G, O = toWorld(o), D = dirW(d); let score = 1e9;
      for (let l = 0; l < G.pos.length; l++) for (let j = 0; j < G.pos[l].length; j++) {
        const c = sub(G.pos[l][j], O), t = dt3(c, D), r = l ? G.r[l] : 1.1; if (t < r * 0.5 || dt3(c, c) < r * r) continue; const m = Math.hypot(...sub(c, D.map(v => v * t))), slack = t * 0.014; if (m > r + slack) continue;
        const s = t + Math.max(0, m - r) * 40 - (V.lev === 'neuron' && l === V.l && j === V.j && m < r ? 1e4 : 0);   // the neuron one stands at wins over one that hangs in between
        if (s < score) { score = s; best = { t: t * rig.k, p: G.pos[l][j], n: { l, j }, r }; }
      }
      return best;
    }
    const rayOf = (fr, src) => { const p = src.targetRaySpace && fr.getPose(src.targetRaySpace, ref); if (!p) return null; const m = p.transform.matrix; return { o: [m[12], m[13], m[14]], d: nrm([-m[8], -m[9], -m[10]]) }; };
    let hot = null, rays = [], main = null;
    function hit(n) {
      if (ctx.hit) { ctx.hit(n); return; }
      if (ctx.open && ctx.open.hit && ctx.open.hit(n)) return; if (V.lev === 'neuron' && V.l === n.l && V.j === n.j) { if (n.l > 0) ctx.go('inside'); return; }
      if (st.mode !== 'explore' && st.mode !== 'hunt' && !ctx.open) ctx.setMode('explore', true); ctx.go('neuron', n.l, n.j);
    }
    function out() { if (V.lev === 'world') force = true; ctx.stepOut(); }
    function act(h) { if (!h || going) return; if (h.panel) { if (h.b != null) { const b = pan.btn[h.b]; pan.sig = null; if (b) b.b.f(); } } else if (h.n) hit(h.n); }
    const buzz = src => { try { const h = src.gamepad && src.gamepad.hapticActuators && src.gamepad.hapticActuators[0]; if (h) h.pulse(0.18, 14).catch(() => {}); } catch (e) { /* none */ } };
    const held = new Map();   // input source → { snap: the stick was used, b: buttons that are down }
    function hands(fr, dt) {
      rays = []; let go = [0, 0], up = 0, moved = false; const list = [...ses.inputSources], sticks = list.filter(s => s.gamepad && s.gamepad.axes.length > 1).length;
      for (const src of list) {
        const r = rayOf(fr, src); if (r) { r.src = src; r.h = meet(r.o, r.d); rays.push(r); } const g = src.gamepad; if (!g) continue;
        const H = held.get(src) || held.set(src, { snap: false, b: [] }).get(src), n = g.axes.length > 3 ? 2 : 0, dead = v => (Math.abs(v) < 0.18 ? 0 : (v - Math.sign(v) * 0.18) / 0.82), x = dead(g.axes[n] || 0), y = dead(g.axes[n + 1] || 0), left = src.handedness === 'left' && sticks > 1;
        const flick = Math.max(Math.abs(x), Math.abs(y)) > 0.7;
        if (left || sticks === 1) { if (ctx.still) { if (flick && !H.snap && (left || Math.abs(y) > Math.abs(x))) { hop(left ? x : 0, y); H.snap = true; } } else { go[0] += left ? x : 0; go[1] += Math.abs(y) > Math.abs(x) || left ? y : 0; } } else if (ctx.still) { if (flick && !H.snap && Math.abs(y) > Math.abs(x)) { rise(-Math.sign(y) * 0.4); H.snap = true; } } else if (Math.abs(y) > Math.abs(x)) up -= y;
        if (!left && Math.abs(x) > 0.7 && Math.abs(x) > Math.abs(y) && !H.snap) { snap(Math.sign(x) * PI / 6); H.snap = true; }
        if (Math.max(Math.abs(x), Math.abs(y)) < 0.3) H.snap = false;
        [4, 5].forEach(b => { const v = !!(g.buttons[b] && g.buttons[b].pressed); if (v && !H.b[b]) { if (b === 5) out(); else force = true; } H.b[b] = v; });   // B or Y: step out · A or X: back to a good place to stand
      }
      if (!going && (go[0] || go[1] || up)) {   // glide along the floor in the direction of the eyes
        const f = dirOf(headYaw()), r = [-f[2], 0, f[0]], v = add([f[0] * -go[1], up * 0.7, f[2] * -go[1]], r, go[0]), s = V.lev === 'inside' ? 0.7 : 1.3; moved = true; shift(v.map(q => q * s * dt));
      }
      vig += ((moved ? 0.92 : 0) - vig) * Math.min(1, dt * (moved ? 9 : 5));
      const pick = rays.find(r => r.src === main && r.h) || rays.find(r => r.h) || null, was = hot, h = pick && !going ? pick.h : null, id = q => (q ? (q.panel ? 'b' + q.b : q.n.l + '.' + q.n.j) : ''); hot = h; if (h && id(h) !== id(was) && (h.n || h.b != null)) buzz(pick.src);
    }
    function shift(v) { const o = add(rig.o, dirW(v), 1 / rig.k), e = add(o, turn(head.p, -rig.th), 1 / rig.k); if (Math.hypot(e[0], e[1], e[2]) < 110 || dt3(e, dirW(v)) < 0) rig.o = o; }   // v: meters in the room. The world ends somewhere
    const hop = (x, y) => { const f = dirOf(headYaw()), r = [-f[2], 0, f[0]], s = V.lev === 'inside' ? 0.35 : 0.8; dark = 0.8; shift(Math.abs(y) >= Math.abs(x) ? f.map(q => -Math.sign(y) * q * s) : r.map(q => Math.sign(x) * q * s)); };
    const rise = d => { dark = 0.8; shift([0, d, 0]); };
    function snap(a) { const e = toWorld(head.p); rig.th += a; rig.o = sub(e, turn(head.p, -rig.th).map(v => v / rig.k)); dark = Math.max(dark, 0.55); }   // the head stays where it is, the world turns about it

    /* ---------- one picture for every eye ---------- */
    let last = 0, sOld = null, eyeW = [0, 0, 0], beat = 0, views = [];
    function eyes(pose, layer, near) {
      return pose.views.map(v => {
        const q = v.transform.inverse.matrix, row = i => dirW([q[i], q[4 + i], q[8 + i]]), r = row(0), u = row(1), b = row(2), f = b.map(k => -k), t = v.transform.position, e = toWorld([t.x, t.y, t.z]), p = Float32Array.from(v.projectionMatrix), fa = 600, w = layer.getViewport(v);
        p[10] = -(fa + near) / (fa - near); p[14] = -2 * fa * near / (fa - near);   // near and far in world units; the rest is the headset's own lens
        const view = new Float32Array([r[0], u[0], b[0], 0, r[1], u[1], b[1], 0, r[2], u[2], b[2], 0, -dt3(r, e), -dt3(u, e), -dt3(b, e), 1]);
        return { m: mul(p, view), r, u, f, eye: e, p, x: w.x, y: w.y, w: w.width, h: w.height };
      }).filter(v => v.w > 0);
    }
    function picture(dt) {
      const G = ctx.G, s = ctx.step(dt) || sOld; if (!s) return null; sOld = s;
      const mid = eyeW = toWorld(head.p), def = E.innerDef(); let close = 0, ins = 0; if (def) { const D = Math.hypot(...sub(mid, def.c)) / def.r; close = 1 - smooth(3.2, 8.5, D); ins = 1 - smooth(0.93, 1.25, D); }
      Object.assign(s, { near: ins > 0.01 ? 0.012 : 0.05, inside: ins, close, vel: [0, 0, 0], ap: 0, cut: 0, clear: V.lev === 'neuron', fog: V.lev === 'world' || V.lev === 'layer' ? 170 : 90, wide: V.lev === 'neuron' ? 1.2 : 1, gain: st.sky === 'day' ? 0.9 : V.lev === 'world' ? 0.7 : V.lev === 'layer' ? 0.34 : 0.75, fade: 0.55 / rig.k });   // fade: a link that would pass through the face gets thin
      if (hot && hot.n) { if (hot.n.l) E.balls[G.ball(hot.n.l, hot.n.j) * 4 + 1] = 1.2; else E.tiles[hot.n.j * 4 + 1] = 1; }
      if (V.lev === 'ride' && V.i != null) { const k = G.link(V.l, V.i, V.j) * 4 + 2; if (E.links[k] < 1) { E.links[k] = 2; E.push(); } }   // on the page this one is the tunnel around the visitor; here it is a line to look at
      return s;
    }
    function overlays(s, list) {
      const t = things(), c = colors(), night = st.sky !== 'day', ink = night ? [0.62, 0.74, 1] : [0.30, 0.34, 0.42], gold = rgb(c.gold), k = 1 / rig.k; gl.bindVertexArray(t.va); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.disable(gl.CULL_FACE); gl.depthMask(false); gl.depthFunc(gl.LEQUAL); gl.activeTexture(gl.TEXTURE0); gl.enable(gl.SCISSOR_TEST);
      if (tagDirty) { gl.bindTexture(gl.TEXTURE_2D, t.tags); gl.generateMipmap(gl.TEXTURE_2D); tagDirty = false; }
      const floor = toWorld([head.p[0], 0, head.p[2]]), ax = dirW([1, 0, 0]), az = dirW([0, 0, 1]);
      for (const v of views) {
        gl.viewport(v.x, v.y, v.w, v.h); gl.scissor(v.x, v.y, v.w, v.h); const p = t.p.use().set({ uVP: v.m, uS: 0, uUV: [0, 0, 1, 1], uV: 0 }), q = o => { p.set(o); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); };
        gl.enable(gl.DEPTH_TEST); q({ uM: 3, uO: floor, uA: ax.map(a => a * 1.5 * k), uB: az.map(a => a * 1.5 * k), uCol: [...ink, night ? 0.30 : 0.42] });   // the real floor under the visitor's feet
        if (V.lev === 'ride' && ctx.trip) { const tr = ctx.trip, z = S3.bez(tr.e, Math.min(tr.u, 1)), g = 0.10 * k; q({ uM: 2, uO: S3.bez(tr.e, 0.485), uA: v.r.map(a => a * 0.06 * k), uB: v.u.map(a => a * 0.06 * k), uCol: [...gold, 1] }); q({ uM: 5, uO: z, uA: v.r.map(a => a * g), uB: v.u.map(a => a * g), uCol: [...gold, 1] }); }
        gl.disable(gl.DEPTH_TEST);
        if (hot && hot.n) { const g = hot.r * 1.35, d = nrm(sub(v.eye, hot.p)), x = nrm(crs([0, 1, 0], d)), y = crs(d, x); q({ uM: 2, uO: hot.p, uA: x.map(a => a * g), uB: y.map(a => a * g), uCol: [...gold, 0.95] }); }
        gl.bindTexture(gl.TEXTURE_2D, t.tags); for (const L of list) { const D = Math.hypot(...sub(eyeW, L.p)), h = Math.tan(L.deg * PI / 360) * D, w = h * L.q.w * TW / TH, d = nrm(sub(eyeW, L.p)), x = nrm(crs([0, 1, 0], d)), y = crs(d, x), a = L.q.slot / SLOTS; q({ uM: 0, uO: L.p, uA: x.map(a => a * w), uB: y.map(a => a * h), uUV: [0, a, L.q.w, a + 1 / SLOTS], uCol: [1, 1, 1, L.op] }); }
        { const m = 0.5 * PM * k; gl.bindTexture(gl.TEXTURE_2D, t.panel); q({ uM: 0, uO: toWorld(pan.c), uA: dirW(pan.x).map(a => a * PW * m), uB: dirW(pan.y).map(a => a * pan.h * m), uUV: [0, 0, 1, pan.h / PH], uCol: [1, 1, 1, pan.show] }); }
        for (const r of rays) {   // a thin beam from the hand, and a dot where it lands
          const len = r.h ? r.h.t : 2.2, a = toWorld(r.o), d = dirW(r.d), n = nrm(crs(d, sub(v.eye, a))), g = 0.0035 * k, on = r.h && (r.h.n || r.h.b != null); q({ uM: 1, uO: add(a, d, len * 0.5 * k), uA: n.map(z => z * g), uB: d.map(z => z * len * 0.5 * k), uCol: [...(on ? gold : ink), 0.9] });
          const dot = (o, e, col) => q({ uM: 5, uO: o, uA: v.r.map(z => z * e * k), uB: v.u.map(z => z * e * k), uCol: [...col, 1] }); dot(a, 0.018, ink); if (r.h && r.h.panel) dot(toWorld(add(r.o, r.d, len)), 0.02, gold);
        }
        if (dark > 0.002 || vig > 0.01) q({ uM: 4, uC: [1 / v.p[0], 1 / v.p[5], v.p[8], v.p[9]], uV: vig, uCol: night ? [0.008, 0.012, 0.03, smooth(0, 1, dark)] : [0.90, 0.92, 0.95, smooth(0, 1, dark)] });
      }
      gl.disable(gl.SCISSOR_TEST); gl.disable(gl.BLEND); gl.depthMask(true); gl.bindVertexArray(null);
    }

    /* ---------- the session ---------- */
    let ses = null, layer = null, ref = null, state = '', why = '', labels = null, trained = false, dead = false, layGen = 0, waiting = false;
    // While a headset is on, many browsers stop the page's own animation frames, and with them the training. So they run on the headset's clock
    const rafs = { q: new Map(), id: 1e9, raf: null, caf: null,
      on() { if (this.raf) return; this.raf = window.requestAnimationFrame; this.caf = window.cancelAnimationFrame; window.requestAnimationFrame = f => { this.q.set(++this.id, f); return this.id; }; window.cancelAnimationFrame = i => { if (!this.q.delete(i)) this.caf.call(window, i); }; },
      run() { const L = [...this.q]; const t = performance.now(); L.forEach(([i, f]) => { if (this.q.delete(i)) try { f(t); } catch (e) { console.error(e); } }); },
      // what still waits gets its turn on the page's clock, one frame later; until then it can be cancelled under its old number
      off() {
        if (!this.raf) return; const { raf, caf } = this, L = new Map(this.q); this.q.clear(); this.raf = null; window.requestAnimationFrame = raf; if (!L.size) { window.cancelAnimationFrame = caf; return; }
        const mine = i => { if (!L.delete(i)) caf.call(window, i); }; window.cancelAnimationFrame = mine; raf.call(window, t => { [...L].forEach(([i, f]) => { if (L.delete(i)) try { f(t); } catch (e) { console.error(e); } }); if (window.cancelAnimationFrame === mine) window.cancelAnimationFrame = caf; });
      } };
    const plain = e => { const n = e && e.name; return n === 'NotSupportedError' || n === 'NotFoundError' ? ['No headset found', 'Connect a headset to this computer and switch it on, or open this page in the browser of the headset itself. Then try again.'] : n === 'NotAllowedError' || n === 'SecurityError' ? ['The headset did not open', 'The browser asks for permission first. Press “Enter now” and allow this page to use the headset.'] : n === 'InvalidStateError' ? ['The headset is busy', 'Another page or program is using it. Close that one, then try again.'] : ['The headset view could not start', 'Check that the headset is on and connected, then try again. The world on this page works as before.']; };
    const fail = e => { if (dead) return; console.warn('Headset:', e); why = plain(e); state = 'fail'; ctx.say(); };
    async function setLayer() { if (gl.makeXRCompatible) await gl.makeXRCompatible(); for (let i = 0; i < 80 && (E.lost || gl.isContextLost()); i++) await new Promise(r => setTimeout(r, 50)); if (!ses) return; layer = new window.XRWebGLLayer(ses, gl, { antialias: true, alpha: false, depth: true, stencil: false, ignoreDepthValues: true }); try { layer.fixedFoveation = 0.4; } catch (e) { /* not on this one */ } ses.updateRenderState({ baseLayer: layer }); layGen = E.gen; }
    // must be called from a click: a browser opens a headset only right after one
    async function enter() {
      if (ses || state === 'wait') return; if (ctx.V.lev === 'stage') { state = 'stage'; ctx.say(); return; }
      if (navigator.userActivation && !navigator.userActivation.isActive) { state = 'ask'; ctx.say(); return; }
      state = 'wait'; ctx.say(); let s = null;
      try { s = await navigator.xr.requestSession('immersive-vr', { optionalFeatures: ['local-floor', 'hand-tracking'] }); } catch (e) { fail(e); return; }
      if (dead || state !== 'wait') { s.end().catch(() => {}); return; }
      ses = s; s.addEventListener('end', onEnd);
      try {
        await setLayer(); if (!ses) return; E.prepare(); things();
        try { ref = await s.requestReferenceSpace('local-floor'); } catch (e) { const r = await s.requestReferenceSpace('local'); ref = r.getOffsetReferenceSpace(new window.XRRigidTransform({ x: 0, y: -1.5, z: 0 })); }   // no floor known: about 1.5 m below the eyes
        if (!ses) return; s.addEventListener('select', e => { if (!ref) return; main = e.inputSource; const r = rayOf(e.frame, e.inputSource); if (r) act(meet(r.o, r.d)); }); s.addEventListener('squeeze', () => out());
      } catch (e) { fail(e); end(); return; }
      state = 'in'; at = ''; dark = 1; going = null; force = true; hot = null; sOld = null; last = 0; vig = 0; held.clear(); labels = st.labels; st.labels = false; ctx.pause(true, true);   // the page draws no more, but its training goes on
      const r = runner(); trained = !!(r && r.playing()); if (trained) r.stop(); rafs.on(); if (trained) r.play();
      ctx.say(); s.requestAnimationFrame(frame);
    }
    const mirror = !/Android|Quest|OculusBrowser|Mobile/i.test(navigator.userAgent) && !(/Mac/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);   // a headset on a cable: the class sees on the screen what the visitor sees
    function frame(ts, fr) {
      if (!ses) return; ses.requestAnimationFrame(frame); const dt = last ? clamp((ts - last) / 1000, 0, 0.05) : 0.014; last = ts;
      try {
        rafs.run(); if (E.lost || gl.isContextLost()) return; if (layGen !== E.gen) { if (!waiting) { waiting = true; setLayer().catch(e => { fail(e); end(); }).finally(() => { waiting = false; }); } return; }
        const pose = fr.getViewerPose(ref); if (!pose) return; const m = pose.transform.matrix; head = { p: [m[12], m[13], m[14]], f: [-m[8], -m[9], -m[10]] }; if (Math.hypot(head.f[0], head.f[2]) > 0.05) headYaw.last = head2(head.f);
        travel(dt); hands(fr, dt); mind(dt); const s = picture(dt); if (!s) return; if (!ses) return; views = eyes(pose, layer, s.near); if (!views.length) return;
        const list = texts(); drawPanel(); E.drawViews(s, layer.framebuffer, views); overlays(s, list);
        if (mirror && ++beat % 2 === 0) { const f = dirW(nrm(head.f)); E.draw(Object.assign({}, s, { cam: null, eye: eyeW, look: add(eyeW, f, 1), up: dirW([m[4], m[5], m[6]]), fov: 72, shift: [0, 0], cut: dark, tube: null, aber: 0.004 })); }
      } catch (e) { fail(e); end(); }
    }
    function end() { if (ses) ses.end().catch(() => onEnd()); }
    // the visitor left (or the headset did): the page goes on where they stood
    function onEnd() {
      if (!ses) return; ses = null; layer = null; ref = null; rays = []; hot = null; rafs.off(); if (labels != null) { st.labels = labels; labels = null; ctx.pause(false); } if (dead) return;
      if (state === 'in') { state = ''; if (!closing) ctx.closeTool(); }   // closing: the page closed this tool itself, and another one may be open by now
      if (V.lev !== 'stage') ctx.redraw(); ctx.save(); ctx.refreshCard(); ctx.say();
    }
    let closing = false;
    return {
      start() { if (ses) return; state = ''; why = ''; closing = false; enter(); },
      stop(gone) { closing = true; if (gone) dead = true; if (ses) end(); else state = ''; if (gone && ses) onEnd(); },
      destroy() { dead = true; if (ses) { end(); onEnd(); } },
      say() {
        if (ses && state !== 'fail') return null; const k = 'With a headset', no = { t: 'Not now', f: () => ctx.closeTool() }, now = { t: 'Enter now', on: true, f: () => { state = ''; enter(); } };
        if (state === 'wait') return { k, t: 'Put the headset on', p: 'The world opens there in a moment. The browser may ask for your permission first.', b: [{ t: 'Cancel', f: () => ctx.closeTool() }] };
        if (state === 'ask') return { k, t: 'Ready when you are', p: 'Put the headset on. The browser wants one more click before it opens the world there.', b: [now, no] };
        if (state === 'fail') return { k, t: why[0], p: why[1], b: [now, no] };
        if (state === 'stage') return { k, t: 'This world has no headset view yet', p: 'With a headset you can stand inside the digit network. Go back to it first, then enter.', b: [{ t: 'Enter the digit network', on: true, f: () => { ctx.setMode('explore'); state = ''; enter(); } }, no] };
        return null;
      },
      // for tests: nothing on the page uses it
      _t: { rig, toWorld, toRoom, meet, get views() { return views; }, get hot() { return hot; }, get pan() { return pan; }, get state() { return state; }, get head() { return head; }, get dark() { return dark; }, get vig() { return vig; }, eyes, words }
    };
  };
})();
