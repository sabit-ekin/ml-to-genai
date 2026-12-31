/* Playgrounds · World of neurons: the class tour. A teacher saves places of the world as stops, writes a note for each, and presents them
   with a large text and a clicker. It is a tool: it lies on top of every mode of world.js ("guests" there explains ctx).

   A tour is plain data (a file, a link and the browser's storage hold the same):
     { v: 1, app: 'world-tour', name, net, stops: [{ title, note, view, net? }] }
     net   the network the stop was made with: { h: size, act, lr, seed, steps }. Training is repeatable, so these five values give back
           the same network. A stop has its own net only if it differs from the tour's (such as the same network before training)
     view  what ctx.snapshot() returns, with two additions: look: 'back' or 'out' for a view the world can compute for any screen, and
           asp: the width of the free part of the picture divided by its height, so that a narrow screen can step back
   clean() checks every tour that comes from outside, value by value. Names and notes only ever enter the page as text (esc). */
(function () {
  'use strict';
  window.WorldMods = window.WorldMods || {};
  const KEY = 'worldTours', MAX = { stops: 40, tours: 30, title: 80, note: 500, name: 60, file: 400000, link: 4000 };
  const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k), isObj = o => !!o && typeof o === 'object' && !Array.isArray(o);

  /* ================= checking what comes from outside ================= */
  const bad = why => { throw new Error(why); };
  const num = (v, a, b, d) => (typeof v === 'number' && isFinite(v) ? Math.max(a, Math.min(b, v)) : d === undefined ? bad('a number is missing') : d);
  const int = (v, a, b, d) => { const n = num(v, a, b, d); return n == null ? n : Math.round(n); };
  // eslint-disable-next-line no-control-regex
  const text = (v, n) => (typeof v === 'string' ? v.replace(/\r\n?/g, '\n').replace(/[\u0000-\u0009\u000b-\u001f\u007f\u202a-\u202e\u2066-\u2069]/g, ' ').slice(0, n) : '');
  const one = (v, L, d) => (L.includes(v) ? v : d);
  function cleaner(ctx) {
    const modes = ['explore', 'signal', 'learn', 'hunt', ...Object.keys(ctx.MODS).filter(k => !ctx.MODS[k].tool)], sizes = Object.keys(ctx.SIZES), acts = Object.keys(ctx.A.ACT);
    function net(n) { if (!isObj(n)) bad('the network is missing'); return { h: one(n.h, sizes) || bad('it uses a network this lab does not have'), act: one(n.act, acts) || bad('it uses an activation this lab does not have'), lr: one(n.lr, [0.0003, 0.002, 0.1]) || bad('its learning rate is not one of this lab'), seed: int(n.seed, 1, 9999), steps: int(n.steps, 0, 2000) }; }
    function view(v) {
      if (!isObj(v)) bad('a stop has no place'); const mode = one(v.mode, modes) || bad('a stop uses a part this lab does not have'), o = { mode };
      o.step = v.step == null ? null : int(v.step, 0, 40); o.d = int(v.d, 0, ctx.A.NTEST - 1, 0); o.nz = num(v.nz, 0, 0.6, 0); o.y = v.y == null ? null : int(v.y, 0, 9);
      o.own = null; if (v.own != null) { if (!Array.isArray(v.own) || v.own.length !== 64) bad('a picture does not have 64 pixels'); o.own = v.own.map(q => num(q, 0, 1)); }
      o.show = num(v.show, 2, 100, 12); o.lines = v.lines === 'w' ? 'w' : 's'; o.off = Array.isArray(v.off) ? v.off.slice(0, 400).filter(k => typeof k === 'string' && /^\d:\d{1,3}$/.test(k)) : [];
      o.lev = one(v.lev, ['world', 'layer', 'neuron', 'inside', 'stage'], 'world'); o.l = int(v.l, 0, 6, 0); o.j = int(v.j, 0, 200, 0); o.look = one(v.look, ['back', 'out'], null); o.asp = v.asp == null ? null : num(v.asp, 0.2, 6);
      o.cam = null; if (isObj(v.cam)) { const c = v.cam; if (!Array.isArray(c.t) || c.t.length !== 3) bad('a camera is damaged'); o.cam = { t: c.t.map(q => num(q, -300, 300)), d: num(c.d, 0.05, 600), yaw: num(c.yaw, -1000, 1000), pit: num(c.pit, -1.5, 1.5), fov: num(c.fov, 10, 115) }; }
      o.extra = null; if (isObj(v.extra)) { o.extra = {}; for (const k of Object.keys(v.extra).slice(0, 16)) { const q = v.extra[k]; if (/^[a-z][a-z0-9]{0,15}$/i.test(k) && (typeof q === 'boolean' || (typeof q === 'number' && isFinite(q)) || (typeof q === 'string' && q.length <= 600))) o.extra[k] = q; } }
      return o;
    }
    return t => {
      if (!isObj(t) || t.app !== 'world-tour') bad('it is not a class tour'); if (t.v !== 1) bad('it comes from a newer version of this lab'); if (!Array.isArray(t.stops)) bad('its list of stops is missing'); if (t.stops.length > MAX.stops) bad(`it has more than ${MAX.stops} stops`);
      return { v: 1, app: 'world-tour', name: text(t.name, MAX.name).trim() || 'Class tour', net: net(t.net), stops: t.stops.map(s => { if (!isObj(s)) bad('a stop is damaged'); const o = { title: text(s.title, MAX.title), note: text(s.note, MAX.note), view: view(s.view) }; if (s.net != null) o.net = net(s.net); return o; }) };
    };
  }

  /* ================= a tour as part of a link: deflated JSON in base64 with - and _ ================= */
  const b64 = u => { let s = ''; for (const c of u) s += String.fromCharCode(c); return btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, ''); };
  const un64 = s => Uint8Array.from(atob(s.replace(/-/g, '+').replace(/_/g, '/')), c => c.charCodeAt(0));
  async function through(bytes, T, limit) { const w = T.writable.getWriter(); w.write(bytes).catch(() => {}); w.close().catch(() => {}); const r = T.readable.getReader(), parts = []; let n = 0; for (;;) { const { done, value } = await r.read(); if (done) break; n += value.length; if (n > limit) { r.cancel().catch(() => {}); bad('it is too large'); } parts.push(value); } const o = new Uint8Array(n); let k = 0; for (const p of parts) { o.set(p, k); k += p.length; } return o; }
  // empty values are left out of a link; clean() puts them back
  const slim = t => JSON.stringify(t, (k, v) => (v === null || (Array.isArray(v) && !v.length && k === 'off') ? undefined : v));
  async function pack(t) { const u = new TextEncoder().encode(slim(t)); if (window.CompressionStream) try { return 'z' + b64(await through(u, new CompressionStream('deflate-raw'), 1e6)); } catch (e) { /* an old browser: not deflated */ } return 'j' + b64(u); }
  async function unpack(s) { s = String(s); if (s.length > 4 * MAX.link || !/^[zj][\w-]+$/.test(s)) bad('the link is damaged'); let u = un64(s.slice(1)); if (s[0] === 'z') { if (!window.DecompressionStream) bad('this browser is too old for it'); u = await through(u, new DecompressionStream('deflate-raw'), MAX.file); } return JSON.parse(new TextDecoder().decode(u)); }

  /* ================= the ready-made tour: the default network and the test picture 2 (a handwritten 2) ================= */
  const EX = (() => {
    const N = { h: 'small', act: 'relu', lr: 0.002, seed: 1, steps: 500 }, V = o => Object.assign({ mode: 'explore', step: null, d: 1, nz: 0, own: null, y: null, show: 12, lines: 's', off: [], lev: 'world', l: 0, j: 0, look: null, asp: null, cam: null, extra: null }, o);
    return { v: 1, app: 'world-tour', name: 'From pixel to answer', net: N, stops: [
      { title: 'The network sees only numbers', note: 'This wall is a handwritten digit, cut into 8\u00a0×\u00a08 pixels. Each pixel is a number from 0 (empty) to 1 (full of ink). What digit do you see? The network has to find out from 64 numbers.', view: V({ lev: 'layer', l: 0 }) },
      { title: 'A weight changes the signal', note: 'The ring multiplies the number of one pixel by a weight. Blue weights push the next neuron up, orange ones push it down. Training has found these weights.', view: V({ mode: 'signal', step: 3 }) },
      { title: 'Every neuron has a wish list', note: 'We are inside a neuron and look back at the wall where the signals arrive. Blue: it hopes for ink here. Orange: it does not want ink here. Does the picture fit its wishes?', view: V({ lev: 'inside', l: 1, j: 17, look: 'back' }) },
      { title: 'Add it all up, then decide', note: 'All 64 signals push the bead along the line. The curve above it decides what goes on. Below zero the gate stays shut. Here the sum is above zero, so the gate is open and one number leaves.', view: V({ lev: 'inside', l: 1, j: 17 }) },
      { title: 'Deeper layers combine', note: 'This layer never sees a pixel. It sees what the neurons before it have found. Bright neurons send a strong signal, dark ones stay silent. Who can explain why silence is also information?', view: V({ lev: 'layer', l: 2 }) },
      { title: 'Ten answers, one winner', note: 'Each of these ten neurons stands for one digit. They turn their scores into probabilities, and the longest bar wins. Was your guess at the first stop the same?', view: V({ lev: 'layer', l: 3 }) },
      { title: 'The same network before training', note: 'Same neurons, same connections, same picture. Only the weights are still random, so no answer stands out, and its best guess is wrong. Learning means finding better weights.', net: Object.assign({}, N, { steps: 0 }), view: V({ lev: 'world' }) }
    ] };
  })();

  function css() {
    if (document.getElementById('world-tour-style')) return; const s = document.createElement('style'); s.id = 'world-tour-style'; s.textContent = `
.wt-bar{position:absolute;z-index:5;left:50%;bottom:calc(var(--cap,120px) + 26px);transform:translateX(-50%);display:flex;align-items:center;gap:5px;padding:5px;max-width:calc(100% - 12px);border-color:color-mix(in srgb,var(--p-gold) 55%,transparent)}.wt-bar b{font:600 12px/1.2 var(--head);letter-spacing:.1em;text-transform:uppercase;color:var(--p-gold);padding:0 .5em 0 .7em;white-space:nowrap}.wt-bar .btn,.wt-list .btn{white-space:nowrap}
@media (min-width:1181px){.wo:not(.noui) .wt-bar{left:calc(50% - 36px)}}.wt-x{width:34px;height:34px;flex:none;border:0;border-radius:9px;background:none;color:var(--ink);display:grid;place-items:center;cursor:pointer;padding:0}.wt-x:hover{background:color-mix(in srgb,var(--ink) 12%,transparent)}.wt-x svg{width:17px;height:17px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}.wt-x:disabled{opacity:.3;cursor:default;background:none}
.wo.wt-open .wo-deck,.wo.wt-open .wo-map{display:none!important}.wo.cine .wt-bar,.wo.cine .wt-list,.wo.wt-pres .wt-bar,.wo.wt-pres .wt-list{display:none}
.wt-list{position:absolute;z-index:5;left:12px;top:70px;width:272px;max-height:calc(100% - 84px);display:flex;flex-direction:column;overflow:hidden}.wt-list[hidden]{display:none}.wt-h{display:flex;align-items:center;gap:6px;padding:8px 8px 0 14px}.wt-h h3{margin:0;flex:1;font:600 12px/1.2 var(--head);letter-spacing:.12em;text-transform:uppercase;color:var(--ink-2)}
.wt-b{overflow:auto;scrollbar-width:thin;overscroll-behavior:contain;padding:4px 14px 14px;display:flex;flex-direction:column;gap:9px}.wt-list p{margin:0;font:400 13.5px/1.45 var(--ui);color:var(--ink)}.wt-list p.wt-dim{color:var(--ink-2)}.wt-row{display:flex;flex-wrap:wrap;gap:5px;align-items:center}
.wt-in{box-sizing:border-box;width:100%;font:400 14px/1.45 var(--ui);color:var(--ink);background:color-mix(in srgb,var(--sunk) 80%,transparent);border:1px solid var(--line);border-radius:8px;padding:.5em .6em;-webkit-user-select:text;user-select:text}.wt-in:focus-visible{outline:2px solid var(--p-gold);outline-offset:0}textarea.wt-in{resize:vertical;min-height:7.4em;display:block}select.wt-in{font-weight:600}@media (pointer:coarse){.wt-in{font-size:16px}}.wt-list label{font:600 12.5px/1.3 var(--ui);color:var(--ink-2);display:block}.wt-list label .wt-in{margin-top:3px}
.wt-stops{list-style:none;margin:0;padding:0;display:grid;gap:5px}.wt-stops li{border-radius:10px;border:1px solid color-mix(in srgb,var(--ink) 13%,transparent)}.wt-stops li.on{border-color:color-mix(in srgb,var(--p-gold) 70%,transparent)}.wt-go{display:grid;grid-template-columns:1.9em 1fr;width:100%;text-align:left;border:0;background:none;color:var(--ink);font:600 14px/1.3 var(--ui);padding:.55em .6em;cursor:pointer;border-radius:9px}.wt-go:hover{background:color-mix(in srgb,var(--ink) 8%,transparent)}.wt-go i{font:600 14px/1.3 var(--mono);color:var(--p-gold)}.wt-go span{min-width:0;overflow-wrap:anywhere}.wt-go small{display:block;font:400 12.5px/1.35 var(--ui);color:var(--ink-2)}
.wt-ed{padding:0 9px 9px;display:flex;flex-direction:column;gap:7px}.wt-ed .wt-x{border:1px solid var(--line)}.wt-msg:empty{display:none}.wt-msg{border-left:3px solid var(--p-gold);padding-left:9px}.wt-msg button,.wt-lk{font:600 13.5px/1.4 var(--ui);color:var(--ink);background:none;border:0;padding:0;text-decoration:underline;text-underline-offset:3px;cursor:pointer}.wt-list hr{width:100%;border:0;border-top:1px solid color-mix(in srgb,var(--ink) 13%,transparent);margin:1px 0}
.wt-dots{display:inline-flex;gap:0;margin-left:.6em;vertical-align:middle}.wo-cap .k .wt-dots button{width:17px;height:22px;display:grid;place-items:center;text-decoration:none}.wt-dots button::before{content:"";width:8px;height:8px;border-radius:50%;background:color-mix(in srgb,var(--ink) 30%,transparent)}.wt-dots button.on::before{background:var(--p-gold);width:11px;height:11px}
.wo.wt-pres .wo-top{opacity:.35;transition:opacity .3s}.wo.wt-pres .wo-top:hover,.wo.wt-pres .wo-top:focus-within{opacity:1}.wo.wt-pres [data-t="ui"]{display:none}
.wo.wt-pres .wo-cap p{white-space:pre-line}@media (min-width:761px) and (min-height:501px){.wo.wt-pres .wo-cap{width:min(1120px,calc(100% - 40px))!important;padding:18px 28px 18px;max-height:52%;overflow:auto}.wo.wt-pres .wo-cap .k{font-size:15px}.wo.wt-pres .wo-cap h2{font-size:clamp(26px,2.7vw,42px);line-height:1.2;margin:.2em 0 .25em}.wo.wt-pres .wo-cap p{font-size:clamp(19px,1.85vw,30px);line-height:1.42}.wo.wt-pres.wt-long .wo-cap p{font-size:clamp(17px,1.5vw,24px)}.wo.wt-pres .wo-cap .b .btn{font-size:15px;padding:.6em 1.1em}}
@media (min-width:761px) and (min-height:501px){.wt-bar{bottom:calc(var(--cap,120px) + 76px)}.wo.wt-pres>.wo-tools{opacity:.35;transition:opacity .3s}.wo.wt-pres>.wo-tools:is(:hover,:focus-within){opacity:1}}
@media (min-width:761px) and (max-width:1180px) and (min-height:501px){.wt-list{max-height:calc(100% - var(--cap,120px) - 202px)}}
@media (max-width:760px){.wt-bar{gap:4px;padding:4px}.wt-bar b{display:none}.wt-bar .btn{padding:.65em .7em}.wt-list{top:108px;left:6px;right:6px;width:auto;max-height:calc(100% - 114px);z-index:6;background:var(--surface)}.wo.wt-pres .wo-cap{max-height:56%;overflow:auto}.wo.wt-pres .wo-cap h2{font-size:20px}.wo.wt-pres .wo-cap p{font-size:16.5px}.wo.wt-pres .wt-dots{display:none}}
@media (max-height:500px){.wo .wt-bar{left:auto!important;right:var(--sr);bottom:calc(6px + env(safe-area-inset-bottom,0px));transform:none}.wt-bar b{display:none}.wt-list{left:auto;right:var(--sr);top:58px;width:min(360px,54%);max-height:calc(100% - 64px);z-index:6;background:var(--surface)}.wo.wt-pres .wo-cap{width:min(345px,43%)!important}.wo.wt-pres .wo-cap h2{font-size:18px}.wo.wt-pres .wo-cap p{font-size:15.5px}.wo.wt-pres .wt-dots{display:none}}`; document.head.appendChild(s);
  }
  const IC = { up: '<path d="M12 19V5M6 11l6-6 6 6"/>', down: '<path d="M12 5v14M6 13l6 6 6-6"/>', x: '<path d="M6 6l12 12M18 6L6 18"/>', fold: '<path d="M15 6l-6 6 6 6"/>', bin: '<path d="M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13"/>' }, ico = k => `<svg viewBox="0 0 24 24" aria-hidden="true">${IC[k]}</svg>`;

  window.WorldMods.tour = ctx => {
    const { A, wo, el, esc, st, V, POSE } = ctx, clean = cleaner(ctx), uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7), clone = o => JSON.parse(JSON.stringify(o));
    /* ================= the tours of this browser ================= */
    // ex: the ready-made one, lk: the one from the link; both turn into a copy of the visitor's own at the first change
    let mine = [], cur = 'ex', lk = null, keeps = true, open = false, listOn = false, sel = -1, undo = null, saveT = 0;
    const ex = { id: 'ex', t: EX }, all = () => [ex, ...(lk ? [lk] : []), ...mine], item = () => all().find(q => q.id === cur) || ex, tour = () => item().t, isMine = () => mine.includes(item());
    function load() {
      try { const o = JSON.parse(localStorage.getItem(KEY) || 'null'); if (!isObj(o) || !Array.isArray(o.tours)) return; mine = []; for (const q of o.tours.slice(0, MAX.tours)) try { mine.push({ id: typeof q.id === 'string' && /^\w{1,24}$/.test(q.id) && q.id !== 'ex' && q.id !== 'lk' ? q.id : uid(), t: clean(q.t) }); } catch (e) { /* one damaged tour does not take the others with it */ } if (mine.some(q => q.id === o.cur)) cur = o.cur; } catch (e) { keeps = false; }
    }
    function flush() { if (!saveT) return; clearTimeout(saveT); saveT = 0; try { localStorage.setItem(KEY, JSON.stringify({ v: 1, cur, tours: mine })); keeps = true; } catch (e) { keeps = false; tell('This browser does not keep your tours. Export them before you leave.'); } }
    const keep = () => { clearTimeout(saveT); saveT = setTimeout(flush, 300); };
    // every change goes through here
    function edit(f) { if (!isMine()) { const q = { id: uid(), t: clone(tour()) }; if (cur === 'ex') q.t.name = `My ${q.t.name}`; if (mine.length >= MAX.tours) { tell(`There is room for ${MAX.tours} tours. Delete one first.`); return false; } mine.push(q); cur = q.id; } f(tour()); keep(); return true; }
    function add(t, name) { if (mine.length >= MAX.tours) { tell(`There is room for ${MAX.tours} tours. Delete one first.`); return false; } if (name) t.name = name; const q = { id: uid(), t }; mine.push(q); cur = q.id; sel = -1; undo = null; keep(); return true; }

    /* ================= the network of a stop ================= */
    const now3 = () => ({ h: st.size, act: st.act, lr: st.lr, seed: st.seed, steps: Math.min(2000, ctx.lent && ctx.lent.tour ? ctx.lent.step : ctx.T.step) });
    const same = (a, b) => ['h', 'act', 'lr', 'seed', 'steps'].every(k => a[k] === b[k]), netOf = s => s.net || tour().net, made = new Map();
    let home = null;   // the visitor's own settings and steps, when another size had to be built for the tour
    const rest = () => new Promise(r => setTimeout(r, 0));
    // the network with these settings after so many steps; training is repeatable, so this is the network the teacher had
    async function netFor(n, tell2) {
      const k = JSON.stringify(n); if (made.has(k)) return made.get(k); let N;
      const std = n.steps === ctx.STEPS && n.h === st.size && n.act === st.act && n.lr === st.lr && n.seed === st.seed;
      if (std && !ctx.lent) N = A.copy(ctx.trainedNet().N);
      if (!N || (std && ctx.T.step !== n.steps && ctx.T.step > ctx.STEPS)) { const T = A.trainer({ hidden: ctx.SIZES[n.h][1], act: n.act, lr: n.lr, seed: n.seed }); let t = performance.now(); while (T.step < n.steps) { T.next(); if (performance.now() - t > 40) { if (tell2) tell2(); await rest(); t = performance.now(); } } N = T.N; }
      made.set(k, { N, acc: A.evaluate(N, 'test').acc }); return made.get(k);
    }
    // build a network of another size through the lab's own control (it starts untrained)
    function rebuild(n) {
      const L = [...wo.querySelectorAll('.wo-deck:not(.wo-mod) select')], has2 = (s, v) => [...s.options].some(o => o.value === v), pick = v => L.find(s => has2(s, v)), a = pick('deep'), b = pick('relu'), c = pick('0.002'); if (!a) return false;
      st.act = n.act; st.lr = n.lr; st.seed = n.seed; if (b) b.value = n.act; if (c) c.value = String(n.lr); a.value = n.h; a.dispatchEvent(new Event('change', { bubbles: true })); return st.size === n.h;
    }
    const stopRun = () => { if (ctx.training() && wo._world) wo._world.run.stop(); };
    async function useNet(n, busy2) {
      stopRun(); if (same(now3(), n) && !(ctx.lent && !ctx.lent.tour)) return true;
      if (ctx.open) ctx.setMode('explore', true);   // a guest gives back what it has borrowed
      if (n.h !== st.size || n.act !== st.act) { if (!home) home = { h: st.size, act: st.act, lr: st.lr, seed: st.seed, steps: ctx.T.step }; if (!rebuild(n)) return false; }
      else if (ctx.lent && ctx.lent.tour && same({ h: st.size, act: st.act, lr: st.lr, seed: st.seed, steps: ctx.T.step }, n)) { ctx.showNet(null); return true; }
      const m = await netFor(n, busy2); if (!open) return false; ctx.showNet(m.N, { step: n.steps, acc: m.acc, tour: true, how: 'now' }); return true;
    }
    // back to the visitor's own network, as they left it
    async function giveBack() {
      if (ctx.lent && ctx.lent.tour) ctx.showNet(null); if (!home) return; const h = home; home = null; if (!rebuild(h)) return;
      let t = performance.now(); const T = ctx.T; while (T.step < h.steps && ctx.T === T) { T.next(); if (performance.now() - t > 40) { await rest(); t = performance.now(); } }
      if (ctx.T === T && T.step) { ctx.showNet(A.copy(T.N), { step: T.step, acc: 0 }); ctx.showNet(null); ctx.save(); }   // there and back: accuracy and card are worked out again
    }

    /* ================= places ================= */
    const near = (a, b, k) => { const w = Math.abs(((a.yaw - b.yaw) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI); return w < 0.16 * k && Math.abs(a.pit - b.pit) < 0.05 * k && Math.abs(Math.log(a.d / b.d)) < 0.05 * k && Math.hypot(a.t[0] - b.t[0], a.t[1] - b.t[1], a.t[2] - b.t[2]) < 0.05 * b.d; };
    const aspect = lev => { const f = ctx.free(lev); return f.asp * f.fx / Math.max(0.2, f.fy); };
    function here() {
      const v = ctx.snapshot(), F = ctx.flight; v.look = null; v.asp = null; v.extra = v.extra || null; if (v.cam && F && F.to) v.cam = { t: F.to.t.slice(), d: F.to.d, yaw: F.to.yaw, pit: F.to.pit, fov: F.to.fov };
      if (v.cam && v.lev !== 'stage' && POSE[v.lev]) {   // a standard view is worked out anew for every screen
        const c = v.cam, k = v.lev === 'world' ? 1.6 : 1; if (near(c, POSE[v.lev](v.l, v.j), k)) v.cam = null; else if (v.lev === 'inside' && near(c, POSE.back(v.l, v.j), 1)) { v.look = 'back'; v.cam = null; } else if (v.lev === 'neuron' && v.l && near(c, POSE.out(v.l, v.j), 1)) { v.look = 'out'; v.cam = null; }
      }
      if (v.cam) v.asp = +aspect(v.lev).toFixed(3); return clean({ v: 1, app: 'world-tour', name: 'x', net: now3(), stops: [{ title: '', note: '', view: v }] }).stops[0].view;
    }
    // the same place for this screen
    function forScreen(v) {
      const o = Object.assign({}, v); if (v.look && V.l != null && o.lev !== 'stage') { const L = ctx.N.sizes; if (v.l > 0 && v.l < L.length && v.j < L[v.l]) o.cam = POSE[v.look](v.l, v.j); if (on && v.look === 'back' && wo.clientHeight > 500) o.cam.fov = Math.min(114, 2 * Math.atan(Math.tan(o.cam.fov * Math.PI / 360) * 1.62) * 180 / Math.PI); return o; }   // the whole wall above the large text
      if (on && !v.cam && !['signal', 'learn'].includes(v.mode) && (v.lev === 'world' || (v.lev === 'layer' && v.l < ctx.N.sizes.length))) { o.cam = POSE[v.lev](v.l); o.cam.d *= 1.12; return o; }   // a little further away: the large text must not touch the network
      if (v.cam && v.asp) { const cap = v.lev === 'inside' || v.lev === 'neuron' ? 1.05 : 9, r = Math.min(v.asp, cap) / Math.min(aspect(v.lev), cap); if (r > 1.02) { o.cam = Object.assign({}, v.cam); if (v.lev === 'inside') o.cam.fov = Math.min(112, 2 * Math.atan(Math.tan(v.cam.fov * Math.PI / 360) * Math.min(1.9, r)) * 180 / Math.PI); else o.cam.d = v.cam.d * Math.min(2.4, r); } }
      return o;
    }
    function placeName(v, n) {
      const L = ctx.SIZES[n.h][1].length + 1, nm = v.l === 0 ? `pixel in row ${(v.j >> 3) + 1}, column ${(v.j & 7) + 1}` : v.l === L ? `answer ${v.j}` : `neuron ${v.l}.${v.j + 1}`;
      if (v.mode === 'signal') return `Follow the signal, step ${(v.step || 0) + 1}`; if (v.mode === 'learn') return `How it learns, step ${(v.step || 0) + 1}`; if (v.mode === 'hunt') return 'Missions'; if (v.mode !== 'explore' && v.lev === 'stage') return ctx.MODS[v.mode].t;
      const p = v.lev === 'layer' ? (v.l === 0 ? 'The picture' : v.l === L ? 'The answers' : `Hidden layer ${v.l}`) : v.lev === 'neuron' ? nm[0].toUpperCase() + nm.slice(1) : v.lev === 'inside' ? `Inside ${nm}` : 'From outside'; return v.mode === 'explore' ? p : `${ctx.MODS[v.mode].t}: ${p[0].toLowerCase() + p.slice(1)}`;
    }
    const facts = s => { const n = netOf(s), v = s.view, o = [placeName(v, n)]; if (v.lev !== 'stage') o.push(v.own ? 'own drawing' : `picture ${v.d + 1}`, n.steps ? `${n.steps} training steps` : 'not trained'); return o.join(' · '); };

    // visits run one after the other; while one is loading, only the last wish counts
    let going = false, want = null, note = '';
    async function visit(s) {
      want = s; if (going) return; going = true;
      while (want && open) {
        const q = want; want = null; let ok = false; note = '';
        try { ok = await useNet(netOf(q), () => { if (note !== 'net') { note = 'net'; ctx.say(); } }); if (note === 'net') { note = ''; ctx.say(); } if (ok && open) ok = await ctx.visit(forScreen(q.view)); } catch (e) { console.error(e); ok = false; }
        if (!ok && open && !want) { note = 'lost'; ctx.say(); } else if (open) ctx.say();
      }
      going = false; paint();
    }

    /* ================= presenting ================= */
    let on = null;   // { i, full, noui }
    function present(i) {
      if (!tour().stops.length) return; if (ctx.cinema) ctx.setCinema(false); const full = wo.classList.contains('wo-full'); on = { i: 0, full, noui: wo.classList.contains('noui') }; wo.classList.remove('showdeck', 'showcard'); wo.classList.add('noui', 'wt-pres'); if (!full) ctx.setFull(true); shown(false); goto(i || 0); try { ctx.cv.focus({ preventScroll: true }); } catch (e) { /* old browser */ }
    }
    function goto(i) { const n = tour().stops.length; if (!on || i < 0) return; if (i >= n) { end(); return; } on.i = i; sel = i; wo.classList.remove('showdeck', 'showcard'); const s = tour().stops[i]; wo.classList.toggle('wt-long', s.note.length > 240); ctx.snd.note(i + 2, 0.04); ctx.say(); visit(s); }
    function end(quiet) {
      if (!on) return; const o = on; on = null; want = null; wo.classList.remove('wt-pres', 'wt-long'); if (!ctx.cinema) wo.classList.toggle('noui', o.noui); if (quiet) return; if (!o.full) ctx.setFull(false); after().then(() => { ctx.say(); ctx.refreshCard(); paint(); });
    }
    async function after() { while (going) await rest(); if (open && !on) await giveBack(); }
    function onKey(e) {
      if (!on || ctx.cinema || e.metaKey || e.ctrlKey || e.altKey || !wo.isConnected) return; const t = e.target, k = e.key; if (t && t.closest && t.closest('input, textarea, select, .wo-menu, #search')) return; if ((k === ' ' || k === 'Enter') && t && t.closest && t.closest('button, a, summary')) return;
      let used = true; if (k === 'PageDown' || k === 'ArrowRight' || k === ' ') { if (!e.repeat) goto(on.i + 1); } else if (k === 'PageUp' || k === 'ArrowLeft') { if (!e.repeat) goto(on.i - 1); } else if (k === 'Home') goto(0); else if (k === 'End') goto(tour().stops.length - 1); else if (k === 'Escape') end(); else used = false;
      if (used) { e.preventDefault(); e.stopPropagation(); }
    }
    const onCap = e => { const b = e.target.closest('[data-wt]'); if (b && on) { e.stopPropagation(); goto(+b.dataset.wt); } };
    function say() {
      if (on) {
        const T = tour(), n = T.stops.length, s = T.stops[on.i]; if (!s) return null;
        return { k: `${esc(T.name)} · ${on.i + 1} of ${n}<span class="wt-dots">${T.stops.map((_, q) => `<button type="button" data-wt="${q}" class="${q === on.i ? 'on' : ''}" aria-label="Stop ${q + 1}"></button>`).join('')}</span>`, t: esc(s.title || placeName(s.view, netOf(s))), p: (note === 'net' ? 'One moment: the network of this stop is being trained again.' : note === 'lost' ? 'This place could not be opened here. Go on to the next stop.' : '') || esc(s.note),
          b: [{ t: 'Back', no: on.i === 0, f: () => goto(on.i - 1) }, { t: on.i === n - 1 ? 'Finish' : 'Next', on: true, f: () => goto(on.i + 1) }, { t: 'Show again', f: () => goto(on.i) }, { t: 'End', f: () => end() }] };
      }
      if (lk && lk.fresh) { const n = lk.t.stops.length; return { k: 'A tour from a link', t: esc(lk.t.name), p: n ? `${n} ${n === 1 ? 'stop' : 'stops'}, prepared for you. The tour brings its own network. Yours stays as it is.` : 'This tour has no stops yet.', b: [{ t: 'Start the tour', on: true, no: !n, f: () => { lk.fresh = false; cur = 'lk'; present(0); } }, { t: 'Look around first', f: () => { lk.fresh = false; ctx.say(); paint(); } }] }; }
      return null;
    }

    /* ================= the bar and the list ================= */
    let bar = null, list = null, body = null, msg = null, file = null;
    const btn = (k, t, o) => `<button type="button" class="btn${o && o.on ? ' primary' : ''}" data-w="${k}"${o && o.no ? ' disabled' : ''}${o && o.tip ? ` title="${o.tip}"` : ''}>${t}</button>`, icb = (k, i, t, no) => `<button type="button" class="wt-x" data-w="${k}" title="${t}" aria-label="${t}"${no ? ' disabled' : ''}>${ico(i)}</button>`;
    function tell(t, f) { if (!msg) return; msg.textContent = t || ''; if (t && f) { msg.append(' '); const b = el(msg, 'button', '', f[0]); b.type = 'button'; b.onclick = f[1]; } if (t && !listOn && bar) { const b = bar.querySelector('b'); b.textContent = t; clearTimeout(tell.t); tell.t = setTimeout(() => bar && paintBar(), 3500); } }
    function paintBar() { if (!bar) return; const n = tour().stops.length; bar.innerHTML = `<b role="status">Class tour</b>${btn('save', 'Save this stop', { on: !n, tip: 'Keep this view as a stop of the tour' })}${btn('present', 'Present', { on: !!n, no: !n, tip: 'Show the stops one after the other' })}${btn('list', listOn ? 'Hide the list' : `Stops (${n})`)}${icb('close', 'x', 'Close the class tour')}`; }
    function shown(v) { listOn = v; if (!list) return; list.hidden = !v; wo.classList.toggle('wt-open', v && !on); paint(); }
    function paint() {
      if (!list) return; paintBar(); if (!listOn) return; const T = tour(), hold = body.scrollTop, away = ctx.lent && ctx.lent.tour;
      const f = document.activeElement, fk = f && body.contains(f) ? f.dataset.w || f.dataset.i : null;
      body.innerHTML = `<label>Tour<select class="wt-in" data-w="pick">${all().map(q => `<option value="${esc(q.id)}"${q.id === cur ? ' selected' : ''}>${esc(q.t.name)}${q.id === 'ex' ? ' (example)' : q.id === 'lk' ? ' (from the link)' : ''}</option>`).join('')}</select></label>
<label>Name<input class="wt-in" data-i="name" maxlength="${MAX.name}" value="${esc(T.name)}"></label>
${T.stops.length ? `<ol class="wt-stops">${T.stops.map((s, i) => `<li class="${i === sel ? 'on' : ''}"><button type="button" class="wt-go" data-w="go" data-n="${i}" aria-expanded="${i === sel}"><i>${i + 1}</i><span>${esc(s.title || placeName(s.view, netOf(s)))}<small>${facts(s)}</small></span></button>${i === sel ? `<div class="wt-ed"><label>Title<input class="wt-in" data-i="title" maxlength="${MAX.title}" value="${esc(s.title)}" placeholder="${esc(placeName(s.view, netOf(s)))}"></label><label>Note for the class<textarea class="wt-in" data-i="note" maxlength="${MAX.note}" placeholder="What should they see here? A question works well.">${esc(s.note)}</textarea></label><div class="wt-row">${icb('up', 'up', 'Move up', i === 0)}${icb('down', 'down', 'Move down', i === T.stops.length - 1)}${icb('del', 'bin', 'Delete this stop')}${btn('take', 'Use this view', { tip: 'Replace the place of this stop by the view you have now' })}</div></div>` : ''}</li>`).join('')}</ol>` : '<p>No stops yet. Go to a place in the world, any layer, neuron or mode, and press <b>Save this stop</b>.</p>'}
${away || home ? '<p class="wt-dim">You see the network of this tour. Yours is kept. <button type="button" class="wt-lk" data-w="back">Back to mine</button></p>' : ''}
<hr><div class="wt-row">${btn('new', 'New tour')}${isMine() ? btn('drop', 'Delete tour') : ''}</div><div class="wt-row">${btn('export', 'Export', { tip: 'Save this tour as a file' })}${btn('import', 'Import', { tip: 'Open a tour from a file' })}${btn('link', 'Copy link', { no: !T.stops.length, tip: 'A link that opens this tour' })}</div>${keeps ? '' : '<p class="wt-dim">This browser does not keep your tours. Export them before you leave.</p>'}`;
      body.scrollTop = hold; if (fk) { const b = body.querySelector(`[data-w="${fk}"]:not(:disabled),[data-i="${fk}"]`); if (b) b.focus({ preventScroll: true }); }
    }
    const roomy = () => wo.clientWidth > 760 && wo.clientHeight > 500;
    function saveStop() {
      if (ctx.cinema) ctx.setCinema(false); if (tour().stops.length >= MAX.stops && isMine()) { tell(`A tour can have ${MAX.stops} stops.`); return; } const v = here(), n = now3();
      if (!isMine() && cur === 'ex') { if (!add({ v: 1, app: 'world-tour', name: 'My class tour', net: n, stops: [] })) return; }   // the first own stop starts an own tour
      if (!edit(T => { if (!T.stops.length) T.net = n; const s = { title: '', note: '', view: v }; if (!same(n, T.net)) s.net = n; const at = sel >= 0 && sel < T.stops.length ? sel + 1 : T.stops.length; T.stops.splice(at, 0, s); sel = at; })) return;
      undo = null; ctx.snd.note(7, 0.06); if (roomy()) { shown(true); const f = body.querySelector('[data-i="title"]'); if (f) { f.focus({ preventScroll: true }); f.closest('li').scrollIntoView({ block: 'nearest' }); } } else paint(); tell(`Saved as stop ${sel + 1}.`);
    }
    async function copyLink() {
      let c; try { c = await pack(tour()); } catch (e) { tell('The link could not be made. Use Export instead.'); return; } if (c.length > MAX.link) { tell(`This tour is too long for a link (${c.length.toLocaleString('en-US')} characters, ${MAX.link.toLocaleString('en-US')} fit). Use Export and share the file.`); return; }
      const u = `${location.origin}${location.pathname}#play-world?ct=${c}`; try { await navigator.clipboard.writeText(u); tell('Link copied. It opens this tour, with your notes, for everyone who has it.'); } catch (e) { tell('Copy this link:'); const i = el(msg, 'input', 'wt-in'); i.readOnly = true; i.value = u; i.select(); }
    }
    function saveFile() { const T = tour(), a = document.createElement('a'), u = URL.createObjectURL(new Blob([JSON.stringify(T, null, 1)], { type: 'application/json' })); a.href = u; a.download = (T.name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'class-tour') + '.json'; a.click(); setTimeout(() => URL.revokeObjectURL(u), 5000); tell('Saved as a file. Import opens it again on any computer.'); }
    async function readFile(f) { if (!f) return; try { if (f.size > MAX.file) bad('it is too large'); let o; try { o = JSON.parse(await f.text()); } catch (e) { bad('it is not a class tour'); } const t = clean(o); if (add(t)) { paint(); tell(`Opened: ${t.name}, ${t.stops.length} ${t.stops.length === 1 ? 'stop' : 'stops'}.`); } } catch (e) { tell(`This file could not be opened: ${e.message}.`); } }
    const act = {
      save: saveStop, present: () => present(sel >= 0 && listOn ? sel : 0), list: () => shown(!listOn), fold: () => { shown(false); bar.querySelector('[data-w="list"]').focus({ preventScroll: true }); }, close: () => ctx.closeTool(), back: () => giveBack().then(() => { ctx.say(); paint(); }),
      go(b) { const i = +b.dataset.n; if (i === sel) { sel = -1; paint(); return; } sel = i; paint(); visit(tour().stops[i]); },
      up: () => { const i = sel; edit(T => { T.stops.splice(i - 1, 0, T.stops.splice(i, 1)[0]); sel = i - 1; }); paint(); }, down: () => { const i = sel; edit(T => { T.stops.splice(i + 1, 0, T.stops.splice(i, 1)[0]); sel = i + 1; }); paint(); },
      take: () => { const i = sel, v = here(), n = now3(), old = clone(tour().stops[i]); if (!edit(T => { const s = T.stops[i]; s.view = v; delete s.net; if (!same(n, T.net)) s.net = n; })) return; const id = cur; paint(); tell('This stop now shows the view you have.', ['Undo', () => { const q = mine.find(k => k.id === id); if (q && q.t.stops[i]) { q.t.stops[i].view = old.view; delete q.t.stops[i].net; if (old.net) q.t.stops[i].net = old.net; keep(); } paint(); tell(''); }]); },
      del: () => { const i = sel; let s; if (!edit(T => { s = T.stops.splice(i, 1)[0]; })) return; const id = cur; sel = -1; paint(); tell(`Deleted stop ${i + 1}.`, ['Undo', () => { const q = mine.find(k => k.id === id); if (q && q.t.stops.length < MAX.stops) { q.t.stops.splice(Math.min(i, q.t.stops.length), 0, s); cur = id; sel = Math.min(i, q.t.stops.length - 1); keep(); } paint(); tell(''); }]); },
      new: () => { if (add({ v: 1, app: 'world-tour', name: 'New class tour', net: now3(), stops: [] })) { paint(); tell('A new, empty tour.'); const f = body.querySelector('[data-i="name"]'); f.focus(); f.select(); } },
      drop: () => { const q = item(), i = mine.indexOf(q); if (i < 0) return; mine.splice(i, 1); cur = mine.length ? mine[Math.max(0, i - 1)].id : 'ex'; sel = -1; keep(); paint(); tell(`Deleted the tour “${q.t.name}”.`, ['Undo', () => { mine.splice(Math.min(i, mine.length), 0, q); cur = q.id; keep(); paint(); tell(''); }]); },
      export: saveFile, import: () => file.click(), link: copyLink
    };
    function build() {
      css(); bar = el(wo, 'div', 'wt-bar wo-p'); bar.setAttribute('role', 'group'); bar.setAttribute('aria-label', 'Class tour'); list = el(wo, 'aside', 'wt-list wo-p'); list.setAttribute('aria-label', 'Stops of the class tour'); list.hidden = true;
      list.innerHTML = `<div class="wt-h"><h3>Class tour</h3>${icb('fold', 'fold', 'Hide the list')}</div><div class="wt-b"></div>`; msg = document.createElement('p'); msg.className = 'wt-msg'; msg.setAttribute('role', 'status'); msg.style.margin = '6px 14px 4px'; body = list.querySelector('.wt-b'); body.before(msg);
      file = el(list, 'input'); file.type = 'file'; file.accept = '.json,application/json'; file.hidden = true; file.addEventListener('change', () => { readFile(file.files[0]); file.value = ''; });
      const click = e => { const b = e.target.closest('button[data-w]'); if (b && act[b.dataset.w]) { if (!['save', 'take', 'del', 'drop', 'new', 'import', 'export', 'link'].includes(b.dataset.w)) tell(''); act[b.dataset.w](b); } }; bar.addEventListener('click', click); list.addEventListener('click', click);
      list.addEventListener('change', e => { if (e.target.dataset.w === 'pick') { cur = e.target.value; sel = -1; if (isMine()) keep(); tell(''); paint(); } });
      list.addEventListener('input', e => {
        const k = e.target.dataset.i; if (!k) return; const v = text(e.target.value, MAX[k]), was = cur; if (!edit(T => { if (k === 'name') T.name = v || 'Class tour'; else if (T.stops[sel]) T.stops[sel][k] = v; })) return;
        if (cur !== was) { const p = e.target.selectionStart; paint(); const f = body.querySelector(`[data-i="${k}"]`); f.focus({ preventScroll: true }); try { f.setSelectionRange(p, p); } catch (x) { /* no caret there */ } return; }
        if (k === 'name') { const o = body.querySelector(`select option[value="${cur}"]`); if (o) o.textContent = tour().name; } if (k === 'title') { const q = body.querySelector('li.on .wt-go span'); q.firstChild.textContent = v || placeName(tour().stops[sel].view, netOf(tour().stops[sel])); }
      });
      [bar, list].forEach(p => p.addEventListener('keydown', e => { if (e.key === 'Escape') { e.preventDefault(); if (p === list) act.fold(); else ctx.cv.focus({ preventScroll: true }); } e.stopPropagation(); }));   // letters typed here are no commands of the page
    }
    const onStore = e => { if (e.key !== KEY || on || saveT || (list && list.contains(document.activeElement))) return; load(); sel = -1; paint(); }, onHide = () => flush();   // another tab changed the tours

    let used = false;
    load();
    return {
      start() {
        open = true; build(); document.addEventListener('keydown', onKey, true); ctx.capEl.addEventListener('click', onCap, true); addEventListener('storage', onStore); addEventListener('pagehide', onHide);
        const c = ctx.params.ct; if (c && !used) { used = true; paint(); unpack(c).then(clean).then(t => { if (!open) return; lk = { id: 'lk', t, fresh: true }; cur = 'lk'; paint(); ctx.say(); }).catch(e => { if (open) { shown(roomy()); tell(`The tour in this link could not be opened${/^[a-z ]+$/i.test(e.message) && e.message.length < 60 ? ': ' + e.message : ''}. Ask for the link or the file again.`); } }); return; }
        shown(roomy());
      },
      stop(gone) {
        end(true); open = false; want = null; flush(); clearTimeout(tell.t); document.removeEventListener('keydown', onKey, true); ctx.capEl.removeEventListener('click', onCap, true); removeEventListener('storage', onStore); removeEventListener('pagehide', onHide); [bar, list].forEach(n => n && n.remove()); bar = list = body = msg = file = null; listOn = false; wo.classList.remove('wt-open', 'wt-pres', 'wt-long');
        if (!gone) giveBack();
      },
      say, frame() { if (on && !ctx.cinema && !wo.classList.contains('noui')) wo.classList.add('noui'); },
      _t: { clean, pack, unpack, here, present, goto, end, giveBack, get mine() { return mine; }, get cur() { return tour(); }, get on() { return on; }, get going() { return going; }, EX, MAX }
    };
  };
})();
