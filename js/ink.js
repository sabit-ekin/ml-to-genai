/* Ink: draw, highlight and erase on top of lecture units.
   Each unit (section) gets its own transparent canvas. Strokes are stored per
   mode ("notes" / "slides") and per unit, in coordinates normalized by the unit's
   width, so they stay attached to the content when the window resizes.
   Colors are stored as CSS token names, so ink follows light/dark theme.
   Shapes (instructor, Dec 2026): holding the pen still at the end of a stroke turns a drawn line, arc, arrow, square,
   triangle, circle… into a clean one (js/ink-shapes.js). Moving on before lifting resizes and turns it; afterwards it has
   handles. A shape is a stroke that also has `sh`, its geometry; `pts` then holds its outline. */
(function () {
  'use strict';
  const KEY = 'lecture-ink-v1';
  const state = {
    tool: null,          // null | 'pen' | 'pencil' | 'hl' | 'eraser' | 'laser'
    write: 'pen',        // the one used last of the two that write, the pen and the pencil (instructor, Dec 2026: pick either)
    // the last color and thickness of each, kept in this browser; width = CSS px at the current unit width
    // er: the eraser takes away the part of a stroke it passes over ('part') or the whole stroke ('whole'); width = its diameter
    style: { pen: { color: '--ink-maroon', width: 2.5 }, pencil: { color: '--ink-graphite', width: 2.5 }, hl: { color: '--ink-hl', width: 18 }, er: { mode: 'part', width: 24 } },
    store: {},           // "mode:unitId" -> [stroke]
    undo: [],
    layers: [],          // { unit, canvas, ctx }
    mode: () => 'notes',
    onChange: () => {},
    onFlip: () => {}     // a double-tap with a stylus switched to the eraser or back
  };
  const STYLE_KEY = 'lecture-ink-style-v1';
  try {
    const v = JSON.parse(localStorage.getItem(STYLE_KEY) || '{}') || {};
    for (const t of ['pen', 'pencil', 'hl']) if (v[t] && /^--ink-[a-z-]+$/.test(v[t].color) && v[t].width > 0 && v[t].width < 100) state.style[t] = { color: v[t].color, width: v[t].width, dash: t !== 'hl' && /^(dash|dot)$/.test(v[t].dash) ? v[t].dash : '' };
    if (v.write === 'pencil') state.write = 'pencil';
    if (v.er && v.er.width >= 4 && v.er.width <= 100) state.style.er = { mode: v.er.mode === 'whole' ? 'whole' : 'part', width: v.er.width };
  } catch (e) { /* storage unavailable */ }
  const saveStyle = () => { try { localStorage.setItem(STYLE_KEY, JSON.stringify(Object.assign({ write: state.write }, state.style))); } catch (e) { /* storage unavailable */ } };

  try { state.store = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) { state.store = {}; }
  const saveNow = () => { clearTimeout(saveT); saveT = 0; try { localStorage.setItem(KEY, JSON.stringify(state.store)); } catch (e) { /* storage unavailable */ } };
  // Writing all the ink to storage takes time once there is a lot of it, so it waits for a pause
  // in the writing: a save between two quick strokes would delay the next pen-down.
  let saveT = 0;
  const save = () => { clearTimeout(saveT); saveT = setTimeout(saveNow, 600); };
  window.addEventListener('pagehide', () => { if (saveT) saveNow(); });
  document.addEventListener('visibilitychange', () => { if (document.hidden && saveT) saveNow(); });
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim() || '#500000';
  const keyOf = unit => state.mode() + ':' + unit.dataset.id;
  const strokes = unit => (state.store[keyOf(unit)] = state.store[keyOf(unit)] || []);

  // One stroke at a time across all layers. On a tablet the hand resting on the screen
  // sends its own touch pointers; they must not start, replace or extend the stylus stroke.
  const PEN_KEY = 'lecture-ink-pen';
  let penSeen = false;
  try { penSeen = sessionStorage.getItem(PEN_KEY) === '1'; } catch (e) { /* storage unavailable */ }
  let active = null;   // { L, id, type, cur }
  function dropActive() {   // discard the stroke under way without saving it
    const L = active && active.L, c = active && active.cur;
    active = null; ring(null);
    if (c && c.joined) strokes(L.unit).splice(c.joined.i, 0, c.joined.s);
    if (c && c.edit) Object.assign(c.s, c.before);
    if (L) redraw(L);
  }

  /* ---------- shapes ---------- */
  const SH = window.InkShapes;
  const HOLD = 450, STILL = 4;   // ms the pen has to rest, and how far (px) it may tremble meanwhile
  const r5 = v => Math.round(v * 1e5) / 1e5;
  const outline = sh => SH.path(sh).map(p => [r5(p[0]), r5(p[1])]);
  const setShape = (s, sh) => { s.sh = sh; s.pts = outline(sh); };
  let sel = null;   // the shape with handles: { L, key, s }
  const selOn = L => (sel && sel.L === L && sel.key === keyOf(L.unit) ? sel.s : null);
  function select(L, s) {
    const old = sel;
    sel = s ? { L, key: keyOf(L.unit), s } : null;
    if (old) old.L.canvas.style.cursor = '';
    if (old && old.L !== L) redraw(old.L);
  }
  const handlesOf = (L, s) => SH.handles(SH.scale(s.sh, L.w), 26, [-(L.l || 0), -(L.t || 0), L.w + (L.r || 0), L.h + (L.b || 0)]);
  function cursorAt(L, h) {   // what the mouse shows over a handle; a corner's arrows follow how the shape is turned
    if (!h) return '';
    if (h.id === 'move') return 'move';
    if (h.id === 'turn' || selOn(L).sh.a) return 'grab';
    const hs = handlesOf(L, selOn(L)), o = hs[(h.id + 2) % 4], a = Math.atan2(h.y - o.y, h.x - o.x) * 180 / Math.PI;
    return ['ew-resize', 'nwse-resize', 'ns-resize', 'nesw-resize'][Math.round((a + 360) / 45) % 4];
  }
  function handleAt(L, x, y, r) {   // the nearest handle within r px of a point given in px
    const s = selOn(L); if (!s) return null;
    let best = null;
    handlesOf(L, s).forEach(h => { const d = Math.hypot(h.x - x, h.y - y); if (d <= r && (!best || d < best.d)) best = { d, h }; });
    return best && best.h;
  }
  function drawHandles(L, s) {
    const c = L.ctx, hs = handlesOf(L, s), blue = css('--p-blue'), paper = css('--surface');
    c.save();
    c.strokeStyle = blue; c.fillStyle = paper; c.lineWidth = 1; c.lineCap = 'round';
    if (!s.sh.a) {
      c.setLineDash([4, 4]); c.beginPath();
      hs.slice(0, 4).forEach((h, i) => (i ? c.lineTo(h.x, h.y) : c.moveTo(h.x, h.y)));
      c.closePath(); c.stroke(); c.setLineDash([]);
    }
    c.lineWidth = 2;
    hs.forEach(h => {
      const move = h.id === 'move', x = h.x, y = h.y;
      c.beginPath(); c.arc(x, y, move || h.id === 'turn' ? 10 : 5.5, 0, 7); c.fill(); c.stroke();
      if (h.id === 'turn') {   // an arrow going round
        c.lineWidth = 1.5; c.beginPath(); c.arc(x, y, 5, -0.9, 3.9);
        const tx = x + 5 * Math.cos(-0.9), ty = y + 5 * Math.sin(-0.9);
        c.moveTo(tx - 4, ty + 0.6); c.lineTo(tx, ty); c.lineTo(tx + 0.6, ty - 4);
        c.stroke(); c.lineWidth = 2;
      }
      if (!move) return;
      c.lineWidth = 1.5; c.beginPath();   // a cross of four small arrows
      [[1, 0], [-1, 0], [0, 1], [0, -1]].forEach(([a, b]) => {
        c.moveTo(x, y); c.lineTo(x + a * 6, y + b * 6);
        c.moveTo(x + a * 4 + b * 2, y + b * 4 + a * 2); c.lineTo(x + a * 6, y + b * 6); c.lineTo(x + a * 4 - b * 2, y + b * 4 - a * 2);
      });
      c.stroke(); c.lineWidth = 2;
    });
    c.restore();
  }
  // The shape a tap at (x, y), in unit widths, touches: the topmost whose outline is within a few px.
  function shapeAt(L, x, y) {
    return strokes(L.unit).slice().reverse().find(s => s.sh && s.pts.some((p, k) => k && segDist(x, y, s.pts[k - 1], p) < 8 / L.w + s.w / 2)) || null;
  }

  // How far strokes reach, in unit widths: [left, top, right, bottom]; at least the unit's own width.
  function reach(list) {
    const b = [0, 0, 1, 0];
    list.forEach(s => s.pts.forEach(p => {
      b[0] = Math.min(b[0], p[0] - s.w); b[1] = Math.min(b[1], p[1] - s.w); b[2] = Math.max(b[2], p[0] + s.w); b[3] = Math.max(b[3], p[1] + s.w);
    }));
    return b;
  }
  const underWay = L => (active && active.L === L && active.cur && active.cur.pts ? active.cur : null);
  // In the notes a layer reaches past its unit (L.l, L.t, L.r, L.b px): to both edges of the page, so the margins can be written
  // on, and up or down as far as its strokes go, so one that crosses into the next subsection is not cut. Coordinates stay
  // relative to the unit, so they may be below 0 or above 1. On a slide the layer is the slide.
  function edges(L, list) {
    const root = document.documentElement;
    L.l = L.t = L.r = L.b = 0;
    if (root.classList.contains('slides')) return;
    const [x0, y0, x1, y1] = reach(list), u = L.unit.getBoundingClientRect(), slack = underWay(L) ? 300 : 40;
    if (root.classList.contains('printing')) { L.l = Math.ceil(-x0 * L.w); L.r = Math.ceil((x1 - 1) * L.w); }
    else { L.l = Math.max(0, Math.floor(u.left)); L.r = Math.max(0, Math.floor(root.clientWidth - u.right)); }
    // no further than the page itself, which must not get longer
    if (y0 < 0) L.t = Math.max(0, Math.min(Math.ceil(-y0 * L.w) + slack, Math.floor(u.top + scrollY)));
    if (y1 * L.w > L.h) L.b = Math.max(0, Math.min(Math.ceil(y1 * L.w - L.h) + slack, Math.floor(root.scrollHeight - u.bottom - scrollY)));
  }
  function sizeLayer(L) {
    const w = L.unit.offsetWidth, h = L.unit.offsetHeight, list = strokes(L.unit), cv = L.canvas;
    if (!w || !h) return false;
    L.w = w; L.h = h;
    const live = underWay(L);
    edges(L, live ? list.concat([live]) : list);
    const W = L.l + w + L.r, H = L.t + h + L.b;
    cv.style.left = -L.l + 'px'; cv.style.top = -L.t + 'px'; cv.style.width = W + 'px'; cv.style.height = H + 'px';
    // An iPad has little memory for canvases, and one over 16.7 million pixels stays blank there: a layer without ink holds
    // no picture, and a very large one is a little less sharp.
    const dpr = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(16e6 / (W * H))), empty = !list.length && !(active && active.L === L);
    const pw = empty ? 0 : Math.floor(W * dpr), ph = empty ? 0 : Math.floor(H * dpr);
    if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
    L.ctx.setTransform(dpr, 0, 0, dpr, L.l * dpr, L.t * dpr);
    return true;
  }
  const wipe = L => L.ctx.clearRect(-L.l, -L.t, L.l + L.w + L.r, L.t + L.h + L.b);
  // Where an event is on a layer, in unit widths.
  function at(L, e) {
    const r = L.canvas.getBoundingClientRect(), k = (L.l + L.w + L.r) / r.width;
    return [((e.clientX - r.left) * k - L.l) / L.w, ((e.clientY - r.top) * k - L.t) / L.w];
  }
  // The other layers on show in the notes, whose strokes may reach into this one.
  const others = L => (document.documentElement.classList.contains('slides') ? [] : state.layers.filter(M => M !== L && M.w && M.unit.offsetWidth && strokes(M.unit).length));

  // A stroke is a list of points [x, y] or, from a stylus, [x, y, pressure]. It is drawn as a chain of
  // pieces: a straight start, quadratic curves through each point (from midpoint to midpoint), a straight
  // end. With pressure each piece gets its own width, so Pencil writing thickens and thins like ink.
  const widthAt = q => (q == null ? 1 : Math.min(1.9, Math.max(0.6, 0.55 + 1.5 * q)));
  /* The pencil: its color comes through a paper grain, small holes in the line. Pressing harder fills more of them (and widens
     the line a little), as graphite does. A spot of the grain is either painted or not, never half, and a harder press keeps
     every spot of a lighter one: so the pieces of a stroke, which overlap, do not get darker where they meet, and the line
     looks the same while it is drawn and afterwards. The grain belongs to the page, so erasing part of a stroke does not move it. */
  const FILL = [0.6, 0.67, 0.74, 0.81, 0.88, 0.95], TILE = 96;   // share of the paper covered at each level; size of the grain's tile in px
  const leadLevel = q => (q == null ? 3 : Math.min(5, Math.max(0, Math.round(q * 7.5 - 0.5))));
  const leadWidth = q => (q == null ? 1 : Math.min(1.4, 0.75 + 0.6 * q));
  const noise = {}, grains = new Map();
  function noiseAt(k) {   // the paper's height at each device pixel of the tile (k px per CSS px), as ranks from 0 to 1
    if (noise[k]) return noise[k];
    const n = Math.round(TILE * k), v = new Float32Array(n * n);
    let seed = 689;
    const rnd = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    for (const [m, amp] of [[TILE * 2, 0.8], [TILE, 0.55], [TILE / 3, 0.16]]) {   // bumps of half a px, 1 px and, faintly, 3 px; all repeat with the tile
      const g = Float32Array.from({ length: m * m }, rnd);
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        const u = x * m / n, w = y * m / n, i = Math.floor(u), j = Math.floor(w), a = u - i, b = w - j, i1 = (i + 1) % m, j1 = (j + 1) % m;
        v[y * n + x] += amp * ((g[j * m + i] * (1 - a) + g[j * m + i1] * a) * (1 - b) + (g[j1 * m + i] * (1 - a) + g[j1 * m + i1] * a) * b);
      }
    }
    const order = Float32Array.from(v).sort();
    return (noise[k] = { n, v, cutAt: FILL.map(f => order[Math.min(order.length - 1, Math.floor(f * order.length))]) });
  }
  function grain(ctx, color, level) {
    const at = ctx.getTransform().a, k = at > 1.5 ? 2 : 1, rgb = css(color), key = `${rgb}|${at}|${level}`;
    let pat = grains.get(key);
    if (pat) return pat;
    const { n, v, cutAt } = noiseAt(k), cv = document.createElement('canvas');   // a canvas of its own for each: Safari mixes up shared ones
    cv.width = cv.height = n;
    const c = cv.getContext('2d');
    c.fillStyle = rgb; c.fillRect(0, 0, n, n);
    const im = c.getImageData(0, 0, n, n);
    for (let i = 0; i < v.length; i++) im.data[i * 4 + 3] = v[i] <= cutAt[level] ? 255 : 0;
    c.putImageData(im, 0, 0);
    pat = ctx.createPattern(cv, 'repeat');
    if (!pat) return rgb;
    pat.setTransform(new DOMMatrix([1 / at, 0, 0, 1 / at, 0, 0]));   // one pixel of the tile on one pixel of the screen
    if (grains.size > 80) grains.clear();
    grains.set(key, pat);
    return pat;
  }
  const paintOf = (ctx, s, q) => (s.tool === 'pencil' ? grain(ctx, s.color, leadLevel(q)) : css(s.color));
  const factor = (s, q) => (s.tool === 'pencil' ? leadWidth(q) : widthAt(q));
  const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  function piece(p, i) {   // piece i of a stroke with n > 1 points: [from, control|null, to, pressure]
    const n = p.length;
    if (i === 0) return [p[0], null, n > 2 ? mid(p[0], p[1]) : p[1], p[0][2]];
    if (i >= n - 1) return [mid(p[n - 2], p[n - 1]), null, p[n - 1], p[n - 1][2]];
    return [mid(p[i - 1], p[i]), p[i], mid(p[i], p[i + 1]), p[i][2]];
  }
  // A pencil's pieces, sorted into one path for each width and darkness (`run`). Safari needs about ten times as long to paint
  // a line through a grain as a plain one, however short it is, so a page of pencil writing is painted as a few long paths.
  function sortPieces(run, s, W, from, to) {
    const base = s.w * W;
    let last = null;
    for (let i = from; i < to; i++) {
      const [a, c, b, q] = piece(s.pts, i), lw = Math.round(base * leadWidth(q) * 4) / 4, g = leadLevel(q), key = lw + '|' + g;
      let r = run.get(key);
      if (!r) run.set(key, r = { path: new Path2D(), lw, g });
      if (r !== last) r.path.moveTo(a[0] * W, a[1] * W);
      last = r;
      if (c) r.path.quadraticCurveTo(c[0] * W, c[1] * W, b[0] * W, b[1] * W);
      else r.path.lineTo(b[0] * W, b[1] * W);
    }
  }
  function paintRun(ctx, run, color) {
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    run.forEach(r => { ctx.lineWidth = r.lw; ctx.strokeStyle = grain(ctx, color, r.g); ctx.stroke(r.path); });
  }
  // Pieces from..to-1, batched into one path while the width stays the same.
  function drawPieces(ctx, s, W, from, to) {
    if (s.tool === 'pencil') { const run = new Map(); sortPieces(run, s, W, from, to); paintRun(ctx, run, s.color); return; }
    const p = s.pts, base = s.w * W;
    let curW = -1, open = false;
    for (let i = from; i < to; i++) {
      const [a, c, b, q] = piece(p, i);
      const lw = Math.round(base * widthAt(q) * 4) / 4;
      if (lw !== curW) {
        if (open) ctx.stroke();
        ctx.lineWidth = curW = lw;
        ctx.beginPath(); ctx.moveTo(a[0] * W, a[1] * W); open = true;
      }
      if (c) ctx.quadraticCurveTo(c[0] * W, c[1] * W, b[0] * W, b[1] * W);
      else ctx.lineTo(b[0] * W, b[1] * W);
    }
    if (open) ctx.stroke();
  }
  // Drawn as one path of one width: a highlighter, whose overlapping pieces would darken, and a dashed or dotted line, whose
  // pattern would start again at each piece. The pattern grows with the line; round ends fill part of each gap.
  const onePath = s => s.tool === 'hl' || !!s.dash;
  function setDash(ctx, s, W) {
    const w = s.w * W, k = 0.005 * W;
    ctx.setLineDash(s.dash === 'dash' ? [1.6 * w + k, 2.4 * w + k] : s.dash === 'dot' ? [0.01, 1.6 * w + 0.7 * k] : []);
    ctx.lineDashOffset = (s.off || 0) * W;
  }
  const pieceCount = p => (p.length < 2 ? 0 : p.length === 2 ? 1 : p.length);
  function drawStroke(ctx, s, W) {
    const p = s.pts;
    if (!p.length) return;
    ctx.save();
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.strokeStyle = paintOf(ctx, s, p.length === 1 ? p[0][2] : null);
    if (s.tool === 'hl') ctx.globalAlpha = 0.35;
    if (s.sh || s.poly) {   // straight sides and sharp corners, one width
      ctx.lineWidth = s.w * W;
      const line = q => { ctx.beginPath(); q.forEach((v, i) => (i ? ctx.lineTo(v[0] * W, v[1] * W) : ctx.moveTo(v[0] * W, v[1] * W))); ctx.stroke(); };
      if (s.dash && s.sh && s.sh.h) { line(p.slice(-3)); setDash(ctx, s, W); line(p.slice(0, -3)); }   // the head of an arrow stays solid
      else { setDash(ctx, s, W); line(p); }
    } else if (p.length === 1) {
      ctx.lineWidth = s.w * W * factor(s, p[0][2]);
      ctx.beginPath(); ctx.moveTo(p[0][0] * W, p[0][1] * W); ctx.lineTo(p[0][0] * W + 0.1, p[0][1] * W); ctx.stroke();
    } else if (onePath(s)) {
      ctx.lineWidth = s.w * W; setDash(ctx, s, W);
      ctx.beginPath(); ctx.moveTo(p[0][0] * W, p[0][1] * W);
      for (let i = 0; i < pieceCount(p); i++) { const [, c, b] = piece(p, i); if (c) ctx.quadraticCurveTo(c[0] * W, c[1] * W, b[0] * W, b[1] * W); else ctx.lineTo(b[0] * W, b[1] * W); }
      ctx.stroke();
    } else drawPieces(ctx, s, W, 0, pieceCount(p));
    ctx.restore();
  }
  // All the strokes of a layer, in the order they were drawn; freehand pencil strokes of one color that follow each other go together.
  function drawAll(ctx, list, W) {
    let run = null, color = '';
    const flush = () => { if (run) { ctx.save(); paintRun(ctx, run, color); ctx.restore(); } run = null; };
    list.forEach(s => {
      const free = s.tool === 'pencil' && !s.sh && !s.poly && !s.dash && s.pts.length > 1;
      if (run && (!free || s.color !== color)) flush();
      if (!free) { drawStroke(ctx, s, W); return; }
      run = run || new Map(); color = s.color;
      sortPieces(run, s, W, 0, pieceCount(s.pts));
    });
    flush();
  }

  function redraw(L) {
    if (!sizeLayer(L)) return;
    wipe(L);
    drawAll(L.ctx, strokes(L.unit), L.w);
    const s = selOn(L);
    if (s) drawHandles(L, s);
  }
  const redrawAll = () => {
    state.layers = state.layers.filter(L => L.unit.isConnected);
    // no handles left behind on another slide, in the other view or on paper
    if (sel && (!sel.L.unit.offsetWidth || !selOn(sel.L) || document.documentElement.classList.contains('printing'))) select(sel.L, null);
    state.layers.forEach(redraw);
  };

  // distance from point to segment, all normalized
  function segDist(px, py, a, b) {
    const dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy;
    let t = l2 ? ((px - a[0]) * dx + (py - a[1]) * dy) / l2 : 0;
    t = Math.max(0, Math.min(1, t));
    return Math.hypot(px - (a[0] + t * dx), py - (a[1] + t * dy));
  }
  const lerp = (a, b, t) => {
    const p = [r5(a[0] + (b[0] - a[0]) * t), r5(a[1] + (b[1] - a[1]) * t)];
    if (a.length > 2 && b.length > 2) p.push(Math.round((a[2] + (b[2] - a[2]) * t) * 100) / 100);
    return p;
  };
  // What is left of a stroke outside a circle: a list of strokes. A piece of a shape keeps its sharp corners (`poly`) but is
  // no longer a shape with handles; a dashed piece keeps its dashes where they were (`off`: how far into the line it starts).
  function cut(s, x, y, r, least) {
    const p = s.pts, runs = [], solid = !!(s.dash && s.sh && s.sh.h), neck = p.length - 3;
    let run = null, len = s.off || 0;
    const start = (q, at) => { run = { pts: [q], off: at, head: solid && at >= headAt }; };
    const stop = () => { if (run) runs.push(run); run = null; };
    let headAt = Infinity;
    if (solid) { headAt = len; for (let k = 1; k <= neck; k++) headAt += Math.hypot(p[k][0] - p[k - 1][0], p[k][1] - p[k - 1][1]); }
    if (Math.hypot(p[0][0] - x, p[0][1] - y) >= r) start(p[0], len);
    for (let k = 1; k < p.length; k++) {
      const a = p[k - 1], b = p[k], dx = b[0] - a[0], dy = b[1] - a[1], fx = a[0] - x, fy = a[1] - y, d = Math.hypot(dx, dy);
      if (solid && k === neck) stop();   // the solid head of a dashed arrow becomes a piece of its own
      const B = (fx * dx + fy * dy) / (d * d || 1), D = B * B - (fx * fx + fy * fy - r * r) / (d * d || 1), t0 = -B - Math.sqrt(D), t1 = -B + Math.sqrt(D);
      if (solid && k === neck) { /* the line from the shaft to the barb is not drawn */ }
      else if (!d || !(D > 0) || t0 >= 1 || t1 <= 0) { if (run) run.pts.push(b); }
      else {
        if (t0 > 0 && run) run.pts.push(lerp(a, b, t0));
        stop();
        if (t1 < 1) { start(lerp(a, b, t1), len + d * t1); run.pts.push(b); }
      }
      len += d;
      if (solid && k === neck && Math.hypot(b[0] - x, b[1] - y) >= r) start(b, len);
    }
    stop();
    // a closed shape starts and ends at the same corner: one piece runs through it
    if (s.sh && !s.sh.a && !s.dash && runs.length > 1 && runs[0].pts[0] === p[0] && runs[runs.length - 1].pts.slice(-1)[0] === p[p.length - 1]) {
      const z = runs.pop(); runs[0] = { pts: z.pts.concat(runs[0].pts.slice(1)), off: 0 };
    }
    const size = q => q.reduce((n, v, i) => n + (i ? Math.hypot(v[0] - q[i - 1][0], v[1] - q[i - 1][1]) : 0), 0);
    return runs.filter(q => size(q.pts) > least).map(q => {
      const o = { tool: s.tool, color: s.color, w: s.w, pts: q.pts };
      if (s.sh || s.poly) o.poly = 1;
      if (s.dash && !q.head) { o.dash = s.dash; o.off = r5(q.off); }
      return o;
    });
  }
  // Erase at one spot, in unit widths. The first change of a drag keeps a copy of the unit's list, so one undo brings all of it back.
  function eraseAt(L, x, y, job) {
    const { mode, width } = state.style.er, list = strokes(L.unit), key = keyOf(L.unit), eps = 0.25 / L.w, next = [];
    let changed = false;
    list.forEach(s => {
      const p = s.pts, r = width / 2 / L.w + s.w / 2;   // the ends left over are round, so the ink itself stops at the eraser's edge
      let hit = p.length === 1 && Math.hypot(x - p[0][0], y - p[0][1]) < r - eps;
      for (let k = 1; !hit && k < p.length; k++) hit = segDist(x, y, p[k - 1], p[k]) < r - eps;
      if (!hit) { next.push(s); return; }
      changed = true;
      if (mode !== 'whole' && p.length > 1) next.push(...cut(s, x, y, r, Math.max(1.5 / L.w, s.w * 0.4)));
    });
    if (!changed) return false;
    if (!job.undo) { job.undo = { type: 'clear', items: [] }; state.undo.push(job.undo); }
    if (!job.undo.items.some(i => i[0] === key)) job.undo.items.push([key, list]);
    state.store[key] = next;
    if (sel && sel.L === L && !next.includes(sel.s)) select(L, null);
    return true;
  }
  // The eraser moved to these events: every spot on the way, on every layer it may touch, then one repaint.
  function erase(L, evs) {
    const job = active.cur, was = !!job.undo, on = [L].concat(others(L)), dirty = new Set();
    evs.forEach(e => {
      const a = job.last || [e.clientX, e.clientY], n = Math.max(1, Math.ceil(Math.hypot(e.clientX - a[0], e.clientY - a[1]) / Math.max(3, state.style.er.width / 4)));
      for (let i = 1; i <= n; i++) {
        const q = { clientX: a[0] + (e.clientX - a[0]) * i / n, clientY: a[1] + (e.clientY - a[1]) * i / n };
        on.forEach(M => { const [x, y] = at(M, q); if (eraseAt(M, x, y, job)) dirty.add(M); });
      }
      job.last = [e.clientX, e.clientY];
    });
    ring(evs[evs.length - 1]);
    if (!dirty.size) return;
    dirty.forEach(redraw); save();
    if (!was) state.onChange();
  }
  // The eraser's outline: the mouse pointer itself, and a ring under a pen or finger, which have no pointer.
  let ringEl = null;
  function ring(e) {
    if (!e || e.pointerType === 'mouse') { if (ringEl) ringEl.hidden = true; return; }
    if (!ringEl) { ringEl = document.createElement('div'); ringEl.className = 'er-ring'; ringEl.setAttribute('aria-hidden', 'true'); document.body.appendChild(ringEl); }
    const d = state.style.er.width;
    ringEl.hidden = false; ringEl.style.cssText = `width:${d}px;height:${d}px;left:${e.clientX - d / 2}px;top:${e.clientY - d / 2}px`;
  }
  function eraserPointer() {
    const d = state.style.er.width, c = d / 2 + 2, o = (w, col) => `<circle cx="${c}" cy="${c}" r="${d / 2}" fill="none" stroke="${col}" stroke-width="${w}"/>`;
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${d + 4}" height="${d + 4}">${o(3, '#fff')}${o(1.3, '#222')}</svg>`;
    document.documentElement.style.setProperty('--er-pointer', `url("data:image/svg+xml,${encodeURIComponent(svg)}") ${c} ${c}, cell`);
  }
  eraserPointer();

  function attach(unit) {
    const canvas = document.createElement('canvas');
    canvas.className = 'ink-layer';
    canvas.setAttribute('aria-hidden', 'true');
    unit.appendChild(canvas);
    const L = { unit, canvas, ctx: canvas.getContext('2d'), w: 0, h: 0, l: 0, t: 0, r: 0, b: 0 };
    state.layers.push(L);
    const pt = e => at(L, e);
    const mine = e => active && active.L === L && active.id === e.pointerId;
    L.down = e => {
      const pen = e.pointerType === 'pen';
      // the eraser end or the side button of a pen that reports them (an Apple Pencil's double-tap and squeeze never reach a web page)
      const rub = pen && (e.button === 5 || e.button === 2 || !!(e.buttons & 34));
      if (!state.tool || (e.button > 0 && !rub)) return;
      if (pen && !penSeen) { penSeen = true; try { sessionStorage.setItem(PEN_KEY, '1'); } catch (er) { /* private mode */ } }
      // Palm rejection: once a stylus has been used, fingers and palms never draw.
      if (e.pointerType === 'touch' && (penSeen || (e.width || 0) > 40)) { e.preventDefault(); return; }
      if (state.tool === 'laser' && !rub) { e.preventDefault(); return; }   // drawn by the laser below, never on the page
      if (active) {
        // a stylus that lands while a finger/palm stroke is under way replaces it; anything else is ignored
        if (pen && active.type !== 'pen') dropActive(); else { e.preventDefault(); return; }
      }
      e.preventDefault();
      const near = e.pointerType === 'mouse' ? 11 : 16;
      if (sel && sel.L !== L && !rub && state.tool !== 'eraser') {   // a handle of a shape that reaches over from another unit
        const M = sel.L, [a, b] = at(M, e);
        if (handleAt(M, a * M.w, b * M.w, near)) { M.down(e); return; }
      }
      try { canvas.setPointerCapture(e.pointerId); } catch (er) { /* pointer already gone */ }
      const [x, y] = pt(e);
      active = { L, id: e.pointerId, type: e.pointerType, cur: null, at: [x, y], t: e.timeStamp, far: 0, mark: state.undo.length };
      redraw(L);   // sizing a layer wipes it
      if (rub || state.tool === 'eraser') { active.cur = { erasing: true }; erase(L, [e]); return; }
      const h = handleAt(L, x * L.w, y * L.w, near);
      if (h) {
        const s = selOn(L);
        active.cur = { edit: true, id: h.id, s, before: { pts: s.pts, sh: s.sh }, from: [x, y], off: [x - h.x / L.w, y - h.y / L.w] };
        return;
      }
      if (sel) { select(L, null); redraw(L); }
      const { color, width, dash } = state.style[state.tool];
      active.cur = { tool: state.tool, color, w: width / L.w, pts: [] };
      if (dash) active.cur.dash = dash;
      drawn = 0; sm = null; lastRaw = null; downT = e.timeStamp;
      addPoint(e);
      rest([x, y], true);
      if (!frame) frame = requestAnimationFrame(paintLive);
    };
    canvas.addEventListener('pointerdown', L.down);
    // iPad Safari reads quick touches as taps, double-taps or a text selection and then never sends
    // the pointer events for them, so fast Pencil strokes went missing. Claiming the touch stops that.
    const claim = e => { if (state.tool && e.cancelable) e.preventDefault(); };
    ['touchstart', 'touchmove', 'touchend'].forEach(t => canvas.addEventListener(t, claim, { passive: false }));
    canvas.addEventListener('contextmenu', e => { if (state.tool && (active || e.pointerType === 'pen')) e.preventDefault(); });   // the side button erases
    canvas.addEventListener('pointermove', e => {
      if (!mine(e)) {
        if (!active && selOn(L) && e.pointerType === 'mouse') {
          const [x, y] = pt(e);
          canvas.style.cursor = cursorAt(L, handleAt(L, x * L.w, y * L.w, 11));
        }
        return;
      }
      const cur = active.cur, now = pt(e);
      active.far = Math.max(active.far, Math.hypot(now[0] - active.at[0], now[1] - active.at[1]) * L.w);
      if (cur.edit || cur.sh) {   // dragging a handle, or resizing a new shape before the pen lifts
        const q = pt(e);
        if (cur.edit) editTo(cur, q); else pullTo(cur, q);
        if (!frame) frame = requestAnimationFrame(paintLive);
        return;
      }
      let evs = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
      if (!evs.length) evs = [e];
      if (cur.erasing) { erase(L, evs); return; }
      evs.forEach(addPoint);
      rest(lastRaw);
      if (!frame) frame = requestAnimationFrame(paintLive);
    });
    // Holding still: the clock starts again whenever the pen has moved more than a tremble.
    let holdT = 0, holdAt = null, downT = 0;
    function rest(q, first) {
      if (!SH || (!first && Math.hypot(q[0] - holdAt[0], q[1] - holdAt[1]) * L.w <= STILL)) return;
      holdAt = q; clearTimeout(holdT); holdT = setTimeout(snap, HOLD);
    }
    function snap() {
      const cur = active && active.L === L && active.cur;
      if (!cur || !cur.pts || cur.sh || !lastRaw) return;
      const W = L.w, px = s => s.map(p => [p[0] * W, p[1] * W]), list = strokes(unit), prev = list[list.length - 1];
      // an arrow drawn in two strokes: the line before this one, clean or freehand
      let before = null;
      if (prev && prev.tool === cur.tool && cur.tool !== 'hl') before = prev.sh ? (prev.sh.a && !prev.sh.h ? SH.scale(prev.sh, W) : null) : SH.stem(px(prev.pts));
      const sh = SH.recognize(px(cur.pts.concat([lastRaw])), { lineOnly: cur.tool === 'hl', before });
      if (!sh) return;
      cur.raw = cur.pts;
      if (sh.joined) { cur.joined = { s: prev, i: list.length - 1 }; list.pop(); delete sh.joined; }
      setShape(cur, SH.scale(sh, 1 / W));
      cur.pull = { from: lastRaw, sh: cur.sh };
      if (!frame) frame = requestAnimationFrame(paintLive);
    }
    // Still holding after the snap: an end of a line, arc or arrow follows the pen; anything else grows, shrinks and turns
    // around its middle (instructor, Dec 2026: turning as well as resizing).
    function pullTo(cur, q) {
      const { from, sh } = cur.pull, d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (!cur.pull.on && d(q, from) * L.w < 6) return;   // lifting the pen shakes it a little
      cur.pull.on = true;
      if (sh.a) {
        const id = d(from, sh.a) < d(from, sh.b) ? 'a' : 'b';
        setShape(cur, SH.drag(sh, id, [sh[id][0] + q[0] - from[0], sh[id][1] + q[1] - from[1]], 0));
      } else setShape(cur, SH.pull(sh, from, q, 8 / L.w));
    }
    function editTo(cur, q) {
      const { sh } = cur.before;
      if (!cur.on && Math.hypot(q[0] - cur.from[0], q[1] - cur.from[1]) * L.w < 2) return;
      cur.on = true;
      setShape(cur.s, cur.id === 'move' ? SH.shift(sh, q[0] - cur.from[0], q[1] - cur.from[1])
        : cur.id === 'turn' ? SH.turn(sh, SH.angle(SH.center(sh), cur.from, q)) : SH.drag(sh, cur.id, [q[0] - cur.off[0], q[1] - cur.off[1]], 10 / L.w));
    }
    // The stroke under way is painted once per frame, and only its new part: repainting every stroke
    // on every pen event could not keep up with fast writing. The highlighter is see-through, so its
    // overlapping pieces would darken: it repaints the slide's ink once per frame instead.
    let frame = 0, drawn = 0, sm = null, lastRaw = null;
    // Each new point is eased a little toward the pen (removes the tremor of a 240 Hz stylus) and points
    // closer than half a pixel are skipped. Stylus pressure is eased too, so the width changes smoothly.
    function addPoint(ev) {
      const cur = active.cur, raw = pt(ev), pen = ev.pointerType === 'pen' && ev.pressure > 0;
      lastRaw = raw;
      if (!sm) sm = { x: raw[0], y: raw[1], q: pen ? ev.pressure : null };
      else {
        sm.x += (raw[0] - sm.x) * 0.5; sm.y += (raw[1] - sm.y) * 0.5;
        if (pen && sm.q != null) sm.q += (ev.pressure - sm.q) * 0.3;
      }
      const p = cur.pts, last = p[p.length - 1];
      if (last && Math.hypot(sm.x - last[0], sm.y - last[1]) * L.w < 0.5) return;
      p.push(sm.q != null ? [r5(sm.x), r5(sm.y), Math.round(sm.q * 100) / 100] : [r5(sm.x), r5(sm.y)]);
    }
    function paintLive() {
      frame = 0;
      const cur = active && active.L === L && active.cur;
      if (!cur || cur.erasing) return;
      if (cur.edit) { redraw(L); return; }
      const W = L.w, p = cur.pts, c = L.ctx, y0 = lastRaw[1] * W;
      if ((y0 < 10 - L.t || y0 > L.h + L.b - 10) && !document.documentElement.classList.contains('slides')) { redraw(L); drawn = 0; }   // the stroke leaves the unit: a taller layer
      if (onePath(cur) || cur.sh) {
        wipe(L);
        drawAll(c, strokes(unit), W);
        drawStroke(c, cur, W);
        return;
      }
      // pieces 0..n-2 are final once point n-1 exists; the last piece is drawn when the pen lifts
      if (p.length === 1 && drawn === 0) { drawStroke(c, cur, W); return; }
      const upto = p.length - 1;
      if (upto <= drawn) return;
      c.save();
      c.lineCap = 'round'; c.lineJoin = 'round';
      if (cur.tool !== 'pencil') c.strokeStyle = css(cur.color);   // drawPieces sets a pencil's own
      drawPieces(c, cur, W, drawn, upto);
      c.restore();
      drawn = upto;
    }
    const end = e => {
      if (!mine(e)) return;
      const cur = active.cur, was = active;
      active = null; clearTimeout(holdT); ring(null);
      if (frame) { cancelAnimationFrame(frame); frame = 0; }
      if (e.type === 'pointerup' && flips(L, was, e)) return;
      if (cur.edit) {
        if (cur.on) { state.undo.push({ type: 'edit', key: keyOf(unit), stroke: cur.s, before: cur.before }); save(); state.onChange(); }
        redraw(L);
        return;
      }
      if (cur.sh) {   // a new shape: undo first brings back what was drawn by hand, then removes it
        const { raw, joined } = cur;
        delete cur.raw; delete cur.joined; delete cur.pull;
        strokes(unit).push(cur);
        state.undo.push({ type: 'add', key: keyOf(unit), stroke: cur }, { type: 'edit', key: keyOf(unit), stroke: cur, before: { pts: raw, sh: null }, joined });
        select(L, cur); save(); state.onChange(); redraw(L);
        return;
      }
      // a quick tap on the outline of a shape brings its handles back
      if (!cur.erasing && cur.pts.length && e.timeStamp - downT < 350 && cur.pts.every(p => Math.hypot(p[0] - cur.pts[0][0], p[1] - cur.pts[0][1]) * L.w < 4)) {
        for (const M of [L].concat(others(L))) {
          const [x, y] = M === L ? cur.pts[0] : at(M, e), s = shapeAt(M, x, y);
          if (s) { select(M, s); redraw(M); if (M !== L) redraw(L); return; }
        }
      }
      if (!cur.erasing && lastRaw && cur.pts.length) {
        const q = cur.pts[cur.pts.length - 1];
        if (Math.hypot(lastRaw[0] - q[0], lastRaw[1] - q[1]) * L.w >= 0.5) cur.pts.push(q.length > 2 ? [r5(lastRaw[0]), r5(lastRaw[1]), q[2]] : [r5(lastRaw[0]), r5(lastRaw[1])]);
      }
      if (!cur.erasing && cur.pts.length) {
        strokes(unit).push(cur);
        state.undo.push({ type: 'add', key: keyOf(unit), stroke: cur });
        save(); state.onChange();
      }
      redraw(L);
    };
    canvas.addEventListener('pointerup', end);
    canvas.addEventListener('pointercancel', end);
    canvas.addEventListener('lostpointercapture', end);
    if (window.ResizeObserver) new ResizeObserver(() => redraw(L)).observe(unit);
    redraw(L);
  }

  // Two quick taps of a stylus on the same spot switch to the eraser, and back to the tool before it. The two dots do not
  // stay. The spot is small and the time short, so that the dots of a colon or an "ï" are not taken for it; a tap that
  // erased something is not one either.
  let tap = null, before = 'pen';
  function flips(L, a, e) {
    const erased = a.cur.erasing && state.undo.length > a.mark;
    const quick = a.type === 'pen' && !a.cur.edit && !a.cur.sh && !erased && e.timeStamp - a.t < 220 && a.far < 5;
    const p = tap; tap = null;
    if (!quick) return false;
    if (!p || p.L !== L || a.t - p.t > 300 || Math.hypot(a.at[0] - p.at[0], a.at[1] - p.at[1]) * L.w > 8) { tap = { L, at: a.at, t: e.timeStamp, mark: a.mark }; return false; }
    while (state.undo.length > p.mark) undo();
    setTool(state.tool === 'eraser' ? before : 'eraser');
    redraw(L); state.onFlip(state.tool);
    return true;
  }

  /* Laser pointer (instructor, Dec 2026): a glowing dot under the mouse or stylus. Pressing draws a trail that stays until
     the button or pen lifts and then fades. It lives on its own canvas over the window and is never saved. */
  const laser = { cv: null, dot: null, tail: [], trails: [], cur: null, raf: 0 }, FADE = 900, TAIL = 140;
  const laserOn = e => state.tool === 'laser' && !(e.pointerType === 'touch' && penSeen);
  function laserPaint() {
    laser.raf = 0;
    const now = performance.now(), cv = laser.cv, dpr = window.devicePixelRatio || 1, W = innerWidth, H = innerHeight, c = cv.getContext('2d');
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
    laser.tail = laser.tail.filter(p => now - p[2] < TAIL);
    laser.trails = laser.trails.filter(s => !s.end || now - s.end < FADE);
    c.lineCap = c.lineJoin = 'round';
    const line = (p, a) => {
      if (p.length < 2) return;
      const path = () => { c.beginPath(); c.moveTo(p[0][0], p[0][1]); for (let i = 1; i < p.length - 1; i++) c.quadraticCurveTo(p[i][0], p[i][1], (p[i][0] + p[i + 1][0]) / 2, (p[i][1] + p[i + 1][1]) / 2); c.lineTo(p[p.length - 1][0], p[p.length - 1][1]); c.stroke(); };
      c.globalAlpha = a * 0.28; c.strokeStyle = '#ff2020'; c.lineWidth = 13; path();
      c.globalAlpha = a; c.lineWidth = 5; path();
      c.globalAlpha = a * 0.9; c.strokeStyle = '#ffd9d9'; c.lineWidth = 1.6; path();
    };
    for (const s of laser.trails) line(s.p, s.end ? 1 - (now - s.end) / FADE : 1);
    if (!laser.cur) line(laser.tail, 0.45);
    if (laser.dot) {
      const [x, y] = laser.dot, g = c.createRadialGradient(x, y, 1, x, y, 16);
      g.addColorStop(0, 'rgba(255,32,32,.75)'); g.addColorStop(0.45, 'rgba(255,32,32,.3)'); g.addColorStop(1, 'rgba(255,32,32,0)');
      const disc = (r, f) => { c.fillStyle = f; c.beginPath(); c.arc(x, y, r, 0, 7); c.fill(); };
      c.globalAlpha = 1; disc(16, g); disc(5, '#ff2020'); disc(2, '#ffe3e3');
    }
    if (laser.tail.length || laser.trails.some(s => s.end)) laserSoon();
  }
  function laserSoon() {
    if (!laser.cv) { laser.cv = document.createElement('canvas'); laser.cv.className = 'laser-layer'; laser.cv.setAttribute('aria-hidden', 'true'); document.body.appendChild(laser.cv); }
    if (!laser.raf) laser.raf = requestAnimationFrame(laserPaint);
  }
  function laserLift() { if (laser.cur) { laser.cur.end = performance.now(); laser.cur = null; } }
  function laserOff() { laserLift(); laser.dot = null; laser.tail = []; if (laser.cv) laserSoon(); }
  window.addEventListener('pointerdown', e => {
    if (!laserOn(e) || e.button > 0 || laser.cur || (e.target.closest && e.target.closest('button, a, input, select, .spill'))) return;
    laser.dot = [e.clientX, e.clientY]; laser.cur = { id: e.pointerId, p: [[e.clientX, e.clientY]], end: 0 }; laser.trails.push(laser.cur); laserSoon();
  }, true);
  window.addEventListener('pointermove', e => {
    if (!laserOn(e) || (laser.cur && laser.cur.id !== e.pointerId)) return;
    if (!laser.cur && e.target.closest && e.target.closest('.spill')) { if (laser.dot) laserOff(); return; }   // the usual arrow over the pill
    laser.dot = [e.clientX, e.clientY];
    const evs = laser.cur && e.getCoalescedEvents ? e.getCoalescedEvents() : [];
    (evs.length ? evs : [e]).forEach(v => { if (laser.cur) laser.cur.p.push([v.clientX, v.clientY]); else laser.tail.push([v.clientX, v.clientY, performance.now()]); });
    laserSoon();
  }, true);
  ['pointerup', 'pointercancel'].forEach(t => window.addEventListener(t, e => {
    if (!laser.cur || laser.cur.id !== e.pointerId) return;
    laserLift(); if (e.pointerType === 'touch' || e.pointerType === 'pen') laser.dot = null;
    laserSoon();
  }, true));
  document.documentElement.addEventListener('pointerleave', () => { if (laser.dot || laser.cur) laserOff(); });

  function setTool(t) {
    if (state.tool === 'laser' && t !== 'laser') laserOff();
    if (t === 'pen' || t === 'pencil' || t === 'hl') before = t;
    if ((t === 'pen' || t === 'pencil') && t !== state.write) { state.write = t; saveStyle(); }
    if (sel && t !== state.tool) { const L = sel.L; select(L, null); redraw(L); }
    if (t && !state.tool) redrawAll();   // the margins may have changed since (the Contents panel, a rotated tablet)
    state.tool = t;
    document.documentElement.classList.toggle('inking', !!t);
    document.documentElement.dataset.inkTool = t || '';
    state.onChange();
  }

  function undo() {
    const a = state.undo.pop();
    if (!a) return;
    const list = (state.store[a.key] = state.store[a.key] || []);
    if (a.type === 'add') { const i = list.lastIndexOf(a.stroke); if (i >= 0) list.splice(i, 1); }
    else if (a.type === 'clear') a.items.forEach(([k, v]) => (state.store[k] = v));   // also one drag of the eraser
    else if (a.type === 'edit') {
      a.stroke.pts = a.before.pts;
      if (a.before.sh) a.stroke.sh = a.before.sh; else delete a.stroke.sh;
      if (a.joined) list.splice(Math.min(a.joined.i, list.length), 0, a.joined.s);
    }
    if (sel && !(sel.s.sh && (state.store[sel.key] || []).includes(sel.s))) select(sel.L, null);
    save(); redrawAll(); state.onChange();
  }

  // Clear the given units (current slide) or every unit in the current mode.
  function clear(units) {
    const targets = units || state.layers.filter(L => L.unit.isConnected).map(L => L.unit);
    const items = targets.map(u => [keyOf(u), strokes(u).slice()]).filter(([, v]) => v.length);
    if (!items.length) return;
    items.forEach(([k]) => (state.store[k] = []));
    if (sel) select(sel.L, null);
    state.undo.push({ type: 'clear', items });
    save(); redrawAll(); state.onChange();
  }

  function count(units) {
    return (units || state.layers.map(L => L.unit)).reduce((n, u) => n + strokes(u).length, 0);
  }

  window.Ink = {
    init(units, opts) {
      Object.assign(state, opts || {});
      units.forEach(attach);
    },
    // Attach layers to newly loaded units, dropping layers whose units left the page.
    attach(units) {
      state.layers = state.layers.filter(L => L.unit.isConnected);
      units.forEach(attach);
    },
    configure(opts) { Object.assign(state, opts || {}); },
    redrawAll, setTool, undo, clear, count,
    // How far the ink of these units reaches sideways, in unit widths: [0, 1] when none is in the margins.
    span(units) { const b = reach([].concat(...units.map(strokes))); return [b[0], b[2]]; },
    // Put the handles away (Escape); false when no shape has them.
    deselect() { if (!sel) return false; const L = sel.L; select(L, null); redraw(L); return true; },
    get tool() { return state.tool; },
    // 'pen' or 'pencil', whichever was used last
    get writer() { return state.write; },
    // { color, width } of the pen ('pen'), the pencil ('pencil') or the highlighter ('hl'); the first two also have dash: '' | 'dash' | 'dot'. The eraser ('er') has { mode: 'part' | 'whole', width }.
    style: t => state.style[t],
    setStyle(t, v) {
      state.style[t] = Object.assign({}, state.style[t], v);
      if (t === 'er') eraserPointer();
      saveStyle();
      state.onChange();
    },
    canUndo: () => state.undo.length > 0
  };
})();
