/* Ink: draw, highlight and erase on top of lecture units.
   Each unit (section) gets its own transparent canvas. Strokes are stored per
   mode ("notes" / "slides") and per unit, in coordinates normalized by the unit's
   width, so they stay attached to the content when the window resizes.
   Colors are stored as CSS token names, so ink follows light/dark theme.
   In the notes a stroke is also tied to the block it was drawn on (`an`, see "anchors"), so it stays with its text when a
   solution opens above it.
   Shapes (instructor, Dec 2026): holding the pen still at the end of a stroke turns a drawn line, arc, arrow, square,
   triangle, circle… into a clean one (js/ink-shapes.js). Moving on before lifting resizes and turns it; afterwards it has
   handles. A shape is a stroke that also has `sh`, its geometry; `pts` then holds its outline. A closed one can have a `fill`
   (a color; `solid`: not see-through) (instructor, Jan 1, 2027).
   Typed text (instructor, Dec 2026) is a mark too, tool 'text': see js/ink-text.js, and "typed text" below. */
(function () {
  'use strict';
  const KEY = 'lecture-ink-v1';
  const r5 = v => Math.round(v * 1e5) / 1e5;
  const state = {
    tool: null,          // null | 'pen' | 'pencil' | 'hl' | 'shape' | 'text' | 'eraser' | 'select' | 'laser'
    write: 'pen',        // the one used last of the two that write, the pen and the pencil (instructor, Dec 2026: pick either)
    // the last color and thickness of each, kept in this browser; width = CSS px at the current unit width
    // er: the eraser takes away the part of a stroke it passes over ('part') or the whole stroke ('whole'); width = its diameter
    style: { pen: { color: '--ink-maroon', width: 2.5 }, pencil: { color: '--ink-graphite', width: 2.5 }, hl: { color: '--ink-hl', width: 18 }, er: { mode: 'part', width: 24 }, laser: { color: '--laser-red', width: 5, dash: '' },
      shape: { kind: 'arrow', sides: 6, grid: 1, color: '--ink-maroon', width: 2.5, dash: '', fill: '', solid: 0 },   // the shapes tool: the shape last picked; sides: of a polygon; grid: behind axes, on unless it was switched off (instructor, Jan 1, 2027); fill: a color, '' = none
      // typed text: size = of the letters, 1 = the unit's own letter size, so that it grows with the slide; frame = its thickness in px, 0 = none
      text: { font: 'sans', b: 0, size: 1.06, color: '--ink-maroon', frame: 0, fcolor: '--ink-maroon' } },
    store: {},           // "mode:unitId" -> [stroke]
    undo: [], redo: [],
    layers: [],          // { unit, canvas, ctx }
    mode: () => 'notes',
    onChange: () => {},
    onFull: () => {},    // the browser's storage has no room for more ink
    onStep: () => {},    // (unit): undo or redo changed marks only in this unit, not on the slide on show
    onFlip: () => {},    // a double-tap with a stylus switched to the eraser or back
    rule: null,          // { edge(x, y, width), say(length) }: the ruler, while it lies on the page (js/ruler.js)
    share: null,         // (message): another window shows the same slides (presenter view); told of every change on a slide, see "two windows"
    zoom: 1,             // how much smaller the slide is here than in that window, so a line is as thick there as on a slide of its own
    onSelect: () => {},  // (info, point): marks were picked, moved or let go; point = where an empty spot was tapped
    onNone: () => {},    // the select tool was dragged around nothing
    onKept: () => {}     // the eraser went over axes only, which it leaves (see eraseAt)
  };
  const KINDS = ['line', 'arrow', 'arrow2', 'curve', 'curve2', 'block', 'block2', 'triangle', 'right', 'rect', 'square', 'ellipse', 'circle', 'diamond', 'star', 'poly', 'axes', 'axes1'];   // of the shapes tool; InkShapes.make draws them
  const OPEN = /^(line|arrow2?|curve2?|axes1?)$/;   // of these, the ones with no inside to fill
  const STYLE_KEY = 'lecture-ink-style-v1';
  try {
    const v = JSON.parse(localStorage.getItem(STYLE_KEY) || '{}') || {};
    const kind = v.shape && KINDS.includes(v.shape.kind) ? v.shape.kind : 'arrow';
    for (const t of ['pen', 'pencil', 'hl', 'shape']) if (v[t] && /^--ink-[a-z-]+$/.test(v[t].color) && v[t].width > 0 && v[t].width < 100) state.style[t] = { color: v[t].color, width: v[t].width, dash: t !== 'hl' && /^(dash|dot)$/.test(v[t].dash) ? v[t].dash : '' };
    state.style.shape.kind = kind; state.style.shape.sides = v.shape && v.shape.sides >= 3 && v.shape.sides <= 10 ? Math.round(v.shape.sides) : 6;
    state.style.shape.grid = v.v >= 2 && v.shape && !v.shape.grid ? 0 : 1;   // v: 2 since the grid is the standard; before, an unused grid was saved as off
    state.style.shape.fill = v.shape && /^--ink-[a-z-]+$/.test(v.shape.fill) ? v.shape.fill : ''; state.style.shape.solid = v.shape && v.shape.solid ? 1 : 0;
    if (v.laser) state.style.laser = { color: /^--laser-(green|blue)$/.test(v.laser.color) ? v.laser.color : '--laser-red', width: v.laser.width >= 1 && v.laser.width <= 30 ? v.laser.width : 5, dash: /^(dash|dot|star)$/.test(v.laser.dash) ? v.laser.dash : '' };
    const x = v.text, col = c => /^--ink-[a-z-]+$/.test(c);
    if (x && col(x.color) && col(x.fcolor) && x.size > 0.2 && x.size < 20) state.style.text = { font: Object.prototype.hasOwnProperty.call(window.InkText.FONTS, x.font) ? x.font : 'sans', b: x.b ? 1 : 0, size: x.size, color: x.color, frame: x.frame > 0 && x.frame < 40 ? x.frame : 0, fcolor: x.fcolor };
    if (v.write === 'pencil') state.write = 'pencil';
    if (v.er && v.er.width >= 4 && v.er.width <= 100) state.style.er = { mode: v.er.mode === 'whole' ? 'whole' : 'part', width: v.er.width };
  } catch (e) { /* storage unavailable */ }
  const saveStyle = () => { try { localStorage.setItem(STYLE_KEY, JSON.stringify(Object.assign({ v: 2, write: state.write }, state.style))); } catch (e) { /* storage unavailable */ } };

  const heard = new Map();   // "mode:unitId" -> { text, t }: lists another window told of over the channel, before it saved them
  // Two windows of the site can be open at once. Each remembers what storage held when it last read or wrote it (raw, and kept:
  // the text of every unit's list), so a save adds only the units changed here to whatever the other window has saved since.
  let raw = '', kept = new Map(), full = false;
  const texts = () => new Map(Object.entries(state.store).filter(([, v]) => v && v.length).map(([k, v]) => [k, JSON.stringify(v.map(asSaved))]));
  const unanchored = new WeakSet();   // strokes that came from storage without an anchor, saved before there were any
  const cameIn = list => { (list || []).forEach(s => { if (!s.an) unanchored.add(s); }); return list; };
  try { raw = localStorage.getItem(KEY) || ''; state.store = JSON.parse(raw || '{}') || {}; Object.values(state.store).forEach(cameIn); } catch (e) { state.store = {}; }
  kept = texts();
  // Take over what another window saved, except in the units changed here; now = the texts of the lists here. True when something changed.
  function takeOver(now) {
    let other, saw = '', hit = false;
    try { saw = localStorage.getItem(KEY) || ''; if (saw === raw) return false; other = JSON.parse(saw || '{}') || {}; } catch (e) { return false; }
    raw = saw;
    new Set([...Object.keys(other), ...kept.keys()]).forEach(k => {
      const was = kept.get(k), v = other[k] && other[k].length ? JSON.stringify(other[k]) : undefined, h = heard.get(k);
      if (h) { if (v !== h.text && performance.now() - h.t < 5000) return; heard.delete(k); }   // the other window has told of a newer list than the one it saved
      if (v === was) return;
      if (now.get(k) === was) { hit = true; if (v) { state.store[k] = cameIn(other[k]); now.set(k, v); } else { delete state.store[k]; now.delete(k); } }
      if (v) kept.set(k, v); else kept.delete(k);
    });
    return hit;
  }
  const saveNow = () => {
    clearTimeout(saveT); saveT = 0;
    const now = texts(), hit = takeOver(now), text = '{' + [...now].map(([k, v]) => JSON.stringify(k) + ':' + v).join(',') + '}';
    try { localStorage.setItem(KEY, text); raw = text; kept = now; full = false; }
    catch (e) { if (!full && e && /quota/i.test(e.name)) { full = true; state.onFull(); } }   // said once, until a save works again
    if (hit) redrawAll();
  };
  window.addEventListener('storage', e => {
    if (e.key !== KEY || active || typing) return;   // while a stroke is under way or a text is typed the next save does it
    if (takeOver(texts())) { told.clear(); if (group) setGroup(null); if (sel) select(sel.L, null); redrawAll(); state.onChange(); }
  });
  // Writing all the ink to storage takes time once there is a lot of it, so it waits for a pause
  // in the writing: a save between two quick strokes would delay the next pen-down.
  let saveT = 0;
  const save = () => { anchorNew(); clearTimeout(saveT); saveT = setTimeout(saveNow, 600); };
  window.addEventListener('pagehide', () => { if (typing) endText(); if (saveT) saveNow(); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden) return; if (typing) endText(); if (saveT) saveNow(); });
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim() || '#500000';
  const keyOf = unit => state.mode() + ':' + unit.dataset.id;
  const strokes = unit => (state.store[keyOf(unit)] = state.store[keyOf(unit)] || []);
  const boxed = s => !!s.img || s.tool === 'text';   // a pasted picture or a typed text: its points are the corners of a box, not a line

  /* ---------- anchors: marks in the notes stay with their text ----------
     Opening a solution, running Python or a narrower window moves the text of a subsection, but not the subsection's top, from
     which strokes are measured. So a stroke in the notes keeps an = [path, words, top]: the block it was drawn on (the
     position of each element on the way down from the unit, and its first words, which find it again when the section was
     edited) and where the top of that block was then. Before each repaint settle() moves the stroke by as much as its block
     has moved since. `dy` is how far it is moved now and `hid` says that its block is hidden (a closed solution); neither is
     saved, and what is saved is the stroke where it was drawn (asSaved), so it does not depend on what is open. */
  const notesNow = () => state.mode() === 'notes' && !document.documentElement.classList.contains('slides');
  const r7 = v => (typeof v === 'number' ? Math.round(v * 1e7) / 1e7 : Array.isArray(v) ? v.map(r7) : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, r7(x)])) : v);
  function lifted(s, d) {   // the points and the shape of a stroke, d unit widths further down
    const o = { pts: s.pts.map(p => [p[0], r5(p[1] + d)].concat(p.slice(2))) };
    if (s.sh) o.sh = r7(window.InkShapes.shift(s.sh, 0, d));
    return o;
  }
  function asSaved(s) {
    if (!s.dy && !s.hid) return s;
    const o = Object.assign({}, s, s.dy ? lifted(s, -s.dy) : null);
    delete o.dy; delete o.hid;
    return o;
  }
  const loosen = s => { delete s.an; delete s.dy; delete s.hid; unanchored.delete(s); };   // it was put somewhere else: save() ties it to what is there
  const inFlow = e => e.nodeType === 1 && !e.classList.contains('ink-layer') && e.getClientRects().length > 0 && !/absolute|fixed/.test(getComputedStyle(e).position);
  const WIDGET = '[data-widget], [data-cell], [data-ex], .bench, .cell, .exercise';
  // The first words of a block, without numbers (they change when a section is added) and math (it changes when it is typeset).
  function wordsOf(e) {
    if (e.matches(WIDGET)) return e.tagName + ':' + (e.dataset.widget || e.dataset.cell || e.dataset.ex || '');
    const w = document.createTreeWalker(e, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, { acceptNode: n => (n.nodeType === 1 && n.matches('mjx-container, script, style, button, .secno, .ink-layer, ' + WIDGET) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT) });
    for (let n = w.nextNode(); n; n = w.nextNode()) {
      const t = n.nodeType === 3 ? n.data.split(/[\\$]/)[0].replace(/[^A-Za-z]/g, '').slice(0, 20) : '';
      if (t) return e.tagName + ':' + t;
    }
    return e.tagName + ':';
  }
  // The block of a unit at a height of the window (x tells two side by side apart), looked for inside boxes that can open.
  function blockAt(unit, x, y) {
    let e = unit; const path = [], words = [];
    for (let n = 0; n < 4; n++) {
      const all = [...e.children], at = all.filter(inFlow).map(k => ({ k, r: k.getBoundingClientRect() })), on = at.filter(q => y >= q.r.top && y < q.r.bottom);
      const best = on.find(q => x >= q.r.left && x < q.r.right) || on[0] || at.filter(q => q.r.top <= y).sort((a, b) => b.r.top - a.r.top)[0] || at[0];
      if (!best) break;
      e = best.k; path.push(all.indexOf(e)); words.push(wordsOf(e));
      if (!/^(DIV|SECTION|DETAILS|OL|UL)$/.test(e.tagName) || (e.matches('.eq, ' + WIDGET) && !e.matches('.exercise'))) break;
    }
    return path.length ? { e, path: path.join('.'), words: words.join('|') } : null;
  }
  function blockOf(unit, path, words) {
    let e = unit; const w = words.split('|');
    path.split('.').every((i, n) => {
      const c = e.children[i];
      if (c && !c.classList.contains('ink-layer') && wordsOf(c) === w[n]) e = c;
      else { const same = [...e.children].filter(k => !k.classList.contains('ink-layer') && wordsOf(k) === w[n]); e = same.length === 1 ? same[0] : null; }
      return e;
    });
    return e;
  }
  const topIn = (unit, e) => { const u = unit.getBoundingClientRect(); return r5((e.getBoundingClientRect().top - u.top) / u.width); };
  const isAxes = s => !!s.sh && s.sh.k === 'axes';
  const closed = s => { const p = s.pts, n = p.length; return !!s.sh && !isAxes(s) && n > 3 && Math.hypot(p[0][0] - p[n - 1][0], p[0][1] - p[n - 1][1]) < 1e-3; };   // a shape with an inside
  const topOf = s => (s.gr ? s.gr[0] : '');   // gr: the ids of the groups a mark is in, the outermost first ('' = in none)
  const spanOf = s => s.pts.reduce((b, p) => [Math.min(b[0], p[0]), Math.min(b[1], p[1]), Math.max(b[2], p[0]), Math.max(b[3], p[1])], [Infinity, Infinity, -Infinity, -Infinity]);
  // Tie the strokes that have no anchor yet to the block under their middle. A stroke right beside the one before it, as in a
  // word, takes that one's, so that a word written over a gap is not torn apart. Strokes from before there were anchors wait
  // until the section is laid out in full.
  function anchorUnit(unit, old) {
    const list = strokes(unit), u = unit.getBoundingClientRect(), all = [];
    if (!u.width || !list.some(s => !s.an)) return false;
    let hit = false;
    list.forEach((s, i) => {
      if (s.an || !s.pts.length || (unanchored.has(s) && !old)) return;
      const p = list[i - 1], near = 0.06, mates = s.gr && list.filter(x => topOf(x) === topOf(s)), tied = mates && mates.find(x => x.an && !x.hid);
      // grouped marks stay with one block, the one under the middle of the group
      const b = mates ? mates.map(spanOf).reduce((a, c) => [Math.min(a[0], c[0]), Math.min(a[1], c[1]), Math.max(a[2], c[2]), Math.max(a[3], c[3])]) : spanOf(s);
      if (tied) { s.an = tied.an; if (tied.dy) s.dy = tied.dy; }
      else if (!mates && p && p.an && !p.hid && s.tool !== 'hl' && p.tool !== 'hl' && !boxed(s) && !boxed(p)) {
        const q = all[i - 1] || spanOf(p);
        if (q[3] - q[1] < 0.12 && b[1] <= q[3] && b[3] >= q[1] && b[0] - q[2] < near && q[0] - b[2] < near) { s.an = p.an; if (p.dy) s.dy = p.dy; }
      }
      if (!s.an) {
        const k = blockAt(unit, u.left + u.width * (b[0] + b[2]) / 2, u.top + u.width * (b[1] + b[3]) / 2);
        if (!k) return;
        s.an = [k.path, k.words, topIn(unit, k.e)];
      }
      if (s.sh) s.sh = r7(s.sh);
      all[i] = mates ? spanOf(s) : b; hit = true; unanchored.delete(s);
    });
    return hit;
  }
  const anchorNew = old => (notesNow() && !document.documentElement.classList.contains('printing') ? state.layers.filter(L => L.unit.isConnected && L.unit.offsetWidth).map(L => anchorUnit(L.unit, old)).some(Boolean) : false);
  // Older strokes are where they were drawn as long as nothing was opened: tie them before the first click or key can do that.
  const anchorOld = () => { const c = document.getElementById('chap'); if (c && c.dataset.typeset && !active && anchorNew(true)) save(); };
  ['pointerdown', 'keydown'].forEach(t => window.addEventListener(t, anchorOld, { capture: true, passive: true }));
  function settle(L) {
    const list = strokes(L.unit);
    if (!notesNow() || !list.some(s => s.an) || !L.unit.offsetWidth) return;
    const now = new Map(), least = 0.5 / L.unit.offsetWidth;
    list.forEach(s => {
      if (!s.an) return;
      const [path, words, top] = s.an, id = path + ' ' + words;
      if (!now.has(id)) { const e = blockOf(L.unit, path, words); now.set(id, e && { hid: !e.getClientRects().length, top: topIn(L.unit, e) }); }
      const b = now.get(id), dy = b && !b.hid ? r5(b.top - top) : b ? s.dy || 0 : 0;   // a block that is gone: where it was drawn
      if (b && b.hid) s.hid = 1; else delete s.hid;
      if (Math.abs(dy - (s.dy || 0)) < least && dy) return;
      if (dy !== (s.dy || 0)) Object.assign(s, lifted(s, dy - (s.dy || 0)));
      if (dy) s.dy = dy; else delete s.dy;
    });
  }
  // The marks to show: without those in a closed solution, and without a text that is being changed, here or in the other window.
  const seen = unit => {
    const l = strokes(unit), at = far && far.hide >= 0 && far.key === keyOf(unit) ? l[far.hide] : null, off = s => s.hid || s === at || (typing && s === typing.old);
    return l.some(off) ? l.filter(s => !off(s)) : l;
  };

  // One stroke at a time across all layers. On a tablet the hand resting on the screen
  // sends its own touch pointers; they must not start, replace or extend the stylus stroke.
  const PEN_KEY = 'lecture-ink-pen', FINGER_KEY = 'entc689-finger';
  let penSeen = false, penT = -1e9, finger = true;   // penT: when a stylus last touched or hovered
  try { penSeen = sessionStorage.getItem(PEN_KEY) === '1'; finger = localStorage.getItem(FINGER_KEY) !== '0'; } catch (e) { /* storage unavailable */ }
  // A finger draws too, also once a stylus has been used (instructor, Dec 2026). From then on a touch may be the hand that
  // holds the stylus. It is taken for the hand while the stylus is near and for half a second after, and when it is much wider
  // than a fingertip; what is left starts to draw only when it has moved a little (cur.wait), so a hand put down leaves no dots;
  // and a stylus that lands meanwhile takes the touch's mark back (dropActive). "Draw with finger" in the ••• menu turns it off.
  const PALM = 80, REST = 500;
  const isHand = e => e.pointerType === 'touch' && penSeen && (!finger || performance.now() - penT < REST || Math.max(e.width || 0, e.height || 0) > PALM);
  ['pointerdown', 'pointermove', 'pointerup', 'pointercancel'].forEach(t => window.addEventListener(t, e => { if (e.pointerType === 'pen') penT = performance.now(); }, { capture: true, passive: true }));
  let active = null;   // { L, id, type, cur }
  function dropActive() {   // discard the stroke under way without saving it
    const L = active && active.L, c = active && active.cur, later = active && active.redo;
    active = null; ring(null);
    if (c && c.rule && state.rule) state.rule.say();
    if (c && c.erasing && c.undo) { step(state.undo); state.redo = later; state.onChange(); }   // what the hand rubbed out comes back
    if (c && c.joined) strokes(L.unit).splice(c.joined.i, 0, c.joined.s);
    if (c && c.edit) Object.assign(c.s, c.before);
    if (c && c.pick) { if (c.job) { step(state.undo); state.redo = later; state.onChange(); } setGroup(null); }
    if (c && c.words) paintGroup();   // the frame for a text, half drawn
    if (L) { redraw(L); if (state.share && sentCur && sentCur === c) { state.share({ list: keyOf(L.unit), text: JSON.stringify(strokes(L.unit)) }); sentCur = null; } }   // takes the line back in the other window too
  }
  // Two fingers zoom the page, also while a tool is on (instructor, Dec 2026: no two-finger zoom on the iPad). The browser does
  // the zooming; here the second finger takes back what the first one had just begun to draw. A longer stroke stays.
  const fingers = new Set(), YOUNG = 500;
  let twoT = -1e9;   // when a second finger last landed
  const pinched = a => a.type === 'touch' && twoT >= a.t && twoT - a.t < YOUNG;
  window.addEventListener('pointerdown', e => {
    if (e.pointerType !== 'touch') return;
    if (e.isPrimary) fingers.clear();   // the first one down: whatever is left in the list was lifted unseen
    if (isHand(e)) return;
    fingers.add(e.pointerId);
    if (fingers.size < 2) return;
    twoT = e.timeStamp;
    if (active && pinched(active)) dropActive();
    if (laser.cur && laser.cur.type === 'touch') { laser.trails.pop(); laser.cur = laser.dot = null; laserSoon(); }
  }, { capture: true, passive: true });
  ['pointerup', 'pointercancel'].forEach(t => window.addEventListener(t, e => fingers.delete(e.pointerId), { capture: true, passive: true }));

  /* ---------- shapes ---------- */
  const SH = window.InkShapes;
  const HOLD = 450, STILL = 4;   // ms the pen has to rest, and how far (px) it may tremble meanwhile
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
    if (typeof h.id === 'string') return 'grab';   // 'turn', an end or the bend of a line, one corner of a triangle
    const hs = handlesOf(L, selOn(L)), o = hs[(h.id + 2) % 4], a = Math.atan2(h.y - o.y, h.x - o.x) * 180 / Math.PI;
    return ['ew-resize', 'nwse-resize', 'ns-resize', 'nesw-resize'][Math.round((a + 360) / 45) % 4];
  }
  // The nearest handle within r px of (x, y), all in px. The two large round ones reach 5 px further: a click just past their
  // edge must not draw a dot there.
  function nearest(hs, x, y, r) {
    let best = null;
    hs.forEach(h => { const d = h.hid ? Infinity : Math.hypot(h.x - x, h.y - y) - (h.id === 'turn' || h.id === 'move' ? 5 : 0); if (d <= r && (!best || d < best.d)) best = { d, h }; });
    return best && best.h;
  }
  const handleAt = (L, x, y, r) => { const s = selOn(L); return s ? nearest(handlesOf(L, s), x, y, r) : null; };
  // A picked shape moves when it is dragged from anywhere, not only by its round handle (instructor, Dec 2026): on its outline, or inside
  // the dashed box, also right after the pen has made it (instructor, Dec 31, 2026); a tap inside lets go, to write in it. Only a line, an
  // arc or an arrow the pen has just made (`fresh`) waits until it is tapped: the next stroke may be its head, or a mark across it.
  function grabs(L, x, y, r) {
    const s = selOn(L);
    if (!s || (sel.fresh && s.sh.a && state.tool !== 'shape')) return false;
    return onOutline(L, s, x, y, r) || (!s.sh.a && inPoly(handlesOf(L, s).slice(0, 4).map(h => [h.x, h.y]), x * L.w, y * L.w));
  }
  const onOutline = (L, s, x, y, r) => s.pts.some((p, k) => k && segDist(x, y, s.pts[k - 1], p) < r / L.w + s.w / 2);
  // The arrow going round on the 'turn' handle, in a 24 x 24 box, at the size that fits the handle.
  const TURN = 'M21 12a9 9 0 1 1-9-9c2.520 0 4.930 1 6.740 2.740L21 8M21 3v5h-5', TURN_K = 0.54;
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
      if (h.hid) return;
      const move = h.id === 'move', x = h.x, y = h.y;
      c.fillStyle = /^p\d/.test(h.id) ? blue : paper;   // full: changes the shape by one corner; empty: resizes all of it
      c.beginPath(); c.arc(x, y, move || h.id === 'turn' ? 10 : 5.5, 0, 7); c.fill(); c.stroke();
      if (h.id === 'turn') {   // an arrow going round
        c.save(); c.translate(x, y); c.scale(TURN_K, TURN_K); c.translate(-12, -12);
        c.lineWidth = 1.6 / TURN_K; c.lineJoin = 'round'; c.stroke(new Path2D(TURN)); c.restore();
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
    return seen(L.unit).slice().reverse().find(s => s.sh && s.pts.some((p, k) => k && segDist(x, y, s.pts[k - 1], p) < 8 / L.w + s.w / 2)) || null;
  }

  // How far strokes reach, in unit widths: [left, top, right, bottom]; at least the unit's own width.
  function reach(list) {
    const b = [0, 0, 1, 0];
    list.forEach(s => s.pts.forEach(p => {
      const w = p[3] ? halfAt(s, p) + s.w : s.w;
      b[0] = Math.min(b[0], p[0] - w); b[1] = Math.min(b[1], p[1] - w); b[2] = Math.max(b[2], p[0] + w); b[3] = Math.max(b[3], p[1] + w);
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
    const [x0, y0, x1, y1] = reach(list), u = L.unit.getBoundingClientRect(), slack = underWay(L) || (active && active.cur && active.cur.pick) ? 300 : 40;
    if (root.classList.contains('printing')) { L.l = Math.ceil(-x0 * L.w); L.r = Math.ceil((x1 - 1) * L.w); }
    else { L.l = Math.max(0, Math.floor(u.left)); L.r = Math.max(0, Math.floor(root.clientWidth - u.right)); }
    // no further than the page itself, which must not get longer
    if (y0 < 0) L.t = Math.max(0, Math.min(Math.ceil(-y0 * L.w) + slack, Math.floor(u.top + scrollY)));
    if (y1 * L.w > L.h) L.b = Math.max(0, Math.min(Math.ceil(y1 * L.w - L.h) + slack, Math.floor(root.scrollHeight - u.bottom - scrollY)));
    // A page outside the sections is one unit and may be very long (the Glossary), more than a canvas can hold: there the layer
    // is only the part around the window, and moves along with it (follow). Its l, t, r, b are then below 0.
    L.band = null;
    if (L.unit.classList.contains('inkpage') && L.t + L.h + L.b > 2 * innerHeight + 400) {
      const from = Math.max(-L.t, Math.floor(-u.top - 0.6 * innerHeight)), to = Math.min(L.h + L.b, Math.ceil(-u.top + 1.6 * innerHeight));
      if (to > from) { L.band = [from > -L.t ? from : -Infinity, to < L.h + L.b ? to : Infinity]; L.t = -from; L.b = to - L.h; }
    }
  }
  let following = 0;
  function follow() {
    following = 0;
    state.layers.forEach(L => {
      if (!L.band || !L.unit.isConnected || !L.unit.offsetWidth) return;
      const top = -L.unit.getBoundingClientRect().top, room = 0.15 * innerHeight;
      if (top - room < L.band[0] || top + innerHeight + room > L.band[1]) redraw(L);
    });
  }
  window.addEventListener('scroll', () => { if (!following) following = requestAnimationFrame(follow); }, { passive: true });
  function sizeLayer(L) {
    const w = L.unit.offsetWidth, list = seen(L.unit), cv = L.canvas, root = document.documentElement.classList;
    let h = L.unit.offsetHeight;
    if (!w || !h) return false;
    if (root.contains('slides') && !root.contains('printing') && L.unit.classList.contains('scrolls')) { cv.style.height = '0'; h = Math.max(h, L.unit.scrollHeight); }   // all of a slide that scrolls
    L.w = w; L.h = h;
    const live = underWay(L);
    edges(L, live ? list.concat([live]) : list);
    const W = L.l + w + L.r, H = L.t + h + L.b;
    cv.style.left = -L.l + 'px'; cv.style.top = -L.t + 'px'; cv.style.width = W + 'px'; cv.style.height = H + 'px';
    // An iPad has little memory for canvases, and one over 16.7 million pixels stays blank there: a layer without ink holds
    // no picture, and a very large one is a little less sharp.
    const dpr = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(16e6 / (W * H))), empty = !list.length && !(active && active.L === L) && !(far && far.key === keyOf(L.unit));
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
  const others = L => (document.documentElement.classList.contains('slides') ? [] : state.layers.filter(M => M !== L && M.w && M.unit.offsetWidth && seen(M.unit).length));

  /* Shading (instructor, Dec 2026): a pencil held flat draws with the side of its lead, a wide, light band. A point of a tilted
     pencil has a fourth number, from 0 (held as for writing) to 1 (flat). */
  const UPRIGHT = 36, FLAT = 21;  // degrees between pencil and page: shading starts below the first and is full at the second
  function tiltOf(e) {
    let a = e.altitudeAngle;
    if (a == null) { const t = d => Math.tan((d || 0) * Math.PI / 180); a = Math.PI / 2 - Math.atan(Math.hypot(t(e.tiltX), t(e.tiltY))); }
    a *= 180 / Math.PI;
    return a > 0 ? Math.min(1, Math.max(0, (UPRIGHT - a) / (UPRIGHT - FLAT))) : 0;   // exactly 0 = a pen that does not tell
  }
  const sideWidth = s => s.w * 5 + 0.012;   // how wide the side of the lead is, in unit widths
  const shaded = s => s.pts.some(q => q[3] > 0.4);   // holding still after shading does not turn it into a clean shape
  const ease = t => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
  const halfAt = (s, q) => (s.tool === 'pencil' && q[3] ? Math.max(s.w, s.w + (sideWidth(s) - s.w) * ease(q[3])) : s.w) / 2;   // half the width at a point

  // A stroke is a list of points [x, y] or, from a stylus, [x, y, pressure]. It is drawn as a chain of
  // pieces: a straight start, quadratic curves through each point (from midpoint to midpoint), a straight
  // end. With pressure each piece gets its own width, so Pencil writing thickens and thins like ink.
  const widthAt = q => (q == null ? 1 : Math.min(1.9, Math.max(0.6, 0.55 + 1.5 * q)));
  /* The pencil. Graphite leaves a see-through line: its rim only touches the high spots of the paper, its middle covers nearly
     everything. So a stroke is painted in three coats, from a wide one that takes on much of the paper's grain to a narrow core
     that takes on little of it; pressing harder widens the inner ones, which makes the line darker. Each coat of a stroke is one filled
     outline, so the line does not darken where its own pieces meet, but crossing strokes do darken, as on paper. The grain
     belongs to the page: erasing part of a stroke does not move it. */
  // how dark; its share of the way from the full width to the core's; how much the grain takes away at most, and between which heights of the paper
  const COATS = [{ at: 0.42, in: 0, grain: [0.7, 0, 1] }, { at: 0.48, in: 0.5, grain: [0.55, 0.1, 1] }, { at: 0.55, in: 1, grain: [0.4, 0.2, 1] },
    // the side of the lead: `side` = from which to which pressure (0 to 1) the coat grows to `to` of the band's width. Many faint coats,
    // one after the other, so that a light touch shows no dark line in the middle
    { at: 0.13, side: [-1, 0], to: 1, grain: [0.6, 0, 1] }, { at: 0.14, side: [-0.6, 0.15], to: 0.9, grain: [0.6, 0, 1] },
    { at: 0.13, side: [0.05, 0.35], to: 0.94, grain: [0.55, 0.05, 1] }, { at: 0.15, side: [0.25, 0.65], to: 0.9, grain: [0.5, 0.1, 1] },
    { at: 0.18, side: [0.5, 1], to: 0.86, grain: [0.45, 0.15, 1] }];
  const TILE = 144;   // size of the grain's tile in px
  const leadWidth = q => (q == null ? 1 : Math.min(1.4, 0.8 + 0.6 * q));
  const leadCore = q => (q == null ? 0.55 : Math.min(0.94, 0.2 + 0.95 * q));   // the core's share of the width
  const coatWidth = (coat, q) => 1 - coat.in * (1 - leadCore(q));
  const noise = {}, grains = new Map();
  function noiseAt(k) {   // the paper's height at each device pixel of the tile (k px per CSS px), as ranks from 0 to 1
    if (noise[k]) return noise[k];
    const n = Math.round(TILE * k), v = new Float32Array(n * n);
    let seed = 689;
    const rnd = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    for (const [m, amp] of [[TILE * 2, 0.4], [TILE, 0.6], [TILE / 2, 0.4]]) {   // bumps of half a px, 1 px and, faintly, 2 px; all repeat with the tile
      const g = Float32Array.from({ length: m * m }, rnd);
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        const u = x * m / n, w = y * m / n, i = Math.floor(u), j = Math.floor(w), a = u - i, b = w - j, i1 = (i + 1) % m, j1 = (j + 1) % m;
        v[y * n + x] += amp * ((g[j * m + i] * (1 - a) + g[j * m + i1] * a) * (1 - b) + (g[j1 * m + i] * (1 - a) + g[j1 * m + i1] * a) * b);
      }
    }
    const rank = new Float32Array(n * n);
    Uint32Array.from(v.keys()).sort((a, b) => v[a] - v[b]).forEach((i, r) => (rank[i] = r / (n * n)));
    return (noise[k] = { n, rank });
  }
  function grain(ctx, k, coat) {   // what the paper takes away from a coat: a tile whose alpha is the share removed
    const key = k + '|' + coat;
    let pat = grains.get(key);
    if (pat) return pat;
    const { n, rank } = noiseAt(k), [most, lo, hi] = COATS[coat].grain, cv = document.createElement('canvas');   // a canvas of its own for each: Safari mixes up shared ones
    cv.width = cv.height = n;
    const c = cv.getContext('2d'), im = c.createImageData(n, n);
    for (let i = 0; i < rank.length; i++) { const t = Math.min(1, Math.max(0, (rank[i] - lo) / (hi - lo))); im.data[i * 4 + 3] = 255 * most * t * t * (3 - 2 * t); }
    c.putImageData(im, 0, 0);
    pat = ctx.createPattern(cv, 'repeat');
    if (pat) grains.set(key, pat);
    return pat;
  }
  // Strokes painted at their tip while they are drawn: see-through ones and dashed or dotted ones. (The solid pen just adds its new pieces.)
  const byTip = s => !s.sh && !s.poly && !s.img && (s.tool === 'pencil' || onePath(s));
  // What painting a stroke needs, in px of a unit W px wide: the box around it, the points along it (S), and a pencil's
  // outlines (coats) or the path of a line of one width. Kept until the stroke changes; one that got longer is only extended.
  const made = new WeakMap();
  function madeOf(s, W) {
    let m = made.get(s);
    if (m && m.W === W && m.p === s.pts && m.n === s.pts.length) return m;
    if (!m || m.W !== W || m.p !== s.pts || m.n > s.pts.length) made.set(s, m = { W, p: s.pts });
    m.n = s.pts.length; m.edge = edgeOf(s, s.pts, W); m.box = boxOf(s.pts, m.edge, W); m.path = null;
    if (byTip(s) && m.n) {
      samples(m); m.r = s.w * W / 2;
      if (s.tool === 'pencil' && !s.dash) { m.coats = []; m.side = sideWidth(s) * W / 2; m.tilted = s.pts.some(q => q[3]); }
    }
    return m;
  }
  const edgeOf = (s, pts, W) => W * pts.reduce((a, q) => (q[3] ? Math.max(a, halfAt(s, q)) : a), s.w);
  // Half the width of coat n at a point of S. As the pencil tilts, the tip's coats thin out and the side's take over.
  function coatHalf(m, n, q) {
    const c = COATS[n], t = q[3] || 0;
    if (!c.side) return t >= 0.7 ? 0 : m.r * leadWidth(q[2]) * coatWidth(c, q[2]) * (1 - ease(t / 0.7));
    if (!t) return 0;
    const p = q[2] == null ? 0.4 : Math.min(1, Math.max(0, (q[2] - 0.04) / 0.7));
    return (m.r + (m.side - m.r) * ease(t)) * c.to * ease((p - c.side[0]) / (c.side[1] - c.side[0]));
  }
  const newCoat = (m, n, S, P) => ribbon(S, q => coatHalf(m, n, q), P);
  // Runs of the points S that pass a test, with a few points more at each end.
  function runs(S, ok, each) {
    let from = -1;
    for (let i = 0; i <= S.length; i++) {
      const yes = i < S.length && ok(S[i]);
      if (yes && from < 0) from = i;
      if (!yes && from >= 0) { each(S.slice(Math.max(0, from - 2), i + 2)); from = -1; }
    }
  }
  const nearTo = (spot, g) => s => s[0] > spot[0] - g && s[0] < spot[2] + g && s[1] > spot[1] - g && s[1] < spot[3] + g;
  // The outline of coat n; of a long line only the parts near `spot`, a box in px, so that the line being drawn costs the same
  // however long it gets.
  function coatOf(m, n, spot) {
    const part = spot && m.S.length >= 60;
    if (m.coats[n]) return m.coats[n];
    const P = new Path2D(), near = part ? nearTo(spot, m.edge + 4) : () => true;
    if (!part && !m.tilted) newCoat(m, n, m.S, P);
    else runs(m.S, s => near(s) && (!m.tilted || coatHalf(m, n, s) > 0.02), S => newCoat(m, n, S, P));
    if (!part) m.coats[n] = P;
    return P;
  }
  // The path of a freehand line of one width, to be stroked at once: a highlighter, or the dashes of a dashed or dotted line. The
  // dashes are measured out here, not by the canvas, so that a part of the line can be painted without measuring it all.
  function pathOf(m, s, spot) {
    if (m.path) return m.path;
    const part = spot && m.S.length >= 60, near = part ? nearTo(spot, m.edge + 4) : () => true, P = new Path2D(), S = m.S;
    if (!s.dash) {
      runs(S, near, R => R.forEach((q, i) => (i ? P.lineTo(q[0], q[1]) : P.moveTo(q[0], q[1]))));
    } else {
      const w = 2 * m.r, k = 0.005 * m.W, on = s.dash === 'dash' ? 1.6 * w + k : 0.1, all = s.dash === 'dash' ? 4 * w + 2 * k : 1.6 * w + 0.7 * k;
      let at = ((s.off || 0) * m.W) % all, down = false;   // how far into a dash and its gap; whether the path is in this dash
      for (let i = 1; i < S.length; i++) {
        const a = S[i - 1], b = S[i], d = Math.hypot(b[0] - a[0], b[1] - a[1]), show = near(a) || near(b);
        let x = 0;
        while (x < d) {
          const ink = at < on, step = Math.min(d - x, (ink ? on : all) - at), to = x + step;
          if (ink && show) {
            if (!down) P.moveTo(a[0] + (b[0] - a[0]) * x / d, a[1] + (b[1] - a[1]) * x / d);
            P.lineTo(a[0] + (b[0] - a[0]) * to / d, a[1] + (b[1] - a[1]) * to / d); down = true;
          } else down = false;
          x = to; at += step;
          if (at >= all - 1e-9) at = 0;
          else if (ink && at >= on - 1e-9) { at = on; down = false; }
          if (step < 1e-9 && x < d) x += 1e-6;
        }
      }
    }
    if (!part) m.path = P;
    return P;
  }
  function boxOf(p, w, W) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    p.forEach(q => { x0 = Math.min(x0, q[0]); y0 = Math.min(y0, q[1]); x1 = Math.max(x1, q[0]); y1 = Math.max(y1, q[1]); });
    return [x0 * W - w - 2, y0 * W - w - 2, x1 * W + w + 2, y1 * W + w + 2];
  }
  const meet = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
  // Points along a freehand stroke, about 1.5 px apart: [x, y, pressure, tilt], in m.S. Only the last piece of a stroke changes when
  // it gets longer, so the points before it (m.keep of them, up to piece m.next) stay.
  function samples(m) {
    const p = m.p, W = m.W, n = pieceCount(p), half = (a, b) => (a == null || b == null ? null : (a + b) / 2);
    if (!m.S) { m.S = [[p[0][0] * W, p[0][1] * W, p[0][2], p[0][3] || 0]]; m.keep = 1; m.next = 0; }
    const out = m.S;
    out.length = m.keep;
    for (let i = m.next; i < n; i++) {
      const [a, c, b] = piece(p, i), last = i === n - 1, end = p[p.length - 1], from = out[out.length - 1];
      if (last) { m.next = i; m.keep = out.length; }
      const q0 = from[2], q2 = last ? end[2] : half(p[i][2], p[i + 1][2]), t0 = from[3], t2 = last ? end[3] || 0 : ((p[i][3] || 0) + (p[i + 1][3] || 0)) / 2;
      const steps = Math.max(1, Math.min(200, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) * W / 1.5)));
      for (let j = 1; j <= steps; j++) {
        const t = j / steps, u = 1 - t, xy = c ? [0, 1].map(d => u * u * a[d] + 2 * u * t * c[d] + t * t * b[d]) : [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        out.push([xy[0] * W, xy[1] * W, q0 == null || q2 == null ? null : q0 + (q2 - q0) * t, t0 + (t2 - t0) * t]);
      }
    }
  }
  // The outline of a line through the points S that is 2 * rad(point) wide, added to the path P, to be filled. It is a band along the line; at a
  // turn too tight for the band to follow, the band stops and a new one starts, with a disc between them. All parts run the
  // same way round, so where they overlap the fill stays whole.
  function ribbon(S, rad, P) {
    const N = S.length;
    const disc = (s, r) => { P.moveTo(s[0] + r, s[1]); P.arc(s[0], s[1], r, 0, 2 * Math.PI, true); };
    let A = [], B = [];
    const stop = () => {
      if (A.length > 1) { A.forEach((q, i) => (i ? P.lineTo(q[0], q[1]) : P.moveTo(q[0], q[1]))); for (let i = B.length - 1; i >= 0; i--) P.lineTo(B[i][0], B[i][1]); P.closePath(); }
      A = []; B = [];
    };
    const unit = (a, b) => { const x = b[0] - a[0], y = b[1] - a[1], d = Math.hypot(x, y); return d ? [x / d, y / d] : null; };
    disc(S[0], rad(S[0]));
    let t = [1, 0];
    for (let i = 0; i < N; i++) {
      const s = S[i], r = rad(s);
      t = unit(S[Math.max(0, i - 1)], S[Math.min(N - 1, i + 1)]) || t;
      const a = [s[0] - t[1] * r, s[1] + t[0] * r], b = [s[0] + t[1] * r, s[1] - t[0] * r];
      if (A.length) {
        const o = S[i - 1], d = unit(o, s);
        if (!d) continue;
        const pa = A[A.length - 1], pb = B[B.length - 1];
        if ((a[0] - pa[0]) * d[0] + (a[1] - pa[1]) * d[1] < 0 || (b[0] - pb[0]) * d[0] + (b[1] - pb[1]) * d[1] < 0) {
          const e = rad(o);
          stop(); disc(o, e); disc(s, r);
          A = [[o[0] - d[1] * e, o[1] + d[0] * e], [s[0] - d[1] * r, s[1] + d[0] * r]]; B = [[o[0] + d[1] * e, o[1] - d[0] * e], [s[0] + d[1] * r, s[1] - d[0] * r]];
          stop();
        }
      }
      A.push(a); B.push(b);
    }
    stop();
    if (N > 1) disc(S[N - 1], rad(S[N - 1]));
    return P;
  }
  // Paint pencil strokes that follow each other. A coat of all of them goes on a helper canvas, the grain is taken out of it
  // there once, and the result goes on the layer: in Safari, painting each line through a grain takes ten times as long.
  // `clip` = the part of the layer to paint, in its pixels. Bands keep the helper canvas small on a long page.
  // The spot under a moving pencil has small helpers of its own, one for each coat, because Safari copies a whole canvas to draw a part of it.
  const helpers = [], BAND = 1024, SPOT = 320;
  function helperOf(i, w, h) {
    const c = helpers[i] || (helpers[i] = document.createElement('canvas').getContext('2d')), cv = c.canvas;
    if (cv.width < w || cv.height < h) { cv.width = Math.max(cv.width, w); cv.height = Math.max(cv.height, h); }
    return c;
  }
  function paintLead(ctx, list, W, clip) {
    const T = ctx.getTransform(), k = T.a, cw = ctx.canvas.width, ch = ctx.canvas.height, inks = list.map(s => [s, madeOf(s, W), css(s.color)]);
    const px = b => [b[0] * k + T.e, b[1] * k + T.f, b[2] * k + T.e, b[3] * k + T.f], boxes = inks.map(([, m]) => px(m.box));
    const lim = clip || [0, 0, cw, ch], low = d => Math.min(...boxes.map(b => b[d])), high = d => Math.max(...boxes.map(b => b[d]));
    const x0 = Math.max(0, lim[0], Math.floor(low(0))), x1 = Math.min(cw, lim[2], Math.ceil(high(2))), y0 = Math.max(0, lim[1], Math.floor(low(1))), y1 = Math.min(ch, lim[3], Math.ceil(high(3)));
    if (x1 <= x0 || y1 <= y0) return;
    const w = x1 - x0, small = w <= SPOT && y1 - y0 <= SPOT, dots = k > 1.5 ? 2 : 1;
    const spot = clip && [(x0 - T.e) / k, (y0 - T.f) / k, (x1 - T.e) / k, (y1 - T.f) / k];
    const tile = noiseAt(dots).n, off = (e, a) => (((Math.round(e) - a) % tile) + tile) % tile;
    ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1;
    for (let y = y0; y < y1; y += BAND) {
      const hh = Math.min(BAND, y1 - y), here = inks.filter((_, i) => meet(boxes[i], [x0, y, x1, y + hh]));
      if (!here.length) continue;
      const side = here.some(([, m]) => m.tilted);
      COATS.forEach((coat, n) => {
        if (coat.side && !side) return;
        const h = small ? helperOf(n + 1, SPOT, SPOT) : helperOf(0, w, Math.min(BAND, y1 - y0));
        h.setTransform(1, 0, 0, 1, 0, 0); h.globalCompositeOperation = 'source-over'; h.globalAlpha = 1;
        h.clearRect(0, 0, w, hh);
        h.setTransform(k, 0, 0, k, T.e - x0, T.f - y); h.globalAlpha = coat.at;
        here.forEach(([s, m, color]) => {
          if (coat.side && !m.tilted) return;
          h.fillStyle = h.strokeStyle = color;
          if (m.coats) h.fill(coatOf(m, n, spot)); else trace(h, s, W, coatWidth(coat), spot);
        });
        const ox = off(T.e, x0), oy = off(T.f, y);
        h.setTransform(1, 0, 0, 1, ox - tile, oy - tile); h.globalCompositeOperation = 'destination-out'; h.globalAlpha = 1;
        h.fillStyle = grain(h, dots, n); h.fillRect(0, 0, w + tile, hh + tile);
        ctx.drawImage(h.canvas, 0, 0, w, hh, x0, y, w, hh);
      });
    }
    ctx.restore();
  }
  const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  function piece(p, i) {   // piece i of a stroke with n > 1 points: [from, control|null, to, pressure]
    const n = p.length;
    if (i === 0) return [p[0], null, n > 2 ? mid(p[0], p[1]) : p[1], p[0][2]];
    if (i >= n - 1) return [mid(p[n - 2], p[n - 1]), null, p[n - 1], p[n - 1][2]];
    return [mid(p[i - 1], p[i]), p[i], mid(p[i], p[i + 1]), p[i][2]];
  }
  // Pieces from..to-1 of a pen stroke, batched into one path while the width stays the same.
  function drawPieces(ctx, s, W, from, to) {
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
  /* A pasted picture is a mark { tool: 'pic', img, w: 0, pts }: the points go around its corners, from the top left back to it, so it
     moves, grows and turns like a line. The eraser and the styles leave it alone. The picture itself is kept by js/ink-pics.js. */
  const PICS = window.InkPics, TXT = window.InkText;
  function drawPic(ctx, s, W) {
    const [a, b, c, d] = s.pts, im = PICS.get(s.img);
    ctx.save();
    if (im) {
      const w = im.naturalWidth / W, h = im.naturalHeight / W;
      ctx.transform((b[0] - a[0]) / w, (b[1] - a[1]) / w, (d[0] - a[0]) / h, (d[1] - a[1]) / h, a[0] * W, a[1] * W);
      ctx.imageSmoothingQuality = 'high'; ctx.drawImage(im, 0, 0);
    } else {   // still being read, or drawn in another browser
      ctx.strokeStyle = css('--ink-2'); ctx.lineWidth = 1; ctx.setLineDash([5, 5]); ctx.beginPath();
      [a, b, c, d].forEach(p => ctx.lineTo(p[0] * W, p[1] * W)); ctx.closePath(); ctx.stroke();
    }
    ctx.restore();
  }
  // The inside of a closed shape, under its line: see-through, so that the words below it can be read, or solid.
  function paintFill(ctx, s, W, a) {
    ctx.save(); ctx.fillStyle = css(s.fill); ctx.globalAlpha *= a;
    ctx.beginPath(); s.pts.forEach((v, i) => (i ? ctx.lineTo(v[0] * W, v[1] * W) : ctx.moveTo(v[0] * W, v[1] * W))); ctx.fill(); ctx.restore();
  }
  const filled = s => !!s.fill && closed(s), fillOf = s => (s.solid ? 1 : 0.28);
  function drawStroke(ctx, s, W, spot) {
    if (s.img) { drawPic(ctx, s, W); return; }
    if (s.tool === 'text') { TXT.draw(ctx, s, W, css); return; }
    ctx.save();
    ctx.strokeStyle = css(s.color);
    if (s.tool === 'hl') ctx.globalAlpha = 0.35;
    if (s.tool === 'hl' && (filled(s) || (!s.sh && !s.poly && s.pts.length > 1 && madeOf(s, W).S.length > 60))) { washOf(ctx, s, W, spot); ctx.restore(); return; }
    if (filled(s)) paintFill(ctx, s, W, fillOf(s));
    trace(ctx, s, W, 1, spot);
    ctx.restore();
  }
  // Safari strokes a long path in parts, and see-through color is darker where two parts meet. So a long highlight is
  // painted solid on a helper canvas first, and laid down see-through in one go. So is a filled one: its line and its inside overlap.
  function washOf(ctx, s, W, spot) {
    const T = ctx.getTransform(), k = T.a, b = madeOf(s, W).box, lim = spot ? [Math.max(b[0], spot[0]), Math.max(b[1], spot[1]), Math.min(b[2], spot[2]), Math.min(b[3], spot[3])] : b;
    const x0 = Math.max(0, Math.floor(lim[0] * k + T.e)), x1 = Math.min(ctx.canvas.width, Math.ceil(lim[2] * k + T.e)), y0 = Math.max(0, Math.floor(lim[1] * k + T.f)), y1 = Math.min(ctx.canvas.height, Math.ceil(lim[3] * k + T.f));
    if (x1 <= x0 || y1 <= y0) return;
    const w = x1 - x0;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    for (let y = y0; y < y1; y += BAND) {
      const hh = Math.min(BAND, y1 - y), h = helperOf(9, w, hh);
      h.setTransform(1, 0, 0, 1, 0, 0); h.globalCompositeOperation = 'source-over'; h.globalAlpha = 1; h.clearRect(0, 0, w, hh);
      h.setTransform(k, 0, 0, k, T.e - x0, T.f - y); h.strokeStyle = ctx.strokeStyle;
      if (filled(s)) paintFill(h, s, W, 1);
      trace(h, s, W, 1, spot);
      ctx.drawImage(h.canvas, 0, 0, w, hh, x0, y, w, hh);
    }
  }
  function trace(ctx, s, W, thin, spot) {   // the line of a stroke in the color set, `thin` times its width; with `spot` at least the part in that box
    const p = s.pts;
    if (!p.length) return;
    ctx.save();
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    if (isAxes(s)) {   // each kind of line in one go, so that the see-through grid is no darker where its lines cross
      const A = SH.axes(s.sh), lines = list => { ctx.beginPath(); list.forEach(l => l.forEach((v, i) => (i ? ctx.lineTo(v[0] * W, v[1] * W) : ctx.moveTo(v[0] * W, v[1] * W)))); ctx.stroke(); }, w = s.w * W * thin;
      if (A.grid.length) { ctx.save(); ctx.globalAlpha *= 0.35; ctx.lineWidth = Math.max(0.7, Math.min(2, 0.4 * w)); lines(A.grid); ctx.restore(); }
      ctx.lineWidth = Math.max(0.8, 0.6 * w); lines(A.ticks);
      ctx.lineWidth = w; lines(A.heads); setDash(ctx, s, W); lines(A.lines);
    } else if (s.sh || s.poly) {   // straight sides and sharp corners, one width
      ctx.lineWidth = s.w * W * thin;
      const line = q => { ctx.beginPath(); q.forEach((v, i) => (i ? ctx.lineTo(v[0] * W, v[1] * W) : ctx.moveTo(v[0] * W, v[1] * W))); ctx.stroke(); };
      if (s.dash && s.sh && s.sh.h) { const n = s.sh.both ? 3 : 0; line(p.slice(-3)); if (n) line(p.slice(0, 3)); setDash(ctx, s, W); line(p.slice(n, -3)); }   // the head of an arrow stays solid
      else { setDash(ctx, s, W); line(p); }
    } else if (p.length === 1) {
      ctx.lineWidth = s.w * W * widthAt(p[0][2]) * thin;
      ctx.beginPath(); ctx.moveTo(p[0][0] * W, p[0][1] * W); ctx.lineTo(p[0][0] * W + 0.1, p[0][1] * W); ctx.stroke();
    } else if (onePath(s)) {
      ctx.lineWidth = s.w * W * thin;
      ctx.stroke(pathOf(madeOf(s, W), s, spot));
    } else drawPieces(ctx, s, W, 0, pieceCount(p));
    ctx.restore();
  }
  // All the strokes of a layer, in the order they were drawn. Pencil strokes are painted together (`run`); a stroke of another
  // tool waits (`over`) until a later pencil stroke crosses it. With `clip`, only that part of the layer, in its pixels.
  function drawAll(ctx, list, W, clip) {
    let run = [], over = [];
    const T = ctx.getTransform(), part = clip && [(clip[0] - T.e) / T.a, (clip[1] - T.f) / T.a, (clip[2] - T.e) / T.a, (clip[3] - T.f) / T.a];
    const flush = () => { if (run.length) paintLead(ctx, run, W, clip); over.forEach(s => drawStroke(ctx, s, W, part)); run = []; over = []; };
    ctx.save();
    if (clip) { ctx.beginPath(); ctx.rect(part[0], part[1], part[2] - part[0], part[3] - part[1]); ctx.clip(); }
    list.forEach(s => {
      if (!s.pts.length) return;
      const box = madeOf(s, W).box;
      if (part && !meet(box, part)) return;
      if (s.tool === 'pencil' && filled(s)) { flush(); paintFill(ctx, s, W, fillOf(s)); }
      if (s.tool === 'pencil') { if (over.some(o => meet(madeOf(o, W).box, box))) flush(); run.push(s); }
      else if (run.length) over.push(s);
      else drawStroke(ctx, s, W, part);
    });
    flush();
    ctx.restore();
  }

  function redraw(L) {
    groupSoon();
    settle(L);
    if (sel && sel.L === L && sel.s.hid) select(L, null);
    if (!sizeLayer(L)) return;
    wipe(L);
    drawAll(L.ctx, seen(L.unit), L.w);
    if (far && far.key === keyOf(L.unit) && far.s.pts.length) drawAll(L.ctx, [far.s], L.w);   // a line being drawn in the other window
    const s = selOn(L);
    if (s) drawHandles(L, s);
    if (typing && typing.L === L) typing.ed.place(L.w, roomFor(L, typing.s));   // another window size
    tellList(L);
    if (active && active.L === L && active.cur && active.cur.pts) L.again();   // the line being drawn is not among the strokes yet
  }
  /* ---------- two windows (presenter view, presenter.html; instructor, Dec 2026) ----------
     The slide in the presenter window and the one the class sees are two pages of the site. Storage brings them together, but
     only after a pause in the writing. So with state.share set, a slide's list of marks is sent as soon as it changes, a line
     while it is being drawn, and the laser. What comes in goes through Ink.hear. */
  let far = null;    // { key, s }: the line under way in the other window
  let sentN = -1, sentCur = null, listT = 0, listAt = -1e9;
  const told = new Map();   // "mode:unitId" -> the text of the list last sent or heard
  function tellList(L, now) {
    if (!state.share || !L.unit.offsetWidth || !document.documentElement.classList.contains('slides')) return;
    clearTimeout(listT);
    const wait = now ? 0 : 60 - (performance.now() - listAt);
    if (wait > 0) { listT = setTimeout(() => tellList(L, true), wait); return; }
    const key = keyOf(L.unit), text = JSON.stringify(strokes(L.unit)), was = told.has(key) ? told.get(key) : kept.get(key) || '[]';
    listAt = performance.now();
    if (text === was) return;
    told.set(key, text); state.share({ list: key, text });
  }
  function tellLine(L, cur) {   // the new points of the line under way; all of them once it has become a clean shape
    if (!state.share || !cur.pts || !document.documentElement.classList.contains('slides')) return;
    if (cur !== sentCur || cur.sh || cur.pts.length < sentN) { sentCur = cur; sentN = 0; }
    if (sentN === cur.pts.length) return;
    const m = { line: keyOf(L.unit), at: sentN, pts: cur.pts.slice(sentN) };
    if (!sentN) m.s = { tool: cur.tool, color: cur.color, w: cur.w, dash: cur.dash, sh: cur.sh, fill: cur.fill, solid: cur.solid };
    sentN = cur.pts.length; state.share(m);
  }
  const layerOf = key => state.layers.find(L => L.unit.isConnected && keyOf(L.unit) === key);
  function hear(m) {
    if (m.laser) { laserFrom(m.laser); return; }
    const key = m.line || m.list, L = layerOf(key);
    if (m.line) {
      if (!m.at) far = { key, s: Object.assign({}, m.s, { pts: [] }), hide: m.hide };
      if (!far || far.key !== key || far.s.pts.length !== m.at) return;   // its start was missed: the whole list comes when it is done
      far.s = Object.assign({}, far.s, { pts: far.s.pts.concat(m.pts) });   // a new object: what is known of its outline starts over
    } else {
      if ((active && active.L === L) || (typing && typing.key === key)) return;   // drawing or typing here at the same moment: storage sorts it out
      let v; try { v = JSON.parse(m.text); } catch (e) { return; }
      if (far && far.key === key) far = null;
      if (v.length) { state.store[key] = v; kept.set(key, m.text); } else { delete state.store[key]; kept.delete(key); }
      heard.set(key, { text: v.length ? m.text : undefined, t: performance.now() }); told.set(key, m.text);
      if (group && group.list.some(g => g.key === key)) setGroup(null);
      if (sel && sel.key === key) select(sel.L, null);
      state.onChange();
    }
    if (L) redraw(L);
  }

  const redrawAll = () => {
    if (typing && (!typing.L.unit.isConnected || !typing.L.unit.offsetWidth || typing.key !== keyOf(typing.L.unit) || document.documentElement.classList.contains('printing'))) endText();   // another slide, the other view, or on paper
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
    if (p.length > 2 && (a[3] || b[3])) p.push(Math.round(((a[3] || 0) + ((b[3] || 0) - (a[3] || 0)) * t) * 100) / 100);
    return p;
  };
  // What is left of a stroke outside a circle: a list of strokes. A piece of a shape keeps its sharp corners (`poly`) but is
  // no longer a shape with handles; a dashed piece keeps its dashes where they were (`off`: how far into the line it starts).
  // rubber = the circle's own radius; the line's half width is added to it, for a shaded line at each place its own.
  function cut(s, x, y, rubber, least) {
    const tilted = s.pts.some(q => q[3]), near = (a, b) => rubber + (tilted ? Math.max(halfAt(s, a), halfAt(s, b)) : s.w / 2);
    const p = s.pts, runs = [], solid = !!(s.dash && s.sh && s.sh.h), neck = p.length - 3, tail = solid && s.sh.both ? 3 : 0;   // tail: where the shaft begins after a head at the start
    let run = null, len = s.off || 0, head = !!tail;
    const start = (q, at) => { run = { pts: [q], off: at, head }; };
    const stop = () => { if (run) runs.push(run); run = null; };
    if (Math.hypot(p[0][0] - x, p[0][1] - y) >= near(p[0], p[1])) start(p[0], len);
    for (let k = 1; k < p.length; k++) {
      const a = p[k - 1], b = p[k], r = near(a, b);
      if (tilted && !run && Math.hypot(a[0] - x, a[1] - y) >= r) start(a, len);   // inside for the wider piece before, outside for this one
      const dx = b[0] - a[0], dy = b[1] - a[1], fx = a[0] - x, fy = a[1] - y, d = Math.hypot(dx, dy);
      const seam = solid && (k === neck || (tail && k === tail));
      if (seam) { stop(); head = k === neck; }   // the solid head of a dashed arrow becomes a piece of its own
      const B = (fx * dx + fy * dy) / (d * d || 1), D = B * B - (fx * fx + fy * fy - r * r) / (d * d || 1), t0 = -B - Math.sqrt(D), t1 = -B + Math.sqrt(D);
      if (seam) { /* the line from the shaft to the barb is not drawn */ }
      else if (!d || !(D > 0) || t0 >= 1 || t1 <= 0) { if (run) run.pts.push(b); }
      else {
        if (t0 > 0 && run) run.pts.push(lerp(a, b, t0));
        stop();
        if (t1 < 1) { start(lerp(a, b, t1), len + d * t1); run.pts.push(b); }
      }
      len = seam && k === tail ? s.off || 0 : len + d;
      if (seam && Math.hypot(b[0] - x, b[1] - y) >= r) start(b, len);   // (a shape is never shaded: r stays the same)
    }
    stop();
    // a closed shape starts and ends at the same corner: one piece runs through it
    if (s.sh && !s.sh.a && !s.dash && runs.length > 1 && runs[0].pts[0] === p[0] && runs[runs.length - 1].pts.slice(-1)[0] === p[p.length - 1]) {
      const z = runs.pop(); runs[0] = { pts: z.pts.concat(runs[0].pts.slice(1)), off: 0 };
    }
    const size = q => q.reduce((n, v, i) => n + (i ? Math.hypot(v[0] - q[i - 1][0], v[1] - q[i - 1][1]) : 0), 0);
    return runs.filter(q => size(q.pts) > least).map(q => {
      const o = { tool: s.tool, color: s.color, w: s.w, pts: q.pts };
      if (s.an) { o.an = s.an; if (s.dy) o.dy = s.dy; }   // the pieces stay together
      if (s.gr) o.gr = s.gr;   // and in their group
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
      if (boxed(s) || s.hid) { next.push(s); return; }
      const p = s.pts, r = width / 2 / L.w;  // plus half the line's width: the ends left over are round, so the ink itself stops at the eraser's edge
      let hit = p.length === 1 && Math.hypot(x - p[0][0], y - p[0][1]) < r + halfAt(s, p[0]) - eps;
      for (let k = 1; !hit && k < p.length; k++) hit = segDist(x, y, p[k - 1], p[k]) < r + Math.max(halfAt(s, p[k - 1]), halfAt(s, p[k])) - eps;
      if (!hit) { next.push(s); return; }
      if (mode !== 'whole' && isAxes(s)) { job.kept = true; next.push(s); return; }   // a curve on axes can be corrected without cutting them; "Whole strokes" takes them away
      changed = true;
      if (mode !== 'whole' && p.length > 1) next.push(...cut(s, x, y, r, Math.max(1.5 / L.w, s.w * 0.4)));
    });
    if (!changed) return false;
    if (!job.undo) { job.undo = { type: 'clear', items: [] }; record(job.undo); }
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
    const x = e.clientX - d / 2, y = e.clientY - d / 2;
    ringEl.hidden = false; ringEl.style.cssText = `width:${d}px;height:${d}px;left:${x}px;top:${y}px`;
    const r = ringEl.getBoundingClientRect();   // zoomed with two fingers, what is fixed to the window is not where its left and top say
    if (Math.abs(r.left - x) + Math.abs(r.top - y) > 1) ringEl.style.translate = `${x - r.left}px ${y - r.top}px`;
  }
  function eraserPointer() {
    const d = state.style.er.width, c = d / 2 + 2, o = (w, col) => `<circle cx="${c}" cy="${c}" r="${d / 2}" fill="none" stroke="${col}" stroke-width="${w}"/>`;
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${d + 4}" height="${d + 4}">${o(3, '#fff')}${o(1.3, '#222')}</svg>`;
    document.documentElement.style.setProperty('--er-pointer', `url("data:image/svg+xml,${encodeURIComponent(svg)}") ${c} ${c}, cell`);
  }
  eraserPointer();

  /* ---------- selecting marks (instructor, Dec 2026: select, then copy, duplicate, move, delete, cut or style) ----------
     The 'select' tool. A tap picks the mark under it. A drag picks every mark that lies mostly inside: a box with the mouse, a
     loop with a pen or finger. What is picked can be dragged, resized and turned as one; app.js shows the buttons
     (state.onSelect). In the notes a pick may cover several subsections, so it is worked out in window px. Each action works
     on copies of the strokes and is one undo ('clear', which puts whole lists back). */
  let group = null;   // { list: [{ L, key, s }] }
  let clip = null;    // copied marks: { list, box, w, n, t }, in the unit widths of the layer they came from; or a picture: { pic: { id, w, h, nw, nh }, n, t }
  const PAD = 7;
  const isGrouped = s => !!group && group.list.some(g => g.s === s);
  // Window px of a point in unit widths: x + k * p[0], y + k * p[1].
  function mapOf(L) {
    if (!L.w) sizeLayer(L);
    const r = L.canvas.getBoundingClientRect(), s = r.width / (L.l + L.w + L.r);
    return { x: r.left + L.l * s, y: r.top + L.t * s, k: L.w * s };
  }
  const toWin = (m, p) => [m.x + m.k * p[0], m.y + m.k * p[1]];
  const shown = L => L.unit.isConnected && L.unit.offsetWidth > 0;
  // A copy of stroke s, resized by f and turned by a around c, then moved by d: all in unit widths.
  function moved(s, c, f, a, d) {
    const C = Math.cos(a) * f, S = Math.sin(a) * f, o = Object.assign({}, s);
    loosen(o);
    const go = p => { const x = p[0] - c[0], y = p[1] - c[1]; return [r5(c[0] + x * C - y * S + d[0]), r5(c[1] + x * S + y * C + d[1])]; };
    if (s.sh) setShape(o, SH.shift(SH.rotate(SH.scale(s.sh, f, c), a, c), d[0], d[1]));
    else o.pts = s.pts.map(p => go(p).concat(p.slice(2)));   // with the pressure and tilt it has
    if (s.off) o.off = r5(s.off * f);
    if (s.tool === 'text') { o.size = r5(s.size * f); if (s.fix) o.fix = r5(s.fix * f); }
    return o;
  }
  // The box around marks, in window px: [left, top, right, bottom].
  function boundsOf(list) {
    const b = [Infinity, Infinity, -Infinity, -Infinity], maps = new Map();
    list.forEach(g => {
      if (!maps.has(g.L)) maps.set(g.L, mapOf(g.L));
      const m = maps.get(g.L);
      g.s.pts.forEach(p => { const [x, y] = toWin(m, p), w = halfAt(g.s, p) * m.k; b[0] = Math.min(b[0], x - w); b[1] = Math.min(b[1], y - w); b[2] = Math.max(b[2], x + w); b[3] = Math.max(b[3], y + w); });
    });
    return b;
  }
  const groupBox = () => { const b = boundsOf(group.list); return [b[0] - PAD, b[1] - PAD, b[2] + PAD, b[3] + PAD]; };
  const inPoly = (loop, x, y) => { let c = false; for (let i = 0, j = loop.length - 1; i < loop.length; j = i++) { const a = loop[i], b = loop[j]; if ((a[1] > y) !== (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) c = !c; } return c; };
  // The mark at a point of the window: the topmost, but a highlight only when no line is there.
  function markAt(p, slack) {
    let hl = null;
    for (const L of state.layers.filter(shown).reverse()) {
      const m = mapOf(L), x = (p[0] - m.x) / m.k, y = (p[1] - m.y) / m.k, list = seen(L.unit);
      for (let i = list.length - 1; i >= 0; i--) {
        const s = list[i], q = s.pts, r = slack / m.k;
        let hit = boxed(s) ? inPoly(q, x, y) : q.length === 1 && Math.hypot(x - q[0][0], y - q[0][1]) < r + halfAt(s, q[0]);
        for (let k = 1; !hit && k < q.length; k++) hit = segDist(x, y, q[k - 1], q[k]) < r + Math.max(halfAt(s, q[k - 1]), halfAt(s, q[k]));
        if (!hit) continue;
        const g = { L, key: keyOf(L.unit), s };
        if (s.tool !== 'hl') return g;
        hl = hl || g;
      }
    }
    return hl;
  }
  // A click beside the lines still means a mark (instructor, Dec 2026: "select marks does not work"): inside a closed shape, or
  // among the strokes of something small, such as a letter. The smallest of those around the point.
  function markAround(p) {
    let best = null, size = Infinity;
    state.layers.filter(shown).forEach(L => {
      const m = mapOf(L), x = (p[0] - m.x) / m.k, y = (p[1] - m.y) / m.k;
      seen(L.unit).forEach(s => {
        const q = s.pts, n = q.length; if (n < 2) return;
        const b = spanOf(s), w = (b[2] - b[0]) * m.k, h = (b[3] - b[1]) * m.k, e = 6 / m.k;
        const shut = isAxes(s) ? inPoly([[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => { const { c, r, t } = s.sh, X = i * r[0], Y = j * r[1]; return [c[0] + X * Math.cos(t) - Y * Math.sin(t), c[1] + X * Math.sin(t) + Y * Math.cos(t)]; }), x, y) : closed(s) && inPoly(q, x, y);
        if (!shut && (Math.max(w, h) > 120 || x < b[0] - e || x > b[2] + e || y < b[1] - e || y > b[3] + e)) return;
        if (w * h < size) { size = w * h; best = { L, key: keyOf(L.unit), s }; }
      });
    });
    return best;
  }
  // The marks of which at least half lies inside a loop, a list of points in window px; any = those it touches at all.
  function marksIn(loop, any) {
    const inside = (x, y) => inPoly(loop, x, y);
    const xs = loop.map(p => p[0]), ys = loop.map(p => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), out = [];
    state.layers.filter(shown).forEach(L => {
      const m = mapOf(L);
      seen(L.unit).forEach(s => {
        const q = s.pts.map(p => toWin(m, p));
        if (!q.some((p, i) => { const a = q[i - 1] || p; return Math.max(a[0], p[0]) >= x0 && Math.min(a[0], p[0]) <= x1 && Math.max(a[1], p[1]) >= y0 && Math.min(a[1], p[1]) <= y1; })) return;
        let all = 0, inn = 0;
        if (q.length === 1) { all = 1; inn = +inside(...q[0]); }
        for (let i = 1; i < q.length; i++) {
          const a = q[i - 1], b = q[i], len = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.max(1, Math.ceil(len / 6));
          for (let j = 0; j < n; j++) { const t = (j + 0.5) / n; all += len / n; if (inside(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)) inn += len / n; }
        }
        if (inn > 0 && (any || inn >= all / 2)) out.push({ L, key: keyOf(L.unit), s });
      });
    });
    return out;
  }
  // A single clean shape keeps its own handles (its ends, its bend, its sides); anything else gets the box of the group.
  const lone = () => (group && group.list.length === 1 && group.list[0].s.sh ? group.list[0] : null);
  // A single typed text: it can be moved, resized, turned and made wider or narrower with the text tool as well as with the select tool.
  const words = () => (group && group.list.length === 1 && group.list[0].s.tool === 'text' ? group.list[0] : null);
  // Marks grouped by the reader (instructor, Dec 31, 2026: "group and ungroup for selected items") are picked together, whichever of them
  // is tapped, and are then one thing: moved, resized, turned, styled, copied, deleted. Groups can be grouped again. The eraser still works line by line.
  const whole = () => !!group && group.list.length > 1 && !!topOf(group.list[0].s) && group.list.every(g => topOf(g.s) === topOf(group.list[0].s));   // one group and nothing else
  function withMates(list) {
    const ids = new Set(list.map(g => topOf(g.s)).filter(Boolean)), have = new Set(list.map(g => g.s));
    if (!ids.size) return list;
    return list.concat(...state.layers.filter(shown).map(L => seen(L.unit).filter(s => ids.has(topOf(s)) && !have.has(s)).map(s => ({ L, key: keyOf(L.unit), s }))));
  }
  const groupsIn = () => { const n = new Map(); group.list.forEach(g => { const t = topOf(g.s); if (t) n.set(t, (n.get(t) || 0) + 1); }); return new Set([...n.keys()].filter(t => n.get(t) > 1)); };   // a group of which one mark is left is none
  const canGroup = () => !!group && group.list.length > 1 && !whole();
  const newId = () => Math.random().toString(36).slice(2, 9);
  function bind() {
    if (!canGroup()) return 0;
    const job = fork(), id = newId();
    group.list.forEach(g => { g.s.gr = [id].concat(g.s.gr || []); loosen(g.s); });
    rehome(job);   // in the notes: into one subsection, tied to one block
    return regrouped();
  }
  function unbind() {
    const ids = group ? groupsIn() : new Set(); if (!ids.size) return 0;
    fork();
    group.list.forEach(g => { if (!ids.has(topOf(g.s))) return; if (g.s.gr.length > 1) g.s.gr = g.s.gr.slice(1); else delete g.s.gr; });
    return regrouped();
  }
  function regrouped() { const list = group.list; setGroup(list); layersOf(list).forEach(redraw); saved(); return list.length; }

  const picks = () => state.tool === 'select' || (state.tool === 'text' && !!words()) || whole();
  // It can also be picked while a pen or the shapes tool is in use: a shape just drawn, or tapped on its outline (instructor,
  // Dec 2026: whenever something is selected, its buttons are there). Drawing on lets go of it.
  const pickShape = (L, s) => setGroup([{ L, key: keyOf(L.unit), s }]);
  function setGroup(list, at) {
    if (group && !(list && list.length)) group.list.forEach(g => { g.L.canvas.style.cursor = ''; });
    group = list && list.length ? { list: withMates(list) } : null;
    const one = lone();
    if (one) { select(one.L, one.s); redraw(one.L); }
    else if (sel) { const L = sel.L; select(L, null); redraw(L); }
    paintGroup();
    state.onSelect(selInfo(), at);
  }
  // Every handle in the window, [x, y, radius]: the buttons keep off them (app.js, placeBar). Those of a tilted shape stand out of its box.
  function gripSpots() {
    const one = lone(), m = one && mapOf(one.L), R = id => (id === 'turn' || id === 'move' ? 11 : id === 'wide' ? 9 : 6.5);
    return (one ? handlesOf(one.L, one.s).filter(h => !h.hid).map(h => [h, toWin(m, [h.x / one.L.w, h.y / one.L.w])]) : gripsOf(groupBox()).map(h => [h, [h.x, h.y]])).map(([h, q]) => [q[0], q[1], R(h.id)]);
  }
  // For the buttons: how many marks, where they are, and the style they share ('' = they differ), for lines and for highlights.
  function selInfo() {
    if (!group) return null;
    const same = v => (v.every(x => x === v[0]) ? v[0] : ''), of = (n, l) => l.length && {
      n: l.length, kind: n, color: same(l.map(g => g.s.color)), dash: same(l.map(g => g.s.dash || 'solid')), width: same(l.map(g => Math.round(g.s.w * g.L.w * 2) / 2)),
      fill: l.some(g => closed(g.s)) ? same(l.filter(g => closed(g.s)).map(g => g.s.fill || 'none')) : null, solid: same(l.filter(g => filled(g.s)).map(g => (g.s.solid ? 1 : 0)))   // fill: null = nothing here can be filled
    };
    const axes = group.list.filter(g => isAxes(g.s)), lines = group.list.filter(g => g.s.tool !== 'hl' && !boxed(g.s)), b = groupBox(), text = group.list.filter(g => g.s.tool === 'text').map(g => textStyle(g.L, g.s));
    return { n: group.list.length, box: b, grips: gripSpots(), lone: !!lone(), words: !!words(), group: canGroup(), ungroup: groupsIn().size > 0, axes: axes.length && { n: axes.length, grid: axes.every(g => g.s.sh.grid) }, text: text.length ? Object.assign({ n: text.length }, ...Object.keys(text[0]).map(k => ({ [k]: same(text.map(t => t[k])) }))) : 0, line: of(lines.every(g => g.s.tool === 'pencil') ? 'pencil' : 'pen', lines), hl: of('hl', group.list.filter(g => g.s.tool === 'hl')) };
  }
  // Before a change: keep the lists as they are for undo, and put copies of the picked strokes in new lists.
  function fork() {
    const job = { type: 'clear', items: [] };
    group.list.forEach(g => { if (!job.items.some(i => i[0] === g.key)) { job.items.push([g.key, state.store[g.key]]); state.store[g.key] = state.store[g.key].slice(); } });
    group.list.forEach(g => { const l = state.store[g.key], i = l.indexOf(g.s); g.o = g.s; g.s = Object.assign({}, g.s); l[i] = g.s; if (sel && sel.s === g.o) sel.s = g.s; });
    record(job);
    return job;
  }
  const layersOf = list => new Set(list.map(g => g.L));
  const saved = () => { save(); state.onChange(); };
  // In the notes a mark belongs to the subsection it was moved to, so that it stays with the text there.
  function layerAt(y) { return state.layers.filter(shown).find(L => { const r = L.unit.getBoundingClientRect(); return y >= r.top && y < r.bottom; }) || null; }
  function rehome(job) {
    if (document.documentElement.classList.contains('slides')) return;
    const to = group.list.map(g => { const t = topOf(g.s), b = boundsOf(t ? group.list.filter(x => topOf(x.s) === t) : [g]); return layerAt((b[1] + b[3]) / 2); });   // a group goes as a whole
    group.list.forEach((g, i) => {
      const M = to[i];
      if (!M || M === g.L) return;
      const m = mapOf(g.L), n = mapOf(M), f = m.k / n.k, key = keyOf(M.unit), old = state.store[g.key];
      const s = moved(g.s, [0, 0], f, 0, [(m.x - n.x) / n.k, (m.y - n.y) / n.k]);
      s.w = g.s.w * f;
      if (!job.items.some(i => i[0] === key)) { job.items.push([key, strokes(M.unit)]); state.store[key] = strokes(M.unit).slice(); }
      const was = old.indexOf(g.s); if (was >= 0) old.splice(was, 1);   // gone already when undo ran during the drag
      state.store[key].push(s);
      Object.assign(g, { L: M, key, s });
    });
  }
  function removeGroup() {
    if (!group) return 0;
    const list = group.list, job = { type: 'clear', items: [] }, gone = new Set(list.map(g => g.s));
    new Set(list.map(g => g.key)).forEach(k => { job.items.push([k, state.store[k]]); state.store[k] = state.store[k].filter(s => !gone.has(s)); });
    record(job);
    setGroup(null); layersOf(list).forEach(redraw); saved();
    return list.length;
  }
  function copyGroup() {
    if (!group) return 0;
    const L = group.list[0].L, n = mapOf(L), b = boundsOf(group.list);
    clip = {
      list: group.list.map(g => { const m = mapOf(g.L), f = m.k / n.k, s = moved(g.s, [0, 0], f, 0, [(m.x - n.x) / n.k, (m.y - n.y) / n.k]); s.w = g.s.w * f; return s; }),
      box: [(b[0] - n.x) / n.k, (b[1] - n.y) / n.k, (b[2] - n.x) / n.k, (b[3] - n.y) / n.k], key: keyOf(L.unit), n: 0, t: Date.now()
    };
    return clip.list.length;
  }
  function addMarks(news) {   // [{ L, s }]: new marks, picked at once so that they can be moved
    const job = { type: 'clear', items: [] }, ids = new Map();
    news.forEach(g => {
      if (g.s.gr) g.s.gr = g.s.gr.map(t => { if (!ids.has(t)) ids.set(t, newId()); return ids.get(t); });   // the copy of a group is a group of its own
      g.key = keyOf(g.L.unit);
      if (!job.items.some(i => i[0] === g.key)) { job.items.push([g.key, strokes(g.L.unit)]); state.store[g.key] = strokes(g.L.unit).slice(); }
      state.store[g.key].push(g.s);
    });
    record(job);
    setGroup(news); layersOf(news).forEach(redraw); saved();
  }
  function duplicate() {
    if (!group) return 0;
    const n = group.list.length;
    addMarks(group.list.map(g => ({ L: g.L, s: moved(g.s, [0, 0], 1, 0, [18 / g.L.w, 18 / g.L.w]) })));
    return n;
  }
  // A picture is copied, to be pasted w by h px large (without a size: as sharp as this screen is). -> is it kept when the page is closed?
  async function hold(blob, w, h) {
    const p = await PICS.add(blob), dpr = Math.max(1, window.devicePixelRatio || 1), was = clip && clip.pic;
    // the same picture back from the clipboard: it has a size already
    if (!w && was && was.nw === p.w && was.nh === p.h) { w = was.w; h = was.h; }
    clip = { pic: { id: p.id, w: w || p.w / dpr, h: h || p.h / dpr, nw: p.w, nh: p.h }, n: 0, t: Date.now() };
    return p.kept;
  }
  // The layer closest to a height of the window that is above, below or between them (the end of the page).
  function closestLayer(y) {
    const far = L => { const r = L.unit.getBoundingClientRect(); return Math.max(r.top - y, y - r.bottom); };
    return state.layers.filter(shown).sort((a, b) => far(a) - far(b))[0];
  }
  // Paste around a point of the window; without one, on a slide where the marks were on theirs, in the notes in the middle of the
  // window. A picture goes in the middle of the slide or window, no larger than fits there.
  function paste(at) {
    if (!clip) return 0;
    const onSlide = document.documentElement.classList.contains('slides'), pic = clip.pic;
    let b = clip.box, list = clip.list;
    const L = onSlide ? state.layers.find(l => shown(l) && l.unit.classList.contains('cur')) || state.layers.find(shown) : layerAt(at ? at[1] : innerHeight / 2) || closestLayer(at ? at[1] : innerHeight / 2);
    if (!L) return 0;
    const m = mapOf(L), step = 18 / L.w * (clip.key === keyOf(L.unit) ? clip.n + 1 : clip.n), H = L.h / L.w;
    let d = [step, step];
    if (pic) {
      const f = Math.min(1, 0.9 * m.k / pic.w, (onSlide ? 0.8 * H * m.k : 0.7 * innerHeight) / pic.h) / m.k, w = r5(pic.w * f), h = r5(pic.h * f);
      b = [0, 0, w, h]; list = [{ tool: 'pic', color: '', w: 0, img: pic.id, pts: [[0, 0], [w, 0], [w, h], [0, h], [0, 0]] }];
    }
    if (at || !onSlide || pic) { const q = at || [m.x + m.k / 2, onSlide ? m.y + H * m.k / 2 : innerHeight / 2]; d = [(q[0] - m.x) / m.k - (b[0] + b[2]) / 2, (q[1] - m.y) / m.k - (b[1] + b[3]) / 2]; if (!at) d = d.map(v => v + 18 / L.w * clip.n); }
    if (onSlide) d = [Math.max(-b[0], Math.min(1 - b[2], d[0])), Math.max(-b[1], Math.min(H - b[3], d[1]))];   // whole on the slide
    else { const side = x => (x - m.x) / m.k; d[0] = Math.max(side(8) - b[0], Math.min(side(document.documentElement.clientWidth - 8) - b[2], d[0])); }   // and in the notes within the window
    clip.n++;
    addMarks(list.map(s => ({ L, s: moved(s, [0, 0], 1, 0, d) })));
    return list.length;
  }
  function selectAll() {
    const onSlide = document.documentElement.classList.contains('slides');
    setGroup([].concat(...state.layers.filter(L => shown(L) && (!onSlide || L.unit.classList.contains('cur'))).map(L => seen(L.unit).map(s => ({ L, key: keyOf(L.unit), s })))));
  }
  // Color, thickness (px) or line of the picked lines ('line': pen and pencil) or highlights ('hl').
  function restyle(kind, v) {
    if (!group) return;
    fork();
    group.list.forEach(g => {
      if (kind === 'text' && g.s.tool === 'text') dress(g.L, g.s, v);
      if (kind === 'text' || boxed(g.s) || (g.s.tool === 'hl') !== (kind === 'hl')) return;
      if (v.color) g.s.color = v.color;
      if (v.width) g.s.w = v.width / g.L.w;
      if (v.dash != null) { if (v.dash) g.s.dash = v.dash; else delete g.s.dash; }
      if (v.fill != null && closed(g.s)) { if (v.fill) g.s.fill = v.fill; else { delete g.s.fill; delete g.s.solid; } }
      if (v.solid != null && g.s.fill) { if (v.solid && kind !== 'hl') g.s.solid = 1; else delete g.s.solid; }
      if (v.grid != null && isAxes(g.s)) { g.s.sh = Object.assign({}, g.s.sh, { grid: 1 }); if (!v.grid) delete g.s.sh.grid; }
    });
    layersOf(group.list).forEach(redraw); saved(); paintGroup(); state.onSelect(selInfo());
  }

  // The marks picked, their box and the loop being drawn: an SVG over the page, which no layer cuts off.
  let gsvg = null, gsoon = 0;
  function gripsOf(b) {   // handles of the box: its corners and one to turn it, where a pen can reach it
    const c = [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], r = group.list[0].L.canvas.getBoundingClientRect(), e = 18;
    const t = [[b[2] + e, b[1] - e], [b[0] - e, b[1] - e], [b[2] + e, b[3] + e], [b[0] - e, b[3] + e], [(b[0] + b[2]) / 2, b[1] + e]];
    const top = document.documentElement.classList.contains('slides') ? r.top : 0, fits = t.find(q => q[0] > r.left + 10 && q[0] < r.right - 10 && q[1] > top + 10 && q[1] < (top ? r.bottom : innerHeight) - 10);
    const all = c.map((q, id) => ({ id, x: q[0], y: q[1] })).concat({ id: 'turn', x: (fits || t[4])[0], y: (fits || t[4])[1] }), g = words();
    if (g) {   // on the right side of a text: how wide its lines may get
      const m = mapOf(g.L), [p, q, r] = g.s.pts.map(v => toWin(m, v)), u = TXT.turn(p, q);
      all.push({ id: 'wide', x: (q[0] + r[0]) / 2 + PAD * u[0], y: (q[1] + r[1]) / 2 + PAD * u[1], a: Math.atan2(u[1], u[0]) * 180 / Math.PI });
    }
    return all;
  }
  function paintGroup(T, loop) {
    if (!group && !loop) { if (gsvg) { gsvg.remove(); gsvg = null; } return; }
    if (!gsvg) { gsvg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); gsvg.setAttribute('class', 'sel-layer'); gsvg.setAttribute('aria-hidden', 'true'); document.body.appendChild(gsvg); }
    const o = gsvg.getBoundingClientRect(), f1 = v => v.toFixed(1), P = p => f1(p[0] - o.left) + ' ' + f1(p[1] - o.top);
    let h = '';
    if (group) {
      const maps = new Map();
      group.list.forEach(g => {
        if (!maps.has(g.L)) maps.set(g.L, mapOf(g.L));
        const m = maps.get(g.L), q = g.s.pts.map(p => P(toWin(m, p)));
        // a glow around a line; a thin line along a highlight, whose color would turn gray under a glow
        h += `<path class="${g.s.tool === 'hl' ? 'core' : 'halo'}" d="M${q.join('L')}${q.length < 2 ? 'h.1' : ''}" stroke-width="${g.s.tool === 'hl' ? 1.5 : f1(g.s.w * m.k + 9)}"/>`;
      });
      if (!lone()) {
        const b = T ? T.box : groupBox(), turn = p => (T ? T.go(p) : p), gs = gripsOf(b);
        h += `<path class="box" d="M${gs.slice(0, 4).map(g => P(turn([g.x, g.y]))).join('L')}Z"/>`;
        if (!T) h += gs.map(g => { const [x, y] = [g.x - o.left, g.y - o.top].map(f1); return g.id === 'turn' ? `<g transform="translate(${x} ${y})"><circle r="10"/><path class="ico" d="${TURN}" transform="scale(${TURN_K}) translate(-12 -12)"/></g>` : g.id === 'wide' ? `<rect x="-4" y="-9" width="8" height="18" rx="4" transform="translate(${x} ${y}) rotate(${f1(g.a)})"/>` : `<circle cx="${x}" cy="${y}" r="5.5"/>`; }).join('');
      }
    }
    if (loop) h += `<path class="loop" d="M${loop.map(P).join('L')}Z"/>`;
    gsvg.innerHTML = h;
  }
  // After a layer was painted again (a new window size, an undo, another slide): the pick follows, or ends when its marks are gone.
  function groupSoon() {
    if (!group || gsoon) return;
    gsoon = requestAnimationFrame(() => {
      gsoon = 0;
      if (!group || (active && active.cur && (active.cur.pick || active.cur.edit))) return;
      if ((lone() ? !sel : !picks()) || document.documentElement.classList.contains('printing') || !group.list.every(g => shown(g.L) && keyOf(g.L.unit) === g.key && (state.store[g.key] || []).includes(g.s) && !g.s.hid)) { setGroup(null); return; }
      paintGroup(); state.onSelect(selInfo());
    });
  }

  // The pen or mouse goes down, moves and lifts with the select tool; positions in window px.
  function gripAt(p, r) {
    return !group || lone() ? null : nearest(gripsOf(groupBox()), p[0], p[1], r);
  }
  const inGroup = p => { if (!group) return false; const b = groupBox(); return p[0] > b[0] && p[0] < b[2] && p[1] > b[1] && p[1] < b[3]; };
  function pickDown(e, near) {
    const p = [e.clientX, e.clientY], cur = { pick: 'loop', from: p, now: p, path: [p], add: e.shiftKey && state.tool === 'select', mouse: e.pointerType === 'mouse' }, h = gripAt(p, near);
    if (h) { cur.pick = h.id === 'turn' || h.id === 'wide' ? h.id : 'size'; cur.h = h; }
    else if (!cur.add && inGroup(p)) cur.pick = 'move';
    else if (!cur.add && cur.mouse) { const g = markAt(p, 4); if (g && g.s.tool !== 'hl') { setGroup([g]); cur.pick = 'move'; } }
    return cur;
  }
  const loopOf = cur => {
    const a = cur.from, b = cur.now, box = [a, [b[0], a[1]], b, [a[0], b[1]]];
    // a free loop, with the mouse too (instructor, Dec 31, 2026); a line drawn straight across encloses nothing: then the box between its ends
    const s = cur.path.reduce((n, p, i) => { const q = cur.path[(i + 1) % cur.path.length]; return n + p[0] * q[1] - q[0] * p[1]; }, 0) / 2, d = Math.hypot(a[0] - b[0], a[1] - b[1]);
    return Math.abs(s) < 0.08 * d * d ? box : cur.path;
  };
  function pickPaint(cur) {
    if (!cur.on) { if (!cur.far) return; cur.on = true; state.onSelect(null); }
    if (cur.pick === 'loop') { paintGroup(null, loopOf(cur)); return; }
    if (!cur.job) { cur.box = groupBox(); cur.job = fork(); group.list.forEach(g => (g.m = mapOf(g.L))); }
    const b = cur.box, q = cur.now, d = [q[0] - cur.from[0], q[1] - cur.from[1]];
    let c = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], f = 1, a = 0, by = [0, 0];
    if (cur.pick === 'wide') {   // the lines of a text are broken again, in the width up to the handle
      const g = group.list[0], u = TXT.turn(g.o.pts[0], g.o.pts[1]);
      loosen(g.s); g.s.pts = g.o.pts; g.s.fix = r5(Math.max(1.5 * g.o.size, TXT.inner(g.o) + (d[0] * u[0] + d[1] * u[1]) / g.m.k));
      lay(g.L, g.s); redraw(g.L); paintGroup();
      return;
    }
    if (cur.pick === 'move') by = d;
    else if (cur.pick === 'turn') { a = SH.angle(c, cur.from, q); const near = Math.round(a / (Math.PI / 4)) * Math.PI / 4; if (Math.abs(a - near) < 0.052) a = near; }
    else {   // a corner: the same amount both ways, away from the opposite corner
      const i = cur.h.id, x = i === 0 || i === 3 ? 0 : 2, y = i < 2 ? 1 : 3, v = [b[x] - b[2 - x], b[y] - b[4 - y]];
      c = [b[2 - x], b[4 - y]]; f = Math.max(0.1, 1 + (d[0] * v[0] + d[1] * v[1]) / (v[0] * v[0] + v[1] * v[1]));
    }
    group.list.forEach(g => {
      const m = g.m, n = moved(g.o, [(c[0] - m.x) / m.k, (c[1] - m.y) / m.k], f, a, [by[0] / m.k, by[1] / m.k]);
      loosen(g.s); g.s.pts = n.pts; if (n.sh) g.s.sh = n.sh; if (n.off) g.s.off = n.off; if (n.size) g.s.size = n.size; if (n.fix) g.s.fix = n.fix;
    });
    layersOf(group.list).forEach(redraw);
    const C = Math.cos(a) * f, S = Math.sin(a) * f;
    paintGroup({ box: b, go: p => { const x = p[0] - c[0], y = p[1] - c[1]; return [c[0] + x * C - y * S + by[0], c[1] + x * S + y * C + by[1]]; } });
  }
  function pickUp(cur, e) {
    pickPaint(cur);   // the last bit of the way, or all of a quick flick
    if (cur.job) {
      const were = layersOf(group.list);
      rehome(cur.job); layersOf(group.list).forEach(L => were.add(L));
      setGroup(group.list); were.forEach(redraw); saved();
      return;
    }
    if (cur.on) {
      const loop = loopOf(cur); let got = marksIn(loop);
      if (!got.length) got = marksIn(loop, true);   // around no mark by half, but over a part of some
      if (!got.length) state.onNone();
      setGroup(cur.add && group ? group.list.concat(got.filter(g => !isGrouped(g.s))) : got);
      return;
    }
    if (e.type !== 'pointerup') return;
    if (state.tool === 'text') { const g = words() || textAt(cur.from); if (g && cur.pick === 'move') openText(g.L, g.s); return; }   // a tap on a text: change it
    if (state.tool !== 'select') { const m = markAt(cur.from, 11); if (!m || !isGrouped(m.s)) setGroup(null); return; }   // a pen: a tap inside the group lets go of it, to draw there
    // just copied and not pasted yet: an empty spot, also inside a circle, is where it goes
    const g = markAt(cur.from, cur.mouse ? 8 : 13) || (clip && !clip.n ? null : markAround(cur.from)), had = !!group, twice = g && tapped && tapped.s === g.s && e.timeStamp - tapped.t < 450;   // a tap
    tapped = g && { s: g.s, t: e.timeStamp };
    if (twice && g.s.tool === 'text') openText(g.L, g.s);   // two quick ones on a text: change it
    else if (g && cur.add) setGroup(isGrouped(g.s) ? group.list.filter(x => x.s !== g.s && !(topOf(g.s) && topOf(x.s) === topOf(g.s))) : (group ? group.list : []).concat(g));
    else if (g) setGroup([g]);
    else setGroup(null, !had || (clip && !clip.n) ? cur.from : null);
  }
  let tapped = null;
  // On a slide a box may also start beside the slide, on the empty part of the window.
  window.addEventListener('pointerdown', e => {
    if (state.tool !== 'select' || active || typing || !document.documentElement.classList.contains('slides') || !e.target.closest || !e.target.closest('.stagewrap') || e.target.closest('.ink-layer, .ink-type, button, a, input')) return;
    const L = state.layers.find(shown); if (L) L.down(e);
  });

  /* ---------- typed text (instructor, Dec 2026) ----------
     The 'text' tool. A tap on the page starts a text there, a drag also sets its width. It is typed in a field over the page
     (js/ink-text.js) and becomes a mark when the field is left: by Escape, a tap beside it, another tool or another slide. A tap
     on a text opens it again; dragging it moves it. An emptied text is gone. `s` is always a copy: the mark itself changes
     only at the end, as one step for undo. */
  let typing = null;     // { L, key, s, old, ed }: the text in the field, and the mark it comes from (null = a new one)
  let leftText = -1;     // the time of the tap that closed the field, which does nothing else
  const letter = L => parseFloat(getComputedStyle(L.unit).fontSize) || 16;   // px
  function roomFor(L, s) {   // how wide a text may get by itself: up to the edge of the slide, or of the window
    const [a, b] = s.pts, u = TXT.turn(a, b);
    if (Math.abs(u[1]) > 0.05 || u[0] < 0) return 1;
    const end = document.documentElement.classList.contains('slides') ? 0.99 : (document.documentElement.clientWidth - 10 - L.unit.getBoundingClientRect().left) / L.w;
    return Math.max(4 * s.size, end - a[0]);
  }
  function lay(L, s) {   // lines and box again; once more when the font arrives, if it is not there yet
    TXT.layout(s, L.w, roomFor(L, s));
    if (!TXT.has(s)) TXT.load(s).then(() => { if (TXT.has(s) && L.w && (state.store[keyOf(L.unit)] || []).includes(s)) { TXT.layout(s, L.w, roomFor(L, s)); redraw(L); save(); } });
  }
  // The style of a text, in the terms of state.style.text.
  const textStyle = (L, s) => ({ font: s.font, b: s.b ? 1 : 0, size: Math.round(s.size * L.w / letter(L) * 100) / 100, color: s.color, frame: Math.round((s.w || 0) * L.w * 2) / 2, fcolor: s.fc || s.color });
  function dress(L, s, v) {
    if (v.font) s.font = v.font;
    if (v.b != null) { if (v.b) s.b = 1; else delete s.b; }
    if (v.size) s.size = r5(v.size * letter(L) / L.w);
    if (v.color) s.color = v.color;
    if (v.fcolor) { s.fc = v.fcolor; if (!s.w && v.frame == null) s.w = r5(2.5 * state.zoom / L.w); }   // a color for a frame that is not there yet brings it
    if (v.frame != null) { s.w = r5(v.frame * state.zoom / L.w); if (s.w && !s.fc) s.fc = s.color; }
    if (v.font || v.b != null || v.size) lay(L, s);
  }
  function openText(L, old) {
    if (typing) endText();
    const s = JSON.parse(JSON.stringify(old)); delete s.hid;
    startText(L, s, old);
  }
  // A new text at a point in unit widths, the middle of its first line; wide = its width in unit widths, when a box was drawn for it.
  function newText(L, x, y, wide) {
    const v = state.style.text, size = r5(v.size * letter(L) / L.w), slide = document.documentElement.classList.contains('slides'), H = L.h / L.w;
    const s = { tool: 'text', text: '', font: v.font, size, color: v.color, w: 0, fc: v.fcolor };
    let a = [x - TXT.PX * size, y - (TXT.LINE / 2 + TXT.PY) * size];
    if (slide) a = [Math.max(0.003, Math.min(0.99 - (wide || 4 * size), a[0])), Math.max(0.003, Math.min(H - (TXT.LINE + 2 * TXT.PY) * size - 0.003, a[1]))];
    if (wide) s.fix = r5(Math.max(1.5 * size, wide - 2 * TXT.PX * size));
    s.pts = [a.map(r5)];
    if (v.b) s.b = 1;
    if (v.frame) s.w = r5(v.frame * state.zoom / L.w);
    startText(L, s, null);
  }
  function startText(L, s, old) {
    setGroup(null);
    const ed = TXT.edit(L.unit, s, { input: tellText, done: () => endText(true) });
    typing = { L, key: keyOf(L.unit), s, old, ed };
    ed.place(L.w, roomFor(L, s)); ed.focus();
    if (!TXT.has(s)) TXT.load(s).then(() => { if (typing && typing.ed === ed) ed.place(); });
    if (old) redraw(L);
    tellText(); state.onChange();
  }
  // Put the text on the page; pick = with its handles and buttons.
  function endText(pick) {
    const { L, key, s, old, ed } = typing, list = state.store[key] = state.store[key] || [], at = old ? list.indexOf(old) : -1, was = old && JSON.stringify(old);
    s.text = s.text.replace(/\s+$/, '');
    const here = L.unit.isConnected && L.unit.offsetWidth > 0 && key === keyOf(L.unit), blank = !s.text.trim();
    if (!blank && L.w) TXT.layout(s, L.w, here ? roomFor(L, s) : 1);
    ed.close(); typing = null;
    let on = null;
    if (old && at >= 0 && JSON.stringify(s) === was) on = old;
    else if (old && at >= 0) {
      record({ type: 'clear', items: [[key, list]] });
      state.store[key] = blank ? list.filter(x => x !== old) : list.map(x => (x === old ? s : x));
      on = blank ? null : s;
    } else if (!blank) { list.push(s); record({ type: 'add', key, stroke: s }); on = s; }
    save();
    if (here) {
      if (pick && on && (state.tool === 'text' || state.tool === 'select')) setGroup([{ L, key, s: on }]);
      redraw(L);
      if (state.share && document.documentElement.classList.contains('slides')) { const text = JSON.stringify(strokes(L.unit)); told.set(key, text); state.share({ list: key, text }); }   // also when nothing changed: it ends the text shown there while it was typed
    }
    state.onChange();
    return on;
  }
  function tellText() {   // the other window shows the text while it is typed
    if (!typing || !state.share || !document.documentElement.classList.contains('slides')) return;
    const { L, key, s, old } = typing; TXT.layout(s, L.w, roomFor(L, s));
    const m = Object.assign({}, s); delete m.pts;
    state.share({ line: key, at: 0, s: m, pts: s.pts, hide: old ? strokes(L.unit).indexOf(old) : -1 });
  }
  // The topmost text at a point of the window.
  function textAt(p) {
    for (const L of state.layers.filter(shown).reverse()) {
      const m = mapOf(L), x = (p[0] - m.x) / m.k, y = (p[1] - m.y) / m.k, s = seen(L.unit).slice().reverse().find(v => v.tool === 'text' && inPoly(v.pts, x, y));
      if (s) return { L, key: keyOf(L.unit), s };
    }
    return null;
  }
  function textDown(e, near) {
    const p = [e.clientX, e.clientY];
    if ((words() && inGroup(p)) || ((words() || whole()) && gripAt(p, near))) return pickDown(e, near);
    const g = textAt(p);
    if (g) { setGroup([g]); return pickDown(e, near); }
    if (group) setGroup(null);
    return { words: true, from: p, now: p };
  }
  const dragBox = cur => [cur.from, [cur.now[0], cur.from[1]], cur.now, [cur.from[0], cur.now[1]]];
  function textUp(L, cur, e) {
    if (cur.pick) { pickUp(cur, e); return; }
    paintGroup();
    if (e.type !== 'pointerup') return;
    const m = mapOf(L), size = state.style.text.size * letter(L) / L.w, [a, b] = [cur.from, cur.now], wide = Math.abs(b[0] - a[0]) / m.k, box = cur.far && wide > 2.5 * size;
    if (box) newText(L, (Math.min(a[0], b[0]) - m.x) / m.k + TXT.PX * size, (Math.min(a[1], b[1]) - m.y) / m.k + (TXT.LINE / 2 + TXT.PY) * size, wide);
    else newText(L, (a[0] - m.x) / m.k, (a[1] - m.y) / m.k);
  }
  // From the keyboard: change the picked text, or start one in the middle of the slide or window.
  function typeHere() {
    const g = words(); if (g) { openText(g.L, g.s); return; }
    const slide = document.documentElement.classList.contains('slides'), L = slide ? state.layers.find(l => shown(l) && l.unit.classList.contains('cur')) || state.layers.find(shown) : layerAt(innerHeight / 2) || closestLayer(innerHeight / 2);
    if (!L) return;
    const m = mapOf(L); newText(L, 0.3, slide ? L.h / L.w / 2 : (innerHeight / 2 - m.y) / m.k);
  }
  // A tap beside the field closes it. Not one on the text's own button and panel, which change its style.
  window.addEventListener('pointerdown', e => {
    if (!typing || (e.target.closest && e.target.closest('.ink-type, .pstyle, [data-p="text"]'))) return;
    if (endText(true) && e.target.closest && e.target.closest('.ink-layer')) leftText = e.timeStamp;
  }, true);

  function attach(unit) {
    const canvas = document.createElement('canvas');
    canvas.className = 'ink-layer';
    canvas.setAttribute('aria-hidden', 'true');
    unit.appendChild(canvas);
    const L = { unit, canvas, ctx: canvas.getContext('2d'), w: 0, h: 0, l: 0, t: 0, r: 0, b: 0 };
    state.layers.push(L);
    const pt = e => at(L, e);
    const mine = e => active && active.L === L && active.id === e.pointerId;
    // Fit the layer to its unit and strokes; true when that changed it, which wipes it.
    const resized = () => { const size = () => [canvas.width, canvas.height, L.w, L.h, L.l, L.t].join(), was = size(); return !sizeLayer(L) || size() !== was; };
    L.down = e => {
      const pen = e.pointerType === 'pen';
      // the eraser end or the side button of a pen that reports them (an Apple Pencil's double-tap and squeeze never reach a web page)
      const rub = pen && (e.button === 5 || e.button === 2 || !!(e.buttons & 34));
      if (!state.tool || (e.button > 0 && !rub)) return;
      if (pen && !penSeen) { penSeen = true; try { sessionStorage.setItem(PEN_KEY, '1'); } catch (er) { /* private mode */ } state.onChange(); }
      if (isHand(e)) { e.preventDefault(); return; }
      if (e.pointerType === 'touch' && fingers.size > 1) return;   // zooming
      if (state.tool === 'laser' && !rub) { e.preventDefault(); return; }   // drawn by the laser below, never on the page
      if (e.timeStamp === leftText) { e.preventDefault(); return; }   // this tap has just closed a text
      if (active && !active.L.unit.isConnected) dropActive();   // its section was left in the middle of a stroke, so the end never came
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
      active = { L, id: e.pointerId, type: e.pointerType, cur: null, at: [x, y], t: e.timeStamp, far: 0, mark: state.undo.length, redo: state.redo };
      if (resized()) redraw(L);
      if (e.pointerType === 'touch' && penSeen) { active.cur = { wait: e }; return; }   // a finger, or the hand: see once it moves
      begin(e, x, y, near, rub);
    };
    function begin(e, x, y, near, rub) {
      if (rub || state.tool === 'eraser') { active.cur = { erasing: true }; erase(L, [e]); return; }
      const h = handleAt(L, x * L.w, y * L.w, near);
      if (h) {
        const s = selOn(L);
        active.cur = { edit: true, id: h.id, s, before: { pts: s.pts, sh: s.sh, an: s.an, dy: s.dy, hid: s.hid }, from: [x, y], off: [x - h.x / L.w, y - h.y / L.w] };
        return;
      }
      if (state.tool === 'select') { active.cur = pickDown(e, near); return; }
      if (state.tool === 'text') { active.cur = textDown(e, near); return; }
      if (grabs(L, x, y, near)) {
        const s = selOn(L);
        active.cur = { edit: true, grab: true, id: 'move', s, before: { pts: s.pts, sh: s.sh, an: s.an, dy: s.dy, hid: s.hid }, from: [x, y], off: [0, 0] };
        return;
      }
      if (whole() && (gripAt([e.clientX, e.clientY], near) || inGroup([e.clientX, e.clientY]))) { active.cur = pickDown(e, near); return; }   // a group picked with the pen moves like a shape
      if (group) setGroup(null);
      const { color, width, dash } = state.style[state.tool], shape = state.tool === 'shape';
      active.cur = { tool: shape ? 'pen' : state.tool, color, w: width * state.zoom / L.w, pts: [] };   // a dragged-out shape is kept as a pen's clean shape
      if (dash) active.cur.dash = dash;
      drawn = 0; sm = null; lastRaw = null; downT = e.timeStamp;
      if (state.rule && (!shape || /^(line|arrow2?)$/.test(state.style.shape.kind))) {   // at an edge of the ruler: a straight line along it
        const k = canvas.getBoundingClientRect().width / (L.l + L.w + L.r), g = state.rule.edge(e.clientX, e.clientY, active.cur.w * L.w * k);
        if (g) active.cur.rule = { g, k, a: along(g, e), h: shape && state.style.shape.kind !== 'line', both: shape && state.style.shape.kind === 'arrow2' };
      }
      if (shape && state.style.shape.fill && !OPEN.test(state.style.shape.kind)) { active.cur.fill = state.style.shape.fill; if (state.style.shape.solid) active.cur.solid = 1; }
      if (shape) { active.cur.made = { kind: state.style.shape.kind, sides: state.style.shape.sides, grid: state.style.shape.grid, from: [x, y] }; return; }
      addPoint(e);
      if (!active.cur.rule) rest([x, y], true);
      if (!frame) frame = requestAnimationFrame(paintLive);
    }
    // The point of the ruler's edge g beside an event, in unit widths.
    function along(g, e) {
      const t = (e.clientX - g.p[0]) * g.d[0] + (e.clientY - g.p[1]) * g.d[1];
      return pt({ clientX: g.p[0] + t * g.d[0], clientY: g.p[1] + t * g.d[1] });
    }
    canvas.addEventListener('pointerdown', L.down);
    // iPad Safari reads quick touches as taps, double-taps or a text selection and then never sends
    // the pointer events for them, so fast Pencil strokes went missing. Claiming the touch stops that.
    // Not a plain finger's, though: Safari starts no two-finger zoom once the first finger is claimed, and touch-action keeps it
    // from scrolling here. The hand that holds the stylus is claimed with it, so that resting it never zooms the page.
    const held = e => performance.now() - penT < REST || [...e.touches, ...e.changedTouches].some(t => t.touchType === 'stylus' || (penSeen && 2 * Math.max(t.radiusX || 0, t.radiusY || 0) > PALM));
    const claim = e => { if (state.tool && e.cancelable && held(e)) e.preventDefault(); };
    ['touchstart', 'touchmove', 'touchend'].forEach(t => canvas.addEventListener(t, claim, { passive: false }));
    canvas.addEventListener('contextmenu', e => { if (state.tool && (active || e.pointerType === 'pen')) e.preventDefault(); });   // the side button erases
    canvas.addEventListener('pointermove', e => {
      if (!mine(e)) {
        if (!active && selOn(L) && e.pointerType === 'mouse') {
          const [x, y] = pt(e);
          canvas.style.cursor = cursorAt(L, handleAt(L, x * L.w, y * L.w, 11)) || ((state.tool === 'select' ? inGroup([e.clientX, e.clientY]) : /^(pen|pencil|hl|shape)$/.test(state.tool) && grabs(L, x, y, 11)) ? 'move' : '');
        } else if (!active && (state.tool === 'select' || state.tool === 'text' || (whole() && state.tool !== 'eraser')) && e.pointerType === 'mouse') {
          const p = [e.clientX, e.clientY], h = gripAt(p, 11);
          canvas.style.cursor = h ? (h.id === 'turn' ? 'grab' : h.id === 'wide' ? 'ew-resize' : h.id % 2 ? 'nesw-resize' : 'nwse-resize') : inGroup(p) && (state.tool !== 'text' || words() || textAt(p)) ? 'move' : '';
        }
        return;
      }
      const now = pt(e), [ax, ay] = active.at;
      if (active.cur.wait) {   // now it is a stroke: from where the finger came down
        if (Math.hypot(now[0] - ax, now[1] - ay) * L.w < 6) return;
        begin(active.cur.wait, ax, ay, 16, false);
      }
      const cur = active.cur;
      if (cur.words) {   // a box for a text
        cur.now = [e.clientX, e.clientY]; cur.far = cur.far || Math.hypot(cur.now[0] - cur.from[0], cur.now[1] - cur.from[1]) >= 6;
        if (!frame) frame = requestAnimationFrame(paintLive);
        return;
      }
      if (cur.pick) {
        cur.now = [e.clientX, e.clientY];
        cur.far = cur.far || Math.hypot(cur.now[0] - cur.from[0], cur.now[1] - cur.from[1]) >= 4;   // no longer a tap, even if a loop ends where it began
        cur.path.push(...(e.getCoalescedEvents ? e.getCoalescedEvents() : []).map(v => [v.clientX, v.clientY]), cur.now);
        if (!frame) frame = requestAnimationFrame(paintLive);
        return;
      }
      active.far = Math.max(active.far, Math.hypot(now[0] - active.at[0], now[1] - active.at[1]) * L.w);
      if (cur.rule) {
        const { g, k, a, h, both } = cur.rule, b = along(g, e), far = Math.hypot(b[0] - a[0], b[1] - a[1]) * L.w;
        if (!cur.sh && far < 3) return;
        lastRaw = now;
        setShape(cur, h ? Object.assign({ k: 'arrow', a, b, h: (9 + 3 * cur.w * L.w) / L.w }, both ? { both: 1 } : {}) : { k: 'line', a, b });
        state.rule && state.rule.say(far * k);
        if (!frame) frame = requestAnimationFrame(paintLive);
        return;
      }
      if (cur.made) {   // the shapes tool
        if (!cur.sh && active.far < 6) return;
        lastRaw = now;
        setShape(cur, SH.make(cur.made.kind, cur.made.from, now, { h: (9 + 3 * cur.w * L.w) / L.w, least: 10 / L.w, even: e.shiftKey, sides: cur.made.sides, grid: cur.made.grid }));
        if (!frame) frame = requestAnimationFrame(paintLive);
        return;
      }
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
      if (!cur || !cur.pts || cur.sh || !lastRaw || shaded(cur)) return;
      const W = L.w, px = s => s.map(p => [p[0] * W, p[1] * W]), list = strokes(unit), last = list[list.length - 1], prev = last && last.hid ? null : last;
      // an arrow drawn in two strokes: the line before this one, clean or freehand
      let before = null;
      if (prev && prev.tool === cur.tool && !shaded(prev)) before = prev.sh ? (prev.sh.a && !prev.sh.h ? SH.scale(prev.sh, W) : null) : SH.stem(px(prev.pts));
      const sh = SH.recognize(px(cur.pts.concat([lastRaw])), { before });   // the highlighter too (instructor, Dec 2026)
      if (!sh) return;
      if (sh.h) sh.h = Math.max(sh.h, 1.8 * cur.w * W);   // the head of an arrow shows beside a line as wide as a highlighter's
      cur.raw = cur.pts;
      if (sh.joined) { cur.joined = { s: prev, i: list.length - 1 }; if (prev.gr) cur.gr = prev.gr; list.pop(); delete sh.joined; }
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
      if (!cur.on && Math.hypot(q[0] - cur.from[0], q[1] - cur.from[1]) * L.w < (cur.grab ? 4 : 2)) return;
      cur.on = true; loosen(cur.s);
      setShape(cur.s, cur.id === 'move' ? SH.shift(sh, q[0] - cur.from[0], q[1] - cur.from[1])
        : cur.id === 'turn' ? SH.turn(sh, SH.angle(SH.center(sh), cur.from, q)) : SH.drag(sh, cur.id, [q[0] - cur.off[0], q[1] - cur.off[1]], 10 / L.w));
    }
    // The stroke under way is painted once per frame, and only its new part: repainting every stroke
    // on every pen event could not keep up with fast writing. A see-through or dashed line cannot be added
    // to piece by piece: the spot around its newest points is wiped and painted again (paintTip).
    let frame = 0, drawn = 0, sm = null, lastRaw = null;
    // The layer was wiped in the middle of a line (a new window size or theme): paint the line again from its start.
    L.again = () => { drawn = 0; if (!frame) frame = requestAnimationFrame(paintLive); };
    // Each new point is eased a little toward the pen (removes the tremor of a 240 Hz stylus) and points
    // closer than half a pixel are skipped. Stylus pressure is eased too, so the width changes smoothly.
    function addPoint(ev) {
      const cur = active.cur, raw = pt(ev), pen = ev.pointerType === 'pen' && ev.pressure > 0;
      lastRaw = raw;
      const tilt = pen && cur.tool === 'pencil' && !cur.dash ? tiltOf(ev) : 0;
      if (!sm) sm = { x: raw[0], y: raw[1], q: pen ? ev.pressure : null, t: tilt };
      else {
        sm.x += (raw[0] - sm.x) * 0.5; sm.y += (raw[1] - sm.y) * 0.5;
        if (pen && sm.q != null) { sm.q += (ev.pressure - sm.q) * 0.3; sm.t += (tilt - sm.t) * 0.2; }
      }
      const p = cur.pts, last = p[p.length - 1];
      if (last && Math.hypot(sm.x - last[0], sm.y - last[1]) * L.w < 0.5) return;
      const q = [r5(sm.x), r5(sm.y)], t = Math.round(sm.t * 100) / 100;
      if (sm.q != null) { q.push(Math.round(sm.q * 100) / 100); if (t) q.push(t); }
      p.push(q);
    }
    // Repaint only the spot around the newest points of the stroke being drawn, with everything that is there.
    function paintTip(cur, list) {
      const c = L.ctx, tip = cur.pts.slice(Math.max(0, drawn - 4)), b = boxOf(tip, edgeOf(cur, tip, L.w), L.w), T = c.getTransform(), k = T.a;
      const spot = [Math.max(0, Math.floor(b[0] * k + T.e)), Math.max(0, Math.floor(b[1] * k + T.f)), Math.min(canvas.width, Math.ceil(b[2] * k + T.e)), Math.min(canvas.height, Math.ceil(b[3] * k + T.f))];
      drawn = cur.pts.length;
      if (spot[2] <= spot[0] || spot[3] <= spot[1]) return;
      c.save(); c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(spot[0], spot[1], spot[2] - spot[0], spot[3] - spot[1]); c.restore();
      drawAll(c, list, L.w, spot);
    }
    function paintLive() {
      frame = 0;
      const cur = active && active.L === L && active.cur;
      if (!cur || cur.erasing || cur.wait) return;
      if (cur.edit) { redraw(L); if (group) { state.onSelect(null); paintGroup(); } return; }
      if (cur.pick) { pickPaint(cur); return; }
      if (cur.words) { if (cur.far) paintGroup(null, dragBox(cur)); return; }
      if (!lastRaw) return;   // the shapes tool, pressed but not dragged yet
      const W = L.w, p = cur.pts, c = L.ctx, y0 = lastRaw[1] * W;
      tellLine(L, cur);
      if ((y0 < 10 - L.t || y0 > L.h + L.b - 10) && !document.documentElement.classList.contains('slides')) { redraw(L); cancelAnimationFrame(frame); frame = 0; }   // the stroke leaves the unit: a taller layer, and the whole line below
      if (cur.sh) {
        wipe(L);
        drawAll(c, seen(unit).concat([cur]), W);
        return;
      }
      if (byTip(cur)) {
        if (p.length !== drawn) paintTip(cur, seen(unit).concat([cur]));
        return;
      }
      // pieces 0..n-2 are final once point n-1 exists; the last piece is drawn when the pen lifts
      if (p.length === 1 && drawn === 0) { drawStroke(c, cur, W); return; }
      const upto = p.length - 1;
      if (upto <= drawn) return;
      c.save();
      c.lineCap = 'round'; c.lineJoin = 'round';
      c.strokeStyle = css(cur.color);
      drawPieces(c, cur, W, drawn, upto);
      c.restore();
      drawn = upto;
    }
    function tapShape(e, p) {   // true when the tap brought the handles of a shape back, here or in a unit whose layer lies under this one
      for (const M of [L].concat(others(L))) {
        const [x, y] = M === L && p ? p : at(M, e), s = shapeAt(M, x, y);
        if (s) { pickShape(M, s); if (M !== L) redraw(L); return true; }
      }
      return false;
    }
    const end = e => {
      if (!mine(e)) return;
      if (e.type !== 'pointerup' && pinched(active)) { dropActive(); return; }
      const cur = active.cur, was = active;
      active = null; clearTimeout(holdT); ring(null);
      if (frame) { cancelAnimationFrame(frame); frame = 0; }
      if (cur.wait) {   // a finger that did not move: a quick tap picks a mark or a shape, and never draws
        if (e.type !== 'pointerup' || e.timeStamp - was.t > 350 || state.tool === 'eraser') return;
        if (state.tool === 'select') pickUp(pickDown(cur.wait, 16), e); else if (state.tool === 'text') textUp(L, textDown(cur.wait, 16), e);
        else if (!tapShape(e, was.at) && grabs(L, was.at[0], was.at[1], 16)) setGroup(null);   // inside the picked shape: lets go of it, as with a stylus
        return;
      }
      if (cur.words) { textUp(L, cur, e); return; }
      if (cur.pick) { pickUp(cur, e); return; }
      if (cur.kept && !cur.undo) state.onKept();
      if (e.type === 'pointerup' && flips(L, was, e)) return;
      if (cur.edit) {
        if (cur.on) { record({ type: 'edit', key: keyOf(unit), stroke: cur.s, before: cur.before }); save(); state.onChange(); }
        else if (cur.grab && e.type === 'pointerup' && !onOutline(L, cur.s, was.at[0], was.at[1], 11)) setGroup(null);   // a tap inside lets go of it: now something can be drawn there
        redraw(L);
        return;
      }
      if (cur.rule) {
        delete cur.rule;
        if (cur.sh) {   // no handles yet: the next line may start where this one ends. A tap on it brings them
          delete cur.made; strokes(unit).push(cur); record({ type: 'add', key: keyOf(unit), stroke: cur }); save(); state.onChange(); redraw(L);
          if (state.rule) state.rule.say();
          return;
        }
      }
      if (cur.made) {   // dragged out with the shapes tool; a tap draws nothing
        delete cur.made;
        if (cur.sh) { strokes(unit).push(cur); record({ type: 'add', key: keyOf(unit), stroke: cur }); pickShape(L, cur); save(); state.onChange(); }
        else if (e.type === 'pointerup') tapShape(e);
        redraw(L);
        return;
      }
      if (cur.sh) {   // a new shape: undo first brings back what was drawn by hand, then removes it
        const { raw, joined } = cur;
        delete cur.raw; delete cur.joined; delete cur.pull;
        strokes(unit).push(cur);
        save();   // ties it to its block, and what was drawn by hand with it
        record({ type: 'add', key: keyOf(unit), stroke: cur }, { type: 'edit', key: keyOf(unit), stroke: cur, before: { pts: raw, sh: null, an: cur.an }, joined });
        pickShape(L, cur); if (sel) sel.fresh = true; state.onChange(); redraw(L);
        return;
      }
      // a quick tap on the outline of a shape brings its handles back
      if (!cur.erasing && cur.pts.length && e.timeStamp - downT < 350 && cur.pts.every(p => Math.hypot(p[0] - cur.pts[0][0], p[1] - cur.pts[0][1]) * L.w < 4) && tapShape(e, cur.pts[0])) return;
      if (!cur.erasing && lastRaw && cur.pts.length) {
        const q = cur.pts[cur.pts.length - 1];
        if (Math.hypot(lastRaw[0] - q[0], lastRaw[1] - q[1]) * L.w >= 0.5) cur.pts.push([r5(lastRaw[0]), r5(lastRaw[1])].concat(q.slice(2)));
      }
      if (!cur.erasing && cur.pts.length) {
        strokes(unit).push(cur);
        record({ type: 'add', key: keyOf(unit), stroke: cur });
        save(); state.onChange();
        // the line is on the page already, but for its last piece
        if (byTip(cur) && !resized()) { paintTip(cur, seen(unit)); tellList(L, true); return; }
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
    if (!p || p.L !== L || a.t - p.t > 300 || Math.hypot(a.at[0] - p.at[0], a.at[1] - p.at[1]) * L.w > 8) { tap = { L, at: a.at, t: e.timeStamp, mark: a.mark, redo: a.redo }; return false; }
    while (state.undo.length > p.mark) step(state.undo);
    state.redo = p.redo;
    setTool(state.tool === 'eraser' ? before : 'eraser');
    redraw(L); state.onFlip(state.tool);
    return true;
  }

  /* Laser pointer (instructor, Dec 2026): a glowing dot under the mouse or stylus. Pressing draws a trail that stays until
     the button or pen lifts and then fades. It lives on its own canvas over the window and is never saved. */
  const laser = { cv: null, dot: null, tail: [], trails: [], cur: null, raf: 0 }, FADE = 900, TAIL = 140;
  // glow (as r, g, b) and the pale core; red, green or blue (instructor, Dec 2026: click the laser button again, or hold it)
  const BEAM = { '--laser-red': ['255,32,32', '#ffd9d9'], '--laser-green': ['22,210,60', '#deffe4'], '--laser-blue': ['38,120,255', '#d9e8ff'] };
  const laserOn = e => state.tool === 'laser' && !(e.pointerType === 'touch' && !(laser.cur && laser.cur.id === e.pointerId) && (e.type !== 'pointerdown' || isHand(e) || fingers.size > 1));   // a touch from its landing on, unless it is the hand
  // The shooting star (instructor, Jan 1, 2027): thick at the laser's point, narrower and narrower to where the line began. A
  // path to fill, d px thick at its point: a tapered piece and a disc at every step, all turning the same way, so that they add
  // up to one shape and see-through color is nowhere darker.
  function starPoints(p) {   // along the curve, a few px apart, each with its distance from the start
    const out = [[p[0][0], p[0][1], 0]], mid2 = i => [(p[i][0] + p[i + 1][0]) / 2, (p[i][1] + p[i + 1][1]) / 2];
    const add = (x, y) => { const a = out[out.length - 1], d = Math.hypot(x - a[0], y - a[1]); if (d > 1.5) out.push([x, y, a[2] + d]); };
    let a = p[0];
    for (let i = 1; i < p.length; i++) {
      const last = i === p.length - 1, q = p[i], b = last ? q : mid2(i), n = Math.min(24, Math.ceil((Math.hypot(q[0] - a[0], q[1] - a[1]) + Math.hypot(b[0] - q[0], b[1] - q[1])) / 5));
      for (let j = 1; j <= n; j++) { const t = j / n, u = 1 - t; add(u * u * a[0] + 2 * u * t * q[0] + t * t * b[0], u * u * a[1] + 2 * u * t * q[1] + t * t * b[1]); }
      a = b;
    }
    return out;
  }
  function starPath(pts, d) {
    const P = new Path2D(), all = pts[pts.length - 1][2] || 1, r = v => d / 2 * (0.05 + 0.95 * Math.pow(v[2] / all, 0.75));
    pts.forEach((b, i) => {
      const rb = r(b);
      if (i) { const a = pts[i - 1], ra = r(a), l = Math.hypot(b[0] - a[0], b[1] - a[1]), x = -(b[1] - a[1]) / l, y = (b[0] - a[0]) / l; P.moveTo(a[0] - x * ra, a[1] - y * ra); P.lineTo(b[0] - x * rb, b[1] - y * rb); P.lineTo(b[0] + x * rb, b[1] + y * rb); P.lineTo(a[0] + x * ra, a[1] + y * ra); P.closePath(); }
      P.moveTo(b[0] + rb, b[1]); P.arc(b[0], b[1], rb, 0, 2 * Math.PI);
    });
    return P;
  }
  function laserPaint() {
    laser.raf = 0;
    // its own size, not the window's: while the page is zoomed with two fingers Safari's innerWidth is only the part in view
    const now = performance.now(), cv = laser.cv, dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight, c = cv.getContext('2d');
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const o = cv.getBoundingClientRect();   // not at 0, 0 while zoomed
    c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H); c.translate(-o.left, -o.top);
    laser.tail = laser.tail.filter(p => now - p[2] < ((laser.look || state.style.laser).dash === 'star' ? 2 * TAIL : TAIL));
    laser.trails = laser.trails.filter(s => !s.end || now - s.end < FADE);
    c.lineCap = c.lineJoin = 'round';
    // its look: this reader's own, or that of the other window; k = its size, 1 = as thick as it always was; the trail can be dashed, dotted or a shooting star
    const { color, width, dash } = laser.look || state.style.laser, [glow, core] = BEAM[color] || BEAM['--laser-red'], k = (width || 5) / 5;
    const line = (p, a, tail) => {
      if (p.length < 2) return;
      if (dash === 'star') {
        const pts = starPoints(p), fill = (d, col, al) => { c.globalAlpha = al; c.fillStyle = col; c.fill(starPath(pts, d)); };
        fill(20 * k, `rgb(${glow})`, a * 0.28); fill(10 * k, `rgb(${glow})`, a); fill(2 * k, core, a * 0.9);
        return;
      }
      const path = () => { c.beginPath(); c.moveTo(p[0][0], p[0][1]); for (let i = 1; i < p.length - 1; i++) c.quadraticCurveTo(p[i][0], p[i][1], (p[i][0] + p[i + 1][0]) / 2, (p[i][1] + p[i + 1][1]) / 2); c.lineTo(p[p.length - 1][0], p[p.length - 1][1]); c.stroke(); };
      c.setLineDash(tail || !dash ? [] : dash === 'dash' ? [16 * k, 17 * k] : [0.01, 15 * k]);
      c.globalAlpha = a * 0.28; c.strokeStyle = `rgb(${glow})`; c.lineWidth = 13 * k; path();
      c.globalAlpha = a; c.lineWidth = 5 * k; path();
      c.globalAlpha = a * 0.9; c.strokeStyle = core; c.lineWidth = 1.6 * k; path();
      c.setLineDash([]);
    };
    for (const s of laser.trails) line(s.p, s.end ? 1 - (now - s.end) / FADE : 1);
    if (!laser.cur) line(laser.tail, dash === 'star' ? 0.7 : 0.45, true);
    if (laser.dot) {
      const [x, y] = laser.dot, g = c.createRadialGradient(x, y, k, x, y, 16 * k);
      g.addColorStop(0, `rgba(${glow},.75)`); g.addColorStop(0.45, `rgba(${glow},.3)`); g.addColorStop(1, `rgba(${glow},0)`);
      const disc = (r, f) => { c.fillStyle = f; c.beginPath(); c.arc(x, y, r, 0, 7); c.fill(); };
      c.globalAlpha = 1; disc(16 * k, g); disc(5 * k, `rgb(${glow})`); disc(2 * k, core);
    }
    if (laser.tail.length || laser.trails.some(s => s.end)) laserSoon();
  }
  function laserSoon() {
    if (!laser.cv) { laser.cv = document.createElement('canvas'); laser.cv.className = 'laser-layer'; laser.cv.setAttribute('aria-hidden', 'true'); document.body.appendChild(laser.cv); }
    if (!laser.raf) laser.raf = requestAnimationFrame(laserPaint);
  }
  function laserLift() { if (laser.cur) { laser.cur.end = performance.now(); laser.cur = null; } }
  // The laser in the other window: where it is, as shares of the slide's width, gathered per frame.
  let beam = null;
  const slideBox = () => document.getElementById('chap').getBoundingClientRect();
  function tellLaser(x, y, down) {
    if (!state.share) return;
    if (beam && beam.d !== down) sendBeam();
    if (!beam) { beam = { c: state.style.laser, d: down, p: [] }; requestAnimationFrame(sendBeam); }
    const r = slideBox(); beam.p.push([r5((x - r.left) / r.width), r5((y - r.top) / r.width)]);
  }
  function sendBeam() { if (beam && state.share) state.share({ laser: beam }); beam = null; }
  function laserFrom(m) {
    if (m.off) { laserOff(true); return; }
    if (m.up) { laserLift(); laserSoon(); return; }
    const r = slideBox(), now = performance.now(), pts = m.p.map(p => [r.left + p[0] * r.width, r.top + p[1] * r.width]);
    laser.look = m.c;
    if (m.d && !laser.cur) { laser.cur = { id: 'far', type: 'far', p: [], end: 0 }; laser.trails.push(laser.cur); } else if (!m.d) laserLift();
    pts.forEach(p => (m.d ? laser.cur.p.push(p) : laser.tail.push([p[0], p[1], now])));
    laser.dot = pts[pts.length - 1]; laserSoon();
  }
  function laserOff(quiet) { if (state.share && !quiet) { sendBeam(); state.share({ laser: { off: 1 } }); } laserLift(); laser.dot = null; laser.tail = []; if (laser.cv) laserSoon(); }
  window.addEventListener('pointerdown', e => {
    if (!laserOn(e) || e.button > 0 || (e.target.closest && e.target.closest('button, a, input, select, .spill, .timer'))) return;
    if (laser.cur) { if (e.pointerType !== 'pen' || laser.cur.type !== 'touch') return; laser.trails.pop(); laser.cur = null; }   // a stylus takes over from the hand
    laser.dot = [e.clientX, e.clientY]; laser.cur = { id: e.pointerId, type: e.pointerType, p: [[e.clientX, e.clientY]], end: 0 }; laser.trails.push(laser.cur); laser.look = null; tellLaser(e.clientX, e.clientY, 1); laserSoon();
  }, true);
  window.addEventListener('pointermove', e => {
    if (!laserOn(e) || (laser.cur && laser.cur.id !== e.pointerId)) return;
    if (!laser.cur && e.target.closest && e.target.closest('.spill, .timer')) { if (laser.dot) laserOff(); return; }   // the usual arrow over the pill
    laser.dot = [e.clientX, e.clientY]; laser.look = null; tellLaser(e.clientX, e.clientY, laser.cur ? 1 : 0);
    const evs = laser.cur && e.getCoalescedEvents ? e.getCoalescedEvents() : [];
    (evs.length ? evs : [e]).forEach(v => { if (laser.cur) laser.cur.p.push([v.clientX, v.clientY]); else laser.tail.push([v.clientX, v.clientY, performance.now()]); });
    laserSoon();
  }, true);
  ['pointerup', 'pointercancel'].forEach(t => window.addEventListener(t, e => {
    if (!laser.cur || laser.cur.id !== e.pointerId) return;
    laserLift(); if (e.pointerType === 'touch' || e.pointerType === 'pen') laser.dot = null;
    if (state.share) { sendBeam(); state.share({ laser: laser.dot ? { up: 1 } : { off: 1 } }); }
    laserSoon();
  }, true));
  document.documentElement.addEventListener('pointerleave', () => { if (laser.dot || laser.cur) laserOff(); });

  function setTool(t) {
    if (typing) endText(t === 'select' || t === 'text');
    if (state.tool === 'laser' && t !== 'laser') laserOff();
    if (t === 'pen' || t === 'pencil' || t === 'hl' || t === 'shape') before = t;
    if ((t === 'pen' || t === 'pencil') && t !== state.write) { state.write = t; saveStyle(); }
    if (t !== state.tool && (group || state.tool === 'select') && !(t === 'select' && (lone() || whole())) && !(/^(select|text)$/.test(t) && words())) setGroup(null);   // a picked shape or text stays picked for the select tool
    if (t && !state.tool) redrawAll();   // the margins may have changed since (the Contents panel, a rotated tablet)
    state.tool = t;
    document.documentElement.classList.toggle('inking', !!t);
    document.documentElement.dataset.inkTool = t || '';
    state.onChange();
  }

  // A new change to the ink. What was undone before it can no longer be redone. (A new array, never emptied in place: a stroke
  // that is taken back, such as the dots of a double-tap, puts the old one back.)
  function record(...changes) { state.undo.push(...changes); state.redo = []; }
  // Take the last change of one list back and put it on the other. Doing so turns the change into its own opposite, so undo
  // and redo are the same step.
  function step(from, to) {
    const a = from.pop();
    if (!a) return;
    if (to) to.push(a);
    if (a.type === 'clear') a.items = a.items.map(([k, v]) => { const now = state.store[k] || []; state.store[k] = v; return [k, now]; });   // whole lists: also the eraser and the select tool
    else {
      const list = (state.store[a.key] = state.store[a.key] || []);
      if (a.type === 'add') {
        if (a.out) list.splice(a.i, 0, a.stroke);
        else { a.i = list.lastIndexOf(a.stroke); if (a.i >= 0) list.splice(a.i, 1); }
        a.out = !a.out && a.i >= 0;
      } else {
        const s = a.stroke, now = { pts: s.pts, sh: s.sh, an: s.an, dy: s.dy, hid: s.hid };
        s.pts = a.before.pts;
        for (const k of ['an', 'dy', 'hid']) if (a.before[k]) s[k] = a.before[k]; else delete s[k];   // it stays with the block it had then
        if (a.before.sh) s.sh = a.before.sh; else delete s.sh;
        a.before = now;
        if (a.joined && a.back) list.splice(list.indexOf(a.joined.s), 1);
        else if (a.joined) list.splice(Math.min(a.joined.i, list.length), 0, a.joined.s);
        a.back = !a.back;
      }
    }
    if (sel && !(sel.s.sh && (state.store[sel.key] || []).includes(sel.s))) select(sel.L, null);
    save(); redrawAll(); state.onChange();
  }
  // A new color, thickness or line picked in the shapes panel also goes to the shape that has the handles, the one just drawn.
  const dressShape = v => restyle(sel.s.tool === 'hl' ? 'hl' : 'line', v);
  // Undo and redo take the last change made in what is open now (this section, its notes or its slides); changes made elsewhere
  // wait in the list until that is open again.
  // The section that was open stays in the page while another page shows, and the other way round: `scope` (app.js) says which units count now.
  const inScope = L => L.unit.isConnected && (!state.scope || state.scope(L.unit));
  const openUnits = () => new Map(state.layers.filter(inScope).map(L => [keyOf(L.unit), L.unit]));
  const keysOf = a => (a.type === 'clear' ? a.items.map(i => i[0]) : [a.key]);
  function lastHere(list) { const here = openUnits(); let i = list.length - 1; while (i >= 0 && !list[i].both && !keysOf(list[i]).some(k => here.has(k))) i--; return i; }   // both: deleted in the notes and the slides at once, taken back from anywhere
  function stepHere(from, to) {
    if (typing) endText();
    const i = lastHere(from);
    if (i < 0) return;
    const a = from.splice(i, 1)[0], here = openUnits(), us = keysOf(a).map(k => here.get(k)).filter(Boolean);
    from.push(a); step(from, to);
    const slides = document.documentElement.classList.contains('slides');
    if (us.length && !us.some(u => (slides ? u.classList.contains('cur') : false))) state.onStep(us[0]);
  }
  const undo = () => stepHere(state.undo, state.redo), redo = () => stepHere(state.redo, state.undo);

  // Clear the given units (current slide) or every unit in the current mode.
  function clear(units) {
    const targets = units || state.layers.filter(inScope).map(L => L.unit);
    const items = targets.map(u => [keyOf(u), strokes(u).slice()]).filter(([, v]) => v.length);
    if (!items.length) return;
    items.forEach(([k]) => (state.store[k] = []));
    if (sel) select(sel.L, null);
    record({ type: 'clear', items });
    save(); redrawAll(); state.onChange();
  }

  function count(units) {
    return (units || state.layers.filter(L => !state.scope || state.scope(L.unit)).map(L => L.unit)).reduce((n, u) => n + strokes(u).length, 0);
  }

  // The marks of the notes and the slides together (instructor, Dec 2026), from the store: also of units that are not on the
  // page. ids = the units' data-ids, or null for every section.
  const bothLists = ids => (ids ? [].concat(...ids.map(id => ['notes:' + id, 'slides:' + id])) : Object.keys(state.store)).map(k => [k, state.store[k] || []]).filter(([, v]) => v.length);
  const countBoth = ids => bothLists(ids).reduce((n, [, v]) => n + v.length, 0);
  function clearBoth(ids) {   // one undo brings all of it back
    const items = bothLists(ids);
    if (!items.length) return;
    if (group) setGroup(null);
    if (sel) select(sel.L, null);
    items.forEach(([k]) => (state.store[k] = []));
    record({ type: 'clear', items, both: true });
    save(); redrawAll(); state.onChange();
  }

  window.Ink = {
    init(units, opts) {
      Object.assign(state, opts || {});
      units.forEach(attach);
    },
    // Attach layers to newly loaded units, dropping layers whose units left the page (not those set aside while Python is hidden).
    attach(units) {
      state.layers = state.layers.filter(L => L.unit.isConnected || L.unit._away);
      units.forEach(u => { if (!u.classList.contains('inkpage') || !state.layers.some(L => L.unit === u)) attach(u); });   // a page keeps its layer when it is opened again
      // their pictures, also those of the other view: printing changes to it and does not wait
      PICS.load([].concat(...units.map(u => ['notes:', 'slides:'].map(m => state.store[m + u.dataset.id] || [])).flat()).filter(s => s.img).map(s => s.img));
    },
    configure(opts) { Object.assign(state, opts || {}); },
    hear, redrawAll, setTool, undo, redo, clear, count, clearBoth, countBoth,
    // How far the ink of these units reaches sideways, in unit widths: [0, 1] when none is in the margins.
    span(units) { const b = reach([].concat(...units.map(seen))); return [b[0], b[2]]; },
    // Put the handles away (Escape); false when no shape has them.
    deselect() { if (group) { setGroup(null); return true; } if (!sel) return false; const L = sel.L; select(L, null); redraw(L); return true; },
    get tool() { return state.tool; },
    get drawing() { return !!active; },
    get typing() { return !!typing; }, typeHere,
    // null until a stylus has been used (a finger always draws until then); after that whether a finger draws too
    get finger() { return penSeen ? finger : null; },
    setFinger(on) { finger = !!on; try { localStorage.setItem(FINGER_KEY, on ? '1' : '0'); } catch (e) { /* storage unavailable */ } },
    // 'pen' or 'pencil', whichever was used last
    get writer() { return state.write; },
    // { color, width } of the pen ('pen'), the pencil ('pencil'), the highlighter ('hl') or the laser ('laser'); all but the highlighter also have dash: '' | 'dash' | 'dot', and the shapes tool ('shape') also a kind (KINDS), sides, grid, fill and solid. The eraser ('er') has { mode: 'part' | 'whole', width }.
    // Text ('text') has { font, b, size, color, frame, fcolor }: of the text being typed or picked, else as the next one will be.
    style: t => { const g = t === 'text' && (typing || (state.tool === 'text' && words())); return g ? textStyle(g.L, g.s) : state.style[t]; },
    setStyle(t, v) {
      if (t === 'text' && v.fcolor && v.frame == null && !(typing || words() ? window.Ink.style('text') : state.style.text).frame) v = Object.assign({ frame: 2.5 }, v);
      state.style[t] = Object.assign({}, state.style[t], v);
      if (t === 'text' && typing) { dress(typing.L, typing.s, v); typing.ed.place(); tellText(); }
      else if (t === 'text' && state.tool === 'text' && words()) restyle('text', v);
      if (t === 'laser') laser.look = null;
      if (t === 'er') eraserPointer();
      if (t === 'shape' && state.tool === 'shape' && sel) { if (v.kind) setGroup(null); else dressShape(v.fill ? { fill: v.fill, solid: state.style.shape.solid } : v); }   // another shape: the next drag draws it, also from inside the one before
      saveStyle();
      state.onChange();
    },
    fills: kind => !OPEN.test(kind),   // has this shape an inside?
    canUndo: () => lastHere(state.undo) >= 0,
    canRedo: () => lastHere(state.redo) >= 0,
    // The marks picked with the select tool, or the shape that has the handles. info() is what state.onSelect gets: null when none are. The rest return how many marks they acted on.
    marks: { info: selInfo, copy: copyGroup, cut: () => (copyGroup(), removeGroup()), remove: removeGroup, group: bind, ungroup: unbind, duplicate, paste, all: selectAll, style: restyle, edit: () => { const g = words(); if (g) openText(g.L, g.s); }, held: () => (!clip ? 0 : clip.pic ? 1 : clip.list.length),
      heldAt: () => (clip ? clip.t : 0), hold }   // heldAt = when it was copied
  };
  let soon = 0;
  PICS.onReady = TXT.onReady = () => { if (!soon) soon = requestAnimationFrame(() => { soon = 0; redrawAll(); }); };
})();
