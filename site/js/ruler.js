/* A ruler for the pen (instructor, Dec 2026). It lies over the page: drag it to move it, turn it by its round handle or with two
   fingers. A line that starts at one of its two long edges with the pen, the pencil, the highlighter, or the shapes tool's line or
   arrow runs straight along that edge (begin() in js/ink.js asks Ruler.edge through state.rule). It is never saved, printed or
   copied, and in the presenter view only the lines reach the class. Loaded on first use by app.js. */
(function () {
  'use strict';
  const H = 68, NEAR = 15, STEP = 10, LIP = 12;   // height; how close to an edge a line may start; px between two marks; the strip along each edge where a tool draws
  const { PI, round, abs, cos, sin, max, min, hypot, atan2 } = Math;
  let el = null, grab, read, x = 0, y = 0, a = 0, len = 0, opts = {}, placed = false;

  function build() {
    el = document.createElement('div');
    el.className = 'ruler'; el.tabIndex = 0; el.hidden = true;
    el.setAttribute('role', 'group');
    el.setAttribute('aria-label', 'Ruler. The arrow keys move it, plus and minus turn it by one degree. Draw along an edge for a straight line.');
    el.innerHTML = '<svg aria-hidden="true"></svg><div class="rl-grab"></div>'
      + '<button class="rl-x" aria-label="Put the ruler away" title="Put the ruler away"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6L18 18M18 6L6 18"/></svg></button>'
      + '<b class="rl-a" aria-live="off"></b>'
      + '<button class="rl-t" aria-label="Turn the ruler" title="Drag to turn. Double-click for horizontal"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M19.500 12a7.500 7.500 0 11-2.200-5.300M17.800 2.800V7H13.600"/></svg></button>';
    document.body.appendChild(el);
    grab = el.querySelector('.rl-grab'); read = el.querySelector('.rl-a');
    const knob = el.querySelector('.rl-t');
    el.querySelector('.rl-x').onclick = () => show(false);
    drag(grab, false); drag(knob, true);
    knob.addEventListener('dblclick', () => { a = 0; place(); });
    grab.addEventListener('dblclick', () => { a = 0; place(); });
    el.addEventListener('keydown', e => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const go = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key], turn = { '+': -1, '=': -1, '-': 1, _: 1 }[e.key];
      if (!go && !turn) return;
      e.preventDefault(); e.stopPropagation();
      if (go) { x += go[0] * (e.shiftKey ? 1 : 8); y += go[1] * (e.shiftKey ? 1 : 8); } else a = round(a * 180 / PI + turn) * PI / 180;
      place();
    });
    addEventListener('resize', () => { if (!el.hidden) { size(); place(); } });
  }

  const upright = v => { v = v % PI; return v > PI / 2 ? v - PI : v <= -PI / 2 ? v + PI : v; };   // the ruler looks the same after half a turn
  function settle(v) { const s = PI / 12, n = round(v / s) * s; return abs(v - n) < 0.026 ? n : v; }   // it settles on every 15 degrees
  // Moving with one pointer; with two on the ruler it also turns with them.
  function drag(node, turning) {
    const on = new Map();
    let from = null;
    const start = () => { const p = [...on.values()]; from = { p: p.map(q => q.slice()), x, y, a, live: from ? from.live : false }; };
    node.addEventListener('pointerdown', e => {
      if (e.button > 0) return;
      e.preventDefault(); e.stopPropagation();
      if (on.size >= (turning ? 1 : 2)) return;
      try { node.setPointerCapture(e.pointerId); } catch (er) { /* pointer already gone */ }
      if (!on.size) from = null;
      on.set(e.pointerId, [e.clientX, e.clientY]); start(); el.classList.add('moving');
    });
    node.addEventListener('pointermove', e => {
      if (!on.has(e.pointerId)) return;
      on.set(e.pointerId, [e.clientX, e.clientY]);
      if (window.Ink && Ink.drawing) { start(); return; }   // the hand that holds it does not shift it while a line is drawn
      const p = [...on.values()], q = from.p, d = (i, k) => p[i][k] - q[i][k];
      if (!from.live) { if (p.every((_, i) => hypot(d(i, 0), d(i, 1)) < 3)) return; from.live = true; }
      if (turning) {
        const c = middle(), was = atan2(q[0][1] - c[1], q[0][0] - c[0]), now = atan2(p[0][1] - c[1], p[0][0] - c[0]);
        a = settle(from.a + now - was);
      } else if (p.length === 1) { x = from.x + d(0, 0); y = from.y + d(0, 1); }
      else {   // around the middle of the two fingers
        const ang = s => atan2(s[1][1] - s[0][1], s[1][0] - s[0][0]), t = settle(from.a + ang(p) - ang(q)), k = t - from.a;
        const m = [(q[0][0] + q[1][0]) / 2, (q[0][1] + q[1][1]) / 2], n = [(p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2], u = from.x - m[0], v = from.y - m[1];
        x = n[0] + u * cos(k) - v * sin(k); y = n[1] + u * sin(k) + v * cos(k); a = t;
      }
      place();
    });
    ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(t => node.addEventListener(t, e => {
      if (!on.delete(e.pointerId)) return;
      if (on.size) start(); else { el.classList.remove('moving'); a = upright(a); place(); }
    }));
  }

  // Where its middle is on the screen: a turned box keeps its middle. (Not x, y: these differ while the page is zoomed on an iPad.)
  function middle() { const r = el.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }
  function size() {
    len = round(min(900, 0.86 * innerWidth) / (10 * STEP)) * 10 * STEP || 300;
    if (len > 0.94 * innerWidth) len -= 5 * STEP;
    el.style.width = len + 'px'; el.style.height = H + 'px';
    el.style.setProperty('--rl-off', min(130, len / 2 - 44) + 'px');
    let d = '', t = '';
    for (let i = 1; i < len / STEP; i++) {
      const k = i % 10 ? (i % 5 ? 6 : 10) : 14, X = i * STEP;
      d += `M${X} 0V${k}M${X} ${H}V${H - k}`;
      if (i % 10 === 0) t += `<text x="${X}" y="26">${i / 10}</text>`;
    }
    const s = el.querySelector('svg');
    s.setAttribute('viewBox', `0 0 ${len} ${H}`); s.innerHTML = `<path d="${d}"/>${t}`;
  }
  function place() {
    x = max(24, min(innerWidth - 24, x)); y = max(24, min(innerHeight - 24, y));   // its middle, with both buttons, stays in reach
    el.style.transform = `translate(${x - len / 2}px, ${y - H / 2}px) rotate(${a}rad)`;
    say();
  }
  // The angle as in math: counterclockwise from horizontal, 0 to 179 degrees; with the length of the line being drawn, in the ruler's units.
  function say(l) {
    const g = ((round(-a * 180 / PI) % 180) + 180) % 180;
    read.textContent = g + '°' + (l ? ' · ' + (l / (10 * STEP)).toFixed(1) : '');
    read.style.transform = `translate(-50%, -50%) rotate(${-a}rad)`;
  }

  // The long edge at which a line `w` px wide starts when the pen is put down at (px, py): { p: a point on the line, d: its direction }.
  function edge(px, py, w) {
    if (!el || el.hidden) return null;
    const c = middle(), d = [cos(a), sin(a)], n = [-d[1], d[0]], u = px - c[0], v = py - c[1], along = u * d[0] + v * d[1], over = u * n[0] + v * n[1], side = over < 0 ? -1 : 1;
    const half = H / 2;
    if (abs(along) > len / 2 + 6 || abs(over) > half + NEAR + w / 2 || abs(over) < half - LIP) return null;
    const o = side * (half + w / 2);
    return { p: [c[0] + n[0] * o, c[1] + n[1] * o], d };
  }

  function show(on, o) {
    if (o) opts = o;
    if (!el) { if (!on) return; build(); }
    if (el.hidden === !on) return;
    el.hidden = !on;
    if (on) {
      if (!placed) { x = innerWidth / 2; y = innerHeight * 0.42; placed = true; }
      size(); place();
    }
    if (opts.onChange) opts.onChange(on);
  }
  window.Ruler = { show, edge, say, get on() { return !!el && !el.hidden; } };
})();
