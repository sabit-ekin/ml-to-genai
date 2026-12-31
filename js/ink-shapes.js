/* Shapes for the pen (js/ink.js): recognize a hand-drawn line, arc, straight or curved arrow, square, rectangle, triangle, four-sided figure,
   circle, ellipse or star, and resize or move the clean version. Pure geometry: no page, no drawing.
   Tested by `node tools/test_ink_shapes.js`.
   A shape is one of
     { k: 'line',  a, b }            two end points
     { k: 'arrow', a, b, h, both? }  the head is at b; h = length of its two short lines; with both (a curved arrow too) also a head at a
     { k: 'arc',   a, b, s, h? }     part of a circle from a to b; s = its height over the chord a-b, divided by the chord
                                     (the sign is the side); with h a curved arrow
     { k: 'rect' | 'ellipse', c, r: [half width, half height], t: angle }
     { k: 'poly',  p: [points], t? } the corners: 3 or 4, the 10 of a five-pointed star, 3 to 10 of a regular polygon, or 7 or 10 of a block arrow; t = how far it was turned since it was drawn
     { k: 'axes', c, r, t, e, one?, grid? }   x and y axes in that box: the origin in its middle, or with one (the first quadrant) in its
                                     lower left corner; e = length of a head's two short lines; axes() has every line to draw
   in any unit of length: scale() changes the unit. */
(function (root) {
  'use strict';
  const { abs, atan2, cos, hypot, max, min, PI, sin } = Math;
  const dist = (a, b) => hypot(a[0] - b[0], a[1] - b[1]);
  const mean = v => v.reduce((s, x) => s + x, 0) / v.length;
  const deg = d => d * PI / 180;
  const rot = (p, t) => [p[0] * cos(t) - p[1] * sin(t), p[0] * sin(t) + p[1] * cos(t)];
  const bounds = p => { const x = p.map(q => q[0]), y = p.map(q => q[1]); return [min(...x), min(...y), max(...x), max(...y)]; };
  function segDist(q, a, b) {
    const dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy;
    const t = l2 ? max(0, min(1, ((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / l2)) : 0;
    return hypot(q[0] - a[0] - t * dx, q[1] - a[1] - t * dy);
  }
  const pathLen = p => { let s = 0; for (let i = 1; i < p.length; i++) s += dist(p[i - 1], p[i]); return s; };
  function resample(p, n) {   // n points at equal distances along the stroke
    const step = pathLen(p) / (n - 1), out = [p[0]];
    let need = step, a = p[0];
    for (let i = 1; i < p.length;) {
      const d = dist(a, p[i]);
      if (d >= need && d > 0) { a = [a[0] + (p[i][0] - a[0]) * need / d, a[1] + (p[i][1] - a[1]) * need / d]; out.push(a); need = step; }
      else { need -= d; a = p[i]; i++; }
    }
    while (out.length < n) out.push(p[p.length - 1]);
    return out.slice(0, n);
  }

  /* ---------- lines and arrows ---------- */
  // Level b with a when the line is within `tol` degrees of horizontal or vertical.
  function level(a, b, tol) {
    const dx = abs(b[0] - a[0]), dy = abs(b[1] - a[1]), t = Math.tan(deg(tol));
    return dy < dx * t ? [b[0], a[1]] : dx < dy * t ? [a[0], b[1]] : b;
  }
  const bend = (p, a, b) => max(...p.map(q => segDist(q, a, b))) / (dist(a, b) || 1);
  function asLine(p) {
    const a = p[0], b = p[p.length - 1], d = dist(a, b);
    return d > 0 && pathLen(p) < 1.15 * d && bend(p, a, b) < 0.075 ? { k: 'line', a, b: level(a, b, 5) } : null;
  }
  // The arc from a to b as n points; s as above (0 = straight).
  function curve(a, b, s, n) {
    const d = dist(a, b) || 1e-9, u = [(b[0] - a[0]) / d, (b[1] - a[1]) / d], m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    if (abs(s) < 1e-4) return [a, b];
    const S = abs(s) * d, r = (d * d / 4 + S * S) / (2 * S), phi = 2 * Math.atan(2 * abs(s)), side = Math.sign(s);
    return Array.from({ length: n }, (_, i) => {
      if (!i) return a;
      if (i === n - 1) return b;
      const t = -phi + 2 * phi * i / (n - 1), x = r * sin(t), y = side * (S - r + r * cos(t));
      return [m[0] + u[0] * x - u[1] * y, m[1] + u[1] * x + u[0] * y];
    });
  }
  const toPath = (q, o) => { let v = Infinity; for (let i = 1; i < o.length; i++) v = min(v, segDist(q, o[i - 1], o[i])); return v; };
  function asArc(p) {
    p = resample(p, 48);
    const a = p[0], b = p[47], d = dist(a, b), len = pathLen(p);
    if (d < 0.12 * len) return null;
    const u = [(b[0] - a[0]) / d, (b[1] - a[1]) / d];
    let s0 = 0;
    for (const q of p) { const v = ((q[1] - a[1]) * u[0] - (q[0] - a[0]) * u[1]) / d; if (abs(v) > abs(s0)) s0 = v; }
    if (abs(s0) < 0.06) return null;
    let best = null;
    for (let f = 0.76; f <= 1.13; f += 0.04) {
      const o = curve(a, b, s0 * f, 25), e = p.map(q => toPath(q, o)), err = mean(e);
      if (!best || err < best.err) best = { err, far: max(...e), s: s0 * f, len: pathLen(o) };
    }
    const [x0, y0, x1, y1] = bounds(p), size = hypot(x1 - x0, y1 - y0);
    if (best.err > 0.035 * size || best.far > 0.1 * size || len > 1.15 * best.len) return null;
    return { k: 'arc', a, b: level(a, b, 5), s: best.s };
  }
  // What an arrow head can be added to: a line or an arc drawn by hand.
  const stem = p => (p.length < 3 ? null : asLine(resample(p, 72)) || asArc(p));
  // Unit direction in which the shape arrives at b.
  function arrive(s, back) {
    const o = s.s ? curve(s.a, s.b, s.s, 49) : [s.a, s.b];
    let i = o.length - 2; while (i > 0 && dist(o[i], s.b) < back) i--;
    const d = dist(o[i], s.b) || 1;
    return [(s.b[0] - o[i][0]) / d, (s.b[1] - o[i][1]) / d];
  }
  const flip = s => Object.assign({}, s, { a: s.b, b: s.a }, s.s ? { s: -s.s } : {});
  // One stroke: an arc, a sharp turn, then the head drawn around its end.
  function asCurvedArrow(p) {
    const n = 120, k = 3;
    p = resample(p, n);
    for (let i = Math.round(n * 0.45); i < n - k; i++) {
      const v = [p[i][0] - p[i - k][0], p[i][1] - p[i - k][1]], w = [p[i + k][0] - p[i][0], p[i + k][1] - p[i][1]];
      if (v[0] * w[0] + v[1] * w[1] > -0.1 * hypot(...v) * hypot(...w)) continue;
      // the sharpest point of this turn
      let t = i, c = 2;
      for (let j = i; j < min(i + 2 * k, n - k); j++) {
        const x = [p[j][0] - p[j - k][0], p[j][1] - p[j - k][1]], y = [p[j + k][0] - p[j][0], p[j + k][1] - p[j][1]];
        const q = (x[0] * y[0] + x[1] * y[1]) / (hypot(...x) * hypot(...y) || 1);
        if (q < c) { c = q; t = j; }
      }
      // a shaky hand rounds the tip: look for it a little before and after too
      for (const j of [t, t - 1, t + 1, t - 2, t + 2, t - 4, t + 4, t - 7, t - 10]) {
        const arc = j < n - k && asArc(p.slice(0, j + 1));
        if (!arc) continue;
        const L = pathLen(p.slice(0, j + 1)), h = headAt(p.slice(j + 1), p[j], arrive(arc, 0.12 * L), L, 0.12);
        if (h) return Object.assign(arc, { h });
      }
      return null;
    }
    return null;
  }
  // The length of the head's short lines when q (points) is a head at tip for a shaft of length L arriving along u, or 0.
  function headAt(pts, tip, u, L, even = 0.25) {
    let left = 0, right = 0, back = 0, reach = 0;
    for (const q of pts) {
      const v = [q[0] - tip[0], q[1] - tip[1]], along = v[0] * u[0] + v[1] * u[1], side = v[0] * u[1] - v[1] * u[0];
      if (along > 0.14 * L || hypot(...v) > 0.62 * L) return 0;
      left = max(left, side); right = max(right, -side); back = max(back, -along); reach = max(reach, hypot(...v));
    }
    const big = max(left, right), small = min(left, right);
    // a short line on both sides of the shaft (one side only is a "1" or a tick)
    if (big < 0.03 * L || back < 0.03 * L || big < 3 || small < even * big) return 0;
    if (small < 0.25 * big && reach > 0.35 * L) return 0;   // uneven and long: the tail of a "y"
    return min(reach, 0.4 * L);
  }
  // One stroke: a straight shaft, then the head drawn around its end.
  function asArrow(p) {
    const a = p[0], d = p.map(q => dist(a, q)), far = max(...d), n = p.length;
    let i = d.findIndex((v, j) => v > 0.88 * far && v >= max(...d.slice(j, j + 5)));
    if (i < n * 0.3 || i > n - 4) return null;
    const tip = p[i], L = d[i];
    if (bend(p.slice(0, i + 1), a, tip) > 0.08) return null;
    const h = headAt(p.slice(i + 1), tip, [(tip[0] - a[0]) / L, (tip[1] - a[1]) / L], L);
    return h ? { k: 'arrow', a, b: level(a, tip, 5), h } : null;
  }
  // Two strokes: a "v" whose point sits on the end of a line or an arc drawn just before.
  function arrowHead(p, line) {
    if (p.length < 3 || !line) return null;
    p = resample(p, 32);
    const L = pathLen(line.s ? curve(line.a, line.b, line.s, 25) : [line.a, line.b]), chord = [p[0], p[31]];
    let i = 0, best = 0;
    p.forEach((q, j) => { const v = segDist(q, ...chord); if (v > best) { best = v; i = j; } });
    if (i < 6 || i > 25 || pathLen(p) > 1.5 * L || bend(p.slice(0, i + 1), p[0], p[i]) > 0.2 || bend(p.slice(i), p[i], p[31]) > 0.2) return null;
    const h = (dist(p[0], p[i]) + dist(p[31], p[i])) / 2, near = max(0.6 * h, 0.12 * L);
    const s = dist(p[i], line.b) <= dist(p[i], line.a) ? line : flip(line);
    if (dist(p[i], s.b) > near) return null;
    // both short lines point back along the shaft
    const u = arrive(s, h);
    if (chord.some(q => (q[0] - p[i][0]) * u[0] + (q[1] - p[i][1]) * u[1] > -0.2 * h)) return null;
    return Object.assign({}, s, { k: s.s ? 'arc' : 'arrow', h: min(h, 0.4 * L) });
  }

  /* ---------- closed shapes ---------- */
  const polyErr = (p, c) => mean(p.map(q => min(...c.map((v, i) => segDist(q, v, c[(i + 1) % c.length])))));
  function boxFit(p, kind, t) {   // the box at angle t around the points, and how far the points are from its outline
    const q = p.map(v => rot(v, -t)), [x0, y0, x1, y1] = bounds(q);
    const r = [(x1 - x0) / 2, (y1 - y0) / 2], m = [(x0 + x1) / 2, (y0 + y1) / 2];
    if (min(...r) <= 0) return { err: Infinity };
    const err = kind === 'rect' ? polyErr(q, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
      : mean(q.map(v => { const X = v[0] - m[0], Y = v[1] - m[1], f = hypot(X / r[0], Y / r[1]) || 1e-9; return abs(1 - 1 / f) * hypot(X, Y); }));
    return { err, k: kind, c: rot(m, t), r, t };
  }
  function bestBox(p, kind, size) {
    const flat = boxFit(p, kind, 0);
    let best = flat;
    for (let d = -42; d <= 45; d += 3) { const f = boxFit(p, kind, deg(d)); if (f.err < best.err) best = f; }
    // upright unless the tilt is clear
    const f = abs(best.t) <= deg(9) || flat.err < best.err * 1.25 + 0.004 * size ? flat : best;
    const [w, h] = f.r;
    if (max(w, h) / min(w, h) < 1.17) { f.r = [(w + h) / 2, (w + h) / 2]; if (kind === 'ellipse') f.t = 0; }   // a square, a circle
    return f;
  }
  const area = (a, b, c) => abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2;
  // The largest triangle and the largest four-sided figure with corners on the stroke.
  function inscribed(p) {
    const n = p.length;
    let tri = null, A3 = 0, quad = null, A4 = 0;
    for (let i = 0; i < n; i++) for (let k = i + 1; k < n; k++) {
      let one = 0, a1 = 0, two = 0, a2 = 0;
      for (let j = i + 1; j < k; j++) { const s = area(p[i], p[j], p[k]); if (s > a1) { a1 = s; one = j; } }
      for (let j = k + 1; j < n + i; j++) { const s = area(p[i], p[j % n], p[k]); if (s > a2) { a2 = s; two = j % n; } }
      if (a1 > A3) { A3 = a1; tri = [p[i], p[one], p[k]]; }
      if (a1 && a2 && a1 + a2 > A4) { A4 = a1 + a2; quad = [p[i], p[one], p[k], p[two]]; }
    }
    return { tri, quad };
  }
  function tidyTri(c) {   // a level base, then an upright side or a centered top
    c = c.map(q => q.slice());
    for (let i = 0; i < 3; i++) {
      const a = c[i], b = c[(i + 1) % 3], t = c[(i + 2) % 3], w = abs(a[0] - b[0]);
      if (abs(a[1] - b[1]) > w * Math.tan(deg(9))) continue;
      a[1] = b[1] = (a[1] + b[1]) / 2;
      const m = (a[0] + b[0]) / 2, H = abs(t[1] - a[1]);
      if (abs(t[0] - m) < 0.12 * w) t[0] = m;
      else [a, b].forEach(q => { if (abs(t[0] - q[0]) < H * Math.tan(deg(8))) t[0] = q[0]; });
      return c;
    }
    for (let i = 0; i < 3; i++) {   // no level side: an upright one
      const a = c[i], b = c[(i + 1) % 3], t = c[(i + 2) % 3], h = abs(a[1] - b[1]);
      if (abs(a[0] - b[0]) > h * Math.tan(deg(9))) continue;
      a[0] = b[0] = (a[0] + b[0]) / 2;
      const m = (a[1] + b[1]) / 2;
      if (abs(t[1] - m) < 0.12 * h) t[1] = m;
      return c;
    }
    return c;
  }
  function tidyQuad(c) {
    c = c.map(q => q.slice());
    const flat = (a, b) => abs(a[1] - b[1]) < abs(a[0] - b[0]) * Math.tan(deg(11)), up = (a, b) => abs(a[0] - b[0]) < abs(a[1] - b[1]) * Math.tan(deg(11));
    const [p, q, r, s] = c;
    if ((flat(p, r) && up(q, s)) || (up(p, r) && flat(q, s))) {   // a diamond: its diagonals are level and upright
      const [x0, y0, x1, y1] = bounds(c), X = (x0 + x1) / 2, Y = (y0 + y1) / 2;
      return [[X, y0], [x1, Y], [X, y1], [x0, Y]];
    }
    for (let i = 0; i < 4; i++) {
      const a = c[i], b = c[(i + 1) % 4];
      if (abs(a[1] - b[1]) < abs(a[0] - b[0]) * Math.tan(deg(8))) a[1] = b[1] = (a[1] + b[1]) / 2;
      else if (abs(a[0] - b[0]) < abs(a[1] - b[1]) * Math.tan(deg(8))) a[0] = b[0] = (a[0] + b[0]) / 2;
    }
    return c;
  }
  // Where the end of a stroke meets its start, looking at this share of it at both ends: what is outside i0..j0 overshoots.
  function meet(p, share, size) {
    const n = p.length, k = Math.round(n * share);
    let i0 = 0, j0 = n - 1, gap = Infinity;
    for (let i = 0; i < k; i++) for (let j = n - k; j < n; j++) { const d = dist(p[i], p[j]) + 0.002 * size * (i + n - 1 - j); if (d < gap) { gap = d; i0 = i; j0 = j; } }
    return { i0, j0, gap };
  }
  // A five-pointed star with its middle at c, w and h = half its width and height; upright, tip up, unless turned by t.
  const DIP = 0.382, TALL = (1 + cos(PI / 5)) / (2 * sin(2 * PI / 5));   // how deep the notches go; the height of an even star over its width
  function starAt(c, w, h, t) {
    const X = sin(2 * PI / 5), top = -1, low = cos(PI / 5), mid = (top + low) / 2, half = (low - top) / 2;
    return Array.from({ length: 10 }, (_, i) => {
      const r = i % 2 ? DIP : 1, a = i * PI / 5, v = rot([w * r * sin(a) / X, h * (-r * cos(a) - mid) / half], t || 0);
      return [c[0] + v[0], c[1] + v[1]];
    });
  }
  // A star in one stroke: its outline, or five lines from tip to tip that cross each other. Both become the same clean outline.
  function asStar(p, size) {
    p = resample(p, 120);
    const { i0, j0, gap } = meet(p, 0.06, size);   // less than an arm, or a star with six arms would lose one
    if (gap > 0.24 * size) return null;
    p = resample(p.slice(i0, j0 + 1), 100);
    const m = [mean(p.map(q => q[0])), mean(p.map(q => q[1]))], r = p.map(q => dist(q, m)), n = r.length;
    // once around, from the point nearest to the middle: five times far out and back in again
    const from = r.indexOf(min(...r)), tips = [], dips = [];
    let out = true, best = from, low = from;
    for (let k = 1; k <= n; k++) {
      const i = (from + k) % n;
      if (out) { if (r[i] > r[best]) best = i; else if (r[i] < 0.72 * r[best] && r[best] > 0.18 * size) { tips.push(best); out = false; low = i; } }
      if (!out) { if (r[i] < r[low]) low = i; if (r[i] > r[low] / 0.72 || k === n) { dips.push(low); out = true; best = i; } }
    }
    if (tips.length !== 5 || dips.length !== 5) return null;
    // the tips lie evenly around the middle, and the stroke visits them in the order of an outline or of crossing lines
    const T = tips.map(i => p[i]), c = [mean(T.map(q => q[0])), mean(T.map(q => q[1]))], R = T.map(q => dist(q, c)), a = T.map(q => atan2(q[1] - c[1], q[0] - c[0]));
    if (min(...R) < 0.6 * max(...R)) return null;
    const step = a.map((x, i) => { const d = a[(i + 1) % 5] - x; return atan2(sin(d), cos(d)); }), way = Math.sign(step[0]);
    const near = (d, tol) => step.every(x => abs(x * way - deg(d)) < deg(tol)), lines = near(144, 34);
    if (!lines && !near(72, 25)) return null;
    // straight from corner to corner: a flower or a cloud is not
    const v = lines ? T : T.flatMap((q, i) => [q, p[dips[i]]]);
    if (polyErr(p, v) > 0.032 * size) return null;
    // how far it is turned: the mean of what each tip says, upright when that is close
    const says = a.map(x => 5 * (x + PI / 2)), t = atan2(mean(says.map(sin)), mean(says.map(cos))) / 5, [x0, y0, x1, y1] = bounds(T);
    if (abs(t) < deg(10)) {
      let w = (x1 - x0) / 2, h = (y1 - y0) / 2;
      if (abs(Math.log(h / w / TALL)) < 0.2) { w = (w + h / TALL) / 2; h = w * TALL; }   // an even star, unless it is clearly wide or tall
      return { k: 'poly', p: starAt([(x0 + x1) / 2, (y0 + y1) / 2], w, h) };
    }
    const e = mean(R), w = e * sin(2 * PI / 5), o = rot([0, e * (cos(PI / 5) - 1) / 2], t);   // the middle of its box is not the middle of its tips
    return { k: 'poly', p: starAt([c[0] + o[0], c[1] + o[1]], w, w * TALL, t), t };
  }
  function asClosed(p, size) {
    const n = p.length, { i0, j0, gap } = meet(p, 0.2, size);
    if (gap > 0.17 * pathLen(p)) return null;
    const rest = p.slice(0, i0).concat(p.slice(j0 + 1));
    p = resample(p.slice(i0, j0 + 1), 48);
    const { tri, quad } = inscribed(p);
    const all = [bestBox(p, 'ellipse', size), bestBox(p, 'rect', size)];
    if (tri) all.push({ k: 'poly', p: tri, err: polyErr(p, tri) });
    if (quad) all.push({ k: 'poly', p: quad, err: polyErr(p, quad) * 1.9 + 0.008 * size });   // the most flexible shape has to fit clearly better
    all.sort((a, b) => a.err - b.err);
    let best = all[0];
    if (best.err > 0.05 * size) return null;
    // what was dropped has to retrace the outline or stay short: the stem of a b, d or P does not
    const o = path(best);
    if (rest.some(q => min(...o.slice(1).map((v, i) => segDist(q, o[i], v))) > 0.12 * size)) return null;
    // and no part of the outline may be missing from the stroke: a "d" has no top left corner
    if (resample(o, 40).some(q => min(...p.map((v, i) => segDist(q, v, p[(i + 1) % p.length]))) > 0.115 * size)) return null;
    if (best.k === 'rect' && abs(best.t) > deg(36) && quad) best = { k: 'poly', p: quad };
    if (best.k === 'poly') return { k: 'poly', p: best.p.length === 3 ? tidyTri(best.p) : tidyQuad(best.p) };
    return { k: best.k, c: best.c, r: best.r, t: best.t };
  }

  // The shape a stroke was meant to be, or null. pts in px; before: the line drawn just before (for a separate arrow head).
  function recognize(pts, opts) {
    const o = opts || {};
    pts = pts.map(q => [q[0], q[1]]);
    if (pts.length < 3) return null;
    const [x0, y0, x1, y1] = bounds(pts), size = hypot(x1 - x0, y1 - y0);
    const head = !o.lineOnly && size >= 6 && arrowHead(pts, o.before);
    if (head) return Object.assign(head, { joined: true });
    if (size < 24) return null;
    const p = resample(pts, 72), line = asLine(p);
    if (line || o.lineOnly) return line;
    const back = pts.slice().reverse();
    return asStar(pts, size) || asClosed(p, size) || asArrow(p) || asArrow(p.slice().reverse()) || asArc(pts) || asCurvedArrow(pts) || asCurvedArrow(back);
  }

  /* ---------- a shape as points, and its handles ---------- */
  const corner = (s, sx, sy) => { const v = rot([sx * s.r[0], sy * s.r[1]], s.t); return [s.c[0] + v[0], s.c[1] + v[1]]; };
  function path(s) {
    if (s.a) {
      const o = s.s ? curve(s.a, s.b, s.s, 49) : [s.a, s.b];
      if (!s.h) return o;
      const h = min(s.h, (s.both ? 0.36 : 0.45) * pathLen(o));
      const head = z => { const u = arrive(z, 0.7 * h), t = atan2(-u[1], -u[0]), barb = d => [z.b[0] + h * cos(t + d), z.b[1] + h * sin(t + d)]; return [barb(deg(28)), z.b, barb(deg(-28))]; };
      return (s.both ? head(flip(s)) : []).concat(o, head(s));   // always three points for a head: ink.js draws and erases it on its own when the line is dashed
    }
    if (s.k === 'poly') return s.p.concat([s.p[0]]);
    if (s.k === 'axes') { const { lines: [x, y], heads: [h, v] } = axes(s); return [x[0], x[1], h[0], h[1], h[2], h[1], s.one ? x[0] : s.c, y[0], y[1], v[0], v[1], v[2]]; }   // both axes in one line, back through the origin, for taps and boxes
    if (s.k === 'rect') return [[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]].map(q => corner(s, ...q));
    return Array.from({ length: 65 }, (_, i) => corner(s, cos(i * PI / 32), sin(i * PI / 32)));
  }
  // Coordinate axes (instructor, Dec 2026) as lists of lines: lines = [x axis, y axis], each from its plain end to its tip; heads, ticks, grid.
  // One unit is the same length both ways, so the grid has squares: 5 units on each side of the origin along the shorter axis, or 8 in the
  // first quadrant, and as many as fit along the longer one. The last one keeps clear of the head.
  function axes(s) {
    const [w, v] = s.r, o = s.one ? [-w, v] : [0, 0], X = w - o[0], Y = v + o[1], n = s.one ? 8 : 5, S = min(X, Y), e = min(s.e || 0, 0.25 * S), unit = min(S / (n + 0.6), (S - 1.1 * e) / n), tick = min(0.32 * e, 0.3 * unit);
    const at = (x, y) => { const q = rot([o[0] + x, o[1] - y], s.t || 0); return [s.c[0] + q[0], s.c[1] + q[1]]; };   // y up, as in a plot
    const count = len => max(0, Math.floor((len - max(0.6 * unit, 1.1 * e)) / unit + 1e-9)), nx = count(X), ny = count(Y), x0 = s.one ? 0 : -nx, y0 = s.one ? 0 : -ny;
    const steps = (from, to) => Array.from({ length: to - from + 1 }, (_, i) => from + i).filter(Boolean), c = e * cos(deg(28)), d = e * sin(deg(28));
    return {
      lines: [[at(s.one ? 0 : -X, 0), at(X, 0)], [at(0, s.one ? 0 : -Y), at(0, Y)]],
      heads: [[at(X - c, d), at(X, 0), at(X - c, -d)], [at(-d, Y - c), at(0, Y), at(d, Y - c)]],
      ticks: steps(x0, nx).map(i => [at(i * unit, -tick), at(i * unit, tick)]).concat(steps(y0, ny).map(i => [at(-tick, i * unit), at(tick, i * unit)])),
      grid: !s.grid ? [] : steps(x0, nx).map(i => [at(i * unit, y0 * unit), at(i * unit, ny * unit)]).concat(steps(y0, ny).map(i => [at(x0 * unit, i * unit), at(nx * unit, i * unit)]))
    };
  }
  // The box that the handles of a closed shape sit on.
  function frame(s) {
    if (s.k !== 'poly') return s;
    const t = s.t || 0, [x0, y0, x1, y1] = bounds(s.p.map(q => rot(q, -t)));
    return { c: rot([(x0 + x1) / 2, (y0 + y1) / 2], t), r: [(x1 - x0) / 2, (y1 - y0) / 2], t };
  }
  const round = s => s.k === 'ellipse' && abs(s.r[0] - s.r[1]) < 1e-3 * s.r[0];   // a circle looks the same however it is turned
  // Handles as { id, x, y }: the ends or the four corners resize, 'bend' curves a line or arrow, 'move' (off px away from
  // the shape) moves it, 'turn' (off px from a corner) turns it; the ends of a line, arc or arrow turn it already;
  // 'p0', 'p1'… move one corner of a triangle or a four-sided figure.
  // room = [left, top, right, bottom] of the page: 'move' and 'turn' go where they can be reached.
  function handles(s, off, room) {
    const at = (id, q) => ({ id, x: q[0], y: q[1] }), R = room || [-Infinity, 0, Infinity, Infinity];
    const first = list => list.find(q => q[0] >= R[0] + 10 && q[1] >= R[1] + 10 && q[0] <= R[2] - 10 && q[1] <= R[3] - 10) || list[0];
    if (s.a) {
      const d = dist(s.a, s.b) || 1, N = [-(s.b[1] - s.a[1]) / d, (s.b[0] - s.a[0]) / d], h = (s.s || 0) * d;
      const top = [(s.a[0] + s.b[0]) / 2 + N[0] * h, (s.a[1] + s.b[1]) / 2 + N[1] * h];
      let side = s.s ? Math.sign(s.s) : N[1] > 0 ? -1 : 1;   // outside the curve; above a straight line
      if (top[1] + N[1] * side * off < 10) side = -side;
      const out = [at('a', s.a), at('b', s.b), at('move', [top[0] + N[0] * side * off, top[1] + N[1] * side * off])];
      if (max(d, abs(h)) >= 44) out.push(at('bend', top));
      return out;
    }
    const f = frame(s), out = (x, y) => { const v = rot([x, y], f.t); return [f.c[0] + v[0], f.c[1] + v[1]]; }, [w, h] = f.r, e = off * Math.SQRT1_2;
    const list = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map((q, i) => at(i, corner(f, ...q)));
    list.push(at('move', first([out(0, -h - off), out(0, h + off), out(w + off, 0), out(-w - off, 0)])));
    if (!round(s)) list.push(at('turn', first([[1, -1], [-1, -1], [1, 1], [-1, 1]].map(([x, y]) => out(x * (w + e), y * (h + e))))));
    // The corners of a triangle or a four-sided figure can be moved one by one (instructor, Dec 31, 2026). A corner of the box that one of
    // them covers is marked `hid`: no handle, only the box goes through it. A square made of four points stays a box, and in a
    // small shape there is no room for both kinds.
    if (s.p && s.p.length < 5 && 2 * max(w, h) >= 44) {
      const box = list.slice(0, 4), gap = b => min(...s.p.map(q => dist(q, [b.x, b.y])));
      if (box.some(b => gap(b) > 1)) {
        box.forEach(b => { if (gap(b) < 14) b.hid = 1; });
        s.p.forEach((q, i) => list.push(at('p' + i, q)));
      }
    }
    return list;
  }
  const each = (s, fn) => Object.assign({}, s, s.a ? { a: fn(s.a), b: fn(s.b) } : s.p ? { p: s.p.map(fn) } : { c: fn(s.c) });
  const shift = (s, dx, dy) => each(s, q => [q[0] + dx, q[1] + dy]);
  function scale(s, f, about) {
    const [x, y] = about || [0, 0], o = each(s, q => [x + (q[0] - x) * f, y + (q[1] - y) * f]);
    if (s.r) o.r = [s.r[0] * f, s.r[1] * f];
    if (s.h) o.h = s.h * f;
    if (s.e) o.e = s.e * f;
    return o;
  }
  const center = s => (s.a ? [(s.a[0] + s.b[0]) / 2, (s.a[1] + s.b[1]) / 2] : frame(s).c);
  // Any shape turned by a around any point; turn() below is the one for the hand, around the middle and settling on 45 degrees.
  function rotate(s, a, c) {
    const o = each(s, q => { const v = rot([q[0] - c[0], q[1] - c[1]], a); return [c[0] + v[0], c[1] + v[1]]; });
    if (!s.a && !round(s) && a) o.t = atan2(sin((s.t || 0) + a), cos((s.t || 0) + a));
    return o;
  }
  // The angle at c from p to q, between -180 and 180 degrees.
  function angle(c, p, q) {
    const a = atan2(q[1] - c[1], q[0] - c[0]) - atan2(p[1] - c[1], p[0] - c[0]);
    return atan2(sin(a), cos(a));
  }
  // A closed shape turned by a around its middle. It settles on upright and on every 45 degrees.
  function turn(s, a) {
    if (s.a || round(s)) return s;
    const c = center(s), t0 = s.t || 0, step = PI / 4, near = Math.round((t0 + a) / step) * step;
    if (abs(t0 + a - near) < deg(3)) a = near - t0;
    const o = Object.assign({}, s, { t: atan2(sin(t0 + a), cos(t0 + a)) });
    if (s.p) o.p = s.p.map(q => { const v = rot([q[0] - c[0], q[1] - c[1]], a); return [c[0] + v[0], c[1] + v[1]]; });
    return o;
  }
  // A closed shape while the pen that drew it is still down and moves from p to q: away from the middle or toward it
  // resizes, around the middle turns. A little of either is taken for a slip of the hand. least = shortest lever.
  function pull(s, p, q, least) {
    const c = center(s), a = angle(c, p, q), f = max(0.15, dist(q, c) / max(dist(p, c), least));
    const o = abs(f - 1) < 0.05 ? s : scale(s, f, c);
    return abs(a) < deg(8) ? o : turn(o, a);
  }
  // The shape after its handle `id` was dragged to q. The opposite end or corner stays where it is; least = smallest side.
  function drag(s, id, q, least) {
    if (id === 'a') return Object.assign({}, s, { a: level(s.b, q, 2.5) });
    if (id === 'b') return Object.assign({}, s, { b: level(s.a, q, 2.5) });
    if (id === 'bend') {   // straight again when it is nearly straight
      const d = dist(s.a, s.b) || 1, m = [(s.a[0] + s.b[0]) / 2, (s.a[1] + s.b[1]) / 2];
      const v = max(-3, min(3, ((q[1] - m[1]) * (s.b[0] - s.a[0]) - (q[0] - m[0]) * (s.b[1] - s.a[1])) / (d * d)));
      const o = { k: abs(v) < 0.04 ? (s.h ? 'arrow' : 'line') : 'arc', a: s.a, b: s.b };
      if (s.h) o.h = s.h;
      if (s.both) o.both = 1;
      if (o.k === 'arc') o.s = v;
      return o;
    }
    if (typeof id === 'string' && id[0] === 'p') {   // one corner; the sides at it settle on level and upright, and it stays `least` away from the others
      const i = +id.slice(1), n = s.p.length;
      let v = level(s.p[(i + 1) % n], level(s.p[(i + n - 1) % n], q, 2.5), 2.5);
      s.p.forEach((o, j) => { const d = dist(o, v); if (j !== i && d < least) v = d ? [o[0] + (v[0] - o[0]) * least / d, o[1] + (v[1] - o[1]) * least / d] : [o[0], o[1] - least]; });
      return Object.assign({}, s, { p: s.p.map((o, j) => (j === i ? v : o)) });
    }
    const f = frame(s), sx = id === 0 || id === 3 ? -1 : 1, sy = id < 2 ? -1 : 1, O = corner(f, -sx, -sy);
    const v = rot([q[0] - O[0], q[1] - O[1]], -f.t);
    let w = max(least, v[0] * sx), h = max(least, v[1] * sy);
    const kx = w / (2 * f.r[0] || 1), ky = h / (2 * f.r[1] || 1);
    if (s.k === 'poly' ? abs(kx / ky - 1) < 0.07 : abs(w / h - 1) < 0.07) {   // keep a square square, and a triangle's proportions
      if (s.k === 'poly') { const g = (kx + ky) / 2; w = g * 2 * f.r[0]; h = g * 2 * f.r[1]; } else w = h = (w + h) / 2;
    }
    const mid = rot([sx * w / 2, sy * h / 2], f.t), c = [O[0] + mid[0], O[1] + mid[1]];
    if (s.k !== 'poly') return Object.assign({}, s, { c, r: [w / 2, h / 2] });
    const gx = w / (2 * f.r[0] || 1), gy = h / (2 * f.r[1] || 1);
    return Object.assign({}, s, { p: s.p.map(p => { const u = rot([p[0] - O[0], p[1] - O[1]], -f.t), v = rot([u[0] * gx, u[1] * gy], f.t); return [O[0] + v[0], O[1] + v[1]]; }) });
  }

  /* ---------- a shape dragged out from a to b with the shapes tool ---------- */
  // The corners of a polygon with n equal sides, standing on one of them, in a box from -1 to 1 both ways; tall = its height over its width.
  function evenPoly(n) {
    const p = Array.from({ length: n }, (_, i) => { const t = PI / 2 + PI / n + i * 2 * PI / n; return [cos(t), sin(t)]; }), [x0, y0, x1, y1] = bounds(p);
    return { tall: (y1 - y0) / (x1 - x0), p: p.map(q => [2 * (q[0] - x0) / (x1 - x0) - 1, 2 * (q[1] - y0) / (y1 - y0) - 1]) };
  }
  // A block arrow (instructor, Dec 2026), or one with a head at both ends, in a box w wide and v high, pointing right from [0, 0], the middle of its left end.
  // Its form is the usual one: the shaft 0.41 of the height, a head 0.68 of the height long but at most half of the arrow.
  function blockArrow(w, v, both) {
    const H = v / 2, S = 0.41 * H, n = min(0.68 * v, (both ? 0.36 : 0.5) * w);
    return (both ? [[0, 0], [n, -H], [n, -S]] : [[0, -S]]).concat([[w - n, -S], [w - n, -H], [w, 0], [w - n, H], [w - n, S]], both ? [[n, S], [n, H]] : [[0, S]]);
  }
  // o: { h: length of an arrow's short lines, least: smallest side, even: Shift is down (equal sides, or a line at a multiple of 45 degrees), sides: of a polygon, grid: behind axes }
  function make(kind, a, b, o) {
    const { h = 0, least = 1, even, sides = 6, grid } = o || {}, dx = b[0] - a[0], dy = b[1] - a[1], many = kind === 'poly' && evenPoly(max(3, min(10, Math.round(sides))));
    const both = /2$/.test(kind); if (both) kind = kind.slice(0, -1);   // arrow2, curve2, block2: a head at both ends
    if (kind === 'line' || kind === 'arrow' || kind === 'curve') {
      const t = Math.round(atan2(dy, dx) / (PI / 4)) * PI / 4, d = dx * cos(t) + dy * sin(t);
      const s = { k: kind === 'curve' ? 'arc' : kind, a, b: even ? [a[0] + d * cos(t), a[1] + d * sin(t)] : kind === 'curve' ? b : level(a, b, 2.5) };
      if (kind === 'curve') s.s = -0.25;   // over the top from left to right, underneath on the way back
      if (kind !== 'line') s.h = h;
      if (both) s.both = 1;
      return s;
    }
    if (kind === 'block') {   // points the way of the drag: left, right, up or down (its turn handle does the rest), and is as tall as the drag
      const up = abs(dy) > abs(dx), W = max(least, up ? abs(dy) : abs(dx)), V = even ? 0.74 * W : max(least, 0.25 * W, up ? abs(dx) : abs(dy));
      const along = (up ? dy : dx) < 0 ? -1 : 1, side = (up ? dx : dy) < 0 ? -1 : 1;
      return { k: 'poly', p: blockArrow(W, V, both).map(([x, y]) => (up ? [a[0] + side * V / 2 + y, a[1] + along * x] : [a[0] + along * x, a[1] + side * V / 2 + y])) };
    }
    let w = max(least, abs(dx)), v = max(least, abs(dy));
    if (kind === 'star') { if (even || abs(v / w / TALL - 1) < 0.07) { w = max(w, v / TALL); v = w * TALL; } }   // Shift: all five arms alike
    else if (many) { w = max(w, v / many.tall); v = w * many.tall; }   // always equal sides; its handles can stretch it afterward
    else if (even || kind === 'square' || kind === 'circle') w = v = max(w, v);
    else if (/^(rect|ellipse|axes1?)$/.test(kind) && abs(w / v - 1) < 0.07) w = v = (w + v) / 2;
    const x = a[0] + (dx < 0 ? -w : w), y0 = dy < 0 ? a[1] - v : a[1], y1 = y0 + v, X = (a[0] + x) / 2, Y = (y0 + y1) / 2;
    if (kind === 'triangle') return { k: 'poly', p: [[X, y0], [x, y1], [a[0], y1]] };
    if (kind === 'right') return { k: 'poly', p: [[a[0], y0], [x, y1], [a[0], y1]] };   // the right angle on the side where the drag began
    if (kind === 'star') return { k: 'poly', p: starAt([X, Y], w / 2, v / 2) };
    if (many) return { k: 'poly', p: many.p.map(q => [X + q[0] * w / 2, Y + q[1] * v / 2]) };
    if (/^axes/.test(kind)) return Object.assign({ k: 'axes', c: [X, Y], r: [w / 2, v / 2], t: 0, e: h }, kind === 'axes1' ? { one: 1 } : {}, grid ? { grid: 1 } : {});
    if (kind === 'diamond') return { k: 'poly', p: [[X, y0], [x, Y], [X, y1], [a[0], Y]] };
    return { k: kind === 'ellipse' || kind === 'circle' ? 'ellipse' : 'rect', c: [X, Y], r: [w / 2, v / 2], t: 0 };
  }

  root.InkShapes = { recognize, make, stem, path, axes, frame, handles, drag, shift, scale, center, angle, rotate, turn, pull, level, resample };
  if (typeof module !== 'undefined') module.exports = root.InkShapes;
})(typeof window !== 'undefined' ? window : globalThis);
