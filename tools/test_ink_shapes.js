/* Tests for site/js/ink-shapes.js:  node tools/test_ink_shapes.js
   Draws each shape many times with a shaky hand (seeded), uneven corners, gaps and overshoot, at three sizes, and checks
   that it is recognized; checks that letters and scribbles are left alone; checks resizing and moving. */
const S = require('../site/js/ink-shapes.js');
let seed = 1;
const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
const g = s => (rnd() + rnd() + rnd() - 1.5) * s;
// A hand-drawn version of a polyline: wobbling (slow waves), jitter, corners a little off, optional closing gap or overshoot.
function hand(v, k, o = {}) {
  const wob = o.wob == null ? 0.022 : o.wob, size = k * 100, t = (o.turn || 0) * Math.PI / 180;
  v = v.map(([x, y]) => [x * k * Math.cos(t) - y * k * Math.sin(t) + g(size * 0.035), x * k * Math.sin(t) + y * k * Math.cos(t) + g(size * 0.035)]);
  const out = [], ph = [rnd() * 6, rnd() * 6], fr = 1.5 + rnd() * 2;
  let s = 0;
  for (let i = 1; i < v.length; i++) {
    const d = Math.hypot(v[i][0] - v[i - 1][0], v[i][1] - v[i - 1][1]), n = Math.max(2, Math.round(d / 3));
    for (let j = i === 1 ? 0 : 1; j <= n; j++) {
      s += d / n / size;
      out.push([300 + v[i - 1][0] + (v[i][0] - v[i - 1][0]) * j / n + Math.sin(s * fr * 3 + ph[0]) * size * wob + g(0.8), 300 + v[i - 1][1] + (v[i][1] - v[i - 1][1]) * j / n + Math.sin(s * fr * 2.6 + ph[1]) * size * wob + g(0.8)]);
    }
  }
  return out;
}
const ring = (a, b, from, turn) => Array.from({ length: 40 }, (_, i) => { const t = from + turn * Math.PI * 2 * i / 39; return [a * Math.cos(t), b * Math.sin(t)]; });
// An arc over a chord of length d with height s * d on one side, and a head drawn there and back at its end.
const arcPts = (d, s, side) => { const S = s * d, r = (d * d / 4 + S * S) / (2 * S), f = 2 * Math.atan(2 * s); return Array.from({ length: 30 }, (_, i) => { const t = -f + 2 * f * i / 29; return [d / 2 + r * Math.sin(t), side * (S - r + r * Math.cos(t))]; }); };
const withHead = (p, h) => { const b = p[p.length - 1], c = p[p.length - 4], t = Math.atan2(c[1] - b[1], c[0] - b[0]), q = o => [b[0] + h * Math.cos(t + o), b[1] + h * Math.sin(t + o)]; return p.concat([q(0.55), b, q(-0.55)]); };
const cases = {
  line: [() => [[0, 0], [100, 20]], 'line'],
  'steep line': [() => [[0, 0], [30, -90]], 'line'],
  square: [() => [[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]], 'rect'],
  'wide rectangle': [() => [[0, 0], [170, 0], [170, 80], [0, 80], [4, 5]], 'rect'],
  'tall rectangle, from a corner below': [() => [[0, 150], [0, 0], [70, 0], [70, 150], [-6, 150]], 'rect'],
  triangle: [() => [[50, 0], [100, 90], [0, 90], [50, 0]], 'poly3'],
  'right triangle': [() => [[0, 0], [0, 100], [120, 100], [0, 0]], 'poly3'],
  'triangle, point down': [() => [[0, 0], [100, 0], [50, 85], [3, 2]], 'poly3'],
  diamond: [() => [[60, 0], [120, 70], [60, 140], [0, 70], [60, 0]], 'poly4'],
  circle: [() => ring(50, 50, rnd() * 6, 1), 'ellipse'],
  'circle, not quite closed': [() => ring(50, 50, rnd() * 6, 0.9), 'ellipse'],
  'circle, overshoot': [() => ring(50, 50, rnd() * 6, 1.1), 'ellipse'],
  ellipse: [() => ring(85, 45, rnd() * 6, 1.02), 'ellipse'],
  'arrow, head there and back': [() => [[0, 0], [120, 10], [92, -14], [120, 10], [90, 30]], 'arrow'],
  'arrow, upward': [() => [[0, 0], [10, -120], [-12, -92], [10, -120], [32, -94]], 'arrow'],
  'arrow, closed head': [() => [[0, 0], [130, 0], [105, -18], [105, 18], [130, 0]], 'arrow'],
  'long arrow, small head': [() => [[0, 0], [240, 60], [222, 40], [240, 60], [214, 68]], 'arrow'],
  'arrow, head first': [() => [[92, -22], [120, 0], [92, 22], [120, 0], [0, 0]], 'arrow'],
  'rectangle, rounded corners': [() => [[12, 0], [138, 0], [147, 3], [150, 12], [150, 68], [147, 77], [138, 80], [12, 80], [3, 77], [0, 68], [0, 12], [3, 3], [12, 0]], 'rect'],
  'rectangle, started mid-side': [() => [[70, 0], [150, 0], [150, 80], [0, 80], [0, 0], [72, 1]], 'rect'],
  'triangle, started mid-side': [() => [[50, 90], [100, 90], [50, 0], [0, 90], [52, 90]], 'poly3'],
  'circle, 1.3 turns': [() => ring(50, 50, rnd() * 6, 1.3), 'ellipse'],
  arc: [() => arcPts(160, 0.25, 1), 'arc'],
  'shallow arc': [() => arcPts(200, 0.14, -1), 'arc'],
  'half circle': [() => arcPts(120, 0.5, 1), 'arc'],
  'arc, two thirds of a circle': [() => ring(50, 50, rnd() * 6, 0.68), 'arc'],
  'curved arrow': [() => withHead(arcPts(180, 0.28, 1), 26), 'arc>'],
  'curved arrow, other side': [() => withHead(arcPts(180, 0.28, -1), 26), 'arc>'],
  'curved arrow, half circle': [() => withHead(arcPts(120, 0.5, 1), 24), 'arc>'],
  'curved arrow, shallow': [() => withHead(arcPts(220, 0.16, -1), 28), 'arc>'],
  'curved arrow, most of a circle': [() => withHead(ring(60, 60, 1, 0.7), 24), 'arc>'],
  'curved arrow, head first': [() => withHead(arcPts(180, 0.28, 1), 26).reverse(), 'arc>'],
  // left alone
  'check mark': [() => [[0, 60], [30, 95], [95, 0]], null],
  'digit 1 with a flag': [() => [[0, 28], [28, 0], [28, 110]], null],
  'digit 7': [() => [[0, 0], [60, 0], [22, 105]], null],
  'digit 2': [() => [[4, 22], [14, 5], [34, 0], [54, 10], [55, 32], [38, 60], [0, 100], [62, 100]], null],
  'letter Z': [() => [[0, 0], [70, 0], [0, 95], [72, 95]], null],
  'letter U': [() => [[0, 0], [0, 60], [12, 88], [35, 95], [58, 88], [70, 60], [70, 0]], null],
  'letter h': [() => [[0, 0], [0, 100], [0, 62], [18, 45], [38, 52], [42, 70], [42, 100]], null],
  'letter n': [() => [[0, 40], [0, 100], [0, 62], [18, 42], [40, 48], [46, 66], [46, 100]], null],
  'letter e': [() => [[4, 66], [48, 62], [44, 42], [24, 36], [6, 48], [2, 72], [14, 94], [36, 98], [52, 86]], null],
  'letter a': [() => [[46, 48], [24, 40], [4, 54], [2, 80], [18, 98], [40, 90], [46, 50], [48, 84], [58, 98]], null],
  'letter y': [() => [[0, 40], [22, 90], [46, 40], [22, 92], [4, 130]], null],
  'letter J': [() => [[50, 0], [50, 74], [40, 94], [20, 98], [4, 82]], null],
  'digit 3': [() => [[2, 8], [26, 0], [48, 14], [40, 38], [20, 46], [48, 56], [54, 80], [32, 100], [2, 92]], null],
  'digit 5': [() => [[50, 0], [8, 0], [4, 42], [30, 36], [52, 54], [50, 84], [26, 100], [0, 90]], null],
  'letter k': [() => [[0, 0], [0, 100], [0, 66], [40, 36], [6, 64], [44, 100]], null],
  'letter V': [() => [[0, 0], [35, 95], [70, 0]], null],
  'letter b': [() => [[0, 0], [0, 100], [0, 55], [22, 42], [45, 55], [46, 82], [25, 100], [2, 94]], null],
  'digit 6': [() => [[45, 0], [15, 30], [2, 65], [10, 95], [32, 100], [50, 84], [44, 60], [22, 55], [5, 72]], null],
  'digit 9': [() => [[48, 20], [28, 2], [5, 14], [6, 40], [28, 48], [48, 30], [50, 15], [48, 60], [42, 105]], null],
  'letter d': [() => [[46, 50], [22, 42], [0, 58], [2, 84], [22, 100], [44, 88], [47, 0], [47, 100]], null],
  'letter P': [() => [[0, 100], [0, 0], [36, 2], [54, 22], [44, 44], [2, 52]], null],
  'letter S': [() => [[60, 10], [40, 0], [15, 8], [10, 28], [30, 45], [55, 58], [60, 80], [40, 97], [12, 90]], null],
  'letter L': [() => [[0, 0], [0, 100], [60, 100]], null],
  'letter W': [() => [[0, 0], [25, 90], [50, 20], [75, 90], [100, 0]], null],
  'letter N': [() => [[0, 100], [0, 0], [70, 100], [70, 0]], null],
  'wave': [() => Array.from({ length: 40 }, (_, i) => [i * 5, 25 * Math.sin(i / 3)]), null],
  'figure eight': [() => Array.from({ length: 50 }, (_, i) => [40 * Math.sin(i / 49 * 4 * Math.PI), 70 * Math.sin(i / 49 * 2 * Math.PI)]), null],
  // stars: five crossing lines, or the outline, from a tip or a notch, also turned, fat or wide
  'star, five lines': [() => star5(0), 'poly10'],
  'star, five lines, from the lower left': [() => star5(3), 'poly10'],
  'star, five lines, the other way': [() => star5(3).reverse(), 'poly10'],
  'star, five lines, not quite closed': [() => { const v = star5(3), a = v[4], b = v[5]; v[5] = [a[0] + (b[0] - a[0]) * 0.88, a[1] + (b[1] - a[1]) * 0.88]; return v; }, 'poly10'],
  'star, five lines, overshoot': [() => { const v = star5(3), a = v[4], b = v[5]; v[5] = [a[0] + (b[0] - a[0]) * 1.1, a[1] + (b[1] - a[1]) * 1.1]; return v; }, 'poly10'],
  'star, outline': [() => star10(0, 0.4), 'poly10'],
  'star, outline from a notch': [() => star10(3, 0.42), 'poly10'],
  'star, fat outline': [() => star10(0, 0.52), 'poly10'],
  'star, wide': [() => star10(0, 0.42).map(([x, y]) => [x * 1.3, y]), 'poly10'],
  'star, turned': [() => star5(0).map(([x, y]) => [x * 0.9 - y * 0.436, x * 0.436 + y * 0.9]), 'poly10'],
  // close to a star, but not one
  'four-pointed star': [() => Array.from({ length: 9 }, (_, i) => { const r = i % 2 ? 20 : 55, t = i * Math.PI / 4; return [r * Math.sin(t), -r * Math.cos(t)]; }), null],
  'flower with five petals': [() => Array.from({ length: 120 }, (_, i) => { const t = i / 119 * 2 * Math.PI, r = 14 + 42 * Math.abs(Math.cos(2.5 * t)) ** 0.6; return [r * Math.sin(t), -r * Math.cos(t)]; }), null],
  'zigzag': [() => Array.from({ length: 11 }, (_, i) => [i * 16, i % 2 ? 0 : 50]), null]
};
function star5(k) { return Array.from({ length: 6 }, (_, i) => { const t = (k + 2 * i) * 2 * Math.PI / 5; return [55 * Math.sin(t), -55 * Math.cos(t)]; }); }
function star10(k, dip) { return Array.from({ length: 11 }, (_, i) => { const j = i + k, r = j % 2 ? 55 * dip : 55, t = j * Math.PI / 5; return [r * Math.sin(t), -r * Math.cos(t)]; }); }
let bad = 0;
const check = (ok, what) => { if (!ok) { bad++; console.log('  FAIL ' + what); } };
const kind = s => (!s ? null : s.k === 'poly' ? 'poly' + s.p.length : s.k === 'arc' && s.h ? 'arc>' : s.k);
const N = 200;
for (const [name, [make, want]] of Object.entries(cases)) {
  const got = {};
  for (let i = 0; i < N; i++) { const k = kind(S.recognize(hand(make(), [0.45, 1, 2.6][i % 3]))); got[k] = (got[k] || 0) + 1; }
  const rate = (got[want] || 0) / N;
  console.log(`${(rate * 100).toFixed(0).padStart(4)}%  ${name}${rate < 1 ? '   ' + JSON.stringify(got) : ''}`);
  check(rate >= 0.95, `${name}: recognized ${rate}`);
}
// The fit: a shaky square comes out upright, equal-sided and in the right place.
for (let i = 0; i < 50; i++) {
  const q = S.recognize(hand(cases.square[0](), 1));
  if (q && q.k === 'rect') check(q.t === 0 && q.r[0] === q.r[1] && Math.abs(q.c[0] - 350) < 8 && Math.abs(q.r[0] - 50) < 8, 'square fit ' + JSON.stringify(q));
}
// A tilted rectangle stays tilted.
let tilt = 0;
for (let i = 0; i < N; i++) { const q = S.recognize(hand([[0, 0], [170, 0], [170, 80], [0, 80], [0, 0]], 1, { turn: 25 })); if (q && q.k === 'rect' && Math.abs(q.t - 25 * Math.PI / 180) < 0.1) tilt++; }
console.log(`${(tilt / N * 100).toFixed(0).padStart(4)}%  tilted rectangle keeps its tilt`); check(tilt / N >= 0.9, 'tilt');
// A separate head on a line drawn before, and a "v" somewhere else.
let two = 0, away = 0;
for (let i = 0; i < N; i++) {
  const line = { k: 'line', a: [300, 300], b: [420, 300] };
  const a = S.recognize(hand([[95, -20], [121, 1], [94, 22]], 1, { wob: 0.01 }), { before: line });
  if (a && a.k === 'arrow' && a.joined && a.b[0] === 420) two++;
  const b = S.recognize(hand([[95, 80], [121, 101], [94, 122]], 1, { wob: 0.01 }), { before: line });
  if (!b) away++;
}
console.log(`${(two / N * 100).toFixed(0).padStart(4)}%  arrow in two strokes\n${(away / N * 100).toFixed(0).padStart(4)}%  a "v" away from the line is left alone`);
check(two / N >= 0.95, 'two strokes'); check(away / N >= 0.95, 'v away');
check(S.recognize(hand([[0, 0], [5, 3], [2, 5], [0, 0]], 1, { wob: 0 })) === null, 'a tiny mark is left alone');
check(kind(S.recognize(hand(cases.square[0](), 1), { lineOnly: true })) === null, 'lineOnly: only lines');
let six = 0;   // six points are not five
for (let i = 0; i < N; i++) if (kind(S.recognize(hand(Array.from({ length: 13 }, (_, j) => { const r = j % 2 ? 32 : 55, t = j * Math.PI / 6; return [r * Math.sin(t), -r * Math.cos(t)]; }), 1))) === 'poly10') six++;
check(six / N <= 0.03, `${six} of ${N} six-pointed stars became five-pointed`);
// The fit of a star: upright, even, in the right place; a turned one keeps its turn; five crossing lines and an outline give the same star.
for (let i = 0; i < 50; i++) for (const v of [star5(i % 5), star10(0, 0.4)]) {
  const s = S.recognize(hand(v, 1)); if (!s || !s.p || s.p.length !== 10) continue;
  const f = S.frame(s), e = s.p.map((q, j) => Math.hypot(q[0] - 300 - 55 * (j % 2 ? 0.382 : 1) * Math.sin(j * Math.PI / 5), q[1] - 300 + 55 * (j % 2 ? 0.382 : 1) * Math.cos(j * Math.PI / 5)));
  check(!s.t && Math.abs(f.r[1] / f.r[0] - 0.9511) < 1e-3 && Math.max(...e) < 12, 'star fit ' + Math.max(...e).toFixed(1));
}
for (let i = 0, d = 25 * Math.PI / 180; i < 30; i++) {
  const s = S.recognize(hand(star5(0), 1, { turn: 25 })); if (!s || !s.p || s.p.length !== 10) continue;
  check(Math.abs((s.t || 0) - d) < 0.12 && Math.hypot(s.p[0][0] - 300 - 55 * Math.sin(d), s.p[0][1] - 300 + 55 * Math.cos(d)) < 9, 'turned star ' + s.t);
}
// Resizing: the opposite corner stays, the dragged corner follows, a square stays square on the diagonal.
const R = { k: 'rect', c: [100, 100], r: [50, 30], t: 0 }, near = (a, b) => Math.abs(a - b) < 1e-9;
let q = S.drag(R, 2, [250, 200], 8);
check(near(q.c[0] - q.r[0], 50) && near(q.c[1] - q.r[1], 70) && near(q.c[0] + q.r[0], 250) && near(q.c[1] + q.r[1], 200), 'corner drag');
q = S.drag({ k: 'ellipse', c: [0, 0], r: [10, 10], t: 0 }, 2, [30, 31], 8); check(near(q.r[0], q.r[1]), 'a circle stays a circle');
q = S.drag(R, 0, [900, 900], 8); check(q.r[0] === 4 && q.r[1] === 4, 'never smaller than the least size, never flipped');
const T = { k: 'poly', p: [[50, 0], [100, 100], [0, 100]] };
q = S.drag(T, 0, [-100, -100], 8); check(near(q.p[0][0], 0) && near(q.p[0][1], -100) && near(q.p[1][0], 100) && near(q.p[2][0], -100), 'triangle keeps its proportions');
const tl = Object.assign({}, R, { t: 0.5 }), h0 = S.handles(tl, 20), t2 = S.drag(tl, 2, [h0[2].x + 20, h0[2].y + 30], 8), h1 = S.handles(t2, 20);
check(Math.hypot(h1[0].x - h0[0].x, h1[0].y - h0[0].y) < 1e-6 && Math.hypot(h1[2].x - h0[2].x - 20, h1[2].y - h0[2].y - 30) < 1e-6, 'tilted corner drag');
q = S.drag({ k: 'arrow', a: [0, 0], b: [100, 0], h: 20 }, 'b', [80, 60], 8); check(q.b[0] === 80 && q.b[1] === 60 && q.a[0] === 0, 'arrow end drag');
// One corner of a triangle or a four-sided figure: the others stay; a corner of the box under it has no handle of its own.
const ids = s => S.handles(s, 26).filter(h => !h.hid).map(h => h.id).join();
check(ids(T) === '0,1,move,turn,p0,p1,p2', 'handles of a triangle: ' + ids(T));
q = S.drag(T, 'p0', [90, -40], 8); check(q.p[0][0] === 90 && q.p[0][1] === -40 && q.p[1] === T.p[1] && q.p[2] === T.p[2] && T.p[0][0] === 50, 'one corner of a triangle');
q = S.drag(T, 'p1', [160, 102], 8); check(q.p[1][0] === 160 && q.p[1][1] === 100, 'a nearly level side settles level');
q = S.drag(T, 'p0', [1, 40], 8); check(q.p[0][0] === 0 && q.p[0][1] === 40, 'a nearly upright side settles upright');
q = S.drag(T, 'p1', [0, 100], 8); check(near(Math.hypot(q.p[1][0] - q.p[2][0], q.p[1][1] - q.p[2][1]), 8), 'two corners never meet');
check(ids(S.make('diamond', [0, 0], [100, 80], {})) === '0,1,2,3,move,turn,p0,p1,p2,p3', 'handles of a diamond');
check(ids(S.make('poly', [0, 0], [100, 100], { sides: 4 })) === '0,1,2,3,move,turn' && ids(R) === '0,1,2,3,move,turn', 'a square stays a box');
check(ids(S.make('star', [0, 0], [100, 100], {})) === '0,1,2,3,move,turn' && ids(S.scale(T, 0.3)) === '0,1,2,3,move,turn', 'no corners on a star or a small triangle');
// Turning: around the middle, keeping the size; it settles on every 45 degrees; the handles turn along; a circle has no turn handle.
const close = (a, b) => Math.abs(a - b) < 1e-6, D = Math.PI / 180, side = v => v.p.map((p, i) => Math.hypot(p[0] - v.p[(i + 1) % 3][0], p[1] - v.p[(i + 1) % 3][1]));
q = S.turn(R, 20 * D); check(close(q.t, 20 * D) && close(q.c[0], 100) && close(q.r[0], 50), 'turn a rectangle');
check(close(S.turn(R, 43 * D).t, 45 * D) && close(S.turn(q, -19 * D).t, 0), 'settles on 45 degrees and upright');
q = S.turn(T, 30 * D); check(side(q).every((v, i) => close(v, side(T)[i])) && close(S.center(q)[0], 50) && close(S.center(q)[1], 50), 'turn a triangle');
let back = S.turn(q, -30 * D); check(back.p.every((p, i) => close(p[0], T.p[i][0]) && close(p[1], T.p[i][1])), 'and back');
const g0 = S.handles(q, 20), wide = S.drag(q, 2, [g0[2].x + 30, g0[2].y + 5], 8), g1 = S.handles(wide, 20);
check(close(g1[0].x, g0[0].x) && close(g1[0].y, g0[0].y) && close(wide.t, 30 * D), 'resize a turned triangle: the opposite corner stays');
const turned = S.handles(R, 20).find(h => h.id === 'turn'); check(turned.x > 150 && turned.y < 70, 'turn handle off the upper right corner');
check(S.handles(R, 20, [0, 0, 160, 400]).find(h => h.id === 'turn').x < 50, 'no room on the right: on the left');
check(!S.handles({ k: 'ellipse', c: [0, 0], r: [10, 10], t: 0 }, 20).some(h => h.id === 'turn'), 'a circle needs no turning');
// The pen still down after the snap: outward resizes, around turns, both at once do both.
q = S.pull(R, [150, 100], [200, 103], 8); check(close(q.t, 0) && q.r[0] > 99, 'outward only resizes');
q = S.pull(R, [150, 100], [100 + 51 * Math.cos(30 * D), 100 + 51 * Math.sin(30 * D)], 8); check(close(q.t, 30 * D) && close(q.r[0], 50), 'around only turns');
q = S.pull(R, [150, 100], [100 + 100 * Math.cos(-70 * D), 100 + 100 * Math.sin(-70 * D)], 8); check(close(q.t, -70 * D) && close(q.r[0], 100), 'both at once');
check(close(S.angle([0, 0], [-1, 0.1], [-1, -0.1]), 2 * Math.atan(0.1)), 'angle across 180 degrees');
// Arcs: drawn through its ends and its height; bending a line and an arrow; a head added in a second stroke, at either end.
const A = { k: 'arc', a: [0, 0], b: [100, 0], s: 0.3 };
let o = S.path(A), ys = o.map(v => v[1]);
check(near(Math.max(...ys), 30) && o[0][0] === 0 && o[o.length - 1][0] === 100, 'arc height and ends');
check(S.handles(A, 26).some(h => h.id === 'bend' && near(h.x, 50) && near(h.y, 30)), 'bend handle on the arc');
q = S.drag({ k: 'arrow', a: [0, 0], b: [100, 0], h: 20 }, 'bend', [60, -40], 8); check(q.k === 'arc' && near(q.s, -0.4) && q.h === 20, 'bend an arrow');
q = S.drag(q, 'bend', [50, 2], 8); check(q.k === 'arrow' && !q.s && q.h === 20, 'straighten it again');
q = S.drag(A, 'b', [0, 200], 8); check(near(Math.min(...S.path(q).map(v => v[0])), -60), 'an arc keeps its form when an end is dragged');
let both = 0;
for (let i = 0; i < N; i++) {
  const pts = arcPts(180, 0.28, i % 2 ? 1 : -1), st = S.stem(hand(pts, 1)), full = withHead(i % 4 < 2 ? pts : pts.slice().reverse(), 26), v = full.slice(-3);
  const w = st && S.recognize(hand(v, 1, { wob: 0.01 }), { before: st });
  if (w && w.k === 'arc' && w.h && w.joined && Math.hypot(w.b[0] - 300 - v[1][0], w.b[1] - 300 - v[1][1]) < 12 && Math.sign(w.s) === Math.sign(st.s) * (i % 4 < 2 ? 1 : -1)) both++;
}
console.log(`${(both / N * 100).toFixed(0).padStart(4)}%  curved arrow in two strokes`); check(both / N >= 0.95, 'curved arrow in two strokes');
check(S.scale(S.shift(R, 5, 6), 2).c[1] === 212, 'shift and scale');
// Shapes dragged out with the shapes tool: they fill the box of the drag in all four directions, and can be resized afterward.
const boxOf = s => { const p = S.path(s), X = p.map(v => v[0]), Y = p.map(v => v[1]); return [Math.min(...X), Math.min(...Y), Math.max(...X), Math.max(...Y)]; };
for (const kind of ['rect', 'ellipse', 'triangle', 'right', 'diamond', 'star', 'square', 'circle']) for (const [sx, sy] of [[1, 1], [-1, 1], [1, -1], [-1, -1]]) {
  const even = kind === 'square' || kind === 'circle', w = 120, h = even ? 120 : 70, s = S.make(kind, [200, 200], [200 + sx * 120, 200 + sy * 70], { least: 8 });
  const want = [sx < 0 ? 200 - w : 200, sy < 0 ? 200 - h : 200], b = boxOf(s);
  check(near(b[0], want[0]) && near(b[1], want[1]) && near(b[2], want[0] + w) && near(b[3], want[1] + h), `${kind} dragged ${sx},${sy}`);
  const c = S.handles(s, 26), d = boxOf(S.drag(s, 2, [c[2].x + 40, c[2].y + 9], 8)); check(d.every(Number.isFinite) && near(d[2], b[2] + 40), `${kind} resized`);
}
for (let n = 3; n <= 10; n++) for (const [sx, sy] of [[1, 1], [-1, 1], [1, -1], [-1, -1]]) {   // a polygon: n equal sides, on the side of the drag, standing on a side
  const s = S.make('poly', [200, 200], [200 + sx * 120, 200 + sy * 70], { least: 8, sides: n }), side = s.p.map((p, i) => Math.hypot(p[0] - s.p[(i + 1) % n][0], p[1] - s.p[(i + 1) % n][1])), b = boxOf(s), low = s.p.filter(p => near(p[1], b[3]));
  check(s.p.length === n && side.every(d => Math.abs(d - side[0]) < 1e-6) && low.length === 2 && near(sx < 0 ? b[2] : b[0], 200) && near(sy < 0 ? b[3] : b[1], 200), `polygon with ${n} sides dragged ${sx},${sy}`);
  const c = S.handles(s, 26), d = boxOf(S.drag(s, 2, [c[2].x + 40, c[2].y + 9], 8)); check(d.every(Number.isFinite) && d[2] > b[2] + 20, `polygon with ${n} sides resized`);
}
check(S.make('poly', [0, 0], [50, 50], { sides: 99 }).p.length === 10 && S.make('poly', [0, 0], [50, 50]).p.length === 6, 'polygon: 10 sides at most, 6 when nothing is said');
check(boxOf(S.make('rect', [5, 5], [5, 60], { least: 8 })).every(Number.isFinite) && S.make('rect', [0, 0], [100, 96]).r[0] === S.make('rect', [0, 0], [100, 96]).r[1], 'a flat drag, and a nearly square one');
q = S.make('line', [0, 0], [100, 80], { even: true }); check(close(q.b[0], q.b[1]) && q.b[0] > 80, 'Shift: a line at 45 degrees');
q = S.make('arrow', [0, 0], [100, 40], { h: 16 }); check(q.k === 'arrow' && q.b[1] === 40 && S.path(q).length === 5, 'arrow');
q = S.make('curve', [0, 0], [100, 0], { h: 16 }); check(near(boxOf(q)[1], -25) && S.handles(q, 26).some(h => h.id === 'bend'), 'curved arrow');
// A head at both ends, straight and curved: the two heads mirror each other, and bending or straightening keeps both.
q = S.make('arrow2', [0, 0], [100, 0], { h: 16 }); o = S.path(q); check(q.both && o.length === 8 && o[1][0] === 0 && o[3][0] === 0 && close(o[0][0], 100 - o[5][0]) && o[0][0] > 10 && o[6][0] === 100, 'two-headed arrow');
q = S.drag(q, 'bend', [50, -30], 8); check(q.k === 'arc' && q.both && S.drag(q, 'bend', [50, 1], 8).both, 'two-headed arrow bent and straightened');
q = S.make('curve2', [0, 0], [100, 0], { h: 16 }); o = S.path(q); check(q.k === 'arc' && o.length === 55 && [0, 2].every(i => close(o[i][0], 100 - o[o.length - 1 - i][0]) && close(o[i][1], o[o.length - 1 - i][1])), 'curved arrow with two heads');
// Block arrows fill the box of the drag and point its way.
for (const kind of ['block', 'block2']) for (const [dx, dy] of [[120, 70], [-120, 70], [120, -70], [-120, -70], [60, 110], [-60, -110], [60, -110]]) {
  const s = S.make(kind, [200, 200], [200 + dx, 200 + dy], { least: 8 }), b = boxOf(s), up = Math.abs(dy) > Math.abs(dx), i = up ? 1 : 0;
  check(s.p.length === (kind === 'block' ? 7 : 10) && near(b[0], Math.min(200, 200 + dx)) && near(b[1], Math.min(200, 200 + dy)) && near(b[2], Math.max(200, 200 + dx)) && near(b[3], Math.max(200, 200 + dy)), `${kind} dragged ${dx},${dy}`);
  const at = v => s.p.filter(p => near(p[i], v)).length; check(at(200 + [dx, dy][i]) === 1 && at(200) === (kind === 'block' ? 2 : 1), `${kind} points the way of the drag ${dx},${dy}`);
  const c = S.handles(s, 26), d = boxOf(S.drag(s, 2, [c[2].x + 40, c[2].y + 9], 8)); check(d.every(Number.isFinite) && d[2] > b[2] + 20, `${kind} resized`);
}
// Coordinate axes: they fill the box of the drag, the units are equal both ways, y points up, and ticks and grid stay inside, clear of the heads.
for (const kind of ['axes', 'axes1']) for (const [dx, dy] of [[300, 200], [-300, 200], [300, -200], [-180, -320], [90, 90]]) {
  const s = S.make(kind, [500, 500], [500 + dx, 500 + dy], { h: 16, least: 10, grid: 1 }), A = S.axes(s), [x, y] = A.lines, box = [Math.min(500, 500 + dx), Math.min(500, 500 + dy), Math.max(500, 500 + dx), Math.max(500, 500 + dy)];
  check(near(x[1][0], box[2]) && near(y[1][1], box[1]) && near(x[0][0], box[0]) && near(y[0][1], box[3]), `${kind} fill the drag ${dx},${dy}`);
  const o = kind === 'axes1' ? [box[0], box[3]] : [500 + dx / 2, 500 + dy / 2]; check(near(x[0][1], o[1]) && near(y[0][0], o[0]), `${kind}: where the axes cross ${dx},${dy}`);
  const up = A.grid.filter(l => near(l[0][0], l[1][0])).map(l => l[0][0]).sort((a, b) => a - b), flat = A.grid.filter(l => near(l[0][1], l[1][1])).map(l => l[0][1]).sort((a, b) => a - b), unit = Math.min(...up.map(v => Math.abs(v - o[0])));
  check(near(unit, Math.min(...flat.map(v => Math.abs(v - o[1])))) && up.length + flat.length === A.grid.length && A.ticks.length === A.grid.length, `${kind}: squares ${dx},${dy}`);
  check(Math.min(up.length, flat.length) === (kind === 'axes1' ? 8 : 10) || Math.abs(dx) === 90, `${kind}: units on the shorter axis ${dx},${dy}: ${up.length} by ${flat.length}`);
  const head = Math.abs(A.heads[0][1][0] - A.heads[0][0][0]);   // shorter on small axes
  check(up[up.length - 1] <= box[2] - head && flat[0] >= box[1] + head, `${kind}: the last unit is clear of the head ${dx},${dy}`);
  const c = S.handles(s, 26), d = S.drag(s, 2, [c[2].x + 40, c[2].y + 9], 8); check(d.k === 'axes' && d.grid === 1 && near(S.axes(d).lines[0][1][0], box[2] + 40), `${kind} resized`);
  const t = S.turn(s, Math.PI / 2), u = S.axes(t).lines[0]; check(near(u[0][0], u[1][0]) && !S.make(kind, [0, 0], [99, 80], { h: 9 }).grid && near(S.scale(s, 2).e, 32), `${kind} turned, scaled, without a grid`);
}
const t0 = Date.now(); const sq = hand(cases.square[0](), 3); for (let i = 0; i < 50; i++) S.recognize(sq); const ms = (Date.now() - t0) / 50;
console.log(`one recognition: ${ms.toFixed(1)} ms`); check(ms < 25, 'speed');
console.log(bad ? `${bad} problem(s)` : 'All shape checks passed.');
process.exit(bad ? 1 : 0);
