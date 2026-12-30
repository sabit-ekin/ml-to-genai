/* Playgrounds · World of neurons: where things stand (window.WorldScene). Turns the sizes of a network into places for world-gl.js, and
   builds the inside of one neuron: the wall with the incoming connections, the sum line, the activation curve and the gate.

   Axes: x runs from the picture to the answer, y is up, z is to the right for somebody who looks from the picture to the answer. */
(function () {
  'use strict';
  const GAP = 23, SKY = {
    night: { pos: [0.16, 0.50, 1.0], neg: [1.0, 0.36, 0.06], up: [0.18, 0.95, 0.42], down: [1.0, 0.16, 0.46], ink: [0.62, 0.72, 0.95], gold: [1.0, 0.78, 0.30], tint: [[0.50, 0.72, 1.0], [0.08, 0.86, 0.78], [0.42, 0.48, 1.0], [0.80, 0.34, 1.0], [0.24, 0.62, 1.0], [1.0, 0.70, 0.18]] },
    day: { pos: [0.145, 0.388, 0.922], neg: [0.878, 0.345, 0.047], up: [0.184, 0.541, 0.235], down: [0.839, 0.2, 0.424], ink: [0.30, 0.34, 0.42], gold: [0.788, 0.541, 0], tint: [[0.25, 0.42, 0.72], [0.059, 0.561, 0.518], [0.25, 0.32, 0.85], [0.486, 0.227, 0.929], [0.12, 0.42, 0.75], [0.788, 0.541, 0]] }
  };
  const tintOf = (sky, l, L) => SKY[sky].tint[l === 0 ? 0 : l === L ? 5 : 1 + (l - 1) % 4];

  // sizes [64, …, 10] → { pos[l][j], r[l], X[l], uv[l][j], off[g], nb, nt } and the index of every ball, tile and link
  function layout(sizes) {
    const L = sizes.length - 1, X = sizes.map((_, l) => (l - L / 2) * GAP), pos = [], r = [], uv = [];
    sizes.forEach((n, l) => {
      if (l === 0) { pos.push(Array.from({ length: n }, (_, i) => [X[0], (3.5 - Math.floor(i / 8)) * 2.3, (i % 8 - 3.5) * 2.3])); r.push(0.95); uv.push(pos[0].map(p => [p[2] / 8.05 * 0.60, p[1] / 8.05 * 0.60])); return; }
      if (l === L) { const R = 7.4; pos.push(Array.from({ length: n }, (_, k) => [X[l], R * Math.cos(k * 2 * Math.PI / n), R * Math.sin(k * 2 * Math.PI / n)])); r.push(1.5); uv.push(pos[l].map(p => [p[2] / R * 0.8, p[1] / R * 0.8])); return; }
      const c = Math.min(3.8, 13.6 / Math.sqrt(n)), m = c * Math.sqrt(n - 0.5);   // seeds of a sunflower: even spacing for any number
      pos.push(Array.from({ length: n }, (_, k) => { const q = c * Math.sqrt(k + 0.5), t = k * 2.399963; return [X[l] + 1.6 * Math.sin(k * 12.9), q * Math.cos(t), q * Math.sin(t)]; })); r.push(Math.min(1.5, c * 0.62));
      uv.push(pos[l].map(p => [p[2] / m * 0.80, p[1] / m * 0.80]));
    });
    const ballOff = [0, 0], off = []; let nb = 0, nl = 0;
    for (let l = 1; l <= L; l++) { ballOff[l] = nb; nb += sizes[l]; off.push(nl); nl += sizes[l] * sizes[l - 1]; }
    // where link i enters neuron (l, j): a place on the side that faces the picture. Left and right are swapped, as in a pinhole camera,
    // so that somebody inside who looks back at the wall sees the picture the right way round
    const port = (l, i) => { const [u, v] = uv[l - 1][i], q = Math.min(0.96, u * u + v * v); return [-Math.sqrt(1 - q), v, -u]; };
    const G = { L, sizes, X, pos, r, uv, port, off, nb, nl, ball: (l, j) => ballOff[l] + j, link: (l, i, j) => off[l - 1] + j * sizes[l - 1] + i, nt: sizes[0] + sizes[L] };
    G.ends = (l, i, j) => { const a = pos[l - 1][i], b = pos[l][j], p = port(l, i), R = r[l]; return { a: [a[0] + (l === 1 ? 0.4 : r[l - 1]), a[1], a[2]], b: [b[0] + p[0] * R, b[1] + p[1] * R, b[2] + p[2] * R], bow: GAP * 0.42 }; };
    return G;
  }
  // everything that does not change while the network learns, for E.build
  function build(G, sky) {
    const { sizes, L, pos, r } = G, balls = [], tiles = [], links = []; let q = 11; const rnd = () => (q = (q * 16807) % 2147483647) / 2147483647;
    pos[0].forEach(p => tiles.push({ x: p[0], y: p[1], z: p[2], sx: 0.38, sy: 0.98, sz: 0.98, c: tintOf(sky, 0, L) }));
    pos[L].forEach(p => tiles.push({ x: p[0] + 3, y: p[1], z: p[2], sx: 0.01, sy: 0.55, sz: 0.55, c: tintOf(sky, L, L) }));
    for (let l = 1; l <= L; l++) pos[l].forEach(p => balls.push({ x: p[0], y: p[1], z: p[2], r: r[l], c: tintOf(sky, l, L) }));
    for (let l = 1; l <= L; l++) for (let j = 0; j < sizes[l]; j++) for (let i = 0; i < sizes[l - 1]; i++) links.push(Object.assign(G.ends(l, i, j), { w: 0.052, seed: rnd(), gap: l - 1 }));
    const rings = []; for (let l = 1; l <= L; l++) rings.push({ x: G.X[l], r: l === L ? 10.4 : 15.6, c: tintOf(sky, l, L) });
    return { balls, tiles, links, rings };
  }
  const bez = (e, t) => { const u = 1 - t, k = e.bow, m = (a, b, h) => u * u * u * a + 3 * u * u * t * (a + h) + 3 * u * t * t * (b - h) + t * t * t * b; return [m(e.a[0], e.b[0], k), m(e.a[1], e.b[1], 0), m(e.a[2], e.b[2], 0)]; };

  /* ---------- the inside of neuron (l, j), in units of its radius ----------
     The sum z slides on a line from left (negative) to right (positive); the activation curve stands on that line; the height of the
     curve above z is the output, which leaves through the gate in front. */
  const RAIL = -0.17, WIDE = 0.44, HIGH = 0.42, CURVE = 44;
  function inside(G, sky, l, j, act) {
    const R = G.r[l], C = G.pos[l][j], n = G.sizes[l - 1], T = p => [C[0] + R * p[0], C[1] + R * p[1], C[2] + R * p[2]], col = tintOf(sky, l, G.L), first = l === 1;
    const loc = Array.from({ length: n }, (_, i) => G.port(l, i).map(v => v * 0.985)), ports = loc.map(p => ({ p: T(p), r: R * (first ? 0.078 : Math.min(0.085, 0.50 / Math.sqrt(n))) })); ports.push({ p: T([-0.35, -0.92, 0]), r: R * 0.075 });
    const seeds = loc.map((_, i) => (i * 0.618034) % 1);
    let zm = 1, bz = 0, by = 0;
    const Z = v => Math.max(-1.02, Math.min(1.02, v / zm)) * WIDE, am = () => (act === 'relu' && l < G.L ? zm : 1.12), A = a => RAIL + Math.max(-0.45, Math.min(1.05, a / am())) * HIGH;
    const streams = () => loc.map((p, i) => ({ a: T(p), b: T([-0.012, RAIL + 0.02, bz + (S.sign[i] >= 0 ? -0.035 : 0.035)]), bow: R * 0.34, w: R * 0.0075, seed: seeds[i], gap: 0 }))
      .concat([{ a: T([-0.35, -0.90, 0]), b: T([-0.01, RAIL - 0.03, bz]), bow: R * 0.10, w: R * 0.0075, seed: 0.3, gap: 0 }, { a: T([0.01, by, bz]), b: T([0.90, 0, 0]), bow: R * 0.36, w: R * 0.012, seed: 0.1, gap: 11 }]);
    const wires = f => {
      const w = (a, b, k, g) => ({ a: T(a), b: T(b), bow: 0, w: R * k, seed: 0, gap: g }), out = [w([0, RAIL, -WIDE], [0, RAIL, WIDE], 0.006, 10), w([0, RAIL - 0.035, 0], [0, RAIL + HIGH * 1.08, 0], 0.0035, 10), w([0, RAIL, bz], [0, by, bz], 0.008, 11), w([0, by, bz], [0, by, 0], 0.004, 11), w([0, RAIL - 0.025, -WIDE], [0, RAIL + 0.025, -WIDE], 0.006, 10), w([0, RAIL - 0.025, WIDE], [0, RAIL + 0.025, WIDE], 0.006, 10)];
      for (let k = 0; k < CURVE; k++) { const z0 = zm * (2 * k / CURVE - 1), z1 = zm * (2 * (k + 1) / CURVE - 1); out.push(w([0, A(f(z0)), Z(z0)], [0, A(f(z1)), Z(z1)], 0.0085, 12)); }
      return out;
    };
    const S = { R, C, T, col, loc, n, l, j, sign: new Float32Array(n), Z, A, RAIL, WIDE, HIGH, exit: T([0.90, 0, 0]) };
    S.def = f => ({ c: C, r: R, col, ports, streams: streams(), wires: wires(f), beads: 2, gate: { c: T([0.90, 0, 0]), r: R * 0.20, open: 0, col }, val: 0, off: 0, to: [0, R * RAIL, 0] });
    // move the bead to the sum z with output a; zmax sets the scale
    S.move = (E, f, z, a, zmax) => { zm = zmax; bz = Z(z); by = A(a); E.innerPlace('S', streams()); E.innerPlace('W', wires(f)); S.bead = T([0, RAIL, bz]); S.tip = T([0, by, bz]); S.toZ = bz; };
    return S;
  }
  window.WorldScene = { GAP, SKY, tintOf, layout, build, inside, bez };
})();
