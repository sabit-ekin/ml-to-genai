/* Playgrounds catalog: every lab on the Playgrounds tab (#playgrounds). PG_TOPICS below holds the categories and the order.
   slug     the lab's address (#play-slug) and its files js/play/<slug>-algo.js (pure algorithms, tested in node by
            tools/check_playgrounds.py) and js/play/<slug>.js (the page)
   ready    false shows the card as "coming soon"
   methods  what the lab covers (chips on the card, and the search index)
   notes    sections of the course notes that teach these methods (pids like '4.5')
   uses     shared extras loaded before the lab (js/play/<use>-algo.js and <use>.js), e.g. 'data' for Your data
   algos    other labs' algorithm files this lab reuses (vaegan: generative), loaded before its own
   scripts  other files loaded first, e.g. a section's widget file whose math the lab reuses (pinn: js/widgets-ch09b.js)
   next     two or three related labs, linked under the lab: [slug, what it adds]; every open lab has them (tools/check_plan_labs.js)
   tagline  the one line under the card title (blurb is the lab page's intro and is searched)
   thumb    the card image: an inline SVG (viewBox 0 0 160 96) drawn with the palette tokens, from TH below */
(function () {
  const v = n => `var(--p-${n})`, s = n => `var(--p-${n}-soft)`;
  const svg = b => `<svg viewBox="0 0 160 96" aria-hidden="true">${b}</svg>`;

  /* ---- card images (style B, Dec 2026): each fills its frame and shows the method at work.
     Hover animation (CSS in index.html): paths with class "an" and pathLength="1" draw in, marks with class "pop" (and --i
     for the delay) pop in. Use "an" only on solid <path> strokes (a dash pattern would be lost while it draws). */
  const R = i => { const x = Math.sin(i * 12.9898 + 78.233) * 43758.5453; return x - Math.floor(x); };
  const HALO = 'var(--surface)';
  const f1 = n => +n.toFixed(1);
  /* Light look (instructor, Dec 26, 2026: the lines and shapes were too thick and filled). The drawings below keep their own
     numbers; `light` turns every one of them down in the same way: lines above 1 unit get thinner (3.4 becomes 1.7) and
     palette fills paler (solid becomes 0.55). Bands of 8 units and more are areas, not lines, and stay. Marks are small rings. */
  const light = b => b.replace(/stroke-width="([\d.]+)"/g, (m, w) => (w <= 1 || w >= 8 ? m : `stroke-width="${+(1 + (w - 1) * 0.3).toFixed(2)}"`))
    .replace(/(fill="var\(--p-\w+\)" fill-opacity=")([\d.]+)"/g, (m, a, o) => `${a}${+(o <= 0.25 ? o * 0.76 : 0.19 + (o - 0.25) * 0.48).toFixed(3)}"`);
  const mark = (r, c) => (r < 2.6 ? [f1(r * 0.7), v(c), 'none'] : [f1(r * 0.76), s(c), v(c)]);   // radius, fill, outline: the smallest marks stay solid
  const dot = (x, y, r, c, i) => { const [q, f, e] = mark(r, c); return `<circle class="pop" style="--i:${i}" cx="${f1(x)}" cy="${f1(y)}" r="${q}" fill="${f}" stroke="${e}"/>`; };
  const box = (x, y, r, c, i) => { const [q, f, e] = mark(r, c); return `<rect class="pop" style="--i:${i}" x="${f1(x - q)}" y="${f1(y - q)}" width="${2 * q}" height="${2 * q}" rx=".8" fill="${f}" stroke="${e}"/>`; };
  const tx = (x, y, t, size, fill, extra) => `<text x="${f1(x)}" y="${f1(y)}" font-size="${size}" fill="${fill}" font-family="Noto UI, Open Sans, Arial, sans-serif"${extra ? ' ' + extra : ''}>${t}</text>`;
  const pd = p => 'M' + p.map(q => f1(q[0]) + ' ' + f1(q[1])).join('L');
  const draw = (d, c, w, extra) => `<path class="an" pathLength="1" d="${d}" fill="none" stroke="${v(c)}" stroke-width="${w}" stroke-linejoin="round" stroke-linecap="round"${extra ? ' ' + extra : ''}/>`;
  const gauss = (mu, sg, amp, base) => { const p = []; for (let x = 6; x <= 154; x += 2) p.push([x, base - amp * Math.exp(-0.5 * ((x - mu) / sg) ** 2)]); return p; };
  const B = (bg, body) => svg(light(body));   // no background color (instructor, Dec 26, 2026); bg names the lab's main color

  const TH = {
    classify: () => {
      let o = `<path d="M88 0C70 30 96 62 76 96" fill="none" stroke="${v('slate')}" stroke-width="12" stroke-opacity=".1"/>`;
      o += `<path d="M74 0C56 30 82 62 62 96" fill="none" stroke="${v('orange')}" stroke-opacity=".55" stroke-dasharray="3 3"/><path d="M102 0C84 30 110 62 90 96" fill="none" stroke="${v('blue')}" stroke-opacity=".55" stroke-dasharray="3 3"/>`;
      o += draw('M88 0C70 30 96 62 76 96', 'slate', 2);
      [[20, 18], [38, 40], [16, 58], [50, 72], [30, 84], [54, 22], [62, 50], [12, 36], [42, 60]].forEach(([x, y], i) => (o += dot(x, y, 3.8, 'orange', i)));
      [[112, 16], [130, 38], [104, 56], [140, 70], [118, 84], [146, 22], [96, 34], [124, 60], [150, 50]].forEach(([x, y], i) => (o += box(x, y, 3.4, 'blue', i + 9)));
      o += `<circle cx="66" cy="30" r="8" fill="none" stroke="${v('purple')}" stroke-width="1.8"/><circle cx="66" cy="30" r="2" fill="${v('purple')}"/>`;
      o += `<rect class="pop" style="--i:18" x="74" y="8" width="30" height="13" rx="6.5" fill="${s('purple')}" stroke="${v('purple')}"/>` + tx(89, 17.4, '0.82', 7.5, v('purple'), 'text-anchor="middle" font-weight="700"');
      return B('blue', o);
    },
    activation: () => {
      const f = [[z => 1 / (1 + Math.exp(-2.2 * z)), 'blue'], [z => Math.tanh(1.6 * z), 'teal'], [z => Math.max(0, z), 'orange']], X = z => 80 + 24 * z, Y = a => 58 - 26 * a, pts = g => { const p = []; for (let z = -3.1; z <= 3.1; z += 0.1) { const y = Y(g(z)); if (y > 5) p.push([X(z), y]); } return p; };
      let o = `<rect x="6" y="0" width="50" height="96" fill="${v('rose')}" fill-opacity=".09"/><path d="M4 58H156M80 4V92" stroke="${v('slate')}" stroke-opacity=".55" fill="none"/>`;
      f.forEach(([g, c]) => (o += draw(pd(pts(g)), c, 3.4)));
      o += `<path d="M108 6V90" stroke="${v('slate')}" stroke-width="1.4" stroke-dasharray="3 3" fill="none"/>`;
      f.forEach(([g, c], i) => (o += dot(108, Y(g(28 / 24)), 4.4, c, 3 + i)));
      return B('blue', o + tx(12, 16, 'f(z)', 12, v('slate'), 'font-weight="700"'));
    },
    loss: () => {
      const f = [[r => r * r, 'blue'], [r => Math.abs(r), 'orange'], [r => (Math.abs(r) < 1 ? r * r / 2 : Math.abs(r) - 0.5), 'green']], X = r => 80 + 24 * r, Y = l => 82 - 17 * l, pts = g => { const p = []; for (let r = -3.1; r <= 3.1; r += 0.1) { const y = Y(g(r)); if (y > 5) p.push([X(r), y]); } return p; };
      let o = `<rect x="76" y="0" width="8" height="96" fill="${v('teal')}" fill-opacity=".22"/><path d="M4 82H156" stroke="${v('slate')}" stroke-opacity=".55" fill="none"/>`;
      f.forEach(([g, c]) => (o += draw(pd(pts(g)), c, 3.4)));
      o += `<path d="M${X(2)} 6V82" stroke="${v('slate')}" stroke-width="1.4" stroke-dasharray="3 3" fill="none"/>`;
      f.forEach(([g, c], i) => (o += dot(X(2), Y(g(2)), 4.4, c, 3 + i)));
      return B('gold', o + tx(126, 93, 'error', 11, v('slate'), 'font-weight="700"'));
    },
    optimize: () => {
      let o = '';
      [50, 40, 31, 23, 15, 8].forEach(r => (o += `<ellipse cx="110" cy="56" rx="${r * 1.6}" ry="${r}" fill="${v('teal')}" fill-opacity=".1" stroke="${v('teal')}" stroke-opacity=".45"/>`));
      const gd = [[14, 12], [36, 48], [48, 20], [64, 54], [74, 36], [86, 60], [96, 50], [110, 56]];
      o += draw(pd(gd), 'orange', 2);
      gd.slice(1, -1).forEach(([x, y], i) => (o += `<circle class="pop" style="--i:${i + 4}" cx="${x}" cy="${y}" r="1.6" fill="${v('orange')}"/>`));
      o += draw('M14 12C40 18 58 74 92 64S106 54 110 56', 'purple', 2.2);
      o += draw(pd([[14, 12], [44, 26], [72, 40], [96, 51], [110, 56]]), 'blue', 2.2);
      o += dot(14, 12, 4, 'slate', 0);
      o += `<path class="pop" style="--i:12" d="M110 49l2 4.6 5 .4-3.8 3.3 1.2 4.9-4.4-2.6-4.4 2.6 1.2-4.9-3.8-3.3 5-.4z" fill="${v('gold')}" stroke="${HALO}" stroke-width=".8"/>`;
      [['GD', 'orange'], ['momentum', 'purple'], ['Adam', 'blue']].forEach(([t, c], i) => (o += `<rect x="112" y="${8.2 + i * 10}" width="7" height="1.4" fill="${v(c)}"/>` + tx(121, 11 + i * 10, t, 6.2, v(c), 'font-weight="700"')));
      return B('teal', o);
    },
    neural: () => {
      const L = [[22, [24, 48, 72]], [62, [14, 36, 58, 80]], [102, [14, 36, 58, 80]], [140, [36, 60]]];
      let o = '', k = 0;
      for (let i = 0; i < 3; i++) for (const a of L[i][1]) for (const b of L[i + 1][1]) {
        const w = R(++k) * 2 - 1;
        o += `<line x1="${L[i][0]}" y1="${a}" x2="${L[i + 1][0]}" y2="${b}" stroke="${v(w > 0 ? 'blue' : 'rose')}" stroke-opacity="${(0.3 + 0.6 * Math.abs(w)).toFixed(2)}" stroke-width="${(0.5 + 2.4 * Math.abs(w)).toFixed(2)}"/>`;
      }
      o += draw('M62 36L102 58', 'gold', 3.4);
      k = 0;
      L.forEach(([x, ys], i) => ys.forEach(y => {
        const a = 0.3 + 0.7 * R(100 + k), c = ['blue', 'purple', 'purple', 'orange'][i];
        o += `<g class="pop" style="--i:${k++}"><circle cx="${x}" cy="${y}" r="6.4" fill="${HALO}" stroke="${v(c)}" stroke-width="1.6"/><circle cx="${x}" cy="${y}" r="${(1.5 + 3 * a).toFixed(1)}" fill="${v(c)}" fill-opacity=".9"/></g>`;
      }));
      return B('purple', o);
    },
    // layers standing in space, a signal running through them, and one neuron opened up
    world: () => {
      const L = [[52, 34, 9, 'teal'], [84, 28, 7.5, 'blue'], [112, 22, 6, 'purple']], P = L.map(([cx, ry, rx], l) => Array.from({ length: 8 - l }, (_, k) => { const a = k * 6.283 / (8 - l) + l * 0.5, q = 0.55 + 0.4 * R(k + 9 * l); return [cx + rx * q * Math.cos(a), 46 + ry * q * Math.sin(a)]; }));
      const T = []; let o = '', k = 0; for (let c = 0; c < 4; c++) for (let r = 0; r < 6; r++) T.push([8 + c * 5.4, 14 + r * 10.6 + c * 1.7, c, r]);
      const bow = (a, b) => `M${f1(a[0])} ${f1(a[1])}C${f1((a[0] + b[0]) / 2)} ${f1(a[1])} ${f1((a[0] + b[0]) / 2)} ${f1(b[1])} ${f1(b[0])} ${f1(b[1])}`, line = (a, b, w) => `<path d="${bow(a, b)}" fill="none" stroke="${v(w > 0.32 ? 'blue' : 'orange')}" stroke-opacity="${(0.18 + 0.4 * R(++k)).toFixed(2)}" stroke-width=".8"/>`;
      T.forEach((t, i) => { if (i % 2) o += line([t[0] + 5, t[1] + 4], P[0][i % 8], R(i)); });
      for (let l = 0; l < 2; l++) P[l].forEach((a, i) => P[l + 1].forEach((b, j) => { if ((i + j) % 2) o += line(a, b, R(i * 7 + j + l)); }));
      P[2].forEach((a, i) => (o += line(a, [146, 18 + (i % 5) * 14], R(i + 40))));
      L.forEach(([cx, ry, rx, c]) => (o += `<ellipse cx="${cx}" cy="46" rx="${rx + 3}" ry="${ry + 4}" fill="none" stroke="${v(c)}" stroke-width="1.2" stroke-opacity=".8"/>`));
      T.forEach(([x, y, c, r]) => (o += `<path d="M${f1(x)} ${f1(y)}l4.6 1.5v9l-4.600-1.500z" fill="${v('slate')}" fill-opacity="${(c === 1 || c === 2) && r > 0 && r < 5 ? 1 : 0.22}"/>`));
      o += draw(`${bow([18, 44], P[0][2])}${bow(P[0][2], P[1][4]).replace('M', 'L')}${bow(P[1][4], P[2][1]).replace('M', 'L')}${bow(P[2][1], [146, 46]).replace('M', 'L')}`, 'gold', 5);
      P.forEach((p, l) => p.forEach(([x, y], i) => (o += dot(x, y, 4.2 - l * 0.5, L[l][3], i + l * 4))));
      [0, 1, 2, 3, 4].forEach(i => (o += dot(146, 18 + i * 14, i === 2 ? 5.5 : 3.4, 'gold', 20 + i)));
      return B('blue', o);
    },
    // questions on the left, the blocks of a network on the right, and the code below them
    designer: () => {
      let o = '', k = 0; const ans = [['blue', 26], ['teal', 20], ['purple', 23]];
      ans.forEach(([c, w], i) => {
        const y = 10 + i * 27;
        o += `<g class="pop" style="--i:${k++}"><rect x="8" y="${y}" width="44" height="21" rx="6" fill="${HALO}" stroke="${v(c)}" stroke-width="1.6"/><circle cx="17" cy="${y + 10.5}" r="4.6" fill="${s(c)}"/>` + tx(17, y + 13.2, '?', 7.4, v(c),'text-anchor="middle" font-weight="700"') + `<rect x="25" y="${y + 6}" width="${w - 4}" height="3" rx="1.5" fill="${v(c)}" fill-opacity=".75"/><rect x="25" y="${y + 12}" width="${w - 10}" height="3" rx="1.5" fill="${v(c)}" fill-opacity=".35"/></g>`;
        o += draw(`M53 ${y + 10.5}C62 ${y + 10.5} 58 34 68 34`, c, 1.6);
      });
      [['teal', 40, 13], ['gold', 28, 11], ['blue', 17, 11], ['rose', 9, 11]].forEach(([c, h, w], i) => {
        const x = 72 + i * 21.5, y = 34 - h / 2;
        if (i < 2) o += `<rect class="pop" style="--i:${k}" x="${x + 4}" y="${y - 4}" width="${w}" height="${h}" rx="3" fill="${s(c)}" stroke="${v(c)}" stroke-width="1.2"/>`;
        o += `<rect class="pop" style="--i:${k++}" x="${x}" y="${y}" width="${w}" height="${h}" rx="3" fill="${v(c)}" fill-opacity=".8" stroke="${v(c)}" stroke-width="1.2"/>`;
        if (i < 3) o += draw(`M${x + w + (i < 2 ? 4.5 : 1)} 34H${x + 20.5}`, 'slate', 1.5);
      });
      o += `<rect x="70" y="62" width="82" height="26" rx="5" fill="${HALO}" stroke="${v('slate')}" stroke-opacity=".5"/>`;
      [[0, 14, 'purple', 26, 'blue'], [6, 10, 'teal', 34, 'slate'], [6, 18, 'orange', 18, 'slate']].forEach(([a, w1, c1, w2, c2], i) => (o += `<g class="pop" style="--i:${k++}"><rect x="${76 + a}" y="${67 + i * 6.4}" width="${w1}" height="2.8" rx="1.4" fill="${v(c1)}" fill-opacity="1"/><rect x="${79 + a + w1}" y="${67 + i * 6.4}" width="${w2}" height="2.8" rx="1.4" fill="${v(c2)}" fill-opacity=".55"/></g>`));
      return B('gold', o);
    },
    cluster: () => {
      const C = [[42, 34, 'blue'], [118, 30, 'rose'], [86, 72, 'green']];
      let o = `<path d="M80 0L76 52L0 92M76 52L160 70" fill="none" stroke="${v('slate')}" stroke-opacity=".35" stroke-dasharray="3 3"/>`;
      C.forEach(([x, y, c]) => (o += `<ellipse cx="${x}" cy="${y}" rx="30" ry="20" fill="${v(c)}" fill-opacity=".1" stroke="${v(c)}" stroke-opacity=".5"/><ellipse cx="${x}" cy="${y}" rx="17" ry="11" fill="${v(c)}" fill-opacity=".14" stroke="${v(c)}" stroke-opacity=".6"/>`));
      let k = 0;
      C.forEach(([cx, cy, c], j) => { for (let i = 0; i < 9; i++) { const a = R(j * 50 + i) * 6.283, r = 4 + 16 * R(j * 50 + i + 20); o += dot(cx + r * Math.cos(a) * 1.3, cy + r * Math.sin(a) * 0.8, 2.8, c, k++); } });
      C.forEach(([x, y]) => (o += `<g class="pop" style="--i:${k++}"><path d="M${x - 5} ${y - 5}l10 10m0-10l-10 10" stroke="${HALO}" stroke-width="5" stroke-linecap="round"/><path d="M${x - 5} ${y - 5}l10 10m0-10l-10 10" stroke="var(--ink)" stroke-width="2.4" stroke-linecap="round"/></g>`));
      return B('gold', o);
    },
    dimred: () => {
      // a Swiss roll seen end-on (a spiral), unrolled into a strip; colors follow the position along the roll
      const C = ['blue', 'teal', 'green', 'gold', 'orange', 'rose'], N = 36;
      const col = i => C[Math.min(5, Math.floor(i / N * 6))];
      const sp = []; for (let i = 0; i <= 80; i++) { const t = 1.5 * Math.PI + i / 80 * 3 * Math.PI; sp.push([40 + 2.2 * t * Math.cos(t), 48 + 2.2 * t * Math.sin(t)]); }
      let o = `<path d="${pd(sp)}" fill="none" stroke="${v('slate')}" stroke-opacity=".25" stroke-width="9" stroke-linecap="round"/>`;
      for (let i = 0; i < N; i++) { const t = 1.5 * Math.PI + (i + 0.5) / N * 3 * Math.PI, j = (R(i) - 0.5) * 4; o += dot(40 + (2.2 * t + j) * Math.cos(t), 48 + (2.2 * t + j) * Math.sin(t), 2.4, col(i), i); }
      o += draw('M76 48H90', 'slate', 2) + `<path d="M86 43l5 5-5 5" fill="none" stroke="${v('slate')}" stroke-width="2"/>`;
      o += `<rect x="98" y="28" width="56" height="40" rx="3" fill="var(--surface)" fill-opacity=".5" stroke="${v('slate')}" stroke-opacity=".4"/>`;
      for (let i = 0; i < N; i++) o += dot(102 + (i / (N - 1)) * 48, 34 + (i % 3) * 14 + (R(i + 9) - 0.5) * 6, 2.4, col(i), N + i);
      o += tx(40, 92, '3-D roll', 6.5, 'var(--ink)', 'text-anchor="middle" font-weight="700"') + tx(126, 80, '2-D map', 6.5, 'var(--ink)', 'text-anchor="middle" font-weight="700"');
      return B('green', o);
    },
    rl: () => {
      // a real value iteration on a 7 x 4 grid: goal +1, trap -1, two walls, gamma 0.9; arrows follow the greedy policy
      const W = 7, H = 4, G = [6, 0], T = [6, 1], wall = (i, j) => i === 3 && (j === 1 || j === 2);
      const term = (i, j) => (i === G[0] && j === G[1]) || (i === T[0] && j === T[1]);
      let V = Array.from({ length: W }, () => Array(H).fill(0));
      const M = [[1, 0], [0, -1], [-1, 0], [0, 1]];
      const nb = (i, j, m) => { const a = i + m[0], b = j + m[1]; return a < 0 || b < 0 || a >= W || b >= H || wall(a, b) ? [i, j] : [a, b]; };
      const val = (i, j) => (i === G[0] && j === G[1] ? 1 : i === T[0] && j === T[1] ? -1 : V[i][j]);
      for (let it = 0; it < 40; it++) V = V.map((c, i) => c.map((_, j) => (term(i, j) || wall(i, j) ? 0 : Math.max(...M.map(m => 0.9 * val(...nb(i, j, m)))))));
      let o = '', k = 0;
      for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
        const x = 10 + i * 20, y = 8 + j * 20;
        if (wall(i, j)) { o += `<rect x="${x}" y="${y}" width="19" height="19" fill="${v('slate')}" fill-opacity="1"/>`; continue; }
        if (term(i, j)) { const g = i === G[0] && j === G[1]; o += `<rect class="pop" style="--i:${30}" x="${x}" y="${y}" width="19" height="19" fill="${v(g ? 'gold' : 'rose')}" fill-opacity=".5"/>` + tx(x + 9.5, y + 13, g ? '+1' : '−1', 7.5, 'var(--ink)','text-anchor="middle" font-weight="700"'); continue; }
        o += `<rect class="pop" style="--i:${k++}" x="${x}" y="${y}" width="19" height="19" fill="${v('teal')}" fill-opacity="${(0.1 + 0.75 * Math.max(0, V[i][j])).toFixed(2)}"/>`;
        let best = 0; M.forEach((m, q) => { if (val(...nb(i, j, m)) > val(...nb(i, j, M[best]))) best = q; });
        const [dx, dy] = M[best], cx = x + 9.5, cy = y + 9.5;
        o += `<path d="M${f1(cx - dx * 5)} ${f1(cy - dy * 5)}L${f1(cx + dx * 5)} ${f1(cy + dy * 5)}m${f1(-dx * 3 - dy * 3)} ${f1(-dy * 3 + dx * 3)}l${f1(dx * 3 + dy * 3)} ${f1(dy * 3 - dx * 3)}l${f1(-dx * 3 + dy * 3)} ${f1(-dy * 3 - dx * 3)}" fill="none" stroke="var(--ink)" stroke-opacity=".7" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>`;
      }
      o += `<rect x="9.5" y="67.5" width="20" height="20" fill="none" stroke="${v('orange')}" stroke-width="1.8"/>` + tx(19.5, 94.5, 'V = ' + V[0][3].toFixed(2), 5.6, v('orange'), 'text-anchor="middle" font-weight="700"');
      return B('slate', o);
    },
    search: () => {
      // a real A* search (Manhattan heuristic) on a 10 x 6 grid with two walls: expanded cells, the frontier and the path
      const W = 10, H = 6, S = [0, 5], Gl = [9, 0], wall = (i, j) => (i === 3 && j <= 3) || (i === 6 && j >= 2);
      const h = (i, j) => Math.abs(i - Gl[0]) + Math.abs(j - Gl[1]), key = (i, j) => i + ',' + j;
      const g = { [key(...S)]: 0 }, par = {}, closed = [], open = [S];
      while (open.length) {
        open.sort((a, b) => (g[key(...a)] + h(...a)) - (g[key(...b)] + h(...b)) || h(...a) - h(...b));
        const [i, j] = open.shift(); if (closed.some(c => c[0] === i && c[1] === j)) continue;
        closed.push([i, j]); if (i === Gl[0] && j === Gl[1]) break;
        [[1, 0], [-1, 0], [0, 1], [0, -1]].forEach(([dx, dy]) => { const a = i + dx, b = j + dy, kk = key(a, b); if (a < 0 || b < 0 || a >= W || b >= H || wall(a, b)) return; if (g[kk] === undefined || g[key(i, j)] + 1 < g[kk]) { g[kk] = g[key(i, j)] + 1; par[kk] = [i, j]; open.push([a, b]); } });
      }
      const cx = i => 5 + i * 15 + 7, cy = j => 3 + j * 15 + 7;
      let o = '';
      for (let i = 0; i < W; i++) for (let j = 0; j < H; j++) {
        const x = 5 + i * 15, y = 3 + j * 15;
        if (wall(i, j)) o += `<rect x="${x}" y="${y}" width="14" height="14" fill="${v('slate')}" fill-opacity="1"/>`;
        else o += `<rect x="${x}" y="${y}" width="14" height="14" fill="${v('slate')}" fill-opacity=".1"/>`;
      }
      closed.forEach(([i, j], n) => (o += `<rect class="pop" style="--i:${n}" x="${5 + i * 15}" y="${3 + j * 15}" width="14" height="14" fill="${v('orange')}" fill-opacity=".55"/>`));
      open.filter(([i, j]) => !closed.some(c => c[0] === i && c[1] === j)).forEach(([i, j]) => (o += `<rect x="${5.8 + i * 15}" y="${3.8 + j * 15}" width="12.4" height="12.4" fill="${v('gold')}" fill-opacity=".35"/>`));
      const path = []; let c = Gl; while (c) { path.unshift([cx(c[0]), cy(c[1])]); c = par[key(...c)]; }
      o += draw(pd(path), 'purple', 3);
      o += dot(cx(S[0]), cy(S[1]), 5, 'green', 0) + dot(cx(Gl[0]), cy(Gl[1]), 5, 'rose', 0);
      return B('orange', o);
    },
    generative: () => {
      // noise particles flow to samples on the target (a ring)
      let o = '';
      for (let i = 0; i < 26; i++) o += `<circle cx="${f1(6 + 148 * R(i + 300))}" cy="${f1(4 + 88 * R(i + 400))}" r="1.6" fill="${v('slate')}" fill-opacity=".45"/>`;
      for (let i = 0; i < 40; i++) { const t = i / 40 * 2 * Math.PI, r = 1 + 0.06 * (R(i) - 0.5); o += dot(96 + 46 * r * Math.cos(t), 48 + 32 * r * Math.sin(t), 2.3, 'purple', i); }
      [[10, 22, 1], [24, 90, -1], [154, 8, 1]].forEach(([x0, y0, ang], n) => {
        const a = Math.atan2((y0 - 48) / 32, (x0 - 96) / 46) + ang * 0.15, x1 = 96 + 46 * Math.cos(a), y1 = 48 + 32 * Math.sin(a), p = [];
        for (let k = 0; k <= 10; k++) { const u = k / 10, jit = (1 - u) * 7; p.push([x0 + (x1 - x0) * u + jit * (R(n * 20 + k) - 0.5), y0 + (y1 - y0) * u + jit * (R(n * 20 + k + 50) - 0.5)]); }
        o += draw(pd(p), 'orange', 1.6) + dot(x0, y0, 3, 'slate', 0) + dot(x1, y1, 3.2, 'orange', 0);
      });
      o += tx(6, 10, 'noise → data', 6.8, v('orange'), 'font-weight="700"');
      return B('rose', o);
    },
    cnn: () => {
      // a real convolution: a vertical-edge kernel slides over a digit 7; the highlighted output cell is the sum in the box
      const img = ['0111110', '0000010', '0000100', '0001000', '0001000', '0010000', '0010000'].map(r => [...r].map(Number));
      const K = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]];
      const out = Array.from({ length: 5 }, (_, r) => Array.from({ length: 5 }, (_, c) => K.reduce((s0, kr, a) => s0 + kr.reduce((s1, kv, b) => s1 + kv * img[r + a][c + b], 0), 0)));
      let o = '';
      img.forEach((row, r) => row.forEach((p, c) => (o += `<rect x="${6 + c * 10}" y="${13 + r * 10}" width="9.4" height="9.4" fill="${v('slate')}" fill-opacity="${p ? 0.85 : 0.12}"/>`)));
      K.forEach((row, r) => row.forEach((kv, c) => (o += `<rect x="${84 + c * 9}" y="${34 + r * 9}" width="8.4" height="8.4" fill="${kv > 0 ? v('teal') : kv < 0 ? v('rose') : 'var(--surface)'}" fill-opacity="${kv ? 0.8 : 1}"/>` + tx(88.2 + c * 9, 40.4 + r * 9, kv > 0 ? '1' : kv < 0 ? '−1' : '0', 4.6, 'var(--ink)','text-anchor="middle" font-weight="700"'))));
      o += tx(97.5, 29, 'kernel', 6, 'var(--ink)', 'text-anchor="middle" font-weight="700"');
      let k = 0;
      out.forEach((row, r) => row.forEach((y, c) => (o += `<rect class="pop" style="--i:${k++}" x="${118 + c * 8}" y="${28 + r * 8}" width="7.4" height="7.4" fill="${v(y >= 0 ? 'teal' : 'rose')}" fill-opacity="${(0.12 + 0.88 * Math.min(1, Math.abs(y) / 3)).toFixed(2)}"/>`)));
      const R0 = 1, C0 = 2;   // output row 1, column 2
      o += `<rect x="${6 + C0 * 10 - 0.8}" y="${13 + R0 * 10 - 0.8}" width="31" height="31" fill="none" stroke="${v('orange')}" stroke-width="2"/>`;
      o += `<rect x="${118 + C0 * 8 - 0.6}" y="${28 + R0 * 8 - 0.6}" width="8.6" height="8.6" fill="none" stroke="${v('orange')}" stroke-width="1.6"/>`;
      o += draw(`M${6 + C0 * 10 + 30} ${13 + R0 * 10}L${118 + C0 * 8} ${28 + R0 * 8}`, 'orange', 1.2) + draw(`M${6 + C0 * 10 + 30} ${13 + R0 * 10 + 30}L${118 + C0 * 8} ${28 + R0 * 8 + 8}`, 'orange', 1.2);
      o += tx(138, 78, 'sum = ' + out[R0][C0], 6, v('orange'), 'text-anchor="middle" font-weight="700"');
      return B('blue', o);
    },
    language: () => {
      const P = [['on', 0.46], ['down', 0.22], ['there', 0.14], ['up', 0.1], ['still', 0.08]];
      let o = '';
      [['the', 'blue'], ['cat', 'teal'], ['sat', 'orange']].forEach(([t, c], i) => (o += `<rect class="pop" style="--i:${i}" x="${10 + i * 34}" y="8" width="30" height="16" rx="4" fill="${s(c)}" stroke="${v(c)}"/>` + tx(25 + i * 34, 19.2, t, 8.4, v(c),'text-anchor="middle" font-weight="700"')));
      o += `<rect x="112" y="8" width="38" height="16" rx="4" fill="none" stroke="${v('purple')}" stroke-width="1.6" stroke-dasharray="3 2"/>` + tx(131, 19.6, '?', 9, v('purple'), 'text-anchor="middle" font-weight="700"');
      P.forEach(([t, p], i) => { const y = 33 + i * 12; o += tx(36, y + 6.6, t, 7, 'var(--ink)', 'text-anchor="end"') + `<rect class="pop" style="--i:${i + 3}" x="40" y="${y}" width="${f1(p * 180)}" height="8" rx="1.5" fill="${v(i ? 'slate' : 'purple')}" fill-opacity="${i ? 0.5 : 1}"/>` + tx(44 + p * 180, y + 6.6, p.toFixed(2), 5.6, 'var(--ink)'); });
      o += `<path d="M134 31.5h4v35h-4" fill="none" stroke="${v('orange')}" stroke-width="1.4"/>` + tx(141, 47, 'top-p', 6, v('orange'), 'font-weight="700"') + tx(141, 55, '0.82', 6, v('orange'), 'font-weight="700"');
      return B('purple', o);
    },
    attention: () => {
      const Tk = ['the', 'cat', 'sat', 'on', 'a', 'mat'], x0 = 34, y0 = 22, d = 11;
      let o = '';
      Tk.forEach((t, i) => { o += tx(x0 - 3, y0 + i * d + 7.6, t, 6.5, 'var(--ink)', 'text-anchor="end"'); o += tx(x0 + i * d + 5.5, y0 - 3, t, 5.6, 'var(--ink)', 'text-anchor="middle"'); });
      const Wt = [];
      for (let i = 0; i < 6; i++) { const r = []; let sum = 0; for (let j = 0; j <= i; j++) { const w = j === i - 1 ? 3 : j === i ? 1.2 : 0.3 + R(i * 7 + j); r.push(w); sum += w; } Wt.push(r.map(w => w / sum)); }
      for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++)
        o += j > i ? `<rect x="${x0 + j * d}" y="${y0 + i * d}" width="${d - 1}" height="${d - 1}" fill="${v('slate')}" fill-opacity=".1"/>`
          : `<rect class="pop" style="--i:${i * 6 + j}" x="${x0 + j * d}" y="${y0 + i * d}" width="${d - 1}" height="${d - 1}" fill="${v('teal')}" fill-opacity="${(0.12 + 0.88 * Math.min(1, Wt[i][j] * 1.6)).toFixed(2)}"/>`;
      o += `<rect x="${x0 - 1}" y="${y0 + 2 * d - 1}" width="${3 * d + 1}" height="${d + 1}" fill="none" stroke="${v('orange')}" stroke-width="1.8"/>`;
      const bx = 112;
      o += `<line x1="${bx - 4}" y1="84" x2="154" y2="84" stroke="${v('slate')}"/>`;
      Wt[2].forEach((w, j) => (o += `<rect class="pop" style="--i:${36 + j}" x="${bx + j * 14}" y="${f1(84 - w * 70)}" width="10" height="${f1(w * 70)}" fill="${v(j === 1 ? 'orange' : 'teal')}" fill-opacity="1"/>` + tx(bx + j * 14 + 5, 91.5, Tk[j], 5.4, 'var(--ink)', 'text-anchor="middle"')));
      o += draw(`M${x0 + 3 * d + 2} ${y0 + 2.5 * d}C96 ${y0 + 2.5 * d} 100 40 ${bx + 4} 40`, 'orange', 1.4);
      o += tx(bx + 20, 14, 'softmax', 6.5, v('orange'), 'text-anchor="middle" font-weight="700"');
      return B('teal', o);
    },
    gpt: () => {
      // the picture of the lab, small: a row per token from the text to the next token, attention, the MLP, the list of chances
      const Tk = ['The', 'sky', 'is', 'so'], Y = i => 29 + i * 16, d = 11, gx = 50;
      const At = [[1], [0.35, 0.65], [0.15, 0.6, 0.25], [0.08, 0.57, 0.15, 0.2]];
      let o = `<rect x="43" y="7" width="79" height="83" rx="4" fill="none" stroke="${v('slate')}" stroke-width="1.1" stroke-dasharray="3 2.4"/>`;
      Tk.forEach((t, i) => {
        const on = i === 3;
        o += on ? draw(`M31 ${Y(i)}H128`, 'blue', 2.2) : `<path d="M31 ${Y(i)}H128" stroke="${v('slate')}" stroke-opacity=".45" stroke-width="1"/>`;
        o += `<rect class="pop" style="--i:${i}" x="4" y="${Y(i) - 5.5}" width="27" height="11" rx="3" fill="${on ? s('blue') : 'var(--surface)'}" stroke="${v(on ? 'blue' : 'slate')}"/>` + tx(17.5, Y(i) + 2.4, t, 6.6, on ? v('blue') : 'var(--ink)', 'text-anchor="middle" font-weight="700"');
        for (let j = 0; j < 4; j++) o += j > i ? `<rect x="${gx + j * d}" y="${Y(i) - 5}" width="10" height="10" rx="1.5" fill="var(--sunk)"/>`
          : `<rect x="${gx + j * d}" y="${Y(i) - 5}" width="10" height="10" rx="1.5" fill="var(--surface)"/><rect class="pop" style="--i:${4 + i * 3 + j}" x="${gx + j * d}" y="${Y(i) - 5}" width="10" height="10" rx="1.5" fill="${v('purple')}" fill-opacity="${(0.1 + 0.9 * At[i][j]).toFixed(2)}"/>`;
        o += `<rect class="pop" style="--i:${16 + i}" x="101" y="${Y(i) - 4.5}" width="15" height="9" rx="2" fill="${s('teal')}" stroke="${v('teal')}"/>`;
      });
      o += tx(gx + 2 * d, 17, 'attention', 6.2, v('purple'), 'text-anchor="middle" font-weight="700"') + tx(108.5, 17, 'MLP', 6.2, v('teal'), 'text-anchor="middle" font-weight="700"');
      [['blue', 0.58], ['clear', 0.2], ['dark', 0.12], ['big', 0.05]].forEach(([t, p], i) => { o += tx(131, Y(i) - 1.6, t, 6, 'var(--ink)', i ? '' : 'font-weight="700"') + `<rect class="pop" style="--i:${20 + i}" x="131" y="${Y(i) + 0.8}" width="${f1(p * 42)}" height="4.6" rx="1" fill="${v('orange')}"/>`; });
      return B('blue', o);
    },
    regression: () => {
      // a real least-squares fit and a Huber fit (iteratively reweighted) on ten points with one outlier
      const P = []; for (let i = 0; i < 10; i++) { const x = 16 + i * 14; P.push([x, 76 - 0.42 * (x - 16) + (R(i + 70) - 0.5) * 8]); }
      P.push([128, 88]);
      const fit = w => { let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0; P.forEach(([x, y], i) => { sw += w[i]; sx += w[i] * x; sy += w[i] * y; sxx += w[i] * x * x; sxy += w[i] * x * y; }); const b = (sw * sxy - sx * sy) / (sw * sxx - sx * sx); return [(sy - b * sx) / sw, b]; };
      const ls = fit(P.map(() => 1)); let hb = ls;
      for (let it = 0; it < 30; it++) hb = fit(P.map(([x, y]) => { const r = Math.abs(y - hb[0] - hb[1] * x); return r <= 4 ? 1 : 4 / r; }));
      const at = (m, x) => m[0] + m[1] * x;
      let o = '';
      P.forEach(([x, y]) => (o += `<line x1="${x}" y1="${f1(y)}" x2="${x}" y2="${f1(at(hb, x))}" stroke="${v('slate')}" stroke-opacity=".6"/>`));
      o += `<path d="M8 ${f1(at(ls, 8))}L152 ${f1(at(ls, 152))}" stroke="${v('rose')}" stroke-width="2" stroke-dasharray="5 3"/>`;
      o += draw(`M8 ${f1(at(hb, 8))}L152 ${f1(at(hb, 152))}`, 'green', 2.4);
      P.forEach(([x, y], i) => (o += dot(x, y, i === 10 ? 4.4 : 3.4, i === 10 ? 'rose' : 'blue', i)));
      o += tx(8, 12, 'least squares', 6.6, v('rose'), 'font-weight="700"') + tx(8, 21, 'Huber', 6.6, v('green'), 'font-weight="700"');
      return B('gold', o);
    },
    bayes: () => {
      const base = 82, prior = gauss(70, 34, 28, base), lik = gauss(104, 20, 40, base), post = gauss(94, 14, 62, base);
      let o = `<rect x="67" y="10" width="54" height="${base - 10}" fill="${v('purple')}" fill-opacity=".07"/>`;
      o += `<path d="M6 ${base}${pd(post).replace('M', 'L')}L154 ${base}Z" fill="${v('purple')}" fill-opacity=".22"/>`;
      o += `<path d="${pd(prior)}" fill="none" stroke="${v('slate')}" stroke-width="1.8" stroke-dasharray="4 3"/>`;
      o += draw(pd(lik), 'gold', 1.8) + draw(pd(post), 'purple', 2.6);
      o += `<line x1="6" y1="${base}" x2="154" y2="${base}" stroke="${v('slate')}"/>`;
      [86, 96, 104, 110, 100].forEach((x, i) => (o += `<circle class="pop" style="--i:${i}" cx="${x}" cy="${base + 6}" r="1.9" fill="${v('gold')}"/>`));
      [['prior', 'slate', 10], ['likelihood', 'gold', 20], ['posterior', 'purple', 30]].forEach(([t, c, y]) => (o += tx(10, y, t, 6.8, v(c), 'font-weight="700"')));
      return B('blue', o);
    },
    pinn: () => {
      // the damped spring of section 9.4, u = e^(−1.5t)(cos ωt + (1.5/ω) sin ωt), ω = √(225 − 2.25): measured up to
      // t = 0.36 (gold dots); the physics-informed curve (blue) follows the motion, the data-only one (orange) wanders off.
      // DATA_ONLY: the lab's network A after its 30,000 steps (λ = 0, 10 measurements), sampled at t = 0, 1/24, …, 1
      const DATA_ONLY = [1, 0.818, 0.367, -0.158, -0.574, -0.731, -0.604, -0.287, 0.09, 0.427, 0.675, 0.826, 0.896, 0.908, 0.887, 0.851, 0.809, 0.768, 0.731, 0.697, 0.668, 0.641, 0.618, 0.597, 0.579];
      const om = Math.sqrt(225 - 2.25), U = t => Math.exp(-1.5 * t) * (Math.cos(om * t) + (1.5 / om) * Math.sin(om * t));
      const X = t => 8 + 144 * t, Y = u => 50 - 30 * u, REACH = 0.36, N = 120;
      const pts = f => { const p = []; for (let i = 0; i <= N; i++) { const t = i / N; p.push([X(t), Y(f(t))]); } return p; };
      let o = `<rect x="${X(0)}" y="8" width="${f1(X(REACH) - X(0))}" height="80" fill="${v('gold')}" fill-opacity=".16"/>`;
      o += `<line x1="6" y1="50" x2="154" y2="50" stroke="${v('slate')}" stroke-opacity=".45"/>`;
      o += draw(pd(DATA_ONLY.map((u, i) => [X(i / 24), Y(u)])), 'orange', 2);
      o += draw(pd(pts(U)), 'blue', 2.4);
      for (let i = 0; i < 10; i++) { const t = REACH * i / 9; o += dot(X(t), Y(U(t)), 2.8, 'slate', i); }
      for (let i = 0; i < 12; i++) { const x = X(i / 11); o += `<path class="pop" style="--i:${10 + i}" d="M${f1(x)} 85.6l-2 3.9h4z" fill="${v('blue')}" fill-opacity="1"/>`; }
      o += tx(152, 14, 'u″ + c u′ + k u = 0', 7.4, v('blue'), 'text-anchor="end" font-weight="700"');
      o += tx(X(REACH) + 3, 22, 'measured', 6, 'var(--ink)', 'font-weight="600"');
      return B('teal', o);
    },
    explain: () => {
      // left: an exact Shapley waterfall of section 4.15's model f = 50 + 6T + 4P + 3TS at T = 1.5, P = −0.5, S = 1 over its
      // four background days (computed here over all coalitions); right: ICE curves of y = 3x₁ + 2x₁x₂ along x₂ and their
      // nearly flat average, the partial dependence
      const BG = [[-1, -1, -1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]], x = [1.5, -0.5, 1], f = z => 50 + 6 * z[0] + 4 * z[1] + 3 * z[0] * z[2];
      const val = m => BG.reduce((t, b) => t + f(b.map((u, j) => ((m >> j) & 1 ? x[j] : u))), 0) / BG.length, fa = n => (n < 2 ? 1 : n * fa(n - 1));
      const phi = [0, 1, 2].map(j => { let t = 0; for (let m = 0; m < 8; m++) if (!((m >> j) & 1)) { const k = [0, 1, 2].filter(i => (m >> i) & 1).length; t += fa(k) * fa(2 - k) / 6 * (val(m | (1 << j)) - val(m)); } return t; });
      const base = val(0), ord = [0, 2, 1], X = u => 22 + (u - 48) * 3.7;
      let o = '', cum = base;
      o += tx(6, 16, 'E f', 6.4, 'var(--ink)', 'font-weight="700"') + `<circle cx="${f1(X(base))}" cy="13.5" r="2.4" fill="var(--ink)"/>`;
      ord.forEach((j, k) => {
        const y = 22 + k * 15, a = X(Math.min(cum, cum + phi[j])), w = Math.abs(X(cum + phi[j]) - X(cum));
        o += `<line x1="${f1(X(cum))}" y1="${y - 6}" x2="${f1(X(cum))}" y2="${y}" stroke="${v('slate')}" stroke-dasharray="1.5 1.5"/>`;
        o += `<rect class="pop" style="--i:${k}" x="${f1(a)}" y="${y}" width="${f1(w)}" height="9" rx="1.5" fill="${v('blue')}" fill-opacity="${phi[j] >= 0 ? 0.85 : 0.15}" stroke="${v('blue')}"${phi[j] < 0 ? ' stroke-dasharray="2.5 1.5"' : ''}/>`;
        o += tx(6, y + 7, ['T', 'P', 'S'][j], 6.4, 'var(--ink)', 'font-weight="700"') + tx(f1(Math.max(a + w, X(cum)) + 2.5), y + 7, (phi[j] >= 0 ? '+' : '−') + Math.abs(phi[j]).toFixed(2).replace(/\.?0+$/, ''), 5.6, v('blue'), 'font-weight="700"');
        cum += phi[j];
      });
      o += tx(6, 76, 'f(x)', 6.4, 'var(--ink)', 'font-weight="700"') + `<circle class="pop" style="--i:3" cx="${f1(X(cum))}" cy="73.5" r="2.8" fill="var(--ink)"/>` + tx(f1(X(cum)) - 3, 86, cum.toFixed(1), 6, 'var(--ink)', 'text-anchor="end" font-weight="700"');
      const xs = [-1.2, -0.7, -0.3, 0.2, 0.6, 1.1], Z = z => 110 + (z + 1.5) * 14.7, Yv = u => 50 - u * 5.2;
      o += `<line x1="108" y1="50" x2="156" y2="50" stroke="${v('slate')}" stroke-opacity=".45"/>`;
      xs.forEach(x1 => (o += `<path d="M${f1(Z(-1.5))} ${f1(Yv(3 * x1 + 2 * x1 * -1.5))}L${f1(Z(1.5))} ${f1(Yv(3 * x1 + 2 * x1 * 1.5))}" stroke="${v('slate')}" stroke-opacity=".6" stroke-width="1"/>`));
      const mx = xs.reduce((s, t) => s + t, 0) / xs.length;
      o += draw(`M${f1(Z(-1.5))} ${f1(Yv(3 * mx - 3 * mx))}L${f1(Z(1.5))} ${f1(Yv(3 * mx + 3 * mx))}`, 'orange', 2.6);
      o += tx(133, 12, 'ICE and PD of x₂', 6, v('orange'), 'text-anchor="middle" font-weight="700"');
      return B('blue', o);
    },
    calibrate: () => {
      // left: a reliability diagram of 600 examples of an overconfident classifier (true chance σ(s/2.2)): rose bars are
      // what happened in each raw-probability bin; blue dots are the same examples after temperature scaling, T fitted
      // here by Newton's method on 1/T. Right: a split conformal band (section 8.3's process) whose width grows with x.
      const sg = z => 1 / (1 + Math.exp(-z)), S = [], Y = [];
      for (let i = 0; i < 600; i++) { const s = 0.3 + 2.6 * Math.sqrt(-2 * Math.log(Math.max(1e-9, R(i + 300)))) * Math.cos(2 * Math.PI * R(i + 1300)); S.push(s); Y.push(R(i + 2300) < sg(s / 2.2) ? 1 : 0); }
      let be = 1;
      for (let it = 0; it < 25; it++) { let g = 0, h = 0; S.forEach((s, i) => { const q = sg(be * s); g += (q - Y[i]) * s; h += q * (1 - q) * s * s; }); be -= g / h; }
      const bins = (f, M) => { const B0 = Array.from({ length: M }, () => [0, 0, 0]); S.forEach((s, i) => { const p = f(s), k = Math.min(M - 1, Math.floor(p * M)); B0[k][0]++; B0[k][1] += p; B0[k][2] += Y[i]; }); return B0.filter(b => b[0] >= 8).map(b => [b[1] / b[0], b[2] / b[0]]); };
      const X = p => 10 + 84 * p, Yp = f => 88 - 76 * f;
      let o = `<path d="M${X(0)} ${Yp(0)}L${X(1)} ${Yp(1)}" stroke="var(--ink)" stroke-opacity=".5" stroke-dasharray="3 2.5"/>`;
      bins(sg, 8).forEach(([c, fr], k) => { const x0 = X(Math.floor(c * 8) / 8) + 1; o += `<rect class="pop" style="--i:${k}" x="${f1(x0)}" y="${f1(Yp(fr))}" width="8.5" height="${f1(88 - Yp(fr))}" fill="${v('rose')}" fill-opacity=".55" stroke="${v('rose')}"/>`; });
      const cal = bins(s => sg(be * s), 8);
      o += draw(pd(cal.map(([c, fr]) => [X(c), Yp(fr)])), 'blue', 2);
      cal.forEach(([c, fr], k) => (o += dot(X(c), Yp(fr), 2.8, 'blue', k + 8)));
      o += tx(12, 12, 'T = ' + (1 / be).toFixed(1), 7, v('blue'), 'font-weight="700"');
      const fx = x => 3 + 2 * Math.sin(0.6 * x) + 0.3 * x, sd = x => 0.15 + 0.12 * x, U = x => 108 + 4.6 * x, V = y => 92 - 9 * y;
      const xs = Array.from({ length: 21 }, (_, i) => i / 2), q = 1.64;
      o += `<path d="${pd(xs.map(x => [U(x), V(fx(x) + q * sd(x))]))}L${pd(xs.slice().reverse().map(x => [U(x), V(fx(x) - q * sd(x))])).slice(1)}Z" fill="${v('purple')}" fill-opacity=".2" stroke="${v('purple')}" stroke-width=".8"/>`;
      o += draw(pd(xs.map(x => [U(x), V(fx(x))])), 'purple', 1.6);
      for (let i = 0; i < 14; i++) { const x = 10 * R(i + 900), z = 1.9 * (R(i + 950) - 0.5) * 2, y = fx(x) + z * sd(x); o += (Math.abs(z) <= q ? dot : box)(U(x), V(y), 1.8, Math.abs(z) <= q ? 'teal' : 'rose', 16 + i); }
      o += tx(131, 12, 'ŷ ± q̂ σ̂(x)', 6.4, v('purple'), 'text-anchor="middle" font-weight="700"');
      return B('purple', o);
    },
    evaluate: () => {
      // left: score histograms of two normal classes (means −0.8 and 0.8, SD 1) cut by a threshold; solid bars are right
      // decisions, pale ones are misses (orange) and false alarms (teal). Right: the ROC curve of the same two classes,
      // computed here from the normal tail, with the operating point of that threshold
      const Q = z => { const u = 1 / (1 + 0.2316419 * Math.abs(z)), p = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI) * u * (0.31938153 + u * (-0.356563782 + u * (1.781477937 + u * (-1.821255978 + u * 1.330274429)))); return z >= 0 ? p : 1 - p; };
      const M = 0.8, T = 0.25, X = z => 8 + (z + 3.25) * 14, bar = (z, m) => (Q(z - m) - Q(z + 0.5 - m)) * 300;
      let o = '';
      for (let i = 0; i < 13; i++) {
        const z = -3.25 + i / 2, right = z >= T;
        [[-M, 'teal', !right], [M, 'orange', right]].forEach(([m, c, ok]) => { const h = bar(z, m); if (h > 0.6) o += `<rect class="pop" style="--i:${i}" x="${f1(X(z) + 0.4)}" y="${f1(84 - h)}" width="6.2" height="${f1(h)}" fill="${v(c)}" fill-opacity="${ok ? 0.75 : 0.22}" stroke="${v(c)}" stroke-width=".9"${ok ? '' : ' stroke-dasharray="2 1.2"'}/>`; });
      }
      o += `<path d="M8 84H99" stroke="var(--ink)" stroke-opacity=".5"/>` + draw(`M${f1(X(T))} 14V88`, 'slate', 2);
      o += tx(X(T) - 4, 12, 'pass', 6, 'var(--ink)', 'text-anchor="end" font-weight="700"') + tx(X(T) + 4, 12, 'alarm', 6, 'var(--ink)', 'font-weight="700"');
      const U = f => 108 + 46 * f, V = r => 76 - 46 * r, tpr = Q(T - M), fpr = Q(T + M);
      o += `<rect x="108" y="30" width="46" height="46" fill="var(--surface)" fill-opacity=".7" stroke="${v('slate')}" stroke-opacity=".5"/><path d="M108 76L154 30" stroke="${v('slate')}" stroke-opacity=".6" stroke-dasharray="2.5 2"/>`;
      o += draw(pd(Array.from({ length: 41 }, (_, i) => { const t = 4 - i / 5; return [U(Q(t + M)), V(Q(t - M))]; })), 'blue', 2.4);
      o += dot(U(fpr), V(tpr), 3.6, 'purple', 14);
      o += tx(131, 24, 'ROC', 7, v('blue'), 'text-anchor="middle" font-weight="700"') + tx(131, 87, `recall ${Math.round(100 * tpr)}%`, 6.2, v('purple'), 'text-anchor="middle" font-weight="700"');
      return B('blue', o);
    },
    fairness: () => {
      // left: scores of two groups (section 1.4's loan case), people who repay (orange) and who do not (teal), and one
      // threshold for both; the pale parts are the mistakes. Right: the rates that this one threshold gives each group,
      // computed here from the normal tail; the bars never line up
      const Q = z => { const u = 1 / (1 + 0.2316419 * Math.abs(z)), p = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI) * u * (0.31938153 + u * (-0.356563782 + u * (1.781477937 + u * (-1.821255978 + u * 1.330274429)))); return z >= 0 ? p : 1 - p; };
      const G = [{ m0: 0.35, m1: 0.65, sd: 0.12, p: 0.5, c: 'blue', y: 45 }, { m0: 0.40, m1: 0.58, sd: 0.14, p: 0.3, c: 'purple', y: 86 }], T = 0.5, X = s => 6 + 90 * s;
      const pdf = (x, m, sd) => Math.exp(-((x - m) ** 2) / (2 * sd * sd)) / sd, xs = (a, b) => Array.from({ length: 37 }, (_, i) => a + (b - a) * i / 36);
      let o = '';
      G.forEach((g, k) => {
        const Y = (x, m, w) => g.y - 6.2 * w * pdf(x, m, g.sd);
        [['teal', g.m0, 1 - g.p, false], ['orange', g.m1, g.p, true]].forEach(([c, m, w, right]) => {
          [[0, T, !right], [T, 1, right]].forEach(([a, b, ok]) => { o += `<path d="${pd([[X(a), g.y]].concat(xs(a, b).map(x => [X(x), Y(x, m, w)]), [[X(b), g.y]]))}Z" fill="${v(c)}" fill-opacity="${ok ? 0.6 : 0.2}"/>`; });
          o += draw(pd(xs(0, 1).map(x => [X(x), Y(x, m, w)])), c, 1.5);
        });
        o += `<path d="M6 ${g.y}H96" stroke="var(--ink)" stroke-opacity=".5"/>` + (k ? box : dot)(11, g.y - 25, 4, g.c, k) + tx(17.5, g.y - 22.8, 'AB'[k], 7, v(g.c), 'font-weight="700"');
      });
      o += draw(`M${f1(X(T))} 11V90`, 'slate', 2.2) + tx(X(T) + 4, 11, 'approve', 6, 'var(--ink)', 'font-weight="700"') + tx(X(T) - 4, 11, 'deny', 6, 'var(--ink)', 'text-anchor="end" font-weight="700"');
      const rate = G.map(g => { const t = Q((T - g.m1) / g.sd), f = Q((T - g.m0) / g.sd), q = g.p * t + (1 - g.p) * f; return [q, t, f, g.p * t / q]; });
      ['selected', 'TPR', 'FPR', 'precision'].forEach((name, i) => {
        const y = 6 + 22 * i;
        o += tx(104, y + 5, name, 6, 'var(--ink)', 'font-weight="700"') + tx(156, y + 5, Math.round(100 * rate[0][i]) + ' | ' + Math.round(100 * rate[1][i]), 6, 'var(--ink)', 'text-anchor="end"');
        G.forEach((g, k) => { const yy = y + 7.5 + 5.6 * k; o += `<rect x="104" y="${f1(yy)}" width="52" height="4.6" rx="1" fill="${v('slate')}" fill-opacity=".14"/><rect class="pop" style="--i:${2 * i + k + 4}" x="104" y="${f1(yy)}" width="${f1(52 * rate[k][i])}" height="4.6" rx="1" fill="${v(g.c)}" fill-opacity="${k ? 0.6 : 0.85}" stroke="${v(g.c)}" stroke-width=".6"/>`; });
      });
      return B('rose', o);
    },
    privacy: () => {
      // a count released with Laplace noise at ε = 1: densities for the table with one person (true count 6, solid teal,
      // bars) and without (true count 5, dashed orange). Below, the log of their ratio: it never leaves the band ±ε.
      const X = x => 12 + (x + 0.5) * 11.4, pdf = (x, c) => 0.5 * Math.exp(-Math.abs(x - c)), Y = p => 62 - 92 * p, L = x => 80 - 7 * (Math.abs(x - 5) - Math.abs(x - 6));
      const xs = Array.from({ length: 97 }, (_, i) => -0.5 + i * 0.125), curve = c => pd(xs.map(x => [X(x), Y(pdf(x, c))]));
      let o = '';
      for (let i = 0; i < 12; i++) o += `<rect x="${f1(X(i - 0.5) + 0.7)}" y="${f1(Y(pdf(i, 6)))}" width="10" height="${f1(62 - Y(pdf(i, 6)))}" fill="${v('teal')}" fill-opacity=".3"/>`;
      o += `<path d="${curve(5)}" fill="none" stroke="${v('orange')}" stroke-width="2" stroke-dasharray="4 2.4"/>` + draw(curve(6), 'teal', 2.2);
      o += `<path d="M10 62H151" stroke="var(--ink)" stroke-opacity=".5"/><rect x="12" y="73" width="137" height="14" fill="${v('purple')}" fill-opacity=".14"/>`;
      o += draw(pd(xs.map(x => [X(x), L(x)])), 'purple', 2.2);
      return B('slate', o + tx(97, 24, 'with', 8, 'var(--ink)') + tx(34, 24, 'without', 8, 'var(--ink)') + tx(16, 80, 'ratio ≤ e^ε', 7.5, 'var(--ink)'));
    },
    federated: () => {
      // one round of federated averaging in the plane of a line's two weights (Part B of the lab as it opens: 20 local steps):
      // from the shared point each client walks to its own best line; the average of the four ends (purple) is not the best
      // shared line (gold). The rings are lines of equal pooled loss. All numbers come from federated-algo.js, makeB(1).
      const X = x => 12 + (x + 1.6) * 47, Y = y => 89 - (y + 1.35) * 34, at = p => [X(p[0]), Y(p[1])], best = [0.502, -0.173], avg = [0.236, -0.01];
      const W = [['orange', [[-1.5, -1], [-1.145, -1.206], [-0.949, -1.254], [-0.823, -1.235], [-0.65, -1.129], [-0.444, -0.941], [-0.203, -0.704], [0.209, -0.298]]], ['teal', [[-1.5, -1], [-0.54, 0.03], [-0.115, 0.491], [0.071, 0.7], [0.184, 0.841], [0.196, 0.885], [0.179, 0.906], [0.144, 0.94]]],
        ['rose', [[-1.5, -1], [-0.796, -0.864], [-0.278, -0.791], [0.105, -0.754], [0.596, -0.739], [0.951, -0.763], [1.125, -0.793], [1.196, -0.815]]], ['green', [[-1.5, -1], [-0.605, -0.272], [-0.373, -0.085], [-0.313, -0.038], [-0.292, -0.024], [-0.287, -0.026], [-0.284, -0.031], [-0.277, -0.039]]]];
      const H = [1.065, 0.242, 1], ring = lv => pd(Array.from({ length: 49 }, (_, i) => { const t = i * Math.PI / 24, c = Math.cos(t), z = Math.sin(t), r = Math.sqrt(2 * lv / (H[0] * c * c + 2 * H[1] * c * z + H[2] * z * z)); return at([best[0] + r * c, best[1] + r * z]); }));
      let o = '';
      [0.05, 0.25, 0.65, 1.3].forEach(lv => (o += `<path d="${ring(lv)}" fill="none" stroke="${v('slate')}" stroke-opacity=".45"/>`));
      W.forEach(([c, p]) => { o += draw(pd(p.map(at)), c, 2.4); });
      W.forEach(([c, p]) => { const e = at(p[p.length - 1]); o += dot(e[0], e[1], 4.6, c, 0); });
      const s0 = at([-1.5, -1]), a = at(avg), b = at(best);
      o += box(s0[0], s0[1], 4.5, 'slate', 0) + dot(a[0], a[1], 5.2, 'purple', 0);
      o += `<path d="M${f1(b[0])} ${f1(b[1] - 5)}l4.4 5l-4.4 5l-4.4 -5z" fill="${v('gold')}" stroke="var(--ink)" stroke-width=".9"/>`;
      return B('teal', o + tx(118, 88, 'best', 8, 'var(--ink)') + tx(6, 14, 'average', 8, v('purple'), 'font-weight="700"') + dot(44, 11.2, 3.4, 'purple', 0) + `<path d="M112 82l3 3.2l-3 3.2l-3 -3.2z" fill="${v('gold')}"/>`);
    },
    graph: () => {
      // one message-passing step of a graph convolutional network at the target node (gold ring): the four neighbors and the
      // node itself send weight × value, weight = 1/√(d̃ᵢ d̃ⱼ), computed here from the edges; the bars add the messages up
      const P = [[18, 18], [20, 62], [61, 40], [104, 16], [106, 60], [140, 38]], x = [2, -1, 1, 3, 0.5, -2], E = [[0, 2], [1, 2], [2, 3], [2, 4], [3, 4], [3, 5], [4, 5]], t = 2;
      const d = x.map((_, i) => 1 + E.filter(e => e.includes(i)).length), w = j => 1 / Math.sqrt(d[t] * d[j]), T = 'text-anchor="middle" font-weight="700"';
      let o = '';
      E.filter(e => !e.includes(t)).forEach(([a, b]) => (o += `<path d="${pd([P[a], P[b]])}" stroke="${v('slate')}" stroke-opacity=".6" stroke-width="1.3"/>`));
      const from = [t, 0, 1, 3, 4];
      from.slice(1).forEach(j => (o += draw(pd([P[j], P[t]]), 'teal', 7 * w(j) + 0.8)));
      P.forEach(([px, py], i) => {
        if (i === t) o += `<circle cx="${px}" cy="${py}" r="12.6" fill="none" stroke="${v('gold')}" stroke-width="2.6"/>`;
        o += `<circle class="pop" style="--i:${i}" cx="${px}" cy="${py}" r="9.4" fill="${s(x[i] < 0 ? 'blue' : 'orange')}" stroke="${v(x[i] < 0 ? 'blue' : 'orange')}" stroke-width="1.6"/>` + tx(px, py + 2.6, String(x[i]).replace('-', '−'), 7.4, 'var(--ink)', T);
      });
      from.slice(1).forEach(j => { const a = P[j][0] + 0.52 * (P[t][0] - P[j][0]), b = P[j][1] + 0.52 * (P[t][1] - P[j][1]); o += `<rect x="${f1(a - 7)}" y="${f1(b - 4.4)}" width="14" height="8.8" rx="1.5" fill="var(--surface)" stroke="${v('teal')}" stroke-width=".8"/>` + tx(a, b + 2.2, w(j).toFixed(2).slice(1), 6, 'var(--ink)', T); });
      let sum = 0; const X = q => 16 + 78 * q;
      from.forEach((j, k) => { const p = w(j) * x[j], a = X(Math.min(sum, sum + p)), y = 79 + 3.1 * k; o += `<rect class="pop" style="--i:${k + 6}" x="${f1(a)}" y="${f1(y)}" width="${f1(78 * Math.abs(p))}" height="2.8" fill="${v(p < 0 ? 'rose' : 'teal')}" fill-opacity=".85"/>`; sum += p; });
      o += `<path d="M${f1(X(sum))} 78.5V95"stroke="${v('purple')}" stroke-width="1.8"/>` + tx(X(sum) + 4, 90.6, 'Σ = ' + sum.toFixed(2), 8, v('purple'), 'font-weight="700"');
      return B('green', o);
    },
    sequence: () => {
      // two cells unrolled over 9 steps. A tanh unit, h = tanh(0.9 h + x) with small random inputs, multiplies the effect of
      // the first input by 0.9 (1 − h²) at every step; a forget gate of 0.97 keeps 97% per step. The fill of each cell and
      // the two curves show that effect
      const n = 9, X = t => 38 + 13.6 * t, a = [1], b = [1];
      let h = Math.tanh(1), o = '';
      for (let t = 1; t < n; t++) { h = Math.tanh(0.9 * h + 1.2 * (R(t + 40) - 0.5)); a.push(a[t - 1] * 0.9 * (1 - h * h)); b.push(b[t - 1] * 0.97); }
      [['RNN', a, 'blue', 17], ['LSTM', b, 'purple', 39]].forEach(([name, e, c, y], k) => {
        o += tx(6, y + 2.6, name, 7.5, v(c), 'font-weight="700"') + draw(`M${X(0)} ${y}H${f1(X(n - 1))}`, c, 1.6);
        e.forEach((q, t) => { o += `<rect class="pop" style="--i:${t + 4 * k}" x="${f1(X(t) - 4.8)}" y="${y - 4.8}" width="9.6" height="9.6" rx="${k ? 1.5 : 4.8}" fill="var(--surface)" stroke="${v(c)}" stroke-width="1.2"/><rect class="pop" style="--i:${t + 4 * k}" x="${f1(X(t) - 4.8)}" y="${y - 4.8}" width="9.6" height="9.6" rx="${k ? 1.5 : 4.8}" fill="${v(c)}" fill-opacity="${q.toFixed(3)}"/>`; });
      });
      const Y = q => 87 - 30 * q;
      o += `<path d="M${X(0)} 54V87H${f1(X(n - 1) + 4)}" fill="none" stroke="var(--ink)" stroke-opacity=".5"/>`;
      o += draw(pd(b.map((q, t) => [X(t), Y(q)])), 'purple', 2.4) + draw(pd(a.map((q, t) => [X(t), Y(q)])), 'blue', 2.4);
      o += tx(6, 68, 'signal', 6.2, 'var(--ink)', 'font-weight="700"') + tx(6, 76, 'from x₁', 6.2, 'var(--ink)', 'font-weight="700"');
      o += tx(X(n - 1), 72.6, `${Math.round(100 * b[n - 1])}% left`, 6.4, v('purple'), 'text-anchor="end" font-weight="700"') + tx(X(n - 1), 81.4, `${(100 * a[n - 1]).toFixed(1)}% left`, 6.4, v('blue'), 'text-anchor="end" font-weight="700"');
      return B('purple', o);
    },
    rag: () => {
      // left: nine chunks as points in a 2-D space and a question (gold star), its three closest chunks by cosine joined to it;
      // right: the prompt, filled with these three in rank order until the token budget is full. The third does not fit:
      // it is found and still never read. Ranks, lengths and the cut are computed here
      const q = [0.62, 0.78], P = Array.from({ length: 9 }, (_, i) => { const a = 0.1 + 1.38 * (i + 0.7 * R(i + 41)) / 9, r = 0.3 + 0.75 * R(i + 96); return [r * Math.cos(a), r * Math.sin(a), 24 + Math.round(16 * R(i + 90))]; });
      const cos = p => (p[0] * q[0] + p[1] * q[1]) / Math.hypot(p[0], p[1]) / Math.hypot(q[0], q[1]), top = P.map((p, i) => i).sort((a, b) => cos(P[b]) - cos(P[a])).slice(0, 3);
      const X = p => 9 + 62 * p[0], Y = p => 88 - 74 * p[1], x0 = 92, w = 60, y0 = 18, u = 0.62, budget = 92;
      let o = `<path d="M9 12V88H78" fill="none" stroke="var(--ink)" stroke-opacity=".45"/>`, used = 12, y = y0;
      top.forEach(i => { o += draw(pd([[X(q), Y(q)], [X(P[i]), Y(P[i])]]), 'teal', 1.6); });
      P.forEach((p, i) => { const k = top.indexOf(i); o += k < 0 ? dot(X(p), Y(p), 2.6, 'slate', i) : dot(X(p), Y(p), 4, 'teal', i); });
      const star = Array.from({ length: 10 }, (_, k) => { const a = -Math.PI / 2 + k * Math.PI / 5, r = k % 2 ? 2.7 : 6; return [X(q) + r * Math.cos(a), Y(q) + r * Math.sin(a)]; });
      o += `<path class="pop" style="--i:9" d="${pd(star)}Z" fill="${v('gold')}" stroke="var(--ink)" stroke-width=".8"/>`;
      o += tx(x0, 12, 'prompt', 7, 'var(--ink)', 'font-weight="700"') + `<rect x="${x0}" y="${y0}" width="${w}" height="${f1(used * u)}" fill="${v('slate')}" fill-opacity=".45"/>`; y += used * u;
      top.forEach((i, k) => {
        const t = P[i][2], fits = used + t <= budget, h = t * u - 1.6, ty = y + 1.6 + (fits ? h / 2 + 2.4 : h - 3.2); used += t;
        o += `<rect class="pop" style="--i:${10 + k}" x="${x0}" y="${f1(y + 1.6)}" width="${w}" height="${f1(h)}" rx="1.5" fill="${v(fits ? 'teal' : 'rose')}" fill-opacity="${fits ? 0.55 : 0.12}" stroke="${v(fits ? 'teal' : 'rose')}" stroke-width="1.2"${fits ? '' : ' stroke-dasharray="3 2"'}/>` + tx(x0 + 4, ty, `[${k + 1}]`, 6.8, 'var(--ink)', 'font-weight="700"') + (fits ? '' : tx(x0 + 18, ty, 'no room', 6.8, v('rose'), 'font-weight="700"'));
        y += t * u;
      });
      const yb = y0 + budget * u; o += `<path d="M${x0 - 5} ${f1(yb)}H${x0 + w + 3}" stroke="var(--ink)" stroke-width="1.6"/>`;
      return B('teal', o);
    },
    agents: () => {
      const cx = 39, cy = 48, r = 25, st = [['plan', 'orange'], ['call', 'blue'], ['tool', 'teal'], ['see', 'gold']];
      const at = a => [cx + r * Math.sin(a), cy - r * Math.cos(a)], q = Math.PI / 2, gap = 0.42;
      let o = '';
      st.forEach(([, c], i) => {
        const P = []; for (let k = 0; k <= 12; k++) P.push(at(i * q + gap + (q - 2 * gap) * k / 12));
        o += draw(pd(P), c, 2.2);
        const [x, y] = P[12], d = (i + 1) * q - gap, ux = Math.cos(d), uy = Math.sin(d);   // the arrow head points along the circle
        o += `<path d="${pd([[x - 3.6 * ux + 2.6 * uy, y - 3.6 * uy - 2.6 * ux], [x + 1.6 * ux, y + 1.6 * uy], [x - 3.6 * ux - 2.6 * uy, y - 3.6 * uy + 2.6 * ux]])}" fill="none" stroke="${v(c)}" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/>`;
      });
      st.forEach(([t, c], i) => { const [x, y] = at(i * q); o += `<circle class="pop" style="--i:${i}" cx="${f1(x)}" cy="${f1(y)}" r="9" fill="var(--surface)" stroke="${v(c)}" stroke-width="1.8"/>` + tx(x, y + 2, t, 6, v(c), 'text-anchor="middle" font-weight="700"'); });
      const X = n => 86 + 64 * (n - 1) / 29, Y = p => 78 - 58 * p, p = 0.95, c1 = [], c2 = [];
      for (let n = 1; n <= 30; n++) { c1.push([X(n), Y(Math.pow(p, n))]); c2.push([X(n), Y(Math.pow(1 - (1 - p) * (1 - p), n))]); }
      o += `<path d="M86 17V78H152" fill="none" stroke="${v('slate')}" stroke-width="1.1"/>` + `<path d="M${f1(X(20))} 20V78" fill="none" stroke="${v('slate')}" stroke-width=".9" stroke-dasharray="2 2"/>`;
      o += draw(pd(c1), 'blue', 2.2) + `<path d="${pd(c2)}" fill="none" stroke="${v('purple')}" stroke-width="2.2" stroke-dasharray="5 3" stroke-linecap="round"/>`;
      o += dot(X(20), Y(Math.pow(p, 20)), 3.2, 'blue', 5) + box(X(20), Y(Math.pow(1 - (1 - p) * (1 - p), 20)), 2.8, 'purple', 6);
      o += tx(X(20) - 5, Y(Math.pow(p, 20)) + 8, Math.round(100 * Math.pow(p, 20)) + '%', 7, v('blue'), 'text-anchor="end" font-weight="700"') + tx(X(20) - 5, Y(Math.pow(1 - (1 - p) * (1 - p), 20)) + 10, Math.round(100 * Math.pow(1 - (1 - p) * (1 - p), 20)) + '%', 7, v('purple'), 'text-anchor="end" font-weight="700"');
      o += tx(X(20), 87, '20 calls', 6, v('slate'), 'text-anchor="middle"');
      return B('orange', o);
    },
    vaegan: () => {
    // left: code space, 13.5 units of the picture per 1 unit of z, centered at (40, 46)
    const U = 13.5, X = z => 40 + U * z, Y = z => 46 - U * z;
    const cloud = [[0.85, -0.45, 0.32, 0.29, 'gold', '8'], [-1.25, 0.95, 0.34, 0.3, 'blue', '7'], [-1.2, -1.0, 0.3, 0.34, 'teal', '4']];
    const kl = ([a, b, p, q]) => 0.5 * (a * a + p * p - 1 - 2 * Math.log(p) + b * b + q * q - 1 - 2 * Math.log(q));
    let o = `<circle cx="${X(0)}" cy="${Y(0)}" r="${2 * U}" fill="var(--surface)" fill-opacity=".45" stroke="${v('slate')}" stroke-width="1.1" stroke-dasharray="3 2.4"/>`;
    o += draw(pd([[X(-1.25), Y(0.95)], [X(-1.2), Y(-1.0)]]), 'slate', 1.6);
    cloud.forEach(([a, b, p, q, c, t], i) => {
      [2, 1].forEach(k => (o += `<ellipse class="pop" style="--i:${i * 2 + 2 - k}" cx="${f1(X(a))}" cy="${f1(Y(b))}" rx="${f1(k * p * U)}" ry="${f1(k * q * U)}" fill="${v(c)}" fill-opacity="${k === 2 ? 0.22 : 0.4}" stroke="${v(c)}" stroke-width="1.1"/>`));
      o += tx(X(a), Y(b) + 2.9, t, 8, 'var(--ink)', 'text-anchor="middle" font-weight="700"');
    });
    o += tx(40, 88, 'KL ' + kl(cloud[0]).toFixed(2) + ' nats', 7, 'var(--ink)', 'text-anchor="middle" font-weight="700"');
    // right: eight centers on a ring; the generator sends its samples to three of them
    const C = Array.from({ length: 8 }, (_, k) => [119 + 28 * Math.cos(k * Math.PI / 4), 42 - 28 * Math.sin(k * Math.PI / 4)]), rr = 6.4, goes = [4, 5, 6], S = [];
    for (let i = 0; i < 18; i++) { const c = C[goes[i % 3]], r = 5 * Math.sqrt(R(i + 3)), a = 6.283 * R(i + 40); S.push([c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)]); }
    const on = C.map(c => S.filter(q => Math.hypot(q[0] - c[0], q[1] - c[1]) <= rr).length >= 0.02 * S.length && S.some(q => Math.hypot(q[0] - c[0], q[1] - c[1]) <= rr));
    C.forEach((c, k) => {
      o += `<circle cx="${f1(c[0])}" cy="${f1(c[1])}" r="${rr}" fill="var(--surface)" fill-opacity=".6" stroke="${v(on[k] ? 'purple' : 'slate')}" stroke-width="${on[k] ? 1.8 : 1}"${on[k] ? '' : ' stroke-dasharray="2 1.8"'}/>`;
      for (let j = 0; j < 4; j++) o += `<circle cx="${f1(c[0] + 2.6 * Math.cos(j * 1.57 + k))}" cy="${f1(c[1] + 2.6 * Math.sin(j * 1.57 + k))}" r=".9" fill="${v('slate')}"/>`;
    });
    S.forEach((q, i) => (o += box(q[0], q[1], 1.5, 'purple', i + 6)));
    o += tx(119, 45, on.filter(Boolean).length + ' of 8', 8.5, 'var(--ink)', 'text-anchor="middle" font-weight="700"');
    o += tx(119, 88, 'clusters covered', 7, 'var(--ink)', 'text-anchor="middle" font-weight="700"');
    return B('gold', o);
    }
  };


  /* placeholder image for a lab that is not built yet (ready: false): a dashed frame in the lab's color */
  const SOON = (c, t) => B(c, `<rect x="22" y="18" width="116" height="60" rx="8" fill="var(--surface)" fill-opacity=".55" stroke="${v(c)}" stroke-width="1.4" stroke-dasharray="4 3"/>` + tx(80, 45, t, 9, v(c), 'text-anchor="middle" font-weight="700"') + tx(80, 60, 'coming soon', 7, v(c), 'text-anchor="middle"'));


  // the categories of the gallery and the order of the labs in them: [key, name, one line, slugs]. A new lab goes in exactly one.
  window.PG_TOPICS = [
    ['neural', 'Neural network basics', 'Design a network, choose its parts and train it.', ['neural', 'designer', 'activation', 'loss', 'optimize']],
    ['arch', 'Deep learning architectures', 'Networks built for images, sequences, graphs and physics.', ['cnn', 'sequence', 'graph', 'pinn']],
    ['ml', 'Machine learning', 'Fit curves, separate classes, find groups and reason with probability.', ['regression', 'classify', 'cluster', 'dimred', 'bayes']],
    ['language', 'Language models and agents', 'See a whole small GPT at work, then its parts: tokens and attention. Then give a system sources and tools.', ['gpt', 'language', 'attention', 'rag', 'agents']],
    ['generative', 'Generative models', 'Models that make new pictures and points.', ['vaegan', 'generative']],
    ['rl', 'Reinforcement learning and search', 'Learn or plan a way to a goal.', ['rl', 'search']],
    ['trust', 'Evaluation and trust', 'Is the model good, sure of itself, explainable, fair and private?', ['evaluate', 'calibrate', 'explain', 'fairness', 'privacy', 'federated']]
  ];

  window.PG_CATALOG = [
    { slug: 'neural', ready: true, title: 'Neural network lab', uses: ['data'],
      tagline: 'Build and train a network, and watch backpropagation step by step.',
      blurb: 'Build a network layer by layer and train it in your browser, on the given data or your own table. Click a neuron to see what it has learned, click a connection to see its weight and gradient, and watch backpropagation one step at a time. Thirteen ready-made scenarios show underfitting and overfitting, batch size, learning rate, vanishing and exploding gradients, optimizers and more, with versions to compare. Three modes add a block diagram of the forward pass, backpropagation replayed step by step, and a guessing game.',
      methods: ['multilayer perceptron', 'activations', 'initialization', 'layer normalization', 'backpropagation', 'L2 and dropout', 'SGD, momentum, RMSProp and Adam', 'learning-rate schedules', 'vanishing and exploding gradients', 'gradient clipping'],
      notes: ['6.2', '6.3', '7.1', '7.2', '7.3', '7.4', '7.5', '7.6', '7.7', '8.1'],
      next: [['designer', 'start from a problem and get a whole design, with reasons'], ['activation', 'change one part only: what it does to a neuron and to the gradient'], ['optimize', 'watch the optimizers alone, on surfaces you can see']],
      thumb: TH.neural() },
    // home: opens from the home page and is not in the gallery (instructor, Dec 31, 2026: it is 3D, the Playgrounds are 2D); the links from notes and labs stay
    { slug: 'world', ready: true, home: true, title: 'World of neurons', scripts: ['js/play/vaegan-digits.js', 'js/play/world-gl.js', 'js/play/world-scene.js'],
      tagline: 'Fly through a working artificial neural network in 3D and step inside its neurons.',
      blurb: 'A neural network as a world you can travel in. It reads handwritten digits, with 50 neurons and 2,080 connections, and you train it yourself. Fly between the layers, ride a signal through a connection and see the weight change it, step inside a neuron and watch it add up everything that arrives, then follow the answer out. A guided ride explains one signal from pixel to answer, a second one shows how the mistake travels back, and five missions let you hunt for neurons. Two more worlds stand beside it: a convolutional network, and a transformer to climb through stage by stage. Under More you can fool the network with a few pixels, slide through its training, put two networks side by side, and save your own tour for class.',
      methods: ['neuron', 'weights and bias', 'weighted sum', 'activation function', 'hidden layers', 'forward pass', 'softmax', 'backpropagation', 'handwritten digits', 'three-dimensional view', 'adversarial examples', 'convolution', 'attention', 'class tour'],
      notes: ['6.1', '6.2', '6.3', '6.4', '7.1', '9.1', '11.2', '11.3'],
      next: [['neural', 'build a network yourself, and read every weight and gradient'], ['cnn', 'see every product behind one pixel of a feature map'], ['gpt', 'the Transformer from this world as one flat picture, with its numbers']],
      thumb: TH.world() },
    { slug: 'designer', ready: true, title: 'Neural network designer', scripts: ['js/play/vaegan-digits.js'], algos: ['designernet'],
      tagline: 'Describe your problem and get a network, with a reason for every choice.',
      blurb: 'Answer a few questions about your data, your goal and your limits. The lab proposes a complete design: layers, activation, output, loss, optimizer, data split, metric and a simple model to beat, each with its reason. Change the design in a diagram that counts shapes, weights, memory and multiply-adds at once and repairs mistakes. Train small designs in your browser next to simple models, and take the PyTorch code with you. Eight ready-made problems, from house prices to a tiny chip, compare two to four designs each.',
      methods: ['multilayer perceptron', 'convolutional and residual networks', 'recurrent networks', 'transformers', 'graph networks', 'pretrained networks', 'shapes and parameter counts', 'choosing a loss and an output', 'baselines', 'PyTorch code'],
      notes: ['4.13', '6.2', '6.4', '7.2', '7.5', '8.1', '9.1', '9.2', '9.3', '9.5', '9.9', '11.5'],
      next: [['neural', 'train a network and click its neurons to see what they learned'], ['activation', 'why ReLU here and sigmoid there'], ['loss', 'what each loss charges for a mistake']],
      thumb: TH.designer() },

    { slug: 'activation', ready: true, title: 'Activation function lab',
      tagline: 'See what each activation function does to a neuron, a curve and thirty layers.',
      blurb: 'Compare ten activation functions, from the step and the sigmoid to ReLU, GELU and SiLU (Swish), and drag along them to read the output and the slope. Then see what the choice does: add up a few neurons until they draw a curve, bring a dead ReLU back to life, send a gradient through thirty layers, center the outputs for the next neuron, and turn scores into probabilities with sigmoid, softmax and a temperature. Eleven ready-made scenarios have versions to compare.',
      methods: ['linear and step', 'sigmoid', 'tanh', 'ReLU', 'leaky ReLU', 'ELU', 'GELU', 'SiLU (Swish)', 'softplus', 'softmax with temperature', 'dead ReLU', 'saturation', 'starting weights'],
      notes: ['6.3', '6.2', '6.4', '7.4', '7.5'],
      next: [['neural', 'switch the activation inside a network and train it'], ['loss', 'the other half of the output layer: what a wrong answer costs'], ['sequence', 'a gradient that fades over time steps instead of layers']],
      thumb: TH.activation() },

    { slug: 'loss', ready: true, title: 'Loss function lab',
      tagline: 'See what a mistake costs, and how the loss decides what a model learns.',
      blurb: 'Compare eleven loss functions for numbers and for classes: drag one prediction and read its cost and its slope. Then let each loss choose its own line or its own boundary on the same points, see which points pay the most, and drag one of them to find out who follows an outlier. Eleven ready-made scenarios show the mean against the median, a price range, sure mistakes, tiny gradients, safety margins, wrong labels, rare classes and label smoothing.',
      methods: ['squared error', 'absolute error', 'Huber loss', 'log-cosh loss', 'quantile (pinball) loss', 'cross-entropy (log loss)', 'hinge loss', 'focal loss', 'label smoothing', '0-1 loss', 'class weights', 'outliers', 'gradient of the loss'],
      notes: ['6.4', '4.1', '4.3', '4.4', '4.10'],
      next: [['classify', 'the log loss and the hinge loss at work: logistic regression and the support vector machine'], ['optimize', 'how a method walks down the slope of a loss'], ['pinn', 'a loss that also charges for breaking a law of physics']],
      thumb: TH.loss() },

    { slug: 'classify', ready: true, title: 'Classifier studio', uses: ['data', 'classify-views'],
      tagline: 'Compare ten classifiers on the same points and see why each one decides.',
      blurb: 'Draw two or three classes, or bring your own table, then compare ten classifiers on the same points. Click any point or any place on the plane and the Inspector shows exactly why the model decided as it did; five explain modes add a block diagram of each method, the evidence behind a prediction, a step-by-step replay, a map of the methods, a two-method showdown and a guessing game.',
      methods: ['logistic regression', 'k-nearest neighbors', 'naive Bayes', 'LDA', 'QDA', 'decision tree', 'random forest', 'AdaBoost', 'gradient boosting', 'linear SVM', 'kernel SVM'],
      notes: ['4.3', '4.7', '4.8', '4.9', '4.10', '4.11', '4.14'],
      next: [['evaluate', 'move the threshold and count both kinds of error'], ['calibrate', 'check whether “80% sure” comes true'], ['explain', 'ask which columns a model relies on']],
      thumb: TH.classify() },

    { slug: 'optimize', ready: true, title: 'Optimizer arena',
      tagline: 'Race seven optimizers across famous loss surfaces, one step at a time.',
      blurb: 'Race gradient descent, momentum, Nesterov, AdaGrad, RMSProp, Adam and Newton\'s method across famous loss surfaces in 2-D and 3-D. Add a learning-rate schedule and watch η change. Twelve scenarios compare three or four versions of one idea side by side. Click any step to see the update with its numbers. Three modes look inside one update as a block diagram, replay it box by box, or ask you to guess the winner before the race.',
      methods: ['gradient descent', 'stochastic gradient descent', 'momentum', 'Nesterov', 'AdaGrad', 'RMSProp', 'Adam', 'Newton\'s method', 'learning-rate schedules'],
      notes: ['4.2', '7.2', '7.6', '7.7'],
      next: [['neural', 'momentum, RMSProp and Adam at work on a whole network'], ['loss', 'where the slope comes from'], ['regression', 'gradient descent fitting a line, step by step']],
      thumb: TH.optimize() },

    { slug: 'cluster', ready: true, title: 'Clustering lab', uses: ['data'],
      tagline: 'Run six clustering methods on the same points, step by step.',
      blurb: 'Run k-means, Gaussian mixtures, DBSCAN (density-based clustering), agglomerative clustering, mean shift and spectral clustering on the same points, step by step. Eleven scenarios show what goes wrong and how to fix it, from an unlucky start to a bad radius. Click a point to see its distances, responsibilities or neighborhood, or load your own table. Four modes show why a point is in its cluster, replay each method step by step, pit two methods against each other and ask you to guess first.',
      methods: ['k-means', 'k-means++', 'Gaussian mixture (EM)', 'DBSCAN', 'agglomerative', 'mean shift', 'spectral clustering', 'silhouette and adjusted Rand index'],
      notes: ['5.1', '5.2', '5.3', '5.4'],
      next: [['dimred', 'bring many columns down to a picture first'], ['classify', 'the same kind of points when the labels are known'], ['generative', 'draw new points from a Gaussian mixture']],
      thumb: TH.cluster() },

    { slug: 'dimred', ready: true, title: 'Dimensionality reduction lab', uses: ['data'],
      tagline: 'Flatten a Swiss roll and digits into two dimensions with four methods.',
      blurb: 'Unroll a Swiss roll and squeeze digits into two dimensions with principal component analysis (PCA), multidimensional scaling (MDS), Isomap and t-SNE (t-distributed stochastic neighbor embedding) side by side. Brush a neighborhood and see which neighbors each method keeps, loses or invents, or load your own table. Ten ready-made scenarios set up one idea each, such as scaling, perplexity or gaps that mean nothing, and show their versions side by side. Four modes open each method as a block diagram, replay it step by step, pit two methods against each other and ask you to guess which keeps the most neighbors.',
      methods: ['PCA', 'SVD reconstruction', 'MDS', 'Isomap', 't-SNE'],
      notes: ['5.6', '5.7'],
      next: [['cluster', 'find the groups instead of only looking for them'], ['vaegan', 'squeeze digits with a network that can also draw new ones']],
      thumb: TH.dimred() },

    { slug: 'rl', ready: true, title: 'Grid world lab',
      tagline: 'Paint a grid world and watch six reinforcement learning methods solve it.',
      blurb: 'Paint walls, traps, wind and rewards, then watch value iteration, policy iteration, Monte Carlo, SARSA (state, action, reward, state, action), Q-learning and Dyna-Q solve it. Click a cell to see its Bellman backup with the numbers. Nine ready-made scenarios show the discount, the step reward, exploration, the cliff, the learning rate, planning and more, with versions to compare. Four modes add the backup as a block diagram, a step-by-step replay, a two-method showdown and a game: guess the learned arrow.',
      methods: ['value iteration', 'policy iteration', 'Monte Carlo control', 'SARSA', 'Q-learning', 'expected SARSA', 'Dyna-Q', 'policy evaluation'],
      notes: ['10.1', '10.2', '10.3'],
      next: [['search', 'when the map is known: plan the cheapest path'], ['agents', 'act, observe, act again, with tools instead of moves']],
      thumb: TH.rl() },

    { slug: 'search', ready: true, title: 'Search and planning lab',
      tagline: 'Draw a maze and race five search algorithms, A* included, to the goal.',
      blurb: 'Draw a maze, place weights and mud, and race breadth-first, depth-first, uniform-cost, greedy best-first and A* search. Edit the heuristic and watch the frontier change; click a cell to see its f = g + h. Ten scenarios compare two or three versions of one idea side by side. A game-tree mode shows minimax and alpha-beta pruning. Four modes explain why each cell is expanded, replay the search step by step, race two searches on one maze and ask you to guess the next cell.',
      methods: ['breadth-first search', 'depth-first search', 'uniform-cost search', 'greedy best-first', 'A*', 'weighted A*', 'bidirectional BFS', 'minimax', 'alpha-beta pruning'],
      notes: ['1.1'],
      next: [['rl', 'when the rules are not known: learn the way by trying'], ['language', 'beam search: keep the few best texts instead of paths']],
      thumb: TH.search() },

    { slug: 'generative', ready: true, title: 'Diffusion and generative lab', uses: ['data'], scripts: ['js/play/generative-runs.js'],
      tagline: 'Generate 2-D samples five ways and follow a particle back through diffusion.',
      blurb: 'Pick a 2-D target shape, or bring your own 2-D table, and generate samples five ways: a Gaussian mixture, kernel density, a generative adversarial network (GAN), a variational autoencoder (VAE) and diffusion. Pin a particle and follow its reverse diffusion path, arrow by arrow. Nine ready-made scenarios, from mode collapse to models that learn their data by heart, compare two to four versions side by side. Four modes take one diffusion step apart, replay it, race two settings, or ask you to guess where a particle lands.',
      methods: ['Gaussian mixture sampling', 'kernel density', 'GAN', 'VAE', 'diffusion (DDPM, probability-flow ODE)', 'score function'],
      notes: ['12.1', '12.2', '12.3', '12.4'],
      next: [['vaegan', 'a VAE on small digits, and two GANs side by side'], ['cluster', 'fit a Gaussian mixture step by step'], ['bayes', 'sample from a distribution whose formula you know']],
      thumb: TH.generative() },

    { slug: 'cnn', ready: true, title: 'Convolution lab',
      tagline: 'Slide a kernel over an image and see every product behind an output pixel.',
      blurb: 'Draw a digit or pick an image, choose or edit a kernel, and set stride, padding and pooling. Click an output pixel to light up its receptive field and see every product in its sum. Ten scenarios, from edges and noise to a learned kernel, show their versions side by side. Four modes open one pixel\'s block diagram, replay it step by step, pit two kernels against each other and let you guess what a kernel finds; or load your own picture.',
      methods: ['2-D convolution', 'stride and padding', 'edge and blur kernels', 'max and average pooling', 'receptive fields', 'feature maps', 'dilation', 'learning a kernel'],
      notes: ['9.1'],
      next: [['world?mx=conv', 'walk through a convolutional network in 3D'], ['graph', 'the same idea when the neighbors are not pixels'], ['designer', 'put convolution layers together and count their weights']],
      thumb: TH.cnn() },

    { slug: 'language', ready: true, title: 'Tokens and decoding lab',
      tagline: 'Build a tokenizer, train a small model that only counts, and generate text five ways.',
      blurb: 'Watch byte-pair encoding build a vocabulary merge by merge, train a small n-gram model on a text, then generate with greedy, beam search, temperature, top-k and top-p. Click a token to see the distribution it came from. Nine ready-made scenarios compare two to four versions side by side, from letters or words to loops, temperature and cutting the tail. Three modes take one decoding step apart: a block diagram from logits to the sampled token, a step-by-step replay, and a game where you guess the next token.',
      methods: ['byte-pair encoding', 'n-gram language model', 'greedy decoding', 'beam search', 'temperature', 'top-k', 'top-p (nucleus)', 'min-p', 'repetition penalty'],
      notes: ['11.1', '11.9'],
      next: [['gpt', 'the same ideas in a small GPT, a neural network that also reads capital letters'], ['attention', 'how a transformer looks back over a whole sequence, not only 3 tokens']],
      thumb: TH.language() },

    { slug: 'attention', ready: true, title: 'Attention lab',
      tagline: 'Train a small transformer and watch its attention learn the pattern.',
      blurb: 'Train a small transformer (one or two blocks) in your browser on a small task, such as reversing or sorting a sequence, and watch its attention learn the pattern. Click any attention cell to trace query, key, softmax and the weighted sum of values. Seven ready-made scenarios compare two or three versions of one idea, such as a causal mask or the number of heads. Four modes follow one query through a head: a block diagram with the real numbers, a step-by-step replay, a showdown of two settings and a guessing game.',
      methods: ['queries, keys and values', 'scaled dot-product attention', 'softmax', 'causal mask', 'multi-head attention', 'positional encoding', 'layer norm', 'residual stream'],
      notes: ['11.2', '11.3', '11.4', '11.5', '11.6'],
      next: [['gpt', '16 trained heads at work on real text'], ['language', 'where the tokens of a language model come from'], ['sequence', 'the older way: read one step at a time and carry a memory']],
      thumb: TH.attention() },

    { slug: 'gpt', ready: true, title: 'Inside a GPT', scripts: ['js/play/gpt-flow.js'],
      tagline: 'Follow your prompt through our own small GPT, trained on these notes.',
      blurb: 'Type a prompt and follow it through a real generative pre-trained transformer (GPT) that runs in your browser. It is not GPT-2: we trained it for this course, from scratch, on the text of these notes, with the design of GPT-2 and far fewer weights. See its tokens, embeddings, every attention head, the multilayer perceptron, the residual stream and the next-token probabilities. Click anything to see its numbers. Seven ready-made scenarios compare versions of one idea, such as a rare word, the temperature or a text that repeats itself. Four modes add a guided tour, a block diagram of one transformer block, why the model chose this token, and a game: guess the next token.',
      methods: ['byte-pair encoding', 'token and position embeddings', 'layer norm', 'queries, keys and values', 'causal multi-head attention', 'multilayer perceptron', 'residual stream', 'logits and softmax', 'temperature, top-k and top-p'],
      notes: ['11.1', '11.2', '11.3', '11.5', '11.9', '11.12'],
      next: [['language', 'build a tokenizer merge by merge, and try more ways to pick the next token'], ['attention', 'train the attention step yourself, from random weights'], ['world?mx=words', 'walk through this same model in 3D']],
      thumb: TH.gpt() },

    { slug: 'regression', ready: true, title: 'Regression lab', uses: ['data'],
      tagline: 'Drag points and outliers, and compare seven regression models.',
      blurb: 'Drag points and outliers, then compare least squares, ridge, lasso, Huber, polynomial, k-nearest-neighbor and tree regression. See the residuals, the leverage of each point and the bias and variance of each model, or load your own table. Four modes break a prediction into its parts, build it step by step, pit two models against each other and ask you to guess before they show.',
      methods: ['least squares', 'polynomial features', 'ridge', 'lasso', 'Huber (robust)', 'k-NN regression', 'regression tree', 'bias and variance', 'elastic net', 'radial basis features'],
      notes: ['4.1', '4.6', '4.12'],
      next: [['evaluate', 'choose the polynomial degree with cross-validation'], ['loss', 'why one outlier can pull a line'], ['bayes', 'a Gaussian process: a curve with its uncertainty']],
      thumb: TH.regression() },

    { slug: 'bayes', ready: true, title: 'Bayesian inference and sampling lab',
      tagline: 'Update a belief one observation at a time and sample hard distributions.',
      blurb: 'Update a belief one observation at a time, fit a Gaussian process and watch its uncertainty shrink, and sample hard distributions with Metropolis-Hastings, Gibbs and Hamiltonian Monte Carlo. Ten scenarios compare weak and strong priors, length scales, kernels and step sizes side by side. Scrub to any proposal to see why it was accepted. Three modes add Bayes\' rule as a block diagram with the numbers, a step-by-step replay and a guessing game, and you can update on your own observations.',
      methods: ['Bayes\' rule', 'conjugate priors', 'Gaussian process regression', 'Metropolis-Hastings', 'Gibbs sampling', 'Hamiltonian Monte Carlo', 'Langevin (MALA)'],
      notes: ['2.4', '2.5', '4.11', '8.3'],
      next: [['regression', 'one best curve instead of a whole belief'], ['calibrate', 'bands with a guarantee, and no prior'], ['generative', 'learn a distribution from examples, then draw from it']],
      thumb: TH.bayes() },

    // scripts: files loaded before the lab's own (the math of section 9.4, window.C9P)
    { slug: 'pinn', ready: true, title: 'Physics-informed networks', uses: ['data'], scripts: ['js/widgets-ch09b.js'],
      tagline: 'Teach a network the equation of a spring and watch it fill the gaps.',
      blurb: 'A damped spring, a few measurements and two small networks: one learns from the data alone, the other also pays for breaking the equation of motion. Ten scenarios compare points and law, few and noisy measurements, a wrong law and an unknown damping side by side. Use your own table of time and displacement, open the loss as a block diagram, or guess before you train.',
      methods: ['physics-informed neural network (PINN)', 'equation residual', 'collocation points', 'start conditions', 'inverse problem', 'Adam'],
      notes: ['9.4'],
      next: [['regression', 'fit points with no law to help'], ['bayes', 'a Gaussian process fills gaps too, and shows how unsure it is'], ['neural', 'what a network does before any physics']],
      thumb: TH.pinn() },

    // scripts: section 4.15's explainability math (window.Widgets.c4xplib), reused for v(S) and the Shapley orders
    { slug: 'explain', ready: true, title: 'Explainability lab', uses: ['data'], scripts: ['js/widgets-ch04f.js'],
      tagline: 'Ask a trained model what it relies on, and why it made one prediction.',
      blurb: 'Train linear regression, boosted trees or k-nearest neighbors on a table whose truth is known, or on your own, then explain the model. Globally: shuffle one column at a time to see how much the error rises (permutation importance) and follow partial dependence with every row\'s individual conditional expectation (ICE) curve. Locally: exact Shapley values of one prediction from all coalitions, as a waterfall, against a LIME (Local Interpretable Model-agnostic Explanations) line fitted around the row. Switch on a near-copy of a feature or a leaky column and watch the explanations change. Four modes build a Shapley value coalition by coalition, replay one shuffle, show LIME\'s samples up close, and ask you to guess first.',
      methods: ['permutation importance', 'partial dependence', 'ICE curves', 'Shapley values (SHAP)', 'LIME', 'correlated features', 'leakage'],
      notes: ['4.15', '4.9', '4.14'],
      next: [['classify', 'see directly why a tree or a nearest neighbor decided'], ['evaluate', 'first check that the model is good enough to explain'], ['fairness', 'see who gets the wrong answers']],
      thumb: TH.explain() },

    // scripts: section 8.3's math (window.Widgets.c8callib): the conformal model, its data and the threshold
    { slug: 'calibrate', ready: true, title: 'Calibration and conformal lab', uses: ['data'], scripts: ['js/widgets-ch08.js'],
      tagline: 'Check whether “80% sure” comes true 80% of the time, then get bands with a guarantee.',
      blurb: 'Check a classifier\'s probabilities with a reliability diagram, the expected calibration error (ECE), the Brier score and the log loss, then repair them on validation data with temperature scaling, Platt scaling and isotonic regression, fitted step by step and compared side by side. In the second part, split conformal prediction turns any regression model into bands with a guaranteed hit rate: choose the miss rate, the calibration set and the score, and repeat random splits to watch the guarantee hold on average. Bring your own labels and probabilities, or your own measurements. Two modes open the math as a block diagram with a replay and ask you to guess first.',
      methods: ['reliability diagram', 'expected calibration error (ECE)', 'Brier score', 'log loss', 'temperature scaling', 'Platt scaling', 'isotonic regression (PAV)', 'split conformal prediction', 'scaled conformal scores'],
      notes: ['4.3', '4.10', '8.3'],
      next: [['evaluate', 'from a probability to a decision: where to put the threshold'], ['bayes', 'uncertainty that starts from a prior'], ['fairness', 'one score, two groups: which error rates can match']],
      thumb: TH.calibrate() },

    // coming soon (instructor, Dec 8, 2026): placeholders for labs to be built later, in build order
    { slug: 'evaluate', ready: true, title: 'Evaluation and overfitting lab', uses: ['data'], scripts: ['js/widgets-ch04c.js'],
      tagline: 'Move a threshold, compare models fairly and watch overfitting appear.',
      blurb: 'Move the decision threshold and read the confusion matrix, ROC and precision-recall curves; run k-fold cross-validation; drag a complexity slider to trace the bias-variance U-curve; and see how dropout and early stopping hold overfitting back. Bring your own labels and scores.',
      methods: ['threshold and confusion matrix', 'ROC curve', 'precision-recall curve', 'k-fold cross-validation', 'bias-variance trade-off', 'expected cost', 'one-standard-error rule', 'dropout', 'weight decay', 'early stopping'],
      notes: ['3.5', '4.4', '4.5', '4.12', '8.1', '8.2'],
      next: [['calibrate', 'can you trust the probability itself?'], ['fairness', 'the same threshold, two groups, different errors'], ['regression', 'the bias and variance of seven regression models']],
      thumb: TH.evaluate() },

    { slug: 'privacy', ready: true, title: 'Privacy-preserving learning lab', scripts: ['js/widgets-ch07c.js'],
      tagline: 'Hide one person in the noise, and count what it costs.',
      blurb: 'Release a noisy count and watch the privacy budget add up, average models from four clients that keep their data, and train a classifier with clipped, noisy gradients while an attacker guesses who was in the training data. Eight scenarios compare the choices side by side.',
      methods: ['differential privacy', 'Laplace and Gaussian mechanisms', 'privacy budget', 'federated averaging (FedAvg)', 'non-IID clients', 'DP-SGD', 'membership inference'],
      notes: ['7.8', '1.4'],
      next: [['federated', 'more clients and methods, and updates the server cannot read'], ['fairness', 'another promise to people: which errors each group gets']],
      thumb: TH.privacy() },

    { slug: 'federated', ready: true, title: 'Federated learning lab',
      tagline: 'Train one model while everybody keeps their data.',
      blurb: 'Eight clients with different data train one network together: compare FedAvg, FedProx, SCAFFOLD and server momentum. Watch every local step pull a small model off course, hide updates with masks that cancel in the sum, and keep cheating clients out. Nine scenarios draw their versions into the same pictures.',
      methods: ['federated averaging (FedAvg)', 'FedProx', 'SCAFFOLD', 'server momentum (FedAvgM)', 'non-IID clients', 'Dirichlet split', 'client drift', 'communication cost', 'secure aggregation', 'robust aggregation'],
      notes: ['7.8', '7.2'],
      next: [['privacy', 'noise that protects the finished model, and an attacker to test it'], ['optimize', 'momentum on one computer, one step at a time']],
      thumb: TH.federated() },

    { slug: 'rag', ready: true, title: 'Retrieval and RAG lab', scripts: ['js/widgets-ch13d.js'],
      tagline: 'Follow an answer from the page to the prompt, and see where it gets lost. No language model runs here.',
      blurb: 'Split a handbook into chunks, search it by keywords or by meaning, and see exactly what retrieval-augmented generation (RAG) puts into the prompt. Then test two retrievers on 13 questions. Nine ready-made scenarios show where an answer gets lost and what brings it back.',
      methods: ['chunking', 'BM25', 'TF-IDF', 'latent semantic analysis (LSA)', 'hybrid search', 'recall@k and nDCG', 'retrieval-augmented generation (RAG)'],
      notes: ['13.3', '13.4'],
      next: [['gpt', 'what a language model does with a prompt, token by token'], ['agents', 'a system that also acts: it calls tools and must handle their failures']],
      thumb: TH.rag() },

    { slug: 'sequence', ready: true, title: 'Sequence models lab', uses: ['data'],
      tagline: 'Unroll an RNN, LSTM or GRU step by step and watch its gates and gradients.',
      blurb: 'Unroll a recurrent neural network (RNN), a long short-term memory (LSTM) or a gated recurrent unit (GRU) step by step; watch the gates and the gradient norms; and train on a memory task, a sine wave or your own series. Nine scenarios, from fading memory and exploding gradients to forecasting far ahead, show their versions side by side.',
      methods: ['recurrent neural network (RNN)', 'LSTM', 'GRU', 'gates', 'vanishing and exploding gradients', 'gradient clipping', 'backpropagation through time', 'time-series forecasting'],
      notes: ['9.2', '7.4', '9.7'],
      next: [['attention', 'look at the whole sequence at once instead of carrying a memory'], ['activation', 'a gradient that fades through thirty layers instead of time steps']],
      thumb: TH.sequence() },

    { slug: 'agents', ready: true, title: 'Agents and tool calling lab',
      tagline: 'Break a tool or hide an order in an email, and see what the agent does.',
      blurb: 'Two rule-based agents get the same job and the same failure. Choose how each recovers, compare long jobs with the formula, and see which layer stops a hidden instruction. Nine ready-made scenarios show a missing tool, a short memory, a step limit, a lost reply and more, with versions to compare. No language model runs.',
      methods: ['agent loop', 'tool calling', 'schema check', 'recovery policies', 'reliability', 'prompt injection'],
      notes: ['13.5', '13.6', '13.7', '1.9'],
      next: [['rag', 'find the right page before answering'], ['gpt', 'how a language model picks its next token']],
      thumb: TH.agents() },

    { slug: 'fairness', ready: true, title: 'Fairness and bias lab', uses: ['data'], scripts: ['js/widgets-ch01.js'],
      tagline: 'One threshold or one per group: see which error rates match and which cannot.',
      blurb: 'Set thresholds for two groups, compare their error rates, find the most accurate rule under demographic parity, equal opportunity or equalized odds, and see why equal error rates can still mean unequal precision. Ten scenarios put their versions side by side. Bring your own labels, scores and groups.',
      methods: ['per-group error rates', 'demographic parity', 'equal opportunity', 'equalized odds', 'group thresholds'],
      notes: ['1.4', '4.4'],
      next: [['evaluate', 'one group first: what a threshold does'], ['calibrate', 'what a score of 0.8 should mean'], ['explain', 'ask which columns a model relies on']],
      thumb: TH.fairness() },

    { slug: 'graph', ready: true, title: 'Graph neural network lab', scripts: ['js/widgets-ch09.js'],
      tagline: 'Edit a small graph, step through message passing and train a node classifier.',
      blurb: 'Edit a small graph and watch each message, weight × value, add up. Train a graph network against one that cannot see the edges, then stack layers until the nodes look alike. Ten scenarios compare rules, edges and depths side by side.',
      methods: ['graph neural network (GNN)', 'message passing', 'node classification', 'over-smoothing'],
      notes: ['9.3'],
      next: [['cnn', 'neighbors on a grid of pixels, with one small set of weights'], ['attention', 'learned weights: each token finds out which others count'], ['cluster', 'find groups when there are no labels']],
      thumb: TH.graph() },

    { slug: 'vaegan', ready: true, title: 'VAE and GAN lab', algos: ['generative'], scripts: ['js/play/vaegan-digits.js'],
      tagline: 'See codes collapse and a generator forget clusters.',
      blurb: 'Train a variational autoencoder (VAE) on small digits, change β and walk through its latent space. Then train two generative adversarial networks (GANs) side by side and count the clusters each one covers. Eight scenarios compare networks, code sizes, losses and learning rates.',
      methods: ['VAE latent space', 'beta-VAE', 'latent interpolation', 'GAN losses', 'mode collapse'],
      notes: ['12.2', '12.3'],
      next: [['generative', 'both next to diffusion, on the same 2-D points'], ['dimred', 'flatten digits without a network']],
      thumb: TH.vaegan() },
  ];
  // labs with a tutorial under them (js/play/<slug>-tutorial.js, laid out by tutorial.js): listed here once it is finished and
  // passes tools/check_tutorials.py
  const TUTORIALS = ['world', 'cluster', 'classify', 'optimize', 'neural', 'designer', 'activation', 'loss', 'dimred', 'rl', 'search', 'generative', 'cnn', 'language', 'attention', 'gpt', 'regression', 'bayes', 'pinn', 'explain', 'calibrate', 'evaluate', 'privacy', 'rag', 'sequence', 'agents', 'fairness', 'graph', 'vaegan', 'federated'];
  window.PG_CATALOG.forEach(c => (c.tutorial = TUTORIALS.includes(c.slug)));
})();
