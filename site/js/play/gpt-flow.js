/* The picture of the lab "Inside a GPT": the whole model in one drawing, from the text (left) to the next token (right).
   Every row is one token. A tall bar is one operation that does the same to every row. One block is open; the other blocks are
   slim cards in their real order. Keys go up and over to the columns of the grid, values go under it, queries run into their own row.
   GPTFlow.draw(o) → { svg, parts, geo }: the SVG text, part id → Inspector selection, and where the rows and the grid are
   (for clicks). It only draws: every number comes from the forward pass o.f and the distribution o.dist.
   A wide window has one line; a narrow one breaks the picture into two or four lines, each with the token names again. */
(function () {
  'use strict';
  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const n1 = v => (+v).toFixed(1), cut = (s, n) => (s.length > n ? s.slice(0, Math.max(1, n - 1)) + '…' : s);

  // at most R rows: all tokens, or a window that holds the selected one, below a row that stands for all earlier tokens
  function rowsOf(n, i, R) {
    if (n <= R) return { rows: Array.from({ length: n }, (_, k) => k), before: 0, after: 0 };
    const a = Math.min(Math.max(0, i - R + 3), n - R + 1);
    if (a <= 1) return { rows: Array.from({ length: R }, (_, k) => k), before: 0, after: n - R };
    return { rows: [-1].concat(Array.from({ length: R - 1 }, (_, k) => a + k)), before: a, after: n - a - R + 1 };
  }

  function draw(o) {
    const { f, W, i, l, h: hd, name, dist } = o, d = f.d, NL = f.layers.length, Lr = f.layers[l], NH = Lr.att.length, V = o.V;
    const LINES = W >= 1120 ? [[1, 2, 3, 4]] : W >= 640 ? [[1, 2], [3, 4]] : [[1], [2], [3], [4]], one = LINES.length === 1, phone = LINES.length === 4;
    const R = phone ? 8 : 10, { rows, before, after } = rowsOf(f.n, i, R), nr = rows.length, parts = {}, geo = { rows, lines: [], grid: null };
    const RH = phone ? 30 : 29, big = W >= 1300, out = [];
    const T = (x, y, t, c, a, extra) => `<text x="${n1(x)}" y="${n1(y)}" class="${c || ''}"${a ? ` text-anchor="${a}"` : ''}${extra || ''}>${t}</text>`;
    const box = (x, y, w, h, c, r, st) => `<rect x="${n1(x)}" y="${n1(y)}" width="${n1(w)}" height="${n1(h)}" rx="${r == null ? 4 : r}" class="${c || ''}"${st ? ` style="${st}"` : ''}/>`;
    const path = (p, c, st) => `<path d="${p}" class="${c}"${st ? ` style="${st}"` : ''}/>`;
    // a part the reader can click: its id, its Inspector selection, what a screen reader says
    const part = (id, sel, label, body, cls) => { parts[id] = sel; return `<g class="gf-p${o.on(sel) ? ' on' : ''}${o.dim(sel) ? ' dim' : ''}${cls ? ' ' + cls : ''}" data-id="${esc(id)}" role="button" aria-label="${esc(label)}">${body}</g>`; };
    // the first q numbers of a vector as cells: orange positive, blue negative, scaled to the largest entry of the whole vector
    const strip = (x, y, w, h, M, k, dim, q) => {
      let mx = 1e-9, s = ''; const o0 = k * dim;
      for (let t = 0; t < dim; t++) mx = Math.max(mx, Math.abs(M[o0 + t]));
      for (let t = 0; t < q; t++) { const v = M[o0 + t]; s += `<rect x="${n1(x + t * w / q)}" y="${n1(y)}" width="${n1(w / q + 0.3)}" height="${n1(h)}" style="fill:var(--p-${v >= 0 ? 'orange' : 'blue'});fill-opacity:${Math.pow(Math.abs(v) / mx, 0.7).toFixed(2)}"/>`; }
      return `<rect x="${n1(x)}" y="${n1(y)}" width="${n1(w)}" height="${n1(h)}" class="gf-bg"/>` + s + `<rect x="${n1(x)}" y="${n1(y)}" width="${n1(w)}" height="${n1(h)}" class="gf-fr"/>`;
    };
    let y0 = 0;
    LINES.forEach((segs, li) => {
      const att = segs.includes(2), top = y0 + (att ? 126 : 84), avail = R * RH, rh = Math.min(36, avail / nr), ry = top + (avail - nr * rh) / 2, bot = top + avail;
      const Y = r => ry + (r + 0.5) * rh, fr = rows.indexOf(i), sh = Math.min(16, rh - 11), yb = bot + (att ? 40 : 14);
      const last = phone && li === 3, lw = last ? 0 : phone ? 58 : big ? 90 : 83, x0 = 4, tx = x0 + lw;   // the last line of a phone needs the room for the list                       // token names end at tx
      geo.lines.push({ y0, y1: yb, ry, rh });
      const wire = (a, b, c) => rows.map((k, r) => (k < 0 ? '' : path(`M${n1(a)} ${n1(Y(r))}H${n1(b)}`, 'gf-w' + (r === fr ? ' f' : '') + (c ? ' ' + c : '')))).join('');
      const bar = (id, sel, x, t, c, label, w) => part(id, sel, label, box(x, ry - 5, w || 20, nr * rh + 10, 'gf-bar c-' + c, 6) + T(0, 0, esc(t), 'gf-bt c-' + c, 'middle', ` transform="translate(${n1(x + (w || 20) / 2 + 4)} ${n1(ry + nr * rh / 2)}) rotate(-90)"`));
      const title = (x, no, t, sub, sx) => T(x, y0 + 34, `<tspan class="gf-no">${no}</tspan> ${esc(t)}`, 'gf-h') + (sub ? T(sx == null ? x : sx, y0 + 50, esc(sub), 'gf-s') : '');
      // the residual path: a copy of every row leaves before the step, goes over it, and is added back at the ⊕
      const residual = (xa, xb, yl) => path(`M${n1(xa)} ${n1(Y(nr - 1))}V${n1(yl + 8)}q0 -8 8 -8H${n1(xb - 8)}q8 0 8 8V${n1(Y(nr - 1))}`, 'gf-res') + rows.map((k, r) => (k < 0 ? '' : `<circle cx="${n1(xa)}" cy="${n1(Y(r))}" r="3" class="gf-dot"/>`)).join('');
      const plus = (id, sel, x, label) => part(id, sel, label, box(x - 11, ry - 5, 22, nr * rh + 10, 'gf-hit', 6) + rows.map((k, r) => (k < 0 ? '' : `<circle cx="${n1(x)}" cy="${n1(Y(r))}" r="7.5" class="gf-plus"/>` + path(`M${n1(x - 4)} ${n1(Y(r))}h8M${n1(x)} ${n1(Y(r) - 4)}v8`, 'gf-pl'))).join(''));
      let s = '', wires = '', back = '', x = tx + 6;

      // how wide the parts of this line are
      const slimW = big ? 30 : 26, nB = l, nA = NL - 1 - l, has = q => segs.includes(q), sw = phone ? 40 : big ? 36 : one ? 27 : 38, sg = 16;
      const w1 = has(1) ? 3 * sw + 2 * sg + 12 : 0, wB = has(1) ? nB * slimW : 0, wA = has(4) ? nA * slimW : 0;
      const w4 = has(4) ? (phone ? W - x - 4 - wA : big ? 306 : one ? 250 : 300) : 0, room = W - x - 6 - w1 - wB - wA - w4 - (has(2) && has(1) ? 14 : 0) - (has(4) && has(3) ? 14 : 0);
      const w3 = has(3) ? (has(2) ? big ? 182 : 152 : room) : 0, w2 = has(2) ? room - w3 : 0;

      // the row of the selected token, from the first column to the last
      if (fr >= 0) back += box(x0 - 2, Y(fr) - rh / 2, W - 2 * x0 - (has(4) ? w4 - 86 : 0) + 4, rh, 'gf-row', 6);
      rows.forEach((k, r) => {
        if (last) return;
        const nm = k < 0 ? `${before} earlier` : cut(name(f.ids[k]), Math.floor((lw - (phone ? 0 : 23)) / 7));
        if (k < 0) { s += T(tx, Y(r) + 4, nm, 'gf-s', 'end'); return; }
        s += part('row:' + (li ? li + ':' : '') + k, { kind: 'row', id: 'row:' + k, k }, `Token ${k}, ${name(f.ids[k])}`, box(x0, Y(r) - rh / 2 + 2, lw + 3, rh - 4, 'gf-hit', 6) + (phone ? '' : T(x0 + 3, Y(r) + 4, k, 'gf-s')) + T(tx, Y(r) + 4, esc(nm), 'gf-t' + (r === fr ? ' f' : ''), 'end'));
      });
      if (after && !last) s += T(tx, ry + nr * rh + 13, `${after} later`, 'gf-s', 'end');

      if (has(1)) {
        s += title(x0, 1, 'Tokens become vectors', phone ? `meaning + place = a vector of ${d} numbers` : `meaning + place: ${d} numbers each`);
        const cols = [['tok', f.E, 'meaning', 'token embedding'], ['pos', f.P, 'place', 'position embedding'], ['sum', f.x0, 'vector', 'sum: the vector that enters block 1']];
        cols.forEach(([k, M, t, lab], c) => {
          const cx = x + c * (sw + sg);
          s += part('emb:' + k, { kind: 'emb', id: 'emb:' + k, part: k }, lab, box(cx - 3, ry - 5, sw + 6, nr * rh + 10, 'gf-hit', 6) + rows.map((q, r) => (q < 0 ? '' : strip(cx, Y(r) - sh / 2, sw, sh, M, q, d, 6))).join('') + T(cx + sw / 2, ry - 11, t, 'gf-c', 'middle'));
          if (c < 2) s += rows.map((q, r) => (q < 0 ? '' : T(cx + sw + sg / 2, Y(r) + 4.5, c ? '=' : '+', 'gf-op', 'middle'))).join('');
        });
        x += w1; wires += wire(x - 12, x + (has(2) ? 14 : 0));
      } else wires += wire(last ? x0 : tx + 3, x);

      const slim = k => { const v = part('block:' + k, { kind: 'open', id: 'block' + k, l: k }, `Open block ${k + 1}`, box(x + 3, ry - 5, slimW - 6, nr * rh + 10, 'gf-slim', 6) + T(0, 0, `Block ${k + 1}`, 'gf-bt', 'middle', ` transform="translate(${n1(x + slimW / 2 + 4)} ${n1(ry + nr * rh / 2)}) rotate(-90)"`)); wires += wire(x, x + slimW); x += slimW; return v; };
      if (has(1)) { for (let k = 0; k < nB; k++) s += slim(k); if (has(2)) { wires += wire(x, x + 14); x += 14; } }

      // the frame of the open block
      if (has(2) || has(3)) {
        const fx = x, fw = w2 + w3;
        back += box(fx, y0 + 12, fw, yb - y0 - 12, 'gf-block', 10);
        const t = `Block ${l + 1} of ${NL}`, tw = 78;
        back += box(fx + 12, y0 + 3, tw, 18, 'gf-bg0', 5) + T(fx + 12 + tw / 2, y0 + 16, t, 'gf-bk', 'middle');
        s += part('blk:' + (has(2) ? 2 : 3), { kind: 'block', id: 'block' + l, l }, `${t}: its card`, box(fx + 12, y0 + 3, tw, 18, 'gf-hit', 5));
      }

      if (has(2)) {
        const u = phone ? 0.6 : 1, bw0 = phone ? 16 : 20, a = x, xr = a + 13 * u, xl = xr + 13 * u, b = phone ? 15 : 20, cg = big ? 30 : phone ? 17 : 26, xV = xl + bw0 + 14 * u + b / 2, xK = xV + cg, xQ = xK + cg, xEnd = a + w2, xP = xEnd - (phone ? 10 : 15), xJ = xP - 16 * u - bw0, xM = xJ - 12 * u - bw0;
        const gx = xQ + b / 2 + (big ? 20 : 14 * u), cs = Math.min(rh, (xM - 12 * u - gx) / nr), gx0 = gx + Math.max(0, (xM - 12 * u - gx - cs * nr) / 2), cardX = xV - b / 2 - 8 * u, cardW = xM + bw0 + 6 * u - cardX, yK = y0 + 78, yV = bot + 18, AT = Lr.att[hd];
        s += title(a + 12, 2, 'Attention', '') + T(a + 12, y0 + 50, phone ? '' : 'tokens look back and collect information', 'gf-s');
        // the heads, side by side: which one is shown
        const hg = phone ? 22 : 26, hx = a + w2 - (phone ? 6 : 16) - NH * hg;
        s += T(hx - 6, y0 + 34, 'head', 'gf-s', 'end');
        for (let q = 0; q < NH; q++) s += part('hd:' + q, { kind: 'head', id: `head:${l}:${q}`, l, h: q }, `Show head ${q + 1}`, box(hx + q * hg, y0 + 20, hg - 3, 20, 'gf-tab' + (q === hd ? ' sel' : ''), 5) + T(hx + q * hg + (hg - 3) / 2, y0 + 34.5, q + 1, 'gf-tt' + (q === hd ? ' sel' : ''), 'middle'), 'tab');
        for (let q = 2; q > 0; q--) back += box(cardX + q * 3, y0 + 64 + q * 3, cardW, yb - 8 - y0 - 64, 'gf-card', 8);
        back += box(cardX, y0 + 64, cardW, yb - 8 - y0 - 64, 'gf-card', 8);
        back += residual(xr, xP, y0 + 57);
        wires += wire(x, xl) + wire(xl + bw0, xQ) + wire(xM + bw0, xJ) + wire(xJ + bw0, xP);
        s += bar('ln1', { kind: 'ln', id: `ln:ln1:${l}`, site: 'ln1', l }, xl, 'layer norm', 'slate', 'Layer norm 1', bw0);
        // keys: up and over to the columns; values: under the grid to the weighted sum
        const lastX = gx0 + (nr - 0.5) * cs;
        back += path(`M${n1(xK)} ${n1(Y(nr - 1))}V${n1(yK + 9)}q0 -9 9 -9H${n1(lastX)}`, 'gf-bus c-orange') + path(`M${n1(xV)} ${n1(Y(0))}V${n1(yV - 9)}q0 9 9 9H${n1(xM + 1)}q9 0 9 -9V${n1(ry + nr * rh + 6)}`, 'gf-bus c-green');
        back += T(xK + 12, yK - 4, 'keys: one column each', 'gf-l c-orange') + T((gx0 + lastX) / 2, yV + 15, 'values: what each token hands over', 'gf-l c-green', 'middle');
        [['v', 'green', xV, 'Value'], ['k', 'orange', xK, 'Key'], ['q', 'blue', xQ, 'Query']].forEach(([w, c, cx, nm]) => {
          s += part('qkv:' + w, { kind: 'qkv', id: 'qkv:' + w, which: w }, `${nm} vectors`, box(cx - b / 2 - 3, ry - 5, b + 6, nr * rh + 10, 'gf-hit', 6) + rows.map((k, r) => (k < 0 ? '' : box(cx - b / 2, Y(r) - b / 2, b, b, 'gf-q c-' + c + (r === fr ? ' f' : ''), 4) + T(cx, Y(r) + 4, w.toUpperCase(), 'gf-qt c-' + c + (r === fr ? ' f' : ''), 'middle'))).join(''));
        });
        rows.forEach((k, r) => { if (k >= 0) wires += path(`M${n1(xQ + b / 2)} ${n1(Y(r))}H${n1(gx0 - 2)}`, 'gf-ql' + (r === fr ? ' f' : '')); });
        // the grid: one row per token that looks, one column per token it looks at; the future is hidden
        const wt = (k, j) => { if (j >= 0) return AT[k * f.n + j]; let t = 0; for (let q = 0; q < before; q++) t += AT[k * f.n + q]; return t; };
        const gp = cs < 15 ? 0.7 : 1.2, gr = cs < 15 ? 2 : 4; let g = '', heads = '';
        rows.forEach((j, c) => {
          const X = gx0 + (c + 0.5) * cs;
          back += path(`M${n1(X)} ${n1(yK)}V${n1(yK + 5)}`, 'gf-bus c-orange thin');
          heads += T(0, 0, esc(j < 0 ? (cs < 15 ? '…' : 'earlier') : cut(name(f.ids[j]), cs < 15 ? 6 : 8)), 'gf-ct' + (c === fr ? ' f' : ''), '', ` transform="translate(${n1(X + 3)} ${n1(ry - 5)}) rotate(${cs < 15 ? -90 : -52})"`);
        });
        rows.forEach((k, r) => {
          if (k < 0) return;
          rows.forEach((j, c) => {
            const X = gx0 + c * cs + gp, yy = Y(r) - cs / 2 + gp, z = cs - 2 * gp;
            if (j > k) { g += box(X, yy, z, z, 'gf-no0', gr); return; }
            const p = wt(k, j);
            g += box(X, yy, z, z, 'gf-cell', gr, `fill-opacity:${(0.05 + 0.95 * Math.pow(p, 0.6)).toFixed(2)}`);
            if (r === fr && cs >= 21) g += T(X + z / 2, yy + z / 2 + 4, Math.round(100 * p), 'gf-n' + (Math.pow(p, 0.6) > 0.55 ? ' in' : ''), 'middle');
          });
        });
        if (fr >= 0) g += box(gx0, Y(fr) - cs / 2, cs * (fr + 1), cs, 'gf-look', 5);
        if (o.cell && o.cell.l === l && o.cell.h === hd) { const r = rows.indexOf(o.cell.i), c = rows.indexOf(o.cell.j); if (r >= 0 && c >= 0) g += box(gx0 + c * cs - 0.5, Y(r) - cs / 2 - 0.5, cs + 1, cs + 1, 'gf-pick', 5); }
        s += heads + part('grid', { kind: 'head', id: `head:${l}:${hd}`, l, h: hd }, `Attention weights of head ${hd + 1}`, box(gx0 - 1, ry, cs * nr + 2, nr * rh, 'gf-hit', 4) + g, 'grid');
        geo.grid = { x0: gx0, cs, ry, rh, y0, y1: yb };
        rows.forEach((k, r) => { if (k >= 0) wires += path(`M${n1(gx0 + (r + 1) * cs)} ${n1(Y(r))}H${n1(xM)}`, 'gf-al' + (r === fr ? ' f' : '')); });
        s += bar('mix', { kind: 'mix', id: 'mix' }, xM, nr * rh < 165 ? 'weighted sum' : big || !one ? 'weighted sum of the values' : 'weighted sum of values', 'green', 'Weighted sum of the values', bw0);
        s += bar('attn', { kind: 'attn', id: 'attn:' + l, l }, xJ, `join the ${NH} heads`, 'purple', `Join the ${NH} heads: the output of attention`, bw0);
        s += plus('add1', { kind: 'res', id: `res:${l}:att`, l, part: 'att' }, xP, 'Add the attention output to the vector');
        x = xEnd;
      }

      if (has(3)) {
        const a = x, xr = a + 13, xl = xr + 13, xEnd = a + w3, xP = xEnd - 16, m0 = xl + 20 + 8, m1 = xP - 18, hw = Math.min(110, (m1 - m0) * 0.42), xa = m0 + (m1 - m0 - hw) / 2, G = big || !one ? 8 : 6, gs = Math.floor(f.F / G), th = rh - 8;
        s += title(a + 12, 3, one ? 'MLP' : 'Multilayer perceptron (MLP)', 'each token on its own');
        back += residual(xr, xP, y0 + (att ? 57 : 63));
        wires += wire(x, xl) + wire(xl + 20, xP);
        s += bar('ln2', { kind: 'ln', id: `ln:ln2:${l}`, site: 'ln2', l }, xl, 'layer norm', 'slate', 'Layer norm 2');
        s += part('mlp', { kind: 'mlp', id: 'mlp:' + l, l }, `MLP: ${d} numbers, ${f.F}, ${d}`, box(m0 - 3, ry - 5, m1 - m0 + 6, nr * rh + 10, 'gf-hit', 6) + rows.map((k, r) => {
          if (k < 0) return '';
          const yy = Y(r); let c = '', mx = 1e-9; const v = [];
          for (let q = 0; q < G; q++) { let t = 0; for (let u = 0; u < gs; u++) t += Math.max(0, Lr.act[k * f.F + q * gs + u]); v.push(t / gs); mx = Math.max(mx, t / gs); }
          v.forEach((t, q) => { c += `<rect x="${n1(xa + q * hw / G)}" y="${n1(yy - th / 2)}" width="${n1(hw / G + 0.3)}" height="${n1(th)}" class="gf-act" style="fill-opacity:${(0.06 + 0.8 * t / mx).toFixed(2)}"/>`; });
          return path(`M${n1(m0)} ${n1(yy - 3)}C${n1((m0 + xa) / 2)} ${n1(yy - 3)} ${n1((m0 + xa) / 2)} ${n1(yy - th / 2)} ${n1(xa)} ${n1(yy - th / 2)}V${n1(yy + th / 2)}C${n1((m0 + xa) / 2)} ${n1(yy + th / 2)} ${n1((m0 + xa) / 2)} ${n1(yy + 3)} ${n1(m0)} ${n1(yy + 3)}Z`, 'gf-fan')
            + path(`M${n1(m1)} ${n1(yy - 3)}C${n1((m1 + xa + hw) / 2)} ${n1(yy - 3)} ${n1((m1 + xa + hw) / 2)} ${n1(yy - th / 2)} ${n1(xa + hw)} ${n1(yy - th / 2)}V${n1(yy + th / 2)}C${n1((m1 + xa + hw) / 2)} ${n1(yy + th / 2)} ${n1((m1 + xa + hw) / 2)} ${n1(yy + 3)} ${n1(m1)} ${n1(yy + 3)}Z`, 'gf-fan')
            + box(xa, yy - th / 2, hw, th, 'gf-bg', 3) + c + box(xa, yy - th / 2, hw, th, 'gf-mf' + (r === fr ? ' f' : ''), 3);
        }).join('') + T(m0, ry - 11, d, 'gf-c', 'middle') + T(xa + hw / 2, ry - 11, f.F, 'gf-c', 'middle') + T(m1, ry - 11, d, 'gf-c', 'middle'));
        s += plus('add2', { kind: 'res', id: `res:${l}:mlp`, l, part: 'mlp' }, xP, 'Add the MLP output to the vector');
        wires += wire(xP, xEnd + (has(4) ? 14 : 0)); x = xEnd + (has(4) ? 14 : 0);
      }

      if (has(4)) {
        if (nA) s += T(x + wA / 2 + (nA > 1 ? 0 : 4), y0 + 34, nA > 1 ? `${nA} more` : 'last', 'gf-c', 'middle') + T(x + wA / 2 + (nA > 1 ? 0 : 4), y0 + 49, nA > 1 ? 'blocks' : 'block', 'gf-c', 'middle');
        for (let k = l + 1; k < NL; k++) s += slim(k);
        const xl = x + 8, xf = xl + 24, xb = xf + (big ? 38 : 24), lx = xb + 26, wl = big ? 80 : phone ? 66 : 72, xw = lx + wl, right = W - 6, N = 11, yt = y0 + 62, lh = (yb - 24 - yt) / N, bx = xw + 6, bw = right - bx - 46, yf = fr >= 0 ? Y(fr) : Y(nr - 1);
        s += title(phone ? lx - 26 : lx, 4, 'Next token', phone ? '' : big ? `a chance for each of the ${V} tokens` : `chances of ${V} tokens`);
        wires += wire(x, xl);
        s += bar('lnf', { kind: 'ln', id: 'ln:lnf', site: 'lnf', l: -1 }, xl, 'final layer norm', 'slate', 'Final layer norm');
        // only the vector of the selected token makes the prediction
        const yA = yt - 2, yB = yt + N * lh + 2;
        back += path(`M${n1(xl + 20)} ${n1(yf - 4)}C${n1((xf + xb) / 2)} ${n1(yf - 4)} ${n1((xf + xb) / 2)} ${n1(yA)} ${n1(xb)} ${n1(yA)}V${n1(yB)}C${n1((xf + xb) / 2)} ${n1(yB)} ${n1((xf + xb) / 2)} ${n1(yf + 4)} ${n1(xl + 20)} ${n1(yf + 4)}Z`, 'gf-out');
        s += part('logits', { kind: 'logit', id: 'logit:top', top: true }, `Scores of all ${V} tokens, then softmax`, box(xb, yA, 20, yB - yA, 'gf-bar c-orange', 6) + T(0, 0, big || !one ? `${V} scores, then softmax` : 'scores, then softmax', 'gf-bt c-orange', 'middle', ` transform="translate(${n1(xb + 14)} ${n1((yA + yB) / 2)}) rotate(-90)"`));
        const list = dist.order.slice(0, N), act = o.actual; if (act >= 0 && !list.includes(act)) list[N - 1] = act;
        const top1 = Math.max(dist.probsT[list[0]], dist.final[list[0]], 1e-9);
        list.forEach((id, r) => {
          const yy = yt + (r + 0.5) * lh, kept = dist.kept[id], pf = dist.final[id], pT = dist.probsT[id], w = p => Math.max(1.5, bw * p / top1), hh = Math.min(15, lh - 8);
          const txt = kept ? o.pct(pf) : dist.ban && dist.ban.has(id) ? 'used' : dist.greedy ? 'not top' : 'cut';
          s += part('logit:' + id, { kind: 'logit', id: 'logit:' + id, tok: id }, `${name(id)}, ${txt}`, box(lx, yy - lh / 2 + 1, right - lx + 2, lh - 2, 'gf-hit', 5) + T(xw, yy + 4, esc(cut(name(id), Math.floor((wl - 2) / 6.7))), 'gf-t' + (kept ? '' : ' no') + (id === act ? ' act' : ''), 'end')
            + (kept ? box(bx, yy - hh / 2, w(pf), hh, 'gf-pb', 3) : '') + (!kept || Math.abs(w(pf) - w(pT)) > 1.5 ? box(bx, yy - hh / 2, w(pT), hh, 'gf-pd' + (kept ? '' : ' no'), 3) : '')
            + T(kept && w(Math.max(pf, pT)) > bw * 0.62 && id === act ? right : bx + w(Math.max(pf, pT)) + 5, yy + 4, txt + (id === act ? (big ? ' ◂ actual' : ' ◂') : ''), 'gf-pt' + (kept ? '' : ' no') + (id === act ? ' act' : ''), kept && w(Math.max(pf, pT)) > bw * 0.62 && id === act ? 'end' : ''));
        });
        s += part('kept', { kind: 'concept', id: 'sampling' }, 'Sampling: how the next token is drawn', box(lx, yB + 2, right - lx + 2, 18, 'gf-hit', 5) + T(right, yB + 15, dist.nKept < V ? `${dist.nKept} of ${V} tokens can be drawn` : `all ${V} tokens can be drawn`, 'gf-s', 'end'));
        geo.list = { x: lx };
      }
      out.push(back, wires, s);
      y0 = yb + (li < LINES.length - 1 ? 26 : 0);
    });
    // the loop: the drawn token joins the text
    const H = y0 + 34, yl = y0 + 16, line = geo.lines[0];
    if (one) {
      const mid = o.loop, tw = mid.length * 5.9 + 20;
      out.push(path(`M${n1(W - 90)} ${n1(y0 + 2)}V${n1(yl - 6)}q0 6 -6 6H${n1(40)}q-6 0 -6 -6V${n1(line.ry + nr * line.rh + (after ? 22 : 10))}`, 'gf-loop') + path(`M30 ${n1(line.ry + nr * line.rh + (after ? 28 : 16))}l4 -7l4 7`, 'gf-loop') + box(W / 2 - tw / 2, yl - 9, tw, 18, 'gf-bg0', 4) + T(W / 2, yl + 4, esc(mid), 'gf-c', 'middle'));
    } else out.push(T(4, yl + 4, esc(phone ? o.loopS : o.loop), 'gf-c'));
    return { svg: `<svg class="gf" width="${W}" height="${n1(H)}" viewBox="0 0 ${W} ${n1(H)}" role="group" aria-label="The model from the text to the next token, one row per token">${out.join('')}</svg>`, parts, geo, H };
  }
  window.GPTFlow = { draw, rowsOf };
})();
