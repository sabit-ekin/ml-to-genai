/* The tutorial of the lab “Inside a GPT”: the content only (tutorial.js lays it out). Every lesson follows the same prompt
   and the same token, the last one (“ model”), because the lab opens with the last token selected. Every number comes from
   gpt-algo.js run on the lab's own weights (gpt-weights.js) with the settings the “Show it in the lab” buttons open. */
(function () {
  'use strict';
  const A = window.PGA.gpt, M = window.PGM, K = PG.tut, { f, par, rd, same, N, W, tok } = K, esc = PG.esc, once = K.memo();
  const PRE = 4, PROMPT = 'Overfitting means that the model', SEED = 18;   // PRE: the number of this prompt in the lab's menu
  const LAB = { temperature: 0.8, topK: 40, topP: 0.95 };                  // the lab's default sampling settings
  const GREEDY = Object.assign({}, LAB, { temperature: 0 });
  const CUT = { temperature: 0.8, topK: 5, topP: 0.9 };                    // the settings of the lesson on sampling
  const NG = 12;                                                           // tokens written for the texts on the page

  // the weights: the same file, and the same promise, as loadWeights in gpt.js, so it is fetched once
  function ready() {
    if (window.PG_GPT_WEIGHTS) return Promise.resolve();
    if (!window.PG_GPT_LOADING) window.PG_GPT_LOADING = new Promise((res, rej) => {
      const s = document.createElement('script'); s.src = 'js/play/gpt-weights.js?v=' + (window.SITE_VERSION || '');
      s.onload = () => (window.PG_GPT_WEIGHTS ? res(window.PG_GPT_WEIGHTS) : rej(new Error('no weights')));
      s.onerror = () => { window.PG_GPT_LOADING = null; s.remove(); rej(new Error('weights failed to load')); };
      document.head.appendChild(s);
    });
    return window.PG_GPT_LOADING;
  }

  /* ---------- the runs ---------- */
  const model = () => once('model', () => A.load(window.PG_GPT_WEIGHTS));
  const ids = () => once('ids', () => model().tokenizer.encode(PROMPT));
  const pass = () => once('pass', () => A.forward(model(), ids()));
  const last = () => ids().length - 1;                                     // the position of “ model”
  const logits = () => once('logits', () => A.logitsAt(pass(), last()));
  const dist = o => once('dist' + JSON.stringify(o), () => A.distribution(logits(), o));
  // text written token by token as in the lab: the last 64 tokens go in, one token is drawn with the seeded generator
  const gens = {};
  function write(o, n) {
    const g = gens[JSON.stringify(o)] || (gens[JSON.stringify(o)] = { ids: ids().slice(), r: M.rng(SEED) }), m = model();
    while (g.ids.length < ids().length + n) { const w = A.windowIds(g.ids, m.cfg.T), q = A.forward(m, w); g.ids.push(A.sample(A.distribution(A.logitsAt(q, q.n - 1), o), g.r)); }
    return g.ids.slice(ids().length, ids().length + n);
  }
  const row = (X, i, d) => Array.from(X.subarray(i * d, (i + 1) * d));
  const lens = () => once('lens', () => A.lens(model(), pass(), last(), { target: dist(LAB).order[0], top: 3 }));
  const lead = () => once('lead', () => A.attribution(model(), pass(), last(), dist(LAB).order[0]));
  const stats = () => once('stats', () => A.headStats(pass()));

  /* ---------- text ---------- */
  const show = id => model().tokenizer.strs[id].replace(/ /g, '·');        // as in the lab, a dot marks a space
  const T_ = id => N(esc(show(id)));
  const bar = id => (/^\W$/.test(show(id)) ? `“ ${show(id)} ”` : show(id));   // on a picture a lone mark such as ' needs quotes to be seen
  const text = list => esc(model().tokenizer.decode(list));
  const pct = p => (p >= 0.9995 ? '100' : p >= 0.1 ? (100 * p).toFixed(1) : (100 * p).toFixed(2)) + '%';   // as in the lab
  const int = n => n.toLocaleString('en-US');
  const sum = L => L.reduce((s, v) => s + v, 0);

  /* ---------- drawing ---------- */
  const label = (ctx, C, s, x, y, o) => PG.text(ctx, s, x, y, Object.assign({ C, size: 11 }, o));
  // numbers as small colored cells, orange positive and blue negative, as in the lab
  function strip(ctx, C, x, y, w, h, v, rows, max) {
    const n = Math.ceil(v.length / rows), cw = w / n, ch = h / rows, mx = max || Math.max(...v.map(Math.abs), 1e-9);
    v.forEach((t, k) => { ctx.fillStyle = PG.mix(C.surface, t >= 0 ? C.orange : C.blue, Math.pow(Math.min(1, Math.abs(t) / mx), 0.7)); ctx.fillRect(x + (k % n) * cw, y + Math.floor(k / n) * ch, cw + 0.4, ch + 0.4); });
    ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(x, y, w, h);
  }
  // named strips, one below the other: [[name, numbers], …], all on one scale unless own is set
  const strips = (list, rows, o) => (ctx, w, h, C) => {
    o = o || {}; const rh = (h - 12) / list.length, mx = o.own ? 0 : Math.max(...list.flatMap(q => q[1].map(Math.abs)));
    list.forEach(([name, v], i) => { const y = 6 + i * rh; label(ctx, C, name, 9, y + 9, { bold: true, size: 11.5 }); strip(ctx, C, 9, y + 19, w - 18, rh - 26, v, rows, mx); });
  };
  const HEAD = C => [C.blue, C.orange, C.teal, C.purple];                  // the colors of the four heads in the lab
  // the attention of one head: every row is a token, gray cells are later tokens it cannot see
  function heat(ctx, C, x, y, s, a, n, col, on) {
    const cs = s / n;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { ctx.fillStyle = j > i ? C.sunk : PG.mix(C.surface, col, Math.pow(a[i * n + j], 0.6)); ctx.fillRect(x + j * cs, y + i * cs, cs + 0.3, cs + 0.3); }
    ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(x, y, s, s);
    if (on != null) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.strokeRect(x, y + on * cs, (on + 1) * cs, cs); }
    return cs;
  }
  // the numbers from 0 to 1, shared among the kept tokens, and the random number that picks one
  const wheel = (D, u) => (ctx, w, h, C) => {
    const y0 = 12, H = h - 24, x = 78, bw = 34, kept = D.order.filter(id => D.kept[id]); let c = 0, small = 0;
    kept.forEach((id, i) => {
      const a = y0 + c * H, b = y0 + (c + D.final[id]) * H, hit = u >= c && u < c + D.final[id];
      ctx.fillStyle = PG.rgba(C.orange, hit ? 0.95 : i % 2 ? 0.2 : 0.38); ctx.fillRect(x, a, bw, b - a);
      if (b - a >= 13) label(ctx, C, `${show(id)} ${pct(D.final[id])}`, x + bw + 7, (a + b) / 2, { mono: true, size: 12, bold: hit }); else if (!small) small = [a, kept.length - i];
      c += D.final[id];
    });
    if (small && y0 + H - small[0] > 13) label(ctx, C, `${small[1]} more`, x + bw + 7, (small[0] + y0 + H) / 2, { color: C.ink2, size: 11.5 });
    ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.2; ctx.strokeRect(x, y0, bw, H);
    label(ctx, C, '0', x - 7, y0 + 3, { align: 'right' }); label(ctx, C, '1', x - 7, y0 + H - 3, { align: 'right' });
    const y = y0 + u * H; PG.arrow(ctx, 50, y, x - 2, y, { color: C.ink, lw: 2.4 }); label(ctx, C, f(u, 3), 46, y, { align: 'right', bold: true, mono: true, size: 12 });
  };

  /* ---------- the lessons, step by step ---------- */
  const STEPS = {
    start() {
      const m = model(), I = ids(), D = dist(LAB), u = M.rng(SEED)(), o = D.order, G = write(LAB, NG), c1 = D.final[o[0]], c2 = c1 + D.final[o[1]];
      const chips = (list, from) => list.map((id, k) => tok(show(id), k >= from ? 'orange' : 'blue', k >= from)).join('');
      return { ok: G[0] === o[1] && u > c1 && u < c2 && same(rd(c1, 3) + rd(D.final[o[1]], 3), c2, 3),
        loop: { from: 2, to: 4, ask: 'Do you want more text?', back: 'Yes: do steps 2 to 4 again', on: '' }, list: [
          { t: 'Read', d: 'The text is cut into tokens: words, pieces of words, or marks.', draw: `<p>${esc(PROMPT)}</p><p>↓</p><p>${chips(I, I.length)}</p><p>The dot marks a space.</p>`, tex: 't_0,\\ t_1,\\ \\dots,\\ t_{n-1}',
            n: [`${PROMPT.split(' ').length} words become ${N(`n = ${I.length}`)} tokens.`, `Follow the last one, ${T_(I[last()])}, in all lessons.`] },
          { t: 'Predict', d: 'The model gives every token it knows a probability of coming next.', alt: 'Bars: the five most likely next tokens', tex: 'P(t_n\\mid t_0,\\dots,t_{n-1})',
            draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, o.slice(0, 5).map((id, i) => ({ name: bar(id), v: D.final[id], text: pct(D.final[id]), color: C.orange, on: i < 2 })), { name: 54, num: 48 }),
            n: [`It knows ${m.cfg.V} tokens. ${T_(o[0])} gets ${N(pct(c1))} and ${T_(o[1])} ${N(pct(D.final[o[1]]))}, with the sampling settings of the lab.`] },
          { t: 'Draw', d: 'A random number picks one token. Likely ones win more often.', alt: 'The random number lands in the part of the second token', tex: '0\\le u<1', draw: wheel(D, u),
            n: [`${T_(o[0])} owns the numbers from 0 to ${N(f(c1, 3))}, ${T_(o[1])} the next ones up to ${N(f(c2, 3))}.`, `The random number is ${N(f(u, 3))}, so ${T_(G[0])} is drawn.`] },
          { t: 'Add', d: 'The new token joins the text, and the longer text goes in again.', draw: `<p>${chips(I.concat(G.slice(0, 3)), I.length)}</p><p>After three rounds. New tokens are orange.</p>`, rule: 'old text + new token = next input',
            n: [`After the first round, ${I.length + 1} tokens go in. After ${NG} rounds:`, `“${text(I)}<b>${text(G)}</b>”`] }] };
    },
    tokens() {
      const m = model(), tk = m.tokenizer, F_ = pass(), I = ids(), i = last(), id = I[i], d = m.cfg.d, str = tk.strs[id], tr = tk.encodeChunk(str, true).steps, words = tk.chunks(PROMPT), first = tk.encodeChunk(words[0]);
      const e = row(F_.E, i, d), p = row(F_.P, i, d), x = row(F_.x0, i, d), dims = e.map((_, k) => k).filter(k => same(rd(e[k], 2) + rd(p[k], 2), x[k], 2)).slice(0, 4), k0 = dims[0];
      const near = [-3, -2, -1, 0, 1, 2, 3].map(q => id + q), E = near.map(t => Array.from(m.tok.subarray(t * d, t * d + 8))), dot = s => s.replace(/ /g, '·');
      return { ok: dims.length === 4, list: [
        { t: 'Cut', d: 'Cut the text into words, each with the space before it. Then cut the word into characters.', draw: `<p>${words.map(s => tok(dot(s), 'blue', s === str)).join('')}</p><p>The last word, in characters:</p><p>${Array.from(str).map(c => tok(dot(c), 'teal')).join('')}</p>`, rule: 'text → words → characters',
          n: [`The word “model” with its space is ${str.length} characters. The dot marks the space.`] },
        { t: 'Merge', d: 'Glue pairs that were frequent in the training text, in the order they were learned.', draw: tr.map(s => `<div>${s.ids.map(t => tok(show(t), 'teal', s.rank >= 0 && t === 1 + tk.nBase + s.rank)).join('')}</div>`).join(''), rule: 'the earliest learned pair goes first',
          n: [`After ${tr.length - 1} merges it is one token. The last merge was number ${tr[tr.length - 1].rank + 1} of ${tk.merges.length}.`, `“${words[0]}” is rarer. It stops at ${first.length} pieces: ${first.map(T_).join(' ')}.`] },
        { t: 'Look up', d: 'Every token has a number and its own row in a big learned table.', alt: 'A part of the token table with the row of the followed token outlined', tex: `\\mathbf e_{${id}}=\\text{row }${id}\\text{ of }E`,
          draw: (ctx, w, h, C) => { K.heat(ctx, w, h, C, E, { rows: near.map(show), pl: 66, h: h - 34, color: C.orange, neg: C.blue, square: false }); const ch = (h - 34 - 8) / 7; ctx.strokeStyle = C.ink; ctx.lineWidth = 2.6; ctx.strokeRect(66, 4 + 3 * ch, w - 71, ch - 1); label(ctx, C, `rows ${near[0]} to ${near[6]}, first 8 of ${d} columns`, w / 2, h - 16, { align: 'center', color: C.ink2 }); },
          n: [`${T_(id)} is token ${id}. The table has ${m.cfg.V} rows, one per token.`, `Its row holds ${d} numbers, a vector called the <b>token embedding</b>.`] },
        { t: 'Add the place', d: 'A second table has one row per position. Add the two rows.', alt: 'Four numbers of the token row plus the position row give the sum', tex: `\\mathbf x^{(0)}_{${i}}=\\mathbf e_{${id}}+\\mathbf p_{${i}}`,
          draw: (ctx, w, h, C) => { const q = K.heat(ctx, w, h, C, [e, p, x].map(v => dims.map(k => v[k])), { rows: ['token', '+ place', '= sum'], cols: dims.map(k => `no. ${k}`), pl: 52, num: 2, max: 1.9 * Math.max(...dims.flatMap(k => [e[k], p[k], x[k]].map(Math.abs))), color: C.orange, neg: C.blue, y: Math.max(0, (h - 24 - 3 * (w - 56) / 4) / 2) }); return q; },
          n: [`${T_(id)} is at position ${i}, counted from 0. The picture shows four of the ${d} numbers.`, `Number ${k0} of the vector: ${W(`${par(e[k0])} + ${par(p[k0])} = ${f(x[k0])}`)}`, `The length of the sum is ${N(f(A.norm(x)))}.`] }] };
    },
    attention() {
      const F_ = pass(), I = ids(), i = last(), n = I.length, l = 0, h = 1, e0 = A.explainCell(F_, l, h, i, 0), al = e0.alphas, ord = al.map((_, j) => j).sort((a, b) => al[b] - al[a]), j = ord[0], c = A.explainCell(F_, l, h, i, j), s = c.scores, Z = sum(s.map(Math.exp)), top = ord.slice(0, 3), dk = c.dk;
      const V = c.values, rest = V[0].map((_, k) => sum(V.map((v, t) => (top.includes(t) ? 0 : al[t] * v[k])))), good = k => same(sum(top.map(t => rd(al[t], 2) * rd(V[t][k], 2))) + rd(rest[k], 2), c.out[k], 2);
      const k = K.pickBest(dk, good, q => -Math.abs(c.out[q])), B = A.explainBlock(model(), F_, l, i), att = F_.layers[l].att;
      return { ok: k >= 0 && same(rd(c.dot, 3) / Math.sqrt(dk), s[j], 4) && same(Math.exp(rd(s[j], 4)) / rd(Z, 2), al[j], 3) && same(100 * Math.exp(rd(s[j], 4)) / rd(Z, 2), 100 * al[j], 1), j, k, list: [
        { t: 'Prepare', d: 'Every token makes three vectors: a query, a key and a value.', alt: 'Three strips of 32 numbers', tex: '\\begin{gathered}\\mathbf q=W_Q\\,\\mathbf y,\\ \\ \\mathbf k=W_K\\,\\mathbf y\\\\ \\mathbf v=W_V\\,\\mathbf y\\end{gathered}',
          draw: strips([[`query of ${show(I[i])}`, c.q], [`key of ${show(I[j])}`, c.k], [`value of ${show(I[j])}`, c.v]], 2, { own: true }),
          n: [`${dk} numbers each. <b>Query:</b> what ${T_(I[i])} looks for. <b>Key:</b> what ${T_(I[j])} offers. <b>Value:</b> what it hands over.`, 'Each new number is a weighted sum of all numbers of <b>y</b>, plus a learned bias (left out of the formula).'] },
        { t: 'Score', d: 'Compare the query with the token’s own key and all earlier keys.', alt: 'Bars: the score of every token', tex: 's_{ij}=\\frac{\\mathbf q_i\\cdot\\mathbf k_j}{\\sqrt{d_k}},\\ j\\le i',
          draw: (ctx, w, hh, C) => { const nm = 52, rh = (hh - 12) / n, lo = Math.min(...s), hi = Math.max(...s), X = v => nm + 28 + (v - lo) / (hi - lo) * (w - nm - 64); s.forEach((v, t) => { const y = 6 + (t + 0.5) * rh, a = X(Math.min(0, v)), b = X(Math.max(0, v)); label(ctx, C, show(I[t]), nm - 4, y, { mono: true, align: 'right', bold: t === j }); ctx.fillStyle = PG.rgba(v < 0 ? C.blue : C.orange, t === j ? 1 : 0.5); ctx.fillRect(a, y - rh * 0.32, Math.max(1, b - a), rh * 0.64); if (t === j) label(ctx, C, f(v), b + 4, y, { mono: true, bold: true }); }); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(X(0), 4); ctx.lineTo(X(0), hh - 4); ctx.stroke(); },
          n: [`Multiply query and key number by number and add: ${N(f(c.dot, 3))}.`, W(`${f(c.dot, 3)} / √${dk} = ${f(s[j], 4)}`)] },
        { t: 'Weigh', d: 'Softmax turns a row of scores into shares that add up to 1.', alt: 'The attention table of this head, later tokens gray', tex: '\\alpha_{ij}=\\frac{e^{s_{ij}}}{\\sum_{l\\le i}e^{s_{il}}}',
          draw: (ctx, w, hh, C) => { const nm = 50, sz = Math.min(w - nm - 8, hh - 30), cs = heat(ctx, C, nm, 7, sz, att[h], n, C.orange, i); I.forEach((t, q) => label(ctx, C, show(t), nm - 4, 7 + (q + 0.5) * cs, { mono: true, align: 'right', bold: q === i })); label(ctx, C, 'gray: hidden', nm + sz / 2, 7 + sz + 11, { align: 'center', color: C.ink2 }); },
          n: [`Outlined row, ${T_(I[j])}: ${W(`e^${f(s[j], 4)} / ${f(Z)} = ${f(al[j], 3)}`)}, or ${pct(al[j])}.`, `e ≈ 2.718, and ${N(f(Z))} is the sum of e^score over the whole row.`, 'Gray: the <b>causal mask</b>. Later tokens get weight 0.'] },
        { t: 'Mix', d: 'Add up the values, each times its share.', alt: 'The weighted values and their sum', tex: '\\mathbf o_i=\\sum_{j\\le i}\\alpha_{ij}\\,\\mathbf v_j',
          draw: strips(top.map(t => [`${f(al[t])} × ${show(I[t])}`, V[t].map(v => v * al[t])]).concat([[`${n - 3} others`, rest], ['sum', c.out]]), 1),
          n: [`Number ${k} of the sum:`, W(top.map(t => `${f(al[t])}·${par(V[t][k])}`).join(' + ') + ` + ${par(rest[k])} = ${f(c.out[k])}`), `${N(par(rest[k]))} is the other ${n - 3} tokens together. Most comes from ${T_(I[j])}.`] },
        { t: 'Join heads', d: 'Four heads do this side by side, each in its own way.', alt: 'The attention tables of the four heads of block 1', tex: '\\mathbf a_i=W_O\\,[\\mathbf o^{(1)};\\dots;\\mathbf o^{(4)}]',
          draw: (ctx, w, hh, C) => { const sz = Math.min((w - 24) / 2, (hh - 48) / 2), x0 = (w - 2 * sz - 8) / 2; att.forEach((a, q) => { const x = x0 + (q % 2) * (sz + 8), y = 21 + Math.floor(q / 2) * (sz + 22); label(ctx, C, `head ${q + 1}`, x, y - 8, { bold: q === h }); heat(ctx, C, x, y, sz, a, n, HEAD(C)[q], i); }); },
          n: [`Heads 1 to ${B.heads.length}, in order, look most at ${B.heads.map(q => `${T_(I[q.top])} (${pct(q.w)})`).join(', ')}.`, `${B.heads.length} × ${dk} = ${B.heads.length * dk} numbers, mixed by ${N('W<sub>O</sub>')}. Length: ${N(f(B.attOut))}.`] }] };
    },
    block() {
      const m = model(), F_ = pass(), i = last(), d = m.cfg.d, L = F_.layers[0], B = A.explainBlock(m, F_, 0, i), ln = A.explainLN(F_, 'ln1', 0, i), sd = B.ln1.sigma, a = row(L.attOut, i, d), mid = row(L.xMid, i, d), u = row(L.mlpOut, i, d), out = row(L.xout, i, d), x = ln.x, g = m.layers[0].ln1g, b = m.layers[0].ln1b;
      const good = k => same(rd(g[k], 3) * rd(ln.xhat[k], 2) + rd(b[k], 3), ln.y[k], 2) &&same((rd(x[k], 3) - rd(ln.mu, 3)) / rd(sd, 3), ln.xhat[k], 2) && same(rd(x[k], 2) + rd(a[k], 2), mid[k], 2) && same(rd(mid[k], 2) + rd(u[k], 2), out[k], 2);
      const k = K.pickBest(d, good, q => -Math.min(Math.abs(x[q]), Math.abs(a[q]), Math.abs(u[q]))), P = A.explainMLP(m, F_, 0, i, 1), best = P.top[0], len = [A.norm(x)].concat(F_.layers.map(q => A.norm(q.xout.subarray(i * d, (i + 1) * d))));
      return { ok: k >= 0, k, len, loop: { from: 1, to: 3, ask: `Was this block ${m.cfg.L}, the last one?`, back: 'No: do steps 1 to 3 in the next block', on: 'yes' }, list: [
        { t: 'Normalize', d: 'Bring the numbers of the vector to a standard size. Then adjust them.', alt: 'The 128 numbers before and at standard size', tex: '\\begin{gathered}\\hat x_k=\\frac{x_k-\\mu}{\\sigma}\\\\ y_k=g_k\\,\\hat x_k+b_k\\end{gathered}',
          draw: (ctx, w, h, C) => { const top = Math.max(...ln.xhat.map(Math.abs)); [['before', x, C.slate], ['standard size', ln.xhat, C.green]].forEach(([s, v, col], r) => { const y = h * (r ? 0.68 : 0.22), bw = (w - 20) / d; v.forEach((t, q) => { ctx.fillStyle = q === k ? C.ink : col; const hh = t / top * h * 0.22; ctx.fillRect(10 + q * bw, Math.min(y, y - hh), Math.max(1, bw - 0.4) * (q === k ? 1.6 : 1), Math.max(0.6, Math.abs(hh))); }); ctx.strokeStyle = C.ink2; ctx.lineWidth = 0.8; ctx.beginPath(); ctx.moveTo(8, y); ctx.lineTo(w - 8, y); ctx.stroke(); label(ctx, C, s, 10, r ? h * 0.42 : 14, { bold: true, size: 12 }); }); label(ctx, C, `${d} bars, one per number`, w / 2, h - 11, { align: 'center', color: C.ink2 }); },
          n: [`Follow number ${k} (the thick bar): ${W(`(${f(x[k], 3)} − ${par(ln.mu, 3)}) / ${f(sd, 3)} = ${f(ln.xhat[k])}`)}`, `Adjusted: ${W(`${f(g[k], 3)}·${par(ln.xhat[k])} + ${par(b[k], 3)} = ${f(ln.y[k])}`)}`, 'Attention reads this adjusted copy. The vector itself stays as it was.'] },
        { t: 'Attend, then add', d: 'Attention collects information from this token and earlier ones. Its answer is added.', alt: 'The vector, the attention output and their sum', tex: "\\mathbf x'=\\mathbf x+\\text{Attn}(\\text{LN}_1(\\mathbf x))",
          draw: strips([['x', x], ['+ attention', a], ['= x′', mid]], 4),
          n: [`Number ${k}: ${W(`${f(x[k])} + ${par(a[k])} = ${f(mid[k])}`)}`, `The length of the vector goes from ${N(f(B.xin))} to ${N(f(B.xMid))}.`] },
        { t: 'Think, then add', d: 'Normalize again. A small network works on this token alone, and its answer is added.', alt: 'The GELU curve with the 512 hidden units as dots', tex: "\\mathbf x''=\\mathbf x'+\\text{MLP}(\\text{LN}_2(\\mathbf x'))",
          draw: (ctx, w, h, C) => { const lo = Math.floor(Math.min(...P.pre)), hi = Math.ceil(Math.max(...P.pre)), v = K.axes(ctx, w, h, C, { x0: lo, x1: hi, y0: -0.5, y1: hi }, { x: 'into the unit', y: 'out of the unit', xt: [[0, '0'], [hi, String(hi)]], yt: [[0, '0'], [hi, String(hi)]] }); K.seg(ctx, v, [lo, 0], [hi, 0], C.line, 1); K.curve(ctx, v, A.gelu, C.teal, 2.4); P.pre.forEach((z, q) => { ctx.beginPath(); ctx.arc(v.X(z), v.Y(P.act[q]), 2.4, 0, 7); ctx.fillStyle = PG.rgba(C.orange, 0.5); ctx.fill(); }); K.ring(ctx, v, [best.pre, best.act], C, 6); },
          n: [`${d} numbers become ${m.cfg.F} units and then ${d} again. Each unit takes a weighted sum of all ${d}, and the curve bends it. Only ${P.active} units come out above 0. Ringed: ${N(f(best.pre))} in, ${N(f(best.act))} out.`, `Number ${k}: ${W(`${f(mid[k])} + ${par(u[k])} = ${f(out[k])}`)}`] },
        { t: 'Done', d: 'The vector that comes out holds everything that was added on the way.', alt: 'Bars: the length of the vector after every block', tex: '\\mathbf x^{(4)}=\\mathbf x^{(0)}+\\sum_{\\ell=1}^{4}(\\text{Attn}_\\ell+\\text{MLP}_\\ell)',
          draw: (ctx, w, h, C) => { const bw = (w - 20) / len.length, mx = Math.max(...len); len.forEach((v, q) => { const x0 = 10 + q * bw, bh = (h - 78) * v / mx; ctx.fillStyle = PG.rgba(C.slate, q ? 0.75 : 0.4); ctx.fillRect(x0 + 4, h - 40 - bh, bw - 8, bh); label(ctx, C, f(v, 1), x0 + bw / 2, h - 50 - bh, { align: 'center', mono: true, bold: true, size: 12 }); label(ctx, C, q ? String(q) : 'start', x0 + bw / 2, h - 29, { align: 'center' }); }); label(ctx, C, 'after block', w / 2, h - 12, { align: 'center', color: C.ink2 }); label(ctx, C, 'length of the vector', 10, 13, { color: C.ink2 }); },
          n: [`Its length grows from ${N(f(len[0]))} to ${N(f(len[len.length - 1]))}.`, 'In the picture of the lab it is the gray band on the left. The band gets wider where the vector gets longer.'] }] };
    },
    sampling() {
      const m = model(), z = logits(), D = dist(CUT), o = D.order, w0 = o[0], t = CUT.temperature, Z = sum(z.map(v => Math.exp(v / t))), top = Math.exp(rd(z[w0], 2) / t), u = M.rng(SEED)(), kept = o.filter(q => D.kept[q]), five = o.slice(0, CUT.topK), mass = sum(five.map(q => D.probsT[q])), cum = five.map((_, r) => sum(five.slice(0, r + 1).map(q => D.probsT[q])) / mass), r = D.pCut;
      const TS = [0.5, 0.8, 1.5].map(q => [q, dist({ temperature: q, topK: 0, topP: 1 })]);
      return { ok: same(rd(top, 1) / rd(Z, 1), D.probsT[w0], 2) && same(rd(D.probsT[w0], 4) / rd(D.massKept, 4), D.final[w0], 3) && cum[r - 1] < CUT.topP && cum[r] >= CUT.topP && u < D.final[w0], list: [
        { t: 'Score', d: 'Compare the finished vector with the row of every token in the table.', alt: 'Bars: the five highest scores', tex: 'z_w=\\text{LN}_f(\\mathbf x^{(4)}_{n-1})\\cdot\\mathbf e_w',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, five.map((q, a) => ({ name: bar(q), v: z[q], text: f(z[q]), color: C.purple, on: !a })), { name: 54, num: 40 }),
          n: [`${m.cfg.V} scores, called <b>logits</b>. ${T_(w0)} has the highest: ${N(f(z[w0]))}.`] },
        { t: 'Heat', d: 'Divide by the temperature T. Softmax makes probabilities.', alt: 'The probabilities of the same five tokens at three temperatures', tex: 'p_w=\\frac{e^{z_w/T}}{\\sum_{v}e^{z_v/T}}',
          draw: (ctx, w, h, C) => TS.forEach(([q, X], a) => { const rh = (h - 10) / 3, y = 5 + a * rh, base = y + rh - 6, mx = TS[0][1].final[w0], bw = (w * 0.56) / 5; label(ctx, C, `T = ${q}`, 9, y + rh / 2 - 6, { bold: true, size: 12.5 }); label(ctx, C, `${show(w0)} ${pct(X.final[w0])}`, 9, y + rh / 2 + 11, { mono: true }); five.forEach((id, b) => { const hh = (rh - 14) * X.final[id] / mx; ctx.fillStyle = PG.rgba(C.orange, b ? 0.45 : 0.95); ctx.fillRect(w * 0.41 + b * bw, base - hh, bw - 4, Math.max(1.5, hh)); }); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(w * 0.41 - 3, base); ctx.lineTo(w - 8, base); ctx.stroke(); }),
          n: [`T = ${t} for ${T_(w0)}: ${W(`e^(${f(z[w0])} / ${t}) = ${f(top, 1)}`)}. All ${m.cfg.V} add up to ${N(f(Z, 1))}.`, W(`${f(top, 1)} / ${f(Z, 1)} = ${f(D.probsT[w0])}`), `This is before any cut. The ${N(pct(dist(LAB).final[w0]))} of lesson 1 is after the lab’s cuts.`, 'At T = 0 nothing is divided: the highest score wins.'] },
        { t: 'Cut', d: 'Top-k and top-p remove the unlikely tokens.', alt: 'Bars: four tokens are kept, the others are cut', tex: '\\begin{gathered}\\text{keep the }k\\text{ likeliest,}\\\\ \\text{then a total of }p\\end{gathered}',
          draw: (ctx, w, h, C) => { const L = o.slice(0, 7), rh = (h - 12) / 7, mx = D.probsT[w0]; L.forEach((q, a) => { const y = 6 + (a + 0.5) * rh, bw = (w - 160) * D.probsT[q] / mx; label(ctx, C, bar(q), 52, y, { mono: true, size: 12, align: 'right', color: D.kept[q] ? C.ink : C.ink2 }); if (D.kept[q]) { ctx.fillStyle = C.orange; ctx.fillRect(58, y - rh * 0.3, bw, rh * 0.6); } else { ctx.setLineDash([3, 2]); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.2; ctx.strokeRect(58, y - rh * 0.3, bw, rh * 0.6); ctx.setLineDash([]); } label(ctx, C, D.kept[q] ? pct(D.probsT[q]) : D.keepK[q] ? 'cut by top-p' : 'cut by top-k', 64 + bw, y, { mono: D.kept[q], color: D.kept[q] ? C.ink : C.ink2 }); }); },
          n: [`<b>k = ${CUT.topK}</b> keeps five. Rescaled to add up to 1, the first ${r} hold ${N(f(cum[r - 1]))}, the first ${r + 1} hold ${N(f(cum[r]))}.`, `<b>p = ${CUT.topP}</b> is reached there, so ${kept.length} tokens stay.`] },
        { t: 'Draw', d: 'Rescale the rest, then let a random number choose.', alt: 'The random number lands in the part of the first token', tex: '\\frac{p_w}{\\sum_{v\\ \\text{kept}}p_v}', draw: wheel(D, u),
          n: [`${T_(w0)}: ${W(`${f(D.probsT[w0], 4)} / ${f(D.massKept, 4)} = ${f(D.final[w0], 3)}`)}. Cut tokens get 0.`, `The random number ${N(f(u, 3))} is below that, so ${T_(w0)} is drawn.`, `With the wider settings of lesson 1, the same number drew ${T_(write(LAB, NG)[0])}.`] }] };
    },
    why() {
      const F_ = pass(), i = last(), I = ids(), R = lens(), a = lead(), hs = stats(), n = I.length, best = R.reduce((b, q, r) => (q.target.p > R[b].target.p ? r : b), 0), turn = R.findIndex(q => q.target.rank === 1), end = R[R.length - 1].target.p;
      const name = q => (q.part === 'emb' ? 'start' : `${q.part === 'att' ? 'attention' : 'MLP'} ${q.l + 1}`), tiny = q => (q.part === 'emb' ? 'start' : `${q.part === 'att' ? 'A' : 'M'}${q.l + 1}`), parts = a.parts.map(p => [tiny(p), p.value]).concat([['bias', a.bias]]), nine = sum(a.parts.map(p => p.value));
      const P = hs.map(b => b.map(q => q.prev)), all = P.flatMap((b, l) => b.map((v, h) => [v, l, h])).sort((p, q) => q[0] - p[0]), [pv, pl, ph] = all[0];
      return { ok: same(rd(a.zt, 3) - rd(a.zr, 3), a.gap, 3) && same(rd(nine, 3) + rd(a.bias, 3), a.gap, 3) && same(a.total, a.gap, 9) && nine < 0 && same(sum(a.parts.map(p => rd(p.value, 4))), nine, 3) && same(sum(parts.map(p => rd(p[1], 4))), a.gap, 3), list: [
        { t: 'Stop early', d: 'Apply the output layer after every step, as if the model ended there.', draw: `<table><tr><th>after</th><th>favorite</th><th class="r">probability</th></tr>${R.map((q, r) => `<tr${r === turn ? ' class="on"' : ''}><td>${name(q)}</td><td>${T_(q.top[0].id)}</td><td class="r">${pct(q.top[0].p)}</td></tr>`).join('')}</table>`, tex: '\\text{softmax}\\bigl(\\text{LN}_f(\\mathbf x)\\,E^{\\top}\\bigr)',
          n: [`At first ${T_(I[i])}, its own token, gets almost all of the probability.`, `After ${name(R[turn])} the favorite is ${T_(a.t)}. This view is the <b>logit lens</b>.`, `Here T = 1 and nothing is cut, so ${T_(a.t)} ends at ${N(pct(end))}, not at the ${N(pct(dist(LAB).final[a.t]))} of lesson 1.`] },
        { t: 'Watch it form', d: 'Follow the probability of the final answer.', alt: `The probability of the final answer after every step`, tex: `p(\\text{answer after step }s)`,
          draw: (ctx, w, h, C) => { const mx = R[best].target.p * 1.22, v = K.axes(ctx, w, h, C, { x0: -0.3, x1: R.length - 0.7, y0: 0, y1: mx }, { y: `probability of ${show(a.t)}`, xt: R.map((q, r) => [r, r % 2 ? '' : tiny(q)]), yt: [[0, '0'], [0.1, '10%'], [0.2, '20%']] }); K.line(ctx, v, R.map((q, r) => [r, q.target.p]), C.orange, 2.4); R.forEach((q, r) => K.dots(ctx, v, [[r, q.target.p]], C.orange, { r: 3.6 })); K.ring(ctx, v, [R.length - 1, end], C, 7); },
          n: [`${R[0].target.p < 1e-4 ? `Less than ${N('0.01%')}` : N(pct(R[0].target.p))} at the start, ${N(pct(R[turn].target.p))} after ${name(R[turn])}, ${N(pct(end))} at the end.`, `A: attention, M: MLP (multilayer perceptron), with the block number.`] },
        { t: 'Split the lead', d: 'Why this token and not the runner-up? Every part gets its share.', alt: 'Bars: the share of every part in the lead', tex: 'z_t-z_r=\\text{sum of shares}',
          draw: (ctx, w, h, C) => { const rh = (h - 12) / parts.length, V = parts.map(p => p[1]), lo = Math.min(...V), hi = Math.max(...V), X = q => 94 + (q - lo) / (hi - lo) * (w - 94 - 60); parts.forEach(([s, v], r) => { const y = 6 + (r + 0.5) * rh, x0 = X(Math.min(0, v)), x1 = X(Math.max(0, v)); label(ctx, C, s, 36, y, { align: 'right' }); ctx.fillStyle = v < 0 ? C.rose : C.green; ctx.fillRect(x0, y - rh * 0.32, Math.max(1.5, x1 - x0), rh * 0.64); if (v < 0) label(ctx, C, f(v, 4), x0 - 4, y, { mono: true, align: 'right' }); else label(ctx, C, '+' + f(v, 4), x1 + 4, y, { mono: true }); }); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(X(0), 4); ctx.lineTo(X(0), h - 4); ctx.stroke(); },
          n: [`${T_(a.t)} leads ${T_(a.r)} by ${W(`${f(a.zt, 3)} − ${f(a.zr, 3)} = ${f(a.gap, 3)}`)}.`, `The ${a.parts.length} parts give ${N(f(nine, 3))}. The <b>bias</b> of the final layer norm gives ${N('+' + f(a.bias, 3))}, the same after any text: a built-in taste for ${T_(a.t)}.`] },
        { t: 'Find habits', d: 'Average what each head looks at, over the tokens of the prompt.', alt: 'A table: the share every head gives to the previous token', tex: `\\frac1{${n - 1}}\\sum_{i=1}^{${n - 1}}\\alpha_{i,\\,i-1}`,
          draw: (ctx, w, h, C) => { K.heat(ctx, w, h, C, P, { rows: P.map((_, l) => `block ${l + 1}`), cols: P[0].map((_, q) => `head ${q + 1}`), pl: 52, num: 2, color: C.purple, max: 1.2, on: [[pl, ph]], y: Math.max(0, (h - 24 - (w - 56)) / 2) }); },
          n: [`The share given to the token just before. Head ${ph + 1} of block ${pl + 1} gives it ${N(pct(pv))} on average: a <b>previous-token head</b>.`, 'This is what it does on this prompt. On another text it can differ.'] }] };
    }
  };

  /* ---------- the lessons ---------- */
  const set = more => Object.assign({ pre: PRE }, more);
  const noScale = () => { const c = A.explainCell(pass(), 0, 1, last(), 0), p = A.softmaxRow(c.scores.map(s => s * Math.sqrt(c.dk))); return [Math.max(...c.alphas), Math.max(...p)]; };
  const tile = (o, t, note) => () => { const s = text(write(o, NG)); return `<b>T = ${t}${note}</b><br>“… the model${s}${/\.$/.test(s) ? '' : '…'}”`; };
  const fits = s => { const has = k => s[k] != null && s[k] !== ''; return { tour: 'tokens', block: 'block', lens: 'why', guess: 'start' }[s.mx] || (has('t') || has('k') || has('tp') ? 'sampling' : has('l') || has('h') || has('v') ? 'attention' : 'start'); };
  const T = {
    title: 'A small language model, from zero',
    lead: 'A generative pre-trained transformer (GPT) is the kind of model behind chatbots. The one in this lab is tiny, but it is real, and you can look at every number in it. All lessons follow one prompt.',
    ready,
    // the lab's settings → the lesson that fits them: first the tab, then the sampling settings, then the block and head
    lab: fits,
    lessons: [
      { id: 'start', short: 'Start here', title: 'What a GPT does', color: 'slate',
        def: 'A <b>GPT</b> is a program that reads a text and predicts which piece of text comes next. A piece is called a <b>token</b>. To write, it predicts one token, adds it, and starts again.',
        idea: 'It does not write a whole sentence at once. The same small question is asked again and again: <b>what comes next?</b> Longer answers grow one token at a time.',
        sym: '\\(t_i\\) is the token at position \\(i\\), counted from 0, and \\(n\\) is the number of tokens so far. \\(P(t_n\\mid\\dots)\\) is the probability of the next token, given all tokens before it. \\(u\\) is a random number. The <b>seed</b> decides which random numbers come, so the same seed writes the same text again. The lab has no control for the seed; our examples set it for you.',
        facts: [['Generative', 'it writes new text'], ['Pre-trained', 'its numbers were learned before you open the page, and they do not change here'], ['Transformer', 'the kind of network: attention and small networks, stacked in blocks (lessons 3 and 4)']],
        how: ['<b>Prompt and Run:</b> type a text or pick one. <b>Sample one</b> adds one token, <b>Greedy</b> adds the likeliest, <b>Generate</b> writes 32. <b>Reset</b> goes back to the prompt.', '<b>Pictures:</b> tokens on top, the model on the left, attention and the next-token bars on the right. Click an earlier token to see the guess after it; “actual” marks what really came. New text still joins at the end.', '<b>Inspector:</b> click anything to see its formula with its real numbers. The buttons under Explain open the big ideas.', '<b>Tabs on top:</b> Tour walks through the model, Inside a block opens one block, Why this token explains the answer, and Guess first tests you.'],
        set: set({ seed: SEED }), run: 'Slow', watch: 'The model writes 32 tokens, one at a time. The new ones have a dashed edge, and the bars show what it expects next. Press Reset to go back to the prompt.',
        ask: ['Does it always write the same text?', () => `With the same prompt, settings and seed, yes. With another seed the random numbers change, and one different token early on can change all that follows. If you always take the likeliest token (Greedy), nothing is random. Then it writes “… the model${text(write(GREEDY, NG))}”.`] },

      { id: 'tokens', short: 'Tokens', title: 'From text to numbers: tokens and embeddings', color: 'blue',
        def: 'A <b>token</b> is a piece of text from a fixed list, the <b>vocabulary</b>: a word, a part of a word, or a mark such as a comma. An <b>embedding</b> is the list of numbers that stands for a token inside the model.',
        idea: 'A network can only calculate with numbers. So the text is cut into tokens by <b>byte-pair encoding (BPE)</b>, every token is looked up in a table, and its place in the text is added.',
        sym: '\\(E\\) is the token table and \\(\\mathbf e\\) one row of it. \\(\\mathbf p_i\\) is the row for position \\(i\\) in the second table. \\(\\mathbf x^{(0)}_i\\) is the vector that enters the first block; the 0 says that no block has worked on it yet. The <b>length</b> of a vector is the square root of the sum of its squared numbers. The lab writes it \\(\\lVert\\mathbf x\\rVert\\).',
        facts: () => { const t = model().tokenizer; return [['Vocabulary', `${t.size} tokens: ${t.nBase} single characters, ${t.merges.length} learned merges and one that stands for every unknown character, such as an emoji`], ['Window', `the model sees at most ${model().cfg.T} tokens; older ones are faded in the lab and no longer count`], ['Good at', 'new words: a word it never saw is built from smaller pieces, if it knows the characters', 'g'], ['Struggles with', 'questions about letters: one token hides its spelling', 'b']]; },
        set: set({ mx: 'tour' }), watch: 'Press Step › once: the Inspector shows how the last token was merged from characters. Press it again: token plus position. Replay walks through all stages.',
        ask: ['Why add the position?', () => 'Without it, the same token would enter the first block as the same vector wherever it stands, and it would ask the same question there. With the position added, a token at the start and the same token at the end are different to the model.'] },

      { id: 'attention', short: 'Attention', title: 'Attention: looking back', color: 'purple',
        def: '<b>Attention</b> lets a token collect information from itself and the tokens before it. It decides how much to take from each one, and adds up what it takes. One such calculation is called a <b>head</b>.',
        idea: 'A token alone knows only itself. To predict what follows “the model”, it must know what came earlier. Here is head 2 of block 1, seen from the last token.',
        sym: '\\(\\mathbf y\\) is the token’s vector after layer norm (lesson 4). \\(W_Q\\), \\(W_K\\), \\(W_V\\) and \\(W_O\\) are learned tables. Every head has its own first three. \\(i\\) is the token that looks and \\(j\\) a token it looks at. The dot \\(\\cdot\\) multiplies two vectors number by number and adds. \\(d_k\\) is how many numbers a query has. \\(\\alpha_{ij}\\) is the <b>attention weight</b>.',
        facts: [['You choose', 'which <b>block</b> and <b>head</b> to look at, and the picture: <b>Heat map</b> or <b>Text and arcs</b>'], ['How to read it', 'in the heat map each row is one token that looks, and strongly colored cells are where it looks. A strong line just below the diagonal means: mostly the token before.'], ['Good at', 'linking words that belong together, at any distance inside the window', 'g'], ['Be careful', 'a large weight says where a head looks, not why the model decides', 'b']],
        set: set({ h: 2 }), watch: 'Right: the attention of head 2. The outlined row is the last token, and the strips q, k and v above are its own. Click its most colored cell and read the score and the weight in the Inspector.',
        ask: ['Why divide by √d<sub>k</sub>?', () => { const [a, b] = noScale(); return `Adding up many products gives large scores, and softmax turns large differences into all or nothing. Without the division the largest weight here would be ${f(b, 3)} instead of ${f(a, 3)}. In training that would leave the other tokens almost no influence, so the head would learn slowly.`; }] },

      { id: 'block', short: 'The block', title: 'One transformer block', color: 'teal',
        def: 'A <b>transformer block</b> is the unit a GPT is built from. It holds one attention layer and one small network, a <b>multilayer perceptron (MLP)</b>. Each adds its result to the token’s vector.',
        idea: 'Think of the vector as a notebook. Every layer reads it and <b>adds a note</b>; nothing is overwritten. The notebook that runs through all blocks is called the <b>residual stream</b>. Here is block 1 at work on the last token.',
        sym: '\\(\\mathbf x\\) is the vector of one token and \\(x_k\\) its number \\(k\\). \\(\\mu\\) is the mean of its numbers and \\(\\sigma\\) their spread: the square root of the variance plus 0.00001, so it is never 0. \\(g_k\\) and \\(b_k\\) are a learned gain and bias. Step 1 as a whole is <b>layer norm (LN)</b>. The MLP bends its units with the <b>Gaussian error linear unit (GELU)</b>, the curve in step 3: large positive numbers pass, negative ones come out near 0. \\(\\ell\\) counts the blocks.',
        facts: () => { const c = model().cfg, a = 4 * c.d * c.d + 4 * c.d, p = 2 * c.d * c.F + c.F + c.d; return [['Attention', 'moves information between tokens'], ['MLP', `works on every token alone. It holds ${int(p)} learned numbers per block, attention ${int(a)}.`], ['Layer norm', 'keeps the input of every layer in the same range, however long the vector has grown'], ['The add', 'lets the original information, and the learning signal, pass straight through']]; },
        set: set({ mx: 'block' }), watch: 'Block 1 for the last token, with the length of every vector. The strips at the bottom show the adding. Click any box for its formula, or choose another block.',
        ask: ['Do all blocks do the same thing?', () => `They have the same shape but their own learned numbers. And each one gets a different input: the first reads the plain token with its position, the later ones read what the earlier blocks have added. This model has ${model().cfg.L} blocks.`] },

      { id: 'sampling', short: 'Choosing a token', title: 'From scores to the next token', color: 'orange',
        def: '<b>Sampling</b> means drawing the next token at random, with likely tokens drawn more often. <b>Temperature</b>, <b>top-k</b> and <b>top-p</b> control how daring the draw is.',
        idea: 'The model’s work ends with one score per token. How you turn the scores into a choice is up to you, and it changes the text a lot. The model itself stays the same.',
        sym: '\\(w\\) and \\(v\\) stand for tokens of the vocabulary. \\(\\text{LN}_f\\) is the final layer norm and \\(\\mathbf e_w\\) the row of token \\(w\\) in the token table, so the table is used twice: to read and to answer. \\(z_w\\) is the <b>logit</b>, \\(T\\) the temperature and \\(p_w\\) the probability. <b>Top-p</b> is also called nucleus sampling.',
        facts: [['You choose', '<b>T</b>, <b>k</b> and <b>p</b>, with the sliders under Run'], ['How to pick', 'start with the values of the lab: T = 0.8, k = 40, p = 0.95. Lower T or p when the text drifts, raise them when it repeats itself.'], ['Low T', 'safe and steady, but it soon repeats itself', 'g'], ['High T', 'surprising, but words and sentences fall apart', 'b']],
        how: [tile(GREEDY,'0', ' (greedy)'), tile(Object.assign({}, LAB, { temperature: 0.3 }), '0.3', ''), tile(LAB, '0.8', ' (the lab’s start value)'), tile(Object.assign({}, LAB, { temperature: 1.5 }), '1.5', '')],
        note: `The four texts: the same prompt, seed ${SEED}, k = 40 and p = 0.95, only T differs. Another seed (the lab has no control for it) can change the last three. The greedy text stays the same.`,
        set: set({ seed: SEED, k: 5, tp: 0.9 }), watch: 'Bars: four tokens are left. Solid is after the cuts, dashed is before. Move Temperature, Top-k and Top-p and see which tokens are cut. Sample one draws a token.',
        ask: ['What does the Entropy tile say?', () => `How unsure the choice is, in nats. It is 0 when only one token is possible and grows when many tokens have similar chances. For this prompt it is ${f(A.entropy(dist(CUT).final))} with k = 5 and p = 0.9, and ${f(A.entropy(dist(LAB).final))} with the start values of the lab.`] },

      { id: 'why', short: 'Read the model', title: 'Why this token? And what are the limits?', color: 'rose',
        def: '<b>Interpreting a model</b> means asking how it reached its answer. You can read its prediction after every layer, and split the final score into the parts that made it.',
        idea: 'Every layer only adds to the vector. So you can <b>stop at any point</b> and ask what the model would say, or ask how much <b>each part</b> pushed the answer.',
        sym: '\\(E^{\\top}\\) means: compare with every row of the token table. \\(t\\) is the top token, \\(r\\) its closest rival, and \\(z\\) their logits. The shares add up exactly because the scale of the final layer norm is held at its real value. A share is not what you would lose by removing the part, because removing it would change that scale too.',
        facts: () => { const m = model(), i = m.info; return [['Size', `${int(m.nParams)} learned numbers. GPT-2 small, an early GPT, has about 124 million.`], ['Has read', `only the notes of this course, ${int(i.corpusChars)} characters`], ['Score', `on text held back from training it is as unsure as if it chose among ${f(i.valPerplexity, 0)} equally likely tokens (<b>perplexity</b> ${f(i.valPerplexity, 1)})`], ['Good at', 'the style and the usual words of this course', 'g'], ['Struggles with', 'facts, long sentences, and any other topic', 'b']]; },
        set: set({ mx: 'lens' }), watch: 'Top: the favorite tokens after every layer. Bottom: the share of every part in the lead. Click a row, or choose another token to explain.',
        own: '<b>Try your own prompt.</b> Type a sentence from another topic, such as cooking. Rare words fall into many tokens, and the text soon drifts back to the words of this course, the only text this model has read.',
        note: 'Read more: the transformer, Vaswani et al. (2017), <a href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noopener">arXiv:1706.03762</a>. Byte-pair encoding for words, Sennrich et al. (2016), <a href="https://arxiv.org/abs/1508.07909" target="_blank" rel="noopener">arXiv:1508.07909</a>. Top-p, Holtzman et al. (2020), <a href="https://arxiv.org/abs/1904.09751" target="_blank" rel="noopener">arXiv:1904.09751</a>. GPT-2, Radford et al. (2019), Language Models are Unsupervised Multitask Learners.',
        ask: ['Can you believe what it writes?', () => `No. It was trained to write likely text, not true text. With the likeliest token every time it says: “${text(ids())}${text(write(GREEDY, NG)).split('.')[0]}.” That is wrong: a model that overfits is usually too flexible for its data. Large models make fewer such mistakes, but they also predict tokens, so check what they tell you.`] }
    ],
    words: [['token', 'a piece of text from the vocabulary: a word, a part of a word, or a mark'], ['prompt', 'the text you give the model'], ['vocabulary', 'the fixed list of all tokens'], ['byte-pair encoding (BPE)', 'builds tokens by merging frequent pairs of pieces'], ['merge rank', 'the order in which a merge was learned; low ranks go first'], ['embedding', 'the vector that stands for a token or a position'], ['vector', 'a list of numbers'], ['‖x‖, length', 'the size of a vector'], ['dimension', 'one place in a vector'], ['cosine', 'how much two vectors point the same way, from −1 to 1'], ['model sees, window', 'how many of the last tokens the model can read'], ['pass', 'one run through the whole model; the tile shows its time in milliseconds (ms)'], ['query, key, value (Q, K, V)', 'what a token looks for, what it offers, and what it hands over'], ['head', 'one attention calculation; four run side by side in a block'], ['causal mask', 'hides later tokens, so the model cannot peek at the answer'], ['attention weight', 'the share of attention one token gives another'], ['heat map', 'a table drawn as colored cells'], ['concat', 'writing the outputs of the heads one after another'], ['block', 'layer norm, attention, add, layer norm, MLP, add'], ['layer norm (LN)', 'brings the numbers of a vector to a standard size'], ['pre-layer-norm', 'the layer norm stands before attention and before the MLP, not after them'], ['frozen scale σ', 'the spread that the final layer norm divides by, held at its real value to split the score'], ['saturate', 'softmax gives almost everything to one token'], ['gain and bias','learned numbers that multiply and shift'], ['multilayer perceptron (MLP)', 'a small network with one hidden layer'], ['GELU', 'the curve that bends the hidden units'], ['hidden unit', 'one number in the middle of the MLP'], ['residual stream', 'the vector of a token that every layer adds to; the gray band'], ['⊕', 'the place where a result is added to the stream'], ['logit', 'the score of a token before softmax'], ['softmax', 'turns scores into probabilities that add up to 1'], ['temperature', 'below 1 sharpens the probabilities, above 1 flattens them'], ['greedy', 'always take the likeliest token'], ['entropy, nats', 'how unsure a choice is; a nat is its unit'], ['seed', 'the start value of the random numbers'], ['logit lens', 'reading the prediction before the model is finished'], ['target', 'the token you want explained'], ['rival', 'the best token other than the target'], ['weight tying', 'the token table is also the output layer'], ['parameter', 'a learned number of the model'], ['held-out loss', 'the average surprise on text not used for training'], ['perplexity', 'the same, as a number of equally likely choices']]
  };
  T.lessons.forEach(l => { l.steps = () => once('steps ' + l.id, STEPS[l.id]); });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  const TEXTS = [LAB, GREEDY,Object.assign({}, LAB, { temperature: 0.3 }), Object.assign({}, LAB, { temperature: 1.5 })];
  T.warm = [model, pass, lens, lead, stats].concat(TEXTS.flatMap(o => [3, 6, 9, NG].map(n => () => write(o, n))), T.lessons.map(l => l.steps));
  T._check = { STEPS, write, dist, lens, lead, stats, model, pass, ids, LAB, CUT, TEXTS, NG, SEED, PROMPT };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).gpt = T;
})();
