/* The tutorial of the lab “Inside a GPT”: the content only (tutorial.js lays it out). Six lessons follow the same prompt
   and the same token, the last one (“ model”), because the lab opens with the last token selected. The lessons with `scn`
   each teach one ready-made scenario of the lab and use its prompts and settings. Every number comes from gpt-algo.js run on the lab's own weights (gpt-weights.js) with the settings the “Show it in the lab” buttons open. */
(function () {
  'use strict';
  const A = window.PGA.gpt, M = window.PGM, K = PG.tut, { f, par, rd, same, N, W, tok } = K, esc = PG.esc, once = K.memo();
  const PRE = 4, PROMPT = 'Overfitting means that the model', SEED = 14;   // PRE: the number of this prompt in the lab's menu
  const LAB = { temperature: 0.8, topK: 40, topP: 0.95, avoid: true };     // the sampling settings of the lessons (the lab itself starts at T = 0.3)
  const GREEDY = Object.assign({}, LAB, { temperature: 0 });
  const CUT = { temperature: 0.8, topK: 5, topP: 0.9, avoid: true };       // the settings of the lesson on sampling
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
  const rule = (o, list) => (o.avoid ? Object.assign({ ban: A.repeats(model().tokenizer, list) }, o) : o);   // “Avoid repeats”
  const dist = o => once('dist' + JSON.stringify(o), () => A.distribution(logits(), rule(o, ids())));
  // text written token by token as in the lab: the last 64 tokens go in, one token is drawn with the seeded generator
  const gens = {};
  function write(o, n) {
    const g = gens[JSON.stringify(o)] || (gens[JSON.stringify(o)] = { ids: ids().slice(), r: M.rng(SEED) }), m = model();
    while (g.ids.length < ids().length + n) { const w = A.windowIds(g.ids, m.cfg.T), q = A.forward(m, w); g.ids.push(A.sample(A.distribution(A.logitsAt(q, q.n - 1), rule(o, g.ids)), g.r)); }
    return g.ids.slice(ids().length, ids().length + n);
  }
  const row = (X, i, d) => Array.from(X.subarray(i * d, (i + 1) * d));
  const lens = () => once('lens', () => A.lens(model(), pass(), last(), { target: dist(LAB).order[0], top: 3 }));
  const lead = () => once('lead', () => A.attribution(model(), pass(), last(), dist(LAB).order[0]));
  const stats = () => once('stats', () => A.headStats(pass()));

  // the lessons that follow a scenario of the lab: version v of it with its prompt, its pass and, where it writes, its text
  const sc = (key, v) => once(`sc ${key}${v}`, () => {
    const S = A.scenario(key), o = A.scenarioSet(S, v), m = model(), I = m.tokenizer.encode(o.pr), F = A.forward(m, I);
    const txt = S.N ? A.generate(m, I, S.N, { temperature: o.t, topK: o.k, topP: o.tp, avoid: o.nr === '1' }, o.seed) : I;
    return { S, o, I, F, i: I.length - 1, txt, name: S.variants[v].name, z: A.logitsAt(F, F.n - 1), r: A.scenarioResult(m, S, o, txt) };
  });
  const scSet = (key, v, more) => Object.assign({ sn: key, sv: A.scenario(key).variants[v].key }, more);   // the lab fills in the settings of the scenario
  const VC = ['blue', 'orange', 'green', 'purple'];                        // the colors of the versions in the lab

  /* ---------- text ---------- */
  const show =id => model().tokenizer.strs[id].replace(/ /g, '·');        // as in the lab, a dot marks a space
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
  const rbox = (ctx, x, y, w, h, r) => { ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, w, h, Math.min(r, h / 2)); else ctx.rect(x, y, w, h); ctx.fill(); };   // a filled bar or cell with round corners
  const HEAD = C => [C.purple, C.purple, C.purple, C.purple];              // attention is purple in the lab, whatever the head
  // the attention of one head: every row is a token, gray cells are later tokens it cannot see
  function heat(ctx, C, x, y, s, a, n, col, on) {
    const cs = s / n, g = cs >= 9 ? 0.7 : 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { ctx.fillStyle = j > i ? C.sunk : PG.mix(C.surface, col, Math.pow(a[i * n + j], 0.6)); if (g) rbox(ctx, x + j * cs + g, y + i * cs + g, cs - 2 * g, cs - 2 * g, 2); else ctx.fillRect(x + j * cs, y + i * cs, cs + 0.3, cs + 0.3); }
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
            n: [`It knows ${m.cfg.V} tokens. ${T_(o[0])} gets ${N(pct(c1))} and ${T_(o[1])} ${N(pct(D.final[o[1]]))}, with T = 0.8, k = 40 and p = 0.95.`] },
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
    // scenario “Words into tokens”
    pieces() {
      const m = model(), tk = m.tokenizer, R = [0, 1, 2, 3].map(v => sc('pieces', v)), rare = ' butterfly', d = tk.encodeChunk(rare, true).steps, end = d[d.length - 1].ids, low = R[0].r.word, up = R[2].r.word;
      const words = R.map(r => r.o.pr.split(' ').pop()), row_ = (r, c) => `<div>${r.r.word.map(t => tok(show(t), c)).join('')}</div>`, merges = tk.encodeChunk(' ' + words[0], true).steps.length - 1;
      return { ok: low.length === 1 && up.length === 7 && end.length === 4 && !up.some(t => low.includes(t)) && R[3].r.n === 4 && d.length - 1 === Array.from(rare).length - end.length, list: [
        { t: 'Split', d: 'Start with the characters of the word.', draw: `<p>${Array.from(rare).map(c => tok(c === ' ' ? '·' : c, 'teal')).join('')}</p>`, rule: 'word → characters', n: [`“${words[1]}” with its space is ${N(Array.from(rare).length)} characters.`] },
        { t: 'Glue', d: 'Merge pairs of pieces, as long as a learned pair is left.', draw: d.map(s => `<div>${s.ids.map(t => tok(show(t), 'teal', s.rank >= 0 && t === 1 + tk.nBase + s.rank)).join('')}</div>`).join(''), rule: 'the earliest learned pair goes first',
          n: [`After ${d.length - 1} merges no learned pair is left, so ${N(end.length)} pieces remain: ${end.map(T_).join(' ')}.`, `“${words[0]}” needs ${merges} merges, and all of them were learned. It ends as one token.`] },
        { t: 'Compare', d: 'Cut the last word of all four versions.', draw: R.map((r, v) => row_(r, VC[v])).join(''), rule: 'frequent in the training text → few tokens',
          n: [`${N(R.map(r => r.r.n).join(', '))} tokens.`, `“${words[2]}” and “${words[0]}” have no token in common. The model had to learn separately that they mean the same.`] },
        { t: 'Pay', d: 'Every token takes one of the places the model can read.', alt: 'Bars: the number of tokens of each prompt', tex: `\\text{tokens}\\le ${m.cfg.T}`,
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, R.map((r, v) => ({ name: words[v], v: r.I.length, text: String(r.I.length), color: C[VC[v]] })), { name: 78, num: 30 }),
          n: [`The same sentence costs ${N(R[0].I.length)} tokens with “${words[0]}” and ${N(R[2].I.length)} with “${words[2]}”.`, `This model reads ${m.cfg.T} tokens at once. Rare words fill that window faster.`] }] };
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
          draw: (ctx, w, hh, C) => { const nm = 50, sz = Math.min(w - nm - 8, hh - 30), cs = heat(ctx, C, nm, 7, sz, att[h], n, C.purple, i); I.forEach((t, q) => label(ctx, C, show(t), nm - 4, 7 + (q + 0.5) * cs, { mono: true, align: 'right', bold: q === i })); label(ctx, C, 'gray: hidden', nm + sz / 2, 7 + sz + 11, { align: 'center', color: C.ink2 }); },
          n: [`Outlined row, ${T_(I[j])}: ${W(`e^${f(s[j], 4)} / ${f(Z)} = ${f(al[j], 3)}`)}, or ${pct(al[j])}.`, `e ≈ 2.718, and ${N(f(Z))} is the sum of e^score over the whole row.`, 'Gray: the <b>causal mask</b>. Later tokens get weight 0.'] },
        { t: 'Mix', d: 'Add up the values, each times its share.', alt: 'The weighted values and their sum', tex: '\\mathbf o_i=\\sum_{j\\le i}\\alpha_{ij}\\,\\mathbf v_j',
          draw: strips(top.map(t => [`${f(al[t])} × ${show(I[t])}`, V[t].map(v => v * al[t])]).concat([[`${n - 3} others`, rest], ['sum', c.out]]), 1),
          n: [`Number ${k} of the sum:`, W(top.map(t => `${f(al[t])}·${par(V[t][k])}`).join(' + ') + ` + ${par(rest[k])} = ${f(c.out[k])}`), `${N(par(rest[k]))} is the other ${n - 3} tokens together. Most comes from ${T_(I[j])}.`] },
        { t: 'Join heads', d: 'Four heads do this side by side, each in its own way.', alt: 'The attention tables of the four heads of block 1', tex: '\\mathbf a_i=W_O\\,[\\mathbf o^{(1)};\\dots;\\mathbf o^{(4)}]',
          draw: (ctx, w, hh, C) => { const sz = Math.min((w - 24) / 2, (hh - 48) / 2), x0 = (w - 2 * sz - 8) / 2; att.forEach((a, q) => { const x = x0 + (q % 2) * (sz + 8), y = 21 + Math.floor(q / 2) * (sz + 22); label(ctx, C, `head ${q + 1}`, x, y - 8, { bold: q === h }); heat(ctx, C, x, y, sz, a, n, HEAD(C)[q], i); }); },
          n: [`Heads 1 to ${B.heads.length}, in order, look most at ${B.heads.map(q => `${T_(I[q.top])} (${pct(q.w)})`).join(', ')}.`, `${B.heads.length} × ${dk} = ${B.heads.length * dk} numbers, mixed by ${N('W<sub>O</sub>')}. Length: ${N(f(B.attOut))}.`] }] };
    },
    // scenario “Earlier words count”
    context() {
      const m = model(), R = [0, 1, 2].map(v => sc('context', v)), q = R[1], n = q.F.n, l = 3, h = 2, a = Array.from(q.F.layers[l].att[h].subarray((n - 1) * n, n * n)), j = a.indexOf(Math.max(...a)), L = A.lens(m, q.F, q.i, { target: q.r.id }), P = L.map(s => s.target.p), at = 1 + 2 * l;
      const T0 = R.map(r => r.I[r.i]), chips = (r, v) => `<div>${r.I.map((t, k) => tok(show(t), k === r.i ? 'slate' : VC[v], k === r.i)).join('')}</div>`, word = q.I.slice(3, n - 1);
      return { ok: T0[0] === T0[1] && T0[1] === T0[2] && a[j] > 0.8 && j >= 3 && j < n - 1 && P[at] - P[at - 1] === Math.max(...P.map((p, k) => (k ? p - P[k - 1] : 0))) && P[at - 1] < 0.05 && q.r.p > 0.8 && R[2].r.p > 0.9 && R[0].r.p < 0.1, list: [
        { t: 'Same end', d: 'Three prompts, one last token.', draw: R.map(chips).join(''), tex: '\\mathbf e_{\\text{and}}\\ \\text{is the same three times}', n: [`The last token is ${T_(T0[0])} each time, so its row in the token table is the same. Alone it could never tell the prompts apart.`] },
        { t: 'Look back', d: 'Attention brings in the earlier words.', alt: 'Bars: how much attention the last token gives to every token', tex: `\\alpha_{${n - 1},${j}}=${f(a[j], 3)}`,
          draw: (ctx, w, hh, C) => K.hbars(ctx, w, hh, C, a.map((v, k) => ({ name: show(q.I[k]), v, text: Math.round(100 * v) + '%', color: C.purple, on: k === j })), { name: 66, num: 42 }),
          n: [`Second prompt, head ${h + 1} of block ${l + 1}, seen from the last token: ${N(pct(a[j]))} goes to ${T_(q.I[j])}, the end of “${text(word).trim()}”.`] },
        { t: 'Change course', d: 'Read the prediction after every layer, as in the last lesson.', alt: 'A line: the probability of the final answer after every layer', tex: `P(\\text{${show(q.r.id).replace('·', '')}})\\text{ by depth}`,
          draw: (ctx, w, hh, C) => { const v = K.axes(ctx, w, hh, C, { x0: -0.3, x1: P.length - 0.5, y0: 0, y1: 1.06 }, { y: `probability of ${show(q.r.id)}`, xt: P.map((_, k) => [k, k % 2 ? '' : k ? `M${k / 2}` : 'start']), yt: [[0, '0'], [0.5, '50%'], [1, '100%']] }); K.line(ctx, v, P.map((p, k) => [k, p]), C.orange, 2.6); P.forEach((p, k) => K.dots(ctx, v, [[k, p]], C.orange, { r: 3.6 })); K.ring(ctx, v, [at, P[at]], C, 7); },
          n: [`Before block ${l + 1}: ${N(pct(P[at - 1]))}. After its attention (ringed): ${N(pct(P[at]))}. At the end: ${N(pct(P[P.length - 1]))}.`, 'M: after the multilayer perceptron of that block. The dot before it: after the attention.'] },
        { t: 'Answer', d: 'Compare the likeliest next token of the three prompts.', alt: 'Bars: the probability of the likeliest token for each prompt', tex: 'P(t_n\\mid t_0,\\dots,t_{n-1})',
          draw: (ctx, w, hh, C) => K.hbars(ctx, w, hh, C, R.map((r, v) => ({ name: show(r.r.id), v: r.r.p, text: Math.round(100 * r.r.p) + '%', color: C[VC[v]] })), { name: 66, num: 42, max: 1 }),
          n: R.map(r => `“${text(r.I)}”: ${T_(r.r.id)} ${N(pct(r.r.p))}`) }] };
    },
    // scenario “Heads differ”
    heads() {
      const R = [0, 1].map(v => sc('heads', v)), n = R[0].F.n, H = R[0].r.heads, own = r => r.F.layers[r.o.l - 1].att[r.o.h - 1], prev = r => Array.from({ length: n - 1 }, (_, k) => own(r)[(k + 1) * n + k]), P = R.map(prev), I = R[0].I, name = r => `head ${r.o.h} of block ${r.o.l}`;
      const map = v => (ctx, w, hh, C) => { const s = Math.min(w - 12, hh - 26); heat(ctx, C, (w - s) / 2, 6, s, own(R[v]), n, HEAD(C)[R[v].o.h - 1]); label(ctx, C, 'row: looks · column: is looked at', w / 2, hh - 9, { align: 'center', color: C.ink2 }); };
      const far = Array.from({ length: n - 1 }, (_, k) => k + 1).filter(i => { const a = own(R[1]).subarray(i * n, i * n + i + 1); return a.indexOf(Math.max(...a)) < i - 1; }).length, big = H.flat().filter(p => p > 0.5).length, first = H[0].filter(p => p > 0.5).length, mean = L => sum(L) / L.length;
      return { ok: same(mean(P[0]), R[0].r.share, 6) && same(mean(P[1]), R[1].r.share, 6) && R[0].r.share > 0.5 && R[1].r.share < 0.2 && far >= (n - 1) / 2 && first === big, far, big, list: [
        { t: 'Look', d: `Draw the attention of ${name(R[0])} for all ${n} tokens.`, alt: 'A heat map with a strong line just below the diagonal', tex: '\\alpha_{ij}:\\ i\\text{ looks at }j', draw: map(0),
          n: [`The strong line just below the diagonal means: many tokens look mostly at the one before. In ${N(`${P[0].filter(p => p > 0.5).length} of ${n - 1}`)} rows that token gets more than half.`] },
        { t: 'Measure', d: 'Take the share of the previous token in every row. Then average.', alt: 'Bars: the share of the previous token in every row, with the average as a line', tex: `\\frac{1}{${n - 1}}\\sum_{i=1}^{${n - 1}}\\alpha_{i,\\,i-1}`,
          draw: (ctx, w, hh, C) => { const v = K.axes(ctx, w, hh, C, { x0: 0, x1: n, y0: 0, y1: 1.06 }, { x: 'token that looks', y: 'share of the token before', xt: [[1, '1'], [10, '10'], [20, '20']], yt: [[0, '0'], [0.5, '50%'], [1, '100%']] }), bw = v.X(1) - v.X(0); P[0].forEach((p, k) => { ctx.fillStyle = PG.rgba(C.blue, 0.75); rbox(ctx, v.X(k + 1) - bw * 0.38, v.Y(p), bw * 0.76, v.Y(0) - v.Y(p), 2); }); K.seg(ctx, v, [0.4, R[0].r.share], [n - 0.4, R[0].r.share], C.ink, 2); },
          n: [`Token 1 gives ${N(pct(P[0][0]))} to token 0, token 2 gives ${N(pct(P[0][1]))} to token 1, and so on.`, `The average is ${N(pct(R[0].r.share))} (the line).`] },
        { t: 'Look elsewhere', d: `Do the same for ${name(R[1])}.`, alt: 'A heat map with strong cells spread over many columns', tex: `\\text{average share}=${f(R[1].r.share, 2)}`, draw: map(1),
          n: [`Only ${N(pct(R[1].r.share))} goes to the token before. In ${N(`${far} of ${n - 1}`)} rows the strongest cell lies further back.`] },
        { t: 'All heads', d: `Fill the table for all ${H.flat().length} heads.`, alt: 'A table: the share of the previous token for all heads', tex: '\\text{4 blocks}\\times\\text{4 heads}',
          draw: (ctx, w, hh, C) => { K.heat(ctx, w, hh, C, H, { rows: H.map((_, l) => `block ${l + 1}`), cols: H[0].map((_, q) => `head ${q + 1}`), pl: 52, num: 2, color: C.purple, max: 1.2, on: R.map(r => [r.o.l - 1, r.o.h - 1]), y: Math.max(0, (hh - 24 - (w - 56)) / 2) }); },
          n: [`${big} heads give more than half of their attention to the token before, and they are all in block 1. The other ${H.flat().length - big} give it less.`, 'Nobody chose these habits. They came out of training.'] }] };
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
          n: [`Its length grows from ${N(f(len[0]))} to ${N(f(len[len.length - 1]))}.`, 'In the picture of the lab it is the line of the token, from left to right. Click a ⊕ to see how much was added there.'] }] };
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
          n: [`T = ${t} for ${T_(w0)}: ${W(`e^(${f(z[w0])} / ${t}) = ${f(top, 1)}`)}. All ${m.cfg.V} add up to ${N(f(Z, 1))}.`, W(`${f(top, 1)} / ${f(Z, 1)} = ${f(D.probsT[w0])}`), `This is before any cut. The ${N(pct(dist(LAB).final[w0]))} of lesson 1 is after the cuts used there.`, 'At T = 0 nothing is divided: the highest score wins.'] },
        { t: 'Cut', d: 'Top-k and top-p remove the unlikely tokens.', alt: 'Bars: four tokens are kept, the others are cut', tex: '\\begin{gathered}\\text{keep the }k\\text{ likeliest,}\\\\ \\text{then a total of }p\\end{gathered}',
          draw: (ctx, w, h, C) => { const L = o.slice(0, 7), rh = (h - 12) / 7, mx = D.probsT[w0]; L.forEach((q, a) => { const y = 6 + (a + 0.5) * rh, bw = (w - 160) * D.probsT[q] / mx; label(ctx, C, bar(q), 52, y, { mono: true, size: 12, align: 'right', color: D.kept[q] ? C.ink : C.ink2 }); if (D.kept[q]) { ctx.fillStyle = C.orange; ctx.fillRect(58, y - rh * 0.3, bw, rh * 0.6); } else { ctx.setLineDash([3, 2]); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.2; ctx.strokeRect(58, y - rh * 0.3, bw, rh * 0.6); ctx.setLineDash([]); } label(ctx, C, D.kept[q] ? pct(D.probsT[q]) : D.keepK[q] ? 'cut by top-p' : 'cut by top-k', 64 + bw, y, { mono: D.kept[q], color: D.kept[q] ? C.ink : C.ink2 }); }); },
          n: [`<b>k = ${CUT.topK}</b> keeps five. Rescaled to add up to 1, the first ${r} hold ${N(f(cum[r - 1]))}, the first ${r + 1} hold ${N(f(cum[r]))}.`, `<b>p = ${CUT.topP}</b> is reached there, so ${kept.length} tokens stay.`] },
        { t: 'Draw', d: 'Rescale the rest, then let a random number choose.', alt: 'The random number lands in the part of the first token', tex: '\\frac{p_w}{\\sum_{v\\ \\text{kept}}p_v}', draw: wheel(D, u),
          n: [`${T_(w0)}: ${W(`${f(D.probsT[w0], 4)} / ${f(D.massKept, 4)} = ${f(D.final[w0], 3)}`)}. Cut tokens get 0.`, `The random number ${N(f(u, 3))} is below that, so ${T_(w0)} is drawn.`, `With the wider settings of lesson 1, the same number drew ${T_(write(LAB, NG)[0])}.`] }] };
    },
    // scenario “Temperature”
    temp() {
      const R = [0, 1, 2].map(v => sc('temp', v)), z = R[0].z, o = R[1].r.top.map(t => t[0]), T3 = R.map(r => r.o.t), gap = z[o[0]] - z[o[1]], g2 = rd(z[o[0]], 2) - rd(z[o[1]], 2), ratio = T3.map(t => Math.exp(gap / t)), pr = R.map(r => r.r.top.map(t => t[1])), rest = R.map(r => r.r.rest);
      return { ok: same(g2, gap, 2) && T3.every((t, k) => same(ratio[k], pr[k][0] / pr[k][1], 6) && same(gap / t, g2 / t, 1)) && rest[2] > 0.5 && rest[0] < 0.01 && pr[0][0] > 0.85, list: [
        { t: 'Score', d: 'The model gives every token a score. T does not change the scores.', alt: 'Bars: the three highest scores', tex: 'z_w',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, o.map((id, k) => ({ name: show(id), v: z[id], text: f(z[id]), color: C.purple, on: !k })), { name: 60, num: 42 }),
          n: [`${T_(o[0])} leads ${T_(o[1])} by ${W(`${f(z[o[0]])} − ${f(z[o[1]])} = ${f(gap)}`)}.`] },
        { t: 'Divide', d: 'Divide the scores by T. A small T stretches the lead, a large T shrinks it.', alt: 'Bars: the lead after dividing by three temperatures', tex: '\\frac{z_1-z_2}{T}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, T3.map((t, k) => ({ name: `T = ${t}`, v: gap / t, text: f(gap / t, 1), color: C[VC[k]] })), { name: 60, num: 42 }),
          n: T3.map(t => W(`${f(gap)} / ${t} = ${f(gap / t, 1)}`)) },
        { t: 'Turn into chances', d: 'Softmax makes probabilities. The lead becomes a factor.', alt: 'For each temperature, bars of the three likeliest tokens and of all others together', tex: '\\frac{p_1}{p_2}=e^{(z_1-z_2)/T}',
          draw: (ctx, w, h, C) => R.forEach((r, a) => { const rh = (h - 26) / 3, base = 4 + (a + 1) * rh - 6, bw = (w - 78) / 4; label(ctx, C, `T = ${r.o.t}`, 9, base - rh / 2 + 6, { bold: true, size: 12.5 }); pr[a].concat(rest[a]).forEach((p, b) => { const x = 66 + b * bw, hh = Math.max(1.5, (rh - 24) * p); ctx.fillStyle = PG.rgba(b < 3 ? C[VC[a]] : C.slate, 0.85); rbox(ctx, x, base - hh, bw - 8, hh, 3); label(ctx, C, Math.round(100 * p) + '%', x + bw / 2 - 4, base - hh - 8, { align: 'center', mono: true }); if (a === 2) label(ctx, C, b < 3 ? show(o[b]) : 'others', x + bw / 2 - 4, h - 11, { align: 'center' }); }); }),
          n: [`${T_(o[0])} is ${N(f(ratio[0], 1))} times as likely as ${T_(o[1])} at T = ${T3[0]}, ${N(f(ratio[1], 1))} times at T = ${T3[1]}, and only ${N(f(ratio[2], 1))} times at T = ${T3[2]}.`] },
        { t: 'Watch the tail', d: 'Add up what is left for all the other tokens.', alt: 'Bars: the share of all other tokens at three temperatures', tex: '1-p_1-p_2-p_3',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, rest.map((v, k) => ({ name: `T = ${T3[k]}`, v, text: pct(v), color: C.slate })), { name: 60, num: 52, max: 1 }),
          n: [`At T = ${T3[2]} the other ${model().cfg.V - 3} tokens win ${N(pct(rest[2]))} of the draws. Each one is unlikely, but there are many.`, 'So a hot model often picks a token that makes no sense. Cutting the tail helps: see the next lesson.'] }] };
    },
    // scenario “Top-k or top-p”
    cuts() {
      const R = [0, 1, 2, 3].map(v => sc('cuts', v)), full = r => once('full' + r.o.pr, () => A.distribution(r.z, rule({ temperature: 1, topK: 0, topP: 1, avoid: r.o.nr === '1' }, r.I))), A_ = full(R[0]), B_ = full(R[2]), cum = D => { let c = 0; return D.order.map(id => (c += D.final[id])); }, ca = cum(A_), cb = cum(B_), k = R[0].o.k, p = R[1].o.tp, na = ca.findIndex(c => c >= p) + 1, nb = cb.findIndex(c => c >= p) + 1, a0 = A_.order[0], b0 = B_.order[0];
      const names = [`“${R[0].o.pr}”`, `“… keys and”`];
      return { ok: na === R[1].r.kept && nb === R[3].r.kept && R[0].r.kept === k && R[2].r.kept === k && same(rd(A_.final[a0], 5) / rd(ca[k - 1], 5), R[0].r.p, 3) && nb === 1 && na > 100, list: [
        { t: 'Sort', d: 'Sort the tokens by probability, for both prompts.', alt: 'Bars: the five likeliest tokens after each prompt', tex: 'p_{(1)}\\ge p_{(2)}\\ge p_{(3)}\\ge\\dots',
          draw: (ctx, w, h, C) => [[A_, C.blue], [B_, C.green]].forEach(([D, col], q) => { const y = q * h / 2; ctx.save(); ctx.translate(0, y + 16); K.hbars(ctx, w, h / 2 - 16, C, D.order.slice(0, k).map(id => ({ name: show(id), v: D.final[id], text: pct(D.final[id]), color: col })), { name: 66, num: 50, max: 1 }); ctx.restore(); label(ctx, C, names[q], 9, y + 11, { bold: true, size: 12 }); }),
          n: [`After ${names[0]} the best token has only ${N(pct(A_.final[a0]))}: many tokens fit.`, `After “${R[2].o.pr}” it has ${N(pct(B_.final[b0]))}: one token fits.`] },
        { t: 'Top-k', d: `Keep the ${k} likeliest tokens, whatever they are worth.`, alt: 'Bars: the probability that the five kept tokens hold together', tex: `\\text{keep ranks }1\\text{ to }${k}`,
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [{ name: 'many fit', v: ca[k - 1], text: pct(ca[k - 1]), color: C.blue }, { name: 'one fits', v: cb[k - 1], text: pct(cb[k - 1]), color: C.green }], { name: 66, num: 52, max: 1 }),
          n: [`When many fit, the ${k} tokens hold only ${N(pct(ca[k - 1]))} together, so ${N(pct(1 - ca[k - 1]))} is thrown away.`, `When one fits, they hold ${N(pct(cb[k - 1]))}. Four of them were not needed.`] },
        { t: 'Top-p', d: `Go down the list and add up, until you have ${100 * p}%.`, alt: 'Two rising curves: the sum of the probabilities by rank, with the line at 90 percent', tex: `\\min m:\\ \\sum_{r=1}^{m}p_{(r)}\\ge ${p}`,
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 215, y0: 0, y1: 1.02 }, { x: 'tokens kept', y: 'probability together', xt: [[1, '1'], [50, '50'], [100, '100'], [150, '150'], [200, '200']], yt: [[0, '0'], [0.5, '50%'], [p, `${100 * p}%`]] }); K.seg(ctx, v, [0, p], [215, p], C.ink2, 1.2, [4, 3]); [[ca, C.blue, na], [cb, C.green, nb]].forEach(([c, col, q]) => { K.line(ctx, v, c.slice(0, 215).map((y, r) => [r + 1, y]), col, 2.6); K.dots(ctx, v, [[q, c[q - 1]]], col, { r: 5 }); K.ring(ctx, v, [q, c[q - 1]], C, 7); }); label(ctx, C, 'one fits', v.X(12), v.Y(0.8), { color: C.green, bold: true, size: 12, halo: true }); label(ctx, C, 'many fit', v.X(70), v.Y(0.6), { color: C.blue, bold: true, size: 12, halo: true }); },
          n: [`Many fit: ${N(na)} tokens are kept. One fits: ${N(nb)} is enough.`, 'Top-p follows the model. It keeps much when the model is unsure and little when it is sure.'] },
        { t: 'Rescale', d: 'Divide the kept probabilities by their sum, so they add up to 1 again.', alt: 'Bars: the kept tokens before and after rescaling', tex: 'p_w^{\\text{new}}=\\frac{p_w}{\\sum_{\\text{kept}}p}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, A_.order.slice(0, k).map((id, r) => ({ name: show(id), v: A_.final[id] / ca[k - 1], text: pct(A_.final[id] / ca[k - 1]), color: C.blue, on: !r })), { name: 66, num: 52 }),
          n: [`First prompt, k = ${k}: ${T_(a0)} goes from ${N(pct(A_.final[a0]))} to ${W(`${f(A_.final[a0], 5)} / ${f(ca[k - 1], 5)} = ${f(R[0].r.p, 3)}`)}.`, 'Then one of the kept tokens is drawn.'] }] };
    },
    // scenario “Loops and nonsense”
    loop() {
      const m = model(), R = [0, 1, 2].map(v => sc('loop', v)), n0 = R[0].I.length, G = R[0].txt, marks = R.map(r => A.repeatMarks(r.txt)), cnt = marks.map(q => q.slice(n0).filter(Boolean).length), N_ = R[0].S.N;
      // every place where “The loss is” ends: which token comes first there, and with which probability?
      const key = R[0].I.slice(-2).join(), ends = G.map((_, i) => i).filter(i => i >= 1 && i < G.length - 1 && G.slice(i - 1, i + 1).join() === key), PS = once('loopP', () => ends.map(i => { const F = A.forward(m, G.slice(0, i + 1)), p = A.softmaxRow(A.logitsAt(F, i)); return p[G[i + 1]]; })), nx = G[ends[0] + 1];
      const txt = (v, plain) => `<p style="text-align:left">${R[v].txt.map((t, k) => { const s = esc(m.tokenizer.strs[t]); return k < n0 ? `<b>${s}</b>` : marks[v][k] && !plain ? `<mark style="background:color-mix(in srgb,var(--p-rose) 32%,transparent);color:inherit">${s}</mark>` : s; }).join('')}…</p>`;
      return { ok: ends.length >= 3 && ends.every(i => G[i + 1] === nx) && cnt[0] / N_ > 0.5 && cnt[1] === 0 && cnt[2] === 0 && same(cnt[0] / N_, R[0].r.share, 6), ends, list: [
        { t: 'Take the top', d: 'With T = 0 the likeliest token is taken every time. This is called greedy.', draw: txt(0, true), tex: 't_n=\\arg\\max_w\\ z_w', n: [`${N_} tokens after the prompt “${R[0].o.pr}”. No random number is used.`] },
        { t: 'Fall in the trap', d: 'The same words come back, so the same token wins again.', alt: 'Bars: the probability of the same next token each time the phrase comes back', tex: `P(\\text{${show(nx).replace('·', '')}}\\mid\\dots\\text{ loss is})`,
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, PS.map((v, k) => ({ name: `time ${k + 1}`, v, text: pct(v), color: C.rose })), { name: 60, num: 52 }),
          n: [`“${text(R[0].I.slice(-2)).trim()}” appears ${N(ends.length)} times. Each time ${T_(nx)} is the likeliest next token, though it never has more than ${N(pct(Math.max(...PS)))}.`] },
        { t: 'Measure', d: 'Mark every token that ends a run of four tokens which came before.', draw: txt(0), tex: `\\frac{\\text{marked}}{\\text{written}}=\\frac{${cnt[0]}}{${N_}}=${f(cnt[0] / N_, 2)}`, n: [`${N(pct(cnt[0] / N_))} of the written tokens repeat something.`] },
        { t: 'Add chance', d: 'Draw at random instead. But not too wildly.', draw: `<p><b>T = ${R[1].o.t}, no cuts</b></p>${txt(1)}<p><b>T = ${R[2].o.t}, k = ${R[2].o.k}, p = ${R[2].o.tp}</b></p>${txt(2)}`, rule: 'some chance, but no tail',
          n: ['Both texts repeat nothing. The first one breaks up into words that do not exist: the long tail wins too often.', 'The second one cuts the tail and keeps real words.', `A second way out: stay at T = 0 and switch on <b>Avoid repeats</b>. Then it writes “${text(sc('loop', 3).txt.slice(0, n0 + 12))} …”`] }] };
    },
    // scenario “Known and unknown”
    surprise() {
      const m = model(), R = [0, 1, 2].map(v => sc('surprise', v)), q = R[0], P = q.r.p, S = P.map(p => (p == null ? null : -Math.log(p))), n = q.I.length - 1, tot = sum(S.slice(1)), mean = tot / n, hi = S.indexOf(Math.max(...S.slice(1))), lo = S.indexOf(Math.min(...S.slice(1))), col = p => (p == null ? 'slate' : p >= 0.195 ? 'green' : p >= 0.015 ? 'gold' : 'rose');
      const chips = r => `<p>${r.I.map((t, k) => tok(show(t), col(r.r.p[k]))).join('')}</p>`;
      return { ok: [lo, hi].every(i => same(-Math.log(rd(P[i], 4)), S[i], 2)) && same(Math.exp(mean), q.r.perplexity, 6) && same(rd(tot, 2) / n, mean, 2) && same(Math.exp(rd(mean, 3)), q.r.perplexity, 1) && R[1].r.perplexity > 10 * q.r.perplexity && R[2].r.perplexity > 10 * q.r.perplexity, list: [
        { t: 'Hide and ask', d: 'Before each token, ask the model how likely this token is.', alt: 'Bars: the chance of every token before it was read', tex: 'P(t_i\\mid t_0,\\dots,t_{i-1})',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, P.slice(1).map((p, k) => ({ name: show(q.I[k + 1]), v: p, text: pct(p), color: C[col(p)] })), { name: 72, num: 48 }),
          n: [`The easiest one was ${T_(q.I[lo])}: ${N(pct(P[lo]))}. The first token has nothing before it, so it does not count.`] },
        { t: 'Surprise', d: 'Turn each chance into a surprise. A small chance is a large surprise.', alt: 'Bars: the surprise of every token', tex: 's_i=-\\ln P(t_i\\mid\\dots)',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, S.slice(1).map((s, k) => ({ name: show(q.I[k + 1]), v: s, text: f(s), color: C[col(P[k + 1])] })), { name: 72, num: 42 }),
          n: [`${T_(q.I[lo])}: ${W(`−ln ${f(P[lo], 4)} = ${f(S[lo])}`)}`, `${T_(q.I[hi])}: ${W(`−ln ${f(P[hi], 4)} = ${f(S[hi])}`)}`] },
        { t: 'Average', d: 'Take the average surprise and undo the logarithm.', alt: 'A line of tokens with the average surprise', tex: '\\text{perplexity}=e^{\\,\\text{average surprise}}', draw: `${chips(q)}<p>average surprise</p><p>${W(`${f(tot)} / ${n} = ${f(mean, 3)}`)}</p><p>perplexity</p><p>${W(`e^${f(mean, 3)} = ${f(q.r.perplexity, 1)}`)}</p>`,
          n: [`The model is as unsure as if it guessed among ${N(f(q.r.perplexity, 1))} equally likely tokens.`, `Knowing nothing would mean ${N(m.cfg.V)}, the size of the vocabulary.`] },
        { t: 'Compare', d: 'Do the same for the other two texts.', alt: 'Bars: the perplexity of the three texts', tex: '\\text{low}=\\text{known},\\ \\ \\text{high}=\\text{surprising}',
          draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, R.map((r, v) => ({ name: r.name, v: r.r.perplexity, text: f(r.r.perplexity, 0), color: C[VC[v]] })), { name: 122, num: 36 }),
          n: [`The same words in a mixed order: ${N(f(R[1].r.perplexity, 0))}. The model has learned which word follows which.`, `A sentence about a cat: ${N(f(R[2].r.perplexity, 0))}. It has read about machine learning, not about kitchens.`] }] };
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
  const set = more => Object.assign({ pre: PRE, t: LAB.temperature }, more);   // T of the lessons
  const noScale = () => { const c = A.explainCell(pass(), 0, 1, last(), 0), p = A.softmaxRow(c.scores.map(s => s * Math.sqrt(c.dk))); return [Math.max(...c.alphas), Math.max(...p)]; };
  const tile = (o, t, note) => () => { const s = text(write(o, NG)); return `<b>T = ${t}${note}</b><br>“… the model${s}${/\.$/.test(s) ? '' : '…'}”`; };
  const fits = s => { if (s.sn && A.scenario(s.sn)) return s.sn;            // the lesson of a scenario has its name
    const has = k => s[k] != null && s[k] !== ''; return { tour: 'tokens', block: 'block', lens: 'why', guess: 'start' }[s.mx] || ((has('t') && +s.t !== LAB.temperature) || has('k') || has('tp') ? 'sampling' : has('l') || has('h') || has('v') ? 'attention' : 'start'); };
  const T = {
    title: 'A small language model, from zero',
    lead: 'A generative pre-trained transformer (GPT) is the kind of model behind chatbots. The one in this lab is not GPT-2 or a chatbot. It is our own: tiny, built like GPT-2, and trained only on these course notes. But it is real, and you can look at every number in it. Six lessons follow one prompt through the model. The other seven each open a scenario of the lab.',
    ready,
    // the lab's settings → the lesson that fits them: first the tab, then the sampling settings, then the block and head
    lab: fits,
    lessons: [
      { id: 'start', short: 'Start here', title: 'What a GPT does', color: 'slate',
        def: 'A <b>GPT</b> is a program that reads a text and predicts which piece of text comes next. A piece is called a <b>token</b>. To write, it predicts one token, adds it, and starts again.',
        idea: 'It does not write a whole sentence at once. The same small question is asked again and again: <b>what comes next?</b> Longer answers grow one token at a time.',
        sym: '\\(t_i\\) is the token at position \\(i\\), counted from 0, and \\(n\\) is the number of tokens so far. \\(P(t_n\\mid\\dots)\\) is the probability of the next token, given all tokens before it. \\(u\\) is a random number. The <b>seed</b> decides which random numbers come, so the same seed writes the same text again. The lab has no control for the seed: our examples set it for you, and Reset picks a new one.',
        facts: [['Generative', 'it writes new text'], ['Pre-trained', 'its numbers were learned before you open the page, and they do not change here'], ['Transformer', 'the kind of network: attention and small networks, stacked in blocks (lessons 4 and 7)']],
        how: ['<b>Prompt and Run:</b> type a text or pick one. <b>Sample one</b> adds one token, <b>Greedy</b> adds the likeliest, <b>Generate</b> writes 32. <b>Reset</b> goes back to the prompt.', '<b>Picture:</b> read from left to right: every row is one token, from the text to the list of next tokens. Click the name of an earlier token to see the guess after it; “actual” marks what really came. New text still joins at the end.', '<b>Inspector:</b> click any part of the picture to see its formula with its real numbers. The buttons under Explain, below the picture, open the big ideas.', '<b>Tabs on top:</b> Tour walks through the model, Inside a block opens one block, Why this token explains the answer, and Guess first tests you.'],
        set: set({ seed: SEED }), run: 'Slow', watch: 'The model writes 32 tokens, one at a time. The new ones have a dashed edge, and the list at the right end of the picture shows what it expects next. Press Reset to go back to the prompt.',
        ask: ['Does it always write the same text?', () => `With the same prompt, settings and seed, yes. With another seed the random numbers change, and one different token early on can change all that follows. If you always take the likeliest token (Greedy), nothing is random. Then it writes “… the model${text(write(GREEDY, NG))}”.`] },

      { id: 'tokens', short: 'Tokens', title: 'From text to numbers: tokens and embeddings', color: 'blue',
        def: 'A <b>token</b> is a piece of text from a fixed list, the <b>vocabulary</b>: a word, a part of a word, or a mark such as a comma. An <b>embedding</b> is the list of numbers that stands for a token inside the model.',
        idea: 'A network can only calculate with numbers. So the text is cut into tokens by <b>byte-pair encoding (BPE)</b>, every token is looked up in a table, and its place in the text is added.',
        sym: '\\(E\\) is the token table and \\(\\mathbf e\\) one row of it. \\(\\mathbf p_i\\) is the row for position \\(i\\) in the second table. \\(\\mathbf x^{(0)}_i\\) is the vector that enters the first block; the 0 says that no block has worked on it yet. The <b>length</b> of a vector is the square root of the sum of its squared numbers. The lab writes it \\(\\lVert\\mathbf x\\rVert\\).',
        facts: () => { const t = model().tokenizer; return [['Vocabulary', `${t.size} tokens: ${t.nBase} single characters, ${t.merges.length} learned merges and one that stands for every unknown character, such as an emoji`], ['Window', `the model sees at most ${model().cfg.T} tokens; older ones are faded in the lab and no longer count`], ['Good at', 'new words: a word it never saw is built from smaller pieces, if it knows the characters', 'g'], ['Struggles with', 'questions about letters: one token hides its spelling', 'b']]; },
        set: set({ mx: 'tour' }), watch: 'Press Step › once: the Inspector shows how the last token was merged from characters. Press it again: token plus position. Replay walks through all stages.',
        ask: ['Why add the position?', () => 'Without it, the same token would enter the first block as the same vector wherever it stands, and it would ask the same question there. With the position added, a token at the start and the same token at the end are different to the model.'] },

      { id: 'pieces', scn: ['pieces'], short: 'Words into tokens', title: 'Why some words cost more tokens', color: 'teal',
        def: 'A <b>rare word</b> is not in the vocabulary, so it is written with several smaller tokens. A <b>frequent word</b> has a token of its own.',
        idea: 'It is like a set of rubber stamps. For words you need all day you have a whole stamp. Everything else you put together from stamps with a few letters. This way a short list of tokens can write any word.',
        sym: () => `The <b>vocabulary</b> is the fixed list of all ${model().cfg.V} tokens. It starts from single characters. Each later token joins two earlier ones, and the most frequent pairs were joined first.`,
        facts: [['Choose the size', 'a large vocabulary makes short token lists, but every token needs its own learned row'], ['Good at', 'never being stuck: a new word is just a longer list of tokens', 'g'], ['Struggles with', 'spelling, rhymes and arithmetic. The model does not see the letters inside a token, and it gets a long number in pieces.', 'b'], ['In practice', 'large models have tens of thousands of tokens or more, so more words fit into one']],
        set: scSet('pieces', 1), watch: 'The scenario “Words into tokens” is open with “butterfly”. The last four chips are this one word. Click the other versions and compare the number of chips. Click a chip to see how it was glued.',
        ask: ['Why is a number cut into its digits here?', () => 'This tokenizer never merges digits. So every number is written the same way, digit by digit, and the model has to learn only ten signs. Other tokenizers join two or three digits, which is shorter but gives the same digit a different token in different numbers.'] },

      { id: 'attention', short: 'Attention', title: 'Attention: looking back', color: 'purple',
        def: '<b>Attention</b> lets a token collect information from itself and the tokens before it. It decides how much to take from each one, and adds up what it takes. One such calculation is called a <b>head</b>.',
        idea: 'A token alone knows only itself. To predict what follows “the model”, it must know what came earlier. Here is head 2 of block 1, seen from the last token.',
        sym: '\\(\\mathbf y\\) is the token’s vector after layer norm (lesson 7). \\(W_Q\\), \\(W_K\\), \\(W_V\\) and \\(W_O\\) are learned tables. Every head has its own first three. \\(i\\) is the token that looks and \\(j\\) a token it looks at. The dot \\(\\cdot\\) multiplies two vectors number by number and adds. \\(d_k\\) is how many numbers a query has. \\(\\alpha_{ij}\\) is the <b>attention weight</b>.',
        facts: [['You choose', 'which <b>block</b> and <b>head</b> to look at, and under Look closer, below the picture, <b>Heat map</b> or <b>Text and arcs</b>'], ['How to read it', 'in the heat map each row is one token that looks, and strongly colored cells are where it looks. A strong line just below the diagonal means: mostly the token before.'], ['Good at', 'linking words that belong together, at any distance inside the window', 'g'], ['Be careful', 'a large weight says where a head looks, not why the model decides', 'b']],
        set: set({ h: 2 }), watch: 'Part 2 of the picture: the attention of head 2. The outlined row is the last token, and its numbers are percent. Click its most colored cell and read the score and the weight in the Inspector.',
        ask: ['Why divide by √d<sub>k</sub>?', () => { const [a, b] = noScale(); return `Adding up many products gives large scores, and softmax turns large differences into all or nothing. Without the division the largest weight here would be ${f(b, 3)} instead of ${f(a, 3)}. In training that would leave the other tokens almost no influence, so the head would learn slowly.`; }] },

      { id: 'context', scn: ['context'], short: 'Earlier words', title: 'How an earlier word changes the next one', color: 'blue',
        def: 'The <b>context</b> is everything the model has read before the place where it predicts. The same last word can lead to very different answers.',
        idea: 'Finish the phrase “salt and …”. Now finish “lost and …”. The last word is the same, but the word before it decides. The model does the same, and you can watch it change its mind on the way.',
        sym: '\\(\\mathbf e\\) is the row of a token in the token table. \\(\\alpha_{ij}\\) is the attention token \\(i\\) gives to token \\(j\\), as in lesson 4. The probability after each layer is read with the <b>logit lens</b> of the last lesson: stop there and ask what the model would say.',
        facts: () => [['What helps', 'words that often stand together in the training text'], ['Good at', 'phrases of this course: “precision and recall”, “queries, keys and values”', 'g'], ['Limit', `the model reads only the last ${model().cfg.T} tokens. What stood earlier cannot help.`, 'b'], ['For you', 'a prompt with the right hints gets a better answer, also from large models']],
        set: scSet('context', 1), watch: 'The scenario “Earlier words count” is open. The list at the right end of the picture shows that one token is far ahead. Click “No clear hint” and watch the lead vanish. The Inspector compares the three versions.',
        ask: ['Is it always one head that does the work?', () => { const q = sc('context', 1), a = q.F.layers[3].att.map(x => Math.round(100 * Math.max(...x.subarray((q.F.n - 1) * q.F.n, q.F.n * q.F.n)))); return `No. The largest weights of the four heads of block 4 at this place are ${a.map(v => v + '%').join(', ')}, and earlier blocks have prepared what they find there. We show the head with the clearest picture. A large weight is a hint, not a proof.`; }] },

      { id: 'heads', scn: ['heads'], short: 'Heads differ', title: 'Different heads, different habits', color: 'purple',
        def: 'Each <b>head</b> has its own learned tables, so each one develops its own habit of where to look.',
        idea: 'Think of a team reading the same text. One person always checks the word before, another one keeps the whole sentence in view. Together they notice more than one reader could.',
        sym: '\\(\\alpha_{i,\\,i-1}\\) is the attention token \\(i\\) gives to the token just before it. \\(n\\) is the number of tokens. The first token has nothing before it, so the average runs over the other \\(n-1\\).',
        facts: [['You choose', 'the head beside the word “head” in the picture. A click on a slim card opens another block. <b>Block</b> and <b>Head</b> under Look closer do the same.'], ['Previous token', 'useful to put the pieces of a word together, such as “go” and “es”', 'g'], ['Be careful', 'a habit is an average. On another text the same head can behave differently.', 'b'], ['In large models', 'people have found heads for many jobs, for example some that look for an earlier copy of the same word. In this tiny model we found no such head.']],
        set: scSet('heads', 1), watch: 'The scenario “Heads differ” is open with a head that looks far back. Click “Previous token” and compare the two maps. The table in the Inspector shows this share for all heads.',
        ask: ['Could you leave out a head?', () => 'Often one head can be switched off and the model gets only a little worse, because others do similar work. But you cannot know this from its map. You have to switch it off and measure.'] },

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
        facts: [['You choose', '<b>T</b> with its slider under Run. Beside it, cut by <b>Top-k</b>, <b>Top-p</b>, <b>Both</b> or <b>No cut</b>, with a slider for k and one for p.'], ['How to pick', 'T = 0.8 with k = 40 and p = 0.95 is a common start, and our lessons use it. The lab opens with T = 0.3, because a model this tiny soon drifts. Lower T or p when the text drifts, raise them when it repeats itself.'], ['Low T', 'safe and steady, but it soon repeats itself', 'g'], ['High T', 'surprising, but words and sentences fall apart', 'b']],
        how: [tile(GREEDY,'0', ' (greedy)'), tile(Object.assign({}, LAB, { temperature: 0.3 }), '0.3', ' (the lab opens with it)'), tile(LAB, '0.8', ' (used in our lessons)'), tile(Object.assign({}, LAB, { temperature: 1.5 }), '1.5', '')],
        note: `The four texts: the same prompt, seed ${SEED}, k = 40 and p = 0.95, Avoid repeats on, only T differs. Another seed can change the last three. The greedy text stays the same.`,
        set: set({ seed: SEED, k: 5, tp: 0.9 }), watch: 'The right end of the picture: four tokens are left. Solid is after the cuts, dashed is before. Move the sliders for the temperature, k and p and see which tokens are cut. Sample one draws a token.',
        ask: ['What does the Entropy tile say?', () => `How unsure the choice is, in nats. It is 0 when only one token is possible and grows when many tokens have similar chances. For this prompt it is ${f(A.entropy(dist(CUT).final))} with k = 5 and p = 0.9, and ${f(A.entropy(dist(LAB).final))} with T = 0.8, k = 40 and p = 0.95.`] },

      { id: 'temp', scn: ['temp'], short: 'Temperature', title: 'What temperature really does', color: 'orange',
        def: 'The <b>temperature</b> T divides all scores before they become probabilities. It does not change what the model knows, only how bold you are when you draw.',
        idea: 'Below 1 the leader pulls away: the rich get richer. Above 1 the field moves together, and outsiders get their chance. At T = 1 you get the probabilities the model has learned.',
        sym: '\\(z_1\\) and \\(z_2\\) are the scores of the best and the second-best token, \\(p_1\\) and \\(p_2\\) their probabilities. \\(e\\approx 2.718\\). Softmax turns a <b>difference</b> of scores into a <b>ratio</b> of probabilities.',
        facts: [['You choose', '<b>Temperature T</b> under Run, from 0 to 2'], ['Low T', 'for one right answer: code, facts, short replies', 'g'], ['High T', 'for many good answers: ideas, stories. Too high gives nonsense.', 'b'], ['T = 0', 'a special case: always the top token, no draw (<b>greedy</b>)']],
        set: scSet('temp', 0), watch: 'The scenario “Temperature” is open with T = 0.3, and no other cuts. Click the versions from cold to hot. The favorite stays the same, but its bar shrinks. Press Sample one a few times at T = 2.',
        ask: ['Can temperature change which token is the likeliest?', () => 'No. Dividing all scores by the same positive number keeps their order. Only the distances change. So with T = 0.3 and with T = 2 the same token is on top, but at T = 2 it is drawn far less often.'] },

      { id: 'cuts', scn: ['cuts'], short: 'Top-k or top-p', title: 'Cutting the tail: top-k and top-p', color: 'gold',
        def: '<b>Top-k</b> keeps a fixed number of tokens. <b>Top-p</b> keeps a fixed amount of probability, however many tokens that takes.',
        idea: 'You invite guests to a table. Top-k says: five chairs, always. Top-p says: enough chairs for nine tenths of those who want to come. On a quiet day that is one chair, on a busy day more than a hundred.',
        sym: '\\(p_{(r)}\\) is the probability at rank \\(r\\), so \\(p_{(1)}\\) belongs to the likeliest token. \\(m\\) is the number of tokens top-p keeps: the smallest one whose sum reaches \\(p\\). Here T = 1.',
        facts: [['You choose', '<b>Top-k</b>, <b>Top-p</b>, <b>Both</b> or <b>No cut</b> beside the temperature. The lab applies the temperature first, then k, then p.'], ['Top-k', 'simple, but five can be too few or too many'], ['Top-p', 'follows how sure the model is', 'g'], ['No cut', 'every token can be drawn, also the silliest one', 'b']],
        set: scSet('cuts', 1), watch: 'The scenario “Top-k or top-p” is open: many tokens fit, and top-p keeps more than a hundred of them. Click “One fits, p = 0.9”: only one is left. The number under each version says how many tokens stay.',
        ask: ['Why not always take p = 1, so nothing is lost?', () => { const r = sc('cuts', 0), D = A.distribution(r.z, { temperature: 1, topK: 0, topP: 1 }), t = 1 - sum(D.order.slice(0, 100).map(id => D.final[id])); return `Because the tail is long. After “${r.o.pr}” the tokens from rank 101 on hold ${pct(t)} together. So about one draw in ${f(1 / t, 0)} would take one of them, and a single silly token can throw the whole text off course.`; }] },

      { id: 'loop', scn: ['loop'], short: 'Loops and nonsense', title: 'Why a model repeats itself', color: 'rose',
        def: 'A <b>loop</b> is a text that says the same thing again and again. It happens easily when the likeliest token is always taken.',
        idea: 'Imagine a walker who takes the widest path at every crossing. Once they come back to a crossing they know, they walk in circles forever. A little chance breaks the circle. Too much chance leads into the bushes.',
        sym: '\\(\\arg\\max_w z_w\\) means: the token \\(w\\) with the highest score. A <b>run of four</b> is four tokens in a row. The lab counts the written tokens that end such a run for the second time.',
        facts: [['Sign', 'the same phrase within a few lines'], ['What helps', 'T around 0.8 together with top-k or top-p', 'g'], ['Also helps', '<b>Avoid repeats</b> under Run: no longer word twice in a sentence, and no run of three tokens again. Chatbots often lower the score of tokens they already wrote.', 'g'], ['Too much', 'T = 2 without cuts: no loops, but many words that do not exist', 'b']],
        set: scSet('loop', 0), watch: 'The scenario “Loops and nonsense” is open. Press “Compare all”. The Inspector shows the four texts, with the repeated tokens marked.',
        ask: ['Are large models safe from loops?', () => 'They loop less often, but it still happens, mostly with greedy decoding and long outputs. That is why chatbots normally draw with some chance.'] },

      { id: 'surprise', scn: ['surprise'], short: 'Known and unknown', title: 'Measuring surprise: perplexity', color: 'green',
        def: '<b>Perplexity</b> says how surprised a model is by a text. It is the usual score of a language model: lower is better.',
        idea: 'Read a sentence aloud and stop before every word. Can your friend guess it? With a text they know, almost always. With a text from another world they are lost. Perplexity puts a number on it: how many equally likely choices the guess feels like.',
        sym: '\\(P(t_i\\mid\\dots)\\) is the chance of token \\(t_i\\) before it is read. \\(\\ln\\) is the natural logarithm and \\(s_i\\) the surprise, in <b>nats</b>. The average surprise is also the <b>loss</b> the model was trained to lower.',
        facts: () => [['You choose', '<b>Under each token</b>: its number or its chance'], ['Colors', 'green: 20% or more, yellow: 2 to 20%, red: less than 2%'], ['This model', `on course text kept back from training its perplexity is ${f(model().info.valPerplexity, 1)}`, 'g'], ['Be careful', 'compare only models with the same tokens. A low number does not mean that a text is true.', 'b']],
        set: scSet('surprise', 0), watch: 'The scenario “Known and unknown” is open. Under each token stands its chance. Click “Same words, mixed” and see the colors turn red. Then type a sentence of your own.',
        ask: ['Is a model with low perplexity a good assistant?', () => 'Not yet. It is good at guessing the next piece of a text. To follow instructions and answer questions it is trained further, with examples of good answers. But without good guessing, that second step has nothing to build on.'] },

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
    words: [['token', 'a piece of text from the vocabulary: a word, a part of a word, or a mark'], ['prompt', 'the text you give the model'], ['vocabulary', 'the fixed list of all tokens'], ['byte-pair encoding (BPE)', 'builds tokens by merging frequent pairs of pieces'], ['merge rank', 'the order in which a merge was learned; low ranks go first'], ['embedding', 'the vector that stands for a token or a position'], ['vector', 'a list of numbers'], ['‖x‖, length', 'the size of a vector'], ['dimension', 'one place in a vector'], ['cosine', 'how much two vectors point the same way, from −1 to 1'], ['model sees, window', 'how many of the last tokens the model can read'], ['pass', 'one run through the whole model; the tile shows its time in milliseconds (ms)'], ['query, key, value (Q, K, V)', 'what a token looks for, what it offers, and what it hands over'], ['head', 'one attention calculation; four run side by side in a block'], ['causal mask', 'hides later tokens, so the model cannot peek at the answer'], ['attention weight', 'the share of attention one token gives another'], ['heat map', 'a table drawn as colored cells'], ['concat', 'writing the outputs of the heads one after another'], ['block', 'layer norm, attention, add, layer norm, MLP, add'], ['layer norm (LN)', 'brings the numbers of a vector to a standard size'], ['pre-layer-norm', 'the layer norm stands before attention and before the MLP, not after them'], ['frozen scale σ', 'the spread that the final layer norm divides by, held at its real value to split the score'], ['saturate', 'softmax gives almost everything to one token'], ['gain and bias','learned numbers that multiply and shift'], ['multilayer perceptron (MLP)', 'a small network with one hidden layer'], ['GELU', 'the curve that bends the hidden units'], ['hidden unit', 'one number in the middle of the MLP'], ['residual stream', 'the vector of a token that every layer adds to; the line of its row'], ['⊕', 'the place where a result is added to the stream'], ['logit', 'the score of a token before softmax'], ['softmax', 'turns scores into probabilities that add up to 1'], ['temperature', 'below 1 sharpens the probabilities, above 1 flattens them'], ['greedy', 'always take the likeliest token'], ['tail', 'the many unlikely tokens behind the few likely ones'], ['context', 'the text the model has read before the place where it predicts'], ['loop', 'a text that repeats the same words again and again'], ['surprise', 'minus the logarithm of the chance; large when something unlikely happens'], ['entropy, nats', 'how unsure a choice is; a nat is its unit'], ['seed', 'the start value of the random numbers'], ['logit lens', 'reading the prediction before the model is finished'], ['target', 'the token you want explained'], ['rival', 'the best token other than the target'], ['weight tying', 'the token table is also the output layer'], ['parameter', 'a learned number of the model'], ['held-out loss', 'the average surprise on text not used for training'], ['perplexity', 'the same, as a number of equally likely choices']]
  };
  T.lessons.forEach(l => { l.steps = () => once('steps ' + l.id, STEPS[l.id]); });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  const TEXTS = [LAB, GREEDY,Object.assign({}, LAB, { temperature: 0.3 }), Object.assign({}, LAB, { temperature: 1.5 })];
  T.warm = [model, pass, lens, lead, stats].concat(TEXTS.flatMap(o => [3, 6, 9, NG].map(n => () => write(o, n))), T.lessons.map(l => l.steps));
  T._check = { STEPS, write, dist, lens, lead, stats, model, pass, ids, LAB, CUT, TEXTS, NG, SEED, PROMPT };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).gpt = T;
})();
