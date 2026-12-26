/* Playgrounds · Retrieval and RAG lab: the lab's math (pure, no DOM). In node: require this file (it loads ../widgets-ch13d.js
   for its side effect and reads globalThis.Widgets.c13dlib). In the browser: window.PGA.rag.

   The tokenizer, BM25, reciprocal rank fusion and both splitters are section 13.4's (c13dlib), used unchanged.
     PAGES, QS            the made-up makerspace handbook (13.4's, longer) and the test questions with their answer sentences
     corpus(pages)        pages as words, each word with its sentence
     split(C, o)          chunks { i, p (page), a, b (word range), text }; a chunk never crosses a page
     index(chunks)        term counts, BM25 pieces and TF-IDF rows (scikit-learn's TfidfVectorizer defaults: smooth idf, length 1)
     lsa(ix)              truncated SVD of the TF-IDF rows X = U S V'; a chunk's coordinates are x V = u S, a query's are q V
     search(ix, q, o)     [{ i, s }] best first; o.method: bm25, tfidf, lsa, hybrid; o.sim: cos, dot, dist
     prompt(...)          the prompt, filled in rank order until the next chunk does not fit the token budget
     answer(...)          the best-matching sentence of the prompt, or "not found"; no language model
     held, metrics, evaluate   evidence is counted by source sentence, so overlapping copies count once
   A query or chunk without a known word has a zero vector: it matches nothing (similarity 0 by definition, not returned). */
(function (root, factory) {
  const node = typeof module !== 'undefined' && module.exports;
  let L;
  if (node) { require('../widgets-ch13d.js'); L = globalThis.Widgets.c13dlib; } else L = root.Widgets && root.Widgets.c13dlib;
  const M = node ? require('./pgmath.js') : root.PGM;
  const A = factory(L, M);
  if (node) module.exports = A; else { root.PGA = root.PGA || {}; root.PGA.rag = A; }
})(typeof window !== 'undefined' ? window : globalThis, function (L, M) {
  'use strict';
  const A = { L }, EPS = 1e-10;

  /* ---------------- the handbook ---------------- */
  // topic: 0 access and rules, 1 laser cutter, 2 3D printers, 3 other machines and benches
  A.TOPICS = ['Access and rules', 'Laser cutter', '3D printers', 'Other tools'];
  A.PAGES = [
    { t: 'Opening hours', c: 0, s: ['The workshop is shared by students, staff and guests.', 'It is open 9 am to 9 pm on weekdays and 10 am to 4 pm on Saturdays.', 'It is closed on Sundays and university holidays.', 'The last job on any machine must start one hour before closing time.', 'A staff member sits at the front desk whenever the doors are open.'] },
    { t: 'Training', c: 0, s: ['Before you use any machine, complete the online safety module and a 30-minute hands-on session with a staff member.', 'The online module takes about 40 minutes and ends with a short quiz.', 'Your badge then unlocks the machines you were trained on.', 'Training is valid for one year, and after that you repeat only the quiz.'] },
    { t: 'Laser cutter: bookings', c: 1, s: ['The laser cutter is in room 114.', 'Book it on the reservation page in blocks of up to two hours per day.', 'Bookings open seven days ahead, and a booking is released if you are 15 minutes late.', 'Cancel a reservation you do not need, so that someone else can take the time.'] },
    { t: 'Laser cutter: materials', c: 1, s: ['Acrylic, plywood up to 6 mm, cardboard and leather are allowed.', 'Ask staff before you cut any other sheet, and bring its label if you are not sure what it is.', 'PVC and vinyl are banned because they release chlorine gas when cut.', 'Chlorine harms your lungs and corrodes the machine.', 'Foam needs approval from staff, because it melts and catches fire.'] },
    { t: 'Laser cutter: safe use', c: 1, s: ['Turn on the air assist before every job.', 'Never leave the laser cutter running unattended, and keep the lid closed while it cuts.', 'If a fire starts, keep the lid closed, press the red stop button and call staff.', 'After the last cut, wait one minute before you open the lid, so that the fan can clear the smoke.'] },
    { t: '3D printers: starting a print', c: 2, s: ['Eight 3D printers stand along the window of room 112.', 'Export your model as an STL file and slice it with the software on the shared computers.', 'A print of up to six hours can start at any time.', 'A longer print needs approval from staff and must start before noon.'] },
    { t: '3D printers: first layer', c: 2, s: ['If a print does not stick to the bed, clean the build plate with isopropyl alcohol, re-level the bed and print the first layer more slowly.', 'A brim holds down parts with a small base.', 'Corners that curl up usually mean that the bed is too cold.', 'Stay with the printer until the first layer is finished.'] },
    { t: '3D printers: error codes', c: 2, s: ['The printer shows a code when it stops.', 'Error E-217 means the nozzle temperature sensor is out of range.', 'Switch the printer off, let it cool down and report it to staff.', 'Error E-104 means the filament ran out, and you may load a new spool yourself.', 'Do not try to repair a printer yourself.'] },
    { t: 'Filament and scrap', c: 2, s: ['PLA filament is free for course projects.', 'PETG and TPU filament can be bought at the front desk.', 'Return open spools to the dry cabinet, because damp filament prints badly.', 'Scrap acrylic and plywood in the blue bins is free for everyone.'] },
    { t: 'Soldering bench', c: 3, s: ['Turn on the fume extractor before soldering and return the iron to its stand.', 'Lead-free solder is provided at every bench.', 'Wash your hands when you finish.', 'Two oscilloscopes are in the gray cabinet, and you sign the log when you borrow one.'] },
    { t: 'Milling machine', c: 3, s: ['The milling machine cuts wood, foam and soft plastics, and never steel.', 'Wear safety glasses and tie back long hair.', 'Clamp the work at two points and remove the key from the chuck.', 'A staff member must be in the room while the spindle turns.'] },
    { t: 'Costs', c: 0, s: ['Machine time is free for coursework.', 'A personal project costs 4 dollars per machine hour.', 'Pay by card at the front desk, because cash is not accepted.', 'Credit you do not use is refunded at the end of the year.'] },
    { t: 'Guests, food and storage', c: 0, s: ['Each member may bring one guest, who stays with the member and may not operate machines.', 'Drinks with a lid are fine at the tables, but no food or open cups are allowed near a machine.', 'Project shelves are free for 14 days, and every box needs a label with your name and the date.', 'Boxes without a label are recycled.'] },
    { t: 'Accidents', c: 0, s: ['Report every injury to staff, even a small cut or burn.', 'The first-aid kit and the eyewash station are next to the door of room 112.', 'Hold a burn under cool running water for 20 minutes.', 'If the alarm sounds, stop your machine, leave by the nearest exit and meet at the bicycle racks.'] }
  ];
  // spans: the answer sentences as [page, sentence]; kind: how the question relates to the handbook's words
  A.QS = [
    { id: 'banned', q: 'Which materials are banned from the laser cutter?', spans: [[3, 2]], kind: 'words' },
    { id: 'book', q: 'How long can I book the laser cutter?', spans: [[2, 1]], kind: 'words' },
    { id: 'code', q: 'E-217', spans: [[7, 1]], kind: 'code' },
    { id: 'stick', q: "Why won't my model stay attached during printing?", spans: [[6, 0]], kind: 'para' },
    { id: 'sunday', q: 'Is the makerspace open on Sundays?', spans: [[0, 2]], kind: 'words' },
    { id: 'late', q: 'What happens to my booking if I am late?', spans: [[2, 2]], kind: 'words' },
    { id: 'petg', q: 'Where can I get PETG filament?', spans: [[8, 1]], kind: 'words' },
    { id: 'fire', q: 'What should I do if the sheet in the laser cutter starts to burn?', spans: [[4, 2]], kind: 'para' },
    { id: 'first', q: 'What must I complete and turn on before my first job on the laser cutter?', spans: [[1, 0], [4, 0]], kind: 'two' },
    { id: 'lunch', q: 'Can I eat lunch next to a machine?', spans: [[12, 1]], kind: 'para' },
    { id: 'cost', q: 'What is the price of machine time for a personal project?', spans: [[11, 1]], kind: 'words' },
    { id: 'night', q: 'Can a print run overnight?', spans: [[5, 3]], kind: 'para' },
    { id: 'dog', q: 'Can I bring my dog to the makerspace?', spans: [], kind: 'none' }
  ];
  A.KIND = { words: 'shares words with its answer', code: 'an exact code', para: 'says it in other words', two: 'needs two sentences', none: 'not in the handbook', own: 'your own question' };
  A.METHODS = { bm25: 'BM25 (keywords)', tfidf: 'TF-IDF cosine', lsa: 'Latent semantic analysis (LSA)', hybrid: 'Hybrid: BM25 + LSA' };
  A.INSTRUCTION = 'Answer only from the sources below and cite them as [n]. If they do not contain the answer, say so.';

  /* ---------------- text ---------------- */
  A.corpus = pages => {
    const P = pages.map(p => { const words = L.words(p.s); return { t: p.t, c: p.c || 0, s: p.s, words, n: words.length }; });
    let at = 0; P.forEach(p => { p.at = at; at += p.n; });
    return { pages: P, n: at };
  };
  // the word range [a, b) of sentence j of page p
  A.sentence = (C, p, j) => { const w = C.pages[p].words; let a = -1, b = -1; w.forEach((o, i) => { if (o.s === j) { if (a < 0) a = i; b = i + 1; } }); return { p, a, b, j }; };
  A.spansOf = (C, q) => (q.spans || []).map(([p, j]) => A.sentence(C, p, j));
  A.text = (C, p, a, b) => C.pages[p].words.slice(a, b).map(o => o.w).join(' ');
  // pasted text: a blank line starts a new part; sentences end at . ! or ? followed by a space, or at a line break
  A.MAXW = 1500;
  A.fromText = raw => {
    let left = A.MAXW, cutOff = false;
    const pages = [];
    String(raw || '').replace(/\r\n?/g, '\n').split(/\n[ \t]*\n+/).forEach(block => {
      const s = [];
      block.split('\n').forEach(line => (line.replace(/\s+/g, ' ').trim().match(/.+?(?:[.!?]["”’)]?(?=\s)|$)/g) || []).forEach(x => {
        let w = x.trim().split(' ').filter(Boolean); if (!w.length) return;
        if (w.length > left) { w = w.slice(0, left); cutOff = true; }
        left -= w.length; if (w.length) s.push(w.join(' '));
      }));
      if (s.length) pages.push({ t: 'Part ' + (pages.length + 1), c: 0, s });
    });
    return { pages, words: A.MAXW - left, cutOff };
  };
  // where a pasted answer stands in the text, as a word range of one page (null: not found)
  A.find = (C, str) => {
    const norm = s => s.toLowerCase().replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, '') || s, t = String(str || '').replace(/\s+/g, ' ').trim().split(' ').map(norm).filter(Boolean);
    if (!t.length) return null;
    for (let p = 0; p < C.pages.length; p++) { const w = C.pages[p].words.map(o => norm(o.w)); for (let a = 0; a + t.length <= w.length; a++) if (t.every((x, k) => w[a + k] === x)) return { p, a, b: a + t.length, j: C.pages[p].words[a].s }; }
    return null;
  };
  // the tokenizer of c13dlib with the place of every word: [{ a, b, w, stop }]
  A.marks = s => {
    const low = String(s).replace(/[A-Z]/g, c => c.toLowerCase()).replace(/’/g, "'"), re = /[a-z0-9]+(?:['-][a-z0-9]+)*/g, out = []; let m;
    while ((m = re.exec(low))) out.push({ a: m.index, b: m.index + m[0].length, w: m[0], stop: !L.tokens(m[0]).length });
    return out;
  };

  /* ---------------- chunks ---------------- */
  // o: { mode: 'fixed' | 'sent', size, overlap }. The overlap is kept at half the size at most, so every chunk moves on.
  A.clampOv = (size, ov) => Math.max(0, Math.min(ov, Math.floor(size / 2)));
  A.split = (C, o) => {
    const ov = A.clampOv(o.size, o.overlap), out = [];
    C.pages.forEach((P, p) => (o.mode === 'sent' ? L.chunkSent(P.s, o.size, ov) : L.chunkFixed(P.n, o.size, ov)).forEach(([a, b]) => out.push({ i: out.length, p, a, b, text: A.text(C, p, a, b) })));
    return out;
  };
  // how much of an answer sentence a chunk holds: 'whole', 'part' or 'none'
  A.holds = (c, s) => (c.p !== s.p || c.b <= s.a || c.a >= s.b ? 'none' : c.a <= s.a && c.b >= s.b ? 'whole' : 'part');

  /* ---------------- the index: BM25 pieces and TF-IDF rows ---------------- */
  A.index = chunks => {
    const texts = chunks.map(c => c.text), toks = texts.map(L.tokens), N = chunks.length, vocab = [], at = new Map(), df = [];
    toks.forEach(t => new Set(t).forEach(w => { if (!at.has(w)) { at.set(w, vocab.length); vocab.push(w); df.push(0); } df[at.get(w)]++; }));
    const idf = df.map(n => Math.log((1 + N) / (1 + n)) + 1), avg = N ? toks.reduce((s, t) => s + t.length, 0) / N : 0;
    const ix = { chunks, texts, toks, N, vocab, at, df, idf, avg };
    ix.X = toks.map(t => unit(count(ix, t)));
    ix.sent = null;
    return ix;
  };
  function count(ix, toks) { const v = new Float64Array(ix.vocab.length); toks.forEach(w => { const j = ix.at.get(w); if (j !== undefined) v[j] += ix.idf[j]; }); return v; }
  function unit(v) { let s = 0; for (const x of v) s += x * x; if (s > 0) { s = Math.sqrt(s); for (let j = 0; j < v.length; j++) v[j] /= s; } return v; }
  // TF-IDF vector of a query, with the vocabulary and the idf of the chunks: words the index never saw are dropped
  A.qvec = (ix, q) => unit(count(ix, L.tokens(q)));
  A.known = (ix, q) => { const t = [...new Set(L.tokens(q))]; return { all: t, known: t.filter(w => ix.at.has(w)), unknown: t.filter(w => !ix.at.has(w)) }; };
  const K1 = 1.2, B = 0.75;
  A.bidf = (N, n) => Math.log(1 + (N - n + 0.5) / (n + 0.5));
  // the terms of one BM25 score; their sum is c13dlib.bm25's score of that chunk
  A.bm25Terms = (ix, q, i) => {
    const d = ix.toks[i];
    return [...new Set(L.tokens(q))].map(w => { const f = d.filter(x => x === w).length, n = ix.at.has(w) ? ix.df[ix.at.get(w)] : 0, idf = A.bidf(ix.N, n); return { w, f, n, idf, len: d.length, s: f ? idf * f * (K1 + 1) / (f + K1 * (1 - B + B * d.length / ix.avg)) : 0 }; });
  };

  /* ---------------- latent semantic analysis: truncated SVD ---------------- */
  // X = U S V' from the eigenvectors of the smaller Gram matrix. Singular values below 1e-6 of the largest are dropped, so the
  // rank is the numerical rank. Signs: the largest entry (in size) of each column of V is positive.
  A.svd = X => {
    const n = X.length, m = n ? X[0].length : 0; if (!n || !m) return { S: [], V: [], rank: 0 };
    const left = n <= m, d = left ? n : m, G = Array.from({ length: d }, () => new Array(d).fill(0));
    if (left) for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { let s = 0; const a = X[i], b = X[j]; for (let k = 0; k < m; k++) s += a[k] * b[k]; G[i][j] = G[j][i] = s; }
    else for (const r of X) for (let i = 0; i < m; i++) if (r[i]) for (let j = 0; j < m; j++) G[i][j] += r[i] * r[j];
    const E = eigh(G), S = [], V = [], top = Math.max(0, E.values[0] || 0);
    for (let c = 0; c < d; c++) {
      if (!(E.values[c] > 1e-12 * top) || !(top > 0)) break;
      const sg = Math.sqrt(E.values[c]); let v;
      if (left) { v = new Float64Array(m); for (let i = 0; i < n; i++) { const u = E.vectors[i][c] / sg; if (u) for (let k = 0; k < m; k++) v[k] += u * X[i][k]; } } else v = Float64Array.from(E.vectors, r => r[c]);
      let big = 0; for (let k = 1; k < m; k++) if (Math.abs(v[k]) > Math.abs(v[big]) + 1e-9) big = k;
      if (v[big] < 0) for (let k = 0; k < m; k++) v[k] = -v[k];
      S.push(sg); V.push(v);      // V[c] is the c-th right singular vector
    }
    return { S, V, rank: S.length };
  };
  // eigenvalues (descending) and eigenvectors (columns) of a symmetric matrix: Householder tridiagonal form, then implicit QL
  // (the classic tred2 / tql2 pair). For 150 chunks it is much faster than PGM.eigSym's Jacobi rotations.
  function eigh(A0) {
    const n = A0.length, V = A0.map(r => Float64Array.from(r)), d = new Float64Array(n), e = new Float64Array(n);
    for (let j = 0; j < n; j++) d[j] = V[n - 1][j];
    for (let i = n - 1; i > 0; i--) {
      let scale = 0, h = 0; for (let k = 0; k < i; k++) scale += Math.abs(d[k]);
      if (scale === 0) { e[i] = d[i - 1]; for (let j = 0; j < i; j++) { d[j] = V[i - 1][j]; V[i][j] = 0; V[j][i] = 0; } } else {
        for (let k = 0; k < i; k++) { d[k] /= scale; h += d[k] * d[k]; }
        let f = d[i - 1], g = Math.sqrt(h); if (f > 0) g = -g;
        e[i] = scale * g; h -= f * g; d[i - 1] = f - g; for (let j = 0; j < i; j++) e[j] = 0;
        for (let j = 0; j < i; j++) { f = d[j]; V[j][i] = f; g = e[j] + V[j][j] * f; for (let k = j + 1; k <= i - 1; k++) { g += V[k][j] * d[k]; e[k] += V[k][j] * f; } e[j] = g; }
        f = 0; for (let j = 0; j < i; j++) { e[j] /= h; f += e[j] * d[j]; }
        const hh = f / (h + h); for (let j = 0; j < i; j++) e[j] -= hh * d[j];
        for (let j = 0; j < i; j++) { f = d[j]; g = e[j]; for (let k = j; k <= i - 1; k++) V[k][j] -= f * e[k] + g * d[k]; d[j] = V[i - 1][j]; V[i][j] = 0; }
      }
      d[i] = h;
    }
    for (let i = 0; i < n - 1; i++) {
      V[n - 1][i] = V[i][i]; V[i][i] = 1; const h = d[i + 1];
      if (h !== 0) { for (let k = 0; k <= i; k++) d[k] = V[k][i + 1] / h; for (let j = 0; j <= i; j++) { let g = 0; for (let k = 0; k <= i; k++) g += V[k][i + 1] * V[k][j]; for (let k = 0; k <= i; k++) V[k][j] -= g * d[k]; } }
      for (let k = 0; k <= i; k++) V[k][i + 1] = 0;
    }
    for (let j = 0; j < n; j++) { d[j] = V[n - 1][j]; V[n - 1][j] = 0; }
    V[n - 1][n - 1] = 1; e[0] = 0;
    for (let i = 1; i < n; i++) e[i - 1] = e[i]; e[n - 1] = 0;
    let f = 0, tst = 0;
    for (let l = 0; l < n; l++) {
      tst = Math.max(tst, Math.abs(d[l]) + Math.abs(e[l])); let m = l; while (m < n - 1 && Math.abs(e[m]) > 2.3e-16 * tst) m++;
      if (m > l) {
        let it = 0;
        do {
          let g = d[l], p = (d[l + 1] - g) / (2 * e[l]), r = Math.hypot(p, 1); if (p < 0) r = -r;
          d[l] = e[l] / (p + r); d[l + 1] = e[l] * (p + r); const dl1 = d[l + 1]; let h = g - d[l]; for (let i = l + 2; i < n; i++) d[i] -= h; f += h;
          p = d[m]; let c = 1, c2 = 1, c3 = 1, s = 0, s2 = 0; const el1 = e[l + 1];
          for (let i = m - 1; i >= l; i--) {
            c3 = c2; c2 = c; s2 = s; g = c * e[i]; h = c * p; r = Math.hypot(p, e[i]); e[i + 1] = s * r; s = e[i] / r; c = p / r; p = c * d[i] - s * g; d[i + 1] = h + s * (c * g + s * d[i]);
            for (let k = 0; k < n; k++) { h = V[k][i + 1]; V[k][i + 1] = s * V[k][i] + c * h; V[k][i] = c * V[k][i] - s * h; }
          }
          p = -s * s2 * c3 * el1 * e[l] / dl1; e[l] = s * p; d[l] = c * p;
        } while (Math.abs(e[l]) > 2.3e-16 * tst && ++it < 60);
      }
      d[l] += f; e[l] = 0;
    }
    const idx = Array.from(d, (_, i) => i).sort((i, j) => d[j] - d[i]);
    return { values: idx.map(i => d[i]), vectors: V.map(r => idx.map(i => r[i])) };
  }
  A.eigh = eigh;
  // the decomposition is computed once per index, with every dimension; a search uses the first K of them
  A.lsa = ix => { if (!ix.sv) { const z = A.svd(ix.X); z.C = ix.X.map(x => z.V.map(v => dot(x, v))); ix.sv = z; } return ix.sv; };
  function dot(a, b) { let s = 0; for (let j = 0; j < a.length; j++) s += a[j] * b[j]; return s; }
  A.dims = (ix, K) => Math.max(1, Math.min(K, Math.max(1, A.lsa(ix).rank)));
  A.fold = (ix, q) => { const v = A.qvec(ix, q); return A.lsa(ix).V.map(c => dot(v, c)); };

  /* ---------------- similarity and search ---------------- */
  const len = v => Math.sqrt(dot(v, v));
  // larger is closer for cos and dot; for dist the score is the distance and smaller is closer
  A.simOf = (q, x, sim) => { if (sim === 'dot') return dot(q, x); if (sim === 'dist') { let s = 0; for (let j = 0; j < q.length; j++) s += (q[j] - x[j]) ** 2; return Math.sqrt(s); } const a = len(q), b = len(x); return a > EPS && b > EPS ? dot(q, x) / (a * b) : 0; };
  // the vectors a method compares: TF-IDF rows, or the first K latent coordinates
  A.vectors = (ix, q, method, K) => {
    if (method !== 'lsa') return { q: A.qvec(ix, q), X: ix.X };
    const k = A.dims(ix, K); return { q: A.fold(ix, q).slice(0, k), X: A.lsa(ix).C.map(r => r.slice(0, k)) };
  };
  function byVec(ix, q, method, K, sim) {
    const Z = A.vectors(ix, q, method, K); if (!(len(Z.q) > EPS)) return [];      // no known word: a zero vector matches nothing
    const out = []; Z.X.forEach((x, i) => { if (len(x) > EPS && (method === 'lsa' || dot(Z.q, x) > 0)) out.push({ i, s: A.simOf(Z.q, x, sim || 'cos') }); });
    // equal scores (to rounding) keep the order of the handbook
    const sg = sim === 'dist' ? -1 : 1, key = o => Math.round(o.s * 1e10) * sg;
    return out.sort((a, b) => key(b) - key(a) || a.i - b.i);
  }
  A.RRF = 60;
  A.search = (ix, q, o) => {
    if (!ix.N) return [];
    if (o.method === 'bm25') return L.bm25(q, ix.texts);
    if (o.method === 'hybrid') return L.rrf([A.search(ix, q, { method: 'bm25' }), A.search(ix, q, { method: 'lsa', K: o.K })].map(l => l.map(r => r.i)), A.RRF);
    return byVec(ix, q, o.method, o.K, o.sim);
  };

  /* ---------------- the prompt ---------------- */
  // tokens by a rule of thumb: 4 tokens for every 3 words of English, rounded up per piece
  A.tok = s => Math.ceil(String(s).split(/\s+/).filter(Boolean).length * 4 / 3 - 1e-9);
  A.srcLine = (C, c, n) => `[${n}] ${C.pages[c.p].t}: ${c.text}`;
  // chunks enter in rank order; the first one that does not fit ends the filling, and nothing after it is tried
  A.prompt = (C, chunks, list, k, budget, q) => {
    const base = A.tok(A.INSTRUCTION) + A.tok('Question: ' + q), items = []; let used = base, open = true;
    list.slice(0, k).forEach((r, j) => { const line = A.srcLine(C, chunks[r.i], j + 1), t = A.tok(line), ok = open && used + t <= budget; if (ok) used += t; else open = false; items.push({ i: r.i, n: j + 1, line, tok: t, in: ok, after: used, need: used + (ok ? 0 : t) }); });
    return { base, inst: A.tok(A.INSTRUCTION), ques: A.tok('Question: ' + q), items, used, n: items.filter(x => x.in).length };
  };
  // the stand-in for a language model: every sentence (or cut piece) of the sources gets the share of the question's word
  // weight (BM25 idf) that it, or the title of its page, contains; the best one is quoted if that share reaches ANS_MIN.
  // A piece needs a question word of its own: a title alone answers nothing.
  A.ANS_MIN = 0.3;
  A.pieces = (C, c) => { const w = C.pages[c.p].words, out = []; for (let i = c.a; i < c.b; i++) { const last = out[out.length - 1]; if (last && last.j === w[i].s) last.b = i + 1; else out.push({ j: w[i].s, a: i, b: i + 1 }); } return out.map(o => Object.assign(o, { p: c.p, text: A.text(C, c.p, o.a, o.b) })); };
  A.answer = (C, ix, q, pr) => {
    const qw = [...new Set(L.tokens(q))], wt = qw.map(w => A.bidf(ix.N, ix.at.has(w) ? ix.df[ix.at.get(w)] : 0)), tot = wt.reduce((s, v) => s + v, 0);
    let best = null;
    pr.items.forEach(it => {
      if (!it.in) return; const title = new Set(L.tokens(C.pages[ix.chunks[it.i].p].t));
      A.pieces(C, ix.chunks[it.i]).forEach(pc => {
        const t = new Set(L.tokens(pc.text)), own = qw.filter(w => t.has(w)), s = tot > 0 && own.length ? qw.reduce((z, w, j) => z + (t.has(w) || title.has(w) ? wt[j] : 0), 0) / tot : 0;
        if (!best || s > best.s + 1e-12) best = Object.assign({ s, n: it.n, i: it.i, hit: own, title: qw.filter(w => !t.has(w) && title.has(w)) }, pc);
      });
    });
    return { found: !!best && best.s >= A.ANS_MIN, best };
  };

  /* ---------------- where the evidence is ---------------- */
  // for each answer sentence: whole somewhere? rank of the first chunk that holds it whole, best partial rank, in the top k, in the prompt
  A.trace = (chunks, list, spans, pr, k) => spans.map(s => {
    const h = chunks.map(c => A.holds(c, s)), whole = h.filter(x => x === 'whole').length, rank = list.findIndex(r => h[r.i] === 'whole') + 1, part = list.findIndex(r => h[r.i] === 'part') + 1;
    const inn = pr ? pr.items.some(x => x.in && h[x.i] === 'whole') : false, partIn = pr ? pr.items.some(x => x.in && h[x.i] === 'part') : false;
    return { span: s, whole, pieces: h.filter(x => x === 'part').length, rank, part, top: rank > 0 && rank <= k, in: inn, partIn, state: !whole ? 'cut' : !rank ? 'missed' : rank > k ? 'low' : !inn ? 'budget' : 'in' };
  });

  /* ---------------- metrics ---------------- */
  A.dcg = (g, k) => g.slice(0, k).reduce((s, r, i) => s + (Math.pow(2, r) - 1) / Math.log2(i + 2), 0);
  // ranked: grades in the order returned; all: the grades of every chunk (its ideal order is the largest first)
  A.ndcg = (ranked, all, k) => { const id = A.dcg(all.slice().sort((a, b) => b - a), k); return id > 0 ? A.dcg(ranked, k) / id : 0; };
  // the grade of a chunk is the number of answer sentences it holds whole that no chunk above it held: copies count once
  function grades(order, chunks, spans) { const seen = new Set(); return order.map(i => { let g = 0; spans.forEach((s, j) => { if (!seen.has(j) && A.holds(chunks[i], s) === 'whole') { seen.add(j); g++; } }); return g; }); }
  A.metrics = (chunks, list, spans, k) => {
    if (!spans.length) return { recall: NaN, rr: NaN, ndcg: NaN, first: 0, grades: [], ideal: [] };
    const g = grades(list.map(r => r.i), chunks, spans), first = g.findIndex(x => x > 0) + 1;
    // the ideal list: the chunks with the most answer sentences first (exact for one or two sentences)
    const best = chunks.map((c, i) => i).sort((a, b) => spans.filter(s => A.holds(chunks[b], s) === 'whole').length - spans.filter(s => A.holds(chunks[a], s) === 'whole').length || a - b), ideal = grades(best, chunks, spans).filter(x => x > 0);
    return { recall: g.slice(0, k).reduce((s, x) => s + x, 0) / spans.length, rr: first ? 1 / first : 0, ndcg: A.ndcg(g, ideal, k), first, grades: g, ideal };
  };
  // one question with one retriever, everything the lab shows
  A.run = (C, ix, Q, o) => {
    const spans = Q.at || A.spansOf(C, Q), list = A.search(ix, Q.q, o), pr = A.prompt(C, ix.chunks, list, o.k, o.budget, Q.q), tr = A.trace(ix.chunks, list, spans, pr, o.k), m = A.metrics(ix.chunks, list, spans, o.k);
    return { list, pr, tr, m, spans, inPrompt: spans.length ? tr.filter(t => t.in).length / spans.length : NaN, ans: A.answer(C, ix, Q.q, pr) };
  };
  // the means over the questions with an answer in the handbook
  A.means = rs => { const u = rs.filter(r => r.spans.length), mean = f => (u.length ? u.reduce((s, r) => s + f(r), 0) / u.length : NaN); return { n: u.length, recall: mean(r => r.m.recall), mrr: mean(r => r.m.rr), ndcg: mean(r => r.m.ndcg), inPrompt: mean(r => r.inPrompt) }; };
  // recall@k and "in the prompt" for k = 1 … kmax, from the rankings already computed
  A.byK = (C, ix, rs, qs, budget, kmax) => Array.from({ length: kmax }, (_, j) => {
    const k = j + 1; let a = 0, b = 0, n = 0;
    rs.forEach((r, i) => { if (!r.spans.length) return; n++; a += A.metrics(ix.chunks, r.list, r.spans, k).recall; const pr = A.prompt(C, ix.chunks, r.list, k, budget, qs[i].q); b += A.trace(ix.chunks, r.list, r.spans, pr, k).filter(t => t.in).length / r.spans.length; });
    return { k, recall: n ? a / n : NaN, inPrompt: n ? b / n : NaN };
  });
  // rank of the first chunk that holds an answer sentence for K = 1 … kmax latent dimensions (0: not returned). When the cuts
  // leave no chunk with a whole one, the chunks that hold a part of it are followed instead (level 'part')
  A.rankByDim = (ix, q, spans, sim, kmax) => {
    const has = lv => ix.chunks.map(c => spans.some(s => A.holds(c, s) === lv)), w = has('whole'), level = !spans.length ? 'none' : w.some(Boolean) ? 'whole' : 'part', h = level === 'whole' ? w : has('part');
    // tie: the first and last rank with the same score as the answer (at K = 1 every cosine is 1, so its rank is only the order of the text)
    const tie = [], r = Array.from({ length: Math.min(kmax, Math.max(1, A.lsa(ix).rank)) }, (_, j) => {
      const l = byVec(ix, q, 'lsa', j + 1, sim), at = l.findIndex(o => h[o.i]); if (at < 0) { tie.push([0, 0]); return 0; }
      let a = at, b = at; const same = i => l[i] && Math.abs(l[i].s - l[at].s) < 1e-9; while (same(a - 1)) a--; while (same(b + 1)) b++;
      tie.push([a + 1, b + 1]); return at + 1;
    });
    return { level, r, tie };
  };

  /* ---------------- ready-made scenarios (page, tutorial and tests read them here) ---------------- */
  // p: part of the lab, q: question, sp/sz/ov: the cut, r: retriever, k: chunks kept, b: budget, l: latent dimensions,
  // ra/rb: the two retrievers of Part C. keys: what the versions compare; res: how a result is shown
  A.SCN_DEF = { p: 'A', q: 'banned', sp: 'fixed', sz: 32, ov: 0, r: 'bm25', k: 4, b: 220, l: 10, sim: 'cos', ra: 'bm25', rb: 'hybrid' };
  A.SCENARIOS = [
    { key: 'cut', name: 'Cut in half', color: 'orange', notes: '13.4', res: 'rank', keys: ['sp', 'ov'], set: { q: 'fire' },
      watch: 'The answer is one sentence of 16 words on page 5. The same handbook, cut in three ways. Look at the text of the page and at the five buttons: where does the answer get lost?',
      variants: [{ key: 'mid', name: 'Every 32 words', set: {}, see: 'The cut falls inside the answer. The reader quotes only its start and leaves out the red stop button.' },
        { key: 'over', name: 'Overlap: 15 words', set: { ov: 15 }, see: 'Neighbors share 15 words now, so one chunk holds the whole answer. But more chunks compete: it is only number 7, and 4 are kept.' },
        { key: 'sent', name: 'At sentence ends', set: { sp: 'sent' }, see: 'No sentence is broken, and no word is stored twice. The answer is number 3 and reaches the reader whole.' }] },
    { key: 'size', name: 'Small or large chunks', color: 'gold', notes: '13.4', res: 'means', keys: ['sz'], set: { p: 'C', sp: 'sent' },
      watch: 'Twelve test questions, and three chunk sizes, always cut at sentence ends. A is keyword search (BM25), B is hybrid search. How many answers reach the prompt?',
      variants: [{ key: 'small', name: '12 words', set: { sz: 12 }, see: '86 tiny chunks. Six of the 13 answer sentences are longer than a chunk and get cut. No search can repair that.' },
        { key: 'mid', name: '32 words', set: { sz: 32 }, see: 'Every answer sentence is whole, and a chunk stays on one topic. A brings 92% of the answers into the prompt.' },
        { key: 'large', name: '100 words', set: { sz: 100 }, see: 'One chunk for each page. Nothing is cut, but at most two chunks fit into the prompt. One answer is found and never read.' }] },
    { key: 'words', name: 'Other words', color: 'purple', notes: '13.4', res: 'rank', keys: ['r'], set: { q: 'stick' },
      watch: 'The handbook says “If a print does not stick to the bed, clean the build plate …”. The question says it in other words. Which search finds it? (The simple reader of this lab only matches words, so it misses the answer every time.)',
      variants: [{ key: 'bm25', name: 'Keywords (BM25)', set: { r: 'bm25' }, see: 'The question shares no search word with the answer, so keyword search does not return it. It brings two other chunks.' },
        { key: 'lsa', name: 'Meaning (LSA)', set: { r: 'lsa' }, see: 'The answer is number 1. This search learned from the handbook which words appear together.' },
        { key: 'hybrid', name: 'Both (hybrid)', set: { r: 'hybrid' }, see: 'Only one of the two lists has the answer, so it drops to number 3. That is still inside the prompt.' }] },
    { key: 'code', name: 'An exact code', color: 'blue', notes: '13.4', res: 'rank', keys: ['r', 'l'], set: { q: 'code' },
      watch: 'The question is only an error code, and one chunk of the handbook contains it. Look at the ranked chunks and at the prompt: what else comes along?',
      variants: [{ key: 'bm25', name: 'Keywords (BM25)', set: { r: 'bm25' }, see: 'Exactly one chunk comes back, the right one. The whole prompt needs only 80 tokens.' },
        { key: 'few', name: 'Meaning, 2 numbers', set: { r: 'lsa', l: 2 }, see: 'Two numbers for each chunk are too few to keep a rare code apart. Two chunks without the code rank above the right one.' },
        { key: 'ten', name: 'Meaning, 10 numbers', set: { r: 'lsa', l: 10 }, see: 'Now the right chunk is first. But a search by meaning ranks everything, so three chunks without the code go into the prompt too.' }] },
    { key: 'dims', name: 'How many dimensions?', color: 'rose', notes: '13.3', res: 'dims', keys: ['l'], set: { p: 'B', q: 'stick' },
      watch: 'The answer shares no word with the question. Search by meaning keeps K numbers (latent dimensions) for each chunk. How many does it need? Follow the curve below, or press Sweep.',
      variants: [{ key: 'one', name: 'K = 1', set: { l: 1 }, see: 'One number can only say plus or minus. All 28 chunks get the same cosine, 1, so the order means nothing.' },
        { key: 'ten', name: 'K = 10', set: { l: 10 }, see: 'Words that appear together share their numbers. The answer is number 1, with a cosine of 0.87.' },
        { key: 'all', name: 'All 28', set: { l: 40 }, see: 'Nothing is compressed any more, so only shared words count. The answer has none: its cosine is 0, like that of 25 others.' }] },
    { key: 'keep', name: 'How many chunks?', color: 'teal', notes: '13.4', res: 'keep', keys: ['k'], set: { q: 'first', sp: 'sent', b: 400 },
      watch: 'This question needs two sentences from two pages: one about the training, one about the air assist. How many chunks must be kept to have both?',
      variants: [{ key: 'one', name: 'k = 1', set: { k: 1 }, see: 'The best chunk holds one of the two sentences. The other one is number 4, so half of the answer is missing.' },
        { key: 'four', name: 'k = 4', set: { k: 4 }, see: 'Both sentences are in the prompt now, with two chunks that do not help. It takes 200 tokens.' },
        { key: 'eight', name: 'k = 8', set: { k: 8 }, see: 'Nothing new is found. Six chunks do not help, and the prompt grows to 360 tokens.' }] },
    { key: 'room', name: 'No room left', color: 'green', notes: '13.4', res: 'rank', keys: ['sz', 'b'], set: { sp: 'sent' },
      watch: 'The search puts the answer at number 3 in every version. But the prompt has a limit: chunks go in by rank until one does not fit.',
      variants: [{ key: 'big', name: '60 words, 220 tokens', set: { sz: 60 }, see: 'Two long chunks fill the prompt. The answer was found, but the reader never sees it and quotes a sentence about the room.' },
        { key: 'more', name: 'A larger budget: 300', set: { sz: 60, b: 300 }, see: 'The third chunk fits, and the answer with it. The price: 275 tokens for one question.' },
        { key: 'short', name: 'Shorter chunks: 32', set: { sz: 32 }, see: 'The old budget is enough: three short chunks need only 159 tokens.' }] },
    { key: 'none', name: 'No answer', color: 'slate', notes: '13.4', res: 'score', keys: ['q', 'r'], set: { sp: 'sent' },
      watch: 'The handbook says nothing about dogs. A search cannot tell you that: it returns the best chunks it has. Does the score give a warning?',
      variants: [{ key: 'kw', name: 'Dog, keywords', set: { q: 'dog' }, see: 'One shared word, “bring”, is enough to send two chunks into the prompt. The better one scores 2.72.' },
        { key: 'mean', name: 'Dog, meaning', set: { q: 'dog', r: 'lsa' }, see: 'Search by meaning fills all four places. The first one, about materials for the laser cutter, has a cosine of 0.82.' },
        { key: 'yes', name: 'E-217, keywords', set: { q: 'code' }, see: 'Here the answer exists and is number 1. Its score is 2.66, lower than for the dog. The score alone cannot warn you.' }] },
    { key: 'both', name: 'Is both better?', color: 'blue', notes: '13.4', res: 'pair', keys: ['sp', 'sz', 'ov'], set: { p: 'C', sp: 'sent' },
      watch: 'Keyword search (A) against hybrid search (B) on the same questions. Only the cut changes. Is the combination always the better one?',
      variants: [{ key: 's32', name: 'Sentences, 32 words', set: { sz: 32 }, see: 'A finds 92% of the answers, B only 88%. The second list pushes two good chunks out of the top 4.' },
        { key: 's44', name: 'Sentences, 44 words', set: { sz: 44 }, see: 'Now B wins, 96% against 79%. A does not even return the answer that uses other words.' },
        { key: 'over', name: 'Overlap: 16 words', set: { sp: 'fixed', ov: 16 }, see: 'B finds more, 88% against 71%. But the prompt fills up too early: both bring only 71% to the reader.' }] }
  ];
  A.scenario = key => A.SCENARIOS.find(s => s.key === key) || null;
  A.scenarioSet = (s, i) => Object.assign({}, A.SCN_DEF, s.set, (s.variants[i] || s.variants[0]).set);
  const kept = new Map(), once = (key, f) => { if (!kept.has(key)) { if (kept.size > 60) kept.clear(); kept.set(key, f()); } return kept.get(key); };
  // everything a version shows, with its settings o: Part A one run, Part B one ranking, Part C the runs of both retrievers
  A.scenarioResult = o => {
    const C = once('C', () => A.corpus(A.PAGES)), ov = A.clampOv(+o.sz, +o.ov), ix = once(['ix', o.sp, o.sz, ov].join(), () => A.index(A.split(C, { mode: o.sp, size: +o.sz, overlap: ov })));
    const opt = m => ({ method: m, K: +o.l, k: +o.k, budget: +o.b }), q0 = A.QS.find(x => x.id === o.q), q = Object.assign({ at: A.spansOf(C, q0) }, q0);
    if (o.p === 'A') return { o, C, ix, q, r: A.run(C, ix, q, opt(o.r)) };
    if (o.p === 'B') {
      const K = A.dims(ix, +o.l), list = A.search(ix, q.q, { method: 'lsa', K, sim: o.sim }), d = A.rankByDim(ix, q.q, q.at, o.sim, K), rank = d.r[K - 1], [a, b] = d.tie[K - 1];
      return { o, C, ix, q, K, list, rank, s: rank ? list[rank - 1].s : NaN, tie: b - a + 1 };
    }
    const go = m => A.QS.map(x => A.run(C, ix, x, opt(m))), a = go(o.ra), b = go(o.rb);
    return { o, C, ix, a, b, ma: A.means(a), mb: A.means(b) };
  };
  return A;
});
