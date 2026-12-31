/* Playgrounds · Retrieval and RAG lab (#play-rag).
   Part A, One question: the made-up makerspace handbook (section 13.4's, longer) is split into chunks, searched, and the top k
     chunks fill a prompt with a token budget. Status buttons follow the answer sentence from the page to the prompt; a word
     matcher stands in for the language model. Run walks the pipeline: split, vectorize, score, take the top k, fill, read.
   Part B, Embedding map: latent semantic analysis (LSA); chunks and question on the first two latent dimensions, the ranking in
     all K of them under cosine, dot product and distance, and the rank of the answer for every K (Run sweeps K).
   Part C, Evaluate: 13 questions with marked answers, retriever A against B; Run goes question by question.
   Modes (link parameter mx): Classic; Inside the math (block diagram with Replay); Guess first.
   Classic opens before the run: nothing cut, searched or asked until Walk, Sweep or Evaluate.
   Your text: a pasted document and question stay in the page (never in the link, never stored).
   Channels: teal = retrieved; green + underline + the word "answer" = answer sentence; gold + bold = question word;
   hatched = did not fit the budget; A = blue circle, B = purple square. */
(function () {
  'use strict';
  const A = window.PGA.rag, L0 = A.L, esc = PG.esc, F = PG.fmt, T = PG.tex.n;
  const MIXES = [
    ['classic', 'Classic', ''],
    ['pipe', 'Inside the math', 'A block diagram of the computation with the current numbers. Replay builds it one box at a time; click a box for its math.'],
    ['guess', 'Guess first', 'Make a guess, then the lab runs and shows whether you were right.']
  ];
  const METH = Object.keys(A.METHODS), SHORT = { bm25: 'BM25', tfidf: 'TF-IDF', lsa: 'LSA', hybrid: 'Hybrid' };
  const SIMS = { cos: 'Cosine', dot: 'Dot product', dist: 'Distance' }, HB = A.corpus(A.PAGES), NQ = A.QS.length, KMAX = 40, GR = 5, TOPN = 8;
  const C0 = n => `var(--p-${n})`, pct = (v, d) => (isFinite(v) ? (100 * v).toFixed(d == null ? 0 : d) + '%' : '–'), num = v => (isFinite(v) ? F(v, 2) : '–');
  const pl = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`, NOTEX = 'tex2jax_ignore mathjax_ignore';
  const SHAPE = ['circle', 'square', 'triangle', 'diamond'], TCOL = ['blue', 'orange', 'purple', 'slate'];

  if (!document.getElementById('rag-style')) {
    const s = document.createElement('style'); s.id = 'rag-style';
    s.textContent = '.pg-stage.ra-stage{grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:none;grid-auto-rows:auto;align-content:start}'
      + '.ra-wide,.pg-stage.ra-stage>.pg-dpanel{grid-column:1/-1}'
      + '.ra-lab .pg-runinfo{flex-basis:100%;min-height:2.8em}.pg-note.ra-n2{min-height:2.9em}.pg-note.ra-n3{min-height:4.35em}'
      + '.ra-card{min-width:0;border:1px solid var(--line);border-radius:8px;background:var(--surface);padding:.5em .7em .6em;overflow:hidden}'
      + '.ra-hd{display:flex;align-items:center;gap:.5em;font:700 .8em/1.3 var(--ui);color:var(--ink);margin:0 0 .35em;min-height:1.7em}.ra-hd small{font:600 .92em var(--ui);color:var(--ink-2);margin-left:auto;text-align:right}'
      + '.ra-mini{font:600 .92em/1 var(--ui);padding:.3em .55em;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--ink);cursor:pointer}.ra-mini:hover{border-color:var(--p-blue)}.ra-mini:disabled{opacity:.45;cursor:default}'
      // the question, the five checks and the reader
      + '.ra-qt{font:700 1.08em/1.35 var(--ui);color:var(--ink);margin:0 0 .45em;min-height:1.35em;overflow-wrap:anywhere}.ra-qt small{font:600 .72em var(--ui);color:var(--ink-2);margin-left:.5em;white-space:nowrap}'
      + '.ra-chips{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.35em}'
      + '.ra-chip{--c:var(--p-slate);position:relative;text-align:left;border:1.5px solid var(--c);border-radius:8px;background:color-mix(in srgb,var(--c) 9%,var(--surface));padding:.3em .5em .35em;cursor:pointer;color:var(--ink);font:600 .8em/1.25 var(--ui);min-width:0;min-height:3.6em}'
      + '.ra-chip span{display:block;font:600 .88em var(--ui);color:var(--ink-2)}.ra-chip b{color:color-mix(in srgb,var(--c) 70%,var(--ink));font-weight:700}'
      + '.ra-chip.ok{--c:var(--p-green)}.ra-chip.warn{--c:var(--p-gold)}.ra-chip.bad{--c:var(--p-rose)}.ra-chip.on,.ra-chip:hover{box-shadow:0 0 0 2px var(--c)}'
      + '.ra-read{margin-top:.5em;font:400 .88em/1.4 var(--ui);min-height:3.1em;border-left:4px solid var(--p-slate);padding:.1em .6em;cursor:pointer;color:var(--ink)}.ra-read.q{border-color:var(--p-teal)}.ra-read b{font-weight:700}'
      + '.ra-hid{visibility:hidden}'
      + '.pg-cv.ra-strip{height:6.8em}'
      // text with marks
      + '.ra-tx{font:400 .84em/1.62 var(--ui);color:var(--ink);overflow-wrap:anywhere}.ra-tx mark{background:color-mix(in srgb,var(--p-gold) 28%,transparent);color:inherit;font-weight:700;border-radius:3px;padding:0 .1em}'
      + '.ra-tx u,.ra-key u,.ra-ans u{text-decoration:underline 2.5px var(--p-green);text-underline-offset:3px;background:color-mix(in srgb,var(--p-green) 15%,transparent)}'
      + '.ra-pg .ra-tx{min-height:12.8em}'
      + '.ra-seg{--c:var(--p-blue);background:color-mix(in srgb,var(--c) 9%,transparent);cursor:pointer;padding:.12em 0}.ra-seg.odd{--c:var(--p-orange)}.ra-seg.two{background:repeating-linear-gradient(135deg,color-mix(in srgb,var(--p-blue) 20%,transparent) 0 5px,color-mix(in srgb,var(--p-orange) 20%,transparent) 5px 10px)}'
      + '.ra-seg.on{box-shadow:0 2px 0 var(--ink)}.ra-tag{--c:var(--p-blue);font:700 .8em/1 var(--ui);color:var(--surface);background:var(--c);border-radius:4px;padding:.12em .4em;margin:0 .25em 0 0;white-space:nowrap;cursor:pointer}.ra-tag.odd{--c:var(--p-orange)}'
      // ranked chunks
      + '.ra-row{display:grid;grid-template-columns:1.9em minmax(0,1fr);gap:0 .5em;padding:.32em .4em;border-radius:7px;cursor:pointer;height:4.75em;overflow:hidden;border:1.5px solid transparent;font-size:.84em;color:var(--ink)}'
      + '.ra-row.keep{background:color-mix(in srgb,var(--p-teal) 9%,var(--surface))}.ra-row.nofit{background:repeating-linear-gradient(135deg,color-mix(in srgb,var(--p-rose) 13%,transparent) 0 4px,transparent 4px 10px)}.ra-row.low{opacity:.72}'
      + '.ra-row:hover,.ra-row.on{border-color:var(--ink)}.ra-row.none{cursor:default;color:var(--ink-2);align-items:center;border-color:transparent}'
      + '.ra-rk{display:grid;place-items:center;width:1.75em;height:1.75em;border-radius:50%;border:1.5px solid var(--p-teal);color:var(--ink);font:700 .95em var(--ui)}.keep .ra-rk{background:var(--p-teal);color:var(--surface)}'
      + '.ra-r1{display:flex;gap:.45em;align-items:center;font:600 .95em/1.35 var(--ui);min-width:0}.ra-r1 span:first-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0;flex:1}.ra-r1 em{font:700 .95em var(--mono);font-style:normal}'
      + '.ra-row .ra-tx{font-size:.95em;line-height:1.42;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}'
      + '.ra-lab .ra-tagl{font:700 .85em/1 var(--ui);border-radius:4px;padding:.18em .4em;white-space:nowrap}.ra-tagl.a{background:var(--p-green);color:var(--surface)}.ra-tagl.p{border:1.5px dashed var(--p-green);color:var(--ink)}.ra-tagl.r{color:color-mix(in srgb,var(--p-rose) 75%,var(--ink));border:1px solid var(--p-rose)}'
      + '.ra-cut{height:1.5em;font:700 .74em/1.5em var(--ui);color:var(--ink-2);display:flex;align-items:center;gap:.5em}.ra-cut::before,.ra-cut::after{content:"";flex:1;border-top:2px dashed var(--ink-2);opacity:.6}'
      // the prompt
      + '.ra-meter{position:relative;display:flex;height:1.7em;border-radius:5px;background:var(--sunk);margin:.1em 0 1.7em}.ra-meter i{--c:var(--p-teal);display:grid;place-items:center;height:100%;background:color-mix(in srgb,var(--c) 34%,var(--surface));border:1px solid var(--c);font:700 .74em/1 var(--ui);color:var(--ink);overflow:hidden;cursor:pointer;box-sizing:border-box}'
      + '.ra-meter i.x{--c:var(--p-rose);background:repeating-linear-gradient(135deg,color-mix(in srgb,var(--p-rose) 35%,var(--surface)) 0 3px,var(--surface) 3px 8px);border-style:dashed}.ra-meter i.x b{position:relative;z-index:2;background:var(--surface);border-radius:3px;padding:.05em .2em}.ra-meter i.s{--c:var(--p-slate)}.ra-meter i.on{outline:2px solid var(--ink);outline-offset:-1px}'
      + '.ra-lim{position:absolute;top:-.25em;bottom:-.25em;border-left:2.5px solid var(--ink)}.ra-lim span{position:absolute;top:100%;font:700 .72em/1.5 var(--ui);white-space:nowrap;right:.2em}'
      + '.ra-part{--c:var(--p-teal);border-left:4px solid var(--c);background:color-mix(in srgb,var(--c) 7%,var(--surface));border-radius:4px;padding:.18em .55em;margin:0 0 .35em;cursor:pointer}.ra-part.s{--c:var(--p-slate)}.ra-part.q{--c:var(--p-blue)}.ra-part.on,.ra-part:hover{box-shadow:0 0 0 1.5px var(--ink)}.ra-part.ra-tx{line-height:1.45}'
      + '.ra-out{font:600 .8em/1.4 var(--ui);border:1.5px dashed var(--p-rose);border-radius:5px;padding:.2em .55em;margin:.3em 0 0;cursor:pointer;color:var(--ink)}.ra-out.on,.ra-out:hover{box-shadow:0 0 0 1.5px var(--ink)}'
      + '.ra-left{display:grid;gap:.6em;align-content:start;min-width:0}.ra-right{min-height:34em}.pg-stage:has(.ra-guess) .ra-list{min-height:37.6em}'   // guess rounds differ in the number of ranked chunks
      + '.ra-key{display:flex;flex-wrap:wrap;gap:.15em .9em;font:600 .74em/1.5 var(--ui);color:var(--ink-2);margin-top:.35em}.ra-key mark{background:color-mix(in srgb,var(--p-gold) 28%,transparent);color:var(--ink);font-weight:700}'
      + '.ra-lab [data-sel]:focus-visible{outline:2px solid var(--p-blue);outline-offset:1px}'
      // parts B and C
      + '.pg-stage.ra-B{grid-template-columns:minmax(0,1fr) minmax(0,1.22fr)}.pg-cv.ra-map{height:30em}.pg-cv.ra-dim{height:13em}.pg-cv.ra-two{height:16.5em}'
      + '.ra-tab{width:100%;border-collapse:collapse;font:600 .8em/1.3 var(--ui);table-layout:fixed}.ra-tab th,.ra-tab td{padding:.3em .3em;border-bottom:1px solid var(--line);text-align:left;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.ra-tab td.n,.ra-tab th.n{text-align:right;font-family:var(--mono)}.ra-tab thead th{color:var(--ink-2);font-weight:600;font-family:var(--ui)!important}.ra-tab thead th.now{color:var(--ink);text-decoration:underline 2px var(--p-teal);text-underline-offset:3px}'
      + '.ra-tab tbody tr{cursor:pointer;height:2.35em}.ra-tab tbody tr:hover{background:color-mix(in srgb,var(--p-teal) 7%,var(--surface))}.ra-tab tbody tr.on{background:color-mix(in srgb,var(--p-teal) 15%,var(--surface));box-shadow:inset 4px 0 0 var(--p-teal)}.ra-tab tr.wait td{color:transparent}.ra-tab .ok{color:var(--good)}.ra-tab .no{color:var(--warn)}.ra-tab tr.topk td:first-child{font-weight:700}'
      + '.ra-wait span{visibility:hidden}.ra-wait::before{content:"…";position:absolute;color:var(--ink-2)}@media (max-width:1399px){.ra-chip{min-height:4.7em}}'
      + '.ra-tab.ra-wrap td,.ra-rank td:nth-child(2){white-space:normal}.ra-tab.ra-rank tbody tr{height:2.9em}.ra-tab.ra-rank td{padding-top:0;padding-bottom:0}.ra-2l{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;max-height:2.6em}.ra-tab.ra-rank .ra-tagl{margin:0 .3em 0 0;padding:.05em .35em}.ra-tab .ra-tagl{font-size:.85em;margin-left:.35em}'
      // the versions of a scenario side by side
      + '.ra-cmp{border:1px solid var(--line);border-left:4px solid var(--c);border-radius:7px;padding:.4em .55em .45em;margin:0 0 .5em}.ra-cmp.on{background:color-mix(in srgb,var(--c) 10%,var(--surface));border-color:var(--c)}.ra-cmp>b{display:block;font:600 .92em var(--ui);margin-bottom:.25em}'
      + '.ra-cts{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.25em}.ra-ct{--k:var(--p-slate);font:600 .74em/1.25 var(--ui);text-align:center;border-radius:5px;padding:.15em 0;color:var(--ink);background:color-mix(in srgb,var(--k) 17%,var(--surface))}.ra-ct b{display:block;font-weight:700;color:color-mix(in srgb,var(--k) 70%,var(--ink))}.ra-ct.ok{--k:var(--p-green)}.ra-ct.warn{--k:var(--p-gold)}.ra-ct.bad{--k:var(--p-rose)}'
      + '.ra-cm{position:relative;display:flex;gap:1px;height:.8em;margin:.5em 0 .35em;background:var(--sunk);border-radius:3px}.ra-cm i{--k:var(--p-teal);background:color-mix(in srgb,var(--k) 60%,var(--surface));border-radius:2px}.ra-cm i.s{--k:var(--p-slate)}.ra-cm i.a{--k:var(--p-green);background:var(--k)}.ra-cm u{position:absolute;top:-.2em;bottom:-.2em;border-left:2.5px solid var(--ink);margin-left:-2px}'
      + '.ra-cq{font:400 .84em/1.4 var(--ui)}.ra-cl{display:grid;grid-template-columns:5.6em minmax(0,1fr) 2.8em;gap:.4em;align-items:center;font-size:.84em;line-height:1.5}.ra-cl i{display:block;height:.85em;border-radius:3px;background:linear-gradient(90deg,var(--k) var(--w),transparent 0),linear-gradient(90deg,transparent var(--w2),var(--sunk) 0),repeating-linear-gradient(135deg,var(--k) 0 2px,var(--sunk) 2px 5px)}.ra-cl em{font:600 .95em var(--mono);text-align:right}'
      // own text
      + '.ra-in{width:100%;box-sizing:border-box;font:400 .88em/1.4 var(--ui);padding:.4em .5em;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--ink);margin-top:.2em}textarea.ra-in{height:9em;resize:vertical}.ra-lb{font:600 .86em var(--ui);display:block}.ra-msg{color:var(--warn)}'
      + '.ra-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em;font-size:.92em;color:var(--ink-2)}'
      + '.ra-guess{min-height:20.8em}.ra-guess .pg-guess{padding:.4em}.ra-verdict{text-align:center;margin:.3em 0 0;min-height:6.4em}.ra-guess .btn:disabled{opacity:.5;cursor:default}.ra-guess .btn[aria-pressed=true]{opacity:1;background:color-mix(in srgb,var(--c) 18%,var(--surface));font-weight:700}.ra-verdict b.ok{color:var(--good)}.ra-verdict b.no{color:var(--warn)}'
      + '@media (max-width:760px){.pg-stage.ra-stage,.pg-stage.ra-B{grid-template-columns:minmax(0,1fr)}.ra-chips{grid-template-columns:repeat(2,minmax(0,1fr))}.ra-read{min-height:6em}.pg-stage .pg-cv.ra-strip{min-height:0;height:6.4em}.pg-stage .pg-cv.ra-map{min-height:0;height:96vw}.pg-stage .pg-cv.ra-dim{min-height:0;height:62vw}.pg-stage .pg-cv.ra-two{min-height:0;height:74vw}.ra-right{min-height:0}.ra-tab{font-size:.76em}.ra-tab th,.ra-tab td{padding:.35em .15em}.ra-guess{min-height:31em}.ra-verdict{min-height:12em}.pg-stage.ra-mix:not(.ra-g)>.pg-dpanel{min-height:19.5em}.ra-hs{display:none}}';
    document.head.appendChild(s);
  }

  PG.register('rag', function (body, api) {
    const Q = api.params;
    const int = (v, lo, hi, d, s) => { const x = +v; return v != null && v !== '' && isFinite(x) ? Math.max(lo, Math.min(hi, Math.round(x / (s || 1)) * (s || 1))) : d; }, one = (v, list, d) => (list.includes(v) ? v : d), ids = A.QS.map(q => q.id);
    const DEF = { p: 'A', mx: 'classic', qa: 'banned', qb: 'stick', cq: 'banned', sp: 'fixed', sz: 32, ov: 0, r: 'bm25', k: 4, b: 220, l: 10, sim: 'cos', ra: 'bm25', rb: 'hybrid' };
    // the settings of version i of a scenario as settings of the page: its question belongs to the part it opens
    const scPage = (s, i) => { const o = A.scenarioSet(s, i), x = Object.assign({}, DEF, o); delete x.q; if (o.p === 'A') x.qa = o.q; if (o.p === 'B') x.qb = o.q; return x; };
    const sc0 = Q.sn ? A.scenario(Q.sn) : null, sv0 = sc0 ? Math.max(0, sc0.variants.findIndex(v => v.key === Q.sv)) : -1, D0 = sc0 ? scPage(sc0, sv0) : DEF;   // a link holds only what differs from this
    const st = {
      scn: sc0 ? sc0.key : null, sv: sv0,
      p: one(Q.p, ['A', 'B', 'C'], D0.p), mx: one(Q.mx, MIXES.map(m => m[0]), DEF.mx), qa: one(Q.qa, ids, D0.qa), qb: one(Q.qb, ids, D0.qb), cq: one(Q.cq, ids, DEF.cq),
      sp: one(Q.sp, ['fixed', 'sent'], D0.sp), sz: int(Q.sz, 12, 100, D0.sz, 2), ov: int(Q.ov, 0, 40, D0.ov), r: one(Q.r, METH, D0.r), k: int(Q.k, 1, 8, D0.k), b: int(Q.b, 60, 400, D0.b, 10), l: int(Q.l, 1, KMAX, D0.l), sim: one(Q.sim, Object.keys(SIMS), D0.sim), ra: one(Q.ra, METH, D0.ra), rb: one(Q.rb, METH, D0.rb),
      pg: null, rev: -1, guess: null, gObj: null, scored: false, score: { A: [0, 0], B: [0, 0], C: [0, 0] }, gq: { A: 0, B: 0, C: 0 }
    };
    st.ov = A.clampOv(st.sz, st.ov);
    let dead = false, playT = 0, replayT = 0, raf = 0, OWN = null, ownQ = '', ownMsg = '', cur = null, run = -1;      // run: -1 finished, else the step of the part's pipeline
    const guessing = () => st.mx === 'guess', hidden = () => guessing() && !st.scored;
    // Classic waits for its first run (instructor, Dec 2026). ran: a run has reached its end, so changed settings show their result at once;
    // another question, retriever, text, part or scenario and Reset wait again. off: waiting, not one step made
    let ran = !!api.finished, off = false;
    const wait = () => st.mx === 'classic' && !ran, rest = () => { off = wait(); run = off ? 0 : -1; }, anew = () => { ran = !!api.finished; rest(); };
    // the settings in force: the student's, or the guessing card's
    let scBar = null, roomK = ''; const scRes = new Map();                      // the scenario bar, the settings its cards were measured for, the results of the versions
    let force = null;                                                         // while the room for a scenario is measured: the settings of another version
    const cfg = () => Object.assign({ q: st.p === 'A' ? st.qa : st.qb, sp: st.sp, sz: st.sz, ov: st.ov, r: st.r, k: st.k, b: st.b, l: st.l, sim: st.sim, ra: st.ra, rb: st.rb }, guessing() ? (st.gObj || guessQ()).set : force);
    const own = () => !!OWN && st.p !== 'C' && !guessing(), corpus = () => (own() ? OWN.C : HB);
    const opt = c => ({ method: c.r, K: c.l, k: c.k, budget: c.b });

    /* ---------- the index (cached) and the current result ---------- */
    const cache = new Map(); let ver = 0;
    function index(c) {
      const key = [own() ? 'o' + ver : 'h', c.sp, c.sz, A.clampOv(c.sz, c.ov)].join('|');
      if (!cache.has(key)) { if (cache.size > 7) cache.delete(cache.keys().next().value); cache.set(key, A.index(A.split(corpus(), { mode: c.sp, size: c.sz, overlap: c.ov }))); }
      return cache.get(key);
    }
    function question(c) {
      const id = own() ? 'own' : c.q;
      if (id === 'own') return { id, q: ownQ.trim(), kind: 'own', at: own() ? OWN.at : [] };
      const q = A.QS.find(x => x.id === id); return Object.assign({ at: A.spansOf(HB, q) }, q);
    }
    let memo = { key: '' };
    function compute() {
      const c = cfg(), C = corpus(), ix = index(c);
      if (st.p === 'A') { const q = question(c); cur = { c, C, ix, q, r: A.run(C, ix, q, opt(c)), qset: new Set(L0.tokens(q.q)) }; return; }
      if (st.p === 'B') {
        const q = question(c), full = Math.max(1, Math.min(KMAX, A.lsa(ix).rank)), K = run >= 0 && !off ? Math.min(full, run + 1) : A.dims(ix, c.l), S = {};
        Object.keys(SIMS).forEach(sim => (S[sim] = A.search(ix, q.q, { method: 'lsa', K, sim })));
        const key = [own() ? 'o' + ver : 'h', c.sp, c.sz, c.ov, q.q, q.at.length].join('|');
        if (memo.key !== key) { memo = { key }; Object.keys(SIMS).forEach(sim => (memo[sim] = A.rankByDim(ix, q.q, q.at, sim, KMAX))); }
        const rk = l => { const m = new Map(); l.forEach((o, j) => m.set(o.i, j + 1)); return m; }, map = A.search(ix, q.q, { method: 'lsa', K: 2, sim: c.sim });
        cur = { c, C, ix, q, K, full, S, list: S[c.sim], rank: { cos: rk(S.cos), dot: rk(S.dot), dist: rk(S.dist), map: rk(map) }, mapList: map, dim: { cos: memo.cos, dot: memo.dot, dist: memo.dist }, f: A.fold(ix, q.q), P: A.lsa(ix).C, qset: new Set(L0.tokens(q.q)) };
        // is the answer's rank only the order of the text? (other chunks with the same score)
        const at = cur.list[(cur.dim[c.sim].r[K - 1] || 0) - 1]; cur.ansS = at ? at.s : NaN; cur.tie = at ? cur.list.filter(o => Math.abs(o.s - at.s) < 1e-9).length : 0;
        return;
      }
      const go = m => A.QS.map(q => A.run(C, ix, q, { method: m, K: c.l, k: c.k, budget: c.b })), a = go(c.ra), b = go(c.rb), n = run < 0 ? NQ : Math.min(NQ, run), part = l => l.slice(0, n), qs = A.QS.slice(0, n);
      cur = { c, C, ix, a, b, n, ma: A.means(part(a)), mb: A.means(part(b)), ka: A.byK(C, ix, part(a), qs, c.b, TOPN), kb: A.byK(C, ix, part(b), qs, c.b, TOPN) };
    }

    /* ---------- the pipeline of Part A as steps ---------- */
    const total = () => 2 * GR + 3 + cur.r.pr.items.length;
    function phase() {
      const n = cur.C.pages.length, I = cur.r.pr.items.length, e = run < 0 ? 1e9 : run, all = e >= total();
      if (hidden() && st.guess == null) return { cut: 0, vec: false, scored: 0, top: false, fill: 0, ans: false, all: false, txt: '' };
      const pages = t => Math.min(n, Math.ceil(n * Math.max(0, Math.min(GR, t)) / GR)), ph = { cut: pages(e), vec: e > GR, scored: pages(e - GR - 1), top: e >= 2 * GR + 2, fill: Math.max(0, Math.min(I, e - 2 * GR - 2)), ans: all, all };
      ph.txt = all ? (guessing() ? '' : 'Done: from the text to the prompt.') : e === 0 ? 'Start: the text is still in one piece.' : e <= GR ? `Split: ${ph.cut} of ${pl(n, 'page')} cut.` : e === GR + 1 ? `Vectorize: ${cur.ix.vocab.length} different words counted.` : e <= 2 * GR + 1 ? `Score: ${ph.scored} of ${pl(n, 'page')} compared with the question.` : e === 2 * GR + 2 ? `Keep the top ${cur.c.k}.` : `Fill the prompt: chunk ${ph.fill} ${cur.r.pr.items[ph.fill - 1].in ? 'fits' : 'does not fit'}.`;
      return ph;
    }

    /* ---------- layout and rail ---------- */
    const L = PG.layout(body), grow = PG.grow(body, { stick: false }), modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    body.classList.add('ra-lab');
    const gPart = PG.ui.group(L.rail, 'Part', { lead: true });
    const segPart = PG.ui.seg(gPart, { label: '', value: st.p, options: [['A', 'A · One question', 'From the text to the prompt'], ['B', 'B · Embedding map', 'Chunks as points, three similarities'], ['C', 'C · Evaluate', '13 questions, two retrievers']], onChange: v => setPart(v) });
    const partNote = PG.ui.note(gPart, '', 'ra-n2');
    const guard = f => () => { if (guessing() && st.guess == null) { guessNudge(); return false; } return f(); }, vis = () => !!L.stage.offsetParent;
    const endRun = () => { run = -1; off = false; if (st.mx === 'classic') { ran = true; paintScen(); } }, len = () => (st.p === 'A' ? total() : st.p === 'B' ? (guessing() ? A.dims(cur.ix, cur.c.l) : cur.full) : NQ);
    const mkRun = (g, label, speeds) => PG.runner(g, { playLabel: label, speeds, speed: 1, visible: vis,
      step: guard(() => { run = run < 0 || off ? (st.p === 'B' ? 0 : 1) : run + 1; off = false; if (run >= len()) { endRun(); return false; } return true; }),
      reset: () => { if (guessing() && st.guess == null) return; run = 0; if (!guessing()) { ran = false; off = true; paintScen(); } }, toEnd: guard(endRun), draw: () => { refresh(); if (guessing() && st.guess != null && run < 0) reveal(); } });
    const gRunA = PG.ui.group(L.rail, 'Run · walk the pipeline', { run: true }), runA = mkRun(gRunA, 'Walk', [['Slow', 0.012], ['Normal', 0.03], ['Fast', 0.12]]), metA = PG.ui.metrics(gRunA, ['Chunks', 'Words stored', 'Prompt tokens']);
    const gRunB = PG.ui.group(L.rail, 'Run · add dimensions', { run: true }), runB = mkRun(gRunB, 'Sweep', [['Slow', 0.02], ['Normal', 0.05], ['Fast', 0.2]]), metB = PG.ui.metrics(gRunB, ['Dimensions', 'Rank of answer', 'Score']);
    const gRunC = PG.ui.group(L.rail, 'Run · question by question', { run: true }), runC = mkRun(gRunC, 'Evaluate', [['Slow', 0.02], ['Normal', 0.05], ['Fast', 0.2]]);
    const abT = PG.el(gRunC, 'div', 'pg-abt');
    const runners = { A: runA, B: runB, C: runC };
    const change = (key, f) => v => { stopRun(); st[key] = f ? f(v) : v; st.pg = null; save(); later(); }, method = key => v => { stopRun(); anew(); change(key)(v); };

    const gQ = PG.ui.group(L.rail, 'Question');
    const selQ = PG.ui.select(gQ, { label: 'Ask the handbook', value: st.qa, options: A.QS.map(q => [q.id, q.q]).concat([['own', 'Your own question…']]), onChange: v => { stopRun(); anew(); st[st.p === 'A' ? 'qa' : 'qb'] = v; st.pg = null; insp.pin(null); syncQ(); save(); refresh(); if (v === 'own') inQ.focus(); } });
    const boxQ = PG.el(gQ, 'div', ''), idQ = PG.id('rgq'); boxQ.innerHTML = `<label class="ra-lb" for="${idQ}">Your question</label><input class="ra-in" type="text" id="${idQ}" maxlength="200" placeholder="Type a question" autocomplete="off">`;
    const inQ = boxQ.querySelector('input'); inQ.addEventListener('input', () => { stopRun(); anew(); ownQ = inQ.value.slice(0, 200); st.pg = null; save(); later(); });
    const noteQ = PG.ui.note(gQ, '', 'ra-n2');

    const gCh = PG.ui.group(L.rail, 'Chunks');
    const segSp = PG.ui.seg(gCh, { label: 'Where to cut', value: st.sp, options: [['fixed', 'Every n words', 'Cut after a fixed number of words, also inside a sentence'], ['sent', 'At sentence ends', 'Pack whole sentences up to the size']], onChange: change('sp') });
    const slSz = PG.ui.slider(gCh, { label: 'Chunk size (words)', min: 12, max: 100, step: 2, value: st.sz, onInput: v => { stopRun(); st.sz = v; st.ov = A.clampOv(v, st.ov); slOv.set(st.ov, true); st.pg = null; save(); later(); } });
    const slOv = PG.ui.slider(gCh, { label: 'Overlap (words)', min: 0, max: 40, step: 1, value: st.ov, onInput: v => { stopRun(); st.ov = A.clampOv(st.sz, v); if (st.ov !== v) slOv.set(st.ov, true); st.pg = null; save(); later(); } });
    const noteCh = PG.ui.note(gCh, '', 'ra-n3');

    const mOpts = METH.map(m => [m, A.METHODS[m]]);
    const gA = PG.ui.group(L.rail, 'Retriever A', { ab: 'A', color: 'blue' }), selA = PG.ui.select(gA, { label: 'Method', value: st.ra, options: mOpts, onChange: method('ra') });
    const gB = PG.ui.group(L.rail, 'Retriever B', { ab: 'B', color: 'purple' }), selB = PG.ui.select(gB, { label: 'Method', value: st.rb, options: mOpts, onChange: method('rb') });
    const gRet = PG.ui.group(L.rail, 'Search and prompt');
    const selR = PG.ui.select(gRet, { label: 'Retriever', value: st.r, options: mOpts, onChange: method('r') });
    const segSim = PG.ui.seg(gRet, { label: 'Similarity', value: st.sim, options: Object.keys(SIMS).map(k => [k, SIMS[k]]), onChange: change('sim') });
    const slK = PG.ui.slider(gRet, { label: 'Chunks kept, k', min: 1, max: 8, value: st.k, onInput: change('k') });
    const slB = PG.ui.slider(gRet, { label: 'Prompt budget (tokens)', min: 60, max: 400, step: 10, value: st.b, onInput: change('b') });
    const slL = PG.ui.slider(gRet, { label: 'Latent dimensions, K', min: 1, max: KMAX, value: st.l, fmt: v => (cur && cur.ix.sv && v > cur.ix.sv.rank ? `${cur.ix.sv.rank} (all)` : String(v)), onInput: change('l') });
    const noteRet = PG.ui.note(gRet, '', 'ra-n2');

    const gOwn = PG.ui.group(L.rail, 'Your text'), bOwn = PG.el(gOwn, 'div', ''), i1 = PG.id('rgt'), i2 = PG.id('rgt');
    bOwn.innerHTML = `<label class="ra-lb" for="${i1}">Paste a document</label><textarea class="ra-in" id="${i1}" placeholder="Up to ${A.MAXW} words. A blank line starts a new part."></textarea><label class="ra-lb" for="${i2}" style="margin-top:.5em">Its answer sentence (optional)</label><input class="ra-in" type="text" id="${i2}" placeholder="Copied from the document" autocomplete="off">`;
    const inT = bOwn.querySelector('textarea'), inA = bOwn.querySelector('input');
    const btOwn = PG.ui.buttons(gOwn, [{ label: 'Use this text', primary: true, onClick: () => useOwn() }, { label: 'Back to the handbook', onClick: () => { OWN = null; ownMsg = ''; fresh(); } }]);
    const noteOwn = PG.ui.note(gOwn, '', 'ra-n3');
    const gReset = PG.ui.group(L.rail, '');
    PG.ui.buttons(gReset, [{ label: 'Reset the settings', title: 'Back to the opening settings of this lab', onClick: () => { ['sp', 'sz', 'ov', 'r', 'k', 'b', 'l', 'sim', 'ra', 'rb', 'qa', 'qb', 'cq'].forEach(k => (st[k] = DEF[k])); st.scn = null; st.sv = -1; fresh(); } }]);

    function useOwn() {
      const X = A.fromText(inT.value); if (!X.words) { ownMsg = 'There is no text to use yet. Paste a few sentences first.'; paintOwn(); return; }
      const C = A.corpus(X.pages), at = inA.value.trim() ? A.find(C, inA.value) : null;
      ownMsg = (X.cutOff ? `Only the first ${A.MAXW} words are used. ` : '') + (inA.value.trim() && !at ? 'The answer sentence was not found in the text, so nothing is marked. ' : '');
      ver++; OWN = { C, at: at ? [at] : [], words: X.words }; fresh(); if (!ownQ.trim()) inQ.focus({ preventScroll: true });
    }
    function fresh() { stopRun(); anew(); st.pg = null; insp.pin(null); syncAll(); save(); refresh(); }
    function paintOwn() { noteOwn.innerHTML = (ownMsg ? `<span class="ra-msg">${esc(ownMsg)}</span>` : '') + (OWN ? `Using your text: ${pl(OWN.words, 'word')} in ${pl(OWN.C.pages.length, 'part')}.` : 'It stays in this page: not uploaded, not in the link, gone after a reload.'); btOwn.btns[1].disabled = !OWN; }
    function syncQ() {
      const o = own() || st[st.p === 'A' ? 'qa' : 'qb'] === 'own'; selQ.set(own() ? 'own' : st[st.p === 'A' ? 'qa' : 'qb'], true); selQ.el.hidden = own(); boxQ.hidden = !o;
      if (inQ.value !== ownQ) inQ.value = ownQ;
      const typed = o || OWN; api.share(typed ? 'Copy link (without your text)' : null, typed ? 'Your own question and document stay in this page. The link opens the handbook with your settings.' : '');
    }
    function syncAll() {
      segPart.set(st.p, true); segSp.set(st.sp, true); slSz.set(st.sz, true); slOv.set(st.ov, true); selR.set(st.r, true); segSim.set(st.sim, true); slK.set(st.k, true); slB.set(st.b, true); slL.set(st.l, true); selA.set(st.ra, true); selB.set(st.rb, true);
      syncQ(); paintOwn(); syncGroups();
      partNote.textContent = { A: 'Follow one question from the text to the prompt. Where does the answer get lost?', B: 'Every chunk is a point. Which ones are close to the question?', C: 'One good answer proves little. Test two retrievers on 13 questions.' }[st.p];
    }
    function syncGroups() {
      const g = guessing(), p = st.p, on = new Set(g ? [{ A: gRunA, B: gRunB, C: gRunC }[p]] : { A: [gRunA, gQ, gCh, gRet, gOwn, gReset], B: [gRunB, gQ, gCh, gRet, gOwn, gReset], C: [gRunC, gCh, gA, gB, gRet, gReset] }[p]);
      [gRunA, gRunB, gRunC, gQ, gCh, gA, gB, gRet, gOwn, gReset].forEach(e => (e.hidden = !on.has(e)));
      metA.el.hidden = metB.el.hidden = abT.hidden = g;
      selR.el.hidden = p !== 'A'; segSim.el.hidden = p !== 'B'; slB.el.hidden = p === 'B';
      const sR = !g && curS() ? curS().variants.map((_, i) => A.scenarioSet(curS(), i)).filter(o => o.p === 'A').map(o => o.r) : [];   // a scenario keeps the slider that one of its versions needs
      slL.el.hidden = !(p === 'B' || (p === 'A' ? [st.r].concat(sR) : [st.ra, st.rb]).some(m => m === 'lsa' || m === 'hybrid'));
      PG.ui.retitle(gRet, p === 'B' ? 'Search' : 'Search and prompt');
    }
    function paintRail() {
      const c = cur.c, ix = cur.ix, stored = ix.chunks.reduce((s, x) => s + x.b - x.a, 0);
      if (st.p === 'A') { const ph = phase(), cut = ph.cut >= cur.C.pages.length; metA.set(cut ? ix.N : '–', cut ? stored : '–', ph.all ? `${cur.r.pr.used} / ${c.b}` : '–'); runA.info(ph.txt); }
      if (st.p === 'B') {
        const d = cur.dim[c.sim], r = d.r[cur.K - 1], top = cur.list[0]; if (off) metB.set('–', '–', '–'); else metB.set(`${cur.K} of ${A.lsa(ix).rank}`, d.level === 'none' || !r ? '–' : `${r}${cur.tie > 1 ? ' (tie)' : d.level === 'part' ? ' (piece)' : ''}`, top ? F(top.s, 3) : '–');
        runB.info(guessing() && st.guess == null ? '' : off ? 'Not searched yet. Sweep adds one latent dimension at a time.' : run >= 0 ? `K = ${cur.K}: ${r ? cur.tie > 1 ? `the answer ties with ${cur.tie - 1} others.` : `the answer ranks ${r} of ${ix.N}.` : 'searching.'}` : guessing() ? '' : 'Sweep adds one latent dimension at a time and ranks again.');
      }
      if (st.p === 'C') {
        const m = (k, d) => `<tr><th scope="row">${k}</th><td>${pct(cur.ma[d])}</td><td>${pct(cur.mb[d])}</td></tr>`;
        const html = `<table><tr><th></th><th scope="col" style="text-align:right"><span class="pg-abb" style="--abc:${C0('blue')}">A</span></th><th scope="col" style="text-align:right"><span class="pg-abb" style="--abc:${C0('purple')}">B</span></th></tr>${m('Recall@' + c.k, 'recall')}${m('In the prompt', 'inPrompt')}</table>`; if (abT._h !== html) { abT._h = html; abT.innerHTML = html; }
        runC.info(guessing() && st.guess == null ? '' : run >= 0 ? `${cur.n} of ${NQ} questions asked.` : guessing() ? '' : 'Every question goes to both retrievers.');
      }
      noteCh.textContent = st.p === 'A' && off ? 'Walk cuts the text into chunks of this size.' : `${pl(ix.N, 'chunk')} from ${pl(cur.C.pages.length, own() ? 'part' : 'page')}, ${stored} words stored for ${cur.C.n}. ${st.ov === Math.floor(st.sz / 2) && st.ov ? 'The overlap stops at half the size.' : ''}`;
      if (st.p !== 'C') { const kn = A.known(ix, cur.q.q); noteQ.textContent = !cur.q.q ? 'Type a question. Common words such as “the” and “can” are ignored.' : !kn.all.length ? 'Only common words here, so nothing can match.' : !kn.known.length ? 'None of these words is in the text, so nothing can match.' : `Search words: ${kn.known.join(', ')}.` + (kn.unknown.length ? ` Not in the text: ${kn.unknown.join(', ')}.` : ''); }
      noteRet.textContent = st.p === 'B' ? 'LSA learned these vectors from this text alone. K up to the number of independent chunks.' : { bm25: 'BM25 counts question words; rare words weigh more.', tfidf: 'Term frequency times inverse document frequency (TF-IDF): vectors compared by angle.', lsa: 'LSA groups words that occur together in this text.', hybrid: 'Adds 1 / (60 + rank) over the BM25 and the LSA list.' }[st.p === 'A' ? st.r : 'x'] || 'Both retrievers see the same chunks, k and budget.';
      slL.show();
    }

    /* ---------- stage ---------- */
    let cv = {}, el = {}, diag = null, offs = [];
    const NAME = { strip: 'All chunks of the text in order, bar height = score', map: 'Map of the chunks and the question on the first two latent dimensions', dim: 'Rank of the answer chunk against the number of latent dimensions', bars: 'Mean scores of both retrievers', curve: 'Recall and answers in the prompt against k' };
    const DRAW = { strip: drawStrip, map: drawMap, dim: drawDim, bars: drawBars, curve: drawCurve };
    const selOf = t => { const e = t.closest && t.closest('[data-sel]'); if (!e) return null; const [kind, a, b] = e.dataset.sel.split(':'); return { kind, id: b == null ? (/^\d+$/.test(a) ? +a : a) : a + ':' + b, a, b }; };
    function buildStage() {
      roomK = ''; offs.forEach(f => f()); offs = []; L.stage.innerHTML = '';
      L.stage.className = `pg-stage ra-stage ra-${st.p}` + (st.mx === 'classic' ? '' : ' ra-mix') + (guessing() ? ' ra-g' : ''); cv = {}; el = {}; diag = null;
      if (st.mx !== 'classic') {
        diag = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => { if (st.mx === 'pipe') insp.hover(id && id.startsWith('rg') ? { kind: 'box', id: id.slice(2) } : null); } });
        diag.addEventListener('click', onPanelBtn);
      }
      const card = (key, cls, parent) => (el[key] = PG.el(parent || L.stage, 'div', 'ra-card ' + cls));
      const canvas = (key, cls) => {
        const c = cv[key] = PG.canvas(L.stage, { label: NAME[key], cls });
        offs.push(PG.pointer(c.el, { hover: p => { const s = pick(key, p); c.el.style.cursor = s ? 'pointer' : 'default'; insp.hover(s); mark(); }, leave: () => { insp.hover(null); mark(); }, click: p => { const s = pick(key, p); if (s) act(s); } }));
        PG.keys(c.el);
        const k = e => onKey(key, e); c.el.addEventListener('keydown', k); offs.push(() => c.el.removeEventListener('keydown', k));
      };
      if (st.p === 'A') { card('q', 'ra-wide'); canvas('strip', 'ra-wide ra-strip'); const l = PG.el(L.stage, 'div', 'ra-left'); card('pg', 'ra-pg', l); card('list', 'ra-list', l); card('pr', 'ra-right'); }
      else if (st.p === 'B') { card('qb', 'ra-wide'); canvas('map', 'ra-map'); card('tab', ''); canvas('dim', 'ra-wide ra-dim'); }
      else { canvas('bars', 'ra-two'); canvas('curve', 'ra-two'); card('ev', 'ra-wide'); }
      // one listener for every clickable piece of HTML
      const on = (t, f) => { L.stage.addEventListener(t, f); offs.push(() => L.stage.removeEventListener(t, f)); };
      on('click', e => {
        const b = e.target.closest('[data-do]');
        if (b) { if (b.dataset.do === 'copy') copyPrompt(b); else { const n = cur.C.pages.length; st.pg = (shownPage() + (b.dataset.do === 'next' ? 1 : n - 1)) % n; paintPage(); } return; }
        const s = selOf(e.target); if (s) act(s);
      });
      on('pointerover', e => { if (e.pointerType === 'touch' || e.target.closest('canvas,.pg-dpanel')) return; const s = selOf(e.target); if (s || insp.hovered) { insp.hover(s); mark(); } });
      on('keydown', e => { if ((e.key === 'Enter' || e.key === ' ') && e.target.matches('div[data-sel],tr[data-sel]')) { e.preventDefault(); act(selOf(e.target)); } });
    }
    function act(s) {
      if (s.kind === 'q' && st.p === 'C') { st.cq = A.QS[s.a != null ? +s.a : s.id].id; save(); }
      if (s.kind === 'k' && !guessing()) { stopRun(); st.l = s.id; slL.set(st.l, true); save(); refresh(); }
      if (s.kind === 'ch' && st.p === 'A') st.pg = cur.ix.chunks[s.id].p;
      insp.toggle(s); if (s.kind === 'ch' && st.p === 'A') paintPage(); mark(); paintDiag();
    }
    function onKey(key, e) {
      const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key]; if (d == null && e.key !== 'Enter') return; e.preventDefault();
      const a = insp.pinned, cyc = (n, at) => Math.max(0, Math.min(n - 1, at < 0 ? (d < 0 ? n - 1 : 0) : at + (d || 0))), pin = s => { insp.pin(s); mark(); };
      if (hidden() && st.p !== 'A') return;
      if (key === 'strip') { if (!cur.ix.N || off) return; const i = cyc(cur.ix.N, a && a.kind === 'ch' ? a.id : -1); st.pg = cur.ix.chunks[i].p; pin({ kind: 'ch', id: i }); paintPage(); }
      else if (key === 'map') { const l = cur.list; if (!l.length) return; pin({ kind: 'ch', id: l[cyc(l.length, a && a.kind === 'ch' ? l.findIndex(o => o.i === a.id) : -1)].i }); }
      else if (key === 'dim') { if (guessing() || off) return; stopRun(); st.l = Math.max(1, Math.min(cur.full, cur.K + (d || 0))); slL.set(st.l, true); save(); compute(); insp.pin({ kind: 'k', id: st.l }); refresh(); }
      else if (key === 'bars') { const ks = MET.map(m => m[0]); pin({ kind: 'm', id: ks[cyc(4, a && a.kind === 'm' ? ks.indexOf(a.id) : -1)] }); }
      else if (key === 'curve') pin({ kind: 'kk', id: cyc(TOPN, a && a.kind === 'kk' ? a.id - 1 : -1) + 1 });
    }
    const setH = (e, html) => { if (e && e._h !== html) { e._h = html; e.innerHTML = html; } };
    // the pinned or hovered chunk, outlined everywhere it appears
    function mark() {
      const s = insp.active(), key = s ? s.kind + ':' + s.id : '';
      L.stage.querySelectorAll('[data-sel]').forEach(e => e.classList.toggle('on', e.dataset.sel === key || (st.mx === 'pipe' && st.p === 'C' && e.dataset.sel === 'q:' + ids.indexOf(st.cq))));
      drawAll();
    }

    /* ---------- text with marks ---------- */
    const spans = () => cur.q.at;
    // the words a..b of a page as HTML: question words in gold, answer sentences underlined in green
    function words(p, a, b) {
      const w = cur.C.pages[p].words, S = spans().filter(s => s.p === p); let o = '', inU = false;
      for (let i = a; i < b; i++) {
        const an = S.some(s => i >= s.a && i < s.b); if (inU && !an) { o += '</u>'; inU = false; } if (i > a) o += ' '; if (!inU && an) { o += '<u>'; inU = true; }
        const t = w[i].w, m = A.marks(t).filter(x => cur.qset.has(x.w)); let at = 0;
        m.forEach(x => { o += esc(t.slice(at, x.a)) + `<mark>${esc(t.slice(x.a, x.b))}</mark>`; at = x.b; }); o += esc(t.slice(at));
      }
      return o + (inU ? '</u>' : '');
    }
    function evid(i) { const h = spans().map(s => A.holds(cur.ix.chunks[i], s)); return h.includes('whole') ? 'whole' : h.includes('part') ? 'part' : 'none'; }
    const evTag = i => ({ whole: '<b class="ra-tagl a">answer</b>', part: '<b class="ra-tagl p">piece of answer</b>', none: '' }[evid(i)]);
    // about 24 words of a chunk: from the answer if it is there, else the stretch with the most question words
    function snippet(c) {
      const W = 26; if (c.b - c.a <= W) return [c.a, c.b];
      const s = spans().find(x => A.holds(c, x) !== 'none'); let at = c.a;
      if (s) at = Math.max(c.a, Math.min(c.b - W, s.a - 3));
      else { const w = cur.C.pages[c.p].words, hit = []; for (let i = c.a; i < c.b; i++) hit.push(A.marks(w[i].w).some(x => cur.qset.has(x.w)) ? 1 : 0); let best = -1; for (let i = 0; i + W <= hit.length; i++) { let n = 0; for (let j = 0; j < W; j++) n += hit[i + j]; if (n > best) { best = n; at = c.a + i; } } }
      return [at, at + W];
    }
    const pageName = p => `${own() ? '' : 'p. ' + (p + 1) + ' · '}${cur.C.pages[p].t}`;

    /* ---------- Part A: HTML ---------- */
    const allOf = (v, f) => v.every(f), OK = '✓', NO = '✕';
    function chips(x0) {
      const { r, c, q, ix } = x0 || cur, t = r.tr, two = t.length > 1, some = n => `${n} of ${t.length}`;
      if (!t.length) { const why = q.kind === 'none' ? 'no answer exists' : 'no answer marked', k = r.pr.n; return [['split', 's', pl(ix.N, 'chunk')], ['search', 's', r.list.length ? pl(r.list.length, 'match').replace('matchs', 'matches') : 'no match'], ['top', 's', pl(Math.min(c.k, r.list.length), 'chunk') + ' kept'], ['budget', 's', k ? pl(k, 'chunk') + (k > 1 ? ' fit' : ' fits') : 'no source'], ['reader', r.ans.found ? (q.kind === 'none' ? 'bad' : 's') : (q.kind === 'none' ? 'ok' : 's'), r.ans.found ? 'quotes a sentence' : 'not found']].map(x => x.concat(why)); }
      const cut = t.filter(x => x.state === 'cut').length, rk = t.map(x => (x.rank ? x.rank : x.part ? x.part + (x.whole ? '' : '½') : '–')), top = t.filter(x => x.top).length, piece = t.some(x => !x.whole && x.part > 0 && x.part <= c.k), inn = t.filter(x => x.in).length, pin = t.some(x => !x.whole && x.partIn), gone = t.some(x => !x.rank && !x.part);
      const b = r.ans.best, qOk = r.ans.found && b && t.some(x => x.span.p === b.p && b.a <= x.span.a && b.b >= x.span.b), qPart = r.ans.found && b && t.some(x => x.span.p === b.p && b.j === x.span.j);
      const lvl = (n, pc) => (n === t.length ? 'ok' : n || pc ? 'warn' : 'bad'), sg = s => ({ ok: OK, warn: '◐', bad: NO }[s]);
      const o = [['split', cut ? (cut < t.length ? 'warn' : 'bad') : 'ok', cut ? (two ? some(cut) + ' cut' : 'answer cut in two') : 'answer whole'],
        ['search', gone ? (t.some(x => x.rank) ? 'warn' : 'bad') : cut ? 'warn' : 'ok', gone && !two ? 'not returned' : two ? 'ranks ' + rk.map(x => String(x).replace('½', ' (piece)')).join(' and ') : t[0].whole ? 'rank ' + t[0].rank : `a piece at rank ${t[0].part}`],
        ['top', lvl(top, piece), two ? some(top) + ' inside' : top ? `inside top ${c.k}` : piece ? 'only a piece' : `outside top ${c.k}`],
        ['budget', lvl(inn, pin), two ? some(inn) + ' in the prompt' : inn ? 'in the prompt' : pin ? 'only a piece' : top || piece ? 'did not fit' : 'not in the prompt'],
        ['reader', qOk ? (two ? 'warn' : 'ok') : qPart ? 'warn' : 'bad', !r.ans.found ? 'not found' : qOk ? (two ? 'quotes one of 2' : 'quotes the answer') : qPart ? 'quotes a piece' : 'quotes other text']];
      return o.map(x => [x[0], x[1], x[2], sg(x[1])]);
    }
    const CHIP = { split: '1 · Split', search: '2 · Search', top: '3 · Top k', budget: '4 · Budget', reader: '5 · Reader' };
    // the checks that the run has passed
    const passed = ph => ({ split: ph.vec, search: ph.top || ph.scored >= cur.C.pages.length, top: ph.top, budget: ph.fill >= cur.r.pr.items.length && ph.top, reader: ph.ans });
    function paintQ() {
      const ph = phase(), seen = passed(ph), b = cur.r.ans.best;
      const ch = chips().map(([id, s, txt, sg]) => `<button type="button" class="ra-chip ${seen[id] ? s : ''}" data-sel="chip:${id}"><span>${CHIP[id]}</span>${seen[id] ? `<b>${sg && sg.length === 1 ? sg + ' ' : ''}</b>${esc(txt)}` : '…'}</button>`).join('');
      const rd = !ph.ans ? '<span>Reader: waiting for the prompt.</span>' : !cur.r.pr.n ? '<b>Reader:</b> not found in the sources. The prompt holds no source.' : cur.r.ans.found ? `<b>Reader quotes [${b.n}]:</b> “<span class="${NOTEX}">${esc(b.text)}</span>”` : `<b>Reader:</b> not found in the sources.${cur.r.tr.some(t => t.in) ? ' The answer is there, but it shares too few words with the question.' : ''}`;
      setH(el.q, `<p class="ra-qt ${NOTEX}">${cur.q.q ? esc(cur.q.q) : 'Type a question on the left.'}<small>${A.KIND[cur.q.kind]}</small></p><div class="ra-chips">${ch}</div><div class="ra-read ${ph.ans && cur.r.ans.found ? 'q' : ''}" role="button" tabindex="0" data-sel="chip:reader">${rd}</div>`);
    }
    function shownPage() {
      if (st.pg != null && st.pg < cur.C.pages.length) return st.pg;
      const t = cur.r.tr, x = t.find(y => y.state !== 'in') || t[0]; return x ? x.span.p : cur.r.list.length ? cur.ix.chunks[cur.r.list[0].i].p : 0;
    }
    function paintPage() {
      if (!el.pg) return; const p = shownPage(); if (!cur.C.pages[p]) { setH(el.pg, '<p class="pg-note">No text.</p>'); return; }
      pageRoom(); setH(el.pg, pageHtml(p, p < phase().cut)); markOnly();
    }
    // the panel is as tall as its tallest page (of the 24 longest), so turning a page or pinning a chunk moves nothing
    function pageRoom() {
      const w = el.pg.clientWidth, c = cur.c, key = [w, own() ? 'o' + ver : 'h', c.sp, c.sz, c.ov, cur.q.q].join('|'); if (!w || el.pg._k === key) return; el.pg._k = key;
      let h = 0; el.pg.style.minHeight = ''; el.pg._h = null; el.pg.style.alignSelf = 'start';
      cur.C.pages.map((P, i) => [P.n, i]).sort((x, y) => y[0] - x[0]).slice(0, 24).forEach(([n, i]) => { el.pg.innerHTML = pageHtml(i, true); h = Math.max(h, el.pg.offsetHeight + (n > 66 ? 24 : 0)); });
      el.pg.style.alignSelf = ''; el.pg.style.minHeight = Math.max(h, el.pg._room || 0) + 'px';
    }
    function pageHtml(p, cut) {
      const P = cur.C.pages[p], cs = cur.ix.chunks.filter(c => c.p === p), W = 66, pin = insp.pinned && insp.pinned.kind === 'ch' ? cur.ix.chunks[insp.pinned.id] : null, sp = spans().find(s => s.p === p);
      let a = 0, b = P.n; if (P.n > W) { const f = pin && pin.p === p ? pin.a : sp ? sp.a - 14 : cs.length && cur.r.list.length ? (cs.find(c => c.i === cur.r.list[0].i) || cs[0]).a : 0; a = Math.max(0, Math.min(P.n - W, f)); b = a + W; }
      let html = '';
      if (!cut) html = words(p, a, b);
      else for (let i = a; i < b;) {
        const mem = cs.filter(c => i >= c.a && i < c.b), st0 = cs.find(c => c.a === i); let j = i + 1; while (j < b && !cs.some(c => c.a === j || c.b === j)) j++;
        const own1 = mem[mem.length - 1], k = cs.indexOf(own1); if (st0) html += `<b class="ra-tag${cs.indexOf(st0) % 2 ? ' odd' : ''}" data-sel="ch:${st0.i}">✂&#xFE0E; chunk ${st0.i + 1}</b>`;
        html += `<span class="ra-seg${mem.length > 1 ? ' two' : k % 2 ? ' odd' : ''}" data-sel="ch:${own1.i}">${words(p, i, j)} </span>`; i = j;
      }
      return `<div class="ra-hd"><button type="button" class="ra-mini" data-do="prev" aria-label="Previous page"${cur.C.pages.length < 2 ? ' disabled' : ''}>‹</button><button type="button" class="ra-mini" data-do="next" aria-label="Next page"${cur.C.pages.length < 2 ? ' disabled' : ''}>›</button><span>${esc(pageName(p))}</span><small>${cut ? pl(cs.length, 'chunk') : 'not cut yet'}</small></div><div class="ra-tx ${NOTEX}">${a > 0 ? '… ' : ''}${html}${b < P.n ? ' …' : ''}</div><div class="ra-key"><span><u>answer</u></span><span><mark>question word</mark></span>${cur.ix.chunks.length && st.ov && cut ? '<span>striped: in two chunks</span>' : ''}</div>`;
    }
    function markOnly() { const s = insp.active(), key = s ? s.kind + ':' + s.id : ''; el.pg.querySelectorAll('[data-sel]').forEach(e => e.classList.toggle('on', e.dataset.sel === key)); }
    const scTxt = s => F(s, cur.c.r === 'hybrid' ? 4 : 2);
    function paintList() {
      const { r, c, ix } = cur, ph = phase(), done = ph.scored >= cur.C.pages.length, l = done ? r.list : r.list.filter(o => ix.chunks[o.i].p < ph.scored), mx = r.list.length ? r.list[0].s : 1; let o = '';
      const nr = Math.min(TOPN, Math.max(c.k, r.list.length + 1));       // set by the settings, not by the run
      for (let j = 0; j < nr; j++) {
        const cutL = `<div class="ra-cut">${ph.top ? `top k = ${c.k} ends here` : ''}</div>`; if (j === c.k && c.k < TOPN) o += cutL;
        if (!l[j]) { o += `<div class="ra-row none"><span></span><span>${j === l.length ? (ph.scored ? (done ? (r.list.length ? (c.r === 'lsa' || c.r === 'hybrid' ? 'No more chunks.' : 'No other chunk shares a word with the question.') : 'No chunk matches: the question has no word that the text knows.') : 'scoring…') : hidden() ? 'Shown after your guess.' : 'Not scored yet.') : ''}</span></div>`; continue; }
        const i = l[j].i, ch = ix.chunks[i], it = r.pr.items.find(x => x.i === i), k = r.pr.items.indexOf(it), [a, b] = snippet(ch), kept = ph.top && it, nofit = kept && !it.in && k < ph.fill;
        o += `<div class="ra-row ${kept ? (nofit ? 'nofit' : 'keep') : ph.top ? 'low' : ''}" role="button" tabindex="0" data-sel="ch:${i}" aria-label="Rank ${j + 1}: chunk ${i + 1}, ${esc(pageName(ch.p))}, score ${scTxt(l[j].s)}${evid(i) === 'whole' ? ', holds the answer' : evid(i) === 'part' ? ', holds a piece of the answer' : ''}${nofit ? ', did not fit' : ''}"><span class="ra-rk">${j + 1}</span><div style="min-width:0"><div class="ra-r1"><span>${esc(cur.C.pages[ch.p].t)}</span>${evTag(i)}${nofit ? '<b class="ra-tagl r">no room</b>' : ''}<em>${scTxt(l[j].s)}</em></div><div class="ra-tx ${NOTEX}">${a > ch.a ? '… ' : ''}${words(ch.p, a, b)}${b < ch.b ? ' …' : ''}</div></div></div>`;
      }
      if (c.k >= nr) o += `<div class="ra-cut">${ph.top ? `top k = ${c.k} ends here` : ''}</div>`;
      setH(el.list, `<div class="ra-hd"><span>Ranked chunks</span><small>${SHORT[c.r]} score</small></div>${o}`);
    }
    function paintPrompt() {
      const { r, c } = cur, pr = r.pr, ph = phase(), scale = Math.max(c.b * 1.04, pr.items.reduce((s, x) => s + x.tok, pr.base)), w = t => `style="width:${(100 * t / scale).toFixed(3)}%"`, vis1 = j => (j < ph.fill ? '' : ' ra-hid'), out = pr.items.filter(x => !x.in), full = ph.ans || (ph.top && ph.fill >= pr.items.length);
      const meter = `<div class="ra-meter"><i class="s" ${w(pr.inst)} data-sel="pp:inst" title="Instructions: ${pr.inst} tokens"></i>${pr.items.map((x, j) => `<i class="${x.in ? '' : 'x'}${vis1(j)}" ${w(x.tok)} data-sel="pp:${x.n}" title="Source ${x.n}: ${x.tok} tokens">${100 * x.tok / scale > 8 ? '<b>[' + x.n + ']</b>' : ''}</i>`).join('')}<i class="s" ${w(pr.ques)} data-sel="pp:ques" title="Question: ${pr.ques} tokens"></i><div class="ra-lim" style="left:${(100 * c.b / scale).toFixed(2)}%"><span>budget ${c.b}</span></div></div>`;
      // the question's segment is drawn before the budget line only when everything fits, so put it right after the instructions
      const m2 = meter.replace(/(<i class="s"[^>]*pp:inst.*?<\/i>)([\s\S]*?)(<i class="s"[^>]*pp:ques.*?<\/i>)/, '$1$3$2');
      const part = (id, cls, html, v) => `<div class="ra-part ra-tx ${cls}${v || ''} ${NOTEX}" role="button" tabindex="0" data-sel="pp:${id}">${html}</div>`;
      setH(el.pr, `<div class="ra-hd"><span>The prompt</span><button type="button" class="ra-mini" data-do="copy" title="Copy the exact prompt, for your own chatbot"${full ? '' : ' disabled'}>Copy</button><small>≈ ${full || ph.fill ? (ph.fill ? pr.items[ph.fill - 1].after : pr.base) : pr.base} of ${c.b} tokens</small></div>${m2}`
        + part('inst', 's', esc(A.INSTRUCTION)) + pr.items.map((x, j) => (x.in ? part(x.n, '', `<b>[${x.n}] ${esc(cur.C.pages[cur.ix.chunks[x.i].p].t)}:</b> ${words(cur.ix.chunks[x.i].p, cur.ix.chunks[x.i].a, cur.ix.chunks[x.i].b)}`, vis1(j)) : '')).join('') + part('ques', 'q', '<b>Question:</b> ' + esc(cur.q.q))
        + out.map((x, j) => `<div class="ra-out${vis1(pr.items.indexOf(x))}" role="button" tabindex="0" data-sel="pp:${x.n}">${j ? `Rank ${x.n} is not tried: the filling has stopped.` : `Rank ${x.n} does not fit: it needs ${x.tok} tokens, ${Math.max(0, c.b - x.after)} are left.`}${evTag(x.i) ? ' ' + evTag(x.i) : ''}</div>`).join('')
        + (pr.base > c.b ? '<p class="pg-note ra-msg">The instructions and the question alone are over the budget.</p>' : ''));
    }
    const promptText = () => [A.INSTRUCTION, ...cur.r.pr.items.filter(x => x.in).map(x => x.line), 'Question: ' + cur.q.q].join('\n\n');
    function copyPrompt(b) { const done = t => { b.textContent = t; setTimeout(() => (b.textContent = 'Copy'), 1500); }; if (navigator.clipboard) navigator.clipboard.writeText(promptText()).then(() => done('Copied'), () => done('Failed')); else done('Failed'); }

    /* ---------- Parts B and C: tables ---------- */
    function paintTab() {
      if (!el.tab) return; setH(el.qb, `<p class="ra-qt ${NOTEX}" style="margin:0">${cur.q.q ? esc(cur.q.q) : 'Type a question on the left.'}<small>${A.KIND[cur.q.kind]}</small></p>`);
      const { list, c, ix, rank, dim } = cur, hide = off || (hidden() && run < 0 && st.guess == null), sh = i => ix.chunks[i], rows = list.slice(0, TOPN), ansRow = list.findIndex(o => evid(o.i) === dim[c.sim].level && dim[c.sim].level !== 'none');
      const row = (o, j, x) => (o && !hide ? `<tr data-sel="ch:${o.i}" tabindex="0" class="${j < c.k ? 'topk' : ''}"><td class="n">${j + 1}</td><td title="${esc(pageName(sh(o.i).p))}"><div class="ra-2l">${evTag(o.i).replace('piece of answer', 'piece')}${esc(cur.C.pages[sh(o.i).p].t)}</div></td>${['cos', 'dot', 'dist', 'map'].map(k => `<td class="n">${rank[k].get(o.i) || '–'}</td>`).join('')}</tr>` : `<tr class="wait"><td class="n">0</td><td>${x || ''}</td><td></td><td></td><td></td><td></td></tr>`);
      let o = ''; for (let j = 0; j < TOPN; j++) o += row(rows[j], j);
      o += ansRow >= TOPN ? row(list[ansRow], ansRow) : row(null);
      const th = (k, t) => `<th scope="col" class="n${c.sim === k ? ' now' : ''}">${t}</th>`;
      setH(el.tab, `<div class="ra-hd"><span>Ranking in ${cur.K === 1 ? 'one dimension' : `all ${cur.K} dimensions`}</span><small>by ${SIMS[c.sim].toLowerCase()}</small></div>${hide ? `<p class="pg-note" style="position:absolute;margin-top:2.6em">${off ? 'Not searched yet: press Sweep.' : 'Shown after your guess.'}</p>` : !list.length ? '<p class="pg-note" style="position:absolute;margin-top:2.6em">No word of the question is in the text: a zero vector has no direction, so nothing is ranked.</p>' : ''}
        <table class="ra-tab ra-rank"><colgroup><col style="width:1.9em"><col><col style="width:2.7em"><col style="width:2.7em"><col style="width:2.8em"><col style="width:3.1em"></colgroup><thead><tr><th scope="col" class="n">#</th><th scope="col">Chunk from</th>${th('cos', 'cos')}${th('dot', 'dot')}${th('dist', 'dist')}<th scope="col" class="n">map</th></tr></thead><tbody>${o}</tbody></table><p class="pg-note" style="margin-top:.4em">The last four columns are ranks: by cosine, dot product and distance in ${cur.K === 1 ? '1 dimension' : cur.K + ' dimensions'}, and by ${SIMS[c.sim].toLowerCase()} on the 2-D map. ${c.sim === 'dist' ? 'For distance, smaller is closer.' : ''}</p>`);
    }
    const STATE = { in: ['✓ in prompt', 'ok'], cut: ['cut in two', 'no'], missed: ['not returned', 'no'], low: ['below top k', 'no'], budget: ['no room', 'no'] };
    function cellTxt(r, q) {
      if (!q.spans.length) return r.ans.found ? ['quotes other text', 'no'] : ['“not found” ✓', 'ok'];
      const n = r.tr.filter(t => t.in).length; if (r.tr.length > 1) return [`ranks ${r.tr.map(t => t.rank || '–').join(', ')} · ${n} of ${r.tr.length} in`, n === r.tr.length ? 'ok' : 'no'];
      const t = r.tr[0]; return [(t.rank ? t.rank + ' · ' : '') + STATE[t.state][0], STATE[t.state][1]];
    }
    function paintEv() {
      if (!el.ev) return; const hide = hidden() && st.guess == null, n = hide ? 0 : cur.n;
      const rows = A.QS.map((q, i) => { const show = i < n, a = cellTxt(cur.a[i], q), b = cellTxt(cur.b[i], q); return `<tr data-sel="q:${i}" tabindex="0"><td title="${esc(q.q)}">${esc(q.q)}</td><td class="ra-hs">${A.KIND[q.kind]}</td><td class="${show ? a[1] : 'ra-wait'}"><span>${a[0]}</span></td><td class="${show ? b[1] : 'ra-wait'}"><span>${b[0]}</span></td></tr>`; }).join('');
      setH(el.ev, `<table class="ra-tab ra-wrap"><colgroup><col><col class="ra-hs" style="width:23%"><col style="width:21%"><col style="width:21%"></colgroup><thead><tr><th scope="col">Question</th><th scope="col" class="ra-hs">What it tests</th><th scope="col"><span class="pg-abb" style="--abc:${C0('blue')}">A</span> ${SHORT[cur.c.ra]}</th><th scope="col"><span class="pg-abb" style="--abc:${C0('purple')}">B</span> ${SHORT[cur.c.rb]}</th></tr></thead><tbody>${rows}</tbody></table><p class="pg-note" style="margin-top:.4em">The number is the rank of the first chunk that holds the whole answer sentence. Click a row for its scores.</p>`);
    }

    /* ---------- drawing ---------- */
    function drawAll() { if (cur) Object.keys(cv).forEach(k => { if (cv[k].visible()) DRAW[k](); }); }
    const start = (key, b) => { const c = cv[key], f = c.fit(), C = PG.col(); f.ctx.clearRect(0, 0, f.w, f.h); return { c, ctx: f.ctx, w: f.w, h: f.h, C, b: { l: b[0], r: f.w - b[1], t: b[2], b: f.h - b[3] } }; };
    const line = (ctx, p, color, w, dash) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); p.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); ctx.restore(); };
    const small = (ctx, C, s, x, y, align, color) => PG.text(ctx, s, x, y, { C, size: 11, align: align || 'center', color: color || C.ink2, halo: true });
    const title = (ctx, C, s, x, y) => PG.text(ctx, s, x, y, { C, size: 12, bold: true });
    const wid = (ctx, C, s, z, bold) => { ctx.font = `${bold ? 700 : 600} ${z}px ${C.font}`; return ctx.measureText(s).width; };
    const fitT = (ctx, C, list, room, z, bold) => list.find(s => wid(ctx, C, s, z, bold) <= room) || '';
    const hatch = (ctx, x, y, w, h, color) => { ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip(); ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.beginPath(); for (let k = x - h; k < x + w; k += 5) { ctx.moveTo(k, y + h); ctx.lineTo(k + h, y); } ctx.stroke(); ctx.restore(); };
    const rbox = (ctx, x, y, w, h, r) => { ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, w, h, r); else ctx.rect(x, y, w, h); };
    // all chunks in the order of the text: width = words, height = score
    function drawStrip() {
      const nums = [];   // the ranks, drawn last, on top of the lines around the answer
      const { c, ctx, w, h, C } = start('strip', [0, 0, 0, 0]), ph = phase(), { ix, r } = cur, P = cur.C.pages, n = P.length, gap = n > 30 ? 1 : 4, l = 8, W = w - 16 - gap * (n - 1), u = W / Math.max(1, cur.C.n), X = (p, a) => l + p * gap + (P[p].at + a) * u, t = 34, b = h - 18, sel = insp.active();
      title(ctx, C, own() ? 'Your text' : 'The handbook', l, 11); small(ctx, C, fitT(ctx, C, ['each box is a chunk; the bar is its score; numbers are ranks', 'bars: scores; numbers: ranks', ''], w - 130, 11), w - 8, 11, 'right');
      const sc = new Map(), mx = Math.max(1e-12, ...r.list.map(o => o.s)); r.list.forEach((o, j) => sc.set(o.i, [o.s, j]));
      P.forEach((pg, p) => { ctx.fillStyle = PG.rgba(C.slate, 0.12); ctx.fillRect(X(p, 0), t, pg.n * u, b - t); if (n <= 20) small(ctx, C, String(p + 1), X(p, pg.n / 2), h - 8); });
      const boxes = [];
      // overlapping chunks: each is drawn over its own words only up to the next one's start
      ix.chunks.forEach((ch, i) => {
        const nx = ix.chunks[i + 1], e = nx && nx.p === ch.p ? nx.a : ch.b, x0 = X(ch.p, ch.a), x1 = X(ch.p, e), cut = ch.p < ph.cut; boxes.push({ i, x0, x1 }); if (!cut) return;
        const s = ch.p < ph.scored ? sc.get(i) : null, it = r.pr.items.findIndex(y => y.i === i), kept = ph.top && it >= 0, no = kept && !r.pr.items[it].in && it < ph.fill;
        if (s) { const bh = Math.max(2, (b - t - 13) * Math.max(0, s[0]) / mx); if (no) hatch(ctx, x0, b - bh, x1 - x0, bh, C.rose); else { ctx.fillStyle = PG.rgba(C.teal, kept ? 0.85 : 0.35); rbox(ctx, x0, b - bh, x1 - x0, bh, [Math.min(3, bh / 2), Math.min(3, bh / 2), 0, 0]); ctx.fill(); } if (s[1] < TOPN && x1 - x0 > 8 && (kept || !ph.top)) nums.push([String(s[1] + 1), (x0 + x1) / 2, Math.max(t + 7, b - bh - 7)]); }
        ctx.strokeStyle = C.line; ctx.lineWidth = 1; rbox(ctx, x0, t, x1 - x0, b - t, 3); ctx.stroke();
      });
      spans().forEach(s => { const x0 = X(s.p, s.a), x1 = X(s.p, s.b); ctx.fillStyle = C.green; ctx.fillRect(x0, b + 1, x1 - x0, 4); line(ctx, [[x0, t], [x0, b]], C.green, 1.4, [3, 2]); line(ctx, [[x1, t], [x1, b]], C.green, 1.4, [3, 2]); const lx = Math.max(l + 20, Math.min(w - 28, (x0 + x1) / 2)); PG.text(ctx, 'answer', lx, t - 7, { C, size: 11, bold: true, align: 'center', color: C.green, halo: true }); });
      nums.forEach(([s, x, y]) => PG.text(ctx, s, x, y, { C, size: 12, bold: true, align: 'center', halo: true }));
      if (sel && sel.kind === 'ch' && boxes[sel.id]) { const q = boxes[sel.id]; ctx.strokeStyle = C.ink; ctx.lineWidth = 2.4; ctx.strokeRect(q.x0, t, q.x1 - q.x0, b - t); }
      if (off) PG.waitTag(ctx, ['Not cut and not searched yet: press Walk', 'Press Walk'], w / 2, (t + b) / 2, C);
      c.map = { boxes: boxes.filter(q => ix.chunks[q.i].p < ph.cut), t, b };
      c.el.setAttribute('aria-label', `${NAME.strip}. ${off ? 'Not cut yet: press Walk.' : `${pl(ix.N, 'chunk')}, ${r.list.length} with a score. Left and right arrow keys step through the chunks.`}`);
    }
    function dotAt(ctx, x, y, r, sh, fill, stroke, lw) { if (sh < 3) PG.marker(ctx, x, y, r, sh, fill, stroke, lw); else { ctx.beginPath(); ctx.moveTo(x, y - r * 1.2); ctx.lineTo(x + r * 1.2, y); ctx.lineTo(x, y + r * 1.2); ctx.lineTo(x - r * 1.2, y); ctx.closePath(); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1.4; ctx.stroke(); } } }
    function drawMap() {
      const { c, ctx, w, h, C } = start('map', [0, 0, 0, 0]), { ix, P, f, list, c: g } = cur, sel = insp.active(), z = i => [P[i][0] || 0, P[i][1] || 0], q = [f[0] || 0, f[1] || 0], has = list.length > 0, hide = off || (hidden() && st.guess == null), pts = ix.chunks.map((x, i) => z(i)).concat([[0, 0]], has ? [q] : []);
      // the topic legend, laid out first: a narrow map needs a third row
      const leg = []; let lx = 10, row = 0; if (!own()) A.TOPICS.forEach(t => { const tw = wid(ctx, C, t, 11) + 26; if (lx + tw > w - 4 && lx > 10) { lx = 10; row++; } leg.push([t, lx, row]); lx += tw; });
      const rows = Math.max(2, row + 1), room = own() ? w - 20 : row + 1 < rows ? w - 20 : w - lx - 8;
      const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), px = 0.06 * (Math.max(...xs) - Math.min(...xs) || 1), py = 0.06 * (Math.max(...ys) - Math.min(...ys) || 1), top = 28, bot = own() ? 24 : 10 + 16 * rows, V = PG.view({ x0: Math.min(...xs) - px, x1: Math.max(...xs) + px, y0: Math.min(...ys) - py, y1: Math.max(...ys) + py }, w, h - top - bot, { equal: true, pad: 14 }), X = p => V.X(p[0]), Y = p => top + V.Y(p[1]);
      title(ctx, C, w > 300 ? 'Map: the first 2 latent dimensions' : 'Map: 2 latent dimensions', 10, 13);
      line(ctx, [[0, Y([0, 0])], [w, Y([0, 0])]], PG.rgba(C.line, 0.9), 1); line(ctx, [[X([0, 0]), top], [X([0, 0]), h - bot]], PG.rgba(C.line, 0.9), 1);
      // the axis names go where the fewest points are
      const O = [X([0, 0]), Y([0, 0])], free = l => l.filter(([cx, cy]) => cx > 42 && cx < w - 42 && cy > top + 4 && cy < h - bot - 5).map(a => [a, pts.filter(p => Math.abs(X(p) - a[0]) < 48 && Math.abs(Y(p) - a[1]) < 13).length]).sort((a, b) => a[1] - b[1])[0];
      const n1 = free([[w - 50, O[1] + 10], [w - 50, O[1] - 9], [O[0] - 50, O[1] + 10], [O[0] - 50, O[1] - 9], [w - 50, h - bot - 8]]), n2 = free([[O[0] + 46, top + 7], [O[0] - 46, top + 7], [O[0] + 46, h - bot - 7], [O[0] - 46, h - bot - 7]]), used = [];
      [[n1, 'dimension 1 →'], [n2, '↑ dimension 2']].forEach(([n, s]) => { if (n) { small(ctx, C, s, n[0][0], n[0][1]); used.push([n[0][0], n[0][1], 40]); } });
      const topk = hide ? [] : list.slice(0, g.k), Rk = new Map(topk.map((o, j) => [o.i, j + 1])), marks = [];
      if (has && g.sim !== 'dist' && Math.hypot(...q) > 1e-6) { const e = Math.hypot(...q), t = 3 * Math.max(...xs.map(Math.abs), ...ys.map(Math.abs)) / e; ctx.save(); ctx.beginPath(); ctx.rect(0, top, w, h - top - bot); ctx.clip(); line(ctx, [[X([0, 0]), Y([0, 0])], [X([q[0] * t, 0]), Y([0, q[1] * t])]], PG.rgba(C.gold, 0.8), 1.4, [2, 4]); ctx.restore(); }
      if (has) topk.forEach(o => line(ctx, [[X(q), Y(q)], [X(z(o.i)), Y(z(o.i))]], C.teal, 1.8));
      ix.chunks.forEach((ch, i) => { const p = z(i), x = X(p), y = Y(p), tp = own() ? 0 : cur.C.pages[ch.p].c, col = own() ? C.blue : C[TCOL[tp]], on = sel && sel.kind === 'ch' && sel.id === i, ev = evid(i); if (ev !== 'none') { ctx.beginPath(); ctx.arc(x, y, 11, 0, 7); ctx.strokeStyle = C.green; ctx.lineWidth = 2.6; ctx.setLineDash(ev === 'part' ? [4, 3] : []); ctx.stroke(); ctx.setLineDash([]); } dotAt(ctx, x, y, on ? 7.5 : 5.5, tp, PG.rgba(col, Rk.has(i) || !topk.length ? 0.95 : 0.5), on ? C.ink : C.surface, on ? 2.4 : 1.2); marks.push({ i, x, y }); });
      // labels last: ranks of the top k, then the answer and the question
      const put =(s, x, y, o) => { const tw = wid(ctx, C, s, o.size, true) / 2; for (const [dx, dy] of [[0, -15], [0, 16], [16 + tw, 0], [-16 - tw, 0], [12 + tw, -13], [-12 - tw, -13], [12 + tw, 14], [0, -28], [0, 29]]) { const cx = Math.max(tw + 3, Math.min(w - tw - 3, x + dx)), cy = y + dy; if (cy < top + 4 || cy > h - bot - 2 || used.some(u => Math.abs(u[0] - cx) < u[2] + tw + 2 && Math.abs(u[1] - cy) < 12)) continue; used.push([cx, cy, tw]); PG.text(ctx, s, cx, cy, Object.assign({ C, bold: true, align: 'center', halo: true }, o)); return; } };
      if (has) { const x = X(q), y = Y(q); ctx.beginPath(); for (let k = 0; k < 10; k++) { const a = -Math.PI / 2 + k * Math.PI / 5, rr = k % 2 ? 4.6 : 10.5; ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); } ctx.closePath(); ctx.fillStyle = C.gold; ctx.fill(); ctx.strokeStyle = C.ink; ctx.lineWidth = sel && sel.kind === 'query' ? 2.8 : 1.4; ctx.stroke(); used.push([x, y, 8]); put('question', x, y, { size: 12 }); }
      const an = marks.filter(m => evid(m.i) !== 'none'); if (an.length) { const m = an.find(x => evid(x.i) === 'whole') || an[0]; put(evid(m.i) === 'whole' ? 'answer' : 'piece of answer', m.x, m.y, { size: 11.5, color: C.green }); }
      topk.forEach(o => { const m = marks[o.i]; put('#' + Rk.get(o.i), m.x, m.y, { size: 11.5 }); });
      leg.forEach(([t, x, r], i) => { const ly = h - 13 - 16 * (rows - 1 - r); dotAt(ctx, x + 5, ly, 4.5, i, C[TCOL[i]]); PG.text(ctx, t, x + 14, ly, { C, size: 11, color: C.ink2 }); });
      small(ctx, C, fitT(ctx, C, [hide ? '' : 'lines go to the top k of the full ranking', hide ? '' : 'lines: top k', ''], room, 11), w - 8, h - (own() ? 10 : 12), 'right');
      if (off) PG.waitTag(ctx, ['Not searched yet: press Sweep', 'Press Sweep'], w / 2, top + 12, C);
      c.map = { marks, q: has ? { x: X(q), y: Y(q) } : null };
      c.el.setAttribute('aria-label', `${NAME.map}. ${topk.length ? 'Closest in the full ranking: ' + topk.slice(0, 3).map(o => pageName(ix.chunks[o.i].p)).join('; ') + '.' : ''} Arrow keys step through the ranking.`);
    }
    const DS = { cos: ['teal', [], 0], dot: ['orange', [7, 4], 1], dist: ['slate', [2, 4], 2] };
    function drawDim() {
      const { c, ctx, w, h, C, b } = start('dim', [38, 14, 28, 32]), { dim, full, ix, K, c: g } = cur, hide = hidden() && st.guess == null, lv = dim.cos.level; c.map = null;
      title(ctx, C, w > 420 ? (lv === 'part' ? 'Rank of the best chunk with a piece of the answer' : 'Rank of the answer chunk') : 'Answer rank', 10, 13);
      const msg = hide ? 'Shown after your guess.' : lv === 'none' ? (cur.q.kind === 'none' ? 'The handbook has no answer to this question, so there is no rank to follow.' : 'No answer sentence is marked, so there is no rank to follow.') : !cur.list.length ? 'The question has no known word.' : '';
      if (msg || off) c.el.setAttribute('aria-label', `${NAME.dim}. ${msg || 'Not searched yet: press Sweep.'}`);
      if (off && !msg) { PG.waitTag(ctx, ['Press Sweep: each dimension adds a point', 'Press Sweep'], w / 2, h / 2, C); return; }
      if (msg) { PG.text(ctx, fitT(ctx, C, [msg, 'Nothing to follow here.'], w - 30, 12), w / 2, h / 2, { C, size: 12, align: 'center', color: C.ink2 }); return; }
      const N = ix.N, X = k => b.l + (b.r - b.l) * (full > 1 ? (k - 1) / (full - 1) : 0.5), Y = r => b.t + (b.b - b.t) * Math.log(r) / Math.log(Math.max(2, N)), upto = run >= 0 ? K : full;
      [1, 2, 3, 5, 10, 20, 50, 100].filter(v => v <= N).forEach(v => { line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], PG.rgba(C.line, 0.7), 1); small(ctx, C, String(v), b.l - 6, Y(v), 'right'); });
      const ty = Y(Math.min(N, g.k) + 0.0); ctx.fillStyle = PG.rgba(C.teal, 0.08); ctx.fillRect(b.l, b.t, b.r - b.l, ty - b.t);
      const st0 = full > 24 ? 5 : full > 12 ? 2 : 1; for (let k = 1; k <= full; k += k === 1 && st0 > 1 ? st0 - 1 : st0) small(ctx, C, String(k), X(k), b.b + 11);
      line(ctx, [[X(K), b.t - 4], [X(K), b.b]], C.ink, 1.6);
      ['dist', 'dot', 'cos'].sort((p, q) => (p === g.sim) - (q === g.sim)).forEach(s => { const [col, dash, sh] = DS[s], on = s === g.sim, p = dim[s].r.slice(0, upto).map((r, i) => [X(i + 1), Y(r)]); ctx.globalAlpha = on ? 1 : 0.5; line(ctx, p, C[col], on ? 2.8 : 1.6, dash); p.forEach(([x, y], i) => { if (on || i % 3 === 0) PG.marker(ctx, x, y, on ? 3.8 : 3, sh, C[col], C.surface, 1); }); ctx.globalAlpha = 1; });
      // a tie: a bar over all the ranks that share the answer's score, any of which could be its rank
      dim[g.sim].tie.slice(0, upto).forEach(([a, z], i) => { if (z > a) line(ctx, [[X(i + 1), Y(a)], [X(i + 1), Y(z)]], PG.rgba(C[DS[g.sim][0]], 0.45), 6); });
      // the other versions of the scenario, in their colors
      if (st.scn === 'dims' && !guessing()) curS().variants.forEach((v, i) => { const k = A.dims(ix, scSet(curS(), i).l), rk = dim[g.sim].r[k - 1]; if (k !== K && k <= upto && rk) { line(ctx, [[X(k), b.t], [X(k), b.b]], C[PG.SCN_COL[i]], 1.6, [5, 4]); PG.marker(ctx, X(k), Y(rk), 6, 0, C[PG.SCN_COL[i]], C.surface, 1.5); const e = X(k) > w * 0.6; PG.text(ctx, v.name, X(k) + (e ? -9 : 9), b.b - 9, { C, size: 11.5, bold: true, align: e ? 'right' : 'left', color: C[PG.SCN_COL[i]], halo: true }); } });
      const r = dim[g.sim].r[K - 1]; if (r) { PG.marker(ctx, X(K), Y(r), 6.5, DS[g.sim][2], C[DS[g.sim][0]], C.ink, 2); PG.text(ctx, `K = ${K}: rank ${r}${cur.tie > 1 ? `, tied with ${cur.tie - 1} others` : ''}`, X(K) + (X(K) > w * 0.6 ? -10 : 10), Y(r) + (Y(r) > b.b - (st.scn === 'dims' ? 40 : 22) ? -14 : 15), { C, size: 12, bold: true, align: X(K) > w * 0.6 ? 'right' : 'left', halo: true }); }
      let lx = w - 10; ['dist', 'dot', 'cos'].forEach(s => { const t = { cos: 'cosine', dot: 'dot', dist: 'distance' }[s], tw = wid(ctx, C, t, 11, s === g.sim); PG.text(ctx, t, lx, 13, { C, size: 11, bold: s === g.sim, align: 'right', color: s === g.sim ? C.ink : C.ink2 }); line(ctx, [[lx - tw - 24, 13], [lx - tw - 5, 13]], C[DS[s][0]], 2.4, DS[s][1]); PG.marker(ctx, lx - tw - 14.5, 13, 3.4, DS[s][2], C[DS[s][0]]); lx -= tw + 36; });
      small(ctx, C, w > 420 ? 'latent dimensions kept, K →' : 'dimensions kept, K →', b.r, h - 8, 'right'); small(ctx, C, w > 420 ? `shaded: inside the top ${g.k}` : `shaded: top ${g.k}`, b.l + 2, h - 8, 'left');
      c.map = { X, full, b };
      c.el.setAttribute('aria-label', `${NAME.dim}: with K = ${K} it ranks ${r} of ${N} by ${SIMS[g.sim].toLowerCase()}. Left and right arrow keys change K.`);
    }
    const MET = [['recall', () => `Recall@${cur.c.k}`], ['mrr', () => 'Mean reciprocal rank (MRR)'], ['ndcg', () => `nDCG@${cur.c.k}`], ['inPrompt', () => 'Answer in the prompt']], gc = (C, j) => (j ? C.purple : C.blue);
    function drawBars() {
      const { c, ctx, w, h, C } = start('bars', [0, 0, 0, 0]), hide = hidden() && st.guess == null, sel = insp.active(), t = 28, rh = (h - t - 6) / 4, l = 32, bw = w - l - 52, rows = []; title(ctx, C, w > 260 ? `Means over ${cur.ma.n} answerable questions` : `Means, ${cur.ma.n} questions`, 10, 14);
      MET.forEach(([k, name], i) => { const y = t + i * rh, bh = Math.max(9, Math.min(17, (rh - 21) / 2)); if (sel && sel.kind === 'm' && sel.id === k) { ctx.fillStyle = PG.rgba(C.ink, 0.07); ctx.fillRect(4, y, w - 8, rh - 2); }
        PG.text(ctx, name(), 10, y + 9, { C, size: 11.5, bold: true });
        [cur.ma[k], cur.mb[k]].forEach((v, j) => { const yy = y + 18 + j * (bh + 2.5), col = gc(C, j); PG.marker(ctx, 19, yy + bh / 2, 4.5, j, col); ctx.fillStyle = PG.rgba(C.slate, 0.1); rbox(ctx, l, yy, bw, bh, 4); ctx.fill(); if (!hide && isFinite(v) && v > 0) { ctx.save(); ctx.fillStyle = PG.rgba(col, j ? 0.35 : 0.6); rbox(ctx, l, yy, bw * v, bh, 4); ctx.fill(); ctx.setLineDash(j ? [4, 2.5] : []); ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.stroke(); ctx.restore(); } PG.text(ctx, hide ? '?' : num(v), w - 10, yy + bh / 2, { C, size: 11.5, bold: true, align: 'right' }); });
        rows.push({ k, y0: y, y1: y + rh }); });
      c.map = { rows };
      c.el.setAttribute('aria-label', `${NAME.bars}: ` + (hide ? 'hidden until you guess.' : MET.map(([k, n]) => `${n()}: A ${num(cur.ma[k])}, B ${num(cur.mb[k])}`).join('; ')) + ' Arrow keys step through them.');
    }
    function drawCurve() {
      const { c, ctx, w, h, C, b } = start('curve', [44, 14, 46, 32]), hide = hidden() && st.guess == null, X = k => b.l + (b.r - b.l) * (k - 1) / (TOPN - 1), Y = v => b.b - (b.b - b.t) * v, sel = insp.active(); c.map = null;
      title(ctx, C, w > 330 ? 'Share of the answers found, and in the prompt' : 'Answers found, and in the prompt', 10, 14);
      [0, 0.25, 0.5, 0.75, 1].forEach(v => { line(ctx, [[b.l, Y(v)], [b.r, Y(v)]], PG.rgba(C.line, 0.7), 1); small(ctx, C, 100 * v + '%', b.l - 6, Y(v), 'right'); }); for (let k = 1; k <= TOPN; k++) small(ctx, C, String(k), X(k), b.b + 11);
      line(ctx, [[34, 31], [58, 31]], C.ink2, 2.2); PG.text(ctx, 'recall@k', 63, 31, { C, size: 11, color: C.ink2 }); line(ctx, [[130, 31], [154, 31]], C.ink2, 2.2, [4, 4]); PG.text(ctx, 'in the prompt', 159, 31, { C, size: 11, color: C.ink2 });
      small(ctx, C, 'chunks kept, k →', b.r, h - 8, 'right');
      if (off) { PG.waitTag(ctx, ['No question asked yet: press Evaluate', 'Press Evaluate'], (b.l + b.r) / 2, (b.t + b.b) / 2, C); return; }
      if (hide || !cur.ma.n) { PG.text(ctx, hide ? 'Shown after your guess.' : 'No question asked yet.', (b.l + b.r) / 2, (b.t + b.b) / 2, { C, size: 12, align: 'center', color: C.ink2 }); return; }
      line(ctx, [[X(cur.c.k), b.t - 5], [X(cur.c.k), b.b]], C.ink, 1.4);
      if (sel && sel.kind === 'kk') { ctx.fillStyle = PG.rgba(C.ink, 0.08); ctx.fillRect(X(sel.id) - 9, b.t, 18, b.b - b.t); }
      [cur.kb, cur.ka].forEach((s, z) => { const j = 1 - z, col = gc(C, j), off = j ? 1.5 : -1.5, p = f => s.map(o => [X(o.k) + off, Y(o[f]) + off]); line(ctx, p('inPrompt'), col, 1.8, [4, 4]); line(ctx, p('recall'), col, 2.5); p('inPrompt').forEach(q => PG.marker(ctx, q[0], q[1], 3.8, j, C.surface, col, 1.6)); p('recall').forEach(q => PG.marker(ctx, q[0], q[1], 3.8, j, col, C.surface, 1)); });
      c.map = { X, b };
      c.el.setAttribute('aria-label', `${NAME.curve}. At k = ${cur.c.k}: recall A ${num(cur.ma.recall)}, B ${num(cur.mb.recall)}; in the prompt A ${num(cur.ma.inPrompt)}, B ${num(cur.mb.inPrompt)}. Arrow keys step through k.`);
    }
    function pick(key, p) {
      const m = cv[key] && cv[key].map; if (!m) return null;
      if (key === 'strip') { const q = p.y > m.t - 4 && p.y < m.b + 14 && m.boxes.find(z => p.x >= z.x0 - 1 && p.x <= z.x1 + 1); return q ? { kind: 'ch', id: q.i } : null; }
      if (key === 'map') { let b = null, d = 16; if (m.q && Math.hypot(m.q.x - p.x, m.q.y - p.y) < 13) return { kind: 'query', id: 'query' }; m.marks.forEach(q => { const e = Math.hypot(q.x - p.x, q.y - p.y); if (e < d) { d = e; b = q; } }); return b && !(hidden() && st.guess == null) ? { kind: 'ch', id: b.i } : null; }
      if (key === 'dim') { if (guessing()) return null; const k = Math.round(1 + (p.x - m.b.l) / Math.max(1, m.b.r - m.b.l) * (m.full - 1)); return k >= 1 && k <= m.full ? { kind: 'k', id: k } : null; }
      if (key === 'bars') { const q = m.rows.find(z => p.y >= z.y0 && p.y < z.y1); return q && !(hidden() && st.guess == null) ? { kind: 'm', id: q.k } : null; }
      if (key === 'curve') { const k = Math.round(1 + (p.x - m.b.l) / (m.b.r - m.b.l) * (TOPN - 1)); return k >= 1 && k <= TOPN ? { kind: 'kk', id: k } : null; }
      return null;
    }

    /* ---------- refresh ---------- */
    function refresh() {
      cancelAnimationFrame(raf); raf = 0; if (dead) return; compute(); scenRoom(); const p = insp && insp.pinned;
      if (p && ((p.kind === 'ch' && p.id >= cur.ix.N) || (p.kind === 'pp' && +p.id > cur.r.pr.items.length))) insp.pin(null);
      syncGroups(); paintRail();
      if (st.p === 'A') { paintQ(); paintPage(); paintList(); paintPrompt(); } else if (st.p === 'B') paintTab(); else paintEv();
      mark(); insp.refresh(); paintDiag();
    }
    function later() { if (!raf) raf = requestAnimationFrame(refresh); }
    function stopRun() { runA.stop(); runB.stop(); runC.stop(); if (!guessing()) rest(); }
    function stopReplay() { clearInterval(replayT); replayT = 0; }
    function stopAll() { stopRun(); clearTimeout(playT); stopReplay(); rest(); }
    function open() { st.rev = -1; st.guess = null; st.gObj = null; st.scored = false; st.pg = null; rest(); syncAll(); buildStage(); refresh(); }
    function leaveQ() { if (st.scored) st.gq[st.p]++; st.scored = false; }
    function setPart(v) { if (v === st.p) return; leaveQ(); stopAll(); insp.pin(null); st.p = v; anew(); matchScen(); open(); save(); }
    function setMix(v) { leaveQ(); stopAll(); insp.pin(null); st.mx = v; modeBar.set(v); open(); save(); }

    /* ---------- Inspector ---------- */
    const card = (kicker, title_, color, bodyT, tex, rows, foot) => ({ kicker, title: title_, color: C0(color), body: bodyT, tex, rows, foot }), wtex = s => `\\text{${String(s).replace(/[^a-z0-9' -]/gi, '')}}`;
    const METEX = { bm25: '\\sum_{t\\in q}\\mathrm{IDF}(t)\\,\\frac{f\\,(k_1+1)}{f+k_1\\left(1-b+b\\,\\frac{|d|}{\\mathrm{avg}}\\right)}', tfidf: '\\cos\\theta=\\frac{\\mathbf q\\cdot\\mathbf x}{\\lVert\\mathbf q\\rVert\\,\\lVert\\mathbf x\\rVert}', lsa: '\\cos\\theta=\\frac{\\mathbf{\\hat q}\\cdot\\mathbf{\\hat x}}{\\lVert\\mathbf{\\hat q}\\rVert\\,\\lVert\\mathbf{\\hat x}\\rVert},\\quad \\mathbf{\\hat x}=\\mathbf xV_K', hybrid: '\\frac1{60+r_{\\mathrm{BM25}}}+\\frac1{60+r_{\\mathrm{LSA}}}' };
    const MTXT = { bm25: 'BM25 (Best Matching 25) adds one term for every question word that the chunk contains. A rare word weighs more, a repeated word adds less each time, and a long chunk is marked down.', tfidf: 'TF-IDF (term frequency times inverse document frequency) turns a chunk into one weight per word, rare words higher, and scales the vector to length 1. The score is the cosine of the angle to the question’s vector.', lsa: 'Latent semantic analysis (LSA) compresses the TF-IDF vectors to K numbers with a singular value decomposition (SVD). Words that occur in the same chunks end up in the same directions, so a chunk can match without sharing a word.', hybrid: 'The hybrid runs BM25 and LSA and adds 1 / (60 + rank) from both lists (reciprocal rank fusion, RRF). It uses ranks because the two scores have different scales.' };
    function idle() {
      if (!cur) return null;
      if (scBar && curS() && st.mx === 'classic' && A.scenarioSet(curS(), 0).p === st.p) return scenCard();
      if (hidden()) return card('Guess first', 'Make a guess', 'teal', 'Pick an answer on the card. The lab then runs with its own settings and explains what happened.');
      if (st.p === 'A') return card('Part A · one question', 'Follow the answer to the prompt', 'teal', `Retrieval-augmented generation (RAG) looks text up first and lets a language model answer from it. The model sees only the prompt, so the green answer sentence must survive four steps: the split, the search, the top k and the token budget. The five buttons under the question show where it stands.<p style="margin-top:.55em">${MTXT[cur.c.r]}</p>`, METEX[cur.c.r], [['Chunks', off ? '–' : cur.ix.N], ['Known words', off ? '–' : cur.ix.vocab.length], ['Tokens used', phase().all ? `${cur.r.pr.used} of ${cur.c.b}` : '–']], 'Token: a piece of a word. The lab estimates 4 tokens for every 3 words. Click any chunk, prompt part or button.');
      if (st.p === 'B') return card('Part B · embedding map', 'Text as points', 'teal', `An embedding turns a text into a list of numbers. Here each chunk gets ${cur.K} of them from latent semantic analysis (LSA). The map shows only the first two, so it is a 2-D shadow: chunks that look close may be far apart in the other dimensions. The ranking uses all ${cur.K}.`, ['X\\approx U_K\\Sigma_KV_K^{\\top}', '\\mathbf{\\hat x}=\\mathbf xV_K,\\qquad \\mathbf{\\hat q}=\\mathbf qV_K'], [['TF-IDF matrix X', `${cur.ix.N} × ${cur.ix.vocab.length}`], [`Share of Σσ² that K = ${cur.K} keeps`, pct(energy(cur.K), 0)], ['Share that the map keeps', pct(energy(2), 0)]], 'TF-IDF: term frequency times inverse document frequency. A real system uses a neural embedding model trained on a huge amount of text. LSA knows only this one.');
      return card('Part C · evaluate', 'Test on marked answers', 'teal', `For 12 questions the sentences that answer them were marked in advance; the 13th has no answer in the handbook. A chunk counts only if it holds a whole answer sentence, and a second copy of the same sentence counts nothing. So overlap cannot raise a score by repeating evidence.`, [`\\mathrm{recall@}k=\\frac{\\text{answer sentences in the top }k}{\\text{all answer sentences}}`, '\\mathrm{RR}=\\frac1{\\text{rank of the first hit}}', '\\mathrm{DCG@}k=\\sum_{i=1}^{k}\\frac{2^{r_i}-1}{\\log_2(i+1)}'], [['Retriever A', SHORT[cur.c.ra]], ['Retriever B', SHORT[cur.c.rb]]], 'DCG: discounted cumulative gain; nDCG divides it by the best possible one. Unanswerable questions give 0/0 and stay out of the means.');
    }
    const energy = K => { const s = A.lsa(cur.ix).S, t = s.reduce((z, v) => z + v * v, 0); return t ? s.slice(0, K).reduce((z, v) => z + v * v, 0) / t : NaN; };
    // the Inspector calls idle() at once, so everything above has to exist first
    compute();
    const insp = PG.inspector(L.insp, { explain, idle, onPin: s => { if (!s && el.pg) paintPage(); mark(); } });
    const quote = c =>`<p class="ra-tx ${NOTEX}">${words(c.p, c.a, c.b)}</p>`;
    // why a chunk has its score, with the numbers of the method
    function why(i, m, K, qs) {
      const ix = cur.ix, l = A.search(ix, qs, { method: m, K }), j = l.findIndex(o => o.i === i), s = j < 0 ? 0 : l[j].s;
      if (m === 'bm25') { const t = A.bm25Terms(ix, qs, i), h = t.filter(x => x.f), len = ix.toks[i].length; if (!h.length) return { t: 'It shares no word with the question, so BM25 does not return it.', tex: null, rows: [] }; const x = h.slice().sort((a, b) => b.s - a.s)[0]; return { t: `It contains ${h.map(y => `<b>${esc(y.w)}</b>`).join(', ')}. The largest term, for “${esc(x.w)}” (in ${x.n} of ${ix.N} chunks):`, tex: [`\\ln\\!\\left(1+\\tfrac{${ix.N}-${x.n}+0.5}{${x.n}+0.5}\\right)\\cdot\\tfrac{${x.f}\\cdot 2.2}{${x.f}+1.2\\,(0.25+0.75\\cdot ${len}/${T(ix.avg, 2)})}=${T(x.s, 2)}`, `${h.map(y => T(y.s, 2)).join('+')}=${T(s, 2)}`], rows: h.map(y => [`${esc(y.w)}: ${y.f}× here, in ${y.n} chunks`, F(y.s, 2)]) }; }
      if (m === 'tfidf') { const q = A.qvec(ix, qs), x = ix.X[i], h = [...ix.at].filter(([, k]) => q[k] * x[k] > 0).map(([w, k]) => [w, q[k], x[k]]); if (!h.length) return { t: 'It shares no word with the question: the two vectors are at a right angle, similarity 0.', tex: null, rows: [] }; return { t: 'Both vectors have length 1, so the cosine is the sum of the products over the shared words.', tex: [`${h.slice(0, 4).map(y => `${T(y[1], 2)}\\cdot ${T(y[2], 2)}`).join('+')}${h.length > 4 ? '+\\cdots' : ''}=${T(s, 3)}`], rows: h.map(y => [esc(y[0]) + ' (question, chunk)', `${F(y[1], 2)}, ${F(y[2], 2)}`]) }; }
      if (m === 'lsa') { const Z = A.vectors(ix, qs, 'lsa', K), x = Z.X[i], nq = Math.hypot(...Z.q), nx = Math.hypot(...x), d = x.reduce((z, v, k) => z + v * Z.q[k], 0); if (nq < 1e-9) return { t: 'The question has no known word: its vector is 0 and matches nothing.', tex: null, rows: [] }; const sh = [...new Set(L0.tokens(qs))].filter(w => ix.toks[i].includes(w)); return { t: sh.length ? `It shares ${sh.map(w => `<b>${esc(w)}</b>`).join(', ')}, and it is compared in ${x.length} latent dimensions.` : `It shares no word with the question. The match comes from words that occur together elsewhere in the text.`, tex: [`\\frac{${T(d, 4)}}{${T(nq, 4)}\\cdot ${T(nx, 4)}}=${T(nx > 1e-9 ? d / nq / nx : 0, 3)}`], rows: [] }; }
      const r = ['bm25', 'lsa'].map(y => A.search(ix, qs, { method: y, K }).findIndex(o => o.i === i) + 1); return { t: `BM25 ${r[0] ? `ranks it ${r[0]}` : 'does not return it'}, LSA ${r[1] ? `ranks it ${r[1]}` : 'does not return it'}.`, tex: [`${r.map(v => (v ? `\\frac1{60+${v}}` : '0')).join('+')}=${T(s, 4)}`], rows: [['BM25 rank', r[0] || '–'], ['LSA rank', r[1] || '–']] };
    }
    function chunkCard(i) {
      const ix = cur.ix, c = ix.chunks[i], ev = evid(i), loc = `Words ${c.a + 1} to ${c.b} of ${pageName(c.p)}`, evT = { whole: 'the whole answer sentence', part: 'only a piece of the answer sentence', none: 'no part of the answer' }[ev];
      if (st.p === 'B') {
        const K = cur.K, p = cur.P[i].slice(0, K), q = cur.f.slice(0, K), sim = cur.c.sim, d = p.reduce((s, v, k) => s + v * q[k], 0), np = Math.hypot(...p), nq = Math.hypot(...q), e2 = p.reduce((s, v, k) => s + (v - q[k]) ** 2, 0), rk = cur.rank;
        if (off) return card('Chunk ' + (i + 1), loc, 'teal', quote(c) + 'It is not compared with the question yet.');
        if (!cur.list.length) return card('Chunk ' + (i + 1), loc, 'teal', quote(c) + 'The question has no known word, so there is nothing to compare.');
        return card(`Chunk ${i + 1} · rank ${rk[sim].get(i) || '–'} by ${SIMS[sim].toLowerCase()}`, esc(cur.C.pages[c.p].t), 'teal', quote(c) + `Compared with the question in ${K === 1 ? '1 dimension' : K + ' dimensions'}:`, [`\\mathbf{\\hat q}\\cdot\\mathbf{\\hat x}=${T(d, 4)}`, `\\lVert\\mathbf{\\hat q}\\rVert=${T(nq, 4)},\\quad \\lVert\\mathbf{\\hat x}\\rVert=${T(np, 4)}`, sim === 'dot' ? `\\text{score}=${T(d, 3)}` : sim === 'dist' ? `\\lVert\\mathbf{\\hat q}-\\mathbf{\\hat x}\\rVert=\\sqrt{${T(nq, 4)}^2+${T(np, 4)}^2-2\\cdot ${T(d, 4)}}=${T(Math.sqrt(e2), 3)}` : `\\cos\\theta=\\frac{${T(d, 4)}}{${T(nq, 4)}\\cdot ${T(np, 4)}}=${T(np > 1e-9 && nq > 1e-9 ? d / np / nq : 0, 3)}`], [['Rank by cosine / dot / distance', ['cos', 'dot', 'dist'].map(k => rk[k].get(i) || '–').join(' / ')], ['Rank on the map', rk.map.get(i) || '–'], ['Map position', `(${F(p[0], 2)}, ${F(cur.P[i][1] || 0, 2)})`]].concat(spans().length ? [['Holds', evT]] : []), 'The three measures can disagree because the latent vectors have different lengths. The dot product rewards long ones; the distance punishes a difference in length.');
      }
      const ph = phase(), j = cur.r.list.findIndex(o => o.i === i), it = cur.r.pr.items.find(x => x.i === i), w = why(i, cur.c.r, cur.c.l, cur.q.q);
      if (!(ph.scored > c.p)) return card('Chunk ' + (i + 1), loc, 'teal', quote(c) + 'It has no score yet.');
      return card(`Chunk ${i + 1} · ${j < 0 ? 'not returned' : 'rank ' + (j + 1)}`, esc(cur.C.pages[c.p].t), 'teal', quote(c) + w.t, w.tex, w.rows.concat([['Score', j < 0 ? '–' : scTxt(cur.r.list[j].s)], ['Place', loc.replace('Words ', 'words ')]], spans().length ? [['Holds', evT]] : [], [['In the prompt', it ? (it.in ? 'yes, as [' + it.n + ']' : 'no, over the budget') : 'no, below the top k']]));
    }
    function chipCard(id) {
      const { r, c, ix, q } = cur, t = r.tr[0], sp = t && t.span, ch = chips().find(x => x[0] === id), col = { ok: 'green', warn: 'gold', bad: 'rose' }[ch[1]] || 'slate', K = 'Check · ' + CHIP[id];
      const L1 = r.tr.map((x, i) => [r.tr.length > 1 ? `Sentence ${i + 1}` : 'Answer sentence', { split: x.whole ? `whole in ${pl(x.whole, 'chunk')}` : `cut into ${pl(x.pieces, 'piece')}`, search: x.rank ? 'rank ' + x.rank : x.part ? `a piece at rank ${x.part}` : 'not returned', top: x.top ? 'inside' : x.part && !x.whole && x.part <= c.k ? 'a piece inside' : 'outside', budget: x.in ? 'in the prompt' : x.partIn && !x.whole ? 'a piece in the prompt' : 'not in the prompt', reader: '' }[id]]);
      if (id === 'split') { const n = sp ? sp.b - sp.a : 0; return card(K, ch[2][0].toUpperCase() + ch[2].slice(1), col, (sp ? `The answer sentence has ${n} words. ` : '') + (c.sp === 'sent' ? 'Whole sentences are packed up to the chunk size. Only a sentence longer than a chunk is cut.' : `A cut every ${c.sz - c.ov} words does not look at sentences.${sp ? (n <= c.sz ? ` An overlap of at least ${n - 1} words guarantees that some chunk holds the whole sentence, wherever the cuts fall. Less may be enough by luck.` : ' It is longer than a chunk, so every cut breaks it.') : ''}`), null, [['Chunk size', `${c.sz} words`], ['Overlap', `${A.clampOv(c.sz, c.ov)} words`]].concat(L1), 'Chunks never cross a page.'); }
      if (id === 'search') return card(K, ch[2][0].toUpperCase() + ch[2].slice(1), col, MTXT[c.r] + (t && t.state === 'missed' ? ' The answer chunk shares no word with the question, so this retriever cannot return it.' : '') + (q.kind === 'none' ? ' A search returns its best matches even when no chunk answers the question.' : ''), METEX[c.r], [['Chunks returned', `${r.list.length} of ${ix.N}`]].concat(L1));
      if (id === 'top') return card(K, `Keep the best ${c.k}`, col, 'Only the first k chunks of the ranking go on. A larger k finds more and costs more tokens.', null, [['k', c.k]].concat(L1));
      if (id === 'budget') return card(K, `${r.pr.used} of ${c.b} tokens`, col, 'The instructions and the question go in first. Then the chunks enter in rank order. The first chunk that does not fit ends the filling; the lab does not try smaller ones after it. So a chunk can be found by the search and still never reach the model.', `${[r.pr.inst, r.pr.ques].concat(r.pr.items.filter(x => x.in).map(x => x.tok)).join('+')}=${r.pr.used}\\le ${c.b}`.replace('\\le', r.pr.used <= c.b ? '\\le' : '>'), [['Chunks that fit', `${r.pr.n} of ${r.pr.items.length}`]].concat(L1), 'Real systems may cut a chunk short, skip it, or summarize it instead.');
      const b = r.ans.best; return card(K, r.ans.found ? 'It quotes one sentence' : 'Not found in the sources', col, `No language model runs here. This stand-in reads only the prompt. It gives every sentence the share of the question’s word weight that the sentence or its page title contains, and quotes the best one from ${pct(A.ANS_MIN)} up.${t && t.in && !r.ans.found ? ' Here the answer is in the prompt in other words. A language model would very likely see it; this word matcher does not.' : ''}${r.ans.found && t && !r.tr.some(x => x.in || x.partIn) ? ' The answer is not in the prompt, so the quote cannot be the answer. A language model in this place should say that the sources do not contain it.' : ''}`, null, b ? [['Best share', pct(b.s)], ['Words in the sentence', b.hit.join(', ') || '–'], ['Words in the title', b.title && b.title.length ? b.title.join(', ') : '–'], ['Source', b.s > 0 ? '[' + b.n + ']' : '–']] : [['Sources in the prompt', 0]], 'It copies text and cannot combine two sources.');
    }
    function partCard(id) {
      const pr = cur.r.pr, f = (n, s) => [`\\left\\lceil \\tfrac43\\cdot ${n}\\right\\rceil=${s}`], n = s => s.split(/\s+/).filter(Boolean).length;
      if (id === 'inst') return card('Prompt · instructions', `${pr.inst} tokens`, 'slate', 'The rules for the model. “Answer only from the sources” and “say so” are what keep a model from filling a gap with a guess.', f(n(A.INSTRUCTION), pr.inst));
      if (id === 'ques') return card('Prompt · question', `${pr.ques} tokens`, 'blue', 'The question goes in unchanged, after the sources. In the bar it stands next to the instructions, because both are always there.', f(n('Question: ' + cur.q.q), pr.ques));
      const x = pr.items[+id - 1]; if (!x) return idle();
      const c = cur.ix.chunks[x.i], left = cur.c.b - (x.in ? x.after - x.tok : x.after);
      return card(`Prompt · source [${x.n}]`, x.in ? `${x.tok} tokens` : 'Left out', x.in ? 'teal' : 'rose', quote(c) + (x.in ? `Rank ${x.n} fits: ${left} tokens were left and it needs ${x.tok}.` : x.tok <= left ? `It would fit in the ${left} tokens left, but a chunk above it did not, and the filling stops there.` : `Rank ${x.n} does not fit: ${left} tokens were left and it needs ${x.tok}.`), f(n(x.line), x.tok), [['Holds', { whole: 'the answer sentence', part: 'a piece of the answer', none: 'no part of the answer' }[evid(x.i)]]], 'The label “[n] title:” counts too.');
    }
    function qCard(i) {
      const q = A.QS[i], k = cur.c.k, a = cur.a[i], b = cur.b[i], g = r => r.m.grades.slice(0, k), dcg = r => A.dcg(r.m.grades, k), id = A.dcg(a.m.ideal, k), two = q.spans.length > 1;
      if (run >= 0 && i >= cur.n) return card('Question ' + (i + 1), esc(q.q), 'teal', 'Not asked yet. Press Step or Evaluate.');
      if (!q.spans.length) return card('Question ' + (i + 1), esc(q.q), 'teal', 'The handbook does not answer this. Both retrievers return chunks anyway, because a search returns the closest thing it has. No chunk is relevant, so recall is 0/0: undefined, and left out of the means. What counts here is that the reader says “not found”.', null, [['Chunks returned A / B', `${a.list.length} / ${b.list.length}`], ['Reader A / B', `${a.ans.found ? 'quotes' : 'not found'} / ${b.ans.found ? 'quotes' : 'not found'}`]]);
      const tx = r => g(r).map((x, j) => [x, j]).filter(x => x[0]).map(([x, j]) => `\\frac{${Math.pow(2, x) - 1}}{\\log_2 ${j + 2}}`).join('+') || '0';
      const cutAll = a.tr.every(t => !t.whole);
      return card('Question ' + (i + 1), esc(q.q), 'teal', `Answer: ${q.spans.map(([p, j]) => `<span class="ra-ans"><u>${esc(A.PAGES[p].s[j])}</u></span>`).join(' ')} ` + (cutAll ? '<br>No chunk holds the sentence whole: the split cut it. Every score is 0, whatever the retriever does.' : two ? '<br>Two sentences are needed, from two pages.' : ''), cutAll ? null : [`\\text{A: } \\mathrm{nDCG@}${k}=\\frac{${tx(a)}}{${T(id, 3)}}=${T(a.m.ndcg, 3)}`, `\\text{B: } \\mathrm{nDCG@}${k}=\\frac{${tx(b)}}{${T(id, 3)}}=${T(b.m.ndcg, 3)}`], [['Rank A / B', [a, b].map(r => r.tr.map(t => t.rank || '–').join(', ')).join(' / ')], [`Recall@${k} A / B`, `${num(a.m.recall)} / ${num(b.m.recall)}`], ['Reciprocal rank A / B', `${num(a.m.rr)} / ${num(b.m.rr)}`], ['In the prompt A / B', `${num(a.inPrompt)} / ${num(b.inPrompt)}`]], 'The reciprocal rank uses the first chunk that holds an answer sentence, over the whole returned list.');
    }
    function mCard(k) {
      const c = cur.c, nm = MET.find(m => m[0] === k)[1](), v = r => (k === 'inPrompt' ? r.inPrompt : k === 'mrr' ? r.m.rr : r.m[k]), l = r => r.slice(0, cur.n).filter(x => x.spans.length).map(v), sum = r => T(l(r).reduce((s, x) => s + x, 0), 2), n = cur.ma.n;
      if (!n) return card('Mean score', nm, 'teal', 'No question has been asked yet.');
      return card('Mean score', nm, 'teal', { recall: `The share of the answer sentences that the top ${c.k} chunks hold whole. If it is not retrieved, no model can use it.`, mrr: 'One over the rank of the first chunk with an answer sentence, 0 if none is returned. It rewards a good chunk at the very top.', ndcg: `Normalized discounted cumulative gain. A chunk’s grade r is the number of new answer sentences it holds. A hit at rank i counts (2ʳ − 1) / log₂(i + 1), and the sum is divided by the best possible one.`, inPrompt: 'The share of answer sentences that really stand in the prompt. It can be lower than the recall, never higher: the budget comes after the search.' }[k], [`\\text{A: } \\frac{${sum(cur.a)}}{${n}}=${T(cur.ma[k], 3)}`, `\\text{B: } \\frac{${sum(cur.b)}}{${n}}=${T(cur.mb[k], 3)}`], [['Retriever A', A.METHODS[c.ra]], ['Retriever B', A.METHODS[c.rb]]], `With ${n} questions, one question moves a mean by up to ${pct(1 / n, 0)}. Do not read much into small gaps.`);
    }
    function explain(s) {
      if (!cur) return null; if (s.kind === 'box') return boxCard(s.id);
      if (hidden()) return idle();
      if (s.kind === 'ch') return cur.ix.chunks[s.id] && st.p !== 'C' ? chunkCard(s.id) : idle();
      if (s.kind === 'chip' && st.p === 'A') return passed(phase())[s.id] ? chipCard(s.id) : card('Check · ' + CHIP[s.id], 'Not there yet', 'slate', 'Press Walk or Step to bring the text this far.');
      if (s.kind === 'pp' && st.p === 'A') return partCard(String(s.id));
      if (s.kind === 'query' && st.p === 'B') { const kn = A.known(cur.ix, cur.q.q); return card('The question as a point', esc(cur.q.q), 'gold', `Its known words get TF-IDF weights, with the vocabulary and the weights learned from the chunks. Then the same matrix V that made the chunk coordinates folds it into the space.${kn.unknown.length ? ` Not in the text, so dropped: ${kn.unknown.map(esc).join(', ')}.` : ''}`, `\\mathbf{\\hat q}=\\mathbf qV_K,\\quad \\lVert\\mathbf{\\hat q}\\rVert=${T(Math.hypot(...cur.f.slice(0, cur.K)), 3)}`, [['Known words', kn.known.map(esc).join(', ') || '–'], ['Map position', `(${F(cur.f[0] || 0, 2)}, ${F(cur.f[1] || 0, 2)})`]], 'Dividing only the question by the singular values would put it in another coordinate system than the chunks.'); }
      if (s.kind === 'k' && st.p === 'B') { const k = Math.min(s.id, cur.full), d = cur.dim; return card('Latent dimensions', `K = ${k}`, 'teal', d.cos.level === 'none' ? 'No answer sentence is marked, so there is no rank to follow.' : `With few dimensions different topics fall on top of each other. With all ${A.lsa(cur.ix).rank} of them LSA is plain TF-IDF again: only shared words count.`, `\\frac{\\sum_{j\\le ${k}}\\sigma_j^2}{\\sum_j\\sigma_j^2}=${T(energy(k), 3)},\\quad \\sigma_{${k}}=${T(A.lsa(cur.ix).S[k - 1] || 0, 3)}`, d.cos.level === 'none' ? [] : [['Rank by cosine', d.cos.r[k - 1] || '–'], ['Rank by dot product', d.dot.r[k - 1] || '–'], ['Rank by distance', d.dist.r[k - 1] || '–']], 'σ are the singular values. Equal scores keep the order of the text, so a rank inside a tie means little. Click the plot or use the arrow keys to set K.'); }
      if (s.kind === 'q' && st.p === 'C') return qCard(+s.id);
      if (s.kind === 'm' && st.p === 'C') return mCard(s.id);
      if (s.kind === 'kk' && st.p === 'C') { const a = cur.ka[s.id - 1], b = cur.kb[s.id - 1]; return card('Chunks kept', `k = ${s.id}`, 'teal', `Recall@k can only rise with k. The share in the prompt rises with it until the budget of ${cur.c.b} tokens is full; then more chunks are found and not one more is read.`, null, [['Recall A / B', `${num(a.recall)} / ${num(b.recall)}`], ['In the prompt A / B', `${num(a.inPrompt)} / ${num(b.inPrompt)}`]]); }
      return idle();
    }

    /* ---------- Inside the math ---------- */
    const ORD = { A: ['text', 'chunks', 'index', 'question', 'score', 'top', 'prompt', 'reader'], B: ['X', 'svd', 'q', 'cx', 'cq', 'map', 'sim', 'rank'], C: ['q', 'ra', 'rb', 'grade', 'metric', 'budget', 'mean'] };
    const order = () => ORD[st.p];
    function paintDiag() {
      if (!diag) return; if (guessing()) { paintGuess(); return; }
      const ord = order(), sel = insp.pinned && insp.pinned.kind === 'box' ? 'rg' + insp.pinned.id : null, D = PG.dg({ sel, dim: new Set(st.rev >= 0 ? ord.slice(st.rev + 1) : []), prefix: 'rg' }), lit = id => st.rev < 0 || ord.indexOf(id) <= st.rev, e = (x1, y1, x2, y2, to) => D.edge(x1, y1, x2, y2, lit(to)), c = cur.c, ix = cur.ix;
      let s = '', label, note; const H = 48, y1 = 12, y2 = 96, m = 24;
      if (st.p === 'A') {
        const r = cur.r, wd = 96, x = i => 2 + i * 108.4;
        s = e(98, y1 + m, x(1), y1 + m, 'chunks') + e(x(1) + wd, y1 + m, x(2), y1 + m, 'index') + e(x(2) + wd, y1 + m, x(3), y1 + m, 'score') + e(x(2) + wd, y2 + m, x(3) + 14, y1 + H, 'score') + e(x(3) + wd, y1 + m, x(4), y1 + m, 'top') + e(x(4) + wd, y1 + m, x(5), y1 + m, 'prompt') + e(x(5) + 48, y1 + H, x(5) + 48, y2, 'reader') + e(x(2) + wd, y2 + m, x(5) + 16, y1 + H, 'prompt')
          + D.node('text', x(0), y1, wd, H, 'slate', 'text', `${cur.C.n} words`) + D.node('chunks', x(1), y1, wd, H, 'blue', 'chunks', `${ix.N} × ≤ ${c.sz}`) + D.node('index', x(2), y1, wd, H, 'purple', 'index', `${ix.vocab.length} words`) + D.node('question', x(2), y2, wd, H, 'gold', 'question', pl(cur.qset.size, 'word')) + D.node('score', x(3), y1, wd, H, 'teal', 'score', SHORT[c.r]) + D.node('top', x(4), y1, wd, H, 'teal', 'top k', `k = ${c.k}`) + D.node('prompt', x(5), y1, wd, H, 'orange', 'prompt', `${r.pr.used} / ${c.b}`) + D.node('reader', x(5), y2, wd, H, 'green', 'reader', r.ans.found ? `quotes [${r.ans.best.n}]` : 'not found');
        label = 'From the text to the prompt'; note = 'The question enters twice: once as search words, once in the prompt itself.';
      } else if (st.p === 'B') {
        const K = cur.K, V = ix.vocab.length, t = cur.list[0];
        s = e(110, y1 + m, 130, y1 + m, 'svd') + e(228, y1 + m, 250, y1 + m, 'cx') + e(110, y2 + m, 250, y2 + m, 'cq') + e(180, y1 + H, 256, y2 + 10, 'cq') + e(366, y1 + m, 404, y1 + m, 'sim') + e(366, y2 + m, 404, y1 + 38, 'sim') + e(514, y1 + m, 532, y1 + m, 'rank') + e(366, y2 + m, 404, y2 + m, 'map') + e(366, y1 + m, 404, y2 + 10, 'map')
          + D.node('X', 2, y1, 108, H, 'slate', 'TF-IDF rows X', `${ix.N} × ${V}`) + D.node('svd', 130, y1, 98, H, 'purple', 'SVD: keep V', `${V} × ${K}`) + D.node('q', 2, y2, 108, H, 'gold', 'question q', `1 × ${V}`) + D.node('cx', 250, y1, 116, H, 'blue', 'chunks X·V', `${ix.N} × ${K}`) + D.node('cq', 250, y2, 116, H, 'gold', 'question q·V', `1 × ${K}`) + D.node('sim', 404, y1, 110, H, 'teal', SIMS[c.sim].toLowerCase(), t ? 'best ' + F(t.s, 2) : 'nothing') + D.node('rank', 532, y1, 106, H, 'teal', 'ranking', t ? `#1: chunk ${t.i + 1}` : '–') + D.node('map', 404, y2, 110, H, 'slate', '2-D map', 'columns 1, 2');
        label = 'From word weights to latent vectors'; note = 'V comes from the chunks only. The same V maps the chunks and the question, so both live in one space.';
      } else {
        const i = ids.indexOf(st.cq), a = cur.a[i], b = cur.b[i], q = A.QS[i], rk = r => (q.spans.length ? r.tr.map(t => t.rank || '–').join(', ') : '–'), nn = f => `${num(f(a))} | ${num(f(b))}`;
        s = e(102, 78, 124, y1 + m, 'ra') + e(102, 78, 124, y2 + m, 'rb') + e(230, y1 + m, 252, 54 + m, 'grade') + e(230, y2 + m, 252, 54 + m, 'grade') + e(356, 54 + m, 378, y1 + m, 'metric') + e(356, 54 + m, 378, y2 + m, 'budget') + e(506, y1 + m, 528, 54 + m, 'mean') + e(506, y2 + m, 528, 54 + m, 'mean')
          + D.node('q', 2, 54, 100, H, 'gold', 'question', `${i + 1} of ${NQ}`) + D.node('ra', 124, y1, 106, H, 'blue', 'A · ' + SHORT[c.ra], 'rank ' + rk(a)) + D.node('rb', 124, y2, 106, H, 'purple', 'B · ' + SHORT[c.rb], 'rank ' + rk(b)) + D.node('grade', 252, 54, 104, H, 'green', 'grades r', 'new evidence') + D.node('metric', 378, y1, 128, H, 'teal', `nDCG@${c.k}`, nn(r => r.m.ndcg)) + D.node('budget', 378, y2, 128, H, 'orange', 'in the prompt', nn(r => r.inPrompt)) + D.node('mean', 528, 54, 110, H, 'slate', 'mean', `over ${cur.ma.n}`);
        label = 'How one question is scored'; note = `Question ${i + 1}: “${esc(q.q)}” Click another row of the table below to see its numbers here. A | B.`;
      }
      const rv = st.rev >= 0 ? `Step ${st.rev + 1} of ${ord.length}` : 'Click a box, or Replay to go through it in order.';
      setH(diag, `<div class="ra-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶&#xFE0E;</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous box">‹</button><button type="button" class="btn" data-act="next" aria-label="Next box">›</button><span>${rv}</span></div>` + D.svg(150, s, label) + `<p class="pg-note ra-n2">${note}</p>`);
    }
    function onPanelBtn(e) {
      const btn = e.target.closest('[data-act]'); if (!btn) return; e.stopPropagation(); const ord = order(), a = btn.dataset.act;
      if (a === 'replay') {
        if (replayT) { stopReplay(); paintDiag(); return; }
        if (PG.reduced()) { st.rev = ord.length - 1; showRev(); return; }
        st.rev = 0; replayT = setInterval(() => { if (dead || st.rev >= ord.length - 1) { stopReplay(); paintDiag(); return; } st.rev++; showRev(); }, 2200); showRev(); return;
      }
      stopReplay(); st.rev = Math.max(0, Math.min(ord.length - 1, st.rev < 0 ? (a === 'next' ? 0 : ord.length - 1) : st.rev + (a === 'next' ? 1 : -1))); showRev();
    }
    function showRev() { insp.pin({ kind: 'box', id: order()[st.rev] }); paintDiag(); }
    function onBox(id) { if (!id.startsWith('rg')) return; stopReplay(); st.rev = -1; insp.toggle({ kind: 'box', id: id.slice(2) }); paintDiag(); }
    function boxCard(id) {
      const c = cur.c, ix = cur.ix;
      if (st.p === 'A') {
        const r = cur.r, top = r.list[0];
        if (id === 'text') return card('Input', own() ? 'Your text' : 'The handbook', 'slate', own() ? 'The text you pasted, cut at blank lines into parts.' : 'A made-up makerspace handbook, a longer version of the one in Section 13.4.', null, [[own() ? 'Parts' : 'Pages', cur.C.pages.length], ['Words', cur.C.n]]);
        if (id === 'chunks') return card('Step 1 · split', 'Cut the text into chunks', 'blue', c.sp === 'fixed' ? 'A new chunk starts every size minus overlap words, and at every page.' : 'Whole sentences are packed until the next one would pass the size.', c.sp === 'fixed' ? `\\text{step}=${c.sz}-${A.clampOv(c.sz, c.ov)}=${c.sz - A.clampOv(c.sz, c.ov)}\\text{ words}` : null, [['Chunks', ix.N], ['Mean length', F(ix.chunks.reduce((s, x) => s + x.b - x.a, 0) / Math.max(1, ix.N), 1) + ' words']]);
        if (id === 'index') { const w = [...cur.qset].filter(x => ix.at.has(x)).sort((a, b) => ix.df[ix.at.get(a)] - ix.df[ix.at.get(b)]); return card('Step 2 · vectorize', 'Count words, weigh rare ones', 'purple', 'Every chunk becomes a vector with one entry per word of the text. The inverse document frequency (IDF) makes a word that few chunks contain count more. This is done once, before any question.', w.length ? [`\\mathrm{IDF}(${wtex(w[0])})=\\ln\\!\\left(1+\\tfrac{${ix.N}-${ix.df[ix.at.get(w[0])]}+0.5}{${ix.df[ix.at.get(w[0])]}+0.5}\\right)=${T(A.bidf(ix.N, ix.df[ix.at.get(w[0])]), 2)}`] : null, w.slice(0, 5).map(x => [`${esc(x)}: in ${pl(ix.df[ix.at.get(x)], 'chunk')}`, F(A.bidf(ix.N, ix.df[ix.at.get(x)]), 2)]), 'This is the IDF of BM25. TF-IDF uses a slightly different one.'); }
        if (id === 'question') { const kn = A.known(ix, cur.q.q); return card('Input', 'The question', 'gold', `${esc(cur.q.q)}<br>Common words are dropped, the rest are the search words.`, null, [['Search words', kn.known.map(esc).join(', ') || '–'], ['Not in the text', kn.unknown.map(esc).join(', ') || '–']]); }
        if (id === 'score') { if (!top) return card('Step 3 · score', A.METHODS[c.r], 'teal', 'No chunk matches this question.', METEX[c.r]); const w = why(top.i, c.r, c.l, cur.q.q); return card('Step 3 · score', A.METHODS[c.r], 'teal', `The best chunk is ${top.i + 1}, from “${esc(cur.C.pages[ix.chunks[top.i].p].t)}”. ` + w.t, [METEX[c.r]].concat(w.tex || []), [['Chunks with a score', `${r.list.length} of ${ix.N}`]]); }
        return id === 'top' ? chipCard('top') : id === 'prompt' ? chipCard('budget') : chipCard('reader');
      }
      if (st.p === 'B') {
        const K = cur.K, S = A.lsa(ix).S, V = A.lsa(ix).V, tw = j => { const v = V[j]; if (!v) return '–'; return ix.vocab.map((w, k) => [w, v[k]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 5).map(x => (x[1] < 0 ? '−' : '') + esc(x[0])).join(', '); }, z = cur.f.slice(0, K), vecT = v => `(${v.slice(0, 3).map(x => T(x, 2)).join(',\\ ')}${v.length > 3 ? ',\\ \\dots' : ''})`;
        if (id === 'X') return card('Input', 'The TF-IDF matrix', 'slate', 'One row per chunk, one column per word. A weight is the word’s count times its inverse document frequency, and every row is scaled to length 1. Almost all entries are 0.', '\\mathrm{idf}(t)=\\ln\\frac{1+N}{1+n_t}+1', [['Rows (chunks)', ix.N], ['Columns (words)', ix.vocab.length], ['Entries that are not 0', pct(ix.X.reduce((s, r) => s + r.reduce((u, v) => u + (v ? 1 : 0), 0), 0) / Math.max(1, ix.N * ix.vocab.length), 1)]]);
        if (id === 'svd') return card('Learn', 'Singular value decomposition', 'purple', `The columns of V are directions in word space. The first K = ${K} of them keep as much of X as any K directions can. Each one mixes words that occur together.`, [`X\\approx U_KΣ_KV_K^{\\top}`.replace('Σ', '\\Sigma'), `\\sigma=${vecT(S)}`], [['Largest words, direction 1', tw(0)], ['Direction 2', tw(1)], ['Direction 3', tw(2)]], 'A minus sign: the word points the other way. The sign of a whole direction is arbitrary; the lab makes the largest entry positive.');
        if (id === 'cx') { const t = cur.list[0]; return card('Project', 'Coordinates of the chunks', 'blue', 'Multiply every row by V. The result equals UΣ, so directions with a large singular value spread the chunks more.', [`XV_K=U_K\\Sigma_K`].concat(t ? [`\\text{chunk ${t.i + 1}: }${vecT(cur.P[t.i].slice(0, K))}`] : []), [['Numbers per chunk', K]]); }
        if (id === 'q') return card('Input', 'The question', 'gold', esc(cur.q.q) + '<br>It gets a TF-IDF vector over the same words, with the same weights.', null, [['Known words', A.known(ix, cur.q.q).known.map(esc).join(', ') || '–']]);
        if (id === 'cq') return card('Project', 'Fold the question in', 'gold', 'The question was not part of the decomposition. The same V gives it coordinates that can be compared with the chunks’.', cur.list.length ? `\\mathbf qV_K=${vecT(z)}` : null, [['Length', F(Math.hypot(...z), 3)]], 'No division by Σ: that would put only the question in another coordinate system.');
        if (id === 'sim' || id === 'rank') { const t = cur.list[0]; return t ? chunkCard(t.i) : card('Compare', 'Nothing to compare', 'teal', 'The question has no known word, so its vector is 0.'); }
        const o = cur.mapList.slice(0, 5).filter(x => cur.list.slice(0, 5).some(y => y.i === x.i)).length; return card('Side view', 'The map is a shadow', 'slate', 'The map uses the first two columns only. It is good for a look, not for a search.', null, [['Kept by 2 dimensions', pct(energy(2))], [`Kept by ${K}`, pct(energy(K))], ['Map’s five closest that are in the real top five', cur.list.length ? o : '–']]);
      }
      const i = ids.indexOf(st.cq), a = cur.a[i], b = cur.b[i], q = A.QS[i];
      if (id === 'q') return card('Input', 'One test question', 'gold', `${esc(q.q)}<br>${q.spans.length ? 'The answer, marked in advance: ' + q.spans.map(([p, j]) => `“${esc(A.PAGES[p].s[j])}”`).join(' and ') : 'The handbook has no answer.'}`);
      if (id === 'ra' || id === 'rb') { const r = id === 'ra' ? a : b, m = id === 'ra' ? c.ra : c.rb; return card(`Retriever ${id === 'ra' ? 'A' : 'B'}`, A.METHODS[m], id === 'ra' ? 'blue' : 'purple', MTXT[m], METEX[m], r.tr.map((t, j) => [r.tr.length > 1 ? `Sentence ${j + 1}` : 'Answer sentence', t.rank ? 'rank ' + t.rank : t.whole ? 'not returned' : 'cut by the split'])); }
      if (id === 'grade') return card('Grade', 'New evidence only', 'green', `Go down the ranking. A chunk’s grade r is the number of answer sentences it holds whole that no chunk above it held. With overlap the same sentence can stand in two chunks; the second copy gets 0.`, null, [[`Grades A, first ${c.k}`, a.m.grades.slice(0, c.k).join(' ') || '–'], [`Grades B, first ${c.k}`, b.m.grades.slice(0, c.k).join(' ') || '–']]);
      if (id === 'metric') return qCard(i);
      if (id === 'budget') return card('After the search', 'Is it in the prompt?', 'orange', `The top ${c.k} chunks fill a prompt of ${c.b} tokens in rank order. An answer sentence counts if a chunk that fits holds it whole.`, null, [['Tokens used A / B', `${a.pr.used} / ${b.pr.used}`], ['Chunks that fit A / B', `${a.pr.n} / ${b.pr.n}`], ['In the prompt A / B', `${num(a.inPrompt)} / ${num(b.inPrompt)}`]]);
      return mCard('ndcg');
    }

    /* ---------- Guess first ---------- */
    // every answer is read from the result the lab computes with the card's own settings (set)
    function guessQ() {
      const n = st.gq[st.p] % { A: 3, B: 2, C: 2 }[st.p], base = { sp: 'fixed', sz: 32, ov: 0, r: 'bm25', k: 4, b: 220, l: 10, sim: 'cos' }, S = o => Object.assign({}, base, o);
      if (st.p === 'A') return [
        { set: S({ q: 'banned' }), q: 'The page says “PVC and vinyl are banned because they release chlorine gas when cut.” It is split every 32 words, with no overlap, and the cut falls right after “PVC”. The question: which materials are banned from the laser cutter? What will the reader quote from the prompt?', opts: [['all', 'The whole sentence', 'green'], ['half', 'A piece without PVC', 'gold'], ['none', 'Not found', 'rose']], ans: () => (!cur.r.ans.found ? 'none' : /PVC/.test(cur.r.ans.best.text) ? 'all' : 'half'), why: () => `The prompt holds “${esc(cur.r.ans.best.text)}” The chunk with “PVC” shares no search word with the question, so it is not returned. The result sounds complete, and it is wrong by omission.` },
        { set: S({ q: 'stick' }), q: 'Question: “Why won’t my model stay attached during printing?” The handbook answers: “If a print does not stick to the bed, clean the build plate …” BM25 searches by words. Where does it rank the chunk with that sentence?', opts: [['one', 'First', 'green'], ['top', 'Second to fourth', 'gold'], ['no', 'It does not return it', 'rose']], ans: () => { const r = cur.r.tr[0].rank; return r === 1 ? 'one' : r > 0 && r <= 4 ? 'top' : 'no'; }, why: () => { const l = A.search(cur.ix, cur.q.q, { method: 'lsa', K: 10 }).findIndex(o => evid(o.i) === 'whole') + 1; return `The two sentences share no search word: “printing” is not “print”. LSA, which learned from this text that such words go together, ranks the same chunk ${l === 1 ? 'first' : l}.`; } },
        { set: S({ q: 'dog', r: 'lsa' }), q: 'Question: “Can I bring my dog to the makerspace?” The handbook says nothing about animals. LSA is the retriever, k = 4. How many chunks go to the top k?', opts: [['0', 'None', 'green'], ['some', 'One to three', 'gold'], ['4', 'Four', 'rose']], ans: () => (cur.r.pr.items.length === 0 ? '0' : cur.r.pr.items.length < 4 ? 'some' : '4'), why: () => `One known word, “${esc(A.known(cur.ix, cur.q.q).known.join('”, “'))}”, is enough: a vector search then ranks every chunk and has a top four, here with “${esc(cur.C.pages[cur.ix.chunks[cur.r.list[0].i].p].t)}” first. Only the instruction “if they do not contain the answer, say so” can stop a made-up reply.` }
      ][n];
      if (st.p === 'B') return [
        { set: S({ q: 'stick' }), q: 'The map shows the chunks on 2 latent dimensions. The search uses 10. Take the five chunks closest to the question on the map (by angle). How many of them are in the real top five?', opts: [['5', 'All five', 'green'], ['34', 'Three or four', 'gold'], ['02', 'Two or fewer', 'rose']], ans: () => { const o = both(); return o === 5 ? '5' : o >= 3 ? '34' : '02'; }, why: () => `${both()} of 5. Two dimensions keep ${pct(energy(2))} of the matrix, ten keep ${pct(energy(10))}. Compare the first column of the table with the column “map”.` },
        { set: S({ q: 'stick', l: KMAX }), q: 'The question and its answer share no word. With 10 latent dimensions LSA still ranks the answer chunk first, with a cosine of 0.87. Now keep every dimension. What happens to that cosine?', opts: [['up', 'It grows', 'green'], ['down', 'It shrinks a little', 'gold'], ['zero', 'It becomes 0', 'rose']], ans: () => (Math.abs(cur.ansS) < 1e-6 ? 'zero' : cur.ansS > 0.88 ? 'up' : 'down'), why: () => `With all ${cur.K} dimensions LSA is plain TF-IDF again: no shared word, so the cosine is ${F(Math.abs(cur.ansS) < 1e-9 ? 0 : Math.abs(cur.ansS), 2)}, tied with ${cur.tie - 1} other chunks. The compression makes the match, by merging words that occur together.` }
      ][n];
      return [
        { set: S({ sz: 52, k: 5, ra: 'tfidf', rb: 'bm25' }), q: 'Chunks of 52 words, k = 5, a budget of 220 tokens. Retriever A finds the right chunks in its top 5 for every one of the 12 answerable questions: recall@5 is 100%. Can the prompt still miss an answer?', opts: [['no', 'No, it was found', 'green'], ['yes', 'Yes', 'rose']], ans: () => (cur.ma.recall > 1 - 1e-9 && cur.ma.inPrompt < 1 - 1e-9 ? 'yes' : 'no'), why: () => `Recall@5 of A is ${pct(cur.ma.recall)}, but only ${pct(cur.ma.inPrompt)} of the answer sentences are in the prompt. For some questions the token budget is full before the answer’s rank, and what does not fit is never read.` },
        { set: S({ sp: 'sent', ra: 'bm25', rb: 'hybrid' }), q: 'With chunks cut every 32 words, BM25 reaches a recall@4 of 50% on these questions. Keep the size and the retriever, but cut only at sentence ends. What is recall@4 of A now?', opts: [['same', '45% to 60%', 'green'], ['mid', '61% to 80%', 'gold'], ['hi', 'Over 80%', 'rose']], ans: () => (cur.ma.recall > 0.8 ? 'hi' : cur.ma.recall > 0.605 ? 'mid' : 'same'), why: () => `${pct(cur.ma.recall)}. Nothing about the search changed. The fixed cuts had broken answer sentences, and a broken sentence cannot be found whole by any retriever.` }
      ][n];
    }
    const both = () => cur.mapList.slice(0, 5).filter(x => cur.list.slice(0, 5).some(y => y.i === x.i)).length;
    function paintGuess() {
      if (!diag || !guessing()) return; const g = st.gObj || guessQ(), done = st.guess != null && st.scored; let v = 'Pick an answer. Then the lab runs.';
      if (done) { const a = st.answer, ok = a === st.guess; v = `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b> The answer: ${esc(g.opts.find(o => o[0] === a)[1])}. ${st.why} <button type="button" class="btn" data-act2="next">Next question</button>`; } else if (st.guess != null) v = 'Running…';
      const html = `<div class="ra-guess">${PG.guessCard({ question: esc(g.q), options: g.opts, score: st.score[st.p] })}<div class="ra-verdict" aria-live="polite">${v}</div></div>`;
      if (diag._h === html) return; setH(diag, html);
      diag.querySelectorAll('[data-guess]').forEach(b => { if (st.guess != null) { b.disabled = true; if (b.dataset.guess === st.guess) b.setAttribute('aria-pressed', 'true'); } b.onclick = () => { if (st.guess != null) return; st.guess = b.dataset.guess; st.gObj = g; st.scored = false; run = 0; refresh(); playT = setTimeout(() => runners[st.p].play(), 50); }; });
      const nx = diag.querySelector('[data-act2]'); if (nx) nx.onclick = () => { leaveQ(); insp.pin(null); open(); const b0 = diag.querySelector('[data-guess]'); if (b0) b0.focus({ preventScroll: true }); };
    }
    function guessNudge() { const v = diag && diag.querySelector('.ra-verdict'); if (v) { v.innerHTML = '<b class="no">Guess first:</b> pick an answer above, and the run starts.'; diag._h = ''; } }
    function reveal() { if (!guessing() || st.guess == null || st.scored) return; st.answer = st.gObj.ans(); st.why = st.gObj.why(); st.scored = true; const s = st.score[st.p]; s[1]++; if (st.answer === st.guess) s[0]++; refresh(); }

    /* ---------- link and start ---------- */
    // with a scenario, the link holds what differs from it; the question 'own' and a pasted text are never written
    function save() {
      matchScen(); const s = curS(), B = s ? scPage(s, Math.max(0, st.sv)) : DEF, o = s ? { sn: s.key, sv: (s.variants[st.sv] || s.variants[0]).key } : {};
      Object.keys(DEF).forEach(k => { o[k] = st[k] === B[k] || st[k] === 'own' ? null : st[k]; }); api.save(o); paintScen();
    }

    /* ---------- scenarios (settings, claims and results: rag-algo.js) ---------- */
    function curS() { return st.scn ? A.scenario(st.scn) : null; }
    const setNow = () => ({ p: st.p, q: st.p === 'A' ? st.qa : st.qb, sp: st.sp, sz: st.sz, ov: st.ov, r: st.r, k: st.k, b: st.b, l: st.l, sim: st.sim, ra: st.ra, rb: st.rb });
    // which version do the settings match now? Another question, or a text of the reader's own, ends the scenario
    function matchScen() {
      const s = curS(); if (!s) return; const n = setNow(), O = s.variants.map((_, i) => A.scenarioSet(s, i)), end = () => { st.scn = null; st.sv = -1; };
      if (own() || (n.p === O[0].p && n.p !== 'C' && !O.some(o => o.q === n.q))) return end();
      const same = (o, k) => (k === 'l' ? (o.p === 'A' && o.r !== 'lsa' && o.r !== 'hybrid') || A.dims(index(cfgOf(o)), o.l) === A.dims(index(cfgOf(o)), n.l) : o[k] === n[k]), ok = o => o.p === n.p && (n.p === 'C' || o.q === n.q) && s.keys.every(k => same(o, k));
      if (st.sv < 0 || !ok(O[st.sv])) st.sv = O.findIndex(ok);
    }
    const cfgOf = o => ({ sp: o.sp, sz: o.sz, ov: o.ov });
    // version i with what it does not compare as the reader has it now
    const scSet = (s, i) => { const o = A.scenarioSet(s, i), n = setNow(); if (n.p === o.p) Object.keys(n).forEach(k => { if (k !== 'p' && k !== 'q' && !s.keys.includes(k)) o[k] = n[k]; }); return o; };
    function scResult(s, i) { const o = scSet(s, i), key = JSON.stringify(o); if (!scRes.has(key)) { if (scRes.size > 40) scRes.clear(); const x = A.scenarioResult(o); x.c = x.o; if (x.r) x.qset = new Set(L0.tokens(x.q.q)); scRes.set(key, x); } return scRes.get(key); }
    function scSmall(s, i) {
      if (wait()) return 'not run yet';
      const x = scResult(s, i), t = x.r && x.r.tr[0];
      return s.res === 'means' ? `${pct(x.ma.inPrompt)} in prompt` : s.res === 'pair' ? `A ${pct(x.ma.recall)}, B ${pct(x.mb.recall)}` : s.res === 'dims' ? (x.tie > 1 ? `tie of ${x.tie}` : `rank ${x.rank}`) : s.res === 'keep' ? `${x.r.tr.filter(y => y.in).length} of ${x.r.tr.length}, ${x.r.pr.used} tok` : s.res === 'score' ? (x.r.list.length ? 'best score ' + F(x.r.list[0].s, 2) : 'no match')
        : { cut: '✕ cut in two', missed: '✕ no match', low: `✕ rank ${t.rank} of ${x.r.list.length}`, budget: '✕ no room', in: `✓ rank ${t.rank} of ${x.r.list.length}` }[t.state];
    }
    function paintScen() { const s = curS(); if (!scBar) return; scBar.paint(); if (s) scBar.results(i => scSmall(s, i)); }
    function applyScen(key, vi) {
      const s = A.scenario(key); if (!s) return; const x = scPage(s, vi), o = A.scenarioSet(s, vi), same = st.scn === key, part = st.p === o.p && !guessing();
      stopAll(); insp.hover(null); insp.pin(null);
      if (guessing()) { leaveQ(); st.mx = 'classic'; modeBar.set('classic'); }                        // a guess has settings of its own
      ['sp', 'sz', 'ov', 'r', 'k', 'b', 'l', 'sim', 'ra', 'rb'].forEach(k => { if (!same || s.keys.includes(k)) st[k] = x[k]; });
      if (o.p === 'A') st.qa = o.q; if (o.p === 'B') st.qb = o.q; if (OWN) { OWN = null; ownMsg = ''; }
      Object.assign(st, { p: o.p, scn: key, sv: vi, pg: null });
      if (!same) anew();
      if (part) { rest(); st.rev = -1; syncAll(); save(); refresh(); } else { open(); save(); insp.refresh(); }
    }
    // the cards are as tall as in the tallest version, so changing the version moves nothing
    function scenRoom() {
      const s = curS(), on = s && !guessing() && A.scenarioSet(s, 0).p === st.p, E = { A: ['q', 'pg', 'list', 'pr'], B: ['qb', 'tab'], C: ['ev'] }[st.p].map(k => el[k]).filter(Boolean);
      if (!on) { if (roomK) { roomK = ''; E.forEach(e => { e.style.minHeight = ''; e._k = ''; e._room = 0; }); } return; }
      const w = L.stage.clientWidth, key = [w, s.key].concat(s.variants.map((_, i) => JSON.stringify(scSet(s, i)))).join('|'); if (!w || key === roomK) return; roomK = key;
      const H = E.map(() => 0), run0 = run, off0 = off; run = -1; off = false; E.forEach(e => { e.style.minHeight = ''; e.style.alignSelf = 'start'; e._room = 0; });
      s.variants.forEach((_, i) => {
        force = scSet(s, i); compute();
        if (st.p === 'A') { paintQ(); el.pg._k = ''; pageRoom(); paintList(); paintPrompt(); } else if (st.p === 'B') paintTab(); else paintEv();
        E.forEach((e, j) => { H[j] = Math.max(H[j], e === el.pg ? parseFloat(e.style.minHeight) : Math.ceil(e.getBoundingClientRect().height)); });
      });
      force = null; run = run0; off = off0; compute(); E.forEach((e, j) => { e.style.alignSelf = ''; e.style.minHeight = H[j] + 'px'; e._room = H[j]; e._k = ''; });
    }
    // the versions side by side, in the Inspector while nothing is selected
    function scenCard() {
      const s = curS(), RS = s.variants.map((_, i) => scResult(s, i)), LAB = { split: 'split', search: 'search', top: 'top k', budget: 'budget', reader: 'reader' };
      const bar = (t, p, col, note, p2) => `<div class="ra-cl"><span>${t}</span><i style="--w:${(100 * Math.max(0, Math.min(1, p))).toFixed(1)}%;--w2:${(100 * Math.max(0, Math.min(1, p2 == null ? p : p2))).toFixed(1)}%;--k:var(--p-${col})"></i><em>${note}</em></div>`, big = Math.max(...RS.filter(x => x.r).map(x => Math.max(x.o.b, x.r.pr.used)));
      const inner = x => {
        if (x.ma) return bar('A ' + SHORT[x.o.ra], x.ma.inPrompt, 'blue', pct(x.ma.inPrompt), x.ma.recall) + bar('B ' + SHORT[x.o.rb], x.mb.inPrompt, 'purple', pct(x.mb.inPrompt), x.mb.recall);
        if (x.list) return bar('its cosine', x.s, 'green', F(Math.abs(x.s) < 1e-9 ? 0 : x.s, 2)) + `<div class="ra-cq">${x.tie > 1 ? `${x.tie} chunks have this cosine: a tie.` : `Rank ${x.rank} of ${x.ix.N}.`}</div>`;
        const T5 = chips(x).map(([id, l, , sg]) => `<span class="ra-ct ${l}"><b>${l === 's' || (id === 'reader' && x.q.kind === 'none') ? '·' : sg}</b>${LAB[id]}</span>`).join(''), pr = x.r.pr, b = x.r.ans.best, at = i => x.q.at.some(z => A.holds(x.ix.chunks[i], z) === 'whole');
        const seg = (t, cls) => `<i class="${cls}" style="width:${(100 * t / big).toFixed(2)}%"></i>`;
        return `<div class="ra-cts">${T5}</div><div class="ra-cm" role="img" aria-label="${pr.used} tokens in the prompt, ${pr.n} chunks">${seg(pr.base, 's')}${pr.items.filter(y => y.in).map(y => seg(y.tok, at(y.i) ? 'a' : '')).join('')}<u style="left:${(100 * x.o.b / big).toFixed(2)}%"></u></div><div class="ra-cq ${NOTEX}">${pr.used} tokens. ${x.r.ans.found ? `Reader: “${esc(b.text)}”` : 'Reader: not found.'}</div>`;
      };
      const foot = RS[0].ma ? 'Solid: the share of the answers that reach the prompt. Striped: found among the best k, but there is no room in the prompt.' : RS[0].list ? 'The bar is the cosine of the answer chunk with the question.' : 'The bar is the prompt: gray for the rules and the question, green for a chunk with an answer, teal for the others. The black line is the budget.';
      return { kicker: 'Scenario · the versions side by side', color: C0(s.color), title: esc(s.name), foot, body: s.variants.map((v, i) => `<div class="ra-cmp${i === st.sv ? ' on' : ''}" style="--c:var(--p-${PG.SCN_COL[i]})"><b>${esc(v.name)}${wait() ? ' · not run yet' : ''}</b>${wait() ? `<div style="visibility:hidden">${inner(RS[i])}</div>` : inner(RS[i])}</div>`).join('') };   // before the run: hidden, so that the card keeps its height
    }
    scBar = PG.scenarios(L.stage.parentNode, {
      list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: applyScen, leave: () => { st.scn = null; st.sv = -1; save(); refresh(); },
      compare: () => '',   // every version is computed at once: there is nothing to wait for
      free: ['Every setting is yours, and you can bring your own document. Or pick a scenario: it sets up a question and the settings for one idea, with three versions to compare. Then press Walk, Sweep or Evaluate.', 'Changing a setting later never breaks anything: click the scenario again to get it back.'],
      changed: 'You changed a setting. Compare with the versions above, or click one to go back to it.'
    });
    open(); save(); insp.refresh();
    const offR = PG.onResize(L.stage, () => { if (roomK && L.stage.offsetParent) { refresh(); return; } if (st.p === 'A' && el.pg && el.pg.offsetParent) paintPage(); drawAll(); }), offT = PG.onTheme(() => { drawAll(); insp.refresh(); });

    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Scenarios.</b> The bar at the top has nine ready-made comparisons. Pick one and press the Run button (Walk, Sweep or Evaluate), then click its versions one after the other. The results stand under their names and side by side in the Inspector. Each scenario has a lesson in the tutorial below.</li>
<li><b>Part A, one question.</b> <i>Walk</i> goes through the pipeline step by step. The five buttons under the question follow the answer sentence: split, search, top k, budget, reader. When Walk is done, change the chunk size and the overlap, then k and the budget, and watch which button changes. <i>Copy</i> takes the exact prompt to your own chatbot.</li>
<li><b>Part B, embedding map.</b> Chunks and question are points. Choose cosine, dot product or distance, and the number of latent dimensions. The map shows two dimensions; the table ranks in all of them. <i>Sweep</i> starts the search and adds dimensions one by one.</li>
<li><b>Part C, evaluate.</b> Two retrievers answer the same 13 questions with the same chunks. <i>Evaluate</i> asks them one after the other.</li>
<li><b>Your text (Parts A and B).</b> Paste a document and type a question. Both stay in this page. The search reads only the letters a to z and digits, so English text works best.</li></ul>
<h2>Things to try</h2>
<ul><li>Part A: press <i>Walk</i>. A cut falls right after “PVC”, so the reader quotes only “and vinyl are banned …”. Raise the overlap to 2 words: the sentence is whole again, at rank 3. Two words are luck; 11 would work wherever the cut falls.</li>
<li>Part A: overlap 0, chunk size 44. The sentence is whole and the search ranks it third, but the budget of 220 tokens is full after two chunks. Raise the budget to 240 and it is in.</li>
<li>Part A: ask why the model does not stay attached. BM25 does not return the answer chunk, because no word is shared. Change the retriever to LSA and press <i>Walk</i> again: it ranks first.</li>
<li>Part A: ask about the dog. Every retriever fills the prompt with something. The reader says “not found in the sources”.</li>
<li>Part B: press <i>Sweep</i>. With one dimension every chunk has the same cosine, 1, so the ranking is one big tie. With 9 to 11 dimensions the answer is first. With all 28 its cosine is 0.</li>
<li>Part C: press <i>Evaluate</i>, then change <i>Where to cut</i> to sentence ends. Recall@4 of BM25 rises from 0.50 to 0.92 with the same retriever.</li></ul>
<h2>What is simplified</h2>
<p>The handbook is made up. No neural embedding model and no language model runs here. LSA learns its vectors from this one text; a real system uses an embedding model trained on a huge amount of text, which would match many more paraphrases and might do worse on a code such as E-217. The reader is a word matcher that copies one sentence. It misses answers that a language model would see, and it cannot combine sources.</p>
<p>Token counts are a rule of thumb: 4 tokens for every 3 words, rounded up for each part. A real tokenizer gives other numbers. The prompt is filled in rank order and stops at the first chunk that does not fit; other systems shorten or skip chunks. In Part C a chunk counts only if it holds the whole answer sentence, so half an answer counts as nothing. Thirteen questions are enough to see failures, and far too few to choose between two close retrievers.</p>
<h2>References</h2>
<ul><li>P. Lewis et al., <a href="https://arxiv.org/abs/2005.11401" target="_blank" rel="noopener">Retrieval-augmented generation for knowledge-intensive NLP tasks</a>, Advances in Neural Information Processing Systems, 2020.</li>
<li>S. Robertson and H. Zaragoza, <a href="https://doi.org/10.1561/1500000019" target="_blank" rel="noopener">The probabilistic relevance framework: BM25 and beyond</a>, Foundations and Trends in Information Retrieval, 2009.</li>
<li>S. Deerwester, S. T. Dumais, G. W. Furnas, T. K. Landauer and R. Harshman, <a href="https://doi.org/10.1002/(SICI)1097-4571(199009)41:6%3C391::AID-ASI1%3E3.0.CO;2-9" target="_blank" rel="noopener">Indexing by latent semantic analysis</a>, Journal of the American Society for Information Science, 1990.</li>
<li>G. V. Cormack, C. L. A. Clarke and S. Büttcher, <a href="https://doi.org/10.1145/1571941.1572114" target="_blank" rel="noopener">Reciprocal rank fusion outperforms Condorcet and individual rank learning methods</a>, SIGIR, 2009.</li>
<li>K. Järvelin and J. Kekäläinen, <a href="https://doi.org/10.1145/582415.582418" target="_blank" rel="noopener">Cumulated gain-based evaluation of IR techniques</a>, ACM Transactions on Information Systems, 2002.</li></ul>`);

    return { destroy() { dead = true; body.classList.remove('ra-lab'); stopAll(); cancelAnimationFrame(raf); offR(); offT(); offs.forEach(f => f()); insp.destroy(); scBar.remove(); modeBar.destroy(); api.share(null); } };
  });
})();
