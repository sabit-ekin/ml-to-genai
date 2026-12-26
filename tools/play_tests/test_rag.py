"""Retrieval and RAG lab (site/js/play/rag-algo.js, on top of section 13.4's c13dlib in site/js/widgets-ch13d.js): TF-IDF
against scikit-learn's TfidfVectorizer; the truncated SVD against numpy.linalg.svd; the folded query and the three similarities
against NumPy; BM25 against an independent matrix version; reciprocal rank fusion, reciprocal rank and nDCG against closed
forms and scikit-learn's ndcg_score; the splitters' cover and overlap; the token budget; the marked answers; and the numbers
the lab's text and guessing cards state."""
import json
import math
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ndcg_score

STOP = set("a an the and or of to in on at is are it its be you your i my for if by with can do does what how which from before as".split())
WORD = r"[a-z0-9]+(?:['-][a-z0-9]+)*"
GET = "const C = A.corpus(A.PAGES), Q = id => A.QS.find(q => q.id === id), IX = (mode, size, overlap) => A.index(A.split(C, { mode, size, overlap }));"


def toks(s):
    return [w for w in re.findall(WORD, s.lower().replace("’", "'")) if w not in STOP]


def index(js, mode, size, ov):
    r = js(GET + f"const ix = IX('{mode}', {size}, {ov}); out = {{ t: ix.texts, v: ix.vocab, X: ix.X.map(r => Array.from(r)), q: A.QS.map(q => q.q), Z: A.QS.map(q => Array.from(A.qvec(ix, q.q))) }};")
    return r["t"], r["v"], np.array(r["X"]), r["q"], np.array(r["Z"])


def test_tokens_and_highlight_offsets(js):
    texts = ["Error E-217: don’t PANIC, re-level it!", "PVC, vinyl... and 30-minute (hands-on) 6 mm?", "", "a the of", "  tabs\tand\nlines "]
    r = js(GET + f"""const T = {json.dumps(texts)}.concat(A.QS.map(q => q.q), ...A.PAGES.map(p => p.s));
      out = T.map(t => ({{ t, m: A.marks(t), k: A.L.tokens(t) }}));""")
    for x in r:
        assert [m["w"] for m in x["m"] if not m["stop"]] == x["k"] == toks(x["t"]), x
        assert all(x["t"][m["a"]:m["b"]].lower().replace("’", "'") == m["w"] for m in x["m"]), x


def test_tfidf_matches_sklearn(js):
    for mode, size, ov in (("fixed", 32, 0), ("fixed", 20, 10), ("sent", 40, 0), ("fixed", 100, 0)):
        t, v, X, q, Z = index(js, mode, size, ov)
        sk = TfidfVectorizer(tokenizer=toks, token_pattern=None, lowercase=False)
        R = sk.fit_transform(t).toarray()
        cols = [sk.vocabulary_[w] for w in v]
        assert sorted(cols) == list(range(R.shape[1]))
        assert np.abs(X - R[:, cols]).max() < 1e-12
        assert np.abs(Z - sk.transform(q).toarray()[:, cols]).max() < 1e-12


def test_svd_matches_numpy(js):
    cases = [("fixed", 32, 0), ("fixed", 16, 8), ("sent", 40, 10), ("fixed", 100, 0)]
    for mode, size, ov in cases:
        r = js(GET + f"const ix = IX('{mode}', {size}, {ov}), z = A.lsa(ix); out = {{ X: ix.X.map(r => Array.from(r)), S: z.S, V: z.V.map(r => Array.from(r)), C: z.C, rank: z.rank }};")
        X, S, V, C = np.array(r["X"]), np.array(r["S"]), np.array(r["V"]), np.array(r["C"])
        U0, S0, V0 = np.linalg.svd(X, full_matrices=False)
        assert r["rank"] == np.linalg.matrix_rank(X, tol=1e-6 * S0[0]), (r["rank"], S0[-3:])
        assert np.abs(S - S0[: len(S)]).max() < 1e-7
        assert np.abs(V @ V.T - np.eye(len(S))).max() < 1e-6
        for k in (1, 2, 5, 10, len(S)):       # the best rank-k approximation, free of signs
            if k < len(S) and S0[k - 1] - S0[k] < 1e-6:
                continue
            assert np.abs(C[:, :k] @ V[:k] - (U0[:, :k] * S0[:k]) @ V0[:k]).max() < 1e-6, (mode, size, k)
        assert (V[np.arange(len(V)), np.abs(V).argmax(1)] > 0).all()        # the sign rule
    # tall and random matrices, repeated rows, and a zero matrix
    rng = np.random.default_rng(3)
    for M in (rng.normal(size=(9, 4)), rng.normal(size=(4, 9)), np.repeat(rng.normal(size=(3, 6)), 2, axis=0)):
        z = js(f"const z = A.svd({json.dumps(M.tolist())}); out = {{ S: z.S, V: z.V.map(r => Array.from(r)) }};")
        S0 = np.linalg.svd(M, compute_uv=False)
        S0 = S0[S0 > 1e-6 * S0[0]]
        V = np.array(z["V"])
        assert np.allclose(z["S"], S0, atol=1e-7) and np.allclose((M @ V.T) @ V, M, atol=1e-6)
    assert js("out = A.svd([[0, 0], [0, 0]]).rank") == 0


def test_fold_in_uses_the_documents_coordinates(js):
    # X = diag(3, 2), q = (1, 1), k = 1: the query is 1 long, the documents [3, 0]
    r = js("const z = A.svd([[3, 0], [0, 2]]), v = z.V[0]; out = { S: z.S, q: 1 * v[0] + 1 * v[1], d: [3 * v[0], 2 * v[1]] };")
    assert np.allclose(r["S"], [3, 2]) and abs(abs(r["q"]) - 1) < 1e-12 and np.allclose(np.abs(r["d"]), [3, 0], atol=1e-12)
    # with every dimension kept, LSA is TF-IDF: folding in must not rescale anything
    t, v, X, q, Z = index(js, "fixed", 32, 0)
    for K in (3, 10, 99):
        got = js(GET + f"const ix = IX('fixed', 32, 0); out = A.QS.map(q => ['cos', 'dot', 'dist'].map(sim => A.search(ix, q.q, {{ method: 'lsa', K: {K}, sim }})));")
        _, S0, V0 = np.linalg.svd(X, full_matrices=False)
        P = V0[: min(K, len(S0))].T
        D, F = X @ P, Z @ P
        for qi, lists in enumerate(got):
            f = F[qi]
            ref = dict(cos=D @ f / np.linalg.norm(D, axis=1) / np.linalg.norm(f), dot=D @ f, dist=np.linalg.norm(D - f, axis=1))
            for sim, L in zip(("cos", "dot", "dist"), lists):
                assert len(L) == len(X)
                s = np.array([o["s"] for o in L])
                assert np.abs(s - ref[sim][[o["i"] for o in L]]).max() < 1e-7, (K, qi, sim)
                assert (np.diff(s) >= -1e-9).all() if sim == "dist" else (np.diff(s) <= 1e-9).all()


def test_bm25_matches_numpy(js):
    for mode, size, ov in (("fixed", 32, 0), ("sent", 40, 0), ("fixed", 24, 12)):
        r = js(GET + f"""const ix = IX('{mode}', {size}, {ov}); out = {{ t: ix.texts, q: A.QS.map(q => q.q), s: A.QS.map(q => A.search(ix, q.q, {{ method: 'bm25' }})),
          terms: A.QS.map(q => ix.chunks.map((c, i) => A.bm25Terms(ix, q.q, i).reduce((s, x) => s + x.s, 0))) }};""")
        docs = [toks(x) for x in r["t"]]
        voc = {w: j for j, w in enumerate(sorted({w for d in docs for w in d}))}
        F = np.zeros((len(docs), len(voc)))
        for i, d in enumerate(docs):
            np.add.at(F[i], [voc[w] for w in d], 1)
        n, dl = (F > 0).sum(0), F.sum(1, keepdims=True)
        W = np.log((len(docs) + 1) / (n + 0.5)) * F * 2.2 / (F + 1.2 * (0.25 + 0.75 * dl / dl.mean()))      # ln(1 + (N - n + .5)/(n + .5)) = ln((N + 1)/(n + .5))
        for q, got, terms in zip(r["q"], r["s"], r["terms"]):
            ref = W[:, [voc[w] for w in set(toks(q)) if w in voc]].sum(1)
            assert np.abs(np.array(terms) - ref).max() < 1e-10
            assert {o["i"] for o in got} == set(np.flatnonzero(ref > 0)), q
            assert all(abs(o["s"] - ref[o["i"]]) < 1e-10 for o in got) and all(a["s"] >= b["s"] for a, b in zip(got, got[1:]))


def test_fusion(js):
    r = js("out = A.L.rrf([[7, 2, 9], [2, 7, 5], [9]], A.RRF)")
    got = {o["i"]: o["s"] for o in r}
    assert abs(got[7] - (1 / 61 + 1 / 62)) < 1e-15 and abs(got[9] - (1 / 63 + 1 / 61)) < 1e-15 and abs(got[5] - 1 / 63) < 1e-15
    # the lab's hybrid: ranks of BM25 and LSA, added up again here
    r = js(GET + "const ix = IX('fixed', 32, 0); out = A.QS.map(q => ['bm25', 'lsa', 'hybrid'].map(method => A.search(ix, q.q, { method, K: 10 })));")
    for b, l, h in r:
        s = {}
        for L in (b, l):
            for k, o in enumerate(L):
                s[o["i"]] = s.get(o["i"], 0) + 1 / (61 + k)
        assert len(h) == len(s) and all(abs(o["s"] - s[o["i"]]) < 1e-14 for o in h) and all(a["s"] >= b_["s"] for a, b_ in zip(h, h[1:]))


def test_metrics_closed_forms(js):
    r = js("""const c = [[0, 0, 5], [0, 5, 10], [0, 10, 15]].map(([p, a, b], i) => ({ i, p, a, b })), sp = [{ p: 0, a: 6, b: 8 }, { p: 0, a: 11, b: 14 }], L = [0, 1, 2].map(i => ({ i, s: 3 - i }));
      out = { m: A.metrics(c, L, sp, 2), n: A.ndcg([0, 1, 1], [0, 1, 1], 2), none: A.metrics(c, L, [], 2), miss: A.metrics(c, [L[0]], sp, 2) };""")
    assert r["m"]["rr"] == 0.5 and r["m"]["recall"] == 0.5 and abs(r["m"]["ndcg"] - 0.386853) < 1e-6 and abs(r["n"] - 0.386853) < 1e-6
    assert [r["none"][k] for k in ("recall", "rr", "ndcg")] == ["NaN"] * 3 and [r["miss"][k] for k in ("recall", "rr", "ndcg")] == [0, 0, 0]
    rng = np.random.default_rng(5)
    for _ in range(40):                      # binary grades: 2^r - 1 = r, as in scikit-learn
        n = int(rng.integers(2, 12)); g = rng.integers(0, 2, n); k = int(rng.integers(1, n + 1))
        ref = ndcg_score([g], [np.arange(n, 0, -1)], k=k) if g.any() else 0.0
        assert abs(js(f"out = A.ndcg({g.tolist()}, {g.tolist()}, {k})") - ref) < 1e-12
    # graded: 2^2 - 1 = 3 for a chunk with two answer sentences
    assert abs(js("out = A.ndcg([1, 2], [1, 2], 2)") - (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))) < 1e-12
    # overlapping copies of one sentence count once: recall cannot pass 1 and the second copy earns nothing
    r = js("const c = [[0, 0, 10], [0, 4, 14], [0, 8, 18]].map(([p, a, b], i) => ({ i, p, a, b })), L = [0, 1, 2].map(i => ({ i, s: 3 - i })); out = A.metrics(c, L, [{ p: 0, a: 8, b: 10 }], 3);")
    assert r["grades"] == [1, 0, 0] and r["recall"] == 1 and r["ndcg"] == 1


def test_chunks_cover_the_text(js):
    for size in (12, 13, 32, 47, 100):
        for want in (0, 1, 7, 16, 40):
            ov = min(want, size // 2)
            r = js(GET + f"out = {{ n: C.pages.map(p => p.n), f: A.split(C, {{ mode: 'fixed', size: {size}, overlap: {want} }}), s: A.split(C, {{ mode: 'sent', size: {size}, overlap: {want} }}), L: C.pages.map(p => p.s.map(x => x.split(' ').length)) }};")
            for mode in "fs":
                for p, n in enumerate(r["n"]):
                    c = [x for x in r[mode] if x["p"] == p]
                    assert c[0]["a"] == 0 and c[-1]["b"] == n and all(0 < x["b"] - x["a"] <= size for x in c)
                    for a, b in zip(c, c[1:]):
                        lap = a["b"] - b["a"]
                        assert b["a"] > a["a"] and (lap == ov if mode == "f" else 0 <= lap <= ov), (mode, size, ov, lap)
                    if mode == "s":           # a cut inside a sentence only where that sentence is longer than a chunk
                        ends = np.cumsum(r["L"][p]).tolist(); lens = dict(zip(ends, r["L"][p]))
                        for x in c:
                            if x["b"] not in ends:
                                assert lens[min(e for e in ends if e > x["b"])] > size


def test_marked_answers_exist(js):
    r = js(GET + "out = { n: A.PAGES.length, w: C.pages.map(p => p.n), q: A.QS.map(q => ({ id: q.id, q: q.q, kind: q.kind, a: A.spansOf(C, q).map(s => A.text(C, s.p, s.a, s.b)), o: q.spans.map(([p, j]) => A.PAGES[p].s[j]) })), all: A.PAGES.map(p => p.s.join(' ')).join(' ') };")
    assert 12 <= r["n"] <= 16 and len(r["q"]) == 13 and len({q["id"] for q in r["q"]}) == 13
    for q in r["q"]:
        assert q["a"] == q["o"] and all(len(a) > 10 for a in q["a"]) and (len(q["a"]) > 0) == (q["kind"] != "none"), q
    assert "dog" not in toks(r["all"]) and "pet" not in toks(r["all"]) and "animal" not in r["all"].lower()
    assert r["all"].count("E-217") == 1
    stick = next(q for q in r["q"] if q["id"] == "stick")
    assert not set(toks(stick["q"])) & set(toks(stick["a"][0]))      # a true paraphrase: no shared word


def test_prompt_budget(js):
    est = lambda s: math.ceil(len(s.split()) * 4 / 3 - 1e-9)
    for budget in (60, 137, 220, 400):
        for k in (1, 4, 8):
            r = js(GET + f"const ix = IX('fixed', 32, 8), q = Q('book').q, L = A.search(ix, q, {{ method: 'lsa', K: 10 }}); out = {{ pr: A.prompt(C, ix.chunks, L, {k}, {budget}, q), ins: A.INSTRUCTION, q, t: L.slice(0, {k}).map(o => ix.texts[o.i]) }};")
            p = r["pr"]
            used, open_ = est(r["ins"]) + est("Question: " + r["q"]), True
            for it, t in zip(p["items"], r["t"]):
                assert it["line"].startswith(f"[{it['n']}] ") and it["line"].endswith(t) and it["tok"] == est(it["line"])
                open_ = open_ and used + it["tok"] <= budget
                used += it["tok"] if open_ else 0
                assert it["in"] == open_
            assert p["used"] == used and len(p["items"]) == k and (used <= budget or p["n"] == 0)


def test_no_match_and_pasted_text(js):
    r = js("""const T = A.fromText('One line here. Is it two? Yes!\\n\\n\\n  <b>Second</b> part   with "quotes." And more\\nNew line'), C = A.corpus(T.pages), ix = A.index(A.split(C, { mode: 'fixed', size: 12, overlap: 0 }));
      const E = A.fromText('  \\n '), e = A.index(A.split(A.corpus(E.pages), { mode: 'sent', size: 12, overlap: 0 })), long = A.fromText('word '.repeat(4000)), S = A.corpus(A.fromText('the of. a an.').pages), sx = A.index(A.split(S, { mode: 'sent', size: 12, overlap: 0 }));
      const all = (C, x, q) => Object.keys(A.METHODS).map(method => { const r = A.run(C, x, { q, at: [] }, { method, K: 8, k: 4, budget: 200 }); return [r.list.length, r.ans.found]; });
      out = { s: T.pages.map(p => p.s), z: all(C, ix, 'zebra quux'), blank: all(C, ix, ''), stop: all(C, ix, 'the of a'), e: all(A.corpus(E.pages), e, 'x'), sx: all(S, sx, 'one'), long: [long.words, long.cutOff], hit: A.find(C, 'part with "quotes."'), no: A.find(C, 'not there'), one: all(C, ix, 'second') };""")
    assert r["s"] == [["One line here.", "Is it two?", "Yes!"], ['<b>Second</b> part with "quotes."', "And more", "New line"]], r["s"]
    for k in ("z", "blank", "stop", "e", "sx"):
        assert r[k] == [[0, False]] * 4, (k, r[k])
    assert r["long"] == [1500, True] and (r["hit"]["p"], r["hit"]["a"], r["hit"]["b"]) == (1, 1, 4) and r["no"] is None
    assert all(n >= 1 and ok for n, ok in r["one"])
    # a word that is only a sign ("&") is part of the text and of the answer
    f = js("const C = A.corpus(A.fromText('Open at ten. Tea & cake are free.').pages); out = [A.find(C, 'tea & cake are free'), A.find(C, '&'), A.find(C, 'tea cake')];")
    assert (f[0]["a"], f[0]["b"]) == (3, 8) and f[1]["a"] == 4 and f[2] is None


def test_ends_of_every_slider(js):
    bad = js(GET + """const bad = [], num = x => typeof x === 'number' && !Number.isFinite(x);
      for (const mode of ['fixed', 'sent']) for (const size of [12, 32, 100]) for (const overlap of [0, 40]) { const ix = IX(mode, size, overlap);
        for (const method in A.METHODS) for (const K of [1, 40]) for (const k of [1, 8]) for (const budget of [60, 400]) for (const q of A.QS) {
          const r = A.run(C, ix, q, { method, K, k, budget }); if (r.list.some(o => num(o.s)) || num(r.pr.used) || (r.spans.length && [r.m.recall, r.m.rr, r.m.ndcg, r.inPrompt].some(v => num(v) || v < 0 || v > 1 + 1e-12)) || (r.inPrompt > r.m.recall + 1e-12)) bad.push([mode, size, overlap, method, K, k, budget, q.id]); }
        for (const sim of ['cos', 'dot', 'dist']) if (A.search(ix, 'laser', { method: 'lsa', K: 24, sim }).some(o => num(o.s))) bad.push(sim); }
      out = bad;""")
    assert bad == [], bad[:5]


RUN = "const R = (id, method, mode, size, overlap, k, budget, K) => { const r = A.run(C, IX(mode, size, overlap), Q(id), { method, K: K || 10, k, budget }); return { st: r.tr.map(t => t.state), rank: r.tr.map(t => t.rank), part: r.tr.map(t => t.part), n: r.pr.n, used: r.pr.used, list: r.list.length, found: r.ans.found, text: r.ans.best && r.ans.best.text, in: r.inPrompt }; };"


def test_claims_part_a(js):
    r = js(GET + RUN + """out = { d: R('banned', 'bm25', 'fixed', 32, 0, 4, 220), o: [2, 4, 8, 16].map(v => R('banned', 'bm25', 'fixed', 32, v, 4, 220)), big: [44, 60, 100].map(s => R('banned', 'bm25', 'fixed', s, 0, 4, 220)), rich: R('banned', 'bm25', 'fixed', 44, 0, 4, 240),
      sent: R('banned', 'bm25', 'sent', 32, 0, 4, 220), sk: R('stick', 'bm25', 'fixed', 32, 0, 4, 220), sl: R('stick', 'lsa', 'fixed', 32, 0, 4, 220), dog: Object.keys(A.METHODS).map(m => R('dog', m, 'fixed', 32, 0, 4, 220)), code: R('code', 'bm25', 'fixed', 32, 0, 4, 220) };""")
    d = r["d"]
    assert d["st"] == ["cut"] and d["part"] == [3] and d["found"] and d["text"] == "and vinyl are banned because they release chlorine gas when cut.", d
    assert all(o["st"] == ["in"] and o["rank"] == [3] and o["text"].startswith("PVC and vinyl") for o in r["o"]), r["o"]
    assert all(o["st"] == ["budget"] and o["rank"] == [3] and o["n"] == 2 and o["text"] == "The laser cutter is in room 114." for o in r["big"]), r["big"]
    assert r["rich"]["st"] == ["in"] and r["rich"]["text"].startswith("PVC and vinyl"), r["rich"]
    assert r["sent"]["st"] == ["in"], r["sent"]
    assert r["sk"]["st"] == ["missed"] and r["sl"]["rank"] == [1] and r["sl"]["st"] == ["in"] and not r["sl"]["found"], (r["sk"], r["sl"])
    assert all(x["list"] > 0 and x["n"] > 0 and not x["found"] for x in r["dog"]), r["dog"]
    assert r["code"]["list"] == 1 and r["code"]["st"] == ["in"]


def test_claims_part_c_and_guess(js):
    M = "const E = (method, mode, size, overlap, k, budget, K) => { const ix = IX(mode, size, overlap); return A.means(A.QS.map(q => A.run(C, ix, q, { method, K: K || 10, k, budget }))); };"
    r = js(GET + M + """out = { g: E('tfidf', 'fixed', 52, 0, 5, 220), g400: E('tfidf', 'fixed', 52, 0, 5, 400) };""")
    assert r["g"]["n"] == 12 and r["g"]["recall"] == 1 and round(100 * r["g"]["inPrompt"]) == 79 and r["g400"]["inPrompt"] == 1, r
    # cutting at sentence ends: 0.50 becomes 0.92 with the same retriever
    r = js(GET + M + "out = [E('bm25', 'fixed', 32, 0, 4, 220), E('bm25', 'sent', 32, 0, 4, 220)];")
    assert r[0]["recall"] == 0.5 and round(r[1]["recall"], 2) == 0.92, r
    # recall@k never falls and the share in the prompt never passes it
    r = js(GET + "const ix = IX('fixed', 44, 0), rs = A.QS.map(q => A.run(C, ix, q, { method: 'lsa', K: 10, k: 4, budget: 220 })); out = A.byK(C, ix, rs, A.QS, 220, 8);")
    assert all(b["recall"] >= a["recall"] - 1e-12 for a, b in zip(r, r[1:])) and all(x["inPrompt"] <= x["recall"] + 1e-12 for x in r) and len(r) == 8


def test_claims_part_b(js):
    r = js(GET + """const ix = IX('fixed', 32, 0), q = Q('stick'), sp = A.spansOf(C, q), a = ix.chunks.findIndex(c => A.holds(c, sp[0]) === 'whole'), S = (id, K, sim) => A.search(ix, Q(id).q, { method: 'lsa', K, sim: sim || 'cos' });
      out = { N: ix.N, rank: A.lsa(ix).rank, a, r: A.rankByDim(ix, q.q, sp, 'cos', 40).r, l: [1, 10, 28].map(K => S('stick', K)), map: S('stick', 2).slice(0, 5).map(o => o.i), dog: S('dog', 10).length, known: A.known(ix, Q('dog').q).known, S: Array.from(A.lsa(ix).S) };""")
    a, N = r["a"], r["N"]
    assert N == 28 and r["rank"] == 28 and len(r["r"]) == 28 and r["r"][8:11] == [1, 1, 1] and r["r"][7] > 1 and r["r"][11] > 1, r["r"]
    one, ten, full = [{o["i"]: o["s"] for o in l} for l in r["l"]]
    assert all(abs(s - 1) < 1e-9 for s in one.values()) and len(one) == N       # K = 1: one big tie
    assert round(ten[a], 2) == 0.87 and max(ten.values()) == ten[a]
    assert abs(full[a]) < 1e-9 and sum(abs(s) < 1e-9 for s in full.values()) == 26
    top = [o["i"] for o in r["l"][1][:5]]
    assert len(set(top) & set(r["map"])) == 2                                  # the guessing card: two or fewer
    s2 = np.array(r["S"]) ** 2
    assert round(100 * s2[:2].sum() / s2.sum()) == 11 and round(100 * s2[:10].sum() / s2.sum()) == 44
    assert r["dog"] == N and r["known"] == ["bring"]


SCN = """const S = (key, i, more) => { const s = A.scenario(key), o = Object.assign(A.scenarioSet(s, i), more), x = A.scenarioResult(o), r = x.r; if (!r) return x;
  const T = j => x.ix.chunks[j].text; return { N: x.ix.N, words: x.ix.chunks.reduce((n, c) => n + c.b - c.a, 0), pages: x.C.pages.length, st: r.tr.map(t => t.state), rank: r.tr.map(t => t.rank), sp: x.q.at.map(s => [s.p + 1, s.b - s.a]), list: r.list.map(z => [z.i, z.s]), top: r.list.slice(0, o.k).map(z => T(z.i)),
    title: r.list.length ? x.C.pages[x.ix.chunks[r.list[0].i].p].t : '', n: r.pr.n, base: r.pr.base, used: r.pr.used, tok: r.pr.items.map(z => [z.tok, z.in]), found: r.ans.found, text: r.ans.best && r.ans.best.text, q: x.q.q, qw: A.L.tokens(x.q.q), ansWords: x.q.at.map(s => A.text(x.C, s.p, s.a, s.b)) }; };
"""


def test_scenarios_are_well_formed(js):
    r = js("out = { L: A.SCENARIOS, D: A.SCN_DEF, none: A.scenario('nope'), S: A.SCENARIOS.map(s => s.variants.map((_, i) => A.scenarioSet(s, i))) };")
    assert len(r["L"]) == 9 and len({s["key"] for s in r["L"]}) == 9 and r["none"] is None
    for s, sets in zip(r["L"], r["S"]):
        assert 2 <= len(s["variants"]) <= 4 and len({v["key"] for v in s["variants"]}) == len(s["variants"]) and s["watch"] and all(v["see"] for v in s["variants"])
        for a in sets:                       # the versions differ only in what the scenario says it compares, and all differ
            assert set(a) == set(r["D"]) and all(a[k] == sets[0][k] for k in a if k not in s["keys"]), s["key"]
        assert len({json.dumps([a[k] for k in s["keys"]]) for a in sets}) == len(sets), s["key"]


def test_scenario_cut(js):
    mid, over, sent = js(GET + SCN + "out = [0, 1, 2].map(i => S('cut', i));")
    assert mid["sp"] == [[5, 16]] and mid["st"] == ["cut"] and mid["words"] == 739 and "red stop button" not in mid["text"] and mid["ansWords"][0].startswith(mid["text"])
    assert over["st"] == ["low"] and over["rank"] == [7] and over["N"] > mid["N"] and over["words"] > 739
    assert sent["st"] == ["in"] and sent["rank"] == [3] and sent["words"] == 739 and sent["text"] == sent["ansWords"][0]


def test_scenario_size(js):
    r = js(GET + SCN + "out = [0, 1, 2].map(i => { const x = S('size', i), f = l => l.flatMap(r => r.tr.map(t => t.state)); return { N: x.ix.N, a: x.ma, b: x.mb, sa: f(x.a), sb: f(x.b), n: Math.max(...x.a.concat(x.b).map(r => r.pr.n)), len: x.a.flatMap(r => r.spans.map(s => s.b - s.a)), pages: x.C.pages.length, whole: x.ix.chunks.every(c => c.a === 0) }; });")
    small, mid, large = r
    assert small["a"]["n"] == 12 and small["N"] == 86 and len(small["sa"]) == 13 and small["sa"].count("cut") == small["sb"].count("cut") == 6 == sum(n > 12 for n in small["len"])
    assert [round(100 * small[m]["inPrompt"]) for m in "ab"] == [54, 42]
    assert "cut" not in mid["sa"] + mid["sb"] and round(100 * mid["a"]["inPrompt"]) == 92 and round(100 * mid["b"]["inPrompt"]) == 88
    assert large["N"] == large["pages"] == 14 and large["whole"] and large["n"] == 2 and "cut" not in large["sa"]
    assert [round(100 * large[m]["recall"]) for m in "ab"] == [88, 88] and [round(100 * large[m]["inPrompt"]) for m in "ab"] == [79, 79]
    assert large["sa"].count("budget") == 1                        # found by A and never read


def test_scenario_words(js):
    k, m, h = js(GET + SCN + "out = [0, 1, 2].map(i => S('words', i));")
    assert k["ansWords"][0].startswith("If a print does not stick to the bed, clean the build plate") and not set(k["qw"]) & set(toks(k["ansWords"][0]))
    assert k["st"] == ["missed"] and len(k["list"]) == 2 and m["rank"] == [1] and m["st"] == ["in"] and h["rank"] == [3] and h["st"] == ["in"]
    assert not any(x["found"] for x in (k, m, h))
    a = m["list"][0][0]
    assert a not in [i for i, _ in k["list"]] and a in [i for i, _ in m["list"]]              # only one of the two lists has it


def test_scenario_code(js):
    k, few, ten = js(GET + SCN + "out = [0, 1, 2].map(i => S('code', i));")
    assert len(k["list"]) == 1 and k["st"] == ["in"] and k["used"] == 80 and "E-217" in k["top"][0]
    assert few["rank"] == [3] and [("E-217" in t) for t in few["top"]] == [False, False, True, False] and all(s > 0.98 for _, s in few["list"][:4])
    assert ten["rank"] == [1] and ten["n"] == 4 and ten["used"] == 210 and len(ten["list"]) == ten["N"] and sum("E-217" not in t for t in ten["top"]) == 3
    # the tutorial: 10 dimensions find the code, 2 do not
    assert js(GET + SCN + "out = [2, 10].map(l => S('code', 1, { l }).rank[0]);") == [3, 1]


def test_scenario_dims(js):
    r = js(GET + SCN + "out = [0, 1, 2].map(i => { const x = S('dims', i); return { N: x.ix.N, K: x.K, rank: x.rank, s: x.s, tie: x.tie, all: x.list.map(o => o.s) }; });")
    one, ten, full = r
    assert one["K"] == 1 and one["tie"] == one["N"] == 28 and np.allclose(one["all"], 1)
    assert ten["rank"] == 1 and ten["tie"] == 1 and round(ten["s"], 2) == 0.87
    assert full["K"] == 28 and abs(full["s"]) < 1e-9 and full["tie"] == 26 == sum(abs(s) < 1e-9 for s in full["all"])


def test_scenario_keep(js):
    r = js(GET + SCN + "out = [1, 4, 8].map((k, i) => S('keep', i)).concat([2, 3].map(k => S('keep', 0, { k })));")
    one, four, eight, two, three = r
    assert len(one["sp"]) == 2 and one["sp"][0][0] != one["sp"][1][0] and any("training" in t or "safety module" in t for t in one["ansWords"]) and any("air assist" in t for t in one["ansWords"])
    assert sorted(four["rank"]) == [1, 4]
    got = [sum(s == "in" for s in x["st"]) for x in (one, two, three, four, eight)]
    assert got == [1, 1, 1, 2, 2] and four["used"] == 200 and eight["used"] == 360 and eight["n"] == 8


def test_scenario_room(js):
    big, more, short = js(GET + SCN + "out = [0, 1, 2].map(i => S('room', i));")
    assert all(x["rank"] == [3] for x in (big, more, short))
    assert big["st"] == ["budget"] and big["n"] == 2 and big["text"] == "The laser cutter is in room 114." and big["used"] + big["tok"][2][0] > 220
    assert more["st"] == ["in"] and more["used"] == 275 and more["n"] == 3 and short["st"] == ["in"] and short["used"] == 159 and short["n"] == 3
    assert more["text"] == short["text"] == big["ansWords"][0]


def test_scenario_none(js):
    r = js(GET + SCN + "out = { v: [0, 1, 2].map(i => S('none', i)), best: A.QS.map(q => [q.id, S('none', 0, { q: q.id }).list[0][1]]), min: A.ANS_MIN };")
    kw, mean, yes = r["v"]
    assert len(kw["list"]) == kw["n"] == 2 and all("bring" in t for t in kw["top"]) and round(kw["list"][0][1], 2) == 2.72 and set(kw["qw"]) == {"bring", "dog", "makerspace"}
    assert mean["n"] == 4 and mean["title"] == "Laser cutter: materials" and round(mean["list"][0][1], 2) == 0.82
    assert not kw["found"] and not mean["found"] and yes["found"] and yes["rank"] == [1] and round(yes["list"][0][1], 2) == 2.66 < 2.72
    # the tutorial: only the error code has a lower best score than the question without an answer
    dog = dict(r["best"])["dog"]
    assert [k for k, s in r["best"] if s < dog] == ["code"] and r["min"] == 0.3


def test_scenario_both(js):
    r = js(GET + SCN + "out = [0, 1, 2].map(i => { const x = S('both', i), low = l => l.flatMap(r => r.tr.map(t => t.state)), kind = id => x.a[A.QS.findIndex(q => q.id === id)].tr[0].state; return { a: x.ma, b: x.mb, sa: low(x.a), sb: low(x.b), stick: kind('stick') }; });")
    pc = [[round(100 * x[m]["recall"]) for m in "ab"] for x in r]
    assert pc == [[92, 88], [79, 96], [71, 88]], pc
    # at 32 words the second list pushes two answers below the top 4 that keyword search has inside it
    assert sum(a == "in" and b == "low" for a, b in zip(r[0]["sa"], r[0]["sb"])) == 2
    assert r[1]["stick"] == "missed"
    assert [round(100 * r[2][m]["inPrompt"]) for m in "ab"] == [71, 71]


def test_overlap_that_always_keeps_a_sentence(js):
    # a sentence of n words is whole in some chunk, wherever the cuts fall, when the overlap is at least n - 1 (and n <= size)
    n = js(GET + "const s = A.spansOf(C, Q('banned'))[0]; out = s.b - s.a;")
    assert n == 12
    for size in (24, 32, 45):
        for shift in range(0, 60):
            L = 200
            step = size - (n - 1)
            starts = range(0, L, step)
            assert any(s <= shift and shift + n <= s + size for s in starts), (size, shift)
