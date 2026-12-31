"""Inside a GPT (site/js/play/gpt-algo.js): the shipped weights file, decoded independently with NumPy, against
the JavaScript forward pass, tokenizer and sampler. These tests read gpt-weights.js as published; they never
retrain (PyTorch is not bit-reproducible across machines)."""
import base64, importlib.util, json, os, re
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WFILE = os.path.join(ROOT, "site", "js", "play", "gpt-weights.js")
_cache = {}


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} vs {b.shape}"
    err = np.max(np.abs(a - b)) if a.size else 0.0
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def weights():
    """Parse gpt-weights.js and decode its base64 int8/float32 tensors (w = q * scale, in float64)."""
    if "w" not in _cache:
        s = open(WFILE, encoding="utf-8").read()
        i = s.index("var W = ") + len("var W = ")
        W, _ = json.JSONDecoder().raw_decode(s, i)
        q = np.frombuffer(base64.b64decode(W["q8"]), dtype=np.int8)
        f = np.frombuffer(base64.b64decode(W["f32"]), dtype="<f4")
        T = {}
        for t in W["tensors"]:
            if len(t["shape"]) == 2:
                r, c = t["shape"]
                T[t["name"]] = q[t["q"]:t["q"] + r * c].reshape(r, c).astype(np.float64) * f[t["s"]:t["s"] + r].astype(np.float64)[:, None]
            else:
                T[t["name"]] = f[t["f"]:t["f"] + t["shape"][0]].astype(np.float64)
        _cache["w"] = (W, T)
    return _cache["w"]


def trainer_module():
    """tools/play_train/train_gpt.py (its tokenizer; torch is imported only inside the training functions)."""
    if "m" not in _cache:
        p = os.path.join(ROOT, "tools", "play_train", "train_gpt.py")
        spec = importlib.util.spec_from_file_location("train_gpt", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _cache["m"] = mod
    return _cache["m"]


def ln(X, g, b, eps=1e-5):
    mu = X.mean(axis=1, keepdims=True)
    var = ((X - mu) ** 2).mean(axis=1, keepdims=True)
    return (X - mu) / np.sqrt(var + eps) * g + b


def gelu(z):
    return 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))


def softmax(S, axis=-1):
    S = S - S.max(axis=axis, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=axis, keepdims=True)


def np_forward(ids):
    """The model in NumPy, from the config written in the weights file."""
    W, T = weights()
    c = W["config"]
    d, H, L = c["d"], c["heads"], c["layers"]
    dk = d // H
    n = len(ids)
    X = T["tok"][ids] + T["pos"][:n]
    out = {"att": [], "pre": [], "act": [], "Q": [], "x": [X]}
    mask = np.tril(np.ones((n, n))) > 0
    for l in range(L):
        p = lambda k: T[f"L{l}.{k}"]
        A = ln(X, p("ln1.g"), p("ln1.b"))
        Q, K, V = A @ p("Wq").T + p("bq"), A @ p("Wk").T + p("bk"), A @ p("Wv").T + p("bv")
        heads, att = [], []
        for h in range(H):
            sl = slice(h * dk, (h + 1) * dk)
            S = np.where(mask, Q[:, sl] @ K[:, sl].T / np.sqrt(dk), -np.inf)
            a = softmax(S)
            att.append(a)
            heads.append(a @ V[:, sl])
        X = X + np.concatenate(heads, axis=1) @ p("Wo").T + p("bo")
        pre = ln(X, p("ln2.g"), p("ln2.b")) @ p("W1").T + p("b1")
        X = X + gelu(pre) @ p("W2").T + p("b2")
        out["att"].append(att); out["pre"].append(pre); out["act"].append(gelu(pre)); out["Q"].append(Q); out["x"].append(X)
    out["logits"] = ln(X, T["lnf.g"], T["lnf.b"]) @ T["tok"].T
    return out


LOAD = "const W = require(" + json.dumps(WFILE) + "); const m = A.load(W), tk = m.tokenizer;\n"
PROMPTS = ["Gradient descent", "The attention weights of a head add up to 1.",
           "In this section you train a neural network with 3 layers, then 4096 more tokens and a learning rate of 0.01 " * 2]


def test_weights_file_shape_and_config(js):
    W, T = weights()
    c = W["config"]
    assert c["d"] % c["heads"] == 0 and c["dHead"] == c["d"] // c["heads"], "head width"
    assert T["tok"].shape == (c["vocab"], c["d"]) and T["pos"].shape == (c["ctx"], c["d"]), "embedding shapes"
    assert c["lnEps"] == 1e-5 and "tanh" in c["activation"] and "tying" in c["head"], "metadata documents the parity rules"
    n = sum(v.size for v in T.values())
    assert n == W["training"]["params"], f"parameter count {n} vs {W['training']['params']}"
    assert len(W["tokenizer"]["merges"]) + 1 + len(W["tokenizer"]["base"]) == c["vocab"], "vocabulary = unknown + base + merges"
    assert os.path.getsize(WFILE) < 1.6e6, "weights file stays under about 1.5 MB"


def test_forward_matches_numpy(js):
    W, _ = weights()
    T = W["config"]["ctx"]
    for pr in PROMPTS:
        r = js(LOAD + f"""const ids = A.windowIds(tk.encode({json.dumps(pr)}), m.cfg.T), f = A.forward(m, ids);
out = {{ids, logits: Array.from(f.logits), att: f.layers.map(L => L.att.map(a => Array.from(a))), pre: Array.from(f.layers[1].pre),
       act: Array.from(f.layers[3].act), Q: Array.from(f.layers[2].Q), x0: Array.from(f.x0), xL: Array.from(f.xL),
       S: Array.from(f.layers[0].S[0]), n: f.n}};""")
        ids, n = r["ids"], r["n"]
        assert n == len(ids) <= T, "window"
        ref = np_forward(ids)
        close(np.array(r["logits"]).reshape(n, -1), ref["logits"], 1e-6, f"logits ({pr[:20]}…)")
        for l in range(len(ref["att"])):
            for h in range(len(ref["att"][l])):
                close(np.array(r["att"][l][h]).reshape(n, n), ref["att"][l][h], 1e-9, f"attention block {l + 1} head {h + 1}")
        close(np.array(r["pre"]).reshape(n, -1), ref["pre"][1], 1e-8, "MLP hidden (before GELU), block 2")
        close(np.array(r["act"]).reshape(n, -1), ref["act"][3], 1e-8, "MLP hidden (after GELU), block 4")
        close(np.array(r["Q"]).reshape(n, -1), ref["Q"][2], 1e-8, "queries, block 3")
        close(np.array(r["x0"]).reshape(n, -1), ref["x"][0], 1e-12, "token + position embedding")
        close(np.array(r["xL"]).reshape(n, -1), ref["x"][-1], 1e-8, "residual stream after the last block")
        S = np.array([np.nan if isinstance(v, str) else v for v in r["S"]]).reshape(n, n)
        assert np.all(np.isnan(S[np.triu_indices(n, 1)])), "masked scores are minus infinity"


def test_softmax_rows_and_causal_mask(js):
    r = js(LOAD + """const a = A.forward(m, tk.encode('The loss goes down as the model learns the data')), n = a.n;
const ids2 = a.ids.slice(); ids2[6] = (ids2[6] + 7) % m.cfg.V; const b = A.forward(m, ids2);
out = {n, att: a.layers.map(L => L.att.map(x => Array.from(x))), la: Array.from(a.logits), lb: Array.from(b.logits)};""")
    n = r["n"]
    for l, layer in enumerate(r["att"]):
        for h, a in enumerate(layer):
            a = np.array(a).reshape(n, n)
            assert np.all(np.triu(a, 1) == 0), f"block {l + 1} head {h + 1}: a token attends to a later token"
            close(a.sum(axis=1), np.ones(n), 1e-12, f"block {l + 1} head {h + 1}: softmax rows sum to 1")
    la, lb = np.array(r["la"]).reshape(n, -1), np.array(r["lb"]).reshape(n, -1)
    close(la[:6], lb[:6], 1e-12, "outputs before the changed token must not change")
    assert np.max(np.abs(la[6:] - lb[6:])) > 1e-6, "outputs from the changed token on should change"


AWKWARD = ["", "Hello World", "GPT-2 has 1,542M parameters!", "a  b   c", "  leading and trailing  ", "aaaa aaaaa",
           "x = 3.14159; y = (2^10) - 1", "café naïve résumé", "emoji \U0001F600 here", "math 𝒮 ∑ θ", "tab\tnew\nline",
           "“curly” ‘quotes’ – and — dashes…", "ALLCAPS lowercase MiXeD", "12345678901234567890", "?!.,;:'\"()[]{}<>@#$%^&*",
           "The transformer " * 30]


def test_tokenizer_matches_python(js):
    W, _ = weights()
    tr = trainer_module()
    bpe = tr.BPE(W["tokenizer"]["merges"])
    assert W["tokenizer"]["base"] == "".join(tr.BASE) and W["tokenizer"]["replace"] == tr.REPLACE, "the shipped tokenizer is the training script's"
    r = js(LOAD + f"""const S = {json.dumps(AWKWARD)};
out = S.map(s => ({{ids: tk.encode(s), dec: tk.decode(tk.encode(s)), norm: tk.normalize(s), chunks: tk.chunks(tk.normalize(s)),
                    win: A.windowIds(tk.encode(s), m.cfg.T).length}}));""")
    for s, o in zip(AWKWARD, r):
        py = bpe.encode(s)
        assert o["ids"] == py, f"encode {s!r}: JS {o['ids'][:12]} vs Python {py[:12]}"
        assert o["chunks"] == tr.chunks(tr.normalize(s)), f"chunks of {s!r}"
        assert o["norm"] == tr.normalize(s), f"normalize {s!r}"
        assert o["win"] == min(len(py), W["config"]["ctx"]), f"long prompts keep the last ctx tokens ({s[:16]!r})"
        if all(32 <= ord(c) <= 126 for c in s) and "  " not in s:
            assert o["dec"] == s, f"decode(encode(s)) round trip for {s!r}: {o['dec']!r}"
        else:
            assert o["dec"] == bpe.decode(py), f"decode of {s!r}"
    emo = r[AWKWARD.index("emoji \U0001F600 here")]["ids"]
    assert emo.count(0) == 1, "one astral character is one unknown token (code points, not UTF-16 units)"
    assert r[0]["ids"] == [], "the empty string has no tokens"
    assert r[AWKWARD.index("a  b   c")]["dec"] == "a b c", "whitespace runs collapse to one space"


def test_merge_trace_and_tree(js):
    r = js(LOAD + """const w = ' gradient', t = tk.encodeChunk(w, true), ids = tk.encode(w);
const flat = n => n.left ? flat(n.left) + flat(n.right) : n.str;
out = {steps: t.steps.map(s => ({ids: s.ids, rank: s.rank})), ids, trees: ids.map(id => flat(tk.tree(id))), strs: ids.map(id => tk.strs[id]),
       nb: tk.nBase, merges: tk.merges};""")
    steps = r["steps"]
    assert steps[-1]["ids"] == r["ids"], "the trace ends at the encoding"
    ranks = [s["rank"] for s in steps[1:]]
    assert ranks == sorted(ranks), "merges are applied lowest rank first"
    for s0, s1 in zip(steps, steps[1:]):
        a, b = r["merges"][s1["rank"]]
        assert len(s1["ids"]) < len(s0["ids"]) and 1 + r["nb"] + s1["rank"] in s1["ids"], "each step applies one merge"
    assert r["trees"] == r["strs"], "a token's merge tree spells the token"


def np_dist(z, T, K, P, ban=()):
    z = np.array(z, float)
    z[list(ban)] = -1e9   # "Avoid repeats": these tokens cannot be drawn
    V = len(z)
    order = sorted(range(V), key=lambda i: (-z[i], i))
    if T <= 0:
        p = np.zeros(V); p[order[0]] = 1
        return p
    p = softmax(z / T)
    keep = np.ones(V, bool)
    if 0 < K < V:
        keep[order[K:]] = False
    q = np.where(keep, p, 0); q /= q.sum()
    if P < 1:
        cum, k2 = 0.0, np.zeros(V, bool)
        for i in order:
            if not keep[i]:
                continue
            k2[i] = True
            cum += q[i]
            if cum >= P - 1e-12:
                break
        keep &= k2
    f = np.where(keep, p, 0)
    return f / f.sum()


def test_sampling_distributions(js):
    rng = np.random.default_rng(5)
    z = rng.normal(size=40) * 2
    z[7] = z[3]   # a tie: the lower id ranks first
    settings = [(1, 0, 1), (0.5, 0, 1), (1.5, 0, 1), (1, 5, 1), (1, 0, 0.5), (0.7, 10, 0.8), (1, 1, 1), (0, 0, 1), (2, 3, 0.3), (1, 0, 0.999)]
    r = js(f"""const z = {json.dumps(z.tolist())}, S = {json.dumps(settings)};
out = S.map(([t, k, p]) => {{ const d = A.distribution(z, {{temperature: t, topK: k, topP: p}}); return {{final: d.final, probsT: d.probsT, n: d.nKept, order: d.order}}; }});""")
    for (t, k, p), o in zip(settings, r):
        ref = np_dist(z, t, k, p)
        close(o["final"], ref, 1e-12, f"T={t}, top-k={k}, top-p={p}")
        close(sum(o["final"]), 1.0, 1e-12, "renormalized")
        assert o["n"] == int((ref > 0).sum()), f"kept count T={t} k={k} p={p}"
        if t > 0:
            close(o["probsT"], softmax(z / t), 1e-12, f"softmax at temperature {t}")
    assert r[0]["order"].index(3) < r[0]["order"].index(7), "ties go to the lower id"
    assert r[6]["n"] == 1 and r[7]["n"] == 1, "top-k 1 and temperature 0 are greedy"


def test_seeded_sampling_is_deterministic(js):
    r = js(LOAD + """const p = tk.encode('A neural network'), o = {temperature: 0.9, topK: 40, topP: 0.95};
const a = A.generate(m, p, 12, o, 11), b = A.generate(m, p, 12, o, 11), c = A.generate(m, p, 12, o, 12);
const g1 = A.generate(m, p, 8, {temperature: 0}, 1), g2 = A.generate(m, p, 8, {temperature: 0}, 99);
// empirical frequencies of sample() match the distribution
const d = A.distribution([2, 1, 0.5, 0, -1], {temperature: 1, topK: 4}), r = M.rng(3), cnt = [0, 0, 0, 0, 0];
for (let s = 0; s < 40000; s++) cnt[A.sample(d, r)]++;
out = {a, b, c, g1, g2, cnt, final: d.final};""")
    assert r["a"] == r["b"], "same seed, same tokens"
    assert r["a"] != r["c"], "another seed gives other tokens"
    assert r["g1"] == r["g2"], "greedy does not depend on the seed"
    freq = np.array(r["cnt"]) / 40000
    close(freq, r["final"], 0.01, "sample() frequencies follow the renormalized distribution")
    assert r["cnt"][4] == 0, "a token cut by top-k is never drawn"


def test_explain_helpers(js):
    r = js(LOAD + """const f = A.forward(m, tk.encode('The model predicts the next token')), i = f.n - 1, l = 2, h = 1;
const c = A.explainCell(f, l, h, i, 2), ln = A.explainLN(f, 'ln2', 1, i), mlp = A.explainMLP(m, f, 3, i, 5), res = A.explainResidual(f, i), hs = A.explainHeads(m, f, 0, i);
const W2 = m.layers[3].W2, F = f.F;
out = {c, ln, mlp, res: res.map(s => ({vec: s.vec, added: s.added})), hs, x0: Array.from(f.x0.subarray(i * f.d, (i + 1) * f.d)),
       xL: Array.from(f.xL.subarray(i * f.d, (i + 1) * f.d)), W2: Array.from(W2), F, d: f.d, g: Array.from(m.layers[1].ln2g), b: Array.from(m.layers[1].ln2b)};""")
    c = r["c"]
    close(c["dot"], np.dot(c["q"], c["k"]), 1e-12, "q . k")
    close(c["scaled"], c["dot"] / np.sqrt(c["dk"]), 1e-12, "q . k / sqrt(d_k)")
    close(c["scores"][2], c["scaled"], 1e-12, "the score in the row is the scaled dot product")
    sc = np.array([v for v in c["scores"] if not isinstance(v, str)])
    close(c["alphas"][:len(sc)], softmax(sc), 1e-12, "the softmax row")
    close(c["out"], np.array(c["alphas"][:len(c["values"])]) @ np.array(c["values"]), 1e-12, "head output = weighted sum of values")
    ln = r["ln"]
    x = np.array(ln["x"])
    close(ln["mu"], x.mean(), 1e-12, "layer norm mean"); close(ln["v"], x.var(), 1e-12, "layer norm variance (divisor d)")
    close(ln["y"], (x - x.mean()) / np.sqrt(x.var() + 1e-5) * np.array(r["g"]) + np.array(r["b"]), 1e-12, "layer norm output")
    W2 = np.array(r["W2"]).reshape(r["d"], r["F"])
    mlp = r["mlp"]
    for u in mlp["top"]:
        close(u["push"], np.linalg.norm(u["act"] * W2[:, u["u"]]), 1e-12, "a unit's push on the stream")
        close(u["act"], 0.5 * u["pre"] * (1 + np.tanh(np.sqrt(2 / np.pi) * (u["pre"] + 0.044715 * u["pre"] ** 3))), 1e-12, "GELU")
    pushes = [u["push"] for u in mlp["top"]]
    assert pushes == sorted(pushes, reverse=True), "top units sorted by their push"
    res = r["res"]
    close(np.sum([s["added"] for s in res], axis=0), r["xL"], 1e-9, "the residual stream is the sum of everything added")
    close(res[0]["vec"], r["x0"], 1e-12, "the stream starts at the embedding")
    hs = r["hs"]
    close(np.sum([h["proj"] for h in hs["heads"]], axis=0) + np.array(hs["bias"]), hs["attOut"], 1e-9, "the head shares through W_O add up to the attention output")


# ---------- the explain modes: Inside a block, Why this token (logit lens, frozen-scale attribution), Guess first ----------

def np_parts(ids):
    """The forward pass again in NumPy, keeping what every sublayer adds to the stream."""
    W, T = weights()
    c = W["config"]
    d, H, L = c["d"], c["heads"], c["layers"]
    dk, n = d // H, len(ids)
    X = T["tok"][ids] + T["pos"][:n]
    mask = np.tril(np.ones((n, n))) > 0
    out = {"x0": X, "blocks": []}
    for l in range(L):
        p = lambda k: T[f"L{l}.{k}"]
        A = ln(X, p("ln1.g"), p("ln1.b"))
        Q, K, V = A @ p("Wq").T + p("bq"), A @ p("Wk").T + p("bk"), A @ p("Wv").T + p("bv")
        att, heads = [], []
        for h in range(H):
            sl = slice(h * dk, (h + 1) * dk)
            a = softmax(np.where(mask, Q[:, sl] @ K[:, sl].T / np.sqrt(dk), -np.inf))
            att.append(a)
            heads.append(a @ V[:, sl])
        Hc = np.concatenate(heads, axis=1)
        att_out = Hc @ p("Wo").T + p("bo")
        xmid = X + att_out
        A2 = ln(xmid, p("ln2.g"), p("ln2.b"))
        pre = A2 @ p("W1").T + p("b1")
        mlp = gelu(pre) @ p("W2").T + p("b2")
        out["blocks"].append(dict(xin=X, A=A, Q=Q, K=K, V=V, att=att, heads=Hc, att_out=att_out, xmid=xmid, A2=A2, pre=pre,
                                  act=gelu(pre), mlp=mlp, xout=xmid + mlp, Wo=p("Wo")))
        X = xmid + mlp
    out["xL"] = X
    out["logits"] = ln(X, T["lnf.g"], T["lnf.b"]) @ T["tok"].T
    return out, T, dk


def np_order(z):
    return sorted(range(len(z)), key=lambda v: (-z[v], v))


MODE_PROMPTS = ["The attention weights of each head", "Gradient descent moves the weights downhill, one small step at a time, " * 4]


def test_top_tokens_and_rival(js):
    for pr in MODE_PROMPTS:
        r = js(LOAD + f"""const f = A.forward(m, A.windowIds(tk.encode({json.dumps(pr)}), m.cfg.T)), i = f.n - 1, z = A.logitsAt(f, i);
out = {{ids: f.ids, top: A.topTokens(z, 5), rival0: A.rivalOf(z, A.topTokens(z, 1)[0].id), rival3: A.rivalOf(z, A.topTokens(z, 3)[2].id)}};""")
        ref, _, _ = np_parts(r["ids"])
        z = ref["logits"][-1]
        order, p = np_order(z), softmax(z)
        assert [t["id"] for t in r["top"]] == order[:5], "Guess first offers the model's five highest logits"
        assert [t["rank"] for t in r["top"]] == [1, 2, 3, 4, 5], "ranks"
        close([t["p"] for t in r["top"]], p[order[:5]], 1e-9, "their probabilities at T = 1 (the answer's bars)")
        assert r["rival0"] == order[1] and r["rival3"] == order[0], "the rival is the best other token"


def test_explain_block_numbers(js):
    pr = MODE_PROMPTS[1]
    r = js(LOAD + f"""const f = A.forward(m, A.windowIds(tk.encode({json.dumps(pr)}), m.cfg.T)), Q = [[0, 0], [1, 7], [2, f.n - 1], [3, f.n - 1], [3, 20]];
const vec = (X, i) => Array.from(X.subarray(i * f.d, (i + 1) * f.d));
out = {{ids: f.ids, b: Q.map(([l, i]) => A.explainBlock(m, f, l, i)),
       strips: Q.map(([l, i]) => {{ const L = f.layers[l]; return [vec(L.xin, i), vec(L.attOut, i), vec(L.mlpOut, i), vec(L.xout, i)]; }})}};""")
    ref, T, dk = np_parts(r["ids"])
    nm = np.linalg.norm
    for b in r["b"]:
        l, i = b["l"], b["i"]
        B = ref["blocks"][l]
        close(b["xin"], nm(B["xin"][i]), 1e-9, f"‖x in‖ block {l + 1}")
        for site, X in (("ln1", B["xin"]), ("ln2", B["xmid"])):
            close(b[site]["mu"], X[i].mean(), 1e-9, f"{site} mean")
            close(b[site]["sigma"], np.sqrt(X[i].var() + 1e-5), 1e-9, f"{site} scale σ")
        close(b["ln1"]["out"], nm(B["A"][i]), 1e-9, "‖LN1 out‖")
        close(b["ln2"]["out"], nm(B["A2"][i]), 1e-9, "‖LN2 out‖")
        close([b["q"], b["k"], b["v"]], [nm(B["Q"][i]), nm(B["K"][i]), nm(B["V"][i])], 1e-9, "‖q‖, ‖k‖, ‖v‖")
        for h, hd in enumerate(b["heads"]):
            sl = slice(h * dk, (h + 1) * dk)
            row = B["att"][h][i, :i + 1]
            assert hd["top"] == int(np.argmax(row)), f"block {l + 1} head {h + 1}: the key it attends to most"
            close(hd["w"], row.max(), 1e-12, "its weight")
            close([hd["q"], hd["k"], hd["v"]], [nm(B["Q"][i, sl]), nm(B["K"][i, sl]), nm(B["V"][i, sl])], 1e-9, "per-head q, k, v")
            close(hd["out"], nm(B["heads"][i, sl]), 1e-9, "‖head output‖")
            close(hd["proj"], nm(B["Wo"][:, sl] @ B["heads"][i, sl]), 1e-9, "‖W_O share of the head‖")
        close(b["cat"], nm(B["heads"][i]), 1e-9, "‖concatenated heads‖")
        close([b["attOut"], b["xMid"], b["mlpOut"], b["xout"]], [nm(B["att_out"][i]), nm(B["xmid"][i]), nm(B["mlp"][i]), nm(B["xout"][i])], 1e-9, "norms on the stream")
        close([b["pre"], b["hidden"]], [nm(B["pre"][i]), nm(B["act"][i])], 1e-9, "MLP hidden norms")
        assert b["active"] == int((B["act"][i] > 0).sum()), "units > 0 after GELU"
        close(b["cat"] ** 2, sum(hd["out"] ** 2 for hd in b["heads"]), 1e-9, "the concatenation card: ‖c‖² = sum of ‖o_h‖²")
    # the strips under the block diagram: x in + attention + MLP = x out, drawn from the JS forward pass
    for b, s in zip(r["b"], r["strips"]):
        l, i = b["l"], b["i"]
        B = ref["blocks"][l]
        xin, att, mlp, xout = (np.array(v) for v in s)
        close(xin + att + mlp, xout, 1e-9, f"block {l + 1}: x in + attention + MLP = x out")
        close([xin, att, mlp, xout], [B["xin"][i], B["att_out"][i], B["mlp"][i], B["xout"][i]], 1e-9, "the four strips match NumPy")


def test_logit_lens(js):
    for pr in MODE_PROMPTS:
        r = js(LOAD + f"""const f = A.forward(m, A.windowIds(tk.encode({json.dumps(pr)}), m.cfg.T)), P = [f.n - 1, Math.floor(f.n / 2)];
out = {{ids: f.ids, L: P.map(i => {{ const z = A.logitsAt(f, i), t = A.topTokens(z, 3)[2].id; return {{i, t, rows: A.lens(m, f, i, {{target: t, top: 5}})}}; }})}};""")
        ref, T, _ = np_parts(r["ids"])
        for o in r["L"]:
            i, t, rows = o["i"], o["t"], o["rows"]
            states, s = [ref["x0"][i]], ref["x0"][i]
            for B in ref["blocks"]:
                s = s + B["att_out"][i]; states.append(s)
                s = s + B["mlp"][i]; states.append(s)
            assert len(rows) == len(states) == 1 + 2 * len(ref["blocks"]), "one lens row per sublayer, plus the embedding"
            for k, (row, x) in enumerate(zip(rows, states)):
                z = (ln(x[None, :], T["lnf.g"], T["lnf.b"]) @ T["tok"].T)[0]
                p, order = softmax(z), np_order(z)
                assert [u["id"] for u in row["top"]] == order[:5], f"lens row {k}: top tokens"
                close([u["p"] for u in row["top"]], p[order[:5]], 1e-9, f"lens row {k}: probabilities")
                close(row["target"]["p"], p[t], 1e-9, f"lens row {k}: p(target)")
                assert row["target"]["rank"] == order.index(t) + 1, f"lens row {k}: rank of the target"
                close(row["sigma"], np.sqrt(x.var() + 1e-5), 1e-9, f"lens row {k}: its own scale σ")
            last = (ln(states[-1][None, :], T["lnf.g"], T["lnf.b"]) @ T["tok"].T)[0]
            close(last, ref["logits"][i], 1e-9, "the stream after the last MLP is the stream the model reads")
            close([u["p"] for u in rows[-1]["top"]], softmax(ref["logits"][i])[np_order(ref["logits"][i])[:5]], 1e-9, "the last lens row is the model's own output")


def test_frozen_scale_attribution_adds_up(js):
    for pr in MODE_PROMPTS:
        r = js(LOAD + f"""const f = A.forward(m, A.windowIds(tk.encode({json.dumps(pr)}), m.cfg.T)), P = [f.n - 1, 3];
out = {{ids: f.ids, R: P.map(i => {{ const z = A.logitsAt(f, i), tt = A.topTokens(z, 4); return {{i, a: A.attribution(m, f, i, tt[0].id), b: A.attribution(m, f, i, tt[3].id), c: A.attribution(m, f, i, tt[1].id, tt[2].id)}}; }})}};""")
        ref, T, _ = np_parts(r["ids"])
        g, b = T["lnf.g"], T["lnf.b"]
        for o in r["R"]:
            i = o["i"]
            z = ref["logits"][i]
            order = np_order(z)
            sigma = np.sqrt(ref["xL"][i].var() + 1e-5)
            added = [ref["x0"][i]] + [u for B in ref["blocks"] for u in (B["att_out"][i], B["mlp"][i])]
            for key, (t, rv) in (("a", (order[0], order[1])), ("b", (order[3], order[0])), ("c", (order[1], order[2]))):
                a = o[key]
                assert a["t"] == t and a["r"] == rv, f"target and rival ({key})"
                e = T["tok"][t] - T["tok"][rv]
                parts = [float((g * (u - u.mean()) / sigma) @ e) for u in added]
                close([p["value"] for p in a["parts"]], parts, 1e-9, f"each sublayer's share with σ frozen ({key})")
                close(a["bias"], b @ e, 1e-9, "the final layer norm's bias term")
                close(a["sigma"], sigma, 1e-12, "σ is the final layer norm's actual scale")
                close(sum(parts) + b @ e, z[t] - z[rv], 1e-9, f"NumPy: the shares add up to the logit gap ({key})")
                close(a["total"], a["gap"], 1e-9, f"JS: the shares add up to the logit gap ({key})")
                close(a["gap"], z[t] - z[rv], 1e-9, "the gap is the model's own logit difference")


# ---------- chances, repeated runs and the ready-made scenarios (what each text claims, on the shipped weights) ----------
def scen(js, key, extra="{}"):
    """Every version of a scenario: its settings, prompt ids, token texts and result (with the text it writes, if it writes)."""
    return js(LOAD + f"""const s = A.scenario({json.dumps(key)}); out = {{}};
s.variants.forEach((v, i) => {{ const o = A.scenarioSet(s, i), ids = tk.encode(o.pr), txt = s.N ? A.generate(m, ids, s.N, {{temperature: o.t, topK: o.k, topP: o.tp, avoid: o.nr === '1'}}, o.seed) : ids;
  out[v.key] = Object.assign({{o, ids, ban: o.nr === '1' ? Array.from(A.repeats(tk, ids)) : [], str: ids.map(t => tk.strs[t]), r: A.scenarioResult(m, s, o, txt)}}, ({extra})); }});""")


def test_chances_and_perplexity_match_numpy(js):
    for pr in ["The model learns the weights from the training data.", "data. the training weights from the learns model The", "We compare"]:   # (one token alone has no perplexity)
        r = js(LOAD + f"const f = A.forward(m, tk.encode({json.dumps(pr)})); out = Object.assign({{ids: Array.from(f.ids)}}, A.chances(f));")
        z = np_parts(r["ids"])[0]["logits"]
        p = [softmax(z[i])[t] for i, t in enumerate(r["ids"][1:])]
        assert r["p"][0] is None, "nothing stands before the first token"
        close(r["p"][1:], p, 1e-9, "the chance of every token before it is read")
        assert abs(r["perplexity"] / np.exp(-np.mean(np.log(p))) - 1) < 1e-9, "perplexity = e^(average surprise)"


def test_repeated_runs_match_python(js):
    rng = np.random.default_rng(2)
    L = [rng.integers(0, 3, size=n).tolist() for n in (0, 3, 4, 20, 60)] + [[1, 2, 3, 4, 9, 1, 2, 3, 4]]
    r = js(f"out = {json.dumps(L)}.map(q => [A.repeatMarks(q), A.repeated(q, 2)]);")
    for q, (marks, share) in zip(L, r):
        runs = [tuple(q[i - 3:i + 1]) if i >= 3 else None for i in range(len(q))]
        ref = [w is not None and w in runs[:i] for i, w in enumerate(runs)]
        assert marks == ref, "a token is marked when it ends a run of four seen before"
        assert abs(share - (np.mean(ref[2:]) if len(q) > 2 else 0)) < 1e-12, "share from a position on"
    assert r[-1][0] == [False] * 8 + [True]


def test_scenario_pieces(js):
    r = scen(js, "pieces")
    assert [r[k]["r"]["n"] for k in ("word", "rare", "caps", "digits")] == [1, 4, 7, 4]
    assert "".join(r["digits"]["str"][-4:]).strip() == "2048" or r["digits"]["str"][-4:] == [" 2", "0", "4", "8"], "one token per digit"
    assert not set(r["word"]["r"]["word"]) & set(r["caps"]["r"]["word"]), "capitals share no token with the small word"
    assert all(len(s.strip()) == 1 for s in r["caps"]["str"][-7:]), "a chain of single letters"


def test_scenario_context(js):
    r = scen(js, "context")
    assert len({r[k]["ids"][-1] for k in r}) == 1 and r["one"]["str"][-1] == " and", "all prompts end with the same token"
    assert r["weak"]["r"]["p"] < 0.10, "no token gets 10%"
    assert 0.75 < r["one"]["r"]["p"] < 0.85, "about 8 of 10"
    assert r["list"]["r"]["p"] > 0.9
    top = js(LOAD + f"out = [{r['one']['r']['id']}, {r['list']['r']['id']}].map(t => tk.strs[t]);")
    assert top == [" rec", " values"], "the start of “recall”, and the third of the list"


def test_scenario_heads(js):
    r = scen(js, "heads")
    assert r["prev"]["r"]["share"] > 0.6 and r["wide"]["r"]["share"] < 0.2
    H = np.array(r["prev"]["r"]["heads"])
    ref = [[np.mean(np.diagonal(a, -1)) for a in B["att"]] for B in np_parts(r["prev"]["ids"])[0]["blocks"]]
    close(H, ref, 1e-9, "the average share of the token before, for all 16 heads")
    assert (np.argwhere(H > 0.5)[:, 0] == 0).all(), "every head that mostly reads the token before is in block 1"
    assert r["prev"]["r"]["share"] == H[0, 0] and r["wide"]["r"]["share"] == H[3, 2]


def test_scenario_temperature(js):
    r = scen(js, "temp")
    z = np_parts(r["one"]["ids"])[0]["logits"][-1]
    for k, T in (("cold", 0.3), ("one", 1), ("hot", 2)):
        p = np_dist(z, T, 0, 1, r[k]["ban"])
        o = np_order(z)
        assert [t for t, _ in r[k]["r"]["top"]] == o[:3], "the order never changes"
        close([q for _, q in r[k]["r"]["top"]], p[o[:3]], 1e-9, f"probabilities at T={T}")
        close(r[k]["r"]["rest"], 1 - p[o[:3]].sum(), 1e-9, "all the others")
    assert r["cold"]["r"]["p"] > 0.85, "the favorite takes almost everything"
    assert r["one"]["r"]["top"][1][1] > 0.2 and r["one"]["r"]["top"][2][1] < 0.12, "two favorites at T = 1"
    assert r["hot"]["r"]["rest"] > 0.75, "unlikely tokens win most of the draws at T = 2"
    p = np.sort(np_dist(z, 2, 0, 1))[::-1]
    assert (np.cumsum(p) < 0.95).sum() > 200, "hundreds of tokens share them"


def test_scenario_cuts(js):
    r = scen(js, "cuts")
    assert [r[k]["r"]["kept"] for k in ("openk", "openp", "surek", "surep")] == [5, 131, 5, 1]
    for k in r:
        o = r[k]["o"]
        f = np_dist(np_parts(r[k]["ids"])[0]["logits"][-1], o["t"], o["k"], o["tp"], r[k]["ban"])
        assert int((f > 0).sum()) == r[k]["r"]["kept"], f"kept tokens ({k})"
    p = softmax(np_parts(r["surep"]["ids"])[0]["logits"][-1])
    assert p.max() > 0.9 and np.sort(p)[-5:-2].max() < 0.01, "one token fits; the others make no sense"


def test_scenario_loops(js):
    r = js(LOAD + """const s = A.scenario('loop'); out = {};
s.variants.forEach((v, i) => { const o = A.scenarioSet(s, i), p = tk.encode(o.pr); out[v.key] = [5, 1, 2, 3, 4].map(q => { const g = A.generate(m, p, s.N, {temperature: o.t, topK: o.k, topP: o.tp, avoid: o.nr === '1'}, q); return [A.scenarioResult(m, s, o, g).share, g.slice(p.length).map(t => tk.strs[t]).join('')]; }); });""")
    import glob, re
    known = set()
    for f in glob.glob(os.path.join(ROOT, "site", "lectures", "ch*", "*.html")):
        known |= set(re.findall(r"[a-z]+", open(f, encoding="utf-8").read().lower()))
    odd = {k: [np.mean([w not in known for w in re.findall(r"[a-z]{4,}", t.lower())[:-1] or ["the"]]) for _, t in r[k]] for k in r}   # the last word may be cut off
    assert min(q[0] for q in r["greedy"]) > 0.5, "greedy: more than half is repeated, whatever the seed"
    assert max(q[0] for q in r["hot"]) == 0, "no loops at T = 2"
    assert max(q[0] for q in r["fix"]) < 0.1, "hardly any loops"
    assert max(q[0] for q in r["avoid"]) == 0, "no loop with the rule, also at T = 0"
    assert min(odd["hot"]) > 0.15 and np.mean(odd["hot"]) > 0.3, f"many made-up words at T = 2: {odd['hot']}"
    assert np.mean(odd["fix"]) < 0.05, f"real words with the fix: {odd['fix']}"


def test_scenario_surprise(js):
    r = scen(js, "surprise")
    P = {k: r[k]["r"]["perplexity"] for k in r}
    assert P["known"] < 15 and P["mixed"] > 10 * P["known"] and P["other"] > 10 * P["known"]
    words = lambda k: sorted("".join(r[k]["str"]).replace(".", " ").split())
    assert words("known") == words("mixed"), "the same words"
    assert np.mean([p >= 0.02 for p in r["known"]["r"]["p"][1:]]) > 0.5, "most tokens are no surprise"
    assert np.mean([p < 0.02 for p in r["mixed"]["r"]["p"][1:]]) > 0.5, "the mixed text turns red"


def test_what_the_tower_in_world_of_neurons_shows(js):
    """World of neurons, mode Transformer (world-words.js): the sums at every plus, the normalizing, the shares and the last row."""
    r = js("const m = A.load(require(" + json.dumps(WFILE) + """)); out = ['A large language model predicts the next', 'The learning rate is too'].map(t => { const f = A.forward(m, m.tokenizer.encode(t)), a = x => Array.from(x);
      return { n: f.n, ids: a(f.ids), E: a(f.E), P: a(f.P), x0: a(f.x0), logits: a(A.logitsAt(f, f.n - 1)), top: A.topTokens(A.logitsAt(f, f.n - 1), 8), lens: A.lens(m, f, f.n - 1, { top: 1 }).filter(s => s.part === 'mlp').map(s => s.top[0]),
        L: f.layers.map(b => ({ xin: a(b.xin), att: a(b.attOut), mid: a(b.xMid), mlp: a(b.mlpOut), out: a(b.xout), XH: a(b.ln1.XH), Q: a(b.Q), K: a(b.K), A: b.att.map(a) })) }; });""")
    for f in r:
        n = f["n"]; close(np.add(f["E"], f["P"]), f["x0"], 1e-5, "embedding + position")
        before = f["x0"]
        for b in f["L"]:
            close(b["xin"], before, 1e-5, "a block starts with what the last one left"); before = b["out"]
            close(np.add(b["xin"], b["att"]), b["mid"], 1e-4, "shortcut after attention"); close(np.add(b["mid"], b["mlp"]), b["out"], 1e-4, "shortcut after feed-forward")
            xh = np.reshape(b["XH"], (n, -1)); assert np.abs(xh.mean(1)).max() < 1e-4 and np.abs(xh.std(1) - 1).max() < 0.01, "average 0, spread 1"
            Q, K = (np.reshape(b[k], (n, 4, 32)) for k in "QK")
            for h in range(4):
                S = Q[:, h] @ K[:, h].T / np.sqrt(32); S[np.triu_indices(n, 1)] = -np.inf; P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
                close(np.reshape(b["A"][h], (n, n)), P, 1e-4, "shares = softmax of q.k / sqrt(32), later pieces hidden")
        z = np.array(f["logits"]); p = np.exp(z - z.max()); p /= p.sum(); o = np.argsort(-p)[:8]
        assert [t["id"] for t in f["top"]] == o.tolist(); close([t["p"] for t in f["top"]], p[o], 1e-5, "probabilities")
        assert len(f["lens"]) == 4 and f["lens"][-1]["id"] == o[0] and abs(f["lens"][-1]["p"] - p[o[0]]) < 1e-5, "after block 4 it says what the output layer says"


def test_the_picture_shows_the_numbers_of_the_forward_pass(js):
    """gpt-flow.js draws the whole model: the percent row of the grid, the "earlier" column and the list must be NumPy's numbers."""
    r = js("""global.window = global.window || {}; const src = require('fs').readFileSync(process.cwd() + '/site/js/play/gpt-flow.js', 'utf8'); (0, eval)(src);
const m = A.load(require(process.cwd() + '/site/js/play/gpt-weights.js')), tk = m.tokenizer, F = window.GPTFlow, texts = ['Gradient descent moves the weights', 'The learning rate decides how far one step of gradient descent moves the weights of the network'];
const get = (s, re) => [...s.matchAll(re)].map(t => t[1]); out = [];
for (const t of texts) for (const W of [1384, 800, 325]) for (const [l, h, back] of [[0, 0, 0], [3, 2, 1], [1, 1, 5]]) {
  const f = A.forward(m, tk.encode(t)), i = f.n - 1 - back, dist = A.distribution(A.logitsAt(f, i), { temperature: 0.8, topK: 5, topP: 0.95 });
  const q = F.draw({ f, W, i, l, h, V: m.cfg.V, name: id => tk.strs[id].replace(/ /g, '·'), dist, pct: p => (100 * p).toFixed(3) + '%', actual: -1, cell: null, loop: '', loopS: '', on: () => false, dim: () => false });
  out.push({ ids: Array.from(f.ids), l, h, i, rows: q.geo.rows, n: get(q.svg, /class="gf-n(?: in)?"[^>]*>(\\d+)</g).map(Number), op: get(q.svg, /class="gf-cell" style="fill-opacity:([\\d.]+)/g).map(Number), list: get(q.svg, /class="gf-pt[^"]*">([^<]+)</g), bad: /NaN|undefined|Infinity/.test(q.svg) });
}""")
    assert len(r) == 18
    for o in r:
        assert not o["bad"], "the picture holds NaN or undefined"
        P = np_forward(o["ids"]); a = P["att"][o["l"]][o["h"]]; rows, i = o["rows"], o["i"]
        assert i in rows, "the selected token is always shown"
        first = next(k for k in rows if k >= 0)
        def share(k, j): return a[k][j] if j >= 0 else a[k][:first].sum()
        want = [share(i, j) for j in rows if j <= i]
        assert abs(sum(want) - 1) < 1e-9, "the row adds up to all of the attention"
        if o["n"]: assert o["n"] == [int(np.floor(100 * w + 0.5)) for w in want], f"percent row {o['n']}"
        cells = [share(k, j) for k in rows if k >= 0 for j in rows if j <= k]
        close(o["op"], [0.05 + 0.95 * c ** 0.6 for c in cells], 0.0051, "the color of every cell")
        d = np_dist(P["logits"][i], 0.8, 5, 0.95); kept = np.sort(d[d > 0])[::-1]
        assert len(o["list"]) == 11 and [t for t in o["list"] if t != "cut"] == [f"{100 * v:.3f}%" for v in kept], "the list of next tokens"


def test_avoid_repeats(js):
    """The rule behind "Avoid repeats", rebuilt here: same tokens left out, no loops, no broken words, and the cuts work on what is left."""
    import re
    r = js(LOAD + """const run = (p, o, s) => { const ids = Array.from(tk.encode(p)), n = ids.length, all = A.generate(m, ids, 32, o, s); return { n, all, strs: all.map(i => tk.strs[i]), bans: all.map((_, k) => Array.from(A.repeats(tk, all.slice(0, k + 1)))) }; };
out = { free: A.FREE, def: A.SCN_DEF, vocab: tk.strs, on: [], off: run('The loss is', { temperature: 0 }, 1) };
for (const p of ['The loss is', 'Gradient descent moves the weights', 'Overfitting means that the model']) for (const [t, s] of [[0, 1], [0.3, 2]]) out.on.push(run(p, { temperature: t, topK: 40, topP: 0.95, avoid: true }, s));
const f = A.forward(m, tk.encode('The loss is the same as the')), z = A.logitsAt(f, f.n - 1), ban = A.repeats(tk, f.ids); out.z = z; out.ban = Array.from(ban);
out.D = [[0.8, 5, 0.9], [0, 0, 1], [1, 0, 1]].map(([t, k, p]) => { const D = A.distribution(z, { temperature: t, topK: k, topP: p, ban }); return { t, k, p, final: D.final, top: D.top, n: D.nKept }; });""")
    assert r["free"]["t"] == 0.3 and r["free"]["nr"] == "1" and r["def"]["nr"] == "1" and r["def"]["t"] == 0.8
    V = r["vocab"]; short = set("the and for not are has can its you one all two but was how".split())
    def rule(ids):
        s = len(ids)
        while s and not re.search(r"[.?!]", V[ids[s - 1]]): s -= 1
        out = {i for i in ids[s:] if re.match(r" [A-Za-z]{3,}", V[i]) and V[i][1:] not in short}
        if s < len(ids) and re.fullmatch(r" [A-Za-z]", V[ids[-1]]): out |= {ids[k + 1] for k in range(s, len(ids) - 1) if ids[k] == ids[-1] and re.match(r"[a-z]", V[ids[k + 1]])}
        return out | {ids[k] for k in range(2, len(ids)) if ids[k - 2:k] == ids[-2:] and re.match(r" |[^A-Za-z0-9 ]", V[ids[k]])}
    share = lambda o: sum(o["all"][k - 3:k + 1] in [o["all"][q - 3:q + 1] for q in range(3, k)] for k in range(o["n"], len(o["all"]))) / 32
    assert share(r["off"]) > 0.25, "without the rule this prompt loops"
    for o in r["on"]:
        assert share(o) < 0.07, "no loops with the rule"
        for k in range(o["n"] - 1, len(o["all"])): assert set(o["bans"][k]) == rule(o["all"][:k + 1])
        for k in range(o["n"], len(o["all"])): assert o["all"][k] not in o["bans"][k - 1], "a token that was left out is never drawn"
    z = np.array(r["z"]); ban = r["ban"]; assert len(ban) >= 2
    for d in r["D"]:
        assert all(d["final"][i] == 0 for i in ban); left = z.copy(); left[ban] = -np.inf
        assert d["top"] == int(np.argmax(left))
        if d["t"] == 0: assert d["n"] == 1 and d["final"][d["top"]] == 1; continue
        if d["p"] == 1: close(d["final"], softmax(left / d["t"]), 1e-9, "the rest is rescaled")
        else: close(d["final"], np_dist(np.where(np.isfinite(left), left, -1e9), d["t"], d["k"], d["p"]), 1e-9, "the cuts work on what is left")


def test_split_examples(js):
    """The examples of the card on byte-pair encoding: a first word has no space, and a rarer word stays in pieces."""
    r = js(LOAD + "out = ['The learning rate is too', 'We say The'].map(t => Array.from(tk.encode(t)).map(i => tk.strs[i]));")
    assert r[0] == ["T", "he", " learning", " r", "ate", " is", " to", "o"] and r[1][-1] == " The"
    r = js(LOAD + "out = [' gradient', 'gradient', ' Gradient', 'Gradient'].map(t => tk.encodeChunk(t).map(i => tk.strs[i]));")
    assert r[0] == [" gradient"] and all(len(x) == 3 for x in r[1:]), f"only the small word with its space has a token of its own: {r}"


def test_origin_numbers(js):
    """The comparison with GPT-2 small: its weight count follows from its published configuration, and the same rule gives ours."""
    count = lambda V, T, d, L: V * d + T * d + L * (4 * d * d + 4 * d + 8 * d * d + 5 * d + 4 * d) + 2 * d
    src = open(os.path.join(ROOT, "site", "js", "play", "gpt.js"), encoding="utf-8").read()
    g = {k: int(v) for k, v in re.findall(r"(\w): (\d+)", re.search(r"const GPT2 = \{(.*?)\}", src).group(1))}
    assert g == {"V": 50257, "T": 1024, "d": 768, "L": 12, "H": 12, "n": count(50257, 1024, 768, 12)}
    c = js(LOAD + "out = [m.cfg.V, m.cfg.T, m.cfg.d, m.cfg.L, m.nParams];")
    assert count(*c[:4]) == c[4], "the same design: the same rule counts the weights of this model"
