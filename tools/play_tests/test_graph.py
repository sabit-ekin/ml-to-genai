"""Graph neural network lab (site/js/play/graph-algo.js, on top of section 9.3's C10 in site/js/widgets-ch09.js).
References: NumPy matrix products built here from edge lists, closed forms (a three-node path, an isolated node),
numpy.linalg.eigh for the deep limit, central differences for the gradients, scipy for the loss, and the numbers
printed in section 9.3. The last tests check the claims made in the lab's text and guess cards."""
import json
import numpy as np
from scipy.special import log_softmax, softmax


def ahat(n, edges):
    """D^(-1/2) (A + I) D^(-1/2) from an edge list, in matrix form."""
    A = np.eye(n)
    if len(edges):
        u, v = np.array(edges).T
        A[u, v] = A[v, u] = 1
    r = 1 / np.sqrt(A.sum(1))
    return np.diag(r) @ A @ np.diag(r)


def random_graphs(k=12, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        n = int(rng.integers(2, 13))
        iu = np.argwhere(np.triu(np.ones((n, n)), 1))
        e = iu[rng.random(len(iu)) < rng.uniform(0.05, 0.6)]
        out.append((n, e.tolist(), rng.normal(size=n).round(3).tolist()))
    return out


def test_three_node_path_closed_form(js):
    r = js("const g = A.load('path3'), S = A.matrix('gcn', 3, g.edges, true); out = { S, m: A.messages(S, g.x, 1), y: A.layers(S, g.x, 1)[1] };")
    s = 1 / np.sqrt(6)
    assert np.allclose(r["S"], [[.5, s, 0], [s, 1 / 3, s], [0, s, .5]], atol=1e-14), r["S"]
    # the first guess question: all ones, and the middle node goes above 1; its weights do not add to 1
    assert abs(r["y"][1] - (1 / 3 + 2 / np.sqrt(6))) < 1e-14 and round(r["y"][1], 3) == 1.150
    assert abs(r["m"]["wsum"] - 1.1498) < 1e-4 and abs(r["y"][0] - (0.5 + s)) < 1e-14 and r["y"][0] < 1


def test_matrices_and_messages_match_numpy(js):
    G = random_graphs()
    r = js(f"out = {json.dumps(G)}.map(([n, e, x]) => ['gcn', 'mean', 'sage'].map(k => {{ const S = A.matrix(k, n, e, true); return {{ S, H: A.layers(S, x, 3), sums: x.map((_, i) => A.messages(S, x, i).sum) }}; }}))")
    for (n, e, x), got in zip(G, r):
        A = (ahat(n, e) > 0).astype(float)
        N = A - np.eye(n)
        d = N.sum(1)
        nb = np.where(d[:, None] > 0, N / np.maximum(d, 1)[:, None], np.eye(n))      # no neighbor: the node keeps its value
        for S, g in zip((ahat(n, e), A / A.sum(1, keepdims=True), 0.5 * np.eye(n) + 0.5 * nb), got):
            assert np.allclose(g["S"], S, atol=1e-13)
            assert np.allclose(g["sums"], S @ x, atol=1e-12) and np.allclose(g["H"][3], np.linalg.matrix_power(S, 3) @ x, atol=1e-12)
    # without self-loops a node with no neighbor keeps its own value, and the others ignore theirs
    r = js("out = A.matrix('gcn', 3, [[0, 1]], false)")
    assert r == [[0, 1, 0], [1, 0, 0], [0, 0, 1]], r


def test_section_9_3_numbers(js):
    r = js("""const g = A.load('notes'), X = A.GRAPHS.notes.X2, S = A.sparse(A.matrix('gcn', 4, g.edges, true));
      const F = A.forward(S, X, { W1: [[1, -2], [0.5, 1]], b1: [0, 0], W2: [[1, 0]], b2: [0] });
      const e = A.layers(A.matrix('gcn', 4, g.edges, true), [1, 0, 0, 0], 2);
      out = { S: A.matrix('gcn', 4, g.edges, true), P: F.P1, H: F.H1, e, x: A.layers(A.matrix('gcn', 4, g.edges, true), g.x, 1)[1] };""")
    assert np.allclose(np.round(r["S"], 3), [[.333, .333, .289, 0], [.333, .333, .289, 0], [.289, .289, .25, .354], [0, 0, .354, .5]])
    assert np.allclose(np.round(r["P"], 3), [[.622, .622], [.622, .622], [1.246, .539], [1.354, .354]], atol=1.01e-3)
    assert np.allclose(np.round(r["H"], 3), [[0, .933], [0, .933], [.168, 1.162], [.646, 1.030]], atol=1.01e-3)
    assert np.allclose(np.round(r["e"][1], 3), [.333, .333, .289, 0]) and np.allclose(np.round(r["e"][2], 3), [.306, .306, .265, .102])
    assert np.allclose(np.round(r["x"], 2), [.62, .62, 1.25, 1.35]), r["x"]


def test_isolated_node_and_sqrt_degree_eigenvector(js):
    r = js("const S = A.matrix('gcn', 4, [[0, 1], [1, 2]], true), x = [1, -2, 0.5, 7]; out = { S, y: A.layers(S, x, 5)[5] };")
    assert r["S"][3] == [0, 0, 0, 1] and r["y"][3] == 7
    for n, e, _ in random_graphs(8, 3):
        d = 1 + np.bincount(np.array(e, int).ravel(), minlength=n)
        v = np.sqrt(d)
        q = js(f"const S = A.matrix('gcn', {n}, {json.dumps(e)}, true), v = {json.dumps(v.tolist())}; const sp = A.sparse(S); out = {{ y: A.layers(S, v, 1)[1], E: A.energy(sp, v.map(t => [t, -2 * t])), ones: A.energy(sp, v.map(() => [1])), d: A.dt({{ pos: v, edges: {json.dumps(e)} }}) }};")
        assert np.allclose(q["y"], v, atol=1e-12) and q["E"] < 1e-14 and q["d"] == d.tolist()
        # a constant vector has zero energy only when the degrees inside each connected part are equal
        ref = np.ones(n) @ (np.eye(n) - ahat(n, e)) @ np.ones(n) / n
        assert abs(q["ones"] - max(0, ref)) < 1e-12


def test_deep_limit_matches_eigh(js):
    # S^l X → the projection onto the eigenvectors with eigenvalue 1 (one per connected part)
    cases = [(n, e) for n, e, _ in random_graphs(14, 5) if n >= 3]
    parts = set()
    for n, e in cases:
        X = np.random.default_rng(n).normal(size=(n, 2))
        S = ahat(n, e)
        lam, U = np.linalg.eigh(S)
        one = lam > 1 - 1e-9
        P = U[:, one] @ U[:, one].T @ X
        rate = np.abs(lam[~one]).max() if (~one).any() else 0
        r = js(f"const g = {{ pos: {json.dumps([[0, 0]] * n)}, edges: {json.dumps(e)} }}, X = {json.dumps(X.tolist())}; const q = A.limit(g, X), S = A.sparse(A.matrix('gcn', {n}, g.edges, true)); out = {{ H: q.H, k: q.k, eig: A.eigs(g), far: A.propagate(S, X, 4000, 'none', 0)[4000], l5: A.propagate(S, X, 5, 'none', 0)[5], E5: A.energy(S, A.propagate(S, X, 5, 'none', 0)[5]) }};")
        assert r["k"] == one.sum() and np.allclose(r["H"], P, atol=1e-8), (n, e)
        assert np.allclose(r["eig"]["values"], lam[::-1], atol=1e-8) and abs(r["eig"]["rate"] - rate) < 1e-8
        assert np.allclose(r["far"], P, atol=1e-6)
        H5 = np.linalg.matrix_power(S, 5) @ X
        assert np.allclose(r["l5"], H5, atol=1e-12) and abs(r["E5"] - np.trace(H5.T @ (np.eye(n) - S) @ H5) / np.sum(H5 ** 2)) < 1e-12
        parts.add(int(one.sum()))
    assert max(parts) > 1 and min(parts) == 1, parts            # connected and disconnected graphs were both tried


def test_residual_connections(js):
    # from the input: H → α (I − (1 − α) S)^(-1) X, so the energy stays above 0; from the previous layer: only slower
    r = js("""out = ['mix', 'notes', 'two', 'chain', 'star', 'path3'].map(k => { const g = A.load(k), X = A.featC(g, A.GRAPHS[k].X2), S = A.sparse(A.matrix('gcn', g.pos.length, g.edges, true));
      const E = (res, a) => A.propagate(S, X, 400, res, a); const inp = E('input', 0.2);
      return { n: g.pos.length, e: g.edges, X, inp: inp[400], Ei: A.energy(S, inp[32]), En: A.energy(S, E('none', 0)[32]), Ep: A.energy(S, E('prev', 0.5)[32]), Epf: A.energy(S, E('prev', 0.5)[400]), a0: E('input', 0)[7], p7: E('none', 0)[7], H8: E('prev', 0.5)[8] }; });""")
    for q in r:
        S, X, n = ahat(q["n"], q["e"]), np.array(q["X"]), q["n"]
        assert np.allclose(q["inp"], 0.2 * np.linalg.solve(np.eye(n) - 0.8 * S, X), atol=1e-10)
        assert np.allclose(q["H8"], np.linalg.matrix_power(0.5 * (np.eye(n) + S), 8) @ X, atol=1e-12)
        assert q["Ei"] > 0.01 and q["En"] < 1e-3 and q["En"] < q["Ep"] < q["Ei"] and q["Epf"] < 1e-9, q
        assert q["a0"] == q["p7"]


def test_forward_pass_and_loss_match_numpy(js):
    for kind, K in (("two", 2), ("three", 3), ("org", 3)):
        r = js(f"const D = A.makeB({{ kind: '{kind}', seed: 3, mu: 0.3 }}), N = A.initNet(2, A.HID, {K}, 5); const q = s => {{ const L = A.lossGrad(s, D.X, D.y, D.lab, N, true); return {{ P: L.F.P, loss: L.loss, acc: A.accuracy(L.F.P, D.y, D.lab) }}; }}; out = {{ D, N, gcn: q(A.gcnS(D)), mlp: q(A.idS(D.n)) }};")
        D, N = r["D"], {k: np.array(v) for k, v in r["N"].items()}
        X, y, lab = np.array(D["X"]), np.array(D["y"]), np.array(D["lab"])
        for S, got in ((ahat(D["n"], D["edges"]), r["gcn"]), (np.eye(D["n"]), r["mlp"])):
            H = np.maximum(0, S @ X @ N["W1"].T + N["b1"])
            Z = S @ H @ N["W2"].T + N["b2"]
            assert np.allclose(got["P"], softmax(Z, axis=1), atol=1e-12)
            assert abs(got["loss"] + log_softmax(Z, axis=1)[np.arange(len(y)), y][lab].mean()) < 1e-12
            assert abs(got["acc"] - (Z.argmax(1) == y)[~lab].mean()) < 1e-12


def test_gradients_match_central_differences(js):
    r = js("""const res = [];
      for (const kind of ['two', 'three']) for (const net of ['gcn', 'mlp']) {
        const D = A.makeB({ kind, seed: 6, mu: 0.4 }), S = net === 'gcn' ? A.gcnS(D) : A.idS(D.n), N = A.initNet(2, A.HID, D.K, 9), g = A.lossGrad(S, D.X, D.y, D.lab, N).g, h = 1e-5;
        const f = () => A.lossGrad(S, D.X, D.y, D.lab, N, true).loss, test = (arr, gr) => arr.forEach((v, i) => { if (Array.isArray(v)) return test(v, gr[i]); arr[i] = v + h; const a = f(); arr[i] = v - h; const b = f(); arr[i] = v; res.push([gr[i], (a - b) / (2 * h)]); });
        ['W1', 'b1', 'W2', 'b2'].forEach(k => test(N[k], g[k]));
      } out = res;""")
    g, fd = np.array(r).T
    assert len(g) == 2 * (16 + 8 + 16 + 2) + 2 * (16 + 8 + 24 + 3) and np.abs(g).max() > 0.01
    assert np.max(np.abs(g - fd)) < 1e-7, np.max(np.abs(g - fd))


def test_training_is_paired_and_blind_to_test_labels(js):
    r = js("""const run = (D) => { const T = A.newPair(D, 4); const s0 = JSON.stringify([T.A.N, T.B.N]); for (let e = 0; e < 60; e++) A.stepPair(T); return { same0: JSON.stringify(T.A.N) , T, s0 }; };
      const D = A.makeB({ mu: 0.1, seed: 4 }), P = A.newPair(D, 4), a = run(D);
      const D2 = JSON.parse(JSON.stringify(D)); D2.y = D2.y.map((c, i) => (D.lab[i] ? c : 1 - c)); const b = run(D2);
      const D3 = A.makeB({ mu: 0.8, seed: 4 }), c = run(D3);
      out = { init: JSON.stringify(P.A.N) === JSON.stringify(P.B.N), labels: JSON.stringify(a.T.A.N) === JSON.stringify(b.T.A.N) && JSON.stringify(a.T.B.N) === JSON.stringify(b.T.B.N),
        mlp: JSON.stringify(a.T.B.hist) === JSON.stringify(c.T.B.hist), gcn: JSON.stringify(a.T.A.hist) === JSON.stringify(c.T.A.hist), X: JSON.stringify(D.X) === JSON.stringify(D3.X) && JSON.stringify(D.lab) === JSON.stringify(D3.lab), l0: a.T.A.hist[0].loss, l1: a.T.A.hist[60].loss, m1: a.T.B.hist[60].loss };""")
    assert r["init"], "A and B must start from the same weights"
    assert r["labels"], "the labels of the test nodes changed the training"
    assert r["mlp"] and r["X"] and not r["gcn"], "the mixing slider must leave the MLP run unchanged"
    assert r["l1"] < 0.5 * r["l0"] and r["m1"] < r["l0"]


def test_made_up_graphs(js):
    r = js("""const o = []; for (const kind of ['two', 'three', 'org']) for (const mu of [0, 0.3, 0.7, 1]) for (const nl of [2, 8]) for (let seed = 1; seed <= 6; seed++) { const D = A.makeB({ kind, mu, nl, seed, deg: 2 + seed % 5 }); o.push({ kind, mu, nl, n: D.n, K: D.K, e: D.edges, y: D.y, lab: D.lab, hom: D.hom, pos: D.pos }); } out = o;""")
    cross = {}
    for D in r:
        y, lab = np.array(D["y"]), np.array(D["lab"])
        e = np.array(D["e"])
        assert (e[:, 0] != e[:, 1]).all() and len({tuple(sorted(t)) for t in D["e"]}) == len(e), "self-edges or duplicates"
        assert len(np.unique(e)) == D["n"], "a node without an edge"
        assert all(lab[y == c].sum() == D["nl"] for c in range(D["K"]))
        assert abs(D["hom"] - (y[e[:, 0]] == y[e[:, 1]]).mean()) < 1e-12
        assert np.min(D["pos"]) >= 0 and np.max(D["pos"]) <= 1
        cross.setdefault((D["kind"], D["mu"]), []).append(1 - D["hom"])
    for (kind, mu), v in cross.items():
        assert abs(np.mean(v) - mu) < 0.08, (kind, mu, np.mean(v))


def test_graph_edits_and_links(js):
    r = js("""let g = A.load('mix'); const s = A.encode(g), back = A.decode(s); const S0 = A.matrix('gcn', 7, g.edges, true), e2 = A.toggleEdge(g.edges, 0, 1), S1 = A.matrix('gcn', 7, e2, true);
      let big = g; for (let i = 0; i < 20; i++) big = A.addNode(big, A.freeSpot(big), 1); let small = big; for (let i = 0; i < 30; i++) small = A.removeNode(small, 0);
      const rm = A.removeNode(g, 2);
      out = { back, g, off: A.toggleEdge(e2, 1, 0), w: [S0[2][0], S1[2][0]], big: big.pos.length, small: small.pos.length, rm, spot: A.freeSpot(g),
        bad: ['', 'x', '1.2~~0', '1.2.3_4.5.6~0.5~0', '1.2.3_4.5.6~0.0~0', '1.2.3~~0', '1.2.3_1e9.2.3~~0', null].map(A.decode), clamp: A.decode('500.-9.99_1.1.1~0.1_1.0~9') };""")
    assert r["back"] == r["g"] and r["off"] == r["g"]["edges"]
    # "Things to try" and the guess card: a new edge at a neighbor makes that neighbor's message to node 3 lighter
    assert np.allclose(r["w"], [1 / np.sqrt(10), 1 / np.sqrt(15)])
    assert r["big"] == 12 and r["small"] == 2 and r["bad"] == [None] * 8
    assert r["clamp"] == {"pos": [[1, 0], [0.01, 0.01]], "x": [3, 0.1], "edges": [[0, 1]], "target": 0}, r["clamp"]
    assert r["rm"]["edges"] == [[2, 3], [2, 4], [3, 4], [3, 5]] and len(r["rm"]["x"]) == 6 and r["rm"]["target"] == 2
    # ends of the sliders and odd graphs: nothing is NaN
    q = js("""const odd = [[2, [], [0, 0]], [3, [[0, 1]], [3, -3, 0]], [12, [], new Array(12).fill(1)]], o = [];
      for (const [n, e, x] of odd) { const g = { pos: x.map((_, i) => [i / 12, 0.5]), edges: e }; for (const k of ['gcn', 'mean', 'sage']) for (const s of [true, false]) o.push(...A.layers(A.matrix(k, n, e, s), x, 6)[6]);
        const S = A.sparse(A.matrix('gcn', n, e, true)), X = A.featC(g); for (const res of ['none', 'input', 'prev']) for (const a of [0, 0.5, 0.9]) { const H = A.propagate(S, X, 32, res, a); o.push(A.energy(S, H[32]), A.meanCos(H[32]), ...H[32].flat()); } o.push(A.eigs(g).rate, ...A.limit(g, X).H.flat()); }
      out = { ok: o.every(v => typeof v === 'number' && isFinite(v)), zero: A.energy([[[0, 1]]], [[0, 0]]) };""")
    assert q["ok"] and q["zero"] in (None, "NaN")


def test_claims_about_mixing(js):
    # 20 graphs per setting, 4 labeled nodes per class, 200 epochs: the numbers quoted in the lab's text
    r = js("""out = {}; for (const kind of ['two', 'three', 'org']) { const ml = {}; out[kind] = A.MIXES.map(mu => { const g = [], m = []; for (let s = 1; s <= 20; s++) { const q = A.sweepOne({ kind }, mu, s, ml[s]); ml[s] = q.mlp; g.push(q.gcn); m.push(q.mlp); } return { mu, g, m }; }); }""")
    mean = {k: {round(q["mu"], 1): (np.mean(q["g"]), np.mean(q["m"]), int(np.sum(np.array(q["g"]) > np.array(q["m"])))) for q in v} for k, v in r.items()}
    two, three, org = mean["two"], mean["three"], mean["org"]
    print("    two:", {k: tuple(round(float(x), 3) for x in v) for k, v in two.items()})
    print("    three:", {k: tuple(round(float(x), 3) for x in v) for k, v in three.items()})
    print("    org:", {k: tuple(round(float(x), 3) for x in v) for k, v in org.items()})
    assert two[0.1][0] > two[0.1][1] + 0.2 and two[0.1][2] >= 18                    # neighbors agree: the GCN wins clearly
    assert all(two[m][0] < two[m][1] for m in (0.5, 0.6, 0.7))                       # neighbors say nothing or mostly disagree: it loses
    assert two[1.0][0] > two[1.0][1] + 0.08 and two[1.0][2] >= 16                    # two classes, always disagree: a pattern again
    assert three[0.1][0] > three[0.1][1] + 0.3 and three[1.0][0] < three[1.0][1]     # three classes: no such recovery here
    assert org[0.1][0] > org[0.1][1] + 0.15 and org[0.9][0] < org[0.9][1]


def test_default_views_of_the_page(js):
    # Part B opens on seed 4, mixing 0.1; Part C on two communities of five; the numbers behind the guess cards
    r = js("""const D = A.makeB({ mu: 0.1, seed: 4 }), T = A.newPair(D, 4); for (let e = 0; e < A.EPOCHS; e++) A.stepPair(T);
      const g = A.load('two'), X = A.featC(g), S = A.sparse(A.matrix('gcn', 10, g.edges, true)), P = A.propagate(S, X, 32, 'none', 0), R = A.propagate(S, X, 32, 'input', 0.2), lim = A.limit(g, X), d = A.dt(g);
      out = { a: T.A.hist[A.EPOCHS].acc, b: T.B.hist[A.EPOCHS].acc, E: [0, 32].map(l => A.energy(S, P[l])), ER: A.energy(S, R[32]), c: [0, 2, 32].map(l => A.meanCos(P[l])), cR: A.meanCos(R[32]), ratio: P[32].map((r, i) => Math.hypot(...r) / Math.sqrt(d[i])), len: P[32].map(r => Math.hypot(...r)) };""")
    assert r["a"] > r["b"] + 0.2, r
    assert r["E"][1] < r["E"][0] / 50 and r["ER"] > 20 * r["E"][1]
    assert r["c"][0] < 0.7 and r["c"][2] > 0.98 and r["cR"] < 0.8
    # 32 layers: the length of an arrow follows √d̃, it is not the same for every node
    # (d̃ runs only from 3 to 5 on this graph, so the lengths may differ by at most √(5/3) − 1 = 29%)
    assert np.ptp(r["ratio"]) < 0.03 * np.mean(r["ratio"]) and np.ptp(r["len"]) > 0.2 * np.mean(r["len"]), r


# ---------- the scenarios: every number in their texts and in the lessons that belong to them ----------
def texts(js):
    """scenario key -> version key -> (its settings, its text)"""
    r = js("out = A.SCENARIOS.map(s => ({ key: s.key, notes: s.notes, v: s.variants.map((v, i) => ({ key: v.key, name: v.name, see: v.see, o: A.settings(A.scenarioSet(s, i)) })) }));")
    return {s["key"]: {v["key"]: (v["o"], v["see"], v["name"]) for v in s["v"]} for s in r}


def test_settings_and_scenarios(js):
    t = texts(js)
    assert len(t) == 10 and all(2 <= len(v) <= 4 for v in t.values())
    for k, v in t.items():
        assert len({json.dumps(o, sort_keys=True) for o, _, _ in v.values()}) == len(v), k + ": two versions are the same"
        assert all(len(n) <= 16 for _, _, n in v.values()), k
    r = js("""out = { d: A.settings({}), bad: A.settings({ p: 'x', g: '__proto__', k: 'constructor', t: '99', L: '-3', d: 'q', mu: '7', sg: 'x', nl: '0', dg: '1e9', sd: '', gc: 'toString', rs: 'z', al: '3', l: 'NaN' }), al: A.settings({ al: '0.33', mu: '0.26' }), many: A.MANY, epochs: A.EPOCHS }; const D = A.makeB({}); out.B = { mu: D.edges.length, nl: D.train / 2 };""")
    # the page opens as before: Part A on the irregular graph with target 4 (counted from 1), Part B at 10% mixing with seed 4, Part C at 32 layers
    assert r["d"] == {"part": "A", "gk": "mix", "tg": r["d"]["tg"], "kind": "gcn", "self": True, "L": 3, "bk": "two", "mu": 0.1, "sig": 0.6, "nl": 4, "deg": 4, "sd": 4, "ck": "two", "res": "input", "al": 0.2, "l": 32}
    assert r["d"]["tg"] == js("out = A.GRAPHS.mix.target;") and r["B"] == {"mu": 120, "nl": 4}
    b = r["bad"]
    assert (b["part"], b["gk"], b["kind"], b["tg"], b["L"], b["bk"], b["mu"], b["sig"], b["nl"], b["deg"], b["sd"], b["ck"], b["res"], b["al"], b["l"]) == ("A", "mix", "gcn", 6, 1, "two", 1, 0.6, 1, 8, 4, "two", "input", 0.9, 32), b
    assert r["al"]["al"] == 0.35 and r["al"]["mu"] == 0.3 and r["many"] == 20


def test_scenarios_of_part_a(js):
    t = texts(js)
    star, chain = [[0, i] for i in range(1, 6)], [[i, i + 1] for i in range(7)]
    run = lambda o: np.array(js(f"const g = A.load('{o['gk']}'); out = A.layers(A.matrix('{o['kind']}', g.pos.length, g.edges, {str(o['self']).lower()}), g.x, {max(o['L'], 6)});"))
    # three rules on a hub that holds 0 with five leaves that hold 1: by hand
    want = {"gcn": 5 / np.sqrt(12), "mean": 5 / 6, "sage": 0.5}
    for k, (o, see, _) in t["rule"].items():
        assert o["gk"] == "star" and abs(run(o)[1][o["tg"]] - want[k]) < 1e-12 and f"{want[k]:.3f}" in see, k
    assert abs(1 / np.sqrt(12) - 0.289) < 5e-4
    # self-loops, against NumPy: without them a swap forever, with them the difference is multiplied by −1/3 per layer and ends at 10/16
    Adj = np.zeros((6, 6)); Adj[0, 1:] = Adj[1:, 0] = 1
    for k, self in (("no", 0), ("yes", 1)):
        W = Adj + self * np.eye(6); W /= W.sum(1, keepdims=True); h = np.array([0, 1, 1, 1, 1, 1.0]); H = [h]
        for _ in range(6): h = W @ h; H.append(h)
        assert np.allclose(run(t["loops"][k][0]), H)
        d = [q[0] - q[1] for q in H]
        assert np.allclose(np.divide(d[1:], d[:-1]), -1 / 3 if self else -1)
        if self: assert abs(H[6][0] - 0.625) < 0.01 and abs(H[6][1] - 0.625) < 0.01 and np.allclose(np.linalg.matrix_power(W, 80) @ H[0], 0.625)
    # one edge per layer, against powers of Â: the first layer with a value is the distance to node 1, and node 8 needs four layers to node 4
    S = ahat(8, chain); x = np.array([1, 0, 0, 0, 0, 0, 0, -1.0])
    for k, (o, _, _) in t["reach"].items():
        H = run(o); i = o["tg"]; assert i == int(k[1]) - 1
        assert np.allclose(H, [np.linalg.matrix_power(S, l) @ x for l in range(7)])
        assert all(H[l][i] == 0 for l in range(i)) and H[i][i] > 0 and all(H[l][i] > 0 for l in range(i, 7))
        assert o["gk"] == "chain" and o["L"] == 6
    from_8 = [np.linalg.matrix_power(S, l)[3, 7] for l in range(6)]
    assert from_8[:4] == [0, 0, 0, 0] and from_8[4] > 0
    # the lesson's question: a triangle ends the swapping without self-loops, a row of nodes does not
    swap = lambda e, n: js(f"out = A.layers(A.matrix('mean', {n}, {e}, false), {[1] + [0] * (n - 1)}, 201).slice(-2);")
    assert np.allclose(*swap([[0, 1], [1, 2], [2, 0], [2, 3]], 4)) and not np.allclose(*swap([[0, 1], [1, 2]], 3))


def test_scenarios_of_part_c(js):
    t = texts(js)
    G = js("out = {}; for (const k of ['star', 'mix', 'two']) { const g = A.load(k); out[k] = { n: g.pos.length, e: g.edges, X: A.featC(g, A.GRAPHS[k].X2), rate: A.eigs(g).rate }; }")

    def runs(ck, l, res="none", al=0):                     # NumPy: layers, energy and mean cosine
        S, X = ahat(G[ck]["n"], G[ck]["e"]), np.array(G[ck]["X"]); H = X.copy(); E, C, R = [], [], []
        for k in range(l + 1):
            if k: H = (1 - al) * S @ H + (al * X if res == "input" else al * H if res == "prev" else 0)
            U = H / np.linalg.norm(H, axis=1, keepdims=True); iu = np.triu_indices(len(H), 1)
            E.append(np.trace(H.T @ (np.eye(len(S)) - S) @ H) / (H ** 2).sum()); C.append((U @ U.T)[iu].mean()); R.append(H.copy())
        return E, C, R
    E, C, R = runs("two", 32)
    for k, (o, see, _) in t["deep"].items():
        assert o["ck"] == "two" and o["l"] == int(k[1:]) and f"{C[o['l']]:.2f}" in see, (k, C[o["l"]])
    assert f"{C[0]:.2f}" == "0.62"
    ang = np.degrees(np.arctan2(R[32][:, 1], R[32][:, 0])); gap = ang[5:].mean() - ang[:5].mean()      # “only about 10 degrees”
    assert 8 < gap < 12 and R[2][:5, 0].min() > R[2][:5, 1].max() and (R[2][5:, 1] > R[2][5:, 0]).all(), gap
    first = [runs("two", l)[2][-1] for l in (40, 60)]
    assert all(np.degrees(np.arctan2(q[:, 1], q[:, 0])).ptp() < ang.ptp() for q in first)
    # residual connections on the irregular graph
    for k, (o, see, _) in t["skip"].items():
        e = runs("mix", 400, o["res"], o["al"])[0]
        assert o["ck"] == "mix" and o["l"] == 32
        if k == "none": assert e[32] / e[0] < 1e-6 and o["al"] == 0
        if k == "last": assert 1e-6 < e[32] < 1e-4 and e[400] < 1e-15 and o["al"] == 0.5 and all(np.diff(e[:60]) < 0)
        if k == "input": assert f"{e[32]:.3f}" == "0.028" and abs(e[400] - e[32]) < 1e-6 and o["al"] == 0.2
    # shrink factors by numpy.linalg.eigvalsh, and the distance to the end state from layer to layer
    rate = lambda n, e: max(abs(v) for v in np.linalg.eigvalsh(ahat(n, e)) if v < 1 - 1e-9)
    for k, w in (("star", 0.5), ("mix", 0.74), ("two", 0.94)):
        g = G[k]; r = rate(g["n"], g["e"]); assert abs(r - g["rate"]) < 1e-9 and abs(r - w) < 0.006, (k, r)
        H = runs(k, 200)[2]; d = [np.linalg.norm(h - H[200]) for h in H[:20]]
        assert t["shape"][k][0]["ck"] == k and t["shape"][k][0]["l"] == 8 and abs(d[8] / d[7] - w) < 0.012, (k, d[8] / d[7])
    assert runs("two", 8)[0][8] / runs("star", 8)[0][8] > 2000
    # the lesson “Hubs and bridges”: without the bridge, and with a second one
    e = G["two"]["e"]
    assert abs(rate(10, [q for q in e if q != [4, 9]]) - 0.5) < 1e-9 and len(e) == 15 and abs(rate(10, e + [[2, 5]]) - 0.8645) < 5e-5


def test_scenarios_of_part_b(js):
    # both networks on the graphs with seeds 1 to 20, as the page trains them; the texts quote the means in whole percent
    import re
    from concurrent.futures import ThreadPoolExecutor
    t = texts(js)
    jobs = {(k, v): o for k in ("mix", "labels", "signal", "degree") for v, (o, _, _) in t[k].items()}
    conf = {q: json.dumps([o[z] for z in ("bk", "mu", "sig", "nl", "deg")]) for q, o in jobs.items()}

    def one(c):
        r = js(f"const [kind, mu, sig, nl, deg] = {c}; out = [[], []]; for (let s = 1; s <= A.MANY; s++) {{ const q = A.sweepOne({{ kind, sig, nl, deg }}, mu, s); out[0].push(q.gcn); out[1].push(q.mlp); }}")
        return np.array(r)
    todo = sorted(set(conf.values()))
    with ThreadPoolExecutor(3) as ex:
        res = dict(zip(todo, ex.map(one, todo)))
    m = {q: res[c] for q, c in conf.items()}
    pc = lambda a: f"{100 * a.mean():.0f}%"
    for (k, v), (g, b) in m.items():
        see = t[k][v][1]
        print("   ", k, v, pc(g), pc(b), "wins", int((g > b).sum()), "range", round(g.min(), 2), round(g.max(), 2))
        assert pc(g) in see and (pc(b) in see or (k, v) == ("degree", "d8")), (k, v, pc(g), pc(b), see)
    assert pc(m["degree", "d8"][1]) == "60%" and all(np.array_equal(m["degree", v][1], m["degree", "d4"][1]) for v in ("d2", "d8"))   # B never sees an edge
    assert np.array_equal(m["mix", "m10"][1], m["mix", "m100"][1])
    g = lambda k, v: m[k, v][0]
    assert f"{100 * g('labels', 'l1').min():.0f}%" == "40%" and f"{100 * g('labels', 'l1').max():.0f}%" == "98%"
    assert f"{100 * g('labels', 'l4').min():.0f}%" == "69%" and g("labels", "l10").min() >= 0.8
    # clear winners win on most graphs, not only on average
    win = lambda k, v: int((m[k, v][0] > m[k, v][1]).sum())
    assert win("mix", "m10") >= 18 and win("mix", "m100") >= 16 and win("mix", "m50") <= 9 and win("mix", "three") <= 6 and win("signal", "s0") >= 14


def test_lesson_on_votes(js):
    # the share on the right side of the middle when d neighbors of the same class are averaged in: Φ(s √(d + 1)), by simulation and by SciPy
    from scipy.stats import norm
    rng = np.random.default_rng(0)
    for d in (0, 2, 4, 8):
        x = 0.6 + rng.normal(size=(200000, d + 1)).mean(1)
        assert abs((x > 0).mean() - norm.cdf(0.6 * np.sqrt(d + 1))) < 0.004
    r = js("const D = A.makeB({ kind: 'two', sig: 0.6, seed: 4 }), seen = [new Set([7])]; for (let l = 0; l < 4; l++) { const q = new Set(seen[l]); seen[l].forEach(u => A.neighbors(D, u).forEach(v => q.add(v))); seen.push(q); } let m = [0, 0], n = 0; for (let s = 1; s <= 60; s++) { const q = A.makeB({ kind: 'two', sig: 0.6, seed: s }); q.X.forEach((x, i) => { const c = q.y[i] ? 1 : -1; m[0] += c * x[0]; m[1] += c * x[1]; n++; }); } out = { seen: seen.map(s => s.size), m: m.map(v => v / n) };")
    assert r["seen"] == [1, 5, 21, 46, 59] and abs(np.hypot(*r["m"]) - 0.6) < 0.03, r       # the reach of node 8, and the distance of a center from 0
