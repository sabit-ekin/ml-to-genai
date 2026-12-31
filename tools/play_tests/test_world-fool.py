"""Fool the network (site/js/play/world-fool-algo.js): the search keeps its promises (budget, strength, order, no pixel too many), random
changes have the same size, before and after against NumPy, and what the texts claim: chosen changes grow, random ones fade."""
import json, os

import numpy as np

W = "const W = require(" + json.dumps(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "site", "js", "play", "world-algo.js")) + "), T = W.images('test'), N = W.trainer({ hidden: [72, 48, 28], lr: 0.002, seed: 1 }).run(500).N;\n"


def test_search_keeps_its_promises(js):
    r = js(W + """out = []; for (const s of [0.5, 0.75, 1]) for (const m of [2, 6]) for (let q = 0; q < 12; q++) { const x0 = T.X[q], g = W.forward(N, x0).guess; for (let t = 0; t < 10; t += 2) { if (t === g) continue;
      const r = A.find(N, x0, t, { max: m, strength: s }), y = Float64Array.from(x0); r.path.forEach(c => (y[c.i] = c.v)); const F = W.forward(N, y);
      const needless = r.ok && r.path.length > 1 ? r.path.filter(c => { const z = y.slice(); z[c.i] = x0[c.i]; return W.forward(N, z).guess === t; }).length : 0;
      out.push({ s, m, t, ok: r.ok, n: r.path.length, set: new Set(r.path.map(c => c.i)).size, x0: [...x0], y: [...y], x: [...r.x], guess: F.guess, p: F.p[t], p0: W.forward(N, x0).p[t], needless }); } }""")
    won = 0
    for c in r:
        x0, y = np.array(c["x0"]), np.array(c["y"]); d = np.abs(y - x0)
        assert c["n"] <= c["m"] and c["set"] == c["n"] == (d > 1e-9).sum(), "pixels of the budget"
        assert d.max() <= c["s"] + 1e-12 and y.min() >= 0 and y.max() <= 1, "strength and range"
        assert np.allclose(y, c["x"]), "the path leads to the picture"
        assert c["ok"] == (c["guess"] == c["t"]), "ok means the network reads the target"
        assert c["p"] > c["p0"], "the target gets likelier"
        assert c["needless"] == 0, "no pixel too many"; won += c["ok"]
    assert 0.3 < won / len(r) < 1, "some are possible within the budget, some are not"


def test_random_change_has_the_same_size(js):
    r = js(W + """out = []; for (let q = 0; q < 10; q++) { const x0 = T.X[q], t = (W.forward(N, x0).guess + 3) % 10, f = A.find(N, x0, t, { max: 8, strength: 0.75 }); for (let k = 0; k < 20; k++) out.push([[...x0], [...f.x], [...A.random(x0, f.x, k)]]); }""")
    place = set()
    for x0, x, y in r:
        x0, x, y = map(np.array, (x0, x, y)); a, b = np.sort(np.abs(x - x0)), np.sort(np.abs(y - x0))
        assert np.allclose(a, b), "as many pixels, moved by the same amounts"; assert y.min() >= 0 and y.max() <= 1; place.update(np.flatnonzero(np.abs(y - x0) > 1e-9).tolist())
    assert len(place) > 55, "anywhere in the picture"


def test_before_and_after_match_numpy(js):
    r = js(W + """const x0 = T.X[3], F0 = W.forward(N, x0), f = A.find(N, x0, 5, { max: 8, strength: 0.75 }), C = A.compare(N, F0, f.F), l = 2, j = C.list.find(p => p.l === 2).j, R = A.reasons(N, F0, f.F, l, j);
      out = { a0: F0.a.map(v => [...v]), a1: f.F.a.map(v => [...v]), grow: C.grow, on: C.on, off: C.off, top: C.list[0], n: C.list.length, z: [F0.z[l][j], f.F.z[l][j]], c: R.map(p => p.c) };""")
    g = [np.linalg.norm(np.array(b) - np.array(a)) / np.linalg.norm(a) for a, b in zip(r["a0"], r["a1"])]
    assert np.allclose(g, r["grow"]); assert r["n"] == 148
    H0, H1 = np.concatenate([np.array(v) for v in r["a0"][1:-1]]), np.concatenate([np.array(v) for v in r["a1"][1:-1]])
    assert r["on"] == ((H0 == 0) & (H1 > 0)).sum() and r["off"] == ((H0 > 0) & (H1 == 0)).sum()
    best = max((abs(b - a) / max(max(A), max(B)), l + 1, j) for l, (A, B) in enumerate(zip(r["a0"][1:-1], r["a1"][1:-1])) for j, (a, b) in enumerate(zip(A, B)))
    assert (r["top"]["l"], r["top"]["j"]) == best[1:] and abs(r["top"]["r"] - best[0]) < 1e-12
    assert abs(sum(r["c"]) - (r["z"][1] - r["z"][0])) < 1e-9, "the reasons add up to the change of the sum"


def test_what_the_texts_claim(js):
    r = js(W + """const o = { n: 0, ok: 0, mine: [0, 0, 0, 0, 0], rnd: [0, 0, 0, 0, 0], same: 0, hit: 0, tries: 0, px: 0 }; for (let q = 0; q < 50; q++) { const x0 = T.X[q], F0 = W.forward(N, x0); if (F0.guess !== T.y[q]) continue; for (let t = 0; t < 10; t += 3) { if (t === F0.guess) continue; o.n++;
      const f = A.find(N, x0, t, { max: 8, strength: 0.75 }); if (!f.ok) continue; o.ok++; o.px += f.path.length; A.compare(N, F0, f.F).grow.forEach((v, l) => (o.mine[l] += v)); const R = A.randoms(N, x0, f.x, t, 40); o.same += R.same; o.hit += R.hit; o.tries += R.n;
      for (let k = 0; k < 10; k++) A.compare(N, F0, W.forward(N, A.random(x0, f.x, k))).grow.forEach((v, l) => (o.rnd[l] += v / 10)); } } out = o;""")
    m, q = np.array(r["mine"]) / r["ok"], np.array(r["rnd"]) / r["ok"]
    assert r["ok"] / r["n"] > 0.85 and r["px"] / r["ok"] < 6, "a few pixels are usually enough"
    assert m[4] > 1.5 * m[0], f"a chosen change grows on its way: {m.round(2)}"
    assert q[4] < 0.7 * q[0], f"a random one fades: {q.round(2)}"
    assert abs(q[0] - m[0]) < 0.02, "both start with the same size"
    assert r["same"] / r["tries"] > 0.85 and r["hit"] / r["tries"] < 0.02, "random changes usually change nothing"
