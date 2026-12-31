"""World of neurons (site/js/play/world-algo.js): the forward pass, the slopes and the Adam steps against NumPy; the parts of a sum; the
guided route; silenced neurons; a drawing reduced like the dataset; and what the texts claim about training."""
import json

import os

import numpy as np

ACT = {"relu": (lambda z: np.maximum(0, z), lambda z: (z > 0) * 1.0), "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
       "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda z: np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))) ** 2)}
SIZES = {"deep": [72, 48, 28], "wide": [120, 64], "small": [24, 16], "tiny": [4, 4]}
DUMP = "const dump = N => ({ s: N.sizes, W: N.W.slice(1).map(w => [...w]), b: N.b.slice(1).map(v => [...v]) });"


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} vs {b.shape}"
    err = np.max(np.abs(a - b)) if a.size else 0.0
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def load(d):
    s = d["s"]
    return [np.array(w).reshape(s[l + 1], s[l]) for l, w in enumerate(d["W"])], [np.array(v) for v in d["b"]]


def run(W, b, X, act, y=None):
    """a batch through the network; with y also the slopes of the mean loss"""
    f, df = ACT[act]; a, z = [X], []
    for l, (w, c) in enumerate(zip(W, b)):
        z.append(a[-1] @ w.T + c); a.append(f(z[-1]) if l < len(W) - 1 else None)
    e = np.exp(z[-1] - z[-1].max(1, keepdims=True)); p = e / e.sum(1, keepdims=True); a[-1] = p
    if y is None: return z, a
    n = len(X); d = p.copy(); d[np.arange(n), y] -= 1; L = -np.log(p[np.arange(n), y]).mean(); gW, gb, D = [], [], []
    for l in range(len(W) - 1, -1, -1):
        gW.insert(0, d.T @ a[l] / n); gb.insert(0, d.mean(0)); D.insert(0, d)
        if l: d = (d @ W[l]) * df(z[l - 1])
    return L, gW, gb, D, z, a


def test_forward_and_slopes_match_numpy(js):
    for act in ACT:
        for size, h in SIZES.items():
            r = js(DUMP + f"const N = A.create({{ hidden: {h}, act: '{act}', seed: 3 }}), I = A.images('test'), k = 7, F = A.forward(N, I.X[k]), B = A.backward(N, F, I.y[k]); out = {{ N: dump(N), x: [...I.X[k]], y: I.y[k], z: F.z.slice(1).map(v => [...v]), a: F.a.map(v => [...v]), d: B.d.slice(1).map(v => [...v]), L: B.loss, g: F.guess }};")
            W, b = load(r["N"]); L, _, _, D, z, a = run(W, b, np.array([r["x"]]), act, np.array([r["y"]]))
            for l in range(len(W)): close(r["z"][l], z[l][0], 1e-10, f"{act} {size}: z{l + 1}"); close(r["a"][l + 1], a[l + 1][0], 1e-10, f"{act} {size}: a{l + 1}"); close(r["d"][l], D[l][0], 1e-10, f"{act} {size}: slopes {l + 1}")
            close(r["L"], L, 1e-10, "loss"); assert r["g"] == int(np.argmax(a[-1][0]))


def test_slopes_by_finite_differences(js):
    r = js("const N = A.trainer({ seed: 2, lr: 0.002 }).run(60).N, I = A.images('test'), h = 1e-5, o = []; for (const k of [0, 5, 9]) { const F = A.forward(N, I.X[k]), B = A.backward(N, F, I.y[k]); for (const [l, j, i] of [[1, 3, 20], [1, 40, 35], [2, 10, 11], [3, 5, 30], [4, 2, 7], [4, I.y[k], 12]]) { const q = j * N.sizes[l - 1] + i, L = v => { const w = N.W[l][q]; N.W[l][q] = w + v; const e = A.backward(N, A.forward(N, I.X[k]), I.y[k]).loss; N.W[l][q] = w; return e; }; o.push([B.d[l][j] * F.a[l - 1][i], (L(h) - L(-h)) / (2 * h)]); } } out = o;")
    g, fd = np.array(r).T; close(g, fd, 1e-5, "slopes of single weights"); assert np.abs(g).max() > 1e-3


def test_slopes_of_the_pixels(js):
    r = js("const o = []; for (const act of ['relu', 'tanh']) { const N = A.trainer({ seed: 2, act, lr: 0.002 }).run(60).N, I = A.images('test'), h = 1e-6; for (const k of [0, 5]) for (const y of [I.y[k], (I.y[k] + 3) % 10]) { const x = Float64Array.from(I.X[k]), g = A.toPixels(N, A.backward(N, A.forward(N, x), y)); for (const i of [10, 20, 27, 36, 44, 58]) { const L = v => { const q = x.slice(); q[i] += v; return A.backward(N, A.forward(N, q), y).loss; }; o.push([g[i], (L(h) - L(-h)) / (2 * h)]); } } } out = o;")
    g, fd = np.array(r).T; close(g, fd, 1e-5, "slopes of single pixels"); assert np.abs(g).max() > 1e-2


def test_training_matches_numpy_adam(js):
    for act, h in (("relu", SIZES["deep"]), ("tanh", SIZES["small"])):
        r = js(DUMP + f"const T = A.trainer({{ hidden: {h}, act: '{act}', lr: 0.002, seed: 4 }}), N0 = dump(T.N), I = A.images('train'), B = [], L = []; for (let k = 0; k < 8; k++) {{ const s = T.next(); B.push({{ X: s.idx.map(i => [...I.X[i]]), y: s.idx.map(i => I.y[i]) }}); L.push(s.loss); }} out = {{ N0, B, L, N1: dump(T.N) }};")
        W, b = load(r["N0"]); P = W + b; m = [0 * p for p in P]; s = [0 * p for p in P]
        for t, B in enumerate(r["B"], 1):
            L, gW, gb, *_ = run(P[:len(W)], P[len(W):], np.array(B["X"]), act, np.array(B["y"])); close(r["L"][t - 1], L, 1e-9, f"loss of step {t}")
            for i, g in enumerate(gW + gb):
                m[i] = 0.9 * m[i] + 0.1 * g; s[i] = 0.999 * s[i] + 0.001 * g * g; P[i] = P[i] - 0.002 * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(s[i] / (1 - 0.999 ** t)) + 1e-8)
        W1, b1 = load(r["N1"])
        for l in range(len(W)): close(W1[l], P[l], 1e-9, f"{act}: weights {l + 1} after 8 steps"); close(b1[l], P[len(W) + l], 1e-9, f"{act}: biases {l + 1}")


def test_parts_goes_and_route(js):
    r = js("const N = A.trainer({ seed: 1, lr: 0.002 }).run(200).N, F = A.forward(N, A.images('test').X[3]), P = A.parts(N, F, 2, 9), G = A.goes(N, F, 1, 14), R = A.route(N, F); out = { s: P.reduce((s, p) => s + p.c, N.b[2][9]), z: F.z[2][9], n: P.length, d: P.every((p, i) => !i || Math.abs(P[i - 1].c) >= Math.abs(p.c)), g: G.map(p => [p.c, N.W[2][p.j * 72 + 14] * F.a[1][14]]), R, best: [4, 3, 2, 1].every(l => { const w = N.W[l], n = N.sizes[l - 1], j = R[l], c = i => w[j * n + i] * F.a[l - 1][i]; for (let i = 0; i < n; i++) if (c(i) > c(R[l - 1]) + 1e-12) return false; return true; }), guess: F.guess, count: [A.nWeights(N), A.nParams(N)] };")
    close(r["s"], r["z"], 1e-10, "parts add up to z"); assert r["n"] == 72 and r["d"], "parts: count or order"
    g = np.array(r["g"]); close(g[:, 0], g[:, 1], 1e-12, "goes"); assert len(g) == 48
    assert r["R"][4] == r["guess"] and r["best"], "the route does not follow the largest part"
    assert r["count"] == [64 * 72 + 72 * 48 + 48 * 28 + 28 * 10, 64 * 72 + 72 * 48 + 48 * 28 + 28 * 10 + 72 + 48 + 28 + 10] == [9688, 9846], r["count"]


def test_silenced_neuron_is_a_zeroed_column(js):
    r = js(DUMP + "const N = A.trainer({ seed: 1, lr: 0.002 }).run(200).N, x = A.images('test').X[3], F = A.forward(N, x, new Set([A.key(2, 9), A.key(1, 4)])), B = A.backward(N, F, 1, new Set([A.key(2, 9), A.key(1, 4)])); out = { N: dump(N), x: [...x], z: [...F.z[4]], a: [F.a[2][9], F.a[1][4]], d: [B.d[2][9], B.d[1][4]] };")
    W, b = load(r["N"]); W[2][:, 9] = 0; W[1][:, 4] = 0; z, _ = run(W, b, np.array([r["x"]]), "relu"); close(r["z"], z[-1][0], 1e-10, "scores without two neurons"); assert r["a"] == [0, 0] and r["d"] == [0, 0]


def test_drawing_is_reduced_like_the_dataset(js):
    n = 64; ink = np.zeros((n, n), int); ink[6:58, 29:35] = 1
    r = js(f"const k = {json.dumps(ink.ravel().tolist())}; out = {{ one: [...A.fromDrawing(Uint8Array.from(k), {n})], none: A.fromDrawing(new Uint8Array({n * n}), {n}) }};")
    x = np.array(r["one"]).reshape(8, 8); assert r["none"] is None and 0 <= x.min() and x.max() <= 1
    assert np.allclose(x * 16, np.round(x * 16)), "brightness is not a count of 16 cells"; assert x[:, 3:5].min() > 0.3 and x[:, :3].max() == 0 and x[:, 5:].max() == 0, "a thin line must stay thin and centered"
    y = np.array(js(f"const k = {json.dumps(np.roll(ink, 11, 1).ravel().tolist())}; out = [...A.fromDrawing(Uint8Array.from(k), {n})];")).reshape(8, 8); close(x, y, 1e-12, "the place of the drawing must not matter")


def test_training_claims(js):
    r = js("out = [1, 2, 3, 4, 5].map(seed => { const T = A.trainer({ hidden: [72, 48, 28], lr: 0.002, seed }), a0 = A.evaluate(T.N, 'test').acc; T.run(500); const e = A.evaluate(T.N, 'test'); return { a0, a: e.acc, dead: A.dead(T.N).length }; });")
    assert all(q["a0"] < 0.35 for q in r) and all(q["a"] >= 0.94 for q in r), r
    r = js("const T = A.trainer({ hidden: [72, 48, 28], lr: 0.1, seed: 1 }).run(500); out = { a: A.evaluate(T.N, 'test').acc, dead: A.dead(T.N).length };")
    assert r["a"] < 0.5 and r["dead"] > 60, f"'far too fast' should fail and silence neurons: {r}"
    r = js("const f = h => A.evaluate(A.trainer({ hidden: h, lr: 0.002, seed: 1 }).run(500).N, 'test').acc; out = { deep: f([72, 48, 28]), wide: f([120, 64]), small: f([24, 16]), tiny: f([4, 4]) };")
    assert min(r["deep"], r["wide"]) > 0.95 and r["small"] > 0.85 and r["tiny"] < r["small"] - 0.1, r


def test_tutorial_claims(js):
    r = js("const N = A.trainer({ hidden: [72, 48, 28], lr: 0.002, seed: 1 }).run(500).N, base = A.evaluate(N, 'test').acc, one = [], h = new Set(); for (let l = 1; l < 4; l++) for (let j = 0; j < N.sizes[l]; j++) { one.push(A.evaluate(N, 'test', new Set([A.key(l, j)])).acc); if (j % 2 === 0) h.add(A.key(l, j)); } out = { base, one, half: A.evaluate(N, 'test', h).acc, wrong: A.ranking(N).filter(q => q.guess !== q.y).length };")
    one = np.array(r["one"]); assert (one >= r["base"]).sum() > 50 and one.min() < r["base"] - 0.04 and r["half"] < 0.6 and r["wrong"] > 0, (r["base"], one.min(), r["half"])


def test_default_network_claims(js):
    """24 · 16, the network the lab opens with: the counts on its card, and what the lessons say about it"""
    import re
    r = js("const N = A.trainer({ hidden: [24, 16], lr: 0.002, seed: 1 }).run(500).N, T = A.images('test'), base = A.evaluate(N, 'test').acc, one = [], h = new Set(); for (let l = 1; l < 3; l++) for (let j = 0; j < N.sizes[l]; j++) { one.push(A.evaluate(N, 'test', new Set([A.key(l, j)])).acc); if (j % 2 === 0) h.add(A.key(l, j)); } const F = A.forward(N, T.X[1]), N0 = A.trainer({ hidden: [24, 16], lr: 0.002, seed: 1 }).N, q = A.ranking(N).find(r => r.guess !== r.y), x = T.X[q.i], G = A.forward(N, x), B = A.backward(N, G, q.y), P = A.copy(N); for (let l = 1; l <= N.L; l++) { const n = N.sizes[l - 1]; B.d[l].forEach((d, j) => { P.b[l][j] -= 0.001 * d; for (let i = 0; i < n; i++) P.W[l][j * n + i] -= 0.001 * d * G.a[l - 1][i]; }); } out = { base, one, half: A.evaluate(N, 'test', h).acc, count: [A.nWeights(N), A.nParams(N)], tour: [F.guess, T.y[1], F.z[1][17], A.forward(N0, T.X[1]).guess], step: [G.p[q.y], A.forward(P, x).p[q.y]], seeds: [1, 2, 3, 4, 5].map(seed => A.evaluate(A.trainer({ hidden: [24, 16], lr: 0.002, seed }).run(500).N, 'test').acc) };")
    one = np.array(r["one"]); assert min(r["seeds"]) >= 0.92 and (one >= r["base"]).sum() >= 5 and one.min() < r["base"] - 0.2 and r["half"] < 0.5, r
    assert r["count"] == [64 * 24 + 24 * 16 + 16 * 10, 64 * 24 + 24 * 16 + 16 * 10 + 50] == [2080, 2130]
    assert r["tour"][0] == r["tour"][1] == 2 and r["tour"][2] > 0 and r["tour"][3] != 2, f"the ready-made class tour: {r['tour']}"
    assert r["step"][1] > r["step"][0] + 0.05, "one small step must help visibly"
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "site", "js", "play", "world.js"), encoding="utf-8").read()
    assert re.search(r"DEFAULTS = \{[^}]*size: 'small'", src), "the lab opens with 24 · 16"


def test_one_small_step(js):
    """"one small step" in the journey and in lesson 8: every weight moves 0.001 x its slope, downhill, on the hardest picture"""
    r = js(DUMP + "const N = A.trainer({ hidden: [72, 48, 28], lr: 0.002, seed: 1 }).run(500).N, q = A.ranking(N).find(r => r.guess !== r.y), x = A.images('test').X[q.i], F = A.forward(N, x), B = A.backward(N, F, q.y), P = A.copy(N); for (let l = 1; l <= N.L; l++) { const n = N.sizes[l - 1]; B.d[l].forEach((d, j) => { P.b[l][j] -= 0.001 * d; for (let i = 0; i < n; i++) P.W[l][j * n + i] -= 0.001 * d * F.a[l - 1][i]; }); } out = { N: dump(N), x: [...x], y: q.y, before: F.p[q.y], after: A.forward(P, x).p[q.y] };")
    W, b = load(r["N"]); X, y = np.array([r["x"]]), np.array([r["y"]]); _, gW, gb, _, _, a = run(W, b, X, "relu", y)
    _, a2 = run([w - 0.001 * g for w, g in zip(W, gW)], [c - 0.001 * g for c, g in zip(b, gb)], X, "relu")
    close(r["before"], a[-1][0, r["y"]], 1e-9, "before"); close(r["after"], a2[-1][0, r["y"]], 1e-9, "after"); assert r["before"] < 0.5 < r["after"], (r["before"], r["after"])
