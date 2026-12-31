"""World of neurons, the convolutional network (site/js/play/world-conv-algo.js): forward pass, slopes and Adam steps against NumPy and
SciPy; slopes by finite differences; the nine products; the regions a tile can see; what the texts claim about size, accuracy and moving."""
import numpy as np
from scipy.signal import correlate2d

DUMP = "const dump = N => Object.fromEntries(A.KEYS.map(k => [k, [...N[k]]]));"
KEYS = ["w1", "b1", "w2", "b2", "w3", "b3"]


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} vs {b.shape}"
    err = np.max(np.abs(a - b)); assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def net(d, c1=6, c2=12):
    s = {"w1": (c1, 1, 3, 3), "b1": (c1,), "w2": (c2, c1, 3, 3), "b2": (c2,), "w3": (10, 4 * c2), "b3": (10,)}
    return {k: np.array(d[k]).reshape(s[k]) for k in KEYS}


def conv(x, w, b): return np.stack([sum(correlate2d(x[i], w[k, i], mode="same") for i in range(len(x))) + b[k] for k in range(len(w))])


def pool(a): k, n, _ = a.shape; return a.reshape(k, n // 2, 2, n // 2, 2).max((2, 4))


def run(P, x, y=None):
    x = x.reshape(1, 8, 8); z1 = conv(x, P["w1"], P["b1"]); a1 = np.maximum(0, z1); p1 = pool(a1); z2 = conv(p1, P["w2"], P["b2"]); a2 = np.maximum(0, z2); p2 = pool(a2)
    s = P["w3"] @ p2.ravel() + P["b3"]; p = np.exp(s - s.max()); p /= p.sum()
    if y is None: return dict(z1=z1, a1=a1, p1=p1, z2=z2, a2=a2, p2=p2, s=s, p=p)

    def back(dy, a, z, x, w):   # the largest of a block gets the slope; then ReLU; then every weight that took part
        k, n, _ = a.shape; dz = np.zeros_like(a)
        for q in range(k):
            for r in range(n // 2):
                for c in range(n // 2):
                    u, v = np.unravel_index(np.argmax(a[q, 2 * r:2 * r + 2, 2 * c:2 * c + 2]), (2, 2)); dz[q, 2 * r + u, 2 * c + v] = dy[q, r, c]
        dz *= z > 0; X = np.pad(x, ((0, 0), (1, 1), (1, 1))); gw = np.zeros_like(w); dX = np.zeros_like(X)
        for q in range(k):
            for r in range(n):
                for c in range(n): gw[q] += dz[q, r, c] * X[:, r:r + 3, c:c + 3]; dX[:, r:r + 3, c:c + 3] += dz[q, r, c] * w[q]
        return gw, dz.sum((1, 2)), dX[:, 1:-1, 1:-1]
    d = p.copy(); d[y] -= 1; g = {"w3": np.outer(d, p2.ravel()), "b3": d}
    g["w2"], g["b2"], dp1 = back((P["w3"].T @ d).reshape(p2.shape), a2, z2, p1, P["w2"]); g["w1"], g["b1"], _ = back(dp1, a1, z1, x, P["w1"])
    return -np.log(p[y]), g


def test_forward_and_slopes_match_numpy(js):
    r = js(DUMP + "const D = require(process.cwd() + '/site/js/play/world-algo.js'), I = D.images('test'), T = A.trainer({ seed: 3 }).run(30); out = [0, 7, 40].map(k => { const F = A.forward(T.N, I.X[k]), g = A.zeros(T.N), L = A.backward(T.N, F, I.y[k], g); return { N: dump(T.N), x: [...I.X[k]], y: I.y[k], L, g: dump(g), F: Object.fromEntries(['z1', 'a1', 'p1', 'z2', 'a2', 'p2', 's', 'p'].map(q => [q, [...F[q]]])) }; });")
    for q in r:
        P = net(q["N"]); F = run(P, np.array(q["x"]))
        for k, v in F.items(): close(q["F"][k], v.ravel(), 1e-10, k)
        L, g = run(P, np.array(q["x"]), q["y"]); close(q["L"], L, 1e-10, "loss")
        for k in KEYS: close(q["g"][k], g[k].ravel(), 1e-10, "slope of " + k)


def test_slopes_by_finite_differences(js):
    r = js("const D = require(process.cwd() + '/site/js/play/world-algo.js'), I = D.images('test'), N = A.trainer({ seed: 2 }).run(40).N, h = 1e-6, o = []; for (const k of [1, 9]) { const g = A.zeros(N); A.backward(N, A.forward(N, I.X[k]), I.y[k], g); for (const q of A.KEYS) for (let t = 0; t < 5; t++) { const i = (t * 37 + 4) % N[q].length, L = v => { const w = N[q][i]; N[q][i] = w + v; const e = A.backward(N, A.forward(N, I.X[k]), I.y[k], A.zeros(N)); N[q][i] = w; return e; }; o.push([g[q][i], (L(h) - L(-h)) / (2 * h)]); } } out = o;")
    g, fd = np.array(r).T; close(g, fd, 1e-6, "slopes of single weights"); assert np.abs(g).max() > 1e-2


def test_training_matches_numpy_adam(js):
    r = js(DUMP + "const D = require(process.cwd() + '/site/js/play/world-algo.js'), I = D.images('train'), T = A.trainer({ seed: 4 }), N0 = dump(T.N), B = [], L = []; for (let k = 0; k < 4; k++) { const s = T.next(); B.push({ X: s.idx.map(i => [...I.X[i]]), y: s.idx.map(i => I.y[i]) }); L.push(s.loss); } out = { N0, B, L, N1: dump(T.N) };")
    P = net(r["N0"]); m = {k: 0 * P[k] for k in KEYS}; s = {k: 0 * P[k] for k in KEYS}
    for t, B in enumerate(r["B"], 1):
        R = [run(P, np.array(x), y) for x, y in zip(B["X"], B["y"])]; close(r["L"][t - 1], np.mean([q[0] for q in R]), 1e-9, f"loss of step {t}")
        for k in KEYS:
            g = np.mean([q[1][k] for q in R], 0); m[k] = 0.9 * m[k] + 0.1 * g; s[k] = 0.999 * s[k] + 0.001 * g * g; P[k] = P[k] - 0.01 * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(s[k] / (1 - 0.999 ** t)) + 1e-8)
    for k in KEYS: close(r["N1"][k], P[k].ravel(), 1e-8, k + " after four steps")


def test_nine_products_and_fields(js):
    r = js("""const D = require(process.cwd() + '/site/js/play/world-algo.js'), x = D.images('test').X[3], N = A.create({ seed: 5 }), F = A.forward(N, x), o = [];
      for (const [k, r, c] of [[0, 0, 0], [2, 3, 4], [5, 7, 6]]) { const q = A.nine(N, x, k, r, c), i = (k * 8 + r) * 8 + c; o.push([q.z, F.z1[i]], [q.a, F.a1[i]], [q.P.reduce((s, p) => s + p.c, 0) + q.b, F.z1[i]]); }
      // a tile changes when a pixel inside its region changes, and never when one outside changes
      let wrong = 0; const reach = {}; for (const [l, n] of [['a1', 8], ['p1', 4], ['a2', 4], ['p2', 2]]) { const seen = new Set(); for (let s = 0; s < 6; s++) { const M = A.create({ seed: 20 + s }); ['b1', 'b2'].forEach(k => M[k].fill(3)); const y = Float64Array.from({ length: 64 }, (_, i) => 0.3 + 0.05 * ((i * 7) % 11)), G = A.forward(M, y), r = 1, c = n === 2 ? 0 : 2, f = A.field(l, r, c).x; for (let i = 0; i < 64; i++) { const u = y.slice(); u[i] += 0.5; const H = A.forward(M, u); let d = 0; for (let k = 0; k < G[l].length / n / n; k++) d = Math.max(d, Math.abs(H[l][(k * n + r) * n + c] - G[l][(k * n + r) * n + c])); const R = i >> 3, C = i & 7, inside = R >= f.r0 && R <= f.r1 && C >= f.c0 && C <= f.c1; if (d > 1e-12 && !inside) wrong++; if (d > 1e-12) seen.add(i); if (s === 0 && inside) reach[l] = (reach[l] || 0) + 1; } } reach[l] = [reach[l], seen.size]; } out = { o, wrong, reach };""")
    a, b = np.array(r["o"]).T; close(a, b, 1e-12, "nine products"); assert r["wrong"] == 0, "a pixel outside the region changed the tile"
    for l, (n, seen) in r["reach"].items(): assert seen >= 0.9 * n, f"{l}: only {seen} of {n} pixels of the region matter"
    assert r["reach"]["a1"][0] == 9 and r["reach"]["p1"][0] == 16


def test_maps_move_with_the_picture(js):
    r = js("""const D = require(process.cwd() + '/site/js/play/world-algo.js'), I = D.images('test'), N = A.create({ seed: 1 }); let m = 0, n = 0;
      for (let q = 0; q < 20; q++) for (const [dx, dy] of A.MOVES) { const x = I.X[q], a = A.forward(N, x).a1, b = A.forward(N, A.shift(x, dx, dy)).a1; for (let k = 0; k < 6; k++) for (let r = 2; r < 6; r++) for (let c = 2; c < 6; c++) { m = Math.max(m, Math.abs(b[(k * 8 + r + dy) * 8 + c + dx] - a[(k * 8 + r) * 8 + c])); n++; } } out = { m, n, s: [...A.shift(Float64Array.from({ length: 64 }, (_, i) => i + 1), 1, 0)] };""")
    assert r["m"] < 1e-12 and r["n"] > 5000; s = np.array(r["s"]).reshape(8, 8); assert (s[:, 0] == 0).all() and s[2, 3] == 2 * 8 + 3


def test_claims_of_the_texts(js):
    r = js("""const D = require(process.cwd() + '/site/js/play/world-algo.js'); out = [1, 2, 3].map(seed => { const T = A.trainer({ seed }).run(A.STEPS), U = D.trainer({ hidden: [72, 48, 28], lr: 0.002, seed }).run(500); return { n: A.nParams(T.N), m: D.nParams(U.N), first: U.N.W[1].length + U.N.b[1].length, c: A.moved(x => A.forward(T.N, x).guess), d: A.moved(x => D.forward(U.N, x).guess), h: [T.hist.slice(0, 10).reduce((a, b) => a + b) / 10, T.hist.slice(-50).reduce((a, b) => a + b) / 50] }; });""")
    for q in r:
        assert (q["n"], q["m"], q["first"]) == (1210, 9846, 4680), q
        assert q["c"]["still"] >= 0.95 and q["d"]["still"] >= 0.95, q          # both read new digits
        assert q["c"]["moved"] > q["d"]["moved"] + 0.08, q                     # the convolutional one suffers less from a move
        assert q["c"]["moved"] < 0.75, q                                       # but it suffers, too
        assert q["h"][1] < 0.2 * q["h"][0], q
