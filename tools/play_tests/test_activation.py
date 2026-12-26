"""Activation function lab (site/js/play/activation-algo.js): the functions against NumPy and SciPy, slopes and gradients
against finite differences and an independent NumPy implementation, and every claim of the scenarios over five random starts."""
import json
import numpy as np
from scipy import integrate, special, stats

KEYS = ["lin", "step", "sigmoid", "tanh", "relu", "leaky", "elu", "gelu", "silu", "softplus"]
SEEDS = [1, 21, 22, 23, 24]


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} and {b.shape}"
    err = np.max(np.abs(a - b) / (1 + np.abs(b)))
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def ref(k, z, al=0.01, ae=1.0):
    """(value, slope) from NumPy and SciPy"""
    s = special.expit(z); pos = z > 0
    return {"lin": (z, np.ones_like(z)), "step": ((z >= 0) * 1.0, np.zeros_like(z)), "sigmoid": (s, s * special.expit(-z)), "tanh": (np.tanh(z), 1 / np.cosh(z) ** 2),
            "relu": (np.maximum(0, z), pos * 1.0), "leaky": (np.where(pos, z, al * z), np.where(pos, 1, al)), "elu": (np.where(pos, z, ae * np.expm1(z)), np.where(pos, 1, ae * np.exp(z))),
            "gelu": (z * stats.norm.cdf(z), stats.norm.cdf(z) + z * stats.norm.pdf(z)), "silu": (z * s, s + z * s * special.expit(-z)), "softplus": (np.logaddexp(0, z), s)}[k]


def test_functions_and_slopes_match_scipy(js):
    z = np.concatenate([np.linspace(-30, 30, 241), [0.0, -1e-9, 1e-9, 700.0, -700.0]])
    for al, ae in ((0.01, 1.0), (0.25, 1.7)):
        r = js(f"const z = {json.dumps(z.tolist())}; out = A.KEYS.map(k => {{ const F = A.fun(k, {{ al: {al}, ae: {ae} }}); return [z.map(F.f), z.map(F.df)]; }});")
        assert len(r) == len(KEYS)
        for k, (f, d) in zip(KEYS, r):
            with np.errstate(over="ignore"):
                a, b = ref(k, z, al, ae)
            close(f, a, 1e-13, f"{k} value"); close(d, b, 1e-13, f"{k} slope")


def test_slopes_by_finite_differences(js):
    r = js("const h = 1e-5, z = []; for (let q = -5.013; q < 5; q += 0.137) z.push(q); out = A.KEYS.map(k => { const F = A.fun(k); return z.map(q => [F.df(q), (F.f(q + h) - F.f(q - h)) / (2 * h)]); });")
    for k, rows in zip(KEYS, r):   # the grid steps over the corner at 0 (nearest point 0.03 away)
        rows = np.array(rows); close(rows[:, 0], rows[:, 1], 1e-8, f"{k} slope")


def test_erfc_matches_scipy(js):
    x = np.linspace(-6, 12, 361)
    r = np.array(js(f"out = {json.dumps(x.tolist())}.map(A.erfc);"))
    assert np.max(np.abs(r / special.erfc(x) - 1)) < 1e-12, "erfc: relative error"


def test_stated_ranges_and_largest_slopes(js):
    r = js("out = { smax: A.KEYS.map(k => A.FUN[k].smax), num: A.KEYS.map(k => { const F = A.fun(k); let m = 0; for (let z = -8; z <= 8; z += 0.001) m = Math.max(m, F.df(z)); return m; }), g: A.lowest('gelu'), s: A.lowest('silu'), flat: [A.flat('sigmoid', -6, 6), A.flat('tanh', -6, 6), A.flat('relu', -6, 6)] };")
    assert np.max(np.abs(np.array(r["smax"]) - r["num"])) < 1e-3, f"largest slopes {r['num']}"
    assert abs(r["g"]["a"] + 0.17) < 0.005 and abs(r["s"]["a"] + 0.2785) < 0.0005, "the dips of GELU and SiLU"
    sg, th, re = r["flat"]
    assert abs(sg[1][0] - 2.89) < 0.02 and abs(th[1][0] - 2.18) < 0.02 and len(re) == 1 and abs(re[0][1]) < 0.02, f"flat parts {r['flat']}"


def np_bank(v, act, X, Y, al, ae):
    n = (len(v) - 1) // 3; q = np.array(v[:-1]).reshape(n, 3)
    z = np.outer(X, q[:, 0]) + q[:, 1]; a, d = ref(act, z, al, ae); e = a @ q[:, 2] + v[-1] - Y
    back = (2 * e / len(X))[:, None]
    g = np.stack([(back * d * q[:, 2] * X[:, None]).sum(0), (back * d * q[:, 2]).sum(0), (back * a).sum(0)], 1)
    return np.mean(e ** 2), np.append(g.ravel(), (2 * e).mean())


def test_neuron_sums_train_like_numpy_adam(js):
    for act in ("tanh", "relu", "gelu", "elu"):
        r = js(f"const T = A.trainer({{ act: '{act}', K: 5, target: 'wave', start: 'spread', seed: 3, lr: 0.03 }}), v0 = A.flatten(T.B), g0 = A.flatten({{ N: T.g.N, c: T.g.c }}), L0 = T.L; for (let k = 0; k < 60; k++) T.step(); out = {{ X: T.X, Y: T.Y, v0, g0, L0, v: A.flatten(T.B), L: T.L }};")
        X, Y, v = np.array(r["X"]), np.array(r["Y"]), np.array(r["v0"])
        close(Y, np.sin(1.5 * X), 1e-12, "target")
        L, g = np_bank(v, act, X, Y, 0.01, 1.0); close(r["L0"], L, 1e-12, f"{act} loss"); close(r["g0"], g, 1e-12, f"{act} gradient")
        fd = [(np_bank(v + h, act, X, Y, 0.01, 1.0)[0] - np_bank(v - h, act, X, Y, 0.01, 1.0)[0]) / 2e-6 for h in 1e-6 * np.eye(len(v))]
        close(r["g0"], fd, 1e-6, f"{act} gradient by finite differences")
        m, s = np.zeros_like(v), np.zeros_like(v)
        for t in range(1, 61):
            _, g = np_bank(v, act, X, Y, 0.01, 1.0); m = 0.9 * m + 0.1 * g; s = 0.999 * s + 0.001 * g * g
            v = v - 0.03 * (m / (1 - 0.9 ** t)) / (np.sqrt(s / (1 - 0.999 ** t)) + 1e-8)
        close(r["v"], v, 1e-7, f"{act} after 60 Adam steps")


def test_deep_signal_and_gradient_match_numpy(js):
    for act, gain in (("sigmoid", 1), ("tanh", 1.5), ("gelu", 1.41)):
        r = js(f"const D = A.deep({{ act: '{act}', gain: {gain}, L: 4, seed: 5 }}); out = {{ W: D.W.map(w => [...w]), a: D.a.map(v => [...v]), g: D.g.map(v => [...v]), sig: D.sig, grad: D.grad }};")
        W = [np.array(w).reshape(100, 100) for w in r["W"]]; x = np.array(r["a"][0]).reshape(20, 100); e = np.array(r["g"][4]).reshape(20, 100)
        for w in W: assert abs(w.std() * 10 - gain) < 0.05, "spread of the weights"
        d = []
        for l, w in enumerate(W):
            z = x @ w.T; x, s = ref(act, z); d.append(s); close(np.array(r["a"][l + 1]).reshape(20, 100), x, 1e-10, f"{act} layer {l + 1}")
            close(r["sig"][l + 1], np.sqrt(np.mean(x ** 2)), 1e-10, "signal size")
        for l in range(3, -1, -1):
            e = (e * d[l]) @ W[l]; close(np.array(r["g"][l]).reshape(20, 100), e, 1e-10, f"{act} gradient {l}")
            close(r["grad"][l], np.sqrt(np.mean(e ** 2)), 1e-10, "gradient size")


def test_next_neuron_curvature_matches_integrals(js):
    r = js("out = ['sigmoid', 'tanh', 'relu'].map(act => A.nextNeuron({ act, center: false, seed: 1, n: 30 }));")
    for k, q in zip(("sigmoid", "tanh", "relu"), r):
        m1, m2 = (integrate.quad(lambda z: ref(k, np.array(z))[0] ** p * stats.norm.pdf(z), -9, 9)[0] for p in (1, 2))
        v = m2 - m1 ** 2   # E[a aᵀ] of two independent outputs: variance on the diagonal plus the square of the mean everywhere
        ev = np.sort(np.linalg.eigvalsh(np.array([[m2, m1 ** 2], [m1 ** 2, m2]])))[::-1]
        close(q["eig"], ev, 0.03, f"{k} curvatures (from 4,000 draws)"); close(ev, [v + 2 * m1 ** 2, v], 1e-12, "closed form")
        u = np.zeros(2)
        for p in q["path"][1:]:
            a = np.array(p["a"]); u = u - q["eta"] * (u @ a - np.array([1, -1]) @ a) * a; close(p["u"], u, 1e-9, f"{k} path")


def test_output_layer_against_scipy(js):
    z, y = [1.3, -0.4, 2.2], [0, 1, 0]
    for T in (1, 0.3, 4):
        r = js(f"const z = {z}, y = {y}, h = 1e-6; out = ['softmax', 'sigmoid', 'lin'].map(k => {{ const o = A.outLoss(k, z, y, {T}); return {{ q: o.q, L: o.L, g: o.g, fd: z.map((_, i) => {{ const a = z.slice(), b = z.slice(); a[i] += h; b[i] -= h; return (A.outLoss(k, a, y, {T}).L - A.outLoss(k, b, y, {T}).L) / (2 * h); }}) }}; }});")
        s = np.array(z) / T
        close(r[0]["q"], special.softmax(s), 1e-12, "softmax"); close(r[0]["L"], -special.log_softmax(s)[1], 1e-12, "cross-entropy")
        close(r[1]["q"], special.expit(s), 1e-12, "sigmoid"); close(r[1]["L"], -np.sum(np.array(y) * special.log_expit(s) + (1 - np.array(y)) * special.log_expit(-s)), 1e-12, "yes/no cross-entropy")
        for o in r: close(o["g"], o["fd"], 1e-7, "gradient by finite differences")
        if T == 1:
            for o in r: close(o["g"], np.array(o["q"]) - y, 1e-12, "gradient = output minus truth")


def runs(js, key):
    """per version: a list over the five seeds of what its run ends with"""
    return js(f"""const s = A.scenario('{key}'); out = s.variants.map((v, i) => {json.dumps(SEEDS)}.map(ws => {{ const o = A.scenarioSet(s, i); o.ws = ws;
  if (o.mx === 'sum') {{ const T = A.trainerFrom(o), L0 = T.L; for (let k = 0; k < s.E; k++) T.step(); return {{ L0, L: T.L, at: T.corners(), N: T.B.N, off: T.B.N.map((_, k) => T.off(k)), best: A.bestLine(o.tg).L, n0: A.trainerFrom(o).B.N }}; }}
  if (o.mx === 'next') {{ const N = A.nextFrom(o, s.E); return {{ hit: N.hit, last: N.path[s.E].dist, same: N.path.slice(1).every(p => p.d[0] * p.d[1] >= 0), eig: N.eig }}; }}
  if (o.mx === 'deep') {{ const D = A.deepFrom(o); return {{ sig: D.sig, grad: D.grad, slope: D.slope, on: D.sl.map(d => d.reduce((a, b) => a + b, 0) / d.length) }}; }}
  return o; }}));""")


def test_scenario_flat_smooth(js):
    r = js("out = ['sigmoid', 'tanh', 'relu'].map(k => A.fun(k).df(5)).concat([A.fun('tanh').df(0) / A.fun('sigmoid').df(0), A.fun('relu').df(-1e-9), A.fun('relu').df(1e-9), A.fun('softplus').f(-6)]);")
    assert abs(r[0] - 0.0066) < 5e-5 and r[1] < r[0] / 30 and r[2] == 1 and abs(r[3] - 4) < 1e-12 and r[4] == 0 and r[5] == 1 and r[6] > 0
    r = js("const z = []; for (let q = -6; q <= 6; q += 0.1) z.push(q); out = z.map(q => A.fun('softplus').df(q) - A.fun('sigmoid').f(q));")
    assert max(map(abs, r)) == 0, "the slope of softplus is the sigmoid"


def test_scenario_switch(js):
    step, sg = runs(js, "switch")
    for a, b in zip(step, sg):
        assert abs(a["at"][0] + 1) < 1e-12 and a["N"][0]["w"] == a["n0"][0]["w"], "the step neuron must not move"
        assert abs(b["at"][0] - 1) < 0.1 and b["N"][0]["w"] > 2 * b["n0"][0]["w"] and b["L"] < 0.02 < 0.15 < a["L"], f"sigmoid: {b['at']}, {b['L']}"


def test_scenario_linear(js):
    two, eight, relu = runs(js, "linear")
    for a, b, c in zip(two, eight, relu):
        assert abs(a["L"] - a["best"]) < 1e-3 and abs(b["L"] - a["best"]) < 1e-3 and a["best"] > 0.7, "linear neurons reach the best line and no more"
        assert c["L"] < 0.01, f"ReLU loss {c['L']}"


def test_scenario_bends(js):
    two, four, ten = runs(js, "bends")
    for a, b, c in zip(two, four, ten): assert a["L"] > 0.25 and b["L"] < 0.02 and c["L"] < 0.5 * b["L"] + 0.002, f"{a['L']}, {b['L']}, {c['L']}"
    assert np.mean([c["L"] for c in ten]) < 0.7 * np.mean([b["L"] for b in four]), "ten bends are better than four on average"


def test_scenario_dead(js):
    relu, leaky, elu, start = runs(js, "dead")
    for a, b, c, d in zip(relu, leaky, elu, start):
        assert a["off"][0] and a["N"] == a["n0"] and a["L"] > 0.9, "a dead neuron does not change"
        assert not b["off"][0] and b["L"] < 0.02 and c["L"] < 0.02 and d["L"] < 0.02, f"{b['L']}, {c['L']}, {d['L']}"


def test_scenario_center(js):
    sg, th, sh = runs(js, "center")
    for a, b, c in zip(sg, th, sh):
        assert a["same"] and not b["same"] and not c["same"], "with positive inputs both weights move the same way in every step"
        assert a["hit"] > 1.3 * b["hit"] > 0 and a["hit"] > c["hit"] > 0, f"steps {a['hit']}, {b['hit']}, {c['hit']}"
        assert a["eig"][0] / a["eig"][1] > 10 and abs(b["eig"][0] / b["eig"][1] - 1) < 0.01
    assert np.mean([a["hit"] for a in sg]) > 2 * np.mean([b["hit"] for b in th])


def test_scenario_deep_and_start(js):
    sg, th, re = runs(js, "deep")
    for a, b, c in zip(sg, th, re):
        assert a["grad"][0] < 1e-15 and max(a["slope"]) <= 0.25, "sigmoid"
        assert 0.02 < b["grad"][0] < 1 and 0.02 < b["sig"][-1] < 0.6 and b["slope"][-1] > 0.9, "tanh fades slowly"
        assert 0.1 < c["grad"][0] < 10 and 0.1 < c["sig"][-1] < 10 and 0.4 < np.mean(c["on"]) < 0.6, "ReLU keeps the size; half of the slopes are 1"
    xa, he, la = runs(js, "start")
    for a, b, c in zip(xa, he, la):
        assert a["sig"][-1] < 1e-3 and a["grad"][0] < 1e-3 and 0.1 < b["sig"][-1] < 10 and c["sig"][-1] > 1e3 and c["grad"][0] > 1e3, "Xavier fades, He stays, 2 explodes"
        ratio = (a["sig"][-1] / a["sig"][0]) ** (2 / 30); assert 0.4 < ratio < 0.6, f"mean square per layer: {ratio}"


def test_scenario_output_and_temperature(js):
    r = js("out = ['out', 'temp'].map(k => { const s = A.scenario(k); return s.variants.map((v, i) => { const o = A.scenarioSet(s, i), z = o.s.split(',').map(Number); return { o, q: A.outF(o.of, z, +o.T), task: A.TASK[o.ot] }; }); });")
    num, yes, one, tags = r[0]
    assert num["q"] == [2.1] and abs(yes["q"][0] - special.expit(2)) < 1e-12 and abs(sum(one["q"]) - 1) < 1e-12 and tags["q"][0] > 0.5 and tags["q"][1] > 0.5 and sum(tags["q"]) > 1
    for q in r[0]:
        assert q["task"]["out"] == q["o"]["of"] and [float(v) for v in q["o"]["s"].split(",")] == q["task"]["z"] and [float(v) for v in q["o"]["y"].split(",")] == q["task"]["y"], "scenario and task agree"
    plain, cold, hot = (q["q"] for q in r[1])
    close(plain, [0.659, 0.242, 0.099], 1e-3, "the example of section 6.3")
    assert cold[0] > 0.95 and max(hot) - min(hot) < 0.15 and np.argsort(hot).tolist() == np.argsort(plain).tolist() == np.argsort(cold).tolist()


def test_links_round_trip(js):
    r = js("const B = A.bank(5, 'spread', 2), t = A.bankText(B); out = [t, A.bankText(A.parseBank(t)), A.parseBank('1_2~x'), A.SCENARIOS.map(s => [s.key, s.variants.length, s.notes, s.E || 0])];")
    assert r[0] == r[1] and r[2] is None
    assert len({k for k, *_ in r[3]}) == len(r[3]) and all(2 <= n <= 4 for _, n, *_ in r[3])
