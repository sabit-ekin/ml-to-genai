"""Loss function lab (site/js/play/loss-algo.js): losses and slopes against NumPy, SciPy, scikit-learn and finite differences,
the best lines and boundaries against independent solvers, and every claim of the scenarios."""
import json
import warnings
import numpy as np
from scipy import optimize, special

SEEDS = [1, 21, 22, 23, 24]
P = {"d": 1, "t": 0.9, "ga": 2, "ep": 0.1}


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} and {b.shape}"
    err = np.max(np.abs(a - b) / (1 + np.abs(b)))
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def reg(k, r, p=P):
    """loss of a residual, from NumPy and SciPy"""
    return {"sq": r ** 2, "abs": np.abs(r), "huber": special.huber(p["d"], r), "lcosh": np.logaddexp(r, -r) - np.log(2),
            "quant": np.maximum(p["t"] * -r, (p["t"] - 1) * -r)}[k]


def cls(k, z, y, p=P):
    """loss of a score with the truth y"""
    s = np.where(y == 1, 1, -1); q = special.expit(s * z); ce = np.logaddexp(0, -s * z); t = np.where(y == 1, 1 - p["ep"] / 2, p["ep"] / 2)
    return {"ce": ce, "sqp": (special.expit(z) - y) ** 2, "hinge": np.maximum(0, 1 - s * z), "focal": (1 - q) ** p["ga"] * ce,
            "soft": -t * special.log_expit(z) - (1 - t) * special.log_expit(-z), "zo": (s * z <= 0) * 1.0}[k]


def test_regression_losses(js):
    r = np.concatenate([np.linspace(-9, 9, 145), [0, 1e-9, 700.0]])
    for p in (P, {**P, "d": 0.3, "t": 0.25}):
        out = js(f"const r = {json.dumps(r.tolist())}, p = {json.dumps(p)}; out = A.REGK.map(k => r.map(v => A.REG[k].f(v, p)));")
        for k, v in zip(["sq", "abs", "huber", "lcosh", "quant"], out): close(v, reg(k, r, p), 1e-12, k)


def test_classification_losses(js):
    z = np.concatenate([np.linspace(-9, 9, 145), [40.0, -40.0]])
    for p in (P, {**P, "ga": 5, "ep": 0.3}):
        for y in (0, 1):
            out = js(f"const z = {json.dumps(z.tolist())}, p = {json.dumps(p)}; out = A.CLSK.map(k => z.map(v => A.CLS[k].f(v, {y}, p)));")
            for k, v in zip(["ce", "sqp", "hinge", "focal", "soft", "zo"], out): close(v, cls(k, z, np.full(z.shape, y), p), 1e-12, f"{k} y={y}")


def test_slopes_by_finite_differences(js):
    r = js("""const h = 1e-5, X = []; for (let q = -5.013; q < 5; q += 0.137) X.push(q); out = {};
      A.REGK.forEach(k => { out[k] = X.map(r => [A.REG[k].g(r, A.P0), (A.REG[k].f(r + h, A.P0) - A.REG[k].f(r - h, A.P0)) / 2 / h]); });
      A.CLSK.forEach(k => [0, 1].forEach(y => { out[k + y] = X.map(z => [A.CLS[k].g(z, y, A.P0), (A.CLS[k].f(z + h, y, A.P0) - A.CLS[k].f(z - h, y, A.P0)) / 2 / h]); }));
      ['sq', 'lcosh'].forEach(k => { out[k + ' second'] = X.map(r => [A.REG[k].h(r), (A.REG[k].g(r + h) - A.REG[k].g(r - h)) / 2 / h]); });
      ['ce', 'sqp', 'soft', 'focal'].forEach(k => { out[k + ' second'] = X.map(z => [A.CLS[k].h(z, 1, A.P0), (A.CLS[k].g(z + h, 1, A.P0) - A.CLS[k].g(z - h, 1, A.P0)) / 2 / h]); });""")
    for k, v in r.items():
        v = np.array(v); close(v[:, 0], v[:, 1], 1e-6, k)


def test_identities(js):
    r = js("""const p0 = { ga: 0, ep: 0 }, Z = [-7, -2, -0.3, 0.8, 4]; out = [0, 1].flatMap(y => Z.map(z => { const q = A.sig(z); return [A.CLS.focal.f(z, y, p0) - A.CLS.ce.f(z, y), A.CLS.focal.g(z, y, p0) - A.CLS.ce.g(z, y), A.CLS.soft.f(z, y, p0) - A.CLS.ce.f(z, y),
      A.CLS.ce.g(z, y) - (q - y), A.CLS.sqp.g(z, y) - 2 * (q - y) * q * (1 - q), A.REG.quant.f(z, { t: 0.5 }) - A.REG.abs.f(z) / 2]; }));""")
    close(r, np.zeros((10, 6)), 1e-12, "gamma 0 and epsilon 0 give cross-entropy; its gradient is p - y; tau 0.5 is half the absolute error")


def line_data(js, name, seed=0):
    return np.array(js(f"out = A.DR.{name}.make({seed or ''});"))


def obj(k, X, w, h, p=P): return np.mean(reg(k, h + w * (X[:, 0] - 5) - X[:, 1], p))


def test_best_constant(js):
    for name in ("eight", "glitch", "price"):
        X = line_data(js, name); y = X[:, 1]
        r = js(f"const X = A.DR.{name}.make(); out = A.REGK.map(k => A.fitReg(k, A.P0, X, 'const'));")
        assert abs(r[0]["h"] - y.mean()) < 1e-12 and abs(r[1]["h"] - np.median(y)) < 1e-12, "mean and median"
        close(r[4]["h"], np.quantile(y, 0.9, method="averaged_inverted_cdf"), 1e-12, "quantile, middle of the range")
        for k, q in zip(["huber", "lcosh"], (r[2], r[3])):
            b = optimize.minimize_scalar(lambda h: obj(k, X, 0, h), bounds=(0, 10), method="bounded", options={"xatol": 1e-10})
            assert q["w"] == 0 and obj(k, X, 0, q["h"]) <= b.fun + 1e-10, f"{name} {k}"
            if k == "lcosh": close(q["h"], b.x, 1e-5, k)


def test_best_line(js):
    from sklearn.linear_model import QuantileRegressor
    for name in ("clean", "glitch", "price", "eight"):
        for seed in ([0] if name == "eight" else [0] + SEEDS[1:3]):
            X = line_data(js, name, seed); u = X[:, :1] - 5; y = X[:, 1]
            r = js(f"const X = {json.dumps(X.tolist())}; out = A.REGK.map(k => A.fitReg(k, A.P0, X, 'line'));")
            close([r[0]["w"], r[0]["h"]], np.polyfit(u[:, 0], y, 1), 1e-10, "least squares")
            for k, q, t in (("abs", r[1], 0.5), ("quant", r[4], 0.9)):   # the best line need not be the only one: compare the value
                m = QuantileRegressor(quantile=t, alpha=0, solver="highs").fit(u, y)
                close(obj(k, X, q["w"], q["h"]), obj(k, X, m.coef_[0], m.intercept_), 1e-9, f"{name} {k}")
            for k, q in (("huber", r[2]), ("lcosh", r[3])):
                b = min((optimize.minimize(lambda v: obj(k, X, *v), s, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-13, "maxiter": 4000}) for s in ([0, 5], [0.6, 4.6])), key=lambda b: b.fun)
                assert obj(k, X, q["w"], q["h"]) <= b.fun + 1e-10, f"{name} {k}"; assert q["g"] < 1e-7, "gradient 0"


def total(k, X, t, cw=1, p=P): return np.mean(np.where(X[:, 2] == 1, cw, 1) * cls(k, X[:, :2] @ t[:2] + t[2], X[:, 2], p)) + 0.005 * (t[0] ** 2 + t[1] ** 2)


def test_best_boundary(js):
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    for name in ("room", "label", "rare", "mixed"):
        X = np.array(js(f"out = A.DC.{name}.make();")); n = len(X)
        for cw in (1, 9):
            r = js(f"const X = A.DC.{name}.make(); out = {{}}; ['ce', 'sqp', 'hinge', 'focal', 'soft'].forEach(k => {{ out[k] = A.fitCls(k, A.P0, {cw}, X); }});")
            C, w = 1 / (n * 0.01), {0: 1, 1: cw}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); m = LogisticRegression(C=C, class_weight=w, tol=1e-12, max_iter=10000).fit(X[:, :2], X[:, 2])
            close(r["ce"]["t"], np.append(m.coef_[0], m.intercept_), 1e-4, f"{name} logistic regression")
            s = SVC(kernel="linear", C=C, class_weight=w, tol=1e-8).fit(X[:, :2], X[:, 2])
            a, b = total("hinge", X, np.array(r["hinge"]["t"]), cw), total("hinge", X, np.append(s.coef_[0], s.intercept_), cw)
            assert a <= b + 2e-4 and a >= b - 1e-6, f"{name} linear SVM: {a} and {b}"
            for k in ("sqp", "focal", "soft"):   # not bowls (except soft): the point found is flat, and no start of SciPy finds a lower one
                t = np.array(r[k]["t"]); g = optimize.approx_fprime(t, lambda v: total(k, X, v, cw), 1e-6); assert np.max(np.abs(g)) < 1e-5, f"{name} {k}: gradient {g}"
                q = min(optimize.minimize(lambda v: total(k, X, v, cw), s0, tol=1e-10).fun for s0 in ([0, 0, 0], [2, 1, 0], [-1, 2, 0], [1, -1, 1]))
                assert total(k, X, t, cw) <= q + 1e-7, f"{name} {k}: {total(k, X, t, cw)} and {q}"


def test_training_reaches_the_best_boundary(js):
    r = js("out = []; Object.keys(A.DC).forEach(d => { const X = A.DC[d].make(); [1, 9].forEach(cw => ['ce', 'sqp', 'hinge', 'focal', 'soft'].forEach(k => { const T = A.path(k, A.P0, cw, X), f = A.fitCls(k, A.P0, cw, X); out.push([d + ' ' + k + ' ' + cw, A.costCls(k, A.P0, cw, X, T[A.STEPS]), f.J, A.costCls(k, A.P0, cw, X, T[0])]); })); });")
    for name, a, b, start in r: assert b - 1e-6 <= a < b + 0.03 * (start - b), f"{name}: {a} after training, best {b}"


def versions(js, key, expr):
    return js(f"const s = A.scenario('{key}'); out = s.variants.map((v, i) => {{ const o = A.scenarioSet(s, i), F = A.focusOf(o), X = o.mx === 'line' ? A.DR[o.dr].make() : o.mx === 'bound' ? A.DC[o.dc].make() : null; return {expr}; }});")


def test_scenario_structure(js):
    r = js("out = A.SCENARIOS.map(s => [s.key, s.variants.map((v, i) => { const o = A.scenarioSet(s, i), F = A.focusOf(o); return [o.mx, F.k, o.fo, Object.keys(o).every(k => k in A.SCN_DEF)]; })]);")
    assert len(r) == 11 and len({k for k, _ in r}) == 11
    for k, v in r:
        assert len({q[0] for q in v}) == 1, f"{k}: every version in the same tab"
        assert all(q[3] and (not q[2] or q[1] == q[2]) for q in v), f"{k}: the focus is one of the ticked losses"


def test_scenario_outlier(js):
    sq, ab, hu = versions(js, "outlier", "A.fitReg(F.k, F.p, X, o.md)"); clean = js("out = A.fitReg('sq', A.P0, A.DR.clean.make(), 'line');")
    assert abs(sq["w"] - clean["w"]) > 0.2 and abs(ab["w"] - clean["w"]) < 0.06 and abs(hu["w"] - clean["w"]) < 0.06, (sq, ab, hu, clean)
    for s in SEEDS:   # and for other readings
        X = line_data(js, "glitch", s); C = line_data(js, "clean", s); f = lambda k, D: js(f"out = A.fitReg('{k}', A.P0, {json.dumps(D.tolist())}, 'line');")["w"]
        c = f("sq", C); assert abs(f("sq", X) - c) > 2 * max(abs(f("abs", X) - c), abs(f("huber", X) - c)), s


def test_scenario_middle(js):
    a, b = versions(js, "middle", "A.fitReg(F.k, F.p, X, o.md).h"); y = line_data(js, "eight")[:, 1]
    assert abs(a - 3.75) < 1e-9 and abs(b - 3.1) < 1e-9 and np.sum(y < a) == 6 and np.sum(y < b) == np.sum(y > b) == 4
    assert sorted(y)[-1] == 9 and sorted(y)[0] == 2 and sorted(y)[-2] == 4.1


def test_scenario_price(js):
    X = line_data(js, "price"); r = versions(js, "price", "A.fitReg(F.k, F.p, X, o.md)"); share = []
    for q, t in zip(r, (0.1, 0.5, 0.9)):
        e = X[:, 1] - q["h"] - q["w"] * (X[:, 0] - 5); share.append((np.mean(e < -1e-9), np.mean(e < 1e-9))); assert share[-1][0] <= t + 1e-9 <= share[-1][1] + 2e-9, (t, share)
    assert share[0][0] < 0.12 and 0.85 < share[2][0] <= 0.9
    for x in (1, 5, 9): v = [q["h"] + q["w"] * (x - 5) for q in r]; assert v[0] < v[1] < v[2]
    assert r[2]["w"] - r[0]["w"] > 0.3, "the band becomes wider"


def test_scenario_corner(js):
    sq, ab, hu = versions(js, "corner", "A.descend('reg', F.k, { x: +o.r, eta: +o.eta, n: s.E, p: F.p })")
    assert abs(sq[-1]) < 1e-9 and abs(hu[-1]) < 1e-3, (sq[-1], hu[-1])
    assert np.allclose(np.abs(np.diff(ab)), 0.4) and np.allclose(sorted({round(v, 6) for v in ab[-10:]}), [-0.3, 0.1]), "equal steps, back and forth"
    assert np.allclose(np.diff(hu)[:5], -0.4) and abs(hu[-1]) < abs(hu[-2]) < abs(hu[-3])


def test_scenario_sure(js):
    ce, sq, zo = versions(js, "sure", "[0.01, 0.1, 0.5].map(p => A.CLS[F.k].f(A.logit(p), 1, F.p)).concat([A.CLS[F.k].f(+o.z, 1, F.p), A.sig(+o.z)])")
    assert abs(ce[0] - ce[1] - np.log(10)) < 1e-12 and round(np.log(10), 1) == 2.3 and round(ce[4], 2) == 0.01
    assert sq[0] < 1 and sq[0] / sq[1] < 1.22 and zo[:3] == [1, 1, 1]
    r = js("const z = Array.from({ length: 200 }, (_, i) => -30 + i * 0.3); out = [Math.max(...z.map(q => A.CLS.sqp.f(q, 1))), z.every(q => A.CLS.zo.g(q, 1) === 0)];"); assert r[0] <= 1 and r[1]


def test_scenario_stuck(js):
    ce, sq = versions(js, "stuck", "A.descend('cls', F.k, { x: +o.z, y: +o.y, eta: +o.eta, n: s.E, p: F.p }).map(A.sig)")
    assert ce[-1] > 0.98 and sq[-1] < 0.01, (ce[-1], sq[-1])
    g = js("out = [A.CLS.ce.g(-6, 1), A.CLS.sqp.g(-6, 1)];"); assert -1 < g[0] < -0.99 and abs(g[1]) < 0.006


def test_scenario_easy(js):
    ce, two, five = versions(js, "easy", "[A.sig(+o.z), A.CLS[F.k].f(+o.z, 1, F.p), A.CLS[F.k].f(A.logit(0.1), 1, F.p)]")
    assert round(ce[0], 2) == 0.90 and round(ce[1], 3) == 0.105 and 95 < ce[1] / two[1] < 105 and five[1] < 1e-5
    assert two[2] > 1.8 and five[2] > 1.3, "the hard example still counts"


def test_scenario_never(js):
    r = versions(js, "never", "A.descend('cls', F.k, { x: +o.z, y: +o.y, eta: +o.eta, n: s.E, p: F.p })")
    assert np.all(np.diff(r[0]) > 0) and r[0][-1] > 5.5
    for path, ep, z in ((r[1], 0.1, 2.94), (r[2], 0.3, 1.73)):
        best = np.log((1 - ep / 2) / (ep / 2)); assert round(best, 2) == z and abs(path[-1] - best) < 0.01, (path[-1], best)


def test_scenario_room(js):
    for s in ["", *SEEDS]:
        r = js(f"const X = A.DC.room.make({s}); out = ['ce', 'hinge'].map(k => {{ const f = A.fitCls(k, A.P0, 1, X); return [A.pulls(k, A.P0, X, f.t), A.judge(f.t, X).ok, f.t]; }});")
        assert r[0][0] == 16 and r[1][0] <= 5, (s, r)
        assert r[0][1] == r[1][1] == 16, "both boundaries separate the groups"
        # only the points on the margin count: without the others the hinge boundary stays
        q = js(f"const X = A.DC.room.make({s}), t = {json.dumps(r[1][2])}; out = A.fitCls('hinge', A.P0, 1, X.filter(q => (q[2] ? 1 : -1) * A.scoreOf(t, q) < 1.001)).t;")
        close(q, r[1][2], 1e-3, "the points on the margin alone give the same boundary")


def test_scenario_label(js):
    for s in ["", *SEEDS]:
        ce, hi, sq = js(f"out = ['ce', 'hinge', 'sqp'].map(k => A.angle(A.fitCls(k, A.P0, 1, A.DC.room.make({s})).t, A.fitCls(k, A.P0, 1, A.DC.label.make({s})).t));")
        assert ce > 5 and hi > 5 and sq < 3 and sq < min(ce, hi) / 5, (s, ce, hi, sq)
    ce, hi, sq = js("out = ['ce', 'hinge', 'sqp'].map(k => A.angle(A.fitCls(k, A.P0, 1, A.DC.room.make()).t, A.fitCls(k, A.P0, 1, A.DC.label.make()).t));"); assert ce > 45 and hi > 25 and sq < 3


def test_scenario_rare(js):
    a, b, c = versions(js, "rare", "A.judge(A.fitCls(F.k, F.p, F.cw, X).t, X)")
    assert (a["tp"], b["tp"], c["tp"]) == (1, 6, 1) and a["pos"] == 6 and a["n"] == 60 and a["ok"] == 54 and b["fp"] > a["fp"] + 5, (a, b, c)
    d = [js(f"const X = A.DC.rare.make({s}); out = [A.judge(A.fitCls('ce', A.P0, 1, X).t, X), A.judge(A.fitCls('ce', A.P0, 9, X).t, X), A.judge(A.fitCls('focal', A.P0, 1, X).t, X)];") for s in SEEDS + [5, 6, 7, 10, 12]]
    m = np.mean([[q["tp"] for q in r] for r in d], 0); assert m[1] > m[0] + 2 and abs(m[2] - m[0]) < 1, m


def test_links(js):
    r = js("const X = A.DR.price.make(), Y = A.DC.rare.make(); out = [JSON.stringify(A.parsePts(A.ptsText(X), false)) === JSON.stringify(X), JSON.stringify(A.parsePts(A.ptsText(Y), true)) === JSON.stringify(Y), A.parsePts('1_2~x_3', false), A.parsePts('1_2_1~2_2_1', true), A.parsePts('', false), Object.values(A.DR).every(d => d.make()[d.mark])];")
    assert r == [True, True, None, None, None, True]
