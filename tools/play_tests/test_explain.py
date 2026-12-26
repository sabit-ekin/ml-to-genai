"""Explainability lab (site/js/play/explain-algo.js, on top of section 4.15's c4xplib in site/js/widgets-ch04f.js)
against scikit-learn 1.4 and NumPy:
  permutation importance  sklearn.inspection.permutation_importance with the same model and the same shuffles
  partial dependence      sklearn.inspection.partial_dependence (method='brute', kind='both') on sklearn's own grid
  exact Shapley values    a NumPy enumeration over all orders, c4xplib.shapley, and efficiency (sum = f(x) - E f)
  LIME                    NumPy weighted least squares on the lab's own samples and weights
  the models              ridge by gradient descent vs Ridge, the first boosted tree vs DecisionTreeRegressor,
                          k-NN vs KNeighborsRegressor
The JS random draws (shuffles, LIME samples) are passed to NumPy, or NumPy's draws are passed to JS."""
import itertools
import json
import math
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} and {b.shape}"
    err = np.max(np.abs(a - b)) if a.size else 0.0
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def tree_at(t, x):
    while t.get("f") is not None:
        t = t["l"] if x[t["f"]] <= t["t"] else t["r"]
    return t["v"]


class JSModel(RegressorMixin, BaseEstimator):
    """The lab's trained model rebuilt in NumPy from A.exportModel (so sklearn can call predict)."""
    def __init__(self, spec=None, Xtr=None, ytr=None):
        self.spec, self.Xtr, self.ytr = spec, Xtr, ytr

    def fit(self, X, y):
        self.fitted_ = True
        return self

    def predict(self, X):
        X = np.asarray(X, float); s = self.spec
        if s["kind"] == "linear":
            return s["b"] + ((X - np.array(s["mu"])) / np.array(s["sd"])) @ np.array(s["w"])
        if s["kind"] == "boost":
            return np.array([s["f0"] + s["rate"] * sum(tree_at(t, x) for t in s["trees"]) for x in X])
        mu, sd = np.array(s["mu"]), np.array(s["sd"])
        Z, Q = (np.asarray(self.Xtr) - mu) / sd, (X - mu) / sd
        out = []
        for q in Q:
            d2 = ((Z - q) ** 2).sum(1)
            nb = np.lexsort((np.arange(len(d2)), d2))[: s["k"]]
            out.append(np.mean(np.asarray(self.ytr)[nb]))
        return np.array(out)


def lab(js, kind, copy=False, leak=False, steps="1e9", extra=""):
    return js(f"""const D = A.makeData({{copy: {json.dumps(copy)}, leak: {json.dumps(leak)}}});
      const m = A.model({kind!r}, D, {{}}); m.train({steps});
      {extra}
      out = Object.assign({{ D, spec: A.exportModel(m), pred: m.predictAll(D.Xte) }}, typeof extra_out === 'undefined' ? {{}} : extra_out);""")


def test_models_rebuild_in_numpy(js):
    for kind in ["linear", "boost", "knn"]:
        r = lab(js, kind, copy=True)
        D = r["D"]
        est = JSModel(r["spec"], D["Xtr"], D["ytr"]).fit(None, None)
        close(est.predict(D["Xte"]), r["pred"], 1e-9, f"{kind}: JS predictions vs the NumPy rebuild")


def test_linear_gd_reaches_ridge(js):
    # J = (1/n)||b + Z w - y||^2 + alpha ||w||^2 on standardized Z  ==  Ridge(alpha = n * alpha) on Z
    r = js("""const D = A.makeData({}); const m = A.model('linear', D, { steps: 20000 }); m.train(20000);
      out = { D, w: m.w, b: m.b, mu: m.mu, sd: m.sd, alpha: m.alpha };""")
    D = r["D"]; X = np.array(D["Xtr"]); y = np.array(D["ytr"])
    Z = (X - X.mean(0)) / X.std(0)
    rg = Ridge(alpha=len(y) * r["alpha"]).fit(Z, y)
    close(r["w"], rg.coef_, 1e-8, "ridge weights"); close([r["b"]], [rg.intercept_], 1e-8, "ridge intercept")
    close(r["mu"], X.mean(0), 1e-12, "means"); close(r["sd"], X.std(0), 1e-12, "standard deviations")


def test_first_tree_matches_sklearn(js):
    r = js("""const D = A.makeData({}); const y0 = A.L ? D.ytr : null, mu = D.ytr.reduce((s, v) => s + v, 0) / D.ytr.length;
      const t = A.fitTree(D.Xtr, D.ytr.map(v => v - mu), 2, 5); out = { D, t, pred: D.Xte.map(x => A.treeAt(t, x)) };""")
    D = r["D"]; X = np.array(D["Xtr"]); y = np.array(D["ytr"])
    # (sklearn trees work in float32, so its thresholds agree to about 1e-7)
    sk = DecisionTreeRegressor(max_depth=2, min_samples_leaf=5, random_state=0).fit(X, y - y.mean())
    assert sk.tree_.feature[0] == r["t"]["f"] and abs(sk.tree_.threshold[0] - r["t"]["t"]) < 1e-6, (sk.tree_.feature[0], sk.tree_.threshold[0], r["t"]["f"], r["t"]["t"])
    close(sk.predict(np.array(D["Xte"])), r["pred"], 1e-12, "depth-2 tree predictions")


def test_knn_matches_sklearn(js):
    r = js("""const D = A.makeData({copy: true}); const m = A.model('knn', D, { k: 7 }); m.train(1);
      out = { D, pred: m.predictAll(D.Xte), mu: m.mu, sd: m.sd };""")
    D = r["D"]; mu, sd = np.array(r["mu"]), np.array(r["sd"])
    sk = KNeighborsRegressor(n_neighbors=7).fit((np.array(D["Xtr"]) - mu) / sd, D["ytr"])
    close(sk.predict((np.array(D["Xte"]) - mu) / sd), r["pred"], 1e-12, "k-NN predictions")


def sklearn_shuffles(n, reps, seed):
    """The row orders sklearn's permutation_importance uses for every column: it draws one seed, then each repeat
    shuffles an index array in place and reindexes the already shuffled column, so the orders compose."""
    rs = np.random.RandomState(seed)
    rseed = rs.randint(np.iinfo(np.int32).max + 1)
    r2 = np.random.RandomState(rseed)
    idx, P, out = np.arange(n), np.arange(n), []
    for _ in range(reps):
        r2.shuffle(idx)
        P = P[idx]
        out.append(P.copy())
    return out


def test_permutation_importance_matches_sklearn(js):
    for kind, copy, leak in [("boost", False, False), ("linear", True, False), ("knn", False, True)]:
        reps = 8
        n = len(js("out = A.makeData({}).Xte"))
        P = sklearn_shuffles(n, reps, 0)
        r = lab(js, kind, copy, leak, extra=f"const extra_out = {{ pi: A.permImportance(m, D.Xte, D.yte, {json.dumps([p.tolist() for p in P])}) }};")
        D = r["D"]; est = JSModel(r["spec"], D["Xtr"], D["ytr"]).fit(None, None)
        sk = permutation_importance(est, np.array(D["Xte"]), np.array(D["yte"]), scoring="neg_mean_squared_error", n_repeats=reps, random_state=0)
        close(r["pi"]["imp"], sk.importances, 1e-9, f"{kind}: importances per shuffle")
        close(r["pi"]["mean"], sk.importances_mean, 1e-9, f"{kind}: mean importance")
        close(r["pi"]["sd"], sk.importances_std, 1e-9, f"{kind}: spread of the importance")


def test_permutation_importance_by_hand_on_lab_shuffles(js):
    r = lab(js, "boost", True, False, extra="const P = A.permIdx(D.Xte.length, 5, 11); const extra_out = { P, pi: A.permImportance(m, D.Xte, D.yte, P) };")
    D = r["D"]; est = JSModel(r["spec"], D["Xtr"], D["ytr"]).fit(None, None)
    X, y = np.array(D["Xte"]), np.array(D["yte"])
    base = np.mean((est.predict(X) - y) ** 2)
    want = []
    for j in range(X.shape[1]):
        row = []
        for p in r["P"]:
            Xs = X.copy(); Xs[:, j] = X[np.array(p), j]
            row.append(np.mean((est.predict(Xs) - y) ** 2) - base)
        want.append(row)
    close(r["pi"]["imp"], want, 1e-9, "importance on the lab's own shuffles")
    assert abs(r["pi"]["base"] - base) < 1e-9
    # the copy shares x1's importance: x1 alone (no copy) is worth more than x1 with its copy, for each model
    for kind in ["linear", "boost", "knn"]:
        a = lab(js, kind, False, extra="const extra_out = { m: A.permImportance(m, D.Xte, D.yte, A.permIdx(D.Xte.length, 10, 11)).mean };")["m"]
        b = lab(js, kind, True, extra="const extra_out = { m: A.permImportance(m, D.Xte, D.yte, A.permIdx(D.Xte.length, 10, 11)).mean };")["m"]
        assert b[0] < 0.8 * a[0] and b[3] > 0.05 * a[0], (kind, a, b)


def test_partial_dependence_matches_sklearn(js):
    for kind, j in [("boost", 0), ("boost", 1), ("knn", 1), ("linear", 2)]:
        r = lab(js, kind, copy=False)
        D = r["D"]; est = JSModel(r["spec"], D["Xtr"], D["ytr"]).fit(None, None)
        sk = partial_dependence(est, np.array(D["Xte"]), [j], method="brute", kind="both", grid_resolution=20)
        grid = sk["grid_values"][0].tolist()
        p = js(f"""const D = A.makeData({{}}); const m = A.model({kind!r}, D, {{}}); m.train(1e9); out = A.pd(m, D.Xte, {j}, {json.dumps(grid)});""")
        close(p["pd"], sk["average"][0], 1e-9, f"{kind}, feature {j}: partial dependence")
        close(p["ice"], sk["individual"][0], 1e-9, f"{kind}, feature {j}: ICE curves")
    # the lab's own grid: 5th to 95th percentile (linear interpolation), evenly spaced
    g = js("const D = A.makeData({}); out = { g: A.pdGrid(D.Xte, 0, 25), x: D.Xte.map(r => r[0]) }")
    close(g["g"], np.linspace(*np.percentile(g["x"], [5, 95]), 25), 1e-12, "grid")


def shapley_numpy(f, x, bg):
    """phi_j = average over all d! orders of v(S + j) - v(S), v(S) = mean over background rows with S fixed to x."""
    x, bg = np.asarray(x, float), np.asarray(bg, float); d = len(x)
    def v(S):
        Z = bg.copy(); Z[:, list(S)] = x[list(S)]
        return f(Z).mean()
    phi = np.zeros(d)
    orders = list(itertools.permutations(range(d)))
    for o in orders:
        S = []
        for j in o:
            a = v(S); S.append(j); phi[j] += (v(S) - a) / len(orders)
    return phi, v([]), f(x[None])[0]


def test_shapley_exact(js):
    for kind, copy, leak, row in [("boost", False, False, 0), ("boost", True, True, 7), ("knn", True, False, 3), ("linear", True, False, 5)]:
        r = lab(js, kind, copy, leak, extra=f"""const bg = A.background(D.Xtr, 40, 17), S = A.shapley(m, D.Xte[{row}], bg), O = A.shapleyOrders(m, D.Xte[{row}], bg);
          const extra_out = {{ bg, S, O: {{ phi: O.phi, base: O.base, fx: O.fx }}, tab: A.table(S, 0) }};""")
        D = r["D"]; est = JSModel(r["spec"], D["Xtr"], D["ytr"]).fit(None, None)
        phi, base, fx = shapley_numpy(est.predict, D["Xte"][row], r["bg"])
        S = r["S"]
        close(S["phi"], phi, 1e-9, f"{kind}: Shapley values vs NumPy over all orders")
        close(S["phi"], r["O"]["phi"], 1e-9, f"{kind}: coalitions vs section 4.15's c4xplib.shapley (orders)")
        assert abs(S["base"] - base) < 1e-9 and abs(S["fx"] - fx) < 1e-9
        assert abs(sum(S["phi"]) - (S["fx"] - S["base"])) < 1e-9, "efficiency: the values add up to f(x) - E f"
        d = len(S["phi"])
        assert len(r["tab"]) == 2 ** (d - 1) and abs(sum(t["w"] for t in r["tab"]) - 1) < 1e-12, "the weights of the 2^(d-1) coalitions sum to 1"
        assert abs(sum(t["part"] for t in r["tab"]) - S["phi"][0]) < 1e-12
    # a linear model on its background: phi_j = w_j (x_j - mean of the background column), in the features' own units
    r = lab(js, "linear", True, extra="const bg = A.background(D.Xtr, 60, 17), S = A.shapley(m, D.Xte[2], bg); const extra_out = { bg, S, x: D.Xte[2] };")
    s = r["spec"]; w = np.array(s["w"]) / np.array(s["sd"])
    close(r["S"]["phi"], w * (np.array(r["x"]) - np.array(r["bg"]).mean(0)), 1e-9, "linear model: closed form")


def test_shapley_section_example(js):
    # section 4.15's building-power model with interaction, 50 + 6T + 4P + 3TS, on its four background days
    r = js("""const L = A.L, f = L.MODELS.inter.f, m = { predict: f }, x = [1.5, -0.5, 1];
      out = { S: A.shapley(m, x, L.BG), O: L.shapley(f, x, L.BG).phi };""")
    close(r["S"]["phi"], r["O"], 1e-12, "section example")
    close(r["S"]["phi"], [6 * 1.5 + 1.5 * 1.5, 4 * -0.5, 1.5 * 1.5], 1e-12, "6T + 4P + 3TS at T=1.5, P=-0.5, S=1: each feature of TS gets half")


def test_lime_weighted_least_squares(js):
    for kind, width, row in [("boost", None, 4), ("knn", 0.6, 9), ("linear", 3.0, 1)]:
        w_js = "A.kernelWidth(D.names.length)" if width is None else str(width)
        r = lab(js, kind, copy=(kind == "linear"), extra=f"const U = A.limeDraw(250, D.names.length, 23), li = A.lime(m, D.Xte[{row}], D, {{ U, width: {w_js} }}); const extra_out = {{ li, U, x: D.Xte[{row}] }};")
        D = r["D"]; li = r["li"]; est = JSModel(r["spec"], D["Xtr"], D["ytr"]).fit(None, None)
        Xtr = np.array(D["Xtr"]); mu, sd = Xtr.mean(0), Xtr.std(0); U = np.array(r["U"]); x = np.array(r["x"])
        Z = mu + sd * U
        ys = est.predict(Z)
        d = np.sqrt((((x - mu) / sd - U) ** 2).sum(1))
        wd = li["width"]
        assert width is None and abs(wd - 0.75 * math.sqrt(len(x))) < 1e-12 or width == wd
        w = np.sqrt(np.exp(-d ** 2 / wd ** 2))
        close(li["w"], w, 1e-12, f"{kind}: kernel weights")
        Xa = np.hstack([np.ones((len(Z), 1)), Z]); sw = np.sqrt(w)
        th, *_ = np.linalg.lstsq(Xa * sw[:, None], ys * sw, rcond=None)
        close([li["b0"]] + li["beta"], th, 1e-6, f"{kind}: weighted least squares")
        close(li["contrib"], th[1:] * (x - mu), 1e-6, f"{kind}: contributions")
        assert abs(li["ess"] - w.sum() ** 2 / (w ** 2).sum()) < 1e-9
    # a linear model is its own best local line: LIME recovers its weights at any width
    r = lab(js, "linear", True, extra="const li = A.lime(m, D.Xte[0], D, { U: A.limeDraw(200, D.names.length, 5), width: 0.3 }); const extra_out = { li };")
    close(r["li"]["beta"], np.array(r["spec"]["w"]) / np.array(r["spec"]["sd"]), 1e-6, "LIME on a linear model")


def test_your_table(js):
    # breast-cancer: 29 number columns besides the target; the lab keeps your pick and the 4 that correlate most
    r = js("""const DA = require(require('path').resolve('site/js/play/data-algo.js'));
      const text = require('fs').readFileSync('site/data/samples/breast-cancer.csv', 'utf8'), t = DA.parse(text);
      const b = DA.build(t, { kind: 'target', label: 3, x: 0, maxRows: 300, seed: 1 });
      const y = b.X.map(p => DA.unscale(b.axes[1], p[1])), first = b.full.names.indexOf('mean radius');
      const D = A.fromTable(b.full.Z, y, b.full.names, { first, target: 'mean area' });
      const m = A.model('boost', D, {}); m.train(1e9);
      out = { D, Z: b.full.Z, y, names: b.full.names, r2: A.r2(m, D.Xte, D.yte) };""")
    D = r["D"]; Z = np.array(r["Z"]); y = np.array(r["y"])
    assert len(r["names"]) == 29 and len(D["names"]) == 5 and "mean radius" in D["names"], D["names"]
    test = {tuple(row) + (t,) for row, t in zip(D["Xte"], D["yte"])}   # the test rows must not help to choose the columns
    tr = [i for i in range(len(y)) if tuple(Z[i, D["keep"]]) + (y[i],) not in test]
    assert len(tr) == len(D["Xtr"])
    c = np.abs([np.corrcoef(Z[tr, j], y[tr])[0, 1] for j in range(29)])
    others = [j for j in np.argsort(-c, kind="stable") if r["names"][j] != "mean radius"][:4]
    assert sorted(D["keep"]) == sorted(others + [r["names"].index("mean radius")]), (D["keep"], others)
    assert len(D["Xte"]) == round(len(y) / 3) and len(D["Xtr"]) + len(D["Xte"]) == len(y)
    assert "keeps 5 of your 29" in D["notes"][0] and r["r2"] > 0.9, (D["notes"], r["r2"])
    assert "error" in js("out = A.fromTable([[1], [2]], [1, 2], ['a'])")


# ---------------------------------------------------------------- scenarios
def versions(js, key, ds=(0, 1, 2, 3, 4)):
    """The numbers of every version of a scenario (A.measure, as on the page), for several tables ("New table")."""
    return js(f"""const s = A.scenario({key!r});
      out = {json.dumps(list(ds))}.map(ds => s.variants.map((v, i) => {{ const f = Object.assign(A.full(A.scenarioSet(s, i, ds)), {{ ds }}), r = A.measure({key!r}, f);
        return Object.assign({{ row: f.row }}, r); }}));""")


def test_scenarios_are_well_formed(js):
    L = js("""out = A.SCENARIOS.map(s => ({ key: s.key, watch: s.watch, notes: s.notes, n: s.variants.length, see: s.variants.every(v => v.see && v.name),
      sets: s.variants.map((v, i) => A.scenarioSet(s, i)), keys: s.keys,
      back: s.variants.every((v, i) => JSON.stringify(A.full(A.scenarioSet(s, i))) === JSON.stringify(Object.assign({}, A.DEF, A.scenarioSet(s, i)))) }));""")
    assert 5 <= len(L) <= 10 and len({s["key"] for s in L}) == len(L)
    for s in L:
        assert 2 <= s["n"] <= 4 and s["see"] and s["watch"] and s["notes"] and s["back"], s["key"]
        assert len({json.dumps(q, sort_keys=True) for q in s["sets"]}) == s["n"], f"{s['key']}: two versions are the same"
        assert all(k in s["keys"] for q in s["sets"] for k in q), f"{s['key']}: a setting is missing in keys"


def test_nearest_neighbors_match_a_full_sort(js):
    r = js("""const D = A.makeData({ copy: true }), m = [1, 3, 10].map(k => A.model('knn', D, { k })); m.forEach(q => q.train(1));
      out = { Xtr: D.Xtr, ytr: D.ytr, Xte: D.Xte, p: m.map(q => q.predictAll(D.Xte)) };""")
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(r["Xtr"])
    for k, p in zip([1, 3, 10], r["p"]):
        q = KNeighborsRegressor(k, algorithm="brute").fit(sc.transform(r["Xtr"]), r["ytr"]).predict(sc.transform(r["Xte"]))
        close(p, q, 1e-9, f"k-NN with k = {k}")


def test_pair_shuffle_by_hand(js):
    r = js("""const f = A.full({ m: 'knn', cp: 1, tg: 1 }), W = A.world(f);
      out = { D: W.D, spec: A.exportModel(W.m), imp: A.importance(f), one: A.importance(Object.assign({}, f, { tg: 0 })), P: A.permIdx(100, 20, 11), once: A.shuffleOnce(W.m, W.D.Xte, W.D.yte, 3, A.permIdx(100, 20, 11)[0], [0, 3]) };""")
    X, y = np.array(r["D"]["Xte"]), np.array(r["D"]["yte"])
    m = JSModel(r["spec"], r["D"]["Xtr"], r["D"]["ytr"])
    base = np.mean((m.predict(X) - y) ** 2); hand = []
    for p in r["P"]:
        Z = X.copy(); Z[:, [0, 3]] = X[p][:, [0, 3]]; hand.append(np.mean((m.predict(Z) - y) ** 2) - base)
    close(r["imp"]["imp"][0], hand, 1e-9, "both columns shuffled together"); close(r["imp"]["imp"][3], hand, 1e-9, "the copy shows the same")
    close(r["imp"]["imp"][1:3], r["one"]["imp"][1:3], 1e-12, "the other columns do not change")
    close(r["once"]["imp"], hand[0], 1e-9, "the shuffle replay of a pair")


def test_training_row_importance_by_hand(js):
    r = js("""const f = A.full({ m: 'knn', k: 1, pr: 'train' }), W = A.world(f); out = { D: W.D, spec: A.exportModel(W.m), imp: A.importance(f), P: A.permIdx(200, 20, 11) };""")
    X, y = np.array(r["D"]["Xtr"]), np.array(r["D"]["ytr"])
    m = JSModel(r["spec"], X, y)
    assert abs(r["imp"]["base"]) < 1e-12, "k = 1 repeats its own training rows"
    for j in range(3):
        hand = []
        for p in r["P"]:
            Z = X.copy(); Z[:, j] = X[p, j]; hand.append(np.mean((m.predict(Z) - y) ** 2))
        close(r["imp"]["imp"][j], hand, 1e-9, f"importance of column {j} on the training rows")


def test_scenario_copy(js):
    for a, c, p in versions(js, "copy"):
        assert a["imp"][0] > 10 and a["imp"][0] > 2.5 * a["imp"][1], "x1 alone counts a lot"
        assert c["imp"][0] < 0.5 * a["imp"][0] and c["imp"][3] < 0.5 * a["imp"][0], "with the copy both look much less important"
        assert abs(c["r2"] - a["r2"]) < 0.035, "the model is about as good as before"
        assert 0.9 < p["imp"][0] / a["imp"][0] < 1.2 and p["imp"][0] == p["imp"][3], "together the full importance is back"


def test_scenario_train(js):
    R = versions(js, "train")
    for tr, te, ten in R:
        assert tr["r2"] > 0.999999 and te["r2"] < 0.95, "k = 1 has memorized the training rows"
        assert tr["imp"][2] > 1, "the useless x3 gets a bar on the training rows"
        assert ten["imp"][2] < 0.25 * tr["imp"][2], "with 10 neighbors x3 is small on the training rows"
    te = np.array([q[1]["imp"][2] for q in R])
    assert abs(np.median(te)) < 0.3 and te.min() < 0 < te.max(), "on held-out rows x3 is near zero, a little above or below"
    assert R[0][1]["imp"][2] < 0.2 * R[0][0]["imp"][2], "the table the lab opens with"


def test_scenario_hide(js):
    for lin, tree, x1 in versions(js, "hide"):
        assert lin["impF"] < 0.3 and np.ptp(lin["rises"]) < 1e-9, "linear: parallel lines, almost no importance"
        assert tree["impF"] > 3 and tree["avg"] < 0.45 * tree["one"], "trees: the average moves much less than a single row"
        assert tree["up"] >= 25 and tree["down"] >= 25, "trees: some rows go up, others down"
        assert x1["rise"] > 7 and x1["up"] >= 90 and x1["down"] <= 10, "x1: the average rises steeply and most rows rise with it"


def test_scenario_row(js):
    for up, zero, down in versions(js, "row"):
        assert all(q["x"][1] > 1 for q in (up, zero, down)), "x2 is above 1 in all three rows"
        assert up["x"][0] > 0 and up["phi"][1] > 0.6, "x1 positive: x2 pushes up"
        assert down["x"][0] < 0 and down["phi"][1] < -0.6, "x1 negative: x2 pushes down"
        assert abs(zero["phi"][1]) < 0.12, "almost no share"
        for q in (up, zero, down):
            assert abs(q["base"] + sum(q["phi"]) - q["fx"]) < 1e-9, "the shares add up"


def test_scenario_draws(js):
    for a, b, c in versions(js, "draws"):
        assert all(q["ok"] for q in (a, b, c)) and a["row"] == b["row"] == c["row"]
        for j in (0, 1):
            assert a["sd"][j] > 1.8 * b["sd"][j] and b["sd"][j] > c["sd"][j], "more samples, less spread"


def test_scenario_width(js):
    for n, d, w in versions(js, "width"):
        for j in (0, 1):
            e = [abs(q["mean"][j] - q["tru"][j]) for q in (n, d, w)]
            assert e[0] < e[1] < e[2], "narrow is closest to the true slope, wide the farthest"
        assert n["sd"][0] > 1.4 * d["sd"][0] and n["ess"] < 70 < 250 < d["ess"] and w["ess"] > 590, "narrow: few samples count; wide: all"
        assert abs(w["mean"][1]) < 0.25 * w["tru"][1], "wide: x2 seems to do almost nothing"
        assert abs(n["tru"][0] - (3 + 2 * n["x"][1])) < 1e-12 and abs(n["tru"][1] - 2 * n["x"][0]) < 1e-12


def test_scenario_leak(js):
    for clean, leak, line in versions(js, "leak"):
        assert clean["imp"][0] > clean["imp"][1] > 3 and abs(clean["imp"][2]) < 0.3 and clean["r2"] < 0.93, "the clean table"
        for q in (leak, line):
            assert q["r2"] > 0.94 and q["r2"] > clean["r2"] + 0.03 and q["imp"][3] > 0.95 * sum(map(abs, q["imp"])), "one column takes all"


def test_wide_lime_is_the_plain_least_squares_plane(js):
    """With a huge width LIME becomes ordinary least squares on its samples."""
    r = js("""const f = A.full({ row: 5, ns: 600, w: 1000 }), W = A.world(f), l = A.lime(W.m, W.D.Xte[5], W.D, { U: A.limeDraw(600, 3, 23), width: 1000 }); out = { Z: l.Zs, y: l.ys, beta: l.beta };""")
    Z = np.array(r["Z"]); b = np.linalg.lstsq(np.c_[np.ones(len(Z)), Z], np.array(r["y"]), rcond=None)[0]
    close(r["beta"], b[1:], 2e-3, "wide LIME and ordinary least squares")
