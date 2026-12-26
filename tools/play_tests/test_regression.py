"""Regression lab (site/js/play/regression-algo.js) against scikit-learn 1.4 and NumPy.

Penalty scaling used by the lab (documented in regression-algo.js), with Z = standardized features:
  ridge  (1/2n)||r||^2 + (lam/2)||b||^2      -> Ridge(alpha=n*lam) == ElasticNet(alpha=lam, l1_ratio=0)
  lasso  (1/2n)||r||^2 + lam||b||_1          -> Lasso(alpha=lam)
  enet   (1/2n)||r||^2 + lam(rho||b||_1 + (1-rho)/2||b||^2) -> ElasticNet(alpha=lam, l1_ratio=rho)
  Huber  sklearn's own objective             -> HuberRegressor(epsilon, alpha)
"""
import warnings
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor
from sklearn.linear_model._huber import _huber_loss_and_gradient
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler

GRID = list(np.linspace(-0.97, 0.97, 41))


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    err = np.max(np.abs(a - b))
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def feats(x, basis="poly", degree=3, centers=8, width=0.25):
    x = np.asarray(x, float)[:, None]
    if basis == "rbf":
        c = np.linspace(-1, 1, centers)[None, :]
        return np.exp(-(x - c) ** 2 / (2 * width ** 2))
    return np.hstack([x ** (j + 1) for j in range(degree)])


def run(js, preset, n, noise, seed, params, extra=""):
    return js(f"""
const D = A.makeData({preset!r}, {{n: {n}, noise: {noise}, seed: {seed}}});
const m = A.fit(D.x, D.y, {params});
out = {{x: D.x, y: D.y, P: {GRID}.map(g => m.predict(g)), PX: D.x.map(v => m.predict(v)), beta: m.beta || null, b0: m.b0 == null ? null : m.b0 {extra}}};
""")


def scaled(r, **kw):
    F = feats(r["x"], **kw)
    sc = StandardScaler().fit(F)
    return sc.transform(F), sc.transform(feats(GRID, **kw)), np.array(r["y"])


def test_least_squares_poly_and_rbf(js):
    for preset, deg in [("sine", 1), ("sine", 5), ("step", 9), ("linear", 12)]:
        r = run(js, preset, 50, 0.2, 3, f"{{method: 'ols', degree: {deg}}}")
        Z, Zg, y = scaled(r, degree=deg)
        sk = LinearRegression().fit(Z, y)
        close(r["P"], sk.predict(Zg), 1e-7, f"OLS degree {deg} predictions")
        close(r["beta"], sk.coef_, 1e-5 * max(1, np.abs(sk.coef_).max()), f"OLS degree {deg} coefficients")
    r = run(js, "sine", 40, 0.2, 4, "{method: 'ols', basis: 'rbf', centers: 9, width: 0.3}")
    Z, Zg, y = scaled(r, basis="rbf", centers=9, width=0.3)
    close(r["P"], LinearRegression().fit(Z, y).predict(Zg), 1e-7, "OLS with RBF features")


def test_leverage_and_cooks_distance(js):
    for preset, deg in [("leverage", 1), ("outliers", 3), ("sine", 12)]:
        r = run(js, preset, 45, 0.25, 5, f"{{method: 'ols', degree: {deg}}}", ", lev: m.lev, cook: m.cook, s2: m.s2")
        x, y = np.array(r["x"]), np.array(r["y"])
        Xd = np.hstack([np.ones((len(x), 1)), feats(x, degree=deg)])
        Q, _ = np.linalg.qr(Xd)
        h = np.sum(Q ** 2, axis=1)
        beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
        e = y - Xd @ beta
        p = Xd.shape[1]
        s2 = e @ e / (len(y) - p)
        cook = e ** 2 / (p * s2) * h / (1 - h) ** 2
        close(r["lev"], h, 1e-7, f"leverage degree {deg}")
        close(r["cook"], cook, 1e-6 * max(1, cook.max()), f"Cook's distance degree {deg}")
        assert abs(sum(r["lev"]) - p) < 1e-6, "leverages should add up to the number of parameters"


def test_ridge_scaling(js):
    for deg, lam in [(3, 0.01), (8, 0.1), (12, 0.001)]:
        r = run(js, "sine", 40, 0.3, 6, f"{{method: 'ridge', degree: {deg}, lambda: {lam}}}", ", lev: m.lev, df: m.df")
        Z, Zg, y = scaled(r, degree=deg)
        n = len(y)
        close(r["P"], Ridge(alpha=n * lam).fit(Z, y).predict(Zg), 1e-8, f"ridge degree {deg} vs Ridge(alpha=n*lam)")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            en = ElasticNet(alpha=lam, l1_ratio=0.0, tol=1e-14, max_iter=200000).fit(Z, y)
        close(r["P"], en.predict(Zg), 1e-5, f"ridge degree {deg} vs ElasticNet(alpha=lam, l1_ratio=0)")
        H = np.ones((n, n)) / n + Z @ np.linalg.solve(Z.T @ Z + n * lam * np.eye(deg), Z.T)
        close(r["lev"], np.diag(H), 1e-8, "ridge hat-matrix diagonal")
        assert abs(r["df"] - np.trace(H)) < 1e-7


def test_lasso_and_elastic_net(js):
    for meth, deg, lam, rho in [("lasso", 3, 0.01, 1), ("lasso", 6, 0.003, 1), ("enet", 4, 0.02, 0.3), ("enet", 6, 0.005, 0.7)]:
        r = run(js, "sine", 50, 0.25, 7, f"{{method: '{meth}', degree: {deg}, lambda: {lam}, rho: {rho}, tol: 1e-13, maxIt: 400000}}")
        Z, Zg, y = scaled(r, degree=deg)
        sk = (Lasso(alpha=lam, tol=1e-14, max_iter=1000000) if meth == "lasso" else ElasticNet(alpha=lam, l1_ratio=rho, tol=1e-14, max_iter=1000000)).fit(Z, y)
        close(r["beta"], sk.coef_, 1e-6, f"{meth} degree {deg} coefficients")
        close(r["P"], sk.predict(Zg), 1e-6, f"{meth} degree {deg} predictions")
    r = run(js, "linear", 40, 0.2, 8, "{method: 'lasso', degree: 5, lambda: 2}")
    assert max(abs(b) for b in r["beta"]) == 0, "a large lambda should zero every coefficient"


def test_huber_matches_sklearn(js):
    for deg, eps, alpha in [(1, 1.35, 1e-4), (3, 1.35, 1e-3), (2, 1.8, 0.01)]:
        r = run(js, "outliers", 50, 0.15, 9, f"{{method: 'huber', degree: {deg}, epsilon: {eps}, alpha: {alpha}}}", ", sigma: m.sigma, loss: m.loss, w: m.weights")
        Z, Zg, y = scaled(r, degree=deg)
        sk = HuberRegressor(epsilon=eps, alpha=alpha, tol=1e-12, max_iter=100000).fit(Z, y)
        close(r["P"], sk.predict(Zg), 2e-4, f"Huber degree {deg} predictions")
        assert abs(r["sigma"] - sk.scale_) < 2e-4 * max(1, sk.scale_), f"scale {r['sigma']} vs sklearn {sk.scale_}"
        ours = np.concatenate([r["beta"], [r["b0"], r["sigma"]]])
        theirs = np.concatenate([sk.coef_, [sk.intercept_, sk.scale_]])
        sw = np.ones(len(y))
        lo, g = _huber_loss_and_gradient(ours, Z, y, eps, alpha, sw)
        lt, _ = _huber_loss_and_gradient(theirs, Z, y, eps, alpha, sw)
        assert abs(lo - r["loss"]) < 1e-9 * max(1, lo), "our objective value should equal sklearn's formula"
        assert lo <= lt + 1e-9, f"our objective {lo} should not exceed sklearn's {lt}"
        assert np.max(np.abs(g)) < 1e-6, f"sklearn's gradient at our solution should vanish, max |g| = {np.max(np.abs(g)):.2e}"
        res = np.abs(y - Z @ r["beta"] - r["b0"])
        close(r["w"], np.minimum(1, eps * r["sigma"] / np.maximum(res, 1e-300)), 1e-12, "Huber weights")


def test_knn_regression(js):
    for k, w in [(1, "uniform"), (5, "uniform"), (7, "distance")]:
        r = run(js, "sine", 40, 0.2, 10, f"{{method: 'knn', k: {k}, weights: '{w}'}}")
        sk = KNeighborsRegressor(n_neighbors=k, weights=w).fit(np.array(r["x"])[:, None], r["y"])
        close(r["P"], sk.predict(np.array(GRID)[:, None]), 1e-12, f"k-NN k={k} {w}")


def test_regression_tree(js):
    for depth, leaf in [(1, 1), (3, 1), (6, 3)]:
        r = run(js, "step", 60, 0.2, 11, f"{{method: 'tree', maxDepth: {depth}, minLeaf: {leaf}}}", ", root: m.root.threshold, leaves: m.leaves.length")
        X = np.array(r["x"])[:, None]
        sk = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(X, r["y"])
        # scikit-learn stores thresholds in float32, so compare on the training points (never on a threshold)
        close(r["PX"], sk.predict(X), 1e-12, f"tree depth {depth}")
        assert abs(r["root"] - sk.tree_.threshold[0]) < 1e-6, "root threshold"
        assert r["leaves"] == sk.get_n_leaves(), "number of leaves"


def test_bias_variance_against_numpy_refits(js):
    r = js("""const G = [-0.8, -0.3, 0, 0.4, 0.9];
const bv = A.biasVariance('sine', {method: 'ols', degree: 3}, {n: 30, noise: 0.3, R: 40, seed: 2, grid: G, keepSets: true});
out = {sets: bv.sets, mean: bv.mean, bias2: bv.bias2, v: bv.var, noise: bv.noise, f: bv.f, G};""")
    G = np.array(r["G"])
    P = []
    for s in r["sets"]:
        x, y = np.array(s["x"]), np.array(s["y"])
        Xd = np.vander(x, 4, increasing=True)
        b, *_ = np.linalg.lstsq(Xd, y, rcond=None)
        P.append(np.vander(G, 4, increasing=True) @ b)
    P = np.array(P)
    f = 0.9 * np.sin(3 * G)
    close(r["mean"], P.mean(0), 1e-9, "mean prediction")
    close(r["bias2"], (P.mean(0) - f) ** 2, 1e-9, "bias squared")
    close(r["v"], P.var(0), 1e-9, "variance")
    close(r["noise"], np.full(len(G), 0.09), 1e-12, "noise variance")
    # the identity behind the decomposition: mean of (f - yhat)^2 = bias^2 + variance
    close(((P - f) ** 2).mean(0), np.array(r["bias2"]) + np.array(r["v"]), 1e-9, "bias^2 + variance identity")


def test_bias_variance_closed_form_fixed_design(js):
    # with the inputs fixed, OLS has E[yhat(x0)] = a0' (A'A)^-1 A' f and Var = sigma^2 a0' (A'A)^-1 a0
    r = js("""const G = [-0.6, 0.1, 0.7];
const bv = A.biasVariance('sine', {method: 'ols', degree: 2}, {n: 25, noise: 0.3, R: 4000, seed: 3, grid: G, fixedX: true});
const xs = A.makeData('sine', {n: 25, noise: 0, seed: 3, clean: true}).x;
out = {mean: bv.mean, v: bv.var, xs, G};""")
    x, G = np.array(r["xs"]), np.array(r["G"])
    Xd, Xg = np.vander(x, 3, increasing=True), np.vander(G, 3, increasing=True)
    Hinv = np.linalg.inv(Xd.T @ Xd)
    mean = Xg @ Hinv @ Xd.T @ (0.9 * np.sin(3 * x))
    var = 0.09 * np.einsum("ij,jk,ik->i", Xg, Hinv, Xg)
    close(r["mean"], mean, 4 * np.sqrt(var.max() / 4000), "Monte Carlo mean vs closed form")
    rel = np.abs(np.array(r["v"]) / var - 1)
    assert rel.max() < 0.08, f"Monte Carlo variance off by {rel.max():.1%} from the closed form"


def test_cross_validation_folds(js):
    r = js("""const D = A.makeData('sine', {n: 37, noise: 0.25, seed: 12});
out = {x: D.x, y: D.y, f: A.folds(37, 5, 5), cv: A.cvMSE(D.x, D.y, {method: 'ols', degree: 4}, 5, 5)};""")
    x, y, f = np.array(r["x"]), np.array(r["y"]), np.array(r["f"])
    err = []
    for k in range(5):
        tr, te = f != k, f == k
        b, *_ = np.linalg.lstsq(np.vander(x[tr], 5, increasing=True), y[tr], rcond=None)
        err.extend(y[te] - np.vander(x[te], 5, increasing=True) @ b)
    assert sorted(np.bincount(f)) == [7, 7, 7, 8, 8], "folds should be balanced"
    assert abs(r["cv"] - np.mean(np.square(err))) < 1e-9, "5-fold cross-validation error"


def test_coefficient_path(js):
    r = js("""const D = A.makeData('sine', {n: 40, noise: 0.25, seed: 13});
const lams = [0.5, 0.05, 0.005];
const P = A.coefPath(D.x, D.y, {method: 'lasso', degree: 4, pathTol: 1e-13, pathIt: 400000}, lams);
out = {x: D.x, y: D.y, B: P.B, lams};""")
    Z, _, y = scaled(r, degree=4)
    for lam, b in zip(r["lams"], r["B"]):
        sk = Lasso(alpha=lam, tol=1e-14, max_iter=1000000).fit(Z, y)
        close(b, sk.coef_, 1e-6, f"lasso path at lambda={lam}")


# ---------- the explain modes (Detective, Showdown, Guess first) ----------

Q = [-0.83, -0.31, 0.07, 0.52, 0.94]


def parts_of(js, preset, n, noise, seed, params, top=6):
    return js(f"""
const D = A.makeData({preset!r}, {{n: {n}, noise: {noise}, seed: {seed}}});
const m = A.fit(D.x, D.y, {params});
out = {{x: D.x, y: D.y, P: {Q}.map(q => {{ const p = A.parts(m, q, {top}); return {{base: p.base.v, items: p.items.map(t => ({{id: t.id, v: t.v, n: t.n || 1}})), total: p.total, rows: p.rows, pred: m.predict(q)}}; }})}};
""")


def test_parts_add_up_linear(js):
    # b + sum of beta_j z_j(x) (largest first, the rest lumped) = y-hat, term by term against scikit-learn
    for params, deg, top in [("{method: 'ols', degree: 3}", 3, 6), ("{method: 'ridge', degree: 9, lambda: 0.01}", 9, 6), ("{method: 'lasso', degree: 5, lambda: 0.005}", 5, 6)]:
        r = parts_of(js, "sine", 40, 0.2, 21, params, top)
        Z, _, y = scaled(r, degree=deg)
        n = len(y)
        sk = (LinearRegression() if "ols" in params else Ridge(alpha=n * 0.01) if "ridge" in params else Lasso(alpha=0.005, tol=1e-12, max_iter=200000)).fit(Z, y)
        sc = StandardScaler().fit(feats(r["x"], degree=deg))
        for q, p in zip(Q, r["P"]):
            assert abs(p["base"] + sum(t["v"] for t in p["items"]) - p["total"]) < 1e-12, "the parts must add up to the total"
            assert abs(p["total"] - p["pred"]) < 1e-12, "the total is the prediction"
            z = sc.transform(feats([q], degree=deg))[0]
            close([p["total"]], sk.predict(z[None, :]), 1e-6, f"{params} prediction at {q}")
            close([p["base"]], [sk.intercept_], 1e-6, "the intercept")
            terms = sk.coef_ * z
            single = [t for t in p["items"] if t["id"] != "wo"]
            for t in single:
                close([t["v"]], [terms[int(t["id"][1:])]], 1e-5, f"term {t['id']} at {q}")
            assert [abs(t["v"]) for t in single] == sorted([abs(t["v"]) for t in single], reverse=True), "largest terms first"
            assert len(p["items"]) == p["rows"] == min(deg, top) + (deg > top), "a fixed number of rows"


def test_parts_add_up_knn(js):
    # y-bar + sum over neighbors of w_i (y_i - y-bar) / sum(w) = the k-NN prediction of scikit-learn
    for k, w in [(5, "uniform"), (9, "distance"), (3, "uniform")]:
        r = parts_of(js, "sine", 40, 0.2, 22, f"{{method: 'knn', k: {k}, weights: '{w}'}}")
        x, y = np.array(r["x"]), np.array(r["y"])
        sk = KNeighborsRegressor(n_neighbors=k, weights=w).fit(x[:, None], y)
        for q, p in zip(Q, r["P"]):
            assert abs(p["base"] - y.mean()) < 1e-12, "the base is the mean of all training targets"
            assert abs(p["base"] + sum(t["v"] for t in p["items"]) - p["total"]) < 1e-12, "the parts must add up to the total"
            close([p["total"]], sk.predict([[q]]), 1e-12, f"k-NN k={k} {w} at {q}")
            d, idx = sk.kneighbors([[q]])
            wt = np.ones(k) if w == "uniform" else 1 / d[0]
            share = wt * (y[idx[0]] - y.mean()) / wt.sum()
            close([t["v"] for t in p["items"] if t["id"] != "nbo"], share[:6], 1e-12, "each neighbor's pull")
            assert p["rows"] == min(k, 6) + (k > 6), "a fixed number of rows"


def test_parts_add_up_tree(js):
    # root mean + (child mean - parent mean) along the path = the leaf mean, node by node against scikit-learn
    for depth, leaf in [(3, 1), (5, 2), (1, 1)]:
        r = parts_of(js, "step", 60, 0.2, 11, f"{{method: 'tree', maxDepth: {depth}, minLeaf: {leaf}}}")
        X = np.array(r["x"])[:, None]
        sk = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(X, r["y"])
        for q, p in zip(Q, r["P"]):
            path = sk.decision_path([[q]]).indices
            means = sk.tree_.value[path, 0, 0]
            cum = np.cumsum([p["base"]] + [t["v"] for t in p["items"]])
            close(cum, means, 1e-12, f"tree depth {depth}: the running sum is the mean of each node on the path")
            assert abs(cum[-1] - p["total"]) < 1e-12 and abs(p["total"] - p["pred"]) < 1e-12, "the parts add up to the prediction"
            assert p["rows"] == sk.get_depth(), "rows = the depth of the tree"


def test_influence(js):
    r = js("""const D = A.makeData('leverage', {n: 30, noise: 0.25, seed: 5});
const ols = A.fit(D.x, D.y, {method: 'ols', degree: 1});
out = {x: D.x, y: D.y, ols: A.influence(D.x, D.y, {method: 'ols', degree: 1}), cook: ols.cook, s2: ols.s2,
  knn: A.influence(D.x, D.y, {method: 'knn', k: 4, weights: 'uniform'})};""")
    x, y = np.array(r["x"]), np.array(r["y"])
    n, p = len(x), 2
    close(r["ols"], np.array(r["cook"]) * p * r["s2"] / n, 1e-10, "least-squares influence = Cook's D x p s^2 / n")
    assert int(np.argmax(r["ols"])) == n - 1, "the lonely point at the right is the most influential"
    full = KNeighborsRegressor(n_neighbors=4).fit(x[:, None], y).predict(x[:, None])
    ref = []
    for i in range(n):
        keep = np.arange(n) != i
        mo = KNeighborsRegressor(n_neighbors=4).fit(x[keep, None], y[keep])
        ref.append(np.mean((full - mo.predict(x[:, None])) ** 2))
    close(r["knn"], ref, 1e-12, "k-NN influence from leave-one-out refits")


def test_showdown_gap_and_guess_score(js):
    r = js("""const D = A.makeData('sine', {n: 30, noise: 0.2, seed: 7});
const a = A.fit(D.x, D.y, {method: 'ols', degree: 1}), b = A.fit(D.x, D.y, {method: 'ols', degree: 5});
const g = A.gap(a, b, 101);
out = {x: D.x, y: D.y, g, s1: A.guessScore(0.3, 0.38, D.y), s2: A.guessScore(0.3, 0.6, D.y), s3: A.guessScore(0, 0.04, [0, 0.1])};""")
    x, y = np.array(r["x"]), np.array(r["y"])
    G = np.linspace(-1, 1, 101)
    pa = LinearRegression().fit(feats(x, degree=1), y).predict(feats(G, degree=1))
    pb = LinearRegression().fit(feats(x, degree=5), y).predict(feats(G, degree=5))
    d = np.abs(pa - pb)
    assert abs(r["g"]["mean"] - d.mean()) < 1e-9 and abs(r["g"]["max"] - d.max()) < 1e-9, "the gap between the two curves"
    assert abs(r["g"]["at"] - G[np.argmax(d)]) < 1e-12, "where the gap is largest"
    tol = 0.1 * (y.max() - y.min())
    assert abs(r["s1"]["tol"] - tol) < 1e-12 and r["s1"]["ok"] == (0.08 <= tol) and r["s2"]["ok"] == (0.3 <= tol), "guess tolerance: a tenth of the spread of y"
    assert r["s3"]["tol"] == 0.05 and r["s3"]["ok"], "the tolerance is at least 0.05"


def test_training_step_by_step(js):
    # fitting with {upTo: k} stops after k steps of the model's own training; k = the full count gives the full fit
    r = js("""const D = A.makeData('sine', {n: 30, noise: 0.2, seed: 3}), G = [-0.9, -0.3, 0.2, 0.8];
const cases = [['ols', {degree: 1}], ['ridge', {degree: 3, lambda: 0.01}], ['lasso', {degree: 5, lambda: 0.005}],
  ['enet', {degree: 5, lambda: 0.005, rho: 0.5}], ['huber', {degree: 1}], ['tree', {maxDepth: 4}]];
out = cases.map(([method, h]) => {
  const p = Object.assign({method}, h), full = A.fit(D.x, D.y, p), s = A.trainSteps(full);
  const at = k => A.fit(D.x, D.y, Object.assign({}, p, {upTo: k})), end = at(s.total), half = at(Math.floor(s.total / 2));
  return {method, total: s.total, reached: s.reached, eta: s.eta || null, diff: Math.max(...G.map(g => Math.abs(end.predict(g) - full.predict(g)))),
    mse: [at(0), half, end].map(m => A.mse(m, D.x, D.y)), half: half.beta || null, depth: method === 'tree' ? [half.depth, Math.floor(s.total / 2)] : null};
});
out.push({x: D.x, y: D.y, knn: A.trainSteps(A.fit(D.x, D.y, {method: 'knn', k: 5})),
  bad: A.trainSteps(A.fit(D.x, D.y, {method: 'ols', degree: 9}))});""")
    for c in r[:-1]:
        assert c["total"] >= 1, f"{c['method']}: no training steps"
        assert c["reached"], f"{c['method']}: training did not reach the full fit"
        tol = 2e-2 if c["method"] in ("ols", "ridge") else 1e-9   # gradient descent stops within 0.1% of the exact coefficients
        assert c["diff"] < tol, f"{c['method']}: the last training step differs from the full fit by {c['diff']:.2e}"
        # least squares and the tree lower the training error itself at every step; the penalized and robust models
        # lower their own objective, so only the start-to-end drop is checked for them
        if c["method"] in ("ols", "tree"): assert c["mse"][0] >= c["mse"][1] - 1e-12 >= c["mse"][2] - 2e-12, f"{c['method']}: training error should fall {c['mse']}"
        elif c["method"] != "huber": assert c["mse"][2] < c["mse"][0], f"{c['method']}: training error should end lower {c['mse']}"
        if c["depth"]: assert c["depth"][0] == c["depth"][1], f"tree: depth {c['depth'][0]}, wanted {c['depth'][1]}"
    # gradient descent against NumPy: ridge on standardized features, from 0, eta = 0.5 / largest eigenvalue
    rid = r[1]
    x, y = np.array(r[-1]["x"]), np.array(r[-1]["y"])
    Z = StandardScaler().fit_transform(feats(x, degree=3)); yc = y - y.mean(); n = len(y); lam = 0.01
    H = Z.T @ Z / n + lam * np.eye(3); c = Z.T @ yc / n; eta = 0.5 / np.linalg.eigvalsh(H).max()
    assert abs(rid["eta"] - eta) < 1e-6 * eta, f"learning rate {rid['eta']} vs {eta}"
    b = np.zeros(3)
    for _ in range(rid["total"] // 2): b = b - eta * (H @ b - c)
    close(rid["half"], b, 1e-6, "ridge halfway through gradient descent")
    assert r[-1]["knn"] is None, "k-NN has nothing to train"
    assert r[-1]["bad"]["total"] == 300 and not r[-1]["bad"]["reached"], "degree 9: gradient descent runs out of steps"


SCN = """const G = Array.from({length: 101}, (_, i) => -1 + i / 50), S = {};
A.SCENARIOS.filter(s => WHICH.includes(s.key)).forEach(s => { S[s.key] = {}; s.variants.forEach((v, i) => { S[s.key][v.key] = [0, ...Array.from({length: 12}, (_, k) => k + 1)].map(seed => {
  const o = A.scenarioSet(s, i); if (seed) o.seed = seed; const D = A.dataOf(o), h = A.hpOf(o), m = A.fit(D.x, D.y, A.fitPar(h)), T = A.testOf(o.d, o.noise);
  const b = o.panel === 'bv' ? A.bvMean(A.biasVariance(o.d, h, {n: o.n, noise: o.noise, R: 50, seed: o.seed, grid: G})) : null;
  return {train: A.mse(m, D.x, D.y), test: A.mse(m, T.x, T.y), slope: m.beta ? m.beta[0] / m.sd[0] : null, nz: m.nonzero, big: m.beta ? Math.max(...m.beta.map(Math.abs)) : 0, w: m.weights && m.weights.length ? Array.from(m.weights) : null, bv: b, at0: m.predict(0), at1: m.predict(1), last: m.predict(Math.max(...D.x)), max: Math.max(...D.x), leaves: m.leaves ? m.leaves.length : 0, thr: m.root ? m.root.threshold : null, lev: m.lev ? m.lev.map((v, i) => [v, D.x[i]]).sort((a, b) => b[0] - a[0])[0][1] : null}; }); }); }); out = S;"""


def _scn(js, *which):
    S = js(f"const WHICH = {list(which)!r}; {SCN}")
    med = lambda k, v, f: float(np.median([q[f] for q in S[k][v]]))
    own = lambda k, v, f: S[k][v][0][f]
    return S, med, own


def test_scenario_degree_and_penalty(js):
    S, med, own = _scn(js, "degree", "shrink")
    for g in (med, own):
        assert g("degree", "one", "train") > 0.1 and g("degree", "one", "test") > 0.1
        assert g("degree", "good", "test") < 0.08
        assert g("degree", "wild", "train") < g("degree", "good", "train") < g("degree", "one", "train")
        assert g("degree", "wild", "test") > 3 * g("degree", "good", "test")
        assert g("shrink", "none", "big") > 100 and g("shrink", "ridge", "big") < 2 and g("shrink", "lasso", "nz") <= 5
        assert max(g("shrink", "ridge", "test"), g("shrink", "lasso", "test")) < 0.5 * g("shrink", "none", "test")
    for a, b in zip(S["degree"]["wild"], S["degree"]["good"]):
        assert a["test"] > b["test"] and a["train"] < b["train"]
    assert all(q["nz"] == 12 for q in S["shrink"]["ridge"]) and all(q["nz"] <= 5 for q in S["shrink"]["lasso"])


def test_scenario_outliers_and_lonely_point(js):
    S, med, own = _scn(js, "outlier", "lonely")
    for a, b in zip(S["outlier"]["ols"], S["outlier"]["huber"]):
        assert a["test"] > b["test"] and abs(b["slope"] - 0.7) < abs(a["slope"] - 0.7) + 0.06
        assert max(b["w"][-2:]) < 0.5 and min(b["w"][:-2]) > max(b["w"][-2:]), "the two outliers count least"
    better = 0
    for a, b, c in zip(S["lonely"]["ols"], S["lonely"]["huber"], S["lonely"]["loose"]):
        assert a["lev"] == 0.95, "the lonely point has the highest leverage"
        assert a["slope"] < 0.7 and b["slope"] > a["slope"] and b["w"][-1] < 1
        assert abs(c["slope"] - a["slope"]) < abs(c["slope"] - b["slope"]), "ε = 3 moves the line back toward least squares"
        better += b["test"] < a["test"]
    assert better >= 11 and own("lonely", "huber", "test") < own("lonely", "ols", "test")


def test_scenario_jump_and_beyond_the_data(js):
    S, med, own = _scn(js, "jump", "extra")
    for g in (med, own):
        assert g("jump", "tree", "test") < g("jump", "knn", "test") < g("jump", "poly", "test")
        assert g("extra", "line", "test") < 0.02 < g("extra", "tree", "test") and g("extra", "poly", "test") > 3
        assert max(g("extra", v, "train") for v in ("line", "poly", "tree")) < 0.02
    assert all(q["leaves"] == 2 and 0 < q["thr"] < 0.25 for q in S["jump"]["tree"])
    assert all(q["at1"] == q["last"] for q in S["extra"]["tree"]), "a tree repeats its last step"
    assert all(q["max"] <= 0.2 for v in S["extra"].values() for q in v)
    q = [S["extra"][v][0] for v in ("line", "poly", "tree")]
    assert max(p["at0"] for p in q) - min(p["at0"] for p in q) < 0.15 and abs(q[1]["at1"]) > 1.75, "agree among the points, leaves the chart"


def test_scenario_bias_variance_and_more_points(js):
    S, med, own = _scn(js, "split", "more")
    tot = lambda b: b["noise"] + b["bias2"] + b["var"]
    for a, b, c in zip(*(S["split"][v] for v in ("one", "mid", "many"))):
        a, b, c = a["bv"], b["bv"], c["bv"]
        assert a["bias2"] < 0.1 * a["var"] and b["var"] < 0.6 * a["var"] and c["bias2"] > 1.5 * c["var"]
        assert a["bias2"] < b["bias2"] < c["bias2"] and tot(b) < min(tot(a), tot(c))
    for g in (med, own):
        assert g("more", "few", "test") > 5 > 0.3 > g("more", "mid", "test") > g("more", "many", "test")
        assert g("more", "few", "train") < g("more", "mid", "train") <= g("more", "many", "train") + 0.003
        assert abs(g("more", "many", "test") - 0.04) < 0.01 and abs(g("more", "many", "train") - 0.04) < 0.01, "both close to the noise 0.2²"
    for a, b, c in zip(*(S["more"][v] for v in ("few", "mid", "many"))):
        assert a["bv"]["var"] > b["bv"]["var"] > c["bv"]["var"]


def test_points_only_up_to_x(js):
    """hi < 1 rescales the inputs to [-1, hi] and leaves the noise draws alone; hi = 1 or none is the old data."""
    r = js("""const o = {n: 40, noise: 0.2, seed: 5}, a = A.makeData('sine', o), b = A.makeData('sine', Object.assign({hi: 0.2}, o)), c = A.makeData('sine', Object.assign({hi: 1}, o));
out = {a, b, c, f: b.x.map(x => A.trueF('sine', x)), fa: a.x.map(x => A.trueF('sine', x)), lev: JSON.stringify(A.makeData('leverage', o)) === JSON.stringify(A.makeData('leverage', Object.assign({hi: 0.2}, o)))};""")
    assert r["a"] == r["c"] and r["lev"]
    xa, xb = np.array(r["a"]["x"]), np.array(r["b"]["x"])
    assert np.allclose(xb, -1 + 1.2 * (xa + 1) / 2) and xb.max() <= 0.2
    assert np.allclose(np.array(r["b"]["y"]) - r["f"], np.array(r["a"]["y"]) - r["fa"])


def test_bias_variance_mean_against_numpy(js):
    r = js("""const G = [-0.5, 0, 0.5], h = Object.assign({}, A.HP, {method: 'knn', k: 5}), b = A.biasVariance('sine', h, {n: 30, noise: 0.2, R: 50, seed: 2, grid: G}); out = {P: b.preds, f: G.map(x => A.trueF('sine', x)), m: A.bvMean(b)};""")
    P, f = np.array(r["P"]), np.array(r["f"])
    assert abs(r["m"]["bias2"] - np.mean((P.mean(0) - f) ** 2)) < 1e-12 and abs(r["m"]["var"] - P.var(0).mean()) < 1e-12 and abs(r["m"]["noise"] - 0.04) < 1e-12
