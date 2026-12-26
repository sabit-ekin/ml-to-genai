"""Classifier studio (site/js/play/classify-algo.js) against scikit-learn 1.4."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC

GRID = [[a, b] for a in np.linspace(-0.95, 0.95, 9) for b in np.linspace(-0.9, 0.9, 9)]


def run(js, data, model, params, extra=""):
    return js(f"""
const D = M.data2d({data[0]!r}, {{n: {data[1]}, noise: {data[2]}, seed: {data[3]}}});
const m = A.MODELS[{model!r}].fit(D.X, D.y, D.k, {params});
const G = {GRID};
out = {{X: D.X, y: D.y, k: D.k, P: G.map(g => m.proba(g)), PX: D.X.map(x => m.proba(x)) {extra}}};
""")


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    err = np.max(np.abs(a - b))
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def test_logistic_binary_and_poly(js):
    for deg, lam in [(1, 0.01), (2, 0.003), (3, 0.01)]:
        r = run(js, ("moons", 80, 0.2, 3), "logreg", f"{{degree: {deg}, lambda: {lam}}}")
        X, y = np.array(r["X"]), np.array(r["y"])
        pf = PolynomialFeatures(deg, include_bias=False)
        sk = LogisticRegression(C=1 / (lam * len(y)), tol=1e-12, max_iter=10000).fit(pf.fit_transform(X), y)
        close(r["P"], sk.predict_proba(pf.transform(GRID)), 2e-5, f"degree {deg}")


def test_logistic_multinomial(js):
    r = run(js, ("blobs3", 90, 0.4, 5), "logreg", "{degree: 1, lambda: 0.01}")
    X, y = np.array(r["X"]), np.array(r["y"])
    sk = LogisticRegression(C=1 / (0.01 * len(y)), tol=1e-12, max_iter=10000).fit(X, y)
    close(r["P"], sk.predict_proba(GRID), 2e-5, "3 classes")


def test_knn(js):
    for w in ["uniform", "distance"]:
        r = run(js, ("blobs3", 60, 0.5, 2), "knn", f"{{k: 7, weights: '{w}'}}")
        sk = KNeighborsClassifier(7, weights=w).fit(r["X"], r["y"])
        close(r["P"], sk.predict_proba(GRID), 1e-9, w)


def test_naive_bayes(js):
    r = run(js, ("overlap", 70, 0.3, 4), "gnb", "{}")
    sk = GaussianNB().fit(r["X"], r["y"])
    close(r["P"], sk.predict_proba(GRID), 1e-9, "GaussianNB")


def test_lda_qda(js):
    r = run(js, ("blobs3", 90, 0.4, 6), "lda", "{}")
    close(r["P"], LinearDiscriminantAnalysis().fit(r["X"], r["y"]).predict_proba(GRID), 1e-8, "LDA")
    r = run(js, ("blobs3", 90, 0.4, 6), "qda", "{reg: 0.05}")
    close(r["P"], QuadraticDiscriminantAnalysis(reg_param=0.05).fit(r["X"], r["y"]).predict_proba(GRID), 1e-8, "QDA")


def test_tree(js):
    for crit in ["gini", "entropy"]:
        r = run(js, ("moons", 100, 0.25, 8), "tree", f"{{maxDepth: 4, criterion: '{crit}'}}",
                ", root: [m.tree.feature, m.tree.threshold]")
        sk = DecisionTreeClassifier(max_depth=4, criterion=crit, random_state=0).fit(r["X"], r["y"])
        assert r["root"][0] == sk.tree_.feature[0] and abs(r["root"][1] - sk.tree_.threshold[0]) < 1e-6, f"{crit} root split {r['root']} vs sklearn {sk.tree_.feature[0], sk.tree_.threshold[0]}"
        close(r["P"], sk.predict_proba(GRID), 1e-9, crit)


def test_gradient_boosting(js):
    for data in [("moons", 80, 0.25, 9), ("blobs3", 90, 0.5, 10)]:
        r = run(js, data, "gboost", "{rounds: 15, lr: 0.3, depth: 2}")
        sk = GradientBoostingClassifier(n_estimators=15, learning_rate=0.3, max_depth=2, random_state=0).fit(r["X"], r["y"])
        # scikit-learn's trees store thresholds in float32, so compare on the training points (never on a threshold)
        close(r["PX"], sk.predict_proba(r["X"]), 1e-9, data[0])


def test_adaboost(js):
    for data in [("circles", 80, 0.2, 11), ("blobs3", 90, 0.6, 16)]:
        r = run(js, data, "ada", "{rounds: 12, lr: 1}", ", alphas: m.stumps.map(s => s.alpha)")
        sk = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=12, algorithm="SAMME", random_state=0).fit(r["X"], r["y"])
        close(r["alphas"], sk.estimator_weights_[:len(r["alphas"])], 1e-6, data[0] + " stage weights")
        close(r["PX"], sk.predict_proba(r["X"]), 1e-9, data[0] + " probabilities")


def test_svm_against_svc(js):
    for kern, extra, data in [("linear", "", ("blobs", 60, 0.5, 12)), ("rbf", ", gamma: 4", ("circles", 70, 0.2, 13)), ("poly", ", gamma: 1, degree: 3, coef0: 1", ("moons", 60, 0.2, 14))]:
        r = js(f"""
const D = M.data2d({data[0]!r}, {{n: {data[1]}, noise: {data[2]}, seed: {data[3]}}});
const m = A.MODELS.svm.fit(D.X, D.y, 2, {{kernel: '{kern}', C: 2{extra}, tol: 1e-7}});
out = {{X: D.X, y: D.y, f: {GRID}.map(g => m.decision(g)[0]), nsv: m.pairs[0].sv.length, conv: m.pairs[0].converged}};
""")
        kw = dict(kernel=kern, C=2, tol=1e-9)
        if kern == "rbf": kw["gamma"] = 4
        if kern == "poly": kw.update(gamma=1, degree=3, coef0=1)
        sk = SVC(**kw).fit(r["X"], r["y"])
        assert r["conv"], f"{kern}: SMO did not converge"
        close(r["f"], sk.decision_function(GRID), 2e-4, f"{kern} decision function")
        assert abs(r["nsv"] - len(sk.support_)) <= 1, f"{kern}: {r['nsv']} support vectors vs sklearn {len(sk.support_)}"


def test_svm_closed_form(js):
    # two points at x1 = -1 and +1: w = (1, 0), b = 0, both are support vectors with alpha = 1/2
    r = js("""const m = A.MODELS.svm.fit([[-1, 0], [1, 0]], [0, 1], 2, {kernel: 'linear', C: 10, tol: 1e-10});
out = {f: [m.decision([0.5, 3])[0], m.decision([0, 0])[0]], a: m.pairs[0].sv.map(t => t.alpha)};""")
    close(r["f"], [0.5, 0.0], 1e-9, "decision values")
    close(r["a"], [0.5, 0.5], 1e-9, "alphas")


def test_forest_is_average_of_trees(js):
    r = js("""const D = M.data2d('moons', {n: 80, noise: 0.2, seed: 15});
const m = A.MODELS.forest.fit(D.X, D.y, 2, {trees: 9, maxDepth: 5, maxFeatures: 2, seed: 3});
const x = [0.1, 0.2], per = m.perTree(x), avg = [0, 1].map(c => per.reduce((s, p) => s + p[c], 0) / per.length);
const same = m.trees.every(t => JSON.stringify(A.growTree(D.X, D.y, t.boot, {K: 2, criterion: 'gini', maxDepth: 5, minLeaf: 1})) === JSON.stringify(t.tree));
out = {p: m.proba(x), avg, same, acc: A.accuracy(m, D.X, D.y)};""")
    close(r["p"], r["avg"], 1e-12, "forest = mean of trees")
    assert r["same"], "each tree should equal CART grown on its bootstrap sample"
    assert r["acc"] > 0.9, f"training accuracy {r['acc']}"


def test_training_step_by_step(js):
    # fitting with {upTo: k} stops after k steps; k = the full count gives the full model, every partial model is a
    # proper classifier, and a tree grown k splits has exactly k splits
    r = js("""
const D = M.data2d('moons', {n: 90, noise: 0.25, seed: 21}), G = [[0.1, 0.2], [-0.5, 0.3], [0.7, -0.4], [0, 0]];
const cases = [['logreg', {degree: 3, lambda: 0.003}], ['tree', {maxDepth: 4}], ['forest', {trees: 8, maxDepth: 5}],
  ['ada', {rounds: 10, lr: 1}], ['gboost', {rounds: 12, lr: 0.3, depth: 2}], ['svm', {kernel: 'rbf', C: 2, gamma: 4}]];
out = cases.map(([key, p]) => {
  const full = A.MODELS[key].fit(D.X, D.y, 2, p), s = A.trainSteps(full);
  const atEnd = A.MODELS[key].fit(D.X, D.y, 2, Object.assign({}, p, {upTo: s.total}));
  const parts = [s.first, Math.floor(s.total / 2)].map(k => A.MODELS[key].fit(D.X, D.y, 2, Object.assign({}, p, {upTo: k})));
  const ok = parts.every(m => G.every(g => { const q = m.proba(g); return q.every(Number.isFinite) && Math.abs(q[0] + q[1] - 1) < 1e-9; }));
  return {key, total: s.total, diff: Math.max(...G.map(g => Math.abs(full.proba(g)[1] - atEnd.proba(g)[1]))), ok,
    splits: key === 'tree' ? [parts[1].splits, Math.floor(s.total / 2)] : null};
});
out.push({none: ['knn', 'gnb', 'lda', 'qda'].map(k => A.trainSteps(A.MODELS[k].fit(D.X, D.y, 2, {}))) });
""")
    for c in r[:-1]:
        assert c["total"] >= 1, f"{c['key']}: no training steps"
        assert c["diff"] < 1e-6, f"{c['key']}: fitting to the last step differs from the full fit by {c['diff']:.2e}"
        assert c["ok"], f"{c['key']}: a partly trained model gave invalid probabilities"
        if c["splits"]: assert c["splits"][0] == c["splits"][1], f"tree: {c['splits'][0]} splits, wanted {c['splits'][1]}"
    assert r[-1]["none"] == [None] * 4, "one-pass models should have no training steps"


def test_balanced_class_weights(js):
    """Balanced weights: a point of class c counts n / (K n_c) times, as scikit-learn's class_weight='balanced'."""
    for name, n in [("overlap", 90), ("blobs3", 90)]:
        r = js(f"""
const D0 = M.data2d({name!r}, {{n: {n}, noise: 0.3, seed: 4}}), seen = [0, 0, 0], keep = D0.y.map(c => c === 0 || seen[c]++ % 3 === 0);
const X = D0.X.filter((_, i) => keep[i]), y = D0.y.filter((_, i) => keep[i]), G = {GRID};
const fit = p => {{ const m = A.MODELS.logreg.fit(X, y, D0.k, Object.assign({{degree: 1, lambda: 0.01}}, p)); return G.map(g => m.proba(g)); }};
out = {{X, y, bal: fit({{balance: 'balanced'}}), none: fit({{balance: 'none'}}), plain: fit({{}})}};""")
        X, y = np.array(r["X"]), np.array(r["y"])
        sk = LogisticRegression(C=1 / (0.01 * len(y)), class_weight="balanced", tol=1e-12, max_iter=10000).fit(X, y)
        close(r["bal"], sk.predict_proba(GRID), 2e-5, f"{name}, balanced")
        assert r["none"] == r["plain"], "equal weights must be the old fit, number for number"
        assert np.max(np.abs(np.array(r["bal"]) - np.array(r["none"]))) > 0.05, "the weights must matter"


def test_knn_units(js):
    """'× 10' and 'standardize' only rescale the features before the distances; distances and the drawn ellipse agree."""
    r = js(f"""
const D = M.data2d('circles', {{n: 80, noise: 0.3, seed: 6}}), G = {GRID};
out = {{X: D.X, y: D.y}};
for (const metric of ['euclid', 'manhattan']) for (const unit of ['same', 'mm', 'std']) {{
  const m = A.MODELS.knn.fit(D.X, D.y, 2, {{k: 7, metric, unit}}); out[metric + unit] = {{P: G.map(g => m.proba(g)), d: m.neighbors([0.3, -0.2]).map(t => t.d), u: m.unit}}; }}
out.old = G.map(g => A.MODELS.knn.fit(D.X, D.y, 2, {{k: 7}}).proba(g));""")
    X, y = np.array(r["X"]), np.array(r["y"])
    for metric, name in [("euclid", "euclidean"), ("manhattan", "manhattan")]:
        for unit, s in [("same", np.ones(2)), ("mm", np.array([10, 1])), ("std", 1 / X.std(axis=0))]:
            q = r[metric + unit]
            close(q["u"], s, 1e-12, f"{unit}: factors")
            sk = KNeighborsClassifier(7, metric=name).fit(X * s, y)
            close(q["P"], sk.predict_proba(np.array(GRID) * s), 1e-12, f"{metric} {unit}")
            close(q["d"], sk.kneighbors([np.array([0.3, -0.2]) * s])[0][0], 1e-12, f"{metric} {unit}: distances")
    assert r["old"] == r["euclidsame"]["P"], "no units given: the old model"


def test_trees_do_not_see_units(js):
    r = js("""const D = M.data2d('circles', {n: 120, noise: 0.3, seed: 1}), Z = D.X.map(x => [10 * x[0], x[1]]), p = {maxDepth: 4, minLeaf: 1, criterion: 'gini'};
const a = A.MODELS.tree.fit(D.X, D.y, 2, p), b = A.MODELS.tree.fit(Z, D.y, 2, p); out = D.X.map((x, i) => [a.proba(x)[1], b.proba(Z[i])[1]]);""")
    assert all(u == v for u, v in r), "a tree makes the same boxes in any unit"


def test_data_share_and_split(js):
    """Half and half is the old data, number for number; the split is the one the lab always used."""
    r = js("""out = {same: Object.keys(M.DATASETS).every(d => JSON.stringify(A.makeData({d, n: 120, noise: 0.2, seed: 3, share: 50})) === JSON.stringify(M.data2d(d, {n: 120, noise: 0.2, seed: 3}))),
  few: [5, 10, 25].map(share => { const D = A.makeData({d: 'overlap', n: 300, noise: 0.3, seed: 2, share}); return [share, D.X.length, D.y.filter(c => c === 1).length]; }),
  split: [1, 2, 9].every(s => { const r = M.rng(s * 31 + 7), t = A.splitTest(80, s, true); return t.every(v => v === (r() < 0.3)); }), off: A.splitTest(20, 1, false).some(Boolean),
  three: A.makeData({d: 'blobs3', n: 90, noise: 0.2, seed: 1, share: 10}).k};""")
    assert r["same"] and r["split"] and not r["off"] and r["three"] == 3
    for share, n, b in r["few"]:
        assert n == 300 and b == round(300 * share / 100), f"{share}%: {b} of {n}"


def test_every_scenario_shows_what_its_text_says(js):
    """The scenario's own sample and twelve others, scored on 1,000 new points: medians decide, and the sample a student
    sees first must show the same."""
    r = js("""out = {S: {}, meta: A.SCENARIOS.map(s => [s.key, s.variants.length, s.watch.length])};
A.SCENARIOS.forEach(s => { out.S[s.key] = {}; s.variants.forEach((v, i) => { out.S[s.key][v.key] = [0, ...Array.from({length: 12}, (_, k) => k + 1)].map(seed => {
  const o = A.scenarioSet(s, i); if (seed) o.seed = seed; const T = A.fromLink(o), N = A.fresh(o), at = ids => [ids.map(i => T.D.X[i]), ids.map(i => T.D.y[i])], c = A.scoresOf(T.m, ...at(T.tr), N.X, N.y), m = T.m;
  const pr = N.X.map(x => Math.max(...m.proba(x)));
  return {train: c.train, test: c.test, loss: c.loss, B: c.foundB / c.nB, fa: c.nA - c.foundA, always: c.nA / N.X.length, sv: m.kind === 'svm' ? m.pairs[0].sv.length / T.tr.length : 0, sure: pr.reduce((a, b) => a + b, 0) / pr.length,
    pure: m.kind === 'tree' ? (function go(n) { return n.left ? go(n.left) && go(n.right) : n.impurity < 1e-12; })(m.tree) : null, w: T.tr.filter(i => !T.D.y[i]).length / T.tr.filter(i => T.D.y[i]).length,
    rho: m.kind === 'qda' ? m.Sigma.map(Z => Z[0][1] / Math.sqrt(Z[0][0] * Z[1][1])) : null, n: T.tr.length, k: m.k}; }); }); });""")
    assert all(2 <= n <= 4 for _, n, _ in r["meta"]) and 5 <= len(r["meta"]) <= 12
    S = r["S"]
    med = lambda k, v, f: float(np.median([q[f] for q in S[k][v]]))
    own = lambda k, v, f: S[k][v][0][f]
    wins = lambda k, a, b, f, up=True: sum((p[f] > q[f]) == up for p, q in zip(S[k][a], S[k][b]))
    for g in (med, own):
        assert g("line", "one", "test") < 0.67 and min(g("line", "two", "test"), g("line", "knn", "test")) > 0.94
        assert g("k", "one", "train") == 1 and g("k", "good", "test") > g("k", "one", "test") > g("k", "big", "test") and g("k", "big", "train") < g("k", "good", "train")
        assert g("unit", "mm", "test") < 0.85 and min(g("unit", "std", "test"), g("unit", "tree", "test")) > 0.9
        assert g("tree", "deep", "train") == 1 and g("tree", "cut", "train") < 0.9 and min(g("tree", "cut", "test"), g("tree", "forest", "test")) > g("tree", "deep", "test") + 0.02
        assert g("rounds", "good", "loss") < g("rounds", "few", "loss") < g("rounds", "many", "loss") and g("rounds", "few", "sure") < 0.65 < 0.9 < g("rounds", "many", "sure")
        assert max(g("clouds", "gnb", "test"), g("clouds", "lda", "test")) < 0.62 and g("clouds", "qda", "test") > 0.85
        assert g("C", "good", "test") > max(g("C", "low", "test"), g("C", "high", "test")) and g("C", "low", "sv") > 0.88 and g("C", "high", "train") > 0.97 and g("C", "good", "train") < 0.97
        assert g("gamma", "good", "test") > max(g("gamma", "low", "test"), g("gamma", "high", "test")) and g("gamma", "high", "sv") > 0.85 and g("gamma", "high", "train") > 0.97
        assert g("rare", "plain", "test") > 0.89 and g("rare", "plain", "B") < 0.35 and g("rare", "bal", "B") > 0.65 and g("rare", "bal", "fa") > 5 * g("rare", "plain", "fa")
        assert abs(g("rare", "plain", "test") - g("rare", "plain", "always")) < 0.03, "hardly better than always saying A"
        assert 7 < g("rare", "bal", "w") < 14, "a point of B weighs roughly ten times as much"
    n = len(S["k"]["one"])
    assert wins("k", "good", "one", "test") >= n - 3 and wins("k", "good", "big", "test") == n
    assert wins("tree", "cut", "deep", "test") >= n - 3 and wins("tree", "forest", "deep", "test") == n, "usually better"
    assert all(q["pure"] for q in S["tree"]["deep"]), "cuts until every box is pure"
    assert all(q["rho"][0] * q["rho"][1] < 0 for q in S["clouds"]["qda"]), "the clouds of QDA cross"
    assert all(0.4 < 41 / q["n"] < 0.6 for q in S["k"]["big"]), "almost half of the points vote"


def test_scenario_links(js):
    """scenarioSet names every setting of the method and no other; the curve of a scenario passes through its versions."""
    r = js("""out = A.SCENARIOS.map(s => ({key: s.key, sets: s.variants.map((v, i) => { const o = A.scenarioSet(s, i); return [o.m, Object.keys(o).filter(k => k.startsWith('a_')).map(k => k.slice(2)).sort(), Object.keys(A.HPDEF[o.m]).sort()]; }),
  curve: s.sweep ? s.variants.map((v, i) => { const o = A.scenarioSet(s, i); if (o.m !== s.set.m) return null; const T = A.fromLink(o), N = A.fresh(o), at = ids => [ids.map(i => T.D.X[i]), ids.map(i => T.D.y[i])], a = A.scoresOf(T.m, ...at(T.tr), N.X, N.y), x = o['a_' + s.sweep[0]], b = A.sweepAt(s, x, ...at(T.tr), 2, N); return [s.sweep[1].includes(x), a.test === b.test && a.train === b.train && a.loss === b.loss]; }) : []}));""")
    for s in r:
        assert all(a == b for _, a, b in s["sets"]), s["key"]
        assert all(c is None or c == [True, True] for c in s["curve"]), f"{s['key']}: {s['curve']}"


def test_boosting_curve_has_its_lowest_point_early(js):
    r = js("""const s = A.scenario('rounds'); out = [1, 2, 3, 4, 5].map(seed => { const o = Object.assign(A.scenarioSet(s, 0), {seed}), T = A.fromLink(o), N = A.fresh(o), at = ids => [ids.map(i => T.D.X[i]), ids.map(i => T.D.y[i])]; return s.sweep[1].map(x => [x, A.sweepAt(s, x, ...at(T.tr), 2, N).loss]); });""")
    for c in r:
        best = min(c, key=lambda q: q[1]); ten = next(v for x, v in c if x == 10)
        assert best[0] <= 30 and ten < best[1] + 0.06, f"lowest at {best}, 10 rounds: {ten}"
