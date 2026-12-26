"""Evaluation and overfitting lab (site/js/play/evaluate-algo.js, on top of C9 in site/js/widgets-ch04c.js): the two fitted
models, the ROC and precision-recall curves, AUC, average precision and the confusion matrix against scikit-learn (with ties,
and with sample weights for the prevalence); costs by brute force; cross-validation against numpy.polyfit; the
one-standard-error rule; the bias-variance identity by algebra and by an independent Monte Carlo; the network's gradients by
central differences, its dropout, its weight decay and its early stopping; and the claims the lab's text makes."""
import json
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)


def scores(js, seed=5):
    return js(f"const d = A.makeA({seed}); out = {{ y: d.y, sA: d.sA, sB: d.sB, X: d.X, wA: d.wA, wB: d.wB, trX: d.train.X, trY: d.train.y }}")


def cases(js):
    d = scores(js)
    y = np.array(d["y"])
    rng = np.random.default_rng(3)
    y2 = (rng.random(137) < 0.3).astype(int)
    return [("model A", y, np.array(d["sA"])), ("model B", y, np.array(d["sB"])),
            ("ties", y, np.round(np.array(d["sA"]), 1)),                          # at most 11 different scores
            ("few integer scores", y2, (y2 + rng.integers(0, 4, 137)).astype(float)),
            ("negative scores", y2, np.round(rng.normal(y2 - 5.0, 1.0), 1))]


def weights(y, pi):
    return np.where(y == 1, pi / (y == 1).sum(), (1 - pi) / (y == 0).sum())


def test_models_match_sklearn(js):
    d = scores(js)
    X, y, Xt = np.array(d["trX"]), np.array(d["trY"]), np.array(d["X"])
    for cols, w, s in ((slice(0, 1), d["wA"], d["sA"]), (slice(0, 3), d["wB"], d["sB"])):
        lr = LogisticRegression(penalty=None, tol=1e-12, max_iter=10000).fit(X[:, cols], y)
        assert np.allclose(w, np.concatenate([lr.intercept_, lr.coef_[0]]), atol=1e-4), (w, lr.coef_, lr.intercept_)
        assert np.allclose(s, lr.predict_proba(Xt[:, cols])[:, 1], atol=1e-4)
    assert y.mean() == 0.5 and np.mean(d["y"]) == 0.5 and len(d["y"]) == 400


def test_roc_and_auc_match_sklearn(js):
    for name, y, s in cases(js):
        r = js(f"const c = A.curve({json.dumps(y.tolist())}, {json.dumps(s.tolist())}); out = {{ t: c.t, tpr: c.tp.map(v => v / c.P), fpr: c.fp.map(v => v / c.N), auc: A.auc(c) }}")
        fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
        assert r["t"][0] == "Infinity" and np.isinf(thr[0])
        assert np.allclose(r["t"][1:], thr[1:], atol=0) and np.allclose(r["tpr"], tpr) and np.allclose(r["fpr"], fpr), name
        assert abs(r["auc"] - roc_auc_score(y, s)) < 1e-12, name
        u = mannwhitneyu(s[y == 1], s[y == 0]).statistic / ((y == 1).sum() * (y == 0).sum())      # ties count one half
        assert abs(r["auc"] - u) < 1e-12, name


def test_average_precision_and_pr_match_sklearn(js):
    for name, y, s in cases(js):
        for pi in (0.001, 0.05, 0.5, 0.9, y.mean()):
            w = weights(y, pi)
            r = js(f"const c = A.curve({json.dumps(y.tolist())}, {json.dumps(s.tolist())}); out = {{ ap: A.ap(c, {pi}), pr: A.prPoints(c, {pi}).map(q => [q.r, q.p]) }}")
            assert abs(r["ap"] - average_precision_score(y, s, sample_weight=w)) < 1e-12, (name, pi)
            p, rec, _ = precision_recall_curve(y, s, sample_weight=w)                             # ascending thresholds, then the point (0, 1)
            pr = np.array(r["pr"])[::-1]
            assert np.allclose(pr[:, 0], rec[:-1]) and np.allclose(pr[:, 1], p[:-1]), (name, pi)
            assert abs(r["pr"][-1][1] - pi) < 1e-12                                              # everything called positive: precision = prevalence
    # weights on whole cases do not change the ROC curve
    name, y, s = cases(js)[0]
    assert abs(roc_auc_score(y, s) - roc_auc_score(y, s, sample_weight=weights(y, 0.01))) < 1e-12


def test_confusion_matrix_and_costs(js):
    for name, y, s in cases(js):
        for t in (s.min() - 1, np.quantile(s, 0.2), 0.5, np.median(s), s.max(), s.max() + 1):
            for pi in (0.01, 0.3):
                w, yh = weights(y, pi), (s >= t).astype(int)
                r = js(f"const c = A.curve({json.dumps(y.tolist())}, {json.dumps(s.tolist())}), q = A.rates(c, {float(t)!r}); out = {{ q, o: A.outcome(q.tpr, q.fpr, {pi}, 7, 2) }}")
                q, o = r["q"], r["o"]
                assert [q["tn"], q["fp"], q["fn"], q["tp"]] == confusion_matrix(y, yh, labels=[0, 1]).ravel().tolist(), (name, t)
                cm = confusion_matrix(y, yh, labels=[0, 1], sample_weight=w).ravel()
                assert np.allclose([o["tn"], o["fp"], o["fn"], o["tp"]], cm, atol=1e-12)
                assert abs(o["cost"] - (7 * cm[2] + 2 * cm[1])) < 1e-12
                if yh.any():
                    assert abs(o["prec"] - precision_score(y, yh, sample_weight=w)) < 1e-12 and abs(o["rec"] - recall_score(y, yh, sample_weight=w)) < 1e-12
                    assert abs(o["f1"] - f1_score(y, yh, sample_weight=w)) < 1e-12
                else:
                    assert o["prec"] in (None, "NaN") and o["f1"] == 0 and o["rec"] == 0      # no alarms: precision is undefined
        # the lowest expected cost over every threshold, by brute force
        for pi, cfn, cfp in ((0.1, 10, 1), (0.01, 1, 1), (0.5, 1, 20)):
            w = weights(y, pi)
            ths = [np.inf] + sorted(set(s.tolist()), reverse=True)
            cost = [cfn * w[(y == 1) & (s < t)].sum() + cfp * w[(y == 0) & (s >= t)].sum() for t in ths]
            r = js(f"const c = A.curve({json.dumps(y.tolist())}, {json.dumps(s.tolist())}); const k = A.costs(c, {pi}, {cfn}, {cfp}); out = {{ min: k.min, t: k.t, v: k.v }}")
            assert np.allclose(r["v"], cost, atol=1e-12) and abs(r["min"] - min(cost)) < 1e-12
            first = next(t for t, v in zip(ths, cost) if v <= min(cost) + 1e-12)
            assert float(str(r["t"]).replace("Infinity", "inf")) == first, (name, pi, r["t"], first)


def test_base_rate_example_and_rounds(js):
    r = js("out = { p: A.outcome(0.9, 0.1, 0.01).prec, rounds: A.ROUNDS.map((_, i) => A.round(i)) }")
    assert abs(r["p"] - 1 / 12) < 1e-12 and round(r["p"], 6) == 0.083333
    for q in r["rounds"]:
        assert abs(q["P"] - 1000 * q["pi"]) < 1e-9 and abs(q["tp"] - q["P"] * q["tpr"]) < 1e-9 and abs(q["fp"] - q["N"] * q["fpr"]) < 1e-9, q
        assert abs(q["prec"] - q["tp"] / (q["tp"] + q["fp"])) < 1e-12 and q["ans"] == ("low" if q["prec"] < .2 else "mid" if q["prec"] <= .8 else "high")
    assert [q["ans"] for q in r["rounds"]] == ["low", "high", "mid", "high"]


def test_cost_rule_needs_calibration_at_the_deployed_prevalence(js):
    # an exactly calibrated score at 50% positives: q = N1/(N1 + N0) for two normals one spread apart. At another
    # prevalence the lowest true cost is at shiftT, not at C_FP/(C_FP + C_FN).
    from scipy.stats import norm
    d = 1.5
    x = np.linspace(-6, 8, 200001)
    q = 1 / (1 + np.exp(-(d * x - d * d / 2)))
    for pi, cfn, cfp in ((0.1, 10, 1), (0.02, 5, 1), (0.5, 10, 1), (0.7, 1, 4)):
        cost = cfn * pi * norm.cdf(x - d) + cfp * (1 - pi) * norm.sf(x)
        best = q[np.argmin(cost)]
        r = js(f"out = [A.shiftT({cfn}, {cfp}, {pi}, 0.5), A.ruleT({cfn}, {cfp})]")
        assert abs(r[0] - best) < 2e-4, (r, best)
        assert (abs(r[1] - best) < 2e-4) == (pi == 0.5), (r, best)
    # the opening view: the two effects nearly cancel (0.09 against 0.47), and the plain rule costs clearly more
    r = js("""const d = A.makeA(5), c = A.curve(d.y, d.sA), k = A.costs(c, 0.1, 10, 1), f = t => { const q = A.rates(c, t); return A.outcome(q.tpr, q.fpr, 0.1, 10, 1).cost; };
      out = { t: k.t, min: k.min, rule: f(A.ruleT(10, 1)), shift: A.shiftT(10, 1, 0.1, 0.5), ruleT: A.ruleT(10, 1), sc: f(A.shiftT(10, 1, 0.1, 0.5)) }""")
    assert abs(r["ruleT"] - 1 / 11) < 1e-12 and abs(r["shift"] - 9 / 19) < 1e-12 and 0.4 < r["t"] < 0.5
    assert r["rule"] > 1.5 * r["min"] and r["sc"] < 1.1 * r["min"], r
    # at 50% positives, where the models were trained, the plain rule is much closer to the lowest cost
    r = js("""const d = A.makeA(5), c = A.curve(d.y, d.sA), k = A.costs(c, 0.5, 10, 1), q = A.rates(c, A.ruleT(10, 1));
      out = [k.t, A.outcome(q.tpr, q.fpr, 0.5, 10, 1).cost / k.min]""")
    assert round(r[0], 2) == 0.17 and round(100 * (r[1] - 1)) == 14, r


def test_one_standard_error_rule(js):
    r = js("out = A.oneSE([0.25, 0.21, 0.20, 0.22].map((m, i) => ({ deg: i + 1, mean: m, se: 0.015 })))")
    assert r["best"] == 3 and r["pick"] == 2 and abs(r["line"] - 0.215) < 1e-12, r
    # the band comes from the best degree's own fold losses, not from the simpler degree's larger spread
    r = js("out = A.oneSE([{ deg: 1, mean: 0.3, se: 0.2 }, { deg: 2, mean: 0.2, se: 0.01 }, { deg: 3, mean: 0.2, se: 0.5 }])")
    assert r["best"] == 2 and r["pick"] == 2
    # it never picks a more complex degree than the minimum
    r = js("const o = []; for (let s = 1; s <= 40; s++) { const q = A.cvAll(A.dataB(24, 0.3, s), A.foldsB(24, 5, s)); o.push([q.best, q.pick]); } out = o")
    assert all(p <= b for b, p in r) and any(p < b for b, p in r)


def test_cross_validation_matches_numpy(js):
    for n, k, seed in ((24, 2, 8), (24, 5, 8), (40, 5, 2), (30, 30, 3), (37, 8, 1)):
        r = js(f"const D = A.dataB({n}, 0.3, {seed}), F = A.foldsB({n}, {k}, 1), L = F.map(f => A.foldFit(D, f).map(q => q.score)); out = {{ x: [...D.x], y: [...D.y], F, L, rows: A.cvSummary(L) }}")
        x, y = np.array(r["x"]), np.array(r["y"])
        assert sorted(i for f in r["F"] for i in f) == list(range(n)) and max(map(len, r["F"])) - min(map(len, r["F"])) <= 1
        L = np.array(r["L"])
        for f, idx in enumerate(r["F"]):
            tr = np.setdiff1d(np.arange(n), idx)
            for d in range(11):
                c = np.polynomial.Chebyshev.fit(x[tr], y[tr], d, domain=[0, 1])                  # another basis, another solver
                ref = np.mean((c(x[idx]) - y[idx]) ** 2)
                assert abs(L[f, d] - ref) < 1e-6 * max(1, ref), (n, k, f, d, L[f, d], ref)
        p3 = np.polyfit(np.delete(x, r["F"][0]), np.delete(y, r["F"][0]), 3)
        assert abs(L[0, 3] - np.mean((np.polyval(p3, x[r["F"][0]]) - y[r["F"][0]]) ** 2)) < 1e-9
        assert np.allclose([q["mean"] for q in r["rows"]], L.mean(0)) and np.allclose([q["se"] for q in r["rows"]], L.std(0, ddof=1) / np.sqrt(k))
    assert js("out = A.KS(24)") == [2, 3, 4, 5, 8, 10, 20, 24]


def test_bias_variance_identity(js):
    r = js("""const S = A.bvInit(24, 0.3, 7); for (let i = 0; i < 60; i++) A.bvAdd(S);
      out = { at: A.DEGS.map(d => A.bvAt(S, d)), preds: A.DEGS.map(d => S.preds[d].map(p => [...p])), st: A.DEGS.map(d => { const q = A.bvStats(S, d); return [q.bias2, q.variance, q.total]; }),
              ref: A.DEGS.map(d => { const q = A.C9.bvRun({ deg: d, n: 24, sigma: 0.3, sets: 60, seed: 7 }); return [q.bias2, q.variance, q.total]; }) }""")
    assert np.allclose(r["st"], r["ref"], atol=1e-13)                      # the section's own numbers
    for d in range(11):
        P, at = np.array(r["preds"][d]), r["at"][d]
        x = np.array([q["x"] for q in at])
        f = np.sin(2 * np.pi * x)
        raw, var = np.array([q["raw"] for q in at]), np.array([q["variance"] for q in at])
        assert np.allclose(var, P.var(0, ddof=1)) and np.allclose(raw + var, ((P - f) ** 2).mean(0), atol=1e-12)      # exact, for any K
        assert abs(max(0, raw.mean()) - r["st"][d][0]) < 1e-12 and abs(var.mean() - r["st"][d][1]) < 1e-12


def test_bias_variance_monte_carlo(js):
    # an independent simulation of the expected squared error at fixed x, with fresh noise on the new point too
    rng = np.random.default_rng(0)
    K, n, sg = 6000, 24, 0.3
    r = js("const S = A.bvInit(24, 0.3, 7); for (let i = 0; i < 2000; i++) A.bvAdd(S); out = [1, 3, 6].map(d => A.bvAt(S, d))")
    for d, at in zip((1, 3, 6), r):
        js_ = [4, 12, 25, 40]
        x0 = np.array([at[j]["x"] for j in js_])
        err = np.zeros((K, len(js_)))
        for k in range(K):
            x = (np.arange(n) + rng.random(n)) / n
            c = np.polynomial.Chebyshev.fit(x, np.sin(2 * np.pi * x) + sg * rng.normal(size=n), d, domain=[0, 1])
            err[k] = (np.sin(2 * np.pi * x0) + sg * rng.normal(size=len(js_)) - c(x0)) ** 2
        tot = np.array([at[j]["total"] for j in js_])
        assert np.all(np.abs(err.mean(0) - tot) < 5 * err.std(0) / np.sqrt(K) + 0.004), (d, err.mean(0), tot)


def test_network_gradients(js):
    # with fixed dropout masks, and without; the loss that is differentiated is the masked training loss
    r = js("""const C = A.C9, D = A.netData(1, 14, 0.3), o = [];
      for (const rate of [0, 0.4]) {
        const net = C.mlpInit([2, 6, 6, 1], 3), masks = C.makeMasks(net, 14, rate, C.mulberry32(9)), L = () => C.mlpLossGrad(net, D.train.X, D.train.y, 14, masks, 0).loss;
        const g = C.mlpLossGrad(net, D.train.X, D.train.y, 14, masks, 0); let worst = 0, big = 0;
        const go = (P, G) => { for (let i = 0; i < P.length; i++) { const w = P[i], h = 1e-6; P[i] = w + h; const a = L(); P[i] = w - h; const b = L(); P[i] = w; worst = Math.max(worst, Math.abs((a - b) / (2 * h) - G[i])); big = Math.max(big, Math.abs(G[i])); } };
        net.W.forEach((W, l) => go(W, g.gW[l])); net.b.forEach((b, l) => go(b, g.gb[l])); o.push([worst, big]);
      } out = o""")
    for worst, big in r:
        assert worst < 1e-6 and big > 1e-2, r


def test_dropout_decay_and_early_stopping_are_what_the_text_says(js):
    r = js("""const C = A.C9, D = A.netData(1, 60, 0.3);
      const net = C.mlpInit([2, 24, 24, 1], 5), m = C.makeMasks(net, 4000, 0.4, C.mulberry32(1));
      const v = [...m[0]]; const vals = [...new Set(v)];
      const w0 = net.W[1][7], b0 = (net.b[1][3] = 0.5), z = { gW: net.W.map(w => new Float64Array(w.length)), gb: net.b.map(b => new Float64Array(b.length)) };
      C.adamStep(net, C.adamInit(net), z, 0.03, 0.1);
      const E = A.netRun(D, { early: true, patience: 150 }).step(A.MAXIT), P = A.netRun(D).step(A.MAXIT), Q = A.netRun(D, { rate: 0.4 });
      const s1 = Q.step(1).masks.map(a => [...a].join()).join(), s2 = Q.step(1).masks.map(a => [...a].join()).join();
      out = { layers: m.length, len: v.length, vals, zero: v.filter(q => q === 0).length / v.length, mean: v.reduce((a, b) => a + b, 0) / v.length,
        w: net.W[1][7] / w0, b: net.b[1][3] / b0, fresh: s1 !== s2, none: A.netRun(D).step(1).masks,
        it: E.it, bestIt: E.bestIt, stopped: E.stopped, restored: C.mlpLoss(E.net, D.val.X, D.val.y, 300).loss, best: E.best, minva: Math.min(...E.va), pBestIt: P.bestIt,
        sameStart: E.va.slice(0, 6).join() === P.va.slice(0, 6).join(), tr0: C.mlpLoss(P.net, D.train.X, D.train.y, 60).loss, trLast: P.tr[P.tr.length - 1] };""")
    assert r["layers"] == 2 and r["len"] == 4000 * 24 and sorted(r["vals"])[0] == 0 and abs(max(r["vals"]) - 1 / 0.6) < 1e-12 and len(r["vals"]) == 2
    assert abs(r["zero"] - 0.4) < 0.01 and abs(r["mean"] - 1) < 0.02            # drop with probability p, divide the rest by 1 − p
    assert abs(r["w"] - (1 - 0.03 * 0.1)) < 1e-12 and r["b"] == 1               # decoupled decay: weights shrink, biases do not
    assert r["fresh"] and r["none"] is None                                     # a new mask at every step; no masks without dropout
    assert r["stopped"] and r["it"] == r["bestIt"] + 150 and abs(r["restored"] - r["best"]) < 1e-12 and r["best"] - r["minva"] < 1e-4 + 1e-12
    assert r["pBestIt"] == r["bestIt"] and r["sameStart"] and abs(r["tr0"] - r["trLast"]) < 1e-12        # losses are measured without dropout


def test_claims(js):
    # Part A: B beats A; the ROC curve ignores the prevalence, average precision does not; the no-skill line is the prevalence
    r = js("""const d = A.makeA(5), a = A.curve(d.y, d.sA), b = A.curve(d.y, d.sB), at = (c, t, p) => { const q = A.rates(c, t); return A.outcome(q.tpr, q.fpr, p, 10, 1); };
      out = { auc: [A.auc(a), A.auc(b)], ap: [0.5, 0.1, 0.01].map(p => [A.ap(a, p), A.ap(b, p)]), p50: at(a, 0.5, 0.5).prec, p10: at(a, 0.5, 0.1).prec, p1: at(a, 0.5, 0.01).prec,
              cheap: [1, 100].map(c => A.costs(b, 0.1, c, 1).t) }""")
    assert r["auc"][1] > r["auc"][0] + 0.1 and all(b > a for a, b in r["ap"]) and r["ap"][0][0] > 2 * r["ap"][1][0] > 4 * r["ap"][2][0]
    assert r["p50"] > 0.7 and r["p10"] < 0.25 and r["p1"] < 0.03, r
    assert r["cheap"][1] < 0.15 and r["cheap"][0] > 0.8, r["cheap"]
    # Part B: the opening data set; section 4.5's data set; leave-one-out does not depend on the shuffle; twenty shuffles disagree
    r = js("""const D = A.dataB(24, 0.3, 8), q = A.cvAll(D, A.foldsB(24, 5, 1)), s = A.cvAll(A.dataB(40, 0.3, 2), A.foldsB(40, 5, 1));
      const S = A.bvInit(24, 0.3, 7); for (let i = 0; i < 200; i++) A.bvAdd(S); const S80 = A.bvInit(80, 0.3, 7); for (let i = 0; i < 200; i++) A.bvAdd(S80);
      out = { o: [q.best, q.pick], s: [s.best, s.pick], picks: A.picks(D, 5, 20, 1), loo: A.picks(D, 24, 5, 1), te: A.truthErrors(D),
              bv: A.DEGS.map(d => A.bvStats(S, d)).map(z => [z.bias2, z.variance, z.total]), bv80: A.DEGS.map(d => A.bvStats(S80, d)).map(z => [z.bias2, z.variance, z.total]) }""")
    assert r["o"] == [5, 3] and r["s"] == [3, 3], (r["o"], r["s"])
    assert len(set(r["picks"])) >= 3 and len(set(r["loo"])) == 1, (r["picks"], r["loo"])
    tr = [q["train"] for q in r["te"]]
    assert all(b <= a + 1e-12 for a, b in zip(tr, tr[1:]))                      # training error never rises with the degree
    bv, bv80 = np.array(r["bv"]), np.array(r["bv80"])
    assert bv[:, 2].argmin() == 3 and np.all(np.diff(bv[:, 1]) > 0) and bv[1, 0] > 0.15 and bv[10, 0] < 0.005 and bv[10, 1] > 0.08, bv
    assert bv80[10, 1] < bv[10, 1] / 4 and abs(bv80[1, 0] - bv[1, 0]) < 0.02 * bv[1, 0] + 0.005             # more data: the variance falls, the bias stays
    # Part C: in every guessing round the plain network's validation loss multiplies while its test accuracy moves by at most 5 points
    r = js("out = [1, 2, 3, 4, 5, 6].map(A.plainStory)")
    for q in r:
        assert q["bestIt"] <= 100 and q["ratio"] > 3 and abs(q["acc1"] - q["acc0"]) <= 0.05 and q["te1"] > 2 * q["te0"], q
    r = js("""const f = (s, o) => { const D = A.netData(s, 60, 0.3), R = A.netRun(D, o).step(A.MAXIT); return A.netTest(R.net, D).loss; };
      out = [1, 2, 3, 5].map(s => [f(s), f(s, { rate: 0.4 }), f(s, { wd: 0.1 }), f(s, { early: true })]);""")
    for plain, drop, wd, early in r:
        assert max(drop, wd, early) < plain and early < min(drop, wd), r
    # dropout does not help on every set of points
    r = js("""const D = A.netData(4, 60, 0.3), f = o => A.netTest(A.netRun(D, o).step(A.MAXIT).net, D).loss; out = [f({}), f({ rate: 0.4 })]""")
    assert r[1] >= r[0], r


def test_nothing_breaks_at_the_ends_of_the_sliders(js):
    r = js("""const bad = [], chk = (n, v) => { if (!Number.isFinite(v)) bad.push(n + ' ' + v); };
      const d = A.makeA(3), c = A.curve(d.y, d.sB);
      for (const pi of [0.001, 0.9]) for (const [a, b] of [[1, 1], [1, 100], [100, 1]]) { const k = A.costs(c, pi, a, b); chk('cost', k.min); chk('ap', A.ap(c, pi)); chk('shift', A.shiftT(a, b, pi, 0.5));
        for (const t of [0, 1]) { const q = A.rates(c, t), o = A.outcome(q.tpr, q.fpr, pi, a, b); chk('f1', o.f1); chk('cost', o.cost); if (t === 0) chk('prec', o.prec); } }
      for (const n of [24, 80]) for (const sg of [0, 0.6]) { const D = A.dataB(n, sg, 1); for (const k of [2, n]) A.cvAll(D, A.foldsB(n, k, 1)).rows.forEach(q => { chk('mean', q.mean); chk('se', q.se); });
        const S = A.bvInit(n, sg, 7); A.bvAdd(S); A.bvAdd(S); A.DEGS.forEach(q => A.bvAt(S, q).forEach(z => { chk('tot', z.total); })); }
      for (const n of [20, 200]) for (const nz of [0.05, 0.5]) for (const o of [{}, { rate: 0.7 }, { wd: 0.3 }, { early: true, patience: 50 }]) { const D = A.netData(1, n, nz), R = A.netRun(D, o).step(300); chk('va', R.va[R.va.length - 1]); chk('te', A.netTest(R.net, D).loss); A.surface(R.net, 6, 5).forEach(p => chk('p', p)); }
      const one = A.bvAt(A.bvAdd(A.bvInit(24, 0.3, 7)), 3)[0];
      out = { bad, one: [String(one.variance), String(one.bias2)] };""")
    assert r["bad"] == [] and r["one"] == ["NaN", "NaN"], r               # one training set has no spread: the page shows a dash
    r = js("const D = A.netData(1, 60, 0.3), R = A.netRun(D).step(50), S = A.surface(R.net, 7, 5), b = A.BOX; out = [S[2 * 7 + 3], A.prob(R.net, (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2)]")
    assert abs(r[0] - r[1]) < 1e-12


def test_your_tables(js):
    r = js("""const D = require(require('path').resolve('site/js/play/data-algo.js')), rd = w => { const t = D.parse(A.csv(w)); return A.prepareA(t.rows.map(q => +q[0]), t.rows.map(q => +q[1])); };
      const p = rd('prob'), s = rd('score'); out = { p: [p.n, p.n1, p.prob, p.share], s: [s.n, s.n1, s.prob, s.notes], ap: A.auc(A.curve(p.y, p.s)), as: A.auc(A.curve(s.y, s.s)), dist: new Set(s.s).size }""")
    assert r["p"][0] == 500 and 25 <= r["p"][1] <= 60 and r["p"][2] is True and r["s"][2] is False and any("not a probability" in n for n in r["s"][3]), r
    assert 0.8 < r["ap"] < 0.99 and 0.7 < r["as"] < 0.97 and r["dist"] < 25
    ok = "[...Array(30)].map((_, i) => "
    assert "error" in js(f"out = A.prepareA({ok} i % 3), {ok} i))") and "error" in js(f"out = A.prepareA({ok} 1), {ok} i))")
    assert "error" in js(f"out = A.prepareA({ok} i % 2), {ok} 4))") and "error" in js("out = A.prepareA([0, 1], [1, 2])")
    r = js(f"out = A.prepareA({ok} i < 15 ? 7 : 2), {ok} i))")
    assert r["y"][0] == 1 and any("counts as positive" in n for n in r["notes"]) and any("below 0.5" in n for n in r["notes"]), r


# ---------------- the scenarios ----------------
SEEDS = "[0, 1, 2, 3, 4, 5, 6]"      # 0: the seed the scenario opens with


def versions(js, key):
    """measure() of every version, for the scenario's own seed and six others"""
    return js(f"""const s = A.scenario('{key}'), sd = {{ A: 'sa', B: 'sd', C: 'sc' }};
      out = {SEEDS}.map(q => s.variants.map((v, i) => {{ const f = A.full(A.scenarioSet(s, i)); if (q) {{ f[sd[f.p]] = q; f.bs = q; }} return A.measure(f); }}))""")


def test_scenario_table(js):
    r = js("""out = { list: A.SCENARIOS.map(s => ({ key: s.key, n: s.variants.length, watch: s.watch, see: s.variants.map(v => v.see), notes: s.notes, bad: s.keys.concat(Object.keys(s.set)).filter(k => !(k in A.DEF)) })),
      links: A.SCENARIOS.flatMap(s => s.variants.map((v, i) => { const l = A.scenarioSet(s, i), f = A.full(l); return [Object.keys(l).some(k => String(l[k]) === String(A.DEF[k])), JSON.stringify(f) === JSON.stringify(Object.assign({}, A.DEF, s.set, v.set))]; })), def: JSON.stringify(A.full({})) === JSON.stringify(A.DEF) }""")
    assert 5 <= len(r["list"]) <= 10 and r["def"]
    for s in r["list"]:
        assert 2 <= s["n"] <= 4 and s["watch"] and all(s["see"]) and not s["bad"], s
    assert all(not a and b for a, b in r["links"]), r["links"]


def test_scenario_threshold(js):
    for low, mid, high in versions(js, "thr"):
        assert low["prec"] < mid["prec"] < high["prec"] and low["rec"] > mid["rec"] > high["rec"]
        assert low["rec"] > 0.8 and low["prec"] < 0.2 and 0.3 < high["rec"] < 0.55, (low, high)


def test_scenario_rare(js):
    for never, a, b in versions(js, "rare"):
        assert abs(never["acc"] - 0.99) < 1e-12 and never["rec"] == 0
        assert never["acc"] > max(a["acc"], b["acc"]) and a["acc"] < 0.8 and 0.6 < a["rec"] < 0.75
        assert b["rec"] > a["rec"] and b["falseAlarms"] < 1.1 * a["falseAlarms"], (a, b)        # "a similar number of false alarms or fewer"


def test_scenario_cost(js):
    for rule, half, shift in versions(js, "cost"):
        assert rule["cost"] > half["cost"] > shift["cost"], (rule["cost"], half["cost"], shift["cost"])
    r = js("out = [A.scenario('cost').variants.map(v => v.set.t), A.shiftT(10, 1, 0.02, 0.5), 1 / 11]")
    assert abs(r[0][2] - r[1]) < 6e-4 and abs(r[0][0] - r[2]) < 6e-4, r


def test_scenario_two_views(js):
    for half, tenth, hundredth in versions(js, "views"):
        assert abs(half["auc"] - hundredth["auc"]) < 1e-12 and half["ap"] > 0.8 and half["ap"] > tenth["ap"] + 0.1 > hundredth["ap"] + 0.2
    # sklearn, model B at 1 in 100, and "most alarms are false, unless the threshold is very high"
    d = scores(js)
    y, s = np.array(d["y"]), np.array(d["sB"])
    m = js("out = A.measure(A.full(A.scenarioSet(A.scenario('views'), 2)))")
    assert abs(m["ap"] - average_precision_score(y, s, sample_weight=weights(y, 0.01))) < 1e-12 and abs(m["auc"] - roc_auc_score(y, s)) < 1e-12
    assert all(p < 0.5 for p in js(f"out = {SEEDS}.slice(1).flatMap(q => [0.3, 0.5, 0.7, 0.8].map(t => A.measure(Object.assign(A.full({{ m: 'B', pi: 0.01 }}), {{ sa: q, t }})).prec))"))


def test_scenario_one_split(js):
    spread = lambda v: max(v) - min(v)
    curves = lambda m: np.array(m["curves"]).clip(0, 1).std(axis=0)[:6].mean()                     # how far apart the curves of 20 shuffles lie, up to degree 5
    for one, five, loo in versions(js, "split"):
        assert spread(one["picks"]) > spread(five["picks"]) and len(set(one["picks"])) >= len(set(five["picks"])) and spread(loo["picks"]) == 0
        assert curves(one) > curves(five) and curves(loo) < 1e-9
    assert js("out = A.foldsB(24, 5, 1)[0].length") == 5
    # one split scores the first fold only
    r = js("const D = A.dataB(24, 0.3, 8), F = A.foldsB(24, 5, 1); out = { x: [...D.x], y: [...D.y], f: F[0], c: A.measure(A.full({ p: 'B', one: 1 })).curves[0] }")
    x, y, f = np.array(r["x"]), np.array(r["y"]), np.array(r["f"])
    tr = np.setdiff1d(np.arange(24), f)
    want = [np.mean((np.polyval(np.polyfit(x[tr], y[tr], d), x[f]) - y[f]) ** 2) for d in range(8)]
    assert np.allclose(r["c"][:8], want, rtol=1e-6), (r["c"], want)


def test_scenario_copied_rows(js):
    from sklearn.model_selection import LeaveOneGroupOut
    worse = []
    for clean, leak, group in versions(js, "leak"):
        assert leak["cv"] < clean["cv"] and leak["best"] >= clean["best"] and leak["truth"] >= clean["truth"] - 1e-12
        assert abs(group["cv"] - clean["cv"]) < 1e-9 and group["best"] == clean["best"] and group["truth"] == clean["truth"]
        worse.append(leak["truth"] > clean["truth"] + 1e-6)
    assert worse[0] and sum(worse) >= 2                                                            # "a wilder curve can win"
    r = js("const D = A.dataB(24, 0.3, 8), o = A.rowsB(D, 0) === D; out = { o, t: [1, 2].map(m => { const R = A.rowsB(D, m); return { n: R.n, x: [...R.x], y: [...R.y], F: A.foldsRows(R, 5, 1, m) }; }), all: A.measure(A.full({ p: 'B', dp: 2 })).curves[0] }")
    assert r["o"]
    for m, t in enumerate(r["t"], 1):
        assert t["n"] == 48 and t["x"][:24] == t["x"][24:] and t["y"][:24] == t["y"][24:] and sorted(sum(t["F"], [])) == list(range(48))
        split = [sum((i + 24) % 48 not in f for i in f) for f in map(set, t["F"])]
        assert (sum(split) == 0) if m == 2 else (min(split) > 0), split
    # twins together = group k-fold with one group for each fold; the fits against numpy
    t = r["t"][1]
    x, y, g = np.array(t["x"]), np.array(t["y"]), np.zeros(48)
    for k, f in enumerate(t["F"]):
        g[f] = k
    cv = [np.mean([np.mean((np.polyval(np.polyfit(x[a], y[a], d), x[b]) - y[b]) ** 2) for a, b in LeaveOneGroupOut().split(x, y, g)]) for d in range(8)]
    assert np.allclose(r["all"][:8], cv, rtol=1e-6)
    # copying every row does not change the least-squares curve
    assert np.allclose(np.polyfit(x, y, 5), np.polyfit(x[:24], y[:24], 5), rtol=1e-6)


def test_scenario_bias_and_variance(js):
    for stiff, good, wild in versions(js, "flex"):
        assert stiff["bias2"] > 20 * stiff["variance"] and wild["variance"] > 20 * wild["bias2"]
        assert good["total"] < min(stiff["total"], wild["total"]) and good["bias2"] < 0.01 and good["variance"] < 0.03


def test_scenario_networks(js):
    r = versions(js, "net")
    plain = js(f"out = {SEEDS}.map(q => A.measure(A.full({{ p: 'C', r: 0, es: 0, sc: q || 1 }})).loss)")
    for p, (es, drop, wd, both) in zip(plain, r):
        assert max(es["loss"], both["loss"]) < 0.6 * p, (p, es, both)                               # both ways of stopping early beat A on every draw
    med = lambda i: np.median([v[i]["loss"] for v in r])
    assert med(1) < np.median(plain) and med(2) < np.median(plain)                                  # dropout and weight decay: usually, not always
    assert r[0][1]["loss"] < plain[0] and r[0][2]["loss"] < plain[0]


def test_accuracy_matches_sklearn(js):
    from sklearn.metrics import accuracy_score
    d = scores(js)
    y, s = np.array(d["y"]), np.array(d["sB"])
    for pi in (0.01, 0.1, 0.5):
        got = js(f"out = A.measure(A.full({{ m: 'B', pi: {pi} }}))['acc']")
        assert abs(got - accuracy_score(y, s >= 0.5, sample_weight=weights(y, pi))) < 1e-12
