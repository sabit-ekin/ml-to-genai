"""Privacy-preserving learning lab (site/js/play/privacy-algo.js, on top of section 7.8's c7pvlib in
site/js/widgets-ch07c.js): the normal distribution and the analytic Gaussian mechanism against SciPy (the δ also by direct
integration of the two densities); releases against scipy.stats; federated averaging against a NumPy round and the pooled
gradient step; the Rényi accountant against numerical integration of the divergence; DP-SGD steps against NumPy; gradients
by central differences; the ROC curve against scikit-learn; and the claims the lab's text makes."""
import json
import numpy as np
from scipy import integrate, stats
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve

EPS = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7, 10]      # the lab's ε slider
SIG = [0, 0.5, 0.7, 1, 1.5, 2, 3, 4, 6, 8]                       # the lab's noise multipliers


def test_normal_distribution_matches_scipy(js):
    x = np.concatenate([np.linspace(-37, 8, 181), [-2.5, 2.5, 0, -1e-9]])
    r = js(f"const x = {json.dumps(x.tolist())}; out = {{ p: x.map(A.phi), l: x.map(A.logPhi) }}")
    assert np.allclose(r["p"], stats.norm.cdf(x), rtol=1e-10, atol=0)
    assert np.allclose(r["l"], stats.norm.logcdf(x), rtol=1e-10, atol=1e-16)
    u = np.concatenate([10.0 ** -np.arange(1, 13), np.linspace(0.02, 0.98, 49), 1 - 10.0 ** -np.arange(1, 9)])
    assert np.allclose(js(f"out = {json.dumps(u.tolist())}.map(A.ppf)"), stats.norm.ppf(u), rtol=1e-7, atol=1e-9)


def test_gaussian_mechanism_is_exact(js):
    # r = 1, ε = 2 → 0.020923636; and δ is the integral of (p1 − e^ε p0)+, computed here from the two densities
    assert abs(js("out = A.gaussDelta(2, 1)") - 0.020923636) < 1e-9
    for eps, sig in ((0.3, 2.0), (1.0, 1.0), (2.5, 0.7), (5.0, 0.5)):
        f = lambda x: max(0.0, stats.norm.pdf(x, 1, sig) - np.exp(eps) * stats.norm.pdf(x, 0, sig))
        cross = 0.5 + eps * sig * sig                               # the ratio passes e^ε here
        ref = integrate.quad(f, cross, 1 + 12 * sig, epsabs=1e-14, epsrel=1e-11, limit=300)[0]
        assert abs(js(f"out = A.gaussDelta({eps}, {1 / sig})") - ref) < 1e-10, (eps, sig)
    for eps in EPS:
        for d in (1e-2, 1e-5, 1e-8):
            s, e = js(f"const s = A.gaussSigma({eps}, {d}); out = [s, A.gaussEps(1 / s, {d})]")
            assert abs(js(f"out = A.gaussDelta({eps}, {1 / s})") / d - 1) < 1e-6, (eps, d, s)      # equality, not just ≤
            ref = lambda t: stats.norm.cdf(0.5 / t - eps * t) - np.exp(eps + stats.norm.logcdf(-0.5 / t - eps * t)) - d
            assert abs(brentq(ref, s / 3, s * 3, xtol=1e-13) / s - 1) < 1e-6, (eps, d)
            assert abs(e - eps) < 1e-5, (eps, d, e)


def test_classic_formula_compared_with_analytic(js):
    # below ε = 1 the classic σ is larger than needed; at ε = 10 it is too small and breaks the promised δ
    for eps in (0.1, 0.2, 0.3, 0.5, 0.7):
        for d in (1e-2, 1e-5, 1e-8):
            a, c = js(f"out = [A.gaussSigma({eps}, {d}), A.classicSigma({eps}, {d})]")
            assert a < c, (eps, d, a, c)
    assert js("out = A.gaussDelta(10, 1 / A.classicSigma(10, 1e-5))") > 1.2e-5
    a, c, b = js("out = [A.gaussSigma(1, 1e-5), A.classicSigma(1, 1e-5), A.lapScale(1)]")
    assert (round(a, 2), round(c, 2), b) == (3.73, 4.84, 1)


def test_releases_follow_their_distributions(js):
    r = js("""const u = A.uniforms(20000, 3); out = { u, lap: u.with.map(q => A.release('lap', 1.25, 6, q)), ga: u.with.map(q => A.release('gauss', 3.7, 6, q)),
      one: [0.1, 0.5, 0.93].map(q => A.release('lap', 2, 5, q)) };""")
    assert stats.kstest(r["lap"], stats.laplace(6, 1.25).cdf).pvalue > 0.01
    assert stats.kstest(r["ga"], stats.norm(6, 3.7).cdf).pvalue > 0.01
    assert stats.kstest(r["u"]["without"], "uniform").pvalue > 0.01 and abs(np.corrcoef(r["u"]["with"], r["u"]["without"])[0, 1]) < 0.03
    assert np.allclose(r["one"], stats.laplace(5, 2).ppf([0.1, 0.5, 0.93]), atol=1e-12)
    assert np.allclose(r["lap"], stats.laplace(6, 1.25).ppf(r["u"]["with"]), atol=1e-8)       # A and B share each random number


def test_ratio_bounds(js):
    x = np.linspace(-20, 30, 1001)
    for eps in EPS:
        b = 1 / eps
        r = np.array(js(f"out = {json.dumps(x.tolist())}.map(x => A.logRatio('lap', {b}, x, 6, 5))"))
        assert np.max(np.abs(r)) <= eps * (1 + 1e-9) and abs(np.max(r) - eps) < 1e-9, eps
        assert np.allclose(r, stats.laplace(6, b).logpdf(x) - stats.laplace(5, b).logpdf(x), atol=1e-9)
        # bins of a histogram obey the same bound (exact bin probabilities)
        e = np.linspace(-20, 30, 101)
        p, q = np.diff(stats.laplace(6, b).cdf(e)), np.diff(stats.laplace(5, b).cdf(e))
        k = (p > 1e-9) & (q > 1e-9)
        assert np.all(np.abs(np.log(p[k] / q[k])) <= eps + 1e-4)
    s = js("out = A.gaussSigma(1, 1e-5)")
    r = np.array(js(f"out = {json.dumps(x.tolist())}.map(x => A.logRatio('gauss', {s}, x, 6, 5))"))
    assert np.allclose(r, stats.norm(6, s).logpdf(x) - stats.norm(5, s).logpdf(x), atol=1e-9)
    assert r[-1] > 1 and js(f"out = A.logRatio('gauss', {s}, 1e6, 6, 5)") > 1e4                 # unbounded
    # how often a release breaks e^ε: more often than δ (about 16 times at ε = 1), because δ counts only the excess
    # probability above e^ε times the other table's: p − e^ε p' = δ
    p, p2 = stats.norm.sf(5.5 + 1 * s * s, 6, s), stats.norm.sf(5.5 + 1 * s * s, 5, s)
    assert abs(js(f"out = A.phi(0.5 / {s} - {s})") / p - 1) < 1e-8 and abs(p / 1.61e-4 - 1) < 0.01, p
    assert abs((p - np.e * p2) / 1e-5 - 1) < 1e-4
    # a person who answered no: the two tables have the same count and the ratio is 1 everywhere
    assert js("const c = A.counts(1); out = [c.with, c.without, A.logRatio('lap', 1, 3, c.with, c.without)]") == [6, 6, 0]
    assert js("const c = A.counts(0); out = [c.with, c.without]") == [6, 5]


def test_averaging_many_releases(js):
    # the guess card: 100 releases leave one tenth of the noise, and the basic-composition budget is 100 ε
    r = js("""const u = A.uniforms(40000, 9).with, o = {}; for (const [m, s] of [['lap', 1], ['gauss', 3.73]]) { const a = []; for (let i = 0; i < 400; i++) a.push(A.running(u.slice(100 * i, 100 * i + 100).map(q => A.release(m, s, 6, q)))[99]); o[m] = a; } out = o;""")
    assert abs(np.std(r["lap"], ddof=1) / (np.sqrt(2) / 10) - 1) < 0.1 and abs(np.std(r["gauss"], ddof=1) / 0.373 - 1) < 0.1
    # Laplace: the attacker's certainty never passes e^{kε}/(1 + e^{kε})
    r = js("const u = A.uniforms(12, 5).with; let l = 0; out = u.map((q, i) => { l += A.logRatio('lap', 2, A.release('lap', 2, 6, q), 6, 5); return [A.posterior(l), A.posterior((i + 1) * 0.5)]; })")
    assert all(p <= cap + 1e-12 for p, cap in r)
    # k Gaussian releases are one release with σ/√k: the exact ε at the same δ is far below kε (14.4 against 100)
    e = js("out = [1, 10, 100, 1000].map(k => A.gaussEps(Math.sqrt(k) / A.gaussSigma(1, 1e-5), 1e-5))")
    assert np.allclose(e, [1, 3.6186, 14.4293, 71.2686], atol=1e-3), e


def np_round(w, clients, steps, lam):
    ws = []
    for X, y in clients:
        v = w.copy()
        for _ in range(steps):
            v = v - X.T @ (expit(X @ v) - y) / len(y)
        ws.append(v)
    return np.average(ws, axis=0, weights=lam), ws


def test_fedavg_against_numpy(js):
    for h, steps, weighted in ((1, 1, True), (1, 100, True), (0.5, 10, False)):
        r = js(f"const S = A.fedSetup({h}), R = A.fedRun(S, {steps}, {str(weighted).lower()}, 12); out = {{ c: S.clients, R, L: (() => {{ let w = [0, 0, 0]; for (let i = 0; i < 12; i++) w = A.L.fedRound(w, S.clients, {steps}, {str(weighted).lower()}).w; return w; }})() }};")
        cl = [(np.array([p["x"] + [1] for p in c]), np.array([p["y"] for p in c])) for c in r["c"]]
        n = np.array([len(c[1]) for c in cl])
        assert n.tolist() == [90, 40, 120, 50]
        w = np.zeros(3)
        for t in range(12):
            w, ws = np_round(w, cl, steps, n if weighted else np.ones(4))
            assert np.allclose(w, r["R"]["hist"][t + 1]["w"], atol=1e-10) and np.allclose(ws, r["R"]["hist"][t + 1]["ws"], atol=1e-10), (h, steps, t)
        assert r["L"] == r["R"]["hist"][12]["w"]                                                   # the same as section 7.8's code
        if steps == 1 and weighted:                                                                # one weighted local step = one pooled gradient step
            X, y, v = np.vstack([c[0] for c in cl]), np.concatenate([c[1] for c in cl]), np.zeros(3)
            for t in range(12):
                v = v - X.T @ (expit(X @ v) - y) / len(y)
            assert np.allclose(v, w, atol=1e-10)


def test_fedavg_claims(js):
    r = js("""const o = {}; for (const h of [0, 1]) { const S = A.fedSetup(h); o['c' + h] = S.cenAcc; o['ones' + h] = S.ones.map((v, k) => v / S.sizes[k]); for (const E of [1, 100]) for (const w of [true, false]) { const q = A.fedRun(S, E, w, 40).hist[40]; o[`${h}_${E}_${w}`] = { acc: q.acc, gap: q.gap, drift: q.drift, alone: Math.min(...q.alone), dist: q.dist }; } } out = o;""")
    near = lambda a, b, t=0.0051: abs(a - b) < t
    assert near(r["1_1_true"]["acc"], 0.837) and near(r["c1"], 0.837) and near(r["1_1_true"]["drift"], 0.18)      # section 7.8's numbers
    q = r["1_100_true"]
    assert near(q["acc"], 0.830) and near(q["drift"], 2.62) and near(q["gap"], 0.029) and near(q["alone"], 0.62)
    assert r["0_100_true"]["gap"] < 0.0005 and r["0_100_true"]["drift"] < 0.4                                    # same mix: many steps cost nothing
    assert near(r["1_1_false"]["gap"], 0.028) and r["1_1_false"]["gap"] > 20 * r["1_1_true"]["gap"]             # equal weights miss the pooled optimum
    assert min(r["ones1"][0], r["ones1"][2]) > 0.9 and max(r["ones1"][1], r["ones1"][3]) < 0.1, r["ones1"]


def test_one_record_leaks_from_its_gradient(js):
    r = js("const S = A.fedSetup(1), w = [0.4, -0.2, 0.7]; out = S.pooled.slice(0, 80).map(p => ({ p, q: A.invert(A.L.grad(w, [p])) }))")
    assert all(np.allclose(q["p"]["x"], q["q"]["x"], atol=1e-9) and q["p"]["y"] == q["q"]["y"] for q in r)
    assert js("out = A.invert([0, 0, 0])") is None


def renyi_by_quad(alpha, q, s):
    # D_α(mixture ‖ N(0, σ²)) with mixture (1 − q) N(0, σ²) + q N(1, σ²), integrated directly
    f = lambda x: np.exp(alpha * np.logaddexp(np.log1p(-q) + stats.norm.logpdf(x, 0, s), np.log(q) + stats.norm.logpdf(x, 1, s)) + (1 - alpha) * stats.norm.logpdf(x, 0, s))
    return np.log(integrate.quad(f, -12 * s, alpha + 12 * s, points=[0, 1, alpha], epsabs=0, epsrel=1e-12, limit=800)[0]) / (alpha - 1)


def test_renyi_accountant(js):
    assert abs(js("out = A.rho(2, 0.1, 1)") - 0.0170368632) < 1e-10
    for a, q, s in ((2, 0.1, 1), (3, 0.2, 2), (8, 0.2, 2), (16, 0.05, 1), (5, 0.5, 0.7), (24, 0.2, 4)):
        assert abs(js(f"out = A.rho({a}, {q}, {s})") / renyi_by_quad(a, q, s) - 1) < 1e-7, (a, q, s)
    # the other direction of the divergence is smaller here, so the lab charges the larger of the two
    for a, q, s in ((2, 0.1, 1), (8, 0.2, 2)):
        g = lambda x: np.exp(a * stats.norm.logpdf(x, 0, s) + (1 - a) * np.logaddexp(np.log1p(-q) + stats.norm.logpdf(x, 0, s), np.log(q) + stats.norm.logpdf(x, 1, s)))
        rev = np.log(integrate.quad(g, -a - 14 * s, 14 * s, epsabs=0, epsrel=1e-11, limit=800)[0]) / (a - 1)
        assert rev <= renyi_by_quad(a, q, s) + 1e-12, (a, q, s)
    for a in (2, 7, 64):
        assert abs(js(f"out = A.rho({a}, 1, 1.7)") - a / (2 * 1.7 ** 2)) < 1e-12
        assert abs(js(f"out = A.rho({a}, 0.999999999, 1.7)") - a / (2 * 1.7 ** 2)) < 1e-5
    r = js("const K = A.accountant(0.2, 2, 1e-4); out = { a: A.ALPHAS, rho: K.rho, e: [0, 1, 50, 150].map(t => K.at(t)) }")
    al, rho = np.array(r["a"]), np.array(r["rho"])
    for t, e in zip((1, 50, 150), r["e"][1:]):
        v = t * rho + np.log(1e4) / (al - 1)
        assert abs(e["eps"] - v.min()) < 1e-12 and e["alpha"] == al[v.argmin()]
    assert r["e"][0]["eps"] == 0 and round(r["e"][3]["eps"], 1) == 6.8, r["e"]
    # an upper bound: one unsampled step (q = 1) costs at least the exact Gaussian ε
    for s in (1, 2, 4):
        assert js(f"out = A.accountant(1, {s}, 1e-4).at(1).eps") >= js(f"out = A.gaussEps(1 / {s}, 1e-4)")


def test_logistic_gradient_and_clipping(js):
    r = js("""const D = A.makeC(100, 1), R = A.pairC(D, { q: 0.2, sigma: 2, C: 0.5, seed: 1 }).B, w = R.W[3], i = 7, G = A.gradsAt(D, R, 3);
      out = { w: Array.from(w), x: Array.from(D.mem.X[i]), y: D.mem.y[i], g: A.gradOf(w, D.mem.X[i], D.mem.y[i]), loss: A.lossOf(w, D.mem.X[i], D.mem.y[i]),
        G: G.map(q => ({ g: q.g, len: q.len, p: q.p, k: q.k, c: A.L.clip(q.g, 0.5) })) };""")
    w, x, y = np.array(r["w"]), np.array(r["x"]), r["y"]
    f = lambda v: np.logaddexp(0, v @ x) - y * (v @ x)
    num = np.array([(f(w + 1e-6 * e) - f(w - 1e-6 * e)) / 2e-6 for e in np.eye(len(w))])
    assert abs(f(w) - r["loss"]) < 1e-12 and np.max(np.abs(num - r["g"])) < 1e-8
    for q in r["G"]:
        n = np.linalg.norm(q["g"])
        assert abs(q["len"] - n) < 1e-12 and abs(np.hypot(*q["p"]) - n) < 1e-9                    # the drawn arrow has the true length
        assert np.linalg.norm(q["c"]) <= 0.5 + 1e-12 and np.allclose(np.array(q["g"]) * q["k"], q["c"], atol=1e-12)


def test_dpsgd_step_against_numpy(js):
    r = js("""const D = A.makeC(100, 2), P = A.pairC(D, { q: 0.2, sigma: 1.5, C: 0.4, seed: 2 }), f = R => ({ W: R.W.slice(0, 4).map(w => Array.from(w)), W150: Array.from(R.W[150]), b: R.batches, z: R.noise.slice(0, 3).map(q => Array.from(q.z)), len: R.noise.map(q => q.len) });
      out = { X: D.mem.X.map(x => Array.from(x)), y: D.mem.y, A: f(P.A), B: f(P.B) };""")
    X, y = np.array(r["X"]), np.array(r["y"])
    assert X.shape == (100, 201) and r["A"]["b"] == r["B"]["b"]                                     # both runs see the same batches
    for key, priv in (("A", False), ("B", True)):
        for t in range(3):
            w, idx = np.array(r[key]["W"][t]), r[key]["b"][t]
            G = (expit(X[idx] @ w) - y[idx])[:, None] * X[idx]
            if priv:
                G = G / np.maximum(1, np.linalg.norm(G, axis=1) / 0.4)[:, None]
            nxt = w - 4 * (G.sum(0) + (np.array(r[key]["z"][t]) if priv else 0)) / 20
            assert np.allclose(nxt, r[key]["W"][t + 1], atol=1e-10), (key, t)
    size = np.array([len(b) for b in r["A"]["b"]])
    assert abs(size.mean() - 20) < 1.2 and 10 < size.var() < 24                                     # Poisson sampling: binomial(100, 0.2)
    z = np.concatenate(r["B"]["z"]) / 0.6
    assert stats.kstest(z, "norm").pvalue > 0.01
    assert abs(np.mean(r["B"]["len"]) / (0.6 * np.sqrt(201)) - 1) < 0.02 and max(r["A"]["len"]) == 0


def test_membership_roc_matches_sklearn(js):
    rng = np.random.default_rng(1)
    for rnd in (12, 1):                                                                              # with and without many ties
        m, o = np.round(rng.exponential(0.6, 100), rnd), np.round(rng.exponential(1, 400), rnd)
        r = js(f"out = A.roc({json.dumps(m.tolist())}, {json.dumps(o.tolist())})")
        yy, sc = np.r_[np.ones(100), np.zeros(400)], -np.r_[m, o]                                    # low loss → member
        f, t, _ = roc_curve(yy, sc, drop_intermediate=False)
        assert abs(r["auc"] - roc_auc_score(yy, sc)) < 1e-12 and abs(r["adv"] - np.max(t - f)) < 1e-12
        assert np.allclose([p["fpr"] for p in r["pts"]], f) and np.allclose([p["tpr"] for p in r["pts"]], t)
    c = js("out = A.chanceAdv(100, 1000, 200, 1)")
    ref = np.mean([stats.ks_2samp(rng.random(100), rng.random(1000), alternative="greater").statistic for _ in range(2000)])
    assert abs(c - ref) < 0.01 and 0.05 < c < 0.08, (c, ref)
    assert abs(js("out = A.advCap(3, 1e-4)") - (np.exp(3) - 1 + 2e-4) / (np.exp(3) + 1)) < 1e-12 and js("out = A.advCap(Infinity, 1e-4)") == 1


def test_plain_and_private_claims(js):
    r = js("""const res = {}; const run = (key, n, o, seeds) => { res[key] = seeds.map(s => { const D = A.makeC(n, s), P = A.pairC(D, Object.assign({ q: 0.2, sigma: 2, C: 0.5, seed: s }, o)), a = A.attack(D, P.A.W[150]), b = A.attack(D, P.B.W[150]);
        return [a.E.mem.acc, a.E.non.acc, a.R.adv, b.E.mem.acc, b.E.non.acc, b.R.adv]; }); };
      const S = [1, 2, 3, 4, 5, 6, 7, 8];
      run('base', 100, {}, S); run('s4', 100, { sigma: 4 }, S); run('s0', 100, { sigma: 0 }, S); run('n800', 800, {}, S.slice(0, 4)); run('n800s4', 800, { sigma: 4 }, S.slice(0, 4));
      out = { res, eps: [0.5, 1, 2, 4, 8].map(s => A.accountant(0.2, s, 1e-4).at(150).eps), q: [0.1, 0.2, 0.4].map(q => A.accountant(q, 2, 1e-4).at(150).eps) };""")
    m = {k: np.array(v) for k, v in r["res"].items()}
    for k, v in m.items():
        print(f"        {k}: plain train/test/adv, private train/test/adv: mean {np.round(v.mean(0), 3)}; seed 1 {np.round(v[0], 3)}")
    print("        eps for sigma .5 1 2 4 8:", np.round(r["eps"], 2), " eps for q .1 .2 .4:", np.round(r["q"], 2))
    b = m["base"]
    assert np.all(b[:, 0] >= 0.99) and np.all(b[:, 1] < 0.92) and np.all(b[:, 2] > 0.3)             # the plain model fits (almost) every member and leaks
    assert b[0, 0] == 1 and np.allclose(m["s0"][:, 5], b[:, 2], atol=0.05)                           # clipping without noise leaks as much as plain training
    assert np.all(np.abs(m["n800"][:, 2] - m["n800"][:, 5]) < 0.03) and np.all(m["n800"][:, 2] < 0.12)   # 800 people: hardly any overfitting, hardly any leak either way
    assert np.all(b[:, 5] < b[:, 2]) and np.all(b[:, 4] < b[:, 1])                                  # private: smaller advantage, lower accuracy, every seed
    assert m["s4"].mean(0)[5] < b.mean(0)[5] and m["s4"].mean(0)[4] < b.mean(0)[4]
    assert m["n800"].mean(0)[4] > b.mean(0)[4] + 0.1 and m["n800"].mean(0)[5] < b.mean(0)[5]         # more people, same ε: better on both counts
    e = r["eps"]
    assert all(x > y for x, y in zip(e, e[1:])) and e[1] > 2 * e[2]                                  # halving σ from 2 to 1 more than doubles ε
    assert r["q"][0] < r["q"][1] < r["q"][2]


def test_page_texts_and_guess_answers(js):
    """Numbers quoted under 'Things to try' and the answers of Guess first, at the page's opening settings."""
    r = js("""const S = A.fedSetup(1), a = A.fedRun(S, 1, true, 40).hist[40], b = A.fedRun(S, 100, true, 40).hist[40], z = A.fedRun(A.fedSetup(0), 100, true, 40).hist[40];
      const c = A.counts(0), U = A.uniforms(1000, 4); let l = 0; for (let i = 0; i < 100; i++) l += A.logRatio('lap', 1, A.release('lap', 1, c.with, U.with[i]), c.with, c.without);
      const att = (n, s) => { const D = A.makeC(n, 1), P = A.pairC(D, { q: 0.2, sigma: s, C: 0.5, seed: 1 }), x = A.attack(D, P.A.W[150]), y = A.attack(D, P.B.W[150]); return [x.R.adv, y.R.adv, y.E.non.acc]; };
      const e = s => A.accountant(0.2, s, 1e-4).at(150).eps, base = att(100, 2);
      out = { drift: [a.drift, b.drift], gap: [a.gap, b.gap, z.gap], lap: A.lapScale(0.5) / A.lapScale(1), gau: A.gaussSigma(0.5, 1e-5) / A.gaussSigma(1, 1e-5), post: A.posterior(l), base, s0: att(100, 0), n800: att(800, 2),
        luck: [A.chanceAdv(100, 1000, 120, 1), A.chanceAdv(800, 1000, 120, 1)], ratio: e(1) / e(2),
        g: [A.sureBucket(A.posterior(l)), A.closerBucket(a.gap, b.gap), A.aloneBucket(b.acc, Math.min(...b.alone)), A.advBucket(base[0], base[1], A.chanceAdv(100, 1000, 120, 1)), A.epsBucket(e(1) / e(2))] };""")
    print("        page texts:", {k: (np.round(v, 4).tolist() if k != "g" else v) for k, v in r.items()})
    assert np.round(r["drift"], 2).tolist() == [0.18, 2.62] and round(r["gap"][1], 3) == 0.029 and r["gap"][2] < 5e-4
    assert r["lap"] == 2 and 1.5 < r["gau"] < 2.1
    assert r["g"] == ["sure", "A", "lots", "less", "more"]
    assert abs(r["s0"][1] - r["base"][0]) < 0.02
    assert r["n800"][2] > r["base"][2] + 0.15                                                       # much more accurate
    assert all(x - r["luck"][1] < y - r["luck"][0] - 0.1 for x, y in zip(r["n800"][:2], r["base"][:2]))   # edges closer to luck
    assert js("out = [A.sureBucket(0.5), A.sureBucket(0.73), A.sureBucket(0.95), A.closerBucket(0.01, 0.0101), A.closerBucket(0.03, 0.01), A.aloneBucket(0.83, 0.82), A.aloneBucket(0.83, 0.76), A.advBucket(0.4, 0.07, 0.06), A.advBucket(0.3, 0.29, 0.06), A.epsBucket(1.2), A.epsBucket(2)]") == \
        ["coin", "lean", "likely", "same", "B", "same", "some", "gone", "same", "little", "double"]


def test_no_nan_at_slider_ends(js):
    r = js(f"""const bad = [], ok = (n, v) => {{ if (typeof v !== 'number' || Number.isNaN(v)) bad.push(n); }};
      for (const e of {json.dumps(EPS)}) for (const d of [1e-2, 1e-8]) {{ const s = A.gaussSigma(e, d); ok('s' + e, s); if (!(s > 0 && s < 1e4)) bad.push(['range', e, d, s]); for (const k of [1, 1000]) ok('ge' + e, A.gaussEps(Math.sqrt(k) / s, d)); ok('rel', A.release('gauss', s, 6, 1e-12)); }}
      for (const s of {json.dumps(SIG)}) for (const q of [0.05, 0.5, 1]) {{ const K = A.accountant(q, s, 1e-6); for (const t of [0, 1, 150]) ok('acc', K.at(t).eps); if (s === 0 && K.at(1).eps !== Infinity) bad.push('σ = 0 must be ∞'); }}
      for (const s of {json.dumps([s for s in SIG if s])}) for (const q of [0.05, 0.2, 1]) for (const d of [1e-3, 1e-8]) {{ const a = A.accountant(q, s, d).at(150).eps, b = A.accountant(q, s / 2, d).at(150).eps; if (!(isFinite(b) && b > a)) bad.push(['half', s, q, d, a, b]); }}   // the 'halve σ' guess
      const D = A.makeC(100, 3); for (const q of [0.05, 1]) for (const C of [0.1, 2]) for (const s of [0, 8]) {{ const P = A.pairC(D, {{ q, C, sigma: s, seed: 3 }}); for (const R of [P.A, P.B]) {{ const a = A.attack(D, R.W[150]); [a.E.mem.mean, a.E.non.acc, a.R.adv, a.R.auc].forEach(v => ok('dp', v)); if (R.batches[0].length) A.gradsAt(D, R, 0).forEach(g => ok('g', g.p[1])); }} }}
      for (const h of [0, 1]) for (const E of A.STEPS) {{ const q = A.fedRun(A.fedSetup(h), E, false, 40).hist[40]; [q.acc, q.gap, q.drift, q.dist].forEach(v => ok('fed', v)); }}
      out = bad;""")
    assert r == [], r


# ---------- scenarios ----------
def test_average_of_laplace_releases(js):
    """The density of the average of k Laplace draws: against the characteristic function, and k = 1 against the plain density."""
    x = np.linspace(-6, 9, 31)
    for k, b in ((1, 2.0), (2, 2.0), (5, 5.0), (10, 10.0), (100, 2.0)):
        got = np.array(js(f"out = {json.dumps(x.tolist())}.map(x => A.meanDensity({b}, {k}, x, 1.5))"))
        assert np.all(np.isfinite(got))
        if k == 1:
            assert np.allclose(got, stats.laplace.pdf(x, 1.5, b), rtol=1e-12)
            continue
        hi = 60 * k / b if k == 2 else 40 * np.sqrt(k) / b
        lim = 4000 * k / b if k == 2 else hi
        t = np.linspace(0, lim, 400001)
        phi = (1 + (b * t / k) ** 2) ** -k
        ref = np.array([integrate.simpson(np.cos(t * (q - 1.5)) * phi, x=t) / np.pi for q in x])
        assert np.allclose(got, ref, atol=2e-6), (k, np.abs(got - ref).max())


def test_scenarios_are_complete(js):
    r = js("out = A.SCENARIOS.map(s => ({ key: s.key, part: s.part, watch: s.watch, notes: s.notes, keys: A.scenarioKeys(s), v: s.variants.map((v, i) => ({ see: v.see, set: A.scenarioSet(s, i) })) }));")
    assert 5 <= len(r) <= 10 and len({s["key"] for s in r}) == len(r)
    KS = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
    lists = {"e": EPS, "sg": SIG, "k": KS, "C": [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2], "n": [100, 200, 400, 800], "q": [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1]}
    for s in r:
        assert 2 <= len(s["v"]) <= 4 and s["watch"] and s["notes"] == "7.8", s["key"]
        assert len({json.dumps([v["set"][k] for k in s["keys"]]) for v in s["v"]}) == len(s["v"]), f"{s['key']}: two versions with the same settings"
        for v in s["v"]:
            assert v["see"] and v["set"]["p"] == s["part"]
            assert all(v["set"][k] in li for k, li in lists.items() if k in v["set"]), f"{s['key']}: a value that the slider does not have"


def scen(js, part, seeds):
    key = "sa" if part == "A" else "sc"
    return js(f"""out = {{}}; A.SCENARIOS.filter(s => s.part === '{part}').forEach(s => {{ out[s.key] = {{}};
      s.variants.forEach((v, i) => {{ out[s.key][v.key] = {json.dumps(seeds)}.map(q => {{ const r = A.scenarioResult(s, i, {{ {key}: q }}); if (r.eps === Infinity) r.eps = 1e99; return r; }}); }}); }});""")


def test_scenarios_of_part_a(js):
    r = scen(js, "A", [4, 1, 2, 3, 5])
    one = lambda key, v, f: r[key][v][0][f]
    # noise and the limit of an attacker are closed forms; one release always lands on the limit or on its mirror image
    for key in ("eps", "many", "split"):
        for v, L in r[key].items():
            for q in L:
                assert abs(q["left"] - np.sqrt(2 / q["k"]) / q["eps"]) < 1e-12 and abs(q["limit"] - expit(q["k"] * q["eps"])) < 1e-12
                assert 1 - q["limit"] - 1e-12 <= q["sure"] <= q["limit"] + 1e-12, (key, v)
    assert one("eps", "tiny", "sd") > 2 * 6 and round(one("eps", "one", "limit"), 2) == 0.73 and round(one("eps", "half", "limit"), 2) == 0.62
    assert one("eps", "big", "limit") > 0.99 and one("eps", "big", "sd") < 0.3
    assert [one("many", v, "spent") for v in ("k1", "k10", "k100")] == [0.5, 5, 50]
    assert abs(one("many", "k1", "left") / one("many", "k10", "left") - 3.16) < 0.01
    sure = np.array(js("const s = A.scenario('many'); out = Array.from({ length: 200 }, (_, i) => A.scenarioResult(s, 2, { sa: i + 1 }).sure)"))
    print(f"        100 answers at ε = 0.5: over 95% sure in {np.mean(sure > 0.95):.0%} of 200 runs")
    assert np.mean(sure > 0.95) > 0.9 and all(q["sure"] > 0.9 for q in r["many"]["k100"])      # the text says “in most runs”
    assert all(abs(r["split"][v][0]["spent"] - 1) < 1e-12 for v in r["split"])
    left = [one("split", v, "left") for v in ("s1", "s2", "s5", "s10")]
    assert left == sorted(left) and abs(left[3] / left[0] - np.sqrt(10)) < 1e-9
    s = [one("delta", v, "sd") for v in ("d2", "d5", "d8")]
    assert 1.9 < s[1] / s[0] < 2.1 and 1.3 < s[2] / s[1] < 1.4
    # the share of releases in the striped zones, where e^ε is broken, falls with δ
    out = [stats.norm.sf(0.5 / q + q) + stats.norm.sf(q - 0.5 / q) for q in s]
    print("        releases in the striped zones:", np.round(out, 7))
    assert out[0] > 0.03 and out[1] < 1e-3 and out[2] < 1e-6
    # lesson 5: ten different questions for one budget, Laplace against Gaussian noise
    g = js("out = A.gaussSigma(1, 1e-5)") * np.sqrt(10)
    assert g < np.sqrt(2) * 10 and js("out = A.gaussSigma(1, 1e-5)") > np.sqrt(2)


def test_scenarios_of_part_c(js):
    r = scen(js, "C", [1, 2, 3, 4, 5])
    m = {k: {v: {f: np.array([q[f] for q in L]) for f in ("eps", "acc", "edge")} | {"pa": np.array([q["plain"]["acc"] for q in L]), "pe": np.array([q["plain"]["edge"] for q in L])} for v, L in d.items()} for k, d in r.items()}
    for k, d in m.items():
        print(f"        {k}:", {v: (np.round(q["acc"], 2).tolist(), np.round(q["edge"], 2).tolist()) for v, q in d.items()})
    n = m["noise"]
    assert n["n0"]["eps"][0] > 1e90 and np.round([n[v]["eps"][0] for v in ("n1", "n2", "n4")], 1).tolist() == [19.2, 6.8, 3.0]
    assert np.all(np.abs(n["n0"]["acc"] - n["n0"]["pa"]) < 0.02)
    for a, b in (("n0", "n1"), ("n1", "n2"), ("n2", "n4")):
        assert np.all(n[a]["acc"] > n[b]["acc"] + 0.03) and np.all(n[a]["edge"] > n[b]["edge"])
    assert np.all(n["n4"]["acc"] < 0.68)
    c = m["clip"]
    assert len({round(c[v]["eps"][0], 9) for v in c}) == 1
    assert np.all(np.abs(c["c1"]["acc"] - 0.5) < 0.05) and np.all(c["c2"]["acc"] > c["c5"]["acc"]) and np.all(c["c5"]["acc"] > c["c20"]["acc"])
    a = m["attack"]
    assert np.all(np.abs(a["none"]["edge"] - a["none"]["pe"]) < 1e-9), "C = 2 cuts nothing and σ = 0 adds nothing: plain training"
    assert np.all(np.abs(a["cut"]["edge"] - a["none"]["edge"]) < 0.02) and np.all(a["none"]["edge"] > 0.35)
    assert np.all(a["some"]["edge"] < a["cut"]["edge"] - 0.1) and np.all(a["some"]["edge"] > 0.12) and np.all(a["strong"]["edge"] < a["some"]["edge"]) and np.all(a["strong"]["edge"] < 0.15)
    assert np.all(a["strong"]["acc"] < 0.62)
    p = m["people"]
    assert len({round(p[v]["eps"][0], 9) for v in p}) == 1
    for x, y in (("p1", "p2"), ("p2", "p4"), ("p4", "p8")):
        assert np.all(p[x]["acc"] < p[y]["acc"])
    assert np.all(p["p4"]["pa"] - p["p4"]["acc"] < 0.05) and np.all(p["p8"]["pa"] - p["p8"]["acc"] < 0.03) and np.all(p["p4"]["edge"] < p["p2"]["edge"]) and np.all(p["p8"]["edge"] < 0.13)


def test_scenario_claims_about_clipping(js):
    """How many gradients are cut, and how long the noise is; the numbers of the lessons “Where to clip” and “More people”."""
    r = js("""const D = A.makeC(100, 1); out = {}; for (const C of [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2]) { const R = A.dpRun(D, { lr: 4, T: 150, q: 0.2, sigma: 2, C, seed: 1, priv: true }); let cut = 0, n = 0;
      for (let t = 0; t < 150; t++) A.gradsAt(D, R, t).forEach(g => { n++; cut += g.k < 1; }); out[C] = [cut / n, R.noise.reduce((s, z) => s + z.len, 0) / 150, A.evalAt(D, R.W[150]).non.acc]; }""")
    print("        cut, noise length, accuracy:", {k: np.round(v, 2).tolist() for k, v in r.items()})
    cut = {float(k): v[0] for k, v in r.items()}
    assert cut[0.1] > 0.8 and 0.5 < cut[0.2] < cut[0.1] and cut[0.5] < cut[0.2] and cut[2.0] == 0
    acc = {float(k): v[2] for k, v in r.items()}
    assert max(acc, key=acc.get) == 0.2
    for k, v in r.items():
        assert abs(v[1] / (2 * float(k) * np.sqrt(201)) - 1) < 0.02
