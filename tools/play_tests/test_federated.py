"""Federated learning lab (site/js/play/federated-algo.js): the Dirichlet split against scipy.stats; the network's gradient by
central differences; one local step against pooled gradient descent; FedAvg, FedProx, SCAFFOLD (option II) and server momentum,
with and without client sampling, against a NumPy version written from the papers; the two-weight case against closed forms
(where FedAvg and FedProx settle, and that SCAFFOLD reaches the pooled optimum); the pairwise masks, the dropout repair and
the robust averages against NumPy and SciPy; and the claims the lab's text makes."""
import json
import numpy as np
from scipy import stats

LR = 0.5
ALPHAS = [0.05, 0.1, 0.3, 1, 3, 10, 100]


def test_dirichlet_matches_scipy(js):
    for a in (0.05, 0.3, 1, 10):
        x = np.array(js(f"const r = M.rng(5); out = Array.from({{ length: 6000 }}, () => A.dirichlet(r, [{a}, {a}, {a}]))"))
        assert np.allclose(x.sum(1), 1) and x.min() >= 0
        assert np.allclose(x.mean(0), 1 / 3, atol=0.025), (a, x.mean(0))
        v = stats.dirichlet([a] * 3).var()
        assert np.allclose(x.var(0), v, rtol=0.08), (a, x.var(0), v)
        if a >= 0.3:                                               # the marginal is Beta(a, 2a); for tiny a rounding piles up at 0 and 1
            assert stats.kstest(x[:, 0], stats.beta(a, 2 * a).cdf).pvalue > 0.005, a
    x = np.array(js("const r = M.rng(9); out = Array.from({ length: 4000 }, () => A.dirichlet(r, [2, 1, 0.5]))"))
    assert np.allclose(x.mean(0), np.array([2, 1, 0.5]) / 3.5, atol=0.015)


def test_client_data(js):
    for task in ("arms", "blobs", "rings"):
        for sizes in ("equal", "uneven"):
            d = js(f"const D = A.makeA({{ task: '{task}', alpha: 0.3, sizes: '{sizes}', seed: 2 }}); out = {{ n: D.sizes, c: D.clients.map(c => c.count), y: D.clients.map(c => c.y), N: D.n, p: D.pooled.y.length, t: D.test.y, s: D.share }}")
            assert sum(d["n"]) == d["N"] == d["p"] == 480 and [len(y) for y in d["y"]] == d["n"]
            assert d["c"] == [np.bincount(y, minlength=3).tolist() for y in d["y"]]
            assert np.bincount(d["t"]).tolist() == [200, 200, 200] and abs(sum(d["s"]) - 1) < 1e-12
    # a small alpha gives clients with almost one class, a large one gives everybody the same mix
    top = lambda a: np.mean([js(f"const D = A.makeA({{ task: 'rings', alpha: {a}, sizes: 'equal', seed: {s} }}); out = D.clients.map(c => Math.max(...c.count) / c.n)") for s in range(1, 7)])
    t = [top(a) for a in ALPHAS]
    assert all(p > q - 0.01 for p, q in zip(t, t[1:])) and t[0] > 0.93 and t[-1] < 0.45, t


# ---------------- the network and the rounds in NumPy ----------------
def unpack(w, H=10):
    return w[:2 * H].reshape(H, 2), w[2 * H:3 * H], w[3 * H:6 * H].reshape(3, H), w[6 * H:]


def forward(w, X):
    W, b, V, c = unpack(w)
    h = np.tanh(X @ W.T + b)
    z = h @ V.T + c
    p = np.exp(z - z.max(1, keepdims=True))
    return h, p / p.sum(1, keepdims=True)


def loss(w, X, y):
    return -np.log(forward(w, X)[1][np.arange(len(y)), y]).mean()


def grad(w, X, y):
    W, b, V, c = unpack(w)
    h, p = forward(w, X)
    e = p.copy(); e[np.arange(len(y)), y] -= 1
    d = (e @ V) * (1 - h * h)
    n = len(y)
    return np.concatenate([(d.T @ X / n).ravel(), d.mean(0), (e.T @ h / n).ravel(), e.mean(0)])


def setup(js, seed=1, alpha=0.1, sizes="equal", task="rings"):
    r = js(f"const D = A.makeA({{ task: '{task}', alpha: {alpha}, sizes: '{sizes}', seed: {seed} }}); out = {{ C: D.clients.map(c => [c.X, c.y]), T: [D.test.X, D.test.y], w: Array.from(A.netInit({seed})) }}")
    return [(np.array(x), np.array(y)) for x, y in r["C"]], (np.array(r["T"][0]), np.array(r["T"][1])), np.array(r["w"])


def reference(C, w, alg, steps, mu, beta, sampled):
    """McMahan et al. 2017; Li et al. 2020; Karimireddy et al. 2020 (option II, weighted by data size); Hsu et al. 2019."""
    n = np.array([len(y) for _, y in C]); share = n / n.sum()
    c = np.zeros_like(w); ck = np.zeros((len(C), len(w))); v = np.zeros_like(w); path = [w]
    for S in sampled:
        lam = n[S] / n[S].sum(); ys = []
        for k in S:
            y = w.copy()
            for _ in range(steps):
                g = grad(y, *C[k])
                if alg == "prox": g = g + mu * (y - w)
                if alg == "scaf": g = g - ck[k] + c
                y = y - LR * g
            ys.append(y)
        d = sum(l * (y - w) for l, y in zip(lam, ys))
        if alg == "mom": v = beta * v + d; d = v
        if alg == "scaf":
            new = [ck[k] - c + (w - y) / (steps * LR) for k, y in zip(S, ys)]
            c = c + sum(share[k] * (q - ck[k]) for k, q in zip(S, new))
            for k, q in zip(S, new): ck[k] = q
        w = w + d; path.append(w)
    return np.array(path)


def test_network_gradient(js):
    C, T, w = setup(js)
    X, y = C[4]
    a = js("const D = A.makeA({ task: 'rings', alpha: 0.1, sizes: 'equal', seed: 1 }), w = A.netInit(1); out = { P: A.P, g: Array.from(A.netGrad(w, D.clients[4])), l: A.netLoss(w, D.clients[4]), a: A.netAcc(w, D.test), p: A.netProbs(w, D.test.X[7]) }")
    assert a["P"] == len(w) == 63
    num = np.array([(loss(w + 1e-5 * e, X, y) - loss(w - 1e-5 * e, X, y)) / 2e-5 for e in np.eye(63)])
    assert np.allclose(a["g"], num, atol=1e-8) and np.allclose(a["g"], grad(w, X, y), atol=1e-12)
    assert abs(a["l"] - loss(w, X, y)) < 1e-12 and np.allclose(a["p"], forward(w, T[0][7:8])[1][0])
    assert abs(a["a"] - (forward(w, T[0])[1].argmax(1) == T[1]).mean()) < 1e-12


def test_rounds_match_numpy(js):
    for sizes, m in (("equal", 8), ("uneven", 8), ("uneven", 3)):
        C, T, w = setup(js, alpha=0.3, sizes=sizes)
        for alg, steps in (("avg", 5), ("prox", 5), ("scaf", 5), ("mom", 5), ("scaf", 1)):
            r = js(f"const D = A.makeA({{ task: 'rings', alpha: 0.3, sizes: '{sizes}', seed: 1 }}); const s = A.runA(D, {{ alg: '{alg}', steps: {steps}, mu: 0.3, beta: 0.7, m: {m}, rounds: 8 }}); "
                   "out = { w: s.hist.map(h => Array.from(h.w)), S: s.hist.slice(1).map(h => h.S), lam: s.hist.slice(1).map(h => h.lam), acc: s.hist.map(h => h.acc), loss: s.hist.map(h => h.loss), kb: s.hist.map(h => h.kb), drift: s.hist.map(h => h.drift), ws: s.hist[8].ws.map(v => Array.from(v)) }")
            ref = reference(C, w, alg, steps, 0.3, 0.7, r["S"])
            assert np.allclose(r["w"], ref, atol=1e-9), (sizes, m, alg, np.abs(np.array(r["w"]) - ref).max())
            assert all(len(set(S)) == m and abs(sum(l) - 1) < 1e-12 for S, l in zip(r["S"], r["lam"]))   # weights over the clients that took part
            n = np.array([len(y) for _, y in C])
            assert all(np.allclose(l, n[S] / n[S].sum()) for S, l in zip(r["S"], r["lam"]))
            P = np.vstack([x for x, _ in C]), np.concatenate([y for _, y in C])
            assert np.allclose(r["loss"], [loss(v, *P) for v in ref], atol=1e-9)
            assert np.allclose(r["acc"], [(forward(v, T[0])[1].argmax(1) == T[1]).mean() for v in ref])
            assert abs(r["drift"][8] - sum(l * np.linalg.norm(np.array(v) - ref[8]) for l, v in zip(r["lam"][7], r["ws"]))) < 1e-9
            assert np.allclose(np.diff(r["kb"]), (4 if alg == "scaf" else 2) * m * 63 * 4 / 1000)


def test_identities(js):
    r = js("""const D = A.makeA({ task: 'rings', alpha: 0.1, sizes: 'uneven', seed: 3 }), W = o => Array.from(A.runA(D, Object.assign({ mu: 0, beta: 0, m: 8, rounds: 12 }, o)).hist[12].w);
      out = { one: W({ alg: 'avg', steps: 1 }), pooled: Array.from(A.pooledA(D, 12).w), sc1: W({ alg: 'scaf', steps: 1 }), avg: W({ alg: 'avg', steps: 10 }), prox0: W({ alg: 'prox', steps: 10 }), mom0: W({ alg: 'mom', steps: 10 }) };""")
    assert np.allclose(r["one"], r["pooled"], atol=1e-12)          # one local step, weights by data size = one pooled gradient step
    assert np.allclose(r["one"], r["sc1"], atol=1e-10)
    assert np.allclose(r["avg"], r["prox0"], atol=1e-13) and np.allclose(r["avg"], r["mom0"], atol=1e-13)


def test_sampling_is_uniform(js):
    S = np.array(js("const r = M.rng(4); out = Array.from({ length: 8000 }, () => A.sampleClients(r, 3, 8))"))
    assert np.all(np.diff(S, axis=1) > 0)
    assert np.allclose(np.bincount(S.ravel(), minlength=8) / 8000, 3 / 8, atol=0.02)


# ---------------- Part B ----------------
def test_two_weights_match_least_squares(js):
    for h in (0, 0.4, 1):
        r = js(f"const P = A.makeB({h}); out = {{ pts: P.clients.map(c => c.pts), H: P.clients.map(c => c.H), b: P.clients.map(c => c.b), o: P.clients.map(c => c.opt), opt: P.opt, lam: P.lam, min: P.pool.min, q: A.quad(P.pool, [0.3, -0.7]), g: A.quadGrad(P.clients[1], [0.3, -0.7]) }}")
        al = np.vstack(r["pts"])
        assert np.allclose(r["opt"], np.polyfit(al[:, 0], al[:, 1], 1), atol=1e-9)
        for p, o in zip(r["pts"], r["o"]):
            p = np.array(p); assert np.allclose(o, np.polyfit(p[:, 0], p[:, 1], 1), atol=1e-9)
        half = lambda w, p: 0.5 * np.mean((w[0] * p[:, 0] + w[1] - p[:, 1]) ** 2)
        assert abs(r["min"] - half(r["opt"], al)) < 1e-12 and abs(r["q"] - half([0.3, -0.7], al)) < 1e-12
        p = np.array(r["pts"][1]); e = 0.3 * p[:, 0] - 0.7 - p[:, 1]
        assert np.allclose(r["g"], [np.mean(e * p[:, 0]), np.mean(e)], atol=1e-12)


def test_where_each_method_settles(js):
    I = np.eye(2)
    for h in (0.5, 1):
        P = js(f"const P = A.makeB({h}); out = {{ H: P.clients.map(c => c.H), b: P.clients.map(c => c.b), lam: P.lam, opt: P.opt, HP: P.pool.H }}")
        for lr in (0.1, 0.3):
            for steps in (1, 2, 5, 10, 20, 50):
                for alg, mu in (("avg", 0), ("prox", 0.3), ("prox", 3), ("scaf", 0)):
                    o = f"{{ alg: '{alg}', mu: {mu}, steps: {steps}, lr: {lr}, rounds: 3000 }}"
                    fx, end = js(f"const P = A.makeB({h}), o = {o}; out = [A.fixedB(P, o), A.runB(P, o).hist[3000].w]")
                    assert np.allclose(fx, end, atol=1e-7), (h, lr, steps, alg, mu, fx, end)
                    # closed form: client k ends at y = z_k + (I − lr(H_k + μI))^E (w − z_k), z_k = (H_k + μI)⁻¹(b_k + μw)
                    if alg != "scaf":
                        T, t = np.zeros((2, 2)), np.zeros(2)
                        for H, b, l in zip(P["H"], P["b"], P["lam"]):
                            M = np.array(H) + mu * I; Q = np.linalg.matrix_power(I - lr * M, steps); Z = np.linalg.inv(M)
                            T += l * (Q + (I - Q) @ Z * mu); t += l * (I - Q) @ Z @ np.array(b)
                        assert np.allclose(np.linalg.solve(I - T, t), fx, atol=1e-9)
                    d = np.linalg.norm(np.array(end) - P["opt"])
                    if alg == "scaf" or (alg == "avg" and steps == 1):
                        assert d < 1e-7, (h, lr, steps, alg, d)
                    elif steps >= 5:
                        assert d > 1e-2, (h, lr, steps, alg, d)
    # the same data for everybody (h = 0): little harm; and more local steps settle farther away
    g = js("const f = (h, s) => { const P = A.makeB(h); return A.quad(P.pool, A.fixedB(P, { alg: 'avg', steps: s, lr: 0.3 })) - P.pool.min; }; out = { same: f(0, 50), more: A.STEPS.map(s => f(1, s)) }")
    assert g["same"] < 1e-5 and all(a < b for a, b in zip(g["more"], g["more"][1:])), g


# ---------------- Part C ----------------
def test_masks_cancel(js):
    r = js("""const r = M.rng(3), U = Array.from({ length: 6 }, () => [3 * r.normal(), 3 * r.normal()]);
      out = { U, R: A.C.R, a: A.maskRound(U, 1), b: A.maskRound(U, 1, 0), c: A.maskRound(U, 1, 0, true), many: Array.from({ length: 4000 }, (_, s) => A.maskRound(U, s).sent[2][0]) };""")
    U, R = np.array(r["U"]), r["R"]
    q = np.round(U * 1000).astype(int)
    a = r["a"]
    pair = np.array(a["pair"])
    assert np.all((pair + pair.transpose(1, 0, 2)) % R == 0) and np.all(np.einsum("iij->ij", pair) == 0)
    assert np.all(np.array(a["sent"]) == (q + pair.sum(1)) % R) and np.all(np.array(a["total"]) == q.sum(0) % R)
    assert np.allclose(a["mean"], q.mean(0) / 1000, atol=1e-12) and np.all(np.abs(np.array(a["mean"]) - U.mean(0)) <= 0.0005)
    assert stats.kstest(np.array(r["many"]) / R, "uniform").pvalue > 0.01      # what one client sends looks like any number
    assert not r["b"]["ok"] and np.any(np.array(r["b"]["total"]) != q[1:].sum(0) % R)
    assert r["c"]["ok"] and np.all(np.array(r["c"]["total"]) == q[1:].sum(0) % R) and np.allclose(r["c"]["mean"], q[1:].mean(0) / 1000)
    assert js("out = [-3.217, 0, 499.999, -499.999].map(v => A.decode(A.encode(v)))") == [-3.217, 0, 499.999, -499.999]


def test_robust_averages(js):
    rng = np.random.default_rng(0)
    for n in (4, 5, 6, 7):
        U = rng.normal(size=(n, 2))
        r = js(f"const U = {json.dumps(U.tolist())}; out = ['mean', 'median'].map(k => A.aggregate(k, U)).concat([1, 2].map(c => A.aggregate('trim', U, c)))")
        assert np.allclose(r[0], U.mean(0)) and np.allclose(r[1], np.median(U, 0))
        for c in (1, 2):
            if 2 * c < n:
                assert np.allclose(r[1 + c], stats.trim_mean(U, c / n + 1e-9, axis=0)), (n, c)


def test_secure_run_equals_the_plain_mean(js):
    r = js("""const cl = A.makeC(1, 0.1), go = o => A.runC(Object.assign({ clients: cl, bad: 1, kind: 'push', rule: 'mean', seed: 1 }, o));
      out = { a: go({}).hist.map(h => h.w), b: go({ secure: true }).hist.map(h => h.w), lost: go({ secure: true, drop: 0 }).hist.map(h => h.w), rec: go({ secure: true, drop: 0, recovered: true }).hist[30].w, five: go({ drop: 0 }).hist[30].w };""")
    assert np.abs(np.array(r["a"]) - np.array(r["b"])).max() < 0.003 and np.abs(np.array(r["a"]) - np.array(r["b"])).max() > 0
    assert np.all(np.array(r["lost"]) == r["lost"][0]) and np.allclose(r["rec"], r["five"], atol=0.003)


# ---------------- what the text says ----------------
def test_text_part_a(js):
    r = js("""const D = A.makeA({ task: 'rings', alpha: 0.1, sizes: 'equal', seed: 1 }), E = A.makeA({ task: 'rings', alpha: 100, sizes: 'equal', seed: 1 }), g = (d, alg, steps, m) => A.runA(d, { alg, steps, m: m || 8, mu: 0.1, beta: 0.7 });
      const s = { avg: g(D, 'avg', 20), scaf: g(D, 'scaf', 20), prox: g(D, 'prox', 20), one: g(D, 'avg', 1), alone: g(D, 'alone', 20), iid: g(E, 'avg', 20) };
      out = { pooled: A.pooledA(D).acc, acc: Object.fromEntries(Object.entries(s).map(([k, v]) => [k, v.hist[60].acc])), first: [s.avg, s.scaf].map(v => A.firstRound(v, 0.9)), kb: [s.avg, s.scaf].map(v => v.hist[60].kb) };""")
    a = {k: round(v, 3) for k, v in r["acc"].items()}
    assert (round(r["pooled"], 3), a["avg"], a["scaf"], a["prox"], a["one"], a["iid"]) == (0.982, 0.905, 0.975, 0.882, 0.57, 0.98), (r["pooled"], a)
    assert a["alone"] < 0.5 and r["kb"][1] == 2 * r["kb"][0]


def test_text_part_b(js):
    r = js("const P = A.makeB(1), f = (alg, steps, mu) => A.quad(P.pool, A.fixedB(P, { alg, steps, mu, lr: 0.3 })) - P.pool.min; out = [f('avg', 1), f('avg', 20), f('avg', 50), f('prox', 20, 1), f('scaf', 20)]")
    assert [round(v, 3) for v in r] == [0, 0.098, 0.239, 0.012, 0], r


def test_text_part_c(js):
    d = lambda bad, kind, rule, cut=1, h=0.1: js(f"out = A.runC({{ clients: A.makeC(1, {h}), bad: {bad}, kind: '{kind}', rule: '{rule}', cut: {cut}, seed: 1 }}).hist[30].d")
    assert round(d(1, "push", "mean"), 2) == 2.06 and round(d(1, "push", "median"), 2) == 0.04
    assert d(2, "push", "trim", 1) > 3 and d(2, "push", "trim", 2) < 0.1 and d(2, "push", "median") < 0.1 and d(3, "push", "median") > 5
    assert d(0, "push", "median", h=0.6) > 3 * d(0, "push", "mean", h=0.6)      # the price of a robust rule when clients differ


# ---------------- Showdown: every method on the same clients ----------------
def test_showdown_ten_draws(js):
    """the numbers in "Things to try", from single runs, and the tally against NumPy"""
    r = js("""const o = { steps: 20, m: 8, mu: 0.1, beta: 0.7, rounds: A.ROUNDS }, L = []; for (let s = 1; s <= 10; s++) L.push(A.drawAll(A.makeA({ task: 'rings', alpha: 0.1, sizes: 'equal', seed: s }), o));
      const D = A.makeA({ task: 'rings', alpha: 0.1, sizes: 'equal', seed: 1 }), h = A.runA(D, Object.assign({ alg: 'scaf' }, o)).hist; out = { L, t: A.tally(L), one: h[h.length - 1].acc, none: String(A.tally([]).avg.mean) };""")
    v = {k: np.array([q[k] for q in r["L"]]) for k in ("avg", "prox", "scaf", "mom")}
    top = np.max(list(v.values()), axis=0)
    for k, x in v.items():
        assert abs(r["t"][k]["mean"] - x.mean()) < 1e-12 and r["t"][k]["min"] == x.min() and r["t"][k]["best"] == int((x >= top - 1e-12).sum()), k
    assert r["one"] == v["scaf"][0] and r["none"] == "NaN"
    assert round(v["scaf"].mean(), 3) == 0.975 and round(v["avg"].mean(), 3) == 0.872 and r["t"]["scaf"]["best"] == 9, r["t"]


def test_showdown_settle_gap_and_rules(js):
    for h in (0.3, 1):
        for alg, mu, steps in (("avg", 0, 20), ("prox", 1, 20), ("scaf", 0, 20), ("avg", 0, 1)):
            o = json.dumps(dict(alg=alg, mu=mu, steps=steps, lr=0.3, rounds=4000))
            gap, far = js(f"const P = A.makeB({h}), o = {o}, H = A.runB(P, o).hist; out = [A.settleGap(P, o), H[H.length - 1].gap]")
            assert gap >= 0 and abs(gap - far) < 1e-6, (h, alg, steps, gap, far)
    # the grid of Part C holds the same runs as the two-run view
    r = js("""const c = A.makeC(1, 0.1), g = A.rules(c, 'push', 1), e = r => r.hist[r.hist.length - 1].d; let bad = 0;
      A.RULE3.forEach(rule => [0, 1, 2, 3].forEach(b => { const q = A.runC({ clients: c, bad: b, kind: 'push', rule, cut: 1, seed: 1, secure: rule === 'mean' }); if (Math.abs(e(q) - e(g[rule][b])) > 1e-6) bad++; })); out = { bad, d: A.RULE3.map(k => g[k].map(e)) };""")
    assert r["bad"] == 0, r
    mean, median, trim = r["d"]
    assert mean[0] < 0.2 and mean[1] > 1 and median[2] < 0.5 and median[3] > 1 and trim[1] < 0.5 and trim[2] > 1, r["d"]


# ---------- the scenarios of the bar ----------
def scen(js, keys, seeds=(1, 2, 3, 4, 5)):
    """results[scenario][version] = one summary per random draw of clients"""
    return js("""out = {}; for (const k of %s) { const s = A.scenario(k); out[k] = {}; s.variants.forEach((v, i) => { out[k][v.key] = %s.map(q => A.scenarioResult(s, i, { sd: q, sc: q, sb: q })); }); }""" % (list(keys), list(seeds)))


def test_scenarios_are_complete(js):
    r = js("""out = A.SCENARIOS.map(s => ({ key: s.key, part: s.part, n: s.variants.length, words: s.watch.length, see: s.variants.every(v => v.see && v.name.length <= 16),
      same: s.variants.map((v, i) => { const o = A.scenarioSet(s, i); return JSON.stringify(A.scenarioKeys(s, o).map(k => o[k])); }), known: s.variants.every((v, i) => Object.keys(A.scenarioSet(s, i)).every(k => k in A.DEF[s.part])) }));""")
    assert [q["key"] for q in r] == ["mix", "steps", "cure", "few", "drift", "leash", "cheat", "many", "silent"]
    for q in r:
        assert 3 <= q["n"] <= 4 and q["see"] and q["known"] and len(set(q["same"])) == q["n"], q


def test_scenarios_alike_and_steps(js):
    r = scen(js, ["mix", "steps"])
    never = lambda v: 999 if v is None else v
    for a, b, c in zip(*(r["mix"][k] for k in ("same", "some", "very"))):
        assert a["first"] < 10 and a["acc"] > 0.97                       # more than 90% after ten rounds
        assert 20 < b["first"] < 60 and b["acc"] > 0.9                   # gets there too, in more than twenty rounds
        assert never(c["first"]) > b["first"] and c["acc"] < b["acc"] + 0.01
    assert min(q["acc"] for q in r["mix"]["very"]) < 0.7                 # some draws stay far behind
    D = js("out = [1,2,3,4,5].map(s => [0.3, 0.1].map(al => A.makeA({ task: 'rings', alpha: al, sizes: 'equal', seed: s }).clients.map(c => Math.max(...c.count) / c.n)));")
    assert all(sum(v > 0.5 for v in q[0]) >= 7 for q in D)               # most clients have one main class
    assert all(sum(v == 1 for v in q[1]) >= 2 for q in D)                # some clients see a single class
    for a, b, c in zip(*(r["steps"][k] for k in ("s1", "s5", "s20"))):
        assert a["acc"] < 0.8 and a["first"] is None and a["acc"] < b["acc"] < c["acc"]
        assert a["kb"] == b["kb"] == c["kb"]                             # the same traffic


def test_scenario_methods(js):
    r = scen(js, ["cure"])["cure"]
    pool = js("out = [1,2,3,4,5].map(s => A.pooledA(A.makeA({ task: 'rings', alpha: 0.1, sizes: 'equal', seed: s })).acc);")
    for a, p, m, s, best in zip(r["avg"], r["prox"], r["mom"], r["scaf"], pool):
        assert p["acc"] < a["acc"] < m["acc"] and a["acc"] < s["acc"]
        assert m["first"] < (a["first"] or 999) and m["kb"] == a["kb"]   # faster, for the same traffic
        assert s["acc"] > best - 0.02 and s["kb"] == pytest_approx(2 * a["kb"])


def pytest_approx(v):
    class Q(float):
        def __eq__(self, o): return abs(o - float(self)) < 1e-6
    return Q(v)


def test_scenario_few_clients(js):
    r = scen(js, ["few"])["few"]
    for a, b, c, s in zip(*(r[k] for k in ("m8", "m2", "m1", "fix"))):
        assert a["hi"] - a["lo"] < 0.12 < b["hi"] - b["lo"] + 0.12 and a["lo"] > b["lo"]
        assert abs(b["kb"] / a["kb"] - 0.25) < 1e-9 and c["acc"] < 0.8 and b["acc"] < 0.9 < s["acc"] and s["lo"] > b["lo"]
    # "Whole classes are forgotten and learned again": how often a class falls below 5% after it was above 50%
    n = js("""const go = (m, s) => { const D = A.makeA({ task: 'rings', alpha: 0.1, sizes: 'equal', seed: s }), had = [0, 0, 0]; let n = 0;
      A.runA(D, { alg: 'avg', steps: 20, m, rounds: 60 }).hist.forEach(h => [0, 1, 2].forEach(c => { let k = 0, t = 0; D.test.y.forEach((y, i) => { if (y === c) { t++; if (A.netClass(h.w, D.test.X[i]) === c) k++; } }); const a = k / t; if (a > 0.5) had[c] = 1; if (a < 0.05 && had[c]) { n++; had[c] = 0; } })); return n; };
      out = [8, 2, 1].map(m => [1, 2, 3, 4, 5].map(s => go(m, s)));""")
    assert max(n[0]) <= 1 and min(n[1]) >= 10 and min(n[2]) >= 10


def test_scenarios_of_part_b(js):
    r = scen(js, ["drift", "leash"])
    d, le = r["drift"], r["leash"]
    for i in range(5):
        g = [d[k][i]["gap"] for k in ("e1", "e5", "e20", "e50")]
        assert g[0] < 1e-6 and g == sorted(g) and g[1] < 0.03 and g[2] > 0.08
        a, s, h, c = (le[k][i] for k in ("none", "soft", "hard", "corr"))
        assert 6 < a["gap"] / s["gap"] < 10 and h["gap"] < s["gap"] / 3 and c["gap"] < 1e-4
        assert h["early"] > a["early"] and h["early"] > 10 * s["early"]   # the short leash is slow at first
    q = js("""const P = A.makeB(1); out = [1, 5, 20, 50].map(e => { const h = A.runB(P, { alg: 'avg', steps: e, lr: 0.3, rounds: 40 }).hist; return { one: h[1].gap, min: Math.min(...h.slice(2).map(v => v.gap)), d: h[40].d,
      way: h[40].ys.map((y, k) => 1 - A.dist(y, P.clients[k].opt) / A.dist(h[40].from, P.clients[k].opt)) }; });""")
    assert q[0]["one"] > 1 and q[2]["one"] < 0.1 and q[2]["min"] > 0.9 * q[2]["one"]       # 20 steps: close after one round, no closer later
    assert [v["d"] for v in q] == sorted(v["d"] for v in q)              # the path ends further from the star
    assert all(a < b for a, b in zip(q[2]["way"], q[3]["way"]))          # with 50 steps every client gets closer to its own best line than with 20


def test_scenarios_of_part_c(js):
    r = scen(js, ["cheat", "many", "silent"])
    for i in range(5):
        c, m, s = ({k: v[i]["d"] for k, v in r[q].items()} for q in ("cheat", "many", "silent"))
        assert c["none"] < 0.02 and c["mean"] > 1.5 and c["trim"] < 0.15 and c["med"] < 0.15
        assert m["b1"] < 0.2 and m["b1"] <= m["b2"] < 0.2 and m["b3"] > 5
        assert s["all"] < 0.02 and s["rec"] < 0.1 and s["lost"] > 2.5
    q = js("""const cl = A.makeC(1, 0.1), sr = (b, r) => A.runC({ clients: cl, bad: b, kind: 'push', rule: r, seed: 1 }).hist; const u = sr(3, 'median')[1].U.map(v => v[0]).sort((a, b) => a - b), h = A.runC({ clients: cl, bad: 0, kind: 'push', rule: 'mean', secure: true, seed: 1, drop: 0 }).hist;
      out = { u, moved: h.map(v => A.dist(v.w, A.C.w0)) };""")
    assert q["u"][2] < 2 and q["u"][3:] == [4, 4, 4] and max(q["moved"]) == 0        # half of the middle is false; a silent client stops everything
