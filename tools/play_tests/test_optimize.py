"""Optimizer arena (site/js/play/optimize-algo.js): update rules against an independent NumPy implementation of
the PyTorch formulas, surfaces against finite differences, and closed forms."""
import numpy as np

SURFS = ["bowl", "rosenbrock", "beale", "himmelblau", "saddle", "rastrigin", "linreg"]


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    err = np.max(np.abs(a - b) / (1 + np.abs(b)))
    assert err < tol, f"{what}: max relative difference {err:.2e} (tolerance {tol:g})"


def test_gradients_and_hessians_by_finite_differences(js):
    r = js(f"""
const pts = [[0.3, -0.7], [1.1, 0.4], [-0.6, 1.3], [0.05, 0.9]], h = 1e-5;
out = {SURFS}.map(k => {{ const S = A.surface(k, {{kappa: 7, theta: 0.4}}); return pts.map(([x, y]) => {{
  const g = S.g(x, y), H = S.h(x, y);
  const fd = [(S.f(x + h, y) - S.f(x - h, y)) / (2 * h), (S.f(x, y + h) - S.f(x, y - h)) / (2 * h)];
  const gx = [(S.g(x + h, y)[0] - S.g(x - h, y)[0]) / (2 * h), (S.g(x, y + h)[0] - S.g(x, y - h)[0]) / (2 * h)];
  const gy = [(S.g(x + h, y)[1] - S.g(x - h, y)[1]) / (2 * h), (S.g(x, y + h)[1] - S.g(x, y - h)[1]) / (2 * h)];
  return {{ g, fd, H, fdH: [gx, gy] }}; }}); }});""")
    for k, rows in zip(SURFS, r):
        for p in rows:
            close(p["g"], p["fd"], 1e-6, f"{k} gradient")
            close(p["H"], p["fdH"], 1e-5, f"{k} Hessian")


def test_minima_have_zero_gradient(js):
    r = js("out = Object.keys(A.SURF).map(k => { const S = A.surface(k, {kappa: 10}); return S.minima.map(m => S.g(m[0], m[1])); });")
    for k, gs in zip(SURFS, r):
        for g in gs:
            assert np.max(np.abs(g)) < 1e-4, f"{k}: gradient {g} at a listed minimum"


def numpy_run(opt, f_grad, x0, n, lr, hp):
    """Independent implementation of torch.optim update rules (SGD+momentum/nesterov, Adagrad, RMSprop, Adam)."""
    x = np.array(x0, float); m = np.zeros(2); v = np.zeros(2); s = np.zeros(2); out = [x.copy()]
    for t in range(1, n + 1):
        g = np.array(f_grad(*x))
        if opt == "gd":
            x = x - lr * g
        elif opt in ("momentum", "nesterov"):
            m = g.copy() if t == 1 else hp["mu"] * m + g
            x = x - lr * ((g + hp["mu"] * m) if opt == "nesterov" else m)
        elif opt == "adagrad":
            s = s + g * g; x = x - lr * g / (np.sqrt(s) + 1e-8)
        elif opt == "rmsprop":
            s = hp["rho"] * s + (1 - hp["rho"]) * g * g; x = x - lr * g / (np.sqrt(s) + 1e-8)
        elif opt == "adam":
            m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
            mh = m / (1 - 0.9 ** t); vh = v / (1 - 0.999 ** t)
            x = x - lr * mh / (np.sqrt(vh) + 1e-8)
        out.append(x.copy())
    return np.array(out)


def himmel_grad(x, y):
    return [4 * x * (x * x + y - 11) + 2 * (x + y * y - 7), 2 * (x * x + y - 11) + 4 * y * (x + y * y - 7)]


def test_update_rules_match_numpy_reference(js):
    hp = {"mu": 0.9, "rho": 0.9}
    for opt, lr in [("gd", 0.01), ("momentum", 0.003), ("nesterov", 0.003), ("adagrad", 0.5), ("rmsprop", 0.05), ("adam", 0.1)]:
        r = js(f"const S = A.surface('himmelblau'); out = A.run(S, '{opt}', [-0.3, -0.9], 60, {{lr: {lr}}}).map(p => p.x);")
        ref = numpy_run(opt, himmel_grad, [-0.3, -0.9], 60, lr, hp)
        close(r, ref, 1e-9, opt)


def test_adam_first_step_is_bias_corrected(js):
    # with a constant gradient g, the bias-corrected moments equal g and g² from step 1, so the step is lr·g/(|g|+eps)
    r = js("""const st = {}, info = A.step('adam', [0, 0], [0.3, -2], st, {b1: 0.9, b2: 0.999, eps: 1e-8}, 0.1);
const st2 = {}; A.step('adam', [0, 0], [0.3, -2], st2, {b1: 0.9, b2: 0.999, eps: 1e-8}, 0.1); const i2 = A.step('adam', [0, 0], [0.3, -2], st2, {b1: 0.9, b2: 0.999, eps: 1e-8}, 0.1);
out = {mh: info.mh, vh: info.vh, d: info.d, mh2: i2.mh, vh2: i2.vh};""")
    close(r["mh"], [0.3, -2], 1e-12, "m-hat at t=1"); close(r["vh"], [0.09, 4], 1e-12, "v-hat at t=1")
    close(r["mh2"], [0.3, -2], 1e-12, "m-hat at t=2"); close(r["vh2"], [0.09, 4], 1e-12, "v-hat at t=2")
    close(r["d"], [-0.1 * 0.3 / (0.3 + 1e-8), 0.1 * 2 / (2 + 1e-8)], 1e-12, "first Adam step")


def test_gradient_descent_on_quadratic_closed_form(js):
    # on f = ½ xᵀHx, gradient descent gives x_k = (I − ηH)^k x_0; Newton reaches the minimum in one step
    r = js("""const S = A.surface('bowl', {kappa: 9, theta: 0.3}); const H = S.h();
out = {H, gd: A.run(S, 'gd', [-2, 1], 25, {lr: 0.2}).map(p => p.x), nt: A.run(S, 'newton', [-2, 1], 1, {lr: 1, hp: {damp: 0}}).map(p => p.x)};""")
    H = np.array(r["H"]); x0 = np.array([-2, 1.0]); P = np.eye(2) - 0.2 * H
    ref = [np.linalg.matrix_power(P, k) @ x0 for k in range(26)]
    close(r["gd"], ref, 1e-10, "gradient descent iterates")
    close(r["nt"][1], [0, 0], 1e-10, "one Newton step")
    ev = np.linalg.eigvalsh(H); assert abs(ev.max() / ev.min() - 9) < 1e-9, f"condition number {ev.max() / ev.min()}"


def test_minibatch_gradient_is_unbiased(js):
    # the full-batch gradient equals the mean of the per-point gradients, and the minimum solves the normal equations
    r = js("""const S = A.surface('linreg'), w = 0.4, b = -0.2;
const per = A.REG.X.map((_, i) => A.regGrad(A.regMoments([i]), w, b));
out = {full: S.g(w, b), mean: [0, 1].map(j => per.reduce((s, g) => s + g[j], 0) / per.length), X: A.REG.X, Y: A.REG.Y, min: S.minima[0]};""")
    close(r["full"], r["mean"], 1e-12, "full gradient vs mean of per-point gradients")
    X = np.c_[r["X"], np.ones(len(r["X"]))]; beta = np.linalg.lstsq(X, r["Y"], rcond=None)[0]
    close(r["min"], beta, 1e-10, "least-squares minimum")


def test_damped_newton_goes_downhill_at_a_saddle(js):
    r = js("""const S = A.surface('saddle'); const p = A.run(S, 'newton', [0.5, 0.05], 1, {}); out = {f0: p[0].f, f1: p[1].f, lam: p[1].info.lam};""")
    assert r["f1"] < r["f0"], f"damped Newton step should decrease f: {r['f0']} -> {r['f1']}"
    assert r["lam"] > 0.9, f"damping should exceed the negative curvature, got {r['lam']}"


# ---------- the modes: inside one update (block diagram, "adds up" view) and the race winner ----------

ANAT_CASES = [  # (surface, optimizer, options as JS, steps k to check)
    ("himmelblau", "gd", "{noise: 2, seed: 3}", [1, 7]),
    ("himmelblau", "momentum", "{noise: 2, seed: 3}", [1, 2, 9, 40]),
    ("himmelblau", "nesterov", "{noise: 2, seed: 3}", [1, 2, 9, 40]),
    ("rosenbrock", "adagrad", "{noise: 5, seed: 4}", [1, 3, 25]),
    ("rosenbrock", "rmsprop", "{hp: {rho: 0.8}, noise: 5, seed: 4}", [1, 3, 25]),
    ("linreg", "adam", "{batch: 4, seed: 7, hp: {b1: 0.85, b2: 0.99}}", [1, 2, 13, 60]),
    ("saddle", "newton", "{}", [1, 2, 5]),
    ("beale", "newton", "{}", [1, 3]),
]


def numpy_anatomy(opt, gs, k, lr, hp, H=None, lam=None):
    """Recompute update k from the gradient sequence gs[1..k] alone (gs[0] unused): buffers, direction u, rate r, step d."""
    eps = 1e-8; out = {}
    G = np.array(gs[1:k + 1], float); g = G[-1]; ages = np.arange(k - 1, -1, -1)  # age k − j of g_j
    if opt == "gd":
        out.update(u=g, r=[lr, lr])
    elif opt in ("momentum", "nesterov"):
        v = (hp["mu"] ** ages)[:, None] * G; v = v.sum(0)
        out.update(v=v, u=(g + hp["mu"] * v) if opt == "nesterov" else v, r=[lr, lr])
    elif opt in ("adagrad", "rmsprop"):
        w = np.ones(k) if opt == "adagrad" else (1 - hp["rho"]) * hp["rho"] ** ages
        s = (w[:, None] * G * G).sum(0)
        out.update(s=s, u=g, r=lr / (np.sqrt(s) + eps))
    elif opt == "adam":
        b1, b2 = hp["b1"], hp["b2"]
        m = ((1 - b1) * b1 ** ages)[:, None] * G; m = m.sum(0); v = ((1 - b2) * b2 ** ages)[:, None] * G * G; v = v.sum(0)
        mh, vh = m / (1 - b1 ** k), v / (1 - b2 ** k)
        out.update(m=m, v=v, mh=mh, vh=vh, u=mh, r=lr / (np.sqrt(vh) + eps))
    elif opt == "newton":
        Hd = np.array(H) + lam * np.eye(2)
        out.update(u=np.linalg.solve(Hd, g), r=[lr, lr])
    out["d"] = -np.asarray(out["r"]) * np.asarray(out["u"])
    return out


def test_update_anatomy_matches_numpy(js):
    # every number in the block diagram (buffers, direction, rate, step) recomputed from the path's own gradients
    for surf, opt, o, ks in ANAT_CASES:
        r = js(f"""const S = A.surface('{surf}'); const p = A.run(S, '{opt}', S.start, {max(ks)}, {o});
out = {{gs: p.map(q => q.info ? q.info.g : null), an: {ks}.map(k => A.anatomy('{opt}', p, k))}};""")
        for k, a in zip(ks, r["an"]):
            ref = numpy_anatomy(opt, r["gs"], k, a["lr"], a["hp"], a.get("H"), a.get("lam"))
            for name, val in ref.items():
                close(a[name], val, 1e-9, f"{surf}/{opt} update {k}: {name}")
            close(np.add(a["th0"], a["d"]), a["th1"], 1e-12, f"{surf}/{opt} update {k}: theta before + step = theta after")
            close(a["g"], r["gs"][k], 1e-15, f"{surf}/{opt} update {k}: gradient")


def test_update_parts_add_up(js):
    # the "adds up" view: the parts (one per past gradient, or per eigenvector for Newton) sum to the step,
    # or to AdaGrad's / RMSProp's scale s; each part is recomputed independently
    for surf, opt, o, ks in ANAT_CASES:
        r = js(f"""const S = A.surface('{surf}'); const p = A.run(S, '{opt}', S.start, {max(ks)}, {o});
out = {{gs: p.map(q => q.info ? q.info.g : null), an: {ks}.map(k => A.anatomy('{opt}', p, k))}};""")
        for k, a in zip(ks, r["an"]):
            P = a["parts"]; C = np.array([t["c"] for t in P["terms"]])
            close(C.sum(0), P["total"], 1e-9, f"{surf}/{opt} update {k}: parts add up to the total")
            close(P["total"], a["s"] if opt in ("adagrad", "rmsprop") else a["d"], 1e-12, f"{surf}/{opt} update {k}: total")
            lr, hp = a["lr"], a["hp"]
            if opt == "newton":
                H = np.array(a["H"]); ev, E = np.linalg.eigh(H)
                ref = sum(-lr * (E[:, i] @ a["g"]) / (ev[i] + a["lam"]) * E[:, i] for i in range(2))
                close(ref, a["d"], 1e-9, f"{surf}/newton update {k}: eigen decomposition")
                for t in P["terms"]:  # each part lies along an eigenvector: H c = λ c
                    c = np.array(t["c"]); close(H @ c, t["ev"] * c, 1e-8, f"{surf}/newton update {k}: part along an eigenvector")
                close((H + a["lam"] * np.eye(2)) @ a["u"], a["g"], 1e-10, f"{surf}/newton update {k}: (H + lambda I) u = g")
                continue
            for t in P["terms"]:
                j, gj, age = t["j"], np.array(r["gs"][t["j"]]), k - t["j"]
                if opt == "gd": ref = -lr * gj
                elif opt == "momentum": ref = -lr * hp["mu"] ** age * gj
                elif opt == "nesterov": ref = -lr * ((1 + hp["mu"]) if j == k else hp["mu"] ** (age + 1)) * gj
                elif opt == "adagrad": ref = gj * gj
                elif opt == "rmsprop": ref = (1 - hp["rho"]) * hp["rho"] ** age * gj * gj
                elif opt == "adam": ref = -np.array(a["r"]) * (1 - hp["b1"]) * hp["b1"] ** age / (1 - hp["b1"] ** k) * gj
                close(t["c"], ref, 1e-9, f"{surf}/{opt} update {k}: part from step {j}")
            if opt == "adam":
                w = sum(t["w"] for t in P["terms"])
                assert abs(w - 1) < 1e-12, f"Adam's weights on past gradients add up to {w}, not 1"


def test_race_winner_matches_numpy(js):
    # Guess the winner: the first optimizer within 1e-3 of the lowest loss wins (diverged last; nobody there: lowest loss)
    cases = [("bowl", 60, "{}"), ("rosenbrock", 400, "{}"), ("rastrigin", 200, "{}"), ("himmelblau", 80, "{lrs: {gd: 0.05}}"), ("beale", 150, "{}")]
    for surf, n, extra in cases:
        r = js(f"""const S = A.surface('{surf}'), X = {extra}, keys = Object.keys(A.OPT), paths = {{}};
keys.forEach(k => {{ paths[k] = A.run(S, k, S.start, {n}, {{lr: (X.lrs || {{}})[k] || S.lrs[k]}}); }});
const fmin = Math.min(...S.minima.map(m => S.f(m[0], m[1])));
out = {{fmin, f: Object.fromEntries(keys.map(k => [k, paths[k].map(q => q.f)])), div: Object.fromEntries(keys.map(k => [k, paths[k].diverged || 0])),
  race: A.rank(paths, fmin, {n}, {{by: 'race'}}), loss: A.rank(paths, fmin, {n}, {{by: 'loss'}})}};""")
        fmin, score = r["fmin"], {}
        for k, fs in r["f"].items():
            fs = np.array([float(v) for v in fs]); last = fs[min(n, len(fs) - 1)]
            div = bool(r["div"][k]) and n >= r["div"][k]
            hits = np.nonzero(fs[: n + 1] - fmin < 1e-3)[0]
            score[k] = (1 if div else 0, hits[0] if len(hits) else 1e9, last if np.isfinite(last) else 1e300)
        best = min(score.values())
        want = sorted(k for k, s in score.items() if s[0] == 0 and s[1] == best[1] and (best[1] < 1e9 or abs(s[2] - best[2]) <= 1e-12 * (1 + abs(best[2]))))
        if best[0] == 1: want = []
        assert sorted(r["race"]["winners"]) == want, f"{surf}: winners {r['race']['winners']} vs NumPy {want}"
        order = [row["k"] for row in r["race"]["rows"]]
        assert [score[k] for k in order] == sorted(score[k] for k in order), f"{surf}: race order {order}"
        lo = [row["f"] for row in r["loss"]["rows"]]
        lo = [float(v) if np.isfinite(float(v)) else 1e300 for v in lo]
        assert lo == sorted(lo), f"{surf}: leaderboard not sorted by loss"


def test_shown_rows_and_card_numbers(js):
    # the seven rows of the "adds up" view (five recent parts, the older ones together, the total) and the extra
    # numbers in the Inspector cards: bias-correction factors, damped Hessian, plain gradient step, effective rates
    for surf, opt, o, ks in ANAT_CASES:
        r = js(f"""const S = A.surface('{surf}'); const p = A.run(S, '{opt}', S.start, {max(ks)}, {o});
out = {ks}.map(k => A.anatomy('{opt}', p, k));""")
        for k, a in zip(ks, r):
            P, rows = a["parts"], a["rows"]
            assert len(rows) == 7 and rows[-1]["kind"] == "total", f"{surf}/{opt} update {k}: seven rows ending in the total"
            parts = [x for x in rows[:-1] if x["c"] is not None]
            close(np.sum([x["c"] for x in parts], 0), P["total"], 1e-9, f"{surf}/{opt} update {k}: the rows add up to the total")
            close(rows[-1]["sum"], P["total"], 1e-9, f"{surf}/{opt} update {k}: 'sum of the rows'")
            terms = P["terms"]
            if P["kind"] != "eigen" and len(terms) > 5:
                old = rows[5]; rest = terms[5:]
                close(old["c"], np.sum([t["c"] for t in rest], 0), 1e-12, f"{surf}/{opt} update {k}: older row")
                assert old["n"] == len(rest) == k - 5 and old["j0"] == k - 5 and old["j1"] == 1, f"{surf}/{opt} update {k}: older row covers steps 1 to k-5"
                close(old["w"], sum(t["w"] for t in rest), 1e-12, f"{surf}/{opt} update {k}: older weights")
                hp = a["hp"]; ages = np.arange(5, k)
                ref_w = {"momentum": hp.get("mu", 0) ** ages, "nesterov": hp.get("mu", 0) ** (ages + 1), "adagrad": np.ones(len(ages)),
                         "rmsprop": (1 - hp.get("rho", 0)) * hp.get("rho", 0) ** ages, "adam": (1 - hp.get("b1", 0)) * hp.get("b1", 0) ** ages / (1 - hp.get("b1", 0) ** k)}
                if opt in ref_w: close(old["w"], ref_w[opt].sum(), 1e-10, f"{surf}/{opt} update {k}: older weights vs NumPy")
            for i, x in enumerate(rows[:min(5, len(terms))]):
                close(x["c"], terms[i]["c"], 0 + 1e-15, f"{surf}/{opt} update {k}: row {i}")
            g, d, lr = np.array(a["g"]), np.array(a["d"]), a["lr"]
            close(a["gdStep"], -lr * g, 1e-14, f"{surf}/{opt} update {k}: plain gradient step")
            close([e if e is not None else 0 for e in a["eff"]], [-d[i] / g[i] if abs(g[i]) > 1e-12 else 0 for i in range(2)], 1e-12, f"{surf}/{opt} update {k}: effective rate")
            close(a["len"], np.linalg.norm(d), 1e-14, "step length"); close(a["gnorm"], np.linalg.norm(g), 1e-14, "gradient length")
            close(a["df"], a["f1"] - a["f0"], 1e-14, "loss change")
            if opt == "adam":
                close([a["c1"], a["c2"]], [1 - a["hp"]["b1"] ** k, 1 - a["hp"]["b2"] ** k], 1e-14, f"{surf}/adam update {k}: bias-correction factors")
            if opt == "newton":
                Hd = np.array(a["H"]) + a["lam"] * np.eye(2)
                close(a["Hd"], Hd, 1e-14, f"{surf}/newton update {k}: H + lambda I")
                close(a["minEig"], np.linalg.eigvalsh(Hd).min(), 1e-9, f"{surf}/newton update {k}: smallest eigenvalue of H + lambda I")
                assert a["minEig"] > 0, f"{surf}/newton update {k}: H + lambda I must be positive definite"


# ---------- the scenarios ----------
def scenario_runs(js, key, seeds=(7,), extra=""):
    """Every version of a scenario for each seed: path, losses above the lowest, first step within 0.001, average of the second half."""
    r = js(f"""const s = A.scenario({key!r}); out = {list(seeds)}.map(sd => s.variants.map((v, i) => {{ const R = A.fromLink(Object.assign({{}}, A.scenarioSet(s, i), {{sd}}{extra}));
  return {{ k: R.k, lr: R.lr, q: R.q, x: R.path.map(p => p.x), gap: R.path.map(p => p.f - R.low), hit: R.hit, avg: R.avg, last: R.last, div: !!R.path.diverged, line: A.scnResult(s, R) }}; }}));""")
    return r if len(seeds) > 1 else r[0]


GRADS = {
    "bowl": lambda q: (lambda Q: (lambda x, y: Q @ np.array([x, y])))(bowl_matrix(q["kappa"], q["theta"])),
    "saddle": lambda q: (lambda x, y: [x, y ** 3 - y]),
    "rosenbrock": lambda q: (lambda x, y: [-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)]),
    "rastrigin": lambda q: (lambda x, y: [2 * x + 20 * np.pi * np.sin(2 * np.pi * x), 2 * y + 20 * np.pi * np.sin(2 * np.pi * y)]),
    "beale": lambda q: (lambda x, y: [sum(2 * (c - x + x * y ** p) * (y ** p - 1) for p, c in ((1, 1.5), (2, 2.25), (3, 2.625))),
                                      sum(2 * (c - x + x * y ** p) * p * x * y ** (p - 1) for p, c in ((1, 1.5), (2, 2.25), (3, 2.625)))]),
}


def bowl_matrix(kappa, theta):
    c, s = np.cos(theta), np.sin(theta); R = np.array([[c, -s], [s, c]])
    return R @ np.diag([1 / np.sqrt(kappa), np.sqrt(kappa)]) @ R.T


def test_scenario_settings(js):
    r = js("""out = A.SCENARIOS.map(s => ({ k: s.key, v: s.variants.map((v, i) => { const o = A.scenarioSet(s, i), R = A.fromLink(o), full = A.full(o);
  const lines = R.path.map((_, t) => A.scnResult(s, R, t)).concat(A.scnResult(s, R)); return { key: v.key, see: v.see, id: JSON.stringify(full), at: A.matchVersion(s, o, i), any: A.matchVersion(s, o, -1), other: A.matchVersion(s, Object.assign({}, o, { x0: 0.123 }), i), gone: A.matchVersion(s, Object.assign({}, o, { s: 'himmelblau' }), i), long: Math.max(...lines.map(l => l.length)), surf: o.s, on: o.on, x0: o.x0, y0: o.y0, n: o.n }; }) }));""")
    assert 5 <= len(r) <= 12
    for s in r:
        assert 2 <= len(s["v"]) <= 4 and len({v["id"] for v in s["v"]}) == len(s["v"]), f"{s['k']}: two versions are the same"
        for i, v in enumerate(s["v"]):
            assert v["at"] == v["any"] == i and v["other"] == -1 and v["gone"] is None, f"{s['k']}/{v['key']}: {v}"
            assert v["long"] <= 17, f"{s['k']}/{v['key']}: a result line of {v['long']} characters"
            assert all(v[k] is not None for k in ("surf", "on", "x0", "y0", "n")), f"{s['k']}/{v['key']}: a setting is left to the lab"


def test_scenario_paths_match_numpy(js):
    seen = 0
    for key in ["rate", "valley", "ball", "saddle", "uneven", "turned", "dips", "newton", "curved"]:
        for v in scenario_runs(js, key):
            q = v["q"]
            if v["k"] == "newton" or q["noise"]:
                continue
            n = min(len(v["x"]) - 1, 1000)
            ref = numpy_run(v["k"], GRADS[q["s"]](q), v["x"][0], n, v["lr"], {"mu": q["mu"] or 0, "rho": q["rho"] or 0.9})
            # a run that flies off grows a rounding error too: compare it while it is small
            m = next((i for i, x in enumerate(ref) if np.max(np.abs(x)) > 1e3), n + 1)
            close(v["x"][:m], ref[:m], 1e-6, f"{key}: {v['k']}"); seen += 1
    assert seen >= 24, seen


def test_scenario_step_size(js):
    small, good, large = scenario_runs(js, "rate")
    assert small["hit"] < 0 and good["hit"] == 53 and large["div"] and max(large["gap"]) > 1e3
    lam = np.linalg.eigvalsh(bowl_matrix(40, 0.5))[1]
    assert abs(2 / lam - 0.316) < 5e-4 and 0.3 < 2 / lam < 0.34, "the edge 2/lambda"
    # the chart of the lesson: more rate, fewer steps, until just before the edge
    r = js("""const S = A.surface('bowl', { kappa: 40, theta: 0.5 }); out = [0.03, 0.05, 0.1, 0.15, 0.2, 0.25, 0.285, 0.3, 0.305, 0.31, 0.313, 0.317].map(lr => A.run(S, 'gd', [-1.9, 0.5], 3000, { lr }).findIndex(p => p.f < 1e-3));""")
    assert all(a > b for a, b in zip(r[:7], r[1:8])) and r[7] < r[8] < r[9] < r[10] and r[11] == -1, r


def test_scenario_valleys_and_ball(js):
    a, b, c = scenario_runs(js, "valley")
    assert 0 < a["hit"] < b["hit"] < c["hit"] == 53
    x = np.array(a["x"][:12]); assert np.max(np.abs(x[:, 0] * x[0, 1] - x[:, 1] * x[0, 0])) < 1e-12, "kappa = 1: a straight line"
    none, good, heavy = scenario_runs(js, "ball")
    assert none["hit"] < 0 and good["hit"] == 52 and heavy["hit"] < 0
    assert max(heavy["gap"][250:]) > 0.1 and max(good["gap"][250:]) < 1e-3, "0.99 is still swinging, 0.9 has settled"
    x = js("const S = A.surface('bowl', { kappa: 40, theta: 0.5 }), R = A.fromLink(A.scenarioSet(A.scenario('ball'), 0)), G = A.run(S, 'gd', [-1.9, 0.5], 300, { lr: 0.03 }); out = [R.path[300].x, G[300].x];")
    close(x[0], x[1], 1e-12, "mu = 0 is plain gradient descent")


def test_scenario_saddle(js):
    down, up = 0, 0
    for gd, mom, noisy in scenario_runs(js, "saddle", range(1, 31)):
        for v in (gd, mom):
            assert v["hit"] < 0 and all(x[1] == 0 for x in v["x"]) and abs(v["gap"][-1] - 0.25) < 1e-3, "it stays on the ridge and ends at the pass"
        assert max(x[0] for x in mom["x"]) > 0.3, "momentum swings past the pass"
        assert 0 < noisy["hit"] < 150, "noise pushes it off the ridge"
        up += noisy["x"][-1][1] > 0.8; down += noisy["x"][-1][1] < -0.8
    assert up + down == 30 and up >= 5 and down >= 5, f"to one lowest point or the other: {up}, {down}"
    # all seven methods, started exactly on the ridge, end at the pass; beside it, damped Newton is quick
    r = js("const S = A.surface('saddle', {}), go = (k, y) => A.run(S, k, [-1.8, y], 150, { lr: S.lrs[k] }); out = [Object.keys(S.lrs).map(k => { const p = go(k, 0); return [Math.max(...p.map(q => Math.abs(q.x[1]))), Math.hypot(...p[150].x)]; }), go('newton', 0.002).findIndex(q => q.f + 0.25 < 1e-3)];")
    assert len(r[0]) == 7 and all(y == 0 and d < 0.01 for y, d in r[0]) and r[1] == 7, r
    # beside the ridge the distance grows by 1.1 in every step
    r = js("const S = A.surface('saddle', {}); out = [0.002, 0.0001, 0.1].map(y => { const p = A.run(S, 'gd', [-1.8, y], 300, { lr: 0.1 }); return [p.slice(0, 20).map(q => q.x[1]), p.findIndex(q => q.f + 0.25 < 1e-3), p.findIndex(q => q.x[1] >= 0.1)]; });")
    y = np.array(r[0][0]); assert np.max(np.abs(y[1:] / y[:-1] - 1.1)) < 1e-4
    assert r[0][1] == 78 and abs(r[0][2] - np.log(50) / np.log(1.1)) < 2 and r[2][1] < r[0][1] < r[1][1]


def test_scenario_batches(js):
    for full, eight, one in scenario_runs(js, "batch", range(1, 31)):
        assert full["avg"] < 1e-4 and 0.003 < eight["avg"] < 0.02 and 0.03 < one["avg"] < 0.2
        assert full["avg"] < eight["avg"] < one["avg"] / 2, "smaller batches end higher, for every draw"


def test_scenario_rates_per_direction(js):
    gd, ada, rms = scenario_runs(js, "uneven")
    assert ada["hit"] < rms["hit"] < gd["hit"]
    assert max(rms["gap"][70:]) > 0.01 and max(gd["gap"][70:]) < 1e-3 and max(ada["gap"][20:]) < 1e-3, "RMSProp keeps jittering"
    y = np.array(gd["x"][:20])[:, 1]; assert np.all(y[1:] * y[:-1] < 0), "plain descent zig-zags along y"
    along, slanted, plain = scenario_runs(js, "turned")
    assert along["hit"] == 8 and slanted["hit"] > 10 * along["hit"] and along["hit"] < plain["hit"] < slanted["hit"]
    r = js("""out = [...Array(19)].map((_, i) => { const S = A.surface('bowl', { kappa: 40, theta: i * Math.PI / 36 }); return ['adagrad', 'gd', 'rmsprop'].map(k => A.run(S, k, [-2.4, 1.2], 300, { lr: S.lrs[k] }).findIndex(p => p.f < 1e-3)); });""")
    a, g = np.array(r)[:, 0], np.array(r)[:, 1]
    assert min(a.min(), g.min()) > 0 and max(a[0], a[-1]) < 15 and a[7:13].min() > 3 * a[-1] and 7 <= a.argmax() <= 12, a
    assert g.max() - g.min() < 20, "plain descent hardly notices the angle"
    # turn the valley and the start together: these methods take the same path, only turned; AdaGrad does not
    r = js("""const t = 0.5, c = Math.cos(t), s = Math.sin(t), turn = x => [c * x[0] - s * x[1], s * x[0] + c * x[1]], V = [-2.4, 1.2], S0 = A.surface('bowl', { kappa: 40, theta: 0 }), S1 = A.surface('bowl', { kappa: 40, theta: t });
out = ['gd', 'momentum', 'newton', 'adagrad'].map(k => { const a = A.run(S0, k, V, 60, { lr: S0.lrs[k] }), b = A.run(S1, k, turn(V), 60, { lr: S0.lrs[k] }); return Math.max(...a.map((p, i) => { const q = turn(p.x); return Math.hypot(q[0] - b[i].x[0], q[1] - b[i].x[1]); })); });""")
    assert max(r[:3]) < 1e-9 and r[3] > 0.1, r


def test_scenario_dips(js):
    runs = scenario_runs(js, "dips"); g = GRADS["rastrigin"]({})
    for v, want in zip(runs, ["0.00", "1.99", "4.97", "31.84"]):
        assert v["line"] == f"loss {want}" and np.hypot(*g(*v["x"][-1])) < 1e-3, "it stands still at the bottom of a dip"
    for k in ("momentum", "adam"):   # with the rates the lab suggests, 1000 steps
        ends = js(f"const S = A.surface('rastrigin', {{}}); out = A.scenario('dips').variants.map((_, i) => {{ const o = A.scenarioSet(A.scenario('dips'), i); return A.run(S, '{k}', [o.x0, o.y0], 1000, {{ lr: S.lrs['{k}'] }}).pop().x; }});")
        for e, v in zip(ends, runs):
            assert np.hypot(e[0] - v["x"][-1][0], e[1] - v["x"][-1][1]) < 0.3, f"{k} ends in another dip"
    # the share of starts that reach the lowest dip: NumPy on the grid of the lesson
    c = -5.12 + 10.24 * (np.arange(60) + 0.5) / 60; X = np.array(np.meshgrid(c, c)).reshape(2, -1)
    for _ in range(40):
        X = X - 0.002 * (2 * X + 20 * np.pi * np.sin(2 * np.pi * X))
    share = np.mean(np.hypot(*X) < 0.05)
    mine = js("const S = A.surface('rastrigin', {}); let n = 0; for (let j = 0; j < 60; j++) for (let i = 0; i < 60; i++) n += A.run(S, 'gd', [-5.12 + 10.24 * (i + 0.5) / 60, -5.12 + 10.24 * (j + 0.5) / 60], 40, { lr: 0.002 }).pop().f < 1e-3; out = n / 3600;")
    assert abs(share - mine) < 1e-12 and round(100 * share) == 1


def test_scenario_newton_and_curved(js):
    gdv, nv, gdp, np_ = scenario_runs(js, "newton")
    assert nv["hit"] == 1 and gdv["hit"] == 53 and gdp["hit"] < 0 and gdp["gap"][-1] > 5 and 1 < np_["hit"] < 10
    gd, mom, rms, adam = scenario_runs(js, "curved")
    assert [v["hit"] >= 0 for v in (gd, mom, rms, adam)] == [False, False, False, True] and adam["hit"] == 927
    floor = lambda v: max(i for i, x in enumerate(v["x"]) if abs(x[1] - x[0] ** 2) > 0.1) + 1   # from here on it stays on the floor
    assert max(floor(v) for v in (gd, mom, rms, adam)) < 50, "all four find the floor within 50 of the 1000 steps"
    assert gd["gap"][-1] > 3 and gd["gap"][-1] > 20 * rms["gap"][-1] > 20 * mom["gap"][-1]


# ---------- learning-rate schedules ----------
def rate(kind, eta, t, T):
    """The formulas of notes 7.7, written again in NumPy: t updates done of a plan of T; cosine ends at 1% of eta."""
    t = np.minimum(np.asarray(t, float), T); half = lambda p: 0.01 * eta + 0.5 * (eta - 0.01 * eta) * (1 + np.cos(np.pi * np.clip(p, 0, 1)))
    if kind == "none": return eta + 0 * t
    if kind == "step": return eta * 0.5 ** np.minimum(5, np.floor(t / (T / 5) + 1e-9))
    if kind == "exp": return eta * np.exp(-np.log(100) / T * t)
    if kind == "cosine": return half(t / T)
    up = int(np.floor((0.1 if kind == "warmcos" else 0.3) * T + 0.5))
    rise = eta * (t + 1) / up if kind == "warmcos" else eta * 0.1 + 0.9 * eta * (1 - np.cos(np.pi * t / up)) / 2
    return np.where(t < up, rise, half((t - up) / (T - up)))


def test_schedule_formulas(js):
    kinds = js("out = Object.keys(A.SCHEDS);")
    assert kinds == ["none", "step", "exp", "cosine", "warmcos", "onecycle"]
    for T in (10, 150, 500):
        ts = list(range(0, 2 * T))
        r = js(f"out = {kinds}.map(k => {ts}.map(t => A.lrAt(k, 0.32, t, {T})));")
        for k, v in zip(kinds, r):
            close(v, rate(k, 0.32, ts, T), 1e-14, f"{k}, a plan of {T} steps")
            assert max(v) <= 0.32 + 1e-15 and min(v) > 0 and np.ptp(v[T:]) < 1e-15, f"{k}: after the plan the rate stays where it ended"
    r = js("out = ['step', 'exp', 'cosine', 'warmcos', 'onecycle'].map(k => A.lrAt(k, 1, 150, 150));")
    close(r, [1 / 32, 0.01, 0.01, 0.01, 0.01], 1e-14, "the last value, as a share of the rate")


def test_schedule_same_as_neural_lab(js):
    import pathlib, subprocess, json
    root = pathlib.Path(__file__).resolve().parents[2] / "site/js/play"
    code = f"""globalThis.window = globalThis; const M = require({json.dumps(str(root / 'pgmath.js'))}); globalThis.PGM = M; const load = f => {{ const A = require(f); return typeof A === 'function' ? A(M) : A; }};
const O = load({json.dumps(str(root / 'optimize-algo.js'))}), N = load({json.dumps(str(root / 'neural-algo.js'))}); let d = 0;
Object.keys(N.SCHEDS).forEach(k => {{ if (O.SCHEDS[k] !== N.SCHEDS[k]) d = 1; [7, 60, 150].forEach(T => {{ for (let t = 0; t < 2 * T; t++) d = Math.max(d, Math.abs(O.lrAt(k, 0.3, t, T) - N.lrAt(k, 0.3, t, T))); }}); }}); console.log(d);"""
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True); assert r.returncode == 0, r.stderr
    assert float(r.stdout) == 0, "the same names and the same rates in both labs"


def test_schedule_in_the_run(js):
    for opt in ("gd", "momentum", "nesterov", "adagrad", "rmsprop", "adam"):
        for kind in ("step", "exp", "cosine", "warmcos", "onecycle"):
            r = js(f"const S = A.surface('himmelblau', {{}}), p = A.run(S, '{opt}', [0.5, 1], 60, {{ lr: 0.01, sched: '{kind}', plan: 40 }}); out = {{ x: p.map(q => q.x), lr: p.slice(1).map(q => q.info.lr), eta: p[1].info.lr0, an: A.anatomy('{opt}', p, 30).lr }};")
            lr = rate(kind, 0.01, np.arange(60), 40); close(r["lr"], lr, 1e-15, f"{opt}/{kind}: the rate of every step"); assert r["eta"] == 0.01 and abs(r["an"] - lr[29]) < 1e-15
            # the optimizer is unchanged: NumPy with eta_t in place of eta
            x = np.array([0.5, 1.0]); m = np.zeros(2); v = np.zeros(2); out = [x.copy()]
            for t in range(1, 61):
                g = np.array(himmel_grad(*x)); e = lr[t - 1]
                if opt == "gd": x = x - e * g
                elif opt in ("momentum", "nesterov"): m = g if t == 1 else 0.9 * m + g; x = x - e * (g + 0.9 * m if opt == "nesterov" else m)
                elif opt == "adagrad": v = v + g * g; x = x - e * g / (np.sqrt(v) + 1e-8)
                elif opt == "rmsprop": v = 0.9 * v + 0.1 * g * g; x = x - e * g / (np.sqrt(v) + 1e-8)
                else: m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g; x = x - e * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
                out.append(x.copy())
            close(r["x"], out, 1e-7, f"{opt}/{kind}: the path")
    # left out, constant, and a constant plan of any length are the same run, bit for bit
    r = js("const S = A.surface('linreg', {}), go = o => JSON.stringify(A.run(S, 'adam', [-1.4, 1.5], 80, Object.assign({ batch: 4, seed: 7 }, o)).map(q => q.x)); out = [{}, { sched: 'none' }, { sched: '' }, { sched: 'none', plan: 20 }].map(go);")
    assert len(set(r)) == 1


def test_schedule_links(js):
    r = js("""const f = o => A.full(Object.assign({ s: 'linreg', on: 'gd', n: 200 }, o)); out = [f({}), f({ sc: 'none', sl: 50 }), f({ sc: 'nonsense' }), f({ sc: 'cosine' }), f({ sc: 'cosine', sl: 200 }), f({ sc: 'cosine', sl: 50 })].map(q => JSON.stringify(q));""")
    assert r[0] == r[1] == r[2] and r[3] == r[4] and len(set(r)) == 3, "a constant rate has no plan, and a plan as long as the run needs no number"


def test_scenario_smaller_steps_later(js):
    seeds = list(range(7, 37)); runs = scenario_runs(js, "settle", seeds); firsts = []; seg = []
    for big, small, step, cosine in runs:
        for v in (big, small, step, cosine):
            close(v["last"], np.mean(v["gap"][-20:]), 1e-12, "the average over the last 20 steps"); assert v["line"] == f"{v['last']:.4f} above min."
        first = lambda v: next((i for i, g in enumerate(v["gap"]) if g < 0.1), 999)
        assert max(first(v) for v in (big, step, cosine)) <= 12 and first(small) > 90, "quick with 0.32, slow with 0.01"
        assert min(big["last"], small["last"]) > 0.025 and max(step["last"], cosine["last"]) < 0.02, "both schedules end lower than both constants, for every draw"
        assert max(big["gap"][-40:]) > 0.05, "kicked away again and again"
        seg.append([np.mean(step["gap"][a:a + 30]) for a in (31, 61, 91, 121)])
        firsts.append([v["last"] for v in (big, small, step, cosine)])
        q = step["q"]; assert q["n"] == 150 and q["sl"] == 150   # a cut every 150 / 5 = 30 steps
    m = np.mean(firsts, 0); assert 0.5 < m[3] / m[2] < 2, "cosine ends about as low as step decay"
    s = np.mean(seg, 0); assert np.all(np.diff(s) < 0), f"the smaller the steps, the calmer the path: {s}"
    long = js(f"const S = A.surface('linreg', {{}}); out = {seeds}.map(seed => {{ const p = A.run(S, 'gd', [-1.4, 1.5], 600, {{ lr: 0.01, batch: 4, seed }}), lo = Math.min(...S.minima.map(m => S.f(...m))); return p.slice(-20).reduce((a, q) => a + q.f - lo, 0) / 20; }});")
    assert max(long) < 0.025, "0.01 does arrive when it gets more steps"


def test_scenario_a_gentle_start(js):
    small, cosine, warm, one = scenario_runs(js, "warm")
    assert small["hit"] < 0 and not small["div"] and cosine["div"] and len(cosine["x"]) < 10
    assert 0 < warm["hit"] < one["hit"] and warm["lr"] == one["lr"] == cosine["lr"] == 0.0028
    g = GRADS["rosenbrock"]({})
    for v, kind in ((small, "none"), (warm, "warmcos"), (one, "onecycle")):
        x = np.array(v["x"][0]); m = np.zeros(2)
        for t in range(500):
            d = np.array(g(*x)); m = d if t == 0 else 0.9 * m + d; x = x - rate(kind, v["lr"], t, 500) * m
        close(x, v["x"][-1], 1e-6, f"{kind}: where the run ends")
    # the largest safe rate of momentum on a bowl is 2 (1 + mu) / lambda ...
    for lam in (5.0, 950.0, 1912.0):
        for f, stable in ((0.99, True), (1.01, False)):
            x, m = 1.0, 0.0
            for _ in range(4000):
                m = 0.9 * m + lam * x; x -= f * 3.8 / lam * m
                if abs(x) > 1e3: break
            assert (abs(x) < 1) == stable
    # ... below 0.0028 at the start, above it after the warm-up, and never crossed by the two runs that survive
    top = lambda x: np.linalg.eigvalsh([[2 - 400 * (x[1] - 3 * x[0] ** 2), -400 * x[0]], [-400 * x[0], 200]])[-1]
    assert 3.8 / top(warm["x"][0]) < 0.0021 and 3.8 / top(warm["x"][50]) > 0.0035
    for v, kind in ((warm, "warmcos"), (one, "onecycle")):
        assert all(rate(kind, 0.0028, t, 500) < 3.8 / top(v["x"][t]) for t in range(500)), kind


def test_schedule_claims_of_the_lesson(js):
    # a plan that is too short stops early; without noise a schedule does not help; with batches it helps Adam as well
    r = js("""const S = A.surface('linreg', {}), lo = Math.min(...S.minima.map(m => S.f(...m))), seeds = [...Array(20)].map((_, i) => 7 + i), last = (k, seed, o) => A.run(S, k, [-1.4, 1.5], 150, Object.assign({ batch: 4, seed }, o)).slice(-20).reduce((a, q) => a + q.f - lo, 0) / 20;
const B = A.surface('bowl', { kappa: 40, theta: 0.5 }), hit = sched => A.run(B, 'gd', [-1.9, 0.5], 150, { lr: 0.3, sched }).findIndex(q => q.f < 1e-3);
out = { plan: [20, 150].map(plan => seeds.map(s => last('gd', s, { lr: 0.05, sched: 'cosine', plan }))), bowl: Object.keys(A.SCHEDS).map(hit), adam: ['none', 'cosine'].map(sched => seeds.map(s => last('adam', s, { lr: 0.2, sched }))), long: seeds.map(s => last('gd', s, { lr: 0.32, sched: 'cosine', plan: 1000 })) };""")
    assert min(r["plan"][0]) > 0.5 and max(r["plan"][1]) < 0.01
    assert r["bowl"][0] == 53 and all(h < 0 or h > 53 for h in r["bowl"][1:])
    assert np.mean(r["adam"][0]) > 3 * np.mean(r["adam"][1])
    assert min(r["long"]) > 0.03, "a plan of 1000 steps is still restless after 150"
