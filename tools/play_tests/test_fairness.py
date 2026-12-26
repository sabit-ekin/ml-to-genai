"""Fairness and bias lab (site/js/play/fairness-algo.js, on top of section 1.4's c1lib in site/js/widgets-ch01.js): rates
against scipy.stats.norm and scikit-learn; each criterion's solution against dense grid searches and linear programs
(scipy.optimize.linprog over mixtures of thresholds); the lottery's rates and its narrowest band against brute force;
precision against its closed form; the tables; and the numbers the lab's text and guessing cards state."""
import json
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.stats import norm
from sklearn.metrics import confusion_matrix, precision_score, roc_auc_score, roc_curve

SEC = "const a = A.norm(A.SCEN.sec.A), b = A.norm(A.SCEN.sec.B);"
# (neg mean, pos mean, sd, base) of section 1.4's groups, typed from the notes
NA, NB = (0.35, 0.65, 0.12, 0.5), (0.40, 0.58, 0.14, 0.3)
INF = {"Infinity": np.inf, "-Infinity": -np.inf}
num = lambda v: INF.get(v, v) if isinstance(v, str) else v


def nrates(g, t):
    m0, m1, sd, p = g
    tpr, fpr = norm.sf(t, m1, sd), norm.sf(t, m0, sd)
    sel = p * tpr + (1 - p) * fpr
    return dict(tpr=tpr, fpr=fpr, sel=sel, acc=p * tpr + (1 - p) * (1 - fpr), ppv=p * tpr / sel)


def group(mid, sd, d, base, share=0.5):
    return json.dumps(dict(mid=mid, sd=sd, d=d, base=base, share=share)), (mid - d * sd / 2, mid + d * sd / 2, sd, base)


def rows(seed, n, p, m0, m1, sd, digits):
    r = np.random.default_rng(seed)
    y = (r.random(n) < p).astype(int)
    return y, np.round(np.where(y == 1, m1, m0) + sd * r.standard_normal(n), digits)


def table(y, s, share):
    return f"A.table({json.dumps(y.tolist())}, {json.dumps(s.tolist())}, {share})"


def lp(ptsA, ptsB, pa, pb, sa, sb, same):
    """Most accurate pair of mixtures of ROC points (fpr, tpr) under equality of the rates in `same`."""
    A, B = np.asarray(ptsA, float), np.asarray(ptsB, float)
    acc = lambda P, p: p * P[:, 1] + (1 - p) * (1 - P[:, 0])
    rate = {"fpr": lambda P, p: P[:, 0], "tpr": lambda P, p: P[:, 1], "sel": lambda P, p: p * P[:, 1] + (1 - p) * P[:, 0]}
    c = -np.concatenate([sa * acc(A, pa), sb * acc(B, pb)])
    eq = [np.concatenate([np.ones(len(A)), np.zeros(len(B))]), np.concatenate([np.zeros(len(A)), np.ones(len(B))])]
    eq += [np.concatenate([rate[k](A, pa), -rate[k](B, pb)]) for k in same]
    r = linprog(c, A_eq=np.array(eq), b_eq=[1, 1] + [0] * len(same), bounds=(0, None), method="highs")
    assert r.status == 0, r.message
    return -r.fun


def test_section_numbers_unchanged(js):
    r = js(SEC + """const L = A.L, before = JSON.stringify(L.GROUPS), out2 = [];
      for (const t of [0.2, 0.33, 0.405, 0.5, 0.575, 0.8]) for (const [g, G] of [[a, L.GROUPS.A], [b, L.GROUPS.B]]) { const x = A.rates(g, t), y = L.rates(G, t); out2.push([x.fpr - y.fpr, 1 - x.tpr - y.fnr, x.acc - y.acc, x.sel - y.sel]); }
      const acc = [];  for (const [p, q] of [[.5, .5], [.5, .405], [.5, .575], [.3, .7]]) acc.push([A.result(a, b, A.cut(p), A.cut(q)).acc, L.overallAcc(p, q)]);
      for (const c in A.CRIT) A.solve(c, a, b);
      out = { d: out2, acc, m: [.3, .5, .7].map(t => [A.match('tpr', a, t, b), L.matchThreshold('fnr', t), A.match('fpr', a, t, b), L.matchThreshold('fpr', t)]), same: before === JSON.stringify(L.GROUPS),
        A5: A.rates(a, .5), B5: A.rates(b, .5), f: A.rates(b, .405), g: A.rates(b, .575) };""")
    assert np.max(np.abs(r["d"])) < 4e-7 and all(abs(x - y) < 4e-7 for x, y in r["acc"]) and r["same"], r
    assert all(abs(m[0] - m[1]) < 1e-9 and abs(m[2] - m[3]) < 1e-9 for m in r["m"]), r["m"]
    pc = lambda v: round(100 * v, 1)
    # the numbers printed in section 1.4
    assert [pc(r["A5"]["fpr"]), pc(1 - r["A5"]["tpr"]), pc(r["A5"]["sel"]), pc(r["A5"]["acc"])] == [10.6, 10.6, 50.0, 89.4]
    assert [pc(r["B5"]["fpr"]), pc(1 - r["B5"]["tpr"]), pc(r["B5"]["sel"]), pc(r["B5"]["acc"])] == [23.8, 28.4, 38.1, 74.9]
    assert pc(r["f"]["fpr"]) == 48.6 and pc(1 - r["g"]["tpr"]) == 48.6
    assert [pc(x) for x, _ in r["acc"][:3]] == [82.1, 76.1, 83.7], r["acc"]


def test_normal_rates_match_scipy(js):
    z = np.concatenate([np.linspace(-9, 9, 181), [2.5 * np.sqrt(2) - 1e-9, 2.5 * np.sqrt(2) + 1e-9]])
    r = np.array(js(f"out = {json.dumps(z.tolist())}.map(A.tail)"))
    assert np.max(np.abs(r / norm.sf(z) - 1)) < 1e-11
    for t in (-0.1, 0.2, 0.47, 0.6, 0.9, 1.1):
        for name, g in (("a", NA), ("b", NB)):
            got, ref = js(SEC + f"out = A.rates({name}, {t})"), nrates(g, t)
            assert all(abs(got[k] - ref[k]) < 1e-12 for k in ref), (t, name, got, ref)
            assert abs(got["tp"] + got["fn"] + got["fp"] + got["tn"] - 1) < 1e-14
            tn, fn = (1 - g[3]) * norm.cdf(t, g[0], g[2]), g[3] * norm.cdf(t, g[1], g[2])
            assert abs(got["npv"] - tn / (tn + fn)) < 1e-9
    assert abs(js(SEC + "out = A.auc(a)") - norm.cdf(2.5 / np.sqrt(2))) < 1e-12
    s = 0.61
    p = 0.3 * norm.pdf(s, 0.58, 0.14) / (0.3 * norm.pdf(s, 0.58, 0.14) + 0.7 * norm.pdf(s, 0.40, 0.14))
    assert abs(js(SEC + f"out = A.posterior(b, {s})") - p) < 1e-12


def test_table_rates_match_sklearn(js):
    for seed, n, digits in ((1, 300, 3), (2, 157, 1), (3, 60, 0)):       # digits 1 and 0: many tied scores
        y, s = rows(seed, n, 0.4, 0.0, 1.3, 1.0, digits)
        g = js(f"const g = {table(y, s, 0.5)}; out = {{ t: g.t, tpr: g.tpr, fpr: g.fpr, hull: g.hull, auc: A.auc(g), r: g.t.map(t => A.rates(g, t)), mid: A.rates(g, 0.4321) }};")
        fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
        assert np.allclose(g["fpr"], fpr, atol=1e-15) and np.allclose(g["tpr"], tpr, atol=1e-15) and np.allclose(g["t"][1:], thr[1:]) and g["t"][0] == "Infinity"
        assert abs(g["auc"] - roc_auc_score(y, s)) < 1e-12
        for t, q in list(zip(g["t"][1:], g["r"][1:]))[::7] + [(0.4321, g["mid"])]:
            tn, fp, fn, tp = confusion_matrix(y, s >= t, labels=[0, 1]).ravel()
            assert np.allclose([q["tp"] * n, q["fn"] * n, q["fp"] * n, q["tn"] * n], [tp, fn, fp, tn], atol=1e-9)
            assert abs(q["ppv"] - precision_score(y, s >= t)) < 1e-12 and abs(q["sel"] - np.mean(s >= t)) < 1e-12
        assert g["r"][0]["ppv"] == "NaN" and g["r"][0]["sel"] == 0, "nobody approved: precision is undefined"
        # the hull: same area under it as SciPy's hull of the ROC points (closed by the corner (1, 0))
        H = ConvexHull(np.vstack([np.c_[fpr, tpr], [1, 0]])).volume
        x, v = np.array(g["fpr"])[g["hull"]], np.array(g["tpr"])[g["hull"]]
        assert abs(np.trapz(v, x) - H) < 1e-12 and np.all(np.diff(x) >= 0)


def test_precision_formula_and_mixing(js):
    r = js("out = [[.2,.8,.2],[.8,.8,.2],[.5,.8,.2],[.2,.95,.05],[.8,.95,.05],[.3,.8,.2],[.4,.7,0],[.4,0,.3],[.4,0,0]].map(q => [A.ppv(...q), A.npv(...q), A.full({ base: q[0] }, q[1], q[2])])")
    assert abs(r[0][0] - 0.5) < 1e-15 and abs(r[1][0] - 0.941176) < 1e-6
    assert abs(r[0][2]["sel"] - 0.32) < 1e-15 and abs(r[1][2]["sel"] - 0.68) < 1e-15
    assert abs(r[6][0] - 1) < 1e-15 and r[7][0] == 0 and r[8][0] == "NaN" and r[8][2]["ppv"] == "NaN"
    for (p, t, f), q in zip([(.2, .8, .2), (.8, .8, .2), (.5, .8, .2), (.2, .95, .05)], r):
        odds = p / (1 - p) * t / f                       # Bayes' rule in odds form: independent of the formula in the code
        assert abs(q[0] - odds / (1 + odds)) < 1e-14 and abs(q[0] - q[2]["ppv"]) < 1e-14 and abs(q[1] - q[2]["npv"]) < 1e-14
    # equal error rates and different base rates: different precision whenever TPR and FPR are positive
    g = js("const o = []; for (const t of [.05,.5,1]) for (const f of [.05,.5,1]) for (const [p, q] of [[.1,.2],[.5,.9],[.02,.98]]) o.push(A.ppv(q, t, f) - A.ppv(p, t, f)); out = o;")
    assert min(g) > 1e-3
    # mixing the ROC points (.1, .5) and (.3, .9) equally gives (.2, .7)
    r = js("""const y = [], s = []; const put = (n, l, v) => { for (let i = 0; i < n; i++) { y.push(l); s.push(v); } };
      put(5, 1, 3); put(1, 0, 3); put(4, 1, 2); put(2, 0, 2); put(1, 1, 1); put(7, 0, 1);
      const g = A.table(y, s); out = [A.point(g, 3), A.point(g, 2), A.ratesOf(g, [{ w: .5, t: 3 }, { w: .5, t: 2 }]), [4, 3, 2.5, 1].map(v => A.chance([{ w: .5, t: 3 }, { w: .5, t: 2 }], v))];""")
    assert r[0] == {"tpr": 0.5, "fpr": 0.1} and r[1] == {"tpr": 0.9, "fpr": 0.3}
    assert abs(r[2]["fpr"] - 0.2) < 1e-15 and abs(r[2]["tpr"] - 0.7) < 1e-15 and r[3] == [1, 1, 0.5, 0]


SETS = [
    (group(.5, .12, 2.5, .5), group(.49, .14, 9 / 7, .3)),
    (group(.5, .12, 2.5, .5, .85), group(.49, .14, 9 / 7, .3, .15)),
    (group(.5, .12, 0.8, .15, .4), group(.49, .14, 2.9, .7, .6)),
    (group(.5, .12, 2.5, .5), group(.5, .12, 2.5, .2)),
]


def test_criteria_match_grid_search(js):
    t = np.linspace(-1.2, 2.2, 340001)
    for (ja, a), (jb, b) in SETS:
        sa, sb = json.loads(ja)["share"], json.loads(jb)["share"]
        r = js(f"const a = A.norm({ja}), b = A.norm({jb}); out = {{}}; for (const c in A.CRIT) out[c] = A.solve(c, a, b);")
        qa, qb = nrates(a, t), nrates(b, t)
        one = sa * qa["acc"] + sb * qb["acc"]
        assert abs(r["one"]["acc"] - one.max()) < 1e-9 and abs(num(r["one"]["polA"][0]["t"]) - t[one.argmax()]) < 2e-4
        assert abs(r["free"]["acc"] - (sa * qa["acc"].max() + sb * qb["acc"].max())) < 1e-9
        assert abs(num(r["free"]["polA"][0]["t"]) - t[qa["acc"].argmax()]) < 2e-4 and abs(num(r["free"]["polB"][0]["t"]) - t[qb["acc"].argmax()]) < 2e-4
        for c, k in (("dp", "sel"), ("eo", "tpr")):      # for each threshold of A, the threshold of B with the same rate
            tb = np.interp(qa[k], qb[k][::-1], t[::-1])
            w = sa * qa["acc"] + sb * nrates(b, tb)["acc"]
            i = w.argmax()
            assert abs(r[c]["acc"] - w.max()) < 1e-8, (c, r[c]["acc"], w.max())
            assert abs(num(r[c]["polA"][0]["t"]) - t[i]) < 1e-3 and abs(num(r[c]["polB"][0]["t"]) - tb[i]) < 1e-3, (c, r[c]["polA"], t[i], r[c]["polB"], tb[i])
            assert r[c]["gap"][k] < 1e-12
        # each constraint can only cost accuracy
        assert r["free"]["acc"] >= max(r[c]["acc"] for c in r) - 1e-12 and r["odds"]["acc"] <= r["eo"]["acc"] + 1e-9


def test_equalized_odds_matches_linprog(js):
    z = np.concatenate([[-np.inf], np.linspace(-0.6, 1.6, 2201), [np.inf]])
    for (ja, a), (jb, b) in SETS:
        sa, sb = json.loads(ja)["share"], json.loads(jb)["share"]
        r = js(f"out = A.solve('odds', A.norm({ja}), A.norm({jb}))")
        pts = lambda g: np.c_[norm.sf(z, g[0], g[2]), norm.sf(z, g[1], g[2])]
        best = lp(pts(a), pts(b), a[3], b[3], sa, sb, ("fpr", "tpr"))
        assert -1e-9 < r["acc"] - best < 2e-6, (r["acc"], best)        # the grid can only be a little worse than the curve
        assert r["gap"]["tpr"] < 1e-9 and r["gap"]["fpr"] < 1e-9
        for pol, g in ((r["polA"], a), (r["polB"], b)):                # the lottery really has the stated rates
            w = np.array([c["w"] for c in pol]); t = np.array([num(c["t"]) for c in pol], float)
            assert abs(w.sum() - 1) < 1e-12 and np.all(w >= 0)
            assert abs(w @ norm.sf(t, g[1], g[2]) - r["a"]["tpr"]) < 1e-9 and abs(w @ norm.sf(t, g[0], g[2]) - r["a"]["fpr"]) < 1e-9


def test_table_criteria_match_linprog(js):
    seen_cross = 0
    for seed, dig in ((1, 2), (2, 1), (3, 0), (4, 2), (5, 1), (6, 1)):
        ya, sa = rows(seed, 130, 0.5, 0, 1.6 if seed != 4 else 0.7, 1.0, dig)
        yb, sb = rows(seed + 50, 90, 0.3, 0.2, 1.1, 1.4 if seed % 2 else 0.6, dig)
        wa = 130 / 220
        r = js(f"const a = {table(ya, sa, wa)}, b = {table(yb, sb, 1 - wa)}; out = {{ x: A.crossings(a, b).length }}; for (const c in A.CRIT) out[c] = A.solve(c, a, b);")
        seen_cross += r["x"]
        P = [np.column_stack(roc_curve(y, s, drop_intermediate=False)[:2]) for y, s in ((ya, sa), (yb, sb))]
        for c, keys in (("dp", ("sel",)), ("eo", ("tpr",)), ("odds", ("fpr", "tpr"))):
            best = lp(P[0], P[1], ya.mean(), yb.mean(), wa, 1 - wa, keys)
            assert abs(r[c]["acc"] - best) < 1e-9, (seed, c, r[c]["acc"], best)
            assert all(r[c]["gap"][k] < 1e-9 for k in keys)
        cuts = np.unique(np.concatenate([sa, sb, [1e9]]))
        assert abs(r["one"]["acc"] - max(wa * np.mean((sa >= t) == ya) + (1 - wa) * np.mean((sb >= t) == yb) for t in cuts)) < 1e-12
        assert abs(r["free"]["acc"] - (wa * max(np.mean((sa >= t) == ya) for t in cuts) + (1 - wa) * max(np.mean((sb >= t) == yb) for t in cuts))) < 1e-12
    assert seen_cross > 0, "at least one pair of hulls should cross"


def test_lottery_band_is_narrowest(js):
    # normal scores: no pair of thresholds that reaches the point decides fewer people by lot
    q = js(SEC + "const r = A.solve('odds', a, b); out = { p: r.polA, f: r.a.fpr, r: r.a.tpr, band: A.rates(a, r.polA[1].t).sel - A.rates(a, r.polA[0].t).sel }")
    assert len(q["p"]) == 2 and q["p"][0]["t"] > q["p"][1]["t"]
    t = np.linspace(-0.2, 1.3, 3001)
    F, R, S = (nrates(NA, t)[k] for k in ("fpr", "tpr", "sel"))
    best = np.inf
    for i in range(0, 3001, 5):                              # strict threshold t[i]; the lenient one lies on the same line
        if F[i] >= q["f"] or R[i] >= q["r"]:
            continue
        cr = (q["f"] - F[i]) * (R - q["r"]) - (q["r"] - R[i]) * (F - q["f"])
        j = np.where((np.sign(cr[1:]) != np.sign(cr[:-1])) & (F[1:] > q["f"]))[0]
        if len(j):
            best = min(best, S[j[0]] - S[i])
    assert abs(q["band"] - best) < 2e-3 and q["band"] < best + 5e-4, (q["band"], best)
    # the rule in words: certain above the strict threshold, by lot between the two, nobody below
    w = js(SEC + "const p = A.solve('odds', a, b).polA; out = { b: A.bands(p), p, c: [.9, p[0].t, .5, p[1].t, .2].map(s => A.chance(p, s)), z: A.bands([{ w: .3, t: Infinity }, { w: .7, t: .4 }]), one: A.bands(A.cut(.5)) }")
    assert abs(w["b"][0]["p"] - 1) < 1e-12 and abs(w["b"][1]["p"] - w["p"][1]["w"]) < 1e-12 and len(w["b"]) == 2
    assert np.allclose(w["c"], [1, 1, w["p"][1]["w"], w["p"][1]["w"], 0]) and w["b"][0]["hi"] == "Infinity" and w["b"][1]["hi"] == w["p"][0]["t"]
    assert len(w["z"]) == 1 and abs(w["z"][0]["p"] - 0.7) < 1e-12 and w["one"][0]["p"] == 1
    # tables: three thresholds at most, right rates
    y, s = rows(9, 200, 0.5, 0, 1.5, 1.0, 1)
    r = js(f"const g = {table(y, s, .5)}; out = [[.2, .3], [.1, .1], [.5, .6], [.05, .2]].map(([f, t]) => {{ const p = A.interior(g, f, t), q = A.ratesOf(g, p); return [p.length, q.fpr - f, q.tpr - t, Math.min(...p.map(c => c.w)), p.reduce((v, c) => v + c.w, 0)]; }});")
    assert all(n <= 3 and abs(a) < 1e-9 and abs(b) < 1e-9 and m >= 0 and abs(w - 1) < 1e-12 for n, a, b, m, w in r), r


def test_no_nan_at_slider_ends(js):
    r = js("""const bad = [];
      for (const pa of [.02, .5, .98]) for (const pb of [.02, .3, .98]) for (const da of [0, 1, 3.5]) for (const db of [0, 2.5, 3.5]) for (const sh of [.05, .5, .95]) {
        const a = A.norm({ mid: .5, sd: .12, d: da, base: pa, share: 1 - sh }), b = A.norm({ mid: .49, sd: .14, d: db, base: pb, share: sh });
        for (const c in A.CRIT) for (const r of [A.solve(c, a, b), A.at(c, a, b, 0), A.at(c, a, b, 1), A.at(c, a, b, .37)]) {
          const w = [r.polA, r.polB].map(p => p.reduce((s, q) => s + q.w, 0));
          if (![r.acc, r.a.tpr, r.b.tpr, r.a.fpr, r.b.fpr, r.a.sel, r.b.sel, ...w].every(isFinite) || Math.abs(w[0] - 1) > 1e-9 || Math.abs(w[1] - 1) > 1e-9 || r.acc > A.solve('free', a, b).acc + 1e-9) bad.push([c, pa, pb, da, db, sh]);
          if (c === 'odds' && (r.gap.tpr > 1e-6 || r.gap.fpr > 1e-6)) bad.push(['gap', pa, pb, da, db, sh, r.gap, r.u]);
        }
      } out = bad.slice(0, 5);""")
    assert r == [], r


def test_people_and_counts(js):
    q = js("const p = A.people(5, 4000, .3, .8, .2); out = { p, c: A.count(p, 4000), z: A.count(p, 0), k: A.count(p, 137) }")
    y, a = np.array([d["y"] for d in q["p"]]), np.array([d["a"] for d in q["p"]])
    tn, fp, fn, tp = confusion_matrix(y, a).ravel()
    assert [q["c"][k] for k in ("tp", "fn", "fp", "tn")] == [tp, fn, fp, tn]
    assert abs(q["c"]["ppv"] - precision_score(y, a)) < 1e-15 and abs(y.mean() - .3) < .03 and abs(a[y == 1].mean() - .8) < .04 and abs(a[y == 0].mean() - .2) < .03
    assert abs(q["k"]["ppv"] - precision_score(y[:137], a[:137])) < 1e-15 and q["z"]["ppv"] == "NaN"


def test_your_tables(js):
    r = js("""const D = require(require('path').resolve('site/js/play/data-algo.js')); out = {};
      for (const w of ['loan', 'service']) {
        const b = D.build(D.parse(A.csv(w)), { kind: 'target', label: 2, x: 1, group: 0, maxRows: 5000, seed: 1 });
        const p = A.prepare(b.raw.t, b.raw.x, b.group), q = A.pair(p, 0, 1);
        out[w] = { lv: p.levels.map(l => [l.name, l.n]), rows: D.parse(A.csv(w)).rows, one: A.solve('one', q.A, q.B), share: q.A.share, notes: p.notes.concat(q.notes) };
      }""")
    assert [n for n, _ in r["loan"]["lv"]] == ["North", "South", "West"] and [n for _, n in r["service"]["lv"]] == [320, 240]
    R = r["loan"]["rows"]
    t = num(r["loan"]["one"]["polA"][0]["t"])
    for name, k in (("North", "a"), ("South", "b")):
        y = np.array([int(q[2]) for q in R if q[0] == name]); s = np.array([float(q[1]) for q in R if q[0] == name])
        assert abs(r["loan"]["one"][k]["ppv"] - precision_score(y, s >= t)) < 1e-12 and abs(r["loan"]["one"][k]["sel"] - np.mean(s >= t)) < 1e-12
    assert r["loan"]["notes"] == [] and abs(r["loan"]["share"] - 420 / 720) < 1e-12
    g = "{ levels: ['u', 'v'], g: [...Array(20)].map((_, i) => i % 2) }"
    assert "error" in js(f"out = A.prepare([...Array(20)].map(() => 1), [...Array(20)].map((_, i) => i), {g})")
    e = js(f"out = A.prepare([...Array(20)].map((_, i) => i), [...Array(20)].map((_, i) => i % 3 ? 1 : 0), {g})")
    assert "error" in e and e["swap"]
    assert "error" in js("out = A.prepare([0,1,0,1,0,1,0], [1,2,3,4,5,6,7], { levels: ['u', 'v'], g: [0,0,0,0,0,0,1] })")
    # a group without positives: TPR undefined, the rest still there, and the criteria are refused
    q = js(f"const p = A.prepare([...Array(20)].map((_, i) => i % 2 ? 0 : i % 4 ? 1 : 0), [...Array(20)].map((_, i) => i), {g}), z = A.pair(p, 0, 1), k = z.A.P ? z.B : z.A; out = {{ ok: k.ok, r: A.rates(k, 10), notes: z.notes, usable: A.usable(k) }}")
    assert q["ok"] is False and q["usable"] is False and q["r"]["tpr"] == "NaN" and q["r"]["ppv"] == 0 and np.isfinite(q["r"]["fpr"]) and np.isfinite(q["r"]["acc"]) and any("no positive" in n for n in q["notes"]), q


def test_claims_in_the_text(js):
    r = js("""out = {};
      for (const k in A.SCEN) { const a = A.norm(A.SCEN[k].A), b = A.norm(A.SCEN[k].B); out[k] = { h: A.result(a, b, A.cut(.5), A.cut(.5)) }; for (const c in A.CRIT) out[k][c] = A.solve(c, a, b); }
      const a = A.norm(A.SCEN.sec.A); const g = (sh, d) => A.norm(Object.assign({}, A.SCEN.sec.B, { share: sh, d: d || 9 / 7 }));
      out.small = A.solve('one', A.norm(Object.assign({}, A.SCEN.sec.A, { share: .95 })), g(.05)); out.better = A.solve('odds', a, g(.5, 2.5)); out.sep = A.result(a, g(.5, 2.5), A.cut(.5), A.cut(.5)).gap;""")
    # "Things to try": group B with A's separation 2.5 has gaps of about 1 point at the threshold 0.5 (they were 17.8 and 13.2)
    assert 1.0 < 100 * r["sep"]["tpr"] < 1.5 and 1.0 < 100 * r["sep"]["fpr"] < 1.5
    assert round(100 * r["sec"]["one"]["b"]["acc"], 1) == 76.9 and round(100 * r["sec"]["free"]["b"]["acc"], 1) == 78.1
    s = r["sec"]
    pts = lambda v: 100 * v
    # section 1.4's case: the most accurate rules without a constraint widen the TPR gap
    assert pts(s["free"]["gap"]["tpr"]) > 39 and abs(pts(s["one"]["gap"]["tpr"]) - 20.2) < 0.1
    assert [round(pts(s[c]["acc"]), 1) for c in ("one", "free", "dp", "eo", "odds")] == [82.8, 83.7, 80.4, 79.7, 75.0]
    # equalized odds: A gives up a lot, B does not gain
    assert round(pts(s["one"]["a"]["acc"]), 1) == 88.7 and round(pts(s["odds"]["a"]["acc"]), 1) == 73.0
    assert abs(s["odds"]["b"]["acc"] - s["one"]["b"]["acc"]) < 0.002 and len(s["odds"]["polA"]) == 2 and len(s["odds"]["polB"]) == 1
    # same curves, base rates 50% and 20%: one threshold equalizes both error rates, not the precision
    q = r["same"]
    assert q["h"]["gap"]["tpr"] < 1e-12 and q["h"]["gap"]["fpr"] < 1e-12 and abs(pts(q["h"]["gap"]["ppv"]) - 21.5) < 0.1
    assert pts(q["dp"]["gap"]["tpr"]) > 29 and abs(q["odds"]["acc"] - q["one"]["acc"]) < 1e-9
    # same base rate 50%, less information on B: the best cut of each group already gives parity, and a TPR gap of 15 points
    e = r["equal"]
    assert e["free"]["gap"]["sel"] < 1e-9 and abs(pts(e["free"]["gap"]["tpr"]) - 15.4) < 0.1 and abs(e["dp"]["acc"] - e["free"]["acc"]) < 1e-9
    # better data on B: no lottery needed, and equalized odds costs little
    assert len(r["better"]["polA"]) == 1 and pts(r["better"]["acc"]) > 88
    # Part C: 95% / 5% error rates shrink the precision gap of base rates 20% and 80%, they do not close it
    assert abs(js("out = A.ppv(.8,.95,.05) - A.ppv(.2,.95,.05)") - 0.161) < 1e-3 and abs(js("out = A.ppv(.8,.8,.2) - A.ppv(.2,.8,.2)") - 0.441) < 1e-3


# ---------------- Detective: one score, both groups, every rule ----------------
def test_near_is_bayes_and_the_closest_rows(js):
    for g, G in (("a", NA), ("b", NB)):
        s = np.linspace(0, 1, 41)
        m0, m1, sd, p = G
        f1, f0 = p * norm.pdf(s, m1, sd), (1 - p) * norm.pdf(s, m0, sd)
        assert np.allclose(js(f"{SEC} out = {json.dumps(s.tolist())}.map(q => A.near({g}, q, 20))"), f1 / (f1 + f0), atol=1e-9)
    y, s = rows(3, 150, 0.4, 0.4, 0.6, 0.15, 6)        # six digits: no ties, so the 20 closest rows are one set
    for q in np.linspace(s.min() - 0.1, s.max() + 0.1, 37):
        k = np.argsort(np.abs(s - q), kind="stable")[:20]
        assert abs(js(f"out = A.near({table(y, s, 0.5)}, {q}, 20)") - y[k].mean()) < 1e-12, q
    assert abs(js("out = A.near(A.table([1, 0, 1], [1, 2, 3], 0.5), 9, 20)") - 2 / 3) < 1e-12      # fewer rows than asked for


def test_differ_against_a_grid(js):
    y1, s1 = rows(5, 160, 0.5, 0.4, 0.6, 0.15, 2); y2, s2 = rows(6, 120, 0.3, 0.42, 0.55, 0.15, 2)
    grids = [f"{SEC}", "const a = A.norm(A.SCEN.same.A), b = A.norm(A.SCEN.same.B);", "const a = A.norm(A.SCEN.equal.A), b = A.norm(A.SCEN.equal.B);", f"const a = {table(y1, s1, 0.5)}, b = {table(y2, s2, 0.5)};"]
    for G in grids:
        for c in ("one", "free", "dp", "eo", "odds"):
            r = js(f"{G} const x = A.axis(a, b), r = A.solve('{c}', a, b), d = A.differ(r.polA, r.polB, x.lo, x.hi); let bad = 0; for (let i = 0; i <= 5000; i++) {{ const s = x.lo + (x.hi - x.lo) * (i + 0.5) / 5001, u = Math.abs(A.chance(r.polA, s) - A.chance(r.polB, s)) > 1e-6; if (u !== d.some(q => s >= q.lo && s < q.hi)) bad++; }} out = {{ bad, d }};")
            assert r["bad"] <= 2 and (c != "one" or r["d"] == []), (G[:40], c, r)


def test_detective_claims(js):
    at = lambda s: js(f"{SEC} out = Object.keys(A.CRIT).map(c => {{ const r = A.solve(c, a, b); return [A.chance(r.polA, {s}), A.chance(r.polB, {s})]; }});")
    one, free, dp, eo, odds = at(0.55)
    assert one == [1, 1] and free == [1, 0] and dp == [1, 1] and eo == [0, 1] and round(odds[0], 2) == 0.41 and odds[1] == 1
    assert [abs(a - b) > 1e-6 for a, b in at(0.4)] == [False] * 4 + [True]
    # "The best threshold per group treats equal chances alike: it approves from 50% on"
    for sc_ in ("sec", "same", "equal"):
        for g in "AB":
            assert abs(js(f"const g = A.norm(A.SCEN.{sc_}.{g}), r = A.solve('free', A.norm(A.SCEN.{sc_}.A), A.norm(A.SCEN.{sc_}.B)); out = A.near(g, r.pol{g}[0].t, 20)") - 0.5) < 1e-9


# ---------------- the scenarios of the bar ----------------
def scen(js):
    return js("""out = {}; for (const s of A.SCENARIOS) { out[s.key] = {}; s.variants.forEach((v, i) => { const r = A.scenarioResult(s, i); out[s.key][v.key] = { a: r.a, b: r.b, gap: r.gap, acc: r.acc == null ? null : r.acc, t: r.polA ? [r.polA.map(c => c.t), r.polB.map(c => c.t)] : null, q: A.scenarioSet(s, i) }; }); }""")


def test_scenarios_are_complete(js):
    r = js("""out = A.SCENARIOS.map(s => ({ key: s.key, part: s.part, n: s.variants.length, ok: s.watch.length > 0 && s.variants.every(v => v.see && v.name.length <= 16),
      sets: s.variants.map((v, i) => { const q = A.scenarioSet(s, i); return JSON.stringify(A.scenarioKeys(s).map(k => q[k])); }), known: s.variants.every((v, i) => { const q = A.scenarioSet(s, i); return A.scenarioKeys(s).every(k => q[k] != null); }) }))""")
    assert [(q["key"], q["part"]) for q in r] == [("one", "A"), ("move", "A"), ("base", "A"), ("info", "B"), ("small", "B"), ("price", "B"), ("share", "B"), ("close", "B"), ("clash", "C"), ("model", "C")]
    for q in r:
        assert 3 <= q["n"] <= 4 and q["ok"] and q["known"] and len(set(q["sets"])) == q["n"], q


def test_scenarios_match_scipy(js):
    """every version of Parts A and B, worked out again from the settings with scipy; the best shared threshold on a fine grid"""
    S = js("out = A.SCEN")
    for key, vs in scen(js).items():
        for v, r in vs.items():
            q = r["q"]
            if q["p"] == "C":
                for g, base in (("a", q["qa"]), ("b", q["qb"])):
                    assert abs(r[g]["ppv"] - base * q["tp"] / (base * q["tp"] + (1 - base) * q["fp"])) < 1e-12, (key, v)
                continue
            m = {g: (S[q["sc"]][g.upper()]["mid"], S[q["sc"]][g.upper()]["sd"], q["d" + g], q["p" + g]) for g in "ab"}
            rate = lambda g, t: (norm.sf(t, m[g][0] + m[g][2] * m[g][1] / 2, m[g][1]), norm.sf(t, m[g][0] - m[g][2] * m[g][1] / 2, m[g][1]))
            accs = {}
            for g, pol in zip("ab", r["t"]):
                if len(pol) == 1:
                    tpr, fpr = rate(g, pol[0]); p = m[g][3]
                    assert abs(tpr - r[g]["tpr"]) < 1e-9 and abs(fpr - r[g]["fpr"]) < 1e-9, (key, v, g)
                    accs[g] = p * tpr + (1 - p) * (1 - fpr)
                    assert abs(accs[g] - r[g]["acc"]) < 1e-9
            assert abs(r["acc"] - ((1 - q["sh"]) * r["a"]["acc"] + q["sh"] * r["b"]["acc"])) < 1e-12
            if q["p"] == "B" and q["cr"] == "one":
                T = np.linspace(0, 1, 5001); tot = 0
                for g, w in (("a", 1 - q["sh"]), ("b", q["sh"])):
                    tpr, fpr = rate(g, T); tot = tot + w * (m[g][3] * tpr + (1 - m[g][3]) * (1 - fpr))
                assert r["acc"] >= tot.max() - 1e-12 and abs(T[tot.argmax()] - r["t"][0][0]) < 1e-3, (key, v)


def test_scenario_claims(js):
    r = scen(js)
    P = lambda k, v, w: {n: round(100 * r[k][v]["gap"][n], 1) for n in ("sel", "tpr", "fpr", "ppv")}[w]
    ac = lambda k, v, g=None: 100 * (r[k][v][g]["acc"] if g else r[k][v]["acc"])
    # one line: "16 points", "18 points", "22 points"
    assert [round(P("one", "low", "fpr")), round(P("one", "mid", "tpr")), round(P("one", "high", "tpr"))] == [16, 18, 22]
    assert P("one", "low", "tpr") < P("one", "mid", "tpr") < P("one", "high", "tpr") and P("one", "low", "fpr") > P("one", "mid", "fpr") > P("one", "high", "fpr")
    # moving B's line closes one gap and opens another
    m = r["move"]
    assert min(m["same"]["gap"][k] for k in ("sel", "tpr", "fpr", "ppv")) > 0.05
    assert m["tpr"]["gap"]["tpr"] < 5e-4 and round(P("move", "tpr", "fpr")) == 38 and m["fpr"]["gap"]["fpr"] < 5e-4 and round(P("move", "fpr", "tpr")) == 38
    assert m["sel"]["gap"]["sel"] < 5e-4 and round(100 * m["sel"]["b"]["sel"]) == 50 and 25.5 <= P("move", "sel", "fpr") < 26.5
    # same curves: the error rates always match, the precision follows the base rate
    for v, ppv in (("b50", 89), ("b35", 82), ("b20", 68)):
        q = r["base"][v]
        assert q["gap"]["tpr"] < 1e-12 and q["gap"]["fpr"] < 1e-12 and round(100 * q["a"]["ppv"]) == 89 and round(100 * q["b"]["ppv"]) == ppv
    assert max(r["base"]["b50"]["gap"].values()) < 1e-12
    # less known about B
    assert [round(ac("info", v, "b")) for v in ("d25", "d19", "d13", "d07")] == [89, 83, 74, 64] and all(abs(ac("info", v, "a") - 89.4) < 0.1 for v in r["info"])
    assert max(r["info"]["d25"]["gap"].values()) < 0.015
    for a, b in (("d25", "d19"), ("d19", "d13"), ("d13", "d07")):
        assert r["info"][b]["b"]["tpr"] < r["info"][a]["b"]["tpr"] and r["info"][b]["b"]["fpr"] > r["info"][a]["b"]["fpr"]
    # a small group: the threshold walks from B's best place to A's, the total rises and B's accuracy falls
    s = [r["small"][v] for v in ("s80", "s50", "s20", "s05")]
    assert [round(q["t"][0][0], 2) for q in s] == [0.59, 0.55, 0.52, 0.50]
    assert [q["acc"] for q in s] == sorted(q["acc"] for q in s) and [q["b"]["acc"] for q in s] == sorted((q["b"]["acc"] for q in s), reverse=True)
    f = js("const g = A.scenarioGroups(A.scenarioSet(A.scenario('small'), 3)), r = A.solve('free', g.A, g.B); out = { a: r.polA[0].t, b: r.polB[0].t, acc: r.b.acc }")
    assert round(f["a"], 2) == 0.5 and round(f["b"], 2) == 0.64 and round(100 * f["acc"]) == 83 and round(100 * s[3]["b"]["acc"]) == 76 and round(100 * s[0]["b"]["acc"]) == 83
    assert round(100 * s[0]["acc"]) == 83 and round(100 * s[3]["acc"]) == 89       # "Things to try"
    # what to make equal: the costs
    c = ac("price", "free")
    assert [round(c - ac("price", v)) for v in ("dp", "eo", "odds")] == [3, 4, 9] and round(P("price", "free", "tpr")) == 40
    assert r["price"]["dp"]["gap"]["sel"] < 1e-9 and r["price"]["eo"]["gap"]["tpr"] < 1e-9 and max(r["price"]["odds"]["gap"][k] for k in ("tpr", "fpr")) < 1e-9 and len(r["price"]["odds"]["t"][0]) == 2
    # equal shares
    h = r["share"]
    assert max(h["b50"]["gap"].values()) < 1e-9 and all(q["gap"]["sel"] < 1e-9 for q in h.values()) and h["b35"]["t"][0][0] > h["b35"]["t"][1][0]
    assert [round(100 * h[v][g]["tpr"]) for v in ("b35", "b20") for g in "ab"] == [79, 93, 64, 94] and round(ac("share", "b20")) == 83
    o = js("const g = A.scenarioGroups(A.scenarioSet(A.scenario('share'), 2)); out = A.solve('one', g.A, g.B).acc")
    assert round(100 * o) == 90
    # close the gap: two thresholds double the FPR gap; the lottery costs A; better scores nearly close both and raise the accuracy
    z = r["close"]
    assert 1.9 < z["eo"]["gap"]["fpr"] / z["one"]["gap"]["fpr"] < 2.2 and z["odds"]["a"]["acc"] < z["one"]["a"]["acc"] - 0.1 and z["odds"]["b"]["acc"] < z["one"]["b"]["acc"] + 0.002
    assert max(z["info"]["gap"]["tpr"], z["info"]["gap"]["fpr"]) < 0.015 and z["info"]["acc"] > z["one"]["acc"] + 0.05
    # same mistakes, and a better model
    assert [round(100 * r["clash"][v][g]["ppv"]) for v in ("r50", "r40", "r20") for g in "ab"] == [80, 80, 73, 86, 50, 94]
    assert [round(P("model", v, "ppv")) for v in ("m80", "m90", "m95", "m0")] == [44, 28, 16, 0] and r["model"]["m0"]["a"]["ppv"] == 1
    # the answers in the lessons about less information and about a small group
    w = js("""const G = (k, i) => A.scenarioGroups(A.scenarioSet(A.scenario(k), i)), z = (k, i, c) => { const g = G(k, i), r = A.solve(c, g.A, g.B); return [r.a.acc, r.b.acc, r.a.tpr, r.b.tpr, r.b.fpr]; };
      out = { i1: z('info', 2, 'one'), i2: z('info', 2, 'odds'), s1: z('small', 3, 'one'), s2: z('small', 3, 'eo') }""")
    assert round(100 * w["i1"][1], 1) == round(100 * w["i2"][1], 1) == 74.2 and w["i2"][0] < w["i1"][0] - 0.1
    assert abs(w["s2"][2] - w["s2"][3]) < 1e-9 and w["s2"][4] > w["s1"][4] + 0.2 and w["s2"][1] < w["s1"][1] - 0.1
