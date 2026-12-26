"""Physics-informed networks lab (site/js/play/pinn-algo.js, on top of section 9.4's C9P in site/js/widgets-ch09b.js):
the exact motion against SciPy, the hand-written gradients against finite differences, the scaling of your own table,
and the training results the lab's text relies on."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.integrate import solve_ivp


def test_truth_matches_ode_solver(js):
    t = np.linspace(0, 1, 41)
    sol = solve_ivp(lambda s, y: [y[1], -3 * y[1] - 225 * y[0]], (0, 1), [1, 0], t_eval=t, rtol=1e-11, atol=1e-12)
    r = js(f"out = {json.dumps(t.tolist())}.map(x => A.truth(x))")
    assert np.max(np.abs(np.array(r) - sol.y[0])) < 1e-7, np.max(np.abs(np.array(r) - sol.y[0]))


def test_gradients_match_finite_differences(js):
    # forward (start conditions on) and inverse with your-data scaling (start conditions off, c learned)
    code = """
    const P = A.P, res = [];
    for (const inv of [false, true]) {
      const R = A.setup({ problem: inv ? 'inv' : 'fwd', lam: 0.1, nd: 7, reach: 0.6, nc: 9, noise: 0.03, seed: 3,
        ext: inv ? { t: [0, .2, .45, .7, 1], u: [1, -.4, .3, -.1, .05], k: 180 } : null });
      const net = R.nets[inv ? 0 : 0]; if (inv) net.cc = 1.7;
      A.train(R, 40);                                  // away from the starting weights
      const o = A.opts(R, inv ? 0 : 1), g = P.lossGrad(net, o).g, h = 1e-6, L = () => P.lossGrad(net, o).L;
      let worst = 0;
      const chk = (get, set, an) => { const x = get(); set(x + h); const a = L(); set(x - h); const b = L(); set(x); const fd = (a - b) / (2 * h); worst = Math.max(worst, Math.abs(fd - an) / Math.max(1e-6, Math.abs(fd) + Math.abs(an))); };
      for (const key of ['w', 'b', 'v']) for (const j of [0, 5, 17, 31]) chk(() => net[key][j], v => (net[key][j] = v), g[key][j]);
      chk(() => net.c0, v => (net.c0 = v), g.c0);
      if (inv) chk(() => net.cc, v => (net.cc = v), g.cc);
      res.push(worst);
    }
    out = res;"""
    r = js(code)
    assert max(r) < 1e-5, r


def test_terms_add_up(js):
    r = js("""const R = A.setup({ problem: 'fwd', lam: 0.1, nd: 10, reach: .36, nc: 60, noise: 0 }); A.train(R, 300);
      const t = A.terms(R.nets[1], R, 1), a = A.terms(R.nets[0], R, 0), g = A.P.lossGrad(R.nets[1], A.opts(R, 1));
      out = { t, a, gL: g.L };""")
    t, a = r["t"], r["a"]
    assert abs(t["L"] - (t["Ld"] + 0.1 * (t["Lr"] + t["Lic"]))) < 1e-12 and abs(t["L"] - r["gL"]) < 1e-12, r
    assert a["lam"] == 0 and abs(a["L"] - a["Ld"]) < 1e-15 and a["Lr"] > 0, a   # A is not trained on the equation, but the lab still shows its residual


def test_residual_by_hand(js):
    r = js("""const R = A.setup({ problem: 'fwd', lam: 1, nd: 10, reach: .36, nc: 60, noise: 0 }); A.train(R, 200);
      const n = R.nets[1]; out = { at: A.at(n, 0.4, R), w: Array.from(n.w), b: Array.from(n.b), v: Array.from(n.v), c0: n.c0 };""")
    w, b, v = map(np.array, (r["w"], r["b"], r["v"]))
    t = 0.4
    s = np.tanh(w * t + b)
    u = v @ s + r["c0"]; du = v @ (w * (1 - s ** 2)); d2 = v @ (w ** 2 * (-2 * s) * (1 - s ** 2))
    a = r["at"]
    assert abs(a["u"] - u) < 1e-12 and abs(a["du"] - du) < 1e-10 and abs(a["d2"] - d2) < 1e-8, (a, u, du, d2)
    assert abs(a["r"] - (d2 + 3 * du + 225 * u) / 225) < 1e-10


def test_prepare_scales_a_table(js):
    # c = 5 per s, k = 400 per s², 0.8 s: scaled time τ = t/0.8 gives c S = 4 and k S² = 256 (k S² read from the zero crossings ≈ ω_d² S²)
    c, k, S = 5.0, 400.0, 0.8
    t = np.linspace(0, S, 60) + 2.0                       # starts at t0 = 2
    d = c / 2; w = np.sqrt(k - d * d)
    u = 2.5 * np.exp(-d * (t - 2)) * (np.cos(w * (t - 2)) + d / w * np.sin(w * (t - 2)))
    r = js(f"out = A.prepare({json.dumps(t[::-1].tolist())}, {json.dumps(u[::-1].tolist())})")   # unsorted on purpose
    assert abs(r["S"] - S) < 1e-12 and abs(r["t0"] - 2) < 1e-12 and abs(r["M"] - 2.5) < 1e-9, r
    assert abs(r["t"][0]) < 1e-12 and abs(r["t"][-1] - 1) < 1e-12 and abs(r["u"][0] - 1) < 1e-9
    assert abs(r["k"] - (w * S) ** 2) / (w * S) ** 2 < 0.02, (r["k"], (w * S) ** 2)
    assert abs(js("out = A.unscaleC(4, 0.8)") - 5) < 1e-12 and abs(js("out = A.unscaleK(256, 0.8)") - 400) < 1e-9
    assert "error" in js("out = A.prepare([0, 1, 2, 3, 4, 5, 6], [1, 2, 3, 2, 1, 0.5, 0.2])")   # never crosses 0


def test_training_results_the_lab_describes(js):
    # forward, the 9.4 defaults: physics helps past the measured stretch; inverse: c ≈ 3; the made-up spring: c ≈ 5
    r = js("""
      const F = A.setup({ problem: 'fwd', lam: 1, nd: 10, reach: .36, nc: 60, noise: 0 }); A.train(F, A.STEPS);
      const I = A.setup({ problem: 'inv', lam: 1, nd: 15, reach: 1, nc: 60, noise: .05 }); A.train(I, A.STEPS);
      const D = require(require('path').resolve('site/js/play/data-algo.js'));
      const tab = D.parse(A.springCSV()), t = tab.rows.map(r => +r[0]), u = tab.rows.map(r => +r[1]), p = A.prepare(t, u);
      const S = A.setup({ problem: 'inv', lam: 1, nc: 60, ext: p }); A.train(S, A.STEPS);
      out = { eA: A.exactRMSE(F.nets[0]), eB: A.exactRMSE(F.nets[1]), c: I.nets[0].cc, cs: A.unscaleC(S.nets[0].cc, p.S), rows: t.length, done: A.finished(F) };""")
    assert r["done"] and r["eB"] < 0.01 and r["eA"] > 0.2, r
    assert abs(r["c"] - 3) < 0.3, r
    assert r["rows"] == 40 and abs(r["cs"] - 5) < 0.5, r


# ---------- settings, other springs and the scenarios ----------

def test_default_settings_are_the_labs_own(js):
    # an empty link gives the settings the lab always had, and random start 1 is the old run: start weights 1, noise seed 7
    r = js("""const same = (o, inv) => { const a = A.setup(A.runOpts(A.settings(inv ? { pr: 'inv' } : {}))), b = A.setup(o);
        return JSON.stringify([Array.from(a.data.u), Array.from(a.colloc), a.k, a.c, a.lam, Array.from(a.nets[0].w), Array.from(a.nets[0].v)]) === JSON.stringify([Array.from(b.data.u), Array.from(b.colloc), b.k, b.c, b.lam, Array.from(b.nets[0].w), Array.from(b.nets[0].v)]); };
      out = { f: A.settings({}), i: A.settings({ pr: 'inv' }), sf: same({ problem: 'fwd', lam: 1, nd: 10, reach: .36, nc: 60, noise: 0, seed: 7 }), si: same({ problem: 'inv', lam: 1, nd: 15, reach: 1, nc: 60, noise: .05, seed: 7 }, true) };""")
    assert r["f"] == dict(pr="fwd", lamI=4, nc=60, nd=10, reach=0.36, noise=0, cr=1, ca=3, k=225, sd=1), r["f"]
    assert (r["i"]["nd"], r["i"]["reach"], r["i"]["noise"]) == (15, 1, 0.05), r["i"]
    assert r["sf"] and r["si"], r


def test_other_springs_match_ode_solver(js):
    t = np.linspace(0, 1, 41)
    for k in (100, 400, 900):
        sol = solve_ivp(lambda s, y: [y[1], -3 * y[1] - k * y[0]], (0, 1), [1, 0], t_eval=t, rtol=1e-11, atol=1e-12)
        r = js(f"const R = A.setup({{ problem: 'fwd', lam: 1, nd: 41, reach: 1, nc: 5, noise: 0, k: {k}, cr: 0.5 }}); out = {{ u: Array.from(R.data.u), t: Array.from(R.data.t), x: {json.dumps(t.tolist())}.map(q => A.truth(q, R)), col: Array.from(R.colloc) }}")
        assert np.allclose(r["t"], t) and np.max(np.abs(np.array(r["u"]) - sol.y[0])) < 1e-7 and np.max(np.abs(np.array(r["x"]) - sol.y[0])) < 1e-7, k
        assert np.allclose(r["col"], np.linspace(0, 0.5, 5))
    # the same noise is added to every spring
    e = js("const d = k => { const o = { problem: 'fwd', lam: 1, nd: 9, reach: 1, nc: 5, k, seed: 3 }, a = A.setup({ ...o, noise: .1 }).data.u, b = A.setup({ ...o, noise: 0 }).data.u; return Array.from(a, (x, i) => x - b[i]); }; out = [d(225), d(900)]")
    assert np.allclose(e[0], e[1], atol=1e-12) and np.std(e[0]) > 0.03


def test_gradients_with_a_wrong_law_on_another_spring(js):
    r = js("""const P = A.P, R = A.setup({ problem: 'fwd', lam: 1, nd: 8, reach: 1, nc: 9, noise: .1, seed: 3, k: 400, ca: 9, cr: .6 }), net = R.nets[1]; A.train(R, 40);
      const o = A.opts(R, 1), g = P.lossGrad(net, o).g, L = () => P.lossGrad(net, o).L, h = 1e-6; let worst = 0;
      for (const key of ['w', 'b', 'v']) for (const j of [0, 9, 20, 31]) { const x = net[key][j]; net[key][j] = x + h; const a = L(); net[key][j] = x - h; const b = L(); net[key][j] = x; const fd = (a - b) / (2 * h); worst = Math.max(worst, Math.abs(fd - g[key][j]) / Math.max(1e-6, Math.abs(fd) + Math.abs(g[key][j]))); }
      const z = A.at(net, .4, R); out = { worst, r: z.r, by: (z.d2 + 9 * z.du + 400 * z.u) / 400 };""")
    assert r["worst"] < 1e-5 and abs(r["r"] - r["by"]) < 1e-12, r


STARTS = (1, 2, 3, 4, 5)
_runs = {}


def runs(js, jobs):
    """Train every (scenario, version, start) of jobs to the end, several at a time; equal settings are trained once.
    Returns a function run(scenario, version) -> list of five results."""
    settings = js("out = Object.fromEntries(A.SCENARIOS.map(s => [s.key, Object.fromEntries(s.variants.map((v, i) => [v.key, A.settings(A.scenarioSet(s, i))]))]))")
    key = lambda s, v, sd: json.dumps(dict(settings[s][v], sd=sd), sort_keys=True)
    todo = sorted({key(s, v, sd) for s, v in jobs for sd in STARTS} - set(_runs))

    def one(k):
        return k, js(f"""const s = {k}, R = A.setup(A.runOpts(s)), P = A.P; A.train(R, A.STEPS);
          const near = A.at.bind(null, R.nets[R.nets.length - 1]), G = Array.from({{ length: 201 }}, (_, i) => i / 200), t = A.terms(R.nets[R.nets.length - 1], R, R.nets.length - 1);
          out = {{ e: R.nets.map(n => A.exactRMSE(n, R)), d: R.nets.map(n => A.dataRMSE(n, R.data)), c: R.nets[0].cc, Ld: t.Ld, Lr: t.Lr, inside: A.exactRMSE(R.nets[R.nets.length - 1], R, 0, s.cr), after: s.cr < 1 ? A.exactRMSE(R.nets[R.nets.length - 1], R, s.cr, 1) : null,
            atc: Math.max(...Array.from(R.colloc, q => Math.abs(near(q, R).r))), between: Math.max(...G.map(q => Math.abs(near(q, R).r))), peak: P.evalNet(R.nets[R.nets.length - 1], .42)[0] }};""")
    with ThreadPoolExecutor(5) as ex:
        _runs.update(ex.map(one, todo))
    return lambda s, v: [_runs[key(s, v, sd)] for sd in STARTS]


def errs(rs, i):
    return np.array([r["e"][i] for r in rs])


def test_scenarios_points_law_weight_and_checks(js):
    run = runs(js, [("law", "points"), ("law", "both"), ("law", "two"), ("weight", "small"), ("weight", "one"), ("weight", "ten"), ("checks", "two"), ("checks", "six"), ("checks", "many")])
    p, both, two = run("law", "points"), run("law", "both"), run("law", "two")
    assert all(abs(r["e"][0] - r["e"][1]) < 1e-12 and r["d"][0] < 0.005 and r["e"][0] > 0.4 for r in p), p      # the same network, hits the points, runs away
    assert errs(both, 1).max() < 0.05 and errs(both, 0).min() > 0.4 and errs(two, 1).max() < 0.05 and errs(two, 0).min() > 0.4
    small, one, ten = (errs(run("weight", v), 1) for v in ("small", "one", "ten"))
    assert small.min() > 0.12 and one.max() < 0.05 and ten.max() < 0.05 and (small < errs(both, 0) / 2).all(), (small, one, ten)
    c2, c6, c21 = (run("checks", v) for v in ("two", "six", "many"))
    assert all(r["atc"] < 0.005 and r["between"] > 0.5 and r["e"][1] > 0.4 for r in c2), c2                     # almost 0 at both ▲, far off in between
    assert errs(c6, 1).min() > 0.06 and (errs(c6, 1) < errs(c2, 1) / 3).all() and errs(c21, 1).max() < 0.05
    period = 2 * np.pi / np.sqrt(225 - 9 / 4)
    assert int(period / 0.05) == 8 and 2 < 1 / period < 2.5                                                     # “Eight ▲ in every swing”, “more than two swings”


def test_scenarios_where_points_and_noise(js):
    run = runs(js, [("where", "early"), ("where", "mid"), ("points", "five"), ("points", "eight"), ("points", "twelve"), ("noise", "none"), ("noise", "some"), ("noise", "much")])
    early, mid = run("where", "early"), run("where", "mid")
    assert errs(early, 1).min() > 0.25 and all(r["inside"] < 0.005 and r["after"] > 20 * r["inside"] for r in early + mid), (early, mid)
    five, eight, twelve = (run("points", v) for v in ("five", "eight", "twelve"))
    assert errs(five, 0).min() > 0.2 and errs(five, 1).max() < 0.03
    assert (errs(eight, 0) >= 10 * errs(eight, 1)).all() and errs(eight, 0).max() < 0.15 and errs(twelve, 0).max() < 0.03
    assert errs(run("noise", "none"), 0).max() < 0.01 and errs(run("noise", "none"), 1).max() < 0.01
    for v in ("some", "much"):
        q = run("noise", v)
        assert (errs(q, 1) < errs(q, 0)).all() and all(r["d"][1] > r["d"][0] for r in q), (v, q)                # B fits the points worse and is closer to the truth


def test_scenarios_wrong_law_and_faster_springs(js):
    run = runs(js, [("wrong", "right"), ("wrong", "none"), ("wrong", "much"), ("stiff", "soft"), ("stiff", "nine"), ("stiff", "fast")])
    right, c0, c9 = (run("wrong", v) for v in ("right", "none", "much"))
    assert all(r["Ld"] < 2e-4 and r["Lr"] < 1e-3 for r in right), right
    assert all(r["e"][1] > 1.5 * r["e"][0] and r["e"][0] < 0.01 for r in c0 + c9) and errs(c9, 1).min() > 0.06, (c0, c9)
    truth = js("out = A.P.truth(.42)")
    assert all(r["peak"] < 0.85 * truth for r in c9) and all(r["Ld"] > 5 * q["Ld"] and r["Lr"] > 5 * q["Lr"] for r, q in zip(c9, right))
    soft, nine, fast = (errs(run("stiff", v), 1) for v in ("soft", "nine", "fast"))
    assert soft.max() < 0.003 and nine.max() < 0.05 and fast.min() > 0.12, (soft, nine, fast)
    swings = [np.sqrt(k - 9 / 4) / (2 * np.pi) for k in (100, 225, 900)]
    assert 1.4 < swings[0] < 1.6 and 2 < swings[1] < 2.5 and 4.6 < swings[2] < 5, swings


def best_c(js, n, noise, seeds):
    """The damping whose exact motion fits each noisy data set best, without a network (closed form of the motion, NumPy grid)."""
    c = np.arange(0, 8.0001, 0.01)
    data = js(f"out = {json.dumps(list(seeds))}.map(s => Array.from(A.P.data({n}, 1, {noise}, s).u))")
    t = np.linspace(0, 1, n)[:, None]
    d = c / 2; w = np.sqrt(225 - d * d)
    U = np.exp(-d * t) * (np.cos(w * t) + d / w * np.sin(w * t))
    return np.array([c[np.argmin(((U - np.array(u)[:, None]) ** 2).sum(0))] for u in data])


def test_scenarios_unknown_damping(js):
    run = runs(js, [("damp", "none"), ("damp", "some"), ("damp", "much"), ("more", "five"), ("more", "fifteen"), ("more", "thirty")])
    off = lambda s, v: np.array([abs(r["c"] - 3) for r in run(s, v)])
    assert off("damp", "none").max() <= 0.06 and off("damp", "some").max() < 0.45 and off("damp", "much").max() > 0.5
    assert off("damp", "none").mean() < off("damp", "some").mean() < off("damp", "much").mean()
    C = {v: np.array([r["c"] for r in run("more", v)]) for v in ("five", "fifteen", "thirty")}
    assert np.ptp(C["five"]) > 1 and np.ptp(C["thirty"]) < np.ptp(C["fifteen"]) < np.ptp(C["five"]), C
    assert off("more", "thirty").mean() < off("more", "fifteen").mean() < off("more", "five").mean(), C
    # the network ends near the best fit without a network when there are enough points (tutorial, “How sure is the answer?”)
    for v, n in (("fifteen", 15), ("thirty", 30)):
        b = best_c(js, n, 0.1, range(7, 12))
        assert np.max(np.abs(b - C[v])) < 0.2, (v, b, C[v])
    assert np.allclose(np.round(C["fifteen"], 2), [2.59, 2.92, 2.32, 2.93, 3.41], atol=0.02), C["fifteen"]       # the numbers the lesson tells the reader to expect


def test_spread_of_the_damping(js):
    # the lesson “How sure is the answer?”: 200 data sets, spread close to 1/√N from 15 to 30 points
    sd = {}
    for n in (5, 15, 30):
        b = best_c(js, n, 0.1, range(1, 201)); sd[n] = b.std(ddof=1)
        assert abs(b.mean() - 3) < 0.15, (n, b.mean())
    assert abs(sd[5] - 0.98) < 0.01 and abs(sd[15] - 0.36) < 0.01 and abs(sd[30] - 0.26) < 0.01, sd
    assert abs(sd[15] / np.sqrt(2) - sd[30]) < 0.02, sd


def test_numbers_named_in_the_tutorial(js):
    # full training with settings no scenario has: a weak wrong law, a fast spring with 60 checks, λ = 0.1
    cases = ["{ lam: 2, nc: 21, nd: 20, reach: 1, ca: 9 }", "{ lam: 4, nc: 60, k: 900 }", "{ lam: 3, nc: 21 }"]
    with ThreadPoolExecutor(3) as ex:
        weak, fast, tenth = ex.map(lambda s: js(f"const R = A.setup(A.runOpts(A.settings({s}))); A.train(R, A.STEPS); out = R.nets.map(n => A.exactRMSE(n, R))"), cases)
    assert weak[1] < 0.01 and fast[1] > 0.1 and 0.05 < tenth[1] < 0.11, (weak, fast, tenth)
