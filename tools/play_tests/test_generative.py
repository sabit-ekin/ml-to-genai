"""Diffusion and generative lab (site/js/play/generative-algo.js) against closed forms, NumPy, SciPy and scikit-learn 1.4."""
import json, os, subprocess, warnings
import numpy as np
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} vs {b.shape}"
    err = np.max(np.abs(a - b))
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def test_oracle_score_vs_finite_differences(js):
    r = js("""
const X = A.target('moons', 40, 3), P = [[0.3, -0.2], [1.1, 0.4], [-0.7, 0.9], [0.05, 0.02]], h = 1e-5, out_ = [];
for (const [ab, bw] of [[0.999, 0], [0.9, 0], [0.5, 0], [0.05, 0], [0.97, 0.15], [0.4, 0.3]]) for (const x of P) {
  const s = A.mixScore(X, ab, bw, x).score;
  const fd = [0, 1].map(j => { const a = x.slice(), b = x.slice(); a[j] += h; b[j] -= h; return (A.mixLogDensity(X, ab, bw, a) - A.mixLogDensity(X, ab, bw, b)) / (2 * h); });
  out_.push({ab, bw, x, s, fd, logp: A.mixLogDensity(X, ab, bw, x)});
}
out = {X, rows: out_};""")
    X = np.array(r["X"])
    for row in r["rows"]:
        ab, bw, x = row["ab"], row["bw"], np.array(row["x"])
        s2 = ab * bw ** 2 + 1 - ab
        d2 = np.sum((x - np.sqrt(ab) * X) ** 2, axis=1)
        logp = logsumexp(-d2 / (2 * s2)) - np.log(len(X)) - np.log(2 * np.pi * s2)
        close(row["logp"], logp, 1e-9, f"log density of the noised mixture (abar={ab}, h={bw})")
        close(row["s"], row["fd"], 2e-4 * max(1, np.max(np.abs(row["s"]))), f"score vs finite differences (abar={ab}, h={bw})")


def test_one_atom_score_closed_form(js):
    r = js("""const mu = [0.7, -1.2], out_ = [];
for (const ab of [0.99, 0.6, 0.1]) for (const x of [[0.2, 0.3], [-1, 2]]) out_.push({ab, x, s: A.mixScore([mu], ab, 0, x).score, e: A.scoreModel('oracle', {X: [mu]}).eps(x, ab)});
out = out_;""")
    mu = np.array([0.7, -1.2])
    for row in r:
        ab, x = row["ab"], np.array(row["x"])
        want = -(x - np.sqrt(ab) * mu) / (1 - ab)
        close(row["s"], want, 1e-12, f"one-atom score at abar={ab}")
        close(row["e"], -np.sqrt(1 - ab) * want, 1e-12, "eps = -sqrt(1 - abar) * score")


def test_schedule_identities(js):
    for kind in ["linear", "cosine"]:
        for T in [50, 1000]:
            r = js(f"const s = A.schedule({T}, '{kind}'); out = {{beta: s.beta, alpha: s.alpha, abar: s.abar, post: s.post, c: [3, {T // 2}, {T}].map(t => A.stepCoef(s, t, t - 1))}};")
            beta = np.array(r["beta"])
            t = np.arange(T + 1)
            if kind == "linear":
                want = np.r_[0, np.linspace(1e-4 * 1000 / T, 0.02 * 1000 / T, T)]
            else:
                f = np.cos(((t / T + 0.008) / 1.008) * np.pi / 2) ** 2
                want = np.r_[0, np.minimum(1 - f[1:] / f[:-1], 0.999)]
            close(beta, np.minimum(want, 0.999), 1e-12, f"{kind} T={T} betas")
            abar = np.cumprod(1 - beta)
            close(r["abar"], abar, 1e-12, f"{kind} T={T}: abar_t = prod alpha_s")
            assert r["abar"][-1] < 1e-3, f"{kind} T={T}: abar_T = {r['abar'][-1]} is not near pure noise"
            post = np.r_[0, (1 - abar[:-1]) / (1 - abar[1:]) * beta[1:]]
            close(r["post"], post, 1e-12, f"{kind} T={T}: posterior variance")
            for c in r["c"]:
                tt = c["t"]
                close([c["alpha"], c["beta"], c["sigma"] ** 2], [1 - beta[tt], beta[tt], post[tt]], 1e-9, f"{kind} T={T}: unskipped step coefficients at t={tt}")


def test_ddpm_mean_is_posterior_mean(js):
    # with the true eps, the DDPM update mean equals the mean of q(x_{t-1} | x_t, x_0)
    r = js("""const s = A.schedule(200, 'cosine'), x0 = [0.8, -0.4], ep = [0.3, 1.1], rows = [];
for (const t of [1, 5, 60, 199]) { const ab = s.abar[t], xt = A.noisy(x0, ep, ab), c = A.stepCoef(s, t, t - 1);
  rows.push({t, xt, m: A.reverseStep('ddpm', c, xt, ep, [0, 0]).x, ab, abp: s.abar[t - 1], b: s.beta[t], a: s.alpha[t]}); }
out = rows;""")
    x0 = np.array([0.8, -0.4])
    for row in r:
        xt, ab, abp, b, a = np.array(row["xt"]), row["ab"], row["abp"], row["b"], row["a"]
        mu = np.sqrt(abp) * b / (1 - ab) * x0 + np.sqrt(a) * (1 - abp) / (1 - ab) * xt
        close(row["m"], mu, 1e-9, f"posterior mean at t={row['t']}")


def test_forward_noising_monte_carlo(js):
    # run the one-step chain x_t = sqrt(alpha_t) x_{t-1} + sqrt(beta_t) eps and compare with q(x_t | x_0) = N(sqrt(abar_t) x0, (1 - abar_t) I)
    r = js("""const s = A.schedule(100, 'linear'), r = M.rng(5), x0 = [1.2, -0.6], N = 20000, ts = [10, 40, 100], acc = {};
for (const t of ts) acc[t] = [[], []];
for (let n = 0; n < N; n++) { let x = x0.slice();
  for (let t = 1; t <= 100; t++) { x = [Math.sqrt(s.alpha[t]) * x[0] + Math.sqrt(s.beta[t]) * r.normal(), Math.sqrt(s.alpha[t]) * x[1] + Math.sqrt(s.beta[t]) * r.normal()]; if (acc[t]) { acc[t][0].push(x[0]); acc[t][1].push(x[1]); } } }
const one = ts.map(t => { const a = []; for (let n = 0; n < N; n++) a.push(A.noisy(x0, [r.normal(), r.normal()], s.abar[t])[0]); return a; });
out = {abar: ts.map(t => s.abar[t]), chain: ts.map(t => acc[t]), one};""")
    x0 = np.array([1.2, -0.6])
    for k, ab in enumerate(r["abar"]):
        for name, arr in [("chain", np.array(r["chain"][k])), ("closed form", np.array([r["one"][k]]))]:
            m, v = arr.mean(axis=1), arr.var(axis=1)
            n = arr.shape[1]
            want_m = np.sqrt(ab) * x0[: len(m)]
            assert np.all(np.abs(m - want_m) < 5 * np.sqrt((1 - ab) / n)), f"{name}: mean {m} vs {want_m}"
            assert np.all(np.abs(v - (1 - ab)) < 5 * (1 - ab) * np.sqrt(2 / n)), f"{name}: variance {v} vs {1 - ab}"


def test_trajectory_rebuilds_from_stored_numbers(js):
    # the Inspector rebuilds x_{t-1} from the stored eps, z and coefficients: check that against the stored path
    for sampler in ["ddpm", "ddim"]:
        r = js(f"""const X = A.target('ring', 60, 2), s = A.schedule(100, 'linear');
const res = A.sample({{sch: s, steps: 25, N: 12, seed: 4, sampler: '{sampler}', model: A.scoreModel('smooth', {{X, h: 0.1}})}});
out = {{ts: res.ts, path: res.path, eps: res.eps, zs: res.zs, abar: s.abar}};""")
        abar = np.array(r["abar"])
        for k in range(len(r["ts"]) - 1):
            t, s = r["ts"][k], r["ts"][k + 1]
            x, e, z, nxt = (np.array(r[key][k]) for key in ("path", "eps", "zs", "path"))
            nxt = np.array(r["path"][k + 1])
            al = abar[t] / abar[s]
            be = 1 - al
            if sampler == "ddpm":
                sig = np.sqrt((1 - abar[s]) / (1 - abar[t]) * be)
                want = (x - be / np.sqrt(1 - abar[t]) * e) / np.sqrt(al) + sig * z
            else:
                x0 = (x - np.sqrt(1 - abar[t]) * e) / np.sqrt(abar[t])
                want = np.sqrt(abar[s]) * x0 + np.sqrt(1 - abar[s]) * e
            close(nxt, want, 1e-10, f"{sampler} step t={t} -> {s}")
        assert r["ts"][0] == 100 and r["ts"][-1] == 0, "timesteps run from T to 0"


def test_ddim_deterministic_and_inverts(js):
    r = js("""const X = A.target('moons', 80, 6), s = A.schedule(200, 'linear'), mdl = A.scoreModel('smooth', {X, h: 0.25});
const xT = M.rng(9); const start = Array.from({length: 20}, () => [xT.normal(), xT.normal()]);
const a = A.sample({sch: s, steps: 50, N: 20, seed: 1, sampler: 'ddim', model: mdl, xT: start}).final;
const b = A.sample({sch: s, steps: 50, N: 20, seed: 2, sampler: 'ddim', model: mdl, xT: start}).final;
const c = A.sample({sch: s, steps: 50, N: 20, seed: 1, sampler: 'ddpm', model: mdl, xT: start}).final;
const d = A.sample({sch: s, steps: 50, N: 20, seed: 2, sampler: 'ddpm', model: mdl, xT: start}).final;
const x0 = X.slice(0, 20), inv = A.ddimInvert(mdl, s, 200, x0), back = A.sample({sch: s, steps: 200, N: 20, seed: 3, sampler: 'ddim', model: mdl, xT: inv}).final;
out = {a, b, c, d, x0, back};""")
    assert r["a"] == r["b"], "DDIM (eta = 0) should not depend on the noise seed"
    assert np.max(np.abs(np.array(r["c"]) - np.array(r["d"]))) > 1e-3, "DDPM should depend on the noise seed"
    close(r["back"], r["x0"], 0.03, "DDIM inversion then DDIM sampling returns the starting points")


def test_oracle_memorizes_smoothed_does_not(js):
    r = js("""const X = A.target('moons', 200, 1), s = A.schedule(100, 'linear'), out_ = {};
for (const [k, h] of [['oracle', 0], ['smooth', 0.15]]) { const res = A.sample({sch: s, steps: 100, N: 200, seed: 3, sampler: 'ddpm', model: A.scoreModel(k, {X, h})});
  out_[k] = A.nearestDist(res.final, X).map(o => o.d); }
out_.fresh = A.nearestDist(A.target('moons', 200, 77), X).map(o => o.d);
out = out_;""")
    med = {k: float(np.median(v)) for k, v in r.items()}
    assert med["oracle"] < 0.3 * med["fresh"], f"exact oracle should copy training points: median nearest distance {med}"
    assert med["smooth"] > 0.8 * med["fresh"], f"smoothed oracle should not copy: {med}"


def test_gmm_em_vs_sklearn(js):
    for K, steps in [(3, 1), (5, 1), (5, 12), (8, 25)]:
        r = js(f"""const X = A.target('ring', 200, 4); const g0 = A.gmmInit(X, {K}, 2); let g = g0;
for (let i = 0; i < {steps}; i++) g = A.gmmStep(X, g, 1e-6);
out = {{X, g0, g, ll: A.gmmLogLik(X, g)}};""")
        X = np.array(r["X"])
        g0 = r["g0"]
        sk = GaussianMixture(K, covariance_type="full", reg_covar=1e-6, max_iter=steps, tol=0, weights_init=g0["weights"],
                             means_init=g0["means"], precisions_init=np.linalg.inv(np.array(g0["covs"])), random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sk.fit(X)
        close(r["g"]["weights"], sk.weights_, 1e-9, f"K={K}, {steps} EM steps: weights")
        close(r["g"]["means"], sk.means_, 1e-9, f"K={K}, {steps} EM steps: means")
        close(r["g"]["covs"], sk.covariances_, 1e-9, f"K={K}, {steps} EM steps: covariances")
        close(r["ll"], sk.score(X), 1e-9, f"K={K}: mean log-likelihood")
    # samples drawn from a component follow that component
    r = js("""const g = {weights: [0.3, 0.7], means: [[-1, 0], [1, 0.5]], covs: [[[0.04, 0.01], [0.01, 0.09]], [[0.25, -0.1], [-0.1, 0.16]]]};
const S = A.gmmSample(g, A.noiseBank(40000, 3)); out = {x: S.map(s => s.x), c: S.map(s => s.comp)};""")
    x, c = np.array(r["x"]), np.array(r["c"])
    assert abs(np.mean(c == 0) - 0.3) < 0.01, f"component 0 share {np.mean(c == 0)}"
    close(np.cov(x[c == 1].T), [[0.25, -0.1], [-0.1, 0.16]], 0.01, "component 1 sample covariance")
    close(x[c == 0].mean(axis=0), [-1, 0], 0.01, "component 0 sample mean")


def test_kde_sampling_and_density(js):
    for h in [0.05, 0.3]:
        r = js(f"""const X = A.target('swiss', 150, 5), S = A.kdeSample(X, {h}, A.noiseBank(60000, 8));
out = {{X, S: S.map(s => s.x), src: S.slice(0, 50).map(s => s.src), d: [[0.1, 0.2], [-1, 1], [1.5, -0.3]].map(x => A.kdeLogDensity(X, {h}, x))}};""")
        X, S = np.array(r["X"]), np.array(r["S"])
        want = np.cov(X.T, bias=True) + h * h * np.eye(2)
        close(np.cov(S.T), want, 0.02, f"KDE sample covariance = data covariance + h^2 I (h={h})")
        kd = KernelDensity(bandwidth=h).fit(X)
        close(r["d"], kd.score_samples(np.array([[0.1, 0.2], [-1, 1], [1.5, -0.3]])), 1e-9, f"KDE log density (h={h})")


def test_mlp_gradients_vs_finite_differences(js):
    for act in ["tanh", "silu", "lrelu"]:
        r = js("""const net = A.mlp([3, 5, 4, 2], 'ACT', 3), x = [0.3, -0.7, 0.45], c = [0.8, -1.3];
const L = () => { const o = net.forward(x); return c[0] * o[0] + c[1] * o[1]; };
net.zero(); L(); const dx = net.backward(c); const h = 1e-6, rows = [];
for (let l = 0; l < 3; l++) for (const i of [0, 3, 7]) { if (i >= net.W[l].length) continue; const w0 = net.W[l][i]; net.W[l][i] = w0 + h; const a = L(); net.W[l][i] = w0 - h; const b = L(); net.W[l][i] = w0; rows.push([net.gW[l][i], (a - b) / (2 * h)]); }
for (let l = 0; l < 3; l++) { const b0 = net.b[l][1]; net.b[l][1] = b0 + h; const a = L(); net.b[l][1] = b0 - h; const b = L(); net.b[l][1] = b0; rows.push([net.gb[l][1], (a - b) / (2 * h)]); }
const fx = [0, 1, 2].map(j => { const xa = x.slice(); xa[j] += h; const xb = x.slice(); xb[j] -= h; const fa = net.forward(xa), fb = net.forward(xb); return ((c[0] * fa[0] + c[1] * fa[1]) - (c[0] * fb[0] + c[1] * fb[1])) / (2 * h); });
out = {rows, dx, fx};""".replace("ACT", act))
        rows = np.array(r["rows"])
        close(rows[:, 0], rows[:, 1], 1e-6, f"{act}: parameter gradients")
        close(r["dx"], r["fx"], 1e-6, f"{act}: input gradients")


def test_vae_loss_gradients(js):
    r = js("""const v = A.vae({seed: 2, beta: 0.7}), x = [0.9, -0.4], eps = [0.35, -1.1], h = 1e-6, rows = [];
for (let k = 0; k < 30; k++) v.step(A.target('ring', 50, 1));   // move away from the initialization
v.E.zero(); v.Dn.zero(); const e = v.lossAt(x, eps, true);
const f = () => v.lossAt(x, eps, false).loss;
for (const [net, name] of [[v.E, 'E'], [v.Dn, 'D']]) for (let l = 0; l < 3; l++) for (const i of [0, 5, 11]) { if (i >= net.W[l].length) continue; const w0 = net.W[l][i]; net.W[l][i] = w0 + h; const a = f(); net.W[l][i] = w0 - h; const b = f(); net.W[l][i] = w0; rows.push([net.gW[l][i], (a - b) / (2 * h)]); }
const s2 = v.sx * v.sx;
out = {rows, e: {mu: e.mu, lv: e.lv, z: e.z, xh: e.xh, rec: e.rec, kl: e.kl, loss: e.loss, elbo: e.elbo}, s2, beta: v.beta, x, eps};""")
    rows = np.array(r["rows"])
    close(rows[:, 0], rows[:, 1], 2e-5 * max(1, np.max(np.abs(rows[:, 1]))), "VAE parameter gradients (reparameterization)")
    e, s2, beta, x, eps = r["e"], r["s2"], r["beta"], np.array(r["x"]), np.array(r["eps"])
    mu, lv = np.array(e["mu"]), np.array(e["lv"])
    close(e["z"], mu + np.exp(0.5 * lv) * eps, 1e-12, "z = mu + sigma * eps")
    kl = 0.5 * np.sum(mu ** 2 + np.exp(lv) - 1 - lv)
    rec = np.sum((np.array(e["xh"]) - x) ** 2) / (2 * s2)
    close([e["kl"], e["rec"], e["loss"], e["elbo"]], [kl, rec, rec + beta * kl, -rec - np.log(2 * np.pi * s2) - kl], 1e-10, "KL, reconstruction, objective and ELBO")


def test_gan_generator_gradient(js):
    for loss in ["ns", "mm"]:
        r = js(f"""const g = A.gan({{seed: 3, loss: '{loss}'}}), X = A.target('ring', 80, 1);
for (let k = 0; k < 40; k++) g.step(X, 1);
const x = [0.4, -0.9], e = g.genGrad(x), h = 1e-6;
const fd = [0, 1].map(j => {{ const a = x.slice(), b = x.slice(); a[j] += h; b[j] -= h; return (g.genGrad(a).lossG - g.genGrad(b).lossG) / (2 * h); }});
out = {{grad: e.grad, fd, D: e.D, d: g.d(x), lossG: e.lossG}};""")
        close(r["grad"], r["fd"], 1e-6, f"{loss}: generator loss gradient at a fake point")
        want = -np.log(r["D"]) if loss == "ns" else np.log(1 - r["D"])
        close(r["lossG"], want, 1e-9, f"{loss}: generator loss value")
        close(r["D"], r["d"], 1e-12, "D(x) is the sigmoid of the logit")


def test_energy_distance_and_modes(js):
    r = js("""const a = A.target('ring', 120, 1), b = A.target('moons', 90, 2); out = {a, b, e: A.energy(a, b), z: A.energy(a, a), m: A.ringModes(A.target('ring', 400, 9)), c: A.ringModes(A.target('ring', 400, 9).filter((x) => x[0] > 0.5))};""")
    a, b = np.array(r["a"]), np.array(r["b"])
    want = 2 * cdist(a, b).mean() - cdist(a, a).mean() - cdist(b, b).mean()
    close(r["e"], want, 1e-12, "energy distance (V-statistic)")
    close(r["z"], 0, 1e-12, "energy distance of a sample with itself")
    assert r["m"]["covered"] == 8 and r["m"]["quality"] > 0.97, f"a fresh ring sample covers all modes: {r['m']}"
    assert r["c"]["covered"] == 3, f"right-hand points only cover 3 modes: {r['c']}"


def test_copies_metric_at_page_defaults(js):
    # the page's defaults (ring, 300 points, T = 200, cosine, 200 DDPM steps): the exact oracle copies, the smoothed one does not
    r = js("""const X = A.target('ring', 300, 1), s = A.schedule(200, 'cosine'), out_ = {fresh: A.copies(A.target('ring', 300, 5001), X)};
for (const [k, h] of [['oracle', 0], ['smooth', 0.12]]) out_[k] = A.copies(A.sample({sch: s, steps: 200, N: 300, seed: 38, sampler: 'ddpm', model: A.scoreModel(k, {X, h})}).final, X);
const nd = A.nearestDist([[0, 0], [1.5, 0.004]], [[0, 0.02], [1.5, 0]]); out_.nd = nd.map(o => o.d); out_.c = A.copies([[0, 0], [1.5, 0.004]], [[0, 0.02], [1.5, 0]]);
out = out_;""")
    assert r["oracle"] > 2 * r["fresh"] + 0.05, f"exact oracle copies {r['oracle']:.2f} vs fresh data {r['fresh']:.2f}"
    assert r["smooth"] < 2 * r["fresh"] + 0.05, f"smoothed oracle copies {r['smooth']:.2f} vs fresh data {r['fresh']:.2f}"
    close(r["nd"], [0.02, 0.004], 1e-12, "nearest distances")
    close(r["c"], 0.5, 1e-12, "share within 0.01")


# ---------- the explain modes (Detective, Step by step, Showdown, Guess first) ----------

def test_step_parts_add_up_to_the_stored_step(js):
    # the "adds up" view: keep + remove + noise = the next point the sampler stored, for both samplers, with and without skipped steps
    for sampler in ["ddpm", "ddim"]:
        for kind, T, steps in [("cosine", 200, 200), ("linear", 100, 25), ("cosine", 50, 3)]:
            r = js(f"""const X = A.target('spiral', 80, 4), s = A.schedule({T}, '{kind}');
const res = A.sample({{sch: s, steps: {steps}, N: 6, seed: 2, sampler: '{sampler}', model: A.scoreModel('smooth', {{X, h: 0.12}})}});
const rows = [];
for (let k = 0; k + 1 < res.ts.length; k++) for (let i = 0; i < 6; i++) rows.push(Object.assign({{t: res.ts[k], s: res.ts[k + 1], x: res.path[k][i], e: res.eps[k][i], z: res.zs[k][i], nx: res.path[k + 1][i], x0: res.x0s[k][i]}}, A.stepParts('{sampler}', res.coef[k], res.path[k][i], res.eps[k][i], res.zs[k][i])));
out = {{rows, abar: s.abar}};""")
            abar = np.array(r["abar"])
            for row in r["rows"]:
                t, s = row["t"], row["s"]
                x, e, z = np.array(row["x"]), np.array(row["e"]), np.array(row["z"])
                parts = np.array(row["keep"]) + np.array(row["remove"]) + np.array(row["noise"])
                close(parts, row["sum"], 1e-12, "keep + remove + noise = sum")
                close(row["sum"], row["nx"], 1e-10, f"{sampler} {kind} T={T}: the parts add up to the stored x_{s} (from t={t})")
                close(np.array(row["keep"]) + np.array(row["remove"]), row["mean"], 1e-12, "mean = keep + remove")
                al = abar[t] / abar[s]
                be = 1 - al
                x0 = (x - np.sqrt(1 - abar[t]) * e) / np.sqrt(abar[t])
                close(row["x0"], x0, 1e-10, "x0 hat")
                if sampler == "ddpm":
                    close([row["k1"], row["k2"], row["sigma"]], [1 / np.sqrt(al), -be / np.sqrt(al) / np.sqrt(1 - abar[t]), np.sqrt((1 - abar[s]) / (1 - abar[t]) * be)], 1e-10, "DDPM coefficients")
                    close(row["noise"], row["sigma"] * z, 1e-12, "fresh noise = sigma z")
                    # the DDPM mean is the posterior mean of q(x_s | x_t, x0^): a x0^ + b x_t
                    a, b = np.sqrt(abar[s]) * be / (1 - abar[t]), np.sqrt(al) * (1 - abar[s]) / (1 - abar[t])
                    close([row["post"]["a"], row["post"]["b"]], [a, b], 1e-10, "posterior-mean coefficients")
                    close(row["mean"], a * x0 + b * x, 1e-9, f"DDPM mean = posterior mean (t={t} -> {s})")
                else:
                    close(row["noise"], [0, 0], 1e-15, "DDIM adds no fresh noise")
                    close(row["mean"], np.sqrt(abar[s]) * x0 + np.sqrt(1 - abar[s]) * e, 1e-10, "DDIM = sqrt(abar_s) x0^ + sqrt(1 - abar_s) eps")


def test_forward_parts_add_up(js):
    r = js("""const s = A.schedule(200, 'cosine'), rows = [];
for (const t of [0, 1, 37, 120, 200]) rows.push(Object.assign({t, ab: s.abar[t], xt: A.noisy([0.9, -1.3], [0.4, 1.7], s.abar[t])}, A.fwdParts([0.9, -1.3], [0.4, 1.7], s.abar[t])));
out = rows;""")
    x0, eps = np.array([0.9, -1.3]), np.array([0.4, 1.7])
    for row in r:
        ab = row["ab"]
        close([row["a"], row["b"]], [np.sqrt(ab), np.sqrt(1 - ab)], 1e-12, f"forward coefficients at t={row['t']}")
        close(np.array(row["signal"]) + np.array(row["noise"]), row["sum"], 1e-12, "signal + noise = x_t")
        close(row["sum"], np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps, 1e-12, f"x_t at t={row['t']}")
        close(row["sum"], row["xt"], 1e-12, "the same x_t the Classic view draws")
        assert row["a"] ** 2 + row["b"] ** 2 - 1 < 1e-12, "signal and noise variances add to 1"


def test_showdown_pair_stats(js):
    # Showdown compares two runs from the same x_T: paired endpoint distances, their mean and the share farther than 0.25
    for kind, other in [("sampler", "ddim"), ("steps", None), ("score", None)]:
        r = js(f"""const X = A.target('ring', 120, 1), s = A.schedule(200, 'cosine'), mdl = A.scoreModel('smooth', {{X, h: 0.12}});
const a = A.sample({{sch: s, steps: 60, N: 80, seed: 5, zseed: 9, sampler: 'ddpm', model: mdl}});
const bm = '{kind}' === 'score' ? A.scoreModel('oracle', {{X}}) : mdl;
const b = A.sample({{sch: s, steps: '{kind}' === 'steps' ? 10 : 60, N: 80, seed: 5, zseed: 9, sampler: '{kind}' === 'sampler' ? 'ddim' : 'ddpm', model: bm, xT: a.path[0]}});
out = {{a: a.final, b: b.final, a0: a.path[0], b0: b.path[0], st: A.pairStats(a.final, b.final, 0.25)}};""")
        close(r["a0"], r["b0"], 1e-15, f"{kind}: both runs start from the same noise")
        d = np.linalg.norm(np.array(r["a"]) - np.array(r["b"]), axis=1)
        close(r["st"]["d"], d, 1e-12, f"{kind}: paired distances")
        close([r["st"]["mean"], r["st"]["far"]], [d.mean(), np.mean(d > 0.25)], 1e-12, f"{kind}: mean distance and share apart")
    r = js("out = A.pairStats([[0, 0], [1, 1], [2, 0]], [[0, 0.3], [1, 1], [2, 0.1]], 0.2);")
    close(r["d"], [0.3, 0, 0.1], 1e-12, "pair distances by hand")
    close([r["mean"], r["far"]], [0.4 / 3, 1 / 3], 1e-12, "mean and share by hand")


def test_guess_options(js):
    r = js("""const X = A.target('ring', 200, 1), s = A.schedule(200, 'cosine');
const res = A.sample({sch: s, steps: 50, N: 300, seed: 38, sampler: 'ddim', model: A.scoreModel('smooth', {X, h: 0.12})});
const qs = [3, 17, 120, 299].map((i, k) => Object.assign({i}, A.guessOptions(res.final, i, 100 + k, 0.5)));
out = {qs, finals: res.final, again: A.guessOptions(res.final, 17, 101, 0.5), few: A.guessOptions([[0, 0], [0.1, 0], [3, 3]], 1, 4, 0.5)};""")
    F = np.array(r["finals"])
    for q in r["qs"]:
        O = np.array(q["opts"])
        assert len(q["opts"]) == 4 and len(set(q["ids"])) == 4, f"four different options: {q['ids']}"
        assert q["ids"][q["answer"]] == q["i"], "the answer slot holds the asked particle"
        close(O[q["answer"]], F[q["i"]], 1e-15, "the right option is that particle's endpoint")
        close(O, F[q["ids"]], 1e-15, "every option is the endpoint of its particle")
        D = np.linalg.norm(O[:, None] - O[None], axis=2) + np.eye(4) * 9
        assert D.min() >= 0.5, f"options are at least 0.5 apart on the ring: {D.min():.3f}"
    assert r["again"]["ids"] == r["qs"][1]["ids"], "the same seed gives the same question"
    assert len(r["few"]["ids"]) == 3 and r["few"]["ids"][r["few"]["answer"]] == 1, "with three particles there are three options"


# ---------- the scenarios: what their texts say, for five random starts (the page opens seed 1) ----------
SCN = """const FIVE = [1, 2, 3, 4, 5], pick = r => ({ E: r.E, copies: r.copies, off: r.off, inside: r.inside, modes: r.modes, ll: r.ll, miss: r.miss, far: r.far, len: r.len });
const S = (key, i, seed) => { A.SCN_DEF.seed = seed; return A.scenarioResult(A.scenario(key), i); }, all = (key, n) => FIVE.map(q => Array.from({ length: n }, (_, i) => pick(S(key, i, q))));
"""


def table(js, key, n):
    return js(SCN + f"out = all('{key}', {n});")


def test_scenarios_are_well_formed(js):
    r = js("out = { L: A.SCENARIOS, D: A.SCN_DEF, none: A.scenario('nope'), M: Object.keys(A.MEASURES), S: A.SCENARIOS.map(s => s.variants.map((_, i) => A.scenarioSet(s, i))) };")
    assert len(r["L"]) == 9 and len({s["key"] for s in r["L"]}) == 9 and r["none"] is None and r["D"]["seed"] == 1
    for s, sets in zip(r["L"], r["S"]):
        assert 2 <= len(s["variants"]) <= 4 and len({v["key"] for v in s["variants"]}) == len(s["variants"]) and s["watch"] and all(v["see"] for v in s["variants"])
        assert s["main"] in r["M"] and set(s["bars"]) <= set(r["M"]), s["key"]
        assert len({repr(sorted(a.items())) for a in sets}) == len(sets), f"{s['key']}: all versions differ"
        for a in sets:                       # the versions share the points and the start, and use only settings the lab has
            assert set(a) == set(r["D"]) and all(a[k] == sets[0][k] for k in ("t", "n", "seed")), s["key"]


def test_scenario_copy(js):
    for tiny, fair, huge in table(js, "copy", 3):
        assert 0.36 < tiny["copies"] < 0.45, "a tiny nudge: about 4 in 10 are near copies"
        assert fair["copies"] < 0.05 and huge["copies"] < 0.02, "a fair and a huge nudge: few copies"
        assert tiny["off"] < fair["off"] < huge["off"] and huge["off"] > 0.15, "the larger the nudge, the farther from the lines of the face"
    # lesson 1 prints the scores of seed 1 only. The blur does not score worse for every start: with seed 4 it scores
    # better than the fair nudge (0.031 against 0.037), so no text may say that it always does.
    tiny, fair, huge = table(js, "copy", 3)[0]
    assert huge["E"] > 1.9 * fair["E"] and abs(tiny["E"] - fair["E"]) < 0.002, "seed 1: the blur scores worst, and the tiny nudge scores almost as well as the fair one"
    y = js("out = [1, 2, 3, 4, 5].map(q => { A.SCN_DEF.seed = q; const y = A.yardstick(A.scenarioSet(A.scenario('copy'), 1)); return y.copies; });")
    f = [r[1]["copies"] for r in table(js, "copy", 3)]
    assert all(a <= b + 1e-12 for a, b in zip(f, y)), f"no more near copies than fresh points of the true face: {f} vs {y}"


def test_scenario_clouds(js):
    T = table(js, "clouds", 3)
    for one, three, eight in T:
        assert one["inside"] < 0.12 and three["inside"] < 0.3 and one["inside"] < three["inside"] < eight["inside"]
    assert T[0][2]["inside"] > 0.97, "with the start of the page nearly all points land in a group"
    assert [round(r[2]["inside"], 2) for r in T].count(0.85) == 1 and sum(r[2]["inside"] < 0.95 for r in T) == 1, "one unlucky start in five: 85%"


def test_clouds_against_sklearn_and_closed_form(js):
    r = js("""const D = A.dataOf(A.scenarioSet(A.scenario('clouds'), 2)); out = { X: D.X, Y: D.Xe, F: Array.from({ length: 12 }, (_, k) => { const f = A.gmmFit(D.X, k + 1, 1); return { g: f.g, tr: f.ll, te: A.gmmLogLik(D.Xe, f.g) }; }) };""")
    X, Y, one = np.array(r["X"]), np.array(r["Y"]), r["F"][0]["g"]
    close(one["means"][0], X.mean(0), 1e-9, "one cloud: its center is the average of the points")
    close(one["covs"][0], np.cov(X.T, bias=True) + 1e-6 * np.eye(2), 1e-9, "one cloud: its spread is that of the points")
    for K in (1, 3, 8, 12):
        g = r["F"][K - 1]["g"]
        m = GaussianMixture(K, covariance_type="full")
        m.weights_, m.means_, m.covariances_ = np.array(g["weights"]), np.array(g["means"]), np.array(g["covs"])
        m.precisions_cholesky_ = np.array([np.linalg.cholesky(np.linalg.inv(c)) for c in m.covariances_])
        close([r["F"][K - 1]["tr"], r["F"][K - 1]["te"]], [m.score(X), m.score(Y)], 1e-9, f"K = {K}: log-likelihood per point against scikit-learn")
    te, tr = [f["te"] for f in r["F"]], [f["tr"] for f in r["F"]]
    assert int(np.argmax(te)) + 1 == 8 and tr[11] > tr[7] and te[11] < te[7], "lesson 3: fresh points choose 8 clouds, training points want more"


def test_scenario_collapse(js):
    for fast, equal, judge in table(js, "collapse", 3):
        assert fast["modes"] <= 3, f"the fast generator misses most groups: {fast['modes']}"
        assert equal["modes"] > fast["modes"], "equal rates reach more groups"
        assert judge["modes"] == 8, f"the fast discriminator reaches all groups: {judge['modes']}"


def test_scenario_pull(js):
    for weak, mid, strong in table(js, "pull", 3):
        assert weak["miss"] < mid["miss"] < strong["miss"], "the stronger the pull, the more the copies miss"
        assert weak["E"] > 1.8 * mid["E"] and weak["E"] > strong["E"], "the weak pull has the worst new points"


def test_scenario_schedule(js):
    for lin5, cos5, lin50 in table(js, "schedule", 3):
        assert lin5["inside"] < 0.2 and cos5["inside"] > 0.5 and lin50["inside"] > 0.85
        assert lin5["E"] > 3 * cos5["E"]


def test_scenario_steps(js):
    for one, five, ten, fifty in table(js, "steps", 4):
        assert one["inside"] == 0 and one["E"] > 1, "one step: nobody reaches a group"
        assert 0.5 < five["inside"] < 0.7 and 0.85 < ten["inside"] < 0.95 and abs(fifty["inside"] - ten["inside"]) < 0.05
    r = js(SCN + "out = FIVE.map(q => { const x = S('steps', 0, q); return { G: x.G, X: A.dataOf(A.scenarioSet(A.scenario('steps'), 0)).X }; });")
    for q in r:
        d = np.linalg.norm(np.array(q["G"]) - np.array(q["X"]).mean(0), axis=1)
        assert d.max() < 0.05, f"one step lands on the average of the training points: {d.max():.3f}"


def test_scenario_fresh(js):
    for ddpm, ddim in table(js, "fresh", 2):
        assert 0.85 < ddpm["far"] < 0.97 and ddim["far"] == 0 and ddpm["len"] > 20 * ddim["len"]
    r = js(SCN + "out = [0, 1].map(i => { const x = S('fresh', i, 1); return { P: x.run.path, Q: x.run2.path, G: x.G, G2: x.G2, far: x.far, len: x.len }; });")
    for q, name in zip(r, ("DDPM", "DDIM")):
        P, Q = np.array(q["P"]), np.array(q["Q"])
        close(q["len"], np.linalg.norm(np.diff(P, axis=0), axis=2).sum(0).mean(), 1e-9, f"{name}: average length of a path")
        close(q["far"], (np.linalg.norm(P[-1] - Q[-1], axis=1) > 0.25).mean(), 1e-12, f"{name}: share that lands elsewhere")
        close(P[0], Q[0], 1e-15, f"{name}: both runs start at the same places")
    close(r[1]["P"], r[1]["Q"], 1e-15, "DDIM: the second run is the same run")


def test_scenario_heart(js):
    for exact, soft, net in table(js, "heart", 3):
        assert exact["copies"] > 0.2 and exact["inside"] > 0.95, "the exact formula: at least 1 in 5 is a near copy"
        assert soft["copies"] < 0.05 and soft["inside"] > 0.85, "smoothed: hardly any copies, clear groups"
        assert net["copies"] < 0.05 and net["inside"] < 0.5, "the small network: hardly any copies, more than half outside"


def test_scenario_methods(js):
    for gmm, gan, vae, diff in table(js, "methods", 4):
        assert gmm["inside"] > 0.8 and diff["inside"] > 0.85 and vae["inside"] < 0.5 and gan["inside"] < 0.8
        assert min(gmm["inside"], diff["inside"]) > max(gan["inside"], vae["inside"])
        assert gan["modes"] == 8, f"the fakes reach all groups: {gan['modes']}"


def test_measures_against_numpy(js):
    r = js(SCN + """const s = A.scenario('copy'), set = A.scenarioSet(s, 1), D = A.dataOf(set), k = A.scenarioResult(s, 1), v = A.scenario('pull'), vs = A.scenarioSet(v, 1), VD = A.dataOf(vs), net = A.netOf(vs);
for (let i = 0; i < 60; i++) A.trainOne(vs, VD, net);
out = { X: D.X, Xe: D.Xe, dense: D.dense, G: k.G, m: pick(k), VX: VD.X, R: VD.X.map(x => net.decode(net.encode(x).mu)), miss: A.vaeMiss(net, VD.X) };""")
    X, G, Xe = np.array(r["X"]), np.array(r["G"]), np.array(r["Xe"])
    close(r["m"]["copies"], (cdist(G, X).min(1) < 0.01).mean(), 1e-12, "near copies")
    close(r["m"]["off"], cdist(G, np.array(r["dense"])).min(1).mean(), 1e-12, "distance to the true shape")
    close(r["m"]["E"], 2 * cdist(G, Xe).mean() - cdist(G, G).mean() - cdist(Xe, Xe).mean(), 1e-12, "energy distance")
    close(r["miss"], np.linalg.norm(np.array(r["VX"]) - np.array(r["R"]), axis=1).mean(), 1e-12, "how far the copies miss")


def test_more_judge_steps_help(js):
    # "Things to try": the fast generator with five discriminator steps per round reaches more groups
    r = js("""out = [1, 2, 3, 4, 5].map(q => [1, 5].map(kd => { const s = Object.assign(A.scenarioSet(A.scenario('collapse'), 0), { kd, seed: q }), D = A.dataOf(s), g = A.netOf(s); for (let i = 0; i < 1500; i++) A.trainOne(s, D, g); return A.measure(s, D, g).modes; }));""")
    assert all(b > a + 2 for a, b in r), r


def test_pack_and_unpack(js):
    r = js("const P = A.target('ring', 200, 3).concat([[-6.48, 6.47], [-99, 99], [0, 0]]); out = { P, Q: A.unpack(A.pack(P)), n: A.pack(P).length };")
    close(r["Q"], np.clip(r["P"], -6.48, 6.47), 0.00501, "packed points come back, rounded to 0.01")
    assert r["n"] == 4 * len(r["P"])


def test_saved_runs_of_the_tutorial(js):
    # the pictures of the tutorial's long training runs: train them again and compare with the saved file
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    new = json.loads(subprocess.run(["node", os.path.join(root, "tools", "make_generative_runs.js"), "--print"], capture_output=True, text=True, check=True, timeout=120).stdout)
    text = open(os.path.join(root, "site", "js", "play", "generative-runs.js"), encoding="utf-8").read()
    old = json.loads(text[text.index("generativeRuns = ") + len("generativeRuns = "):].rstrip().rstrip(";"))
    assert new == old, "generative-runs.js is out of date: node tools/make_generative_runs.js"
