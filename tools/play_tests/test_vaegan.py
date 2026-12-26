"""VAE and GAN lab (site/js/play/vaegan-algo.js, on top of generative-algo.js): the KL term against numerical integration,
the reconstruction and the whole forward pass against NumPy, every VAE gradient block against central differences of a
NumPy loss, the generator's gradient against central differences with the discriminator frozen, the coverage rule, the best
discriminator against a numerical maximizer and the Jensen-Shannon identity, and the claims the lab's text makes."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax, xlogy   # noqa: F401
from scipy.stats import norm, multivariate_normal
from sklearn.datasets import load_digits
from sklearn.neighbors import NearestNeighbors

SETUP = "const bank = A.epsBank(200, 5); const lean = q => { const o = Object.assign({}, q); delete o.codes; return o; };"


def np_forward(P, x):
    """a dense network with SiLU hidden layers and a linear output, from the lab's weights"""
    h = np.asarray(x, float)
    for i, (w, b) in enumerate(P):
        h = w @ h + b
        if i < len(P) - 1:
            h = h * expit(h)
    return h


def np_loss(E, D, x, eps, beta):
    e = np_forward(E, x)
    mu, lv = e[:2], e[2:]
    p = expit(np_forward(D, mu + np.exp(lv / 2) * eps))
    return -np.sum(xlogy(x, p) + xlogy(1 - x, 1 - p)) + beta * 0.5 * np.sum(mu ** 2 + np.exp(lv) - 1 - lv)


def nets(r, key):
    return [(np.array(w).reshape(len(b), -1), np.array(b)) for w, b in zip(r[key]["W"], r[key]["b"])]


def test_kl_closed_form_and_integration(js):
    assert abs(js("out = A.kl([1], [2 * Math.log(2)])") - 1.306853) < 1e-6
    for mu, sd in ((1, 2), (-0.7, 0.3), (2.5, 1), (0, 0.05)):
        q, p = norm(mu, sd), norm(0, 1)
        ref = quad(lambda t: q.pdf(t) * (q.logpdf(t) - p.logpdf(t)), mu - 12 * sd, mu + 12 * sd, epsabs=1e-12, limit=200)[0]
        assert abs(js(f"out = A.kl([{mu}], [{2 * np.log(sd)!r}])") - ref) < 1e-8, (mu, sd, ref)
    r = js("out = [A.kl([0, 0], [0, 0]), A.klDims([1, -2], [0.5, -1]), A.kl([1, -2], [0.5, -1])]")
    assert r[0] == 0 and abs(sum(r[1]) - r[2]) < 1e-12


def test_reconstruction_and_data(js):
    d = load_digits()
    r = js("out = { x: A.Xte.map(x => [...x]), y: A.yte, tr: A.Xtr.map(x => [...x]), ty: A.ytr, mean: [...A.MEAN], recMean: A.REC_MEAN, floor: A.REC_FLOOR }")
    X, tr = np.array(r["x"]), np.array(r["tr"])
    pool = {(tuple(np.round(im * 16).astype(int)), int(t)) for im, t in zip(d.data / 16, d.target)}
    assert len(X) == 200 and len(tr) == 1000 and all((tuple(np.round(im * 16).astype(int)), t) in pool for im, t in zip(np.vstack([X, tr]), r["y"] + r["ty"]))
    m = tr.mean(0)
    q = np.clip(m, 1e-9, 1 - 1e-9)
    assert np.allclose(m, r["mean"]) and abs(-np.mean(np.sum(xlogy(X, q) + xlogy(1 - X, 1 - q), 1)) - r["recMean"]) < 1e-9
    assert abs(-np.mean(np.sum(xlogy(X, X) + xlogy(1 - X, 1 - X), 1)) - r["floor"]) < 1e-6   # the lab clips p to [1e-9, 1 - 1e-9]
    a = np.random.default_rng(1).normal(0, 4, 64)
    p = expit(a)
    ref = -np.sum(xlogy(X[3], p) + xlogy(1 - X[3], 1 - p))
    assert abs(js(f"out = A.recon(A.Xte[3], {json.dumps(a.tolist())})") - ref) < 1e-9
    # nearest training digit against scikit-learn
    img = 0.5 * (X[10] + X[150])
    dist, idx = NearestNeighbors(n_neighbors=1).fit(tr).kneighbors([img])
    n = js("out = A.nearest(A.lerp(A.Xte[10], A.Xte[150], 0.5))")
    assert abs(n["d"] - dist[0, 0]) < 1e-9 and n["y"] == r["ty"][idx[0, 0]]


def test_vae_gradients_every_block(js):
    rng = np.random.default_rng(3)
    for beta, hidden in ((1, "[48, 24]"), (0, "[9]"), (64, "[12, 7]")):
        r = js(f"""const v = A.vae({{ seed: 4, beta: {beta}, hidden: {hidden} }}); for (let i = 0; i < 30; i++) v.step();
          const x = A.Xte[42], eps = [0.7, -1.3], L = v.lossAt(x, eps, true), P = n => ({{ W: n.W.map(w => [...w]), b: n.b.map(w => [...w]), gW: n.gW.map(w => [...w]), gb: n.gb.map(w => [...w]) }});
          out = {{ E: P(v.E), D: P(v.Dn), x: [...x], loss: L.loss, z: L.z, mu: L.mu, sd: L.sd }};""")
        E, D, x, eps = nets(r, "E"), nets(r, "D"), np.array(r["x"]), np.array([0.7, -1.3])
        assert abs(np_loss(E, D, x, eps, beta) - r["loss"]) < 1e-9 * max(1, abs(r["loss"]))
        assert np.allclose(r["z"], np.array(r["mu"]) + np.array(r["sd"]) * eps)
        for net, P in (("E", E), ("D", D)):
            for l, (w, b) in enumerate(P):
                for arr, g in ((w, np.array(r[net]["gW"][l]).reshape(w.shape)), (b, np.array(r[net]["gb"][l]))):
                    big = np.argsort(-np.abs(g).ravel())[:3]                     # the three largest entries and five random ones
                    for k in np.concatenate([big, rng.integers(0, arr.size, 5)]):
                        i, h = np.unravel_index(k, arr.shape), 1e-5
                        old = arr[i]
                        arr[i] = old + h; up = np_loss(E, D, x, eps, beta)
                        arr[i] = old - h; dn = np_loss(E, D, x, eps, beta)
                        arr[i] = old
                        assert abs((up - dn) / (2 * h) - g[i]) < 1e-5 * max(1, abs(g[i])), (beta, net, l, i, (up - dn) / (2 * h), g[i])


def test_mean_over_pixels_is_beta_64(js):
    # averaging the 64 pixels with beta = 1 gives 1/64 of the loss, and so of every gradient, at beta = 64
    r = js("const f = b => { const v = A.vae({ seed: 2, beta: b }); const L = v.lossAt(A.Xte[7], [0.4, 0.9], false); return L; }; const L = f(64); out = [L.loss, L.rec, L.kl];")
    assert abs((r[1] / 64 + r[2]) - r[0] / 64) < 1e-12


def test_training_and_beta_claims(js):
    r = js(SETUP + """out = {};
      for (const b of [0, 0.1, 0.5, 1, 2, 3, 4, 64]) out[b] = (b === 1 || b === 0 || b === 4 ? [1, 2, 3, 4, 5] : [1]).map(s => {
        const v = A.vae({ seed: s, beta: b }), e0 = lean(v.evaluate(A.Xte, bank)); while (v.ep < A.VAE.open) v.epoch();
        const q = v.evaluate(A.Xte, bank); return { l0: e0.loss, sp: A.spread(q.codes), rec: q.rec, kl: q.kl, loss: q.loss, ne: q.nelbo }; });
      out.mean = A.REC_MEAN;""")
    for b, runs in r.items():
        if b == "mean":
            continue
        assert all(q["loss"] < q["l0"] for q in runs), (b, runs)                      # training lowers the held-out objective
    one = {float(b): runs[0] for b, runs in r.items() if b != "mean"}
    bs = sorted(one)
    assert all(one[a]["kl"] > one[b]["kl"] - 0.01 for a, b in zip(bs, bs[1:])) and all(one[a]["rec"] < one[b]["rec"] + 0.05 for a, b in zip(bs, bs[1:])), one
    assert min(one, key=lambda b: one[b]["ne"]) == 1, one                             # the lab's own run: beta = 1 has the best bound
    for q in r["4"] + r["3"] + r["64"]:                                               # collapse: no information, one average image
        assert q["kl"] < 0.05 and abs(q["rec"] - r["mean"]) < 0.1 and q["sp"] < 0.1, q
    for q0, q1, q4 in zip(r["0"], r["1"], r["4"]):                                    # the guessing game's answers, 5 seeds
        assert q0["sp"] / q1["sp"] > 1.5 and q4["sp"] / q1["sp"] < 0.5
    assert 0.5 < one[0.5]["sp"] / one[1]["sp"] < 1.5
    assert js("out = [A.spreadWord(0.1), A.spreadWord(1), A.spreadWord(3)]") == ["collapse", "same", "spread"]


def test_slices_do_not_change_the_result(js):
    r = js(SETUP + "const a = A.vae({ seed: 1 }), b = A.vae({ seed: 1 }); a.epoch(); a.epoch(); for (let i = 0; i < 100; i++) b.step(); out = [a.ep, b.ep, a.evaluate(A.Xte, bank).loss, b.evaluate(A.Xte, bank).loss];")
    assert r[0] == r[1] == 2 and r[2] == r[3], r


def test_generator_losses(js):
    r = js("out = A.lossesAt(A.logit(0.01))")
    assert abs(r["ns"]["slope"] + 0.99) < 1e-12 and abs(r["mm"]["slope"] + 0.01) < 1e-12 and abs(r["ratio"] - 99) < 1e-9, r
    for a in (-6, -0.4, 0, 3):
        r, h = js(f"out = [A.lossesAt({a}), A.lossesAt({a} + 1e-5), A.lossesAt({a} - 1e-5)]"), 1e-5
        D = expit(a)
        assert abs(r[0]["ns"]["loss"] + np.log(D)) < 1e-9 and abs(r[0]["mm"]["loss"] - np.log1p(-D)) < 1e-9 and abs(r[0]["lossD"] + np.log1p(-D)) < 1e-9
        for k in ("ns", "mm"):
            assert abs((r[1][k]["loss"] - r[2][k]["loss"]) / (2 * h) - r[0][k]["slope"]) < 1e-6


def test_generator_step_freezes_the_discriminator(js):
    # dLoss_G/dw by central differences through G and the frozen D, for every block of G and both losses
    r = js("""out = {};
      for (const loss of ['ns', 'mm']) {
        const run = A.ganRun({ loss, lrG: 1e-3, lrD: 3e-3, kD: 1, seed: 3 }); run.advance(60); const g = run.g, z = [0.6, -0.8];
        const L = () => { const q = A.lossesAt(g.D.forward(g.G.forward(z))[0]); return q[loss].loss; };
        g.G.zero(); g.D.zero(); const x = g.gen(z), e = g.genGrad(x); g.G.forward(z); g.G.backward(e.grad);
        const errs = g.G.params().map(([w, d]) => { let m = 0; for (let i = 0; i < w.length; i += Math.max(1, w.length >> 4)) { const o = w[i]; w[i] = o + 1e-5; const u = L(); w[i] = o - 1e-5; const l = L(); w[i] = o; m = Math.max(m, Math.abs((u - l) / 2e-5 - d[i])); } return m; });
        const before = JSON.stringify(g.D.W.concat(g.D.b).map(w => [...w])), dg = g.D.gW.flatMap(w => [...w]).every(v => v === 0); g.G.zero(); g.gStep();
        out[loss] = { errs, same: before === JSON.stringify(g.D.W.concat(g.D.b).map(w => [...w])), dg };
      }""")
    for k in ("ns", "mm"):
        assert max(r[k]["errs"]) < 1e-5 and r[k]["same"] and r[k]["dg"], r


def test_coverage_rule(js):
    r = js("""const C = A.CENTERS, all = C.flatMap(c => Array(10).fill(c)), one = Array(80).fill(C[2]);
      const at = n => Array(n).fill(C[0]).concat(Array(100 - n).fill([0, 0])), off = d => [[1.5 + d, 0]];
      out = { all: A.cover(all), one: A.cover(one), two: A.cover(at(2)), low: A.cover(at(1)), in: A.cover(off(0.2399)).covered, out: A.cover(off(0.2401)).covered, mid: A.cover([[0, 0]]) };""")
    assert r["all"]["covered"] == 8 and r["all"]["near"] == 1 and r["one"]["covered"] == 1 and r["one"]["on"].index(True) == 2
    assert r["two"]["covered"] == 1 and r["low"]["covered"] == 0 and r["in"] == 1 and r["out"] == 0 and r["mid"]["near"] == 0


def test_best_discriminator(js):
    P, Q = norm(-1, 0.6), norm(1.8, 1)
    for x in (-3, -1, 0.16, 1, 2.5):
        p, q = P.pdf(x), Q.pdf(x)
        best = minimize_scalar(lambda d: -(p * np.log(d) + q * np.log1p(-d)), bounds=(1e-9, 1 - 1e-9), method="bounded", options={"xatol": 1e-12}).x
        assert abs(js(f"out = A.dStar({p!r}, {q!r})") - best) < 1e-4, x
    assert abs(js("out = A.dStar(0.3, 0.1)") - 0.75) < 1e-15
    # p_g = p_data: D = 1/2 everywhere, the value is -log 4, so the lab's discriminator loss is log 4
    r = js("const q = A.lossesAt(0); out = [A.dStar(0.2, 0.2), q.lossD + A.softplus(0)]")
    assert r[0] == 0.5 and abs(r[1] - np.log(4)) < 1e-12
    v = quad(lambda x: P.pdf(x) * np.log(P.pdf(x) / (P.pdf(x) + Q.pdf(x))) + Q.pdf(x) * np.log(Q.pdf(x) / (P.pdf(x) + Q.pdf(x))), -5, 6.5, limit=200)[0]
    m = lambda x: (P.pdf(x) + Q.pdf(x)) / 2
    js_div = quad(lambda x: 0.5 * P.pdf(x) * np.log(P.pdf(x) / m(x)) + 0.5 * Q.pdf(x) * np.log(Q.pdf(x) / m(x)), -5, 6.5, limit=200)[0]
    assert abs(v - (-np.log(4) + 2 * js_div)) < 1e-6


def test_densities(js):
    C = np.array(js("out = A.CENTERS"))
    for x in ([1.5, 0], [1.1, 1.0], [0.2, -1.4]):
        ref = np.mean([multivariate_normal(c, 0.08 ** 2 * np.eye(2)).pdf(x) for c in C])
        assert abs(js(f"out = A.pData({x})") - ref) < 1e-9 * max(1, ref)
        ref = np.mean([multivariate_normal(c, 0.15 ** 2 * np.eye(2)).pdf(x) for c in C])
        assert abs(js(f"out = A.kde(A.CENTERS, 0.15, {x})") - ref) < 1e-9 * max(1, ref)


def test_snapshots_replay_the_run(js):
    r = js("""const run = A.ganRun({ loss: 'ns', lrG: 1e-3, lrD: 3e-3, kD: 1, seed: 5 }); run.advance(130); const z = [0.3, 1.1];
      const live = run.g.gen(z), n = run.snaps.length; run.advance(20); const s = run.show(n); const cont = run.see.gen(z), now = run.g.gen(z);
      const two = A.ganRun({ loss: 'ns', lrG: 1e-3, lrD: 3e-3, kD: 1, seed: 5 }); two.advance(150);
      out = { n, last: run.snaps.length, it: s.it, cont, now, two: two.g.gen(z), live };""")
    assert r["n"] == 6 and r["last"] == 7 and r["it"] == 150 and r["cont"] == r["now"] == r["two"] and r["live"] != r["now"], r


def test_preset_claims(js):
    # ten seeds, 3,000 generator steps each: exactly what the presets' notes and the text say
    out = {k: js(f"out = []; for (let s = 1; s <= 10; s++) {{ const r = A.ganRun(Object.assign({{ seed: s }}, A.PRESETS.{k})); r.advance(3000); out.push([40, 120].map(i => [r.snaps[i].covered, r.snaps[i].near])); }}") for k in ("even", "strong", "stall", "chase")}
    end = {k: [q[1] for q in v] for k, v in out.items()}
    start = {k: [q[0] for q in v] for k, v in out.items()}
    assert sum(c == 8 for c, _ in end["even"]) == 9 and min(c for c, _ in end["even"]) == 7 and end["even"][0][0] == 8, end["even"]
    few = [(c, n) for c, n in end["strong"] if c <= 4]
    assert len(few) == 8 and min(c for c, _ in few) == 2 and min(n for _, n in few) >= 0.74 and end["strong"][0][0] == 3, end["strong"]
    # same strong discriminator: after 1,000 steps the minimax generator has at most 16% of its samples near a cluster, the other at least 51%
    assert max(n for _, n in start["stall"]) < 0.165 and min(n for _, n in start["strong"]) > 0.505, (start["stall"], start["strong"])
    assert sum(c <= 2 for c, _ in end["chase"]) == 9 and max(n for _, n in end["chase"]) < 0.35, end["chase"]
    assert js("out = [3, 4, 6, 7].map(A.modeWord)") == ["few", "some", "some", "most"]


def test_things_to_try_claims(js):
    # the lab as it opens (start 1, digits P = 30 and Q = 3): what "Things to try" says the reader will see
    r = js(SETUP + """const at = b => { const v = A.vae({ seed: 1, beta: b }); while (v.ep < A.VAE.open) v.step(); const e = v.evaluate(A.Xte, bank); return { v, e }; };
      const one = at(1), zero = at(0), four = at(4), mid = A.lerp(one.e.codes[30].mu, one.e.codes[3].mu, 0.5), far = (a, b) => Math.max(...a.map((q, i) => Math.abs(q - b[i])));
      out = { rec: [one, zero, four].map(q => q.e.rec), kl: [one, zero, four].map(q => q.e.kl), sp: [one, zero, four].map(q => A.spread(q.e.codes)), y: [A.yte[30], A.yte[3]],
        d: [A.nearest(one.v.decode(mid)).d, A.nearest(A.lerp(A.Xte[30], A.Xte[3], 0.5)).d], same: far([...four.v.decode([-2, 0])], [...four.v.decode([2, 0])]), mean: A.REC_MEAN,
        run: ['even', 'strong', 'chase', 'stall'].map(k => { const r = A.ganRun(Object.assign({ seed: 1 }, A.PRESETS[k])); r.advance(3000); return [40, 120].map(i => [r.snaps[i].covered, r.snaps[i].near, r.snaps[i].lossD]); }) };""")
    assert r["y"] == [7, 4] and 0 < r["rec"][0] - r["rec"][1] < 2 and r["kl"][1] > 6 * r["kl"][0] and r["sp"][1] > 2 * r["sp"][0], r
    assert abs(r["rec"][2] - r["mean"]) < 0.1 and abs(r["mean"] - 27.2) < 0.05 and r["kl"][2] < 0.005 and r["same"] < 0.1, r
    assert [round(q, 2) for q in r["d"]] == [1.21, 1.66], r["d"]
    even, strong, chase, stall = r["run"]
    assert even[1][0] == 8 and strong[1][0] == 3 and strong[1][1] > even[1][1], r["run"]
    assert chase[1][0] == 0 and abs(chase[1][2] - np.log(4)) < 0.03, chase
    assert stall[0][1] < 0.2 and stall[1][0] > strong[1][0], stall


def test_no_nan_at_the_ends(js):
    r = js(SETUP + """const bad = [], ok = (n, o) => { for (const k in o) if (typeof o[k] === 'number' && !isFinite(o[k])) bad.push(n + ' ' + k); };
      for (const b of [0, 64]) { const v = A.vae({ seed: 1, beta: b }); while (v.ep < A.VAE.cap) v.epoch(); const q = v.evaluate(A.Xte, bank); ok('beta ' + b, lean(q)); if (!q.codes.every(c => c.mu.concat(c.sd, [c.rec, c.kl]).every(isFinite))) bad.push('codes ' + b); if (![...v.decode([40, -40])].every(isFinite)) bad.push('decode'); }
      for (const loss of ['ns', 'mm']) for (const lrG of [1e-4, 2e-2]) for (const lrD of [1e-4, 2e-2]) for (const kD of [1, 5]) { const n = [loss, lrG, lrD, kD].join(' '), r = A.ganRun({ loss, lrG, lrD, kD, seed: 1 }); r.advance(800); r.snaps.forEach(s => ok(n, { a: s.lossD, b: s.lossG, c: s.dReal, d: s.dFake, e: s.near })); r.show(32); if (!r.samples.every(x => x.every(isFinite))) bad.push(n); }
      for (const a of [-800, 0, 800]) { const q = A.lossesAt(a); ok('a ' + a, { d: q.D, l: q.lossD, n: q.ns.loss, m: q.mm.loss }); }
      out = { bad, zero: String(A.dStar(0, 0)), empty: A.cover([[9, 9]]).covered };""")
    assert r["bad"] == [] and r["zero"] == "NaN" and r["empty"] == 0, r


# ---------------- Showdown: a VAE on the ring of the GANs ----------------
def test_ring_vae_gradient(js):
    r = js("""const run = A.ringVae({ seed: 2, s: 0.15 }); run.advance(40); const pts = [[1.4, 0.2], [-0.9, 1.1], [0.1, -1.5]], eps = [[0.3, -1.1], [-0.6, 0.2], [1.4, 0.8]];
      const total = () => pts.reduce((q, x, i) => q + run.lossAt(x, eps[i]).loss, 0), h0 = total(), nets = [run.E, run.Dn];
      nets.forEach(N => N.params().forEach(([w, g]) => g.fill(0))); pts.forEach((x, i) => run.lossAt(x, eps[i], true));
      const g0 = nets.map(N => N.params().map(([w, g]) => [...g])); let worst = 0, n = 0, big = 0;
      nets.forEach((N, a) => N.params().forEach(([w], b) => { for (let i = 0; i < w.length; i += 7) { const o = w[i], h = 1e-5; w[i] = o + h; const up = total(); w[i] = o - h; const dn = total(); w[i] = o;
        worst = Math.max(worst, Math.abs((up - dn) / 2 / h - g0[a][b][i]) / (1 + Math.abs(g0[a][b][i]))); big = Math.max(big, Math.abs(g0[a][b][i])); n++; } }));
      out = { h0, worst, n, big, parts: pts.map((x, i) => { const q = run.lossAt(x, eps[i]); return { x, e: eps[i], mu: q.mu, lv: q.lv, m: q.mean, rec: q.rec, kl: q.kl, z: q.z }; }) };""")
    # the loss of each point from its definition, in NumPy
    for q in r["parts"]:
        mu, lv, m, x = (np.array(q[k]) for k in ("mu", "lv", "m", "x"))
        assert np.allclose(q["z"], mu + np.exp(lv / 2) * q["e"]) and abs(q["rec"] - ((x - m) ** 2).sum() / (2 * 0.15 ** 2)) < 1e-9
        assert abs(q["kl"] - 0.5 * (mu ** 2 + np.exp(lv) - 1 - lv).sum()) < 1e-9
    assert abs(r["h0"] - sum(q["rec"] + q["kl"] for q in r["parts"])) < 1e-9
    # the gradient of encoder and decoder against central differences
    assert r["worst"] < 1e-5 and r["n"] > 150 and r["big"] > 0.1, (r["worst"], r["n"], r["big"])


def test_showdown_claims(js):
    """as it opens (start 1): the VAE covers 8 with fewer than half near, the balanced GAN 8 with about 75%, the strong discriminator 3 with over 80%"""
    r = js("""const v = [1, 2, 3, 4, 5].map(s => { const q = A.ringVae({ seed: s }); q.advance(3000); const e = q.snaps[120]; return { c: e.covered, n: e.near, it: e.it, loss: e.rec + e.kl, first: q.snaps[1].rec + q.snaps[1].kl }; });
      const g = ['even', 'strong'].map(k => { const q = A.ganRun(Object.assign({ seed: 1 }, A.PRESETS[k])); q.advance(3000); return { c: q.snaps[120].covered, n: q.snaps[120].near }; });
      const wide = A.ringVae({ seed: 1, s: 0.3 }); wide.advance(3000); const again = A.ringVae({ seed: 1 }); again.advance(1000); again.advance(2000);
      out = { v, g, wide: wide.snaps[120].near, same: again.snaps[120].near };""")
    assert r["v"][0]["c"] == 8 and 0.4 < r["v"][0]["n"] < 0.48 and r["v"][0]["it"] == 3000, r["v"]
    # GAN training magnifies the last digits of each browser's exp and log, so the text gives no exact share for the GANs
    assert [q["c"] for q in r["g"]] == [8, 3] and 0.7 < r["g"][0]["n"] < 0.8 < r["g"][1]["n"] < 0.88, r["g"]
    assert all(q["c"] == 8 and q["n"] < 0.55 and q["loss"] < q["first"] / 3 for q in r["v"]), r["v"]
    assert r["wide"] < 0.35 and r["same"] == r["v"][0]["n"]


# ---------------- Scenarios: longer codes, the plain autoencoder, fewer digits, and what every text says ----------------
STARTS = (1, 2, 3, 4, 5)
_runs = {}


def runs(js, key):
    """Train every version of a scenario from five starts, several at a time; equal settings are trained once.
    Returns version -> list of five results."""
    settings = js(f"const s = A.scenario({json.dumps(key)}); out = Object.fromEntries(s.variants.map((v, i) => [v.key, Object.assign(A.settings(A.scenarioSet(s, i)), {{ steps: A.stepsOf(s) }})]))")

    def job(o, sd):
        o = dict(o, s=sd, sb=sd)
        o = {k: o[k] for k in (("part", "b", "cn", "ae", "n", "s") if o["part"] == "A" else ("part", "a", "sb", "steps"))}
        return json.dumps(o, sort_keys=True)

    def one(k):
        return k, js(f"""const o = {k};
          if (o.part === 'A') {{
            const v = A.vaeOf(o); while (v.ep < A.VAE.open) v.epoch(); const e = v.evaluate(A.Xte, A.epsBank(200, 5, o.cn)), seen = v.evaluate(A.Xtr.slice(0, o.n), A.epsBank(o.n, 5, o.cn)).rec;
            const im = e.codes.map(c => v.decode(c.mu)), far = Math.max(...im.map(q => Math.max(...q.map((p, j) => Math.abs(p - im[0][j]))))), D = o.cn === 2 ? A.priorDraws(2).slice(0, 300).map(z => [A.nearestCode(z, e.codes) > A.GAP, A.nearest(v.decode(z)).d]) : [];
            const avg = g => {{ const l = D.filter(q => q[0] === g); return l.length ? l.reduce((s, q) => s + q[1], 0) / l.length : NaN; }};
            out = {{ rec: e.rec, kl: e.kl, seen, last: v.seen, gap: o.cn === 2 ? A.gaps(e.codes) : null, inside: e.codes.filter(c => Math.hypot(c.mu[0], c.mu[1]) < 2).length / 200, used: A.used(e), far, dGap: avg(true), dOk: avg(false), it: v.it, dims: e.klDims, codes: e.codes.slice(0, 40).map(c => c.mu) }};
          }} else {{
            const r = A.ganRun(Object.assign({{ seed: o.sb }}, o.a)); r.advance(o.steps); const n = r.snaps.length - 1, q = r.snaps[n];
            out = {{ it: q.it, cov: q.covered, near: q.near, loss: A.lossMean(r.snaps, n, 'lossD'), path: r.snaps.map(s => s.covered), sure: [8, 12, 20, 30, 40].map(k => {{ r.show(k); return r.samples.filter(x => r.see.d(x) < 0.1).length / r.samples.length; }}) }};
          }}""")
    todo = sorted({job(o, sd) for o in settings.values() for sd in STARTS} - set(_runs))
    with ThreadPoolExecutor(5) as ex:
        _runs.update(ex.map(one, todo))
    return {v: [_runs[job(o, sd)] for sd in STARTS] for v, o in settings.items()}


def test_longer_codes_and_no_noise(js):
    """loss and every gradient for a code of 16 numbers and for the plain autoencoder, against a NumPy loss by central differences"""
    rng = np.random.default_rng(8)
    for nz, noise, beta in ((16, True, 0.1), (4, True, 2), (2, False, 1), (8, False, 1)):
        eps = rng.normal(size=nz)
        r = js(f"""const v = A.vae({{ seed: 6, beta: {beta}, code: {nz}, noise: {json.dumps(noise)}, hidden: [14, 9] }}); for (let i = 0; i < 25; i++) v.step();
          const x = A.Xte[17], L = v.lossAt(x, {json.dumps(eps.tolist())}, true), P = n => ({{ W: n.W.map(w => [...w]), b: n.b.map(w => [...w]), gW: n.gW.map(w => [...w]), gb: n.gb.map(w => [...w]) }});
          out = {{ E: P(v.E), D: P(v.Dn), x: [...x], loss: L.loss, kl: L.kl, z: L.z, mu: L.mu, beta: v.beta }};""")
        E, D, x = nets(r, "E"), nets(r, "D"), np.array(r["x"])

        def loss():
            e = np_forward(E, x)
            mu, lv = e[:nz], e[nz:]
            p = expit(np_forward(D, mu + np.exp(lv / 2) * eps if noise else mu))
            rec = -np.sum(xlogy(x, p) + xlogy(1 - x, 1 - p))
            return rec + (beta * 0.5 * np.sum(mu ** 2 + np.exp(lv) - 1 - lv) if noise else 0)

        assert len(r["z"]) == nz and abs(loss() - r["loss"]) < 1e-9 * abs(r["loss"])
        if not noise:
            assert r["kl"] == 0 and r["z"] == r["mu"] and r["beta"] == 0
        for net, P in (("E", E), ("D", D)):
            for l, (w, b) in enumerate(P):
                for arr, g in ((w, np.array(r[net]["gW"][l]).reshape(w.shape)), (b, np.array(r[net]["gb"][l]))):
                    for k in np.concatenate([np.argsort(-np.abs(g).ravel())[:3], rng.integers(0, arr.size, 5)]):
                        i, h = np.unravel_index(k, arr.shape), 1e-5
                        old = arr[i]
                        arr[i] = old + h; up = loss()
                        arr[i] = old - h; dn = loss()
                        arr[i] = old
                        assert abs((up - dn) / (2 * h) - g[i]) < 1e-5 * max(1, abs(g[i])), (nz, noise, net, l, i)


def test_measures(js):
    """gaps and nearest codes against scikit-learn, used numbers, fewer digits with the same number of steps, running mean"""
    r = js("""const v = A.vaeOf({ s: 3, b: 1, cn: 2, ae: 0, n: 100 }); for (let i = 0; i < 3; i++) v.epoch(); const w = A.vaeOf({ s: 3, b: 1, cn: 2, ae: 0, n: 1000 }); for (let i = 0; i < 3; i++) w.epoch(); const e = v.evaluate(A.Xte, A.epsBank(200, 5));
      const plain = A.vae({ seed: 3, beta: 1 }); for (let i = 0; i < 3; i++) plain.epoch();
      out = { mu: e.codes.map(c => c.mu), Z: A.priorDraws(2), Z4: A.priorDraws(4).length, g: A.gaps(e.codes), n: A.nearestCode([0.3, -0.2], e.codes), used: A.used({ klDims: [0.05, 0.1, 0.11, 2] }), it: [v.it, w.it], same: JSON.stringify([...plain.decode([1, 0])]) === JSON.stringify([...w.decode([1, 0])]),
        pool: [A.pool(50).length, new Set(A.pool(50)).size, A.pool(1000) === A.Xtr], mean: [A.lossMean([{ x: 9 }, { x: 1 }, { x: 3 }], 2, 'x'), A.lossMean(Array.from({ length: 30 }, (_, i) => ({ x: i })), 20, 'x')] };""")
    Z = np.array(r["Z"])
    nn = NearestNeighbors(n_neighbors=1).fit(np.array(r["mu"]))
    assert Z.shape == (1000, 2) and r["Z4"] == 1000 and np.all(np.abs(Z.mean(0)) < 0.1) and np.all(np.abs(Z.std(0) - 1) < 0.1)
    assert abs(r["g"] - np.mean(nn.kneighbors(Z)[0][:, 0] > 0.5)) < 1e-12 and abs(r["n"] - nn.kneighbors([[0.3, -0.2]])[0][0, 0]) < 1e-12
    assert r["used"] == 2 and r["it"][0] == r["it"][1] and r["same"] and r["pool"] == [1000, 50, True]
    assert r["mean"] == [2, 15.5]                                                     # snapshot 0 (before training) never counts; then the last ten


def test_settings_from_links(js):
    r = js("""const S = A.settings, P = A.PRESETS, net = p => ({ loss: p.loss, lrG: p.lrG, lrD: p.lrD, kD: p.kD });
      out = { none: S({}), even: net(P.even), strong: net(P.strong), stall: net(P.stall), old: S({ p: 'B', pa: 'stall', pb: 'even', sb: '7' }), own: S({ p: 'B', la: 'mm', ga: '0.0021', da: '0.004', ka: '9' }).a, odd: S({ b: 'x', cn: '15', ae: '1', n: '180', s: '-3', pa: 'toString' }),
        round: A.SCENARIOS.every(s => s.variants.every((v, i) => { const q = A.scenarioSet(s, i); return JSON.stringify(S(q)) === JSON.stringify(S(Object.fromEntries(Object.entries(q).map(([k, w]) => [k, String(w)])))); })) };""")
    n = r["none"]
    assert (n["part"], n["b"], n["cn"], n["n"], n["s"], n["sb"]) == ("A", 1, 2, 1000, 1, 1) and not n["ae"] and n["a"] == r["even"] and n["bb"] == r["strong"], n
    assert r["old"]["part"] == "B" and r["old"]["a"] == r["stall"] and r["old"]["bb"] == r["even"] and r["old"]["sb"] == 7, r["old"]
    assert r["own"] == {"loss": "mm", "lrG": 0.002, "lrD": 0.003, "kD": 5} or r["own"] == {"loss": "mm", "lrG": 0.002, "lrD": 0.005, "kD": 5}, r["own"]
    assert (r["odd"]["b"], r["odd"]["cn"], r["odd"]["n"], r["odd"]["s"]) == (1, 16, 200, 1) and r["odd"]["ae"] and r["odd"]["a"] == r["even"] and r["round"], r["odd"]


def test_scenarios_are_well_formed(js):
    S = js("out = A.SCENARIOS.map(s => ({ key: s.key, name: s.name, watch: s.watch, v: s.variants.map((v, i) => [v.key, v.name, v.see, A.settings(A.scenarioSet(s, i))]) }))")
    assert len(S) == 8 and len({s["key"] for s in S}) == 8
    for s in S:
        assert len({json.dumps(v[3], sort_keys=True) for v in s["v"]}) == len(s["v"]) == 3 and all(len(v[1]) <= 16 for v in s["v"]), s["key"]
        assert "—" not in s["watch"] + "".join(v[2] for v in s["v"])


def test_scenario_holes(js):
    r = runs(js, "holes")
    for ae, no, vae in zip(r["ae"], r["noise"], r["vae"]):
        assert min(ae["gap"], no["gap"]) > 1.8 * vae["gap"] and ae["gap"] > 0.12 and no["gap"] > 0.12 and vae["gap"] < 0.1, (ae["gap"], no["gap"], vae["gap"])
        assert ae["rec"] < vae["rec"] < ae["rec"] + 3 and ae["kl"] == 0 and no["kl"] > 5 * vae["kl"]      # a slightly blurrier copy; clouds drift apart
        assert vae["inside"] > 0.8 > max(ae["inside"], no["inside"])                  # the codes fill the circle of radius 2
        assert ae["dGap"] > 1.5 * ae["dOk"], (ae["dGap"], ae["dOk"])                  # in a gap the autoencoder draws something unlike any digit


def test_scenario_pull(js):
    r, mean = runs(js, "pull"), js("out = A.REC_MEAN")
    for a, b, c in zip(r["weak"], r["one"], r["strong"]):
        assert a["rec"] < b["rec"] - 1 and b["rec"] < c["rec"] - 4 and a["kl"] > 1.8 * b["kl"] and b["kl"] > 2 and c["kl"] < 0.005
        assert min((a, b, c), key=lambda q: q["rec"] + q["kl"]) is b                  # error + KL is the lowest at beta = 1
        assert a["inside"] < 0.76 < 0.8 < b["inside"]                                 # many codes outside the circle
        assert abs(c["rec"] - mean) < 0.1 and c["far"] < 0.1                          # one average picture for all


def test_scenario_size(js):
    r = runs(js, "size")
    for a, b, c in zip(r["two"], r["many"], r["free"]):
        assert a["used"] == 2 and b["used"] <= 5 and c["used"] >= 6 and c["used"] > b["used"] + 2, (a["used"], b["used"], c["used"])
        assert 0 < a["rec"] - b["rec"] < 0.9 and c["rec"] < min(a["rec"], b["rec"]) - 3, (a["rec"], b["rec"], c["rec"])
        assert sum(k < 0.05 for k in b["dims"]) >= 10                                 # most are left at pure noise


def test_scenario_few(js):
    r, mean = runs(js, "few"), js("out = A.REC_MEAN")
    for a, b, c in zip(r["fifty"], r["some"], r["all"]):
        gap = [q["rec"] - q["seen"] for q in (a, b, c)]
        assert gap[0] > 8 and gap[1] < gap[0] / 2.5 and gap[2] < gap[1] and gap[2] < 0.9, gap
        assert abs(a["rec"] - mean) < 1.2 and abs(mean - 27.2) < 0.05 and a["it"] == b["it"] == c["it"], (a["rec"], mean)
        assert a["seen"] < b["seen"] and c["rec"] < b["rec"] < a["rec"]


def test_scenario_loss(js):
    r, log4 = runs(js, "loss"), np.log(4)
    for w, e, s in zip(r["weak"], r["even"], r["strong"]):
        d = [abs(q["loss"] - log4) for q in (w, e, s)]
        assert d[0] < 0.06 and d[0] < d[1] < d[2] and s["loss"] < e["loss"] < w["loss"], (w["loss"], e["loss"], s["loss"])
        assert w["near"] < 0.2 and w["near"] < min(e["near"], s["near"]) and w["cov"] <= min(e["cov"], s["cov"]) and e["near"] > 0.6 and w["cov"] <= 3 and e["cov"] >= 7 and s["near"] > 0.6
    assert sum(q["cov"] < 8 for q in r["strong"]) >= 3, [q["cov"] for q in r["strong"]]


def test_scenario_modes(js):
    r = runs(js, "modes")
    c = {k: [q["cov"] for q in v] for k, v in r.items()}
    assert sum(q <= 4 for q in c["strong"]) >= 3 and sum(a > b for a, b in zip(c["steps"], c["strong"])) >= 3 and min(c["steps"]) < 7, c
    assert min(c["rate"]) >= 7 and sum(c["rate"]) > sum(c["steps"]) > sum(c["strong"]), c


def test_scenario_push(js):
    r = runs(js, "push")
    for mm, ns, mild in zip(r["mm"], r["ns"], r["mild"]):
        assert mm["it"] == 1000 and mm["near"] < 0.2 and ns["near"] > 2.5 * mm["near"] and mild["near"] > 1.7 * mm["near"], (mm["near"], ns["near"], mild["near"])
        assert min(mm["sure"]) > 0.55 and max(mild["sure"]) < 0.2, (mm["sure"], mild["sure"])           # most fakes get less than 10% from the strong D, few from the milder one


def test_scenario_rate(js):
    r = runs(js, "rate")
    for a, b, c in zip(r["slow"], r["good"], r["fast"]):
        assert a["cov"] <= 1 and a["near"] < 0.15 and b["cov"] >= 7 and min(b["path"][80:]) >= 7, (a["cov"], a["near"], b["path"][80:])
        early = lambda q: next(i for i, n in enumerate(q["path"]) if n >= 5)
        assert early(c) < early(b), (early(c), early(b))                              # quick at first
        end = c["path"][-41:]
        assert max(end) - min(end) >= 2 and any(y < x for x, y in zip(end, end[1:])) and any(y > x for x, y in zip(end, end[1:])), end


def test_tutorial_examples(js):
    """what the lessons say about the lab after “Show it in the lab” (GAN start 8), and why 1,000 steps are enough for the push"""
    r = js("""const go = (s, v, n) => { const S = A.scenario(s), i = S.variants.findIndex(q => q.key === v), g = A.ganRun(Object.assign({ seed: 8 }, A.settings(A.scenarioSet(S, i)).a)); g.advance(n || A.stepsOf(S)); const k = g.snaps.length - 1, q = g.snaps[k]; return { cov: q.covered, near: q.near, loss: A.lossMean(g.snaps, k, 'lossD'), path: g.snaps.map(s => s.covered) }; };
      out = { mm: go('push', 'mm'), ns: go('push', 'ns'), mild: go('push', 'mild'), strong: go('modes', 'strong'), rate: go('modes', 'rate'), weak: go('loss', 'weak'), even: go('loss', 'even'), fast: go('rate', 'fast') };""")
    assert r["mm"]["near"] < 0.2 and r["mm"]["near"] < r["mild"]["near"] < r["ns"]["near"], (r["mm"]["near"], r["mild"]["near"], r["ns"]["near"])
    assert r["strong"]["cov"] == 3 and r["rate"]["cov"] == 8 and abs(r["weak"]["loss"] - np.log(4)) < 0.06 and 0.2 < r["weak"]["near"] < 0.3
    assert r["even"]["near"] > 2 * r["weak"]["near"] and r["even"]["loss"] < r["weak"]["loss"], (r["even"], r["weak"])
    end = r["fast"]["path"][-41:]
    assert max(end) - min(end) >= 2, end
