"""Neural network lab (site/js/play/neural-algo.js) against NumPy: forward pass, gradients by central finite
differences (every activation, with L2), PyTorch's SGD / momentum / Adam formulas, the numbers the Inspector
shows (neuron terms, edge record, backprop phases), initial weight variances, XOR training and inverted dropout;
the explain modes: the output sum that adds up (Detective), one gradient step on one example (Storyteller), and the
test split shared by made-up data and tables (Your data)."""
import json
import numpy as np

LEAK = 0.01
ACT = {
    "relu": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float)),
    "leaky": (lambda z: np.where(z > 0, z, LEAK * z), lambda z: np.where(z > 0, 1.0, LEAK)),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda z: (1 / (1 + np.exp(-z))) * (1 - 1 / (1 + np.exp(-z)))),
    "linear": (lambda z: z, lambda z: np.ones_like(z)),
}


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} vs {b.shape}"
    err = np.max(np.abs(a - b)) if a.size else 0.0
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


def mats(net):
    """weights and biases of a JS net as lists of NumPy arrays (index 0 unused, like the JS)."""
    return [None] + [np.array(w, float) for w in net["W"][1:]], [None] + [np.array(b, float) for b in net["b"][1:]]


def np_forward(W, b, act, task, a0):
    f = ACT[act][0]
    L = len(W) - 1
    a, z = [np.array(a0, float)], [None]
    for l in range(1, L + 1):
        zl = W[l] @ a[-1] + b[l]
        z.append(zl)
        a.append((zl if task == "reg" else 1 / (1 + np.exp(-zl))) if l == L else f(zl))
    return a, z


def np_loss(W, b, act, task, F, Y, lam):
    tot = 0.0
    for x, y in zip(F, Y):
        a, z = np_forward(W, b, act, task, x)
        zL = z[-1][0]
        tot += 0.5 * (zL - y) ** 2 if task == "reg" else np.log1p(np.exp(-abs(zL))) + max(0.0, zL) - y * zL
    return tot / len(F) + 0.5 * lam * sum(np.sum(w ** 2) for w in W[1:])


NET = """
function build(act, task, hidden, init, seed, feats) {
  const D = A.makeData({task, data: task === 'reg' ? 'wave' : 'moons', n: 24, noise: 0.2, seed: 3, testFrac: 0});
  const keys = feats || ['x1', 'x2', 'x1x2', 'sin1'];
  const F = D.X.map(x => A.features(x, keys));
  const net = A.createNet({nIn: keys.length, hidden, act, init: init || 'xavier', seed: seed || 5, task});
  // nonzero biases, so no unit sits exactly on the ReLU kink at z = 0 (where the derivative is a convention)
  const r = M.rng(77); net.b.forEach(bl => bl && bl.forEach((_, j) => (bl[j] = 0.2 * r.normal())));
  return {D, F, net};
}
"""


def test_forward_matches_numpy(js):
    for act in ACT:
        for task in ["cls", "reg"]:
            r = js(NET + f"""const {{D, F, net}} = build('{act}', '{task}', [5, 3, 4], 'he', 2);
const cp = A.compile(net, ['x1', 'x2', 'x1x2', 'sin1']);
const fast = D.X.map(x => {{ const o = cp.run(x); return [o].concat(cp.acts.map(v => Array.from(v))); }});
out = {{net, F, a: F.map(x => A.forward(net, x).a), pred: F.map(x => A.predict(net, x)), fast}};""")
            W, b = mats(r["net"])
            for x, aj in zip(r["F"], r["a"]):
                a, _ = np_forward(W, b, act, task, x)
                for l in range(len(a)):
                    close(aj[l], a[l], 1e-12, f"{act}/{task} layer {l}")
            close(r["pred"], [np_forward(W, b, act, task, x)[0][-1][0] for x in r["F"]], 1e-12, f"{act}/{task} prediction")
            for x, fa in zip(r["F"], r["fast"]):   # the drawing evaluator gives the same numbers
                a, _ = np_forward(W, b, act, task, x)
                close(fa[0], a[-1][0], 1e-12, f"{act}/{task} compiled output")
                for l in range(len(a)):
                    close(fa[l + 1], a[l], 1e-12, f"{act}/{task} compiled layer {l}")


def test_gradient_check_every_activation_with_l2(js):
    lam = 0.03
    for act in ACT:
        for task in ["cls", "reg"]:
            r = js(NET + f"""const {{D, F, net}} = build('{act}', '{task}', [4, 3], 'xavier', 7);
const G = A.batchGrad(net, F, D.y, {{l2: {lam}}});
out = {{net, F, y: D.y, g: G.g, gb: G.gb, obj: A.objective(net, F, D.y, {lam})}};""")
            W, b = mats(r["net"])
            F, Y = np.array(r["F"]), np.array(r["y"], float)
            close(r["obj"], np_loss(W, b, act, task, F, Y, lam), 1e-12, f"{act}/{task} objective")
            h = 1e-6
            for l in range(1, len(W)):
                gnum = np.zeros_like(W[l])
                for idx in np.ndindex(W[l].shape):
                    Wp = [w if w is None else w.copy() for w in W]; Wp[l][idx] += h
                    Wm = [w if w is None else w.copy() for w in W]; Wm[l][idx] -= h
                    gnum[idx] = (np_loss(Wp, b, act, task, F, Y, lam) - np_loss(Wm, b, act, task, F, Y, lam)) / (2 * h)
                close(r["g"][l], gnum, 2e-7, f"{act}/{task} dL/dW{l}")
                bnum = np.zeros_like(b[l])
                for j in range(len(b[l])):
                    bp = [v if v is None else v.copy() for v in b]; bp[l][j] += h
                    bm = [v if v is None else v.copy() for v in b]; bm[l][j] -= h
                    bnum[j] = (np_loss(W, bp, act, task, F, Y, lam) - np_loss(W, bm, act, task, F, Y, lam)) / (2 * h)
                close(r["gb"][l], bnum, 2e-7, f"{act}/{task} dL/db{l}")


def torch_like(kind, p, grads, lr, mu=0.9, b1=0.9, b2=0.999, eps=1e-8):
    """PyTorch documentation formulas (torch.optim.SGD with momentum, dampening 0; torch.optim.Adam)."""
    p = p.copy(); buf = np.zeros_like(p); m = np.zeros_like(p); v = np.zeros_like(p); traj = []
    for t, g in enumerate(grads, start=1):
        if kind == "sgd":
            p = p - lr * g
        elif kind == "momentum":
            buf = g.copy() if t == 1 else mu * buf + g
            p = p - lr * buf
        else:
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
            p = p - lr * mh / (np.sqrt(vh) + eps)
        traj.append(p.copy())
    return np.array(traj)


def test_optimizers_follow_pytorch_formulas(js):
    rs = np.random.default_rng(0)
    p0 = rs.normal(size=(3, 2)); b0 = rs.normal(size=3); G = rs.normal(size=(6, 3, 2)); Gb = rs.normal(size=(6, 3))
    for kind, lr in [("sgd", 0.1), ("momentum", 0.05), ("adam", 0.01)]:
        r = js(f"""const net = {{sizes: [2, 3], W: [null, {json.dumps(p0.tolist())}], b: [null, {json.dumps(b0.tolist())}], act: 'linear', task: 'reg'}};
const S = A.optInit(net, '{kind}'), G = {json.dumps(G.tolist())}, Gb = {json.dumps(Gb.tolist())}, traj = [], trajb = [];
G.forEach((g, t) => {{ A.optStep(net, S, [null, g], [null, Gb[t]], {lr}); traj.push(JSON.parse(JSON.stringify(net.W[1]))); trajb.push(net.b[1].slice()); }});
out = {{traj, trajb}};""")
        close(r["traj"], torch_like(kind, p0, G, lr), 1e-12, f"{kind} weights")
        close(r["trajb"], torch_like(kind, b0, Gb, lr), 1e-12, f"{kind} biases")


def test_training_step_and_edge_record(js):
    """one full minibatch step of the trainer equals NumPy (gradient + L2 + optimizer); the Inspector's edge record
    (gradient parts, m, v, m-hat, v-hat, step) is consistent with it."""
    for kind in ["sgd", "momentum", "adam"]:
        r = js(f"""const D = A.makeData({{task: 'cls', data: 'spiral', n: 60, noise: 0.1, seed: 4, testFrac: 0.25}});
const T = A.trainer({{X: D.X, y: D.y, isTest: D.isTest, task: 'cls', feats: ['x1', 'x2', 'x1sq'], hidden: [4, 3], act: 'tanh', init: 'xavier', seed: 3, opt: '{kind}', lr: 0.05, batch: 8, l2: 0.01, drop: 0}});
T.step(); T.step();
const before = JSON.parse(JSON.stringify({{W: T.net.W, b: T.net.b}})), S0 = JSON.parse(JSON.stringify({{m: T.opt.mW, v: T.opt.vW, t: T.opt.t}}));
T.step();
const e = A.edgeInfo(T, 2, 1, 2), e1 = A.edgeInfo(T, 1, 3, 0), after = JSON.parse(JSON.stringify({{W: T.net.W, b: T.net.b}}));
T.set({{opt: '{kind}' === 'adam' ? 'sgd' : 'adam'}});   // a new optimizer has no step to show yet
out = {{before, S0, after, F: T.last.idx.map(i => T.F[i]), y: T.last.idx.map(i => D.y[i]), e, e1, fresh: A.edgeInfo(T, 2, 1, 2)}};""")
        W, b = mats(r["before"]); Wa, _ = mats(r["after"])
        assert r["fresh"]["ready"] is False, f"{kind}: after switching the optimizer the edge record must wait for a step"
        F, Y = np.array(r["F"]), np.array(r["y"], float)
        # NumPy gradient of the batch objective (finite differences of the independent loss)
        h = 1e-6
        for (l, j, i), e in [((2, 1, 2), r["e"]), ((1, 3, 0), r["e1"])]:
            Wp = [w if w is None else w.copy() for w in W]; Wp[l][j, i] += h
            Wm = [w if w is None else w.copy() for w in W]; Wm[l][j, i] -= h
            g = (np_loss(Wp, b, "tanh", "cls", F, Y, 0.01) - np_loss(Wm, b, "tanh", "cls", F, Y, 0.01)) / (2 * h)
            close(e["g"], g, 1e-7, f"{kind} edge gradient W{l}[{j},{i}]")
            close(e["l2part"], 0.01 * W[l][j, i], 1e-14, f"{kind} L2 part")
            close(e["wBefore"], W[l][j, i], 1e-14, f"{kind} weight before")
            close(e["w"], Wa[l][j, i], 1e-14, f"{kind} weight after")
            close(e["wBefore"] - e["step"], e["w"], 1e-14, f"{kind} w_before - step = w")
            if kind == "sgd":
                close(e["step"], 0.05 * g, 1e-8, "SGD step")
            if kind == "momentum":
                close(e["uPrev"], r["S0"]["m"][l][j][i], 1e-12, "momentum buffer before")
                close(e["u"], 0.9 * e["uPrev"] + e["g"], 1e-14, "momentum buffer")
                close(e["step"], 0.05 * e["u"], 1e-14, "momentum step")
            if kind == "adam":
                t = e["t"]; assert t == 3, f"Adam step count {t}"
                close(e["mPrev"], r["S0"]["m"][l][j][i], 1e-12, "Adam m before")
                close(e["vPrev"], r["S0"]["v"][l][j][i], 1e-12, "Adam v before")
                m = 0.9 * e["mPrev"] + 0.1 * g; v = 0.999 * e["vPrev"] + 0.001 * g * g
                close([e["m"], e["v"]], [m, v], 1e-9, "Adam m, v")
                close([e["mhat"], e["vhat"]], [m / (1 - 0.9 ** 3), v / (1 - 0.999 ** 3)], 1e-9, "Adam bias correction")
                close(e["step"], 0.05 * e["mhat"] / (np.sqrt(e["vhat"]) + 1e-8), 1e-12, "Adam step")


def test_inspector_neuron_terms_and_backprop_phases(js):
    for act in ["relu", "tanh", "sigmoid"]:
        r = js(NET + f"""const {{D, F, net}} = build('{act}', 'cls', [4, 3], 'he', 11);
const x = F[5], c = A.forward(net, x), P = A.phases(net, x, D.y[5]);
out = {{net, x, y: D.y[5], nt: A.neuronTerms(net, c, 2, 1), list: P.list}};""")
        W, b = mats(r["net"]); x = np.array(r["x"]); y = r["y"]
        a, z = np_forward(W, b, act, "cls", x)
        nt = r["nt"]
        close([t["prod"] for t in nt["terms"]], W[2][1] * a[1], 1e-14, f"{act} terms w_i a_i")
        close(sum(t["prod"] for t in nt["terms"]) + nt["b"], z[2][1], 1e-12, f"{act} z = sum + b")
        close(nt["a"], a[2][1], 1e-14, f"{act} activation")
        # backward by hand: delta_L = yhat - y; delta_l = (W^T delta) * f'(z)
        df = ACT[act][1]
        d = {3: np.array([a[3][0] - y])}
        d[2] = (W[3].T @ d[3]) * df(z[2]); d[1] = (W[2].T @ d[2]) * df(z[1])
        bw = {p["l"]: p for p in r["list"] if p["type"] == "bwd"}
        loss = [p for p in r["list"] if p["type"] == "loss"][0]
        close(loss["delta"], d[3], 1e-14, f"{act} output delta")
        close(loss["loss"], np.log1p(np.exp(-abs(z[3][0]))) + max(0, z[3][0]) - y * z[3][0], 1e-12, f"{act} loss")
        for l in (2, 1):
            close(bw[l]["delta"], d[l], 1e-12, f"{act} delta layer {l}")
            close(bw[l]["back"], W[l + 1].T @ d[l + 1], 1e-12, f"{act} W^T delta layer {l}")
        gr = [p for p in r["list"] if p["type"] == "grad"][0]["grads"]
        for l in (1, 2, 3):
            close(gr[l], np.outer(d[l], a[l - 1]), 1e-12, f"{act} per-example gradient W{l}")
        fw = [p for p in r["list"] if p["type"] == "fwd"]
        assert [p["l"] for p in fw] == [1, 2, 3], "one forward phase per layer"


def test_initial_weight_variances(js):
    r = js("""const r = M.rng(9), out2 = {};
for (const k of ['xavier', 'he', 'small', 'large', 'zeros']) out2[k] = A.initWeights(300, 200, k, r);
out = out2;""")
    want = {"xavier": 2 / 500, "he": 2 / 300, "small": 1e-4, "large": 2.25}
    for k, v in want.items():
        w = np.array(r[k])
        assert w.shape == (200, 300), f"{k}: shape {w.shape}"
        assert abs(w.var() / v - 1) < 0.03, f"{k}: variance {w.var():.4g}, expected {v:.4g}"
        assert abs(w.mean()) < 0.02 * np.sqrt(v) * 10, f"{k}: mean {w.mean():.3g} should be near 0"
    assert np.all(np.array(r["zeros"]) == 0), "zeros init"


def test_xor_2_4_1_tanh_reaches_100_percent(js):
    # full-batch Adam is deterministic and smooth: 100% by step 291 with this seed, and it stays there.
    # Minibatches of 10 get there too (step 186 with seed 2), but then jitter around the points next to the axes.
    r = js("""const D = M.data2d('xor', {n: 200, noise: 0, seed: 1}), none = D.X.map(() => false);
const run = (batch, seed, steps) => { const T = A.trainer({X: D.X, y: D.y, isTest: none, task: 'cls', feats: ['x1', 'x2'], hidden: [4], act: 'tanh', init: 'xavier', seed, opt: 'adam', lr: batch === 200 ? 0.05 : 0.03, batch, l2: 0, drop: 0});
  let first = -1; for (let k = 1; k <= steps; k++) { T.step(); if (first < 0 && T.scores().train === 1) first = k; } return {first, final: T.scores().train, loss: T.losses().train, sizes: T.net.sizes, epoch: T.epoch}; };
out = {full: run(200, 3, 2000), mini: run(10, 2, 1000)};""")
    f, m = r["full"], r["mini"]
    assert f["sizes"] == [2, 4, 1], f["sizes"]
    assert 0 < f["first"] <= 1500, f"full batch: first 100% at step {f['first']} (budget 1500)"
    assert f["final"] == 1.0 and f["loss"] < 0.05, f"full batch after 2000 steps: accuracy {f['final']}, loss {f['loss']}"
    assert f["epoch"] == 2000, f"a full batch is one epoch per step, got {f['epoch']} epochs"
    assert 0 < m["first"] <= 1000, f"minibatch 10: first 100% at step {m['first']} (budget 1000)"
    assert m["epoch"] == 50, f"1000 steps of 10 on 200 points should be 50 epochs, got {m['epoch']}"


def test_inverted_dropout_keeps_expected_activation(js):
    r = js(NET + """const {F, net} = build('relu', 'cls', [6, 5], 'he', 4);
const x = F[2], p = 0.4, r = M.rng(5), N = 40000, mean1 = new Array(6).fill(0), keep = [];
for (let s = 0; s < N; s++) { const m = A.dropMasks(net, p, r); const c = A.forward(net, x, m); c.a[1].forEach((v, j) => (mean1[j] += v / N)); keep.push(m[1].filter(v => v > 0).length / 6); m[1].forEach(v => { if (v !== 0 && Math.abs(v - 1 / (1 - p)) > 1e-12) throw new Error('kept unit scale'); }); }
out = {mean1, plain: A.forward(net, x).a[1], keep: keep.reduce((s, v) => s + v, 0) / N, none: A.dropMasks(net, 0, r)};""")
    assert r["none"] is None, "p = 0 means no masks"
    assert abs(r["keep"] - 0.6) < 0.01, f"share of kept units {r['keep']}"
    plain = np.array(r["plain"]); mean1 = np.array(r["mean1"])
    close(mean1, plain, 0.03 * max(1e-9, plain.max()), "E[dropout activation] = activation (inverted scaling)")


# ---------- the explain modes (Detective, Storyteller, Guess first) and Your data ----------

def test_test_split_is_the_same_draw_for_tables(js):
    """a table is split with splitTest; made-up data uses the same function, so the draw did not change."""
    r = js("""const out2 = [];
for (const [task, data, n, seed, frac] of [['cls', 'moons', 120, 3, 0.3], ['reg', 'wave', 80, 7, 0.45], ['cls', 'xor', 40, 1, 0], ['cls', 'circles', 5, 2, 1]]) {
  const D = A.makeData({task, data, n, noise: 0.1, seed, testFrac: frac});
  out2.push({D: D.isTest, S: A.splitTest(D.X.length, seed, frac), frac});
}
out = {cases: out2, big: A.splitTest(20000, 9, 0.3)};""")
    for c in r["cases"]:
        assert c["D"] == c["S"], "makeData and splitTest must hold out the same points"
    assert not any(r["cases"][2]["S"]), "test fraction 0: no test points"
    assert r["cases"][3]["S"][0] is False and all(r["cases"][3]["S"][1:]), "fraction 1: all test but the first point (one training point is kept)"
    share = np.mean(r["big"])
    assert abs(share - 0.3) < 0.01, f"share held out {share:.4f}, expected 0.3"


def test_anatomy_output_sum_adds_up(js):
    """Detective: every connection's flow is w_ji a_i, and the output sum z = b + sum_j w_j a_j (the waterfall's parts
    add up to the bar 'output sum z'), with p = sigmoid(z) or y-hat = z; checked against an independent NumPy pass."""
    for task in ["cls", "reg"]:
        for hidden, feats in [("[]", "['x1', 'x2', 'x1x2']"), ("[4, 3]", "['x1', 'x2']"), ("[8, 8, 8, 8]", "['x1','x2','x1sq','x2sq','x1x2','sin1','sin2']")]:
            r = js(NET + f"""const {{D, F, net}} = build('tanh', '{task}', {hidden}, 'xavier', 5, {feats});
out = {{net, F: F.slice(0, 6), an: F.slice(0, 6).map(x => A.anatomy(net, x))}};""")
            W, b = mats(r["net"]); L = len(W) - 1
            for x, an in zip(r["F"], r["an"]):
                a, z = np_forward(W, b, "tanh", task, x)
                o = an["out"]
                parts = np.array([p["c"] for p in o["parts"]])
                close(parts, W[L][0] * a[L - 1], 1e-13, f"{task}/{hidden} parts w_j a_j")
                close([p["w"] for p in o["parts"]], W[L][0], 1e-15, f"{task}/{hidden} part weights")
                close([p["a"] for p in o["parts"]], a[L - 1], 1e-13, f"{task}/{hidden} part activations")
                close(o["b"] + parts.sum(), o["z"], 1e-12, f"{task}/{hidden} bias + parts = z (adds up)")
                close(o["sum"], o["z"], 1e-12, f"{task}/{hidden} the reported sum")
                tot = abs(o["b"]) + np.abs(parts).sum()
                close([p["share"] for p in o["parts"]] + [o["bShare"]], list(np.abs(parts) / tot) + [abs(o["b"]) / tot], 1e-13, f"{task}/{hidden} shares")
                close(sum(p["share"] for p in o["parts"]) + o["bShare"], 1.0, 1e-12, f"{task}/{hidden} shares add up to 1")
                close(o["z"], z[L][0], 1e-12, f"{task}/{hidden} z against NumPy")
                close(o["yhat"], 1 / (1 + np.exp(-z[L][0])) if task == "cls" else z[L][0], 1e-13, f"{task}/{hidden} output")
                for l in range(1, L + 1):
                    close(an["flow"][l], W[l] * a[l - 1][None, :], 1e-13, f"{task}/{hidden} flows of layer {l}")
                    close(np.array(an["flow"][l]).sum(axis=1) + b[l], z[l], 1e-12, f"{task}/{hidden} flows + bias = z of layer {l}")
                    close(an["z"][l], z[l], 1e-12, f"{task}/{hidden} z of layer {l}")


def test_contributions_are_what_switching_off_changes(js):
    """Contribution of a neuron = z minus z with its output set to 0; of a connection = z minus z with its weight set to 0.
    NumPy switches every one of them off in turn. In the last hidden layer it is w_j a_j, and with the bias it adds up to z."""
    def run(W, b, act, norm, x, off=None):
        a, L = np.array(x, float), len(W) - 1
        for l in range(1, L + 1):
            if off and off[0] == l - 1:
                a = a.copy(); a[off[1]] = 0
            z = W[l] @ a + b[l]
            if l == L:
                return z[0]
            a = ACT[act][0]((z - z.mean()) / np.sqrt(z.var() + 1e-5) if norm else z)
    for act, task, hidden, norm in [("tanh", "cls", [4, 4], False), ("relu", "reg", [5, 3, 4], False), ("sigmoid", "cls", [], False), ("tanh", "cls", [4, 3], True), ("leaky", "reg", [1], False)]:
        r = js(NET + f"""const {{D, F, net}} = build('{act}', '{task}', {hidden}, 'xavier', 5); net.norm = '{'layer' if norm else 'none'}';
out = {{net, F: F.slice(0, 5), c: F.slice(0, 5).map(x => A.contrib(net, x)), p: F.slice(0, 5).map(x => A.contrib(net, x).share.map(A.percents))}};""")
        W, b = mats(r["net"]); L = len(W) - 1; what = f"{act}/{hidden}/{norm}"
        for x, c, p in zip(r["F"], r["c"], r["p"]):
            z = run(W, b, act, norm, x)
            close(c["z"], z, 1e-12, what + " z")
            assert len(c["node"]) == L
            for l in range(L):
                d = np.array([z - run(W, b, act, norm, x, (l, j)) for j in range(len(c["node"][l]))])
                close(c["node"][l], d, 1e-11, f"{what} neurons of column {l}")
                close(c["share"][l], np.abs(d) / np.abs(d).sum() if np.abs(d).sum() > 1e-12 else 0 * d, 1e-9, f"{what} shares of column {l}")
                assert sum(p[l]) in (0, 100) and (sum(p[l]) == 100) == (np.abs(d).sum() > 1e-12), f"{what}: percentages of column {l} add up to {sum(p[l])}"
                assert max(abs(np.array(p[l]) - 100 * np.array(c["share"][l]))) < 1, f"{what}: a percentage is off by 1 or more"
                E = np.zeros_like(W[l + 1])
                for j in range(E.shape[0]):
                    for i in range(E.shape[1]):
                        W2 = [w if w is None else w.copy() for w in W]; W2[l + 1][j, i] = 0
                        E[j, i] = z - run(W2, b, act, norm, x)
                close(c["edge"][l + 1], E, 1e-11, f"{what} connections into layer {l + 1}")
            close(c["b"] + sum(c["node"][L - 1]), z, 1e-12, what + ": bias + last hidden layer = z")


def test_points_added_and_deleted_while_training(js):
    """setData keeps the network, the curves and the epoch; every point is still used once per epoch; untouched data change nothing."""
    r = js("""const mk = () => A.fromLink({h: '4-4', n: 60, bs: 7});
const T = mk(), X = T.cfg.X, y = T.cfg.y, t = T.cfg.isTest; for (let k = 0; k < 9; k++) T.step();
const W = JSON.stringify(T.net.W), it = T.iter, h = T.hist.length, S = mk(); for (let k = 0; k < 9; k++) S.step();
S.setData(S.cfg.X.slice(), y.slice(), t.slice()); const same = [JSON.stringify(S.order) === JSON.stringify(T.order), S.pos === T.pos];
const del = X.findIndex((_, i) => !t[i]), X2 = X.slice(), y2 = y.slice(), t2 = t.slice(); X2.splice(del, 1); y2.splice(del, 1); t2.splice(del, 1);
X2.push([0.5, 0.5]); y2.push(1); t2.push(false); X2.push([-0.5, 0.5]); y2.push(0); t2.push(false);
T.setData(X2, y2, t2);
const kept = JSON.stringify(T.net.W) === W && T.iter === it && T.hist.length === h, order = T.order.slice(), train = T.train.slice(), pos = T.pos, l = T.losses();
const use = []; for (let k = 0; k < 30; k++) { T.step(); use.push(...T.last.idx); }
T.setData(X, y, t); T.step();
out = {same, kept, order, train, pos, use, n: X2.length, F: T.F.length, l, l2: A.dataLoss(JSON.parse(`{"q":${JSON.stringify(T.net)}}`).q, T.train.map(i => T.F[i]), T.train.map(i => y[i])), l3: T.losses().train, nt: [T.train.length, t.filter(v => !v).length], live: T.cfg.X === X};""")
    assert all(r["same"]), "the same points again: the order of the epoch must not change"
    assert r["kept"], "the network, the steps and the curves must stay"
    assert sorted(r["order"]) == sorted(r["train"]) and r["n"] - 1 in r["order"][r["pos"]:] and r["n"] - 2 in r["order"][r["pos"]:], "every training point once, the new ones still to come"
    rest, n = len(r["order"]) - r["pos"], len(r["train"])
    assert sorted(r["use"][:rest]) == sorted(r["order"][r["pos"]:]) and sorted(r["use"][rest:rest + n]) == sorted(r["train"]), "each epoch uses every training point once"
    close(r["l2"], r["l3"], 1e-12, "the loss is over the points that were put back")
    assert r["nt"][0] == r["nt"][1] and r["live"]


def test_one_gradient_step_on_one_example(js):
    """Storyteller's last step: w <- w - eta * delta_j a_i on a copy; NumPy recomputes the gradient by finite
    differences of the single-example loss, and the output and loss before and after."""
    for act, task, lr in [("tanh", "cls", 0.03), ("relu", "cls", 3), ("sigmoid", "reg", 0.5), ("tanh", "reg", 0.01)]:
        r = js(NET + f"""const {{D, F, net}} = build('{act}', '{task}', [4, 3], 'he', 6);
const x = F[4], y = D.y[4], before = JSON.stringify(net), u = A.sgdOne(net, x, y, {lr});
out = {{net, x, y, u, same: JSON.stringify(net) === before}};""")
        W, b = mats(r["net"]); x = np.array(r["x"]); y = r["y"]; u = r["u"]
        assert r["same"], f"{act}/{task}: the live network must not change"
        def loss(Wm, bm):
            a, z = np_forward(Wm, bm, act, task, x); zL = z[-1][0]
            return 0.5 * (zL - y) ** 2 if task == "reg" else np.log1p(np.exp(-abs(zL))) + max(0.0, zL) - y * zL
        h, steps = 1e-6, []
        W2, b2 = mats(u["net"])
        for l in range(1, len(W)):
            g = np.zeros_like(W[l])
            for idx in np.ndindex(W[l].shape):
                Wp = [w if w is None else w.copy() for w in W]; Wp[l][idx] += h
                Wm = [w if w is None else w.copy() for w in W]; Wm[l][idx] -= h
                g[idx] = (loss(Wp, b) - loss(Wm, b)) / (2 * h)
            gb = np.zeros_like(b[l])
            for j in range(len(b[l])):
                bp = [v if v is None else v.copy() for v in b]; bp[l][j] += h
                bm = [v if v is None else v.copy() for v in b]; bm[l][j] -= h
                gb[j] = (loss(W, bp) - loss(W, bm)) / (2 * h)
            close(W2[l], W[l] - lr * g, 1e-7 * max(1, lr), f"{act}/{task} new W{l}")
            close(b2[l], b[l] - lr * gb, 1e-7 * max(1, lr), f"{act}/{task} new b{l}")
            steps += list(np.abs(lr * g).ravel()) + list(np.abs(lr * gb))
        close(u["maxStep"], max(steps), 1e-7 * max(1, lr), f"{act}/{task} largest change")
        a0, z0 = np_forward(W, b, act, task, x); a1, z1 = np_forward(W2, b2, act, task, x)
        close([u["before"]["yhat"], u["after"]["yhat"]], [a0[-1][0], a1[-1][0]], 1e-12, f"{act}/{task} output before and after")
        close([u["before"]["loss"], u["after"]["loss"]], [loss(W, b), loss(W2, b2)], 1e-12, f"{act}/{task} loss before and after")
        if lr <= 0.03:
            assert u["after"]["loss"] < u["before"]["loss"], f"{act}/{task}: a small step must lower the loss of its own example"


# ---------- layer normalization, RMSProp, clipping, schedules, scenarios ----------
def np_forward_ln(W, b, act, task, a0):
    f, L = ACT[act][0], len(W) - 1
    a, z, n = [np.array(a0, float)], [None], [None]
    for l in range(1, L + 1):
        zl = W[l] @ a[-1] + b[l]
        z.append(zl)
        if l == L:
            n.append(None); a.append(zl if task == "reg" else 1 / (1 + np.exp(-zl)))
        else:
            nl = (zl - zl.mean()) / np.sqrt(zl.var() + 1e-5)
            n.append(nl); a.append(f(nl))
    return a, z, n


def test_layer_normalization_forward_and_gradients(js):
    """Hidden sums z -> (z - mean) / sqrt(var + 1e-5), per example, no learned scale (torch.nn.LayerNorm with
    elementwise_affine=False). Forward and the compiled fast path against NumPy; every weight and bias gradient by
    central differences."""
    for act, task in [("tanh", "cls"), ("sigmoid", "reg"), ("leaky", "cls")]:
        r = js(f"""const D = A.makeData({{task: '{task}', data: '{task}' === 'reg' ? 'wave' : 'moons', n: 12, noise: 0.2, seed: 3, testFrac: 0}});
const net = A.createNet({{nIn: 2, hidden: [4, 3], act: '{act}', init: 'xavier', seed: 5, task: '{task}', norm: 'layer'}});
const rr = M.rng(77); net.b.forEach(bl => bl && bl.forEach((_, j) => (bl[j] = 0.2 * rr.normal())));
const x = A.features(D.X[2], ['x1', 'x2']), y = D.y[2], c = A.forward(net, x), d = A.backward(net, c, y), cp = A.compile(net, ['x1', 'x2']);
out = {{net, x, y, a: c.a, d, fast: cp.run(D.X[2]), nt: A.neuronTerms(net, c, 1, 0)}};""")
        W, b = mats(r["net"]); x, y = np.array(r["x"]), r["y"]
        a, z, n = np_forward_ln(W, b, act, task, x)
        for l in range(1, 4):
            close(r["a"][l], a[l], 1e-12, f"{act} a{l}")
        close(r["fast"], a[-1][0], 1e-12, f"{act} compiled network")
        close([r["nt"]["ln"]["n"], r["nt"]["ln"]["mean"]], [n[1][0], z[1].mean()], 1e-12, f"{act} Inspector terms")

        def loss(Wm, bm):
            zL = np_forward_ln(Wm, bm, act, task, x)[1][-1][0]
            return 0.5 * (zL - y) ** 2 if task == "reg" else np.log1p(np.exp(-abs(zL))) + max(0.0, zL) - y * zL
        h = 1e-6
        for l in range(1, 4):
            delta = np.array(r["d"][l])
            g = np.zeros_like(W[l]); gb = np.zeros_like(b[l])
            for idx in np.ndindex(W[l].shape):
                v = []
                for s in (h, -h):
                    Wp = [w if w is None else w.copy() for w in W]; Wp[l][idx] += s; v.append(loss(Wp, b))
                g[idx] = (v[0] - v[1]) / (2 * h)
            for j in range(len(gb)):
                v = []
                for s in (h, -h):
                    bp = [q if q is None else q.copy() for q in b]; bp[l][j] += s; v.append(loss(W, bp))
                gb[j] = (v[0] - v[1]) / (2 * h)
            close(np.outer(delta, a[l - 1]), g, 1e-7, f"{act}/{task} dL/dW{l}")
            close(delta, gb, 1e-7, f"{act}/{task} dL/db{l}")


def test_rmsprop_clipping_and_schedules_follow_pytorch(js):
    """Six steps of RMSProp (alpha 0.9, eps outside the root) with clipping and step decay, replayed in NumPy from the
    gradients the trainer reports; clip_grad_norm_ uses one norm over all weights and biases; StepLR and
    CosineAnnealingLR closed forms."""
    r = js("""const T = A.fromLink({h: '3', act: 'tanh', opt: 'rmsprop', lr: 0.03, cl: 0.05, sd: 'step', se: 10, ws: 4});
const recs = []; for (let k = 0; k < 6; k++) { T.step(); const e = T.edgeInfo ? T.edgeInfo(1, 1, 0) : A.edgeInfo(T, 1, 1, 0); recs.push({e, norm: T.last.norm, scale: T.last.scale, w: T.net.W[1][1][0]}); }
const N = 100, lrs = {}; for (const k of ['none', 'step', 'cosine', 'warmcos']) lrs[k] = Array.from({length: 121}, (_, t) => A.lrAt(k, 0.1, t, N));
out = {recs, lrs, sch: A.SCH, nrm: A.gradNorm([null, [[3, 0], [0, 4]]], [null, [12, 0]]), cs: [A.clipScale(13, 5), A.clipScale(4, 5)]};""")
    close(r["nrm"], 13.0, 1e-12, "norm over weights and biases together")
    close(r["cs"], [5 / (13 + 1e-6), 1.0], 1e-9, "clip factor")
    v = 0.0
    for k, q in enumerate(r["recs"]):
        e = q["e"]
        close(q["scale"], min(1, 0.05 / (q["norm"] + 1e-6)), 1e-12, f"step {k} scale")
        g = e["gSum"] * q["scale"]
        v = 0.9 * v + 0.1 * g * g
        close(e["g"], g, 1e-14, f"step {k} clipped gradient"); close(e["v"], v, 1e-14, f"step {k} v")
        close(e["dw"], -e["lr"] * g / (np.sqrt(v) + 1e-8), 1e-12, f"step {k} update")
    assert any(q["scale"] < 1 for q in r["recs"]), "the limit must be active in this test"
    t = np.arange(121); S = r["sch"]; T = np.minimum(t, 100)
    close(r["lrs"]["none"], np.full(121, 0.1), 1e-15, "constant")
    close(r["lrs"]["cosine"], 0.001 + 0.5 * 0.099 * (1 + np.cos(np.pi * T / 100)), 1e-12, "cosine to 1%")
    st = np.array(r["lrs"]["step"]); vals = np.unique(np.round(st / 0.1, 12))
    close(vals, sorted(0.5 ** k for k in range(S["drops"] + 1)), 1e-12, "step decay halves five times")
    assert np.all(np.diff(st) <= 0), "step decay never rises"
    w = np.array(r["lrs"]["warmcos"]); top = int(np.argmax(w))
    assert 8 <= top <= 11 and abs(w.max() - 0.1) < 1e-12 and np.all(np.diff(w[:top + 1]) > 0) and np.all(np.diff(w[top:]) <= 1e-15), "warm-up rises for a tenth, then falls"


def test_early_stopping_returns_the_best_network_and_can_go_on(js):
    """The run is the plain run up to the stop; the stop comes after exactly `patience` epochs without a new low, brings
    the weights of the best epoch back, and training can go on (the waiting starts again)."""
    r = js("""const s = A.scenario('regul'), o = A.scenarioSet(s, 2), go = (T, n) => { let k = 0; while (k < n && T.step()) k++; return k; };
const S = A.fromLink(o); go(S, 1e5); const P = A.fromLink(Object.assign({}, o, {es: 0})); while (P.epoch < S.stopped.at) P.step();
// a batch may run over the end of an epoch (48 points, batches of 10): the network of the epoch is the one before that step
const B = A.fromLink(Object.assign({}, o, {es: 0})); let before = null; while (B.epoch < S.stopped.best) { before = JSON.parse(JSON.stringify({W: B.net.W, b: B.net.b})); B.step(); }
out = JSON.parse(JSON.stringify({stopped: S.stopped, hist: S.hist, plain: P.hist, W: S.net.W.slice(1), bW: before.W.slice(1), b: S.net.b.slice(1), bb: before.b.slice(1), loss: S.losses().test}));   // (a copy: the run goes on)
const n = go(S, 1e5); out.more = {n, at: S.stopped.at, first: out.stopped.at};
const N = A.fromLink(Object.assign({}, o, {test: 0})); out.noTest = go(N, 400);""")
    test = [h["test"] for h in r["hist"]]
    best, at = r["stopped"]["best"], r["stopped"]["at"]
    assert r["hist"] == r["plain"] and at - best == 10 and test[best] == min(test) and len(test) == at + 1
    for a, b in list(zip(r["W"], r["bW"])) + list(zip(r["b"], r["bb"])):
        close(np.array(a), np.array(b), 1e-15, "weights of the best epoch")
    close(r["loss"], test[best], 1e-15, "loss after the stop")
    assert r["more"]["n"] > 0 and r["more"]["at"] >= r["more"]["first"] + 10
    assert r["noTest"] == 400, "without held-out points early stopping never stops"


def test_augmentation_moves_training_points_only(js):
    """Copies are the point plus normal noise of the chosen size; the data, the test points and the losses keep the real
    points; the batch gradient is the plain gradient at the moved points; 0 changes nothing."""
    r = js("""const s = A.scenario('regul'), o = A.scenarioSet(s, 3), T = A.fromLink(o), i = T.train[0], X0 = JSON.stringify(T.cfg.X);
const q = Array.from({length: 40000}, () => T.jitter(i)); out = {x: T.cfg.X[i], q: [0, 1].map(d => { const v = q.map(c => c[d]), m = v.reduce((a, b) => a + b) / v.length; return [m, Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length)]; })};
const G = A.fromLink(o), net0 = JSON.parse(JSON.stringify(G.net)), l0 = G.losses(); G.step(); const idx = G.last.idx;
const H = A.batchGrad(net0, idx.map(k => A.features(G.copies[k], G.cfg.feats)), idx.map(k => G.cfg.y[k]), {l2: 0, drop: 0});
out.g = G.last.g.slice(1); out.h = H.g.slice(1); for (let k = 0; k < 200; k++) G.step();
out.keys = Object.keys(G.copies).map(Number); out.train = G.train; out.same = JSON.stringify(G.cfg.X) === X0;
const z = A.fromLink(Object.assign({}, o, {au: 0})), p = A.fromLink(A.scenarioSet(s, 0)); for (let k = 0; k < 100; k++) { z.step(); p.step(); } out.zero = JSON.stringify(z.net.W) === JSON.stringify(p.net.W);""")
    for d in (0, 1):
        assert abs(r["q"][d][0] - r["x"][d]) < 0.005 and abs(r["q"][d][1] - 0.2) < 0.005
    for a, b in zip(r["g"], r["h"]):
        close(np.array(a), np.array(b), 1e-14, "gradient at the moved points")
    assert sorted(r["keys"]) == sorted(r["train"]) and r["same"] and r["zero"]


def test_every_scenario_shows_what_its_name_says(js):
    """Each version runs from its own starting weights and five others; medians decide, so that no text depends on one
    lucky draw. The scenario's own draw is checked too, since that is what a student sees first."""
    r = js("""const med = v => v.slice().sort((a, b) => a - b)[v.length >> 1]; out = {};
const mean = v => v.reduce((s, q) => s + q, 0) / v.length;
A.SCENARIOS.forEach(s => { out[s.key] = {}; if (s.bp) return; s.variants.forEach((v, i) => {
  const R = [0, 21, 22, 23, 24].map(ws => { const o = A.scenarioSet(s, i); if (ws) o.ws = ws; const T = A.fromLink(o), n = Math.round((v.stop || s.E) * T.perEpoch()); T.step();
    const h = A.health(T).state, d = T.last.deltaAbs.slice(1).map(mean); for (let k = 1; k < n; k++) if (!T.step()) break;
    const L = T.losses(), H = T.hist, tail = H.slice(-12).map(q => q.train), rough = mean(tail.slice(1).map((q, k) => Math.abs(q - tail[k]))), S = T.steps.slice(-60).map(q => q.loss), noise = mean(S.slice(1).map((q, k) => Math.abs(q - S[k])));
    return {train: isFinite(L.train) ? L.train : 1e300, test: isFinite(L.test) ? L.test : 1e300, best: Math.min(...H.map(q => isFinite(q.test) ? q.test : 1e300)), h, d, rough, noise, div: T.diverged, it: T.iter}; });
  out[s.key][v.key] = {own: R[0], train: med(R.map(q => q.train)), test: med(R.map(q => q.test)), best: med(R.map(q => q.best)), rough: med(R.map(q => q.rough)), noise: med(R.map(q => q.noise)), h: R.map(q => q.h), div: R.filter(q => q.div).length, it: Math.max(...R.map(q => q.it))}; }); });""")
    for who in (lambda q, k: q[k], lambda q, k: q["own"][k]):
        g = r["regul"]
        u, o, e, b, l, v, x, i, n, p, s = (r[k] for k in ["under", "over", "epochs", "batch", "lr", "vanish", "explode", "init", "norm", "opt", "sched"])
        assert who(u["none"], "train") > 0.4 and who(u["two"], "train") > 0.3 and who(u["fix"], "train") < 0.02
        assert who(o["big"], "test") > 2 * who(o["big"], "best") and who(o["l2"], "test") < 0.55 and who(o["small"], "test") < 0.55 and who(o["small"], "train") > who(o["big"], "train")
        assert who(g["none"], "test") > 2 * who(g["none"], "best") and who(g["drop"], "test") < 0.75 * who(g["none"], "test") and max(who(g["stop"], "test"), who(g["aug"], "test")) < 0.56
        assert who(e["few"], "train") > who(e["right"], "train") > who(e["many"], "train") and who(e["right"], "test") < min(who(e["few"], "test"), who(e["many"], "test"))
        assert who(b["one"], "train") < who(b["all"], "train") and who(b["mini"], "train") < who(b["all"], "train") and who(b["one"], "noise") > 1.5 * who(b["mini"], "noise") > 3 * who(b["all"], "noise")
        assert who(l["low"], "train") > 0.6 and who(l["good"], "train") < 0.05 and who(l["high"], "rough") > 5 * who(l["good"], "rough")
        assert who(v["sigmoid"], "train") > 0.65 and who(v["tanh"], "train") < 0.05 and who(v["relu"], "train") < 0.05
        assert who(x["clip"], "train") < 0.06 and who(x["he"], "train") < 0.04
        assert who(i["zeros"], "train") > 0.69 and who(i["small"], "train") > 0.69 and who(i["xavier"], "train") < 0.05 and who(i["large"], "train") < 0.05
        assert who(n["off"], "train") > 0.69 and who(n["ln"], "train") < 0.05
        assert who(p["sgd"], "train") > who(p["momentum"], "train") > 5 * max(who(p["rmsprop"], "train"), who(p["adam"], "train"))
        assert all(who(s["none"], "rough") > 5 * who(s[k], "rough") and who(s["none"], "train") > who(s[k], "train") for k in ["step", "cosine", "warmcos"])
    assert v["sigmoid"]["h"].count("vanishing") >= 4 and set(v["tanh"]["h"] + v["relu"]["h"]) == {"healthy"}
    assert x["large"]["div"] == 5 and x["large"]["it"] <= 7 and set(x["large"]["h"]) == {"exploding"} and set(x["he"]["h"]) == {"healthy"}
    d = x["large"]["own"]["d"]
    assert all(d[k] > d[k + 1] for k in range(4)), "the opening draw: the error grows at every layer on its way back"
    assert set(i["zeros"]["h"]) <= {"zero", "vanishing"} and set(i["small"]["h"]) == {"vanishing"} and set(n["off"]["h"]) == {"vanishing"}


def test_new_switches_off_change_nothing(js):
    """Layer normalization, clipping and schedules are extras: switched off they leave a run identical."""
    r = js("""const run = o => { const T = A.fromLink(Object.assign({h: '4-4', opt: 'adam', lr: 0.03}, o)); for (let k = 0; k < 200; k++) T.step(); return T.net.W; };
out = [run({}), run({nm: 'none', cl: 0, sd: 'none', se: 20}), run({cl: 1e9})];""")
    assert r[0] == r[1], "off must be identical"
    assert r[0] == r[2], "a limit that is never reached changes nothing"
