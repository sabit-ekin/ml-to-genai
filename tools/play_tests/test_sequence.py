"""Sequence models lab (site/js/play/sequence-algo.js): the forward pass of the plain recurrent network (RNN), the LSTM and
the GRU against NumPy code written from section 9.2's matrix equations, and against section 9.2's own C10 (js/widgets-ch09.js,
RNN and one-unit LSTM; C10 has no GRU); every parameter block and every per-step gradient against central differences; a closed
form for the linear recurrence; clipping and Adam against NumPy; the forecasts against NumPy and against leaking the future;
and the claims of the lab's text, at the settings the page opens with, over ten or twenty seeds."""
import json
import numpy as np
from scipy.special import expit
from sklearn.metrics import log_loss, mean_absolute_error

BLOCKS = {"rnn": ["h"], "lstm": ["f", "i", "g", "o"], "gru": ["z", "r", "n"]}
C10 = "const C10 = require(require('path').resolve('site/js/widgets-ch09.js'));"
SOLVE = """const solve = (d, w, seed, over, N) => {
  const o = Object.assign({}, A.DEF[d], over || {});
  const R = A.trainer({ task: 'first', cell: o['c' + w], nh: o.nh, seed, T: o.T, s: o.s, B: o.B, lr: o.lr, opt: o.opt, C: o['k' + w] ? o.C : 0, fb: o.fb, gain: o.gain });
  const D = A.firstBatch(o.T, A.PROBE.B, o.s, A.PROBE.seed), ratio = () => { const g = A.gradByStep(R.net, D), q = g.c || g.h; return q[0] / q[o.T - 1]; };
  const r0 = ratio(); for (let i = 0; i < N; i++) if (!A.trainStep(R)) break;
  return { acc: A.firstLoss(R.net, A.firstBatch(o.T, A.TEST.B, o.s, A.TEST.seed)).acc, r0, r: ratio(), big: Math.max(...R.gn) };
};
const many = (d, w, over, N, k) => Array.from({ length: k }, (_, i) => solve(d, w, i + 1, over, N));
"""


def solved(rows):
    return sum(r["acc"] >= 0.95 for r in rows)


def matrices(p, cell, nx, nh, ny):
    """The flat parameter vector as the matrices of 9.2: W has shape n_h x (n_h + n_x) and acts on [h, x]."""
    out, k = {}, 0
    for b in BLOCKS[cell]:
        q = np.array(p[k:k + nh * (nh + nx + 1)]).reshape(nh, nh + nx + 1); k += q.size
        out[b] = (q[:, :-1], q[:, -1])
    q = np.array(p[k:]).reshape(ny, nh + 1)
    out["y"] = (q[:, :-1], q[:, -1])
    return out


def ref_run(p, cell, nx, nh, ny, X):
    """NumPy, from the matrix equations of section 9.2."""
    W = matrices(p, cell, nx, nh, ny)
    f = lambda b, v: W[b][0] @ v + W[b][1]
    h, c, H, Cs, Y = np.zeros(nh), np.zeros(nh), [], [], []
    for x in np.asarray(X, float).reshape(-1, nx):
        hx = np.concatenate([h, x])
        if cell == "rnn":
            h = np.tanh(f("h", hx))
        elif cell == "lstm":
            c = expit(f("f", hx)) * c + expit(f("i", hx)) * np.tanh(f("g", hx))
            h = expit(f("o", hx)) * np.tanh(c)
        else:
            z, r = expit(f("z", hx)), expit(f("r", hx))
            h = z * h + (1 - z) * np.tanh(f("n", np.concatenate([r * h, x])))      # reset gate before the matrix product
        H.append(h); Cs.append(c); Y.append(f("y", h))
    return np.array(H), np.array(Cs), np.array(Y)


def test_own_exp_and_tanh(js):
    # built from + − × ÷ only, so that a seed gives the same run in every browser
    v = np.concatenate([np.linspace(-40, 40, 4001), np.random.default_rng(1).normal(size=2000) * 0.3, [1e-9, -1e-300, 0, -744, 709, 22.5, -800]])
    r = js(f"const v = {json.dumps(v.tolist())}; out = {{ e: v.map(A.exp), t: v.map(A.tanh), s: v.map(A.sig), n: [A.exp(NaN), A.tanh(NaN)].map(q => q !== q), i: A.exp(710) }};")
    assert np.allclose(r["e"][:-4], np.exp(v[:-4]), rtol=5e-16, atol=0) and r["e"][-1] == 0 and abs(r["e"][-4] - np.exp(-744)) < 1e-322
    assert np.allclose(r["t"], np.tanh(v), rtol=1e-15, atol=0) and np.allclose(r["s"][:-4], expit(v[:-4]), rtol=1e-15, atol=0) and r["n"] == [True, True]
    src = open("site/js/play/sequence-algo.js", encoding="utf-8").read()
    train = src[src.index("forward: one sequence"):src.index("Part A: remember")]
    assert not any(f"Math.{f}(" in train for f in ("exp", "tanh", "pow", "log"))      # nothing engine-dependent inside a training step


def test_forward_matches_numpy(js):
    for cell in BLOCKS:
        for nx, nh, ny, T in ((1, 8, 1, 25), (3, 5, 2, 9), (2, 1, 1, 4)):
            r = js(f"const n = A.init({{ cell: '{cell}', nx: {nx}, nh: {nh}, ny: {ny}, seed: 7, gain: 2 }}), r = M.rng(3), x = Float64Array.from({{ length: {T * nx} }}, () => 2 * r.normal());"
                   f"const S = A.forward(n, x, {T}); out = {{ p: [...n.p], x: [...x], h: [...S.h], c: S.c ? [...S.c] : null, y: [...S.y] }};")
            H, C, Y = ref_run(r["p"], cell, nx, nh, ny, r["x"])
            assert np.allclose(np.array(r["h"]).reshape(T + 1, nh)[1:], H, atol=1e-13, rtol=0), (cell, nx, nh)
            assert np.allclose(np.array(r["y"]).reshape(T, ny), Y, atol=1e-12, rtol=0), (cell, nx, nh)
            if cell == "lstm":
                assert np.allclose(np.array(r["c"]).reshape(T + 1, nh)[1:], C, atol=1e-13, rtol=0)


def test_forward_matches_section_9_2(js):
    # C10.rnnRun with several units and C10.lstmStep with one unit: the code behind the playgrounds of section 9.2
    r = js(C10 + """const T = 14, r = M.rng(9), x = Float64Array.from({ length: 2 * T }, () => r.normal());
      const n = A.init({ cell: 'rnn', nx: 2, nh: 4, seed: 5 }), R = [0, 1, 2, 3].map(j => A.row(n, 'h', j));
      const c = C10.rnnRun(Array.from({ length: T }, (_, t) => [x[2 * t], x[2 * t + 1]]), { Wh: R.map(q => q.wh), Wx: R.map(q => q.wx), b: R.map(q => q.b), act: 'tanh' });
      const a = A.forward(n, x, T);
      const l = A.init({ cell: 'lstm', nx: 1, nh: 1, seed: 11 }), P = {}; ['f', 'i', 'o', 'g'].forEach(b => { const q = A.row(l, b, 0); P[b] = { wh: q.wh[0], wx: q.wx[0], b: q.b }; });
      const S = A.forward(l, x, T); let h = 0, cc = 0; const cmp = [];
      for (let t = 1; t <= T; t++) { const q = C10.lstmStep(x[t - 1], h, cc, P); h = q.h; cc = q.c; cmp.push([h, S.h[t], cc, S.c[t], q.gates.f, S.f[t], q.gates.i, S.i[t], q.gates.o, S.o[t], q.gates.g, S.g[t]]); }
      // 9.2 by hand: one tanh unit, W_h = 0.5, W_x = 1, b = 0, inputs 1, 0, −1
      const e = A.shape({ cell: 'rnn', nh: 1 }); e.p.set([0.5, 1, 0, 1, 0]);
      out = { rnn: c.hs.flat(), mine: [...a.h].slice(4), cmp, hand: [...A.forward(e, [1, 0, -1], 3).h].slice(1) };""")
    assert np.allclose(r["rnn"], r["mine"], atol=1e-14, rtol=0)
    q = np.array(r["cmp"])
    assert np.allclose(q[:, 0::2], q[:, 1::2], atol=1e-14, rtol=0)
    assert [round(v, 3) for v in r["hand"]] == [0.762, 0.363, -0.674], r["hand"]


def test_gradients_match_central_differences(js):
    # every block of every cell, both losses (one answer at the last step; one output at every step), h = 1e-5
    code = """const res = {}, H = 1e-5;
      const D = A.firstBatch(7, 4, 0.9, 21), P = A.prepare(A.wave('two', 60, 0.2, 5).v, 0.7), W = A.windows(P, 8, 3, 2);
      for (const cell of ['rnn', 'lstm', 'gru']) for (const task of ['first', 'wave']) {
        const n = A.init({ cell, nh: 4, seed: 8, gain: 1.5 }), G = new Float64Array(n.n), L = g => (task === 'first' ? A.firstLoss(n, D, g).loss : A.waveLoss(n, P, W, g));
        L(G); const num = [];
        for (let i = 0; i < n.n; i++) { const v = n.p[i]; n.p[i] = v + H; const a = L(); n.p[i] = v - H; const b = L(); n.p[i] = v; num.push((a - b) / (2 * H)); }
        res[cell + '_' + task] = { G: [...G], num, off: n.off, w: n.w, nh: n.nh, n: n.n };
      } out = res;"""
    for key, r in js(code).items():
        cell, nh, w = key.split("_")[0], r["nh"], r["w"]
        G, N = np.array(r["G"]), np.array(r["num"])
        for b in BLOCKS[cell]:
            g, n = (v[r["off"][b]:r["off"][b] + nh * w].reshape(nh, w) for v in (G, N))
            for name, cut in (("W_h", slice(0, nh)), ("W_x", slice(nh, w - 1)), ("b", slice(w - 1, w))):
                rel = np.linalg.norm(g[:, cut] - n[:, cut]) / np.linalg.norm(n[:, cut])
                assert np.linalg.norm(n[:, cut]) > 1e-8 and rel < 1e-4, (key, b, name, rel)
        g, n = G[r["off"]["y"]:], N[r["off"]["y"]:]
        assert np.linalg.norm(g - n) / np.linalg.norm(n) < 1e-4, key


def test_gradients_by_step(js):
    # ∂ℓ/∂h_t and ∂ℓ/∂c_t: restart the cell from a nudged state after step t and take central differences
    code = """const res = {}, T = 9, H = 1e-5, D = A.firstBatch(T, 1, 1, 4);
      for (const cell of ['rnn', 'lstm', 'gru']) {
        const n = A.init({ cell, nh: 3, seed: 6, gain: 2 }), S = A.forward(n, D.X, T), dy = new Float64Array(T); dy[T - 1] = A.sig(S.y[T - 1]) - D.y[0];
        A.backward(n, S, dy, new Float64Array(n.n));
        const rows = [], loss = (t, h, c) => A.bce(A.forward(n, D.X.slice(t), T - t, null, h, c).y[T - t - 1], D.y[0]);
        for (let t = 1; t < T; t++) for (const s of S.c ? ['h', 'c'] : ['h']) for (let j = 0; j < 3; j++) {
          const at = e => { const h = [...S.h.slice(3 * t, 3 * t + 3)], c = S.c ? [...S.c.slice(3 * t, 3 * t + 3)] : null; if (s === 'h') h[j] += e; else { h[j] = S.o[3 * t + j] * Math.tanh(c[j] + e); c[j] += e; } return loss(t, h, c); };
          rows.push([(s === 'h' ? S.gh : S.gc)[3 * t + j], (at(H) - at(-H)) / (2 * H)]);
        }
        const one = A.gradByStep(n, D);
        res[cell] = { rows, norm: one.h, nc: one.c, gh: [...S.gh], gc: S.gc ? [...S.gc] : null };
      } out = res;"""
    for cell, r in js(code).items():
        q = np.array(r["rows"])
        assert np.linalg.norm(q[:, 0] - q[:, 1]) / np.linalg.norm(q[:, 1]) < 1e-6, (cell, q[:6])
        assert np.allclose(np.linalg.norm(np.array(r["gh"]).reshape(-1, 3)[1:], axis=1), r["norm"], rtol=1e-12)
        if cell == "lstm":
            assert np.allclose(np.linalg.norm(np.array(r["gc"]).reshape(-1, 3)[1:], axis=1), r["nc"], rtol=1e-12)


def test_linear_recurrence_closed_form(js):
    # h_t = w h_(t−1), h_0 = 1, L = h_3²/2 = w⁶/2 → dL/dw = 3 w⁵ = 0.09375 at w = 0.5; ∂L/∂h_t = w^(3−t) h_3
    r = js("const n = A.shape({ cell: 'rnn', nh: 1, act: 'linear' }); n.p.set([0.5, 0, 0, 1, 0]); const S = A.forward(n, [0, 0, 0], 3, null, [1]), G = new Float64Array(n.n);"
           "A.backward(n, S, [0, 0, S.y[2]], G); out = { g: G[0], gh: [...S.gh].slice(1), h: [...S.h] };")
    assert r["h"] == [1, 0.5, 0.25, 0.125]
    assert abs(r["g"] - 0.09375) < 1e-15 and np.allclose(r["gh"], [0.03125, 0.0625, 0.125], atol=1e-15), r


def test_clip_and_adam(js):
    r = js("const a = [3, 4], b = [3, 4], z = [0, 0]; out = { n: A.clip(a, 2), a, nb: A.clip(b, 7), b, nz: A.clip(z, 1), z };")
    assert r["n"] == 5 and np.allclose(r["a"], [1.2, 1.6], atol=1e-15) and r["b"] == [3, 4] and r["nb"] == 5 and r["z"] == [0, 0], r
    g = np.random.default_rng(0).normal(size=(6, 5)) * np.array([1e-4, 1, 30, 1e-9, 5])
    r = js(f"const p = Float64Array.of(1, 2, 3, 4, 5), o = A.optInit(5), P = []; for (const g of {json.dumps(g.tolist())}) {{ A.adam(p, g, o, 0.01); P.push([...p]); }} out = P;")
    # closed form: the bias-corrected means are weighted averages of all gradients so far, with weights β^(k−i)
    p = np.arange(1.0, 6.0)
    for k in range(1, 7):
        w1, w2 = 0.9 ** np.arange(k - 1, -1, -1), 0.999 ** np.arange(k - 1, -1, -1)
        m, v = w1 @ g[:k] / w1.sum(), w2 @ g[:k] ** 2 / w2.sum()
        p = p - 0.01 * m / (np.sqrt(v) + 1e-8)
        assert np.allclose(r[k - 1], p, atol=1e-12, rtol=0), k
    # the first Adam step is η |g|/(|g| + ε): close to η whatever the gradient's size, as long as it is far above ε = 1e-8
    first = np.array(r[0]) - np.arange(1.0, 6.0)
    assert np.allclose(first, -0.01 * g[0] / (np.abs(g[0]) + 1e-8), atol=1e-14) and np.all(np.abs(first[[0, 1, 2, 4]]) > 0.0099), first


def test_first_symbol_task(js):
    r = js("const D = A.firstBatch(12, 400, 0.7, 3), n = A.init({ cell: 'gru', nh: 4, seed: 2 }), S = A.space(n, 12), z = []; for (let b = 0; b < 400; b++) z.push(A.forward(n, D.X.subarray(b * 12, b * 12 + 12), 12, S).y[11]);"
           "out = { X: [...D.X], y: [...D.y], z, r: A.firstLoss(n, D), same: JSON.stringify([...A.firstBatch(12, 400, 0.7, 3).X]) === JSON.stringify([...D.X]) };")
    X, y, z = np.array(r["X"]).reshape(400, 12), np.array(r["y"]), np.array(r["z"])
    assert r["same"] and np.array_equal(X[:, 0], 2 * y - 1) and np.abs(X[:, 1:]).max() <= 0.7 and 0.4 < y.mean() < 0.6
    assert abs(r["r"]["loss"] - log_loss(y, expit(z))) < 1e-12 and r["r"]["acc"] == np.mean((z > 0) == y)


def test_terms_and_hand_cells(js):
    # the Inspector's arithmetic adds up to the value drawn, and the hand-set cells do what the lab says
    r = js("""const bad = [];
      for (const cell of ['rnn', 'lstm', 'gru']) { const n = A.init({ cell, nh: 5, seed: 4 }), D = A.firstBatch(10, 1, 1, 8), S = A.forward(n, D.X, 10);
        for (let t = 1; t <= 10; t++) for (const b of A.CELLS[cell].blocks.concat(['y'])) for (let j = 0; j < (b === 'y' ? 1 : 5); j++) { const q = A.terms(n, S, t, b, j), v = b === 'y' ? S.y[t - 1] : S[b][5 * t + j]; if (Math.abs(q.a - v) > 1e-14) bad.push([cell, t, b, j]); } }
      const h = {}; for (const c of ['rnn', 'lstm', 'gru']) { const q = A.handSeq(), S = A.forward(A.hand(c), q.x, q.T); h[c] = { h: [...S.h], c: S.c ? [...S.c] : null, f: S.f ? [...S.f] : null, z: S.z ? [...S.z] : null }; }
      out = { bad, h, x: [...A.handSeq().x] };""")
    assert r["bad"] == []
    v, w = np.array(r["x"]).reshape(12, 2).T
    assert list(np.where(w == 1)[0] + 1) == [1, 7]
    c, g = np.array(r["h"]["lstm"]["c"]), np.array(r["h"]["gru"]["h"])
    for s in (c, g):                                                        # stored at step 1, held, replaced at step 7, held
        assert abs(s[1] - np.tanh(1.5 * 0.8)) < 0.02 and s[6] > 0.9 * s[1] - 0.05 and abs(s[7] - np.tanh(-1.5 * 0.9)) < 0.03 and s[12] < 0.8 * s[7]
    assert abs(r["h"]["lstm"]["f"][2] - expit(5)) < 1e-12 and abs(r["h"]["gru"]["z"][7] - expit(-5)) < 1e-12


def test_forecasts_match_numpy_and_do_not_leak(js):
    for cell in BLOCKS:
        r = js(f"const v = A.wave('two', 90, 0.2, 5).v, P = A.sizes(A.prepare(v, 0.7)), n = A.init({{ cell: '{cell}', nh: 6, seed: 3 }}), o = A.oneStep(n, P), H = A.byHorizon(n, P, o.S, 12);"
               "const u = v.map((q, i) => (i >= P.nt ? q * 9 + 4 : q)), Q = A.sizes(A.prepare(u, 0.7)), oq = A.oneStep(n, Q);"
               "const at = A.windows(P, P.L, 4000, 1).at;"
               "out = { v, nt: P.nt, sc: [P.sc.m, P.sc.sd], sq: [Q.sc.m, Q.sc.sd], p: [...n.p], one: o.pred, oneQ: oq.pred, free: A.freeRun(n, o.S, 70, 12), freeQ: A.freeRun(n, oq.S, P.nt, 5), free0: A.freeRun(n, o.S, P.nt, 5), H, e: A.oneStepError(P, o.pred), hi: Math.max(...at) + P.L, lo: Math.min(...at), L: P.L };")
        v, nt = np.array(r["v"]), r["nt"]
        assert nt == 63 and np.allclose(r["sc"], [v[:nt].mean(), v[:nt].std()], rtol=1e-12) and r["sc"] == r["sq"]        # training statistics only
        assert r["lo"] == 0 and r["hi"] == nt - 1, (r["lo"], r["hi"])                                                 # the last target of a window is the last training value
        z = (v - v[:nt].mean()) / v[:nt].std()
        _, _, Y = ref_run(r["p"], cell, 1, 6, 1, z)
        assert np.allclose(r["one"][1:], Y[:-1, 0], atol=1e-11)
        # changing the test values changes no forecast made before they were seen
        assert r["one"][1:nt + 1] == r["oneQ"][1:nt + 1] and r["free0"] == r["freeQ"] and r["one"][nt + 1] != r["oneQ"][nt + 1]
        seq = list(z[:70]); out = []
        for _ in range(12):                                                  # the slow way: run the whole history again for every value
            out.append(ref_run(r["p"], cell, 1, 6, 1, seq)[2][-1, 0]); seq.append(out[-1])
        assert np.allclose(r["free"], out, atol=1e-10)
        assert abs(r["e"]["model"] - mean_absolute_error(z[nt:], Y[nt - 1:-1, 0]) * v[:nt].std()) < 1e-10
        naive = [np.mean([abs(v[o - 1] - v[o + h]) for o in range(nt, 90 - h)]) for h in range(12)]
        assert np.allclose(r["H"]["naive"], naive, rtol=1e-10) and abs(r["H"]["model"][0] - r["e"]["model"]) < 1e-10 and abs(r["e"]["naive"] - naive[0]) < 1e-10


def test_own_series(js):
    assert "at least 40" in js("out = A.own(Array.from({ length: 39 }, (_, i) => i))")["error"]
    assert "constant" in js("out = A.own(Array.from({ length: 60 }, (_, i) => (i < 45 ? 7 : i)))")["error"]
    assert "not numbers" in js("out = A.own(Array.from({ length: 60 }, (_, i) => (i === 9 ? NaN : i)))")["error"]
    r = js("""const D = require(require('path').resolve('site/js/play/data-algo.js')), res = [];
      for (const k of ['load', 'walk']) { const t = D.parse(A.csv(k)), b = D.build(t, { kind: 'target', label: 1, x: 'row', maxRows: 1000 }); res.push(JSON.stringify(b.raw.t) === JSON.stringify(A.sample(k)) && !b.error); }
      const P = A.own(Array.from({ length: 40 }, (_, i) => Math.sin(i))), R = A.trainer({ task: 'wave', cell: 'lstm', nh: 8, seed: 1, P, L: P.L, B: 16, lr: 0.01, opt: 'adam', C: 1 });
      for (let i = 0; i < 20; i++) A.trainStep(R); const o = A.oneStep(R.net, P);
      out = { res, L: P.L, H: P.H, it: R.it, ok: A.byHorizon(R.net, P, o.S, P.H).model.every(isFinite) };""")
    assert r == {"res": [True, True], "L": 14, "H": 12, "it": 20, "ok": True}, r


def test_vanishing_claims(js):
    # page defaults: delay 30, 8 units, Adam at 0.003, 300 steps
    r = js(SOLVE + "out = { a: many('van', 'a', {}, A.STEPS.van, 20), b: many('van', 'b', {}, A.STEPS.van, 20) };")
    assert solved(r["a"]) == 0 and solved(r["b"]) == 18, (solved(r["a"]), solved(r["b"]))
    s = js("out = A.DEF.van.seed") - 1
    assert r["a"][s]["acc"] < 0.6 and r["a"][s]["r"] < 1e-6 and r["b"][s]["acc"] >= 0.95 and r["b"][s]["r"] > 0.1, (r["a"][s], r["b"][s])
    r = js(SOLVE + "out = { a8: many('van', 'a', { T: 8 }, 300, 10), a12: many('van', 'a', { T: 12 }, 300, 10), b12: many('van', 'b', { T: 12 }, 300, 10), x3: many('van', 'a', { gain: 3 }, 300, 10), fb0: many('van', 'b', { fb: 0 }, 300, 10), b60: many('van', 'b', { T: 60 }, 300, 10) };")
    got = {k: solved(v) for k, v in r.items()}
    assert got == {"a8": 10, "a12": 9, "b12": 10, "x3": 10, "fb0": 0, "b60": 0}, got
    r = js(SOLVE + "out = many('van', 'b', { T: 60, fb: 2 }, 600, 10);")
    assert solved(r) == 7 and r[s]["acc"] >= 0.95, solved(r)


def test_exploding_claims(js):
    # page defaults of the second setup: recurrent weights × 5, plain gradient descent at 0.1, 400 steps, clipping off / at 1
    r = js(SOLVE + "out = { a: many('exp', 'a', {}, A.STEPS.exp, 20), b: many('exp', 'b', {}, A.STEPS.exp, 20) };")
    assert solved(r["a"]) == 11 and solved(r["b"]) == 18, (solved(r["a"]), solved(r["b"]))
    s = js("out = A.DEF.exp.seed") - 1
    assert r["a"][s]["acc"] < 0.6 and r["b"][s]["acc"] >= 0.95 and r["a"][s]["r0"] > 100 and r["a"][s]["big"] > 100, (r["a"][s], r["b"][s])
    assert sum(q["r0"] > 1 for q in r["a"]) == 15            # large weights explode at the start for 15 of 20 seeds, not for all
    r = js(SOLVE + "const o = { opt: 'adam', lr: 0.003 }; out = { a: many('exp', 'a', o, 400, 20), b: many('exp', 'b', o, 400, 20) };")
    assert solved(r["a"]) == 16 and solved(r["b"]) == 16, (solved(r["a"]), solved(r["b"]))       # with Adam, clipping does not change the count


def test_forecast_claims(js):
    code = """const res = {}, w = A.DEF.wave;
      const go = (v, cell, seed, N) => { const P = A.sizes(A.prepare(v, 0.7)), R = A.trainer({ task: 'wave', cell, nh: w.nh, seed, P, L: P.L, B: w.B, lr: w.lr, opt: w.opt, C: w.C, fb: w.fb, gain: w.gain }); for (let i = 0; i < N; i++) A.trainStep(R); const o = A.oneStep(R.net, P); return { e: A.oneStepError(P, o.pred), H: A.byHorizon(R.net, P, o.S, P.H) }; };
      for (const cell of ['rnn', 'lstm', 'gru']) { res[cell] = [1, 2, 3, 4, 5].map(s => go(A.wave('sine', w.n, w.noise, w.ds).v, cell, s, A.STEPS.wave)); res['loud_' + cell] = [1, 2, 3, 4, 5].map(s => go(A.wave('sine', w.n, 0.4, w.ds).v, cell, s, A.STEPS.wave).e); res['walk_' + cell] = [1, 2, 3, 4, 5].map(s => go(A.sample('walk'), cell, s, A.STEPS.wave).e); }
      out = res;"""
    r = js(code)
    floor = 0.2 * np.sqrt(2 / np.pi)                          # the mean absolute error of a perfect forecast: the noise alone
    for cell in BLOCKS:
        for q in r[cell]:
            assert floor * 0.95 < q["e"]["model"] < 1.2 * floor and q["e"]["naive"] > 1.45 * q["e"]["model"], (cell, q["e"])
            n = q["H"]["naive"]
            assert n[9] > 4 * n[0] and n[19] < n[0], n                          # the last value: worst near half a period, good again after a whole one
            assert max(q["H"]["model"]) < 0.35 * n[9] and q["H"]["model"][29] < 2.5 * q["H"]["model"][0], (cell, q["H"]["model"][::5])
        for quiet, loud in zip(r[cell], r["loud_" + cell]):
            assert 1.7 < loud["model"] / quiet["e"]["model"] < 2.4, (cell, loud, quiet["e"])     # twice the noise, about twice the error
        assert all(q["model"] > q["naive"] for q in r["walk_" + cell]), r["walk_" + cell]          # a random walk: nothing beats the last value here


def test_guess_claims_and_slider_ends(js):
    assert abs(0.99 ** 100 - 0.366) < 5e-4 and abs(expit(1) ** 30 - 8.3e-5) < 1e-6 and abs(0.9 ** 20 - 0.122) < 5e-4
    r = js("""const bad = [];
      for (const cell of ['rnn', 'lstm', 'gru']) for (const [T, nh, s, gain, fb, lr, opt] of [[4, 4, 0, 0.5, 0, 0.0003, 'adam'], [60, 16, 1.5, 7, 3, 0.03, 'adam'], [60, 16, 1.5, 7, 0, 1, 'sgd'], [4, 16, 1.5, 7, 3, 1, 'sgd']]) for (const C of [0, 0.1, 10]) {
        const R = A.trainer({ task: 'first', cell, nh, seed: 999, T, s, B: 32, lr, opt, C, fb, gain }), ok = v => v.every(isFinite); for (let i = 0; i < 25; i++) A.trainStep(R);
        const g = A.gradByStep(R.net, A.firstBatch(T, 8, s, 5)), e = A.firstLoss(R.net, A.firstBatch(T, 20, s, 1));
        if (!(R.dead || (ok([...R.net.p]) && ok(R.loss) && ok(g.h) && ok(g.c || [0]) && isFinite(e.loss)))) bad.push([cell, T, opt, C]);
        if (R.dead && ![...R.net.p].every(isFinite)) bad.push(['dead but NaN', cell, T, opt, C]);
      }
      for (const kind of Object.keys(A.WAVES)) for (const nz of [0, 0.6]) for (const cell of ['rnn', 'lstm', 'gru']) { const P = A.sizes(A.prepare(A.wave(kind, 240, nz, 4).v, 0.7)), R = A.trainer({ task: 'wave', cell, nh: 8, seed: 1, P, L: P.L, B: 16, lr: 0.01, opt: 'adam', C: 1 }); for (let i = 0; i < 20; i++) A.trainStep(R); const o = A.oneStep(R.net, P); if (!A.byHorizon(R.net, P, o.S, P.H).model.every(isFinite)) bad.push([kind, nz, cell]); }
      out = bad;""")
    assert r == [], r
