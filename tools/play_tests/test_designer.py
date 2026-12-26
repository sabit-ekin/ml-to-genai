"""Neural network designer (site/js/play/designer-algo.js and designernet-algo.js): every proposal over the whole space of
answers has shapes that fit and no finding; every rule and every check can fire, and every repair removes its finding; shapes,
weights and multiply-adds against an independent count; the small trainer's gradients against central finite differences; the
simple models against scikit-learn; links; and every claim in the scenario texts, trained from several starts.
Real PyTorch (generated code, outputs and gradients) is checked by tools/check_designer_torch.py."""
import itertools
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOAD = f"""const fs = require('fs'), N = A.NET;
N.TEXT.tumors = fs.readFileSync({json.dumps(os.path.join(ROOT, 'site/data/samples/breast-cancer.csv'))}, 'utf8'); N.TEXT.wine = fs.readFileSync({json.dumps(os.path.join(ROOT, 'site/data/samples/wine.csv'))}, 'utf8');
"""


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} vs {b.shape}"
    err = np.max(np.abs(a - b)) if a.size else 0.0
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


# every combination of the visible answers of one kind of data (without "I don't know", which test_unknown covers)
SPACE = """
const kind = KIND, bad = [], fired = {}, seen = {}; let n = 0;
const go = (a, left) => {
  if (!left.length) {
    n++; const p = A.propose(a), c = A.compute(a, p.d);
    p.cards.forEach(x => { fired[x.rule] = 1; for (const k of ['value', 'why', 'alt']) if (typeof x[k] !== 'string' || !x[k] || /undefined|NaN|null|\\u2014|\\u2013/.test(x[k])) bad.push([a, x.rule, k, x[k]]);
      if (x.value.length > 44) bad.push([a, x.rule, 'long value', x.value]); if (x.why.length > 112) bad.push([a, x.rule, 'long why', x.why]); if (x.alt.length > 90) bad.push([a, x.rule, 'long alt', x.alt]); if (!x.from.length) bad.push([a, x.rule, 'no answer named']); });
    if (!c.ok) bad.push([a, 'shape', A.toLink(a, p.d).net, c.rows[c.broken].err.msg]);
    const f = A.check(a, p.d); if (f.length) bad.push([a, 'finding', f.map(x => x.id + ': ' + x.text)]);
    if (p.d.layers.length > A.MAX_LAYERS - 1) bad.push([a, 'too many layers']);
    const key = JSON.stringify(p.d); if (!seen[key]) { seen[key] = 1; const q = A.fromLink(JSON.parse(JSON.stringify(A.toLink(a, p.d)))); if (JSON.stringify(q.d) !== key) bad.push([a, 'link', key, JSON.stringify(q.d)]); }
    return;
  }
  const q = left[0]; if (!A.visible(q, a)) return go(a, left.slice(1));
  for (const [v] of A.optsOf(q, a)) if (v !== 'dk') { const b = Object.assign({}, a, { [q.id]: v }); go(b, left.slice(1)); if (bad.length > 5) return; }
};
const start = A.tidy({ kind }), order = ['goal'].concat(A.QUESTIONS.map(q => q.id).filter(k => k !== 'goal' && k !== 'kind')).map(k => A.QUESTIONS.find(q => q.id === k));
for (const [goal] of A.optsOf(order[0], start)) go(A.tidy({ kind, goal }), order.slice(1));
out = { n, bad, fired: Object.keys(fired), designs: Object.keys(seen).length };
"""


def space(js, kind, least):
    r = js(SPACE.replace("KIND", json.dumps(kind)))
    assert not r["bad"], f"{kind}: {json.dumps(r['bad'][:3])[:900]}"
    assert r["n"] >= least and r["designs"] > 8, f"{kind}: only {r['n']} answers, {r['designs']} designs"
    return r


def test_space_table(js): space(js, "table", 5000)
def test_space_image(js): space(js, "image", 50000)
def test_space_text(js): space(js, "text", 5000)
def test_space_series(js): space(js, "series", 10000)
def test_space_graph(js): space(js, "graph", 5000)


def test_every_rule_fires_and_has_a_reason(js):
    r = js("""
const fired = {}, rnd = M.rng(5), all = A.RULES.map(x => x.id); let same = 0;
for (let i = 0; i < 60000; i++) { const a = {}; for (const q of A.QUESTIONS) a[q.id] = q.opts[rnd.int(q.opts.length)][0]; const b = A.tidy(a); A.propose(b).cards.forEach(c => (fired[c.rule] = (fired[c.rule] || 0) + 1)); }
out = { never: all.filter(x => !fired[x]), twice: all.filter((x, i) => all.indexOf(x) !== i), parts: A.PARTS.map(p => p[0]), used: [...new Set(A.RULES.map(x => x.part))], notes: [...new Set(A.RULES.concat(A.LINTS, Object.values(A.LAYERS)).map(x => x.notes))],
  from: A.RULES.filter(x => !x.from.every(k => A.QUESTIONS.some(q => q.id === k))).map(x => x.id), sorts: A.RULES.filter(x => !A.SORTS[x.sort]).map(x => x.id), scn: A.SCENARIOS.map(s => s.notes) };
""")
    assert not r["never"], f"rules that never fire: {r['never']}"
    assert not r["twice"] and not r["from"] and not r["sorts"], r
    assert set(r["parts"]) == set(r["used"])
    plan = open(os.path.join(ROOT, "site/js/course-plan.js")).read()
    ready = set(re.findall(r"'(\d+\.\d+)'|\"(\d+\.\d+)\"", plan[plan.index("ready"):]))
    ready = {a or b for a, b in ready}
    assert len(ready) > 50, "could not read the ready list"
    miss = [n for n in r["notes"] + r["scn"] if n not in ready]
    assert not miss, f"notes that do not exist: {miss}"


def test_every_answer_matters(js):
    """each option of each question changes the proposal for some answers; "I don't know" acts like its assumption"""
    r = js("""
const rnd = M.rng(9), hit = {}, dk = [];
for (let i = 0; i < 12000; i++) { const a = {}; for (const q of A.QUESTIONS) a[q.id] = q.opts[rnd.int(q.opts.length)][0]; const b = A.tidy(a), base = JSON.stringify(A.propose(b).cards.map(c => [c.value, c.why]));
  const q = A.QUESTIONS[i % A.QUESTIONS.length]; if (!A.visible(q, b)) continue;
  for (const [v] of A.optsOf(q, b)) { if (v === b[q.id]) continue; const e = A.tidy(Object.assign({}, b, { [q.id]: v })); if (JSON.stringify(A.propose(e).cards.map(c => [c.value, c.why])) !== base || A.compute(e, A.propose(e).d).macs !== A.compute(b, A.propose(b).d).macs) hit[q.id + '=' + v] = 1; }
  if (q.dk) { const x = Object.assign({}, b, { [q.id]: 'dk' }), y = Object.assign({}, b, { [q.id]: q.dk.as }); if (JSON.stringify(A.propose(x)) .replace(/"unknown":.*?\\]/, '') !== JSON.stringify(A.propose(y)).replace(/"unknown":.*?\\]/, '')) dk.push(q.id); } }
out = { miss: A.QUESTIONS.flatMap(q => q.opts.filter(o => o[0] !== 'dk' && !hit[q.id + '=' + o[0]]).map(o => q.id + '=' + o[0])), dk: dk.length };
""")
    assert not r["miss"], f"answers that change nothing: {r['miss']}"
    assert r["dk"] == 0


def test_findings_and_repairs(js):
    """random edits: every check fires at least once, and every repair removes the finding it belongs to (repairs may need a few rounds for shapes)"""
    r = js("""
const rnd = M.rng(3), fired = {}, bad = [], pick = v => v[rnd.int(v.length)]; let many = 0;
for (let i = 0; i < 26000 && bad.length < 5; i++) {
  const o = {}; for (const q of A.QUESTIONS) o[q.id] = pick(q.opts)[0]; const a = A.tidy(o), r = A.resolve(a), d = A.clone(A.propose(a).d);
  const k = 1 + rnd.int(4); for (let e = 0; e < k; e++) { const w = rnd.int(6);
    if (w === 0 && d.layers.length) d.layers.splice(rnd.int(d.layers.length), 1); else if (w === 1 && d.layers.length < A.MAX_LAYERS - 1) d.layers.splice(rnd.int(d.layers.length + 1), 0, A.fresh(pick(A.paletteOf(r)), r));
    else if (w === 2) { const c = pick(Object.keys(A.CHOICES)); d[c] = pick(A.CHOICES[c])[0]; } else if (w === 3) { const c = pick(Object.keys(A.NUMS)); d[c] = pick(A.NUMS[c]); } else if (w === 4) { d.es = 0; d.do = 0; d.wd = 0; if (rnd() < 0.5) d.layers = Array.from({ length: 8 }, () => ({ t: r.kind === 'graph' ? 'gcn' : 'fc', n: 256 })); } else { d.act = pick(['sigmoid', 'none', 'tanh']); d.nm = 'none'; if (d.layers.length) { const L = pick(d.layers); if (L.h && L.t === 'enc') L.h = pick([3, 5, 7]); if (L.n) L.n = pick(A.WIDTHS); } } }
  let cur = d, f = A.check(a, cur), round = 0;
  for (const x of f) { fired[x.id] = (fired[x.id] || 0) + 1; if (!/^[A-Z0-9“"]/.test(x.text) || /undefined|NaN/.test(x.text + x.fix)) bad.push([x.id, x.text]);
    if (x.id !== 'shape') { const g = A.check(a, x.next).find(y => y.id === x.id); if (g) bad.push([x.id, 'still there', x.fix, A.toLink(a, d), A.toLink(a, x.next).net]); } }
  while (f.length && round < 24) { cur = f[0].next; f = A.check(a, cur); round++; if (cur.layers.length > A.MAX_LAYERS + 3) break; }   // press the first repair until nothing is left
  if (f.length) bad.push(['never ends', f[0].id, f[0].text, A.toLink(a, d), A.toLink(a, cur).net]);
}
out = { bad, fired, never: A.LINTS.map(l => l.id).filter(x => !fired[x]) };
""")
    assert not r["bad"], json.dumps(r["bad"][:3])[:1500]
    assert not r["never"], f"checks that never fire: {r['never']} {r['fired']}"


def count(net, sh, nm, vocab, T_out=None):
    """an independent count: weights, multiply-adds and the output shape of a list of layers"""
    P = Mc = 0
    for t, *v in net:
        n2 = 0 if nm == "none" else 2
        if t == "fc":
            n = v[0]; rep = sh[0] if len(sh) == 2 else 1; P += np.zeros((n, sh[-1])).size + n + n2 * n; Mc += rep * n * sh[-1]; sh = (*sh[:-1], n)
        elif t in ("conv", "sep"):
            n, k, s = v; c, h, w = sh; H, W = len(range(0, h + 2 * (k // 2) - k + 1, s)), len(range(0, w + 2 * (k // 2) - k + 1, s))
            if t == "conv": P += np.zeros((n, c, k, k)).size + n; Mc += H * W * n * c * k * k
            else: P += c * k * k + c + c * n + n; Mc += H * W * (c * k * k + c * n)
            P += n2 * n; sh = (n, H, W)
        elif t == "res":
            n, s = v; c, h, w = sh; H = len(range(0, h, s)); W = len(range(0, w, s)); P += 9 * c * n + 2 * n + 9 * n * n + 2 * n; Mc += H * W * (9 * c * n + 9 * n * n)
            if c != n or s > 1: P += c * n + 2 * n; Mc += H * W * c * n
            sh = (n, H, W)
        elif t == "pool": sh = (sh[0], sh[1] // v[0], sh[2] // v[0]) if len(sh) == 3 else (sh[0] // v[0], sh[1])
        elif t == "gap": sh = (sh[0],) if len(sh) == 3 else (sh[1],)
        elif t == "flat": sh = (int(np.prod(sh)),)
        elif t == "last": sh = (sh[1],)
        elif t == "emb": P += vocab * v[0]; sh = (sh[0], v[0])
        elif t == "pos": P += sh[0] * sh[1]
        elif t == "ln": P += 2 * sh[-1]
        elif t == "enc": T, d = sh; P += 4 * (d * d + d) + (d * 4 * d + 4 * d) + (4 * d * d + d) + 2 * 2 * d; Mc += T * 4 * d * d + 2 * T * T * d + 2 * T * d * 4 * d
        elif t in ("gru", "lstm"): g = 3 if t == "gru" else 4; T, f = sh; n = v[0]; P += g * (f * n + n * n + n + n); Mc += T * g * (f * n + n * n); sh = (T, n)
        elif t == "cv": n, k, s = v; T, f = sh; L = len(range(0, T + 2 * (k // 2) - k + 1, s)); P += k * f * n + n + n2 * n; Mc += L * k * f * n; sh = (L, n)
        elif t == "gcn": n = v[0]; N, f = sh; P += f * n + n + n2 * n; Mc += N * N * f + N * f * n; sh = (N, n)
        elif t == "vae": f = sh[0]; P += 2 * v[0] * f + 2 * v[0]; Mc += 2 * v[0] * f; sh = (v[0],)
        elif t == "grid": sh = (v[0], v[1], v[1])
        elif t == "up": c, h, w = sh; P += 16 * c * v[0] + v[0] + n2 * v[0]; Mc += 16 * c * v[0] * h * w; sh = (v[0], 2 * h, 2 * w)
        else: raise AssertionError(t)
    return P, Mc, sh


def test_counts(js):
    r = js("""
const rnd = M.rng(17), rows = [];
while (rows.length < 1500) { const o = {}; for (const q of A.QUESTIONS) o[q.id] = q.opts[rnd.int(q.opts.length)][0]; const a = A.tidy(o), r = A.resolve(a), d = A.clone(A.propose(a).d);
  for (let e = rnd.int(4); e > 0; e--) { if (rnd() < 0.5 && d.layers.length < 11) d.layers.splice(rnd.int(d.layers.length + 1), 0, A.fresh(A.paletteOf(r)[rnd.int(A.paletteOf(r).length)], r)); const L = d.layers[rnd.int(d.layers.length)]; if (L && L.n) L.n = A.WIDTHS[rnd.int(A.WIDTHS.length)]; if (L && L.s) L.s = 1 + rnd.int(3); }
  d.nm = ['none', 'bn', 'ln'][rnd.int(3)]; const c = A.compute(a, d); if (!c.ok || d.layers.some(l => l.t === 'bb')) continue;
  const last = c.rows[c.rows.length - 1]; rows.push({ net: d.layers.map(L => [L.t].concat(Object.keys(A.LAYERS[L.t].args).map(k => L[k]))), nm: d.nm, inp: c.input.d, vocab: r.vocab, p: c.params, m: c.macs, before: last.inp.d, out: last.out.d, lastp: last.p, lastm: last.m, conv: !!last.conv, units: A.units(r, d), mem: c.mem, steps: c.steps, n: r.n, bs: d.bs }); }
out = rows;
""")
    kinds = set()
    for x in r:
        P, Mc, sh = count([tuple(t) for t in x["net"]], tuple(x["inp"]), x["nm"], x["vocab"])
        assert list(sh) == x["before"], (x, sh)
        f = sh[0] if x["conv"] else sh[-1]
        if x["conv"]: ch = x["out"][0]; lp, lm = 9 * f * ch + ch, 9 * f * ch * sh[1] * sh[2]
        else: lp, lm = (f + 1) * x["units"], f * x["units"] * (sh[0] if len(sh) == 2 else 1)
        assert (lp, lm) == (x["lastp"], x["lastm"]), x
        assert (P + lp, Mc + lm) == (x["p"], x["m"]), (x, P + lp, Mc + lm)
        assert x["mem"] == 4 * x["p"] and x["steps"] == int(np.ceil(round(0.7 * x["n"]) / x["bs"]))
        kinds |= {t[0] for t in x["net"]}
    assert len(kinds) == 19, f"layers not covered: {sorted(kinds)}"


def test_backbones_agree_with_the_notes(js):
    r = js("out = [A.BACKBONES, A.compute(A.tidy({ kind: 'image', goal: 'many', k: '3', px: '224', n: '1000' }), A.fromLink({ kind: 'image', goal: 'many', k: '3', px: '224', n: '1000', net: 'bbrn.0' }).d)]")
    B, c = r
    assert c["params"] == 11178051 and c["trainable"] == 1539, "Section 9.5: ResNet-18 with a head for 3 classes"
    assert B["rf"]["params"] + 2049000 == 25557032 and B["rf"]["last"] == 14964736 and B["rn"]["last"] == 8393728
    d = 768
    assert B["gp"]["params"] == 50257 * d + 1024 * d + 12 * (12 * d * d + 13 * d) + 2 * d
    assert B["db"]["params"] == 30522 * d + 512 * d + 2 * d + 6 * (12 * d * d + 13 * d)


def test_trainer_gradients(js):
    """dL/dw of every kind of step against central finite differences, in double precision"""
    r = js("""
const cases = [
  ['fc4-fc3', { kind: 'table', goal: 'number', d: '4' }, { act: 'tanh' }], ['fc5', { kind: 'table', goal: 'two', d: '4' }, { act: 'gelu', nm: 'ln', cw: 1 }], ['fc5', { kind: 'table', goal: 'many', k: '3', d: '4' }, { act: 'sigmoid', nm: 'bn', cw: 1 }], ['fc6', { kind: 'table', goal: 'number', d: '4' }, { act: 'leaky', lo: 'huber' }], ['fc6', { kind: 'table', goal: 'number', d: '4' }, { act: 'tanh', lo: 'mae' }],
  ['conv3.3.1-pool2-conv4.3.2-flat', { kind: 'image', goal: 'many', k: '3', px: '8' }, { act: 'tanh', nm: 'bn' }], ['conv3.3.1-conv2.3.2-gap', { kind: 'image', goal: 'two', px: '8' }, { act: 'tanh', nm: 'ln', ou: 'softmax', lo: 'ce' }],
  ['cv4.5.2-pool2-cv3.3.1-gap', { kind: 'series', goal: 'many', k: '3', t: '32', c: '3' }, { act: 'tanh', nm: 'bn' }], ['cv4.3.1-gru3-last', { kind: 'series', goal: 'seq', t: '32', c: '1' }, { act: 'tanh', nm: 'ln' }], ['gru4-gap', { kind: 'series', goal: 'number', t: '32', c: '3' }, {}],
  ['emb3-gru3-last', { kind: 'text', goal: 'two', len: '20', pre: 'no' }, {}], ['emb4-gap-fc3', { kind: 'text', goal: 'two', len: '20', pre: 'no' }, { act: 'tanh' }], ['gcn4-gcn3-gap', { kind: 'graph', goal: 'two', nodes: '12', f: '4' }, { act: 'tanh', nm: 'ln' }], ['gcn4-flat', { kind: 'graph', goal: 'number', nodes: '12', f: '4' }, { act: 'tanh', nm: 'bn' }]];
out = cases.map(([net, q, e], ci) => {
  const a = A.tidy(q), d = Object.assign(A.fromLink(Object.assign({}, a, { net })).d, { do: 0, ini: 'xavier' }, e), r0 = A.resolve(a), r = Object.assign(r0, a.kind === 'text' ? { vocab: 9 } : {}), s = A.steps(r, d), g = M.rng(ci + 2), B = 5, U = A.units(r, d), nx = A.size(s.c.input);
  if (s.why) return [net, s.why];
  const x = a.kind === 'text' ? Int32Array.from({ length: B * nx }, () => g.int(9)) : Float64Array.from({ length: B * nx }, () => g.normal()), links = a.kind === 'graph' ? Array.from({ length: B }, () => { const S = new Float64Array(144); for (let i = 0; i < 12; i++) for (let j = 0; j <= i; j++) if (i === j || g() < 0.2) S[i * 12 + j] = S[j * 12 + i] = 0.1 + g(); return S; }) : null;
  const y = Array.from({ length: B }, () => (d.lo === 'ce' ? g.int(U) : d.lo === 'bce' ? g.int(2) : U === 1 ? 3 * g.normal() : Array.from({ length: U }, () => g.normal()))), cw = d.cw ? Array.from({ length: Math.max(2, U) }, (_, k) => 0.5 + k) : null;
  const net1 = A.NET.build(s.steps, d.ini, 3), L = () => A.NET.lossOf(d.lo, net1.forward(x, B, true, links), y, U, cw).L; net1.zero(); const l = A.NET.lossOf(d.lo, net1.forward(x, B, true, links), y, U, cw); net1.backward(l.g); const an = net1.params.map(p => p.g.slice()); let worst = 0, big = 0;
  net1.params.forEach((p, q2) => { for (let t = 0; t < Math.min(12, p.w.length); t++) { const i = p.w.length <= 12 ? t : g.int(p.w.length), w = p.w[i], h = 1e-5; p.w[i] = w + h; const u = L(); p.w[i] = w - h; const v = L(); p.w[i] = w; worst = Math.max(worst, Math.abs((u - v) / (2 * h) - an[q2][i])); big = Math.max(big, Math.abs(an[q2][i])); } });
  return [net + ' ' + d.lo, worst, big, net1.count, s.c.params]; });
""")
    for row in r:
        assert len(row) == 5, f"cannot train here: {row}"
        name, worst, big, n, p = row
        assert big > 1e-4 and worst < 2e-6, f"{name}: finite differences differ by {worst:.2e} (largest gradient {big:.2e})"
        assert n == p, f"{name}: the trainer has {n} weights, the design {p}"


def test_simple_models_against_sklearn(js):
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
    from sklearn.naive_bayes import MultinomialNB
    r = js(LOAD + """
const at = (Z, ids) => ids.map(i => Array.from(Z[i].length ? Z[i] : [Z[i]])), go = (id, n) => { const D = N.make(id, n, 1), te = D.test.slice(0, 300), X = D.train.map(i => D.X[i]), y = D.train.map(i => D.y[i]); return { D, te, X, y, X0: at(D.X, D.train), X1: at(D.X, te), y1: te.map(i => D.y[i]) }; };
const h = go('houses', 300), f = go('fraud', 3000), w = go('wine', 178), t = go('tumors', 569), s = go('spam', 300), pack = (q, m) => ({ X0: q.X0, y0: q.y, X1: q.X1, y1: q.y1, p: Object.fromEntries(Object.entries(m).map(([k, fn]) => [k, q.te.map(i => fn(q.D.X[i]))])) });
const fb = N.boost(f.X, f.y, 2);
out = { h: pack(h, { b: N.boost(h.X, h.y, 0), l: N.leastSquares(h.X, h.y) }), f: pack(f, { b: fb, l: N.logistic(f.X, f.y, 2) }), w: pack(w, { b: N.boost(w.X, w.y, 3), l: N.logistic(w.X, w.y, 3) }), t: pack(t, { l: N.logistic(t.X, t.y, 2) }), s: Object.assign(pack(s, { nb: N.naiveBayes(s.X, s.y, 2, s.D.V) }), { V: s.D.V }), sc: N.score(f.D, f.te.map(i => fb(f.D.X[i])), f.te), stump: { h: pack(h, { b: N.boost(h.X, h.y, 0, { depth: 1 }) }).p.b, w: pack(w, { b: N.boost(w.X, w.y, 3, { depth: 1, rounds: 20 }) }).p.b } };
""")
    q = r["h"]; kw = dict(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=0)
    # stumps agree to the last digit; in deeper trees, nodes with two or three rows have equally good splits, and scikit-learn picks one at random
    close(r["stump"]["h"], GradientBoostingRegressor(**{**kw, "max_depth": 1}).fit(q["X0"], q["y0"]).predict(q["X1"]), 1e-3, "boosted stumps, prices")
    sk = GradientBoostingRegressor(**kw).fit(q["X0"], q["y0"]).predict(q["X1"]); e = lambda v: np.sqrt(np.mean((np.array(v) - q["y1"]) ** 2))
    assert abs(e(q["p"]["b"]) / e(sk) - 1) < 0.05 and np.corrcoef(q["p"]["b"], sk)[0, 1] > 0.995, ("boosted trees, prices", e(q["p"]["b"]), e(sk))
    close(q["p"]["l"], LinearRegression().fit(q["X0"], q["y0"]).predict(q["X1"]), 5e-2, "linear regression, prices (tiny ridge)")
    q = r["f"]
    sk = GradientBoostingClassifier(**kw).fit(q["X0"], q["y0"]).predict_proba(q["X1"])
    assert np.mean(np.abs(np.array(q["p"]["b"]) - sk)) < 0.02, "boosted trees, fraud"
    close(q["p"]["l"], LogisticRegression(C=1.0, tol=1e-10, max_iter=5000).fit(q["X0"], q["y0"]).predict_proba(q["X1"]), 1e-4, "logistic regression, fraud")
    q = r["w"]
    close(r["stump"]["w"], GradientBoostingClassifier(**{**kw, "max_depth": 1, "n_estimators": 20}).fit(q["X0"], q["y0"]).predict_proba(q["X1"]), 1e-3, "boosted stumps, wine")
    sk = GradientBoostingClassifier(**kw).fit(q["X0"], q["y0"]).predict_proba(q["X1"])
    assert np.mean(np.argmax(sk, 1) == np.argmax(q["p"]["b"], 1)) > 0.95, "boosted trees, wine"
    close(q["p"]["l"], LogisticRegression(C=1.0, tol=1e-10, max_iter=9000).fit(q["X0"], q["y0"]).predict_proba(q["X1"]), 0.02, "softmax regression, wine")
    q = r["t"]
    close(q["p"]["l"], LogisticRegression(C=1.0, tol=1e-10, max_iter=9000).fit(q["X0"], q["y0"]).predict_proba(q["X1"]), 1e-3, "logistic regression, tumors")
    q = r["s"]; cnt = lambda X: np.array([np.bincount(np.array(x, int), minlength=q["V"]) for x in X])
    close(q["p"]["nb"], MultinomialNB().fit(cnt(q["X0"]), q["y0"]).predict_proba(cnt(q["X1"])), 1e-9, "naive Bayes, spam")
    p = np.array(r["f"]["p"]["b"])[:, 1]; y = np.array(r["f"]["y1"]); hat = p > 0.5; s = r["sc"]
    close([s["ap"], s["recall"], s["precision"], s["f1"]], [average_precision_score(y, p), recall_score(y, hat), precision_score(y, hat, zero_division=0), f1_score(y, hat, average="macro")], 1e-9, "scores")


def test_learning_rates_and_split(js):
    r = js(LOAD + """
const D = N.make('houses', 300, 1), G = N.make('digits', 1000, 1), W = N.make('demand', 1000, 1);
out = { cos: [0, 5, 10].map(e => N.lrAt('cosine', 1, e, 10)), warm: [0, 1, 2, 3, 40].map(e => N.lrAt('warm', 1, e, 40)), parts: [D, G, W].map(Q => [Q.train.length, Q.val.length, Q.test.length, new Set(Q.train.concat(Q.val, Q.test)).size]), mean: D.train.reduce((s, i) => s + D.X[i][0], 0) / D.train.length, frac: N.make('fraud', 3000, 1).y.reduce((a, b) => a + b) / N.make('fraud', 3000, 1).y.length };
""")
    close(r["cos"], [1, 0.5, 0], 1e-12, "cosine"); close(r["warm"], [0.1, 0.55, 1, 0.5 * (1 + np.cos(np.pi / 38)), 0], 1e-12, "warm-up")
    for a, b, c, u in r["parts"]: assert a + b + c == u, "an example is in two parts"
    assert abs(r["mean"]) < 1e-9 and abs(r["frac"] - 0.02) < 1e-9


def runs(js, key, seeds=3):
    return js(LOAD + f"const KEY = {json.dumps(key)}, SEEDS = {seeds};" + """
const s = A.scenario(KEY), res = {}, base = []; for (let sd = 1; sd <= SEEDS; sd++) { let D = null; s.variants.forEach((v, i) => { const { a, d } = A.fromLink(A.scenarioSet(s, i)), T = A.trainable(a, d); if (T.why) return; if (!D) { D = N.make(T.id, +a.n, sd); base.push(Object.fromEntries(N.baselines(D).map(b => [b.key, b.score]))); }
  const R = N.run({ steps: T.steps, data: D, d, seed: sd }), h = R.hist; (res[v.key] = res[v.key] || []).push(Object.assign(R.test(), { params: R.net.count, train: h[h.length - 1].train, val: h[h.length - 1].val, macs: T.c.macs })); }); }
out = { res, base };
""")


def col(rows, k): return np.array([x[k] for x in rows], float)


def test_claim_house(js):
    r = runs(js, "house", 5); lin, tree = col([b["linear"] for b in r["base"]], "rmse"), col([b["trees"] for b in r["base"]], "rmse")
    plan, big, none = (col(r["res"][k], "rmse") for k in ("plan", "big", "none"))
    assert np.mean(plan) > np.mean(lin) - 1.5 and np.all(big > lin) and np.mean(big) > np.mean(plan), (plan, big, lin, tree)
    assert np.all(np.abs(none / lin - 1) < 0.08), ("no hidden layer = linear regression", none, lin)
    assert r["res"]["big"][0]["params"] > 300 * 210 and np.all(col(r["res"]["big"], "train") < 0.5 * col(r["res"]["big"], "val"))


def test_claim_spam(js):
    r = runs(js, "spam", 4); nb = col([b["nb"] for b in r["base"]], "acc"); bag, gru = col(r["res"]["bag"], "acc"), col(r["res"]["gru"], "acc")
    assert np.mean(nb) > np.mean(bag) > 0.75 and np.mean(gru) > 0.7, (nb, bag, gru)
    assert r["res"]["gru"][0]["macs"] > 20 * r["res"]["bag"][0]["macs"]


def test_claim_digits(js):
    r = runs(js, "digits", 2); lin = col([b["linear"] for b in r["base"]], "acc"); c, d, s = (col(r["res"][k], "acc") for k in ("conv", "dense", "sig"))
    assert np.all(c > lin) and np.mean(c) > np.mean(d) and np.all(s < d - 0.05), (c, d, s, lin)


def test_claim_motion(js):
    r = runs(js, "motion", 2); lin = col([b["linear"] for b in r["base"]], "acc"); g, c, d = (col(r["res"][k], "acc") for k in ("gru", "conv", "dense"))
    assert np.all(lin < 0.45) and np.all(g > d) and np.all(c > d) and np.all(c > 0.97) and np.all(g > 0.97), (g, c, d, lin)
    assert r["res"]["gru"][0]["params"] < r["res"]["dense"][0]["params"]


def test_claim_fraud(js):
    r = runs(js, "fraud", 5); w, p = r["res"]["weights"], r["res"]["plain"]
    assert np.all(col(w, "recall") > 0.6) and np.all(col(p, "recall") < 0.5), (col(w, "recall"), col(p, "recall"))
    assert np.all(col(w, "alarms") > 3 * col(p, "alarms")) and np.all(col(w, "acc") < col(p, "acc")) and np.all(np.abs(col([b["const"] for b in r["base"]], "acc") - 0.98) < 1e-9)
    close([x["acc"] for x in p], [x["acc"] for x in r["res"]["acc"]], 1e-12, "same network, other metric")


def test_claim_molecule(js):
    r = runs(js, "molecule", 2); lin = col([b["linear"] for b in r["base"]], "acc"); two, one, none = (col(r["res"][k], "acc") for k in ("gcn", "one", "atoms"))
    assert np.all(two > one) and np.all(one > none + 0.1) and np.all(np.abs(none - lin) < 0.05), (two, one, none, lin)
    P = {k: v[0]["params"] for k, v in r["res"].items()}
    assert P["gcn"] == P["atoms"] and P["one"] < P["gcn"] / 5


def test_scenario_numbers(js):
    """the numbers written in the scenario texts, the versions' links and their findings"""
    r = js("""
out = A.SCENARIOS.map(s => ({ key: s.key, n: s.variants.length, watch: s.watch, v: s.variants.map((v, i) => { const o = A.scenarioSet(s, i), { a, d } = A.fromLink(o), c = A.compute(a, d); return { key: v.key, see: v.see, ok: c.ok, p: c.params, t: c.trainable, mem8: c.mem8, macs: c.macs, out: c.rows.map(x => x.out && x.out.d), lint: A.check(a, d).map(x => x.id), same: JSON.stringify(A.toLink(a, d)) === JSON.stringify(o), rows: c.rows.map(x => x.p), first: A.propose(a).cards.find(x => x.part === 'start').value }; }) }));
""")
    V = {(s["key"], v["key"]): v for s in r for v in s["v"]}
    for s in r:
        assert 2 <= s["n"] <= 4 and len({json.dumps(v["out"]) + str(v["p"]) + v["key"] for v in s["v"]}) == s["n"]
        for v in s["v"]: assert v["ok"] and v["same"], (s["key"], v["key"])
    warned = {k for k, v in V.items() if v["lint"]}
    assert warned == {("house", "big"), ("digits", "sig"), ("fraud", "acc"), ("chip", "flat")}, warned
    assert V["house", "big"]["p"] / 210 > 300 and V["spam", "bert"]["t"] == 769 and round(V["spam", "bert"]["p"] / 1e6) == 66
    assert V["scans", "head"]["t"] == 513 and round(V["scans", "last"]["t"] / 1e6, 1) == 8.4 and round(V["scans", "all"]["t"] / 1e6, 1) == 11.2
    assert 0.7 * V["digits", "conv"]["p"] < V["digits", "dense"]["p"] < V["digits", "conv"]["p"] * 1.1
    L, C, F = V["chip", "light"], V["chip", "conv"], V["chip", "flat"]
    assert 900 < L["mem8"] < 1400 and C["p"] > 4 * L["p"] and C["mem8"] < 256e3 < F["mem8"] and C["out"] == L["out"] and max(F["rows"]) > 0.9 * F["p"]


def ref(js, key):
    """A.REF, the numbers shown in the tutorial, against a new training from random start 1"""
    r = js(LOAD + f"const KEY = {json.dumps(key)};" + """
const s = A.scenario(KEY), Q = A.REF[KEY], pick = (o, w) => Object.fromEntries(Object.keys(w).map(k => [k, o[k]])); let D = null; out = [];
s.variants.forEach((v, i) => { const { a, d } = A.fromLink(A.scenarioSet(s, i)), T = A.trainable(a, d); if (T.why) return; if (!D) { D = A.NET.make(T.id, +a.n, 1); out.push(['sizes', [D.train.length, D.val.length, D.test.length], [Q.train, Q.val, Q.test]]); A.NET.baselines(D).forEach(b => out.push([b.key, pick(b.score, Q.base[b.key]), Q.base[b.key]])); }
  const X = A.NET.run({ steps: T.steps, data: D, d, seed: 1 }), q = Q.v[v.key]; out.push([v.key, pick(X.test(), q.s), q.s], [v.key + ' epochs', [X.epoch, X.bestEpoch, X.net.count], [q.end, q.best, q.w]], [v.key + ' curve', q.h.flatMap(h => { const e = X.hist.find(z => z.e === h[0]); return [e.train, e.val]; }), q.h.flatMap(h => [h[1], h[2]])]); });
""")
    assert len(r) > 4
    for what, got, want in r:
        g, w = (list(got.values()), list(want.values())) if isinstance(got, dict) else (got, want)
        assert len(g) == len(w) and all(abs(x - y) <= 0.00051 for x, y in zip(g, w)), (key, what, got, want)


def test_reference_house(js): ref(js, "house")
def test_reference_spam(js): ref(js, "spam")
def test_reference_digits(js): ref(js, "digits")
def test_reference_motion(js): ref(js, "motion")
def test_reference_fraud(js): ref(js, "fraud")
def test_reference_molecule(js): ref(js, "molecule")
