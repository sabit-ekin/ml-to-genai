# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.9.1", "torchvision==0.24.1", "transformers==4.57.3", "numpy"]
# ///
"""Neural network designer against real PyTorch (kept out of check_playgrounds.py because torch is a large download).

    uv run tools/check_designer_torch.py            # everything, about a minute
    uv run tools/check_designer_torch.py 200        # more random designs

1. The generated code of every scenario version, of many proposals and of random edits: run it, count the parameters
   (all and trainable), compare the output shape, and take one training step with its own loss, optimizer and loop.
   Pretrained networks are built with random weights, so nothing is downloaded.
2. The small trainer of the Try step: the same weights and batch in PyTorch give the same loss, gradients and weights
   after three optimizer steps.
3. The table of pretrained networks: weights, multiply-adds, layer outputs and working memory, from the library's models."""
import contextlib, io, json, os, re, subprocess, sys, tempfile

import numpy as np
import torch
import torchvision
import transformers
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALGO = os.path.join(ROOT, "site", "js", "play", "designer-algo.js")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 90
torch.manual_seed(0); torch.set_num_threads(4)
transformers.logging.set_verbosity_error()


def node(code):
    r = subprocess.run(["node", "-e", f"const A = require({json.dumps(ALGO)}), M = require({json.dumps(os.path.join(os.path.dirname(ALGO), 'pgmath.js'))}); let out;\n{code}\nprocess.stdout.write(JSON.stringify(out));"], capture_output=True, text=True)
    if r.returncode: raise SystemExit(r.stderr[-3000:])
    return json.loads(r.stdout)


PICK = """
const rnd = M.rng(SEED), pick = v => v[rnd.int(v.length)], list = [], add = (name, a, d) => { const c = A.compute(a, d), code = A.toTorch(a, d); if (!c.ok) return false; const r = c.r; list.push({ name, code, p: c.params, t: c.trainable, inp: c.input, out: c.rows[c.rows.length - 1].out.d, g: A.goalOf(r), k: r.k, vocab: r.vocab, lo: d.lo, ou: d.ou, bs: d.bs, bb: d.layers[0] && d.layers[0].b, macs: c.macs, act: d.act, net: A.toLink(a, d).net, clean: !A.check(a, d).some(x => x.id === 'pair') }); return true; };
A.SCENARIOS.forEach(s => s.variants.forEach((v, i) => { const { a, d } = A.fromLink(A.scenarioSet(s, i)); add(s.key + '/' + v.key, a, d); }));
let left = COUNT, guard = 0;
while (left > 0 && guard++ < 5000) {
  const o = {}; for (const q of A.QUESTIONS) o[q.id] = pick(q.opts)[0]; if (rnd() < 0.7) o.pre = 'no'; const a = A.tidy(o), r = A.resolve(a), d = A.clone(A.propose(a).d);
  if (left % 3) for (let e = 1 + rnd.int(3); e > 0; e--) { if (d.layers.length < 10) d.layers.splice(rnd.int(d.layers.length + 1), 0, A.fresh(pick(A.paletteOf(r).filter(t => t !== 'bb')), r)); d.nm = pick(['none', 'bn', 'ln']); d.act = pick(Object.keys(A.NAME_ACT)); d.op = pick(Object.keys(A.OPTS)); d.sd = pick(['none', 'cosine', 'warm', 'plateau']); d.ini = pick(['he', 'xavier', 'small']); d.do = pick([0, 0.2]); if (rnd() < 0.3) { const p = pick(['linear', 'sigmoid', 'softmax']); d.ou = p; if (d.lo !== 'elbo') d.lo = pick(['ce', 'bce', 'mse', 'mae', 'huber']); } }
  const c = A.compute(a, d); if (!c.ok || c.macs > 3e9 || c.params > 3e7 || c.acts > 5e6) continue; if (add('random ' + left, a, d)) left--;
}
out = list;
"""


def offline(code):
    code = re.sub(r'weights="IMAGENET1K_V1"', "weights=None", code)
    code = code.replace('AutoModel.from_pretrained("distilbert-base-uncased")', "AutoModel.from_config(transformers.DistilBertConfig())")
    code = code.replace('AutoModelForCausalLM.from_pretrained("gpt2")', "AutoModelForCausalLM.from_config(transformers.GPT2Config())")
    return "import transformers\n" + code


def batch(x, B):
    sh, k = x["inp"]["d"], x["inp"]["k"]
    X = torch.randint(0, min(x["vocab"], 5000), (B, *sh)) if k == "ids" else torch.rand(B, *sh)
    parts = [X]
    if k == "graph": parts.append(torch.eye(sh[0]).repeat(B, 1, 1))
    if x["lo"] == "elbo": return parts
    U = x["out"][-1]
    if x["g"] == "lm": y = torch.randint(0, U, (B, sh[0]))
    elif x["g"] == "number": y = torch.randn(B) if x["ou"] == "linear" else torch.rand(B)
    elif x["g"] == "seq": y = torch.randn(B, U) if x["ou"] == "linear" else torch.rand(B, U)
    elif x["g"] == "two": y = torch.randint(0, 2, (B,)) if (U == 2 and x["lo"] == "ce") else torch.randint(0, 2, (B,)).float()
    elif x["g"] == "many": y = torch.randint(0, U, (B,))
    else: y = torch.randint(0, 2, (B, U)).float()
    return parts + [y]


def code_runs():
    items, bad, big = node(PICK.replace("SEED", "4").replace("COUNT", str(N))), 0, 0
    for x in items:
        env = {}
        try:
            exec(compile(offline(x["code"]), x["name"], "exec"), env)
            m = env["model"]; p = sum(q.numel() for q in m.parameters()); t = sum(q.numel() for q in m.parameters() if q.requires_grad)
            assert (p, t) == (x["p"], x["t"]), f"weights {p:,} / {t:,} in PyTorch, {x['p']:,} / {x['t']:,} in the lab"
            B = 2 if x.get("bb") or x["macs"] > 1e8 else 6
            b = batch(x, B); inp = b[:2] if x["inp"]["k"] == "graph" else b[:1]
            m.eval(); o = m(*inp); o = o[0] if isinstance(o, tuple) else o
            want = [B] if x["out"] == [1] and x["g"] in ("number", "two") else [B, *x["out"]]
            assert list(o.shape) == want, f"output {list(o.shape)} in PyTorch, {want} in the lab"
            if x["clean"] and x.get("bb") != "gp":     # two epochs of the generated training loop on one batch
                env["epochs"] = 2
                with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()) as log:
                    here = os.getcwd(); os.chdir(td)
                    try: env["fit"](*([[b[0] if x["lo"] == "elbo" else b]] * 2))
                    finally: os.chdir(here)
                assert log.getvalue().count("epoch ") == 2 and "nan" not in log.getvalue(), log.getvalue()
            big += p
        except Exception as e:
            bad += 1; print(f"  FAIL  {x['name']} {x['net']} ({x['g']}, {x['ou']}, {x['lo']}): {type(e).__name__}: {str(e)[:400]}")
            if bad > 6: break
    print(f"  {'ok  ' if not bad else 'FAIL'}  generated code: {len(items) - bad} of {len(items)} designs match PyTorch ({len({x['net'] for x in items})} different layer lists)")
    return bad


STEP = """
const cases = [
 ['fc16-fc8', { kind: 'table', goal: 'number', d: '8' }, { nm: 'none' }], ['fc16-fc8', { kind: 'table', goal: 'two', d: '8', bal: 'rare' }, { nm: 'bn', act: 'leaky' }], ['fc16', { kind: 'table', goal: 'many', k: '3', d: '13', bal: 'some' }, { nm: 'ln', act: 'gelu' }], ['fc16', { kind: 'table', goal: 'number', d: '8' }, { lo: 'huber', op: 'adam', wd: 0.1 }],
 ['conv8.3.1-pool2-conv16.3.1-pool2-flat', { kind: 'image', goal: 'many', k: '10', px: '8' }, { nm: 'bn' }], ['conv8.5.2-conv8.3.1-gap', { kind: 'image', goal: 'two', px: '8' }, { nm: 'ln', act: 'tanh', op: 'mom', lr: 0.1 }],
 ['cv8.5.1-pool2-cv16.5.2-gap', { kind: 'series', goal: 'many', k: '3', t: '32', c: '3' }, { nm: 'bn' }], ['gru16-last', { kind: 'series', goal: 'seq', t: '32', c: '1' }, {}], ['gru8-gru8-last-fc8', { kind: 'series', goal: 'number', t: '32', c: '3' }, { op: 'sgd', lr: 0.1 }],
 ['emb16-gap-fc16', { kind: 'text', goal: 'two', len: '20', pre: 'no' }, {}], ['emb8-gru8-last', { kind: 'text', goal: 'two', len: '20', pre: 'no' }, {}], ['gcn32-gcn32-gap', { kind: 'graph', goal: 'two', nodes: '12', f: '4' }, {}], ['gcn8-gcn8-gap', { kind: 'graph', goal: 'number', nodes: '12', f: '4' }, { nm: 'bn', lo: 'mae' }]];
out = cases.map(([net, q, e], ci) => {
  const a = A.tidy(q), d = Object.assign(A.fromLink(Object.assign({}, a, { net })).d, { do: 0 }, e), r = A.resolve(a), s = A.steps(r, d), g = M.rng(ci + 2), B = 7, U = A.units(r, d), nx = A.size(s.c.input), V = r.vocab;
  const x = a.kind === 'text' ? Int32Array.from({ length: B * nx }, () => g.int(V)) : Float64Array.from({ length: B * nx }, () => g.normal()), links = a.kind === 'graph' ? Array.from({ length: B }, () => { const S = new Float64Array(144); for (let i = 0; i < 12; i++) for (let j = 0; j <= i; j++) if (i === j || g() < 0.2) S[i * 12 + j] = S[j * 12 + i] = 0.1 + g(); return S; }) : null;
  const y = Array.from({ length: B }, (_, i) => (d.lo === 'ce' ? i % U : d.lo === 'bce' ? i % 2 : U === 1 ? 2 * g.normal() : Array.from({ length: U }, () => g.normal()))), cw = d.cw ? Array.from({ length: Math.max(2, U) }, (_, k) => 0.5 + k) : null;
  const n = A.NET.build(s.steps, d.ini, 3), start = n.params.map(p => Array.from(p.w)), up = A.NET.optimizer(n.params, d.op, d.wd), res = {};
  for (let t = 0; t < 3; t++) { n.zero(); const z = n.forward(x, B, true, links), l = A.NET.lossOf(d.lo, z, y, U, cw); n.backward(l.g); if (!t) { res.L = l.L; res.g = n.params.map(p => Array.from(p.g)); } up(d.lr); }
  return Object.assign(res, { net, lo: d.lo, cw, U, B, inp: s.c.input, x: Array.from(x), y, links: links && links.map(v => Array.from(v)), start, end: n.params.map(p => Array.from(p.w)), test: Array.from(n.forward(x, B, false, links)), code: A.toTorch(a, Object.assign({}, d, { cw: 0 })) }); });
"""


def trainer_agrees():
    bad = 0; torch.set_default_dtype(torch.float64)
    for q in node(STEP):
        try:
            env = {}; exec(compile(offline(q["code"]), q["net"], "exec"), env); m = env["model"].double(); par = []
            order = [k for k, _ in m.named_parameters()]
            # the trainer lists the weights in the order of the layers; the code declares them in the same order
            ps = dict(m.named_parameters()); names = [k for k in order]
            assert len(names) == len(q["start"]), (names, len(q["start"]))
            with torch.no_grad():
                for k, v in zip(names, q["start"]): ps[k].copy_(torch.tensor(v).view_as(ps[k]))
            X = torch.tensor(q["x"]).view(q["B"], *q["inp"]["d"]); X = X.long() if q["inp"]["k"] == "ids" else X.double()
            inp = [X] + ([torch.tensor(q["links"]).view(q["B"], 12, 12)] if q["links"] else [])
            y = torch.tensor(q["y"]); w = q["cw"]
            fn = {"ce": lambda o: nn.functional.cross_entropy(o, y, weight=torch.tensor(w) if w else None), "bce": lambda o: nn.functional.binary_cross_entropy_with_logits(o, y.double(), pos_weight=torch.tensor(w[1] / w[0]) if w else None), "mse": lambda o: nn.functional.mse_loss(o, y), "mae": lambda o: nn.functional.l1_loss(o, y), "huber": lambda o: nn.functional.huber_loss(o, y)}[q["lo"]]
            opt = env["optimizer"]; opt = type(opt)(m.parameters(), **{k: v for k, v in opt.param_groups[0].items() if k in ("lr", "weight_decay", "momentum")}); m.train(); tol = 1e-6 if "gelu" in q["code"].lower() else 1e-9
            for t in range(3):
                opt.zero_grad(); L = fn(m(*inp)); L.backward()
                if t == 0:
                    assert abs(L.item() - q["L"]) < tol, f"loss {L.item()} vs {q['L']}"
                    for k, g in zip(names, q["g"]): assert np.abs(ps[k].grad.numpy().ravel() - np.array(g)).max() < tol, f"gradient of {k}"
                opt.step()
            for k, v in zip(names, q["end"]): assert np.abs(ps[k].detach().numpy().ravel() - np.array(v)).max() < 1e-4 * (1 if tol == 1e-6 else 1e-3), f"{k} after three steps"
            m.eval(); assert np.abs(m(*inp).detach().numpy().ravel() - np.array(q["test"])).max() < 1e-4, "output in eval mode"
        except Exception as e:
            bad += 1; print(f"  FAIL  trainer {q['net']}: {type(e).__name__}: {str(e)[:300]}")
    torch.set_default_dtype(torch.float32)
    print(f"  {'ok  ' if not bad else 'FAIL'}  small trainer: loss, gradients, three steps and eval output agree with PyTorch")
    return bad


def table():
    B, bad = node("out = A.BACKBONES"), 0
    T = 128
    want_text = node(f"out = ['db', 'gp'].map(b => {{ const a = A.tidy({{ kind: 'text', goal: b === 'gp' ? 'gen' : 'two', len: '{T}' }}); return A.compute(a, A.fromLink(Object.assign({{}}, a, {{ net: 'bb' + b + '.0' + (b === 'db' ? '-gap' : '') }})).d).rows[0].m; }})")
    for k, make, last in [("rs", torchvision.models.mobilenet_v3_small, lambda m: m.features[9:]), ("rn", torchvision.models.resnet18, lambda m: m.layer4), ("rf", torchvision.models.resnet50, lambda m: m.layer4)]:
        m = make(weights=None).eval(); d = (m.fc if hasattr(m, "fc") else m.classifier[0]).in_features
        if hasattr(m, "fc"): m.fc = nn.Identity()
        else: m.classifier = nn.Identity()
        n = [0, 0]
        def hook(q, i, o):
            if not isinstance(q, nn.Identity): n[0] += o.numel(); n[1] = max(n[1], i[0].numel() + o.numel())
        for q in m.modules():
            if not list(q.children()): q.register_forward_hook(hook)
        f = FlopCounterMode(display=False)
        with f, torch.no_grad(): m(torch.zeros(1, 3, 224, 224))
        cnt = lambda q: sum(p.numel() for p in q.parameters())
        got = dict(d=d, params=cnt(m), last=cnt(last(m)), macs=f.get_total_flops() // 2, acts=n[0], peak=n[1])
        off = {q: (B[k][q], v) for q, v in got.items() if B[k][q] != v}
        if off: bad += 1; print(f"  FAIL  {B[k]['name']}: {off}")
    for (k, m, last, name), macs in zip([("db", transformers.DistilBertModel(transformers.DistilBertConfig()), lambda m: m.transformer.layer[-1], "d"), ("gp", transformers.GPT2LMHeadModel(transformers.GPT2Config()), lambda m: m.transformer.h[-1], "g")], want_text):
        m.eval(); cnt = lambda q: sum(p.numel() for p in q.parameters()); f = FlopCounterMode(display=False)
        with f, torch.no_grad(): m(torch.zeros(1, T, dtype=torch.long))
        got = f.get_total_flops() // 2      # PyTorch's counter leaves out the attention scores themselves: 2 T^2 d per block
        if (cnt(m), cnt(last(m))) != (B[k]["params"], B[k]["last"]) or got + 2 * T * T * 768 * B[k]["blocks"] != macs: bad += 1; print(f"  FAIL  {B[k]['name']}: {cnt(m)} {cnt(last(m))} multiply-adds {got:,} vs {macs:,}")
    print(f"  {'ok  ' if not bad else 'FAIL'}  table of pretrained networks")
    return bad


if __name__ == "__main__":
    fails = trainer_agrees() + table() + code_runs()
    print("all PyTorch checks passed" if not fails else f"{fails} PyTorch checks failed"); sys.exit(1 if fails else 0)
