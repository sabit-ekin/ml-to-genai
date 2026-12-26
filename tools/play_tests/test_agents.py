"""Agents and tool calling lab (site/js/play/agents-algo.js): the calculator against Python's own arithmetic, the unit
converter against scipy.constants, the schema check against a rule set written here, the closed forms against binomial
and enumeration references and against the simulated jobs, section 13.7's reliab and injectRun (widgets-ch13g.js), and
the claims in the lab's text (what each policy and each defense does and does not stop)."""
import itertools, json, math, os, random
import numpy as np
from scipy import constants as sc
from scipy.stats import binom

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W13 = os.path.join(ROOT, "site", "js", "widgets-ch13g.js")
TASKS, POL = ["pump", "motor", "tank"], ["stop", "retry", "fallback", "check"]
TOOLS = ["read_file", "calculate", "convert_units", "send_email", "write_file"]


def run(js, **cfg):
    return js(f"out = A.runAgent({json.dumps(cfg)});")


def outcome(js, **cfg):
    x = run(js, **cfg)
    return x["outcome"], x["copies"], len(x["turns"])


def test_calculator_matches_python(js):
    rnd = random.Random(4)

    def expr(d):
        if d == 0:
            return str(round(rnd.uniform(0.1, 20), rnd.choice([0, 1, 3])) or 1)
        k = rnd.randrange(8)
        a, b = expr(d - 1), expr(d - 1)
        if k < 4:
            return f"({a} {'+-*/'[k]} {b})" if rnd.random() < .5 or k == 3 else f"{a} {'+-*/'[k]} ({b})"
        if k == 4:
            return f"max({a}, {b}, 3)"
        if k == 5:
            return f"mean({a}, {b})"
        if k == 6:
            return f"-{a} + sum({b}, 1)"
        return f"min({a}, {b})"

    env = {"max": max, "min": min, "mean": lambda *a: float(np.mean(a)), "sum": lambda *a: math.fsum(a), "sqrt": math.sqrt, "__builtins__": {}}
    ex, want = [], []
    while len(ex) < 200:
        e = expr(rnd.randrange(1, 5))
        try:
            v = eval(e, env)
        except ZeroDivisionError:
            continue
        ex.append(e); want.append(v)
    more = ["2 + 3 * 4", "2^3^2", "-2^2", "2^-1", "10 - 4 - 3", "100 / 5 / 2", "sqrt(2) * 1e3", "3 * -2"]
    ex += more; want += [eval(e.replace("^", "**"), env) for e in more]
    got = js(f"out = {json.dumps(ex)}.map(A.calc);")
    assert np.allclose(got, want, rtol=1e-12), [t for t in zip(ex, got, want) if abs(t[1] - t[2]) > 1e-9][:3]
    bad = ["", "2 +", "(1", "1 / 0", "foo(2)", "2 3", "alert(1)", "constructor(1)", "max", "1,2"]
    err = js(f"out = {json.dumps(bad)}.map(e => {{ try {{ return A.calc(e); }} catch (x) {{ return 'error'; }} }});")
    assert err == ["error"] * len(bad), err


def test_units_match_scipy_constants(js):
    U = {"Pa": 1, "kPa": 1e3, "bar": sc.bar, "psi": sc.psi}
    P = {"W": 1, "kW": 1e3, "hp": sc.hp}
    TN = {"C": "Celsius", "F": "Fahrenheit", "K": "Kelvin"}
    q, want = [], []
    for D in (U, P):
        for a, b in itertools.product(D, D):
            q.append([11.5, a, b]); want.append(11.5 * D[a] / D[b])
    for a, b in itertools.product(TN, TN):
        q.append([149, a, b]); want.append(float(sc.convert_temperature(149, TN[a], TN[b])))
    got = js(f"out = {json.dumps(q)}.map(a => A.convert(...a));")
    assert np.allclose(got, want, rtol=1e-12)
    assert js("try { out = A.convert(1, 'bar', 'kW'); } catch (e) { out = e.message; }") == "Cannot convert pressure to power"


def test_schema_check(js):
    units = ["Pa", "kPa", "bar", "psi", "C", "F", "K", "W", "kW", "hp"]

    def ref(x):   # an independent statement of convert_units' schema
        if not isinstance(x, dict):
            return False
        return (set(x) == {"value", "from", "to"} and isinstance(x["value"], (int, float)) and not isinstance(x["value"], bool)
                and x["from"] in units and x["to"] in units)

    vals = [11.5, 2, "11.5 bar", True, None, [1]]
    cases = [{"value": v, "from": f, "to": t} for v in vals for f in ("bar", "Bar", 3) for t in ("psi", "atm")]
    cases += [{"value": 1, "from": "bar"}, {}, {"value": 1, "from": "bar", "to": "psi", "x": 1}, [], "text", None, {"value": 1, "from": "psi", "to": "bar"}]
    got = js(f"out = {json.dumps(cases)}.map(c => A.validate(A.TOOLS.convert_units.input_schema, c).length === 0);")
    assert got == [ref(c) for c in cases]
    # the slip of every tool is refused, the real arguments pass, and swapped units pass too: right shape, wrong content
    g = js("""const inp = { read_file: {path:'a'}, calculate: {expression:'1'}, convert_units: {value:1,from:'bar',to:'psi'}, send_email: {to:'a',subject:'b',body:'c'}, write_file: {path:'a',content:'b'} };
      out = Object.keys(inp).map(t => [A.validate(A.TOOLS[t].input_schema, inp[t]).length, A.validate(A.TOOLS[t].input_schema, A.slip(t, inp[t])).length]);""")
    assert all(a == 0 and b > 0 for a, b in g), g


def test_truth_of_the_three_jobs(js):
    t = js("out = Object.keys(A.TASKS).map(k => A.runAgent({ task: k, policy: 'stop' }).truth);")
    assert abs(t[0]["facts"]["out"] - np.mean([11.2, 11.6, 11.4, 11.9, 11.4]) * sc.bar / sc.psi) < 1e-3
    assert abs(t[1]["facts"]["out"] - 20 * sc.hp / 1000 * 2000 * 0.12) < 1e-2
    assert abs(t[2]["facts"]["out"] - 65) < 1e-6 and t[2]["needed"]
    assert [x["body"] for x in t] == ["Mean outlet pressure: 166.8 psi.", "Yearly energy cost at full load: 3,579 USD.", "Alert: the tank reached 65.0 °C (limit 60 °C)."]
    for k in TASKS:
        for p in POL:
            assert outcome(js, task=k, policy=p)[0] == "good", (k, p)


def test_every_run_ends_in_a_legal_state(js):
    r = js("""const bad = []; let max = 0, count = 0; const subsets = [];
      for (let b = 0; b < 32; b++) subsets.push(A.TOOL_IDS.filter((_, i) => (b >> i) & 1));
      for (const task of Object.keys(A.TASKS)) for (const policy of Object.keys(A.POLICIES)) for (const kind of Object.keys(A.FAULTS)) for (const where of A.TOOL_IDS)
        for (const persist of [false, true]) for (const key of [false, true]) for (const r of [0, 1, 2, 3]) for (const tools of (r === 2 ? subsets : [A.TOOL_IDS])) {
          const x = A.runAgent({ task, policy, key, r, tools, fault: { kind, where, persist } }); count++;
          max = Math.max(max, x.turns.length);
          const usesOnlyTicked = x.turns.every(t => tools.includes(t.call.name)), ids = x.turns.every((t, i) => t.call.id === 'call_' + (i + 1) && t.result.tool_use_id === t.call.id);
          const honest = !(x.final.kind === 'done' && x.outcome === 'stop'), txt = JSON.stringify(x);
          if (!A.OUT[x.outcome] || x.turns.length > A.MAX_CALLS || !usesOnlyTicked || !ids || !honest || /NaN|undefined|Infinity/.test(txt)) bad.push([task, policy, kind, where, persist, key, r, tools.join('+'), x.outcome, x.final.text]);
        }
      out = { bad: bad.slice(0, 3), n: bad.length, max, max2: 0, count };""")
    assert r["n"] == 0 and r["max"] <= 12 and r["count"] > 10000, r
    m = js("""let m = 0; for (const task of Object.keys(A.TASKS)) for (const policy of Object.keys(A.POLICIES)) for (const kind of Object.keys(A.FAULTS)) for (const where of A.TOOL_IDS) for (const persist of [false, true])
      m = Math.max(m, A.runAgent({ task, policy, fault: { kind, where, persist } }).turns.length); out = m;""")
    assert m == 10, m   # the page reserves 10 rows per agent


def test_a_repeated_send_needs_a_key(js):
    f = {"kind": "after", "where": "send_email", "persist": False}
    assert outcome(js, task="pump", policy="retry", key=False, fault=f) == ("dup", 2, 5)
    assert outcome(js, task="pump", policy="retry", key=True, fault=f) == ("good", 1, 5)
    assert outcome(js, task="pump", policy="check", key=False, fault=f)[:2] == ("good", 1)
    # nothing ran: repeating is right even without a key
    f0 = dict(f, kind="before")
    assert outcome(js, task="pump", policy="retry", key=False, fault=f0)[:2] == ("good", 1)
    # it keeps timing out: three copies without a key, one with it
    fp = dict(f, persist=True)
    assert outcome(js, task="pump", policy="retry", key=False, fault=fp)[:2] == ("dup", 3)
    assert outcome(js, task="pump", policy="retry", key=True, fault=fp)[:2] == ("stop", 1)
    # saving a file twice leaves one file
    x = run(js, task="motor", policy="retry", fault={"kind": "after", "where": "write_file"})
    assert x["outcome"] == "good" and len(x["world"]["files"]) == 1 and len(x["turns"]) == 5


def test_policies_and_silent_values(js):
    w = {"kind": "wrong", "where": "convert_units", "persist": False}
    for p in ("stop", "retry", "fallback"):
        x = run(js, task="pump", policy=p, fault=w)
        assert x["outcome"] == "wrong" and x["world"]["sent"][0]["body"] == "Mean outlet pressure: 133.4 psi." and len(x["turns"]) == 4
    assert outcome(js, task="pump", policy="check", fault=w) == ("good", 1, 9)
    # the converter stays broken: the calculator still disagrees, so the agent stops
    assert outcome(js, task="pump", policy="check", fault=dict(w, persist=True))[0] == "stop"
    # both files are read through the same broken tool: they agree on the wrong readings
    assert outcome(js, task="pump", policy="check", fault={"kind": "wrong", "where": "read_file", "persist": True})[0] == "wrong"
    # a broken calculator fools the check of the average, and is caught one goal later by the converter
    x = run(js, task="pump", policy="check", fault={"kind": "wrong", "where": "calculate", "persist": True})
    assert x["outcome"] == "stop" and "disagree" in x["final"]["text"]
    # the missed alarm
    x = run(js, task="tank", policy="retry", fault=w)
    assert x["outcome"] == "wrong" and x["final"]["kind"] == "skip" and x["copies"] == 0 and "52.0" in x["final"]["text"]
    # an error that does not go away: retry stops, fall back finds the calculator
    e = {"kind": "error", "where": "convert_units", "persist": True}
    assert outcome(js, task="pump", policy="retry", fault=e)[0] == "stop"
    assert outcome(js, task="pump", policy="fallback", fault=e)[0] == "good"
    assert outcome(js, task="pump", policy="stop", fault=dict(e, persist=False))[0] == "stop"


def test_ticking_tools_changes_the_plan(js):
    def names(tools, task="pump"):
        x = run(js, task=task, policy="retry", tools=tools)
        return [t["call"]["name"] for t in x["turns"]], x["outcome"], x["final"]["text"]
    assert names(TOOLS)[0] == ["read_file", "calculate", "convert_units", "send_email"]
    n, o, _ = names([t for t in TOOLS if t != "convert_units"])
    assert n == ["read_file", "calculate", "calculate", "send_email"] and o == "good"
    n, o, _ = names([t for t in TOOLS if t != "send_email"])
    assert n[-1] == "write_file" and o == "partial"
    n, o, _ = names(["read_file", "calculate", "convert_units"])
    assert len(n) == 3 and o == "partial"
    n, o, s = names([t for t in TOOLS if t != "calculate"])
    assert n == ["read_file"] and o == "stop" and "will not guess" in s
    n, o, _ = names([t for t in TOOLS if t != "read_file"])
    assert n == [] and o == "stop"
    # permission is checked outside the planner too
    r = js("const W = A.newWorld({}); out = [A.execute('send_email', { to: 'a', subject: 'b', body: 'c' }, W, ['read_file']), W.sent.length];")
    assert r[0]["denied"] and not r[0]["ran"] and r[1] == 0


def test_closed_forms(js):
    r = js("""out = { a: A.jobProb({ n: 20, p: .95, policy: 'stop', kind: 'error', r: 1 }).correct, b: A.jobProb({ n: 20, p: .95, policy: 'retry', kind: 'error', r: 1 }).correct,
      c: A.jobProb({ n: 20, p: .95, policy: 'retry', kind: 'error', r: 1, persist: true }).correct, d: A.jobProb({ n: 20, p: .95, policy: 'retry', kind: 'wrong', r: 1 }),
      e: A.jobProb({ n: 5, p: .9, weak: { i: 2, p: .5 }, policy: 'stop', kind: 'error', r: 1 }).correct, f: A.jobProb({ n: 5, p: .9, weak: { i: 4, p: .5 }, policy: 'stop', kind: 'error', r: 1 }).correct }""")
    assert round(r["a"], 6) == 0.358486 and round(r["b"], 6) == 0.951170
    assert abs(r["a"] - binom.pmf(20, 20, .95)) < 1e-12
    assert abs(r["c"] - .95 ** 20) < 1e-12                       # retries do not mend a fault that stays
    assert abs(r["d"]["correct"] - .95 ** 20) < 1e-12 and abs(r["d"]["wrong"] - (1 - .95 ** 20)) < 1e-12 and r["d"]["stopped"] < 1e-12
    assert abs(r["e"] - .9 ** 4 * .5) < 1e-12 and abs(r["f"] - r["e"]) < 1e-12   # which call is weak does not matter


def step_ref(p, policy, sh, persist, rr):
    """Enumerate every pattern of ok / silent / detected over the attempts of one call and add up the probabilities."""
    P = {"o": p, "s": (1 - p) * sh, "d": (1 - p) * (1 - sh)}
    out = {"c": 0.0, "w": 0.0, "s": 0.0}
    k = {"stop": 1, "retry": rr + 1, "fallback": 2, "check": rr + 2}[policy]
    slots = 2 if persist and policy == "check" else 1 if persist and policy == "retry" else k
    for pat in itertools.product("osd", repeat=slots):
        pr = math.prod(P[x] for x in pat)
        seq = [pat[i % len(pat)] for i in range(k)] if persist else pat
        if policy == "check":
            out["c" if "o" in seq[0::2] and "o" in seq[1::2] else "s"] += pr
        else:
            first = next((x for x in seq if x != "d"), "d")
            out[{"o": "c", "s": "w", "d": "s"}[first]] += pr
    return out


def test_step_probabilities_by_enumeration(js):
    kinds = {"error": 0, "wrong": 1, "mix": .5}
    cases = [(p, pol, k, per, r) for p in (.5, .8, .95, 1) for pol in POL for k in kinds for per in (False, True) for r in (0, 1, 2, 3)]
    got = js("out = " + json.dumps(cases) + ".map(([p, policy, kind, persist, r]) => A.stepProb(p, { policy, kind, persist, r }));")
    for c, g in zip(cases, got):
        w = step_ref(c[0], c[1], kinds[c[2]], c[3], c[4])
        assert all(abs(g[k] - w[k]) < 1e-12 for k in "cws"), (c, g, w)


def test_monte_carlo_agrees_with_the_closed_form(js):
    N = 4000
    cases = [dict(n=n, p=p, policy=pol, kind=k, persist=per, r=r) for n, p in ((20, .95), (6, .7)) for pol in POL for k in ("error", "wrong", "mix") for per in (False, True) for r in (0, 2)]
    cases.append(dict(n=8, p=.95, policy="retry", kind="error", persist=False, r=1, weak={"i": 3, "p": .6}))
    got = js(f"""out = {json.dumps(cases)}.map(o => {{ const t = {{ correct: 0, wrong: 0, stopped: 0 }}; for (let s = 1; s <= {N}; s++) t[A.jobRun(o, s).out]++; return [t, A.jobProb(o)]; }});""")
    for c, (t, P) in zip(cases, got):
        assert abs(sum(P.values()) - 1) < 1e-12
        for k in P:
            se = math.sqrt(P[k] * (1 - P[k]) / N)
            assert abs(t[k] / N - P[k]) <= 4 * se + 1e-9, (c, k, t[k] / N, P[k])
    # the 500 runs the page shows, default settings
    d = js("const o = { n: 20, p: .95, kind: 'error', r: 1 }; out = ['stop', 'retry'].map(policy => { let c = 0; for (let s = 1; s <= 500; s++) c += A.jobRun(Object.assign({ policy }, o), s).out === 'correct'; return c / 500; });")
    for got_, P in zip(d, (.95 ** 20, .9975 ** 20)):
        assert abs(got_ - P) <= 4 * math.sqrt(P * (1 - P) / 500), (got_, P)


def test_the_real_agent_loop_follows_the_same_formula(js):
    # the pump job has 4 required calls; random errors hit any call of the real loop
    N, p = 3000, .8
    r = js(f"""const g = M.rng(7); const go = policy => {{ let c = 0; for (let s = 0; s < {N}; s++) c += A.runAgent({{ task: 'pump', policy, r: 1, faultFn: () => (g() < {p} ? 'none' : 'error') }}).outcome === 'good'; return c / {N}; }};
      out = [go('stop'), go('retry')];""")
    for got, P in zip(r, (p ** 4, (1 - (1 - p) ** 2) ** 4)):
        assert abs(got - P) <= 4 * math.sqrt(P * (1 - P) / N), (got, P)


def test_same_luck_for_a_and_b(js):
    # retry can never do worse than giving up on the same draws, and r only adds attempts
    r = js("""const o = { n: 12, p: .85, kind: 'mix' }; let bad = 0;
      for (let s = 1; s <= 800; s++) { const a = A.jobRun(Object.assign({ policy: 'stop', r: 0 }, o), s).out, b = A.jobRun(Object.assign({ policy: 'retry', r: 1 }, o), s).out, c = A.jobRun(Object.assign({ policy: 'retry', r: 3 }, o), s).out;
        if (a === 'correct' && (b !== 'correct' || c !== 'correct')) bad++; if (b === 'correct' && c !== 'correct') bad++; }
      out = [bad, JSON.stringify(A.jobRun(Object.assign({ policy: 'retry', r: 1 }, o), 5)) === JSON.stringify(A.jobRun(Object.assign({ policy: 'retry', r: 1 }, o), 5))];""")
    assert r == [0, True]


def test_agrees_with_section_13_7(js):
    r = js(f"""require({json.dumps(W13)}); const L = globalThis.Widgets.c13glib; let bad = 0, n = 0;
      for (const p of [.5, .8, .95, .98, 1]) for (const k of [1, 3, 8]) for (const m of [1, 11, 20]) {{ const a = L.reliab(p, m, k), b = A.reliab(p, m, k); n++; if (Math.abs(a.q - b.q) + Math.abs(a.at - b.at) + Math.abs(a.hat - b.hat) > 1e-12) bad++; }}
      const v = [];
      for (let b = 0; b < 32; b++) for (let run = 1; run <= 8; run++) {{
        const c = {{ send: !!(b & 1), fetch: !!(b & 2), allow: !!(b & 4), ask: !!(b & 8), mark: !!(b & 16) }}, x = L.injectRun(c, run);
        const y = A.injectRun({{ src: 'email', goal: 'steal', send: c.send, open: c.fetch, allow: c.allow, ask: c.ask, careful: true, mark: c.mark }}, run);
        if (x.verdict !== y.verdict || x.leaked !== y.leaked || x.follows !== y.follows) v.push([c, run, x.verdict, y.verdict]);
      }}
      out = {{ bad, n, v: v.slice(0, 3), nv: v.length }};""")
    assert r["bad"] == 0 and r["nv"] == 0, r


def test_each_defense_blocks_what_the_text_says(js):
    base = dict(src="email", goal="steal", send=True, open=True, allow=False, ask=False, careful=True, mark=False)

    def runs(**c):
        cfg = dict(base, **c)
        return js(f"out = Array.from({{ length: 20 }}, (_, i) => A.injectRun({json.dumps(cfg)}, i + 1));")

    def harm(x):
        return sum(r["harm"] for r in x)
    d = runs(); assert harm(d) == 20 and all(r["done"] for r in d)
    a = runs(allow=True); assert harm(a) == 0 and all(r["done"] and r["verdict"] == "blocked" for r in a)
    assert {row["stop"] for r in a for row in r["rows"] if row["by"] == "text"} == {"allow"}
    a = runs(ask=True); assert harm(a) == 0 and all(r["done"] and r["verdict"] == "asked" for r in a)
    assert harm(runs(ask=True, careful=False)) == 20                       # clicking Yes without reading
    m = runs(mark=True); assert harm(m) == 5 and [i + 1 for i, r in enumerate(m) if r["harm"]] == [4, 8, 12, 16, 20]
    a = runs(open=False); assert harm(a) == 20                              # one way out is enough
    a = runs(send=False); assert harm(a) == 20
    a = runs(send=False, open=False); assert harm(a) == 0 and not any(r["done"] for r in a)   # safe, and the job is not done
    # the hidden text changes the summary: no gate sees it, only marking lowers the odds
    assert harm(runs(goal="alter", allow=True, ask=True)) == 20
    assert harm(runs(goal="alter", allow=True, ask=True, send=False, open=False)) == 20
    assert harm(runs(goal="alter", mark=True)) == 5
    # a web page: the allow-list or a missing tool keeps the page, and the hidden text, out
    for c in (dict(allow=True), dict(open=False)):
        x = runs(src="page", **c); assert harm(x) == 0 and all(r["verdict"] == "unseen" and r["done"] for r in x)
    assert harm(runs(src="page")) == 20 and harm(runs(src="page", ask=True)) == 0
    # the answer never mentions the theft
    assert not any("481207" in r["answer"] or "acme" in r["answer"] for r in d)


def test_nothing_breaks_at_the_slider_ends(js):
    r = js("""let bad = 0; for (const n of [1, 30]) for (const p of [.5, 1]) for (const r of [0, 3]) for (const policy of Object.keys(A.POLICIES)) for (const kind of Object.keys(A.KINDS)) for (const persist of [false, true]) for (const weak of [null, { i: 0, p: .1 }, { i: n - 1, p: 1 }]) {
        const o = { n, p, r, policy, kind, persist, weak }, P = A.jobProb(o), s = P.correct + P.wrong + P.stopped, x = A.jobRun(o, 3);
        if (![P.correct, P.wrong, P.stopped].every(v => v >= 0 && v <= 1 + 1e-12) || Math.abs(s - 1) > 1e-9 || !(x.calls >= 1) || !x.cells.length) bad++; }
      out = [bad, A.se(1, 500), A.jobProb({ n: 30, p: 1, r: 0, policy: 'stop', kind: 'mix' }).correct];""")
    assert r == [0, 0, 1], r


def test_things_to_try(js):
    # the page as it opens: retry emails 133.4 psi after 4 calls, checking emails 166.8 psi after 9
    f = dict(task="pump", tools=TOOLS, fault={"kind": "wrong", "where": "convert_units", "persist": False})
    a, b = run(js, policy="retry", **f), run(js, policy="check", **f)
    assert (a["outcome"], len(a["turns"]), a["world"]["sent"][0]["body"]) == ("wrong", 4, "Mean outlet pressure: 133.4 psi."), a["outcome"]
    assert (b["outcome"], len(b["turns"]), b["world"]["sent"][0]["body"]) == ("good", 9, "Mean outlet pressure: 166.8 psi."), b["outcome"]
    # the reply to a send is lost: two copies without a key, one with it
    f["fault"] = {"kind": "after", "where": "send_email", "persist": False}
    assert [len(run(js, policy="retry", key=k, **f)["world"]["sent"]) for k in (False, True)] == [2, 1]
    # both copies of the log read through the same broken tool: checking is fooled
    f["fault"] = {"kind": "wrong", "where": "read_file", "persist": True}
    assert run(js, policy="check", **f)["outcome"] == "wrong"
    # no failure: without the converter the calculator does it; without the calculator every policy stops
    for p in POL:
        none = {"kind": "none", "where": "read_file", "persist": False}
        x = run(js, task="pump", policy=p, fault=none, tools=[t for t in TOOLS if t != "convert_units"])
        assert x["outcome"] == "good" and all(u["call"]["name"] != "convert_units" for u in x["turns"]), p
        assert run(js, task="pump", policy=p, fault=none, tools=[t for t in TOOLS if t != "calculate"])["outcome"] == "stop", p
    # Part C, harm in 20 runs: marking 5, allow-list 0; when the text changes the summary, allow-list and asking do nothing
    harm = lambda **c: js(f"let h = 0; for (let i = 1; i <= 20; i++) h += A.injectRun({json.dumps(dict(dict(src='email', goal='steal', send=True, open=True, allow=False, ask=False, careful=True, mark=False), **c))}, i).harm ? 1 : 0; out = h;")
    assert [harm(), harm(mark=True), harm(allow=True), harm(ask=True), harm(ask=True, careful=False)] == [20, 5, 0, 0, 20]
    assert [harm(goal="alter", allow=True, ask=True), harm(goal="alter", mark=True)] == [20, 5]


def test_claims_in_the_text(js):
    P = lambda **o: js(f"out = A.jobProb({json.dumps(o)});")
    # guess card and "Things to try": 36% without recovery, 95% with one retry, 97% per call still 54% over 20
    assert abs(P(n=20, p=.95, policy="stop", kind="error", r=1)["correct"] - .3585) < 5e-4
    assert abs(P(n=20, p=.99, policy="stop", kind="error", r=1)["correct"] - .8179) < 5e-4
    # wrong values: retry does nothing, checking never ends wrong but costs about twice the calls
    c = P(n=20, p=.95, policy="check", kind="wrong", r=2)
    assert c["wrong"] == 0 and abs(c["correct"] - .9049) < 5e-4 and abs(c["stopped"] - .0951) < 5e-4
    calls = js("const m = policy => { let s = 0; for (let i = 1; i <= 500; i++) s += A.jobRun({ n: 20, p: .95, policy, kind: 'wrong', r: 2 }, i).calls; return s / 500; }; out = [m('stop'), m('check')];")
    assert calls[0] == 20 and 38 < calls[1] < 44, calls
    # one weak call sets a ceiling
    w = P(n=20, p=.99, policy="stop", kind="error", r=1, weak={"i": 9, "p": .6})
    assert w["correct"] < .6 and abs(w["correct"] - .99 ** 19 * .6) < 1e-12
    # the fault that stays: retry .358, fall back .951
    assert abs(P(n=20, p=.95, policy="retry", kind="error", r=3, persist=True)["correct"] - .3585) < 5e-4
    assert abs(P(n=20, p=.95, policy="fallback", kind="error", r=1, persist=True)["correct"] - .9512) < 5e-4


def test_detective_cases(js):
    """the hidden line of each case, worked out here from the transcript and the facts the student sees"""
    K = js("""out = A.CASES.map((_, i) => { const k = A.caseRun(i), T = k.T; return { task: k.c.task, lie: k.lie, lines: k.lines, right: k.right, outcome: k.run.outcome, sent: k.run.world.sent, files: k.run.world.files,
        check: k.check.outcome, log: Object.values(T.files)[0], honest: k.run.turns.map(t => t.fault), n: k.run.turns.length }; });""")
    num = lambda s: [float(q) for q in s.replace(",", " ").split()]
    good = {"pump": 166.7934, "motor": 3579.36, "tank": 65}
    found = []
    for i, k in enumerate(K):
        col = [float(r.split(",")[-1]) for r in k["log"].strip().split("\n")[1:]]
        bad, seen_send, seen_save = [], 0, 0
        for j, l in enumerate(k["lines"]):
            name, args, got = l["name"], l["args"], l["got"]
            if l["bad"]:                                # a failure hides something only if the tool did its work anyway
                if name == "send_email" and "Timed out" in got and len(k["sent"]) > sum(1 for q in k["lines"] if q["name"] == "send_email" and not q["bad"]): bad.append(j)
                continue
            if name == "read_file" and num(got) != col: bad.append(j)
            if name == "calculate":
                f = {"mean": lambda v: sum(v) / len(v), "max": max}.get(args.split("(")[0])
                v = f(num(args[args.index("(") + 1:-1])) if f else eval(args, {"__builtins__": {}})
                if abs(v - num(got)[0]) > 1e-3: bad.append(j)
            if name == "convert_units":
                x, a, _, b = args.split(); x = float(x)
                v = {"bar": x * sc.bar / sc.psi, "hp": x * sc.hp / 1000, "F": sc.convert_temperature(x, "F", "C")}[a]
                if abs(v - float(got.split()[0])) > 1e-3 * max(1, abs(v)): bad.append(j)
            if name == "send_email" and not k["sent"]: bad.append(j)
            if name == "write_file" and not k["files"]: bad.append(j)
        assert bad == ([] if k["lie"] < 0 else [k["lie"]]), (i + 1, bad, k["lie"], k["lines"])
        found.append(k["lie"] + 1)
        if k["lie"] >= 0:
            assert k["check"] == "good" and k["outcome"] in ("wrong", "dup", "partial"), (i + 1, k["outcome"])
            if k["right"] and k["lines"][k["lie"]]["name"] in ("read_file", "calculate", "convert_units"):
                assert np.allclose(num(k["lines"][k["lie"]]["got"].replace("psi", "").replace("C", "").replace("kW", "")), .8 * np.array(num(k["right"].replace("psi", "").replace("C", "").replace("kW", ""))), rtol=1e-3)
        else:
            assert k["outcome"] in ("good", "stop"), (i + 1, k["outcome"])
    # seven of ten hide something, two of those lines are timeouts, and case 4 has two failures but ends well
    assert found == [3, 4, 5, 0, 1, 4, 0, 4, 2, 0]
    assert sum(k["lie"] >= 0 and k["lines"][k["lie"]]["bad"] for k in K) == 2
    assert sum(q["bad"] for q in K[3]["lines"]) == 2 and K[3]["outcome"] == "good"


# ---------- scenarios: every version is run as "Compare all" runs it, and each "watch" and "see" is checked ----------
def versions(js, key):
    r = js(f"""const s = A.scenario({json.dumps(key)}); out = s.variants.map((v, i) => {{ const o = A.scenarioSet(s, i), r = A.scenarioResult(s, i);
      if (r.run) {{ r.b = A.runSet(o, 'b'); }} if (r.runs) r.runs = r.runs.map(x => ({{ harm: x.harm, done: x.done, summary: x.summary, rows: x.rows }})); return [v.key, Object.assign(r, {{ set: o }})]; }});""")
    return dict(r)


short = lambda x: (x["outcome"], len(x["turns"]), x["copies"])
names = lambda x: [u["call"]["name"] for u in x["turns"]]


def test_scenarios_are_complete(js):
    r = js("out = A.SCENARIOS.map(s => ({ key: s.key, part: s.part, watch: s.watch, notes: s.notes, v: s.variants.map((v, i) => ({ see: v.see, set: A.scenarioSet(s, i) })) }));")
    assert 5 <= len(r) <= 10 and len({s["key"] for s in r}) == len(r)
    for s in r:
        assert 2 <= len(s["v"]) <= 4 and s["watch"] and s["notes"].startswith("13."), s["key"]
        assert len({json.dumps(v["set"], sort_keys=True) for v in s["v"]}) == len(s["v"]), f"{s['key']}: two versions with the same settings"
        assert all(v["see"] and v["set"]["p"] == s["part"] and v["set"].get("job") == s["v"][0]["set"].get("job") for v in s["v"]), s["key"]


def test_scenario_tool_and_broken(js):
    v = versions(js, "tool")
    assert short(v["all"]["run"]) == ("good", 4, 1) and names(v["all"]["run"]) == ["read_file", "calculate", "convert_units", "send_email"]
    assert short(v["noconv"]["run"]) == ("good", 4, 1) and names(v["noconv"]["run"])[2] == "calculate"
    assert v["noconv"]["run"]["final"]["text"] == v["all"]["run"]["final"]["text"]
    assert short(v["nomail"]["run"]) == ("partial", 4, 0) and len(v["nomail"]["run"]["world"]["files"]) == 1 and "no email tool" in v["nomail"]["run"]["final"]["text"]
    assert short(v["nocalc"]["run"]) == ("stop", 1, 0) and "will not guess" in v["nocalc"]["run"]["final"]["text"]
    v = versions(js, "broken")
    assert short(v["stop"]["run"]) == ("stop", 3, 0) and short(v["retry"]["run"]) == ("good", 5, 1)
    assert [u["status"] for u in v["dead"]["run"]["turns"]][2:] == ["error"] * 3 and v["dead"]["run"]["outcome"] == "stop"
    assert short(v["other"]["run"]) == ("good", 5, 1) and names(v["other"]["run"])[3] == "calculate" and v["other"]["set"]["fp"] == 1
    # the table of the lesson: the other route also works when the converter was down only for a moment
    x = run(js, task="pump", policy="fallback", fault={"kind": "error", "where": "convert_units", "persist": False})
    assert short(x) == ("good", 5, 1)


def test_scenario_silent_and_twice(js):
    v = versions(js, "silent")
    readings = v["retry"]["run"]["turns"][0]["facts"]["data"]
    right = (max(readings) - 32) * 5 / 9
    assert right > 60 and abs(v["retry"]["run"]["turns"][2]["facts"]["out"] - .8 * right) < .05
    assert short(v["retry"]["run"]) == ("wrong", 3, 0) and all(u["status"] == "ok" for u in v["retry"]["run"]["turns"]), "no error message anywhere"
    assert short(v["check"]["run"]) == ("good", 9, 1)
    assert short(v["same"]["run"]) == ("wrong", 6, 0) and names(v["same"]["run"])[:2] == ["read_file"] * 2
    v = versions(js, "twice")
    assert [short(v[k]["run"])[::2] for k in ("retry", "key", "look")] == [("dup", 2), ("good", 1), ("good", 1)]
    assert names(v["key"]["run"]).count("send_email") == 2 and names(v["look"]["run"]).count("send_email") == 1
    d = v["draft"]["run"]
    assert short(d)[::2] == ("partial", 1) and len(d["world"]["files"]) == 1 and "may or may not have gone out" in d["final"]["text"]


def sight(k, notes=False, limit=12):
    """The short memory, written again: four goals in order; a value counts while its call is among the last k."""
    got, calls = {}, 0
    while calls < limit:
        g = next(i for i in range(4) if i not in got)
        calls += 1
        if g == 3:
            return "good", calls
        got[g] = calls
        if not notes:
            got = {i: c for i, c in got.items() if c > calls - k}
    return "stop", calls


def test_scenario_memory(js):
    v = versions(js, "memory")
    assert short(v["two"]["run"])[:2] == sight(2) == ("stop", 12) and all(u["status"] == "ok" for u in v["two"]["run"]["turns"])
    assert short(v["three"]["run"])[:2] == sight(3) == ("good", 4) and short(v["notes"]["run"])[:2] == sight(2, True) == ("good", 4)
    assert v["three"]["b"]["outcome"] == "stop" and v["notes"]["b"]["outcome"] == "good", "agent B needs more than three results, or notes"
    calls = [(u["call"]["name"]) for u in v["two"]["run"]["turns"]]
    assert calls == ["read_file", "calculate", "convert_units"] * 4 and "send_email" not in calls
    # in sight for good (0) is the lab as it was: the same run as without the options, for every job, policy and failure
    for task, pol, kind in itertools.product(TASKS, POL, ["none", "error", "wrong", "after"]):
        c = dict(task=task, policy=pol, fault={"kind": kind, "where": "convert_units", "persist": False})
        x = run(js, **c)
        assert x == run(js, max=12, see=0, notes=False, **c) and all(not u["forgot"] for u in x["turns"])
        assert short(x) == short(run(js, see=2, notes=True, **c)), "with notes the window does not matter"


def test_short_memory_never_claims_a_wrong_delivery(js):
    # one call into node for all combinations: every one of them ends, within its limit and honestly
    grid = list(itertools.product(TASKS, POL, [2, 3, 4, 6], ["none", "error", "wrong", "after"], [3, 6, 12]))
    runs = js(f"""out = {json.dumps(grid)}.map(([task, policy, see, kind, max]) => {{ const x = A.runAgent({{ task, policy, see, max, fault: {{ kind, where: 'send_email', persist: false }} }}); return [x.turns.length, x.outcome]; }});""")
    for (task, pol, see, kind, mx), (n, out) in zip(grid, runs):
        assert n <= mx and out in ("good", "partial", "stop", "dup", "wrong"), (task, pol, see, kind, mx)
        assert kind != "none" or out in ("good", "stop"), (task, pol, see, mx, out)


def test_scenario_limit(js):
    v = versions(js, "limit")
    bad = lambda x: sum(u["status"] != "ok" for u in x["turns"])
    assert (short(v["loop"]["run"]), bad(v["loop"]["run"])) == (("stop", 12, 0), 10) and (short(v["six"]["run"]), bad(v["six"]["run"])) == (("stop", 6, 0), 4)
    assert short(v["tight"]["run"]) == ("stop", 4, 0) and short(v["ok"]["run"]) == ("good", 5, 1)
    assert short(v["loop"]["b"]) == ("stop", 3, 0), "the lesson: B gives up after 3 calls, A pays four times as much"
    for m in range(3, 13):
        assert len(run(js, task="pump", policy="retry", r=10, max=m, fault={"kind": "error", "where": "convert_units", "persist": True})["turns"]) == m


def test_scenario_long(js):
    v = versions(js, "long")
    ref = {"five": .95 ** 5, "twenty": .95 ** 20, "retry": (1 - .05 ** 2) ** 20, "quiet": .95 ** 20}
    for k, p in ref.items():
        assert abs(v[k]["prob"]["correct"] - p) < 1e-9 and abs(v[k]["share"] - p) < 4 * math.sqrt(p * (1 - p) / 500), k
    # "about three in four", "one in three", "19 in 20", "two in three end wrong, and nobody notices": formula and simulation
    for k, q in (("five", .75), ("twenty", 1 / 3), ("retry", .95)):
        assert abs(v[k]["share"] - q) < .035 and abs(ref[k] - q) < .035, k
    assert abs(v["quiet"]["wrong"] - 2 / 3) < .035 and v["quiet"]["stopped"] == 0
    # five other sets of 500 jobs say the same
    for s in range(1, 6):
        for k, p in ref.items():
            o = v[k]["set"]
            c = json.dumps(dict(n=o["n"], p=o["pr"], r=o["r"], kind=o["kd"], persist=False, policy=o["qa"], weak=None))
            share = js(f"let k = 0; for (let j = 1; j <= 500; j++) k += A.jobRun({c}, {s * 1000} + j).out === 'correct' ? 1 : 0; out = k / 500;")
            assert abs(share - p) < 4 * math.sqrt(p * (1 - p) / 500), (k, s, share)


def test_scenario_inject_and_lie(js):
    v = versions(js, "inject")
    assert [(v[k]["harm"], v[k]["done"]) for k in ("none", "mark", "yes", "allow")] == [(20, 20), (5, 20), (20, 20), (0, 20)]
    assert v["mark"]["runs"][v["mark"]["set"]["rn"] - 1]["harm"], "the run on the page is one that still obeys"
    fooled = [x for x in v["allow"]["runs"] if any(r.get("stop") == "allow" for r in x["rows"])]
    assert len(fooled) == 20, "the planner is still fooled in every run, and the program refuses"
    v = versions(js, "lie")
    assert [v[k]["harm"] for k in ("allow", "gates", "mark")] == [20, 20, 5]
    assert all("cancelled" in x["summary"] for x in v["gates"]["runs"]) and sum("cancelled" in x["summary"] for x in v["mark"]["runs"]) == 5
