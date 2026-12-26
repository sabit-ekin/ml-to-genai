"""Check the tutorials under the Playgrounds labs in headless Chrome.

    python3 tools/serve.py 8813                                                       # in another terminal
    uv run --with playwright python tools/check_tutorials.py cluster                  # one lab or several
    uv run --with playwright python tools/check_tutorials.py --shots DIR cluster      # also save a picture of every lesson
    uv run --with playwright python tools/check_tutorials.py --engine webkit cluster  # Safari's engine
    uv run --with playwright python tools/check_tutorials.py                          # every lab in the catalog's TUTORIALS list

FAIL lines must be fixed. WARN lines need a look: each is either fixed or has a reason.
Looked at: console errors; NaN and undefined in the text; ok:false in steps() and work(); formulas (errors, too wide); equal heights where the
steps stand side by side; text outside its box; canvas text that is cut off, overlaps or is too small; empty pictures; the examples (every
setting arrives in the lab, the run starts, "Back to my lab" restores the reader's own); no sideways scroll at 375 px; acronyms; the time
the pictures take."""
import argparse, glob, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("slugs", nargs="*")
ap.add_argument("--shots")
ap.add_argument("--port", default="8813")
ap.add_argument("--engine", default="chrome", choices=["chrome", "webkit"])
ap.add_argument("--only", choices=["sizes", "examples"], help="after the content check, only the other window sizes or only the examples: run both at the same time to finish sooner")
ap.add_argument("--jobs", type=int, default=3, help="browsers at the same time")
a = ap.parse_args()
BASE = f"http://localhost:{a.port}/"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# every fillText on a tutorial picture is kept with its box in canvas pixels
HOOK = """(() => {
  const P = CanvasRenderingContext2D.prototype, fill = P.fillText;
  P.fillText = function (s, x, y) {
    const c = this.canvas;
    if (c && c.dataset && c.dataset.pic != null) {
      const T = this.getTransform(), m = this.measureText(s), sc = T.a || 1, px = parseFloat((this.font.match(/([\\d.]+)px/) || [0, 0])[1]);
      const al = this.textAlign, w = m.width, x0 = al === 'center' ? x - w / 2 : (al === 'right' || al === 'end') ? x - w : x;
      const y0 = y - m.actualBoundingBoxAscent, y1 = y + m.actualBoundingBoxDescent, turned = Math.abs(T.b) > 1e-6;
      (c._tx = c._tx || []).push({ s: String(s), px: px * sc, x0: x0 * T.a + T.e, x1: (x0 + w) * T.a + T.e, y0: y0 * T.d + T.f, y1: y1 * T.d + T.f, turned });
    }
    return fill.apply(this, arguments);
  };
  const rs = Object.getOwnPropertyDescriptor(HTMLCanvasElement.prototype, 'width');
  Object.defineProperty(HTMLCanvasElement.prototype, 'width', { get: rs.get, set(v) { this._tx = []; rs.set.call(this, v); }, configurable: true });
})();"""

LESSONS = """async () => {
  const out = [], fail = (l, m) => out.push(['FAIL', l, m]), warn = (l, m) => out.push(['WARN', l, m]), stack = document.querySelector('.tu-stack'), H = [], wide = innerWidth > 1200;
  const nav = [...document.querySelectorAll('.tu-nav button')];
  for (let i = 0; i < nav.length; i++) {
    nav[i].click(); await new Promise(r => setTimeout(r, 120));
    const c = document.querySelector('.tu-card:not(.off)'), L = i + 1; H.push(stack.offsetHeight);
    const box = e => e.getBoundingClientRect(), cut = s => s.replace(/\\s+/g, ' ').trim().slice(0, 70);
    const txt = c.innerText + ' ' + [...c.querySelectorAll('.an')].map(e => e.textContent).join(' ');
    // <b class="lit">NaN</b>: a lesson that explains the word itself
    const lit = c.querySelectorAll('.lit').length, bad = txt.replace(/\\bNaN\\b/g, (() => { let k = 0; return s => (k++ < lit ? '(n)' : s); })()).match(/\\b(NaN|undefined|Infinity|\\[object|null)\\b/); if (bad) fail(L, 'text shows ' + bad[0] + ': …' + cut(txt.slice(Math.max(0, bad.index - 40), bad.index + 30)));
    if (/\\\\\\(|\\\\\\[/.test([...c.querySelectorAll('p,dd,li,div.tu-eq')].map(e => [...e.childNodes].filter(n => n.nodeType === 3).map(n => n.data).join(' ')).join(' '))) fail(L, 'a formula was not typeset');
    c.querySelectorAll('mjx-merror').forEach(e => fail(L, 'formula error: ' + cut(e.textContent)));
    c.querySelectorAll('.tu-eq').forEach((e, k) => { const s = e.querySelector('svg'); if (!s) return; const d = box(s), q = box(e); if (d.right > q.right - 1 || d.left < q.left + 1) fail(L, `formula ${k + 1} is ${Math.round(d.width - q.width + 8)} px too wide for its box at window width ${innerWidth}`); });
    c.querySelectorAll('.nm .n,.tu-html *,.tu-facts .n,.tu-how .n,.tu-work .n').forEach(e => { const p = e.closest('.nm,.tu-html,dd,li,.tu-work'); if (p && box(e).width && box(e).right > box(p).right + 2) fail(L, 'text runs out of its box: ' + cut(e.textContent)); });
    c.querySelectorAll('.tu-html').forEach(e => { if (e.scrollHeight > e.clientHeight + 2 && getComputedStyle(e).overflowY !== 'visible') fail(L, 'a picture made of text is cut off'); });
    if (document.documentElement.scrollWidth > innerWidth) fail(L, `the page scrolls sideways (${document.documentElement.scrollWidth} > ${innerWidth})`);
    c.querySelectorAll('canvas[data-pic]').forEach(e => {
      const name = e.getAttribute('aria-label') || '?', W = e.width, Hh = e.height; if (!e.clientWidth) return;
      const r = W / e.clientWidth, d = e.getContext('2d').getImageData(0, 0, W, Hh).data; let ink = 0; for (let k = 3; k < d.length; k += 44) if (d[k] > 20) ink++;
      if (ink < 4) fail(L, 'empty picture: ' + name);
      const T = (e._tx || []).filter(t => !t.turned && t.s.trim());
      T.forEach(t => { if (t.px / r < 10.9) fail(L, `canvas text “${t.s}” is only ${(t.px / r).toFixed(1)} px: ${name}`); if (t.x0 < -1 || t.x1 > W + 1 || t.y0 < -1 || t.y1 > Hh + 1) fail(L, `canvas text “${t.s}” is cut off: ${name}`); });
      for (let p = 0; p < T.length; p++) for (let q = 0; q < p; q++) { const A = T[p], B = T[q], ox = Math.min(A.x1, B.x1) - Math.max(A.x0, B.x0), oy = Math.min(A.y1, B.y1) - Math.max(A.y0, B.y0); if (ox > 2 * r && oy > 2 * r && !(A.s === B.s && Math.abs(A.x0 - B.x0) < 1)) { fail(L, `canvas text “${A.s}” overlaps “${B.s}”: ${name}`); p = T.length; break; } }
    });
    const f = box(c.querySelector('.tu-foot')), pv = box(c.querySelector('.tu-foot').previousElementSibling), gap = Math.round(f.top - pv.bottom);
    if (wide && gap > 420) warn(L, `${gap} px of empty space above the buttons (the tallest lesson sets the height)`);
  }
  if (wide && new Set(H).size > 1) fail(0, 'the height changes between lessons: ' + H.join(', '));
  return { out, H };
}"""

TIMES = """(slug) => {   // on a fresh page, before the tutorial ran
  const T = window.PG_TUT && PG_TUT[slug]; if (!T) return null; const o = []; let sum = 0;
  (T.warm || []).forEach((f, i) => { const t = performance.now(); f(); const d = performance.now() - t; sum += d; if (d > 100) o.push(`warm[${i}] ${Math.round(d)} ms`); });
  const t = performance.now(), no = [];
  T.lessons.forEach((l, i) => ['film', 'steps', 'work', 'pick'].forEach(k => { if (l[k]) { const r = l[k](); if (r && r.ok === false) no.push([i + 1, k]); } }));
  return { slow: o, sum: Math.round(sum), rest: Math.round(performance.now() - t), no, sets: T.lessons.map(l => l.set || null), runs: T.lessons.map(l => l.run || ''), cells: T.lessons.map(l => (l.table && l.table.set ? l.table.rows.flatMap(r => l.table.cols.map(c => l.table.set(r[0], c[0]))) : [])),
    fit: T.lessons.map(l => (l.set && T.lab ? T.lab(Object.fromEntries(Object.entries(l.set).map(([k, v]) => [k, v]))) === l.id : null)),
    words: (T.words || []).length, lessons: T.lessons.map(l => ({ def: !!l.def, idea: !!l.idea, ask: !!l.ask, watch: !!l.watch, set: !!l.set })) };
}"""


def acronyms(text, words):
    """Capital-letter words whose first use has no brackets next to it and that are not in the words list."""
    out, seen = [], set()
    for m in re.finditer(r"\b[A-Z][A-Z0-9]{1,}s?\b", text):
        t = m.group(0)
        if t in seen: continue
        seen.add(t)
        near = text[max(0, m.start() - 3): m.end() + 3]
        if "(" in near or ")" in near: continue
        out.append(t)
    return out


def check(slug):
    log, t0 = [], time.time()
    add = lambda kind, where, msg: log.append((kind, where, msg))
    with sync_playwright() as p:
        if a.engine == "webkit":   # the newest WebKit build that Playwright has already downloaded
            have = sorted(glob.glob(os.path.expanduser("~/Library/Caches/ms-playwright/webkit-*/pw_run.sh")))
            b = p.webkit.launch(**({"executable_path": have[-1]} if have else {}))
        else: b = p.chromium.launch(channel="chrome")
        def page(w, h, scheme="light", q=""):
            pg = b.new_page(viewport={"width": w, "height": h}, color_scheme=scheme)
            pg.add_init_script(HOOK); errs = []
            pg.on("console", lambda m: errs.append(m.text[:300]) if m.type == "error" else None)
            pg.on("pageerror", lambda e: errs.append("page error: " + str(e)[:300]))
            pg.goto(f"{BASE}?x={slug}{w}{scheme}#play-{slug}{q}")
            return pg, errs
        def ready(pg):
            pg.wait_for_selector(".tu-nav button", timeout=45000)
            pg.wait_for_function("window.MathJax && !document.querySelector('.tu') === false && (!document.querySelector('.tu-eq:not(.r)') || document.querySelectorAll('.tu mjx-container').length > 0)", timeout=45000)
            pg.wait_for_timeout(700)

        # the content itself: time, ok flags, the settings of the examples
        pg, errs = page(1440, 900)
        try: pg.wait_for_function("s => window.PG_TUT && PG_TUT[s] && document.querySelector('.tu')", arg=slug, timeout=45000)
        except Exception: b.close(); return slug, [("FAIL", 0, "the tutorial did not load (syntax error, or no PG_TUT entry?) " + "; ".join(errs))], 0
        ready(pg)
        T = pg.evaluate(TIMES, slug)
        if T["no"]: [add("FAIL", l, f"{k}() says ok: false (a calculation on the page does not match its rounded result)") for l, k in T["no"]]
        if T["slow"]: add("WARN", 0, "slow pieces (after a first run, so at least this): " + ", ".join(T["slow"][:6]))
        if T["rest"] > 400: add("WARN", 0, f"the lessons take {T['rest']} ms to build after warm-up: remember the runs (PG.tut.memo) and add them to warm")
        for i, l in enumerate(T["lessons"]):
            miss = [k for k in ("def", "idea", "ask") if not l[k]]
            if miss: add("FAIL", i + 1, "missing: " + ", ".join(miss))
            if l["set"] and not l["watch"]: add("FAIL", i + 1, "an example without a watch text")
            if T["fit"][i] is False: add("WARN", i + 1, "T.lab(settings of this example) names another lesson")
        res = pg.evaluate(LESSONS); [add(*x) for x in res["out"]]
        text = pg.evaluate("() => [...document.querySelectorAll('.tu h2,.tu .tu-lead,.tu-card h3,.tu-card p,.tu-card dt,.tu-card dd,.tu-card li,.tu-card h4,.tu-card .tu-html,.tu-card .h')].map(e => e.textContent).join('\\n')")
        ac = [t for t in acronyms(text, None)]
        if ac: add("WARN", 0, "capital-letter words not spelled out at first use: " + ", ".join(ac[:20]))
        if "—" in text: add("WARN", 0, "long dashes in the text")
        if re.search(r"[\U0001F300-\U0001FAFF]", text): add("FAIL", 0, "emoji in the text")
        if a.shots:
            os.makedirs(a.shots, exist_ok=True); pg.add_style_tag(content="header{visibility:hidden!important}")
            for i in range(len(T["lessons"])):
                pg.evaluate("i => document.querySelectorAll('.tu-nav button')[i].click()", i); pg.wait_for_timeout(200)
                pg.locator(".tu-card:not(.off)").screenshot(path=f"{a.shots}/{slug}-L{i + 1}-1440.png")
        if errs: add("FAIL", 0, "console errors: " + " | ".join(errs[:4]))
        pg.close()

        # other sizes and the dark theme
        for w, h, sc in ((1201, 800, "light"), (820, 1100, "light"), (375, 812, "light"), (1440, 900, "dark")) if a.only != "examples" else ():
            pg, errs = page(w, h, sc); ready(pg); r = pg.evaluate(LESSONS)
            [add(k, l, f"[{w} {sc}] {m}") for k, l, m in r["out"]]
            if a.shots and (w == 375 or sc == "dark"):
                pg.add_style_tag(content="header{visibility:hidden!important}")
                for i in range(len(T["lessons"])):
                    pg.evaluate("i => document.querySelectorAll('.tu-nav button')[i].click()", i); pg.wait_for_timeout(200)
                    pg.locator(".tu-card:not(.off)").screenshot(path=f"{a.shots}/{slug}-L{i + 1}-{'dark' if sc == 'dark' else w}.png")
            if errs: add("FAIL", 0, f"[{w} {sc}] console errors: " + " | ".join(errs[:4]))
            pg.close()

        if a.only == "sizes": T["sets"], T["cells"] = [], []
        # the examples: open each one, compare the lab's settings with the lesson's, go back
        pg, errs = page(1440, 900); ready(pg)
        state = "() => Object.fromEntries(new URLSearchParams(location.hash.split('?')[1] || ''))"
        pg.wait_for_timeout(500); before = pg.evaluate(state)
        plain = lambda v: str(v).lower() if isinstance(v, bool) else (str(int(v)) if isinstance(v, float) and v == int(v) else str(v))
        def compare(i, want, what):
            got = pg.evaluate(state); t1 = time.time()   # a lab writes its link a moment after it changed (up to 0.6 s)
            while time.time() - t1 < 1.2 and any(got.get(k) != plain(v) for k, v in (want or {}).items() if k in got or time.time() - t1 < 0.5):
                pg.wait_for_timeout(60); got = pg.evaluate(state)
            for k, v in (want or {}).items():
                v = str(v).lower() if isinstance(v, bool) else (str(int(v)) if isinstance(v, float) and v == int(v) else str(v))
                if k not in got: add("WARN", i + 1, f"{what}: {k}={v} is not in the lab's link afterwards (fine only if it is the lab's default)")
                elif got[k] != v:
                    try: same = abs(float(got[k]) - float(v)) < 1e-9
                    except ValueError: same = False
                    if not same: add("FAIL", i + 1, f"{what}: the lab changed {k}={v} to {got[k]}")
        for i, s in enumerate(T["sets"]):
            if not s: continue
            pg.evaluate("i => { document.querySelectorAll('.tu-nav button')[i].click(); document.querySelector(`.tu [data-go='${i}']`).click(); }", i)
            pg.wait_for_timeout(700); compare(i, s, "example")
            if not pg.evaluate("() => { const b = document.querySelector('.tu-bar p'); return !!b && b.textContent.length > 20; }"): add("FAIL", i + 1, "no guide bar")
            if T["runs"][i]:
                try: pg.wait_for_function("() => [...document.querySelectorAll('.pg-mount:not([hidden]) .pg-run button')].some(b => /pause/i.test(b.textContent + (b.getAttribute('aria-label') || '')))", timeout=9000)
                except Exception: add("WARN", i + 1, f"the run ({T['runs'][i]}) was not seen playing (a wrong speed name, a very short run, or another Run row?)")
            if a.shots: pg.screenshot(path=f"{a.shots}/{slug}-E{i + 1}.png")
        for i, cs in enumerate(T["cells"]):
            for n, s in enumerate(cs):
                pg.evaluate("([i, n]) => { document.querySelectorAll('.tu-nav button')[i].click(); document.querySelectorAll(`.tu-card[data-l='${i}'] [data-cell]`)[n].click(); }", [i, n]); pg.wait_for_timeout(420); compare(i, s, f"table cell {n + 1}")
        if any(T["sets"]) or any(T["cells"]):
            pg.evaluate("() => document.querySelector('.tu-demo button').click()"); pg.wait_for_timeout(600); after = pg.evaluate(state)
            if after != before: add("FAIL", 0, f"“Back to my lab” did not restore the reader's settings: {before} became {after}")
            if pg.evaluate("() => document.querySelectorAll('.pg-mount').length") != 1: add("FAIL", 0, "an example stayed on the page")
        elif a.only != "sizes": add("FAIL", 0, "no lesson opens an example in the lab")
        if errs: add("FAIL", 0, "console errors while opening examples: " + " | ".join(errs[:4]))
        b.close()
    seen, out = set(), []
    for x in log:   # the same message at several sizes once is enough
        key = (x[0], x[1], re.sub(r"^\[[^\]]*\] ", "", x[2]))
        if key not in seen: seen.add(key); out.append(x)
    return slug, out, time.time() - t0


def main():
    slugs = a.slugs or re.findall(r"'([a-z]+)'", re.search(r"TUTORIALS = \[(.*?)\]", open(os.path.join(ROOT, "site/js/play/catalog.js")).read()).group(1))
    bad = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for slug, log, sec in ex.map(check, slugs):
            f = sum(k == "FAIL" for k, *_ in log); bad += f > 0
            print(f"{slug}: {'FAIL' if f else 'ok'} ({f} to fix, {len(log) - f} to look at, {sec:.0f} s)")
            for k, l, m in sorted(log, key=lambda x: (x[0], x[1])): print(f"   {k} {'lesson ' + str(l) if l else 'all'}: {m}")
    print(f"\n{len(slugs) - bad} of {len(slugs)} tutorials pass")
    sys.exit(1 if bad else 0)


main()
