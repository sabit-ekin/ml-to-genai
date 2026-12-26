# /// script
# dependencies = ["playwright"]
# ///
"""Browser check of the scenario bar above a lab (PG.scenarios in site/js/play/core.js).

    python3 tools/serve.py 8813 &
    uv run tools/check_scenarios.py neural            # Chrome: 1440 light, 1100 dark, 375 dark
    uv run tools/check_scenarios.py --webkit neural   # Safari's engine

For every scenario and version: no error, the bar and the lab keep their height (on a phone the text under the pictures may wrap one line more), no sideways scroll, the version is the one
marked as chosen, its link opens the same version again, "Compare all" finishes and fills every result, and "Tutorial" opens
a lesson that names the scenario (scn: ['key'] in <slug>-tutorial.js).
"""
import argparse, glob, os, sys
from concurrent.futures import ThreadPoolExecutor
from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("slugs", nargs="+")
ap.add_argument("--port", default="8813")
ap.add_argument("--webkit", action="store_true")
ap.add_argument("--jobs", type=int, default=3)
a = ap.parse_args()
SIZES = [(1440, 900, "light"), (1100, 800, "dark"), (375, 812, "dark")]

RUN = """async () => {
  const w = t => new Promise(r => setTimeout(r, t)), $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
  const out = [], bar = new Set(), links = [], keys = $$('.pg-scl [data-s]').map(b => b.dataset.s).filter(Boolean);
  const until = async (f, ms) => { const t = performance.now(); while (!f() && performance.now() - t < ms) await w(60); return f(); };
  const pick = k => { const s = $('.pg-scl select'); s.value = k; s.dispatchEvent(new Event('change', { bubbles: true })); };
  if (keys.length < 3) out.push('only ' + keys.length + ' scenarios');
  for (const k of keys) {
    const lab = new Set(); pick(k); await w(250);
    const vs = $$('.pg-scs>.on [data-v]'); if (vs.length < 2 || vs.length > 4) out.push(k + ': ' + vs.length + ' versions');
    for (let i = 0; i < vs.length; i++) {
      const old = location.hash, same = $$('.pg-scs>.on [data-v]')[i].getAttribute('aria-pressed') === 'true';
      $$('.pg-scs>.on [data-v]')[i].click(); await w(420);
      if (!same) await until(() => location.hash !== old, 4000);   // on a busy computer the link is written later
      const on = $$('.pg-scs>.on [data-v]').map(b => b.getAttribute('aria-pressed')).indexOf('true');
      if (on !== i) out.push(`${k}: version ${i} was clicked, ${on} is marked`);
      if (document.documentElement.scrollWidth > innerWidth) out.push(`${k} ${i}: sideways scroll`);
      bar.add($('.pg-scn').offsetHeight); lab.add($('.pg-lab').offsetHeight);
      links.push([k, i, location.hash]);
    }
    if (Math.max(...lab) - Math.min(...lab) > (innerWidth < 761 ? 30 : 0)) out.push(`${k}: the lab changes its height between versions: ${[...lab]}`);
    const c = $('.pg-scs>.on [data-a="cmp"]');
    if (c) {
      c.click(); await w(80);
      if (!(await until(() => !c.disabled, 25000))) out.push(k + ': "Compare all" takes more than 25 s');
      const blank = $$('.pg-scs>.on [data-v] small').filter(s => !s.textContent.trim() || /^not /.test(s.textContent)).length;
      if (blank) out.push(`${k}: ${blank} versions without a result after "Compare all"`);
    }
  }
  if (bar.size > 1) out.push('the bar changes its height: ' + [...bar]);
  return { out, links, keys };
}"""


def check(job):
    slug, (w, h, scheme) = job
    out, errs = [], []
    with sync_playwright() as p:
        if a.webkit:
            local = sorted(glob.glob(os.path.expanduser("~/Library/Caches/ms-playwright/webkit-*/pw_run.sh")))
            b = p.webkit.launch(executable_path=local[-1]) if local else p.webkit.launch()
        else:
            b = p.chromium.launch(channel="chrome")

        def page(q=""):
            pg = b.new_page(viewport={"width": w, "height": h}, color_scheme=scheme)
            pg.on("pageerror", lambda e: errs.append(str(e)[:200]))
            pg.on("console", lambda m: errs.append(m.text[:200]) if m.type == "error" else None)
            pg.goto(f"http://localhost:{a.port}/{q or '#play-' + slug}")
            pg.wait_for_selector(".pg-scn", timeout=60000); pg.wait_for_timeout(700)
            return pg
        pg = page(); r = pg.evaluate(RUN); out += r["out"]
        if w == 1440:   # once is enough for what does not depend on the size
            for k in r["keys"]:
                pg.evaluate("k => { const s = document.querySelector('.pg-scl select'); s.value = k; s.dispatchEvent(new Event('change', { bubbles: true })); }", k)
                pg.wait_for_timeout(120)
                pg.evaluate("() => document.querySelector('.pg-scs>.on [data-a=lesson]').click()"); pg.wait_for_timeout(350)
                ok = pg.evaluate("([s, k]) => { const i = [...document.querySelectorAll('.tu-nav button')].findIndex(b => b.getAttribute('aria-pressed') === 'true'), l = window.PG_TUT[s].lessons[i]; return !!l && (l.scn || []).includes(k); }", [slug, k])
                if not ok: out.append(f"{k}: no lesson with scn: ['{k}']")
            for k, i, q in r["links"]:
                p2 = page(q); p2.wait_for_timeout(200)
                got = p2.evaluate("() => [document.querySelector('.pg-scl select').value, [...document.querySelectorAll('.pg-scs>.on [data-v]')].findIndex(b => b.getAttribute('aria-pressed') === 'true')]")
                if got != [k, i]: out.append(f"the link of {k} {i} opens {got}")
                p2.close()
        b.close()
    return f"{slug} {w} {scheme}", out + sorted(set(errs))


bad = 0
with ThreadPoolExecutor(a.jobs) as ex:
    for name, out in ex.map(check, [(s, z) for s in a.slugs for z in SIZES]):
        bad += bool(out); print(name, "FAIL" if out else "ok")
        for x in out: print("  ", x)
sys.exit(1 if bad else 0)
