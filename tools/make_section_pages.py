# /// script
# requires-python = ">=3.12"
# dependencies = ["beautifulsoup4", "lxml"]
# ///
"""Make one plain page per section, with a real address, for search engines.

    uv run -q tools/make_section_pages.py            # writes site/notes/*.html and site/sitemap.xml
    uv run -q tools/make_section_pages.py --audit    # writes nothing; prints what each page would say

In the course itself every section is a "#lecture-N-M" address, and search engines drop everything after
the "#", so to them the whole course is one page. Each page made here (notes/<slug>.html) has the section's
intro, goals, one paragraph per subsection, take-aways and buttons into the interactive notes and slides.
Everything comes from the section file and js/course-plan.js: never edit site/notes or the sitemap by hand.
publish-site.sh runs this before every publish. The addresses use the slug, not the number, so they survive
a renumbering; a changed slug does change the address.
"""
import glob, html, json, os, re, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from bs4 import BeautifulSoup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = 'https://sabit-ekin.github.io/ml-to-genai/'
IMG = 'https://raw.githubusercontent.com/sabit-ekin/ml-to-genai/main/.github/readme/social-preview.png'
AUTHOR = {'@type': 'Person', 'name': 'Sabit Ekin', 'url': 'https://sabit-ekin.github.io/'}
CC = 'https://creativecommons.org/licenses/by/4.0/'
SKIP = {'The section at a glance', 'Check your understanding'}
KEEP = {'b', 'strong', 'i', 'em', 'code', 'sub', 'sup', 'br'}
# a paragraph that only makes sense next to a figure, a control or the slide is not used
DEPENDS = re.compile(r'\b(figures?|panels?|sliders?|click|drag|hover|tick|check the box|playground|explainer|workbench|simulation|animation|'
                     r'widget|buttons?|press|replay|above|below|pictures?|pictured|photo|screenshot|plots?|charts?|diagrams?|drawing|maps?|tables?|cards?|tiles?|'
                     r'grids?|code cells?|the code|calculator|row by row|switch to|slides?|on the (left|right)|shown|here (is|are)|(blue|red|maroon|green|gold|orange|purple|teal|gray|dashed|dotted) '
                     r'(line|curve|dot|arrow|point|bar|box|band|area|region|cell)s?|end of this section|try it)\b', re.I)
# nor one that leans on what stands before it: a paragraph, a formula, a list or a figure
LEANS = re.compile(r'^(it|its|this|that|these|those|they|their|both|all (two|three|four|five|six)|each (answers?|of|one)|the same|then|now|so|but|and|also|here|there|again|another|with the|read|worked|'
                   r'the (first|second|third|other|two|three|last|next|result|answer|trouble|reason|rest)|as a check|in (both|this|that|each|the objective)|for example|because|notice|first|second|third|finally|hence|thus)\b', re.I)
# subsections that are about one simulation or one set of numbers: a link is enough
BOUND = re.compile(r'simulation|worked|by hand|step by step|^predict|in one picture|workbench', re.I)
esc = html.escape


def inner(tag):
    """The text of an element as simple HTML, with the math left for MathJax."""
    tag = BeautifulSoup(str(tag), 'lxml').find(tag.name)
    for x in tag.select('.ans, .speaker, svg, button, script'): x.decompose()
    for x in tag.find_all(True):
        if x.name in KEEP: x.attrs = {}
        else: x.unwrap()
    return re.sub(r'\s+', ' ', re.sub(r'\\class\{[^}]*\}', '', tag.decode_contents())).strip()


def words(s):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', '', s))).strip()


def paragraph(unit):
    ps = [p for p in unit.find_all('p', recursive=False) if not {'ans', 'slides-only', 'reveal-target', 'practonly', 'pyonly'} & set(p.get('class', []))]
    # only an opening paragraph: the first one of the notes, or else the first line of the slide. A later one assumes the ones before it
    notes = [p for p in ps if 'notes-only' in p.get('class', [])]
    ps = notes[:1] + [p for p in ps if p not in notes][:1]
    if BOUND.search(unit.find('h3').get_text()): return ''
    for p in ps:
        text = p.get_text(' ', strip=True)
        if len(text) >= 90 and not text.endswith(':') and not p.select('.ans') and not DEPENDS.search(text) and not LEANS.search(text): return inner(p)
    return ''


def points(unit):
    """The unit's cards, or else its bullets: often they are the answer to its heading. All of them or none."""
    cards = [c for c in unit.select('.ccards > .ccard') if not c.find_parent(class_=['example', 'bench', 'speaker'])]
    lists = [l for l in unit.find_all(['ul', 'ol'], recursive=False) if not l.get('class') or set(l['class']) <= {'f', 'notes-only'}]
    out = []
    for c in cards or (lists[0].find_all('li', recursive=False) if lists else []):
        for b in c.find_all(['div', 'p', 'span', 'br']): b.insert_before(' ')
        t = c.find('b', recursive=False)
        if t and cards and not re.search(r'[.:?!]$', t.get_text(strip=True)): t.append(':')
        if t: t.insert_after(' ')
        x = inner(c)
        if len(words(x)) < 20 or DEPENDS.search(words(x)): return []
        out.append(x)
    return out if 2 <= len(out) <= 8 and sum(len(words(x)) for x in out) <= 1300 else []


def read(job):
    try: return read_section(job[0])
    except Exception as e: return {'error': f'{type(e).__name__}: {e}'}


def read_section(path):
    s = BeautifulSoup(open(path, encoding='utf-8').read(), 'lxml')
    d = {'lead': '', 'goals': [], 'parts': [], 'more': [], 'take': []}
    for u in s.select('section.unit'):
        if {'practice', 'py'} & set(u['class']): break
        if 'section-head' in u['class']:
            d['lead'] = inner(u.find('p')); d['goals'] = [inner(li) for li in u.select('.goals li')]; continue
        name = u.find('h3').get_text().strip()
        if name in SKIP: continue
        if name == 'Take-aways': d['take'] = [inner(li) for li in u.find_all('li')]; continue
        p, pts = paragraph(u), points(u)
        text = '\n'.join(filter(None, [f'<p>{p}</p>' if p else '', ul(pts) if pts else '']))
        (d['parts'] if text else d['more']).append((u['data-id'], name, text))
    return d


def shorten(t, n=158):
    if len(t) <= n: return t
    cut = [m.end() for m in re.finditer(r'[.?!](?= )', t[:n + 1])]
    return t[:cut[-1]] if cut and cut[-1] >= 90 else t[:n].rsplit(' ', 1)[0].rstrip(' ,.;:') + '…'


CSS = '''
:root { color-scheme: light dark; --m: #500000; --bg: #fff; --ink: #1d1b1b; --ink2: #5d5a5a; --line: #d6d3d3; }
@media (prefers-color-scheme: dark) { :root { --m: #e3a9a9; --bg: #1a1818; --ink: #ece8e8; --ink2: #b5afaf; --line: #433e3e; } }
body { margin: 0; background: var(--bg); color: var(--ink); font: 400 17px/1.65 "Noto Sans", Arial, sans-serif; overflow-wrap: break-word; }
header { background: #500000; } header a { display: block; max-width: 44rem; margin: auto; padding: .8rem 1.2rem; color: #fff; font: 600 1.05rem Oswald, sans-serif; text-transform: uppercase; text-decoration: none; letter-spacing: .02em; }
main { max-width: 44rem; margin: auto; padding: 1.4rem 1.2rem 3rem; } a { color: var(--m); }
h1 { font: 600 2.2rem/1.15 Oswald, sans-serif; text-transform: uppercase; color: var(--m); margin: .2rem 0 .8rem; }
h2 { font-size: 1.12rem; line-height: 1.4; margin: 1.7rem 0 .3rem; } h2 a { text-decoration: none; } h2 a:hover { text-decoration: underline; }
p { margin: .3rem 0 .8rem; } li { margin: .2rem 0; } code { font-size: .9em; } .crumb { color: var(--ink2); font-size: .9rem; margin: 0; }
.go { display: inline-block; background: #500000; color: #fff; font-weight: 700; text-decoration: none; padding: .6rem 1.1rem; border-radius: 6px; margin: .3rem .6rem .3rem 0; }
.go.b { background: none; color: var(--m); box-shadow: inset 0 0 0 1.5px var(--m); }
.near { display: flex; flex-wrap: wrap; justify-content: space-between; gap: .4rem 1.5rem; margin-top: 2rem; }
.foot { border-top: 1px solid var(--line); margin-top: 1.2rem; padding-top: 1rem; color: var(--ink2); font-size: .9rem; }
mjx-container > svg { max-width: 100%; }
'''


def page(title, og, desc, url, kind, ld, body, math=True):
    data = json.dumps(ld, ensure_ascii=False).replace('</', '<\\/')
    mj = r'''<script>window.MathJax = { tex: { inlineMath: [['\\(', '\\)']] }, options: { enableMenu: false } };</script>
<script defer src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg.min.js"></script>
''' if math else ''
    return f'''<!doctype html>
<!-- made by tools/make_section_pages.py: do not edit -->
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)}</title>
<meta name="description" content="{esc(desc)}">
<link rel="canonical" href="{url}">
<meta property="og:type" content="{kind}">
<meta property="og:site_name" content="ML to Gen AI">
<meta property="og:title" content="{esc(og)}">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:url" content="{url}">
<meta property="og:image" content="{IMG}">
<meta property="og:image:width" content="1280">
<meta property="og:image:height" content="640">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="../favicon.ico" sizes="any">
<link rel="icon" type="image/svg+xml" href="../img/logo-icon.svg">
<script type="application/ld+json">{data}</script>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Oswald:wght@600&family=Noto+Sans:ital,wght@0,400;0,700;1,400&display=swap">
{mj}<style>{CSS}</style></head><body>
<header><a href="../">From Classical ML to Modern (Generative) AI</a></header>
<main>
{body}
</main></body></html>
'''


def ul(items):
    return '<ul>' + ''.join(f'<li>{x}</li>' for x in items) + '</ul>'


def main():
    plan = json.loads(subprocess.check_output(['node', '-e', 'global.window={};require(process.argv[1]);console.log(JSON.stringify(window.COURSE_PLAN))', ROOT + '/site/js/course-plan.js']))
    course, secs = plan['course']['title'], []
    for ch in plan['chapters']:
        for m, s in enumerate(ch.get('sections') or [], 1):
            if f"{ch['n']}.{m}" in plan['ready']:
                f = f"site/lectures/ch{ch['n']:02d}/{m:02d}-{s['slug']}.html"
                secs.append({'n': ch['n'], 'm': m, 'ch': ch['title'], 'title': s['title'], 'slug': s['slug'], 'file': f})
    with ProcessPoolExecutor(4) as pool: read_all = list(pool.map(read, [(f"{ROOT}/{s['file']}", s['n'], s['m']) for s in secs]))
    # a section that cannot be used gets no page and a warning: it must never stop a publish (publish-site.sh runs this)
    good, seen = [], {'index'}
    for s, d in zip(secs, read_all):
        why = d.get('error') or ('its slug is used twice' if s['slug'] in seen else '') or ('it has no intro, goals or Take-aways' if not (d['lead'] and d['goals'] and d['take']) else '')
        if why: print(f"WARNING: no page for section {s['n']}.{s['m']} ({s['slug']}): {why}")
        else: good.append((s, d)); seen.add(s['slug'])
    secs, read_all = [s for s, _ in good], [d for _, d in good]
    # the day each section file last changed, from git, in one pass
    changed, day = {}, ''
    for line in subprocess.check_output(['git', '-C', ROOT, 'log', '--format=@%cs', '--name-only', '--', 'site/lectures'], text=True).splitlines():
        if line.startswith('@'): day = line[1:]
        elif line: changed.setdefault(line, day)

    pages, audit = {}, []
    for i, (s, d) in enumerate(zip(secs, read_all)):
        pid, app, url = f"{s['n']}.{s['m']}", f"../#lecture-{s['n']}-{s['m']}", f"{SITE}notes/{s['slug']}.html"
        desc = shorten(re.sub(r'\\\((.*?)\\\)', lambda k: re.sub(r'[\\{}$]', '', k[1]), words(d['lead'])))
        ld = {'@context': 'https://schema.org', '@graph': [
            {'@type': 'LearningResource', 'name': s['title'], 'description': desc, 'url': url, 'inLanguage': 'en', 'isAccessibleForFree': True, 'license': CC,
             'learningResourceType': 'Lecture notes', 'author': AUTHOR, 'isPartOf': {'@id': SITE + '#course'}},   # the course itself is described once, on the home page
            {'@type': 'BreadcrumbList', 'itemListElement': [
                {'@type': 'ListItem', 'position': 1, 'name': course, 'item': SITE},
                {'@type': 'ListItem', 'position': 2, 'name': 'All sections', 'item': SITE + 'notes/'},
                {'@type': 'ListItem', 'position': 3, 'name': s['title'], 'item': url}]}]}
        link = lambda uid, name: f'<a href="{app}/{uid}">{esc(name)}</a>'
        near = [f'<a href="{x["slug"]}.html" rel="{r}">{a}{esc(x["title"])}{b}</a>' for x, r, a, b in
                ([(secs[i - 1], 'prev', '← ', '')] if i else []) + ([(secs[i + 1], 'next', '', ' →')] if i + 1 < len(secs) else [])]
        body = '\n'.join(filter(None, [
            f'<p class="crumb"><a href="./">All sections</a> · Chapter {s["n"]}: {esc(s["ch"])} · Section {pid}</p>',
            f'<h1>{esc(s["title"])}</h1>', f'<p>{d["lead"]}</p>',
            f'<p><a class="go" href="{app}">Open the interactive notes</a><a class="go b" href="{app}-slides">Open the slides</a></p>',
            '<h2>After this section you can</h2>', ul(d['goals']),
            *[f'<h2>{link(u, name)}</h2>\n{text}' for u, name, text in d['parts']],
            '<h2>Take-aways</h2>', ul(d['take']),
            '<h2>Also in this section</h2>\n' + ul(link(u, name) for u, name, _ in d['more']) if d['more'] else '',
            '<p class="near">' + ''.join(near) + '</p>',
            f'<p class="foot">This is a short text version. The interactive notes add the figures, simulations, worked examples, practice questions and Python. By <a href="https://sabit-ekin.github.io/">Sabit Ekin</a>, Texas A&amp;M University, <a href="{CC}">CC BY 4.0</a>.</p>']))
        pages[s['slug'] + '.html'] = page(f"{s['title']} · ML to Gen AI course notes", s['title'], desc, url, 'article', ld, body)
        audit.append((pid, s, d, desc, len(words(body).split())))

    body, last = ['<p class="crumb"><a href="../">Course home</a></p>', '<h1>All sections</h1>', f'<p>Every section of <b>{esc(course)}</b> as a short text page. Each one links to the interactive notes and slides.</p>'], 0
    for n in dict.fromkeys(s['n'] for s in secs):
        mine = [s for s in secs if s['n'] == n]
        body += [f'<h2>Chapter {n}: {esc(mine[0]["ch"])}</h2>', ul(f'<a href="{s["slug"]}.html">{s["n"]}.{s["m"]} {esc(s["title"])}</a>' for s in mine)]
    idesc = 'All sections of the free course From Classical Machine Learning to Modern (Generative) AI, from linear regression and neural networks to transformers and agents.'
    pages['index.html'] = page('All sections · ML to Gen AI course notes', f'All sections: {course}', idesc, SITE + 'notes/', 'website',
        {'@context': 'https://schema.org', '@type': 'CollectionPage', 'name': 'All sections', 'url': SITE + 'notes/', 'isPartOf': {'@id': SITE + '#course'}}, '\n'.join(body), math=False)

    if '--audit' in sys.argv:
        for pid, s, d, desc, nw in audit:
            print(f"\n### {pid} {s['title']} | {nw} words | {len(d['parts'])} with text, {len(d['more'])} links\nDESC {desc}")
            for _, name, p in d['parts']: print(f'  [{name}] {words(p)}')
        return
    out = ROOT + '/site/notes'; os.makedirs(out, exist_ok=True)
    for old in glob.glob(out + '/*.html'):
        if os.path.basename(old) not in pages: os.remove(old)   # a section that was renamed or taken out
    for name, text in pages.items(): open(f'{out}/{name}', 'w', encoding='utf-8').write(text)
    rows = [(SITE, ''), (SITE + 'atlas.html', ''), (SITE + 'notes/', '')] + [(f"{SITE}notes/{s['slug']}.html", changed.get(s['file'], '')) for s in secs]
    open(ROOT + '/site/sitemap.xml', 'w', encoding='utf-8').write(
        '<?xml version="1.0" encoding="UTF-8"?>\n<!-- made by tools/make_section_pages.py. Real addresses only: search engines drop everything after a "#". -->\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + ''.join(f'  <url><loc>{u}</loc>{f"<lastmod>{c}</lastmod>" if c else ""}</url>\n' for u, c in rows) + '</urlset>\n')
    print(f'{len(secs)} section pages, the list of all sections and the sitemap are up to date.')


if __name__ == '__main__': main()
