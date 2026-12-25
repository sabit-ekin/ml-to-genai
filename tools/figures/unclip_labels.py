"""One-time edit, already applied (Dec 25, 2026), kept as the record: labels that ran past the edge of their figure.

Widens the drawing area of a figure, or moves, wraps or shortens the label. The same edit goes into the
figure fragments (tools/figures/fig*.json), so a section that is laid out again keeps it.
Run from anywhere: python3 tools/figures/unclip_labels.py
"""
import glob, json, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parents[2]
# unit: (text that names the figure, new viewBox or None, [(old, new), ...])
FIX = {
    'c01-s07-aa': ('dominated: another', None, [
        ('<text x="610" y="182" class="sm">', '<text x="694" y="182" text-anchor="end" class="sm">'),
        ('<text x="610" y="196" class="sm">', '<text x="694" y="196" text-anchor="end" class="sm">')]),
    'c03-s02-rlinside': ('Reinforcement', '0 0 654 292', []),
    'c04-s01-roster': ('non-parametric', '0 0 646 347', []),
    'c04-s01-twoways': ('one jump', None, [('<text class="sm" x="62" y="0" text-anchor="end">3</text>', '')]),
    'c04-s02-lcurve': ('12.67', '0 0 646 372', []),
    'c04-s04-f1map': ('F1 bands', '0 0 656 322', []),
    'c04-s04-pairs': ('the same number', None, [
        ('<text class="sm" x="422" y="284" text-anchor="start">the same number as the area under the staircase</text>',
         '<text class="sm" x="422" y="276" text-anchor="start">the same number as</text>'
         '<text class="sm" x="422" y="291" text-anchor="start">the area under the staircase</text>')]),
    'c04-s04-prc': ('same ROC curve', '0 0 656 252', []),
    'c04-s04-roc3': ('toward the top left', None, [
        ('toward the top left: better', 'top left: better'), ('toward the bottom right: worse', 'bottom right: worse')]),
    'c04-s07-cost': ('holding 1% of data', '0 0 650 262', []),
    'c04-s07-dist': ('direction only; for text', None, [
        ('direction only; for text, embeddings', 'direction only;<br>for text, embeddings')]),
    'c04-s08-split': ('30 loans', '0 0 300 276', []),
    'c04-s10-problem': ('trained on only the 2', None, [
        ('trained on only the 2 support vectors: the same line', 'only the 2 support vectors: same line')]),
    'c04-s10-rbf': ('one bump per support', '0 0 660 262', []),
    'c04-s10-what': ('a curved boundary', '0 0 650 220', []),
    'c04-s12-lc': ('wide gap, still closing', '0 0 650 250', []),
    'c05-s01-objective': ('centroids moved off', '0 0 648 230', []),
    'c05-s02-anatomy': ('first merge', '0 0 684 280', [
        ('<text class="sm pt" x="605.1" y="156" style="font-weight:700">first merge: D+E at 1.00</text>',
         '<text class="sm pt" x="605.1" y="142" style="font-weight:700">first merge:</text>'
         '<text class="sm pt" x="605.1" y="156" style="font-weight:700">D+E at 1.00</text>')]),
    'c05-s06-cov': ('centered data', None, [
        ('<text class="sm" x="84" y="18" text-anchor="middle" style="font-weight:700">centered data',
         '<text class="sm" x="2" y="18" style="font-weight:700">centered data')]),
    'c06-s04-huber': ('residual r', None, [('x="560" y="232">residual r', 'x="526" y="232">residual r')]),
    'c07-s05-ln': ('Layer normalization', '-22 0 664 190', []),
    'c08-s03-kinds': ('no training data here', '0 0 760 306', []),
    'c09-s05-lr': ('Gradual unfreezing', '0 0 770 250', []),
    'c09-s07-anatomy': ('daily season', '0 0 772 330', []),
    'c09-s09-export': ('execution providers', None, [('x="634" y="28">execution', 'x="612" y="28">execution')]),
    'c11-s01-context': ('E[bank]', '0 0 692 210', []),
    'c12-s01-timeline': ('Video, flow matching', '0 0 668 300', []),
    'c12-s01-trilemma': ('each family gives up', '0 0 640 272', []),
    'c12-s03-pipeline': ('training set', '-6 0 646 268', []),
    'c12-s06-memo': ('a copied sample', '0 0 646 236', []),
}
SVG = re.compile(r'<svg\b[^>]*\bfig\b.*?</svg>', re.S)


def fix(svg, box, swaps):
    if box:
        svg, n = re.subn(r'viewBox="[^"]*"', f'viewBox="{box}"', svg, count=1)
        assert n == 1
    for old, new in swaps:
        assert svg.count(old) == 1, old
        svg = svg.replace(old, new)
    return svg


pages = {p: p.read_text() for p in ROOT.glob('site/lectures/ch*/*.html')}
parts = {p: p.read_text() for p in ROOT.glob('tools/figures/fig*.json')}
for unit, (mark, box, swaps) in FIX.items():
    page = next(p for p, s in pages.items() if f'data-id="{unit}"' in s)
    s = pages[page]
    i = s.index(f'data-id="{unit}"'); j = s.index('</section>', i)
    hits = [m.group(0) for m in SVG.finditer(s[i:j]) if mark in m.group(0)]
    if not hits:
        print('NOT IN THE LECTURE:', unit); continue
    assert len(hits) == 1, (unit, len(hits))
    new = fix(hits[0], box, swaps)
    pages[page] = s[:i] + s[i:j].replace(hits[0], new) + s[j:]
    a, b = json.dumps(hits[0])[1:-1], json.dumps(new)[1:-1]
    a2, b2 = json.dumps(hits[0], ensure_ascii=False)[1:-1], json.dumps(new, ensure_ascii=False)[1:-1]
    where = []
    for p, t in parts.items():
        for x, y in ((a, b), (a2, b2)):
            if x in t:
                parts[p] = t = t.replace(x, y); where.append(p.name); break
    print(unit, page.name, *where)
for p, s in {**pages, **parts}.items():
    if s != p.read_text():
        p.write_text(s)
