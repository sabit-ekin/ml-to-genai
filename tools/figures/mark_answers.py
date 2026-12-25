"""Mark the parts of a figure, and the notes text, that give away the answer of the worked example next to it.

A part with class="ans" stays hidden while the solution of the example in the same unit is closed (the CSS is next to
.ex-sol in site/index.html): on the slides when the example is on the slide, in the notes always. Printing shows it.
Run this after pasting a generated figure or re-running a layout script of one of the sections below; it can be run any
number of times and stops when a listed part is not found (the figure has changed: update the list).

    python3 tools/figures/mark_answers.py            # marks what is not marked yet
    python3 tools/figures/mark_answers.py --check    # only says whether everything is marked
"""
import pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parents[2] / 'site/lectures'


def cls(tag, *also):
    """tag: the start of one element, with its class attribute (<line class="ps" x1="5") -> the same with class ans"""
    if ' class="' in tag:
        return tag, tag.replace(' class="', ' class="ans ', 1)
    name = re.match(r'<[\w]+', tag).group(0)
    return tag, tag.replace(name, name + ' class="ans"', 1)


def part(before, answer, after='', tag='tspan'):
    """only the words `answer` between `before` and `after`"""
    return before + answer + after, f'{before}<{tag} class="ans">{answer}</{tag}>{after}'


def dots(cx, cy, r, tail=''):
    """a data point whose color is the answer: a gray dot under it stays"""
    t = f'<circle class="pd" cx="{cx}" cy="{cy}" r="{r}"{tail}/>'
    return t, f'<circle cx="{cx}" cy="{cy}" r="{r - .5:g}" style="fill:var(--p-slate)"/>' + t.replace('class="pd"', 'class="ans pd"')


def label(old, new):
    """the description for screen readers must not say the answer either"""
    return old, new


def para(start):
    """a notes paragraph that only discusses the answer, by its first words"""
    return f'<p class="notes-only">{start}', f'<p class="notes-only ans">{start}'


# Notes text in the sections that a layout script writes. In all other sections the marks are typed in the section file.
TEXT = {
    ('ch04/01-linear-regression.html', 'c04-s01-worked'): [para('The guess ')],
    ('ch04/02-gradient-descent.html', 'c04-s02-worked'): [para('Both gradients are negative')],
    ('ch04/02-gradient-descent.html', 'c04-s02-worked2'): [para('The predictions at the start'), para('The gradients are less than half')],
    ('ch04/02-gradient-descent.html', 'c04-s02-worked3'): [para('The predictions at the start'), para('The intercept is now')],
    ('ch04/03-logistic-regression.html', 'c04-s03-worked'): [para('After the step the four probabilities')],
    ('ch04/08-decision-trees.html', 'c04-s08-split'): [para('Both children are much purer')],
    ('ch04/08-decision-trees.html', 'c04-s08-split2'): [para('"Own" is the purest child')],
    ('ch04/10-svm.html', 'c04-s10-kernelrbf'): [
        part('on the three circles.', ' The near point sits well inside the 0.5 circle; the far point lies far outside the 0.01 circle.', ' In an RBF SVM', 'span')],
    ('ch04/11-naive-bayes.html', 'c04-s11-tennisex'): [para('The two scores are not probabilities')],
    ('ch05/02-hierarchical.html', 'c05-s02-example'): [para('The difference comes from the third merge.')],
    ('ch05/03-dbscan.html', 'c05-s03-example'): [para('The point 1 is the instructive one.')],
    ('ch05/04-gmm.html', 'c05-s04-example'): [para('The update moves both means')],
    ('ch05/05-association-rules.html', 'c05-s05-deck'): [para('The reverse rule ')],
    ('ch05/05-association-rules.html', 'c05-s05-exneg'): [para('A caution about small samples.')],
    ('ch05/05-association-rules.html', 'c05-s05-deckrun'): [para('Beer and Butter drop out at level 1')],
    ('ch05/06-pca.html', 'c05-s06-kth'): [part('does not change', ': \\(5 + 2 = 6 + 1 = 7\\)', '. A rotation', 'span')],
    ('ch05/06-pca.html', 'c05-s06-toy'): [para('With the other normalization')],
    ('ch05/08-anomaly-detection.html', 'c05-s08-example'): [
        part('<p class="notes-only">', 'The same answer comes from the distance to the center of the four corner points, \\((0.5, 0.5)\\): the corners are about 0.71 from it, the far point 13.4. ', 'The rule', 'span')],
}

MARKS = {
    ('ch03/02-types-of-ml.html', 'c03-s02-house'): [
        cls('<line class="ps" x1="80.8" y1="205.7"'),
        cls('<text class="pt h" x="466.5" y="100.9"'), cls('<text class="sm" x="466.5" y="118.9"'),
        cls('<line class="ps" x1="362.7" y1="222" x2="362.7" y2="104.3"'), cls('<line class="ps" x1="66" y1="104.3"'),
        cls('<circle class="pd" cx="362.7" cy="104.3"'),
        cls('<text class="pt h" x="348.7" y="74.3"'), cls('<text class="pt" x="348.7" y="92.3"'),
        part('The five sales', ' and the line that fits them best. The line also answers for a size that was never sold: about 333 thousand dollars at 1,800 square feet', '.</figcaption>', 'span'),
    ],
    ('ch03/02-types-of-ml.html', 'c03-s02-cluster'):
        [dots(x, y, 5.5) for y in (122, 192) for x in (124, 145, 166, 460, 502, 544)] + [
        cls('<path class="pd" d="M145,183'), cls('<text class="pt h" x="157" y="180"'),
        cls('<path class="pd" d="M502,183'), cls('<text class="pt h" x="514" y="180"'),
        label('Second: each customer joins the nearer center, giving groups 12, 15, 18 and 60, 66, 72. Third: each center moves to its group average, 15 and 66. Assigning again changes nothing.',
              'Second: each customer joins the nearer center. Third: each center moves to its group average.'),
    ],
    ('ch04/08-decision-trees.html', 'c04-s08-split'): [
        part('>H = ', '0.391', '</text>'), part('>H = ', '0.787', '</text>'),
        label('12 dots and 1 star, entropy 0.391.', '12 dots and 1 star.'), label('4 dots and 13 stars, entropy 0.787.', '4 dots and 13 stars.'),
    ],
    ('ch04/08-decision-trees.html', 'c04-s08-split2'): [
        part('>H = ', '0.544', '</text>'), part('>H = ', '0.971', '</text>'), part('>H = ', '0.980', '</text>'),
        label('7 dots and 1 star, entropy 0.544.', '7 dots and 1 star.'), label('4 dots and 6 stars, entropy 0.971.', '4 dots and 6 stars.'), label('5 dots and 7 stars, entropy 0.980.', '5 dots and 7 stars.'),
        ('<p class="f">Balance removes 2.8×', '<p class="f ans">Balance removes 2.8×'),
    ],
    ('ch04/10-svm.html', 'c04-s10-kernelrbf'): [
        part('near: k = ', '0.865', '</text>'), part('far: k ', '≈ 0', '</text>'),
        ('<p class="notes-only">The squared distances are \\(0.5^2 + 0.2^2 = 0.29\\) and \\(4^2 + 4^2 = 32\\). ',
         '<p class="notes-only"><span class="ans">The squared distances are \\(0.5^2 + 0.2^2 = 0.29\\) and \\(4^2 + 4^2 = 32\\). </span>'),
        label('sits deep inside the 0.5 circle, similarity 0.865.', 'sits deep inside the 0.5 circle.'),
        label('lies far outside the 0.01 circle, similarity about one in ten million.', 'lies far outside the 0.01 circle.'),
    ],
    ('ch05/01-kmeans.html', 'c05-s01-example'):
        [dots(x, y, 4.2) for x, y in (('56.2', '211.8'), ('56.2', '189.6'), ('78.4', '211.8'), ('211.6', '56.4'), ('233.8', '56.4'), ('211.6', '34.2'))] + [
        cls('<path d="M57.6,198.4'), cls('<path class="ps" d="M57.6,198.4'), cls('<path d="M213,43'), cls('<path class="ps" d="M213,43'),
        cls('<foreignObject x="372" y="63.3"'), cls('<foreignObject x="376" y="111.3"'),
        cls('<text x="420" y="174"'), cls('<text class="sm" x="300" y="210"'),
        ('The six points, the starting centroids (dashed circles) and the centroids after one update (crosses).',
         'The six points and the starting centroids (dashed circles)<span class="ans">, and the centroids after one update (crosses)</span>.'),
        label('(1, 1) and (9, 8). After one assignment and one update the centroids sit at (4/3, 4/3) and (25/3, 25/3), and a second assignment changes nothing.', '(1, 1) and (9, 8).'),
    ],
    ('ch05/02-hierarchical.html', 'c05-s02-example'): [('<figure class="notes-only">', '<figure class="notes-only ans">')],
    ('ch05/03-dbscan.html', 'c05-s03-example'): [
        ('<div class="tw notes-only">', '<div class="tw notes-only ans">'), ('<figure class="notes-only">', '<figure class="notes-only ans">'),
    ],
    ('ch05/04-gmm.html', 'c05-s04-example'): [
        cls('<line class="ps" x1="317" y1="186"'), cls('<line class="ps" x1="323" y1="186"'),
        cls('<text class="sm" x="320" y="108"'), cls('<text class="sm" x="320" y="124"')] +
        [dots(x, 220, 6) for x in ('191.1', '249.1', '320', '390.9', '448.9')] +
        [cls(f'<circle class="pd" cx="{x}" cy="220" r="6" style="opacity:{o}"') for x, o in (('191.1', '1.00'), ('249.1', '0.98'), ('320', '0.60'), ('390.9', '0.05'), ('448.9', '0.00'))] +
        [cls(f'<text class="sm" x="{x}" y="242"') for x in ('191.1', '249.1', '320', '390.9', '448.9')] + [
        label('At x = 1.5, halfway between, two bars show the heights 0.078 and 0.052, in the ratio 60 to 40. Below, the five data points -0.5, 0.4, 1.5, 2.6 and 3.5, each colored by its share of component 1: 100 percent, 98 percent, 60 percent, 5 percent, 0 percent.',
              'At x = 1.5, halfway between, two bars show the two heights. Below, the five data points -0.5, 0.4, 1.5, 2.6 and 3.5, each colored by its share of component 1.'),
        ('<div class="tw notes-only">', '<div class="tw notes-only ans">'),
        ('<p class="notes-only">The table shows the arithmetic.', '<p class="notes-only ans">The table shows the arithmetic.'),
    ],
    ('ch05/06-pca.html', 'c05-s06-kth'): [
        part('</tspan> = ', '6', '</text>'), part('</tspan> = ', '1', '</text>'), part('scores: variances ', '6 and 1', ', covariance 0'),
    ],
    ('ch09/09-deployment.html', 'c09-s09-quant'): [
        cls('<line class="ps" x1="220.0" y1="50"'), cls('<circle class="pd" cx="220.6" cy="156"'),
        cls('<line class="ps" x1="417.4" y1="50"'), cls('<circle class="pd" cx="418.9" cy="156"'),
        part('zero-point z = ', '−64', '</text>'), part('1.234 → ', '15 → back to 1.239', '</text>'), part('scale s = ', '4 / 255 ≈ 0.0157', '</text>'),
    ],
    ('ch10/04-dqn.html', 'c10-s04-example'): [('<figure class="notes-only">', '<figure class="notes-only ans">')],
    ('ch10/06-rl-practice.html', 'c10-s06-polecurve'): [
        cls('<line x1="64.0" y1="85.9"'), cls('<polyline class="ps" points="64.0,190.0 69.9,176.2'), part('→ ', '6.90', ': every 20th'),
    ],
    ('ch11/01-tokens-embeddings.html', 'c11-s01-cosine'): [
        part('>', '39°', '</text>'), part('>', '114°', '</text>'), part('cos = ', '0.78', '</text>'), part('cos = ', '−0.40', '</text>'),
        label('v at 39 degrees from u with cosine 0.78, and w at 114 degrees from u with cosine minus 0.40.', 'v at a sharp angle from u, and w at more than a right angle from u.'),
    ],
    ('ch12/05-text-to-image.html', 'c12-s05-pixels'): [
        part('>', '786,432', '</text>'), part('>', '16,384', ' numbers</text>'), part('>', '48×', '</text>'),
    ],
    ('ch12/06-evaluating-generative.html', 'c12-s06-likelihood'): [
        part('at most ', 'b + 0.0022', '</text>'), cls('<text class="sm" x="320" y="208"'),
    ],
    ('ch12/06-evaluating-generative.html', 'c12-s06-human'): [part('gap 100: ', '0.64', '</text>')],
    ('ch13/01-vit-clip.html', 'c13-s01-patches'): [
        part('(real grid: ', '14 × 14', ')</text>'), part('>', '768', '</text>'), part('>', '196', ' patch tokens in reading order'), part('plus 1 class token: ', '197', '</text>'),
        part('cut into 16 × 16 patches', ' gives 14 × 14 = 196 patches of 16 · 16 · 3 = 768 numbers each', '. A learned matrix', 'span'),
    ],
}

for unit, marks in TEXT.items():
    MARKS[unit] = MARKS.get(unit, []) + marks

if __name__ == '__main__':
    check, todo, bad = '--check' in sys.argv, 0, []
    for (f, unit), marks in MARKS.items():
        p = ROOT / f
        s = p.read_text()
        a = s.index(f'data-id="{unit}"')
        b = s.index('</section>', a)
        u = s[a:b]
        for old, new in marks:
            if new in u and old not in u:   # marked already
                continue
            if u.count(old) != 1:
                bad.append(f'{f} {unit}: found {u.count(old)} times: {old[:90]}')
                continue
            u = u.replace(old, new)
            todo += 1
        if not check:
            p.write_text(s[:a] + u + s[b:])
    print('\n'.join(bad))
    print(f'{sum(map(len, MARKS.values()))} parts, {todo} {"not marked" if check else "marked now"}, {len(bad)} not found')
    sys.exit(bool(bad) or (check and bool(todo)))
