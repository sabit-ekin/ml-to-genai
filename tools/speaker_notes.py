#!/usr/bin/env python3
"""Speaker notes: read what a slide shows, and check the notes.

    python3 tools/speaker_notes.py show site/lectures/ch04/02-gradient-descent.html [unit id ...]
        every slide as text (what the slide shows, what only the notes page says, figures, simulations) with its speaker note
    python3 tools/speaker_notes.py check [site/lectures/ch04 ...]
        every teaching slide has a note in the house form; Python and Practice slides may have a short one or none

The form is one line of HTML in <div class="speaker">, with <b>, <i> and plain characters only (no LaTeX: write η, x², ŷ):
<b>Say:</b> ... <b>Do:</b> ... <b>Ask:</b> ... (expected answer) <b>Watch for:</b> ... <b>Next:</b> ...
Say and Next are always there (the last slide of a section has no Next); the others where the slide calls for them.
"""
import glob, html, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = ['Say', 'Do', 'Ask', 'Watch for', 'Next']
LOW, HIGH = 55, 170
TAG = r'</?[a-zA-Z][^>]*>'   # a "<" in a formula is not a tag
BANNED = re.compile(r'\b(semester|midterm|homework|this week|next week|last week|last class|next class|today\'s class)\b|https?:|—', re.I)


def units(path):
    return re.split(r'(?=<section class="unit)', open(path, encoding='utf-8').read())[1:]


def text(h):
    def fig(m):   # a figure: its label, and the words written in it
        lab = re.search(r'aria-label="([^"]*)"', m[0])
        words = [w for w in (re.sub(r'\s+', ' ', re.sub(TAG, ' ', x)).strip() for x in re.findall(r'<text.*?</text>|<foreignObject.*?</foreignObject>', m[0], re.S)) if w]
        return f"\n[figure: {lab[1] if lab else ''} | words in it: {' / '.join(words)}]\n" if lab or words else ' '
    h = re.sub(r'<!--.*?-->', ' ', h, flags=re.S)
    h = re.sub(r'<svg(?:(?!<svg|</svg>).)*</svg>', lambda m: '' if 'licon' in m[0][:60] or 'class="ic"' in m[0][:60] else fig(m), h, flags=re.S)
    h = re.sub(r'<svg.*?</svg>', fig, h, flags=re.S)
    h = re.sub(r'data-why="([^"]*)"[^>]*>', r'> [explanation after answering: \1] ', h)
    h = re.sub(r'<div[^>]*data-widget="([^"]*)"[^>]*data-title="([^"]*)"[^>]*>', r' [simulation \1: \2] ', h)
    h = re.sub(r'<img[^>]*alt="([^"]*)"[^>]*>', r' [image: \1] ', h)
    h = re.sub(r'</(p|li|h2|h3|div|tr|figcaption)>', '\n', h)
    return re.sub(r'\s*\n\s*', '\n', re.sub(r'[ \t]+', ' ', html.unescape(re.sub(TAG, ' ', h)))).strip()


def kind(u):
    cls = re.match(r'<section class="([^"]*)"', u)[1].split()
    return 'py' if 'py' in cls else 'practice' if 'practice' in cls else 'head' if 'section-head' in cls else 'teach'


def attr(u, k):
    m = re.match(r'<section[^>]*\bdata-' + k + r'="([^"]*)"', u)
    return m[1] if m else '?'


def note(u):
    m = re.search(r'<div class="speaker">(.*?)</div>', u, re.S)
    return m[1].strip() if m else None


def show(path, only):
    for u in units(path):
        uid = attr(u, 'id')
        if only and uid not in only: continue
        n, k = note(u), kind(u)
        body = re.sub(r'<div class="speaker">.*?</div>', '', u, flags=re.S)
        body = re.sub(r'<script.*?</script>', ' [code] ', body, flags=re.S)
        extra = re.findall(r'<(?:p|div|figure|ul|ol)[^>]*class="[^"]*notes-only[^"]*".*?</(?:p|figure|ul|ol|div)>', body, re.S)
        for x in extra: body = body.replace(x, ' ')
        print(f"\n===== {uid} | {attr(u, 'title')} | {k}\n-- ON THE SLIDE\n{text(body)}")
        if k in ('teach', 'head') and extra: print('-- ONLY IN THE NOTES PAGE\n' + '\n'.join(text(x) for x in extra))
        print('-- SPEAKER NOTE NOW\n' + (n or '(none)'))


def check(paths):
    files = sorted(f for p in paths for f in (glob.glob(os.path.join(p, '*.html')) if os.path.isdir(p) else [p]))
    bad, done, words = 0, 0, 0
    def say(f, uid, what):
        nonlocal bad; bad += 1; print(f'{os.path.relpath(f, ROOT)} {uid}: {what}')
    for f in files:
        if os.path.basename(f).startswith('_'): continue
        us = units(f); last = [i for i, u in enumerate(us) if kind(u) in ('teach', 'head')][-1]
        for i, u in enumerate(us):
            uid, n, k = attr(u, 'id'), note(u), kind(u)
            if len(re.findall(r'class="speaker"', u)) > 1: say(f, uid, 'has two notes')
            if n is None:
                if k in ('teach', 'head'): say(f, uid, 'has no speaker note')
                continue
            tags = set(re.findall(r'</?([a-zA-Z0-9]+)', n)) - {'b', 'i'}
            if tags: say(f, uid, f'uses the tags {sorted(tags)}')
            if '\\(' in n or '$$' in n: say(f, uid, 'has LaTeX: write the symbols')
            if '\n' in n: say(f, uid, 'is not on one line')
            if BANNED.search(n): say(f, uid, f'says "{BANNED.search(n)[0]}"')
            if k in ('py', 'practice'): continue
            done += 1
            w = len(re.sub(r'<[^>]+>', ' ', n).split()); words += w
            if not LOW <= w <= HIGH: say(f, uid, f'has {w} words, not {LOW} to {HIGH}')
            labs = re.findall(r'<b>([^<]*):</b>', n)
            if [x for x in labs if x not in LABELS]: say(f, uid, f'has unknown labels {[x for x in labs if x not in LABELS]}')
            if not n.startswith('<b>Say:</b>'): say(f, uid, 'does not start with Say')
            if i != last and 'Next' not in labs: say(f, uid, 'has no Next')
            if labs != sorted(labs, key=lambda x: LABELS.index(x) if x in LABELS else 9): say(f, uid, 'has its labels out of order')
    print(f'{len(files)} files, {done} notes on teaching slides, {words // max(done, 1)} words on average, {bad} to fix')
    sys.exit(bool(bad))


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'show': show(sys.argv[2], sys.argv[3:])
    elif len(sys.argv) > 1 and sys.argv[1] == 'check': check(sys.argv[2:] or sorted(glob.glob(ROOT + '/site/lectures/ch*')))
    else: print(__doc__)
