#!/usr/bin/env python3
"""Check the reading times and the core list in site/js/course-plan.js (minutes, core) against the section files.

    python3 tools/reading_times.py          check: every ready section has a time, and it still fits the text
    python3 tools/reading_times.py --print  print the `minutes` lines to put in the plan

A time is an estimate for the teaching part of the notes, rounded to 5 minutes: 200 words a minute, 20 seconds a
figure, 2 minutes a simulation, 1 minute a prediction or poll. Practice, Python and references are left out.
A time in the plan may differ from the estimate by up to 5 minutes before the check fails.
"""
import json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHORT = {'predict', 'poll'}


def words(h):
    h = re.sub(r'<div class="speaker">.*?</div>|<script.*?</script>|<style.*?</style>|<svg.*?</svg>|<!--.*?-->', ' ', h, flags=re.S)
    h = re.sub(r'\\\(.*?\\\)|\$\$.*?\$\$', ' x ', h, flags=re.S)
    return len(re.sub(r'<[^>]+>', ' ', h).split())


def minutes(path):
    text = open(path, encoding='utf-8').read()
    units = re.split(r'(?=<section class="unit)', text)[1:]
    m = 0.0
    for u in units:
        cls = re.match(r'<section class="([^"]*)"', u)[1].split()
        if 'py' in cls or 'practice' in cls: continue
        m += words(u) / 200 + len(re.findall(r'<svg class="fig|<img ', u)) / 3
        for w in re.findall(r'data-widget="([^"]+)"', u):
            m += 0 if w == 'logos' else 1 if w in SHORT else 2
    return max(5, 5 * round(m / 5))


def main():
    plan = json.loads(subprocess.check_output(['node', '-e', 'global.window={};require(process.argv[1]);console.log(JSON.stringify(window.COURSE_PLAN))', ROOT + '/site/js/course-plan.js']))
    est, tagged, bad = {}, [], []
    for c in plan['chapters']:
        for i, s in enumerate(c.get('sections') or [], 1):
            if f"{c['n']}.{i}" not in plan['ready']: continue
            est[s['slug']] = (c['n'], minutes(f"{ROOT}/site/lectures/ch{c['n']:02d}/{i:02d}-{s['slug']}.html"))
            if not (c.get('review') or c.get('selfStudy')): tagged.append(s['slug'])
    if '--print' in sys.argv:
        for n in dict.fromkeys(n for n, _ in est.values()):
            print('    ' + ', '.join(f"'{k}': {m}" for k, (c, m) in est.items() if c == n) + ',')
        return
    have, core = plan.get('minutes', {}), plan.get('core', [])
    for k, (n, m) in est.items():
        if k not in have: bad.append(f'{k}: no time in the plan (about {m})')
        elif abs(have[k] - m) > 5: bad.append(f'{k}: the plan says {have[k]} minutes, the text is about {m}')
    bad += [f'{k}: has a time but is not a ready section' for k in have if k not in est]
    bad += [f'{k}: core, but not a ready section outside the self-study chapters' for k in core if k not in tagged]
    bad += [f'{k}: listed twice as core' for k in set(core) if core.count(k) > 1]
    print('\n'.join(bad) or f"{len(est)} reading times fit. Core: {len(core)} of {len(tagged)} tagged sections, about {sum(have[k] for k in core) / 60:.0f} hours of {sum(have.values()) / 60:.0f}.")
    sys.exit(bool(bad))


if __name__ == '__main__': main()
