// Run node tools/check_readme.js from the repository root. A broken course
// fragment can still return HTTP 200, with the wrong page or slide open.
const fs = require('node:fs');
const path = require('node:path');
const root = path.join(__dirname, '..');
const read = file => fs.readFileSync(path.join(root, file), 'utf8');
global.window = {};
require('../site/js/course-plan.js');
require('../site/js/play/catalog.js');
const plan = window.COURSE_PLAN;
const labs = new Set(window.PG_CATALOG.filter(l => l.ready).map(l => l.slug));
const unlinked = new Set(window.PG_CATALOG.filter(l => l.ready && !l.home).map(l => l.slug));
const home = 'https://sabit-ekin.github.io/ml-to-genai/';
const views = new Set(Array.from(read('site/index.html').matchAll(/id="v-([\w-]+)"/g), m => m[1]));
views.add('welcome'); // The World of neurons overlay is created by welcome.js.
const pad = n => String(n).padStart(2, '0');
const errors = [];

function checkRoute(hash) {
  const lab = /^#play-([\w-]+)(?:\?.*)?$/.exec(hash);
  if (lab) {
    if (!labs.has(lab[1])) return 'unknown or unavailable lab';
    unlinked.delete(lab[1]);
    return;
  }
  const lecture = /^#lecture-(\d+)(?:-(\d+))?(?:-slides)?(?:\/([\w.-]+))?$/.exec(hash);
  if (!lecture) {
    if (!views.has(hash.slice(1))) return 'unknown page';
    return;
  }
  const [, chapter, section, unit] = lecture;
  const ch = plan.chapters.find(c => c.n === Number(chapter));
  const n = Number(section || 1);
  const s = ch?.sections?.[n - 1];
  if (!s || !plan.ready.includes(chapter + '.' + n)) return 'unpublished chapter or section';
  const file = 'site/lectures/ch' + pad(chapter) + '/' + pad(n) + '-' + s.slug + '.html';
  if (!fs.existsSync(path.join(root, file))) return 'missing ' + file;
  if (unit) {
    const ids = Array.from(read(file).matchAll(/<section\b[^>]*\bdata-id="([^"]+)"/g), m => m[1]);
    if (!ids.includes(unit)) return 'missing slide or unit in ' + file;
  }
}

// The README uses Markdown links and HTML tags for clickable screenshots.
const targets = new Set();
for (const [i, line] of read('README.md').split('\n').entries()) {
  for (const m of line.matchAll(/(?:href|src)="([^"]+)"|\]\(([^)]+)\)/g)) {
    const url = m[1] || m[2];
    if (/^(?:[a-z]+:|#)/i.test(url) && !url.startsWith(home)) continue;
    if (targets.has(url)) continue;
    targets.add(url);
    let error;
    if (url.startsWith(home + '#')) {
      error = checkRoute(url.slice(home.length));
    } else {
      const file = url.startsWith(home) ? 'site/' + (url.slice(home.length) || 'index.html') : url;
      if (!fs.existsSync(path.join(root, file.split('#')[0]))) error = 'missing file or directory';
    }
    if (error) errors.push('README.md:' + (i + 1) + ' ' + url + ' — ' + error);
  }
}
for (const slug of unlinked) errors.push('README.md has no link to #play-' + slug);
if (errors.length) {
  console.error(errors.join('\n'));
  process.exitCode = 1;
} else {
  console.log(targets.size + ' distinct README targets checked. All gallery labs are linked.');
}
