// Check the labs named in the course plan (site/js/course-plan.js, labs) against the Playgrounds catalog:
// every one exists, is open and has the catalog's title, and every open lab is linked from at least one chapter.
//   node tools/check_plan_labs.js
const path = require('path');
global.window = {};
const js = path.join(__dirname, '..', 'site', 'js');
require(path.join(js, 'course-plan.js'));
require(path.join(js, 'play', 'catalog.js'));
const cat = Object.fromEntries(window.PG_CATALOG.map(c => [c.slug, c])), used = new Set(), bad = [];
for (const c of window.COURSE_PLAN.chapters) for (const [slug, title] of Object.entries(c.labs || {})) {
  used.add(slug);
  if (!cat[slug]) bad.push(`chapter ${c.n}: no lab "${slug}" in the catalog`);
  else if (!cat[slug].ready) bad.push(`chapter ${c.n}: the lab "${slug}" is not open yet`);
  else if (cat[slug].title !== title) bad.push(`chapter ${c.n}: "${slug}" is called "${title}" here and "${cat[slug].title}" in the catalog`);
}
for (const c of window.PG_CATALOG) if (c.ready && !used.has(c.slug)) bad.push(`the lab "${c.slug}" is in no chapter's labs`);
bad.forEach(b => console.log('  FAIL  ' + b));
console.log(bad.length ? `${bad.length} problem${bad.length === 1 ? '' : 's'}` : `all ${used.size} labs are linked from a chapter`);
process.exit(bad.length ? 1 : 0);
