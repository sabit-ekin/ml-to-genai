// Check the labs named in the course plan (site/js/course-plan.js, labs) against the Playgrounds catalog:
// every one exists, is open and has the catalog's title, and every open lab is linked from at least one chapter.
// Also the related labs (next in the catalog): every open lab names two or three open ones, and some lab links to each.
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
const linked = new Set();
for (const c of window.PG_CATALOG.filter(c => c.ready)) {
  const to = (c.next || []).map(n => n[0].split('?')[0]);
  if (to.length < 2 || to.length > 3) bad.push(`"${c.slug}" has ${to.length} related labs, not two or three`);
  if (new Set(to).size !== to.length || to.includes(c.slug)) bad.push(`"${c.slug}" names itself or the same lab twice in next`);
  (c.next || []).forEach(([s, why], i) => { linked.add(to[i]); if (!(cat[to[i]] || {}).ready) bad.push(`"${c.slug}" links to "${s}", which is not an open lab`); if (!why) bad.push(`"${c.slug}" does not say what "${s}" adds`); });
}
for (const c of window.PG_CATALOG) if (c.ready && !linked.has(c.slug)) bad.push(`no lab names "${c.slug}" as related`);
bad.forEach(b => console.log('  FAIL  ' + b));
console.log(bad.length ? `${bad.length} problem${bad.length === 1 ? '' : 's'}` : `all ${used.size} labs are linked from a chapter and have related labs`);
process.exit(bad.length ? 1 : 0);
