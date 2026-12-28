/* Tests for site/js/search.js:  node tools/test_search.js
   Builds the index from the real section files, as the search box does, and checks that questions in everyday words
   find the section that answers them. A change to the search or to the sections must keep these. */
const fs = require('fs'), path = require('path'), S = require('../site/js/search.js');
global.window = {}; require('../site/js/course-plan.js');
const SITE = path.join(__dirname, '../site/'), docs = [];
const pad = n => String(n).padStart(2, '0');
window.COURSE_PLAN.chapters.forEach(c => (c.sections || []).forEach((s, i) => {
  const file = `${SITE}lectures/ch${pad(c.n)}/${pad(i + 1)}-${s.slug}.html`;
  if (!fs.existsSync(file)) return;
  for (const m of fs.readFileSync(file, 'utf8').matchAll(/<section class="unit([^"]*)"[^>]*data-title="([^"]*)"[^>]*>([\s\S]*?)<\/section>/g)) {
    const h = /<h[23][^>]*>([\s\S]*?)<\/h[23]>/.exec(m[3]);
    const text = m[3].replace(/<(script|svg)[\s\S]*?<\/\1>/g, ' ').replace(/<[^>]+>/g, ' ').replace(/&amp;/g, '&').replace(/&[a-z]+;/g, ' ');
    docs.push({ title: (h ? h[1].replace(/<[^>]+>/g, '') : '') + ' ' + m[2], text: S.plain(text), sec: s.title, pid: c.n + '.' + (i + 1), kind: /\bpy\b/.test(m[1]) ? 'py' : /practice/.test(m[1]) ? 'practice' : '' });
  }
}));
const slug = p => { const [n, m] = p.split('.'); return window.COURSE_PLAN.chapters.find(c => c.n === +n).sections[m - 1].slug; };
const ix = S.prepare(docs);
// what is typed -> the section (by its slug) that must be among the first five results
const WANT = [
  ['is AI biased', 'responsible-ai'], ['will AI take my job', 'responsible-ai'], ['hallucination', 'responsible-ai'],
  ['how do I write a prompt', 'prompting'], ['can I use copyrighted data', 'ai-policy-law'], ['softmax', 'activations'],
  ['what is overfitting', 'generalization'], ['momentum', 'optimizers'], ['k-means', 'kmeans'], ['confusion matrix', 'classification-metrics'],
  ['positional encoding', 'positional-encoding'], ['attention', 'self-attention'], ['temperature', 'decoding'], ['chain rule', 'calculus'],
  ['retrieval augmented generation', 'rag'], ['vanishing gradients', 'vanishing-gradients'], ['federated learning', 'private-learning']
];
let bad = 0;
const ok = (what, yes) => { if (!yes) { bad++; console.log('FAIL', what); } };
WANT.forEach(([q, want]) => { const top = S.find(ix, q, 5).hits.map(h => slug(h.pid)); ok(`"${q}" should find ${want}, found ${top.join(', ')}`, top.includes(want)); });
[['biased', 'bias'], ['networks', 'network'], ['training', 'train'], ['classes', 'class'], ['studies', 'study']].forEach(([a, b]) => ok(`${a} and ${b} have one stem`, S.stem(a) === S.stem(b)));
ok('"AI" is not found in "chain"', !S.isHit(S.find(ix, 'ai', 1).stems, 'chain'));
ok('no answer for nonsense', S.find(ix, 'zzqx', 5).hits.length === 0);
ok('math becomes plain text', !/[\\{}$]/.test(S.plain('\\(\\hat{y} = \\mathbf{w}^\\top x\\)')));
console.log(bad ? `${bad} failed` : `${WANT.length} searches and the word rules pass (${docs.length} units).`);
process.exit(bad ? 1 : 0);
