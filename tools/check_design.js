/* Checks every color that can be picked on the Design page (site/js/design.js): text must stay readable on it, light and dark.
     node tools/check_design.js
   Small text needs a contrast of 4.5:1 on plain backgrounds and plaid bands, and 3:1 where a one-pixel line passes behind a letter. */
const D = require('../site/js/design.js');
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const lum = c => { const v = c.map(x => x / 255).map(x => (x <= .03928 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4)); return .2126 * v[0] + .7152 * v[1] + .0722 * v[2]; };
const cr = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + .05) / (y + .05); };
const over = (c, a, b) => c.map((x, i) => x * a + b[i] * (1 - a));
let bad = 0, n = 0; const low = {};
const need = (what, a, b, min) => { const r = cr(a, b); n++; const g = what.split(' | ')[0]; if (!(low[g] <= r)) low[g] = r; if (r < min) { bad++; if (bad < 40) console.log(`FAIL ${r.toFixed(2)} < ${min}  ${what}`); } };
const W = rgb('#ffffff'), rgba = /rgba\((\d+),(\d+),(\d+),([\d.]+)\)/g;
const TXT = { l: { ink: '#1d1b1b', 'ink-2': '#535050', gray: '#5a5d5d', good: '#2e7d32', warn: '#b45309', maroon: '#500000' }, d: { ink: '#eeeaea', 'ink-2': '#bab3b3', gray: '#a09b9b', good: '#7bd389', warn: '#f3b46a', maroon: '#e2a3a3' } };
for (const k of ['l', 'd']) {
  for (const [id, c] of Object.entries(D.INK)) {
    const v = c[k].map(rgb), ink = k === 'l' ? v[0] : v[1], soft = v[v.length - 1];
    need(`white on the banner or a button | ${id} ${k}`, W, v[0], id === 'orange' ? 4.5 : 7);   // any darker and orange is brown
    if (k === 'l') need(`white on a button under the mouse | ${id}`, W, v[1], 4.5);
    need(`heading color on its soft fill | ${id} ${k}`, ink, soft, 4.5);
    for (const [cid, cc] of Object.entries(D.CARD)) need(`heading color on cards | ${id} ${cid} ${k}`, ink, rgb(cc[k]), 4.5);
    // value tiles, tags and picked answers are filled with the soft color; the frames around them are plain, checked as "on cards"
    for (const [t, h] of Object.entries(TXT[k])) if (t !== 'maroon') need(`${t} on the soft fill of a value tile | ${id} ${k}`, rgb(h), soft, t === 'warn' || t === 'good' ? 3.9 : 4.5);
    for (const [cid, cc] of Object.entries(D.CARD)) if (cc.sunk) need(`heading color on a word bank | ${id} ${cid} ${k}`, ink, rgb(cc.sunk[k === 'l' ? 0 : 1]), 4.5);
  }
  for (const [cid, cc] of Object.entries(D.CARD)) if (cc.sunk) for (const t of ['ink', 'ink-2', 'gray']) need(`${t} on a word bank or the line numbers | ${cid} ${k}`, rgb(TXT[k][t]), rgb(cc.sunk[k === 'l' ? 0 : 1]), 4.5);
  for (const [cid, cc] of Object.entries(D.CARD)) for (const [t, h] of Object.entries(TXT[k])) need(`${t} on cards | ${cid} ${k}`, rgb(h), rgb(cc[k]), 4.5);
  for (const [pid, p] of Object.entries(D.PAGE)) for (const [t, h] of Object.entries(TXT[k])) p[k].forEach((b, i) => need(`${t} on ${i ? 'the sunken' : 'the'} page | ${pid} ${k}`, rgb(h), rgb(b), t === 'warn' || t === 'good' ? 3.9 : 4.5));
  for (const accent of Object.keys(D.INK)) for (const page of Object.keys(D.PAGE)) for (const card of Object.keys(D.CARD)) for (const paper of Object.keys(D.PAPER)) for (const lines of ['faint', '', 'strong']) {
    if (paper === 'none') continue;
    const s = { ...D.STD, accent, page, card, paper, lines }, im = D.paper(s, k).image;
    const cols = [...im.matchAll(rgba)].map(m => [[+m[1], +m[2], +m[3]], +m[4]]), half = cols.slice(0, cols.length / 2);
    const top = half.concat(cols).reduce((m, c) => (c[1] > m[1] ? c : m)), band = half.length ? half[0] : top;
    const texts = { ...TXT[k], accent: D.INK[accent][k][k === 'l' ? 0 : 1] };
    for (const base of [D.PAGE[page][k][0], D.CARD[card][k]]) for (const [t, h] of Object.entries(texts)) {
      if (t === 'good' || t === 'warn') continue;
      const name = `${accent} ${page} ${card} ${paper} ${lines || 'normal'} ${k}`;
      if (paper === 'plaid') need(`${t} where two plaid bands cross | ${name}`, rgb(h), over(band[0], band[1], over(band[0], band[1], rgb(base))), 4.5);
      need(`${t} on a line of the paper | ${name}`, rgb(h), over(top[0], top[1], rgb(base)), 3);
    }
  }
}
// what is saved comes back the same, and nonsense gives the standard look
for (const [name, t] of D.READY) if (D.text(D.parse(t)).split(' ').sort().join(' ') !== t.replace('page-cream ', '').split(' ').sort().join(' ')) { bad++; console.log('FAIL ready-made design is not in the lists:', name); }
for (const t of ['paper-none', 'banner-navy', 'paper-grid', 'paper-grid faint', 'paper-grid strong noslides', 'paper-grid nonotes', 'paper-dots faint nonotes noslides nolabs', D.HOME]) if (D.text(D.parse(t)) !== t) { bad++; console.log('FAIL saved lines do not come back:', t); }
for (const t of ['', 'paper-eng', 'paper-grid slides', ...D.READY.map(r => r[1])]) for (const at of ['notes', 'slides', 'labs']) if (!D.parse(t)[at]) { bad++; console.log(`FAIL the lines must be in the ${at} unless turned off:`, t); }
for (const t of ['', null, D.HOME]) if (D.text(D.parse(t)) !== D.HOME) { bad++; console.log('FAIL nothing saved must give the standard design'); }
if (D.css(D.parse('paper-none')) !== '' || D.text(D.parse('page-<b> paper-x constructor-name __proto__-a')) !== 'paper-none') { bad++; console.log('FAIL the plain look must add no rules'); }
Object.entries(low).sort((a, b) => a[1] - b[1]).slice(0, 14).forEach(([g, r]) => console.log(r.toFixed(2).padStart(6), ' lowest:', g));
console.log(bad ? `${bad} of ${n} checks failed` : `All ${n} checks passed`);
process.exit(bad ? 1 : 0);
