/* Finds units, glossary terms and labs for the search box (js/app.js, runSearch). Pure functions, tested by tools/test_search.js.
   A question works as well as a word: small words are left out, words match by their stem ("biased" finds "bias"), and a unit
   that holds the rare words of the question ranks above one that holds the common ones. A short word matches whole words only,
   so "AI" is not found in "chain" and "lab" not in "label". */
(function () {
  'use strict';
  const STOP = new Set(('a an and are as at be been but by can could did do does for from had has have how i if in is it its me my of on or our '
    + 'should so than that the their them then there these they this those to us was we were what when where which who why will with would you your about').split(' '));
  const GREEK = { alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', varepsilon: 'ε', eta: 'η', theta: 'θ', lambda: 'λ', mu: 'μ', nu: 'ν', pi: 'π', rho: 'ρ', sigma: 'σ', tau: 'τ', phi: 'φ', varphi: 'φ', omega: 'ω', nabla: '∇', partial: '∂', Delta: 'Δ', Sigma: 'Σ', Omega: 'Ω', Phi: 'Φ', Theta: 'Θ', sum: '∑', prod: '∏', infty: '∞', cdot: '·', times: '×', approx: '≈', le: '≤', leq: '≤', ge: '≥', geq: '≥', ne: '≠', neq: '≠', to: '→', rightarrow: '→', in: '∈', pm: '±', ll: '≪', gg: '≫', mid: '|', ldots: '…', dots: '…', cdots: '…', log: 'log', ln: 'ln', exp: 'exp', max: 'max', min: 'min', arg: 'arg', argmax: 'argmax', argmin: 'argmin', softmax: 'softmax', tanh: 'tanh', Pr: 'Pr', det: 'det' };
  // Math as plain text for the index and the snippets: \(\hat{y} = \mathbf{w}^\top x\) becomes "y = w⊤ x"
  const plain = s => String(s).replace(/\\class\{[^}]*\}\{([^}]*)\}/g, '$1')
    .replace(/\\\(|\\\)|\$\$/g, ' ').replace(/\\top\b/g, '⊤').replace(/\\d?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}/g, '$1/$2').replace(/\\sqrt\s*\{([^{}]*)\}/g, '√($1)')
    .replace(/\\(?:begin|end)\{[^}]*\}|\\\\/g, ' ').replace(/\\([A-Za-z]+)/g, (m, c) => GREEK[c] || '').replace(/\\[,;:!| ]/g, ' ').replace(/[{}]/g, '').replace(/[_^](?=\S)/g, '')
    .replace(/&(?=\s)/g, ' ').replace(/\s+/g, ' ').trim();
  const stem = w => {
    if (w.length > 4 && w.endsWith('ies')) w = w.slice(0, -3) + 'y';
    else if (/(?:s|x|z|ch|sh)es$/.test(w) && w.length > 4) w = w.slice(0, -2);
    else if (w.length > 3 && w.endsWith('s') && !/(?:as|is|us|ss)$/.test(w)) w = w.slice(0, -1);
    for (const e of ['ing', 'ed']) if (w.endsWith(e) && !w.endsWith('eed')) {
      const r = w.slice(0, -e.length);
      if (r.length > 2 && /[aeiouy]/.test(r)) { w = /([bdgmnprt])\1$/.test(r) ? r.slice(0, -1) : r; break; }
    }
    return w.length > 3 && w.endsWith('e') ? w.slice(0, -1) : w;
  };
  const split = s => String(s).toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];

  const FACTOR = { py: 0.35, practice: 0.3 };      // explanations before exercises and questions
  // docs: [{ title, text, sec (words of its section's title), kind, exact (a glossary term) , ... }]; each gets its word counts once
  function prepare(docs) {
    const df = new Map();
    docs.forEach(d => {
      const tf = new Map(), T = split(d.title), all = split(d.text);
      all.forEach(w => tf.set(stem(w), (tf.get(stem(w)) || 0) + 1));
      d._t = new Set(T.map(stem)); d._s = new Set(split(d.sec || '').map(stem)); d._tf = tf; d._n = all.length;
      d._low = ' ' + T.join(' ') + ' '; d._flat = ' ' + all.join(' ') + ' ';
      new Set([...tf.keys(), ...d._t]).forEach(w => df.set(w, (df.get(w) || 0) + 1));
    });
    return { docs, df, vocab: [...df.keys()] };
  }
  function find(ix, q, max) {
    let raw = split(q), words = raw.filter(w => !STOP.has(w));
    if (!words.length) words = raw;
    if (!words.length) return { hits: [], stems: [] };
    const last = raw[raw.length - 1], N = ix.docs.length;
    const terms = [...new Set(words)].map(w => {
      const s = stem(w);
      // still typing, or a longer form of the word: words that begin with it count for less (hardly at all for a short one)
      const pre = w.length >= 4 ? 0.45 : w === last && w.length > 1 ? 0.12 : 0;
      const alike = pre ? ix.vocab.filter(v => v !== s && v.startsWith(w.length >= 4 ? s : w)).slice(0, 60) : [];
      return { w, s, pre, alike, idf: Math.log(1 + N / (1 + (ix.df.get(s) || 0) || 1)) };
    });
    const total = terms.reduce((a, t) => a + t.idf, 0), phrase = ' ' + raw.join(' ') + ' ';
    const hits = [];
    ix.docs.forEach(d => {
      let score = 0, got = 0;
      const norm = 1 / (0.6 + 0.4 * Math.sqrt(d._n / 150));
      terms.forEach(t => {
        const one = (s, k) => (d._t.has(s) ? 5 : 0) * k + (d._s.has(s) ? 1.6 : 0) * k + Math.min(3, Math.log2(1 + (d._tf.get(s) || 0))) * norm * k;
        let v = one(t.s, 1);
        if (t.alike.length) { let b = 0; for (const a of t.alike) b = Math.max(b, one(a, t.pre)); v = Math.max(v, b); }
        if (v > 0) { got += t.idf; score += v * t.idf; }
      });
      if (!got) return;
      const cover = got / total;
      if (d._low.includes(phrase)) score += 6 * total / terms.length;                 // the title holds the words as typed
      if (d._low === phrase) score += 6 * total / terms.length;
      if (terms.length > 1 && d._flat.includes(phrase)) score += 2 * total / terms.length;
      score *= cover * cover * (FACTOR[d.kind] || 1) * (d.weight || 1);
      hits.push({ d, score, cover });
    });
    hits.sort((a, b) => b.score - a.score);
    const top = hits.length ? hits[0].cover : 0;
    const list = hits.filter(h => h.cover >= Math.min(top, 0.99) * 0.5 && h.score > hits[0].score * 0.03).slice(0, max || 25);
    return { hits: list.map(h => h.d), stems: terms };
  }
  // Is this word of a text one of those searched for? (for the yellow marks and the snippet)
  const isHit = (terms, w) => { const s = stem(w.toLowerCase()); return terms.some(t => t.s === s || (t.pre && s.startsWith(t.w.length >= 4 ? t.s : t.w))); };
  // The piece of text to show: around the place where most of the words meet
  function snippet(terms, text) {
    const at = []; for (const m of text.matchAll(/[\p{L}\p{N}]+/gu)) if (isHit(terms, m[0])) at.push([m.index, stem(m[0].toLowerCase())]);
    let best = 0, n = -1;
    at.forEach(([p], i) => { const c = new Set(); for (let j = i; j < at.length && at[j][0] < p + 120; j++) c.add(at[j][1]); if (c.size > n) { n = c.size; best = p; } });
    let from = Math.max(0, best - 40); if (from) from = text.indexOf(' ', from) + 1;
    let to = Math.min(text.length, best + 120); if (to < text.length) to = text.lastIndexOf(' ', to);
    return (from ? '…' : '') + text.slice(from, to) + (to < text.length ? '…' : '');
  }
  const api = { plain, prepare, find, isHit, snippet, stem };
  if (typeof module !== 'undefined') module.exports = api; else window.SiteSearch = api;
})();
