/* Playgrounds · Neural network designer: the lab's rules and arithmetic (pure, no DOM). In node: require this file
   (it loads designernet-algo.js, the small trainer). In the browser: window.PGA.designer.

   Everything the lab shows is read from these tables, so the tests can check all of it:
     QUESTIONS, visible(q, a), resolve(a)   the questions; which ones matter; "I don't know" replaced by its assumption
     RULES, PARTS, propose(a)               the advice as data: { id, part, from, when, set, value, why, alt, notes, sort }
     LAYERS, compute(a, d)                  shape, weights, multiply-adds and outputs of every layer, with the formula
     LINTS, check(a, d)                     mistakes, each with a repair
     toTorch(a, d)                          the same design as PyTorch code (tools/check_designer_torch.py runs it)
     toLink(a, d), fromLink(o)              settings as link parameters
     SCENARIOS, scenarioSet(s, i)           ready-made problems

   A design d: { layers: [{ t, ... }], act, nm, do, ou, lo, ini, op, lr, bl, sd, bs, wd, cw, aug, es, me, sp, ep }.
   act, nm and do hold for every hidden layer that has them. The output layer is not in the list: its size follows
   from the question and from the output function.

   Conventions (also in "What is simplified"):
     weights       counted as PyTorch counts parameters: weights and biases, batch normalization's two per channel,
                   two bias vectors in a GRU or LSTM. Running averages are not weights.
     multiply-adds one per weight use for one example. Additions of a bias, activations, pooling and normalization are not counted.
     memory        4 bytes per number (32-bit floats), 1 byte after 8-bit quantization. */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = node ? factory(require('./designernet-algo.js')) : factory(root.PGA && root.PGA.designernet);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).designer = A;
})(typeof window !== 'undefined' ? window : globalThis, function (NET) {
  'use strict';
  const prod = v => v.reduce((a, b) => a * b, 1);
  const num = n => Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  const tnum = n => Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, '{,}');
  const human = n => (n < 1e4 ? num(n) : n < 1e6 ? (n / 1e3).toFixed(n < 1e5 ? 1 : 0) + ' thousand' : n < 1e9 ? (n / 1e6).toFixed(n < 1e8 ? 1 : 0) + ' million' : (n / 1e9).toFixed(1) + ' billion');
  const bytes = b => (b < 1000 ? Math.round(b) + ' B' : b < 1e6 ? (b / 1e3).toFixed(b < 1e4 ? 1 : 0) + ' KB' : b < 1e9 ? (b / 1e6).toFixed(b < 1e7 ? 1 : 0) + ' MB' : (b / 1e9).toFixed(1) + ' GB');
  const clone = d => Object.assign({}, d, { layers: d.layers.map(l => Object.assign({}, l)) });

  /* ================= the questions ================= */
  const CHIP = 'chip';
  const GOALS = {
    table: ['number', 'two', 'many', 'multi'], image: ['many', 'two', 'multi', 'number', 'gen'],
    text: ['two', 'many', 'multi', 'seq', 'gen'], series: ['number', 'seq', 'two', 'many'], graph: ['two', 'number', 'many']
  };
  const GOAL_TEXT = {
    number: ['A number', 'a price, a dose'], two: ['One of two classes', 'yes or no'], many: ['One of many classes', 'exactly one is right'],
    multi: ['Several labels at once', 'any number can be right'], seq: ['A sequence', 'a translation, the next 12 values'], gen: ['A new sample', 'a new picture or text']
  };
  const HORIZON = 12;    // steps ahead when a time series asks for a sequence
  const QUESTIONS = [
    { id: 'kind', group: 0, q: 'What does one example look like?', opts: [['table', 'A table row'], ['image', 'A picture'], ['text', 'A text'], ['series', 'A time series'], ['graph', 'A graph']] },
    { id: 'n', group: 0, q: 'How many examples do you have?', opts: [['100', '100'], ['300', '300'], ['1000', '1,000'], ['3000', '3,000'], ['10000', '10,000'], ['100000', '100,000'], ['1000000', '1 million']] },
    { id: 'd', group: 0, slot: 'size', q: 'How many input columns?', show: a => a.kind === 'table', opts: [['4', '4'], ['8', '8'], ['13', '13'], ['30', '30'], ['100', '100'], ['300', '300']] },
    { id: 'px', group: 0, slot: 'size', q: 'How large is a picture?', show: a => a.kind === 'image', opts: [['8', '8 × 8'], ['28', '28 × 28'], ['64', '64 × 64'], ['224', '224 × 224']] },
    { id: 'len', group: 0, slot: 'size', q: 'How long is a text?', show: a => a.kind === 'text', opts: [['20', '20 words'], ['128', '128'], ['512', '512']] },
    { id: 't', group: 0, slot: 'size', q: 'How many time steps go in?', show: a => a.kind === 'series', opts: [['32', '32'], ['128', '128'], ['1024', '1,024']] },
    { id: 'nodes', group: 0, slot: 'size', q: 'How many nodes has a graph?', show: a => a.kind === 'graph', opts: [['12', 'about 12'], ['30', 'about 30'], ['100', 'about 100']] },
    { id: 'ch', group: 0, slot: 'width', q: 'Gray or color?', show: a => a.kind === 'image', opts: [['1', 'Gray'], ['3', 'Color']] },
    { id: 'c', group: 0, slot: 'width', q: 'How many signals at once?', show: a => a.kind === 'series', opts: [['1', '1'], ['3', '3'], ['12', '12']] },
    { id: 'f', group: 0, slot: 'width', q: 'How many facts per node?', show: a => a.kind === 'graph', opts: [['4', '4'], ['16', '16']] },
    { id: 'mess', group: 0, q: 'What is wrong with the data?', opts: [['clean', 'Not much'], ['noisy', 'Errors, outliers'], ['missing', 'Gaps'], ['dk', 'I don’t know']],
      dk: { as: 'clean', how: 'Look at 50 examples by hand and count the empty cells.' } },
    { id: 'goal', group: 1, q: 'What should the network give back?', opts: Object.keys(GOAL_TEXT).map(g => [g, GOAL_TEXT[g][0]]) },
    { id: 'k', group: 1, q: 'How many classes or labels?', show: a => a.goal === 'many' || a.goal === 'multi', opts: [['3', '3'], ['5', '5'], ['10', '10'], ['100', '100']] },
    { id: 'bal', group: 1, q: 'How common is the rarest class?', show: a => a.goal === 'two' || a.goal === 'many', opts: [['even', 'Like the others'], ['some', 'About 1 in 10'], ['rare', '1 in 50 or less'], ['dk', 'I don’t know']],
      dk: { as: 'even', how: 'Count the examples of each class before you train.' } },
    { id: 'why', group: 1, q: 'Must you explain each decision?', opts: [['no', 'No'], ['yes', 'Yes'], ['dk', 'I don’t know']],
      dk: { as: 'no', how: 'Ask who will act on the answer, and what they need to see.' } },
    { id: 'pre', group: 2, q: 'May you use a pretrained model?', show: a => a.kind === 'image' || a.kind === 'text', opts: [['near', 'Yes, everyday data'], ['far', 'Yes, special data'], ['no', 'No'], ['dk', 'I don’t know']],
      dk: { as: 'near', how: 'Read the license of the model and the rules for your data.' } },
    { id: 'dev', group: 2, q: 'Where will it run?', opts: [['server', 'Server'], ['laptop', 'Laptop'], ['phone', 'Phone'], [CHIP, 'Tiny chip']] },
    { id: 'speed', group: 2, q: 'How fast must an answer come?', opts: [['any', 'No hurry'], ['fast', 'At once']] }
  ];
  const GROUPS = ['Your data', 'The answer you want', 'Your limits'];
  const Q = id => QUESTIONS.find(q => q.id === id);
  // pictures have no gaps, and a graph or picture that is wrong has wrong labels
  const optsOf = (q, a) => (q.id === 'goal' ? GOALS[a.kind].map(g => [g, GOAL_TEXT[g][0]]) : q.id === 'mess' && (a.kind === 'image' || a.kind === 'graph' || a.kind === 'text') ? q.opts.filter(o => o[0] !== 'missing').map(o => (o[0] === 'noisy' ? ['noisy', 'Wrong labels'] : o)) : q.opts);
  const visible = (q, a) => !q.show || q.show(a);
  const START = { kind: 'table', n: '1000', d: '8', px: '28', len: '128', t: '128', nodes: '12', ch: '1', c: '3', f: '4', mess: 'clean', goal: 'number', k: '10', bal: 'even', why: 'no', pre: 'near', dev: 'laptop', speed: 'any' };
  // keep every answer legal: an answer the new kind of data does not offer goes back to the first choice
  function tidy(a) {
    const b = Object.assign({}, START, a);
    for (const q of [Q('kind'), ...QUESTIONS.filter(x => x.id !== 'kind')]) if (!optsOf(q, b).some(o => o[0] === String(b[q.id]))) b[q.id] = optsOf(q, b)[0][0]; else b[q.id] = String(b[q.id]);
    return b;
  }
  const answerText = (id, a) => { const o = optsOf(Q(id), a).find(x => x[0] === a[id]); return o ? o[1] : a[id]; };
  // the answers with "I don't know" replaced by the assumption, and numbers as numbers
  function resolve(a) {
    const r = Object.assign({}, a, { unknown: [] });
    for (const q of QUESTIONS) if (q.dk && a[q.id] === 'dk') { r[q.id] = q.dk.as; if (visible(q, a)) r.unknown.push(q.id); }
    for (const id of ['n', 'd', 'px', 'len', 't', 'nodes', 'ch', 'c', 'f', 'k']) r[id] = +a[id];
    if (r.kind !== 'image' && r.kind !== 'text') r.pre = 'no';
    if (r.goal !== 'two' && r.goal !== 'many') r.bal = 'even';
    r.lm = r.kind === 'text' && (r.goal === 'seq' || r.goal === 'gen');
    r.vae = r.kind === 'image' && r.goal === 'gen';
    r.train = Math.round(0.7 * r.n);
    if (r.lm && r.dev === CHIP) r.len = Math.min(r.len, 64);
    r.vocab = r.n < 3000 || r.dev === CHIP ? 5000 : 20000;          // distinct words kept, the rest become "unknown"
    // a tiny chip gets smaller pictures; a new picture is made at 64 × 64 at most
    r.side = r.kind === 'image' ? Math.min(r.px, r.dev === CHIP || r.vae ? 64 : 224) : 0;
    r.pretrained = r.pre !== 'no' && r.dev !== CHIP && !r.vae && (r.kind === 'text' || r.side >= 64);
    return r;
  }

  /* ================= pretrained networks ================= */
  // weights, multiply-adds and layer outputs of the backbone without its old output layer. Every number here is computed
  // from the library's own model in tools/check_designer_torch.py. macs of a text model depend on the length.
  const BACKBONES = {
    rs: { name: 'MobileNet V3 small', lib: 'torchvision', d: 576, params: 927008, last: 736488, macs: 54896576, acts: 4102696, peak: 451584, src: 'ImageNet photos', lastName: 'the last four blocks' },
    rn: { name: 'ResNet-18', lib: 'torchvision', d: 512, params: 11176512, last: 8393728, macs: 1813561344, acts: 7476736, peak: 1605632, src: 'ImageNet photos', lastName: 'stage 4' },
    rf: { name: 'ResNet-50', lib: 'torchvision', d: 2048, params: 23508032, last: 14964736, macs: 4087136256, acts: 32039424, peak: 1605632, src: 'ImageNet photos', lastName: 'stage 4' },
    db: { name: 'DistilBERT', lib: 'transformers', d: 768, params: 66362880, last: 7087872, blocks: 6, heads: 12, maxLen: 512, src: 'English text', lastName: 'the last block' },
    gp: { name: 'GPT-2 small', lib: 'transformers', d: 768, params: 124439808, last: 7087872, blocks: 12, heads: 12, vocab: 50257, maxLen: 1024, src: 'web text', lastName: 'the last block' }
  };
  const FREEZE = ['everything frozen', 'last part trains', 'everything trains'];

  /* ================= layers ================= */
  // a shape: { k: 'vec' | 'grid' | 'seq' | 'ids' | 'graph', d: [numbers] }; without the batch
  const S = (k, ...d) => ({ k, d });
  const size = sh => prod(sh.d);
  const shapeText = sh => sh.d.map(num).join(' × ');
  const shapeTex = sh => sh.d.map(tnum).join(' \\times ');
  const SHAPE_WORDS = { vec: ['a plain list of numbers', 'features'], grid: ['a stack of maps', 'channels × height × width'], seq: ['a sequence', 'steps × features'], ids: ['a list of word numbers', 'words'], graph: ['a table of nodes', 'nodes × features'] };
  const err = (id, msg) => ({ err: { id, msg } });
  const NAME_ACT = { relu: 'ReLU', leaky: 'Leaky ReLU', gelu: 'GELU', tanh: 'tanh', sigmoid: 'sigmoid', none: 'none' };
  const NAME_NORM = { none: 'none', bn: 'batch normalization', ln: 'layer normalization' };
  const attMacs = (T, d) => 12 * T * d * d + 2 * T * T * d;       // a transformer block with an inner layer of 4d
  const attActs = (T, d, h) => 6 * T * d + h * T * T;
  const encParams = d => 4 * (d * d + d) + (4 * d * d + 4 * d) + (4 * d * d + d) + 4 * d;

  // each calc returns { out, p: trainable weights, frozen, m: multiply-adds, acts: numbers kept for one example, f: [symbols, numbers] } or an error
  const conv2 = (L, sh) => {
    const [C, H, W] = sh.d, p = L.k >> 1, o = v => Math.floor((v + 2 * p - L.k) / L.s) + 1;
    return { C, H, W, p, h: o(H), w: o(W) };
  };
  const needGrid = sh => sh.k !== 'grid' && err('needgrid', `This layer slides over a picture, but it gets ${SHAPE_WORDS[sh.k][0]} (${shapeText(sh)}).`);
  const needSeq = sh => (sh.k === 'ids' ? err('ids', 'This layer needs numbers that mean something. It gets word numbers, which are only names.') : sh.k !== 'seq' && err('needseq', `This layer reads a sequence, but it gets ${SHAPE_WORDS[sh.k][0]} (${shapeText(sh)}).`));
  const LAYERS = {
    fc: { name: 'Dense', color: 'blue', args: { n: [64, 1, 8192] }, act: 1, norm: 1, short: L => `Dense ${num(L.n)}`, notes: '6.2',
      about: 'Every output is a weighted sum of every input, plus a bias.',
      calc(L, sh) {
        if (sh.k === 'ids') return err('ids', 'A dense layer needs numbers that mean something. It gets word numbers, which are only names.');
        if (sh.k === 'grid') return err('needvec', `A dense layer needs a plain list of numbers. It gets a stack of maps (${shapeText(sh)}).`);
        const F = sh.d[sh.d.length - 1], rep = sh.k === 'vec' ? 1 : sh.d[0];
        return { out: S(sh.k, ...(sh.k === 'vec' ? [] : [rep]), L.n), p: (F + 1) * L.n, m: rep * F * L.n, f: ['(n_{\\text{in}} + 1)\\, n_{\\text{out}}', `(${tnum(F)} + 1) \\cdot ${tnum(L.n)}`] };
      } },
    conv: { name: 'Convolution', color: 'teal', args: { n: [16, 1, 1024], k: [3, 1, 7], s: [1, 1, 4] }, act: 1, norm: 1, short: L => `Conv ${L.n}`, sub: L => `${L.k} × ${L.k}${L.s > 1 ? ', step ' + L.s : ''}`, notes: '9.1',
      about: 'A small filter slides over the picture. It looks for the same pattern everywhere.',
      calc(L, sh) {
        const bad = needGrid(sh); if (bad) return bad;
        const g = conv2(L, sh); if (g.h < 1 || g.w < 1) return err('small', 'The picture has become smaller than the filter.');
        return { out: S('grid', L.n, g.h, g.w), p: (L.k * L.k * g.C + 1) * L.n, m: L.k * L.k * g.C * L.n * g.h * g.w, f: ['(k^2\\, C_{\\text{in}} + 1)\\, C_{\\text{out}}', `(${L.k}^2 \\cdot ${tnum(g.C)} + 1) \\cdot ${tnum(L.n)}`] };
      } },
    sep: { name: 'Depthwise separable convolution', color: 'teal', args: { n: [32, 1, 1024], k: [3, 1, 7], s: [1, 1, 4] }, act: 1, norm: 1, short: L => `Light conv ${L.n}`, sub: L => `${L.k} × ${L.k}${L.s > 1 ? ', step ' + L.s : ''}`, notes: '9.9',
      about: 'A cheap convolution in two parts: one filter per channel, then a 1 × 1 convolution that mixes the channels.',
      calc(L, sh) {
        const bad = needGrid(sh); if (bad) return bad;
        const g = conv2(L, sh); if (g.h < 1 || g.w < 1) return err('small', 'The picture has become smaller than the filter.');
        return { out: S('grid', L.n, g.h, g.w), p: (L.k * L.k + 1) * g.C + (g.C + 1) * L.n, m: (L.k * L.k * g.C + g.C * L.n) * g.h * g.w, xacts: g.C * g.h * g.w, work: g.C * g.h * g.w + Math.max(size(sh), L.n * g.h * g.w), f: ['(k^2 + 1)\\, C_{\\text{in}} + (C_{\\text{in}} + 1)\\, C_{\\text{out}}', `(${L.k}^2 + 1) \\cdot ${tnum(g.C)} + (${tnum(g.C)} + 1) \\cdot ${tnum(L.n)}`] };
      } },
    res: { name: 'Residual block', color: 'green', args: { n: [32, 1, 1024], s: [1, 1, 4] }, act: 1, short: L => `Residual ${L.n}`, sub: L => `2 × (3 × 3)${L.s > 1 ? ', step ' + L.s : ''}`, notes: '7.4',
      about: 'Two convolutions with batch normalization, plus a shortcut that adds the input to the result. The shortcut keeps gradients alive in deep networks.',
      calc(L, sh) {
        const bad = needGrid(sh); if (bad) return bad;
        const [C, H, W] = sh.d, h = Math.floor((H - 1) / L.s) + 1, w = Math.floor((W - 1) / L.s) + 1, sc = C !== L.n || L.s > 1;
        return { out: S('grid', L.n, h, w), p: 9 * C * L.n + 9 * L.n * L.n + 4 * L.n + (sc ? C * L.n + 2 * L.n : 0), m: (9 * C * L.n + 9 * L.n * L.n + (sc ? C * L.n : 0)) * h * w, xacts: (sc ? 2 : 1) * L.n * h * w,
          f: ['9 C_{\\text{in}} C_{\\text{out}} + 9 C_{\\text{out}}^2 + 4 C_{\\text{out}}' + (sc ? ' + (C_{\\text{in}} + 2)\\, C_{\\text{out}}' : ''), `9 \\cdot ${tnum(C)} \\cdot ${tnum(L.n)} + 9 \\cdot ${tnum(L.n)}^2 + 4 \\cdot ${tnum(L.n)}` + (sc ? ` + ${tnum(C + 2)} \\cdot ${tnum(L.n)}` : '')] };
      } },
    pool: { name: 'Max pooling', color: 'gold', args: { k: [2, 2, 8] }, short: L => 'Max pool', sub: (L, sh) => (sh && sh.k === 'seq' ? `keep 1 of ${L.k}` : `${L.k} × ${L.k}, keep 1`), notes: '9.1',
      about: 'Keeps the largest value of each small patch, so the maps shrink. It has no weights.',
      calc(L, sh, c) {
        if (c.lm) return err('peek', 'Pooling mixes a word with the next ones, and the next word is what the model must guess.');
        if (sh.k === 'seq') { const t = Math.floor(sh.d[0] / L.k); return t < 1 ? err('small', 'The sequence is already shorter than the pooling window.') : { out: S('seq', t, sh.d[1]), p: 0, m: 0 }; }
        const bad = needGrid(sh); if (bad) return bad;
        const h = Math.floor(sh.d[1] / L.k), w = Math.floor(sh.d[2] / L.k);
        return h < 1 || w < 1 ? err('small', `The maps are ${sh.d[1]} × ${sh.d[2]}. There is nothing left to pool.`) : { out: S('grid', sh.d[0], h, w), p: 0, m: 0 };
      } },
    gap: { name: 'Average pooling', color: 'gold', args: {}, short: () => 'Average', sub: (L, sh) => (sh && sh.k === 'graph' ? 'over the nodes' : sh && sh.k === 'seq' ? 'over the steps' : 'over the picture'), notes: '9.1',
      about: 'Averages each feature over all positions, so any size becomes one short list. It has no weights.',
      calc(L, sh) { return sh.k === 'ids' ? err('ids', 'The average of word numbers means nothing. Turn words into vectors first.') : sh.k === 'vec' ? err('needpos', 'There are no positions left to average over.') : { out: S('vec', sh.k === 'grid' ? sh.d[0] : sh.d[1]), p: 0, m: 0 }; } },
    flat: { name: 'Flatten', color: 'slate', args: {}, short: () => 'Flatten', sub: () => 'one long list', notes: '9.1',
      about: 'Writes all numbers in one long list. It has no weights, but the next dense layer pays for the length.',
      calc(L, sh) { return sh.k === 'ids' ? err('ids', 'Word numbers are only names. Turn words into vectors first.') : sh.k === 'vec' ? err('needpos', 'This is already a plain list.') : { out: S('vec', size(sh)), p: 0, m: 0 }; } },
    emb: { name: 'Embedding', color: 'orange', args: { n: [64, 1, 1024] }, short: L => `Embedding ${L.n}`, sub: () => 'word to vector', notes: '11.3',
      about: 'A table with one row of numbers for every word. The network learns the rows.',
      calc(L, sh, c) { return sh.k !== 'ids' ? err('needids', 'An embedding turns word numbers into vectors, and this is no list of words any more.') : { out: S('seq', sh.d[0], L.n), p: c.vocab * L.n, m: 0, f: ['V\\, d', `${tnum(c.vocab)} \\cdot ${tnum(L.n)}`] }; } },
    pos: { name: 'Positions', color: 'orange', args: {}, short: () => 'Positions', sub: () => 'where each word is', notes: '11.4',
      about: 'Adds one learned vector for each position. A transformer block does not know the order without it.',
      calc(L, sh) { const bad = needSeq(sh); return bad || { out: S('seq', ...sh.d), p: sh.d[0] * sh.d[1], m: 0, f: ['T\\, d', `${tnum(sh.d[0])} \\cdot ${tnum(sh.d[1])}`] }; } },
    enc: { name: 'Transformer block', color: 'purple', args: { h: [4, 1, 16] }, short: () => 'Transformer', sub: L => `${L.h} head${L.h > 1 ? 's' : ''}`, notes: '11.5',
      about: 'Self-attention lets every position look at every other one. A small dense network then works on each position.',
      calc(L, sh, c) {
        const bad = needSeq(sh); if (bad) return bad;
        const [T, d] = sh.d; if (d % L.h) return err('heads', `${L.h} heads cannot share ${d} features equally.`);
        return { out: S('seq', T, d), p: encParams(d), m: attMacs(T, d), xacts: attActs(T, d, L.h) - T * d, work: 2 * T * d + L.h * T * T, f: ['12 d^2 + 13 d', `12 \\cdot ${tnum(d)}^2 + 13 \\cdot ${tnum(d)}`] };
      } },
    ln: { name: 'Layer normalization', color: 'slate', args: {}, short: () => 'Layer norm', sub: () => 'even out the scale', notes: '7.5',
      about: 'Brings the numbers of each position to the same scale. A stack of transformer blocks ends with one.',
      calc(L, sh) { return sh.k === 'seq' || sh.k === 'vec' || sh.k === 'graph' ? { out: S(sh.k, ...sh.d), p: 2 * sh.d[sh.d.length - 1], m: 0, f: ['2 d', `2 \\cdot ${tnum(sh.d[sh.d.length - 1])}`] } : sh.k === 'ids' ? needSeq(sh) : err('needvec', 'This block works on lists and sequences, not on maps.'); } },
    gru: { name: 'GRU (gated recurrent unit)', color: 'purple', args: { n: [32, 1, 1024] }, short: L => `GRU ${L.n}`, sub: () => 'step by step', notes: '9.2',
      about: 'Reads the sequence one step at a time and keeps a memory. Gates decide what to keep.',
      calc(L, sh) { const bad = needSeq(sh); if (bad) return bad; const [T, F] = sh.d, n = L.n; return { out: S('seq', T, n), p: 3 * (F * n + n * n + 2 * n), m: 3 * T * (F * n + n * n), f: ['3\\,(n_x n_h + n_h^2 + 2 n_h)', `3\\,(${tnum(F)} \\cdot ${tnum(n)} + ${tnum(n)}^2 + 2 \\cdot ${tnum(n)})`] }; } },
    lstm: { name: 'LSTM (long short-term memory)', color: 'purple', args: { n: [32, 1, 1024] }, short: L => `LSTM ${L.n}`, sub: () => 'step by step', notes: '9.2',
      about: 'Like the GRU, with a separate memory cell and one gate more.',
      calc(L, sh) { const bad = needSeq(sh); if (bad) return bad; const [T, F] = sh.d, n = L.n; return { out: S('seq', T, n), p: 4 * (F * n + n * n + 2 * n), m: 4 * T * (F * n + n * n), xacts: T * n, f: ['4\\,(n_x n_h + n_h^2 + 2 n_h)', `4\\,(${tnum(F)} \\cdot ${tnum(n)} + ${tnum(n)}^2 + 2 \\cdot ${tnum(n)})`] }; } },
    last: { name: 'Last step', color: 'gold', args: {}, short: () => 'Last step', sub: () => 'keep the end', notes: '9.2',
      about: 'Keeps only the last step. After a recurrent layer it holds a summary of everything before it.',
      calc(L, sh) { const bad = needSeq(sh); return bad || { out: S('vec', sh.d[1]), p: 0, m: 0 }; } },
    cv: { name: 'Convolution over time', color: 'teal', args: { n: [32, 1, 1024], k: [5, 1, 9], s: [1, 1, 4] }, act: 1, norm: 1, short: L => `Time conv ${L.n}`, sub: L => `${L.k} steps${L.s > 1 ? ', step ' + L.s : ''}`, notes: '9.1',
      about: 'A filter slides along the sequence and looks for short patterns.',
      calc(L, sh, c) {
        const bad = needSeq(sh); if (bad) return bad;
        if (c.lm) return err('peek', 'This filter also sees the next words, and the next word is what the model must guess.');
        const [T, F] = sh.d, t = Math.floor((T + 2 * (L.k >> 1) - L.k) / L.s) + 1;
        return t < 1 ? err('small', 'The sequence has become shorter than the filter.') : { out: S('seq', t, L.n), p: (L.k * F + 1) * L.n, m: L.k * F * L.n * t, f: ['(k\\, C_{\\text{in}} + 1)\\, C_{\\text{out}}', `(${L.k} \\cdot ${tnum(F)} + 1) \\cdot ${tnum(L.n)}`] };
      } },
    gcn: { name: 'Graph convolution', color: 'green', args: { n: [32, 1, 1024] }, act: 1, norm: 1, short: L => `Graph conv ${L.n}`, sub: () => 'mix the neighbors', notes: '9.3',
      about: 'Every node averages its neighbors and itself, then a dense layer works on each node.',
      calc(L, sh) { if (sh.k !== 'graph') return err('needgraph', `This layer needs nodes and links. It gets ${SHAPE_WORDS[sh.k][0]} (${shapeText(sh)}).`); const [N, F] = sh.d; return { out: S('graph', N, L.n), p: (F + 1) * L.n, m: N * N * F + N * F * L.n, xacts: N * F, f: ['(n_{\\text{in}} + 1)\\, n_{\\text{out}}', `(${tnum(F)} + 1) \\cdot ${tnum(L.n)}`] }; } },
    vae: { name: 'Random code', color: 'rose', args: { z: [16, 1, 256] }, short: L => `Code ${L.z}`, sub: () => 'mean + noise', notes: '12.2',
      about: 'Gives a mean and a spread for each number of the code, then draws the code at random. Later you draw codes yourself to make new samples.',
      calc(L, sh) { return sh.k !== 'vec' ? (sh.k === 'ids' ? needSeq(sh) : err('needvec', `The code comes from a plain list of numbers. It gets ${SHAPE_WORDS[sh.k][0]} (${shapeText(sh)}).`)) : { out: S('vec', L.z), p: (sh.d[0] + 1) * 2 * L.z, m: sh.d[0] * 2 * L.z, xacts: 2 * L.z, f: ['(n_{\\text{in}} + 1) \\cdot 2 z', `(${tnum(sh.d[0])} + 1) \\cdot 2 \\cdot ${tnum(L.z)}`] }; } },
    grid: { name: 'Reshape to maps', color: 'slate', args: { n: [32, 1, 1024], h: [7, 1, 64] }, short: () => 'To maps', sub: L => `${L.n} × ${L.h} × ${L.h}`, notes: '12.2',
      about: 'Writes the list as a stack of small maps again. It has no weights.',
      calc(L, sh) { return sh.k !== 'vec' ? err('needvec', 'This block needs a plain list of numbers.') : sh.d[0] !== L.n * L.h * L.h ? err('gridsize', `${L.n} maps of ${L.h} × ${L.h} need ${num(L.n * L.h * L.h)} numbers. It gets ${num(sh.d[0])}.`) : { out: S('grid', L.n, L.h, L.h), p: 0, m: 0 }; } },
    up: { name: 'Upsampling convolution', color: 'teal', args: { n: [16, 1, 1024] }, act: 1, norm: 1, short: L => `Up conv ${L.n}`, sub: () => 'twice the size', notes: '12.2',
      about: 'A convolution run backward: every value paints a 4 × 4 patch, so the maps double in size.',
      calc(L, sh) { const bad = needGrid(sh); if (bad) return bad; const [C, H, W] = sh.d; return { out: S('grid', L.n, 2 * H, 2 * W), p: (16 * C + 1) * L.n, m: 16 * C * L.n * H * W, f: ['(4^2\\, C_{\\text{in}} + 1)\\, C_{\\text{out}}', `(4^2 \\cdot ${tnum(C)} + 1) \\cdot ${tnum(L.n)}`] }; } },
    bb: { name: 'Pretrained network', color: 'rose', args: {}, short: L => BACKBONES[L.b].name, sub: L => FREEZE[L.f], notes: '9.5',
      about: 'A network that others trained on a very large data set. It already turns the input into useful features.',
      calc(L, sh, c, i) {
        const B = BACKBONES[L.b], text = B.lib === 'transformers';
        if (i > 0) return err('bbfirst', 'A pretrained network must come first: it was trained on raw input.');
        if (text !== (sh.k === 'ids') || (!text && c.kind !== 'image')) return err('bbkind', `${B.name} was trained on ${B.src}. Your data are something else.`);
        const T = sh.d[0]; if (text && T > B.maxLen) return err('bbkind', `${B.name} reads at most ${B.maxLen} words.`);
        if (L.b === 'gp' && !c.lm) return err('bbkind', 'GPT-2 gives the next word, and your question asks for something else.');
        if (L.b === 'db' && c.lm) return err('bbkind', 'DistilBERT reads text but cannot write it.');
        const tr = L.f === 2 ? B.params : L.f === 1 ? B.last : 0;
        return { out: text ? S('seq', T, B.vocab || B.d) : S('vec', B.d), p: tr, frozen: B.params - tr, m: text ? B.blocks * attMacs(T, B.d) + (B.vocab ? T * B.d * B.vocab : 0) : B.macs, acts: text ? B.blocks * attActs(T, B.d, B.heads) + (B.vocab ? T * B.vocab : 0) : B.acts, work: text ? Math.max(2 * T * B.d + B.heads * T * T, B.vocab ? T * B.d + B.vocab : 0) : B.peak };
      } }
  };
  const PALETTE = {   // what "Add a layer" offers for each kind of data
    table: ['fc', 'ln'], image: ['conv', 'sep', 'res', 'pool', 'gap', 'flat', 'fc', 'bb'], text: ['emb', 'pos', 'enc', 'ln', 'gru', 'lstm', 'cv', 'pool', 'gap', 'last', 'fc', 'bb'],
    series: ['cv', 'gru', 'lstm', 'pos', 'enc', 'ln', 'pool', 'gap', 'last', 'flat', 'fc'], graph: ['gcn', 'gap', 'flat', 'fc', 'ln']
  };
  const paletteOf = r => (r.lm ? ['emb', 'pos', 'enc', 'ln', 'gru', 'lstm', 'fc', 'bb'] : r.vae ? ['conv', 'pool', 'flat', 'fc', 'vae', 'grid', 'up'] : PALETTE[r.kind]);
  const MAX_LAYERS = 12;
  const fresh = (t, r) => { const L = { t }; Object.entries(LAYERS[t].args).forEach(([k, v]) => (L[k] = v[0])); if (t === 'bb') Object.assign(L, r.kind === 'text' ? { b: r.lm ? 'gp' : 'db', f: 0 } : { b: 'rn', f: 0 }); return L; };

  /* ================= output, loss and what they are called ================= */
  const OUTS = { softmax: 'softmax', sigmoid: 'sigmoid', linear: 'none (a plain number)' };
  const LOSSES = { ce: 'cross-entropy', bce: 'binary cross-entropy', mse: 'mean squared error', mae: 'mean absolute error', huber: 'Huber loss', elbo: 'reconstruction + code penalty' };
  const goalOf = r => (r.lm ? 'lm' : r.vae ? 'vae' : r.goal);
  const PAIRS = {   // the pairs of output function and loss that fit each goal; the first is the usual one
    number: [['linear', 'mse'], ['linear', 'huber'], ['linear', 'mae']], seq: [['linear', 'mse'], ['linear', 'huber'], ['linear', 'mae']],
    two: [['sigmoid', 'bce'], ['softmax', 'ce']], many: [['softmax', 'ce']], multi: [['sigmoid', 'bce']], lm: [['softmax', 'ce']], vae: [['sigmoid', 'elbo']]
  };
  function units(r, d) {
    const g = goalOf(r);
    if (g === 'lm') return d.layers[0] && d.layers[0].b === 'gp' ? BACKBONES.gp.vocab : r.vocab;
    if (g === 'vae') return r.ch * r.side * r.side;
    if (g === 'number') return 1;
    if (g === 'two') return d.ou === 'softmax' ? 2 : 1;
    return g === 'seq' ? HORIZON : r.k;
  }
  function inputShape(r, d) {
    const bb = d.layers[0] && d.layers[0].t === 'bb';
    if (r.kind === 'table') return S('vec', r.d);
    if (r.kind === 'image') return bb ? S('grid', 3, 224, 224) : S('grid', r.ch, r.side, r.side);
    if (r.kind === 'text') return S('ids', r.len);
    if (r.kind === 'series') return S('seq', r.t, r.c);
    return S('graph', r.nodes, r.f);
  }
  function outLayer(r, d, sh) {
    const U = units(r, d), g = goalOf(r), row = { t: 'out', L: { t: 'out', n: U } };
    if (g === 'lm' && d.layers[0] && d.layers[0].b === 'gp' && d.layers.length === 1) return Object.assign(row, { out: S('seq', sh.d[0], U), p: 0, m: 0, builtin: true });
    if (g === 'vae' && sh.k === 'grid') {
      if (sh.d[1] !== r.side) return Object.assign(row, err('outsize', `The maps are ${sh.d[1]} × ${sh.d[2]}, but a new picture needs ${r.side} × ${r.side}.`));
      return Object.assign(row, { out: S('grid', r.ch, r.side, r.side), p: (9 * sh.d[0] + 1) * r.ch, m: 9 * sh.d[0] * r.ch * r.side * r.side, conv: true, f: ['(3^2\\, C_{\\text{in}} + 1)\\, C_{\\text{out}}', `(3^2 \\cdot ${tnum(sh.d[0])} + 1) \\cdot ${r.ch}`] });
    }
    const ok = sh.k === 'vec' || (sh.k === 'seq' && g === 'lm');
    if (!ok) return Object.assign(row, sh.k === 'ids' ? err('ids', 'The output layer gets word numbers, which are only names.') : err('needvec', `The output layer needs a plain list of numbers. It gets ${SHAPE_WORDS[sh.k][0]} (${shapeText(sh)}).`));
    if (sh.k === 'vec' && g === 'lm') return Object.assign(row, err('lmvec', 'The model must guess the next word at every position, but the positions are gone.'));
    const F = sh.d[sh.d.length - 1], rep = sh.k === 'seq' ? sh.d[0] : 1;
    return Object.assign(row, g === 'lm' ? { work: rep * F + U } : null, { out: g === 'vae' ? S('grid', r.ch, r.side, r.side) : sh.k === 'seq' ? S('seq', rep, U) : S('vec', U), p: (F + 1) * U, m: rep * F * U, f: ['(n_{\\text{in}} + 1)\\, n_{\\text{out}}', `(${tnum(F)} + 1) \\cdot ${tnum(U)}`] });
  }
  const hasAct = L => !!(LAYERS[L.t] && LAYERS[L.t].act), hasNorm = L => !!(LAYERS[L.t] && LAYERS[L.t].norm);
  // dropout sits after each hidden dense or graph layer; without one, just before the output layer
  const dropAfter = L => L.t === 'fc' || L.t === 'gcn';
  const headDrop = d => d.do > 0 && !d.layers.some(L => dropAfter(L) || L.t === 'enc');

  function compute(a, d) {
    const r = a.train ? a : resolve(a), rows = [];
    let sh = inputShape(r, d), broken = null;
    const input = sh;
    d.layers.concat([{ t: 'out' }]).forEach((L, i) => {
      if (broken != null) { rows.push({ i, t: L.t, L, inp: null, out: null, p: 0, frozen: 0, m: 0, acts: 0, waiting: true }); return; }
      const c = L.t === 'out' ? outLayer(r, d, sh) : LAYERS[L.t].calc(L, sh, r, i);
      const row = Object.assign({ i, t: L.t, L, inp: sh, frozen: 0 }, c);
      if (c.err) { broken = i; Object.assign(row, { p: 0, m: 0, acts: 0, out: null }); rows.push(row); return; }
      row.base = row.p; row.np = 0;
      if (L.t !== 'out' && hasNorm(L) && d.nm !== 'none') { row.np = 2 * L.n; row.p += row.np; }
      if (row.acts == null) row.acts = size(row.out) + (row.xacts || 0);
      rows.push(row); sh = row.out;
    });
    const sum = k => rows.reduce((s, x) => s + (x[k] || 0), 0), trainable = sum('p'), frozen = sum('frozen'), params = trainable + frozen, acts = sum('acts'), kept = rows.reduce((s, x) => s + (x.t === 'bb' && x.L.f < 2 ? 0 : x.acts || 0), 0);   // a frozen part keeps nothing for the backward pass
    const state = { adam: 2, adamw: 2, mom: 1, sgd: 0 }[d.op];
    return { r, rows, input, ok: broken == null, broken, trainable, frozen, params, macs: sum('m'), acts,
      peak: Math.max(0, ...rows.filter(x => x.out).map(x => (x.work || size(x.inp) + size(x.out)))),
      mem: 4 * params, mem8: params, state, trainMem: 4 * params + 4 * trainable * (1 + state) + 4 * d.bs * kept, kept,
      steps: Math.ceil(r.train / d.bs) };
  }

  /* ================= the advice ================= */
  // sort: 'math' it follows from the arithmetic or the definition · 'habit' a common default · 'thumb' a rule of thumb: check it on your data
  const SORTS = { math: ['Follows from the math', 'green'], habit: ['Common default', 'blue'], thumb: ['Rule of thumb', 'gold'] };
  const PARTS = [
    ['verdict', 'Is a neural network the right tool?', 'maroon'], ['start', 'Start from', 'rose'], ['input', 'Input', 'orange'], ['family', 'Type of network', 'purple'], ['layers', 'Layers', 'teal'],
    ['act', 'Activation function', 'green'], ['out', 'Output layer', 'blue'], ['loss', 'Loss function', 'blue'], ['init', 'Starting weights', 'slate'], ['norm', 'Normalization', 'slate'],
    ['opt', 'Optimizer', 'orange'], ['lr', 'Learning rate', 'orange'], ['sched', 'Schedule', 'orange'], ['batch', 'Batch size', 'gold'], ['epochs', 'Length of training', 'gold'], ['reg', 'Against overfitting', 'rose'],
    ['split', 'Data split', 'teal'], ['metric', 'Metric', 'purple'], ['base', 'Baseline to beat', 'green']
  ];
  const cls = r => r.goal === 'two' || r.goal === 'many';
  const fc = n => ({ t: 'fc', n }), conv = (n, k = 3, s = 1) => ({ t: 'conv', n, k, s }), pool = () => ({ t: 'pool', k: 2 }), res = (n, s = 1) => ({ t: 'res', n, s }), sep = (n, s = 1) => ({ t: 'sep', n, k: 3, s }), T0 = t => ({ t });
  const small = r => r.dev === CHIP;
  const RULES = [
    /* ---- verdict: value is [level, headline] ---- */
    { id: 'v-explain', part: 'verdict', from: ['kind', 'why'], when: r => r.kind === 'table' && r.why === 'yes', value: 'Not first', level: 'no', sort: 'thumb', notes: '4.15',
      why: 'You must explain each decision. Start with a linear model or a small tree: people can read it.', alt: 'Train the network below as a comparison, and explain it with Shapley values.' },
    { id: 'v-rare', part: 'verdict', from: ['kind', 'bal'], when: r => r.kind === 'table' && r.bal === 'rare', value: 'Not first', level: 'no', sort: 'thumb', notes: '5.8',
      why: 'Very few examples show the rare class. Try boosted trees and an anomaly detector first.', alt: 'The network below, with class weights and a threshold you choose on validation data.' },
    { id: 'v-table', part: 'verdict', from: ['kind', 'n'], when: r => r.kind === 'table' && r.n < 10000, value: 'Not first', level: 'no', sort: 'thumb', notes: '4.13',
      why: 'For a table of this size, try a linear model and boosted trees first. They are hard to beat.', alt: 'Keep the network below as a challenger. Choose the simplest model within the noise.' },
    { id: 'v-bigtable', part: 'verdict', from: ['kind', 'n'], when: r => r.kind === 'table', value: 'Maybe', level: 'maybe', sort: 'thumb', notes: '4.13',
      why: 'With this many rows a network can compete. Boosted trees are still the model to beat.', alt: 'Boosted trees train in minutes and need little tuning.' },
    { id: 'v-pre', part: 'verdict', from: ['pre'], when: r => r.pretrained, value: 'Yes, pretrained', level: 'yes', sort: 'habit', notes: '9.5',
      why: 'Do not start from zero. A pretrained network already knows useful features for this kind of data.', alt: 'Train from scratch only if you have very many examples or very unusual data.' },
    { id: 'v-gen', part: 'verdict', from: ['kind', 'goal'], when: r => r.vae, value: 'Yes, but start small', level: 'maybe', sort: 'thumb', notes: '12.2',
      why: 'New samples need a generative network. This small one teaches the idea; its pictures are blurry.', alt: 'For sharp pictures, adapt a pretrained diffusion model (Chapter 12).' },
    { id: 'v-lmscratch', part: 'verdict', from: ['goal', 'pre'], when: r => r.lm, value: 'Only with a pretrained model', level: 'no', sort: 'thumb', notes: '11.7',
      why: 'Good text needs a model trained on far more text than you have. This one is for learning.', alt: 'If the rules allow it, adapt a pretrained language model (Section 11.8).' },
    { id: 'v-fewimg', part: 'verdict', from: ['kind', 'n', 'pre'], when: r => r.kind === 'image' && r.n < 1000 && r.side >= 28, value: 'Hard', level: 'no', sort: 'thumb', notes: '9.5',
      why: 'So few pictures rarely teach a network from scratch. Ask for a pretrained one, or collect more.', alt: 'Simple features plus a linear model, as an honest first try.' },
    { id: 'v-fewtext', part: 'verdict', from: ['kind', 'n', 'pre'], when: r => r.kind === 'text' && r.n < 3000, value: 'Not first', level: 'no', sort: 'thumb', notes: '4.13',
      why: 'For a few texts, count the words and use naive Bayes or logistic regression first.', alt: 'The small network below learns its own word vectors. Compare the two.' },
    { id: 'v-forecast', part: 'verdict', from: ['kind', 'goal', 'n'], when: r => r.kind === 'series' && !cls(r) && r.n < 10000, value: 'Not first', level: 'no', sort: 'thumb', notes: '9.7',
      why: 'With little history, simple forecasts are strong. Try "same as last season" and a linear model.', alt: 'The network below helps more when many related series share it.' },
    { id: 'v-graph', part: 'verdict', from: ['kind', 'n'], when: r => r.kind === 'graph' && r.n < 1000, value: 'Maybe', level: 'maybe', sort: 'thumb', notes: '9.3',
      why: 'With few graphs, first try counts (how many nodes of each kind) and a simple model.', alt: 'Use the graph network when the links matter, not only the counts.' },
    { id: 'v-yes', part: 'verdict', from: ['kind', 'n'], when: () => true, value: 'Yes', level: 'yes', sort: 'thumb', notes: '6.1',
      why: r => `${{ image: 'Pictures', text: 'Texts', series: 'Signals', graph: 'Graphs' }[r.kind] || 'These data'} have a structure that networks can learn by themselves.`, alt: 'Still train the simple baseline: it tells you what the network adds.' },

    /* ---- start ---- */
    { id: 's-frozen', part: 'start', from: ['pre', 'n'], when: r => r.pretrained && !r.lm && r.pre === 'near' && r.n < 3000, set: d => { d.fz = 0; }, value: r => `${BACKBONES[bbOf(r)].name}, frozen`, sort: 'habit', notes: '9.5',
      why: 'You have few examples, and they look like the ones it was trained on. Train only a new output layer.', alt: 'Unfreeze the last part when the new layer has settled.' },
    { id: 's-last', part: 'start', from: ['pre', 'n'], when: r => r.pretrained && r.n < 100000, set: d => { d.fz = 1; }, value: r => `${BACKBONES[bbOf(r)].name}, last part trains`, sort: 'habit', notes: '9.5',
      why: r => (r.lm ? 'Your texts are too few to retrain it all. Only the last block changes.' : r.pre === 'far' ? 'Your data look different. The early layers still fit; the last ones must adapt.' : 'You have enough examples to adapt the last part, but not all of it.'), alt: r => (r.lm ? 'Low-rank adapters (LoRA) train even fewer weights.' : 'Freeze everything first, and see how far that gets you.') },
    { id: 's-laptop', part: 'start', from: ['goal', 'dev'], when: r => r.pretrained && r.lm && r.dev === 'laptop', set: d => { d.fz = 1; }, value: r => `${BACKBONES[bbOf(r)].name}, last part trains`, sort: 'thumb', notes: '11.8',
      why: 'Training all of it may not fit in a laptop. Only the last block changes.', alt: 'Low-rank adapters (LoRA) reach every block with little memory.' },
    { id: 's-all', part: 'start', from: ['pre', 'n'], when: r => r.pretrained, set: d => { d.fz = 2; }, value: r => `${BACKBONES[bbOf(r)].name}, all of it trains`, sort: 'habit', notes: '9.5',
      why: 'You have many examples, so every layer may move. The pretrained weights still save time.', alt: 'Train from scratch and compare, if your data are very unusual.' },
    { id: 's-chip', part: 'start', from: ['pre', 'dev'], when: r => r.pre !== 'no' && r.dev === CHIP && (r.kind === 'text' || r.px >= 64), value: 'Random weights', sort: 'math', notes: '9.9',
      why: 'Even the smallest pretrained network in this lab is too large for a tiny chip.', alt: 'Let a large network teach the small one (distillation).' },
    { id: 's-scratch', part: 'start', from: ['kind', 'pre'], when: () => true, value: 'Random weights', sort: 'habit', notes: '7.5',
      why: r => (r.kind === 'image' && r.pre !== 'no' ? (r.vae ? 'This small network is quick to train from scratch.' : 'Pretrained photo networks expect large pictures. Yours are tiny.') : r.kind === 'image' || r.kind === 'text' ? 'You said no pretrained model, so the network learns everything from your examples.' : 'There is no standard pretrained network for this kind of data.'), alt: r => (r.kind === 'image' || r.kind === 'text' ? 'Pretrain on your own examples without labels (Section 9.8).' : 'Reuse a network you trained on a similar problem.') },

    /* ---- input ---- */
    { id: 'i-missing', part: 'input', from: ['mess'], when: r => r.mess === 'missing', value: 'Fill the gaps, then standardize', sort: 'habit', notes: '4.14',
      why: 'You have gaps. Fill them with the typical value and add a column that says "was missing".', alt: 'Boosted trees can use gaps as they are.' },
    { id: 'i-table', part: 'input', from: ['kind', 'd'], when: r => r.kind === 'table', value: r => `${r.d} columns, standardized`, sort: 'habit', notes: '3.3',
      why: 'Bring each column to mean 0 and spread 1, with numbers from the training data only.', alt: 'Take the logarithm of columns with a long tail, such as prices.' },
    { id: 'i-photo', part: 'input', from: ['pre', 'px'], when: r => r.kind === 'image' && r.pretrained, value: '3 × 224 × 224', sort: 'math', notes: '9.5',
      why: 'Resize to what the pretrained network saw, and use its own mean and spread for the colors.', alt: 'Larger pictures show more detail and cost more.' },
    { id: 'i-shrunk', part: 'input', from: ['px', 'dev', 'goal'], when: r => r.kind === 'image' && r.side < r.px, value: r => `${r.ch} × ${r.side} × ${r.side}, made smaller`, sort: 'thumb', notes: '9.9',
      why: r => (r.dev === CHIP ? 'A tiny chip cannot hold large pictures, so shrink them first.' : 'Making large new pictures is hard. Learn the idea at a smaller size.'), alt: 'Cut out the interesting part instead of shrinking the whole picture.' },
    { id: 'i-image', part: 'input', from: ['kind', 'px', 'ch'], when: r => r.kind === 'image', value: r => `${r.ch} × ${r.side} × ${r.side}, scaled to 0…1`, sort: 'habit', notes: '9.1',
      why: 'Divide the pixel values by 255, so the first layer sees small numbers.', alt: 'Subtract the mean and divide by the spread of the training pictures.' },
    { id: 'i-token', part: 'input', from: ['pre', 'len'], when: r => r.kind === 'text' && r.pretrained, value: r => `${r.len} word pieces`, sort: 'math', notes: '11.2',
      why: 'Cut the text with the tokenizer of the pretrained model. Other word numbers mean nothing to it.', alt: r => (r.len >= 512 ? 'Split longer texts into parts and combine the answers.' : 'Longer pieces show more context and cost more.') },
    { id: 'i-text', part: 'input', from: ['kind', 'len', 'n', 'dev'], when: r => r.kind === 'text', value: r => `${r.len} words from a list of ${num(r.vocab)}`, sort: 'thumb', notes: '11.2',
      why: r => (r.dev === CHIP ? 'A tiny chip has room for a short word list and short texts only.' : r.n < 3000 ? 'Few texts show few words often enough. Keep the most common ones.' : 'Keep the common words. Rare ones become one "unknown" word.'), alt: 'Word pieces handle new words better.' },
    { id: 'i-series', part: 'input', from: ['kind', 't', 'c'], when: r => r.kind === 'series', value: r => `${num(r.t)} steps × ${r.c} signal${r.c > 1 ? 's' : ''}`, sort: 'habit', notes: '9.7',
      why: 'Cut the record into windows. Standardize each signal with the mean and spread of the training part.', alt: 'Predict the change from the last value when the level drifts.' },
    { id: 'i-graph', part: 'input', from: ['kind', 'nodes', 'f'], when: r => r.kind === 'graph', value: r => `${r.nodes} nodes × ${r.f} facts, and the links`, sort: 'math', notes: '9.3',
      why: 'A graph is two tables: the facts of each node, and which nodes are linked.', alt: 'Add facts about the links too, such as the kind of bond.' },

    /* ---- family and layers ---- */
    { id: 'f-transfer', part: 'family', from: ['kind', 'pre'], when: r => r.pretrained && !r.lm, set: d => { d.fam = 'transfer'; }, value: 'Pretrained network + new output layer', sort: 'habit', notes: '9.5',
      why: 'The pretrained part turns your input into features. A small new part turns features into your answer.', alt: r => (r.kind === 'image' ? 'A vision transformer, if you have more data.' : 'Ask a large language model in a prompt (Section 11.10).') },
    { id: 'f-gpt', part: 'family', from: ['goal', 'pre'], when: r => r.pretrained, set: d => { d.fam = 'gpt'; }, value: 'Pretrained language model', sort: 'habit', notes: '11.7',
      why: r => (r.goal === 'seq' ? 'It writes one word at a time. Put your input first and let it continue with the answer.' : 'It writes one word at a time, and each new word depends on all words before it.'), alt: 'A larger open model gives better text and needs more memory.' },
    { id: 'f-mlp', part: 'family', from: ['kind'], when: r => r.kind === 'table', set: d => { d.fam = 'mlp'; }, value: 'Multilayer perceptron', sort: 'habit', notes: '6.2',
      why: 'The columns of a table have no order in space or time, so plain dense layers fit.', alt: 'Boosted trees, which are often stronger on tables.' },
    { id: 'f-vae', part: 'family', from: ['kind', 'goal'], when: r => r.vae, set: d => { d.fam = 'vae'; }, value: 'Variational autoencoder', sort: 'habit', notes: '12.2',
      why: 'One half squeezes a picture into a short code, the other half draws it again. New codes give new pictures.', alt: 'A generative adversarial network or a diffusion model.' },
    { id: 'f-cnnchip', part: 'family', from: ['kind', 'dev'], when: r => r.kind === 'image' && small(r) && r.side >= 28, set: d => { d.fam = 'tiny'; }, value: 'Light convolutional network', sort: 'habit', notes: '9.9',
      why: 'Pictures need convolutions. The light kind does the same job with far fewer weights.', alt: 'Ordinary convolutions with fewer channels.' },
    { id: 'f-resnet', part: 'family', from: ['kind', 'px'], when: r => r.kind === 'image' && r.side >= 64, set: d => { d.fam = 'resnet'; }, value: 'Residual convolutional network', sort: 'habit', notes: '9.1',
      why: 'Large pictures need many layers to see the whole. Shortcuts keep such a deep network trainable.', alt: 'A vision transformer, if you have very many pictures.' },
    { id: 'f-cnn', part: 'family', from: ['kind', 'px'], when: r => r.kind === 'image', set: d => { d.fam = 'cnn'; }, value: 'Convolutional network', sort: 'habit', notes: '9.1',
      why: 'A pattern can appear anywhere in a picture. A sliding filter finds it everywhere with the same weights.', alt: 'A plain dense network, as a check that convolutions help.' },
    { id: 'f-lm', part: 'family', from: ['goal', 'pre'], when: r => r.lm, set: d => { d.fam = 'lm'; }, value: 'Small transformer that writes', sort: 'habit', notes: '11.6',
      why: 'It guesses the next word from all words before it. Repeat that, and it writes.', alt: 'A recurrent network, which needs less memory for long texts.' },
    { id: 'f-bag', part: 'family', from: ['kind', 'n', 'dev'], when: r => r.kind === 'text' && (r.n < 10000 || small(r)), set: d => { d.fam = 'bag'; }, value: 'Averaged word vectors', sort: 'thumb', notes: '11.3',
      why: r => (small(r) ? 'A tiny chip has little memory. Averaging word vectors is about the cheapest text network.' : 'You have few texts. Averaging word vectors has little to overfit with.'), alt: 'A GRU or a small transformer, when the order of the words matters.' },
    { id: 'f-enc', part: 'family', from: ['kind', 'n'], when: r => r.kind === 'text', set: d => { d.fam = 'enc'; }, value: 'Small transformer', sort: 'habit', notes: '11.5',
      why: 'You have many texts. Attention can use the order of the words and links between distant ones.', alt: 'Averaged word vectors: much cheaper, and often close.' },
    { id: 'f-tst', part: 'family', from: ['kind', 'n', 'dev', 'speed'], when: r => r.kind === 'series' && r.n >= 100000 && r.dev === 'server' && r.speed === 'any' && r.t <= 128, set: d => { d.fam = 'tst'; }, value: 'Small transformer over time', sort: 'thumb', notes: '9.7',
      why: 'You have very many windows and a server. Attention can link any two moments.', alt: 'Convolutions over time: cheaper, and often as good.' },
    { id: 'f-gru', part: 'family', from: ['kind', 't', 'speed'], when: r => r.kind === 'series' && r.t <= 32 && r.speed === 'any' && !small(r), set: d => { d.fam = 'gru'; }, value: 'Recurrent network (GRU)', sort: 'thumb', notes: '9.2',
      why: 'The windows are short, so a network that reads step by step can remember all of it.', alt: 'Convolutions over time, which work on all steps at once.' },
    { id: 'f-tcn', part: 'family', from: ['kind', 't', 'dev', 'speed'], when: r => r.kind === 'series', set: d => { d.fam = 'tcn'; }, value: 'Convolutions over time', sort: 'thumb', notes: '9.1',
      why: r => (r.t > 32 ? 'The windows are long. Filters find short patterns fast; a step-by-step network may forget.' : 'You need speed. Filters work on all steps at once, not one after the other.'), alt: 'A GRU, when the order over the whole window matters.' },
    { id: 'f-gcn', part: 'family', from: ['kind'], when: r => r.kind === 'graph', set: d => { d.fam = 'gcn'; }, value: 'Graph convolutional network', sort: 'habit', notes: '9.3',
      why: 'The links carry meaning. Each layer lets a node look one link further.', alt: 'Graph attention, which learns how much each neighbor counts.' },

    { id: 'l-bb', part: 'layers', from: ['dev', 'n', 'speed'], when: (r, d) => d.fam === 'transfer', set: (d, r) => { d.layers = [{ t: 'bb', b: bbOf(r), f: d.fz }].concat(r.kind === 'text' ? [T0('gap')] : []); }, value: r => BACKBONES[bbOf(r)].name, sort: 'thumb', notes: '9.5',
      why: r => ({ rs: r.dev === 'phone' ? 'It must run on a phone, so take a network made for phones.' : 'Answers must come at once, so take a small network.', rn: 'It is small enough for your machine and a common first choice.', rf: 'You have a server and many pictures, so a larger network can pay off.', db: 'A shortened BERT: it reads text well and is lighter than the original.' })[bbOf(r)], alt: r => (r.kind === 'image' ? 'EfficientNet, or a vision transformer.' : 'BERT or RoBERTa: larger and a little stronger.') },
    { id: 'l-gpt', part: 'layers', from: ['goal', 'dev'], when: (r, d) => d.fam === 'gpt', set: d => { d.layers = [{ t: 'bb', b: 'gp', f: d.fz }]; }, value: 'GPT-2 small, 12 blocks', sort: 'thumb', notes: '11.7',
      why: 'It is old and small, but free to use, and it shows every step of the recipe on one machine.', alt: 'A newer open model from a model hub, with the same recipe.' },
    { id: 'l-mlp0', part: 'layers', from: ['n'], when: (r, d) => d.fam === 'mlp' && r.n < 1000, set: d => { d.layers = [fc(16)]; }, value: '1 hidden layer of 16', sort: 'thumb', notes: '6.2',
      why: 'You have few rows. One small layer can bend the line without learning the noise.', alt: 'Try 8 and 32, and keep the smaller one if they tie.' },
    { id: 'l-mlp1', part: 'layers', from: ['n', 'dev'], when: (r, d) => d.fam === 'mlp' && (r.n < 10000 || small(r)), set: d => { d.layers = [fc(32), fc(16)]; }, value: '2 hidden layers: 32, 16', sort: 'thumb', notes: '6.2',
      why: r => (small(r) ? 'A tiny chip has little memory, so stay small.' : 'Two modest layers are enough to start with. Grow only if the training error stays high.'), alt: 'Make it wider before you make it deeper.' },
    { id: 'l-mlp2', part: 'layers', from: ['n'], when: (r, d) => d.fam === 'mlp' && r.n < 1000000, set: d => { d.layers = [fc(128), fc(64)]; }, value: '2 hidden layers: 128, 64', sort: 'thumb', notes: '6.2',
      why: 'You have enough rows to feed wider layers.', alt: 'Make it larger until it can overfit, then add regularization.' },
    { id: 'l-mlp3', part: 'layers', from: ['n'], when: (r, d) => d.fam === 'mlp', set: d => { d.layers = [fc(256), fc(128), fc(64)]; }, value: '3 hidden layers: 256, 128, 64', sort: 'thumb', notes: '6.2',
      why: 'A million rows can train a larger network without overfitting quickly.', alt: 'Residual connections, if you go much deeper.' },
    { id: 'l-tiny', part: 'layers', from: ['dev', 'px'], when: (r, d) => d.fam === 'tiny', set: (d, r) => { d.layers = [conv(8, 3, 2), sep(16, r.side > 28 ? 2 : 1), sep(32, 2), T0('gap')]; }, value: '1 convolution + 2 light ones, average', sort: 'thumb', notes: '9.9',
      why: 'Few channels, large steps and no big dense layer: that is how it fits on a tiny chip.', alt: 'Train a larger one, then remove small weights (pruning).' },
    { id: 'l-resnet', part: 'layers', from: ['px', 'n'], when: (r, d) => d.fam === 'resnet', set: (d, r) => { const b = r.n < 10000 ? 16 : 32; d.layers = r.side >= 224 ? [conv(b, 7, 2), pool(), res(b), res(2 * b, 2), res(4 * b, 2), res(8 * b, 2), T0('gap')] : [conv(b), pool(), res(b), res(2 * b, 2), res(4 * b, 2), T0('gap')]; }, value: (r, d) => `${d.layers.filter(l => l.t === 'res').length} residual blocks, average`, sort: 'habit', notes: '9.1',
      why: 'Maps get smaller while channels double. The average at the end replaces a huge dense layer.', alt: 'Two blocks per size, as in ResNet-18.' },
    { id: 'l-cnn8', part: 'layers', from: ['px'], when: (r, d) => d.fam === 'cnn' && r.side <= 8, set: (d, r) => { const b = small(r) ? 8 : 16; d.layers = [conv(b), pool(), conv(2 * b), pool(), T0('flat')]; }, value: '2 convolutions, 2 poolings', sort: 'habit', notes: '9.1',
      why: 'The picture is tiny: 8, then 4, then 2. After two poolings nothing is left to shrink.', alt: 'One convolution and a small dense layer.' },
    { id: 'l-cnn', part: 'layers', from: ['px', 'n'], when: (r, d) => d.fam === 'cnn', set: (d, r) => { const b = r.n < 10000 ? 16 : 32; d.layers = [conv(b), pool(), conv(2 * b), pool(), conv(4 * b), T0('gap')]; }, value: '3 convolutions, 2 poolings, average', sort: 'habit', notes: '9.1',
      why: 'Maps shrink from 28 to 7 while channels double. Later filters see a larger part of the picture.', alt: 'Flatten and a dense layer of 64: more weights, sometimes better.' },
    { id: 'l-vae', part: 'layers', from: ['px'], when: (r, d) => d.fam === 'vae', set: (d, r) => {
        const [b, z] = small(r) ? [8, 8] : [32, r.side <= 8 ? 8 : r.side <= 28 ? 16 : 64];
        d.layers = r.side <= 8 ? [T0('flat'), fc(small(r) ? 32 : 48), { t: 'vae', z }, fc(small(r) ? 32 : 48)]
          : r.side <= 28 ? [conv(b, 3, 2), conv(2 * b, 3, 2), T0('flat'), { t: 'vae', z }, fc(2 * b * 49), { t: 'grid', n: 2 * b, h: 7 }, { t: 'up', n: b }, { t: 'up', n: b >> 1 }]
            : [conv(b, 3, 2), conv(2 * b, 3, 2), conv(small(r) ? 16 : 128, 3, 2), T0('flat'), { t: 'vae', z }, fc((small(r) ? 16 : 128) * 64), { t: 'grid', n: small(r) ? 16 : 128, h: 8 }, { t: 'up', n: 2 * b }, { t: 'up', n: b }, { t: 'up', n: b >> 1 }]; },
      value: (r, d) => `Down to a code of ${d.layers.find(l => l.t === 'vae').z}, and up again`, sort: 'thumb', notes: '12.2',
      why: 'The two halves mirror each other. The short code in the middle must hold what matters.', alt: 'A longer code: sharper copies, but less useful new samples.' },
    { id: 'l-lm', part: 'layers', from: ['goal', 'n', 'dev'], when: (r, d) => d.fam === 'lm', set: (d, r) => { const [w, h, k] = small(r) ? [8, 2, 1] : r.n < 10000 ? [64, 4, 2] : [128, 4, 4]; d.layers = [{ t: 'emb', n: w }, T0('pos')].concat(Array.from({ length: k }, () => ({ t: 'enc', h })), [T0('ln')]); }, value: (r, d) => `${d.layers.filter(l => l.t === 'enc').length} transformer block${d.layers.filter(l => l.t === 'enc').length > 1 ? 's' : ''} of width ${d.layers[0].n}`, sort: 'thumb', notes: '11.6',
      why: 'Word vectors, positions, a few attention blocks, and a guess for every next word.', alt: 'Share one table between the first and the last layer: it saves many weights.' },
    { id: 'l-bag', part: 'layers', from: ['n', 'dev'], when: (r, d) => d.fam === 'bag', set: (d, r) => { d.layers = [{ t: 'emb', n: small(r) ? 8 : 16 }, T0('gap'), fc(16)]; }, value: (r, d) => `Vectors of ${d.layers[0].n}, average, 16`, sort: 'thumb', notes: '11.3',
      why: 'Short word vectors, their average, and one small layer. Nearly all weights are in the word table.', alt: 'Load ready-made word vectors and keep them fixed.' },
    { id: 'l-enc', part: 'layers', from: ['n'], when: (r, d) => d.fam === 'enc', set: d => { d.layers = [{ t: 'emb', n: 64 }, T0('pos'), { t: 'enc', h: 4 }, { t: 'enc', h: 4 }, T0('ln'), T0('gap')]; }, value: '2 transformer blocks of width 64', sort: 'thumb', notes: '11.5',
      why: 'Two blocks can combine words twice. The average then gives one vector for the whole text.', alt: 'Four blocks, if the training error stays high.' },
    { id: 'l-tst', part: 'layers', from: ['t', 'n'], when: (r, d) => d.fam === 'tst', set: d => { d.layers = [fc(64), T0('pos'), { t: 'enc', h: 4 }, { t: 'enc', h: 4 }, T0('ln'), T0('gap')]; }, value: '2 transformer blocks of width 64', sort: 'thumb', notes: '9.7',
      why: 'A dense layer lifts each moment to 64 features. Then two attention blocks compare the moments.', alt: 'Cut the window into patches: fewer, richer steps.' },
    { id: 'l-gru', part: 'layers', from: ['t', 'n'], when: (r, d) => d.fam === 'gru', set: (d, r) => { d.layers = [{ t: 'gru', n: r.n < 3000 ? 16 : r.n < 100000 ? 32 : 64 }, T0('last')]; }, value: (r, d) => `GRU with ${d.layers[0].n} memory cells`, sort: 'thumb', notes: '9.2',
      why: 'One recurrent layer reads the window. Its last state is the summary.', alt: 'An LSTM: one gate more and a third more weights.' },
    { id: 'l-tcn', part: 'layers', from: ['t', 'dev', 'n'], when: (r, d) => d.fam === 'tcn', set: (d, r) => { const b = small(r) ? 8 : r.n < 10000 ? 16 : 32, L = (n, s) => ({ t: 'cv', n, k: 5, s }); d.layers = r.t <= 32 ? [L(b, 1), pool(), L(2 * b, 1), T0('gap')] : r.t <= 128 ? [L(b, 2), L(2 * b, 2), L(2 * b, 2), T0('gap')] : [L(b, 4), L(2 * b, 4), L(2 * b, 4), L(4 * b, 2), T0('gap')]; }, value: (r, d) => `${d.layers.filter(l => l.t === 'cv').length} convolutions over time, average`, sort: 'thumb', notes: '9.1',
      why: 'Each layer skips steps, so later filters see a longer stretch of time.', alt: 'Filters with gaps (dilated), which see far without skipping.' },
    { id: 'l-gcn', part: 'layers', from: ['kind', 'n'], when: (r, d) => d.fam === 'gcn', set: (d, r) => { const w = small(r) ? 16 : r.n < 10000 ? 32 : 64, k = r.nodes > 30 ? 3 : 2; d.layers = Array.from({ length: k }, () => ({ t: 'gcn', n: w })).concat([T0('gap')]); }, value: (r, d) => `${d.layers.length - 1} graph convolutions of ${d.layers[0].n}, average`, sort: 'thumb', notes: '9.3',
      why: r => `${r.nodes > 30 ? 'Three' : 'Two'} layers let a node see ${r.nodes > 30 ? 'three' : 'two'} links away. With many more, the nodes can start to look alike.`, alt: 'Add the nodes up instead of averaging, when size matters.' },

    /* ---- activation ---- */
    { id: 'a-pre', part: 'act', from: ['pre'], when: (r, d) => d.fam === 'transfer' || d.fam === 'gpt', set: d => { d.act = 'relu'; }, value: 'As pretrained', sort: 'math', notes: '9.5',
      why: 'The pretrained weights fit the activation they were trained with. Do not change it.', alt: 'If you add a hidden layer of your own, use ReLU there.' },
    { id: 'a-enc', part: 'act', from: ['kind', 'n'], when: (r, d) => ['lm', 'enc', 'tst'].includes(d.fam), set: d => { d.act = 'gelu'; }, value: 'GELU', sort: 'habit', notes: '6.3',
      why: 'A smooth ReLU. Most transformers use it inside their dense layers.', alt: 'ReLU, which is simpler and a little faster.' },
    { id: 'a-gru', part: 'act', from: ['kind', 't'], when: (r, d) => d.fam === 'gru', set: d => { d.act = 'relu'; }, value: 'tanh, built in', sort: 'math', notes: '9.2',
      why: 'The GRU uses tanh and sigmoid gates inside. They keep the memory within bounds.', alt: 'If you add dense layers after it, use ReLU there.' },
    { id: 'a-relu', part: 'act', from: ['kind'], when: () => true, set: d => { d.act = 'relu'; }, value: 'ReLU', sort: 'habit', notes: '6.3',
      why: 'The usual first choice for hidden layers: cheap, and its slope does not fade when it is on.', alt: 'Leaky ReLU, if many units stay at zero.' },

    /* ---- output and loss ---- */
    { id: 'o-number', part: 'out', from: ['goal'], when: r => r.goal === 'number', set: d => { d.ou = 'linear'; }, value: '1 number, no function', sort: 'math', notes: '6.3',
      why: 'You want a number. It may be large or negative, so nothing should squash it.', alt: 'Predict the logarithm when the answer is always positive.' },
    { id: 'o-horizon', part: 'out', from: ['goal', 'kind'], when: r => r.goal === 'seq' && r.kind === 'series', set: d => { d.ou = 'linear'; }, value: `${HORIZON} numbers, no function`, sort: 'habit', notes: '9.7',
      why: `One output for each of the next ${HORIZON} steps, all at once.`, alt: 'Predict one step and feed it back in: simple, but errors pile up.' },
    { id: 'o-two', part: 'out', from: ['goal'], when: r => r.goal === 'two', set: d => { d.ou = 'sigmoid'; }, value: '1 number, sigmoid', sort: 'math', notes: '6.3',
      why: 'Two classes need one number: the probability of "yes". A sigmoid keeps it between 0 and 1.', alt: 'Two outputs with softmax: the same model, written differently.' },
    { id: 'o-many', part: 'out', from: ['goal', 'k'], when: r => r.goal === 'many', set: d => { d.ou = 'softmax'; }, value: r => `${r.k} numbers, softmax`, sort: 'math', notes: '6.3',
      why: 'Exactly one class is right, so the probabilities must add up to 1. Softmax does that.', alt: 'Separate sigmoids, when "none of them" must be possible.' },
    { id: 'o-multi', part: 'out', from: ['goal', 'k'], when: r => r.goal === 'multi', set: d => { d.ou = 'sigmoid'; }, value: r => `${r.k} numbers, one sigmoid each`, sort: 'math', notes: '6.3',
      why: 'Several labels can be right at once. Each one gets its own yes-or-no probability.', alt: 'Never softmax here: it lets only one label win.' },
    { id: 'o-lm', part: 'out', from: ['goal', 'kind'], when: r => r.lm, set: d => { d.ou = 'softmax'; }, value: 'One score per word, softmax', sort: 'math', notes: '11.6',
      why: 'At every position the model gives a probability to each word that could come next.', alt: 'Sampling settings, such as temperature, change the text later.' },
    { id: 'o-vae', part: 'out', from: ['goal', 'px'], when: () => true, set: d => { d.ou = 'sigmoid'; }, value: 'One pixel each, sigmoid', sort: 'math', notes: '12.2',
      why: 'The output is a picture. Each pixel must lie between 0 (dark) and 1 (bright).', alt: 'No function, with squared error, for data that are not between 0 and 1.' },

    { id: 'c-huber', part: 'loss', from: ['goal', 'mess'], when: (r, d) => d.ou === 'linear' && r.mess === 'noisy', set: d => { d.lo = 'huber'; }, value: 'Huber loss', sort: 'habit', notes: '6.4',
      why: 'You have outliers. This loss is squared for small errors and only linear for large ones.', alt: 'Mean absolute error, which ignores the size of outliers even more.' },
    { id: 'c-mse', part: 'loss', from: ['goal'], when: (r, d) => d.ou === 'linear', set: d => { d.lo = 'mse'; }, value: 'Mean squared error', sort: 'habit', notes: '6.4',
      why: 'The standard loss for numbers. It punishes large errors most.', alt: 'Huber loss, if a few examples are far off.' },
    { id: 'c-elbo', part: 'loss', from: ['goal'], when: (r, d) => d.fam === 'vae', set: d => { d.lo = 'elbo'; }, value: 'Copy error + code penalty', sort: 'math', notes: '12.2',
      why: 'The first part asks for good copies. The second keeps the codes near a standard bell curve.', alt: 'Give the penalty less weight, if the copies stay blurry.' },
    { id: 'c-wbce', part: 'loss', from: ['goal', 'bal'], when: (r, d) => r.goal === 'two' && r.bal !== 'even', set: d => { d.lo = 'bce'; d.cw = 1; }, value: 'Cross-entropy with class weights', sort: 'thumb', notes: '4.14',
      why: 'One class is rare. Give its examples more weight, or the network learns to ignore it.', alt: 'Keep the plain loss and move the decision threshold.' },
    { id: 'c-wce', part: 'loss', from: ['goal', 'bal'], when: (r, d) => r.goal === 'many' && r.bal !== 'even', set: d => { d.lo = 'ce'; d.cw = 1; }, value: 'Cross-entropy with class weights', sort: 'thumb', notes: '4.14',
      why: 'Some classes are rare. Weights make each class count about the same.', alt: 'Show rare examples more often, in the training part only.' },
    { id: 'c-bce', part: 'loss', from: ['goal'], when: (r, d) => d.ou === 'sigmoid', set: d => { d.lo = 'bce'; }, value: 'Binary cross-entropy', sort: 'math', notes: '6.4',
      why: 'The partner of the sigmoid: it asks for a high probability on the right answer.', alt: 'Squared error also trains, but learns slowly when it is very wrong.' },
    { id: 'c-ce', part: 'loss', from: ['goal'], when: () => true, set: d => { d.lo = 'ce'; }, value: 'Cross-entropy', sort: 'math', notes: '6.4',
      why: 'The partner of softmax: it asks for a high probability on the right class.', alt: 'With wrong labels in the data, soften the targets a little (label smoothing).' },

    /* ---- init and norm ---- */
    { id: 'w-pre', part: 'init', from: ['pre'], when: (r, d) => d.fam === 'transfer' || d.fam === 'gpt', set: d => { d.ini = 'he'; }, value: 'The pretrained weights', sort: 'math', notes: '9.5',
      why: 'That is the point of a pretrained network. Only new layers start at random.', alt: 'Train the new layer alone first, so its early errors do not spoil the rest.' },
    { id: 'w-small', part: 'init', from: ['kind', 'n'], when: (r, d) => ['lm', 'enc', 'tst'].includes(d.fam), set: d => { d.ini = 'small'; }, value: 'Small random, spread 0.02', sort: 'habit', notes: '7.5',
      why: 'The usual start for transformers. Small weights keep the first attention scores calm.', alt: 'Xavier, which sets the spread from the layer sizes.' },
    { id: 'w-he', part: 'init', from: ['kind'], when: () => true, set: d => { d.ini = 'he'; }, value: 'He', sort: 'math', notes: '7.5',
      why: 'ReLU cuts half of the signal. He weights are a little larger, to make up for it.', alt: 'Xavier, if you switch to tanh or sigmoid.' },
    { id: 'n-pre', part: 'norm', from: ['pre'], when: (r, d) => d.fam === 'transfer' || d.fam === 'gpt', set: d => { d.nm = 'none'; }, value: 'As pretrained', sort: 'habit', notes: '9.5',
      why: 'Its normalization keeps the averages it learned before. Your batches are too small to replace them.', alt: 'Let them update, if all of the network trains on much data.' },
    { id: 'n-enc', part: 'norm', from: ['kind', 'n'], when: (r, d) => ['lm', 'enc', 'tst'].includes(d.fam), set: d => { d.nm = 'none'; }, value: 'Layer normalization, built in', sort: 'habit', notes: '7.5',
      why: 'Every transformer block has it. It works on one example alone, so the batch size does not matter.', alt: 'A simpler version without the mean (RMSNorm).' },
    { id: 'n-bn', part: 'norm', from: ['kind'], when: (r, d) => ['cnn', 'resnet', 'tiny', 'tcn', 'vae'].includes(d.fam) && r.side !== 8, set: d => { d.nm = 'bn'; }, value: 'Batch normalization', sort: 'habit', notes: '7.5',
      why: 'It keeps the signals of each layer at a steady scale, so convolutions train faster.', alt: 'Layer normalization, if your batches have fewer than 8 examples.' },
    { id: 'n-deep', part: 'norm', from: ['n'], when: (r, d) => d.fam === 'mlp' && d.layers.length > 2, set: d => { d.nm = 'bn'; }, value: 'Batch normalization', sort: 'thumb', notes: '7.5',
      why: 'With three hidden layers it steadies the signals between them.', alt: 'None, if training is smooth without it.' },
    { id: 'n-none', part: 'norm', from: ['kind'], when: () => true, set: d => { d.nm = 'none'; }, value: 'None', sort: 'thumb', notes: '7.5',
      why: 'The network has only a few layers. He weights and scaled inputs are enough.', alt: 'Add it if the loss jumps around or barely falls.' },

    /* ---- training ---- */
    { id: 'p-sgd', part: 'opt', from: ['kind', 'n'], when: (r, d) => d.fam === 'resnet' && r.n >= 100000, set: d => { d.op = 'mom'; d.wd = 1e-4; }, value: 'SGD with momentum 0.9', sort: 'thumb', notes: '7.6',
      why: 'The classic choice for large picture networks from scratch. It often ends a little better.', alt: 'AdamW, which needs less care with the learning rate.' },
    { id: 'p-adamw', part: 'opt', from: ['kind', 'pre'], when: (r, d) => ['transfer', 'gpt', 'lm', 'enc', 'tst'].includes(d.fam), set: d => { d.op = 'adamw'; d.wd = 0.01; }, value: 'AdamW', sort: 'habit', notes: '7.6',
      why: 'The usual choice for transformers and for pretrained networks. It shrinks the weights the right way.', alt: 'SGD with momentum, for the last bit of accuracy on pictures.' },
    { id: 'p-few', part: 'opt', from: ['n'], when: r => r.n < 10000, set: d => { d.op = 'adamw'; d.wd = 0.01; }, value: 'AdamW', sort: 'habit', notes: '7.6',
      why: 'Works well without much tuning. With few examples, its weight decay also helps against overfitting.', alt: 'Adam without weight decay.' },
    { id: 'p-adam', part: 'opt', from: ['n'], when: () => true, set: d => { d.op = 'adam'; d.wd = 0; }, value: 'Adam', sort: 'habit', notes: '7.6',
      why: 'It gives every weight its own step size and works well without much tuning.', alt: 'SGD with momentum, with a tuned schedule.' },
    { id: 'r-gpt', part: 'lr', from: ['pre', 'goal'], when: (r, d) => d.fam === 'gpt', set: d => { d.lr = 5e-5; d.bl = 5e-5; }, value: '0.00005', sort: 'thumb', notes: '11.8',
      why: 'A pretrained language model needs tiny steps, or it forgets what it knows.', alt: 'Try three times more and three times less.' },
    { id: 'r-transfer', part: 'lr', from: ['pre'], when: (r, d) => d.fam === 'transfer' && d.fz > 0, set: (d, r) => { d.lr = 1e-3; d.bl = r.kind === 'text' ? 2e-5 : 1e-5; }, value: r => `0.001 new, ${r.kind === 'text' ? '0.00002' : '0.00001'} old`, sort: 'thumb', notes: '9.5',
      why: 'The new layer must learn fast. The pretrained part gets steps 10 to 100 times smaller.', alt: 'One small rate for both, which is simpler and slower.' },
    { id: 'r-sgd', part: 'lr', from: ['kind', 'n'], when: (r, d) => d.op === 'mom', set: d => { d.lr = 0.05; }, value: '0.05', sort: 'thumb', notes: '7.6',
      why: 'SGD with momentum usually wants 0.01 to 0.1. Then test three times more and less.', alt: 'Raise it slowly in a short test, and stop before the loss explodes.' },
    { id: 'r-enc', part: 'lr', from: ['kind', 'n'], when: (r, d) => ['lm', 'enc', 'tst'].includes(d.fam), set: d => { d.lr = 3e-4; }, value: '0.0003', sort: 'thumb', notes: '7.6',
      why: 'Transformers are touchy at the start, so begin a little below the usual 0.001.', alt: 'Try 0.001 with a longer warm-up.' },
    { id: 'r-small', part: 'lr', from: ['n'], when: (r, d) => r.n < 10000 && !['transfer', 'resnet', 'vae'].includes(d.fam), set: d => { d.lr = 3e-3; }, value: '0.003', sort: 'thumb', notes: '7.6',
      why: 'The usual start for Adam is 0.001. A small network with few steps per epoch can take larger ones.', alt: 'Test 0.001 and 0.01, and look at the validation loss.' },
    { id: 'r-adam', part: 'lr', from: ['kind'], when: () => true, set: d => { d.lr = 1e-3; }, value: '0.001', sort: 'thumb', notes: '7.6',
      why: 'The usual start for Adam. Tune this before anything else: try 0.0003 and 0.003.', alt: 'Raise it slowly in a short test, and stop before the loss explodes.' },
    { id: 'd-warm', part: 'sched', from: ['kind', 'pre'], when: (r, d) => ['gpt', 'lm', 'enc', 'tst'].includes(d.fam) || (d.fam === 'transfer' && d.fz > 0), set: d => { d.sd = 'warm'; }, value: 'Warm up, then cosine', sort: 'habit', notes: '7.7',
      why: 'Start with tiny steps while the first gradients are wild, then slow down smoothly.', alt: 'Warm up, then a straight line down.' },
    { id: 'd-const', part: 'sched', from: ['n'], when: (r, d) => (d.fam === 'mlp' && r.n < 10000) || d.fz === 0, set: d => { d.sd = 'none'; }, value: 'Constant', sort: 'thumb', notes: '7.7',
      why: 'Training is short, and early stopping ends it. A schedule would add little.', alt: 'Cosine, once everything else works.' },
    { id: 'd-plat', part: 'sched', from: ['kind', 'n'], when: (r, d) => d.fam === 'mlp', set: d => { d.sd = 'plateau'; }, value: 'Cut when it stalls', sort: 'habit', notes: '7.7',
      why: 'You do not know yet how long training takes. Cut the rate when validation stops improving.', alt: 'Cosine, when you know the number of epochs.' },
    { id: 'd-cos', part: 'sched', from: ['kind'], when: () => true, set: d => { d.sd = 'cosine'; }, value: 'Cosine', sort: 'habit', notes: '7.7',
      why: 'Large steps first, tiny steps at the end. It has only one setting: the number of epochs.', alt: 'Cut the rate by 10 at a few fixed moments.' },
    { id: 'b-mem', part: 'batch', from: ['dev', 'kind'], when: (r, d) => ['gpt', 'lm'].includes(d.fam) || (d.fam === 'transfer' && r.dev !== 'server'), set: d => { d.bs = 16; }, value: '16', sort: 'thumb', notes: '7.2',
      why: 'The network is large, and every example in the batch needs memory. Double it if it fits.', alt: 'Add up the gradients of several small batches.' },
    { id: 'b-fine', part: 'batch', from: ['pre', 'n'], when: (r, d) => d.fam === 'transfer' && d.fz === 2, set: d => { d.bs = 64; }, value: '64', sort: 'thumb', notes: '7.2',
      why: 'Every layer trains, so every layer output stays in memory. Larger batches may not fit.', alt: '32 with half the learning rate, or 16-bit numbers to save memory.' },
    { id: 'b-few', part: 'batch', from: ['n'], when: r => r.n < 10000, set: d => { d.bs = 32; }, value: '32', sort: 'thumb', notes: '7.2',
      why: 'With few examples, small batches still give enough steps per epoch.', alt: '16 or 64: change the learning rate with it.' },
    { id: 'b-mid', part: 'batch', from: ['n'], when: r => r.n < 1000000, set: d => { d.bs = 128; }, value: '128', sort: 'thumb', notes: '7.2',
      why: 'Large enough to keep the machine busy, small enough to keep some useful noise.', alt: '64 or 256, whatever fits in memory.' },
    { id: 'b-big', part: 'batch', from: ['n'], when: () => true, set: d => { d.bs = 256; }, value: '256', sort: 'thumb', notes: '7.2',
      why: 'With a million examples, larger batches use the hardware better.', alt: 'Larger still, with a larger learning rate and a warm-up.' },

    { id: 'e-gpt', part: 'epochs', from: ['pre', 'goal'], when: (r, d) => d.fam === 'gpt', set: d => { d.ep = 3; }, value: 'About 3 epochs', sort: 'thumb', notes: '11.8',
      why: 'A pretrained language model learns your texts in a few passes. More passes make it repeat them.', alt: 'Stop by the number of steps, when you have very many texts.' },
    { id: 'e-few', part: 'epochs', from: ['n'], when: (r, d) => r.n < 1000 && d.fz == null, set: d => { d.ep = 300; }, value: 'Up to 300 epochs, stop early', sort: 'thumb', notes: '7.3',
      why: r => `One epoch has only ${Math.ceil(r.train / 32)} steps with so few examples, so many epochs are needed.`, alt: 'Fewer epochs with smaller batches.' },
    { id: 'e-some', part: 'epochs', from: ['n'], when: (r, d) => r.n < 3000 && d.fz == null, set: d => { d.ep = 100; }, value: 'Up to 100 epochs, stop early', sort: 'thumb', notes: '7.3',
      why: r => `One epoch has only ${Math.ceil(r.train / 32)} steps, so go through the data many times.`, alt: 'Watch the validation loss, and stop by hand.' },
    { id: 'e-mid', part: 'epochs', from: ['n'], when: r => r.n < 1000000, set: d => { d.ep = 30; }, value: 'Up to 30 epochs, stop early', sort: 'thumb', notes: '7.3',
      why: 'A few dozen passes are a common first try. Early stopping ends it when nothing improves.', alt: 'Double it, if the validation loss still falls at the end.' },
    { id: 'e-many', part: 'epochs', from: ['n'], when: () => true, set: d => { d.ep = 10; }, value: 'Up to 10 epochs', sort: 'thumb', notes: '7.3',
      why: 'With a million examples, one epoch already has thousands of steps.', alt: 'Count steps instead of epochs.' },

    { id: 'g-tiny', part: 'reg', from: ['px'], when: r => r.kind === 'image' && !r.vae && r.side <= 8, set: d => { d.do = 0.2; d.es = 1; }, value: 'Dropout 0.2, early stopping', sort: 'thumb', notes: '8.1',
      why: 'In an 8 × 8 picture, a shift by one pixel is a big change. Leave the pictures as they are.', alt: 'Weight decay, or fewer channels.' },
    { id: 'g-image', part: 'reg', from: ['kind', 'n'], when: r => r.kind === 'image' && !r.vae && r.n < 100000, set: d => { d.do = 0.2; d.aug = 1; d.es = 1; }, value: 'Changed copies, dropout 0.2, early stop', sort: 'habit', notes: '8.1',
      why: r => (r.side <= 28 ? 'Shift the pictures a little each time. Do not mirror them if that changes the answer (digits!).' : 'Shift, crop and mirror pictures each time, but only in ways that keep the answer true.'), alt: 'Stronger changes, or mixing two pictures.' },
    { id: 'g-few', part: 'reg', from: ['n'], when: (r, d) => r.n < 10000 && !['gpt', 'lm', 'vae'].includes(d.fam), set: d => { d.do = 0.2; d.es = 1; }, value: 'Dropout 0.2, weight decay, early stop', sort: 'habit', notes: '8.1',
      why: 'You have few examples, so the network could learn them by heart. Stop at the best validation loss.', alt: 'A smaller network, or more data. Data help most.' },
    { id: 'g-text', part: 'reg', from: ['goal'], when: (r, d) => ['gpt', 'lm', 'enc', 'tst'].includes(d.fam), set: d => { d.do = 0.1; d.es = 1; }, value: 'Dropout 0.1, weight decay, early stop', sort: 'habit', notes: '8.1',
      why: 'The usual light setting for transformers. Watch the validation loss and keep the best weights.', alt: 'No dropout, when you have far more data than weights.' },
    { id: 'g-many', part: 'reg', from: ['n'], when: () => true, set: d => { d.do = 0; d.es = 1; }, value: 'Early stopping', sort: 'thumb', notes: '8.1',
      why: 'Start light. Add dropout or weight decay only if training and validation drift apart.', alt: 'Dropout 0.1 to 0.3 in the widest layers.' },

    /* ---- judging ---- */
    { id: 't-time', part: 'split', from: ['kind', 'goal'], when: r => r.kind === 'series' && !cls(r), set: d => { d.sp = 'time'; }, value: 'By time: train, then validate, then test', sort: 'math', notes: '9.7',
      why: 'You predict the future, so test on the latest part. A random split would let it peek.', alt: 'Move the cut forward several times and average.' },
    { id: 't-cv', part: 'split', from: ['n'], when: r => r.n < 1000, set: d => { d.sp = 'cv'; }, value: 'Test 20%, the rest in 5 folds', sort: 'habit', notes: '3.5',
      why: 'So few examples make one validation score shaky. Average over five folds.', alt: 'Repeat the folds with new shuffles.' },
    { id: 't-group', part: 'split', from: ['kind', 'pre'], when: r => r.kind === 'series' || r.pre === 'far', set: d => { d.sp = 'group'; }, value: '70 / 15 / 15, whole sources together', sort: 'math', notes: '3.5',
      why: 'Keep all examples of one person, part or device on the same side. Else the test is too easy.', alt: 'Hold out one whole source at a time.' },
    { id: 't-big', part: 'split', from: ['n'], when: r => r.n >= 1000000, set: d => { d.sp = 'big'; }, value: '98 / 1 / 1', sort: 'thumb', notes: '3.5',
      why: 'One percent is still 10,000 examples, enough for a steady score.', alt: '90 / 5 / 5, when some classes are rare.' },
    { id: 't-std', part: 'split', from: ['n'], when: () => true, set: d => { d.sp = 'std'; }, value: '70 / 15 / 15, shuffled', sort: 'habit', notes: '3.5',
      why: 'Train on the first part, choose on the second, and look at the third only once.', alt: '5 folds, if training is quick.' },
    { id: 'm-rare', part: 'metric', from: ['goal', 'bal'], when: r => r.goal === 'two' && r.bal !== 'even', set: d => { d.me = 'ap'; }, value: 'Precision and recall', sort: 'math', notes: '4.4',
      why: r => `"Always no" is right ${r.bal === 'rare' ? '98' : '90'}% of the time and finds nothing. Count the hits and the false alarms.`, alt: 'Put a cost on each kind of error and add it up.' },
    { id: 'm-macro', part: 'metric', from: ['goal', 'bal'], when: r => r.goal === 'multi' || (r.goal === 'many' && r.bal !== 'even'), set: d => { d.me = 'f1'; }, value: 'F1 score, averaged over classes', sort: 'math', notes: '4.4',
      why: r => (r.goal === 'multi' ? 'Most labels are "no" most of the time, so plain accuracy looks too good.' : 'Every class counts the same, also the rare ones.'), alt: 'Show the score of each class on its own.' },
    { id: 'm-acc', part: 'metric', from: ['goal', 'bal'], when: cls, set: d => { d.me = 'acc'; }, value: 'Accuracy', sort: 'habit', notes: '4.4',
      why: 'The classes are about equally common, so the share of right answers is fair.', alt: 'Look at the table of mix-ups, too.' },
    { id: 'm-mae', part: 'metric', from: ['goal', 'mess'], when: (r, d) => d.ou === 'linear' && r.mess === 'noisy', set: d => { d.me = 'mae'; }, value: 'Mean absolute error', sort: 'habit', notes: '4.1',
      why: 'It is in the units of your answer, and a few outliers do not rule it.', alt: 'The median error, which ignores outliers.' },
    { id: 'm-rmse', part: 'metric', from: ['goal'], when: (r, d) => d.ou === 'linear', set: d => { d.me = 'rmse'; }, value: 'Root mean squared error', sort: 'habit', notes: '4.1',
      why: 'It is in the units of your answer, and it notices large errors.', alt: 'Mean absolute error, which is easier to explain.' },
    { id: 'm-ppl', part: 'metric', from: ['goal'], when: r => r.lm, set: d => { d.me = 'ppl'; }, value: 'Perplexity, and read the texts', sort: 'habit', notes: '11.7',
      why: 'It says how many words the model is choosing between. Low is good, but people must read the result.', alt: 'A test of the real task, scored by people or by rules.' },
    { id: 'm-gen', part: 'metric', from: ['goal'], when: () => true, set: d => { d.me = 'elbo'; }, value: 'Loss on held-out pictures, and look', sort: 'habit', notes: '12.2',
      why: 'No single number says whether a picture is good. Look at many samples.', alt: 'A distance between real and new pictures (FID).' },
    { id: 'z-forecast', part: 'base', from: ['kind', 'goal'], when: r => r.kind === 'series' && !cls(r), value: 'Last value; same as last season', sort: 'habit', notes: '9.7',
      why: 'Many forecasts lose to these two. If yours does, do not use it.', alt: 'Linear regression on the last steps.' },
    { id: 'z-text', part: 'base', from: ['kind', 'goal'], when: r => r.kind === 'text' && !r.lm, value: 'Naive Bayes on word counts', sort: 'habit', notes: '4.13',
      why: 'It trains in a second and is surprisingly good. The network must earn its cost.', alt: 'Logistic regression on weighted word counts.' },
    { id: 'z-lm', part: 'base', from: ['goal'], when: r => r.lm, value: 'Counts of word pairs', sort: 'habit', notes: '11.7',
      why: 'Which word follows which? A simple table of counts already gives a perplexity to beat.', alt: 'The pretrained model without any training.' },
    { id: 'z-gen', part: 'base', from: ['goal'], when: r => r.vae, value: 'Principal component analysis', sort: 'habit', notes: '5.4',
      why: 'It also squeezes a picture into a few numbers, with straight lines only. Your copies must be better.', alt: 'The average picture, as the lowest bar.' },
    { id: 'z-graph', part: 'base', from: ['kind'], when: r => r.kind === 'graph', value: 'Node counts + linear model', sort: 'habit', notes: '9.3',
      why: 'It ignores the links. If the graph network is not better, the links do not matter.', alt: 'Boosted trees on hand-made graph features.' },
    { id: 'z-image', part: 'base', from: ['kind'], when: r => r.kind === 'image', value: r => (r.goal === 'number' ? 'The mean; a linear model on pixels' : 'Most common class; a linear model on pixels'), sort: 'habit', notes: '4.13',
      why: 'If a network without hidden layers does as well, the problem is easier than you think.', alt: 'A frozen pretrained network with a linear model on top.' },
    { id: 'z-signal', part: 'base', from: ['kind'], when: r => r.kind === 'series', value: 'Mean and spread + linear model', sort: 'habit', notes: '4.13',
      why: 'Often the average and the spread of each signal already tell the classes apart.', alt: 'Boosted trees on a few hand-made features.' },
    { id: 'z-table', part: 'base', from: ['kind'], when: () => true, value: r => (r.goal === 'number' ? 'Linear regression, boosted trees' : 'Logistic regression, boosted trees'), sort: 'habit', notes: '4.13',
      why: 'Both train in seconds. The network is worth its trouble only if it beats them clearly.', alt: r => (r.goal === 'number' ? 'And the mean: every model must beat that.' : 'And the most common class: every model must beat that.') }
  ];
  // which pretrained network: by kind of data, then by device, speed and number of examples
  function bbOf(r) {
    if (r.kind === 'text') return r.lm ? 'gp' : 'db';
    return r.dev === 'phone' || r.speed === 'fast' ? 'rs' : r.dev === 'server' && r.n >= 10000 ? 'rf' : 'rn';
  }
  const call = (v, ...x) => (typeof v === 'function' ? v(...x) : v);
  function propose(a) {
    const r = resolve(a), d = { layers: [], act: 'relu', nm: 'none', do: 0, ou: 'linear', lo: 'mse', ini: 'he', op: 'adam', lr: 1e-3, bl: 1e-5, sd: 'none', bs: 32, wd: 0, cw: 0, aug: 0, es: 0, me: 'acc', sp: 'std', ep: 30 };
    const cards = PARTS.map(([part, title, color]) => {
      const R = RULES.find(q => q.part === part && q.when(r, d));
      if (R.set) R.set(d, r);
      return { part, title, color, rule: R.id, value: call(R.value, r, d), why: call(R.why, r, d), alt: call(R.alt, r, d), from: R.from.filter(id => visible(Q(id), a)), notes: R.notes, sort: R.sort, level: R.level };
    });
    delete d.fam; delete d.fz;
    return { d, cards, r };
  }
  // the title of a design: what it is, from its layers alone (it may have been edited)
  function familyName(d) {
    const has = t => d.layers.some(l => l.t === t), bb = d.layers.find(l => l.t === 'bb');
    return bb ? BACKBONES[bb.b].name + (bb.b === 'gp' ? '' : ' + new output layer') : has('vae') ? 'Variational autoencoder' : has('enc') ? 'Transformer' : has('gru') || has('lstm') ? 'Recurrent network' : has('gcn') ? 'Graph convolutional network'
      : has('res') ? 'Residual convolutional network' : has('conv') || has('sep') ? 'Convolutional network' : has('cv') ? 'Convolutions over time' : has('emb') ? 'Averaged word vectors' : has('fc') ? 'Multilayer perceptron' : 'Linear model';
  }

  /* ================= mistakes and repairs ================= */
  const insert = (d, i, L) => { const e = clone(d); e.layers.splice(i, 0, L); return e; };
  const drop1 = (d, i) => { const e = clone(d); e.layers.splice(i, 1); return e; };
  const setL = (d, i, o) => { const e = clone(d); Object.assign(e.layers[i], o); return e; };
  const put = (d, o) => Object.assign(clone(d), o);
  // example budgets for the check, not limits of a real product
  const BUDGET = { chip: { w: 256e3, a: 128e3, what: '256 KB for the weights and 128 KB of working memory' }, phone: { w: 200e6, a: 100e6, what: '200 MB for the weights and 100 MB of working memory' } };
  const TRAIN_MEM = { laptop: 8e9, server: 24e9, phone: 24e9, chip: 24e9 };   // where it is trained: phones and chips get theirs from a server
  const hidden = d => d.layers.filter(L => ['fc', 'conv', 'sep', 'cv', 'gcn', 'up'].includes(L.t));
  const SHAPE_FIX = {
    needvec: (d, i, c) => { const sh = c.rows[i].inp; return [sh.k === 'grid' ? (size(sh) <= 2048 ? 'Flatten the maps first' : 'Average over the picture first') : 'Average over the positions first', insert(d, i, T0(sh.k === 'grid' && size(sh) <= 2048 ? 'flat' : 'gap'))]; },
    ids: (d, i) => ['Add an embedding before it', insert(d, i, { t: 'emb', n: 32 })],
    heads: (d, i, c) => { const f = c.rows[i].inp.d[1]; let h = Math.min(d.layers[i].h, f); while (f % h) h--; return [`Use ${h} head${h > 1 ? 's' : ''}`, setL(d, i, { h })]; },
    gridsize: (d, i) => { const n = d.layers[i].n * d.layers[i].h ** 2, p = d.layers[i - 1]; return [`Give the layer before it ${num(n)} outputs`, p && p.t === 'fc' ? setL(d, i - 1, { n }) : insert(d, i, fc(n))]; },
    outsize: (d, i) => ['Flatten before the output layer', insert(d, i, T0('flat'))],
    lmvec: (d, i, c) => { const j = c.rows.findIndex(x => x.out && x.out.k === 'vec'); return ['Remove the layer that dropped the positions', drop1(d, j)]; },
    bbfirst: (d, i) => ['Remove it', drop1(d, i)], bbkind: (d, i) => ['Remove it', drop1(d, i)]
  };
  const usualPair = r => PAIRS[goalOf(r)][0];
  // each lint: test(r, d, c) → false or { at: layer index or null, text }, fix(r, d, c, hit) → [label, new design]
  const LINTS = [
    { id: 'shape', level: 'bad', title: 'The shapes do not fit', notes: '9.1',
      test: (r, d, c) => !c.ok && { at: c.broken, text: c.rows[c.broken].err.msg },
      fix: (r, d, c, h) => (SHAPE_FIX[c.rows[h.at].err.id] || ((e, i) => ['Remove this layer', drop1(e, i)]))(d, h.at, c) },
    { id: 'pair', level: 'bad', title: 'Output and loss do not match', notes: '6.4',
      test: (r, d) => { const P = PAIRS[goalOf(r)]; if (P.some(p => p[0] === d.ou && p[1] === d.lo)) return false;
        const text = r.goal === 'multi' && d.ou === 'softmax' ? 'Softmax makes the labels compete, but several can be right at once.' : r.goal === 'many' && d.ou === 'sigmoid' ? 'Separate sigmoids do not add up to 1, but exactly one class is right.'
          : d.ou === 'softmax' && d.lo === 'mse' ? 'Squared error after softmax learns very slowly when the network is sure and wrong.' : !['linear', 'softmax', 'sigmoid'].includes(d.ou) ? '' : P[0][0] === 'linear' && d.ou !== 'linear' ? `A ${OUTS[d.ou]} squeezes the answer between 0 and 1, but you want a plain number.`
            : P[0][0] !== 'linear' && d.ou === 'linear' ? `You want probabilities, but nothing turns the scores into probabilities.` : `${LOSSES[d.lo][0].toUpperCase() + LOSSES[d.lo].slice(1)} does not fit ${d.ou === 'linear' ? 'a plain number' : 'a ' + d.ou + ' output'} here.`;
        return { at: d.layers.length, text }; },
      fix: (r, d) => { const p = PAIRS[goalOf(r)].find(q => q[0] === d.ou) || usualPair(r); return [`Use ${p[0] === 'linear' ? 'a plain output' : p[0]} with ${LOSSES[p[1]]}`, put(d, { ou: p[0], lo: p[1] })]; } },
    { id: 'linear', level: 'bad', title: 'No activation function', notes: '6.3',
      test: (r, d) => d.act === 'none' && hidden(d).length > 0 && !d.layers.some(L => ['gru', 'lstm', 'enc', 'res', 'bb'].includes(L.t)) && { at: d.layers.findIndex(hasAct), text: 'Without a bend between them, all these layers together are only one linear layer.' },
      fix: (r, d) => ['Use ReLU', put(d, { act: 'relu' })] },
    { id: 'zeros', level: 'bad', title: 'All weights start at zero', notes: '7.5',
      test: (r, d) => d.ini === 'zeros' && { at: null, text: 'Hidden units that start the same stay the same. They never learn different features.' },
      fix: (r, d) => { const v = d.act === 'tanh' || d.act === 'sigmoid' ? 'xavier' : 'he'; return [`Use ${v === 'he' ? 'He' : 'Xavier'} weights`, put(d, { ini: v })]; } },
    { id: 'nopos', level: 'warn', title: 'The order of the steps is lost', notes: '11.4',
      test: (r, d) => { const e = d.layers.findIndex(L => L.t === 'enc'); return e >= 0 && !d.layers.slice(0, e).some(L => ['pos', 'gru', 'lstm', 'cv', 'bb'].includes(L.t)) && { at: e, text: 'Attention treats the input as an unordered set. "Dog bites man" and "man bites dog" look the same.' }; },
      fix: (r, d, c, h) => ['Add positions before it', insert(d, h.at, T0('pos'))] },
    { id: 'vanish', level: 'warn', title: 'Gradients will fade', notes: '7.4',
      test: (r, d) => (d.act === 'sigmoid' || d.act === 'tanh') && d.nm === 'none' && hidden(d).length >= (d.act === 'sigmoid' ? 3 : 5) && { at: d.layers.findIndex(hasAct), text: d.act === 'sigmoid' ? `The slope of a sigmoid is at most 0.25. After ${hidden(d).length} layers the first one hardly learns.` : `Tanh flattens for large inputs. Through ${hidden(d).length} layers, the gradient can fade.` },
      fix: (r, d) => ['Use ReLU with He weights', put(d, { act: 'relu', ini: 'he' })] },
    { id: 'init', level: 'warn', title: 'Starting weights do not match', notes: '7.5',
      test: (r, d) => { const s = d.act === 'sigmoid' || d.act === 'tanh', rel = d.act === 'relu' || d.act === 'leaky'; if (!hidden(d).length || d.layers.some(L => ['enc', 'bb'].includes(L.t))) return false;
        return (s && d.ini === 'he' && { at: null, text: `He weights are made for ReLU. With ${NAME_ACT[d.act]} they push the units to the flat ends.` }) || (rel && (d.ini === 'xavier' || d.ini === 'small') && hidden(d).length >= 4 && d.nm === 'none' && { at: null, text: `${d.ini === 'small' ? 'These small' : 'Xavier'} weights are too small for ReLU. The signal shrinks in each of the ${hidden(d).length} layers.` }); },
      fix: (r, d) => (d.act === 'sigmoid' || d.act === 'tanh' ? ['Use Xavier weights', put(d, { ini: 'xavier' })] : ['Use He weights', put(d, { ini: 'he' })]) },
    { id: 'deep', level: 'warn', title: 'Deep, with nothing to help it', notes: '7.4',
      test: (r, d) => hidden(d).length >= 7 && d.nm === 'none' && !d.layers.some(L => L.t === 'res') && { at: null, text: `${hidden(d).length} hidden layers in a row, without normalization or shortcuts. Such networks are hard to train.` },
      fix: (r, d) => ['Add batch normalization', put(d, { nm: 'bn' })] },
    { id: 'smooth', level: 'warn', title: 'Too many graph layers', notes: '9.3',
      test: (r, d) => d.layers.filter(L => L.t === 'gcn').length > 4 && { at: d.layers.findIndex(L => L.t === 'gcn'), text: 'Each layer averages the neighbors again. After many layers, the nodes can all look alike.' },
      fix: (r, d) => { const e = clone(d); let k = 0; e.layers = e.layers.filter(L => L.t !== 'gcn' || ++k <= 2); return ['Keep two of them', e]; } },
    { id: 'frozenpre', level: 'warn', title: 'Start from a pretrained network', notes: '9.5',
      test: (r, d) => r.pretrained && r.n < 10000 && !d.layers.some(L => L.t === 'bb') && { at: null, text: `You have ${num(r.n)} examples and may use a pretrained network. Starting from zero throws that away.` },
      fix: (r, d) => { const p = proposeR(r); return [`Start from ${BACKBONES[p.layers[0].b].name}`, p]; } },
    { id: 'over', level: 'warn', title: 'Far more weights than examples', notes: '8.1',
      test: (r, d, c) => c.ok && c.trainable > 20 * r.train && !(d.do > 0) && !(d.wd > 0) && !d.es && { at: null, text: `${human(c.trainable)} weights for ${num(r.train)} training examples, and nothing stops it from learning them by heart.` },
      fix: (r, d) => ['Add early stopping, dropout and weight decay', put(d, { es: 1, do: Math.max(d.do, 0.2), wd: Math.max(d.wd, 0.01), op: d.op === 'adam' ? 'adamw' : d.op })] },
    { id: 'heavy', level: 'warn', title: 'One layer holds almost everything', notes: '9.1',
      test: (r, d, c) => { if (!c.ok || r.kind !== 'image' || r.vae) return false; const i = c.rows.findIndex((x, j) => x.t === 'fc' && j && d.layers[j - 1].t === 'flat' && x.p > 0.8 * c.trainable && x.p > 5e5); return i >= 0 && { at: i, text: `The dense layer after Flatten has ${human(c.rows[i].p)} weights, ${Math.round(100 * c.rows[i].p / c.trainable)}% of the network.` }; },
      fix: (r, d, c, h) => { const e = clone(d); e.layers[h.at - 1] = T0('gap'); return ['Average instead of flatten', e]; } },
    { id: 'lrhigh', level: 'warn', title: 'Learning rate too high', notes: '7.6',
      test: (r, d) => d.layers.length > 0 && ((d.op === 'adam' || d.op === 'adamw') ? d.lr > 0.01 : d.lr > 0.5) && { at: null, text: `${d.lr} is a very large step for ${OPTS[d.op]}. The loss will probably jump or explode.` },
      fix: (r, d) => { const v = d.op === 'adam' || d.op === 'adamw' ? 0.001 : 0.05; return [`Use ${v}`, put(d, { lr: v })]; } },
    { id: 'forget', level: 'warn', title: 'The pretrained part will forget', notes: '9.5',
      test: (r, d) => d.layers[0] && d.layers[0].t === 'bb' && d.layers[0].f > 0 && d.bl > 1e-4 && { at: 0, text: `A learning rate of ${d.bl} wipes out what the pretrained network knows.` },
      fix: (r, d) => ['Use 0.00001 there', put(d, { bl: 1e-5 })] },
    { id: 'bnbatch', level: 'warn', title: 'Batch too small for batch normalization', notes: '7.5',
      test: (r, d) => d.bs < 8 && ((d.nm === 'bn' && d.layers.some(hasNorm)) || d.layers.some(L => L.t === 'res')) && { at: null, text: `The mean of ${d.bs} example${d.bs > 1 ? 's' : ''} is mostly noise.` },
      fix: (r, d) => (d.layers.some(L => L.t === 'res') ? ['Use batches of 32', put(d, { bs: 32 })] : ['Use layer normalization', put(d, { nm: 'ln' })]) },
    { id: 'fullbatch', level: 'warn', title: 'Batch larger than the training set', notes: '7.2',
      test: (r, d) => d.bs > r.train && { at: null, text: `You have ${num(r.train)} training examples. Every epoch would be one single step.` },
      fix: (r, d) => { const v = [32, 16, 8].find(b => b <= r.train); return [`Use ${v}`, put(d, { bs: v })]; } },
    { id: 'drop', level: 'warn', title: 'Too much dropout', notes: '8.1',
      test: (r, d) => d.do > 0.5 && { at: null, text: `Dropping ${Math.round(100 * d.do)}% of the units leaves too little signal to learn from.` },
      fix: (r, d) => ['Use 0.2', put(d, { do: 0.2 })] },
    { id: 'acc', level: 'warn', title: 'Accuracy hides the rare class', notes: '4.4',
      test: (r, d) => cls(r) && r.bal !== 'even' && d.me === 'acc' && { at: null, text: `A model that never finds the rare class can still be right ${r.bal === 'rare' ? '98' : '90'}% of the time.` },
      fix: (r, d) => (r.goal === 'two' ? ['Use precision and recall', put(d, { me: 'ap' })] : ['Use the averaged F1 score', put(d, { me: 'f1' })]) },
    { id: 'peek', level: 'bad', title: 'The test set leaks the future', notes: '9.7',
      test: (r, d) => r.kind === 'series' && !cls(r) && d.sp !== 'time' && { at: null, text: 'A random split puts later moments into training. The score will look too good.' },
      fix: (r, d) => ['Split by time', put(d, { sp: 'time' })] },
    { id: 'budget', level: 'warn', title: 'Too large for the device', notes: '9.9',
      test: (r, d, c) => { const B = BUDGET[r.dev]; if (!B || !c.ok) return false; const w = c.mem8 > B.w, m = c.peak > B.a; return (w || m) && { at: null, text: `${w ? bytes(c.mem8) + ' of weights' : bytes(c.peak) + ' of working memory'}, even with 1 byte per number. This lab's example ${r.dev === CHIP ? 'chip' : 'phone'} has ${B.what}.` }; },
      fix: (r, d, c) => { const p = proposeR(r); return ['Take the proposed layers', put(d, { layers: p.layers, nm: p.nm, act: p.act, ini: p.ini })]; } },
    { id: 'trainmem', level: 'warn', title: 'Training may not fit in memory', notes: '7.2',
      test: (r, d, c) => c.ok && c.trainMem > TRAIN_MEM[r.dev] && { at: null, text: `One step needs at least ${bytes(c.trainMem)}. This lab assumes ${bytes(TRAIN_MEM[r.dev])}.` },
      fix: (r, d, c) => { let b = d.bs; while (b > 1 && c.trainMem - 4 * (d.bs - b) * c.kept > TRAIN_MEM[r.dev]) b >>= 1; return c.trainMem - 4 * (d.bs - b) * c.kept > TRAIN_MEM[r.dev] ? ['Take the proposed layers', put(d, { layers: proposeR(r).layers })] : [`Use batches of ${b}`, put(d, { bs: b })]; } }
  ];
  const proposeR = r => propose(Object.assign({}, START, Object.fromEntries(QUESTIONS.map(q => [q.id, String(r[q.id])])))).d;
  function check(a, d) {
    const c = compute(a, d), out = [];
    for (const L of LINTS) { const hit = L.test(c.r, d, c); if (hit) { const [label, next] = L.fix(c.r, d, c, hit); out.push({ id: L.id, level: L.level, title: L.title, notes: L.notes, at: hit.at, text: hit.text, fix: label, next }); } }
    return out;
  }

  /* ================= settings the student can change ================= */
  const OPTS = { adam: 'Adam', adamw: 'AdamW', mom: 'SGD with momentum', sgd: 'SGD' };
  const CHOICES = {
    act: Object.entries(NAME_ACT), nm: [['none', 'none'], ['bn', 'batch'], ['ln', 'layer']], ou: [['linear', 'none'], ['sigmoid', 'sigmoid'], ['softmax', 'softmax']], lo: Object.entries(LOSSES),
    ini: [['he', 'He'], ['xavier', 'Xavier'], ['small', 'small random'], ['zeros', 'zeros']], op: Object.entries(OPTS), sd: [['none', 'constant'], ['cosine', 'cosine'], ['warm', 'warm-up + cosine'], ['plateau', 'cut when it stalls']],
    me: [['acc', 'accuracy'], ['f1', 'averaged F1 score'], ['ap', 'precision and recall'], ['rmse', 'root mean squared error'], ['mae', 'mean absolute error'], ['ppl', 'perplexity'], ['elbo', 'held-out loss']],
    sp: [['std', '70 / 15 / 15'], ['cv', '5 folds'], ['time', 'by time'], ['group', 'whole sources'], ['big', '98 / 1 / 1']]
  };
  const NUMS = { do: [0, 0.1, 0.2, 0.3, 0.5, 0.7], lr: [1e-5, 5e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.05, 0.1, 0.3, 1], bl: [1e-6, 1e-5, 2e-5, 5e-5, 1e-4, 1e-3], bs: [1, 2, 4, 8, 16, 32, 64, 128, 256, 512], wd: [0, 1e-4, 1e-3, 0.01, 0.1], ep: [3, 10, 30, 50, 100, 300] };
  const WIDTHS = [1, 2, 4, 8, 16, 32, 48, 64, 128, 256, 512, 1024];
  const metricsFor = r => { const g = goalOf(r); return g === 'lm' ? ['ppl'] : g === 'vae' ? ['elbo'] : g === 'number' || g === 'seq' ? ['rmse', 'mae'] : g === 'two' ? ['acc', 'ap', 'f1'] : ['acc', 'f1']; };

  /* ================= link parameters ================= */
  const layerToken = L => (L.t === 'bb' ? `bb${L.b}.${L.f}` : L.t + Object.keys(LAYERS[L.t].args).map(k => L[k]).join('.'));
  function parseLayer(s) {
    let m = /^bb([a-z]{2})\.([012])$/.exec(s);
    if (m) return BACKBONES[m[1]] ? { t: 'bb', b: m[1], f: +m[2] } : null;
    m = /^([a-z]+)([\d.]*)$/.exec(s);
    if (!m || !LAYERS[m[1]] || m[1] === 'bb') return null;
    const L = { t: m[1] }, keys = Object.entries(LAYERS[m[1]].args), v = m[2] ? m[2].split('.').map(Number) : [];
    if (v.length !== keys.length) return null;
    for (let i = 0; i < keys.length; i++) { const [, [, lo, hi]] = keys[i]; if (!Number.isInteger(v[i]) || v[i] < lo || v[i] > hi) return null; L[keys[i][0]] = v[i]; }
    if (L.k != null && L.t !== 'pool' && L.k % 2 === 0) return null;
    return L;
  }
  const DKEYS = ['act', 'nm', 'do', 'ou', 'lo', 'ini', 'op', 'lr', 'bl', 'sd', 'bs', 'wd', 'cw', 'aug', 'es', 'me', 'sp', 'ep'];
  function toLink(a, d) {
    const o = {};
    QUESTIONS.forEach(q => { if (visible(q, a)) o[q.id] = a[q.id]; });
    o.net = d.layers.length ? d.layers.map(layerToken).join('-') : 'none';
    DKEYS.forEach(k => (o[k] = d[k]));
    return o;
  }
  function fromLink(o) {
    const a = tidy(Object.fromEntries(QUESTIONS.filter(q => o[q.id] != null).map(q => [q.id, String(o[q.id])]))), p = propose(a).d, d = clone(p);
    if (o.net === 'none') d.layers = [];
    else if (o.net) { const ls = String(o.net).split('-').map(parseLayer); if (ls.length <= MAX_LAYERS && ls.every(Boolean)) d.layers = ls; }
    DKEYS.forEach(k => {
      if (o[k] == null) return;
      if (CHOICES[k]) { if (CHOICES[k].some(c => c[0] === String(o[k]))) d[k] = String(o[k]); }
      else if (k === 'cw' || k === 'aug' || k === 'es') d[k] = +o[k] ? 1 : 0;
      else if (NUMS[k].includes(+o[k])) d[k] = +o[k];
    });
    return { a, d };
  }
  const sameDesign = (a, d, e) => JSON.stringify(toLink(a, d)) === JSON.stringify(toLink(a, e));

  /* ================= PyTorch code ================= */
  const T_ACT = { relu: 'nn.ReLU()', leaky: 'nn.LeakyReLU(0.01)', gelu: 'nn.GELU()', tanh: 'nn.Tanh()', sigmoid: 'nn.Sigmoid()', none: 'nn.Identity()' };
  function toTorch(a, d) {
    const c = compute(a, d), r = c.r; if (!c.ok) return null;
    const g = goalOf(r), imp = ['import torch', 'from torch import nn'], cls0 = [], init = [], fwd = [], vae = d.layers.some(L => L.t === 'vae');
    const cnt = {}, id = t => { cnt[t] = (cnt[t] || 0) + 1; return t + cnt[t]; };
    const line = (s, sh) => fwd.push([s, sh ? '# ' + shapeText(sh) : '']);
    const norm = (L, sh) => (d.nm === 'none' || !hasNorm(L) ? null : sh.k === 'grid' ? (d.nm === 'bn' ? `nn.BatchNorm2d(${L.n})` : `nn.GroupNorm(1, ${L.n})`) : d.nm === 'bn' ? `nn.BatchNorm1d(${L.n})` : `nn.LayerNorm(${L.n})`);
    const swap = (call, on) => (on ? `${call}(x.transpose(1, 2)).transpose(1, 2)` : `${call}(x)`);
    const useAct = d.layers.some(L => hasAct(L)), useDrop = d.do > 0 && (d.layers.some(dropAfter) || headDrop(d));
    c.rows.forEach((row, i) => {
      const L = row.L, sh = row.inp, F = sh.d[sh.d.length - 1];
      const tail = nm => {   // normalization, activation and dropout of a hidden layer
        const n = norm(L, row.out), one = row.out.k === 'seq' || row.out.k === 'graph';
        if (n) { init.push(`self.${nm}_norm = ${n}`); line(`x = ${swap(`self.${nm}_norm`, d.nm === 'bn' && one)}`); }
        if (hasAct(L)) line(`x = self.${d.do > 0 && dropAfter(L) ? 'drop(self.act(x))' : 'act(x)'}`);
      };
      if (L.t === 'fc') { const nm = id('dense'); init.push(`self.${nm} = nn.Linear(${F}, ${L.n})`); line(`x = self.${nm}(x)`, row.out); tail(nm); }
      else if (L.t === 'conv') { const nm = id('conv'); init.push(`self.${nm} = nn.Conv2d(${sh.d[0]}, ${L.n}, kernel_size=${L.k}, stride=${L.s}, padding=${L.k >> 1})`); line(`x = self.${nm}(x)`, row.out); tail(nm); }
      else if (L.t === 'sep') { const nm = id('light'); init.push(`self.${nm}_each = nn.Conv2d(${sh.d[0]}, ${sh.d[0]}, kernel_size=${L.k}, stride=${L.s}, padding=${L.k >> 1}, groups=${sh.d[0]})`, `self.${nm}_mix = nn.Conv2d(${sh.d[0]}, ${L.n}, kernel_size=1)`); line(`x = self.${nm}_mix(self.${nm}_each(x))`, row.out); tail(nm); }
      else if (L.t === 'res') { const nm = id('block'); init.push(`self.${nm} = ResidualBlock(${sh.d[0]}, ${L.n}, stride=${L.s}, act=${T_ACT[d.act]})`); line(`x = self.${nm}(x)`, row.out); }
      else if (L.t === 'pool') { const nm = id('pool'); init.push(`self.${nm} = nn.MaxPool${sh.k === 'grid' ? 2 : 1}d(${L.k})`); line(`x = ${swap(`self.${nm}`, sh.k === 'seq')}`, row.out); }
      else if (L.t === 'gap') line(sh.k === 'grid' ? 'x = x.mean(dim=(2, 3))' : 'x = x.mean(dim=1)', row.out);
      else if (L.t === 'flat') line('x = x.flatten(1)', row.out);
      else if (L.t === 'emb') { const nm = id('embed'); init.push(`self.${nm} = nn.Embedding(${r.vocab}, ${L.n})`); line(`x = self.${nm}(x)`, row.out); }
      else if (L.t === 'pos') { const nm = id('positions'); init.push(`self.${nm} = nn.Parameter(0.02 * torch.randn(1, ${sh.d[0]}, ${sh.d[1]}))`); line(`x = x + self.${nm}[:, :x.size(1)]`, row.out); }
      else if (L.t === 'enc') {
        const nm = id('block'); init.push(`self.${nm} = nn.TransformerEncoderLayer(${sh.d[1]}, nhead=${L.h}, dim_feedforward=${4 * sh.d[1]}, dropout=${d.do}, activation="gelu", batch_first=True, norm_first=True)`);
        if (g === 'lm' && cnt.block === 1) line('mask = nn.Transformer.generate_square_subsequent_mask(x.size(1)).to(x.device)  # no peeking ahead');
        line(`x = self.${nm}(x${g === 'lm' ? ', src_mask=mask, is_causal=True' : ''})`, row.out);
      } else if (L.t === 'ln') { const nm = id('norm'); init.push(`self.${nm} = nn.LayerNorm(${F})`); line(`x = self.${nm}(x)`, row.out); }
      else if (L.t === 'gru' || L.t === 'lstm') { const nm = id(L.t); init.push(`self.${nm} = nn.${L.t.toUpperCase()}(${F}, ${L.n}, batch_first=True)`); line(`x, _ = self.${nm}(x)`, row.out); }
      else if (L.t === 'last') line('x = x[:, -1]', row.out);
      else if (L.t === 'cv') { const nm = id('conv'); init.push(`self.${nm} = nn.Conv1d(${F}, ${L.n}, kernel_size=${L.k}, stride=${L.s}, padding=${L.k >> 1})`); line(`x = ${swap(`self.${nm}`, true)}`, row.out); tail(nm); }
      else if (L.t === 'gcn') { const nm = id('graph'); init.push(`self.${nm} = nn.Linear(${F}, ${L.n})`); line(`x = self.${nm}(links @ x)`, row.out); tail(nm); }
      else if (L.t === 'vae') { const nm = id('code'); init.push(`self.${nm} = nn.Linear(${F}, ${2 * L.z})  # a mean and a log variance for each number of the code`); line(`mean, logvar = self.${nm}(x).chunk(2, dim=1)`); line('x = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)', row.out); }
      else if (L.t === 'grid') line(`x = x.view(-1, ${L.n}, ${L.h}, ${L.h})`, row.out);
      else if (L.t === 'up') { const nm = id('up'); init.push(`self.${nm} = nn.ConvTranspose2d(${sh.d[0]}, ${L.n}, kernel_size=4, stride=2, padding=1)`); line(`x = self.${nm}(x)`, row.out); tail(nm); }
      else if (L.t === 'bb') {
        const B = BACKBONES[L.b];
        if (B.lib === 'torchvision') {
          imp.push('import torchvision');
          init.push(`self.backbone = torchvision.models.${{ rs: 'mobilenet_v3_small', rn: 'resnet18', rf: 'resnet50' }[L.b]}(weights="IMAGENET1K_V1")`, `self.backbone.${L.b === 'rs' ? 'classifier' : 'fc'} = nn.Identity()  # take off the old output layer`);
        } else { const cl = L.b === 'gp' ? 'AutoModelForCausalLM' : 'AutoModel'; imp.push(`from transformers import ${cl}`); init.push(`self.backbone = ${cl}.from_pretrained("${L.b === 'gp' ? 'gpt2' : 'distilbert-base-uncased'}")`); }
        if (L.f < 2) init.push('self.backbone.requires_grad_(False)  # frozen');
        if (L.f === 1) init.push(`self.backbone.${{ rs: 'features[9:]', rn: 'layer4', rf: 'layer4', db: 'transformer.layer[-1]', gp: 'transformer.h[-1]' }[L.b]}.requires_grad_(True)  # ${B.lastName} may change`);
        line(`x = self.backbone(x)${{ db: '.last_hidden_state', gp: '.logits' }[L.b] || ''}`, row.out);
      } else if (L.t === 'out' && !row.builtin) {
        if (headDrop(d)) line('x = self.drop(x)');
        init.push(row.conv ? `self.out = nn.Conv2d(${sh.d[0]}, ${r.ch}, kernel_size=3, padding=1)` : `self.out = nn.Linear(${F}, ${L.n || units(r, d)})`);
        line(`x = self.out(x)${g === 'vae' && !row.conv ? `.view(-1, ${r.ch}, ${r.side}, ${r.side})` : ''}`, row.out);
      }
    });
    if (useAct) init.push(`self.act = ${T_ACT[d.act]}`);
    if (useDrop) init.push(`self.drop = nn.Dropout(${d.do})`);
    // which functions PyTorch puts inside the loss, and which must be in the network
    const inLoss = (d.ou === 'softmax' && d.lo === 'ce') || (d.ou === 'sigmoid' && (d.lo === 'bce' || d.lo === 'elbo')) || d.ou === 'linear';
    if (!inLoss) line(d.ou === 'softmax' ? 'x = torch.softmax(x, dim=-1)' : 'x = torch.sigmoid(x)');
    const single = (g === 'number' || g === 'two') && c.rows[c.rows.length - 1].out.d[0] === 1;
    if (single) line('x = x.squeeze(1)', S('vec', 1));
    if (single) fwd[fwd.length - 1][1] = '# one number per example';
    if (d.layers.some(L => L.t === 'res')) cls0.push(`class ResidualBlock(nn.Module):
    def __init__(self, c_in, c_out, stride, act):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(c_out)
        self.act = act
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:  # the shortcut must change its shape too
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        y = self.act(self.norm1(self.conv1(x)))
        return self.act(self.norm2(self.conv2(y)) + self.shortcut(x))
`);
    const w = Math.max(...fwd.map(([s, k]) => (k ? s.length : 0)));
    const bb = d.layers[0] && d.layers[0].t === 'bb' ? d.layers[0] : null, graph = r.kind === 'graph';
    const gin = graph ? 'x, links' : 'x';
    const out = [`# ${familyName(d)}: ${num(c.params)} weights${c.frozen ? `, ${num(c.trainable)} of them trainable` : ''}`, imp.join('\n'), '', ...(cls0.length ? ['', ...cls0] : []), '', 'class Net(nn.Module):', '    def __init__(self):', '        super().__init__()', ...init.map(s => '        ' + s), '',
      `    def forward(self, ${gin}):${graph ? '  # links: the normalized link matrix of each graph' : ''}`, `        # one example comes in as ${shapeText(c.input)}`, ...fwd.map(([s, k]) => '        ' + (k ? s.padEnd(w) + '  ' + k : s)), `        return x${vae ? ', mean, logvar' : ''}`];
    if (bb && BACKBONES[bb.b].lib === 'torchvision') out.push('', '    def train(self, mode=True):', '        super().train(mode)', '        self.backbone.eval()  # keep the running averages of its batch normalization', '        return self');
    out.push('', '', 'model = Net()');
    if (!bb) {
      const W = { he: 'nn.init.kaiming_normal_(m.weight, nonlinearity="relu")', xavier: 'nn.init.xavier_uniform_(m.weight)', small: 'nn.init.normal_(m.weight, std=0.02)', zeros: 'nn.init.zeros_(m.weight)' }[d.ini];
      if (d.layers.length) out.push('for m in model.modules():  # starting weights', `    if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):`, `        ${W}`, '        if m.bias is not None:', '            nn.init.zeros_(m.bias)');
    }
    const lossLine = { ce: 'nn.CrossEntropyLoss(%)', bce: d.ou === 'sigmoid' && inLoss ? 'nn.BCEWithLogitsLoss(%)' : d.ou === 'linear' ? 'nn.BCEWithLogitsLoss(%)' : 'nn.BCELoss()', mse: 'nn.MSELoss()', mae: 'nn.L1Loss()', huber: 'nn.HuberLoss()' }[d.lo];
    out.push('');
    if (d.lo === 'elbo') out.push('def loss_fn(output, x):', '    picture, mean, logvar = output', '    copy = nn.functional.binary_cross_entropy_with_logits(picture, x, reduction="sum")  # includes the sigmoid', '    code = -0.5 * torch.sum(1 + logvar - mean ** 2 - logvar.exp())', '    return (copy + code) / x.size(0)');
    else {
      const two = d.lo === 'bce', share = r.bal === 'rare' ? 0.02 : 0.1;
      const weights = d.cw && cls(r) ? (two && d.ou !== 'softmax' ? [`# replace by (number of "no") / (number of "yes") in your training data`, `pos_weight = torch.tensor(${((1 - share) / share).toFixed(1)})`] : !two && d.lo === 'ce' ? ['# replace by n / (K * n_c), where n_c counts class c in your training data', `class_weight = torch.ones(${units(r, d)})`] : []) : [];
      const arg = weights.length ? (two ? 'pos_weight=pos_weight' : 'weight=class_weight') : '';
      out.push(...weights, `loss_fn = ${lossLine.replace('%', arg)}${inLoss && d.ou !== 'linear' ? `  # includes the ${d.ou}` : ''}`);
    }
    const O = { adam: ['Adam', d.wd ? `, weight_decay=${d.wd}` : ''], adamw: ['AdamW', `, weight_decay=${d.wd}`], mom: ['SGD', `, momentum=0.9${d.wd ? `, weight_decay=${d.wd}` : ''}`], sgd: ['SGD', d.wd ? `, weight_decay=${d.wd}` : ''] }[d.op];
    if (bb && bb.f > 0 && bb.b !== 'gp') out.push('old = [p for p in model.backbone.parameters() if p.requires_grad]', 'new = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]', `optimizer = torch.optim.${O[0]}([{"params": old, "lr": ${d.bl}}, {"params": new, "lr": ${d.lr}}]${O[1]})`);
    else out.push(`optimizer = torch.optim.${O[0]}(${bb ? '[p for p in model.parameters() if p.requires_grad]' : 'model.parameters()'}, lr=${bb && bb.b === 'gp' ? d.bl : d.lr}${O[1]})`);
    const ep = d.ep;
    out.push(`epochs = ${ep}`);
    if (d.sd === 'cosine') out.push('scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)');
    if (d.sd === 'warm') out.push(`warm = ${Math.max(1, Math.round(ep / 20))}  # epochs of warm-up`, 'scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [', '    torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warm),', '    torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warm)], milestones=[warm])');
    if (d.sd === 'plateau') out.push('scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)');
    const batch = graph ? 'x, links, y' : d.lo === 'elbo' ? 'x' : 'x, y', target = d.lo === 'elbo' ? 'x' : 'y';
    const lossExpr = g === 'lm' ? 'loss_fn(model(x).flatten(0, 1), y.flatten())  # y: the same text, one word later' : g === 'many' && (d.lo === 'mse' || d.lo === 'mae' || d.lo === 'huber' || d.lo === 'bce') ? `loss_fn(model(${gin}), nn.functional.one_hot(y, ${units(r, d)}).float())` : `loss_fn(model(${gin}), ${target})`;
    const [le, lc] = lossExpr.split('  # ');
    out.push('', '', `# train_loader and val_loader: your data, ${d.bs} examples per batch${d.aug ? ', with small random changes to the training pictures' : ''}`, 'def run(loader, train):', '    model.train(train)', '    total, count = 0.0, 0', '    with torch.set_grad_enabled(train):', `        for ${batch} in loader:`, `            loss = ${le}${lc ? '  # ' + lc : ''}`, '            if train:', '                optimizer.zero_grad()', '                loss.backward()', '                optimizer.step()', '            total, count = total + loss.item() * len(x), count + len(x)', '    return total / count', '', '',
      'def fit(train_loader, val_loader):', '    best, wait = float("inf"), 0', '    for epoch in range(epochs):', '        train_loss = run(train_loader, train=True)', '        val_loss = run(val_loader, train=False)');
    if (d.sd !== 'none') out.push(`        scheduler.step(${d.sd === 'plateau' ? 'val_loss' : ''})`);
    out.push('        print(f"epoch {epoch + 1}: training loss {train_loss:.4f}, validation loss {val_loss:.4f}")', '        if val_loss < best:', '            best, wait = val_loss, 0', '            torch.save(model.state_dict(), "best.pt")');
    if (d.es) out.push('        else:', '            wait += 1', `            if wait == ${PATIENCE}:  # early stopping`, '                break');
    out.push('    model.load_state_dict(torch.load("best.pt"))');
    return out.join('\n') + '\n';
  }
  const PATIENCE = NET.PATIENCE;

  /* ================= from a design to the small trainer ================= */
  // the trainer's list of steps for these layers, or the reason why the browser cannot train them
  const NOT_HERE = { bb: L => `${BACKBONES[L.b].name} has ${human(BACKBONES[L.b].params)} weights. That is too large to load and train in this page.`, enc: () => 'Transformer blocks are too slow for this page.', sep: () => 'The small trainer here has no depthwise separable convolution.', res: () => 'The small trainer here has no residual block.', lstm: () => 'The small trainer here has no LSTM. Try a GRU.', vae: () => 'Training a generative network takes too long here. The VAE and GAN lab does it.', up: () => '', grid: () => '', pos: () => 'The small trainer here has no position vectors.', ln: () => 'The small trainer here has no separate normalization layer.' };
  function steps(a, d) {
    const c = compute(a, d), out = [];
    for (const L of d.layers) if (NOT_HERE[L.t]) return { why: NOT_HERE[L.t](L) };
    if (!c.ok) return { why: 'The shapes do not fit yet. Repair the design first.' };
    for (const row of c.rows) {
      const L = row.L, sh = row.inp, F = sh.d[sh.d.length - 1], rep = sh.k === 'vec' ? 1 : sh.d[0], o = row.out;
      const tail = (ch, pos, first) => {   // first: channels come first in memory
        if (d.nm !== 'none') out.push({ op: 'norm', kind: d.nm, ch, pos, first, whole: d.nm === 'ln' && sh.k === 'grid' });
        if (d.act !== 'none') out.push({ op: 'act', kind: d.act });
        if (d.do > 0 && dropAfter(L)) out.push({ op: 'drop', p: d.do });
      };
      if (L.t === 'fc') { out.push({ op: 'dense', a: F, b: L.n, rep }); tail(L.n, rep, false); }
      else if (L.t === 'gcn') { out.push({ op: 'mix', n: rep, f: F }, { op: 'dense', a: F, b: L.n, rep }); tail(L.n, rep, false); }
      else if (L.t === 'conv') { out.push({ op: 'conv', a: sh.d[0], b: L.n, h: sh.d[1], w: sh.d[2], kh: L.k, kw: L.k, s: L.s }); tail(L.n, o.d[1] * o.d[2], true); }
      else if (L.t === 'cv') { out.push({ op: 'swap', r: rep, c: F }, { op: 'conv', a: F, b: L.n, h: 1, w: rep, kh: 1, kw: L.k, s: L.s }, { op: 'swap', r: L.n, c: o.d[0] }); tail(L.n, o.d[0], false); }
      else if (L.t === 'pool') { if (sh.k === 'grid') out.push({ op: 'pool', c: sh.d[0], h: sh.d[1], w: sh.d[2], kh: L.k, kw: L.k }); else out.push({ op: 'swap', r: rep, c: F }, { op: 'pool', c: F, h: 1, w: rep, kh: 1, kw: L.k }, { op: 'swap', r: F, c: o.d[0] }); }
      else if (L.t === 'gap') out.push(sh.k === 'grid' ? { op: 'mean', ch: sh.d[0], pos: sh.d[1] * sh.d[2], first: true } : { op: 'mean', ch: F, pos: rep, first: false });
      else if (L.t === 'last') out.push({ op: 'last', t: rep, f: F });
      else if (L.t === 'emb') out.push({ op: 'emb', v: c.r.vocab, f: L.n, t: sh.d[0] });
      else if (L.t === 'gru') out.push({ op: 'gru', a: F, b: L.n, t: rep });
      else if (L.t === 'out') { if (headDrop(d)) out.push({ op: 'drop', p: d.do }); out.push({ op: 'dense', a: F, b: units(c.r, d), rep: 1, out: true }); }
    }
    return { steps: out, c };
  }
  // the built-in data set that stands in for the student's own data, or why there is none
  function standIn(a) {
    const r = resolve(a), g = goalOf(r), no = why => ({ why });
    if (g === 'lm') return no('Training a model that writes takes hours, not seconds.');
    if (g === 'vae') return no('Training a generative network takes too long here. The VAE and GAN lab does it.');
    if (g === 'multi') return no('This page has no built-in data with several labels per example.');
    if (r.kind === 'image') return r.side > 28 ? no('Pictures this large take far too long to train on in a page.') : g === 'number' ? no('This page has no built-in pictures with a number as the answer.') : { id: g === 'two' ? 'three-eight' : 'digits' };
    if (r.kind === 'table') return { id: g === 'number' ? 'houses' : g === 'many' ? 'wine' : r.bal === 'even' ? 'tumors' : 'fraud' };
    if (r.kind === 'text') return g === 'two' ? { id: 'spam' } : no('The built-in texts have two classes only.');
    if (r.kind === 'series') return { id: g === 'number' ? 'demand' : g === 'seq' ? 'demand12' : g === 'two' ? 'motion2' : 'motion' };
    return g === 'two' ? { id: 'ring' } : g === 'number' ? { id: 'links' } : no('The built-in graphs have two classes only.');
  }
  // can this design be trained here? The hidden layers stay as designed; input and output take the sizes of the stand-in data.
  function trainable(a, d) {
    const s = standIn(a); if (!s.id) return { why: s.why };
    const lints = check(a, d).filter(x => x.id === 'shape' || x.id === 'pair');
    if (lints.length) return { why: `${lints[0].title}. Repair that first.` };
    const T = NET.DATA[s.id], r = resolve(a), b = tidy(Object.assign({}, a)), r2 = Object.assign({}, r, T.sizes, { pretrained: false });
    if (T.sizes.px) r2.side = T.sizes.px;
    const p = steps(r2, d);
    if (p.why) return { why: p.c || p.why !== 'The shapes do not fit yet. Repair the design first.' ? p.why : 'The stand-in data are smaller than yours, and this design shrinks them to nothing.' };
    if (p.c.macs > 3e5) return { why: `${human(p.c.macs)} multiply-adds per example would take minutes here. Make the layers smaller to try it.` };
    return { id: s.id, data: T, steps: p.steps, c: p.c, r: r2 };
  }

  /* ================= scenarios ================= */
  // each: a (the answers) and versions with e (edits on top of the proposal). Numbers in the texts are checked by the tests.
  const SCENARIOS = [
    { key: 'house', name: 'House prices', color: 'gold', notes: '4.13', a: { kind: 'table', goal: 'number', n: '300', d: '8', mess: 'clean', dev: 'laptop' },
      watch: 'A small table: 300 houses, 8 columns, one price. Go to Try and train each network. Does any of them beat the simple models?',
      variants: [{ key: 'plan', name: 'The proposal', see: 'One small hidden layer, dropout, weight decay and early stopping. Compare it with linear regression and boosted trees.' },
        { key: 'big', name: 'Much larger', e: { net: 'fc256-fc256', do: 0, wd: 0, op: 'adam', es: 0, ep: 100 }, see: 'More than 300 weights for every training house, and nothing holds it back. The training loss falls far below the validation loss.' },
        { key: 'none', name: 'No hidden layer', e: { net: 'none', do: 0, wd: 0, op: 'adam', lr: 0.03 }, see: 'Without hidden layers the network is linear regression, trained step by step.' }] },
    { key: 'spam', name: 'Spam or not', color: 'orange', notes: '11.3', a: { kind: 'text', goal: 'two', n: '1000', len: '20', bal: 'even', pre: 'no', dev: 'laptop' },
      watch: 'A thousand short messages. Three ways to read them: forget the order, read word by word, or start from a pretrained model.',
      variants: [{ key: 'bag', name: 'Average the words', see: 'Each word becomes a vector, and the order is thrown away. Naive Bayes on word counts is the baseline to beat.' },
        { key: 'gru', name: 'Read in order', e: { net: 'emb16-gru16-last' }, see: 'A GRU reads the message word by word. It costs many more multiply-adds per message.' },
        { key: 'bert', name: 'Pretrained', q: { pre: 'near' }, see: 'DistilBERT with a new output layer: 66 million weights, but only 769 of them train. Too large for this page.' }] },
    { key: 'digits', name: 'Handwritten digits', color: 'blue', notes: '9.1', a: { kind: 'image', goal: 'many', k: '10', n: '1000', px: '8', ch: '1', bal: 'even', pre: 'no', dev: 'laptop' },
      watch: 'A thousand tiny pictures of digits. Compare a network that slides filters, one that sees only a list of pixels, and one with a classic mistake.',
      variants: [{ key: 'conv', name: 'Convolutions', see: 'Two convolutions and two poolings. The same small filters look at every place in the picture.' },
        { key: 'dense', name: 'Dense layers', e: { net: 'flat-fc64' }, see: 'The picture becomes a list of 64 numbers. It has about as many weights as the convolutions, but it does not know which pixels are neighbors.' },
        { key: 'sig', name: 'Deep with sigmoids', e: { net: 'flat-fc32-fc32-fc32-fc32', act: 'sigmoid', ini: 'xavier' }, see: 'Four sigmoid layers. The gradient fades on its way back, so learning hardly starts. Look at the repair in the Edit step.' }] },
    { key: 'scans', name: 'Few medical images', color: 'rose', notes: '9.5', a: { kind: 'image', goal: 'two', n: '300', px: '224', ch: '1', bal: 'even', pre: 'far', dev: 'laptop' },
      watch: 'Only 300 scans. Compare how many weights must be learned from them when you start from zero and when you start from a pretrained network.',
      variants: [{ key: 'scratch', name: 'From scratch', q: { pre: 'no' }, see: 'Every weight must be learned from 210 training scans. That is hard, even with a modest network.' },
        { key: 'head', name: 'Frozen', e: { net: 'bbrn.0', sd: 'none' }, see: 'ResNet-18 stays as it is. Only the 513 weights of the new output layer train.' },
        { key: 'last', name: 'Last part trains', see: 'Scans look different from photos, so the last stage may adapt. That is 8.4 million weights, with tiny steps.' },
        { key: 'all', name: 'Everything trains', e: { net: 'bbrn.2' }, see: 'All 11.2 million weights may move. With 300 scans, that is risky.' }] },
    { key: 'motion', name: 'Motion sensor', color: 'teal', notes: '9.2', a: { kind: 'series', goal: 'many', k: '3', n: '1000', t: '32', c: '3', bal: 'even', dev: 'laptop' },
      watch: 'Windows of 32 moments from 3 motion signals, and 3 kinds of motion. Which network finds a pattern that can start at any moment?',
      variants: [{ key: 'gru', name: 'GRU', e: { ep: 50 }, see: 'It reads one moment after the other and keeps a memory. It has few weights, but the steps cannot run side by side.' },
        { key: 'conv', name: 'Convolutions', e: { net: 'cv8.5.1-pool2-cv16.5.1-gap', nm: 'bn' }, see: 'Filters slide over the window and find the pattern wherever it starts.' },
        { key: 'dense', name: 'Dense layers', e: { net: 'flat-fc32' }, see: 'Every moment has its own weights, so the network must learn the pattern again for every starting point.' }] },
    { key: 'fraud', name: 'Rare fraud', color: 'purple', notes: '4.14', a: { kind: 'table', goal: 'two', n: '3000', d: '8', bal: 'rare', dev: 'server' },
      watch: 'About 1 payment in 50 is fraud. Compare training with and without class weights, and look at accuracy next to recall (the share of frauds found).',
      variants: [{ key: 'weights', name: 'Class weights', see: 'Each fraud counts about 49 times as much as a normal payment. The network finds most frauds and raises more false alarms.' },
        { key: 'plain', name: 'Plain loss', e: { cw: 0 }, see: 'All payments count the same. The network is careful with alarms and misses more frauds.' },
        { key: 'acc', name: 'Judged by accuracy', e: { cw: 0, me: 'acc' }, see: 'Same network, wrong metric. "Never fraud" is right about 98% of the time. The Edit step warns you.' }] },
    { key: 'molecule', name: 'Molecules', color: 'green', notes: '9.3', a: { kind: 'graph', goal: 'two', n: '1000', nodes: '12', f: '4', bal: 'even', dev: 'laptop' },
      watch: 'Each graph is a made-up molecule of 12 atoms. The answer depends on which atoms are linked. Can a network find it without the links?',
      variants: [{ key: 'gcn', name: '2 graph layers', see: 'Each atom mixes with its neighbors, twice. The network can see which atoms sit next to each other.' },
        { key: 'one', name: '1 graph layer', e: { net: 'gcn32-gap' }, see: 'Each atom mixes with its neighbors only once. That already helps a lot, with far fewer weights.' },
        { key: 'atoms', name: 'Links ignored', e: { net: 'fc32-fc32-gap' }, see: 'As many weights as two graph layers, but every atom stands alone. Only the counts of the atoms are left.' }] },
    { key: 'chip', name: 'Tiny chip', color: 'slate', notes: '9.9', a: { kind: 'image', goal: 'two', n: '10000', px: '64', ch: '1', bal: 'even', pre: 'no', dev: 'chip' },
      watch: 'A camera that wakes up when it sees a person. The network must fit into 256 KB. Look at the sizes, layer by layer.',
      variants: [{ key: 'light', name: 'The proposal', see: 'Light convolutions, large steps and an average at the end. About 1 KB of weights.' },
        { key: 'conv', name: 'Normal convolutions', e: { net: 'conv8.3.2-conv16.3.2-conv32.3.2-gap' }, see: 'The same shapes with ordinary filters. It has several times more weights and still fits.' },
        { key: 'flat', name: 'Flatten + dense', e: { net: 'conv8.3.2-conv16.3.2-flat-fc128' }, see: 'One dense layer after Flatten holds almost all weights, and the network no longer fits.' }] }
  ];
  const scenario = k => SCENARIOS.find(s => s.key === k) || null;
  function scenarioSet(s, i) {
    const v = s.variants[i], a = tidy(Object.assign({}, s.a, v.q)), base = toLink(a, propose(a).d);
    return Object.assign(base, v.e ? toLink(a, fromLink(Object.assign({}, base, v.e)).d) : null);
  }

  // REF: every version that this page can train, trained once from random start 1 (and the simple models on the same data).
  // s: scores on the test data, h: [epoch, training loss, validation loss]. The tutorial shows these numbers; test_designer.py trains them again and compares.
  const REF = {
    house: {v:{plan:{s:{rmse:28.8588,mae:22.854935,n:2000},end:147,best:137,w:161,h:[[0,9.335,8.666],[7,2.559,2.607],[14,0.889,0.992],[21,0.463,0.54],[28,0.302,0.365],[35,0.237,0.302],[42,0.198,0.259],[49,0.167,0.221],[56,0.152,0.203],[63,0.14,0.191],[70,0.132,0.18],[77,0.125,0.176],[84,0.116,0.166],[91,0.112,0.161],[98,0.105,0.154],[105,0.102,0.15],[112,0.101,0.147],[119,0.095,0.141],[126,0.097,0.146],[133,0.093,0.138],[140,0.093,0.141],[147,0.09,0.142]]},big:{s:{rmse:32.751605,mae:26.424329,n:2000},end:100,best:74,w:68353,h:[[0,2.269,1.832],[5,0.152,0.299],[10,0.029,0.158],[15,0.011,0.163],[20,0.006,0.147],[25,0.003,0.153],[30,0.004,0.153],[35,0.002,0.153],[40,0.001,0.157],[45,0.002,0.157],[50,0.002,0.152],[55,0.002,0.155],[60,0.003,0.153],[65,0.011,0.161],[70,0.007,0.135],[75,0.007,0.163],[80,0.003,0.149],[85,0.005,0.165],[90,0.007,0.163],[95,0.004,0.142],[100,0.028,0.167]]},none:{s:{rmse:27.712254,mae:21.802918,n:2000},end:38,best:28,w:9,h:[[0,5.301,3.887],[2,1.97,1.736],[4,0.597,0.608],[6,0.195,0.197],[8,0.137,0.129],[10,0.134,0.125],[12,0.129,0.121],[14,0.124,0.114],[16,0.122,0.119],[18,0.119,0.119],[20,0.117,0.113],[22,0.115,0.113],[24,0.113,0.114],[26,0.111,0.113],[28,0.111,0.106],[30,0.109,0.11],[32,0.109,0.107],[34,0.108,0.107],[36,0.107,0.111],[38,0.107,0.109]]}},train:210,val:45,test:2000,base:{const:{rmse:87.371837,mae:72.94498,n:2000},linear:{rmse:27.151003,mae:21.433911,n:2000},trees:{rmse:29.140595,mae:23.357457,n:2000}}},
    spam: {v:{bag:{s:{acc:0.8285,f1:0.828413,recall:0.806,precision:0.843979,ap:0.913552,alarms:955,found:806,total:1000,n:2000},end:26,best:16,w:1937,h:[[0,0.688,0.686],[2,0.658,0.666],[4,0.613,0.637],[6,0.541,0.581],[8,0.446,0.508],[10,0.362,0.444],[12,0.311,0.399],[14,0.277,0.377],[16,0.257,0.371],[18,0.241,0.376],[20,0.233,0.38],[22,0.225,0.385],[24,0.219,0.388],[26,0.212,0.394]]},gru:{s:{acc:0.817,f1:0.816947,recall:0.834,precision:0.806576,ap:0.892259,alarms:1034,found:834,total:1000,n:2000},end:23,best:13,w:3297,h:[[0,0.7,0.73],[1,0.676,0.713],[2,0.664,0.704],[3,0.65,0.7],[4,0.63,0.698],[5,0.593,0.69],[6,0.532,0.654],[7,0.438,0.564],[8,0.35,0.527],[9,0.298,0.472],[10,0.258,0.451],[11,0.229,0.434],[12,0.203,0.434],[13,0.188,0.432],[14,0.171,0.435],[15,0.153,0.437],[16,0.132,0.47],[17,0.116,0.482],[18,0.094,0.512],[19,0.135,0.549],[20,0.077,0.552],[21,0.06,0.557],[22,0.066,0.607],[23,0.045,0.634]]}},train:700,val:150,test:2000,base:{const:{acc:0.5,f1:0.333333,recall:0,precision:0,ap:0.5,alarms:0,found:0,total:1000,n:2000},nb:{acc:0.8625,f1:0.8625,recall:0.861,precision:0.863591,ap:0.938644,alarms:997,found:861,total:1000,n:2000}}},
    digits: {v:{conv:{s:{acc:0.988571,f1:0.989016,n:350},end:58,best:48,w:6090,h:[[0,3.181,3.286],[3,0.381,0.476],[6,0.123,0.223],[9,0.064,0.183],[12,0.036,0.163],[15,0.021,0.139],[18,0.02,0.143],[21,0.013,0.118],[24,0.009,0.118],[27,0.009,0.147],[30,0.005,0.107],[33,0.004,0.133],[36,0.003,0.118],[39,0.003,0.105],[42,0.003,0.128],[45,0.002,0.113],[48,0.002,0.089],[51,0.002,0.113],[54,0.001,0.108],[57,0.001,0.114],[58,0.001,0.102]]},dense:{s:{acc:0.96,f1:0.959543,n:350},end:60,best:50,w:4810,h:[[0,2.572,2.572],[3,0.672,0.782],[6,0.306,0.404],[9,0.195,0.293],[12,0.142,0.258],[15,0.108,0.229],[18,0.088,0.2],[21,0.07,0.2],[24,0.059,0.193],[27,0.051,0.191],[30,0.04,0.191],[33,0.036,0.184],[36,0.033,0.189],[39,0.029,0.191],[42,0.026,0.189],[45,0.024,0.175],[48,0.021,0.179],[51,0.02,0.18],[54,0.019,0.188],[57,0.017,0.183],[60,0.016,0.179]]},sig:{s:{acc:0.834286,f1:0.835263,n:350},end:100,best:94,w:5578,h:[[0,2.414,2.447],[5,2.283,2.288],[10,1.842,1.92],[15,1.311,1.477],[20,1.041,1.233],[25,0.842,1.028],[30,0.707,0.893],[35,0.627,0.835],[40,0.564,0.764],[45,0.529,0.741],[50,0.492,0.69],[55,0.464,0.664],[60,0.445,0.654],[65,0.426,0.638],[70,0.415,0.629],[75,0.407,0.62],[80,0.399,0.613],[85,0.395,0.612],[90,0.393,0.605],[95,0.392,0.604],[100,0.392,0.604]]}},train:700,val:150,test:350,base:{const:{acc:0.082857,f1:0.015303,n:350},linear:{acc:0.957143,f1:0.957632,n:350}}},
    motion: {v:{gru:{s:{acc:0.9945,f1:0.9945,n:2000},end:48,best:38,w:1059,h:[[0,1.151,1.143],[3,1.093,1.092],[6,1.073,1.065],[9,0.496,0.486],[12,0.202,0.233],[15,0.02,0.035],[18,0.011,0.018],[21,0.006,0.007],[24,0.004,0.006],[27,0.003,0.005],[30,0.003,0.004],[33,0.002,0.004],[36,0.002,0.003],[39,0.002,0.003],[42,0.002,0.003],[45,0.002,0.003],[48,0.002,0.003]]},conv:{s:{acc:1,f1:1,n:2000},end:75,best:65,w:883,h:[[0,1.154,1.113],[4,0.488,0.503],[8,0.206,0.226],[12,0.091,0.105],[16,0.046,0.06],[20,0.027,0.04],[24,0.018,0.033],[28,0.014,0.029],[32,0.009,0.024],[36,0.009,0.016],[40,0.006,0.018],[44,0.006,0.014],[48,0.005,0.014],[52,0.004,0.013],[56,0.004,0.015],[60,0.004,0.015],[64,0.003,0.011],[68,0.003,0.012],[72,0.003,0.011],[75,0.003,0.011]]},dense:{s:{acc:0.9415,f1:0.941389,n:2000},end:52,best:42,w:3203,h:[[0,1.541,1.495],[3,0.577,0.736],[6,0.291,0.498],[9,0.151,0.362],[12,0.081,0.272],[15,0.046,0.241],[18,0.029,0.22],[21,0.021,0.204],[24,0.015,0.186],[27,0.011,0.182],[30,0.009,0.179],[33,0.007,0.162],[36,0.006,0.162],[39,0.005,0.148],[42,0.005,0.146],[45,0.004,0.147],[48,0.003,0.148],[51,0.003,0.152],[52,0.003,0.148]]}},train:700,val:150,test:2000,base:{const:{acc:0.333,f1:0.166542,n:2000},linear:{acc:0.342,f1:0.342211,n:2000}}},
    fraud: {v:{weights:{s:{acc:0.8075,f1:0.517997,recall:0.8125,precision:0.079268,ap:0.300547,alarms:820,found:65,total:80,n:4000},end:13,best:3,w:833,h:[[0,1.444,1.37],[1,0.741,0.742],[2,0.584,0.734],[3,0.598,0.668],[4,0.512,0.726],[5,0.47,0.75],[6,0.398,0.901],[7,0.396,0.895],[8,0.366,0.925],[9,0.315,0.878],[10,0.312,0.9],[11,0.282,1.026],[12,0.257,1.007],[13,0.256,1.009]]},plain:{s:{acc:0.9815,f1:0.658947,recall:0.225,precision:0.6,ap:0.38893,alarms:30,found:18,total:80,n:4000},end:30,best:24,w:833,h:[[0,1.265,1.297],[2,0.078,0.093],[4,0.06,0.072],[6,0.054,0.063],[8,0.052,0.059],[10,0.047,0.058],[12,0.042,0.054],[14,0.039,0.05],[16,0.034,0.05],[18,0.034,0.052],[20,0.032,0.051],[22,0.031,0.055],[24,0.028,0.049],[26,0.027,0.055],[28,0.024,0.052],[30,0.025,0.053]]},acc:{s:{acc:0.9815,f1:0.658947,recall:0.225,precision:0.6,ap:0.38893,alarms:30,found:18,total:80,n:4000},end:30,best:24,w:833,h:[[0,1.265,1.297],[2,0.078,0.093],[4,0.06,0.072],[6,0.054,0.063],[8,0.052,0.059],[10,0.047,0.058],[12,0.042,0.054],[14,0.039,0.05],[16,0.034,0.05],[18,0.034,0.052],[20,0.032,0.051],[22,0.031,0.055],[24,0.028,0.049],[26,0.027,0.055],[28,0.024,0.052],[30,0.025,0.053]]}},train:2100,val:450,test:4000,base:{const:{acc:0.98,f1:0.494949,recall:0,precision:0,ap:0.02,alarms:0,found:0,total:80,n:4000},linear:{acc:0.98025,f1:0.587785,recall:0.1125,precision:0.529412,ap:0.307397,alarms:17,found:9,total:80,n:4000},trees:{acc:0.982,f1:0.685089,recall:0.275,precision:0.611111,ap:0.408468,alarms:36,found:22,total:80,n:4000}}},
    molecule: {v:{gcn:{s:{acc:0.9335,f1:0.933497,recall:0.927,precision:0.93921,ap:0.985133,alarms:987,found:927,total:1000,n:2000},end:79,best:69,w:1249,h:[[0,0.697,0.698],[4,0.557,0.563],[8,0.489,0.494],[12,0.421,0.406],[16,0.365,0.328],[20,0.323,0.286],[24,0.298,0.261],[28,0.289,0.258],[32,0.265,0.227],[36,0.253,0.212],[40,0.244,0.194],[44,0.237,0.186],[48,0.234,0.188],[52,0.229,0.179],[56,0.226,0.179],[60,0.225,0.18],[64,0.225,0.179],[68,0.224,0.179],[72,0.22,0.173],[76,0.219,0.172],[79,0.22,0.176]]},one:{s:{acc:0.8695,f1:0.869428,recall:0.846,precision:0.887723,ap:0.951633,alarms:953,found:846,total:1000,n:2000},end:100,best:99,w:193,h:[[0,0.734,0.737],[5,0.654,0.661],[10,0.597,0.61],[15,0.554,0.572],[20,0.53,0.546],[25,0.51,0.525],[30,0.491,0.503],[35,0.47,0.482],[40,0.452,0.459],[45,0.437,0.441],[50,0.424,0.425],[55,0.414,0.413],[60,0.406,0.404],[65,0.399,0.395],[70,0.394,0.39],[75,0.391,0.386],[80,0.388,0.382],[85,0.387,0.381],[90,0.386,0.38],[95,0.386,0.379],[100,0.386,0.379]]},atoms:{s:{acc:0.6605,f1:0.660296,recall:0.685,precision:0.653003,ap:0.73042,alarms:1049,found:685,total:1000,n:2000},end:20,best:10,w:1249,h:[[0,0.713,0.714],[1,0.687,0.69],[2,0.669,0.675],[3,0.652,0.66],[4,0.64,0.651],[5,0.631,0.644],[6,0.618,0.637],[7,0.615,0.639],[8,0.609,0.634],[9,0.608,0.635],[10,0.607,0.634],[11,0.612,0.642],[12,0.61,0.634],[13,0.607,0.636],[14,0.608,0.638],[15,0.607,0.637],[16,0.607,0.634],[17,0.607,0.638],[18,0.606,0.637],[19,0.608,0.64],[20,0.606,0.634]]}},train:700,val:150,test:2000,base:{const:{acc:0.5,f1:0.333333,recall:0,precision:0,ap:0.5,alarms:0,found:0,total:1000,n:2000},linear:{acc:0.6615,f1:0.660338,recall:0.72,precision:0.644584,ap:0.728908,alarms:1117,found:720,total:1000,n:2000}}}
  };

  // a short summary of the design, line by line
  function summary(a, d) {
    const c = compute(a, d), r = c.r, L = k => CHOICES[k].find(x => x[0] === d[k])[1];
    return [['Problem', `${{ table: 'Table', image: 'Pictures', text: 'Texts', series: 'Time series', graph: 'Graphs' }[r.kind]}, ${num(r.n)} examples. Answer: ${GOAL_TEXT[r.goal][0].toLowerCase()}`], ['Network', familyName(d)],
      ['Layers', d.layers.map(x => LAYERS[x.t].short(x)).concat(['Output' + (c.ok ? ' ' + num(units(r, d)) : '')]).join(' → ')], ['Size', c.ok ? `${num(c.params)} weights${c.frozen ? ` (${num(c.trainable)} train)` : ''}, ${bytes(c.mem)}, ${human(c.macs)} multiply-adds per example` : 'The shapes do not fit yet'],
      ['Output and loss', `${OUTS[d.ou]}, ${LOSSES[d.lo]}${d.cw ? ' with class weights' : ''}`], ['Training', `${OPTS[d.op]}, learning rate ${d.lr}, ${L('sd')}, batches of ${d.bs}, up to ${d.ep} epochs`],
      ['Against overfitting', [d.do ? `dropout ${d.do}` : '', d.wd ? `weight decay ${d.wd}` : '', d.aug ? 'changed copies of the pictures' : '', d.es ? 'early stopping' : ''].filter(Boolean).join(', ') || 'nothing'], ['Judged by', `${L('me')}, split ${L('sp')}`]];
  }

  return { QUESTIONS, GROUPS, GOALS, GOAL_TEXT, START, HORIZON, visible, optsOf, answerText, tidy, resolve, BACKBONES, FREEZE, LAYERS, paletteOf, MAX_LAYERS, fresh, OUTS, LOSSES, PAIRS, OPTS, NAME_ACT, NAME_NORM, SORTS, PARTS, RULES, propose, familyName,
    units, inputShape, compute, shapeText, shapeTex, SHAPE_WORDS, size, hasAct, hasNorm, dropAfter, headDrop, LINTS, check, BUDGET, TRAIN_MEM, CHOICES, NUMS, WIDTHS, metricsFor, goalOf, DKEYS, toLink, fromLink, parseLayer, layerToken, sameDesign, clone, toTorch, steps, standIn, trainable, SCENARIOS, scenario, scenarioSet, REF, summary, num, tnum, human, bytes, NET };
});
