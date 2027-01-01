/* The reader's own look for the site (Design page, #design, under Library; instructor, Dec 2026).
   Loaded in the head of index.html and atlas.html, so a page never flashes the standard colors first.
   Only colors from the lists below can be picked: tools/check_design.js proves that text stays readable on every
   combination, in the light and the dark look. Rules to keep:
   - What is drawn in figures and simulations keeps its own colors, because the notes call them by name ("the blue line",
     "the maroon arrow"). So the standard maroon stays on :root, where the canvases read it; the picked color for headings,
     links and buttons is set on <body>, and figures and the inside of simulations get the standard maroon back.
   - The frames and controls of practice, exercises, simulations and Python cells have the color of the headings, in the standard look too
     (instructor, Dec 2026): --iv, --iv-fill and --iv-soft on <body> in index.html, which take the picked color from here.
   - Nothing chosen = HOME below: Aggie maroon on a plain white page, no paper lines (instructor, Dec 26, 2026; a lighter grid the day before), with the
     glass toolbar. "Plain"
     paper with the maroon colors on the cream page is saved as "paper-none" and adds no rule at all. A saved choice always lists everything that differs from STD, never
     from HOME, so what readers saved before keeps its meaning.
   - The lines of a paper are on every page, and the reader can turn them off for the notes, the slides and the Playgrounds, each by itself
     (instructor, Dec 25 and 26, 2026): only "nonotes", "noslides" and "nolabs" are saved (OFF below). The word "slides" in older saved
     choices is the default now and is left out. Which page is open is data-view on <html>, set by setView() in app.js; the other pages
     (home, Library, Atlas) always have the lines.
   - Print and PDF use the reader's design too, always in its light look (instructor, Dec 2026). Printed slides look like the slides on the
     screen; printed notes have the page color and the lines (instructor, Dec 25, 2026), drawn by preparePrint() in app.js from sheet()
     below. Both leave out the lines where the reader turned them off.
   The choice is kept in this browser only: localStorage "entc689-design", e.g. "banner-navy accent-navy page-blue card-mist paper-grid strong noslides". */
(function (root, make) { const D = make(); if (typeof module === 'object' && module.exports) module.exports = D; else { root.Design = D; D.start(); } })(this, function () {
  'use strict';
  // light: [fill (white text on it), hover fill, soft fill]; the text color is the fill. dark: [fill, text, second text, soft fill]
  const INK = {
    maroon: { name: 'Maroon', l: ['#500000', '#732f2f', '#f4eaea'], d: ['#6b1414', '#e2a3a3', '#c98585', '#2c1a1b'] },
    navy:   { name: 'Navy',   l: ['#122d62', '#2b4880', '#e8effb'], d: ['#223b6c', '#a0bef5', '#829fd4', '#171f2e'] },
    blue:   { name: 'Blue',   l: ['#07519d', '#2d6fbe', '#e7effb'], d: ['#104c8f', '#99c1f4', '#7aa1d3', '#15202d'] },
    teal:   { name: 'Teal',   l: ['#045353', '#207070', '#e1f3f2'], d: ['#044d4d', '#82cdcd', '#62adad', '#0c2424'] },
    green:  { name: 'Green',  l: ['#194f29', '#376b43', '#e6f2e8'], d: ['#1a4827', '#96cea1', '#78ae82', '#152318'] },
    olive:  { name: 'Olive',  l: ['#474c1c', '#626838', '#eef0e3'], d: ['#41461c', '#bcc490', '#9da471', '#1f2110'] },
    orange: { name: 'Orange', l: ['#a84300', '#c05000', '#fdebdd'], d: ['#8a3800', '#ffb27a', '#dd9460', '#2e1b0e'] },   // the brightest orange that small text can still be read in
    brown:  { name: 'Brown',  l: ['#5d381e', '#7a5439', '#f9ece3'], d: ['#55341d', '#dfb396', '#bf9478', '#2a1b11'] },
    plum:   { name: 'Plum',   l: ['#60204f', '#7f3c6b', '#f7eaf2'], d: ['#5d244d', '#e4a9cf', '#c38aaf', '#291a24'] },
    purple: { name: 'Purple', l: ['#543282', '#6f4fa1', '#f0ecf9'], d: ['#4d3076', '#c6b2ed', '#a693cc', '#211c2b'] },
    slate:  { name: 'Slate',  l: ['#343e4a', '#4f5966', '#e9edf3'], d: ['#353e49', '#b3bfce', '#94a0ae', '#17202b'] },
    black:  { name: 'Black',  l: ['#111111', '#444444', '#eeeeee'], d: ['#363636', '#ececec', '#bdbdbd', '#262626'] }
  };
  // page: [background, sunken background]; tone: the color of the paper's lines on this page, light and dark (none = the paper's own)
  const PAGE = {
    cream:    { name: 'Cream',    l: ['#f8f5ef', '#eee9e0'], d: ['#141213', '#242021'] },
    white:    { name: 'White',    l: ['#ffffff', '#f3f3f3'], d: ['#141414', '#242424'] },
    gray:     { name: 'Gray',     l: ['#f1f3f5', '#e5e7ea'], d: ['#131415', '#232526'] },
    sand:     { name: 'Sand',     l: ['#fdf3e5', '#f4e7d6'], d: ['#19130a', '#2a231a'], tone: ['#a9793f', '#d3a973'] },
    yellow:   { name: 'Yellow',   l: ['#faf6db', '#efeaca'], d: ['#161409', '#27251a'] },
    green:    { name: 'Green',    l: ['#ecf9ed', '#deeee1'], d: ['#0e1610', '#1e2720'], tone: ['#2f9457', '#6fc48b'] },
    blue:     { name: 'Blue',     l: ['#ecf6ff', '#dfebf5'], d: ['#0e151a', '#1f252b'], tone: ['#2f78c4', '#7db4ec'] },
    lavender: { name: 'Lavender', l: ['#f6f2fe', '#eae6f4'], d: ['#151219', '#25232b'], tone: ['#7c5cc4', '#b7a0ea'] },
    rose:     { name: 'Rose',     l: ['#fef1f0', '#f4e5e4'], d: ['#191211', '#2a2222'], tone: ['#c0606f', '#e39aa5'] }
  };
  const CARD = {
    white: { name: 'White', l: '#ffffff', d: '#1c191a' },   // sunk: the darker areas on it (word banks, line numbers), light and dark
    ivory: { name: 'Ivory', l: '#fdfaf0', d: '#1f1b11', sunk: ['#f4eeda', '#2c2719'] },
    mist:  { name: 'Mist',  l: '#f7fbfe', d: '#171c21', sunk: ['#e7eff6', '#222a31'] },
    mint:  { name: 'Mint',  l: '#f5fcf7', d: '#161e18', sunk: ['#e4f0e7', '#212b24'] },
    lilac: { name: 'Lilac', l: '#fbf9fe', d: '#1d1a22', sunk: ['#eeeaf6', '#2a2531'] }
  };
  const PAPER = {
    none:  { name: 'Plain' },
    ruled: { name: 'Ruled', tone: ['#3f78c4', '#7db4ec'] },
    grid:  { name: 'Grid', tone: ['#55779f', '#8fabc9'] },
    eng:   { name: 'Engineering grid', tone: ['#2f9457', '#6fc48b'] },
    dots:  { name: 'Dots', tone: ['#55779f', '#8fabc9'] },
    plaid: { name: 'Plaid' }   // in the color of the headings
  };
  const HOME = 'page-white toolglass restfade';  // the standard design of the site, for every reader who has not picked one; its toolbar is glass, and faded while it is not in use (instructor, Dec 31, 2026)
  const READY = [
    ['Aggie maroon', HOME],
    ['Engineering pad', 'banner-green accent-green page-green paper-eng'],
    ['Blueprint', 'banner-navy accent-blue page-blue card-mist paper-grid'],
    ['Legal pad', 'banner-brown accent-navy page-yellow card-ivory paper-ruled'],
    ['Graph paper', 'banner-slate accent-teal page-white paper-grid'],
    ['Sunset', 'banner-orange accent-orange page-sand card-ivory paper-grid'],
    ['Dot journal', 'banner-purple accent-purple page-lavender card-lilac paper-dots'],
    ['Aggie plaid', 'page-cream paper-plaid'],
    ['Plum plaid', 'banner-plum accent-plum page-rose paper-plaid'],
    ['Black and white', 'banner-black accent-black page-white']   // plain: no color, no paper lines (instructor)
  ];
  const SETS = { banner: INK, accent: INK, page: PAGE, card: CARD, paper: PAPER, tool: INK };   // tool: the toolbar of the notes and slides (instructor, Dec 2026)
  // the plain look that the pages have by themselves (index.html); the rules made here are what differs from it
  const STD = { banner: 'maroon', accent: 'maroon', page: 'cream', card: 'white', paper: 'none', lines: '', notes: true, slides: true, labs: true, tool: 'auto', bar: '', rest: '' };   // lines of the paper: '' (default), 'faint' (lighter) or 'strong' (darker); then where they are shown; the toolbar's color ('auto' = that of the headings), its look (BARS) and how it looks while it is not in use (RESTS)
  const BARS = { toolfill: 'fill', toolglass: 'glass' };   // the saved word for the toolbar filled with its color, or see-through; without one it is tinted. The looks are in index.html (.spill)
  const RESTS = { restfade: 'fade', restclear: 'clear', restfaint: 'faint' };   // the saved word for a toolbar that is faded, see-through or almost gone while it is not in use; without one it is always in full (instructor, Dec 31, 2026)
  const OFF = { nonotes: 'notes', noslides: 'slides', nolabs: 'labs' };   // the saved word that turns the lines off there

  // text <-> choice; no text is the standard design, and a word that is not in the lists is left out
  function parse(txt) {
    const s = Object.assign({}, STD);
    String(txt || HOME).split(/\s+/).forEach(t => {
      if (t === 'faint' || t === 'strong') { s.lines = t; return; }
      if (Object.prototype.hasOwnProperty.call(OFF, t)) { s[OFF[t]] = false; return; }
      if (Object.prototype.hasOwnProperty.call(BARS, t)) { s.bar = BARS[t]; return; }
      if (Object.prototype.hasOwnProperty.call(RESTS, t)) { s.rest = RESTS[t]; return; }
      const m = t.match(/^([a-z]+)-([a-z]+)$/);
      if (m && Object.prototype.hasOwnProperty.call(SETS, m[1]) && Object.prototype.hasOwnProperty.call(SETS[m[1]], m[2])) s[m[1]] = m[2];
    });
    return s;
  }
  const PLAIN = 'paper-none';
  const text = s => Object.keys(SETS).filter(k => s[k] !== STD[k]).map(k => k + '-' + s[k]).concat(s.paper !== 'none' ? [s.lines, ...Object.keys(OFF).filter(w => !s[OFF[w]])].filter(Boolean) : []).concat(Object.keys(BARS).filter(w => BARS[w] === s.bar), Object.keys(RESTS).filter(w => RESTS[w] === s.rest)).join(' ') || PLAIN;

  const rgba = (hex, a) => { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${+a.toFixed(3)})`; };
  // how much of the line color is laid over the page: [thin line, heavy line or plaid band, plaid thread]
  const DEPTH = { l: { faint: [.07, .12, .11], normal: [.13, .22, .2], strong: [.24, .4, .3] }, d: { faint: [.05, .09, .08], normal: [.09, .16, .14], strong: [.17, .28, .22] } };
  // the paper as CSS backgrounds; k = 'l' or 'd'
  function paper(s, k) {
    const i = k === 'l' ? 0 : 1, a = DEPTH[k][s.lines || 'normal'];
    if (s.paper === 'none') return null;
    if (s.paper === 'plaid') {
      const c = k === 'l' ? INK[s.accent].l[1] : INK[s.accent].d[2], b = rgba(c, a[0] * (s.lines === 'strong' ? .3 : .36)), t = rgba(c, a[2]), o = 'transparent';
      const sett = `${b} 0 72px, ${o} 72px 107px, ${t} 107px 108px, ${o} 108px 144px`;
      return { image: `linear-gradient(90deg, ${sett}), linear-gradient(0deg, ${sett})`, size: '144px 144px' };
    }
    const c = (PAGE[s.page].tone || PAPER[s.paper].tone)[i], thin = rgba(c, a[0]), bold = rgba(c, a[1]);
    const line = (dir, col) => `linear-gradient(${dir}, ${col} 1px, transparent 1px)`;
    if (s.paper === 'ruled') return { image: line('0deg', bold), size: '100% 32px' };
    if (s.paper === 'grid') return { image: `${line('90deg', thin)}, ${line('180deg', thin)}`, size: '24px 24px' };
    if (s.paper === 'eng') return { image: `${line('90deg', bold)}, ${line('180deg', bold)}, ${line('90deg', thin)}, ${line('180deg', thin)}`, size: '80px 80px, 80px 80px, 16px 16px, 16px 16px' };
    return { image: `radial-gradient(circle at 50% 50%, ${bold} 1.1px, transparent 1.7px)`, size: '22px 22px' };
  }
  // the course logo in the corner of a slide (img/logo-icon.svg) on another color; the one in the banner and on the home page follow by CSS in the pages
  function logo(fill) {
    const pts =[[15, 16], [15, 32], [15, 48]], mid = [[32, 22], [32, 42]], seg = (a, b) => `M${a.join(' ')}L${b.join(' ')}`;
    const lines = pts.flatMap(p => mid.map(m => seg(p, m))).concat(mid.map(m => seg(m, [49, 32]))).join('');
    return 'data:image/svg+xml,' + encodeURIComponent(`<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'><rect x='2' y='2' width='60' height='60' rx='14' fill='${fill}'/><path d='${lines}' stroke='#fff' stroke-width='1.6' opacity='.75'/><g fill='#fff'>${pts.concat(mid).map(p => `<circle cx='${p[0]}' cy='${p[1]}' r='4.4'/>`).join('')}</g><circle cx='49' cy='32' r='5.6' fill='#c98a00'/></svg>`).replace(/'/g, '%27');
  }
  const FIG = ['maroon', 'maroon-ink', 'maroon-2', 'maroon-soft'];
  function vars(s, k) {   // [on :root, on body]
    const L = k === 'l', b = INK[s.banner][k], a = INK[s.accent][k], p = PAGE[s.page][k], r = [`--banner:${b[0]}`], y = [];
    if (s.page !== STD.page || s.paper !== 'none' || s.card !== STD.card) r.push(L ? '--gray:#5a5d5d;--ink-2:#535050' : '--gray:#a09b9b;--ink-2:#bab3b3');   // a little stronger: small text now sits on a tint or on lines
    if (s.page !== STD.page) r.push(`--bg:${p[0]};--sunk:${p[1]}`);
    if (s.card !== STD.card) r.push(`--surface:${CARD[s.card][k]}`);
    if (s.tool !== STD.tool) r.push(`--tool:${INK[s.tool][k][0]};--tool-ink:${INK[s.tool][k][L ? 0 : 1]}`);
    if (s.accent !== STD.accent) {
      r.push(FIG.map(n => `--fig-${n}:var(--${n})`).join(';'));
      y.push(`--maroon:${a[0]};--maroon-ink:${L ? a[0] : a[1]};--maroon-2:${L ? a[1] : a[2]};--maroon-soft:${L ? a[2] : a[3]}`);
    }
    return [r.join(';'), y.join(';')];
  }
  function css(s) {
    if (text(s) === PLAIN) return '';
    const one = (sel, k) => {
      const [r, y] = vars(s, k), p = paper(s, k), bg = p ? `background-image:${p.image};background-size:${p.size}` : '';
      let o = `${sel}{${r}}`;
      if (y) o += `${sel} body{${y}}${sel} body .pg-top{--tab:${INK[s.accent][k][0]}}${sel}.slides .chap::after{background-image:url(img/tamu-box.png),url("${logo(INK[s.accent][k][0])}")}`;   // the university's logo keeps its own maroon
      if (s.card !== STD.card) o += `${sel} body :is(.bench,.exercise,div.practice,.cell){--sunk:${CARD[s.card].sunk[k === 'l' ? 0 : 1]}}`;   // word banks and line numbers match the card they are on
      const on = (s.notes ? '' : ':is(.slides,:not([data-view="lecture"]))') + (s.slides ? '' : ':not(.slides)') + (s.labs ? '' : ':not([data-view^="play"])');   // "play" is a lab, "playgrounds" the page with all of them
      if (bg) o += `${sel}${on} body{${bg}}`;
      if (bg && s.slides) o += `${sel}.slides:not(.printing) .chap,${sel}.slides .unit.wb,${sel}.print-slides .unit{${bg}}`;   // printed: on every slide by itself, so that the lines start at its corner
      return o;
    };
    const base = ':root.designed.designed', dark = one(base + '[data-theme="dark"]', 'd');   // twice, to count for more than the theme rules of the pages
    return one(base, 'l') + dark + `@media (prefers-color-scheme: dark){${one(base + ':not([data-theme="light"])', 'd')}}`
      + (s.accent !== STD.accent ? `${base} body :is(svg.fig:not(.secmap),.bench,.pg-lab svg,.pg-stage){${FIG.map(n => `--${n}:var(--fig-${n})`).join(';')}}` : '')
      + '@media print{:root.designed body{background-image:none!important}}';
  }

  const KEY = 'entc689-design';
  let state = parse('');
  function apply() {
    const r = document.documentElement, t = text(state);
    let el = document.getElementById('designCss');
    if (!el) { el = document.createElement('style'); el.id = 'designCss'; document.head.appendChild(el); }
    el.textContent = css(state);
    // the classes come last: a change of class is what tells the canvases to paint again (GD.onTheme)
    r.classList.remove(...[...r.classList].filter(c => c === 'designed' || c.startsWith('d--')));
    if (t !== PLAIN) r.classList.add('designed', ...t.split(' ').map(x => 'd--' + x));
  }
  function set(patch) {
    state = typeof patch === 'string' ? parse(patch) : parse(text(Object.assign({}, state, patch)));
    try { const t = text(state); if (t !== HOME) localStorage.setItem(KEY, t); else localStorage.removeItem(KEY); } catch (e) { /* storage unavailable: the look lasts until the page is closed */ }
    apply();
  }
  function start() {
    const read = () => { try { state = parse(localStorage.getItem(KEY)); } catch (e) { /* storage unavailable */ } };
    const at = location.hash.match(/^#\/?(lecture|play)(?:-|grounds$)/);   // before app.js has started, so that lines turned off here do not flash
    if (at) document.documentElement.dataset.view = at[1];
    read(); apply();
    addEventListener('storage', e => { if (e.key === KEY || e.key === null) { read(); apply(); dispatchEvent(new Event('designchange')); } });   // another tab of the site
  }
  const slideLogo = () => (state.accent === STD.accent ? 'img/logo-icon.svg' : logo(INK[state.accent].l[0]));   // for the printed slides (preparePrint in app.js)
  // the same paper as one SVG tile: Safari leaves the upright lines of the gradients out when it prints
  function tile(s, k) {
    const p = paper(s, k); if (!p) return null;
    const cols = p.image.match(/rgba\([^)]*\)/g), side = s.paper === 'ruled' ? 32 : parseInt(p.size, 10), r = (x, y, w, h, c) => `<rect x='${x}' y='${y}' width='${w}' height='${h}' fill='${c}'/>`;
    const both = (at, w, c) => r(at, 0, w, side, c) + r(0, at, side, w, c), [a, , b] = cols;
    const art = { ruled: () => r(0, side - 1, side, 1, a), grid: () => both(0, 1, a), eng: () => [0, 16, 32, 48, 64].map(x => both(x, 1, b)).join('') + both(0, 1, a),
      dots: () => `<circle cx='11' cy='11' r='1.3' fill='${a}'/>`, plaid: () => both(0, 72, a) + both(107, 1, b) }[s.paper]();
    return { image: `url("data:image/svg+xml,${encodeURIComponent(`<svg xmlns='http://www.w3.org/2000/svg' width='${side}' height='${side}'>${art}</svg>`).replace(/'/g, '%27')}")`, size: `${side}px ${side}px` };
  }
  // the page of the printed notes, or the lines of the printed slides; svg: for Safari
  const sheet = (svg, slides) => Object.assign({ color: PAGE[state.page].l[0], image: 'none', size: 'auto' }, (slides ? state.slides : state.notes) ? (svg ? tile : paper)(state, 'l') : null);
  return { slideLogo, sheet, INK, PAGE, CARD, PAPER, READY, STD, HOME, DEPTH, parse, text, paper, css, vars, set, start, get state() { return Object.assign({}, state); } };
});
