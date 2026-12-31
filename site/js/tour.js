/* The site tour (instructor, Dec 2026): fourteen short steps on the real pages for someone new here, a minute or two.
   It is offered once, in a small card that blocks nothing, and only to a browser with no trace of an earlier visit; anyone
   can take it again from "New here?" in the header, the slides' ••• menu and the home page, or the address …/#tour. While it runs nothing counts as read
   and "last opened" stays as it was (Tour.on, asked in app.js). At the end the visitor is back where they started.
   Loaded before app.js, which records the visit as soon as it opens a section. */
(function () {
  const KEY = 'entc689-tour', SHOW = 'lecture-4-2', $ = (s, r) => (r || document).querySelector(s);
  const root = document.documentElement;
  const get = k => { try { return localStorage.getItem(k); } catch (e) { return 'unknown'; } };   // no storage: never offered, or it would come back every time
  const put = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* storage unavailable */ } };
  const isNew = !['entc689-last', 'course-progress-v2', 'lecture-ink-v1', KEY].some(get);
  const seen = e => !!e && e.getClientRects().length > 0;

  // The Home Screen step says what to do on the visitor's own device.
  const IPAD = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1), DROID = /Android/.test(navigator.userAgent);
  const isApp = () => navigator.standalone === true || matchMedia('(display-mode: standalone)').matches;
  const HOW = DROID ? 'Open the browser\'s menu and tap <b>Add to Home screen</b>.' : `${IPAD ? 'In Safari' : 'Open this site there in Safari'}, tap <b>Share</b>, then <b>Add to Home Screen</b> (under <b>View More</b> if you do not see it), then <b>Add</b>.`;
  const ART = `<div class="tour-art" aria-hidden="true"><span><svg viewBox="0 0 24 24"><path d="M12 15V3M8 6.5L12 3l4 3.5M8 10H5.5v11h13V10H16"/></svg>Share</span><i>→</i><span><svg viewBox="0 0 24 24"><rect x="3.5" y="3.5" width="17" height="17" rx="4"/><path d="M12 8v8M8 12h8"/></svg>Add to Home Screen</span><i>→</i><span><img src="img/apple-touch-icon.png" alt="" width="34" height="34">Open it here</span></div>`;
  // The AI Atlas is a page of its own, so the tour shows its preview on the home page; the previews play on by themselves afterwards.
  let paused = false;
  const atlas = () => {
    const b = $('.hi-nd[data-k="atlas"]'), p = $('.hi-tour');
    if (!b) return [];
    if (b.getAttribute('aria-pressed') !== 'true' || (p && p.getAttribute('aria-pressed') === 'true')) { paused = paused || (!!p && p.getAttribute('aria-pressed') === 'true'); b.click(); }
    return [$('.hi-stage')].filter(seen);
  };
  const atlasOff = () => { const p = $('.hi-tour'); if (paused && p && p.getAttribute('aria-pressed') !== 'true') p.click(); paused = false; };

  // hash = the page; at = what is lit up (the first of these on show, or a function that lists elements); touch = it can be used meanwhile; tab = it has a small tab on its upper edge;
  // art = a picture in the card; off = called when the step is left; skip = the step is left out
  const ALL = [
    { hash: 'home', title: 'Start with a chapter', at: () => { const r = [...document.querySelectorAll('#schedBody tr')].filter(seen); return r.slice(0, 3); },
      text: 'The course is a list of chapters, and each chapter is split into short sections. Click a chapter or its sections to open them. This tour now goes to one section, 4.2.' },
    { hash: SHOW, title: 'Find your way', at: '#crumb',
      text: 'This line shows where you are: the chapter<span class="tour-w">, the section, and the part of the page you are reading</span><span class="tour-n"> and the section</span>. Press the chapter<span class="tour-w">, the section or <b>On this page</b></span><span class="tour-n"> or the section</span> to open its list and jump somewhere else. The house goes to the home page. The contents button on the left lists the whole course, and Search looks through every section.' },
    { hash: SHOW, title: 'Notes or slides', at: () => [$('#hView'), $('#sPill .pseg')].filter(seen).slice(0, 1),
      text: 'Every section comes in two forms. <b>Notes</b> read like a textbook, with the full explanation. <b>Slides</b> give the short version, one idea per screen. Switching keeps your place. The switch is always in the bar at the bottom, in the notes and in the slides.' },
    { hash: SHOW + '-slides', title: 'Write on the page', at: '#sPill',
      text: 'These are the slides. This bar turns the pages and has the drawing tools: tap the pen, then draw anywhere. Tap it again for its colors and thickness. Every page has this bar, and its ••• menu can hide it. What you write is saved in this browser.' },
    { hash: SHOW, title: 'Try the interactive frames', at: '[data-id="c04-s02-search"] .bench', touch: true, tab: true,
      text: 'You can use every frame with the tab <b>Interactive</b>. <b>Go ahead, use this one now.</b> Guess what will happen before you press a button.' },
    { hash: SHOW, title: 'Check yourself', at: '[data-id="c04-s02-practice"] .practice, [data-hid="practice"] .hid-line', tab: true,
      text: 'Each section ends with practice questions. They have hints and explained answers, and nobody grades them.<span class="practoff"> They are switched off in this browser; <b>Show practice</b> brings them back.</span><span class="pyonly"> Below them is Python you can change and run right here, with nothing to install.</span>' },
    { hash: 'playgrounds', title: 'Playgrounds', at: () => [...document.querySelectorAll('#pgGrid > *, #pgGrid a')].filter(seen).slice(0, innerWidth < 700 ? 1 : 3),
      text: 'These are full-page labs. Choose the data and the methods, train a model, and click anything to see why it came out that way.' },
    { hash: 'playgrounds', title: 'Stuck? Ask', at: '#v-playgrounds .fb-btn',
      text: 'This button is on every page and next to each part of the notes. Your question is attached to that exact place.' },
    { hash: 'home', title: 'AI Atlas: the big picture', at: atlas, off: atlasOff,
      text: 'The Atlas is a map of the whole field, beyond this course. See how the ideas connect, follow a guided path or a timeline, and open any concept for a short explanation. Open it from the menu at the top of any page.' },
    { hash: 'home', title: 'Show only what you need', at: '#showCard',
      text: 'Not using the practice questions, the Python or the references? Switch them off here, and they leave the notes, the slides and the printouts in this browser. Switch them on again and everything comes back. The same switches are at the foot of the Contents in every section.' },
    { hash: 'design', title: 'Light or dark', at: '#themeBtn', touch: true,
      text: 'This button at the top of every page switches between a light and a dark look. <b>Go ahead, press it now</b>, and press it again to go back. On a keyboard, the <b>D</b> key does the same after the tour. The site remembers your choice in this browser.' },
    { hash: 'design', title: 'Make it yours', at: () => [...document.querySelectorAll('#dsReady .ds-tile')].filter(seen).slice(0, innerWidth < 700 ? 4 : 99), touch: true,
      text: 'Pick the colors and the paper you like to read on, such as an engineering grid. <b>Go ahead, press one now.</b> Only you see it, and <b>Aggie maroon</b> brings the standard look back. You find this page under <b>Library</b>.' },
    { hash: 'home', title: IPAD || DROID ? 'Put it on your Home Screen' : 'On an iPad? Use the Home Screen', at: () => [], skip: isApp, art: ART,
      text: `${HOW} From the new icon the site opens like an app, without the browser's bars${DROID ? '' : ', and writing on a slide never closes full screen'}. The app keeps its own marks and progress, apart from the browser's.` },
    { hash: 'home', title: 'Use it and cite it', at: '#citeCard',
      text: 'Everything here is free to use, share and adapt, <b>as long as you give credit</b>. Copy the citation here, or find one for each section at the end of its notes. That is the whole tour. To see it again, press <b>New here?</b> or the <b>?</b> at the top of any page.' }
  ];

  let STEPS = ALL;
  let ui = null, at = -1, from = null, going = '', els = [], settle = 0, raf = 0, lastFocus = null, moved = false;
  const Tour = (window.Tour = { on: false, start, end, isNew, offerNew: () => { if (isNew) offer(); } });

  function css() {
    if ($('#tourCss')) return;
    const s = document.createElement('style'); s.id = 'tourCss';
    s.textContent = `
.tour-dim, .tour-stop { position: fixed; inset: 0; z-index: 80; }
.tour-dim { background: rgba(12, 8, 8, .56); }
.tour-stop { z-index: 79; }
.tour-ring { position: fixed; z-index: 81; box-sizing: content-box; pointer-events: none; border: 3px solid #f2c94c; border-radius: 13px; box-shadow: 0 0 0 2px rgba(0, 0, 0, .35); }
.tour-card, .tour-offer { position: fixed; z-index: 82; box-sizing: border-box; background: var(--surface); color: var(--ink); border: 1px solid var(--line); border-radius: 14px; box-shadow: 0 14px 44px rgba(0, 0, 0, .34); font: 400 15px/1.5 var(--ui); }
.tour-card { width: min(370px, calc(100vw - 24px)); padding: 14px 16px 13px; border-top: 5px solid var(--maroon); }
.tour-card h2, .tour-offer b.t { display: block; margin: 0 32px 5px 0; font: 700 18px/1.3 var(--ui); color: var(--ink); letter-spacing: 0; text-transform: none; border: 0; padding: 0; }
.tour-card p, .tour-offer p { margin: 0; }
.tour-art { display: flex; align-items: flex-start; justify-content: center; gap: 10px; margin: 8px 0 10px; padding: 11px 8px 9px; border-radius: 10px; background: var(--p-blue-soft); }
.tour-art span { display: grid; justify-items: center; gap: 5px; width: 88px; font: 600 12px/1.25 var(--ui); text-align: center; }
.tour-art svg { width: 34px; height: 34px; fill: none; stroke: var(--p-blue); stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; }
.tour-art img { display: block; border-radius: 8px; }
.tour-art i { font: 700 18px/34px var(--ui); color: var(--ink-2); }
.tour-x { position: absolute; top: 6px; right: 6px; width: 38px; height: 38px; display: grid; place-items: center; border: 0; border-radius: 50%; background: none; color: var(--ink-2); cursor: pointer; }
.tour-x:hover { background: var(--sunk); color: var(--ink); }
.tour-x svg { width: 18px; height: 18px; fill: none; stroke: currentColor; stroke-width: 2.4; stroke-linecap: round; }
.tour-f { display: flex; align-items: center; gap: 8px; margin-top: 12px; }
.tour-f .n { margin-right: auto; font: 600 13px var(--ui); color: var(--ink-2); white-space: nowrap; }
.tour-f button, .tour-offer .b button { min-height: 40px; padding: 0 16px; border-radius: 9px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); font: 600 14.5px var(--ui); cursor: pointer; touch-action: manipulation; }
.tour-f button.go, .tour-offer .b button.go { background: var(--maroon); border-color: var(--maroon); color: var(--on-maroon); }
.tour-card :focus-visible, .tour-offer :focus-visible { outline: 3px solid var(--p-blue); outline-offset: 2px; }
.tour-offer { right: max(16px, env(safe-area-inset-right, 0px)); bottom: calc(18px + env(safe-area-inset-bottom, 0px)); width: min(340px, calc(100vw - 24px)); padding: 13px 16px 14px; border-left: 5px solid var(--maroon); z-index: 44; }
.tour-offer .b { display: flex; gap: 8px; margin-top: 11px; }
@media (max-width: 1100px) { .tour-offer.up { bottom: calc(96px + env(safe-area-inset-bottom, 0px)); } }
@media (max-width: 560px) { .tour-offer { right: 12px; } .tour-offer.up { bottom: calc(132px + env(safe-area-inset-bottom, 0px)); } }
.tour-n { display: none; }
@media (max-width: 760px) { .tour-w { display: none; } .tour-n { display: inline; } }   /* no "On this page" in the path there */
html.touring.slides .spill { opacity: 1; }
html.touring .tour-offer, html.slides .tour-offer, html.printing .tour-offer { display: none; }
@media (prefers-reduced-motion: no-preference) { .tour-offer { animation: tourIn .35s ease-out; } @keyframes tourIn { from { opacity: 0; transform: translateY(14px); } } }
@media print { .tour-dim, .tour-stop, .tour-ring, .tour-card, .tour-offer { display: none !important; } }`;
    document.head.appendChild(s);
  }
  const X = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>';

  /* ===== the offer ===== */
  let card = null;
  function offer() {
    if (Tour.on || card || get(KEY) || document.hidden || (window.Welcome && Welcome.on)) return;   // after the welcome (js/welcome.js), which calls this again
    const h = location.hash;
    if (h && !/^#\/?(home$|lecture-[\d-]+(\/|$))/.test(h)) return;   // the home page and the notes only: slides may be on a projector
    css();
    card = document.createElement('div');
    card.className = 'tour-offer' + (/lecture/.test(h) ? ' up' : ''); card.setAttribute('role', 'region'); card.setAttribute('aria-label', 'Site tour');
    card.innerHTML = `<b class="t">New here?</b><p>See the notes, slides, drawing tools and labs in a short tour. You can also take it later, from the top of any page.</p><div class="b"><button type="button" class="go">Show me around</button><button type="button" class="no">No thanks</button></div>`;
    $('.go', card).onclick = () => start();
    $('.no', card).onclick = closeOffer;
    document.body.appendChild(card);
  }
  function closeOffer() { put(KEY, 'seen'); if (card) card.remove(); card = null; }

  /* ===== running it ===== */
  // The notes unit being read, so that the end of the tour comes back to it.
  function place() {
    const h = location.hash.replace(/^#\/?/, '').split('/')[0];
    const p = { hash: !h || h === 'tour' ? 'home' : h, y: scrollY };
    if (/^lecture-[\d-]*\d$/.test(p.hash)) {
      const u = [...document.querySelectorAll('#chap .unit')].filter(seen).filter(e => e.getBoundingClientRect().top < innerHeight * 0.4).pop();
      if (u && u.dataset.id && scrollY > 200) p.unit = u.dataset.id;
    }
    return p;
  }
  function start() {
    if (Tour.on) return;
    closeOffer(); css();
    STEPS = ALL.filter(s => !(s.skip && s.skip())); at = -1;
    from = place(); lastFocus = document.activeElement;
    try { from.slide = sessionStorage.getItem('slide-4.2'); } catch (e) { /* storage unavailable */ }
    if (window.Ink && Ink.tool) Ink.setTool(null);
    Tour.on = true; root.classList.add('touring');
    ui = {};
    for (const k of ['stop', 'dim', 'ring', 'card']) { ui[k] = document.createElement('div'); ui[k].className = 'tour-' + k; document.body.appendChild(ui[k]); }
    ui.card.setAttribute('role', 'dialog'); ui.card.setAttribute('aria-label', 'Site tour');
    go(0);
    raf = requestAnimationFrame(follow);
  }
  const leave = () => { if (STEPS[at] && STEPS[at].off) STEPS[at].off(); };
  function go(i) {
    leave(); at = i; els = []; moved = false; settle = performance.now() + 8000;
    const s = STEPS[i], last = i === STEPS.length - 1;
    ui.card.innerHTML = `<button type="button" class="tour-x" aria-label="Close the tour" title="Close the tour (Esc)">${X}</button><h2 id="tourT">${s.title}</h2>${s.art || ''}<p id="tourP">${s.text}</p>
      <div class="tour-f"><span class="n">${i + 1} of ${STEPS.length}</span>${i ? '<button type="button" class="back">Back</button>' : ''}<button type="button" class="go" aria-describedby="tourT tourP">${last ? 'Done' : 'Next'}</button></div>`;
    ui.card.setAttribute('aria-modal', String(!s.touch));
    $('.tour-x', ui.card).onclick = end;
    if (i) $('.back', ui.card).onclick = () => go(at - 1);
    $('.go', ui.card).onclick = () => (last ? end() : go(at + 1));
    if (location.hash !== '#' + s.hash) { going = '#' + s.hash; location.hash = s.hash; }
    $('.go', ui.card).focus({ preventScroll: true });
  }
  function find(s) {
    if (typeof s.at === 'function') return s.at();
    const e = [...document.querySelectorAll(s.at)].find(seen);
    return e ? [e] : [];
  }
  // The box around what is lit up, cut to the window.
  function box() {
    const r = els.map(e => e.getBoundingClientRect()).filter(b => b.width && b.height);
    if (!r.length) return null;
    return { l: Math.min(...r.map(b => b.left)), t: Math.min(...r.map(b => b.top)), r: Math.max(...r.map(b => b.right)), b: Math.max(...r.map(b => b.bottom)) };
  }
  const topBar = () => Math.max(0, ...['.appbar', '.lecbar'].map(k => $(k)).filter(seen).filter(e => getComputedStyle(e).position === 'sticky').map(e => e.getBoundingClientRect().bottom));   // on a phone the second one scrolls away
  // Once per frame: the page may still be loading, growing or scrolled by the reader, and the light follows its target.
  let sig = '';
  function follow() {
    raf = Tour.on ? requestAnimationFrame(follow) : 0;
    if (!Tour.on) return;
    const s = STEPS[at], now = performance.now(), W = innerWidth, H = innerHeight;
    if (!els.length || !els.every(e => e.isConnected && seen(e))) {
      const was = els.length; els = find(s);
      if (els.length && !was) settle = Math.min(settle, now + 1600);
    }
    let b = box();
    const bar = els.length && els[0].closest('.lecbar, .spill, .appbar'), fixed = bar && /fixed|sticky/.test(getComputedStyle(bar).position), head = fixed ? 0 : topBar();   // on a phone the line with the path scrolls with the page
    if (b && !moved && now < settle) {   // bring it into view, and keep it there while the page settles
      const h = b.b - b.t, small = W < 700, room = H - head - (small ? ui.card.offsetHeight + 24 : 0);
      const want = head + Math.max(18, Math.min((room - h) / 2, 130));
      if (!fixed && Math.abs(b.t - want) > 3) { window.scrollBy({ top: b.t - want, behavior: 'instant' }); b = box(); }
    }
    const pad = 7, on = b && b.b > head && b.t < H, q = on ? { l: Math.max(3, b.l - pad), t: Math.max(head + 3, b.t - pad - (s.tab ? 14 : 0)), r: Math.min(W - 3, b.r + pad), b: Math.min(H - 3, b.b + pad) } : null;
    const cw = ui.card.offsetWidth, ch = ui.card.offsetHeight, key = [at, W, H, cw, ch].concat(q ? [q.l, q.t, q.r, q.b].map(Math.round) : []).join();
    if (key === sig) return;
    sig = key;
    ui.ring.style.display = q ? '' : 'none';
    ui.stop.style.display = s.touch ? 'none' : '';
    if (q) {
      const c = Math.max(0, Math.min(10, (q.r - q.l) / 2, (q.b - q.t) / 2));   // rounded corners
      Object.assign(ui.ring.style, { left: q.l - 3 + 'px', top: q.t - 3 + 'px', width: q.r - q.l + 'px', height: q.b - q.t + 'px' });
      ui.dim.style.clipPath = `path(evenodd, "M0 0H${W}V${H}H0Z M${q.l + c} ${q.t}H${q.r - c}a${c} ${c} 0 0 1 ${c} ${c}V${q.b - c}a${c} ${c} 0 0 1 ${-c} ${c}H${q.l + c}a${c} ${c} 0 0 1 ${-c} ${-c}V${q.t + c}a${c} ${c} 0 0 1 ${c} ${-c}Z")`;
    } else ui.dim.style.clipPath = '';
    // the card goes where there is room: below, above, right, left; else over the target, at the bottom
    const g = 14, cx = x => Math.max(12, Math.min(W - cw - 12, x)), cy = y => Math.max(12, Math.min(H - ch - 12, y));
    let x = (W - cw) / 2, y = (H - ch) / 2;
    if (q) {
      x = cx((q.l + q.r - cw) / 2);
      if (H - q.b >= ch + g + 8) y = q.b + g;
      else if (q.t >= ch + g + 8) y = q.t - ch - g;
      else if (W - q.r >= cw + g + 8) { x = q.r + g; y = cy(q.t); }
      else if (q.l >= cw + g + 8) { x = q.l - cw - g; y = cy(q.t); }
      else { x = cx(q.r - cw - 10); y = H - ch - 12; }
    }
    ui.card.style.left = Math.round(x) + 'px'; ui.card.style.top = Math.round(y) + 'px';
  }
  // Ends the tour. `stay` = the visitor has gone somewhere else on their own.
  function end(stay) {
    if (!Tour.on) return;
    leave(); cancelAnimationFrame(raf); Object.values(ui).forEach(e => e.remove()); ui = null; sig = '';
    root.classList.remove('touring'); going = '';
    try { if (from.slide == null) sessionStorage.removeItem('slide-4.2'); else sessionStorage.setItem('slide-4.2', from.slide); } catch (e) { /* storage unavailable */ }
    const back = '#' + from.hash + (from.unit ? '/' + from.unit : '');
    if (stay !== true) {
      if (location.hash.replace(/^#?$/, '#home') !== back) {
        location.hash = back;
        if (!from.unit) setTimeout(() => window.scrollTo({ top: from.y, behavior: 'instant' }), 60);
      } else window.scrollTo({ top: from.y, behavior: 'instant' });
    }
    setTimeout(() => { Tour.on = false; if (lastFocus && lastFocus.isConnected && seen(lastFocus)) lastFocus.focus({ preventScroll: true }); }, 0);
  }

  /* ===== keys, links, the address ===== */
  window.addEventListener('keydown', e => {
    if (!Tour.on || !ui) return;
    const inCard = ui.card.contains(e.target), inTarget = STEPS[at].touch && els.some(x => x.contains(e.target));
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); end(); return; }
    if (inTarget || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'Tab' && !STEPS[at].touch) {
      const b = [...ui.card.querySelectorAll('button')], k = b.indexOf(document.activeElement);
      e.preventDefault(); b[(k + (e.shiftKey ? -1 : 1) + b.length) % b.length].focus();
    } else if (e.key === 'ArrowRight') { e.preventDefault(); if (at < STEPS.length - 1) go(at + 1); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); if (at) go(at - 1); }
    e.stopPropagation();   // the site's own keys rest meanwhile; Enter and Space still press the card's buttons
    if (!inCard && e.key === ' ') e.preventDefault();
  }, true);
  ['wheel', 'touchmove'].forEach(t => window.addEventListener(t, () => { moved = true; }, { passive: true }));
  document.addEventListener('click', e => {
    const a = e.target.closest && e.target.closest('[data-tour], a[href="#tour"]');
    if (a) { e.preventDefault(); start(); }
  });
  window.addEventListener('hashchange', () => {
    if (/^#\/?tour$/.test(location.hash)) { history.replaceState(null, '', '#home'); start(); return; }
    if (Tour.on && ui && location.hash !== going && location.hash !== '#' + STEPS[at].hash) end(true);
    if (card) { if (/^#\/?(home$|lecture-[\d-]+(\/|$))/.test(location.hash) || !location.hash) card.classList.toggle('up', /lecture/.test(location.hash)); else { card.remove(); card = null; } }
  });
  window.addEventListener('load', () => {
    if (/^#\/?tour$/.test(location.hash)) { history.replaceState(null, '', '#home'); start(); return; }
    if (isNew) setTimeout(offer, 2500);
  });
})();
