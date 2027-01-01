/* Course site: plan-driven chapters and sections, router, notes/slides, classroom tools,
   search, glossary, references, simulation index, progress, print/save,
   pen dock, feedback wiring. The course plan itself lives in js/course-plan.js. */
(function () {
  'use strict';

  /* ===== course plan ===== */
  const PLAN = window.COURSE_PLAN;
  const COURSE = Object.assign({}, PLAN.course);
  const CHAPTERS = PLAN.chapters;
  const pad = n => String(n).padStart(2, '0');
  const VER = () => '?v=' + (window.SITE_VERSION || '');
  CHAPTERS.forEach(c => {
    (c.sections || []).forEach((s, i) => {
      s.ch = c; s.m = i + 1; s.pid = c.n + '.' + (i + 1);
      s.file = `lectures/ch${pad(c.n)}/${pad(i + 1)}-${s.slug}.html`;
      s.ready = (PLAN.ready || []).includes(s.pid);
      s.min = (PLAN.minutes || {})[s.slug] || 0;
      // Core, Optional or Self-study (the refresher and the self-study chapter); what the tags mean is said on the home page
      s.tag = c.review || c.selfStudy ? 'Self-study' : (PLAN.core || []).includes(s.slug) ? 'Core' : 'Optional';
    });
    c.readySecs = (c.sections || []).filter(s => s.ready);
  });
  const chByN = n => CHAPTERS.find(c => c.n === n);
  const READY = CHAPTERS.flatMap(c => c.readySecs);
  const CORE = READY.filter(s => s.tag === 'Core');
  const hours = list => Math.round(list.reduce((t, s) => t + s.min, 0) / 60);
  const secHash = (s, asSlides) => `#lecture-${s.ch.n}-${s.m}${asSlides ? '-slides' : ''}`;
  // The site shows no term, dates or weeks, so it can be reused in any teaching setting (instructor, Nov 2026).
  const featured = CHAPTERS.find(c => c.readySecs.length && !c.review && !c.selfStudy) || CHAPTERS.find(c => c.readySecs.length);
  // The last section opened in this browser, for the home page's Continue card.
  const LKEY = 'entc689-last';
  const lastOpened = () => { try { const l = JSON.parse(localStorage.getItem(LKEY) || 'null'); const s = l && READY.find(x => x.pid === l.pid); return s ? { s, slides: !!l.slides } : null; } catch (e) { return null; } };

  const G = window.GD, $ = id => document.getElementById(id), root = document.documentElement;
  // iPad (which reports itself as a Mac) and iPhone, in Safari, Chrome or any other browser there
  const IOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const PHONE = IOS && /iPhone|iPod/.test(navigator.userAgent);
  // Safari's engine: Safari on a Mac, and every browser on iPad and iPhone
  const SAFARI = IOS || (/Safari\//.test(navigator.userAgent) && !/Chrome|Chromium|Edg|Android/.test(navigator.userAgent));
  const motion = () => !G.reducedMotion();
  // How to scroll to a place on the page: a short hop glides, a long one (more than two windows away) is instant.
  const glide = el => (motion() && Math.abs(el ? el.getBoundingClientRect().top : scrollY) < 2 * innerHeight ? 'smooth' : 'instant');
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ===== progress (this browser) ===== */
  const PKEY = 'course-progress-v2';
  let prog = {};
  try { prog = JSON.parse(localStorage.getItem(PKEY) || '{}') || {}; } catch (e) { prog = {}; }
  // Progress can be switched off in this browser (instructor, Dec 2026: an instructor does not need it, students may).
  // While it is off nothing is recorded or shown; what was recorded before is kept for when it is switched back on.
  const PONKEY = 'course-progress-on';
  let progOn = true;
  try { progOn = localStorage.getItem(PONKEY) !== '0'; } catch (e) { /* ignore */ }
  window.Progress = {
    mark(kind, id) { if (!progOn || (window.Tour && Tour.on)) return;   // the site tour (js/tour.js) passes through a section without reading it
 prog[kind] = prog[kind] || {}; if (prog[kind][id]) return; prog[kind][id] = Date.now(); try { localStorage.setItem(PKEY, JSON.stringify(prog)); } catch (e) { /* ignore */ } renderHome(); renderOtpProg(); },
    has(kind, id) { return progOn && !!(prog[kind] && prog[kind][id]); },
    count(kind) { return progOn ? Object.keys(prog[kind] || {}).length : 0; },
    // Practice results, one entry per section slug: { of: questions, s: { question number: 0 to 1 } }.
    // score(slug, null) forgets a section's results ("Start over").
    score(slug, n, s, of) {
      if (!progOn || (window.Tour && Tour.on)) return;
      const all = prog.pq = prog.pq || {};
      if (n == null) delete all[slug]; else { const e = all[slug] = all[slug] || { s: {} }; e.of = of; e.s[n] = s; }
      try { localStorage.setItem(PKEY, JSON.stringify(prog)); } catch (e) { /* ignore */ }
      document.querySelectorAll('[data-ps]').forEach(x => { if (x.dataset.ps === slug) x.innerHTML = scoreText(slug); });
      renderOtpProg();
    },
    scores(slug) { const e = progOn && prog.pq && prog.pq[slug]; return e ? Object.assign({}, e.s) : {}; },
    on() { return progOn; },
    set(on) {
      progOn = !!on;
      try { localStorage.setItem(PONKEY, progOn ? '1' : '0'); } catch (e) { /* ignore */ }
      renderHome(); renderSideNav(); renderOtpProg();
    }
  };

  // A section's practice so far: { n: answered, of: questions, sum: points }, or null
  function practiceOf(slug) {
    const e = progOn && prog.pq && prog.pq[slug]; if (!e) return null;
    const v = Object.values(e.s); return v.length ? { n: v.length, of: e.of || v.length, sum: v.reduce((a, b) => a + b, 0) } : null;
  }
  function scoreText(slug) {
    const p = practiceOf(slug); if (!p) return '';
    return `<span title="Practice: ${+p.sum.toFixed(1)} points, ${p.n} of ${p.of} questions answered">${+p.sum.toFixed(1)}/${p.of}</span>`;
  }

  /* ===== Show practice, Show Python, Show references: on unless switched off in this browser (setShown, below) ===== */
  const SHOWKEY = { practice: 'entc689-practice', py: 'entc689-python', refs: 'entc689-references' };
  const shown = { practice: true, py: true, refs: true }, away = { practice: null, py: null, refs: null };   // away: the units taken out of the open section, and the line that stands in for them
  try { Object.keys(SHOWKEY).forEach(k => { shown[k] = localStorage.getItem(SHOWKEY[k]) !== '0'; }); } catch (e) { /* ignore */ }

  /* ===== saving files ===== */
  let downloadsCap = null;
  if (window.claude && window.claude.use) window.claude.use('downloads').then(d => { downloadsCap = d; }).catch(() => {});
  window.CourseSave = async function (filename, text, type) {
    if (downloadsCap) { try { await downloadsCap.save({ filename, data: new Blob([text], { type: type || 'text/plain' }) }); return; } catch (e) { /* declined or failed */ return; } }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type: type || 'text/plain' }));
    a.download = filename; document.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  };

  /* ===== files ===== */
  const cache = {};
  // a failed fetch is dropped from the cache, so opening the page again retries it
  const fetchText = path => (cache[path] = cache[path] || fetch(path + VER()).then(r => { if (!r.ok) throw new Error(r.status); return r.text(); })
    .catch(e => { delete cache[path]; throw e; }));
  const fetchSection = s => fetchText(s.file);
  const coursePy = () => fetchText('py/course.py').catch(() => '# course.py could not be loaded\n');
  function parseMeta(html) {
    const m = html.match(/<script type="application\/json" class="lecture-meta">([\s\S]*?)<\/script>/);
    try { return m ? JSON.parse(m[1]) : {}; } catch (e) { console.warn('lecture-meta is not valid JSON'); return {}; }
  }
  // resolves true when the script ran, false when it failed (callers carry on without it); a failure is not cached
  // and its tag is removed, so the next call loads it again
  const loaded = {};
  const loadScript = src => (loaded[src] = loaded[src] || new Promise(res => {
    const s = document.createElement('script');
    s.src = src + VER(); s.onload = () => res(true);
    s.onerror = () => { console.warn('Could not load ' + src); delete loaded[src]; s.remove(); res(false); };
    document.head.appendChild(s);
  }));
  window.siteScript = loadScript;   // for js/welcome.js: one list of loaded files, so that no file runs twice
  // MathJax, once it is ready. It loads on its own, so on a slow connection a section can be on the page first.
  const mathReady = () => new Promise((ok, no) => {
    let n = 0;
    (function look() {
      const mj = window.MathJax;
      if (mj && mj.startup && mj.startup.promise) mj.startup.promise.then(() => ok(mj), no);
      else if (++n > 600) no(new Error('MathJax did not load')); else setTimeout(look, 100);
    })();
  });

  /* ===== state ===== */
  let view = 'home', slides = false, sec = null, lecN = null, units = [], cur = 0, meta = {};
  let loadTok = 0, loadFailed = null, notShown = null;   // the section load in flight (newest wins), a section whose load failed, and one of those with no text on the page
  const instances = new Map();   // element -> widget instance
  // ctx.section: the open section. Widgets must use this, not the address: #lecture-4 opens 4.1 without naming it.
  const ctx = { instanceOf: el => (el ? instances.get(el) : null), get section() { return sec; } };
  // Inline formulas wider than a phone column (about 34ex, read from the SVG MathJax
  // writes, so it works for hidden units too) get .mjx-long; on narrow screens
  // index.html lets only those scroll sideways instead of widening the page.
  // The others keep the punctuation that follows them on their own line: browsers
  // would otherwise break between a formula and its period.
  function eqEdges(q) {   // which edges of a wide formula hide more of it
    const more = q.scrollWidth - q.clientWidth;
    q.classList.toggle('more-l', more > 3 && q.scrollLeft > 3); q.classList.toggle('more-r', more > 3 && q.scrollLeft < more - 3);
  }
  function watchEq(q) {
    eqEdges(q); if (q._eq) return; q._eq = true;
    q.addEventListener('scroll', () => eqEdges(q), { passive: true });
    if (window.ResizeObserver) new ResizeObserver(() => eqEdges(q)).observe(q);
  }
  function markLongMath(root) {
    root.querySelectorAll('mjx-container[display="true"]').forEach(m => { if (!m.closest('svg')) watchEq(m); }); keyTips(root);
    root.querySelectorAll('mjx-container:not([display="true"])').forEach(m => {
      if (m.closest('.eq, svg.fig')) return;
      const svg = m.querySelector(':scope > svg');
      const wa = svg ? svg.getAttribute('width') || '' : '';
      if (/ex$/.test(wa) && parseFloat(wa) > 34) { m.classList.add('mjx-long'); return; }
      const next = m.nextSibling, mark = next && next.nodeType === 3 && !m.parentNode.classList.contains('mjx-glue') && next.data.match(/^[.,;:?!)\]]+/);
      if (!mark) return;
      const s = document.createElement('span');
      s.className = 'mjx-glue'; s.style.whiteSpace = 'nowrap';
      m.replaceWith(s); next.splitText(mark[0].length); s.append(m, next);
    });
  }
  function initWidgets(scope) {
    scope.querySelectorAll('[data-widget]').forEach(el => {
      if (instances.has(el)) return;
      const f = window.Widgets && window.Widgets[el.dataset.widget];
      if (!f) { el.innerHTML = '<div class="soon-note">This simulation could not load.</div>'; el.dataset.widgetError = 'missing'; return; }
      try { instances.set(el, f(el, ctx) || { redraw() {} }); addDetails(el); } catch (e) { console.error(e); el.innerHTML = '<div class="soon-note">This simulation failed to start.</div>'; el.dataset.widgetError = 'crashed'; }
    });
  }
  // "Details" on every simulation, slides only (instructor, Dec 2026; hidden in the notes by CSS, where the same text
  // already sits under the simulation): a panel over the right part of the simulation with the unit's notes text.
  // The panel is absolutely placed: no height change.
  function addDetails(el) {
    const head = el.querySelector(':scope > .bench-h'), unit = el.closest('.unit');
    if (!head || !unit || head.querySelector('.bench-det')) return;
    const notes = () => [...unit.querySelectorAll(':scope > p.notes-only, :scope > ul.notes-only, :scope > ol.notes-only')];
    if (!notes().length) return;
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'bench-det'; b.setAttribute('aria-expanded', 'false');
    // The icon is a styled <i>, not an <svg>: widgets look up their own drawing with el.querySelector('svg') after a click,
    // and an icon svg here, earlier in the DOM, would be found first.
    b.innerHTML = '<i class="bd-ico" aria-hidden="true">i</i><span>Details</span>';
    head.appendChild(b);
    let panel = null;
    const close = () => { if (!panel) return; panel.hidden = true; b.setAttribute('aria-expanded', 'false'); b.querySelector('span').textContent = 'Details'; b.focus(); };
    b.onclick = () => {
      if (panel && !panel.hidden) { close(); return; }
      if (!panel) {
        panel = document.createElement('div'); panel.className = 'bench-more'; panel.setAttribute('role', 'region'); panel.setAttribute('aria-label', 'Details about this simulation');
        panel.innerHTML = '<div class="bm-h"><b>About this simulation</b><button type="button" class="bm-x" aria-label="Close details">Close</button></div><div class="bm-b"></div>';
        notes().forEach(n => { const c = n.cloneNode(true); c.classList.remove('notes-only'); panel.querySelector('.bm-b').appendChild(c); });
        panel.querySelector('.bm-x').onclick = close;
        panel.addEventListener('keydown', e => { if (e.key === 'Escape') { e.stopPropagation(); close(); } });
        el.appendChild(panel);
      }
      panel.style.top = head.offsetHeight + 'px';
      panel.hidden = false; b.setAttribute('aria-expanded', 'true'); b.querySelector('span').textContent = 'Hide details';
      panel.querySelector('.bm-b').scrollTop = 0; panel.querySelector('.bm-x').focus();
    };
  }
  function destroyWidgets(scope) {
    [...instances.keys()].forEach(el => { if (!scope || scope.contains(el)) { const i = instances.get(el); try { i.destroy && i.destroy(); } catch (e) { /* ignore */ } instances.delete(el); } });
  }
  const redrawIn = scope => instances.forEach((inst, el) => { if (scope.contains(el)) { try { inst.redraw(); } catch (e) { /* ignore */ } } });

  /* ===== router ===== */
  const VIEWS = ['home', 'lecture', 'playgrounds', 'play', 'lab', 'glossary', 'references', 'resources', 'review', 'icons', 'design', 'license', 'teach', 'shortcuts', 'guide', 'vote', 'feedback'];
  async function route() {
    // "#/lecture-…" is the same address as "#lecture-…": giscus keeps the part after # in a discussion's link only when it starts with "/"
    const h = (location.hash || '#home').replace(/^#\//, '#');
    let m;
    closeMenus();
    // an optional "/unit-id" opens one subsection, or one slide: the links in comments (js/feedback.js) use it
    if ((m = h.match(/^#lecture-(\d+)(?:-(\d+))?(-slides)?(?:\/([\w.-]+))?$/))) {
      if (m[4] || h !== location.hash) history.replaceState(null, '', h.split('/')[0]);   // the address then names the section, as everywhere else
      // in the notes, 'jump' keeps showSection from going back to the slide you came from (see takeJump)
      if (m[4] && !m[3]) try { sessionStorage.setItem('jump', m[4]); } catch (e) { /* ignore */ }
      await showSection(+m[1], m[2] ? +m[2] : 0, !!m[3]);
      if (m[4]) { takeJump(); openUnit(m[4]); }
      return;
    }
    if (h !== (location.hash || '#home')) history.replaceState(null, '', h);
    if ((m = h.match(/^#vote-([\w-]+)$/))) { setView('vote'); startVote(m[1]); return; }
    if ((m = h.match(/^#review-(\d+)$/))) { setView('review'); markPage('review:' + m[1]); renderReview(+m[1]); return; }
    if ((m = h.match(/^#play-([\w-]+)(?:\?(.*))?$/))) { setView('play'); markPage('play:' + m[1]); renderPlay(m[1], m[2] || ''); return; }
    const v = h.slice(1);
    setView(VIEWS.includes(v) && !/^(lecture|play|review|vote)$/.test(v) ? v : 'home');   // those four need a number or a name after them
  }
  /* ===== the drawing tools on every page (instructor, Dec 31, 2026) =====
     Outside the sections a page is one unit for the pen: the column with its text, so that the marks keep their place in a window of another
     width (.inkpage; its id is "page:glossary", "play:<lab>" or "review:<part>"). The toolbar has only the drawing tools there (CSS). Not on
     the voting page of a phone, and not in the World of neurons, which fills the window with its own controls. */
  const TOOLSKEY = 'entc689-tools', NO_TOOLS = /^(page:vote|play:world)$/;
  let pageUnit = null, toolsOn = true;
  try { toolsOn = localStorage.getItem(TOOLSKEY) !== '0'; } catch (e) { /* storage off */ }
  const mayDraw = () => view === 'lecture' || !!pageUnit;
  let pageH = 0, pageT = 0;
  const pageSize = new ResizeObserver(es => { const h = es[es.length - 1].contentRect.height; if (Math.abs(h - pageH) < 1) return; pageH = h; clearTimeout(pageT); pageT = setTimeout(() => { if (pageUnit) Ink.redrawAll(); }, 60); });   // the page got longer: a search, an opened part, a lab
  function markPage(id) {
    endGenie();
    const el = id && !NO_TOOLS.test(id) ? $('v-' + view).firstElementChild : null;
    if (pageUnit && pageUnit !== el) { pageSize.unobserve(pageUnit); const c = pageUnit.querySelector(':scope > .ink-layer'); if (c) c.width = c.height = 0; }   // an iPad has little memory for canvases
    pageUnit = el; pageH = 0;
    if (el) { el.dataset.id = id; el.classList.add('inkpage'); Ink.attach([el]); pageSize.observe(el); setTopBars(); }
    showTools(); if (el) syncPill();
  }
  function showTools() {
    const may = mayDraw();
    $('sPill').hidden = !may || !(toolsOn || PRES); $('toolTab').hidden = !may || toolsOn || PRES;
    root.classList.toggle('notools', !toolsOn && !PRES);   // the slides' top bar then has the buttons that are otherwise in the toolbar only
    document.querySelectorAll('.pswitch[data-tools]').forEach(b => b.setAttribute('aria-checked', String(toolsOn)));
  }
  /* The toolbar flows into the pen button in the corner, like a window into the Dock of a Mac, and out of it again, so that one sees where it
     went (instructor, Dec 31, 2026). A copy moves, never the toolbar itself: its buttons run along a curve into the corner button, the near end
     first, and the bar around them is one drawn outline that narrows to a neck. t = 0: in its place, t = 1: inside the corner button. */
  let genie = null;
  function endGenie() { const g = genie; genie = null; if (g) g.end(); }
  function makeGenie(hide, t) {   // called while the toolbar is laid out; returns the function that starts the motion
    const pill = $('sPill'), tab = $('toolTab'), was = tab.hidden; tab.hidden = false;
    const R = pill.getBoundingClientRect(), T = tab.getBoundingClientRect(), cs = getComputedStyle(pill), seen = cs.visibility === 'visible' && getComputedStyle(tab).visibility === 'visible', tabZ = getComputedStyle(tab).zIndex;
    tab.hidden = was;
    if (!R.width || !T.width || !seen) return null;
    const ghost = document.createElement('div'), copy = pill.cloneNode(true), face = tab.cloneNode(true);
    ghost.className = 'genie'; ghost.setAttribute('aria-hidden', 'true'); ghost.inert = true;
    ghost.style.cssText = `position:fixed;inset:0;pointer-events:none;z-index:${tabZ}`;
    const skin = `fill="${cs.backgroundColor}" stroke="${cs.borderTopColor}" stroke-width="1.5"`, glass = /blur/.test(cs.backdropFilter || cs.webkitBackdropFilter || '');
    ghost.innerHTML = `<svg width="100%" height="100%" style="position:absolute;inset:0;overflow:visible">${glass ? '<path style="fill:var(--surface)" opacity=".94"/>' : ''}<path ${skin}/></svg>`;
    copy.querySelectorAll('.pmenu').forEach(x => x.remove());
    [copy, face, ...copy.querySelectorAll('[id]')].forEach(x => x.removeAttribute('id'));
    copy.hidden = false; ghost.appendChild(copy);
    if (!hide) { face.hidden = false; ghost.appendChild(face); }   // the corner button, which fades as the toolbar leaves it
    const paths = ghost.firstElementChild.querySelectorAll('path');   // not the icons of the copy
    // u runs along the bar towards the corner button, v across it
    const up = R.height > R.width, U = r => (up ? r.top + r.height / 2 : r.left + r.width / 2), V = r => (up ? r.left + r.width / 2 : r.top + r.height / 2);
    const len = up ? R.height : R.width, half = (up ? R.width : R.height) / 2, u0 = U(R) - len / 2, mid = V(R), tu = U(T), tv = V(T), rad = Math.min(half, parseFloat(cs.borderTopLeftRadius) || 0);
    const q = tv - mid, a = Math.max(u0 + 0.3 * len, Math.min(u0 + len, tu - Math.max(70, Math.min(260, Math.abs(q) / 2)))), p = tu - a;   // the curve leaves the bar at a; a long way down takes a wide bend
    const C = [[a, mid], [a + 0.6 * p, mid], Math.abs(q) > 80 ? [tu, tv - 0.7 * q] : [tu - p / 2, tv], [tu, tv]], pts = [[a, mid, 0]];
    for (let i = 1, s = 0; i <= 40; i++) {
      const k = i / 40, m = 1 - k, [x, y] = [0, 1].map(j => m * m * m * C[0][j] + 3 * m * m * k * C[1][j] + 3 * m * k * k * C[2][j] + k * k * k * C[3][j]), b = pts[i - 1];
      s += Math.hypot(x - b[0], y - b[1]); pts.push([x, y, s]);
    }
    const end = a + pts[40][2], neck0 = a - 0.45 * len, ease = k => { k = Math.max(0, Math.min(1, k)); return k * k * (3 - 2 * k); };
    const along = s => {   // a place on the bar's line and then on the curve: [u, v, angle]
      if (s <= a) return [s, mid, 0];
      let i = 1; while (i < 40 && pts[i][2] < s - a) i++;
      const b = pts[i - 1], c = pts[i], k = Math.min(1, (s - a - b[2]) / (c[2] - b[2] || 1));
      return [b[0] + k * (c[0] - b[0]), b[1] + k * (c[1] - b[1]), Math.atan2(c[1] - b[1], c[0] - b[0])];
    };
    const went = s0 => s0 + (end - s0) * ease((t - 0.12 - 0.28 * (1 - (s0 - u0) / len)) / 0.6);   // the near end leaves first
    const at = s0 => {
      const g = ease(t / 0.45), s = went(s0), [u, v, w] = along(s);
      return { u: s + g * (u - s), v: mid + g * (v - mid), w: g * w, k: 1 - g * 0.84 * ease((s - neck0) / (end - neck0)) };
    };
    const items = () => [...copy.children].flatMap(x => (x.classList.contains('pinks') ? [...x.children] : [x])).map(el => ({ el, r: el.getBoundingClientRect() })).filter(x => x.r.width);
    const rim = [0, 0.3, 1, 2.2, 4, 6.5, 10, 14].map(d => d * rad / 20).flatMap(d => [u0 + d, u0 + len - d]).concat([...Array(81).keys()].map(i => u0 + rad + (len - 2 * rad) * i / 80)).sort((x, y) => x - y);   // closer together at the round ends
    const draw = list => {
      const one = [], two = [];
      for (const s0 of rim) {
        const d = Math.min(rad, s0 - u0, u0 + len - s0), o = at(s0), h = o.k * (half - rad + Math.sqrt(Math.max(0, rad * rad - (rad - d) * (rad - d)))), x = Math.sin(o.w) * h, y = Math.cos(o.w) * h;
        const put = (u, v) => (up ? v.toFixed(1) + ' ' + u.toFixed(1) : u.toFixed(1) + ' ' + v.toFixed(1));
        one.push(put(o.u + x, o.v - y)); two.unshift(put(o.u - x, o.v + y));
      }
      paths.forEach(e => e.setAttribute('d', 'M' + one.concat(two).join('L') + 'Z'));
      for (const { el, r } of list) {
        const s0 = U(r), c = (V(r) - mid), o = at(s0), long = Math.max(0.05, Math.min(1.25, (went(s0 + 1) - went(s0 - 1)) / 2));
        const du = o.u - Math.sin(o.w) * c * o.k - s0, dv = o.v + Math.cos(o.w) * c * o.k - V(r);
        el.style.transform = `translate(${(up ? dv : du).toFixed(1)}px,${(up ? du : dv).toFixed(1)}px) rotate(${(up ? -o.w : o.w).toFixed(3)}rad) scale(${(up ? o.k : long).toFixed(3)},${(up ? long : o.k).toFixed(3)})`;
      }
    };
    return () => {
      const real = hide ? tab : pill, me = { get t() { return t; }, end() {   // the real one takes over; on the slides it then fades when the mouse rests
        cancelAnimationFrame(raf); ghost.remove();
        real.style.transition = 'none'; real.style.opacity = '1'; real.getBoundingClientRect(); real.style.transition = real.style.opacity = '';
      } };
      let raf = 0, last = 0;
      real.style.transition = 'none'; real.style.opacity = hide ? '1' : '0';
      tab.before(ghost); const list = items(); draw(list);   // under the corner button, which comes after it
      if (!hide) face.animate([{ opacity: 1, transform: 'none' }, { opacity: 0, transform: 'scale(.6)' }], { duration: 300, fill: 'forwards' });
      const step = now => {
        t += (hide ? 1 : -1) * Math.min(34, last ? now - last : 0) / (hide ? 640 : 560); last = now;
        if (hide ? t < 1 : t > 0) { draw(list); raf = requestAnimationFrame(step); return; }
        endGenie();
        if (hide) tab.animate([{ transform: 'none' }, { transform: 'scale(1.18)' }, { transform: 'none' }], { duration: 260, easing: 'ease-out' });
      };
      genie = me; raf = requestAnimationFrame(step);
    };
  }
  function setTools(on, say) {
    const move = toolsOn !== !!on && mayDraw() && !PRES && !document.hidden && !matchMedia('(prefers-reduced-motion: reduce)').matches, t = genie ? genie.t : on ? 1 : 0;
    let go = null;
    const bar = $('sPill'); bar.style.transition = 'none'; wakePill(3000); void getComputedStyle(bar).backgroundColor; bar.style.transition = '';   // in full at once: the genie copies its colors
    endGenie();
    toolsOn = !!on;
    try { if (on) localStorage.removeItem(TOOLSKEY); else localStorage.setItem(TOOLSKEY, '0'); } catch (e) { /* storage off */ }
    if (!on) { $('pMenu').hidden = true; openStyle(null); if (Ink.tool) Ink.setTool(null); if (window.Ruler) Ruler.show(false); }
    if (move && !on) go = makeGenie(true, t);
    showTools(); if (mayDraw()) syncPill();
    if (move && on) go = makeGenie(false, t);
    if (go) go();
    if (say) toast(on ? 'The toolbar is back' : 'The toolbar is hidden on every page. The pen button in the corner, or Shift+H, brings it back.', on ? 1500 : 5000);
  }
  let leftY = null;   // where the notes were left for another page; null = they were left from the slides
  function setView(v) {
    if (view === 'lecture' && v !== 'lecture') {
      leftY = slides ? null : scrollY;
      spot.hidden = blank.hidden = true; overview(false);   // they belong to the slides; the keys that close them work only there
    }
    view = root.dataset.view = v;   // on <html> for design.js: the paper lines can be off in the notes or the Playgrounds only
    if (v !== 'lecture') { slides = false; root.classList.remove('slides'); iosFs(); }
    if (v !== 'lecture' || pageUnit) { if (Ink.tool) Ink.setTool(null); if (window.Ruler) Ruler.show(false); }   // another page starts without a tool in hand
    VIEWS.forEach(x => { const el = $('v-' + x); if (el) el.hidden = x !== v; });
    document.querySelectorAll('[data-nav]').forEach(a => { a.toggleAttribute('aria-current', a.dataset.nav === v); if (a.dataset.nav === v) a.setAttribute('aria-current', 'page'); });
    $('hView').hidden = v !== 'lecture';
    markPage(v === 'lecture' || v === 'play' || v === 'review' ? '' : 'page:' + v);   // a lab and a review have a name of their own: route()
    $('spk').hidden = !(slides && spkOn);
    if (v === 'home') renderHome();
    if (v !== 'play') closePlay();
    if (v !== 'play' && v !== 'lecture') document.title = v !== 'home' && PAGE_FB[v] ? `${PAGE_FB[v]} · ML to Gen AI` : baseTitle;   // tab, history and bookmarks; showSection and renderPlay name theirs
    if (v === 'playgrounds') renderPlaygrounds();
    if (v === 'lab') renderLab();
    if (v === 'glossary') renderGlossary();
    if (v === 'references') renderReferences();
    if (v === 'resources') renderResources();
    if (v === 'icons') renderIcons();
    if (v === 'design') loadScript('js/design-page.js').then(ok => { if (ok) window.DesignPage.render($('designBody')); else $('designBody').textContent = 'This page could not be loaded. Check the connection and open it again.'; });
    if (v === 'license') renderCredits();
    if (v === 'teach') document.querySelectorAll('.teach-path:not(:has(ol))').forEach(d => {   // the paths are written as slugs, so their numbers follow the plan
      const l = d.dataset.teach === 'core' ? CORE : d.dataset.teach.split(' ').map(x => READY.find(s => s.slug === x)).filter(Boolean);
      d.querySelector('summary').insertAdjacentText('beforeend', ` (${l.length} sections, about ${hours(l)} hours of reading)`);
      d.insertAdjacentHTML('beforeend', '<ol>' + l.map(s => `<li><a href="${secHash(s)}">${s.pid} ${esc(s.title)}</a> <small>${s.min} min</small></li>`).join('') + '</ol>');
    });
    if (v === 'feedback') Feedback.renderPage($('v-feedback'), feedbackChapters());
    // "Ask or comment" on every page, not only in the notes (instructor, Dec 2026); a lab and a review part set their own in renderPlay / renderReview
    if (PAGE_FB[v]) Feedback.attachPage(v === 'home' ? document.querySelector('#v-home .home-brand > div') : document.querySelector('#v-' + v + ' .page'), { id: 'page:' + v, title: PAGE_FB[v] });
    if (v !== 'lecture') { window.scrollTo(0, 0); tell(); }
  }
  const PAGE_FB = { home: 'Home page', playgrounds: 'Playgrounds', lab: 'Interactives', glossary: 'Glossary', references: 'References', resources: 'Resources', icons: 'Icons', design: 'Make it yours', license: 'License and credits', teach: 'Teaching with this site', shortcuts: 'Keyboard shortcuts', guide: 'Authoring guide' };
  const feedbackChapters = () => CHAPTERS.filter(c => c.n).map(c => ({ n: c.n, title: c.title, file: c.readySecs.length > 0 }));
  window.addEventListener('hashchange', route);
  const navCh = document.querySelector('[data-nav="lecture"]');
  const syncNavCh = () => { const l = lastOpened(); if (navCh && (l || featured)) navCh.href = l ? '#lecture-' + l.s.ch.n : '#lecture-' + featured.n; };
  syncNavCh();

  /* ===== section view ===== */
  // The unit being read in the notes: the last one whose top is above 30% of the window height.
  function unitInView() {
    const line = innerHeight * 0.3; let k = 0;
    units.forEach((u, i) => { if (u.offsetParent && u.getBoundingClientRect().top <= line) k = i; });
    return k;
  }
  // Height of the bars that stay on top in the notes, so a jump lands below them (CSS --topbars on every unit).
  function setTopBars() {
    let h = 0;
    document.querySelectorAll('.appbar, .lecbar').forEach(b => { if (b.offsetParent !== null && getComputedStyle(b).position === 'sticky') h += b.offsetHeight; });
    root.style.setProperty('--topbars', (h || (IOS && !slides && root.classList.contains('fs') ? 0 : 54)) + 12 + 'px');   // full screen on the iPad has no bars
  }
  // the unit a search result asked for (set by jumpTo), read once and cleared, so it never fires on a later page
  function takeJump() {
    let id = null;
    try { id = sessionStorage.getItem('jump'); sessionStorage.removeItem('jump'); } catch (e) { /* ignore */ }
    return (id && units.find(u => u.dataset.id === id)) || null;
  }
  // Open one unit of the section on screen: its slide, or its place in the notes (again once the math is typeset, which
  // moves the page, unless the reader has scrolled meanwhile). An id that is not in this section leaves its start open.
  function openUnit(id) {
    const k = units.findIndex(u => u.dataset.id === id);
    let u = units[k];
    const hid = u ? null : Object.keys(away).find(h => away[h] && away[h].nodes.some(x => x.dataset.id === id));
    if (view === 'lecture' && hid) {   // a link to a part that is hidden: the line that stands in for it
      toast(HIDES[hid].link, 6000);
      if (slides) return;
      u = away[hid].stub;
    }
    if (view !== 'lecture' || !u) return;
    if (slides) { show(k, 'all'); return; }
    let y = null;
    const go = () => { if (slides || !u.isConnected || (y !== null && Math.abs(scrollY - y) > 4)) return; setTopBars(); u.scrollIntoView(); y = scrollY; };
    const pid = lecN; let n = 0;
    setTimeout(function wait() {
      if (lecN !== pid || slides) return;
      if (!n) go();
      if ($('chap').dataset.typeset === pid) requestAnimationFrame(go); else if (++n < 100) setTimeout(wait, 100);
    }, 120);
  }
  // Where a unit is, for a comment on it (js/feedback.js): its names, notes or slides, and the address that opens it.
  function unitPlace(u) {
    const secName = sec ? `${sec.pid} ${sec.title}` : '', d = u.dataset;
    const name = !d.no || d.level === '1' ? '' : `${d.no} ${u.classList.contains('py') ? 'Python (self-study): ' : ''}${d.title || ''}`;
    const k = units.filter(x => !x.classList.contains('wb')).indexOf(u) + 1;   // pages added in class are not in anyone else's deck
    return { place: [secName, name].filter(Boolean).join(' › ') || d.title || '', view: slides ? `slides, slide ${k}` : 'notes', hash: (sec ? secHash(sec, slides).slice(1) : 'home') + '/' + d.id };
  }
  async function showSection(n, m, asSlides) {
    const c = chByN(n);
    const s = c && c.sections ? (m ? c.sections[m - 1] : (c.readySecs[0] || c.sections[0])) : null;
    // switching between notes and slides of the same section keeps your place (instructor, Nov 2026)
    const samePid = s && lecN === s.pid && view === 'lecture' && units.length;
    const switchTo = samePid && slides !== asSlides ? (asSlides ? 'slides' : 'notes') : null;
    let fromUnit = switchTo === 'slides' ? unitInView() : (switchTo === 'notes' ? cur : null);
    if (switchTo === 'notes') while (fromUnit > 0 && units[fromUnit].classList.contains('wb')) fromUnit--;   // a blank page is not in the notes
    const cameBack = view !== 'lecture';
    setView('lecture');
    slides = asSlides; root.classList.toggle('slides', slides); iosFs();
    if (slides && innerWidth < 560 && innerHeight > innerWidth) {     // said once per browser: a 16:9 page is tiny on an upright phone
      let told = true; try { told = localStorage.getItem('entc689-turn') === '1'; localStorage.setItem('entc689-turn', '1'); } catch (e) { /* storage off */ }
      if (!told) toast('Slides are small on an upright phone. Turn it sideways, or read the Notes.', 6000);
    }
    $('spk').hidden = !(slides && spkOn);
    if (s && s.ready && !(window.Tour && Tour.on)) { try { localStorage.setItem(LKEY, JSON.stringify({ pid: s.pid, slides })); } catch (e) { /* storage unavailable */ } }
    const base = s ? secHash(s) : '#lecture-' + n;
    document.querySelectorAll('.seg [data-v]').forEach(a => {   // the switch in the maroon bar (notes) and the one in the section bar (slides)
      const s = a.dataset.v === 'slides'; a.href = base + (s ? '-slides' : '');
      if (s === slides) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
    });
    // breadcrumb: the full path, every part a link (instructor, Nov 2026)
    const chTxt = `Chapter ${n}${c ? ' · ' + c.title : ''}`, secTxt = s ? `${s.pid} ${s.title}` : '';
    document.title = `${secTxt || chTxt} · ML to Gen AI`;
    // styled as chips (instructor, Nov 2026): Home icon, the chapter in its part's color, the section in maroon
    const crSep = '<svg class="cr-sep" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 6l6 6-6 6"/></svg>';
    const pIdx = Math.max(0, PLAN.parts.findIndex(p => p.chapters.includes(n)));
    const pCol = ['--p-teal', '--p-blue', '--p-purple', '--p-orange', '--p-gold'][pIdx % 5];
    const chFirst = c && c.sections ? (c.readySecs[0] || c.sections[0]) : null;   // the chapter chip opens the chapter's first section
    $('crumb').innerHTML = `<button type="button" class="cr-nav" aria-label="Contents" title="Contents (M)" aria-controls="sideNav" aria-expanded="false">${$('snTab').innerHTML}</button><a class="cr-home" href="#home" aria-label="Home" title="Home"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 11l9-7 9 7"/><path d="M5 10v10h5v-6h4v6h5V10"/></svg></a>${crSep}`
      + `<a class="cr-ch" style="--pc:var(${pCol})" title="${esc(chTxt)}: go to its start" href="${chFirst ? secHash(chFirst, slides) : '#lecture-' + n + (slides ? '-slides' : '')}"${chFirst ? ` data-start="${esc(chFirst.pid)}"` : ''}${s ? '' : ' aria-current="page"'}><b>Ch ${n}</b><span>${esc(c ? c.title : '')}</span></a>`
      + (s ? `${crSep}<a class="cr-sec" title="${esc(secTxt)}: go to its start" href="${secHash(s, slides)}" data-start="${esc(s.pid)}" aria-current="page"><b>${esc(s.pid)}</b><span>${esc(s.title)}</span></a>${crSep}<button type="button" class="cr-sub" id="otpBtn" aria-expanded="false" aria-controls="otp" hidden><b></b><span></span></button>` : '');
    $('crumb').title = ['Home', chTxt, secTxt].filter(Boolean).join(' / ');
    const pid = s ? s.pid : 'ch' + n;
    openOnPage(false); openCrumbMenu(null); setCrumbMenus(chTxt, secTxt); openSideNav(navDocked());
    if (lecN === pid) syncOtpBtn();      // same section (Notes/Slides switch): the chip was just redrawn; a new section sets it in renderOnPage
    if (lecN !== pid || loadFailed === pid) {   // a section whose file or scripts failed loads again when reopened
      lecN = pid; sec = s; loadFailed = notShown = null;
      const tok = ++loadTok;
      Object.keys(away).forEach(h => { if (away[h]) away[h].nodes.forEach(u => { u._away = false; destroyWidgets(u); }); away[h] = null; });
      destroyWidgets($('chap')); $('chap').innerHTML = ''; units = []; meta = {};
      renderSideNav();
      const soon = msg => { $('chap').innerHTML = `<section class="unit" data-id="soon-${esc(pid)}" data-title="Coming soon"><h2>${s ? esc(s.pid + ' ' + s.title) : 'Chapter ' + n + (c ? ': ' + esc(c.title) : '')}</h2><p>${msg}</p></section>`; };
      if (!s || !s.ready) soon('These notes are not published yet.');
      else {
        $('chap').innerHTML = '<div class="soon-note">Loading…</div>';
        try {
          // the lab catalog too, for the section's "Open the lab" line; without it the section shows all the same
          const [html, , ...ok] = await Promise.all([fetchSection(s), loadPlayCatalog(), ...(c.scripts || []).map(loadScript)]);
          if (tok !== loadTok) return;   // another route started while this one was loading
          meta = parseMeta(html);
          $('chap').innerHTML = html;
          if (!ok.every(Boolean)) loadFailed = pid;   // shown without some simulations; reopening retries their scripts
        } catch (e) {
          if (tok !== loadTok) return;
          loadFailed = notShown = pid;
          soon('This section could not be loaded. Check your connection, then open it again.');
        }
      }
      setupSection(c, s);
      let saved = null;
      try { saved = sessionStorage.getItem('slide-' + pid); } catch (e) { /* ignore */ }
      cur = saved === 'last' ? units.length - 1 : (+(saved || 0) || 0);   // 'last': arrived here with Previous from the next section
      if (cur >= units.length || cur < 0) cur = 0;
      if (!slides) {
        const target = takeJump();
        if (target) setTimeout(() => { setTopBars(); target.scrollIntoView(); }, 120); else window.scrollTo(0, 0);
      }
    } else {
      renderSideNav();
      // back from another page to the section left open: where it was left, not where the other page was scrolled to
      if (cameBack && !slides) { if (leftY !== null) window.scrollTo(0, leftY); else if (units[cur]) { setTopBars(); units[cur].scrollIntoView(); } }
    }
    // a search result in the open section (chosen from its slides) wins over the slide position the notes would restore
    const jumpU = switchTo === 'notes' ? takeJump() : null;
    if (jumpU) requestAnimationFrame(() => { setTopBars(); jumpU.scrollIntoView(); });
    if (switchTo === 'slides') cur = Math.max(0, Math.min(units.length - 1, fromUnit));
    if (slides) { sizeStage(); show(cur, switchTo === 'slides' ? 'all' : 'keep'); }
    else { units.forEach(u => { u.classList.remove('cur'); fitSlide(u); }); }   // takes the slides' sizes off again
    if (switchTo === 'notes' && !jumpU && units[fromUnit]) {
      const u = units[fromUnit];
      requestAnimationFrame(() => { setTopBars(); u.scrollIntoView(); });
    }
    requestAnimationFrame(() => { redrawIn($('chap')); Ink.redrawAll(); });
    syncDock(); tell(); pvApply(); followNow();
    // back from the slides: look again at what is on screen, so the breadcrumb and the Contents panel name the right subsection
    if (switchTo === 'notes' && otpIO) requestAnimationFrame(() => requestAnimationFrame(() => units.forEach(u => { otpIO.unobserve(u); otpIO.observe(u); })));
  }

  // Breadcrumb chips go to the START (instructor, Nov 2026): the chapter chip to the top / first slide of the chapter's
  // first section, the section chip to the top / first slide of this section, also when you are already there.
  // A plain click on these two chips opens a list instead (openCrumbMenu below); its current entry goes to the start.
  const goStart = e => {
    const a = e.target.closest('a[data-start]'); if (!a || e.defaultPrevented) return;
    const pid = a.dataset.start;
    if (pid === lecN && units.length) {
      e.preventDefault();
      if (location.hash !== a.getAttribute('href')) history.replaceState(null, '', a.getAttribute('href'));
      if (slides) show(0, 0); else window.scrollTo(0, 0);
      return;
    }
    try { sessionStorage.setItem('slide-' + pid, '0'); } catch (err) { /* ignore */ }   // do not restore the last slide seen there
  };

  // Pull-down lists of the chapter chip (all chapters) and the section chip (this chapter's sections), in the notes
  // and in the slides (instructor, Dec 2026).
  let crumbOpen = null;   // the chip whose list is open
  function setCrumbMenus(chTxt, secTxt) {
    [['.cr-ch', chTxt, 'all chapters'], ['.cr-sec', secTxt, 'all sections of this chapter']].forEach(([q, now, what]) => {
      const a = $('crumb').querySelector(q); if (!a) return;
      a.title = now + ': ' + what;
      a.setAttribute('role', 'button'); a.setAttribute('aria-label', now + ', open the list of ' + what);
      a.setAttribute('aria-expanded', 'false'); a.setAttribute('aria-controls', 'crMenu');
    });
  }
  function openCrumbMenu(chip, refocus) {
    const box = $('crMenu'), was = crumbOpen;
    if (!chip && !was) return;
    if (was) was.setAttribute('aria-expanded', 'false');
    crumbOpen = chip; box.hidden = !chip;
    if (!chip) { if (refocus && was) was.focus({ preventScroll: true }); return; }
    const ofCh = chip.classList.contains('cr-ch'), cn = +location.hash.split('-')[1], ch = chByN(cn);
    const row = (no, title, to, on, tick) => `<a ${to ? `href="${secHash(to, slides)}" data-start="${esc(to.pid)}"` : 'class="off" aria-disabled="true"'}${on ? ' class="on" aria-current="page"' : ''}><span class="tn">${esc(no)}</span><span>${esc(title)}${tick ? ' <i class="tick" title="Read">✓</i>' : ''}${to ? '' : ' <small>soon</small>'}</span></a>`;
    const rows = ofCh
      ? PLAN.parts.flatMap(p => p.chapters).map(chByN).filter(Boolean).map(c => row(String(c.n), c.title, c.readySecs[0], c.n === cn))
      : ((ch && ch.sections) || []).map(s => row(s.pid, s.title, s.ready ? s : null, sec && s.pid === sec.pid, Progress.has('read', s.pid)));
    box.setAttribute('aria-label', ofCh ? 'Chapters' : 'Sections of chapter ' + cn);
    box.innerHTML = `<div class="otp-h">${ofCh ? 'Chapters' : 'Chapter ' + cn + ' · sections'}</div><div class="otp-l">${rows.join('')}</div>`;
    chip.setAttribute('aria-expanded', 'true');
    const bar = box.parentNode.getBoundingClientRect(), x = chip.getBoundingClientRect().left - bar.left;
    box.style.left = Math.max(0, Math.min(x, bar.width - box.offsetWidth)) + 'px';
    const l = box.querySelector('.otp-l'), a = l.querySelector('a.on') || l.querySelector('a[href]');
    if (a) { l.scrollTop += a.getBoundingClientRect().top - l.getBoundingClientRect().top - l.clientHeight / 3; a.focus({ preventScroll: true }); }
  }
  $('crumb').addEventListener('click', e => {
    const a = e.target.closest('.cr-ch, .cr-sec');
    if (!a || e.metaKey || e.ctrlKey || e.shiftKey) return;   // a new tab still opens from the chip
    e.preventDefault(); openCrumbMenu(crumbOpen === a ? null : a);
  });
  $('crumb').addEventListener('click', goStart);
  $('crumb').addEventListener('keydown', e => { const a = e.target.closest('.cr-ch, .cr-sec'); if (a && e.key === ' ') { e.preventDefault(); e.stopPropagation(); a.click(); } });
  $('crMenu').addEventListener('click', e => { if (e.metaKey || e.ctrlKey || e.shiftKey) return; goStart(e); if (e.target.closest('a[href]')) openCrumbMenu(null); });
  document.addEventListener('click', e => { if (crumbOpen && !e.target.closest('#crMenu, .cr-ch, .cr-sec')) openCrumbMenu(null); });
  document.addEventListener('keydown', e => {
    const box = crumbOpen ? $('crMenu') : $('otp').classList.contains('open') ? $('otp') : null;
    if (!box) return;
    if (e.key === 'Escape' && crumbOpen) { e.stopPropagation(); openCrumbMenu(null, true); }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      const l = [...box.querySelectorAll('.otp-l a[href]')], i = l.indexOf(document.activeElement);
      if (l.length) { e.preventDefault(); e.stopPropagation(); l[Math.max(0, Math.min(l.length - 1, i + (e.key === 'ArrowDown' ? 1 : -1)))].focus(); }
    }
  }, true);
  $('crMenu').addEventListener('focusout', e => { if (e.relatedTarget && !e.relatedTarget.closest('#crMenu, .cr-ch, .cr-sec')) openCrumbMenu(null); });
  addEventListener('resize', () => openCrumbMenu(null));

  // Outline: chapter > section (the unit with an <h2>) > subsection (<h3 class="sub">). Numbers are automatic.
  // Headings are numbered here. All units marked .py (everything after the take-aways) form ONE
  // subsection, "Python (self-study)": they share its number and appear once in the contents.
  const ACT = (k, ink) => (window.ActIcon ? window.ActIcon(k, ink) : '');   // activity icons (js/icons-data.js)
  function numberHeadings(s) {
    let sub = 0, pyNo = null;
    units.forEach(u => {
      const h2 = u.querySelector(':scope > h2'), h3 = u.querySelector(':scope > h3.sub');
      const h = h2 || h3; if (!h) return;
      let span = h.querySelector('.no');
      if (!span) { span = document.createElement('span'); span.className = 'no'; h.prepend(span); }
      if (h3 && u.classList.contains('py')) {
        const first = !pyNo; if (first) pyNo = s.pid + '.' + (++sub);
        u.dataset.no = pyNo; u.dataset.level = first ? '2' : '3'; u.dataset.toc = 'Python (self-study)';
        span.textContent = ''; span.hidden = true;
        // the subsection is titled "Python (self-study)" (instructor, Nov 2026); the unit's own title becomes its subtitle
        u.classList.toggle('pyfirst', first); h.classList.add('pysub');
        const had = u.querySelector(':scope > .pyhead .no');
        if (had) had.textContent = pyNo;   // the number moves when the practice questions are hidden or shown
        else h.insertAdjacentHTML('beforebegin', `<div class="pyhead" role="heading" aria-level="3"><span class="no">${esc(pyNo)}</span>${ACT('py')}Python (self-study)${hideBtn('py')}</div>`);
        return;
      }
      if (h3 && !h3.querySelector('.aic')) {
        const t = (u.dataset.title || '').toLowerCase();
        const k = t.startsWith('check your understanding') ? 'check' : (t === 'take-aways' || t === 'takeaways') ? 'take' : t === 'practice' ? 'practice' : '';
        if (k) span.insertAdjacentHTML('afterend', ACT(k));
      }
      const no = h2 ? s.pid : s.pid + '.' + (++sub);
      u.dataset.level = h2 ? '1' : '2';
      span.textContent = no; u.dataset.no = no;
    });
  }
  // Diagrams whose colored outlines are enough lose the fill of their boxes: the units listed in js/plain-figs.js (rule: svg.fig.plain in index.html).
  function plainFigs() {
    const list = new Map((window.PLAIN_FIGS || []).map(id => [id.replace('*', ''), id.endsWith('*')]));
    units.forEach(u => { if (list.has(u.dataset.id)) u.querySelectorAll('svg.fig').forEach(s => { if (s.closest('[data-widget]')) return; s.classList.add('plain'); s.classList.toggle('all', list.get(u.dataset.id)); }); });
  }
  // Section maps (.secmap): every [data-unit] entry shows that unit's number and opens it (the slide, or its place in the notes).
  function linkMaps() {
    $('chap').querySelectorAll('svg.secmap[role=img]').forEach(m => m.setAttribute('role', 'group'));   // a picture's contents are not read out, and these entries are links
    $('chap').querySelectorAll('.secmap [data-unit]').forEach(el => {
      const k = units.findIndex(u => u.dataset.id === el.dataset.unit);
      el.style.display = k < 0 && Object.values(away).some(a => a && a.nodes.some(u => u.dataset.id === el.dataset.unit)) ? 'none' : '';   // a hidden part leaves the map too
      if (k < 0) return;
      const no = el.querySelector('.secno'); if (no) no.textContent = units[k].dataset.no || '';
      el.setAttribute('role', 'link'); el.tabIndex = 0;
      el.setAttribute('aria-label', 'Go to ' + (units[k].dataset.no || '') + ' ' + (units[k].dataset.title || ''));
      const to = units[k];   // not its index: blank pages added in class move it
      const go = e => { e.preventDefault(); e.stopPropagation(); if (slides) { show(units.indexOf(to), 'all'); return; } setTopBars(); to.scrollIntoView({ behavior: glide(to) }); };
      el.onclick = go; el.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') go(e); };
    });
  }
  function refsHTML(refs) {
    return '<ol class="refs">' + refs.map(r => `<li>${esc(r.text)}${r.url && /^https:\/\//.test(r.url) ? ` <a href="${esc(r.url)}" target="_blank" rel="noopener">link</a>` : ''}</li>`).join('') + '</ol>';
  }
  // Whiteboard pages: blank slides added during class to draw on. Stored per section in this browser.
  const WBKEY = 'entc689-whiteboards';
  const wbAll = () => { try { return JSON.parse(localStorage.getItem(WBKEY) || '{}') || {}; } catch (e) { return {}; } };
  const wbList = () => (wbAll()[lecN] || []);
  function wbSave(list) { const a = wbAll(); if (list.length) a[lecN] = list; else delete a[lecN]; try { localStorage.setItem(WBKEY, JSON.stringify(a)); } catch (e) { /* storage unavailable */ } }
  function wbUnit(id) {
    const u = document.createElement('section');
    u.className = 'unit wb'; u.dataset.id = id; u.dataset.title = 'Whiteboard';
    return u;
  }
  function footNums() {
    // the section number and short name, then the page number: "1.1 What is AI · 3 / 20" (instructor, Nov 2026)
    const short = sec ? `${sec.pid} ${sec.short || sec.title.split(':')[0]}` : '';
    units.forEach((u, k) => { const f = u.querySelector(':scope > .slidefoot > span:last-child'); if (f) f.textContent = `${short ? short + ' · ' : ''}${k + 1} / ${units.length}`; });
  }
  const slideFoot = u => u.insertAdjacentHTML('beforeend', `<div class="slidefoot"><span>${esc(COURSE.short || COURSE.title || '')}</span><span>${esc(COURSE.instructor || '')} · ${esc(COURSE.school || '')}</span><span></span></div>`);
  function addWhiteboard() {
    if (!slides || !units.length) return;
    const after = units[cur], id = `wb-${lecN}-${Date.now().toString(36)}`;
    // a page added after a whiteboard goes after that whiteboard's anchor slide, in order
    let anchor = after; while (anchor && anchor.classList.contains('wb')) anchor = anchor.previousElementSibling;
    const u = wbUnit(id);
    slideFoot(u);
    after.after(u);
    units = [...$('chap').querySelectorAll('.unit')];
    const list = wbList(), at = list.findIndex(w => w.id === after.dataset.id);
    const rec = { id, after: anchor ? anchor.dataset.id : units[0].dataset.id };
    const first = list.findIndex(w => w.after === rec.after);
    if (at >= 0) list.splice(at + 1, 0, rec); else if (first >= 0) list.splice(first, 0, rec); else list.push(rec);
    wbSave(list);
    footNums(); Ink.attach([u]);
    show(cur + 1, 0);
    if (!Ink.tool) Ink.setTool(Ink.writer);
  }
  function removeWhiteboard() {
    const u = units[cur];
    if (!u || !u.classList.contains('wb')) return;
    Ink.clear([u]);
    wbSave(wbList().filter(w => w.id !== u.dataset.id));
    u.remove();
    units = [...$('chap').querySelectorAll('.unit')];
    footNums(); show(cur - 1, 'all');
  }
  // Remove every added page in this section; stay on the same slide, or on the slide a removed page followed.
  function removeAllWhiteboards() {
    const wbs = units.filter(u => u.classList.contains('wb'));
    if (!wbs.length) return;
    let keep = units[cur]; while (keep && keep.classList.contains('wb')) keep = keep.previousElementSibling;
    const same = keep === units[cur];
    const ids = wbs.map(u => u.dataset.id);   // pages among the hidden Python slides stay
    Ink.clear(wbs); wbSave(wbList().filter(w => !ids.includes(w.id))); wbs.forEach(u => u.remove());
    units = [...$('chap').querySelectorAll('.unit')];
    footNums(); show(Math.max(0, units.indexOf(keep)), same ? 'keep' : 'all');
  }
  // A delete that would lose drawings takes a second click within 3 s: the first click turns the button red.
  function confirmClick(btn, needed, label, act) {
    if (!needed || btn.classList.contains('armed')) { clearTimeout(btn._arm); btn.classList.remove('armed'); if (btn._label) btn.textContent = btn._label; act(); return true; }
    btn.classList.add('armed');
    if (label) { btn._label = btn.textContent; btn.textContent = label; } else btn.title = 'Click again to delete';
    clearTimeout(btn._arm);
    btn._arm = setTimeout(() => { btn.classList.remove('armed'); if (btn._label) btn.textContent = btn._label; if (!label) btn.title = btn.getAttribute('aria-label'); }, 3000);
    return false;
  }

  // Chapter opener (instructor's design F, Dec 2026): the course map across the top, then the part, chapter number,
  // title, description and the chapter's sections as links; a large outlined chapter number behind. Built from the plan.
  function chapterOpener(c) {
    const PCOL = ['teal', 'blue', 'purple', 'orange', 'gold'], ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII'];
    const pv = k => `--pc:var(--p-${PCOL[k % 5]});--ps:var(--p-${PCOL[k % 5]}-soft)`;
    const pi = Math.max(0, PLAN.parts.findIndex(p => p.chapters.includes(c.n))), part = PLAN.parts[pi];
    const nCh = CHAPTERS.filter(x => x.n).length;
    // every dot opens that chapter's first slide, every part label its first chapter (instructor, Dec 2026)
    const startOf = n => { const ch = CHAPTERS.find(x => x.n === n); return ch && (ch.sections || []).find(x => x.ready); };
    const dot = n => {
      const ch = CHAPTERS.find(x => x.n === n), st = startOf(n), cls = n === c.n ? 'here' : n < c.n ? 'done' : '', tip = `Chapter ${n}: ${ch ? ch.title : ''}`;
      return st ? `<a class="${cls}" href="${secHash(st, true)}" title="${esc(tip)}" aria-label="${esc(tip)}"${n === c.n ? ' aria-current="page"' : ''}>${n}</a>`
        : `<i class="${cls} off" title="${esc(tip)} (coming soon)">${n}</i>`;
    };
    const lab = p => { const n = p.chapters.find(startOf); return n ? `<a class="co-lab" href="${secHash(startOf(n), true)}" title="${esc(p.title)}: go to its first chapter">${esc(p.title)}</a>` : `<div class="co-lab">${esc(p.title)}</div>`; };
    const track = PLAN.parts.map((p, k) => `<div class="co-seg${k === pi ? ' on' : ''}" style="--n:${p.chapters.length};${pv(k)}">${lab(p)}<div class="co-bar"></div>`
      + `<div class="co-dots">${p.chapters.map(dot).join('')}</div></div>`).join('');
    const secs = c.sections.map(x => x.ready ? `<a href="${secHash(x, true)}">${esc(x.pid)} ${esc(x.short || x.title)}</a>` : `<span class="off">${esc(x.pid)} ${esc(x.short || x.title)}</span>`).join('');
    const u = document.createElement('section');
    u.className = 'unit chopen'; u.dataset.id = `c${pad(c.n)}-opener`; u.dataset.title = `Chapter ${c.n}`; u.setAttribute('style', pv(pi));
    u.innerHTML = `<div class="co-bg" aria-hidden="true">${String(c.n).padStart(2, '0')}</div>`
      + `<nav class="co-track" aria-label="Course map: chapter ${c.n} of ${nCh}, in part ${ROMAN[pi]}, ${esc(part.title)}">${track}</nav>`
      + `<div class="co-body"><div class="co-kick">Part ${ROMAN[pi]} · ${esc(part.title)}</div><div class="co-k2">Chapter ${c.n}</div>`
      + `<p class="co-title" role="heading" aria-level="1">${esc(c.title)}</p><div class="co-rule"></div>`
      + (c.desc ? `<p class="co-desc">${esc(c.desc)}</p>` : '') + `<nav class="co-secs" aria-label="Sections of chapter ${c.n}">${secs}</nav></div>`;
    return u;
  }

  function setupSection(c, s) {
    const chap = $('chap');
    units = [...chap.querySelectorAll('.unit')];
    if (s && s.ready && units.length) {
      // every section opens with a section-head unit; create one from the plan if the file has none
      if (!units.some(u => u.querySelector(':scope > h2'))) {
        const head = document.createElement('section');
        head.className = 'unit section-head'; head.dataset.id = `c${pad(c.n)}-s${pad(s.m)}-head`; head.dataset.title = s.title;
        head.innerHTML = `<h2>${esc(s.title)}</h2>`;
        chap.prepend(head);
      }
      const headUnit = [...chap.querySelectorAll('.unit')].find(u => u.querySelector(':scope > h2'));
      headUnit.classList.add('section-head');
      if (!headUnit.querySelector('.kick')) headUnit.insertAdjacentHTML('afterbegin', `<div class="kick">Chapter ${c.n} · ${esc(c.title)}</div>`);
      if (s.min) headUnit.querySelector(':scope > h2').insertAdjacentHTML('afterend', `<p class="read-line notes-only"><span class="stag${s.tag === 'Core' ? ' core' : ''}">${s.tag}</span> About ${s.min} minutes to read<span class="practonly pyonly">, without the practice and the Python</span></p>`);
      // who teaches it, at the top of the section's opening slide (instructor, Dec 31, 2026); beside the corner logos and out of the flow, so pen marks saved on the slide keep their place
      if (COURSE.byline && !headUnit.querySelector(':scope > .by-line')) headUnit.insertAdjacentHTML('beforeend', `<p class="by-line">${esc([COURSE.instructor, ...COURSE.byline].join(' · '))}</p>`);
      // the first section of a chapter opens its slides with a chapter-opener slide (slides only, like whiteboard pages)
      if (c.sections[0] === s && !chap.querySelector('.unit.chopen')) chap.prepend(chapterOpener(c));
      if (meta.references && meta.references.length) {
        const r = document.createElement('section');
        r.className = 'unit refs-unit'; r.dataset.id = `c${pad(c.n)}-s${pad(s.m)}-refs`; r.dataset.title = 'References';
        r.innerHTML = `<h3 class="sub">References and further reading${hideBtn('refs')}</h3>` + refsHTML(meta.references)
          + `<div class="cite-sec notes-only"><h4>Cite this section</h4><p>Free to use, share and adapt, as long as you give credit. Images credited to others keep their own licenses. <a href="#license">License and how to cite</a></p>${citeBox(s)}</div>`;
        chap.appendChild(r);
      }
      // the Playgrounds labs that teach this section's methods (js/play/catalog.js, "notes"), the closest first
      const labs = (window.PG_CATALOG || []).filter(l => l.ready && (l.notes || []).includes(s.pid)).sort((a, b) => a.notes.indexOf(s.pid) - b.notes.indexOf(s.pid)).slice(0, 4);
      if (labs.length) headUnit.insertAdjacentHTML('beforeend', `<p class="lab-line notes-only"><b>Open the lab</b> ${labs.map(l => `<a href="#play-${esc(l.slug)}" title="${esc(l.tagline)}">${esc(l.title)}</a>`).join('<span aria-hidden="true"> · </span>')}</p>`);
      // the neighbors in the course, so the last section of a chapter leads to the first of the next one
      const all = CHAPTERS.flatMap(x => (x.sections || []).filter(y => y.ready || x === c)), i = all.indexOf(s), pv = all[i - 1], nx = all[i + 1];
      const link = (x, dir) => x ? `<a class="btn ${x.ready ? '' : 'off'}" ${x.ready ? `href="${secHash(x)}"` : ''}>${dir < 0 ? '← ' : ''}${esc(x.pid + ' ' + x.title)}${dir > 0 ? ' →' : ''}</a>` : '<span></span>';
      chap.insertAdjacentHTML('beforeend', `<div class="nextprev notes-only">${link(pv, -1)}${link(nx, 1)}</div>`);
      // worked examples: number them (Example 3.2.1, 3.2.2 ...) and put the solution behind a button
      chap.querySelectorAll('.example').forEach((ex, k) => {
        if (ex.querySelector(':scope > .ex-h')) return;
        const no = `${s.pid}.${k + 1}`; ex.dataset.no = no;
        ex.insertAdjacentHTML('afterbegin', `<div class="ex-h">${ACT('we')}<span class="ex-tag">Example ${esc(no)}</span><span class="ex-tt">${esc(ex.dataset.title || '')}</span></div>`);
        const sol = ex.querySelector(':scope > .ex-sol');
        if (!sol) return;
        sol.insertAdjacentHTML('afterbegin', `<div class="ex-lbl">${ACT('sol', 'var(--p-slate)')}Solution</div>`);
        const b = document.createElement('button'); b.type = 'button'; b.className = 'ex-tog'; b.innerHTML = `${ACT('sol', 'var(--p-slate)')}<span class="blbl">Show solution</span>`; b.setAttribute('aria-expanded', 'false');
        sol.before(b); ex.classList.add('closed');
        if (!ex.closest('.notes-only')) sol.classList.add('f');
        b.onclick = () => {
          const open = ex.classList.contains('closed');
          setExample(ex, open);
          // step-by-step reveal: the button and Next/Previous do the same thing (off: the solution stays 'shown', so Next never stops at it)
          if (slides && sol.classList.contains('f')) { sol.classList.toggle('shown', open || !stepsOn(ex.closest('.unit'))); stepMark(ex.closest('.unit')); }
        };
      });
      // blank whiteboard pages the presenter added to this section's slides earlier (they keep their ink)
      wbList().forEach(w => { let a = chap.querySelector(`.unit[data-id="${CSS.escape(w.after)}"]`); if (!a) return; while (a.nextElementSibling && a.nextElementSibling.classList.contains('wb')) a = a.nextElementSibling; a.after(wbUnit(w.id)); });
      units = [...chap.querySelectorAll('.unit')];
      // slide footer on every slide: course, instructor and school, section and page number
      units.forEach(u => {
        if (!u.querySelector(':scope > .slidefoot')) slideFoot(u);
      });
      footNums();
      numberHeadings(s);
      plainFigs();
      linkMaps();
    }
    // code cells and exercises
    chap.querySelectorAll('.cell[data-cell]').forEach(el => {
      if (el.hasAttribute('data-static')) { PyCell.mountStatic(el); return; }
      const plot = el.dataset.plot === 'gd';
      let path = null, note = 'Run the code to draw its path here.';
      const drawRun = () => {
        const cv = el.querySelector('.runmap'); if (!cv || !cv.offsetParent) return;
        const col = { low: G.css('--c-low'), high: G.css('--c-high'), line: G.css('--c-line') };
        const A = G.fit(cv, 1.45), m = G.mapper(G.VIEW, A.w, A.h);
        G.contour(A.ctx, A.w, A.h, A.dpr, col); G.drawStar(A.ctx, m, G.css('--ink'));
        if (path && path.length) G.drawPath(A.ctx, m, path.filter(p => Math.abs(p.w) < 50 && Math.abs(p.b) < 50), null, G.css('--maroon-ink'), { width: 2.4 });
        else { A.ctx.fillStyle = G.css('--ink-2'); A.ctx.font = '600 12px ' + G.css('--ui'); A.ctx.fillText(note, 10, A.h - 10); }
      };
      const api = PyCell.mountCell(el, plot ? {
        plotCanvas: true,
        onResult(r) {
          path = null;
          if (r && r.ws && r.bs && r.ws.length) path = Array.from(r.ws, (w, i) => ({ w: +w, b: +r.bs[i], L: 0 })).filter(p => isFinite(p.w) && isFinite(p.b));
          else note = r ? 'No ws / bs lists found, so there is no path to draw.' : 'Run the code to draw its path here.';
          drawRun();
        },
        onReset() { path = null; note = 'Run the code to draw its path here.'; drawRun(); }
      } : {});
      instances.set(el, { redraw: drawRun, onSlide: drawRun, code: api });
    });
    chap.querySelectorAll('.exercise[data-ex]').forEach(el => {
      const api = PyCell.mountExercise(el);
      const sol = document.createElement('div'); sol.className = 'print-sol';
      sol.innerHTML = '<div class="mini">Solution</div><pre><code></code></pre>';
      sol.querySelector('code').innerHTML = PyCell.highlight(el.dataset.solution || '');
      el.appendChild(sol);
      instances.set(el, { redraw() {}, ex: api });
    });
    chap.querySelectorAll('.course-py').forEach(p => coursePy().then(t => (p.textContent = t)));
    // looping animations (GIFs) show a still first: <img src="still.png" data-anim="anim.gif">. A Play / Pause
    // button over the image swaps the two. Nothing moves until the student presses Play, so the button is there
    // with reduced motion too.
    chap.querySelectorAll('img[data-anim]').forEach(img => {
      if (img.dataset.animReady) return;
      img.dataset.animReady = '1';
      const still = img.getAttribute('src'), host = img.closest('figure') || img.parentNode;
      host.classList.add('anim-host');
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'anim-btn';
      const set = on => { img.src = on ? img.dataset.anim : still; b.textContent = on ? 'Pause' : 'Play'; b.setAttribute('aria-pressed', String(on)); b.setAttribute('aria-label', (on ? 'Pause' : 'Play') + ' the animation'); };
      b.onclick = () => set(img.getAttribute('src') === still);
      set(false);
      img.insertAdjacentElement('afterend', b);
    });
    initWidgets(chap);
    delete chap.dataset.typeset;   // set again once this section's math is laid out
    mathReady().then(mj => mj.typesetPromise([chap])).then(() => { markLongMath(chap); chap.dataset.typeset = lecN; Ink.redrawAll(); redrawIn(chap); }).catch(() => {});
    Ink.attach(units);
    Feedback.attach(units.filter(u => !u.classList.contains('wb') && !u.classList.contains('chopen')), c ? { n: c.n, title: c.title } : { n: 0, title: '' }, unitPlace);
    const last = chap.querySelector('.nextprev') || units[units.length - 1];   // the end of the notes, also while the references are hidden
    if (last && s && s.ready && notShown !== s.pid) {
      const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !slides) { Progress.mark('read', s.pid); io.disconnect(); } }), { threshold: 0.3 });
      io.observe(last);
    }
    chap.querySelectorAll('.unit.practice > h3.sub').forEach(x => x.insertAdjacentHTML('beforeend', hideBtn('practice')));
    Object.keys(HIDES).forEach(applyShown);
    renderSideNav();
    renderOnPage();
  }

  /* ===== Show practice, Show Python, Show references (instructor, Dec 2026): on by default, kept in this browser =====
     Off: those units (and blank pages added among them) are taken out of the open section, so the numbers, contents,
     slides, overview and printouts all go without them. They are set aside, not deleted: turned on again, they come
     back with their edits, results and pen marks. One line in the notes marks where they were.
     The rest of the site (search, Print / Save, home page, tour) hides what is marked .pyonly or .practonly, through
     html.nopy and html.nopractice; the box that tells how to cite the section stays when the references go. */
  const HIDES = {
    practice: { is: u => u.classList.contains('practice'), name: 'the practice questions', line: 'The practice questions for this section are hidden.', show: 'Show practice', link: 'That link goes to the practice questions, and they are hidden. Turn on Show practice in the Contents to see them.' },
    py: { is: u => u.classList.contains('py'), name: 'Python', line: 'The Python for this section is hidden.', show: 'Show Python', link: 'That link goes to a Python part, and Python is hidden. Turn on Show Python in the Contents to see it.' },
    refs: { is: u => u.classList.contains('refs-unit'), name: 'the references', line: 'The references for this section are hidden.', show: 'Show references', link: 'That link goes to the references, and they are hidden. Turn on Show references in the Contents to see them.' }
  };
  function hideBtn(h) { const t = `Hide ${HIDES[h].name} in every section`; return `<button type="button" class="hid-btn notes-only" data-hide="${h}" aria-label="${t}" title="${t}. Turn it on again here or in the Contents">Hide</button>`; }
  function applyShown(h) {
    if (!sec) return;
    if (shown[h]) {
      if (!away[h]) return;
      const { nodes, stub } = away[h], cite = stub.querySelector('.cite-sec'); away[h] = null;
      if (cite) nodes[0].querySelector('ol.refs').after(cite);
      nodes.forEach(u => { u._away = false; });
      stub.replaceWith(...nodes);
      mathReady().then(mj => mj.typesetPromise(nodes)).then(() => { nodes.forEach(markLongMath); nodes.forEach(redrawIn); Ink.redrawAll(); }).catch(() => {});
    } else {
      if (away[h]) return;
      const nodes = []; let on = false;
      units.forEach(u => { if (!u.classList.contains('wb')) on = HIDES[h].is(u); if (on) nodes.push(u); });
      if (!nodes.length) return;
      const stub = document.createElement('div'), cite = nodes[0].querySelector('.cite-sec');
      stub.className = 'hid-part notes-only'; stub.dataset.hid = h;
      stub.innerHTML = `<div class="hid-line"><span>${HIDES[h].line}</span><button type="button">${HIDES[h].show}</button></div>`;
      stub.querySelector('button').onclick = () => setShown(h, true, true);
      if (cite) stub.append(cite);
      nodes[0].before(stub);
      nodes.forEach(u => { u._away = true; u.remove(); });
      away[h] = { nodes, stub };
    }
    units = [...$('chap').querySelectorAll('.unit')];
    footNums(); numberHeadings(sec); linkMaps();
  }
  function setShown(h, on, goThere) {
    if (on === shown[h]) return;
    shown[h] = on;
    try { localStorage.setItem(SHOWKEY[h], on ? '1' : '0'); } catch (e) { /* storage unavailable */ }
    syncShown();
    if (sec && units.length) {
      const is = HIDES[h].is, reading = view === 'lecture' && !slides, k = slides ? cur : reading ? unitInView() : 0;
      const at = units[k], y = at.getBoundingClientRect().top;
      let keep = k; while (!on && keep > 0 && (is(units[keep]) || units[keep].classList.contains('wb'))) keep--;
      const before = units[keep];   // off on a hidden slide: back to the last slide before them
      Ink.deselect();
      applyShown(h);
      renderSideNav(); renderOnPage();
      if (slides) show(units.indexOf(at.isConnected ? at : before), 'all');
      else if (reading) {
        const first = goThere && units.find(is), stub = !at.isConnected && away[h] && away[h].stub, to = first || stub;
        if (to) { setTopBars(); to.scrollIntoView(); const b = to.querySelector(first ? '.hid-btn' : '.hid-line button'); if (b) b.focus({ preventScroll: true }); }
        else if (at.isConnected) scrollBy({ top: at.getBoundingClientRect().top - y, behavior: 'instant' });   // keep the line being read where it is
      }
      requestAnimationFrame(() => { redrawIn($('chap')); Ink.redrawAll(); });
    }
    if ($('oDrawer').classList.contains('open')) openOutline(true);
    if (view === 'home') renderHome();
  }
  // Every switch and every text that depends on them
  function syncShown() {
    root.classList.toggle('nopy', !shown.py); root.classList.toggle('nopractice', !shown.practice);
    document.querySelectorAll('[data-show]').forEach(b => { const h = b.dataset.show; b.setAttribute('aria-checked', String(shown[h])); b.title = `${shown[h] ? 'Hide' : 'Show'} ${HIDES[h].name} in every section, in this browser`; });
    $('psBtn').title = shown.py ? 'Print, save as PDF, or download the code' : 'Print or save as PDF';
    $('searchIn').placeholder = shown.py ? 'Search lectures, terms, code…' : 'Search lectures and terms…';
  }
  // the whole row, not only the small switch
  document.querySelectorAll('.show-row').forEach(r => { const b = r.querySelector('[data-show]'); if (b) r.addEventListener('click', () => setShown(b.dataset.show, !shown[b.dataset.show])); });
  $('chap').addEventListener('click', e => { const b = e.target.closest('.hid-btn'); if (b) setShown(b.dataset.hide, false); });
  syncShown();

  // "On this page": the subsections of the open section, in a list that opens from the last breadcrumb chip (or, on
  // phones, a menu above the section). The chip and the list follow the subsection being read.
  let otpIO = null, otpCur = null, otpMark = null;   // otpCur: the subsection being read or shown; otpMark(id) sets it
  function syncOtpBtn() {
    const b = $('otpBtn'); if (!b) return;
    b.hidden = $('otp').hidden;
    const what = slides ? 'In this section' : 'On this page', h = $('otp').querySelector('.otp-h'), top = $('otp').querySelector('.otp-top');
    if (h) h.textContent = what; if (top) top.textContent = slides ? 'First slide' : 'Back to top';
    const no = otpCur ? otpCur.dataset.no : '', t = otpCur ? otpCur.dataset.toc || otpCur.dataset.title : what;
    b.children[0].textContent = no; b.children[1].textContent = t;
    b.title = (otpCur ? no + ' ' + t + ': ' : '') + 'all subsections';
    b.setAttribute('aria-label', what + (otpCur ? ', now at ' + no + ' ' + t : ''));
  }
  function openOnPage(on, refocus) {
    const rail = $('otp'), b = $('otpBtn');
    if (!on && !rail.classList.contains('open')) return;
    rail.classList.toggle('open', on);
    if (b) b.setAttribute('aria-expanded', String(on));
    if (on && b) {
      const bar = rail.parentNode.getBoundingClientRect(), x = b.getBoundingClientRect().left - bar.left;
      rail.style.left = Math.max(0, Math.min(x, bar.width - rail.offsetWidth)) + 'px';
      const l = rail.querySelector('.otp-l'), a = l.querySelector('a.on') || l.querySelector('a');
      if (a) { l.scrollTop += a.getBoundingClientRect().top - l.getBoundingClientRect().top - l.clientHeight / 3; a.focus({ preventScroll: true }); }
    } else if (refocus && b) b.focus({ preventScroll: true });
  }
  $('crumb').addEventListener('click', e => { if (e.target.closest('#otpBtn')) openOnPage(!$('otp').classList.contains('open')); });
  $('otp').addEventListener('click', e => { if (e.target.closest('a')) openOnPage(false); });
  document.addEventListener('click', e => { if (!e.target.closest('#otp, #otpBtn')) openOnPage(false); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && $('otp').classList.contains('open')) { e.stopPropagation(); openOnPage(false, true); } }, true);
  $('otp').addEventListener('focusout', e => { if (e.relatedTarget && !e.relatedTarget.closest('#otp, #otpBtn')) openOnPage(false); });
  addEventListener('resize', () => openOnPage(false));
  function renderOnPage() {
    if (otpIO) { otpIO.disconnect(); otpIO = null; }
    const subs = units.filter(u => u.dataset.level === '2');
    const rail = $('otp'), menu = $('otpM');
    otpCur = null; otpMark = null;
    if (!sec || !subs.length) { rail.hidden = true; menu.hidden = true; syncOtpBtn(); return; }
    const list = subs.map(u => `<a href="#" data-u="${esc(u.dataset.id)}"><span class="tn">${esc(u.dataset.no)}</span><span>${esc(u.dataset.toc || u.dataset.title)}</span></a>`).join('');
    rail.innerHTML = `<div class="otp-h">On this page</div><div class="otp-l">${list}</div><a href="#" class="otp-top">Back to top</a><div class="otp-prog" id="otpProg" hidden></div>`;
    menu.innerHTML = `<summary><span class="otp-h">On this page</span><span class="otp-cur"></span></summary><div class="otp-l">${list}</div>`;
    rail.hidden = false; menu.hidden = false; menu.open = false;
    const links = [...rail.querySelectorAll('.otp-l a'), ...menu.querySelectorAll('.otp-l a')];
    links.forEach(a => a.addEventListener('click', e => {
      e.preventDefault(); menu.open = false;
      const u = units.find(x => x.dataset.id === a.dataset.u);
      if (u && slides) show(units.indexOf(u), 'all');
      else if (u) { setTopBars(); u.scrollIntoView({ behavior: glide(u) }); }
    }));
    rail.querySelector('.otp-top').addEventListener('click', e => { e.preventDefault(); if (slides) show(0, 'all'); else scrollTo({ top: 0, behavior: glide() }); });
    const mark = otpMark = id => {
      const k = subs.findIndex(u => u.dataset.id === id);
      links.forEach(a => { const j = subs.findIndex(u => u.dataset.id === a.dataset.u); a.classList.toggle('on', j === k); a.classList.toggle('done', k >= 0 && j < k); });
      const u = subs[k]; menu.querySelector('.otp-cur').textContent = u ? u.dataset.no + ' ' + u.dataset.title : '';
      otpCur = u || null; syncOtpBtn(); markSideNav(); if (!slides) syncPill();
    };
    renderOtpProg(); syncOtpBtn();
    otpIO = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !slides) mark(e.target.dataset.level === '2' ? e.target.dataset.id : e.target.classList.contains('py') ? (units.find(x => x.classList.contains('py') && x.dataset.level === '2') || {}).dataset?.id : null); }), { rootMargin: '-15% 0px -75% 0px' });
    units.forEach(u => otpIO.observe(u));
  }

  // Progress at the end of the On this page list (only while progress is on): this section, its chapter, the course.
  function renderOtpProg() {
    const box = $('otpProg'); if (!box) return;
    if (!progOn || !sec) { box.hidden = true; box.innerHTML = ''; return; }
    const c = sec.ch, nr = c.readySecs.length, nDone = c.readySecs.filter(s => Progress.has('read', s.pid)).length;
    const nAll = READY.filter(s => Progress.has('read', s.pid)).length;
    const bar = (a, b, lbl) => { const pct = b ? Math.round(100 * a / b) : 0; return `<div class="prog" role="progressbar" aria-label="${lbl}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="width:${pct}%"></i></div>`; };
    const read = Progress.has('read', sec.pid), pr = practiceOf(sec.slug);
    box.hidden = false;
    box.innerHTML = `<div class="otp-h">Your progress</div>
      <p class="op-sec ${read ? 'ok' : ''}">${read ? '✓ You have read this section' : 'This section: not read yet'}</p>${pr ? `
      <p class="practonly">Practice here: ${+pr.sum.toFixed(1)} points, ${pr.n} of ${pr.of} answered</p>` : ''}
      <p>Chapter ${c.n}: ${nDone} of ${nr} read</p>${bar(nDone, nr, 'Sections of this chapter read')}
      <p>Course: ${nAll} of ${READY.length} read</p>${bar(nAll, READY.length, 'Sections of the course read')}
      <p class="op-off"><a href="#home" data-progoff>Turn off progress</a></p>`;
    box.querySelector('[data-progoff]').onclick = e => { e.preventDefault(); Progress.set(false); };
  }

  // Contents panel of the notes (instructor, Dec 2026; the slides have their own drawer, openOutline): the whole course, with
  // the subsections of the open section under it. It opens over the page and hides after a pick; pinned, it stays docked
  // beside the page. The pin is kept in this browser; it needs a window wide enough for both.
  const NPINKEY = 'entc689-nav-pin', navWide = matchMedia('(min-width: 901px)');
  const navState = { key: null, open: new Set(), pinned: false };   // key: what the list was drawn for; open: the chapters unfolded
  try { navState.pinned = localStorage.getItem(NPINKEY) === '1'; } catch (e) { /* storage unavailable */ }
  const navDocked = () => navState.pinned && navWide.matches;
  const navIsOpen = () => root.classList.contains('navopen');
  function renderSideNav() {
    const cn = sec ? sec.ch.n : (lecN && +String(lecN).replace('ch', '')) || 0;
    const subs = units.filter(u => u.dataset.level === '2');
    const key = lecN + (subs.length ? '' : ' loading'), fresh = navState.key !== key;
    if (fresh) { navState.key = key; navState.open = new Set([cn]); $('snSearch').value = ''; }
    const PARTC = ['--p-teal', '--p-blue', '--p-purple', '--p-orange', '--p-gold'];
    const row = (no, title) => `<span class="on">${esc(no)}</span><span>${title}</span>`;
    const find = (no, title) => `data-s="${esc((no + ' ' + title).toLowerCase())}"`;
    const l = $('snList'), top = l.scrollTop;
    l.innerHTML = PLAN.parts.map((p, pi) => {
      const chs = p.chapters.map(chByN).filter(Boolean);
      const review = chs.some(c => (c.readySecs || []).length) ? `<a class="nrev practonly" href="#review-${pi + 1}" title="Mixed practice from every section of this part">Mixed review</a>` : '';
      return `<div class="odp" style="--pc:var(${PARTC[pi % PARTC.length]})"><span>${esc(p.title)}</span>${review}</div>` + chs.map(c => {
        const secs = (c.sections || []).map(s => {
          const on = sec && s.pid === sec.pid;
          if (!s.ready) return `<span class="odsec off" ${find(s.pid, s.title)}>${row(s.pid, esc(s.title))}<span class="opn">soon</span></span>`;
          const tick = (Progress.has('read', s.pid) ? ' <i class="tick" title="Read">✓</i>' : '') + `<i class="pscore practonly" data-ps="${esc(s.slug)}">${scoreText(s.slug)}</i>`
            + (s.min ? ` <span class="smin">${s.tag === 'Self-study' ? '' : s.tag + ' · '}${s.min} min</span>` : '');
          return `<a class="odsec${on ? ' cur' : ''}" href="${secHash(s)}"${on ? ' aria-current="page"' : ''} ${find(s.pid, s.title + ' ' + s.tag)}>${row(s.pid, esc(s.title) + tick)}</a>`
            + (on && subs.length ? '<div class="odslides">' + subs.map(u => { const t = u.dataset.toc || u.dataset.title || ''; return `<button type="button" class="odi" data-u="${esc(u.dataset.id)}" ${find(u.dataset.no, t)}>${row(u.dataset.no, esc(t))}</button>`; }).join('') + '</div>' : '');
        }).join('');
        return `<details class="odc" data-ch="${c.n}" ${find(c.n, c.title)}${navState.open.has(c.n) ? ' open' : ''}><summary>${row(String(c.n), esc(c.title))}</summary>${secs || '<span class="odsec off"><span class="on"></span><span>Sections coming soon</span></span>'}</details>`;
      }).join('');
    }).join('');
    l.scrollTop = top; filterSideNav(); markSideNav(fresh);
  }
  // Highlight the subsection being read; center: bring it (or the open section) into view in the list, never scrolling the page
  function markSideNav(center) {
    const l = $('snList'), id = otpCur ? otpCur.dataset.id : null;
    l.querySelectorAll('.odi').forEach(b => { const on = b.dataset.u === id; b.classList.toggle('cur', on); b.toggleAttribute('aria-current', on); if (on) b.setAttribute('aria-current', 'location'); });
    const c = l.querySelector('.odi.cur') || l.querySelector('.odsec.cur'); if (!c || !navIsOpen()) return;
    const r = c.getBoundingClientRect(), b = l.getBoundingClientRect();
    if (center || ((r.top < b.top || r.bottom > b.bottom) && !$('sideNav').matches(':hover'))) l.scrollTop += r.top - b.top - b.height / 3;
  }
  function filterSideNav() {
    const q = $('snSearch').value.trim(), l = $('snList'); let n = 0;
    if (q) l.querySelectorAll('details.odc').forEach(d => {
      const all = matches(d.dataset.s, q); let any = all;
      d.querySelectorAll('.odsec, .odi').forEach(b => { const ok = all || !!(b.dataset.s && matches(b.dataset.s, q)); b.hidden = !ok; any = any || ok; });
      d.hidden = !any; d.open = any; if (any) n++;
    });
    if (q) l.querySelectorAll('.odp').forEach(p => { let e = p.nextElementSibling, any = false; while (e && !e.matches('.odp')) { any = any || !e.hidden; e = e.nextElementSibling; } p.hidden = !any; });
    $('snNone').hidden = !q || n > 0;
  }
  const navOpeners = () => [$('snTab'), $('crumb').querySelector('.cr-nav')].filter(Boolean);
  function openSideNav(on, focus) {
    if (on && !navIsOpen() && $('snSearch').value) { $('snSearch').value = ''; renderSideNav(); }   // opens on the whole course
    root.classList.toggle('navopen', on);
    navOpeners().forEach(b => b.setAttribute('aria-expanded', String(on)));
    if (on) markSideNav(true);
    if (!focus) return;
    const t = on ? $('snList').querySelector('.odi.cur') || $('snList').querySelector('.odsec.cur') || $('snSearch') : navOpeners().find(b => b.offsetParent || b.getClientRects().length);
    if (t) t.focus({ preventScroll: true });
  }
  function pinSideNav(on, keepOpen) {
    // the page gets narrower or wider: keep the line being read where it is
    const box = $('chap').getBoundingClientRect(), at = document.elementFromPoint(box.left + box.width / 2, innerHeight * 0.35);
    const u = at && at !== $('chap') && $('chap').contains(at) ? at : units[unitInView()], y = u ? u.getBoundingClientRect().top : 0;
    navState.pinned = on;
    try { localStorage.setItem(NPINKEY, on ? '1' : '0'); } catch (e) { /* storage unavailable */ }
    syncNavPin(); openSideNav(keepOpen); syncPill();
    if (u) scrollBy({ top: u.getBoundingClientRect().top - y, behavior: 'instant' });
    requestAnimationFrame(() => { redrawIn($('chap')); Ink.redrawAll(); });
  }
  function syncNavPin() {
    const on = navState.pinned; root.classList.toggle('navpin', on);
    $('snPin').setAttribute('aria-pressed', String(on));
    $('snPin').title = on ? 'Pinned: stays open. Click to let it hide after a pick' : 'Pin: keep the contents open beside the page';
  }
  const closeSideNav = focus => { if (navDocked()) pinSideNav(false, false); else openSideNav(false); if (focus) openSideNav(false, true); };
  syncNavPin(); openSideNav(navDocked());
  navWide.addEventListener('change', () => openSideNav(navDocked()));
  $('snTab').onclick = () => openSideNav(true, true);
  $('snClose').onclick = () => closeSideNav(true);
  $('snPin').onclick = () => pinSideNav(!navState.pinned, true);
  $('crumb').addEventListener('click', e => { if (e.target.closest('.cr-nav')) openSideNav(!navIsOpen(), true); });
  $('snList').addEventListener('click', e => {
    const s = e.target.closest('summary'), b = e.target.closest('.odi'), a = e.target.closest('a');
    if (s) { const d = s.parentNode, n = +d.dataset.ch; if (d.open) navState.open.delete(n); else navState.open.add(n); return; }
    if (a && (e.metaKey || e.ctrlKey || e.shiftKey)) return;   // opens in a new tab: nothing changes here
    if (b) { const u = units.find(x => x.dataset.id === b.dataset.u); if (u) { setTopBars(); u.scrollIntoView({ behavior: glide(u) }); } }
    if (a && a.classList.contains('cur')) { e.preventDefault(); scrollTo({ top: 0, behavior: glide() }); }
    if ((a || b) && !navDocked()) openSideNav(false);
  });
  $('snSearch').addEventListener('input', () => renderSideNav());
  $('snSearch').addEventListener('keydown', e => {
    if (e.key === 'Escape') { e.preventDefault(); if (e.target.value) { e.target.value = ''; renderSideNav(); } else if (!navDocked()) closeSideNav(true); }
    if (e.key === 'Enter') { const t = [...$('snList').querySelectorAll('a.odsec, .odi')].find(x => !x.hidden && !x.closest('details[hidden]') && matches(x.dataset.s, e.target.value)); if (t) t.click(); }
  });
  // a click anywhere outside the open panel hides it, unless it is pinned
  document.addEventListener('pointerdown', e => {
    if (navIsOpen() && !navDocked() && !e.target.closest('#sideNav, #snTab, .cr-nav')) openSideNav(false);
  }, true);

  /* ===== slides ===== */
  let spkOn = false, inkZoom = 1;   // inkZoom: how much smaller the slide is in the presenter window than for the class
  // iPad (instructor, Dec 31, 2026): the toolbar stands in the free strip below the slide, not on the slide. How much height
  // it needs there; 0 when it is hidden or stands on another side.
  function underPill() {
    const p = $('sPill');
    return IOS && !PHONE && !PRES && !root.classList.contains('pv') && p.classList.contains('dock-b') && p.offsetHeight ? p.offsetHeight + parseFloat(getComputedStyle(p).bottom) + 6 : 0;
  }
  // Outside full screen the top bar always shows and the slide starts below it (instructor, Dec 31, 2026). In full screen it does
  // the same (.pin; instructor, Jan 1, 2027) until the toolbar's button lets it go. Its height, else 0.
  const barRoom = () => { const b = document.querySelector('.lecbar'); return slides && !PRES && !root.classList.contains('pv') && (!root.classList.contains('fs') || b.classList.contains('pin')) ? b.offsetHeight : 0; };
  {
    // the bar on one row or two; on an iPad also the toolbar hidden, shown, on another side: the slide takes or gives the room
    const again = () => { if (!slides || !units[cur] || underPill() + '|' + barRoom() === roomWas) return; layoutPill(); sizeStage(); fitSlide(units[cur]); onSlide(units[cur]); Ink.redrawAll(); };
    const ro = new ResizeObserver(again); ro.observe(document.querySelector('.lecbar'));
    new MutationObserver(again).observe(document.querySelector('.lecbar'), { attributes: true, attributeFilter: ['class'] });   // pinned in full screen, or let go
    if (IOS && !PHONE) { ro.observe($('sPill')); new MutationObserver(again).observe($('sPill'), { attributes: true, attributeFilter: ['class', 'hidden'] }); }
  }
  let roomWas = '';
  function sizeStage() {
    // the slide fills the window below the top bar (a small margin) or, in full screen, the whole screen edge to edge
    const fs = root.classList.contains('fs'), under = underPill(), over = barRoom();
    roomWas = under + '|' + over;
    root.style.setProperty('--bh', over + 'px');
    const m = fs || root.classList.contains('pv') ? 0 : under ? 8 : 16;
    // on a phone held sideways the stage keeps room at its sides for the toolbar, the Next arrow and the camera cutout
    const st = root.classList.contains('slides') ? getComputedStyle(document.querySelector('.stagewrap')) : null;
    const side = st ? parseFloat(st.paddingLeft) + parseFloat(st.paddingRight) : 0;
    const pill = PRES ? $('sPill').offsetHeight + 14 : fs ? 0 : under;   // in the presenter window and on an iPad the toolbar is under the slide, not on it
    const sw = Math.max(280, Math.min(innerWidth - side - m, (innerHeight - m - pill - over) * 16 / 9));
    root.style.setProperty('--sw', sw + 'px');
    // full screen keeps the slide as large as the screen: only the height it leaves free goes to the toolbar
    root.style.setProperty('--ph', (PRES ? pill : Math.max(0, Math.min(under, innerHeight - over - sw * 9 / 16))) + 'px');
    if (!PRES && mate) tell();   // how wide the class sees the slide: the pen in the presenter window is as thick in proportion
    penZoom();
  }
  // In the presenter window a line and the spotlight are as large, for the slide, as they are for the class
  function penZoom() { if (PRES) Ink.configure({ zoom: inkZoom = (parseFloat(root.style.getPropertyValue('--sw')) || 1264) / (parseFloat(root.style.getPropertyValue('--class-sw')) || 1264) }); }
  const frags = u => [...u.querySelectorAll('.f')];
  // A worked example is open or closed (.closed), in the notes and on the slides alike. A closed solution keeps its room on
  // a slide, so opening it moves nothing: not the text size, not the pen marks.
  function setExample(ex, open) {
    const b = ex.querySelector(':scope > .ex-tog'), was = !ex.classList.contains('closed');
    if (!b || was === open) return;
    ex.classList.toggle('closed', !open);
    b.querySelector('.blbl').textContent = open ? 'Hide solution' : 'Show solution'; b.setAttribute('aria-expanded', String(open));
    if (open) redrawIn(ex.querySelector(':scope > .ex-sol'));
    if (slides) tell();
  }
  // with step-by-step reveal on, a solution opens and closes as its turn comes
  const stepExamples = fs => fs.forEach(f => { if (f.classList.contains('ex-sol')) setExample(f.parentElement, f.classList.contains('shown')); });
  const unitInsts = u => [...instances.entries()].filter(([el]) => u.contains(el)).map(([, i]) => i);
  const autoFirst = u => unitInsts(u).some(i => i.autoFirst);
  // Step-by-step reveal (the parts marked .f appear one click at a time) is off by default (instructor, Dec 2026): every
  // slide opens with all of its content and Next goes straight to the next slide. The stairs button on the pill turns it
  // on; remembered per browser. A story slide (autoFirst: one scene at a time, as in 4.2) always steps through its scenes.
  const STEPKEY = 'entc689-step-reveal';
  let stepReveal = false;
  try { stepReveal = localStorage.getItem(STEPKEY) === 'on'; } catch (e) { /* storage unavailable */ }
  const stepsOn = u => stepReveal || autoFirst(u);
  function setStepReveal(on) {
    stepReveal = on;
    try { localStorage.setItem(STEPKEY, on ? 'on' : 'off'); } catch (e) { /* storage unavailable */ }
    if (slides && units[cur] && !autoFirst(units[cur])) show(cur, on ? 0 : 'all'); else syncPill();   // on: this slide starts over, so the button does something you can see
  }
  function show(i, mode) {
    if (!units.length) return;
    cur = Math.max(0, Math.min(units.length - 1, i));
    if (!stepsOn(units[cur])) mode = 'all';   // also for 'keep': a section opened straight in slides has shown nothing yet
    units.forEach((u, k) => u.classList.toggle('cur', k === cur));
    const u = units[cur], fs = frags(u);
    if (mode !== 'keep') fs.forEach((f, k) => f.classList.toggle('shown', mode === 'all' || k < (mode || 0)));
    if (autoFirst(u) && fs.length && !fs.some(f => f.classList.contains('shown'))) fs[0].classList.add('shown');
    if (stepsOn(u)) stepExamples(fs);
    // the last breadcrumb chip names the subsection this slide belongs to
    if (slides && otpMark) { let k = cur; while (k > 0 && units[k].dataset.level !== '2' && !units[k].classList.contains('section-head')) k--; otpMark(units[k].dataset.level === '2' ? units[k].dataset.id : null); }
    $('pNum').innerHTML = `<b>${cur + 1}</b><span class="sl"> / </span><i>${units.length}</i>`; $('pNum').setAttribute('aria-label', `Slide ${cur + 1} of ${units.length}. Activate to type another slide number`); syncPill();
    if (slides && !root.classList.contains('printing')) $('slSay').textContent = `Slide ${cur + 1} of ${units.length}: ${((u.dataset.no || '') + ' ' + (u.dataset.title || '')).trim()}`;   // read out by a screen reader
    $('sProg').style.setProperty('--p', ((cur + 1) / units.length * 100) + '%');
    if ($('oDrawer').classList.contains('open')) $('oList').querySelectorAll('.odi').forEach(b => b.classList.toggle('cur', +b.dataset.k === cur));
    $('spk').innerHTML = '<b>Speaker notes · </b>' + ((u.querySelector('.speaker') || {}).innerHTML || '—');
    try { sessionStorage.setItem('slide-' + lecN, String(cur)); } catch (e) { /* ignore */ }
    if (cur === units.length - 1 && sec && sec.ready && notShown !== sec.pid) Progress.mark('read', sec.pid);
    onSlide(u); fitSlide(u); if (u.dataset.fit !== '100') { onSlide(u); regrow(u); }
    u.querySelectorAll('img').forEach(im => { if (!im.complete) im.addEventListener('load', () => { if (units[cur] === u) { fitSlide(u); onSlide(u); } }, { once: true }); });
    [160, 700].forEach(ms => setTimeout(() => { if (slides && units[cur] === u && (over(u) || (ms === 160 && u.dataset.fit === '100'))) {   /* a slide already shrunk to fit is left alone: measured again before its canvas is redrawn, it would jump to full size and back */ const f = u.dataset.fit; fitSlide(u); if (u.dataset.fit !== f) { onSlide(u); regrow(u); } } }, ms));   // widgets that size themselves a moment later
    requestAnimationFrame(() => Ink.redrawAll());
  }
  // Autofit, like PowerPoint: shrink a slide's text (down to 64%) when its content is taller than the slide.
  // On a slide with room to spare, card grids, reference lists, tables, chats and prompt boxes grow (up to 160%,
  // through --gb) and a card grid that ends the slide stretches down to the footer. Titles and paragraphs keep their size.
  const over = u => u.scrollHeight > u.clientHeight + (u.classList.contains('section-head') ? 0 : 4);   // a section head ends in a framed box: keep it off the footer
  const GROW = ':scope > .ccards, :scope ol.refs, :scope > .tw, :scope .chat, :scope .prompt-anat';
  // A slide that is still too tall (an exercise, a long reference list, a simulation on a phone) scrolls. It then ends
  // above the footer (.scrolls), and a button over its lower edge says that there is more and scrolls to it.
  function scrollCue(u) {
    const chap = $('chap');
    let cue = chap.querySelector(':scope > .scroll-cue');
    if (!cue) {
      cue = document.createElement('div'); cue.className = 'scroll-cue';
      cue.innerHTML = '<button type="button" data-a="more"></button><button type="button" class="alt" data-a="notes">Open in notes</button>';
      chap.appendChild(cue);
      cue.querySelector('[data-a=more]').onclick = () => { const c = units[cur]; if (c) c.scrollBy({ top: c.clientHeight * 0.8, behavior: motion() ? 'smooth' : 'auto' }); };
      cue.querySelector('[data-a=notes]').onclick = () => { if (sec) location.hash = secHash(sec).slice(1); };
    }
    const scrolls = u.scrollHeight > u.clientHeight + 6;
    u.classList.toggle('scrolls', scrolls);
    if (scrolls) u.tabIndex = 0; else u.removeAttribute('tabindex');   // so the arrow keys can scroll it once it has the focus
    const ex = [...u.querySelectorAll('.exercise')];
    const upd = () => {
      if (units[cur] !== u) return;
      const left = u.scrollHeight - u.clientHeight - u.scrollTop;
      cue.classList.toggle('on', slides && u.classList.contains('scrolls') && left > 12);
      const next = ex.findIndex(e => e.getBoundingClientRect().top > u.getBoundingClientRect().bottom - 40);
      cue.querySelector('[data-a=more]').textContent = next > 0 ? `Exercise ${next + 1} of ${ex.length} below ↓` : 'More below ↓';
      cue.querySelector('[data-a=notes]').hidden = !(innerWidth < 900 && u.querySelector('.bench'));
    };
    if (!u.dataset.cue) { u.dataset.cue = '1'; u.addEventListener('scroll', () => u.cueUpd && u.cueUpd(), { passive: true }); }
    u.cueUpd = upd; upd();
  }
  function fitSlide(u) {
    if (!u) return;
    u.style.fontSize = ''; u.style.removeProperty('--gb'); u.style.removeProperty('--fk');
    u.querySelectorAll(':scope > .ccards[style]').forEach(c => (c.style.minHeight = ''));
    u.classList.remove('scrolls', 'tight');
    if (!slides) return;
    if (u.querySelector('.exercise')) { scrollCue(u); return; }
    // a reference list stays readable: it shrinks a little, then scrolls above the footer
    const minPct = u.classList.contains('refs-unit') ? 80 : 64;
    let pct = 100;
    while (over(u) && pct > minPct) { pct -= 4; u.style.fontSize = pct + '%'; u.style.setProperty('--fk', 100 / pct); }
    u.dataset.fit = String(pct);
    if (u.classList.contains('chopen')) { const q = $('chap').querySelector(':scope > .scroll-cue'); if (q) q.classList.remove('on'); return; }   // a chapter opener is cropped by design (the big numeral)
    if (over(u)) u.classList.add('tight');   // at the smallest size and still a little too tall: close up the gaps
    scrollCue(u);
    if (pct !== 100 || u.classList.contains('section-head')) return;
    if (![...u.querySelectorAll(GROW)].some(e => e.offsetParent)) return;
    if ([...u.querySelectorAll('.bench, .cell, canvas:not(.ink-layer)')].some(e => e.offsetParent)) return;
    let g = 1;
    while (g < 1.6) {
      const ng = Math.round((g + 0.05) * 100) / 100;
      u.style.setProperty('--gb', ng);
      if (over(u)) { if (g === 1) u.style.removeProperty('--gb'); else u.style.setProperty('--gb', g); break; }
      g = ng;
    }
    u.dataset.grow = String(g);
    // a grid of cards that ends the slide stretches down to the footer
    const flow = [...u.children].filter(c => !c.matches('.slidefoot, .ink-layer') && getComputedStyle(c).display !== 'none' && getComputedStyle(c).position !== 'absolute');
    const last = flow[flow.length - 1];
    if (last && last.classList.contains('ccards')) {
      const room = u.getBoundingClientRect().bottom - (parseFloat(getComputedStyle(u).paddingBottom) || 0) - last.getBoundingClientRect().bottom - (parseFloat(getComputedStyle(last).marginBottom) || 0);
      if (room > 8) { last.style.minHeight = (last.getBoundingClientRect().height + room) + 'px'; if (over(u)) last.style.minHeight = ''; }
    }
  }
  // A canvas takes its new, smaller height only when it is drawn again, so fitSlide measures it too tall and shrinks the
  // slide further than needed. Now that everything is drawn: the largest size that fits, found in at most four tries.
  function regrow(u, draw = onSlide) {
    let lo = +u.dataset.fit, hi = 100;
    if (!(lo < 100) || u.classList.contains('scrolls') || over(u) || !u.querySelector('canvas:not(.ink-layer)')) return;
    const put = p => { u.style.fontSize = p === 100 ? '' : p + '%'; if (p === 100) u.style.removeProperty('--fk'); else u.style.setProperty('--fk', 100 / p); u.dataset.fit = String(p); draw(u); };
    while (lo < hi) { const mid = lo + 4 * Math.ceil((hi - lo) / 8); put(mid); if (over(u)) hi = mid - 4; else lo = mid; }
    if (+u.dataset.fit !== lo) put(lo);
  }
  // A slide that builds up in steps says where it is, in its footer in front of the page number: "Step 2 of 5".
  // An attribute drawn by CSS, so the code that rewrites the footer and the printed pages never see it.
  function stepMark(u) {
    const f = u.querySelector(':scope > .slidefoot > span:last-child');
    if (!f) return;
    const fs = stepsOn(u) ? frags(u) : [], k = fs.filter(x => x.classList.contains('shown')).length;
    if (slides && fs.length > 1) f.dataset.step = k ? `Step ${k} of ${fs.length}` : `${fs.length} steps`; else delete f.dataset.step;
  }
  function onSlide(u) { stepMark(u); if (slides) tell(); unitInsts(u).forEach(i => { try { (i.onSlide || i.redraw).call(i, u); } catch (e) { /* ignore */ } }); }
  function next() {
    if (!slides) return;
    const hid = frags(units[cur]).filter(f => !f.classList.contains('shown'));
    if (hid.length) { hid[0].classList.add('shown'); stepExamples([hid[0]]); onSlide(units[cur]); }
    else if (cur < units.length - 1) show(cur + 1, 0);
    else goSection(1);
  }
  function prev() {
    if (!slides) return;
    const shown = stepsOn(units[cur]) ? frags(units[cur]).filter(f => f.classList.contains('shown')) : [];
    if (shown.length > (autoFirst(units[cur]) ? 1 : 0)) { const f = shown[shown.length - 1]; f.classList.remove('shown'); stepExamples([f]); onSlide(units[cur]); }
    else if (cur > 0) show(cur - 1, 'all');
    else goSection(-1);
  }
  // The slides run on through the whole course: past the last slide of a section comes the first slide of the
  // next ready section, and before the first slide the last slide of the previous one.
  const nextSec = d => { const i = sec ? READY.findIndex(s => s.pid === sec.pid) : -1; return i < 0 ? null : READY[i + d] || null; };
  function goSection(d) {
    const t = nextSec(d);
    if (!t) return;
    try { sessionStorage.setItem('slide-' + t.pid, d > 0 ? '0' : 'last'); } catch (e) { /* ignore */ }
    location.hash = secHash(t, true);
  }
  /* ===== speaker notes: in the presenter window (presenter.html, instructor, Dec 2026), or as a strip on the slide (••• menu; phones) =====
     The slides tell the window where they are and take Next and Back from it over a BroadcastChannel; sid pairs this tab with its own window. */
  const strip = () => { spkOn = !spkOn; $('spk').hidden = !spkOn; };
  // PRES: this page is the slide inside the presenter window, with the toolbar (instructor, Dec 2026: PowerPoint style, every tool usable there).
  // That slide and the one the class sees are equals: each tells the other what changed, and takes over what it hears without telling it back.
  const PRES = root.classList.contains('pres'), QUERY = new URLSearchParams(location.search);
  let chan = null, sid = '', presWin = null, tellT = 0, mate = false, echo = '', want = null, wantT = 0, quiet = 0, last = '';   // mate: the other one is there; echo: the state both know of; want: heard, but its section is still loading
  const post = m => { if (chan) chan.postMessage(Object.assign({ s: sid, r: PRES ? 'pres' : 'show' }, m)); };
  const share = m => { if (mate) post(m); };
  function setMate(on) { if (mate === on) return; mate = on; Ink.configure({ share: on ? m => post({ ink: m }) : null }); }
  if (!root.classList.contains('pv')) try {
    sid = (PRES && QUERY.get('s')) || sessionStorage.getItem('present-sid') || Math.random().toString(36).slice(2, 10); if (!PRES) sessionStorage.setItem('present-sid', sid);
    chan = new BroadcastChannel('course-present');
    chan.onmessage = e => {
      const d = e.data || {}; if (d.s !== sid || !d.r || d.r === (PRES ? 'pres' : 'show')) return;
      if (d.bye) return setMate(false);
      setMate(true);
      if (d.hello) { echo = ''; quiet = 0; tellNow(); }
      else if (d.state) follow(d);
      else if (d.come) { if (!PRES) location.hash = d.come; }
      else if (view === 'lecture' && slides) hearTool(d);
    };
    const hello = () => post({ hello: 1 });
    quiet = performance.now() + 900;   // just opened: the other one says first where it is
    setTimeout(() => { hello(); setTimeout(tell, 900); }, 0);
    addEventListener('pagehide', () => post({ bye: 1 }));
    addEventListener('pageshow', e => { if (e.persisted) hello(); });
    document.addEventListener('visibilitychange', () => { if (!document.hidden) hello(); });   // a tab in the background of a tablet hears nothing
  } catch (e) { chan = null; }
  const tell = () => { if (chan) { clearTimeout(tellT); tellT = setTimeout(tellNow, 30); } };
  function slideState() {
    const u = units[cur], fs = stepsOn(u) ? frags(u) : [], name = x => ((x.dataset.no || '') + ' ' + (x.dataset.title || '')).trim();
    const at = x => ({ pid: sec.pid, id: x.dataset.id, hash: `${secHash(sec, true)}/${x.dataset.id}`, title: name(x), wb: x.classList.contains('wb') });
    const nx = units[cur + 1], ns = nx ? null : nextSec(1);
    return Object.assign(at(u), {
      state: 1, i: cur + 1, n: units.length, sec: `${sec.pid} ${sec.title}`, steps: fs.length, shown: fs.length ? fs.filter(f => f.classList.contains('shown')).length : 999,
      open: [...u.querySelectorAll('.example')].map((x, k) => (x.classList.contains('closed') ? -1 : k)).filter(k => k >= 0),
      wbs: wbNow(), rev: stepReveal, parts: Object.assign({}, shown), sw: parseFloat(root.style.getPropertyValue('--sw')) || 0,
      notes: (u.querySelector('.speaker') || {}).innerHTML || '', next: nx ? at(nx) : ns ? { pid: ns.pid, id: '', hash: secHash(ns, true), title: `Next section: ${ns.pid} ${ns.title}` } : null
    });
  }
  const stateKey = d => [d.pid, d.id, d.shown, d.open.join(), d.wbs.map(w => w.id).join(), d.rev, JSON.stringify(d.parts), PRES ? '' : Math.round(d.sw)].join(' ');
  function tellNow() {
    if (!chan || (want && performance.now() - wantT < 8000)) return;
    if (PRES && (view !== 'lecture' || !slides)) { if (last) location.hash = last; return; }   // that window shows slides and nothing else
    if (view !== 'lecture' || !slides || !units.length || !sec) { if (echo !== 'off') { echo = 'off'; post({ off: 1, state: 1 }); } return; }
    const d = slideState(), key = stateKey(d); last = d.hash;
    if (PRES) try { parent.PresenterView.state(d); } catch (e) { /* opened by hand, outside the presenter window */ }
    if (key === echo || performance.now() < quiet) return;
    echo = key; post(d);
  }
  // The other window went somewhere: go there too, unless this one shows another page of the site.
  function follow(d) {
    if (d.off) return;
    if (!PRES && (view !== 'lecture' || !slides)) { post({ off: 1, state: 1 }); return; }
    quiet = 0; want = d; wantT = performance.now();
    if (PRES && d.sw) { root.style.setProperty('--class-sw', d.sw); penZoom(); }
    if (lecN !== d.pid || !slides) location.hash = d.hash; else followNow();
  }
  function followNow() {
    if (!want || lecN !== want.pid || !slides || !units.length || $('chap').querySelector(':scope > .soon-note')) return;
    const d = want; want = null;
    if (stepReveal !== d.rev) { stepReveal = d.rev; syncPill(); }
    Object.keys(d.parts || {}).forEach(h => { if (h in shown && shown[h] !== d.parts[h]) setShown(h, d.parts[h]); });
    wbPlace(d.wbs);
    const k = units.findIndex(u => u.dataset.id === d.id);
    if (k >= 0) {
      const u = units[k];
      if (k !== cur || !u.classList.contains('cur')) show(k, 'all');
      frags(u).forEach((f, i) => f.classList.toggle('shown', i < d.shown));
      u.querySelectorAll('.example').forEach((x, i) => setExample(x, d.open.includes(i)));
      onSlide(u); syncPill();
    }
    const s = slideState(); echo = stateKey(s);
    if (PRES) tell();
  }
  // The added blank pages, as the other window has them
  const wbNow = () => { const out = []; let a = null; units.forEach(u => { if (!u.classList.contains('wb')) a = u.dataset.id; else out.push({ id: u.dataset.id, after: a }); }); return out; };
  function wbPlace(list) {
    if (JSON.stringify(wbNow()) === JSON.stringify(list)) return;
    const chap = $('chap'), on = units[cur], old = new Map(units.filter(u => u.classList.contains('wb')).map(u => [u.dataset.id, u])), fresh = [];
    old.forEach(u => u.remove());
    list.forEach(w => {
      let a = chap.querySelector(`.unit[data-id="${CSS.escape(w.after)}"]`), u = old.get(w.id); if (!a) return;
      while (a.nextElementSibling && a.nextElementSibling.classList.contains('wb')) a = a.nextElementSibling;
      if (!u) { u = wbUnit(w.id); slideFoot(u); fresh.push(u); }
      a.after(u);
    });
    units = [...chap.querySelectorAll('.unit')]; cur = Math.max(0, units.indexOf(on));
    footNums(); if (fresh.length) Ink.attach(fresh);
  }
  // What else the class sees: marks and laser, blank screen, spotlight, timer, and the buttons and sliders of a simulation.
  const CTL = 'button, select, summary, input[type="range"], input[type="checkbox"], input[type="radio"], input[type="number"]', NOCTL = '.cell, .exercise, .ex-tog, .bench-more, .feedback, .fb-btn';
  const ctls = u => [...u.querySelectorAll(CTL)].filter(x => !x.closest(NOCTL));
  let hearing = false;
  function hearTool(d) {
    if (d.ink) Ink.hear(d.ink);
    else if ('blank' in d) { blank.hidden = !d.blank; blank.classList.toggle('white', d.blank === 'w'); }
    else if ('spot' in d) { spot.hidden = !d.spot; if (d.spot) { const r = $('chap').getBoundingClientRect(); [['--x', r.left + d.spot[0] * r.width], ['--y', r.top + d.spot[1] * r.width], ['--r', d.spot[2] * r.width]].forEach(([k, v]) => spot.style.setProperty(k, v + 'px')); } }
    else if ('timer' in d) { hearing = true; startTimer(d.timer); hearing = false; }
    else if (d.ctl) {
      const u = units[cur], x = u && u.dataset.id === d.ctl.id && ctls(u)[d.ctl.k];
      if (!x || x.tagName !== d.ctl.tag) return;
      if (d.ctl.v == null) { x.click(); return; }
      x.value = d.ctl.v; ['input', 'change'].forEach(t => x.dispatchEvent(new Event(t, { bubbles: true })));
    }
  }
  const shareCtl = (e, v) => {
    if (!mate || !e.isTrusted || !slides || !units[cur]) return;
    const x = e.target.closest && e.target.closest(CTL), u = units[cur];
    if (!x || !u.contains(x) || x.matches('select, input:not([type="checkbox"], [type="radio"])') !== v) return;
    const k = ctls(u).indexOf(x); if (k >= 0) post({ ctl: { id: u.dataset.id, k, tag: x.tagName, v: v ? x.value : null } });
  };
  document.addEventListener('click', e => shareCtl(e, false), true);
  document.addEventListener('input', e => shareCtl(e, true), true);
  // In the presenter window the slide stays a slide: a link to anything else opens in a tab of its own, and the toolbar's height sets the room for the slide.
  if (PRES) {
    document.addEventListener('click', e => {
      const a = e.target.closest && e.target.closest('a[href]'), h = a && a.getAttribute('href');
      if (!a || e.defaultPrevented) return;
      if (/^#lecture-\d+-\d+(\/|$)/.test(h)) { e.preventDefault(); location.hash = h.replace(/^(#lecture-\d+-\d+)/, '$1-slides'); }
      else if (!/^#lecture-/.test(h) && a.target !== '_blank') { e.preventDefault(); window.open(h[0] === '#' ? location.pathname + h : a.href, '_blank'); }
    });
    let ph = 0; new ResizeObserver(() => { const h = $('sPill').offsetHeight; if (h === ph || !slides || !units[cur]) return; ph = h; sizeStage(); fitSlide(units[cur]); onSlide(units[cur]); Ink.redrawAll(); }).observe($('sPill'));
  }
  // On a computer the presenter window opens beside the slides; on a tablet it is a tab of its own (a second window there is the reader's choice).
  function openPresenter() {
    if (PRES) return;
    if (!chan || PHONE || Math.min(screen.width, screen.height) < 600 || innerWidth < 600) return strip();   // too small for it
    if (presWin && !presWin.closed && mate) { presWin.focus(); return; }
    const at = units[cur] && sec ? `${secHash(sec, true)}/${units[cur].dataset.id}` : '';
    presWin = window.open(`presenter.html?s=${sid}${at}`, 'present-' + sid, IOS || matchMedia('(pointer: coarse)').matches ? '' : `width=${Math.min(1440, screen.availWidth - 60)},height=${Math.min(900, screen.availHeight - 60)}`);
    if (!presWin) toast('Your browser blocked the presenter window. Allow pop-ups for this site, then press N again.', 8000);
  }
  $('sNotes').onclick = openPresenter;
  // The other end: a picture of one slide inside that window (root class "pv"). It is told which slide, how many steps and which solutions show.
  let pvWant = null;
  function pvApply() {
    if (!pvWant || lecN !== pvWant.pid || !slides || !units.length || ($('chap').querySelector(':scope > .soon-note'))) return;
    const k = pvWant.id ? units.findIndex(u => u.dataset.id === pvWant.id) : 0; if (k < 0) return;
    if (k !== cur || !units[k].classList.contains('cur')) show(k, 'all');
    frags(units[k]).forEach((f, i) => f.classList.toggle('shown', i < pvWant.shown));
    units[k].querySelectorAll('.example').forEach((x, i) => setExample(x, pvWant.open.includes(i)));
    onSlide(units[k]);
  }
  if (root.classList.contains('pv')) window.CoursePV = { go(o) { pvWant = o; if (lecN !== o.pid || !slides) location.replace(location.href.split('#')[0] + o.hash); else pvApply(); } };   // the full address: a bare #… would be read against presenter.html, which calls this
  // All slides: live thumbnails (each slide cloned and scaled down), filterable by number or words
  const slideKey = (u, k) => ((u.dataset.no || '') + ' ' + (u.dataset.title || '') + ' #' + (k + 1)).toLowerCase();
  const matches = (key, q) => q.toLowerCase().split(/\s+/).filter(Boolean).every(w => key.includes(w) || ('#' + w) === key.split(' ').pop());
  // The card under the mouse grows (.ot:hover in index.html): how much, and from which point, so that it stays below the
  // title bar and inside the window. Offsets, not getBoundingClientRect: they ignore a card that is still shrinking.
  function growFrom(b, o) {
    const w = b.offsetWidth, h = b.offsetHeight, x = b.offsetLeft - o.scrollLeft, y = b.offsetTop - o.scrollTop, gap = 8;
    const top = o.querySelector('.ovh').getBoundingClientRect().bottom, W = o.clientWidth, H = o.clientHeight;
    const z = Math.max(1, Math.min(1.7, (W - 2 * gap) / w, (H - top - 2 * gap) / h));
    // the share of the extra size that goes to the left (or up): half, unless an edge is too near
    const share = (start, size, lo, hi) => { const more = size * (z - 1); if (more < 1) return 50; return 100 * Math.max(0, Math.min(1, Math.min(Math.max(0.5, (start + size + more - hi) / more), (start - lo) / more))); };
    b.style.setProperty('--oz', z.toFixed(3));
    b.style.transformOrigin = share(x, w, gap, W - gap) + '% ' + share(y, h, top + gap, H - gap) + '%';
  }
  // A simulation draws only while its slide is laid out, and a slide is fitted when it is first shown. So for its picture in
  // All slides a slide that is not open is laid out for a moment, drawn and fitted, and put back before the browser paints:
  // nothing is seen, and no animation starts (redraw, never onSlide).
  function drawHidden(u) {
    if (u.classList.contains('cur')) return;
    const hid = frags(u).filter(f => !f.classList.contains('shown'));
    u.classList.add('cur'); hid.forEach(f => f.classList.add('shown'));
    try { redrawIn(u); fitSlide(u); if (+u.dataset.fit < 100) { redrawIn(u); regrow(u, redrawIn); } }
    finally { u.classList.remove('cur'); hid.forEach(f => f.classList.remove('shown')); }
  }
  let ovRun = 0;
  function overview(force) {
    const o = $('over');
    const open = force != null ? force : o.hidden;
    if (!open) { o.hidden = true; return; }
    openOutline(false);
    const sw = parseFloat(getComputedStyle(root).getPropertyValue('--sw')) || 1000;
    const og = $('og'); og.innerHTML = '';
    o.hidden = false; $('ovSearch').value = '';
    const inners = [], run = ++ovRun;
    const fill = (u, inner, again) => {
      drawHidden(u);
      // a photo that has not come yet has no height: fit and copy the slide once more when its photos are in
      const wait = again ? [] : [...u.querySelectorAll('img')].filter(im => !im.complete);
      if (wait.length) Promise.all(wait.map(im => new Promise(r => { im.addEventListener('load', r, { once: true }); im.addEventListener('error', r, { once: true }); im.loading = 'eager'; })))
        .then(() => { if (run === ovRun && !o.hidden && u.isConnected) { inner.textContent = ''; fill(u, inner, true); } });
      const c = u.cloneNode(true); c.classList.add('cur'); c.style.fontSize = u.style.fontSize;
      c.querySelectorAll('.speaker, .ink-layer').forEach(e => e.remove());
      c.querySelectorAll('[id]').forEach(e => { if (!e.closest('svg')) e.removeAttribute('id'); });
      c.querySelectorAll('.f').forEach(f => f.classList.add('shown'));
      const oc = [...u.querySelectorAll('canvas:not(.ink-layer)')], cc = [...c.querySelectorAll('canvas')];
      cc.forEach((cv, n) => { const src = oc[n]; if (!src || !src.width) return; try { cv.width = src.width; cv.height = src.height; cv.getContext('2d').drawImage(src, 0, 0); } catch (e) { /* ignore */ } });
      inner.appendChild(c);
    };
    units.forEach((u, k) => {
      const b = document.createElement('button'); b.className = 'ot' + (k === cur ? ' cur' : ''); b.dataset.k = k; b.dataset.s = slideKey(u, k);
      const fr = document.createElement('div'); fr.className = 'ot-fr';
      const inner = document.createElement('div'); inner.className = 'chap ot-in'; inner.inert = true; inner.style.width = sw + 'px'; inners.push(inner);
      fr.appendChild(inner); b.appendChild(fr);
      b.insertAdjacentHTML('beforeend', `<span class="ot-l"><b>${k + 1}</b>${esc((u.dataset.no ? u.dataset.no + ' ' : '') + (u.dataset.title || ''))}</span>`);
      b.onclick = () => { o.hidden = true; show(k, 'all'); };
      b.addEventListener('pointerenter', () => growFrom(b, o));
      og.appendChild(b);
    });
    // the pictures come a few at a time, the open slide and its neighbors first, so that the grid opens at once
    const us = units, at = cur, order = us.map((u, k) => k).sort((a, b) => Math.abs(a - at) - Math.abs(b - at));
    const some = () => {
      if (run !== ovRun || o.hidden) return;
      const t = performance.now();
      while (order.length && performance.now() - t < 40) { const k = order.shift(); if (us[k].isConnected) try { fill(us[k], inners[k]); } catch (e) { console.error(e); } }
      if (order.length) setTimeout(some, 0);
      else if (units[cur] && units[cur].cueUpd) units[cur].cueUpd();   // fitting the others may have touched the open slide's "More below" button
    };
    some();
    requestAnimationFrame(() => {
      const f = og.querySelector('.ot-fr'); if (!f) return;
      const sc = f.clientWidth / sw; og.querySelectorAll('.ot-in').forEach(n => (n.style.transform = `scale(${sc})`));
      const c = og.querySelector('.ot.cur'); if (c) c.scrollIntoView({ block: 'center' }); if (c) c.focus({ preventScroll: true });
    });
  }
  $('ovSearch').addEventListener('input', () => { const q = $('ovSearch').value; $('og').querySelectorAll('.ot').forEach(b => (b.hidden = !matches(b.dataset.s, q))); });
  $('ovSearch').addEventListener('keydown', e => {
    if (e.key === 'Escape') { e.preventDefault(); overview(false); }
    if (e.key === 'Enter') { const b = [...$('og').querySelectorAll('.ot')].find(x => !x.hidden); if (b) b.click(); }
  });
  $('ovClose').onclick = () => overview(false);
  // Contents drawer: the whole course (parts, chapters, sections), with the slides of the open section listed
  // under it. A section opens its slides; a slide jumps there. Search covers sections and this section's slides.
  const OD_PARTC = ['--p-teal', '--p-blue', '--p-purple', '--p-orange', '--p-gold'];
  let outFrom = null;
  function openOutline(force) {
    const d = $('oDrawer');
    const open = force != null ? force : !d.classList.contains('open'), was = d.classList.contains('open');
    if (open && !was) outFrom = document.activeElement;
    d.classList.toggle('open', open);
    if (!open) {   // the keyboard goes back to where it was, unless it has gone somewhere else already
      if (was && d.contains(document.activeElement)) { if (outFrom && outFrom !== document.body && outFrom.isConnected && outFrom.getClientRects().length) outFrom.focus({ preventScroll: true }); else document.activeElement.blur(); }
      return;
    }
    const curCh = sec ? sec.ch.n : null;
    const slideRows = () => units.map((u, k) => `<button class="odi${k === cur ? ' cur' : ''}${u.dataset.level === '1' ? ' l1' : ''}" data-k="${k}" data-s="${esc(slideKey(u, k))}"><span class="on">${esc(u.dataset.no || '')}</span><span>${esc(u.dataset.title || '')}</span><span class="opn">${k + 1}</span></button>`).join('');
    $('oList').innerHTML = PLAN.parts.map((p, pi) => `<div class="odp" style="--pc:var(${OD_PARTC[pi % OD_PARTC.length]})">${esc(p.title)}</div>` + p.chapters.map(n => {
      const c = chByN(n); if (!c) return '';
      const secs = (c.sections || []).map(s => {
        const isCur = sec && s.pid === sec.pid, key = esc((s.pid + ' ' + s.title).toLowerCase());
        const row = s.ready
          ? `<a class="odsec${isCur ? ' cur' : ''}" href="${secHash(s, true)}" data-pid="${esc(s.pid)}" data-s="${key}"><span class="on">${esc(s.pid)}</span><span>${esc(s.title)}</span></a>`
          : `<span class="odsec off" data-s="${key}"><span class="on">${esc(s.pid)}</span><span>${esc(s.title)}</span><span class="opn">soon</span></span>`;
        return row + (isCur ? `<div class="odslides">${slideRows()}</div>` : '');
      }).join('');
      return `<details class="odc" data-s="${esc((n + ' ' + c.title).toLowerCase())}"${n === curCh ? ' open' : ''}><summary><span class="on">${n}</span><span>${esc(c.title)}</span></summary>${secs || '<span class="odsec off"><span class="on"></span><span>Sections coming soon</span></span>'}</details>`;
    }).join('')).join('');
    $('oList').querySelectorAll('.odi').forEach(b => (b.onclick = () => { openOutline(false); show(+b.dataset.k, 'all'); }));
    // a section picked in the contents opens at its first slide, not where it was last left (instructor, Nov 2026)
    $('oList').querySelectorAll('a.odsec').forEach(a => a.addEventListener('click', e => {
      openOutline(false);
      try { sessionStorage.setItem('slide-' + a.dataset.pid, '0'); } catch (err) { /* ignore */ }
      if (sec && a.dataset.pid === sec.pid && slides) { e.preventDefault(); show(0, 'all'); }
    }));
    $('oSearch').value = ''; $('oNone').hidden = true;
    const c = $('oList').querySelector('.odi.cur') || $('oList').querySelector('.odsec.cur'); if (c) c.scrollIntoView({ block: 'center' });
    (c || $('oSearch')).focus({ preventScroll: true });   // as in the notes: Tab and Enter go on from the slide being shown
  }
  $('oSearch').addEventListener('input', () => {
    const q = $('oSearch').value.trim(); let n = 0;
    $('oList').querySelectorAll('details.odc').forEach(dd => {
      const chHit = !!q && matches(dd.dataset.s, q);
      let any = false;
      dd.querySelectorAll('.odi, .odsec').forEach(b => { const ok = !q || chHit || (b.dataset.s && matches(b.dataset.s, q)); b.hidden = !ok; if (ok) { any = true; n++; } });
      dd.hidden = !!q && !any;
      if (q && any) dd.open = true;
    });
    $('oList').querySelectorAll('.odp').forEach(p => { let el = p.nextElementSibling, vis = false; while (el && !el.classList.contains('odp')) { if (!el.hidden) vis = true; el = el.nextElementSibling; } p.hidden = !vis; });
    $('oNone').hidden = n > 0;
  });
  $('oSearch').addEventListener('keydown', e => {
    if (e.key === 'Escape') { e.preventDefault(); openOutline(false); }
    if (e.key === 'Enter') { const b = [...$('oList').querySelectorAll('.odi, a.odsec')].find(x => !x.hidden && !x.closest('[hidden]')); if (b) b.click(); }
  });
  $('oTab').onclick = () => openOutline(true);
  // a click anywhere outside the open drawer (on the slide, the toolbar, the arrows) closes it
  document.addEventListener('pointerdown', e => {
    const d = $('oDrawer');
    if (d.classList.contains('open') && !d.contains(e.target) && !e.target.closest('#oTab')) openOutline(false);
  }, true);
  $('oClose').onclick = () => openOutline(false);
  $('aPrev').onclick = () => prev(); $('aNext').onclick = () => next();
  // Fast taps with a finger: Safari merges two quick taps into one click (or a zoom), so each touch on a
  // previous/next button counts by itself. click() keeps the usual path (disabled buttons, open menus).
  document.querySelectorAll('#aPrev, #aNext, #sPill [data-p="prev"], #sPill [data-p="next"]').forEach(b => b.addEventListener('touchend', e => {
    const t = e.changedTouches[0], r = b.getBoundingClientRect();
    if (!e.cancelable) return;
    e.preventDefault();
    if (t.clientX >= r.left && t.clientX <= r.right && t.clientY >= r.top && t.clientY <= r.bottom) b.click();
  }, { passive: false }));
  // Show the edge arrows while the mouse moves; in fullscreen the toolbar slides down when the mouse reaches the top
  let liveT = null;
  document.addEventListener('mousemove', e => {
    if (!slides) return;
    if (!root.classList.contains('mouse-live')) root.classList.add('mouse-live');   // adding it again would count as a change of theme (GD.onTheme) and repaint everything
    clearTimeout(liveT); liveT = setTimeout(() => root.classList.remove('mouse-live'), 2200);
    // (not while the pointer is in the bar or one of its menus, which reach below it)
    if (slides) { const bar = document.querySelector('.lecbar'); if (bar.classList.contains('pin')) { if (e.clientY < 6) bar.classList.add('low'); else if (e.clientY > bar.offsetHeight + 50 && bar.classList.contains('low')) bar.classList.remove('low'); }   // .low: see html.fs-mac in index.html
      if (e.clientY < 30 && !PRES) bar.classList.add('peek'); else if (bar.classList.contains('peek') && !bar.classList.contains('pin') && e.clientY > bar.offsetHeight + 30 && !(e.target.closest && e.target.closest('.lecbar'))) { bar.classList.remove('peek'); syncPill(); } }
  });
  // A touch screen has no mouse to reach the top edge: a swipe down from the top of the slide shows the bar, and a tap
  // on the slide outside the bar hides it again. That is once it has been let go: full screen always starts with the bar
  // pinned, and it stays until the toolbar's button is pressed (instructor, Jan 1, 2027): no tap, pen stroke or next slide takes it away.
  let swipeY = null;
  document.addEventListener('touchstart', e => { swipeY = slides && !PRES && e.touches.length === 1 && e.touches[0].clientY < 60 ? e.touches[0].clientY : null; }, { passive: true });
  document.addEventListener('touchmove', e => {
    if (swipeY === null || Ink.tool) return;
    if (e.touches[0].clientY - swipeY > 40) { document.querySelector('.lecbar').classList.add('peek'); swipeY = null; syncPill(); }
  }, { passive: true });
  document.addEventListener('pointerdown', e => {
    if (!slides || e.pointerType === 'mouse' || !e.target.closest || e.target.closest('.lecbar, .spill, .menu')) return;
    const bar = document.querySelector('.lecbar');
    if (bar.classList.contains('peek') && !bar.classList.contains('pin')) { bar.classList.remove('peek'); syncPill(); }
  }, true);
  document.addEventListener('fullscreenchange', () => setFs(!!document.fullscreenElement));
  if (IOS) root.classList.add('ios');
  $('sOver').onclick = () => overview();
  // Full screen: the browser's real full screen when it allows it; otherwise (embedded viewers, some app panes)
  // the same edge-to-edge presentation inside the window. Esc or F leaves it.
  const setFs = on => {
    // the notes on the iPad lose or get back the bars above them: what is being read stays where it is
    const u = IOS && !slides && scrollY > 0 ? units[unitInView()] : null, y = u ? u.getBoundingClientRect().top : 0;
    const was = root.classList.contains('fs'), bar = document.querySelector('.lecbar'); root.classList.toggle('fs', on);
    if (on !== was) { bar.classList.remove('low'); ['peek', 'pin'].forEach(c => bar.classList.toggle(c, on && !PRES)); }   // the browser reports its own full screen once more: a bar let go meanwhile stays so
    if (IOS && !slides) setTopBars();
    if (u) window.scrollBy({ top: u.getBoundingClientRect().top - y, behavior: 'instant' });
    root.classList.toggle('fs-mac', on && !!document.fullscreenElement && /Mac/i.test(navigator.platform || navigator.userAgent)); if (slides) { sizeStage(); fitSlide(units[cur]); onSlide(units[cur]); } syncPill(); };
  $('sFull').onclick = () => {
    if (document.fullscreenElement) { document.exitFullscreen().catch(() => {}); return; }
    if (root.classList.contains('fs')) { setFs(false); return; }
    setFs(true);
    const p = root.requestFullscreen && !IOS ? root.requestFullscreen() : null;
    if (p && p.catch) p.catch(() => { /* not allowed here: keep the in-window version */ });
  };
  // iPad (instructor, Dec 2026: writing or pointing left full screen, in slides and in notes). In Safari's own full screen a
  // quick stroke downward leaves it, and a page cannot turn that off. So there both fill the window instead; the notes do it
  // by hiding the bars above them. It ends when a section is left, and on an iPhone in the notes, which have no button for it.
  function iosFs() {
    if (IOS && !slides && (view !== 'lecture' || PHONE)) root.classList.remove('fs');
  }
  let tx = null;
  $('chap').addEventListener('touchstart', e => { tx = (!slides || e.touches.length > 1 || Ink.tool || e.target.closest('input, button, canvas, textarea, select, .ed, .console, a')) ? null : e.touches[0].clientX; }, { passive: true });
  $('chap').addEventListener('touchend', e => { if (tx == null) return; const dx = e.changedTouches[0].clientX - tx; if (Math.abs(dx) > 60) (dx < 0 ? next : prev)(); tx = null; });


  /* ===== vote page ===== */
  function startVote(pid) {
    const box = $('voteBox');
    let ch;
    try { ch = new BroadcastChannel('course-poll'); } catch (e) { box.textContent = 'This browser cannot join the poll.'; return; }
    box.innerHTML = '<p>Connecting to the poll… Keep the lecture slides open in another window.</p>';
    let built = false;
    ch.onmessage = e => {
      const d = e.data || {};
      if (d.info !== pid || built) return;   // the question is asked twice: build the page once, so a vote already sent stays
      built = true;
      box.innerHTML = `<div class="pk">Class poll</div><h2 class="pq" style="font-size:1.3em">${d.q}</h2>` + d.opts.map((o, k) => `<button data-k="${k}">${String.fromCharCode(65 + k)}. ${esc(o)}</button>`).join('') + '<p class="pstatus" id="vStat" aria-live="polite"></p>';
      box.querySelectorAll('button').forEach(b => (b.onclick = () => { ch.postMessage({ poll: pid, k: +b.dataset.k }); box.querySelectorAll('button').forEach(x => (x.disabled = true)); b.classList.add('sent'); $('vStat').textContent = 'Vote recorded. Thank you!'; }));
      const mj = window.MathJax;   // the question and options carry TeX: typeset them once they are on the page
      if (mj && mj.startup && mj.startup.promise) mj.startup.promise.then(() => mj.typesetPromise([box])).catch(() => {});
    };
    ch.postMessage({ ask: pid });
    setTimeout(() => ch.postMessage({ ask: pid }), 800);
  }

  /* ===== classroom tools ===== */
  const blank = $('blank'), spot = $('spot'), timerEl = $('timer');
  function toggleBlank(white) { const on = blank.hidden || blank.classList.contains('white') !== !!white; blank.hidden = !on; blank.classList.toggle('white', !!white); }
  blank.onclick = () => (blank.hidden = true);
  function toggleSpot() { spot.hidden = !spot.hidden; }
  document.addEventListener('pointermove', e => {
    if (spot.hidden) return;
    const R = 130 * inkZoom, r = mate && $('chap').getBoundingClientRect();
    spot.style.setProperty('--x', e.clientX + 'px'); spot.style.setProperty('--y', e.clientY + 'px'); spot.style.setProperty('--r', R + 'px');
    if (r) post({ spot: [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.width, R / r.width] });
  });
  // The other of the two windows (presenter view) goes blank, or ends its spotlight, with this one
  const screenNow = () => (blank.hidden ? '' : blank.classList.contains('white') ? 'w' : 'b');
  let screenWas = '';
  new MutationObserver(() => { const b = screenNow(); if (b !== screenWas) { screenWas = b; share({ blank: b }); } }).observe(blank, { attributes: true, attributeFilter: ['hidden', 'class'] });
  new MutationObserver(() => { if (spot.hidden) share({ spot: null }); }).observe(spot, { attributes: true, attributeFilter: ['hidden'] });
  // The class timer (instructor, Dec 2026): any time, the total under the time left, and a place and size of the
  // reader's own. tBox is what the browser remembers: x and y as shares of the free room (so they fit any screen),
  // f the font size in px, c the last time typed as [minutes, seconds].
  const TIMEKEY = 'entc689-timer', TFONT = 28, TFMIN = 20;
  let tEnd = 0, tInt = 0, tDrag = null, tTap = -1e9, tBox = {};
  try { tBox = JSON.parse(localStorage.getItem(TIMEKEY)) || {}; } catch (e) { /* storage off */ }
  const keepTimer = () => { try { localStorage.setItem(TIMEKEY, JSON.stringify(tBox)); } catch (e) { /* storage off */ } };
  const mmss = s => Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
  function startTimer(min) {
    clearInterval(tInt);
    if (!hearing) share({ timer: min || 0 });
    if (!min) { timerEl.hidden = true; return; }
    const all = mmss(Math.round(min * 60)), left = $('tmLeft');
    tEnd = Date.now() + min * 60000; timerEl.hidden = false; timerEl.classList.remove('done');
    $('tmAll').textContent = 'Total ' + all;
    left.style.minWidth = Math.max(5, all.length) + 'ch';   // "Time!" and every time left are as wide as this, so the box keeps its size
    const tick = () => { const s = Math.max(0, Math.round((tEnd - Date.now()) / 1000)); left.textContent = s ? mmss(s) : 'Time!'; if (!s) { timerEl.classList.add('done'); clearInterval(tInt); } };
    tick(); tInt = setInterval(tick, 250);
    placeTimer(); if (document.fonts) document.fonts.ready.then(placeTimer);   // the digits' font may load only now
  }
  // Put the box at x, y in px, kept inside the window
  function moveTimer(x, y) {
    const r = timerEl.getBoundingClientRect(), share = (v, room) => (room > 0 ? Math.min(1, Math.max(0, v / room)) : 0);
    const W = root.clientWidth - r.width, H = innerHeight - r.height;
    tBox.x = share(x, W); tBox.y = share(y, H);
    Object.assign(timerEl.style, { right: 'auto', left: tBox.x * Math.max(0, W) + 'px', top: tBox.y * Math.max(0, H) + 'px' });
  }
  function placeTimer() {
    if (timerEl.hidden || tDrag) return;
    const st = timerEl.style, f = tBox.f || TFONT;
    st.fontSize = f + 'px';
    let r = timerEl.getBoundingClientRect();
    const k = Math.min(1, (root.clientWidth - 8) / r.width, (innerHeight - 8) / r.height);
    if (k < 1) { st.fontSize = f * k + 'px'; r = timerEl.getBoundingClientRect(); }   // a size kept on a larger screen
    if (tBox.x == null) { st.left = st.top = st.right = ''; return; }
    moveTimer(tBox.x * (root.clientWidth - r.width), tBox.y * (innerHeight - r.height));
  }
  window.addEventListener('resize', placeTimer);
  document.addEventListener('fullscreenchange', placeTimer);
  $('tmX').onclick = () => startTimer(0);
  timerEl.addEventListener('mousedown', e => e.preventDefault());   // no focus from the mouse: the arrow keys go on turning the slides
  timerEl.addEventListener('pointerdown', e => {
    if (e.button > 0 || tDrag || e.target.closest('button')) return;
    tDrag = { id: e.pointerId, c: e.target.dataset.c || '', x: e.clientX, y: e.clientY, r: timerEl.getBoundingClientRect(), f: parseFloat(getComputedStyle(timerEl).fontSize), moved: false };
    timerEl.setPointerCapture(e.pointerId); timerEl.classList.add('moving');
  });
  timerEl.addEventListener('pointermove', e => {
    const d = tDrag; if (!d || e.pointerId !== d.id) return;
    const dx = e.clientX - d.x, dy = e.clientY - d.y, r = d.r;
    if (!d.moved && Math.hypot(dx, dy) < 3) return;
    d.moved = true;
    if (!d.c) { moveTimer(r.left + dx, r.top + dy); return; }
    // a corner: the opposite one stays where it is, and the box grows by the part of the drag along its diagonal
    const top = d.c[0] === 'n', left = d.c[1] === 'w', gx = left ? -dx : dx, gy = top ? -dy : dy;
    const room = Math.min((left ? r.right : root.clientWidth - r.left) / r.width, (top ? r.bottom : innerHeight - r.top) / r.height);
    const k = Math.min(room, 1 + (gx * r.width + gy * r.height) / (r.width ** 2 + r.height ** 2));
    tBox.f = Math.max(TFMIN, d.f * k); timerEl.style.fontSize = tBox.f + 'px';
    const n = timerEl.getBoundingClientRect();
    moveTimer(left ? r.right - n.width : r.left, top ? r.bottom - n.height : r.top);
  });
  ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(t => timerEl.addEventListener(t, e => {
    if (!tDrag || e.pointerId !== tDrag.id) return;
    const tap = t === 'pointerup' && !tDrag.moved, twice = tap && e.timeStamp - tTap < 450;
    if (tDrag.moved) keepTimer();
    tDrag = null; timerEl.classList.remove('moving');
    tTap = tap && !twice ? e.timeStamp : -1e9;
    if (twice) { tBox = tBox.c ? { c: tBox.c } : {}; keepTimer(); placeTimer(); }   // two taps or clicks: the usual place and size; counted here, so a finger and a stylus need no dblclick from the browser
  }));
  timerEl.addEventListener('keydown', e => {   // reached with Tab: the arrows move it, + and - resize it
    if (e.target !== timerEl || e.metaKey || e.ctrlKey || e.altKey) return;
    const by = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key], r = timerEl.getBoundingClientRect();
    if (by) moveTimer(r.left + by[0] * 24, r.top + by[1] * 24);
    else if (/^[-+=_]$/.test(e.key)) { tBox.f = Math.max(TFMIN, parseFloat(getComputedStyle(timerEl).fontSize) * (/[+=]/.test(e.key) ? 1.15 : 1 / 1.15)); placeTimer(); }
    else return;
    e.preventDefault(); e.stopPropagation(); keepTimer();
  });
  // a time of one's own, in the Tools menu
  if (tBox.c) { $('tMin').value = tBox.c[0]; $('tSec').value = tBox.c[1]; }
  const ownTime = () => {
    const m = Math.min(999, Math.max(0, +$('tMin').value || 0)), s = Math.min(3599, Math.max(0, Math.round(+$('tSec').value || 0)));
    if (m * 60 + s < 1) { toast('Type the minutes or the seconds first'); $('tMin').focus(); return; }
    tBox.c = [m, s]; keepTimer(); closeMenus(); startTimer(m + s / 60);
  };
  $('tGo').onclick = ownTime;
  ['tMin', 'tSec'].forEach(id => $(id).addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); ownTime(); } }));
  document.querySelectorAll('[data-tool]').forEach(b => (b.onclick = () => {
    const t = b.dataset.tool; closeMenus();
    if (t === 'blank') toggleBlank(false); else if (t === 'white') toggleBlank(true); else if (t === 'spot') toggleSpot();
    else if (t === 'toff') startTimer(0); else startTimer(+t.slice(1));
  }));

  /* ===== menus ===== */
  function menu(btn, box) {
    btn.addEventListener('click', e => { e.stopPropagation(); const open = box.hidden; closeMenus(); box.hidden = !open; btn.setAttribute('aria-expanded', String(open));
      box.style.right = ''; const l = box.getBoundingClientRect().left; if (open && l < 8) box.style.right = l - 8 + 'px'; });   // a phone: not off the left edge
    box.addEventListener('click', e => e.stopPropagation());
  }
  function closeMenus() { [['sTools', 'toolsMenu'], ['psBtn', 'psMenu']].forEach(([b, m]) => { $(m).hidden = true; $(b).setAttribute('aria-expanded', 'false'); }); }
  menu($('sTools'), $('toolsMenu')); menu($('psBtn'), $('psMenu'));
  document.addEventListener('click', closeMenus);

  /* ===== print & save ===== */
  // made at the start, so that both pictures are loaded by the time the browser's own Print command needs them
  const slideLogos = document.createElement('div');
  slideLogos.className = 'slidelogos';
  slideLogos.innerHTML = '<img src="img/tamu-box.png" alt="Texas A&amp;M University" width="31" height="28"><img src="img/logo-icon.svg" alt="" width="28" height="28">';
  // the course logo in the color picked on "Make it yours"; set as soon as it changes, so it is loaded when it is needed
  const courseLogo = () => { const i = slideLogos.lastChild, src = window.Design.slideLogo(); if (i.getAttribute('src') !== src) i.src = src; };
  courseLogo(); G.onTheme(courseLogo);
  // Set the page up for printing (synchronously, so it also works from the browser's own Print command)
  // and return a function that puts it back.
  function preparePrint(kind) {
    root.classList.add('printing');
    root.classList.toggle('print-slides', kind === 'slides');
    root.classList.toggle('print-no-ink', !$('pInk').checked);
    root.classList.toggle('print-no-code', !$('pCode').checked);
    root.classList.toggle('print-solutions', $('pSol').checked);
    root.classList.toggle('print-no-exsol', !$('pExs').checked);
    const wasSlides = slides, wasTheme = root.dataset.theme;
    root.dataset.theme = 'light';   // paper is white, also when the page is dark
    if (kind === 'slides') { root.classList.add('slides'); slides = true; units.forEach(u => u.classList.add('cur')); }
    else { root.classList.remove('slides'); slides = false; }   // also for the ink: the notes print with the marks made in the notes
    document.querySelectorAll('.reveal-target').forEach(t => t.classList.add('was-' + (t.classList.contains('revealed') ? 'open' : 'closed'), 'revealed'));
    const pageStyle = document.createElement('style');
    // slides: a 16:9 page the size of one slide (960 x 540 CSS px) with no margin, so the slide fills it and the
    // browser prints no date or address lines over it
    // (iPad/iPhone use the printer's paper, upright unless the reader turns it, whatever @page says: there the slides
    // follow each other without forced page breaks, two on an upright Letter or A4 page and one on a landscape page)
    root.classList.toggle('print-flow', kind === 'slides' && IOS);
    root.classList.toggle('print-blocks', kind !== 'slides' && SAFARI);
    pageStyle.textContent = kind === 'slides' ? (IOS ? '@page { margin: 0; }' : '@page { size: 254mm 142.875mm; margin: 0; }') : '@page { margin: 16mm 0; }';
    document.head.appendChild(pageStyle);
    // notes: the page color and the paper lines of the design (the rest is in index.html, "printed notes have the page color")
    const sheet = window.Design.sheet(SAFARI, kind === 'slides'), sheetBg = document.createElement('div');
    if (kind === 'slides' && SAFARI && !IOS && window.Design.state.slides) pageStyle.textContent += ` #chap#chap#chap .unit { background-image: ${sheet.image}; background-size: ${sheet.size}; }`;
    if (kind !== 'slides') {
      sheetBg.className = 'print-bg'; document.body.prepend(sheetBg);
      root.classList.add('print-paper'); root.classList.toggle('print-full', 'CSSMarginRule' in window);   // browsers that can draw in the page margin
      [['c', sheet.color], ['i', sheet.image], ['s', sheet.size]].forEach(([k, v]) => root.style.setProperty('--pp-' + k, v));
    }
    // the PDF file is named after the page title
    const wasTitle = document.title;
    if (sec) document.title = `${sec.pid} ${sec.title} · ${kind === 'slides' ? 'Slides' : 'Notes'}`;
    units.forEach(u => { u.style.fontSize = ''; u.style.removeProperty('--fk'); u.style.removeProperty('--gb'); });
    // a code cell that was never run prints as code only
    const noOut = [...document.querySelectorAll('#chap .cell')].filter(c => { const r = c.querySelector('.result'); return r && ![...r.children].some(k => !k.hidden && !k.classList.contains('run-status')); });
    noOut.forEach(c => c.classList.add('print-noout'));
    // widgets that animate show their finished state on paper (each may offer beforePrint/afterPrint)
    const pw = [...instances.values()].filter(i => i && i.beforePrint);
    pw.forEach(i => { try { i.beforePrint(); } catch (e) { /* ignore */ } });
    // pen layers with no ink are left out of the print (some PDF printers paint an empty canvas white over the slide)
    units.forEach(u => { const c = u.querySelector(':scope > .ink-layer'); if (c) c.classList.toggle('print-empty', !Ink.count([u])); });
    // Notes with pen ink print in the layout they have on the screen (the same column width, the side column included), and the
    // browser scales that to the paper: in any other width the lines break elsewhere and the ink would miss its words.
    // Only a phone's narrow column is not kept.
    const inked = kind !== 'slides' && $('pInk').checked ? units.filter(u => Ink.count([u])) : [];
    if (inked.length) {
      root.classList.remove('printing');
      const sw = Math.max(...units.map(u => u.offsetWidth)), span = Ink.span(units), asIs = sw >= 600;
      root.classList.add('printing');
      if (asIs || span[0] < 0 || span[1] > 1) {
        const w = asIs ? sw : Math.floor(680 / Math.min(2, span[1] - span[0])), l = Math.ceil(-span[0] * w);
        root.style.setProperty('--print-w', w + 'px'); root.style.setProperty('--print-l', l + 'px');
        root.style.setProperty('--print-all', l + Math.ceil(span[1] * w) + 'px'); root.classList.add('print-margins');
        if (asIs) inked.forEach(u => u.classList.add('print-asis'));
        root.classList.toggle('print-side', w > 860);
      }
    }
    // Chrome and Edge: no page margin but a strip at the bottom, drawn here like the rest of the sheet, with the page number.
    // Annotated notes are scaled to the paper and the strip is not: there it has no lines, as they would not meet.
    if (root.classList.contains('print-full')) {
      pageStyle.textContent = `@page { margin: 0 0 52px; @bottom-center { width: 100%; content: ${JSON.stringify(document.title.replace(/[\\<]/g, ''))} "  ·  " counter(page) " / " counter(pages); font: 600 10.5px "Noto Sans", sans-serif; color: #535050; `
        + `background-color: ${sheet.color}; background-image: ${root.classList.contains('print-margins') ? 'none' : sheet.image}; background-size: ${sheet.size}; -webkit-print-color-adjust: exact; print-color-adjust: exact; } }`;
    }
    redrawIn($('chap')); Ink.redrawAll();
    // the ink itself prints as a transparent PNG picture of the canvas, so it never hides the slide under it
    const inkPics = [];
    units.forEach(u => {
      const c = u.querySelector(':scope > .ink-layer');
      if (!c || c.classList.contains('print-empty') || !c.width) return;
      const im = new Image(); im.className = 'ink-print'; im.alt = ''; im.src = c.toDataURL('image/png');
      im.style.cssText = `position:absolute;left:${c.style.left || 0};top:${c.style.top || 0};margin:0!important;grid-area:auto!important;max-width:none;width:${c.style.width};height:${c.style.height};pointer-events:none;z-index:5`;
      c.after(im); c.classList.add('print-hide'); inkPics.push([c, im]);
    });
    // the two corner logos, on every printed slide (on screen they are one background on the slide area); put in before
    // slides are copied below, so that the copies carry them too
    const logos = kind === 'slides' ? units.map(u => { const d = slideLogos.cloneNode(true); u.appendChild(d); return d; }) : [];
    // On screen a Practice slide shows one card at a time. Printed as slides, the whole question list would be
    // cut off at the bottom of one 16:9 page, so each question gets a page of its own (copies of the slide,
    // removed again afterward). A page grows instead of clipping when a question and its solution are long.
    const pzClones = [], pzOrig = [];
    if (kind === 'slides') units.forEach(u => {
      const lis = [...u.querySelectorAll('div.practice .pz-print .pz-plist > li')];
      if (lis.length < 2) return;
      const tpl = u.cloneNode(true);
      tpl.querySelectorAll('.ink-layer, .ink-print').forEach(e => e.remove());
      tpl.removeAttribute('data-id');
      const foot = u.querySelector(':scope > .slidefoot > span:last-child');
      pzOrig.push([u, lis, foot, foot ? foot.textContent : '']);
      if (foot) foot.textContent += ` · question 1 of ${lis.length}`;
      u.classList.add('pz-pslide');
      let at = u;
      lis.forEach((li, i) => {
        if (i === 0) return;
        li.classList.add('pz-phide');
        const c = tpl.cloneNode(true); c.classList.add('pz-pslide');
        c.querySelectorAll('div.practice .pz-print .pz-plist > li').forEach((x, j) => { if (j !== i) x.remove(); });
        const ol = c.querySelector('.pz-plist'); if (ol) ol.start = i + 1;
        const f = c.querySelector(':scope > .slidefoot > span:last-child'); if (f) f.textContent += ` · question ${i + 1} of ${lis.length}`;
        at.after(c); at = c; pzClones.push(c);
      });
    });
    if (kind === 'slides') printFitAll();
    // printed notes: code lines wider than the page are scaled down to its width (not below 60%) instead of cut off
    const wideCode = [];
    if (kind !== 'slides') document.querySelectorAll('#chap .ed, #chap pre.static-code').forEach(w => {
      if (!w.offsetParent || w.scrollWidth <= w.clientWidth + 2) return;
      const inn = w.matches('.ed') ? w.querySelector('.ed-in') : w.querySelector('code');
      if (!inn) return;
      inn.classList.add('pblk'); inn.style.zoom = Math.max(0.6, w.clientWidth / w.scrollWidth); wideCode.push(inn);
    });
    // and so are formulas wider than their line (labels inside figures are part of the drawing and stay as they are)
    const wideMath = [];
    if (kind !== 'slides') {
      const list = [];
      document.querySelectorAll('#chap mjx-container').forEach(m => {
        const v = m.querySelector('svg'), w = v && !m.closest('svg') ? v.getBoundingClientRect().width : 0;
        if (!w) return;
        let p = m.parentElement;
        while (/^(inline$|contents$)/.test(getComputedStyle(p).display)) p = p.parentElement;
        const s = getComputedStyle(p), room = p.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight);
        if (room > 0 && w > room + 1) list.push([m, p, Math.max(0.6, (room - 1) / w), parseFloat(getComputedStyle(m).fontSize), p.offsetHeight]);
      });
      list.forEach(([m, p, k, size, high]) => {
        wideMath.push([m, m.style.fontSize, p, p.style.minHeight]);
        m.style.fontSize = size * k + 'px';
        if (m.closest('.print-asis')) p.style.minHeight = high + 'px';   // under pen ink nothing may move
      });
    }
    const undoHeads = root.classList.contains('print-blocks') ? keepHeads() : null;
    return () => {
      if (undoHeads) undoHeads();
      wideCode.forEach(e => { e.style.zoom = ''; e.classList.remove('pblk'); });
      wideMath.reverse().forEach(([m, size, p, min]) => { m.style.fontSize = size; p.style.minHeight = min; });
      printUnsplit(); document.querySelectorAll('#chap .unit').forEach(u => { printUnfit(u); printUncells(u); });
      noOut.forEach(c => c.classList.remove('print-noout'));
      pw.forEach(i => { try { i.afterPrint && i.afterPrint(); } catch (e) { /* ignore */ } });
      pzClones.forEach(c => c.remove());
      pzOrig.forEach(([u, lis, foot, txt]) => { u.classList.remove('pz-pslide'); lis.forEach(li => li.classList.remove('pz-phide')); if (foot) foot.textContent = txt; });
      logos.forEach(d => d.remove());
      inkPics.forEach(([c, im]) => { im.remove(); c.classList.remove('print-hide'); });
      inked.forEach(u => u.classList.remove('print-asis'));
      sheetBg.remove(); ['c', 'i', 's'].forEach(k => root.style.removeProperty('--pp-' + k));
      root.classList.remove('printing', 'print-paper', 'print-full', 'print-margins','print-side', 'print-slides', 'print-flow', 'print-blocks', 'print-no-ink', 'print-no-code', 'print-solutions', 'print-no-exsol');
      document.querySelectorAll('.reveal-target').forEach(t => { if (t.classList.contains('was-closed')) t.classList.remove('revealed'); t.classList.remove('was-open', 'was-closed'); });
      pageStyle.remove(); document.title = wasTitle;
      if (wasTheme) root.dataset.theme = wasTheme; else delete root.dataset.theme;
      slides = wasSlides; root.classList.toggle('slides', slides);
      if (slides) show(cur, 'keep'); else units.forEach(u => u.classList.remove('cur'));
      requestAnimationFrame(() => { redrawIn($('chap')); Ink.redrawAll(); });
    };
  }
  // Printed notes in Safari, which ignores "no page break after a heading": each heading is made as tall as itself plus
  // what follows it (a whole figure or block, or the first lines of a text) and that room is taken back with a negative
  // margin. A heading that does not fit with what follows then moves to the next page, and nothing else moves.
  function keepHeads() {
    // (the section title starts page 1 and has a rule under it: leave it alone)
    const HEAD = 'h3.sub, .pyhead', shown = e => e.getClientRects().length && !e.matches('.ink-layer, .ink-print, .slidefoot, .speaker') && getComputedStyle(e).position !== 'absolute';
    const todo = [], moved = [];
    // annotated notes are laid out wider than the paper and shrunk to fit it, so a page then holds more
    const half = 500 * (root.classList.contains('print-margins') ? Math.max(1, (parseFloat(root.style.getPropertyValue('--print-all')) || 0) / 720) : 1);
    document.querySelectorAll('#chap .unit:not(.print-asis)').forEach(u => {
      const kids = [...u.children].filter(shown);
      // the screen's spacing: in a grid neighbors' margins add up, in plain blocks they would overlap and pen ink would drift
      const css = kids.map(k => getComputedStyle(k)), gaps = css.map((c, i) => (i && css[i - 1].float === 'none' ? parseFloat(css[i - 1].marginBottom) + parseFloat(c.marginTop) : null));
      kids.forEach((k, i) => { if (gaps[i] !== null) { moved.push([k, k.style.marginTop]); k.style.marginTop = gaps[i] + 'px'; } });
      kids.forEach(k => { if (k.matches('.bench')) k.classList.toggle('print-long', k.offsetHeight > 780); });   // may split between its parts
      kids.forEach((h, i) => {
        const next = kids.slice(i + 1).find(k => !k.matches(HEAD));
        if (!h.matches(HEAD) || !next) return;
        const r = next.getBoundingClientRect(), text = next.matches('p, ul, ol, details, div.practice');
        const need = Math.round(r.top + (text ? Math.min(r.height, 80) : r.height * 1.06) - h.getBoundingClientRect().bottom);   // a little to spare: on paper a figure can come out taller
        // more than half a page, or a widget taller than a page right after a line or two of text: start a new page
        const big = kids.slice(i + 1).some(k => k.matches('.print-long') && k.getBoundingClientRect().top - r.top < 200);
        if (need > half || big) { todo.push([h, 0]); return; }
        const gap = kids[i + 1].getBoundingClientRect().top - h.getBoundingClientRect().bottom;
        if (need > 0) todo.push([h, need, gap - parseFloat(getComputedStyle(kids[i + 1]).marginTop), parseFloat(getComputedStyle(h).paddingBottom)]);
      });
    });
    todo.forEach(([h, need, mb, pb]) => { if (!need) { h.style.breakBefore = 'page'; return; } h.classList.add('pkeep'); h.style.paddingBottom = pb + need + 'px'; h.style.marginBottom = mb - need + 'px'; });
    return () => {
      todo.forEach(([h]) => { h.classList.remove('pkeep'); h.style.paddingBottom = h.style.marginBottom = h.style.breakBefore = ''; });
      moved.forEach(([k, was]) => { k.style.marginTop = was; });
      document.querySelectorAll('.print-long').forEach(b => b.classList.remove('print-long'));
    };
  }
  // Printed slides: each slide must fit its 16:9 page. First the text shrinks a little (as on screen, down to 84%);
  // if the slide is still too tall (a big figure, a widget, a long code cell) its blocks are zoomed down together,
  // centered, down to 45%. Only a slide that still does not fit grows onto a second page (print-grow).
  // Slides with room to spare grow their cards and lists as on screen (fitSlide).
  const flowKids = u => [...u.children].filter(c => !c.matches('.slidefoot, .ink-layer, .ink-print, .speaker') && getComputedStyle(c).display !== 'none' && getComputedStyle(c).position !== 'absolute');
  function printUnfit(u) {
    u.classList.remove('print-grow');
    u.querySelectorAll(':scope > .pfz').forEach(c => { c.classList.remove('pfz'); c.style.zoom = ''; c.style.width = ''; c.style.maxWidth = ''; });
    u.style.fontSize = ''; u.style.removeProperty('--fk'); u.style.removeProperty('--gb');
    u.querySelectorAll(':scope > .ccards[style]').forEach(c => (c.style.minHeight = ''));
    u.querySelectorAll('.pclip').forEach(e => { e.style.height = ''; e.classList.remove('pclip'); });
    u.querySelectorAll('.pblk').forEach(e => { e.style.zoom = ''; e.style.marginTop = ''; e.classList.remove('pblk'); });
    if (u.dataset.pfoot !== undefined) { const f = u.querySelector(':scope > .slidefoot > span:last-child'); if (f) f.textContent = u.dataset.pfoot; delete u.dataset.pfoot; }
    delete u.dataset.pfit;
  }
  function printFit(u) { fitHeight(u); fitCodeWidth(u); }
  // code lines wider than their box are scaled down to its width (not below 60%) instead of cut off at the right
  function fitCodeWidth(u) {
    if (getComputedStyle(u).display === 'none') return;
    u.querySelectorAll('.ed, pre.static-code').forEach(w => {
      if (!w.offsetParent || w.classList.contains('pclip') || w.scrollWidth <= w.clientWidth + 2) return;
      const inn = w.matches('.ed') ? w.querySelector('.ed-in') : w.querySelector('code');
      if (!inn) return;
      inn.classList.add('pblk'); inn.style.zoom = Math.max(0.6, w.clientWidth / w.scrollWidth);
    });
  }
  function fitHeight(u) {
    printUnfit(u);
    if (getComputedStyle(u).display === 'none' || u.classList.contains('chopen')) return;
    if (!u.querySelector('.exercise')) fitSlide(u);       // grows a roomy slide; shrinks text down to 64%
    if (!over(u)) return;
    u.style.fontSize = ''; u.style.removeProperty('--fk');
    let pct = 100;
    while (over(u) && pct > 84) { pct -= 4; u.style.fontSize = pct + '%'; u.style.setProperty('--fk', 100 / pct); }
    if (!over(u)) return;
    const kids = flowKids(u).filter(c => !c.matches('h2, h3.sub, .pyhead'));     // titles keep their size and place
    kids.forEach(c => { c.style.width = c.getBoundingClientRect().width + 'px'; c.style.maxWidth = 'none'; c.classList.add('pfz'); });
    let z = 1;
    while (over(u) && z > 0.45) { z = Math.round((z - 0.03) * 100) / 100; kids.forEach(c => (c.style.zoom = z)); }
    u.dataset.pfit = pct + '/' + z;
    // long code would be too small to read: split it over several copies of the slide instead ("code part 1 of 2")
    if (z < 0.62 && (splitCode(u) || splitCells(u) || splitList(u))) return;
    if (over(u)) u.classList.add('print-grow');
  }
  // a slide with two or more code blocks that do not fit together: one copy of the slide per block ("listing 1 of 2"),
  // each then fitted (or split) on its own
  function splitCells(u) {
    const cells = flowKids(u).filter(c => c.matches('.cell, .exercise'));
    if (cells.length < 2) return false;
    printUnfit(u);
    const tpl = u.cloneNode(true);
    tpl.querySelectorAll('.ink-layer, .ink-print').forEach(e => e.remove()); tpl.removeAttribute('data-id');
    const idx = cells.map(c => [...u.children].indexOf(c));
    const foot = u.querySelector(':scope > .slidefoot > span:last-child'), base = foot ? foot.textContent : '';
    if (foot) { u.dataset.pcfoot = base; foot.textContent = base + ` · listing 1 of ${cells.length}`; }
    cells.forEach((c, i) => { if (i) c.classList.add('pcell-hide'); });
    const made = [u];
    let at = u;
    for (let k = 1; k < cells.length; k++) {
      const c = tpl.cloneNode(true); c.classList.add('pcode-clone');
      idx.forEach((j, i) => { if (i !== k) c.children[j].classList.add('pcell-hide'); });
      const f = c.querySelector(':scope > .slidefoot > span:last-child'); if (f) f.textContent = base + ` · listing ${k + 1} of ${cells.length}`;
      at.after(c); at = c; codeClones.push(c); made.push(c);
    }
    made.forEach(m => { printFit(m); if (!m.dataset.pfit) m.dataset.pfit = 'listing'; });
    return true;
  }
  // a long reference list: as many references per copy of the slide as fit ("references 1 of 2"), numbering carried on
  function splitList(u) {
    const ol = u.querySelector('ol.refs'), lis = ol ? [...ol.children] : [];
    if (lis.length < 2) return false;
    printUnfit(u);
    u.style.fontSize = '84%'; u.style.setProperty('--fk', 100 / 84);
    const groups = []; let cur = [];
    lis.forEach(li => li.classList.add('pli-hide'));
    lis.forEach(li => {
      li.classList.remove('pli-hide');
      if (over(u) && cur.length) { cur.forEach(x => x.classList.add('pli-hide')); groups.push(cur); cur = []; }
      cur.push(li);
    });
    groups.push(cur);
    lis.forEach(li => li.classList.remove('pli-hide'));
    if (groups.length < 2) { printUnfit(u); return false; }
    const tpl = u.cloneNode(true);
    tpl.querySelectorAll('.ink-layer, .ink-print').forEach(e => e.remove()); tpl.removeAttribute('data-id');
    const foot = u.querySelector(':scope > .slidefoot > span:last-child'), base = foot ? foot.textContent : '';
    if (foot) { u.dataset.pcfoot = base; foot.textContent = base + ` · references 1 of ${groups.length}`; }
    const first = groups.map(g => lis.indexOf(g[0]));
    lis.forEach((li, i) => { if (i >= first[1]) li.classList.add('pli-hide'); });
    let at = u;
    for (let k = 1; k < groups.length; k++) {
      const c = tpl.cloneNode(true); c.classList.add('pcode-clone');
      const col = c.querySelector('ol.refs'), end = k + 1 < groups.length ? first[k + 1] : lis.length;
      [...col.children].forEach((li, i) => { if (i < first[k] || i >= end) li.remove(); });
      col.start = first[k] + 1;
      const f = c.querySelector(':scope > .slidefoot > span:last-child'); if (f) f.textContent = base + ` · references ${k + 1} of ${groups.length}`;
      at.after(c); at = c; codeClones.push(c);
    }
    u.dataset.pfit = 'refs ' + groups.length;
    return true;
  }
  function printUncells(u) {
    u.querySelectorAll('.pli-hide').forEach(c => c.classList.remove('pli-hide'));
    u.querySelectorAll(':scope > .pcell-hide').forEach(c => c.classList.remove('pcell-hide'));
    if (u.dataset.pcfoot !== undefined) { const f = u.querySelector(':scope > .slidefoot > span:last-child'); if (f) f.textContent = u.dataset.pcfoot; delete u.dataset.pcfoot; }
  }
  const codeClones = [];
  function splitCode(u) {
    // the code box: a Python editor (line numbers in a gutter) or a read-only listing
    const all = [...u.querySelectorAll('.ed, pre.static-code')];
    const wins = all.filter(e => e.offsetParent && (e.matches('pre') || e.querySelector('.ed-gutter')));
    if (wins.length !== 1) return false;
    printUnfit(u);
    u.style.fontSize = '88%'; u.style.setProperty('--fk', 100 / 88);
    const win = wins[0], idx = all.indexOf(win), isEd = win.matches('.ed');
    const inner = w => isEd ? w.querySelector('.ed-in') : w.querySelector('code');
    const inn = inner(win);
    if (!inn) { printUnfit(u); return false; }
    inn.classList.add('pblk');
    const n = (isEd ? win.querySelector('.ed-gutter').textContent : inn.textContent).replace(/\n$/, '').split('\n').length;
    const lh = inn.getBoundingClientRect().height / n, extra = win.getBoundingClientRect().height - inn.getBoundingClientRect().height;
    // code wider than its box is scaled down to the box's width (not below 60%)
    const zw = Math.max(0.6, Math.min(1, win.clientWidth / Math.max(1, win.scrollWidth)));
    if (zw < 1) inn.style.zoom = zw;
    const lhz = lh * zw;
    win.classList.add('pclip');
    let L = n;
    const setL = k => (win.style.height = (k * lhz + extra) + 'px');
    setL(L);
    while (over(u) && L > 6) setL(--L);
    if (L >= n || over(u)) { printUnfit(u); return false; }
    const parts = Math.ceil(n / L); L = Math.ceil(n / parts); setL(L);
    const foot = u.querySelector(':scope > .slidefoot > span:last-child');
    const tpl = u.cloneNode(true);
    tpl.querySelectorAll('.ink-layer, .ink-print').forEach(e => e.remove()); tpl.removeAttribute('data-id');
    if (foot) { u.dataset.pfoot = foot.textContent; foot.textContent += ` · code part 1 of ${parts}`; }
    let at = u;
    for (let k = 1; k < parts; k++) {
      const c = tpl.cloneNode(true); c.classList.add('pcode-clone');
      const cw = c.querySelectorAll('.ed, pre.static-code')[idx];
      inner(cw).style.marginTop = (-k * L * lhz / zw) + 'px';
      cw.style.height = (Math.min(L, n - k * L) * lhz + extra) + 'px';
      const f = c.querySelector(':scope > .slidefoot > span:last-child'); if (f && foot) f.textContent = u.dataset.pfoot + ` · code part ${k + 1} of ${parts}`;
      at.after(c); at = c; codeClones.push(c);
    }
    u.dataset.pfit = 'split ' + parts;
    return true;
  }
  // (a second pass, after widgets have settled, leaves slides whose code was already split alone)
  // The pictures of the pen ink are left out while measuring: they are a little taller than the inside of a slide, so
  // an annotated slide would count as too tall and shrink away from its ink.
  function printFitAll() {
    root.classList.add('print-measure');
    document.querySelectorAll('#chap .unit:not(.pcode-clone)').forEach(u => { if (!/^split/.test(u.dataset.pfit || '') && u.dataset.pcfoot === undefined) printFit(u); });
    root.classList.remove('print-measure');
  }
  // Fit the slides, then draw the simulations at their new size. Some come out taller than they were measured, so a slide
  // that is too tall again is measured once more with them drawn.
  function printFitDrawn() {
    printFitAll(); redrawIn($('chap'));
    for (let n = 0; n < 2; n++) {
      const tall = [...document.querySelectorAll('#chap .unit:not(.pcode-clone):not(.print-grow)')].filter(u => u.offsetHeight && !/^split/.test(u.dataset.pfit || '') && u.dataset.pcfoot === undefined && over(u));
      if (!tall.length) break;
      tall.forEach(u => { printUnfit(u); redrawIn(u); });
      root.classList.add('print-measure'); tall.forEach(printFit); root.classList.remove('print-measure');
      tall.forEach(redrawIn);
    }
    Ink.redrawAll();
  }
  function printUnsplit() { codeClones.splice(0).forEach(c => c.remove()); }
  let printRestore = null, iosKind = '';
  // Photos load as the reader gets near them (loading="lazy"); a slide must be measured with its photo in place. They
  // start to load when the Print menu opens, and printing waits for them (not longer than 8 seconds).
  function loadPhotos() {
    const list = [...document.querySelectorAll('#chap img')];
    list.forEach(i => { if (i.loading === 'lazy') i.loading = 'eager'; });
    return Promise.race([new Promise(r => setTimeout(r, 8000)), Promise.all(list.filter(i => !i.complete).map(i => new Promise(r => { i.addEventListener('load', r, { once: true }); i.addEventListener('error', r, { once: true }); })))]);
  }
  $('psBtn').addEventListener('click', () => { loadPhotos(); });
  async function doPrint(kind) {
    closeMenus();
    // iPad and iPhone: print() returns at once, and beforeprint/afterprint come in a pair each time the dialog lays the
    // pages out (when it opens, and at every change of paper or orientation); they set the print layout up and put the
    // page back. Nothing is set up here: from the second print on Safari first asks whether to allow it, and the page
    // would stay in its print layout behind that question. What was asked for (iosKind) is kept until the next touch on
    // the page, so that a later layout does not fall back to the view on screen.
    if (IOS) {
      const was = document.title;
      iosKind = kind;
      if (sec) document.title = `${sec.pid} ${sec.title} · ${kind === 'slides' ? 'Slides' : 'Notes'}`;   // Safari takes the file name when print() is called
      try { window.print(); } catch (e) { /* blocked */ }
      setTimeout(() => document.addEventListener('pointerdown', () => { iosKind = ''; document.title = was; }, { once: true, capture: true }), 500);
      return;
    }
    await loadPhotos();
    printRestore = preparePrint(kind);
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    redrawIn($('chap')); Ink.redrawAll();
    await new Promise(r => setTimeout(r, 120));
    if (kind === 'slides') printFitDrawn();
    try { window.print(); } catch (e) { /* blocked */ }
    // on a computer print() waits for the dialog, so the page can be put back soon after
    setTimeout(() => { if (printRestore && root.classList.contains('printing')) { printRestore(); printRestore = null; } }, 1500);
  }
  // iPad and iPhone: the slides as a PDF file, one slide filling each landscape page as on a computer (js/slide-pdf.js).
  // Making it takes some seconds; Safari opens its share sheet only right after a tap, hence the second button.
  async function slidesPdf() {
    closeMenus();
    const box = document.createElement('div'), title = `${sec.pid} ${sec.title} · Slides`;
    box.className = 'pdfbox'; box.setAttribute('role', 'dialog'); box.setAttribute('aria-modal', 'true'); box.setAttribute('aria-label', 'Slides PDF');
    box.innerHTML = '<div class="pdfcard"><b>Making the slides PDF</b><p role="status">Getting the slides ready…</p><progress max="1" value="0"></progress><div class="btns2"><button type="button" class="btn primary" hidden>Save or share</button><button type="button" class="btn">Cancel</button></div></div>';
    document.body.appendChild(box);
    const [save, close] = box.querySelectorAll('button'), say = (h, p) => { if (h) box.querySelector('b').textContent = h; box.querySelector('p').textContent = p; };
    let stop = false, restore = null;
    close.onclick = () => { stop = true; box.remove(); };
    close.focus();
    const theme = root.dataset.theme, y = scrollY;
    let blob = null;
    try {
      if (!await loadScript('js/slide-pdf.js')) throw new Error('slide-pdf.js did not load');
      await new Promise(r => setTimeout(r, 60));
      await Promise.all([loadPhotos(), Promise.race([document.fonts.ready, new Promise(r => setTimeout(r, 8000))])]);
      if (stop) return;
      root.dataset.theme = 'light';   // paper is white
      restore = preparePrint('slides');
      await new Promise(r => setTimeout(r, 200));
      printFitDrawn();
      await new Promise(r => setTimeout(r, 120));
      const list = [...document.querySelectorAll('#chap .unit')].filter(u => u.offsetHeight);
      blob = await window.SlidePdf.make(list, { title, stopped: () => stop, progress: (i, n) => { box.querySelector('progress').value = i / n; say('', `Slide ${i} of ${n}`); } });
    } catch (e) { console.warn('Slides PDF:', e); }
    if (restore) restore();
    if (theme) root.dataset.theme = theme; else delete root.dataset.theme;
    window.scrollTo(0, y);
    if (stop) return;
    box.querySelector('progress').hidden = true; close.textContent = 'Close';
    if (!blob) {   // an older Safari, or no memory left: the print dialog, two slides to a page
      say('The PDF could not be made', 'You can print the slides instead, or save them from the print dialog: tap its share button, then Save to Files. Pick Landscape there for one slide per page.');
      save.textContent = 'Open the print dialog'; save.hidden = false; save.focus();
      save.onclick = () => { box.remove(); doPrint('slides'); };
      return;
    }
    const file = new File([blob], title.replace(/[\/\\:*?"<>|]+/g, ' ').replace(' · ', ' - ') + '.pdf', { type: 'application/pdf' });
    say('Your slides PDF is ready', `${(blob.size / 1e6).toFixed(1)} MB. Tap Save or share, then Save to Files, Print, Mail or another app.`);
    save.hidden = false; save.focus();
    save.onclick = async () => {
      if (navigator.canShare && navigator.canShare({ files: [file] })) {
        try { await navigator.share({ files: [file] }); } catch (e) { /* closed without choosing */ }
        return;
      }
      const a = document.createElement('a'); a.href = URL.createObjectURL(file); a.download = file.name; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    };
  }
  // The browser's own Print (Cmd/Ctrl+P, File > Print): print what is on screen, the slides one per landscape page
  // or the notes as a handout, with the same settings as the Print / Save menu.
  window.addEventListener('beforeprint', () => { if (!printRestore && view === 'lecture' && units.length) printRestore = preparePrint(iosKind || (slides ? 'slides' : 'notes')); });
  window.addEventListener('afterprint', () => { if (printRestore) { const r = printRestore; printRestore = null; r(); } });
  $('pNotes').onclick = () => doPrint('notes');
  if (IOS && $('psIos')) { $('psIos').hidden = false; $('psPdf').hidden = true; $('pSlides').textContent = 'Slides PDF, one per page'; }
  // Share: the system share sheet (Messages, Mail, AirDrop, other apps) with a link to this section; where there is
  // none (most desktop browsers), the link is copied.
  function toast(msg, ms) {
    let t = document.querySelector('.toast');
    if (!t) { t = document.createElement('div'); t.className = 'toast'; t.setAttribute('role', 'status'); document.body.appendChild(t); }
    t.textContent = msg; t.hidden = false;
    // above the pen toolbar when that is at the bottom, however many rows it has; beside it when it is at a side and in the way
    const p = $('sPill').getBoundingClientRect(), wide = p.width > p.height;
    t.style.bottom = wide && p.top > innerHeight / 2 ? `max(${Math.ceil(innerHeight - p.top + 10)}px, 80px)` : '';
    t.style.left = t.style.maxWidth = '';
    const r = t.getBoundingClientRect();
    if (!wide && r.left < p.right && r.right > p.left && r.top < p.bottom && r.bottom > p.top) {
      const [a, b] = p.left < innerWidth / 2 ? [p.right + 10, innerWidth - 12] : [12, p.left - 10];
      t.style.left = (a + b) / 2 + 'px'; t.style.maxWidth = b - a + 'px';
    }
    clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), ms || 1800);
  }
  // The link opens the slide being shown, or the subsection being read; at the start of a section it is the section's own address.
  async function shareLink() {
    const u = view === 'lecture' && units[slides ? cur : unitInView()];
    const at = u && u.dataset.id && !u.matches('.section-head, .chopen, .wb') ? '/' + u.dataset.id : '';
    const url = (view === 'lecture' && sec ? location.href.replace(/#.*$/, '') + secHash(sec, slides) + at : location.href).replace(/^http:\/\/localhost:\d+\//, 'https://sabit-ekin.github.io/ml-to-genai/');
    const title = sec ? `${sec.pid} ${sec.title}${at ? ' · ' + u.dataset.title : ''} · ML to Gen AI` : document.title;
    if (navigator.share) { try { await navigator.share({ title, url }); } catch (e) { /* closed */ } return; }
    try { await navigator.clipboard.writeText(url); toast('Link copied'); } catch (e) { toast('Copy failed: ' + url); }
  }
  $('shareBtn') && ($('shareBtn').onclick = shareLink);
  $('pSlides').onclick = () => (IOS ? slidesPdf() : doPrint('slides'));

  // Build a Jupyter notebook from the section source.
  const fileStem = s => `ch${pad(s.ch.n)}-${pad(s.m)}-${s.slug}`;
  async function notebook() {
    const s = sec; if (!s || !s.ready) return;
    const d = new DOMParser().parseFromString(await fetchSection(s), 'text/html');
    const md = t => ({ cell_type: 'markdown', metadata: {}, source: t.split(/(?<=\n)/) });
    const code = t => ({ cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: t.replace(/\s+$/, '').split(/(?<=\n)/) });
    const tex = el => el.textContent.replace(/\\class\{[^}]*\}\{([^}]*)\}/g, '$1').replace(/\\\(|\\\)/g, '$').replace(/\s+\n/g, '\n').replace(/[ \t]+/g, ' ').trim();
    const cells = [md(`# ${s.pid} ${s.title}\n\n${COURSE.short} · Chapter ${s.ch.n}: ${s.ch.title}. Run the first cell once to create \`course.py\` (data and helpers used in the notes).`), code('%%writefile course.py\n' + await coursePy())];
    d.querySelectorAll('.unit').forEach(u => {
      const h = u.querySelector(':scope > h2, :scope > h3.sub');
      const parts = [];
      if (h && h.tagName === 'H3') parts.push('## ' + h.textContent.trim());
      u.querySelectorAll(':scope > p, :scope > .eq, :scope > ul, :scope > ol, :scope > .box, :scope > .goals').forEach(el => {
        if (el.matches('ul, ol')) parts.push([...el.querySelectorAll('li')].map(li => '- ' + tex(li)).join('\n'));
        else parts.push(tex(el));
      });
      if (parts.filter(Boolean).length) cells.push(md(parts.filter(Boolean).join('\n\n')));
      u.querySelectorAll('.cell script[type="text/x-python"]').forEach(x => cells.push(code(x.textContent.replace(/^\n/, ''))));
      u.querySelectorAll('.exercise').forEach(ex => {
        cells.push(md('### ' + (ex.dataset.title || 'Exercise') + '\n\n' + tex(ex.querySelector('.ex-q') || ex)));
        const st = ex.querySelector('script.starter'); if (st) cells.push(code(st.textContent.replace(/^\n/, '')));
      });
    });
    const nb = { cells, metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } }, nbformat: 4, nbformat_minor: 5 };
    CourseSave(fileStem(s) + '.ipynb', JSON.stringify(nb, null, 1), 'application/x-ipynb+json');
  }
  function pyScript() {
    const s = sec; if (!s) return;
    const parts = [`# ${s.pid} ${s.title}\n# Code from the course notes "${COURSE.short}", Chapter ${s.ch.n}: ${s.ch.title}.\n# Needs course.py in the same folder (download it from the Print / Save menu).\n`];
    units.forEach(u => {
      [...u.querySelectorAll('.cell[data-default]')].forEach(c => { const inst = instances.get(c); parts.push(`\n# %% ${u.dataset.title}\n` + (inst && inst.code ? inst.code.code : c.dataset.default)); });
    });
    CourseSave(fileStem(s) + '.py', parts.join('\n'), 'text/x-python');
  }
  $('dNb').onclick = () => { closeMenus(); notebook(); };
  $('dPy').onclick = () => { closeMenus(); pyScript(); };
  $('dCourse').onclick = async () => { closeMenus(); CourseSave('course.py', await coursePy(), 'text/x-python'); };

  /* ===== tooltips: symbols and glossary terms ===== */
  const tip = $('tip');
  function tipText(el) {
    const s = el.closest && el.closest('[class*="sym-"]');
    if (s && s.closest('#chap')) { const k = (s.getAttribute('class') || '').match(/sym-([\w]+)/); if (k && meta.symbols && meta.symbols[k[1]]) return meta.symbols[k[1]]; }
    const d = el.closest && el.closest('dfn');
    if (d) { const t = d.textContent.trim(), g = meta.glossary || {}; const key = Object.keys(g).find(k => k.toLowerCase() === t.toLowerCase()) || Object.keys(g).find(k => t.toLowerCase().startsWith(k.toLowerCase())); if (key) return key + ': ' + g[key]; }
    return null;
  }
  function showTip(el, x, y) {
    const t = tipText(el);
    if (!t || Ink.tool) { tip.hidden = true; return; }
    tip.textContent = t; tip.hidden = false;
    const r = tip.getBoundingClientRect();
    tip.style.left = Math.max(8, Math.min(innerWidth - r.width - 8, x + 12)) + 'px';
    tip.style.top = (y + 18 + r.height > innerHeight ? y - r.height - 12 : y + 18) + 'px';
  }
  // With the keyboard: Tab stops at every term, and at every displayed formula whose symbols have an explanation
  // (one stop for the whole formula, which lists them all). Escape closes the box.
  const symTexts = q => [...new Set([...q.querySelectorAll('[class*="sym-"]')].map(tipText).filter(Boolean))];
  function keyTips(scope) {
    scope.querySelectorAll('dfn').forEach(d => { if (!d.hasAttribute('tabindex') && !d.closest('a, button, svg') && tipText(d)) d.tabIndex = 0; });
    scope.querySelectorAll('.eq').forEach(q => { if (!q.hasAttribute('tabindex') && symTexts(q).length) { q.tabIndex = 0; q.setAttribute('role', 'group'); q.setAttribute('aria-label', 'Formula with explained symbols'); } });
  }
  $('chap').addEventListener('focusin', e => {
    const el = e.target; if (!el.matches('dfn, .eq') || !el.matches(':focus-visible')) return;
    const t = el.matches('dfn') ? tipText(el) : symTexts(el).join('\n'); if (!t) return;
    tip.textContent = t; tip.hidden = false; el.setAttribute('aria-describedby', 'tip');
    const b = el.getBoundingClientRect(), r = tip.getBoundingClientRect();
    tip.style.left = Math.max(8, Math.min(innerWidth - r.width - 8, b.left)) + 'px';
    tip.style.top = (b.bottom + 8 + r.height > innerHeight - 70 ? b.top - r.height - 8 : b.bottom + 8) + 'px';
    tipFor = el;
  });
  let tipFor = null;
  $('chap').addEventListener('focusout', () => { if (tipFor) { tipFor.removeAttribute('aria-describedby'); tipFor = null; tip.hidden = true; } });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && !tip.hidden) { tip.hidden = true; e.stopPropagation(); } }, true);
  $('chap').addEventListener('mouseover', e => showTip(e.target, e.clientX, e.clientY));
  $('chap').addEventListener('mousemove', e => { if (!tip.hidden) showTip(e.target, e.clientX, e.clientY); });
  $('chap').addEventListener('mouseout', () => (tip.hidden = true));
  $('chap').addEventListener('click', e => { if (tipText(e.target)) showTip(e.target, e.clientX, e.clientY); });
  window.addEventListener('scroll', () => { if (!tipFor) tip.hidden = true; else { const b = tipFor.getBoundingClientRect(), r = tip.getBoundingClientRect(); tip.style.top = (b.bottom + 8 + r.height > innerHeight - 70 ? b.top - r.height - 8 : b.bottom + 8) + 'px'; } }, { passive: true });   // Tab may scroll the page to the term: its box goes with it

  /* ===== site-wide index of sections (search, glossary, references, simulations) ===== */
  let siteIndex = null;
  function buildIndex() {
    if (siteIndex) return siteIndex;
    siteIndex = (async () => {
      const out = { units: [], glossary: [], refs: [], sims: [] };
      await Promise.all(READY.map(async s => {
        try {
          const html = await fetchSection(s), m = parseMeta(html);
          const d = new DOMParser().parseFromString(html, 'text/html');
          d.querySelectorAll('.unit').forEach((u, k) => {
            u.querySelectorAll('[data-widget]').forEach(w => { if (!/^(predict|poll|logos)$/.test(w.dataset.widget)) out.sims.push({ sec: s, kind: Object.keys(HIDES).find(h => HIDES[h].is(u)), id: u.dataset.id, title: w.dataset.title || u.dataset.title || 'Interactive' }); });
            u.querySelectorAll('.speaker, script').forEach(x => x.remove());
            u.querySelectorAll('p, li, div, td, th, tr, h3, h4, b, br, text, tspan, figcaption, a, dt, dd').forEach(x => x.after(' '));   // boxes and labels that stand apart on the page stay apart in the text (a space before a comma goes again below)
            out.units.push({ sec: s, k, kind: Object.keys(HIDES).find(h => HIDES[h].is(u)), id: u.dataset.id, title: u.dataset.title || '', raw: u.textContent.replace(/ ([.,;:!?)])/g, '$1') });
          });
          Object.entries(m.glossary || {}).forEach(([t, def]) => out.glossary.push({ sec: s, t, d: def }));
          (m.references || []).forEach(r => out.refs.push({ sec: s, text: r.text, url: r.url }));
        } catch (e) { /* skip a section that fails to load */ }
      }));
      const ord = (a, b) => a.sec.ch.n - b.sec.ch.n || a.sec.m - b.sec.m;
      out.units.sort((a, b) => ord(a, b) || a.k - b.k); out.sims.sort(ord); out.refs.sort(ord);
      out.glossary = mergeTerms(out.glossary.sort(ord));
      return out;
    })();
    return siteIndex;
  }
  // Each term once, however many sections define it: { t, defs: [{ d, secs }] } in section order. Sections with the same wording share
  // one definition. Capitals, hyphens and a plural s do not make a new term ("logits" joins "logit").
  const flatTerm = t => t.toLowerCase().replace(/[-‐‑–\s]+/g, ' ').trim();
  function mergeTerms(list) {
    const keys = new Set(list.map(g => flatTerm(g.t))), terms = new Map();
    list.forEach(g => {
      let key = flatTerm(g.t); const own = key;
      if (key.endsWith('s') && keys.has(key.slice(0, -1))) key = key.slice(0, -1);
      if (!terms.has(key)) terms.set(key, { t: g.t, own: own === key, defs: [] });
      const x = terms.get(key), same = x.defs.find(d => d.d === g.d);
      if (!x.own && own === key) { x.t = g.t; x.own = true; }   // the singular names the term
      if (same) same.secs.push(g.sec); else x.defs.push({ d: g.d, secs: [g.sec] });
    });
    return [...terms.values()];
  }
  const termSecs = g => g.defs.flatMap(d => d.secs), termText = g => g.defs.map(d => d.d).join(' ');
  function jumpTo(s, unitId) {
    location.hash = secHash(s) + (unitId ? '/' + unitId : '');   // the router opens the unit, as for a link in a comment
  }

  /* ===== search ===== */
  // The ranking is in js/search.js, loaded with the first search. It looks through the subsections (k: their place), the glossary (k -1) and the labs (k -2).
  let sel = 0, results = [], searchIx = null;
  const searchIndex = () => (searchIx = searchIx || (async () => {
    const [idx] = await Promise.all([buildIndex(), loadScript('js/search.js'), loadPlayCatalog()]);
    const S = window.SiteSearch; if (!S) { searchIx = null; return null; }
    const secWords = s => s.title + ' ' + (s.short || '');
    return S.prepare(idx.units.map(u => ({ r: u, k: u.k, title: u.title, text: S.plain(u.raw), sec: secWords(u.sec), kind: u.kind, weight: u.k === 0 ? 1.15 : 1, where: u.sec.pid + ' ' + u.sec.title }))
      .concat(idx.glossary.map(g => { const secs = termSecs(g); return { r: { sec: secs[0], title: g.t }, k: -1, title: g.t, text: S.plain(termText(g)), weight: 0.8, where: 'Glossary · Section' + (secs.length > 1 ? 's ' : ' ') + secs.map(s => s.pid).join(', ') }; }))
      .concat((window.PG_CATALOG || []).filter(c => c.ready).map(c => ({ r: c, k: -2, title: c.title, text: `${c.tagline} ${c.methods.join(', ')}. ${c.blurb} ${c.home ? '' : 'Interactive lab in the Playgrounds.'}`, weight: 0.9, where: c.home ? 'On the home page' : 'Lab in the Playgrounds' }))));
  })());
  let searchTok = 0;
  const markSel = i => {
    sel = i; const as = [...$('searchRes').querySelectorAll('a')];
    as.forEach((a, k) => { a.classList.toggle('sel', k === i); a.setAttribute('aria-selected', String(k === i)); });
    if (as[i]) { $('searchIn').setAttribute('aria-activedescendant', as[i].id); as[i].scrollIntoView({ block: 'nearest' }); } else $('searchIn').removeAttribute('aria-activedescendant');
  };
  async function runSearch(q) {
    const box = $('searchRes'), tok = ++searchTok; q = q.trim();
    const say = t => { $('searchSay').textContent = t; };
    if (!q) { box.innerHTML = '<div class="search-empty">Type to search the notes' + (shown.py ? ', code' : '') + ', glossary terms and labs.</div>'; results = []; markSel(-1); say(''); return; }
    const ix = await searchIndex(); if (tok !== searchTok) return;   // the reader typed on
    if (!ix) { box.innerHTML = '<div class="search-empty">The search could not be loaded. Check your connection.</div>'; return; }
    const S = window.SiteSearch, found = S.find(ix, q, 80);
    results = found.hits.filter(d => !d.kind || shown[d.kind]).slice(0, 25);
    // all words at once, on the plain text: one after another they would also match inside the <mark> tags of the word before
    const mark = x => x.split(/([\p{L}\p{N}]+)/u).map((w, k) => (k % 2 && S.isHit(found.stems, w) ? `<mark>${esc(w)}</mark>` : esc(w))).join('');
    box.innerHTML = results.length ? results.map((r, i) =>
      `<a href="${r.k === -2 ? '#play-' + esc(r.r.slug) : r.k === -1 ? '#glossary' : secHash(r.r.sec) + '/' + esc(r.r.id)}" id="sr-${i}" role="option" tabindex="-1" data-i="${i}"><b>${mark(r.title)}</b><small>${esc(r.where)} · ${mark(S.snippet(found.stems, r.text))}</small></a>`).join('')
      : '<div class="search-empty">Nothing found. Try one word, such as “bias” or “attention”.</div>';
    box.scrollTop = 0; markSel(results.length ? 0 : -1);
    say(results.length ? `${results.length} result${results.length === 1 ? '' : 's'}` : 'Nothing found');
    box.querySelectorAll('a').forEach(a => (a.onclick = e => { if (e.metaKey || e.ctrlKey || e.shiftKey) return; e.preventDefault(); go(results[+a.dataset.i]); }));
  }
  function go(d) {
    if (!d) return;
    const r = d.r;
    closeSearch();
    if (d.k === -2) { location.hash = '#play-' + r.slug; return; }
    if (d.k === -1) { $('glossFind').value = r.title; if (view === 'glossary') renderGlossary(); else location.hash = '#glossary'; return; }   // opens on that term
    jumpTo(r.sec, r.id);
  }
  let searchFrom = null;   // what had the focus before the search box opened
  function openSearch() { if ($('search').hidden) searchFrom = document.activeElement; $('search').hidden = false; $('searchIn').value = ''; runSearch(''); $('searchIn').focus(); searchIndex(); }   // focus at once: iPhones open the keyboard only during the tap itself
  function closeSearch() {
    $('search').hidden = true;
    if (searchFrom && searchFrom.isConnected && searchFrom !== document.body) searchFrom.focus({ preventScroll: true });
    else $('searchIn').blur();     // opened with / from the page itself: the hidden box must not keep the keys
    searchFrom = null;
  }
  // while the search box is open its keys stay in it: Escape closes it from anywhere inside, and Space on a result does not turn the slide behind it
  // Tab stays in the box, where the arrows choose a result, so the page behind never gets the focus (Escape leaves)
  $('search').addEventListener('keydown', e => { e.stopPropagation(); if (e.key === 'Escape') { e.preventDefault(); closeSearch(); } else if (e.key === 'Tab') { e.preventDefault(); $('searchIn').focus(); } });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('search').hidden && !$('search').contains(e.target)) { e.preventDefault(); e.stopPropagation(); closeSearch(); } }, true);
  $('searchBtn').onclick = openSearch;
  $('search').addEventListener('click', e => { if (e.target === $('search')) closeSearch(); });
  $('searchIn').addEventListener('input', e => runSearch(e.target.value));
  $('searchIn').addEventListener('keydown', e => {
    const as = [...$('searchRes').querySelectorAll('a')];
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); if (as.length) markSel(Math.max(0, Math.min(as.length - 1, sel + (e.key === 'ArrowDown' ? 1 : -1)))); }
    else if (e.key === 'Enter') { e.preventDefault(); go(results[sel]); }
  });

  /* ===== glossary, references, simulation index ===== */
  // Icons page: the course icon library from js/icons-data.js, with a name filter
  async function renderIcons() {
    if (!window.COURSE_ICONS) await loadScript('js/icons-data.js');
    const I = window.COURSE_ICONS; if (!I) { $('iclBody').innerHTML = '<p class="icl-none">The icons could not be loaded.</p>'; return; }
    const ico = (body, ink, soft, kind) => `<span class="icl ${kind}" style="--pc:${ink};--ps:${soft}"><svg viewBox="0 0 24 24" aria-hidden="true">${body}</svg></span>`;
    const pal = c => [`var(--p-${c})`, `var(--p-${c}-soft)`];
    const draw = q => {
      q = (q || '').trim().toLowerCase();
      const hit = label => !q || label.toLowerCase().includes(q);
      let n = 0;
      let html = I.groups.map(([title, color, items]) => {
        const shown = items.filter(it => hit(it[1])); n += shown.length; if (!shown.length) return '';
        return `<section class="icl-grp" style="--pc:var(--p-${color})"><h2>${esc(title)}<small>${shown.length} icons</small></h2><div class="icl-grid">`
          + shown.map(([, label, body, , c2]) => `<div class="icl-tile">${ico(body, ...pal(c2 || color), 'tile')}<b>${esc(label)}</b></div>`).join('') + '</div></section>';
      }).join('');
      const acts = I.activities.filter(a => hit(a[1])); n += acts.length;
      if (acts.length) html += `<section class="icl-grp" style="--pc:var(--maroon-ink)"><h2>Course activities<small>outline icons in each block's own color, beside the block's label</small></h2><div class="icl-grid">`
        + acts.map(([, label, [ink, soft], body]) => `<div class="icl-tile">${ico(body, ink, soft, 'line')}<b>${esc(label)}</b></div>`).join('') + '</div></section>';
      if (!q) {
        const find = k => { for (const [, color, items] of I.groups) for (const it of items) if (it[0] === k) return [it, it[4] || color]; return null; };
        html += `<section class="icl-grp" style="--pc:var(--p-slate)"><h2>Inside colored cards<small>the same drawings as outlines, so a card does not get a box inside a box</small></h2><div class="icl-cards">`
          + [['sup', 'Learn from examples with answers.'], ['unsup', 'Find structure without answers.'], ['rl', 'Learn from rewards by acting.'], ['neuron', 'Weighted sum, then an activation.'], ['llm', 'Predicts the next token.'], ['priv', 'Keep personal data out of prompts.']]
            .map(([k, t]) => { const r = find(k); if (!r) return ''; const [it, c] = r, [ink, soft] = pal(c); return `<div class="icl-card" style="--pc:${ink};--ps:${soft}">${ico(it[2], ink, soft, 'line')}<div><b>${esc(it[1])}</b><span>${esc(t)}</span></div></div>`; }).join('')
          + '</div></section>';
      }
      $('iclBody').innerHTML = html || '<p class="icl-none">No icon matches that name.</p>';
      $('iclCount').textContent = q ? `${n} found` : `${n} icons`;
    };
    const box = $('iclFind'); box.oninput = () => draw(box.value); draw(box.value);
  }
  async function renderGlossary() {
    const idx = await buildIndex();
    const rows = idx.glossary.slice().sort((a, b) => a.t.localeCompare(b.t));
    // The search looks at terms and definitions; terms that match come first, those that start with the words before the rest.
    // Hyphens and spaces count the same, and one or two letters match only the start of a word ("ai" is not in "chain").
    const flat = t => t.toLowerCase().replace(/[-‐‑–]/g, ' ');
    const box = $('glossFind');
    const draw = () => {
      const words = flat(box.value).split(/\s+/).filter(Boolean), q = words.join(' ');
      const res = words.map(w => (w.length < 3 && /^\w/.test(w) ? '\\b' : '') + w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
      const tests = res.map(r => new RegExp(r, 'u')), any = words.length ? new RegExp('(' + res.slice().sort((a, b) => b.length - a.length).join('|') + ')', 'giu') : null;
      const mark = t => (any ? t.split(any).map((p, i) => (i % 2 ? `<mark>${esc(p)}</mark>` : esc(p))).join('') : esc(t));
      const rank = r => { const t = flat(r.t); return t === q ? 0 : t.startsWith(q) ? 1 : tests.every(x => x.test(t)) ? 2 : tests.every(x => x.test(t + ' ' + flat(termText(r)))) ? 3 : 9; };
      const link = s => `<a href="${secHash(s)}" title="${esc(s.pid + ' ' + s.title)}">${esc(s.pid)}</a>`;
      const shown = words.length ? rows.map(r => [rank(r), r]).filter(x => x[0] < 9).sort((a, b) => a[0] - b[0]).map(x => x[1]) : rows;
      $('glossList').innerHTML = shown.map(r => `<div><b>${mark(r.t)}</b><ul>${r.defs.map(d => `<li><span>${mark(d.d)}</span><i>${d.secs.map(link).join(' ')}</i></li>`).join('')}</ul></div>`).join('')
        || `<p>${rows.length ? 'No term matches. Try a shorter word, or press Search at the top to look through the notes.' : 'No terms yet.'}</p>`;
      const n = x => x.toLocaleString('en-US');
      $('glossCount').textContent = words.length ? `${n(shown.length)} of ${n(rows.length)} terms` : `${n(rows.length)} terms`;
    };
    box.oninput = () => { draw(); if ($('glossList').getBoundingClientRect().top < 0) window.scrollTo(0, 0); };
    draw();
  }
  const byChapter = (items, row) => CHAPTERS.filter(c => c.n).map(c => {
    const mine = items.filter(x => x.sec.ch === c);
    return mine.length ? `<h2>Chapter ${c.n} · ${esc(c.title)}</h2>` + row(mine) : '';
  }).join('');
  async function renderReferences() {
    const idx = await buildIndex();
    $('refList').innerHTML = byChapter(idx.refs, mine => {
      const seen = new Set();
      return '<ol class="refs">' + mine.filter(r => !seen.has(r.text) && seen.add(r.text)).map(r => `<li>${esc(r.text)}${r.url && /^https:\/\//.test(r.url) ? ` <a href="${esc(r.url)}" target="_blank" rel="noopener">link</a>` : ''} <a class="where" href="${secHash(r.sec)}">${esc(r.sec.pid)}</a></li>`).join('') + '</ol>';
    }) || '<p class="sub">No references yet.</p>';
  }
  // Part review (#review-N): practice questions drawn from every ready section of part N, mixed across sections
  // (interleaved practice; instructor, Dec 2026: option 1C on top of 1A). "New set" draws again. Nothing is stored but ticks.
  async function renderReview(n) {
    const part = PLAN.parts[n - 1], box = $('revBody');
    if (!part) { box.innerHTML = '<p class="sub">There is no such part.</p>'; return; }
    $('revTitle').textContent = 'Mixed review · ' + part.title;
    Feedback.attachPage(document.querySelector('#v-review .page'), { id: 'page:review-' + n, title: 'Mixed review · ' + part.title });
    const secs = part.chapters.map(k => chByN(k)).filter(Boolean).flatMap(c => c.readySecs || []);
    if (!secs.length) { box.innerHTML = '<p class="sub">The sections of this part are not open yet. Its mixed review opens with the first one. Until then, try the review of another part: its link is in the Contents panel of any section.</p>'; return; }
    box.innerHTML = '<p class="sub">Collecting questions…</p>';
    const pool = [];
    await Promise.all(secs.map(s => fetchSection(s).then(html => {
      const t = document.createElement('template'); t.innerHTML = html;
      t.content.querySelectorAll('.practice > .pq').forEach((q, k) => { const it = Practice.parse(q); it.src = `${s.pid} ${s.short || s.title}`; it.sec = s; it.key = `review-${n}:${s.slug || s.pid}:${k}`; pool.push(it); });
    }).catch(() => {})));
    if (location.hash !== '#review-' + n) return;   // another part, or another page, was opened meanwhile
    if (!pool.length) { box.innerHTML = `<p class="sub">No section in this part has practice questions yet.</p>`; return; }
    pool.sort((a, b) => a.sec.ch.n - b.sec.ch.n || a.sec.m - b.sec.m || a.key.localeCompare(b.key, 'en', { numeric: true }));   // files arrive in any order; the same seed must draw the same set
    // What to draw from: the chapters ticked and, if wanted, only sections read. The choice and the set are kept, so a reload shows the same questions.
    const chs = [...new Set(pool.map(it => it.sec.ch.n))], RK = 'entc689-review-' + n;
    let st = {}; try { st = JSON.parse(localStorage.getItem(RK) || '{}') || {}; } catch (e) { /* storage off */ }
    st = { chs: (st.chs || chs).filter(c => chs.includes(c)), read: !!st.read, seed: st.seed || Date.now() % 1e6 };
    if (!st.chs.length) st.chs = chs.slice();
    const keep = () => { try { localStorage.setItem(RK, JSON.stringify(st)); } catch (e) { /* storage off */ } };
    box.innerHTML = `<fieldset class="rv-pick"${chs.length < 2 && !progOn ? ' hidden' : ''}><legend>Draw questions from</legend>${chs.length < 2 ? '' : chs.map(c => `<label><input type="checkbox" data-ch="${c}"${st.chs.includes(c) ? ' checked' : ''}> ${c} ${esc(chByN(c).title)}</label>`).join('')}${progOn ? `<label class="rv-read"><input type="checkbox" data-read${st.read ? ' checked' : ''}> Only sections I have read</label>` : ''}</fieldset>
      <p class="sub"><span id="revSay" aria-live="polite"></span> <button type="button" class="btn" id="revNew">New set</button></p><div class="practice rv-stack"></div>`;
    const stack = box.querySelector('.rv-stack');
    const draw = () => {
      const from = pool.filter(it => st.chs.includes(it.sec.ch.n) && (!st.read || !progOn || Progress.has('read', it.sec.pid)) && !(Practice.pyHidden() && Practice.isCode(it)));
      const nSec = new Set(from.map(it => it.src)).size, pick = Practice.shuffle(from, st.seed).slice(0, 10);
      keep();
      stack.hidden = !pick.length; $('revNew').hidden = !pick.length;
      $('revSay').textContent = pick.length ? `${pick.length} question${pick.length === 1 ? '' : 's'} drawn at random from ${from.length} in ${nSec} section${nSec === 1 ? '' : 's'}. Each card says where it comes from.`
        : st.chs.length ? 'You have not read a section in these chapters yet. Read one to its end, or untick “Only sections I have read”.' : 'Tick at least one chapter.';
      if (!pick.length) return;
      Practice.build(stack, pick, { title: 'Mixed review · ' + part.title, key: 'review-' + n, onFinish: () => Progress.mark('review', String(n)) });
      Practice.typeset(stack);
    };
    box.querySelectorAll('[data-ch]').forEach(c => (c.onchange = () => { st.chs = [...box.querySelectorAll('[data-ch]:checked')].map(x => +x.dataset.ch); draw(); }));
    const rd = box.querySelector('[data-read]'); if (rd) rd.onchange = () => { st.read = rd.checked; draw(); };
    $('revNew').onclick = () => { st.seed = Date.now() % 1e6; draw(); };
    draw();
  }

  // Resources page: links for learning more, from js/resources-data.js (loaded on first visit), grouped by topic,
  // with a word filter and type chips. A group's "sec" (a section slug) becomes a "Chapter N" link at run time.
  async function renderResources() {
    const box = $('resBody');
    if (box.dataset.built) return;
    if (!window.COURSE_RESOURCES) await loadScript('js/resources-data.js');
    const R = window.COURSE_RESOURCES;
    if (!R) { box.innerHTML = '<p class="sub">The resources could not be loaded.</p>'; return; }
    const T = R.types, pal = c => `--pc:var(--p-${c});--ps:var(--p-${c}-soft)`;
    const secBySlug = slug => { for (const c of CHAPTERS) for (const s of c.sections || []) if (s.slug === slug) return s; return null; };
    const counts = {};
    R.groups.forEach(g => g.items.forEach(it => { if (Array.isArray(it)) counts[it[0]] = (counts[it[0]] || 0) + 1; }));
    const total = Object.values(counts).reduce((a, b) => a + b, 0);
    const words = t => t.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]+/g, ' ');   // filter words match word starts
    const hay = it => ' ' + words([T[it[0]] ? T[it[0]][0] : '', it[1], it[2], it[4]].join(' '));
    const item = (it, logos) => {
      const [type, title, by, url, note, logo] = it, t = T[type] || [type, 'slate'];
      const attrs = `href="${esc(url)}" target="_blank" rel="noopener" data-type="${esc(type)}" data-hay="${esc(hay(it))}"`;
      if (logos) return `<a ${attrs} data-logo="${esc(logo)}"><b>${esc(title)}</b><span>${esc(note)}</span></a>`;
      return `<a class="rs-item" ${attrs}><span class="rs-type" style="${pal(t[1])}">${esc(t[0])}</span><b>${esc(title)}</b>${by ? `<span class="rs-by">${esc(by)}</span>` : ''}<span class="rs-note">${esc(note)}</span></a>`;
    };
    const blocks = g => {   // a subheading starts a new block; each block is one list or logo grid
      const out = []; let cur = { h: '', items: [] };
      g.items.forEach(it => { if (typeof it === 'string') { if (cur.items.length) out.push(cur); cur = { h: it, items: [] }; } else cur.items.push(it); });
      if (cur.items.length) out.push(cur);
      return out.map(b => `<div class="rs-blk">${b.h ? `<h3 class="rs-sub">${esc(b.h)}</h3>` : ''}<div class="${g.logos ? 'logo-grid' : 'rs-list'}">${b.items.map(it => item(it, g.logos)).join('')}</div></div>`).join('');
    };
    const chLink = g => {
      const s = g.sec && secBySlug(g.sec); if (!s) return '';
      return `<a class="rs-ch" href="${s.ready ? secHash(s) : '#lecture-' + s.ch.n}">Chapter ${s.ch.n} · ${esc(s.ch.title)}</a>`;
    };
    box.innerHTML = `<div class="rs-bar">
        <input type="search" id="resFind" placeholder="Filter by word, e.g. attention or LoRA" aria-label="Filter resources by word" autocomplete="off">
        <div class="rs-chips" role="group" aria-label="Show only one type"><button type="button" class="rs-chip" aria-pressed="true" data-t="">All <small>${total}</small></button>${Object.keys(T).filter(k => counts[k]).map(k => `<button type="button" class="rs-chip" aria-pressed="false" data-t="${k}" style="${pal(T[k][1])}">${esc(T[k][0])} <small>${counts[k]}</small></button>`).join('')}</div>
        <span class="rs-count" id="resCount" aria-live="polite"></span>
      </div>
      <nav class="rs-toc" aria-label="Topics">${R.groups.map(g => `<button type="button" data-go="rs-${g.id}" style="${pal(g.color)}">${esc(g.title)}</button>`).join('')}</nav>
      ${R.groups.map(g => `<section class="rs-grp" id="rs-${g.id}" style="${pal(g.color)}"><div class="rs-head"><h2>${esc(g.title)}</h2>${chLink(g)}</div><p class="rs-blurb">${esc(g.blurb)}</p>${blocks(g)}</section>`).join('')}
      <p class="rs-none" id="resNone" hidden>Nothing matches that filter.</p>`;
    box.querySelectorAll('.logo-grid').forEach(el => window.Widgets && window.Widgets.logos && window.Widgets.logos(el));
    let type = '';
    const apply = () => {
      const q = words($('resFind').value).split(' ').filter(Boolean);
      let n = 0;
      box.querySelectorAll('.rs-grp').forEach(g => {
        let gn = 0;
        g.querySelectorAll('.rs-blk').forEach(b => {
          let bn = 0;
          b.querySelectorAll('a[data-type]').forEach(a => { const ok = (!type || a.dataset.type === type) && q.every(w => a.dataset.hay.includes(' ' + w)); a.hidden = !ok; if (ok) bn++; });
          b.hidden = !bn; gn += bn;
        });
        g.hidden = !gn; n += gn;
        const tb = box.querySelector(`.rs-toc [data-go="${g.id}"]`); if (tb) tb.hidden = !gn;
      });
      $('resCount').textContent = n === total ? '' : `${n} of ${total} shown`;
      $('resNone').hidden = n > 0;
    };
    $('resFind').oninput = apply;
    box.querySelectorAll('.rs-chip').forEach(b => b.onclick = () => {
      type = b.dataset.t;
      box.querySelectorAll('.rs-chip').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      apply();
    });
    box.querySelectorAll('.rs-toc [data-go]').forEach(b => b.onclick = () => { const t = $(b.dataset.go); if (t) t.scrollIntoView({ behavior: glide(t), block: 'start' }); });
    box.dataset.built = '1';
    apply();
  }
  /* ===== how to cite (instructor, Dec 2026: make it easy to find) =====
     One wording for the whole course and for each section, as text and as BibTeX. The year is the one of the published
     version. Any [data-cite="text|bib"] button copies it; data-pid names the section, none = the whole course. */
  const CITE_URL = 'https://sabit-ekin.github.io/ml-to-genai/', CITE_COURSE = 'From Classical Machine Learning to Modern (Generative) AI';
  const citeYear = (/^20\d\d/.exec(window.SITE_VERSION || '') || [new Date().getFullYear()])[0];
  function cite(s) {
    const url = CITE_URL + (s ? secHash(s) : ''), tail = `interactive course notes, Texas A&M University, ${citeYear}. ${url} (CC BY 4.0).`;
    const tex = t => t.replace(/[&%$#_]/g, '\\$&').replace(/[A-Z][\w-]*[A-Z]\w*/g, '{$&}').replace(/\bAI\b(?!\})/g, '{AI}');
    return {
      text: `Sabit Ekin, ${s ? `“${s.title},” Section ${s.pid} in ` : ''}${CITE_COURSE}, ${tail}`,
      html: `Sabit Ekin, ${s ? `“${esc(s.title)},” Section ${esc(s.pid)} in ` : ''}<i>${esc(CITE_COURSE)}</i>, ${esc(tail)}`,
      bib: `@misc{ekin${citeYear}${s ? 'section' + s.pid.replace('.', '-') : 'mltogenai'},\n  author = {Ekin, Sabit},\n  title = {${tex(s ? s.title : CITE_COURSE)}},\n  howpublished = {${s ? `Section ${s.pid} in ${tex(CITE_COURSE)}, interactive` : 'Interactive'} course notes, Texas A\\&M University},\n  year = {${citeYear}},\n  url = {${url}},\n  note = {CC BY 4.0}\n}`
    };
  }
  const citeBox = s => `<p class="cite-box">${cite(s).html}</p><div class="btns cite-btns"><button class="btn primary" type="button" data-cite="text"${s ? ` data-pid="${esc(s.pid)}"` : ''}>Copy citation</button><button class="btn" type="button" data-cite="bib"${s ? ` data-pid="${esc(s.pid)}"` : ''}>Copy BibTeX</button></div>`;
  async function copyCite(s, kind) {
    const c = cite(s);
    try { await navigator.clipboard.writeText(c[kind]); toast(kind === 'bib' ? 'BibTeX copied' : 'Citation copied. Thank you for giving credit.', 2600); }
    catch (e) { toast('Copying is blocked here. ' + c.text, 12000); }
  }
  document.addEventListener('click', e => {
    const b = e.target.closest && e.target.closest('[data-cite]');
    if (b) copyCite(READY.find(s => s.pid === b.dataset.pid) || null, b.dataset.cite);
  });

  // License page: image credits come from img/CREDITS.md (one source), a markdown table rendered here.
  async function renderCredits() {
    $('citeHere').innerHTML = citeBox(null);
    const box = $('creditList');
    if (box.dataset.done) return;
    try {
      const md = await fetchText('img/CREDITS.md');
      const rows = md.split('\n').filter(l => /^\|/.test(l) && !/^\|\s*-/.test(l)).map(l => l.replace(/^\||\|\s*$/g, '').split('|').map(c => c.trim()));
      // web addresses become links: brackets inside an address are kept when they are balanced, punctuation after it is not part of it
      const cell = c => c.split(/(https:\/\/(?:[^\s,;()]|\([^\s,;()]*\))+)/).map((t, i) => {
        if (i % 2 === 0) return esc(t);
        const u = t.replace(/[.:!?'"]+$/, '');
        return `<a href="${esc(u)}" target="_blank" rel="noopener">${esc(u.replace(/^https:\/\//, ''))}</a>${esc(t.slice(u.length))}`;
      }).join('');
      const [head, ...body] = rows;
      box.innerHTML = '<p>Each image is also credited in its caption. Images from other sources are used under their own licenses, listed here; they can be replaced by a redrawn figure if a rights holder asks.</p>'
        + '<div class="tw"><table class="credits"><thead><tr>' + head.map(h => `<th>${esc(h)}</th>`).join('') + '</tr></thead><tbody>'
        + body.map(r => '<tr>' + r.map(c => `<td>${cell(c)}</td>`).join('') + '</tr>').join('') + '</tbody></table></div>';
      box.dataset.done = '1';
    } catch (e) { box.innerHTML = '<p class="sub">The credits list could not be loaded.</p>'; }
  }

  /* ===== playgrounds: the gallery (#playgrounds) and one lab per page (#play-slug?settings) ===== */
  // js/play/catalog.js lists the labs; a lab is js/play/pgmath.js + core.js (shared) + <slug>-algo.js + <slug>.js
  const loadPlayCatalog = () => loadScript('js/play/catalog.js');
  let pgTopic = 'all', pgQuery = '';
  async function renderPlaygrounds() {
    await loadPlayCatalog();
    // the labs by category (PG_TOPICS); a lab that is in no category shows at the end, so it cannot get lost
    const CAT = window.PG_CATALOG || [], TOP = window.PG_TOPICS || [], bySlug = Object.fromEntries(CAT.map(c => [c.slug, c])), placed = new Set(TOP.flatMap(t => t[3]));
    const used = TOP.concat([['more', 'More labs', '', CAT.filter(c => !placed.has(c.slug) && !c.home).map(c => c.slug)]]).map(([k, name, line, slugs]) => ({ k, name, line, labs: slugs.map(s => bySlug[s]).filter(Boolean) })).filter(g => g.labs.length);
    const fb = $('pgFilter');
    if (!fb.dataset.built) {
      fb.dataset.built = '1';
      fb.innerHTML = `<button type="button" data-t="all">All</button>${used.map(g => `<button type="button" data-t="${esc(g.k)}">${esc(g.name)}</button>`).join('')}<input type="search" id="pgSearch" placeholder="Find a method, e.g. Adam or DBSCAN" aria-label="Find a playground by method">`;
      fb.querySelectorAll('button').forEach(b => (b.onclick = () => { pgTopic = b.dataset.t; paint(); }));
      $('pgSearch').oninput = e => { pgQuery = e.target.value.trim().toLowerCase(); paint(); };
    }
    function paint() {
      fb.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.t === pgTopic));
      const card = c => {
        const ms = c.methods.slice(0, 6).map(x => `<span>${esc(x)}</span>`).join('') + (c.methods.length > 6 ? `<span>+${c.methods.length - 6} more</span>` : '');
        const inner = `<div class="pg-th">${c.thumb || ''}</div><div class="pg-cb"><h3>${esc(c.title)}</h3><p>${esc(c.tagline || c.blurb)}</p><div class="pg-ms">${ms}</div><span class="pg-go">${c.ready ? 'Open the lab →' : 'Coming soon'}</span></div>`;
        return c.ready ? `<a class="pg-card" href="#play-${esc(c.slug)}">${inner}</a>` : `<div class="pg-card soon" aria-disabled="true">${inner}</div>`;
      };
      const hit = (c, g) => !pgQuery || (g.name + ' ' + c.title + ' ' + c.blurb + ' ' + c.methods.join(' ')).toLowerCase().includes(pgQuery);
      $('pgGrid').innerHTML = used.filter(g => pgTopic === 'all' || g.k === pgTopic).map(g => {
        const labs = g.labs.filter(c => hit(c, g)); if (!labs.length) return '';
        return `<section class="pg-sec" aria-labelledby="pgt-${esc(g.k)}"><div class="pg-sh"><h2 id="pgt-${esc(g.k)}">${esc(g.name)}</h2>${g.line ? `<p>${esc(g.line)}</p>` : ''}</div><div class="pg-grid">${labs.map(card).join('')}</div></section>`;
      }).join('') || '<p class="pg-empty">No playground matches. Try another word.</p>';
    }
    paint();
  }
  let playInst = null, playSlug = null, playQuery = '', playToken = 0, playSaveT = 0;
  const baseTitle = document.title;
  let playMount = null, playTut = null;   // playMount: the copy of the lab on screen { el, inst, state }; playTut: the tutorial under it (js/play/tutorial.js)
  function closePlay() {
    if (playInst) { try { playInst.destroy && playInst.destroy(); } catch (e) { console.error(e); } }
    if (playTut) { playTut.destroy(); playTut = null; }
    playMount = null;
    playInst = null; playSlug = null; playToken++;
    if (document.title !== baseTitle && /Playgrounds/.test(document.title)) document.title = baseTitle;
    const mnt = $('pgMount'); if (mnt) mnt.innerHTML = '';
  }
  // "Further reading" right after "Things to try" (js/play/further-reading.js), before any later heading of the lab's text
  function addReading(slug, about) {
    const list = (window.PG_READING || {})[slug]; if (!list || !list.length) return;
    const KIND = { web: ['Web', 'teal'], book: ['Book', 'purple'], paper: ['Paper', 'blue'], docs: ['Guide', 'gold'] };
    const hs = [...about.querySelectorAll('h2')], at = hs.findIndex(h => h.textContent.trim() === 'Things to try'), before = at < 0 ? null : hs[at + 1] || null;
    const h = document.createElement('h2'), p = document.createElement('p'), ul = document.createElement('ul');
    h.textContent = 'Further reading'; p.textContent = 'To go deeper, if you like. The easier ones come first, and none of them is needed for the lab.'; ul.className = 'pg-read';
    ul.innerHTML = list.map(([k, title, who, url, why]) => `<li style="--c:var(--p-${KIND[k][1]})"><span class="k">${KIND[k][0]}</span><div><b>${url ? `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(title)}</a>` : esc(title)}</b><span class="w">${esc(who)}</span><span class="y">${esc(why)}</span></div></li>`).join('');
    [h, p, ul].forEach(n => about.insertBefore(n, before));
  }
  // every heading and its text → one folded block, once there is a tutorial above them
  function foldAbout(about) {
    [...about.querySelectorAll('h2')].forEach(h => { const d = document.createElement('details'), s = document.createElement('summary'); s.textContent = h.textContent; h.before(d); let n = h.nextSibling; h.remove(); d.append(s); while (n && n.nodeName !== 'H2') { const x = n.nextSibling; d.append(n); n = x; } });
  }
  async function renderPlay(slug, query) {
    if (playSlug === slug && playInst && query === playQuery) return;   // a lab writes its own settings into the address without coming here; a pasted link does
    closePlay(); playQuery = query;
    const tok = playToken;
    await loadPlayCatalog();
    const c = (window.PG_CATALOG || []).find(x => x.slug === slug);
    if (!c || !c.ready) { location.hash = '#playgrounds'; return; }   // a coming-soon lab has no page yet
    playSlug = slug;
    document.title = `${c.title}${c.home ? '' : ' · Playgrounds'} · ML to Gen AI`;
    { const up = $('pgCrumb').parentNode.querySelector('a'); up.textContent = c.home ? 'Home' : 'Playgrounds'; up.setAttribute('href', c.home ? '#home' : '#playgrounds'); }   // home: reached from the home page, not from the gallery
    $('pgCrumb').textContent = c.title; $('pgTitle').textContent = c.title;
    Feedback.attachPage(document.querySelector('#v-play .pg-hacts'), { id: 'pg:' + slug, title: c.title + ' · Playgrounds' }, 'append');
    const notes = (c.notes || []).map(pid => READY.find(s => s.pid === pid)).filter(Boolean);
    // one line above the lab, so that Play is on the first screen; the whole text opens with More. The links to the notes and the topics stand under the lab
    $('pgBlurb').innerHTML = `${esc(c.tagline || c.blurb)}${c.tagline ? ' <button type="button" class="pg-more" aria-expanded="false" aria-controls="pgFull">More</button>' : ''}${notes.length ? `<span class="pg-inl">In the notes: ${notes.map(s => `<a href="${secHash(s)}" title="${esc(s.title)}">${esc(s.pid)}</a>`).join(', ')}</span>` : ''}`;
    const full = $('pgFull') || document.createElement('p'), more = $('pgBlurb').querySelector('.pg-more');
    full.id = 'pgFull'; full.className = 'sub pg-full'; full.hidden = true; full.textContent = c.blurb; $('pgBlurb').after(full);
    if (more) more.onclick = () => { full.hidden = !full.hidden; more.setAttribute('aria-expanded', String(!full.hidden)); more.textContent = full.hidden ? 'More' : 'Less'; };
    $('pgChips').innerHTML = (notes.length ? `<div class="pg-nl"><b>In the notes</b>${notes.map(s => `<a href="${secHash(s)}" title="${esc(s.title)}">${esc(s.pid)} ${esc(s.short || s.title)}</a>`).join('')}</div>` : '')
      + ((c.next || []).length ? `<div class="pg-next"><b>Related labs</b><ul>${c.next.map(([to, why]) => { const x = window.PG_CATALOG.find(l => l.slug === to.split('?')[0]); return x && x.ready ? `<li><a href="#play-${esc(to)}">${esc(x.title)}</a>${esc(why)}</li>` : ''; }).join('')}</ul></div>` : '')   // what each adds: catalog.js
      + `<div><b>Topics</b>${c.methods.map(m => `<span>${esc(m)}</span>`).join('')}</div>`;
    $('pgAbout').innerHTML = '';
    const mnt = $('pgMount'), keys = $('pgKeys') || document.createElement('p');
    keys.id = 'pgKeys'; keys.className = 'pg-keys'; keys.hidden = true; mnt.after(keys, $('pgChips'));   // PG.keys fills the line when a lab answers to the arrow keys
    // a full-page lab has no blue "Interactive" frame (instructor, Dec 2026): the page is the lab, so it fits the window
    mnt.innerHTML = `<div class="pg-mount"><div class="pg-body" role="region" aria-label="Playground · ${esc(c.title)}"><p class="pg-note" style="padding:1em">Loading the lab…</p></div></div>`;
    // scripts: other files a lab builds on, such as a section's widget file whose math it reuses (pinn: js/widgets-ch09b.js)
    for (const f of [...(c.scripts || []), 'js/play/further-reading.js', 'js/play/pgmath.js', 'js/play/core.js', ...(c.uses || []).flatMap(u => [`js/play/${u}-algo.js`, `js/play/${u}.js`]), ...(c.algos || []).map(a => `js/play/${a}-algo.js`), `js/play/${slug}-algo.js`, `js/play/${slug}.js`]) await loadScript(f);   // uses: shared extras such as 'data' (Your data); algos: another lab's algorithms (vaegan: generative)
    if (tok !== playToken) return;   // left the page while loading
    const body = mnt.querySelector('.pg-body');
    if (!window.PG || !PG.has(slug)) { body.innerHTML = '<div class="soon-note">This playground could not load.</div>'; return; }
    const params = Object.fromEntries(new URLSearchParams(query));
    const apiFor = (params, m) => ({
      slug, params,
      save(obj) {
        m.state = obj; if (playMount !== m) return;   // a copy that is hidden or gone (a late download) must not touch the page
        if (playTut) playTut.state(obj);
        // coalesced: browsers limit how often the address may change (Safari ~100 per 30 s), and sliders call this on every input
        const q = new URLSearchParams(Object.entries(obj).filter(([, v]) => v !== undefined && v !== null && v !== '').map(([k, v]) => [k, String(v)])).toString();
        clearTimeout(playSaveT);
        playSaveT = setTimeout(() => { if (tok === playToken && playMount === m && location.hash.startsWith(`#play-${slug}`)) history.replaceState(null, '', `#play-${slug}${q ? '?' + q : ''}`); }, 250);
      },
      about(html) { $('pgAbout').innerHTML = html; addReading(slug, $('pgAbout')); if ($('pgAbout').classList.contains('tu-after')) foldAbout($('pgAbout')); /* the tutorial was here first (gpt loads its weights) */ const mj = window.MathJax; if (mj && mj.startup && mj.startup.promise) mj.startup.promise.then(() => mj.typesetPromise([$('pgAbout')])).catch(() => {}); },
      // share(label, tip): rename the Copy link button when the link leaves something out (a typed prompt stays local)
      share(label, tip) { const b = $('pgShare'); if (!b || tok !== playToken) return; b.dataset.label = label || ''; b.textContent = label || 'Copy link'; b.title = tip || ''; }
    });
    const own = (playMount = { el: mnt.querySelector('.pg-mount'), inst: null, state: null }), api = apiFor(params, own);
    api.share(null);
    body.innerHTML = '';
    try { own.inst = PG.mount(slug, body, api) || {}; playInst = { destroy: () => unmountPlay(own) }; } catch (e) { console.error(e); body.innerHTML = '<div class="soon-note">This playground failed to start.</div>'; return; }
    if (!c.tutorial) return;
    for (const f of ['js/play/tutorial.js', `js/play/${slug}-tutorial.js`]) await loadScript(f);   // after the lab, so the lab is never kept waiting
    if (tok === playToken && window.PG_TUT && PG_TUT[slug]) startTutorial(slug, apiFor, own);
  }
  // The tutorial between the lab and its "How to use" text. Its buttons open an example: a second copy of the lab, mounted
  // with the example's settings (the link parameters every lab already reads) while the reader's own lab waits, hidden and
  // untouched, for "Back to my lab". A lab needs no code of its own for this.
  function unmountPlay(m) {
    try { m.inst && m.inst.destroy && m.inst.destroy(); } catch (e) { console.error(e); }
    m.el.querySelectorAll('.pg-body').forEach(b => (b._pgOff || []).forEach(f => f()));
  }
  function startTutorial(slug, apiFor, own) {
    const mnt = $('pgMount'), about = $('pgAbout');
    let t = 0, demo = null, inst = null;
    const endDemo = () => { clearTimeout(t); if (demo) { unmountPlay(demo); demo.el.remove(); demo = null; } };
    const back = () => {
      if (!demo) return;
      endDemo(); own.el.hidden = false; playMount = own;
      if (own.state) apiFor({}, own).save(own.state);   // the address shows the reader's settings again
      inst.closeGuide(); toLab();
    };
    const open = (settings, o) => {
      mnt.style.minHeight = mnt.offsetHeight + 'px';   // the page keeps its height while the example is built
      endDemo(); own.el.hidden = true;
      const el = document.createElement('div'); el.className = 'pg-mount';
      el.innerHTML = `<div class="tu-demo"><button type="button" class="btn primary">← Back to my lab</button><span><b>Example from the tutorial.</b> Your own lab is kept as you left it.</span></div><div class="pg-body" role="region" aria-label="Example from the tutorial"></div>`;
      mnt.append(el); el.querySelector('.tu-demo button').onclick = back;
      const m = (demo = playMount = { el, inst: null, state: null });
      try { m.inst = PG.mount(slug, el.querySelector('.pg-body'), Object.assign(apiFor(Object.fromEntries(Object.entries(settings).map(([k, v]) => [k, String(v)])), m), { finished: !(o && o.speed), about() {} })) || {}; }   // finished: an example without a run explains a finished picture, so the lab opens trained
      catch (e) { console.error(e); back(); return; } finally { mnt.style.minHeight = ''; }
      if (!o || !o.speed) return;
      ['pointerdown', 'keydown'].forEach(k => el.addEventListener(k, () => clearTimeout(t), { once: true, capture: true }));   // the reader took over
      // o.runner counts the Run rows that can be seen: a lab with Parts hides the rows of the other Parts, and a lab that loads its model first adds its row later
      const go = tries => {
        const box = [...el.querySelectorAll('.pg-run')].filter(b => b._run && b.offsetParent)[o.runner || 0];
        if (!box) { if (tries && el.isConnected) t = setTimeout(() => go(tries - 1), 200); return; }
        box._run.speed(o.speed); box._run.reset();
        t = setTimeout(() => { if (box.isConnected) box._run.start(); }, 900);   // after the scroll, so the start is seen
      };
      go(40);
    };
    const toLab = () => window.scrollTo({ top: mnt.getBoundingClientRect().top + scrollY - 62, behavior: glide(mnt) });
    const focusLab = () => { const b = playMount && playMount.el.querySelector('.pg-run button'); if (b) b.focus({ preventScroll: true }); };
    about.classList.add('tu-after');   // the older texts fold away under the tutorial
    foldAbout(about);
    const host = document.createElement('div'); about.before(host);
    inst = PG.tutorial(host, PG_TUT[slug], { open, toLab, focusLab, cancel: () => clearTimeout(t) });
    if (own.state) inst.state(own.state);
    playTut = { state: inst.state, destroy() { endDemo(); inst.destroy(); host.remove(); about.classList.remove('tu-after'); } };
  }
  $('pgShare') && ($('pgShare').onclick = () => {
    const b = $('pgShare'), done = t => { b.textContent = t; setTimeout(() => (b.textContent = b.dataset.label || 'Copy link'), 1600); };
    if (navigator.clipboard) navigator.clipboard.writeText(location.href).then(() => done('Link copied'), () => done('Copy failed')); else done('Copy failed');
  });

  async function renderLab() {
    const idx = await buildIndex();
    $('labList').innerHTML = byChapter(idx.sims.filter(x => !x.kind || shown[x.kind]), mine => '<div class="simlist">' + mine.map((x, i) => `<a href="${secHash(x.sec)}" data-sec="${esc(x.sec.pid)}" data-u="${esc(x.id)}"><b>${esc(x.title)}</b><span>${esc(x.sec.pid)} ${esc(x.sec.title)}</span></a>`).join('') + '</div>') || '<p class="sub">No interactives yet.</p>';
    $('labList').querySelectorAll('a[data-u]').forEach(a => (a.onclick = e => { e.preventDefault(); jumpTo(READY.find(s => s.pid === a.dataset.sec), a.dataset.u); }));
  }

  /* ===== home ===== */
  function renderHome() {
    syncNavCh();
    const nm = ['what-is-ai', 'history', 'responsible-ai', 'prompting', 'leaderboards', 'ai-policy-law'].map(x => READY.find(s => s.slug === x)).filter(Boolean);
    if (nm.length && $('noMath')) $('noMath').innerHTML = nm.map(s => `<a href="${secHash(s)}" title="${esc(s.title)}">${s.pid}</a>`).join(', ');
    $('coreNote').textContent = `The ${CORE.length} core sections are the shortest path through the course, about ${hours(CORE)} hours of reading; the optional ones go deeper or cover one more topic. Each section says which it is and how long it takes to read.`;
    // chapters grouped by part, in the part colors of the sidebar: topics on the left, sections and related labs (plan: labs) on the right.
    // What every section has is said once, above the table. A part with nothing to open yet is left out. Progress is in the right column.
    const PCOL = ['--p-teal', '--p-blue', '--p-purple', '--p-orange', '--p-gold'];
    const partRow = (p, pi) => `<tr class="part" style="--pc:var(${PCOL[pi % PCOL.length]})"><th colspan="2" scope="rowgroup"><span class="ph"><span>${esc(p.title)}</span><a class="mrev practonly" href="#review-${pi + 1}" title="Mixed practice from every section of this part" aria-label="Mixed review: ${esc(p.title)}">Mixed review</a></span></th></tr>`;
    const FLASK = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 3h6M10 3v6L4.500 18.500A1.700 1.700 0 0 0 6 21h12a1.700 1.700 0 0 0 1.500-2.500L14 9V3M7.500 15h9"/></svg>';
    const schedRow = (x, pi) => {
      const nr = x.readySecs.length, total = (x.sections || []).length, nCore = x.readySecs.filter(s => s.tag === 'Core').length;
      const chips = nr ? `<span class="chip">${nr < total ? nr + ' of ' + total : nr} section${total === 1 ? '' : 's'}${nCore ? ` · ${nCore} core` : ''}</span>${x.review || x.selfStudy ? '<span class="chip">self-study</span>' : ''}` : '<span class="chip soon">Coming soon</span>';
      const labs = nr && x.labs ? `<ul class="labs" aria-label="Labs for chapter ${x.n}">${Object.entries(x.labs).map(([slug, t]) => `<li><a href="#play-${esc(slug)}">${FLASK}<span>${esc(t)}</span></a></li>`).join('')}</ul>` : '';
      return `<tr style="--pc:var(${PCOL[pi % PCOL.length]});--ps:var(${PCOL[pi % PCOL.length]}-soft)"${nr ? '' : ' class="soon"'}><td class="tt">${x.n ? `<span class="cn">${x.n}</span>` : ''}${nr ? `<a href="#lecture-${x.n}">${esc(x.title)}</a>` : esc(x.title)}${x.topics ? `<div class="topics">${esc(x.topics)}</div>` : ''}</td><td class="mat"><div class="chips">${chips}</div>${labs}</td></tr>`;
    };
    $('schedBody').innerHTML = PLAN.parts.map((p, pi) => {
      const chs = p.chapters.map(k => chByN(k)).filter(Boolean);
      return chs.some(x => x.readySecs.length) ? partRow(p, pi) + chs.map(x => schedRow(x, pi)).join('') : '';
    }).join('');
    renderProgCard(PCOL);
  }
  // The "Your progress" card in the home page's right column: a switch, then (while on) the course total and every
  // chapter's sections read, grouped by part. Off: one line saying so, and the switch to turn it back on.
  function renderProgCard(PCOL) {
    const card = $('progCard'), sw = $('progSw'), box = $('progBox');
    sw.setAttribute('aria-checked', String(progOn));
    sw.onclick = () => Progress.set(!progOn);
    card.classList.toggle('off', !progOn);
    if (!progOn) { box.innerHTML = '<p class="pc-off">Progress is off in this browser: nothing is recorded or shown. Turn it on to keep track of the sections you have read, your practice results and the exercises you have passed.</p>'; return; }
    const nRead = READY.filter(s => Progress.has('read', s.pid)).length, nEx = Progress.count('ex'), nPr = Progress.count('practice');
    const pct = READY.length ? Math.round(100 * nRead / READY.length) : 0;
    const rows = PLAN.parts.map((p, pi) => {
      const chs = p.chapters.map(k => chByN(k)).filter(x => x && x.readySecs.length);
      if (!chs.length) return '';
      return `<div class="pc-part" style="--pc:var(${PCOL[pi % PCOL.length]})"><div class="pc-ph">${esc(p.title)}</div>` + chs.map(x => {
        const nr = x.readySecs.length, nd = x.readySecs.filter(s => Progress.has('read', s.pid)).length, cp = Math.round(100 * nd / nr);
        const st = nd === nr ? '<b class="pc-done">✓ Done</b>' : `${nd}/${nr}`;
        return `<a class="pc-ch${nd === nr ? ' done' : ''}" href="#lecture-${x.n}" title="${esc(x.title)}: ${nd} of ${nr} sections read"><span class="cn">${x.n}</span><span class="pc-t">${esc(x.title)}</span><span class="pc-n">${st}</span><span class="pc-b"><i style="width:${cp}%"></i></span></a>`;
      }).join('') + '</div>';
    }).join('');
    box.innerHTML = `<p class="pc-sum">${nRead} of ${READY.length} sections read<span class="pyonly"> · ${nEx} exercise${nEx === 1 ? '' : 's'} passed</span><span class="practonly"> · practice finished in ${nPr} section${nPr === 1 ? '' : 's'}</span></p><div class="prog" role="progressbar" aria-label="Sections read" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="width:${pct}%"></i></div><div class="pc-list">${rows}</div><p class="pc-note">Saved in this browser.</p>`;
  }
  const INKS = {
    pen: {
      name: 'Pen',
      colors: [['--ink-maroon', 'Maroon'], ['--ink-black', 'Black'], ['--ink-red', 'Red'], ['--ink-blue', 'Blue'], ['--ink-green', 'Green'], ['--ink-purple', 'Purple'], ['--ink-magenta', 'Magenta']],
      widths: [[1.5, 'Extra fine'], [2.5, 'Fine'], [4, 'Medium'], [6, 'Thick'], [9, 'Extra thick']],
      dashes: [['', 'Solid', ''], ['dash', 'Dashed', '7 6'], ['dot', 'Dotted', '.01 5.6']]
    },
    pencil: {
      name: 'Pencil', note: 'Tilt an Apple Pencil to shade',
      colors: [['--ink-graphite', 'Graphite'], ['--ink-maroon', 'Maroon'], ['--ink-red', 'Red'], ['--ink-blue', 'Blue'], ['--ink-green', 'Green'], ['--ink-purple', 'Purple'], ['--ink-magenta', 'Magenta']],
      widths: [[1.5, 'Extra fine'], [2.5, 'Fine'], [4, 'Medium'], [6, 'Thick'], [9, 'Extra thick']],
      dashes: [['', 'Solid', ''], ['dash', 'Dashed', '7 6'], ['dot', 'Dotted', '.01 5.6']]
    },
    hl: {
      name: 'Highlighter',
      colors: [['--ink-hl', 'Yellow'], ['--ink-hl-green', 'Green'], ['--ink-hl-blue', 'Blue'], ['--ink-hl-pink', 'Pink'], ['--ink-hl-orange', 'Orange'], ['--ink-hl-purple', 'Purple']],
      widths: [[8, 'Extra fine'], [12, 'Fine'], [18, 'Medium'], [28, 'Thick'], [40, 'Extra thick']]
    },
    shape: {   // one button for all the shapes (instructor, Dec 2026); InkShapes.make knows the kinds
      name: 'Shape', note: 'Drag on the page to draw it', sides: [3, 4, 5, 6, 7, 8, 9, 10],   // of a polygon (instructor, Dec 2026)
      kinds: [['line', 'Line', 'M4 19L20 5'], ['arrow', 'Arrow', 'M4 19L20 5M12.500 5H20V12.500'], ['arrow2', 'Arrow, both ends', 'M4 19L20 5M13.500 5H20V11.500M10.500 19H4V12.500'],
        ['curve', 'Curved arrow', 'M4 18C5 8 12 5 19 9M12.500 11.500L19.500 9.300 16.300 3'], ['curve2', 'Curved arrow, both ends', 'M4 18C5 9 12 5.500 20 9.500M14 11.500L20.300 9.600 17.500 3.800M.800 12.800L3.900 18.400 9.300 14.900'],
        ['block', 'Block arrow', 'M2.500 9H12V4.500L21.500 12 12 19.500V15H2.500z'], ['block2', 'Block arrow, both ends', 'M2 12L8.500 5.500V9.200H15.500V5.500L22 12 15.500 18.500V14.800H8.500V18.500z'],
['triangle', 'Triangle', 'M12 4.500L21 19.500H3z'], ['right', 'Right triangle', 'M4.500 4.500V19.500H20z'],
        ['rect', 'Rectangle', 'M2.500 6.500H21.500V17.500H2.500z'], ['square', 'Square', 'M5 5H19V19H5z'], ['ellipse', 'Ellipse', 'M2.500 12a9.500 6 0 1019 0a9.500 6 0 10-19 0z'], ['circle', 'Circle', 'M4 12a8 8 0 1016 0a8 8 0 10-16 0z'], ['diamond', 'Diamond', 'M12 3L21 12 12 21 3 12z'],
        ['star', 'Star', 'M12 2.900L14.250 9.810 21.510 9.810 15.630 14.080 17.880 20.990 12 16.720 6.120 20.990 8.370 14.080 2.490 9.810 9.750 9.810z'], ['poly', 'Polygon', ''],
        ['axes', 'Axes', 'M12 21.500V3M2.500 12H21M9 6L12 3 15 6M18 9L21 12 18 15'], ['axes1', 'Axes, first quadrant', 'M5.500 19V3M5.500 19H21.500M2.500 6L5.500 3 8.500 6M18.500 16L21.500 19 18.500 22']],
      colors: [['--ink-maroon', 'Maroon'], ['--ink-black', 'Black'], ['--ink-red', 'Red'], ['--ink-blue', 'Blue'], ['--ink-green', 'Green'], ['--ink-purple', 'Purple'], ['--ink-magenta', 'Magenta']],
      widths: [[1.5, 'Extra fine'], [2.5, 'Fine'], [4, 'Medium'], [6, 'Thick'], [9, 'Extra thick']],
      dashes: [['', 'Solid', ''], ['dash', 'Dashed', '7 6'], ['dot', 'Dotted', '.01 5.6']]
    },
    er: {
      name: 'Eraser', erases: [['part', 'Part of a stroke'], ['whole', 'Whole strokes']],
      widths: [[10, 'Small'], [24, 'Medium'], [48, 'Large']]
    },
    laser: {
      name: 'Laser', note: 'Press and drag for a line that fades', colors: [['--laser-red', 'Red'], ['--laser-green', 'Green'], ['--laser-blue', 'Blue']],
      widths: [[3, 'Fine'], [5, 'Medium'], [9, 'Thick'], [14, 'Extra thick']],
      dashes: [['', 'Solid', ''], ['dash', 'Dashed', '7 6'], ['dot', 'Dotted', '.01 5.6'], ['star', 'Shooting star: thick at the point, narrower toward its tail', null]]
    },
    text: {   // typed text (instructor, Dec 2026); its rows come from textRows. sizes: 1 = the letters of the slide or the notes
      name: 'Text', note: 'Click on the page and type. Click beside it when you are done.',
      fonts: [['sans', 'Plain', '--ui'], ['serif', 'Serif', '--serif'], ['head', 'Headline', '--head'], ['mono', 'Code', '--mono'], ['hand', 'Handwriting', '--hand']],
      sizes: [[0.8, 'Small', 13], [1.06, 'Normal', 17], [1.5, 'Large', 22], [2.2, 'Extra large', 28], [3.2, 'Huge', 34]],
      colors: [['--ink-maroon', 'Maroon'], ['--ink-black', 'Black'], ['--ink-red', 'Red'], ['--ink-blue', 'Blue'], ['--ink-green', 'Green'], ['--ink-purple', 'Purple'], ['--ink-magenta', 'Magenta']],
      frames: [[0, 'No frame'], [1.5, 'Extra fine frame'], [2.5, 'Fine frame'], [4, 'Medium frame'], [6, 'Thick frame']]
    }
  };
  // The rows of the text panel, the same in the toolbar and on a picked text. v = the style now ('' = the picked texts differ).
  function textRows(v, pre = '') {
    const o = INKS.text, b = (k, x, name, on, inner, css = '') => `<button data-tx="${k}" data-v="${x}" aria-label="${name}" title="${name}" style="${css}" aria-pressed="${!!on}">${inner}</button>`;
    const near = o.sizes.reduce((a, x) => (Math.abs(x[0] - v.size) < Math.abs(a[0] - v.size) ? x : a))[0], dots = (k, now) => o.colors.map(([c, n]) => b(k, c, n, c === now, '<i class="dot"></i>', `--c:var(${c})`)).join('');
    return `<span>${pre}Font</span><div>${o.fonts.map(([f, n, t]) => b('font', f, n, f === v.font, 'Aa', `font-family:var(${t})`)).join('')}${b('b', v.b ? 0 : 1, 'Bold', v.b, 'B', 'font-weight:800')}</div>`
      + `<span>${pre}Size</span><div>${o.sizes.map(([s, n, px]) => b('size', s, n, v.size !== '' && s === near, 'A', `font-size:${px}px`)).join('')}</div>`
      + `<span>${pre}Color</span><div>${dots('color', v.color)}</div>`
      + `<span>${pre}Frame</span><div>${o.frames.map(([w, n]) => b('frame', w, n, v.frame !== '' && Math.abs(w - v.frame) < 0.6, w ? `<i class="fr" style="border-width:${w}px"></i>` : '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 19L19 5"/><circle cx="12" cy="12" r="9"/></svg>', `--c:var(${v.fcolor || '--ink'})`)).join('')}</div>`
      + `<span>${pre}Frame color</span><div>${dots('fcolor', v.frame === 0 ? '' : v.fcolor)}</div>`;
  }
  const textPatch = b => ({ [b.dataset.tx]: /^(b|size|frame)$/.test(b.dataset.tx) ? +b.dataset.v : b.dataset.v });
  // The rows for the inside of a shape, the same in the toolbar and on a picked shape. f: 'line' | 'hl' there; v = the style now ('' = they differ), no: nothing to fill
  function fillRows(o, v, f = '', pre = '', no = false) {
    const b = (at, name, on, inner, css = '', off = no) => `<button${f ? ` data-f="${f}"` : ''} ${at} aria-label="${name}" title="${name}"${css} aria-pressed="${!!on}"${off ? ' disabled' : ''}>${inner}</button>`, none = !v.fill || v.fill === 'none';
    return `<span>${pre}Fill</span><div class="fills">${b('data-fl=""', 'No fill', v.fill === '' && f ? false : none, '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 19L19 5"/><rect x="3.500" y="3.500" width="17" height="17" rx="3"/></svg>')}${o.colors.map(([c, n]) => b(`data-fl="${c}"`, 'Fill: ' + n.toLowerCase(), c === v.fill, '<i></i>', ` style="--c:var(${c})"`)).join('')}</div>`
      + (f === 'hl' ? '' : `<div class="fills">${[['0', 'See-through'], ['1', 'Solid']].map(([x, n]) => b(`data-so="${x}"`, n, !none && String(v.solid || 0) === x && v.solid !== '', n, '', no || (none && !(f && v.fill === '')))).join('')}</div>`);
  }
  // The polygon's own picture, with the sides it has now
  const polyPath = n => 'M' + Array.from({ length: n }, (_, i) => { const a = Math.PI * (0.5 + 1 / n + 2 * i / n); return [12 + 9.5 * Math.cos(a), 12.5 + 9.5 * Math.sin(a)].map(x => x.toFixed(2)).join(' '); }).join('L') + 'z';
  const SHAPES_ICON = 'M3 3H13V13H3z';   // a square; the circle behind it (.back) is in index.html
  const ER = { part: 'M7.5 10.5L3 15l5 5h6l2-2z', whole: 'M13 5l8 8-7 7H8l-5-5z' };   // how far the eraser's icon is filled
  const toolOf = k => (k === 'er' ? 'eraser' : k), OPTS = ['pen', 'pencil', 'hl', 'er', 'laser', 'shape', 'text'];   // the buttons that open a panel of options
  /* ===== pen tools (their buttons are in the pill below, the same in the notes and the slides) ===== */
  Ink.init([], { mode: () => (slides ? 'slides' : 'notes'), scope: u => (pageUnit ? u === pageUnit : !u.classList.contains('inkpage')), onChange: syncDock, onSelect: (info, at) => selBar(info, at), onFlip: t => toast(t === 'eraser' ? 'Eraser. Double-tap again to go back' : INKS[t].name, 1600),
    onFull: () => toast('This browser has no more room for ink: new marks will be gone when the page closes. Print or save them, or clear ink you no longer need.', 12000),
    onKept: () => toast('The eraser leaves axes where they are, so you can correct a curve on them. To remove them, select them and press Delete, or erase whole strokes.', 5500),
    onNone: () => toast(marksHere() ? 'Nothing there. Click a mark, or draw a loop around it.' : noMarks(), 4500),
    // undo or redo changed a mark somewhere else in this section: go there, so that the change is seen
    onStep: u => {
      const i = units.indexOf(u);
      if (i < 0) return;
      if (slides) { if (i !== cur) show(i, 'all'); }
      else { const r = u.getBoundingClientRect(); if (r.bottom < 60 || r.top > innerHeight - 60) u.scrollIntoView({ block: 'nearest' }); }
    } });
  function syncDock() {
    syncPill();
    if (Ink.tool === 'pen' || Ink.tool === 'pencil') penTip();
    if (Ink.tool === 'select') tipOnce('entc689-sel-tip', 'Tap a mark, or draw a loop around several. Then move, resize or turn them, or use the buttons.');
  }
  const marksHere = () => (slides ? Ink.count([units[cur]]) : Ink.count());
  const noMarks = () => `No marks ${slides ? 'on this slide' : pageUnit ? 'on this page' : 'in this section'} yet. This tool works on what you write, draw or type, not on the text and figures of the ${slides ? 'slide' : 'page'}.`;
  function tipOnce(key, text) {
    try { if (localStorage.getItem(key)) return; localStorage.setItem(key, '1'); } catch (e) { return; }
    toast(text, 6000);
  }

  /* ===== buttons for the marks picked with the select tool (instructor, Dec 2026: copy, duplicate, move, delete, cut, style) ===== */
  let sbar = null, sbAt = null;   // the bar; { info, at } it was last placed for
  const MARKS = Ink.marks, nMarks = n => (n === 1 ? '1 mark' : n + ' marks');
  const SB = {
    edit: ['Edit text', '<path d="M5 7V5h9v2M9.500 5v13M7.500 18h4"/><path d="M20 9.500l-5.500 5.500-.8 2.800 2.800-.8 5.500-5.500a1.400 1.400 0 00-2-2z"/>'],
    style: ['Style', '<path d="M12 3a9 9 0 100 18c1.7 0 2-1.2 1.4-2.2-.7-1.3.1-2.8 1.8-2.8H18a3 3 0 003-3c0-5.500-4-10-9-10z"/><path d="M7.500 12h.01M10 7.700h.01M15 7.700h.01" stroke-width="2.800"/>'],
    group: ['Group', '<path d="M3.500 7V3.500H7M17 3.500h3.500V7M20.500 17v3.500H17M7 20.500H3.500V17"/><rect x="7" y="7" width="6.500" height="6.500" rx="1"/><circle cx="14" cy="14" r="3.200"/>'],
    ungroup: ['Ungroup', '<rect x="3.500" y="3.500" width="8" height="8" rx="1"/><circle cx="16.500" cy="16.500" r="4"/><path d="M15.500 4.500h4v4M8.500 19.500h-4v-4"/>'],
    duplicate: ['Duplicate', '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M4 15V6a2 2 0 012-2h9M14 11.500v5M11.500 14h5"/>'],
    copy: ['Copy', '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M4 15V6a2 2 0 012-2h9"/>'],
    cut: ['Cut', '<circle cx="6" cy="18" r="2.600"/><circle cx="18" cy="18" r="2.600"/><path d="M7.600 16L17 4M16.400 16L7 4"/>'],
    remove: ['Delete', '<path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/>'],
    paste: ['Paste', '<rect x="5" y="5" width="14" height="16" rx="2"/><path d="M9 5a3 3 0 016 0v1.500H9zM12 11v6M9.500 14.500L12 17l2.500-2.500"/>'],
    all: ['Select all', '<rect x="4" y="4" width="16" height="16" rx="1" stroke-dasharray="3 3"/><path d="M8.500 12.500l2.500 2.500 4.500-5.500"/>']
  };
  const pasteTip = (n, did = 'copied') => toast(`${nMarks(n)} ${did}. Tap an empty spot to paste.`, 2600);
  // A shape picked while drawing: copying it takes up the select tool, whose next tap on an empty spot pastes; a pen would draw there.
  const toPaste = (n, did) => { if (Ink.tool !== 'select') Ink.setTool('select'); pasteTip(n, did); };
  const sact = {
    group: () => { if (MARKS.group()) tipOnce('entc689-group-tip', 'Grouped. A tap on any part picks all of it; Ungroup takes it apart again.'); }, ungroup: () => MARKS.ungroup(),
    edit: () => MARKS.edit(), duplicate: () => MARKS.duplicate(), remove: () => MARKS.remove(), all: () => MARKS.all(),
    copy: () => toPaste(MARKS.copy()), cut: () => toPaste(MARKS.cut(), 'cut'), paste: () => pasteAny()
  };
  // info = the marks picked (Ink.marks.info()); without it, at = an empty spot that was tapped: Paste and Select all.
  function selBar(info, at) {
    const items = info ? [info.words && 'edit', (info.line || info.hl || info.text) && 'style', info.group && 'group', info.ungroup && 'ungroup', 'duplicate', 'copy', 'cut', 'remove'].filter(Boolean) : at ? [MARKS.held() && 'paste', Ink.count(slides ? [units[cur]] : null) && 'all'].filter(Boolean) : [];
    if (!items.length) { if (sbar) sbar.hidden = true; sbAt = null; return; }
    if (!sbar) {
      sbar = document.createElement('div'); sbar.className = 'selbar'; sbar.setAttribute('role', 'toolbar');
      sbar.innerHTML = '<div class="sb-row"></div><div class="sb-style" hidden></div>';
      ['pointerdown', 'click'].forEach(t => sbar.addEventListener(t, e => e.stopPropagation()));
      sbar.addEventListener('click', e => {
        const b = e.target.closest('button'); if (!b) return;
        if (b.dataset.a === 'style') { const p = sbar.querySelector('.sb-style'); p.hidden = !p.hidden; b.setAttribute('aria-expanded', String(!p.hidden)); placeBar(); return; }
        if (b.dataset.a) { sact[b.dataset.a](); return; }
        if (b.dataset.tx) { MARKS.style('text', textPatch(b)); return; }
        MARKS.style(b.dataset.f, b.dataset.fl != null ? { fill: b.dataset.fl } : b.dataset.so ? { solid: +b.dataset.so } : b.dataset.g ? { grid: b.getAttribute('aria-pressed') === 'true' ? 0 : 1 } : b.dataset.k ? { color: b.dataset.k } : b.dataset.w ? { width: +b.dataset.w } : { dash: b.dataset.l });
      });
      document.body.appendChild(sbar);
      window.addEventListener('scroll', () => { if (!sbar.hidden) { if (sbAt && sbAt.info) { sbAt.info = MARKS.info(); if (sbAt.info) placeBar(); } else selBar(null); } }, { passive: true });
    }
    const row = sbar.querySelector('.sb-row'), panel = sbar.querySelector('.sb-style'), key = items.join();
    if (row.dataset.key !== key || sbar.hidden) panel.hidden = !info || panel.hidden || !sbAt || !items.includes('style');  // closed for a new pick, open while styling
    if (row.dataset.key !== key) { row.dataset.key = key; row.innerHTML = items.map(k => `<button data-a="${k}"${k === 'style' ? ' aria-haspopup="true"' : ''}><svg viewBox="0 0 24 24" aria-hidden="true">${SB[k][1]}</svg>${SB[k][0]}</button>`).join(''); }
    const st = row.querySelector('[data-a="style"]'); if (st) st.setAttribute('aria-expanded', String(!panel.hidden));
    sbar.setAttribute('aria-label', info ? nMarks(info.n) + ' selected' : 'Marks');
    if (info) {
      const now = [info.line, info.hl, info.text].filter(Boolean), html = now.map(v => {
        if (v === info.text) return textRows(v, now.length > 1 ? 'Text: ' : '');
        const o = INKS[v.kind], f = v.kind === 'hl' ? 'hl' : 'line', on = x => ` aria-pressed="${x}"`, two = now.length > 1 ? (f === 'hl' ? 'Highlights: ' : 'Lines: ') : '';
        return `<span>${two}Color</span><div>${o.colors.map(([c, n]) => `<button data-f="${f}" data-k="${c}" aria-label="${n}" title="${n}" style="--c:var(${c})"${on(c === v.color)}><i></i></button>`).join('')}</div>`
          + `<span>${two}Thickness</span><div style="--c:var(${v.color || '--ink'})">${o.widths.map(([w, n]) => `<button data-f="${f}" data-w="${w}" aria-label="${n}" title="${n}"${on(Math.abs(w - v.width) < 0.6 && v.width !== '')}><i style="height:${f === 'hl' ? Math.round(w * 0.55) : w}px"></i></button>`).join('')}</div>`
          + (v.fill != null ? fillRows(o, v, f, two) : '')
          + (o.dashes ? `<span>${two}Line</span><div style="--c:var(${v.color || '--ink'})">${o.dashes.map(([d, n, a]) => `<button data-f="${f}" data-l="${d}" aria-label="${n}" title="${n}"${on((d || 'solid') === v.dash)}><svg viewBox="0 0 48 10" aria-hidden="true"><path d="M4 5H44" stroke-dasharray="${a}"/></svg></button>`).join('')}</div>` : '')
          + (f === 'line' && info.axes ? `<div><button data-f="line" data-g="1" title="Squares behind the axes"${on(info.axes.grid)}>Grid</button></div>` : '');
      }).join('');
      if (panel.dataset.html !== html) {
        const f = panel.contains(document.activeElement) && document.activeElement, again = f && f.dataset.tx ? `[data-tx="${f.dataset.tx}"]${f.dataset.tx === 'b' ? '' : `[data-v="${f.dataset.v}"]`}` : f && ['k', 'w', 'l', 'g', 'fl', 'so'].filter(x => f.dataset[x] != null).map(x => `[data-f="${f.dataset.f}"][data-${x}="${f.dataset[x]}"]`)[0];
        panel.innerHTML = panel.dataset.html = html;
        if (again && panel.querySelector(again)) panel.querySelector(again).focus({ preventScroll: true });
      }
    }
    sbAt = { info, at }; sbar.hidden = false; placeBar();
  }
  // Above the marks when there is room, else below them or beside them, always inside the window and off the pill. The handles count
  // with the marks (instructor, Jan 1, 2027): those of a tilted shape stand out of its box, and a covered one cannot be used. Marks that
  // fill the window get the buttons on top of them, where they cover the fewest handles.
  function placeBar() {
    const top = 8 + (parseFloat(root.style.getPropertyValue(slides ? '--bh' : '--topbars')) || 0);
    sbar.style.maxHeight = innerHeight - 8 - top + 'px';   // a phone held sideways: no taller than its room, then it scrolls
    const { info, at } = sbAt, w = sbar.offsetWidth, h = sbar.offsetHeight, grips = info ? info.grips : [], gap = info ? 12 : 14, p = pill.getBoundingClientRect();
    const b = grips.reduce((a, [x, y, r]) => [Math.min(a[0], x - r), Math.min(a[1], y - r), Math.max(a[2], x + r), Math.max(a[3], y + r)], info ? info.box : [at[0], at[1], at[0], at[1]]);
    const low = Math.max(top, Math.min(innerHeight, p.height && p.width > p.height && p.top > innerHeight / 2 ? p.top : innerHeight) - h - 8), right = Math.max(8, innerWidth - w - 8);
    const inX = x => Math.max(8, Math.min(right, x)), inY = y => Math.max(top, Math.min(low, y)), cx = inX((b[0] + b[2]) / 2 - w / 2), cy = inY((b[1] + b[3]) / 2 - h / 2);
    let to = [[cx, b[1] - gap - h], [cx, b[3] + gap], [b[2] + gap, cy], [b[0] - gap - w, cy]].find(([x, y]) => x >= 8 && x <= right && y >= top && y <= low);
    if (!to) {
      const from = [cx, inY(info ? info.box[1] + 8 : b[1] + 8)], hit = (x, y) => grips.filter(([a, c, r]) => Math.hypot(Math.max(x - a, 0, a - x - w), Math.max(y - c, 0, c - y - h)) < r + 4).length;
      let best = Infinity;
      for (let y = top; ; y = Math.min(low, y + 12)) {
        for (let x = 8; ; x = Math.min(right, x + 12)) { const v = 1e5 * hit(x, y) + Math.hypot(x - from[0], y - from[1]); if (v < best) { best = v; to = [x, y]; } if (x >= right) break; }
        if (y >= low) break;
      }
      if (1e5 * hit(...from) <= best) to = from;
    }
    const [X, Y] = to;
    sbar.style.top = Y + 'px'; sbar.style.left = X + 'px';
    const r = sbar.getBoundingClientRect();   // zoomed with two fingers, what is fixed to the window is not where its left and top say
    if (Math.abs(r.left - X) + Math.abs(r.top - Y) > 1) { sbar.style.top = 2 * Y - r.top + 'px'; sbar.style.left = 2 * X - r.left + 'px'; }
  }
  // Said once per browser: nothing on the screen shows that holding still makes a clean shape (js/ink.js).
  function penTip() {
    try { if (localStorage.getItem('entc689-pen-tip')) return; localStorage.setItem('entc689-pen-tip', '1'); } catch (e) { return; }
    toast('Draw a line, arc, arrow or shape and hold still before lifting: it cleans itself up. Keep holding and move to resize or turn it. With a stylus, double-tap the page for the eraser.', 8000);
  }
  const toggleTool = t => {
    if (!pstyle.hidden) openStyle(null);   // an open panel belongs to the tool before
    Ink.setTool(Ink.tool === t ? null : t);
    if (Ink.tool === 'select' && !marksHere()) toast(noMarks(), 5000);
  };
  // The pen, the pencil, the highlighter, the eraser and the laser have no button of their own for color and thickness (instructor,
  // Dec 31, 2026): the first click takes up the tool, the second opens its options, the third puts it away. Holding it opens them too.
  function pickTool(k) {
    if (Ink.tool === toolOf(k)) { if (pstyle.hidden || pstyle.dataset.for !== k) openStyle(k); else { openStyle(null); Ink.setTool(null); } return; }
    let told = true; try { told = !!localStorage.getItem('entc689-pen-tip'); } catch (e) { /* storage unavailable */ }
    openStyle(null); Ink.setTool(toolOf(k));
    if (told && k !== 'er') tipOnce('entc689-opts-tip', 'Color and thickness: click the tool again, or hold it.');   // not on top of the pen's own first hint
  }
  // On a slide: that slide. In the notes it clears the whole section, so it takes a second click.
  function clearInk() {
    if (slides) return Ink.clear([units[cur]]);
    const b = $('sPill').querySelector('[data-p="clr"]');
    if (!confirmClick(b, Ink.count() > 0, '', () => Ink.clear(null))) toast(`Click again to clear all ink ${pageUnit ? 'on this page' : 'in this section'}`, 3000);
  }

  /* ===== moving through the notes with the pill (instructor's pick E, Dec 2026): by subsection, then on to the next section ===== */
  const noteSubs = () => units.filter(u => u.dataset.level === '2');
  let hop = null;   // the last jump: { u (null = the start of the section), sec, until, y }; it holds until the page is scrolled,
                    // because a short last subsection cannot reach the top of the window, where the reading position is taken
  function noteAt() {
    if (hop && hop.sec === sec && (performance.now() < hop.until || Math.abs(scrollY - hop.y) < 3)) return hop.u;
    hop = null;
    return otpCur;
  }
  function hopTo(u) {
    const h = hop = { u, sec, until: performance.now() + 1200, y: -1 }, y0 = scrollY;
    const go = behavior => { if (u) u.scrollIntoView({ behavior }); else window.scrollTo({ top: 0, behavior }); };
    setTopBars(); go(glide(u)); syncPill();
    setTimeout(() => { if (hop === h && scrollY === y0) go('instant'); }, 500);   // where smooth scrolling does not run
    setTimeout(() => { if (hop !== h || h.sec !== sec || slides) return; h.y = scrollY; if (otpMark) otpMark(u ? u.dataset.id : null); }, 1100);
  }
  function noteStep(d) {
    const subs = noteSubs(), at = noteAt(), k = (at ? subs.indexOf(at) : -1) + d;
    if (k >= -1 && k < subs.length) return hopTo(subs[k] || null);
    const s = nextSec(d);
    if (s) location.hash = secHash(s);
  }

  /* ===== the pill: page and pen controls, one for the notes and the slides ===== */
  const pill = $('sPill'), pmenu = $('pMenu'), pstyle = $('pStyle');
  // The toolbar may rest while it is not in use, faded or nearly gone ("Make it yours"; the looks are in index.html): .awake shows it in full.
  let restT = 0, lastPtr = '';
  function wakePill(ms) {   // ms: how long until it rests again; without it, it stays awake
    clearTimeout(restT); pill.classList.add('awake');
    if (ms) restT = setTimeout(() => { if (lastPtr === 'mouse' && pill.matches(':hover')) wakePill(ms); else pill.classList.remove('awake'); }, ms);
  }
  for (const k of ['pointerenter', 'pointerdown']) pill.addEventListener(k, e => { lastPtr = e.pointerType; wakePill(); });
  for (const k of ['pointerleave', 'pointercancel']) pill.addEventListener(k, e => wakePill(e.pointerType === 'mouse' ? 500 : 3000));   // a finger or a pen leaves as soon as it is lifted
  // The panel of options (color, thickness…) of a tool in OPTS, next to its button; opening it also takes up that tool.
  function openStyle(k) {   // null = close it
    if (k && !pstyle.hidden && pstyle.dataset.for === k) k = null;
    pstyle.hidden = !k;
    for (const x of OPTS) q2(x).setAttribute('aria-expanded', String(x === k));
    if (!k) return;
    pmenu.hidden = true; pstyle.dataset.for = k; pstyle.classList.toggle('hl', k === 'hl'); pstyle.classList.toggle('er', k === 'er');
    const use = () => { if (Ink.tool !== toolOf(k)) Ink.setTool(toolOf(k)); };
    use();
    const o = INKS[k];
    pstyle.setAttribute('aria-label', o.erases ? 'What the eraser removes, and its size' : o.kinds ? 'Shapes, their color and thickness' : o.fonts ? 'Font, size, color and frame of the text' : `${o.name} color${o.widths ? ' and thickness' : ''}`);
    if (o.erases) pstyle.innerHTML = `<span>Eraser removes</span><div>${o.erases.map(([m, n]) => `<button data-e="${m}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 20H8l-5-5 10-10 8 8-7 7"/><path class="ef" d="${ER[m]}"/></svg>${n}</button>`).join('')}</div>`
      + `<span>Size</span><div>${o.widths.map(([w, n]) => `<button data-w="${w}" aria-label="${n}" title="${n}"><i style="width:${w}px;height:${w}px"></i></button>`).join('')}</div>`;
    else if (o.fonts) pstyle.innerHTML = textRows(Ink.style('text')) + `<span>${o.note}</span>`;
    else pstyle.innerHTML = (o.kinds ? `<span>Shape</span><div class="kinds">${o.kinds.map(([s, n, d]) => `<button data-s="${s}" aria-label="${n}" title="${n}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="${s === 'poly' ? polyPath(Ink.style('shape').sides) : d}"/></svg></button>`).join('')}</div>` : '')
      + (o.sides ? `<span>Sides of the polygon</span><div class="sides">${o.sides.map(n => `<button data-n="${n}" aria-label="Polygon with ${n} sides" title="Polygon with ${n} sides">${n}</button>`).join('')}</div>` : '')
      + `<span>${o.kinds ? 'Color' : o.name + ' color'}</span><div>${o.colors.map(([c, n]) => `<button data-k="${c}" aria-label="${n}" title="${n}" style="--c:var(${c})"><i></i></button>`).join('')}</div>`
      + (o.widths ? `<span>Thickness</span><div>${o.widths.map(([w, n]) => `<button data-w="${w}" aria-label="${n}" title="${n}"><i style="height:${k === 'hl' ? Math.round(w * 0.55) : w}px"></i></button>`).join('')}</div>` : '')
      + (o.kinds ? fillRows(o, Ink.style(k), '', '', !Ink.fills(Ink.style(k).kind)) : '')
      + (o.dashes ? `<span>Line</span><div>${o.dashes.map(([d, n, a]) => `<button data-l="${d}" aria-label="${n}" title="${n}"><svg viewBox="0 0 48 10" aria-hidden="true">${a === null ? '<path class="star" d="M2 5L41 1.500A3.500 3.500 0 0141 8.500z"/>' : `<path d="M4 5H44" stroke-dasharray="${a}"/>`}</svg></button>`).join('')}</div>` : '')
      + (o.widths && k !== 'laser' ? `<div><button data-r="1" title="A ruler to draw straight lines along (Shift+R)"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 8H22V16.500H2zM6 8V11M10 8V12.500M14 8V11M18 8V12.500"/></svg>Ruler</button>`
        + (o.kinds ? '<button data-g="1" title="Squares behind the axes"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 3H21V21H3zM9 3V21M15 3V21M3 9H21M3 15H21"/></svg>Grid</button>'
          : `<button data-ax="1" title="Coordinate axes, with or without a grid (Shift+G)"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="${INKS.shape.kinds.find(x => x[0] === 'axes')[2]}"/></svg>Axes</button>`) + '</div>' : '')
      + (o.note ? `<span>${o.note}</span>` : '');
    pstyle.querySelectorAll('button').forEach(b => (b.onclick = e => {
      e.stopPropagation();
      use();
      if (b.dataset.r) { ruler(); return; }
      if (b.dataset.ax) { drawAxes(); return; }
      Ink.setStyle(k, b.dataset.fl != null ? { fill: b.dataset.fl } : b.dataset.so ? { solid: +b.dataset.so } : b.dataset.g ? { grid: Ink.style(k).grid ? 0 : 1 } : b.dataset.tx ? textPatch(b) : b.dataset.n ? { kind: 'poly', sides: +b.dataset.n } : b.dataset.s ? { kind: b.dataset.s } : b.dataset.k ? { color: b.dataset.k } : b.dataset.w ? { width: +b.dataset.w } : b.dataset.e ? { mode: b.dataset.e } : { dash: b.dataset.l }); markStyle();
    }));
    markStyle(); syncPill();
    const pr = pill.getBoundingClientRect(), r = q2(k).getBoundingClientRect(), s = pstyle.style;
    s.left = s.top = s.bottom = '';
    const block = getComputedStyle(pill).display === 'grid';   // the slides on a phone held sideways: the bar is a block on the left
    const side = block || pill.classList.contains('dock-l') || pill.classList.contains('dock-r');   // no taller than its room; then it scrolls
    s.maxHeight = Math.max(120, side ? innerHeight - 16 : pill.classList.contains('dock-t') ? innerHeight - pr.bottom - 16 : pr.top - 16) + 'px';
    const w = pstyle.offsetWidth, h = pstyle.offsetHeight;
    if (side) {
      s.bottom = 'auto'; s.top = Math.max(8, Math.min(innerHeight - h - 8, r.top + r.height / 2 - h / 2)) - pr.top + 'px';
      s.left = (block || pill.classList.contains('dock-l') ? Math.min(pr.width + 8, innerWidth - w - 4 - pr.left) : Math.max(-w - 8, 4 - pr.left)) + 'px';
    } else s.left = Math.max(8, Math.min(innerWidth - w - 8, r.left + r.width / 2 - w / 2)) - pr.left + 'px';
  }
  function markStyle() {
    const v = Ink.style(pstyle.dataset.for);
    if (pstyle.dataset.for === 'text') {   // which ones are on, from the same rows
      const t = document.createElement('div'); t.innerHTML = textRows(v);
      [...t.querySelectorAll('button')].forEach((n, i) => { const b = pstyle.querySelectorAll('[data-tx]')[i]; b.setAttribute('aria-pressed', n.getAttribute('aria-pressed')); b.dataset.v = n.dataset.v; b.setAttribute('style', n.getAttribute('style')); });
      return;
    }
    const pg = pstyle.querySelector('[data-s="poly"] path'); if (pg) pg.setAttribute('d', polyPath(v.sides));
    if (v.color) pstyle.style.setProperty('--c', `var(${v.color})`);
    const gb = pstyle.querySelector('[data-g]'); if (gb) gb.hidden = !/^axes/.test(v.kind);   // a grid belongs to axes
    pstyle.querySelectorAll('[data-fl], [data-so]').forEach(b => { b.disabled = !Ink.fills(v.kind) || (b.dataset.so != null && !v.fill); });
    pstyle.querySelectorAll('button:not([data-ax])').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.fl != null ? b.dataset.fl === v.fill : b.dataset.so ? !!v.fill && +b.dataset.so === v.solid : b.dataset.r ? rulerOn() : b.dataset.g ? !!v.grid : b.dataset.n ? v.kind === 'poly' && +b.dataset.n === v.sides : b.dataset.s ? b.dataset.s === v.kind : b.dataset.k ? b.dataset.k === v.color : b.dataset.w ? +b.dataset.w === v.width : b.dataset.e ? b.dataset.e === v.mode : b.dataset.l === (v.dash || ''))));
  }
  function secIds() { return pageUnit ? [pageUnit.dataset.id] : units.concat(...Object.values(away).map(a => (a ? a.nodes : []))).map(u => u.dataset.id); }   // the open section, with the parts that are hidden now
  function syncPill() {
    const IN_BAR = [['shape', 'shape'], ['text', 'text'], ['laserst', 'laser'], ['axes', 'shape'], ['theme', 'theme'], ['snip', 'snip'], ['wbdel', 'wbdel'], ['hide', 'hide'], ['bar', 'bar']];   // [••• menu item, its button]. The ruler has no button of its own, so it stays
    const pill = $('sPill'), pmenu = $('pMenu');
    if (!pill || !pmenu) return;
    const t = Ink.tool, q = k => pill.querySelector(`[data-p="${k}"]`);
    const name = (b, label, title) => { b.setAttribute('aria-label', label); if (b.title) b.title = title || label; else b.dataset.t = title || label; };
    layoutPill();
    name(q('prev'), slides ? 'Previous slide' : 'Previous subsection', slides ? 'Previous (←)' : '');
    name(q('next'), slides ? 'Next slide' : 'Next subsection', slides ? 'Next (→)' : '');
    name($('pNum'), $('pNum').getAttribute('aria-label') || '', slides ? 'Type a slide number to jump to it (J)' : 'Type a subsection number to jump to it (J)');
    const ask = slides ? 'Ask or comment on this slide' : 'Ask or comment on this part'; name(q('ask'), ask, ask + ' (Q)');
    if (!q('clr').classList.contains('armed')) name(q('clr'), slides ? 'Clear ink on this slide' : pageUnit ? 'Clear ink on this page' : 'Clear ink in this section', 'Clear ink (C)');
    for (const [k, full, key] of [['pen', 'Pen', 'P'], ['pencil', 'Pencil', 'G'], ['hl', 'Highlighter', 'H'], ['laser', 'Laser pointer', 'X']]) {
      const v = Ink.style(k), o = INKS[k], c = o.colors.find(x => x[0] === v.color), w = o.widths.find(x => x[0] === v.width);
      name(q(k), full + (c && w ? `: ${c[1].toLowerCase()}, ${w[1].toLowerCase()}` : ''), t === k ? `${full}. Click again for its color${o.dashes ? ', thickness and line' : ' and thickness'}` : `${full} (${key}). Hold for its color and thickness`);
    }
    q('mouse').setAttribute('aria-pressed', String(!t));   // lit when no tool is in use
    q('pen').setAttribute('aria-pressed', String(t === 'pen')); q('pencil').setAttribute('aria-pressed', String(t === 'pencil')); pill.classList.toggle('w-pencil', Ink.writer === 'pencil'); q('hl').setAttribute('aria-pressed', String(t === 'hl')); q('er').setAttribute('aria-pressed', String(t === 'eraser')); q('laser').setAttribute('aria-pressed', String(t === 'laser')); q('sel').setAttribute('aria-pressed', String(t === 'select'));
    for (const k of ['pen', 'pencil', 'hl', 'shape', 'text', 'laser']) q(k).style.setProperty('--c', `var(${Ink.style(k).color})`);   // each icon shows its color (instructor, Dec 2026)
    const sh = q('shape'), kind = t === 'shape' && INKS.shape.kinds.find(x => x[0] === Ink.style('shape').kind);   // in use, the button shows the shape it draws
    sh.setAttribute('aria-pressed', String(t === 'shape')); 
    const art = !kind ? SHAPES_ICON : kind[0] === 'poly' ? polyPath(Ink.style('shape').sides) : kind[2];
    sh.querySelectorAll('.rim, .tint').forEach(p => p.setAttribute('d', art)); sh.classList.toggle('picked', !!kind); sh.classList.toggle('open', !/z$/i.test(art));
    const tx = Ink.style('text'), face = InkText.FONTS[tx.font] || InkText.FONTS.sans, let_ = q('text').querySelector('.let'), tile = q('text').querySelector('.tile');   // the letter on its button looks like the text it will type
    const px = tx.size < 0.95 ? 15 : tx.size < 1.3 ? 17.5 : tx.size < 1.9 ? 19 : tx.size < 2.7 ? 20.5 : 22;
    let_.style.cssText = `font:${face[tx.b ? 2 : 1]} ${px}px var(${face[0]})`; let_.setAttribute('y', (12 + 0.36 * px).toFixed(1));
    tile.style.cssText = tx.frame ? `stroke:var(${tx.fcolor || tx.color});stroke-width:${Math.min(3, 1 + tx.frame / 3).toFixed(1)}` : '';
    q('text').setAttribute('aria-pressed', String(t === 'text')); name(q('text'), 'Text', t === 'text' ? 'Text. Click again for its font, size, color and frame' : 'Text: type on the page (Shift+A)');
    name(sh, kind ? `Shapes: ${kind[1].toLowerCase()}` : 'Shapes', kind ? `${kind[1]}${kind[0] === 'poly' ? ` with ${Ink.style('shape').sides} sides` : ''}. Click again for other shapes and colors` : 'Shapes: arrow, rectangle, circle, triangle… (U)');
    const em = Ink.style('er').mode === 'whole' ? 'whole' : 'part', says = em === 'whole' ? 'whole strokes' : 'part of a stroke';
    q('er').querySelector('.ef').setAttribute('d', ER[em]);
    name(q('er'), `Eraser: ${says}`, t === 'eraser' ? `Eraser: removes ${says}. Click again to change that, or its size` : `Eraser: removes ${says} (E). Hold for its options`);
    q('undo').disabled = !Ink.canUndo(); q('redo').disabled = !Ink.canRedo();
    if (q('bar')) { const on = document.querySelector('.lecbar').classList.contains('pin'); q('bar').setAttribute('aria-pressed', String(on)); name(q('bar'), 'Top bar', on ? 'Hide the top bar' : 'Show the top bar, and keep it (titles, Share, Print)'); }
    q('steps').setAttribute('aria-pressed', String(stepReveal)); name(q('steps'), 'Reveal step by step', `Reveal step by step: ${stepReveal ? 'on' : 'off'} (I)`);
    if (pageUnit) { /* no previous, next or number outside the sections */ } else if (!slides) {
      const subs = noteSubs(), at = noteAt(), no = at ? at.dataset.no : sec ? sec.pid : '', n = $('pNum'), dot = no.lastIndexOf('.');
      q('prev').disabled = !at && !nextSec(-1); q('next').disabled = (subs.length ? at === subs[subs.length - 1] : true) && !nextSec(1);
      if (!n.querySelector('input')) {
        n.innerHTML = at ? `<b>${esc(no.slice(0, dot))}</b><span class="sl">.</span><i>${esc(no.slice(dot + 1))}</i>` : `<b>${esc(no)}</b>`;
        n.setAttribute('aria-label', (at ? `Subsection ${no}` : `Section ${no}`) + (subs.length ? '. Activate to type a subsection number' : ''));
      }
    } else q('prev').disabled = cur === 0 && !nextSec(-1);
    if (slides) q('next').disabled = cur >= units.length - 1 && !frags(units[cur] || document.body).some(f => !f.classList.contains('shown')) && !nextSec(1);
    pill.classList.toggle('pinned', !!t || !pmenu.hidden || pill.classList.contains('dragging'));
    if (!pmenu.hidden) {   // as tall as there is room for, then it scrolls (a phone held sideways)
      const r = pill.getBoundingClientRect(), on = c => pill.classList.contains(c);
      pmenu.style.maxHeight = Math.max(120, on('dock-t') ? innerHeight - r.bottom - 16 : on('dock-l') || on('dock-r') ? r.bottom - 8 : r.top - 16) + 'px';
    }
    const onWb = slides && !!(units[cur] && units[cur].classList.contains('wb')), nWb = units.filter(u => u.classList.contains('wb')).length;
    pmenu.querySelector('[data-m="wbdel"]').hidden = !onWb; q('wbdel').hidden = !onWb;
    // what has a button in the toolbar right now, or is in the panel of one (the laser's color, the axes), is not in the menu (instructor, Dec 31, 2026)
    if (!pmenu.hidden) IN_BAR.forEach(([m, p]) => { const b = q(p); pmenu.querySelector(`[data-m="${m}"]`).classList.toggle('inbar', !!b && b.getClientRects().length > 0); });
    const mb = pmenu.querySelector('[data-m="bar"]'); mb.hidden = !slides || !root.classList.contains('fs'); if (!mb.hidden) mb.textContent = document.querySelector('.lecbar').classList.contains('pin') ? 'Hide the top bar' : 'Show the top bar, and keep it';
    const all = pmenu.querySelector('[data-m="wbdelall"]'); all.hidden = !nWb;
    if (!all.classList.contains('armed')) all.textContent = nWb > 1 ? `Delete all ${nWb} added blank pages` : 'Delete the added blank page';
    const here = pmenu.querySelector('[data-m="inksec"]'); here.hidden = !Ink.countBoth(secIds());
    if (!here.classList.contains('armed')) here.textContent = pageUnit ? 'Delete this page’s marks' : 'Delete this section’s marks (notes + slides)'; pmenu.querySelector('[data-m="inkall"]').hidden = !Ink.countBoth(null);
    const fg = pmenu.querySelector('[data-m="finger"]'); fg.hidden = Ink.finger === null; fg.textContent = 'Draw with finger: ' + (Ink.finger ? 'on' : 'off');   // once a stylus has been used; before that a finger always draws
    q('notesview').setAttribute('aria-pressed', String(!slides)); q('slidesview').setAttribute('aria-pressed', String(slides));
    q('full').setAttribute('aria-label', root.classList.contains('fs') ? 'Leave full screen' : 'Full screen');
  }
  // The pill sits at the bottom by default; drag it by its grip (or pick in the ⋯ menu) to dock it at the top, left or right.
  // One place for the notes and the slides.
  const DOCKS = ['b', 't', 'l', 'r'];
  // In the notes: .fold when all the buttons do not fit in one row (or column); then the writing tools show only while in use (.tools).
  // [button, the height up to which it is left out of a column]
  const COLUMN = [['text', 1012], ['snip', 978], ['shape', 944], ['hl', 910], ['clr', 910], ['laser', 846], ['sel', 814], ['er', 780], ['redo', 746], ['theme', 712], ['hide', 680]];
  function layoutPill() {
    const pill = $('sPill'), room = innerHeight - (parseFloat(root.style.getPropertyValue('--topbars')) || 120);
    const tall = innerHeight - (view === 'lecture' && slides ? barRoom() : 0);   // slides: the height a column has below the top bar
    const want = PRES ? 'b' : pill.dataset.dock || 'b', at = 'lr'.includes(want) && (slides ? tall < 674 : room < 562) ? 'b' : want, wide = innerWidth - (view === 'lecture' && navDocked() ? 310 : 0);   // no room for a column
    DOCKS.forEach(x => pill.classList.toggle('dock-' + x, x === at));
    pill.classList.toggle('fold', !slides && ('lr'.includes(at) ? room < (pageUnit ? 616 : 816) : wide < (pageUnit ? 641 : 978)));   // on the other pages it has fewer buttons
    const row = !slides && !pageUnit;   // the row loses "copy a part", which is in the ••• menu too, then light or dark, which is in the maroon bar too
    pill.classList.toggle('snug', row && wide < 1048); pill.classList.toggle('tiny', row && wide < 1014);
    pill.classList.toggle('tools', !!Ink.tool);
    // a column in the slides leaves out what does not fit; those are in the ••• menu
    COLUMN.forEach(([p, h]) => { const b = pill.querySelector(`[data-p="${p}"]`); if (b) b.classList.toggle('nofit', slides && 'lr'.includes(at) && tall <= h); });
  }
  function setDock(d) {
    if (!DOCKS.includes(d)) d = 'b';
    pill.dataset.dock = d;
    if (!pstyle.hidden) openStyle(null);   // it was placed for the old spot
    layoutPill();
    pmenu.querySelectorAll('[data-d]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.d === d)));
    try { localStorage.setItem('entc689-pill-dock', d); } catch (e) { /* ignore */ }
  }
  try { setDock(localStorage.getItem('entc689-pill-dock') || 'b'); } catch (e) { setDock('b'); }
  pmenu.querySelectorAll('[data-d]').forEach(b => b.addEventListener('click', e => { e.stopPropagation(); setDock(b.dataset.d); syncPill(); }));
  (function dragPill() {
    let drag = null;
    const nearest = (x, y) => { const d = { l: x, r: innerWidth - x, t: y, b: innerHeight - y }; return Object.keys(d).reduce((a, k) => (d[k] < d[a] ? k : a), 'b'); };
    pill.addEventListener('pointerdown', e => {
      if (e.button !== 0 || e.target.closest('button, .pmenu, .pn')) return;
      e.preventDefault(); e.stopPropagation();
      drag = { id: e.pointerId, moved: false, x0: e.clientX, y0: e.clientY };
      pill.setPointerCapture(e.pointerId);
    });
    pill.addEventListener('pointermove', e => {
      if (!drag || e.pointerId !== drag.id) return;
      if (!drag.moved && Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < 4) return;
      if (!drag.moved) { drag.moved = true; pmenu.hidden = true; openStyle(null); pill.classList.add('dragging'); syncPill(); }
      pill.style.left = e.clientX + 'px'; pill.style.top = e.clientY + 'px';
    });
    const end = e => {
      if (!drag || e.pointerId !== drag.id) return;
      const moved = drag.moved; drag = null;
      pill.classList.remove('dragging'); pill.style.left = ''; pill.style.top = '';
      if (moved) setDock(nearest(e.clientX, e.clientY));
      syncPill();
    };
    pill.addEventListener('pointerup', end); pill.addEventListener('pointercancel', end);
  })();
  const pact = { prev: () => (slides ? prev() : noteStep(-1)), next: () => (slides ? next() : noteStep(1)), over: () => overview(), notes: () => $('sNotes').click(), steps: () => setStepReveal(!stepReveal), mouse: () => { if (Ink.tool) Ink.setTool(null); if (rulerOn()) Ruler.show(false); },   // back to clicking and scrolling (instructor, Dec 31, 2026)
    pen: () => pickTool('pen'), pencil: () => pickTool('pencil'), hl: () => pickTool('hl'), er: () => pickTool('er'), laser: () => pickTool('laser'),
    toc: () => { if (slides) openOutline(); else if (navIsOpen()) closeSideNav(false); else openSideNav(true, true); },
    wb: () => addWhiteboard(), wbdel: () => confirmClick(q2('wbdel'), Ink.count([units[cur]]) > 0, '', removeWhiteboard), shape: () => {   // the shapes open at once; a click while they show puts the tool away
      if (Ink.tool === 'shape' && !pstyle.hidden && pstyle.dataset.for === 'shape') { openStyle(null); Ink.setTool(null); } else openStyle('shape');
    }, text: () => {   // the same with the text's font, size, color and frame
      if (Ink.tool === 'text' && !pstyle.hidden && pstyle.dataset.for === 'text') { openStyle(null); Ink.setTool(null); } else openStyle('text');
    }, sel: () => toggleTool('select'), snip: () => snip(), undo: () => Ink.undo(), redo: () => Ink.redo(), clr: clearInk, hide: () => { setTools(false, true); $('toolTab').focus({ preventScroll: true }); }, full: () => $('sFull').click(), theme: () => toggleTheme(), slidesview: () => $('mSlides').click(), notesview: () => { location.hash = $('mNotes').getAttribute('href'); },
    more: () => { pmenu.hidden = !pmenu.hidden; pill.querySelector('[data-p="more"]').setAttribute('aria-expanded', String(!pmenu.hidden)); },
    // the slide's own question thread (the same one as its "Ask or comment" button in the notes); an added blank page uses the slide before it
    bar: () => { const b = document.querySelector('.lecbar'); const on = !b.classList.contains('pin'); b.classList.toggle('peek', on); b.classList.toggle('pin', on); b.classList.remove('low'); if (!on) closeMenus(); },
    ask: () => {
      let i = slides ? cur : units.indexOf(hop && noteAt() ? noteAt() : units[unitInView()]);
      while (i > 0 && units[i].classList.contains('wb')) i--;
      if (!slides && units[i] && units[i].classList.contains('chopen')) i++;   // the chapter opener has no thread of its own
      if (units[i]) Feedback.open(units[i]);
    } };
  const q2 = k => pill.querySelector(`[data-p="${k}"]`);
  if (IOS ? PHONE : !root.requestFullscreen) q2('full').classList.add('sonly');   // iPhone: only the slides have a full-window view
  // A folded toolbar unfolds when a tool is taken up, and its button moves away from the finger. For a moment a second tap on
  // the old spot still counts for that tool (k), and the click that ends a hold (k = null) does nothing.
  let swap = null;
  const spot0 = k => { const r = q2(k).getBoundingClientRect(); return [r.left, r.top]; };
  const movedFrom = (k, a) => { const b = spot0(k); return Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) > 8; };
  pill.addEventListener('click', e => {
    const s = swap; swap = null;
    if (!s || !e.detail || performance.now() > s.until || Math.hypot(e.clientX - s.x, e.clientY - s.y) > 26) return;
    e.stopImmediatePropagation(); e.preventDefault();
    if (s.k) { pact[s.k](); syncPill(); }
  }, true);
  pill.querySelectorAll('[data-p]').forEach(b => b.addEventListener('click', e => {
    const k = b.dataset.p, at = OPTS.includes(k) && e.detail ? spot0(k) : null;
    e.stopPropagation(); hidePillTip(); if (!OPTS.includes(k)) openStyle(null); pact[k](); syncPill();
    if (at && Ink.tool && movedFrom(k, at)) swap = { k, x: e.clientX, y: e.clientY, until: performance.now() + 600 };
  }));
  pill.addEventListener('mousedown', e => { if (Ink.typing && !e.target.closest('input')) e.preventDefault(); });   // the text being typed keeps the keyboard while its style is picked
  // Holding a tool's button (or a right click on it) opens its options at once; the click that ends the hold is swallowed.
  OPTS.forEach(k => {
    const b = q2(k); let t = 0, held = false;
    const open = () => { hidePillTip(); if (!pstyle.hidden && pstyle.dataset.for === k) return false; openStyle(k); return true; };
    b.addEventListener('pointerdown', e => {
      held = false; if (e.button !== 0) return;
      const x = e.clientX, y = e.clientY; clearTimeout(t);
      t = setTimeout(() => { const at = spot0(k); held = open(); if (held && movedFrom(k, at)) swap = { k: null, x, y, until: Infinity }; }, 420);   // a slow press while they are open is a click: it closes them
    });
    ['pointerup', 'pointercancel', 'pointerleave'].forEach(x => b.addEventListener(x, () => { clearTimeout(t); if (swap && !swap.k) swap.until = performance.now() + 400; if (held) setTimeout(() => { held = false; }, 300); }));   // no click follows when the finger slid off
    b.addEventListener('click', e => { if (held) { held = false; e.stopImmediatePropagation(); e.preventDefault(); } }, true);
    b.addEventListener('contextmenu', e => { e.preventDefault(); clearTimeout(t); open(); });
  });
  // The ruler (js/ruler.js, loaded on first use): lies over the page until it is put away; the pen draws straight along its edges
  function rulerOn() { return !!window.Ruler && Ruler.on; }
  async function ruler() {
    openStyle(null); pmenu.hidden = true; syncPill();
    if (rulerOn()) { Ruler.show(false); return; }
    const first = !window.Ruler;
    if (first && !await loadScript('js/ruler.js')) { toast('The ruler could not be loaded. Check your connection.', 4000); return; }
    if (!mayDraw()) return;   // left while it loaded
    if (!['pen', 'pencil', 'hl', 'shape'].includes(Ink.tool)) Ink.setTool(Ink.writer);
    Ruler.show(true, { onChange: on => Ink.configure({ rule: on ? Ruler : null }) });
    if (first) toast('Start a line at an edge of the ruler and it runs straight along it. Drag the ruler to move it, or its round handle to turn it.', 6000);
  }
  // Coordinate axes (instructor, Dec 2026): two of the shapes, reached from beside the ruler too. Again while they are in use: put away.
  function drawAxes() {
    const on = /^axes/.test(Ink.style('shape').kind);
    pmenu.hidden = true;
    if (on && Ink.tool === 'shape') { openStyle(null); Ink.setTool(null); return; }
    if (!on) Ink.setStyle('shape', { kind: 'axes' });
    openStyle(null); openStyle('shape');
  }
  // Copy part of the page as a picture (js/snip.js, with the picture maker of js/slide-pdf.js; both loaded on first use)
  async function snip() {
    openStyle(null); pmenu.hidden = true;
    if (window.Snip) { if (Snip.on) { Snip.stop(); return; } }
    else if (!await loadScript('js/slide-pdf.js') || !await loadScript('js/snip.js')) { toast('The copy tool could not be loaded. Check your connection.', 4000); return; }
    const u = slides && units[cur], b = q2('snip'), place = sec && view === 'lecture' ? sec.pid + ' ' + sec.title + (u ? ' slide ' + (cur + 1) : '') : 'ML to Gen AI';
    b.setAttribute('aria-pressed', 'true');
    Snip.start({ whole: u && u.closest('.chap'), wholeName: u ? 'Whole slide' : 'Everything on screen', name: place.replace(/[^\w. -]+/g, ''), onPicture: (blob, w, h) => holdPic(blob, w, h),
      where: `<br>Or onto any page or slide here: ${matchMedia('(pointer: coarse)').matches ? '' : PASTE + ', or '}“Paste what you copied” in the toolbar’s ••• menu.`, onEnd: () => b.setAttribute('aria-pressed', 'false') });
  }
  /* ===== pasting onto the notes and slides (instructor, Dec 2026): marks, a part of a page copied with the tool above, or a
     picture from anywhere else. What was copied here is kept here (Ink.marks), so it can be pasted without asking the browser
     for the clipboard; once the window has been left, the clipboard may hold something newer and goes first. ===== */
  const PASTE = /Mac|iP(hone|ad)/.test(navigator.platform) ? '⌘V' : 'Ctrl+V';
  let leftAt = 0, pasteT = 0;
  window.addEventListener('blur', () => (leftAt = Date.now()));
  document.addEventListener('visibilitychange', () => { if (document.hidden) leftAt = Date.now(); });
  const ownCopy = () => MARKS.held() > 0 && MARKS.heldAt() > leftAt;
  const holdPic = (blob, w, h) => MARKS.hold(blob, w, h).then(kept => { if (!kept) toast('This browser cannot store pictures: one you paste here is gone when you close the page.', 5000); return true; }, () => false);
  function pasteHeld() {
    const at = sbAt && sbAt.at;   // the empty spot that was tapped, if any
    if (Ink.tool !== 'select') Ink.setTool('select');
    if (MARKS.paste(at)) tipOnce('entc689-paste-tip', 'Drag it where you want it. A corner resizes it, the round handle turns it. The Select marks tool picks it up again.');
  }
  const pastePic = blob => holdPic(blob).then(ok => (ok ? pasteHeld() : toast('This picture could not be read.', 3000)));
  const PICTYPE = /^image\/(png|jpeg|webp|gif|bmp)$/, typing = t => t && t.closest && t.closest('input, textarea, select, [contenteditable]');
  document.addEventListener('paste', e => {
    clearTimeout(pasteT);
    if (!mayDraw() || e.defaultPrevented || typing(e.target) || !$('search').hidden) return;
    const f = [...((e.clipboardData && e.clipboardData.items) || [])].find(i => i.kind === 'file' && PICTYPE.test(i.type)), blob = f && !ownCopy() && f.getAsFile();
    if (blob) { e.preventDefault(); pastePic(blob); } else if (ownCopy() || (Ink.tool && MARKS.held())) { e.preventDefault(); pasteHeld(); }
  });
  async function pasteAny() {   // from the menu: the browser may ask before it shows the clipboard
    if (ownCopy()) { pasteHeld(); return; }
    let items = null;
    try { items = await navigator.clipboard.read(); } catch (e) { /* not allowed, or not there */ }
    for (const i of items || []) { const t = i.types.find(x => PICTYPE.test(x)); if (t) { pastePic(await i.getType(t)); return; } }
    if (MARKS.held()) pasteHeld();
    else toast(items ? 'Nothing to paste yet. Copy a part of a page with the camera button, or a picture from anywhere.' : `This browser keeps the clipboard to itself. Press ${PASTE} instead.`, 4000);
  }
  // Hover (or keyboard focus) on a pill control shows its name in a label beside the pill, instead of the browser's slow tooltip.
  // The title moves to data-t while the label shows, and comes back after (the theme button rewrites its title, so read it fresh each time).
  const ptip = document.createElement('span'); ptip.className = 'ptip'; ptip.hidden = true; ptip.setAttribute('aria-hidden', 'true'); pill.appendChild(ptip);
  let tipEl = null;
  function hidePillTip() { ptip.hidden = true; if (tipEl && !tipEl.title && tipEl.dataset.t) tipEl.title = tipEl.dataset.t; tipEl = null; }
  function showPillTip(el) {
    if (tipEl === el) return;
    hidePillTip();
    const t = el.title || el.getAttribute('aria-label'); if (!t || pill.classList.contains('dragging') || !pmenu.hidden || !pstyle.hidden) return;
    tipEl = el; if (el.title) { el.dataset.t = el.title; el.title = ''; }
    ptip.textContent = t; ptip.hidden = false;
    const pr = pill.getBoundingClientRect(), r = el.getBoundingClientRect(), w = ptip.offsetWidth, h = ptip.offsetHeight, gap = 10;
    const d = ['dock-t', 'dock-l', 'dock-r'].find(c => pill.classList.contains(c)) || 'dock-b';
    let x, y;
    if (d === 'dock-b' || d === 'dock-t') {
      x = r.left + r.width / 2 - w / 2; x = Math.max(6, Math.min(innerWidth - w - 6, x)) - pr.left;
      y = d === 'dock-b' ? -h - gap : pr.height + gap;
    } else {
      y = r.top + r.height / 2 - h / 2 - pr.top;
      x = d === 'dock-l' ? pr.width + gap : -w - gap;
    }
    ptip.style.left = x + 'px'; ptip.style.top = y + 'px';
  }
  const tipTarget = e => e.target.closest && e.target.closest('#sPill > button, #sPill .pinks > button, #sPill > .pn, #sPill > .pgrip');
  pill.addEventListener('pointerover', e => { if (e.pointerType === 'touch') return; const el = tipTarget(e); if (el) showPillTip(el); });
  pill.addEventListener('pointerout', e => { const el = tipTarget(e); if (el && el === tipEl && !el.contains(e.relatedTarget)) hidePillTip(); });
  pill.addEventListener('focusin', e => { const el = tipTarget(e); if (el && el.matches(':focus-visible')) showPillTip(el); });
  pill.addEventListener('focusout', hidePillTip);
  pill.addEventListener('pointerdown', hidePillTip);
  // Click (or Enter on) a slide counter (the pill's or the top bar's) to type a slide number; Enter jumps there,
  // Esc or clicking away cancels. In the notes: the last part of the subsection number.
  function editNum(pn) {
    pn = pn || $('pNum');
    if (pn.querySelector('input')) return;
    const notes = !slides, subs = notes ? noteSubs() : null, max = notes ? subs.length : units.length;
    if (!max) return;
    const inp = document.createElement('input');
    inp.type = 'number'; inp.min = 1; inp.max = max; inp.value = notes ? subs.indexOf(noteAt()) + 1 || 1 : cur + 1; inp.inputMode = 'numeric';
    inp.setAttribute('aria-label', notes ? `Go to subsection ${sec.pid}. (1 to ${max})` : `Go to slide (1 to ${max})`);
    pn.textContent = ''; pn.appendChild(inp);
    if (notes) pn.insertAdjacentHTML('afterbegin', `<b>${esc(sec.pid)}</b><span class="sl">.</span>`);
    else pn.insertAdjacentHTML('beforeend', `<span class="sl"> / </span><i>${units.length}</i>`);
    pill.classList.add('pinned'); inp.focus({ preventScroll: true }); inp.select();
    let done = false;
    const finish = go => {
      if (done) return; done = true;
      const v = Math.max(1, Math.min(max, parseInt(inp.value, 10)));
      if (notes) { inp.remove(); if (go && v && !slides) hopTo(subs[v - 1]); else syncPill(); return; }
      if (go && v && v - 1 !== cur) show(v - 1, 'all');
      else show(cur, 'keep');
    };
    inp.addEventListener('keydown', e => { e.stopPropagation(); if (e.key === 'Enter') finish(true); else if (e.key === 'Escape') finish(false); });
    // a phone's number pad has no Return key: its ✓ only leaves the field, so on touch screens leaving it means go
    inp.addEventListener('blur', () => finish(matchMedia('(hover: none)').matches));
  }
  ['pNum'].forEach(id => {
    const n = $(id);
    n.addEventListener('click', e => { e.stopPropagation(); editNum(n); });
    n.addEventListener('keydown', e => { if ((e.key === 'Enter' || e.key === ' ') && e.target === n) { e.preventDefault(); editNum(n); } });
  });
  const tool = n => { const b = document.querySelector(`#toolsMenu [data-tool="${n}"]`); if (b) b.click(); };
  const mact = { bar: () => pact.bar(), spk: strip, blank: () => tool('blank'), white: () => tool('white'), spot: () => tool('spot'), timer: () => tool('t2'),
    anytime: () => { document.querySelector('.lecbar').classList.add('peek'); $('sTools').click(); $('tMin').select(); },
    print: () => { if (slides) document.querySelector('.lecbar').classList.add('peek'); $('psBtn').click(); }, top: () => hopTo(null), shape: () => openStyle('shape'), text: () => openStyle('text'), laserst: () => openStyle('laser'), ruler: () => ruler(), axes: () => drawAxes(),
    finger: () => { Ink.setFinger(!Ink.finger); toast(Ink.finger ? 'A finger draws too' : 'Fingers no longer draw, so a resting hand leaves no marks', 3000); }, snip: () => snip(), paste: () => pasteAny(), share: () => shareLink(), cite: () => copyCite(sec, 'text'), tour: () => Tour.start(), theme: () => toggleTheme(), hide: () => setTools(false, true) };
  $('toolTab').onclick = () => { setTools(true); $('sPill').querySelector('[data-p="pen"]').focus({ preventScroll: true }); };
  document.addEventListener('click', e => { const r = e.target.closest && e.target.closest('.show-row'); if (r && r.querySelector('[data-tools]')) setTools(!toolsOn); });   // home page, Contents, and Make it yours (js/design-page.js), which is drawn later
  // One-letter shortcuts can be switched off in this browser, for readers who dictate or press keys by accident
  const KEYSKEY = 'entc689-keys';
  let keysOn = true; try { keysOn = localStorage.getItem(KEYSKEY) !== '0'; } catch (e) { /* storage off */ }
  const keysBtn = () => { const b = pmenu.querySelector('[data-m="keys"]'); b.textContent = 'Letter shortcuts: ' + (keysOn ? 'on' : 'off'); b.setAttribute('aria-pressed', String(keysOn)); };
  mact.keys = () => {
    keysOn = !keysOn; try { localStorage.setItem(KEYSKEY, keysOn ? '1' : '0'); } catch (e) { /* storage off */ }
    keysBtn(); toast(keysOn ? 'Letter shortcuts are on' : 'Letter shortcuts are off. The arrow keys, Space and Esc still work.', 3500);
  };
  keysBtn();
  const mconfirm = {
    wbdel: b => confirmClick(b, Ink.count([units[cur]]) > 0, 'Click again: delete page and drawing', removeWhiteboard),
    wbdelall: b => { const w = units.filter(u => u.classList.contains('wb')); return confirmClick(b, true, `Click again: delete ${w.length === 1 ? 'it' : 'all ' + w.length}${Ink.count(w) ? ' and the drawings' : ''}`, removeAllWhiteboards); },
    inksec: b => deleteMarks(b, secIds()), inkall: b => deleteMarks(b, null)
  };
  // Every mark in the notes and the slides, of this section or of the whole course (instructor, Dec 2026). The first click asks.
  function deleteMarks(b, ids) {
    const n = Ink.countBoth(ids), marks = n === 1 ? '1 mark' : n + ' marks';
    return confirmClick(b, true, `Are you sure? Click again: delete ${marks}`, () => {
      Ink.clearBoth(ids);
      toast(ids && pageUnit ? `Deleted ${marks} from this page. Undo brings ${n === 1 ? 'it' : 'them'} back until you close or reload the page.` : `Deleted ${marks} from the notes and slides${ids ? ' of this section' : ' and all other pages'}. Undo brings ${n === 1 ? 'it' : 'them'} back until you close or reload the page.`, 7000);
    });
  }
  pmenu.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', e => {
    e.stopPropagation();
    if (mconfirm[b.dataset.m]) { if (mconfirm[b.dataset.m](b)) pmenu.hidden = true; syncPill(); return; }
    pmenu.hidden = true; mact[b.dataset.m](); syncPill();
  }));
  document.addEventListener('pointerdown', e => { if (!pstyle.hidden && !pill.contains(e.target)) openStyle(null); if (!pmenu.hidden && !pill.contains(e.target)) { pmenu.hidden = true; syncPill(); } }, true);

  /* ===== keyboard: a key added or changed here also goes into the list (#keyList in index.html) ===== */
  // The list of shortcuts, from any page (? or the ••• menu): the one on its own page (#shortcuts, under Library), shown in a box
  let keyBox = null;
  function keyList() {
    if (!keyBox) {
      keyBox = document.createElement('dialog'); keyBox.className = 'keybox'; keyBox.setAttribute('aria-labelledby', 'keyBoxH');
      keyBox.innerHTML = `<div class="kb-h"><h2 id="keyBoxH">Keyboard shortcuts</h2><button type="button" class="btn">Close</button></div><div class="kb-b" tabindex="0" role="region" aria-labelledby="keyBoxH">${$('keyList').innerHTML}</div>`;
      keyBox.addEventListener('click', e => { if (e.target === keyBox || e.target.closest('.btn')) keyBox.close(); });
      document.body.appendChild(keyBox);
    }
    if (keyBox.open) keyBox.close(); else { keyBox.showModal(); keyBox.querySelector('.kb-b').scrollTop = 0; }
  }
  mact.keylist = keyList;
  // K: the next closed solution on this slide, or on the part of the notes on the screen; when all are open it closes them
  function solutionKey() {
    const top = slides ? 0 : parseFloat(root.style.getPropertyValue('--topbars')) || 0;
    const all = [...(slides ? units[cur] || $('chap') : $('chap')).querySelectorAll('.example')].filter(x => {
      const b = x.querySelector(':scope > .ex-tog'), r = x.getBoundingClientRect();
      return b && b.offsetParent && (slides ? !x.closest('.f:not(.shown)') : r.bottom > top && r.top < innerHeight);
    }), shut = all.find(x => x.classList.contains('closed'));
    if (!all.length) toast(slides ? 'No worked example on this slide' : 'No worked example on the screen', 2000);
    (shut ? [shut] : all).forEach(x => x.querySelector(':scope > .ex-tog').click());
  }
  // With a pen, pencil, highlighter, shape, text or laser in use, 1 to 7 pick its color; - and + its thickness, or the size of the text or the eraser
  function styleKey(k) {
    const t = Ink.tool === 'eraser' ? 'er' : Ink.tool, o = INKS[t]; if (!o) return false;
    const by = o.sizes ? 'size' : 'width';
    if (/^[1-9]$/.test(k) && o.colors && o.colors[k - 1]) Ink.setStyle(t, { color: o.colors[k - 1][0] });
    else if (/^[-+=_]$/.test(k) && (o.widths || o.sizes)) {
      const w = (o.sizes || o.widths).map(x => x[0]), now = Ink.style(t)[by], i = w.reduce((a, x, j) => (Math.abs(x - now) < Math.abs(w[a] - now) ? j : a), 0);
      Ink.setStyle(t, { [by]: w[Math.max(0, Math.min(w.length - 1, i + (/[+=]/.test(k) ? 1 : -1)))] });
    } else return false;
    if (!pstyle.hidden) markStyle();
    return true;
  }
  document.addEventListener('keydown', e => {
    const tgt = e.target;
    if (keyBox && keyBox.open) {   // its keys stay in it; Escape or ? closes it
      if ((e.key === 'Escape' || e.key === '?') && !e.metaKey && !e.ctrlKey) { e.preventDefault(); keyBox.close(); }
      return;
    }
    if (tgt && tgt.closest && tgt.closest('input, textarea, select, [contenteditable]')) return;
    if (e.altKey) return;
    const k = e.key;
    if (!keysOn && k.length === 1 && k !== ' ' && !e.metaKey && !e.ctrlKey) return;   // letters and signs, switched off in the ••• menu; arrows, Space, Escape and Ctrl or Cmd keys still work
    // Space on a control reached with the keyboard presses it, not the next slide; after a mouse click on a button Space still turns the slide
    if (k === ' ' && tgt && tgt.closest && tgt.closest('.pswitch, button:focus-visible, [role=button]:focus-visible, [role=link]:focus-visible, summary:focus-visible, audio, video')) return;
    if (k === '/' && !e.metaKey && !e.ctrlKey) { e.preventDefault(); openSearch(); return; }
    if (k === '?' && !e.metaKey && !e.ctrlKey && $('search').hidden) { e.preventDefault(); keyList(); return; }   // on every page, like the next one
    if ((k === 'h' || k === 'H') && e.shiftKey && mayDraw() && !PRES && !e.metaKey && !e.ctrlKey && $('search').hidden) { e.preventDefault(); setTools(!toolsOn, true); return; }   // the toolbar, on every page
    if ((k === 'r' || k === 'R') && e.shiftKey && mayDraw() && !e.metaKey && !e.ctrlKey && $('search').hidden) { e.preventDefault(); if (toolsOn || PRES) ruler(); return; }
    if ((k === 'r' || k === 'R') && !e.metaKey && !e.ctrlKey && $('search').hidden) { e.preventDefault(); snip(); return; }
    if (!mayDraw() || !$('search').hidden || (pageUnit && e.defaultPrevented)) return;   // a lab's own key goes first
    if ((e.metaKey || e.ctrlKey) && /^[zy]$/i.test(k)) { e.preventDefault(); if (e.shiftKey || /y/i.test(k)) Ink.redo(); else Ink.undo(); return; }
    // the marks picked with the select tool, or the shape that has the handles; the browser keeps these keys when none are, or when text is selected
    const picked = Ink.tool && MARKS.info(), low = k.toLowerCase();
    if ((e.metaKey || e.ctrlKey) && low === 'g' && picked && (picked.n > 1 || picked.ungroup)) { e.preventDefault(); sact[e.shiftKey ? 'ungroup' : 'group'](); return; }   // not the browser's Find again
    if ((e.metaKey || e.ctrlKey) && !e.shiftKey && Ink.tool && String(getSelection()) === '') {
      const go = picked && { c: 'copy', x: 'cut', d: 'duplicate' }[low] || (low === 'a' && Ink.tool === 'select' ? 'all' : '');
      if (go) { e.preventDefault(); sact[go](); return; }
    }
    // the browser's own paste event follows and has the clipboard; a browser that sends none here still pastes what was copied here
    if ((e.metaKey || e.ctrlKey) && !e.shiftKey && low === 'v') { clearTimeout(pasteT); if (ownCopy() || (Ink.tool && MARKS.held())) pasteT = setTimeout(pasteHeld, 300); return; }
    if (e.metaKey || e.ctrlKey) return;
    if (picked && (k === 'Delete' || k === 'Backspace')) { e.preventDefault(); sact.remove(); return; }
    if (k === 'Escape' && sbar && !sbar.hidden && !picked) { selBar(null); return; }
    if (k === 'Escape' && (!pstyle.hidden || !pmenu.hidden)) { openStyle(null); pmenu.hidden = true; syncPill(); return; }
    if (k === 'Escape' && (!$('over').hidden || $('oDrawer').classList.contains('open'))) { overview(false); openOutline(false); return; }
    if (k === 'Escape' && root.classList.contains('fs') && !document.fullscreenElement) { setFs(false); return; }
    if (pageUnit && /^[fkvjqm]$/i.test(k)) return;   // keys that belong to a section
    if (!toolsOn && !PRES && (/^[pgheusxcyz]$/i.test(k) || (e.shiftKey && /^[ag]$/i.test(k)))) return;   // the toolbar is hidden, so nothing would show which tool is in use
    if (e.shiftKey && !pageUnit && !e.defaultPrevented && (k === 'ArrowRight' || k === 'ArrowLeft') && String(getSelection()) === '') {   // the start of the next or the previous section, in the notes and the slides
      const s = nextSec(k === 'ArrowRight' ? 1 : -1);
      e.preventDefault(); if (!s) return;
      if (slides) { try { sessionStorage.setItem('slide-' + s.pid, '0'); } catch (err) { /* ignore */ } }
      location.hash = secHash(s, slides); return;
    }
    if (styleKey(k)) { e.preventDefault(); return; }
    if ((k === 'a' || k === 'A') && e.shiftKey) { e.preventDefault(); pact.text(); syncPill(); return; }
    if ((k === 'g' || k === 'G') && e.shiftKey) { e.preventDefault(); drawAxes(); syncPill(); return; }
    if (k === 'Enter' && (Ink.tool === 'text' || (picked && picked.words)) && !(tgt && tgt.closest && tgt.closest('button, a, [role="button"]'))) { e.preventDefault(); openStyle(null); Ink.typeHere(); return; }   // text without a mouse
    if (slides) {
      if (k === 'm' || k === 'M') return openOutline();
      if (k === 'ArrowRight' || k === 'PageDown' || k === ' ') { e.preventDefault(); next(); return; }
      if (k === 'ArrowLeft' || k === 'PageUp') { e.preventDefault(); prev(); return; }
      if (k === 'Home' || k === 'End') { e.preventDefault(); show(k === 'Home' ? 0 : units.length - 1, 'all'); return; }
      if (k === 'n' || k === 'N') return $('sNotes').click();
      if (k === 'a' || k === 'A') return addWhiteboard();
      if (k === 'o' || k === 'O') return overview();
      if (k === 'b' || k === 'B' || k === '.') return toggleBlank(false);
      if (k === 'w' || k === 'W') return toggleBlank(true);
      if (k === 'l' || k === 'L') return toggleSpot();
      if ((k === 't' || k === 'T') && e.shiftKey) { e.preventDefault(); return mact.anytime(); }
      if (k === 't' || k === 'T') return startTimer(timerEl.hidden ? 2 : 0);
      if (k === 'i' || k === 'I') { setStepReveal(!stepReveal); toast('Reveal step by step is ' + (stepReveal ? 'on' : 'off'), 2000); return; }
    } else {   // the Contents panel of the notes
      if (k === 'm' || k === 'M') return navIsOpen() ? closeSideNav(true) : openSideNav(true, true);
      if (k === 'Escape' && navIsOpen() && !navDocked()) return closeSideNav(true);
    }
    if (k === 'p' || k === 'P') toggleTool('pen');
    else if (k === 'g' || k === 'G') toggleTool('pencil');   // G for graphite
    else if (k === 'f' || k === 'F') { if (!PRES) $('sFull').click(); }
    else if (k === 'd' || k === 'D') toggleTheme();
    else if (k === 'h' || k === 'H') toggleTool('hl');
    else if (k === 'e' || k === 'E') toggleTool('eraser');
    else if (k === 's' || k === 'S') toggleTool('select');
    else if (k === 'u' || k === 'U') { pact.shape(); syncPill(); }
    else if (k === 'x' || k === 'X') toggleTool('laser');
    else if (k === 'y' || k === 'Y') Ink.redo();
    else if (k === 'z' || k === 'Z') Ink.undo();
    else if (k === 'c' || k === 'C') clearInk();
    else if (k === 'k' || k === 'K') solutionKey();
    else if (k === 'v' || k === 'V') { const h = $(slides ? 'mNotes' : 'mSlides').getAttribute('href'); if (h && !PRES) location.hash = h; }   // the presenter window shows slides and nothing else
    else if (k === 'j' || k === 'J') { e.preventDefault(); editNum(); }   // the field it opens must not get the letter
    else if (k === 'q' || k === 'Q') { e.preventDefault(); pact.ask(); }
    else if (k === 'Escape') { if (!blank.hidden) blank.hidden = true; else if (!spot.hidden) spot.hidden = true; else if (Ink.deselect()) return; else if (Ink.tool) Ink.setTool(null); else if (rulerOn()) Ruler.show(false); }
  });

  /* ===== feedback ===== */
  Feedback.onChange(() => { if (view === 'feedback') Feedback.renderPage($('v-feedback'), feedbackChapters()); });
  Feedback.connect();

  /* ===== redraw plumbing ===== */
  let rT = 0;
  window.addEventListener('resize', () => { if (!pstyle.hidden) openStyle(null); clearTimeout(rT); rT = setTimeout(() => { setTopBars(); syncPill(); if (slides) { sizeStage(); fitSlide(units[cur]); } if (view === 'lecture') redrawIn($('chap')); Ink.redrawAll(); }, 60); });
  G.onTheme(() => setTimeout(() => { redrawIn(document.body); Ink.redrawAll(); }, 40));

  /* ===== light / dark switch: the choice is kept in this browser; landing back on the system's theme clears it, so the page follows the system again ===== */
  const TKEY = 'entc689-theme', sysDark = matchMedia('(prefers-color-scheme: dark)');
  const isDark = () => (document.documentElement.dataset.theme || (sysDark.matches ? 'dark' : 'light')) === 'dark';
  function syncTheme() {
    const d = isDark(), next = d ? 'light' : 'dark', lbl = `Switch to ${next} theme`;
    document.documentElement.classList.toggle('is-dark', d);
    const b = $('themeBtn'); if (b) { b.setAttribute('aria-label', lbl); b.title = lbl; }
    const pt = document.querySelector('#sPill [data-p="theme"]'); if (pt) { pt.setAttribute('aria-label', lbl); pt.title = `${lbl} (D)`; }
  }
  function toggleTheme() {
    const next = isDark() ? 'light' : 'dark', follow = next === (sysDark.matches ? 'dark' : 'light');
    if (follow) delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = next;
    try { if (follow) localStorage.removeItem(TKEY); else localStorage.setItem(TKEY, next); } catch (e) { /* storage unavailable */ }
    syncTheme();
  }
  $('themeBtn').addEventListener('click', toggleTheme);
  addEventListener('storage', e => {   // light or dark, chosen in another window of the site: the slides and the presenter window stay alike
    if (e.key !== TKEY) return;
    if (e.newValue) document.documentElement.dataset.theme = e.newValue; else delete document.documentElement.dataset.theme;
    syncTheme();
  });
  // "Library" in the header: opens on a click, closes on a choice, a click elsewhere or Esc
  const lib = $('navLib'), libBtn = lib.querySelector('.lib-btn');
  const setLib = open => { lib.classList.toggle('open', open); libBtn.setAttribute('aria-expanded', String(open)); };
  libBtn.addEventListener('click', () => setLib(!lib.classList.contains('open')));
  lib.addEventListener('click', e => { if (e.target.closest('a')) setLib(false); });
  document.addEventListener('pointerdown', e => { if (!lib.contains(e.target)) setLib(false); });
  lib.addEventListener('focusout', e => { if (e.relatedTarget && !lib.contains(e.relatedTarget)) setLib(false); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && lib.classList.contains('open')) { setLib(false); libBtn.focus(); } });
  // menu button: below 1000 px (where the links no longer fit in one row) they fold into a Menu button
  const appbar = document.querySelector('.appbar'), navBtn = $('navBtn');
  const setNav = open => { appbar.classList.toggle('nav-open', open); navBtn.setAttribute('aria-expanded', String(open)); };
  navBtn.addEventListener('click', e => { e.stopPropagation(); setNav(!appbar.classList.contains('nav-open')); });
  appbar.querySelector('nav').addEventListener('click', e => { if (e.target.closest('a')) setNav(false); });
  document.addEventListener('click', e => { if (!appbar.contains(e.target)) setNav(false); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && appbar.classList.contains('nav-open')) { setNav(false); navBtn.focus(); } });
  sysDark.addEventListener ? sysDark.addEventListener('change', syncTheme) : sysDark.addListener(syncTheme);
  syncTheme();
  // A canvas does not repaint itself when its font arrives, so load the usual weights now and redraw after every font that comes in.
  if (document.fonts && document.fonts.ready) {
    let fT = 0;
    const fontsIn = () => { clearTimeout(fT); fT = setTimeout(() => { if (slides) sizeStage(); redrawIn(document.body); }, 30); };
    document.fonts.ready.then(fontsIn);
    if (document.fonts.addEventListener) document.fonts.addEventListener('loadingdone', fontsIn);
    ['400', '600', '700', '800', 'italic 400'].forEach(w => document.fonts.load(`${w} 16px "Noto UI"`).catch(() => { /* offline: the next font in the list is used */ }));
  }

  // Hooks for the automated audit (tools/audit.js): no effect on normal use.
  window.CourseDebug = { plan: PLAN, ready: READY, units: () => units, show, slidesOn: () => slides, instances };
  route();
})();
