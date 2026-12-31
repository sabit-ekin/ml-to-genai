/* The welcome (instructor, Dec 31, 2026): the World of neurons (js/play/world.js) greets someone who opens the home page for the
   first time in this browser. "Enter the world" goes in, "Skip to the course" and the world's own exit lead to the home page, and only
   then is the site tour offered. The button on the home page, or the address …/#welcome, opens it again at any time.
   A link to a section, a lab or any other page never meets it. Loaded after tour.js (which knows who is new) and before app.js. */
(function () {
  const KEY = 'entc689-welcome', root = document.documentElement, $ = (s, r) => (r || document).querySelector(s);
  const get = () => { try { return localStorage.getItem(KEY); } catch (e) { return 'unknown'; } };   // no storage: never by itself, or it would come back every time
  const put = () => { try { localStorage.setItem(KEY, 'seen'); } catch (e) { /* storage unavailable */ } };
  const atHome = () => /^(#\/?(home)?)?$/.test(location.hash), asked = () => /^#\/?welcome$/.test(location.hash);
  const canDraw = () => { try { const g = document.createElement('canvas').getContext('webgl2'); if (!g) return false; const x = g.getExtension('WEBGL_lose_context'); if (x) x.loseContext(); return true; } catch (e) { return false; } };
  const robot = /bot|crawl|spider|slurp|lighthouse|preview/i.test(navigator.userAgent), frugal = !!(navigator.connection && navigator.connection.saveData);   // search engines read the page itself
  let box = null, inst = null, world = null, want = false, off = [], back = null;
  const Welcome = (window.Welcome = { on: false, open, close });

  function css() {
    if ($('#welcome-style')) return;
    const s = document.createElement('style'); s.id = 'welcome-style'; s.textContent = `
.welc{position:fixed;inset:0;z-index:60;background:#05060d;color:#fff;overflow:hidden;outline:none;transition:opacity .5s}.welc.bye{opacity:0;pointer-events:none}
html.welcoming,html.welcoming body{overflow:hidden}
.welc .welc-w,.welc .welc-w .wo:not(.wo-full){position:absolute;inset:0;height:auto;min-height:0;border-radius:0}.welc .wo-intro{display:none}
.welc-t{position:absolute;inset:0;z-index:2;display:grid;place-content:safe end center;justify-items:center;text-align:center;overflow:auto;padding:1.2em max(1.2em,env(safe-area-inset-right)) max(1.2em,env(safe-area-inset-bottom)) max(1.2em,env(safe-area-inset-left));background:linear-gradient(to top,rgba(3,4,10,.92),rgba(3,4,10,.72) 26%,rgba(3,4,10,.3) 44%,transparent 60%);transition:opacity .7s,visibility 0s .7s}
.welc.in .welc-t{opacity:0;visibility:hidden;pointer-events:none}
.welc-t .k{margin:0 0 .8em;font:600 clamp(13px,1.25vw,18px)/1.4 var(--ui);color:#e6ebf7;text-shadow:0 0 12px #000}.welc-t .k>*{display:block}.welc-t .k b{margin:.1em 0;font-weight:700;font-size:1.28em;line-height:1.3;color:#fff;text-wrap:balance}
.welc-t h1{margin:0;font:600 clamp(36px,5.6vw,80px)/1 var(--head);letter-spacing:.05em;text-transform:uppercase;color:#fff;text-shadow:0 0 34px rgba(70,140,255,.75),0 0 90px rgba(140,80,255,.5)}
.welc-t .p{margin:.7em 0 1.1em;max-width:44em;font:400 clamp(15px,1.5vw,19px)/1.5 var(--ui);color:#e6ebf7;text-shadow:0 0 12px #000}
.welc-t .p strong{font-weight:800;color:#ffd166}
.welc-t .b{display:flex;flex-wrap:wrap;gap:12px;justify-content:center}.welc-t button{font:600 16px/1.2 var(--ui);padding:.85em 1.6em;border-radius:8px;cursor:pointer;color:#fff;background:rgba(8,10,18,.6);border:1.5px solid rgba(255,255,255,.55)}.welc-t button:hover{border-color:#fff}
.welc-t button.go{background:#7a1a1a;border-color:#c26a5a;box-shadow:0 0 30px rgba(255,120,70,.35)}.welc-t button.go:hover{background:#94302f}.welc-t button:focus-visible{outline:3px solid #7cb0ff;outline-offset:3px}.welc-t button[hidden]{display:none}
.welc-t .s{margin:.9em 0 .4em;font:400 13.5px/1.5 var(--ui);color:#cfd8ee;text-shadow:0 0 10px #000}
@media (max-width:480px) and (max-height:640px){.welc-t{background:rgba(3,4,10,.66)}}
@media (max-height:500px){.welc-t{place-content:safe center;background:radial-gradient(ellipse at center,rgba(3,4,10,.68),rgba(3,4,10,.34) 62%,rgba(3,4,10,.12))}.welc-t h1{font-size:clamp(30px,6vw,48px)}.welc-t .k{margin-bottom:.5em}.welc-t .p{margin:.6em 0 .9em;font-size:15px}.welc-t .s{margin-top:.7em}}
@media (prefers-reduced-motion:reduce){.welc,.welc-t{transition:none}}`;
    document.head.appendChild(s);
  }

  // again: opened with the button or #welcome, so there is nothing to skip
  function open(again) {
    if (Welcome.on || (window.Tour && Tour.on)) return;
    if (!canDraw()) { location.hash = 'play-world'; return; }   // asked for, but this browser cannot draw it: the lab says what to do
    css(); Welcome.on = true; want = false; world = inst = null; back = document.activeElement;
    box = document.createElement('div'); box.className = 'welc'; box.tabIndex = -1; box.setAttribute('role', 'dialog'); box.setAttribute('aria-modal', 'true'); box.setAttribute('aria-label', 'Welcome: World of neurons');
    box.innerHTML = `<div class="welc-w"></div><div class="welc-t"><p class="k"><span>Welcome to</span> <b>From Classical Machine Learning to Modern (Generative) AI</b> <span>by Sabit Ekin</span></p><h1>World of neurons</h1><p class="p">This is a <strong>working</strong> artificial neural network, and you can walk around in it. Ride a signal through a connection, step inside a neuron and watch a decision being made.</p><div class="b"><button type="button" class="go">Enter the world</button><button type="button" class="no">${again ? 'Back' : 'Skip'} to the course</button></div><p class="s">${again ? '' : 'You can come back at any time with “World of neurons” on the home page.'}</p></div>`;
    $('.go', box).onclick = enter; $('.no', box).onclick = () => close();
    document.body.appendChild(box); root.classList.add('welcoming');
    off = [...document.body.children].filter(e => e !== box && e.id !== 'search' && !e.inert && !/^(SCRIPT|STYLE)$/.test(e.tagName)); off.forEach(e => { e.inert = true; });   // the page behind is out of reach, also for a screen reader
    box.focus({ preventScroll: true });
    if (document.readyState === 'complete') load(box); else window.addEventListener('load', () => load(box), { once: true });   // the course page first
  }
  // the world behind the title; the title and both buttons are there from the start
  async function load(b) {
    let ok = !!window.siteScript;
    for (const f of ['js/play/pgmath.js', 'js/play/core.js', 'js/play/vaegan-digits.js', 'js/play/world-gl.js', 'js/play/world-scene.js', 'js/play/world-algo.js', 'js/play/world.js']) ok = ok && await window.siteScript(f);
    if (box !== b) return;   // skipped meanwhile
    const w = $('.welc-w', b);
    if (ok) try { inst = PG.mount('world', w, { slug: 'world', params: {}, home: () => close(), save() {}, about() {}, share() {} }); world = $('.wo', w)._world; } catch (e) { console.error(e); }
    if (!world) { const g = $('.go', b); g.hidden = true; $('.s', b).textContent = 'The world could not be loaded. You can try again later from the home page.'; $('.no', b).classList.add('go'); return; }
    if (want) enter();
  }
  function enter() {
    put(); want = true;
    if (!world) { const g = $('.go', box); g.textContent = 'One moment…'; return; }
    box.classList.add('in'); world.enter(true, true);
  }
  // to = false: the visitor has gone to another page, so nothing is moved
  function close(to) {
    if (!Welcome.on) return; put(); Welcome.on = false;
    const b = box, i = inst; box = inst = world = null; root.classList.remove('welcoming', 'wo-lock'); off.forEach(e => { e.inert = false; }); off = [];
    b.classList.add('bye'); b.inert = true;
    setTimeout(() => { try { if (i && i.destroy) i.destroy(); } catch (e) { console.error(e); } b.remove(); }, 520);
    if (to === false) return;
    window.scrollTo({ top: 0, behavior: 'instant' });
    const f = back && back !== document.body && back.isConnected ? back : null; if (f) f.focus({ preventScroll: true });
    if (window.Tour && Tour.offerNew) setTimeout(Tour.offerNew, 1500);
  }

  // on the title: Esc skips, and the site's own keys rest
  window.addEventListener('keydown', e => {
    if (!box || box.classList.contains('in')) return;
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); } else if (!e.metaKey && !e.ctrlKey && !e.altKey && e.key !== 'Tab') e.stopPropagation();
  }, true);
  document.addEventListener('click', e => { const a = e.target.closest && e.target.closest('a[href="#welcome"]'); if (a && !e.metaKey && !e.ctrlKey && !e.shiftKey) { e.preventDefault(); open(true); } });
  window.addEventListener('hashchange', () => { if (asked()) { history.replaceState(null, '', '#home'); open(true); } else if (Welcome.on && !atHome()) close(false); });
  if (asked()) { history.replaceState(null, '', '#home'); open(true); }
  else if (atHome() && window.Tour && Tour.isNew && !get() && !robot && !frugal && canDraw()) open();
})();
