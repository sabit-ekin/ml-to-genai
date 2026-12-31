/* Playgrounds · World of neurons: a trained-in-your-browser network as a place to travel in. The network is world-algo.js, the places are
   world-scene.js, the picture is world-gl.js; this file is the camera, the journeys, the controls and the words.

   Where you are: V = { lev: 'world' | 'layer' | 'neuron' | 'inside' | 'ride', l, j }. go() travels there, ride() flies through a connection.
   The page can fill the window (class wo-full); nothing here uses the browser's own full screen (it ends on a swipe on the iPad). */
(function () {
  'use strict';
  const A = window.PGA.world, S3 = window.WorldScene, F = (v, d) => PG.fmt(v, d == null ? 2 : d), esc = PG.esc;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), mix = (a, b, t) => a + (b - a) * t, mix3 = (a, b, t) => [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)];
  const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }, ease = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2), PI = Math.PI;
  const el = PG.el, STEPS = 500, DEFAULTS = { lr: 0.002, act: 'relu', size: 'small' };
  const LINKED = ['go', 'tr', 'd', 'nz', 'act', 'lr', 'ws', 'sh', 'ln', 'mx'];   // a link with one of these and no size is from the time when 72 · 48 · 28 was the default
  const SIZES = { small: ['24 · 16', [24, 16]], deep: ['72 · 48 · 28', [72, 48, 28]], wide: ['120 · 64', [120, 64]], tiny: ['4 · 4', [4, 4]] };
  const RATES = { 0.0003: 'Slow (0.0003)', 0.002: 'Good (0.002)', 0.1: 'Far too fast (0.1)' };
  // Modes that live in files of their own (js/play/<f>.js), loaded when first opened. Each file sets window.WorldMods[id] = ctx => mod;
  // what a mod can offer and what ctx holds stands below at "guests". tool: runs on top of the other modes. xr: only where a headset is possible
  const MODS = {
    fool: { t: 'Fool the network', s: 'Change a few pixels until the answer flips', g: 'Experiments', f: ['world-fool-algo', 'world-fool'] },
    time: { t: 'Watch it grow', s: 'Slide through the training, from random to trained', g: 'Experiments', f: ['world-time'] },
    duo: { t: 'Two worlds', s: 'The same digit in two different networks', g: 'Experiments', f: ['world-duo'] },
    conv: { t: 'Convolutional network', s: 'Small filters slide over the picture', g: 'Other worlds', bar: true, f: ['world-conv-algo', 'world-conv'] },
    words: { t: 'Transformer', s: 'From a text to its next word, stage by stage', g: 'Other worlds', bar: true, f: ['gpt-weights', 'gpt-algo', 'world-words'] },
    tour: { t: 'Class tour', s: 'Save your own stops and notes, then present them', g: 'For class', f: ['world-tour'], tool: true },
    vr: { t: 'Enter with a headset', s: 'Stand inside the network', g: 'For class', f: ['world-vr'], tool: true, xr: true },
  };
  const loads = {}, addScript = f => loads[f] || (loads[f] = new Promise(res => { const s = document.createElement('script'); s.src = `js/play/${f}.js?v=${window.SITE_VERSION || ''}`; s.onload = () => res(true); s.onerror = () => { delete loads[f]; s.remove(); res(false); }; document.head.appendChild(s); }));
  const IC = {
    out: '<path d="M9 5H5v14h14v-4M13 5h6v6M19 5l-8 8"/>', full: '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>', sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M5 19l2-2M17 7l2-2"/>', moon: '<path d="M20 14.500A8.500 8.500 0 0 1 9.500 4a8.500 8.500 0 1 0 10.500 10.500z"/>',
    snd: '<path d="M4 9v6h4l5 4V5L8 9zM16.500 9a4 4 0 0 1 0 6M19 6.500a8 8 0 0 1 0 11"/>', mute: '<path d="M4 9v6h4l5 4V5L8 9zM17 9l5 6M22 9l-5 6"/>', eye: '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>', deck: '<path d="M4 6h10M18 6h2M4 12h3M11 12h9M4 18h11M19 18h1"/><circle cx="16" cy="6" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="17" cy="18" r="2"/>', x: '<path d="M6 6l12 12M18 6L6 18"/>', info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.500v.5"/>'
  };
  const ico = k => `<svg viewBox="0 0 24 24" aria-hidden="true">${IC[k]}</svg>`;
  const DARK = '--maroon:#7a1a1a;--maroon-ink:#f0b0b0;--maroon-2:#94302f;--on-maroon:#fff;--bg:#080a12;--surface:#141826;--sunk:#1d2233;--ink:#eef1f8;--ink-2:#aeb6c8;--line:#333b52;--good:#7bd389;--warn:#f3b46a;--p-blue:#7cb0ff;--p-teal:#4fd1c5;--p-gold:#f2c94c;--p-green:#7bd389;--p-purple:#b794f6;--p-orange:#ff9f5a;--p-rose:#f783ac;--p-slate:#a7b3c4;color-scheme:dark';
  const LIGHT = '--maroon:#500000;--maroon-ink:#500000;--maroon-2:#732f2f;--on-maroon:#fff;--bg:#eef1f7;--surface:#ffffff;--sunk:#eef0f5;--ink:#1d1b1b;--ink-2:#565c68;--line:#d3d7e0;--good:#2e7d32;--warn:#b45309;--p-blue:#2563eb;--p-teal:#0f8f84;--p-gold:#a87200;--p-green:#2f8a3c;--p-purple:#7c3aed;--p-orange:#e0580c;--p-rose:#d6336c;--p-slate:#475569;color-scheme:light';
  function css() {
    if (document.getElementById('world-style')) return;
    const s = document.createElement('style'); s.id = 'world-style'; s.textContent = `
.wo{${DARK};--glass:color-mix(in srgb,var(--surface) 72%,transparent);--iv:var(--maroon-ink);--iv-fill:var(--maroon);--iv-soft:var(--sunk);position:relative;height:max(34em,calc(100vh - 190px));min-height:34em;background:#05060d;border-radius:14px;overflow:hidden;color:var(--ink);font:400 15px/1.5 var(--ui);isolation:isolate;-webkit-user-select:none;user-select:none}
.wo[data-sky="day"]{${LIGHT};background:#eef1f7}
html.wo-lock .search{z-index:70}.wo.wo-full{position:fixed;inset:0;z-index:60;height:auto;min-height:0;border-radius:0}html.wo-lock,html.wo-lock body{overflow:hidden}
.wo canvas.wo-gl{position:absolute;inset:0;width:100%;height:100%;display:block;cursor:grab;outline:none;touch-action:pan-y pinch-zoom}.wo.wo-full canvas.wo-gl,.wo.wo-live canvas.wo-gl{touch-action:none}.wo canvas.wo-gl.drag{cursor:grabbing}.wo canvas.wo-gl.hit{cursor:pointer}.wo canvas.wo-gl:focus-visible{box-shadow:inset 0 0 0 3px var(--p-blue)}
.wo-labs{position:absolute;inset:0;overflow:hidden;pointer-events:none;z-index:1;transition:opacity .4s}.wo-l{position:absolute;left:0;top:0;will-change:transform;white-space:nowrap;font:600 13px/1.25 var(--ui);color:#fff;text-shadow:0 0 6px rgba(0,0,0,.95),0 0 2px rgba(0,0,0,.9);text-align:center}.wo[data-sky="day"] .wo-l{color:#1b1f2a;text-shadow:0 0 5px #fff,0 0 2px #fff}
.wo-l>span{display:inline-block;transform:translate(-50%,-50%)}.wo-l small{display:block;font:500 11.5px/1.3 var(--ui);opacity:.82}.wo-l.big>span{font:600 19px/1.2 var(--head);letter-spacing:.06em;text-transform:uppercase}.wo-l.big small{font:500 13px/1.3 var(--ui);letter-spacing:0;text-transform:none}
.wo-l.dig>span{font:700 24px/1 var(--ui)}.wo-l.dig small{font:600 12px/1.3 var(--mono)}.wo-l.win>span{font-size:44px;color:var(--p-gold)}
.wo-l.tag>span{background:var(--glass);border:1px solid color-mix(in srgb,var(--c,var(--ink-2)) 70%,transparent);border-radius:8px;padding:.28em .65em;color:var(--ink);text-shadow:none;-webkit-backdrop-filter:blur(8px);backdrop-filter:blur(8px)}.wo-l.tag b{font-family:var(--mono);color:var(--c,var(--ink))}.wo-l.num>span{font:600 12px/1 var(--mono)}
.wo-p{background:var(--glass);-webkit-backdrop-filter:blur(16px) saturate(1.3);backdrop-filter:blur(16px) saturate(1.3);border:1px solid color-mix(in srgb,var(--ink) 14%,transparent);border-radius:14px;box-shadow:0 10px 34px rgba(0,0,0,.28)}
.wo-top{position:absolute;z-index:4;left:12px;right:12px;top:12px;display:flex;gap:10px;align-items:flex-start;pointer-events:none}.wo-top>*{pointer-events:auto}
.wo-modes{display:flex;gap:2px;padding:4px;margin:0 auto}.wo-modes button{font:600 13.5px/1 var(--ui);color:var(--ink);background:none;border:0;border-radius:10px;padding:.72em 1em;cursor:pointer;white-space:nowrap}.wo-modes button:hover{background:color-mix(in srgb,var(--ink) 10%,transparent)}.wo-modes button[aria-pressed="true"]{background:var(--iv-fill);color:var(--on-maroon)}
.wo-tools{display:flex;gap:2px;padding:4px}.wo-tools button{width:36px;height:36px;display:grid;place-items:center;border:0;border-radius:10px;background:none;color:var(--ink);cursor:pointer}.wo-tools button:hover{background:color-mix(in srgb,var(--ink) 12%,transparent)}.wo-tools button[aria-pressed="true"]{color:var(--p-gold)}.wo-tools svg{width:19px;height:19px;fill:none;stroke:currentColor;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round}
.wo-deck,.wo-card{position:absolute;z-index:3;top:70px;max-height:calc(100% - 84px);overflow:auto;scrollbar-width:thin;overscroll-behavior:contain}.wo-deck{left:12px;width:252px;max-height:calc(100% - 190px);padding:12px 14px 14px;display:flex;flex-direction:column;gap:12px}.wo-card{right:12px;width:324px}
.wo-deck,.wo-card{transition:transform .6s cubic-bezier(.3,.8,.3,1),opacity .4s,visibility .4s}@media (min-width:761px){.wo[data-lev="ride"] .wo-deck,.wo[data-lev="inside"]:not(.showdeck) .wo-deck{transform:translateX(-112%);opacity:0;visibility:hidden}.wo[data-lev="ride"] .wo-card,.wo[data-lev="world"]:not(.showcard) .wo-card{transform:translateX(112%);opacity:0;visibility:hidden}}
.wo.cine .wo-top>:not(.wo-tools){opacity:.35;transition:opacity .3s}.wo.cine .wo-top:is(:hover,:focus-within)>*{opacity:1}
/* sound, light, panels and the way out sit on the box at the bottom (the instructor's wish, Dec 31, 2026); phones keep them at the top */
.wo>.wo-tools{position:absolute;z-index:4;left:50%;bottom:calc(var(--cap,130px) + 22px);transform:translateX(-50%)}.wo>.wo-tools button{width:40px;height:38px}.wo>.wo-tools svg{width:21px;height:21px}
.wo-tools button.wo-home{width:auto;padding:0 .9em;font:600 13.5px/1 var(--ui);white-space:nowrap;background:color-mix(in srgb,var(--ink) 14%,transparent)}.wo.noui .wo-deck,.wo.noui .wo-card,.wo.noui .wo-map{display:none}.wo-card.pg-insp{background:var(--glass)}.wo-card .pg-ih{display:none}.wo-card .pg-ib{padding:14px 16px 16px;overflow:visible}.wo-card .pg-ieq{background:color-mix(in srgb,var(--sunk) 70%,transparent)}.wo-card .pg-imini{background:none;height:8.6em}
.wo-deck h3{margin:0 0 .5em;font:600 12px/1.2 var(--head);letter-spacing:.12em;text-transform:uppercase;color:var(--ink-2)}.wo-deck section+section,.wo-deck details{border-top:1px solid color-mix(in srgb,var(--ink) 13%,transparent);padding-top:11px}.wo-deck summary{cursor:pointer;font:600 12px/1.6 var(--head);letter-spacing:.12em;text-transform:uppercase;color:var(--ink-2)}.wo-deck .pg-run{gap:6px}.wo-deck .pg-mt{background:color-mix(in srgb,var(--sunk) 75%,transparent)}.wo-deck .pg-mt b{color:var(--ink)}.wo-deck .ctl{margin-top:8px}
.wo-curve{display:block;width:100%;height:46px;margin-top:8px}.wo-pic{display:grid;grid-template-columns:104px 1fr;gap:10px;align-items:start}.wo-pad{width:104px;height:104px;border-radius:10px;border:1px solid var(--line);background:#05070e;touch-action:none;cursor:crosshair;display:block}.wo-pic .say{font:600 13px/1.35 var(--ui)}.wo-pic .say b{font:700 34px/1 var(--ui);color:var(--p-gold);display:block}.wo-row{display:flex;gap:5px;margin-top:8px;flex-wrap:wrap}.wo .btn{font-size:12.5px;padding:.55em .8em;background:color-mix(in srgb,var(--surface) 80%,transparent);color:var(--ink);border-color:var(--line)}.wo .btn.primary{background:var(--iv-fill);border-color:var(--iv-fill);color:var(--on-maroon)}.wo .btn:hover:not(:disabled){border-color:var(--ink-2)}
.wo-cap{position:absolute;z-index:4;left:50%;bottom:16px;transform:translateX(-50%);width:min(640px,calc(100% - 24px));padding:13px 18px 13px;text-align:left}.wo-cap .k{display:flex;gap:.5em;align-items:center;font:600 12px/1.3 var(--head);letter-spacing:.12em;text-transform:uppercase;color:var(--p-gold)}.wo-cap .k button{font:inherit;letter-spacing:inherit;text-transform:inherit;color:var(--ink-2);background:none;border:0;padding:0;cursor:pointer;text-decoration:underline;text-underline-offset:3px}.wo-cap h2{margin:.15em 0 .2em;font:700 18px/1.3 var(--ui);color:var(--ink)}.wo-cap p{margin:0;font:400 14.5px/1.5 var(--ui);color:var(--ink)}.wo-cap p b{color:var(--p-gold)}.wo-cap .b{display:flex;flex-wrap:wrap;gap:7px;margin-top:10px;align-items:center}.wo-dots{display:flex;gap:5px;margin:0 auto}.wo-dots i{width:7px;height:7px;border-radius:50%;background:color-mix(in srgb,var(--ink) 25%,transparent);cursor:pointer}.wo-dots i.on{background:var(--p-gold)}.wo-cap .b label{display:flex;align-items:center;gap:.7em;flex:0 1 340px;font-weight:600}.wo-cap .b output{font:600 13.5px var(--ui)}.wo-cap input[type=range]{flex:1;min-width:0;accent-color:var(--p-gold)}
@media (min-width:761px) and (min-height:501px){.wo.cine .wo-cap{width:min(1120px,calc(100% - 40px));padding:18px 28px}.wo.cine .wo-cap .k{font-size:15px}.wo.cine .wo-cap h2{font-size:clamp(26px,2.7vw,42px);line-height:1.2;margin:.2em 0 .25em}.wo.cine .wo-cap p{font-size:clamp(19px,1.85vw,30px);line-height:1.42}.wo.cine .wo-cap .b .btn{font-size:15px;padding:.6em 1.1em}}
/* one place and one width, with the panels shown or hidden (the instructor's wish); it leaves room for the wider panel, the one on the right */
@media (min-width:1181px){.wo:not(.cine) .wo-cap{width:min(600px,calc(100% - 696px))}}
.wo-map{position:absolute;z-index:3;left:12px;bottom:12px;width:252px;padding:8px 10px 6px}.wo-map svg{width:100%;height:auto;stroke:none;display:block}.wo-map text{fill:var(--ink-2);font:600 9px var(--ui)}.wo-map g[data-l]{cursor:pointer}
.wo-intro{position:absolute;inset:0;z-index:6;display:grid;place-content:end center;justify-items:center;text-align:center;padding:1.2em 1.2em 2em;background:linear-gradient(to top,rgba(3,4,10,.92),rgba(3,4,10,.72) 26%,rgba(3,4,10,.3) 44%,transparent 60%);transition:opacity .9s;color:#fff}.wo-intro.off{opacity:0;pointer-events:none;visibility:hidden;transition:opacity .9s,visibility 0s .9s}.wo-intro h2{margin:0;font:600 clamp(36px,5.6vw,80px)/1 var(--head);letter-spacing:.05em;text-transform:uppercase;color:#fff;text-shadow:0 0 34px rgba(70,140,255,.75),0 0 90px rgba(140,80,255,.5)}.wo-intro p{margin:.9em 0 1.5em;max-width:38em;font:400 clamp(15px,1.5vw,19px)/1.5 var(--ui);color:#e6ebf7;text-shadow:0 0 12px #000}.wo-intro .btn{font-size:16px;padding:.85em 1.6em}.wo-intro .btn.primary{background:#7a1a1a;border-color:#c26a5a;box-shadow:0 0 30px rgba(255,120,70,.35)}.wo-intro .by{margin-top:.6em;font:600 clamp(14px,1.4vw,18px)/1.3 var(--ui);color:#fff;text-shadow:0 0 12px #000}.wo[data-sky=day] .wo-intro .by{color:#1b1f2a;text-shadow:none}.wo-cap .k .by{margin-left:auto;font:500 .95em/1.3 var(--ui);letter-spacing:0;text-transform:none;color:var(--ink-2);white-space:nowrap}.wo-cap .k .by i{font-style:normal;font-weight:700;color:var(--ink)}
@media (max-width:760px),(max-height:500px){.wo.cine .wo-cap .k{flex-wrap:wrap}.wo-cap .k .by{font-size:0}.wo-cap .k .by i{font-size:12px}}
.wo-intro p strong{font-weight:800;color:#ffd166}.wo[data-sky="day"] .wo-intro p strong{color:#500000}
.wo-intro .wo-link{margin-top:1em;background:none;border:0;color:#cfd8ee;font:500 14px var(--ui);text-decoration:underline;text-underline-offset:3px;cursor:pointer}
.wo[data-sky="day"] .wo-intro{background:linear-gradient(to top,rgba(255,255,255,.95),rgba(255,255,255,.8) 26%,rgba(255,255,255,.35) 44%,transparent 60%)}.wo[data-sky="day"] .wo-intro h2{color:#500000;text-shadow:0 0 30px #fff}.wo[data-sky="day"] .wo-intro p{color:#1b1f2a;text-shadow:none}.wo[data-sky="day"] .wo-intro .wo-link{color:#38404f}
.wo-x{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}.wo-exc{display:grid;grid-template-columns:repeat(6,1fr);gap:4px;margin:.3em 0 .5em}.wo-exc canvas{width:100%;aspect-ratio:1;border-radius:5px;image-rendering:pixelated;display:block}.wo-bars{display:grid;grid-template-columns:repeat(10,1fr);gap:3px;align-items:end;height:52px;margin:.3em 0 1.3em}.wo-bars i{position:relative;display:block;background:var(--p-teal);border-radius:3px 3px 0 0;min-height:1px}.wo-bars i::after{content:attr(data-d);position:absolute;top:100%;left:0;right:0;text-align:center;font:600 11px/1.5 var(--ui);color:var(--ink-2);height:0}.wo-lst{list-style:none;margin:.2em 0 .5em;padding:0;display:grid;gap:3px}.wo-lst button{display:flex;gap:.5em;width:100%;align-items:center;font:600 12.5px/1.3 var(--ui);color:var(--ink);background:color-mix(in srgb,var(--sunk) 60%,transparent);border:1px solid transparent;border-left:4px solid var(--c);border-radius:7px;padding:.42em .6em;cursor:pointer;text-align:left}.wo-lst button:hover{border-color:var(--c)}.wo-lst b{margin-left:auto;font-family:var(--mono);font-weight:600}
.wo-none{display:grid;place-content:center;text-align:center;height:100%;padding:2em}
.wo.modpanel .wo-deck:not(.wo-mod),.wo.staged .wo-deck:not(.wo-mod),.wo.staged .wo-map,.wo.nocard .wo-card{display:none!important}.wo-mod p{margin:0;font:400 13.5px/1.5 var(--ui)}.wo-mod{max-height:calc(100% - 84px)}
@media (max-width:760px),(max-height:500px){.wo.showdeck .wo-deck,.wo.showcard .wo-card{background:var(--surface)}.wo-modes .wo-more{box-shadow:0 0 0 4px var(--surface),-14px 0 10px 2px var(--surface)}.wo-modes .wo-more:not([aria-pressed="true"]){background:var(--surface)}}.wo-modes .wo-apart{position:relative;margin-left:11px}.wo-modes .wo-apart::before{content:"";position:absolute;left:-7px;top:22%;bottom:22%;width:1px;background:color-mix(in srgb,var(--ink) 28%,transparent)}.wo-modes .wo-more{position:sticky;right:0;display:flex;align-items:center;gap:.45em}.wo-modes .wo-more::after{content:"";width:.42em;height:.42em;border:solid currentColor;border-width:0 2px 2px 0;transform:translateY(-.15em) rotate(45deg)}.wo-menu{position:absolute;z-index:7;width:min(320px,calc(100% - 12px));max-height:calc(100% - 80px);overflow:auto;padding:8px;background:var(--surface)}.wo-menu[hidden]{display:none}.wo-menu h4{margin:.7em .7em .3em;font:600 12px/1.2 var(--head);letter-spacing:.12em;text-transform:uppercase;color:var(--ink-2)}.wo-menu h4:first-child{margin-top:.3em}.wo-menu button{display:block;width:100%;text-align:left;border:0;border-radius:9px;background:none;color:var(--ink);padding:.55em .7em;font:600 14.5px/1.3 var(--ui);cursor:pointer}.wo-menu button small{display:block;font:400 13px/1.35 var(--ui);color:var(--ink-2)}.wo-menu button:hover,.wo-menu button:focus-visible{background:color-mix(in srgb,var(--ink) 10%,transparent)}.wo-menu button[aria-pressed="true"]{box-shadow:inset 3px 0 0 var(--p-gold)}
@media (max-width:1180px){.wo-card{width:290px}.wo-card .wo-lst button{font-size:11.5px;gap:.3em;padding:.42em .4em}.wo-deck{width:232px}.wo-map{display:none}.wo-modes{min-width:0;overflow-x:auto;scrollbar-width:none}.wo-modes button{flex:none;padding-left:.68em;padding-right:.68em}.wo-tools{margin-left:auto;flex:none}.wo-tools.only-s{margin-left:0}.wo:not(.cine) .wo-cap{width:min(560px,calc(100% - 24px))}.wo .wo-deck,.wo .wo-card{max-height:calc(100% - 100px - var(--cap,150px))}}
@media (max-width:760px){.wo{height:calc(100svh - 120px);border-radius:10px}.wo-top{left:6px;right:6px;top:6px;flex-wrap:wrap;gap:6px;justify-content:space-between}.wo.wo-full .wo-top{top:calc(6px + env(safe-area-inset-top,0px))}.wo-modes{order:2;width:100%;overflow-x:auto;scrollbar-width:none}.wo-modes button{padding:.7em .8em;font-size:13px;flex:1 0 auto}.wo .wo-deck,.wo .wo-card{display:none;top:108px;left:6px;right:6px;width:auto;max-height:calc(100% - 122px);z-index:5}.wo-cap .b .btn{padding:.6em .7em;font-size:12px}.wo.showdeck .wo-deck{display:flex}.wo.showcard .wo-card{display:flex}.wo-cap{left:6px!important;right:6px;bottom:calc(6px + env(safe-area-inset-bottom,0px));transform:none;width:auto!important;padding:10px 13px}.wo-cap h2{font-size:16px}.wo-cap p{font-size:13.5px;line-height:1.42}.wo-cap .b{margin-top:8px;gap:5px}.wo-l{font-size:12px}.wo-l.big>span{font-size:14px}.wo-l.win>span{font-size:34px}}
.wo .only-s{display:none}@media (max-width:760px){.wo .only-s{display:flex}.wo .not-s{display:none!important}}
/* a phone held sideways: the words on the left, the world on the right, the panels on request */
@media (max-height:500px){.wo{--sl:6px;--sr:6px}.wo.wo-full{--sl:calc(6px + env(safe-area-inset-left,0px));--sr:calc(6px + env(safe-area-inset-right,0px))}.wo:not(.wo-full){height:max(300px,calc(100svh - 24px));min-height:0}.wo .only-s{display:flex}.wo .not-s{display:none!important}
.wo .wo-top,.wo.wo-full .wo-top{left:var(--sl);right:var(--sr);top:6px;flex-wrap:nowrap;gap:6px}.wo-l.big>span{font-size:14px}.wo-modes{order:0;width:auto;min-width:0;overflow-x:auto;scrollbar-width:none;margin:0}.wo-modes button{padding:.6em .75em;font-size:13px;flex:none}.wo-tools{flex:none}
.wo .wo-deck,.wo .wo-card{display:none;top:58px;left:auto;right:var(--sr);width:min(340px,48%);max-height:calc(100% - 64px);z-index:5;transform:none!important;opacity:1!important;visibility:visible!important}.wo.showdeck .wo-deck,.wo.showcard .wo-card{display:flex}
.wo .wo-cap,.wo:not(.noui) .wo-cap{left:var(--sl)!important;right:auto;bottom:calc(6px + env(safe-area-inset-bottom,0px));transform:none;width:min(320px,44%)!important;max-height:calc(100% - 66px);overflow:auto;padding:9px 12px}.wo-cap .k{font-size:11px;letter-spacing:.05em;gap:.35em}.wo-cap .k button{white-space:nowrap}.wo-cap h2{font-size:15px}.wo-cap p{font-size:13px;line-height:1.4}.wo-cap .b{margin-top:7px;gap:5px}.wo-cap .b .btn{padding:.5em .65em;font-size:12px}.wo-map{display:none}.wo-intro{place-content:center;padding:1.2em;background:radial-gradient(ellipse at center,rgba(3,4,10,.68),rgba(3,4,10,.34) 62%,rgba(3,4,10,.12))}.wo[data-sky="day"] .wo-intro{background:radial-gradient(ellipse at center,rgba(255,255,255,.86),rgba(255,255,255,.5) 62%,rgba(255,255,255,.2))}.wo-intro p{margin:.6em 0 .9em}.wo-intro h2{font-size:40px}}`; document.head.appendChild(s);
  }

  /* ---------- sound (starts softly with “Enter the world”, the instructor's wish, Dec 31, 2026; a visitor who turns it off keeps it off): every layer hums as loud as it is bright, a whoosh for a flight, one note per neuron ---------- */
  function sound() {
    let ac = null, out = null, on = false; const N = [130.8, 146.8, 164.8, 196, 220, 261.6, 293.7, 329.6, 392, 440, 523.3, 587.3];
    const tone = (f, t, dur, g, type) => { const o = ac.createOscillator(), v = ac.createGain(); o.type = type || 'sine'; o.frequency.value = f; v.gain.setValueAtTime(0, t); v.gain.linearRampToValueAtTime(g, t + 0.02); v.gain.exponentialRampToValueAtTime(0.0001, t + dur); o.connect(v); v.connect(out); o.start(t); o.stop(t + dur + 0.1); };
    // What the network does right now, as sound: one tone per layer (deeper layers sound higher), its loudness is the mean brightness of
    // the layer. The last tone is the answer: two strings that beat against each other while the network is unsure and agree when it is sure.
    // solo is the neuron or the connection where the visitor is: higher for a positive number, lower for a negative one, silent at zero
    const LAY = [146.8, 196, 246.9, 293.7, 370, 440, 493.9, 587.3], SOLO = 329.6; let voices = null, heard = null;
    function voice(f, type) { const g = ac.createGain(), lp = ac.createBiquadFilter(), a = ac.createOscillator(), b = ac.createOscillator(); lp.type = 'lowpass'; lp.frequency.value = 900; g.gain.value = 0; [a, b].forEach(o => { o.type = type; o.frequency.value = f; o.connect(lp); o.start(); }); b.detune.value = 3; lp.connect(g); g.connect(out); return { g, lp, a, b }; }
    const near = (p, v, k) => p.setTargetAtTime(v, ac.currentTime, k || 0.12);
    let pad = null, quiet = false;
    // no sound from a hidden tab or a world that is scrolled away; a browser that holds the sound back lets it go at the next click or key
    const wake = () => { if (!ac || ac.state === 'closed') return; try { const p = !on || quiet ? (quiet && ac.state === 'running' ? ac.suspend() : null) : ac.state !== 'running' ? ac.resume() : null; if (p && p.catch) p.catch(() => {}); } catch (e) { /* not allowed yet */ } };
    ['pointerup', 'keydown'].forEach(k => window.addEventListener(k, wake, true));
    return {
      hush(q) { quiet = q; wake(); },
      get on() { return on; }, get heard() { return heard; }, get ac() { return on ? ac : null; }, get out() { return out; },
      // { layers: [0..1, …], sure: 0..1, solo: null or { v: 0..1, up: −1..1 } }
      hear(o) {
        if (!on || !ac) return; heard = o; if (!voices) voices = { lay: LAY.map(f => voice(f, 'triangle')), solo: voice(SOLO, 'sine') };
        const solo = o.solo, duck = solo ? 0.35 : 1, L = o.layers.length;
        voices.lay.forEach((q, l) => { const v = l < L ? Math.max(0, Math.min(1, o.layers[l])) : 0; near(q.g.gain, 0.10 * Math.pow(v, 0.8) * duck); near(q.lp.frequency, 350 + 1800 * v); if (l === L - 1) near(q.b.detune, 3 + 42 * (1 - (o.sure == null ? 1 : o.sure))); else near(q.b.detune, 3); });
        const s = voices.solo, u = solo ? Math.max(-1, Math.min(1, solo.up || 0)) : 0; near(s.g.gain, solo ? 0.13 * Math.pow(Math.max(0, Math.min(1, solo.v)), 0.7) : 0, 0.08); [s.a, s.b].forEach(k => near(k.frequency, SOLO * Math.pow(2, u), 0.10)); near(s.lp.frequency, 1400);
      },
      toggle() {
        on = !on;
        try {
          if (on && !ac) { ac = new (window.AudioContext || window.webkitAudioContext)(); out = ac.createGain(); out.gain.value = 0.25; const c = ac.createDynamicsCompressor(); out.connect(c); c.connect(ac.destination); }
          if (on) { wake(); const g = ac.createGain(), lp = ac.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 420; g.gain.value = 0; g.gain.linearRampToValueAtTime(0.025, ac.currentTime + 3); const os = [65.4, 98, 130.8, 196.4].map((f, i) => { const o = ac.createOscillator(); o.type = 'sawtooth'; o.frequency.value = f; o.detune.value = i * 5 - 7; o.connect(lp); o.start(); return o; }); lp.connect(g); g.connect(out); pad = { g, os }; }
          else if (pad) { if (voices) { [...voices.lay, voices.solo].forEach(q => { near(q.g.gain, 0, 0.1); setTimeout(() => { try { q.a.stop(); q.b.stop(); } catch (e) { /* stopped already */ } }, 900); }); voices = heard = null; } const p = pad; pad = null; p.g.gain.cancelScheduledValues(ac.currentTime); p.g.gain.setTargetAtTime(0, ac.currentTime, 0.2); setTimeout(() => { p.os.forEach(o => o.stop()); }, 900); }
        } catch (e) { on = false; }
        return on;
      },
      note(k, g) { if (on) tone(N[Math.abs(k) % N.length] * 2, ac.currentTime, 0.9, g || 0.05); },
      chord(a, g) { if (on) a.slice(0, 5).forEach((k, i) => tone(N[k % N.length] * 2, ac.currentTime + i * 0.05, 1.2, g ? Math.max(0.0005, 0.055 * g[i]) : 0.035)); },
      whoosh(T) { if (!on) return; const n = ac.sampleRate * T, b = ac.createBuffer(1, n, ac.sampleRate), d = b.getChannelData(0); for (let i = 0; i < n; i++) d[i] = Math.random() * 2 - 1; const s = ac.createBufferSource(), f = ac.createBiquadFilter(), g = ac.createGain(), t = ac.currentTime; s.buffer = b; f.type = 'bandpass'; f.Q.value = 0.9; f.frequency.setValueAtTime(180, t); f.frequency.linearRampToValueAtTime(900, t + T * 0.5); f.frequency.linearRampToValueAtTime(160, t + T); g.gain.setValueAtTime(0.0001, t); g.gain.linearRampToValueAtTime(0.10, t + T * 0.45); g.gain.linearRampToValueAtTime(0.0001, t + T); s.connect(f); f.connect(g); g.connect(out); s.start(); },
      stop() { ['pointerup', 'keydown'].forEach(k => window.removeEventListener(k, wake, true)); try { if (ac) ac.close(); } catch (e) { /* closed already */ } }
    };
  }

  PG.register('world', function mount(body, api) {
    css();
    const own1 = (o, k) => Object.prototype.hasOwnProperty.call(o, k);   // only names of the lab, not words such as “constructor”
    const P = api.params, st = {
      sky: P.sky === 'day' ? 'day' : 'night', size: own1(SIZES, P.h) ? P.h : LINKED.some(k => P[k] != null && P[k] !== '') ? 'deep' : DEFAULTS.size, act: own1(A.ACT, P.act) ? P.act : DEFAULTS.act, lr: own1(RATES, P.lr) ? +P.lr : DEFAULTS.lr, seed: clamp(+P.ws || 1, 1, 9999), d: clamp(P.d == null ? 0 : +P.d || 0, 0, A.NTEST - 1), nz: clamp(+P.nz || 0, 0, 0.6),
      show: clamp(+P.sh || 12, 2, 100), lines: P.ln === 'w' ? 'w' : 's', mode: ['explore', 'signal', 'learn', 'hunt'].includes(P.mx) || (own1(MODS, P.mx) && !MODS[P.mx].tool) ? P.mx : 'explore', labels: P.lb !== '0', off: new Set()
    };
    const wo = el(body, 'div', 'wo'); wo.dataset.sky = st.sky; if (api.home) wo.classList.add('wo-welc');
    wo.innerHTML = `<canvas class="wo-gl" tabindex="0" role="application" aria-label="World of neurons, a three-dimensional network. Arrow keys look around, plus and minus move in and out, Enter goes inside, Escape steps out."></canvas><div class="wo-labs" aria-hidden="true"></div>`;
    const cv = wo.querySelector('canvas'), labs = wo.querySelector('.wo-labs');
    let E = null; try { E = window.WorldGL.create(cv, { keep: !!P.keep }); } catch (e) { console.error(e); }
    if (!E) { wo.innerHTML = '<div class="wo-none"><h2>This world needs WebGL 2</h2><p>Your browser cannot draw it. Try a current Chrome, Edge, Safari or Firefox, or open the <a href="#play-neural" style="color:inherit">Neural network lab</a>, which shows the same ideas in two dimensions.</p></div>'; return { destroy() {} }; }
    const TOUCH = matchMedia('(pointer: coarse)').matches, still = PG.reduced(), snd = sound(), TEST = A.images('test');

    /* ================= the network and what it says ================= */
    let T = null, N = null, G = null, x = null, y = null, FW = null, BW = null, own = null, goal = STEPS, acc = null, surv = null, backup = null;
    // the cinema shows a trained network. Before the visitor has trained theirs, it borrows a trained copy (film) and keeps theirs aside (mine)
    let film = null, mine = null, turn = false;
    const filmNet = () => film || (film = A.trainer({ hidden: SIZES[st.size][1], act: st.act, lr: st.lr, seed: st.seed }));
    // the film's own network: the large one, which looks grander from outside (chosen for the instructor, Dec 31, 2026); the visitor explores and trains the default one
    let movie = null; const movieNet = () => movie || (movie = A.trainer({ hidden: SIZES.deep[1], act: DEFAULTS.act, lr: DEFAULTS.lr, seed: 1 }));
    // guests (see below): act = the open mode from a file of its own, over = a tool on top of it, lent = facts about a network that such a
    // mode shows in place of the visitor's own, stage = its own scene, ownY = the right answer of a picture that is not from the test set
    let act = null, over = null, lent = null, stage = null, ownY = null, kept = null;
    // show another network of the same sizes without touching the visitor's own (T); null: back to it. o: { step, acc, loss, how }
    function showNet(net, o) { if (!net && !lent) return; if (net && net.sizes.join() !== T.N.sizes.join()) throw new Error('showNet: other sizes'); lent = net ? o || {} : null; N = net || T.N; surv = backup = null; ranks = null; acc = lent && lent.acc != null ? lent.acc : A.evaluate(N, 'test').acc; think((o && o.how) || 'now'); paintPic(); meters(); }
    const regrid = () => { G = S3.layout(N.sizes); E.build(S3.build(G, st.sky)); shown = null; inner = null; E.inner(null); };
    function useNet(t) { const other = t.N.sizes.join() !== N.sizes.join(); T = t; N = T.N; lent = null; if (other) { if (trip) endTrip(); regrid(); V.lev = 'world'; V.l = 1; V.j = 0; hov = null; dirty = true; paintMap(); } surv = backup = null; st.off.clear(); acc = A.evaluate(N, 'test').acc; inner = null; E.inner(null); tubeOut = null; ranks = null; think('now'); paintPic(); meters(); }
    const nm = (l, j) => (l === 0 ? `pixel, row ${(j >> 3) + 1}, column ${(j & 7) + 1}` : l === N.L ? `answer ${j}` : `neuron ${l}.${j + 1}`), Nm = (l, j) => { const s = nm(l, j); return s[0].toUpperCase() + s.slice(1); };
    const lname = l => (l === 0 ? 'The picture' : l === N.L ? 'The answers' : `Hidden layer ${l}`), survey = () => surv || (surv = A.survey(N));
    const trained = () => (lent && lent.step != null ? lent.step : T.step) > 0;
    function newNet() {
      T = A.trainer({ hidden: SIZES[st.size][1], act: st.act, lr: st.lr, seed: st.seed }); N = T.N; goal = STEPS; surv = backup = film = mine = lent = null; turn = false; st.off.clear();
      const pre = +P.tr || 0; if (pre && !newNet.done) { T.run(Math.min(2000, pre)); } newNet.done = true;
      acc = A.evaluate(N, 'test').acc;
      regrid();
    }
    function picture() { x = own || A.noisy(TEST.X[st.d], st.nz, st.d + 1); y = own ? ownY : TEST.y[st.d]; }
    // run the network on the picture and let the world show it. how: 'wave' (a front runs through), 'fade', 'now'
    let shown = null, target = null, anim = null, norm = null, wave = null, maxA = [];
    function think(how) {
      FW = A.forward(N, x, st.off); BW = A.backward(N, FW, y == null ? FW.guess : y, st.off);
      const L = N.L, t = { b: new Float32Array(G.nb), t: new Float32Array(G.nt), w: new Float32Array(G.nl), c: new Float32Array(G.nl), g: new Float32Array(G.nl), d: new Float32Array(G.nb) };
      maxA = FW.a.map(v => Math.max(1e-9, ...v.map(Math.abs)));
      for (let i = 0; i < A.NPIX; i++) t.t[i] = FW.a[0][i];
      for (let k = 0; k < 10; k++) t.t[A.NPIX + k] = FW.p[k];
      const dm = BW.d.map(v => v && Math.max(1e-9, ...v.map(Math.abs)));
      norm = [];
      for (let l = 1; l <= L; l++) {
        for (let j = 0; j < N.sizes[l]; j++) { const b = G.ball(l, j); t.b[b] = l === L ? FW.p[j] : Math.pow(Math.abs(FW.a[l][j]) / maxA[l], 0.8); t.d[b] = Math.pow(Math.abs(BW.d[l][j]) / dm[l], 0.7) * Math.min(1, dm[l] * 40); }
        const n = N.sizes[l - 1], m = N.sizes[l], w = N.W[l], a = FW.a[l - 1], d = BW.d[l], o = G.off[l - 1]; let wm = 1e-9, cm = 1e-9, gm = 1e-9;
        for (let j = 0, q = 0; j < m; j++) for (let i = 0; i < n; i++, q++) { const W = w[q], c = W * a[i], g = -d[j] * a[i]; t.w[o + q] = W; t.c[o + q] = c; t.g[o + q] = g; if (Math.abs(W) > wm) wm = Math.abs(W); if (Math.abs(c) > cm) cm = Math.abs(c); if (Math.abs(g) > gm) gm = Math.abs(g); }
        const f = (v, M, p) => Math.sign(v) * Math.pow(Math.abs(v) / M, p), dim = Math.min(1, gm * 60);
        for (let q = o; q < o + n * m; q++) { t.w[q] = f(t.w[q], wm, 0.9); t.c[q] = f(t.c[q], cm, 0.75); t.g[q] = f(t.g[q], gm, 0.75) * dim; }
        norm.push({ w: wm, c: cm, g: gm });
      }
      target = t;
      if (!shown || how === 'now' || still) { shown = { b: t.b.slice(), t: t.t.slice(), w: t.w.slice(), c: t.c.slice(), g: t.g.slice(), d: t.d.slice() }; anim = null; dirty = true; }
      else { anim = { from: { b: shown.b.slice(), t: shown.t.slice(), w: shown.w.slice(), c: shown.c.slice(), g: shown.g.slice(), d: shown.d.slice() }, t0: now, wave: how === 'wave', T: how === 'wave' ? 0.45 : 0.35 }; if (how === 'wave') fire(); }
      ranks = null; innerPlan(); if (act && act.thought) act.thought(how); refreshCard(); say();
    }
    const fire = () => { if (!still) { wave = { t0: now, rang: -1 }; } };
    let ranks = null, dirty = true;
    // which links are drawn: the strongest `show` percent between two layers, all links of the neuron in focus
    function visible() {
      const learn = st.mode === 'learn', src = learn ? target.g : st.lines === 'w' ? target.w : target.c;
      if (!ranks) ranks = G.off.map((o, g) => { const n = N.sizes[g] * N.sizes[g + 1], v = new Float32Array(n); for (let q = 0; q < n; q++) v[q] = Math.abs(src[o + q]); v.sort(); return Math.max(1e-6, v[Math.min(n - 1, Math.floor(n * (1 - (mine ? 6 : st.show) / 100)))]); });
      const D = E.links, foc = V.lev === 'neuron' || V.lev === 'inside', ride = V.lev === 'ride' ? V : null, fl = V.l, fj = V.j;
      for (let l = 1; l <= N.L; l++) {
        const n = N.sizes[l - 1], m = N.sizes[l], o = G.off[l - 1], cut = ranks[l - 1], few = clamp(900 / (n * m * st.show / 100), 0.45, 1.25);
        for (let j = 0, q = o; j < m; j++) for (let i = 0; i < n; i++, q++) {
          let v = Math.abs(src[q]) >= cut ? few : 0;
          if (foc) { const mine = (l === fl && j === fj) || (l === fl + 1 && i === fj); v = mine ? 1.25 : v * 0.22; }
          else if (V.lev === 'layer') v *= l === fl || l === fl + 1 ? 1 : 0.3;
          else if (ride) v = l === ride.l && j === ride.j ? (i === ride.i ? 0 : 0.8) : v * 0.35;
          const k = q * 4; D[k] = shown.w[q]; D[k + 1] = shown.c[q]; D[k + 2] = v; D[k + 3] = shown.g[q];
        }
      }
      E.push();
    }
    function values(t) {
      if (anim) {
        const k = t - anim.t0; let all = true;
        const ramp = l => { const u = clamp((k - (anim.wave ? l * 0.40 : 0)) / anim.T, 0, 1); if (u < 1) all = false; return u * u * (3 - 2 * u); }, f = anim.from;
        const u0 = ramp(0); for (let i = 0; i < A.NPIX; i++) shown.t[i] = mix(f.t[i], target.t[i], u0);
        const old = anim.wave ? 1 - u0 : 1;   // a new picture clears the old answer; the new one lights up when the signal arrives
        for (let l = 1; l <= N.L; l++) { const u = ramp(l), ul = ramp(l - 0.5); for (let j = 0; j < N.sizes[l]; j++) { const b = G.ball(l, j); shown.b[b] = mix(l === N.L ? f.b[b] * old : f.b[b], target.b[b], u); shown.d[b] = mix(f.d[b], target.d[b], u); } const e = G.off[l - 1] + N.sizes[l] * N.sizes[l - 1]; for (let q = G.off[l - 1]; q < e; q++) { shown.w[q] = mix(f.w[q], target.w[q], ul); shown.c[q] = mix(f.c[q], target.c[q], ul); shown.g[q] = mix(f.g[q], target.g[q], ul); } }
        const uo = ramp(N.L + 0.4); for (let i = A.NPIX; i < G.nt; i++) shown.t[i] = mix(f.t[i] * old, target.t[i], uo);
        if (all) anim = null; dirty = true;
      }
      if (dirty) { visible(); dirty = false; }
      const learn = st.mode === 'learn', foc = V.lev === 'neuron' || V.lev === 'inside', B = E.balls, W = E.tiles;
      const wv = wave ? (t - wave.t0) / 0.40 : -1;
      for (let l = 1; l <= N.L; l++) {
        const at = learn ? N.L - l : l, flash = wave && wv > at ? Math.exp(-(wv - at) * 1.6) : 0;
        if (wave && wv > at && wave.rang < at) { wave.rang = at; const top4 = topOf(l, 4); snd.chord(top4, top4.map(j => FW.a[l][j] / maxA[l])); }
        for (let j = 0; j < N.sizes[l]; j++) {
          const b = G.ball(l, j), k = b * 4, a = learn ? shown.d[b] : shown.b[b], me = foc && V.l === l && V.j === j; let dim = 1;
          if (foc && !me) dim = Math.abs(l - V.l) === 1 ? 0.55 + 0.45 * link01(l, j) : 0.50; else if (V.lev === 'layer') dim = l === V.l ? 1 : 0.4;
          B[k] = clamp(a * (1 + 0.5 * flash) + (l === N.L && !learn ? 0.05 : 0), 0, 1.25); B[k + 1] = (hov && hov.l === l && hov.j === j ? 1.2 : 0) + flash * a * 1.4 + (me && V.lev === 'neuron' ? 0.35 : 0); B[k + 2] = dim; B[k + 3] = st.off.has(A.key(l, j)) ? 1 : 0;
        }
      }
      for (let i = 0; i < A.NPIX; i++) { const k = i * 4, me = foc && V.l === 0 && V.j === i; W[k] = shown.t[i]; W[k + 1] = (hov && hov.l === 0 && hov.j === i) || me ? 1 : 0; W[k + 2] = foc && !me ? (V.l === 1 ? 0.25 + 0.75 * link01(0, i) : 0.3) : V.lev === 'layer' && V.l > 0 ? 0.5 : 1; W[k + 3] = 0; }
      for (let i = 0; i < 10; i++) { const q = A.NPIX + i, k = q * 4, p = shown.t[q], len = 0.02 + 5.5 * p; W[k] = 0.25 + 0.75 * p; W[k + 1] = 0; W[k + 2] = p > 0.004 && !(V.lev === 'inside' && V.l === N.L) ? (foc ? 0.4 : 1) : 0; W[k + 3] = 0; E.bar(q, G.pos[N.L][i][0] + 1.7 + len, len); }
      for (let l = 1; l <= N.L; l++) E.rings[(l - 1) * 4 + 3] = (V.lev === 'world' ? 0.75 : V.lev === 'layer' ? (l === V.l ? 1 : 0.25) : 0.10) * (1 + (wave && wv > (learn ? N.L - l : l) ? 2.2 * Math.exp(-(wv - (learn ? N.L - l : l)) * 1.4) : 0));
      if (wave && wv > N.L + 3) wave = null;
      const w = [-1, -1, -1, -1, -1, -1]; if (wave) for (let g = 0; g < N.L; g++) { const u = learn ? 1 - (wv - (N.L - 1 - g)) : wv - g; if (u >= -0.1 && u <= 1.1) w[g] = Math.max(0, u); } return w;
    }
    // how strongly neuron (l, j) and the neuron in focus are linked, 0..1
    function link01(l, j) { let q; if (l === V.l - 1) q = G.link(V.l, j, V.j); else if (l === V.l + 1) q = G.link(l, V.j, j); else return 0; return Math.abs(st.mode === 'learn' ? shown.g[q] : st.lines === 'w' ? shown.w[q] : shown.c[q]); }
    const topOf = (l, k) => Array.from(FW.a[l], (a, j) => [a, j]).sort((p, q) => q[0] - p[0]).slice(0, k).map(p => p[1]);

    /* ================= the inside of a neuron ================= */
    let inner = null;   // { S, l, j, f, P: parts, zm, z, a, add }
    const fOf = (l, j) => { if (l < N.L) return A.ACT[N.act].f; let r = 0; FW.z[l].forEach((v, k) => { if (k !== j) r += Math.exp(v); }); return v => { const e = Math.exp(v); return e / (e + r); }; };   // for an answer: softmax as a function of its own score, the others held
    function setInner(l, j) {
      if (l < 1) { inner = null; E.inner(null); return; }
      if (inner && inner.l === l && inner.j === j) return;
      const S = S3.inside(G, st.sky, l, j, N.act); inner = { S, l, j, add: null }; E.inner(S.def(fOf(l, j))); innerPlan(true);
    }
    function innerPlan(now) {
      if (!inner) return; const I = inner, { l, j } = I; I.P = A.parts(N, FW, l, j); I.f = fOf(l, j); I.zt = FW.z[l][j]; I.at = FW.a[l][j]; I.b = N.b[l][j]; I.off = st.off.has(A.key(l, j));
      let s = I.b, m = Math.max(Math.abs(s), Math.abs(I.zt)); I.P.forEach(p => { s += p.c; m = Math.max(m, Math.abs(s)); }); I.zmT = Math.max(0.05, m * 1.12);
      I.wm = Math.max(1e-9, ...I.P.map(p => Math.abs(p.w))); I.cm = Math.max(1e-9, Math.abs(I.b), ...I.P.map(p => Math.abs(p.c))); I.P.forEach(p => (I.S.sign[p.i] = p.c));
      if (now || I.z == null) { I.z = I.zt; I.zm = I.zmT; } I.changed = true;
    }
    function innerTick(dt, t) {
      const I = inner; if (!I) return; const learn = st.mode === 'learn';
      let zt = I.zt, k = -1;
      if (I.add) { const q = I.add; q.t += dt; const n = I.P.length + 1, per = q.k < 7 ? q.slow : q.slow * 0.16; if (q.t > per && q.k < n) { q.t = 0; q.k++; const p = I.P[q.k - 2]; if (p) { q.sum += p.c; q.last = p; if (Math.abs(p.c) > 0.01 * I.cm) snd.note(q.k + (p.c > 0 ? 5 : 0), 0.04); } if (q.k >= n) { I.add = null; if (q.done) q.done(); say(); } } if (I.add) { zt = q.sum; k = q.k - 2; } }
      const s = still ? 1 : 1 - Math.exp(-dt * 7); const oz = I.z, om = I.zm; I.z = mix(I.z, zt, s); I.zm = mix(I.zm, I.zmT, s);
      const a = I.off ? 0 : I.f(I.z), wait = I.add ? 1 : 0, out = l => (l === N.L ? a : a / Math.max(maxA[l], 1e-9));
      if (I.changed || Math.abs(oz - I.z) > 1e-5 || Math.abs(om - I.zm) > 1e-5 || I.add) {
        I.S.move(E, I.f, I.z, a, I.zm); I.changed = Math.abs(oz - I.z) > 1e-5 || Math.abs(om - I.zm) > 1e-5;
        const n = I.S.n, sq = I.l === 1 ? 1 : 0;
        I.P.forEach((p, r) => { const c = Math.sign(p.c) * Math.pow(Math.abs(p.c) / I.cm, 0.8), w = p.w / I.wm, v = wait ? (r === k ? 2.4 : r < k ? 0.55 : 0.05) : 1; E.inS.set([w || 1e-6, c, v, learn ? Math.sign(-BW.d[I.l][I.j]) * Math.abs(c) : 0], p.i * 4); E.inP.set([w, wait && r > k ? 0 : c, r === k ? 1 : 0, sq], p.i * 4); });
        const bc = I.b / I.cm; E.inS.set([bc || 1e-6, bc, 1, 0], n * 4); E.inP.set([bc, bc, k === -1 && I.add ? 1 : 0, 0], n * 4);
        const o = Math.min(1, Math.abs(out(I.l))); E.inS.set([1, o, I.add ? 0.15 : 1, 0], (n + 1) * 4);
        const nw = E.inW.length / 4; for (let q = 0; q < nw; q++) E.inW.set([q > 5 ? 0.95 : q === 2 ? 1 : 0.7, 0, q > 5 ? 0.85 : 0.7, 0], q * 4);
        const r = I.S.R; E.inB.set([...I.S.bead, r * 0.034, 1, 0.74, 0.28, ...I.S.tip, r * 0.028, ...I.S.col]); E.inBv.set([1.1, 0, 1, 0, 1.0, 0, 1, 0]);
        E.innerPush();
      }
      I.a = a; const d = I.def || (I.def = 1); return Object.assign(I, { open: Math.min(1, Math.sqrt(Math.abs(Math.min(1, out(I.l)))) * (I.add ? 0.15 : 1)) });
    }

    /* ================= the camera ================= */
    const V = { lev: 'world', l: 1, j: 0 }; let hov = null, now = 0, vel = [0, 0, 0], lastEye = null;
    const cam = { t: [0, 0, 0], d: 90, yaw: 1.05, pit: 0.22, fov: 46 }; let flight = null, trip = null, idle = 0;
    const dir = c => [Math.cos(c.yaw) * Math.cos(c.pit), -Math.sin(c.pit), -Math.sin(c.yaw) * Math.cos(c.pit)];
    const eyeOf = c => { const f = dir(c); return [c.t[0] - f[0] * c.d, c.t[1] - f[1] * c.d, c.t[2] - f[2] * c.d]; };
    // how much of the picture the title takes at the bottom; 0 where it stands in the middle (a phone on its side)
    const low = () => { const T = api.home ? wo.closest('.welc') && wo.closest('.welc').querySelector('.welc-t') : intro, a = T && T.firstElementChild; if (!a || wo.clientHeight <= 500) return 0; const h = wo.getBoundingClientRect().bottom - a.getBoundingClientRect().top; return h > 0.62 * wo.clientHeight ? 0 : h; };
    const free = to => {   // the part of the picture that no panel covers: its middle (in half screens) and its share of the width
      const W = wo.clientWidth, H = wo.clientHeight, ui = !wo.classList.contains('noui') && W > 760 && introOff, lev = to || V.lev; if (!introOff) { const c = low() / H; return { x: 0, y: c * 0.92, fx: 1, fy: 1 - c - 0.03, asp: W / H }; } if (H <= 500 && introOff && capEl) { const a = capEl.offsetWidth + 14; return { x: (a + W) / 2 / W * 2 - 1, y: -0.1, fx: (W - a) / W, fy: (H - 60) / H, asp: W / H }; } const sg3 = lev === 'stage', a = ui && lev !== 'ride' && lev !== 'inside' && (!sg3 || panelEl) ? (W > 1180 ? 272 : 250) : 0, b = ui && lev !== 'ride' && lev !== 'world' && (!sg3 || !wo.classList.contains('nocard')) ? (W > 1180 ? 344 : 306) : 0, cap = capEl && capEl.offsetHeight && introOff ? capEl.offsetHeight + (roomy.matches ? 62 : 20) : 0, top = introOff ? 60 : 0;
      return { x: ((a + (W - b)) / 2) / W * 2 - 1, y: ((cap - top) / H) * 0.85, fx: (W - a - b) / W, fy: (H - cap - top) / H, asp: W / H };
    };
    const half = () => (N.L / 2) * S3.GAP;
    // the shortest distance from which every point of P stands in the free part of the picture, and the target that puts them in its middle
    function fit(c, P, f) {
      const d = dir(c), r = [-d[2], 0, d[0]], rl = Math.hypot(...r); r[0] /= rl; r[2] /= rl; const u = [r[1] * d[2] - r[2] * d[1], r[2] * d[0] - r[0] * d[2], r[0] * d[1] - r[1] * d[0]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], ty = Math.tan(c.fov * PI / 360) * f.fy * 0.94, tx = Math.tan(c.fov * PI / 360) * f.asp * f.fx * 0.95;
      const q = P.map(p => [dot(p, r), dot(p, u), dot(p, d)]); let best = null;   // x: −tx·(D + z) ≤ p − m ≤ tx·(D + z), so the two extreme lines give D and the middle m
      const span = (k, t) => { let a = -Infinity, b = -Infinity; q.forEach(v => { a = Math.max(a, v[k] - t * v[2]); b = Math.max(b, -v[k] - t * v[2]); }); return [(a + b) / (2 * t), (a - b) / 2]; }, X = span(0, tx), Y = span(1, ty); best = Math.max(X[0], Y[0]);
      return Object.assign(c, { t: [0, 1, 2].map(i => X[1] * r[i] + Y[1] * u[i]), d: best });
    }
    const wide = (v, lev) => { const a = wo.clientWidth / wo.clientHeight * (lev ? free(lev).fx : 1); return a > 1.05 ? v : Math.min(112, 2 * Math.atan(Math.tan(v * PI / 360) * Math.min(1.9, 1.05 / a)) * 180 / PI); };
    const POSE = {
      world() { return POSE.whole(null); },
      whole(o) {   // o: { yaw, pit, f } = the whole network from another side (the cinema)
        const f = (o && o.f) || free('world'), tall = f.asp * f.fx < 0.95, c = { yaw: o ? o.yaw : tall ? 0.46 : 0.80, pit: o ? o.pit : tall ? 0.30 : 0.19, fov: 42, t: [0, 0, 0] }, P = [];
        for (let l = 0; l <= N.L; l++) { const R = l === 0 ? (o ? 11.6 : 9.6) : l === N.L ? 10.6 : 15.8; for (let k = 0; k < 8; k++) P.push([G.X[l] + (l === N.L ? 3 : 0), R * Math.sin(k * PI / 4) + (l ? 1.2 : 1), R * Math.cos(k * PI / 4)]); }
        if (o && o.yaw > PI / 2) P.push([G.X[N.L] + 13, 0, 0]);   // seen from the answers' side, the bar of the winner needs room
        return fit(c, P, f);
      },
      layer(l) { const f = free('layer'), c = { yaw: l === N.L ? 2.30 : 0.60, pit: 0.10, fov: 48, t: [0, 0, 0] }, R = l === 0 ? 10 : l === N.L ? 11 : 15.8, P = []; for (let k = 0; k < 8; k++) P.push([G.X[l] + (l === N.L ? 3 : 0), R * Math.sin(k * PI / 4), R * Math.cos(k * PI / 4)]); P.push([G.X[l], R + 4.5, 0]); return fit(c, P, f); },
      neuron(l, j) { const r = G.r[l], p = G.pos[l][j]; return { t: p.slice(), d: l === 0 ? 8 : r * 6.4, yaw: l === 0 ? 0.4 : 0.85, pit: 0.16, fov: wide(50) }; },
      inside(l, j) { const R = G.r[l], C = G.pos[l][j]; return { t: [C[0], C[1] + R * 0.02, C[2]], d: R * 0.74, yaw: 0, pit: 0.02, fov: wide(70, 'inside') }; },
      back(l, j) { const R = G.r[l], C = G.pos[l][j]; return { t: [C[0] - R * 0.6, C[1], C[2]], d: R * 0.62, yaw: PI, pit: 0.0, fov: wide(78) }; },
      out(l, j) { const R = G.r[l], C = G.pos[l][j]; return { t: [C[0] + R * 2.2, C[1], C[2]], d: R * 6, yaw: 0.25, pit: 0.13, fov: wide(60) }; }
    };
    const pace = () => (cinema && !still ? 1.9 : 1);   // the cinema's camera and cuts run faster than a visitor's own flights
    const near2 = (a, b) => { while (b - a > PI) b -= 2 * PI; while (b - a < -PI) b += 2 * PI; return b; };
    function fly(to, secs, cb) {
      if (trip) endTrip(); if (still) { Object.assign(cam, to, { t: to.t.slice() }); cut = 1; flight = null; if (cb) setTimeout(cb, 0); return; }
      const from = { t: cam.t.slice(), d: cam.d, yaw: cam.yaw, pit: cam.pit, fov: cam.fov }, dist = Math.hypot(from.t[0] - to.t[0], from.t[1] - to.t[1], from.t[2] - to.t[2]);
      flight = { from, to: Object.assign({}, to, { yaw: near2(from.yaw, to.yaw) }), T: secs || clamp(1.5 + dist / 60 + Math.abs(Math.log(to.d / from.d)) * 0.22, 1.5, 3.6), t: 0, cb, lift: Math.min(dist * 0.35, 16) }; snd.whoosh(flight.T / pace());
    }
    let cut = 0;
    function stepCam(dt) {
      cut = Math.max(0, cut - dt * 2.4);
      if (flight) {
        const f = flight; f.t += dt / f.T; const u = clamp(f.t, 0, 1), e = ease(u), h = Math.sin(PI * e), a = f.from, b = f.to;
        cam.t = mix3(a.t, b.t, e); cam.d = Math.exp(mix(Math.log(a.d), Math.log(b.d), e)) + h * f.lift * (Math.min(a.d, b.d) < 12 ? 1 : 0); cam.yaw = mix(a.yaw, b.yaw, e); cam.pit = mix(a.pit, b.pit, e) + h * 0.05; cam.fov = mix(a.fov, b.fov, e) + h * 6;
        if (u >= 1) { flight = null; if (f.cb) f.cb(); }
      } else if (trip) stepTrip(dt);
      else if ((V.lev === 'world' || (stage && !stage.calm)) && !still) { idle += dt; if (idle > 1.5) cam.yaw += 0.014 * Math.cos((idle - 1.5) * 0.2) * dt * Math.min(1, (idle - 1.5) / 2); }   // a swing of 0.07 to each side: more would turn the ends behind the panels
    }

    /* ---------- riding through a connection ---------- */
    // from neuron i of layer l-1 to neuron j of layer l. o: { stop: wait at the weight, then(): on arrival, inside: end inside (default) }
    function ride(l, i, j, o) {
      o = o || {}; const e = G.ends(l, i, j); V.lev = 'ride'; V.l = l; V.j = j; V.i = i; dirty = true; hov = null;
      const tr = { e, l, i, j, u: 0, o, wait: false, on: 0, half: false }; idle = 0;
      const start = () => { trip = tr; wo.classList.add('riding'); snd.whoosh(4 / pace()); say(); };
      const p0 = S3.bez(e, 0), p1 = S3.bez(e, 0.03), y0 = Math.atan2(-(p1[2] - p0[2]), p1[0] - p0[0]);
      setTimeout(() => refreshCard(), 0); say();
      if (still) { trip = tr; tr.u = o.stop ? 0.485 : 0.999; if (o.stop) tr.wait = true; tr.on = 1; setInner(l, j); say(); return; }
      fly({ t: S3.bez(e, 0.02), d: 1.3, yaw: near2(cam.yaw, y0), pit: 0.05, fov: 84 }, 2.0, start);
    }
    function stepTrip(dt) {
      const q = trip; q.on = Math.min(1, q.on + dt * 1.6);
      if (!q.wait) { const slow = q.o.stop ? smooth(0.0, 0.10, Math.abs(q.u - 0.485)) * 0.9 + 0.1 : 1, v = (0.055 + 0.30 * smooth(0, 0.16, q.u)) * slow * (q.u > 0.86 ? mix(1, 0.45, smooth(0.86, 1, q.u)) : 1); q.u += v * dt; }
      if (!q.half && q.u > 0.42) { q.half = true; setInner(q.l, q.j); }
      if (q.o.stop && !q.stopped && q.u >= 0.485) { q.u = 0.485; q.wait = q.stopped = true; say(); refreshCard(); }
      const u = Math.min(q.u, 0.985), p = S3.bez(q.e, u), a = S3.bez(q.e, Math.min(1, u + 0.035)), dx = [a[0] - p[0], a[1] - p[1], a[2] - p[2]], L = Math.hypot(...dx) || 1;
      const yaw = near2(cam.yaw, Math.atan2(-dx[2], dx[0])), pit = -Math.asin(clamp(dx[1] / L, -1, 1)), k = still ? 1 : 1 - Math.exp(-dt * 6);
      cam.yaw = mix(cam.yaw, yaw + q.look0 || yaw, k); cam.pit = mix(cam.pit, pit, k); cam.d = 0.4; const f = dir(cam); cam.t = [p[0] + f[0] * 0.4, p[1] + f[1] * 0.4, p[2] + f[2] * 0.4]; cam.fov = mix(cam.fov, 84, k);
      if (q.u >= 0.985) { const o = q.o; endTrip(); V.lev = 'inside'; V.i = null; dirty = true; tubeOut = { e: q.e, v: tubeVals(q), on: 1 }; const done = () => { say(); refreshCard(); if (o.then) o.then(); }; if (still) { Object.assign(cam, POSE.inside(q.l, q.j)); done(); } else fly(POSE.inside(q.l, q.j), 1.7, done); say(); refreshCard(); }
    }
    let tubeOut = null;
    const tubeVals = q => { const a = FW.a[q.l - 1][q.i], w = N.W[q.l][q.j * N.sizes[q.l - 1] + q.i]; return [clamp(Math.abs(a) / maxA[q.l - 1], 0, 1), Math.sign(w) * Math.pow(Math.abs(w) / norm[q.l - 1].w, 0.6) || 1e-6, clamp(w * a / norm[q.l - 1].c * 1.2, -1, 1)]; };
    function endTrip() { trip = null; wo.classList.remove('riding'); dirty = true; }

    /* ---------- going somewhere ---------- */
    function go(lev, l, j, o) {
      o = o || {}; endTrip(); if (lev === 'inside' && l === 0) lev = 'neuron';
      V.lev = lev; if (l != null) V.l = l; if (j != null) V.j = j; dirty = true; ranks = ranks; idle = 0; hov = null;
      if (lev === 'neuron' || lev === 'inside') setInner(V.l, V.j);
      const p = o.pose || POSE[lev](V.l, V.j); fly(p, o.T, o.then); say(); refreshCard(); save();
    }
    const stepOut = () => { if (act && act.back && act.back()) return; if (stage) setMode('explore'); else if (V.lev === 'ride') go('neuron', V.l, V.j); else if (V.lev === 'inside') go('neuron'); else if (V.lev === 'neuron') go('layer'); else go('world'); };
    const goIn = () => { if ((act && act.enter && act.enter()) || stage) return; if (V.lev === 'world') { const l = 1; go('neuron', l, topOf(l, 1)[0]); } else if (V.lev === 'layer') { go('neuron', V.l, V.l === 0 ? A.parts(N, FW, 1, 0, 'index').reduce((m, p) => (p.a > FW.a[0][m] ? p.i : m), 0) : topOf(V.l, 1)[0]); } else if (V.lev === 'neuron' && V.l > 0) go('inside'); };
    const beside = d => { if ((act && act.side && act.side(d)) || stage) return; const n = N.sizes[V.l]; go(V.lev === 'inside' ? 'inside' : 'neuron', V.l, (V.j + d + n) % n); };

    /* ================= pointer and keys ================= */
    const pts = new Map(); let press = null, pinch = null;
    const xy = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    let view = null;
    const proj = p => { const m = view.m, w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15]; if (w <= 0.001) return null; return [((m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w * 0.5 + 0.5) * wo.clientWidth, (0.5 - (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w * 0.5) * wo.clientHeight, w]; };
    // the nearest of the places Q = [{ p: [x, y, z], r, l, j, … }] under the pointer, or null (for the scenes of guests)
    function pickFrom(Q, px, py) { if (!view) return null; const slack = coarse ? 14 : 4; let best = null, bd = 1e9; for (const h of Q) { const q = proj(h.p); if (!q) continue; const R = (h.r || 1) / q[2] / view.ty * wo.clientHeight / 2; if (Math.hypot(q[0] - px, q[1] - py) < R + slack && q[2] < bd) { bd = q[2]; best = h; } } return best; }
    function pick(px, py) {
      if (stage) return stage.pick ? stage.pick(px, py) || null : null;
      if (!view || V.lev === 'inside' || trip) return null; let best = null, bd = 1e9; const H = wo.clientHeight, slack = coarse ? 16 : 5;
      for (let l = 0; l <= N.L; l++) for (let j = 0; j < N.sizes[l]; j++) { const q = proj(G.pos[l][j]); if (!q) continue; const R = (l ? G.r[l] : 1.1) / q[2] / view.ty * H / 2, d = Math.hypot(q[0] - px, q[1] - py); if (d < R + slack && (q[2] < bd || (best && d < best.d * 0.5 && d < R))) { bd = q[2]; best = { l, j, d }; } }
      if (best && best.l === 0) { const j = tileAt(px, py); if (j >= 0) best.j = j; } return best;
    }
    // the pixel of the wall under the pointer: every tile is a box, so slices from its back to its front are tried and the nearest one wins
    function tileAt(px, py) {
      const P = G.pos[0], u0 = P[1], v0 = P[8], o = P[0]; let b = -1, bw = 1e9;
      for (let i = 0; i < 64; i++) for (let k = 0; k < 4; k++) {
        const p = P[i], X = p[0] - 0.38 + 0.253 * k, c = proj([X, p[1], p[2]]); if (!c || c[2] >= bw) continue; const u = proj([X, p[1] + u0[1] - o[1], p[2] + u0[2] - o[2]]), v = proj([X, p[1] + v0[1] - o[1], p[2] + v0[2] - o[2]]); if (!u || !v) continue;
        const a = u[0] - c[0], d = u[1] - c[1], e = v[0] - c[0], f = v[1] - c[1], D = a * f - d * e, x1 = px - c[0], y1 = py - c[1]; if (Math.abs(D) > 1e-6 && Math.abs((x1 * f - y1 * e) / D) <= 0.5 && Math.abs((a * y1 - d * x1) / D) <= 0.5) { b = i; bw = c[2]; }
      }
      return b;
    }
    let coarse = false;
    const clampCam = () => { cam.pit = clamp(cam.pit, -1.45, 1.45); };
    const zoom = (f, at) => {
      if (trip) return; idle = 0; if (flight) return;
      if (stage) { cam.d = clamp(cam.d * f, stage.min || 4, stage.max || 190); const h = f < 1 && at && pick(at[0], at[1]); if (h && h.p) cam.t = mix3(cam.t, h.p, 0.16); return; }
      if (V.lev === 'inside') { const R = G.r[V.l]; cam.d *= f; if (cam.d > R * 0.93) { go('neuron'); return; } cam.d = clamp(cam.d, R * 0.12, R * 0.93); return; }
      if (V.lev === 'neuron') { const R = G.r[V.l]; cam.d *= f; if (V.l > 0 && cam.d < R * 1.7 && f < 1) { go('inside'); return; } cam.d = clamp(cam.d, V.l ? R * 1.5 : 2.5, 160); if (cam.d > R * 26 && f > 1) { V.lev = 'world'; dirty = true; say(); refreshCard(); } return; }
      cam.d = clamp(cam.d * f, 6, 190);
      if (f < 1) { const h = at && pick(at[0], at[1]); if (h) cam.t = mix3(cam.t, G.pos[h.l][h.j], 0.16); if (h && cam.d < 24) { V.lev = 'neuron'; V.l = h.l; V.j = h.j; setInner(h.l, h.j); dirty = true; const d = cam.d; fly(Object.assign(POSE.neuron(h.l, h.j), { yaw: cam.yaw, pit: cam.pit, d: Math.min(d, G.r[h.l] * 7) }), 1.0); say(); refreshCard(); } }
    };
    cv.addEventListener('pointerdown', e => {
      coarse = e.pointerType === 'touch'; if (e.button > 0) return; pts.set(e.pointerId, xy(e)); try { cv.setPointerCapture(e.pointerId); } catch (x) { /* gone already */ }
      const swap = cinema && mine; if (cinema) setCinema(false); wo.classList.add('wo-live');
      if (swap) press = null; else if (pts.size === 1) press = { p: xy(e), moved: 0, t: performance.now() }; else { press = null; const [a, b] = [...pts.values()]; pinch = Math.hypot(a[0] - b[0], a[1] - b[1]); }
    });
    cv.addEventListener('pointermove', e => {
      const p = xy(e), o = pts.get(e.pointerId);
      if (!o) { if (e.pointerType !== 'touch') { const h = pick(p[0], p[1]); if ((h && h.l) !== (hov && hov.l) || (h && h.j) !== (hov && hov.j)) { hov = h; cv.classList.toggle('hit', !!h); } } return; }
      const dx = p[0] - o[0], dy = p[1] - o[1]; pts.set(e.pointerId, p); idle = 0;
      if (pts.size >= 2) { const [a, b] = [...pts.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) zoom(clamp(pinch / d, 0.8, 1.25), [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]); pinch = d; return; }
      if (press) { press.moved += Math.abs(dx) + Math.abs(dy); if (press.moved > 5) { cv.classList.add('drag'); if (!flight && !trip) { const k = V.lev === 'inside' ? 0.0042 : 0.0052; cam.yaw -= dx * k; cam.pit += dy * k; clampCam(); } } }
    });
    const lift = e => {
      const had = pts.delete(e.pointerId); if (pts.size < 2) pinch = null; cv.classList.remove('drag'); if (!had || !press) return; const p = xy(e), q = press; press = null;
      if (e.type === 'pointerup' && q.moved <= 6) { const h = pick(p[0], p[1]); if (h) hit(h); }
    };
    cv.addEventListener('pointerup', lift); cv.addEventListener('pointercancel', lift); cv.addEventListener('pointerleave', () => { if (!pts.size) { hov = null; cv.classList.remove('hit'); } });
    cv.addEventListener('wheel', e => { if (!wo.classList.contains('wo-full') && !wo.classList.contains('wo-live')) return; e.preventDefault(); if (cinema) { if (now - cinema.t0 > 1) setCinema(false); return; } zoom(Math.exp(clamp(e.deltaY * (e.deltaMode ? 16 : 1), -90, 90) * 0.0022), xy(e)); }, { passive: false });
    wo.addEventListener('pointerleave', () => { if (!wo.classList.contains('wo-full')) wo.classList.remove('wo-live'); });
    function hit(h) {
      if (st.mode === 'hunt' && hunt.answer(h)) return; if ((act && act.hit && act.hit(h)) || stage) return;
      if (V.lev === 'neuron' && V.l === h.l && V.j === h.j) { if (h.l > 0) go('inside'); return; }
      if (st.mode !== 'explore' && st.mode !== 'hunt' && !act) setMode('explore', true);
      snd.note(h.j, 0.08); go('neuron', h.l, h.j);
    }
    const keys = new Set();
    cv.addEventListener('keydown', e => {
      if (e.metaKey || e.ctrlKey || e.altKey) return; const k = e.key; let used = true;
      const move = /^Arrow/.test(k) || /^[wasdqe]$/i.test(k);
      if (cinema && (move || ['Enter', 'Escape', '+', '=', '-', '[', ']'].includes(k))) setCinema(false);   // the first key only ends the cinema
      else if ((over && over.key && over.key(e)) || (act && act.key && act.key(e))) { /* the guest took it */ }
      else if (move) { keys.add(k.length === 1 ? k.toLowerCase() : k); idle = 0; }
      else if (k === 'Enter') goIn(); else if (k === 'Escape') { if (V.lev !== 'world') stepOut(); else if (wo.classList.contains('wo-full')) setFull(false); }
      else if (k === '+' || k === '=') zoom(0.85); else if (k === '-') zoom(1.18); else if (k === '[') beside(-1); else if (k === ']') beside(1); else used = false;
      if (used) { e.preventDefault(); e.stopPropagation(); }
    });
    cv.addEventListener('keyup', e => keys.delete(e.key.length === 1 ? e.key.toLowerCase() : e.key)); cv.addEventListener('blur', () => keys.clear());
    function stepKeys(dt) {
      if (!keys.size || flight || trip) return; const r = 1.3 * dt; if (keys.has('ArrowLeft')) cam.yaw += r; if (keys.has('ArrowRight')) cam.yaw -= r; if (keys.has('ArrowUp')) cam.pit += r * 0.7; if (keys.has('ArrowDown')) cam.pit -= r * 0.7; clampCam();
      if (V.lev === 'inside') return; const f = dir(cam), s = [Math.sin(cam.yaw), 0, Math.cos(cam.yaw)], v = clamp(cam.d * 0.55, 3, 34) * dt, a = (keys.has('w') ? 1 : 0) - (keys.has('s') ? 1 : 0), b = (keys.has('d') ? 1 : 0) - (keys.has('a') ? 1 : 0), c = (keys.has('e') ? 1 : 0) - (keys.has('q') ? 1 : 0);
      if (a || b || c) { if (V.lev !== 'world' && !stage) { V.lev = 'world'; dirty = true; say(); refreshCard(); } cam.t = cam.t.map((q, i) => clamp(q + (f[i] * a + s[i] * b + (i === 1 ? c : 0)) * v, i === 0 ? -90 : -40, i === 0 ? 90 : 40)); }
    }

    /* ================= labels that hang in the world ================= */
    const pool = new Map(); let mark = 0, taken = [];
    function lab(key, p, html, cls, o) {
      o = o || {}; const q = p && proj(p); if (!q || q[0] < -80 || q[1] < -40 || q[0] > wo.clientWidth + 80 || q[1] > wo.clientHeight + 40) return; let L = pool.get(key);
      if (o.box) { const X = q[0], Y = q[1], [w, h] = o.box; if (taken.some(b => Math.abs(b[0] - X) < (b[2] + w) / 2 && Math.abs(b[1] - Y) < (b[3] + h) / 2)) return; taken.push([X, Y, w, h]); }
      if (!L) { L = { el: el(labs, 'div', 'wo-l'), html: '', cls: '' }; L.in = document.createElement('span'); L.el.appendChild(L.in); pool.set(key, L); }
      L.mark = mark; if (L.html !== html) { L.in.innerHTML = html; L.html = html; L.w = 0; } const c = 'wo-l ' + (cls || ''); if (L.cls !== c) { L.el.className = c; L.cls = c; }
      let X = q[0] + (o.dx || 0); if (X > wo.clientWidth - 150 && q[0] < wo.clientWidth) { L.w = L.w || L.in.offsetWidth; X = Math.min(X, wo.clientWidth - L.w / 2 - 6); }   // a label near the right edge stays whole
      L.el.style.transform = `translate(${X.toFixed(1)}px,${(q[1] + (o.dy || 0)).toFixed(1)}px)`; const op = (o.op == null ? 1 : o.op).toFixed(2); if (L.op !== op) { L.el.style.opacity = op; L.op = op; } if (o.c && L.c !== o.c) { L.el.style.setProperty('--c', o.c); L.c = o.c; }
    }
    const times = (a, w) => `${F(a)} × ${F(w)} ${PG.eq(PG.rnd(a, 2) * PG.rnd(w, 2), a * w, 2)} `;
    const sgn = v => (v >= 0 ? 'var(--p-blue)' : 'var(--p-orange)'), sg = (v, d) => (v >= 0 ? '+' : '') + F(v, d == null ? 2 : d);
    function labels(eye, I) {
      mark++; taken = []; const L = N.L, W = wo.clientWidth, small = W < 700 || wo.clientHeight <= 500;
      if (introOff && act && act.labels) act.labels(small);
      if ((introOff || ((cinema || still) && innerHeight > 500 && low() > 0)) && st.labels && !stage) {   // the film behind the title shows its numbers too (the instructor's wish), but not on a phone held sideways, where the title stands in the middle
        const far = !(I && I.S) || Math.hypot(eye[0] - I.S.C[0], eye[1] - I.S.C[1], eye[2] - I.S.C[2]) > 6 * I.S.R;   // on the way out of a neuron the names of the world wait until its shell is behind
        if ((V.lev === 'world' || V.lev === 'layer') && !trip && far) {
          const order = Array.from({ length: L + 1 }, (_, l) => l); if (V.lev === 'layer') order.sort((a, b) => Math.abs(a - V.l) - Math.abs(b - V.l)); else if (small) order.sort((a, b) => (a % L ? 1 : 0) - (b % L ? 1 : 0));
          for (const l of order) { const f = V.lev === 'layer' && l !== V.l ? 0.4 : 1; lab('L' + l, [G.X[l], l === 0 ? 11.6 : l === L ? 12.6 : 17.4, 0], `${lname(l)}${small ? '' : `<small>${l === 0 ? '64 pixels' : l === L ? '10 digits' : N.sizes[l] + ' neurons'}</small>`}`, 'big', { op: f, box: small ? [100, 20] : [150, 44] }); }
        }
        // the digits follow the gold bars, so the winner changes when the signal arrives and not before
        const P1 = shown.t.subarray(A.NPIX, A.NPIX + 10); let top = 0; for (let k = 1; k < 10; k++) if (P1[k] > P1[top]) top = k;
        if (far && (V.lev === 'world' || (V.lev === 'layer' && V.l === L))) for (let k = 0; k < 10; k++) { const p = P1[k], g = k === top && p > 0.05, q = G.pos[L][k]; lab('D' + k, [q[0], q[1], q[2]], `${k}${p > 0.02 && !small ? `<small>${pct(p)}</small>` : ''}`, 'dig' + (g && trained() ? ' win' : ''), { op: g ? 1 : 0.55 + 0.45 * p }); }
        if (hov && V.lev !== 'inside') { const q = G.pos[hov.l][hov.j]; lab('H', [q[0], q[1] + (hov.l ? G.r[hov.l] * 1.7 : 1.7), q[2]], `${Nm(hov.l, hov.j)}<small>${hov.l === L ? `probability ${pct(FW.p[hov.j])}` : hov.l === 0 ? `brightness ${F(FW.a[0][hov.j])}` : `sends ${F(FW.a[hov.l][hov.j])}`}</small>`, 'tag', { dy: -18, c: 'var(--p-gold)' }); }
        if (V.lev === 'neuron' && !flight) {
          const q = G.pos[V.l][V.j], r = G.r[V.l]; lab('N', [q[0], q[1] + r * 1.45, q[2]], `<b>${Nm(V.l, V.j)}</b>`, 'tag', { dy: -12, c: 'var(--p-gold)' });
          if (!small) { const say1 = (l, j, w, tag) => { const p = G.pos[l][j]; lab(tag + j, [p[0], p[1] + (l ? G.r[l] : 1) * 1.3, p[2]], `${l === N.L ? j : l + '.' + (j + 1)}`, 'num', { op: 0.9 }); }; if (V.l > 1) A.parts(N, FW, V.l, V.j).slice(0, 4).forEach(p => p.c && say1(V.l - 1, p.i, p, 'i')); if (V.l > 0) A.goes(N, FW, V.l, V.j).slice(0, 4).forEach(p => say1(V.l + 1, p.j, p, 'o')); }
        }
        if (V.lev === 'inside' && I && I.S.bead && !flight) {
          const S = I.S, ahead = Math.cos(cam.yaw) > 0.25;
          if (ahead) {
            lab('z', S.bead, `sum z = <b>${F(I.z)}</b>`, 'tag', { dy: 30, c: 'var(--p-gold)' }); lab('a', S.tip, `${V.l === L ? 'p' : 'output a'} = <b>${F(I.a)}</b>`, 'tag', { dy: -26, dx: S.toZ > 0.3 ? -50 : 50, c: 'var(--p-gold)' });
            lab('z0', S.T([0, S.RAIL, 0]), '0', 'num', { dy: 14, op: Math.abs(S.toZ) < 0.10 ? 0 : 0.9 }); lab('zl', S.T([0, S.RAIL, -S.WIDE]), `${F(-I.zm, 1)}`, 'num', { dy: 14 }); lab('zr', S.T([0, S.RAIL, S.WIDE]), `${F(I.zm, 1)}`, 'num', { dy: 14 });
            lab('ex', S.T([0.9, 0.22, 0]), I.open > 0.03 ? (V.l === L ? 'to the answer' : `to layer ${V.l + 1 === L ? 'of answers' : V.l + 1}`) : 'the gate is closed', '', { op: 0.9 });
            if (I.add && I.add.last) { const p = I.add.last; lab('ad', S.T([0, S.RAIL + S.HIGH * 1.22, 0]), `${V.l === 1 ? Nm(0, p.i) : Nm(V.l - 1, p.i)}: ${times(p.a, p.w)}<b>${sg(p.c)}</b>`, 'tag', { c: sgn(p.c) }); }
          } else if (Math.cos(cam.yaw) < -0.2) I.P.slice(0, small ? 3 : 6).forEach((p, r) => { if (Math.abs(p.c) > 1e-6) lab('p' + r, S.T(S.loc[p.i].map(v => v * 0.98)), `<b>${sg(p.c)}</b>`, 'tag', { c: sgn(p.c), dy: -20 }); });
          if (!ahead || Math.abs(cam.pit) > 0.4) lab('bi', S.T([-0.35, -0.82, 0]), `bias <b>${sg(I.b)}</b>`, 'tag', { c: sgn(I.b) });
        }
        if (trip) { const q = trip, a = FW.a[q.l - 1][q.i], w = N.W[q.l][q.j * N.sizes[q.l - 1] + q.i]; if (q.u < 0.49) lab('gw', S3.bez(q.e, 0.5), `weight <b>× ${F(w)}</b>`, 'tag', { c: sgn(w), dy: -0 }); lab('gs', S3.bez(q.e, Math.min(0.99, q.u + 0.10)), q.u < 0.40 ? `signal <b>${F(a)}</b>` : q.u > 0.5 ? `signal <b>${sg(w * a)}</b>` : '', q.u < 0.40 || q.u > 0.5 ? 'tag' : '', { c: q.u < 0.5 ? 'var(--ink)' : sgn(w * a), dy: introOff ? 70 : -70, op: 0.95 }); }
      }
      pool.forEach((L, k) => { if (L.mark !== mark) { if (L.op !== 'x') { L.el.style.opacity = 0; L.op = 'x'; } if (mark - L.mark > 240) { L.el.remove(); pool.delete(k); } } });
    }

    /* ================= the frame ================= */
    let raf = 0, last = 0, on = true, trains = false, seen = true, q = 1, slow = 0, fast = 0, introOff = false, capEl = null;
    function frame(ts) {
      raf = requestAnimationFrame(frame); if (!on || !seen || !cv.offsetParent && !wo.classList.contains('wo-full')) { last = 0; return; }
      const dt = last ? Math.min(0.05, (ts - last) / 1000) : 0.016, raw = last ? ts - last : 16; last = ts;
      if (raw > 27 && raw < 200) { slow++; fast = 0; } else { fast++; slow = Math.max(0, slow - 0.5); } if (slow > 30 && q > 0.5) { q *= 0.82; slow = 0; }   // a slow card gets a coarser picture, not a slower one
      tick(dt);
    }
    // what the sound follows: the brightness of every layer, how sure the answer is, and the place where the visitor is
    function hear() {
      if (act && act.hear) { const o = act.hear(); if (o) { snd.hear(o); return; } } if (stage || !shown) { snd.hear({ layers: [] }); return; }
      const learn = st.mode === 'learn', o = { layers: [], sure: FW.p[FW.guess], solo: null }; let s = 0; for (let i = 0; i < A.NPIX; i++) s += shown.t[i]; o.layers.push(learn ? 0 : s / A.NPIX);
      for (let l = 1; l < N.L; l++) { let v = 0; for (let j = 0; j < N.sizes[l]; j++) v += learn ? shown.d[G.ball(l, j)] : shown.b[G.ball(l, j)]; o.layers.push(Math.min(1, 1.6 * v / N.sizes[l])); }
      { let m = 0; for (let k = 0; k < 10; k++) m = Math.max(m, shown.t[A.NPIX + k]); o.layers.push(0.75 * m); }
      if (trip) { const q = trip, a = FW.a[q.l - 1][q.i], c = a * N.W[q.l][q.j * N.sizes[q.l - 1] + q.i], after = q.u > 0.49; o.solo = after ? { v: Math.min(1, Math.abs(c) / norm[q.l - 1].c), up: c >= 0 ? 0.6 : -0.6 } : { v: Math.min(1, Math.abs(a) / maxA[q.l - 1]), up: 0 }; }
      else if (V.lev === 'inside' && inner) o.solo = { v: inner.add ? 0.6 : Math.min(1, Math.abs(inner.a || 0) / maxA[inner.l]), up: inner.zm ? inner.z / inner.zm : 0 };
      else if (V.lev === 'neuron') o.solo = { v: Math.min(1, Math.abs(FW.a[V.l][V.j]) / maxA[V.l]), up: 0.3 * Math.sign(FW.a[V.l][V.j]) };
      snd.hear(o);
    }
    let heardAt = 0;
    function tick(dt) { const s = step(dt); if (s) E.draw(s); }
    // one step of the clock: everything moves on, and the return value is the picture that E.draw(s) should draw (null: nothing to draw)
    function step(dt) {
      now += dt; stepKeys(dt); const cd = dt * pace(); stepCam(cd); if (cinema) cinema(cd); if (mover) mover(dt); if (act && act.frame) act.frame(dt, now); if (over && over.frame) over.frame(dt, now); if (snd.on && now - heardAt > 0.08) { heardAt = now; hear(); }
      const w = stage ? null : values(now), I = innerTick(dt, now), W = wo.clientWidth, H = wo.clientHeight; if (W < 10 || H < 10) return null;
      const dpr = Math.min(2, devicePixelRatio || 1) * q, cap = Math.min(1, Math.sqrt(2.8e6 / (W * H * dpr * dpr))), k = dpr * cap; E.size(Math.max(2, Math.round(W * k)), Math.max(2, Math.round(H * k)));
      const eye = eyeOf(cam); if (!still && !trip) { const s = V.lev === 'inside' ? 0.012 * (inner ? inner.S.R : 1) : Math.min(0.12, cam.d * 0.003); eye[1] += Math.sin(now * 0.7) * s; eye[2] += Math.cos(now * 0.53) * s; }
      let near = 0, ins = 0; if (inner) { const D = Math.hypot(eye[0] - inner.S.C[0], eye[1] - inner.S.C[1], eye[2] - inner.S.C[2]) / inner.S.R; near = 1 - smooth(3.2, 8.5, D); ins = 1 - smooth(0.93, 1.25, D); }
      if (lastEye) { const v = [0, 1, 2].map(i => (eye[i] - lastEye[i])), sp = Math.hypot(...v), lim = Math.min(sp * 3.2, 5) / (sp || 1); vel = mix3(vel, v.map(a => a * (sp < 0.01 ? 0 : lim)), 0.35); } lastEye = eye;
      const f = free(), sx = still ? f.x : (shift[0] += (f.x - shift[0]) * Math.min(1, dt * 4)), sy = still ? f.y : (shift[1] += (f.y - shift[1]) * Math.min(1, dt * 4));
      const s = { eye, look: cam.t, fov: cam.fov, shift: trip ? [0, 0] : [sx, sy], near: ins > 0.01 || trip ? 0.012 : 0.06, t: now % 3600, sky: st.sky, pal: S3.SKY[st.sky], dpr: k, wave: w, back: st.mode === 'learn', sig: st.lines === 'w' && V.lev !== 'ride' ? 0.15 : 1, inside: ins, close: near, focusBall: inner ? G.ball(inner.l, inner.j) : -1, vel: still ? [0, 0, 0] : vel, cut, clear: V.lev === 'neuron' || (flight && V.lev === 'inside'), aber: trip ? 0.035 : flight ? 0.012 : 0.004, dots: st.sig === 0 ? 0 : 3, bloom: 0.40, foc: foc = still ? cam.d : Math.exp(mix(Math.log(foc || cam.d), Math.log(trip ? 6 : cam.d), Math.min(1, dt * 4))), ap: 0.020 * Math.pow(foc, 0.65) * (trip ? 0.5 : 1), fog: V.lev === 'world' || V.lev === 'layer' ? 170 : Math.max(60, cam.d * 3), gain: V.lev === 'world' ? 1 : V.lev === 'neuron' ? 0.9 + 0.9 * smooth(14, 45, cam.d) : 0.9, wide: V.lev === 'neuron' ? 1 + smooth(14, 45, cam.d) : 1 };
      if (trip) s.tube = { a: trip.e.a, b: trip.e.b, bow: trip.e.bow, r: 0.62, v: tubeVals(trip), on: trip.on }; else if (tubeOut) { tubeOut.on -= dt * 0.9; if (tubeOut.on > 0) s.tube = { a: tubeOut.e.a, b: tubeOut.e.b, bow: tubeOut.e.bow, r: 0.62, v: tubeOut.v, on: tubeOut.on }; else tubeOut = null; }
      const def = E.innerDef && E.innerDef(); if (def && I) { def.gate.open = I.open; def.val = Math.min(1, Math.abs(I.open)); def.off = I.off ? 1 : 0; def.to = [0, inner.S.R * inner.S.RAIL, inner.S.R * (inner.S.toZ || 0)]; def.f = 1; }
      if (stage) { Object.assign(s, { near: Math.max(0.02, Math.min(0.06, cam.d * 0.01)), back: false, sig: 1, clear: false, focusBall: -1, fog: Math.max(170, cam.d * 2.2), gain: 1, wide: 1 }, stage.draw ? stage.draw(now) : null); }
      view = s.cam = E.camera(s); labels(eye, inner && I); if (mapDot && !stage) { const X = clamp((cam.t[0] - dir(cam)[0] * cam.d * (V.lev === 'world' ? 0.12 : 1) + half()) / (2 * half()), -0.06, 1.06); mapDot.setAttribute('transform', `translate(${(20 + X * 192).toFixed(1)} ${(26 - clamp(cam.t[1], -14, 14) * 0.9).toFixed(1)}) rotate(${(-Math.sin(cam.yaw) * 0 + (Math.cos(cam.yaw) >= 0 ? 0 : 180)).toFixed(0)})`); }
      return s;
    }
    const shift = [0, 0]; let foc = 0;

    /* ================= the words at the foot of the picture ================= */
    capEl = el(wo, 'section', 'wo-cap wo-p'); capEl.setAttribute('aria-live', 'polite'); new ResizeObserver(() => wo.style.setProperty('--cap', capEl.offsetHeight + 'px')).observe(capEl);
    let capHTML = '', acts = [], tour = null, tstep = 0, cinema = null, mover = null;
    function caption(c) {
      if (cinema) { c.b = [{ t: 'Explore on your own', on: true }]; c.slider = null; }
      if (TOUCH) c.p = c.p.replace(/\bClick\b/g, 'Tap').replace(/\bclick\b/g, 'tap');
      acts = c.b || []; const h = `<div class="k">${c.k || ''}${cinema ? '<span class="by">World of neurons <i>by Sabit Ekin</i></span>' : ''}</div><h2>${c.t}</h2><p>${c.p}</p>${c.slider ? `<div class="b"><label>weight <input type="range" min="-1" max="1" step="0.01" value="${c.slider.v}" aria-label="Weight"></label><output>${c.slider.o}</output></div>` : ''}<div class="b">${acts.map((a, i) => (a === '|' ? `<span class="wo-dots" aria-label="Stop ${tstep + 1} of ${tour.length}">${tour.map((_, q) => `<i data-q="${q}" class="${q === tstep ? 'on' : ''}"></i>`).join('')}</span>` : `<button type="button" class="btn${a.on ? ' primary' : ''}" data-i="${i}"${a.no ? ' disabled' : ''}>${a.t}</button>`)).join('')}</div>`;
      if (h !== capHTML) { capHTML = h; const f = capEl.contains(document.activeElement) ? document.activeElement.dataset.i : null; capEl.innerHTML = h; if (f != null) { const b = capEl.querySelector(`[data-i="${f}"]:not(:disabled)`) || capEl.querySelector('.btn.primary'); if (b) b.focus({ preventScroll: true }); } if (c.slider) capEl.querySelector('input').addEventListener('input', e => c.slider.f(+e.target.value, capEl.querySelector('output'))); }
    }
    capEl.addEventListener('click', e => { const b = e.target.closest('[data-i]'), d = e.target.closest('[data-q]'), c = e.target.closest('[data-go]'); if (cinema) { if (b || d || c) setCinema(false); return; } if (b) acts[+b.dataset.i].f(); else if (d) tourTo(+d.dataset.q); else if (c) { const g = c.dataset.go; g === 'world' ? go('world') : g === 'layer' ? go('layer', V.l) : go('neuron', V.l, V.j); } });
    const crumbs = () => { const o = ['<button type="button" data-go="world">Outside</button>']; if (V.lev !== 'world') o.push(V.lev === 'layer' ? lname(V.l) : `<button type="button" data-go="layer">${lname(V.l)}</button>`); if (V.lev === 'inside') o.push(`<button type="button" data-go="neuron">${Nm(V.l, V.j)}</button>`, 'inside'); else if (V.lev === 'neuron') o.push(Nm(V.l, V.j)); return V.lev === 'world' ? 'You are outside' : o.join(' › '); };
    const pct = v => (v < 1 && v > 0.9995 ? '>99.9%' : v > 0 && v < 0.0005 ? '&lt;0.1%' : F(100 * v, v > 0.995 || v < 0.005 ? 1 : 0) + '%');
    const right = () => (y == null ? '' : FW.guess === y ? 'That is right.' : `It is really a <b>${y}</b>.`);
    function say() {
      if (!capEl || !FW) return;
      if (!cinema) for (const g of [over, act]) { const c = g && g.say && g.say(); if (c) { caption(c); return; } }   // null: the usual words
      if (stage) { caption({ k: '', t: '', p: '' }); return; }
      if (tour) { const s = tour[tstep], w = s.words(); caption({ k: `${st.mode === 'learn' ? 'How it learns' : 'Follow the signal'} · ${tstep + 1} of ${tour.length}`, t: w.t, p: w.p, slider: w.slider, b: [{ t: 'Back', f: () => tourTo(tstep - 1), no: tstep === 0 }, '|', ...(w.b || []), { t: tstep === tour.length - 1 ? 'Look around on your own' : 'Next', on: true, f: () => (tstep === tour.length - 1 ? setMode('explore') : tourTo(tstep + 1)) }] }); return; }
      if (st.mode === 'hunt') { hunt.say(); return; }
      if (V.lev === 'ride') {
        const l = V.l, a = FW.a[l - 1][V.i], w = N.W[l][V.j * N.sizes[l - 1] + V.i];
        caption({ k: 'Inside a connection', t: `${Nm(l - 1, V.i)} to ${nm(l, V.j)}`, p: `The signal <b>${F(a)}</b> passes the ring in the middle. The ring multiplies it by the weight <b>${F(w)}</b>, so <b>${sg(w * a)}</b> arrives.`, slider: trip && trip.wait ? weightSlider(l, V.i, V.j) : null, b: trip && trip.wait ? [{ t: 'Go on', on: true, f: () => { trip.wait = false; say(); } }] : [{ t: 'Stop at the weight', f: () => { if (trip) { trip.o.stop = true; if (trip.u > 0.485) { trip.u = 0.485; } } } }] }); return;
      }
      if (V.lev === 'world') { caption(trained() ? { k: crumbs(), t: `It reads: ${FW.guess}, ${pct(FW.p[FW.guess])} sure`, p: `${right()} ${cinema ? `Watch the signal run from the picture to the answer, through ${N.sizes.slice(1).reduce((a, b) => a + b)} neurons and ${A.nWeights(N).toLocaleString('en-US')} connections.` : TOUCH ? 'Tap any neuron to fly to it, drag to look around, pinch to come closer.' : 'Click any neuron to fly to it, drag to look around, scroll to come closer.'}`, b: [{ t: 'Fly to the busiest neuron', on: true, f: goIn }, { t: 'Next picture', f: () => nextPic(1) }, { t: 'Follow the signal', f: () => setMode('signal') }] } : turn ? { k: 'Your turn', t: movie && A.nParams(N) < A.nParams(movie.N) ? 'The cinema showed a large, trained network. Yours is smaller and still new' : 'The cinema showed a trained network. Yours is still new', p: `Its connections are random, so its guess is a guess: it says <b>${FW.guess}</b>. ${y != null && FW.guess === y ? 'That is right, but only by luck.' : right()} Press Train and watch ${A.nWeights(N).toLocaleString('en-US')} connections find their strength.`, b: [{ t: '▶&#xFE0E; Train it', on: true, f: () => run.play() }, { t: 'Use the trained one', f: () => { useNet(trainedNet()); film = null; fire(); say(); refreshCard(); save(); } }] } : { k: 'Not trained yet', t: 'These connections are random, so its guess is a guess', p: `It says <b>${FW.guess}</b>. ${y != null && FW.guess === y ? 'That is right, but only by luck: it gets about one digit in ten.' : right()} Press Train and watch ${A.nWeights(N).toLocaleString('en-US')} connections find their strength.`, b: [{ t: '▶&#xFE0E; Train it', on: true, f: () => run.play() }, { t: 'Fly to a neuron first', f: goIn }] }); return; }
      if (V.lev === 'layer') { const l = V.l, n = N.sizes[l], act = l ? Array.from(FW.a[l]).filter(a => Math.abs(a) > 1e-6).length : 0; caption({ k: crumbs(), t: l === 0 ? '64 pixels, 64 numbers' : l === N.L ? 'Ten neurons, one for each digit' : `${n} neurons, all looking at the same thing`, p: l === 0 ? 'A bright pixel sends a number near 1, a dark one sends 0. This is all the network ever sees.' : l === N.L ? `Every answer turns its score into a probability. The longest bar wins: <b>${FW.guess}</b>.` : `Each one weighs the ${N.sizes[l - 1]} signals of the layer before it in its own way. For this picture <b>${act}</b> of them send a signal${act < n ? ` and <b>${n - act}</b> stay silent` : ''}.`, b: [{ t: l ? 'Fly to the strongest' : 'Fly to a pixel', on: true, f: goIn }, { t: '← Layer', f: () => go('layer', l - 1), no: l === 0 }, { t: 'Layer →', f: () => go('layer', l + 1), no: l === N.L }, { t: 'Go outside', f: () => go('world') }] }); return; }
      const l = V.l, j = V.j, top = l < N.L ? A.goes(N, FW, l, j)[0] : null, from = l > 0 ? A.parts(N, FW, l, j)[0] : null;
      if (V.lev === 'neuron') {
        const a = l < N.L ? FW.a[l][j] : FW.p[j]; caption({ k: crumbs(), t: l === 0 ? `This pixel sends ${F(a)}` : l === N.L ? `The neuron for ${j}: ${pct(a)}` : a > 1e-6 || a < -1e-6 ? `It sends ${F(a)}` : 'Silent for this picture', p: l === 0 ? `A pixel does no computing. It hands its brightness to all ${N.sizes[1]} neurons of the first layer.` : l === N.L ? 'It adds up its inputs like every neuron. Then the ten scores are turned into probabilities.' : a > 1e-6 || a < -1e-6 ? `That number goes to all ${N.sizes[l + 1]} neurons of the next layer. Step inside to see where it comes from.` : 'Its inputs added up to less than zero, so its gate is shut. Step inside to see it.',
          b: [l ? { t: 'Go inside', on: true, f: () => go('inside') } : { t: `Ride to ${nm(1, top.j)}`, on: true, f: () => ride(1, j, top.j) }, { t: '← Neighbor', f: () => beside(-1) }, { t: 'Neighbor →', f: () => beside(1) }, { t: 'Step back', f: () => go('layer') }] }); return;
      }
      const I = inner, ahead = Math.cos((flight ? flight.to : cam).yaw) > 0, adding = I && I.add;
      caption({ k: crumbs(), t: adding ? 'Adding up, one signal at a time' : ahead ? (l === N.L ? `Score ${F(FW.z[l][j])}, probability ${pct(FW.p[j])}` : I && I.off ? 'This neuron is silenced' : FW.a[l][j] > 1e-6 || FW.a[l][j] < -1e-6 ? `The sum is ${F(FW.z[l][j])}, so ${F(FW.a[l][j])} leaves` : `The sum is ${F(FW.z[l][j])}, so the gate stays shut`) : 'The wall where the signals arrive',
        p: adding ? 'Blue signals push the bead to the right, orange ones to the left. The largest go first.' : ahead ? `${N.sizes[l - 1]} signals come in behind you and push the bead along the line. The curve above it says how much goes out through the gate.` : l === 1 ? 'One place for every pixel. Blue: “I want ink here.” Orange: “I do not.” The bright ones are lit by your picture right now.' : `One place for each of the ${N.sizes[l - 1]} neurons before this one. Bright places bring a strong signal now.`,
        b: [{ t: 'Add it up', on: !adding, no: !!adding, f: addUp }, { t: ahead ? 'Look back at the inputs' : 'Look ahead', f: () => { fly(ahead ? POSE.back(l, j) : POSE.inside(l, j), 1.6, say); say(); } }, ...(top ? [{ t: `Ride on to ${nm(l + 1, top.j)}`, f: () => ride(l + 1, j, top.j) }] : []), { t: `Ride in from ${l === 1 ? 'a pixel' : nm(l - 1, from.i)}`, f: () => ride(l, from.i, j) }, { t: 'Step outside', f: stepOut }] });
    }
    function addUp(done) { if (!inner) return; const go2 = () => { inner.add = { k: 0, t: -0.5, sum: inner.b, slow: still ? 0.01 : 0.62, last: null, done: typeof done === 'function' ? done : null }; inner.changed = true; say(); }; if (Math.cos(cam.yaw) < 0.3) fly(POSE.inside(V.l, V.j), 1.4, go2); else go2(); }
    // turn one weight by hand: the whole network answers at once
    function weightSlider(l, i, j) {
      const q = j * N.sizes[l - 1] + i, M = Math.max(1.5, 2 * norm[l - 1].w); return { v: clamp(N.W[l][q] / M, -1, 1), o: `${F(N.W[l][q])}`, f(v, out) { if (!backup) backup = A.copy(N); N.W[l][q] = v * M; surv = null; out.textContent = `${F(v * M)} · it now reads ${A.forward(N, x, st.off).guess}`; const h = capHTML; capHTML = null; think('now'); capHTML = h; paintPic(); acc = A.evaluate(N, 'test', st.off).acc; meters(); } };
    }
    function undo() { if (!backup) return; backup.W.forEach((w, l) => w && N.W[l].set(w)); backup.b.forEach((w, l) => w && N.b[l].set(w)); backup = null; surv = null; st.off.clear(); acc = A.evaluate(N, 'test').acc; think('fade'); paintPic(); meters(); }

    /* ================= the guided rides ================= */
    let R = null, pic = null;
    const tourTo = k => { if (!tour || k < 0 || k >= tour.length) return; tstep = k; if (inner) inner.add = null; tour[k].go(); say(); save(); };
    const mathP = (l, i, j) => { const a = FW.a[l - 1][i], w = N.W[l][j * N.sizes[l - 1] + i]; return { a, w, c: a * w }; };
    function signalTour() {
      R = A.route(N, FW); const L = N.L, one = mathP(1, R[0], R[1]), mid = Math.min(2, L - 1), s = [];
      s.push({ go: () => { go('world'); fire(); }, words: () => ({ t: 'A picture goes in, an answer comes out', p: `${trained() ? '' : 'This network is not trained yet, so its answer will be a guess. '}Everything between is ${G.nb} neurons and ${G.nl.toLocaleString('en-US')} connections. Let us follow one signal all the way.`, b: trained() ? null : [{ t: 'Train it first', f: () => { setMode('explore'); run.play(); } }] }) });
      s.push({ go: () => go('layer', 0, null, { pose: Object.assign(POSE.layer(0), { yaw: 0.25 }) }), words: () => ({ t: 'The picture is 64 numbers', p: 'Each tile is one pixel. White ink sends a number near <b>1</b>, black sends <b>0</b>.' }) });
      s.push({ go: () => go('neuron', 0, R[0]), words: () => ({ t: `This pixel sends ${F(one.a)}`, p: `It sends the same number to every neuron of the first layer. We ride along to ${nm(1, R[1])}.` }) });
      s.push({ go: () => ride(1, R[0], R[1], { stop: true }), words: () => { const m = mathP(1, R[0], R[1]); return { t: 'On the way, the weight changes the signal', p: `The ring multiplies: ${times(m.a, m.w)}<b>${sg(m.c)}</b>. Blue weights push up, orange weights push down.${trip && trip.wait ? ' Try it: turn the weight.' : ''}`, slider: trip && trip.wait ? weightSlider(1, R[0], R[1]) : null }; } });
      s.push({ go: () => go('inside', 1, R[1], { pose: POSE.back(1, R[1]), T: 2.2 }), words: () => ({ t: 'Inside: 64 signals arrive at once', p: 'Look at the wall. It is this neuron’s own wish list: blue where it hopes for ink, orange where it does not. The bright places are the pixels of your picture.' }) });
      s.push({ go: () => { go('inside', 1, R[1], { then: () => addUp() }); }, words: () => ({ t: 'Everything is added up', p: `Every signal pushes the bead: blue to the right, orange to the left. It starts at the bias, <b>${sg(N.b[1][R[1]])}</b>, and ends at <b>z = ${F(FW.z[1][R[1]])}</b>.` }) });
      s.push({ go: () => go('inside', 1, R[1], { pose: Object.assign(POSE.inside(1, R[1]), { yaw: -0.35, d: G.r[1] * 0.62 }) }), words: () => ({ t: 'The curve decides what goes on', p: st.act === 'relu' ? `This curve is ReLU: below zero nothing leaves, above zero the sum passes unchanged. So <b>a = ${F(FW.a[1][R[1]])}</b> goes out through the gate.` : `This curve is ${A.ACT[st.act].name}. It turns z = ${F(FW.z[1][R[1]])} into <b>a = ${F(FW.a[1][R[1]])}</b>, which goes out through the gate.` }) });
      s.push({ go: () => go('neuron', 1, R[1], { pose: POSE.out(1, R[1]), T: 2.4 }), words: () => ({ t: `One number, ${N.sizes[2]} new roads`, p: `The output goes to all ${N.sizes[2]} neurons of the next layer, and each road has its own weight. We take the one that matters most here.` }) });
      s.push({ go: () => ride(2, R[1], R[2]), words: () => ({ t: 2 === L ? 'To the answer' : 'The next neuron does the same again', p: `${N.sizes[1]} inputs, one sum, one curve. But its inputs are no longer pixels. They are what the neurons of the layer before have found.` }) });
      if (L > 3) s.push({ go: () => go('layer', L - 1), words: () => ({ t: 'Deeper means combinations of combinations', p: 'The first layer compares the picture with simple patterns. Every layer after it combines the findings of the one before, so a neuron here can answer to a whole combination of patterns.' }) });
      if (L > 2) s.push({ go: () => ride(L, R[L - 1], R[L]), words: () => ({ t: `The last ride, to the neuron for ${R[L]}`, p: `It adds up the votes of ${N.sizes[L - 1]} neurons. Its score is <b>${F(FW.z[L][R[L]])}</b>.` }) });
      s.push({ go: () => go('inside', L, R[L]), words: () => ({ t: 'From score to probability', p: `All ten scores are compared (softmax). The curve shows this neuron’s share when the other nine stay as they are: <b>${pct(FW.p[R[L]])}</b>.` }) });
      s.push({ go: () => { go('layer', L); fire(); }, words: () => ({ t: `It reads a ${FW.guess}`, p: `${right()} All of it was multiplying, adding and one simple curve, ${G.nl.toLocaleString('en-US')} connections at a time.` }) });
      return s;
    }
    function learnTour() {
      if (y == null || FW.p[y] > 0.9) { const r = A.ranking(N), bad = r.filter(q => q.guess !== q.y)[0] || r[0]; if (!own && bad) { st.d = bad.i; st.nz = 0; picture(); think('fade'); paintPic(); } }
      if (y == null) { own = null; picture(); think('fade'); paintPic(); }
      const L = N.L, s = [], jw = () => FW.guess === y ? FW.p.reduce((m, p, k) => (k !== y && p > FW.p[m === y ? (y + 1) % 10 : m] ? k : m), (y + 1) % 10) : FW.guess;
      const best = () => { const g = BW.d[L], n = N.sizes[L - 1]; let k = 0, v = -1; for (let i = 0; i < n; i++) { const q = Math.abs(g[y] * FW.a[L - 1][i]); if (q > v) { v = q; k = i; } } return k; }, blame = l => { let k = 0; BW.d[l].forEach((d, j) => { if (Math.abs(d) > Math.abs(BW.d[l][k])) k = j; }); return k; };
      s.push({ go: () => go('layer', L), words: () => ({ t: `The right answer is ${y}. It got only ${pct(FW.p[y])}`, p: `The network is told the truth and compares. The neuron for <b>${y}</b> should go up, all others should go down, most of all <b>${jw()}</b>. The size of this mistake is the loss: <b>${F(BW.loss)}</b>.` }) });
      s.push({ go: () => { go('world'); fire(); }, words: () => ({ t: 'Now everything runs backward', p: 'The mistake travels back through the same connections. <b>Green</b>: make this weight larger. <b>Rose</b>: make it smaller. Bright: it matters a lot.' }) });
      s.push({ go: () => go('neuron', L, y), words: () => ({ t: `The neuron for ${y} asks for more`, p: `Its slope is p − 1 = <b>${F(BW.d[L][y])}</b>. Every connection that brought it a signal gets a share of that.` }) });
      s.push({ go: () => go('neuron', L - 1, best()), words: () => { const i = best(), a = FW.a[L - 1][i], d = BW.d[L][y]; return { t: 'What one weight is told', p: `Slope of the weight = signal × blame = ${times(a, d)}<b>${F(a * d)}</b>. ${a * d < 0 ? 'Negative: a larger weight lowers the loss, so it grows.' : a * d > 0 ? 'Positive: a smaller weight lowers the loss, so it shrinks.' : 'No signal, no change.'}` }; } });
      s.push({ go: () => { const l = Math.max(1, L - 2); go('neuron', l, blame(l)); }, words: () => { const l = Math.max(1, L - 2), j = blame(l); return { t: 'Blame is passed on', p: `${Nm(l, j)} never sees the answer. It collects blame from the ${N.sizes[l + 1]} neurons it talks to, weighted by the connections: <b>${F(BW.d[l][j], 3)}</b>. Silent neurons (ReLU at zero) get none.` }; } });
      s.push({ go: () => { go('world'); fire(); }, words: () => { const h = 0.001, M = A.copy(N); for (let l = 1; l <= L; l++) { const n = N.sizes[l - 1]; BW.d[l].forEach((d, j) => { M.b[l][j] -= h * d; for (let i = 0; i < n; i++) M.W[l][j * n + i] -= h * d * FW.a[l - 1][i]; }); } const p1 = A.forward(M, x, st.off).p[y]; return { t: `One small step: ${pct(FW.p[y])} becomes ${pct(p1)}`, p: `If every weight moves a tiny bit (0.001 × its slope, downhill), the network is already surer of ${y}. Training is this step, again and again, with 1,000 different pictures.`, b: [{ t: trained() ? 'Train from the start' : '▶&#xFE0E; Train it now', f: () => { if (trained()) reset(); setMode('explore'); run.play(); } }] }; } });
      return s;
    }

    /* ================= missions ================= */
    const hunt = (() => {
      let k = 0, msg = '', done = new Set();
      const argm = (v, f) => v.reduce((m, a, i) => (f(a) > f(v[m]) ? i : m), 0);
      const M = [
        { t: 'Find the busiest neuron', p: () => 'One neuron of <b>hidden layer 1</b> sends more than all others for this picture. Click it.', hint: 'The more a neuron sends, the brighter it glows.', ok: h => h.l === 1 && h.j === topOf(1, 1)[0], no: h => (h.l !== 1 ? `That is ${h.l === 0 ? 'a pixel' : lname(h.l).toLowerCase()}. Hidden layer 1 is right after the picture.` : `It sends ${F(FW.a[1][h.j])}. Another one sends more.`), yes: h => `Yes: ${nm(1, h.j)} sends ${F(FW.a[1][h.j])}.`, go: () => go('layer', 1) },
        { t: 'Find a silent neuron', p: () => 'Click a hidden neuron that sends exactly <b>0</b> for this picture.', hint: 'Silent neurons are dark: only their skin shows.', can: () => A.quiet(N, FW) > 0, ok: h => h.l > 0 && h.l < N.L && Math.abs(FW.a[h.l][h.j]) < 1e-9, no: h => (h.l === 0 || h.l === N.L ? 'Look in a hidden layer.' : `This one sends ${F(FW.a[h.l][h.j])}.`), yes: h => `Yes. Its sum is ${F(FW.z[h.l][h.j])}, below zero, so ReLU lets nothing out.`, go: () => go('layer', Math.min(2, N.L - 1)) },
        { t: 'Who came second?', p: () => `The network says ${FW.guess}. Click the answer with the <b>second</b> highest probability.`, hint: 'Look at the bars behind the ten answers, or point at a neuron to read its probability.', ok: h => h.l === N.L && h.j === Array.from(FW.p, (p, i) => [p, i]).sort((a, b) => b[0] - a[0])[1][1], no: h => (h.l !== N.L ? 'Click one of the ten answers on the right.' : `${h.j} got ${F(100 * FW.p[h.j], 2)}%.`), yes: h => `Yes, ${h.j} with ${F(100 * FW.p[h.j], 2)}%.`, go: () => go('layer', N.L) },
        { t: 'Find the loudest opponent', p: () => `Many neurons of the last hidden layer vote for ${FW.guess}, some vote against it. Click the one with the strongest vote <b>against</b>.`, hint: 'Its line to the answer is orange and broken, and it is thick. You are looking at the answer with all its lines.', ok: h => h.l === N.L - 1 && h.j === argm(A.parts(N, FW, N.L, FW.guess, 'index'), p => -p.c), no: h => { if (h.l !== N.L - 1) return 'Look in the last hidden layer.'; const m = mathP(N.L, h.j, FW.guess); return `Its vote is ${sg(m.c)}. ${m.c > 0 ? 'That is a vote for it.' : 'Another one is stronger.'}`; }, yes: h => `Yes: ${sg(mathP(N.L, h.j, FW.guess).c)} from ${nm(h.l, h.j)}.`, can: () => A.parts(N, FW, N.L, FW.guess).some(p => p.c < 0), go: () => go('neuron', N.L, FW.guess, { pose: (p => Object.assign(p, { yaw: 0.72, d: p.d * 1.12 }))(POSE.layer(N.L - 1)) }) },
        { t: 'Change its mind', p: () => `Click one hidden neuron to <b>silence</b> it, so that the answer is no longer ${FW.guess}. ${st.off.size ? '' : 'You may try as often as you like.'}`, hint: 'Start with the neurons that vote loudest for the answer, in the last hidden layer.', act: true, need: () => { const r = A.ranking(N).find(q => { const X = A.images('test').X[q.i]; for (let l = 1; l < N.L; l++) for (let j = 0; j < N.sizes[l]; j++) if (A.forward(N, X, new Set([A.key(l, j)])).guess !== q.guess) return true; return false; }); if (r) { own = null; st.d = r.i; st.nz = 0; st.off.clear(); picture(); think('fade'); paintPic(); } return !!r; }, go: () => go('world') }
      ];
      const next = () => { st.off.clear(); k = (k + 1) % M.length; start(); };
      function start() { msg = ''; if (!trained()) { go('world'); return; } st.off.clear(); const m = M[k]; if (m.need && !m.need()) { k = 0; } if (m.can && !m.can()) { for (let q = 0; q < 12 && !m.can(); q++) { st.d = (st.d + 1) % A.NTEST; own = null; picture(); FW = A.forward(N, x, st.off); } } think('fade'); paintPic(); M[k].go(); say(); }
      return {
        start() { k = 0; done = new Set(); start(); },
        answer(h) {
          if (!trained()) return false; const m = M[k], win = t => { msg = t; done.add(k); snd.chord([0, 2, 4, 7]); say(); };
          if (m.act) { if (h.l === 0 || h.l === N.L) { msg = 'Click a neuron in a hidden layer.'; say(); return true; } const was = A.forward(N, x).guess; st.off = new Set([A.key(h.l, h.j)]); think('wave'); paintPic(); if (FW.guess !== was) win(`Without ${nm(h.l, h.j)} it reads ${FW.guess} instead of ${was}.`); else { msg = `Without ${nm(h.l, h.j)} it still reads ${was}. The others make up for it.`; say(); } return true; }
          if (m.ok(h)) win(m.yes(h)); else { msg = m.no(h); say(); } return true;
        },
        say() { const m = M[k]; if (!trained()) { caption({ k: 'Missions', t: 'Train the network first', p: 'A random network has nothing to find yet.', b: [{ t: '▶&#xFE0E; Train it', on: true, f: () => run.play() }] }); return; } const ok = done.has(k); caption({ k: `Mission ${k + 1} of ${M.length} · ${done.size} solved`, t: m.t, p: msg ? `${ok ? '<b>Solved.</b> ' : ''}${msg}` : m.p(), b: [{ t: 'Show me the place', f: () => { M[k].go(); } }, { t: 'Hint', f: () => { msg = m.hint; say(); } }, { t: k === M.length - 1 ? 'Start again' : 'Next mission', on: ok, f: next }] }); }
      };
    })();

    /* ================= cinema: the world shows itself ================= */
    // o.back: it plays behind the title, before anyone has entered. o.full: it fills the window, like the class tour's Present, and gives the page back at its end
    let cineFull = false;
    function setCinema(v, o) {
      o = o || {};
      if (!v) {
        if (!cinema) return; cinema = null; wo.classList.remove('noui', 'cine'); if (cineFull) { cineFull = false; setFull(false); } modes.querySelector('[data-m="explore"]').setAttribute('aria-pressed', st.mode === 'explore'); bCine.setAttribute('aria-pressed', false);
        if (mine) { const t = mine; mine = null; turn = true; useNet(t); go('world'); } else if (trip) go('neuron', V.l, V.j); else if (V.lev === 'world') go('world'); else { say(); refreshCard(); save(); } meters(); return;
      }
      if (cinema) return; if (o.full && !wo.classList.contains('wo-full')) { cineFull = true; setFull(true); } if (tour || st.mode !== 'explore') setMode('explore', true); if (mine || !trained()) { const f = movieNet(); if (f.step < STEPS) f.run(STEPS - f.step); if (!mine) mine = T; useNet(f); }
      wo.classList.add('noui', 'cine'); modes.querySelector('[data-m="explore"]').setAttribute('aria-pressed', false); bCine.setAttribute('aria-pressed', true); let t = 0, k = -1; const rnd = n => Math.floor(Math.random() * n);
      // Most of the film shows the whole network (the instructor's wish, Dec 31, 2026): it circles, rides into one neuron, pulls back out and sweeps over the top.
      // orbit: from one side of the network to another, everything in view all the time; `in`: how long the camera takes to get there from where it is
      let orbit = null; const swing = (a, b, T, inn) => { V.lev = 'world'; dirty = true; hov = null; flight = null; say(); refreshCard(); orbit = { a, b, T, inn, t: 0, w: 0, from: { t: cam.t.slice(), d: cam.d, yaw: cam.yaw, pit: cam.pit, fov: cam.fov } }; };
      const turning = dt => {
        const q = orbit; q.t += dt; flight = null; if (q.w !== wo.clientWidth * 1e4 + wo.clientHeight) { q.w = wo.clientWidth * 1e4 + wo.clientHeight; q.f = free('world'); }
        const u = clamp(q.t / q.T, 0, 1.2), tall = q.f.asp * q.f.fx / q.f.fy < 0.95, yw = mix(q.a[0], q.b[0], u), p = POSE.whole({ yaw: !tall ? yw : yw > PI / 2 ? PI - (PI - yw) * 0.6 : yw * 0.6, pit: mix(q.a[1], q.b[1], u) + (tall ? 0.10 : 0), f: q.f }), e = ease(clamp(q.t / q.inn, 0, 1)), o = q.from;
        cam.t = mix3(o.t, p.t, e); cam.d = Math.exp(mix(Math.log(o.d), Math.log(p.d), e)); cam.yaw = mix(near2(p.yaw, o.yaw), p.yaw, e); cam.pit = mix(o.pit, p.pit, e); cam.fov = mix(o.fov, p.fov, e);
      };
      // each shot returns its length; together 38, which at pace() 1.9 is one round in 20 seconds
      const shots = [() => { nextPic(1 + rnd(150)); swing([0.40, 0.10], [1.00, 0.26], 10, 3); return 10; },
        // the neuron votes for the answer, so the ride is a part of what decides
        () => { orbit = null; const l = 1 + rnd(N.L - 1), up = l === N.L - 1 ? A.parts(N, FW, N.L, FW.guess).filter(p => p.c > 0).slice(0, 3) : []; let i = topOf(l - 1, 5)[rnd(5) % N.sizes[l - 1]], j = A.goes(N, FW, l - 1, i)[0].j; if (up.length) { j = up[rnd(up.length)].i; i = A.parts(N, FW, l, j)[0].i; } ride(l, i, j); return 8.5; },
        () => { swing([0.55, 0.20], [0.86, 0.34], 8, 4.2); fire(); return 8; },
        () => { nextPic(1 + rnd(150)); swing([2.62, 0.34], [2.12, 0.14], 11.5, 4); return 11.5; }];
      cinema = dt => { t -= dt; if (t <= 0 && !trip) { k = (k + 1) % shots.length; t += shots[k](); if (t < 1) t = 1; } if (orbit) turning(dt); else if (!flight && !trip) cam.yaw += dt * 0.05; }; cinema.t0 = now;
    }

    /* ================= controls ================= */
    const top = el(wo, 'div', 'wo-top'), sp = el(top, 'div', 'wo-tools wo-p only-s'); sp.innerHTML = `<button type="button" data-x="deck" title="Controls" aria-label="Controls">${ico('deck')}</button><button type="button" data-x="card" title="Explain" aria-label="Explain">${ico('info')}</button>`;
    sp.addEventListener('click', e => { const b = e.target.closest('[data-x]'); if (!b) return; const c = 'show' + b.dataset.x, o = c === 'showdeck' ? 'showcard' : 'showdeck'; wo.classList.remove(o); wo.classList.toggle(c); meters(); paintPic(); });
    const modes = el(top, 'nav', 'wo-modes wo-p'); modes.setAttribute('aria-label', 'Ways to travel'); modes.innerHTML = '<button type="button" data-m="cinema" aria-pressed="false">Cinema</button>' + [['explore', 'Explore'], ['signal', 'Follow the signal'], ['learn', 'How it learns'], ['hunt', 'Missions']].map(([k, t]) => `<button type="button" data-m="${k}">${t}</button>`).join('') + Object.entries(MODS).filter(([, m]) => m.bar).map(([k, m], i) => `<button type="button" data-m="${k}"${i ? '' : ' class="wo-apart"'} title="${m.s}">${m.t}</button>`).join('') + '<button type="button" class="wo-more" aria-haspopup="true" aria-expanded="false" aria-pressed="false">More</button>';
    const bCine = modes.querySelector('[data-m="cinema"]'); modes.addEventListener('click', e => { const b = e.target.closest('[data-m]'); if (!b) return; asked = null; b.scrollIntoView({ block: 'nearest', inline: 'center' }); b.dataset.m === 'cinema' ? setCinema(!cinema, { full: true }) : (setCinema(false), setMode(b.dataset.m)); });
    /* the menu of the guests */
    const bMore = modes.querySelector('.wo-more'), menu = el(wo, 'div', 'wo-menu wo-p'); menu.hidden = true; let xrOK = false;
    const paintMenu = () => { let g = ''; menu.innerHTML = Object.entries(MODS).filter(([, m]) => (!m.bar || modes.scrollWidth > modes.clientWidth + 1) && (!m.xr || xrOK)).map(([k, m]) => `${m.g !== g ? `<h4>${(g = m.g)}</h4>` : ''}<button type="button" data-g="${k}" aria-pressed="${m.tool ? over === kits[k] && !!over : st.mode === k}">${m.t}<small>${m.s}</small></button>`).join(''); { const m = MODS[st.mode], own = m && !m.bar; bMore.textContent = own ? m.t : 'More'; bMore.setAttribute('aria-pressed', !!own); } };
    const openMenu = v => { if (v) paintMenu(); menu.hidden = !v; bMore.setAttribute('aria-expanded', v); if (v) { const a = wo.getBoundingClientRect(), b = bMore.getBoundingClientRect(); menu.style.top = b.bottom - a.top + 8 + 'px'; menu.style.left = clamp(b.right - a.left - menu.offsetWidth, 6, a.width - menu.offsetWidth - 6) + 'px'; menu.querySelector('button').focus({ preventScroll: true }); } };
    bMore.addEventListener('click', () => openMenu(menu.hidden));
    menu.addEventListener('click', e => { const b = e.target.closest('[data-g]'); if (!b) return; openMenu(false); const k = b.dataset.g; if (cinema) setCinema(false); if (MODS[k].tool) openTool(k); else setMode(k); try { cv.focus({ preventScroll: true }); } catch (x) { /* old browser */ } });
    menu.addEventListener('keydown', e => { const L = [...menu.querySelectorAll('button')], i = L.indexOf(document.activeElement); if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { L[(i + (e.key === 'ArrowDown' ? 1 : -1) + L.length) % L.length].focus(); e.preventDefault(); e.stopPropagation(); } else if (e.key === 'Escape') { openMenu(false); bMore.focus(); e.preventDefault(); e.stopPropagation(); } });
    wo.addEventListener('pointerdown', e => { if (!menu.hidden && !menu.contains(e.target) && !bMore.contains(e.target)) openMenu(false); }, true);
    if (navigator.xr && navigator.xr.isSessionSupported) navigator.xr.isSessionSupported('immersive-vr').then(v => { xrOK = v; if (!menu.hidden) paintMenu(); }).catch(() => {});
    const tools = el(top, 'div', 'wo-tools wo-p'), roomy = matchMedia('(min-width:761px) and (min-height:501px)'), seat = () => (roomy.matches ? wo : top).appendChild(tools); seat(); roomy.addEventListener('change', seat); tools.innerHTML = `<button type="button" data-t="snd" aria-pressed="false"></button><button type="button" data-t="sky"></button><button type="button" data-t="ui" class="not-s"></button><button type="button" data-t="full"></button>`;
    const tb = k => tools.querySelector(`[data-t="${k}"]`), name = (k, i, t) => { const b = tb(k); b.innerHTML = ico(i); b.title = t; b.setAttribute('aria-label', t); };
    const paintTools = () => { name('snd', snd.on ? 'snd' : 'mute', snd.on ? 'Turn the sound off' : 'Turn the sound on'); tb('snd').setAttribute('aria-pressed', snd.on); name('sky', st.sky === 'night' ? 'sun' : 'moon', st.sky === 'night' ? 'Daylight, for a bright room' : 'Night'); name('ui', 'eye', wo.classList.contains('noui') ? 'Show the panels' : 'Hide the panels'); name('full', wo.classList.contains('wo-full') ? 'x' : 'full', wo.classList.contains('wo-full') ? 'Back to the page (Esc)' : 'Fill the window'); if (api.home) { const b = tb('full'); b.className = 'wo-home'; b.textContent = 'To the course'; b.title = 'To the home page of the course (Esc)'; b.setAttribute('aria-label', 'To the course'); } };
    tools.addEventListener('click', e => { const b = e.target.closest('[data-t]'); if (!b) return; const k = b.dataset.t; if (k === 'snd') { snd.toggle(); try { localStorage.setItem('worldSound', snd.on ? 'on' : 'off'); } catch (e) { /* storage unavailable */ } } if (k === 'sky') setSky(st.sky === 'night' ? 'day' : 'night'); if (k === 'ui') { wo.classList.toggle('noui'); if (cinema) setCinema(false); } if (k === 'full') setFull(!wo.classList.contains('wo-full')); paintTools(); });
    // api.home: the world is the welcome of the site (js/welcome.js), so leaving the full window means leaving for the home page
    function setFull(v) { if (!v && api.home) { api.home(); return; } wo.classList.toggle('wo-full', v); document.documentElement.classList.toggle('wo-lock', v); paintTools(); if (stage && stage.home && !flight) fly(stage.home(), 0.9); else if (V.lev === 'world' && !flight) fly(POSE.world(), 0.9); }
    function setSky(s) { st.sky = s; wo.dataset.sky = s; E.build(stage ? stage.build(s) : S3.build(G, s)); if (act && act.sky) act.sky(s); if (inner) { const { l, j } = inner; inner = null; setInner(l, j); } dirty = true; paintPic(); meters(); paintMap(); say(); save(); }
    /* ================= guests: modes and tools from files of their own (MODS) =================
       A file sets window.WorldMods[id] = ctx => mod. Everything in mod is optional:
         start(arg)   the mode opens; arg: the link's values (strings) or what mod.save() gave the class tour        stop()   it closes
         say()        → { k, t, p, b: [{ t, f, on, no }], slider } the words at the foot, or null for the usual ones
         explain()    → the card on the right (PG.inspector's format), or null for the usual one
         frame(dt, now) every picture · thought(how) after every think() · labels(small) call ctx.lab() here · hear() → what the sound follows
         hit(h)       a click on a neuron, true: taken · back() Escape · enter() Enter · side(d) [ and ] · key(e) · sky(s) · save() → link values
       ctx.stage(o) puts a scene of its own in place of the network (o: null = back): { build(sky) → what E.build takes, home() → camera pose,
         draw(now) → changes to the picture's settings, pick(px, py) → { p, r, l, j }, min, max (camera distance), calm: no slow turn } */
    const kits = {}; let asked = null, panelEl = null, dead = false;
    async function loadMod(k) {
      if (kits[k]) return kits[k];
      const t = setTimeout(() => { if (asked === k) caption({ k: MODS[k].t, t: 'One moment', p: 'This part of the world is loading.', b: [] }); }, 250); let ok = true; for (const f of MODS[k].f) if (!(ok = await addScript(f))) break; clearTimeout(t); if (dead) return null;
      if (ok) try { kits[k] = kits[k] || window.WorldMods[k](ctx); } catch (e) { console.error(e); }
      if (!kits[k] && asked === k) { asked = null; setMode('explore'); caption({ k: MODS[k].t, t: 'This part could not be loaded', p: 'Check the connection and open it again from the menu.', b: [{ t: 'Try again', on: true, f: () => (MODS[k].tool ? openTool(k) : setMode(k)) }] }); }
      return kits[k];
    }
    async function openTool(k) { if (over && over === kits[k]) { closeTool(); return; } asked = k; const m = await loadMod(k); if (!m || asked !== k) return; asked = null; closeTool(); over = m; if (m.start) m.start({}); say(); }
    function closeTool() { if (!over) return; const o = over; over = null; if (o.stop) o.stop(); if (o === kits.tour && P.ct) { P.ct = null; save(); } say(); }
    function setStage(o) {
      if (!o && !stage) return; if (trip) endTrip(); flight = null; tubeOut = null; wave = null; anim = null; inner = null; E.inner(null); hov = null; stage = o; wo.classList.toggle('staged', !!o); idle = 0;
      if (o) { V.lev = 'stage'; E.build(o.build(st.sky)); const h = o.home ? o.home() : { t: [0, 0, 0], d: 60, yaw: 0.8, pit: 0.2, fov: 44 }; Object.assign(cam, h, still ? {} : { d: h.d * 1.5, yaw: h.yaw - 0.5 }); cut = 1; lastEye = null; if (!still) fly(h, 2.6); }
      else { V.lev = 'world'; E.build(S3.build(G, st.sky)); shown = null; Object.assign(cam, POSE.world()); cut = 1; lastEye = null; }
      dirty = true; wo.dataset.lev = V.lev;
    }
    function leaveMod() {
      if (!act) return; const a = act; act = null; try { if (a.stop) a.stop(); } catch (e) { console.error(e); } if (panelEl) { panelEl.remove(); panelEl = null; } wo.classList.remove('modpanel', 'nocard', 'showdeck', 'showcard');
      setStage(null); if (kept) { own = kept.own; ownY = kept.y; kept = null; picture(); } showNet(null); think('now'); paintPic();
    }
    // the controls of a guest in place of the usual ones; returns the empty panel
    function panel(title) { if (panelEl) panelEl.remove(); panelEl = el(wo, 'aside', 'wo-deck wo-mod wo-p'); panelEl.setAttribute('aria-label', title || 'Controls'); wo.classList.add('modpanel'); if (title) panelEl.innerHTML = `<h3 style="margin:0">${title}</h3>`; return panelEl; }
    // a picture of the guest's own (64 numbers and its right answer, or null); the visitor's picture comes back when the mode closes. X null: now
    function showPicture(X, label, how) { if (X) { if (!kept) kept = { own, y: ownY }; own = Float64Array.from(X); ownY = label == null ? null : label; } else if (kept) { own = kept.own; ownY = kept.y; kept = null; } picture(); think(how || 'fade'); paintPic(); }
    const askTrain = why => ({ k: MODS[st.mode] ? MODS[st.mode].t : '', t: 'Train the network first', p: why, b: [{ t: '▶&#xFE0E; Train it', on: true, no: run.playing(), f: () => run.play() }, { t: 'Use the trained one', f: () => { run.stop(); const f = trainedNet(); film = null; useNet(f); fire(); if (act && act.ready) act.ready(); say(); refreshCard(); save(); } }] });
    const trainedNet = () => { if (!lent && T.step >= STEPS) return T; const f = filmNet(); if (f.step < STEPS) f.run(STEPS - f.step); return f; };   // the visitor's own if it is trained, else the film's copy
    // where the visitor is and what they see, as plain data, and the way back there (the class tour)
    const snapshot = () => ({ mode: act || st.mode !== 'explore' ? st.mode : 'explore', step: tour ? tstep : null, d: st.d, nz: st.nz, own: own && !kept ? Array.from(own, v => +v.toFixed(3)) : null, y: ownY, show: st.show, lines: st.lines, off: [...st.off], lev: V.lev === 'ride' ? 'neuron' : V.lev, l: V.l, j: V.j, cam: V.lev === 'ride' ? null : { t: cam.t.map(v => +v.toFixed(3)), d: +cam.d.toFixed(3), yaw: +cam.yaw.toFixed(4), pit: +cam.pit.toFixed(4), fov: +cam.fov.toFixed(2) }, extra: act && act.save ? act.save() : null });
    async function visit(s, secs) {
      if (cinema) setCinema(false); if (MODS[s.mode]) { asked = s.mode; if (!await loadMod(s.mode)) return false; asked = null; }
      st.show = s.show || st.show; st.lines = s.lines || 's'; if (act || tour || s.mode !== st.mode || MODS[s.mode]) leaveMod();
      own = s.own ? Float64Array.from(s.own) : null; ownY = s.y == null ? null : s.y; ink = null; st.d = clamp(s.d || 0, 0, A.NTEST - 1); st.nz = s.nz || 0; nz.set(st.nz, true); picture();
      if (s.mode !== 'explore' || st.mode !== 'explore') setMode(s.mode, true, s.extra || {}); if (tour && s.step != null) { tourTo(s.step); return true; }
      if (!act) st.off = new Set(s.off || []); ranks = null; think('fade'); paintPic(); const lev = ['layer', 'neuron', 'inside'].includes(s.lev) && s.l <= N.L && (s.lev === 'layer' || s.j < N.sizes[s.l]) ? s.lev : 'world';
      if (stage) { if (s.cam) fly(s.cam, secs || 2.4); } else go(lev, s.l, s.j, { pose: s.cam && lev === s.lev ? s.cam : null, T: secs || null }); return true;
    }
    const ctx = {
      A, S3, E, PG, el, F, esc, cam, V, st, wo, cv, still, TOUCH, snd, params: P, STEPS, SIZES, MODS, clamp, mix, mix3, smooth, sg, sgn, PI,
      get N() { return N; }, get T() { return T; }, get G() { return G; }, get x() { return x; }, get y() { return y; }, get FW() { return FW; }, get BW() { return BW; }, get acc() { return acc; }, get now() { return now; }, get flight() { return flight; }, get trip() { return trip; }, get lent() { return lent; }, get cinema() { return !!cinema; }, get capEl() { return capEl; }, get hov() { return hov; }, get shown() { return shown; }, get maxA() { return maxA; }, get open() { return act; }, get inner() { return inner; }, get run() { return run; },
      trained, training: () => run.playing(), trainedNet, askTrain, showNet, showPicture, think: how => think(how), fire, nextPic, hard: () => A.ranking(N), pct, right, nm, Nm, lname, topOf,
      go, hit: h => hit(h), ride, fly, fit, free, POSE, dir, eyeOf, lab, proj, pickFrom, zoom, stepOut, setMode, setCinema: v => setCinema(v), closeTool, setFull, setSky, stage: setStage, panel, nocard: v => wo.classList.toggle('nocard', v !== false),
      say, refreshCard: () => refreshCard(), save: () => save(), snapshot, visit, redraw: () => { dirty = true; }, step: dt => step(dt), pause(v, train) { on = !v; trains = !!train; last = 0; }, view: () => view
    };
    function setMode(m, stay, arg) {
      if (MODS[m] && !kits[m]) { asked = m; loadMod(m).then(k => { if (k && asked === m) { asked = null; setMode(m, stay, arg); } }); return; }
      asked = null; leaveMod(); st.mode = m; modes.querySelectorAll('[data-m]').forEach(b => b.dataset.m !== 'cinema' && b.setAttribute('aria-pressed', b.dataset.m === m)); tour = null; if (inner) inner.add = null; st.off.clear();
      if (m === 'signal') { think('now'); tour = signalTour(); tstep = 0; } else if (m === 'learn') { tour = learnTour(); tstep = 0; }
      ranks = null; dirty = true; think('fade'); if (tour) tourTo(0); else if (m === 'hunt') hunt.start(); else if (!stay && !MODS[m]) go('world');
      if (MODS[m]) { if (V.lev !== 'world') go('world'); act = kits[m]; try { if (act.start) act.start(arg || {}); } catch (e) { console.error(e); setMode('explore'); return; } }
      paintMenu(); say(); refreshCard(); save();
    }
    const deck = el(wo, 'aside', 'wo-deck wo-p'); deck.setAttribute('aria-label', 'Controls');
    const sT = el(deck, 'section', '', '<h3>Train the network</h3>'), run = PG.runner(sT, {
      speeds: [['Slow', 0.5], ['Normal', 1.5], ['Fast', 6]], speed: 1, playLabel: 'Train', stepLabel: 'One step', visible: () => on || trains,
      step() { if (lent) showNet(null); if (T.step >= goal) goal = T.step + STEPS; backup = null; T.next(); surv = null; return T.step < goal; },
      draw() { if (tour) { const s = tstep, m = st.mode; tour = m === 'learn' ? learnTour() : signalTour(); tstep = s; } if (T.step % 8 === 0 || !run.playing()) acc = A.evaluate(N, 'test').acc; think('now'); paintPic(); meters(); if (!run.playing()) save(); },
      reset() { P.tr = 0; newNet(); if (V.lev !== 'world') go('world'); }, toEnd() { if (lent) showNet(null); while (T.step < goal) T.next(); surv = null; },
      done() { fire(); if (act && act.ready) act.ready(); say(); refreshCard(); snd.chord([0, 2, 4, 7, 9]); }
    });
    const reset = () => { run.stop(); P.tr = 0; newNet(); think('fade'); paintPic(); meters(); paintMap(); };
    const met = PG.ui.metrics(sT, ['Right on new digits', 'Loss now']), curve = el(sT, 'canvas', 'wo-curve'); curve.setAttribute('role', 'img'); curve.setAttribute('aria-label', 'Loss during training');
    const cssv = n => getComputedStyle(wo).getPropertyValue(n).trim();
    function meters() {
      met.set(pct(acc), lent && lent.loss != null ? F(lent.loss) : T.last ? F(T.last.loss) : '–'); const r = curve.getBoundingClientRect(), k = 2; if (!r.width) return; curve.width = r.width * k; curve.height = r.height * k; const c = curve.getContext('2d'); c.scale(k, k); const h = T.hist, w = r.width, H = r.height, M = 2.6; c.strokeStyle = cssv('--line'); c.beginPath(); c.moveTo(0, H - 0.5); c.lineTo(w, H - 0.5); c.stroke(); if (h.length < 2) { c.fillStyle = cssv('--ink-2'); c.font = '500 11.5px ' + cssv('--ui'); c.fillText('The loss will fall here.', 2, H / 2 + 4); return; }
      let e = h[0]; c.beginPath(); h.forEach((v, i) => { e = mix(e, v, 0.12); const X = i / Math.max(STEPS, h.length) * w, Y = H - 2 - Math.min(1, e / M) * (H - 5); i ? c.lineTo(X, Y) : c.moveTo(X, Y); }); c.strokeStyle = cssv('--p-gold'); c.lineWidth = 2; c.lineJoin = 'round'; c.stroke();
    }
    const sP = el(deck, 'section', '', `<h3>The picture it reads</h3><div class="wo-pic"><canvas class="wo-pad" width="208" height="208" role="img" aria-label="Drawing pad: draw a digit"></canvas><div class="say"></div></div><div class="wo-row"><button type="button" class="btn" data-p="-1" aria-label="Previous picture">◀&#xFE0E;</button><button type="button" class="btn" data-p="1" aria-label="Next picture">▶&#xFE0E;</button><button type="button" class="btn" data-p="hard">A hard one</button><button type="button" class="btn" data-p="clear" title="Empty the pad and draw">Draw</button></div>`);
    const pad = sP.querySelector('.wo-pad'), sayP = sP.querySelector('.say'), PN = 64; let ink = null, pen = null, hint = false;
    const nz = PG.ui.slider(sP, { label: 'Noise', min: 0, max: 0.6, step: 0.05, value: st.nz, fmt: v => F(v), onInput(v) { st.nz = v; own = null; ink = null; picture(); think('now'); paintPic(); save(); } });
    function nextPic(d) { own = ownY = kept = null; ink = null; hint = false; st.off.clear(); st.d = (st.d + d + A.NTEST) % A.NTEST; picture(); think('wave'); paintPic(); save(); if (tour) { const m = st.mode; setMode(m); } }
    let hardAt = 0;
    sP.addEventListener('click', e => { const b = e.target.closest('[data-p]'); if (!b) return; const p = b.dataset.p; if (p === 'hard') { const r = A.ranking(N); st.nz = 0; nz.set(0, true); nextPic(r[hardAt++ % 8].i - st.d); } else if (p === 'clear') { ink = new Uint8Array(PN * PN); own = new Float64Array(64); ownY = null; hint = true; picture(); think('fade'); paintPic(); } else nextPic(+p); });
    function paintPic() {
      const c = pad.getContext('2d'), n = 208 / 8; c.fillStyle = '#05070e'; c.fillRect(0, 0, 208, 208); for (let i = 0; i < 64; i++) { const v = x[i]; c.fillStyle = `rgb(${Math.round(10 + 190 * v)},${Math.round(14 + 215 * v)},${Math.round(26 + 229 * v)})`; c.fillRect((i & 7) * n + 1, (i >> 3) * n + 1, n - 2, n - 2); }
      if (ink && pen) { c.fillStyle = 'rgba(255,210,110,.9)'; const m = 208 / PN; for (let q = 0; q < ink.length; q++) if (ink[q]) c.fillRect((q % PN) * m, Math.floor(q / PN) * m, m + 0.5, m + 0.5); }
      if (hint && !(ink && ink.some(Boolean))) { c.fillStyle = '#cfd8ee'; c.font = '600 22px ' + cssv('--ui'); c.textAlign = 'center'; c.fillText('Draw a digit', 104, 110); }
      sayP.innerHTML = `It reads<b>${FW.guess}</b>${pct(FW.p[FW.guess])} sure${y == null ? '' : `<br>${FW.guess === y ? 'and it is right' : `but it is a ${y}`}`}`;
    }
    const dab = e => { const r = pad.getBoundingClientRect(), X = (e.clientX - r.left) / r.width * PN, Y = (e.clientY - r.top) / r.height * PN, a = pen.p || [X, Y], k = Math.ceil(Math.hypot(X - a[0], Y - a[1])) + 1, w = 3.4; for (let s = 0; s <= k; s++) { const u = mix(a[0], X, s / k), v = mix(a[1], Y, s / k); for (let j = Math.floor(v - w); j <= v + w; j++) for (let i = Math.floor(u - w); i <= u + w; i++) if (i >= 0 && j >= 0 && i < PN && j < PN && (i - u) ** 2 + (j - v) ** 2 <= w * w) ink[j * PN + i] = 1; } pen.p = [X, Y]; };
    pad.addEventListener('pointerdown', e => { pad.setPointerCapture(e.pointerId); if (!ink || !own) { ink = new Uint8Array(PN * PN); } pen = { p: null }; hint = false; ownY = null; dab(e); own = A.fromDrawing(ink, PN); picture(); think('now'); paintPic(); });
    pad.addEventListener('pointermove', e => { if (!pen) return; dab(e); own = A.fromDrawing(ink, PN); picture(); think('now'); paintPic(); });
    ['pointerup', 'pointercancel'].forEach(k => pad.addEventListener(k, () => { if (!pen) return; pen = null; picture(); think('wave'); paintPic(); }));
    const sV = el(deck, 'details', '', '<summary>What the lines show</summary>'); sV.open = true;
    const segL = PG.ui.seg(sV, { label: '', options: [['s', 'Signals', 'weight × what is sent now'], ['w', 'Weights', 'the strength of the connection, whatever is sent']], value: st.lines, onChange(v) { st.lines = v; ranks = null; dirty = true; save(); } });
    PG.ui.slider(sV, { label: 'Strongest lines shown', min: 2, max: 100, step: 1, value: st.show, fmt: v => v + '%', onInput(v) { st.show = v; ranks = null; dirty = true; }, onChange: save });
    el(sV, 'p', 'pg-note', '<span style="color:var(--p-blue)">Blue, whole line</span>: pushes up. <span style="color:var(--p-orange)">Orange, broken line</span>: pushes down.').style.marginTop = '8px';
    const sN = el(deck, 'details', '', '<summary>Build another network</summary>'); sN.open = true;
    PG.ui.select(sN, { label: 'Hidden neurons', options: Object.entries(SIZES).map(([k, v]) => [k, v[0]]), value: st.size, onChange(v) { st.size = v; rebuild(); } });
    PG.ui.select(sN, { label: 'Activation', options: Object.entries(A.ACT).map(([k, v]) => [k, v.name]), value: st.act, onChange(v) { st.act = v; rebuild(); } });
    PG.ui.select(sN, { label: 'Learning rate', options: Object.entries(RATES).sort((a, b) => a[0] - b[0]), value: String(st.lr), onChange(v) { st.lr = +v; rebuild(); } });
    PG.ui.buttons(sN, [{ label: 'New random start', onClick() { st.seed = 1 + (st.seed % 50); rebuild(); } }]).el.style.marginTop = '8px';
    PG.ui.check(sN, { label: 'Labels in the world', value: st.labels, onChange(v) { st.labels = v; save(); } });
    function rebuild() { reset(); if (st.mode !== 'explore') setMode('explore'); else go('world'); save(); }

    /* ---------- the little map ---------- */
    const map = el(wo, 'div', 'wo-map wo-p'); let mapDot = null;
    function paintMap() {
      const X = l => 20 + 192 * l / N.L; let h = ''; for (let l = 0; l <= N.L; l++) { const n = Math.min(9, Math.max(3, Math.round(Math.sqrt(N.sizes[l])))), c = `rgb(${S3.tintOf(st.sky, l, N.L).map(v => Math.round(v * 255)).join(',')})`; h += `<g data-l="${l}"><rect x="${X(l) - 15}" y="2" width="30" height="58" fill="transparent"/>`; for (let k = 0; k < n; k++) h += l ? `<circle cx="${X(l)}" cy="${26 + (k - (n - 1) / 2) * 5}" r="2" fill="${c}"/>` : `<rect x="${X(l) - 2}" y="${24 + (k - (n - 1) / 2) * 5}" width="4" height="4" fill="${c}"/>`; h += `<text x="${X(l)}" y="60" text-anchor="middle">${l === 0 ? 'picture' : l === N.L ? 'answers' : 'layer ' + l}</text></g>`; }
      map.innerHTML = `<svg viewBox="0 0 232 66" role="img" aria-label="Map: where you are in the network">${h}<path class="me" d="M-7 -5.500L7 0L-7 5.500L-3.500 0Z" fill="var(--p-gold)" stroke="var(--surface)" stroke-width="1"/></svg>`; mapDot = map.querySelector('.me');
    }
    map.addEventListener('click', e => { const g = e.target.closest('[data-l]'); if (g) { if (st.mode === 'signal' || st.mode === 'learn') setMode('explore', true); go('layer', +g.dataset.l); } });

    /* ================= the card on the right: the numbers ================= */
    const cardEl = el(wo, 'aside', 'wo-card wo-p'); cardEl.setAttribute('aria-label', 'Explanation');
    const TX = PG.tex, thumb = (X, k) => `<canvas width="8" height="8" data-th="${k}"></canvas>`;
    const listIn = (l, j, n) => `<ul class="wo-lst">${A.parts(N, FW, l, j).slice(0, n).map(p => `<li><button type="button" data-ride="${l},${p.i},${j}" style="--c:${sgn(p.c)}" title="Ride along this connection">${l === 1 ? `row ${(p.i >> 3) + 1}, column ${(p.i & 7) + 1}` : Nm(l - 1, p.i)}<b>${times(p.a, p.w)}${sg(p.c)}</b></button></li>`).join('')}</ul>`;
    const listOut = (l, j, n) => `<ul class="wo-lst">${A.goes(N, FW, l, j).slice(0, n).map(p => `<li><button type="button" data-ride="${l + 1},${j},${p.j}" style="--c:${sgn(p.w)}" title="Ride along this connection">${Nm(l + 1, p.j)}<b>× ${F(p.w)} ${PG.eq(PG.rnd(l === N.L ? FW.p[j] : FW.a[l][j], 2) * PG.rnd(p.w, 2), p.c, 2)} ${sg(p.c)}</b></button></li>`).join('')}</ul>`;
    function explain() {
      if (!FW) return { kicker: 'The whole network', title: 'World of neurons', body: '' };
      if (act && act.explain) { const c = act.explain(); if (c) return c; } if (stage) return { kicker: '', title: '', body: '' };
      const L = N.L, lt = V.lev, gold = 'var(--p-gold)';
      if (lt === 'world' || (lt === 'layer' && V.l === L)) {
        const o = Array.from(FW.p, (p, k) => [p, k]); return { kicker: lt === 'world' ? 'The whole network' : 'The answers', color: gold, title: `${A.nParams(N).toLocaleString('en-US')} numbers that can learn`, body: `<div class="wo-bars" role="img" aria-label="Probabilities of the ten digits">${o.map(([p, k]) => `<i data-d="${k}" style="height:${Math.max(1, 100 * p)}%;background:${k === FW.guess ? gold : 'var(--p-slate)'}"></i>`).join('')}</div>`, rows: [['It reads', `${FW.guess}, ${pct(FW.p[FW.guess])}`], ['Truth', y == null ? 'your drawing' : y], ['Layers', N.sizes.join(' → ')], ['Connections', G.nl.toLocaleString('en-US')], ['Hidden neurons silent now', `${A.quiet(N, FW)} of ${G.nb - 10}`]], foot: (backup || st.off.size ? '<button type="button" class="btn" data-a="undo">Undo your changes</button> ' : '') + 'Every number here is read from the network you see.' };
      }
      if (lt === 'layer') { const l = V.l, tops = l ? topOf(l, 5) : []; return { kicker: lname(l), color: gold, title: l ? `${N.sizes[l]} neurons with ${N.sizes[l - 1]} weights each` : '8 × 8 pixels', tex: l ? `\\mathbf a^{(${l})} = f\\!\\left(\\mathbf W^{(${l})}\\mathbf a^{(${l - 1})} + \\mathbf b^{(${l})}\\right)` : null, body: l ? `<p>All sums of the layer in one line. <b>W</b> has ${N.sizes[l]} rows (neurons) and ${N.sizes[l - 1]} columns (inputs).</p><p>Most active now:</p><ul class="wo-lst">${tops.map(j => `<li><button type="button" data-n="${l},${j}" style="--c:var(--p-teal)">${Nm(l, j)}<b>${F(FW.a[l][j])}</b></button></li>`).join('')}</ul>` : '<p>The picture was made by scaling a handwritten digit down to 8 × 8 cells. 0 is empty, 1 is full of ink.</p>' }; }
      if (lt === 'ride') { const l = V.l, m = mathP(l, V.i, V.j); return { kicker: 'One connection', color: sgn(m.w), title: `${Nm(l - 1, V.i)} → ${nm(l, V.j)}`, tex: `w\\,a = ${TX.n(m.w, 2)} \\times ${TX.n(m.a, 2)} ${PG.eq(PG.rnd(m.w, 2) * PG.rnd(m.a, 2), m.c, 2, true)} ${TX.n(m.c, 2)}`, body: `<p>${m.w >= 0 ? 'A positive weight: the more is sent, the more it pushes the next neuron <b>up</b>.' : 'A negative weight: the more is sent, the more it pushes the next neuron <b>down</b>.'}</p><p>Learning changes only these weights and the biases. The shape of the network stays.</p>` }; }
      const l = V.l, j = V.j; if (l === 0) return { kicker: 'A pixel', color: gold, title: Nm(0, j), rows: [['Brightness', F(FW.a[0][j])], ['Sent to', `${N.sizes[1]} neurons`]], body: `<p>Its strongest roads now:</p>${listOut(0, j, 5)}` };
      const z = FW.z[l][j], a = FW.a[l][j], P0 = A.parts(N, FW, l, j), rest = P0.slice(3).reduce((s, p) => s + p.c, 0), b = N.b[l][j], t3 = P0.slice(0, 3), sum = t3.reduce((s, p) => s + PG.rnd(p.c, 2), 0) + PG.rnd(rest, 2) + PG.rnd(b, 2), n2 = v => (v < 0 ? TX.n(v, 2) : '+' + TX.n(v, 2));
      const tex = [`z = \\sum_i w_i a_i + b`, `z = ${t3.map((p, i) => (i ? n2(p.c) : TX.n(p.c, 2))).join('')}\\;\\underbrace{${n2(rest)}}_{\\text{${P0.length - 3} others}}\\underbrace{${n2(b)}}_{b} ${PG.eq(sum, z, 2, true)} ${TX.n(z, 2)}`];
      if (l === L) tex.push(`p_{${j}} = \\frac{e^{z_{${j}}}}{\\sum_k e^{z_k}} = ${TX.n(a, 3)}`); else tex.push(`a = ${A.ACT[N.act].tex.replace('z', TX.n(z, 2))} = ${TX.n(a, 2)}`);
      if (st.mode === 'learn') { const d = BW.d[l][j]; return { kicker: l === L ? 'An answer, going back' : 'A neuron, going back', color: 'var(--p-rose)', title: Nm(l, j), tex: l === L ? `\\delta = p - t = ${TX.n(FW.p[j], 3)} - ${j === y ? 1 : 0} = ${TX.n(d, 3)}` : ['\\delta_i = f\'(z_i)\\sum_j w_{ji}\\,\\delta_j', `\\delta = ${TX.n(d, 4)}`], body: `<p>${l === L ? 'The blame of an answer is its probability minus the truth (1 for the right digit, 0 for the others).' : 'It adds up the blame of the neurons it talks to, weighted by the connections, times the slope of its own curve.'}</p><p>Slope of every weight that comes in: \\(\\frac{\\partial L}{\\partial w_{ji}} = \\delta_j\\, a_i\\).</p>`, rows: [['Its blame δ', F(d, 3)], ['It sent', F(l === L ? FW.p[j] : a)]] }; }
      const k = A.key(l, j), exc = l < L ? survey().best(l, j, 6) : null, by = l < L ? survey().byDigit(l, j) : null, bm = by && Math.max(1e-9, ...by);
      const body2 = `<p>Strongest signals coming in <span style="color:var(--ink-2)">(${TOUCH ? 'tap' : 'click'} one to ride it)</span></p>${listIn(l, j, 4)}${l < L ? `<p>What it does for each digit, on average</p><div class="wo-bars" role="img" aria-label="Mean output for each digit">${by.map((v, d) => `<i data-d="${d}" style="height:${100 * Math.max(0, v) / bm}%"></i>`).join('')}</div>${trained() && exc[0].a > 1e-6 ? `<p>Training pictures it likes most</p><div class="wo-exc">${exc.map(e => thumb(null, e.q)).join('')}</div>` : ''}` : ''}`;
      return { kicker: l === L ? 'An answer' : lname(l), color: gold, title: Nm(l, j), tex, body: body2, foot: l < L ? `<div class="wo-x"><button type="button" class="btn" data-a="off">${st.off.has(k) ? 'Wake it up again' : 'Silence this neuron'}</button>${backup || st.off.size ? '<button type="button" class="btn" data-a="undo">Undo your changes</button>' : ''}</div>` : '' };
    }
    const insp = PG.inspector(cardEl, { explain, idle: explain }); let cardT = 0;
    function refreshCard() { wo.dataset.lev = V.lev; if (!FW) return; clearTimeout(cardT); const f = () => { insp.refresh(); const TR = A.images('train'); cardEl.querySelectorAll('[data-th]').forEach(c => { const X = TR.X[+c.dataset.th], g = c.getContext('2d'), im = g.createImageData(8, 8); for (let i = 0; i < 64; i++) { const v = X[i]; im.data.set([10 + 190 * v, 14 + 215 * v, 26 + 229 * v, 255], i * 4); } g.putImageData(im, 0, 0); }); }; if (run && run.playing()) { if (now - (refreshCard.t || 0) < 0.35) return; refreshCard.t = now; f(); } else cardT = setTimeout(f, 30); }
    cardEl.addEventListener('click', e => {
      const r = e.target.closest('[data-ride]'), n = e.target.closest('[data-n]'), a = e.target.closest('[data-a]'); if ((r || n) && tour) setMode('explore', true);
      if (r) { const [l, i, j] = r.dataset.ride.split(',').map(Number); wo.classList.remove('showcard'); ride(l, i, j); } if (n) { const [l, j] = n.dataset.n.split(',').map(Number); go('neuron', l, j); }
      if (a && a.dataset.a === 'off') { const k = A.key(V.l, V.j); st.off.has(k) ? st.off.delete(k) : st.off.add(k); acc = A.evaluate(N, 'test', st.off).acc; think('wave'); paintPic(); meters(); }
      if (a && a.dataset.a === 'undo') { st.off.clear(); if (backup) undo(); else { acc = A.evaluate(N, 'test').acc; think('wave'); paintPic(); meters(); } }
    });

    function save() { if (!N || cinema || mine) return; const o = { ct: P.ct || null, mx: st.mode === 'explore' ? null : st.mode, sky: st.sky === 'day' ? 'day' : null, d: st.d || null, nz: st.nz || null, h: st.size === DEFAULTS.size ? null : st.size, act: st.act === DEFAULTS.act ? null : st.act, lr: st.lr === DEFAULTS.lr ? null : st.lr, ws: st.seed === 1 ? null : st.seed, sh: st.show === 12 ? null : st.show, ln: st.lines === 'w' ? 'w' : null, lb: st.labels ? null : 0, tr: (mine || T).step ? Math.min((mine || T).step, 2000) : null, go: cinema || st.mode !== 'explore' || V.lev === 'world' || V.lev === 'ride' ? null : V.lev === 'layer' ? `layer.${V.l}` : `${V.lev}.${V.l}.${V.j + 1}`, ...(act && act.save ? act.save() : null) }; if (Object.keys(o).some(k => k !== 'ct' && o[k] != null)) o.h = st.size; api.save(o); }

    /* ================= the opening ================= */
    const intro = el(wo, 'div', 'wo-intro', '<h2>World of neurons</h2><div class="by">by Sabit Ekin</div><p>A <strong>working</strong> artificial neural network that you can enter. Fly between its neurons, ride a signal through a connection, step inside and watch a decision being made.</p><button type="button" class="btn primary">Enter the world</button><button type="button" class="wo-link">Stay in the page</button>');
    const hideUI = v => [top, tools, deck, cardEl, capEl, map].forEach(n => (n.style.visibility = v ? 'hidden' : ''));
    // show: start with the cinema (the instructor's wish), unless the visitor asked for reduced motion
    function enter(full, show) { if (cinema) setCinema(false); introOff = true; intro.classList.add('off'); hideUI(false); if (full) { setFull(true); let was = null; try { was = localStorage.getItem('worldSound'); } catch (e) { /* storage unavailable */ } if (was !== 'off' && !snd.on) { snd.toggle(); paintTools(); } } try { cv.focus({ preventScroll: true }); } catch (e) { /* old browser */ } if (st.mode !== 'explore') setMode(st.mode, false, P); else if (show && !still) { V.lev = 'world'; setCinema(true); } else { V.lev = 'world'; fly(POSE.world(), 5.2); fire(); say(); refreshCard(); } meters(); }
    intro.querySelector('.primary').onclick = () => enter(true, true); intro.querySelector('.wo-link').onclick = () => enter(false, true);
    const ro = new ResizeObserver(() => { meters(); if (V.lev === 'world' && !flight && introOff) Object.assign(cam, { d: POSE.world().d }); else if (stage && stage.home && !flight) cam.d = stage.home().d; if (!menu.hidden) openMenu(false); }); ro.observe(wo);
    const io = new IntersectionObserver(es => { seen = es[es.length - 1].isIntersecting; last = 0; hush(); }); io.observe(wo);
    const hush = () => snd.hush(document.hidden || !seen); document.addEventListener('visibilitychange', hush);
    const onKey = e => { if (e.key === 'Escape' && wo.classList.contains('wo-full') && !e.defaultPrevented) { if (cinema) setCinema(false); else if (V.lev !== 'world') stepOut(); else setFull(false); } }; document.addEventListener('keydown', onKey);

    newNet(); picture(); paintTools(); paintMap(); think('now'); paintPic(); paintMenu(); { const b = modes.querySelector(`[data-m="${st.mode}"]`); if (b) b.setAttribute('aria-pressed', true); }
    hideUI(true); { const w = POSE.world(); Object.assign(cam, w, still ? {} : { t: [0, 0, 0], d: w.d * 0.42, yaw: 0.62, pit: 0.10 }); mover = dt => { if (introOff) { mover = null; return; } if (still) return; cam.yaw += dt * 0.045; if (mine || !trained()) { const f = movieNet(), t0 = performance.now(); if (!mine) { mine = T; useNet(f); } while (f.step < STEPS && performance.now() - t0 < 5) f.next(); if (f.step < STEPS) return; } mover = null; setCinema(true); }; }   // the film's network trains behind the title, a few milliseconds per picture. Then the cinema plays there, round after round
    // a link with a place (go=inside.1.47) or a journey (mx=signal) opens right there
    if (P.go || P.ct || st.mode !== 'explore' || api.finished != null) {   // api.finished: an example of the tutorial; ct: a class tour
      const g = String(P.go || '').split('.'), l = +g[1], j = +g[2] - 1, place = ['layer', 'neuron', 'inside'].includes(g[0]) && l >= 0 && l <= N.L && (g[0] === 'layer' || (j >= 0 && j < N.sizes[l]));
      enter(false); if (st.mode === 'explore' && place) go(g[0], l, g[0] === 'layer' ? 0 : j, { T: 2.5 }); if (P.ct) openTool('tour');
    }
    save();
    raf = requestAnimationFrame(frame);
    api.about(ABOUT);
    wo._world = { ctx, kits, snd, step, openTool, closeTool, get act() { return act; }, get over() { return over; }, get stage() { return stage; }, E, V, cam, st, go, ride, tick, enter, pick, POSE, setMode, tourTo, setCinema, get G() { return G; }, get x() { return x; }, get N() { return N; }, get FW() { return FW; }, get T() { return T; }, get trip() { return trip; }, get flight() { return flight; }, get inner() { return inner; }, get q() { return q; }, run, think, addUp, setSky, perf(n) { on = false; const g = E.gl, b = new Uint8Array(4), t0 = performance.now(); for (let i = 0; i < n; i++) { tick(0.016); g.readPixels(0, 0, 1, 1, g.RGBA, g.UNSIGNED_BYTE, b); } return ((performance.now() - t0) / n).toFixed(1) + ' ms/frame at ' + cv.width + 'x' + cv.height; }, proj, pump(s, f) { on = false; for (let t = 0; t < s; t += f || 0.033) tick(f || 0.033); }, live() { on = true; } };
    return { destroy() { dead = true; [act, over].forEach(g => { try { if (g && g.stop) g.stop(true); } catch (e) { console.error(e); } }); Object.values(kits).forEach(k => k.destroy && k.destroy()); cancelAnimationFrame(raf); clearTimeout(cardT); run.destroy(); insp.destroy(); ro.disconnect(); io.disconnect(); document.removeEventListener('keydown', onKey); document.documentElement.classList.remove('wo-lock'); document.removeEventListener('visibilitychange', hush); roomy.removeEventListener('change', seat); snd.stop(); E.destroy(); } };
  });
  const link = (u, t) => `<a href="${u}" target="_blank" rel="noopener">${t}</a>`;
  const ABOUT = `<h2>How to use this lab</h2>
<p>This is one real neural network, drawn as a place. It reads handwritten digits of 8 × 8 pixels. You train it here, in your browser, and then travel through it.</p>
<ul><li><b>Cinema.</b> The world starts with it: the camera travels by itself around and through a trained network, one round in 20 seconds, over and over. It already plays behind the title. A click ends it. It shows a large network with 158 neurons. Then it is your turn, with a smaller one that has learned nothing yet. Once you have trained yours, Cinema shows yours.</li>
<li><b>Explore.</b> Drag to look around. Scroll or pinch to come closer. Click a neuron to fly to it, and click it again to go inside. Esc, or “Step back”, takes you out again. On a keyboard: arrows turn, W A S D and Q E fly, + and − zoom, Enter goes in, [ and ] go to the neighbor.</li>
<li><b>Follow the signal.</b> A guided ride from one pixel to the answer. At the first weight you stop and can change it.</li>
<li><b>How it learns.</b> The way back: from the mistake to the slope of every weight.</li>
<li><b>Missions.</b> Five things to find in the network, solved by clicking.</li>
<li><b>Controls on the left.</b> Train the network, choose another picture, draw your own digit, add noise, show signals or weights, and build a network of another size.</li>
<li><b>The card on the right.</b> The numbers and the formula of the place where you are. Click a line in its lists to ride along that connection.</li></ul>
<p><b>Convolutional network</b> and <b>Transformer</b> in the top bar are two worlds of their own. More experiments wait under <b>More</b>.</p>
<ul><li><b>Fool the network.</b> Choose the digit it should read, then press Find it, or click pixels yourself. Pixels that stick out of the wall were changed. The glow shows only what is different from before. Fly to the most changed neuron, and try the same ink at random.</li>
<li><b>Watch it grow.</b> The training of your own network as a time line. Drag it, or press Play. “Watch one neuron learn” takes you inside a neuron while its weights take shape. Your network is not changed.</li>
<li><b>Two worlds.</b> Two networks above each other read the same digit. Choose what they differ in and watch both learn. “One where they disagree” finds a digit they read differently.</li>
<li><b>Convolutional network.</b> Press Train, then watch six small filters slide over the picture. Pause and step to see the nine products behind each tile, or drag the window yourself. Move the digit by one pixel and compare with the dense network.</li>
<li><b>Transformer.</b> A small, real GPT (generative pre-trained transformer) as a tower. It is not GPT-2 but our own model, trained on these notes, the same one as in the lab <a href="#play-gpt">Inside a GPT</a>. Read it from the bottom up: the text, embedding, position, four blocks, the output layer and the probabilities of the next piece. “Walk through the stages” explains them one by one, with the real numbers in the card. Click a column to follow another piece. “Write the next word” sends the chosen piece back to the ground, and the tower grows.</li>
<li><b>Class tour.</b> Go to any place, press “Save this stop”, write a title and a note. “Present” shows the stops one after the other: a clicker, the arrow keys or the space bar move on, Esc ends. Export the tour as a file or copy a link to share it.</li>
<li><b>Enter with a headset.</b> For virtual reality (VR). The entry shows only when your browser reports a headset. Stand inside the digit network: point at a neuron and pull the trigger, or pinch, to go to it. Do it again to go inside, and press the grip to step out. The left stick moves you, the right stick turns you. The panel in front of you has the words and main buttons of the page. If you feel dizzy, stop and take the headset off.</li></ul>
<p><b>Sound.</b> It starts softly when you enter. The loudspeaker turns it off, and your choice is kept in this browser. Each layer hums as loudly as it is active. Next to a neuron or inside it the layers step back and you hear the neuron’s own tone: the more it sends, the louder. A silent neuron has no tone. When the network is unsure of its answer, the sound wavers.</p>
<p>Blue whole lines push up, orange broken lines push down. In “How it learns”, green lines should grow and rose ones should shrink. For a bright classroom, switch to daylight with the sun button.</p>
<h2>Things to try</h2>
<ul><li>Before you train: go inside a neuron of layer 1 and look back at the wall. Train, and look again. What has changed?</li>
<li>Draw a 7 with a bar through it. Does the network still read a 7? Which neurons vote against it?</li>
<li>Add noise in small steps. At which point does the answer change?</li>
<li>Silence a neuron in the card. How much does “Right on new digits” change?</li>
<li>Build the network with only 4 · 4 hidden neurons. Can it still learn all ten digits?</li>
<li>Choose the learning rate “Far too fast” and train. Then look at how many neurons are silent.</li>
<li>In “Fool the network”: which digit is the easiest to turn into another one, and how many pixels does it take?</li>
<li>In “Two worlds”, choose two different random starts. Click the same place in both. Do the two neurons do the same job?</li></ul>
<h2>What is simplified</h2>
<p>The round neurons, their skin, the tunnel and the places in space are our drawing. A real network has no shape and no distances: only the numbers, the colors and the brightness mean something. Neurons of a layer stand in no special order.</p>
<p>Only the strongest connections are drawn, 12% at the start, because all of them together would be one bright cloud. The brightness of a neuron is measured against the brightest one of its layer, so compare neurons inside a layer, not between layers. The bead inside a neuron moves step by step. The computer adds everything at once.</p>
<p>The network is small and learns from 1,000 pictures. With other start values the accuracy on the 200 new digits changes by a few percent. The dataset gives its pictures an 8 × 8 grid, and your drawing is reduced in the same way, but a mouse draws differently from a pen, so your own digits are harder.</p>
<p><b>Fool the network</b> searches one pixel at a time and tests the most promising ones. A smaller change may exist, also where it finds none. It knows all weights of the network. A real attacker often does not. With only 64 pixels you can see the change. In a large photo it can be too small to notice.</p>
<p><b>Watch it grow</b> keeps about 55 moments of the training and blends between them while you drag. <b>Two worlds</b> compares single runs: other random starts give other numbers. Compare its numbers, not the brightness, which is scaled for each network.</p>
<p>The <b>convolutional network</b> is tiny: two layers of filters and 1,210 numbers. Neither network was trained on moved digits. The <b>transformer</b> has 899,840 weights and was trained only on the notes of this course, so its text often means little. The world shows it at most 16 pieces of text. A plate holds the first 32 of the 128 numbers, a feed-forward step the first 24 of its 512 neurons. The bars show every attention share, but shares below 4% get no line, and closed blocks show only the strongest. Most stages show the followed piece and a few neighbors.</p>
<p>A <b>class tour</b> is kept in this browser until you export or share it. A weight that you changed by hand is not part of it.</p>
<p>The <b>headset view</b> shows only the digit network. Bright things have a softer glow there, and the ride through a connection becomes a view from beside it. It is new and was tested only with a simulated headset, so tell us if something does not work on yours.</p>
<p>Forward passes, slopes and training steps of the digit networks are compared with NumPy.</p>
<h2>References</h2>
<ul><li>D. E. Rumelhart, G. E. Hinton and R. J. Williams, ${link('https://doi.org/10.1038/323533a0', 'Learning representations by back-propagating errors')}, Nature, 1986.</li>
<li>V. Nair and G. E. Hinton, ${link('https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf', 'Rectified linear units improve restricted Boltzmann machines')}, International Conference on Machine Learning, 2010.</li>
<li>D. P. Kingma and J. Ba, ${link('https://arxiv.org/abs/1412.6980', 'Adam: a method for stochastic optimization')}, International Conference on Learning Representations, 2015. The optimizer of this lab.</li>
<li>I. Goodfellow, Y. Bengio and A. Courville, ${link('https://www.deeplearningbook.org/', 'Deep Learning')}, MIT Press, 2016. Chapter 6.</li>
<li>X. Glorot, A. Bordes and Y. Bengio, ${link('https://proceedings.mlr.press/v15/glorot11a.html', 'Deep sparse rectifier neural networks')}, International Conference on Artificial Intelligence and Statistics, 2011.</li>
<li>C. Szegedy et al., ${link('https://arxiv.org/abs/1312.6199', 'Intriguing properties of neural networks')}, 2013. The first examples of small changes that fool a network.</li>
<li>I. Goodfellow, J. Shlens and C. Szegedy, ${link('https://arxiv.org/abs/1412.6572', 'Explaining and harnessing adversarial examples')}, 2014.</li>
<li>N. Papernot et al., ${link('https://arxiv.org/abs/1511.07528', 'The limitations of deep learning in adversarial settings')}, 2016. Few pixels, chosen by their slopes, as here.</li>
<li>J. Frankle, D. J. Schwab and A. S. Morcos, ${link('https://arxiv.org/abs/2002.10365', 'The early phase of neural network training')}, International Conference on Learning Representations, 2020.</li>
<li>Y. Li et al., ${link('https://arxiv.org/abs/1511.07543', 'Convergent learning: do different neural networks learn the same representations?')}, International Conference on Learning Representations, 2016.</li>
<li>Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, ${link('https://doi.org/10.1109/5.726791', 'Gradient-based learning applied to document recognition')}, Proceedings of the IEEE, 1998.</li>
<li>A. Azulay and Y. Weiss, ${link('https://arxiv.org/abs/1805.12177', 'Why do deep convolutional networks generalize so poorly to small image transformations?')}, Journal of Machine Learning Research, 2019.</li>
<li>A. Vaswani et al., ${link('https://arxiv.org/abs/1706.03762', 'Attention is all you need')}, 2017.</li>
<li>A. Cho et al., ${link('https://arxiv.org/abs/2408.04619', 'Transformer Explainer: Learning LLM Transformers with Interactive Visual Explanation and Experimentation')}, Conference on Human Factors in Computing Systems (CHI), 2026. Its ${link('https://poloclub.github.io/transformer-explainer/', 'interactive page')} runs GPT-2 in your browser and inspired the stages here.</li>
<li>N. Elhage et al., ${link('https://transformer-circuits.pub/2021/framework/index.html', 'A mathematical framework for transformer circuits')}, Anthropic, 2021. The columns that run through all blocks.</li>
<li>Digits: E. Alpaydin and C. Kaynak, ${link('https://doi.org/10.24432/C50P49', 'Optical Recognition of Handwritten Digits')}, UCI Machine Learning Repository, 1998, CC BY 4.0. The lab uses 1,200 of the pictures.</li></ul>`;
})();
