/* Playgrounds: the tutorial under a lab. One lab = one content file (<slug>-tutorial.js → window.PG_TUT[slug]); this file
   lays it out and drives the lab: a guided lesson, one card at a time, all equally tall where the steps stand side by side. "Show it in the lab"
   sets the lab up and a guide bar says what to watch. A method is one chart (l.steps):
   a column per step with its picture, formula and numbers, and the loop drawn over the steps that repeat.
   PG.tutorial(host, T, ctl) → { state(settings), closeGuide(), destroy() }; ctl.open(settings, { speed, runner }) opens an
   example beside the reader's own lab and, with a speed name, resets that runner (default: the first) and plays it; ctl.toLab() scrolls to the lab. */
(function () {
  'use strict';
  const css = `
.tu{max-width:76rem;margin:30px 0 0;padding-top:20px;border-top:3px solid var(--maroon);font:400 15.5px/1.55 var(--read);color:var(--ink)}
[data-tu],.tu-card{--ct:color-mix(in srgb,var(--c) 68%,var(--ink))}
.tu *{box-sizing:border-box}.tu p{margin:0}
.tu-k{font:600 13px var(--head);letter-spacing:.09em;text-transform:uppercase;color:var(--maroon-ink)}
.tu h2{font:600 clamp(22px,2.6vw,28px)/1.15 var(--head);margin:.1em 0 .25em;color:var(--maroon-ink)}
.tu h3{font:700 19px/1.25 var(--ui);margin:0;color:var(--ink)}
.tu-lead{color:var(--ink-2);max-width:52rem}
.tu-nav{display:flex;flex-wrap:wrap;gap:6px;margin:16px 0 12px;padding:0;list-style:none}
.tu-nav button{display:flex;align-items:center;gap:.5em;font:600 13px var(--ui);padding:.42em .85em .42em .45em;border-radius:999px;border:1.5px solid var(--line);background:var(--surface);color:var(--ink);cursor:pointer}
.tu-nav button i{display:grid;place-items:center;width:1.75em;height:1.75em;border-radius:50%;font-style:normal;background:color-mix(in srgb,var(--c) 16%,var(--surface));color:var(--ct)}
.tu-nav button:hover{border-color:var(--c)}.tu-nav button[aria-pressed=true]{border-color:var(--c);background:color-mix(in srgb,var(--c) 13%,var(--surface))}.tu-nav button[aria-pressed=true] i{background:var(--ct);color:var(--surface)}
.tu-stack{display:grid}.tu-stack>*{grid-area:1/1;min-width:0}.tu-stack>.off{visibility:hidden}
.tu-work{display:grid;grid-template-columns:minmax(0,11.5rem) minmax(0,1fr);gap:16px;align-items:start;align-content:start;font:400 14.5px/1.5 var(--ui)}.tu-work canvas{display:block;width:100%;aspect-ratio:var(--ar,1);border:1px solid var(--line);border-radius:7px;background:var(--surface)}
.tu-work ol{margin:.35em 0 0;padding-left:1.4em;display:grid;gap:6px}.tu-work li::marker{font-weight:700;color:var(--ct)}.tu .n{font:500 13px/1.5 var(--mono);white-space:nowrap}.tu .n.w{white-space:normal}.tu-work .so{margin-top:9px;padding:7px 11px;border-radius:8px;background:color-mix(in srgb,var(--c) 8%,var(--surface))}
.tu .dt{display:inline-block;width:.72em;height:.72em;border-radius:50%;background:var(--d);margin:0 .28em 0 0}
.tu-card{--c:var(--p-slate);border:1px solid var(--line);border-top:4px solid var(--c);border-radius:10px;background:var(--surface);padding:16px 18px;display:flex;flex-direction:column;gap:13px;min-width:0}
.tu-idea{font-size:1.06em;max-width:62rem}
.tu-def{font-size:1.06em;padding:9px 14px 11px;border-radius:9px;background:color-mix(in srgb,var(--c) 11%,var(--surface))}.tu-def span{display:block;font:600 12px/1.6 var(--head);letter-spacing:.09em;text-transform:uppercase;color:var(--ct)}
.tu-film{display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:12px;margin:0;padding:0;list-style:none}
.tu-film.n3{max-width:62rem}
.tu-film li{min-width:0}.tu-html{width:100%;min-height:100%;border:1px solid var(--line);border-radius:7px;background:var(--surface);padding:9px 10px;font:400 13px/1.45 var(--ui);overflow-wrap:anywhere}.tu-html .m,.tu-html pre{font:500 12px/1.5 var(--mono);white-space:pre-wrap;margin:0}.tu-html p+p{margin-top:6px}
.tu-html .bub{border-left:3px solid var(--b,var(--p-slate));background:color-mix(in srgb,var(--b,var(--p-slate)) 9%,var(--surface));border-radius:0 7px 7px 0;padding:5px 9px;margin:0 0 6px}.tu-html .bub b:first-child{display:block;font-size:12px;color:color-mix(in srgb,var(--b,var(--p-slate)) 68%,var(--ink))}
.tu .tk{display:inline-block;margin:0 3px 4px 0;padding:1px 6px;border:1.5px solid var(--b,var(--p-slate));border-radius:5px;background:color-mix(in srgb,var(--b,var(--p-slate)) 12%,var(--surface));font:500 12.5px/1.5 var(--mono);white-space:pre}.tu .tk.on{background:color-mix(in srgb,var(--b,var(--p-slate)) 34%,var(--surface));font-weight:700}
.tu-html table{border-collapse:collapse;width:100%;font-size:12.5px}.tu-html td,.tu-html th{border-bottom:1px solid var(--line);padding:3px 5px;text-align:left}.tu-html td.r,.tu-html th.r{text-align:right;font-family:var(--mono)}.tu-html tr.on td{background:color-mix(in srgb,var(--c) 16%,var(--surface));font-weight:700}
.tu-film canvas,.tu-tab canvas{display:block;width:100%;aspect-ratio:var(--ar,1);border:1px solid var(--line);border-radius:7px;background:var(--surface)}
.tu-film p{font:400 13px/1.4 var(--ui);margin-top:6px;color:var(--ink-2)}.tu-film b{color:var(--ink)}
.tu-two{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:14px 22px;align-items:start}
.tu-eq{overflow-x:auto;overflow-y:hidden;padding:9px 12px;border-radius:8px;background:color-mix(in srgb,var(--c) 8%,var(--surface));text-align:center}.tu-eq mjx-container{margin:0!important}
.tu-sym{font-size:.95em;color:var(--ink-2)}.tu-eq+.tu-sym{margin-top:7px!important}.tu-sym b{color:var(--ink)}
:not(.tu-choose)>div>div+.tu-work{margin-top:13px}
.tu-facts{display:grid;grid-template-columns:auto minmax(0,1fr);gap:5px 12px;margin:0;font:400 14px/1.45 var(--ui)}
.tu-facts dt{font-weight:700}.tu-facts dd{margin:0;color:var(--ink-2)}.tu-facts .g{color:color-mix(in srgb,var(--good) 75%,var(--ink))}.tu-facts .b{color:color-mix(in srgb,var(--p-rose) 75%,var(--ink))}.tu-facts dd b{color:var(--ink)}
.tu-how{margin:0;padding:0;list-style:none;display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:10px;font:400 14px/1.45 var(--ui)}
.tu-how li{padding:9px 12px;border-radius:8px;background:var(--sunk)}
.tu-ask{border-left:4px solid var(--p-gold);padding:3px 0 3px 12px;font:400 14px/1.5 var(--ui)}
.tu-ask button{font:600 13px var(--ui);border:0;background:none;color:var(--maroon-ink);text-decoration:underline;cursor:pointer;padding:0 0 0 .5em}
.tu-ask .an{visibility:hidden;color:var(--ink-2)}.tu-ask.open .an{visibility:visible}
.tu-foot{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:auto}.tu-foot .sp{flex:1}
.tu-foot .btn{font-size:14px}
.tu-choose{display:grid;grid-template-columns:minmax(0,1.08fr) minmax(0,1fr);gap:22px;align-items:start}.tu-choose>div{min-width:0;display:flex;flex-direction:column;gap:11px}
.tu-tab .ce{text-align:center;font:600 12px var(--mono);border-radius:7px;min-width:0}.tu-tab .ce span{display:block;margin-top:2px}.tu-tab .ce.hi span{color:color-mix(in srgb,var(--good) 75%,var(--ink))}.tu-tab .ce.hi canvas{border-color:var(--good)}
.tu-tab{display:grid;grid-template-columns:5.6em repeat(var(--n,6),minmax(0,1fr));gap:5px 7px;align-items:center;font:600 12px/1.2 var(--ui)}
@media (min-width:761px){.tu-tab:not(:has(canvas)){grid-template-columns:minmax(5.6em,max-content) repeat(var(--n,6),minmax(0,1fr))}}.tu-tab .h{text-align:center;color:var(--ct)}.tu-tab .r{color:var(--ink-2)}
.tu-tab .hi{margin:0}.tu-tab button{border:0;background:none;padding:0;cursor:pointer;color:var(--ink);font:600 12px var(--mono);border-radius:7px;min-width:0;width:100%}
.tu-tab button span{display:block;margin-top:2px}.tu-tab button.hi span{color:color-mix(in srgb,var(--good) 75%,var(--ink))}.tu-tab button.hi canvas{border-color:var(--good);box-shadow:0 0 0 1px var(--good)}.tu-tab button:hover canvas{border-color:var(--ink)}
.tu-picks{margin:0;padding:0;list-style:none;display:grid;gap:4px;font:400 13.5px/1.4 var(--ui)}.tu-picks li{display:flex;justify-content:space-between;gap:10px;border-bottom:1px solid var(--line);padding:3px 0}.tu-picks b{color:var(--ct);white-space:nowrap}
.tu-steps{--g:32px;display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));grid-template-rows:repeat(5,auto);gap:10px var(--g);font:400 14px/1.45 var(--ui)}
.tu-step{grid-column:var(--i);grid-row:2/span 4;display:grid;grid-template-rows:subgrid;min-width:0}
.tu-step .hd{position:relative;padding:9px 11px 10px;border:2px solid var(--c);border-radius:10px;background:color-mix(in srgb,var(--c) 9%,var(--surface))}.tu-step h4{display:flex;align-items:center;gap:.5em;margin:0 0 3px;font:700 15.5px/1.25 var(--ui)}.tu-step h4 i{flex:none;display:grid;place-items:center;width:1.6em;height:1.6em;border-radius:50%;font:700 13px var(--ui);background:var(--ct);color:var(--surface)}
.tu-step canvas{display:block;width:100%;aspect-ratio:var(--ar,1);border:1px solid var(--line);border-radius:7px;background:var(--surface)}.tu-eq.r{font:600 13.5px/1.45 var(--ui)}.tu-step .tu-eq{display:grid;align-items:center;padding:8px 6px;font-size:14px}.tu-step .nm{display:grid;gap:5px;align-content:start}
.tu-step:not(:first-child) .hd::before{content:'';position:absolute;left:calc(-1*var(--g) + 1px);width:calc(var(--g) - 12px);top:calc(50% - 1px);height:2px;background:var(--ink-2)}.tu-step:not(:first-child) .hd::after{content:'';position:absolute;left:-12px;top:calc(50% - 5px);border:5px solid transparent;border-left:9px solid var(--ink-2);border-right:0}
.tu-step em{position:absolute;left:calc(-1*var(--g));width:calc(var(--g) - 4px);text-align:center;top:calc(50% - 22px);font:700 12.5px var(--ui)}
.tu-loop{position:relative;grid-row:1;grid-column:var(--a)/var(--b);height:38px;margin:16px calc((100% - (var(--w) - 1)*var(--g))/var(--w)/2) -6px!important;border:2px solid var(--ink-2);border-bottom:0;border-radius:12px 12px 0 0}.tu-loop::after{content:'';position:absolute;left:-6px;bottom:-3px;border:5px solid transparent;border-top:9px solid var(--ink-2);border-bottom:0}
.tu-loop span{position:absolute;left:50%;top:-16px;transform:translateX(-50%);padding:4px 13px;border:1.5px solid var(--p-gold);border-radius:999px;background:var(--surface);font:400 13px/1.4 var(--ui);white-space:nowrap}
.tu-tree{font:400 13.5px/1.35 var(--ui)}.tu-tree .q{padding:6px 12px;border:1.5px solid var(--p-gold);border-radius:8px;background:var(--surface);font-weight:600;text-align:center}.tu-tree .ws{display:grid;grid-template-columns:repeat(var(--n,2),minmax(0,1fr));gap:0 14px}
.tu-tree .a{display:flex;justify-content:center;align-items:center;gap:9px;min-height:29px;font-weight:700}.tu-tree .a::after{content:'';flex:none;align-self:stretch;width:10px;min-height:29px;background:var(--ink-2);clip-path:polygon(40% 0,60% 0,60% calc(100% - 8px),100% calc(100% - 8px),50% 100%,0 calc(100% - 8px),40% calc(100% - 8px))}
.tu-tree .tu-picks{margin-top:4px}.tu-tree .tu-picks li{align-items:center;font-size:13px;line-height:1.25}
.tu-tree .ws>div{min-width:0}
@media print,(max-width:1200px){.tu-steps{display:flex;flex-direction:column;gap:26px}.tu-step{grid-template:'h h' auto 'p e' auto 'p n' 1fr/210px minmax(0,1fr);gap:9px 16px}.tu-step .hd{grid-area:h}.tu-step .pc{grid-area:p}.tu-step .tu-eq{grid-area:e}.tu-step .nm{grid-area:n}
.tu-step:not(:first-child) .hd::before{left:calc(50% - 1px);top:-24px;width:2px;height:14px}.tu-step:not(:first-child) .hd::after{left:calc(50% - 5px);top:-11px;border:5px solid transparent;border-top:9px solid var(--ink-2);border-bottom:0}.tu-step em{left:calc(50% + 10px);top:-24px;width:auto}
.tu-loop{height:auto;margin:-10px 0 0!important;border:0;text-align:center}.tu-loop::after{content:none}.tu-loop span{position:static;display:inline-block;transform:none;white-space:normal;border-radius:12px}}
@media screen and (max-width:1200px){.tu-stack>.off{display:none}}
@media screen and (max-width:760px){.tu-tree .tu-picks li{display:block}.tu-tree .tu-picks b{display:block}.tu-tree .q{padding:6px 8px}}
@media screen and (max-width:560px){.tu-step{grid-template:'h' auto 'p' auto 'e' auto 'n' auto/minmax(0,1fr)}.tu-step .pc{width:min(100%,250px);margin:0 auto}.tu-foot [data-go]{flex:1 0 100%}}
.tu-words{margin-top:14px;font:400 14px/1.5 var(--ui)}.tu-words summary{font-weight:700;cursor:pointer;color:var(--maroon-ink)}
.tu-words dl{columns:3 17rem;column-gap:26px;margin:.6em 0 0}.tu-words dl div{break-inside:avoid;padding:3px 0}.tu-words dt{display:inline;font-weight:700}.tu-words dd{display:inline;margin:0;color:var(--ink-2)}
.tu-follow{font:600 13px var(--ui);color:var(--ink-2);margin:14px 0 -4px!important}.tu-follow b{color:var(--ink)}.tu-follow button{font:inherit;border:0;background:none;color:var(--maroon-ink);text-decoration:underline;cursor:pointer;padding:0 0 0 .4em}
.tu-demo{display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px;margin:0 0 10px;padding:7px 14px 7px 8px;border-radius:9px;background:var(--surface);border:1px solid var(--p-gold);font:400 14px/1.4 var(--ui);color:var(--ink)}.tu-demo .btn{font-size:13px}
.tu-own{font:400 13.5px/1.45 var(--ui)}.tu-tnote{font:400 12.5px/1.4 var(--ui);color:var(--ink-2)}
.tu-bar{position:fixed;left:50%;transform:translateX(-50%);bottom:calc(12px + env(safe-area-inset-bottom,0px));z-index:25;width:min(64rem,calc(100% - 24px));display:flex;align-items:center;gap:12px;padding:9px 12px;border-radius:12px;background:var(--surface);color:var(--ink);border:1px solid var(--line);border-left:6px solid var(--c);box-shadow:0 14px 40px -14px rgba(0,0,0,.5);font:400 14px/1.4 var(--ui)}
.tu-bar p{margin:0;flex:1;min-width:0}.tu-bar:focus,.tu h3:focus{outline:none}.tu-bar p b{color:var(--ct)}.tu-bar .btn{font-size:13px;white-space:nowrap}.tu-bar .bs{display:flex;gap:6px;flex:none}
.pg-about.tu-after details{border-top:1px solid var(--line);padding:9px 0}.pg-about.tu-after summary{font:700 16px var(--ui);cursor:pointer}.pg-about.tu-after details>summary+*{margin-top:.6em}
@media (max-width:1000px){.tu-choose{grid-template-columns:minmax(0,1fr)}}
@media (max-width:760px){.tu-card{padding:13px 12px}.tu-film{grid-template-columns:repeat(2,minmax(0,1fr))}.tu-two,.tu-how,.tu-work{grid-template-columns:minmax(0,1fr)}.tu-work{gap:10px;font-size:13.5px}.tu-work canvas{max-width:160px;margin:0 auto}
.tu-tab{grid-template-columns:none;grid-template-rows:repeat(var(--r,7),auto);grid-auto-flow:column;grid-auto-columns:minmax(0,1fr);gap:5px;font-size:11px}.tu-tab .h{text-align:left}.tu-tab .r{text-align:center}.tu-tab .h{overflow-wrap:anywhere}
.tu-bar{flex-direction:column;align-items:stretch;gap:7px;font-size:13px}.tu-bar .bs{justify-content:space-between}}
@media print{.tu-bar,.tu-foot,.tu-nav,.tu-follow,.tu-demo,.tu-ask button{display:none!important}.tu-stack{display:block}.tu-stack>.off,.tu-ask .an{visibility:visible}.tu-card{break-inside:avoid;zoom:var(--pz,.93);margin-bottom:14px;gap:8px;padding:9px 14px}.tu-idea,.tu-def{font-size:13.5px;line-height:1.4}.tu-def{padding:4px 10px}.tu-def span{display:inline;margin-right:.7em}
.tu-steps{gap:13px;font-size:11.5px;line-height:1.3}.tu-step{grid-template-columns:76px minmax(0,1fr);gap:3px 12px}.tu-ask{break-inside:avoid}.tu-step.htm{grid-template-columns:250px minmax(0,1fr)}.tu-html{min-height:0;padding:5px 7px;font-size:10.5px;line-height:1.3}.tu-html table,.tu-html .m,.tu-html pre,.tu-html .tk{font-size:10px;line-height:1.3}.tu-html td,.tu-html th{padding:1px 4px}.tu-html .bub{padding:2px 7px;margin:0 0 3px}.tu-html .bub b:first-child{font-size:10px}.tu-step .hd{padding:2px 9px}.tu-step h4{display:inline-flex;font-size:13px;margin:0 .6em 0 0}.tu-step .hd p{display:inline}.tu-step .tu-eq{padding:1px 4px;font-size:70%}.tu-step .nm{gap:1px}.tu .n{font-size:11.5px;line-height:1.35}.tu-step:not(:first-child) .hd::before{top:-14px;height:5px}.tu-step em{top:-17px}.tu-loop{margin-top:-8px!important}.tu-loop span{font-size:12px;padding:2px 10px}
.tu-sym,.tu-facts,.tu-ask,.tu-own,.tu-how{font-size:12px!important;line-height:1.38!important}.tu-facts{gap:3px 9px}.tu-film{grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:8px}.tu-film li{text-align:center}.tu-film canvas{width:82%;margin:0 auto}.tu-film p{font-size:11.5px}.tu-work{grid-template-columns:8.5rem minmax(0,1fr);gap:14px;font-size:12.5px;line-height:1.38}.tu-work ol{gap:2px}.tu-work .so{margin-top:5px;padding:4px 9px}.tu-two{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.tu-how{grid-template-columns:repeat(var(--n),minmax(0,1fr))}.tu-tab{max-width:calc(var(--pw,22rem) + 5.6em);grid-template:none/5.6em repeat(var(--n,6),minmax(0,1fr));grid-auto-flow:row}.tu-tab .h{text-align:center}.tu-tab .r{text-align:left}.tu-eq{font-size:80%;padding:8px 4px}}`;

  /* ---------- helpers for the content files (PG.tut) ---------- */
  const HUE = ['blue', 'orange', 'teal', 'purple', 'gold', 'rose', 'green', 'slate'];   // as C.P in PG.col()
  const rd = (v, n) => Math.round(v * 10 ** n) / 10 ** n;
  const K = (PG.tut = {
    HUE, rd,
    // text: numbers with a real minus sign and no “−0.00”; f(v, 2)
    f: (v, d) => { d = d == null ? 2 : d; return PG.fmt(Math.abs(v) < 0.5 * 10 ** -d ? 0 : v, d); },
    par: (v, d) => (v < 0 ? `(${K.f(v, d)})` : K.f(v, d)),   // a number inside a sum: negative ones in brackets
    same: (a, b, n) => Math.abs(rd(a, n) - rd(b, n)) < 1e-9,   // equal after rounding to n digits
    N: s => `<span class="n">${s}</span>`,      // a short number, never broken over two lines
    W: s => `<span class="n w">${s}</span>`,    // a longer calculation, which may break
    dot: (c, label) => { const h = typeof c === 'number' ? HUE[c % 8] : c; return `<i class="dt" style="--d:var(--p-${h})"></i>${label == null ? h : label}`; },   // a color key inside a sentence
    tok: (s, color, on) => `<span class="tk${on ? ' on' : ''}" style="--b:var(--p-${color || 'slate'})">${PG.esc(s)}</span>`,   // a token chip
    bub: (who, html, color) => `<div class="bub" style="--b:var(--p-${color || 'slate'})"><b>${who}</b>${html}</div>`,   // one message
    // runs: once(key, make) keeps a result; pickBest(n, ok, cost) → the index that passes ok(i) with the lowest cost(i), or −1
    memo: () => { const m = {}; return (key, make) => (key in m ? m[key] : (m[key] = make())); },
    pickBest: (n, ok, cost) => { let b = -1, bc = Infinity; for (let i = 0; i < n; i++) if (ok(i)) { const c = cost(i); if (c < bc) { bc = c; b = i; } } return b; },
    // drawing: v is a PG.view; points are [x, y] in data units
    dots(ctx, v, X, color, o) {   // color: a color, or i => color; o = { r, alpha, cls: i => 0|1|2 (shape), stroke }
      o = o || {}; const r = o.r || Math.max(1.6, v.w / 80);
      X.forEach((x, i) => { ctx.globalAlpha = o.alpha == null ? 1 : o.alpha; PG.marker(ctx, v.X(x[0]), v.Y(x[1]), r, o.cls ? o.cls(i) : 0, typeof color === 'function' ? color(i) : color, o.stroke, 1); }); ctx.globalAlpha = 1;
    },
    ring(ctx, v, x, C, r) { ctx.beginPath(); ctx.arc(v.X(x[0]), v.Y(x[1]), r || 7, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2.2; ctx.stroke(); },
    seg(ctx, v, a, b, color, lw, dash) { ctx.beginPath(); ctx.setLineDash(dash || []); ctx.moveTo(v.X(a[0]), v.Y(a[1])); ctx.lineTo(v.X(b[0]), v.Y(b[1])); ctx.strokeStyle = color; ctx.lineWidth = lw || 2; ctx.stroke(); ctx.setLineDash([]); },
    line(ctx, v, P, color, lw, dash) { ctx.beginPath(); ctx.setLineDash(dash || []); P.forEach((p, i) => (i ? ctx.lineTo(v.X(p[0]), v.Y(p[1])) : ctx.moveTo(v.X(p[0]), v.Y(p[1])))); ctx.strokeStyle = color; ctx.lineWidth = lw || 2; ctx.stroke(); ctx.setLineDash([]); },
    curve(ctx, v, f, color, lw, dash) { const P = []; for (let i = 0; i <= 120; i++) { const x = v.b.x0 + (v.b.x1 - v.b.x0) * i / 120, y = f(x); if (isFinite(y)) P.push([x, y]); } K.line(ctx, v, P, color, lw, dash); },
    tag(ctx, v, s, x, C, dx, dy) { PG.text(ctx, s, v.X(x[0]) + (dx == null ? 11 : dx), v.Y(x[1]) + (dy == null ? -10 : dy), { C, bold: true, size: 13, halo: true }); },
    clip(ctx, w, h, f) { ctx.save(); ctx.beginPath(); ctx.rect(0, 0, w, h); ctx.clip(); try { f(); } finally { ctx.restore(); } },
    // a plot with two axis lines and their names; returns the view of the plotting area. box = { x0, x1, y0, y1 }; o = { x, y (names), xt, yt ([[value, text], …] ticks) }
    axes(ctx, w, h, C, box, o) {
      o = o || {}; const l = o.yt ? 36 : 22, b = o.xt ? 34 : 22, t = o.y ? 20 : 8, r = 8, W = w - l - r, H = h - t - b;
      const v = { X: x => l + (x - box.x0) / (box.x1 - box.x0) * W, Y: y => t + (box.y1 - y) / (box.y1 - box.y0) * H, ix: p => box.x0 + (p - l) / W * (box.x1 - box.x0), iy: p => box.y1 - (p - t) / H * (box.y1 - box.y0), sx: W / (box.x1 - box.x0), sy: H / (box.y1 - box.y0), b: box, w, h };
      ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(l, t); ctx.lineTo(l, t + H); ctx.lineTo(l + W, t + H); ctx.stroke();
      const T = (s, x, y, a) => PG.text(ctx, s, x, y, { C, size: 11, color: C.ink2, align: a });
      (o.xt || []).forEach(([q, s]) => { ctx.beginPath(); ctx.moveTo(v.X(q), t + H); ctx.lineTo(v.X(q), t + H + 4); ctx.stroke(); T(s, v.X(q), t + H + 11, 'center'); });
      (o.yt || []).forEach(([q, s]) => { ctx.beginPath(); ctx.moveTo(l - 4, v.Y(q)); ctx.lineTo(l, v.Y(q)); ctx.stroke(); T(s, l - 6, v.Y(q), 'right'); });
      if (o.x) T(o.x, l + W, h - 8, 'right'); if (o.y) T(o.y, 4, 9, 'left');
      return v;
    },
    // horizontal bars with a name on the left and a number on the right. items = [{ name, v, text, color, on }]; o = { max, name: width of the names, zero: true (bars left and right of a middle line) }
    hbars(ctx, w, h, C, items, o) {
      o = o || {};
      if (o.zero || (o.zero == null && items.some(q => q.v < 0))) {   // negative numbers go to the left of a zero line, with the number on the free side
        const n = items.length, rh = Math.min(34, (h - 12) / n), y0 = (h - rh * n) / 2, nm = o.name || 0.26 * w, tw = o.num || 40, max = o.max || Math.max(...items.map(q => Math.abs(q.v)), 1e-12), half = (w - nm - 10) / 2, x = nm + 4 + half, len = half - tw * 0.2;
        ctx.strokeStyle = C.ink2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y0 + rh * n); ctx.stroke();
        items.forEach((q, i) => { const y = y0 + (i + 0.5) * rh, bw = Math.max(1.5, len * Math.abs(q.v) / max), neg = q.v < 0; PG.text(ctx, q.name, nm - 2, y, { C, size: 12, bold: q.on, align: 'right' }); ctx.fillStyle = PG.rgba(q.color || (neg ? C.orange : C.blue), q.on === false ? 0.45 : 0.9); ctx.fillRect(neg ? x - bw : x, y - rh * 0.33, bw, rh * 0.66); PG.text(ctx, q.text == null ? K.f(q.v) : q.text, neg ? x + 5 : x - 5, y, { C, size: 11.5, bold: q.on, mono: true, align: neg ? 'left' : 'right' }); });
        return;
      }
      const n = items.length, rh = Math.min(34, (h - 12) / n), y0 = (h - rh * n) / 2, nm = o.name || 0.3 * w, tw = o.num || 42, max = o.max || Math.max(...items.map(q => Math.abs(q.v)), 1e-12);
      items.forEach((q, i) => { const y = y0 + (i + 0.5) * rh, bw = Math.max(1.5, (w - nm - tw - 14) * Math.abs(q.v) / max); PG.text(ctx, q.name, nm - 2, y, { C, size: 12, bold: q.on, align: 'right' }); ctx.fillStyle = PG.rgba(q.color || C.blue, q.on === false ? 0.45 : 0.9); ctx.fillRect(nm + 4, y - rh * 0.33, bw, rh * 0.66); PG.text(ctx, q.text == null ? K.f(q.v) : q.text, nm + 8 + bw, y, { C, size: 11.5, bold: q.on, mono: true }); });
    },
    // a table of numbers as colored cells. A = rows of numbers; o = { x, y, w, h, color (default teal), max, rows, cols (names), num (digits to print), on: [[r, c], …] (outlined) }
    heat(ctx, w, h, C, A, o) {
      o = o || {}; const R = A.length, n = A[0].length, pl = o.rows ? (o.pl || 34) : 4, pt = o.cols ? 20 : 4, X = (o.x || 0) + pl, Y = (o.y || 0) + pt, cw = ((o.w || w) - pl - 4) / n, ch = Math.min(((o.h || h) - pt - 4) / R, o.square === false ? 1e9 : cw), max = o.max || Math.max(...A.flat().map(Math.abs), 1e-12), col = o.color || C.teal;
      A.forEach((row, i) => row.forEach((q, j) => { const t = Math.min(1, Math.abs(q) / max); ctx.fillStyle = PG.rgba(q < 0 ? (o.neg || C.orange) : col, 0.06 + 0.84 * t); ctx.fillRect(X + j * cw, Y + i * ch, cw - 1, ch - 1); if (o.num != null) PG.text(ctx, K.f(q, o.num), X + (j + 0.5) * cw, Y + (i + 0.5) * ch, { C, size: Math.max(11, Math.min(13, cw * 0.34)), mono: true, align: 'center', color: t > 0.55 ? C.surface : C.ink }); }));
      (o.rows || []).forEach((s, i) => PG.text(ctx, s, X - 5, Y + (i + 0.5) * ch, { C, size: 11, align: 'right' }));
      (o.cols || []).forEach((s, j) => PG.text(ctx, s, X + (j + 0.5) * cw, Y - 9, { C, size: 11, align: 'center' }));
      (o.on || []).forEach(([i, j]) => { ctx.strokeStyle = C.ink; ctx.lineWidth = 2.4; ctx.strokeRect(X + j * cw, Y + i * ch, cw - 1, ch - 1); });
      return { X: j => X + (j + 0.5) * cw, Y: i => Y + (i + 0.5) * ch, cw, ch };
    },
    // a round node with a label inside (networks, graphs, trees); a box with one or two lines (diagrams)
    node(ctx, x, y, r, label, color, C, o) { o = o || {}; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = PG.mix(C.surface, color, o.fill == null ? 0.22 : o.fill); ctx.fill(); ctx.strokeStyle = o.on ? C.ink : color; ctx.lineWidth = o.on ? 3 : 1.8; ctx.stroke(); if (label) PG.text(ctx, label, x, y + 0.5, { C, bold: true, size: o.size || 12, align: 'center' }); },
    box(ctx, x, y, w, h, lines, color, C, o) { o = o || {}; ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, w, h, 7); else ctx.rect(x, y, w, h); ctx.fillStyle = PG.mix(C.surface, color, 0.16); ctx.fill(); ctx.strokeStyle = o.on ? C.ink : color; ctx.lineWidth = o.on ? 3 : 1.8; ctx.stroke(); [].concat(lines).forEach((s, i, L) => PG.text(ctx, s, x + w / 2, y + h / 2 + (i - (L.length - 1) / 2) * 15, { C, bold: i === 0, size: i ? 11.5 : 12.5, align: 'center' })); }
  });

  PG.tutorial = (host, T, ctl) => {
    if (!document.getElementById('pgtut-style')) { const s = document.createElement('style'); s.id = 'pgtut-style'; s.textContent = css; document.head.appendChild(s); }
    const esc = PG.esc, L = T.lessons;
    let seen = null, cur = 0, pics = [], bar = null, dead = false, built = false, opening = false, touched = false;
    const root = document.createElement('section'); root.className = 'tu'; root.dataset.tu = ''; root.setAttribute('aria-label', 'Tutorial'); host.appendChild(root);

    /* ---------- parts ---------- */
    // a picture: a drawing (ctx, w, h, C) => …, or a string of HTML (token chips, a small table, a message) shown in the same frame
    const pic = (draw, label) => { if (typeof draw === 'string') return `<div class="tu-html">${draw}</div>`; pics.push(draw); return `<canvas data-pic="${pics.length - 1}" role="img" aria-label="${esc((label || '').replace(/<[^>]+>/g, ''))}"></canvas>`; };
    const film = l => { if (!l.film) return ''; const f = l.film(); return `<ol class="tu-film n${f.length}" style="--n:${f.length}">${f.map(([d, cap, alt]) => `<li>${pic(d, alt || cap)}<p>${cap}</p></li>`).join('')}</ol>`; };
    const eq = l => (l.tex ? `<div><div class="tu-eq">\\[${l.tex}\\]</div><p class="tu-sym">${val(l.sym)}</p></div>` : '');
    // l.facts = [[label, html, 'g' (green) | 'b' (rose) | ''], …] replaces the four standard rows
    const val = x => (typeof x === 'function' ? x() : x);
    const facts = l => { const f = l.facts ? val(l.facts) : l.good ? [['You choose', val(l.choose)], ...(l.pick ? [['How to pick', val(l.pick)]] : []), ['Good at', val(l.good), 'g'], ['Struggles with', val(l.bad), 'b']] : null; return f ? `<dl class="tu-facts">${f.map(([a, b, k]) => `<dt${k ? ` class="${k}"` : ''}>${a}</dt><dd>${val(b)}</dd>`).join('')}</dl>` : ''; };
    const how = l => (l.how ? `<ul class="tu-how" style="--n:${l.how.length}">${l.how.map(h => `<li>${typeof h === 'function' ? h() : h}</li>`).join('')}</ul>` : '');
    const ask = l => (l.ask ? `<div class="tu-ask"><p><b>${l.ask[0]}</b><button type="button" data-ask aria-expanded="false">Show the answer</button></p><p class="an" aria-hidden="true">${l.ask[1]()}</p></div>` : '');
    // l.steps() = { list: [{ t, d, draw, alt, tex, n: [html, …] }, …], loop: { from, to, ask, back, on } }: side by side with room, else one below the other
    const chart = l => { const k = l.steps(), o = k.loop; return `<div class="tu-steps" style="--n:${k.list.length}">${k.list.map((s, i) => `<section class="tu-step${typeof s.draw === 'string' ? ' htm' : ''}" style="--i:${i + 1}"><div class="hd">${o && i === o.to ? `<em>${o.on}</em>` : ''}<h4><i>${i + 1}</i>${s.t}</h4><p>${s.d}</p></div><div class="pc">${pic(s.draw, s.alt)}</div><div class="tu-eq${s.rule ? ' r' : ''}">${s.rule || `\\[${s.tex}\\]`}</div><div class="nm">${s.n.map(t => `<p>${t}</p>`).join('')}</div></section>${o && i === o.to - 1 ? `<p class="tu-loop" style="--a:${o.from};--b:${o.to + 1};--w:${o.to - o.from + 1}"><span>${o.ask} <b>${o.back}</b></span></p>` : ''}`).join('')}</div>`; };
    const work = l => { const k = l.work(); return `<div class="tu-work">${pic(k.draw, k.alt)}<div><p>${k.intro}</p><ol>${k.steps.map(s => `<li>${s}</li>`).join('')}</ol><p class="so">${k.so}</p></div></div>`; };
    // which method? l.tree = { q, ways: [[answer, question, [[case, method, color], …]], …] }, two or three ways
    const tree = t => `<div class="tu-tree"><p class="q">${t.q}</p><div class="ws" style="--n:${t.ways.length}">${t.ways.map(([a, q, m]) => `<div><p class="a">${a}</p><p class="q">${q}</p><ul class="tu-picks">${m.map(([w, n, c]) => `<li data-tu style="--c:var(--p-${c})"><span>${w}</span><b>${n}</b></li>`).join('')}</ul></div>`).join('')}</div></div>`;
    const go = i => (L[i].set ? `<button type="button" class="btn primary" data-go="${i}">Show it in the lab</button>` : '');
    function table(l) {
      // l.table = { rows: [[key, name], …], cols: [[key, name, color], …], score(row, col), note, and optionally draw(row, col) (a small
      // picture), set(row, col) (the lab settings behind a cell, with watch(row, col)), metric (the score's name), show(score) (its text), hi(score) (mark it) }
      const t = l.table, show = t.show || (s => PG.fmt(Math.abs(s) < 0.005 ? 0 : s, 2)), hi = t.hi || (s => s >= 0.9), metric = t.metric || 'ARI';
      return `<div class="tu-tab" style="--n:${t.cols.length};--r:${t.cols.length + 1};--pw:min(100%,${(t.cols.length * ([6.6, 5][t.rows.length - 1] || 3.67) * (l.aspect ? 1.3 : 1)).toFixed(1)}rem)"><span></span>${t.cols.map(([, n, c]) => `<span class="h" data-tu style="--c:var(--p-${c})">${esc(n)}</span>`).join('')}`
        + t.rows.map(([d, n]) => `<span class="r">${esc(n)}</span>` + t.cols.map(([m, mn]) => { const s = t.score(d, m), cls = hi(s, d, m) ? 'hi' : '', inner = `${t.draw ? pic(t.draw(d, m), `${mn} on ${n}: ${metric} ${show(s, d, m)}`) : ''}<span>${show(s, d, m)}</span>`; return t.set ? `<button type="button" data-cell="${d},${m}" class="${cls}" title="Open ${esc(mn)}, ${esc(n)}, in the lab">${inner}</button>` : `<div class="ce ${cls}">${inner}</div>`; }).join('')).join('') + '</div>';
    }
    const duo = (a, b) => (a && b ? `<div class="tu-choose"><div>${a}</div><div>${b}</div></div>` : a || b ? `<div>${a || b}</div>` : '');
    const words = () => `<details class="tu-words"><summary>Words used here</summary><dl>${T.words.map(([a, b]) => `<div><dt>${a}:</dt> <dd>${b}</dd></div>`).join('')}</dl></details>`;
    const card = (l, i, inner) => `<article class="tu-card" data-l="${i}" style="--c:var(--p-${l.color})${l.aspect ? `;--ar:${l.aspect}` : ''}">${inner}</article>`;
    // the middle of a card, in this order, each part only when the lesson has it: pictures in a row (film), the step chart
    // (steps) with its symbols and facts, tiles (how), a table beside a formula and a worked example, a decision tree beside a tip (own)
    const middle = l => {
      const sym = l.steps && l.sym ? `<p class="tu-sym">${val(l.sym)}</p>` : '', f = facts(l), worked = l.steps ? '' : eq(l);
      return film(l) + (l.steps ? chart(l) : '') + (sym && f ? `<div class="tu-two">${sym}${f}</div>` : sym || f) + how(l)
        + duo(l.table ? `${table(l)}<p class="tu-tnote">${val(l.table.note)}</p>` : '', worked + (l.work ? work(l) : '')) + duo(l.tree ? tree(l.tree) : '', l.own ? `<p class="tu-own">${val(l.own)}</p>` : '');
    };
    const nav = () => `<ul class="tu-nav">${L.map((l, i) => `<li><button type="button" data-tu data-to="${i}" style="--c:var(--p-${l.color})"><i>${i + 1}</i>${esc(l.short)}</button></li>`).join('')}</ul>`;

    const page = () => `<p class="tu-follow"${T.lab ? '' : ' hidden'}>In the lab now: <b data-now></b><button type="button" data-inlab>Open its lesson</button></p>` + nav() + '<div class="tu-stack">' + L.map((l, i) => card(l, i, `<h3 tabindex="-1">${i + 1}. ${l.title}</h3><p class="tu-def"><span>${l.defLabel || 'What it is'}</span>${val(l.def)}</p><p class="tu-idea">${val(l.idea)}</p>${middle(l)}${l.note ? `<p class="tu-tnote">${val(l.note)}</p>` : ''}${ask(l)}<div class="tu-foot">${go(i)}<span class="sp"></span><button type="button" class="btn" data-to="${i - 1}"${i ? '' : ' disabled'}>Previous</button><button type="button" class="btn" data-to="${i + 1}"${i < L.length - 1 ? '' : ' disabled'}>Next</button></div>`)).join('') + '</div>' + words();

    /* ---------- drawing ---------- */
    function paint(all) {   // only what can be seen (every lesson before printing)
      if (dead || !built) return;
      const C = PG.col();
      root.querySelectorAll('canvas[data-pic]').forEach(el => {
        if (all !== true && el.closest('.off')) return;
        const w = el.clientWidth, h = el.clientHeight; if (w < 8) return;
        const dpr = Math.min(2.5, window.devicePixelRatio || 1); el.width = Math.round(w * dpr); el.height = Math.round(h * dpr);
        const ctx = el.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.lineJoin = ctx.lineCap = 'round';
        try { pics[+el.dataset.pic](ctx, w, h, C); } catch (e) { console.error('tutorial picture', el.getAttribute('aria-label'), e); }   // one bad picture must not hide the others
      });
    }
    function show(i, focus) {
      cur = Math.max(0, Math.min(L.length - 1, i));
      root.querySelectorAll('.tu-stack>.tu-card').forEach((c, j) => { c.classList.toggle('off', j !== cur); c.inert = j !== cur; });
      root.querySelectorAll('.tu-nav button').forEach((b, j) => b.setAttribute('aria-pressed', j === cur));
      sync(); paint();
      if (focus) { const h = root.querySelector('.tu-card:not(.off) h3'); if (h) h.focus({ preventScroll: true }); }
    }
    // the line that names the lab's method, and the shortcut to its lesson
    // a lesson with scn: ['key', …] belongs to those scenarios of the lab (link parameter sn), otherwise T.lab(settings) decides
    const labOf = s => { const l = s && s.sn && L.find(l => (l.scn || []).includes(s.sn)); return l ? l.id : T.lab ? T.lab(s) : null; };
    const fit = s => (T.lab && s ? L.findIndex(l => l.id === labOf(s)) : -1);
    function sync() {
      const now = root.querySelector('[data-now]'), i = fit(seen); if (now) now.textContent = i >= 0 ? L[i].title : '–';
      const b = root.querySelector('[data-inlab]'); if (b) b.style.visibility = i >= 0 && i !== cur ? 'visible' : 'hidden';
    }
    const unset = () => { const mj = window.MathJax; if (mj && mj.typesetClear) try { mj.typesetClear([root]); } catch (e) { /* nothing typeset yet */ } };
    function render() {
      pics = []; closeBar(); unset(); built = true;
      root.innerHTML = `<span class="tu-k">Tutorial (introductory)</span><h2>${esc(T.title)}</h2><p class="tu-lead">${T.lead}</p>` + page();
      show(cur);
      const mj = window.MathJax; if (mj && mj.startup && mj.startup.promise) mj.startup.promise.then(() => dead || mj.typesetPromise([root])).catch(() => {});
      paint();
    }

    /* ---------- the lab ---------- */
    function closeBar() { if (bar) { bar.remove(); bar = null; } }
    function guide(i, watch) {   // the bar over the bottom of the page while the reader looks at the lab
      closeBar(); const l = L[i]; bar = document.createElement('div'); bar.className = 'tu-bar'; bar.dataset.tu = ''; bar.tabIndex = -1; bar.setAttribute('aria-label', 'Tutorial guide'); bar._m = seen && T.lab ? labOf(seen) : ''; bar.style.setProperty('--c', `var(--p-${l.color})`); bar.setAttribute('role', 'region');
      bar.innerHTML = `<p><b>${i + 1} of ${L.length} · ${l.short}.</b> ${watch}</p><div class="bs"><button type="button" class="btn" data-b="prev"${i ? '' : ' disabled'} aria-label="Previous lesson">‹</button><button type="button" class="btn" data-b="read">Read lesson</button><button type="button" class="btn primary" data-b="next"${i < L.length - 1 ? '' : ' disabled'}>Next ›</button><button type="button" class="btn" data-b="x" aria-label="Close the guide">✕&#xFE0E;</button></div>`;
      document.body.appendChild(bar); bar.focus({ preventScroll: true });
      document.documentElement.style.setProperty('--tubar', bar.offsetHeight + 'px');   // the drawing toolbar stands above it (.spill in index.html)
      bar.onclick = e => {
        const b = e.target.closest('[data-b]'); if (!b) return; const k = b.dataset.b;
        if (k === 'x') { closeBar(); ctl.cancel(); ctl.focusLab(); }
        else if (k === 'read') { closeBar(); show(i); const t = root.querySelector('.tu-nav'); window.scrollTo({ top: t.getBoundingClientRect().top + scrollY - 70, behavior: PG.reduced() ? 'auto' : 'smooth' }); const h = root.querySelector(`[data-l="${i}"] h3`); h.focus({ preventScroll: true }); }
        else launch(i + (k === 'next' ? 1 : -1));
      };
    }
    // the buttons under a long lesson: start the next one at its top
    function toNav() { const y = root.querySelector('.tu-nav').getBoundingClientRect().top; if (y < 60) window.scrollTo({ top: y + scrollY - 70, behavior: 'auto' }); }
    function example(set, o) { opening = true; touched = false; try { ctl.open(set, o); } finally { opening = false; } }
    function launch(i) {
      const l = L[i]; show(i);
      if (l.set) example(l.set, { speed: l.run, runner: l.runner });
      guide(i, val(l.watch) || 'This lesson has no example of its own. Press Read lesson to go back to the tutorial.');
      if (l.set) ctl.toLab();
    }
    root.addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return; const d = b.dataset;
      if (d.to != null) { const foot = !!b.closest('.tu-foot'); show(+d.to, foot); if (foot) toNav(); }
      else if (d.inlab != null) show(fit(seen), true);
      else if (d.go != null) launch(+d.go);
      else if (d.ask != null) { const box = b.closest('.tu-ask'), on = box.classList.toggle('open'); b.setAttribute('aria-expanded', on); b.textContent = on ? 'Hide the answer' : 'Show the answer'; box.querySelector('.an').setAttribute('aria-hidden', !on); }
      else if (d.cell) { const [x, m] = d.cell.split(','), i = +b.closest('[data-l]').dataset.l, t = L[i].table; example(t.set(x, m)); guide(i, t.watch(x, m)); ctl.toLab(); }
    });

    // Settings the example itself writes, some of them late (a lab that loads its model first), belong to the hint. Once the
    // reader has touched the lab, a change to another method closes it: the hint no longer fits.
    function follow(s) {
      if (bar && !opening && T.lab) { const m = labOf(s); if (!touched) bar._m = m; else if (m !== bar._m) closeBar(); }
      sync();
    }
    // "Tutorial" in the scenario bar: open the lesson of that scenario
    const openFor = e => { const i = L.findIndex(l => (l.scn || []).includes(e.detail)); if (i < 0 || !ready) return; if (!built) { clearTimeout(idle); render(); } closeBar(); show(i, true); const t = root.querySelector('.tu-nav'); window.scrollTo({ top: t.getBoundingClientRect().top + scrollY - 70, behavior: PG.reduced() ? 'auto' : 'smooth' }); };
    document.addEventListener('pg-lesson', openFor);
    const touch = e => { if (e.target.closest && e.target.closest('.pg-mount .pg-body')) touched = true; };
    ['pointerdown', 'keydown'].forEach(k => document.addEventListener(k, touch, true));
    // the runs behind the pictures are computed in small pieces after the lab is up, or at once when the reader gets here first
    root.innerHTML = `<span class="tu-k">Tutorial (introductory)</span><h2>${esc(T.title)}</h2>`;
    const warm = (T.warm || []).slice(); let idle = 0;
    const next = () => { idle = 0; if (dead || built) return; const f = warm.shift(); if (!f) { render(); return; } try { f(); } catch (e) { console.error('tutorial', e); } idle = setTimeout(next, 25); };
    // T.ready() → promise: files the lessons need first, such as the weights of a pretrained model (the lab loads them too)
    let ready = !T.ready, near = false;
    const begin = () => { if (dead || built) return; if (near) render(); else idle = setTimeout(next, 400); };
    if (ready) begin(); else { root.insertAdjacentHTML('beforeend', '<p class="tu-lead">Loading the tutorial…</p>'); T.ready().then(() => { ready = true; begin(); }).catch(e => { console.error(e); if (!dead) root.querySelector('.tu-lead').textContent = 'The tutorial could not load. Reload the page to try again.'; }); }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); near = true; if (ready) { clearTimeout(idle); if (!built) render(); } } }, { rootMargin: '500px' });
    io.observe(root);
    // Printing: a lesson should fit on one page. The print rules are switched on for a moment, each lesson is measured on the
    // text area of a Letter or A4 page with 1 cm margins, and one that is too tall is set a little smaller.
    function fitPrint() {
      const st = root.querySelector('.tu-stack'), sheet = document.getElementById('pgtut-style').sheet; if (!st || !sheet) return;
      const rules = [...sheet.cssRules].filter(r => r.media), was = rules.map(r => r.media.mediaText), cards = [...st.children], w = st.style.width;
      try {
        rules.forEach((r, i) => { r.media.mediaText = /print|^\(max-width/.test(was[i]) ? 'all' : 'not all'; });
        st.style.width = '717px'; cards.forEach(c => { c.style.display = 'none'; });
        cards.forEach(c => {
          c.style.display = '';
          for (const z of [0.93, 0.9, 0.87, 0.84, 0.81, 0.78, 0.74]) { c.style.setProperty('--pz', z); if (st.offsetHeight <= 955) break; }
          c.style.display = 'none';
        });
      } finally {   // whatever happens, the page on screen comes back as it was
        cards.forEach(c => { c.style.display = ''; }); st.style.width = w;
        rules.forEach((r, i) => { r.media.mediaText = was[i]; });
      }
    }
    const full = () => { if (!built && ready) render(); document.querySelectorAll('.tu details,.tu-after details').forEach(d => (d.open = true)); try { fitPrint(); } catch (e) { console.error('tutorial', e); } paint(true); };
    window.addEventListener('beforeprint', full);
    const offR = PG.onResize(root, paint), offT = PG.onTheme(paint);
    return {
      // the lab's settings changed: the line above the lessons names the method
      state(s) { seen = s; follow(s); },
      destroy() { dead = true; document.removeEventListener('pg-lesson', openFor); ['pointerdown', 'keydown'].forEach(k => document.removeEventListener(k, touch, true)); clearTimeout(idle); io.disconnect(); window.removeEventListener('beforeprint', full); offR(); offT(); closeBar(); unset(); root.remove(); },
      closeGuide: closeBar
    };
  };
})();
