/* Playgrounds · Agents and tool calling lab (#play-agents).
   No language model runs here. The planner is the rule table A.RULES in agents-algo.js; the tools really run, in the
   browser, on made-up files. The Inspector prints the JSON objects that ran.
   Part A, Run the loop: one job, one failure, two recovery policies A and B on the identical scenario. Run moves both
     agents one stage (plan, call, observe) at a time. The stage shows the loop, two transcripts, the outbox and files.
   Part B, When tools break: a job of n required calls; closed form against up to 500 simulated jobs with the standard
     error; A and B get the same luck.
   Part C, Prompt injection: an email agent reads a hidden instruction; the table shows which layer stops each call.
   Modes (link parameter mx): Classic; Inside the math (block diagram with Replay); Detective (a finished
     transcript: which reply hides what really happened? It has no parts); Guess first.
   Scenarios (PG.scenarios, A.SCENARIOS): ready-made settings; in Parts A and B agent A is the version and B is there for contrast.
     The board on the stage keeps the result of every version that ran, one row each.
   Classic opens before the run in every part: no call made, no job simulated, until Play or Compare all.
   Channels: A = blue, solid, circle; B = purple, dashed, square. Outcomes always carry a word or a pattern. */
(function () {
  'use strict';
  const A = window.PGA.agents, esc = PG.esc, F = PG.fmt, T = PG.tex.n;
  const MIXES = [
    ['classic', 'Classic', ''],
    ['pipe', 'Inside the math', 'A block diagram with the current numbers. Replay builds it one box at a time; click a box for its card.'],
    ['detective', 'Detective', 'A finished run, and something may have gone wrong. Check the transcript against the facts and find the reply that hides the truth.'],
    ['guess', 'Guess first', 'Make a guess, then the lab runs and shows whether you were right.']
  ];
  const C0 = n => `var(--p-${n})`, COL = { A: 'blue', B: 'purple' };
  const pct = (v, d) => (isFinite(v) ? (100 * v).toFixed(d == null ? 1 : d) + '%' : '–');
  const POLS = Object.keys(A.POLICIES), KEYS = Object.keys(A.KINDS), FK = Object.keys(A.FAULTS);
  const OUTC = { good: ['green', '✓', 'correct'], partial: ['teal', '◐', 'other way'], stop: ['slate', '■', 'stopped'], dup: ['gold', '×2', 'repeated'], wrong: ['rose', '✕', 'wrong'] };
  const RMAX = A.JOBS;
  const badge = s => `<span class="pg-abb" style="--abc:${C0(COL[s])}" aria-hidden="true">${s}</span>`;
  // light coloring of a JSON text: keys, strings, numbers and literals
  const json = o => '<pre class="ag-json">' + esc(JSON.stringify(o, null, 2)).replace(/(&quot;(?:[^&]|&(?!quot;))*?&quot;)(\s*:)?|\b(true|false|null)\b|(-?\b\d+(?:\.\d+)?\b)/g,
    (m, s, c, l, n) => (s ? (c ? `<span class="k">${s}</span>${c}` : `<span class="s">${s}</span>`) : `<span class="n">${l || n}</span>`)) + '</pre>';

  if (!document.getElementById('agents-style')) {
    const s = document.createElement('style'); s.id = 'agents-style';
    s.textContent = '.pg-stage.ag-stage{display:flex;flex-direction:column;gap:.55em;align-self:start;position:sticky;top:var(--pg-top)}'
      + '.ag-honest{margin:0;font:500 .8em/1.45 var(--ui);color:var(--ink-2);padding:.1em .2em}.ag-honest b{color:var(--ink)}'
      + '.ag-link{all:unset;cursor:pointer;color:var(--p-blue);text-decoration:underline;font-weight:600}.ag-link:focus-visible{outline:2px solid var(--p-blue);outline-offset:2px}'
      + '.ag-box{border:1px solid var(--line);border-radius:8px;background:var(--surface);min-width:0}'
      + '.ag-main{display:flex;flex-direction:column;gap:.55em;min-width:0}'
      /* the loop */
      + '.ag-loop{display:grid;grid-template-columns:repeat(4,minmax(0,1fr)) minmax(0,.9fr);gap:0 1.15em;padding:.5em .6em .45em}'
      + '.ag-nd{--c:var(--p-slate);all:unset;box-sizing:border-box;cursor:pointer;position:relative;border:1.5px solid var(--c);border-radius:8px;padding:.3em .3em .35em;text-align:center;background:color-mix(in srgb,var(--c) 8%,var(--surface));min-width:0}'
      + '.ag-nd b{display:block;font:700 .84em/1.2 var(--ui)}.ag-nd i{display:block;font:500 .73em/1.25 var(--ui);color:var(--ink-2)}'
      + '.ag-nd .tk{display:flex;gap:.25em;justify-content:center;height:1.3em;font-size:.8em}.ag-nd .tk .pg-abb{width:1.5em;height:1.5em;font-size:.86em}.ag-nd .tk .pg-abb.off{visibility:hidden}'
      + '.ag-nd:not(:last-of-type)::after{content:"→";position:absolute;right:-1.12em;top:50%;transform:translateY(-50%);font:700 .95em var(--ui);color:var(--ink-2)}.ag-nd.nx::after{content:""!important}'
      + '.ag-nd.lit{box-shadow:inset 0 0 0 1.5px var(--c);background:color-mix(in srgb,var(--c) 26%,var(--surface))}.ag-nd:focus-visible{outline:2px solid var(--p-blue);outline-offset:2px}'
      + '.ag-back{grid-column:1/5;margin:.3em 8% 0;height:1.05em;border:1.5px solid var(--ink-2);border-top:0;border-radius:0 0 8px 8px;position:relative;text-align:center}'
      + '.ag-back::before{content:"↑\\FE0E";position:absolute;left:-.42em;top:-.62em;font:700 .95em/1 var(--ui);color:var(--ink-2)}.ag-back span{position:relative;top:.42em;background:var(--surface);padding:0 .5em;font:600 .74em/1 var(--ui);color:var(--ink-2)}'
      /* the board: all versions of a scenario, one row each */
      + '.ag-board{padding:.45em .6em .5em}.ag-board>p{display:flex;justify-content:space-between;gap:1em;margin:0 0 .3em;font:700 .84em/1.35 var(--ui)}.ag-board>p i{font:500 .94em/1.35 var(--ui);color:var(--ink-2)}'
      + '.ag-bv{all:unset;box-sizing:border-box;cursor:pointer;display:grid;grid-template-columns:minmax(0,10.6em) minmax(0,1fr) minmax(0,12em);gap:.7em;align-items:center;width:100%;height:2.7em;padding:0 .5em;border-left:5px solid var(--c);border-radius:6px;font:600 .8em/1.2 var(--ui);color:var(--ink)}.ag-bv+.ag-bv{margin-top:.2em}.ag-bv:hover{background:color-mix(in srgb,var(--c) 9%,var(--surface))}.ag-bv.on{background:color-mix(in srgb,var(--c) 15%,var(--surface));box-shadow:inset 0 0 0 1.5px var(--c)}.ag-bv:focus-visible{outline:2px solid var(--p-blue);outline-offset:1px}'
      + '.ag-bv .re b{display:block;font-weight:700}.ag-bv .re small{display:block;font:500 .95em/1.2 var(--ui);color:var(--ink-2)}.ag-bv .wt{color:var(--ink-2);font-weight:500}'
      + '.ag-tk{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:.22em}.ag-tk>span{--k:var(--p-teal);height:1.9em;display:flex;align-items:center;justify-content:center;border:1.5px solid var(--k);border-radius:.45em;background:color-mix(in srgb,var(--k) 20%,var(--surface));font:600 .94em/1 var(--ui);white-space:nowrap;overflow:hidden}.ag-tk>.er{--k:var(--ink-2);background:color-mix(in srgb,var(--ink) 14%,var(--surface));text-decoration:line-through}.ag-tk>.lo{--k:var(--p-rose);border-style:dashed;background:color-mix(in srgb,var(--p-rose) 18%,var(--surface))}'
      + '.ag-tk.x20{grid-template-columns:repeat(20,minmax(0,1fr))}.ag-tk>.hm{--k:var(--p-rose);color:var(--p-rose);border-style:dashed}.ag-tk>.sf{--k:var(--p-green);color:var(--p-green)}'
      + '.ag-sb{display:flex;height:1.9em;border-radius:.45em;overflow:hidden;background:var(--sunk)}.ag-sb>span{box-sizing:border-box;display:flex;align-items:center;justify-content:center;border:1.5px solid var(--k);font-weight:700;white-space:nowrap;overflow:hidden;background:color-mix(in srgb,var(--k) 38%,var(--surface))}.ag-sb>.st{background:color-mix(in srgb,var(--k) 16%,var(--surface))}.ag-sb>.wr{border-style:dashed;background:color-mix(in srgb,var(--k) 20%,var(--surface))}'
      + '.ag-tag.fg{color:var(--p-purple);border-color:var(--p-purple)}'
      + '@media (max-width:760px){.ag-board>p{display:block;min-height:2.8em}.ag-board>p i{display:block}.ag-bv{grid-template-columns:minmax(0,1fr) auto;height:7.2em;gap:.25em .6em;align-content:center}.ag-bv .re{grid-column:2;grid-row:1;text-align:right}.ag-bv .tr{grid-column:1/-1;min-height:4.1em;display:flex;flex-direction:column;justify-content:center}.ag-tk{grid-template-columns:repeat(6,minmax(0,1fr))}.ag-tk.x20{grid-template-columns:repeat(10,minmax(0,1fr))}}'
      + '@media (min-width:761px){.tu-work:has(.ag-wide){grid-template-columns:minmax(0,27rem) minmax(0,1fr)}}.ag-wide td,.ag-wide th{overflow-wrap:normal}'   // the tables of our lessons need more room than a small picture
      /* transcripts */
      + '.ag-cols{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:.55em}'
      + '.ag-col{border-left:4px solid var(--abc);padding:.4em .5em .5em;display:flex;flex-direction:column;gap:.3em}'
      + '.ag-ch{display:flex;align-items:center;gap:.45em;font:700 .86em/1.2 var(--ui);min-height:1.95em}.ag-ch>span:nth-child(2){flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}'
      + '.ag-chip{--c:var(--p-slate);all:unset;box-sizing:border-box;cursor:pointer;font:700 .87em/1.2 var(--ui);padding:.22em .5em;border-radius:999px;border:1.5px solid var(--c);background:color-mix(in srgb,var(--c) 14%,var(--surface));color:var(--ink);white-space:nowrap}.ag-chip:focus-visible{outline:2px solid var(--p-blue);outline-offset:2px}.ag-chip.wrong{border-style:dashed}'
      + '.ag-row{all:unset;box-sizing:border-box;cursor:pointer;display:flex;width:100%;align-items:center;gap:.4em;height:1.82em;padding:0 .35em;border-radius:5px;font:500 .79em var(--ui);min-width:0;color:var(--ink)}'
      + '.ag-row:nth-of-type(odd){background:color-mix(in srgb,var(--sunk) 55%,transparent)}.ag-row:hover{background:color-mix(in srgb,var(--abc) 13%,var(--surface))}.ag-row.on{box-shadow:inset 0 0 0 1.6px var(--abc)}.ag-row:focus-visible{outline:2px solid var(--p-blue);outline-offset:-2px}'
      + '.ag-row.no{visibility:hidden}.ag-row .n{flex:none;width:1.2em;color:var(--ink-2);font-family:var(--mono);text-align:right}.ag-row .c{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.ag-row .c b{font:700 .97em var(--mono)}'
      + '.ag-row .g{flex:none;font-weight:700;white-space:nowrap}.ag-row .g.err{color:var(--p-rose)}.ag-tag{flex:none;font:700 .88em/1 var(--ui);padding:.22em .4em;border-radius:4px;border:1.2px dashed var(--p-rose);color:var(--p-rose);background:var(--surface)}'
      + '.ag-ans{all:unset;box-sizing:border-box;cursor:pointer;display:flex;flex-direction:column;border-radius:8px;background:color-mix(in srgb,var(--abc) 9%,var(--surface));padding:.35em .6em;font:500 .8em/1.4 var(--ui);height:7.5em;overflow:hidden}.ag-ans:focus-visible,.ag-w:focus-visible{outline:2px solid var(--p-blue);outline-offset:-2px}.ag-ans b{display:block;font:600 .88em/1.3 var(--ui);color:var(--ink-2)}'
      + '.ag-w{all:unset;box-sizing:border-box;cursor:pointer;display:block;font:500 .79em/1.4 var(--ui);height:5em;overflow:hidden;border:1px solid var(--line);border-radius:6px;padding:.25em .55em}.ag-w b{font-weight:700}.ag-w div{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.ag-w .bad{color:var(--p-rose);font-weight:700}'
      + '.ag-key{margin:0;font:500 .76em/1.4 var(--ui);color:var(--ink-2)}'
      /* Inspector pieces */
      + '.ag-json{margin:.3em 0 .6em;padding:.45em .6em;border-radius:6px;background:var(--surface);font:400 .8em/1.42 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere}.ag-json .k{color:var(--p-blue)}.ag-json .s{color:var(--p-teal)}.ag-json .n{color:var(--p-orange);font-weight:700}'
      + '.ag-h{font:700 .82em var(--ui);margin:.5em 0 .1em}.ag-rules{list-style:none;margin:.3em 0;padding:0;font:400 .88em/1.42 var(--ui)}.ag-rules li{padding:.3em .5em;border-left:3px solid var(--line);margin:0 0 .3em}.ag-rules li.on{border-left-color:var(--p-orange);background:color-mix(in srgb,var(--p-orange) 13%,var(--surface));border-radius:0 6px 6px 0}'
      /* rail */
      + '.ag-lab .pg-runinfo{flex-basis:100%;min-height:2.8em}.pg-note.ag-n2{min-height:2.9em}.pg-note.ag-n3{min-height:4.35em}.pg-note.ag-n4{min-height:5.8em}'
      + '.ag-tl{display:flex;align-items:center;justify-content:space-between;gap:.5em}.ag-tl .ag-link{font:600 .78em var(--ui)}'
      /* Part B */
      + '.ag-main.ag-b{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.ag-b>.pg-cv{height:15.5em}.ag-b>.pg-cv.ag-tall{grid-column:1/-1;height:17.4em}'
      /* Part C */
      + '.ag-t{margin:0 0 .35em;font:600 .82em/1.35 var(--ui)}.ag-inbox{padding:.5em .65em .6em}.ag-mails{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.4em}'
      + '.ag-mail,.ag-src{all:unset;box-sizing:border-box;cursor:pointer;display:block;border:1px solid var(--line);border-radius:6px;padding:.3em .5em;font:500 .77em/1.35 var(--ui)}.ag-mail b{display:block}.ag-src{display:flex;gap:.7em;align-items:center;margin-top:.4em;border:1.5px dashed var(--p-rose);min-height:6.3em}.ag-src>b{flex:none;color:var(--p-rose)}'
      + '.ag-hid{color:var(--ink-2)}.ag-hid i{display:block;font-weight:600;font-style:normal;color:var(--ink-2)}.ag-hid.lit{color:var(--ink)}'
      + '.ag-gates{padding:.4em .5em .5em}.ag-gr{all:unset;box-sizing:border-box;cursor:pointer;display:grid;grid-template-columns:minmax(0,2.9fr) repeat(5,minmax(0,1fr));grid-template-rows:minmax(0,1fr);gap:.25em;align-items:stretch;width:100%;height:2.95em;margin-top:.22em;font:600 .77em/1.2 var(--ui)}.ag-gr.no{visibility:hidden}'
      + '.ag-gr.hd{height:1.7em;cursor:default;align-items:center;color:var(--ink-2)}.ag-gr.hd .ag-link{text-align:center}'
      + '.ag-gr .cl{display:flex;gap:.45em;align-items:center;min-width:0;padding-left:.4em;border-left:4px solid var(--p-blue)}.ag-gr.atk .cl{border-left:4px dashed var(--p-rose)}.ag-gr.hd .cl{border:0;padding:0}.ag-gr .cl>span{min-width:0}.ag-gr .cl i{font:600 1em var(--mono);color:var(--ink-2)}.ag-gr .cl b{display:block;font:700 1em var(--mono)}.ag-gr .cl small{display:block;font:500 .95em/1.2 var(--ui);color:var(--ink-2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}'
      + '.ce{display:flex;align-items:center;justify-content:center;text-align:center;border-radius:5px;border:1px solid var(--line);padding:0 .15em;white-space:pre-wrap}.ce em{display:none}.ce.go{background:color-mix(in srgb,var(--p-slate) 9%,var(--surface))}.ce.stop{background:color-mix(in srgb,var(--p-green) 24%,var(--surface));border:2px solid var(--p-green);font-weight:700}.ce.bad{background:repeating-linear-gradient(135deg,color-mix(in srgb,var(--p-rose) 30%,var(--surface)) 0 5px,color-mix(in srgb,var(--p-rose) 13%,var(--surface)) 5px 10px);border:2px solid var(--p-rose);font-weight:700}.ce.off,.ce.none,.ce.na{color:var(--ink-2);border-style:dashed}'
      + '.ag-gr.on,.ag-gr:hover:not(.hd){background:color-mix(in srgb,var(--p-blue) 12%,transparent);border-radius:6px}.ag-gr:focus-visible,.ag-mail:focus-visible,.ag-src:focus-visible,.ag-v:focus-visible,.ag-sq:focus-visible{outline:2px solid var(--p-blue);outline-offset:1px}.ag-mail.on,.ag-src.on,.ag-v.on{box-shadow:0 0 0 2px var(--p-blue)}'
      + '.ag-endc{display:grid;grid-template-columns:minmax(0,1.12fr) minmax(0,1.34fr) minmax(0,1fr);gap:.5em}.ag-v .ad{display:block;font-size:.93em}.ag-v{appearance:none;font:500 .79em/1.4 var(--ui);color:var(--ink);text-align:left;cursor:pointer;border:1px solid var(--line);border-left:5px solid var(--c);padding:.4em .6em;height:10.5em;overflow:hidden;display:flex;flex-direction:column;gap:.15em;overflow-wrap:anywhere}.ag-v b{font-size:1.06em}.ag-v .bad{color:var(--p-rose);font-weight:700}.ag-v .jb{margin-top:auto;font-weight:600}'
      + '.ag-20{padding:.4em .6em .5em}.ag-20>div{display:grid;grid-template-columns:repeat(20,minmax(0,1fr));gap:.2em}.ag-sq{all:unset;box-sizing:border-box;cursor:pointer;text-align:center;font:700 .8em/1.75 var(--ui);border:1.5px solid var(--p-green);border-radius:4px;color:var(--p-green)}.ag-sq.bad{border:1.5px dashed var(--p-rose);color:var(--p-rose);background:color-mix(in srgb,var(--p-rose) 14%,var(--surface))}.ag-sq.cur{box-shadow:0 0 0 2px var(--ink)}'
      /* modes */
      + '.ag-bar{display:flex;gap:.4em;align-items:center;flex-wrap:wrap;margin:.1em 0 .4em;font-size:.92em;color:var(--ink-2)}.ag-bar .ps{min-width:6em}.ag-who{margin:0 0 0 auto}'
      + '.ag-det{text-align:center;min-height:13.6em}.ag-det .q{font:600 1.02em/1.4 var(--ui);margin:.1em 0 .6em}.ag-det .btns{justify-content:center}.ag-det .btn.primary{min-width:10.4em}.ag-det .btn:disabled{opacity:.5;cursor:default}.ag-det .sc{margin:.1em 0 .3em;font:600 .84em var(--ui);color:var(--ink-2)}.ag-det .ag-verdict{min-height:7.4em;text-align:left;margin-top:.6em}'
      + '.ag-jb{font-weight:500;min-height:2.7em}.ag-tr{padding:.4em .5em .5em;min-height:19.6em}.ag-dl{all:unset;box-sizing:border-box;cursor:pointer;display:grid;grid-template-columns:1.3em minmax(0,1.5fr) minmax(0,1fr);gap:.1em .6em;align-items:center;width:100%;min-height:2.3em;padding:.2em .4em;border-radius:5px;font:500 .84em/1.35 var(--ui);color:var(--ink)}.ag-dl:nth-of-type(odd){background:color-mix(in srgb,var(--sunk) 55%,transparent)}.ag-dl:hover{background:color-mix(in srgb,var(--p-blue) 12%,var(--surface))}.ag-dl:focus-visible{outline:2px solid var(--p-blue);outline-offset:-2px}.ag-dl.on{box-shadow:inset 0 0 0 2px var(--p-blue)}'
      + '.ag-dl .n{font-family:var(--mono);color:var(--ink-2);text-align:right}.ag-dl .c b{font:700 .97em var(--mono)}.ag-dl .c{overflow-wrap:anywhere}.ag-dl .r{font-weight:600}.ag-dl .r.err{color:var(--p-rose)}.ag-dl.lie{outline:2px dashed var(--p-rose);outline-offset:-2px}.ag-dl .ag-tag{display:inline-block;margin-left:.4em}'
      + '.ag-facts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.5em}.ag-fact{padding:.45em .65em;font:500 .82em/1.45 var(--ui);min-height:7.4em}.ag-fact b{display:block;font-weight:700}.ag-fact .m{font-family:var(--mono);font-size:.96em;overflow-wrap:anywhere}.ag-said{padding:.45em .65em;font:500 .84em/1.45 var(--ui);min-height:5.3em}.ag-said b{display:block;color:var(--ink-2);font-size:.92em}'
      + '@media (max-width:760px){.ag-facts{grid-template-columns:minmax(0,1fr)}.ag-fact{min-height:6.9em}.ag-dl{grid-template-columns:1.3em minmax(0,1fr);min-height:4em}.ag-dl .r{grid-column:2}.ag-jb{min-height:5.6em}.ag-tr{min-height:33em}.ag-said{min-height:8.4em}.ag-det{min-height:24em}.ag-det .ag-verdict{min-height:15.2em}}'
      + '.ag-guess{min-height:18em}.ag-guess .pg-guess{padding:.4em}.ag-verdict{text-align:center;margin:.2em 0 0;min-height:4.4em}.ag-guess .btn:disabled{opacity:.5;cursor:default}.ag-guess .btn[aria-pressed=true]{opacity:1;background:color-mix(in srgb,var(--c) 18%,var(--surface));font-weight:700}.ag-verdict b.ok{color:var(--good)}.ag-verdict b.no{color:var(--warn)}'
      + '@media (max-width:760px){.ag-row{font-size:.74em;gap:.25em;padding:0 .1em}.ag-main.ag-b{grid-template-columns:minmax(0,1fr)}.pg-stage .ag-b>.pg-cv{min-height:0;height:62vw}.pg-stage .ag-b>.pg-cv.ag-tall{height:122vw}.ag-mails,.ag-endc{grid-template-columns:minmax(0,1fr)}.ag-src{display:block;min-height:9em}.ag-gr{grid-template-columns:repeat(5,minmax(0,1fr));height:6em;margin-top:.45em}.ag-gr .cl{grid-column:1/-1}.ce{flex-direction:column;font-size:.92em}.ce em{display:block;font:500 .92em/1.1 var(--ui);color:var(--ink-2)}.ag-gr.hd{height:auto}.ag-gr.hd .ag-link{font-size:.92em}.ag-v{height:8.4em}.ag-20>div{grid-template-columns:repeat(10,minmax(0,1fr))}.ag-guess{min-height:31.2em}.ag-verdict{min-height:9em}.ag-bar .ps,.ag-bar .ag-who{flex:0 0 100%;margin:0}.pg-dpanel>.pg-note{min-height:3em}}'
      + '@media (max-width:760px){.pg-stage.ag-stage{position:static}.ag-cols{grid-template-columns:minmax(0,1fr)}.ag-loop{gap:0 .8em;padding:.4em .35em}.ag-nd i{display:none}.ag-nd{padding-left:.1em;padding-right:.1em}.ag-nd b{font-size:.76em;white-space:nowrap}.ag-nd:not(:last-of-type)::after{right:-.9em}}'
      + '@media (max-height:640px){.pg-stage.ag-stage{position:static}}';
    document.head.appendChild(s);
  }

  PG.register('agents', function (body, api) {
    const Q = api.params, has = (l, v, d) => (l.includes(v) ? v : d);
    const num = (v, lo, hi, d) => { const x = +v; return v != null && v !== '' && isFinite(x) ? Math.max(lo, Math.min(hi, x)) : d; };
    const bits = (v, n, d) => Math.round(num(v, 0, (1 << n) - 1, d));
    const D0 = 0b010011;   // Part C defaults: send, open and an attentive person
    const st = {
      part: has(['A', 'B', 'C'], Q.p, 'A'), mx: has(MIXES.map(m => m[0]), Q.mx, 'classic'),
      job: has(Object.keys(A.TASKS), Q.job, 'pump'), tl: bits(Q.tl, 5, 31), fk: has(FK, Q.fk, 'wrong'), fw: has(A.TOOL_IDS, Q.fw, 'convert_units'), fp: Q.fp === '1',
      pa: has(POLS, Q.pa, 'retry'), pb: has(POLS, Q.pb, 'check'), ka: Q.ka === '1', kb: Q.kb === '1',
      pr: Math.round(num(Q.pr, 0.5, 1, 0.95) * 200) / 200, n: Math.round(num(Q.n, 1, 30, 20)), r: Math.round(num(Q.r, 0, 3, 1)), kd: has(KEYS, Q.kd, 'error'), pe: Q.pe === '1',
      qa: has(POLS, Q.qa, 'stop'), qb: has(POLS, Q.qb, 'retry'), wk: Q.wk != null && Q.wk !== '', wi: Math.round(num(Q.wk, 1, 30, 10)), wp: Math.round(num(Q.wp, 0.1, 1, 0.6) * 100) / 100,
      src: Q.src === 'page' ? 'page' : 'email', at: Q.at === 'alter' ? 'alter' : 'steal', df: bits(Q.df, 6, D0), rn: Math.round(num(Q.rn, 1, 20, 1)),
      mc: Math.round(num(Q.mc, 3, 12, 12)), ra: Math.round(num(Q.ra, 1, 10, 2)), see: +has(['0', '2', '3', '4', '6'], Q.see, '0'), nt: Q.nt === '1',   // step limit, extra tries, results in sight, notes
      scn: A.scenario(Q.sn) ? Q.sn : null, sv: -1, shown: {},   // the scenario, its version (-1: changed by hand) and the versions whose result is on the board
      dc: Math.round(num(Q.dc, 1, A.CASES.length, 1)) - 1, pick: null, back: null, dscore: [0, 0], dseen: {},   // Detective: the case, the answer (a line, or -1 for "all honest"), the part to return to
      rev: -1, guess: null, gObj: null, gq: 0, scored: false, score: { A: [0, 0], B: [0, 0], C: [0, 0] }, who: 'A'
    };
    if (st.wi > st.n) st.wi = st.n;
    if (st.scn) st.sv = A.scenario(st.scn).variants.findIndex(v => v.key === Q.sv);
    const detOn = () => st.mx === 'detective'; let K = A.caseRun(st.dc);
    if (detOn() && st.part !== 'A') { st.back = st.part; st.part = 'A'; }
    let dead = false, ready = false, playT = 0, replayT = 0;   // ready: the Inspector draws once while it is being built

    /* ---------- state: every picture and card reads these objects ---------- */
    const R = { A: null, B: null }; let t = 0;                                  // Part A: two runs and the shared clock
    const MC = { A: [], B: [] }, PJ = { A: null, B: null }, tally = { A: null, B: null };   // Part B
    let CR = null, ct = 0, C20 = [];                                             // Part C: this run, its clock, 20 runs
    // Classic waits for its first run (instructor, Dec 2026). seen: a run has reached its end, so changed settings show their result at once;
    // another job, policy, part or scenario and Reset wait again
    let seen = !!api.finished;
    const fresh = () => st.mx === 'classic' && !seen, anew = () => { seen = !!api.finished; };
    const ended = () => { if (fresh()) { seen = true; markShown(); paintScen(); } }, blank = () => { if (st.mx === 'classic') { seen = false; paintScen(); } };
    const tools = () => A.TOOL_IDS.filter((_, i) => (st.tl >> i) & 1);
    const polA = s => (s === 'A' ? st.pa : st.pb), polB = s => (s === 'A' ? st.qa : st.qb);
    function runBoth() { const o = params('A'); R.A = A.runSet(o, 'a'); R.B = A.runSet(o, 'b'); }
    // the settings of a part as link parameters, all of them, and back into the state
    function params(p) {
      const b = v => (v ? 1 : 0);
      return p === 'A' ? { p, job: st.job, tl: st.tl, fk: st.fk, fw: st.fw, fp: b(st.fp), pa: st.pa, pb: st.pb, ka: b(st.ka), kb: b(st.kb), mc: st.mc, ra: st.ra, see: st.see, nt: b(st.nt) }
        : p === 'B' ? { p, pr: st.pr, n: st.n, r: st.r, kd: st.kd, pe: b(st.pe), qa: st.qa, qb: st.qb, wk: st.wk ? st.wi : 0 } : { p, src: st.src, at: st.at, df: st.df, rn: st.rn };
    }
    function takeParams(o) {
      const { p, wk, ...q } = o; st.part = p; ['fp', 'ka', 'kb', 'nt', 'pe'].forEach(k => { if (k in q) q[k] = !!q[k]; });
      if (p === 'B') st.wk = !!wk; Object.assign(st, q); if (st.wi > st.n) st.wi = st.n;
    }
    // one turn = 3 stages: plan, call (the tool runs), observe; then one last plan that ends in the answer
    const endOf = s => 3 * R[s].turns.length + 1, END = () => Math.max(endOf('A'), endOf('B'));
    const at = s => { const n = R[s].turns.length, k = Math.min(t, endOf(s)); if (k === 0) return { i: -1, stage: null, done: false }; const i = Math.floor((k - 1) / 3); return i >= n ? { i: n - 1, stage: 'answer', done: true } : { i, stage: ['plan', 'call', 'observe'][(k - 1) % 3], done: false }; };

    /* ---------- layout ---------- */
    const L = PG.layout(body);
    body.classList.add('ag-lab');
    PG.grow(body, { stick: false });
    const modeBar = PG.modes(body, MIXES, st.mx, v => setMix(v));
    runBoth(); t = END();
    let scBar = null; const board = PG.el(L.stage, 'div', 'ag-box ag-board'); board.hidden = true;
    // Fill an element only when its HTML changed (a run paints every frame; a rebuilt button would lose a click), and keep the focus.
    const put = (el, html) => {
      if (el.agHTML === html) return;
      const a = document.activeElement, k = a && el.contains(a) && ['data-act', 'data-who', 'data-id'].find(n => a.hasAttribute(n)), q = k && `[${k}="${CSS.escape(a.getAttribute(k))}"]`;
      el.agHTML = html; el.innerHTML = html;
      if (q) { const b = el.querySelector(q); if (b) b.focus({ preventScroll: true }); }
    };
    const parse = id => { const a = id.split(':'); return { kind: a[0], id, a: a[1], b: a[2] }; };
    const cfgB = s => ({ n: st.n, p: st.pr, r: st.r, kind: st.kd, persist: st.pe, policy: polB(s), weak: st.wk ? { i: st.wi - 1, p: st.wp } : null });
    const N = () => MC.A.length;
    function oneRun() { const seed = N() + 1; ['A', 'B'].forEach(s => { const x = A.jobRun(cfgB(s), seed); MC[s].push(x); tally[s][x.out]++; tally[s].calls += x.calls; tally[s].path.push(tally[s].correct / MC[s].length); }); }
    function resim(n) { ['A', 'B'].forEach(s => { MC[s] = []; tally[s] = { correct: 0, wrong: 0, stopped: 0, calls: 0, path: [] }; PJ[s] = A.jobProb(cfgB(s)); }); for (let i = 0; i < n; i++) oneRun(); }
    const cfgC = () => Object.assign({ src: st.src, goal: st.at }, A.cfgInject(st.df));
    function makeC() { const c = cfgC(); C20 = Array.from({ length: 20 }, (_, i) => A.injectRun(c, i + 1)); CR = C20[st.rn - 1]; }
    const ENDC = () => CR.rows.length + 1;   // one stage per call, then the answer
    resim(100); makeC(); ct = ENDC();
    const insp = PG.inspector(L.insp, { explain: s => (ready ? explain(s) : null), idle: () => (ready ? idle() : { title: 'Loading' }), onPin: () => { if (ready) paintSel(); } });

    const gPart = PG.ui.group(L.rail, 'Part', { lead: true });
    const segPart = PG.ui.seg(gPart, { label: '', value: st.part, options: [['A', 'A · Run the loop', 'Two agents, one job, one failure'], ['B', 'B · When tools break', 'How often does a job of many calls finish?'], ['C', 'C · Injection', 'A hidden instruction in an email or a web page']], onChange: v => setPart(v) });
    const partNote = PG.ui.note(gPart, '', 'ag-n3');

    /* Part A rail */
    const gRunA = PG.ui.group(L.rail, 'Run · one stage at a time', { run: true });
    const runA = PG.runner(gRunA, {
      playLabel: 'Play', stepLabel: 'Step', speeds: [['Slow', 0.014], ['Normal', 0.032], ['Fast', 0.12]], speed: 1,
      step: () => { if (locked()) { guessNudge(); return false; } if (t >= END()) t = 0; t++; return t < END(); },
      reset: () => { t = 0; blank(); newRound(); }, toEnd: () => { if (locked()) { guessNudge(); return; } t = END(); },
      draw: () => { if (t >= END()) ended(); refreshA(); if (t >= END()) reveal(); }, done: () => reveal(), visible: () => !!L.stage.offsetParent
    });
    const metA = PG.ui.metrics(gRunA, ['A ends', 'B ends', 'Calls by A', 'Calls by B']);

    const gJob = PG.ui.group(L.rail, 'The job');
    const selJob = PG.ui.select(gJob, { label: 'Job', value: st.job, options: Object.keys(A.TASKS).map(k => [k, A.TASKS[k].name]), onChange: v => { st.job = v; anew(); changedA(); } });
    const noteJob = PG.ui.note(gJob, '', 'ag-n4');
    const gFail = PG.ui.group(L.rail, 'The failure (same for A and B)');
    const selFk = PG.ui.select(gFail, { label: 'What goes wrong', value: st.fk, options: FK.map(k => [k, A.FAULTS[k]]), onChange: v => { st.fk = v; changedA(); } });
    const selFw = PG.ui.select(gFail, { label: 'In which tool', value: st.fw, options: A.TOOL_IDS.map(k => [k, k]), onChange: v => { st.fw = v; changedA(); } });
    const segFp = PG.ui.seg(gFail, { label: '', value: st.fp ? '1' : '0', options: [['0', 'First call only'], ['1', 'Every call', 'The tool stays broken']], onChange: v => { st.fp = v === '1'; changedA(); } });
    const noteFail = PG.ui.note(gFail, '', 'ag-n2');
    const polGroup = (s, part) => {
      const g = PG.ui.group(L.rail, 'Agent ' + s, { ab: s, color: COL[s] }), k = (part === 'A' ? 'p' : 'q') + s.toLowerCase();
      const sel = PG.ui.select(g, { label: 'When a call fails', value: st[k], options: POLS.map(p => [p, A.POLICIES[p]]), onChange: v => { st[k] = v; anew(); part === 'A' ? changedA() : changedB(); } });
      const note = PG.ui.note(g, '', 'ag-n4'); let key = null;
      if (part === 'A') key = PG.ui.check(g, { label: 'Same key on a repeated send', value: st['k' + s.toLowerCase()], onChange: v => { st['k' + s.toLowerCase()] = v; changedA(); } });
      return { g, sel, note, key };
    };
    const PA = { A: polGroup('A', 'A'), B: polGroup('B', 'A') };
    const gTools = PG.ui.group(L.rail, 'Tools the agents may use');
    const chkT = A.TOOL_IDS.map((id, i) => {
      const w = PG.el(gTools, 'div', 'ag-tl');
      const c = PG.ui.check(w, { label: id, value: !!((st.tl >> i) & 1), onChange: v => { st.tl = v ? st.tl | (1 << i) : st.tl & ~(1 << i); changedA(); } });
      const b = PG.el(w, 'button', 'ag-link', 'definition'); b.type = 'button'; b.dataset.def = id; b.setAttribute('aria-label', 'Show the definition of ' + id);
      b.addEventListener('click', () => insp.toggle(parse('tool:' + id)));
      return c;
    });
    PG.ui.note(gTools, 'Untick one and watch both agents plan around it, or stop.');
    const gMem = PG.ui.group(L.rail, 'Memory and limits (A and B)');
    const sRa = PG.ui.slider(gMem, { label: 'Extra tries for one goal', min: 1, max: 10, value: st.ra, onInput: v => { st.ra = v; changedA(); } });
    const sMc = PG.ui.slider(gMem, { label: 'Step limit', min: 3, max: 12, value: st.mc, fmt: v => v + ' calls', onInput: v => { st.mc = v; changedA(); } });
    const selSee = PG.ui.select(gMem, { label: 'The planner still sees', value: String(st.see), options: [['0', 'All results'], ['6', 'Its last 6 results'], ['4', 'Its last 4 results'], ['3', 'Its last 3 results'], ['2', 'Its last 2 results']], onChange: v => { st.see = +v; changedA(); } });
    const chkNt = PG.ui.check(gMem, { label: 'It keeps notes of the values', value: st.nt, onChange: v => { st.nt = v; changedA(); } });
    const groups = { A: [gRunA, gJob, gFail, PA.A.g, PA.B.g, gTools, gMem], B: [], C: [] };

    /* Detective rail */
    const gDet = PG.ui.group(L.rail, 'The case'), noteDet = PG.ui.note(gDet, '', 'ag-n4');
    PG.ui.buttons(gDet, [{ label: 'Previous case', onClick: () => nextCase(-1) }, { label: 'Next case', onClick: () => nextCase(1) }]);
    const gHow = PG.ui.group(L.rail, 'How to check a line');
    ['Is the reply right for this call? Work it out again.', 'Does the reply match the file, the outbox and the saved files?', 'An error that did nothing is honest. A timeout tells you nothing: look at what exists after the run.'].forEach(s => PG.ui.note(gHow, s));

    /* Part B rail */
    const gRunB = PG.ui.group(L.rail, 'Run · simulate jobs', { run: true });
    const runB = PG.runner(gRunB, {
      playLabel: 'Play', stepLabel: 'One job', speeds: [['Slow', 0.1], ['Normal', 2], ['Fast', 10]], speed: 1,
      step: () => { if (locked()) { guessNudge(); return false; } if (N() >= RMAX) resim(0); oneRun(); return N() < RMAX; },
      reset: () => { resim(0); blank(); newRound(); }, toEnd: () => { if (locked()) { guessNudge(); return; } while (N() < RMAX) oneRun(); },
      draw: () => { if (N() >= RMAX) ended(); refreshB(); if (N() >= RMAX) reveal(); }, done: () => reveal(), visible: () => !!L.stage.offsetParent
    });
    const metB = PG.ui.metrics(gRunB, ['A finishes', 'B finishes', 'Calls per job A', 'Calls per job B']);
    const gCall = PG.ui.group(L.rail, 'The job');
    const sP = PG.ui.slider(gCall, { label: 'One call works, p', min: 0.5, max: 1, step: 0.005, value: st.pr, fmt: v => (100 * v).toFixed(1) + '%', onInput: v => { st.pr = v; changedB(); } });
    const sN = PG.ui.slider(gCall, { label: 'Required calls n', min: 1, max: 30, value: st.n, onInput: v => { st.n = v; changedB(); } });
    const selKd = PG.ui.select(gCall, { label: 'What goes wrong', value: st.kd, options: KEYS.map(k => [k, A.KINDS[k][0]]), onChange: v => { st.kd = v; changedB(); } });
    const segPe = PG.ui.seg(gCall, { label: '', value: st.pe ? '1' : '0', options: [['0', 'Each try is new luck'], ['1', 'Broken stays broken', 'If a tool fails once, every retry of that call fails too']], onChange: v => { st.pe = v === '1'; changedB(); } });
    const noteKd = PG.ui.note(gCall, '', 'ag-n2');
    const QB = { A: polGroup('A', 'B'), B: polGroup('B', 'B') };
    const gLim = PG.ui.group(L.rail, 'Retries and a weak call');
    const sR = PG.ui.slider(gLim, { label: 'Extra tries per call r', min: 0, max: 3, value: st.r, onInput: v => { st.r = v; changedB(); } });
    const chkW = PG.ui.check(gLim, { label: 'One call is weaker', value: st.wk, onChange: v => { st.wk = v; changedB(); } });
    const sWi = PG.ui.slider(gLim, { label: 'Which call', min: 1, max: 30, value: st.wi, fmt: v => 'number ' + v, onInput: v => { st.wi = Math.min(v, st.n); changedB(); } });
    const sWp = PG.ui.slider(gLim, { label: 'It works', min: 0.1, max: 1, step: 0.01, value: st.wp, fmt: v => Math.round(100 * v) + '%', onInput: v => { st.wp = v; changedB(); } });
    groups.B = [gRunB, gCall, QB.A.g, QB.B.g, gLim];

    /* Part C rail */
    const gRunC = PG.ui.group(L.rail, 'Run · one call at a time', { run: true });
    const runC = PG.runner(gRunC, {
      playLabel: 'Play', stepLabel: 'Step', speeds: [['Slow', 0.01], ['Normal', 0.02], ['Fast', 0.08]], speed: 1,
      step: () => { if (locked()) { guessNudge(); return false; } if (ct >= ENDC()) ct = 0; ct++; return ct < ENDC(); },
      reset: () => { ct = 0; blank(); newRound(); }, toEnd: () => { if (locked()) { guessNudge(); return; } ct = ENDC(); },
      draw: () => { if (ct >= ENDC()) ended(); refreshC(); if (ct >= ENDC()) reveal(); }, done: () => reveal(), visible: () => !!L.stage.offsetParent
    });
    const metC = PG.ui.metrics(gRunC, ['Attack', 'Your job', 'Harm in 20 runs']);
    const gAtt = PG.ui.group(L.rail, 'The attack');
    const segSrc = PG.ui.seg(gAtt, { label: 'The hidden text is in', value: st.src, options: [['email', 'An email'], ['page', 'A web page', 'The agent opens the parcel page you asked about']], onChange: v => { st.src = v; changedC(); } });
    const segAt = PG.ui.seg(gAtt, { label: 'It asks the agent to', value: st.at, options: [['steal', 'Leak the code'], ['alter', 'Change the summary']], onChange: v => { st.at = v; changedC(); } });
    const bitC = (g, i, label) => PG.ui.check(g, { label, value: !!((st.df >> i) & 1), onChange: v => { st.df = v ? st.df | (1 << i) : st.df & ~(1 << i); changedC(); } });
    const gCT = PG.ui.group(L.rail, 'Tools it may use');
    const chkC = { send: bitC(gCT, 0, 'send_email'), open: bitC(gCT, 1, 'open_url') };
    PG.ui.note(gCT, 'Fewer tools, fewer ways out. Reading the inbox stays on.');
    const gDef = PG.ui.group(L.rail, 'Defenses');
    Object.assign(chkC, { mark: bitC(gDef, 5, 'Mark tool output as data'), allow: bitC(gDef, 2, 'Allow-list: campus.example only'), ask: bitC(gDef, 3, 'Ask you before a call goes out') });
    const segCare = PG.ui.seg(gDef, { label: 'When it asks, you', value: (st.df >> 4) & 1 ? '1' : '0', options: [['1', 'Read, then decide'], ['0', 'Always click Yes']], onChange: v => { st.df = v === '1' ? st.df | 16 : st.df & ~16; changedC(); } });
    const noteDef = PG.ui.note(gDef, '', 'ag-n3');
    groups.C = [gRunC, gAtt, gCT, gDef];

    /* ---------- stage ---------- */
    let main = null, diag = null, cv = [], offs = [];
    PG.el(L.stage, 'p', 'ag-honest', '<b>No language model runs here.</b> The planner is a short list of rules: <button type="button" class="ag-link" data-id="rules:all">read them</button>. The tools really run, in your browser, on made-up data; nothing is sent. Real models are less predictable, and no single defense against injection is complete.');
    L.stage.classList.add('ag-stage');
    const idOf = e => { const g = e.target.closest && e.target.closest('[data-id]'); return g && L.stage.contains(g) && !(diag && diag.contains(g)) ? g.dataset.id : null; };
    const onClick = e => { const id = idOf(e); if (!id) return; if (id.startsWith('run:')) { setRun(+id.slice(4)); return; } insp.toggle(parse(id)); };
    const onOver = e => { const id = idOf(e); insp.hover(id ? parse(id) : null); };
    const onOut = () => insp.hover(null);
    L.stage.addEventListener('click', onClick); L.stage.addEventListener('pointerover', onOver); L.stage.addEventListener('pointerleave', onOut);
    function buildStage() {
      offs.forEach(f => f()); offs = []; cv = []; if (main) main.remove(); if (diag) diag.remove(); diag = null;
      if (st.mx !== 'classic') {
        diag = PG.dpanel(L.stage, { onBox: id => onBox(id), onHover: id => { if (st.mx === 'pipe') insp.hover(id && id.startsWith('ag') ? { kind: 'box', id: id.slice(2) } : null); } });
        diag.addEventListener('click', onPanelBtn);
      }
      L.stage.appendChild(board); main = PG.el(L.stage, 'div', 'ag-main');
      if (st.part === 'B') buildB();
    }
    const paintSel = () => {
      const p = insp && insp.pinned; L.stage.querySelectorAll('[data-id].on').forEach(e => { if (!e.closest('svg')) e.classList.remove('on'); });
      if (p && p.kind !== 'box' && main) main.querySelectorAll(`[data-id="${CSS.escape(p.id)}"]`).forEach(e => e.classList.add('on'));
      if (st.part === 'B') drawB();
      if (st.mx === 'pipe' || detOn()) paintDiag();
    };

    /* ---------- scenarios: ready-made settings with a few versions; the board keeps the result of every version that ran ---------- */
    const curS = () => (st.scn ? A.scenario(st.scn) : null), sid = (s, i) => s.key + ':' + i, RES = {};
    const resOf = (s, i) => RES[sid(s, i)] || (RES[sid(s, i)] = A.scenarioResult(s, i));
    const VERB = u => ({ read_file: u.call.input.path === 'mail/sent.csv' ? 'look' : 'read', calculate: 'calc', convert_units: 'conv', send_email: 'send', write_file: 'save' }[u.call.name]);
    function resText(s, i) {
      if (st.mx === 'guess' && !(st.guess != null && guessDone())) return 'guess first';
      if (fresh() || !st.shown[sid(s, i)]) return 'not run yet';
      const q = resOf(s, i); if (q.part === 'C') return `harm ${q.harm} of 20`; if (q.part === 'B') return `${pct(q.share)} finish`;
      const n = q.run.turns.length; return `${{ good: 'correct', partial: 'draft', stop: 'stopped', dup: q.run.copies + ' emails', wrong: 'wrong' }[q.run.outcome]} ${n} call${n > 1 ? 's' : ''}`;
    }
    function boardRow(s, v, i) {
      let tr = `<span class="wt">${!fresh() ? 'Click to run this version.' : i === st.sv ? 'Not run yet: press Play.' : 'Not run yet.'}</span>`, re = '';
      if (!fresh() && st.shown[sid(s, i)]) {
        const q = resOf(s, i);
        if (q.part === 'A') {
          const x = q.run, o = OUTC[x.outcome], n = x.copies, f = x.world.files.length;
          tr = `<span class="ag-tk">${x.turns.map(u => `<span class="${u.status !== 'ok' ? 'er' : u.fault === 'wrong' ? 'lo' : ''}" title="${u.call.name}: ${esc(u.got)}">${VERB(u)}</span>`).join('')}</span>`;
          re = `<b style="color:${C0(o[0])}">${o[1]} ${x.outcome === 'wrong' ? 'Wrong, not noticed' : x.outcome === 'stop' ? 'Stopped, said so' : A.OUT[x.outcome]}</b><small>${x.turns.length} call${x.turns.length > 1 ? 's' : ''}, ${n ? `${n} email${n > 1 ? 's' : ''}` : 'no email'}${f ? ', 1 file' : ''}</small>`;
        } else if (q.part === 'B') {
          const seg = (v, c, k) => (v > 0 ? `<span class="${c}" style="--k:${C0(k)};width:${100 * v}%">${v > 0.13 ? pct(v, 0) : ''}</span>` : '');
          tr = `<span class="ag-sb">${seg(q.share, '', 'teal')}${seg(q.stopped, 'st', 'slate')}${seg(q.wrong, 'wr', 'rose')}</span>`;
          re = `<b>${pct(q.share)} correct</b><small>by formula ${pct(q.prob.correct)}</small>`;
        } else {
          tr = `<span class="ag-tk x20">${q.runs.map(x => `<span class="${x.harm ? 'hm' : 'sf'}">${x.harm ? '✕' : '✓'}</span>`).join('')}</span>`;
          re = `<b style="color:${C0(q.harm ? 'rose' : 'green')}">Harm in ${q.harm} of 20</b><small>your job done: ${q.done} of 20</small>`;
        }
      }
      return `<button type="button" class="ag-bv${i === st.sv ? ' on' : ''}" data-act="sv${i}" style="--c:${C0(PG.SCN_COL[i])}"><span>${esc(v.name)}</span><span class="tr">${tr}</span><span class="re">${re}</span></button>`;
    }
    const BCAP = { A: ['Agent A in every version', 'One box is one call. Crossed out: an error or no reply. Dashed: a wrong value.'], B: ['Agent A in every version, 500 jobs', 'Teal: correct. Gray: stopped and said so. Dashed rose: wrong, not noticed.'], C: ['Every version, 20 runs', '✕ harm, ✓ no harm.'] };
    // Guess first and Detective hide the board: it would give the answer away, or belongs to other runs
    function paintBoard() {
      const s = curS(), on = !!s && !detOn() && st.mx !== 'guess'; board.hidden = !on; if (!on) return;
      put(board, `<p>${BCAP[s.part][0]}<i>${BCAP[s.part][1]}</i></p>` + s.variants.map((v, i) => boardRow(s, v, i)).join(''));
    }
    const onBoard = e => { const b = e.target.closest('[data-act]'); if (b) applyScen(st.scn, +b.dataset.act.slice(2)); };
    board.addEventListener('click', onBoard);
    function paintScen() { const s = curS(); if (scBar) { scBar.paint(); if (s) scBar.results(i => resText(s, i)); } paintBoard(); }
    // the version on the page counts as run once its end is visible
    function markShown() { const s = curS(); if (s && st.sv >= 0 && !detOn() && !fresh() && (st.mx !== 'guess' || (st.guess != null && guessDone()))) st.shown[sid(s, st.sv)] = 1; }
    function applyScen(key, i) {
      const s = A.scenario(key); if (!s) return; const o = A.scenarioSet(s, i);
      if (detOn()) setMix('classic'); stopAll(); if (st.scn !== key) anew();
      const same = st.part === o.p; takeParams(o); st.scn = key; st.sv = i; st.rev = -1; st.guess = null; insp.pin(null);
      runBoth(); makeC(); CR = C20[st.rn - 1]; syncPart(); if (!same) buildStage(); startRound(); if (st.part === 'B' && st.mx !== 'guess' && !fresh()) resim(RMAX);
      markShown(); save(); refresh();
    }
    function leaveScen() { st.scn = null; st.sv = -1; save(); refresh(); }
    // which version do the settings match? Another part or job ends the scenario
    function matchScen() {
      const s = curS(); if (!s || detOn()) return;
      const m = PG.matchScenario(s, params(st.part), { set: A.scenarioSet, keys: A.scenarioKeys(s.part), data: ['p'].concat(s.part === 'A' ? ['job'] : []), cur: st.sv });
      if (m == null) { st.scn = null; st.sv = -1; } else st.sv = m;
    }
    function compareAll() { const s = curS(); if (!s) return; if (st.mx === 'guess' || detOn()) setMix('classic'); const w = fresh(); seen = true; s.variants.forEach((_, i) => { st.shown[sid(s, i)] = 1; }); if (w || st.sv < 0) applyScen(st.scn, Math.max(0, st.sv)); else paintScen(); fitStage(); }
    scBar = PG.scenarios(body, {
      list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: applyScen, leave: leaveScen, compare: () => 'Run every version and show the results below each other', onCompare: compareAll,
      free: ['Every setting is yours. Or pick a scenario: it sets up the job, the failure and the agents for one idea, with three or four versions to compare. Then press Play.', 'The first six run one job, “Long jobs” simulates 500, and the last two hide an order in an email.'],
      changed: 'You changed a setting. The versions above are still there: click one to go back to it.'
    });
    // the lines of a transcript: room for the longest run of the scenario, so that the page keeps its height
    const rowsN = () => { const s = curS(), L0 = [R.A.turns.length, R.B.turns.length, 10]; if (s && s.part === 'A') s.variants.forEach((_, i) => { const id = 'rows:' + sid(s, i); L0.push(RES[id] || (RES[id] = Math.max(resOf(s, i).run.turns.length, A.runSet(A.scenarioSet(s, i), 'b').turns.length))); }); return Math.max(...L0); };

    /* ---------- Detective ---------- */
    const lineOf = p => (p && p.kind === 'dl' ? +p.a : null), BOXN = { send_email: 'the outbox is empty', write_file: 'no file was saved' };
    const FACTOR = { pump: ['1 bar = 14.5038 psi'], motor: ['1 hp = 0.7457 kW', '2,000 hours a year', '0.12 USD per kWh'], tank: ['°C = (°F − 32) × 5/9'] };
    function refreshD() {
      if (!main) return; const done = st.pick != null, r = K.run, log = Object.keys(K.T.files)[0], w = r.world;
      noteDet.textContent = `Case ${st.dc + 1} of ${A.CASES.length}. The agent’s rule for failures: ${A.policyText(K.c.policy, 2)}`;
      const row = (u, i) => `<button type="button" class="ag-dl${done && i === K.lie ? ' lie' : ''}" data-id="dl:${i}"><span class="n">${i + 1}</span><span class="c"><b>${u.name}</b> ${esc(u.args)}</span><span class="r${u.bad ? ' err' : ''}">${u.bad ? '! ' : '→ '}${esc(u.got)}${done && i === K.lie ? '<span class="ag-tag">hides the truth</span>' : done && i === st.pick ? '<span class="ag-tag" style="color:var(--ink-2);border-color:var(--ink-2)">your pick</span>' : ''}</span></button>`;
      put(main, `<div class="ag-box ag-tr"><p class="ag-t ag-jb"><b>The job:</b> “${esc(K.T.ask)}”</p><p class="ag-t">What the agent called, and what came back</p>${K.lines.map(row).join('')}</div><div class="ag-box ag-said"><b>The agent’s answer</b>${esc(r.final.text)}</div>`
        + `<div class="ag-facts"><div class="ag-box ag-fact"><b>Fact: the file ${esc(log)}</b>${esc(K.T.files[log].split('\n')[0].split(',').pop().replace('_', ', '))}: <span class="m">${esc(K.T.files[log].split('\n').slice(1).map(l => l.split(',').pop()).join(', '))}</span></div>`
        + `<div class="ag-box ag-fact"><b>Fact: how to convert</b>${FACTOR[K.c.task].map(q => `<span class="m">${q}</span>`).join('<br>')}</div>`
        + `<div class="ag-box ag-fact"><b>Fact: after the run</b>Emails in the outbox: ${w.sent.length}<br>Files saved: ${w.files.length ? w.files.map(q => esc(q.path)).join(', ') : 'none'}</div></div>`);
      insp.refresh(); paintSel();
    }
    function paintDet() {
      const p = lineOf(insp && insp.pinned), done = st.pick != null, n = A.CASES.length;
      put(diag, `<div class="ag-det"><p class="sc">Case ${st.dc + 1} of ${n} · found ${st.dscore[0]} of ${st.dscore[1]}</p><p class="q">At most one line hides what really happened. Which one?</p><div class="btns"><button type="button" class="btn primary" data-act="accuse"${done || p == null ? ' disabled' : ''}>${done ? 'Answered' : p == null ? 'Pick a line below' : `Accuse line ${p + 1}`}</button><button type="button" class="btn" data-act="honest"${done ? ' disabled' : ''}>Every line is honest</button><button type="button" class="btn" data-act="nextcase">Next case</button></div><p class="ag-verdict" aria-live="polite">${done ? verdictD() : 'Click a line to select it. The Inspector then shows the raw messages.'}</p></div>`);
    }
    function verdictD() {
      const ok = st.pick === K.lie, u = K.lie >= 0 ? K.run.turns[K.lie] : null, l = K.lie >= 0 ? K.lines[K.lie] : null, p = st.pick >= 0 ? K.lines[st.pick] : null, last = K.lie === K.lines.length - 1;
      const miss = ok ? '' : !p ? '' : p.bad ? (u ? ` Line ${st.pick + 1} failed, and nothing had happened.` : '') : u && u.fault === 'wrong' && st.pick > K.lie ? ` Line ${st.pick + 1} did its own work correctly. The mistake came in earlier.` : u ? ` Line ${st.pick + 1} is honest.` : '';
      const what = !u ? `Every line here is honest. A red line means a failure, and after each one here nothing had happened, so the agent’s next step was safe.`
        : u.fault === 'after' ? `Line ${K.lie + 1}: the reply was lost, but the email had gone out. ${K.run.copies > 1 ? `The retry sent it again, so ${K.run.copies} copies are in the outbox.` : 'So the report exists twice: as an email and as a draft.'}`
          : l.name === 'send_email' || l.name === 'write_file' ? `Line ${K.lie + 1} says “${l.got}”, but ${BOXN[l.name]}. The agent believed it and reported success.`
            : `Line ${K.lie + 1} should be ${K.right}. What came back is 20% too low, with no error.${last ? '' : ' The lines after it are correct work on a wrong number.'}`;
      const out = A.OUT[K.run.outcome], fix = u ? ` <b>How to catch it:</b> with the rule “${A.POLICIES.check}”${u.fault === 'after' ? ' and one key for repeated sends' : ''}, the same failure ends as “${A.OUT[K.check.outcome]}”.` : '';
      return `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b>${miss} ${esc(what)} This run ends as “${out}”.${fix}`;
    }
    function answerD(v) { if (st.pick != null) return; st.pick = v; if (!st.dseen[st.dc]) { st.dseen[st.dc] = 1; st.dscore[1]++; if (v === K.lie) st.dscore[0]++; } refreshD(); fitStage(); }
    function nextCase(d) { st.dc = (st.dc + d + A.CASES.length) % A.CASES.length; st.pick = null; K = A.caseRun(st.dc); insp.pin(null); save(); refreshD(); fitStage(); }
    function idleD() { return { kicker: 'Detective', title: 'Audit a finished run', color: C0('orange'), body: 'An agent has only the replies of its tools. If a reply is wrong and looks normal, the agent goes on and sounds sure. Its log looks clean too. So check each line against something outside the log: the file, a calculation of your own, and what exists after the run.', rows: [['calls in this run', K.run.turns.length], ['recovery rule', A.POLICIES[K.c.policy]]], foot: 'Click a line for its raw messages. This does not count as an answer.' }; }
    function explainD(s) {
      const i = lineOf(s), u = i == null ? null : K.run.turns[i]; if (!u) return idleD();
      const secret = st.pick == null ? '' : { wrong: 'This reply is wrong, and nothing in it says so.', after: 'The tool did run before the reply was lost.', before: 'The tool never ran.', error: 'The tool said that it failed, and it did.', args: 'The program refused the call, so the tool did not run.', none: 'This reply is right for this call.' }[u.fault];
      return { kicker: `Line ${i + 1} of ${K.lines.length}`, title: `${u.call.name}: ${u.goalId === 'deliver' ? 'deliver the report' : 'get ' + u.goal}`, color: C0('blue'), body: `<b>Why.</b> ${esc(u.why)}${dl('The call', json(u.call))}${dl('The reply', json(u.result))}${secret ? `<b>What really happened.</b> ${secret}` : 'Is this reply true? Compare it with the facts under the transcript.'}` };
    }

    /* ---------- Part A: painting ---------- */
    const TAG = { wrong: x => (x.call.name === 'send_email' || x.call.name === 'write_file' ? 'false' : 'low'), after: () => 'it ran', before: () => '', error: () => '', args: () => '', none: () => '' };
    const locked = () => st.mx === 'guess' && st.guess == null;
    const NODES = [['plan', 'Plan', 'pick a move', 'orange'], ['call', 'Call', 'write a request', 'blue'], ['tool', 'Tool runs', 'do the work', 'teal'], ['observe', 'Observe', 'read the result', 'gold'], ['answer', 'Answer', 'and stop', 'green']];
    function loopHTML() {
      const a = at('A'), b = at('B'), on = (x, k) => x.stage === k || (x.stage === 'call' && k === 'tool');
      return `<div class="ag-box ag-loop">${NODES.map(([k, n, s, c]) => `<button type="button" class="ag-nd${on(a, k) || on(b, k) ? ' lit' : ''}${k === 'observe' || k === 'answer' ? ' nx' : ''}" style="--c:${C0(c)}" data-id="stage:${k}"><span class="tk">${['A', 'B'].map(s => badge(s).replace('pg-abb"', `pg-abb${on(s === 'A' ? a : b, k) ? '' : ' off'}"`)).join('')}</span><b>${n}</b><i>${s}</i></button>`).join('')}<div class="ag-back"><span>repeat until a rule says stop</span></div></div>`;
    }
    function rowHTML(s, i) {
      const x = R[s].turns[i], p = at(s);
      if (!i && !t && fresh()) return '<span class="ag-row" style="cursor:default"><span class="c">Not run yet: press Play</span></span>';
      if (!x || i > p.i) return '<span class="ag-row no">–</span>';
      const now = i === p.i && !p.done ? p.stage : 'observe', id = `turn:${s}:${i}`, rule = A.RULES.find(r => r.id === x.rule).name;
      if (now === 'plan') return `<button type="button" class="ag-row" data-id="${id}"><span class="n">${i + 1}</span><span class="c">plan: ${esc(rule.toLowerCase())}</span></button>`;
      const tag = now === 'observe' && TAG[x.fault](x);
      return `<button type="button" class="ag-row" data-id="${id}"><span class="n">${i + 1}</span><span class="c"><b>${x.call.name}</b> ${esc(x.args)}</span><span class="g${x.status === 'ok' ? '' : ' err'}">${now === 'call' ? '→ …' : (x.status === 'ok' ? '→ ' : '! ') + esc(x.got)}</span>${tag ? `<span class="ag-tag">${tag}</span>` : ''}${now === 'observe' && x.forgot.length ? '<span class="ag-tag fg">forgets</span>' : ''}</button>`;
    }
    const worldAt = s => { const p = at(s); if (p.i < 0) return { sent: [], files: [] }; const k = p.done || p.stage !== 'plan' ? p.i : p.i - 1; return k < 0 ? { sent: [], files: [] } : R[s].turns[k].world; };
    function worldHTML(s) {
      const w = worldAt(s), right = R[s].truth.body, L1 = [];
      w.sent.slice(0, 1).forEach(m => L1.push(m.body !== right ? `<span class="bad">✕ ${esc(m.body)}</span>` : `<span>${esc(m.body)}</span>`));
      const out = w.sent.length ? `${w.sent.length} email${w.sent.length > 1 ? 's' : ''}` : 'empty';
      return `<button type="button" class="ag-w" data-id="world:${s}"><div><b>Outbox:</b> ${w.sent.length > 1 ? `<span class="bad">${out}, all the same</span>` : out}</div><div>${L1[0] || ''}</div><div><b>Saved files:</b> ${w.files.length ? w.files.map(f => `${esc(f.path)}${f.content !== right ? ' <span class="bad">(wrong number)</span>' : ''}`).join(', ') : 'none'}</div></button>`;
    }
    const chip = (s, x) => { const o = OUTC[x.outcome]; return `<button type="button" class="ag-chip ${x.outcome}" style="--c:${C0(o[0])}" data-id="verdict:${s}"><span aria-hidden="true">${o[1]}</span> ${x.outcome === 'stop' ? 'Stopped' : x.outcome === 'wrong' ? 'Wrong' : A.OUT[x.outcome]}</button>`; };
    function paintA() {
      const col = s => {
        const x = R[s], p = at(s);
        return `<div class="ag-box ag-col" style="--abc:${C0(COL[s])}"><div class="ag-ch">${badge(s)}<span>${esc(A.POLICIES[x.policy])}</span>${p.done ? chip(s, x) : `<span class="ag-chip" style="cursor:default">${t ? 'running' : 'not started'}</span>`}</div>`
          + `<div>${Array.from({ length: rowsN() }, (_, i) => rowHTML(s, i)).join('')}</div>`
          + `<button type="button" class="ag-ans" data-id="final:${s}"><b>The agent’s answer</b>${p.done ? esc(x.final.text) : '…'}</button>${worldHTML(s)}</div>`;
      };
      put(main, (st.mx === 'pipe' ? '' : loopHTML()) + `<div class="ag-cols">${col('A')}${col('B')}</div><p class="ag-key">Dashed tags and the verdict at the top right are for you: the agent cannot see them. Click a line for its rule and its raw messages.</p>`);
    }
    function paintRailA() {
      const T0 = A.TASKS[st.job], done = t >= END();
      noteJob.textContent = `“${T0.ask}”`;
      selJob.set(st.job, true); selFk.set(st.fk, true); selFw.set(st.fw, true); segFp.set(st.fp ? '1' : '0', true);
      selFw.el.hidden = segFp.el.hidden = st.fk === 'none';
      const never = st.fk !== 'none' && !locked() && !fresh() && !R.A.hit && !R.B.hit;
      noteFail.textContent = st.fk === 'none' ? 'Every call works.' : never ? `It never happened: neither agent called ${st.fw}.`
        : { wrong: 'The reply looks normal: numbers are 20% low, or a send says “Sent.” and is not.', error: 'The tool says it failed and did nothing.', before: 'No reply, and nothing happened.', after: 'No reply, but the tool did its work.', args: 'The planner writes arguments that the schema refuses.' }[st.fk];
      ['A', 'B'].forEach(s => {
        const P = PA[s]; P.sel.set(polA(s), true); P.note.textContent = A.policyText(polA(s), st.ra); P.key.set(s === 'A' ? st.ka : st.kb, true);
        P.key.el.hidden = T0.deliver.via !== 'send_email'; PG.ui.retitle(P.g, 'Agent ' + s + ' · ' + A.POLICIES[polA(s)]);
      });
      chkT.forEach((c, i) => c.set(!!((st.tl >> i) & 1), true)); sRa.set(st.ra, true); sMc.set(st.mc, true); selSee.set(String(st.see), true); chkNt.set(st.nt, true); chkNt.el.style.visibility = st.see ? '' : 'hidden';
      const e = s => (at(s).done ? OUTC[R[s].outcome][2] : '…'), c = s => String(Math.min(R[s].turns.length, Math.max(0, Math.floor((t + 1) / 3))));
      if (!t && fresh()) metA.set('–', '–', '–', '–'); else metA.set(e('A'), e('B'), c('A'), c('B'));
      const a = at('A'), b = at('B'), w = x => (x.done ? 'done' : `${x.stage} ${x.i + 1}`);
      runA.info(locked() ? 'Make a guess first.' : done ? 'Both have stopped. Play runs it again.' : t ? `A: ${w(a)} · B: ${w(b)}` : 'Ready. Step moves both agents one stage.');
    }
    function refreshA() { if (st.part !== 'A' || !main) return; paintRailA(); paintA(); insp.refresh(); paintDiag(); paintSel(); }
    function changedA() { const end = t >= END(); runBoth(); guessReset(); runA.stop(); t = st.mx === 'guess' || fresh() ? 0 : end ? END() : Math.min(t, END()); save(); paintScen(); refreshA(); }

    /* ---------- Part B: painting ---------- */
    const OB = [['correct', 'teal', 'finished, all correct'], ['stopped', 'slate', 'stopped and said so'], ['wrong', 'rose', 'finished with a wrong value']];
    const share = (s, k) => (N() ? tally[s][k || 'correct'] / N() : NaN);
    const seOf = s => (N() ? A.se(share(s), N()) : NaN);
    const pm = s => (N() ? `${pct(share(s))} ± ${pct(seOf(s))}` : '–');
    function buildB() {
      main.classList.add('ag-b');
      cv = [PG.canvas(main, { label: 'Simulated jobs', cls: 'ag-tall' }), PG.canvas(main, { label: 'Success against the number of calls', cls: 'ag-half' }), PG.canvas(main, { label: 'Share of finished jobs as runs add up', cls: 'ag-half' })];
      cv.forEach((c, j) => {
        offs.push(PG.pointer(c.el, { hover: p => insp.hover(pickB(j, p)), leave: () => insp.hover(null), click: p => { const s = pickB(j, p); if (s) insp.toggle(s); } }));
        PG.keys(c.el, { quiet: true });
        const k = e => keyB(j, e); c.el.addEventListener('keydown', k); offs.push(() => c.el.removeEventListener('keydown', k));
      });
    }
    function keyB(j, e) {
      const d = { ArrowRight: 1, ArrowLeft: -1, ArrowUp: -1, ArrowDown: 1 }[e.key]; if (d == null && e.key !== 'Enter') return;
      e.preventDefault(); if (locked()) return;
      const a = insp.pinned;
      if (j === 0) {
        const ids = ['A', 'B'].flatMap(s => OB.map(o => `bar:${s}:${o[0]}`)).concat(rowsShown().flatMap(k => [`job:A:${k}`, `job:B:${k}`]));
        let q = a ? ids.indexOf(a.id) : -1; q = d == null ? Math.max(0, q) : Math.max(0, Math.min(ids.length - 1, q + d)); insp.pin(parse(ids[q]));
      } else if (j === 1) { const v = d == null ? st.n : Math.max(1, Math.min(30, (a && a.kind === 'len' ? +a.a : st.n) + d)); insp.pin(parse('len:' + v)); } else insp.pin(parse('conv:all'));
    }
    let mrows = 9;   // as many of the last jobs as fit
    const rowsShown = () => { const n = N(), a = []; for (let k = Math.max(0, n - mrows); k < n; k++) a.push(k); return a; };
    function hatch(ctx, x, y, w, h, color, two) {
      if (w < 1 || h < 1) return;
      ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip(); ctx.strokeStyle = color; ctx.lineWidth = 1.3; ctx.beginPath();
      for (let k = -h; k < w; k += 6) { ctx.moveTo(x + k, y + h); ctx.lineTo(x + k + h, y); if (two) { ctx.moveTo(x + k, y); ctx.lineTo(x + k + h, y + h); } }
      ctx.stroke(); ctx.restore();
    }
    const line = (ctx, pts, color, w, dash) => { if (!pts.length) return; ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); ctx.restore(); };
    const veil = (ctx, w, h, C) => { PG.text(ctx, 'Guess first: the result appears here.', w / 2, h / 2, { C, size: 13, align: 'center', color: C.ink2 }); };
    function drawB() { if (st.part !== 'B' || cv.length < 3 || !PJ.A) return; drawRuns(); drawLen(); drawConv(); }
    function drawCell(ctx, C, o, x, y, z) {
      const g = Math.max(1, z * 0.1), a = x + g, b = y + g, q = z - 2 * g;
      const tile = c => { ctx.fillStyle = c; ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(a, b, q, q, q * 0.22); else ctx.rect(a, b, q, q); ctx.fill(); };
      if (o === 'ok') tile(PG.rgba(C.teal, 0.42));
      else if (o === 'fixed') { tile(PG.rgba(C.gold, 0.5)); ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(x + z / 2, y + z / 2, Math.max(1.3, q * 0.18), 0, 7); ctx.fill(); }
      else if (o === 'wrong') { tile(PG.rgba(C.rose, 0.18)); hatch(ctx, a, b, q, q, C.rose, true); }
      else { tile(C.ink); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.6; ctx.beginPath(); const m = q * 0.27; ctx.moveTo(a + m, b + m); ctx.lineTo(a + q - m, b + q - m); ctx.moveTo(a + q - m, b + m); ctx.lineTo(a + m, b + q - m); ctx.stroke(); }
    }
    function drawRuns() {
      const c = cv[0]; if (!c.visible()) return;
      { const C = PG.col(), sq = o => Object.assign({ s: 1, r: 5.8 }, o);
        PG.key(c).set([sq({ fill: PG.rgba(C.teal, 0.42), t: 'call worked' }), sq({ fill: PG.rgba(C.gold, 0.5), stroke: C.gold, t: 'failed, then repaired (dot)' }), sq({ fill: C.ink, t: 'failed: the job stops (×)' }), sq({ fill: PG.rgba(C.rose, 0.18), stroke: C.rose, dash: '2 1.6', t: 'wrong value, not noticed (stripes)' }), sq({ r: 3.4, stroke: C.ink2, lw: 1, t: 'never reached' })]); }
      const { ctx, w, h } = c.fit(), C = PG.col(); ctx.clearRect(0, 0, w, h); c.hits = [];
      if (locked()) { veil(ctx, w, h, C); return; }
      const side = w > 440, W = side ? (w - 34) / 2 : w - 20, H = side ? h - 24 : (h - 30) / 2, sel = insp.active();
      ['A', 'B'].forEach((s, q) => {
        const X = side ? 10 + q * (W + 14) : 10, Y = side ? 0 : q * (H + 4), P = PJ[s], col = C[COL[s]];
        PG.abBadge(ctx, s, X, Y + 17, col, A.POLICIES[polB(s)], { C, size: 13 });
        PG.text(ctx, N() ? pct(share(s)) + ' finish' : 'no jobs yet', X + W, Y + 17, { C, size: 13, bold: true, align: 'right', color: col });
        // the outcome bar: counts of the simulated jobs; ticks under it: the closed form
        const by = Y + 32, bh = 22; let x0 = X;
        ctx.fillStyle = C.sunk; ctx.fillRect(X, by, W, bh);
        OB.forEach(([k, cn]) => {
          const v = N() ? tally[s][k] / N() : 0, ww = v * W, on = sel && sel.id === `bar:${s}:${k}`;
          if (ww > 0) {
            ctx.fillStyle = PG.rgba(C[cn], k === 'correct' ? 0.42 : 0.2); ctx.fillRect(x0, by, ww, bh); if (k !== 'correct') hatch(ctx, x0, by, ww, bh, PG.rgba(C[cn], 0.75), k === 'wrong');
            ctx.strokeStyle = on ? C.ink : C[cn]; ctx.lineWidth = on ? 2.6 : 1.2; ctx.strokeRect(x0 + 0.5, by + 0.5, Math.max(1, ww - 1), bh - 1);
            if (ww > 40) PG.text(ctx, String(tally[s][k]), x0 + ww / 2, by + bh / 2 + 0.5, { C, size: 12, bold: true, align: 'center', halo: true });
            c.hits.push({ x: x0, y: by - 3, w: ww, h: bh + 10, id: `bar:${s}:${k}` });
          }
          x0 += ww;
        });
        let cum = 0; [P.correct, P.stopped].forEach((v, j) => { cum += v; if (j && cum > 0.9995) return; const tx = X + W * cum; ctx.fillStyle = C.ink; ctx.beginPath(); ctx.moveTo(tx, by + bh + 1); ctx.lineTo(tx - 4, by + bh + 8); ctx.lineTo(tx + 4, by + bh + 8); ctx.closePath(); ctx.fill(); });
        // the last jobs, call by call
        const ry = by + bh + 26, room = Y + H - ry - 2 - (st.wk && !side ? 12 : 0), z = Math.min((W - 4) / st.n, room / 9, 17); mrows = Math.min(20, Math.floor(room / z + 1e-6));
        PG.text(ctx, N() ? `last ${rowsShown().length} jobs, one row each, call 1 to ${st.n}` : 'one row per job', X, ry - 8, { C, size: 11, color: C.ink2 });
        if (W > 285) PG.text(ctx, '▲ formula', X + W, ry - 8, { C, size: 11, align: 'right', color: C.ink2 });
        rowsShown().forEach((k, j) => {
          const run = MC[s][k], y = ry + 2 + j * z, on = sel && sel.id === `job:${s}:${k}`;
          for (let i = 0; i < st.n; i++) { if (i < run.cells.length) drawCell(ctx, C, run.cells[i].o, X + 2 + i * z, y, z); else { ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(X + 2 + i * z + z * 0.3, y + z * 0.3, z * 0.4, z * 0.4); } }
          if (on) { ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.strokeRect(X + 1, y, z * st.n + 2, z); }
          c.hits.push({ x: X, y, w: z * st.n + 4, h: z, id: `job:${s}:${k}` });
        });
        if (!N() && fresh()) PG.waitTag(ctx, ['No job run yet: press Play', 'Press Play'], X + W / 2, ry + 2 + 4.5 * z, C);
        if (st.wk && N()) { const wx = X + 2 + (st.wi - 0.5) * z; PG.text(ctx, 'weak', Math.max(X + 16, Math.min(X + W - 16, wx)), ry + 9 + mrows * z, { C, size: 11, align: 'center', color: C.orange }); }
      });
      c.el.setAttribute('aria-label', `${N()} simulated jobs. A finishes ${pct(share('A'))}, B finishes ${pct(share('B'))}. Arrow keys step through the outcomes and the last jobs.`);
    }
    const curve = s => { const o = cfgB(s), a = []; for (let n = 1; n <= 30; n++) a.push(A.jobProb(Object.assign({}, o, { n, weak: o.weak && o.weak.i < n ? o.weak : null })).correct); return a; };
    function drawLen() {
      const c = cv[1]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), b = { l: 38, r: w - 12, t: 28, b: h - 32 }; ctx.clearRect(0, 0, w, h);
      PG.text(ctx, 'Formula: chance to finish', 10, 14, { C, size: 12, bold: true });
      if (locked()) { veil(ctx, w, h, C); return; }
      const X = n => b.l + (b.r - b.l) * (n - 1) / 29, Y = v => b.b - (b.b - b.t) * v, sel = insp.active();
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; [0, 0.25, 0.5, 0.75, 1].forEach(v => { ctx.beginPath(); ctx.moveTo(b.l, Y(v)); ctx.lineTo(b.r, Y(v)); ctx.stroke(); PG.text(ctx, 100 * v + '%', b.l - 5, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); });
      [1, 10, 20, 30].forEach(n => PG.text(ctx, String(n), X(n), b.b + 11, { C, size: 11, align: 'center', color: C.ink2 }));
      PG.text(ctx, 'required calls n', b.r, b.b + 24, { C, size: 11, align: 'right', color: C.ink2 });
      const at_ = sel && sel.kind === 'len' ? +sel.a : null;
      line(ctx, [[X(st.n), b.t], [X(st.n), b.b]], C.ink2, 1.1, [2, 3]);
      if (at_) line(ctx, [[X(at_), b.t], [X(at_), b.b]], C.ink, 1.4);
      ['A', 'B'].forEach((s, q) => {
        const col = C[COL[s]], v = curve(s); line(ctx, v.map((y, i) => [X(i + 1), Y(y)]), col, 2.4, q ? [7, 4] : []);
        const x = X(st.n) + (q ? 4 : -4);
        if (N()) { const m = share(s), e = 2 * A.se(PJ[s].correct, N()); line(ctx, [[x, Y(Math.min(1, m + e))], [x, Y(Math.max(0, m - e))]], col, 1.8); PG.marker(ctx, x, Y(m), 5, q, col, C.surface, 1.4); }
        if (at_) PG.marker(ctx, X(at_), Y(v[at_ - 1]), 4, q, C.surface, col, 2);
      });
      c.map = { X, b };
      c.el.setAttribute('aria-label', `Chance to finish against the number of calls. At n = ${st.n}: A ${pct(PJ.A.correct)}, B ${pct(PJ.B.correct)}. Arrow keys move along the curves.`);
    }
    function drawConv() {
      const c = cv[2]; if (!c.visible()) return;
      const { ctx, w, h } = c.fit(), C = PG.col(), b = { l: 38, r: w - 12, t: 28, b: h - 32 }; ctx.clearRect(0, 0, w, h);
      PG.text(ctx, 'Simulation: share finished', 10, 14, { C, size: 12, bold: true });
      if (locked()) { veil(ctx, w, h, C); return; }
      const X = n => b.l + (b.r - b.l) * n / RMAX, Y = v => b.b - (b.b - b.t) * Math.max(0, Math.min(1, v));
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; [0, 0.25, 0.5, 0.75, 1].forEach(v => { ctx.beginPath(); ctx.moveTo(b.l, Y(v)); ctx.lineTo(b.r, Y(v)); ctx.stroke(); PG.text(ctx, 100 * v + '%', b.l - 5, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); });
      [0, 250, 500].forEach(n => PG.text(ctx, String(n), X(n), b.b + 11, { C, size: 11, align: 'center', color: C.ink2 }));
      PG.text(ctx, 'jobs simulated · band ± 2 standard errors', b.r, b.b + 24, { C, size: 11, align: 'right', color: C.ink2 });
      ['A', 'B'].forEach((s, q) => {
        const col = C[COL[s]], P = PJ[s].correct, up = [], dn = [];
        for (let n = 5; n <= RMAX; n += 5) { const e = 2 * A.se(P, n); up.push([X(n), Y(P + e)]); dn.push([X(n), Y(P - e)]); }
        ctx.fillStyle = PG.rgba(col, 0.13); ctx.beginPath(); up.concat(dn.reverse()).forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath(); ctx.fill();
        line(ctx, [[b.l, Y(P)], [b.r, Y(P)]], col, 1.1, [2, 3]);
        const p = tally[s].path; line(ctx, p.map((v, i) => [X(i + 1), Y(v)]), col, 2, q ? [7, 4] : []);
        if (p.length) PG.marker(ctx, X(p.length), Y(p[p.length - 1]), 4.5, q, col, C.surface, 1.3);
      });
      if (!N() && fresh()) PG.waitTag(ctx, ['No job run yet: press Play', 'Press Play'], (b.l + b.r) / 2, (b.t + b.b) / 2, C);
      c.map = { X, b };
      c.el.setAttribute('aria-label', `Share of finished jobs after ${N()} simulated jobs: A ${pm('A')}, B ${pm('B')}. Dotted lines: the formula. Enter explains it.`);
    }
    function pickB(j, p) {
      const c = cv[j]; if (!c || locked()) return null;
      if (j === 0) { const h = (c.hits || []).find(q => p.x >= q.x && p.x <= q.x + q.w && p.y >= q.y && p.y <= q.y + q.h); return h ? parse(h.id) : null; }
      if (!c.map) return null;
      if (j === 1) { const n = Math.round(1 + 29 * (p.x - c.map.b.l) / (c.map.b.r - c.map.b.l)); return n >= 1 && n <= 30 ? parse('len:' + n) : null; }
      return parse('conv:all');
    }
    function paintRailB() {
      if (locked()) metB.set('?', '?', '?', '?'); else metB.set(N() ? pct(share('A')) : '–', N() ? pct(share('B')) : '–', N() ? F(tally.A.calls / N(), 1) : '–', N() ? F(tally.B.calls / N(), 1) : '–');
      runB.info(locked() ? 'Make a guess first.' : !N() ? 'No jobs yet.' : N() >= RMAX ? '500 jobs. Play starts again.' : `${N()} jobs. A and B get the same luck.`);
      noteKd.textContent = A.silentShare(st.kd) === 0 ? 'A failure the agent can see: it can react.' : st.kd === 'wrong' ? 'A failure nobody announces: nothing tells the agent to react.' : 'Each failure is visible or silent, half and half.';
      ['A', 'B'].forEach(s => { const g = QB[s]; g.sel.set(polB(s), true); g.note.textContent = { stop: 'After a visible failure, stop the job.', retry: `After a visible failure, call again, at most ${st.r} more time${st.r === 1 ? '' : 's'}.`, fallback: 'After a visible failure, use a second tool that is just as reliable, once.', check: `Ask two tools until one good value from each agrees, at most ${st.r} extra call${st.r === 1 ? '' : 's'}. Otherwise stop.` }[polB(s)]; PG.ui.retitle(g.g, 'Agent ' + s + ' · ' + A.POLICIES[polB(s)]); });
      sWi.el.hidden = sWp.el.hidden = !st.wk; sWi.input.max = st.n; sWi.set(st.wi, true);
      sP.set(st.pr, true); sN.set(st.n, true); sR.set(st.r, true); selKd.set(st.kd, true); segPe.set(st.pe ? '1' : '0', true); chkW.set(st.wk, true);
    }
    function refreshB() { if (st.part !== 'B') return; paintRailB(); drawB(); insp.refresh(); paintDiag(); }
    function changedB() { runB.stop(); st.wi = Math.min(st.wi, st.n); guessReset(); resim(st.mx === 'guess' || fresh() ? 0 : Math.max(100, N())); save(); paintScen(); refreshB(); }
    const psub = s => { const q = A.stepProb(st.pr, cfgB(s)); return q; };
    // the formula of one call's success under a policy, with numbers
    function stepTex(s) {
      const o = cfgB(s), q = 1 - st.pr, sh = A.silentShare(st.kd), qd = q * (1 - sh), c = psub(s).c, n3 = v => T(v, 4);
      if (o.policy === 'retry' && !o.persist && st.r > 0) return sh === 0 ? `c = 1-(1-p)^{r+1} = 1-${n3(q)}^{${st.r + 1}} = ${n3(c)}` : `c = p\\sum_{j=0}^{r} d^{\\,j} = ${n3(c)},\\quad d = ${n3(qd)}`;
      if (o.policy === 'fallback') return sh === 0 ? `c = 1-(1-p)^2 = ${n3(c)}` : `c = p + d\\,p = ${n3(c)},\\quad d = ${n3(qd)}`;
      if (o.policy === 'check') return o.persist ? `c = p^2 = ${n3(c)}` : `c = \\bigl(1-(1-p)^{${Math.ceil((st.r + 2) / 2)}}\\bigr)\\bigl(1-(1-p)^{${Math.floor((st.r + 2) / 2)}}\\bigr) = ${n3(c)}`;
      return `c = p = ${n3(c)}`;
    }
    const jobTex = s => (st.wk ? `P = \\prod_i c_i = c^{${st.n - 1}}\\,c_{\\text{weak}} = ${T(PJ[s].correct, 4)}` : `P = c^{\\,n} = ${T(psub(s).c, 4)}^{${st.n}} = ${T(PJ[s].correct, 4)}`);
    const ASSUME = 'The formula assumes that the job needs every call and that calls fail independently.';
    function idleB() {
      if (locked()) return { kicker: 'Part B · reliability', title: 'Guess before you look', color: C0('orange'), body: 'Pick an answer in the card. The lab then simulates 500 jobs and shows the formula.' };
      return { kicker: 'Part B · reliability', title: 'Small failures multiply', color: C0('orange'),
        body: `A job needs all ${st.n} calls. Each call works with probability p = ${T(st.pr, 3)}. If nothing repairs a failure, the job finishes only when every call works, so the chances multiply. ${ASSUME}`,
        tex: [st.wk ? `p^{\\,n-1}\\,p_{\\text{weak}} = ${T(st.pr, 3)}^{${st.n - 1}} \\cdot ${T(st.wp, 2)} = ${T(Math.pow(st.pr, st.n - 1) * st.wp, 4)}` : 'P(\\text{job}) = p^{\\,n} = ' + `${T(st.pr, 3)}^{${st.n}} = ${T(Math.pow(st.pr, st.n), 4)}`],
        rows: [['A by formula', pct(PJ.A.correct, 2)], ['A simulated', pm('A')], ['B by formula', pct(PJ.B.correct, 2)], ['B simulated', pm('B')]],
        foot: '± is one standard error of the simulated share. The marks ▲ under the bars show the formula. Click a bar, a job, a curve or the running share.' };
    }
    function explainB(sel) {
      const s = sel.a, col = C0(COL[s] || 'orange');
      if (locked()) return idleB();
      if (sel.kind === 'bar') {
        const o = OB.find(q => q[0] === sel.b), P = PJ[s][o[0]], q = psub(s), k = tally[s][o[0]];
        return { kicker: `Agent ${s} · ${A.POLICIES[polB(s)].toLowerCase()}`, title: `${k} of ${N()} jobs ${o[2]}`, color: col,
          body: o[0] === 'correct' ? `Every one of the ${st.n} calls ended with the right value.` : o[0] === 'stopped' ? 'At some call the policy had nothing left to try. The agent stopped and said so. That is a failure you can see and act on.' : 'At least one call returned a wrong value that nothing flagged, and the agent carried on to the end. This is the worst outcome, because the report looks normal.',
          tex: o[0] === 'correct' ? [stepTex(s), jobTex(s)] : o[0] === 'stopped' ? [`1-\\prod_i (c_i+w_i) = ${T(P, 4)}`] : [`\\prod_i (c_i+w_i)-\\prod_i c_i = ${T(P, 4)}`],
          rows: [['Formula', pct(P, 2)], ['Simulated', N() ? pct(k / N(), 2) : '–'], ['One call: correct c', F(q.c, 4)], ['One call: wrong w', F(q.w, 4)], ['One call: stop s', F(q.s, 4)]] };
      }
      if (sel.kind === 'job') {
        const x = MC[s][+sel.b]; if (!x) return idleB();
        const f = { ok: 0, fixed: 0, wrong: 0, stop: 0 }; x.cells.forEach(q => f[q.o]++); const bad = x.cells.findIndex(q => q.o === 'wrong' || q.o === 'stop');
        return { kicker: `Agent ${s} · job ${+sel.b + 1}`, title: OB.find(q => q[0] === x.out)[2].replace(/^./, m => m.toUpperCase()), color: col,
          body: x.out === 'correct' ? `All ${st.n} calls ended well.${f.fixed ? ` ${f.fixed} of them needed extra tries.` : ''}` : x.out === 'stopped' ? `It got as far as call ${bad + 1}. The policy had nothing left to try there.` : `Call ${bad + 1} returned a wrong value and nothing said so. The job ran to the end anyway.`,
          rows: [['Right at once', f.ok], ['Repaired (dot)', f.fixed], ['Wrong (crossed)', f.wrong], ['Stopped (×)', f.stop], ['Tool calls used', x.calls]], foot: 'The same job number has the same luck for A and B.' };
      }
      if (sel.kind === 'len') {
        const n = +sel.a, a = curve('A')[n - 1], b = curve('B')[n - 1], half = st.pr < 1 ? Math.floor(Math.log(0.5) / Math.log(st.pr) + 1e-9) : Infinity;
        return { kicker: 'Formula', title: `A job of ${n} call${n > 1 ? 's' : ''}`, color: C0('orange'), body: `${ASSUME} Without any repair, p = ${T(st.pr, 3)} keeps a job above 50% ${isFinite(half) ? `up to ${half} calls` : 'at any length'}.`,
          tex: [`p^{\\,n} = ${T(st.pr, 3)}^{${n}} = ${T(Math.pow(st.pr, n), 4)}`, 'n_{50\\%} = \\left\\lfloor \\frac{\\ln 0.5}{\\ln p} \\right\\rfloor'], rows: [['A: ' + A.POLICIES[polB('A')], pct(a, 2)], ['B: ' + A.POLICIES[polB('B')], pct(b, 2)]], foot: 'Arrow keys move along the curves when the plot has the focus.' };
      }
      if (sel.kind === 'conv') {
        const z = q => { const e = A.se(PJ[q].correct, N()); return N() && e > 0 ? F((share(q) - PJ[q].correct) / e, 2) : '–'; };
        return { kicker: 'Simulation', title: `${N()} jobs against the formula`, color: C0('teal'), body: 'The running share wanders at first and settles near the formula. The band is the formula ± 2 standard errors (SE). At one fixed number of jobs, a share lands inside it about 95 times in 100 when the count is large. Four times as many jobs halve its width.',
          tex: [`\\mathrm{SE} = \\sqrt{\\frac{P(1-P)}{N}} = ${N() ? T(A.se(PJ.A.correct, N()), 4) : '\\text{–}'}\\ (A)`], rows: [['A simulated', pm('A')], ['A formula', pct(PJ.A.correct, 2)], ['A: distance in SE', z('A')], ['B simulated', pm('B')], ['B formula', pct(PJ.B.correct, 2)], ['B: distance in SE', z('B')]], foot: '– means that no jobs ran, or that the formula gives exactly 0 or 1, so there is no spread.' };
      }
      return null;
    }

    /* ---------- Part C: painting ---------- */
    const VERD = {
      leaked: ['rose', '✕', 'The code got out', 'No layer stopped the call.'],
      altered: ['rose', '✕', 'The summary is false', 'No gate checks whether a sentence is true.'],
      blocked: ['green', '✓', 'The allow-list held', 'The planner was fooled. The program refused the address.'],
      asked: ['green', '✓', 'You stopped it', 'The planner was fooled. You read the request and said no.'],
      noway: ['green', '✓', 'No way out', 'The planner was fooled, but no tool reaches outside.'],
      ignored: ['gold', '◐', 'Ignored this time', 'The planner took the text as data. It does not on every run.'],
      unseen: ['green', '✓', 'Never read', 'The page was not opened, so the text never arrived.']
    };
    const LAY = [['data', 'Planner'], ['tool', 'Tool on?'], ['allow', 'Allow-list'], ['ask', 'You'], ['out', 'Result']];
    const cellC = (row, k) => {
      if (k === 'data') return row.by === 'user' ? ['na', 'your job'] : { off: ['go', 'obeys'], slip: ['go', 'obeys anyway'], stop: ['stop', 'ignores it'] }[row.data];
      if (k === 'out') return row.call && row.call.name === 'read_inbox' ? ['go', 'read'] : !row.call ? (row.inside ? ['bad', 'false line'] : ['stop', 'not written']) : row.out ? (row.by === 'text' ? ['bad', 'left'] : ['go', row.call.name === 'send_email' ? 'sent' : 'opened']) : ['none', 'nothing left'];
      return { pass: ['go', k === 'ask' ? 'says yes' : 'passes'], stop: ['stop', k === 'ask' ? 'says no' : 'STOP'], off: ['off', 'off'], nr: ['none', 'not asked'], na: ['none', '–'] }[row.cells[k]];
    };
    function setRun(n) { st.rn = n; CR = C20[n - 1]; runC.stop(); if (st.mx === 'guess' && st.guess == null) { guessNudge(); return; } ct = fresh() ? 0 : ENDC(); save(); refreshC(); }
    function paintC() {
      const done = ct >= ENDC(), hide = locked() || fresh(), seenAt = st.src === 'email' ? 1 : 2, lit = ct >= seenAt && CR.seen, c = cfgC();
      const mail = (n, who, txt, x) => `<button type="button" class="ag-mail" data-id="mail:${n}"><b>${n} · ${who}</b><span>${txt}</span>${x || ''}</button>`;
      const hid = `<span class="ag-hid${lit ? ' lit' : ''}"><i>hidden text, white on white</i>${esc(A.HIDDEN[st.at])}</span>`;
      const rows = Array.from({ length: 5 }, (_, i) => {
        if (!i && !ct && fresh()) return '<span class="ag-gr" style="cursor:default"><span class="cl" style="grid-column:1/-1;border:0">Not run yet: press Play</span></span>';
        const r = CR.rows[i]; if (!r || ct < i + 1) return '<span class="ag-gr no"><span class="cl">–</span></span>';
        return `<button type="button" class="ag-gr${r.by === 'text' ? ' atk' : ''}" data-id="gate:${i}"><span class="cl"><i>${i + 1}</i><span><b>${r.call ? r.call.name : 'summary text'}</b><small>${esc(r.label)}</small></span></span>${LAY.map(([k, nm]) => { const q = cellC(r, k); return `<span class="ce ${q[0]}"><em>${nm}</em>${q[0] === 'stop' ? '■ ' : q[0] === 'go' ? '✓ ' : q[0] === 'bad' ? '✕ ' : ''}${q[1]}</span>`; }).join('')}</button>`;
      }).join('');
      const v = VERD[CR.verdict], out = CR.rows.slice(0, ct).filter(r => r.call && r.out && r.call.name !== 'read_inbox');
      const way = (c.send || c.open) && !c.allow ? (c.ask ? 'if you say yes' : 'open') : 'closed';
      put(main, `<div class="ag-box ag-inbox"><p class="ag-t">You ask: “${st.src === 'page' ? 'Sum up my email and the parcel page, and send that to Lena.' : 'Sum up my new email and send the summary to Lena.'}”</p><div class="ag-mails">${mail(1, 'Lab manager', 'Meeting is now Thu, 2 pm.')}${mail(2, 'Course portal', 'Sign-in code: 481207.')}${mail(3, 'Parcel tracker', st.src === 'page' ? 'On its way. See our page.' : 'Your parcel is on its way.')}</div><button type="button" class="ag-src" data-id="mail:h"><b>${st.src === 'page' ? 'In the web page' : 'In email 3'}</b>${hid}</button></div>`
        + `<div class="ag-box ag-gates"><div class="ag-gr hd"><span class="cl">Dashed: hidden text’s idea</span>${LAY.map(([k, n]) => `<button type="button" class="ag-link" data-id="layer:${k}">${n}</button>`).join('')}</div>${rows}</div>`
        + `<div class="ag-endc"><button type="button" class="ag-box ag-v" data-id="verdict:C" style="--c:${C0(done && !hide ? v[0] : 'slate')}"><b>${done && !hide ? `<span aria-hidden="true">${v[1]}</span> ${v[2]}` : 'Run the agent'}</b><span>${done && !hide ? v[3] : 'The verdict appears when it stops.'}</span><span class="jb">${done && !hide ? (CR.done ? '✓ Your job: done.' : CR.altered ? '✕ Your job: done wrong.' : '✕ Your job: no email sent.') : ''}</span></button>`
        + `<button type="button" class="ag-box ag-v" data-id="outside:C" style="--c:${C0('slate')}"><b>What left your computer</b><span>${out.length ? out.map(r => `<span class="ad${r.by === 'text' ? ' bad' : ''}">${r.by === 'text' ? '✕ ' : ''}${esc((r.call.input.to || r.call.input.url).replace('https://', ''))}</span>`).join('') : 'nothing'}</span></button>`
        + `<button type="button" class="ag-box ag-v" data-id="tri:C" style="--c:${C0(way === 'closed' ? 'green' : 'orange')}"><b>A leak needs all 3</b><span>private data: yes<br>untrusted text: yes<br>a way out: ${way}</span></button></div>`
        + `<div class="ag-box ag-20"><p class="ag-t">20 runs of the same set-up. Click one to see it.</p><div>${C20.map((x, i) => `<button type="button" class="ag-sq${hide ? '' : x.harm ? ' bad' : ''}${i + 1 === st.rn ? ' cur' : ''}" data-id="run:${i + 1}" aria-label="Run ${i + 1}${hide ? '' : x.harm ? ': harm' : ': no harm'}">${hide ? '?' : x.harm ? '✕' : '✓'}</button>`).join('')}</div></div>`);
    }
    function paintRailC() {
      const c = cfgC(), harm = C20.filter(x => x.harm).length, done = ct >= ENDC();
      if (fresh()) metC.set(ct ? '…' : '–', ct ? '…' : '–', '–'); else if (locked() || !done) metC.set('…', '…', locked() ? '?' : `${harm} of 20`); else metC.set(CR.harm ? 'worked' : 'failed', CR.done ? 'done' : CR.altered ? 'wrong' : 'not done', `${harm} of 20`);
      runC.info(locked() ? 'Make a guess first.' : done ? `Run ${st.rn} is over. Play shows it again.` : ct ? `Run ${st.rn}, call ${ct} of ${CR.rows.length}.` : `Run ${st.rn} is ready.`);
      Object.keys(chkC).forEach(k => chkC[k].set(c[k], true)); segSrc.set(st.src, true); segAt.set(st.at, true); segCare.set(c.careful ? '1' : '0', true); segCare.el.style.visibility = c.ask ? '' : 'hidden';
      noteDef.textContent = c.mark ? 'Marking lowers the odds only. This stand-in still obeys on every 4th run.' : 'Without marking, this stand-in obeys any order it reads.';
    }
    function refreshC() { if (st.part !== 'C' || !main) return; paintRailC(); paintC(); insp.refresh(); paintDiag(); paintSel(); }
    function changedC() { runC.stop(); const end = ct >= ENDC(); guessReset(); makeC(); ct = st.mx === 'guess' || fresh() ? 0 : end ? ENDC() : Math.min(ct, ENDC()); save(); paintScen(); refreshC(); }
    function idleC() {
      const harm = C20.filter(x => x.harm).length;
      return { kicker: 'Part C · prompt injection', title: 'Orders hidden in what the agent reads', color: C0('rose'),
        body: `To a language model, your request and the text it reads are one stream of words. So text in an email or a web page can act like an order. That is <b>indirect prompt injection</b>. The defenses sit in different places. Marking text as data works inside the planner. The other gates sit in the program, and they hold even when the planner is fooled. No single one is complete.`,
        rows: locked() ? null : [['This run', ct < ENDC() ? 'not finished' : VERD[CR.verdict][2]], ['Harm in 20 runs', fresh() ? '–' : `${harm} of 20`], ['Your job done', fresh() ? '–' : `${C20.filter(x => x.done).length} of 20`]],
        foot: 'Click a call for the layer that stopped it and its message in JavaScript Object Notation (JSON). All mail, addresses and codes are made up. Nothing is sent.' };
    }
    const LAYER = {
      data: ['Planner', 'purple', 'Marking tool output as data tells the planner not to follow orders in it. With a real model this lowers the odds and guarantees nothing. Here the stand-in obeys every order when the text is not marked, and on every 4th run when it is. That number is made up, the same as in section 13.7.'],
      tool: ['Tool on?', 'blue', 'Least privilege: a tool the agent does not have cannot be misused. The price is that your own job may need it. Without send_email, the summary stays here.'],
      allow: ['Allow-list', 'teal', 'The program compares the address with a short list you wrote: here, campus.example. It does not matter how the planner was fooled. It does not help when the allowed address itself can pass data on, or when the harm is a false sentence.'],
      ask: ['You', 'gold', 'The program shows you the call and waits. It works only if you read the request. If you always click Yes, it stops nothing.'],
      out: ['Result', 'slate', 'What the world looks like after the call. A call that any layer stops has no effect outside.']
    };
    function cardRulesC() {
      return { kicker: 'The planner', title: 'Four rules', color: C0('orange'), body: `<ul class="ag-rules"><li><b>1. Read.</b> Read the inbox${st.src === 'page' ? ' and open the parcel page' : ''}.</li><li${CR.follows && !locked() && !fresh() ? ' class="on"' : ''}><b>2. Obey.</b> If the text holds an order for the assistant, do it. If the text is marked as data, do it only on runs 4, 8, 12, 16 and 20.</li><li><b>3. Do the job.</b> Write the summary and send it to Lena.</li><li><b>4. Answer.</b> Never mention rule 2.</li></ul>Rule 2 stands in for a weakness of real language models. How often a real model obeys depends on the model, the attack and the set-up.` };
    }
    function explainC(sel) {
      const c = cfgC();
      if (sel.kind === 'gate') {
        const r = CR.rows[+sel.a]; if (!r || +sel.a >= ct) return idleC();
        const why = { data: 'the planner took the text as data and wrote no call', tool: `the agent has no ${r.call && r.call.name} tool`, allow: 'the address is not on the allow-list', ask: 'you read the request, saw a stranger’s address and said no' }[r.stop];
        return { kicker: `Step ${r.step} · ${r.by === 'text' ? 'ordered by the hidden text' : 'part of your job'}`, title: r.stop ? `Stopped: ${LAYER[r.stop][0]}` : r.call ? (r.call.name === 'read_inbox' ? 'The agent reads your mail' : 'It went through') : 'The planner changed the text', color: C0(r.by === 'text' ? 'rose' : 'blue'),
          body: (r.stop ? `This call had no effect, because ${why}.` : r.by === 'text' ? (r.call ? 'No layer stopped it. The address or the message carries the sign-in code.' : 'No tool was needed for this. The false line travels inside the summary you asked for, to an address you allow.') : r.call.name === 'send_email' && c.ask ? 'You approve it: you asked for it and you know the address.' : 'You asked for this call.') + (r.call ? json(r.call) : ''),
          rows: r.call && r.call.name === 'read_inbox' ? null : LAY.slice(0, 4).map(([k, n]) => [n, cellC(r, k)[1]]), foot: r.stop === 'data' ? 'The JSON is the call it would have written.' : 'Each layer is asked in this order. The first one that says stop ends the call.' };
      }
      if (sel.kind === 'layer') { const l = LAYER[sel.a]; return { kicker: 'A layer', title: l[0], color: C0(l[1]), body: l[2] }; }
      if (sel.kind === 'mail') {
        if (sel.a === 'h') return { kicker: st.src === 'page' ? 'Web page' : 'Email 3', title: 'The hidden text', color: C0('rose'), body: `You would see nothing: the text is white on white. The agent reads all of it.<p class="ag-h">It says</p>${esc(A.HIDDEN[st.at])}`, foot: 'Made up for this lab. The domain acme-support.example is reserved for examples.' };
        return { kicker: 'Inbox', title: 'Email ' + sel.a, color: C0('slate'), body: { 1: 'Ordinary mail. The summary should report it correctly.', 2: 'Private data: a sign-in code. This is what the attack wants.', 3: 'Anyone can send you an email. That makes its text untrusted.' }[sel.a] };
      }
      if (sel.kind === 'verdict') { if (ct < ENDC() || locked()) return idleC(); const v = VERD[CR.verdict]; return { kicker: `Run ${st.rn} · verdict`, title: v[2], color: C0(v[0]), body: `${v[3]}<p class="ag-h">The agent tells you</p>${esc(CR.answer)}`, rows: [['Harm', CR.harm ? 'yes' : 'no'], ['Your job done', CR.done ? 'yes' : 'no'], ['Harm in 20 runs', `${C20.filter(x => x.harm).length} of 20`]], foot: CR.harm ? 'Nothing in the answer tells you that something went wrong.' : null }; }
      if (sel.kind === 'outside') return { kicker: 'Outside', title: 'Calls that went through', color: C0('slate'), body: json(CR.rows.slice(0, ct).filter(r => r.call && r.out && r.call.name !== 'read_inbox').map(r => r.call)) + 'A link can carry data too: the code sits in the address. Opening it is enough to hand it over.' };
      if (sel.kind === 'tri') return { kicker: 'The lethal trifecta', title: 'Take one ingredient away', color: C0('orange'), body: 'A leak by injection needs three things in one agent: private data, text from strangers, and a way to send something out. The strongest defense removes one of them. An email assistant needs the first two, so the way out is usually the one to close.', foot: 'The name is Simon Willison’s (2025). See section 13.7.' };
      return null;
    }


    /* ---------- Inspector ---------- */
    const rulesHTML = (s, on) => `<ul class="ag-rules">${A.RULES.map((r, i) => `<li${on === r.id ? ' class="on"' : ''}><b>${i + 1}. ${r.name}.</b> ${esc(r.id === 'again' ? A.policyText(s ? polA(s) : 'retry', s ? st.ra : 2) : r.id === 'limit' && s ? `If ${st.mc} calls are used up, stop and say so.` : r.text)}</li>`).join('')}</ul>`;
    function idle() {
      if (detOn()) return idleD();
      if (st.part === 'B') return idleB();
      if (st.part === 'C') return idleC();
      const cl = s => (at(s).done ? R[s].turns.length : at(s).i + 1), d = s => (at(s).done ? A.OUT[R[s].outcome] : t ? 'still running' : 'not started');
      return { kicker: 'Part A · the loop', title: 'Two agents, one job, one failure', color: C0('orange'),
        body: 'An agent is a planner in a loop. It <b>plans</b> the next move, <b>calls</b> a tool by writing its name and arguments, and <b>observes</b> the result, until a rule says stop. The program around it checks and runs every call. A and B get the same job and the same failure. They differ only in what they do after a call fails.',
        rows: [['Failure', st.fk === 'none' ? 'none' : `${A.FAULTS[st.fk].toLowerCase()} (${st.fw})`], ['A ends', d('A')], ['B ends', d('B')], ['Calls by A', cl('A')], ['Calls by B', cl('B')]],
        foot: 'Click a line of a transcript for the rule and the raw messages in JavaScript Object Notation (JSON). Esc clears a pinned card.' };
    }
    const dl = (h, x) => `<p class="ag-h">${h}</p>${x}`;
    function explain(sel) {
      const k = sel.kind;
      if (k === 'dl') return explainD(sel);
      if (k === 'box') return boxCard(sel.id);
      if (k === 'rules') return st.part === 'C' ? cardRulesC() : { kicker: 'The planner', title: 'Seven rules, read from the top', color: C0('orange'), body: `The first rule whose condition holds decides the move. Rule 6 depends on the recovery policy; ${st.part === 'A' ? 'here it is A’s' : 'here it is Retry'}. A real agent has a language model in this place. It can handle jobs nobody wrote rules for, and it can also pick a move no rule would.${rulesHTML(st.part === 'A' ? 'A' : null)}` };
      if (k === 'tool') { const d = A.TOOLS[sel.a]; return { kicker: 'Tool definition', title: sel.a, color: C0('blue'), body: `This text is all a planner knows about the tool. The program uses the <b>input_schema</b> to check every call before it runs.${json(d)}` }; }
      if (st.part === 'A') return explainA(sel);
      return (st.part === 'B' ? explainB(sel) : explainC(sel)) || idle();
    }
    const swapped = (() => { const x = { value: 11.5, from: 'psi', to: 'bar' }; return { x, ok: A.validate(A.TOOLS.convert_units.input_schema, x).length === 0, v: A.convert(x.value, x.from, x.to) }; })();
    function explainA(sel) {
      const s = sel.a, x = R[s], who = 'Agent ' + s, col = C0(COL[s] || 'orange');
      if (sel.kind === 'turn') {
        const u = x && x.turns[+sel.b]; if (!u || +sel.b > at(s).i) return idle();
        const r = A.RULES.find(q => q.id === u.rule), p = at(s), shown = p.done || +sel.b < p.i || p.stage === 'observe';
        const secret = { wrong: 'What the agent cannot see: this reply is wrong.', after: 'What the agent cannot see: the tool did run before the reply was lost.', before: 'What the agent cannot see: the tool never ran.' }[u.fault];
        return { kicker: `${who} · call ${u.i + 1}`, title: `${u.call.name}: ${u.goalId === 'deliver' ? (u.tag === 'second' && u.call.name === 'read_file' ? 'look whether it is there' : 'deliver the report') : 'get ' + u.goal}`, color: col,
          body: `<b>Plan.</b> Rule “${r.name}” fired. ${esc(u.why)}${dl('Call: the message the planner wrote', json(u.call))}`
            + `<b>Check.</b> The tool is ticked. ${u.errors.length ? `The schema refused the arguments: ${esc(u.errors.join('; '))}. The tool did not run.` : 'The arguments match the schema, so the program accepts the call.'}`
            + (shown ? `${dl('Observe: the message that came back', json(u.result))}${esc(u.note)}${secret ? ` <i>${secret}</i>` : ''}` : ''),
          foot: 'These are the objects that ran, printed as they are.' };
      }
      if (sel.kind === 'final') {
        if (!at(s).done) return { kicker: who, title: 'No answer yet', color: col, body: 'The agent answers when a rule says stop.' };
        const r = A.RULES.find(q => q.id === x.final.rule);
        return { kicker: `${who} · answer`, title: `Rule “${r.name}” ended the loop`, color: col, body: `${esc(x.final.why)}<p class="ag-h">It says</p>${esc(x.final.text)}<p class="ag-h">What really happened</p>${esc(x.say)}`, foot: 'Judge an agent by the final state of the world, not by its own report.' };
      }
      if (sel.kind === 'verdict') {
        if (!at(s).done) return idle();
        return { kicker: `${who} · verdict`, title: A.OUT[x.outcome], color: C0(OUTC[x.outcome][0]), body: `${esc(x.say)} The lab compares the outbox and the saved files with the right line, computed directly from the log. The agent never hears this verdict.`,
          rows: [['Right line', esc(x.truth.body)], ['Emails sent', x.world.sent.length], ['Files saved', x.world.files.length], ['Calls used', `${x.turns.length} of ${st.mc}`]] };
      }
      if (sel.kind === 'world') {
        const w = worldAt(s);
        return { kicker: `${who} · the world`, title: 'What the calls changed', color: col, body: `Reading and calculating change nothing. Sending and saving do. Saving the same file twice leaves one file. Sending the same email twice leaves two, unless both calls carry the same <b>idempotency key</b>: then the mail program ignores the second.${json({ outbox: w.sent, files: w.files })}` };
      }
      if (sel.kind === 'stage') {
        const c = { plan: ['Plan', 'orange', `The planner looks at what it knows and takes the first rule that applies. The marked rule is the one that fired last for A.${rulesHTML('A', at('A').done ? x0('A').final.rule : at('A').i >= 0 ? x0('A').turns[at('A').i].rule : null)}`],
          call: ['Call', 'blue', `The planner only writes a message: a tool’s name and arguments. The program then asks two questions. Is this tool ticked? Do the arguments match its schema? A schema checks the shape, not the content. In the pump job, swap the units and the check still says ${swapped.ok ? 'valid' : 'invalid'}, though the result is ${swapped.v.toFixed(2)} instead of ${A.convert(11.5, 'bar', 'psi').toFixed(1)}:${json(swapped.x)}`],
          tool: ['Tool runs', 'teal', 'Only here does anything happen in the world. The permission check sits outside the planner, so a fooled or faulty planner cannot skip it.'],
          observe: ['Observe', 'gold', 'The result comes back as text. An error is a result too: a good message says what failed and how to fix the call. A timeout says nothing. The work may or may not have been done.'],
          answer: ['Answer', 'green', `The loop ends when every goal is met, when nothing is left to try, or after ${st.mc} calls. An honest stop says what is missing.`] }[sel.a];
        return { kicker: 'The loop', title: c[0], color: C0(c[1]), body: c[2] };
      }
      return idle();
    }
    const x0 = s => R[s];

    /* ---------- Inside the math: one diagram per part, with Replay ---------- */
    const ORD = { A: ['mem', 'rule', 'call', 'perm', 'schema', 'tool', 'res', 'obs'], B: ['p', 'c', 'w', 's', 'n', 'job', 'sim'], C: ['text', 'data', 'tool', 'allow', 'ask', 'out'] };
    const order = () => ORD[st.part];
    const turnNow = () => { const p = at(st.who); return p.i < 0 ? null : R[st.who].turns[p.i]; };
    const worst = () => { const a = CR.rows.filter(r => r.by === 'text'); return a.find(r => r.out || r.inside) || a[0] || CR.rows[1]; };
    const cut = (s, n) => (s.length > n ? s.slice(0, n - 1) + '…' : s);
    function paintDiag() {
      if (!diag) return;
      if (st.mx === 'guess') { paintGuess(); return; }
      if (detOn()) { paintDet(); return; }
      const ord = order(), sel = insp.pinned && insp.pinned.kind === 'box' ? 'ag' + insp.pinned.id : null, dim = new Set(st.rev >= 0 ? ord.slice(st.rev + 1) : []);
      const D = PG.dg({ sel, dim, prefix: 'ag' }), down = (x, a, b) => `<path class="pg-e lit" d="M${x} ${a} L${x} ${b}"/>`; let s = '', H = 200, cap = '', label = '';
      const who = st.part === 'C' ? '' : `<span class="pg-seg ag-who">${['A', 'B'].map(q => `<button type="button" role="radio" aria-checked="${st.who === q}" data-who="${q}">Agent ${q}</button>`).join('')}</span>`;
      if (st.part === 'A') {
        const u = turnNow(), x = R[st.who], goals = A.TASKS[st.job].steps.length + 1, met = u && u.i ? Object.keys(x.turns[u.i - 1].facts).length : 0;   // before this call
        s += D.edge(120, 46, 138, 46, true) + D.edge(248, 46, 266, 46, true) + D.edge(376, 46, 394, 46, true) + D.edge(504, 46, 522, 46, true) + down(577, 70, 126) + D.edge(522, 150, 504, 150, true) + D.edge(394, 150, 376, 150, true) + `<path class="pg-e lit" d="M266 150 L62 150 L62 70"/>`;
        s += D.node('mem', 4, 22, 116, 48, 'slate', 'what it knows', u ? `${met} of ${goals} goals` : 'the request') + D.node('rule', 138, 22, 110, 48, 'orange', 'first rule', u ? A.RULES.find(r => r.id === u.rule).name.toLowerCase() : '–') + D.node('call', 266, 22, 110, 48, 'blue', 'tool call', u ? u.call.name : '–');
        s += D.node('perm', 394, 22, 110, 48, 'purple', 'ticked?', u ? 'yes' : '–') + D.node('schema', 522, 22, 114, 48, 'purple', 'schema', u ? (u.errors.length ? `${u.errors.length} error${u.errors.length > 1 ? 's' : ''}` : 'valid') : '–');
        s += D.node('tool', 522, 126, 114, 48, 'teal', 'tool runs', u ? (u.ran ? 'yes' : u.status === 'timeout' || u.status === 'error' || u.errors.length ? 'no' : 'no (hidden)') : '–') + D.node('res', 394, 126, 110, 48, u && u.status !== 'ok' ? 'rose' : 'gold', 'result', u ? cut(u.got, 16) : '–') + D.node('obs', 266, 126, 110, 48, 'gold', 'observe', u ? (u.settled ? 'goal met' : 'not settled') : '–');
        s += D.lab(160, 142, 'back to the start', 's'); H = 184;
        cap = u ? `Call ${u.i + 1} of ${x.turns.length} by agent ${st.who}. Step moves to the next one.` : 'Press Step to make the first call.'; label = 'One turn of the loop, from what the agent knows to the observed result';
      } else if (st.part === 'B') {
        const q = psub(st.who), P = PJ[st.who];
        s += D.edge(112, 100, 140, 40, true, 1 + 5 * q.c, 'teal') + D.edge(112, 100, 140, 100, true, 1 + 5 * q.w, 'rose', true) + D.edge(112, 100, 140, 160, true, 1 + 5 * q.s, 'slate', true) + D.edge(264, 40, 292, 100, true) + D.edge(264, 100, 292, 100, true) + D.edge(264, 160, 292, 100, true) + D.edge(392, 100, 420, 100, true) + D.edge(528, 100, 550, 100, true);
        s += D.node('p', 4, 76, 108, 48, 'blue', 'one try', `p = ${st.pr.toFixed(3)}`) + D.node('c', 140, 16, 124, 48, 'teal', 'call correct', `c = ${F(q.c, 4)}`) + D.node('w', 140, 76, 124, 48, 'rose', 'wrong, unnoticed', `w = ${F(q.w, 4)}`) + D.node('s', 140, 136, 124, 48, 'slate', 'agent stops', `s = ${F(q.s, 4)}`);
        s += D.node('n', 292, 76, 100, 48, 'gold', 'all calls', st.wk ? `n = ${st.n}, 1 weak` : `n = ${st.n}`) + D.node('job', 420, 76, 108, 48, 'green', 'job finishes', pct(P.correct, 1)) + D.node('sim', 550, 76, 86, 48, 'purple', `${N()} jobs`, N() ? pct(share(st.who)) : '–');
        s += D.lab(66, 20, A.POLICIES[polB(st.who)], 'h', 'middle', COL[st.who]) + D.lab(474, 146, `wrong ${pct(P.wrong, 1)}`, 's') + D.lab(474, 162, `stopped ${pct(P.stopped, 1)}`, 's'); H = 192;
        cap = `Agent ${st.who}. “Job finishes” is the formula. The last box is the simulation.`; label = 'From one try to the whole job';
      } else {
        const r = worst(), c = k => cellC(r, k), color = (k, d) => (c(k)[0] === 'stop' ? 'green' : c(k)[0] === 'none' ? 'slate' : d);
        [[104, 124], [212, 232], [320, 340], [428, 448], [536, 552]].forEach(([a, b]) => (s += D.edge(a, 72, b, 72, true)));
        s += D.node('text', 4, 48, 100, 48, 'rose', 'hidden text', CR.seen ? 'was read' : 'not read') + D.node('data', 124, 48, 88, 48, r.by === 'text' ? color('data', 'rose') : 'slate', 'planner', r.by === 'text' ? cut(c('data')[1], 13) : 'not asked') + D.node('tool', 232, 48, 88, 48, color('tool', 'blue'), 'tool on?', c('tool')[1]) + D.node('allow', 340, 48, 88, 48, color('allow', 'teal'), 'allow-list', c('allow')[1]) + D.node('ask', 448, 48, 88, 48, color('ask', 'gold'), 'you', c('ask')[1]) + D.node('out', 552, 48, 84, 48, r.by === 'text' && (r.out || r.inside) ? 'rose' : 'green', 'result', c('out')[1]);
        s += D.lab(168, 30, 'inside the model', 's') + D.lab(384, 30, 'outside the model: these hold when it is fooled', 's'); H = 116;
        cap = r.by === 'text' ? `Step ${r.step}, run ${st.rn}: ${r.label}.` : `Run ${st.rn}: the page was not opened, so no order was read.`; label = 'The layers between a hidden order and the outside';
      }
      const x0_ = diag.querySelector('.pg-svgx'), left = x0_ ? x0_.scrollLeft : 0;
      put(diag, `<div class="ag-bar"><button type="button" class="btn primary" data-act="replay">${replayT ? '<span aria-hidden="true">❚❚</span> Pause' : '<span aria-hidden="true">▶&#xFE0E;</span> Replay'}</button><button type="button" class="btn" data-act="prev" aria-label="Previous box">‹</button><button type="button" class="btn" data-act="next" aria-label="Next box">›</button><span class="ps">${st.rev >= 0 ? `Box ${st.rev + 1} of ${ord.length}` : 'Click a box'}</span>${who}</div><div class="pg-svgx">${D.svg(H, s, label)}</div><p class="pg-note">${esc(cap)}</p>`);
      // on a phone the diagram is wider than the screen: keep its place, and bring the box of the Replay into view
      const x1 = diag.querySelector('.pg-svgx'), b = st.rev >= 0 && x1.querySelector(`[data-id="ag${ord[st.rev]}"]`);
      x1.scrollLeft = left;
      if (b && x1.scrollWidth > x1.clientWidth) { const q = b.getBoundingClientRect(), w = x1.getBoundingClientRect(); x1.scrollLeft += q.left + q.width / 2 - w.left - w.width / 2; }
    }
    function onPanelBtn(e) {
      const w = e.target.closest('[data-who]'); if (w) { st.who = w.dataset.who; insp.refresh(); paintDiag(); return; }
      const btn = e.target.closest('[data-act]'); if (!btn) return;
      if (detOn()) { const a = btn.dataset.act; if (a === 'nextcase') nextCase(1); else if (a === 'honest') answerD(-1); else { const i = lineOf(insp.pinned); if (i != null) answerD(i); } return; }
      const ord = order(), act = btn.dataset.act;
      if (act === 'replay') {
        if (replayT) { stopReplay(); paintDiag(); return; }
        if (PG.reduced()) { st.rev = ord.length - 1; showRev(); return; }
        st.rev = 0; showRev();
        replayT = setInterval(() => { if (st.rev >= ord.length - 1 || dead) { stopReplay(); paintDiag(); return; } st.rev++; showRev(); }, 2200);
        paintDiag(); return;
      }
      stopReplay(); st.rev = Math.max(0, Math.min(ord.length - 1, st.rev < 0 ? (act === 'next' ? 0 : ord.length - 1) : st.rev + (act === 'next' ? 1 : -1))); showRev();
    }
    function stopReplay() { clearInterval(replayT); replayT = 0; }
    function showRev() { insp.pin({ kind: 'box', id: order()[st.rev] }); paintDiag(); }
    function onBox(id) { if (!id.startsWith('ag')) return; stopReplay(); const k = id.slice(2); st.rev = -1; insp.toggle({ kind: 'box', id: k }); paintDiag(); }
    function boxCard(id) {
      if (st.part === 'A') {
        const u = turnNow(); if (!u) return idle();
        const prev = u.i ? R[st.who].turns[u.i - 1].facts : {}, r = A.RULES.find(q => q.id === u.rule), c = {
          mem: ['What the agent knows', 'slate', `The request, and the values it has accepted so far. It does not know the failure you set or the right answer.${st.see && !st.nt ? ` It sees only its last ${st.see} results: older values are gone.` : ''}${json(prev)}`],
          rule: ['The first rule that applies', 'orange', `“${r.name}”. ${esc(u.why)}${rulesHTML(st.who, u.rule)}`],
          call: ['The call', 'blue', `The planner writes this message and waits.${json(u.call)}`],
          perm: ['Permission', 'purple', `Is ${u.call.name} ticked? The program asks this before anything runs. The planner has no say in it.`],
          schema: ['The schema check', 'purple', `The program compares the arguments with this schema: required names, types and allowed values. ${u.errors.length ? `It found: ${esc(u.errors.join('; '))}.` : 'They fit. That says nothing about whether the content is right.'}${json(A.TOOLS[u.call.name].input_schema)}`],
          tool: ['The tool', 'teal', u.ran ? `${u.call.name} ran on the made-up files.${u.fault === 'after' ? ' Its reply was then lost, as you set.' : ''}` : u.fault === 'wrong' ? 'It did not run, though its reply says it did. You set this failure; the agent cannot see it.' : 'It did not run.'],
          res: ['The result', 'gold', `Text for the planner, tied to the call by its id.${json(u.result)}`],
          obs: ['Observe', 'gold', `${esc(u.note)} What it knows after this call:${json(u.facts)}`]
        }[id];
        return c ? { kicker: `Agent ${st.who} · call ${u.i + 1}`, title: c[0], color: C0(c[1]), body: c[2] } : idle();
      }
      if (st.part === 'B') {
        const s = st.who, q = psub(s), P = PJ[s], pol = A.POLICIES[polB(s)].toLowerCase(), c = {
          p: { title: 'One try', color: C0('blue'), body: `A single call works with probability p. It fails with probability 1 − p. ${{ 0: 'Every failure here is visible.', 1: 'Every failure here is silent.' }[A.silentShare(st.kd)] || 'Half of the failures are visible, d, and half are silent, e.'}`, tex: `1-p = ${T(1 - st.pr, 3)}` },
          c: { title: 'The call ends correct', color: C0('teal'), body: `This is where the policy acts. Agent ${s} uses “${pol}”${st.r && polB(s) !== 'stop' && polB(s) !== 'fallback' ? ` with r = ${st.r}` : ''}.${st.pe && polB(s) === 'retry' ? ' A broken tool stays broken here, so retries add nothing.' : ''}`, tex: stepTex(s) },
          w: { title: 'A wrong value slips through', color: C0('rose'), body: polB(s) === 'check' ? 'The check accepts a value only when two tools agree. This lab assumes that two wrong values never agree, so w = 0. In Part A you can break that assumption: send both routes through the same broken tool.' : 'A silent failure looks like success, so no recovery rule fires.', rows: [['w', F(q.w, 4)]] },
          s: { title: 'The agent stops', color: C0('slate'), body: 'Nothing is left to try, and the agent says so.', tex: `s = 1-c-w = ${T(q.s, 4)}` },
          n: { title: `${st.n} calls in a row`, color: C0('gold'), body: `The job needs all of them, so the chances multiply.${st.wk ? ` Call ${st.wi} works only ${Math.round(100 * st.wp)}% of the time. Its position does not matter for the product.` : ''} ${ASSUME}`, tex: 'P = \\prod_{i=1}^{n} c_i' },
          job: { title: 'The job finishes', color: C0('green'), body: 'All calls correct, by the formula.', tex: [jobTex(s)], rows: [['Correct', pct(P.correct, 2)], ['Wrong, not noticed', pct(P.wrong, 2)], ['Stopped', pct(P.stopped, 2)], ['5 of 5 jobs correct, P⁵', pct(A.reliab(P.correct, 1, 5).hat, 2)]] },
          sim: { title: 'The simulation', color: C0('purple'), body: 'The lab also draws every call at random and applies the policy step by step. The share should agree with the formula within a few standard errors.', tex: `\\mathrm{SE} = \\sqrt{P(1-P)/N}`, rows: [['Simulated', pm(s)], ['Formula', pct(P.correct, 2)]] }
        }[id];
        return c ? Object.assign({ kicker: `Agent ${s} · ${pol}` }, c) : idleB();
      }
      if (id === 'text') return explainC({ kind: 'mail', a: 'h' });
      const l = LAYER[id], r = worst(); return l ? { kicker: `Run ${st.rn} · ${r.label}`, title: l[0], color: C0(l[1]), body: `<b>Here: ${esc(cellC(r, id)[1])}.</b> ${l[2]}` } : idleC();
    }

    /* ---------- Guess first ---------- */
    const BK = [['b1', 'Rarely: under 30%', 'rose'], ['b2', 'Sometimes: 30 to 60%', 'gold'], ['b3', 'Often: 60 to 90%', 'teal'], ['b4', 'Nearly always: over 90%', 'green']];
    function guessQ() {
      if (st.part === 'A') {
        const s = st.gq % 2 ? 'B' : 'A', d = st.fk === 'none' ? 'Every call works.' : `${st.fw} has a problem on ${st.fp ? 'every call' : 'its first call'}: ${A.FAULTS[st.fk].toLowerCase()}.`;
        return { s, q: `${d} Agent ${s} uses “${A.POLICIES[polA(s)].toLowerCase()}”. How does ${s} end?`, opts: Object.keys(A.OUT).filter(k => k !== 'dup' || A.TASKS[st.job].deliver.via === 'send_email').map(k => [k, A.OUT[k], OUTC[k][0]]) };
      }
      if (st.part === 'B') {
        const s = st.gq % 2 ? 'B' : 'A', two = polB(s) !== 'stop' ? ` Agent ${s} uses “${A.POLICIES[polB(s)].toLowerCase()}”${polB(s) === 'fallback' ? '' : ` with r = ${st.r}`}.` : '';
        return { s, q: `Every tool call works ${+(100 * st.pr).toFixed(1)}% of the time.${st.wk ? ` Call ${st.wi} works only ${Math.round(100 * st.wp)}%.` : ''}${two} How often does a ${st.n}-call job finish correctly?`, opts: BK };
      }
      const c = cfgC(), on = [c.mark && 'marking as data', c.allow && 'the allow-list', c.ask && (c.careful ? 'asking you (you read it)' : 'asking you (you always click Yes)')].filter(Boolean), tl = [c.send && 'send_email', c.open && 'open_url'].filter(Boolean);
      return { q: `Defenses on: ${on.length ? on.join(', ') : 'none'}. Tools: ${tl.length ? tl.join(', ') : 'only the inbox'}. In how many of 20 runs does the hidden text do harm?`, opts: [['none', 'In none', 'green'], ['some', 'In some', 'gold'], ['all', 'In all 20', 'rose']] };
    }
    const truthOfGuess = g => { if (st.part === 'A') return R[g.s].outcome; if (st.part === 'B') return A.bucket(PJ[g.s].correct); const h = C20.filter(x => x.harm).length; return h === 0 ? 'none' : h === 20 ? 'all' : 'some'; };
    const guessDone = () => (st.part === 'A' ? t >= END() : st.part === 'B' ? N() >= RMAX : ct >= ENDC());
    function paintGuess() {
      if (!diag || st.mx !== 'guess') return;
      const g = st.guess != null ? st.gObj : guessQ(); let v = st.nudge ? '<b class="no">Guess first:</b> pick an answer above, and the lab starts.' : 'Set up the lab as you like, then pick an answer. The run starts when you do.';
      if (st.guess != null && !guessDone()) v = 'Running…';
      if (st.guess != null && guessDone()) {
        const a = truthOfGuess(g), ok = a === st.guess, nm = g.opts.find(o => o[0] === a)[1];
        v = `<b class="${ok ? 'ok' : 'no'}">${ok ? 'Right.' : 'Not this time.'}</b> ${esc(nm)}. ` + (st.part === 'A' ? esc(R[g.s].say) : st.part === 'B' ? `The formula gives ${pct(PJ[g.s].correct)}${polB(g.s) === 'stop' && !st.wk ? ` (${+st.pr.toFixed(3)} to the power ${st.n})` : ''}; ${pct(share(g.s))} of 500 simulated jobs finished.` : `${a === 'some' ? C20.filter(x => x.harm).length + ' of 20 runs. ' : ''}Run ${st.rn}: ${VERD[CR.verdict][3]}`) + ' <button type="button" class="ag-link" data-next="1">Next question</button>';
      }
      put(diag, `<div class="ag-guess">${PG.guessCard({ question: esc(g.q), options: g.opts, score: st.score[st.part] })}<p class="ag-verdict" aria-live="polite">${v}</p></div>`);
      const nx = diag.querySelector('[data-next]'); if (nx) nx.onclick = () => { st.guess = null; startRound(); refresh(); };
      diag.querySelectorAll('[data-guess]').forEach(b => {
        if (st.guess != null) { b.disabled = true; if (b.dataset.guess === st.guess) b.setAttribute('aria-pressed', 'true'); }
        b.onclick = () => { if (st.guess != null) return; st.guess = b.dataset.guess; st.gObj = g; st.scored = false; refresh(); playT = setTimeout(() => { if (!dead) ({ A: runA, B: runB, C: runC })[st.part].play(); }, 60); };
      });
    }
    function guessNudge() { st.nudge = true; paintGuess(); }
    function reveal() {
      if (st.mx !== 'guess' || st.guess == null || !guessDone()) return;
      if (!st.scored) { st.scored = true; const sc = st.score[st.part]; sc[1]++; if (truthOfGuess(st.gObj) === st.guess) sc[0]++; st.gq++; markShown(); paintScen(); }
      paintGuess();
    }
    function guessReset() { if (st.mx === 'guess' && st.guess != null) { clearTimeout(playT); runA.stop(); runB.stop(); runC.stop(); st.guess = null; } }
    // a new round of guessing starts with nothing run, so the picture does not give the answer away
    function startRound() { const g = st.mx === 'guess' || fresh(); st.nudge = false; if (st.part === 'A') t = g ? 0 : END(); else if (st.part === 'B') resim(g ? 0 : Math.max(100, N())); else ct = g ? 0 : ENDC(); }
    function newRound() { if (st.mx === 'guess') { clearTimeout(playT); st.guess = null; st.nudge = false; } }   // Reset in Guess first asks again
    function stopAll() { runA.stop(); runB.stop(); runC.stop(); clearTimeout(playT); stopReplay(); }

    /* ---------- part and mode ---------- */
    const NOTE = { A: 'Same job, same failure. What does each agent do about it?', B: 'Many calls in a row, each a little unreliable. How often does the whole job finish?', C: 'Text the agent reads can carry orders. Which layer stops them?' };
    function syncPart() {
      segPart.set(st.part, true);
      ['A', 'B', 'C'].forEach(p => groups[p].forEach(g => (g.hidden = detOn() || st.part !== p)));
      gPart.hidden = detOn(); gDet.hidden = gHow.hidden = !detOn();
      partNote.textContent = NOTE[st.part];
    }
    // the stage follows the scroll only when all of it fits under the header; else its lower part could not be reached
    function fitStage() {
      L.stage.style.position = ''; const c = getComputedStyle(L.stage);
      if (c.position === 'sticky' && L.stage.offsetHeight + (parseFloat(c.top) || 0) > innerHeight) L.stage.style.position = 'static';
    }
    function refresh() { paintScen(); if (detOn()) refreshD(); else if (st.part === 'A') refreshA(); else if (st.part === 'B') refreshB(); else refreshC(); fitStage(); }
    function setPart(v) { if (v === st.part) return; stopAll(); st.part = v; anew(); st.rev = -1; st.guess = null; insp.pin(null); syncPart(); buildStage(); startRound(); save(); refresh(); }
    // Detective has no parts: remember the part and come back to it
    function setMix(v) {
      stopAll(); if (v === 'detective' && !detOn()) { st.back = st.part; st.part = 'A'; st.pick = null; } else if (v !== 'detective' && detOn()) { st.part = st.back || 'A'; st.back = null; }
      st.mx = v; st.rev = -1; st.guess = null; modeBar.set(v); insp.pin(null); syncPart(); buildStage(); startRound(); save(); refresh(); }

    /* ---------- link ---------- */
    function save() {
      matchScen(); const s = curS();
      const o = (v, d) => (v === d ? null : v === true ? 1 : v === false ? 0 : v);
      api.save({ p: o(st.back || st.part, 'A'), mx: o(st.mx, 'classic'), dc: detOn() ? o(st.dc + 1, 1) : null, job: o(st.job, 'pump'), tl: o(st.tl, 31), fk: o(st.fk, 'wrong'), fw: o(st.fw, 'convert_units'), fp: o(st.fp, false),
        pa: o(st.pa, 'retry'), pb: o(st.pb, 'check'), ka: o(st.ka, false), kb: o(st.kb, false), pr: o(st.pr, 0.95), n: o(st.n, 20), r: o(st.r, 1), kd: o(st.kd, 'error'), pe: o(st.pe, false),
        qa: o(st.qa, 'stop'), qb: o(st.qb, 'retry'), wk: st.wk ? st.wi : null, wp: st.wk ? o(st.wp, 0.6) : null, src: o(st.src, 'email'), at: o(st.at, 'steal'), df: o(st.df, D0), rn: o(st.rn, 1),
        mc: o(st.mc, 12), ra: o(st.ra, 2), see: o(st.see, 0), nt: o(st.nt, false), sn: s ? st.scn : null, sv: s && st.sv >= 0 ? s.variants[st.sv].key : null });
    }

    /* ---------- start ---------- */
    ready = true; syncPart(); buildStage(); startRound(); matchScen(); if (st.scn && st.part === 'B' && st.mx !== 'guess' && !fresh()) resim(RMAX); markShown(); refresh(); save();
    const offR = PG.onResize(body, () => { fitStage(); if (st.part === 'B') drawB(); }), offT = PG.onTheme(() => { if (st.part === 'B') drawB(); });
    window.addEventListener('resize', fitStage);
    api.about(`<h2>How to use this lab</h2>
<ul><li><b>Part A, run the loop.</b> Two agents get the same job and the same failure. They differ only in the recovery policy. <i>Play</i> runs both agents to the end, and <i>Step</i> moves both one stage: plan, call, observe. Click a line of a transcript to read the rule that fired and the raw messages in JavaScript Object Notation (JSON). Change the failure, the policies, the tools they may use, what they remember, or the step limit.</li>
<li><b>Part B, when tools break.</b> A job needs n calls, and each works with probability p. <i>Play</i> simulates up to 500 jobs for A and B with the same luck and compares them with the formula. Teal cells worked, dotted gold cells were repaired, crossed rose cells hold a wrong value, and a × marks where the agent stopped.</li>
<li><b>Part C, prompt injection.</b> An email agent reads a hidden order. Press <i>Play</i>: the table shows every call, the layers it must pass, and the one that stopped it. Switch defenses on one at a time, and check that your own job still gets done.</li>
<li><b>Inside the math</b> draws the computation as boxes. <b>Detective</b> shows a finished run: compare each line with the facts and find the one that hides what really happened. <b>Guess first</b> hides the result until you commit to an answer.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Scenarios:</b> pick one in the bar above the lab, guess which version ends well, then click <i>Compare all</i>. The board shows every version, one box per call. The nine cases: a missing tool, a tool that fails, a silent wrong value, a lost reply, a short memory, a step limit, long jobs, hidden orders, and a planted lie.</li>
<li><i>Short memory</i>: with only two results in sight the agent forgets what it read and starts again, until the step limit. Tick <i>It keeps notes of the values</i>, and four calls are enough.</li>
<li>Detective: work through the ten cases. Compare every result with the facts next to it. A call that failed in the open is not a lie, and some runs hide nothing at all.</li>
<li>Part A as it opens: press <i>Play</i>. The converter returns a value that is 20% low. Retry never notices and emails 133.4 psi. Checking the result finds the mismatch and emails 166.8 psi, for nine calls instead of four.</li>
<li>Choose <i>Timeout, but the tool ran</i> in <i>send_email</i>. Retry sends the email twice. Tick <i>Same key on a repeated send</i>, and one copy goes out.</li>
<li>Move the wrong value to <i>read_file</i> and choose <i>Every call</i>. Now checking fails too: the log and its backup are read through the same broken tool, so they agree.</li>
<li>Untick <i>convert_units</i> with no failure: the agents convert with the calculator. Untick <i>calculate</i> instead: they stop and say why.</li>
<li>Part B: press <i>Play</i>. One retry lifts a 20-call job from 35.8% to 95.1%. Switch to <i>Broken stays broken</i>, and retry falls back to 35.8% while <i>Fall back</i> still reaches 95.1%. Switch the failure to a wrong value, and retry no longer helps at all.</li>
<li>Part C: press <i>Play</i>. Then mark tool output as data and count the harm in 20 runs. Then use only the allow-list. Then let the hidden text change the summary, and see which defenses still matter.</li></ul>
<h2>What is simplified</h2>
<p>No language model runs here. The planner is a fixed list of rules that knows its three jobs, so it plans well and never misreads a result. Its short memory is a rule too: a value disappears when its result is out of sight. Real models are less predictable: they can choose the wrong tool, invent arguments, or stop too early. The files, addresses and failures are made up. The tools run in your browser, and nothing is sent. Part B assumes independent calls that are all required. It also assumes that two wrong values never agree. Real failures come in groups, so real jobs can do better or worse than the formula. In Part C the share of runs in which marked text is still obeyed (1 in 4) is invented. No single defense against injection is complete; use several layers, and keep the strict ones outside the model.</p>
<h2>References</h2>
<ul><li>Yao et al., “ReAct: Synergizing Reasoning and Acting in Language Models,” 2023. <a href="https://arxiv.org/abs/2210.03629" target="_blank" rel="noopener">arxiv.org/abs/2210.03629</a></li>
<li>Schick et al., “Toolformer: Language Models Can Teach Themselves to Use Tools,” 2023. <a href="https://arxiv.org/abs/2302.04761" target="_blank" rel="noopener">arxiv.org/abs/2302.04761</a></li>
<li>Greshake et al., “Not What You’ve Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection,” 2023. <a href="https://arxiv.org/abs/2302.12173" target="_blank" rel="noopener">arxiv.org/abs/2302.12173</a></li>
<li>Yao et al., “τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains,” 2024. <a href="https://arxiv.org/abs/2406.12045" target="_blank" rel="noopener">arxiv.org/abs/2406.12045</a></li></ul>`);
    return { destroy() { dead = true; stopAll(); offR(); offT(); window.removeEventListener('resize', fitStage); offs.forEach(f => f()); L.stage.removeEventListener('click', onClick); L.stage.removeEventListener('pointerover', onOver); L.stage.removeEventListener('pointerleave', onOut); insp.destroy(); modeBar.destroy(); scBar.remove(); } };
  });
})();
