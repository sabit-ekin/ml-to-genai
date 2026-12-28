/* Neural network designer (#play-designer): from the student's own problem to a complete design.
   Five steps, one tab each: Ask (questions), Proposal (a design with a reason for every choice), Edit (a diagram with live
   shapes, weights and work), Try (train it here, next to simple models), Take away (PyTorch code and a summary).
   All rules, numbers and texts of the advice come from designer-algo.js, the training from designernet-algo.js; this file
   only draws them. The five panels share one grid cell, so the lab keeps its height from step to step. */
(function () {
  'use strict';
  const A = window.PGA.designer, NET = A.NET, F = PG.fmt, esc = PG.esc, num = A.num;
  const STEPS = [['ask', '1 Ask', 'Describe your problem'], ['plan', '2 Proposal', 'A complete design, with a reason for every choice'], ['edit', '3 Edit', 'Change layers and settings'], ['try', '4 Try', 'Train it here and compare it with simple models'], ['take', '5 Take away', 'PyTorch code and a summary']];
  const LEAD = {
    ask: 'Tell the lab about your problem. Questions that do not matter for you stay gray.',
    plan: 'A design for your answers. Click a card for the other option and the notes.',
    edit: 'Click a block to change it. Shapes, weights and work are counted again at once.',
    try: 'Train the design in your browser, next to models that are much simpler.',
    take: 'The same design as PyTorch code, and a summary for your report.'
  };
  const lec = n => `<a href="#lecture-${n.replace('.', '-')}">Notes ${n}</a>`;
  const pc = c => (c === 'maroon' ? 'var(--maroon-ink)' : `var(--p-${c})`);
  const pct = v => (100 * v).toFixed(1) + '%';
  const short = n => (n < 1e4 ? num(n) : n < 1e6 ? (n / 1e3).toFixed(n < 1e5 ? 1 : 0) + 'k' : n < 1e9 ? (n / 1e6).toFixed(n < 1e8 ? 1 : 0) + 'M' : (n / 1e9).toFixed(1) + 'G');
  // which card of the proposal a setting belongs to
  const PART_OF = { act: 'act', nm: 'norm', do: 'reg', ou: 'out', lo: 'loss', ini: 'init', op: 'opt', lr: 'lr', bl: 'lr', sd: 'sched', bs: 'batch', ep: 'epochs', wd: 'reg', cw: 'loss', aug: 'reg', es: 'reg', me: 'metric', sp: 'split' };
  const SETS = [['act', 'Activation'], ['nm', 'Normalization'], ['do', 'Dropout'], ['ou', 'Output function'], ['lo', 'Loss'], ['ini', 'Starting weights'], ['op', 'Optimizer'], ['lr', 'Learning rate'], ['sd', 'Schedule'], ['bs', 'Batch size'], ['ep', 'Epochs, at most'], ['wd', 'Weight decay'], ['me', 'Metric'], ['sp', 'Data split'], ['bl', 'Rate, pretrained part']];
  const CHECKS = [['cw', 'Class weights'], ['aug', 'Changed copies'], ['es', 'Early stopping']];
  const PAL = { fc: 'Dense', conv: 'Convolution', sep: 'Light conv', res: 'Residual', pool: 'Max pool', gap: 'Average', flat: 'Flatten', emb: 'Embedding', pos: 'Positions', enc: 'Transformer', ln: 'Layer norm', gru: 'GRU', lstm: 'LSTM', last: 'Last step', cv: 'Time conv', gcn: 'Graph conv', vae: 'Code', grid: 'To maps', up: 'Up conv', bb: 'Pretrained' };
  // small line pictures for the kinds of data and answers (24 × 24)
  const ic = b => `<svg viewBox="0 0 24 24" aria-hidden="true">${b}</svg>`;
  const ICON = {
    table: ic('<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9.3h18M3 14.6h18M9 4v16M15 4v16"/>'), image: ic('<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9" r="1.8"/><path d="M4 18l5-5 3.5 3.5L16 12l4.5 5"/>'),
    text: ic('<path d="M4 6h16M4 10h12M4 14h16M4 18h8"/>'), series: ic('<path d="M3 13l3-5 3 9 3.5-12 3 11 2.5-5H21"/>'), graph: ic('<path d="M6 7l11-2M6 7l3 11M17 5l2 11M9 18l10-2M6 7l13 9"/><circle cx="6" cy="7" r="2.2"/><circle cx="17" cy="5" r="2.2"/><circle cx="9" cy="18" r="2.2"/><circle cx="19" cy="16" r="2.2"/>'),
    number: ic('<path d="M3 17h18M5 17v-3M9 17v-2M13 17v-3M17 17v-2"/><circle cx="14.5" cy="8" r="2.6"/>'), two: ic('<circle cx="7.5" cy="12" r="4"/><rect x="13" y="8" width="8" height="8" rx="1"/>'), many: ic('<circle cx="6" cy="7" r="3"/><rect x="14" y="4" width="6" height="6" rx="1"/><path d="M6 14l3.5 6h-7zM17 13l4 3.5-4 3.5-4-3.5z"/>'),
    multi: ic('<path d="M4 6l1.5 1.5L8 5M4 12l1.5 1.5L8 11M4 18l1.5 1.5L8 17M11 6.5h9M11 12.5h9M11 18.5h9"/>'), seq: ic('<rect x="2.5" y="9" width="5" height="6" rx="1"/><rect x="9.5" y="9" width="5" height="6" rx="1"/><rect x="16.5" y="9" width="5" height="6" rx="1"/>'), gen: ic('<path d="M12 3l2 6 6 2-6 2-2 6-2-6-6-2 6-2z"/><path d="M19 16v4M17 18h4"/>')
  };

  if (!document.getElementById('designer-style')) {
    const s = document.createElement('style'); s.id = 'designer-style';
    s.textContent = `
.pg-stage.nd-stage{grid-template-rows:auto;align-content:start;position:relative}
.nd-p{grid-area:1/1;visibility:hidden;min-width:0;display:flex;flex-direction:column;gap:.6em}.nd-p.on{visibility:visible}
.nd-top{display:flex;gap:.8em;align-items:center;justify-content:space-between}.nd-top p{margin:0;font:400 .95em/1.4 var(--ui);color:var(--ink)}.nd-top .btn{flex:none;padding:.5em .85em;font-size:.86em;white-space:nowrap}
.nd-gh{margin:.15em 0 0;font:600 .8em var(--head);letter-spacing:.1em;text-transform:uppercase;color:color-mix(in srgb,var(--c) 78%,var(--ink));display:flex;align-items:center;gap:.5em}.nd-gh::after{content:"";flex:1;height:2px;border-radius:2px;background:color-mix(in srgb,var(--c) 45%,transparent)}
.nd-qs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.5em}
.nd-q{display:grid;border-radius:10px;background:color-mix(in srgb,var(--c) 7%,var(--surface));border:1px solid color-mix(in srgb,var(--c) 30%,var(--line));padding:.5em .7em .55em}.nd-q.wide{grid-column:1/-1}.nd-q.idle{background:var(--sunk);border-style:dashed;border-color:var(--line)}
.nd-f{grid-area:1/1;visibility:hidden}.nd-f.on{visibility:inherit}.nd-q .ctl .r span{font-weight:700}.nd-none{align-self:center;margin:0;font:600 .82em/1.35 var(--ui);color:var(--ink-2)}
.nd-dk{margin:.4em 0 0;font:400 .8em/1.35 var(--ui);color:var(--ink-2);visibility:hidden}.nd-dk.on{visibility:inherit}
.nd-q .pg-seg button[aria-checked="true"]{background:color-mix(in srgb,var(--c) 24%,var(--surface));border-color:var(--c);color:var(--ink);box-shadow:0 0 0 1px var(--c)}
.nd-ico .pg-seg{display:grid;grid-template-columns:repeat(5,minmax(0,1fr))}.nd-ico .pg-seg button{display:flex;flex-direction:column;align-items:center;gap:.25em;padding:.5em .3em}.nd-ico svg{width:2em;height:2em;fill:none;stroke:var(--c);stroke-width:1.7;stroke-linejoin:round;stroke-linecap:round}
.nd-ver{display:grid;grid-template-columns:auto minmax(0,1fr);gap:.1em .9em;align-items:center;border-radius:10px;padding:.6em .8em;text-align:left;font:400 .9em/1.4 var(--ui);color:var(--ink);background:color-mix(in srgb,var(--c) 12%,var(--surface));border:1.5px solid var(--c);cursor:pointer;height:7em}
.nd-ver b.big{grid-row:1/3;font:600 1.25em/1.12 var(--head);text-transform:uppercase;letter-spacing:.03em;color:color-mix(in srgb,var(--c) 75%,var(--ink));width:5.5em}.nd-ver span{color:var(--ink-2)}.nd-ver span b{color:var(--ink)}
.nd-cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.5em}
.nd-card{display:flex;flex-direction:column;gap:.18em;height:11em;overflow:hidden;text-align:left;border-radius:10px;border:1px solid color-mix(in srgb,var(--c) 40%,var(--line));border-top:4px solid var(--c);background:var(--surface);padding:.45em .6em .5em;font:400 .84em/1.34 var(--ui);color:var(--ink);cursor:pointer}
.nd-card:hover,.nd-ver:hover{background:color-mix(in srgb,var(--c) 14%,var(--surface))}.nd-card[aria-pressed="true"],.nd-ver[aria-pressed="true"]{box-shadow:0 0 0 2px var(--c)}
.nd-card i{font:600 .82em var(--head);letter-spacing:.06em;text-transform:uppercase;color:color-mix(in srgb,var(--c) 75%,var(--ink));font-style:normal}.nd-card b{font-size:1.07em;line-height:1.22}.nd-card span{color:var(--ink-2)}.nd-card em{margin-top:auto;font:600 .88em/1.25 var(--ui);font-style:normal;color:color-mix(in srgb,var(--c) 70%,var(--ink))}
.nd-dia{border:1px solid var(--line);border-radius:10px;background:var(--surface);padding:.4em}
.nd-dia text{font-family:var(--ui);fill:var(--ink)}.nd-dia .pg-n rect.nd-g,.nd-dia .nd-g{fill:color-mix(in srgb,var(--c) 38%,var(--surface));stroke:var(--c);stroke-width:1}.nd-dia .bad>rect:first-child{stroke:var(--warn);stroke-width:3;stroke-dasharray:6 3}
.nd-dia .nd-a{fill:none;stroke:var(--ink-2);stroke-width:1.6}.nd-dia .nd-ah{fill:var(--ink-2)}
.nd-ed{display:flex;flex-wrap:wrap;gap:.45em .6em;align-items:end;align-content:center;min-height:6.3em;border-radius:10px;padding:.5em .7em;background:color-mix(in srgb,var(--c) 9%,var(--surface));border:1px solid color-mix(in srgb,var(--c) 45%,var(--line))}
.nd-ed>b{flex:1 1 9em;align-self:center;font:700 .95em/1.25 var(--ui)}.nd-ed .ctl{min-width:5.4em}.nd-ed .btn{padding:.45em .7em;font-size:.84em}.nd-ed .btns{gap:.35em}
.nd-pal{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));grid-template-rows:repeat(2,2.35em);gap:.35em}.nd-pal button{font:600 .82em/1.1 var(--ui);border-radius:8px;border:1px solid color-mix(in srgb,var(--c) 50%,var(--line));border-left:4px solid var(--c);background:var(--surface);color:var(--ink);cursor:pointer;padding:.2em .3em;min-width:0}.nd-pal button:hover:not(:disabled){background:color-mix(in srgb,var(--c) 16%,var(--surface))}.nd-pal button:disabled{opacity:.45;cursor:default}
.nd-sets{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.5em .6em}.nd-set{border-radius:8px;padding:.35em .5em .4em;background:var(--sunk);border:1px solid transparent}.nd-set.new{border-color:var(--p-gold);background:color-mix(in srgb,var(--p-gold) 12%,var(--surface))}.nd-set.off{opacity:.45}.nd-set label{font:600 .8em var(--ui)}.nd-set .pg-chk{min-height:2.6em}
.nd-say{margin:0;font:400 .88em/1.45 var(--ui);color:var(--ink);background:var(--sunk);border-radius:8px;padding:.5em .7em;height:6.2em;overflow:hidden}
.pg-stage.nd-stage .pg-cv{min-height:0;border-radius:10px}.nd-c1{height:16em}.nd-c2{height:15.5em}.nd-c3{height:11.5em}
.nd-by{display:flex;gap:.6em;align-items:center;min-height:2.2em}.nd-by>b{font:600 .84em var(--ui);color:var(--ink-2)}.nd-by .ctl{margin:0}
.nd-take{container-type:inline-size}.nd-p.nd-take:not(.on){height:0;overflow:hidden}
.nd-bar{display:flex;flex-wrap:wrap;gap:.5em;justify-content:space-between;align-items:center}
.nd-code{margin:0;border-radius:10px;border:1px solid var(--line);border-left:4px solid var(--p-blue);background:var(--sunk);padding:.7em .8em;font:400 .76em/1.5 var(--mono);color:var(--ink);white-space:pre-wrap;overflow-wrap:anywhere;min-height:30em;tab-size:4}.nd-code .k{color:var(--p-purple);font-weight:600}.nd-code .s{color:var(--p-green)}.nd-code .c{color:var(--ink-2)}.nd-code .l{display:block;padding-left:4em;text-indent:-4em;min-height:1.5em}
.nd-sum{width:100%;border-collapse:collapse;font:400 .88em/1.4 var(--ui)}.nd-sum th{width:8.5em;text-align:left;vertical-align:top;font-weight:700;color:var(--ink-2);padding:.3em .6em .3em 0}.nd-sum td{padding:.3em 0;overflow-wrap:anywhere}.nd-sum tr+tr{border-top:1px solid var(--line)}
.nd-lints{display:flex;flex-direction:column;gap:.4em;min-height:15.5em}.nd-lint{border-radius:8px;border:1px solid var(--line);border-left:4px solid var(--c);padding:.4em .55em .5em;background:color-mix(in srgb,var(--c) 8%,var(--surface))}.nd-lint>button.t{display:block;width:100%;text-align:left;border:0;background:none;padding:0 0 .3em;font:700 .84em/1.25 var(--ui);color:var(--ink);cursor:pointer}.nd-lint .btn{padding:.35em .6em;font-size:.78em;white-space:normal;text-align:left}
.nd-lab .pg-runinfo{display:block;width:100%;min-height:1.35em}.nd-dia .pg-svg{display:block;width:100%;min-width:0}
.nd-lab .pg-met{grid-template-columns:repeat(2,minmax(0,1fr))}
.nd-why{margin:0;font:400 .82em/1.4 var(--ui);color:var(--ink-2);min-height:5.6em}
@media (max-width:760px){.nd-p:not(.on){display:none}.nd-qs{grid-template-columns:minmax(0,1fr)}.nd-cards{grid-template-columns:minmax(0,1fr)}.nd-card{height:8.4em}.nd-ver{height:auto;min-height:11.4em}.nd-ver b.big{width:4.4em;font-size:1.1em}.nd-pal{grid-template-columns:repeat(3,minmax(0,1fr));grid-template-rows:repeat(4,2.5em)}.nd-sets{grid-template-columns:repeat(2,minmax(0,1fr))}.nd-ed{min-height:12em}.nd-say{height:10.2em}.nd-top{align-items:flex-start}.nd-ico .pg-seg{grid-template-columns:repeat(3,minmax(0,1fr))}}`;
    document.head.appendChild(s);
  }

  PG.register('designer', (body, api) => {
    const P = api.params || {}, L = PG.layout(body); PG.grow(body, { stick: false }); body.classList.add('nd-lab'); L.stage.classList.add('nd-stage');
    const st = Object.assign({ step: STEPS.some(s => s[0] === P.mx) ? P.mx : 'ask', scn: null, sv: -1, sel: -1, seed: Math.max(1, Math.min(99, +P.seed || 1)), by: null, part: 'net' }, A.fromLink(P));
    const s0 = A.scenario(P.sn); if (s0) { st.scn = s0.key; st.sv = Math.max(0, s0.variants.findIndex(v => v.key === P.sv)); }
    const past = []; let dead = false, C0 = A.compute(st.a, st.d), plan = A.propose(st.a), lints = A.check(st.a, st.d), TR = null, info = null, D = null, dataMsg = '', base = [], kept = {}, cmpT = 0, runT = 0, baseT = 0, scoreT = 0, live = null, scBar = null, busyRun = false;
    const curS = () => A.scenario(st.scn);

    /* ---------- the rail: train, count, check ---------- */
    const gRun = PG.ui.group(L.rail, 'Train it here', { run: true });
    const runner = PG.runner(gRun, {
      playLabel: 'Train', stepLabel: '1 epoch', speeds: [['Slow', 0.15], ['Normal', 1], ['Fast', 4]], speed: 1, visible: () => !dead && !!body.offsetParent,
      step() { if (st.step !== 'try') go('try'); if (!ensure()) return false; const e = TR.epoch, t = performance.now(); while (TR.epoch === e && !(runner.playing() && performance.now() - t > 12) && TR.step()); if (TR.done) finish(); return !TR.done; },
      reset() { stopAll(); TR = null; live = null; if (st.scn && st.sv >= 0) delete kept[st.sv]; }, draw: () => drawTry(),
      toEnd() { go('try'); if (ensure()) { stopAll(); busyRun = true; const f = () => { const t = performance.now(); while (performance.now() - t < 24 && TR.step()); if (TR.done) { busyRun = false; finish(); drawTry(); } else runT = setTimeout(f, 0); }; f(); } }, done: () => { finish(); drawTry(); }
    });
    const why = PG.el(gRun, 'p', 'nd-why');
    const gNum = PG.ui.group(L.rail, 'This design');
    const met = PG.ui.metrics(gNum, ['Weights', 'Multiply-adds', 'Size, 32-bit', 'To train it']);
    met.el.querySelectorAll('.pg-mt').forEach((e, i) => { e.dataset.tot = i; e.tabIndex = 0; e.setAttribute('role', 'button'); e.style.cursor = 'pointer'; const f = () => insp.toggle({ kind: 'tot', id: i }); e.addEventListener('click', f); e.addEventListener('keydown', k => { if (k.key === 'Enter' || k.key === ' ') { k.preventDefault(); f(); } }); });
    const back = PG.ui.buttons(gNum, [{ label: 'Undo', onClick: undo }, { label: 'Use the proposal', onClick: () => change(() => { st.d = A.clone(plan.d); st.sel = -1; }) }]);
    const gChk = PG.ui.group(L.rail, 'Check'), box = PG.el(gChk, 'div', 'nd-lints');
    box.addEventListener('click', e => { const b = e.target.closest('[data-fix],[data-lint]'); if (!b) return; if (b.dataset.fix != null) { const f = lints[+b.dataset.fix]; if (f) change(() => { st.d = f.next; st.sel = -1; }); } else insp.toggle({ kind: 'lint', id: b.dataset.lint }); });

    /* ---------- five panels in one cell ---------- */
    const panel = {}; STEPS.forEach(([k], i) => {
      const p = panel[k] = PG.el(L.stage, 'section', 'nd-p' + (k === 'take' ? ' nd-take' : '')), n = STEPS[i + 1]; p.setAttribute('aria-label', STEPS[i][1].slice(2));
      const t = PG.el(p, 'div', 'nd-top', `<p>${LEAD[k]}</p>`); const b = PG.el(t, 'button', 'btn primary', n ? `${n[1].slice(2)} <span aria-hidden="true">▶&#xFE0E;</span>` : 'New problem'); b.type = 'button'; b.addEventListener('click', () => go(n ? n[0] : 'ask'));
    });

    // 1 Ask: twelve places; each holds every question that can stand there, so nothing moves
    const PLACE = [['kind', 1, ['kind']], ['n', 1, ['n']], ['size', 0, ['d', 'px', 'len', 't', 'nodes']], ['width', 0, ['ch', 'c', 'f']], ['mess', 1, ['mess']], ['goal', 1, ['goal']], ['k', 0, ['k']], ['why', 0, ['why']], ['bal', 1, ['bal']], ['pre', 1, ['pre']], ['dev', 0, ['dev']], ['speed', 0, ['speed']]];
    const NONE = { width: 'This kind of data needs no second size.', k: 'No number of classes to choose for this answer.', bal: 'No balance to think about for this answer.', pre: 'No common pretrained network for this kind of data.' };
    const faces = []; let grp = -1, holder = null; const GC = ['blue', 'purple', 'teal'];
    PLACE.forEach(([key, wide, ids]) => {
      const q0 = A.QUESTIONS.find(q => q.id === ids[0]);
      if (q0.group !== grp) { grp = q0.group; const h = PG.el(panel.ask, 'h3', 'nd-gh', A.GROUPS[grp]); h.style.setProperty('--c', `var(--p-${GC[grp]})`); holder = PG.el(panel.ask, 'div', 'nd-qs'); }
      const tile = PG.el(holder, 'div', 'nd-q' + (wide ? ' wide' : '') + (key === 'kind' || key === 'goal' ? ' nd-ico' : '')); tile.style.setProperty('--c', `var(--p-${GC[grp]})`);
      const slot = { tile, list: [], none: null };
      ids.forEach(id => {
        const q = A.QUESTIONS.find(x => x.id === id), seen = {};
        Object.keys(A.GOALS).forEach(kind => {
          const opts = A.optsOf(q, { kind }), sig = JSON.stringify(opts); if (seen[sig]) { seen[sig].kinds.push(kind); return; }
          const f = PG.el(tile, 'div', 'nd-f'), seg = PG.ui.seg(f, { label: q.q, options: opts.map(([v, t]) => [v, (ICON[v] && (id === 'kind' || id === 'goal') ? ICON[v] : '') + `<span>${t}</span>`]), value: st.a[id], onChange: v => answer(id, v) });
          seg.el.addEventListener('pointerover', () => insp.hover({ kind: 'q', id })); seg.el.addEventListener('pointerleave', () => insp.hover(null));
          const dk = q.dk ? PG.el(f, 'p', 'nd-dk', `The lab assumes “${esc(A.answerText(id, Object.assign({}, A.START, { kind, [id]: q.dk.as })))}”. ${q.dk.how}`) : null;
          slot.list.push(seen[sig] = { q, kinds: [kind], f, seg, dk });
        });
      });
      if (NONE[key]) slot.none = PG.el(tile, 'p', 'nd-f nd-none', NONE[key]);
      faces.push(slot);
    });
    function paintAsk() {
      faces.forEach(s => {
        let any = false;
        s.list.forEach(x => { const on = A.visible(x.q, st.a) && x.kinds.includes(st.a.kind); any = any || on; x.f.classList.toggle('on', on); x.f.inert = !on; x.seg.set(st.a[x.q.id], true); if (x.dk) x.dk.classList.toggle('on', on && st.a[x.q.id] === 'dk'); });
        s.tile.classList.toggle('idle', !any); if (s.none) s.none.classList.toggle('on', !any);
      });
    }

    // 2 Proposal
    const LV = { no: 'rose', maybe: 'gold', yes: 'green' };
    const ver = PG.el(panel.plan, 'button', 'nd-ver'), cards = PG.el(panel.plan, 'div', 'nd-cards'); ver.type = 'button';
    A.PARTS.slice(1).forEach(([part, , c]) => { const b = PG.el(cards, 'button', 'nd-card'); b.type = 'button'; b.dataset.part = part; b.style.setProperty('--c', pc(c)); });
    panel.plan.addEventListener('click', e => { const b = e.target.closest('[data-part]'); if (b) insp.toggle({ kind: 'card', id: b.dataset.part }); });
    const said = x => x.from.map(id => A.answerText(id, st.a)).join(' · ');
    function paintPlan() {
      const v = plan.cards[0]; ver.dataset.part = 'verdict'; ver.style.setProperty('--c', `var(--p-${LV[v.level]})`);
      ver.innerHTML = `<b class="big">${esc(v.value)}</b><div><b>${esc(v.title)}</b> ${esc(v.why)}</div><span><b>Or:</b> ${esc(v.alt)}</span>`;
      plan.cards.slice(1).forEach((x, i) => { cards.children[i].innerHTML = `<i>${esc(x.title)}</i><b>${esc(x.value)}</b><span>${esc(x.why)}</span><em>You said: ${esc(said(x))}</em>`; });
      markCards();
    }
    function markCards() { const p = insp && insp.pinned; panel.plan.querySelectorAll('[data-part]').forEach(b => b.setAttribute('aria-pressed', String(!!p && p.kind === 'card' && p.id === b.dataset.part))); }

    // 3 Edit
    const dia = PG.el(panel.edit, 'div', 'nd-dia'), ed = PG.el(panel.edit, 'div', 'nd-ed'), pal = PG.el(panel.edit, 'div', 'nd-pal'), sets = PG.el(panel.edit, 'div', 'nd-sets');
    pal.setAttribute('role', 'group'); pal.setAttribute('aria-label', 'Add a layer');
    dia.addEventListener('click', e => { const g = e.target.closest('g[data-id]'); if (!g) return; const i = +g.dataset.id.slice(1); st.sel = i; paintEdit(); insp.pin({ kind: 'layer', id: i }); });
    dia.addEventListener('pointerover', e => { const g = e.target.closest('g[data-id]'); insp.hover(g ? { kind: 'layer', id: +g.dataset.id.slice(1) } : null); });
    dia.addEventListener('pointerleave', () => insp.hover(null));
    pal.addEventListener('click', e => { const b = e.target.closest('[data-add]'); if (!b) return; const i = st.sel < 0 ? st.d.layers.length : Math.min(st.sel + 1, st.d.layers.length); change(() => { st.d.layers.splice(i, 0, A.fresh(b.dataset.add, C0.r)); st.sel = i; }); insp.pin({ kind: 'layer', id: i }); });
    const ctl = {};
    SETS.forEach(([k, label]) => {
      const e = PG.el(sets, 'div', 'nd-set'), opts = A.CHOICES[k] || A.NUMS[k].map(v => [String(v), k === 'do' || k === 'wd' ? (v ? String(v) : 'off') : num0(v)]);
      const c = PG.ui.select(e, { label, options: opts, value: String(st.d[k]), onChange: v => { change(() => (st.d[k] = A.NUMS[k] ? +v : v)); insp.pin({ kind: 'set', id: k }); } }); ctl[k] = { e, c };
    });
    CHECKS.forEach(([k, label]) => { const e = PG.el(sets, 'div', 'nd-set'); ctl[k] = { e, c: PG.ui.check(e, { label, value: !!st.d[k], onChange: v => { change(() => (st.d[k] = v ? 1 : 0)); insp.pin({ kind: 'set', id: k }); } }) }; });
    function num0(v) { return v < 1 ? v.toFixed(7).replace(/0+$/, '') : num(v); }
    // a small picture of the shape that leaves a block: maps, a sequence, nodes or a list
    function glyph(sh, x, y) {
      if (!sh) return `<text x="${x}" y="${y + 5}" text-anchor="middle" font-size="16" font-weight="700">?</text>`;
      const g = (a, b, w, h, r) => `<rect class="nd-g" x="${a.toFixed(1)}" y="${b.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="${r || 1}"/>`, lg = (v, lo, hi, m) => lo + (hi - lo) * Math.min(1, Math.log2(Math.max(1, v)) / m);
      if (sh.k === 'grid') { const s = lg(sh.d[1], 6, 26, 8), n = Math.min(6, 1 + Math.floor(Math.log2(sh.d[0]) / 1.6)); let o = ''; for (let i = n - 1; i >= 0; i--) o += g(x - s / 2 + (i - (n - 1) / 2) * 4.5, y - s / 2 - (i - (n - 1) / 2) * 1.6, s, s); return o; }
      if (sh.k === 'vec') { const w = lg(sh.d[0], 8, 84, 13), n = Math.max(1, Math.min(12, sh.d[0])); return Array.from({ length: n }, (_, i) => g(x - w / 2 + i * w / n, y - 5, Math.max(2, w / n - 1.2), 10)).join(''); }
      if (sh.k === 'graph') { const p = [[-22, -7], [-6, 8], [8, -8], [24, 5]]; return `<path class="nd-a" d="M${p.map(q => (x + q[0]) + ' ' + (y + q[1])).join('L')}M${x - 22} ${y - 7}L${x + 8} ${y - 8}"/>` + p.map(q => `<circle class="nd-g" cx="${x + q[0]}" cy="${y + q[1]}" r="5"/>`).join(''); }
      const n = Math.round(lg(sh.d[0], 4, 13, 10)), h = sh.k === 'ids' ? 8 : lg(sh.d[1], 8, 26, 10); return Array.from({ length: n }, (_, i) => g(x - n * 3 + i * 6, y - h / 2, 4.6, h)).join('');
    }
    const narrow = () => (L.stage.clientWidth || 700) < 520; let wasNarrow = null;
    function diagram() {
      wasNarrow = narrow();
      const per = narrow() ? 3 : 5, rowsN = Math.ceil((A.MAX_LAYERS + 2) / per), W = 128, H = 119, w = 110, h = 97, c = C0, big = per === 3 ? 1 : 0, all = [{ t: 'in', out: c.input }].concat(c.rows), bad = {}; lints.forEach(x => { if (x.at != null) bad[x.at] = 1; });
      const tot = Math.max(1, c.params), mac = Math.max(1, c.macs), at = k => [(k % per) * W + 9, Math.floor(k / per) * H + 8];
      let o = '';
      all.forEach((row, k) => {
        const [x, y] = at(k), i = k - 1, T = A.LAYERS[row.t], col = row.t === 'in' ? 'slate' : row.t === 'out' ? 'maroon' : T.color, sel = st.sel === i && k > 0;
        const name = row.t === 'in' ? 'Input' : row.t === 'out' ? 'Output' : T.short(row.L), sub = row.t === 'in' ? { table: 'one row', image: 'one picture', text: 'word numbers', series: 'one window', graph: 'nodes and links' }[c.r.kind] : row.t === 'out' ? A.CHOICES.ou.find(z => z[0] === st.d.ou)[1].replace('none', 'plain numbers') : T.sub ? T.sub(row.L, row.inp) : A.hasAct(row.L) && st.d.act !== 'none' ? '+ ' + A.NAME_ACT[st.d.act] : '';
        const p = (row.p || 0) + (row.frozen || 0), fs = name.length > 15 ? 10.6 : 12.4;
        o += `<g class="pg-n${sel ? ' on' : ''}${bad[i] && k ? ' bad' : ''}${row.waiting ? ' dim' : ''}" style="--c:${pc(col)}" data-id="b${i}" role="button" aria-label="${esc(`${name}, ${sub}, ${row.out ? A.shapeText(row.out) : row.err ? 'does not fit' : 'waiting'}`)}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="9"/>`
          + `<text x="${x + w / 2}" y="${y + 15}" text-anchor="middle" font-size="${fs}" font-weight="700">${esc(name)}</text><text x="${x + w / 2}" y="${y + 28}" text-anchor="middle" font-size="${10.6 + big}">${esc(sub)}</text>${glyph(row.out, x + w / 2, y + 47)}`
          + `<text x="${x + w / 2}" y="${y + 74}" text-anchor="middle" font-size="11.2" font-weight="600">${row.err ? 'does not fit' : row.out ? A.shapeText(row.out).replace(/ /g, '\u2009') : ''}</text>`
          + (k ? `<rect x="${x + 8}" y="${y + 80}" width="${w - 16}" height="4" rx="2" style="fill:var(--sunk);stroke:none"/><rect x="${x + 8}" y="${y + 80}" width="${((w - 16) * p / tot).toFixed(1)}" height="4" rx="2" style="fill:var(--p-blue);stroke:none"/><rect x="${x + 8}" y="${y + 87}" width="${w - 16}" height="4" rx="2" style="fill:var(--sunk);stroke:none"/><rect x="${x + 8}" y="${y + 87}" width="${((w - 16) * (row.m || 0) / mac).toFixed(1)}" height="4" rx="2" style="fill:var(--p-orange);stroke:none"/>` : '') + '</g>';
        if (k < all.length - 1) { const [x2, y2] = at(k + 1), m = y + 47; o += y2 === y ? `<path class="nd-a" d="M${x + w} ${m}H${x2 - 5}"/><path class="nd-ah" d="M${x2} ${m}l-6-3.6v7.2z"/>` : `<path class="nd-a" d="M${x + w} ${m}h5v${H - m + y - 3}H4v${m + 3 - y}h1"/><path class="nd-ah" d="M${x2} ${m + H}l-5-3.4v6.8z"/>`; }
      });
      const ly = rowsN * H + 13; o += `<rect x="9" y="${ly - 6}" width="22" height="5" rx="2" fill="var(--p-blue)"/><text x="36" y="${ly}" font-size="11.5">share of the weights</text><rect x="166" y="${ly - 6}" width="22" height="5" rx="2" fill="var(--p-orange)"/><text x="193" y="${ly}" font-size="11.5">share of the multiply-adds</text>`;
      return `<svg class="pg-svg" viewBox="0 0 ${per * W} ${ly + 6}" role="group" aria-label="The layers of the network, from input to output">${o}</svg>`;
    }
    function paintEdit() {
      const d = st.d, r = C0.r; if (st.sel > d.layers.length) st.sel = d.layers.length; dia.innerHTML = diagram();
      const i = st.sel, Lr = i >= 0 && i < d.layers.length ? d.layers[i] : null, T = Lr && A.LAYERS[Lr.t]; ed.innerHTML = ''; ed.style.setProperty('--c', T ? pc(T.color) : 'var(--maroon-ink)');
      if (!Lr) PG.el(ed, 'b', '', i === d.layers.length ? `Output layer: ${num(A.units(r, d))} number${A.units(r, d) > 1 ? 's' : ''}. Its size follows from your question. Choose its function and the loss below.` : 'Click a block to change, move or remove it. A new layer goes after the chosen block, or at the end.');
      else {
        PG.el(ed, 'b', '', `${i + 1}. ${esc(T.name)}`);
        const pick = (label, k, vals, f) => PG.ui.select(ed, { label, options: vals.map(v => [String(v), f ? f(v) : num(v)]), value: String(Lr[k]), onChange: v => { change(() => (st.d.layers[i][k] = isNaN(+v) ? v : +v)); insp.pin({ kind: 'layer', id: i }); } });
        const near = (list, v) => (list.includes(v) ? list : list.concat(v).sort((x, y) => x - y)), AR = T.args;
        if (AR.n) pick(Lr.t === 'conv' || Lr.t === 'sep' || Lr.t === 'res' || Lr.t === 'cv' || Lr.t === 'up' || Lr.t === 'grid' ? 'Channels' : 'Outputs', 'n', near(A.WIDTHS, Lr.n));
        if (AR.k) pick(Lr.t === 'pool' ? 'Patch' : 'Filter', 'k', Lr.t === 'pool' ? [2, 3, 4] : Lr.t === 'cv' ? [1, 3, 5, 7, 9] : [1, 3, 5, 7]);
        if (AR.s) pick('Step', 's', [1, 2, 3, 4]); if (AR.z) pick('Numbers', 'z', near([2, 4, 8, 16, 32, 64, 128], Lr.z)); if (AR.h) pick(Lr.t === 'enc' ? 'Heads' : 'Side', 'h', near(Lr.t === 'enc' ? [1, 2, 4, 8, 16] : [4, 7, 8, 14, 16], Lr.h));
        if (Lr.t === 'bb') { pick('Network', 'b', r.kind === 'text' ? ['db', 'gp'] : ['rs', 'rn', 'rf'], v => A.BACKBONES[v].name); pick('Training', 'f', [0, 1, 2], v => A.FREEZE[v]); }
        const mv = s => () => { const j = i + s; change(() => { const l = st.d.layers; [l[i], l[j]] = [l[j], l[i]]; st.sel = j; }); insp.pin({ kind: 'layer', id: j }); };
        const b = PG.ui.buttons(ed, [{ label: '<span aria-hidden="true">◀&#xFE0E;</span> Earlier', onClick: mv(-1) }, { label: 'Later <span aria-hidden="true">▶&#xFE0E;</span>', onClick: mv(1) }, { label: 'Remove', onClick: () => { change(() => { st.d.layers.splice(i, 1); st.sel = -1; }); insp.pin(null); } }]).btns;
        b[0].disabled = i === 0; b[1].disabled = i === d.layers.length - 1;
      }
      pal.innerHTML = A.paletteOf(r).map(t => `<button type="button" data-add="${t}" style="--c:${pc(A.LAYERS[t].color)}" title="Add: ${esc(A.LAYERS[t].name)}"${d.layers.length >= A.MAX_LAYERS ? ' disabled' : ''}>+ ${PAL[t]}</button>`).join('');
      const tuned = d.layers[0] && d.layers[0].t === 'bb' && d.layers[0].f > 0, off = { bl: !tuned, cw: r.goal !== 'two' && r.goal !== 'many', aug: r.kind !== 'image' || r.vae }, M = A.metricsFor(r);
      Object.keys(ctl).forEach(k => { const { e, c } = ctl[k]; c.set(CHECKS.some(x => x[0] === k) ? !!d[k] : String(d[k]), true); e.classList.toggle('new', d[k] !== plan.d[k] && !off[k]); e.classList.toggle('off', !!off[k]); e.inert = !!off[k]; });
      [...ctl.me.c.input.options].forEach(o => { o.hidden = o.disabled = !M.includes(o.value) && o.value !== d.me; });
    }

    // 4 Try
    const say = PG.el(panel.try, 'p', 'nd-say'), cv1 = PG.canvas(panel.try, { cls: 'nd-c1', label: 'Training and validation loss after each epoch' });
    const byRow = PG.el(panel.try, 'div', 'nd-by', '<b>Judge by</b>'); let bySeg = null, byKey = null;
    const cv2 = PG.canvas(panel.try, { cls: 'nd-c2', label: 'Scores of the network and of simple models on test data', passive: true }), cv3 = PG.canvas(panel.try, { cls: 'nd-c3', label: 'Test examples and what the network says about them', passive: true });
    const offP = PG.pointer(cv1.el, { hover: p => { const h = hist(); if (h) { const r = cv1.el.getBoundingClientRect(), e = Math.round((p.x - 46) / Math.max(1, r.width - 60) * h.max); insp.hover({ kind: 'ep', id: Math.max(0, Math.min(h.max, e)) }); } }, leave: () => insp.hover(null), click: () => insp.toggle({ kind: 'curve', id: 1 }) });
    const hist = () => (TR && TR.hist.length ? { h: TR.hist, max: Math.max(5, TR.epoch, ...Object.values(kept).map(k => (k.hist ? k.hist.length - 1 : 0))) } : null);
    const BY = { rmse: ['Typical error', 0], mae: ['Mean error', 0], acc: ['Accuracy', 1], recall: ['Recall', 1], precision: ['Precision', 1], ap: ['Average precision', 1], f1: ['F1 score', 1] };
    const byList = () => (!info || info.why ? [] : info.data && (info.id === 'houses' || info.id === 'demand' || info.id === 'demand12' || info.id === 'links') ? ['rmse', 'mae'] : info.data.sizes.k ? ['acc', 'f1'] : ['acc', 'recall', 'precision', 'ap']);
    const byNow = () => { const l = byList(); return l.includes(st.by) ? st.by : l.includes(st.d.me) ? st.d.me : l[0]; };
    function paintBy() { const l = byList(), key = l.join(); if (key === byKey && l.length) { if (bySeg) bySeg.set(byNow(), true); return; } byKey = key; if (bySeg) bySeg.el.remove(); bySeg = l.length ? PG.ui.seg(byRow, { options: l.map(k => [k, BY[k][0]]), value: byNow(), onChange: v => { st.by = v; drawTry(); insp.refresh(); } }) : null; byRow.style.visibility = l.length ? '' : 'hidden'; }

    function lookUp() {   // can this design be trained here, and are its data there?
      if (info) return; info = A.trainable(st.a, st.d); dataMsg = '';
      if (info.why) { D = null; base = []; return; }
      if (!NET.ready(info.id)) {
        const id = info.id, f = info.data.file; dataMsg = 'Loading the table…';
        fetch(f).then(x => { if (!x.ok) throw new Error(x.status); return x.text(); }).then(t => { NET.TEXT[id] = t; if (!dead) { dataMsg = ''; useData(); sayTry(); drawTry(); } }, () => { dataMsg = 'The table could not be loaded. Check the connection and open this step again.'; if (!dead) { sayTry(); info = null; } });
      } else useData();
    }
    function useData() {
      if (!info || info.why || !NET.ready(info.id)) return;
      const key = [info.id, st.a.n, st.seed].join(); if (D && D.key === key) return;
      D = NET.make(info.id, +st.a.n, st.seed); D.key = key; base = []; clearTimeout(baseT); const d0 = D; baseT = setTimeout(() => { if (!dead && D === d0) { base = NET.baselines(d0); drawTry(); insp.refresh(); } }, 60);
    }
    function ensure() { lookUp(); if (info.why || !D || dataMsg) return false; if (!TR) { TR = NET.trainer({ steps: info.steps, data: D, d: st.d, seed: st.seed }); live = null; } return !TR.done; }
    const takeScore = () => { live = Object.assign(TR.test(), { at: performance.now(), e: TR.epoch }); };
    function finish() { if (!TR || !TR.done || TR.kept) return; TR.kept = true; takeScore(); if (st.scn && st.sv >= 0) kept[st.sv] = { T: TR, hist: TR.hist, score: live, name: curS().variants[st.sv].name }; insp.refresh(); paintResults(); }
    function stopAll() { if (runner) runner.stop(); clearTimeout(runT); clearTimeout(cmpT); cmpT = 0; busyRun = false; if (scBar) scBar.busy(''); }
    function sayTry() {
      lookUp(); const T = info.data, n = D ? D.train.length : 0;
      say.innerHTML = info.why ? `<b>This design is not trained here.</b> ${esc(info.why)} The lab shows no invented scores: below are only the sizes, which it can compute. Take the code to a computer with a graphics card.` : dataMsg ? esc(dataMsg)
        : `<b>The lab does not have your data.</b> It trains on ${esc(T.name)} instead. ${esc(T.about)} ${num(n)} examples train, ${num(D.val.length)} choose the best epoch and ${num(D.test.length)} test. The hidden layers are yours; input and output take the sizes of these data.`;
      why.textContent = info.why ? 'Not possible in a browser page for this design. The Try step says why.' : `Real training in your browser on ${T.name}, up to ${st.d.ep} epochs.`;
      runner.el.querySelectorAll('button').forEach(b => (b.disabled = !!info.why)); paintBy();
    }
    const verRows = () => { const s = curS(); return s ? s.variants.map((v, i) => { const { a, d } = A.fromLink(A.scenarioSet(s, i)); return { name: v.name, c: A.compute(a, d), on: i === st.sv, col: PG.SCN_COL[i] }; }) : [{ name: 'This design', c: C0, on: true, col: 'blue' }]; };
    function drawTry() {
      if (st.step !== 'try' || !cv1.visible()) return; const C = PG.col();
      if (TR && !TR.done && (!live || performance.now() - live.at > 500) && TR.epoch) takeScore();
      runner.info(TR && TR.hist.length > 1 ? (TR.done ? (TR.diverged ? 'the loss exploded' : `best epoch: ${TR.bestEpoch}`) : `epoch ${TR.epoch}`) : info && info.why ? '' : 'not started'); drawCurve(C); drawBars(C); drawExamples(C); paintResults();
    }
    function drawCurve(C) {
      const { ctx, w, h } = cv1.fit(); ctx.clearRect(0, 0, w, h);
      if (info && info.why) { sizeBars(ctx, w, h, C, 'Weights to learn from your data', x => x.c.trainable, 'blue'); return; }
      const q = hist(), x0 = 46, x1 = w - 14, y0 = 30, y1 = h - 28, cur = q ? q.h : [], fin = v => isFinite(v), others = Object.entries(kept).filter(([i, k]) => k.hist && +i !== st.sv);
      const ep = q ? q.max : Math.min(st.d.ep, 30), from = ep > 12 ? Math.min(TR ? TR.epoch : 0, Math.ceil(ep * 0.1)) : 0, mx = 1.12 * Math.max(0.05, ...[cur].concat(others.map(o => o[1].hist)).flatMap(H => H.filter(o => o.e >= from).flatMap(o => [o.train, o.val])).filter(fin).map(v => Math.min(v, 6))), X = e => x0 + (x1 - x0) * e / ep, Y = v => y1 - (y1 - y0) * v / mx, YL = v => Math.max(y0 + 8, Y(v) - 9);
      PG.text(ctx, w < 430 ? 'Loss' : 'Loss after each epoch', w < 430 ? 12 : x0, 14, { C, bold: true, size: 13 });
      for (let i = 0; i <= 4; i++) { const v = mx * i / 4; ctx.beginPath(); ctx.moveTo(x0, Y(v)); ctx.lineTo(x1, Y(v)); ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.stroke(); if (cur.length || others.length) PG.text(ctx, v.toFixed(2), x0 - 6, Y(v), { C, size: 11, align: 'right', color: C.ink2 }); }
      [0, 0.25, 0.5, 0.75, 1].forEach(t => { const e = Math.round(ep * t); PG.text(ctx, String(e), X(e), y1 + 13, { C, size: 11, align: 'center', color: C.ink2 }); });
      const line = (hs, k, col, dash, lw) => { ctx.save(); ctx.beginPath(); ctx.rect(x0 - 3, y0 - 3, x1 - x0 + 6, y1 - y0 + 6); ctx.clip(); ctx.beginPath(); hs.forEach((o, i) => { if (fin(o[k])) i ? ctx.lineTo(X(o.e), Y(o[k])) : ctx.moveTo(X(o.e), Y(o[k])); }); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash); ctx.stroke(); ctx.restore(); };
      others.forEach(([i, k]) => { const col = C[PG.SCN_COL[i]]; line(k.hist, 'val', PG.rgba(col, 0.8), [2, 4], 2); });
      line(cur, 'val', C.rose, [7, 4], 2.6); line(cur, 'train', C.teal, [], 2.6);
      const put = []; // names on top of the lines, each moved up until it is clear of the others (two versions can share one curve)
      others.forEach(([i, k]) => { const z = k.hist[k.hist.length - 1], lw = k.name.length * 7, r = Math.max(x0 + lw, Math.min(x1 - 4, X(z.e))); let y = YL(z.val); while (y > y0 + 20 && put.some(p => Math.abs(p.y - y) < 14 && p.r > r - lw && p.r - p.lw < r)) y -= 14; put.push({ y, r, lw }); PG.text(ctx, k.name, r, y, { C, size: 11, bold: true, halo: true, align: 'right', color: C[PG.SCN_COL[i]] }); });
      if (TR && TR.done && !TR.diverged) { ctx.beginPath(); ctx.arc(X(TR.bestEpoch), Y(TR.best), 6, 0, 7); ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.stroke(); }
      [['training', C.teal, []], ['validation', C.rose, [7, 4]]].forEach(([t, c, d], i) => { const x = x1 - 205 + i * 100; ctx.beginPath(); ctx.moveTo(x, 14); ctx.lineTo(x + 22, 14); ctx.strokeStyle = c; ctx.lineWidth = 2.6; ctx.setLineDash(d); ctx.stroke(); ctx.setLineDash([]); PG.text(ctx, t, x + 27, 14, { C, size: 12 }); });
      if (!cur.length) PG.text(ctx, dataMsg || 'Press Train', (x0 + x1) / 2, (y0 + y1) / 2, { C, size: 16, bold: true, align: 'center', color: C.maroon, halo: true });
    }
    // bars with a name on the left and the number at the end; log: for sizes that differ by factors of thousands
    function bars(ctx, w, h, C, title, rows, o) {
      PG.text(ctx, title, 12, 15, { C, bold: true, size: 13 }); if (o.note) PG.text(ctx, o.note, w - 12, 15, { C, size: 11.5, align: 'right', color: C.ink2 });
      const narrow = w < 430, lw = narrow ? 124 : 176, top = 30, step = Math.min(34, (h - top - 6) / rows.length), x0 = lw + 14, x1 = w - 74;
      rows.forEach((q, i) => {
        const y = top + (i + 0.5) * step, v = q.v == null || !isFinite(q.v) ? null : q.v, f = v == null ? 0 : o.log ? Math.log10(Math.max(1, v)) / Math.log10(o.max) : v / o.max;
        PG.text(ctx, q.name, lw + 8, y, { C, size: narrow ? 11 : 12, bold: q.on, align: 'right' });
        ctx.fillStyle = C.sunk; ctx.beginPath(); ctx.roundRect(x0, y - step * 0.34, x1 - x0, step * 0.68, 4); ctx.fill(); if (v != null) { ctx.fillStyle = PG.rgba(q.col, q.on ? 0.95 : 0.6); ctx.beginPath(); ctx.roundRect(x0, y - step * 0.34, Math.max(3, (x1 - x0) * Math.min(1, f)), step * 0.68, 4); ctx.fill(); }
        PG.text(ctx, v == null ? '–' : o.f(v), x1 + 7, y, { C, size: 12, mono: true, bold: true });
      });
    }
    function sizeBars(ctx, w, h, C, title, f, col) { const rows = verRows().filter(x => x.c.ok).map(x => ({ name: x.name, v: f(x), on: x.on, col: C[x.col] || C[col] })), n = C0.r.train; if (!rows.length) { PG.text(ctx, 'Repair the shapes first', w / 2, h / 2, { C, size: 14, bold: true, align: 'center' }); return; } if (title[0] === 'W') rows.push({ name: 'Your training examples', v: n, col: C.slate }); bars(ctx, w, h, C, title, rows, { log: true, max: Math.max(...rows.map(x => x.v), 10), f: short, note: 'equal steps multiply (log scale)' }); }
    function drawBars(C) {
      const { ctx, w, h } = cv2.fit(); ctx.clearRect(0, 0, w, h); if (!info) return;
      if (info.why) { sizeBars(ctx, w, h, C, 'Multiply-adds for one example', x => x.c.macs, 'orange'); return; }
      const m = byNow(), up = BY[m][1], rows = base.map(b => ({ name: b.name, v: b.score[m], col: C.slate })), s = curS();
      if (s) s.variants.forEach((v, i) => { const here = i === st.sv && live, k = here ? live : kept[i] && kept[i].score; rows.push({ name: v.name, v: k ? k[m] : null, col: C[PG.SCN_COL[i]], on: i === st.sv }); }); if (!s || st.sv < 0) rows.push({ name: 'Your network', v: live ? live[m] : null, col: C.rose, on: true });
      const top = up ? 1 : 1.08 * Math.max(1e-9, ...rows.map(r => r.v || 0).filter(isFinite));
      bars(ctx, w, h, C, `${BY[m][0]} on test data`, rows, { max: top, f: up ? pct : v => F(v, v < 10 ? 2 : 1), note: base.length ? (up ? 'longer is better' : 'shorter is better') : 'computing the simple models…' });
    }
    function drawExamples(C) {
      { const sq = (col, t) => ({ s: 1, r: 5.2, fill: col, t });
        PG.key(cv3).set(!info || info.why || !D || D.side || D.ids || D.links ? [] : !D.K ? [{ s: 0, r: 4, fill: PG.rgba(C.blue, 0.7), t: 'test example' }, { s: 'l', stroke: C.ink2, lw: 1.4, dash: '4 3', t: 'a perfect answer' }]
          : D.T ? [C.blue, C.orange, C.green].map((c, i) => ({ s: 'l', stroke: c, lw: 2, t: `signal ${i + 1}` })) : [sq(C.orange, 'column above its average'), sq(C.blue, 'below')]); }
      const { ctx, w, h } = cv3.fit(); ctx.clearRect(0, 0, w, h); if (!info) return;
      if (info.why) { const c = C0, two = [['Weights, 32-bit numbers', c.mem], ['Weights, 8-bit numbers', c.mem8], ['Working memory, 8-bit', c.peak], ['One training step', c.trainMem]]; if (c.ok) bars(ctx, w, h, C, 'Memory', two.map(([name, v]) => ({ name, v, col: C.teal, on: true })), { log: true, max: Math.max(...two.map(x => x[1])), f: A.bytes, note: 'this design' }); return; }
      if (!D) return; const ready = TR && TR.epoch > 0; PG.text(ctx, ready ? 'What the network says about test examples' : 'Some test examples', 12, 15, { C, bold: true, size: 13 });
      if (!D.K) {   // truth across, answer up
        const ids = D.test.slice(0, 160), y = ids.map(i => (D.y[i].length ? D.y[i][0] : D.y[i])), p = ready ? TR.predict(ids).map(v => (v.length ? v[0] : v)) : null, lo = Math.min(...y), hi = Math.max(...y), X = v => 70 + (w - 90) * (v - lo) / (hi - lo), Y = v => h - 26 - (h - 58) * Math.max(-0.05, Math.min(1.05, (v - lo) / (hi - lo)));
        ctx.beginPath(); ctx.moveTo(X(lo), Y(lo)); ctx.lineTo(X(hi), Y(hi)); ctx.strokeStyle = C.ink2; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.4; ctx.stroke(); ctx.setLineDash([]); PG.text(ctx, 'true answer', w - 14, h - 11, { C, size: 11.5, align: 'right', color: C.ink2 }); PG.text(ctx, 'network', 12, h / 2, { C, size: 11.5, color: C.ink2 });
        y.forEach((v, i) => PG.marker(ctx, X(v), p ? Y(p[i]) : h - 26, 3, 0, PG.rgba(C.blue, 0.6))); return;
      }
      const n = Math.max(3, Math.min(D.side ? 9 : D.ids ? 4 : D.T || D.links ? 6 : 8, Math.floor(w / (D.ids ? 160 : 74)))), g = D.K === 2 ? [0, 1] : [...Array(D.K).keys()], ids = Array.from({ length: n }, (_, i) => D.test.filter(t => D.y[t] === g[i % g.length])[Math.floor(i / g.length)]).filter(i => i != null), P1 = ready ? TR.predict(ids) : null, cw = (w - 16) / ids.length, name = k => (info.id === 'tumors' ? ['benign', 'malignant'][k] : info.id === 'ring' ? (k ? 'linked' : 'not linked') : info.data.yes ? (k ? info.data.yes : 'not ' + info.data.yes) : info.id === 'motion' ? ['first', 'second', 'together'][k] : info.id === 'wine' ? 'grower ' + (k + 1) : String(k));
      ids.forEach((id, i) => {
        const x = 8 + i * cw, y = 28, s = Math.min(cw - 10, h - 74), cx = x + cw / 2, k = P1 && (D.K === 2 ? +(P1[i][1] > 0.5) : P1[i].indexOf(Math.max(...P1[i]))), ok = k === D.y[id], v = D.X[id];
        if (D.side) { const q = s / D.side; for (let a = 0; a < D.side; a++) for (let b = 0; b < D.side; b++) { ctx.fillStyle = PG.mix(C.surface, C.ink, Math.max(0, Math.min(1, v[a * D.side + b]))); ctx.fillRect(cx - s / 2 + b * q, y + a * q, q + 0.5, q + 0.5); } ctx.strokeStyle = C.line; ctx.strokeRect(cx - s / 2, y, s, s); }
        else if (D.ids) { for (let a = 0; a < 6; a++) { const t = v[a]; PG.text(ctx, NET.WORDS[t], cx, y + 8 + a * (s < 90 ? 13 : 14.5), { C, size: 11.5, align: 'center', bold: t > 0 && t <= 50, color: t > 0 && t <= 25 ? C.orange : t > 25 && t <= 50 ? C.teal : C.ink2 }); } }
        else if (D.links) { const S = D.links[id], N = 12, R = s / 2 - 6, pt = a => [cx + R * Math.cos(2 * Math.PI * a / N), y + s / 2 + R * Math.sin(2 * Math.PI * a / N)]; for (let a = 0; a < N; a++) for (let b = 0; b < a; b++) if (S[a * N + b] > 0) { ctx.beginPath(); ctx.moveTo(...pt(a)); ctx.lineTo(...pt(b)); ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.3; ctx.stroke(); } for (let a = 0; a < N; a++) { let e = 0; for (let b = 1; b < 4; b++) if (v[a * 4 + b] > v[a * 4 + e]) e = b; ctx.beginPath(); ctx.arc(...pt(a), 5, 0, 7); ctx.fillStyle = [C.slate, C.blue, C.rose, C.gold][e]; ctx.fill(); } }
        else if (D.T) [C.blue, C.orange, C.green].forEach((c, ch) => { ctx.beginPath(); for (let t = 0; t < 32; t++) { const X = cx - s / 2 + s * t / 31, Y = y + s * (0.18 + 0.32 * ch) - v[t * 3 + ch] * s * 0.055; t ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); } ctx.strokeStyle = c; ctx.lineWidth = 1.7; ctx.stroke(); });
        else { const m = Math.min(13, v.length), q = s / m; for (let a = 0; a < m; a++) { const z = Math.max(-2.2, Math.min(2.2, v[a])), H = Math.abs(z) / 2.2 * s / 2; ctx.fillStyle = z > 0 ? C.orange : C.blue; ctx.fillRect(cx - s / 2 + a * q, z > 0 ? y + s / 2 - H : y + s / 2, Math.max(1.5, q - 1.5), H); } }
        PG.text(ctx, name(D.y[id]), cx, h - 31, { C, size: 11.5, align: 'center', bold: true }); PG.text(ctx, P1 ? (ok ? '✓ ' : '✗ ') + name(k) : '', cx, h - 14, { C, size: 11.5, align: 'center', bold: true, color: ok ? C.good : C.warn });
      });
    }

    // 5 Take away
    const tb = PG.el(panel.take, 'div', 'nd-bar'), code = PG.el(panel.take, 'pre', 'nd-code'), sum = PG.el(panel.take, 'table', 'nd-sum');
    const seg = PG.ui.seg(tb, { options: [['net', 'The network'], ['opt', 'Loss and optimizer'], ['loop', 'Training loop']], value: 'net', onChange: v => { st.part = v; paintTake(); } });
    const copy = (e, text) => { const ok = t => { const o = e.dataset.o || (e.dataset.o = e.textContent); e.textContent = t; setTimeout(() => (e.textContent = o), 1500); }; const old = () => { const t = document.createElement('textarea'); t.value = text; t.style.cssText = 'position:fixed;opacity:0'; document.body.appendChild(t); t.select(); const r = document.execCommand('copy'); t.remove(); ok(r ? 'Copied' : 'Select and copy by hand'); }; navigator.clipboard && navigator.clipboard.writeText ? navigator.clipboard.writeText(text).then(() => ok('Copied'), old) : old(); };
    PG.ui.buttons(tb, [{ label: 'Copy all the code', primary: true, onClick: e => copy(e, A.toTorch(st.a, st.d) || '') }, { label: 'Copy the summary', onClick: e => copy(e, A.summary(st.a, st.d).map(r => r.join(': ')).join('\n')) }]);
    const paintCode = t => t.split('\n').map(l => { const m = /^((?:[^"#]|"[^"]*")*)(#.*)?$/.exec(l), a = m ? m[1] : l; return `<span class="l">${a.split(/("[^"]*")/).map(p => (p[0] === '"' ? `<span class="s">${esc(p)}</span>` : esc(p).replace(/\b(import|from|class|def|return|for|in|if|not|with|else|break|True|False|None|lambda)\b/g, '<span class="k">$1</span>'))).join('')}${m && m[2] ? `<span class="c">${esc(m[2])}</span>` : ''}</span>`; }).join('');
    function paintTake() {
      const t = A.toTorch(st.a, st.d), p = t ? t.trimEnd().split(/\n+(?=model = Net)|\n+(?=# train_loader)/) : null;
      code.innerHTML = p ? paintCode(p[{ net: 0, opt: 1, loop: 2 }[st.part]]) : '<span class="l">The shapes do not fit yet. Press a repair button under Check, and the code appears here.</span>'; seg.set(st.part, true);
      sum.innerHTML = '<tbody>' + A.summary(st.a, st.d).map(([a, b]) => `<tr><th scope="row">${a}</th><td>${esc(b)}</td></tr>`).join('') + '</tbody>';
    }

    /* ---------- the Inspector ---------- */
    const SRT = x => `<b style="color:color-mix(in srgb,var(--p-${A.SORTS[x.sort][1]}) 75%,var(--ink))">${A.SORTS[x.sort][0]}.</b>`;
    const cardOf = (x, more) => ({ kicker: esc(x.title), color: pc(x.part === 'verdict' ? LV[x.level] : x.color), title: esc(x.value), body: `<p>${esc(x.why)}</p><p><b>Instead:</b> ${esc(x.alt)}</p>${more || ''}`, rows: x.from.map(id => [esc(A.QUESTIONS.find(q => q.id === id).q), esc(A.answerText(id, st.a))]), foot: `${SRT(x)} ${x.sort === 'thumb' ? 'It is a good start, not a law. Check it on validation data.' : x.sort === 'habit' ? 'Many people start here, and it usually works.' : 'It holds for every data set.'} ${lec(x.notes)}` });
    const TOT = [
      c => ({ title: `${num(c.params)} weights`, body: '<p>Every number the network can learn. Add up the weights of all layers.</p>', tex: c.rows.filter(x => x.p + x.frozen > 0).length < 6 ? [c.rows.filter(x => x.p + x.frozen > 0).map(x => A.tnum(x.p + x.frozen)).join(' + ') + ` = ${A.tnum(c.params)}`] : null, rows: [['Trainable', num(c.trainable)], ['Frozen', num(c.frozen)], ['Training examples', num(c.r.train)], ['Trainable weights per example', F(c.trainable / c.r.train, c.trainable / c.r.train < 10 ? 2 : 0)]], n: '6.2' }),
      c => ({ title: `${num(c.macs)} multiply-adds`, body: '<p>One multiply-add is one weight times one input, added to a sum. This is the work for one example, and it decides how fast the network answers.</p>', rows: [['Most work in', (x => (x.t === 'out' ? 'the output layer' : A.LAYERS[x.t].short(x.L)))(c.rows.reduce((a, b) => (b.m > a.m ? b : a)))], ['For 1,000 examples', A.human(1000 * c.macs)]], n: '9.9' }),
      c => ({ title: `${A.bytes(c.mem)} for the weights`, body: '<p>A 32-bit number takes 4 bytes. Rounded to 8 bits, it takes 1.</p>', tex: `${A.tnum(c.params)} \\cdot 4 = ${A.tnum(c.mem)} \\text{ bytes}`, rows: [['With 8-bit numbers', A.bytes(c.mem8)], ['Working memory, 8-bit', A.bytes(c.peak)]], n: '9.9' }),
      c => ({ title: `At least ${A.bytes(c.trainMem)} to train`, body: `<p>Training keeps more than the weights: a gradient for each trainable weight, ${c.state ? `${c.state} running average${c.state > 1 ? 's' : ''} for ${A.OPTS[st.d.op]},` : 'no running averages for SGD,'} and the output of every layer for every example of the batch.</p>`, tex: `4\\,(${A.tnum(c.params)} + ${1 + c.state} \\cdot ${A.tnum(c.trainable)} + ${st.d.bs} \\cdot ${A.tnum(c.kept)})`, rows: [['Weights', A.bytes(c.mem)], ['Gradients and averages', A.bytes(4 * c.trainable * (1 + c.state))], ['Layer outputs, whole batch', A.bytes(4 * st.d.bs * c.kept)], ['Steps per epoch', num(c.steps)]], n: '7.2' })
    ];
    const BASES = { const: 'It gives the same answer every time. Every model must beat it.', naive: 'It repeats the last value it saw.', season: 'It repeats what happened one season earlier.', nb: 'It counts how often each word appears in each class, and ignores the order.', linear: 'It has one weight per input column and no hidden layer.', trees: '100 small decision trees, each one repairing the errors of the ones before.' };
    const insp = PG.inspector(L.insp, {
      idle: () => ({ kicker: 'Neural network designer', title: esc(A.familyName(st.d)), color: 'var(--maroon-ink)', body: `<p>Start with <b>Ask</b>. Each answer changes the design at once. Then follow the tabs to the code.</p><p>Point at a question, a card or a block and this panel explains it. Click to keep the explanation.</p>`, rows: [['Layers', String(st.d.layers.length) + ' + output'], ['Weights', C0.ok ? num(C0.params) : 'shapes do not fit'], ['Things to check', String(lints.length)]], foot: 'The advice is a starting point. Three marks tell you how firm it is: follows from the math, common default, rule of thumb.' }),
      onPin: () => markCards(),
      explain(s) {
        const c = C0;
        if (s.kind === 'q') { const q = A.QUESTIONS.find(x => x.id === s.id), use = plan.cards.filter(x => x.from.includes(s.id)); return { kicker: 'Why this question?', color: `var(--p-${GC[q.group]})`, title: esc(q.q), body: use.length ? `<p>Your answer is <b>${esc(A.answerText(s.id, st.a))}</b>. It is a reason for these choices:</p>` : `<p>Your answer is <b>${esc(A.answerText(s.id, st.a))}</b>. With your other answers it does not decide a choice, but it can change the sizes.</p>`, rows: use.map(x => [esc(x.title), esc(x.value)]), foot: q.dk ? `Not sure? ${esc(q.dk.how)}` : 'Change the answer and watch the choices change.' }; }
        if (s.kind === 'card') return cardOf(plan.cards.find(x => x.part === s.id));
        if (s.kind === 'set') { const x = plan.cards.find(z => z.part === PART_OF[s.id]), list = A.CHOICES[s.id], val = v => (list ? list.find(z => z[0] === v)[1] : CHECKS.some(z => z[0] === s.id) ? (v ? 'on' : 'off') : num0(v)), name = SETS.concat(CHECKS).find(z => z[0] === s.id)[1]; return cardOf(x, `<p><b>${name}</b> is now ${esc(val(st.d[s.id]))}${st.d[s.id] !== plan.d[s.id] ? `; the proposal was ${esc(val(plan.d[s.id]))}` : ', as proposed'}.</p>`); }
        if (s.kind === 'lint') { const x = lints.find(z => z.id === s.id); return x ? { kicker: x.level === 'bad' ? 'Must be repaired' : 'Worth a look', color: x.level === 'bad' ? 'var(--p-rose)' : 'var(--p-gold)', title: esc(x.title), body: `<p>${esc(x.text)}</p><p><b>Repair:</b> ${esc(x.fix)}.</p>`, foot: lec(x.notes) } : { kicker: 'Check', color: 'var(--p-green)', title: 'Repaired', body: '<p>This finding is gone.</p>' }; }
        if (s.kind === 'tot') { if (!c.ok) return { kicker: 'This design', title: 'The shapes do not fit yet', body: '<p>Repair the marked block first. Then the lab can count.</p>' }; const x = TOT[s.id](c); return { kicker: 'This design', color: 'var(--p-blue)', title: x.title, body: x.body, tex: x.tex, rows: x.rows, foot: lec(x.n) }; }
        if (s.kind === 'ep' || s.kind === 'curve') { const o = s.kind === 'ep' && TR ? TR.hist.find(z => z.e === s.id) : null; return { kicker: 'Training', color: 'var(--p-teal)', title: o ? `After epoch ${o.e}` : 'Two curves to watch', body: '<p>The training loss is measured on examples the network learns from. The validation loss uses examples it never learns from. When the first keeps falling and the second rises, the network learns its examples by heart.</p>', rows: o ? [['Training loss', F(o.train, 3)], ['Validation loss', F(o.val, 3)], ['Learning rate', num0(+o.lr.toPrecision(2))]] : TR ? [['Best epoch', String(TR.bestEpoch)], ['Its validation loss', F(TR.best, 3)]] : null, foot: `One epoch is one pass over all training examples. The lab keeps the weights of the best epoch. ${lec('8.1')}` }; }
        const T = A.LAYERS, i = s.id;
        if (i < 0) return { kicker: 'Input', color: 'var(--p-slate)', title: `${A.shapeText(c.input)} numbers`, body: `<p>One example comes in as ${A.SHAPE_WORDS[c.input.k][0]}: ${A.SHAPE_WORDS[c.input.k][1]}.</p>`, rows: [['Numbers in all', num(A.size(c.input))]], foot: `${esc(plan.cards.find(x => x.part === 'input').why)} ${lec(plan.cards.find(x => x.part === 'input').notes)}` };
        const x = c.rows[i]; if (!x) return { kicker: 'Block', title: 'This block is gone', body: '<p>Click another block.</p>' };
        const out = x.t === 'out', Lr = T[x.t], color = out ? 'var(--maroon-ink)' : pc(Lr.color), kicker = out ? 'Output layer' : `Layer ${i + 1}`, title = out ? `${num(A.units(c.r, st.d))} output${A.units(c.r, st.d) > 1 ? 's' : ''}, ${esc(A.OUTS[st.d.ou])}` : esc(Lr.name);
        const about = out ? 'Turns the last features into the answer. Its size follows from your question.' : Lr.about, note = lec(out ? '6.4' : Lr.notes);
        if (x.err) return { kicker, color, title, body: `<p>${about}</p><p><b>It does not fit.</b> ${esc(x.err.msg)}</p>`, foot: note }; if (x.waiting) return { kicker, color, title, body: `<p>${about}</p><p>It waits until the block before it fits.</p>`, foot: note };
        return { kicker, color, title, body: `<p>${about}</p>` + (x.f ? '<p>Number of weights:</p>' : ''), tex: x.f ? [`${x.f[0]}`, `${x.f[1]} = ${A.tnum(x.base)}`] : null,
          rows: [['Shape in', A.shapeText(x.inp)], ['Shape out', A.shapeText(x.out)], ['Weights', num(x.p + x.frozen)]].concat(x.np ? [['of them for normalization', num(x.np)]] : [], x.frozen ? [['of them frozen', num(x.frozen)]] : [], [['Share of all weights', pct((x.p + x.frozen) / Math.max(1, c.params))], ['Multiply-adds', num(x.m)]], !out && A.hasAct(x.L) ? [['Then', A.NAME_ACT[st.d.act] === 'none' ? 'no activation' : A.NAME_ACT[st.d.act]]] : []), foot: note };
      }
    });

    /* ---------- one place for every change ---------- */
    const snap = () => JSON.stringify([st.a, st.d, st.scn, st.sv]);
    function change(f) { past.push(snap()); if (past.length > 60) past.shift(); f(); update(); }
    function undo() { if (!past.length) return; [st.a, st.d, st.scn, st.sv] = JSON.parse(past.pop()); st.sel = -1; kept = {}; insp.pin(null); update(); }
    function answer(id, v) { change(() => { st.a = A.tidy(Object.assign({}, st.a, { [id]: v })); st.d = A.propose(st.a).d; st.sel = -1; }); insp.pin({ kind: 'q', id }); }
    function paintLints() {
      back.btns[0].disabled = !past.length; back.btns[1].disabled = A.sameDesign(st.a, st.d, plan.d); const n = lints.length;
      box.innerHTML = n ? lints.slice(0, 3).map((x, i) => `<div class="nd-lint" style="--c:var(--p-${x.level === 'bad' ? 'rose' : 'gold'})"><button type="button" class="t" data-lint="${x.id}">${x.level === 'bad' ? '✗' : '!'} ${esc(x.title)}</button><button type="button" class="btn" data-fix="${i}">${esc(x.fix)}</button></div>`).join('') + (n > 3 ? `<p class="pg-note">And ${n - 3} more.</p>` : '') : '<div class="nd-lint" style="--c:var(--p-green)"><button type="button" class="t" data-lint="none">✓ Nothing to repair</button><p class="pg-note">The shapes fit, and the lab knows no rule that this design breaks.</p></div>';
    }
    function update() {
      stopAll(); TR = null; live = null; info = null; plan = A.propose(st.a); C0 = A.compute(st.a, st.d); lints = A.check(st.a, st.d); save();
      met.set(...(C0.ok ? [short(C0.params), short(C0.macs), A.bytes(C0.mem), A.bytes(C0.trainMem)] : ['–', '–', '–', '–'])); paintLints(); paintAsk(); paintPlan(); paintEdit(); paintTake(); sayTry(); drawTry(); insp.refresh();
    }
    const SK = A.QUESTIONS.map(q => q.id).concat('net', A.DKEYS);
    function save() {
      const o = Object.assign(A.toLink(st.a, st.d), { mx: st.step, seed: st.seed }), s = curS();
      if (s) { const m = PG.matchScenario(s, o, { set: A.scenarioSet, data: ['kind', 'goal'], keys: SK, cur: st.sv }); if (m == null) { st.scn = null; st.sv = -1; kept = {}; } else st.sv = m; }
      if (st.scn) { o.sn = st.scn; if (st.sv >= 0) o.sv = curS().variants[st.sv].key; }
      if (scBar) { scBar.paint(); paintResults(); } api.save(o);
    }
    function go(k) { st.step = k; bar.set(k); showStep(); save(); if (k === 'try') { sayTry(); drawTry(); } }
    function showStep() { STEPS.forEach(([k]) => { const on = k === st.step; panel[k].classList.toggle('on', on); panel[k].inert = !on; }); }

    /* ---------- scenarios ---------- */
    // the small line under a version: a score after training; for designs too large for this page, a size
    function line(i) {
      const s = curS(), k = i === st.sv && live ? live : kept[i] && kept[i].score, { a, d } = A.fromLink(A.scenarioSet(s, i)), none = s.key === 'scans' || s.key === 'chip';
      if (none) { const c = A.compute(a, d); return s.key === 'chip' ? A.bytes(c.mem8) : `${short(c.trainable)} to learn`; }
      if (A.trainable(a, d).why) return 'too large here';
      return !k ? 'not trained' : k.rmse != null ? `error ${F(k.rmse, 1)}` : d.me === 'ap' ? `recall ${Math.round(100 * k.recall)}%` : `${(100 * k.acc).toFixed(1)}% right`;
    }
    function paintResults() { if (scBar && curS()) scBar.results(line); }
    function apply(key, i) {
      const s = A.scenario(key); if (!s) return; past.push(snap()); if (st.scn !== key) { kept = {}; st.by = null; }
      Object.assign(st, A.fromLink(A.scenarioSet(s, i)), { scn: key, sv: i, sel: -1 }); insp.pin(null); update();
      const k = kept[i]; if (k && k.hist) { TR = k.T; live = k.score; drawTry(); insp.refresh(); paintResults(); }   // trained before: show that run
    }
    function compareAll() {   // every version from the same data and start, in small pieces; the version on the screen may be one that is too large
      const s = curS(); if (!s || cmpT) return; if (st.sv < 0) apply(s.key, 0); go('try'); stopAll(); kept = {}; TR = null; live = null; scBar.busy('Training…');
      const todo = s.variants.map((v, i) => { const q = A.fromLink(A.scenarioSet(s, i)); return { i, d: q.d, n: +q.a.n, t: A.trainable(q.a, q.d) }; }).filter(x => !x.t.why); let T = null, data = null, x = null;
      const f = () => {
        if (dead) return;
        if (!T) {
          x = todo.shift(); if (!x) { cmpT = 0; scBar.busy(''); drawTry(); insp.refresh(); return; }
          if (!data) data = D || NET.make(x.t.id, x.n, st.seed);
          T = NET.trainer({ steps: x.t.steps, data, d: x.d, seed: st.seed });
        }
        const t0 = performance.now(); while (performance.now() - t0 < 24 && T.step());
        if (T.done) { T.kept = true; kept[x.i] = { T, hist: T.hist, score: Object.assign(T.test(), { e: T.epoch }), name: s.variants[x.i].name }; if (x.i === st.sv) { TR = T; live = kept[x.i].score; } T = null; drawTry(); }
        cmpT = setTimeout(f, 0);
      };
      cmpT = setTimeout(f, 20);
    }
    const bar = PG.modes(body, STEPS, st.step, go);
    scBar = PG.scenarios(body, { list: A.SCENARIOS, state: () => ({ key: st.scn, v: st.sv }), pick: apply, leave() { stopAll(); st.scn = null; st.sv = -1; kept = {}; save(); drawTry(); },
      compare: s => (s.key === 'scans' || s.key === 'chip' ? '' : 'Train every version that fits into this page and compare the scores'), onCompare: compareAll,
      free: ['Your own problem: answer the questions, then follow the tabs. Or pick a ready-made problem with a few designs to compare.', 'Click a scenario again to get its settings back.'], changed: 'You changed the design. Click a version to go back to it.' });

    showStep(); update();
    const offR = PG.onResize(L.stage, () => { if (narrow() !== wasNarrow) paintEdit(); drawTry(); }), offT = PG.onTheme(() => { drawTry(); });
    api.about(ABOUT);
    return { destroy() { dead = true; stopAll(); clearTimeout(baseT); clearTimeout(scoreT); offR(); offT(); offP(); insp.destroy(); bar.destroy(); scBar.remove(); (body._pgOff || []).forEach(f => f()); body._pgOff = []; } };
  });

  const ABOUT = `<h2>How to use this lab</h2>
<p>You start with a problem, not with a network. The lab asks about your data, proposes a design, explains each choice and gives you the code.</p>
<ul><li><b>Ask.</b> Answer up to twelve questions. Where you are not sure, choose “I don’t know”: the lab says what it assumes and how you can find out. A gray place means that the question does not matter for you.</li>
<li><b>Proposal.</b> The banner says whether a neural network is a good first choice at all. Each card holds one choice, the reason, and the answers that led to it. Click a card for the other option and a link to the notes.</li>
<li><b>Edit.</b> Click a block to resize, move or remove it, and use the colored buttons to add one. The blue bar shows a block’s share of the weights, the orange bar its share of the work. A gold frame marks a setting that differs from the proposal.</li>
<li><b>Check.</b> The panel on the left lists mistakes and doubtful choices. Each one comes with a repair button. Undo takes back every change.</li>
<li><b>Try.</b> Press Train. The lab trains your design in the browser on built-in data of the same kind and compares it with simple models on test data. If a design is too large for a web page, the lab says so and shows only its sizes.</li>
<li><b>Take away.</b> PyTorch code for the design as it is now, with buttons to copy it, and a short summary.</li>
<li><b>Scenarios.</b> The bar above the lab holds eight ready-made problems, each with a few designs to compare. The <a href="#play-neural">Neural network lab</a> lets you look inside a small network while it trains. The <a href="#play-activation">Activation function lab</a> and the <a href="#play-loss">Loss function lab</a> show what those two choices do.</li></ul>
<h2>Things to try</h2>
<ul><li><b>Is a network worth it?</b> Open “House prices” and press “Compare all”. Which bar is shorter, the network or linear regression? Then set the number of examples to 100,000 in Ask and read the banner again.</li>
<li><b>One layer eats everything.</b> In “Tiny chip”, open “Flatten + dense” and look at the blue bars. Press the repair button. How many weights are left?</li>
<li><b>Break it.</b> Add a dense layer directly after a convolution. Read the message, then repair it in two ways: with Average and with Flatten. Which one needs fewer weights?</li>
<li><b>The wrong pair.</b> For a problem with several labels, set the output function to softmax. Why does the lab complain?</li>
<li><b>Accuracy can fool you.</b> In “Rare fraud”, press “Compare all” and judge by accuracy, then by recall. Which design would you use?</li>
<li><b>Your own project.</b> Answer the questions for data that you really have. Which card surprises you most? Ask what would have to change for the lab to choose the other option.</li></ul>
<h2>What is simplified</h2>
<p>The advice is a set of ${A.RULES.length} short rules, written for this course. Each one is marked: it follows from the math, it is a common default, or it is a rule of thumb. Real projects try several designs and keep what works on validation data.</p>
<p>The lab counts weights as PyTorch does. A multiply-add is counted once for every use of a weight. Activation functions, pooling, normalization and additions of a bias are left out. The training memory is a lower bound: libraries need more. The budgets of the example phone and chip are made up for this lab.</p>
<p>The Try step uses built-in data, not yours, so its scores say nothing about your problem. Input and output take the sizes of the built-in data, and images are 8 × 8 pixels. It trains one network from one random start; another start gives slightly different numbers. The built-in trainer has no residual blocks, transformer blocks or pretrained networks.</p>
<p>A design has at most ${A.MAX_LAYERS} layers in one row, and all hidden layers share one activation function, one kind of normalization and one dropout rate.</p>
<h2>References</h2>
<ul><li>C. M. Bishop and H. Bishop, Deep Learning: Foundations and Concepts, Springer, 2024.</li>
<li>I. Goodfellow, Y. Bengio and A. Courville, <a href="https://www.deeplearningbook.org/" target="_blank" rel="noopener">Deep Learning</a>, MIT Press, 2016. Chapter 11 is about practical choices.</li>
<li>L. Grinsztajn, E. Oyallon and G. Varoquaux, <a href="https://arxiv.org/abs/2207.08815" target="_blank" rel="noopener">Why do tree-based models still outperform deep learning on typical tabular data?</a>, Advances in Neural Information Processing Systems, 2022.</li>
<li>K. He, X. Zhang, S. Ren and J. Sun, <a href="https://arxiv.org/abs/1512.03385" target="_blank" rel="noopener">Deep residual learning for image recognition</a>, Conference on Computer Vision and Pattern Recognition, 2016. ResNet-18 and ResNet-50.</li>
<li>A. Howard et al., <a href="https://arxiv.org/abs/1905.02244" target="_blank" rel="noopener">Searching for MobileNetV3</a>, International Conference on Computer Vision, 2019.</li>
<li>V. Sanh, L. Debut, J. Chaumond and T. Wolf, <a href="https://arxiv.org/abs/1910.01108" target="_blank" rel="noopener">DistilBERT, a distilled version of BERT</a>, arXiv, 2019.</li>
<li>T. N. Kipf and M. Welling, <a href="https://arxiv.org/abs/1609.02907" target="_blank" rel="noopener">Semi-supervised classification with graph convolutional networks</a>, International Conference on Learning Representations, 2017.</li>
<li>W. Wolberg, O. Mangasarian, N. Street and W. Street, <a href="https://doi.org/10.24432/C5DW2B" target="_blank" rel="noopener">Breast Cancer Wisconsin (Diagnostic)</a>, UCI Machine Learning Repository, 1993, CC BY 4.0.</li>
<li>S. Aeberhard and M. Forina, <a href="https://doi.org/10.24432/C5PC7J" target="_blank" rel="noopener">Wine</a>, UCI Machine Learning Repository, 1992, CC BY 4.0.</li>
<li>E. Alpaydin and C. Kaynak, <a href="https://doi.org/10.24432/C50P49" target="_blank" rel="noopener">Optical Recognition of Handwritten Digits</a>, UCI Machine Learning Repository, 1998, CC BY 4.0.</li></ul>`;
})();
