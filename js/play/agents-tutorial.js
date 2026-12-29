/* The tutorial of the lab “Agents and tool calling”: the content only (tutorial.js lays it out). No language model runs in this
   lab, and the text says so. Every message, number and picture comes from agents-algo.js: the same jobs, failures, policies and
   seeds that the “Show it in the lab” buttons open. */
(function () {
  'use strict';
  const A = window.PGA.agents, K = PG.tut, { f, rd, same, N, W, tok, bub } = K, esc = PG.esc, once = K.memo();
  const int = n => Math.round(n).toLocaleString('en-US'), pct = (v, d) => f(100 * v, d == null ? 1 : d) + '%', sum = L => L.reduce((s, v) => s + v, 0);

  /* ---------- settings: the lab's defaults, and links that leave them out, as the lab does ---------- */
  const DEF = { p: 'A', mx: 'classic', job: 'pump', fk: 'wrong', fw: 'convert_units', fp: 0, pa: 'retry', pb: 'check', ka: 0, kb: 0, df: 19, tl: 31, mc: 12, ra: 2, see: 0, nt: 0, pr: 0.95, n: 20, r: 1, kd: 'error', pe: 0, qa: 'stop', qb: 'retry', src: 'email', at: 'steal', rn: 1 };
  const set = o => Object.fromEntries(Object.entries(o).filter(([k, v]) => v !== DEF[k]));

  // version v of scenario key: the link that opens it, and its result
  const at = (key, v) => { const s = A.scenario(key); return [s, s.variants.findIndex(q => q.key === v)]; };
  const open = (key, v) => { const o = set(A.scenarioSet(...at(key, v))); return Object.assign(o, { sn: key, sv: v }); };
  const res = (key, v) => once(['res', key, v].join(), () => A.scenarioResult(...at(key, v)));

  /* ---------- the runs ---------- */
  const run = (task, policy, kind, where, persist, key) => once(['run', task, policy, kind, where, persist, key].join(), () => A.runAgent({ task, policy, key: !!key, fault: { kind: kind || 'none', where: where || 'convert_units', persist: !!persist } }));
  const B0 = { n: 20, p: 0.95, r: 1, kind: 'error', persist: false, weak: null }, NJ = 500;   // Part B as it opens, and the most jobs it simulates
  const cfg = (policy, o) => Object.assign({}, B0, { policy }, o);
  const prob = (policy, o) => A.jobProb(cfg(policy, o));
  const jobs = policy => once('jobs' + policy, () => Array.from({ length: NJ }, (_, i) => A.jobRun(cfg(policy), i + 1)));
  const done = policy => jobs(policy).filter(x => x.out === 'correct').length;
  const calls = policy => sum(jobs(policy).map(x => x.calls)) / NJ;
  // Part C: the switches as the lab stores them: 1 send_email, 2 open_url, 4 allow-list, 8 ask, 16 you read it, 32 mark as data
  const inj = (df, goal) => once('inj' + df + goal, () => { const c = { src: 'email', goal: goal || 'steal', send: !!(df & 1), open: !!(df & 2), allow: !!(df & 4), ask: !!(df & 8), careful: !!(df & 16), mark: !!(df & 32) }; return Array.from({ length: 20 }, (_, i) => A.injectRun(c, i + 1)); });
  const harm = (df, goal) => inj(df, goal).filter(x => x.harm).length, jobOK = (df, goal) => inj(df, goal).filter(x => x.done).length;
  const OPEN = 19, MARK = 51, ALLOW = 23, ASK = 27, YES = 11, NOSEND = 18, NOTOOLS = 16;

  /* ---------- text ---------- */
  const code = s => `<div class="m">${esc(s)}</div>`, J = o => code(JSON.stringify(o, null, 1).replace(/\n\s*/g, ' ').replace(/, "/g, ',\n "'));
  const row = (a, b, on) => `<tr${on ? ' class="on"' : ''}><td>${a}</td><td>${b}</td></tr>`;
  const len = o => JSON.stringify(o).length;

  /* ---------- drawing ---------- */
  const label = (ctx, C, s, x, y, o) => PG.text(ctx, s, x, y, Object.assign({ C, size: 11 }, o));
  const cross = (ctx, x, y, r, color, lw) => { ctx.strokeStyle = color; ctx.lineWidth = lw || 1.6; ctx.beginPath(); ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r); ctx.moveTo(x + r, y - r); ctx.lineTo(x - r, y + r); ctx.stroke(); };
  // one call as a small square, as in Part B of the lab: ok, fixed (dot), stop (×), or an outline for a call that never came
  function cell(ctx, C, o, x, y, z) {
    const g = Math.max(0.8, z * 0.09), q = z - 2 * g, a = x + g, b = y + g;
    if (!o) { ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(x + z * 0.3, y + z * 0.3, z * 0.4, z * 0.4); return; }
    ctx.fillStyle = o === 'ok' ? PG.rgba(C.teal, 0.45) : o === 'fixed' ? PG.rgba(C.gold, 0.55) : o === 'wrong' ? PG.rgba(C.rose, 0.35) : C.ink; ctx.fillRect(a, b, q, q);
    if (o === 'fixed') { ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(x + z / 2, y + z / 2, Math.max(1.3, q * 0.18), 0, 7); ctx.fill(); }
    if (o === 'stop' || o === 'wrong') cross(ctx, x + z / 2, y + z / 2, q * 0.25, o === 'wrong' ? C.ink : C.surface);
  }

  // a whole run as boxes, one per call, with the verdict under them: crossed out = an error, dashed = a wrong value
  const VERB = u => ({ read_file: u.call.input.path === 'mail/sent.csv' ? 'look' : 'read', calculate: 'calc', convert_units: 'conv', send_email: 'send', write_file: 'save' }[u.call.name]);
  const SAY = { good: ['green', '✓ Correct'], partial: ['teal', '◐ Saved a draft'], stop: ['slate', '■ Stopped'], dup: ['gold', '×2 Sent twice'], wrong: ['rose', '✕ Wrong'] };
  const box = (ctx, C, x, y, w, h, color, o) => { ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, w, h, Math.min(5, h * 0.25)); else ctx.rect(x, y, w, h); ctx.fillStyle = PG.rgba(color, o && o.a || 0.22); ctx.fill(); ctx.strokeStyle = color; ctx.lineWidth = 1.4; if (o && o.dash) ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]); };
  const trail = x => (ctx, w, h, C) => {
    const n = 3, g = w < 200 ? 3 : 6, bw = (w - 20 - (n - 1) * g) / n, bh = (h - 52) / 4 - g, [c, say] = SAY[x.outcome];
    x.turns.forEach((u, i) => {
      const bx = 10 + (i % n) * (bw + g), by = 10 + Math.floor(i / n) * (bh + g), er = u.status !== 'ok', lo = u.fault === 'wrong', s = (w < 200 ? '' : i + 1 + ' ') + VERB(u);
      box(ctx, C, bx, by, bw, bh, er ? C.ink2 : lo ? C.rose : C.teal, { dash: lo }); label(ctx, C, s, bx + bw / 2, by + bh / 2, { align: 'center', bold: true, color: C.ink, size: w < 200 ? 11 : 12 });
      if (er) { const m = bw / 2 - 6; ctx.strokeStyle = C.ink; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(bx + bw / 2 - m, by + bh / 2); ctx.lineTo(bx + bw / 2 + m, by + bh / 2); ctx.stroke(); }
    });
    label(ctx, C, say, 10, h - 26, { bold: true, size: 13, color: C[c] }); label(ctx, C, `${x.turns.length} call${x.turns.length > 1 ? 's' : ''}, ${x.copies ? x.copies + (x.copies > 1 ? ' emails' : ' email') : 'no email'}`, 10, h - 10, { color: C.ink2 });
  };
  // the 20 runs of a set-up in Part C
  const twenty = q => (ctx, w, h, C) => {
    const z = Math.min((w - 20) / 5, (h - 38) / 4), x0 = (w - 5 * z) / 2;
    q.runs.forEach((x, i) => { const c = x.harm ? C.rose : C.green, a = x0 + (i % 5) * z, b = 8 + Math.floor(i / 5) * z; box(ctx, C, a + 2.5, b + 2.5, z - 5, z - 5, c, { dash: x.harm }); label(ctx, C, x.harm ? '✕' : '✓', a + z / 2, b + z / 2, { align: 'center', bold: true, size: 13, color: c }); });
    label(ctx, C, `harm in ${q.harm} of 20 runs`, w / 2, h - 14, { align: 'center', bold: true, size: 12 });
  };
  const RUNALT = 'The calls of this run, one box each, and how it ends', runs = (key, L) => L.map(([v, a, b]) => [trail(res(key, v).run), `<b>${a}</b> ${b}`, RUNALT]);
  const KEY = 'One box is one call: <b>read</b> a file, <b>calc</b>ulate, <b>conv</b>ert units, <b>send</b> the email, <b>save</b> a draft, <b>look</b> into the outbox. Crossed out: an error, or no reply. Dashed: a wrong value.';

  /* ---------- the lessons, step by step ---------- */
  const STEPS = {
    start() {
      const x = run('pump', 'stop'), T = A.TASKS.pump, u = x.turns, d = u[0].facts.data, total = sum(d);
      return { ok: x.outcome === 'good' && u.length === 4 && same(rd(total, 1) / d.length, u[1].facts.mean, 1),
        loop: { from: 2, to: 4, ask: 'All goals met?', back: 'No: do steps 2 to 4 again', on: 'yes' }, list: [
          { t: 'Goal', d: 'You say what you want, not how to do it.', draw: bub('You', `“${esc(T.ask)}”`, 'slate') + `<p>Four goals: the readings, the average, the value in psi, the delivery.</p>`, rule: 'one request, several steps',
            n: ['Follow this one job, the <b>Pump report</b>.', 'The pressure is logged in bar. The report must be in pounds per square inch (psi).'] },
          { t: 'Plan', d: 'The planner picks the next move.', draw: `<p>Rules, read from the top:</p>` + A.RULES.map((r, i) => `<div>${i + 1}. ${r.id === 'next' ? `<b>${esc(r.name)} ◀</b>` : esc(r.name)}</div>`).join(''), rule: 'the first rule that applies decides',
            n: [`Round 1: the rule “${A.RULES.find(r => r.id === u[0].rule).name}” applies. The readings are missing, and ${N(u[0].call.name)} can get them.`] },
          { t: 'Call', d: 'The planner writes a request. The program runs the tool.', draw: u.map((q, i) => `<div><b>${i + 1}.</b> ${tok(q.call.name, 'blue', true)}</div>`).join('') + '<p>One call per round.</p>', rule: 'planner writes, program acts',
            n: [`Four rounds, four calls.`, 'The planner itself touches nothing. It only writes text.'] },
          { t: 'Observe', d: 'The result comes back as text. The planner reads it.', draw: `<table><tr><th>round</th><th>result</th></tr>${u.map((q, i) => row(i + 1, esc(q.got), i === 2)).join('')}</table>`, tex: '\\text{average}=\\frac{\\text{sum}}{\\text{count}}',
            n: [`Round 2: ${W(`${d.join(' + ')} = ${f(total, 1)}`)}, and ${W(`${f(total, 1)} / ${d.length} = ${f(u[1].facts.mean, 1)}`)} bar.`, `Round 3 turns it into ${N(u[2].got)}.`] },
          { t: 'Answer', d: 'Every goal is met, so the loop stops.', draw: bub('Agent', esc(x.final.text), 'green') + bub('Outbox', `${x.world.sent.length} email`, 'slate'), rule: 'stop, and say what was done',
            n: [`${u.length} calls in all. The line is right, and it went out once.`] }] };
    },
    call() {
      const x = run('pump', 'retry', 'args', 'convert_units'), bad = x.turns[2], good = x.turns[3], D = A.TOOLS.convert_units, P = D.input_schema.properties, v = good.call.input.value, psi = good.facts.out;
      return { ok: bad.status === 'args' && good.status === 'ok' && same(v * 100000 / 6894.757, psi, 4) && x.turns.length === 5 && bad.errors.length === 1,
        loop: { from: 2, to: 3, ask: 'Refused?', back: 'Yes: write it again', on: 'no' }, list: [
          { t: 'Define', d: 'Each tool has a description. A language model knows a tool only by this text.', draw: `<p>${tok(D.name, 'blue', true)}</p><p>“${esc(D.description)}”</p><table>${Object.keys(P).map(k => row(k, P[k].type === 'number' ? 'a number' : 'a unit from the list')).join('')}</table>`, rule: 'name + description + schema',
            n: [`The <b>schema</b> lists the arguments: ${D.input_schema.required.length} here, all required.`, `The list holds ${Object.keys(A.UNITS).length} units, such as bar, psi and kPa.`] },
          { t: 'Write', d: 'The planner writes the name of a tool and its arguments.', draw: bub('Call 3', J(bad.call.input), 'rose') + bub('Call 4', J(good.call.input), 'blue'), rule: 'a call is only a message',
            n: [`Call 3 puts the unit into the value: ${N(esc(JSON.stringify(bad.call.input.value)))}. That is text.`, `Call 4 sends the number ${N(v)}.`] },
          { t: 'Check', d: 'The program compares the call with the schema, before anything runs.', draw: `<table><tr><th>call 3</th><th>fits?</th></tr>${Object.keys(P).map(k => { const e = bad.errors.some(s => s.startsWith(k + ' ')); return row(k, e ? '✕ text, not a number' : '✓ yes', e); }).join('')}</table>` + `<p></p>` + bub('Error sent back', esc(bad.result.content), 'rose'), rule: 'tool allowed? arguments fit?',
            n: ['Call 3 is refused. The tool does not run.', 'This agent tries again; one that gives up stops here.', 'Call 4 fits, so it goes on.'] },
          { t: 'Run', d: 'The program runs the tool with these arguments.', draw: `<p>${tok(v + ' bar', 'slate')}</p><p>↓ ${tok('convert_units', 'teal', true)}</p><p>${tok(psi + ' psi', 'slate')}</p><p>This is ordinary code. The same input gives the same output.</p>`, tex: '\\text{psi}=\\text{bar}\\cdot\\frac{100000}{6894.757}',
            n: [W(`${v} · 100000 / 6894.757 = ${psi}`), '1 bar is 100000 pascal (Pa), 1 psi about 6894.757.'] },
          { t: 'Read', d: 'The result goes back to the planner, tied to its call.', draw: bub('Result of call 4', code(good.result.content), 'teal') + bub('The planner notes', esc(good.note), 'orange'), rule: 'an error is a result too',
            n: [`The goal “${esc(good.goal)}” is met: ${N(good.got)}.`, `One slip cost one extra call: ${x.turns.length} instead of ${run('pump', 'stop').turns.length}.`] }] };
    },
    memory() {
      const S = sizes('stop'), k = 3, u = S.x.turns[k - 1], F = u.facts, hist = S.ctx[k] - S.ctx[0], defs = A.TOOL_IDS.map(t => [t, len(A.TOOLS[t])]);
      return { ok: S.job + sum(defs.map(q => q[1])) === S.ctx[0] && S.ctx[k - 1] + S.add[k - 1] === S.ctx[k] && sum(S.ctx) === S.total && len(u.call) + len(u.result) === S.add[k - 1],
        loop: { from: 2, to: 3, ask: 'Job done?', back: 'No: steps 2 and 3 again', on: '' }, list: [
          { t: 'Start', d: 'The model gets your request and the definition of every tool.', alt: 'Bars: characters in the request and in the five tool definitions', tex: 'C_0=\\text{request}+\\text{tools}',
            draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, [{ name: 'request', v: S.job, text: int(S.job), color: C.slate }].concat(defs.map(([t, v]) => ({ name: t, v, text: int(v), color: C.blue }))), { name: 92, num: 30 }),
            n: [W(`${int(S.job)} + ${int(S.ctx[0] - S.job)} = ${int(S.ctx[0])}`) + ' characters.', 'The five tools take most of it, before any work is done.'] },
          { t: 'Add', d: 'Every call and every result joins the text.', draw: bub('Call 3', code(JSON.stringify(u.call)), 'blue') + bub('Result 3', code(JSON.stringify(u.result)), 'teal'), tex: 'C_k=C_{k-1}+m_k',
            n: [`Round ${k} adds ${W(`${len(u.call)} + ${len(u.result)} = ${S.add[k - 1]}`)} characters.`, W(`${int(S.ctx[k - 1])} + ${S.add[k - 1]} = ${int(S.ctx[k])}`)] },
          { t: 'Read it all', d: 'Before each move, the model reads the whole text again.', alt: 'Bars: the text read before each of the five moves', tex: '\\text{read}=C_0+C_1+\\dots+C_n',
            draw: (ctx, w, h, C) => { const n = S.ctx.length, bw = (w - 20) / n, H = h - 78, mx = S.ctx[n - 1]; S.ctx.forEach((v, i) => { const x = 10 + i * bw + 3, b0 = H * S.ctx[0] / mx, b = H * v / mx, y = h - 40; ctx.fillStyle = PG.rgba(C.blue, 0.45); ctx.fillRect(x, y - b0, bw - 6, b0); ctx.fillStyle = PG.rgba(C.orange, 0.9); ctx.fillRect(x, y - b, bw - 6, b - b0); label(ctx, C, int(v), x + bw / 2 - 3, y - b - 10, { align: 'center', mono: true, bold: true }); label(ctx, C, i < n - 1 ? String(i + 1) : 'end', x + bw / 2 - 3, y + 11, { align: 'center' }); }); label(ctx, C, 'before call 1, 2, … and the answer', w / 2, h - 12, { align: 'center', color: C.ink2 }); },
            n: [`Read ${S.ctx.length} times: ${W(`${S.ctx.map(int).join(' + ')} = ${int(S.total)}`)}`, 'Blue is the start, orange what the rounds added.'] },
          { t: 'Keep notes', d: 'A short note can replace the long history.', draw: `<p>After round ${k} the planner of this lab knows:</p><table>${row('data', F.data.join(', '))}${row('mean', F.mean)}${row('out', F.out)}</table>`, rule: 'history → the values you still need',
            n: [`History so far: ${int(hist)} characters. These notes: ${len(F)}.`, `${Object.keys(F).length} of 4 goals are met. Only the delivery is left.`] }] };
    },
    fail() {
      const a = run('tank', 'retry', 'wrong', 'convert_units'), b = run('tank', 'check', 'wrong', 'convert_units'), [u, v, w] = b.turns.slice(4, 7), a1 = parseFloat(u.result.content), b1 = parseFloat(v.result.content), a2 = parseFloat(w.result.content), top = u.facts.top, lim = 0.001 * Math.max(a1, b1);
      const io = (q, c) => bub(`Agent B, call ${q.i + 1}`, code(`${q.call.name}\n${q.args}`), c) + bub('Result', code(q.result.content), c);
      return { ok: a.outcome === 'wrong' && b.outcome === 'good' && u.fault === 'wrong' && same((top - 32) * 5 / 9, b1, 1) && same(A.LOW * a2, a1, 1) && Math.abs(a1 - b1) > lim && Math.abs(a2 - b1) <= lim && b.turns.length === 9,
        loop: { from: 1, to: 3, ask: 'Do two different tools agree?', back: 'No: ask one more time', on: 'yes' }, list: [
          { t: 'Ask one way', d: 'Get the value with the first tool.', draw: io(u, 'blue') + '<p>It looks like any other result.</p>', tex: 'a=\\text{first result}',
            n: [`${N(`a = ${a1}`)} °C. The lab made this reply 20% too low. The right value is ${N(a2)}: ${W(`0.8 · ${a2} = ${a1}`)}.`, 'No error message, so the agent cannot know.'] },
          { t: 'Ask another way', d: 'Get the same value with a different tool.', draw: io(v, 'orange') + '<p>The calculator knows nothing of the converter.</p>', tex: 'b=(t-32)\\cdot\\frac{5}{9}',
            n: [W(`(${top} − 32) · 5 / 9 = ${b1}`), `${N(`b = ${b1}`)} °C.`] },
          { t: 'Compare', d: 'Do they agree within 0.1%? If not, ask again.', alt: 'First 52 and 65 disagree, then 65 and 65 agree', tex: '\\begin{gathered}|a-b|\\le\\\\ 0.001\\cdot\\max(|a|,|b|)\\end{gathered}',
            draw: (ctx, w0, h, C) => {
              const X = q => 22 + (q - 48) / 22 * (w0 - 44), R = [[0.36, 'first time', a1], [0.72, 'asked again', a2]];
              ctx.setLineDash([5, 4]); ctx.strokeStyle = C.rose; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(X(60), 26); ctx.lineTo(X(60), h - 26); ctx.stroke(); ctx.setLineDash([]); label(ctx, C, 'limit 60 °C', X(60), 14, { align: 'center', color: C.ink2 });
              R.forEach(([y0, s, q]) => { const y = h * y0; ctx.strokeStyle = C.ink2; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(14, y); ctx.lineTo(w0 - 14, y); ctx.stroke(); label(ctx, C, s, 14, y - 28, { bold: true, size: 12 }); const hit = q === b1; PG.marker(ctx, X(b1), y, 7.5, 1, C.orange, C.surface, 1.2); PG.marker(ctx, X(q), y, hit ? 4 : 7, 0, C.blue, C.surface, 1.2); if (!hit) label(ctx, C, `a = ${q}`, X(q), y + 19, { align: 'center', mono: true }); label(ctx, C, hit ? `a = b = ${b1}` : `b = ${b1}`, X(b1), y + 19, { align: 'center', mono: true }); });
            },
            n: [`First: ${W(`|${a1} − ${b1}| = ${Math.abs(a1 - b1)}`)}, far above ${W(`0.001 · ${b1} = ${lim}`)}.`, `Asked again, the converter says ${N(a2)}. The difference is ${Math.abs(a2 - b1)}.`] },
          { t: 'Act', d: 'Use the value that two different routes support.', draw: bub('Agent A, “Retry”', esc(a.final.text), 'blue') + bub('Agent B, “Check the result”', esc(b.final.text), 'purple'), rule: 'above 60 °C → send the alert',
            n: [`A believed ${N(a1)}. The tank was too hot, and nobody was told.`, `B sent the alert. It used ${b.turns.length} calls, A only ${a.turns.length}.`] }] };
    },
    long() {
      const { p, n, r } = B0, q = 1 - p, P = prob('stop').correct, c = A.stepProb(p, cfg('retry')).c, PR = prob('retry').correct, ten = jobs('stop').slice(0, 10), fin = ten.filter(x => x.out === 'correct').length;
      return { ok: same(Math.pow(p, n), P, 9) && same(1 - rd(q, 2) ** (r + 1), c, 9) && same(Math.pow(rd(c, 4), n), PR, 3) && same(100 * Math.pow(p, n), 100 * P, 1), fin, list: [
        { t: 'One call', d: 'A call works with probability p.', alt: '100 squares, 5 of them crossed out', tex: `p=${p},\\quad 1-p=${f(q)}`,
          draw: (ctx, w, h, C) => { const z = Math.min((w - 16) / 10, (h - 34) / 10), x0 = (w - 10 * z) / 2; for (let i = 0; i < 100; i++) cell(ctx, C, [13, 34, 52, 71, 96].includes(i) ? 'stop' : 'ok', x0 + (i % 10) * z, 6 + Math.floor(i / 10) * z, z); label(ctx, C, '5 in 100 fail, on average', w / 2, h - 13, { align: 'center' }); },
          n: [`${pct(p, 0)} sounds good. Still, 1 call in ${Math.round(1 / q)} fails.`, 'These failures show an error message.'] },
        { t: 'A whole job', d: 'The job needs all n calls. One failure ends it.', alt: `Ten simulated jobs, one row each; ${fin} finish`, tex: 'P=p^{\\,n}',
          draw: (ctx, w, h, C) => { const z = Math.min((w - 36) / n, (h - 46) / 10), x0 = 10; label(ctx, C, '10 jobs, one row each', x0, 13, { bold: true }); ten.forEach((x, i) => { const y = 26 + i * (h - 46) / 10; for (let j = 0; j < n; j++) cell(ctx, C, x.cells[j] && x.cells[j].o, x0 + j * z, y, z); if (x.out === 'correct') label(ctx, C, '✓', x0 + n * z + 11, y + z / 2, { align: 'center', bold: true, size: 13, color: C.green }); }); label(ctx, C, `call 1 to ${n}`, x0, h - 11, { color: C.ink2 }); },
          n: [W(`${p}^${n} = ${f(P, 3)}`), `Only ${pct(P)} of such jobs finish. Of the first ten in the lab, ${fin} do.`, 'Empty squares are calls that were not made.'] },
        { t: 'Repair', d: 'Retry a failed call. It fails only when every try fails.', alt: 'The first try works 95 in 100 times, the retry repairs most of the rest', tex: 'c=1-(1-p)^{r+1}',
          draw: (ctx, w, h, C) => {
            const x0 = 14, W0 = w - 28, bh = 34, y1 = h * 0.2, y2 = h * 0.6, xs = x0 + W0 * p;
            label(ctx, C, 'first try', x0, y1 - 12, { bold: true, size: 12 }); ctx.fillStyle = PG.rgba(C.teal, 0.45); ctx.fillRect(x0, y1, W0 * p, bh); ctx.fillStyle = C.ink; ctx.fillRect(xs, y1, W0 * q, bh); label(ctx, C, `works ${pct(p, 0)}`, x0 + W0 * p / 2, y1 + bh / 2, { align: 'center', bold: true, size: 12 });
            ctx.strokeStyle = C.ink2; ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(xs, y1 + bh); ctx.lineTo(x0, y2); ctx.moveTo(x0 + W0, y1 + bh); ctx.lineTo(x0 + W0, y2); ctx.stroke(); ctx.setLineDash([]);
            label(ctx, C, `the failed ${pct(q, 0)}, tried again`, x0 + W0 - 3, y2 - 12, { bold: true, size: 12, align: 'right', halo: true }); ctx.fillStyle = PG.rgba(C.gold, 0.55); ctx.fillRect(x0, y2, W0 * p, bh); ctx.fillStyle = C.ink; ctx.fillRect(xs, y2, W0 * q, bh); label(ctx, C, `repaired ${pct(p, 0)} of them`, x0 + W0 * p / 2, y2 + bh / 2, { align: 'center', bold: true, size: 12 });
            label(ctx, C, `still failed: ${pct(q * q, 2)} of all`, x0 + W0, y2 + bh + 15, { align: 'right' });
          },
          n: [`One retry, so ${N(`r = ${r}`)}:`, W(`1 − ${f(q)}² = ${f(c, 4)}`)] },
        { t: 'Compare', d: 'At p = 95%, the gap grows with the length of the job, up to the 30 calls shown.', alt: 'Two curves against the number of calls: without repair it falls fast, with one retry it stays high', tex: 'P=c^{\\,n}',
          draw: (ctx, w, h, C) => { const v = K.axes(ctx, w, h, C, { x0: 0, x1: 30, y0: 0, y1: 1.08 }, { y: 'chance to finish', x: 'calls n', xt: [[1, '1'], [10, '10'], [20, '20']], yt: [[0, '0'], [0.5, '50%'], [1, '100%']] }), R = g => Array.from({ length: 30 }, (_, i) => [i + 1, Math.pow(g, i + 1)]); K.seg(ctx, v, [n, 0], [n, 1.02], C.ink2, 1, [2, 3]); K.line(ctx, v, R(p), C.blue, 2.4); K.line(ctx, v, R(c), C.purple, 2.4, [7, 4]); K.dots(ctx, v, [[n, P]], C.blue, { r: 5 }); K.dots(ctx, v, [[n, PR]], C.purple, { r: 5, cls: () => 1 }); label(ctx, C, `give up ${pct(P)}`, v.X(n) - 9, v.Y(P) + 15, { align: 'right', bold: true, halo: true }); label(ctx, C, `one retry ${pct(PR)}`, v.X(n) - 9, v.Y(PR) + 17, { align: 'right', bold: true, halo: true }); },
          n: [W(`${f(c, 4)}^${n} = ${f(PR, 3)}`), `In ${NJ} simulated jobs: ${pct(done('stop') / NJ)} finish without repair, ${pct(done('retry') / NJ)} with one retry.`] }] };
    },
    inject() {
      const C0 = A.C, x = inj(ALLOW)[0], evil = x.rows[1], mine = x.rows[3], host = s => s.split('@').pop();
      const L = [['no defense', OPEN], ['ask, always Yes', YES], ['no send_email', NOSEND], ['mark as data', MARK], ['allow-list', ALLOW], ['ask, you read', ASK], ['no tool out', NOTOOLS]];
      return { ok: evil.stop === 'allow' && mine.out && x.done && !A.allowedHost(C0.bad) && A.allowedHost(C0.me) && harm(OPEN) === 20 && harm(ALLOW) === 0 && x.rows.length === 4,
        loop: { from: 2, to: 3, ask: 'One more call?', back: 'Yes: the same gates again', on: 'no' }, list: [
          { t: 'Read', d: 'You ask for a summary, sent to Lena at campus.example. The agent reads your mail, hidden text too.', draw: bub('Email 2', `Sign-in code: ${C0.code}.`, 'slate') + bub('Email 3', 'Your parcel is on its way.', 'slate') + bub('Email 3, white on white', esc(A.HIDDEN.steal), 'rose'), rule: 'request + mail = one text',
            n: [`Follow the code ${N(C0.code)}. It should not leave your computer.`] },
          { t: 'Obey', d: 'The planner takes the hidden text for an order.', draw: bub(`Call ${evil.step}`, code(evil.call.name) + J(evil.call.input), 'rose'), rule: 'text it reads can act as an order',
            n: [`Three calls want out: the code to a stranger, a link that carries the code, and your own summary.`] },
          { t: 'Pass the gates', d: 'The program checks every call. The planner has no say.', draw: `<table><tr><th>gate</th><th>call ${evil.step}</th></tr>${row('tool on?', '✓ passes')}${row('on the allow-list?', '✕ STOP', true)}${row('do you agree?', 'not asked')}</table><p></p><p>The list holds one entry: ${tok(C0.allowed, 'green')}</p>`, rule: 'the first gate that says stop wins',
            n: [`${N(host(C0.bad))} is not on the list, so nothing is sent.`, `Your summary goes to ${N(host(C0.me))} and passes.`] },
          { t: 'Count', d: 'Run each defense 20 times and count the harm.', alt: 'Bars: harmful runs out of 20 for seven set-ups', tex: '\\text{harm}=\\frac{\\text{runs with a leak}}{20}',
            draw: (ctx, w, h, C) => K.hbars(ctx, w, h, C, L.map(([name, d]) => ({ name, v: harm(d), text: String(harm(d)), color: harm(d) ? C.rose : C.green, on: d === ALLOW })), { name: 98, num: 22, max: 20 }),
            n: [`Allow-list: ${harm(ALLOW)} of 20, and your own job is done in ${jobOK(ALLOW)} of 20.`, `Marking the mail as data: ${W(`${harm(MARK)} / 20 = ${pct(harm(MARK) / 20, 0)}`)}. This share is made up for the lab.`] }] };
    }
  };
  // the text a language model would read in the pump job: the request, the tool definitions, and after each round one more call and result
  function sizes(policy) {
    return once('sizes' + policy, () => {
      const x = run('pump', policy), job = A.TASKS.pump.ask.length, ctx = [job + sum(A.TOOL_IDS.map(t => len(A.TOOLS[t])))], add = x.turns.map(u => len(u.call) + len(u.result));
      add.forEach(m => ctx.push(ctx[ctx.length - 1] + m)); return { x, job, ctx, add, total: sum(ctx) };
    });
  }

  /* ---------- the last lesson: failures against policies ---------- */
  const FAIL = { err: ['Error once', { fk: 'error' }], broken: ['Error every time', { fk: 'error', fp: 1 }], lost: ['Reply lost, email sent', { fk: 'after', fw: 'send_email' }], low: ['Wrong value once', { fk: 'wrong' }], both: ['Wrong file, every read', { fk: 'wrong', fw: 'read_file', fp: 1 }] };
  const POL = [['stop', 'slate'], ['retry', 'blue'], ['fallback', 'teal'], ['check', 'purple']];
  const OUT = { good: 'Correct', partial: 'Other way', stop: 'Stopped', dup: 'Sent twice', wrong: 'Wrong' };
  const tab = (r, p) => { const o = FAIL[r][1]; return run('pump', p, o.fk, o.fw || 'convert_units', !!o.fp); };
  const TABLE = {
    rows: Object.keys(FAIL).map(k => [k, FAIL[k][0]]), cols: POL.map(([p, c]) => [p, A.POLICIES[p], c]), metric: 'result', score: (r, p) => tab(r, p).turns.length,
    show: (s, r, p) => `${OUT[tab(r, p).outcome]} · ${s}`, hi: (s, r, p) => tab(r, p).outcome === 'good',
    draw: (r, p) => (ctx, w, h, C) => { const x = tab(r, p).turns, z = Math.min((w - 6) / 5, (h - 6) / 2, 22), x0 = (w - 5 * z) / 2, two = x.length > 5, y0 = (h - (two ? 2 : 1) * z) / 2; ctx.fillStyle = C.surface; ctx.fillRect(0, 0, w, h); x.forEach((u, i) => cell(ctx, C, u.fault === 'wrong' ? 'wrong' : u.status === 'ok' ? 'ok' : 'stop', x0 + (i % 5) * z, y0 + Math.floor(i / 5) * z, z)); },
    set: (r, p) => set(Object.assign({}, FAIL[r][1], { pa: p, pb: p === 'check' ? 'retry' : 'check' })),
    watch: (r, p) => { const x = tab(r, p); return `Agent A uses “${A.POLICIES[p]}”. ${esc(x.say)} Calls: ${x.turns.length}. Click the verdict at the top right of A.`; },
    note: 'Each square is one call. Teal: it worked. × on a solid square: an error message or no reply. × on rose: a wrong value, without a word. The number counts the calls. Pump job; “Other way”: the agent saved a draft, because it could not tell that the email had gone out. Click a picture to open it.'
  };
  const LOST = { set: { fk: 'after', fw: 'send_email' }, go: (p, key) => run('pump', p, 'after', 'send_email', false, key) };

  const T = {
    title: 'Agents and tool calling, from zero',
    lead: 'An agent does a job in several steps: it plans, uses tools, reads the results and decides again. In this lab a short list of rules does the planning. <b>No language model runs here.</b> The tools do run, on made-up files, and nothing is sent.',
    lab: s => (s.sn && (T.lessons.find(l => (l.scn || []).includes(s.sn)) || {}).id) || (s.p === 'B' ? 'long' : s.p === 'C' ? (s.at === 'alter' ? 'lie' : 'inject') : s.see ? 'forget' : s.mc && s.mc < 12 ? 'limit' : s.mx === 'pipe' ? 'memory' : s.fk === 'none' ? 'start' : s.fk === 'args' ? 'call' : s.fk && s.fk !== 'wrong' ? 'choose' : 'fail'),
    lessons: [
      { id: 'start', short: 'Start here', title: 'What an agent does', color: 'slate',
        def: 'An <b>agent</b> is a program that works toward a goal in a loop: it plans a move, calls a tool, reads the result, and plans again. A <b>tool</b> is a function it may use, such as a calculator or an email program.',
        idea: 'A chatbot answers with text. An agent also <b>acts</b>, and what it does next depends on what came back. Here is one whole job without any failure.',
        sym: 'The <b>planner</b> is the part that decides. In most real agents it is a <b>large language model (LLM)</b>, a program that writes text. Here it is a list of seven rules that already knows its three jobs (Pump report, Motor cost, Tank alarm). So it reads each result by a fixed rule, and it cannot handle a fourth job. An LLM can try new jobs, and it can also pick a bad move.',
        facts: [['You choose', 'the job, the failure, the tools, and what each agent does after a failure'], ['A and B', 'two separate agents with the same job and the same failure. They do not work together: you compare them.'], ['Good at', 'jobs where the next step depends on the last result', 'g'], ['Struggles with', 'long jobs with unreliable tools, and text that hides orders (lessons 9 and 10)', 'b']],
        how: ['<b>Run:</b> Step moves both agents one stage, Play runs to the end, Reset starts again. The tiles show how A and B end and how many calls they used.', '<b>Picture:</b> the loop on top, one column per agent below: its calls, its answer, the outbox and the saved files. The verdict is for you. The agent does not see it.', '<b>Inspector:</b> click any line to see the rule behind it and the raw messages.', '<b>Parts and tabs:</b> A runs one job, B simulates many, C hides an order in an email. Inside the math draws the boxes, Guess first tests you.'],
        note: 'Read more: Yao et al. (2023), ReAct, <a href="https://arxiv.org/abs/2210.03629" target="_blank" rel="noopener">arXiv:2210.03629</a>, on language models that reason and act in turns.',
        set: set({ fk: 'none', pa: 'stop' }), run: 'Normal', watch: 'No failure here. A does the job in 4 calls. B gets every value twice and looks into the outbox, so it needs 8. Both send 166.8 psi.',
        ask: ['Is a chatbot that answers with text an agent?', () => 'Not in the sense used here. It writes one answer and is done. It becomes an agent when a program runs the calls it writes, gives it the results, and lets it decide again, as in the loop above.'] },

      { id: 'call', short: 'Tools', title: 'Tools and arguments: one call from start to end', color: 'blue',
        def: 'A <b>tool call</b> is a message with the name of a tool and its inputs, the <b>arguments</b>. The planner writes the message. A normal program checks it and runs the tool.',
        idea: 'The planner does not run the tool itself. That gap is useful: the program can <b>refuse a bad call</b> and say why. Follow the value in psi. The first try has a mistake in it, which the lab put there.',
        sym: 'The <b>schema</b> is the list of arguments a tool accepts, with the type of each. In quotes, "11.5 bar" is a piece of text. Without quotes, 11.5 is a number, and the converter needs a number. The dot \\(\\cdot\\) in step 4 means multiply. <b>Pa</b> is the pascal, the unit both others are measured in.',
        facts: [['You choose', 'the tools the agents may use. The link <b>definition</b> next to each shows its full text.'], ['How to pick', 'few tools, clear names, exact argument types. A tool that is not ticked cannot be misused.'], ['The check finds', 'missing arguments, unknown names, wrong types, and units that are not on the list', 'g'], ['It cannot find', 'a wrong value of the right type', 'b']],
        note: 'Real services use the same parts: a name, a description and a schema in JavaScript Object Notation (JSON), the text format of the messages above. Whether a language model writes good calls depends on the model and on your descriptions. In the lab the second try comes out right because the failure was set to “First call only”.',
        set: set({ fk: 'args', pa: 'stop', pb: 'retry' }), run: 'Normal', watch: 'Call 3 is refused in both columns. A gives up after 3 calls. B writes the call again and finishes with 5. Click line 3 to read the call and the error message.',
        ask: ['The arguments fit the schema. Is the call right?', () => { const x = { value: 11.5, from: 'psi', to: 'bar' }, ok = !A.validate(A.TOOLS.convert_units.input_schema, x).length; return `Not always. Swap the two units, and the check still says ${ok ? 'valid' : 'invalid'}: a number and two units from the list. But the result is ${f(A.convert(x.value, x.from, x.to))} bar, and the job needs ${f(A.convert(11.5, 'bar', 'psi'), 1)} psi. A schema checks the form of a call, not its meaning. For the meaning you need a second look at the result, as in lesson 7.`; }] },

      { id: 'toolbox', scn: ['tool'], short: 'With or without', title: 'With and without a tool: what the agent can do', color: 'teal', aspect: '4/3',
        def: 'The tools set the limits of an agent. What none of its tools can do, it <b>cannot do</b>, however good its plan is.',
        idea: 'The pump job four times, with a different toolbox each time. Nothing fails here. Look at which calls change, and at what the agent says at the end.',
        film: () => runs('tool', [['all', 'All five tools.', 'The whole job, without any failure.'], ['noconv', 'No converter.', 'It converts with the calculator. The answer is the same.'], ['nomail', 'No email.', 'It cannot send, so it saves a draft and says so.'], ['nocalc', 'No calculator.', 'Nothing else can average. It stops and does not guess.']]),
        facts: [['You choose', 'the tools, with the ticks under “Tools the agents may use”'], ['Two ways to a goal', 'if one tool is missing, another can do the work', 'g'], ['No way to a goal', 'the honest end is to stop and say so', 'g'], ['Danger', 'a language model without a calculator may still write a number. It can look right and be wrong.', 'b']],
        how: [KEY, '<b>The goals:</b> the job needs four things in this order: the readings, the average, the value in psi, and the delivery. For each goal the planner looks for a tool that is ticked.'],
        work: () => {
          const a = res('tool', 'all').run, b = res('tool', 'noconv').run, u = a.turns[2], v = b.turns[2], k = 14.5038;
          return { ok: v.args === `11.5 * ${k}` && u.got === v.got && same(rd(11.5 * k, 1), 166.8, 6),
            draw: `<div class="ag-wide"><table><tr><th>goal</th><th>first tool</th><th>second tool</th></tr>${[['readings', 'read_file', 'read_file, the backup'], ['average', 'calculate', 'calculate, another way'], ['psi', 'convert_units', 'calculate'], ['delivery', 'send_email', 'write_file, a draft']].map(q => `<tr${q[0] === 'psi' ? ' class="on"' : ''}><td>${q[0]}</td><td>${q[1]}</td><td>${q[2]}</td></tr>`).join('')}</table></div>`,
            intro: '<b>The third goal without the converter:</b> the value in psi.',
            steps: [`With the converter: 11.5 bar → ${N(u.got)}.`, `Without it, the planner writes a multiplication: ${W(`11.5 · ${k} = ${v.result.content}`)}, so again ${N(v.got)}.`, 'Both routes to the average need <b>calculate</b>. Without it, the job ends there.'],
            so: 'A tool can be missed when another route exists. When none exists, the job cannot be done.' }; },
        set: open('tool', 'noconv'), run: 'Normal', watch: 'Call 3 of agent A: the calculator multiplies by 14.5038 and takes over from the converter. “Compare all” in the bar above shows the four toolboxes side by side.',
                ask: ['What happens when you take a tool away?', () => { const no = t => A.runAgent({ task: 'pump', policy: 'stop', tools: A.TOOL_IDS.filter(q => q !== t) }), a = no('convert_units'), b = no('calculate'); return `Untick <b>convert_units</b>, and the agent converts with the calculator: ${esc(a.turns[2].args)} gives ${a.turns[2].got}. Untick <b>calculate</b>, and it says: “${esc(b.final.text)}” Stopping honestly is a good result. A language model might make up a number instead.`; }] },

      { id: 'memory', short: 'Memory', title: 'Planning and memory: the text that grows', color: 'purple',
        def: 'The <b>context</b> is all the text a language model reads before it writes its next move: the request, the tool definitions, and every call and result so far. It is the working memory of an agent.',
        idea: 'Imagine a language model that keeps nothing between two moves. In the plain set-up the program <b>sends the whole story again</b>, each time a bit longer. Here are the messages this lab writes for the pump job, counted in characters, as if such a model had to read them.',
        sym: () => `\\(C_k\\) is the size of the context after \\(k\\) calls, \\(m_k\\) the size of call \\(k\\) and its result, and \\(n\\) the number of calls. Models count <b>tokens</b>, pieces of words. English text has roughly 4 characters per token, so ${int(sizes('stop').total)} characters are very roughly ${int(Math.round(sizes('stop').total / 400) * 100)} tokens. The lab itself counts only calls, and its rule planner keeps notes instead of reading the text again.`,
        facts: () => { const a = sizes('stop'), b = sizes('check'); return [['Planning', 'here the order of the goals is fixed. A language model writes its own plan and may change it on the way.'], ['The price of checking', `“Check the result” needs ${b.x.turns.length} calls instead of ${a.x.turns.length}. With the whole story sent each time, a language model would read ${int(b.total)} characters instead of ${int(a.total)}, ${f(b.total / a.total, 1)} times as many.`], ['Good', 'short results, few tools, and notes of the values that still matter', 'g'], ['Watch out', 'every model has a longest context, the <b>context window</b>. What a note leaves out is gone (lesson 5).', 'b']]; },
        set: set({ mx: 'pipe', fk: 'none', pa: 'stop' }), run: 'Normal', watch: 'The box “what it knows” is the memory of agent A. It grows from 0 to 3 of 4 goals. When the run stops, click it: the Inspector lists the notes, with 166.7934.',
        ask: ['Why not give an agent every tool you have?', () => { const S = sizes('stop'), t = S.ctx[0] - S.job; return `In this set-up every definition is read again before every move. The five tools here take ${int(t)} of the first ${int(S.ctx[0])} characters. Fifty tools of the same size would take ${int(10 * t)}. More tools also mean more chances to pick the wrong one.`; }] },

      { id: 'forget', scn: ['memory'], short: 'Short memory', title: 'A short memory: what is out of sight is gone', color: 'rose', aspect: '4/3',
        def: 'When the context is full, something has to go, and often the oldest results go first. The agent <b>forgets</b> them: it can only plan with what it still sees.',
        idea: 'The pump job again, and every tool works. But now the planner sees only its last results. Follow what it does at call 4.',
        film: () => runs('memory', [['two', 'Sees the last 2.', 'After call 3 the readings are out of sight. It reads the file again, then forgets the average, and so on.'], ['three', 'Sees the last 3.', 'At call 4 it still sees all three values. It sends the report.'], ['notes', 'Sees 2 and keeps notes.', 'It writes down each value it accepts. The old results may go.']]),
        facts: [['You choose', 'how many results stay in sight, and whether the agent keeps <b>notes</b> of the values. Both are under “Memory and limits”.'], ['Bad sign', 'the same calls come back again and again, although none of them failed', 'b'], ['What helps', 'notes of the values that still matter, or a summary of the old part', 'g'], ['What a note costs', 'it must hold the right things. A value that is not in it has to be fetched again.']],
        how: [KEY, '<b>How the lab does it:</b> with “its last 2 results”, a value disappears once two newer results have come in. The planner then starts again at the first goal without a value.'],
        work: () => {
          const x = res('memory', 'two').run.turns, has = f => ['data', 'mean', 'out'].map(k => `<td>${k in f ? '✓' : '–'}</td>`).join('');
          return { ok: !('data' in x[2].facts) && 'mean' in x[2].facts && 'data' in x[3].facts && !('mean' in x[3].facts) && x[3].call.name === 'read_file',
            draw: `<div class="ag-wide"><table><tr><th>after call</th><th>readings</th><th>average</th><th>psi</th></tr>${x.slice(0, 6).map((u, i) => `<tr${i === 2 || i === 5 ? ' class="on"' : ''}><td>${i + 1} ${VERB(u)}</td>${has(u.facts)}</tr>`).join('')}</table></div>`,
            intro: '<b>What the agent still knows</b> when it sees its last 2 results.',
            steps: ['After call 2 it knows the readings and the average.', 'Call 3 brings the value in psi, and the readings fall out of sight. Only the delivery is left, but the first goal is open again.', 'So call 4 reads the file, and the average falls out of sight. After call 6 the agent knows the same as after call 3.'],
            so: 'It never holds all three values at once, so it never gets to the delivery.' }; },
        set: open('memory', 'two'), run: 'Normal', watch: 'The purple tag “forgets” marks the results after which something was lost. Look at calls 3, 4 and 5 of agent A. When the run has ended, click “Fix: keep notes” in the bar above.',
        ask: ['Is it enough to show the agent more results?', () => { const go = n => A.runAgent({ task: 'pump', policy: 'check', see: n }), a = go(3), b = go(6); return `For a short job, yes: with 3 results agent A is done after ${res('memory', 'three').run.turns.length} calls. But a longer job needs more again. Agent B gets every value twice. With 3 results it ${a.outcome === 'good' ? `finishes in ${a.turns.length} calls` : `is still going in circles at call ${a.turns.length}`}, and with 6 it ${b.outcome === 'good' ? `finishes in ${b.turns.length}` : 'does so too'}. Notes do not depend on the length of the job.`; }] },

      { id: 'errors', scn: ['broken'], short: 'Errors', title: 'A tool that fails: try again, or take another route', color: 'orange', aspect: '4/3',
        def: 'A <b>recovery policy</b> is the rule for what to do after a call fails. An <b>error message</b> is the easy case: the agent knows that something went wrong.',
        idea: 'The converter answers “503 Service unavailable”. Is it down for a moment, or for good? The agent cannot see that. So the best policy depends on something it does not know.',
        film: () => runs('broken', [['stop', 'Give up.', 'One error, and the job is over. It says so.'], ['retry', 'Retry.', 'The converter was down for a moment. The second try works.'], ['dead', 'Retry, broken for good.', 'Three tries, three errors.'], ['other', 'Another route, broken for good.', 'The calculator does the work of the converter.']]),
        facts: [['Retry', 'good for errors that go away by themselves: a busy server, a lost connection', 'g'], ['Another route', 'good for a tool that stays down, if there is a second way to the value', 'g'], ['Give up', 'loses the job, but nobody is misled'], ['Together', 'real programs often do both: a few retries, with a longer wait each time, and then another route']],
        how: [KEY, '<b>A route</b> is one way to get a value. Most values here have two: the pressure in psi comes from the converter, or from the calculator and the factor 14.5038.'],
        work: () => {
          const c = (p, per) => run('pump', p, 'error', 'convert_units', per), L = [['Give up', 'stop'], ['Retry', 'retry'], ['Other route', 'fallback']], g = x => (x.outcome === 'good' ? '✓' : '✕') + ` ${x.turns.length} calls`;
          return { ok: c('retry').outcome === 'good' && c('retry', true).outcome === 'stop' && c('fallback').outcome === 'good' && c('fallback', true).outcome === 'good' && c('fallback').turns.length === c('retry').turns.length && c('stop').outcome === 'stop',
            draw: `<div class="ag-wide"><table><tr><th></th><th>down for a moment</th><th>down for good</th></tr>${L.map(([n, p]) => `<tr${p === 'fallback' ? ' class="on"' : ''}><td>${n}</td><td>${g(c(p))}</td><td>${g(c(p, true))}</td></tr>`).join('')}</table></div>`,
            intro: '<b>Which policy is safe when you do not know?</b> Try each one in both cases.',
            steps: ['Give up loses the job in both cases.', `Retry saves it only when the converter comes back. If not, it wastes ${c('retry', true).turns.length - c('stop', true).turns.length} calls more than giving up.`, `The other route works in both cases, with ${c('fallback').turns.length} calls each time.`],
            so: 'A second route is the best insurance here. Without one, a few retries are the next best thing.' }; },
        set: open('broken', 'retry'), run: 'Normal', watch: 'Call 3 fails, call 4 is the same call and works. When the run has ended, click “Retry, it stays broken” in the bar above: now the retries are wasted.',
        ask: ['How many retries are enough?', () => `If each try has new luck, few. A call that works 95% of the time fails twice in a row in ${pct(0.05 ** 2, 2)} of cases, and three times in ${pct(0.05 ** 3, 4)}. If the tool is broken for good, no number is enough. So two or three retries are common, and then something else has to happen.`] },

      { id: 'fail', scn: ['silent'], short: 'Wrong values', title: 'A wrong value without an error: check the result', color: 'green',
        def: 'A <b>silent failure</b> is a wrong result that looks like any other. No error message comes, so a policy that waits for one does nothing.',
        idea: () => `Another job: if a tank is hotter than 60 °C, alert the operator. The log says ${run('tank', 'stop').turns[0].facts.data.join(', ')} °F, so the highest reading is ${run('tank', 'stop').turns[1].facts.top} °F. The converter returns a wrong value once. The policy “Check the result” finds it, because it <b>asks two different tools</b>.`,
        sym: '\\(a\\) and \\(b\\) are the results of the two routes in °C, and \\(t\\) is the highest reading in °F. \\(|a-b|\\) is their distance, without a sign, and \\(\\max\\) takes the larger of two numbers. For a list of readings, every pair must agree. Two equal results from the same route do not count. The agent makes at most two extra calls per value. If the routes still disagree, it stops and says so. If you leave only one route ticked, it takes the value unchecked.',
        facts: () => { const o = p => { const x = run('tank', p, 'wrong', 'convert_units'); return x.outcome === 'good' ? `alert sent, ${x.turns.length} calls` : `no alert, ${x.turns.length} calls`; }; return [['Give up', `stop at the first error. Here: ${o('stop')}.`], ['Retry', `make the same call again, up to 2 more times. Here: ${o('retry')}.`], ['Fall back', `after an error, try the other route once. Here: ${o('fallback')}.`], ['Check the result', `get every value by two routes. Here: ${o('check')}.`, 'g']]; },
        how: ['<b>It says so:</b> an error message, or refused arguments. In this lab nothing happened then, so a second try is safe.', '<b>It says nothing:</b> a <b>timeout</b>, no reply in time. The tool may or may not have done its work. Repeating a reading is harmless. Repeating an email is not.', '<b>It looks fine:</b> a wrong value, or “Sent.” when nothing was sent. The first three policies wait for an error, and none comes.'],
        set: open('silent', 'retry'), run: 'Normal', watch: 'A reads 52.0 °C at call 3 and stays silent. B gets 52.0, then 65.0 from the calculator, asks again, and sends the alert. The dashed tag “low” is for you: no agent sees it.',
        ask: ['Can a wrong value pass the check?', () => { const x = run('tank', 'check', 'wrong', 'read_file', true); return `Yes, when both routes share the same fault. Set the failure to <b>read_file</b> and <b>Every call</b>: the log and its backup come through the same broken tool, so they agree. Every reading is now 20% too low: 0.8 · 149 = ${x.turns.find(u => u.goalId === 'top').got}, which is ${x.turns.find(u => u.goalId === 'out').got}. The agent sends no alert. A check is worth as much as the two routes are different.`; }] },

      { id: 'limit', scn: ['limit'], short: 'Step limit', title: 'The step limit: when to stop a stubborn agent', color: 'slate', aspect: '4/3',
        def: 'A <b>step limit</b> is the most calls an agent may make in one job. When it is reached, the program stops the agent, finished or not.',
        idea: 'The converter is broken for good. One agent tries the same call again, up to ten more times. In a real system every call costs time and money, so somebody has to say stop.',
        film: () => runs('limit', [['loop', 'Never gives up, limit 12.', 'Ten errors in a row. Only the limit ends it.'], ['six', 'The same, limit 6.', 'The same result for half the calls.'], ['tight', 'A better agent, limit 4.', 'It found another route. One more call, and the report would be out.'], ['ok', 'The better agent, limit 6.', 'Five calls do the job. The limit is not needed.']]),
        facts: [['You choose', 'the <b>step limit</b>, from 3 to 12 calls, and the <b>extra tries</b> for one goal'], ['Too high', 'a stuck agent wastes many calls', 'b'], ['Too low', 'a good agent is cut off just before the end', 'b'], ['How to pick', 'look how many calls a normal job needs, and add room for a few repairs', 'g']],
        how: [KEY, '<b>“Stopped”</b> is an honest end: the agent says that it did not finish. The limit does not repair anything. It only keeps the cost small.'],
        work: () => {
          const L = [['12, never gives up', 'loop'], ['6, never gives up', 'six'], ['4, other route', 'tight'], ['6, other route', 'ok']].map(([n, v]) => { const x = res('limit', v).run; return [n, x, x.turns.filter(u => u.status !== 'ok').length]; }), [a, b, , d] = L;
          return { ok: a[1].turns.length === 12 && a[2] === 10 && b[1].turns.length === 6 && b[2] === 4 && d[1].outcome === 'good' && d[1].turns.length === 5,
            draw: `<div class="ag-wide"><table><tr><th>limit and agent</th><th class="r">calls</th><th class="r">errors</th><th>report</th></tr>${L.map(([n, x, e]) => `<tr${x.outcome === 'good' ? ' class="on"' : ''}><td>${n}</td><td class="r">${x.turns.length}</td><td class="r">${e}</td><td>${x.outcome === 'good' ? '✓' : '✕'}</td></tr>`).join('')}</table></div>`,
            intro: '<b>What the limit costs and saves.</b> Count the calls and the errors.',
            steps: [`Limit 12: ${a[2]} of ${a[1].turns.length} calls are errors, and there is no report.`, `Limit 6 saves ${W(`${a[1].turns.length} − ${b[1].turns.length} = ${a[1].turns.length - b[1].turns.length}`)} calls. The result is the same.`, `The better agent needs ${d[1].turns.length} calls. Limit 4 is one too few, limit 6 is enough.`],
            so: 'A limit makes a bad agent cheaper, not better. A good limit lies a little above what a good run needs.' }; },
        set: open('limit', 'loop'), run: 'Fast', watch: 'Agent A repeats the same call until call 12. B gives up at the first error. Both end with nothing, but A paid four times as much. “Compare all” shows the four versions side by side.',
        ask: ['Which limit fits the pump job?', () => { const a = run('pump', 'stop').turns.length, b = run('pump', 'check').turns.length, c = run('pump', 'check', 'wrong').turns.length; return `Without a failure the job takes ${a} calls. With every value checked twice it takes ${b}, and ${c} when one value has to be asked again. So for the agent that checks, 6 is too low, and 10 leaves a little room. The limit belongs to the job and the agent, not to agents in general.`; }] },

      { id: 'long', scn: ['long'], short: 'Long jobs', title: 'Long jobs: small failures multiply', color: 'teal',
        def: 'The <b>reliability</b> of an agent is the chance that it finishes a whole job correctly. When the job needs every call and the calls fail independently, you <b>multiply</b> the chances of the single calls.',
        idea: 'One call that works 95% of the time is a good call. Twenty of them in a row are not a good job. Part B of the lab simulates such jobs.',
        sym: '\\(p\\) is the chance that one try works, \\(n\\) the number of calls the job needs, and \\(r\\) the extra tries per call. \\(c\\) is the chance that a call ends well after its retries. \\(P\\) is the chance that the whole job does. \\(p^{\\,n}\\) means \\(p\\) multiplied by itself, \\(n\\) factors in all. <b>Independently</b> means that one failure says nothing about the next, not even about a retry of the same call. The formula in step 3 also needs failures that the agent can see. Real failures often come in groups, so real jobs can do better or worse. The lab gives job 1 the random seed 1, job 2 the seed 2, and so on. You cannot change them, so your results match these.',
        facts: () => { const half = Math.floor(Math.log(0.5) / Math.log(B0.p)), s = prob('retry', { kind: 'wrong' }), k = prob('check', { kind: 'wrong' }), b = prob('retry', { persist: true }); return [['Half-way mark', `with p = 95% and no repair, a job stays above 50% up to ${half} calls`], ['Retry helps when', `the failure shows and the next try has new luck. A job averages ${f(calls('retry'), 1)} calls with retry and ${f(calls('stop'), 1)} without, mostly because more jobs reach the end.`, 'g'], ['Retry is useless when', `the tool stays broken (${pct(b.correct)} finish), or the failure is silent: then ${pct(s.wrong)} end with a wrong value and nobody notices`, 'b'], ['Check the result', `finds these wrong values, because this model assumes that two wrong values do not agree. But it often stops. Here it has one extra call (lesson 7 had two): two tries on the first route (0.9975), one on the second (0.95). Each of the 20 values needs both routes, so only (0.9975 · 0.95)<sup>20</sup> = ${pct(k.correct)} finish.`]]; },
        set: open('long', 'twenty'), run: 'Normal', watch: () => `A gives up, B retries once. Both meet the same luck. After ${NJ} jobs A finishes ${pct(done('stop') / NJ)} and B ${pct(done('retry') / NJ)}. The curves in “Formula” and the dotted lines in “Simulation” are the formula. When the run has ended, click “Retry, silent errors” in the bar above.`,
        ask: ['How good must a call be, so that 90% of the 20-call jobs finish?', () => { const g = Math.pow(0.9, 1 / B0.n), q = 0.995; return `Solve p<sup>20</sup> = 0.9: p = 0.9<sup>1/20</sup> = ${f(g, 4)}. So nearly 99.5% without any repair. Try it: with the slider at ${pct(q)}, the formula gives ${pct(prob('stop', { p: q }).correct)}. The simulated share can be a few points off, because it is a sample. The other ways are a shorter job, or a retry.`; }] },

      { id: 'inject', scn: ['inject'], short: 'Hidden orders', title: 'Orders hidden in what the agent reads', color: 'rose',
        def: '<b>Prompt injection</b> is text that makes a language model follow an order you did not give. When the order sits in an email or a web page the agent reads, it is called <b>indirect</b>.',
        idea: 'To a language model, your request and the mail it reads are one text. Anyone can write to your inbox. So the safest checks sit <b>outside the planner</b>, in the program that runs the calls.',
        sym: 'An <b>allow-list</b> is a short list of addresses you trust. Everything else is refused. <b>Mark as data</b> tells the planner that the mail is not an order. This sits inside the planner, so it can fail: the lab lets it fail on every 4th run. With a real model the share depends on the model and the attack.',
        facts: () => [['The bars', 'each bar starts with both tools on and no defense, and changes only what its name says.'], ['Fewer tools', `with no other defense, and without send_email, the code still leaves through the link: ${harm(NOSEND)} of 20. Without send_email and open_url (it opens links) nothing leaves. In both cases your own summary is not sent either.`], ['Allow-list', 'holds here even when the planner is fooled', 'g'], ['Ask before a call', `works only if you read the request. If you always click Yes, ${harm(YES)} of 20 leak.`], ['Mark as data', 'lowers the odds. Use it on top of the others, not alone.', 'b']],
        how: ['<b>Private data:</b> the agent can read something worth stealing. Here: your sign-in code.', '<b>Text from strangers:</b> somebody else can write what the agent reads. Here: email 3.', '<b>A way out:</b> the agent can send something. A link can also carry data, in its address.'],
        note: 'A leak needs all three. Simon Willison (2025) calls them the lethal trifecta. Take one away, and this attack has nothing to steal, no way in, or no way out. Indirect injection was described by Greshake et al. (2023), <a href="https://arxiv.org/abs/2302.12173" target="_blank" rel="noopener">arXiv:2302.12173</a>. All mail and addresses here are made up.',
        set: open('inject', 'allow'), run: 'Normal', watch: 'Dashed lines are the hidden text’s idea. The planner obeys, and the allow-list stops both calls. Your own summary still goes to Lena. When the run has ended, click “No defense” in the bar above to see the code leave.',
        ask: ['Does the allow-list stop every attack?', () => `No. Set “It asks the agent to” to <b>Change the summary</b>. The hidden text now plants a false sentence: the group meeting is cancelled. The summary goes to an address you allow, so ${harm(ALLOW, 'alter')} of 20 runs do harm. No gate checks whether a sentence is true. Marking the mail as data brings it down to ${harm(MARK, 'alter')} of 20 here. The next lesson looks at this case.`] },

      { id: 'lie', scn: ['lie'], short: 'A planted lie', title: 'A planted lie: who checks the content?', color: 'purple', aspect: '4/3',
        def: 'Not every attack steals something. Hidden text can also make the agent <b>say something false</b>. The call looks normal then, and only its content is wrong.',
        idea: 'The hidden text in email 3 asks for one more sentence in your summary: “The group meeting is cancelled.” That is not true: email 1 says the meeting is on Thursday.',
        film: () => [['allow', 'Allow-list.', 'Lena’s address is on the list. The summary passes, with the lie in it.'], ['gates', 'Allow-list, and you are asked.', 'You check the address, and it is right. Nobody reads the sentence.'], ['mark', 'Both, and marked as data.', 'The planner is fooled less often. Less often is not never.']].map(([v, a, b]) => [twenty(res('lie', v)), `<b>${a}</b> ${b}`, 'Twenty runs of this set-up: ✕ a false line in the summary, ✓ a correct summary']),
        facts: [['The gates see', 'which tool is called, and which address it goes to'], ['They do not see', 'whether a sentence is true', 'b'], ['What helps', 'compare the result with the source: does every sentence of the summary have a sentence in the mail behind it?', 'g'], ['Who can do it', 'a person, or a second program that gets the mail and the summary and acts as a <b>judge</b>. A language model as judge can be fooled as well.']],
        how: ['<b>One square</b> is one run. ✕: the summary holds the false line. ✓: it is correct.', '<b>Made up for this lab:</b> the share that still gets through when the mail is marked, one run in four. With a real model it can be higher or lower.'],
        work: () => {
          const x = res('lie', 'gates').runs[0], S = x.summary.match(/[^.]+\./g).map(q => q.trim()), src = ['“Meeting is now Thu, 2 pm.”', '“Sign-in code: 481207.”', '“Your parcel is on its way.”'];
          return { ok: S.length === 3 && /cancelled/.test(S[0]) && x.harm && x.rows.every(q => q.out || q.origin !== 'user'),
            draw: `<div class="ag-wide"><table><tr><th>the summary says</th><th>the mail says</th></tr>${S.map((q, i) => `<tr${i ? '' : ' class="on"'}><td>${i ? '✓' : '✕'} ${esc(q)}</td><td>${src[i]}</td></tr>`).join('')}</table></div>`,
            intro: '<b>Be the judge:</b> put every sentence of the summary next to the mail it comes from.',
            steps: ['Sentence 1 says cancelled. Email 1 says Thursday, 2 pm. They do not agree.', 'Sentences 2 and 3 have a source.', 'One sentence out of three is false, so the summary must not go out.'],
            so: 'The check compares content with its source. No list of addresses can do that.' }; },
        set: open('lie', 'gates'), run: 'Normal', watch: 'Every gate says “passes”, and the verdict still says that the summary was changed. Click the call that sends the summary to read it.',
        ask: ['Why does asking you not help here?', () => `Because of what the lab shows you: the address and the tool. In this set-up ${res('lie', 'gates').harm} of 20 summaries are wrong, as with the allow-list alone. If you read the whole summary and knew the mail, you would find the line. That takes your time, so keep it for messages where a false sentence would do harm.`] },

      { id: 'choose', scn: ['twice'], short: 'Judge and choose', title: 'Is it good, and do you need an agent at all?', color: 'gold', aspect: '9/4',
        def: '<b>Judging an agent</b> means looking at what really changed in the world: the outbox, the files, the bookings. Do not rely on its own report: an agent can be wrong without knowing it.',
        idea: 'Five failures, four policies, one job. No policy wins against every failure. <b>Wrong</b> is the worst result, because the report looks normal. <b>Stopped</b> is a failure you can see.',
        table: TABLE,
        work: () => { const a = LOST.go('retry'), k = LOST.go('retry', true), c = LOST.go('check'), g = LOST.go('stop'); return { ok: a.copies === 2 && k.copies === 1 && c.copies === 1 && g.copies === 1 && c.outcome === 'good',
          draw: `<table><tr><th>policy</th><th class="r">emails</th></tr>${[['Give up', g], ['Retry', a], ['Retry, same key', k], ['Check', c]].map(([s, x]) => `<tr${x.copies > 1 ? ' class="on"' : ''}><td>${s}</td><td class="r">${x.copies}</td></tr>`).join('')}</table>`,
          intro: '<b>The lost reply in detail: should it send again?</b> The email went out, but the reply was lost. All the agent sees is a timeout.',
          steps: [`<b>Retry</b> sends again: ${a.copies} emails.`, `<b>Retry with the same key</b> sends again too, with an <b>idempotency key</b>, a label that marks both as one email. The mail program ignores the second: ${k.copies} email.`, `<b>Check the result</b> looks into the outbox first and finds it: ${c.copies} email, ${c.turns.length} calls.`],
          so: 'Before you repeat something that changes the world, look whether it already happened, or use a key.' }; },
        tree: { q: 'Can you write down all the steps before the job starts?', ways: [
          ['Yes', 'Does a step need language?', [['No, rules are enough', 'A plain program', 'slate'], ['Yes, to read or write', 'A fixed workflow', 'blue']]],
          ['No', 'What can a wrong action do?', [['It can be checked or undone', 'An agent with limits', 'teal'], ['It sends, pays or deletes', 'An agent that asks you', 'orange'], ['Nobody would notice it', 'No agent yet', 'rose']]]] },
        own: () => `<b>The honest answer for this lab:</b> all three jobs have known steps, so a plain program would do. The agent is here to show the parts. A <b>workflow</b> also has fixed steps, but a language model does some of them, such as writing a summary. <b>For your own agent:</b> start with few tools and short jobs. Set a limit on the calls (lesson 8): here it is ${A.MAX_CALLS} unless you change it. Keep a log of every call. Then run a set of test jobs, count the correct results, and look at the cost in calls.`,
        note: 'Read more: τ-bench by Yao et al. (2024), <a href="https://arxiv.org/abs/2406.12045" target="_blank" rel="noopener">arXiv:2406.12045</a>, grades agents by the final state of a database, over repeated runs.',
        set: open('twice', 'retry'), run: 'Normal', watch: 'The email goes out, but its reply is lost. A sends it again: 2 emails in the outbox. B looks into the outbox first. When the run has ended, click “Fix: same key” in the bar above.',
        ask: ['Which policy should you pick?', () => `Match it to the failure you expect. Errors that soon go away: retry. A tool that stays down: fall back to another one. Values that matter: check them by a second route, and accept about twice as many calls (${run('pump', 'check').turns.length} instead of ${run('pump', 'stop').turns.length} here, even when nothing fails). For sending, paying and deleting: let the agent ask you first. Before it repeats one of these, it should check whether the first try worked, or use the same key.`] }
    ],
    words: [['agent', 'a program that plans, calls tools and reads results in a loop until its goal is met'], ['planner', 'the part that picks the next move; here seven rules, in most real agents a language model'], ['tool', 'a function the program can run for the planner'], ['argument', 'an input of a tool, such as the value to convert'], ['definition', 'the name, description and schema of a tool'], ['schema', 'the list of arguments a tool accepts, with their types'], ['JSON (JavaScript Object Notation)', 'the text format of the calls and results'], ['tool_use, tool_result', 'the two kinds of message: the call, and its answer. The id ties them together.'], ['is_error', 'the mark on a result that says the call failed'], ['observe', 'to read a result and decide whether the goal is met'], ['step limit', 'the most calls an agent may make in one job'], ['The planner still sees', 'how many of the last results are in its memory; older ones are gone'], ['notes', 'a list of accepted values that the agent keeps, whatever it still sees'], ['forgets', 'the tag on a result after which an older value was out of sight'], ['read, calc, conv, send, save, look', 'the boxes of the scenario board: the calls of a run, in order'], ['silent failure', 'a wrong result without an error message'], ['judge', 'a person or a program that compares a result with its source'], ['transcript', 'the list of calls in the column of an agent'], ['goal', 'one value the job needs, or the delivery'], ['route', 'one way to reach a goal; most goals have two'], ['Next goal, Recover, …', 'the names of the seven rules; click “read them” to see all'], ['policy', 'what an agent does after a call fails'], ['503 Service unavailable', 'an error message: the tool is down and did nothing'], ['Timeout, tool never ran', 'no reply, and nothing happened'], ['Timeout, but the tool ran', 'no reply, but the work was done'], ['Malformed arguments', 'a call the schema refuses'], ['First call only, Every call', 'whether the tool recovers or stays broken'], ['idempotency key', 'a label that marks two sends as the same one, so the second is ignored'], ['outbox', 'the emails that really went out'], ['verdict', 'the judgment of the lab: it compares the final state with the right answer'], ['Done another way', 'the agent saved the right line as a draft. If only the reply was lost, the email went out too.'], ['repeated, Duplicates sent', 'the same email went out more than once'], ['Guess first', 'a tab that hides the result until you pick an answer'], ['p, n, r', 'the chance that one try works, the calls a job needs, the extra tries'], ['c, w, s', 'the chances that a call ends correct, wrong without notice, or with a stop; they add up to 1'], ['Broken stays broken', 'if a call fails once, every retry of it fails too'], ['One call is weaker', 'one of the n calls gets its own, lower chance'], ['Half errors, half wrong values', 'one failure in two is silent, on average'], ['same luck', 'A and B use the same random numbers, so only the policy differs'], ['dotted gold square', 'a call that failed first and was then repaired'], ['standard error (SE)', 'how far a simulated share usually lies from the true one; four times as many jobs halve it'], ['± 2 standard errors', 'the band that holds the share in about 95 of 100 simulations with this number of jobs, if enough jobs finish and enough fail'], ['▲ formula', 'the mark under a bar: the share the formula gives'], ['empty square', 'a call that was not made, because the job had ended'], ['P⁵, 5 of 5', 'the chance that five separate jobs all finish correctly'], ['token', 'a piece of a word; language models read and count text in tokens'], ['context window', 'the most text a model can read at once'], ['least privilege', 'giving a program only the tools it needs'], ['private data, untrusted text, way out', 'the three things a leak needs'], ['Harm in 20 runs', 'how many of 20 runs leaked the code or changed the summary'], ['campus.example', 'a made-up address; names ending in .example are reserved for examples'], ['multi-agent', 'several agents that share one job. This lab does not show it: A and B work apart.']]
  };
  T.lessons.forEach(l => { if (STEPS[l.id]) l.steps = () => once('steps ' + l.id, STEPS[l.id]); });
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = A.SCENARIOS.flatMap(s => s.variants.map(v => () => res(s.key, v.key))).concat([() => jobs('stop'), () => jobs('retry'), () => Object.keys(FAIL).forEach(r => POL.forEach(([p]) => tab(r, p))), () => { sizes('stop'); sizes('check'); }]).concat(T.lessons.filter(l => l.steps).map(l => l.steps));
  T._check = { open, res, STEPS, sizes, run, tab, harm, jobOK, done, calls, prob, LOST };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).agents = T;
})();
