/* The tutorial of the Search and planning lab: the content only (tutorial.js lays it out). The lessons on the basic searches
   follow the same two cells of one small maze (SMALL in search-algo.js); the lesson on game trees uses the textbook tree of the
   lab; the others show the runs of a scenario. Every picture, count and cost is computed here with search-algo.js on the same
   maze and settings the "Show it in the lab" buttons open, so the picture and the lab always agree. */
(function () {
  'use strict';
  const A = window.PGA.search, K = PG.tut, { N, W, same } = K, once = K.memo();
  const n0 = v => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : K.f(v, 2));   // 13, but 7.28

  /* ---------- the mazes ---------- */
  const SMALL = A.SMALL;
  const MAZES = {
    small: { name: 'The small maze', set: { gen: 'empty', terr: 0, g: SMALL } },   // Empty: so the Generator box does not name another maze
    lake: { name: 'Field with a lake', set: { gen: 'field', seed: 3, terr: 0 } },
    rooms: { name: 'Rooms with mud and water', set: { gen: 'rooms', seed: 1, terr: 1 } },
    maze: { name: 'Narrow corridors', set: { gen: 'maze', seed: 4, terr: 0 } }
  };
  const BASE = { mode: 'path', size: 's', diag: 0 };
  const grid = (key, diag) => once(['grid', key, !!diag].join(), () => A.gridOf(Object.assign({}, BASE, MAZES[key].set, { diag: diag ? 1 : 0 })));
  // the search after k turns (all of them without k); o = { h, w }
  const at = (key, algo, k, o) => once(['at', key, algo, k, JSON.stringify(o || 0)].join(), () => { const S = A.create(grid(key), algo, Object.assign({ h: 'manhattan', w: 1 }, o)); for (let i = 0; (k == null || i < k) && !S.done; i++) S.step(); return S; });
  const G = grid('small'), id = (x, y) => (y - 1) * G.W + x - 1, xy = s => `(${s % G.W + 1}, ${Math.floor(s / G.W) + 1})`, P = s => N(xy(s));
  const run = (algo, k, o) => at('small', algo, k, o), turn = (S, s) => S.order[s] + 1, moves = S => S.path.length - 1, inMud = S => S.path.slice(1).filter(s => G.cost[s] === 5).length;
  const NEXT = id(2, 3), MUD = id(3, 3), OPEN = id(2, 4), LAST = id(7, 5), MUD2 = id(8, 5), WAY = id(7, 6);   // the cells the lessons follow
  const cells = v => `${v} cell${v === 1 ? '' : 's'}`, openCells = G.cost.filter(c => c > 0).length;

  /* ---------- drawing ---------- */
  // one maze in the box b = [x, y, w, h], in the lab's colors. S: a search (or null). o = { num: s => text in the cell, or order: true for the
  // numbers of the turns, bold: s => true, rings: [[s, color], …], path: true, route: [s, …] (a broad pale line) }
  function maze(ctx, b, g, S, C, o) {
    o = o || {}; const cs = Math.min(b[2] / g.W, b[3] / g.H), ox = b[0] + (b[2] - cs * g.W) / 2, oy = b[1] + (b[3] - cs * g.H) / 2, front = S ? S.inFrontier() : new Set(), big = cs >= 16;
    const X = s => ox + (s % g.W + 0.5) * cs, Y = s => oy + (Math.floor(s / g.W) + 0.5) * cs, line = (p, col, lw) => { ctx.beginPath(); p.forEach((s, i) => (i ? ctx.lineTo(X(s), Y(s)) : ctx.moveTo(X(s), Y(s)))); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.stroke(); };
    for (let s = 0; s < g.W * g.H; s++) {
      const x = X(s) - cs / 2, y = Y(s) - cs / 2, c = g.cost[s];
      ctx.fillStyle = c === 0 ? (C.dark ? PG.mix(C.slate, C.surface, 0.3) : PG.mix(C.slate, C.ink, 0.3)) : c === 5 ? PG.mix(C.surface, C.gold, 0.42) : c === 10 ? PG.mix(C.surface, C.blue, 0.42) : C.surface; ctx.fillRect(x, y, cs + 0.4, cs + 0.4);
      if (S && c > 0 && S.order[s] >= 0) { const t = S.order[s] / Math.max(1, S.expanded), two = S.algo === 'bibfs', base = two && S.sideOf[s] === 1 ? C.purple : C.teal; ctx.fillStyle = PG.rgba(PG.mix(base, two ? base : C.purple, t * 0.8), 0.32 + 0.25 * (1 - t)); ctx.fillRect(x, y, cs + 0.4, cs + 0.4); }
      if (c === 5 && big) { ctx.fillStyle = PG.rgba(C.gold, 0.9); [[0.2, 0.86], [0.8, 0.86]].forEach(q => { ctx.beginPath(); ctx.arc(x + cs * q[0], y + cs * q[1], cs * 0.06, 0, 7); ctx.fill(); }); }
    }
    if (big) { ctx.strokeStyle = C.line; ctx.lineWidth = 0.7; ctx.beginPath(); for (let i = 0; i <= g.W; i++) { ctx.moveTo(ox + i * cs, oy); ctx.lineTo(ox + i * cs, oy + g.H * cs); } for (let j = 0; j <= g.H; j++) { ctx.moveTo(ox, oy + j * cs); ctx.lineTo(ox + g.W * cs, oy + j * cs); } ctx.stroke(); }
    front.forEach(s => { ctx.strokeStyle = C.gold; ctx.lineWidth = Math.max(1.2, cs * 0.11); ctx.strokeRect(X(s) - cs * 0.38, Y(s) - cs * 0.38, cs * 0.76, cs * 0.76); });
    if (o.route) line(o.route, PG.rgba(C.rose, 0.35), cs * 0.5);
    const path = o.path && S && S.path.length ? S.path : null, lw = Math.max(2, cs * 0.2);
    if (path) { line(path, C.surface, lw + 2.5); line(path, C.orange, lw); }
    if (big) for (let s = 0; s < g.W * g.H; s++) {
      if (g.cost[s] === 0 || s === g.start || s === g.goal) continue;
      const v = o.num ? o.num(s) : o.order && S.order[s] >= 0 ? S.order[s] + 1 : null;
      if (v != null) PG.text(ctx, String(v), X(s), Y(s) + 0.5, { C, size: Math.max(11, Math.min(12.5, cs * 0.46)), align: 'center', bold: front.has(s) || (o.bold && o.bold(s)), color: C.ink, halo: !!(path && path.includes(s)) || !!o.route });
    }
    [[g.start, C.green, 'S'], [g.goal, C.rose, 'G']].forEach(([s, col, t]) => {
      const r = Math.max(2.6, cs * 0.42); ctx.beginPath(); if (!big && t === 'G') ctx.rect(X(s) - r, Y(s) - r, 2 * r, 2 * r); else ctx.arc(X(s), Y(s), r, 0, 7);
      ctx.fillStyle = col; ctx.fill(); if (big) PG.text(ctx, t, X(s), Y(s) + 0.5, { C, size: Math.max(11, cs * 0.45), align: 'center', bold: true, color: C.surface });
    });
    (o.rings || []).forEach(([s, col]) => { ctx.strokeStyle = C[col || 'ink']; ctx.lineWidth = 2.8; ctx.strokeRect(X(s) - cs / 2 + 1, Y(s) - cs / 2 + 1, cs - 2, cs - 2); });
    ctx.strokeStyle = C.ink2; ctx.lineWidth = 1; ctx.strokeRect(ox, oy, cs * g.W, cs * g.H);
  }
  const pic = (S, o) => (ctx, w, h, C) => maze(ctx, [4, 4, w - 8, h - 8], G, S, C, o);
  // two mazes, one above the other, each with its name
  const pair = (a, b, o) => (ctx, w, h, C) => [[a, 'Breadth-first'], [b, 'Depth-first']].forEach(([S, name], i) => { const y = i * h / 2; PG.text(ctx, name, w / 2, y + 11, { C, bold: true, size: 12.5, align: 'center' }); maze(ctx, [4, y + 21, w - 8, h / 2 - 26], G, S, C, o); });
  // the frontier as a line of cells; the first one leaves next, the new ones carry a mark
  function rowOf(ctx, w, y, title, list, fresh, note, C) {
    const n = list.length, gap = 5, bw = Math.min(56, (w - 16 - gap * (n - 1)) / n), x0 = (w - bw * n - gap * (n - 1)) / 2;
    PG.text(ctx, title, x0, y, { C, bold: true, size: 12.5 });
    list.forEach((s, i) => { const x = x0 + i * (bw + gap), on = i === 0; K.box(ctx, x, y + 13, bw, 30, '', on ? C.purple : C.gold, C, { on }); PG.text(ctx, xy(s).replace(' ', ''), x + bw / 2, y + 28.5, { C, size: 11.5, bold: on, align: 'center' }); PG.text(ctx, on ? 'next' : fresh.includes(s) ? 'new' : '', x + bw / 2, y + 53, { C, size: 11, align: 'center', bold: on, color: on ? C.purple : C.ink2 }); });
    if (fresh.includes(list[0])) PG.text(ctx, note, x0, y + 70, { C, size: 11, color: C.ink2 }); else PG.text(ctx, note, x0 + bw * n + gap * (n - 1), y + 70, { C, size: 11, color: C.ink2, align: 'right' });
  }

  /* ---------- the game tree ---------- */
  const LEAVES = [3, 12, 8, 2, 4, 6, 14, 5, 2], TREE = A.tree(3, 2, LEAVES), AB = A.alphabeta(TREE, { prune: true, order: 'given' }), evAfter = f => AB.events.findIndex(f) + 1, used = order => A.alphabeta(TREE, { prune: true, order }).visitedLeaves.length;
  const tree = (k, o) => (ctx, w, h, C) => {
    o = o || {}; const { st } = A.replay(TREE, AB.events, k), x0 = 34, sp = (w - x0 - 4) / 9, y = [24, h * 0.5, h - 20], r = Math.min(13, sp * 0.62), pos = TREE.nodes.map(nd => (nd.kids.length ? null : [x0 + (nd.leaf + 0.5) * sp, y[2]]));
    for (let i = 3; i >= 0; i--) { const q = TREE.nodes[i].kids.map(c => pos[c][0]); pos[i] = [(Math.min(...q) + Math.max(...q)) / 2, y[TREE.nodes[i].depth]]; }
    PG.text(ctx, 'MAX', 4, y[0], { C, bold: true, size: 11.5, color: C.blue }); PG.text(ctx, 'MIN', 4, y[1], { C, bold: true, size: 11.5, color: C.orange });
    TREE.nodes.forEach(nd => nd.kids.forEach(c => {
      const a = pos[nd.id], b = pos[c], cut = st[c].pruned, on = o.best && nd.id === 0 && c === o.best; ctx.beginPath(); ctx.moveTo(a[0], a[1] + r * 0.7); ctx.lineTo(b[0], b[1] - r * 0.8);
      ctx.setLineDash(cut ? [3, 3] : []); ctx.strokeStyle = on ? C.green : cut ? PG.rgba(C.ink2, 0.5) : st[c].visited ? C.ink2 : PG.rgba(C.ink2, 0.5); ctx.lineWidth = on ? 4 : st[c].visited ? 2 : 1.2; ctx.stroke(); ctx.setLineDash([]);
      if (cut) { const mx = a[0] + (b[0] - a[0]) * 0.72, my = a[1] + (b[1] - a[1]) * 0.72; ctx.strokeStyle = C.warn; ctx.lineWidth = 2.6; ctx.beginPath(); ctx.moveTo(mx - 5, my - 5); ctx.lineTo(mx + 5, my + 5); ctx.moveTo(mx + 5, my - 5); ctx.lineTo(mx - 5, my + 5); ctx.stroke(); }
    }));
    TREE.nodes.forEach(nd => {
      const [x, yy] = pos[nd.id], s = st[nd.id], leaf = !nd.kids.length, col = leaf ? C.slate : nd.max ? C.blue : C.orange, q = r * (nd.max ? -1 : 1), known = leaf || (s.visited && isFinite(s.v));
      ctx.beginPath(); if (leaf) ctx.rect(x - sp * 0.44, yy - 10, sp * 0.88, 20); else { ctx.moveTo(x, yy + q * 1.25); ctx.lineTo(x + r * 1.35, yy - q * 0.85); ctx.lineTo(x - r * 1.35, yy - q * 0.85); ctx.closePath(); }
      ctx.fillStyle = PG.mix(C.surface, col, s.pruned ? 0.05 : s.done ? 0.42 : 0.14); ctx.fill(); ctx.setLineDash(s.pruned ? [3, 3] : []); ctx.strokeStyle = o.on === nd.id ? C.ink : col; ctx.lineWidth = o.on === nd.id ? 3 : 1.6; ctx.stroke(); ctx.setLineDash([]);
      if (known) PG.text(ctx, String(leaf ? nd.value : s.v), x, yy + (leaf ? 0.5 : -q * 0.15), { C, size: 12, bold: true, align: 'center', color: s.pruned ? C.ink2 : C.ink });
      if (nd.depth === 1) PG.text(ctx, 'ABC'[nd.id - 1], x + r * 1.35 + 4, yy - 4, { C, size: 12, bold: true });
    });
  };

  /* ---------- the lessons, step by step ---------- */
  const STEPS = {
    start() {
      const S = run('bfs'), t = turn(S, MUD), q = S.info[MUD], fresh = q.relax.filter(r => r.act === 'push').map(r => r.s), m = inMud(S), len = moves(S), before = run('bfs', t - 1), after = run('bfs', t);
      return { ok: q.cells - 1 + fresh.length === q.cellsAfter && (len - m) + 5 * m === S.cost, loop: { from: 2, to: 3, ask: 'Is the next cell the goal?', back: 'No: do steps 2 and 3 again', on: 'yes' }, list: [
        { t: 'Start', d: 'Put the start S in the frontier, the list of cells that wait.', alt: 'The small maze with a start S, a goal G, mud and walls', tex: '\\text{state}=(\\text{column},\\ \\text{row})', draw: pic(null, { rings: [[MUD]] }),
          n: [`S is ${P(G.start)} and the goal G is ${P(G.goal)}. Entering open ground costs 1, and mud (dotted) costs 5. The solid blocks are walls.`, `Follow the ringed mud cell, ${P(MUD)}.`] },
        { t: 'Take', d: 'Take one cell out of the frontier (gold squares).', alt: `The maze after ${t - 1} turns: the ringed cell waits in the frontier`, rule: 'Which one? That is the main difference between the methods.', draw: pic(before, { order: true, rings: [[MUD]] }),
          n: [`This is breadth-first search after ${t - 1} turns. The numbers show the order.`, `${cells(q.cells)} wait. It takes ${P(MUD)} as cell number ${t}.`] },
        { t: 'Expand', d: 'Try every move out of it. Cells not seen before join the frontier.', alt: 'The ringed cell is explored and two new cells wait', tex: `${q.cells}-1+${fresh.length}=${q.cellsAfter}\\ \\text{waiting}`, draw: pic(after, { num: s => (fresh.includes(s) ? '+' : after.order[s] >= 0 ? after.order[s] + 1 : null), rings: [[MUD]] }),
          n: [`${P(MUD)} is now <b>explored</b>: finished.`, `New (+): ${fresh.map(P).join(' and ')}. The other neighbors were known already.`] },
        { t: 'Done', d: 'Take G and stop. Follow the parents back to S: that is the path.', alt: 'The finished search with its path from S to G', tex: `\\text{cost}=${len - m}\\cdot 1+${m}\\cdot 5=${S.cost}`, draw: pic(S, { path: true }),
          n: [`G is taken as cell number ${S.expanded}. A <b>parent</b> is the cell a cell was reached from.`, `The path has ${len} moves, ${m} of them into mud.`] }] };
    },
    blind() {
      const B = run('bfs'), D = run('dfs'), k = 12, b2 = run('bfs', 2), d2 = run('dfs', 2), one = run('bfs', 1), fresh = [id(1, 1), id(2, 2)], qb = b2.top(9).map(e => e.s), qd = d2.top(9).map(e => e.s), place = qd.indexOf(NEXT) + 1;
      return { ok: qb[0] === NEXT && qb.length === 4 && qd.length === 4 && fresh.every(s => qb.includes(s) && qd.includes(s)) && turn(B, NEXT) === 3 && D.order[NEXT] < 0, loop: { from: 2, to: 3, ask: 'Is the next cell the goal?', back: 'No: do steps 2 and 3 again', on: 'yes' }, list: [
        { t: 'Start', d: 'Both expand the start. Its neighbors wait.', alt: 'Both searches after the first turn: three neighbors of the start wait', rule: 'Same maze, same frontier', draw: pair(one, run('dfs', 1), { rings: [[NEXT]] }),
          n: [`Moves have a fixed order: up, right, down, left. The stack gets them in reverse, so that up ends on top.`, `Follow the ringed cell ${P(NEXT)}, to the right of S.`] },
        { t: 'Take', d: 'Breadth-first takes the oldest cell, depth-first the newest.', alt: 'The waiting cells as a queue and as a stack', rule: 'Queue: first in, first out.<br>Stack: last in, first out.',
          draw: (ctx, w, h, C) => { rowOf(ctx, w, h * 0.16, 'Breadth-first: a queue', qb, fresh, 'new cells join at the back', C); rowOf(ctx, w, h * 0.61, 'Depth-first: a stack', qd, fresh, 'new cells go on top', C); },
          n: [`The last turn of both expanded ${P(id(1, 2))}, so ${fresh.map(P).join(' and ')} are new.`, `${P(NEXT)} is next in the queue, but only number ${place} on the stack.`] },
        { t: 'Expand', d: 'New neighbors join the line. One search grows in rings, the other follows one trail.', alt: `Both searches after ${k} turns`, rule: 'The rule shapes the search', draw: pair(run('bfs', k), run('dfs', k), { order: true, rings: [[NEXT]] }),
          n: [`After ${k} turns: breadth-first took ${P(NEXT)} as number ${turn(B, NEXT)}.`, `Depth-first left it waiting and is already at ${P(D.seq[k - 1])}.`] },
        { t: 'Done', d: 'Two very different paths.', alt: 'The two finished searches with their paths', rule: 'Breadth-first: the fewest moves.<br>Depth-first: no promise.', draw: pair(B, D, { path: true, rings: [[NEXT]] }),
          n: [`Breadth-first: ${moves(B)} moves after expanding ${cells(B.expanded)}.`, `Depth-first: ${moves(D)} moves, but only ${cells(D.expanded)}. It never took ${P(NEXT)}.`] }] };
    },
    ucs() {
      const S = run('ucs'), t = turn(S, NEXT), q = S.info[NEXT], r = s => q.relax.find(e => e.s === s), a = r(MUD), b = r(OPEN), S0 = run('ucs', t - 1), S1 = run('ucs', t), g = T => s => (isFinite(T.G[s]) && T.seen[s] ? n0(T.G[s]) : null);
      return { ok: a.ng === q.g + 5 && b.ng === q.g + 1 && S.info[MUD].g === a.ng && S0.top(1)[0].s === NEXT, loop: { from: 2, to: 3, ask: 'Is the next cell the goal?', back: 'No: do steps 2 and 3 again', on: 'yes' }, list: [
        { t: 'Start', d: 'Every cell has a price for entering it. The start has paid nothing.', alt: 'The price of every cell: 1 for open ground, 5 for mud', tex: 'g(S)=0', draw: pic(null, { num: s => G.cost[s], bold: s => G.cost[s] > 1, rings: [[MUD]] }),
          n: ['Open ground costs 1 and mud 5.', `Follow the ringed mud cell ${P(MUD)} again.`] },
        { t: 'Take', d: 'Take the waiting cell with the lowest cost so far, g.', alt: `The costs so far after ${t - 1} turns`, tex: 'n=\\arg\\min\\, g(n)', draw: pic(S0, { num: g(S0), rings: [[NEXT]] }),
          n: [`Numbers: g. Turn ${t} takes ${P(NEXT)}, with ${N(`g = ${q.g}`)}.`, `${P(id(1, 4))} has 1 too. In a tie, the cell that joined first goes first.`] },
        { t: 'Expand', d: 'Each neighbor m: cost so far plus its price. Keep it if it is the cheapest way in.', alt: 'The neighbors get their cost: 6 for mud, 2 for open ground', tex: 'g_{\\text{new}}(m)=g(n)+c(m)', draw: pic(S1, { num: g(S1), rings: [[MUD]] }),
          n: [`Mud ${P(MUD)}: ${N(`${q.g} + ${a.c} = ${a.ng}`)}.`, `Open ${P(OPEN)}: ${N(`${q.g} + ${b.c} = ${b.ng}`)}. So the mud has to wait longer.`] },
        { t: 'Done', d: 'When the goal is taken, its g is the cheapest cost.', alt: 'The finished search; the path avoids all mud', tex: `g(G)=${S.cost}`, draw: pic(S, { path: true, rings: [[MUD]] }),
          n: [`The mud cell waited until turn ${turn(S, MUD)}. The path goes around all mud: ${moves(S)} moves, cost ${N(S.cost)}.`, `The price: it expanded ${S.expanded === openCells ? `all ${openCells} cells` : `${S.expanded} of the ${openCells} cells`} that are not walls.`] }] };
    },
    greedy() {
      const S = run('greedy'), h = s => S.H(s), dx = Math.abs(MUD % G.W - G.goal % G.W), dy = Math.abs(Math.floor(MUD / G.W) - Math.floor(G.goal / G.W)), t = turn(S, MUD), S0 = run('greedy', t - 1), trap = id(10, 3), k = 13, S2 = run('greedy', k), hs = A.costToGo(G);
      const route = Array.from({ length: dx + 1 }, (_, i) => MUD + i).concat(Array.from({ length: dy }, (_, i) => MUD + dx + (i + 1) * G.W)), lab = T => s => (T.seen[s] ? n0(h(s)) : null);
      return { ok: dx + dy === h(MUD) && S0.top(1)[0].s === MUD && h(OPEN) === h(MUD) && turn(S, trap) <= k, loop: { from: 2, to: 3, ask: 'Is the next cell the goal?', back: 'No: do steps 2 and 3 again', on: 'yes' }, list: [
        { t: 'Estimate', d: 'Guess how far every cell is from the goal: h.', alt: 'The estimate h on every cell, with the columns and rows from the ringed cell to the goal', tex: 'h(n)=|\\Delta x|+|\\Delta y|', draw: pic(null, { num: s => h(s), route, rings: [[MUD]] }),
          n: [`From ${P(MUD)} the goal is ${dx} columns and ${dy} rows away: ${N(`h = ${dx} + ${dy} = ${h(MUD)}`)}.`, 'Walls and mud are not counted.'] },
        { t: 'Take', d: 'Take the waiting cell with the lowest h.', alt: `The estimates after ${t - 1} turns; the ringed mud cell is next`, tex: 'n=\\arg\\min\\, h(n)', draw: pic(S0, { num: lab(S0), rings: [[MUD]] }),
          n: [`Turn ${t}: ${P(MUD)} has ${N(`h = ${h(MUD)}`)} and is taken, mud or not.`, `${P(OPEN)} has ${h(OPEN)} too, but it joined later.`] },
        { t: 'Expand', d: 'New neighbors get their own h. The cost paid does not decide who is next.', alt: `After ${k} turns the search has filled a dead end above the wall`, rule: 'Small h can still mean a dead end', draw: pic(S2, { num: lab(S2), rings: [[trap]] }),
          n: [`${P(trap)} looks great with ${N(`h = ${h(trap)}`)}, but a wall is in the way. The true cost from there is ${N(hs[trap])}.`, `So the search has to go back.`] },
        { t: 'Done', d: 'Fast, but the path can be expensive.', alt: 'The finished search; the path goes straight through the mud', tex: `g(G)=${S.cost}`, draw: pic(S, { path: true, rings: [[MUD]] }),
          n: [`Only ${cells(S.expanded)}, against ${run('ucs').expanded} for uniform cost.`, `But the path wades through ${inMud(S)} mud cells and costs ${N(S.cost)}. The cheapest costs ${N(run('ucs').cost)}.`] }] };
    },
    astar() {
      const S = run('astar'), t = turn(S, NEXT), q = S.info[NEXT], r = s => q.relax.find(e => e.s === s), h = s => S.H(s), a = r(MUD), b = r(OPEN), S0 = run('astar', t - 1), S1 = run('astar', t), f = T => s => (T.seen[s] ? n0(T.G[s] + h(s)) : null), fm = a.ng + h(MUD), fo = b.ng + h(OPEN), U = run('ucs');
      return { ok: S0.top(1)[0].s === NEXT && h(id(1, 4)) === q.h && S0.G[id(1, 4)] === q.g && a.ng === q.g + 5 && b.ng === q.g + 1 && q.pri === q.g + q.h && fm > S.cost && S.order[MUD] < 0 && S.G[MUD] === a.ng && S1.top(1)[0].s === OPEN && S.cost === U.cost, loop: { from: 2, to: 3, ask: 'Is the next cell the goal?', back: 'No: do steps 2 and 3 again', on: 'yes' }, list: [
        { t: 'Start', d: 'Score a cell by the cost so far plus the estimate to go.', alt: 'The start with its three waiting neighbors and their scores f', tex: 'f(n)=g(n)+h(n)', draw: pic(S0, { num: f(S0), rings: [[NEXT]] }),
          n: [`Numbers: f. The start has ${N(`f = 0 + ${h(G.start)} = ${h(G.start)}`)}.`, `Its ringed neighbor ${P(NEXT)}: ${N(`f = ${q.g} + ${q.h} = ${q.pri}`)}.`] },
        { t: 'Take', d: 'Take the waiting cell with the lowest f.', alt: 'The ringed cell is taken; its neighbors join with their scores', tex: 'n=\\arg\\min\\, f(n)', draw: pic(S1, { num: f(S1), rings: [[NEXT]] }),
          n: [`Turn ${t} takes ${P(NEXT)}. ${P(id(1, 4))} has ${N(`f = ${S0.G[id(1, 4)]} + ${h(id(1, 4))} = ${S0.G[id(1, 4)] + h(id(1, 4))}`)} too.`, 'In a tie the smaller h goes first. Here h is the same as well, so the cell that joined first goes first.'] },
        { t: 'Expand', d: 'Each neighbor m: keep the new g if it is the cheapest way in, then add h.', alt: `After ${turn(S, LAST)} turns the search has followed the open ground; the mud still waits`, tex: '\\begin{gathered}g_{\\text{new}}(m)=g(n)+c(m)\\\\f(m)=g(m)+h(m)\\end{gathered}', draw: pic(run('astar', turn(S, LAST)), { num: f(run('astar', turn(S, LAST))), rings: [[MUD]] }),
          n: [`Mud ${P(MUD)}: ${N(`g = ${q.g} + 5 = ${a.ng}`)}, ${N(`f = ${a.ng} + ${h(MUD)} = ${fm}`)}.`, `Open ${P(OPEN)}: ${N(`g = ${q.g} + 1 = ${b.ng}`)}, ${N(`f = ${b.ng} + ${h(OPEN)} = ${fo}`)}. It goes next. The picture shows turn ${turn(S, LAST)}: the mud still waits.`] },
        { t: 'Done', d: 'The cheapest path, with far less searching.', alt: 'The finished search with the cheapest path', tex: `f(G)=${S.cost}+0=${S.cost}`, draw: pic(S, { path: true, rings: [[MUD]] }),
          n: [`Cost ${N(S.cost)}, as cheap as uniform cost, with ${S.expanded} cells instead of ${U.expanded}.`, `The mud cell never got its turn: its ${N(`f = ${fm}`)} is above ${S.cost}.`] }] };
    },
    game() {
      const nd = i => TREE.nodes[i], kids = i => nd(i).kids.map(c => nd(c).value), kA = evAfter(e => e.type === 'update' && e.node === 0 && e.child === 1), kB = evAfter(e => e.type === 'prune'), cut = AB.events[kB - 1], alpha = cut.alpha, C1 = kids(3), end = AB.events.length;
      const vals = [1, 2, 3].map(i => AB.events.find(e => e.type === 'exit' && e.node === i).value);
      return { ok: vals[0] === Math.min(...kids(1)) && alpha === vals[0] && cut.v === kids(2)[0] && cut.v <= alpha && vals[2] === Math.min(...C1) && AB.value === Math.max(...vals) && AB.value === A.minimaxValue(TREE, 0), loop: { from: 2, to: 3, ask: 'Another branch left?', back: 'Yes: search it, and cut when you can', on: 'no' }, list: [
        { t: 'The tree', d: 'You (MAX) move first, then your opponent (MIN). Then the game ends with a score.', alt: 'A game tree: a MAX node, three MIN nodes A, B and C, and nine leaves', tex: '\\text{MAX}\\to\\text{MIN}\\to\\text{score}', draw: tree(0),
          n: ['You want a high score, your opponent a low one.', `Three moves, <b>A</b>, <b>B</b> and <b>C</b>, with three answers each: ${LEAVES.length} end positions, the <b>leaves</b>.`] },
        { t: 'MIN answers', d: 'Your opponent picks the lowest score in the branch.', alt: 'Branch A is searched and returns 3', tex: 'v=\\min_{m}\\,v(m)', draw: tree(kA, { on: 1 }),
          n: [`Branch A: ${W(`min(${kids(1).join(', ')}) = ${vals[0]}`)}.`, `So move A is worth ${vals[0]} to you. Remember it as ${N(`α = ${alpha}`)}: you can already get that much.`] },
        { t: 'Cut', d: 'Stop a branch when it cannot beat what you have.', alt: 'In branch B the first leaf is 2, and the other two leaves are cut', tex: 'v\\le\\alpha\\ \\Rightarrow\\ \\text{skip the rest}', draw: tree(kB, { on: 2 }),
          n: [`Branch B: the first leaf is ${cut.v}. Your opponent can hold you to ${cut.v} or less there, and ${N(`${cut.v} ≤ ${alpha}`)}.`, `B can never beat A, so its other leaves (${kids(2).slice(1).join(' and ')}) are not even looked at.`] },
        { t: 'MAX chooses', d: 'You pick the branch with the highest value.', alt: 'The finished tree: move A is best, with value 3', tex: 'v=\\max_{m}\\,v(m)', draw: tree(end, { best: 1 }),
          n: [`Branch C: ${W(`min(${C1.join(', ')}) = ${vals[2]}`)}. Its bad leaf comes last, so nothing is cut.`, `${W(`max(${vals.join(', ')}) = ${AB.value}`)}: play A. Only ${AB.visitedLeaves.length} of ${LEAVES.length} leaves were needed.`] }] };
    }
  };
  /* ---------- the scenarios of the lab ---------- */
  // version v of scenario k, finished, as the lab shows it, and the settings that open it
  const vi = (k, v) => A.scenario(k).variants.findIndex(q => q.key === v), SC = (k, v) => once(['sc', k, v].join(), () => A.fromLink(A.scenarioSet(A.scenario(k), vi(k, v))));
  const open = (k, v) => Object.assign({}, A.scenarioSet(A.scenario(k), vi(k, v)), { sn: k, sv: v }), no = id => T.lessons.findIndex(l => l.id === id) + 1;
  const big = (k, v) => (ctx, w, h, C) => maze(ctx, [4, 4, w - 8, h - 8], SC(k, v).g, SC(k, v).S, C, { path: true }), work = (k, v) => `${N(cells(SC(k, v).S.expanded))}, cost ${N(n1(SC(k, v).S.cost))}`, n1 = v => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : K.f(v, 1));
  const T_ = (ctx, C, s, x, y, o) => PG.text(ctx, s, x, y, Object.assign({ C, size: 11.5, halo: true, bold: true }, o)), dot = (ctx, x, y, col, C) => { ctx.beginPath(); ctx.arc(x, y, 4.5, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1.5; ctx.stroke(); };
  // an endless open field: the cells at most k moves from the start, and what two searches that meet halfway cover
  const area = k => 1 + 2 * k * (k + 1), growth = (ctx, w, h, C) => {
    const v = K.axes(ctx, w, h, C, { x0: 0, x1: 17, y0: 0, y1: 600 }, { x: 'moves to the goal', y: 'cells', xt: [[0, '0'], [4, '4'], [8, '8'], [12, '12'], [16, '16']], yt: [[0, '0'], [200, '200'], [400, '400'], [600, '600']] }), xs = [0, 2, 4, 6, 8, 10, 12, 14, 16];
    K.line(ctx, v, xs.map(k => [k, area(k)]), C.teal, 2.8); K.line(ctx, v, xs.map(k => [k, 2 * area(k / 2)]), C.purple, 2.8); dot(ctx, v.X(16), v.Y(area(16)), C.teal, C); dot(ctx, v.X(16), v.Y(2 * area(8)), C.purple, C);
    if (w < 260) { T_(ctx, C, '1 search', v.X(11), v.Y(430), { align: 'right', color: C.teal }); T_(ctx, C, '2', v.X(16.9), v.Y(150), { align: 'right', color: C.purple }); }
    else { T_(ctx, C, 'one search', v.X(13) - 6, v.Y(area(13)), { align: 'right', color: C.teal }); T_(ctx, C, 'two searches', v.X(16.6), v.Y(120), { align: 'right', color: C.purple }); }
  };
  // one diagonal move, and how Manhattan counts it
  const diagonal = (ctx, w, h, C) => {
    const cs = Math.min((w - 40) / 5, (h - 60) / 2), slim = w < 260, y0 = (h - 2 * cs) / 2, two = (x0, title, col, pts, note) => {
      for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) { ctx.strokeStyle = C.line; ctx.lineWidth = 1.2; ctx.strokeRect(x0 + i * cs, y0 + j * cs, cs, cs); }
      const P = pts.map(([a, b]) => [x0 + (a + 0.5) * cs, y0 + (b + 0.5) * cs]); ctx.beginPath(); P.forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.strokeStyle = col; ctx.lineWidth = 4; ctx.lineJoin = 'round'; ctx.stroke();
      [[P[0], C.green, 'S'], [P[P.length - 1], C.rose, 'G']].forEach(([q, c, t]) => { ctx.beginPath(); ctx.arc(q[0], q[1], Math.min(14, cs * 0.3), 0, 7); ctx.fillStyle = c; ctx.fill(); PG.text(ctx, t, q[0], q[1] + 0.5, { C, size: 12, bold: true, align: 'center', color: C.surface }); });
      PG.text(ctx, title, x0 + cs, y0 - 14, { C, size: 12, bold: true, align: 'center' }); PG.text(ctx, note, x0 + cs, y0 + 2 * cs + 13, { C, size: 12, bold: true, align: 'center', color: col });
    };
    const gap = Math.max(20, (w - 4 * cs) / 3); two((w - 4 * cs - gap) / 2, slim ? 'real' : 'the real move', C.teal, [[0, 1], [1, 0]], slim ? '1.41' : 'costs √2 ≈ 1.41'); two((w - 4 * cs - gap) / 2 + 2 * cs + gap, 'Manhattan', C.orange, [[0, 1], [1, 1], [1, 0]], slim ? '2' : 'says 2');
  };
  // the maze of the scenario with a high estimate: where Manhattan says more than the way really costs
  const over = () => once('over', () => { const g = SC('high', 'man').g, hs = A.costToGo(g), all = [], bad = []; for (let s = 0; s < g.W * g.H; s++) if (g.cost[s] > 0 && isFinite(hs[s])) { all.push(s); if (A.hval(g, 'manhattan', s) > hs[s] + 1e-9) bad.push(s); } return { g, hs, all, bad: new Set(bad) }; });
  const overMap = (ctx, w, h, C) => {
    const { g, bad } = over(), cs = Math.min((w - 8) / g.W, (h - 8) / g.H), ox = (w - cs * g.W) / 2, oy = (h - cs * g.H) / 2;
    for (let s = 0; s < g.W * g.H; s++) { ctx.fillStyle = g.cost[s] === 0 ? (C.dark ? PG.mix(C.slate, C.surface, 0.3) : PG.mix(C.slate, C.ink, 0.3)) : bad.has(s) ? PG.mix(C.surface, C.orange, 0.6) : C.surface; ctx.fillRect(ox + (s % g.W) * cs, oy + Math.floor(s / g.W) * cs, cs + 0.4, cs + 0.4); }
    [[g.start, C.green, 0], [g.goal, C.rose, 1]].forEach(([s, col, sq]) => { const x = ox + (s % g.W + 0.5) * cs, y = oy + (Math.floor(s / g.W) + 0.5) * cs, r = Math.max(3.4, cs * 0.42); ctx.beginPath(); if (sq) ctx.rect(x - r, y - r, 2 * r, 2 * r); else ctx.arc(x, y, r, 0, 7); ctx.fillStyle = col; ctx.fill(); });
    ctx.strokeStyle = C.ink2; ctx.lineWidth = 1; ctx.strokeRect(ox, oy, cs * g.W, cs * g.H);
  };
  // Manhattan with diagonal moves on many mazes: how often A* still finds a cheapest path, and the worst extra cost
  const LUCK = () => once('luck', () => { const o = A.scenarioSet(A.scenario('high'), 2), D = []; for (let seed = 1; seed <= 30; seed++) { const R = A.fromLink(Object.assign({}, o, { seed })); if (R.S.found) D.push(R.S.cost / R.opt); } return { n: D.length, good: D.filter(v => v < 1 + 1e-9).length, worst: Math.max(...D) }; });
  // weighted A* on the lake: cells and cost against w
  const WS = [1, 1.5, 2, 3, 4, 5], lake = w => once('lake' + w, () => A.fromLink(Object.assign({}, A.scenarioSet(A.scenario('hurry'), 0), { w })));
  const weights = (ctx, w, h, C) => {
    const v = K.axes(ctx, w, h, C, { x0: 0.8, x1: 5.3, y0: 0, y1: 180 }, { x: 'weight w', y: '', xt: [[1, '1'], [2, '2'], [3, '3'], [4, '4'], [5, '5']], yt: [[0, '0'], [50, '50'], [100, '100'], [150, '150']] });
    [[q => lake(q).S.expanded, C.teal], [q => lake(q).S.cost, C.orange]].forEach(([f, col]) => { K.line(ctx, v, WS.map(q => [q, f(q)]), col, 2.8); WS.forEach(q => dot(ctx, v.X(q), v.Y(f(q)), col, C)); });
    T_(ctx, C, w < 260 ? 'cells' : 'cells expanded', v.X(1.35), v.Y(lake(1).S.expanded) - 4, { color: C.teal }); T_(ctx, C, w < 260 ? 'cost' : 'cost of the path', v.X(1.2), v.Y(lake(1).S.cost) - 13, { color: C.orange });
  };
  // the tree of the scenario on move order: which leaves are read
  const leafTree = v => (ctx, w, h, C) => {
    const R = SC('order', v), { st } = A.replay(R.T, R.AB.events, R.AB.events.length), sp = (w - 52) / R.T.leaves.length, pos = [], yOf = d => 18 + (h - 58) * d / R.T.d;
    R.T.leaves.forEach((id, i) => (pos[id] = [44 + (i + 0.5) * sp, yOf(R.T.d)])); for (let i = R.T.nodes.length - 1; i >= 0; i--) { const q = R.T.nodes[i]; if (q.kids.length) pos[i] = [(pos[q.kids[0]][0] + pos[q.kids[q.kids.length - 1]][0]) / 2, yOf(q.depth)]; }
    ['MAX', 'MIN', 'MAX'].forEach((t, d) => PG.text(ctx, t, 4, yOf(d), { C, bold: true, size: 11.5, color: d % 2 ? C.orange : C.blue }));
    R.T.nodes.forEach(q => q.kids.forEach(k => { const cut = st[k].pruned; ctx.beginPath(); ctx.moveTo(...pos[q.id]); ctx.lineTo(...pos[k]); ctx.setLineDash(cut ? [3, 3] : []); ctx.strokeStyle = cut ? PG.rgba(C.ink2, 0.5) : C.ink2; ctx.lineWidth = cut ? 1 : 1.8; ctx.stroke(); ctx.setLineDash([]); }));
    R.T.nodes.forEach(q => { const [x, y] = pos[q.id], cut = st[q.id].pruned, leaf = !q.kids.length, col = leaf ? C.teal : q.max ? C.blue : C.orange, r = leaf ? Math.min(7, sp * 0.4) : 7.5, k = q.max ? -1 : 1; ctx.beginPath(); if (leaf) ctx.rect(x - r, y - 6, 2 * r, 12); else { ctx.moveTo(x, y + k * r); ctx.lineTo(x + r, y - k * r * 0.8); ctx.lineTo(x - r, y - k * r * 0.8); ctx.closePath(); } ctx.fillStyle = cut ? C.surface : PG.mix(C.surface, col, 0.7); ctx.fill(); ctx.strokeStyle = cut ? PG.rgba(C.ink2, 0.6) : col; ctx.lineWidth = 1.3; ctx.stroke(); });
    PG.text(ctx, `${R.AB.visitedLeaves.length}${w < 260 ? '' : ' leaves'} read${w < 260 ? '' : ' (filled)'}, ${R.T.leaves.length - R.AB.visitedLeaves.length} skipped`, w / 2 + (w < 260 ? 0 : 16), h - 12, { C, size: 12, bold: true, align: 'center' });
  };
  // “as drawn” on many random trees: the average number of leaves read
  const DRAWN = () => once('drawn', () => { let t = 0; for (let i = 1; i <= 100; i++) t += A.alphabeta(A.tree(3, 3, A.randomLeaves('b3d3', i)), {}).visitedLeaves.length; return t / 100; });

  // two searches that meet (the lesson on starting from both ends)
  const BOTH = () => {
    const S = run('bibfs'), B = run('bfs'), [a, b] = S.meet, da = S.d[0][a], db = S.d[1][b];
    return { ok: da + 1 + db === S.best && S.best === moves(S) && moves(S) === moves(B), alt: 'Two searches, one from the start and one from the goal, that meet', intro: 'The same on the small maze of the last lesson.',
      draw: (ctx, w, h, C) => maze(ctx, [3, 3, w - 6, h - 6], G, S, C, { path: true }),
      steps: [`One search grows from S (teal), the other from G (purple). The one with fewer cells waiting goes next, one whole ring at a time.`, `They meet between ${P(a)}, ${da} moves from S, and ${P(b)}, ${db} moves from G. The ring is still finished, in case it holds a shorter connection.`, `The path: ${N(`${da} + 1 + ${db} = ${S.best}`)} moves.`],
      so: `The same ${moves(S)} moves as breadth-first search, with ${S.expanded} cells instead of ${B.expanded}. Like breadth-first it counts moves, not costs: this path costs ${n0(S.cost)}.` };
  };

  /* ---------- the comparison ---------- */
  const METHODS = [['bfs', 'Breadth-first', 'teal'], ['bibfs', 'Bidirec\u00ADtional', 'green'], ['dfs', 'Depth-first', 'slate'], ['ucs', 'Uniform cost', 'blue'], ['greedy', 'Greedy', 'rose'], ['astar', 'A*', 'purple'], ['wastar', 'Weighted A*, w = 2', 'orange']];
  const of = (d, m) => (m === 'wastar' ? at(d, 'astar', null, { w: 2 }) : at(d, m)), best = d => at(d, 'ucs').cost;
  const setOf = (d, m) => Object.assign({}, BASE, MAZES[d].set, { algo: m === 'wastar' ? 'astar' : m }, m === 'greedy' || m === 'astar' || m === 'wastar' ? { h: 'manhattan', w: m === 'wastar' ? 2 : 1 } : {});
  const small = o => Object.assign({}, BASE, MAZES.small.set, o), w2 = () => run('astar', null, { w: 2 });
  const heur = k => A.HEUR[k].f(7, 2);   // the ringed mud cell: 7 columns and 2 rows from the goal

  const T = {
    title: 'Search and planning, from zero',
    lead: 'One small maze, one method after the other. The pictures are real runs, and every button opens the same run in the lab above.',
    lab: s => {
      if (s.mode === 'game') return s.ord && s.ord !== 'given' ? 'order' : 'game';
      const race = s.mx === 'showdown' ? [s.sa, s.sb] : String(s.race) === '1' && (!s.mx || s.mx === 'classic') ? String(s.rc || '').split(',') : null;
      if (race) return race.every(k => k === 'bfs' || k === 'dfs') ? 'blind' : 'choose';
      const one = { bfs: 'blind', dfs: 'blind', bibfs: 'ends', ucs: 'ucs', greedy: 'greedy' }[s.algo]; if (one) return one;
      return +s.w > 1 ? 'hurry' : +s.diag && s.h === 'manhattan' ? 'high' : s.h && s.h !== 'manhattan' ? 'hint' : 'astar';
    },
    lessons: [
      { id: 'start', short: 'Start here', title: 'What search does', color: 'slate', aspect: '5/3', steps: STEPS.start,
        def: '<b>Search</b> finds a way from a start to a goal by trying moves in the computer before anyone moves. Choosing the moves ahead of time like this is called <b>planning</b>.',
        idea: 'A <b>state</b> is a situation; here it is a cell of a maze. A <b>move</b> leads to a neighboring cell and has a <b>cost</b>. Route finders, robots and puzzle solvers all work like this. Every method in this lab runs the same small loop.',
        how: ['<b>Settings:</b> pick a maze and a search. In Run, <b>Play</b> runs it, <b>Expand one</b> does one turn, and <b>Reset</b> starts over.', '<b>Picture:</b> gold squares wait, shaded cells are explored (teal early, purple late), and the orange line is the path. Drag S or G, or paint walls, mud (cost 5) and water (cost 10).', '<b>Inspector:</b> click any cell to read its numbers and why it was taken when it was. The purple line is its way back to S, and the numbered dots are the best waiting cells at that turn. Press “clear” to remove them.', '<b>Scenarios:</b> ready-made cases above the lab, each with two or three versions. The small pictures show all of them, and <b>Compare all</b> runs them at the same time.', '<b>Tabs on top:</b> Detective explains one cell, Storyteller shows the loop box by box, Showdown compares two searches, and Guess first tests you.'],
        set: small({ algo: 'bfs' }), run: 'Slow', watch: 'Gold squares wait, and each turn takes one of them. When it stops, look at the tiles: cells expanded, path cost, and whether a cheaper path exists. Then click a cell.',
        ask: ['What if there is no way to the goal?', () => 'Then the frontier runs empty: every cell that can be reached has been explored and none is the goal. The search stops and the lab says “no path”. Paint a wall all around G to see it.'] },

      { id: 'blind', scn: ['depth'], short: 'Breadth and depth', title: 'Breadth-first and depth-first search', color: 'teal', aspect: '9/10', steps: STEPS.blind,
        def: '<b>Breadth-first search (BFS)</b> always takes the cell that has waited longest. <b>Depth-first search (DFS)</b> always takes the newest one.',
        idea: 'The loop is the same; only the order of the waiting line differs. The first explores <b>ring by ring</b> around the start. The second follows <b>one trail</b> to its end before it tries another. Neither looks at costs or knows where the goal is.',
        sym: 'A <b>queue</b> works like a line at a shop: first in, first out. A <b>stack</b> works like a pile of plates: last in, first out. If depth-first reaches a waiting cell again, it puts it on top once more; breadth-first leaves it in its place. One <b>expansion</b> is one turn of the loop: take a cell and try its moves. The numbers in the cells count the turns.',
        facts: () => [['Breadth-first', `<b>Good:</b> it finds a path with the fewest moves. If every move costs the same, that is also a cheapest path. <b>Weak:</b> it does not see mud. Here its ${moves(run('bfs'))} moves cost ${n0(run('bfs').cost)}, and ${n0(run('ucs').cost)} is possible.`], ['Depth-first', `<b>Good:</b> it can reach a far goal quickly when many paths lead there. <b>Weak:</b> its path can wander. Here it has ${moves(run('dfs'))} moves and costs ${n0(run('dfs').cost)}.`]],
        set: open('depth', 'bfs'), run: 'Slow', watch: 'The scenario “Wide or deep” is open, and breadth-first search spreads in rings. Then press “Compare all”: both searches run in the small pictures, one turn each at a time. Click a cell to see when it was taken.',
        ask: ['Does depth-first search need less memory?', () => `On large trees with many branches it usually does: it only keeps the branch it is on and the side branches next to it. On a grid it depends on the maze. Here up to ${run('dfs').maxCells} different cells waited at once for depth-first, but only ${run('bfs').maxCells} for breadth-first.`] },

      { id: 'ends', scn: ['ends'], short: 'From both ends', title: 'Start from both ends', color: 'green', aspect: '31/19', work: BOTH,
        def: '<b>Bidirectional search</b> runs two breadth-first searches at the same time: one from the start and one from the goal. It stops when they meet.',
        idea: 'A search that reaches twice as far covers about <b>four times</b> as many cells. So two searches that each go halfway cover less ground than one that goes all the way.',
        film: () => [[big('ends', 'one'), `<b>From the start only.</b> The area grows until it touches the goal: ${N(cells(SC('ends', 'one').S.expanded))}.`], [big('ends', 'two'), `<b>From both ends.</b> Teal grows from the start, purple from the goal. They meet after ${N(cells(SC('ends', 'two').S.expanded))}.`], [growth, `On an endless open field, a goal 16 moves away takes up to ${N(area(16))} cells with one search, and about ${N(2 * area(8))} with two.`]],
        tex: '\\begin{gathered}\\text{cells}=1+2k(k+1)\\\\k=16:\\ 545\\\\k=8,\\text{ twice}:\\ 2\\cdot145=290\\end{gathered}',
        sym: '\\(k\\) is the number of moves from the start. The formula counts the cells of an open field without edges, where moves go in 4 directions. In the lab the field has edges, so both searches need fewer cells than the formula says.',
        good: 'far goals, when all moves cost the same', bad: 'goals you cannot name in advance, and moves that do not work backward', choose: 'nothing; the lab always continues on the side with fewer cells waiting',
        set: open('ends', 'two'), run: 'Normal', watch: 'The scenario “From both ends” is open. Two areas grow toward each other. Then press “Compare all”: the bar under each small picture shows the work so far.',
        ask: ['Why not always search from both ends?', () => 'You must know the goal exactly, and there must be one. “Any exit” or “any won position” is not one cell to start from. The moves must also work backward. And the two searches have to compare notes all the time to notice that they met.'] },

      { id: 'ucs', scn: ['mud'], short: 'Uniform cost', title: 'Uniform-cost search', color: 'blue', aspect: '5/3', steps: STEPS.ucs,
        def: '<b>Uniform-cost search</b> always takes the waiting cell that is <b>cheapest to reach</b>. It is also known as Dijkstra’s algorithm.',
        idea: 'Count what you pay, not how many moves you make. The search spreads quickly over cheap ground and slowly into mud. A detour over open ground can beat a short cut through mud.',
        sym: '\\(g(n)\\) is the <b>cost so far</b>: the cheapest cost found from the start to cell \\(n\\). \\(c(m)\\) is the price of entering the neighbor \\(m\\) (times √2 for a diagonal move, if you allow those). \\(g_{\\text{new}}\\) replaces the old \\(g(m)\\) only if it is lower. arg min means “the cell with the smallest value”. A frontier sorted by a number is called a <b>priority queue</b>.',
        good: 'the cheapest path, guaranteed as long as no cost is negative', bad: 'large maps: it searches in every direction, also away from the goal', choose: 'nothing; the costs decide',
        set: open('mud', 'costs'), run: 'Slow', watch: `The scenario “Mud has a price” is open. The mud at (3, 3) is reached on turn 3 but has to wait. Click it at the end: g = ${n0(run('ucs').G[MUD])}, expanded as number ${turn(run('ucs'), MUD)}.`,
        ask: ['Why does it expand so many cells?', () => { const S = run('ucs'), far = S.seq.filter(s => s !== G.goal && S.G[s] >= S.cost), all = far.length === 1 && far[0] === MUD2 && S.G[MUD2] === S.cost && S.expanded === openCells; return `It knows what it has paid, but not where the goal is. Every cell that is cheaper to reach than the goal goes first, in all directions. The goal costs ${n0(S.cost)} here.${all ? ` All other cells cost less, except the mud ${xy(MUD2)}: it costs ${n0(S.cost)} too, but it joined the frontier before the goal did. So the whole maze was explored.` : ''} A hint about the direction would help. That is the next lesson.`; }] },

      { id: 'greedy', scn: ['trap'], short: 'Greedy, heuristics', title: 'Greedy best-first search and heuristics', color: 'rose', aspect: '5/3', steps: STEPS.greedy,
        def: 'A <b>heuristic</b> is a quick estimate of the cost that is left to the goal. <b>Greedy best-first search</b> always takes the waiting cell with the smallest estimate.',
        idea: 'Now the search knows the direction. It runs straight at the goal, like a hiker who only follows the compass, whatever the way costs.',
        sym: '\\(h(n)\\) is the estimate for cell \\(n\\). \\(\\Delta x\\) and \\(\\Delta y\\) are the columns and rows between it and the goal; this sum is the <b>Manhattan distance</b>, named after a city of square blocks. \\(h^*(n)\\) is the true cheapest cost to the goal. A heuristic is <b>admissible</b> if it is never too high: \\(h(n)\\le h^*(n)\\) for every cell.',
        facts: () => [['Other estimates', `For ${xy(MUD)}: Manhattan ${n0(heur('manhattan'))}; <b>octile</b>, which allows diagonal steps, ${n0(heur('octile'))}; <b>Euclidean</b>, the straight line, ${n0(heur('euclid'))}; <b>Chebyshev</b>, the larger of the two distances, ${n0(heur('chebyshev'))}; zero, no hint at all. The true cost is ${n0(A.costToGo(G)[MUD])}, so none is too high.`], ['How to pick', 'An admissible one, for the promise of A* (next lesson). The highest of these usually saves the most work: Manhattan with 4 directions, octile with 8.'], ['Good at', 'speed, when any path will do', 'g'], ['Struggles with', 'dead ends, and ground with different costs', 'b']],
        set: open('trap', 'h'), run: 'Slow', watch: `The scenario “Greedy or careful” is open. Straight through the mud, into the corner above the wall, and back. The tiles show the cost ${n0(run('greedy').cost)}, not optimal.`,
        ask: ['Can an estimate be too high?', () => { const g = grid('small', true), hs = A.costToGo(g)[g.start]; return `Yes. Turn on 8 directions: a diagonal move into open ground costs √2, about 1.41, but Manhattan counts it as 2. From the start it says ${n0(A.hval(g, 'manhattan', g.start))}, and the true cheapest cost is ${n0(hs)}. It is no longer admissible, and the promise of the next lesson is gone. Lesson ${no('high')} shows what then happens.`; }] },

      { id: 'astar', short: 'A*', title: 'A* search', color: 'purple', aspect: '5/3', steps: STEPS.astar,
        def: '<b>A*</b> (say “A star”) takes the waiting cell with the lowest <b>cost so far plus estimate to go</b>. It joins uniform-cost search, which looks back, with greedy search, which looks ahead.',
        idea: 'A cell is promising only if the <b>whole trip</b> through it looks cheap. Mud makes the trip dearer, and walking away from the goal does too, so both have to wait.',
        sym: '\\(f(n)\\) estimates the cost of the whole path through \\(n\\): \\(g(n)\\) is paid, \\(h(n)\\) is a guess. If \\(h\\) is admissible, A* finds a cheapest path. (This lab never expands a cell twice, so \\(h\\) must also be <b>consistent</b>: a move may lower it by no more than the move costs. All admissible choices in the lab are.)',
        facts: () => [['You choose', `the <b>heuristic h</b> (lesson ${no('hint')})`], ['The weight w', `The lab can also multiply the estimate by a weight: \\(f=g+w\\,h\\). w = 1 is plain A*: cost ${n0(run('astar').cost)}, ${cells(run('astar').expanded)}. With w = 2 on this maze: cost ${n0(w2().cost)}, ${cells(w2().expanded)}. Lesson ${no('hurry')} tells when that pays.`], ['Good at', 'the cheapest path with little searching', 'g'], ['Struggles with', 'huge maps (it remembers every cell), and weak estimates', 'b']],
        set: open('trap', 'f'), run: 'Slow', watch: `Only ${run('astar').expanded} cells this time. Click the mud at (3, 3): f = ${n0(run('astar').G[MUD] + run('astar').H(MUD))}, still waiting. Then raise the weight w to 2: the search runs again at once.`,
        ask: ['Why is the path with w = 2 more expensive?', () => { const S = w2(), a = S.info[LAST].relax.find(r => r.s === MUD2), b = S.info[LAST].relax.find(r => r.s === WAY), f = (r, w) => r.ng + w * S.H(r.s); return `Look at ${xy(LAST)}, near the end. The mud ${xy(MUD2)} has g = ${a.ng} and h = ${S.H(MUD2)}; the way around, ${xy(WAY)}, has g = ${b.ng} and h = ${S.H(WAY)}. Plain A*: ${f(a, 1)} against ${f(b, 1)}, so it goes around. With w = 2: ${a.ng} + 2 · ${S.H(MUD2)} = ${f(a, 2)} and ${b.ng} + 2 · ${S.H(WAY)} = ${f(b, 2)}, a tie. The smaller h goes first, and that is the mud.`; }] },

      { id: 'hint', scn: ['hint', 'walls'], short: 'A good estimate', title: 'What makes a good estimate?', color: 'blue', aspect: '31/19',
        def: 'A good heuristic is <b>never too high</b>, but otherwise <b>as high as possible</b>. The closer it is to the true cost, the fewer cells A* has to look at.',
        idea: 'An estimate of zero is always safe, but it says nothing. Someone who knows the distance in both directions can point much better, and still never promises too little.',
        film: () => [[big('hint', 'zero'), `<b>Always zero:</b> ${work('hint', 'zero')}.`], [big('hint', 'cheb'), `<b>Chebyshev</b>, the larger of columns and rows: ${work('hint', 'cheb')}.`], [big('hint', 'man'), `<b>Manhattan</b>, columns plus rows: ${work('hint', 'man')}.`], [big('walls', 'maze'), `<b>Manhattan in corridors.</b> The walls make the way much longer than the estimate says: ${N(SC('walls', 'maze').S.expanded)} of the ${N(SC('walls', 'maze').ref)} cells that uniform cost expands.`]],
        tex: '\\begin{gathered}0\\le\\underbrace{\\max(|\\Delta x|,|\\Delta y|)}_{\\text{Chebyshev}}\\\\\\le\\underbrace{|\\Delta x|+|\\Delta y|}_{\\text{Manhattan}}\\le h^*\\end{gathered}',
        sym: '\\(\\Delta x\\) and \\(\\Delta y\\) are the columns and rows between a cell and the goal, and \\(h^*\\) is the true cheapest cost. The last “≤” holds when moves go in 4 directions and every move costs at least 1.',
        facts: () => { const q = v => `${N(SC('walls', v).S.expanded)} of ${N(SC('walls', v).ref)}`; return [['One cell', `From ${xy(MUD)} in the small maze the true cost is ${n0(A.costToGo(G)[MUD])}. Manhattan says ${n0(heur('manhattan'))}, Chebyshev ${n0(heur('chebyshev'))}, zero says 0.`], ['Open field', `${q('open')} cells: the estimate is exact, and A* walks straight to the goal.`, 'g'], ['Rooms', `${q('rooms')} cells`], ['Corridors', `${q('maze')} cells: the estimate knows nothing about the walls.`, 'b']]; },
        set: open('hint', 'man'), run: 'Fast', watch: 'The scenario “A better estimate” is open. Press “Compare all” to see the three estimates at work. All paths cost the same. “New maze” draws other rooms. Then open “When it hardly helps”.',
        ask: ['Where do good estimates come from?', () => 'From an easier version of the problem. Take one rule away, for example the walls, and compute the exact cost. With fewer rules the way can only get shorter, so the answer is never too high. Manhattan is the exact cost in a maze without walls and mud. A route finder uses the straight line in the same way.'] },

      { id: 'high', scn: ['high'], short: 'Too high', title: 'When the estimate is too high', color: 'orange', aspect: '31/19',
        def: 'An estimate that says <b>more</b> than the cheapest way really costs is <b>not admissible</b>. A* may then stop with a path that is not the cheapest.',
        idea: 'If you are told that a road is long, you do not even try it. If it was in fact the short one, you never find out.',
        film: () => { const L = over(); return [[diagonal, `<b>One diagonal move.</b> It costs ${N('1.41')}, but Manhattan counts one column and one row: ${N('2')}.`], [overMap, `<b>Orange: the estimate is too high.</b> With 8 directions that is so for ${N(L.bad.size)} of the ${N(L.all.length)} cells that can reach the goal.`], [big('high', 'oct'), `<b>Octile</b>, made for diagonal moves: ${work('high', 'oct')}.`], [big('high', 'man'), `<b>Manhattan:</b> ${work('high', 'man')}. Fewer cells, but a more expensive path.`]]; },
        tex: '\\text{octile}=\\max+(\\sqrt2-1)\\cdot\\min',
        sym: 'max is the larger of the columns and the rows to the goal, min the smaller one. The best way without walls makes min diagonal moves and goes straight for the rest: \\(\\sqrt2\\cdot\\min+(\\max-\\min)\\), which is the formula above.',
        facts: () => { const L = LUCK(); return [['How bad is it?', `${L.n} mazes like this one: A* with Manhattan still found a cheapest path in ${L.good} of them. The worst path cost ${K.f((L.worst - 1) * 100, 0)}% too much.`], ['The rule', 'Whenever you change the moves or the costs, check the estimate again.', 'g'], ['Careful', 'The same happens if some ground costs less than 1. The estimates in this lab count every step as at least 1.', 'b']]; },
        set: open('high', 'man'), run: 'Fast', watch: 'The scenario “Estimate too high” is open. At the end click some cells near the start: the Inspector compares h with the true cost h*. “New maze” shows that the path is sometimes the cheapest anyway.',
        ask: ['Is an estimate that is too high always a mistake?', () => `No, if you know what you give up. It is often faster, and the path is often good. But without a limit on the error there is no promise. The next lesson makes the estimate too high <b>on purpose</b>, with a limit.`] },

      { id: 'hurry', scn: ['hurry'], short: 'Weighted A*', title: 'In a hurry: weighted A*', color: 'slate', aspect: '31/19',
        def: '<b>Weighted A*</b> multiplies the estimate by a weight \\(w\\) of 1 or more. It gives up a little quality for speed, and it says in advance <b>how much at most</b>.',
        idea: 'With a large weight, being close to the goal counts more than having paid little. The search becomes greedier: it saves cells, and it accepts expensive ground.',
        film: () => [[big('hurry', 'w1'), `<b>w = 1, plain A*:</b> ${work('hurry', 'w1')}. It walks around the lake.`], [big('hurry', 'w2'), `<b>w = 2:</b> ${work('hurry', 'w2')}. Less work and the same price.`], [big('hurry', 'w5'), `<b>w = 5:</b> ${work('hurry', 'w5')}. It wades through the mud along the shore.`], [weights, `The same lake with six weights. Up to ${N('w = 4')} the path stays the cheapest. With ${N('w = 5')} it goes through the mud.`]],
        tex: '\\begin{gathered}f(n)=g(n)+w\\,h(n)\\\\\\text{cost}\\le w\\cdot\\text{cheapest cost}\\end{gathered}',
        sym: '\\(g\\) is the cost so far and \\(h\\) the estimate, as in plain A*. The limit in the second line holds when \\(h\\) is admissible and consistent, as Manhattan is here with 4 directions.',
        facts: () => { const c = SC('hurry', 'w1').S.cost, q = SC('hurry', 'w5').S.cost; return [['The limit here', `With w = 5 the path may cost up to 5 · ${n0(c)} = ${n0(5 * c)}. It costs ${n0(q)}, which is ${n0(q / c)} times the cheapest.`], ['How to pick w', 'Start between 1.2 and 2 and look at the path. The lab shows both numbers at once.', 'g'], ['Careful', 'More weight does not always mean fewer cells. Try 3 and 5 on this lake.', 'b']]; },
        set: open('hurry', 'w5'), run: 'Normal', watch: 'The scenario “In a hurry” is open. Press “Compare all”, then move the weight w yourself: the search runs again at once, and the tiles show cells and cost.',
        ask: ['When is a more expensive path a good deal?', () => 'When thinking costs time too. A robot or a figure in a game must move now, not in a minute. Some programs start with a large weight to have some path quickly, and lower it step by step while time is left. The path then gets better and better.'] },

      { id: 'game', scn: ['game'], short: 'Game trees', title: 'Game trees: minimax and alpha-beta', color: 'orange', aspect: '5/3', steps: STEPS.game,
        def: '<b>Minimax</b> finds the best move in a two-player game by assuming that the opponent also plays perfectly. <b>Alpha-beta pruning</b> gives the same answer and skips branches that cannot matter.',
        idea: 'In a maze nobody works against you. In a game, someone does. So plan backward: look at the end positions first, and ask what each player would choose there.',
        sym: '\\(v\\) is the value of a position and \\(v(m)\\) the value after move \\(m\\). \\(\\alpha\\) (alpha) is the score MAX can already be sure of, and \\(\\beta\\) (beta) the score MIN can already be sure of. They start at −∞ and +∞, which means “no promise yet”. MIN stops when \\(v\\le\\alpha\\), MAX when \\(v\\ge\\beta\\).',
        facts: () => [['In the lab', 'Switch <b>Lab</b> to Game tree. “Textbook 3 × 2” means 3 moves per turn, 2 turns. Triangles pointing up are MAX, pointing down MIN, and squares are leaves. A leaf is named by its branch: B2 is the second leaf of B.'], ['Move ordering', `Good moves first means more cuts. This tree needs ${used('given')} leaves as drawn, ${used('best')} with the best moves first and ${used('worst')} with the worst first. The next lesson shows a larger tree.`], ['Good at', 'games where two players take turns, nothing is hidden, and one wins what the other loses', 'g'], ['Struggles with', 'long games. Real programs stop at some depth and estimate the value there.', 'b']],
        set: open('game', 'ab'), run: 'Slow', watch: `The scenario “Skip what cannot matter” is open. Values go up from the leaves. At B the search stops after the first leaf. Click the faded leaf 4 (B2) to read why. The tiles show ${AB.visitedLeaves.length} of ${LEAVES.length} leaves and the root value ${AB.value}.`,
        note: 'The example is the tree from the textbook Russell and Norvig, Artificial Intelligence: A Modern Approach.',
        ask: ['Can a cut change the best move?', () => `No. A branch is cut only when it is already sure that it cannot beat a choice found before. Without any cuts, minimax reads all ${LEAVES.length} leaves and gets the same value, ${A.minimaxValue(TREE, 0)}. The value a cut branch reports is only a limit: B is worth “${AB.events.find(e => e.type === 'exit' && e.node === 2).value} or less”.`] },

      { id: 'order', scn: ['order'], short: 'Move order', title: 'Good moves first', color: 'green', aspect: '6/5',
        def: '<b>Move ordering</b> decides which move alpha-beta looks at first. It never changes the answer, only the <b>work</b>.',
        idea: 'If you try your best move first, you have a high bar early, and weak branches fail quickly. If you try it last, everything before it had to be searched for nothing.',
        film: () => [[leafTree('best'), '<b>Best first.</b> The first branch sets the bar, and most of the others are cut early.'], [leafTree('given'), '<b>As drawn.</b> Some good moves come late.'], [leafTree('worst'), '<b>Worst first.</b> The bar never helps in time.']],
        tex: '\\begin{gathered}\\text{all leaves}=b^d=3^3=27\\\\\\text{at best}=b^{\\lceil d/2\\rceil}+b^{\\lfloor d/2\\rfloor}-1\\\\=9+3-1=11\\end{gathered}',
        sym: '\\(b\\) is the number of moves per turn and \\(d\\) the number of turns. \\(\\lceil d/2\\rceil\\) and \\(\\lfloor d/2\\rfloor\\) are half of \\(d\\), rounded up and down: 2 and 1 for \\(d=3\\).',
        facts: () => [['On average', `100 trees of this size with random leaves, moves as drawn: ${N(K.f(DRAWN(), 1))} of 27 leaves.`], ['Why it matters', 'With perfect order a program can look almost twice as many turns ahead in the same time.', 'g'], ['Careful', '“Best first” in the lab uses the true values. A real program does not know them and has to guess.', 'b']],
        set: open('order', 'best'), run: 'Normal', watch: 'The scenario “Good moves first” is open. The purple numbers show the order of the moves. Press “Compare all”: all three find the same value, but not with the same number of leaves. “Random leaves” gives you a new tree.',
        ask: ['How can a program put the best move first if it does not know it yet?', () => 'It guesses. A quick search that looks only a few turns ahead gives a first ranking, and the longer search uses it. In chess, moves that capture a piece are tried early, and so are moves that worked well in a similar position.'] },

      { id: 'choose', short: 'Which search?', title: 'Which search should you use?', color: 'gold', aspect: '21/13',
        def: '<b>Comparing searches</b> takes two numbers: the <b>path cost</b>, how good the answer is, and the <b>cells expanded</b>, how much work it took. A path is <b>optimal</b> if no path is cheaper.',
        idea: 'Every search on four mazes. Green means optimal. Shaded cells were expanded and the orange line is the path. Click a picture to open that search in the lab.',
        table: {
          note: 'Four examples, not a ranking: other mazes give other numbers. Moves go in 4 directions, and the last three searches use Manhattan distance. The circle is the start and the square the goal. In the corridors every move costs 1, so the fewest moves are also the cheapest.',
          metric: 'path cost and cells expanded', rows: Object.keys(MAZES).map(d => [d, MAZES[d].name]), cols: METHODS,
          draw: (d, m) => (ctx, w, h, C) => maze(ctx, [2, 2, w - 4, h - 4], grid(d), of(d, m), C, { path: true }),
          score: (d, m) => of(d, m), show: S => `cost ${n0(S.cost)}<br>${cells(S.expanded)}`, hi: (S, d) => same(S.cost, best(d), 6), set: setOf,
          watch: (d, m) => `Press Play (Fast is quicker). At the end the tiles show ${of(d, m).expanded} cells expanded and the path cost ${n0(of(d, m).cost)}. The cheapest is ${n0(best(d))}.`
        },
        tree: { q: 'Do you have a good estimate of the way that is left?', ways: [
          ['Yes', 'What matters most?', [['The cheapest path', 'A*', 'purple'], ['Speed, at most w times the cheapest', 'Weighted A*', 'orange'], ['Speed only', 'Greedy', 'rose']]],
          ['No', 'What are the moves like?', [['They cost different amounts', 'Uniform cost', 'blue'], ['All cost the same', 'Breadth-first', 'teal'], ['The same, and one known goal', 'Bidirectional', 'green'], ['Any path will do', 'Depth-first', 'slate']]]] },
        own: '<b>Somebody plays against you?</b> Then use minimax with alpha-beta pruning.<br><br><b>Your own maze:</b> untick “Sprinkle mud (cost 5) and water (cost 10)”, choose the generator “Empty”, paint walls, mud and water, and drag S and G. The link in the address bar remembers your maze. In real problems the cells become road crossings, robot positions or puzzle boards, and the methods stay the same.',
        set: small({ h: 'manhattan', race: 1, rc: 'bfs,ucs,greedy,astar' }), run: 'Slow', watch: 'Four searches, one turn each at a time. The line above every maze shows the cells expanded, the cost, and whether the path is optimal.',
        ask: ['Does A* always expand fewer cells than uniform-cost search?', () => { const d = Object.keys(MAZES).map(k => [k, at(k, 'ucs').expanded, at(k, 'astar').expanded]), c = d.find(q => q[0] === 'maze'); return `With an admissible, consistent estimate it needs at most as many, apart from ties. How many it saves depends on the estimate. In the corridors the walls make the Manhattan estimate a weak guess: ${c[2]} cells instead of ${c[1]}. On the small maze it is ${d[0][2]} instead of ${d[0][1]}.`; }] }
    ],
    words: [['state', 'a situation the search can be in; here, a cell of the maze'], ['frontier', 'the cells that were reached and wait for their turn (gold)'], ['explored', 'cells that were taken and are finished'], ['expand', 'take a cell out of the frontier and try every move out of it'], ['parent', 'the cell from which a cell was reached; the parents lead back to the start'], ['entry number', 'the place of a cell in the order in which cells joined the frontier'], ['g', 'the cost so far, from the start to a cell'], ['h', 'the estimate of the cost that is left'], ['h*', 'the true cheapest cost that is left; the lab computes it to check h'], ['f', 'the number a search sorts by; g + h for A*'], ['heuristic', 'a rule that gives the estimate h'], ['admissible', 'never higher than the true cost that is left'], ['Manhattan, Chebyshev, Euclidean, octile', 'four ways to measure the distance to the goal: columns plus rows; the larger of the two; the straight line; the shortest way with diagonal moves'], ['consistent', 'h never drops by more than the cost of the move'], ['optimal', 'no path is cheaper; the lab checks with uniform-cost search'], ['tie', 'two cells with the same number; the smaller h goes first, then the one that joined first'], ['queue', 'a line: first in, first out (FIFO)'], ['stack', 'a pile: last in, first out (LIFO)'], ['graph search', 'a search that remembers explored cells and never expands one twice'], ['priority queue', 'a frontier sorted by a number'], ['contour', 'all cells with the same cost so far'], ['frontier peak', 'the most cells that waited at the same time'], ['part ways', 'the first turn at which two searches take different cells (Showdown)'], ['layer', 'all cells that are the same number of moves away'], ['generator', 'the recipe that draws a new maze: corridors, random obstacles, rooms with doors, a lake, or an empty grid'], ['sprinkle', 'put spots of mud and water on the maze'], ['8 directions', 'diagonal moves are allowed; they cost √2 (about 1.41) times as much and may not cut the corner of a wall'], ['race', 'two to four searches side by side on one maze'], ['weight w', 'how much weighted A* trusts the estimate; 1 is plain A*'], ['scenario', 'a ready-made case above the lab, with two or three versions to compare'], ['MAX, MIN', 'the two players: one wants a high score, the other a low one'], ['root', 'the position at the top of a game tree'], ['leaf', 'an end position with its score'], ['α, β', 'the scores MAX and MIN can already be sure of'], ['bound', 'a limit on a value, known before the exact value is'], ['prune', 'skip a branch because it cannot change the decision'], ['event', 'one small step of the game search: enter a node, read a leaf, update a value, cut, or return'], ['move ordering', 'which moves are searched first'], ['b^d and b^(d/2)', 'the number of leaves with b moves at every turn and d turns, and roughly how many alpha-beta reads with the best moves first'], ['value of the selected leaf', 'the slider that gives a clicked leaf another score; “Random leaves” changes them all']]
  };
  // the runs behind the pictures, in small pieces (tutorial.js computes them while the page is idle)
  T.warm = Object.keys(MAZES).flatMap(d => METHODS.map(([m]) => () => of(d, m)))
    .concat(A.SCENARIOS.flatMap(s => s.variants.map(v => () => SC(s.key, v.key))), over, LUCK, DRAWN, WS.map(w => () => lake(w)), Object.keys(STEPS).map(k => () => STEPS[k]()), BOTH);
  T._check = { LUCK, DRAWN, over, lake, area, STEPS, BOTH, of, MAZES, METHODS, setOf };   // for the tests
  (window.PG_TUT = window.PG_TUT || {}).search = T;
})();
