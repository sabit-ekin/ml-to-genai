/* The Design page (#design, under Library): lets a reader pick the site's main colors and the paper behind the text.
   The colors, papers and rules are in js/design.js; this file only draws the page. Loaded when the page is first opened. */
(function () {
  'use strict';
  const D = window.Design;
  const vars = (l, d) => `--l:${l};--d:${d}`;
  const TICK = '<svg class="ds-tick" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>';
  // one small drawing of a page with this design: banner, heading, text and a card
  function mini(s, k) {
    const a = D.INK[s.accent][k], p = D.paper(s, k), ink = k === 'l' ? a[0] : a[1], txt = k === 'l' ? '#8d8989' : '#8b8585';
    return `<span class="ds-mini ds-${k}" aria-hidden="true" style="background-color:${D.PAGE[s.page][k][0]};${p ? `background-image:${p.image};background-size:${p.size}` : ''}"><i style="background:${D.INK[s.banner][k][0]}"></i>`
      + `<b style="background:${ink}"></b><u style="background:${txt}"></u><u style="background:${txt};width:46%"></u><em style="background:${D.CARD[s.card][k]};border-color:${a[0]}"></em></span>`;
  }
  const both = s => mini(s, 'l') + mini(s, 'd');
  const swatches = (set, of) => `<div class="ds-row" role="group" aria-labelledby="ds-${set}">` + Object.entries(of.list).map(([id, c]) => {
    const [l, d] = of.color(c);
    return `<button type="button" class="ds-sw" data-set="${set}" data-id="${id}"><span class="ds-dot" style="${vars(l, d)}">${TICK}</span>${c.name}</button>`;
  }).join('') + '</div>';

  const toolsOn = () => { try { return localStorage.getItem('entc689-tools') !== '0'; } catch (e) { return true; } };   // the switch itself works in app.js (setTools)

  function render(box) {
    if (!box.dataset.ready) {
      box.dataset.ready = '1';
      box.innerHTML = `<div class="ds-grid"><div>
        <h2>Ready-made designs</h2>
        <div class="ds-ready" id="dsReady" role="group" aria-label="Ready-made designs"></div>
        <h2>Colors</h2>
        <h3 id="ds-banner">Banner</h3>${swatches('banner', { list: D.INK, color: c => [c.l[0], c.d[0]] })}
        <h3 id="ds-accent">Headings, links and buttons</h3>${swatches('accent', { list: D.INK, color: c => [c.l[0], c.d[1]] })}
        <h3 id="ds-page">Page background</h3>${swatches('page', { list: D.PAGE, color: c => [c.l[0], c.d[0]] })}
        <h3 id="ds-card">Slides and cards</h3>${swatches('card', { list: D.CARD, color: c => [c.l, c.d] })}
        <h2>Toolbar</h2>
        <p class="ds-lead">The bar with the pen and the other tools, on every page.</p>
        <div class="show-row ds-tools"><span id="dsTbL">Show toolbar</span><button type="button" class="pswitch" data-tools role="switch" aria-checked="${toolsOn()}" aria-labelledby="dsTbL"><i aria-hidden="true"></i></button></div>
        <div class="ds-opts ds-lines" role="radiogroup" aria-labelledby="dsBarLbl"><span id="dsBarLbl">While in use</span><span class="ds-seg">${[['', 'Tinted'], ['fill', 'Filled'], ['glass', 'Glass']].map(([v, t]) => `<label><input type="radio" name="dsBar" value="${v}">${t}</label>`).join('')}</span></div>
        <div class="ds-opts ds-lines ds-rest" role="radiogroup" aria-labelledby="dsRestLbl" aria-describedby="dsRestSay"><span id="dsRestLbl">When not in use</span><span class="ds-seg">${[['', 'Always shown'], ['fade', 'Faded'], ['clear', 'See-through'], ['faint', 'Almost gone']].map(([v, t]) => `<label><input type="radio" name="dsRest" value="${v}">${t}</label>`).join('')}</span></div>
        <p class="ds-note" id="dsRestSay">Faded, see-through or almost gone, the toolbar comes back in full when you move the mouse onto it or tap it.</p>
        <h3 id="ds-tool">Toolbar color</h3>${swatches('tool', { list: Object.assign({ auto: { name: 'As headings' } }, D.INK), color: c => (c.l ? [c.l[0], c.d[1]] : ['var(--maroon)', 'var(--maroon-ink)']) })}
        <h2 id="ds-paper">Paper</h2>
        <div class="ds-papers" id="dsPapers" role="group" aria-labelledby="ds-paper"></div>
        <div class="ds-opts" id="dsOpts">
          <div class="ds-lines" role="radiogroup" aria-labelledby="dsLinesLbl"><span id="dsLinesLbl">Lines</span><span class="ds-seg">${[['faint', 'Lighter'], ['', 'Default'], ['strong', 'Darker']].map(([v, t]) => `<label><input type="radio" name="dsLines" value="${v}">${t}</label>`).join('')}</span></div>
          <div class="ds-where" role="group" aria-labelledby="dsWhereLbl"><span id="dsWhereLbl">Show the lines in</span>${[['notes', 'Notes'], ['slides', 'Slides'], ['labs', 'Playgrounds']].map(([v, t]) => `<label><input type="checkbox" data-opt="${v}"> ${t}</label>`).join('')}</div>
        </div>
        <p class="ds-note">Only colors that keep the text easy to read are offered. The frames and buttons of simulations, Python cells, practice and exercises follow the color of the headings. What is drawn inside figures and simulations keeps its own colors, because the notes call them by name (“the blue line”). Printed pages and PDFs use your design in its light look, with the page color, and the paper lines where you show them. The other pages, such as this one, always show the lines; for no lines anywhere, pick Plain. To print on plain white paper, pick White and Plain.</p>
      </div>
      <aside class="ds-side"><h2>Sample</h2>
        <div class="ds-page"><div class="ds-ban"><b>Banner</b></div><div class="ds-body"><h3>A heading in the notes</h3><p>Text sits on the page background, with <a href="#lecture-4-2">a link</a> in the color you picked.</p>
        <span class="btn primary">Button</span> <span class="chip m">Label</span></div></div>
        <div class="ds-slide"><b>A slide</b><ul><li>Slides use the color for slides and cards.</li><li>The lines of the paper you pick appear here if Slides is ticked.</li></ul>
          <div class="ds-pill" role="img" aria-label="The toolbar">${['M4 6h16M4 12h16M4 18h16', 'M4 20l1-5L16 4l4 4L9 19zM14 6l4 4', 'M3 3H13V13H3zM16.500 9.600A6 6 0 119.600 16.500', 'M5 8V5h14v3M12 5v14M9 19h6'].map((p, i) => `<span${i === 1 ? ' class="on"' : ''}><svg viewBox="0 0 24 24" aria-hidden="true"><path d="${p}"/></svg></span>`).join('')}</div></div>
        <div class="ds-acts"><button type="button" class="btn" id="dsTheme"></button><button type="button" class="btn" id="dsReset">Back to standard</button></div>
        <p class="ds-say" id="dsSay" role="status"></p>
      </aside></div>`;
      box.addEventListener('click', e => {
        const b = e.target.closest('button'); if (!b) return;
        if (b.dataset.set) D.set({ [b.dataset.set]: b.dataset.id });
        else if (b.dataset.ready !== undefined) { const rest = D.state.rest; D.set(D.READY[+b.dataset.ready][1]); if (+b.dataset.ready) D.set({ rest }); }   // new colors, the same habit; the first one is the standard design, all of it
        else if (b.id === 'dsReset') D.set('');
        else if (b.id === 'dsTheme') document.getElementById('themeBtn').click();
        else return;
        sync(box);
      });
      box.addEventListener('change', e => { const t = e.target; if (t.dataset.opt) D.set({ [t.dataset.opt]: t.checked }); else if (t.name === 'dsLines') D.set({ lines: t.value }); else if (t.name === 'dsBar') D.set({ bar: t.value }); else if (t.name === 'dsRest') D.set({ rest: t.value }); else return; sync(box); });
      addEventListener('designchange', () => sync(box));
      new MutationObserver(() => sync(box)).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'class'] });
    }
    sync(box);
  }
  function sync(box) {
    const s = D.state, now = D.text(s), std = now === D.HOME, dark = document.documentElement.classList.contains('is-dark'), key = now + dark;
    if (box.dataset.key === key) return;   // the page's own class changes end here
    box.dataset.key = key;
    // the tiles show the colors picked so far, so they are drawn again; the focus goes back to the tile it was on
    const at = document.activeElement, was = box.contains(at) && (at.dataset.ready !== undefined ? `[data-ready="${at.dataset.ready}"]` : at.dataset.set === 'paper' ? `[data-set="paper"][data-id="${at.dataset.id}"]` : '');
    const look = c => D.text(Object.assign({}, c, { lines: '', notes: true, slides: true, labs: true, tool: 'auto', bar: '', rest: '' })), same = D.READY.findIndex(([, t]) => look(D.parse(t)) === look(s));   // the lines may be lighter or darker, or off somewhere, and the toolbar of any color
    box.querySelector('#dsReady').innerHTML = D.READY.map(([name, t], i) => `<button type="button" class="ds-tile" data-ready="${i}" aria-pressed="${i === same}">${both(D.parse(t))}<span>${name}</span></button>`).join('');
    box.querySelector('#dsPapers').innerHTML = Object.entries(D.PAPER).map(([id, p]) => `<button type="button" class="ds-tile" data-set="paper" data-id="${id}" aria-pressed="${s.paper === id}">${['l', 'd'].map(k => { const g = D.paper(Object.assign({}, s, { paper: id }), k); return `<span class="ds-pap ds-${k}" aria-hidden="true" style="background-color:${D.PAGE[s.page][k][0]};${g ? `background-image:${g.image};background-size:${g.size}` : ''}"></span>`; }).join('')}<span>${p.name}</span></button>`).join('');
    if (was) { const b = box.querySelector(was); if (b) b.focus({ preventScroll: true }); }
    box.querySelectorAll('.ds-sw').forEach(b => b.setAttribute('aria-pressed', String(s[b.dataset.set] === b.dataset.id)));
    box.querySelectorAll('[data-opt]').forEach(c => { c.checked = s[c.dataset.opt]; c.disabled = s.paper === 'none'; });
    box.querySelectorAll('[name="dsLines"]').forEach(c => { c.checked = s.lines === c.value; c.disabled = s.paper === 'none'; });
    box.querySelectorAll('[name="dsBar"]').forEach(c => { c.checked = s.bar === c.value; });
    box.querySelectorAll('[name="dsRest"]').forEach(c => { c.checked = s.rest === c.value; });
    box.querySelector('#dsOpts').classList.toggle('off', s.paper === 'none');
    const g = s.slides ? D.paper(s, dark ? 'd' : 'l') : null, sl = box.querySelector('.ds-slide');
    sl.style.backgroundImage = g ? g.image : ''; sl.style.backgroundSize = g ? g.size : '';
    const pg = s.notes ? D.paper(s, dark ? 'd' : 'l') : null, body = box.querySelector('.ds-body');
    body.style.backgroundImage = pg ? pg.image : ''; body.style.backgroundSize = pg ? pg.size : '';
    box.querySelector('#dsTheme').textContent = dark ? 'See it in light' : 'See it in dark';
    box.querySelector('#dsReset').disabled = std;
    box.querySelector('#dsSay').textContent = std ? 'This is the standard design.' : 'Saved in this browser.';
  }
  window.DesignPage = { render };
})();
