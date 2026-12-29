/* Copy part of the page as a picture (instructor, Dec 2026: select any part of the screen, content and marks, and paste it elsewhere).
   Snip.start() darkens the page; a dragged box is drawn as a PNG and put on the clipboard. A card then says so and can save it as a file.
   Loaded on demand by app.js, after slide-pdf.js, whose way of drawing HTML it shares (SVG foreignObject on a canvas): a page cannot
   read its own screen without asking, and an iPad cannot at all. Nothing leaves the device.
   What is drawn is the page itself: the toolbars, menus and arrows that lie over it are left out. */
(function () {
  const { styles, fonts, copy, plain, embed, XHTML, SVG } = window.SlidePdf.parts, root = document.documentElement;
  const EDGE = 24;   // px kept free around each piece for what sticks out of it (shadows, labels)
  const OVER = '.appbar, .lecbar, .side-nav, .sn-tab, .spill, .sarrow, .otab, .odrawer, .sprog, .selbar, .toast, .tip, .skip, .fb-btn, .snip, .snip-card, .sel-layer, .laser-layer, .ruler, .spk, .search, .overview, .timer, .otp, .otp-m, .crm, .menu, script, style, template';

  // The pieces of the page under the box, back to front: { e, r, shell } (shell = only the frame of e, its contents come as pieces of their own).
  function pieces(box) {
    const out = [], hit = r => r.right > box.x && r.left < box.x + box.w && r.bottom > box.y && r.top < box.y + box.h;
    const visit = e => {
      if (e.matches(OVER)) return;
      const s = getComputedStyle(e); if (s.display === 'none') return;
      const r = e.getBoundingClientRect(), text = [...e.childNodes].some(n => n.nodeType === 3 && n.data.trim());
      // a long or empty wrapper, or one that holds the units: its parts are drawn one by one
      const open = !text && e.children.length && /^(div|main|article|section|body)$/.test(e.localName) && (s.display === 'contents' || !r.height || !r.width || r.height > innerHeight * 1.5 || e.querySelector('.unit'));
      if (!open) { if (hit(r) && r.width && r.height && s.visibility !== 'hidden') out.push({ e, r }); return; }
      if (hit(r)) {
        const extra = ['::before', '::after'].some(p => !/^(none|normal)$/.test(getComputedStyle(e, p).content)) || s.borderTopWidth !== '0px' || s.borderLeftWidth !== '0px' || s.backgroundImage !== 'none' || s.boxShadow !== 'none';
        if (extra && r.height < innerHeight * 2) out.push({ e, r, shell: true });
        else if (!/^(rgba\(0, 0, 0, 0\)|transparent)$/.test(s.backgroundColor)) out.push({ r, fill: s.backgroundColor });
      }
      [...e.children].forEach(visit);
      // what its ::after shows (the logos in the corner of a slide) lies over its contents
      if (hit(r) && r.height < innerHeight * 2 && !/^(none|normal)$/.test(getComputedStyle(e, '::after').content)) out.push({ e, r, shell: true, over: true });
    };
    [...document.body.children].forEach(visit);
    return out;
  }

  // The page's rules with the picture files they name put inside them.
  async function sheet() {
    const s = styles(true), at = /url\(\s*["']?((?!data:|#)[^"')]+)["']?\s*\)/g, got = {};
    await Promise.all([...new Set([...s.matchAll(at)].map(m => m[1]))].map(async f => { got[f] = await embed(new URL(f, document.baseURI).href).catch(() => ''); }));
    return s.replace(at, (all, f) => (got[f] ? `url("${got[f]}")` : 'none'));
  }

  async function imageOf(p, css) {
    const u = p.e, page = await copy(u, true, EDGE, p.shell);
    const head = document.createElementNS(XHTML, 'head'), st = document.createElementNS(XHTML, 'style');
    st.textContent = css + '\n[data-around]::before,[data-around]::after{display:none!important}.fb-btn{visibility:hidden!important}'; head.appendChild(st); page.insertBefore(head, page.firstChild);
    if (p.shell) {
      let t = page; while (t.hasAttribute('data-around')) t = t.lastElementChild;
      t.setAttribute('data-shell', p.over ? 'over' : 'under');
      st.textContent += '[data-shell="under"]::after,[data-shell="over"]::before{display:none!important}[data-shell="over"]{background:none!important;border-color:transparent!important;box-shadow:none!important}';
    }
    const w = Math.max(innerWidth, u.offsetWidth + 2 * EDGE), h = Math.max(innerHeight, u.offsetHeight + 2 * EDGE);
    const svg = document.createElementNS(SVG, 'svg'), fo = document.createElementNS(SVG, 'foreignObject');
    [svg, fo].forEach(x => { x.setAttribute('width', w); x.setAttribute('height', h); });
    svg.setAttribute('class', root.className);
    const theme = root.classList.contains('is-dark') ? 'dark' : 'light'; svg.setAttribute('data-theme', theme); page.setAttribute('data-theme', theme);
    fo.appendChild(page); svg.appendChild(fo);
    const img = new Image();
    img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(new XMLSerializer().serializeToString(svg));
    await img.decode();
    return Object.assign(p, { img, w, h, k: u.offsetWidth ? p.r.width / u.offsetWidth : 1 });
  }

  // The part of the window in box (window px) as a PNG.
  async function picture(box) {
    const scale = Math.max(2, Math.min(3, window.devicePixelRatio || 1)), list = pieces(box), own = await sheet(), css = own + '\n' + (await fonts());
    // what moves is held as it is now: the ink and the pictures inside the box
    const inBox = r => r.width > 4 && r.height > 4 && r.left >= box.x - 1 && r.top >= box.y - 1 && r.right <= box.x + box.w + 1 && r.bottom <= box.y + box.h + 1;
    const ink = [...document.querySelectorAll('.ink-layer')].filter(c => c.offsetWidth && c.width && c.height).map(c => [c, c.getBoundingClientRect(), getComputedStyle(c)]).filter(([, r]) => r.right > box.x && r.left < box.x + box.w && r.bottom > box.y && r.top < box.y + box.h);
    const pics = list.filter(p => p.e && !p.shell).flatMap(p => [...p.e.querySelectorAll('canvas:not(.ink-layer), img:not(.ink-print)')])
      .filter(e => e.offsetParent && getComputedStyle(e).visibility !== 'hidden' && (e.localName === 'canvas' ? e.width && e.height && !plain(e, 0, 0, e.width, e.height) : e.naturalWidth && !plain(e, 0, 0, e.naturalWidth, e.naturalHeight))).map(e => e.getBoundingClientRect()).filter(inBox);
    await Promise.all(list.filter(p => p.e).map(p => imageOf(p, p.shell ? own : css)));
    const cv = document.createElement('canvas'), x = cv.getContext('2d', { willReadFrequently: true });
    cv.width = Math.round(box.w * scale); cv.height = Math.round(box.h * scale);
    const at = (l, t) => [(l - box.x) * scale, (t - box.y) * scale], base = getComputedStyle(document.body).backgroundColor;
    const draw = () => {
      x.fillStyle = '#fff'; x.fillRect(0, 0, cv.width, cv.height); x.fillStyle = base; x.fillRect(0, 0, cv.width, cv.height);
      list.forEach(p => {
        const [l, t] = at(p.r.left, p.r.top), k = scale * (p.k || 1);
        if (p.fill) { x.fillStyle = p.fill; x.fillRect(l, t, p.r.width * scale, p.r.height * scale); }
        else x.drawImage(p.img, l - EDGE * k, t - EDGE * k, p.w * k, p.h * k);
      });
      ink.forEach(([c, r, s]) => { const [l, t] = at(r.left, r.top); x.globalAlpha = +s.opacity; x.globalCompositeOperation = s.mixBlendMode === 'normal' ? 'source-over' : s.mixBlendMode; x.drawImage(c, l, t, r.width * scale, r.height * scale); });
      x.globalAlpha = 1; x.globalCompositeOperation = 'source-over';
    };
    // As in slide-pdf.js: Safari says an image is ready before the fonts and pictures in it are, so draw until two drawings agree.
    let was = '';
    for (let i = 0; i < 25; i++) {
      draw(); const now = cv.toDataURL('image/png');
      if (i && now === was && (i > 22 || pics.every(r => !plain(cv, ...at(r.left, r.top), r.width * scale, r.height * scale)))) break;
      was = now; await new Promise(r => setTimeout(r, i ? 100 : 40));
    }
    return new Promise((ok, no) => cv.toBlob(b => (b ? ok(b) : no(new Error('no picture'))), 'image/png'));
  }

  /* ---------- the card that says what happened ---------- */
  let card = null, cardT = 0, url = '';
  function closeCard() { clearTimeout(cardT); if (card) card.remove(); card = null; if (url) URL.revokeObjectURL(url); url = ''; }
  function showCard(html, ms) {
    if (!card) {
      card = document.createElement('div'); card.className = 'snip-card'; card.setAttribute('role', 'status');
      ['pointerdown', 'click'].forEach(t => card.addEventListener(t, e => e.stopPropagation()));
      card.addEventListener('pointerenter', () => clearTimeout(cardT));
      document.body.appendChild(card);
    }
    card.innerHTML = html; clearTimeout(cardT); if (ms) cardT = setTimeout(closeCard, ms);
    const x = card.querySelector('[data-s="x"]'); if (x) x.onclick = closeCard;
  }
  const put = blob => { if (!navigator.clipboard || !window.ClipboardItem) return Promise.reject(new Error('no clipboard')); return navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]); };
  // Called while the box is let go: Safari allows the clipboard only during the action itself, so it is given the promise of a picture.
  async function take(box, name, got, where) {
    closeCard();
    const work = picture(box), sent = put(work).then(() => true, () => false);
    showCard('<p>Copying…</p>');
    let blob; try { blob = await work; } catch (e) { console.warn('Copy part of the page:', e); showCard('<p>This part could not be copied.</p><button type="button" data-s="x">Close</button>', 6000); return; }
    got(blob, box.w, box.h);
    let done = await sent;
    if (!done) done = await put(Promise.resolve(blob)).then(() => true, () => false);
    if (url) URL.revokeObjectURL(url); url = URL.createObjectURL(blob);
    const show = ok => {
      showCard(`<img alt="The part you picked" src="${url}"><p><b>${ok ? 'Copied as a picture' : 'Your picture is ready'}</b>${ok ? 'Paste it into any document or message.' : 'To paste it into other programs, this browser asks for one more click.'}${where}</p><div>${ok ? '' : '<button type="button" data-s="copy" class="on">Copy</button>'}<a download="${name}.png" href="${url}">Save picture</a><button type="button" data-s="x">Close</button></div>`, ok ? 7000 : 0);
      const c = card.querySelector('[data-s="copy"]');
      if (c) c.onclick = () => put(Promise.resolve(blob)).then(() => show(true), () => { card.querySelector('p').innerHTML = '<b>Copying is blocked here</b>Save the picture instead.'; c.remove(); });
    };
    show(done);
  }

  /* ---------- picking the part ---------- */
  let layer = null, stop = () => {};
  function start({ whole, wholeName = 'Everything on screen', name = 'picture', onEnd = () => {}, onPicture = () => {}, where = '' } = {}) {   // onPicture(blob, w, h): it is ready; where = how to paste it on these pages
    if (layer) { stop(); return; }
    closeCard(); fonts();   // fetched while the box is being drawn
    layer = document.createElement('div'); layer.className = 'snip';
    layer.innerHTML = `<div class="snip-box" hidden></div><div class="snip-hint"><span>Drag a box around what you want to copy</span><button type="button" data-s="all">${wholeName}</button><button type="button" data-s="x">Cancel</button></div>`;
    document.body.appendChild(layer);
    const frame = layer.querySelector('.snip-box'), hint = layer.querySelector('.snip-hint');
    let from = null, box = null, id = null;
    const key = e => {
      if (e.metaKey || e.ctrlKey) return;
      if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); stop(); }
      else if (e.key === 'Enter' && !e.target.closest('.snip-hint button')) { e.preventDefault(); e.stopPropagation(); all(); }
      else if (e.key !== 'Tab' && e.key !== 'Enter' && e.key !== ' ') e.stopPropagation();
    };
    stop = () => { if (!layer) return; layer.remove(); layer = null; window.removeEventListener('keydown', key, true); window.removeEventListener('resize', stop); onEnd(); };
    const finish = b => { stop(); take(b, name, onPicture, where); };
    const all = () => { const r = whole && whole.getBoundingClientRect(), x = r ? Math.max(0, r.left) : 0, y = r ? Math.max(0, r.top) : 0; finish({ x, y, w: (r ? Math.min(innerWidth, r.right) : innerWidth) - x, h: (r ? Math.min(innerHeight, r.bottom) : innerHeight) - y }); };
    window.addEventListener('keydown', key, true); window.addEventListener('resize', stop);
    hint.addEventListener('pointerdown', e => e.stopPropagation());
    hint.querySelector('[data-s="x"]').onclick = () => stop(); hint.querySelector('[data-s="all"]').onclick = all;
    layer.addEventListener('pointerdown', e => {
      if (e.button > 0 || id != null) return;
      e.preventDefault(); id = e.pointerId; from = [e.clientX, e.clientY]; box = null;
      try { layer.setPointerCapture(id); } catch (err) { /* a made-up pointer */ }
    });
    layer.addEventListener('pointermove', e => {
      if (e.pointerId !== id) return;
      const x = Math.max(0, Math.min(innerWidth, e.clientX)), y = Math.max(0, Math.min(innerHeight, e.clientY));
      box = { x: Math.min(x, from[0]), y: Math.min(y, from[1]), w: Math.abs(x - from[0]), h: Math.abs(y - from[1]) };
      frame.hidden = false; layer.classList.add('drawing'); hint.style.visibility = 'hidden';
      frame.style.cssText = `left:${box.x}px;top:${box.y}px;width:${box.w}px;height:${box.h}px`;
    });
    const up = e => {
      if (e.pointerId !== id) return; id = null;
      if (e.type === 'pointerup' && box && box.w > 7 && box.h > 7) { finish(box); return; }
      frame.hidden = true; layer.classList.remove('drawing'); hint.style.visibility = '';
    };
    layer.addEventListener('pointerup', up); layer.addEventListener('pointercancel', up);
    layer.addEventListener('touchmove', e => e.preventDefault(), { passive: false });
    layer.addEventListener('wheel', e => e.preventDefault(), { passive: false });
    layer.addEventListener('click', e => e.stopPropagation());
  }

  window.Snip = { start, stop: () => stop(), picture, get on() { return !!layer; } };
})();
