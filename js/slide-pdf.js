/* Slides to a PDF file, made in the browser (iPad and iPhone; loaded on demand by app.js).
   Safari there prints on the printer's paper whatever the page asks for, with its own margins and address lines, so a
   slide can never fill a page of the print dialog. Here every slide is drawn as a picture of its own 16:9 page instead,
   and the pages are put together as a PDF, the same pages a computer's "Save as PDF" gives.
   How: the slide's HTML, with the page's own style sheets, fonts and pictures put inside it, becomes an SVG image
   (foreignObject), which a canvas can draw. Nothing leaves the device.
   SlidePdf.make(units, { scale, title, progress(i, n), stopped() }) -> Promise<Blob>, or null when stopped.
   The caller lays the slides out for printing first (preparePrint in app.js). */
(function () {
  const XHTML = 'http://www.w3.org/1999/xhtml', SVG = 'http://www.w3.org/2000/svg', W = 960;
  const asData = blob => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r.readAsDataURL(blob); });
  const files = {};
  const embed = url => (files[url] = files[url] || fetch(url).then(r => { if (!r.ok) throw new Error(r.status); return r.blob(); }).then(asData).catch(e => { delete files[url]; throw e; }));   // a failed download is tried again next time

  // The font files the page has in use, as @font-face rules that carry the file itself.
  async function fonts() {
    // browsers write the same range as U+0000-00FF or U+0-FF, and a weight as 400 or normal
    const norm = s => String(s).replace(/["'\s]/g, '').toLowerCase().replace(/^normal$/, '400').replace(/^bold$/, '700').replace(/(\+|-)0+(?=[0-9a-f])/g, '$1');
    const inUse = new Set([...document.fonts].filter(f => f.status === 'loaded').map(f => [f.family, f.style, f.weight, f.unicodeRange].map(norm).join('|')));
    const sheets = await Promise.all([...document.querySelectorAll('link[rel="stylesheet"]')].map(l => fetch(l.href).then(r => r.text()).catch(() => '')));
    const faces = [];
    sheets.join('\n').replace(/@font-face\s*\{([^}]*)\}/g, (all, body) => {
      const get = (k, d) => { const m = body.match(new RegExp('(?:^|[;\\s])' + k + '\\s*:\\s*([^;]+)')); return m ? m[1].trim() : d; };
      const url = body.match(/url\(["']?([^"')]+)["']?\)/);
      if (url && inUse.has([get('font-family', ''), get('font-style', 'normal'), get('font-weight', 'normal'), get('unicode-range', 'U+0-10FFFF')].map(norm).join('|'))) faces.push([all, url[0], url[1]]);
    });
    const css = await Promise.all(faces.map(([all, at, url]) => embed(url).then(d => all.replace(at, 'url("' + d + '")').replace(/font-display[^;]*;/, '')).catch(() => '')));
    return css.join('\n');
  }
  // The page's own rules; those for print count here, on the screen, too.
  // live = as on the screen (js/snip.js): the print rules stay off, and nothing is caught halfway through an animation.
  const styles = live => { const s = [...document.querySelectorAll('style')].map(x => x.textContent).join('\n'); return live ? s + '\n*,*::before,*::after{animation:none!important;transition:none!important}*{scrollbar-width:none!important}*::-webkit-scrollbar{display:none!important}' : s.replace(/@media print\b/g, '@media all').replace(/@page[^{]*\{[^}]*\}/g, ''); };

  // A copy of one slide inside copies of the elements around it, so that every rule still applies.
  // live = as it stands on the screen: every element around it keeps its own width and font size, and edge px are left free at the top and left.
  // shell = the element without its contents.
  async function copy(u, live, edge = 0, shell = false) {
    const c = u.cloneNode(!shell), from = shell ? [] : [...u.querySelectorAll('*')], to = [...c.querySelectorAll('*')], wait = [], drop = [];
    from.forEach((e, i) => {
      const t = to[i], tag = e.localName;
      if (tag === 'script' || tag === 'iframe' || e.matches('.ink-layer, .ink-print')) { drop.push(t); return; }   // the pen ink is drawn in picture()
      if (live && (e.scrollLeft || e.scrollTop) && tag !== 'textarea' && tag !== 'input') [...t.children].forEach(k => { k.style.position = 'relative'; k.style.left = -e.scrollLeft + 'px'; k.style.top = -e.scrollTop + 'px'; });
      if (live && tag === 'a') { const s = getComputedStyle(e); t.style.color = s.color; t.style.textDecorationLine = s.textDecorationLine; }   // inside a picture nothing counts as a link
      if (tag === 'canvas') {
        const s = getComputedStyle(e);
        let d = ''; try { d = e.width && e.height ? e.toDataURL('image/png') : ''; } catch (err) { /* a canvas with foreign pixels */ }
        t.style.cssText += `;display:${s.display === 'none' ? 'none' : s.display === 'inline' ? 'inline-block' : s.display};width:${e.offsetWidth}px;height:${e.offsetHeight}px;box-sizing:border-box;background:url("${d}") center/${/contain|cover/.test(s.objectFit) ? s.objectFit : '100% 100%'} no-repeat content-box`;
      } else if (tag === 'img') {
        t.removeAttribute('loading'); t.removeAttribute('srcset');
        const src = e.currentSrc || e.src;
        if (src && !src.startsWith('data:')) wait.push(embed(src).then(d => t.setAttribute('src', d)).catch(() => t.removeAttribute('src')));
      } else if (tag === 'image') {   // a picture inside an SVG figure
        const src = e.href.baseVal;
        if (src && !src.startsWith('data:')) wait.push(embed(new URL(src, document.baseURI).href).then(d => { t.removeAttribute('xlink:href'); t.setAttribute('href', d); }).catch(() => {}));
      } else if (tag === 'input' && e.type === 'range') {   // Safari draws its own slider knob wrongly in a picture
        const s = getComputedStyle(e), w = e.offsetWidth, lo = +(e.min || 0), hi = +(e.max || 100), at = Math.round(7 + (hi > lo ? (e.value - lo) / (hi - lo) : 0) * (w - 14));
        const col = s.accentColor && s.accentColor !== 'auto' ? s.accentColor : '#500000', k = document.createElement('span'), rail = live ? 'var(--line)' : '#dcdcdc';
        k.style.cssText = `display:${s.display === 'none' ? 'none' : 'inline-block'};flex:none;width:${w}px;height:${e.offsetHeight}px;margin:${s.margin};vertical-align:middle;grid-area:${s.gridArea};background:radial-gradient(circle at ${at}px 50%,${col} 6.5px,transparent 7px),linear-gradient(${col},${col}) 0 50%/${at}px 5px no-repeat,linear-gradient(${rail},${rail}) 0 50%/100% 5px no-repeat`;
        t.replaceWith(k);
      } else if (tag === 'input') { t.setAttribute('value', e.value); if (e.checked) t.setAttribute('checked', ''); else t.removeAttribute('checked'); }
      else if (tag === 'textarea') t.textContent = e.value;
      else if (tag === 'option') { if (e.selected) t.setAttribute('selected', ''); else t.removeAttribute('selected'); }
    });
    await Promise.all(wait);
    drop.forEach(t => t.remove());
    // shapes that live elsewhere on the page (MathJax keeps every letter once)
    const defs = document.createElementNS(SVG, 'svg'), have = new Set();
    defs.setAttribute('style', 'position:absolute;width:0;height:0;overflow:hidden');
    const need = root => root.querySelectorAll('use').forEach(x => {
      const id = (x.getAttribute('href') || x.getAttribute('xlink:href') || '').slice(1);
      if (!id || have.has(id) || c.querySelector('#' + CSS.escape(id))) return;
      have.add(id);
      const g = document.getElementById(id); if (!g) return;
      const k = g.cloneNode(true); defs.appendChild(k); need(k);
    });
    need(c);
    let top = c;
    if (live) c.style.cssText += `;position:relative!important;inset:auto!important;margin:0!important;justify-self:start!important;transform:none!important;box-sizing:border-box!important;width:${u.offsetWidth}px!important;height:${u.offsetHeight}px!important;max-width:none!important;max-height:none!important`;
    for (let p = u.parentElement; p; p = p.parentElement) {
      const k = p.cloneNode(false);
      if (live) {
        const s = getComputedStyle(p), wide = p.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight), e = p === document.body ? edge : 0;
        k.removeAttribute('hidden');
        k.style.cssText += `;display:block!important;position:static!important;margin:0!important;justify-items:start!important;justify-self:start!important;align-content:normal!important;padding:${e}px 0 0 ${e}px!important;border:0!important;box-sizing:content-box!important;transform:none!important;overflow:visible!important;box-shadow:none!important;filter:none!important;min-height:0!important;height:auto!important;max-height:none!important;background:none!important;width:${wide}px!important;max-width:none!important;font-size:${s.fontSize}!important`;
        k.setAttribute('data-around', '');
      } else if (p !== document.documentElement) k.style.cssText += ';display:block!important;position:static!important;margin:0!important;padding:0!important;border:0!important;transform:none!important;min-height:0!important;background:#fff!important;width:' + W + 'px!important;max-width:none!important';
      else k.style.cssText += ';margin:0!important;padding:0!important;background:#fff!important;width:' + W + 'px!important';
      if (p === document.body) k.appendChild(defs);
      k.appendChild(top); top = k;
    }
    return top;
  }

  // Is this part of a picture one flat color? Looked at in 12 by 12 points.
  const eye = document.createElement('canvas'); eye.width = eye.height = 12;
  function plain(src, x, y, w, h) {
    const c = eye.getContext('2d', { willReadFrequently: true });
    c.fillStyle = '#fff'; c.fillRect(0, 0, 12, 12);
    try { c.drawImage(src, x, y, w, h, 0, 0, 12, 12); const d = c.getImageData(0, 0, 12, 12).data; for (let i = 4; i < d.length; i++) if (Math.abs(d[i] - d[i % 4]) > 6) return false; } catch (e) { /* not readable */ }
    return true;
  }
  // The canvases and images on a slide that have something on them, as rectangles on the slide.
  function pictures(u, high) {
    const o = u.getBoundingClientRect();
    return [...u.querySelectorAll('canvas:not(.ink-layer), img:not(.ink-print)')].filter(e => (e.localName === 'canvas' ? e.width && e.height && !plain(e, 0, 0, e.width, e.height) : e.naturalWidth && !plain(e, 0, 0, e.naturalWidth, e.naturalHeight)))
      .map(e => { const r = e.getBoundingClientRect(); return { x: r.left - o.left, y: r.top - o.top, w: r.width, h: r.height, seen: !!e.offsetParent && getComputedStyle(e).visibility !== 'hidden' }; })
      .filter(p => p.seen && p.w > 4 && p.h > 4 && p.x >= 0 && p.y >= 0 && p.x + p.w <= W + 1 && p.y + p.h <= high + 1);
  }

  async function picture(u, css, scale) {
    const h = Math.max(1, Math.round(u.getBoundingClientRect().height)), page = await copy(u), html = document.documentElement;
    const head = document.createElementNS(XHTML, 'head'), st = document.createElementNS(XHTML, 'style');
    st.textContent = css; head.appendChild(st); page.insertBefore(head, page.firstChild);
    // as wide as the window, so that rules for wide and narrow screens pick the same side as on the page; the canvas keeps the slide
    const vw = Math.max(W, innerWidth), svg = document.createElementNS(SVG, 'svg'), fo = document.createElementNS(SVG, 'foreignObject');
    svg.setAttribute('width', vw); svg.setAttribute('height', h); svg.setAttribute('class', html.className);
    if (html.dataset.theme) svg.setAttribute('data-theme', html.dataset.theme);
    fo.setAttribute('width', vw); fo.setAttribute('height', h); fo.appendChild(page); svg.appendChild(fo);
    const img = new Image();
    img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(new XMLSerializer().serializeToString(svg));
    await img.decode();
    const cv = document.createElement('canvas'); cv.width = W * scale; cv.height = Math.round(h * scale);
    const x = cv.getContext('2d');
    // the pen ink, straight onto the page: a thin line that came late would not be missed by the check below
    const at = u.getBoundingClientRect(), ink = [...u.querySelectorAll(':scope > .ink-print')].filter(i => i.offsetWidth).map(i => [i, i.getBoundingClientRect()]);
    await Promise.all(ink.map(([i]) => i.decode().catch(() => {})));
    const draw = () => {
      x.fillStyle = '#fff'; x.fillRect(0, 0, cv.width, cv.height); x.drawImage(img, 0, 0, vw * scale, h * scale);
      ink.forEach(([i, r]) => x.drawImage(i, (r.left - at.left) * scale, (r.top - at.top) * scale, r.width * scale, r.height * scale));
    };
    // Safari reports the image as ready before the fonts and pictures inside it are: draw until two drawings agree
    // and every picture that is not plain is there (at most some 3 seconds)
    const pics = pictures(u, cv.height / scale);
    let was = '', now = '';
    for (let i = 0; i < 30; i++) {
      draw(); now = cv.toDataURL('image/jpeg', 0.92);
      if (i && now === was && (i > 28 || pics.every(p => !plain(cv, p.x * scale, p.y * scale, p.w * scale, p.h * scale)))) break;
      was = now; await new Promise(r => setTimeout(r, i ? 100 : 40));
    }
    const jpg = Uint8Array.from(atob(now.slice(now.indexOf(',') + 1)), ch => ch.charCodeAt(0));
    const o = u.getBoundingClientRect();
    const links = [...u.querySelectorAll('a[href^="http"]')].flatMap(a => [...a.getClientRects()].map(r => ({ url: a.href, x: r.left - o.left, y: r.top - o.top, w: r.width, h: r.height }))).filter(r => r.w && r.h);
    const out = { jpg, w: cv.width, h: cv.height, high: h, links };
    cv.width = cv.height = 0;   // Safari frees the memory of a canvas late
    return out;
  }

  // A PDF with one picture per page (a page is 10 inches wide, like the printed slides) and the slides' links.
  function pdf(pages, title) {
    const enc = new TextEncoder(), parts = [], at = [];
    let n = 0;
    const put = d => { const b = typeof d === 'string' ? enc.encode(d) : d; parts.push(b); n += b.length; };
    const obj = (id, ...body) => { at[id] = n; put(id + ' 0 obj\n'); body.forEach(put); put('\nendobj\n'); };
    const k = 720 / W, f = v => (Math.round(v * 100) / 100).toString();
    const text = s => '<FEFF' + [...Array(s.length).keys()].map(i => s.charCodeAt(i).toString(16).padStart(4, '0')).join('').toUpperCase() + '>';
    put('%PDF-1.4\n'); put(new Uint8Array([37, 226, 227, 207, 211, 10]));
    const kid = i => 4 + i * 3;
    obj(1, '<</Type/Catalog/Pages 2 0 R/ViewerPreferences<</DisplayDocTitle true>>>>');
    obj(2, `<</Type/Pages/Count ${pages.length}/Kids[${pages.map((p, i) => kid(i) + ' 0 R').join(' ')}]>>`);
    obj(3, `<</Title${text(title)}>>`);
    pages.forEach((p, i) => {
      const id = kid(i), high = p.high * k, c = `q 720 0 0 ${f(high)} 0 0 cm /I Do Q`;
      const notes = p.links.map(l => `<</Type/Annot/Subtype/Link/Border[0 0 0]/Rect[${f(l.x * k)} ${f(high - (l.y + l.h) * k)} ${f((l.x + l.w) * k)} ${f(high - l.y * k)}]/A<</S/URI/URI(${l.url.replace(/[()\\]/g, '\\$&')})>>>>`).join('');
      obj(id, `<</Type/Page/Parent 2 0 R/MediaBox[0 0 720 ${f(high)}]/Resources<</XObject<</I ${id + 2} 0 R>>>>/Contents ${id + 1} 0 R${notes ? '/Annots[' + notes + ']' : ''}>>`);
      obj(id + 1, `<</Length ${c.length}>>stream\n${c}\nendstream`);
      obj(id + 2, `<</Type/XObject/Subtype/Image/Width ${p.w}/Height ${p.h}/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/DCTDecode/Length ${p.jpg.length}>>stream\n`, p.jpg, '\nendstream');
    });
    const xref = n, count = 4 + pages.length * 3;
    put(`xref\n0 ${count}\n0000000000 65535 f \n`);
    for (let i = 1; i < count; i++) put(String(at[i]).padStart(10, '0') + ' 00000 n \n');
    put(`trailer\n<</Size ${count}/Root 1 0 R/Info 3 0 R>>\nstartxref\n${xref}\n%%EOF\n`);
    return new Blob(parts, { type: 'application/pdf' });
  }

  window.SlidePdf = {
    parts: { styles, fonts, copy, plain, embed, XHTML, SVG },   // for js/snip.js
    async make(units, { scale = 2.5, title = 'Slides', progress = () => {}, stopped = () => false } = {}) {
      progress(0, units.length);
      const css = styles() + '\n' + (await fonts()), pages = [];
      for (const u of units) {
        if (stopped()) return null;
        pages.push(await picture(u, css, scale));
        progress(pages.length, units.length);
        await new Promise(r => setTimeout(r, 0));
      }
      return stopped() ? null : pdf(pages, title);
    }
  };
})();
