/* Pictures pasted onto the notes and slides (instructor, Dec 2026: paste a copied part anywhere in the notes or slides).
   A pasted picture is a mark like any other (js/ink.js); its mark only names the picture, and the picture itself is kept here, in
   this browser's IndexedDB: the storage the strokes are in holds about 5 MB for everything. Nothing leaves the device.
   InkPics.add(blob) -> Promise<{ id, w, h, kept }> · get(id) -> the image, or null while it loads or when it is not on this device
   · load(ids) reads pictures ahead · onReady = called when one that was asked for has arrived. */
(function () {
  'use strict';
  const MOST = 2400;   // longest side kept, in px
  const have = new Map();   // id -> the image, or null: being read, or not there
  let db = null;
  const open = () => (db = db || new Promise((ok, no) => {
    const r = indexedDB.open('lecture-ink-pics', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('pics');
    r.onsuccess = () => { ok(r.result); setTimeout(() => tidy(r.result), 20000); };
    r.onerror = r.onblocked = () => no(r.error);
  }));
  const ask = (store, how) => new Promise((ok, no) => { const r = how(store); r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
  const shelf = (d, mode) => d.transaction('pics', mode).objectStore('pics');

  // Pictures no mark names any more go after two days (an id starts with the time it was made). Until then an undo, or another
  // open tab, may still want them.
  async function tidy(d) {
    try {
      const ids = await ask(shelf(d, 'readonly'), s => s.getAllKeys()), ink = localStorage.getItem('lecture-ink-v1') || '', old = Date.now() - 2 * 864e5;
      ids.filter(id => parseInt(id.slice(1), 36) < old && !have.get(id) && !ink.includes('"' + id + '"')).forEach(id => shelf(d, 'readwrite').delete(id));
    } catch (e) { /* next time */ }
  }

  async function imageOf(blob) {
    const im = new Image(); im.src = URL.createObjectURL(blob);
    await im.decode();
    return im;
  }

  async function add(blob) {
    let im = await imageOf(blob);
    const w = im.naturalWidth, h = im.naturalHeight, f = MOST / Math.max(w, h);
    if (!w || !h) throw new Error('no picture');
    if (f < 1) {   // a large photo
      const c = document.createElement('canvas'); c.width = Math.round(w * f); c.height = Math.round(h * f);
      const x = c.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(im, 0, 0, c.width, c.height);
      const small = await new Promise(ok => c.toBlob(ok, blob.type === 'image/jpeg' ? 'image/jpeg' : 'image/png', 0.9));
      if (small) { URL.revokeObjectURL(im.src); blob = small; im = await imageOf(blob); }
    }
    let t = Date.now(); while (have.has('p' + t.toString(36))) t++;
    const id = 'p' + t.toString(36); have.set(id, im);
    let kept = true;
    // as bytes: some versions of Safari lose a Blob they stored
    try { const bytes = await blob.arrayBuffer(); await ask(shelf(await open(), 'readwrite'), s => s.put({ bytes, type: blob.type }, id)); } catch (e) { kept = false; }
    return { id, w, h, kept };
  }

  async function read(id) {
    have.set(id, null);
    try {
      const v = await ask(shelf(await open(), 'readonly'), s => s.get(id));
      if (!v) return;
      have.set(id, await imageOf(new Blob([v.bytes], { type: v.type })));
      api.onReady();
    } catch (e) { /* no such storage here, or not readable */ }
  }

  const api = window.InkPics = {
    add, onReady: () => {},
    get: id => { if (!have.has(id)) read(id); return have.get(id) || null; },
    load: ids => ids.forEach(id => { if (!have.has(id)) read(id); })
  };
})();
