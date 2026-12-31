# Playgrounds: how a lab is built

The Playgrounds tab (`#playgrounds`) lists full-page labs. Each lab (`#play-<slug>`) compares several methods
on the same data, and has an **Inspector**: click anything in the picture and it explains why it came out that
way, with the formula and the current numbers. `classify.js` is the reference lab: read it first.

## Files of one lab
| file | what it holds |
|---|---|
| `js/play/catalog.js` | the gallery card (title, blurb, methods, notes sections, thumbnail). `ready: true` shows it. Put the slug in one category of `PG_TOPICS`, which also sets the order in the gallery, and add it to its chapter's `labs` in `js/course-plan.js`, which links it from the home page (check: `node tools/check_plan_labs.js`). `home: true` keeps a lab out of the gallery because the home page opens it (World of neurons). Optional loads before the lab's own files: `uses` (kit parts), `scripts` (a section's widget file whose math the lab reuses) and `algos` (another lab's `-algo.js`). `next` names two or three related labs, each with what it adds; the same check covers them. |
| `js/play/<slug>-algo.js` | the algorithms, **pure** (no DOM, no `window`), UMD like `classify-algo.js`: in node `module.exports`, in the browser `window.PGA.<slug>`. Builds on `pgmath.js` (`window.PGM`). |
| `js/play/<slug>.js` | the page: `PG.register('<slug>', (body, api) => { …; return { destroy() {} }; })` |
| `tools/play_tests/test_<slug>.py` | checks of the algorithms against closed forms, NumPy, SciPy or scikit-learn; run with `uv run tools/check_playgrounds.py <slug>` |
| `tools/check_designer_torch.py` | builds the designer lab's PyTorch code and compares shapes and weight counts; run with `uv run tools/check_designer_torch.py` (it needs PyTorch, so it is not part of the checks above) |

app.js loads `pgmath.js`, `core.js`, `<slug>-algo.js`, `<slug>.js` in that order, then calls the mount function.
`body` is the empty working area inside the blue "Interactive" frame. `api.params` holds the settings from the link
(`#play-slug?k=v&…`); `api.save(obj)` writes them back (keep links shareable); `api.about(html)` sets the text under
the lab ("How to use this lab", "Things to try"; MathJax `\( \)` works there). The app adds "Further reading" after
"Things to try" from `further-reading.js`: give every new lab 2 to 6 entries there, the easiest first.
End the text with "What is simplified" (what the lab does differently from the full method or a real system, every number
read from the code) and "References" (the works behind the methods and data the lab uses). `destroy()` must stop every timer,
animation frame, observer and listener on `window`/`document`.

**A lab opens before its run** (instructor, Dec 2026): nothing is trained, converged, searched or generated until the reader presses
Run, Train or Play, and the empty pictures say so. New data, another method, another part and a new scenario go back to that
state, and so does Reset. Once a run has reached its end, a slider, a dragged point or another version of the same scenario
updates the finished result at once in labs that can refit in one go; labs that train for seconds start over. The explain modes
explain a finished model, so they open finished ("Guess first" excepted). `api.finished` is true in a tutorial example that has no
`run`: its text describes the finished picture, so the lab opens (and stays) finished there. A picture without a result always has a
visible Run button. Not for a part with nothing to wait for: a threshold to drag, a formula that follows the sliders.

## The kit (`core.js`, `window.PG`)
- `PG.layout(body)` → `{ rail, stage, insp }`: controls on the left, the picture in the middle, the Inspector on the right.
  The lab area has a **fixed height**; the rail and the Inspector scroll inside. Nothing may change the height when you
  step, play, hover or pin. Inside `stage` lay out one or more `PG.canvas(stage, {label, caption, drag})` (they fill
  the grid cells; give `L.stage` a class and style grid columns/rows in one injected `<style>` with a lab prefix).
- `PG.canvas(parent, o).fit()` → `{ ctx, w, h }` in CSS pixels (device pixel ratio handled). Call at the start of every
  draw. `visible()` is false when hidden: return early.
- `PG.view(box, w, h, {equal, pad})` maps data ↔ pixels (`X, Y, ix, iy, sx, sy`).
- Drawing helpers: `PG.field`, `PG.contour`, `PG.marker` (circle/square/triangle: shape as well as color),
  `PG.ellipse` (covariance ellipse), `PG.arrow`, `PG.text` (with `halo`), `PG.seq(t)` (sequential color).
- `PG.col()` → colors read from the CSS tokens **at draw time** (`cls` = class colors, `P` = the eight palette colors,
  `ink ink2 line surface sunk maroon good warn font mono dark`). Never hard-code a color. Redraw on `PG.onTheme(cb)`.
- `PG.pointer(canvas, { down, drag, up, click, hover, leave })` in canvas CSS pixels. Return `true` from `down` to
  capture a drag. Set `touch-action: none` (`drag: true` on the canvas) only on canvases you drag on.
- Controls: `PG.ui.group(rail, title)`, `slider` (`map/unmap` for log scales, `onInput`, `onChange`), `select`, `seg`
  (segmented buttons), `check`, `buttons`, `metrics` (stat tiles), `legend`, `note`. `PG.runner(parent, {step, reset,
  draw, toEnd, speeds, visible})` gives Play/Pause, Step, Reset and speed; it stops when hidden and, under reduced motion,
  Play jumps to the end (`toEnd`).
- `PG.inspector(L.insp, { explain(sel), idle(), same(a, b), onPin })`. A lab whose Inspector is below the picture on every screen adds `peek: 'all'`: a pick then also comes up as a card at the foot of a wide window (Inside a GPT). `insp.show(sel)` brings the card up from a link in the controls. A selection is any object `{ kind, id, … }`
  naming a thing in the picture. Call `insp.hover(sel)` on hover, `insp.toggle(sel)` on click, `insp.refresh()`
  after **every** state change (step, refit, slider). The Inspector re-explains the pinned thing from the current
  state, so the math always matches the picture. `explain` returns a card:
  `{ kicker, title, color, body (HTML, may hold \( \)), tex (display formula or list), steps ([HTML]), rows ([[name,
  value]]), mini(ctx, w, h) (a small drawing), foot }`. `idle()` explains the current method when nothing is selected.
  Draw the selected thing highlighted (ring, path, receptive field…) using `insp.active()`.
- Numbers: `PG.fmt(x, d)` for text, `PG.tex.n / vec / row / mat` for MathJax. When a formula shows rounded parts and a rounded result,
  put `PG.eq(calc, value, d, tex)` between them, with `calc` worked out from `PG.rnd(x, d)` of the parts: it gives "=" when the shown
  numbers add up and "≈" when rounding moves the last digit.

## Scenarios (`PG.scenarios` in `core.js`; the neural lab is the model)
A bar above the lab with ready-made cases, one idea each, with 2 to 4 versions to compare ("Explodes", "Fix: clip gradients").
- The list lives in `<slug>-algo.js` as `SCENARIOS`, so the bar, the tutorial and the node tests read one source. A scenario is
  `{ key, name, color, notes: '7.4', watch, variants: [{ key, name, set, see }], E }`: `watch` says what to look at, `see` what this version
  shows, `set` holds link parameters. 5 to 12 scenarios, only ones that show something the others do not.
- `PG.scenarios(body, …)` draws the bar (chips, a select on phones, versions with one result line each, "Compare all", Tutorial and
  Notes links). Call it after `PG.modes`. `pick(key, v)` writes the settings and every control; it goes through the same code as a link.
- The link keeps the scenario in `sn` and the version in `sv`. `PG.matchScenario` says which version the settings still match: after a
  change by hand no version is marked; with other data the lab goes back to Free play.
- "Compare all" runs every version from the same start in small pieces (about 24 ms each) and draws the results together, or fills the
  result lines. Curves of versions use `PG.SCN_COL`; a finished version stays visible for comparison while the next one runs.
- Every scenario has a lesson in the tutorial: `scn: ['key', …]` in the lesson. A lesson may cover two scenarios that belong together.
  Its example (`set`) opens the scenario itself, with `sn` and `sv`.
- What `watch` and `see` claim is tested in node for five random starts (where the lab has any), not only for the default seed.
- Check: `uv run tools/check_scenarios.py <slug>` and once more with `--webkit`.

## The tutorial under a lab (`tutorial.js`, `window.PG.tutorial`; content in `<slug>-tutorial.js`)
Every lab is self-contained: under it a guided tutorial teaches the ideas from zero. `cluster-tutorial.js` is the model.
The content file sets `window.PG_TUT.<slug> = { title, lead, lab, lessons, words, warm, ready }`:
- `lab(settings)` → the id of the lesson that fits the lab's current settings (what `api.save` wrote; defaults are often missing or
  null), or null. `warm`: a list of small functions (each under about 80 ms) that compute and remember the runs behind the pictures while
  the page is idle. `ready()` → a promise, only when the lessons need a file first (pretrained weights). `words`: `[[term, meaning], …]`.
- a lesson: `{ id, short (pill), title, color (palette name), def ("What it is"), idea, set, run, runner, watch, ask, note, aspect }`.
  `set` = link parameters of the lab; the button "Show it in the lab" opens a second copy of the lab with them. `run` = a speed name of the
  lab's runner: the example then plays by itself; `runner` counts the visible Run rows from 0. `watch` = one or two sentences for the guide bar.
  `def, idea, sym, choose, pick, good, bad, note, own, watch` and the facts may be text or functions that return it, for sentences with
  computed numbers. `set` is always a plain object, never a function.
  `ask: [question, () => answer]`. `aspect` = width / height of its pictures ('4/3'), default square.
- the middle of a lesson, any of these, always shown in this order: `film()` (a row of pictures `[[draw, caption], …]`), `steps()` (the chart),
  `sym` (what the symbols mean) with `choose, pick(), good, bad` or free `facts: [[label, html, 'g'|'b'|''], …]`, `how` (tiles), `table`
  (rows × columns with a score and small pictures) or `tex` + `sym`, `work()` (a worked example with a picture), `tree` (which method?), `own` (a tip).
- `steps()` → `{ ok, loop, list: [{ t, d, draw, alt, tex | rule, n: [html, …] }, …] }`: one column per step with its box, picture, formula
  (or `rule`, a short rule in words) and the same step in real numbers. `loop = { from, to, ask, back, on }` draws the arrow back over steps
  `from`–`to`. `ok` = every calculation shown on the page gives, from the rounded numbers shown, the rounded result shown (`PG.tut.same`).
- `draw` is `(ctx, w, h, C) => …` (colors from `C`, text through `PG.text`, at least 11 px) or a string of HTML (`PG.tut.tok`, `PG.tut.bub`, a table).
  `PG.tut` holds the shared helpers: numbers, color keys, dots, lines, axes, bars, heat maps, nodes, boxes.
- Everything is computed with the lab's own `-algo.js` on the same data, seeds and settings the example opens, so tutorial and lab agree.
- Check: `uv run --with playwright python tools/check_tutorials.py <slug>` (server: `python3 tools/serve.py 8813`).

## Rules
- **Correct first.** Every formula in the Inspector is filled from the same fitted/stepped object the canvas draws.
  The algorithm file is tested in node: compare to scikit-learn/NumPy/SciPy or to a closed form. A lab is not
  ready until `uv run tools/check_playgrounds.py <slug>` passes.
- **Look:** palette colors for figures (`--p-blue …`), maroon only for the brand; light and dark both readable; the
  frame comes from the host (`.bench`), never restyle it. Extra CSS: one injected `<style id="<slug>-style">` with
  classes prefixed by the lab (`.cl-…` in classify), sized in `em`.
- **Ids:** only through `PG.id()`; the site checks for duplicate ids.
- **Text:** plain, short sentences, second person; spell out every acronym the first time in the lab (Inspector idle
  text and about text); no emoji. Python is not used here (vanilla JavaScript only, no libraries, no network).
- **Performance:** a draw under ~16 ms while dragging; cache expensive fields; coarser grids while dragging; long
  training runs a few steps per animation frame.
- **Phones:** at 375 px the stage, then the rail, then the Inspector stack; no horizontal scroll.
- **Accessibility:** canvases have `aria-label`s; the Inspector is `aria-live`; keyboard: canvases are focusable, give
  Enter/arrows a sensible meaning where it fits.

A lesson that explains the word NaN writes it as `<b class="lit">NaN</b>`, so that `tools/check_tutorials.py` does not take it for a broken number.

## Scenarios of the Neural network lab

`SCENARIOS` in `neural-algo.js` is the one source for the bar above the lab, the tutorial and the tests. A scenario is a list of link parameters on top of `SCN_DEF`, with versions (`variants`) that change a few of them. After any change run `uv run tools/check_playgrounds.py neural`: it trains every version from several starting weights and checks that each shows what its text says.
