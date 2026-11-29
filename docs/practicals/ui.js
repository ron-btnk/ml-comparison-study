/* Small shared helpers for the Practicals pages: building DOM, colours,
   sharp canvases, number formats. Nothing here knows about models. */

(function () {
  "use strict";

  // ---------------------------------------------------------------- DOM
  // el("div", {class: "x", onclick: f}, child, "text", ...)
  function el(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") e.className = v;
      else if (k === "text") e.textContent = v;
      else if (k === "html") e.innerHTML = v;
      else if (k === "style" && typeof v === "object") Object.assign(e.style, v);
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) e.append(kid.nodeType ? kid : String(kid));
    return e;
  }
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  // A panel: header strip (title + optional right-hand note) and a body.
  function panel(title, note, ...body) {
    const n = el("span", { class: "panel-note" }, note || "");
    const p = el("section", { class: "panel" }, el("header", {}, el("h3", { text: title }), n), el("div", { class: "panel-body" }, ...body));
    p.note = n; p.body = p.lastChild;
    return p;
  }
  // A segmented control: seg([{value, label}], value, onChange)
  function seg(options, value, onChange) {
    const box = el("div", { class: "seg", role: "radiogroup" });
    const set = (v) => { box.value = v; [...box.children].forEach((b) => b.setAttribute("aria-checked", b.dataset.v === String(v))); };
    for (const o of options) {
      box.append(el("button", { type: "button", role: "radio", "data-v": String(o.value), onclick: () => { set(o.value); onChange(o.value); } }, o.label));
    }
    box.set = set; set(value);
    return box;
  }

  // ---------------------------------------------------------------- colours
  // Read once from the CSS variables, again only when the theme changes
  // (reading them on every frame is slow).
  const NAMES = ["ink", "ink-2", "muted", "hairline", "axis", "surface", "page", "model", "baseline", "good", "bad",
    "tint", "neutral-bg", "accent", "court", "warn", "c-down", "c-stay", "c-up", "c-neg", "c-pos"];
  let C = {};
  const listeners = [];
  function readColours() {
    // Read from <body>: the console and arcade looks set their colours there (style.css).
    const s = getComputedStyle(document.body || document.documentElement);
    C = Object.fromEntries(NAMES.map((n) => [n, s.getPropertyValue("--" + n).trim() || "#888"]));
  }
  const col = (n) => C[n] || (readColours(), C[n]);
  if (typeof matchMedia !== "undefined") {
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { readColours(); listeners.forEach((f) => f()); });
  }
  const onTheme = (f) => listeners.push(f);
  // Switching between the game tabs (arcade) and the others changes colours: redraw with the new ones.
  if (typeof MutationObserver !== "undefined" && document.body) {
    new MutationObserver(() => { readColours(); listeners.forEach((f) => f()); }).observe(document.body, { attributes: true, attributeFilter: ["class"] });
  }
  function alpha(hex, a) {
    const h = hex.replace("#", "");
    if (h.length !== 6) return hex;
    return `rgba(${parseInt(h.slice(0, 2), 16)},${parseInt(h.slice(2, 4), 16)},${parseInt(h.slice(4), 16)},${a})`;
  }

  // ---------------------------------------------------------------- canvas
  // Size the canvas to its box at the screen's pixel density (sharp on every
  // screen). The pixel buffer is only reallocated when the size changes.
  function canvas(cv, h) {
    const dpr = window.devicePixelRatio || 1, w = Math.max(50, Math.round(cv.clientWidth || cv.parentNode.clientWidth || 300));
    h = Math.round(h ?? (cv.clientHeight || 200));
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.height = h + "px";
    }
    const c = cv.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    c.font = FONT; c.textBaseline = "middle"; c.lineWidth = 1;
    return { c, w, h, dpr };
  }
  const FONT = "11.5px ui-sans-serif, system-ui, 'Segoe UI', sans-serif";
  const MONO = "11px ui-monospace, 'Cascadia Mono', Consolas, monospace";
  function text(c, s, x, y, colour, align = "left", font = FONT) {
    c.font = font; c.fillStyle = colour || col("ink"); c.textAlign = align; c.fillText(s, x, y);
  }

  // ---------------------------------------------------------------- numbers
  const nf = (d) => new Intl.NumberFormat("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  function num(v, d = 2) { return v === null || v === undefined || Number.isNaN(v) ? "–" : nf(d).format(v); }
  function money(v) { return v === null || v === undefined || Number.isNaN(v) ? "–" : (v < 0 ? "−$" : "$") + nf(0).format(Math.abs(Math.round(v))); }
  function pct(v, d = 1) { return v === null || v === undefined || Number.isNaN(v) ? "–" : (v * 100).toFixed(d) + "%"; }
  function signedPct(v, d = 1) { return (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v * 100).toFixed(d) + "%"; }

  // Run `fn` at most once per animation frame, however often it is asked for
  // (a slider fires dozens of events a second).
  function perFrame(fn) {
    let queued = false;
    return (...args) => { if (queued) return; queued = true; requestAnimationFrame(() => { queued = false; fn(...args); }); };
  }
  // Run `fn` once things have been quiet for `ms` (for heavier charts while a slider moves).
  function debounce(fn, ms) { let t = null; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
  // A seeded random number generator (mulberry32), for repeatable draws.
  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  // Do a long job in slices so the page stays responsive; onProgress(0..1).
  function chunked(n, work, onProgress, done, budgetMs = 12) {
    let i = 0;
    (function slice() {
      const t0 = performance.now();
      while (i < n && performance.now() - t0 < budgetMs) work(i++);
      onProgress && onProgress(i / n);
      if (i < n) setTimeout(slice, 0); else done && done();
    })();
  }

  // Move labels apart vertically so none overlap: items [{y, ...}] -> same items with .ly set.
  function spread(items, gap, top, bottom) {
    const s = items.slice().sort((a, b) => a.y - b.y);
    s.forEach((it, i) => (it.ly = Math.max(it.y, i ? s[i - 1].ly + gap : top)));
    for (let i = s.length - 1; i >= 0; i--) s[i].ly = Math.min(s[i].ly, i < s.length - 1 ? s[i + 1].ly - gap : bottom);
    return items;
  }
  // Round axis steps: 1, 2 or 5 times a power of ten.
  function niceTicks(lo, hi, n = 4) {
    const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw)), f = raw / p, step = (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p;
    const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toPrecision(12));
    return out;
  }

  const MODEL_SHORT = { linear_regression: "Linear", logistic_regression: "Logistic", knn: "KNN", svm: "SVM",
    decision_tree: "Tree", random_forest: "Forest", gradient_boosting: "Boosting" };

  // "Machine learning vs The Program": the hand-written player in the games.
  function programNote(game) {
    const how = game === "tictactoe"
      ? "The Program tries every possible continuation of the game (minimax search) and picks a move that can never lose. Tic tac toe has only a few thousand positions, so this takes a fraction of a second."
      : "The Program works out with simple physics where the ball will cross its edge, bounces included, and moves its paddle there. It reads the true ball position, without the sensor noise the models get.";
    return el("details", { class: "program-note" },
      el("summary", {}, el("b", {}, "The Program"), " is not machine learning. Why is it here?"),
      el("p", {}, how),
      el("p", {}, "This is the old-fashioned way to make a game AI: a person writes the rules. Long before machine learning, game computers worked like this, ",
        "and for games with simple, exactly known rules it is often still the better choice. It needs no data, it is never unsure, and you can read exactly why it did what it did. ",
        "The models had to learn from examples and can only be as good as those examples."),
      el("p", {}, "The catch: a perfect opponent is not much fun. ",
        game === "tictactoe" ? "The best you can do against it is a draw." : "It does not miss, so the most you can do is keep the rally going.",
        " The learning models make human-like mistakes, which is what makes them beatable. And for messy problems with no clean rules (diagnosing heart disease, spotting spam) nobody can write The Program at all. That is where machine learning wins."));
  }

  window.U = { programNote, el, esc, panel, seg, col, alpha, onTheme, readColours, canvas, text, FONT, MONO, num, money, pct, signedPct,
    perFrame, debounce, rng, chunked, spread, niceTicks, MODEL_SHORT };
})();
