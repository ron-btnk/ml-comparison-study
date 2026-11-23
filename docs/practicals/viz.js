/* "Inside the model": one small picture per kind of model, drawn on a canvas.

   Viz.inside(canvas, P, m, out, opts) draws what model `m` did to reach the
   answer `out` (from Engine.predict). P is the practical's data file.

     KNN                 the training points (2 of the dimensions), the query, its k neighbours
     logistic / linear   how much each feature pushed the score up or down
     decision tree       the questions it asked, in order, and the leaf it reached
     random forest       how the trees voted, plus the first tree's questions
     gradient boosting   the score after every round of small trees
     SVM                 which support vectors the case resembles, and the class duels

   Viz.text(...) returns the same explanation as one plain sentence. */

(function () {
  "use strict";
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim() || "#888";
  const CLASS3 = ["#d6455d", "#8a8a8a", "#2a9d55"];          // down, stay, up
  const CLASS2 = ["#2a9d55", "#d6455d"];                     // healthy (good) / sick
  const classColour = (P, c) => (P.key === "markets" ? ["#d6455d", "#2a9d55"][c] : P.classes.length === 3 ? CLASS3[c] : CLASS2[c]);

  function fmt(v, f, P) {
    if (v === null || v === undefined || Number.isNaN(v)) return "?";
    const st = P && f !== undefined ? P.stats[P.features[f]] : null;
    if (st && st.int) return String(Math.round(v));
    const a = Math.abs(v);
    return a >= 1000 ? Math.round(v).toLocaleString("en-US") : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toFixed(3);
  }
  // always "en-US": a German Windows would otherwise write $200.458 for two hundred thousand
  function money(v, P) { return P.unit === "$" ? (v < 0 ? "−" : "") + "$" + Math.round(Math.abs(v)).toLocaleString("en-US") : fmt(v); }
  const short = (P, f) => P.labels[P.features[f]].replace(/\s*\(.*\)/, "");

  function setup(canvas, h) {
    const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth || 320;
    canvas.width = w * dpr; canvas.height = h * dpr; canvas.style.height = h + "px";
    const c = canvas.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    c.font = "12px system-ui, sans-serif";
    c.textBaseline = "middle";
    return { c, w, h };
  }
  function label(c, text, x, y, colour, align = "left", bold = false) {
    c.fillStyle = colour || css("--ink"); c.textAlign = align;
    c.font = (bold ? "600 " : "") + "12px system-ui, sans-serif";
    c.fillText(text, x, y);
  }
  // un-scale a training point back to the units on the sliders
  const raw = (m, row, j) => (m.pre.mean ? row[j] * m.pre.scale[j] + m.pre.mean[j] : row[j]);

  // ------------------------------------------------------------- KNN
  function drawKnn(canvas, P, m, out, opts) {
    const { c, w, h } = setup(canvas, 300);
    const ax = opts.ax ?? 0, ay = opts.ay ?? 1, pad = 34;
    const lo = (j) => P.stats[P.features[j]].min, hi = (j) => P.stats[P.features[j]].max;
    const X = (v) => pad + ((v - lo(ax)) / (hi(ax) - lo(ax) || 1)) * (w - pad - 10);
    const Y = (v) => h - pad - ((v - lo(ay)) / (hi(ay) - lo(ay) || 1)) * (h - pad - 10);
    c.strokeStyle = css("--axis"); c.strokeRect(pad, 10, w - pad - 10, h - pad - 10);
    label(c, short(P, ax) + " →", w - 10, h - 12, css("--ink-2"), "right");
    c.save(); c.translate(11, 14); c.rotate(-Math.PI / 2); label(c, "← " + short(P, ay), -h + pad + 14, 0, css("--ink-2"), "left"); c.restore();
    // regression: colour by value (light = low, dark = high)
    let ymin = Infinity, ymax = -Infinity;
    if (P.task === "regression") m.y.forEach((v) => { ymin = Math.min(ymin, v); ymax = Math.max(ymax, v); });
    const colourOf = (yv) => (P.task === "regression"
      ? `hsl(212, 70%, ${80 - 50 * ((yv - ymin) / (ymax - ymin || 1))}%)` : classColour(P, yv));
    const step = Math.max(1, Math.floor(m.X.length / 1800));
    c.globalAlpha = 0.35;
    for (let i = 0; i < m.X.length; i += step) {
      c.fillStyle = colourOf(m.y[i]);
      c.fillRect(X(raw(m, m.X[i], ax)) - 1.5, Y(raw(m, m.X[i], ay)) - 1.5, 3, 3);
    }
    c.globalAlpha = 1;
    const q = out.explain.x, qx = X(raw(m, q, ax)), qy = Y(raw(m, q, ay));
    out.explain.neighbours.forEach((nb) => {
      const r = m.X[nb.i], nx = X(raw(m, r, ax)), ny = Y(raw(m, r, ay));
      c.strokeStyle = colourOf(nb.y); c.lineWidth = 1 + 3 * nb.weight;
      c.beginPath(); c.moveTo(qx, qy); c.lineTo(nx, ny); c.stroke();
      c.fillStyle = colourOf(nb.y); c.beginPath(); c.arc(nx, ny, 4.5, 0, 7); c.fill();
      c.strokeStyle = css("--ink"); c.lineWidth = 1; c.stroke();
    });
    c.fillStyle = css("--ink"); c.beginPath(); c.arc(qx, qy, 6, 0, 7); c.fill();
    c.strokeStyle = css("--surface"); c.lineWidth = 2; c.stroke(); c.lineWidth = 1;
    if (P.task !== "regression") {
      let lx = pad + 6;
      P.classes.forEach((name, k) => { c.fillStyle = classColour(P, k); c.fillRect(lx, 18, 9, 9); label(c, name, lx + 13, 23, css("--ink-2")); lx += 18 + c.measureText(name).width + 12; });
    }
    label(c, "● this case", w - 14, 23, css("--ink"), "right");
  }

  // ------------------------------------------------------------- linear
  function drawLinear(canvas, P, m, out) {
    const e = out.explain;
    const items = e.contrib.map((v, j) => ({ j, v })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v)).slice(0, 10);
    const rowH = 22, { c, w, h } = setup(canvas, 30 + rowH * (items.length + 1));
    const mx = Math.max(...items.map((t) => Math.abs(t.v)), Math.abs(e.bias), 1e-9), mid = w * 0.62, half = w * 0.36;
    c.strokeStyle = css("--axis"); c.beginPath(); c.moveTo(mid, 6); c.lineTo(mid, h - 6); c.stroke();
    const rows = items.concat([{ j: -1, v: e.bias }]);
    rows.forEach((t, r) => {
      const y = 20 + r * rowH, len = (t.v / mx) * half * 0.95;
      c.fillStyle = t.j < 0 ? css("--baseline") : t.v >= 0 ? "#2a78d6" : "#d6455d";
      c.fillRect(Math.min(mid, mid + len), y - 7, Math.abs(len), 14);
      label(c, t.j < 0 ? "starting value (bias)" : short(P, t.j), mid - 8 - (t.v < 0 ? Math.abs(len) : 0), y, css("--ink-2"), "right");
      const txt = (t.v >= 0 ? "+" : "") + (P.task === "regression" && P.unit === "$" ? money(t.v, P) : t.v.toFixed(2));
      if (mid + Math.max(len, 0) + 5 + c.measureText(txt).width > w - 4) label(c, txt, mid + len - 5, y, "#fff", "right", true); // no room: inside the bar
      else label(c, txt, mid + Math.max(len, 0) + 5, y, css("--ink"));
    });
  }

  // ------------------------------------------------------------- tree path
  function drawPath(canvas, P, path, leafText, maxSteps = 12) {
    const show = path.slice(0, maxSteps), rowH = 24;
    const { c, w, h } = setup(canvas, 16 + rowH * (show.length + 1) + (path.length > maxSteps ? rowH : 0));
    show.forEach((s, i) => {
      const y = 14 + i * rowH;
      c.fillStyle = s.yes ? "rgba(42,120,214,.12)" : "rgba(214,69,93,.10)";
      c.fillRect(4 + i * 3, y - 10, w - 8 - i * 3, 20);
      label(c, `${i + 1}. ${short(P, s.f)} ≤ ${fmt(s.t, s.f, P)} ?`, 10 + i * 3, y, css("--ink"));
      label(c, `${fmt(s.v, s.f, P)} → ${s.yes ? "yes" : "no"}`, w - 10, y, s.yes ? "#2a78d6" : "#d6455d", "right", true);
    });
    let y = 14 + show.length * rowH;
    if (path.length > maxSteps) { label(c, `… ${path.length - maxSteps} more questions`, 10, y, css("--muted")); y += rowH; }
    label(c, "▶ " + leafText, 10, y, css("--ink"), "left", true);
  }

  function leafSummary(P, out) {
    if (P.task === "regression") return `leaf says ${money(out.value, P)}`;
    return "leaf: " + P.classes.map((n, k) => `${n} ${Math.round(out.proba[k] * 100)}%`).join(" · ");
  }

  // ------------------------------------------------------------- forest
  function drawForest(canvas, P, m, out) {
    const e = out.explain, n = m.trees.length;
    if (P.task === "regression") return drawHistogram(canvas, P, e.values, out.value, `${n} trees' guesses`);
    const { c, w } = setup(canvas, 40 + 26 * P.classes.length);
    label(c, `How the ${n} trees voted`, 8, 12, css("--ink-2"));
    P.classes.forEach((name, k) => {
      const y = 36 + k * 26, bw = (e.votes[k] / n) * (w - 150);
      c.fillStyle = classColour(P, k); c.fillRect(90, y - 9, bw, 18);
      label(c, name, 82, y, css("--ink"), "right");
      label(c, `${e.votes[k]} trees`, 96 + bw, y, css("--ink"));
    });
  }
  function drawHistogram(canvas, P, values, chosen, title) {
    const { c, w, h } = setup(canvas, 150);
    const lo = Math.min(...values), hi = Math.max(...values), bins = 24, cnt = new Array(bins).fill(0);
    values.forEach((v) => cnt[Math.min(bins - 1, Math.floor(((v - lo) / (hi - lo || 1)) * bins))]++);
    const mx = Math.max(...cnt), bw = (w - 20) / bins;
    cnt.forEach((k, i) => { c.fillStyle = css("--model"); c.fillRect(10 + i * bw, h - 30 - (k / mx) * (h - 60), bw - 1, (k / mx) * (h - 60)); });
    const cx = 10 + ((chosen - lo) / (hi - lo || 1)) * (w - 20);
    c.strokeStyle = css("--ink"); c.setLineDash([4, 3]); c.beginPath(); c.moveTo(cx, 22); c.lineTo(cx, h - 26); c.stroke(); c.setLineDash([]);
    label(c, title + ` (dashed = average ${money(chosen, P)})`, 8, 10, css("--ink-2"));
    label(c, money(lo, P), 10, h - 12, css("--muted")); label(c, money(hi, P), w - 10, h - 12, css("--muted"), "right");
  }

  // ------------------------------------------------------------- XGBoost
  function drawXgb(canvas, P, m, out) {
    const run = out.explain.running, { c, w, h } = setup(canvas, 170), pad = 30;
    const toShow = run.map((s) => (P.task === "regression" ? [s[0]]
      : s.length === 1 ? [1 - 1 / (1 + Math.exp(-s[0])), 1 / (1 + Math.exp(-s[0]))]
      : (() => { const mx = Math.max(...s), e = s.map((v) => Math.exp(v - mx)), t = e.reduce((a, b) => a + b); return e.map((v) => v / t); })()));
    let lo = 0, hi = 1;
    if (P.task === "regression") { lo = Math.min(...toShow.map((s) => s[0])); hi = Math.max(...toShow.map((s) => s[0])); }
    const X = (i) => pad + (i / (toShow.length - 1 || 1)) * (w - pad - 10), Y = (v) => h - 24 - ((v - lo) / (hi - lo || 1)) * (h - 44);
    c.strokeStyle = css("--axis"); c.strokeRect(pad, 20, w - pad - 10, h - 44);
    toShow[0].forEach((_, k) => {
      c.strokeStyle = P.task === "regression" ? css("--model") : classColour(P, k); c.lineWidth = 2; c.beginPath();
      toShow.forEach((s, i) => (i ? c.lineTo(X(i), Y(s[k])) : c.moveTo(X(i), Y(s[k])))); c.stroke();
    });
    c.lineWidth = 1;
    label(c, P.task === "regression" ? "prediction after each round of trees" : "confidence after each round of trees", 8, 10, css("--ink-2"));
    label(c, "round 0", pad, h - 10, css("--muted")); label(c, `round ${toShow.length - 1}`, w - 10, h - 10, css("--muted"), "right");
  }

  // ------------------------------------------------------------- SVM
  function drawSvm(canvas, P, m, out) {
    const e = out.explain, top = e.top.slice(0, 6), duels = e.duels || [];
    const { c, w } = setup(canvas, 34 + 22 * top.length + (duels.length ? 26 + 20 * duels.length : 0));
    label(c, `Most similar of its ${e.nSV} support vectors (kernel similarity)`, 8, 10, css("--ink-2"));
    top.forEach((t, r) => {
      const y = 32 + r * 22, val = P.task === "regression" ? Math.abs(t.push) : t.sim;
      const mx = P.task === "regression" ? Math.abs(top[0].push) || 1 : 1, bw = (val / mx) * (w - 190);
      c.fillStyle = P.task === "regression" ? (t.push >= 0 ? "#2a78d6" : "#d6455d") : classColour(P, t.cls);
      c.fillRect(110, y - 8, bw, 16);
      label(c, `#${t.s}${P.task === "regression" ? "" : " " + P.classes[t.cls]}`, 102, y, css("--ink"), "right");
      label(c, P.task === "regression" ? (t.push >= 0 ? "+" : "−") + money(Math.abs(t.push), P) : t.sim.toFixed(3), 116 + bw, y, css("--ink"));
    });
    let y = 32 + top.length * 22 + 10;
    if (duels.length) {
      label(c, "One-against-one duels (each pair of answers votes):", 8, y, css("--ink-2"));
      duels.forEach((d) => { y += 20; label(c, `${P.classes[d.i]} vs ${P.classes[d.j]} → ${P.classes[d.winner]}  (margin ${d.dec.toFixed(2)})`, 14, y, classColour(P, d.winner)); });
    }
  }

  function inside(canvas, P, m, out, opts = {}) {
    if (m.type === "knn") return drawKnn(canvas, P, m, out, opts);
    if (m.type === "linear") return drawLinear(canvas, P, m, out);
    if (m.type === "tree") return drawPath(canvas, P, out.explain.path, `${leafSummary(P, out)} (${out.explain.leafN} training rows ended here)`);
    if (m.type === "forest") return drawForest(canvas, P, m, out);
    if (m.type === "xgb") return drawXgb(canvas, P, m, out);
    if (m.type === "svm") return drawSvm(canvas, P, m, out);
  }

  // A one-line explanation, in words, of the same thing.
  function text(P, m, out) {
    const e = out.explain, ans = P.task === "regression" ? money(out.value, P) : P.classes[out.cls];
    switch (m.type) {
      case "knn": {
        if (P.task === "regression") return `Found the ${m.k} most similar training rows (in all ${P.features.length} measurements at once) and averaged their answers${m.weights === "distance" ? ", closer ones counting more" : ""}: ${ans}.`;
        const tally = P.classes.map((n, k) => `${e.neighbours.filter((nb) => nb.y === k).length} ${n}`).join(", ");
        return `Found the ${m.k} most similar training rows, measured in all ${P.features.length} dimensions (the picture shows 2). They say: ${tally}${m.weights === "distance" ? " (closer ones count more)" : ""}. So: ${ans}.`;
      }
      case "linear": {
        const big = e.contrib.map((v, j) => ({ v, j })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v))[0];
        return `Multiplies each (scaled) measurement by a learned weight and adds them up. The biggest push came from "${short(P, big.j)}" (${big.v >= 0 ? "+" : ""}${P.unit === "$" ? money(big.v, P) : big.v.toFixed(2)}). Answer: ${ans}.`;
      }
      case "tree": return `Asked ${e.path.length} yes/no questions, each about one measurement, and landed in a leaf where ${e.leafN} training rows ended up. Answer: ${ans}.`;
      case "forest": return P.task === "regression"
        ? `${m.trees.length} trees, each grown on a random resample of the data, made their own guess; the answer is the average: ${ans}.`
        : `${m.trees.length} trees voted (${P.classes.map((n, k) => `${e.votes[k]} ${n}`).join(", ")}). The answer is the class with the highest average confidence: ${ans}.`;
      case "xgb": return `Started from a base value and added ${m.trees.length} small trees one after another, each fixing the mistakes of the ones before. Answer: ${ans}.`;
      case "svm": return P.task === "regression"
        ? `Compares the case with ${e.nSV} support vectors (key training rows) and adds their weighted similarities: ${ans}.`
        : `Compares the case with ${e.nSV} support vectors; every pair of answers holds a duel and the answer with most duel wins is chosen: ${ans}. An SVM gives no percentage, only the choice.`;
    }
    return ans;
  }

  window.Viz = { inside, text, fmt, money, classColour, setup, label, css };
})();
