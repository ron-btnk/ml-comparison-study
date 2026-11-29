/* "Inside the model": one picture per kind of model.

   Viz.inside(canvas, V, m, out, opts) draws how model `m` reached the answer
   `out` (from Engine.predict). V describes the practical:
       V.features            column names
       V.short(j)            a short label for column j
       V.classes             class names (classification) or null
       V.colour(c)           colour of class c
       V.value(v)            how to print a predicted number (e.g. as dollars)

     KNN                 two of the dimensions as a scatter of every training
                         point, the case, and lines to its k neighbours; below,
                         ALL dimensions at once (parallel coordinates): the case
                         and its neighbours, after scaling, as KNN measures them
     logistic / linear   how much each feature pushed the score up or down
     decision tree       the questions it asked, in order, and the leaf it reached
     random forest       how the trees voted, and the first tree's questions
     gradient boosting   the score after every round of small trees
     SVM                 which support vectors the case resembles, and the duels

   Viz.why(V, m, out) says the same in one sentence. */

(function () {
  "use strict";
  const { col, alpha, canvas, text, MONO } = U;
  let cacheKey = "", cache = null;
  U.onTheme(() => (cacheKey = ""));

  function unscale(m, j, v) { return m.pre.mean ? v * m.pre.scale[j] + m.pre.mean[j] : v; }

  // ------------------------------------------------------------ KNN
  function knn(cv, V, m, out, o) {
    const ax = o.ax ?? 0, ay = o.ay ?? 1, H = o.height || 300;
    const dimsAll = [...Array(m.d).keys()], rotate = (cv.clientWidth || 300) / dimsAll.length < 95, pcH = rotate ? 170 : 120;
    const { c, w, dpr } = canvas(cv, H + pcH + 10);
    const pad = { l: 54, r: 8, t: 8, b: 30 }, pw = w - pad.l - pad.r, ph = H - pad.t - pad.b;
    const X = m.X, d = m.d, n = m.n;
    // axis ranges from the training points (1st-99th percentile, so outliers do not squash everything)
    const range = (j) => {
      if (!m._rng) m._rng = {};
      if (!m._rng[j]) {
        const v = new Float64Array(n); for (let i = 0; i < n; i++) v[i] = unscale(m, j, X[i * d + j]);
        v.sort(); const lo = v[Math.floor(n * 0.005)], hi = v[Math.ceil(n * 0.995) - 1];
        m._rng[j] = [lo, hi === lo ? lo + 1 : hi];
      }
      return m._rng[j];
    };
    const [x0, x1] = range(ax), [y0, y1] = range(ay);
    const PX = (v) => pad.l + ((v - x0) / (x1 - x0)) * pw, PY = (v) => pad.t + ph - ((v - y0) / (y1 - y0)) * ph;
    const yIsValue = V.classes === null;
    let lo = Infinity, hi = -Infinity;
    if (yIsValue) for (let i = 0; i < n; i++) { lo = Math.min(lo, m.y[i]); hi = Math.max(hi, m.y[i]); }
    const pointColour = (y) => (yIsValue ? `hsl(${210 - 190 * ((y - lo) / (hi - lo || 1))}, 65%, 52%)` : V.colour(y));

    // the cloud of training points is drawn once into an off-screen canvas and re-used
    const key = [m.name, ax, ay, w, H, dpr, V.key].join("|");
    if (key !== cacheKey) {
      cache = document.createElement("canvas"); cache.width = w * dpr; cache.height = H * dpr;
      const k = cache.getContext("2d"); k.scale(dpr, dpr);
      k.fillStyle = col("neutral-bg"); k.fillRect(pad.l, pad.t, pw, ph);
      k.strokeStyle = col("hairline");
      for (let g = 0; g <= 4; g++) {
        const gx = pad.l + (pw * g) / 4, gy = pad.t + (ph * g) / 4;
        k.beginPath(); k.moveTo(gx, pad.t); k.lineTo(gx, pad.t + ph); k.moveTo(pad.l, gy); k.lineTo(pad.l + pw, gy); k.stroke();
      }
      k.globalAlpha = 0.5;
      const step = Math.max(1, Math.floor(n / 4000));
      for (let i = 0; i < n; i += step) {
        k.fillStyle = pointColour(m.y[i]);
        k.fillRect(PX(unscale(m, ax, X[i * d + ax])) - 1.2, PY(unscale(m, ay, X[i * d + ay])) - 1.2, 2.4, 2.4);
      }
      k.globalAlpha = 1;
      for (let g = 0; g <= 4; g++) {
        text(k, V.tick(ax, x0 + ((x1 - x0) * g) / 4), pad.l + (pw * g) / 4, pad.t + ph + 9, col("muted"), g === 0 ? "left" : g === 4 ? "right" : "center", MONO);
        text(k, V.tick(ay, y0 + ((y1 - y0) * g) / 4), pad.l - 4, pad.t + ph - (ph * g) / 4 + (g === 0 ? -5 : g === 4 ? 5 : 0), col("muted"), "right", MONO);
      }
      text(k, V.short(ax) + " →", pad.l + pw, pad.t + ph + 20, col("ink-2"), "right");
      k.save(); k.translate(8, pad.t + ph); k.rotate(-Math.PI / 2); text(k, V.short(ay) + " →", 0, 0, col("ink-2")); k.restore();
      cacheKey = key;
    }
    c.drawImage(cache, 0, 0, w, H);
    c.save(); c.beginPath(); c.rect(pad.l, pad.t, pw, ph); c.clip();
    const qx = PX(unscale(m, ax, out.x[ax])), qy = PY(unscale(m, ay, out.x[ay]));
    for (const nb of out.explain.neighbours) {
      const nx = PX(unscale(m, ax, X[nb.i * d + ax])), ny = PY(unscale(m, ay, X[nb.i * d + ay]));
      c.strokeStyle = alpha(col("ink"), 0.55); c.lineWidth = 0.8 + 2.5 * nb.weight;
      c.beginPath(); c.moveTo(qx, qy); c.lineTo(nx, ny); c.stroke();
      c.fillStyle = pointColour(nb.y); c.beginPath(); c.arc(nx, ny, 4.2, 0, 7); c.fill();
      c.lineWidth = 1.2; c.strokeStyle = col("ink"); c.stroke();
    }
    c.fillStyle = col("ink"); c.beginPath(); c.arc(qx, qy, 6, 0, 7); c.fill();
    c.strokeStyle = col("surface"); c.lineWidth = 2; c.stroke();
    c.restore();

    // ---- parallel coordinates: every dimension KNN measures, after scaling
    const top = H + 14, bot = top + (rotate ? pcH - 84 : pcH - 30), dims = dimsAll;
    const gx = (t) => pad.l + (dims.length === 1 ? pw / 2 : (pw * t) / (dims.length - 1));
    const gy = (v) => top + 4 + ((3 - Math.max(-3, Math.min(3, v))) / 6) * (bot - top - 8);
    c.fillStyle = col("neutral-bg"); c.fillRect(pad.l - 6, top, pw + 12, bot - top);
    c.strokeStyle = col("hairline"); c.beginPath(); c.moveTo(pad.l - 6, gy(0)); c.lineTo(pad.l + pw + 6, gy(0)); c.stroke();
    dims.forEach((j, t) => {
      c.strokeStyle = col("axis"); c.beginPath(); c.moveTo(gx(t), top + 2); c.lineTo(gx(t), bot - 2); c.stroke();
      c.save(); c.translate(gx(t), bot + 6); if (rotate) c.rotate(-Math.PI / 3.2);
      const lab = V.short(j);
      text(c, rotate ? (lab.length > 22 ? lab.slice(0, 21) + "…" : lab) : lab.length > 14 ? lab.slice(0, 13) + "…" : lab, 0, rotate ? 0 : 6, j === ax || j === ay ? col("ink") : col("muted"), rotate ? "right" : "center");
      c.restore();
    });
    const line = (getV, colour, width) => {
      c.strokeStyle = colour; c.lineWidth = width; c.beginPath();
      dims.forEach((j, t) => (t ? c.lineTo(gx(t), gy(getV(j))) : c.moveTo(gx(t), gy(getV(j))))); c.stroke();
    };
    for (const nb of out.explain.neighbours) line((j) => X[nb.i * d + j], alpha(pointColour(nb.y), 0.85), 1.2);
    line((j) => out.x[j], col("ink"), 2.4);
    text(c, "all dimensions, scaled (0 = training average)", pad.l - 6, top - 5, col("muted"));
  }

  // ------------------------------------------------------------ linear
  function linear(cv, V, m, out) {
    const e = out.explain;
    const items = e.contrib.map((v, j) => ({ j, v })).filter((t) => Math.abs(t.v) > 1e-9).sort((a, b) => Math.abs(b.v) - Math.abs(a.v)).slice(0, 11);
    const rowH = 21, { c, w, h } = canvas(cv, 30 + rowH * (items.length + 2));
    const total = e.contrib.reduce((a, b) => a + b, e.bias);
    const all = items.map((t) => t.v).concat([e.bias, total]);
    // labels in their own column on the left; bars grow left (down) or right (up) from a zero line
    const lw = Math.min(210, Math.round(w * 0.42)), mid = lw + Math.round((w - lw - 66) / 2) + 6, half = (w - lw - 66) / 2 - 6;
    const mx = Math.max(...all.map(Math.abs), 1e-9);
    c.strokeStyle = col("axis"); c.beginPath(); c.moveTo(mid, 4); c.lineTo(mid, h - 18); c.stroke();
    const rows = items.map((t) => ({ label: V.short(t.j), v: t.v, kind: "f" }))
      .concat([{ label: "starting value (bias)", v: e.bias, kind: "b" }, { label: V.classes ? "total score" : "total = prediction", v: total, kind: "t" }]);
    rows.forEach((t, r) => {
      const y = 14 + r * rowH + (t.kind === "t" ? 6 : 0), len = (t.v / mx) * half;
      if (t.kind === "t") { c.strokeStyle = col("hairline"); c.beginPath(); c.moveTo(8, y - 13); c.lineTo(w - 8, y - 13); c.stroke(); }
      c.fillStyle = t.kind === "b" ? col("baseline") : t.kind === "t" ? col("ink-2") : t.v >= 0 ? col("c-pos") : col("c-neg");
      c.fillRect(Math.min(mid, mid + len), y - 6, Math.max(1, Math.abs(len)), 12);
      text(c, t.label.length > 30 ? t.label.slice(0, 29) + "…" : t.label, lw, y, t.kind === "f" ? col("ink-2") : col("ink"), "right");
      const s = (t.v >= 0 ? "+" : "−") + V.value(Math.abs(t.v), true);
      text(c, s, t.v >= 0 ? mid + len + 4 : mid + 4, y, col("ink"), "left", MONO);
    });
    text(c, V.classes && V.classes.length === 2 ? `← pushes towards "${V.classes[0]}"   ·   pushes towards "${V.classes[1]}" →   (total > 0 means "${V.classes[1]}")` : V.classes ? "score for the chosen answer" : "← lowers the estimate   ·   raises it →", 8, h - 7, col("muted"));
  }

  // ------------------------------------------------------------ trees
  function path(cv, V, steps, leafText, max = 12) {
    const show = steps.slice(0, max), rowH = 22, extra = steps.length > max ? 1 : 0;
    const { c, w } = canvas(cv, 14 + rowH * (show.length + 1 + extra));
    show.forEach((s, i) => {
      const y = 12 + i * rowH, ind = Math.min(i, 8) * 4;
      c.fillStyle = alpha(s.yes ? col("c-pos") : col("c-neg"), 0.12);
      c.fillRect(4 + ind, y - 9, w - 8 - ind, 18);
      text(c, `${i + 1}`, 10 + ind, y, col("muted"), "left", MONO);
      text(c, `${V.short(s.f)} ≤ ${V.tick(s.f, s.t)} ?`, 28 + ind, y, col("ink"));
      text(c, `${V.tick(s.f, s.v)} → ${s.yes ? "yes" : "no"}`, w - 10, y, s.yes ? col("c-pos") : col("c-neg"), "right", MONO);
    });
    let y = 12 + show.length * rowH;
    if (extra) { text(c, `… ${steps.length - max} more questions`, 28, y, col("muted")); y += rowH; }
    c.fillStyle = col("neutral-bg"); c.fillRect(4, y - 10, w - 8, 20);
    text(c, "▶ " + leafText, 10, y, col("ink"));
  }
  function leaf(V, out) {
    return V.classes ? V.classes.map((nm, k) => `${nm} ${Math.round(out.proba[k] * 100)}%`).join(" · ") : `predicts ${V.value(out.value)}`;
  }
  function trees(cv, V, m, out) {
    if (!m.forest) return path(cv, V, out.explain.path, `leaf of ${out.explain.leafN} training rows: ${leaf(V, out)}`);
    const T = m.roots.length;
    if (!V.classes) return histogram(cv, V, out.explain.values, out.value, `${T} trees' guesses (line = average = the forest's answer)`);
    const k = V.classes.length, { c, w } = canvas(cv, 30 + 24 * k + 18);
    text(c, `How the ${T} trees voted (each tree's own top answer)`, 6, 9, col("ink-2"));
    V.classes.forEach((nm, j) => {
      const y = 32 + j * 24, bw = (out.explain.votes[j] / T) * (w - 190);
      c.fillStyle = V.colour(j); c.fillRect(110, y - 8, Math.max(1, bw), 16);
      text(c, nm, 102, y, col("ink"), "right");
      text(c, `${out.explain.votes[j]} trees`, 116 + bw, y, col("ink"), "left", MONO);
    });
    text(c, `average confidence: ${leaf(V, out)}`, 6, 32 + k * 24, col("muted"));
  }
  function histogram(cv, V, values, chosen, title) {
    const { c, w, h } = canvas(cv, 150), bins = 30, pad = 10;
    let lo = Infinity, hi = -Infinity;
    for (const v of values) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const cnt = new Array(bins).fill(0);
    for (const v of values) cnt[Math.min(bins - 1, Math.floor(((v - lo) / (hi - lo || 1)) * bins))]++;
    const mx = Math.max(...cnt), bw = (w - 2 * pad) / bins, base = h - 26;
    cnt.forEach((k, i) => { c.fillStyle = col("model"); c.fillRect(pad + i * bw, base - (k / mx) * (base - 24), bw - 1, (k / mx) * (base - 24)); });
    const cx = pad + ((chosen - lo) / (hi - lo || 1)) * (w - 2 * pad);
    c.strokeStyle = col("ink"); c.lineWidth = 2; c.beginPath(); c.moveTo(cx, 18); c.lineTo(cx, base); c.stroke();
    text(c, title, 6, 8, col("ink-2"));
    text(c, V.value(lo), pad, h - 10, col("muted"), "left", MONO); text(c, V.value(hi), w - pad, h - 10, col("muted"), "right", MONO);
    text(c, V.value(chosen), cx, h - 10, col("ink"), "center", MONO);
  }

  // ------------------------------------------------------------ XGBoost
  function xgb(cv, V, m, out) {
    const run = out.explain.running, { c, w, h } = canvas(cv, 170), pad = { l: 42, r: 10, t: 18, b: 22 };
    const conv = (s) => (!V.classes ? [s[0]] : s.length === 1 ? [1 - 1 / (1 + Math.exp(-s[0])), 1 / (1 + Math.exp(-s[0]))]
      : (() => { const mx = Math.max(...s), e = s.map((v) => Math.exp(v - mx)), t = e.reduce((a, b) => a + b); return e.map((v) => v / t); })());
    const series = run.map(conv);
    let lo = 0, hi = 1;
    if (!V.classes) { lo = Math.min(...series.map((s) => s[0])); hi = Math.max(...series.map((s) => s[0])); }
    const X = (i) => pad.l + (i / (series.length - 1 || 1)) * (w - pad.l - pad.r), Y = (v) => h - pad.b - ((v - lo) / (hi - lo || 1)) * (h - pad.t - pad.b);
    c.fillStyle = col("neutral-bg"); c.fillRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
    for (const g of [0, 0.5, 1]) {
      const v = lo + (hi - lo) * g;
      c.strokeStyle = col("hairline"); c.beginPath(); c.moveTo(pad.l, Y(v)); c.lineTo(w - pad.r, Y(v)); c.stroke();
      text(c, V.classes ? Math.round(v * 100) + "%" : V.value(v), pad.l - 4, Y(v), col("muted"), "right", MONO);
    }
    series[0].forEach((_, k) => {
      c.strokeStyle = V.classes ? V.colour(k) : col("model"); c.lineWidth = 2; c.beginPath();
      series.forEach((s, i) => (i ? c.lineTo(X(i), Y(s[k])) : c.moveTo(X(i), Y(s[k])))); c.stroke();
    });
    c.lineWidth = 1;
    text(c, V.classes ? "confidence after each round of trees" : "prediction after each round of trees", 6, 8, col("ink-2"));
    text(c, "start", pad.l, h - 8, col("muted")); text(c, `round ${series.length - 1}`, w - pad.r, h - 8, col("muted"), "right");
  }

  // ------------------------------------------------------------ SVM
  function svm(cv, V, m, out) {
    const e = out.explain, top = e.top.slice(0, 6), duels = e.duels || [];
    const { c, w } = canvas(cv, 30 + 22 * top.length + (duels.length ? 26 + 19 * duels.length : 0));
    text(c, `Most similar of its ${e.nSV} support vectors (kernel similarity, 1 = identical)`, 6, 9, col("ink-2"));
    top.forEach((t, r) => {
      const y = 30 + r * 22, val = V.classes ? t.sim : Math.abs(t.push);
      const mx = V.classes ? 1 : Math.abs(top[0].push) || 1, bw = (val / mx) * (w - 210);
      c.fillStyle = V.classes ? V.colour(t.cls) : t.push >= 0 ? col("c-pos") : col("c-neg");
      c.fillRect(120, y - 7, Math.max(1, bw), 14);
      text(c, `#${t.s}${V.classes ? " · " + V.classes[t.cls] : ""}`.slice(0, 22), 114, y, col("ink"), "right");
      text(c, V.classes ? t.sim.toFixed(3) : (t.push >= 0 ? "+" : "−") + V.value(Math.abs(t.push), true), 126 + bw, y, col("ink"), "left", MONO);
    });
    let y = 30 + top.length * 22 + 8;
    if (duels.length) {
      text(c, "One-against-one duels (each pair of answers votes):", 6, y, col("ink-2"));
      duels.forEach((dd) => { y += 19; text(c, `${V.classes[dd.i]} vs ${V.classes[dd.j]} → ${V.classes[dd.winner]}   (margin ${dd.dec.toFixed(2)})`, 14, y, V.colour(dd.winner), "left", MONO); });
    }
  }

  function inside(cv, V, m, out, o = {}) {
    Engine.ready(m);
    ({ knn, linear, trees, xgb, svm })[m.type](cv, V, m, out, o);
  }

  function why(V, m, out) {
    const e = out.explain, ans = V.classes ? V.classes[out.cls] : V.value(out.value);
    switch (m.type) {
      case "knn": {
        const n = e.neighbours.length, wt = m.weights === "distance" ? " Closer ones count more." : "";
        if (!V.classes) return `Found the ${n} most similar training rows, measuring distance over all ${m.d} inputs at once, and averaged their answers.${wt} Answer: ${ans}.`;
        const tally = V.classes.map((nm, k) => `${e.neighbours.filter((nb) => nb.y === k).length} ${nm}`).join(", ");
        return `Found the ${n} most similar training rows over all ${m.d} inputs (the scatter shows 2 of them, the lines below show all). They say: ${tally}.${wt} Answer: ${ans}.`;
      }
      case "linear": {
        const big = e.contrib.map((v, j) => ({ v, j })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v))[0];
        return `Multiplies each (scaled) input by a learned weight and adds them up. Biggest push: ${V.short(big.j)} (${big.v >= 0 ? "+" : "−"}${V.value(Math.abs(big.v), true)}). Answer: ${ans}.`;
      }
      case "trees": return m.forest
        ? (V.classes ? `${m.roots.length} trees, each grown on a different resample of the data, voted. Answer: ${ans}.` : `${m.roots.length} trees each made a guess; the forest answers with their average: ${ans}.`)
        : `Asked ${e.path.length} yes/no questions, each about one input, and landed in a leaf shared by ${e.leafN} training rows. Answer: ${ans}.`;
      case "xgb": return `Started from a base value and added ${m.roots.length} small trees, each one correcting the mistakes of those before it. Answer: ${ans}.`;
      case "svm": return V.classes
        ? `Compared the case with its ${e.nSV} support vectors (the training rows that define the boundary). ${e.duels.length > 1 ? "Each pair of answers held a duel; most duel wins decides" : "The sign of the margin decides"}. An SVM gives a decision, not a probability. Answer: ${ans}.`
        : `Adds up the case's similarity to ${e.nSV} support vectors, each with a learned weight. Answer: ${ans}.`;
    }
    return ans;
  }

  window.Viz = { inside, why };
})();
