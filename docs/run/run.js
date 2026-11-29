/* Live run page: starts one Web Worker per method (docs/run/worker.js), draws
   each method's monitor from the events it sends, computes the baselines on
   the same splits, and keeps the leaderboard and the log. */

(function () {
  "use strict";
  const S = window.LIVE_STUDY;
  const $ = (id) => document.getElementById(id);
  function el(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === "class") e.className = v; else if (k === "style") e.style.cssText = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v === true ? "" : v);
    }
    for (const c of kids.flat()) if (c != null && c !== false) e.append(c.nodeType ? c : String(c));
    return e;
  }
  if (!S) {
    $("console").replaceChildren(el("p", { style: "padding:14px" }, "No data yet. In PowerShell, in the project folder, run ", el("code", {}, "python run.py live"), " and reload."));
    return;
  }
  const T = ML();

  // ------------------------------------------------------------ reference text
  const METRIC = { accuracy: "acc", recall: "recall", f1: "F1", roc_auc: "ROC-AUC", precision: "precision" };
  const COLOR = { logistic_regression: "#4ea1ff", knn: "#f0b429", svm: "#b48cff", decision_tree: "#3ecf8e", random_forest: "#2dd4bf", gradient_boosting: "#ff7a59" };
  const SPEC = {
    logistic_regression: {
      tag: "linear · convex · Newton–Raphson",
      eq: "min_w,b  ½‖w‖² + C · Σᵢ log(1 + exp(−ỹᵢ (wᵀxᵢ + b)))      ỹ ∈ {−1, +1}\nstep:  θ ← θ − t · H⁻¹∇   (Cholesky solve, backtracking t)",
      text: "A linear decision function passed through the logistic sigmoid. The objective is convex, so Newton's method with exact Hessian converges in a handful of steps. C is the inverse regularisation strength: small C shrinks the weights towards zero.",
      fit: "Training log loss per Newton step (left) and the eight largest weights on standardised features (right; blue raises P(y=1), red lowers it).",
    },
    knn: {
      tag: "instance-based · lazy · brute force",
      eq: "ŷ(x) = Σ_{i∈N_k(x)} wᵢ yᵢ / Σ wᵢ      wᵢ = 1 (uniform) or 1/d(x,xᵢ) (distance)\nd = ‖x − xᵢ‖₁ (p=1)  or  ‖x − xᵢ‖₂ (p=2)",
      text: "Stores the standardised training set. A query is answered by the k nearest stored rows. Neighbour lists are computed once per fold and metric and shared by every k tried. The bias–variance trade-off is set almost entirely by k.",
      fit: "Cross-validated score for every configuration of this split against k. Circles: p=1, squares: p=2. Filled: distance weighting.",
    },
    svm: {
      tag: "kernel · max-margin · SMO (libsvm WSS-2)",
      eq: "min_α  ½ αᵀQα − 1ᵀα   s.t. 0 ≤ αᵢ ≤ C,  yᵀα = 0,   Q_ij = yᵢyⱼK(xᵢ,xⱼ)\nK = exp(−γ‖x−x'‖²)  or  xᵀx'        stop: max-violating-pair gap < 1e-3",
      text: "Solves the dual of the soft-margin SVM by sequential minimal optimisation: each step picks the most-violating pair (second-order working-set selection) and solves the 2-variable sub-problem analytically. γ='scale' = 1/(d·Var(X)).",
      fit: "KKT optimality gap (log scale) during the final solve; the dashed line is the 1e-3 tolerance.",
    },
    decision_tree: {
      tag: "CART · Gini · cost-complexity pruning",
      eq: "split* = argmax_{j,t}  G(S) − (|L|/|S|)·G(L) − (|R|/|S|)·G(R)      G = 1 − Σ_c p_c²\nprune:  g(t) = (R(t) − R(T_t)) / (|leaves(T_t)| − 1) ≤ ccp_alpha",
      text: "Greedy recursive partitioning. Each column is pre-sorted once, so a node's split search is a single sweep. After growing, weakest-link pruning removes subtrees whose impurity reduction per extra leaf is below ccp_alpha.",
      fit: "The fitted tree (top 3 levels): internal nodes show the split, leaves the fraction of class 1 and the row count.",
    },
    random_forest: {
      tag: "ensemble · bagging · random subspace",
      eq: "p̂(x) = (1/B) Σ_b p̂_b(x)      tree b: bootstrap sample, m features per split\nm = ⌊√d⌋ (sqrt) or ⌊f·d⌋",
      text: "Many decorrelated CART trees, each trained on a bootstrap resample and restricted to a random subset of features at each split. Averaging lowers variance without raising bias much. Rows left out of a bootstrap give an out-of-bag estimate for free.",
      fit: "Out-of-bag accuracy of the forest as trees are added (each row judged only by trees that never saw it).",
    },
    gradient_boosting: {
      tag: "ensemble · boosting · second-order (XGBoost)",
      eq: "F_m = F_{m−1} + η·f_m,   gᵢ = pᵢ − yᵢ,  hᵢ = pᵢ(1 − pᵢ)\ngain = G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ),   leaf w* = −G/(H+λ)   (λ = 1, 64-bin histograms)",
      text: "Additive model of shallow trees fitted stage-wise to the gradient and curvature of the log loss, as XGBoost does. η (learning rate), depth, row subsampling and column subsampling are tuned.",
      fit: "Training log loss per boosting round. A smaller η gives a flatter, slower curve.",
    },
  };
  const ORDER = Object.keys(S.methods);
  const fmt = (v, d = 3) => (Number.isFinite(v) ? v.toFixed(d) : "–");
  const stats = (a) => { const v = a.filter(Number.isFinite); if (!v.length) return [NaN, NaN, 0]; const m = v.reduce((s, x) => s + x, 0) / v.length; return [m, v.length > 1 ? Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1)) : 0, v.length]; };
  const pp = (p) => Object.entries(p || {}).map(([k, v]) => `${k}=${typeof v === "number" ? +v.toPrecision(3) : v}`).join(" ");
  const clock = (s) => (Number.isFinite(s) ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}` : "–");

  // ------------------------------------------------------------ spec + controls
  const P0 = S.protocol;
  const specRows = [["source", `live_study.js · ${S.generated}`], ["methods", ORDER.length], ["outer split", `stratified hold-out, test = ${P0.test_size}`],
    ["inner cv", "stratified k-fold, train part only"], ["search", "randomized, without replacement"], ["preprocess", "median impute · z-score (LR, KNN, SVM)"],
    ["svm max_iter", P0.svm_max_iter], ["baselines", "majority class · uniform random"]];
  $("spec").append(...specRows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, String(v))]));
  const protocols = [{ key: "quick", name: "quick", p: { ...P0, ...S.quick } }, { key: "full", name: "full study", p: P0 }];
  let protocol = protocols[0];
  const protoBtns = protocols.map((pr) => el("button", { type: "button", "aria-pressed": pr === protocol, onclick: () => { protocol = pr; protoBtns.forEach((b, i) => b.setAttribute("aria-pressed", protocols[i] === pr)); ORDER.forEach((n) => drawSeeds(mons[n])); } },
    pr.name, el("small", {}, `seeds ${pr.p.seeds.length} · n_iter ${pr.p.n_candidates} · cv ${pr.p.cv_folds}`)));
  $("protocols").append(...protoBtns);
  const chosen = new Set(S.datasets.filter((d) => d.n < 2000).map((d) => d.name));
  for (const ds of S.datasets) {
    const b = el("button", { class: "chip", type: "button", "aria-pressed": chosen.has(ds.name), title: `${ds.n} rows, ${ds.d} features · tuned on ${ds.tune_on} · reports ${ds.metrics.join(", ")}`,
      onclick: () => { chosen.has(ds.name) ? chosen.delete(ds.name) : chosen.add(ds.name); b.setAttribute("aria-pressed", chosen.has(ds.name)); drawBoard(); ORDER.forEach((n) => drawSeeds(mons[n])); } },
      ds.name, el("small", {}, `${ds.n}×${ds.d}`));
    $("datasets").append(b);
  }
  $("t-threads").textContent = navigator.hardwareConcurrency || "?";

  const DATA = Object.fromEntries(S.datasets.map((ds) => [ds.name, { ...ds, X: Float64Array.from(ds.X, (v) => (v === null ? NaN : v)), y: Int8Array.from(ds.y) }]));
  const ML_SCALE = Object.fromEntries(ORDER.map((n) => [n, T.METHODS[n].scale]));

  // ------------------------------------------------------------ monitors
  const mons = {};
  const lanes = {};
  for (const name of ORDER) {
    const bar = el("i"), pc = el("span", { class: "pc" }, "–");
    $("lanes").append(el("div", { class: "lane", style: `--m:${COLOR[name]}` }, el("span", {}, name), el("span", { class: "track" }, bar), pc));
    lanes[name] = { bar, pc };
  }

  function makeMonitor(name) {
    const sp = SPEC[name];
    const m = { name, title: S.methods[name].title, status: "idle", results: {}, cur: null, inside: { curve: [] }, done: 0, total: 0, t0: 0, t1: 0, lastTest: null };
    m.state = el("span", { class: "state" }, "idle");
    m.stats = el("div", { class: "stats" });
    m.prog = el("i");
    m.task = el("div", { class: "task" }, "idle");
    m.cv = el("canvas", { height: 132 }); m.cvHead = el("span"); m.ctab = el("div", { class: "ctab" });
    m.fit = el("canvas", { height: 150 }); m.fitKeys = el("div", { class: "keys" }); m.fitHead = el("span");
    m.cm = el("div", { class: "cm" }); m.roc = el("canvas", { height: 150 }); m.testKeys = el("div", { class: "metrics" }); m.strip = el("div", { class: "strip" }); m.testHead = el("span");
    m.seeds = el("table", { class: "seeds" });
    m.root = el("section", { class: "mon", id: "mon-" + name, style: `--m:${COLOR[name]}` },
      el("header", {}, el("h3", {}, m.title, el("span", { class: "tag" }, sp.tag)), m.state, m.stats),
      el("div", { class: "prog" }, m.prog),
      m.task,
      el("details", { class: "objective" }, el("summary", {}, "objective", el("b", {}, sp.eq.split("\n")[0].slice(0, 72) + (sp.eq.split("\n")[0].length > 72 ? " …" : ""))),
        el("div", { class: "eq" }, sp.eq), el("p", {}, sp.text)),
      el("div", { class: "panes" },
        el("div", { class: "pane" }, el("h4", {}, "hyperparameter search", m.cvHead), m.cv, m.ctab),
        el("div", { class: "pane" }, el("h4", {}, "final fit · internals", m.fitHead), m.fit, m.fitKeys, el("p", { class: "cap" }, sp.fit + (name === "decision_tree" ? " Leaf labels: P(y=1); … = subtree continues below." : ""))),
        el("div", { class: "pane" }, el("h4", {}, "held-out test", m.testHead),
          el("div", { class: "testgrid" }, el("div", {}, m.cm, m.testKeys), m.roc), m.strip),
        el("div", { class: "pane" }, el("h4", {}, "results by seed", el("span", {}, "primary metric")), el("div", { class: "hscroll" }, m.seeds))));
    $("monitors").append(m.root);
    drawStats(m); drawCv(m); drawFit(m); drawTest(m); drawSeeds(m);
    return m;
  }
  function setState(m, s) { m.status = s; m.state.textContent = s; m.state.className = "state " + s; }
  function drawStats(m) {
    const span = ((m.t1 || performance.now()) - m.t0) / 1000, rate = m.done && m.t0 ? m.done / span : NaN;
    const eta = rate > 0 ? (m.total - m.done) / rate : NaN;
    m.stats.replaceChildren(
      el("span", {}, "fits ", el("b", {}, `${m.done}/${m.total || "–"}`)),
      el("span", {}, "rate ", el("b", {}, Number.isFinite(rate) ? `${rate.toFixed(rate < 10 ? 1 : 0)}/s` : "–")),
      el("span", {}, "elapsed ", el("b", {}, m.t0 ? clock(span) : "–")),
      el("span", {}, "eta ", el("b", {}, m.status === "running" ? clock(eta) : "–")),
      el("span", {}, "z-scored ", el("b", {}, ML_SCALE[m.name] ? "yes" : "no")));
    const pct = m.total ? (100 * m.done / m.total).toFixed(1) + "%" : "0";
    m.prog.style.width = pct;
    lanes[m.name].bar.style.width = pct; lanes[m.name].pc.textContent = m.total ? `${Math.round(100 * m.done / m.total)}%` : "–";
  }

  // ------------------------------------------------------------ canvas helpers
  const C = { grid: "#232a33", axis: "#4b5461", text: "#7b8594", ink: "#d5dbe3", ok: "#3ecf8e", bad: "#ff5d6c" };
  function surface(cv) {
    const dpr = window.devicePixelRatio || 1, w = cv.clientWidth || 300, h = +cv.getAttribute("height");
    if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.height = h + "px"; }
    const c = cv.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h);
    c.font = "10.5px 'Cascadia Mono', Consolas, monospace"; c.textBaseline = "middle"; c.lineWidth = 1;
    return { c, w, h };
  }
  function frame(c, x0, y0, x1, y1, lo, hi, d = 2, ticks = 4) {
    c.strokeStyle = C.grid; c.fillStyle = C.text; c.textAlign = "right";
    for (let k = 0; k <= ticks; k++) {
      const v = lo + (hi - lo) * k / ticks, y = y1 - (y1 - y0) * k / ticks;
      c.beginPath(); c.moveTo(x0, Math.round(y) + 0.5); c.lineTo(x1, Math.round(y) + 0.5); c.stroke();
      c.fillText(v.toFixed(d), x0 - 5, y);
    }
  }
  const empty = (cv, text) => { const { c, w, h } = surface(cv); c.fillStyle = C.axis; c.textAlign = "center"; c.fillText(text, w / 2, h / 2); };

  // ---- search: per-candidate fold scores
  function drawCv(m) {
    const cur = m.cur;
    if (!cur) { empty(m.cv, "— awaiting split —"); m.ctab.replaceChildren(); m.cvHead.textContent = ""; return; }
    const ds = DATA[cur.dataset], { c, w, h } = surface(m.cv), col = COLOR[m.name];
    m.cvHead.textContent = `${cur.dataset} · seed ${cur.seed} · ${METRIC[ds.tune_on]}`;
    const vals = cur.scores.flat().filter(Number.isFinite);
    let lo = vals.length ? Math.min(...vals) : 0.5, hi = vals.length ? Math.max(...vals) : 1;
    if (hi - lo < 0.04) { const mid = (hi + lo) / 2; lo = mid - 0.02; hi = mid + 0.02; }
    const pad = (hi - lo) * 0.08; lo = Math.max(0, lo - pad); hi = Math.min(1, hi + pad);
    const x0 = 40, x1 = w - 4, y0 = 6, y1 = h - 16, n = cur.cands.length, bw = (x1 - x0) / n;
    frame(c, x0, y0, x1, y1, lo, hi, 3);
    const X = (i) => x0 + bw * (i + 0.5), Y = (v) => y1 - (y1 - y0) * (v - lo) / (hi - lo || 1);
    if (cur.fitting != null) { c.fillStyle = "rgba(255,255,255,0.05)"; c.fillRect(x0 + bw * cur.fitting, y0, bw, y1 - y0); }
    c.textAlign = "center"; c.fillStyle = C.text;
    for (let i = 0; i < n; i++) if (n <= 24 || i % 2 === 0) c.fillText(i + 1, X(i), h - 6);
    cur.scores.forEach((s, i) => {
      const [mean, sd] = stats(s);
      c.fillStyle = col; c.globalAlpha = 0.4;
      s.forEach((v) => { if (Number.isFinite(v)) c.fillRect(X(i) - 1.5, Y(v) - 1.5, 3, 3); });
      c.globalAlpha = 1;
      if (Number.isFinite(mean)) {
        if (sd > 0) { c.strokeStyle = col; c.beginPath(); c.moveTo(X(i), Y(Math.max(lo, mean - sd))); c.lineTo(X(i), Y(Math.min(hi, mean + sd))); c.stroke(); }
        c.beginPath(); c.arc(X(i), Y(mean), 3.2, 0, 7); c.fill();
      }
    });
    if (cur.best != null && Number.isFinite(cur.bestCv)) { c.strokeStyle = C.ink; c.lineWidth = 1.5; c.beginPath(); c.arc(X(cur.best), Y(cur.bestCv), 6.5, 0, 7); c.stroke(); }
    drawCtab(m);
  }
  function drawCtab(m) {
    const cur = m.cur, k = protocol.p.cv_folds, means = cur.scores.map((s) => stats(s));
    const order = cur.cands.map((_, i) => i).filter((i) => Number.isFinite(means[i][0])).sort((a, b) => means[b][0] - means[a][0]);
    const rank = new Map(order.map((i, r) => [i, r + 1]));
    m.ctab.replaceChildren(el("table", {},
      el("tr", {}, el("th", {}, "#"), el("th", { style: "text-align:left" }, "configuration"), ...Array.from({ length: k }, (_, f) => el("th", {}, `f${f + 1}`)), el("th", {}, "mean"), el("th", {}, "sd"), el("th", {}, "rank"), el("th", {}, "ms")),
      ...cur.cands.map((p, i) => el("tr", { class: (i === cur.fitting ? "now " : "") + (i === cur.best ? "best" : "") },
        el("td", {}, i + 1), el("td", { class: "p", title: pp(p) }, pp(p)),
        ...Array.from({ length: k }, (_, f) => el("td", { class: Number.isFinite(cur.scores[i][f]) ? "" : "na" }, fmt(cur.scores[i][f]))),
        el("td", {}, fmt(means[i][0])), el("td", {}, fmt(means[i][1])), el("td", {}, rank.get(i) || "–"), el("td", {}, cur.ms[i] ? Math.round(cur.ms[i]) : "–")))));
  }

  // ---- final fit internals
  function drawFit(m) {
    const I = m.inside;
    m.fitHead.textContent = I.dataset ? `${I.dataset} · seed ${I.seed}` : "";
    if (m.name === "knn") return drawKnn(m);
    if (m.name === "decision_tree") return I.tree ? drawTree(m, I.tree) : empty(m.fit, "— tree appears at refit —");
    if (!I.curve.length) return empty(m.fit, "— waiting for refit —");
    const { c, w, h } = surface(m.fit), col = COLOR[m.name], pts = I.curve, logY = m.name === "svm";
    const ys = pts.map((p) => (logY ? Math.log10(Math.max(p.y, 1e-5)) : p.y));
    let lo = Math.min(...ys), hi = Math.max(...ys); if (logY) lo = Math.min(lo, -3.2); if (hi - lo < 1e-6) { lo -= 0.01; hi += 0.01; }
    const right = m.name === "logistic_regression" ? w * 0.5 : w - 4, x0 = 44, y0 = 6, y1 = h - 16;
    const xmin = pts[0].x, xmax = pts[pts.length - 1].x;
    frame(c, x0, y0, right, y1, lo, hi, logY ? 1 : 3);
    const X = (x) => x0 + (right - x0) * (x - xmin) / (xmax - xmin || 1), Y = (v) => y1 - (y1 - y0) * (v - lo) / (hi - lo);
    c.fillStyle = C.text; c.textAlign = "center";
    c.fillText(`${{ logistic_regression: "newton step", svm: "smo iteration", random_forest: "trees", gradient_boosting: "round" }[m.name]} ${xmin}…${xmax}`, (x0 + right) / 2, h - 5);
    if (logY) { c.strokeStyle = C.ok; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(x0, Y(-3)); c.lineTo(right, Y(-3)); c.stroke(); c.setLineDash([]); }
    c.strokeStyle = col; c.lineWidth = 1.6; c.beginPath();
    pts.forEach((p, i) => (i ? c.lineTo(X(p.x), Y(ys[i])) : c.moveTo(X(p.x), Y(ys[i])))); c.stroke();
    c.fillStyle = col; c.beginPath(); c.arc(X(pts[pts.length - 1].x), Y(ys[ys.length - 1]), 2.5, 0, 7); c.fill();
    if (m.name === "logistic_regression" && I.weights) {
      const names = DATA[I.dataset].features, W = I.weights.w;
      const top = W.map((v, j) => [v, j]).sort((a, b) => Math.abs(b[0]) - Math.abs(a[0])).slice(0, 8);
      const mx = Math.abs(top[0][0]) || 1, mid = w * 0.75, row = (h - 10) / 8;
      top.forEach(([v, j], k) => {
        const y = 6 + row * k + row / 2, len = (w - 40 - mid) * Math.abs(v) / mx;
        c.textAlign = "right"; c.fillStyle = C.text; c.fillText(names[j].length > 15 ? names[j].slice(0, 14) + "…" : names[j], mid - 5, y);
        c.fillStyle = v > 0 ? "#4ea1ff" : C.bad; c.fillRect(mid, y - 4, len, 8);
        c.textAlign = "left"; c.fillStyle = C.ink; c.fillText(v.toFixed(2), mid + len + 3, y);
      });
    }
  }
  function drawKnn(m) {
    const cur = m.cur;
    if (!cur) return empty(m.fit, "— fills during search —");
    m.fitHead.textContent = `${cur.dataset} · seed ${cur.seed}`;
    const pts = cur.cands.map((p, i) => ({ p, v: stats(cur.scores[i])[0] })).filter((o) => Number.isFinite(o.v));
    if (!pts.length) return empty(m.fit, "— fills during search —");
    const { c, w, h } = surface(m.fit), ks = [1, 3, 5, 7, 9, 11, 15, 21, 31], col = COLOR.knn;
    let lo = Math.min(...pts.map((o) => o.v)), hi = Math.max(...pts.map((o) => o.v)); if (hi - lo < 0.02) { lo -= 0.01; hi += 0.01; }
    const x0 = 44, x1 = w - 4, y0 = 6, y1 = h - 26;
    frame(c, x0, y0, x1, y1, lo, hi, 3);
    const X = (k) => x0 + (x1 - x0) * (ks.indexOf(k) + 0.5) / ks.length, Y = (v) => y1 - (y1 - y0) * (v - lo) / (hi - lo);
    c.fillStyle = C.text; c.textAlign = "center";
    ks.forEach((k) => c.fillText(k, X(k), y1 + 10)); c.fillText("k (n_neighbors)", (x0 + x1) / 2, h - 5);
    for (const o of pts) {
      const x = X(o.p.n_neighbors) + (o.p.p === 1 ? -4 : 4), y = Y(o.v);
      c.strokeStyle = col; c.fillStyle = col; c.lineWidth = 1.3;
      c.beginPath(); if (o.p.p === 1) c.arc(x, y, 3.5, 0, 7); else c.rect(x - 3.5, y - 3.5, 7, 7);
      if (o.p.weights === "distance") c.fill(); c.stroke();
    }
    if (cur.best != null) { const b = cur.cands[cur.best], x = X(b.n_neighbors) + (b.p === 1 ? -4 : 4); c.strokeStyle = C.ink; c.beginPath(); c.arc(x, Y(cur.bestCv), 7, 0, 7); c.stroke(); }
  }
  function drawTree(m, T0) {
    const { c, w, h } = surface(m.fit), names = DATA[m.inside.dataset].features, col = COLOR.decision_tree, levels = [];
    (function walk(nd, d, lo, hi) { (levels[d] = levels[d] || []).push({ nd, x: (lo + hi) / 2, span: hi - lo }); if (nd.l) { walk(nd.l, d + 1, lo, (lo + hi) / 2); walk(nd.r, d + 1, (lo + hi) / 2, hi); } })(T0.top, 0, 0, w);
    const rowH = (h - 12) / levels.length, pos = new Map();
    levels.forEach((lv, d) => lv.forEach((o) => pos.set(o.nd, { x: o.x, y: 10 + d * rowH, span: o.span })));
    c.strokeStyle = C.axis;
    for (const [nd, p] of pos) for (const ch of [nd.l, nd.r]) if (ch) { const q = pos.get(ch); c.beginPath(); c.moveTo(p.x, p.y + 7); c.lineTo(q.x, q.y - 7); c.stroke(); }
    c.textAlign = "center";
    for (const [nd, p] of pos) {
      const leaf = !nd.l, lab = leaf ? `${nd.p.toFixed(2)}${nd.more ? "…" : ""}` : `${names[nd.feat].slice(0, 11)}≤${+nd.thr.toPrecision(3)}`;
      const tw = Math.min(c.measureText(lab).width + 8, p.span - 4);
      c.fillStyle = leaf ? `rgba(62,207,142,${(0.12 + 0.6 * nd.p).toFixed(2)})` : "#171c23"; c.fillRect(p.x - tw / 2, p.y - 7, tw, 14);
      c.strokeStyle = leaf ? col : C.axis; c.strokeRect(p.x - tw / 2 + 0.5, p.y - 6.5, tw - 1, 13);
      c.fillStyle = C.ink; c.save(); c.beginPath(); c.rect(p.x - tw / 2, p.y - 7, tw, 14); c.clip(); c.fillText(lab, p.x, p.y); c.restore();
    }
  }

  // ---- held-out test: confusion matrix, ROC curve
  function drawTest(m) {
    const r = m.lastTest;
    if (!r) { m.cm.replaceChildren(); m.testKeys.replaceChildren(); m.strip.replaceChildren(); m.testHead.textContent = ""; empty(m.roc, "— after refit —"); return; }
    m.testHead.textContent = `${r.dataset} · seed ${r.seed} · n=${r.y.length}`;
    let tp = 0, fp = 0, fn = 0, tn = 0;
    r.pred.forEach((p, i) => { if (p) r.y[i] ? tp++ : fp++; else r.y[i] ? fn++ : tn++; });
    const n = r.y.length, cell = (v, ok, lab) => el("div", { class: "c", style: `background:${ok ? "rgba(62,207,142," : "rgba(255,93,108,"}${(0.08 + 0.6 * v / n).toFixed(2)})` }, v, el("small", {}, lab));
    m.cm.replaceChildren(el("div", { class: "h" }), el("div", { class: "h" }, "ŷ=0"), el("div", { class: "h" }, "ŷ=1"),
      el("div", { class: "h" }, "y=0"), cell(tn, true, "TN"), cell(fp, false, "FP"),
      el("div", { class: "h" }, "y=1"), cell(fn, false, "FN"), cell(tp, true, "TP"));
    const y = Int8Array.from(r.y), pr = Int8Array.from(r.pred);
    m.testKeys.replaceChildren(...["accuracy", "precision", "recall", "f1", "roc_auc"].flatMap((k) => [el("span", {}, METRIC[k]), el("b", {}, fmt(T.metric(k, y, pr, r.score)))]));
    m.strip.replaceChildren(...r.right.map((ok) => el("i", { class: ok ? "ok" : "no" })));
    const { c, w, h } = surface(m.roc), col = COLOR[m.name];
    const o = r.score.map((s, i) => [s, r.y[i]]).sort((a, b) => b[0] - a[0]), P = r.y.reduce((s, v) => s + v, 0), N = n - P;
    const s0 = Math.min(w - 30, h - 18), x0 = 26, y1 = h - 14, X = (f) => x0 + s0 * f, Y = (t) => y1 - s0 * t;
    c.strokeStyle = C.grid; c.strokeRect(x0 + 0.5, y1 - s0 + 0.5, s0, s0);
    c.setLineDash([3, 3]); c.beginPath(); c.moveTo(X(0), Y(0)); c.lineTo(X(1), Y(1)); c.stroke(); c.setLineDash([]);
    c.strokeStyle = col; c.lineWidth = 1.6; c.beginPath(); c.moveTo(X(0), Y(0));
    let t = 0, f = 0;
    for (let i = 0; i < o.length;) { let j = i; while (j < o.length && o[j][0] === o[i][0]) { if (o[j][1]) t++; else f++; j++; } c.lineTo(X(f / N), Y(t / P)); i = j; }
    c.stroke();
    c.fillStyle = C.text; c.textAlign = "center"; c.fillText("FPR", x0 + s0 / 2, h - 4);
    c.save(); c.translate(9, y1 - s0 / 2); c.rotate(-Math.PI / 2); c.fillText("TPR", 0, 0); c.restore();
    c.textAlign = "left"; c.fillStyle = C.ink; c.fillText(`AUC ${fmt(T.metric("roc_auc", y, pr, r.score))}`, x0 + s0 * 0.4, y1 - 10);
  }

  // ---- per-seed matrix
  function drawSeeds(m) {
    const seeds = protocol.p.seeds, sets = S.datasets.filter((d) => chosen.has(d.name) || m.results[d.name]);
    m.seeds.replaceChildren(el("tr", {}, el("th", {}, "dataset"), ...seeds.map((s) => el("th", {}, `s${s}`)), el("th", {}, "mean ± sd"), el("th", {}, "python")),
      ...sets.map((ds) => {
        const res = m.results[ds.name] || [], by = Object.fromEntries(res.map((r) => [r.seed, r.metrics[ds.primary]]));
        const [mean, sd, k] = stats(res.map((r) => r.metrics[ds.primary]));
        const py = ds.python && ds.python.models[m.name] && ds.python.models[m.name][ds.primary];
        const live = m.cur && m.cur.dataset === ds.name && m.status === "running";
        return el("tr", {}, el("td", {}, ds.name, el("span", { class: "dim" }, ` ${METRIC[ds.primary]}`)),
          ...seeds.map((s) => el("td", { class: by[s] === undefined ? "live" : "" }, by[s] !== undefined ? fmt(by[s]) : live && m.cur.seed === s ? "···" : "·")),
          el("td", { class: "mean" }, k ? `${fmt(mean)} ± ${fmt(sd)}` : "–"),
          el("td", { class: "py" }, py ? `${fmt(py[0])} ± ${fmt(py[1])}` : "–"));
      }));
  }

  // ------------------------------------------------------------ baselines (main thread)
  const baselines = {};
  const hash = (s) => { let x = 2166136261; for (const ch of s) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return x >>> 0; };
  const splitSeed = (ds, seed) => (hash(ds) ^ Math.imul(seed + 1, 2654435761)) >>> 0;   // identical to worker.js
  function runBaselines(ds, seeds) {
    const D = DATA[ds], all = Array.from({ length: D.n }, (_, i) => i), out = { majority: [], random: [] };
    for (const seed of seeds) {
      const sp = T.stratifiedSplit(D.y, all, protocol.p.test_size, T.rng(splitSeed(ds, seed)));
      const yte = Int8Array.from(sp.test, (i) => D.y[i]);
      const maj = sp.train.reduce((s, i) => s + D.y[i], 0) * 2 > sp.train.length ? 1 : 0, rnd = T.rng(seed * 1000 + 17);
      const sc = Float64Array.from(yte, () => rnd());
      const preds = { majority: [new Int8Array(yte.length).fill(maj), new Float64Array(yte.length).fill(maj)], random: [Int8Array.from(sc, (v) => (v < 0.5 ? 1 : 0)), sc] };
      for (const b of ["majority", "random"]) {
        const metrics = {};
        for (const k of new Set([...D.metrics, "accuracy"])) metrics[k] = T.metric(k, yte, preds[b][0], preds[b][1]);
        out[b].push({ seed, metrics });
      }
    }
    baselines[ds] = out;
  }

  // ------------------------------------------------------------ leaderboard
  function drawBoard() {
    const cols = [...ORDER, "majority", "random"];
    const sets = S.datasets.filter((d) => chosen.has(d.name) || ORDER.some((n) => mons[n] && mons[n].results[d.name]));
    const ranks = Object.fromEntries(ORDER.map((n) => [n, []])), verdicts = [];
    const head = el("tr", {}, el("th", {}, "dataset"), el("th", {}, "metric"),
      ...cols.map((n) => ORDER.includes(n) ? el("th", { style: `--m:${COLOR[n]}` }, el("span", { class: "sw" }), S.methods[n].title) : el("th", { class: "base" }, n)));
    const rows = sets.map((ds) => {
      const cell = {};
      for (const n of ORDER) cell[n] = stats(((mons[n] && mons[n].results[ds.name]) || []).map((r) => r.metrics[ds.primary]));
      for (const b of ["majority", "random"]) cell[b] = stats(((baselines[ds.name] || {})[b] || []).map((r) => r.metrics[ds.primary]));
      const baseBest = Math.max(Number.isFinite(cell.majority[0]) ? cell.majority[0] : -Infinity, Number.isFinite(cell.random[0]) ? cell.random[0] : -Infinity);
      const done = ORDER.filter((n) => cell[n][2]);
      const vs = done.map((n) => cell[n][0]), lo = Math.min(...vs), hi = Math.max(...vs);
      const best = done.length ? done.reduce((a, b) => (cell[b][0] > cell[a][0] ? b : a)) : null;
      if (done.length === ORDER.length) {
        [...done].sort((a, b) => cell[b][0] - cell[a][0]).forEach((n, i) => ranks[n].push(i + 1));
        const res = mons[best].results[ds.name], bl = baselines[ds.name];
        const wins = res.filter((r) => { const mj = bl.majority.find((x) => x.seed === r.seed), rd = bl.random.find((x) => x.seed === r.seed); return r.metrics[ds.primary] > Math.max(mj ? mj.metrics[ds.primary] : -1, rd ? rd.metrics[ds.primary] : -1); }).length;
        verdicts.push(el("li", {}, el("code", {}, ds.name), ` · best ${S.methods[best].title} · ${METRIC[ds.primary]} ${fmt(cell[best][0])} · Δ ${(cell[best][0] - baseBest >= 0 ? "+" : "") + fmt(cell[best][0] - baseBest)} over the better baseline · beat both baselines on ${wins}/${res.length} seeds`));
      }
      return el("tr", {}, el("td", {}, ds.name), el("td", { class: "dim" }, METRIC[ds.primary]),
        ...cols.map((n) => {
          const [m, sd, k] = cell[n], base = !ORDER.includes(n);
          if (!k) return el("td", { class: "cell" + (base ? " base" : "") }, mons[n] && mons[n].cur && mons[n].cur.dataset === ds.name && mons[n].status === "running" ? "···" : "–");
          const heat = base || !(hi > lo) ? "" : `background:rgba(78,161,255,${(0.04 + 0.28 * (m - lo) / (hi - lo)).toFixed(2)})`;
          const d = m - baseBest;
          return el("td", { class: "cell" + (base ? " base" : "") + (n === best ? " first" : ""), style: heat, title: `${k} seed(s)` },
            `${fmt(m)} ±${fmt(sd, 3)}`, base || !Number.isFinite(d) ? null : el("small", { class: d >= 0 ? "pos" : "neg" }, `Δ ${d >= 0 ? "+" : ""}${fmt(d)}`));
        }));
    });
    const rank = el("tr", { class: "rank" }, el("td", {}, "mean rank"), el("td", { class: "dim" }, "1 = best"),
      ...cols.map((n) => el("td", {}, ranks[n] && ranks[n].length ? (ranks[n].reduce((s, v) => s + v, 0) / ranks[n].length).toFixed(2) : "")));
    $("board").replaceChildren(head, ...rows, rank);
    $("verdicts").replaceChildren(...(verdicts.length ? [el("ul", {}, ...verdicts),
      el("p", { class: "dim" }, "Significance tests of these differences (Friedman / Nemenyi across methods, paired tests against the baselines) are run by the Python pipeline; see the Results page.")] : []));
  }

  // ------------------------------------------------------------ log
  let t0 = 0;
  function log(who, text, cls) {
    const t = t0 ? ((performance.now() - t0) / 1000).toFixed(2) : "";
    $("log").prepend(el("div", { class: cls || "", style: who && COLOR[who] ? `--m:${COLOR[who]}` : "" }, el("span", { class: "t" }, t), el("span", { class: "w" }, who || "main"), el("span", {}, text)));
  }

  // ------------------------------------------------------------ run control
  let workers = [], live = 0, ticker = null;
  const makeWorker = () => new Worker(URL.createObjectURL(new Blob([`const ML_ = (${ML.toString()})();\n(${WORKER_MAIN.toString()})(ML_);`], { type: "text/javascript" })));
  function start() {
    const sets = S.datasets.filter((d) => chosen.has(d.name));
    if (!sets.length) { log(null, "select at least one dataset", "err"); return; }
    halt(true);
    const P = protocol.p;
    t0 = performance.now(); live = ORDER.length;
    document.body.classList.add("running");
    $("log").replaceChildren();
    log(null, `run · protocol=${protocol.key} seeds=[${P.seeds}] n_iter=${P.n_candidates} cv=${P.cv_folds} test_size=${P.test_size} datasets=[${sets.map((d) => d.name)}]`);
    for (const ds of sets) runBaselines(ds.name, P.seeds);
    log(null, `baselines computed on ${sets.length * P.seeds.length} splits`);
    for (const name of ORDER) {
      const m = mons[name];
      Object.assign(m, { results: {}, cur: null, inside: { curve: [] }, done: 0, total: 0, t0: performance.now(), t1: 0, lastTest: null });
      setState(m, "running"); m.task.textContent = "spawning worker"; m.fitKeys.replaceChildren();
      drawStats(m); drawCv(m); drawFit(m); drawTest(m); drawSeeds(m);
      const w = makeWorker();
      w.onmessage = (e) => onEvent(m, e.data);
      w.onerror = (e) => { setState(m, "error"); m.task.textContent = e.message; log(name, e.message, "err"); finish(m); };
      w.postMessage({ method: name, grid: S.methods[name].grid, protocol: P,
        datasets: sets.map((d) => ({ name: d.name, X: DATA[d.name].X, y: DATA[d.name].y, n: d.n, d: d.d, metrics: d.metrics, tune_on: d.tune_on })) });
      workers.push(w);
    }
    $("start").disabled = true; $("stop").disabled = false;
    ticker = setInterval(tick, 250); tick(); drawBoard();
  }
  function halt(silent) {
    workers.forEach((w) => w.terminate()); workers = []; clearInterval(ticker);
    document.body.classList.remove("running");
    if (!silent) {
      for (const m of Object.values(mons)) if (m.status === "running") { setState(m, "stopped"); m.t1 = performance.now(); m.task.textContent = "stopped by user"; drawStats(m); }
      log(null, "run stopped by user", "err");
    }
    $("start").disabled = false; $("stop").disabled = true;
  }
  function finish(m) {
    m.t1 = performance.now(); drawStats(m);
    if (--live > 0) return;
    clearInterval(ticker); tick(); document.body.classList.remove("running");
    $("start").disabled = false; $("stop").disabled = true;
    log(null, `run finished in ${clock((performance.now() - t0) / 1000)}`, "fin");
  }
  function tick() {
    const ms = Object.values(mons), done = ms.reduce((s, m) => s + m.done, 0), total = ms.reduce((s, m) => s + m.total, 0);
    const secs = (performance.now() - t0) / 1000;
    $("t-elapsed").textContent = clock(secs);
    $("t-fits").textContent = `${done} / ${total || "–"}`;
    $("t-rate").textContent = done ? `${(done / secs).toFixed(1)} fits/s` : "–";
    const etas = ms.filter((m) => m.status === "running" && m.done).map((m) => (m.total - m.done) / (m.done / ((performance.now() - m.t0) / 1000)));
    $("t-eta").textContent = etas.length ? clock(Math.max(...etas)) : "–";
    $("t-workers").textContent = `${live} / ${ORDER.length}`;
    ms.forEach((m) => m.status === "running" && drawStats(m));
  }

  // ------------------------------------------------------------ worker events
  const queued = new Map();
  const soon = (m, part, fn) => { const k = m.name + part; if (queued.has(k)) return; queued.set(k, requestAnimationFrame(() => { queued.delete(k); fn(m); })); };
  function onEvent(m, ev) {
    switch (ev.type) {
      case "progress": m.done = ev.done; m.total = ev.total; break;
      case "start":
        m.cur = { dataset: ev.dataset, seed: ev.seed, cands: ev.candidates, scores: ev.candidates.map(() => []), ms: ev.candidates.map(() => 0), best: null, fitting: null };
        m.task.textContent = `${ev.dataset} seed=${ev.seed} · split ${ev.n_train}/${ev.n_test} · search ${ev.candidates.length} configs × ${ev.folds} folds`;
        soon(m, "cv", drawCv); soon(m, "seeds", drawSeeds); if (m.name === "knn") soon(m, "fit", drawFit); drawBoard();
        break;
      case "fitting":
        m.cur.fitting = ev.candidate;
        m.task.textContent = `${ev.dataset} seed=${ev.seed} · fold ${ev.fold + 1}/${protocol.p.cv_folds} · config ${ev.candidate + 1}/${m.cur.cands.length} · ${pp(m.cur.cands[ev.candidate])}`;
        soon(m, "cv", drawCv);
        break;
      case "cv":
        m.cur.scores[ev.candidate][ev.fold] = ev.score; m.cur.ms[ev.candidate] += ev.ms; m.done = ev.done; m.total = ev.total;
        soon(m, "cv", drawCv); if (m.name === "knn") soon(m, "fit", drawFit);
        break;
      case "best":
        m.cur.best = ev.candidate; m.cur.bestCv = ev.cv; m.cur.fitting = null;
        log(m.name, `${ev.dataset} s${ev.seed} · selected #${ev.candidate + 1} ${pp(ev.params)} · cv ${METRIC[DATA[ev.dataset].tune_on]}=${fmt(ev.cv)}`);
        soon(m, "cv", drawCv); if (m.name === "knn") soon(m, "fit", drawFit);
        break;
      case "final":
        m.task.textContent = `${ev.dataset} seed=${ev.seed} · refit on full train · ${pp(ev.params)}`;
        if (m.name !== "knn") { m.inside = { curve: [], dataset: ev.dataset, seed: ev.seed }; m.fitKeys.replaceChildren(); soon(m, "fit", drawFit); }
        else m.fitKeys.replaceChildren(el("span", {}, "selected ", el("b", {}, pp(ev.params))));
        break;
      case "inside": {
        const I = m.inside, K = (pairs) => m.fitKeys.replaceChildren(...pairs.map(([k, v]) => el("span", {}, `${k} `, el("b", {}, v))));
        if (ev.kind === "curve") I.curve.push({ x: ev.x, y: ev.y });
        if (ev.kind === "weights") { I.weights = ev; const nz = ev.w.filter((v) => Math.abs(v) > 1e-3).length; K([["‖w‖₂", Math.sqrt(ev.w.reduce((s, v) => s + v * v, 0)).toFixed(3)], ["b", ev.b.toFixed(3)], ["|w|>1e-3", `${nz}/${ev.w.length}`], ["newton steps", I.curve.length]]); }
        if (ev.kind === "tree") { I.tree = ev.shape; K([["depth", ev.shape.depth], ["leaves", ev.shape.leaves], ["root split", `${DATA[I.dataset].features[ev.shape.top.feat] || "–"}`]]); }
        if (ev.kind === "svm") K([["n_SV", `${ev.sv}/${ev.n} (${(100 * ev.sv / ev.n).toFixed(0)}%)`], ["α at C", ev.bounded], ["iter", ev.iterations], ["gap", ev.gap.toExponential(1)], ["converged", ev.converged ? "yes" : "no (max_iter)"]]);
        if (ev.kind === "curve" && m.name === "random_forest") K([["trees", ev.x], ["oob acc", fmt(ev.y)]]);
        if (ev.kind === "curve" && m.name === "gradient_boosting") K([["round", ev.x], ["train logloss", fmt(ev.y, 4)]]);
        soon(m, "fit", drawFit);
        break;
      }
      case "result": {
        (m.results[ev.dataset] = m.results[ev.dataset] || []).push(ev);
        m.lastTest = ev;
        drawTest(m); drawSeeds(m); drawBoard();
        const ds = DATA[ev.dataset];
        log(m.name, `${ev.dataset} s${ev.seed} · test ${ds.metrics.map((k) => `${METRIC[k]}=${fmt(ev.metrics[k])}`).join(" ")} · ${ev.seconds.toFixed(1)}s`, "res");
        break;
      }
      case "log": log(m.name, ev.text, "err"); break;
      case "done":
        setState(m, "done"); m.done = m.total; m.task.textContent = `finished in ${ev.seconds.toFixed(1)} s`;
        finish(m);
        break;
    }
  }

  for (const name of ORDER) mons[name] = makeMonitor(name);   // after every helper above is defined
  $("start").addEventListener("click", start);
  $("stop").addEventListener("click", () => halt(false));
  window.addEventListener("resize", () => Object.values(mons).forEach((m) => { drawCv(m); drawFit(m); drawTest(m); }));
  drawBoard();
  if (location.hash.startsWith("#mon-")) setTimeout(() => { const t = document.querySelector(location.hash); if (t) t.scrollIntoView(); }, 50);
})();
