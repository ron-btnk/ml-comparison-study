/* The models, running in the browser.

   docs/data/practical_*.js hold the fitted models as plain numbers (written by
   `python run.py practicals`). This file does the same arithmetic scikit-learn
   and XGBoost do, so the page can ask a model for an answer without Python.

   Every predict() returns the answer AND an "explain" object: the inside
   view the side panels draw (the neighbours KNN found, the questions a tree
   asked, the votes of a forest, ...). tests/test_practicals.js checks that the
   answers match Python's exactly. Works in the browser and in Node. */

(function (root) {
  "use strict";

  // 1. The same preparation as the Python pipeline: fill gaps with the
  //    training median, then scale (only for models that need it).
  function prepare(m, raw) {
    const x = raw.map((v, j) => (v === null || v === undefined || Number.isNaN(v) ? m.pre.median[j] : v));
    if (!m.pre.mean) return x;
    return x.map((v, j) => (v - m.pre.mean[j]) / m.pre.scale[j]);
  }

  const sigmoid = (z) => 1 / (1 + Math.exp(-z));
  function softmax(z) {
    const mx = Math.max(...z), e = z.map((v) => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }
  const argmax = (a) => a.reduce((best, v, i) => (v > a[best] ? i : best), 0);

  // ---------------------------------------------------------------- linear
  // Logistic regression and linear (ridge) regression: a weighted sum.
  function linear(m, x) {
    const scores = m.coef.map((w, c) => w.reduce((s, wj, j) => s + wj * x[j], m.intercept[c]));
    // contribution of each feature to the score of class 1 (binary) / the chosen class
    if (m.task === "regression") {
      return { value: scores[0], explain: { contrib: m.coef[0].map((w, j) => w * x[j]), bias: m.intercept[0], x } };
    }
    const proba = scores.length === 1 ? [1 - sigmoid(scores[0]), sigmoid(scores[0])] : softmax(scores);
    const cls = argmax(proba), row = scores.length === 1 ? 0 : cls;
    return { cls, proba, explain: { contrib: m.coef[row].map((w, j) => w * x[j]), bias: m.intercept[row],
                                    scores, forClass: scores.length === 1 ? 1 : cls, x } };
  }

  // ---------------------------------------------------------------- KNN
  function knn(m, x) {
    const n = m.X.length, d = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const r = m.X[i]; let s = 0;
      if (m.p === 1) for (let j = 0; j < x.length; j++) s += Math.abs(r[j] - x[j]);
      else if (m.p === 2) { for (let j = 0; j < x.length; j++) s += (r[j] - x[j]) ** 2; s = Math.sqrt(s); }
      else { for (let j = 0; j < x.length; j++) s += Math.abs(r[j] - x[j]) ** m.p; s = s ** (1 / m.p); }
      d[i] = s;
    }
    // the k smallest distances (a partial sort is plenty fast for a few thousand points)
    const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => d[a] - d[b] || a - b).slice(0, m.k);
    let w = idx.map((i) => (m.weights === "distance" ? 1 / d[i] : 1));
    if (m.weights === "distance" && idx.some((i) => d[i] === 0)) w = idx.map((i) => (d[i] === 0 ? 1 : 0));
    const sw = w.reduce((a, b) => a + b, 0);
    const neighbours = idx.map((i, t) => ({ i, dist: d[i], weight: w[t] / sw, y: m.y[i] }));
    if (m.task === "regression") {
      return { value: neighbours.reduce((s, nb) => s + nb.weight * nb.y, 0), explain: { neighbours, x } };
    }
    const proba = new Array(m.n_classes).fill(0);
    neighbours.forEach((nb) => (proba[nb.y] += nb.weight));
    return { cls: argmax(proba), proba, explain: { neighbours, x } };
  }

  // ---------------------------------------------------------------- trees
  // scikit-learn asks "feature <= threshold?" on float32 copies of the data.
  function walkSk(t, x) {
    const path = [];
    let node = 0;
    while (t.l[node] !== -1) {
      const v = Math.fround(x[t.f[node]]), yes = v <= t.t[node];
      path.push({ f: t.f[node], t: t.t[node], v, yes, n: t.n[node] });
      node = yes ? t.l[node] : t.r[node];
    }
    return { leaf: node, value: t.v[node], n: t.n[node], path };
  }
  function tree(m, x) {
    const w = walkSk(m.tree, x);
    if (m.task === "regression") return { value: w.value, explain: { path: w.path, leafN: w.n, x } };
    return { cls: argmax(w.value), proba: w.value.slice(), explain: { path: w.path, leafN: w.n, x } };
  }
  function forest(m, x) {
    const leaves = m.trees.map((t) => walkSk(t, x));
    const firstPath = leaves[0].path;
    if (m.task === "regression") {
      const values = leaves.map((l) => l.value);
      return { value: values.reduce((a, b) => a + b, 0) / values.length, explain: { values, firstPath, x } };
    }
    const proba = new Array(m.n_classes).fill(0);
    leaves.forEach((l) => l.value.forEach((p, c) => (proba[c] += p / leaves.length)));
    const votes = new Array(m.n_classes).fill(0);
    leaves.forEach((l) => votes[argmax(l.value)]++);
    return { cls: argmax(proba), proba, explain: { votes, firstPath, x } };
  }

  // ---------------------------------------------------------------- XGBoost
  // XGBoost asks "feature < threshold?" in float32, and adds up leaf values.
  function xgb(m, x) {
    const k = m.base.length;
    const margin = m.base.slice(), running = [margin.slice()];
    m.trees.forEach((t, i) => {
      let node = 0;
      while (t.l[node] !== -1) {
        const v = x[t.f[node]];
        node = Number.isNaN(v) ? t.m[node] : Math.fround(v) < Math.fround(t.t[node]) ? t.l[node] : t.r[node];
      }
      margin[i % k] += t.v[node];
      if (i % k === k - 1) running.push(margin.slice());   // the score after each round
    });
    const explain = { running, base: m.base, x };
    if (m.task === "regression") return { value: margin[0], explain };
    const proba = k === 1 ? [1 - sigmoid(margin[0]), sigmoid(margin[0])] : softmax(margin);
    return { cls: k === 1 ? (margin[0] > 0 ? 1 : 0) : argmax(margin), proba, explain };
  }

  // ---------------------------------------------------------------- SVM
  function kernel(m, a, b) {
    let s = 0;
    if (m.kernel === "rbf") { for (let j = 0; j < a.length; j++) s += (a[j] - b[j]) ** 2; return Math.exp(-m.gamma * s); }
    for (let j = 0; j < a.length; j++) s += a[j] * b[j];
    if (m.kernel === "linear") return s;
    if (m.kernel === "poly") return (m.gamma * s + m.coef0) ** m.degree;
    return Math.tanh(m.gamma * s + m.coef0);
  }
  function svm(m, x) {
    const K = m.sv.map((s) => kernel(m, x, s));
    if (m.task === "regression") {
      let v = m.rho[0];
      K.forEach((kv, s) => (v += m.dual[0][s] * kv));
      const top = K.map((kv, s) => ({ s, sim: kv, push: m.dual[0][s] * kv * m.y_scale }))
        .sort((a, b) => Math.abs(b.push) - Math.abs(a.push)).slice(0, 8);
      return { value: v * m.y_scale + m.y_mean, explain: { top, nSV: m.sv.length, x } };
    }
    // libsvm's one-against-one: every pair of classes votes.
    const nc = m.n_support.length, start = [0];
    for (let c = 0; c < nc; c++) start.push(start[c] + m.n_support[c]);
    const svClass = []; for (let c = 0; c < nc; c++) for (let s = start[c]; s < start[c + 1]; s++) svClass.push(c);
    const votes = new Array(nc).fill(0), duels = [];
    let p = 0;
    for (let i = 0; i < nc; i++) for (let j = i + 1; j < nc; j++) {
      let dec = m.rho[p];
      for (let s = start[i]; s < start[i + 1]; s++) dec += m.dual[j - 1][s] * K[s];
      for (let s = start[j]; s < start[j + 1]; s++) dec += m.dual[i][s] * K[s];
      votes[dec > 0 ? i : j]++;
      duels.push({ i, j, dec, winner: dec > 0 ? i : j });
      p++;
    }
    const top = K.map((kv, s) => ({ s, sim: kv, cls: svClass[s] })).sort((a, b) => b.sim - a.sim).slice(0, 8);
    return { cls: argmax(votes), proba: null, explain: { votes, duels, top, nSV: m.sv.length, x } };
  }

  const KINDS = { linear, knn, tree, forest, xgb, svm };

  function predict(m, raw) {
    const out = KINDS[m.type](m, prepare(m, raw));
    out.model = m.name;
    return out;
  }

  const api = { predict, prepare };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Engine = api;
})(typeof window !== "undefined" ? window : globalThis);
