/* The models, running in the browser.

   docs/data/practical_*.js hold the fitted models as numbers (written by
   `python run.py practicals`). This file does the same arithmetic as
   scikit-learn and XGBoost, so the page can ask a model for an answer
   without Python. tests/test_practicals.js checks that every answer matches.

   Every predict() returns the answer AND an "explain" object: the inside
   view the pictures draw (the neighbours KNN found, the questions a tree
   asked, the votes of a forest, ...). Works in the browser and in Node. */

(function (root) {
  "use strict";

  // ---------------------------------------------------------------- storage
  // Big arrays arrive as base64 text of their raw bytes ({b64, dtype, shape}).
  const TYPES = { f8: Float64Array, f4: Float32Array, i4: Int32Array, i1: Int8Array, u2: Uint16Array, u1: Uint8Array };
  function decode(o) {
    if (!o || typeof o.b64 !== "string") return o;
    const bin = atob(o.b64), bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new TYPES[o.dtype](bytes.buffer);
  }
  // Decode a model's arrays once, the first time it is used.
  function ready(m) {
    if (m._ready) return m;
    for (const k of ["X", "y", "feat", "thr", "left", "right", "val", "n", "sv", "dual"]) if (m[k] && m[k].b64) {
      const shape = m[k].shape; m[k] = decode(m[k]); m[k].shape = shape;
    }
    m.d = m.pre.median.length;
    if (m.type === "svm") m.nSV = m.sv.length / m.d;
    if (m.type === "knn") m.n = m.X.length / m.d;
    m._ready = true;
    return m;
  }

  // 1. The same preparation as the Python pipeline: fill gaps with the
  //    training median, then scale (only for models that need it).
  function prepare(m, raw) {
    const x = new Float64Array(raw.length);
    for (let j = 0; j < raw.length; j++) {
      const v = raw[j] === null || raw[j] === undefined || Number.isNaN(raw[j]) ? m.pre.median[j] : raw[j];
      x[j] = m.pre.mean ? (v - m.pre.mean[j]) / m.pre.scale[j] : v;
    }
    return x;
  }

  const sigmoid = (z) => 1 / (1 + Math.exp(-z));
  function softmax(z) {
    const mx = Math.max(...z), e = z.map((v) => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }
  const argmax = (a) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };

  // ---------------------------------------------------------------- linear
  // Logistic regression and linear (ridge) regression: a weighted sum.
  function linear(m, x, task) {
    const scores = m.coef.map((w, c) => w.reduce((s, wj, j) => s + wj * x[j], m.intercept[c]));
    if (task === "regression") return { value: scores[0], explain: { contrib: m.coef[0].map((w, j) => w * x[j]), bias: m.intercept[0] } };
    const proba = scores.length === 1 ? [1 - sigmoid(scores[0]), sigmoid(scores[0])] : softmax(scores);
    const cls = argmax(proba), row = scores.length === 1 ? 0 : cls;
    return { cls, proba, explain: { contrib: m.coef[row].map((w, j) => w * x[j]), bias: m.intercept[row], scores, forClass: scores.length === 1 ? 1 : cls } };
  }

  // ---------------------------------------------------------------- KNN
  // Keeps only the k best while scanning (no full sort): fast enough to run
  // 25 times a second on 4,000 training points. Ties go to the earlier row,
  // as in scikit-learn.
  function knn(m, x, task) {
    const { X, d, n, k } = m, bestD = new Float64Array(k).fill(Infinity), bestI = new Int32Array(k).fill(-1);
    for (let i = 0; i < n; i++) {
      let s = 0;
      const o = i * d;
      if (m.p === 1) for (let j = 0; j < d; j++) s += Math.abs(X[o + j] - x[j]);
      else if (m.p === 2) { for (let j = 0; j < d; j++) { const t = X[o + j] - x[j]; s += t * t; } s = Math.sqrt(s); }
      else { for (let j = 0; j < d; j++) s += Math.abs(X[o + j] - x[j]) ** m.p; s = s ** (1 / m.p); }
      if (s < bestD[k - 1]) {                       // insert into the sorted top-k list
        let t = k - 1;
        while (t > 0 && bestD[t - 1] > s) { bestD[t] = bestD[t - 1]; bestI[t] = bestI[t - 1]; t--; }
        bestD[t] = s; bestI[t] = i;
      }
    }
    let w = Array.from(bestD, (dd) => (m.weights === "distance" ? 1 / dd : 1));
    if (m.weights === "distance" && bestD.some((dd) => dd === 0)) w = Array.from(bestD, (dd) => (dd === 0 ? 1 : 0));
    const sw = w.reduce((a, b) => a + b, 0);
    const neighbours = Array.from(bestI, (i, t) => ({ i, dist: bestD[t], weight: w[t] / sw, y: m.y[i] }));
    if (task === "regression") return { value: neighbours.reduce((s, nb) => s + nb.weight * nb.y, 0), explain: { neighbours } };
    const votes = new Array(m.n_classes).fill(0);
    neighbours.forEach((nb, t) => (votes[nb.y] += w[t]));
    const proba = votes.map((v) => v / sw);
    return { cls: argmax(votes), proba, explain: { neighbours } };
  }

  // ---------------------------------------------------------------- trees
  // scikit-learn asks "x <= threshold?" on 32-bit copies of the data;
  // yes -> the next node, no -> right[node]. thr is stored so that comparing
  // the 32-bit value gives exactly scikit-learn's answer.
  function walk(m, root, x, path) {
    let node = root;
    while (m.feat[node] !== -1) {
      const f = m.feat[node], v = Math.fround(x[f]), yes = v <= m.thr[node];
      if (path) path.push({ f, t: m.thr[node], v, yes });
      node = yes ? node + 1 : m.right[node];
    }
    return node;
  }
  // A leaf's `right` is its number in the leaf tables (val, n).
  function leafProba(m, node, k) {
    const out = new Array(k), o = m.right[node] * k; let s = 0;
    for (let c = 0; c < k; c++) { out[c] = m.val[o + c]; s += out[c]; }
    for (let c = 0; c < k; c++) out[c] /= s;
    return out;
  }
  function trees(m, x, task, deep) {
    const k = m.n_classes, T = m.roots.length;
    if (!m.forest) {
      const path = [], leaf = walk(m, 0, x, path);
      const explain = { path, leafN: m.n[m.right[leaf]] };
      if (task === "regression") return { value: m.val[m.right[leaf]], explain };
      const proba = leafProba(m, leaf, k);
      return { cls: argmax(proba), proba, explain };
    }
    const firstPath = [];
    if (task === "regression") {
      const values = new Float64Array(T); let s = 0;
      for (let t = 0; t < T; t++) { const l = walk(m, m.roots[t], x, t === 0 ? firstPath : null); values[t] = m.val[m.right[l]]; s += values[t]; }
      return { value: s / T, explain: { values, firstPath } };
    }
    const sum = new Array(k).fill(0), votes = new Array(k).fill(0);
    for (let t = 0; t < T; t++) {
      const p = leafProba(m, walk(m, m.roots[t], x, t === 0 ? firstPath : null), k);
      for (let c = 0; c < k; c++) sum[c] += p[c];          // summed first, divided once: as scikit-learn does
      votes[argmax(p)]++;
    }
    const proba = sum.map((v) => v / T);
    return { cls: argmax(proba), proba, explain: { votes, firstPath } };
  }

  // ---------------------------------------------------------------- XGBoost
  // XGBoost asks "x < threshold?" in 32-bit and adds up leaf values.
  function xgb(m, x, task) {
    const k = m.base.length, margin = m.base.slice(), running = [margin.slice()];
    for (let t = 0; t < m.roots.length; t++) {
      let node = m.roots[t];
      while (m.feat[node] !== -1) node = Math.fround(x[m.feat[node]]) < m.thr[node] ? m.left[node] : m.right[node];
      margin[t % k] += m.val[node];
      if (t % k === k - 1) running.push(margin.slice());   // the score after each round
    }
    const explain = { running };
    if (task === "regression") return { value: margin[0], explain };
    const proba = k === 1 ? [1 - sigmoid(margin[0]), sigmoid(margin[0])] : softmax(margin);
    return { cls: k === 1 ? (margin[0] > 0 ? 1 : 0) : argmax(margin), proba, explain };
  }

  // ---------------------------------------------------------------- SVM
  function kernel(m, x, o) {
    const sv = m.sv, d = m.d; let s = 0;
    if (m.kernel === "rbf") { for (let j = 0; j < d; j++) { const t = x[j] - sv[o + j]; s += t * t; } return Math.exp(-m.gamma * s); }
    for (let j = 0; j < d; j++) s += x[j] * sv[o + j];
    if (m.kernel === "linear") return s;
    if (m.kernel === "poly") return (m.gamma * s + m.coef0) ** m.degree;
    return Math.tanh(m.gamma * s + m.coef0);
  }
  function svm(m, x, task) {
    const nSV = m.nSV, K = new Float64Array(nSV);
    for (let s = 0; s < nSV; s++) K[s] = kernel(m, x, s * m.d);
    if (task === "regression") {
      let v = m.rho[0];
      for (let s = 0; s < nSV; s++) v += m.dual[s] * K[s];
      const top = Array.from(K, (kv, s) => ({ s, sim: kv, push: m.dual[s] * kv * m.y_scale }))
        .sort((a, b) => Math.abs(b.push) - Math.abs(a.push)).slice(0, 8);
      return { value: v * m.y_scale + m.y_mean, explain: { top, nSV } };
    }
    // libsvm's one-against-one: every pair of classes votes.
    const nc = m.n_support.length, start = [0];
    for (let c = 0; c < nc; c++) start.push(start[c] + m.n_support[c]);
    const votes = new Array(nc).fill(0), duels = [];
    let p = 0;
    for (let i = 0; i < nc; i++) for (let j = i + 1; j < nc; j++) {
      let dec = m.rho[p];
      for (let s = start[i]; s < start[i + 1]; s++) dec += m.dual[(j - 1) * nSV + s] * K[s];
      for (let s = start[j]; s < start[j + 1]; s++) dec += m.dual[i * nSV + s] * K[s];
      votes[dec > 0 ? i : j]++;
      duels.push({ i, j, dec, winner: dec > 0 ? i : j });
      p++;
    }
    const cls = argmax(votes);
    let svClass = [], top = [];
    for (let c = 0; c < nc; c++) for (let s = start[c]; s < start[c + 1]; s++) svClass.push(c);
    top = Array.from(K, (kv, s) => ({ s, sim: kv, cls: svClass[s] })).sort((a, b) => b.sim - a.sim).slice(0, 8);
    // An SVM gives no probability. For the pictures, a "lean": how strongly the
    // duel(s) went towards the chosen answer (squashed to 0..1). Not a probability.
    const lean = nc === 2 ? sigmoid(-duels[0].dec) : null;
    return { cls, proba: null, lean, explain: { votes, duels, top, nSV } };
  }

  const KINDS = { linear, knn, trees, xgb, svm };

  function predict(m, raw) {
    ready(m);
    const x = prepare(m, raw), out = KINDS[m.type](m, x, m.task);
    out.x = x;
    out.model = m.name;
    return out;
  }

  // The probability of class 1 (or the predicted value), the number most charts use.
  function score(out) { return out.value !== undefined ? out.value : out.proba ? out.proba[1] : out.lean; }

  const api = { predict, prepare, decode, ready, score };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Engine = api;
})(typeof window !== "undefined" ? window : globalThis);
