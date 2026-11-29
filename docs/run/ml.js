/* The study's six methods, written from scratch, for the live study page.

   Everything a method needs runs here: preparing the data, training,
   predicting, scoring. No library. The same definitions as scikit-learn /
   XGBoost (sources in the comments), so the numbers can be compared with
   Python's, but not every detail is identical (random splits differ).

   The whole file is ONE function, ML(), that returns the toolbox. Why: the page
   runs each method in its own Web Worker (its own CPU thread), and a worker
   is made from the text of this function. That also works when the page is
   opened straight from the disk (file://), where workers cannot load files.

   Data: X is a Float64Array of n rows x d columns, row after row
   (x[i*d + j] = row i, column j). y holds 0 / 1. Missing values are NaN.

   Every fit(...) may call report(event) to say what it is doing; the page
   draws those events in the method's monitor (loss going down, trees being
   added, support vectors found, ...). */

function ML() {
  "use strict";

  // ------------------------------------------------------------ randomness
  // mulberry32: a small seeded generator. Same seed -> same run, every time.
  function rng(seed) {
    let a = (seed >>> 0) || 0x9e3779b9;
    return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function shuffle(a, rnd) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }

  // ------------------------------------------------------------ splits (mlstudy/splits.py)
  // Stratified: each part keeps the share of class 1 of the whole dataset.
  function stratifiedSplit(y, idx, testShare, rnd) {
    const train = [], test = [];
    for (const c of [0, 1]) {
      const rows = shuffle(idx.filter((i) => y[i] === c), rnd);
      const k = Math.round(rows.length * testShare);
      test.push(...rows.slice(0, k)); train.push(...rows.slice(k));
    }
    return { train: train.sort((a, b) => a - b), test: test.sort((a, b) => a - b) };
  }
  function stratifiedFolds(y, idx, k, rnd) {
    const fold = new Map();
    for (const c of [0, 1]) shuffle(idx.filter((i) => y[i] === c), rnd).forEach((i, n) => fold.set(i, n % k));
    return Array.from({ length: k }, (_, f) => ({ train: idx.filter((i) => fold.get(i) !== f), val: idx.filter((i) => fold.get(i) === f) }));
  }

  // ------------------------------------------------------------ preparation
  // Fill gaps with the TRAINING median, then (for KNN, SVM, logistic
  // regression) scale every column to mean 0 and spread 1, using TRAINING
  // numbers only, so nothing leaks from the rows being predicted.
  function fitPrep(X, d, rows, scale) {
    const median = new Float64Array(d), mean = new Float64Array(d), sd = new Float64Array(d).fill(1);
    for (let j = 0; j < d; j++) {
      const v = rows.map((i) => X[i * d + j]).filter((x) => !Number.isNaN(x)).sort((a, b) => a - b);
      median[j] = v.length ? (v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2) : 0;
      if (scale) {
        let m = 0, s = 0;
        for (const i of rows) { const x = Number.isNaN(X[i * d + j]) ? median[j] : X[i * d + j]; m += x; }
        m /= rows.length;
        for (const i of rows) { const x = Number.isNaN(X[i * d + j]) ? median[j] : X[i * d + j]; s += (x - m) ** 2; }
        mean[j] = m; sd[j] = Math.sqrt(s / rows.length) || 1;
      }
    }
    return { median, mean, sd, scale };
  }
  function applyPrep(p, X, d, rows) {
    const out = new Float64Array(rows.length * d);
    rows.forEach((i, r) => {
      for (let j = 0; j < d; j++) {
        let x = X[i * d + j];
        if (Number.isNaN(x)) x = p.median[j];
        out[r * d + j] = p.scale ? (x - p.mean[j]) / p.sd[j] : x;
      }
    });
    return out;
  }

  // ------------------------------------------------------------ metrics (mlstudy/metrics.py)
  function confusion(y, pred) { let tp = 0, fp = 0, fn = 0, tn = 0; for (let i = 0; i < y.length; i++) { if (pred[i]) { if (y[i]) tp++; else fp++; } else if (y[i]) fn++; else tn++; } return { tp, fp, fn, tn }; }
  function auc(y, score) {
    // Mann-Whitney: the chance that a random positive scores above a random negative (ties count half).
    const o = Array.from(y.keys()).sort((a, b) => score[a] - score[b]);
    let rank = 0, sumPos = 0, nPos = 0;
    for (let i = 0; i < o.length;) {
      let j = i; while (j < o.length && score[o[j]] === score[o[i]]) j++;
      const r = (i + j + 1) / 2;                 // average rank of the tied group (1-based)
      for (let k = i; k < j; k++) if (y[o[k]]) { sumPos += r; nPos++; }
      rank = j; i = j;
    }
    const nNeg = o.length - nPos;
    return nPos && nNeg ? (sumPos - nPos * (nPos + 1) / 2) / (nPos * nNeg) : NaN;
  }
  function metric(name, y, pred, score) {
    const c = confusion(y, pred);
    if (name === "accuracy") return (c.tp + c.tn) / y.length;
    if (name === "recall") return c.tp + c.fn ? c.tp / (c.tp + c.fn) : 0;
    if (name === "precision") return c.tp + c.fp ? c.tp / (c.tp + c.fp) : 0;
    if (name === "f1") return 2 * c.tp + c.fp + c.fn ? 2 * c.tp / (2 * c.tp + c.fp + c.fn) : 0;
    if (name === "roc_auc") return auc(y, score);
    throw new Error("unknown metric " + name);
  }

  // ============================================================ the methods
  // Each: fit(X, y, n, d, params, ctx) -> model ; predict(model, X, n) -> {pred, score}
  // ctx = {rnd, report, cache, cacheKey, final}

  // ------------------------------------------------------------ logistic regression
  // Minimises  0.5*|w|^2 + C * sum(log loss)  (scikit-learn's definition; the
  // intercept is not penalised). Solved with Newton's method: each step uses
  // the curvature of the loss, so ~10 steps reach the minimum.
  const logistic = {
    fit(X, y, n, d, { C }, ctx) {
      const D = d + 1, w = new Float64Array(D);   // w[d] = intercept
      const obj = () => { let s = 0; for (let j = 0; j < d; j++) s += 0.5 * w[j] * w[j]; return s + C * logLoss(); };
      const logLoss = () => { let s = 0; for (let i = 0; i < n; i++) { const z = dot(i); s += y[i] ? softplus(-z) : softplus(z); } return s; };
      const dot = (i) => { let z = w[d]; for (let j = 0; j < d; j++) z += w[j] * X[i * d + j]; return z; };
      let f = obj();
      for (let it = 0; it < 60; it++) {
        const g = new Float64Array(D), H = new Float64Array(D * D);
        for (let j = 0; j < d; j++) { g[j] = w[j]; H[j * D + j] = 1; }
        for (let i = 0; i < n; i++) {
          const p = sigmoid(dot(i)), r = C * (p - y[i]), s = C * Math.max(p * (1 - p), 1e-10);
          for (let a = 0; a < D; a++) {
            const xa = a < d ? X[i * d + a] : 1;
            g[a] += r * xa;
            for (let b = 0; b <= a; b++) H[a * D + b] += s * xa * (b < d ? X[i * d + b] : 1);
          }
        }
        for (let a = 0; a < D; a++) for (let b = 0; b < a; b++) H[b * D + a] = H[a * D + b];
        const step = solve(H, g, D);
        let t = 1, fNew;
        const old = w.slice();
        for (;;) {                                // halve the step until the loss goes down
          for (let a = 0; a < D; a++) w[a] = old[a] - t * step[a];
          fNew = obj();
          if (fNew <= f || t < 1e-8) break;
          t /= 2;
        }
        const gn = Math.sqrt(g.reduce((s, v) => s + v * v, 0));
        if (ctx.final) ctx.report({ kind: "curve", name: "loss", x: it + 1, y: logLoss() / n, note: `Newton step ${it + 1}` });   // log loss per row, without the penalty
        if (f - fNew < 1e-9 * Math.max(1, Math.abs(f)) || gn < 1e-6) { f = fNew; break; }
        f = fNew;
      }
      if (ctx.final) ctx.report({ kind: "weights", w: Array.from(w.slice(0, d)), b: w[d] });
      return { w, d };
    },
    predict(m, X, n) {
      const pred = new Int8Array(n), score = new Float64Array(n), { w, d } = m;
      for (let i = 0; i < n; i++) { let z = w[d]; for (let j = 0; j < d; j++) z += w[j] * X[i * d + j]; score[i] = sigmoid(z); pred[i] = score[i] > 0.5 ? 1 : 0; }
      return { pred, score };
    },
  };
  const sigmoid = (z) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
  const softplus = (z) => (z > 30 ? z : z < -30 ? Math.exp(z) : Math.log1p(Math.exp(z)));
  // Solve A x = b (A symmetric positive definite) by Cholesky.
  function solve(A, b, n) {
    const L = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      L[i * n + j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j * n + j];
    }
    const z = new Float64Array(n), x = new Float64Array(n);
    for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i * n + k] * z[k]; z[i] = s / L[i * n + i]; }
    for (let i = n - 1; i >= 0; i--) { let s = z[i]; for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
    return x;
  }

  // ------------------------------------------------------------ k-nearest neighbours
  // No training: it keeps the rows. To predict, it finds the k closest
  // training rows and lets them vote (closer ones count more with "distance").
  // The neighbour lists are worked out once per fold and distance type, and
  // shared by every k tried (ctx.cache).
  const knn = {
    fit(X, y, n, d, params) { return { X, y, n, d, ...params }; },
    predict(m, Xq, nq, ctx) {
      const key = ctx && ctx.cacheKey ? ctx.cacheKey + "|p" + m.p : null;
      let nb = key && ctx.cache[key];
      if (!nb) {
        nb = neighbours(m, Xq, nq, 31);
        if (key) { for (const k of Object.keys(ctx.cache)) delete ctx.cache[k]; ctx.cache[key] = nb; }
      }
      const pred = new Int8Array(nq), score = new Float64Array(nq), k = Math.min(m.n_neighbors, m.n);
      for (let q = 0; q < nq; q++) {
        const { idx, dist } = nb[q];
        let w1 = 0, wAll = 0;
        const exact = m.weights === "distance" && dist[0] === 0;      // scikit-learn: exact matches take all the weight
        for (let r = 0; r < k; r++) {
          const w = m.weights === "uniform" ? 1 : exact ? (dist[r] === 0 ? 1 : 0) : 1 / dist[r];
          wAll += w; if (m.y[idx[r]]) w1 += w;
        }
        score[q] = w1 / wAll; pred[q] = score[q] > 0.5 ? 1 : 0;
      }
      return { pred, score };
    },
  };
  function neighbours(m, Xq, nq, kmax) {
    const { X, n, d, p } = m, k = Math.min(kmax, n), out = new Array(nq), dist = new Float64Array(n);
    for (let q = 0; q < nq; q++) {
      for (let i = 0; i < n; i++) {
        let s = 0;
        if (p === 1) for (let j = 0; j < d; j++) s += Math.abs(X[i * d + j] - Xq[q * d + j]);
        else { for (let j = 0; j < d; j++) { const t = X[i * d + j] - Xq[q * d + j]; s += t * t; } s = Math.sqrt(s); }
        dist[i] = s;
      }
      const order = Array.from({ length: n }, (_, i) => i);
      // partial selection would be faster; a full sort keeps it simple and stable (ties: lower row first, like scikit-learn)
      order.sort((a, b) => dist[a] - dist[b] || a - b);
      const idx = new Int32Array(k), dd = new Float64Array(k);
      for (let r = 0; r < k; r++) { idx[r] = order[r]; dd[r] = dist[order[r]]; }
      out[q] = { idx, dist: dd };
    }
    return out;
  }

  // ------------------------------------------------------------ decision tree (CART, Gini)
  // At each node, try every feature (or a random few, in a forest) and every
  // threshold between two neighbouring values; keep the split that makes the
  // two halves purest (largest drop in Gini impurity, weighted by size).
  // Optional cost-complexity pruning (ccp_alpha) cuts back branches that do
  // not buy enough purity for their size (scikit-learn's minimal pruning).
  // Speed: each column is sorted ONCE (orders[j] = all rows by value of j).
  // A big node reads its rows from that order (one pass, no sorting); a small
  // node is cheaper to sort directly. A forest shares the orders between trees.
  function sortedOrders(X, d, n) {
    return Array.from({ length: d }, (_, j) => Int32Array.from({ length: n }, (_, i) => i).sort((a, b) => X[a * d + j] - X[b * d + j] || a - b));
  }
  function growTree(X, y, d, rows, wts, opt, rnd, orders) {
    const nodes = [];   // {feat, thr, left, right, p, w, imp, n}
    const N = orders ? orders[0].length : 0, where = orders ? new Int32Array(N).fill(-1) : null;
    let tag = 0;
    const W = rows.reduce((s, i) => s + wts[i], 0);
    const maxDepth = opt.max_depth == null ? Infinity : opt.max_depth, msl = opt.min_samples_leaf || 1;
    const mtry = opt.mtry || d, feats = Array.from({ length: d }, (_, j) => j);
    function make(rs, depth) {
      let w = 0, w1 = 0;
      for (const i of rs) { w += wts[i]; if (y[i]) w1 += wts[i]; }
      const p = w1 / w, imp = 1 - p * p - (1 - p) * (1 - p);
      const id = nodes.length;
      nodes.push({ feat: -1, thr: 0, left: -1, right: -1, p, w, imp, n: rs.length });
      if (depth >= maxDepth || imp <= 1e-12 || rs.length < 2 * msl) return id;
      let best = null;
      const cand = mtry < d ? shuffle(feats.slice(), rnd).slice(0, mtry) : feats;
      const big = orders && rs.length * Math.log2(rs.length + 1) > N;
      if (big) { tag++; for (const i of rs) where[i] = tag; }
      for (const j of cand) {
        let s;
        if (big) { s = []; const o = orders[j]; for (let k = 0; k < N; k++) if (where[o[k]] === tag) s.push(o[k]); }
        else s = rs.slice().sort((a, b) => X[a * d + j] - X[b * d + j]);
        let lw = 0, lw1 = 0;
        for (let k = 0; k < s.length - 1; k++) {
          const i = s[k];
          lw += wts[i]; if (y[i]) lw1 += wts[i];
          const a = X[i * d + j], b = X[s[k + 1] * d + j];
          if (a === b || k + 1 < msl || s.length - k - 1 < msl) continue;
          const rw = w - lw, rw1 = w1 - lw1, pl = lw1 / lw, pr = rw1 / rw;
          const child = (lw * (1 - pl * pl - (1 - pl) ** 2) + rw * (1 - pr * pr - (1 - pr) ** 2)) / w;
          const gain = imp - child;
          if (!best || gain > best.gain + 1e-15) best = { gain, j, thr: (a + b) / 2, k };
        }
      }
      if (!best || best.gain <= 1e-12) return id;
      const L = [], R = [];
      for (const i of rs) (X[i * d + best.j] <= best.thr ? L : R).push(i);
      nodes[id].feat = best.j; nodes[id].thr = best.thr;
      nodes[id].left = make(L, depth + 1);
      nodes[id].right = make(R, depth + 1);
      return id;
    }
    make(rows, 0);
    if (opt.ccp_alpha > 0) prune(nodes, W, opt.ccp_alpha);
    return nodes;
  }
  function prune(nodes, W, alpha) {
    // Weakest-link pruning: repeatedly turn into a leaf the node whose
    // subtree gives the least impurity reduction per extra leaf, while that is <= alpha.
    for (;;) {
      const R = new Float64Array(nodes.length), leaves = new Int32Array(nodes.length);
      (function walk(i) {
        const nd = nodes[i];
        if (nd.left < 0) { R[i] = nd.w / W * nd.imp; leaves[i] = 1; return; }
        walk(nd.left); walk(nd.right);
        R[i] = R[nd.left] + R[nd.right]; leaves[i] = leaves[nd.left] + leaves[nd.right];
      })(0);
      let min = Infinity, at = -1;
      (function walk(i) {
        const nd = nodes[i];
        if (nd.left < 0) return;
        const g = (nd.w / W * nd.imp - R[i]) / (leaves[i] - 1);
        if (g < min) { min = g; at = i; }
        walk(nd.left); walk(nd.right);
      })(0);
      if (at < 0 || min > alpha) return;
      nodes[at].left = nodes[at].right = -1; nodes[at].feat = -1;
    }
  }
  function treeP(nodes, X, d, r) { let i = 0; while (nodes[i].left >= 0) i = X[r * d + nodes[i].feat] <= nodes[i].thr ? nodes[i].left : nodes[i].right; return nodes[i].p; }
  function treeShape(nodes, maxDepth = 3) {
    // a small copy of the top of the tree, for the monitor's drawing
    const out = (i, depth) => {
      const nd = nodes[i];
      const o = { feat: nd.feat, thr: nd.thr, p: nd.p, n: nd.n };
      if (nd.left >= 0 && depth < maxDepth) { o.l = out(nd.left, depth + 1); o.r = out(nd.right, depth + 1); }
      else if (nd.left >= 0) o.more = true;
      return o;
    };
    let leaves = 0, depth = 0;
    (function walk(i, dd) { const nd = nodes[i]; depth = Math.max(depth, dd); if (nd.left < 0) leaves++; else { walk(nd.left, dd + 1); walk(nd.right, dd + 1); } })(0, 0);
    return { top: out(0, 0), leaves, depth, nodes: nodes.filter((x) => x).length };
  }
  const tree = {
    fit(X, y, n, d, params, ctx) {
      const rows = Array.from({ length: n }, (_, i) => i), wts = new Float64Array(n).fill(1);
      const nodes = growTree(X, y, d, rows, wts, params, ctx.rnd, sortedOrders(X, d, n));
      if (ctx.final) ctx.report({ kind: "tree", shape: treeShape(nodes) });
      return { nodes, d };
    },
    predict(m, X, n) {
      const pred = new Int8Array(n), score = new Float64Array(n);
      for (let r = 0; r < n; r++) { score[r] = treeP(m.nodes, X, m.d, r); pred[r] = score[r] > 0.5 ? 1 : 0; }
      return { pred, score };
    },
  };

  // ------------------------------------------------------------ random forest
  // Many trees, each grown on a bootstrap sample (rows drawn with
  // replacement) and looking at only a few random features per split. Their
  // probabilities are averaged. Rows a tree never saw ("out of bag") give a
  // free, honest estimate of accuracy as the forest grows: that is the curve
  // in the monitor.
  const forest = {
    fit(X, y, n, d, params, ctx) {
      const mf = params.max_features, mtry = mf === "sqrt" ? Math.max(1, Math.floor(Math.sqrt(d))) : Math.max(1, Math.floor(mf * d));
      const trees = [], oobSum = new Float64Array(n), oobCnt = new Int32Array(n);
      const all = Array.from({ length: n }, (_, i) => i);
      const orders = sortedOrders(X, d, n);
      for (let t = 0; t < params.n_estimators; t++) {
        const wts = new Float64Array(n);
        for (let k = 0; k < n; k++) wts[Math.floor(ctx.rnd() * n)]++;
        const rows = all.filter((i) => wts[i] > 0);
        const nodes = growTree(X, y, d, rows, wts, { max_depth: params.max_depth, min_samples_leaf: params.min_samples_leaf, mtry }, ctx.rnd, orders);
        trees.push(nodes);
        if (ctx.final) {
          for (let i = 0; i < n; i++) if (!wts[i]) { oobSum[i] += treeP(nodes, X, d, i); oobCnt[i]++; }
          if (t % 5 === 4 || t === params.n_estimators - 1) {
            let right = 0, seen = 0;
            for (let i = 0; i < n; i++) if (oobCnt[i]) { seen++; if ((oobSum[i] / oobCnt[i] > 0.5 ? 1 : 0) === y[i]) right++; }
            ctx.report({ kind: "curve", name: "oob", x: t + 1, y: right / seen, note: `${t + 1} trees` });
          }
        }
        if (ctx.tick && t % 10 === 9) ctx.tick();
      }
      return { trees, d };
    },
    predict(m, X, n) {
      const pred = new Int8Array(n), score = new Float64Array(n);
      for (let r = 0; r < n; r++) { let s = 0; for (const t of m.trees) s += treeP(t, X, m.d, r); score[r] = s / m.trees.length; pred[r] = score[r] > 0.5 ? 1 : 0; }
      return { pred, score };
    },
  };

  // ------------------------------------------------------------ gradient boosting (XGBoost's method)
  // Start from the overall rate of class 1. Each round fits a small tree to
  // the current mistakes: for every row, the gradient g = p - y and the
  // curvature h = p(1-p) of the log loss. A leaf's value is -sum(g)/(sum(h)+1),
  // shrunk by the learning rate. Splits are found on 64 value bins per
  // feature (XGBoost's "hist" method), with min_child_weight = 1 and lambda = 1.
  const boosting = {
    fit(X, y, n, d, params, ctx) {
      const B = 64, edges = [], bins = new Uint8Array(n * d);
      for (let j = 0; j < d; j++) {
        const v = Array.from({ length: n }, (_, i) => X[i * d + j]).sort((a, b) => a - b);
        const e = [];
        // cut points: up to 63 distinct values at evenly spaced ranks, never the largest value
        // (a row goes left of cut b when x <= e[b], so a 0/1 feature gets the single cut 0)
        for (let b = 0; b < B - 1; b++) { const x = v[Math.floor(b * n / (B - 1))]; if (x < v[n - 1] && (!e.length || x > e[e.length - 1])) e.push(x); }
        edges.push(e);
        for (let i = 0; i < n; i++) bins[i * d + j] = binOf(e, X[i * d + j]);
      }
      const mean = y.reduce((s, v) => s + v, 0) / n, base = Math.log(mean / (1 - mean));
      const F = new Float64Array(n).fill(base), trees = [], lr = params.learning_rate, lambda = 1, mcw = 1;
      const g = new Float64Array(n), h = new Float64Array(n);
      for (let t = 0; t < params.n_estimators; t++) {
        let loss = 0;
        for (let i = 0; i < n; i++) { const p = sigmoid(F[i]); g[i] = p - y[i]; h[i] = Math.max(p * (1 - p), 1e-16); loss += y[i] ? softplus(-F[i]) : softplus(F[i]); }
        const rows = [];
        for (let i = 0; i < n; i++) if (params.subsample >= 1 || ctx.rnd() < params.subsample) rows.push(i);
        let cols = Array.from({ length: d }, (_, j) => j);
        if (params.colsample_bytree < 1) cols = shuffle(cols, ctx.rnd).slice(0, Math.max(1, Math.floor(params.colsample_bytree * d)));
        const nodes = [];
        const grow = (rs, depth) => {
          let G = 0, H = 0;
          for (const i of rs) { G += g[i]; H += h[i]; }
          const id = nodes.length;
          nodes.push({ feat: -1, bin: 0, left: -1, right: -1, value: -G / (H + lambda) * lr });
          if (depth >= params.max_depth || rs.length < 2) return id;
          let best = null;
          const parent = G * G / (H + lambda);
          for (const j of cols) {
            const gh = new Float64Array(2 * B);
            for (const i of rs) { const b = bins[i * d + j]; gh[2 * b] += g[i]; gh[2 * b + 1] += h[i]; }
            let gl = 0, hl = 0;
            for (let b = 0; b < edges[j].length; b++) {
              gl += gh[2 * b]; hl += gh[2 * b + 1];
              const gr = G - gl, hr = H - hl;
              if (hl < mcw || hr < mcw) continue;
              const gain = gl * gl / (hl + lambda) + gr * gr / (hr + lambda) - parent;
              if (gain > 1e-12 && (!best || gain > best.gain)) best = { gain, j, b };
            }
          }
          if (!best) return id;
          const L = [], R = [];
          for (const i of rs) (bins[i * d + best.j] <= best.b ? L : R).push(i);
          nodes[id].feat = best.j; nodes[id].bin = best.b; nodes[id].thr = edges[best.j][best.b];
          nodes[id].left = grow(L, depth + 1); nodes[id].right = grow(R, depth + 1);
          return id;
        };
        grow(rows, 0);
        trees.push(nodes);
        for (let i = 0; i < n; i++) F[i] += boostLeaf(nodes, bins, d, i);
        if (ctx.final && (t % 5 === 0 || t === params.n_estimators - 1)) ctx.report({ kind: "curve", name: "loss", x: t + 1, y: loss / n, note: `round ${t + 1}` });
        if (ctx.tick && t % 20 === 19) ctx.tick();
      }
      return { trees, base, edges, d };
    },
    predict(m, X, n) {
      const pred = new Int8Array(n), score = new Float64Array(n), { d } = m;
      const bins = new Uint8Array(n * d);
      for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) bins[i * d + j] = binOf(m.edges[j], X[i * d + j]);
      for (let i = 0; i < n; i++) { let F = m.base; for (const t of m.trees) F += boostLeaf(t, bins, d, i); score[i] = sigmoid(F); pred[i] = score[i] > 0.5 ? 1 : 0; }
      return { pred, score };
    },
  };
  // bin b holds the values in (edge[b-1], edge[b]]: the number of edges below x
  function binOf(e, x) { let lo = 0, hi = e.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (e[mid] < x) lo = mid + 1; else hi = mid; } return lo; }
  function boostLeaf(nodes, bins, d, i) { let k = 0; while (nodes[k].left >= 0) k = bins[i * d + nodes[k].feat] <= nodes[k].bin ? nodes[k].left : nodes[k].right; return nodes[k].value; }

  // ------------------------------------------------------------ support vector machine
  // Finds the boundary with the widest margin between the classes, allowing
  // some rows inside it (cost C). Only the rows on or inside the margin end
  // up mattering: the "support vectors". Solved with SMO as in libsvm (the
  // library scikit-learn uses): repeatedly pick the two rows that break the
  // optimality conditions most and fix them exactly, until the "gap" is below
  // 0.001 or max_iter steps have been taken.
  const svm = {
    fit(X, y, n, d, params, ctx) {
      const gamma = params.gamma === "scale" ? 1 / (d * variance(X)) : params.gamma;
      const key = `${ctx.cacheKey || ""}|${params.kernel}|${params.kernel === "rbf" ? gamma : ""}`;
      let K = ctx.cache && ctx.cache[key];
      if (!K) {
        K = new Float32Array(n * n);
        for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { const v = kern(X, i, X, j, d, params.kernel, gamma); K[i * n + j] = v; K[j * n + i] = v; }
        if (ctx.cache) { for (const k of Object.keys(ctx.cache)) delete ctx.cache[k]; ctx.cache[key] = K; }
      }
      const C = params.C, s = Int8Array.from(y, (v) => (v ? 1 : -1));
      const a = new Float64Array(n), G = new Float64Array(n).fill(-1), TAU = 1e-12, eps = 1e-3;
      let it = 0, gap = Infinity;
      for (; it < ctx.maxIter; it++) {
        // ---- choose i (most violating) and j (largest second-order gain), libsvm's WSS 2
        let Gmax = -Infinity, i = -1;
        for (let t = 0; t < n; t++) {
          if (s[t] === 1) { if (a[t] < C && -G[t] >= Gmax) { Gmax = -G[t]; i = t; } }
          else if (a[t] > 0 && G[t] >= Gmax) { Gmax = G[t]; i = t; }
        }
        let Gmax2 = -Infinity, j = -1, best = Infinity;
        for (let t = 0; t < n; t++) {
          let diff;
          if (s[t] === 1) { if (!(a[t] > 0)) continue; diff = Gmax + G[t]; if (G[t] >= Gmax2) Gmax2 = G[t]; }
          else { if (!(a[t] < C)) continue; diff = Gmax - G[t]; if (-G[t] >= Gmax2) Gmax2 = -G[t]; }
          if (diff > 0 && i >= 0) {
            let quad = K[i * n + i] + K[t * n + t] - 2 * K[i * n + t]; if (quad <= 0) quad = TAU;
            const o = -(diff * diff) / quad;
            if (o <= best) { best = o; j = t; }
          }
        }
        gap = Gmax + Gmax2;
        if (gap < eps || i < 0 || j < 0) break;
        // ---- solve the two-variable problem exactly, keeping 0 <= a <= C
        const Qij = s[i] * s[j] * K[i * n + j], ai = a[i], aj = a[j];
        if (s[i] !== s[j]) {
          let quad = K[i * n + i] + K[j * n + j] + 2 * Qij; if (quad <= 0) quad = TAU;
          const delta = (-G[i] - G[j]) / quad, diff = a[i] - a[j];
          a[i] += delta; a[j] += delta;
          if (diff > 0) { if (a[j] < 0) { a[j] = 0; a[i] = diff; } } else if (a[i] < 0) { a[i] = 0; a[j] = -diff; }
          if (diff > 0) { if (a[i] > C) { a[i] = C; a[j] = C - diff; } } else if (a[j] > C) { a[j] = C; a[i] = C + diff; }
        } else {
          let quad = K[i * n + i] + K[j * n + j] - 2 * Qij; if (quad <= 0) quad = TAU;
          const delta = (G[i] - G[j]) / quad, sum = a[i] + a[j];
          a[i] -= delta; a[j] += delta;
          if (sum > C) { if (a[i] > C) { a[i] = C; a[j] = sum - C; } } else if (a[j] < 0) { a[j] = 0; a[i] = sum; }
          if (sum > C) { if (a[j] > C) { a[j] = C; a[i] = sum - C; } } else if (a[i] < 0) { a[i] = 0; a[j] = sum; }
        }
        const dai = a[i] - ai, daj = a[j] - aj;
        for (let t = 0; t < n; t++) G[t] += s[t] * (s[i] * K[t * n + i] * dai + s[j] * K[t * n + j] * daj);
        if (ctx.final && it % 200 === 0) ctx.report({ kind: "curve", name: "gap", x: it, y: gap, note: `step ${it}: ${countSV(a)} support vectors` });
        if (ctx.tick && it % 2000 === 1999) ctx.tick();
      }
      // ---- the offset (libsvm's calculate_rho)
      let ub = Infinity, lb = -Infinity, sum = 0, free = 0;
      for (let t = 0; t < n; t++) {
        const yG = s[t] * G[t];
        if (a[t] >= C) { if (s[t] === -1) ub = Math.min(ub, yG); else lb = Math.max(lb, yG); }
        else if (a[t] <= 0) { if (s[t] === 1) ub = Math.min(ub, yG); else lb = Math.max(lb, yG); }
        else { free++; sum += yG; }
      }
      const rho = free ? sum / free : (ub + lb) / 2;
      const sv = [];
      for (let t = 0; t < n; t++) if (a[t] > 0) sv.push(t);
      const svX = new Float64Array(sv.length * d), coef = new Float64Array(sv.length);
      sv.forEach((t, k) => { coef[k] = a[t] * s[t]; for (let q = 0; q < d; q++) svX[k * d + q] = X[t * d + q]; });
      if (ctx.final) ctx.report({ kind: "svm", sv: sv.length, n, iterations: it, gap, converged: gap < eps, bounded: sv.filter((t) => a[t] >= C).length });
      return { svX, coef, rho, gamma, kernel: params.kernel, d, iterations: it, converged: gap < eps };
    },
    predict(m, X, n) {
      const pred = new Int8Array(n), score = new Float64Array(n), nsv = m.coef.length;
      for (let r = 0; r < n; r++) {
        let f = -m.rho;
        for (let k = 0; k < nsv; k++) f += m.coef[k] * kern(m.svX, k, X, r, m.d, m.kernel, m.gamma);
        score[r] = f; pred[r] = f > 0 ? 1 : 0;
      }
      return { pred, score };
    },
  };
  function kern(A, i, B, j, d, kind, gamma) {
    let s = 0;
    if (kind === "linear") { for (let q = 0; q < d; q++) s += A[i * d + q] * B[j * d + q]; return s; }
    for (let q = 0; q < d; q++) { const t = A[i * d + q] - B[j * d + q]; s += t * t; }
    return Math.exp(-gamma * s);
  }
  function variance(X) { let m = 0; for (const v of X) m += v; m /= X.length; let s = 0; for (const v of X) s += (v - m) ** 2; return s / X.length || 1; }
  const countSV = (a) => { let c = 0; for (const v of a) if (v > 0) c++; return c; };

  const METHODS = {
    logistic_regression: { scale: true, ...logistic },
    knn: { scale: true, ...knn },
    svm: { scale: true, ...svm },
    decision_tree: { scale: false, ...tree },
    random_forest: { scale: false, ...forest },
    gradient_boosting: { scale: false, ...boosting },
  };

  // ------------------------------------------------------------ the search (RandomizedSearchCV)
  // Every combination of the grid, shuffled with the seed; the first
  // `budget` are tried (all of them if the grid is smaller).
  function candidates(grid, budget, rnd) {
    let all = [{}];
    for (const [k, vals] of Object.entries(grid)) all = all.flatMap((c) => vals.map((v) => ({ ...c, [k]: v })));
    return shuffle(all, rnd).slice(0, Math.min(budget, all.length));
  }
  const take = (X, d, rows) => { const out = new Float64Array(rows.length * d); rows.forEach((i, r) => out.set(X.subarray(i * d, i * d + d), r * d)); return out; };

  return { rng, shuffle, stratifiedSplit, stratifiedFolds, fitPrep, applyPrep, metric, auc, METHODS, candidates, take, treeShape };
}

if (typeof module !== "undefined" && module.exports) module.exports = ML();
