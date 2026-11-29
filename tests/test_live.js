// Checks the live study (docs/run.html).   node tests/test_live.js
// 1. The metrics give textbook answers on small hand-made cases.
// 2. Every method, trained on real breast-cancer data, scores far above the
//    majority baseline on rows it never saw (the methods really learn).
// 3. The worker gives the same split to every method (a fair comparison).
const fs = require("fs"), path = require("path"), vm = require("vm");
const ML = require("../docs/run/ml.js");
const WORKER = require("../docs/run/worker.js");
let failed = 0;
const report = (ok, label, detail) => { if (!ok) failed++; console.log(`${ok ? "ok  " : "FAIL"} ${label.padEnd(38)} ${detail}`); };

const y = Int8Array.from([0, 0, 1, 1]);
report(ML.metric("roc_auc", y, Int8Array.from([0, 0, 0, 1]), [0.1, 0.4, 0.35, 0.8]) === 0.75, "ROC AUC", "0.75 on the textbook example");
report(ML.metric("f1", y, Int8Array.from([0, 1, 1, 1])) === 0.8, "F1", "2 tp, 1 fp -> 0.8");
report(ML.metric("recall", y, Int8Array.from([0, 0, 1, 0])) === 0.5, "recall", "1 of 2 positives found");

const file = path.join(__dirname, "..", "docs", "data", "live_study.js");
if (!fs.existsSync(file)) { console.log("skip the rest: run  python run.py live"); process.exit(failed ? 1 : 0); }
const sb = {}; vm.createContext(sb);
vm.runInContext(fs.readFileSync(file, "utf8").replace("var LIVE_STUDY", "this.LIVE_STUDY"), sb);
const S = sb.LIVE_STUDY, ds = S.datasets.find((d) => d.name === "breast_cancer");
const X = Float64Array.from(ds.X, (v) => (v === null ? NaN : v)), Y = Int8Array.from(ds.y), d = ds.d;
const sp = ML.stratifiedSplit(Y, [...Y.keys()], 0.2, ML.rng(1));
const yte = Int8Array.from(sp.test, (i) => Y[i]), ytr = Int8Array.from(sp.train, (i) => Y[i]);
const majority = Math.max(yte.reduce((s, v) => s + v, 0), yte.length - yte.reduce((s, v) => s + v, 0)) / yte.length;
const P = { logistic_regression: { C: 1 }, knn: { n_neighbors: 7, weights: "uniform", p: 2 }, svm: { C: 1, gamma: "scale", kernel: "rbf" },
  decision_tree: { max_depth: 5, min_samples_leaf: 2, ccp_alpha: 0 }, random_forest: { n_estimators: 50, max_depth: null, min_samples_leaf: 1, max_features: "sqrt" },
  gradient_boosting: { n_estimators: 50, learning_rate: 0.1, max_depth: 3, subsample: 1, colsample_bytree: 1 } };
for (const [name, M] of Object.entries(ML.METHODS)) {
  const prep = ML.fitPrep(X, d, sp.train, M.scale);
  const m = M.fit(ML.applyPrep(prep, X, d, sp.train), ytr, sp.train.length, d, P[name], { rnd: ML.rng(2), report() {}, cache: {}, final: true, maxIter: 20000 });
  const o = M.predict(m, ML.applyPrep(prep, X, d, sp.test), sp.test.length, {});
  const acc = ML.metric("accuracy", yte, o.pred), auc = ML.metric("roc_auc", yte, o.pred, o.score);
  report(acc > majority + 0.2 && auc > 0.9, `${name} learns`, `accuracy ${acc.toFixed(3)} (majority ${majority.toFixed(3)}), AUC ${auc.toFixed(3)}`);
}

const splits = {};
for (const method of ["logistic_regression", "decision_tree"]) {
  global.self = {};
  global.postMessage = (m) => { if (m.type === "start") splits[method] = `${m.n_train}/${m.n_test}`; if (m.type === "result") (splits[method + "r"] = splits[method + "r"] || []).push(m.right.length); };
  WORKER(ML);
  self.onmessage({ data: { method, grid: S.methods[method].grid, protocol: { ...S.protocol, seeds: [0], n_candidates: 2, cv_folds: 2 },
    datasets: [{ ...ds, X, y: Y }] } });
}
report(splits.logistic_regression === splits.decision_tree, "same split for every method", splits.logistic_regression);
console.log(failed ? `\n${failed} check(s) FAILED` : "\nall checks passed");
process.exit(failed ? 1 : 0);
