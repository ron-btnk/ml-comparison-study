/* One method's part of the live study, run inside a Web Worker.

   The page starts six workers, one per method. Each receives the datasets
   and the protocol and does exactly what mlstudy/evaluate.py does for its
   method, then reports every step back to the page:

     for each dataset, for each seed:
       1. split          80% train / 20% test, stratified. The split depends
                         only on (dataset, seed), so all six methods get the
                         SAME rows, as in the Python study.
       2. search         try `n_candidates` settings from the method's grid,
                         each scored by k-fold cross-validation on the TRAIN
                         rows only (the test rows stay unseen)
       3. final fit      the best setting, retrained on all train rows; this
                         is where the "inside" view comes from
       4. test           score it once on the test rows

   Like ML(), this is a single function so the page can build the worker
   from its text (works from file:// too). */

function WORKER_MAIN(ML) {
  "use strict";
  // Same seeds as the page (which computes the baselines on the same splits).
  const hash = (s) => { let h = 2166136261; for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return h >>> 0; };
  const splitSeed = (ds, seed) => (hash(ds) ^ Math.imul(seed + 1, 2654435761)) >>> 0;

  let lastPost = 0;
  const post = (m) => postMessage(m);
  const throttled = (m) => { const t = Date.now(); if (t - lastPost > 60) { lastPost = t; post(m); } };

  self.onmessage = (e) => {
    const { method, grid, datasets, protocol } = e.data;
    const M = ML.METHODS[method];
    const P = protocol;
    // fits in total, for the progress bar
    let total = 0, done = 0;
    for (const ds of datasets) total += P.seeds.length * (ML.candidates(grid, P.n_candidates, ML.rng(0)).length * P.cv_folds + 1);
    const t0 = Date.now();
    const progress = () => throttled({ type: "progress", done, total, seconds: (Date.now() - t0) / 1000 });

    for (const ds of datasets) {
      const X = ds.X, y = ds.y, d = ds.d, all = Array.from({ length: ds.n }, (_, i) => i);
      for (const seed of P.seeds) {
        const ts = Date.now();
        const split = ML.stratifiedSplit(y, all, P.test_size, ML.rng(splitSeed(ds.name, seed)));
        const folds = ML.stratifiedFolds(y, split.train, P.cv_folds, ML.rng(splitSeed(ds.name, seed) + 1));
        const cands = ML.candidates(grid, P.n_candidates, ML.rng(seed + 101));
        post({ type: "start", dataset: ds.name, seed, n_train: split.train.length, n_test: split.test.length, candidates: cands, folds: P.cv_folds });

        // ---- 2. search: every candidate on every fold
        const scores = cands.map(() => []);
        // Candidates that share a neighbour list (KNN) or a kernel (SVM) run one after another, so it is computed once.
        const key = (c) => (method === "knn" ? `p${c.p}` : method === "svm" ? `${c.kernel}|${c.gamma}` : "");
        const order = cands.map((c, i) => i).sort((a, b) => key(cands[a]).localeCompare(key(cands[b])));
        for (let f = 0; f < folds.length; f++) {
          const { train, val } = folds[f];
          const prep = ML.fitPrep(X, d, train, M.scale);
          const Xtr = ML.applyPrep(prep, X, d, train), Xva = ML.applyPrep(prep, X, d, val);
          const ytr = Int8Array.from(train, (i) => y[i]), yva = Int8Array.from(val, (i) => y[i]);
          const ctx = { rnd: null, report: () => {}, cache: {}, cacheKey: `f${f}`, final: false, maxIter: P.svm_max_iter, tick: progress };
          for (const c of order) {
            ctx.rnd = ML.rng(seed * 1000 + c * 31 + f);
            post({ type: "fitting", dataset: ds.name, seed, fold: f, candidate: c });
            let s = NaN;
            const tf = Date.now();
            try {
              const model = M.fit(Xtr, ytr, train.length, d, cands[c], ctx);
              const out = M.predict(model, Xva, val.length, ctx);
              s = ML.metric(ds.tune_on, yva, out.pred, out.score);
            } catch (err) { post({ type: "log", text: `${ds.name} seed ${seed}: setting ${c + 1} failed (${err.message}), scored as missing` }); }
            scores[c][f] = s;
            done++;
            post({ type: "cv", dataset: ds.name, seed, candidate: c, fold: f, score: s, ms: Date.now() - tf, done, total });
            progress();
          }
        }
        // ---- best setting = highest mean cross-validated score (first one wins a tie)
        const mean = scores.map((s) => { const v = s.filter((x) => Number.isFinite(x)); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN; });
        let best = -1;
        mean.forEach((m, i) => { if (Number.isFinite(m) && (best < 0 || m > mean[best])) best = i; });
        post({ type: "best", dataset: ds.name, seed, candidate: best, params: cands[best], cv: mean[best] });

        // ---- 3. final fit on all train rows, reporting what happens inside
        const prep = ML.fitPrep(X, d, split.train, M.scale);
        const Xtr = ML.applyPrep(prep, X, d, split.train), Xte = ML.applyPrep(prep, X, d, split.test);
        const ytr = Int8Array.from(split.train, (i) => y[i]), yte = Int8Array.from(split.test, (i) => y[i]);
        const report = (ev) => post({ type: "inside", dataset: ds.name, seed, ...ev });
        post({ type: "final", dataset: ds.name, seed, params: cands[best] });
        const model = M.fit(Xtr, ytr, split.train.length, d, cands[best],
          { rnd: ML.rng(seed * 7 + 3), report, cache: null, final: true, maxIter: P.svm_max_iter, tick: progress });
        done++;
        // ---- 4. test, once
        const out = M.predict(model, Xte, split.test.length, {});
        const metrics = {};
        for (const m of new Set([...ds.metrics, ds.tune_on, "accuracy"])) metrics[m] = ML.metric(m, yte, out.pred, out.score);
        // a few test rows with the model's answer, for the monitor's "test" strip
        const right = Array.from(out.pred, (p, i) => (p === yte[i] ? 1 : 0));
        const tf = Date.now() - ts;
        post({ type: "result", dataset: ds.name, seed, params: cands[best], cv: mean[best], metrics, right,
          seconds: tf / 1000, y: Array.from(yte), score: Array.from(out.score), pred: Array.from(out.pred) });
        progress();
      }
    }
    post({ type: "done", seconds: (Date.now() - t0) / 1000 });
  };
}

if (typeof module !== "undefined" && module.exports) module.exports = WORKER_MAIN;
