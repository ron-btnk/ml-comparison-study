/* Medical: does this patient have heart disease?

   Two modes
     Real patient    one of the patients the models never saw (the test part).
                     The file says what the truth was, so every answer can be
                     marked right or wrong. "Guess first" hides the truth and the
                     models' answers until you have made your own call.
     Custom patient  any values you like. There is no truth to check against;
                     use it to see how each model reacts to a change.

   Objective checks
     - each model's answer on the current real patient: right or wrong
     - every unseen patient at once: a grid of right/wrong per model, and the
       usual scores (accuracy, recall = share of sick patients found, ...),
       next to the study's own numbers from its 5-seed run */

(function () {
  "use strict";
  const { el, panel, seg, col, alpha, canvas, text, MONO, pct } = U;

  function mount(host, P) {
    const N = P.cases.y.length, F = P.features.length;
    const V = {
      key: "med", features: P.features, classes: P.classes,
      short: (j) => P.labels[P.features[j]] || P.features[j],
      colour: (c) => (c ? col("c-neg") : col("c-pos")),
      value: (v) => v.toFixed(2),
      tick: (j, v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2)),
    };
    // short names for one-hot columns, e.g. "Chest pain: asymptomatic"
    P.controls.forEach((ct) => { if (ct.kind === "onehot") ct.options.forEach((o) => (P.labels[P.features[o.col]] = `${ct.label}: ${o.label}`)); });
    const median = () => { const x = new Array(F).fill(0); P.controls.forEach((ct) => { if (ct.kind === "number") x[ct.col] = ct.median; else if (ct.kind === "select") x[ct.col] = ct.options[0].value; else x[ct.options[0].col] = 1; }); return x; };

    const st = { mode: "real", i: 0, x: P.cases.X[0].slice(), guess: false, guessed: null, sel: "logistic_regression",
      ax: 0, ay: 1, whatIf: P.controls.find((c) => c.name === "thalach") ? P.features.indexOf("thalach") : P.controls.find((c) => c.kind === "number").col,
      you: { right: 0, total: 0 } };
    const knnM = P.models.find((m) => m.type === "knn");
    if (knnM) { st.ax = P.features.indexOf("thalach"); st.ay = P.features.indexOf("oldpeak"); if (st.ax < 0) st.ax = 0; if (st.ay < 0) st.ay = 1; }

    // ------------------------------------------------------------ layout
    const modeSeg = seg([{ value: "real", label: "Real patient (unseen)" }, { value: "custom", label: "Custom patient" }], st.mode, (v) => setMode(v));
    const navLabel = el("span", { class: "mono" });
    const nav = el("span", { class: "nav" }, el("button", { onclick: () => load(st.i - 1), title: "previous" }, "◀"), navLabel,
      el("button", { onclick: () => load(st.i + 1), title: "next" }, "▶"), el("button", { onclick: () => load(Math.floor(Math.random() * N)) }, "Random"));
    const guessBox = el("input", { type: "checkbox", onchange: (e) => { st.guess = e.target.checked; st.guessed = null; render(); } });
    const guessLabel = el("label", { class: "check" }, guessBox, "Let me guess first");
    const truthBar = el("div", { class: "truth" });
    const form = el("div", { class: "form" });
    const verdicts = el("div", { class: "verdicts" });
    const consensus = el("div", { class: "consensus" });
    const insideTitle = el("span"), insideCanvas = el("canvas"), insideWhy = el("p", { class: "why" }), axes = el("div", { class: "axes small" });
    const whatIfSel = el("select", { onchange: (e) => { st.whatIf = +e.target.value; drawWhatIf(); } },
      ...P.controls.filter((c) => c.kind === "number").map((c) => el("option", { value: c.col, selected: c.col === st.whatIf }, c.label)));
    const whatIf = el("canvas", { class: "whatif", title: "Click to set this value" });
    whatIf.addEventListener("click", (e) => {
      const ct = P.controls.find((c) => c.col === st.whatIf), r = whatIf.getBoundingClientRect(), f = (e.clientX - r.left - 46) / (r.width - 46 - 150);
      if (f < 0 || f > 1) return;
      const v = ct.min + f * (ct.max - ct.min); setValue(ct.col, ct.step >= 1 ? Math.round(v) : +v.toFixed(2));
    });
    const insidePanel = panel("Inside", "", axes, insideCanvas, insideWhy);
    insidePanel.querySelector("h3").replaceChildren("Inside: ", insideTitle);

    host.append(
      el("p", { class: "lead" }, "A patient arrives with 13 measurements from a cardiology work-up. Six models trained on ", el("b", {}, `${P.n_train} other patients`),
        " each decide: heart disease or not? Step through real patients the models never saw and check every answer against what the file says, or build your own patient."),
      el("div", { class: "toolbar" }, modeSeg, nav, guessLabel),
      truthBar,
      el("div", { class: "three" },
        panel("Patient", "change anything: the answers update", form),
        panel("The six models", "bar = probability of heart disease, line = 50%", consensus, verdicts),
        insidePanel),
      panel("What if one value changed?", "every model's answer as one measurement moves; click the chart to set it",
        el("div", { class: "toolbar" }, "Measurement: ", whatIfSel), whatIf),
      checkPanel());

    // ------------------------------------------------------------ form
    const inputs = [];
    for (const ct of P.controls) {
      let input, show = el("span", { class: "val mono" });
      if (ct.kind === "number") {
        const range = el("input", { type: "range", min: ct.min, max: ct.max, step: ct.step });
        const box = el("input", { type: "number", min: ct.min, max: ct.max, step: ct.step, class: "mono" });
        range.oninput = () => setValue(ct.col, +range.value);
        box.onchange = () => setValue(ct.col, +box.value);
        input = el("div", { class: "num" }, range, box, el("span", { class: "muted" }, ct.unit || ""));
        inputs.push({ ct, sync: (x) => { const v = x[ct.col]; range.value = v ?? ct.median; box.value = v === null ? "" : v; box.placeholder = v === null ? "missing" : ""; } });
      } else if (ct.kind === "select") {
        input = el("select", { onchange: (e) => setValue(ct.col, +e.target.value) }, ...ct.options.map((o) => el("option", { value: o.value }, o.label)));
        inputs.push({ ct, sync: (x) => (input.value = x[ct.col]) });
      } else {
        input = el("select", { onchange: (e) => { const x = st.x.slice(); ct.options.forEach((o) => (x[o.col] = 0)); if (e.target.value !== "") x[+e.target.value] = 1; change(x); } },
          ...ct.options.map((o) => el("option", { value: o.col }, o.label)), el("option", { value: "" }, "unknown (not recorded)"));
        inputs.push({ ct, sync: (x) => { const on = ct.options.find((o) => x[o.col] === 1); input.value = on ? on.col : ""; } });
      }
      form.append(el("label", { class: "field" }, el("span", {}, ct.label), input, show));
    }
    function setValue(col_, v) { const x = st.x.slice(); x[col_] = v; change(x); }
    function change(x) {
      st.x = x;
      if (st.mode === "real") { st.mode = "custom"; st.from = st.i; modeSeg.set("custom"); }
      schedule();
    }
    const schedule = U.perFrame(render);

    function setMode(m) {
      st.mode = m;
      if (m === "real") load(st.i); else { st.from = null; st.x = median(); render(); }
    }
    function load(i) { st.i = (i + N) % N; st.x = P.cases.X[st.i].slice(); st.mode = "real"; st.guessed = null; modeSeg.set("real"); render(); }

    // ------------------------------------------------------------ answers
    function render() {
      inputs.forEach((inp) => inp.sync(st.x));
      const real = st.mode === "real", truth = real ? P.cases.y[st.i] : null, hide = real && st.guess && st.guessed === null;
      nav.hidden = !real; guessLabel.hidden = !real;
      navLabel.textContent = `patient ${st.i + 1} of ${N}  (file row ${P.cases.id[st.i]})`;
      truthBar.className = "truth " + (real ? (hide ? "pending" : truth ? "sick" : "well") : "custom");
      truthBar.replaceChildren();
      if (!real) truthBar.append(el("b", {}, "Custom patient"), st.from !== null && st.from !== undefined ? ` · started from real patient ${st.from + 1}, then changed` : "", " · there is no true answer to check against.");
      else if (hide) truthBar.append(el("b", {}, "Your call first: "),
        el("button", { onclick: () => guess(0) }, "No heart disease"), el("button", { onclick: () => guess(1) }, "Heart disease"),
        el("span", { class: "muted" }, `  your score so far: ${st.you.right}/${st.you.total}`));
      else {
        truthBar.append(el("b", {}, "What the file says: "), el("span", { class: "tag " + (truth ? "bad" : "ok") }, P.classes[truth]));
        if (st.guessed !== null) truthBar.append(`  ·  you said ${P.classes[st.guessed]} `, el("b", { class: st.guessed === truth ? "ok" : "bad" }, st.guessed === truth ? "✓" : "✗"), el("span", { class: "muted" }, `  (your score: ${st.you.right}/${st.you.total})`));
      }
      const outs = P.models.map((m) => Engine.predict(m, st.x));
      const sick = outs.filter((o) => o.cls === 1).length;
      consensus.textContent = hide ? "Answers hidden until you guess." : `${sick} of ${outs.length} models say heart disease.`;
      verdicts.replaceChildren(...outs.map((o, k) => {
        const m = P.models[k], p = o.proba ? o.proba[1] : null;
        const mark = real && !hide ? el("b", { class: o.cls === truth ? "ok" : "bad" }, o.cls === truth ? "✓" : "✗") : "";
        const meter = el("div", { class: "meter" }, el("i", { style: { width: hide ? "0" : ((p ?? o.cls) * 100).toFixed(1) + "%", background: col(o.cls ? "c-neg" : "c-pos") } }), el("s"));
        return el("button", { class: "verdict-row" + (m.name === st.sel ? " on" : ""), onclick: () => { st.sel = m.name; render(); } },
          el("span", { class: "nm" }, m.title), el("span", { class: "ans" }, hide ? "?" : P.classes[o.cls], " ", mark), meter,
          el("span", { class: "muted mono" }, hide ? "" : p === null ? "no %" : pct(p, 0)));
      }));
      const k = P.models.findIndex((m) => m.name === st.sel), m = P.models[k];
      insideTitle.textContent = m.title + (hide ? " (hidden until you guess)" : "");
      insidePanel.note.textContent = typeof m.params === "string" ? m.params : Object.entries(m.params).map(([a, b]) => `${a}=${typeof b === "number" ? +b.toPrecision(3) : b}`).join(", ");
      axes.replaceChildren();
      if (m.type === "knn") {
        const mk = (key) => el("select", { onchange: (e) => { st[key] = +e.target.value; render(); } }, ...P.features.map((f, j) => el("option", { value: j, selected: st[key] === j }, V.short(j))));
        axes.append("Scatter axes: ", mk("ax"), " × ", mk("ay"));
      }
      insideCanvas.style.visibility = hide ? "hidden" : "";
      Viz.inside(insideCanvas, V, m, outs[k], { ax: st.ax, ay: st.ay, height: 260 });
      insideWhy.textContent = hide ? "" : Viz.why(V, m, outs[k]);
      whatIfSoon();
    }
    function guess(g) { st.guessed = g; st.you.total++; if (g === P.cases.y[st.i]) st.you.right++; render(); }

    const whatIfSoon = U.debounce(() => drawWhatIf(), 90);   // ~250 model calls: redraw when the slider rests
    function drawWhatIf() {
      const hide = st.mode === "real" && st.guess && st.guessed === null;
      const ct = P.controls.find((c) => c.col === st.whatIf), steps = 48;
      const { c, w, h } = canvas(whatIf, 230), pad = { l: 46, r: 150, t: 12, b: 36 };
      const X = (v) => pad.l + ((v - ct.min) / (ct.max - ct.min)) * (w - pad.l - pad.r), Y = (p) => pad.t + (1 - p) * (h - pad.t - pad.b);
      c.fillStyle = col("neutral-bg"); c.fillRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
      for (const p of [0, 0.25, 0.5, 0.75, 1]) { c.strokeStyle = p === 0.5 ? col("axis") : col("hairline"); c.beginPath(); c.moveTo(pad.l, Y(p)); c.lineTo(w - pad.r, Y(p)); c.stroke(); text(c, Math.round(p * 100) + "%", pad.l - 6, Y(p), col("muted"), "right", MONO); }
      for (const v of U.niceTicks(ct.min, ct.max, 5)) text(c, String(v), X(v), h - 28, col("muted"), "center", MONO);
      text(c, `${ct.label}${ct.unit ? " (" + ct.unit + ")" : ""} →`, w - pad.r, h - 16, col("ink-2"), "right");
      text(c, "probability of heart disease ↑", pad.l + 4, pad.t + 8, col("ink-2"));
      if (hide) { text(c, "hidden until you guess", (w - pad.r + pad.l) / 2, h / 2, col("muted"), "center"); return; }
      const palette = ["#2f8fd8", "#8b5cf6", "#e08a00", "#16a34a", "#db2777", "#0891b2"], labels = [];
      P.models.forEach((m, k) => {
        c.strokeStyle = palette[k % palette.length]; c.lineWidth = m.name === st.sel ? 2.6 : 1.3; c.globalAlpha = m.name === st.sel ? 1 : 0.75;
        c.beginPath(); let last = 0;
        for (let s = 0; s <= steps; s++) {
          const v = ct.min + ((ct.max - ct.min) * s) / steps, x = st.x.slice(); x[ct.col] = v;
          const o = Engine.predict(m, x), p = o.proba ? o.proba[1] : o.lean; last = p;
          s ? c.lineTo(X(v), Y(p)) : c.moveTo(X(v), Y(p));
        }
        c.stroke(); c.globalAlpha = 1;
        labels.push({ y: Y(last), t: m.title + (m.type === "svm" ? " (lean*)" : ""), c: palette[k % palette.length] });
      });
      U.spread(labels, 13, pad.t + 4, h - pad.b).forEach((l) => text(c, l.t, w - pad.r + 6, l.ly, l.c));
      const cur = st.x[ct.col] ?? ct.median;
      c.strokeStyle = col("ink"); c.setLineDash([4, 3]); c.beginPath(); c.moveTo(X(cur), pad.t); c.lineTo(X(cur), h - pad.b); c.stroke(); c.setLineDash([]);
      text(c, "this patient", X(cur) + 4, pad.t + 6, col("ink"));
      if (P.models.some((m) => m.type === "svm")) text(c, "*SVM: no probability; its line shows how far it leans (margin squashed to 0-100%), 50% = its boundary", pad.l, h - 4, col("muted"), "left");
    }

    // ------------------------------------------------------------ every unseen patient
    function checkPanel() {
      const outs = P.models.map((m) => P.cases.X.map((x) => Engine.predict(m, x)));
      const y = P.cases.y, pos = y.filter((v) => v === 1).length, neg = N - pos;
      const rows = P.models.map((m, k) => {
        const o = outs[k], tp = o.filter((r, i) => r.cls === 1 && y[i] === 1).length, tn = o.filter((r, i) => r.cls === 0 && y[i] === 0).length;
        return { m, acc: (tp + tn) / N, recall: tp / pos, spec: tn / neg, missed: pos - tp, alarms: neg - tn };
      });
      const majority = { acc: Math.max(pos, neg) / N, recall: pos > neg ? 1 : 0 };
      const study = P.study && P.study.models;
      const table = el("table", { class: "grid-table" },
        el("thead", {}, el("tr", {}, ...["Model", "Accuracy", "Recall (sick found)", "Specificity (healthy cleared)", "Sick patients missed", "False alarms", "Study recall (5 seeds)", "Study ROC-AUC"].map((t) => el("th", {}, t)))),
        el("tbody", {}, ...rows.map((r) => el("tr", {}, el("td", {}, r.m.title),
          el("td", { class: "mono" }, pct(r.acc)), el("td", {}, el("span", { class: "hbar" }, el("i", { style: { width: (r.recall * 100) + "%" } })), el("span", { class: "mono" }, pct(r.recall))),
          el("td", { class: "mono" }, pct(r.spec)), el("td", { class: "mono" }, `${r.missed} of ${pos}`), el("td", { class: "mono" }, `${r.alarms} of ${neg}`),
          el("td", { class: "mono" }, study && study[r.m.name] && study[r.m.name].recall ? `${pct(study[r.m.name].recall[0])} ± ${pct(study[r.m.name].recall[1])}` : "–"),
          el("td", { class: "mono" }, study && study[r.m.name] && study[r.m.name].roc_auc ? `${study[r.m.name].roc_auc[0].toFixed(3)} ± ${study[r.m.name].roc_auc[1].toFixed(3)}` : "–"))),
          el("tr", { class: "ref" }, el("td", {}, "Baseline: always the most common answer"), el("td", { class: "mono" }, pct(majority.acc)), el("td", { class: "mono" }, pct(majority.recall)), el("td", {}, ""), el("td", {}, ""), el("td", {}, ""), el("td", {}, ""), el("td", {}, ""))));
      // the grid: one column per patient, one row per model
      const grid = el("canvas", { class: "patient-grid", title: "Click a column to open that patient" });
      const drawGrid = () => {
        const cell = Math.max(6, Math.min(14, Math.floor((grid.parentNode.clientWidth - 140) / N)));
        const { c } = canvas(grid, 22 + (P.models.length + 1) * (cell + 3));
        text(c, "truth", 132, 10 + cell / 2, col("ink-2"), "right");
        y.forEach((v, i) => { c.fillStyle = v ? col("c-neg") : col("c-pos"); c.fillRect(140 + i * cell, 10, cell - 1, cell); });
        P.models.forEach((m, k) => {
          const yy = 10 + (k + 1) * (cell + 3);
          text(c, m.title, 132, yy + cell / 2, col("ink"), "right");
          outs[k].forEach((o, i) => { c.fillStyle = o.cls === y[i] ? alpha(col("good"), 0.75) : col("bad"); c.fillRect(140 + i * cell, yy, cell - 1, cell); });
        });
        grid.onclick = (e) => { const r = grid.getBoundingClientRect(), i = Math.floor((e.clientX - r.left - 140) / cell); if (i >= 0 && i < N) { load(i); host.scrollIntoView({ behavior: "smooth" }); } };
      };
      requestAnimationFrame(drawGrid);
      U.onTheme(drawGrid);
      return panel(`Check: all ${N} unseen patients`, "computed here, in your browser",
        el("p", {}, "Top row: the truth (", el("span", { class: "swatch", style: { background: col("c-neg") } }), " heart disease, ", el("span", { class: "swatch", style: { background: col("c-pos") } }),
          " none). Below: each model, ", el("span", { class: "swatch", style: { background: col("good") } }), " right, ", el("span", { class: "swatch", style: { background: col("bad") } }), " wrong. Columns where several models are wrong are the hard patients. Click any column to open that patient."),
        grid, table,
        el("p", { class: "muted small" }, `One split of ${N} patients, so a difference of a few patients is luck. The study's columns average 5 different splits and decide with a significance test; tuned on F1, ranked by ROC-AUC (DECISIONS.md). ${P.study ? "Source: " + P.study.file : ""}`));
    }

    load(0);
  }

  window.Medical = { mount };
})();
