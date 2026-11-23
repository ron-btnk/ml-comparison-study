/* The "what if?" lab, used for medical, house prices and markets.

   Left:   one slider per measurement. "Real unseen case" loads a row from the
           TEST part (the models never saw it) and shows what really happened.
   Middle: every model's answer to the current case, side by side.
   Right:  inside the selected model (viz.js) and a sentence saying why.
   Below:  "Test on all unseen cases": every model answers every test row
           in the browser, and the scoreboard shows who is best at this task. */

(function () {
  "use strict";
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]);

  const INTRO = {
    medical: `A new patient arrives. Move the sliders (or load a real patient the models never saw) and watch every model
      decide: healthy or heart disease? In the study, <b>recall</b> mattered most here: missing a sick patient is the costly mistake.`,
    daytoday: `Describe a block of houses in California (1990 census) and every model estimates the median house price.
      Load a real unseen block to see how far off each one is.`,
    markets: `Each row is one asset (3 stocks, 3 currency pairs) on one date, described by its recent past. Will it be higher
      12 months later? Remember the study's warning: "always up" is a strong baseline here. Paper study only, not advice.`,
  };

  function mount(host, P) {
    const st = { x: P.features.map((f) => P.stats[f].median), sel: P.models[0].name, truth: null, ax: 0, ay: 1 };
    // KNN picture: start with the two features the linear model weighs most, if there is one
    const lin = P.models.find((m) => m.type === "linear");
    if (lin) { const w = lin.coef[0].map((v, j) => [Math.abs(v), j]).sort((a, b) => b[0] - a[0]); st.ax = w[0][1]; st.ay = w[1][1]; }

    host.innerHTML = `
      <p class="lead">${INTRO[P.key] || ""}</p>
      ${P.quick ? `<p class="banner warn">These models come from a --quick export (fewer trees). Run <code>python run.py practicals</code> for the real ones.</p>` : ""}
      <div class="lab">
        <section class="card lab-in">
          <div class="row"><button class="primary" id="lab-real">Real unseen case</button><button id="lab-reset">Typical case</button></div>
          <p class="truth small" id="lab-truth">Sliders start at the median of the training rows.</p>
          <div id="lab-sliders"></div>
        </section>
        <section class="card lab-models"><h3>Every model's answer</h3><p class="small">Click a model to look inside it.</p><div id="lab-answers"></div></section>
        <section class="card lab-inside"><h3 id="lab-title"></h3><p class="small" id="lab-params"></p>
          <div class="axes small" id="lab-axes"></div>
          <canvas id="lab-canvas"></canvas><p id="lab-why"></p></section>
      </div>
      <h2>Which model is best at this?</h2>
      <p>Every model answers all ${P.examples.y.length} unseen cases, right here in your browser.
        ${P.task === "regression" ? "Score: average error in dollars (lower is better)." : "Scores: accuracy and recall (share of the \"" + esc(P.classes[1]) + "\" cases it caught)."}
        The study's own numbers (5 seeds, tuned) are on the results page; this is one split, to see it happen.</p>
      <button id="lab-test">Test on all unseen cases</button>
      <div id="lab-board"></div>`;

    // ---------------------------------------------------------- sliders
    const sl = host.querySelector("#lab-sliders");
    P.features.forEach((f, j) => {
      const s = P.stats[f], step = s.int ? 1 : (s.max - s.min) / 200;
      sl.insertAdjacentHTML("beforeend", `<label class="slider"><span>${esc(P.labels[f])}</span>
        <input type="range" min="${s.min}" max="${s.max}" step="${step}" value="${s.median}" data-j="${j}">
        <output>${Viz.fmt(s.median, j, P)}</output></label>`);
    });
    sl.addEventListener("input", (e) => {
      const j = +e.target.dataset.j; if (Number.isNaN(j)) return;
      st.x[j] = +e.target.value; st.truth = null; update();
    });
    function syncSliders() {
      sl.querySelectorAll("input").forEach((inp) => {
        const j = +inp.dataset.j, v = st.x[j];
        inp.value = v === null ? P.stats[P.features[j]].median : v;
        inp.nextElementSibling.textContent = v === null ? "missing" : Viz.fmt(v, j, P);
      });
    }
    host.querySelector("#lab-real").onclick = () => {
      const i = Math.floor(Math.random() * P.examples.y.length);
      st.x = P.examples.X[i].slice(); st.truth = P.examples.y[i]; st.row = i; syncSliders(); update();
    };
    host.querySelector("#lab-reset").onclick = () => { st.x = P.features.map((f) => P.stats[f].median); st.truth = null; syncSliders(); update(); };

    // ---------------------------------------------------------- answers
    const answerText = (out) => (P.task === "regression" ? Viz.money(out.value, P) : P.classes[out.cls]);
    function update() {
      const outs = P.models.map((m) => Engine.predict(m, st.x));
      host.querySelector("#lab-truth").innerHTML = st.truth === null
        ? "A made-up case (from the sliders). There is no true answer to compare with."
        : `Unseen case #${st.row + 1}. What really happened: <b>${P.task === "regression" ? Viz.money(st.truth, P) : esc(P.classes[st.truth])}</b>`;
      const box = host.querySelector("#lab-answers");
      let lo = Infinity, hi = -Infinity;
      if (P.task === "regression") { outs.forEach((o) => { lo = Math.min(lo, o.value); hi = Math.max(hi, o.value); }); if (st.truth !== null) { lo = Math.min(lo, st.truth); hi = Math.max(hi, st.truth); } lo = Math.min(lo, P.stats ? lo : lo); }
      box.innerHTML = outs.map((o, i) => {
        const m = P.models[i], right = st.truth === null ? "" : P.task === "regression"
          ? `<em class="small">off by ${Viz.money(Math.abs(o.value - st.truth), P)}</em>`
          : o.cls === st.truth ? `<b class="ok">✓</b>` : `<b class="bad">✗</b>`;
        let bar;
        if (P.task === "regression") {
          const pct = (100 * (o.value - Math.min(0, lo))) / (hi - Math.min(0, lo) || 1);
          bar = `<i style="width:${pct}%;background:var(--model)"></i>`;
        } else if (o.proba) {
          bar = `<i style="width:${(o.proba[1] * 100).toFixed(1)}%;background:${Viz.classColour(P, 1)}"></i><i style="width:${(o.proba[0] * 100).toFixed(1)}%;background:${Viz.classColour(P, 0)};opacity:.35"></i>`;
        } else bar = `<i style="width:100%;background:${Viz.classColour(P, o.cls)};opacity:.7"></i>`;
        const conf = P.task === "regression" ? "" : o.proba ? `${(o.proba[o.cls] * 100).toFixed(0)}% sure` : "no %";
        return `<button class="answer ${m.name === st.sel ? "on" : ""}" data-m="${m.name}">
          <span class="nm">${esc(m.title)}</span><span class="ans">${esc(answerText(o))} ${right}</span>
          <span class="meter">${bar}</span><span class="small">${conf}</span></button>`;
      }).join("") + (P.task === "regression" && st.truth !== null ? `<p class="small">Bars run from $0 to the largest answer; the truth is ${Viz.money(st.truth, P)}.</p>` : "");
      box.querySelectorAll(".answer").forEach((b) => (b.onclick = () => { st.sel = b.dataset.m; update(); }));
      drawInside(outs[P.models.findIndex((m) => m.name === st.sel)]);
    }

    function drawInside(out) {
      const m = P.models.find((mm) => mm.name === st.sel);
      host.querySelector("#lab-title").textContent = "Inside: " + m.title;
      host.querySelector("#lab-params").textContent = "Settings chosen in the study: " +
        (typeof m.params === "string" ? m.params : Object.entries(m.params).map(([k, v]) => `${k} = ${typeof v === "number" ? +v.toPrecision(3) : v}`).join(", "));
      const axes = host.querySelector("#lab-axes");
      if (m.type === "knn") {
        const o = (sel) => P.features.map((f, j) => `<option value="${j}" ${j === sel ? "selected" : ""}>${esc(P.labels[f].replace(/\s*\(.*\)/, ""))}</option>`).join("");
        axes.innerHTML = `Picture axes: <select data-a="ax">${o(st.ax)}</select> × <select data-a="ay">${o(st.ay)}</select>`;
        axes.querySelectorAll("select").forEach((s) => (s.onchange = () => { st[s.dataset.a] = +s.value; update(); }));
      } else axes.innerHTML = "";
      Viz.inside(host.querySelector("#lab-canvas"), P, m, out, { ax: st.ax, ay: st.ay });
      host.querySelector("#lab-why").textContent = Viz.text(P, m, out);
    }

    // ---------------------------------------------------------- scoreboard
    host.querySelector("#lab-test").onclick = () => {
      const board = host.querySelector("#lab-board");
      board.innerHTML = "<p class='small'>Working…</p>";
      setTimeout(() => {
        const ys = P.examples.y, rows = [];
        // the baseline the study compares against: the majority class / the training mean
        const ty = P.train_y;
        if (P.task === "regression") {
          const mean = ty.reduce((a, b) => a + b, 0) / ty.length;
          rows.push({ title: "Baseline: always the average", base: true, err: ys.reduce((s, y) => s + Math.abs(y - mean), 0) / ys.length });
        } else {
          const counts = new Array(P.classes.length).fill(0); ty.forEach((y) => counts[y]++);
          const maj = counts.indexOf(Math.max(...counts));
          rows.push({ title: `Baseline: always "${P.classes[maj]}"`, base: true, acc: ys.filter((y) => y === maj).length / ys.length, rec: maj === 1 ? 1 : 0 });
        }
        P.models.forEach((m) => {
          const outs = P.examples.X.map((x) => Engine.predict(m, x));
          if (P.task === "regression") rows.push({ title: m.title, err: outs.reduce((s, o, i) => s + Math.abs(o.value - ys[i]), 0) / ys.length });
          else {
            const pos = ys.filter((y) => y === 1).length;
            rows.push({ title: m.title, acc: outs.filter((o, i) => o.cls === ys[i]).length / ys.length,
                        rec: pos ? outs.filter((o, i) => ys[i] === 1 && o.cls === 1).length / pos : 0 });
          }
        });
        const key = P.task === "regression" ? "err" : "acc";
        rows.sort((a, b) => (key === "err" ? a.err - b.err : b.acc - a.acc));
        const best = rows.find((r) => !r.base);
        const max = Math.max(...rows.map((r) => r[key]));
        board.innerHTML = `<table class="board"><thead><tr><th>#</th><th>Model</th><th>${P.task === "regression" ? "Average error" : "Accuracy"}</th>${P.task === "regression" ? "" : "<th>Recall</th>"}</tr></thead><tbody>` +
          rows.map((r, i) => `<tr class="${r.base ? "base" : ""}"><td>${i + 1}</td><td>${esc(r.title)}</td>
            <td><span class="hbar"><i style="width:${(100 * r[key]) / max}%;background:${r.base ? "var(--baseline)" : "var(--model)"}"></i></span>
            ${P.task === "regression" ? Viz.money(r.err, P) : (r.acc * 100).toFixed(1) + "%"}</td>
            ${P.task === "regression" ? "" : `<td>${(r.rec * 100).toFixed(0)}%</td>`}</tr>`).join("") + "</tbody></table>" +
          `<p class="small">Best here: <b>${esc(best.title)}</b>. With only ${ys.length} cases a difference of a few points can be luck;
           the study decides with repeated runs and a significance test.</p>`;
      }, 20);
    };

    update();
  }

  window.Lab = { mount };
})();
