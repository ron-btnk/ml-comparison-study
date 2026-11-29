/* Markets: pick a ticker and a date. Will it be higher 3, 6 or 12 months later?

   The page computes the models' inputs from the closing prices up to that
   date (marketcalc.js, checked against Python), asks the six models, and
   then looks at what really happened afterwards.

   Being honest about time
     The models learned from windows that END before the cut-off date. A date
     whose window ends before the cut-off is "training period": the model may
     have seen that very window, so a right answer there proves little. Only
     dates after the cut-off are a real test. The backtest uses only those.

   Paper study only. Nothing here is advice, and no money is involved. */

(function () {
  "use strict";
  const { el, panel, seg, col, alpha, canvas, text, MONO, pct, signedPct } = U;
  const iso = (d) => new Date(d * 86400000).toISOString().slice(0, 10);

  function mount(host, P) {
    const cal = Engine.decode(P.calendar), cut = P.cut;
    const S = Object.fromEntries(Object.entries(P.series).map(([t, s]) => [t, { ...s, days: Engine.decode(s.days), close: Engine.decode(s.close) }]));
    const tickers = Object.keys(S);
    const hz = Object.keys(P.horizons);
    const st = { t: "AAPL" in S ? "AAPL" : tickers[0], h: hz[hz.length - 1], p: null, sel: "logistic_regression", ax: 0, ay: 3, scope: "ticker" };
    const H = () => P.horizons[st.h];
    const V = () => ({
      key: "mk" + st.h, features: H().features, classes: P.classes,
      short: (j) => (P.feature_text[H().features[j]] || H().features[j]).replace("Return over the last ", "Return ").replace("Distance ", "").replace(" (last 3 months)", ""),
      colour: (c) => (c ? col("c-up") : col("c-down")), value: (v) => v.toFixed(2),
      tick: (j, v) => (H().features[j] === "is_forex" ? (v > 0.5 ? "yes" : "no") : pct(v, 1)),
    });

    // ------------------------------------------------------------ layout
    const tSel = el("select", { onchange: (e) => { st.t = e.target.value; setDate(dateIn.value); } },
      el("optgroup", { label: "In the study (the models learned from these)" }, ...tickers.filter((t) => S[t].in_study).map((t) => el("option", { value: t }, t))),
      el("optgroup", { label: "New to the models (a harder test)" }, ...tickers.filter((t) => !S[t].in_study).map((t) => el("option", { value: t }, t))));
    const dateIn = el("input", { type: "date", min: iso(cal[260]), max: iso(cal[cal.length - 1]), onchange: (e) => setDate(e.target.value) });
    const hSeg = seg(hz.map((h) => ({ value: h, label: h })), st.h, (v) => { st.h = v; setDate(dateIn.value); renderBacktest(); });
    const randBtn = el("button", { onclick: () => { const s = S[st.t]; const lo = s.days.findIndex((d) => d >= cut), hi = s.days.length - 1 - H().days; if (hi > lo) { st.p = lo + Math.floor(Math.random() * (hi - lo)); dateIn.value = iso(cal[s.days[st.p]]); render(); } } }, "Random unseen date");
    const status = el("div", { class: "truth" });
    const chart = el("canvas", { class: "pricechart", title: "Click to pick a date" });
    const feats = el("table", { class: "grid-table compact" });
    const calls = el("div", { class: "verdicts" });
    const insideTitle = el("span"), insideCanvas = el("canvas"), insideWhy = el("p", { class: "why" }), axes = el("div", { class: "axes small" });
    const insidePanel = panel("Inside", "", axes, insideCanvas, insideWhy);
    insidePanel.querySelector("h3").replaceChildren("Inside: ", insideTitle);
    const btBody = el("div");
    const scopeSeg = seg([{ value: "ticker", label: "This ticker" }, { value: "all", label: "All study tickers" }, { value: "new", label: "New tickers" }], st.scope, (v) => { st.scope = v; renderBacktest(); });

    host.append(
      el("p", { class: "lead" }, "Choose an asset and a day. The page computes what the models see on that day (returns, volatility, distance from highs: only the past), asks all six whether the price will be higher ",
        el("b", {}, "3, 6 or 12 months later"), ", and then shows what actually happened. Models learned from windows ending before ", el("b", {}, iso(cal[cut])), "; only later dates are a fair test. ",
        el("span", { class: "muted" }, "Paper study, not advice. Remember the study's warning: these stocks went up a lot, so \"always up\" is hard to beat.")),
      el("div", { class: "toolbar" }, el("label", {}, "Ticker ", tSel), el("label", {}, "Date ", dateIn), el("span", { class: "muted" }, "Horizon"), hSeg, randBtn),
      status,
      panel("Price history", "shaded = training period · click to pick a date", chart),
      el("div", { class: "three" }, panel("What the models see on that day", "computed from prices up to that day", feats), panel("The calls", "and what happened", calls), insidePanel),
      panel("Backtest: every unseen day", "after the cut-off, with a known outcome", el("div", { class: "toolbar" }, scopeSeg), btBody));

    chart.addEventListener("click", (e) => {
      const r = chart.getBoundingClientRect(), s = S[st.t], g = chartGeo(r.width);
      const idx = Math.round(g.idxOf(e.clientX - r.left));
      let p = 0; while (p < s.days.length - 1 && s.days[p + 1] <= idx) p++;
      if (p >= 252) { st.p = p; dateIn.value = iso(cal[s.days[p]]); render(); }
    });

    function setDate(value) {
      const s = S[st.t], target = value ? Math.floor(Date.parse(value) / 86400000) : null;
      let p = s.days.length - 1 - H().days;
      if (target !== null) { p = 0; while (p < s.days.length - 1 && cal[s.days[p + 1]] <= target) p++; }
      st.p = Math.max(252, p); dateIn.value = iso(cal[s.days[st.p]]); render();
    }

    // ------------------------------------------------------------ the day
    function render() {
      const s = S[st.t], h = H().days, p = st.p, v = V();
      const f = MarketCalc.features(s.close, p, s.forex), x = H().features.map((n) => f[n]);
      const out = MarketCalc.outcome(s.close, p, h);
      const endCal = out ? s.days[out.endIndex] : null;
      const period = endCal !== null && endCal < cut ? "train" : s.days[p] >= cut ? "test" : out ? "overlap" : "future";
      status.className = "truth " + { train: "custom", test: out ? (out.up ? "well" : "sick") : "custom", overlap: "custom", future: "pending" }[period];
      const outcomeText = out ? [el("b", {}, `What happened: ${st.t} went ${out.up ? "UP" : "DOWN"} `), el("span", { class: "tag " + (out.up ? "ok" : "bad") }, signedPct(out.ret)),
        ` from ${s.close[p].toPrecision(5)} on ${iso(cal[s.days[p]])} to ${s.close[out.endIndex].toPrecision(5)} on ${iso(cal[endCal])}.`] : [el("b", {}, "Outcome not known yet: "), `the data ends on ${iso(cal[s.days[s.days.length - 1]])}.`];
      const note = { train: "  ⚠ Training period: the models may have seen this very window, so this does not count as a test.", overlap: "  ⚠ This window straddles the cut-off: partly training period.", test: "  ✓ Unseen period: a fair test.", future: "" }[period];
      status.replaceChildren(...outcomeText, el("span", { class: "muted" }, note + (s.in_study ? "" : "  (and an asset the models never saw)")));
      feats.replaceChildren(el("tbody", {}, ...H().features.map((n, j) => el("tr", {}, el("td", {}, P.feature_text[n] || n), el("td", { class: "mono right" }, n === "is_forex" ? (x[j] ? "yes" : "no") : signedPct(x[j], 1))))));
      const outs = H().models.map((m) => Engine.predict(m, x));
      calls.replaceChildren(...outs.map((o, k) => {
        const m = H().models[k], mark = out ? el("b", { class: o.cls === out.up ? "ok" : "bad" }, o.cls === out.up ? "✓" : "✗") : "";
        const p1 = o.proba ? o.proba[1] : null;
        return el("button", { class: "verdict-row" + (m.name === st.sel ? " on" : ""), onclick: () => { st.sel = m.name; render(); } },
          el("span", { class: "nm" }, m.title), el("span", { class: "ans" }, el("span", { style: { color: o.cls ? col("c-up") : col("c-down") } }, o.cls ? "▲ up" : "▼ down"), " ", mark),
          el("div", { class: "meter" }, el("i", { style: { width: ((p1 ?? o.cls) * 100) + "%", background: col(o.cls ? "c-up" : "c-down") } }), el("s")),
          el("span", { class: "muted mono" }, p1 === null ? "no %" : pct(p1, 0) + " up"));
      }), el("div", { class: "verdict-row ref" }, el("span", { class: "nm" }, "Baseline: always up"), el("span", { class: "ans" }, "▲ up ", out ? el("b", { class: out.up ? "ok" : "bad" }, out.up ? "✓" : "✗") : "")));
      const k = H().models.findIndex((m) => m.name === st.sel), m = H().models[k];
      insideTitle.textContent = `${m.title} (${st.h})`;
      insidePanel.note.textContent = `${H().n_train} training windows`;
      axes.replaceChildren();
      if (m.type === "knn") {
        const mk = (key) => el("select", { onchange: (e) => { st[key] = +e.target.value; render(); } }, ...H().features.map((ff, j) => el("option", { value: j, selected: st[key] === j }, v.short(j))));
        axes.append("Scatter axes: ", mk("ax"), " × ", mk("ay"));
      }
      Viz.inside(insideCanvas, v, m, outs[k], { ax: st.ax, ay: st.ay, height: 230 });
      insideWhy.textContent = Viz.why(v, m, outs[k]);
      drawChart(out);
    }

    function chartGeo(w) {
      const pad = { l: 56, r: 12 };
      return { pad, x: (i) => pad.l + (i / (cal.length - 1)) * (w - pad.l - pad.r), idxOf: (px) => ((px - pad.l) / (w - pad.l - pad.r)) * (cal.length - 1) };
    }
    function drawChart(out) {
      const s = S[st.t], { c, w, h } = canvas(chart, 260), g = chartGeo(w), top = 14, bot = h - 24;
      let lo = Infinity, hi = -Infinity;
      for (const v of s.close) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
      const L = (v) => Math.log(v), Y = (v) => bot - ((L(v) - L(lo)) / (L(hi) - L(lo) || 1)) * (bot - top);
      c.fillStyle = alpha(col("baseline"), 0.13); c.fillRect(g.x(0), top, g.x(cut) - g.x(0), bot - top);
      text(c, "training period", g.x(cut) - 6, top + 8, col("muted"), "right"); text(c, "unseen period →", g.x(cut) + 6, top + 8, col("muted"));
      c.strokeStyle = col("axis"); c.beginPath(); c.moveTo(g.x(cut), top); c.lineTo(g.x(cut), bot); c.stroke();
      for (let k = 0; k <= 4; k++) { const v = Math.exp(L(lo) + ((L(hi) - L(lo)) * k) / 4); text(c, v.toPrecision(3), g.pad.l - 6, Y(v), col("muted"), "right", MONO); }
      for (let yr = 2005; yr <= 2025; yr += 5) { const d = Math.floor(Date.UTC(yr, 0, 1) / 86400000); let i = 0; while (i < cal.length - 1 && cal[i] < d) i++; text(c, String(yr), g.x(i), h - 8, col("muted"), "center", MONO); }
      c.strokeStyle = col("ink-2"); c.lineWidth = 1.2; c.beginPath();
      for (let p = 0; p < s.days.length; p++) (p ? c.lineTo(g.x(s.days[p]), Y(s.close[p])) : c.moveTo(g.x(s.days[p]), Y(s.close[p])));
      c.stroke(); c.lineWidth = 1;
      const p = st.p, x0 = g.x(s.days[p]);
      if (out) {
        const x1 = g.x(s.days[out.endIndex]);
        c.fillStyle = alpha(out.up ? col("c-up") : col("c-down"), 0.14); c.fillRect(x0, top, x1 - x0, bot - top);
        c.strokeStyle = out.up ? col("c-up") : col("c-down"); c.lineWidth = 2.5; c.beginPath();
        for (let q = p; q <= out.endIndex; q++) (q === p ? c.moveTo(g.x(s.days[q]), Y(s.close[q])) : c.lineTo(g.x(s.days[q]), Y(s.close[q])));
        c.stroke(); c.lineWidth = 1;
        c.setLineDash([3, 3]); c.beginPath(); c.moveTo(x0, Y(s.close[p])); c.lineTo(x1, Y(s.close[p])); c.stroke(); c.setLineDash([]);
      }
      c.strokeStyle = col("ink"); c.beginPath(); c.moveTo(x0, top); c.lineTo(x0, bot); c.stroke();
      c.fillStyle = col("ink"); c.beginPath(); c.arc(x0, Y(s.close[p]), 4, 0, 7); c.fill();
      text(c, iso(cal[s.days[p]]), x0 + 5, bot - 8, col("ink"), x0 > w - 100 ? "right" : "left", MONO);
    }

    // ------------------------------------------------------------ backtest
    function renderBacktest() {
      const list = st.scope === "ticker" ? [st.t] : tickers.filter((t) => (st.scope === "all" ? S[t].in_study : !S[t].in_study));
      if (!list.length) { btBody.replaceChildren(el("p", { class: "muted" }, "No such tickers in the data (see practicals.extra_tickers in config.yaml).")); return; }
      const h = H().days, models = H().models, rows = [];
      for (const t of list) {
        const s = S[t];
        for (let p = 252; p + h < s.days.length; p++) if (s.days[p] >= cut) rows.push({ t, p });
      }
      const prog = el("progress", { max: 1, value: 0 });
      btBody.replaceChildren(el("p", { class: "muted" }, `Asking ${models.length} models about ${rows.length.toLocaleString("en-US")} days…`), prog);
      const res = models.map(() => new Uint8Array(rows.length)), truth = new Uint8Array(rows.length);
      U.chunked(rows.length, (i) => {
        const { t, p } = rows[i], s = S[t], f = MarketCalc.features(s.close, p, s.forex), x = H().features.map((n) => f[n]);
        truth[i] = s.close[p + h] > s.close[p] ? 1 : 0;
        models.forEach((m, k) => (res[k][i] = Engine.predict(m, x).cls));
      }, (fr) => (prog.value = fr), () => {
        const n = rows.length, ups = truth.reduce((a, b) => a + b, 0);
        const stat = models.map((m, k) => {
          let right = 0, upCalls = 0, upRight = 0;
          for (let i = 0; i < n; i++) { if (res[k][i] === truth[i]) right++; if (res[k][i]) { upCalls++; if (truth[i]) upRight++; } }
          return { m, k, acc: right / n, upShare: upCalls / n };
        }).sort((a, b) => b.acc - a.acc);
        const study = H().study && H().study.models;
        const table = el("table", { class: "grid-table" },
          el("thead", {}, el("tr", {}, ...["Model", "Accuracy on these days", "Says \"up\" on", "Beats always-up?", "Study accuracy (walk-forward, 5 folds)"].map((s) => el("th", {}, s)))),
          el("tbody", {}, ...stat.map((r) => el("tr", {}, el("td", {}, r.m.title),
            el("td", {}, el("span", { class: "hbar" }, el("i", { style: { width: r.acc * 100 + "%" } })), el("span", { class: "mono" }, pct(r.acc))),
            el("td", { class: "mono" }, pct(r.upShare, 0) + " of days"), el("td", {}, r.acc > ups / n ? el("b", { class: "ok" }, "yes") : el("b", { class: "bad" }, "no")),
            el("td", { class: "mono" }, study && study[r.m.name] && study[r.m.name].accuracy ? `${pct(study[r.m.name].accuracy[0])} ± ${pct(study[r.m.name].accuracy[1])}` : "–"))),
            el("tr", { class: "ref" }, el("td", {}, "Baseline: always up"), el("td", { class: "mono" }, pct(ups / n)), el("td", { class: "mono" }, "100% of days"), el("td", {}, ""), el("td", {}, ""))));
        const strip = el("canvas", { class: "strip" });
        btBody.replaceChildren(table, el("h4", {}, "Every day, every model (one column per day)"), strip,
          el("p", { class: "muted small" }, `${n.toLocaleString("en-US")} days, but neighbouring days share almost the same ${st.h} window, so this is roughly ${Math.max(1, Math.round(n / h))} independent periods${list.length > 1 ? " per asset × " + list.length + " assets" : ""}: a few percentage points either way is noise. `,
            "Top row: what happened (", el("span", { class: "swatch", style: { background: col("c-up") } }), " up, ", el("span", { class: "swatch", style: { background: col("c-down") } }), " down). Model rows: ",
            el("span", { class: "swatch", style: { background: col("good") } }), " right, ", el("span", { class: "swatch", style: { background: col("bad") } }), " wrong."));
        requestAnimationFrame(() => {
          const rowH = 13, { c, w } = canvas(strip, 18 + (models.length + 1) * (rowH + 3)), x0 = 130, cw = (w - x0 - 6) / n;
          text(c, "what happened", x0 - 6, 8 + rowH / 2, col("ink-2"), "right");
          for (let i = 0; i < n; i++) { c.fillStyle = truth[i] ? col("c-up") : col("c-down"); c.fillRect(x0 + i * cw, 8, Math.max(cw, 0.6), rowH); }
          models.forEach((m, k) => {
            const y = 8 + (k + 1) * (rowH + 3); text(c, m.title, x0 - 6, y + rowH / 2, col("ink"), "right");
            for (let i = 0; i < n; i++) { c.fillStyle = res[k][i] === truth[i] ? alpha(col("good"), 0.7) : col("bad"); c.fillRect(x0 + i * cw, y, Math.max(cw, 0.6), rowH); }
          });
        });
      });
    }

    tSel.value = st.t;
    setDate(null);
    { const s = S[st.t]; const lo = s.days.findIndex((d) => d >= cut); st.p = Math.min(s.days.length - 1 - H().days, lo + 120); dateIn.value = iso(cal[s.days[st.p]]); render(); }
    renderBacktest();
    tSel.addEventListener("change", renderBacktest);
  }

  window.Markets = { mount };
})();
