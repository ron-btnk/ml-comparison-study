/* Housing: what is a California neighbourhood's median house worth?
   (1990 census: one row per block of a few hundred households.)

   Two modes
     Real block     a block the models never saw; its true median value is
                    known, so every estimate gets an error in dollars.
     Custom block   click anywhere on the map and describe the houses.

   The census gives totals per block (rooms, bedrooms, people). People think
   per household, so the form asks per household and multiplies by the number
   of households, which gives exactly the totals the models were trained on.

   Objective checks
     - each model's error on the current real block
     - all unseen blocks: average error, typical % error, share within 20%,
       and a predicted-vs-true scatter for any model */

(function () {
  "use strict";
  const { el, panel, seg, col, alpha, canvas, text, MONO, money, pct } = U;

  function mount(host, P) {
    const N = P.cases.y.length, f = Object.fromEntries(P.features.map((n, j) => [n, j]));
    const map = { lon: Engine.decode(P.map.lon), lat: Engine.decode(P.map.lat), price: Engine.decode(P.map.price), ocean: Engine.decode(P.map.ocean) };
    const LON = [-124.5, -114.0], LAT = [32.4, 42.1];
    const PAL = ["#2f8fd8", "#8b5cf6", "#e08a00", "#16a34a", "#db2777", "#0891b2"];
    const nice = { longitude: "Longitude", latitude: "Latitude", housing_median_age: "House age", total_rooms: "Rooms (block)", total_bedrooms: "Bedrooms (block)",
      population: "People (block)", households: "Households", median_income: "Income" };
    const V = {
      key: "house", features: P.features, classes: null,
      short: (j) => nice[P.features[j]] || P.features[j].replace("ocean_proximity_", "").toLowerCase().replace("<1h ocean", "<1 h to ocean"),
      colour: () => col("model"), value: (v) => money(v),
      tick: (j, v) => (P.features[j] === "median_income" ? "$" + Math.round(v * 10) + "k" : Math.abs(v) >= 100 ? Math.round(v).toLocaleString("en-US") : v.toFixed(Math.abs(v) >= 10 ? 1 : 2)),
    };

    // the form, per household
    const perHH = (x) => ({
      income: x[f.median_income] * 10, age: x[f.housing_median_age], households: x[f.households],
      rooms: x[f.total_rooms] / x[f.households], bedrooms: (x[f.total_bedrooms] ?? NaN) / x[f.households], people: x[f.population] / x[f.households],
      lon: x[f.longitude], lat: x[f.latitude], ocean: P.ocean.findIndex((o) => x[o.col] === 1),
    });
    function toX(h) {
      const x = new Array(P.features.length).fill(0);
      x[f.longitude] = h.lon; x[f.latitude] = h.lat; x[f.housing_median_age] = h.age; x[f.households] = h.households;
      x[f.total_rooms] = h.rooms * h.households; x[f.total_bedrooms] = Number.isNaN(h.bedrooms) ? null : h.bedrooms * h.households;
      x[f.population] = h.people * h.households; x[f.median_income] = h.income / 10;
      if (h.ocean >= 0) x[P.ocean[h.ocean].col] = 1;
      return x;
    }
    const q = (arr, p) => { const s = arr.filter((v) => Number.isFinite(v)).sort((a, b) => a - b); return s[Math.floor(p * (s.length - 1))]; };
    const H = P.cases.X.map(perHH);
    const FIELDS = [
      { k: "income", label: "Median household income", unit: "$k / year", step: 1 },
      { k: "age", label: "Median house age", unit: "years", step: 1 },
      { k: "rooms", label: "Rooms per household", unit: "", step: 0.1 },
      { k: "bedrooms", label: "Bedrooms per household", unit: "", step: 0.05 },
      { k: "people", label: "People per household", unit: "", step: 0.1 },
      { k: "households", label: "Households in the block", unit: "", step: 10 },
    ].map((fd) => ({ ...fd, min: Math.floor(q(H.map((h) => h[fd.k]), 0.005) / fd.step) * fd.step, max: Math.ceil(q(H.map((h) => h[fd.k]), 0.995) / fd.step) * fd.step }));

    const st = { mode: "real", i: 0, h: H[0], sel: "knn", ax: f.longitude, ay: f.latitude, whatIf: "income", scatterModel: "gradient_boosting" };

    // ------------------------------------------------------------ layout
    const modeSeg = seg([{ value: "real", label: "Real block (unseen)" }, { value: "custom", label: "Custom block" }], "real", (v) => setMode(v));
    const navLabel = el("span", { class: "mono" });
    const nav = el("span", { class: "nav" }, el("button", { onclick: () => load(st.i - 1) }, "◀"), navLabel, el("button", { onclick: () => load(st.i + 1) }, "▶"),
      el("button", { onclick: () => load(Math.floor(Math.random() * N)) }, "Random"));
    const truthBar = el("div", { class: "truth" });
    const mapCv = el("canvas", { class: "map", title: "Click to place the block here" });
    const form = el("div", { class: "form" });
    const oceanSel = el("select", { onchange: (e) => update({ ocean: +e.target.value }) }, ...P.ocean.map((o, k) => el("option", { value: k }, o.label)));
    const line = el("canvas", { class: "priceline" });
    const rows = el("div", { class: "verdicts" });
    const insideTitle = el("span"), insideCanvas = el("canvas"), insideWhy = el("p", { class: "why" }), axes = el("div", { class: "axes small" });
    const insidePanel = panel("Inside", "", axes, insideCanvas, insideWhy);
    insidePanel.querySelector("h3").replaceChildren("Inside: ", insideTitle);
    const whatIfSel = el("select", { onchange: (e) => { st.whatIf = e.target.value; drawWhatIf(); } }, ...FIELDS.map((fd) => el("option", { value: fd.k, selected: fd.k === st.whatIf }, fd.label)));
    const whatIf = el("canvas", { class: "whatif" });

    const inputs = FIELDS.map((fd) => {
      const range = el("input", { type: "range", min: fd.min, max: fd.max, step: fd.step }), box = el("input", { type: "number", step: fd.step, class: "mono" });
      range.oninput = () => update({ [fd.k]: +range.value }); box.onchange = () => update({ [fd.k]: +box.value });
      form.append(el("label", { class: "field" }, el("span", {}, fd.label), el("div", { class: "num" }, range, box, el("span", { class: "muted" }, fd.unit))));
      return { fd, sync: (h) => { range.value = Number.isFinite(h[fd.k]) ? h[fd.k] : fd.min; box.value = Number.isFinite(h[fd.k]) ? +h[fd.k].toFixed(fd.step < 1 ? 2 : 0) : ""; box.placeholder = "missing"; } };
    });
    form.append(el("label", { class: "field" }, el("span", {}, "Distance to the ocean"), oceanSel));
    const derived = el("div", { class: "muted small mono" });
    form.append(derived);

    host.append(
      el("p", { class: "lead" }, "Each row of the census describes one block: where it is, how old and big its houses are, how many people live there and what they earn. Six models trained on ",
        el("b", {}, `${P.n_train.toLocaleString("en-US")} blocks`), " estimate the block's median house value. Open real blocks they never saw and see how far off each one is, or click anywhere on the map and describe your own."),
      el("div", { class: "toolbar" }, modeSeg, nav), truthBar,
      el("div", { class: "three" },
        panel("Where and what", "click the map to move the block", mapCv, form),
        panel("Six estimates", "on one price axis", line, rows),
        insidePanel),
      panel("What if one input changed?", "every model's estimate as one input moves", el("div", { class: "toolbar" }, "Input: ", whatIfSel), whatIf),
      checkPanel());

    mapCv.addEventListener("click", (e) => {
      const r = mapCv.getBoundingClientRect(), g = geo(r.width, r.height);
      const lon = g.lonOf(e.clientX - r.left), lat = g.latOf(e.clientY - r.top);
      if (lon < LON[0] || lon > LON[1] || lat < LAT[0] || lat > LAT[1]) return;
      let best = 0, bd = Infinity;                       // the nearest known block decides "distance to the ocean"
      for (let i = 0; i < map.lon.length; i++) { const d = (map.lon[i] - lon) ** 2 + (map.lat[i] - lat) ** 2; if (d < bd) { bd = d; best = i; } }
      update({ lon: +lon.toFixed(2), lat: +lat.toFixed(2), ocean: map.ocean[best] });
    });

    function update(change) { st.h = { ...st.h, ...change }; if (st.mode === "real") { st.mode = "custom"; st.from = st.i; modeSeg.set("custom"); } schedule(); }
    const schedule = U.perFrame(render);
    function setMode(m) { if (m === "real") load(st.i); else { st.mode = "custom"; st.from = null; st.h = { ...H[st.i], bedrooms: Number.isFinite(H[st.i].bedrooms) ? H[st.i].bedrooms : 1.05 }; render(); } }
    function load(i) { st.i = (i + N) % N; st.h = H[st.i]; st.mode = "real"; modeSeg.set("real"); render(); }

    // ------------------------------------------------------------ map
    function geo(w, h) {
      const k = Math.cos((37 * Math.PI) / 180), spanX = (LON[1] - LON[0]) * k, spanY = LAT[1] - LAT[0];
      const s = Math.min((w - 8) / spanX, (h - 8) / spanY), ox = (w - spanX * s) / 2, oy = (h - spanY * s) / 2;
      return { x: (lon) => ox + (lon - LON[0]) * k * s, y: (lat) => oy + (LAT[1] - lat) * s, lonOf: (px) => LON[0] + (px - ox) / (k * s), latOf: (py) => LAT[1] - (py - oy) / s };
    }
    const priceColour = (p) => `hsl(${220 - 200 * Math.min(1, Math.max(0, Math.log(p / 15000) / Math.log(500001 / 15000)))}, 70%, 50%)`;
    let mapCache = null, mapKey = "";
    function drawMap(outs) {
      const { c, w, h, dpr } = canvas(mapCv, 300), g = geo(w, h), key = `${w}|${h}|${dpr}`;
      if (key !== mapKey) {
        mapCache = document.createElement("canvas"); mapCache.width = w * dpr; mapCache.height = h * dpr;
        const k = mapCache.getContext("2d"); k.scale(dpr, dpr);
        k.fillStyle = col("neutral-bg"); k.fillRect(0, 0, w, h);
        k.globalAlpha = 0.7;
        for (let i = 0; i < map.lon.length; i++) { k.fillStyle = priceColour(map.price[i]); k.fillRect(g.x(map.lon[i]) - 1.3, g.y(map.lat[i]) - 1.3, 2.6, 2.6); }
        k.globalAlpha = 1;
        const lg = k.createLinearGradient(w - 130, 0, w - 14, 0);
        [15000, 60000, 150000, 300000, 500001].forEach((p) => lg.addColorStop(Math.log(p / 15000) / Math.log(500001 / 15000), priceColour(p)));
        k.fillStyle = lg; k.fillRect(w - 130, 12, 116, 7);
        text(k, "$15k", w - 130, 28, col("muted"), "left", MONO); text(k, "$500k+", w - 14, 28, col("muted"), "right", MONO);
        text(k, "training blocks by value", w - 72, 40, col("muted"), "center");
        text(k, "San Francisco", g.x(-122.42) + 6, g.y(37.77), col("ink-2")); text(k, "Los Angeles", g.x(-118.24) + 6, g.y(34.05), col("ink-2"));
        text(k, "San Diego", g.x(-117.16) + 6, g.y(32.72), col("ink-2")); text(k, "Sacramento", g.x(-121.49) + 6, g.y(38.58), col("ink-2"));
        mapKey = key;
      }
      c.drawImage(mapCache, 0, 0, w, h);
      // KNN's neighbours on the map, when KNN is selected: it literally looks around
      const m = P.models.find((mm) => mm.name === st.sel);
      if (m && m.type === "knn" && outs) {
        const o = outs[P.models.indexOf(m)];
        for (const nb of o.explain.neighbours) {
          const lon = m.X[nb.i * m.d + f.longitude] * m.pre.scale[f.longitude] + m.pre.mean[f.longitude];
          const lat = m.X[nb.i * m.d + f.latitude] * m.pre.scale[f.latitude] + m.pre.mean[f.latitude];
          c.strokeStyle = col("ink"); c.beginPath(); c.moveTo(g.x(st.h.lon), g.y(st.h.lat)); c.lineTo(g.x(lon), g.y(lat)); c.stroke();
          c.beginPath(); c.arc(g.x(lon), g.y(lat), 3, 0, 7); c.stroke();
        }
      }
      const px = g.x(st.h.lon), py = g.y(st.h.lat);
      c.fillStyle = col("ink"); c.beginPath(); c.moveTo(px, py); c.arc(px, py - 12, 6, Math.PI * 0.8, Math.PI * 2.2); c.closePath(); c.fill();
      c.fillStyle = col("surface"); c.beginPath(); c.arc(px, py - 12, 2.5, 0, 7); c.fill();
    }

    // ------------------------------------------------------------ answers
    function render() {
      inputs.forEach((inp) => inp.sync(st.h)); oceanSel.value = st.h.ocean;
      const real = st.mode === "real", truth = real ? P.cases.y[st.i] : null, x = toX(st.h);
      nav.hidden = !real; navLabel.textContent = `block ${st.i + 1} of ${N}`;
      derived.textContent = `block totals given to the models: ${Math.round(x[f.total_rooms]).toLocaleString("en-US")} rooms · ${x[f.total_bedrooms] === null ? "? (missing, filled with the median)" : Math.round(x[f.total_bedrooms]).toLocaleString("en-US")} bedrooms · ${Math.round(x[f.population]).toLocaleString("en-US")} people · (${st.h.lat.toFixed(2)}°N, ${(-st.h.lon).toFixed(2)}°W)`;
      truthBar.className = "truth " + (real ? "well" : "custom");
      truthBar.replaceChildren(...(real ? [el("b", {}, "True median value: "), el("span", { class: "tag" }, money(truth)), truth >= P.cap ? el("span", { class: "muted" }, "  (the census capped values at $500,001: the real value may be higher)") : ""]
        : [el("b", {}, "Custom block"), st.from !== null && st.from !== undefined ? ` · started from real block ${st.from + 1}, then changed` : "", " · there is no true value to check against."]));
      const outs = P.models.map((m) => Engine.predict(m, x));
      drawMap(outs); drawLine(outs, truth);
      rows.replaceChildren(...outs.map((o, k) => {
        const m = P.models[k], err = truth === null ? null : o.value - truth;
        return el("button", { class: "verdict-row" + (m.name === st.sel ? " on" : ""), onclick: () => { st.sel = m.name; render(); } },
          el("span", { class: "nm" }, el("span", { class: "dot", style: { background: PAL[k] } }), m.title), el("span", { class: "ans mono" }, money(o.value)),
          el("span", { class: "muted mono small" }, err === null ? "" : `${err > 0 ? "+" : "−"}${money(Math.abs(err)).slice(1)} (${err > 0 ? "+" : "−"}${pct(Math.abs(err) / truth, 0)})`));
      }));
      const k = P.models.findIndex((m) => m.name === st.sel), m = P.models[k];
      insideTitle.textContent = m.title;
      insidePanel.note.textContent = typeof m.params === "string" ? m.params : Object.entries(m.params).map(([a, b]) => `${a}=${typeof b === "number" ? +b.toPrecision(3) : b}`).join(", ");
      axes.replaceChildren();
      if (m.type === "knn") {
        const mk = (key) => el("select", { onchange: (e) => { st[key] = +e.target.value; render(); } }, ...P.features.map((ff, j) => el("option", { value: j, selected: st[key] === j }, V.short(j))));
        axes.append("Scatter axes: ", mk("ax"), " × ", mk("ay"), el("span", { class: "muted" }, "  (longitude × latitude = a map; the neighbours are also drawn on the big map)"));
      }
      Viz.inside(insideCanvas, V, m, outs[k], { ax: st.ax, ay: st.ay, height: 240 });
      insideWhy.textContent = Viz.why(V, m, outs[k]);
      whatIfSoon();
    }
    function drawLine(outs, truth) {
      const { c, w, h } = canvas(line, 84), pad = 16, X = (v) => pad + (Math.min(520000, Math.max(0, v)) / 520000) * (w - 2 * pad), y0 = 46;
      c.strokeStyle = col("axis"); c.beginPath(); c.moveTo(pad, y0); c.lineTo(w - pad, y0); c.stroke();
      for (let v = 0; v <= 500000; v += 100000) { c.beginPath(); c.moveTo(X(v), y0 - 3); c.lineTo(X(v), y0 + 3); c.stroke(); text(c, "$" + v / 1000 + "k", X(v), y0 + 14, col("muted"), "center", MONO); }
      if (truth !== null) {
        c.fillStyle = col("ink"); c.fillRect(X(truth) - 1.5, 8, 3, y0 - 6);
        text(c, "truth " + money(truth), X(truth), 6, col("ink"), X(truth) > w - 90 ? "right" : X(truth) < 90 ? "left" : "center", "600 11px system-ui");
      }
      outs.forEach((o, k) => {
        c.fillStyle = PAL[k]; c.beginPath(); c.arc(X(o.value), y0 - 10 - (k % 3) * 9, 5, 0, 7); c.fill();
        c.strokeStyle = PAL[k]; c.beginPath(); c.moveTo(X(o.value), y0 - 10 - (k % 3) * 9); c.lineTo(X(o.value), y0); c.stroke();
      });
      text(c, "dots = the six estimates (colours as in the list)", pad, h - 6, col("muted"));
    }

    const whatIfSoon = U.debounce(() => drawWhatIf(), 90);   // ~250 model calls: redraw when the slider rests
    function drawWhatIf() {
      const fd = FIELDS.find((x) => x.k === st.whatIf), steps = 40, { c, w, h } = canvas(whatIf, 230), pad = { l: 54, r: 150, t: 12, b: 30 };
      const vals = P.models.map((m) => { const out = []; for (let s = 0; s <= steps; s++) { const v = fd.min + ((fd.max - fd.min) * s) / steps; out.push(Engine.predict(m, toX({ ...st.h, [fd.k]: v })).value); } return out; });
      const ticks = U.niceTicks(Math.max(0, Math.min(...vals.flat()) * 0.95), Math.max(...vals.flat()) * 1.05, 4), lo = Math.min(ticks[0], Math.min(...vals.flat())), hi = Math.max(ticks[ticks.length - 1], Math.max(...vals.flat()));
      const X = (v) => pad.l + ((v - fd.min) / (fd.max - fd.min)) * (w - pad.l - pad.r), Y = (p) => pad.t + (1 - (p - lo) / (hi - lo)) * (h - pad.t - pad.b);
      c.fillStyle = col("neutral-bg"); c.fillRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);
      for (const p of ticks) { c.strokeStyle = col("hairline"); c.beginPath(); c.moveTo(pad.l, Y(p)); c.lineTo(w - pad.r, Y(p)); c.stroke(); text(c, "$" + Math.round(p / 1000) + "k", pad.l - 6, Y(p), col("muted"), "right", MONO); }
      for (const v of U.niceTicks(fd.min, fd.max, 5)) text(c, String(v), X(v), h - 18, col("muted"), "center", MONO);
      text(c, `${fd.label}${fd.unit ? " (" + fd.unit + ")" : ""} →`, pad.l, h - 5, col("ink-2"));
      const labels = [];
      vals.forEach((arr, k) => {
        c.strokeStyle = PAL[k]; c.lineWidth = P.models[k].name === st.sel ? 2.6 : 1.3; c.beginPath();
        arr.forEach((p, s) => { const v = fd.min + ((fd.max - fd.min) * s) / steps; s ? c.lineTo(X(v), Y(p)) : c.moveTo(X(v), Y(p)); }); c.stroke();
        labels.push({ y: Y(arr[arr.length - 1]), t: P.models[k].title, c: PAL[k] });
      });
      U.spread(labels, 13, pad.t + 4, h - pad.b).forEach((l) => text(c, l.t, w - pad.r + 6, l.ly, l.c));
      c.lineWidth = 1;
      const cur = st.h[fd.k];
      if (Number.isFinite(cur)) { c.strokeStyle = col("ink"); c.setLineDash([4, 3]); c.beginPath(); c.moveTo(X(cur), pad.t); c.lineTo(X(cur), h - pad.b); c.stroke(); c.setLineDash([]); text(c, "this block", X(cur) + 4, pad.t + 6, col("ink")); }
    }

    // ------------------------------------------------------------ every unseen block
    function checkPanel() {
      const y = P.cases.y, preds = P.models.map((m) => P.cases.X.map((x) => Engine.predict(m, x).value));
      const trainMean = map.price.reduce((a, b) => a + b, 0) / map.price.length;
      const stat = (p) => {
        const e = p.map((v, i) => v - y[i]), rmse = Math.sqrt(e.reduce((s, v) => s + v * v, 0) / N), mae = e.reduce((s, v) => s + Math.abs(v), 0) / N;
        const rel = e.map((v, i) => Math.abs(v) / y[i]).sort((a, b) => a - b);
        return { rmse, mae, med: rel[Math.floor(N / 2)], within: rel.filter((r) => r <= 0.2).length / N };
      };
      const rows = P.models.map((m, k) => ({ m, k, ...stat(preds[k]) })).sort((a, b) => a.rmse - b.rmse);
      const base = stat(y.map(() => trainMean)), study = P.study && P.study.models;
      const sc = el("canvas", { class: "scatter" }), pickSel = el("select", { onchange: (e) => { st.scatterModel = e.target.value; drawScatter(); } },
        ...P.models.map((m) => el("option", { value: m.name, selected: m.name === st.scatterModel }, m.title)));
      function drawScatter() {
        const k = P.models.findIndex((m) => m.name === st.scatterModel), { c, w, h } = canvas(sc, 300), pad = 44, top = 520000;
        const X = (v) => pad + (v / top) * (w - pad - 10), Y = (v) => h - pad + 10 - (Math.min(top, Math.max(0, v)) / top) * (h - pad - 10);
        c.fillStyle = col("neutral-bg"); c.fillRect(pad, 10, w - pad - 10, h - pad);
        for (let v = 0; v <= 500000; v += 100000) { text(c, "$" + v / 1000 + "k", X(v), h - 22, col("muted"), "center", MONO); text(c, "$" + v / 1000 + "k", pad - 4, Y(v), col("muted"), "right", MONO); }
        c.strokeStyle = col("axis"); c.setLineDash([4, 4]); c.beginPath(); c.moveTo(X(0), Y(0)); c.lineTo(X(top), Y(top)); c.stroke(); c.setLineDash([]);
        c.fillStyle = alpha(PAL[k], 0.45);
        y.forEach((t, i) => { c.beginPath(); c.arc(X(t), Y(preds[k][i]), 2.2, 0, 7); c.fill(); });
        text(c, "true value →", w - 10, h - 6, col("ink-2"), "right"); text(c, "estimate ↑ (on the dashed line = exactly right)", pad, 4 + 0, col("ink-2"));
      }
      requestAnimationFrame(drawScatter); U.onTheme(drawScatter);
      const t = el("table", { class: "grid-table" },
        el("thead", {}, el("tr", {}, ...["#", "Model", "RMSE (study's metric)", "Average error", "Typical error", "Within ±20%", "Study RMSE (5 seeds)"].map((s) => el("th", {}, s)))),
        el("tbody", {}, ...rows.map((r, i) => el("tr", {}, el("td", { class: "mono" }, i + 1), el("td", {}, el("span", { class: "dot", style: { background: PAL[r.k] } }), r.m.title),
          el("td", { class: "mono" }, money(r.rmse)), el("td", { class: "mono" }, money(r.mae)), el("td", { class: "mono" }, pct(r.med, 0)),
          el("td", {}, el("span", { class: "hbar" }, el("i", { style: { width: (r.within * 100) + "%" } })), el("span", { class: "mono" }, pct(r.within, 0))),
          el("td", { class: "mono" }, study && study[r.m.name] && study[r.m.name].rmse ? `${money(study[r.m.name].rmse[0])} ± ${money(study[r.m.name].rmse[1])}` : "–"))),
          el("tr", { class: "ref" }, el("td", {}, ""), el("td", {}, "Baseline: always the training average"), el("td", { class: "mono" }, money(base.rmse)), el("td", { class: "mono" }, money(base.mae)),
            el("td", { class: "mono" }, pct(base.med, 0)), el("td", { class: "mono" }, pct(base.within, 0)), el("td", {}, ""))));
      return panel(`Check: all ${N} unseen blocks`, "computed here, in your browser",
        t, el("div", { class: "toolbar" }, "Estimate vs truth for: ", pickSel), sc,
        el("p", { class: "muted small" }, `"Typical error" is the median of |estimate − truth| / truth. One split of ${N} blocks; the study averages 5 splits${P.study ? "" : " (no full day-to-day run exists yet, so the study column is empty: run python run.py daytoday)"}. Values above $500,000 were capped in the census, which shows as a flat line at the right edge.`));
    }

    load(0);
  }

  window.Housing = { mount };
})();
