/* Dashboard logic.

   This file only DISPLAYS numbers. Every statistic was computed in Python
   (mlstudy/stats.py) and arrives in window.STUDY, written by
   `python run.py dashboard` into data/study-data.js.

   Structure of this file:
     helpers        small formatting functions
     bar list       one horizontal bar per model/baseline, with an error whisker
     views          overview, one page per domain, methods
     tabs           switching between views
*/
"use strict";

const S = window.STUDY;
const view = document.getElementById("view");

// ------------------------------------------------------------------ helpers
/** Build an element: h("div", {class: "card"}, child, child, ...) */
function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else el.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return el;
}

/** Same rounding as the Python side (mlstudy/results.py: fmt). */
function fmt(x) {
  if (x === null || x === undefined) return "n/a";
  const a = Math.abs(x);
  if (a >= 1000) return Math.round(x).toLocaleString("en-US");
  if (a >= 100) return x.toFixed(1);
  return x.toFixed(3);
}

const pretty = (name) => name.replaceAll("_", " ");
const methodTitle = (name) => {
  const m = S.methods.find((x) => x.name === name);
  return m ? m.title : pretty(name);
};
const LOWER_IS_BETTER = new Set(["rmse", "mae"]);

// ----------------------------------------------------------------- bar list
/** One metric of one dataset: a row per model and baseline.
    Bars start at zero. Negative values (possible for net return) grow leftwards. */
function barList(rows, metric, bestModel) {
  const shown = rows.filter((r) => r.mean !== null);
  const lo = Math.min(0, ...shown.map((r) => r.mean - (r.std || 0)));
  const hi = Math.max(0, ...shown.map((r) => r.mean + (r.std || 0))) || 1;
  const span = hi - lo;
  const pct = (v) => ((v - lo) / span) * 100;   // value -> position in percent

  // Models first (alphabetical, the same order on every dataset), baselines last.
  const ordered = [...rows].sort((a, b) =>
    (a.kind === "baseline") - (b.kind === "baseline") || a.model.localeCompare(b.model));

  const grid = h("div", { class: "bars" });
  for (const r of ordered) {
    const base = r.kind === "baseline";
    const label = base ? `${pretty(r.model)} (baseline)` : methodTitle(r.model);
    const cls = "name" + (base ? " base" : "") + (r.model === bestModel ? " best" : "");
    const track = h("div", { class: "track" }, h("div", { class: "zero", style: `left:${pct(0)}%` }));
    let value;
    if (r.mean === null) {
      track.append(h("span", { class: "na" }, "n/a: no time order in this dataset"));
      value = h("span", { class: "val" }, "");
    } else {
      const from = Math.min(pct(0), pct(r.mean)), width = Math.abs(pct(r.mean) - pct(0));
      track.append(h("div", {
        class: "bar" + (base ? " base" : "") + (r.mean < 0 ? " neg" : ""),
        style: `left:${from}%;width:${width}%`,
      }));
      if (r.std) {
        track.append(h("div", { class: "whisker", style: `left:${pct(r.mean - r.std)}%;width:${pct(r.mean + r.std) - pct(r.mean - r.std)}%` }));
      }
      track.title = `${label}: ${fmt(r.mean)} +/- ${fmt(r.std || 0)} (${metric})`;
      value = h("span", { class: "val" }, fmt(r.mean), h("span", { class: "sd" }, ` ± ${fmt(r.std || 0)}`));
    }
    grid.append(h("span", { class: cls }, label), track, value);
  }
  return grid;
}

function legend() {
  return h("div", { class: "legend" },
    h("span", {}, h("i", { style: "background:var(--model)" }), "model"),
    h("span", {}, h("i", { style: "background:var(--baseline)" }), "baseline (no learning)"),
    h("span", {}, "whisker = ± 1 standard deviation over seeds"));
}

const sigBadge = (c) => !c ? h("span", { class: "badge" }, "no comparison")
  : c.significant ? h("span", { class: "badge yes" }, "✓ significant")
  : h("span", { class: "badge" }, c.model_is_better ? "not significant" : "baseline not beaten");

// -------------------------------------------------------------------- views
function reportBlock(entry) {
  return h("p", { class: "report" }, entry.text, h("span", { class: "src" }, "Template text. Numbers verified against the statistics."));
}

function datasetCard(domain, name, d) {
  const c = d.comparison;
  const rep = S.report.domains[domain]?.datasets[name];
  const card = h("section", { class: "card" },
    h("h3", {}, pretty(name), " ", sigBadge(c)),
    h("div", { class: "meta" },
      `${d.task} · ${d.split === "walk_forward" ? `walk-forward, ${d.n_folds} test blocks` : "random train/test split"} · ${d.n_seeds} seeds`),
    rep ? reportBlock(rep) : null);
  for (const metric of d.metrics) {
    const dir = LOWER_IS_BETTER.has(metric) ? "lower is better" : "higher is better";
    const primary = metric === d.primary_metric ? ", used for ranking" : "";
    card.append(h("div", { class: "metric-title" }, metric, h("span", {}, `  (${dir}${primary})`)),
      barList(d.table[metric], metric, metric === d.primary_metric && c ? c.best_model : null));
  }
  return card;
}

function domainView(domain) {
  const dom = S.stats.domains[domain];
  const out = [h("h2", {}, S.domainTitles[domain] || domain)];
  const rep = S.report.domains[domain];
  if (rep) out.push(h("p", {}, rep.text));
  out.push(legend());
  for (const [name, d] of Object.entries(dom.datasets)) out.push(datasetCard(domain, name, d));
  return out;
}

function rankChart(f) {
  const k = f.n_methods, pos = (r) => ((r - 1) / (k - 1)) * 100;
  const grid = h("div", { class: "ranks" });
  grid.append(h("span", { class: "small" }, "critical difference"),
    h("div", { class: "line" }, h("div", { class: "ruler", style: `left:0;width:${pos(1 + f.critical_difference)}%` })),
    h("span", { class: "val small" }, f.critical_difference.toFixed(2)));
  for (const [m, r] of Object.entries(f.average_ranks)) {
    const line = h("div", { class: "line", title: `${methodTitle(m)}: average rank ${r.toFixed(2)}` },
      h("div", { class: "dot", style: `left:${pos(r)}%` }));
    grid.append(h("span", { class: "name" }, m === "linear_model" ? "Linear / logistic regression" : methodTitle(m)),
      line, h("span", { class: "val" }, r.toFixed(2)));
  }
  return grid;
}

function overviewView() {
  const out = [h("h2", {}, "Do the methods differ?"), h("p", {}, S.report.overall.text)];
  const f = S.stats.overall.friedman;
  if (f) {
    out.push(h("section", { class: "card" },
      h("h3", {}, `Average rank over ${f.n_datasets} datasets (1 = best, left)`),
      h("div", { class: "meta" }, "Two methods whose dots are closer together than the black bar are not significantly different. " +
        "Linear and logistic regression share one row: each only plays on its own kind of task."),
      rankChart(f)));
  }
  out.push(h("h2", {}, "Did learning beat the baselines?"),
    h("p", {}, "For each dataset: the best model against the best baseline on the ranking metric. " +
      "“Significant” means the difference passed a statistical test after correcting for the number of datasets tested."));
  const rows = [];
  for (const [domain, dom] of Object.entries(S.stats.domains)) {
    for (const [name, d] of Object.entries(dom.datasets)) {
      const c = d.comparison;
      if (!c) continue;
      rows.push(h("tr", {},
        h("td", {}, S.domainTitles[domain] || domain), h("td", {}, pretty(name)), h("td", {}, d.primary_metric),
        h("td", {}, methodTitle(c.best_model)), h("td", { class: "num" }, fmt(c.best_model_mean)),
        h("td", {}, pretty(c.best_baseline)), h("td", { class: "num" }, fmt(c.best_baseline_mean)),
        h("td", { class: "num" }, c.p_holm === null || c.p_holm === undefined ? "n/a" : c.p_holm.toFixed(3)),
        h("td", {}, sigBadge(c))));
    }
  }
  out.push(h("div", { class: "card scroll" }, h("table", {},
    h("thead", {}, h("tr", {}, ["Domain", "Dataset", "Metric", "Best model", "Score", "Best baseline", "Score", "p (corrected)", "Verdict"].map((t) => h("th", {}, t)))),
    h("tbody", {}, rows))));
  return out;
}

function methodsView() {
  const out = [h("h2", {}, "The seven methods"),
    h("p", {}, "Each method lives in its own file, which holds its explanation, the exact definition the experiment runs, " +
      "and the code that drew the picture below. In every picture one setting goes from too simple to too flexible.")];
  for (const m of S.methods) {
    out.push(h("section", { class: "card method" },
      h("h3", {}, m.title),
      h("div", { class: "chips" },
        m.tasks.map((t) => h("span", { class: "badge" }, t)),
        h("span", { class: "badge" }, "tuned: " + m.tuned.join(", "))),
      h("p", {}, m.idea),
      h("img", { src: m.image, alt: `How ${m.title} behaves as one setting changes`, loading: "lazy" }),
      h("p", { class: "small" }, "Source: ", h("code", {}, m.file),
        m.name === "linear_regression" ? "" : [" · ", h("a", { href: `run.html#mon-${m.name}` }, "Watch it train live →")])));
  }
  return out;
}

// --------------------------------------------------------------------- tabs
const TABS = [["overview", "Overview", overviewView]];
for (const domain of Object.keys(S.stats.domains)) {
  TABS.push([domain, S.domainTitles[domain] || domain, () => domainView(domain)]);
}
TABS.push(["methods", "Methods", methodsView]);

function show(id) {
  const tab = TABS.find((t) => t[0] === id) || TABS[0];
  view.replaceChildren(...tab[2]());
  for (const b of document.querySelectorAll("#tabs button")) b.setAttribute("aria-selected", b.dataset.id === tab[0]);
  history.replaceState(null, "", "#" + tab[0]);
}

// ------------------------------------------------------------------ summary
// The first thing a visitor reads: what was found, what was built, with what.
// Every number comes from the statistics, so this text cannot drift from the results.
function summary() {
  const st = S.stats.settings, f = S.stats.overall && S.stats.overall.friedman;
  const ranks = f ? Object.entries(f.average_ranks).sort((a, b) => a[1] - b[1]) : [];
  const comps = Object.values(S.stats.domains).flatMap((d) => Object.values(d.datasets)).map((d) => d.comparison).filter(Boolean);
  const won = comps.filter((c) => c.significant && c.model_is_better).length;
  const missing = Object.keys(S.domainTitles).filter((d) => !(d in S.stats.domains));
  const titles = Object.fromEntries((S.methods || []).map((m) => [m.name, m.title]));
  const name = (m) => (m === "linear_model" ? "linear / logistic regression" : (titles[m] || pretty(m)).toLowerCase());

  const found = h("ul", {},
    f ? h("li", {}, `The methods do differ: a Friedman test over ${f.n_datasets} datasets gives p = ${f.p_value.toFixed(3)}. `,
      `${cap(name(ranks[0][0]))} ranks best on average (${ranks[0][1].toFixed(2)}), ${name(ranks[ranks.length - 1][0])} worst (${ranks[ranks.length - 1][1].toFixed(2)}).`) : null,
    h("li", {}, `On ${won} of ${comps.length} datasets the best model beats the best simple baseline, and the win survives a corrected significance test.`),
    h("li", {}, `Every model was tuned with the same budget (${st.n_candidates} settings, cross-validated) and every result repeated over ${st.seeds.length} seeds.`),
    missing.length ? h("li", { class: "muted-li" }, `Not published yet: ${missing.map((d) => S.domainTitles[d]).join(", ")}. ` +
      "These runs take hours on a laptop; their protocol is fixed in advance like the rest.") : null);

  const built = h("ul", {},
    h("li", {}, h("b", {}, "A pre-registered study. "), "Rules written before any result, walk-forward splits for time series, " +
      "trading costs, leakage checks, and no claim without a statistical test. ", h("a", { href: "how-it-works.html" }, "How it works")),
    h("li", {}, h("b", {}, "The real models in your browser. "), "Forests, boosted trees and SVMs exported from Python and " +
      "re-run in JavaScript, tested to give the same answers. Play ping pong against them. ", h("a", { href: "practicals.html" }, "Practicals")),
    h("li", {}, h("b", {}, "Six learners from scratch. "), "The classifiers re-implemented in plain JavaScript, training live " +
      "in parallel threads while you watch. ", h("a", { href: "run.html" }, "Run it live")),
    h("li", {}, h("b", {}, "A transformer from scratch. "), "RonGPT, a small GPT-style model written and trained on a laptop, " +
      "answering from fact-checked records. ", h("a", { href: "rongpt.html" }, "Ask RonGPT")));

  document.getElementById("banner").append(h("section", { class: "summary" },
    h("div", {}, h("h2", {}, "What I found"), found),
    h("div", {}, h("h2", {}, "What I built"), built),
    h("p", { class: "stack" }, h("b", {}, "Built with "), "Python, scikit-learn, XGBoost, pandas, SciPy, PyTorch, " +
      "JavaScript (Web Workers, Canvas), pytest. Statistics computed " + S.stats.generated + "."),
    S.quick ? h("div", { class: "banner warn" }, "These numbers come from a quick smoke test, not the full study.") : null));
}
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

function start() {
  const tabs = document.getElementById("tabs");
  for (const [id, label] of TABS) {
    const b = h("button", { role: "tab", "data-id": id }, label);
    b.addEventListener("click", () => show(id));
    tabs.append(b);
  }
  tabs.append(h("a", { href: "run.html", class: "live-link" }, "Run it live"));
  tabs.append(h("a", { href: "practicals.html" }, "Practicals"));
  tabs.append(h("a", { href: "rongpt.html" }, "Ask RonGPT"));
  tabs.append(h("a", { href: "how-it-works.html" }, "How it works"));

  summary();
  document.getElementById("source").textContent = `Data: ${S.source.stats}. Report: ${S.source.report}.`;
  show(location.hash.slice(1) || "overview");
}

if (!S) {
  view.append(h("div", { class: "banner warn" }, "No data yet. Run:  python run.py dashboard"));
} else {
  start();
}
