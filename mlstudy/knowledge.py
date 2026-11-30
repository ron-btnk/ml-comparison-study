"""The knowledge base: everything about the experiment, as small "cards".

WHY THIS EXISTS
    RonGPT (the study's small language model) must answer questions about the
    experiment truthfully. A model with a few million parameters cannot hold
    hundreds of exact scores in its weights: asked for one, it would produce a
    plausible-looking number, which is the opposite of what a study needs.
    So the facts are kept OUTSIDE the model, in this knowledge base. A
    question is answered by finding the cards that match it; the wording can
    come from the language model, but the facts always come from here.

WHAT A CARD IS
    {id, kind, title, keywords, text, facts, verified}
      text      a complete, self-contained answer
      keywords  the names a question would use (model, dataset, metric, ...)
      facts     every number in `text`, as display text
      verified  True  = text was built from computed numbers and every number
                        in it was checked against `facts`
                None  = hand-written explanation (glossary, decisions, rules)

WHERE THE FACTS COME FROM (nothing is typed in twice)
    config.yaml            settings, datasets, tickers, costs
    results/stats_*.json   every score, rank, test and verdict
    mlstudy/methods/*.py   what each method is and what is tuned
    mlstudy/loaders/*.py   what each dataset is
    mlstudy/glossary.py    what each concept means
    DECISIONS.md           judgment calls and changes
    README.md              the fixed rules
    results/leakage_*.csv  the leakage checks
    results/<domain>_*.csv which settings each model chose, how long it took,
                           how many rows it was trained and tested on
    README.md tables       which command does what, which file holds what

The output is docs/data/knowledge.js, read by the "Ask RonGPT" page.
"""

from __future__ import annotations

import json
import re
from itertools import combinations
from pathlib import Path

import pandas as pd

from .config import ROOT, dataset_settings, path_of
from .errors import StudyError
from .glossary import GLOSSARY
from .loaders import LOADERS
from .methods import MODULES
from .report import dataset_report, make_block, overall_report, pretty, verify
from .results import fmt
from .stats import LINEAR_MEMBERS, LINEAR_SLOT, latest_stats

LOWER_IS_BETTER = {"rmse", "mae"}


def _one_line(text: str) -> str:
    return " ".join((text or "").split())


def _section(doc: str, start: str, end: str | None) -> str:
    """The part of a method file's top comment between two headings."""
    if start not in doc:
        return ""
    part = doc.split(start, 1)[1]
    if end and end in part:
        part = part.split(end, 1)[0]
    return _one_line(part).replace("`", "")


class Cards:
    """Collects cards and checks the numbers of every computed one."""

    def __init__(self):
        self.items: list[dict] = []
        self.failures: list[tuple[str, list[str]]] = []

    def add(self, id: str, kind: str, title: str, text: str, keywords: list[str], facts: dict | None = None):
        verified = None
        if facts is not None:
            ok, wrong = verify(text, {k: str(v) for k, v in facts.items()})
            verified = ok
            if not ok:
                self.failures.append((id, wrong))
        words = sorted({k.lower() for k in keywords if k})
        self.items.append({"id": id, "kind": kind, "title": title, "text": _one_line(text),
                           "keywords": words, "facts": facts or {}, "verified": verified})


# ------------------------------------------------------------------ the setup
def setup_cards(cards: Cards, cfg: dict) -> None:
    seeds, t, sp = cfg["seeds"], cfg["tuning"], cfg["splits"]
    cards.add("setup-seeds", "setup", "Seeds and repeats",
              f"Every experiment is repeated with {len(seeds)} random seeds ({', '.join(map(str, seeds))}). Results are "
              "reported as the mean plus or minus the standard deviation over those seeds.",
              ["seeds", "seed", "repeats", "how many times", "runs", "reproducible"],
              {"n": len(seeds), "seeds": " ".join(map(str, seeds))})
    cards.add("setup-budget", "setup", "Tuning budget",
              f"Each model may try {t['n_candidates']} hyperparameter settings, chosen by random search and scored with "
              f"{t['cv_folds']}-fold cross-validation on the training part. The budget is identical for every model.",
              ["tuning budget", "budget", "candidates", "hyperparameter", "random search", "cross-validation", "folds",
               "fair", "fairness"], {"n": t["n_candidates"], "folds": t["cv_folds"]})
    wf = sp["walk_forward"]
    cards.add("setup-splits", "setup", "How data is split",
              f"Ordinary tables use a random train/test split per seed with {sp['shuffle']['test_size']} of the rows held "
              f"out for testing. Time-ordered data uses walk-forward splitting with {wf['n_folds']} consecutive test "
              f"blocks, the first starting after {wf['min_train_fraction']} of the rows, and it is never shuffled.",
              ["split", "splits", "train test", "test size", "walk-forward", "shuffle", "holdout"],
              {"test": sp["shuffle"]["test_size"], "folds": wf["n_folds"], "min": wf["min_train_fraction"]})
    cards.add("setup-models", "setup", "The methods compared",
              f"{len(MODULES)} methods are compared: " + ", ".join(m.MODEL.title for m in MODULES) + ". Linear regression "
              "only does regression and logistic regression only does classification, so each sits out the other track.",
              ["models", "methods", "algorithms", "which models", "how many models", "seven"], {"n": len(MODULES)})
    # Two overview cards for the broad questions ("how was the experiment done?",
    # "how were the models compared?"), which no single detail card answers.
    cards.add("setup-protocol", "setup", "How the experiment was run",
              f"Every method goes through the same steps on every dataset. The data is split into a training part and "
              f"a test part that stays hidden. Each method tries {t['n_candidates']} settings, each scored by "
              f"{t['cv_folds']}-fold cross-validation on the training part only. The best setting is trained once and "
              f"scored once on the hidden test part. Everything is repeated with {len(seeds)} seeds, and market data "
              "is split by time (walk-forward) instead of shuffled.",
              ["how was the experiment conducted", "how was it done", "how did you test", "procedure", "protocol",
               "method of the study", "experiment", "conducted", "process", "steps", "how it works", "test", "tested",
               "evaluation", "algorithms", "setup"],
              {"n": t["n_candidates"], "folds": t["cv_folds"], "seeds": len(seeds)})
    cards.add("setup-comparison", "setup", "How the methods were compared",
              f"Each method is scored on unseen test data with the same metrics, averaged over {len(seeds)} seeds. "
              f"On every dataset the best method is compared with the best baseline using a corrected t-test. Across "
              f"datasets, a Friedman test checks whether the methods' ranks differ, and a Nemenyi post-hoc test says "
              f"which pairs differ. A difference counts only if its p-value is below {cfg['stats']['alpha']}.",
              ["how were the models compared", "how were the methods compared", "comparison", "compared", "compare",
               "how do you know which is best", "fair comparison", "statistics", "statistical test", "ranking"],
              {"seeds": len(seeds), "alpha": cfg["stats"]["alpha"]})
    cards.add("setup-baselines", "setup", "The baselines",
              f"Every task has {len(cfg['baselines'])} baselines: " + ", ".join(pretty(b) for b in cfg["baselines"]) +
              ". On market data the majority baseline is 'always up'. Same-as-yesterday is n/a where rows have no time order.",
              ["baselines", "baseline", "which baselines", "how many baselines"], {"n": len(cfg["baselines"])})
    n_data = sum(len(d.get("datasets") or {}) for d in cfg["domains"].values())
    cards.add("setup-domains", "setup", "Domains and datasets",
              f"The study covers {len(cfg['domains'])} domains and {n_data} datasets: " +
              "; ".join(f"{d.get('title', k)} ({', '.join(pretty(n) for n in (d.get('datasets') or {}))})"
                        for k, d in cfg["domains"].items()) + ".",
              ["domains", "datasets", "how many datasets", "which datasets", "data", "tasks"],
              # Titles such as "Markets, 3 to 12 months" contain numbers of their own.
              {"domains": len(cfg["domains"]), "datasets": n_data,
               "titles": " ".join(str(d.get("title", k)) for k, d in cfg["domains"].items())})
    cards.add("setup-alpha", "setup", "Significance level",
              f"A result is called statistically significant when its p-value is below alpha = {cfg['stats']['alpha']}.",
              ["alpha", "significance level", "p-value threshold"], {"alpha": cfg["stats"]["alpha"]})
    lim = cfg["limits"]["svm_max_iter"]
    cards.add("setup-svm-limit", "setup", "SVM iteration limit",
              f"The support vector machine's solver is stopped after {lim:,} iterations. Without that limit, some settings "
              "trained for minutes on noisy market data.", ["svm", "max_iter", "limit", "iterations", "slow"], {"n": f"{lim:,}"})
    m = cfg.get("markets")
    if m:
        c = m["cost_bps"]
        cards.add("setup-markets", "setup", "Market data and costs",
                  f"Market data comes from Yahoo Finance for the stocks {', '.join(m['stocks'])} and the currency pairs "
                  f"{', '.join(t.replace('=X', '') for t in m['forex'])}, from {m['start']} to {m['end']}. A trade costs "
                  f"{c['stocks']} basis points for stocks and {c['forex']} for forex, charged on every change of position. "
                  "It is a paper study: no orders are placed and no real money is involved.",
                  ["markets", "tickers", "stocks", "forex", "currency", "costs", "trading costs", "basis points", "yahoo",
                   "dates", "real money"] + m["stocks"] + [t.replace("=X", "") for t in m["forex"]], None)


# ---------------------------------------------------------------- the methods
def method_cards(cards: Cards) -> None:
    for module in MODULES:
        spec, doc = module.MODEL, module.__doc__ or ""
        file_name = module.__name__.rsplit(".", 1)[-1]
        names = [spec.name, spec.title, pretty(spec.name), file_name.replace("_", " ")]
        idea = _section(doc, "The idea", "What is tuned")
        cards.add(f"method-{spec.name}", "method", f"{spec.title}: the idea", f"{spec.title}. {idea}",
                  names + ["how does it work", "what is", "explain", "idea"])
        tuned = _section(doc, "What is tuned", "Strengths / weaknesses")
        grid = "; ".join(f"{k.replace('regressor__', '')}: {', '.join(_grid_value(v) for v in vals)}"
                         for k, vals in spec.grid.items())
        cards.add(f"method-{spec.name}-tuning", "method", f"{spec.title}: what is tuned",
                  f"For {spec.title} the search tunes: {tuned} Values tried: {grid}.",
                  names + ["tuned", "tuning", "hyperparameters", "grid", "settings", "parameters"] + list(spec.grid))
        pros = _section(doc, "Strengths / weaknesses", "Why")
        pros = pros.split("Reuse:")[0].split("Two practical details")[0]
        cards.add(f"method-{spec.name}-pros", "method", f"{spec.title}: strengths and weaknesses",
                  f"{spec.title}, strengths (+) and weaknesses (-): {pros}",
                  names + ["strengths", "weaknesses", "advantages", "disadvantages", "pros", "cons", "good at", "bad at"])
        tasks = " and ".join(sorted(spec.builders))
        scale = "Its features are scaled first." if spec.needs_scaling else "It needs no feature scaling."
        cards.add(f"method-{spec.name}-use", "method", f"{spec.title}: where it takes part",
                  f"{spec.title} takes part in {tasks} tasks. {scale} Its definition and picture are in "
                  f"mlstudy/methods/{file_name}.py.",
                  names + ["tasks", "classification", "regression", "scaling", "scaled", "file", "code", "sits out"])


def _grid_value(v) -> str:
    return "none" if v is None else f"{v:g}" if isinstance(v, float) else str(v)


# --------------------------------------------------------------- the datasets
def dataset_cards(cards: Cards, cfg: dict, stats: dict) -> None:
    for domain, dom in cfg["domains"].items():
        for name in dom.get("datasets") or {}:
            s = dataset_settings(cfg, domain, name)
            loader = LOADERS.get(s.get("loader", name))
            what = _one_line((loader.__doc__ or "").split("\n\n")[0]) if loader else ""
            d = stats["domains"].get(domain, {}).get("datasets", {}).get(name)
            how = ""
            if d:
                split = "walk-forward splitting" if d["split"] == "walk_forward" else "a random train/test split"
                how = f" It is a {d['task']} task evaluated with {split}."
            cards.add(f"dataset-{name}", "dataset", f"Dataset: {pretty(name)}",
                      f"{pretty(name).capitalize()} ({dom.get('title', domain)}). {what}{how} Reported metrics: "
                      f"{', '.join(s['metrics'])}; models are tuned on {s['tune_on']}.",
                      [name, pretty(name), domain, dom.get("title", domain), "dataset", "what is", "about", "source",
                       "metric", "metrics", "measured"]
                      + s["metrics"])


# ----------------------------------------------------------------- the results
def result_cards(cards: Cards, cfg: dict, stats: dict) -> None:
    titles = {m.MODEL.name: m.MODEL.title for m in MODULES}
    wins: dict[str, list[str]] = {}
    for domain, dom in stats["domains"].items():
        dom_title = cfg["domains"][domain].get("title", domain)
        for name, d in dom["datasets"].items():
            keys = [name, pretty(name), domain, dom_title]
            block = make_block(domain, name, d)
            if block:
                wins.setdefault(block["best_model"], []).append(name)
                cards.add(f"result-{name}", "result", f"Result: {pretty(name)}", dataset_report(block),
                          keys + ["best", "winner", "top", "result", "baseline", "beat", "significant", "p-value",
                                  "test", "learning", block["best_model"],
                                  titles.get(block["best_model"], ""), block["baseline"], d["primary_metric"]], block)
            # One card per model (and baseline) on this dataset, with its rank.
            pm = d["primary_metric"]
            rows = [r for r in d["table"][pm] if r["mean"] is not None]
            models = sorted((r for r in rows if r["kind"] == "model"), key=lambda r: r["mean"],
                            reverse=pm not in LOWER_IS_BETTER)
            for rank, r in enumerate(models, 1):
                parts, facts = [], {"rank": rank, "k": len(models), "seeds": d["n_seeds"]}
                for metric in d["metrics"]:
                    row = next((x for x in d["table"][metric] if x["model"] == r["model"]), None)
                    if row and row["mean"] is not None:
                        facts[f"{metric}_mean"], facts[f"{metric}_std"] = fmt(row["mean"]), fmt(row["std"] or 0)
                        parts.append(f"{metric} {fmt(row['mean'])} (+/- {fmt(row['std'] or 0)})")
                title = titles.get(r["model"], pretty(r["model"]))
                cards.add(f"score-{name}-{r['model']}", "score", f"{title} on {pretty(name)}",
                          f"On {pretty(name)}, {title} scored {', '.join(parts)}, averaged over {d['n_seeds']} seeds. "
                          f"On {pm} it ranked {rank} of {len(models)} models.",
                          keys + [r["model"], title, pretty(r["model"]), "score", "scored", "how did", "rank", "performance"]
                          + d["metrics"], facts)
            for r in (x for x in d["table"][pm] if x["kind"] == "baseline"):
                if r["mean"] is None:
                    text, facts = (f"On {pretty(name)} the {pretty(r['model'])} baseline is n/a, because the rows of this "
                                   "dataset have no time order."), {}
                else:
                    facts = {"mean": fmt(r["mean"]), "std": fmt(r["std"] or 0)}
                    text = (f"On {pretty(name)}, the {pretty(r['model'])} baseline scored {pm} {fmt(r['mean'])} "
                            f"(+/- {fmt(r['std'] or 0)}).")
                cards.add(f"score-{name}-{r['model']}", "score", f"{pretty(r['model'])} baseline on {pretty(name)}", text,
                          keys + [r["model"], pretty(r["model"]), "baseline", "score", pm], facts)

    # Each method across the whole study.
    f = stats["overall"]["friedman"]
    if f:
        ranks = f["average_ranks"]
        order = list(ranks)
        for slot, rank in ranks.items():
            members = list(LINEAR_MEMBERS) if slot == LINEAR_SLOT else [slot]
            for model in members:
                title = titles.get(model, pretty(model))
                won = wins.get(model, [])
                shared = " (linear and logistic regression share one rank slot)" if slot == LINEAR_SLOT else ""
                won_text = (f"It was the best model on {len(won)} dataset(s): {', '.join(pretty(w) for w in won)}."
                            if won else "It was not the best model on any dataset.")
                cards.add(f"overall-{model}", "overall", f"{title}: overall standing",
                          f"{title} has an average rank of {rank:.2f} over {f['n_datasets']} datasets, position "
                          f"{order.index(slot) + 1} of {f['n_methods']} methods{shared}. {won_text}",
                          [model, title, pretty(model), "overall", "average rank", "rank", "how good", "standing", "wins"],
                          {"rank": f"{rank:.2f}", "n": f["n_datasets"], "pos": order.index(slot) + 1,
                           "k": f["n_methods"], "won": len(won)})
        text, facts = overall_report(stats)
        cards.add("overall-friedman", "overall", "Do the methods differ?", text,
                  ["friedman", "differ", "difference between methods", "overall", "best method", "which method is best",
                   "winner", "ranking", "post-hoc", "nemenyi"], facts)
        listing = ", ".join(f"{i}. {titles.get(m, 'linear / logistic regression')} ({r:.2f})"
                            for i, (m, r) in enumerate(ranks.items(), 1))
        cards.add("overall-ranking", "overall", "Ranking of the methods",
                  f"Average ranks over {f['n_datasets']} datasets, best first: {listing}. Two methods differ significantly "
                  f"only if their ranks are more than the critical difference of {f['critical_difference']:.2f} apart.",
                  ["ranking", "rank", "order", "leaderboard", "best to worst", "worst", "top", "critical difference"],
                  {"n": f["n_datasets"], "cd": f"{f['critical_difference']:.2f}",
                   **{f"r{i}": f"{r:.2f}" for i, r in enumerate(ranks.values())},
                   **{f"i{i}": i for i in range(1, len(ranks) + 1)}})
        # Every pair of methods, compared.
        for pair in f["pairs"]:
            a, b = pair["better"], pair["worse"]
            ta, tb = (titles.get(x, "linear / logistic regression") for x in (a, b))
            verdict = ("a statistically significant difference" if pair["significant"] and f["significant"]
                       else "not a statistically significant difference")
            cards.add(f"pair-{a}-{b}", "pair", f"{ta} versus {tb}",
                      f"{ta} has the better average rank ({ranks[a]:.2f}) compared with {tb} ({ranks[b]:.2f}), a gap of "
                      f"{pair['rank_gap']:.2f}. The post-hoc test gives p = {pair['p_value']:.4f}: {verdict}.",
                      [a, b, ta, tb, pretty(a), pretty(b), "versus", "vs", "compare", "comparison", "better than", "or"]
                      + (list(LINEAR_MEMBERS) + ["linear regression", "logistic regression"]
                         if LINEAR_SLOT in (a, b) else []),
                      {"ra": f"{ranks[a]:.2f}", "rb": f"{ranks[b]:.2f}", "gap": f"{pair['rank_gap']:.2f}",
                       "p": f"{pair['p_value']:.4f}"})

    for domain, dom in stats["domains"].items():
        blocks = [b for b in (make_block(domain, n, d) for n, d in dom["datasets"].items()) if b]
        if not blocks:
            continue
        title = cfg["domains"][domain].get("title", domain)
        ahead, sig = sum(b["model_is_better"] for b in blocks), sum(b["significant"] for b in blocks)
        best = "; ".join(f"{pretty(b['dataset'])}: {titles.get(b['best_model'], b['best_model'])}" for b in blocks)
        cards.add(f"domain-{domain}", "domain", f"Domain: {title}",
                  f"{title} has {len(blocks)} datasets. The best model beat the best baseline on {ahead} of {len(blocks)}, "
                  f"and significantly on {sig} of {len(blocks)}. Best model per dataset: {best}.",
                  [domain, title, "domain", "summary", "overview", "best", "baseline"],
                  {"n": len(blocks), "ahead": ahead, "sig": sig, "title": title})


# ------------------------------------------------ decisions, rules and leakage
def document_cards(cards: Cards, cfg: dict) -> None:
    decisions = ROOT / "DECISIONS.md"
    if decisions.exists():
        text = decisions.read_text(encoding="utf-8")
        for num, what, why in re.findall(r"^\|\s*(\d+)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*$", text, flags=re.M):
            what_plain = what.replace("**", "").replace("`", "")
            cards.add(f"decision-{num}", "decision", f"Decision {num}", f"{what_plain} Reason: {why.replace('`', '')}",
                      # Keywords: the longer (more specific) words of the decision itself.
                      ["decision", "why", "choice", "judgment"] + re.findall(r"[a-z][a-z-]{5,}", what_plain.lower()))
        for heading, body in re.findall(r"^### (.+?)\n(.+?)(?=^### |\Z)", text, flags=re.M | re.S):
            cards.add(f"change-{len(cards.items)}", "decision", f"Change after a result: {heading}",
                      body.replace("**", "").replace("`", "").replace("\n- ", " "),
                      ["change", "changed", "after seeing", "tuning metric", "decision", "why", "honest", "f1", "roc-auc"])
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if "Rules (fixed before running anything)" in readme:
        rules = readme.split("Rules (fixed before running anything)", 1)[1].split("Planned dashboard", 1)[0]
        lines = [r.strip() for r in rules.strip().splitlines() if r.strip()]
        cards.add("rules", "rule", "The fixed rules of the study",
                  "The rules fixed in the README before any results: " + " ".join(f"({i}) {r}" for i, r in enumerate(lines, 1)),
                  ["rules", "rule", "fixed", "frozen", "plan", "readme", "pre-registration", "promises"])
    files = sorted(path_of(cfg, "results_dir").glob("leakage_2*.csv"))
    if files:
        report = pd.read_csv(files[-1])
        kinds = sorted({re.sub(r"\s*\[.*\]$", "", c) for c in report["check"]})
        failed = report[~report["passed"]]
        outcome = ("All of them passed." if failed.empty else
                   f"{len(failed)} did not pass: " + "; ".join(f"{r.dataset} ({r.check})" for r in failed.itertuples()) + ".")
        cards.add("leakage", "leakage", "Data-leakage checks",
                  f"The market datasets went through {len(report)} leakage checks of {len(kinds)} kinds: "
                  f"{', '.join(kinds)}. {outcome} The checks are described at the top of mlstudy/leakage.py.",
                  ["leakage", "leak", "checks", "checked", "future", "look-ahead", "cheating", "trust", "markets"],
                  {"n": len(report), "kinds": len(kinds), "failed": len(failed)})


# ------------------------------------------- details of the runs themselves
def run_detail_cards(cards: Cards, cfg: dict, stats: dict) -> None:
    """From the raw result files: the settings each model chose, training
    time, and dataset sizes. These answer "what did the search pick?" and
    "how long did it take?"."""
    titles = {m.MODEL.name: m.MODEL.title for m in MODULES}
    results_dir = path_of(cfg, "results_dir")
    for domain, file_name in stats.get("result_files", {}).items():
        path = results_dir / file_name
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df[df["metric"] == df.groupby("dataset")["metric"].transform("first")]   # one row per fitted model
        dom_title = cfg["domains"][domain].get("title", domain)
        for name, d in df.groupby("dataset", sort=False):
            keys = [name, pretty(name), domain, dom_title]
            n_train, n_test = int(d["n_train"].max()), int(d["n_test"].max())
            folds = int(d["fold"].nunique())
            split = (f"{folds} walk-forward test blocks; the largest training window has {n_train:,} rows and each test "
                     f"block about {n_test:,}" if folds > 1 else f"{n_train:,} training rows and {n_test:,} test rows per seed")
            cards.add(f"size-{name}", "run", f"Size of {pretty(name)}",
                      f"{pretty(name).capitalize()} was evaluated with {split}.",
                      keys + ["size", "rows", "how many rows", "how big", "samples", "examples", "training rows", "test rows"],
                      {"train": f"{n_train:,}", "test": f"{n_test:,}", "folds": folds})
            models = d[d["kind"] == "model"]
            slowest = models.groupby("model")["fit_seconds"].mean().sort_values(ascending=False)
            if len(slowest):
                listing = ", ".join(f"{titles.get(m, m)} {sec:.1f}" for m, sec in slowest.items())
                cards.add(f"time-{name}", "run", f"Training time on {pretty(name)}",
                          f"Average seconds to tune and fit one model on {pretty(name)} (including the search over "
                          f"{int(models['n_candidates'].max())} settings), slowest first: {listing}.",
                          keys + ["time", "how long", "seconds", "slow", "slowest", "fast", "fastest", "speed", "duration"],
                          {"n": int(models["n_candidates"].max()), **{m: f"{sec:.1f}" for m, sec in slowest.items()}})
            for model, runs in models.groupby("model"):
                counts = runs["best_params"].value_counts()
                chosen, times = counts.index[0], int(counts.iloc[0])
                try:
                    params = json.loads(chosen)
                except (TypeError, json.JSONDecodeError):
                    continue
                shown = ", ".join(f"{k.replace('regressor__', '')} = {_grid_value(v)}" for k, v in params.items())
                title = titles.get(model, pretty(model))
                cards.add(f"params-{name}-{model}", "run", f"Settings chosen for {title} on {pretty(name)}",
                          f"On {pretty(name)}, the search most often chose these settings for {title}: {shown} "
                          f"(picked in {times} of {len(runs)} runs; other runs chose other settings).",
                          keys + [model, title, pretty(model), "settings", "chosen", "best parameters", "hyperparameters",
                                  "picked", "selected", "tuned", "best_params"] + list(params),
                          {"times": times, "runs": len(runs), "params": shown})


def howto_cards(cards: Cards) -> None:
    """The README's two tables: which command does what, which file holds what."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for a, b in re.findall(r"^\|\s*(`[^|]+`)\s*\|\s*(.+?)\s*\|\s*$", readme, flags=re.M):
        a, b_plain = a.replace("`", ""), b.replace("`", "")
        # Keywords: the words of the command or path itself. The description
        # is searchable too, as ordinary card text.
        own_words = re.findall(r"[a-z]{4,}", a.lower())
        if a.startswith(("python", "pytest")):
            cards.add(f"command-{len(cards.items)}", "howto", f"Command: {a}", f"The command `{a}` does this: {b_plain}.",
                      ["command"] + own_words + re.findall(r"[a-z]{5,}", b_plain.lower())[:4])
        else:
            cards.add(f"file-{len(cards.items)}", "howto", f"Where: {a}", f"{a} contains: {b_plain}.",
                      ["where", "file", "folder", "code"] + own_words + re.findall(r"[a-z]{5,}", b_plain.lower())[:6])
    cards.add("howto-run", "howto", "How to run the whole study",
              "To run the study: activate the environment, then `python run.py all` runs every domain (this takes hours; "
              "each domain saves its results when it finishes). Afterwards `python run.py finish` produces the statistics, "
              "charts, leakage report, knowledge base and dashboard. Open docs/index.html to see the results. "
              "`python run.py <domain> --quick` is a fast smoke test that is never used for reporting.",
              ["how do i run", "run the study", "reproduce", "start", "commands", "steps", "rerun", "quick"])
    cards.add("howto-tickers", "howto", "How to change the stocks or currencies",
              "Edit the `stocks` and `forex` lists in the `markets` section of config.yaml (Yahoo Finance symbols; currency "
              "pairs end in =X), then re-run the two market domains and `python run.py finish`. Changing tickers after "
              "seeing results is a change to the study and belongs in DECISIONS.md.",
              ["change tickers", "other stocks", "different stocks", "add a stock", "currencies", "config", "edit"])



def glossary_cards(cards: Cards) -> None:
    for term, (aliases, text) in GLOSSARY.items():
        cards.add(f"concept-{term.replace(' ', '-').replace('/', '-')}", "concept", term.capitalize(), text,
                  [term] + aliases + ["what is", "what does", "mean", "explain", "define", "why"])


def self_cards(cards: Cards, cfg: dict) -> None:
    """What RonGPT is, so it can answer questions about itself honestly."""
    cards.add("rongpt-who", "rongpt", "Who is RonGPT?",
              "I am RonGPT, the question-answering part of this study. I answer from a knowledge base that holds every "
              "score, setting, decision and explanation of the experiment. You pick a question, the record that answers it is looked up, "
              "and my own small language model, trained from scratch on this computer, reads it and writes "
              "the answer word by word, so it is a little different each time. Every number I state is checked "
              "against the record. "
              "No outside AI service or API key is involved.",
              ["rongpt", "who are you", "what are you", "your name", "yourself", "about you", "chatbot", "assistant"])
    cards.add("rongpt-limits", "rongpt", "What RonGPT cannot do",
              "I only know this experiment. I cannot answer general questions, give medical or financial advice, or "
              "discuss results that were never computed. If a question does not match anything in my knowledge base I "
              "say so instead of guessing.",
              ["limits", "cannot", "can't", "limitations", "what can you do", "help", "advice", "trust you", "hallucinate"])


def learning_cards(cards: Cards, cfg: dict) -> None:
    """The ping pong models that learn from their own games (mlstudy/learning.py).
    Read from models/learning/; no cards if learning has not been started."""
    from .learning import history, learning_dir
    refs_path = learning_dir(dict(cfg, quick=False)) / "references.json"
    h = history(dict(cfg, quick=False))
    tested = h[h["return_rate"].notna()] if len(h) else h
    cards.add("learning-how", "concept", "Learning from their own games: how it works",
              "Besides the main comparison, every ping pong model also learns by playing (an exploratory addition, "
              "not part of the pre-registered plan). Each decision moment is labelled afterwards with where the ball "
              "really arrived: up, down or stay. No expert labels are used. Generation 0 starts from random play; "
              "each generation plays games against the Expert and against itself, adds them to its own experience and "
              "retrains. Matches you play against a learning model in the game window are learned from too. Start it "
              "with python run.py learn.",
              ["learning", "learn", "self-play", "own games", "improve", "improving", "generation", "generations",
               "hindsight", "experience", "keep improving", "train on games", "selfplay"])
    if tested.empty or not refs_path.exists():
        return
    refs = json.loads(refs_path.read_text())
    lines, facts = [], {}
    for i, (name, d) in enumerate(tested.groupby("model", sort=False)):
        first, last = d.iloc[0], d.iloc[-1]
        title = {m.MODEL.name: m.MODEL.title for m in MODULES}[name]
        study = refs["study"].get(name)
        f = {"gen": int(last["generation"]), "now": _percent(last["return_rate"]), "start": _percent(first["return_rate"]),
             "moments": f"{int(last['moments']):,}", "games": f"{int(last['games']):,}"}
        text = (f"{title}, learning version: generation {f['gen']}, {f['moments']} moments from {f['games']} games. "
                f"It returns {f['now']}% of the balls in the test against the Expert, up from {f['start']}% at the start.")
        if study is not None:
            f["study"] = _percent(study)
            text += f" The same model taught by the expert in the study returns {f['study']}%."
        cards.add(f"learning-{name}", "result", f"Learning: {title}", text,
                  ["learning", "learn", "self-play", "generation", "improve", "own games", "return rate", name,
                   *title.lower().split()], f)
        lines.append(f"{title} {f['now']}%")
        facts.update({f"{name}_now": f["now"]})
    facts.update({"random": _percent(refs["random"]), "expert": _percent(refs["expert"])})
    cards.add("learning-overall", "result", "Learning from their own games: where they stand",
              "Return rates in the test against the Expert, latest generation: " + ", ".join(lines) +
              f". For reference, Random Rick returns {facts['random']}% and the Expert {facts['expert']}%.",
              ["learning", "learn", "self-play", "own games", "improve", "improving", "progress", "generation",
               "how is the learning going", "keep improving", "best learner"], facts)


def _percent(fraction) -> str:
    return f"{100 * float(fraction):.1f}"



# ------------------------------------------------------------------ how it was built
def build_cards(cards: Cards, cfg: dict) -> None:
    """How the project itself was made. Plain facts about the code; the empty
    facts dict means any number slipped into these texts fails the build."""
    add = lambda id, title, text, kw: cards.add(id, "build", title, text, kw, {})   # noqa: E731
    add("build-overview", "How the project was built",
        "The study is written in Python. scikit-learn provides six of the methods and XGBoost the gradient boosting; "
        "pandas, NumPy and SciPy do the data handling and the statistics. One entry point, run.py, runs every step, "
        "and every setting lives in one file, config.yaml. Each run saves a new results file named with its date and "
        "time, so no result is ever overwritten.",
        ["built", "build", "made", "python", "code", "tools", "libraries", "technology", "stack"])
    add("build-plan", "Planning before coding",
        "The plan and its rules were written in the README before any code or results existed: the same tuning budget "
        "for every method, walk-forward splits for markets, costs included, and a statistical test before any claim. "
        "Every later judgment call is logged in DECISIONS.md, and changes made after seeing a result are marked as such.",
        ["plan", "planning", "pre-registered", "rules", "decisions", "honest"])
    add("build-order", "The order it was built in",
        "First the project setup and the medical datasets, then the day-to-day and game datasets, then the markets. "
        "After that came the statistics and charts, then the results website. RonGPT, the hands-on practicals, the live "
        "run in the browser, the control panel and the hosting were added on top of the finished study.",
        ["order", "phases", "steps", "timeline", "first", "history"])
    add("build-website", "How the website works",
        "The website is plain HTML, CSS and JavaScript, with no framework and no server. The trained models are exported "
        "from Python as numbers (coefficients, trees, support vectors) into data files, and the browser rebuilds the very "
        "same predictions from them. Tests check that the browser gives the same answers as Python before anything is published.",
        ["website", "web", "browser", "html", "javascript", "frontend", "pages"])
    add("build-live", "How the live run was built",
        "For the live run page, the six classification methods were written again from scratch in JavaScript, with no "
        "libraries, following the scikit-learn and XGBoost definitions. Each method runs in its own Web Worker, a "
        "separate CPU thread, so all of them train at the same time while the page draws what happens inside.",
        ["live run", "javascript", "from scratch", "web workers", "threads"])
    add("build-rongpt", "How RonGPT was built",
        "Python turns the finished study into a few hundred fact cards, each tied to the questions it answers. RonGPT "
        "itself is a small transformer, the architecture behind GPT, written and trained from scratch with PyTorch on a "
        "laptop CPU, with no pretrained weights. Its weights are exported to the browser, which runs the same arithmetic "
        "in JavaScript. A fact-check compares every answer with its card.",
        ["rongpt", "transformer", "pytorch", "language model", "llm", "trained", "from scratch"])
    add("build-tests", "How the code is tested",
        "Python tests (pytest) check the loaders, models, statistics, reports and RonGPT. Node scripts check that every "
        "model in the browser gives the same answer as in Python. A quick mode with a much smaller tuning budget "
        "checks that a whole run works in minutes; its results are marked and never reported.",
        ["tests", "testing", "pytest", "checks", "quality", "bugs"])
    add("build-pingpong", "How the ping pong game was built",
        "Ping pong is simulated in Python: thousands of game moments, each labelled with the move a hand-written program "
        "(The Program) would make. The models learn that move from the moments, and the same models then play the game, "
        "both in a desktop window and in the browser. They can also keep learning from their own games.",
        ["ping pong", "game", "simulation", "pong", "how it was made"])
    add("build-app", "Running it without commands",
        "Start.bat sets everything up on the first start and opens a control panel in the browser. Each button runs one "
        "fixed step of run.py on the laptop, so the whole study can be run without typing commands.",
        ["start.bat", "control panel", "app", "buttons", "no commands"])
    add("build-hosting", "How the site is hosted, and why it is safe",
        "The website is hosted as static files on Netlify. There is no backend, no account and no API key anywhere, and "
        "the models run inside each visitor's own browser, so there is nothing to break into and nothing that costs money "
        "to use. Security headers stop other sites from embedding it and block scripts from anywhere else.",
        ["hosting", "netlify", "online", "security", "safe", "deploy", "api"])
    add("build-design", "The design of the pages",
        "Pages you read (results, how it works, Ask RonGPT) look like a lab notebook: light paper, serif text, rules "
        "instead of boxes. Pages where something runs (the live run, the practicals, the control panel) look like a dark "
        "instrument console. The two games get a brighter arcade version of the console.",
        ["design", "look", "style", "theme", "colours"])
    add("build-hard", "What was hardest",
        "The laptop is slow, so full runs take hours and next-day market data had to start later than long-term data. "
        "Keeping the browser's answers exactly equal to Python's needed careful tests. RonGPT is small enough to train "
        "on a laptop, which limits its English, so the facts are kept outside the model and checked.",
        ["hardest", "difficult", "problems", "challenges", "lessons", "limits"])


def questions(items: list[dict], cfg: dict) -> list[dict]:
    """Every question the Ask RonGPT page offers, grouped, each tied to the one
    card that answers it. Built from the cards, so no question is without an answer."""
    by = {c["id"]: c for c in items}
    titles = {m.MODEL.name: m.MODEL.title for m in MODULES}
    groups: list[dict] = []

    def group(name: str, pairs: list[tuple[str, str]]):
        qs = [{"q": q, "card": cid} for q, cid in pairs if cid in by]
        if qs:
            groups.append({"group": name, "questions": qs})

    group("How it was built", [
        ("How was the project built?", "build-overview"), ("Was it planned before coding?", "build-plan"),
        ("In what order was it built?", "build-order"), ("How does the website work?", "build-website"),
        ("How was the live run built?", "build-live"), ("How was RonGPT built?", "build-rongpt"),
        ("How is the code tested?", "build-tests"), ("How was the ping pong game made?", "build-pingpong"),
        ("Can it be run without commands?", "build-app"), ("Where is it hosted, and is it safe?", "build-hosting"),
        ("Why do the pages look different?", "build-design"), ("What was hardest?", "build-hard")])
    group("The experiment", [
        ("How was the experiment conducted?", "setup-protocol"), ("How were the models compared?", "setup-comparison"),
        ("Which methods are compared?", "setup-models"), ("Which datasets are used?", "setup-domains"),
        ("How is the data split?", "setup-splits"), ("Did every method get the same chance?", "setup-budget"),
        ("How many times was each test repeated?", "setup-seeds"), ("What are the baselines?", "setup-baselines"),
        ("When is a result called significant?", "setup-alpha"), ("How is market data handled?", "setup-markets"),
        ("How was data leakage checked?", "leakage"), ("What rules were fixed before starting?", "rules")])
    res = [("Do the methods really differ?", "overall-friedman"), ("What is the ranking of the methods?", "overall-ranking")]
    res += [(f"How did the {c['title'].split(': ', 1)[1].lower()} domain go?", c["id"]) for c in items if c["kind"] == "domain"]
    res += [(f"Which method won on {c['title'].split(': ', 1)[1]}?", c["id"]) for c in items if c["kind"] == "result"]
    res += [(f"How good is {titles.get(c['id'].split('-', 1)[1], '?')} overall?", c["id"])
            for c in items if c["kind"] == "overall" and c["id"].split("-", 1)[1] in titles]
    group("Results", res)
    def low(s: str) -> str:              # "Random forest" -> "random forest", but keep "K-nearest", "SVM"
        return s if s[:2].isupper() else s[0].lower() + s[1:]
    group("Head to head", [(f"Which is better: {low(a)} or {low(b)}?", c["id"]) for c in items if c["kind"] == "pair"
                           for a, b in [c["title"].split(" versus ", 1)]])
    meth = []
    for m in MODULES:
        n, title = m.MODEL.name, m.MODEL.title
        meth += [(f"How does {title.lower() if n != 'svm' else title} work?", f"method-{n}"),
                 (f"What are the strengths and weaknesses of {title.lower() if n != 'svm' else title}?", f"method-{n}-pros"),
                 (f"What is tuned in {title.lower() if n != 'svm' else title}?", f"method-{n}-tuning")]
    group("The methods", meth)
    group("Ideas explained", [(f"What does \"{c['title'] if c['title'][:3].isupper() else c['title'].lower()}\" mean?", c["id"])
                              for c in items if c["kind"] == "concept"])
    group("The datasets", [(f"What is the {c['title'].split(': ', 1)[1]} data?", c["id"])
                           for c in items if c["kind"] == "dataset" and "=" not in c["id"] and not c["id"][8:].isupper()])
    dec = []
    for c in items:
        # Decisions about the report-writing model that was later removed are history, not questions.
        if c["kind"] == "decision" and "language model" not in c["text"][:60] and "transformer" not in c["text"][:120]:
            first = re.split(r"(?<=[.!?])\s|\bReason:", c["text"], maxsplit=1)[0].strip().rstrip(".")
            if len(first) > 90:
                first = first[:87].rsplit(" ", 1)[0] + "..."
            dec.append((f"Why? {first}", c["id"]))
    group("Decisions and why", dec)
    group("Ping pong learning", [("How do the models learn from their own games?", "learning-how"),
                                 ("Where do the learning models stand now?", "learning-overall")])
    group("About RonGPT", [("Who are you?", "rongpt-who"), ("What can't you do?", "rongpt-limits")])
    return groups


def build_knowledge(cfg: dict, log=print) -> Path:
    stats, stats_path = latest_stats(cfg, quick=cfg["quick"])
    cards = Cards()
    setup_cards(cards, cfg)
    method_cards(cards)
    dataset_cards(cards, cfg, stats)
    result_cards(cards, cfg, stats)
    run_detail_cards(cards, cfg, stats)
    howto_cards(cards)
    document_cards(cards, cfg)
    glossary_cards(cards)
    self_cards(cards, cfg)
    learning_cards(cards, cfg)
    build_cards(cards, cfg)
    if cards.failures:
        raise StudyError(
            f"{len(cards.failures)} knowledge card(s) contain a number that is not in their facts: {cards.failures[:3]}",
            "This is a bug in mlstudy/knowledge.py: add the number to that card's facts.",
        )
    ids = [c["id"] for c in cards.items]
    assert len(ids) == len(set(ids)), "duplicate card ids"

    names = {
        "models": {m.MODEL.name: m.MODEL.title for m in MODULES},
        "datasets": [n for d in cfg["domains"].values() for n in (d.get("datasets") or {})],
        "domains": {k: d.get("title", k) for k, d in cfg["domains"].items()},
    }
    data = {"generated": stats["generated"], "stats_file": stats_path.name, "quick": bool(cfg["quick"]),
            "names": names, "cards": cards.items, "questions": questions(cards.items, cfg)}
    out = path_of(cfg, "docs_dir") / "data"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "knowledge.js"
    target.write_text("// Generated by `python run.py knowledge`. Do not edit by hand.\n"
                      "var KNOWLEDGE = " + json.dumps(data, indent=1, allow_nan=False) + ";\n"
                      # The same file is read by the web page (window) and by the tests (Node).
                      "if (typeof window !== 'undefined') window.KNOWLEDGE = KNOWLEDGE;\n"
                      "if (typeof module !== 'undefined') module.exports = KNOWLEDGE;\n", encoding="utf-8")
    kinds = pd.Series([c["kind"] for c in cards.items]).value_counts()
    log(f"  {len(cards.items)} knowledge cards: " + ", ".join(f"{n} {k}" for k, n in kinds.items()))
    log(f"  {sum(c['verified'] is True for c in cards.items)} computed cards had every number verified.")
    log(f"  Saved: {target.relative_to(target.parents[2])}")
    return target


def step_knowledge(cfg: dict) -> None:
    """`python run.py knowledge`"""
    print("\n=== RonGPT's knowledge base ===")
    build_knowledge(cfg)
