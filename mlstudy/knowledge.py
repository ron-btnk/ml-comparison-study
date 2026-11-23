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
    docs/LLM.md            how RonGPT's own language model works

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


def llm_doc_cards(cards: Cards, cfg: dict) -> None:
    """docs/LLM.md, one card per section: how RonGPT's language model is built,
    trained and evaluated, in its author's own words."""
    doc = path_of(cfg, "docs_dir") / "LLM.md"
    if not doc.exists():
        return
    text = doc.read_text(encoding="utf-8")
    for heading, body in re.findall(r"^## (.+?)\n(.+?)(?=^## |\Z)", text, flags=re.M | re.S):
        body = re.sub(r"```.*?```", " ", body, flags=re.S)             # code blocks do not read well as an answer
        body = re.sub(r"^\|.*\|\s*$", " ", body, flags=re.M)           # nor do tables
        body = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
        body = _one_line(body.replace("**", "").replace("`", "").replace("#", ""))
        if len(body) < 80:
            continue
        if len(body) > 900:                                            # keep an answer readable
            body = body[:900].rsplit(". ", 1)[0] + ". (More in docs/LLM.md.)"
        cards.add(f"llm-{len(cards.items)}", "llm", f"RonGPT's language model: {heading.strip()}", body,
                  ["language model", "llm", "transformer", "neural network", "your model"]
                  + re.findall(r"[a-z]{4,}", heading.lower()))


def glossary_cards(cards: Cards) -> None:
    for term, (aliases, text) in GLOSSARY.items():
        cards.add(f"concept-{term.replace(' ', '-').replace('/', '-')}", "concept", term.capitalize(), text,
                  [term] + aliases + ["what is", "what does", "mean", "explain", "define", "why"])


def self_cards(cards: Cards, cfg: dict) -> None:
    """What RonGPT is, so it can answer questions about itself honestly."""
    cards.add("rongpt-who", "rongpt", "Who is RonGPT?",
              "I am RonGPT, the question-answering part of this study. I answer from a knowledge base that holds every "
              "score, setting, decision and explanation of the experiment. A small language model trained from scratch "
              "on this computer supplies wording, and every number I state is checked against the computed statistics. "
              "No outside AI service or API key is involved.",
              ["rongpt", "who are you", "what are you", "your name", "yourself", "about you", "chatbot", "assistant"])
    cards.add("rongpt-limits", "rongpt", "What RonGPT cannot do",
              "I only know this experiment. I cannot answer general questions, give medical or financial advice, or "
              "discuss results that were never computed. If a question does not match anything in my knowledge base I "
              "say so instead of guessing.",
              ["limits", "cannot", "can't", "limitations", "what can you do", "help", "advice", "trust you", "hallucinate"])
    _llm_fact_cards(cards, cfg)


def _percent(fraction) -> str:
    return f"{100 * float(fraction):.1f}"


def _llm_fact_cards(cards: Cards, cfg: dict) -> None:
    """Measured facts about RonGPT's language model, from its evaluation file
    (results/llm_eval_*.json, written by `python run.py llm-eval`) and its
    loss curves. Nothing is added if the model has not been evaluated yet."""
    results_dir = path_of(cfg, "results_dir")
    files = sorted(results_dir.glob("llm_eval_quick_2*.json" if cfg["quick"] else "llm_eval_2*.json"))
    if not files:
        return
    try:
        ev = json.loads(files[-1].read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return
    names = {"placeholder": "placeholder variant (it writes <best_score> and code fills in the number)",
             "digits": "digits variant (it copies each number digit by digit)"}
    keys = ["rongpt", "language model", "llm", "transformer", "your model", "neural network"]
    n_prompts = ev.get("n_test_prompts")
    for variant, v in (ev.get("variants") or {}).items():
        label = names.get(variant, f"{variant} variant")
        facts, parts = {}, []
        if "parameters" in v:
            facts["parameters"] = f"{int(v['parameters']):,}"
            parts.append(f"has {facts['parameters']} parameters")
        if "trained_steps" in v:
            facts["steps"] = f"{int(v['trained_steps']):,}"
            parts.append(f"was trained for {facts['steps']} steps")
        minutes = None
        tag = "_quick" if cfg["quick"] else ""
        curves = sorted(results_dir.glob(f"llm_loss_{variant}{tag}_2*.csv"))
        if curves:
            try:
                minutes = float(pd.read_csv(curves[-1])["minutes"].iloc[-1])
                facts["minutes"] = f"{minutes:.1f}"
                parts.append(f"which took {facts['minutes']} minutes on this computer's CPU")
            except (KeyError, IndexError, ValueError, OSError):
                pass
        if "val_loss" in v:
            facts["loss"] = f"{float(v['val_loss']):.3f}"
            parts.append(f"and reached a validation loss of {facts['loss']}")
        if parts:
            cards.add(f"rongpt-model-{variant}", "rongpt", f"RonGPT's language model: size and training ({variant})",
                      f"RonGPT's language model, {label}, " + ", ".join(parts) + ". It is a decoder-only transformer "
                      "written from scratch in PyTorch and trained on synthetic reports made by a generator.",
                      keys + ["parameters", "how many parameters", "size", "big", "trained", "training", "how were you trained",
                              "steps", "minutes", "how long", "loss", "pytorch", variant], facts)
        acc = {k: v[k] for k in ("numbers_exact", "no_wrong_number", "full_fact_check") if k in v}
        if acc:
            facts = {k: _percent(x) for k, x in acc.items()}
            if n_prompts is not None:
                facts["n"] = str(n_prompts)
            said = []
            if "numbers_exact" in acc:
                said.append(f"it stated the numbers exactly right in {facts['numbers_exact']}% of reports")
            if "no_wrong_number" in acc:
                said.append(f"{facts['no_wrong_number']}% contained no wrong number")
            if "full_fact_check" in acc:
                said.append(f"{facts['full_fact_check']}% passed the full check of numbers, names and verdict")
            on = f"On {n_prompts} held-out inputs it had never seen in training, " if n_prompts is not None else "On held-out inputs, "
            cards.add(f"rongpt-accuracy-{variant}", "rongpt", f"RonGPT's language model: accuracy ({variant})",
                      f"{on}the {label} did this: " + "; ".join(said) + ". A report that fails the check is replaced by "
                      "the template text, so a wrong number never reaches the dashboard.",
                      keys + ["accuracy", "accurate", "correct", "mistakes", "wrong", "hallucinate", "reliable", "trust",
                              "numbers", "fact check", "held-out", variant], facts)
        var = v.get("variety") or {}
        if var:
            facts = {"n": str(var.get("n", "")), "distinct": str(var.get("distinct_outputs", ""))}
            extra = ""
            if "distinct_2" in var and "pairwise_similarity" in var:
                facts["d2"], facts["sim"] = f"{float(var['distinct_2']):.2f}", f"{float(var['pairwise_similarity']):.2f}"
                facts["identical"] = "1.00"   # the reference value quoted in the sentence below
                extra = (f" The share of distinct word pairs was {facts['d2']} and the average similarity between two "
                         f"reports was {facts['sim']} (1.00 would mean identical).")
            cards.add(f"rongpt-variety-{variant}", "rongpt", f"RonGPT's language model: variety ({variant})",
                      f"Asked {facts['n']} times to report on the same input, the {label} wrote {facts['distinct']} different "
                      f"texts.{extra} A fixed template would write the same text every time.",
                      keys + ["variety", "varied", "different", "wording", "repetitive", "same", "template", "creative",
                              "distinct", variant], facts)
    samp = ev.get("sampling") or {}
    if samp:
        facts = {k: str(samp[k]) for k in ("temperature", "top_k", "top_p") if k in samp}
        cards.add("rongpt-sampling", "rongpt", "RonGPT's language model: how the next word is chosen",
                  "The model gives every possible next token a probability and one is drawn at random from the most likely "
                  "ones. " + ", ".join(f"{k.replace('_', '-')} = {v}" for k, v in facts.items()) + ". A lower temperature "
                  "makes the wording safer and more repetitive; a higher one makes it more varied and more error-prone.",
                  keys + ["temperature", "top-k", "top-p", "sampling", "random", "next word", "next token", "choose", "generate"],
                  facts)


# ----------------------------------------------------------------------- driver
def build_knowledge(cfg: dict, log=print) -> Path:
    stats, stats_path = latest_stats(cfg, quick=cfg["quick"])
    cards = Cards()
    setup_cards(cards, cfg)
    method_cards(cards)
    dataset_cards(cards, cfg, stats)
    result_cards(cards, cfg, stats)
    run_detail_cards(cards, cfg, stats)
    howto_cards(cards)
    llm_doc_cards(cards, cfg)
    document_cards(cards, cfg)
    glossary_cards(cards)
    self_cards(cards, cfg)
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
            "names": names, "cards": cards.items}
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
