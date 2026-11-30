"""Plain-English reports built from the statistics, with every number verified.

No AI service and no API key is involved. Sentences are templates with gaps,
and the gaps are filled with numbers that mlstudy/stats.py already computed.

The safety net is `verify`: it pulls every number out of a finished text and
checks that each one appears in the "stats block" the text was written from.
A report that mentions a number that is not in its input is rejected. The
same check is applied later to the text written by the small language model
(src/llm), which is why it lives here as a reusable function.

A "stats block" is the small set of facts about one dataset:
    domain, dataset, metric, best model, its score, the best baseline, its
    score, and whether the difference is statistically significant.
Numbers are stored in the block as TEXT, already rounded for display, so that
"the number in the report" and "the number in the input" can be compared
character by character.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from .config import path_of
from .results import fmt, new_run_id

# A number: optional minus sign, digits with optional thousands commas, optional decimals.
# The look-arounds skip digits that are part of a word, such as the 3 in "long_3m".
NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?!\w)")


# Names that are written differently in a sentence than their code name suggests.
SAY = {"svm": "SVM", "knn": "KNN", "linear_model": "linear / logistic regression"}


def pretty(name: str) -> str:
    """'heart_disease' -> 'heart disease', 'svm' -> 'SVM' (for use in sentences)."""
    return SAY.get(name, name.replace("_", " "))


def first_upper(text: str) -> str:
    """Capitalise the first letter only ('SVM' stays 'SVM'; str.capitalize would give 'Svm')."""
    return text[:1].upper() + text[1:]


# ------------------------------------------------------------------ stats blocks
def make_block(domain: str, dataset: str, d: dict) -> dict | None:
    """The facts about one dataset, with numbers as display text."""
    c = d.get("comparison")
    if not c:
        return None
    return {
        "domain": domain,
        "dataset": dataset,
        "metric": d["primary_metric"],
        "higher_is_better": d["higher_is_better"],
        "best_model": c["best_model"],
        "best_score": fmt(c["best_model_mean"]),
        "best_std": fmt(c["best_model_std"]),
        "baseline": c["best_baseline"],
        "baseline_score": fmt(c["best_baseline_mean"]),
        "model_is_better": c["model_is_better"],
        "significant": c["significant"],
        "p_value": "n/a" if c.get("p_holm") is None else f"{c['p_holm']:.3f}",
        "n_seeds": str(d["n_seeds"]),
    }


def all_blocks(stats: dict) -> list[dict]:
    blocks = []
    for domain, dom in stats["domains"].items():
        for name, d in dom["datasets"].items():
            b = make_block(domain, name, d)
            if b:
                blocks.append(b)
    return blocks


# ----------------------------------------------------------------- verification
def normalise(number: str) -> str:
    """'1,240' and '1240' are the same number; so are '0.50' and '0.5'."""
    n = number.replace(",", "")
    if "." in n:
        n = n.rstrip("0").rstrip(".")
    return "0" if n in ("-0", "") else n


def numbers_in(text: str) -> list[str]:
    return [normalise(m) for m in NUMBER.findall(text)]


def allowed_numbers(block: dict) -> set[str]:
    """Every number that appears anywhere in the block's values."""
    allowed = set()
    for value in block.values():
        if isinstance(value, str):
            allowed.update(numbers_in(value))
    return allowed


def verify(text: str, block: dict) -> tuple[bool, list[str]]:
    """True if every number in `text` appears in `block`.
    Also returns the offending numbers, for the error message."""
    allowed = allowed_numbers(block)
    wrong = [n for n in numbers_in(text) if n not in allowed]
    return len(wrong) == 0, wrong


# -------------------------------------------------------------------- templates
def dataset_report(b: dict) -> str:
    """Two or three fixed sentences about one dataset."""
    direction = "higher is better" if b["higher_is_better"] else "lower is better"
    s1 = (f"On {pretty(b['dataset'])}, the best model was {pretty(b['best_model'])} with "
          f"{b['metric']} {b['best_score']} (+/- {b['best_std']} over {b['n_seeds']} seeds; {direction}).")
    s2 = f"The best baseline, {pretty(b['baseline'])}, scored {b['baseline_score']}."
    if not b["model_is_better"]:
        s3 = "No model beat the best baseline here, and that is the result."
    elif b["significant"]:
        s3 = f"The model's advantage is statistically significant (corrected p = {b['p_value']})."
    else:
        s3 = (f"The model scored better, but the difference is not statistically significant "
              f"(corrected p = {b['p_value']}), so it is not evidence that the model beats the baseline.")
    return " ".join([s1, s2, s3])


def domain_report(domain: str, blocks: list[dict]) -> tuple[str, dict]:
    n = len(blocks)
    wins = sum(b["significant"] for b in blocks)
    ahead = sum(b["model_is_better"] for b in blocks)
    facts = {"n": str(n), "wins": str(wins), "ahead": str(ahead)}
    text = (f"In this domain the best model scored ahead of the best baseline on {ahead} of {n} datasets, "
            f"and the advantage was statistically significant on {wins} of {n}.")
    if wins == 0:
        text += " Nothing here reliably beat the baselines."
    return text, facts


def overall_report(stats: dict) -> tuple[str, dict]:
    f = stats["overall"]["friedman"]
    if not f:
        return "Not enough datasets have results yet for an overall comparison of the methods.", {}
    ranks = list(f["average_ranks"].items())
    facts = {"n": str(f["n_datasets"]), "k": str(f["n_methods"]), "p": f"{f['p_value']:.4f}",
             "stat": f"{f['statistic']:.2f}", "cd": f"{f['critical_difference']:.2f}",
             "top": f"{ranks[0][1]:.2f}", "bottom": f"{ranks[-1][1]:.2f}", "alpha": str(stats["alpha"])}
    text = (f"Across {facts['n']} datasets and {facts['k']} methods, the Friedman test gives "
            f"chi-square {facts['stat']} with p = {facts['p']}. ")
    if f["significant"]:
        sig = [p for p in f["pairs"] if p["significant"]]
        text += (f"The methods do differ overall (alpha {facts['alpha']}). "
                 f"{first_upper(pretty(ranks[0][0]))} has the best average rank ({facts['top']}) and "
                 f"{pretty(ranks[-1][0])} the worst ({facts['bottom']}). ")
        if sig:
            listed = "; ".join(f"{pretty(p['better'])} over {pretty(p['worse'])}" for p in sig)
            text += f"The post-hoc test confirms these pairs as different: {listed}."
        else:
            text += "The post-hoc test does not single out any one pair of methods as different."
    else:
        text += (f"That is not significant at alpha {facts['alpha']}: the differences in average rank "
                 f"(best {facts['top']}, worst {facts['bottom']}) could be chance.")
    return text, facts


# ----------------------------------------------------------------------- driver
def build_report(stats: dict) -> dict:
    """All report texts, each verified against the block it was written from."""
    overall_text, overall_facts = overall_report(stats)
    report = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "stats_generated": stats["generated"],
              "overall": {"text": overall_text, "verified": verify(overall_text, overall_facts)[0]},
              "domains": {}}
    failures = []
    if not report["overall"]["verified"]:
        failures.append(("overall", verify(overall_text, overall_facts)[1]))
    for domain, dom in stats["domains"].items():
        blocks = [b for b in (make_block(domain, n, d) for n, d in dom["datasets"].items()) if b]
        text, facts = domain_report(domain, blocks)
        entry = {"text": text, "verified": verify(text, facts)[0], "datasets": {}}
        for b in blocks:
            t = dataset_report(b)
            ok, wrong = verify(t, b)
            if not ok:
                failures.append((b["dataset"], wrong))
            entry["datasets"][b["dataset"]] = {"text": t, "source": "template", "verified": ok, "block": b}
        report["domains"][domain] = entry
    report["all_verified"] = not failures
    report["failures"] = [{"where": w, "numbers": n} for w, n in failures]
    return report


def report_markdown(report: dict, titles: dict) -> str:
    lines = ["# Study report", "",
             f"Generated {report['generated']} from the statistics of {report['stats_generated']}.",
             "Every number below was checked against the computed statistics.", "",
             "## Overall", "", report["overall"]["text"], ""]
    for domain, entry in report["domains"].items():
        lines += [f"## {titles.get(domain, domain)}", "", entry["text"], ""]
        lines += [f"- {d['text']}" for d in entry["datasets"].values()]
        lines.append("")
    return "\n".join(lines)


def save_report(report: dict, cfg: dict, quick: bool) -> Path:
    titles = {d: (v or {}).get("title", d) for d, v in cfg["domains"].items()}
    tag = "_quick" if quick else ""
    path = path_of(cfg, "results_dir") / f"report{tag}_{new_run_id()}.md"
    with open(path, "x", encoding="utf-8") as f:   # "x": never overwrite an old report
        f.write(report_markdown(report, titles))
    return path
