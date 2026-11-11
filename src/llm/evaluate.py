"""Measure the trained models, and write real reports for the dashboard.

Three questions:

1. NUMBERS. On stat blocks from the held-out test set (combinations never
   seen in training), how often are the numbers in the report exactly the
   numbers in the input? Measured for both variants.

2. VARIETY. For ONE input, write 20 reports. How different are they?
     distinct outputs      how many of the 20 are not word-for-word repeats
     distinct-2 / -3       unique 2-word and 3-word sequences divided by all
                           such sequences in the 20 reports. 1.0 = no phrase
                           ever repeats; near 0 = the same phrases over and over
     pairwise similarity   average word-level similarity of every pair of
                           reports (1.0 = identical, 0 = nothing in common)
   The template report is measured the same way. It is identical every time,
   so it is the "no variety" end of the scale.

3. BOTH AT ONCE. Of those 20 differently-worded reports, how many still pass
   the full fact-check?
"""

from __future__ import annotations

import json
from datetime import datetime
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

import torch

from mlstudy.config import ROOT, path_of
from mlstudy.errors import StudyError
from mlstudy.results import new_run_id

from .check import check_report, numbers_exact
from .generator import BASE, BEST
from .model import load_checkpoint
from .sample import generate, write_verified
from .tokenizer import VARIANTS, Tokenizer, detokenize
from .train import load_data


def load_model(cfg: dict, variant: str):
    tag = "_quick" if cfg.get("quick") else ""
    path = ROOT / cfg["llm"]["models_dir"] / f"llm_{variant}{tag}.pt"
    if not path.exists():
        flag = " --quick" if cfg.get("quick") else ""
        raise StudyError(f"No trained model found at {path}", f"Train it first:  python run.py llm-train{flag}")
    return load_checkpoint(path)


# ------------------------------------------------------------------- variety
def ngram_ratio(texts: list[list[str]], n: int) -> float:
    """Unique n-grams divided by all n-grams, over a set of texts."""
    grams = [tuple(words[i:i + n]) for words in texts for i in range(len(words) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


def pairwise_similarity(texts: list[list[str]]) -> float:
    """Average similarity of every pair (difflib ratio on word lists)."""
    pairs = list(combinations(texts, 2))
    return sum(SequenceMatcher(None, a, b).ratio() for a, b in pairs) / len(pairs) if pairs else 1.0


def variety(texts: list[list[str]]) -> dict:
    return {"n": len(texts),
            "distinct_outputs": len({" ".join(t) for t in texts}),
            "distinct_2": round(ngram_ratio(texts, 2), 3),
            "distinct_3": round(ngram_ratio(texts, 3), 3),
            "pairwise_similarity": round(pairwise_similarity(texts), 3)}


def template_words(block: dict) -> list[str]:
    """A fixed-template report for a block, as a word list (the comparison point)."""
    verdict = {"significant": "the difference is statistically significant",
               "not_significant": "the difference is not statistically significant",
               "baseline_ahead": "no model showed a significant advantage"}[block["verdict"]]
    text = (f"in the {block['domain']} domain , the best model was {block['best_model']} with {BEST} . "
            f"the best baseline , the {block['baseline']} baseline , scored {BASE} . {verdict} .")
    return text.replace(BEST, block["best_score"]).replace(BASE, block["baseline_score"]).split()


# ---------------------------------------------------------------- evaluation
def evaluate(cfg: dict, log=print) -> Path:
    L, s, e = cfg["llm"], cfg["llm"]["sample"], cfg["llm"]["eval"]
    tok = Tokenizer()
    test = load_data(cfg, "test")[: e["n_test_prompts"]]
    one_input = test[0]["block"]
    out = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "quick": bool(cfg.get("quick")),
           "sampling": {k: s[k] for k in ("temperature", "top_k", "top_p")},
           "n_test_prompts": len(test), "one_input": one_input, "variants": {}}

    for variant in VARIANTS:
        model, ckpt = load_model(cfg, variant)
        g = torch.Generator().manual_seed(L["seed"])     # fixed seed: the evaluation is repeatable
        exact = subset = full = 0
        for example in test:
            r = generate(model, tok, example["block"], variant, s["temperature"], s["top_k"], s["top_p"],
                         s["max_new_tokens"], g)
            exact += numbers_exact(r["words"], example["block"])
            subset += not any(p.startswith("numbers not in") for p in r["problems"])
            full += r["verified"]
        samples = [generate(model, tok, one_input, variant, s["temperature"], s["top_k"], s["top_p"],
                            s["max_new_tokens"], g) for _ in range(e["n_samples_same_input"])]
        n = len(test)
        out["variants"][variant] = {
            "parameters": ckpt["n_parameters"], "trained_steps": ckpt["step"], "val_loss": round(ckpt["val_loss"], 4),
            "numbers_exact": round(exact / n, 4), "no_wrong_number": round(subset / n, 4),
            "full_fact_check": round(full / n, 4),
            "variety": variety([r["words"] for r in samples]),
            "same_input_numbers_exact": sum(numbers_exact(r["words"], one_input) for r in samples),
            "same_input_fact_check": sum(r["verified"] for r in samples),
            "samples": [r["text"] for r in samples[:5]],
        }
        v = out["variants"][variant]
        log(f"  {variant:<12} numbers exact {v['numbers_exact']:.1%}   full fact-check {v['full_fact_check']:.1%}   "
            f"distinct {v['variety']['distinct_outputs']}/{v['variety']['n']}   "
            f"pairwise similarity {v['variety']['pairwise_similarity']}")

    fixed = template_words(one_input)
    out["template"] = {"variety": variety([fixed] * e["n_samples_same_input"]), "text": detokenize(fixed),
                       "fact_check": check_report(fixed, one_input)[0]}
    tag = "_quick" if cfg.get("quick") else ""
    path = path_of(cfg, "results_dir") / f"llm_eval{tag}_{new_run_id()}.json"
    with open(path, "x", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    if not cfg.get("quick"):
        update_doc(out, path_of(cfg, "docs_dir") / "LLM.md")
        log(f"  Results table written into docs/LLM.md")
    log(f"  Saved: {path.relative_to(ROOT)}")
    return path


START, END = "<!-- RESULTS:START (written by `python run.py llm-eval`; do not edit by hand) -->", "<!-- RESULTS:END -->"


def results_markdown(r: dict) -> str:
    a, b, t = r["variants"]["placeholder"], r["variants"]["digits"], r["template"]
    n20 = a["variety"]["n"]
    blk = r["one_input"]
    lines = [
        f"Measured {r['generated']} with temperature {r['sampling']['temperature']}, top-k {r['sampling']['top_k']}, "
        f"top-p {r['sampling']['top_p']}.", "",
        f"### Numbers: exact match on {r['n_test_prompts']} held-out inputs", "",
        "| | (a) placeholder tokens | (b) character-level digits |", "|---|---|---|",
        f"| Numbers in the report are exactly the input's numbers | {a['numbers_exact']:.1%} | {b['numbers_exact']:.1%} |",
        f"| Report contains no number that is not in the input | {a['no_wrong_number']:.1%} | {b['no_wrong_number']:.1%} |",
        f"| Report passes the full fact-check (numbers, names, verdict) | {a['full_fact_check']:.1%} | {b['full_fact_check']:.1%} |",
        f"| Parameters | {a['parameters']:,} | {b['parameters']:,} |",
        f"| Validation loss at the saved step | {a['val_loss']} (step {a['trained_steps']}) | {b['val_loss']} (step {b['trained_steps']}) |",
        "", f"### Variety: {n20} reports for the same input", "",
        f"Input: domain = {blk['domain']}; best = {blk['best_model']} ({blk['best_score']}); "
        f"baseline = {blk['baseline']} ({blk['baseline_score']}); verdict = {blk['verdict']}.", "",
        "| | (a) placeholder | (b) digits | fixed template |", "|---|---|---|---|",
        f"| Distinct outputs | {a['variety']['distinct_outputs']} of {n20} | {b['variety']['distinct_outputs']} of {n20} | {t['variety']['distinct_outputs']} of {n20} |",
        f"| Distinct 2-gram ratio | {a['variety']['distinct_2']} | {b['variety']['distinct_2']} | {t['variety']['distinct_2']} |",
        f"| Distinct 3-gram ratio | {a['variety']['distinct_3']} | {b['variety']['distinct_3']} | {t['variety']['distinct_3']} |",
        f"| Average pairwise similarity | {a['variety']['pairwise_similarity']} | {b['variety']['pairwise_similarity']} | {t['variety']['pairwise_similarity']} |",
        f"| Numbers exactly match the input | {a['same_input_numbers_exact']} of {n20} | {b['same_input_numbers_exact']} of {n20} | {n20} of {n20} |",
        f"| Pass the full fact-check | {a['same_input_fact_check']} of {n20} | {b['same_input_fact_check']} of {n20} | {n20 if t['fact_check'] else 0} of {n20} |",
        "", "### Five reports for that one input, side by side", "",
        "| # | (a) placeholder | (b) digits |", "|---|---|---|",
    ]
    lines += [f"| {i + 1} | {x} | {y} |" for i, (x, y) in enumerate(zip(a["samples"], b["samples"]))]
    lines += ["", f"The fixed template, every time: *{t['text']}*"]
    return "\n".join(lines)


def update_doc(results: dict, doc: Path) -> None:
    """Replace the results section of docs/LLM.md, leaving the rest alone."""
    if not doc.exists():
        raise StudyError(f"{doc} is missing.", "Restore it with:  git checkout docs/LLM.md")
    text = doc.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise StudyError("docs/LLM.md has lost its results markers.", "Restore it with:  git checkout docs/LLM.md")
    head, rest = text.split(START, 1)
    doc.write_text(head + START + "\n\n" + results_markdown(results) + "\n\n" + END + rest.split(END, 1)[1],
                   encoding="utf-8")


# ------------------------------------------------------- reports for real data
def real_block(domain_name: str, comparison: dict, model_titles: dict) -> dict:
    """Translate one dataset's statistics into the model's input format."""
    from mlstudy.results import fmt
    verdict = ("significant" if comparison["significant"] else
               "not_significant" if comparison["model_is_better"] else "baseline_ahead")
    return {"domain": domain_name,
            "best_model": model_titles[comparison["best_model"]].lower(),
            "best_score": fmt(comparison["best_model_mean"]),
            "baseline": comparison["best_baseline"].replace("_", "-"),
            "baseline_score": fmt(comparison["best_baseline_mean"]),
            "verdict": verdict}


def write_real_reports(cfg: dict, log=print) -> Path:
    """Write a report for every dataset in the latest statistics, fact-check
    each one, and save them for the dashboard. A report that fails is marked
    unverified, and the dashboard then shows the template text instead."""
    from mlstudy.models import REGISTRY
    from mlstudy.stats import latest_stats

    L, s = cfg["llm"], cfg["llm"]["sample"]
    variant = L["use_variant"]
    stats, stats_path = latest_stats(cfg, quick=cfg["quick"])
    model, ckpt = load_model(cfg, variant)
    tok = Tokenizer()
    g = torch.Generator().manual_seed(L["seed"])
    titles = {name: spec.title for name, spec in REGISTRY.items()}
    reports, trace_source = {}, None
    for domain, dom in stats["domains"].items():
        name = cfg["domains"][domain].get("llm_name")
        for dataset, d in dom["datasets"].items():
            if not d["comparison"] or not name:
                continue
            block = real_block(name, d["comparison"], titles)
            r = write_verified(model, tok, block, variant, s, g)
            reports[f"{domain}/{dataset}"] = {"text": r["text"], "verified": r["verified"], "attempts": r["attempts"],
                                              "problems": r["problems"], "block": block}
            mark = "ok      " if r["verified"] else "FALLBACK"
            log(f"  {mark} {domain}/{dataset}: {r['text']}")
            trace_source = trace_source or block
    passed = sum(r["verified"] for r in reports.values())
    log(f"\n  {passed} of {len(reports)} reports passed the fact-check. The others fall back to the template text.")

    out = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "variant": variant, "stats_file": stats_path.name,
           "sampling": {k: s[k] for k in ("temperature", "top_k", "top_p")}, "reports": reports}
    tag = "_quick" if cfg.get("quick") else ""
    path = path_of(cfg, "results_dir") / f"llm_reports{tag}_{new_run_id()}.json"
    with open(path, "x", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    if trace_source:
        write_trace(model, tok, trace_source, variant, s, ckpt, cfg, g)
    log(f"  Saved: {path.relative_to(ROOT)}.  Now run:  python run.py dashboard")
    return path


def write_trace(model, tok, block, variant, s, ckpt, cfg, g) -> None:
    """Record one generation step by step for docs/how-it-works.html: the
    candidates considered for each token, and where the model was 'looking'."""
    model.keep_attention(True)
    for _ in range(10):   # prefer a trace of a report that passed the check
        r = generate(model, tok, block, variant, s["temperature"], s["top_k"], s["top_p"], s["max_new_tokens"], g,
                     trace=True)
        if r["verified"]:
            break
    model.keep_attention(False)
    data = {"variant": variant, "parameters": ckpt["n_parameters"], "prompt": r["trace"]["prompt"],
            "steps": r["trace"]["steps"], "final": r["text"], "verified": r["verified"]}
    target = path_of(cfg, "docs_dir") / "data"
    target.mkdir(parents=True, exist_ok=True)
    (target / "llm-trace.js").write_text(
        "// Generated by `python run.py llm-sample`. Do not edit by hand.\nwindow.LLM_TRACE = "
        + json.dumps(data) + ";\n", encoding="utf-8")
