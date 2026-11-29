"""Tests for RonGPT's knowledge base and its question answering.

The knowledge base is built from a small made-up statistics file, so these
tests need no experiment results. The question-answering engine is JavaScript
(docs/rongpt.js); it is run with Node if Node is installed, and skipped if not.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from mlstudy import knowledge
from mlstudy.config import load_config, path_of
from mlstudy.report import verify

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["knn", "svm", "decision_tree", "random_forest", "gradient_boosting"]


def _result_files(cfg: dict) -> dict:
    """The newest results file per domain that exists in results/ (a full run if
    there is one, else a quick one). The cards about settings, training time and
    dataset size are read from these files, so without them those questions
    could never be answered."""
    out = {}
    for domain in cfg["domains"]:
        files = [f for f in path_of(cfg, "results_dir").glob(f"{domain}_*.csv") if not f.stem.endswith("_config")]
        if files:
            out[domain] = max(files, key=lambda f: ("quick" not in f.name, f.name)).name
    return out


def fake_stats(cfg: dict) -> dict:
    """A complete statistics file with invented numbers: every dataset in
    config.yaml, every model, sensible ranks."""
    domains = {}
    for di, (domain, dom) in enumerate(cfg["domains"].items()):
        datasets = {}
        for ni, name in enumerate(dom["datasets"]):
            s = knowledge.dataset_settings(cfg, domain, name)
            regression = s["metrics"][0] in ("rmse", "mae")
            names = MODELS + (["linear_regression"] if regression else ["logistic_regression"])
            table = {}
            for metric in s["metrics"]:
                rows = [{"model": m, "kind": "model", "mean": 0.60 + 0.03 * i + 0.01 * ni, "std": 0.011}
                        for i, m in enumerate(names)]
                rows += [{"model": "majority", "kind": "baseline", "mean": 0.50, "std": 0.0},
                         {"model": "random", "kind": "baseline", "mean": 0.48, "std": 0.02},
                         {"model": "same_as_yesterday", "kind": "baseline", "mean": None, "std": None}]
                table[metric] = rows
            pm = s.get("primary_metric", s["metrics"][0])
            best = min(table[pm][:6], key=lambda r: r["mean"]) if regression else max(table[pm][:6], key=lambda r: r["mean"])
            datasets[name] = {
                "task": "regression" if regression else "classification", "split": "shuffle", "n_seeds": 5, "n_folds": 1,
                "metrics": s["metrics"], "primary_metric": pm, "higher_is_better": not regression, "table": table,
                "comparison": {"best_model": best["model"], "best_model_mean": best["mean"], "best_model_std": 0.011,
                               "best_baseline": "majority", "best_baseline_mean": 0.50, "best_baseline_std": 0.0,
                               "difference": best["mean"] - 0.50, "model_is_better": not regression,
                               "test": "t", "n_units": 5, "t": 3.0, "p_value": 0.01, "p_holm": 0.03,
                               "significant": not regression},
            }
        domains[domain] = {"datasets": datasets, "friedman": None}
    slots = MODELS + ["linear_model"]
    ranks = {m: 1.5 + i for i, m in enumerate(slots)}
    pairs = [{"better": a, "worse": b, "rank_gap": ranks[b] - ranks[a], "p_value": 0.04, "significant": ranks[b] - ranks[a] > 3}
             for i, a in enumerate(slots) for b in slots[i + 1:]]
    friedman = {"n_datasets": 18, "n_methods": 6, "statistic": 21.5, "p_value": 0.0006, "significant": True,
                "average_ranks": ranks, "critical_difference": 1.78, "pairs": pairs, "low_power": False, "datasets": []}
    return {"generated": "2026-01-01 00:00", "quick": False, "alpha": 0.05, "domains": domains,
            "overall": {"friedman": friedman}, "settings": {}, "result_files": _result_files(cfg)}


@pytest.fixture(scope="module")
def kb(tmp_path_factory):
    """Build the knowledge base into a temporary folder and load it back."""
    cfg = load_config()
    out = tmp_path_factory.mktemp("docs")
    cfg["paths"] = dict(cfg["paths"], docs_dir=str(out))
    stats = fake_stats(cfg)
    original = knowledge.latest_stats
    knowledge.latest_stats = lambda cfg, quick=False: (stats, Path("stats_test.json"))
    try:
        target = knowledge.build_knowledge(cfg, log=lambda *_: None)
    finally:
        knowledge.latest_stats = original
    text = target.read_text(encoding="utf-8")
    data = json.loads(text[text.index("{"):text.rindex("};") + 1])
    return {"path": target, "cards": {c["id"]: c for c in data["cards"]}, "data": data, "cfg": cfg}


def test_every_model_and_dataset_is_covered(kb):
    cards, cfg = kb["cards"], kb["cfg"]
    for name in MODELS + ["linear_regression", "logistic_regression"]:
        for suffix in ("", "-tuning", "-pros", "-use"):
            assert f"method-{name}{suffix}" in cards
        assert f"overall-{name}" in cards
    for dom in cfg["domains"].values():
        for name in dom["datasets"]:
            assert f"dataset-{name}" in cards and f"result-{name}" in cards
            assert f"score-{name}-knn" in cards and f"score-{name}-majority" in cards


def test_every_number_in_a_computed_card_comes_from_its_facts(kb):
    computed = [c for c in kb["cards"].values() if c["verified"] is not None]
    assert len(computed) > 100
    for card in computed:
        assert card["verified"] is True
        assert verify(card["text"], {k: str(v) for k, v in card["facts"].items()})[0], card["id"]


def test_a_wrong_number_stops_the_build():
    cards = knowledge.Cards()
    cards.add("bad", "score", "Bad card", "The model scored 0.999.", ["x"], {"mean": "0.912"})
    assert cards.failures == [("bad", ["0.999"])]


def test_decisions_rules_and_concepts_are_included(kb):
    kinds = {c["kind"] for c in kb["cards"].values()}
    assert {"setup", "method", "dataset", "result", "score", "overall", "pair", "domain", "decision", "rule",
            "concept", "rongpt"} <= kinds
    assert "walk-forward" in kb["cards"]["concept-walk-forward"]["text"].lower()
    assert "same tuning budget" in kb["cards"]["rules"]["text"]


def test_rongpt_answers_the_test_questions(kb):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is not installed, so the JavaScript engine cannot be run here")
    out = subprocess.run([node, str(ROOT / "tests" / "rongpt_questions.js"), str(kb["path"])],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    rows = [json.loads(line) for line in out.stdout.splitlines() if line.strip()]
    wrong = [f"{r['question']} -> {r['got']} (wanted one of {r['accepted']})" for r in rows if not r["ok"]]
    assert len(rows) >= 30
    assert not wrong, "\n".join(wrong)
