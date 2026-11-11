"""Statistics: turn raw result files into the numbers the study reports.

README rule: "Differences between methods are only called real after a
statistical test (Friedman test plus a post-hoc test)."

Three questions are answered here.

1. Do the methods differ at all?            -> Friedman test
   Each dataset ranks the methods (1 = best). If all methods were equally
   good, every method's average rank would be about the same. The Friedman
   test asks whether the average ranks differ more than chance would explain.
   It uses ranks, not raw scores, so an RMSE in dollars and an accuracy
   between 0 and 1 can be combined.

2. If so, which pairs of methods differ?    -> Nemenyi post-hoc test
   Compares every pair of methods while accounting for the fact that many
   pairs are being tested at once. Two methods differ significantly when their
   average ranks are further apart than the "critical difference".
   (This Friedman + Nemenyi recipe follows Demsar, 2006, "Statistical
   comparisons of classifiers over multiple data sets".)

3. On one dataset, does the best model really beat the best baseline?
                                            -> corrected paired t-test
   For shuffled splits we use the Nadeau-Bengio corrected resampled t-test:
   the seeds reuse the same data, so their scores are not independent and an
   ordinary t-test would be over-confident. For walk-forward data the test
   blocks are separate periods, so a paired t-test over blocks is used.
   Because one such test is run per dataset, the p-values are Holm-corrected.

Everything is written to one JSON file. The dashboard and the report read
ONLY that file, never the raw results.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy import stats as ss

from .config import dataset_settings, path_of
from .errors import StudyError
from .metrics import get_metric
from .results import new_run_id

# Linear regression only does regression and logistic regression only does
# classification. In the cross-dataset ranking they share one slot, so that
# every dataset ranks the same six methods.
LINEAR_SLOT = "linear_model"
LINEAR_MEMBERS = ("linear_regression", "logistic_regression")


# ------------------------------------------------------------------ loading
def find_results(results_dir: Path, domain: str, quick: bool) -> Path | None:
    """Newest results file of a domain (full runs, or quick runs if asked)."""
    pattern = f"{domain}_quick_2*.csv" if quick else f"{domain}_2*.csv"
    files = sorted(p for p in results_dir.glob(pattern) if not p.name.endswith("_config.yaml"))
    return files[-1] if files else None


def load_all(cfg: dict, quick: bool) -> tuple[pd.DataFrame, dict]:
    results_dir = path_of(cfg, "results_dir")
    frames, used = [], {}
    for domain in cfg["domains"]:
        path = find_results(results_dir, domain, quick)
        if path is None:
            continue
        df = pd.read_csv(path)
        # Keep only datasets still listed in config.yaml (tickers may have changed).
        df = df[df["dataset"].isin(cfg["domains"][domain]["datasets"])]
        frames.append(df)
        used[domain] = path.name
    if not frames:
        flag = " --quick" if quick else ""
        raise StudyError(
            "No result files found, so there is nothing to analyse.",
            f"Run the experiments first:  python run.py all{flag}",
        )
    return pd.concat(frames, ignore_index=True), used


def primary_metric(cfg: dict, domain: str, dataset: str) -> str:
    """The one metric used to rank models on a dataset: `primary_metric` in
    config.yaml if given, otherwise the first metric listed."""
    s = dataset_settings(cfg, domain, dataset)
    return s.get("primary_metric", s["metrics"][0])


# ------------------------------------------------------ best model vs baseline
def per_unit_scores(df: pd.DataFrame, model: str, metric: str, split: str) -> pd.Series:
    """One score per independent-ish unit: per seed (shuffle) or per test block (walk-forward)."""
    d = df[(df["model"] == model) & (df["metric"] == metric)]
    unit = "fold" if split == "walk_forward" else "seed"
    return d.groupby(unit)["value"].mean()


def corrected_t_test(diff: np.ndarray, test_train_ratio: float) -> tuple[float, float]:
    """Paired t-test on per-unit differences.

    test_train_ratio > 0 switches on the Nadeau-Bengio correction: the variance
    is inflated by (1/J + n_test/n_train) instead of 1/J, because J resamples
    of the same data overlap heavily and are not J independent experiments.
    """
    j = len(diff)
    mean, var = float(np.mean(diff)), float(np.var(diff, ddof=1)) if j > 1 else 0.0
    if j < 2:
        return float("nan"), float("nan")
    if np.ptp(diff) < 1e-12:
        # Every unit shows the same difference (up to rounding): no uncertainty to test.
        return (float("inf") if mean != 0 else 0.0), (0.0 if mean != 0 else 1.0)
    t = mean / np.sqrt((1.0 / j + test_train_ratio) * var)
    p = 2 * ss.t.sf(abs(t), df=j - 1)
    return float(t), float(p)


def holm(p_values: list[float]) -> list[float]:
    """Holm correction: when several tests are run, the smallest p-value must
    clear a stricter bar, the next one a slightly looser bar, and so on."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(len(p), np.nan)
    order = [i for i in np.argsort(p) if not np.isnan(p[i])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out.tolist()


def dataset_summary(df: pd.DataFrame, cfg: dict, domain: str, dataset: str) -> dict:
    """Leaderboard and best-model-vs-best-baseline test for one dataset."""
    d = df[df["dataset"] == dataset]
    split = "walk_forward" if d["fold"].nunique() > 1 else "shuffle"
    metrics = list(dict.fromkeys(d["metric"]))
    per_seed = d.groupby(["kind", "model", "metric", "seed"], as_index=False)["value"].mean()
    agg = per_seed.groupby(["kind", "model", "metric"])["value"].agg(["mean", "std"]).reset_index()

    table = {}
    for m in metrics:
        rows = agg[agg["metric"] == m].sort_values(["kind", "model"])
        table[m] = [{"model": r.model, "kind": r.kind,
                     "mean": None if pd.isna(r["mean"]) else float(r["mean"]),
                     "std": None if pd.isna(r["std"]) else float(r["std"])} for _, r in rows.iterrows()]

    pm = primary_metric(cfg, domain, dataset)
    hib = get_metric(pm).higher_is_better
    rows = agg[(agg["metric"] == pm) & agg["mean"].notna()]
    models, bases = rows[rows["kind"] == "model"], rows[rows["kind"] == "baseline"]
    out = {"task": d["task"].iloc[0], "split": split, "n_seeds": int(d["seed"].nunique()),
           "n_folds": int(d["fold"].nunique()), "metrics": metrics, "primary_metric": pm,
           "higher_is_better": hib, "table": table, "comparison": None}
    if models.empty or bases.empty:
        return out
    pick = (lambda r: r.loc[r["mean"].idxmax()]) if hib else (lambda r: r.loc[r["mean"].idxmin()])
    bm, bb = pick(models), pick(bases)

    a = per_unit_scores(d, bm["model"], pm, split)
    b = per_unit_scores(d, bb["model"], pm, split)
    diff = (a - b).dropna().to_numpy()
    ratio = float(d["n_test"].iloc[0] / d["n_train"].iloc[0]) if split == "shuffle" else 0.0
    t, p = corrected_t_test(diff, ratio)
    better = bm["mean"] > bb["mean"] if hib else bm["mean"] < bb["mean"]
    out["comparison"] = {
        "best_model": bm["model"], "best_model_mean": float(bm["mean"]), "best_model_std": float(bm["std"]),
        "best_baseline": bb["model"], "best_baseline_mean": float(bb["mean"]),
        "best_baseline_std": float(bb["std"]),
        "difference": float(bm["mean"] - bb["mean"]),
        "model_is_better": bool(better),
        "test": "corrected resampled t-test (Nadeau-Bengio)" if split == "shuffle" else "paired t-test over walk-forward blocks",
        "n_units": int(len(diff)), "t": t, "p_value": p,
        # filled in later, once all datasets are known: p_holm, significant
    }
    return out


# ------------------------------------------------------------ Friedman + Nemenyi
def rank_matrix(df: pd.DataFrame, cfg: dict, datasets: list[tuple[str, str]]) -> pd.DataFrame:
    """Rows = datasets, columns = methods, values = score on the primary metric
    with the sign arranged so that HIGHER IS ALWAYS BETTER."""
    rows = {}
    for domain, dataset in datasets:
        pm = primary_metric(cfg, domain, dataset)
        d = df[(df["dataset"] == dataset) & (df["metric"] == pm) & (df["kind"] == "model")]
        score = d.groupby("model")["value"].mean()
        if not get_metric(pm).higher_is_better:
            score = -score  # lower RMSE is better, so flip it
        score = score.rename(index={m: LINEAR_SLOT for m in LINEAR_MEMBERS})
        rows[dataset] = score
    mat = pd.DataFrame(rows).T
    return mat.dropna(axis=1, how="any")  # keep only methods that ran on every dataset


def friedman_nemenyi(mat: pd.DataFrame, alpha: float) -> dict | None:
    n, k = mat.shape
    if n < 2 or k < 3:
        return None
    # Rank within each dataset: 1 = best. Ties share the average rank.
    ranks = mat.rank(axis=1, ascending=False)
    avg = ranks.mean().sort_values()
    stat, p = ss.friedmanchisquare(*[mat[c].to_numpy() for c in mat.columns])
    # Critical difference: how far apart two average ranks must be to count as
    # different at level alpha. q comes from the studentized range distribution.
    q = ss.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = float(q * np.sqrt(k * (k + 1) / (6.0 * n)))
    nem = sp.posthoc_nemenyi_friedman(mat.to_numpy())
    nem.index = nem.columns = list(mat.columns)
    pairs = []
    cols = list(avg.index)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            pairs.append({"better": a, "worse": b, "rank_gap": float(avg[b] - avg[a]),
                          "p_value": float(nem.loc[a, b]), "significant": bool(nem.loc[a, b] < alpha)})
    return {
        "n_datasets": int(n), "n_methods": int(k), "datasets": list(mat.index),
        "statistic": float(stat), "p_value": float(p), "significant": bool(p < alpha),
        "average_ranks": {m: float(r) for m, r in avg.items()},
        "critical_difference": cd,
        "pairs": pairs,
        # With few datasets the test can hardly ever reach significance.
        "low_power": bool(n < 6),
    }


# ----------------------------------------------------------------------- driver
def compute_stats(cfg: dict, quick: bool = False) -> dict:
    df, used = load_all(cfg, quick)
    alpha = cfg["stats"]["alpha"]
    out = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "quick": bool(quick),
        "alpha": alpha,
        "settings": {"seeds": sorted(int(s) for s in df["seed"].unique()),
                     "n_candidates": int(df["n_candidates"].max()),
                     "models": cfg["models"], "baselines": cfg["baselines"]},
        "result_files": used,
        "domains": {},
    }
    everything: list[tuple[str, str]] = []
    for domain in used:
        names = [n for n in cfg["domains"][domain]["datasets"] if n in set(df["dataset"])]
        pairs = [(domain, n) for n in names]
        everything += pairs
        out["domains"][domain] = {
            "datasets": {n: dataset_summary(df[df["domain"] == domain], cfg, domain, n) for n in names},
            "friedman": friedman_nemenyi(rank_matrix(df[df["domain"] == domain], cfg, pairs), alpha),
        }
    out["overall"] = {"friedman": friedman_nemenyi(rank_matrix(df, cfg, everything), alpha)}

    # Holm correction across all per-dataset "best model vs best baseline" tests.
    comps = [d["comparison"] for dom in out["domains"].values() for d in dom["datasets"].values() if d["comparison"]]
    for c, ph in zip(comps, holm([c["p_value"] for c in comps])):
        c["p_holm"] = ph
        # "Significant" also requires the model to be on the better side.
        c["significant"] = bool(c["model_is_better"] and not np.isnan(ph) and ph < alpha)
    return out


def save_stats(stats: dict, cfg: dict) -> Path:
    """results/stats_<timestamp>.json (never overwritten)."""
    tag = "_quick" if stats["quick"] else ""
    path = path_of(cfg, "results_dir") / f"stats{tag}_{new_run_id()}.json"
    with open(path, "x", encoding="utf-8") as f:
        json.dump(stats, f, indent=1, allow_nan=False, default=_json_safe)
    return path


def _json_safe(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def clean_nans(o):
    """JSON has no NaN/Infinity. Replace them with null so browsers can read the file."""
    if isinstance(o, dict):
        return {k: clean_nans(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean_nans(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, (np.floating, np.integer)):
        return clean_nans(o.item())
    return o


def latest_stats(cfg: dict, quick: bool = False) -> tuple[dict, Path]:
    results_dir = path_of(cfg, "results_dir")
    pattern = "stats_quick_2*.json" if quick else "stats_2*.json"
    files = sorted(results_dir.glob(pattern))
    if not files:
        flag = " --quick" if quick else ""
        raise StudyError("No statistics file found.", f"Create it first:  python run.py stats{flag}")
    return json.loads(files[-1].read_text(encoding="utf-8")), files[-1]


def stats_text(stats: dict) -> str:
    """Plain-text summary printed after `python run.py stats`."""
    lines = []
    f = stats["overall"]["friedman"]
    if f:
        verdict = "the methods DO differ" if f["significant"] else "no significant difference between methods"
        lines.append(f"  Friedman test over {f['n_datasets']} datasets, {f['n_methods']} methods: "
                     f"chi2 = {f['statistic']:.2f}, p = {f['p_value']:.4f} -> {verdict}")
        lines.append("  Average rank (1 = best):  " + "   ".join(f"{m} {r:.2f}" for m, r in f["average_ranks"].items()))
        lines.append(f"  Critical difference (Nemenyi, alpha {stats['alpha']}): {f['critical_difference']:.2f}")
        sig = [p for p in f["pairs"] if p["significant"]]
        if not f["significant"]:
            lines.append("  Post-hoc pairs are not interpreted, because the Friedman test found no overall difference.")
        elif sig:
            lines += [f"    {p['better']} > {p['worse']}  (rank gap {p['rank_gap']:.2f}, p = {p['p_value']:.4f})" for p in sig]
        else:
            lines.append("  No single pair of methods is significantly different.")
    lines.append("\n  Best model vs best baseline, per dataset (Holm-corrected):")
    for domain, dom in stats["domains"].items():
        for name, d in dom["datasets"].items():
            c = d["comparison"]
            if not c:
                continue
            mark = "significant" if c["significant"] else "NOT significant"
            side = "beats" if c["model_is_better"] else "does not beat"
            ph = "n/a" if c["p_holm"] is None or np.isnan(c["p_holm"]) else f"{c['p_holm']:.4f}"
            lines.append(f"    {domain}/{name:<20} {d['primary_metric']:<10} {c['best_model']} {side} "
                         f"{c['best_baseline']}  p = {ph}  ({mark})")
    return "\n".join(lines)
