"""Data-leakage checks for the market datasets.

README rule: "Suspiciously good market results are checked for data leakage
first." Leakage means information from the future reaching the model during
training. It is the most common reason a market model looks brilliant on
paper. `python run.py leakage` runs every check below and saves a report.

  1. causal features   recompute each feature using ONLY prices up to day t and
                       compare with the value the models were given
  2. label alignment   the label of day t really is "price h days later > price at t"
  3. answer in inputs  no feature is (nearly) the future return itself
  4. split order       in every fold, each training label is fully known before
                       the first test day
  5. window overlap    long-term label windows never overlap
  6. shuffled labels   a model trained on scrambled labels must fall to chance
  7. planted leak      a deliberately leaked feature must produce a "too good"
                       score: proof that these checks would notice a real leak
  8. result screen     flag any saved market result above the suspicion threshold
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import dataset_settings, path_of
from .dataset import Dataset
from .loaders import load_dataset
from .loaders.markets import (label_and_return, load_prices, long_term_features, short_term_features)
from .results import new_run_id, summarise
from .splits import outer_splits


@dataclass
class Check:
    dataset: str
    check: str
    passed: bool
    detail: str


# ------------------------------------------------------------ individual checks
def check_causal_features(close: pd.Series, feature_fn, n_probes: int = 25, seed: int = 0) -> tuple[bool, str]:
    """Cut the price history off at day t and recompute. If a feature needed
    any later price, its value at day t would change."""
    full = feature_fn(close)
    rng = np.random.default_rng(seed)
    valid = np.flatnonzero(full.notna().all(axis=1).to_numpy())
    probes = rng.choice(valid, size=min(n_probes, len(valid)), replace=False)
    worst = 0.0
    for t in probes:
        truncated = feature_fn(close.iloc[: t + 1]).iloc[-1]
        worst = max(worst, float((truncated - full.iloc[t]).abs().max()))
    return worst < 1e-9, f"{len(probes)} days probed, largest difference {worst:.1e}"


def check_label_alignment(close: pd.Series, horizon: int) -> tuple[bool, str]:
    y, fwd = label_and_return(close, horizon)
    prices = close.to_numpy()
    expected = (prices[horizon:] > prices[:-horizon]).astype(float)
    ok = np.array_equal(y.to_numpy()[:-horizon], expected) and y.iloc[-horizon:].isna().all()
    return ok, f"label[t] == (close[t+{horizon}] > close[t]) on {len(expected)} days; last {horizon} day(s) unlabelled"


def check_no_answer_in_features(ds: Dataset) -> tuple[bool, str]:
    """A feature that correlates almost perfectly (above 0.9) with the future
    return would be the answer itself smuggled into the inputs. Honest
    features correlate weakly: markets are hard to predict."""
    corr = ds.X.corrwith(ds.extra["fwd_return"]).abs()
    name, top = corr.idxmax(), float(corr.max())
    return top < 0.9, f"strongest |correlation| with the future return: {top:.3f} ({name})"


def check_split_order(ds: Dataset, cfg: dict) -> tuple[bool, str]:
    """Every training label must be complete before the first test day.

    The label of a row dated d uses the price `horizon` trading days after d.
    So we look up that later date and require it to be no later than the first
    test date. (Equal is fine: a prediction is made at the close of the test
    day, when that day's price is known.)
    """
    dates = pd.to_datetime(ds.extra["date"])
    assets = ds.extra["asset"]
    # date on which each row's label becomes known = the same asset's next sampled row
    # (windows are consecutive), or one horizon later for daily rows.
    known = dates.groupby(assets).shift(-1)
    bad, folds = 0, 0
    for train, test in outer_splits(ds, 0, cfg):
        folds += 1
        first_test = dates.iloc[test].min()
        if dates.iloc[train].max() >= first_test:
            bad += 1
            continue
        label_known = known.iloc[train].dropna()
        if (label_known > first_test).any():
            bad += 1
    return bad == 0, f"{folds} folds checked, {bad} with a training label reaching into the test period"


def check_non_overlapping(ds: Dataset) -> tuple[bool, str]:
    """Long-term windows: the label of a sample taken on trading day number n
    covers days n .. n + horizon. So two samples of the same asset overlap
    unless their day numbers differ by at least `horizon`."""
    horizon = int(ds.extra["horizon_days"].iloc[0])
    spacing = int(ds.extra["day_number"].groupby(ds.extra["asset"]).diff().min())
    return spacing >= horizon, f"closest two samples are {spacing} trading days apart (horizon {horizon})"


def _probe_accuracy(ds: Dataset, cfg: dict, X: pd.DataFrame, shuffle_labels: bool, seed: int = 0) -> tuple[float, int]:
    """Accuracy of a plain logistic regression over the walk-forward folds."""
    rng = np.random.default_rng(seed)
    hits = total = 0
    for train, test in outer_splits(ds, seed, cfg):
        y_train = ds.y.iloc[train].to_numpy()
        if shuffle_labels:
            y_train = rng.permutation(y_train)
        if len(np.unique(y_train)) < 2:
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(X.iloc[train], y_train)
        hits += int((model.predict(X.iloc[test]) == ds.y.iloc[test].to_numpy()).sum())
        total += len(test)
    return hits / max(total, 1), total


def check_shuffled_labels(ds: Dataset, cfg: dict) -> tuple[bool, str]:
    """Scramble the training labels. The link between inputs and answers is
    destroyed, so the model can do no better than always guessing one class.
    A clearly higher score would mean test answers leak in some other way."""
    acc, n = _probe_accuracy(ds, cfg, ds.X, shuffle_labels=True)
    p_up = float(ds.y.mean())
    ceiling = max(p_up, 1 - p_up) + 3 * np.sqrt(0.25 / max(n, 1))  # best constant guess + 3 standard errors
    return acc <= ceiling, f"accuracy {acc:.3f} with scrambled labels (must stay below {ceiling:.3f})"


def check_planted_leak(ds: Dataset, cfg: dict) -> tuple[bool, str]:
    """Add the future return as a feature on purpose. If the pipeline really
    does behave as we think, the score must jump to near-perfect, showing
    that a leak would be visible in the results rather than hidden."""
    leaked = ds.X.assign(LEAK_future_return=ds.extra["fwd_return"].to_numpy())
    acc, _ = _probe_accuracy(ds, cfg, leaked, shuffle_labels=False)
    return acc > 0.9, f"accuracy {acc:.3f} with a planted leak (must exceed 0.900)"


def screen_results(results_dir: Path, domain: str, threshold: float) -> list[Check]:
    """Flag saved results that look too good to be true."""
    files = sorted(p for p in results_dir.glob(f"{domain}_2*.csv") if "_quick_" not in p.name)
    if not files:
        return [Check(domain, "result screen", True, "no saved results yet: run this again after `python run.py " + domain + "`")]
    s = summarise(pd.read_csv(files[-1]))
    s = s[(s["metric"] == "accuracy") & (s["kind"] == "model")]
    out = []
    for dataset, block in s.groupby("dataset"):
        top = block.loc[block["mean"].idxmax()]
        ok = top["mean"] <= threshold
        note = "" if ok else "  -> SUSPICIOUS: do not report before finding out why"
        out.append(Check(dataset, "result screen", bool(ok),
                         f"best accuracy {top['mean']:.3f} ({top['model']}), threshold {threshold:.2f}, file {files[-1].name}{note}"))
    return out


# ----------------------------------------------------------------------- driver
def run_leakage_checks(cfg: dict, log=print) -> tuple[list[Check], Path]:
    data_dir, results_dir = path_of(cfg, "data_dir"), path_of(cfg, "results_dir")
    checks: list[Check] = []

    def add(dataset, name, result):
        checks.append(Check(dataset, name, bool(result[0]), result[1]))
        log(f"    {'PASS' if result[0] else 'FAIL'}  {name:<18} {result[1]}")

    market_domains = {d: v["market"] for d, v in cfg["domains"].items() if (v or {}).get("market")}
    for domain, kind in market_domains.items():
        for name in cfg["domains"][domain]["datasets"]:
            settings = dataset_settings(cfg, domain, name)
            log(f"\n  {domain} / {name}")
            ds = load_dataset(name, settings, data_dir)
            horizon = int(ds.extra["horizon_days"].iloc[0])
            tickers = [settings["ticker"]] if kind == "short" else settings["stocks"] + settings["forex"]
            feature_fn = short_term_features if kind == "short" else long_term_features
            for t in tickers:
                close = load_prices(t, settings, data_dir)
                tag = f" [{t}]" if len(tickers) > 1 else ""
                add(name, "causal features" + tag, check_causal_features(close, feature_fn))
                add(name, "label alignment" + tag, check_label_alignment(close, horizon))
            add(name, "answer in inputs", check_no_answer_in_features(ds))
            add(name, "split order", check_split_order(ds, cfg))
            if kind == "long":
                add(name, "window overlap", check_non_overlapping(ds))
            add(name, "shuffled labels", check_shuffled_labels(ds, cfg))
            add(name, "planted leak", check_planted_leak(ds, cfg))
        log(f"\n  {domain} / saved results")
        for c in screen_results(results_dir, domain, cfg["markets"]["suspicious_accuracy"][kind]):
            checks.append(c)
            log(f"    {'PASS' if c.passed else 'FLAG'}  {c.check:<18} {c.dataset}: {c.detail}")

    report = pd.DataFrame([c.__dict__ for c in checks])
    path = results_dir / f"leakage_{new_run_id()}.csv"
    with open(path, "x", newline="", encoding="utf-8") as f:   # "x": never overwrite
        report.to_csv(f, index=False)
    return checks, path
