"""Save results as timestamped CSVs and turn them into summary tables."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from .errors import StudyError
from .metrics import get_metric


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_results(rows: list[dict], domain: str, cfg: dict, results_dir: Path, run_id: str) -> Path:
    """Write results/<domain>_<timestamp>.csv. Never overwrites an existing file."""
    if not rows:
        raise StudyError(f"No results were produced for '{domain}'.", "Check that the domain lists datasets in config.yaml.")
    df = pd.DataFrame(rows)
    df.insert(0, "domain", domain)
    df.insert(0, "run_id", run_id)
    tag = "_quick" if cfg.get("quick") else ""
    path = results_dir / f"{domain}{tag}_{run_id}.csv"
    n = 2
    while path.exists():  # two runs in the same second: add a counter rather than overwrite
        path = results_dir / f"{domain}{tag}_{run_id}_{n}.csv"
        n += 1
    # mode "x" = "create, and fail if the file exists": a second safety net.
    with open(path, "x", newline="", encoding="utf-8") as f:
        df.to_csv(f, index=False)
    # Keep the exact settings next to the numbers they produced.
    snapshot = path.with_name(path.stem + "_config.yaml")
    with open(snapshot, "x", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def latest_results(results_dir: Path, domain: str) -> Path:
    """Newest full (non-quick) results file of a domain."""
    files = sorted(p for p in results_dir.glob(f"{domain}_2*.csv") if "_quick_" not in p.name)
    if not files:
        raise StudyError(
            f"No results found for '{domain}' in {results_dir}.",
            f"Run it first:  python run.py {domain}",
        )
    return files[-1]


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """mean and std over seeds, per dataset / model / metric.

    Walk-forward runs have several folds per seed. We first average the folds
    within a seed, so each seed counts once, then take mean and std over seeds.
    """
    per_seed = df.groupby(["dataset", "kind", "model", "metric", "seed"], as_index=False)["value"].mean()
    out = per_seed.groupby(["dataset", "kind", "model", "metric"], as_index=False)["value"].agg(["mean", "std", "count"])
    return out.rename(columns={"count": "n_seeds"})


def fmt(x: float) -> str:
    """Readable number: 3 decimals for scores like 0.912, fewer for big values like RMSE in dollars."""
    if pd.isna(x):
        return "n/a"
    a = abs(x)
    return f"{x:,.0f}" if a >= 1000 else f"{x:.1f}" if a >= 100 else f"{x:.3f}"


def summary_text(df: pd.DataFrame) -> str:
    """A readable table per dataset: baselines first, then models, best marked."""
    s = summarise(df)
    lines = []
    for dataset, block in s.groupby("dataset", sort=False):
        metrics = list(dict.fromkeys(df.loc[df["dataset"] == dataset, "metric"]))
        lines.append(f"\n  {dataset}")
        lines.append("  " + f"{'':<22}" + "".join(f"{m:>20}" for m in metrics))
        order = block.sort_values("kind")["model"].drop_duplicates()  # "baseline" sorts before "model"
        best = {}
        for m in metrics:
            vals = block[(block["metric"] == m) & (block["kind"] == "model")].set_index("model")["mean"]
            if len(vals.dropna()):
                best[m] = vals.idxmax() if get_metric(m).higher_is_better else vals.idxmin()
        for model in order:
            kind = block.loc[block["model"] == model, "kind"].iloc[0]
            cells = ""
            for m in metrics:
                r = block[(block["model"] == model) & (block["metric"] == m)]
                if r.empty or pd.isna(r["mean"].iloc[0]):
                    cells += f"{'n/a':>13}{'':7}"
                else:
                    star = "*" if best.get(m) == model else " "
                    # "+/-" rather than the ± sign, which the Windows console can garble.
                    cells += f"{fmt(r['mean'].iloc[0]):>9} +/- {fmt(r['std'].iloc[0]):<5}{star}"
            label = f"[baseline] {model}" if kind == "baseline" else model
            lines.append(f"  {label:<22}{cells}")
        # Honest one-liner: does the best model actually beat the best baseline?
        for m in metrics:
            if m not in best:
                continue
            hib = get_metric(m).higher_is_better
            b = block[(block["metric"] == m) & (block["kind"] == "baseline")]["mean"].dropna()
            if b.empty:
                continue
            best_base = b.max() if hib else b.min()
            best_model = block[(block["metric"] == m) & (block["model"] == best[m])]["mean"].iloc[0]
            beats = best_model > best_base if hib else best_model < best_base
            verdict = "beats" if beats else "does NOT beat"
            lines.append(f"    {m}: best model ({best[m]}, {fmt(best_model)}) {verdict} the best baseline ({fmt(best_base)})")
    lines.append("\n  * = best model for that metric. Values are mean +/- std over seeds.")
    lines.append("  Whether a difference is real is decided by the statistical tests (python run.py stats), not by this table.")
    return "\n".join(lines)
