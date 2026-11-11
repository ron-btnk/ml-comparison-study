"""Load config.yaml and check it, so mistakes are caught before a long run."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .errors import StudyError

ROOT = Path(__file__).resolve().parent.parent  # the project folder
DEFAULT_CONFIG = ROOT / "config.yaml"

REQUIRED_KEYS = ["paths", "seeds", "tuning", "stats", "limits", "splits", "models", "baselines", "domains"]


def load_config(path: Path | str = DEFAULT_CONFIG, quick: bool = False) -> dict:
    path = Path(path)
    if not path.exists():
        raise StudyError(
            f"Config file not found: {path}",
            "Run the command from the project folder (the one containing config.yaml).",
        )
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise StudyError(
            f"config.yaml is not valid YAML: {exc}",
            "Check the indentation (spaces, not tabs) near the line mentioned above.",
        ) from exc

    missing = [k for k in REQUIRED_KEYS if k not in (cfg or {})]
    if missing:
        raise StudyError(
            f"config.yaml is missing the section(s): {', '.join(missing)}",
            "Restore them from git with:  git checkout config.yaml",
        )
    if not cfg["seeds"]:
        raise StudyError("config.yaml has an empty 'seeds' list.", "Add at least one seed, e.g. seeds: [0, 1, 2]")
    if cfg["tuning"]["n_candidates"] < 1 or cfg["tuning"]["cv_folds"] < 2:
        raise StudyError(
            "tuning.n_candidates must be >= 1 and tuning.cv_folds must be >= 2.",
            "Edit the 'tuning' section of config.yaml.",
        )
    cfg["domains"] = cfg["domains"] or {}

    _expand_markets(cfg)

    q = cfg.get("quick") or {}
    if quick:
        # Quick mode only shrinks the amount of work. The method stays the same.
        cfg["seeds"] = q.get("seeds", cfg["seeds"][:2])
        cfg["tuning"]["n_candidates"] = q.get("n_candidates", 3)
        cfg["tuning"]["cv_folds"] = q.get("cv_folds", 3)
    if quick and "llm" in cfg:
        # Same idea for the language model: its quick settings replace the full ones.
        for section, values in (cfg["llm"].get("quick") or {}).items():
            cfg["llm"][section].update(values)
    cfg["quick"] = bool(quick)  # from here on, just a flag: was this a quick run?
    return cfg


def _expand_markets(cfg: dict) -> None:
    """Market domains take their tickers, dates and costs from the single
    `markets` section, so tickers are chosen in exactly one place."""
    for name, dom in cfg["domains"].items():
        kind = (dom or {}).get("market")
        if not kind:
            continue
        m = cfg.get("markets")
        if not m or not (m.get("stocks") or m.get("forex")):
            raise StudyError(
                f"Domain '{name}' needs tickers, but the 'markets' section of config.yaml lists none.",
                "Add e.g.  stocks: [AAPL, MSFT, JPM]  under 'markets'.",
            )
        tickers = list(m.get("stocks") or []) + list(m.get("forex") or [])
        if any(not isinstance(t, str) for t in tickers):
            raise StudyError("Every ticker in config.yaml must be text.", 'Put quotes around it, e.g. "EURUSD=X".')
        dom.update({"cost_bps": m["cost_bps"],
                    "stocks": list(m.get("stocks") or []), "forex": list(m.get("forex") or [])})
        # A domain may narrow the date range (the daily data does, to keep run time sane).
        dom["start"] = str(dom.get("start", m["start"]))
        dom["end"] = str(dom.get("end", m["end"]))
        if kind == "short":
            dom["loader"] = "market_short"
            dom["datasets"] = {t: {"ticker": t} for t in tickers}
        elif kind == "long":
            dom["loader"] = "market_long"
        else:
            raise StudyError(f"Domain '{name}': market must be 'short' or 'long', not '{kind}'.",
                             "Fix the 'market:' line of that domain in config.yaml.")


def dataset_settings(cfg: dict, domain: str, name: str) -> dict:
    """Settings of one dataset, with domain-level values as defaults.

    Example: a domain can set `metrics` once, and one dataset can override it.
    """
    dom = cfg["domains"][domain]
    merged = {k: copy.deepcopy(v) for k, v in dom.items() if k != "datasets"}
    merged.update(copy.deepcopy(dom["datasets"][name]) or {})
    if "metrics" not in merged or not merged["metrics"]:
        raise StudyError(
            f"No metrics listed for dataset '{name}' in domain '{domain}'.",
            "Add e.g.  metrics: [accuracy]  to that dataset (or its domain) in config.yaml.",
        )
    merged.setdefault("tune_on", merged["metrics"][0])
    merged.setdefault("loader", name)
    return merged


def path_of(cfg: dict, key: str) -> Path:
    """Folder from the `paths` section, created if needed."""
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p
