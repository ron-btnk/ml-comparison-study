"""Single entry point for the whole study.

    python run.py medical          run one domain
    python run.py all              run every domain in config.yaml
    python run.py medical --quick  fast smoke test (small budget, not for reporting)
    python run.py list             show what is configured
"""

from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

from mlstudy import loaders  # noqa: F401  (importing registers the loaders)
from mlstudy.config import dataset_settings, load_config, path_of
from mlstudy.errors import StudyError
from mlstudy.evaluate import evaluate_dataset
from mlstudy.loaders import load_dataset
from mlstudy.models import get_models
from mlstudy.results import new_run_id, save_results, summary_text


def run_domain(domain: str, cfg: dict, run_id: str) -> None:
    if domain not in cfg["domains"]:
        raise StudyError(
            f"Unknown domain '{domain}'.",
            f"Choose one of: {', '.join(cfg['domains']) or '(no domains configured yet)'}, or 'all'.",
        )
    models = get_models(cfg["models"])
    data_dir, results_dir = path_of(cfg, "data_dir"), path_of(cfg, "results_dir")
    datasets = cfg["domains"][domain].get("datasets") or {}
    mode = "QUICK smoke test" if cfg["quick"] else "full run"
    print(f"\n=== {domain}: {len(datasets)} dataset(s), {len(models)} models, "
          f"{len(cfg['seeds'])} seeds, {cfg['tuning']['n_candidates']} candidates each ({mode}) ===")

    rows, t0 = [], time.time()
    for i, name in enumerate(datasets, 1):
        settings = dataset_settings(cfg, domain, name)
        print(f"\n  [{i}/{len(datasets)}] {name}: loading...")
        ds = load_dataset(name, settings, data_dir)
        print(f"    {len(ds.X)} rows, {ds.X.shape[1]} features, {ds.task}, {ds.split} split, "
              f"metrics: {', '.join(settings['metrics'])} (tuned on {settings['tune_on']})")
        rows += evaluate_dataset(ds, models, cfg, settings)

    path = save_results(rows, domain, cfg, results_dir, run_id)
    print(f"\n--- {domain}: summary ---")
    print(summary_text(pd.DataFrame(rows)))
    print(f"\n  Done in {time.time() - t0:.0f}s. Saved: {path.relative_to(path.parent.parent)}")
    if cfg["quick"]:
        print("  This was a --quick run: fine for checking things work, not for reporting.")


def show_list(cfg: dict) -> None:
    print("Models:   ", ", ".join(cfg["models"]))
    print("Baselines:", ", ".join(cfg["baselines"]))
    print("Seeds:    ", cfg["seeds"])
    for domain, d in cfg["domains"].items():
        print(f"Domain {domain}: {', '.join(d.get('datasets') or {})}")
    if not cfg["domains"]:
        print("No domains configured yet.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ML comparison study")
    parser.add_argument("step", help="a domain name from config.yaml, 'all', or 'list'")
    parser.add_argument("--quick", action="store_true", help="small budget smoke test")
    parser.add_argument("--config", default=None, help="path to another config file")
    args = parser.parse_args(argv)
    # Show each progress line immediately, even when output goes to a file.
    sys.stdout.reconfigure(line_buffering=True)
    try:
        cfg = load_config(args.config, quick=args.quick) if args.config else load_config(quick=args.quick)
        if args.step == "list":
            show_list(cfg)
            return 0
        run_id = new_run_id()
        domains = list(cfg["domains"]) if args.step == "all" else [args.step]
        if not domains:
            raise StudyError("No domains are configured.", "Add datasets under 'domains' in config.yaml.")
        for domain in domains:
            run_domain(domain, cfg, run_id)
        print("\nAll done.")
        return 0
    except StudyError as err:
        print(f"\nProblem: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
