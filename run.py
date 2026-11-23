"""Single entry point for the whole study.

    python run.py medical          run one domain
    python run.py all              run every domain in config.yaml
    python run.py medical --quick  fast smoke test (small budget, not for reporting)
    python run.py leakage          data-leakage checks on the market datasets
    python run.py stats            Friedman + post-hoc tests, saved as one JSON file
    python run.py charts           charts with error bars (docs/charts/)
    python run.py methods          a picture of how each of the 7 methods works (docs/methods/)
    python run.py dashboard        write the report and the data for the website in docs/
    python run.py finish           stats + charts + methods + leakage + dashboard, in one go
    python run.py knowledge        collect every fact about the experiment for the Ask RonGPT page
    python run.py llm-data         make the training examples for RonGPT, the small language model
    python run.py llm-train        train it (both number variants); loss curves go to results/
    python run.py llm-eval         measure number accuracy and variety (written into docs/LLM.md)
    python run.py llm-sample       let it write the reports for the real results
    python run.py score            a score out of 100 per method, where the size of each win counts
    python run.py arena            the models play a ping pong tournament, with live commentary
    python run.py play             play ping pong against the models yourself (opens a window)
    python run.py list             show what is configured
"""

from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

from mlstudy import loaders  # noqa: F401  (importing registers the loaders)
from mlstudy.config import ROOT, dataset_settings, load_config, path_of
from mlstudy.errors import StudyError
from mlstudy.evaluate import evaluate_dataset
from mlstudy.loaders import load_dataset
from mlstudy.models import get_models
from mlstudy.results import new_run_id, save_results, summary_text


def run_domain(domain: str, cfg: dict, run_id: str) -> None:
    if domain not in cfg["domains"]:
        raise StudyError(
            f"Unknown domain '{domain}'.",
            f"Choose one of: {', '.join(list(cfg['domains']) + ['all', 'list'] + list(STEPS))}.",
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


def step_leakage(cfg: dict) -> None:
    from mlstudy.leakage import run_leakage_checks
    print("\n=== Data-leakage checks (market datasets) ===")
    checks, path = run_leakage_checks(cfg)
    failed = [c for c in checks if not c.passed]
    print(f"\n  {len(checks) - len(failed)} of {len(checks)} checks passed. Report: {path.relative_to(path.parent.parent)}")
    if failed:
        print("  NOT PASSED (do not report market results until these are understood):")
        for c in failed:
            print(f"    - {c.dataset}: {c.check}: {c.detail}")
    else:
        print("  No sign of leakage. What was checked is listed at the top of mlstudy/leakage.py.")


def step_stats(cfg: dict) -> None:
    from mlstudy.stats import clean_nans, compute_stats, save_stats, stats_text
    print("\n=== Statistics ===")
    stats = clean_nans(compute_stats(cfg, quick=cfg["quick"]))
    path = save_stats(stats, cfg)
    print("  Result files used: " + ", ".join(stats["result_files"].values()))
    missing = [d for d in cfg["domains"] if d not in stats["result_files"]]
    if missing:
        print(f"  NOTE: no results yet for {', '.join(missing)}. Run them and repeat this step.")
    print(stats_text(stats))
    print(f"\n  Saved: {path.relative_to(path.parent.parent)}")


def step_charts(cfg: dict) -> None:
    from mlstudy.charts import draw_charts
    from mlstudy.stats import latest_stats
    print("\n=== Charts ===")
    stats, path = latest_stats(cfg, quick=cfg["quick"])
    print(f"  Drawing from {path.name}")
    draw_charts(stats, cfg)


def step_methods(cfg: dict) -> None:
    from mlstudy.methods import draw_all
    print("\n=== How each method works (pictures) ===")
    draw_all()
    print("  Each picture is drawn by the visualise() function in that method's file in mlstudy/methods/.")


def step_dashboard(cfg: dict) -> None:
    from mlstudy.dashboard import build_dashboard
    print("\n=== Report and dashboard ===")
    index = build_dashboard(cfg)
    print(f"  Open this file in your browser:  {index}")


def step_knowledge(cfg: dict) -> None:
    """Collect every fact about the experiment into one file for the Ask RonGPT page."""
    try:
        from mlstudy.knowledge import step_knowledge as run
    except ImportError:
        raise StudyError("The knowledge step is not available (mlstudy/knowledge.py is missing).",
                         "Restore it with:  git checkout mlstudy/knowledge.py")
    run(cfg)


def step_finish(cfg: dict) -> None:
    """Everything that comes after the experiments, in the right order."""
    import importlib.util
    steps = [step_stats, step_score, step_charts, step_methods, step_leakage]
    if importlib.util.find_spec("mlstudy.knowledge"):
        steps.append(step_knowledge)
    # If RonGPT has been trained, let it write the reports for these fresh
    # statistics. Without a trained model the dashboard shows template reports.
    tag = "_quick" if cfg["quick"] else ""
    trained = ROOT / cfg["llm"]["models_dir"] / f"llm_{cfg['llm']['use_variant']}{tag}.pt"
    if trained.exists():
        steps.append(step_llm_sample)
    for step in steps + [step_dashboard]:
        step(cfg)


def _llm():
    """Import the language-model code only when an llm step is used, with a
    clear message if PyTorch is not installed."""
    try:
        import torch  # noqa: F401
    except ImportError:
        raise StudyError("PyTorch is not installed, and the language model needs it.",
                         "Install the CPU version:  pip install torch --index-url https://download.pytorch.org/whl/cpu")
    from src.llm import evaluate, train
    return train, evaluate


def step_llm_data(cfg: dict) -> None:
    print("\n=== Language model: training examples ===")
    _llm()[0].build_data(cfg)


def step_llm_train(cfg: dict) -> None:
    train = _llm()[0]
    t = cfg["llm"]["train"]
    print(f"\n=== Language model: training (up to {t['steps']} steps or {t['max_minutes']} minutes per variant) ===")
    train.train_all(cfg)


def step_llm_eval(cfg: dict) -> None:
    print("\n=== Language model: evaluation on held-out inputs ===")
    _llm()[1].evaluate(cfg)


def step_llm_sample(cfg: dict) -> None:
    print("\n=== Language model: reports for the real results ===")
    _llm()[1].write_real_reports(cfg)


def step_score(cfg: dict) -> None:
    from mlstudy.scoring import score_text
    print("\n=== Scores out of 100 ===")
    print(score_text(cfg, quick=cfg["quick"]))


def step_arena(cfg: dict) -> None:
    from mlstudy.arena import tournament
    tournament(cfg, n_narrated=1 if cfg["quick"] else 3, rounds=1 if cfg["quick"] else 2,
               speed=4.0 if cfg["quick"] else 1.0)


def step_play(cfg: dict) -> None:
    from mlstudy.play import play
    print("Opening the ping pong window (training the players takes a few seconds)...")
    play(cfg)


def step_practicals(cfg: dict) -> None:
    from mlstudy.practicals import export_all
    print("\n=== Practicals: exporting the trained models to the web page ===")
    written = export_all(cfg)
    print(f"\n  {len(written)} practical(s) written. Open docs/practicals.html in your browser.")


# Steps that are not domains. Each takes the loaded config.
STEPS = {"leakage": step_leakage, "stats": step_stats, "charts": step_charts, "methods": step_methods,
         "dashboard": step_dashboard, "finish": step_finish, "knowledge": step_knowledge,
         "llm-data": step_llm_data, "llm-train": step_llm_train, "llm-eval": step_llm_eval,
         "llm-sample": step_llm_sample,
         "score": step_score, "arena": step_arena, "play": step_play,
         "practicals": step_practicals}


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
    parser.add_argument("step", help="a domain name from config.yaml, 'all', 'list', or a step: " + ", ".join(STEPS))
    parser.add_argument("--quick", action="store_true", help="small budget smoke test")
    parser.add_argument("--config", default=None, help="path to another config file")
    args = parser.parse_args(argv)
    # Show each progress line immediately, even when output goes to a file.
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8", errors="replace")
    try:
        cfg = load_config(args.config, quick=args.quick) if args.config else load_config(quick=args.quick)
        if args.step == "list":
            show_list(cfg)
            return 0
        if args.step in STEPS:
            STEPS[args.step](cfg)
            print("\nAll done.")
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
