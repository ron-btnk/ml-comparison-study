"""Make the dataset and train the model.

TRAINING IN ONE PARAGRAPH
    Show the model a batch of example sequences. For every position in the
    report part, ask "which token comes next?" and compare its answer with
    the true next token. The loss measures how wrong it was. Backpropagation
    works out how each of the model's ~2.8 million numbers should change to
    be a little less wrong, and the optimiser applies that small change.
    Repeat a few thousand times.

WHAT IS SAVED
    data/llm/*.jsonl                       the examples (open them: they are readable)
    models/llm_<variant>.pt                the trained model (kept out of git)
    results/llm_loss_<variant>_<time>.csv  loss at every evaluation step
    results/llm_loss_<variant>_<time>.png  the same as a chart
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import torch

from mlstudy.config import ROOT, path_of
from mlstudy.errors import StudyError
from mlstudy.results import new_run_id

from .generator import make_examples, split_combinations
from .model import GPT, GPTConfig, save_checkpoint
from .tokenizer import VARIANTS, Tokenizer


# ------------------------------------------------------------------- the data
def data_dir(cfg: dict) -> Path:
    d = path_of(cfg, "data_dir") / "llm"
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_data(cfg: dict, log=print) -> dict:
    """Generate train / validation / test examples and save them as JSON lines.

    train and validation use the same (domain, model, baseline, verdict)
    combinations. test uses ONLY held-out combinations, so it measures whether
    the model can handle a mix it has never seen.
    """
    d = cfg["llm"]["data"]
    seed = cfg["llm"]["seed"]
    seen, held_out = split_combinations(d["holdout_fraction"], seed)
    sets = {"train": make_examples(seen, d["n_train"], seed + 1),
            "val": make_examples(seen, d["n_val"], seed + 2),
            "test": make_examples(held_out, d["n_test"], seed + 3)}
    for name, examples in sets.items():
        with open(data_dir(cfg) / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for e in examples:
                f.write(json.dumps(e) + "\n")
    distinct = len({e["text"] for e in sets["train"]})
    log(f"  {len(seen)} combinations for training, {len(held_out)} held out for the test set")
    log(f"  train {len(sets['train']):,} examples ({distinct:,} distinct report wordings), "
        f"val {len(sets['val']):,}, test {len(sets['test']):,}")
    log(f"  saved in {data_dir(cfg).relative_to(ROOT)}")
    return sets


def load_data(cfg: dict, name: str) -> list[dict]:
    path = data_dir(cfg) / f"{name}.jsonl"
    if not path.exists():
        raise StudyError(f"Training data not found: {path}", "Create it first:  python run.py llm-data")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def to_tensors(examples: list[dict], tok: Tokenizer, variant: str, block_size: int):
    """Examples -> two integer tables: the inputs and the tokens to predict.

    For a sequence  t0 t1 t2 t3  the model reads t0 t1 t2 and must predict
    t1 t2 t3: the target is the input shifted left by one position.
    Targets inside the stats block, and padding, are set to -100, which the
    loss ignores: the model is graded only on the report.
    """
    x = torch.full((len(examples), block_size), tok.pad_id, dtype=torch.long)
    y = torch.full((len(examples), block_size), -100, dtype=torch.long)
    for row, example in enumerate(examples):
        ids, report_start = tok.encode_example(example, variant)
        if len(ids) - 1 > block_size:
            raise StudyError(f"An example has {len(ids)} tokens, more than block_size {block_size}.",
                             "Raise llm.model.block_size in config.yaml.")
        n = len(ids) - 1
        x[row, :n] = torch.tensor(ids[:-1])
        targets = torch.tensor(ids[1:])
        targets[: report_start - 1] = -100
        y[row, :n] = targets
    return x, y


# --------------------------------------------------------------- the training
def learning_rate(step: int, t: dict) -> float:
    """Warm up linearly, then decay along a cosine curve.
    Starting slowly avoids wild early updates; ending slowly lets the model settle."""
    if step < t["warmup_steps"]:
        return t["lr"] * (step + 1) / t["warmup_steps"]
    progress = (step - t["warmup_steps"]) / max(1, t["steps"] - t["warmup_steps"])
    return t["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


@torch.no_grad()
def evaluate_loss(model: GPT, x: torch.Tensor, y: torch.Tensor, batch_size: int, max_batches: int = 8) -> float:
    model.eval()
    losses = [model(x[i:i + batch_size], y[i:i + batch_size])[1].item()
              for i in range(0, min(len(x), batch_size * max_batches), batch_size)]
    model.train()
    return sum(losses) / len(losses)


def train_variant(cfg: dict, variant: str, log=print) -> Path:
    L, t, m = cfg["llm"], cfg["llm"]["train"], cfg["llm"]["model"]
    torch.manual_seed(L["seed"])   # same seed -> same starting weights and same batches
    if t.get("threads"):
        torch.set_num_threads(t["threads"])
    tok = Tokenizer()
    x_train, y_train = to_tensors(load_data(cfg, "train"), tok, variant, m["block_size"])
    x_val, y_val = to_tensors(load_data(cfg, "val"), tok, variant, m["block_size"])

    model = GPT(GPTConfig(vocab_size=len(tok), block_size=m["block_size"], n_layers=m["n_layers"],
                          n_heads=m["n_heads"], d_model=m["d_model"], dropout=m["dropout"]))
    n_params = model.n_parameters()
    log(f"\n  variant '{variant}': {n_params:,} parameters, vocabulary {len(tok)} tokens, "
        f"{len(x_train):,} training examples")
    # AdamW: the standard optimiser for transformers. weight_decay gently
    # shrinks the weights, which discourages memorising.
    optimiser = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])

    run_id = new_run_id()
    results = path_of(cfg, "results_dir")
    tag = "_quick" if cfg.get("quick") else ""
    csv_path = results / f"llm_loss_{variant}{tag}_{run_id}.csv"
    models_dir = ROOT / L["models_dir"]
    models_dir.mkdir(exist_ok=True)
    ckpt_path = models_dir / f"llm_{variant}{tag}.pt"

    lengths = (x_train != tok.pad_id).sum(dim=1)   # number of real tokens in each example
    history, best_val, start = [], float("inf"), time.time()
    deadline = start + t["max_minutes"] * 60
    model.train()
    for step in range(t["steps"]):
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, t)
        rows = torch.randint(0, len(x_train), (t["batch_size"],))     # a random batch of examples
        # Cut the batch to its longest example. Everything after that is
        # padding, and computing on padding would only waste time.
        width = int(lengths[rows].max())
        _, loss = model(x_train[rows, :width], y_train[rows, :width])
        optimiser.zero_grad(set_to_none=True)
        loss.backward()                                               # work out how to change each weight
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)       # cap the update size, for stability
        optimiser.step()                                              # apply the change

        last = step == t["steps"] - 1
        out_of_time = time.time() > deadline
        if step % t["eval_every"] == 0 or last or out_of_time:
            val = evaluate_loss(model, x_val, y_val, t["batch_size"])
            minutes = (time.time() - start) / 60
            history.append({"step": step, "train_loss": round(loss.item(), 4), "val_loss": round(val, 4),
                            "minutes": round(minutes, 2)})
            log(f"    step {step:>5}/{t['steps']}  train loss {loss.item():.3f}  val loss {val:.3f}  ({minutes:.1f} min)")
            if val < best_val:   # keep the version that does best on examples it was not trained on
                best_val = val
                save_checkpoint(ckpt_path, model, {"variant": variant, "step": step, "val_loss": val,
                                                   "n_parameters": n_params})
        if out_of_time and not last:
            log(f"    stopped at the time limit (llm.train.max_minutes = {t['max_minutes']})")
            break

    with open(csv_path, "x", newline="", encoding="utf-8") as f:   # "x": never overwrite a results file
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    plot_loss(history, variant, csv_path.with_suffix(".png"))
    log(f"    best validation loss {best_val:.3f}. Model: {ckpt_path.relative_to(ROOT)}  "
        f"Loss curve: {csv_path.with_suffix('.png').relative_to(ROOT)}")
    return ckpt_path


def plot_loss(history: list[dict], variant: str, path: Path) -> None:
    """Training and validation loss against training step.

    Both lines should fall and flatten. If validation loss turns upward while
    training loss keeps falling, the model has started to memorise."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [h["step"] for h in history]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor="#fcfcfb")
    ax.plot(steps, [h["train_loss"] for h in history], color="#2a78d6", linewidth=2, label="training batch")
    ax.plot(steps, [h["val_loss"] for h in history], color="#eb6834", linewidth=2, label="validation (unseen examples)")
    ax.set_yscale("log")
    ax.set_xlabel("training step", fontsize=9, color="#52514e")
    ax.set_ylabel("loss (log scale, lower is better)", fontsize=9, color="#52514e")
    ax.set_title(f"Loss curve, variant '{variant}'", fontsize=12, loc="left", color="#0b0b0b")
    ax.set_facecolor("#fcfcfb")
    ax.grid(color="#e1e0d9", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#52514e", labelsize=8)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="#fcfcfb")
    plt.close(fig)


def train_all(cfg: dict, log=print) -> None:
    for variant in VARIANTS:
        train_variant(cfg, variant, log)
