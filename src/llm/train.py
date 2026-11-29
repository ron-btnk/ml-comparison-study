"""Training helpers shared by RonGPT chat (chat.py): the learning-rate schedule
and the loss-curve chart.

TRAINING IN ONE PARAGRAPH
    Show the model a batch of example sequences. For every position in the
    answer, ask "which token comes next?" and compare its answer with the
    true next token. The loss measures how wrong it was. Backpropagation
    works out how each of the model's numbers should change to be a little
    less wrong, and the optimiser applies that small change. Repeat a few
    thousand times.
"""

from __future__ import annotations

import math
from pathlib import Path


def learning_rate(step: int, t: dict) -> float:
    """Warm up linearly, then decay along a cosine curve.
    Starting slowly avoids wild early updates; ending slowly lets the model settle."""
    if step < t["warmup_steps"]:
        return t["lr"] * (step + 1) / t["warmup_steps"]
    progress = (step - t["warmup_steps"]) / max(1, t["steps"] - t["warmup_steps"])
    return t["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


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
