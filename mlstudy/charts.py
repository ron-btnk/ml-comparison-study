"""Charts with error bars, drawn from the statistics file.

Two kinds of picture are made:

  leaderboard_<domain>.png   one panel per dataset: a bar per model and per
                             baseline, with a whisker showing +/- one standard
                             deviation over seeds
  ranks.png                  each method's average rank over all datasets, with
                             the critical difference drawn as a ruler

Design choices
  * Models are blue, baselines grey. The question each chart answers is "did
    learning beat not learning?", so those two groups are what colour shows.
  * Methods keep the same position in every panel, so the eye can follow one
    method across datasets. They are not re-sorted per panel.
  * The number is printed beside every bar, so nothing depends on reading
    bar lengths precisely.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

from .config import path_of  # noqa: E402
from .metrics import get_metric  # noqa: E402
from .results import fmt  # noqa: E402

BLUE, GREY = "#1f4e8c", "#a2a39c"
SURFACE, INK, MUTED, GRID, AXIS = "#ffffff", "#1d1f22", "#6f747c", "#dcdcd6", "#b9bab3"     # notebook paper, like the results pages
# Dark theme for everything matplotlib draws by default (legends, tick labels, text).
import matplotlib as _mpl  # noqa: E402
_mpl.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                      "legend.labelcolor": INK, "legend.facecolor": SURFACE, "legend.edgecolor": GRID})


def _clean(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def leaderboard_chart(domain: str, dom: dict, out_dir: Path) -> Path:
    names = list(dom["datasets"])
    panels = [(n, m) for n in names for m in dom["datasets"][n]["metrics"]]
    cols = min(3, len(panels))
    rows = -(-len(panels) // cols)  # ceiling division
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.6 * rows), facecolor=SURFACE, squeeze=False)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    for ax, (name, metric) in zip(axes.ravel(), panels):
        d = dom["datasets"][name]
        # Baselines at the bottom, models above, same order in every panel.
        entries = sorted(d["table"][metric], key=lambda r: (r["kind"] == "model", r["model"]))
        labels, y = [], 0
        hi = max((r["mean"] or 0) + (r["std"] or 0) for r in entries) or 1.0
        for r in entries:
            is_model = r["kind"] == "model"
            labels.append(r["model"] if is_model else f"{r['model']} (baseline)")
            if r["mean"] is None:
                ax.text(0, y, "  n/a (no time order)", va="center", fontsize=8, color=MUTED)
            else:
                ax.barh(y, r["mean"], height=0.62, color=BLUE if is_model else GREY,
                        xerr=r["std"] or 0, error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 2.5})
                ax.text(r["mean"] + (r["std"] or 0) + hi * 0.02, y, fmt(r["mean"]), va="center",
                        fontsize=8, color=INK)
            y += 1
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlim(0, hi * 1.2)
        direction = "higher is better" if get_metric(metric).higher_is_better else "lower is better"
        # At most 5 axis numbers, with thousands separators, so they never collide.
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if hi >= 100 else f"{v:g}"))
        ax.set_title(f"{name}: {metric}", fontsize=10.5, color=INK, loc="left", pad=16)
        ax.text(0, 1.02, direction, transform=ax.transAxes, fontsize=8.5, color=MUTED)
        _clean(ax)
    fig.suptitle(f"{domain}: models (blue) against baselines (grey). Whiskers = +/- 1 std over seeds.",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out_dir / f"leaderboard_{domain}.png"
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return path


def rank_chart(friedman: dict, out_dir: Path, alpha: float) -> Path:
    """Average rank per method (1 = best), with the critical difference as a ruler.

    Two methods whose dots are closer together than the ruler's length are NOT
    significantly different.
    """
    ranks = friedman["average_ranks"]  # already sorted best first
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(ranks) + 2.2), facecolor=SURFACE)
    ys = range(len(ranks))[::-1]
    for y, (model, r) in zip(ys, ranks.items()):
        ax.plot([1, r], [y, y], color=GRID, linewidth=1.2, zorder=1)
        ax.scatter([r], [y], s=70, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=2)
        ax.text(r + 0.08, y, f"{r:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(list(ys), list(ranks))
    k = len(ranks)
    ax.set_xlim(0.8, k + 0.6)
    # the ruler
    cd, y_cd = friedman["critical_difference"], len(ranks) - 0.35
    ax.plot([1, 1 + cd], [y_cd, y_cd], color=INK, linewidth=2)
    ax.text(1 + cd + 0.08, y_cd, f"critical difference = {cd:.2f}", va="center", fontsize=9, color=INK)
    ax.set_ylim(-0.6, len(ranks) + 0.1)
    ax.set_xlabel("average rank over datasets (1 = best)", fontsize=9, color=MUTED)
    verdict = "methods differ" if friedman["significant"] else "no significant difference"
    ax.set_title(f"Average rank over {friedman['n_datasets']} datasets", fontsize=12, color=INK, loc="left", pad=20)
    ax.text(0, 1.03, f"Friedman p = {friedman['p_value']:.4f} ({verdict} at alpha {alpha}). "
                     "Dots closer than the ruler are not significantly different.",
            transform=ax.transAxes, fontsize=9, color=MUTED)
    _clean(ax)
    fig.tight_layout()
    path = out_dir / "ranks.png"
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return path


def draw_charts(stats: dict, cfg: dict, log=print) -> list[Path]:
    """Draw every chart into docs/charts/ (the dashboard shows them)."""
    out_dir = path_of(cfg, "docs_dir") / ("charts_quick" if stats["quick"] else "charts")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [leaderboard_chart(domain, dom, out_dir) for domain, dom in stats["domains"].items()]
    if stats["overall"]["friedman"]:
        paths.append(rank_chart(stats["overall"]["friedman"], out_dir, stats["alpha"]))
    for p in paths:
        log(f"    {p.relative_to(p.parents[2])}")
    return paths
