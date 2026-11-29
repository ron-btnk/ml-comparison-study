"""Shared drawing code for the method visualisations.

Every method file has a `visualise()` function that calls one of the two
helpers here. Both use the same small made-up dataset, so the pictures of
different methods can be compared directly:

  classification: two interleaved half-circles of points ("moons"), which no
                  straight line can separate
  regression:     a noisy wave, which no straight line can follow

Each picture has three panels that change ONE hyperparameter, from "too
simple" to "too flexible", because that trade-off is the main thing to
understand about any method.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from sklearn.datasets import make_moons  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from ..config import ROOT, load_config  # noqa: E402

# Colours: two classes that stay distinguishable for colour-blind readers,
# each with a pale tint for "the model would predict this class here".
BLUE, ORANGE = "#1f4e8c", "#c4532d"
BLUE_TINT, ORANGE_TINT = "#dbe5f2", "#f4ddd3"     # notebook paper, like the results pages
SURFACE, INK, MUTED, GRID = "#ffffff", "#1d1f22", "#6f747c", "#dcdcd6"
# Dark theme for everything matplotlib draws by default (legends, tick labels, text).
import matplotlib as _mpl  # noqa: E402
_mpl.rcParams.update({"text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                      "legend.labelcolor": INK, "legend.facecolor": SURFACE, "legend.edgecolor": GRID})


def output_path(name: str) -> Path:
    folder = ROOT / load_config()["paths"]["docs_dir"] / "methods"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{name}.png"


def toy_classification(seed: int = 0):
    X, y = make_moons(n_samples=300, noise=0.28, random_state=seed)
    return train_test_split(X, y, test_size=0.4, random_state=seed)


def toy_regression(seed: int = 0):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 6, 120))
    y = np.sin(x) + 0.15 * x + rng.normal(0, 0.25, len(x))
    return train_test_split(x.reshape(-1, 1), y, test_size=0.4, random_state=seed)


def _style(ax, title: str, note: str):
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=22)
    ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b9bab3")


def classifier_panels(name: str, heading: str, panels: list[tuple[str, object]], scale: bool) -> Path:
    """Draw what each classifier in `panels` would predict everywhere on the plane.

    Coloured background = the class the model predicts at that spot.
    Dots = test points it has never seen. The accuracy on those dots is in
    each panel's subtitle, next to the accuracy on the training points: a big
    gap between the two is overfitting.
    """
    X_tr, X_te, y_tr, y_te = toy_classification()
    xx, yy = np.meshgrid(np.linspace(-1.9, 2.9, 300), np.linspace(-1.6, 2.1, 300))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.4), facecolor=SURFACE)
    for ax, (label, estimator) in zip(np.atleast_1d(axes), panels):
        model = make_pipeline(StandardScaler(), estimator) if scale else estimator
        model.fit(X_tr, y_tr)
        zz = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.pcolormesh(xx, yy, zz, cmap=ListedColormap([BLUE_TINT, ORANGE_TINT]), vmin=0, vmax=1, shading="auto")
        for cls, colour in ((0, BLUE), (1, ORANGE)):
            pts = X_te[y_te == cls]
            ax.scatter(pts[:, 0], pts[:, 1], s=22, color=colour, edgecolor=SURFACE, linewidth=0.8,
                       label=f"class {cls}")
        _style(ax, label, f"train accuracy {model.score(X_tr, y_tr):.2f}   test accuracy {model.score(X_te, y_te):.2f}")
        ax.set_xticks([]), ax.set_yticks([])
    np.atleast_1d(axes)[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle(heading, fontsize=13, color=INK, x=0.012, ha="left", y=0.995)
    fig.text(0.012, 0.01, "Background = predicted class.  Dots = unseen test points.", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    path = output_path(name)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return path


def regressor_panels(name: str, heading: str, panels: list[tuple[str, object]], scale: bool) -> Path:
    """Draw each regressor's prediction curve over a noisy wave of points."""
    X_tr, X_te, y_tr, y_te = toy_regression()
    grid = np.linspace(0, 6, 400).reshape(-1, 1)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.0), facecolor=SURFACE, sharey=True)
    for ax, (label, estimator) in zip(np.atleast_1d(axes), panels):
        model = make_pipeline(StandardScaler(), estimator) if scale else estimator
        model.fit(X_tr, y_tr)
        rmse = float(np.sqrt(np.mean((model.predict(X_te) - y_te) ** 2)))
        ax.scatter(X_te[:, 0], y_te, s=18, color="#6f747c", edgecolor=SURFACE, linewidth=0.8, label="unseen test points")
        ax.plot(grid[:, 0], model.predict(grid), color=BLUE, linewidth=2, label="model's prediction")
        _style(ax, label, f"test error (RMSE) {rmse:.2f}")
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    np.atleast_1d(axes)[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle(heading, fontsize=13, color=INK, x=0.012, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = output_path(name)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return path
