"""Games: tic-tac-toe endgames (real data) and simulated ping pong."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..dataset import Dataset
from ..errors import StudyError
from ..pingpong import simulate
from . import loader
from .download import fetch


@loader("tic_tac_toe")
def tic_tac_toe(settings: dict, data_dir: Path) -> Dataset:
    """UCI Tic-Tac-Toe Endgame: all 958 final boards where x moved first.
    Task (strategy): from the nine squares, tell whether x has won. Class 1 = x wins."""
    squares = ["top_left", "top_mid", "top_right", "mid_left", "centre", "mid_right",
               "bot_left", "bot_mid", "bot_right"]
    path = fetch(settings["url"], data_dir / "tic_tac_toe_endgame.csv")
    df = pd.read_csv(path, names=squares + ["result"])
    y = (df["result"] == "positive").astype(int)
    # Each square holds x, o or b (blank): three unordered categories, so each
    # becomes three 0/1 columns.
    X = pd.get_dummies(df[squares], dtype=float)
    return Dataset("tic_tac_toe", X, y, "classification", "shuffle")


def _pingpong_table(settings: dict, data_dir: Path) -> pd.DataFrame:
    if "simulation" not in settings:
        raise StudyError(
            "The ping pong datasets need a 'simulation' block in config.yaml.",
            "Restore it with:  git checkout config.yaml",
        )
    df = simulate(settings["simulation"])
    # Saved so you can open and inspect the generated games. It is rebuilt
    # identically on every run, because the simulation seed is fixed in the config.
    df.to_csv(data_dir / "pingpong_simulated.csv", index=False)
    return df


@loader("pingpong_mechanics")
def pingpong_mechanics(settings: dict, data_dir: Path) -> Dataset:
    """Mechanics: predict the height at which the ball reaches the paddle's edge."""
    df = _pingpong_table(settings, data_dir)
    df = df[df["toward"]]  # a ball flying away never arrives, so there is nothing to predict
    X = df[["ball_x", "ball_y", "ball_vx", "ball_vy"]]
    return Dataset("pingpong_mechanics", X, df["landing_y"], "regression", "shuffle")


@loader("pingpong_strategy")
def pingpong_strategy(settings: dict, data_dir: Path) -> Dataset:
    """Strategy: predict the expert's paddle move (0 = down, 1 = stay, 2 = up)."""
    df = _pingpong_table(settings, data_dir)
    X = df[["ball_x", "ball_y", "ball_vx", "ball_vy", "paddle_y"]]
    return Dataset("pingpong_strategy", X, df["move"], "classification", "shuffle")
