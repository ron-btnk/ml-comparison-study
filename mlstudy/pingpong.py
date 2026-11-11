"""A tiny simulated ping pong game, used to make two datasets.

The court is a rectangle. The ball moves in a straight line and bounces off
the top and bottom walls. A paddle sits on the right edge and can move up or
down.

    y = height  +---------------------------+
                |        o ->               |
                |                           ]  <- paddle (right edge, x = width)
    y = 0       +---------------------------+
               x = 0                     x = width

Two tasks come out of it:
  mechanics: where (which y) will the ball reach the right edge?  -> regression
  strategy:  what should the paddle do now: down, stay or up?     -> classification

The "sensors" are noisy: models see the ball's position and velocity with a
little random error, as a real player would. So no model can be perfect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MOVES = {0: "down", 1: "stay", 2: "up"}


def landing_y(x, y, vx, vy, width: float, height: float):
    """Exact y at which the ball reaches the right edge, bounces included.

    Trick: instead of simulating each bounce, imagine the ball flying straight
    through the walls ("unfolding" the court), then fold the result back. A
    path that would end at 1.3 court-heights really ends at 0.7 after one bounce.
    """
    time_to_edge = (width - x) / vx
    unfolded = y + vy * time_to_edge
    folded = np.mod(unfolded, 2 * height)
    return np.where(folded > height, 2 * height - folded, folded)


def simulate(sim: dict) -> pd.DataFrame:
    """Random game moments, one per row, with the true answers for both tasks."""
    rng = np.random.default_rng(sim["seed"])
    n, W, H = sim["n_samples"], sim["width"], sim["height"]

    x = rng.uniform(0.05 * W, 0.8 * W, n)
    y = rng.uniform(0, H, n)
    speed = rng.uniform(sim["min_speed"], sim["max_speed"], n)
    angle = rng.uniform(-sim["max_angle_deg"], sim["max_angle_deg"], n) * np.pi / 180
    # In `away_fraction` of the moments the ball is flying away from the paddle.
    toward = rng.random(n) >= sim["away_fraction"]
    vx = speed * np.cos(angle) * np.where(toward, 1, -1)
    vy = speed * np.sin(angle)
    paddle_y = rng.uniform(0, H, n)

    # ---- the true answers, computed from the exact (noise-free) state ----
    land = landing_y(x, y, np.abs(vx), vy, W, H)  # only meaningful when the ball comes toward the paddle
    # The expert player's rule: go to where the ball will arrive. While the
    # ball flies away, drift back to the middle and wait.
    target = np.where(toward, land, H / 2)
    dead = sim["dead_zone"]  # close enough: don't jitter
    move = np.where(target > paddle_y + dead, 2, np.where(target < paddle_y - dead, 0, 1))

    # ---- what the models get to see: the state, measured with noise ----
    noise = sim["sensor_noise"]
    seen = pd.DataFrame({
        "ball_x": x + rng.normal(0, noise * W, n),
        "ball_y": y + rng.normal(0, noise * H, n),
        "ball_vx": vx + rng.normal(0, noise * sim["max_speed"], n),
        "ball_vy": vy + rng.normal(0, noise * sim["max_speed"], n),
        "paddle_y": paddle_y,  # the player knows where their own paddle is
    })
    seen["toward"] = toward
    seen["landing_y"] = land
    seen["move"] = move
    return seen
