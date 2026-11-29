"""Tests for mlstudy/learning.py: ping pong models that learn from their own games.

They run in a temporary folder, so they never touch the real progress in
models/learning/.
"""

import numpy as np
import pandas as pd
import pytest

from mlstudy import learning
from mlstudy.arena import FEATURES, Bot, Game
from mlstudy.config import load_config


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    c = load_config(quick=True)
    c["learning"]["quick"]["models"] = ["logistic_regression", "decision_tree"]
    monkeypatch.setattr(learning, "learning_dir", lambda cfg: tmp_path)
    monkeypatch.setattr(learning, "path_of", lambda cfg, key: tmp_path)
    return c


def test_hindsight_label():
    assert learning.label(0.80, 0.50) == 2      # the ball came in above the paddle: up was right
    assert learning.label(0.20, 0.50) == 0
    assert learning.label(0.52, 0.50) == 1      # close enough: stay


def test_recorder_labels_moments_with_where_the_ball_really_arrived():
    rec = learning.Recorder(1, noise=0.0, rng=np.random.default_rng(0))
    g = Game(seed=3)
    moves, labelled_at = (1, 1), []
    for t in range(3000):
        if t % 4 == 0:
            for side in (0, 1):
                rec.note(side, np.array([g.view(side)]), np.array([g.paddles[side]]))
        ev = g.step(moves)
        if g.arrival:
            labelled_at.append(g.arrival)
            n_before = len(rec.rows)
        rec.after_step(0, g, ev)
        if g.arrival:
            side, y = g.arrival
            new = rec.rows[n_before:]
            assert new, "every arrival labels the moments since the last one"
            # Each new label must be exactly what the arrival height says for that paddle position.
            assert all(r[5] == learning.label(y, r[4]) for r in new)
    assert labelled_at
    df = rec.frame()
    assert list(df.columns) == FEATURES + ["move"] and set(df["move"]) <= {0, 1, 2}


def test_decide_many_matches_decide_for_the_expert():
    g = Game(seed=1)
    balls = np.array([g.view(1)] * 3)
    paddles = np.array([0.1, 0.5, 0.9])
    many = Bot("expert").decide_many(balls, paddles)
    one = [Bot("expert").decide(tuple(balls[i]), paddles[i]) for i in range(3)]
    assert list(many) == one


def test_play_batch_counts_are_consistent():
    r = learning.play_batch(Bot("expert"), Bot("random", rng=np.random.default_rng(0)), [1, 2, 3], ticks=1500)
    assert (r["hits"] <= r["arrivals"]).all()
    assert r["hits"][0] == r["arrivals"][0]          # the Expert returns every ball in reach
    assert r["points"][0] > r["points"][1]


def test_learning_end_to_end_keeps_progress(cfg):
    out = learning.learn(cfg, generations=1, log=lambda *a: None)
    h = learning.history(cfg)
    assert set(h["model"]) == {"logistic_regression", "decision_tree"}
    assert sorted(h["generation"].unique()) == [0, 1]
    assert h["return_rate"].between(0, 1).all()
    assert out.exists() and out.with_suffix(".png").exists()

    # A second session continues where the first stopped.
    learners = learning.load_learners(cfg)
    assert learners["decision_tree"].generation == 1
    learning.learn(cfg, generations=1, log=lambda *a: None)
    assert learning.load_learners(cfg)["decision_tree"].generation == 2

    # A match you played is learned from too.
    l = learning.load_learners(cfg)["logistic_regression"]
    moments = l.experience.head(100)
    learning.learn_from_match(cfg, l, moments)
    again = learning.load_learners(cfg)["logistic_regression"]
    assert again.games_vs_you == 1 and again.generation == 3
    assert learning.history(cfg)["source"].iloc[-1] == "you"
