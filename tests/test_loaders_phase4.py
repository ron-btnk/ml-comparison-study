"""Phase 4 tests: day-to-day and games loaders, plus the ping pong simulator.
Tiny fake files stand in for the downloads, so no internet is needed."""

import numpy as np
import pandas as pd

from mlstudy.config import load_config
from mlstudy.loaders import load_dataset
from mlstudy.pingpong import landing_y, simulate

URL = {"url": "http://example.invalid/not-used"}
SIM = {**load_config()["domains"]["games"]["simulation"], "n_samples": 500}


def test_landing_y_straight_and_with_one_bounce():
    # Flat shot: the ball arrives at the height it started from.
    assert landing_y(0.0, 0.3, 1.0, 0.0, 1.0, 1.0) == 0.3
    # Rising at 45 degrees from y=0.5 over a distance of 1: it would reach 1.5,
    # so it bounces off the top wall (at 1.0) and arrives at 0.5.
    assert np.isclose(landing_y(0.0, 0.5, 1.0, 1.0, 1.0, 1.0), 0.5)
    # Falling: would reach -0.2, bounces off the floor, arrives at 0.2.
    assert np.isclose(landing_y(0.0, 0.3, 1.0, -0.5, 1.0, 1.0), 0.2)


def test_landing_y_matches_a_step_by_step_simulation():
    """Check the 'unfolding' shortcut against simulating the bounces one by one."""
    rng = np.random.default_rng(1)
    for _ in range(50):
        x, y, vx, vy = rng.uniform(0, 0.8), rng.uniform(0, 1), rng.uniform(0.3, 1), rng.uniform(-2, 2)
        px, py, v, dt = x, y, vy, 1e-4
        while px < 1.0:
            px += vx * dt
            py += v * dt
            if py > 1:
                py, v = 2 - py, -v
            if py < 0:
                py, v = -py, -v
        assert abs(py - landing_y(x, y, vx, vy, 1.0, 1.0)) < 5e-3


def test_simulation_is_reproducible_and_in_bounds():
    a, b = simulate(SIM), simulate(SIM)
    pd.testing.assert_frame_equal(a, b)                 # same seed -> same games
    assert a["landing_y"].between(0, 1).all()
    assert set(a["move"]) == {0, 1, 2}


def test_pingpong_datasets(tmp_path):
    mech = load_dataset("pingpong_mechanics", {"simulation": SIM}, tmp_path)
    strat = load_dataset("pingpong_strategy", {"simulation": SIM}, tmp_path)
    assert mech.task == "regression" and (mech.X["ball_vx"] > -0.2).all()  # only balls coming toward the paddle
    assert strat.task == "classification" and strat.n_classes == 3
    # The answers must not be hiding among the features.
    assert not {"landing_y", "move", "toward"} & set(mech.X.columns) | set(strat.X.columns) & {"landing_y", "move", "toward"}


def test_bike_share_drops_leaky_columns_and_builds_lags(tmp_path):
    days = pd.date_range("2011-01-01", periods=12).strftime("%Y-%m-%d")
    df = pd.DataFrame({"instant": range(1, 13), "dteday": days, "season": 1, "temp": 0.3,
                       "casual": 10, "registered": [90 + i for i in range(12)], "cnt": [100 + i for i in range(12)]})
    df.to_csv(tmp_path / "bike_share_day.csv", index=False)
    ds = load_dataset("bike_share", URL, tmp_path)
    assert ds.split == "walk_forward" and len(ds.X) == 5          # first 7 days have no last-week value
    assert not {"casual", "registered", "cnt", "instant", "dteday"} & set(ds.X.columns)
    assert list(ds.y_prev) == list(ds.y - 1)                      # yesterday's count, never today's
    assert list(ds.X["cnt_yesterday"]) == list(ds.y_prev)


def test_tic_tac_toe_one_hot(tmp_path):
    (tmp_path / "tic_tac_toe_endgame.csv").write_text("x,x,x,x,o,o,x,o,o,positive\nx,o,b,o,x,b,o,b,o,negative\n")
    ds = load_dataset("tic_tac_toe", URL, tmp_path)
    assert list(ds.y) == [1, 0] and ds.X["centre_o"].tolist() == [1.0, 0.0]


def test_spam_and_house_prices(tmp_path):
    (tmp_path / "spam_spambase.csv").write_text("\n".join(",".join(["0.1"] * 57 + [str(i % 2)]) for i in range(4)))
    assert load_dataset("spam", URL, tmp_path).X.shape == (4, 57)
    pd.DataFrame({"longitude": [-122.0] * 6, "total_bedrooms": [1, None, 3, 4, 5, 6],
                  "median_house_value": [1e5] * 6, "ocean_proximity": ["INLAND", "NEAR BAY"] * 3}
                 ).to_csv(tmp_path / "house_prices_california.csv", index=False)
    ds = load_dataset("house_prices", {**URL, "max_rows": 4}, tmp_path)
    assert len(ds.X) == 4 and "ocean_proximity_INLAND" in ds.X.columns   # max_rows applied
