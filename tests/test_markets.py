"""Phase 5 tests: market features, labels, costs and the leakage checks.
Uses a made-up random-walk price series, so no internet is needed."""

import numpy as np
import pandas as pd
import pytest

from mlstudy import leakage
from mlstudy.loaders.markets import (build_long_term, build_short_term, label_and_return, long_term_features,
                                     short_term_features)
from mlstudy.metrics import get_metric

SETTINGS = {"cost_bps": {"stocks": 10, "forex": 1}, "horizon_days": 21}


def random_walk(n=2500, seed=0, start="2010-01-01"):
    rng = np.random.default_rng(seed)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.Series(prices, index=pd.bdate_range(start, periods=n))


@pytest.fixture
def cfg_wf(cfg):
    return cfg


def test_features_use_no_future_prices():
    close = random_walk()
    assert leakage.check_causal_features(close, short_term_features)[0]
    assert leakage.check_causal_features(close, long_term_features)[0]


def test_the_causality_check_catches_a_feature_that_peeks_ahead():
    def peeking(close):
        f = short_term_features(close)
        f["tomorrow"] = close.shift(-1)       # deliberately wrong
        return f.iloc[:-1]
    assert not leakage.check_causal_features(random_walk(), peeking)[0]


def test_label_is_the_future_direction():
    close = pd.Series([10.0, 11.0, 10.5, 12.0], index=pd.bdate_range("2020-01-01", periods=4))
    y, fwd = label_and_return(close, 1)
    assert list(y[:3]) == [1.0, 0.0, 1.0] and np.isnan(y.iloc[3])   # the last day has no tomorrow
    assert np.isclose(fwd.iloc[0], 0.1)
    assert leakage.check_label_alignment(random_walk(), 5)[0]


def test_short_term_dataset_is_walk_forward_with_always_up(cfg_wf):
    ds = build_short_term(random_walk(), SETTINGS, "TEST")
    assert (ds.split, ds.always_class, ds.task) == ("walk_forward", 1, "classification")
    assert not ds.X.isna().any().any()
    assert leakage.check_split_order(ds, cfg_wf)[0]
    assert leakage.check_no_answer_in_features(ds)[0]


def test_long_term_windows_do_not_overlap(cfg_wf):
    closes = {"AAA": random_walk(seed=1), "BBB=X": random_walk(seed=2)}
    ds = build_long_term(closes, SETTINGS, "long")
    assert leakage.check_non_overlapping(ds)[0]
    assert leakage.check_split_order(ds, cfg_wf)[0]
    assert ds.gap == 2 and set(ds.extra["asset"]) == {"AAA", "BBB=X"}
    assert set(ds.extra["cost"].round(6)) == {0.001, 0.0001}        # stock and forex costs differ


def test_overlap_check_catches_overlapping_windows():
    ds = build_long_term({"AAA": random_walk()}, SETTINGS, "long")
    ds.extra["horizon_days"] = 60        # pretend the horizon is longer than the 21-day spacing
    assert not leakage.check_non_overlapping(ds)[0]


def test_split_check_catches_a_missing_gap(cfg_wf):
    ds = build_long_term({"AAA": random_walk(), "BBB": random_walk(seed=3)}, SETTINGS, "long")
    ds.gap = 0                            # deliberately wrong: last training labels now end inside the test block
    assert not leakage.check_split_order(ds, cfg_wf)[0]


def test_shuffled_labels_fall_to_chance_and_planted_leak_is_obvious(cfg_wf):
    ds = build_short_term(random_walk(), SETTINGS, "TEST")
    assert leakage.check_shuffled_labels(ds, cfg_wf)[0]
    assert leakage.check_planted_leak(ds, cfg_wf)[0]


def test_net_return_charges_costs_per_trade():
    extra = pd.DataFrame({"fwd_return": [0.01, 0.01, -0.02, 0.01], "cost": 0.001, "asset": "A",
                          "periods_per_year": 1.0})
    net = get_metric("net_return").fn
    # Always in the market: earns every return, pays one entry cost.
    assert np.isclose(net(None, np.array([1, 1, 1, 1]), None, extra), (0.01 - 0.001) / 4)
    # In, out, in: three position changes (buy, sell, buy) = three costs.
    assert np.isclose(net(None, np.array([1, 0, 0, 1]), None, extra), (0.01 + 0.01 - 3 * 0.001) / 4)
    # Never in the market: no return, no cost.
    assert net(None, np.array([0, 0, 0, 0]), None, extra) == 0.0
