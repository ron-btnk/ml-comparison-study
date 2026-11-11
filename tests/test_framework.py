"""Phase 1 tests: splits, baselines, the evaluation loop and result saving."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from conftest import make_classification, make_regression
from mlstudy.baselines import majority, random_guess, same_as_yesterday
from mlstudy.errors import StudyError
from mlstudy.evaluate import evaluate_dataset
from mlstudy.models import ModelSpec
from mlstudy.results import save_results, summarise, summary_text
from mlstudy.splits import outer_splits, walk_forward

SETTINGS = {"metrics": ["accuracy", "roc_auc"], "tune_on": "roc_auc"}


# ---------------------------------------------------------------- splits
def test_walk_forward_never_trains_on_the_future():
    for train, test in walk_forward(n=200, n_folds=4, min_train_fraction=0.5, gap=5):
        assert train.max() < test.min() - 5 + 1  # gap rows are dropped in between
        assert train.max() + 5 < test.min()


def test_walk_forward_test_blocks_do_not_overlap_and_cover_the_tail():
    tests = [te for _, te in walk_forward(n=203, n_folds=4, min_train_fraction=0.5)]
    joined = np.concatenate(tests)
    assert len(joined) == len(set(joined))
    assert joined.min() == 101 and joined.max() == 202


def test_walk_forward_too_little_data_gives_a_helpful_error():
    with pytest.raises(StudyError):
        list(walk_forward(n=6, n_folds=5, min_train_fraction=0.5))


def test_shuffle_split_is_reproducible_and_disjoint(cfg):
    ds = make_classification()
    (tr1, te1), = outer_splits(ds, 0, cfg)
    (tr2, te2), = outer_splits(ds, 0, cfg)
    (_, te3), = outer_splits(ds, 1, cfg)
    assert np.array_equal(te1, te2)          # same seed -> same split
    assert not np.array_equal(te1, te3)      # other seed -> other split
    assert not set(tr1) & set(te1)           # no row is in both parts


# ---------------------------------------------------------------- baselines
def test_majority_predicts_most_common_class_or_mean():
    rng = np.random.default_rng(0)
    pred, _ = majority(np.array([0, 1, 1, 1]), 5, None, rng, make_classification())
    assert list(pred) == [1] * 5
    pred, _ = majority(np.array([1.0, 3.0]), 2, None, rng, make_regression())
    assert list(pred) == [2.0, 2.0]


def test_majority_becomes_always_up_on_market_data():
    ds = make_classification(always_class=1)
    pred, _ = majority(np.array([0, 0, 0, 1]), 3, None, np.random.default_rng(0), ds)
    assert list(pred) == [1, 1, 1]  # "up" even though "down" was more common in training


def test_same_as_yesterday_is_na_without_time_order():
    assert same_as_yesterday(np.array([0, 1]), 2, None, np.random.default_rng(0), make_classification()) is None


def test_same_as_yesterday_copies_previous_value():
    pred, _ = same_as_yesterday(None, 3, np.array([1, 0, 1]), np.random.default_rng(0), make_classification())
    assert list(pred) == [1, 0, 1]


def test_random_guess_is_about_half_right_on_two_classes():
    rng = np.random.default_rng(0)
    pred, _ = random_guess(np.array([0, 1]), 4000, None, rng, make_classification())
    assert 0.45 < pred.mean() < 0.55


# ---------------------------------------------------------------- evaluation loop
def _toy_spec():
    return ModelSpec("toy_logreg", {"classification": lambda seed: LogisticRegression()}, {"C": [0.1, 1.0, 10.0]},
                     needs_scaling=True)


def test_evaluate_runs_baselines_and_models_and_model_beats_baselines(cfg):
    rows = evaluate_dataset(make_classification(), [_toy_spec()], cfg, SETTINGS, log=lambda *_: None)
    s = summarise(pd.DataFrame(rows)).set_index(["model", "metric"])["mean"]
    assert s["toy_logreg", "accuracy"] > 0.85          # the toy problem is learnable
    assert s["toy_logreg", "accuracy"] > s["majority", "accuracy"]
    assert abs(s["majority", "roc_auc"] - 0.5) < 1e-9  # constant guess cannot rank
    assert np.isnan(s["same_as_yesterday", "accuracy"])  # n/a: no time order


def test_model_that_cannot_do_the_task_sits_out(cfg):
    rows = evaluate_dataset(make_regression(), [_toy_spec()], cfg, {"metrics": ["rmse"], "tune_on": "rmse"},
                            log=lambda *_: None)
    assert {r["model"] for r in rows} == {"majority", "same_as_yesterday", "random"}


def test_wrong_metric_for_task_gives_a_helpful_error(cfg):
    with pytest.raises(StudyError):
        evaluate_dataset(make_regression(), [], cfg, SETTINGS, log=lambda *_: None)


def test_walk_forward_evaluation_uses_persistence_baseline(cfg):
    ds = make_classification(split="walk_forward")
    ds.y_prev = ds.y.shift(1).fillna(0).astype(int)
    rows = evaluate_dataset(ds, [_toy_spec()], cfg, SETTINGS, log=lambda *_: None)
    df = pd.DataFrame(rows)
    assert df["fold"].nunique() == 3
    assert df[(df["model"] == "same_as_yesterday") & (df["metric"] == "accuracy")]["value"].notna().all()


# ---------------------------------------------------------------- results
def test_results_are_never_overwritten(cfg, tmp_path):
    rows = evaluate_dataset(make_classification(), [], cfg, SETTINGS, log=lambda *_: None)
    p1 = save_results(rows, "toy", cfg, tmp_path, "20260101_000000")
    p2 = save_results(rows, "toy", cfg, tmp_path, "20260101_000000")  # same timestamp on purpose
    assert p1 != p2 and p1.exists() and p2.exists()
    assert "baseline" in summary_text(pd.read_csv(p1))
