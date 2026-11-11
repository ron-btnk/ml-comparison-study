"""Phase 2 tests: the seven model definitions."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from conftest import make_classification, make_regression
from mlstudy.config import load_config
from mlstudy.dataset import Dataset
from mlstudy.evaluate import evaluate_dataset
from mlstudy.models import REGISTRY, get_models
from mlstudy.results import summarise

ALL = ["linear_regression", "logistic_regression", "knn", "svm", "decision_tree", "random_forest", "gradient_boosting"]
quiet = lambda *_: None  # noqa: E731


def fast_models(names=ALL):
    """The real definitions, but with small ensembles so the tests stay quick.
    (300 trees are not needed to check that the plumbing works.)"""
    out = []
    for spec in get_models(names):
        if "n_estimators" in spec.grid:
            spec = replace(spec, grid={**spec.grid, "n_estimators": [20]})
        out.append(spec)
    return out


@pytest.fixture
def cfg1(cfg):
    cfg["seeds"] = [0]  # one seed is enough for these checks
    return cfg


def test_exactly_the_seven_models_are_defined():
    assert sorted(REGISTRY) == sorted(ALL)


def test_models_sit_out_the_tracks_they_cannot_do():
    assert not REGISTRY["linear_regression"].supports("classification")
    assert not REGISTRY["logistic_regression"].supports("regression")
    for name in ["knn", "svm", "decision_tree", "random_forest", "gradient_boosting"]:
        assert REGISTRY[name].supports("classification") and REGISTRY[name].supports("regression")


def test_scaling_is_on_for_distance_and_penalty_based_models_only():
    scaled = {n for n, s in REGISTRY.items() if s.needs_scaling}
    assert scaled == {"linear_regression", "logistic_regression", "knn", "svm"}
    assert "scale" in dict(REGISTRY["knn"].pipeline("classification", 0).steps)
    assert "scale" not in dict(REGISTRY["random_forest"].pipeline("classification", 0).steps)


def test_every_grid_is_at_least_as_large_as_the_tuning_budget():
    """Otherwise a model with a small grid would get fewer tries than the others."""
    budget = load_config()["tuning"]["n_candidates"]
    for spec in REGISTRY.values():
        for task in spec.builders:
            assert spec.n_grid_points(task) >= budget, f"{spec.name} ({task})"


def test_all_models_learn_a_simple_classification_problem(cfg1):
    rows = evaluate_dataset(make_classification(), fast_models(), cfg1,
                            {"metrics": ["accuracy", "roc_auc"], "tune_on": "roc_auc"}, log=quiet)
    s = summarise(pd.DataFrame(rows)).set_index(["model", "metric"])["mean"]
    for name in ALL:
        if name == "linear_regression":
            assert (name, "accuracy") not in s.index
            continue
        assert s[name, "accuracy"] > 0.8, name
        assert s[name, "roc_auc"] > 0.85, name      # also checks SVM scores work for ROC-AUC
        assert s[name, "accuracy"] > s["majority", "accuracy"]


def test_all_models_learn_a_simple_regression_problem(cfg1):
    rows = evaluate_dataset(make_regression(), fast_models(), cfg1,
                            {"metrics": ["rmse"], "tune_on": "rmse"}, log=quiet)
    s = summarise(pd.DataFrame(rows)).set_index(["model", "metric"])["mean"]
    for name in ALL:
        if name == "logistic_regression":
            assert (name, "rmse") not in s.index
            continue
        assert s[name, "rmse"] < 0.6 * s["majority", "rmse"], name   # lower is better


def test_classifiers_handle_three_classes(cfg1):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(150, 2)), columns=["a", "b"])
    y = pd.cut(X["a"], [-np.inf, -0.4, 0.4, np.inf], labels=False)
    ds = Dataset("three", X, y, "classification", "shuffle")
    rows = evaluate_dataset(ds, fast_models(), cfg1, {"metrics": ["accuracy", "f1"], "tune_on": "accuracy"}, log=quiet)
    s = summarise(pd.DataFrame(rows)).set_index(["model", "metric"])["mean"]
    assert (s.xs("accuracy", level="metric").drop(["majority", "random", "same_as_yesterday"]) > 0.8).all()


def test_same_seed_gives_identical_results(cfg1):
    run = lambda: pd.DataFrame(evaluate_dataset(  # noqa: E731
        make_classification(), fast_models(["random_forest", "gradient_boosting"]), cfg1,
        {"metrics": ["accuracy"], "tune_on": "accuracy"}, log=quiet))["value"]
    pd.testing.assert_series_equal(run(), run())


def test_unknown_model_name_gives_a_helpful_error():
    from mlstudy.errors import StudyError
    with pytest.raises(StudyError):
        get_models(["neural_net"])
