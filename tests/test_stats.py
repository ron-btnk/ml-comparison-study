"""Phase 6 tests: the statistics, checked on small hand-made cases."""

import numpy as np
import pandas as pd

from mlstudy.stats import corrected_t_test, friedman_nemenyi, holm


def test_friedman_detects_a_method_that_always_wins():
    rng = np.random.default_rng(0)
    # 12 datasets, 4 methods. Method "a" is always best, "d" always worst.
    mat = pd.DataFrame({"a": 0.9 + rng.normal(0, 0.01, 12), "b": 0.7 + rng.normal(0, 0.01, 12),
                        "c": 0.69 + rng.normal(0, 0.01, 12), "d": 0.5 + rng.normal(0, 0.01, 12)})
    out = friedman_nemenyi(mat, alpha=0.05)
    assert out["significant"]
    assert list(out["average_ranks"])[0] == "a" and out["average_ranks"]["a"] == 1.0
    best_vs_worst = next(p for p in out["pairs"] if p["better"] == "a" and p["worse"] == "d")
    assert best_vs_worst["significant"]
    # b and c are nearly tied, so they must NOT be called different.
    b_vs_c = next(p for p in out["pairs"] if {p["better"], p["worse"]} == {"b", "c"})
    assert not b_vs_c["significant"]


def test_friedman_finds_nothing_in_pure_noise():
    rng = np.random.default_rng(1)
    mat = pd.DataFrame(rng.normal(size=(12, 5)), columns=list("abcde"))
    assert not friedman_nemenyi(mat, alpha=0.05)["significant"]


def test_critical_difference_matches_the_published_table():
    # Demsar (2006), Table 5: for 5 methods at alpha 0.05 the constant q is 2.728.
    # CD = q * sqrt(k(k+1) / (6N)); with k = 5 and N = 10 that is 1.929.
    mat = pd.DataFrame(np.random.default_rng(2).normal(size=(10, 5)), columns=list("abcde"))
    assert abs(friedman_nemenyi(mat, 0.05)["critical_difference"] - 1.929) < 0.01


def test_corrected_t_test_is_more_cautious_than_the_plain_one():
    diff = np.array([0.04, 0.05, 0.03, 0.06, 0.05])
    _, p_plain = corrected_t_test(diff, test_train_ratio=0.0)
    _, p_corrected = corrected_t_test(diff, test_train_ratio=0.25)
    assert p_plain < p_corrected          # the correction widens the uncertainty
    assert p_plain < 0.01


def test_corrected_t_test_edge_cases():
    assert corrected_t_test(np.array([0.1, 0.1, 0.1]), 0.25)[1] == 0.0   # same gain every time
    assert corrected_t_test(np.array([0.0, 0.0, 0.0]), 0.25)[1] == 1.0   # no difference at all
    assert np.isnan(corrected_t_test(np.array([0.1]), 0.25)[1])          # one unit: cannot test


def test_holm_correction():
    # Smallest p is multiplied by 3, the next by 2, the largest by 1.
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    adjusted = holm([0.01, float("nan"), 0.02])
    assert np.isnan(adjusted[1]) and np.allclose([adjusted[0], adjusted[2]], [0.02, 0.02])
