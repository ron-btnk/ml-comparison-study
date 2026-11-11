"""Phase 7 tests: the report templates and, above all, the number check."""

from mlstudy.report import dataset_report, numbers_in, verify

BLOCK = {"domain": "medical", "dataset": "heart_disease", "metric": "roc_auc", "higher_is_better": True,
         "best_model": "random_forest", "best_score": "0.916", "best_std": "0.023",
         "baseline": "random", "baseline_score": "0.522", "model_is_better": True,
         "significant": True, "p_value": "0.012", "n_seeds": "5"}


def test_template_report_passes_its_own_check():
    text = dataset_report(BLOCK)
    assert verify(text, BLOCK) == (True, [])
    assert "0.916" in text and "0.522" in text and "significant" in text


def test_a_changed_digit_is_caught():
    text = dataset_report(BLOCK).replace("0.916", "0.961")
    ok, wrong = verify(text, BLOCK)
    assert not ok and wrong == ["0.961"]


def test_an_invented_number_is_caught():
    ok, wrong = verify("Random forest reached 0.916, a gain of 75 percent over the baseline.", BLOCK)
    assert not ok and wrong == ["75"]


def test_number_extraction_details():
    assert numbers_in("RMSE fell to 54,722 from 114,116.") == ["54722", "114116"]   # thousands commas
    assert numbers_in("scored 0.50 (p = 0.012).") == ["0.5", "0.012"]             # trailing zero, final dot
    assert numbers_in("a return of -0.014 per year") == ["-0.014"]                 # negative numbers
    assert numbers_in("the long_3m and long 12m datasets") == []                   # digits inside names


def test_wording_changes_with_the_verdict():
    lost = dict(BLOCK, model_is_better=False, significant=False)
    unsure = dict(BLOCK, significant=False, p_value="0.210")
    assert "No model beat the best baseline" in dataset_report(lost)
    assert "not statistically significant" in dataset_report(unsure)
    for b in (lost, unsure):
        assert verify(dataset_report(b), b)[0]
