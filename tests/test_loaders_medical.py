"""Phase 3 tests: medical loaders, using tiny fake files (no internet needed).

`fetch` skips the download when the file already exists, so writing a small
file into a temporary data folder is enough to exercise each loader."""

from mlstudy.loaders import load_dataset

URL = {"url": "http://example.invalid/not-used"}


def test_heart_disease_binarises_target_and_one_hot_encodes(tmp_path):
    (tmp_path / "heart_disease_cleveland.csv").write_text(
        "63.0,1.0,1.0,145.0,233.0,1.0,2.0,150.0,0.0,2.3,3.0,0.0,6.0,0\n"
        "67.0,1.0,4.0,160.0,286.0,0.0,2.0,108.0,1.0,1.5,2.0,3.0,3.0,2\n"
        "57.0,0.0,4.0,140.0,241.0,0.0,0.0,123.0,1.0,0.2,2.0,?,7.0,1\n")
    ds = load_dataset("heart_disease", URL, tmp_path)
    assert list(ds.y) == [0, 1, 1]                 # grades 1-4 all mean "disease"
    assert "cp" not in ds.X.columns and "cp_4.0" in ds.X.columns
    assert ds.X["ca"].isna().sum() == 1            # "?" became a missing value
    assert (ds.task, ds.split) == ("classification", "shuffle")


def test_breast_cancer_drops_id_and_marks_malignant_as_positive(tmp_path):
    rows = ["842302,M," + ",".join(["1.5"] * 30), "8510426,B," + ",".join(["0.5"] * 30)]
    (tmp_path / "breast_cancer_wisconsin.csv").write_text("\n".join(rows) + "\n")
    ds = load_dataset("breast_cancer", URL, tmp_path)
    assert list(ds.y) == [1, 0]
    assert ds.X.shape == (2, 30)                   # the id column is gone


def test_diabetes_treats_impossible_zeros_as_missing(tmp_path):
    (tmp_path / "diabetes_pima.csv").write_text("6,148,72,35,0,33.6,0.627,50,1\n0,85,0,29,0,26.6,0.351,31,0\n")
    ds = load_dataset("diabetes", URL, tmp_path)
    assert ds.X["insulin"].isna().all() and ds.X["blood_pressure"].isna().sum() == 1
    assert ds.X["pregnancies"].iloc[1] == 0        # zero pregnancies is a real value
