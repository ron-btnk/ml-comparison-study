"""Look at ONE patient and ask the models: is this person sick?

    python demos/patient.py                                   a random heart-disease patient, all models
    python demos/patient.py --dataset diabetes --patient 12   patient number 12 of the diabetes file
    python demos/patient.py --model random_forest             only one model
    python demos/patient.py --list                            the datasets and how many patients each has

What happens, step by step
    1. Load one of the three medical datasets used in the study.
    2. Take the chosen patient OUT of the data. The models never see this
       person while learning, exactly like a new patient walking in.
    3. Train every model on all the other patients. Each model uses the
       settings it chose during the study (read from the latest medical
       results file), or its default settings if there is no such file.
    4. Show the patient's measurements, each model's answer and how sure it
       is, and finally what the file says the truth was.

This is a demonstration of what the models do, not medical advice: they
learned from a few hundred old hospital records.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import warnings

from _common import config, friendly_errors

# Readable names for the columns, so the patient card is understandable.
HEART = {
    "age": "Age (years)", "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (1 typical .. 4 no pain)",
    "trestbps": "Resting blood pressure (mm Hg)", "chol": "Cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1 = yes)", "restecg": "Resting ECG result (0 normal, 1-2 abnormal)",
    "thalach": "Highest heart rate reached", "exang": "Chest pain during exercise (1 = yes)",
    "oldpeak": "ST depression during exercise", "slope": "Slope of ST segment (1 up, 2 flat, 3 down)",
    "ca": "Major vessels coloured by fluoroscopy (0-3)", "thal": "Thallium test (3 normal, 6/7 defect)",
}
DIABETES = {
    "pregnancies": "Number of pregnancies", "glucose": "Blood glucose (2 h test)", "blood_pressure": "Blood pressure (mm Hg)",
    "skin_thickness": "Skin fold thickness (mm)", "insulin": "Insulin (2 h test)", "bmi": "Body mass index",
    "pedigree": "Diabetes in the family (score)", "age": "Age (years)",
}
# Breast cancer: 10 measurements of the cell nuclei in a tissue sample, each
# given 3 times: the average, its spread (standard error) and the worst value.
_CELL = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity",
         "concave points", "symmetry", "fractal dimension"]
BREAST = {f"f{i:02d}": f"{kind} {_CELL[i % 10]}" for i, kind in
          zip(range(30), ["average"] * 10 + ["spread of"] * 10 + ["worst"] * 10)}

DATASETS = {
    "heart_disease": ("heart disease", HEART, "has heart disease", "no heart disease"),
    "diabetes": ("diabetes", DIABETES, "has diabetes", "no diabetes"),
    "breast_cancer": ("breast cancer", BREAST, "tumour is malignant (cancer)", "tumour is benign (not cancer)"),
}


def load(cfg: dict, name: str):
    """The dataset exactly as the study loads it."""
    from mlstudy.config import dataset_settings, path_of
    from mlstudy.loaders import load_dataset
    return load_dataset(name, dataset_settings(cfg, "medical", name), path_of(cfg, "data_dir"))


def study_settings(cfg: dict, dataset: str) -> tuple[dict, str]:
    """{model: settings it chose in the study} from the newest medical results file."""
    import pandas as pd
    from mlstudy.config import path_of
    files = sorted(path_of(cfg, "results_dir").glob("medical_2*.csv"))
    if not files:
        return {}, ""
    df = pd.read_csv(files[-1])
    d = df[(df["dataset"] == dataset) & (df["kind"] == "model") & (df["seed"] == 0)]
    if "best_params" not in d:
        return {}, ""
    found = {}
    for r in d.itertuples():
        if isinstance(r.best_params, str) and r.model not in found:   # one row per metric: keep the first
            found[r.model] = json.loads(r.best_params)
    return found, files[-1].name


def raw_values(ds, name: str, row: int) -> dict:
    """The patient's measurements before one-hot encoding, for display."""
    X = ds.X.iloc[row]
    if name != "heart_disease":
        return X.to_dict()
    # heart_disease was one-hot encoded ("cp" became cp_1.0, cp_2.0, ...). Undo it for display.
    values = {}
    for col in HEART:
        if col in X:
            values[col] = X[col]
        else:
            ones = [c for c in X.index if c.startswith(col + "_") and X[c] == 1]
            values[col] = float(ones[0].split("_")[-1]) if ones else float("nan")
    return values


def show(x) -> str:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return str(x)
    if f != f:                     # NaN is the only value not equal to itself
        return "not measured"
    return f"{f:g}" if abs(f) >= 0.01 or f == 0 else f"{f:.4f}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Ask the models about one patient.")
    p.add_argument("--dataset", choices=list(DATASETS), default="heart_disease")
    p.add_argument("--patient", type=int, help="row number in the file (default: a random patient)")
    p.add_argument("--model", help="only this model (e.g. random_forest, knn, svm)")
    p.add_argument("--list", action="store_true", help="list the datasets and exit")
    a = p.parse_args(argv)

    cfg = config()
    if a.list:
        for name, (title, *_ ) in DATASETS.items():
            ds = load(cfg, name)
            print(f"  {name:<14} {len(ds.X):4d} patients   ({ds.y.sum()} with {title})")
        return 0

    from mlstudy.models import get_models
    # Some models warn that they stopped early while learning. Harmless here; hide it.
    warnings.filterwarnings("ignore")

    title, names, sick, healthy = DATASETS[a.dataset]
    ds = load(cfg, a.dataset)
    n = len(ds.X)
    row = a.patient if a.patient is not None else random.randrange(n)
    if not 0 <= row < n:
        print(f"  --patient must be between 0 and {n - 1} for {a.dataset}.")
        return 1

    # ---- 1. the patient card
    print(f"\n  PATIENT #{row} of {n}  ·  dataset: {a.dataset}\n")
    for col, v in raw_values(ds, a.dataset, row).items():
        print(f"    {names.get(col, col):<46} {show(v)}")

    # ---- 2. leave this patient out, train on everyone else
    others = [i for i in range(n) if i != row]
    train = ds.take(others)
    patient_X = ds.X.iloc[[row]]
    params, source = study_settings(cfg, a.dataset)
    wanted = [a.model] if a.model else cfg["models"]
    specs = [s for s in get_models(wanted) if s.supports("classification")]
    if not specs:
        print(f"\n  {a.model} cannot answer yes/no questions (it is a regression method).")
        return 1
    where = f"settings chosen in the study ({source})" if params else "default settings (no study results found)"
    print(f"\n  Training {len(specs)} model(s) on the other {len(others)} patients, with {where}...\n")

    # ---- 3. ask each model
    print(f"    {'Model':<24} {'Answer':<34} Chance of disease")
    votes = 0
    for spec in specs:
        pipe = spec.pipeline("classification", seed=0)
        if spec.name in params:
            pipe.set_params(**{f"model__{k}": v for k, v in params[spec.name].items()})
        pipe.fit(train.X, train.y)
        guess = int(pipe.predict(patient_X)[0])
        votes += guess
        if hasattr(pipe, "predict_proba"):
            chance = pipe.predict_proba(patient_X)[0][1]
            bar = "█" * round(chance * 20) + "·" * (20 - round(chance * 20))
            conf = f"{bar} {chance:4.0%}"
        else:
            conf = "(gives an answer, not a probability)"
        print(f"    {spec.title:<24} {sick if guess else healthy:<34} {conf}")

    # ---- 4. the truth
    truth = int(ds.y.iloc[row])
    print(f"\n  Majority of the models: {sick if votes > len(specs) / 2 else healthy}"
          f"  ({votes} of {len(specs)} said yes)")
    print(f"  What the hospital file says: {sick if truth else healthy}")
    print("\n  (A demonstration only, not medical advice.)\n")
    return 0


if __name__ == "__main__":
    with friendly_errors():
        sys.exit(main())
