"""Medical datasets. In all three, class 1 = "has the disease", so recall
answers the medically important question: of the sick patients, how many did
the model find?"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..dataset import Dataset
from . import loader
from .download import fetch


@loader("heart_disease")
def heart_disease(settings: dict, data_dir: Path) -> Dataset:
    """UCI Heart Disease, Cleveland subset: 303 patients, 13 measurements."""
    cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
            "exang", "oldpeak", "slope", "ca", "thal", "num"]
    path = fetch(settings["url"], data_dir / "heart_disease_cleveland.csv")
    df = pd.read_csv(path, names=cols, na_values="?")  # "?" marks a missing value in this file
    # The file grades disease 0-4. The standard task is: any disease (1-4) vs none (0).
    y = (df["num"] > 0).astype(int)
    X = df.drop(columns="num")
    # These columns are codes, not amounts (chest-pain type 4 is not "twice"
    # type 2), so each code becomes its own 0/1 column.
    X = pd.get_dummies(X, columns=["cp", "restecg", "slope", "thal"], dtype=float)
    return Dataset("heart_disease", X, y, "classification", "shuffle")


@loader("breast_cancer")
def breast_cancer(settings: dict, data_dir: Path) -> Dataset:
    """Wisconsin Diagnostic Breast Cancer: 569 tumours, 30 measurements."""
    path = fetch(settings["url"], data_dir / "breast_cancer_wisconsin.csv")
    df = pd.read_csv(path, header=None)
    # column 0 = patient id (dropped: an id carries no medical information),
    # column 1 = diagnosis, M = malignant, B = benign
    y = (df[1] == "M").astype(int)
    X = df.drop(columns=[0, 1])
    X.columns = [f"f{i:02d}" for i in range(X.shape[1])]
    return Dataset("breast_cancer", X, y, "classification", "shuffle")


@loader("diabetes")
def diabetes(settings: dict, data_dir: Path) -> Dataset:
    """Pima Indians Diabetes: 768 women, 8 measurements."""
    cols = ["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin",
            "bmi", "pedigree", "age", "outcome"]
    path = fetch(settings["url"], data_dir / "diabetes_pima.csv")
    df = pd.read_csv(path, names=cols)
    # A blood pressure or BMI of 0 is impossible: in this file 0 means "not
    # measured". Mark those as missing. They are filled in later by the
    # pipeline's imputer, using training rows only.
    for col in ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]:
        df[col] = df[col].replace(0, np.nan)
    return Dataset("diabetes", df.drop(columns="outcome"), df["outcome"].astype(int), "classification", "shuffle")
