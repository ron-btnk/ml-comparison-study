"""Export trained models to the browser, for the Practicals page.

    python run.py practicals           writes docs/data/practical_*.js
    python run.py practicals --quick   the same with smaller models (a quick check)

Why export at all?
    The dashboard is a plain web page (no server, no Python). To let a reader
    play ping pong against the KNN, or move a slider and watch a tree change
    its mind, the page needs the models themselves. A fitted model is just
    numbers, so we write those numbers to a file:

        logistic / linear regression  one weight per feature (+ a bias)
        KNN                           every training point (it has no other "model")
        decision tree / forest        every question in every tree
        gradient boosting (XGBoost)   every small tree and the value at each leaf
        SVM                           the support vectors and their weights

    docs/practicals/engine.js does the same arithmetic as scikit-learn and
    XGBoost. To be sure it really does, each file also contains a few hundred
    "check rows" with the answers Python gave; tests/test_practicals.js runs
    the JavaScript on them and fails if a single answer differs.

What is trained
    Each model uses the settings it chose in the study (newest full results
    file of that domain), otherwise its default settings. It is trained on the
    TRAIN part only; the page draws "real examples" from the TEST part, so a
    reader sees answers on rows the model never saw.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

from .config import dataset_settings, path_of
from .loaders import load_dataset
from .models import get_models
from .pingpong import simulate


# Readable names for the columns, shown next to the sliders.
LABELS = {
    "pingpong_strategy": {"ball_x": "Ball across (0 = far wall, 1 = my paddle)", "ball_y": "Ball height",
                          "ball_vx": "Ball speed towards me", "ball_vy": "Ball speed upwards",
                          "paddle_y": "My paddle height"},
    "heart_disease": {"age": "Age (years)", "sex": "Sex (1 = male)", "cp": "Chest pain type (1 typical .. 4 none)",
                      "trestbps": "Resting blood pressure", "chol": "Cholesterol (mg/dl)",
                      "fbs": "Fasting blood sugar > 120 (1 = yes)", "restecg": "Resting ECG (0 normal)",
                      "thalach": "Highest heart rate reached", "exang": "Chest pain during exercise (1 = yes)",
                      "oldpeak": "ST depression during exercise", "slope": "ST slope (1 up, 2 flat, 3 down)",
                      "ca": "Blocked major vessels (0-3)", "thal": "Thallium test (3 normal, 6/7 defect)"},
    "house_prices": {"longitude": "Longitude", "latitude": "Latitude", "housing_median_age": "Median house age",
                     "total_rooms": "Rooms in the block", "total_bedrooms": "Bedrooms in the block",
                     "population": "People in the block", "households": "Households in the block",
                     "median_income": "Median income (x $10,000)", "ocean_proximity": "Location"},
    "long_12m": {"ret_21": "Return over the last month", "ret_63": "Return over the last 3 months",
                 "ret_126": "Return over the last 6 months", "ret_252": "Return over the last year",
                 "vol_63": "Daily ups and downs (volatility)", "vs_ma200": "Distance above the 200-day average",
                 "drawdown_252": "Distance below the 1-year high", "is_forex": "Currency pair (1) or stock (0)"},
}

# What each practical is. `domain`, `dataset` from config.yaml; `classes` names the answers.
PRACTICALS = {
    "pingpong": {"domain": "games", "dataset": "pingpong_strategy", "classes": ["down", "stay", "up"],
                 "title": "Ping pong"},
    "medical": {"domain": "medical", "dataset": "heart_disease", "classes": ["healthy", "heart disease"],
                "title": "Heart disease"},
    "daytoday": {"domain": "daytoday", "dataset": "house_prices", "unit": "$", "title": "House prices"},
    "markets": {"domain": "markets_long", "dataset": "long_12m", "classes": ["down", "up"],
                "title": "Markets, 12 months ahead"},
}


# ----------------------------------------------------------------- numbers
def _r(a):
    """Plain lists for JSON, at full precision. Rounding looked tempting (smaller
    files) but a tree threshold or a KNN point rounded even in the 7th digit
    can flip an answer, and the check rows would catch it."""
    return np.asarray(a, dtype=float).tolist()


def _sk_tree(t, classifier: bool) -> dict:
    """A scikit-learn tree as flat arrays: node i asks "feature[i] <= threshold[i]?"
    and goes to left[i] if yes, right[i] if no. A leaf has left = -1."""
    tr = t.tree_
    v = tr.value[:, 0, :]
    if classifier:
        v = v / v.sum(axis=1, keepdims=True)          # class shares in the leaf
    leaf = tr.children_left == -1
    return {"f": tr.feature.tolist(), "t": [0 if l else x for l, x in zip(leaf, _r(tr.threshold))],
            "l": tr.children_left.tolist(), "r": tr.children_right.tolist(),
            "n": tr.n_node_samples.tolist(),
            "v": [_r(row) if classifier else _r(row[0]) for row in v]}


def _xgb_trees(booster) -> list[dict]:
    """XGBoost trees in the same flat form. XGBoost asks "x < threshold?" (strictly
    smaller) and has a branch for missing values; the engine follows both rules."""
    out = []
    for js in booster.get_dump(dump_format="json"):
        nodes = {}

        def walk(n):
            nodes[n["nodeid"]] = n
            for c in n.get("children", []):
                walk(c)
        walk(json.loads(js))
        size = max(nodes) + 1
        f, t, l, r, m, v = [-1] * size, [0.0] * size, [-1] * size, [-1] * size, [-1] * size, [0.0] * size
        for i, n in nodes.items():
            if "leaf" in n:
                v[i] = float(n["leaf"])
            else:
                f[i] = int(n["split"][1:]) if n["split"].startswith("f") else int(n["split"])
                t[i], l[i], r[i], m[i] = float(n["split_condition"]), n["yes"], n["no"], n["missing"]
        out.append({"f": f, "t": t, "l": l, "r": r, "m": m, "v": v})   # exact floats: XGBoost compares in float32
    return out


def export_model(name: str, pipe, task: str, n_classes: int) -> dict:
    """Everything the browser needs to repeat `pipe.predict` exactly."""
    steps = pipe.named_steps
    m = {"name": name, "pre": {"median": _r(steps["impute"].statistics_)}}
    if "scale" in steps:
        m["pre"]["mean"], m["pre"]["scale"] = _r(steps["scale"].mean_), _r(steps["scale"].scale_)
    est = steps["model"]
    if isinstance(est, TransformedTargetRegressor):   # SVR inside a target scaler
        m["y_mean"], m["y_scale"] = float(est.transformer_.mean_[0]), float(est.transformer_.scale_[0])
        est = est.regressor_
    kind = type(est).__name__
    if kind in ("LogisticRegression", "Ridge"):
        m.update(type="linear", coef=_r(np.atleast_2d(est.coef_)), intercept=_r(np.atleast_1d(est.intercept_)))
    elif kind.startswith("KNeighbors"):
        m.update(type="knn", k=int(est.n_neighbors), weights=est.weights, p=float(est.p),
                 X=_r(est._fit_X), y=_r(est._y if task == "regression" else est._y))
    elif kind.startswith("DecisionTree"):
        m.update(type="tree", tree=_sk_tree(est, task == "classification"))
    elif kind.startswith("RandomForest"):
        m.update(type="forest", trees=[_sk_tree(t, task == "classification") for t in est.estimators_])
    elif kind.startswith("XGB"):
        m.update(type="xgb", trees=_xgb_trees(est.get_booster()), lr=float(est.get_params()["learning_rate"] or 0.3))
    elif kind in ("SVC", "SVR"):
        m.update(type="svm", kernel=est.kernel, gamma=float(est._gamma), coef0=float(est.coef0),
                 degree=int(est.degree), sv=_r(est.support_vectors_), dual=_r(est._dual_coef_),
                 rho=_r(est._intercept_), n_support=est._n_support.tolist() if kind == "SVC" else None)
    else:
        raise ValueError(f"Cannot export a {kind} to the browser yet.")
    m["kind"] = kind
    m["task"] = task
    m["n_classes"] = n_classes
    return m


def _xgb_base(m: dict, pipe, X: pd.DataFrame) -> None:
    """XGBoost adds a starting value (the "base score") before the trees.
    Its exact form changed between versions, so instead of guessing we
    measure it: raw output minus the sum of the trees, on real rows."""
    est = pipe.named_steps["model"]
    Xp = pipe[:-1].transform(X.iloc[:50])
    margin = np.asarray(est.predict(Xp, output_margin=True), dtype=float)
    k = m["n_classes"] if m["task"] == "classification" and m["n_classes"] > 2 else 1
    margin = margin.reshape(len(Xp), k)
    sums = np.zeros_like(margin)
    for i, t in enumerate(m["trees"]):
        for row in range(len(Xp)):
            node = 0
            while t["l"][node] != -1:
                x = Xp[row, t["f"][node]]
                node = t["m"][node] if np.isnan(x) else (t["l"][node] if np.float32(x) < np.float32(t["t"][node]) else t["r"][node])
            sums[row, i % k] += t["v"][node]
    m["base"] = np.median(margin - sums, axis=0).tolist()


# ----------------------------------------------------------------- datasets
def _study_params(cfg: dict, domain: str, dataset: str) -> dict:
    files = [f for f in sorted(path_of(cfg, "results_dir").glob(f"{domain}_2*.csv")) if not f.stem.endswith("config")]
    if not files:
        return {}
    df = pd.read_csv(files[-1])
    d = df[(df["dataset"] == dataset) & (df["kind"] == "model") & (df["seed"] == 0)]
    return {r.model: json.loads(r.best_params) for r in d.itertuples() if isinstance(r.best_params, str)}


def _data(cfg: dict, key: str):
    p = PRACTICALS[key]
    if key == "pingpong":
        # Exactly what the arena trains on: the simulated moments.
        d = simulate(cfg["domains"]["games"]["simulation"])
        X = d[list(LABELS["pingpong_strategy"])]
        return X, d["move"], X.iloc[:0], d["move"].iloc[:0], "classification"
    settings = dataset_settings(cfg, p["domain"], p["dataset"])
    ds = load_dataset(p["dataset"], settings, path_of(cfg, "data_dir"))
    n = len(ds.X)
    if ds.split == "walk_forward":            # past -> future, like the study
        cut = int(n * 0.75)
        tr, te = np.arange(cut), np.arange(cut, n)
    else:
        rng = np.random.default_rng(0)
        idx = rng.permutation(n)
        te, tr = np.sort(idx[: n // 5]), np.sort(idx[n // 5:])
    return ds.X.iloc[tr], ds.y.iloc[tr], ds.X.iloc[te], ds.y.iloc[te], ds.task


def _python_answer(pipe, X, task):
    if task == "regression":
        return np.asarray(pipe.predict(X), dtype=float).tolist()
    return np.asarray(pipe.predict(X)).astype(int).tolist()


def build(cfg: dict, key: str, log=print) -> dict:
    p = PRACTICALS[key]
    Xtr, ytr, Xte, yte, task = _data(cfg, key)
    if cfg["quick"] and len(Xtr) > 1200:
        Xtr, ytr = Xtr.iloc[:1200], ytr.iloc[:1200]
    params = _study_params(cfg, p["domain"], p["dataset"])
    n_classes = int(ytr.max()) + 1 if task == "classification" else 0
    models, rng = [], np.random.default_rng(1)
    check = Xtr.iloc[rng.choice(len(Xtr), size=min(150, len(Xtr)), replace=False)]
    if len(Xte):
        check = pd.concat([check, Xte.iloc[: 150]])
    for spec in get_models(cfg["models"]):
        if not spec.supports(task):
            continue
        pipe = spec.pipeline(task, seed=0)
        chosen = params.get(spec.name)
        if chosen:
            pipe.set_params(**{f"model__{k}": v for k, v in chosen.items()})
        if cfg["quick"] and spec.name in ("random_forest", "gradient_boosting"):
            pipe.set_params(model__n_estimators=30)
        t0 = time.time()
        pipe.fit(Xtr, ytr)
        m = export_model(spec.name, pipe, task, n_classes)
        if m["type"] == "xgb":
            _xgb_base(m, pipe, Xtr)
        m["title"] = spec.title
        m["params"] = chosen or "default settings"
        m["check"] = _python_answer(pipe, check, task)
        models.append(m)
        log(f"    {spec.title:<26} {m['type']:<7} ({time.time() - t0:.1f}s)")
    lab = LABELS.get(p["dataset"], {})
    feats = list(Xtr.columns)
    stats = {f: {"min": float(np.nanmin(Xtr[f])), "max": float(np.nanmax(Xtr[f])),
                 "median": float(np.nanmedian(Xtr[f])),
                 "int": bool(np.all(np.isnan(Xtr[f]) | (Xtr[f] == np.round(Xtr[f]))))} for f in feats}
    examples = Xte.iloc[:300] if len(Xte) else Xtr.iloc[:0]
    return {"key": key, "title": p["title"], "dataset": p["dataset"], "task": task,
            "classes": p.get("classes"), "unit": p.get("unit"),
            "features": feats, "labels": {f: _label(f, lab) for f in feats}, "stats": stats,
            "train_y": _r(ytr.to_numpy(dtype=float)),
            "examples": {"X": [[None if np.isnan(v) else v for v in _r(r)] for r in examples.to_numpy(dtype=float)],
                         "y": _r(yte.iloc[: len(examples)].to_numpy(dtype=float))},
            "check_X": [[None if np.isnan(v) else v for v in _r(r)] for r in check.to_numpy(dtype=float)],
            "models": models, "quick": bool(cfg["quick"])}


def _label(f: str, lab: dict) -> str:
    """Readable slider name. One-hot columns such as "cp_4.0" (one column per
    category, 1 = this category) become "Chest pain type: 4 (1 = yes)"."""
    if f in lab:
        return lab[f]
    base, _, value = f.rpartition("_")
    if base in lab or base == "ocean_proximity":
        name = lab.get(base, "Near the ocean").split(" (")[0]
        value = value[:-2] if value.endswith(".0") else value
        return f"{name}: {value.lower()} (1 = yes)"
    return f


def export_all(cfg: dict, only: list[str] | None = None, log=print) -> list[Path]:
    out_dir = path_of(cfg, "docs_dir") / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for key in only or PRACTICALS:
        log(f"\n  {PRACTICALS[key]['title']}:")
        try:
            data = build(cfg, key, log)
        except Exception as e:   # e.g. market data not downloaded yet: skip this one, keep the rest
            log(f"    skipped: {e}")
            continue
        path = out_dir / f"practical_{key}.js"
        text = json.dumps(data, separators=(",", ":"), allow_nan=False)
        path.write_text("// Generated by `python run.py practicals`. Do not edit by hand.\n"
                        f"window.PRACTICAL = window.PRACTICAL || {{}};\nwindow.PRACTICAL[{json.dumps(key)}] = {text};\n",
                        encoding="utf-8")
        log(f"    -> {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
        written.append(path)
    return written
