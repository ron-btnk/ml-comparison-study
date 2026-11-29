"""Export trained models (and RonGPT) to the browser, for the Practicals page.

    python run.py practicals           writes docs/data/practical_*.js  (a few minutes)
    python run.py practicals --quick   smaller forests, for a fast check of the code

Why export at all?
    The dashboard is a plain web page: no server, no Python. To let a reader
    play ping pong against the KNN, move a slider and watch a tree change its
    mind, or have RonGPT write a report, the page needs the models themselves.
    A fitted model is just numbers, so those numbers are written to a file:

        logistic / linear regression  one weight per feature (+ a bias)
        KNN                           every training point (it has no other "model")
        decision tree / forest        every question in every tree
        gradient boosting (XGBoost)   every small tree and the value at each leaf
        SVM                           the support vectors and their weights
        RonGPT                        all 2.8 million weights of the transformer

    docs/practicals/engine.js and rongpt.js do the same arithmetic as
    scikit-learn, XGBoost and PyTorch. Each file contains "check rows" with
    the answers Python gave; tests/test_practicals.js runs the JavaScript on
    them and fails if an answer differs.

Compact storage
    Big arrays are stored as raw binary numbers (base64 text), not as decimal
    text: 4 bytes per number instead of ~18 characters. The ping pong forest
    went from 17 MB to a few MB, which is most of what made the page slow to open.
    Tree thresholds are stored as 32-bit numbers. That is exact, not rounded:
    scikit-learn compares the data in 32-bit, so "x <= t" gives the same answer
    for t and for the largest 32-bit number not above t, which is what we store.

What is trained
    Each model uses the settings it chose in the study (newest full results
    file of that domain), otherwise its default settings, and is trained on the
    TRAIN part only. The page's "real cases" come from the TEST part, so a
    reader sees answers on rows the model never saw and can check them.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

from .config import dataset_settings, path_of
from .loaders import load_dataset
from .loaders.markets import is_forex, load_prices, long_term_features
from .models import get_models
from .pingpong import simulate

ROOT = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------- storage
def b64(a, dtype: str) -> dict:
    """A numpy array as base64 of its raw little-endian bytes. The browser
    turns it back into a typed array (Float32Array, ...) without parsing text."""
    arr = np.ascontiguousarray(np.asarray(a), dtype=np.dtype(dtype).newbyteorder("<"))
    return {"b64": base64.b64encode(arr.tobytes()).decode("ascii"), "dtype": dtype, "shape": list(arr.shape)}


def _f32_floor(t: np.ndarray) -> np.ndarray:
    """Largest 32-bit float that is <= t (see "Compact storage" above)."""
    f = t.astype(np.float32)
    too_big = f.astype(np.float64) > t
    f[too_big] = np.nextafter(f[too_big], np.float32(-np.inf))
    return f


def _plain(a) -> list:
    return [None if (isinstance(v, float) and np.isnan(v)) else v for v in np.asarray(a, dtype=float).tolist()]


# ----------------------------------------------------------------- trees
def _sk_trees(trees: list, classifier: bool) -> dict:
    """One or more scikit-learn trees as flat arrays, one entry per node.
    Node i asks "x[feat[i]] <= thr[i]?": yes -> node i+1 (scikit-learn always
    builds the left child right after its parent), no -> node right[i].
    A leaf has feat = -1, and its `right` holds the leaf's number instead:
    the leaf's answer is val[that number] (only leaves store an answer, which
    halves the file)."""
    feat, thr, right, val, n, roots = [], [], [], [], [], []
    offset, leaves = 0, 0
    for t in trees:
        tr = t.tree_
        leaf = tr.children_left == -1
        internal = ~leaf
        assert np.all(tr.children_left[internal] == np.nonzero(internal)[0] + 1), "unexpected node order"
        roots.append(offset)
        feat.append(np.where(leaf, -1, tr.feature))
        thr.append(np.where(leaf, 0, _f32_floor(tr.threshold)))
        ordinal = np.cumsum(leaf) - 1 + leaves
        right.append(np.where(leaf, ordinal, tr.children_right + offset))
        v = tr.value[leaf, 0, :]
        if classifier:
            # class counts in the leaf (bootstrap weights are whole numbers); the
            # browser divides by their sum exactly as scikit-learn does
            counts = v * tr.weighted_n_node_samples[leaf, None]
            assert np.allclose(counts, np.round(counts)), "non-integer class weights"
            val.append(np.round(counts))
        else:
            val.append(v[:, 0])
        n.append(tr.n_node_samples[leaf])
        offset += tr.node_count
        leaves += int(leaf.sum())
    vv, nn = np.concatenate(val), np.concatenate(n)
    return {"roots": roots, "feat": b64(np.concatenate(feat), "i1"), "thr": b64(np.concatenate(thr), "f4"),
            "right": b64(np.concatenate(right), "i4"), "n": b64(nn, "u2" if nn.max() < 65535 else "i4"),
            "val": b64(vv, "u2" if classifier and vv.max() < 65535 else "f8")}


def _xgb_trees(booster) -> dict:
    """XGBoost's trees in the same flat form. XGBoost asks "x < threshold?"
    (strictly smaller) in 32-bit. Missing values cannot occur: the imputer
    fills every gap before the data reaches the model."""
    feat, thr, left, right, val, roots = [], [], [], [], [], []
    offset = 0
    for js in booster.get_dump(dump_format="json"):
        nodes = {}

        def walk(nd):
            nodes[nd["nodeid"]] = nd
            for c in nd.get("children", []):
                walk(c)
        walk(json.loads(js))
        size = max(nodes) + 1
        f, t, l, r, v = [-1] * size, [0.0] * size, [-1] * size, [-1] * size, [0.0] * size
        for i, nd in nodes.items():
            if "leaf" in nd:
                v[i] = float(nd["leaf"])
            else:
                f[i] = int(str(nd["split"]).lstrip("f"))
                t[i], l[i], r[i] = float(nd["split_condition"]), nd["yes"] + offset, nd["no"] + offset
        roots.append(offset)
        feat += f; thr += t; left += l; right += r; val += v
        offset += size
    return {"roots": roots, "feat": b64(feat, "i1"), "thr": b64(thr, "f4"), "left": b64(left, "i4"),
            "right": b64(right, "i4"), "val": b64(val, "f4")}


def export_model(name: str, pipe, task: str, n_classes: int) -> dict:
    """Everything the browser needs to repeat `pipe.predict` exactly."""
    steps = pipe.named_steps
    m = {"name": name, "task": task, "n_classes": n_classes,
         "pre": {"median": _plain(steps["impute"].statistics_)}}
    if "scale" in steps:
        m["pre"]["mean"] = _plain(steps["scale"].mean_)
        m["pre"]["scale"] = _plain(steps["scale"].scale_)
    est = steps["model"]
    if isinstance(est, TransformedTargetRegressor):   # SVR inside a target scaler
        m["y_mean"], m["y_scale"] = float(est.transformer_.mean_[0]), float(est.transformer_.scale_[0])
        est = est.regressor_
    kind = type(est).__name__
    clf = task == "classification"
    if kind in ("LogisticRegression", "Ridge"):
        m.update(type="linear", coef=np.atleast_2d(est.coef_).tolist(), intercept=np.atleast_1d(est.intercept_).tolist())
    elif kind.startswith("KNeighbors"):
        m.update(type="knn", k=int(est.n_neighbors), weights=est.weights, p=float(est.p),
                 X=b64(est._fit_X, "f8"), y=b64(est._y, "i1" if clf else "f8"))
    elif kind.startswith("DecisionTree"):
        m.update(type="trees", **_sk_trees([est], clf))
    elif kind.startswith("RandomForest"):
        m.update(type="trees", forest=True, **_sk_trees(est.estimators_, clf))
    elif kind.startswith("XGB"):
        m.update(type="xgb", **_xgb_trees(est.get_booster()))
    elif kind in ("SVC", "SVR"):
        m.update(type="svm", kernel=est.kernel, gamma=float(est._gamma), coef0=float(est.coef0),
                 degree=int(est.degree), sv=b64(est.support_vectors_, "f8"), dual=b64(est._dual_coef_, "f8"),
                 rho=np.asarray(est._intercept_, dtype=float).tolist(),
                 n_support=est._n_support.tolist() if kind == "SVC" else None)
    else:
        raise ValueError(f"Cannot export a {kind} to the browser yet.")
    m["kind"] = kind
    return m


def _xgb_base(m: dict, pipe, X: pd.DataFrame) -> None:
    """XGBoost adds a starting value (the "base score") before the trees. Its
    form changed between versions, so instead of guessing it is measured:
    raw output minus the sum of the trees, on real rows."""
    est = pipe.named_steps["model"]
    Xp = pipe[:-1].transform(X.iloc[:50])
    margin = np.asarray(est.predict(Xp, output_margin=True), dtype=float)
    k = m["n_classes"] if m["task"] == "classification" and m["n_classes"] > 2 else 1
    margin = margin.reshape(len(Xp), k)
    trees = _xgb_trees(est.get_booster())
    dec = {key: np.frombuffer(base64.b64decode(trees[key]["b64"]), dtype=trees[key]["dtype"])
           for key in ("feat", "thr", "left", "right", "val")}
    sums = np.zeros_like(margin)
    for i, root in enumerate(trees["roots"]):
        for row in range(len(Xp)):
            node = root
            while dec["feat"][node] != -1:
                x = np.float32(Xp[row, dec["feat"][node]])
                node = dec["left"][node] if x < dec["thr"][node] else dec["right"][node]
            sums[row, i % k] += dec["val"][node]
    m["base"] = np.median(margin - sums, axis=0).tolist()


# ----------------------------------------------------------------- shared
def _latest_full(cfg: dict, domain: str):
    files = [f for f in sorted(path_of(cfg, "results_dir").glob(f"{domain}_2*.csv"))]
    return pd.read_csv(files[-1]) if files else None


def _study_params(cfg: dict, domain: str, dataset: str) -> dict:
    df = _latest_full(cfg, domain)
    if df is None:
        return {}
    d = df[(df["dataset"] == dataset) & (df["kind"] == "model") & (df["seed"] == 0)]
    return {r.model: json.loads(r.best_params) for r in d.drop_duplicates("model").itertuples()
            if isinstance(r.best_params, str)}


def _study_numbers(cfg: dict, domain: str, dataset: str):
    """The study's own result for this dataset (mean +/- sd over seeds), from
    the newest FULL results file, so the page can show it next to its own check."""
    df = _latest_full(cfg, domain)
    if df is None or dataset not in set(df["dataset"]):
        return None
    d = df[df["dataset"] == dataset].groupby(["model", "metric"])["value"].agg(["mean", "std"]).reset_index()
    out = {}
    for r in d.itertuples():
        if not np.isnan(r.mean):
            out.setdefault(r.model, {})[r.metric] = [round(float(r.mean), 4), round(float(r.std), 4)]
    return {"file": f"{domain}_{df['run_id'].astype(str).iloc[0]}.csv", "seeds": int(df["seed"].nunique()), "models": out}


def train_models(cfg: dict, domain: str, dataset: str, Xtr, ytr, task: str, check_rows, log) -> list[dict]:
    params = _study_params(cfg, domain, dataset)
    n_classes = int(ytr.max()) + 1 if task == "classification" else 0
    models = []
    for spec in get_models(cfg["models"]):
        if not spec.supports(task):
            continue
        pipe = spec.pipeline(task, seed=0)
        chosen = params.get(spec.name)
        if chosen:
            try:
                pipe.set_params(**{f"model__{k}": v for k, v in chosen.items()})
            except ValueError:
                chosen = None
        if cfg["quick"] and spec.name in ("random_forest", "gradient_boosting"):
            pipe.set_params(model__n_estimators=30)
        t0 = time.time()
        pipe.fit(Xtr, ytr)
        m = export_model(spec.name, pipe, task, n_classes)
        if m["type"] == "xgb":
            _xgb_base(m, pipe, Xtr)
        m["title"] = spec.title
        m["params"] = chosen or "default settings"
        ans = pipe.predict(check_rows)
        m["check"] = np.asarray(ans, dtype=float).tolist() if task == "regression" else np.asarray(ans).astype(int).tolist()
        models.append(m)
        log(f"    {spec.title:<26} {m['type']:<6} ({time.time() - t0:.1f}s)")
    return models


def _check_rows(Xtr: pd.DataFrame, Xte: pd.DataFrame, n=150) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    parts = [Xtr.iloc[rng.choice(len(Xtr), size=min(n, len(Xtr)), replace=False)]]
    if len(Xte):
        parts.append(Xte.iloc[:n])
    return pd.concat(parts)


def _split(ds, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds.X))
    n_te = len(idx) // 5
    return np.sort(idx[n_te:]), np.sort(idx[:n_te])


def _base_payload(key, title, task, Xtr, models, check):
    return {"key": key, "title": title, "task": task, "features": list(Xtr.columns), "models": models,
            "check_X": [_plain(r) for r in check.to_numpy(dtype=float)]}


# ----------------------------------------------------------------- ping pong
PP_LABELS = {"ball_x": "Ball across (1 = at my paddle)", "ball_y": "Ball height",
             "ball_vx": "Ball speed towards me", "ball_vy": "Ball speed upwards", "paddle_y": "My paddle height"}


def _arena_table(cfg: dict):
    files = sorted(path_of(cfg, "results_dir").glob("arena_2*.csv"))
    if not files:
        return None
    df = pd.read_csv(files[-1])
    table = {}
    for r in df.itertuples():
        sa, sb = (int(v) for v in str(r.score).strip("()").split(","))
        for me, pf, pa in ((r.a, sa, sb), (r.b, sb, sa)):
            t = table.setdefault(me, {"played": 0, "won": 0, "for": 0, "against": 0})
            t["played"] += 1; t["won"] += int(r.winner == me); t["for"] += pf; t["against"] += pa
    return {"file": files[-1].name, "table": table}


def build_pingpong(cfg: dict, log) -> dict:
    sim = cfg["domains"]["games"]["simulation"]
    d = simulate(sim)
    X, y = d[list(PP_LABELS)], d["move"]
    check = _check_rows(X, X.iloc[:0])
    models = train_models(cfg, "games", "pingpong_strategy", X, y, "classification", check, log)
    P = _base_payload("pingpong", "Ping pong", "classification", X, models, check)
    P.update(labels=PP_LABELS, classes=["down", "stay", "up"], noise=sim["sensor_noise"],
             arena=_arena_table(cfg), study=_study_numbers(cfg, "games", "pingpong_strategy"))
    return P


# ----------------------------------------------------------------- medical
HEART_LABELS = {"age": "Age", "sex": "Sex", "trestbps": "Resting blood pressure", "chol": "Cholesterol",
                "fbs": "Fasting blood sugar > 120 mg/dl", "thalach": "Maximum heart rate (exercise test)",
                "exang": "Chest pain during exercise", "oldpeak": "ST depression (exercise vs rest)",
                "ca": "Major vessels seen on fluoroscopy", "cp": "Chest pain type", "restecg": "Resting ECG",
                "slope": "ST segment slope at peak exercise", "thal": "Thallium stress test"}
HEART_UNITS = {"age": "years", "trestbps": "mm Hg", "chol": "mg/dl", "thalach": "beats/min", "oldpeak": "mm", "ca": "0-3"}
HEART_OPTIONS = {
    "sex": {"0": "female", "1": "male"}, "fbs": {"0": "no", "1": "yes"}, "exang": {"0": "no", "1": "yes"},
    "cp": {"1": "typical angina", "2": "atypical angina", "3": "non-anginal pain", "4": "no symptoms (asymptomatic)"},
    "restecg": {"0": "normal", "1": "ST-T wave abnormality", "2": "left ventricular hypertrophy"},
    "slope": {"1": "upsloping", "2": "flat", "3": "downsloping"},
    "thal": {"3": "normal", "6": "fixed defect", "7": "reversible defect"},
}


def _controls(features: list[str], X: pd.DataFrame, labels: dict, options: dict, units: dict) -> list[dict]:
    """Describe the form: a dropdown for codes (one-hot columns are grouped
    back into one question), a switch for yes/no, a slider for amounts."""
    out, done = [], set()
    for j, f in enumerate(features):
        if f in done:
            continue
        base, _, code = f.rpartition("_")
        if base in options and base not in features:          # one-hot group, e.g. cp_1.0 ... cp_4.0
            cols = [(i, g.rpartition("_")[2]) for i, g in enumerate(features) if g.rpartition("_")[0] == base]
            done.update(features[i] for i, _ in cols)
            out.append({"kind": "onehot", "name": base, "label": labels.get(base, base),
                        "options": [{"col": i, "code": c, "label": options[base].get(c.removesuffix(".0"), c)} for i, c in cols]})
        elif f in options:
            out.append({"kind": "select", "name": f, "col": j, "label": labels.get(f, f),
                        "options": [{"value": float(v), "label": t} for v, t in options[f].items()]})
        else:
            col = X[f].dropna()
            out.append({"kind": "number", "name": f, "col": j, "label": labels.get(f, f), "unit": units.get(f, ""),
                        "min": float(col.min()), "max": float(col.max()), "median": float(col.median()),
                        "step": 1.0 if np.all(col == np.round(col)) else float(10 ** np.floor(np.log10((col.max() - col.min()) / 100)))})
    return out


def build_medical(cfg: dict, log) -> dict:
    settings = dataset_settings(cfg, "medical", "heart_disease")
    ds = load_dataset("heart_disease", settings, path_of(cfg, "data_dir"))
    tr, te = _split(ds)
    Xtr, ytr, Xte, yte = ds.X.iloc[tr], ds.y.iloc[tr], ds.X.iloc[te], ds.y.iloc[te]
    check = _check_rows(Xtr, Xte)
    models = train_models(cfg, "medical", "heart_disease", Xtr, ytr, "classification", check, log)
    P = _base_payload("medical", "Heart disease", "classification", Xtr, models, check)
    P.update(classes=["no heart disease", "heart disease"], labels={f: HEART_LABELS.get(f, f) for f in Xtr.columns},
             controls=_controls(list(Xtr.columns), Xtr, HEART_LABELS, HEART_OPTIONS, HEART_UNITS),
             cases={"X": [_plain(r) for r in Xte.to_numpy(dtype=float)], "y": yte.astype(int).tolist(),
                    "id": [int(i) + 1 for i in te]},
             n_train=len(Xtr), study=_study_numbers(cfg, "medical", "heart_disease"))
    return P


# ----------------------------------------------------------------- housing
def build_housing(cfg: dict, log) -> dict:
    settings = dataset_settings(cfg, "daytoday", "house_prices")
    ds = load_dataset("house_prices", settings, path_of(cfg, "data_dir"))
    tr, te = _split(ds)
    Xtr, ytr, Xte, yte = ds.X.iloc[tr], ds.y.iloc[tr], ds.X.iloc[te], ds.y.iloc[te]
    check = _check_rows(Xtr, Xte)
    models = train_models(cfg, "daytoday", "house_prices", Xtr, ytr, "regression", check, log)
    P = _base_payload("housing", "House prices", "regression", Xtr, models, check)
    ocean = [f for f in Xtr.columns if f.startswith("ocean_proximity_")]
    P.update(labels={f: f.replace("_", " ") for f in Xtr.columns},
             ocean=[{"col": list(Xtr.columns).index(f), "label": f.removeprefix("ocean_proximity_").lower()} for f in ocean],
             cases={"X": [_plain(r) for r in Xte.to_numpy(dtype=float)], "y": yte.astype(float).tolist()},
             map={"lon": b64(Xtr["longitude"], "f4"), "lat": b64(Xtr["latitude"], "f4"), "price": b64(ytr, "f4"),
                  "ocean": b64(np.argmax(Xtr[ocean].to_numpy(), axis=1), "i1")},
             ranges={f: [float(Xtr[f].quantile(0.005)), float(Xtr[f].quantile(0.995))] for f in Xtr.columns},
             n_train=len(Xtr), cap=500001, study=_study_numbers(cfg, "daytoday", "house_prices"))
    return P


# ----------------------------------------------------------------- markets
FEATURE_TEXT = {"ret_21": "Return over the last month", "ret_63": "Return over the last 3 months",
                "ret_126": "Return over the last 6 months", "ret_252": "Return over the last 12 months",
                "vol_63": "Daily volatility (last 3 months)", "vs_ma200": "Distance from the 200-day average",
                "drawdown_252": "Distance below the 12-month high", "is_forex": "Currency pair?"}


def build_markets(cfg: dict, log) -> dict:
    mk = cfg["markets"]
    study = mk["stocks"] + mk["forex"]
    extra = [t for t in (cfg.get("practicals", {}) or {}).get("extra_tickers", []) if t not in study]
    settings = dataset_settings(cfg, "markets_long", "long_12m")
    data_dir = path_of(cfg, "data_dir")
    closes = {t: load_prices(t, settings, data_dir) for t in study}
    common = None
    for c in closes.values():
        common = c.index if common is None else common.intersection(c.index)
    for t in extra:                               # tickers only for the practical, not in the study
        try:
            closes[t] = load_prices(t, settings, data_dir)
        except Exception as e:                     # no internet, unknown ticker: leave it out
            log(f"    {t}: skipped ({str(e).splitlines()[0]})")
    calendar = common                              # the study's shared trading days
    cut = calendar[int(len(calendar) * 0.7)]       # models learn from windows that END before this day
    horizons = {}
    for name, h in (("3 months", 63), ("6 months", 126), ("12 months", 252)):
        ds_name = {63: "long_3m", 126: "long_6m", 252: "long_12m"}[h]
        ds = load_dataset(ds_name, dataset_settings(cfg, "markets_long", ds_name), data_dir)
        dates = pd.to_datetime(ds.extra["date"]).to_numpy()
        end = calendar.get_indexer(pd.to_datetime(ds.extra["date"])) + h      # where each label window ends
        tr = np.nonzero(end < calendar.get_loc(cut))[0]
        Xtr, ytr = ds.X.iloc[tr], ds.y.iloc[tr]
        check = _check_rows(Xtr, ds.X.iloc[len(tr):])
        log(f"  {name} ahead: {len(Xtr)} training windows ending before {cut.date()}")
        models = train_models(cfg, "markets_long", ds_name, Xtr, ytr, "classification", check, log)
        horizons[name] = {"days": h, "models": models, "n_train": len(Xtr), "features": list(Xtr.columns),
                          "check_X": [_plain(r) for r in check.to_numpy(dtype=float)],
                          "study": _study_numbers(cfg, "markets_long", ds_name),
                          "first_train": str(pd.Timestamp(dates[tr[0]]).date()) if len(tr) else None}
    series, checks = {}, []
    for t, c in closes.items():
        c = c[c.index.isin(calendar)]               # the same days the study used
        series[t] = {"days": b64(calendar.get_indexer(c.index), "i4"), "close": b64(c.to_numpy(dtype=float), "f8"),
                     "forex": is_forex(t), "in_study": t in study}
        f = long_term_features(c)
        for pos in np.linspace(260, len(c) - 1, 4).astype(int):   # features Python computes -> JS must match
            checks.append({"ticker": t, "i": int(pos), "x": _plain(f.iloc[pos].to_numpy(dtype=float))})
    return {"key": "markets", "title": "Markets", "classes": ["down", "up"],
            "calendar": b64(calendar.to_numpy().astype("datetime64[D]").astype(np.int64), "i4"),
            "cut": int(calendar.get_loc(cut)), "series": series, "horizons": horizons,
            "feature_text": FEATURE_TEXT, "feature_checks": checks}


# ----------------------------------------------------------------- tic tac toe
TTT_SQUARES = ["top_left", "top_mid", "top_right", "mid_left", "centre", "mid_right",
               "bot_left", "bot_mid", "bot_right"]


def build_tictactoe(cfg: dict, log) -> dict:
    """The study's tic-tac-toe models, for a game you can play in the browser.

    The study's task: look at a FINISHED board (x moved first) and say whether
    x has won. The models are trained on exactly that (the train part of the
    958 endgame boards). In the browser they are also asked something they
    never saw: "how good is this half-finished board for x?". That is how a
    model can choose a move, and where it goes wrong shows what it learned."""
    settings = dataset_settings(cfg, "games", "tic_tac_toe")
    ds = load_dataset("tic_tac_toe", settings, path_of(cfg, "data_dir"))
    tr, te = _split(ds)
    Xtr, ytr, Xte, yte = ds.X.iloc[tr], ds.y.iloc[tr], ds.X.iloc[te], ds.y.iloc[te]
    check = _check_rows(Xtr, Xte)
    models = train_models(cfg, "games", "tic_tac_toe", Xtr, ytr, "classification", check, log)
    P = _base_payload("tictactoe", "Tic tac toe", "classification", Xtr, models, check)
    # The unseen boards, as 9 letters each ("x", "o" or "b" for blank), with the truth.
    letters = []
    for row in Xte.itertuples(index=False):
        r = dict(zip(Xte.columns, row))
        letters.append("".join(next(v for v in "xob" if r.get(f"{s}_{v}", 0) == 1) for s in TTT_SQUARES))
    P.update(squares=TTT_SQUARES, classes=["x does not win", "x wins"], n_train=len(Xtr),
             cases={"boards": letters, "y": yte.astype(int).tolist()},
             study=_study_numbers(cfg, "games", "tic_tac_toe"))
    return P


# ----------------------------------------------------------------- main
BUILDERS = {"pingpong": build_pingpong, "tictactoe": build_tictactoe, "medical": build_medical, "housing": build_housing,
            "markets": build_markets}


def export_all(cfg: dict, only: list[str] | None = None, log=print) -> list[Path]:
    out_dir = path_of(cfg, "docs_dir") / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for key in only or BUILDERS:
        log(f"\n  {key}:")
        t0 = time.time()
        try:
            data = BUILDERS[key](cfg, log)
        except Exception as e:   # e.g. market data not downloaded: skip this one, keep the rest
            log(f"    skipped: {type(e).__name__}: {e}")
            continue
        data["quick"] = bool(cfg["quick"])
        data["generated"] = time.strftime("%Y-%m-%d %H:%M")
        path = out_dir / f"practical_{key}.js"
        text = json.dumps(data, separators=(",", ":"), allow_nan=False)
        path.write_text("// Generated by `python run.py practicals`. Do not edit by hand.\n"
                        f"window.PRACTICAL = window.PRACTICAL || {{}};\nwindow.PRACTICAL[{json.dumps(key)}] = {text};\n",
                        encoding="utf-8")
        log(f"    -> {path.name} ({path.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f}s)")
        written.append(path)
    old = out_dir / "practical_daytoday.js"          # renamed to practical_housing.js
    if old.exists() and (out_dir / "practical_housing.js").exists():
        old.unlink()
    return written
