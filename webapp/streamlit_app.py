"""Streamlit web app for the ML Comparison Study.

    Locally:   python -m streamlit run webapp/streamlit_app.py
    Online:    Streamlit Community Cloud, main file  webapp/streamlit_app.py

It reads the same result files as the website in docs/ and calls the same
code in mlstudy/, so every number here is the study's own. Pages:
  Overview, Results, Diagnose a patient, Re-run an experiment, The methods, How it's tested.
"""

from __future__ import annotations

import random
import sys
import time
import warnings
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent          # the project folder, one above webapp/
for p in (ROOT, ROOT / "demos"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from mlstudy.config import dataset_settings, load_config, path_of  # noqa: E402
from mlstudy.models import get_models  # noqa: E402
from mlstudy.report import build_report, pretty  # noqa: E402
from mlstudy.stats import latest_stats  # noqa: E402

st.set_page_config(page_title="ML Comparison Study", page_icon="📊", layout="wide")

SITE = "https://ron-btnk.github.io/ml-comparison-study/"
BLUE, GREY = "#2a78d6", "#a3a29b"
LOWER_IS_BETTER = {"rmse", "mae", "log_loss"}
DOMAIN_TITLES = {"medical": "Medical diagnosis", "daytoday": "Day-to-day", "games": "Games",
                 "markets_short": "Markets, next day", "markets_long": "Markets, long term"}

st.html("""<style>
[data-testid="stMainBlockContainer"] {max-width: 1120px; margin: 0 auto; padding-top: 2.2rem;}
p.lead {font-size: 1.12rem; color: #3b3a37; max-width: 70ch;}
.card {background: #fff; border: 1px solid #e1e0d9; border-radius: .7rem; padding: 1rem 1.2rem; height: 100%;}
.card h4 {margin: 0 0 .3rem; font-size: .95rem;}
.card p {margin: 0; font-size: .9rem; color: #52514e;}
.tag {display: inline-block; font-size: .75rem; font-weight: 600; border-radius: 99px; padding: .1rem .6rem;}
.tag.yes {background: #e3f2e3; color: #006300;} .tag.no {background: #efeeea; color: #52514e;}
.report {background: #f2f6fc; border-left: 3px solid #2a78d6; padding: .7rem 1rem; border-radius: .3rem;}
</style>""")


# ------------------------------------------------------------------ data
@st.cache_resource
def cfg() -> dict:
    return load_config()


@st.cache_data
def stats() -> tuple[dict, str]:
    s, path = latest_stats(cfg())
    return s, path.name


@st.cache_data
def report() -> dict:
    return build_report(stats()[0])


@st.cache_data
def scores() -> tuple[pd.DataFrame, pd.Series]:
    from mlstudy.scoring import overall_scores
    return overall_scores(cfg())


def tag(yes: bool, text_yes: str, text_no: str) -> str:
    return f'<span class="tag {"yes" if yes else "no"}">{text_yes if yes else text_no}</span>'


def bar_chart(rows: list[dict], metric: str, best: str | None) -> alt.Chart:
    """Mean ± one standard deviation over seeds; baselines in grey."""
    df = pd.DataFrame([r for r in rows if r["mean"] is not None])
    df["name"] = df["model"].map(pretty)
    df["low"], df["high"] = df["mean"] - df["std"].fillna(0), df["mean"] + df["std"].fillna(0)
    df["type"] = df["kind"].map({"model": "learned model", "baseline": "baseline"})
    order = df.sort_values("mean", ascending=metric in LOWER_IS_BETTER)["name"].tolist()
    y = alt.Y("name:N", sort=order, title=None)
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=3, height=16).encode(
        x=alt.X("mean:Q", title=f"{metric} ({'lower' if metric in LOWER_IS_BETTER else 'higher'} is better)"), y=y,
        color=alt.Color("type:N", scale=alt.Scale(domain=["learned model", "baseline"], range=[BLUE, GREY]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["name", alt.Tooltip("mean:Q", format=".3f"), alt.Tooltip("std:Q", format=".3f"), "type"])
    whiskers = alt.Chart(df).mark_rule(color="#52514e").encode(x="low:Q", x2="high:Q", y=y)
    return (bars + whiskers).properties(height=34 * len(df) + 40)


# ------------------------------------------------------------------ pages
def overview():
    s, src = stats()
    per_domain, overall = scores()
    st.title("ML Comparison Study")
    st.html('<p class="lead">Which machine-learning method works best, and for what? Seven standard methods '
            "compete on real problems: diagnosing disease, predicting markets, everyday estimates and games. "
            "Each one has to beat simple guessing rules, and a statistical test decides whether a difference "
            "is real.</p>")

    done = [d for d in DOMAIN_TITLES if d in s["domains"]]
    n_sets = sum(len(s["domains"][d]["datasets"]) for d in done)
    c = st.columns(4)
    c[0].metric("Methods compared", 7)
    c[1].metric("Datasets with full results", n_sets)
    c[2].metric("Random seeds per test", len(s["settings"]["seeds"]))
    c[3].metric("Best overall", pretty(overall.index[0]), f"{overall.iloc[0]:.0f} / 100", delta_color="off")

    st.subheader("Overall score")
    st.caption("0 = no better than the best simple guessing rule, 100 = perfect. Averaged over every finished dataset.")
    df = overall.rename("score").reset_index()
    df["name"] = df["model"].map(pretty)
    st.altair_chart(alt.Chart(df).mark_bar(color=BLUE, cornerRadiusEnd=3, height=18).encode(
        x=alt.X("score:Q", scale=alt.Scale(domain=[0, 100]), title="score out of 100"),
        y=alt.Y("name:N", sort="-x", title=None), tooltip=["name", "score"]).properties(height=260),
        width="stretch")

    f = s["overall"].get("friedman")
    if f:
        st.html(f'<div class="report">{report()["overall"]["text"]}</div>')

    st.subheader("What has been run")
    cols = st.columns(len(DOMAIN_TITLES))
    for col, (d, title) in zip(cols, DOMAIN_TITLES.items()):
        ok = d in s["domains"]
        col.html(f'<div class="card"><h4>{title}</h4>{tag(ok, "full results", "not run yet")}</div>')
    st.caption(f"Statistics file: {src}. The interactive version (play ping pong and tic tac toe against the models, "
               f"Ask RonGPT, watch the study run) is at [{SITE}]({SITE}).")


def results():
    s, _ = stats()
    rep = report()
    st.title("Results")
    domains = [d for d in DOMAIN_TITLES if d in s["domains"]]
    d = st.segmented_control("Domain", domains, format_func=DOMAIN_TITLES.get, default=domains[0])
    if not d:
        return
    dom = s["domains"][d]
    st.html(f'<div class="report">{rep["domains"][d]["text"]}</div>')
    for name, ds in dom["datasets"].items():
        st.subheader(pretty(name))
        c = ds["comparison"]
        st.html(tag(bool(c and c["significant"]), "✓ best model beats the baselines (significant)",
                    "baseline not beaten significantly") +
                f' <span style="color:#898781;font-size:.85rem">· {ds["task"]} · '
                f'{"walk-forward" if ds["split"] == "walk_forward" else "random 80/20 split"} · {ds["n_seeds"]} seeds</span>')
        entry = rep["domains"][d]["datasets"].get(name)
        if entry:
            st.write(entry["text"])
        tabs = st.tabs(ds["metrics"])
        for tab, metric in zip(tabs, ds["metrics"]):
            with tab:
                st.altair_chart(bar_chart(ds["table"][metric], metric, c and c["best_model"]), width="stretch")
    f = dom.get("friedman")
    if f:
        with st.expander("Statistical test across this domain's datasets"):
            st.write(f"Friedman test: p = {f['p_value']:.3f} "
                     f"({'the methods differ' if f['significant'] else 'no real difference between methods'}). "
                     f"Average rank (1 = best):")
            st.dataframe(pd.Series(f["average_ranks"]).rename(index=pretty).sort_values().rename("average rank"))


@st.cache_resource(show_spinner=False)
def patient_answers(dataset: str, row: int):
    """Leave the patient out, train every model on everyone else with its study settings."""
    import patient as P
    ds = P.load(cfg(), dataset)
    others = [i for i in range(len(ds.X)) if i != row]
    train, X = ds.take(others), ds.X.iloc[[row]]
    params, _ = P.study_settings(cfg(), dataset)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for spec in [m for m in get_models(cfg()["models"]) if m.supports("classification")]:
            pipe = spec.pipeline("classification", seed=0)
            if spec.name in params:
                pipe.set_params(**{f"model__{k}": v for k, v in params[spec.name].items()})
            pipe.fit(train.X, train.y)
            chance = float(pipe.predict_proba(X)[0][1]) if hasattr(pipe, "predict_proba") else None
            out.append({"model": spec.title, "says": int(pipe.predict(X)[0]), "chance": chance})
    return out, P.raw_values(ds, dataset, row), int(ds.y.iloc[row]), len(ds.X)


def diagnose():
    import patient as P
    st.title("Diagnose a patient")
    st.write("Pick a real patient. Every model is trained on all the *other* patients, using the settings it chose in "
             "the study, then asked about this one, like a new patient walking in. Not medical advice.")
    c1, c2 = st.columns([2, 1])
    dataset = c1.selectbox("Dataset", list(P.DATASETS), format_func=lambda n: P.DATASETS[n][0].capitalize())
    title, names, sick, healthy = P.DATASETS[dataset]
    n = len(P.load(cfg(), dataset).X)
    key = f"row_{dataset}"
    if key not in st.session_state:
        st.session_state[key] = random.randrange(n)
    if c2.button("Random patient", width="stretch"):
        st.session_state[key] = random.randrange(n)
    row = c1.number_input(f"Patient number (0 to {n - 1})", 0, n - 1, key=key)

    guess = st.radio("Your guess first?", ["no guess", sick, healthy], horizontal=True)
    with st.spinner("Training the models on the other patients..."):
        answers, values, truth, _ = patient_answers(dataset, int(row))

    left, right = st.columns([1, 1.3])
    with left:
        st.markdown(f"**Patient #{row}**")
        st.dataframe(pd.DataFrame({"measurement": [names.get(k, k) for k in values],
                                   "value": [P.show(v) for v in values.values()]}),
                     hide_index=True, width="stretch", height=420)
    with right:
        st.markdown("**What the models say**")
        df = pd.DataFrame(answers)
        df["answer"] = df["says"].map({1: sick, 0: healthy})
        df["right?"] = (df["says"] == truth).map({True: "✓", False: "✗"})
        st.dataframe(df[["model", "answer", "chance", "right?"]], hide_index=True, width="stretch",
                     column_config={"chance": st.column_config.ProgressColumn("chance of disease", min_value=0,
                                                                              max_value=1, format="percent")})
        votes = int(df["says"].sum())
        st.write(f"Majority: **{sick if votes > len(df) / 2 else healthy}** ({votes} of {len(df)} said yes)")
        if guess != "no guess" or st.toggle("Show the truth"):
            st.success(f"The hospital file says: **{sick if truth else healthy}**")
            if guess != "no guess":
                st.write("You were " + ("right ✓" if (guess == sick) == bool(truth) else "wrong ✗"))


def rerun():
    st.title("Re-run an experiment")
    st.write("Run the study's real code on one dataset, right now, on this server. It uses the quick budget "
             "(2 seeds, 3 settings per method, 3-fold cross-validation), so expect numbers close to the full study's, "
             "not identical.")
    options = {"heart_disease": "medical", "breast_cancer": "medical", "diabetes": "medical", "tic_tac_toe": "games"}
    name = st.selectbox("Dataset", list(options), format_func=pretty)
    if not st.button("Run it", type="primary"):
        return
    from mlstudy.evaluate import evaluate_dataset
    from mlstudy.loaders import load_dataset
    from mlstudy.results import summarise
    qcfg = load_config(quick=True)
    domain = options[name]
    settings = dataset_settings(qcfg, domain, name)
    t0 = time.time()
    with st.status("Running...", expanded=True) as box:
        ds = load_dataset(name, settings, path_of(qcfg, "data_dir"))
        st.write(f"Loaded {len(ds.X)} rows, {ds.X.shape[1]} features.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows = evaluate_dataset(ds, get_models(qcfg["models"]), qcfg, settings, log=lambda m: st.write(m.strip()))
        box.update(label=f"Done in {time.time() - t0:.0f} seconds", state="complete", expanded=False)
    pm = settings.get("primary_metric", settings["metrics"][0])
    now = summarise(pd.DataFrame(rows))
    now = now[now["metric"] == pm].set_index("model")["mean"].rename("now (quick)")
    full = stats()[0]["domains"].get(domain, {}).get("datasets", {}).get(name)
    table = now.to_frame()
    if full:
        table["full study"] = pd.Series({r["model"]: r["mean"] for r in full["table"][pm]})
    table = table.dropna(how="all")          # e.g. "same as yesterday" has no meaning here
    table.index = table.index.map(pretty)
    st.subheader(f"{pm}, {'lower' if pm in LOWER_IS_BETTER else 'higher'} is better")
    st.dataframe(table.sort_values("now (quick)", ascending=pm in LOWER_IS_BETTER).style.format("{:.3f}"),
                 width="stretch")


def methods():
    from mlstudy.dashboard import method_cards
    st.title("The seven methods")
    for i, m in enumerate(method_cards()):
        with st.container(border=True):
            a, b = st.columns([1.2, 1])
            a.subheader(m["title"])
            a.write(m["idea"])
            a.caption(f"Tasks: {', '.join(m['tasks'])} · tuned: {', '.join(m['tuned'])} · code: {m['file']}")
            img = ROOT / "docs" / m["image"]
            if img.exists():
                b.image(str(img), width="stretch")


def protocol():
    c = cfg()
    st.title("How it's tested")
    steps = [
        ("Hide a test set", "20% of each dataset is put aside. The models never see it while learning, so the final "
         "score is on data that is new to them."),
        ("Same tuning budget for everyone", f"Each method tries {c['tuning']['n_candidates']} random settings. Each "
         f"setting is scored by {c['tuning']['cv_folds']}-fold cross-validation on the training part only: train on "
         "4 parts, score on the 5th, rotate. The best setting is used."),
        ("Repeat with different seeds", f"Everything is repeated with {len(c['seeds'])} random shuffles of the data. "
         "Results are shown as the average with error bars, so one lucky split cannot decide."),
        ("Beat the baselines", "Every model is compared with rules that learn nothing: always guess the most common "
         "answer, guess the same as yesterday, guess at random. Not beating them means nothing was learned."),
        ("Markets: no peeking at the future", "Market data is never shuffled. Walk-forward testing trains on the past "
         "and tests on the next block of time, five blocks in a row. Trading costs are subtracted, and suspiciously "
         "good results are checked for leakage first."),
        ("A statistical test decides", "A Friedman test checks whether the methods' rankings differ by more than chance; "
         "if so, a Nemenyi post-hoc test says which pairs differ. A corrected t-test compares the best model with the "
         "best baseline on each dataset."),
        ("Checked reports", "The written summaries are filled in from the computed statistics, and code rejects any "
         "sentence containing a number that is not in them."),
    ]
    for i, (title, text) in enumerate(steps, 1):
        st.markdown(f"**{i}. {title}**  \n{text}")
    st.caption("These rules were written down before any results existed (see README.md), and every later judgment "
               "call is logged in DECISIONS.md.")


pg = st.navigation([
    st.Page(overview, title="Overview", icon="🏠", default=True),
    st.Page(results, title="Results", icon="📊", url_path="results"),
    st.Page(diagnose, title="Diagnose a patient", icon="🩺", url_path="patient"),
    st.Page(rerun, title="Re-run an experiment", icon="▶️", url_path="rerun"),
    st.Page(methods, title="The methods", icon="🧠", url_path="methods"),
    st.Page(protocol, title="How it's tested", icon="✅", url_path="protocol"),
])
with st.sidebar:
    st.caption("A learning project. Not medical or financial advice; no real money involved.")
    st.link_button("Interactive website ↗", SITE, width="stretch")
pg.run()
