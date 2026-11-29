"""Ping pong models that learn from their own games, and keep improving.

    python run.py learn                        play and learn for 1 generation
    python run.py learn --generations 5        5 generations (progress is kept between sessions)
    python run.py learn --status               where every model stands, without playing
    python run.py learn --quick                small smoke test (kept apart from the real progress)

THE QUESTION (exploratory, see DECISIONS.md)
    In the study, every model learned ping pong from 4,000 moments labelled by
    an EXPERT who knows exactly where the ball will land. Real players have no
    such teacher. Can the same models learn to play just by playing, and how
    many games does it take to catch up with the expert-taught version?

WHERE THE LABELS COME FROM: HINDSIGHT
    At every decision, a player notes what it saw (ball position and speed,
    with sensor noise, and its own paddle height). It does not know the right
    move yet. A moment later the ball reaches its edge, and now it knows where
    the ball REALLY arrived. Every note since the last arrival gets its label:

        arrived above my paddle  -> "up" would have been right
        arrived below my paddle  -> "down"
        within 0.05 of it        -> "stay"

    No expert is asked. The label is simply what happened at the table, the
    way a person learns from watching where the ball went. Moments without an
    answer (the point ended at the other side, so the ball never came back)
    are thrown away.

ONE GENERATION
    1. Play games: half against the Expert (a strong opponent sends tricky
       balls), half against itself. 24 games side by side, so the model is
       asked about all 24 at once (much faster than one by one).
    2. Add a random 4,000 of the labelled moments to the model's own experience
       (its memory holds the newest 20,000, so about 5 generations). Each model only
       learns from games it played itself (or games you played against it).
    3. Retrain on the whole experience (the newest `max_experience` moments).
    4. Test: fixed games against the Expert, the same serves every time, so
       generations can be compared. The score is the RETURN RATE: of all the
       balls that reached the model's edge, the share it hit back.

GENERATION 0 starts with 300 moments from two random players. That is enough
to learn "move towards the ball" badly, and nothing more.

Everything is kept in models/learning/ (experience, model, history), so the
next session continues where the last one stopped. Every session also writes
its own results/learning_<date>.csv and chart, never overwriting old ones.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .arena import FEATURES, NICE, THINK_EVERY, Bot, Game, _study_params, noisy_view, train_bots
from .config import ROOT, path_of
from .models import get_models
from .results import new_run_id

DEAD_ZONE = 0.05      # the same "close enough, stay" margin the expert uses


# ======================================================================= settings
def settings(cfg: dict) -> dict:
    """The `learning` section of config.yaml (its `quick` values in --quick mode)."""
    L = {k: v for k, v in cfg["learning"].items() if k != "quick"}
    if cfg.get("quick"):
        L.update(cfg["learning"].get("quick") or {})
    L["noise"] = cfg["domains"]["games"]["simulation"]["sensor_noise"]
    return L


def learning_dir(cfg: dict) -> Path:
    """models/learning (or models/learning_quick, so smoke tests never touch real progress)."""
    d = ROOT / "models" / ("learning_quick" if cfg.get("quick") else "learning")
    d.mkdir(parents=True, exist_ok=True)
    return d


def learner_names(cfg: dict) -> list[str]:
    """Every classification model of the study (or the short --quick list)."""
    names = settings(cfg).get("models") or cfg["models"]
    return [s.name for s in get_models(names) if s.supports("classification")]


# ======================================================================= hindsight
def label(arrived_y: float, paddle_y: float) -> int:
    """0 = down, 1 = stay, 2 = up: what would have been right, now that we know."""
    return 2 if arrived_y > paddle_y + DEAD_ZONE else 0 if arrived_y < paddle_y - DEAD_ZONE else 1


class Recorder:
    """Writes down what each player saw, and labels it once the ball arrives.

    Works for any number of games side by side (game i, side 0 or 1), and for
    any player, including you: the label comes from the ball, not from the
    move the player made."""

    def __init__(self, n_games: int, noise: float, rng: np.random.Generator):
        self.noise, self.rng = noise, rng
        self.pending = {(i, s): [] for i in range(n_games) for s in (0, 1)}   # seen, but no answer yet
        self.rows: list[list[float]] = []                                    # seen + the answer

    def note(self, side: int, balls: np.ndarray, paddles: np.ndarray) -> None:
        """One decision moment for `side` in every game (balls: one row per game, as that side sees it)."""
        seen = noisy_view(balls, paddles, self.noise, self.rng)
        for i, row in enumerate(seen):
            self.pending[(i, side)].append(row)

    def after_step(self, i: int, game: Game, event: str | None) -> None:
        """Call after every game step: labels moments when the ball reached an edge."""
        if game.arrival is not None:
            side, y = game.arrival
            for row in self.pending[(i, side)]:
                self.rows.append([*row, label(y, row[4])])
            self.pending[(i, side)] = []
        if event and event.startswith("point"):
            # A new serve: the winner's ball never came back, so its notes since
            # its last hit have no answer. Throw them away.
            self.pending[(i, int(event[-1]))] = []

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=FEATURES + ["move"]).astype({"move": int})


# ======================================================================= games
def play_batch(a: Bot, b: Bot, seeds: list[int], ticks: int, recorder: Recorder | None = None) -> dict:
    """Play len(seeds) games side by side for `ticks` steps each; a on the left, b on the right.

    Returns, per side, how many balls reached that side ("arrivals"), how many
    it hit back, and points won."""
    games = [Game(s) for s in seeds]
    n = len(games)
    moves = np.ones((n, 2), dtype=int)
    arrivals, hits, points = np.zeros(2), np.zeros(2), np.zeros(2)
    for t in range(ticks):
        if t % THINK_EVERY == 0:                   # both players think every 4 ticks (40 ms), as in the arena
            for side, bot in ((0, a), (1, b)):
                balls = np.array([g.view(side) for g in games])
                paddles = np.array([g.paddles[side] for g in games])
                moves[:, side] = bot.decide_many(balls, paddles)
                if recorder:
                    recorder.note(side, balls, paddles)
        for i, g in enumerate(games):
            ev = g.step((int(moves[i, 0]), int(moves[i, 1])))
            if g.arrival is not None:
                arrivals[g.arrival[0]] += 1
            if ev and ev.startswith("hit"):
                hits[int(ev[-1])] += 1
            elif ev and ev.startswith("point"):
                points[int(ev[-1])] += 1
            if recorder:
                recorder.after_step(i, g, ev)
    return {"arrivals": arrivals, "hits": hits, "points": points}


def evaluate(bot: Bot, L: dict) -> dict:
    """Fixed test: `bot` (right side) against the Expert, the same serves and
    the same sensor noise every time, so two generations are compared fairly."""
    bot.rng = np.random.default_rng(12345)
    expert = Bot("expert")
    r = play_batch(expert, bot, seeds=list(range(900_000, 900_000 + L["eval_games"])), ticks=L["eval_ticks"])
    return {"return_rate": float(r["hits"][1] / max(r["arrivals"][1], 1)),
            "points_share": float(r["points"][1] / max(r["points"].sum(), 1))}


# ======================================================================= learners
@dataclass
class Learner:
    """One model that learns from its own games. Saved in models/learning/<name>/."""
    name: str
    folder: Path
    generation: int = 0
    games: int = 0
    games_vs_you: int = 0
    experience: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=FEATURES + ["move"]))
    model: object = None

    @property
    def title(self) -> str:
        return f"{NICE.get(self.name, self.name)} (learning, gen {self.generation})"

    def bot(self, noise: float, seed: int = 0) -> Bot:
        return Bot(self.name, self.model, noise=noise, rng=np.random.default_rng(seed))

    def add(self, moments: pd.DataFrame, keep: int) -> None:
        self.experience = pd.concat([self.experience, moments], ignore_index=True).tail(keep).reset_index(drop=True)

    def retrain(self, params: dict) -> None:
        """Fresh model with the study's settings for this method, fitted on the experience."""
        spec = get_models([self.name])[0]
        pipe = spec.pipeline("classification", seed=0)
        if self.name in params:
            pipe.set_params(**{f"model__{k}": v for k, v in params[self.name].items()})
        X, y = self.experience[FEATURES], self.experience["move"].astype(int)
        if y.nunique() < 2:                        # nothing to tell apart yet: cannot fit a classifier
            raise ValueError(f"{self.name}: experience has only one kind of move")
        pipe.fit(X, y)
        self.model = pipe

    # ---- saving and loading (joblib = scikit-learn's way of saving a fitted model)
    def save(self) -> None:
        import joblib
        self.folder.mkdir(parents=True, exist_ok=True)
        self.experience.to_csv(self.folder / "experience.csv", index=False)
        joblib.dump(self.model, self.folder / "model.joblib")
        (self.folder / "state.json").write_text(json.dumps(
            {"generation": self.generation, "games": self.games, "games_vs_you": self.games_vs_you}, indent=1))

    @classmethod
    def load(cls, name: str, folder: Path) -> "Learner | None":
        import joblib
        if not (folder / "state.json").exists():
            return None
        state = json.loads((folder / "state.json").read_text())
        return cls(name, folder, state["generation"], state["games"], state.get("games_vs_you", 0),
                   pd.read_csv(folder / "experience.csv"), joblib.load(folder / "model.joblib"))


def load_learners(cfg: dict) -> dict[str, Learner]:
    """Every learner that has been started (empty until   python run.py learn   ran once)."""
    d = learning_dir(cfg)
    found = {n: Learner.load(n, d / n) for n in learner_names(cfg)}
    return {n: l for n, l in found.items() if l is not None}


# ======================================================================= history
HISTORY_COLUMNS = ["time", "run_id", "model", "generation", "moments", "games", "games_vs_you",
                   "source", "return_rate", "points_share"]


def history(cfg: dict) -> pd.DataFrame:
    path = learning_dir(cfg) / "history.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=HISTORY_COLUMNS)


def _log_row(cfg: dict, run_id: str, l: Learner, source: str, score: dict | None) -> dict:
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": run_id, "model": l.name,
           "generation": l.generation, "moments": len(l.experience), "games": l.games,
           "games_vs_you": l.games_vs_you, "source": source,
           "return_rate": None if score is None else round(score["return_rate"], 4),
           "points_share": None if score is None else round(score["points_share"], 4)}
    path = learning_dir(cfg) / "history.csv"
    pd.DataFrame([row], columns=HISTORY_COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)
    return row


def references(cfg: dict, log=print) -> dict:
    """Return rates of the fixed reference players, measured with the same test:
    Random Rick (no skill), the Expert (the teacher), and each model as trained
    in the study (4,000 moments labelled by the expert). Cached, because they
    never change while the settings stay the same."""
    L = settings(cfg)
    path = learning_dir(cfg) / "references.json"
    key = {k: L[k] for k in ("eval_games", "eval_ticks", "noise")}
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("settings") == key and set(learner_names(cfg)) <= set(cached["study"]):
            return cached
    log("  Measuring the reference players once (Random Rick, the Expert, the study's models)...")
    study = {b.name: evaluate(b, L)["return_rate"] for b in train_bots(cfg, log=lambda *_: None)
             if b.name in learner_names(cfg)}
    out = {"settings": key, "random": evaluate(Bot("random"), L)["return_rate"],
           "expert": evaluate(Bot("expert"), L)["return_rate"], "study": study}
    path.write_text(json.dumps(out, indent=1))
    return out


# ======================================================================= learning
def start(cfg: dict, name: str, params: dict) -> Learner:
    """Generation 0: two random players, a few hundred hindsight-labelled moments."""
    L = settings(cfg)
    rng = np.random.default_rng(L["seed"])
    rec = Recorder(8, L["noise"], rng)
    play_batch(Bot("random", rng=np.random.default_rng(1)), Bot("random", rng=np.random.default_rng(2)),
               seeds=list(range(8)), ticks=3000, recorder=rec)
    moments = rec.frame()
    moments = moments.sample(n=min(L["start_moments"], len(moments)), random_state=L["seed"])
    l = Learner(name, learning_dir(cfg) / name)
    l.add(moments, L["max_experience"])
    l.retrain(params)
    return l


def one_generation(cfg: dict, l: Learner, params: dict) -> int:
    """Play, add what happened to the experience, retrain. Returns the number of new moments."""
    L = settings(cfg)
    n = L["games_per_generation"]
    first = L["seed"] * 10_000_000 + l.games      # every game ever played gets its own serve sequence
    rng = np.random.default_rng(first)
    me, me_too = l.bot(L["noise"], first), l.bot(L["noise"], first + 1)
    rec_a, rec_b = Recorder(n // 2, L["noise"], rng), Recorder(n - n // 2, L["noise"], rng)
    play_batch(Bot("expert"), me, list(range(first, first + n // 2)), L["ticks_per_game"], rec_a)
    play_batch(me, me_too, list(range(first + n // 2, first + n)), L["ticks_per_game"], rec_b)
    new = pd.concat([rec_a.frame(), rec_b.frame()], ignore_index=True)
    # Keep a random sample of the new moments. Adding all of them (~19,000)
    # would push every older moment out of the memory at once, and the model
    # would only ever know its latest games.
    new = new.sample(n=min(L["moments_per_generation"], len(new)), random_state=first)
    l.add(new, L["max_experience"])
    l.retrain(params)
    l.generation += 1
    l.games += n
    return len(new)


def learn_from_match(cfg: dict, l: Learner, moments: pd.DataFrame) -> None:
    """A match you played against this learner in the window: learn from it too.
    (No test games here: that would freeze the window. `python run.py learn`
    tests the next generation as usual.)"""
    L = settings(cfg)
    l.add(moments, L["max_experience"])
    l.retrain(_study_params(cfg))
    l.generation += 1
    l.games += 1
    l.games_vs_you += 1
    l.save()
    _log_row(cfg, "window", l, "you", None)


def learn(cfg: dict, generations: int = 1, log=print) -> Path:
    """The command   python run.py learn --generations N."""
    import warnings
    warnings.filterwarnings("ignore")              # e.g. "solver stopped early": harmless here
    L = settings(cfg)
    params = _study_params(cfg)
    run_id = new_run_id()
    refs = references(cfg, log)
    learners = load_learners(cfg)
    rows = []

    log(f"\n  Reference return rates in the test (balls hit back, against the Expert):")
    log(f"    Random Rick {refs['random']:.0%}   ·   the Expert {refs['expert']:.0%}   ·   "
        "the study's models (expert-taught) " + ", ".join(f"{NICE[k]} {v:.0%}" for k, v in refs["study"].items()))

    for name in learner_names(cfg):
        if name not in learners:
            t0 = time.time()
            l = start(cfg, name, params)
            score = evaluate(l.bot(L["noise"]), L)
            l.save()
            rows.append(_log_row(cfg, run_id, l, "start", score))
            learners[name] = l
            log(f"  {NICE[name]:<20} gen  0  {len(l.experience):6,d} moments   return rate {score['return_rate']:4.0%}"
                f"   (new: learned from random play only, {time.time() - t0:.0f}s)")

    for g in range(generations):
        log(f"\n  Generation {g + 1} of {generations}: {L['games_per_generation']} games each "
            "(half vs the Expert, half vs itself), then retrain and test")
        for name, l in learners.items():
            t0 = time.time()
            before = history(cfg)
            before = before[(before["model"] == name) & before["return_rate"].notna()]
            was = before["return_rate"].iloc[-1] if len(before) else None
            new = one_generation(cfg, l, params)
            score = evaluate(l.bot(L["noise"]), L)
            l.save()
            rows.append(_log_row(cfg, run_id, l, "self-play", score))
            change = "" if was is None else f" (was {was:.0%})"
            log(f"  {NICE[name]:<20} gen {l.generation:2d}  {len(l.experience):6,d} moments   "
                f"return rate {score['return_rate']:4.0%}{change}   +{new:,} new moments, {time.time() - t0:.0f}s")

    out = path_of(cfg, "results_dir") / f"learning{'_quick' if cfg.get('quick') else ''}_{run_id}.csv"
    pd.DataFrame(rows, columns=HISTORY_COLUMNS).to_csv(out, index=False)
    chart = draw_curves(cfg, out.with_suffix(".png"), refs)
    short = lambda p: p.relative_to(ROOT) if p.is_relative_to(ROOT) else p
    log(f"\n  This session: {short(out)}   Chart of all generations so far: {short(chart)}")
    log("  Play against the learners:   python run.py play   (they also learn from your matches)")
    return out


def status(cfg: dict, log=print) -> None:
    learners = load_learners(cfg)
    if not learners:
        log("  No learners yet. Start them with:   python run.py learn")
        return
    h = history(cfg)
    for name, l in learners.items():
        tested = h[(h["model"] == name) & h["return_rate"].notna()]
        last = f"{tested['return_rate'].iloc[-1]:.0%} at gen {tested['generation'].iloc[-1]}" if len(tested) else "not tested"
        log(f"  {NICE[name]:<20} gen {l.generation:3d}   {len(l.experience):6,d} moments   {l.games:5,d} games "
            f"({l.games_vs_you} vs you)   return rate {last}")


# ======================================================================= chart
def draw_curves(cfg: dict, path: Path, refs: dict) -> Path:
    """Return rate per generation, one panel per model, with the references:
    grey dotted = Random Rick (floor), dashed = the same model taught by the
    expert in the study, solid grey = the Expert (ceiling)."""
    import matplotlib
    matplotlib.use("Agg")                          # draw to a file, no window
    import matplotlib.pyplot as plt

    h = history(cfg)
    h = h[h["return_rate"].notna()]
    names = [n for n in learner_names(cfg) if n in set(h["model"])]
    cols = min(3, len(names)) or 1
    rows = (len(names) + cols - 1) // cols or 1
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows), sharey=True, squeeze=False)
    ink, muted, accent = "#1f2328", "#6e7781", "#0969da"
    for ax, name in zip(axes.flat, names):
        d = h[h["model"] == name]
        ax.axhline(refs["expert"], color=muted, lw=1)
        ax.axhline(refs["study"].get(name, np.nan), color=ink, lw=1, ls="--")
        ax.axhline(refs["random"], color=muted, lw=1, ls=":")
        ax.plot(d["generation"], d["return_rate"], color=accent, lw=2, marker="o", ms=3.5)
        ax.set_title(NICE[name], fontsize=10, color=ink, loc="left")
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=muted, labelsize=8)
        ax.grid(axis="y", color="#d0d7de", lw=0.5)
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("balls returned vs Expert", fontsize=8, color=muted)
    for ax in axes[-1]:
        ax.set_xlabel("generation", fontsize=8, color=muted)
    fig.suptitle("Learning from their own games: return rate per generation", x=0.01, ha="left", fontsize=11, color=ink)
    fig.text(0.01, 0.005, "blue = learner   —— Expert   - - same model, expert-taught (study)   ··· Random Rick",
             fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
