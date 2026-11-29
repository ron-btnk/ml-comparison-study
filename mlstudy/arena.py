"""The ping pong arena: the trained models play actual matches.

    python run.py arena            tournament with live commentary in the terminal
    python run.py play             open a window and play against the models yourself

How a model plays
-----------------
Every model learned the `pingpong_strategy` task: given what it sees (ball
position, ball speed, own paddle height) predict the expert's move: down,
stay or up. In the arena it simply does that, a few times per second, and the
paddle follows. Nothing else is added: no hand-written tricks. A model that
learned the task well tracks the ball; a model that learned it badly drifts.

Both paddles use the same brain wiring. The left player sees a mirrored court
(as if it stood on the right), so a model only ever needs to know one side.

Each model is trained with the settings it picked during the study (read
from the latest games results file) on the same simulated moments, so the
arena is a second, very visual test of the same models.
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from .config import path_of
from .models import get_models
from .pingpong import landing_y, simulate

FEATURES = ["ball_x", "ball_y", "ball_vx", "ball_vy", "paddle_y"]
PADDLE_HALF = 0.09      # half the paddle's height (court height = 1)
PADDLE_SPEED = 1.3      # court heights per second
DT = 1 / 100            # one game tick = 10 ms
THINK_EVERY = 4         # a bot decides every 4 ticks (40 ms reaction time)
POINTS_TO_WIN = 5

NICE = {"logistic_regression": "Logistic Regression", "knn": "KNN", "svm": "SVM",
        "decision_tree": "Decision Tree", "random_forest": "Random Forest",
        "gradient_boosting": "Gradient Boosting", "expert": "The Program", "random": "Random Rick"}


# ----------------------------------------------------------------- players
@dataclass
class Bot:
    """A player. `model` is a fitted scikit-learn pipeline, or None for the
    two reference players (the perfect expert rule and a random mover)."""
    name: str
    model: object = None
    noise: float = 0.02
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng())
    last_seen: dict = field(default_factory=dict)
    last_proba: list | None = None

    @property
    def title(self) -> str:
        return NICE.get(self.name, self.name)

    def decide(self, ball, paddle_y: float) -> int:
        """0 = down, 1 = stay, 2 = up. `ball` is (x, y, vx, vy) from this player's point of view."""
        x, y, vx, vy = ball
        if self.name == "random":
            self.last_proba = [1 / 3] * 3
            return int(self.rng.integers(3))
        if self.name == "expert":   # the rule the training data was made from, noise-free
            target = float(landing_y(x, y, vx, vy, 1.0, 1.0)) if vx > 0 else 0.5
            self.last_proba = None
            return 2 if target > paddle_y + 0.05 else 0 if target < paddle_y - 0.05 else 1
        # The model gets noisy "sensor" readings, exactly like in training.
        n = self.noise
        seen = {"ball_x": x + self.rng.normal(0, n), "ball_y": y + self.rng.normal(0, n),
                "ball_vx": vx + self.rng.normal(0, n * 1.5), "ball_vy": vy + self.rng.normal(0, n * 1.5),
                "paddle_y": paddle_y}
        self.last_seen = seen
        row = pd.DataFrame([seen])[FEATURES]
        if not hasattr(self.model, "predict_proba"):      # e.g. the SVM: an answer, no confidence
            self.last_proba = None
            return int(self.model.predict(row)[0])
        # Ask the model ONCE and take its most likely move. That is exactly what
        # predict() would return, but calling both would make the model do all
        # its work twice (a 300-tree forest needs ~40 ms per call, and a player
        # decides 25 times a second in the window).
        proba = self.model.predict_proba(row)[0]
        self.last_proba = proba.tolist()
        return int(self.model.classes_[int(np.argmax(proba))])

    def decide_many(self, balls: np.ndarray, paddles: np.ndarray) -> np.ndarray:
        """The same decision for many games at once: `balls` has one row
        (x, y, vx, vy) per game. A model is asked once for all rows, which
        costs about as much as asking for one row. That is what makes
        training games fast (mlstudy/learning.py plays dozens side by side)."""
        n = len(balls)
        x, y, vx, vy = balls.T
        if self.name == "random":
            return self.rng.integers(3, size=n)
        if self.name == "expert":
            safe_vx = np.where(vx > 0, vx, 1.0)              # avoid dividing by a negative/zero speed
            target = np.where(vx > 0, landing_y(x, y, safe_vx, vy, 1.0, 1.0), 0.5)
            return np.where(target > paddles + 0.05, 2, np.where(target < paddles - 0.05, 0, 1))
        rows = pd.DataFrame(noisy_view(balls, paddles, self.noise, self.rng), columns=FEATURES)
        if not hasattr(self.model, "predict_proba"):
            return self.model.predict(rows).astype(int)
        proba = self.model.predict_proba(rows)
        return self.model.classes_[np.argmax(proba, axis=1)].astype(int)


def noisy_view(balls: np.ndarray, paddles: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
    """What players see: the ball measured with sensor noise (exactly as in
    training and in Bot.decide), their own paddle exactly. One row per game."""
    n = len(balls)
    spread = np.array([noise, noise, noise * 1.5, noise * 1.5])
    return np.column_stack([balls + rng.normal(0, 1, (n, 4)) * spread, paddles])


def _study_params(cfg: dict) -> dict:
    """Settings each model chose for pingpong_strategy in the newest full games run."""
    files = sorted(path_of(cfg, "results_dir").glob("games_2*.csv"))
    if not files:
        return {}
    df = pd.read_csv(files[-1])
    d = df[(df["dataset"] == "pingpong_strategy") & (df["kind"] == "model") & (df["seed"] == 0)]
    return {r.model: json.loads(r.best_params) for r in d.itertuples() if isinstance(r.best_params, str)}


def train_bots(cfg: dict, log=print) -> list[Bot]:
    sim = cfg["domains"]["games"]["simulation"]
    data = simulate(sim)
    X, y = data[FEATURES], data["move"]
    params = _study_params(cfg)
    bots = []
    for spec in get_models(cfg["models"]):
        if not spec.supports("classification"):
            continue
        pipe = spec.pipeline("classification", seed=0)
        if spec.name in params:
            pipe.set_params(**{f"model__{k}": v for k, v in params[spec.name].items()})
        t0 = time.time()
        pipe.fit(X, y)
        src = "its study settings" if spec.name in params else "default settings"
        log(f"  {NICE.get(spec.name, spec.name):<20} trained on {len(X)} moments with {src} ({time.time() - t0:.1f}s)")
        bots.append(Bot(spec.name, pipe, noise=sim["sensor_noise"]))
    return bots


# ----------------------------------------------------------------- the game
class Game:
    """Two paddles: left at x=0, right at x=1. Court is 1 x 1."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.score = [0, 0]
        self.paddles = [0.5, 0.5]
        self.rally = 0
        self.longest_rally = 0
        self.arrival = None
        self.serve(direction=1 if self.rng.random() < 0.5 else -1)

    def serve(self, direction: int) -> None:
        speed = self.rng.uniform(0.7, 0.9)
        angle = self.rng.uniform(-0.6, 0.6)
        self.ball = [0.5, self.rng.uniform(0.3, 0.7), direction * speed * np.cos(angle), speed * np.sin(angle)]
        self.rally = 0

    def view(self, side: int):
        """The ball as player `side` sees it: everyone thinks they are on the right."""
        x, y, vx, vy = self.ball
        return (x, y, vx, vy) if side == 1 else (1 - x, y, -vx, vy)

    @property
    def over(self) -> bool:
        return max(self.score) >= POINTS_TO_WIN

    def step(self, moves: tuple[int, int]) -> str | None:
        """Advance one tick. Returns an event: 'hit0', 'hit1', 'point0', 'point1', 'wall' or None."""
        for i, m in enumerate(moves):
            self.paddles[i] = float(np.clip(self.paddles[i] + (m - 1) * PADDLE_SPEED * DT, PADDLE_HALF, 1 - PADDLE_HALF))
        x, y, vx, vy = self.ball
        x, y = x + vx * DT, y + vy * DT
        event = None
        # (side, height) when the ball reaches a player's edge this tick, hit or
        # miss. This is what a player can learn from afterwards: "the ball
        # really arrived HERE" (see mlstudy/learning.py).
        self.arrival = None
        if y < 0 or y > 1:                      # bounce off top/bottom
            y, vy, event = (-y, -vy, "wall") if y < 0 else (2 - y, -vy, "wall")
        for side, edge in ((0, 0.0), (1, 1.0)):
            crossing = x <= edge if side == 0 else x >= edge
            if crossing and (vx < 0 if side == 0 else vx > 0):
                self.arrival = (side, float(y))
                off = y - self.paddles[side]
                if abs(off) <= PADDLE_HALF + 0.01:
                    # Hit: bounce back, faster, angled by where it touched the paddle.
                    vx = -vx * 1.06
                    vy = vy + off * 6
                    x = 2 * edge - x
                    self.rally += 1
                    self.longest_rally = max(self.longest_rally, self.rally)
                    event = f"hit{side}"
                else:
                    self.score[1 - side] += 1
                    self.serve(direction=1 if side == 0 else -1)
                    return f"point{1 - side}"
        # Keep the ball playable: never too steep, never faster than paddles could ever follow.
        vy = float(np.clip(vy, -1.6, 1.6))
        vx = float(np.sign(vx) * min(abs(vx), 1.6))
        self.ball = [x, y, vx, vy]
        return event


def play_match(a: Bot, b: Bot, seed: int, on_tick=None, max_ticks=60_000) -> dict:
    g = Game(seed)
    moves, ticks = [1, 1], 0
    while not g.over and ticks < max_ticks:
        if ticks % THINK_EVERY == 0:
            moves = [a.decide(g.view(0), g.paddles[0]), b.decide(g.view(1), g.paddles[1])]
        ev = g.step(tuple(moves))
        ticks += 1
        if on_tick:
            on_tick(g, ev, ticks)
    winner = 0 if g.score[0] > g.score[1] else 1
    return {"a": a.name, "b": b.name, "score": tuple(g.score), "winner": (a, b)[winner].name,
            "longest_rally": g.longest_rally, "seconds": ticks * DT}


# ------------------------------------------------------- terminal commentary
# Short lines picked at random so the same match never reads the same twice.
# (RonGPT, the study's own language model, was trained only to write result
# reports, so it cannot commentate a match; these are plain templates.)
LINES = {
    "start": ["{a} and {b} step up to the table.", "Next up: {a} against {b}. Let's see who learned more.",
              "{a} vs {b}. Same training data, very different brains."],
    "point": ["Point to {w}! {s}", "{l} misjudges it. {w} takes the point. {s}",
              "Clean winner from {w}. {s}", "{l} was nowhere near that one. {s}"],
    "rally": ["What a rally, {n} hits and counting!", "{n} shots back and forth. Nobody's blinking.",
              "This rally is at {n}. The crowd is on its feet."],
    "end": ["{w} wins it {s}!", "Game over: {w} takes the match {s}.", "{w} closes it out, {s}. Handshakes all round."],
    "upset": ["Upset! {w} wasn't supposed to win that one.", "Nobody saw that coming. {w} pulls off the upset."],
}


def say(kind: str, **kw) -> str:
    return random.choice(LINES[kind]).format(**kw)


def _ansi_ok() -> None:
    if os.name == "nt":
        os.system("")   # switches on colour/cursor codes in Windows terminals


def draw_court(g: Game, a: Bot, b: Bot, comment: str, w=48, h=13) -> str:
    grid = [[" "] * w for _ in range(h)]
    for side, col in ((0, 0), (1, w - 1)):
        c = int(round((1 - g.paddles[side]) * (h - 1)))
        for dy in (-1, 0, 1):
            if 0 <= c + dy < h:
                grid[c + dy][col] = "\033[96m█\033[0m" if side == 0 else "\033[93m█\033[0m"
    bx = int(np.clip(round(g.ball[0] * (w - 1)), 0, w - 1))
    by = int(np.clip(round((1 - g.ball[1]) * (h - 1)), 0, h - 1))
    grid[by][bx] = "\033[97m●\033[0m"
    for r in range(h):
        if grid[r][w // 2] == " ":
            grid[r][w // 2] = "\033[90m:\033[0m"
    head = f"  \033[96m{a.title}\033[0m  {g.score[0]} - {g.score[1]}  \033[93m{b.title}\033[0m    rally {g.rally}"
    body = "\n".join("  │" + "".join(row) + "│" for row in grid)
    line = "  ┌" + "─" * w + "┐"
    foot = "  └" + "─" * w + "┘"
    return f"{head}\033[K\n{line}\n{body}\n{foot}\n  🎙  {comment}\033[K"


def narrated_match(a: Bot, b: Bot, seed: int, ratings: dict, speed: float = 1.0) -> dict:
    """Play one match on screen with commentary."""
    _ansi_ok()
    comment = say("start", a=a.title, b=b.title)
    print("\n" + comment)
    state = {"comment": comment, "drawn": False}

    def on_tick(g, ev, ticks):
        if ev and ev.startswith("point"):
            w = int(ev[-1])
            state["comment"] = say("point", w=(a, b)[w].title, l=(a, b)[1 - w].title, s=f"{g.score[0]}-{g.score[1]}")
        elif ev and ev.startswith("hit") and g.rally in (6, 10, 15, 25):
            state["comment"] = say("rally", n=g.rally)
        if ticks % 3 == 0 or ev:
            if state["drawn"]:
                sys.stdout.write(f"\033[{13 + 4}A")   # move the cursor back up and redraw in place
            sys.stdout.write(draw_court(g, a, b, state["comment"]) + "\n")
            sys.stdout.flush()
            state["drawn"] = True
            time.sleep(0.02 / speed)

    res = play_match(a, b, seed, on_tick)
    s = f"{max(res['score'])}-{min(res['score'])}"
    print("  " + say("end", w=NICE.get(res["winner"], res["winner"]), s=s))
    loser = res["b"] if res["winner"] == res["a"] else res["a"]
    if ratings[res["winner"]] < ratings[loser] - 60:
        print("  " + say("upset", w=NICE.get(res["winner"], res["winner"])))
    return res


# --------------------------------------------------------------- tournament
def update_elo(ratings: dict, res: dict, k: float = 32) -> None:
    """Elo: beating a stronger player earns more points than beating a weaker one."""
    a, b = res["a"], res["b"]
    expect_a = 1 / (1 + 10 ** ((ratings[b] - ratings[a]) / 400))
    got_a = 1.0 if res["winner"] == a else 0.0
    ratings[a] += k * (got_a - expect_a)
    ratings[b] -= k * (got_a - expect_a)


def tournament(cfg: dict, n_narrated: int = 3, rounds: int = 2, speed: float = 1.0) -> pd.DataFrame:
    print("\n🏓  THE PING PONG ARENA  🏓")
    print("Every model learned ping pong from the same 4,000 game moments. Now they play for real.\n")
    print("Warming up the players...")
    bots = train_bots(cfg) + [Bot("expert"), Bot("random")]
    for b in bots:
        b.rng = np.random.default_rng(abs(hash(b.name)) % 2**32)
    ratings = {b.name: 1000.0 for b in bots}
    wins = {b.name: 0 for b in bots}
    games = [(a, b, r) for r in range(rounds) for a, b in combinations(bots, 2)]
    random.Random(0).shuffle(games)
    print(f"\n{len(bots)} players, {len(games)} matches, first to {POINTS_TO_WIN}. "
          f"The first {n_narrated} are shown live; the rest run in the background.")

    results = []
    for i, (a, b, r) in enumerate(games[:n_narrated]):
        res = narrated_match(a, b, seed=1000 + i, ratings=ratings, speed=speed)
        results.append(res); update_elo(ratings, res); wins[res["winner"]] += 1

    rest = games[n_narrated:]
    if rest:
        print(f"\n⏩  Simulating the other {len(rest)} matches. Headlines as they come in:\n")
        done = []

        def worker():
            for j, (a, b, r) in enumerate(rest):
                done.append(play_match(a, b, seed=5000 + j))

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        spin, shown = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏", 0
        while t.is_alive() or shown < len(done):
            while shown < len(done):
                res = done[shown]; shown += 1
                upset = ratings[res["winner"]] < ratings[res["b"] if res["winner"] == res["a"] else res["a"]] - 60
                update_elo(ratings, res); wins[res["winner"]] += 1; results.append(res)
                w = NICE.get(res["winner"], res["winner"])
                l = NICE.get(res["b"] if res["winner"] == res["a"] else res["a"])
                tag = "  💥 UPSET" if upset else ("  🔥 long rally" if res["longest_rally"] >= 15 else "")
                sc = max(res["score"]), min(res["score"])
                print(f"\r\033[K  {w} beats {l} {sc[0]}-{sc[1]}{tag}")
            leader = max(ratings, key=ratings.get)
            sys.stdout.write(f"\r\033[K  {spin[int(time.time() * 10) % len(spin)]} {shown}/{len(rest)} done · "
                             f"leading: {NICE.get(leader)} ({ratings[leader]:.0f})")
            sys.stdout.flush()
            time.sleep(0.1)
        print("\r\033[K")

    table = pd.DataFrame({"player": [NICE.get(n, n) for n in ratings], "elo": [round(v) for v in ratings.values()],
                          "wins": [wins[n] for n in ratings]}).sort_values("elo", ascending=False)
    print("🏆  FINAL STANDINGS (Elo rating; everyone started at 1000)\n")
    medals = ["🥇", "🥈", "🥉"]
    for i, r in enumerate(table.itertuples()):
        print(f"  {medals[i] if i < 3 else '  '} {r.player:<20} {r.elo:5d}   {r.wins} win{'' if r.wins == 1 else 's'}")
    print("\n  The Expert follows the exact rule the training data came from, and Random Rick moves at random.")
    print("  Every model should land between them. Where it lands shows how well it learned.")
    out = path_of(cfg, "results_dir") / f"arena_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    pd.DataFrame(results).to_csv(out, index=False)
    print(f"  Every match is saved in {out.name}")
    return table
