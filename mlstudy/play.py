"""Play ping pong against the models, or watch two of them play, in a window.

    python run.py play                 (or, on its own:  python mlstudy/play.py)
    python demos/play_pingpong.py      the same, plus options to watch two models play

Controls
    Up / Down (or W / S)   move your paddle (left side)
    Space                  pause / resume
    N                      while paused: advance one step, to see each decision
    + / -                  faster / slower
    R                      restart the match
    Esc                    back to the menu

A panel on each side shows what that AI is thinking (both, when two AIs
play): the (noisy) numbers it sees, how sure it is about down / stay / up,
and where the ball will really land, so you can watch it get things right or
wrong. For pictures of the inside of each model (KNN neighbours, tree paths,
forest votes) open docs/practicals.html in a browser.

Learning players
    After   python run.py learn   the menu also lists the LEARNING version of
    each model (mlstudy/learning.py): models that started from nothing and
    improve by playing. When you play a learning model, the match is recorded.
    At the end (or when you press R or Esc) it learns from what happened in
    that match and becomes the next generation, so it gets to know your
    shots. "Learning progress" in the menu shows every model's curve.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import replace
import tkinter as tk
from pathlib import Path

import numpy as np

if __name__ == "__main__" and not __package__:
    # Started as a file (python mlstudy/play.py) rather than through run.py:
    # make the project folder importable so "mlstudy" can be found.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlstudy.arena import DT, NICE, POINTS_TO_WIN, PADDLE_HALF, THINK_EVERY, Bot, Game, train_bots
from mlstudy.pingpong import landing_y
from mlstudy import learning

W, H, PANEL = 720, 460, 300
TOTAL = PANEL + W + PANEL      # left head | court | right head
BG, FG, DIM = "#0d1117", "#e6edf3", "#30363d"
LEFT_C, RIGHT_C, BALL_C = "#39c5ff", "#ffb02e", "#ffffff"


class PingPongApp:
    def __init__(self, cfg: dict):
        self.root = tk.Tk()
        self.root.title("Ping Pong vs the Models")
        self.root.configure(bg=BG)
        self.canvas = tk.Canvas(self.root, width=TOTAL, height=H, bg=BG, highlightthickness=0)
        self.canvas.pack()
        self.loading("Training the players... (a few seconds)")
        self.root.update()
        self.cfg = cfg
        self.bots = {b.name: b for b in train_bots(cfg, log=lambda *_: None) + [Bot("expert"), Bot("random")]}   # "expert" = The Program, a hand-written rule
        # The learning versions (empty until `python run.py learn` has run once).
        # Their key is "learn:<model>", so both versions of a model can play each other.
        self.learners = learning.load_learners(cfg)
        self.noise = cfg["domains"]["games"]["simulation"]["sensor_noise"]
        for name, l in self.learners.items():
            self.bots["learn:" + name] = l.bot(self.noise)
        self.busy = None             # a learner that is retraining right now (in the background)
        self.keys: set[str] = set()
        self.root.bind("<KeyPress>", lambda e: self.key(e, True))
        self.root.bind("<KeyRelease>", lambda e: self.keys.discard(e.keysym.lower()))
        self.game = None
        self.menu()

    # ------------------------------------------------------------ screens
    def loading(self, text):
        self.canvas.delete("all")
        self.canvas.create_text(TOTAL / 2, H / 2, text=text, fill=FG, font=("Segoe UI", 16))

    def stop_loop(self):
        if getattr(self, "loop_job", None):
            self.root.after_cancel(self.loop_job)
            self.loop_job = None

    def menu(self):
        self.stop_loop()
        self.learn_from_match()
        self.game, self.screen = None, "menu"
        c = self.canvas
        c.delete("all")
        c.create_text(TOTAL / 2, 50, text="🏓 PING PONG vs THE MODELS", fill=FG, font=("Segoe UI", 24, "bold"))
        c.create_text(TOTAL / 2, 90, text="Left player  vs  right player. Pick both, then press Start.",
                      fill="#8b949e", font=("Segoe UI", 11))
        fixed = ["you"] + [n for n in self.bots if not n.startswith("learn:")]
        learners = [n for n in self.bots if n.startswith("learn:")]
        self.left = tk.StringVar(value="you")
        default = "learn:random_forest" if "learn:random_forest" in self.bots else "random_forest"
        self.right = tk.StringVar(value=default if default in self.bots else fixed[1])
        for col, var, x, colour in (("LEFT", self.left, TOTAL / 4, LEFT_C), ("RIGHT", self.right, 3 * TOTAL / 4, RIGHT_C)):
            c.create_text(x, 122, text=col, fill=colour, font=("Segoe UI", 13, "bold"))
            for sub, names, dx in (("taught by the expert (study)", fixed, -130), ("learning from their games", learners, 130)):
                c.create_text(x + dx, 146, text=sub, fill="#8b949e", font=("Segoe UI", 9))
                if not names:
                    c.create_text(x + dx, 180, text="none yet:\npython run.py learn", fill="#6e7681",
                                  font=("Segoe UI", 9), justify="center")
                for i, n in enumerate(names):
                    if col == "RIGHT" and n == "you":
                        continue  # you always play on the left
                    rb = tk.Radiobutton(self.root, text=self.title(n), variable=var, value=n, bg=BG, fg=FG,
                                        selectcolor=DIM, activebackground=BG, activeforeground=colour,
                                        font=("Segoe UI", 10), anchor="w", width=27)
                    c.create_window(x + dx, 172 + i * 27, window=rb)
        btn = tk.Button(self.root, text="Start", command=self.start, font=("Segoe UI", 13, "bold"),
                        bg=LEFT_C, fg=BG, width=12, relief="flat")
        c.create_window(TOTAL / 2 - 90, H - 34, window=btn)
        prog = tk.Button(self.root, text="Learning progress", command=self.progress, font=("Segoe UI", 11),
                         bg=DIM, fg=FG, width=16, relief="flat")
        c.create_window(TOTAL / 2 + 90, H - 34, window=prog)
        if self.busy:
            c.create_text(TOTAL / 2, H - 70, text=self.busy, fill="#ffd33d", font=("Segoe UI", 10))

    def title(self, key: str) -> str:
        """Display name of a player key ("you", "knn", "learn:knn", ...)."""
        if key == "you":
            return "You (keyboard)"
        if key.startswith("learn:"):
            return self.learners[key[6:]].title
        return NICE.get(key, key)

    def start(self):
        self.stop_loop()   # R during a match: stop the old loop, or two would run and the game would speed up
        self.learn_from_match()
        self.players = [self.left.get(), self.right.get()]
        self.screen = "game"
        # One copy of the bot per side, so KNN vs KNN keeps two separate heads.
        self.side_bots = [None if p == "you" else replace(self.bots[p]) for p in self.players]
        self.game, self.ticks, self.moves = Game(), 0, [1, 1]
        # Write down every moment, for the learning players to learn from afterwards.
        self.recorder = learning.Recorder(1, self.noise, np.random.default_rng())
        self.paused, self.speed, self.trail, self.flash = False, 1.0, [], []
        self.owed, self.last_frame = 0.0, time.perf_counter()   # game time not yet played (see loop)
        self.message, self.message_t = "First to %d. Good luck!" % POINTS_TO_WIN, 120
        # Take keyboard focus away from the Start button. Otherwise Space (pause)
        # would "press" the focused button and restart the match.
        self.canvas.focus_set()
        self.loop()

    # ------------------------------------------------------------ input
    def key(self, e, down):
        k = e.keysym.lower()
        self.keys.add(k)
        if self.game is None:
            if k == "escape":
                self.menu()          # from the progress screen back to the menu
            return
        if k == "space":
            self.paused = not self.paused
        elif k == "n" and self.paused:
            self.tick()
            self.draw()
        elif k in ("plus", "equal", "kp_add"):
            self.speed = min(self.speed * 1.5, 4)
        elif k in ("minus", "kp_subtract"):
            self.speed = max(self.speed / 1.5, 0.15)
        elif k == "r":
            self.start()
        elif k == "escape":
            self.menu()

    # ------------------------------------------------------------ game
    def decide(self, side):
        who = self.players[side]
        if who == "you":
            up = {"up", "w"} & self.keys
            down = {"down", "s"} & self.keys
            return 2 if up and not down else 0 if down and not up else 1
        return self.side_bots[side].decide(self.game.view(side), self.game.paddles[side])

    def tick(self):
        g = self.game
        if self.ticks % THINK_EVERY == 0 or "you" in self.players:
            self.moves = [self.decide(0) if (self.ticks % THINK_EVERY == 0 or self.players[0] == "you") else self.moves[0],
                          self.decide(1) if self.ticks % THINK_EVERY == 0 else self.moves[1]]
        if self.ticks % THINK_EVERY == 0:
            for side in (0, 1):
                self.recorder.note(side, np.array([g.view(side)]), np.array([g.paddles[side]]))
        ev = g.step(tuple(self.moves))
        self.recorder.after_step(0, g, ev)
        self.ticks += 1
        self.trail = (self.trail + [tuple(g.ball[:2])])[-18:]
        if ev and ev.startswith("hit"):
            self.flash.append([g.ball[0], g.ball[1], 0, LEFT_C if ev == "hit0" else RIGHT_C])
        if ev and ev.startswith("point"):
            w = int(ev[-1])
            name = "You" if self.players[w] == "you" else self.title(self.players[w])
            self.message, self.message_t = f"Point to {name}!", 90
            self.flash.append([0.0 if w == 1 else 1.0, 0.5, 0, "#ff5c5c"])
            self.trail = []

    def loop(self):
        if self.game is None:
            return
        # Follow the real clock. One game step is DT = 10 ms of game time, but
        # drawing a frame takes longer than that, so each frame runs as many
        # steps as real time has passed (times the speed setting). Without this
        # the game ran in slow motion. The 0.1 s cap means that after a hiccup
        # (or when a slow model cannot keep up) the game slows down instead of
        # jumping ahead.
        now = time.perf_counter()
        if not self.paused and not self.game.over:
            self.owed += min(now - self.last_frame, 0.1) * self.speed
            while self.owed >= DT and not self.game.over:
                self.tick()
                self.owed -= DT
        self.last_frame = now
        if self.game.over:
            self.learn_from_match()
        self.draw()
        self.loop_job = self.root.after(15, self.loop)     # about 60 frames per second

    # ------------------------------------------------------------ drawing
    def xy(self, x, y):
        return PANEL + x * (W - 40) + 20, (1 - y) * (H - 40) + 20

    def draw(self):
        c, g = self.canvas, self.game
        c.delete("all")
        c.create_rectangle(PANEL + 20, 20, PANEL + W - 20, H - 20, outline=DIM, width=2)
        for yy in range(20, H - 20, 18):
            c.create_line(PANEL + W / 2, yy, PANEL + W / 2, yy + 9, fill=DIM, width=2)
        # where the ball will really land on the right edge (dotted guide)
        x, y, vx, vy = g.ball
        if vx > 0:
            land = float(landing_y(x, y, vx, vy, 1.0, 1.0))
            c.create_line(*self.xy(x, y), *self.xy(1, land), fill="#3b4048", dash=(3, 5))
        for i, (tx, ty) in enumerate(self.trail):          # fading trail
            r = 2 + i * 0.35
            px, py = self.xy(tx, ty)
            shade = int(40 + 180 * i / max(len(self.trail), 1))
            c.create_oval(px - r, py - r, px + r, py + r, fill=f"#{shade:02x}{shade:02x}{shade:02x}", outline="")
        for f in self.flash:                                 # expanding rings on hits and points
            px, py = self.xy(f[0], f[1])
            r = 6 + f[2] * 3
            c.create_oval(px - r, py - r, px + r, py + r, outline=f[3], width=max(1, 4 - f[2] // 5))
            f[2] += 1
        self.flash = [f for f in self.flash if f[2] < 18]
        for side, colour in ((0, LEFT_C), (1, RIGHT_C)):
            px, _ = self.xy(side, 0)
            _, top = self.xy(0, g.paddles[side] + PADDLE_HALF)
            _, bot = self.xy(0, g.paddles[side] - PADDLE_HALF)
            c.create_rectangle(px - 5, top, px + 5, bot, fill=colour, outline="")
        bx, by = self.xy(x, y)
        c.create_oval(bx - 7, by - 7, bx + 7, by + 7, fill=BALL_C, outline="")
        names = ["You" if p == "you" else self.title(p) for p in self.players]
        c.create_text(PANEL + W / 4, 40, text=f"{names[0]}  {g.score[0]}", fill=LEFT_C, font=("Segoe UI", 18, "bold"))
        c.create_text(PANEL + 3 * W / 4, 40, text=f"{g.score[1]}  {names[1]}", fill=RIGHT_C, font=("Segoe UI", 18, "bold"))
        if self.message_t > 0:
            c.create_text(PANEL + W / 2, H / 2 - 60, text=self.message, fill=FG, font=("Segoe UI", 20, "bold"))
            self.message_t -= 1
        if g.over:
            w = names[0] if g.score[0] > g.score[1] else names[1]
            c.create_text(PANEL + W / 2, H / 2, text=f"{w} win{'' if w == 'You' else 's'}!", fill=FG, font=("Segoe UI", 30, "bold"))
            c.create_text(PANEL + W / 2, H / 2 + 40, text="R = rematch   Esc = menu", fill="#8b949e", font=("Segoe UI", 12))
        if self.paused:
            c.create_text(PANEL + W / 2, H - 40, text="PAUSED · N = one step · Space = resume", fill="#ffd33d", font=("Segoe UI", 12, "bold"))
        c.create_text(PANEL + W / 2, H - 8, text=f"speed x{self.speed:.2f}   rally {g.rally}", fill="#6e7681", font=("Segoe UI", 9))
        for side in (0, 1):   # one head per AI player: both are shown when two AIs play
            self.draw_panel(side)

    def draw_panel(self, side):
        """What player `side` is thinking. Left head on the left, right head on the right."""
        c = self.canvas
        x0 = 10 if side == 0 else PANEL + W + 10
        who = self.players[side]
        colour = LEFT_C if side == 0 else RIGHT_C
        if who == "you":
            c.create_text(x0, 24, anchor="w", text="You: your eyes and your keys", fill=colour, font=("Segoe UI", 13, "bold"))
            return
        c.create_text(x0, 24, anchor="w", text=f"Inside {self.title(who).split(' (')[0]}'s head", fill=colour,
                      font=("Segoe UI", 13, "bold"))
        bot = self.side_bots[side]
        if bot is None:
            return
        if who.startswith("learn:"):
            l = self.learners[who[6:]]
            c.create_text(x0, H - 30, anchor="w", fill="#a371f7", font=("Segoe UI", 9),
                          text=f"Learning version, generation {l.generation}\n{len(l.experience):,} moments from "
                               f"{l.games:,} games ({l.games_vs_you} vs you). Learns from this match.")
        y = 56
        if bot.last_seen:
            c.create_text(x0, y, anchor="w", text="What it sees (with sensor noise):", fill="#8b949e", font=("Segoe UI", 10))
            for k, v in bot.last_seen.items():
                y += 20
                c.create_text(x0 + 10, y, anchor="w", text=f"{k:<10} {v:+.3f}", fill=FG, font=("Consolas", 10))
        elif bot.name == "expert":
            c.create_text(x0, y, anchor="w", text="Follows the exact rule, no noise.", fill="#8b949e", font=("Segoe UI", 10))
        y += 34
        c.create_text(x0, y, anchor="w", text="How sure it is:", fill="#8b949e", font=("Segoe UI", 10))
        proba = bot.last_proba
        choice = self.moves[side]
        for i, label in enumerate(["down", "stay", "up"]):
            y += 26
            p = proba[i] if proba else (1.0 if i == choice else 0.0)
            col = colour if i == choice else DIM
            c.create_text(x0 + 10, y, anchor="w", text=label, fill=FG, font=("Segoe UI", 10))
            c.create_rectangle(x0 + 60, y - 8, x0 + 60 + 170 * p, y + 8, fill=col, outline="")
            c.create_text(x0 + 240, y, anchor="w", text=f"{p:.0%}", fill=FG, font=("Segoe UI", 9))
        if proba is None and bot.model is not None:
            y += 22
            c.create_text(x0, y, anchor="w", text="(this model gives a choice, not a confidence)", fill="#6e7681", font=("Segoe UI", 8))
        g = self.game
        bx, by, vx, vy = g.view(side)
        y += 36
        if vx > 0:
            land = float(landing_y(bx, by, vx, vy, 1.0, 1.0))
            want = 2 if land > g.paddles[side] + 0.05 else 0 if land < g.paddles[side] - 0.05 else 1
            ok = want == choice
            c.create_text(x0, y, anchor="w", text=f"Ball will land at height {land:.2f}", fill=FG, font=("Segoe UI", 10))
            c.create_text(x0, y + 22, anchor="w", text=("✓ moving the right way" if ok else "✗ the expert would do something else"),
                          fill="#3fb950" if ok else "#f85149", font=("Segoe UI", 10, "bold"))
        else:
            c.create_text(x0, y, anchor="w", text="Ball is going away: drift to the middle", fill=FG, font=("Segoe UI", 10))

    # ------------------------------------------------------------ learning
    def learn_from_match(self):
        """Hand the recorded moments to every learning player in this match.
        Retraining takes a few seconds, so it runs in the background; the
        window keeps working and the new generation is used from the next match."""
        rec, self.recorder = getattr(self, "recorder", None), None
        if rec is None or self.game is None:
            return
        moments = rec.frame()
        keys = {p for p in self.players if p.startswith("learn:")}
        if len(moments) < 40 or not keys:          # nothing worth learning from (a match stopped at once)
            return
        if self.busy:                              # still learning from the previous match: skip this one
            self.message, self.message_t = "Still learning from the last match; this one is not added.", 150
            return
        names = [k[6:] for k in keys]
        self.busy = f"{', '.join(NICE[n] for n in names)} learning from {len(moments):,} moments of your match..."
        self.message, self.message_t = f"Learning from this match: +{len(moments):,} moments", 200

        finished = threading.Event()

        def work():                                # runs in the background thread: no window calls here
            for n in names:
                learning.learn_from_match(self.cfg, self.learners[n], moments)
            finished.set()

        def check():                               # runs in the window's own thread, 5 times a second
            if finished.is_set():
                done()
            else:
                self.root.after(200, check)

        def done():
            for n in names:
                self.bots["learn:" + n] = self.learners[n].bot(self.noise)
            gens = ", ".join(f"{NICE[n]} is now generation {self.learners[n].generation}" for n in names)
            self.busy = None
            self.message, self.message_t = gens, 240
            if self.screen == "menu":              # redraw the menu with the new generation numbers
                self.menu()

        threading.Thread(target=work, daemon=True).start()
        self.root.after(200, check)

    def progress(self):
        """Learning curves: return rate per generation, one line per model."""
        self.stop_loop()
        self.game, self.screen = None, "progress"
        c = self.canvas
        c.delete("all")
        c.create_text(TOTAL / 2, 34, text="Learning from their own games", fill=FG, font=("Segoe UI", 20, "bold"))
        c.create_text(TOTAL / 2, 62, fill="#8b949e", font=("Segoe UI", 10),
                      text="Share of balls returned in the fixed test against The Program, after each generation.  Esc = back")
        h = learning.history(self.cfg)
        h = h[h["return_rate"].notna()]
        refs_path = learning.learning_dir(self.cfg) / "references.json"
        if h.empty or not refs_path.exists():
            c.create_text(TOTAL / 2, H / 2, text="No learning yet. Run:   python run.py learn", fill=FG, font=("Segoe UI", 14))
            return
        import json
        refs = json.loads(refs_path.read_text())
        x0, x1, y0, y1 = 90, TOTAL - 300, H - 50, 90          # plot area (y0 = bottom)
        gmax = max(int(h["generation"].max()), 1)
        X = lambda g: x0 + (x1 - x0) * g / gmax
        Y = lambda r: y0 - (y0 - y1) * r
        for r in (0, 0.25, 0.5, 0.75, 1.0):
            c.create_line(x0, Y(r), x1, Y(r), fill="#21262d")
            c.create_text(x0 - 8, Y(r), text=f"{r:.0%}", anchor="e", fill="#8b949e", font=("Segoe UI", 9))
        for g in range(0, gmax + 1, max(1, gmax // 10)):
            c.create_text(X(g), y0 + 14, text=str(g), fill="#8b949e", font=("Segoe UI", 9))
        c.create_text((x0 + x1) / 2, y0 + 32, text="generation", fill="#8b949e", font=("Segoe UI", 9))
        for value, label, dash in ((refs["expert"], "The Program", ()), (refs["random"], "Random Rick", (2, 4))):
            c.create_line(x0, Y(value), x1, Y(value), fill="#6e7681", dash=dash)
            c.create_text(x1 + 6, Y(value), text=label, anchor="w", fill="#8b949e", font=("Segoe UI", 9))
        palette = ["#39c5ff", "#ffb02e", "#3fb950", "#f778ba", "#a371f7", "#ff7b72"]
        ly = 100
        for colour, (name, d) in zip(palette, h.groupby("model", sort=False)):
            pts = [(X(g), Y(r)) for g, r in zip(d["generation"], d["return_rate"])]
            if len(pts) > 1:
                c.create_line(*[v for p in pts for v in p], fill=colour, width=2)
            for px, py in pts:
                c.create_oval(px - 3, py - 3, px + 3, py + 3, fill=colour, outline="")
            study = refs["study"].get(name)
            c.create_text(x1 + 90, ly, anchor="w", fill=colour, font=("Segoe UI", 10, "bold"),
                          text=f"{NICE[name]}  {d['return_rate'].iloc[-1]:.0%}")
            if study is not None:
                c.create_text(x1 + 90, ly + 15, anchor="w", fill="#8b949e", font=("Segoe UI", 8),
                              text=f"expert-taught (study): {study:.0%}")
            ly += 40

    def run(self):
        self.root.mainloop()


def play(cfg: dict) -> None:
    PingPongApp(cfg).run()


if __name__ == "__main__":
    from mlstudy.config import load_config
    print("Opening the ping pong window (training the players takes a few seconds)...")
    play(load_config())
