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
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace
import tkinter as tk
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Started as a file (python mlstudy/play.py) rather than through run.py:
    # make the project folder importable so "mlstudy" can be found.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlstudy.arena import DT, NICE, POINTS_TO_WIN, PADDLE_HALF, THINK_EVERY, Bot, Game, train_bots
from mlstudy.pingpong import landing_y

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
        self.bots = {b.name: b for b in train_bots(cfg, log=lambda *_: None) + [Bot("expert"), Bot("random")]}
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
        self.game = None
        c = self.canvas
        c.delete("all")
        c.create_text(TOTAL / 2, 50, text="🏓 PING PONG vs THE MODELS", fill=FG, font=("Segoe UI", 24, "bold"))
        c.create_text(TOTAL / 2, 90, text="Left player  vs  right player. Pick both, then press Start.",
                      fill="#8b949e", font=("Segoe UI", 11))
        names = ["you"] + list(self.bots)
        self.left = tk.StringVar(value="you")
        self.right = tk.StringVar(value="random_forest" if "random_forest" in self.bots else names[1])
        for col, var, x, colour in (("LEFT", self.left, TOTAL / 2 - 210, LEFT_C), ("RIGHT", self.right, TOTAL / 2 + 210, RIGHT_C)):
            c.create_text(x, 130, text=col, fill=colour, font=("Segoe UI", 13, "bold"))
            for i, n in enumerate(names):
                rb = tk.Radiobutton(self.root, text="You (keyboard)" if n == "you" else NICE.get(n, n), variable=var,
                                    value=n, bg=BG, fg=FG, selectcolor=DIM, activebackground=BG,
                                    activeforeground=colour, font=("Segoe UI", 11), anchor="w", width=20)
                if col == "RIGHT" and n == "you":
                    continue  # you always play on the left
                c.create_window(x, 160 + i * 30, window=rb)
        btn = tk.Button(self.root, text="Start", command=self.start, font=("Segoe UI", 13, "bold"),
                        bg=LEFT_C, fg=BG, width=12, relief="flat")
        c.create_window(TOTAL / 2, H - 40, window=btn)

    def start(self):
        self.stop_loop()   # R during a match: stop the old loop, or two would run and the game would speed up
        self.players = [self.left.get(), self.right.get()]
        # One copy of the bot per side, so KNN vs KNN keeps two separate heads.
        self.side_bots = [None if p == "you" else replace(self.bots[p]) for p in self.players]
        self.game, self.ticks, self.moves = Game(), 0, [1, 1]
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
        ev = g.step(tuple(self.moves))
        self.ticks += 1
        self.trail = (self.trail + [tuple(g.ball[:2])])[-18:]
        if ev and ev.startswith("hit"):
            self.flash.append([g.ball[0], g.ball[1], 0, LEFT_C if ev == "hit0" else RIGHT_C])
        if ev and ev.startswith("point"):
            w = int(ev[-1])
            name = "You" if self.players[w] == "you" else NICE.get(self.players[w])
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
        names = ["You" if p == "you" else NICE.get(p) for p in self.players]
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
        c.create_text(x0, 24, anchor="w", text=f"Inside {NICE.get(who, who)}'s head", fill=colour, font=("Segoe UI", 13, "bold"))
        bot = self.side_bots[side]
        if bot is None:
            return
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

    def run(self):
        self.root.mainloop()


def play(cfg: dict) -> None:
    PingPongApp(cfg).run()


if __name__ == "__main__":
    from mlstudy.config import load_config
    print("Opening the ping pong window (training the players takes a few seconds)...")
    play(load_config())
