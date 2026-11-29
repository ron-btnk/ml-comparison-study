"""Ping pong with the trained models, on its own.

    python demos/play_pingpong.py                          window: menu, then you play against a model
    python demos/play_pingpong.py --watch random random_forest
                                                           window: the match starts at once, two players, no menu
    python demos/play_pingpong.py --me random_forest       window: you (keys Up/Down or W/S) against a model, no menu
    python demos/play_pingpong.py --terminal knn svm       no window: one match drawn in the terminal with commentary
    python demos/play_pingpong.py --players                list the player names

    --seconds 10   closes the window by itself after 10 seconds and prints the score
                   (used by the tests to check that a match really plays)

Players: the six classification models (logistic_regression, knn, svm,
decision_tree, random_forest, gradient_boosting) plus two reference players:
"expert" is The Program, hand-written code that computes exactly where the ball
lands (no machine learning, never wrong), and "random" moves at random. Every model learned ping pong from the same simulated moments, so
how well it plays shows how well it learned. Training takes about 10 seconds.

Learning players ("learn:random_forest", ...) exist after   python run.py learn.
They learn from every match they play here:
    python demos/play_pingpong.py --me learn:random_forest
"""

from __future__ import annotations

import argparse
import sys

from _common import config, friendly_errors

MODELS = ["logistic_regression", "knn", "svm", "decision_tree", "random_forest", "gradient_boosting"]
# "learn:knn" = the version of KNN that learns from its own games (after: python run.py learn)
PLAYERS = MODELS + ["expert", "random"] + ["learn:" + m for m in MODELS]


def window(cfg: dict, left: str | None, right: str | None, seconds: float | None) -> int:
    """Open the game window. With players given, skip the menu and start the match."""
    from mlstudy.play import PingPongApp
    app = PingPongApp(cfg)
    missing = [p for p in (left, right) if p and p != "you" and p not in app.bots]
    if missing:
        app.root.destroy()
        print(f"  Not available yet: {', '.join(missing)}. Learning players appear after:  python run.py learn")
        return 1
    if right:
        app.left.set(left)
        app.right.set(right)
        app.start()                                   # the ball is in play immediately
    if seconds:
        def finish():
            g = app.game
            if g is not None:
                names = [app.title(p) for p in app.players]
                print(f"  After {seconds:g} s: {names[0]} {g.score[0]} - {g.score[1]} {names[1]}"
                      f"  ({app.ticks} game steps played{', match over' if g.over else ''})")
            app.root.destroy()
        app.root.after(int(seconds * 1000), finish)
    app.run()
    return 0


def terminal(cfg: dict, left: str, right: str, speed: float) -> int:
    """One commented match drawn in the terminal (the same as in   python run.py arena)."""
    import numpy as np
    from mlstudy.arena import Bot, narrated_match, train_bots
    print("Training the players (about 10 seconds)...")
    bots = {b.name: b for b in train_bots(cfg, log=lambda *_: None) + [Bot("expert"), Bot("random")]}
    a, b = bots[left], bots[right]
    a.rng, b.rng = np.random.default_rng(1), np.random.default_rng(2)
    res = narrated_match(a, b, seed=0, ratings={left: 1000, right: 1000}, speed=speed)
    print(f"\n  Longest rally: {res['longest_rally']} hits.\n")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Ping pong against (or between) the trained models.")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--watch", nargs=2, metavar=("LEFT", "RIGHT"), choices=PLAYERS, help="two models play in the window")
    g.add_argument("--me", metavar="OPPONENT", choices=PLAYERS, help="you play against this model at once")
    g.add_argument("--terminal", nargs=2, metavar=("LEFT", "RIGHT"), choices=PLAYERS, help="one match in the terminal")
    g.add_argument("--players", action="store_true", help="list the player names")
    p.add_argument("--seconds", type=float, help="close the window after this many seconds")
    p.add_argument("--speed", type=float, default=1.0, help="terminal match: animation speed (2 = twice as fast)")
    a = p.parse_args(argv)

    if a.players:
        print("  " + "\n  ".join(PLAYERS))
        return 0
    cfg = config()
    if a.terminal:
        return terminal(cfg, *a.terminal, a.speed)
    print("Opening the ping pong window (training the players takes about 10 seconds)...")
    if a.watch:
        return window(cfg, *a.watch, a.seconds)
    if a.me:
        return window(cfg, "you", a.me, a.seconds)
    return window(cfg, None, None, a.seconds)


if __name__ == "__main__":
    with friendly_errors():
        sys.exit(main())
