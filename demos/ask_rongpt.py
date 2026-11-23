"""Ask RonGPT questions about the experiment, in the terminal.

    python demos/ask_rongpt.py                                  chat: type questions, empty line to stop
    python demos/ask_rongpt.py "which model won on diabetes?"   one question, one answer

How it answers
    RonGPT does not make anything up. It looks the answer up in a knowledge
    base of "cards" (docs/data/knowledge.js) that Python builds from the
    computed results with   python run.py knowledge.
    The search itself is written in JavaScript (docs/rongpt.js), because the
    Ask RonGPT web page runs it in the browser. This script runs that very same
    file with Node, so the terminal and the web page always give the same
    answer. Needs Node.js (https://nodejs.org), which the tests also use.

The other RonGPT, the small transformer that WRITES reports, is a separate
demo:   python demos/rongpt_write.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys

from _common import ROOT, friendly_errors

KNOWLEDGE = ROOT / "docs" / "data" / "knowledge.js"
ENGINE = ROOT / "docs" / "rongpt.js"

# A tiny Node program: load the knowledge base and the engine, then answer one
# question per input line with one JSON line.
NODE_PROGRAM = r"""
const K = require(process.argv[1]);
const { createEngine } = require(process.argv[2]);
const engine = createEngine(K);
const rl = require("readline").createInterface({ input: process.stdin });
rl.on("line", (q) => {
  const r = engine.ask(q);
  console.log(JSON.stringify({ known: r.known, answer: r.answer,
                               cards: r.cards.map((c) => c.id), related: r.related.map((c) => c.title || c.id) }));
});
"""


class RonGPT:
    """Keeps one Node process running, so each answer takes milliseconds."""

    def __init__(self):
        node = shutil.which("node")
        if node is None:
            sys.exit("  Node.js is not installed. Get it from https://nodejs.org and open a new terminal.")
        if not KNOWLEDGE.exists():
            sys.exit("  No knowledge base yet. Build it first:   python run.py knowledge")
        self.proc = subprocess.Popen([node, "-e", NODE_PROGRAM, str(KNOWLEDGE), str(ENGINE)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")

    def ask(self, question: str) -> dict:
        self.proc.stdin.write(question.replace("\n", " ") + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            sys.exit("  The answering engine stopped unexpectedly.")
        return json.loads(line)

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=5)


def show(r: dict) -> None:
    print("\n  RonGPT: " + r["answer"])
    if r["cards"]:
        print(f"          (source: {', '.join(r['cards'])})")
    if r["related"]:
        print("          related: " + " · ".join(r["related"][:3]))
    print()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Ask RonGPT about the experiment.")
    p.add_argument("question", nargs="*", help="a question; leave out to chat")
    a = p.parse_args(argv)
    bot = RonGPT()
    try:
        if a.question:
            show(bot.ask(" ".join(a.question)))
            return 0
        print("\n  Ask RonGPT about the experiment (empty line or Ctrl+C to stop). Try:")
        print("    which method was best overall?   ·   how does a random forest work?   ·   who are you?\n")
        show(bot.ask("who are you"))
        while True:
            q = input("  You: ").strip()
            if not q:
                return 0
            show(bot.ask(q))
    except EOFError:
        return 0
    finally:
        bot.close()


if __name__ == "__main__":
    with friendly_errors():
        sys.exit(main())
