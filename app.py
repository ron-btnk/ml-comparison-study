"""The study as an app: double-click Start.bat (or run  python app.py).

It does two things:
  1. Serves the website in docs/ on this computer only (http://127.0.0.1:8000),
     so every page works, including the live run, which needs a real web server.
  2. Lets the Control panel page (docs/control.html) start the same steps you
     would otherwise type as  python run.py ...  Each button maps to a fixed
     command from the ACTIONS list below. The page can't run anything else.

One job runs at a time. Its output is streamed to the page, and Stop ends it.
Close this window to shut everything down.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
PY = sys.executable
RUN = [PY, "-u", "run.py"]
DOMAINS = ["medical", "daytoday", "games", "markets_long", "markets_short"]

# Every button on the Control panel, as (label, list of commands run one after another).
ACTIONS: dict[str, tuple[str, list[list[str]]]] = {}
for d in DOMAINS:
    ACTIONS[f"run:{d}"] = (f"Run {d}", [RUN + [d]])
    ACTIONS[f"quick:{d}"] = (f"Quick test of {d}", [RUN + [d, "--quick"]])
ACTIONS.update({
    "run:all": ("Run the whole study", [RUN + ["all"]]),
    "finish": ("Update the results pages", [RUN + ["finish"]]),
    "practicals": ("Refresh the practicals", [RUN + ["practicals"]]),
    "live": ("Prepare the live run", [RUN + ["live"]]),
    "everything": ("Update every page", [RUN + ["finish"], RUN + ["practicals"], RUN + ["live"]]),
    "chat": ("Train RonGPT", [RUN + ["knowledge"], RUN + ["chat"]]),
    "chat:resume": ("Continue training RonGPT", [RUN + ["chat", "--resume"]]),
    "chat:quick": ("Quick RonGPT check", [RUN + ["knowledge"], RUN + ["chat", "--quick"]]),
    "learn:1": ("Ping pong learning, 1 generation", [RUN + ["learn"]]),
    "learn:5": ("Ping pong learning, 5 generations", [RUN + ["learn", "--generations", "5"]]),
    "learn:status": ("Ping pong learning progress", [RUN + ["learn", "--status"]]),
    "score": ("Scores out of 100", [RUN + ["score"]]),
    "tests": ("Check that everything works", [[PY, "-m", "pytest", "-q"]]),
    "install:torch": ("Install PyTorch (needed for RonGPT)",
                      [[PY, "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"]]),
})


class Job:
    """The one command sequence that is running (or last ran)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.key = self.label = None
        self.lines: list[str] = []
        self.running = False
        self.ok: bool | None = None
        self.proc: subprocess.Popen | None = None
        self.stopped = False
        self.started = None

    def start(self, key: str) -> str | None:
        with self.lock:
            if self.running:
                return f"'{self.label}' is still running. Wait for it or press Stop."
            self.key, (self.label, commands) = key, ACTIONS[key]
            self.lines, self.running, self.ok, self.stopped = [], True, None, False
            self.started = time.time()
        threading.Thread(target=self._run, args=(commands,), daemon=True).start()
        return None

    def _run(self, commands):
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
        ok = True
        for cmd in commands:
            if self.stopped:
                break
            shown = " ".join(["python"] + cmd[1:]).replace(" -u ", " ")
            self.lines.append(f"$ {shown}")
            try:
                self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except OSError as e:
                self.lines.append(f"Could not start: {e}")
                ok = False
                break
            buf = b""
            while chunk := self.proc.stdout.read1(4096):
                buf += chunk
                # Progress bars redraw a line with \r: keep only the latest version of that line.
                *done, buf = buf.replace(b"\r\n", b"\n").split(b"\n")
                for raw in done:
                    self.lines.append(raw.decode("utf-8", "replace").split("\r")[-1])
            if buf:
                self.lines.append(buf.decode("utf-8", "replace").split("\r")[-1])
            if self.proc.wait() != 0:
                ok = False
                break
        with self.lock:
            self.running, self.proc = False, None
            self.ok = ok and not self.stopped
            self.lines.append("Stopped." if self.stopped else "Finished." if ok else "Ended with a problem (see above).")

    def stop(self):
        self.stopped = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()      # only the process this app started

    def view(self, since: int) -> dict:
        return {"key": self.key, "label": self.label, "running": self.running, "ok": self.ok,
                "started": self.started, "lines": self.lines[since:], "total": len(self.lines)}


JOB = Job()


def newest(pattern: str) -> str | None:
    files = sorted((ROOT / "results").glob(pattern))
    return files[-1].name if files else None


def when(path: Path) -> str | None:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%d %b %Y, %H:%M") if path.exists() else None


def status() -> dict:
    """What has been done so far, so the page can say what to do next."""
    data = DOCS / "data"
    return {
        "domains": {d: {"full": newest(f"{d}_2*.csv"), "quick": newest(f"{d}_quick_2*.csv")} for d in DOMAINS},
        "pages": {
            "results": when(data / "study-data.js"),
            "practicals": when(data / "practical_pingpong.js"),
            "live": when(data / "live_study.js"),
            "knowledge": when(data / "knowledge.js"),
            "rongpt": when(data / "rongpt_chat.js"),
        },
        "learning": (ROOT / "models" / "learning").exists(),
        "torch": importlib.util.find_spec("torch") is not None,
        "node": shutil.which("node") is not None,
        "actions": {k: v[0] for k, v in ACTIONS.items()},
    }


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):          # keep the window quiet
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")   # always show the newest data after a run
        super().end_headers()

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/status":
            return self._json(status())
        if self.path.startswith("/api/job"):
            since = int(self.path.partition("since=")[2] or 0)
            return self._json(JOB.view(since))
        return super().do_GET()

    def do_POST(self):
        # Only this app's own page may press the buttons: browsers will not let another
        # website send this custom header to us without asking first, and we never say yes.
        if self.headers.get("X-Study") != "1":
            return self._json({"error": "not allowed"}, 403)
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/run":
            key = body.get("action")
            if key not in ACTIONS:
                return self._json({"error": "unknown action"}, 400)
            err = JOB.start(key)
            return self._json({"error": err} if err else {"ok": True}, 409 if err else 200)
        if self.path == "/api/stop":
            JOB.stop()
            return self._json({"ok": True})
        if self.path == "/api/play":
            # The ping pong window is its own program, so it can run next to a job.
            subprocess.Popen([PY, "run.py", "play"], cwd=ROOT)
            return self._json({"ok": True})
        return self._json({"error": "not found"}, 404)


def main():
    handler = partial(Handler, directory=str(DOCS))
    for port in range(8000, 8020):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), handler)
            break
        except OSError:
            continue
    else:
        sys.exit("No free port between 8000 and 8019.")
    url = f"http://127.0.0.1:{port}/control.html"
    print("ML Comparison Study is running.")
    print(f"  Open {url} (it should open by itself).")
    print("  Keep this window open while you use it. Close it to stop.")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        JOB.stop()


if __name__ == "__main__":
    main()
