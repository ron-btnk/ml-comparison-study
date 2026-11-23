"""Every script in demos/ must run ON ITS OWN, started as a plain file from
another folder, the way a person would start it.

Run only these tests:   python -m pytest tests/test_demos.py -v
Each test starts a fresh Python, so it catches import problems that tests
importing the code directly would miss. They are slowish (the ping pong
players and the patient models train for a few seconds each).
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DEMOS = ROOT / "demos"


def run(script, *args, timeout=300):
    """Start `python demos/<script> args` from a different folder; return its output."""
    out = subprocess.run([sys.executable, str(script), *args], cwd=ROOT.parent, capture_output=True,
                         text=True, encoding="utf-8", timeout=timeout)
    assert out.returncode == 0, f"{script} failed:\n{out.stdout}\n{out.stderr}"
    assert "Traceback" not in out.stderr, out.stderr
    return out.stdout


def has_display() -> bool:
    try:
        import tkinter
        tkinter.Tk().destroy()
        return True
    except Exception:
        return False


def test_patient_heart():
    text = run(DEMOS / "patient.py", "--patient", "1")
    assert "PATIENT #1 of 303" in text
    assert "Random forest" in text and "What the hospital file says" in text


def test_patient_one_model_other_dataset():
    text = run(DEMOS / "patient.py", "--dataset", "diabetes", "--patient", "0", "--model", "knn")
    assert "K-nearest neighbours" in text and "diabetes" in text


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_ask_rongpt_one_question():
    text = run(DEMOS / "ask_rongpt.py", "how does knn work")
    assert "neighbours" in text and "source: method-knn" in text


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_ask_rongpt_chat_and_unknown():
    out = subprocess.run([sys.executable, str(DEMOS / "ask_rongpt.py")], input="what is the capital of France\n\n",
                         capture_output=True, text=True, encoding="utf-8", timeout=60, cwd=ROOT.parent)
    assert out.returncode == 0, out.stderr
    assert "I don't have that in my records" in out.stdout


@pytest.mark.skipif(not (ROOT / "models" / "llm_placeholder.pt").exists(), reason="transformer not trained yet")
def test_rongpt_writes_reports():
    text = run(DEMOS / "rongpt_write.py", "--seed", "3", "--n", "2")
    assert text.count("Report ") == 2 and "passed the fact-check" in text


def test_pingpong_terminal_match_finishes():
    text = run(DEMOS / "play_pingpong.py", "--terminal", "expert", "random", "--speed", "50")
    assert "Longest rally" in text and "5-" in text      # someone reached 5 points (the commentary wording varies)


@pytest.mark.skipif(not has_display(), reason="no screen to open a window on")
def test_pingpong_window_really_plays():
    """Two players in the window for 6 s: the game must advance at (close to)
    real time, 100 steps per second. The old loop managed about 20."""
    text = run(DEMOS / "play_pingpong.py", "--watch", "expert", "knn", "--seconds", "6")
    steps = int(text.split("(")[-1].split()[0])
    assert steps > 300, text


@pytest.mark.skipif(not has_display(), reason="no screen to open a window on")
def test_play_py_runs_as_a_file():
    """`python mlstudy/play.py` must open the window, not crash on imports."""
    p = subprocess.Popen([sys.executable, str(ROOT / "mlstudy" / "play.py")], cwd=ROOT.parent,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        _, err = p.communicate(timeout=30)          # still running after 30 s = window is open
        pytest.fail(f"play.py exited early:\n{err}")
    except subprocess.TimeoutExpired:
        p.kill()
        _, err = p.communicate()
    assert "Traceback" not in err, err


def test_practicals_engine_matches_python():
    """The browser copies of the models give Python's answers (needs Node.js and
    `python run.py practicals` to have been run; skipped otherwise)."""
    import shutil
    import subprocess
    from pathlib import Path

    import pytest
    root = Path(__file__).resolve().parent.parent
    if not shutil.which("node") or not list((root / "docs" / "data").glob("practical_*.js")):
        pytest.skip("needs node and python run.py practicals")
    r = subprocess.run(["node", str(root / "tests" / "test_practicals.js")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
