"""Shared start-up code for the scripts in demos/.

Every demo can be started on its own, from any folder:

    python demos/ask_rongpt.py
    python demos/patient.py

Two things would normally stop that from working, and this file fixes both.

1. "No module named 'mlstudy'"
   Python only finds packages in the folder you started it from (and a few
   system folders). A script in demos/ is one level down from the project, so
   we add the project folder to Python's search list, `sys.path`, by hand.

2. "DLL load failed ... Eine Anwendungssteuerungsrichtlinie hat diese Datei blockiert"
   ("an application control policy has blocked this file").
   Windows (Smart App Control / Defender) sometimes blocks a compiled file of
   scikit-learn or PyTorch the first time it is loaded, while it scans it.
   It is not a bug in this project. `friendly_errors` turns the long
   traceback into a short explanation of what to do.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # the project folder (one above demos/)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))                  # now `import mlstudy` works from anywhere

# Windows terminals default to an old code page that cannot print emoji or "✓".
# Switch Python's output to UTF-8 so the demos can print them.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


BLOCKED_HELP = """
  Windows blocked a compiled file of a Python library (message: "{msg}").

  This is Windows security (Smart App Control or antivirus) checking the file,
  not a bug in the project. What to do, in order:
    1. Simply run the same command again. The block is often gone after the scan.
    2. Make sure the project's environment is active:   .\\.venv\\Scripts\\Activate.ps1
    3. Reinstall the library:   pip install --force-reinstall --no-deps scikit-learn
    4. Windows Security -> App & browser control -> Smart App Control: if it is "On",
       it can keep blocking such files; "Evaluation" or "Off" stops that.
"""


@contextmanager
def friendly_errors():
    """Run the demo; turn the two common set-up problems into plain advice."""
    try:
        yield
    except ImportError as e:
        msg = str(e)
        if "DLL load failed" in msg or "blockiert" in msg or "blocked" in msg:
            print(BLOCKED_HELP.format(msg=msg.strip()), file=sys.stderr)
        elif "No module named" in msg:
            print(f"\n  {msg}\n  The project's environment is probably not active. Run:\n"
                  "    .\\.venv\\Scripts\\Activate.ps1\n    pip install -r requirements.txt\n", file=sys.stderr)
        else:
            raise
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n  Stopped.")
        sys.exit(0)
    except Exception as e:  # the project's own errors already say what to do
        if type(e).__name__ == "StudyError":
            print(f"\n  {e}\n", file=sys.stderr)
            sys.exit(1)
        raise


def config(quick: bool = False) -> dict:
    """The experiment's settings from config.yaml."""
    from mlstudy.config import load_config
    return load_config(quick=quick)
