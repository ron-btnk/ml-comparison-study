"""Download a file into data/ once, then reuse the local copy."""

from __future__ import annotations

import shutil
import urllib.error
import urllib.request
from pathlib import Path

from ..errors import StudyError


def fetch(url: str, dest: Path) -> Path:
    """Return `dest`, downloading it from `url` first if it is not there yet."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")  # so a broken download never looks complete
    print(f"    downloading {dest.name} ...")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as out:
            shutil.copyfileobj(response, out)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        raise StudyError(
            f"Could not download {url}\n  ({exc})",
            f"Check your internet connection and try again. If the address has moved, download the file "
            f"by hand, save it as {dest}, or update its 'url' in config.yaml.",
        ) from exc
    tmp.replace(dest)
    return dest
