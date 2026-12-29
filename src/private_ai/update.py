"""Noticing that private_ai's own code has changed under a running server.

Python reads the code once, when a program starts, so after a `git pull` a
server that stays up goes on as the old version. Here it compares the files on
disk with what they were when it started:

* The background server of `private-ai app` starts itself again as the new
  version, once the files have stopped changing, the new version has been seen
  to start, and nothing is running that would be lost. The page can say not to
  wait (its "Stop it and restart now" button).
* `private-ai web` belongs to a terminal, so there the page only says that it
  should be started again.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import threading
import time
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
CHECK_SECONDS = 5  # files that are the same at two checks in a row are taken to be all there
RETRY_SECONDS = 60  # a new version that did not start may have been let down by something else, such as the config file


def stamp() -> str:
    """Changes when the code or the page does. Contents count, not dates, so
    going back to the version that is running is no change."""
    digest = hashlib.sha256()
    for path in sorted([*PACKAGE.glob("*.py"), *(PACKAGE / "web_static").iterdir()]):
        try:
            digest.update(f"{path.name}\0".encode() + hashlib.sha256(path.read_bytes()).digest())
        except OSError:
            continue  # being replaced just now; the next look differs and settles it
    return digest.hexdigest()[:16]


def problem_starting() -> str:
    """Why the code on disk would not start, or "". Asking for the status loads
    the code and the config file as starting the server does, and changes nothing."""
    try:
        tried = subprocess.run(
            [sys.executable, "-m", "private_ai", "app", "--status"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return str(e)
    return "" if tried.returncode == 0 else (tried.stderr or tried.stdout).strip() or "it stopped at once"


class Watch:
    """Watches for one server (web.Server). status is for the page:

    "" (nothing new), "waiting" (a new version, held up by what is running),
    "failed" (a new version that does not start) or "manual" (a new version,
    and starting it is up to the user)."""

    def __init__(self, server, restarts: bool = False, log=print):
        self.server, self.restarts, self.log = server, restarts, log
        self.loaded = server.code
        self.status = ""
        self.restart = False  # whether the server was stopped in order to be started again
        self.now = threading.Event()  # the user will not wait for what is running

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        last = self.loaded
        good = bad = ""
        retry_at = 0.0
        while True:
            self.now.wait(CHECK_SECONDS)
            found = stamp()
            if found == self.loaded or found != last:
                last = found
                self.status = ""
                self.now.clear()
                continue
            if not self.restarts:
                self.status = "manual"
                continue
            if found != good:
                if found == bad and time.monotonic() < retry_at:
                    continue
                problem = problem_starting()
                if problem:
                    if found != bad:
                        self.log(f"the code has changed, but the new version does not start: {problem}")
                    bad, retry_at, self.status = found, time.monotonic() + RETRY_SECONDS, "failed"
                    continue
                good = found
            if not self.server.close_to_work(self.now.is_set()):
                self.status = "waiting"
                continue
            self.log("the code has changed; starting again as the new version")
            self.restart = True
            self.server.shutdown()
            return
