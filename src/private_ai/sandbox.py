"""Commands the assistant runs are confined, where the machine allows it.

A command run for a coding task used to be able to do whatever the user can.
In the sandbox (see sandbox_exec.py for how) it can:

* change files in the project and in a temporary folder of its own, and
  nowhere else;
* read the system, and the user's home folder apart from the places secrets
  are kept (sensitive.py's list, and this program's own config and data), so
  that tools installed there still work;
* use no network but its own 127.0.0.1, so a test can start a server and talk
  to it, and nothing can be sent or fetched.

What it does not do, so that ordinary work goes on working:

* It does not hide a secrets file that lies inside the project (an .env, say),
  because hiding one would stop commands making files beside it. What a
  command prints is still scanned for secrets (redact.py).
* The project's own files are the command's to change, among them ones that
  run later, such as a Makefile. Two that git itself runs or obeys, .git/hooks
  and .git/config, are put back if a command changes them.

A command that needs more (to install a package, fetch from a remote, reach a
database on this machine) is asked for by the model as one to run outside the
sandbox. That is a different thing to approve and is asked about as such.

Settings, under [sandbox] in the config file:

    enabled = false                 # run commands unconfined, as before
    write = ["~/.cache/go-build"]   # more folders commands may change

Linux only for now. Elsewhere commands run as they did, and the user is told.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import weakref
from pathlib import Path

from private_ai import sandbox_exec, sensitive
from private_ai.providers import config_path

PACKAGES = str(Path(__file__).resolve().parent.parent)  # where `import private_ai` is found
SYSTEM_READ = [
    "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/opt", "/proc", "/sys", "/dev",
    "/snap", "/nix", "/home/linuxbrew", "/var/lib/snapd/snap",
]
DEVICES_WRITE = ["/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom", "/dev/tty", "/dev/shm"]
GUARDED = ("hooks", "config")  # inside .git: what git runs, and what tells it what to run


def settings() -> dict:
    try:
        with config_path().open("rb") as f:
            found = tomllib.load(f).get("sandbox", {})
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


_network: str | None = None  # what the probe found; it is the same for the whole run of the program


def status() -> str:
    """A sentence for an interface on how a coding task's commands run on this machine."""
    box = Sandbox(Path.cwd())
    if box.active:
        return f"Commands run in a sandbox: there a command {box.describe().removeprefix('it ')}."
    return f"Commands are not confined ({box.why_not}): one that is allowed to run can do anything you can."


class Sandbox:
    """The confinement for one coding task's commands."""

    def __init__(self, project: Path, off_limits: tuple[Path, ...] = ()):
        self.project = project
        self.off_limits = off_limits
        self._tmp: str | None = None
        self.network = "none"
        self.why_not = ""
        chosen = settings()
        self.extra_write = [str(Path(p).expanduser().resolve()) for p in chosen.get("write", []) if isinstance(p, str)]
        if chosen.get("enabled") is False:
            self.why_not = "it is turned off in the config file"
        else:
            ok, self.why_not = sandbox_exec.supported()
            if ok:
                self.network = self._probe()
        self.active = not self.why_not

    def _launch(self, *args: str) -> list[str]:
        boot = "import sys; sys.path.insert(0, sys.argv.pop(1)); from private_ai import sandbox_exec; sandbox_exec.main()"
        return [sys.executable, "-I", "-c", boot, PACKAGES, *args]

    def _probe(self) -> str:
        global _network
        if _network is None:
            _network = self._try_network()
        return _network

    def _try_network(self) -> str:
        try:
            done = subprocess.run(self._launch("probe"), capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return "none"
        return "own" if done.stdout.strip() == "own" else "none"

    @property
    def tmp(self) -> str:
        if self._tmp is None or not os.path.isdir(self._tmp):
            self._tmp = tempfile.mkdtemp(prefix="private_ai-sandbox-")
            os.mkdir(os.path.join(self._tmp, "cache"))
            weakref.finalize(self, shutil.rmtree, self._tmp, True)  # with this task, or when the program ends
        return self._tmp

    def describe(self) -> str:
        """One line for the user or the model on what a command can do in it."""
        net = (
            "no network except its own 127.0.0.1" if self.network == "own" else "no network at all, not even 127.0.0.1"
        )
        return f"it can change files only in the project and a temporary folder, cannot read where secrets are kept, and has {net}"

    def command(self, command: str, cwd: Path, env: dict[str, str], folders: list[Path], shell: str) -> tuple[list[str], dict]:
        """What to start in place of the shell, and the environment to start it in."""
        home = str(Path.home())
        hidden = {str(place) for place in sensitive.secret_places()} | {str(p) for p in self.off_limits}
        inside = {
            **env,
            "TMPDIR": self.tmp,
            "XDG_CACHE_HOME": os.path.join(self.tmp, "cache"),  # caches are written all the time, and the real ones are not writable
            "PRIVATE_AI_SANDBOX": self.network,
        }
        for name in ("SSH_AUTH_SOCK", "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"):
            inside.pop(name, None)  # none of them can be reached from in there
        spec = {
            "cwd": str(cwd),
            "shell": shell,
            "env": inside,
            "network": self.network,
            "read": [*SYSTEM_READ, home, str(Path(sys.executable).resolve().parent.parent), *(str(f) for f in folders)],
            "write": [*DEVICES_WRITE, self.tmp, str(self.project), *self.extra_write],
            # The project was chosen for this work: a secrets place is hidden only outside it.
            "hidden": sorted(h for h in hidden if not (h + "/").startswith(str(self.project) + "/")),
        }
        return self._launch(json.dumps(spec), command), {"PATH": "/usr/bin:/bin"}

    # ---- what git runs ----

    def _guarded(self) -> dict[str, bytes | None]:
        """The contents of the files in .git that run code or say what to run."""
        git = self.project / ".git"
        found: dict[str, bytes | None] = {}
        if not git.is_dir():
            return found
        paths = [git / "config"]
        hooks = git / "hooks"
        if hooks.is_dir():
            paths += [p for p in hooks.iterdir() if not p.name.endswith(".sample")]
        for path in paths:
            try:
                found[str(path)] = path.read_bytes() if path.is_file() and not path.is_symlink() else None
            except OSError:
                found[str(path)] = None
        return found

    def guard(self):
        """Call before a command; call what it returns afterwards, for the list of files put back."""
        before = self._guarded()

        def restore() -> list[str]:
            after, undone = self._guarded(), []
            for path in sorted(set(before) | set(after)):
                was, now = before.get(path), after.get(path)
                if was == now and (path in before) == (path in after):
                    continue
                try:
                    if was is None:
                        target = Path(path)
                        shutil.rmtree(target) if target.is_dir() and not target.is_symlink() else target.unlink(missing_ok=True)
                    else:
                        Path(path).write_bytes(was)
                    undone.append(path)
                except OSError:
                    undone.append(f"{path} (could not be put back)")
            return undone

        return restore
