"""The web interface as a desktop application: `private-ai app`.

`private-ai web` serves the page until Ctrl-C in a terminal. This module is
for a dock or taskbar icon instead:

* `private-ai app` opens the page in a window. If no server of ours is
  running it first starts one in the background, detached from the terminal
  or icon that started it; if one is running, the window opens on that one.
* The server stays up after the window is closed, so reminders, replies and
  research carry on. With --quit-when-closed it stops itself once no page has
  asked for anything for a while and nothing is running.
* When the code changes (a `git pull`), the server starts itself again as the
  new version once nothing is running (see update.py). Opening the window on a
  server that is still an older version does the same first.
* `private-ai app --restart` stops it and starts it again with the same
  options, whatever is running. --stop and --status do what they say.
* `private-ai app --install` puts an icon in the applications menu (Linux) or
  an application in ~/Applications (macOS); with --login the server also
  starts when you log in.

What the background server is, is recorded in `app.json` in the data folder:
its port, its secret and its options. The secret is kept from one start to
the next, so a page left open keeps working after a restart. It never goes on
a command line: a window is opened with a ticket that works once (see web.py).
"""

from __future__ import annotations

import json
import os
import plistlib
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
import zlib
from datetime import datetime
from pathlib import Path

from private_ai.providers import Provider
from private_ai.store import Store, _write_private, data_dir
from private_ai.update import Watch, stamp
from private_ai.web import COOKIE, App, make_server

DEFAULT_PORT = 8767
QUIET_SECONDS = 150  # a browser lets a hidden tab ask only about once a minute, so less than this would be too eager
START_SECONDS = 15
NAME = "Private AI"
SLUG = "private-ai"
LOGIN_LABEL = "private_ai.app"

# Browsers that can show a page as a window of its own, with no tabs or address bar.
MAC_APP_BROWSERS = ("Google Chrome", "Brave Browser", "Chromium", "Microsoft Edge")
LINUX_APP_BROWSERS = (
    "google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "brave-browser", "brave",
    "microsoft-edge",
)
FLATPAK_APP_BROWSERS = ("com.google.Chrome", "org.chromium.Chromium", "com.brave.Browser")
FLATPAK_BINS = (Path("/var/lib/flatpak/exports/bin"), Path.home() / ".local/share/flatpak/exports/bin")


class AppError(Exception):
    pass


# ---- the record of the background server ----


def state_path() -> Path:
    return data_dir() / "app.json"


def log_path() -> Path:
    return data_dir() / "app.log"


def read_state() -> dict | None:
    try:
        state = json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(state, dict) and isinstance(state.get("port"), int) and isinstance(state.get("token"), str):
        state.setdefault("options", {})
        return state
    return None


def _call(state: dict, path: str, method: str = "GET", timeout: float = 3):
    request = urllib.request.Request(
        f"http://127.0.0.1:{state['port']}{path}",
        data=b"{}" if method == "POST" else None,
        method=method,
        headers={"Cookie": f"{COOKIE}={state['token']}", "Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def alive(state: dict | None) -> dict | None:
    """What the recorded server is doing, or None if it is not there. Anything
    else on that port does not know the secret, so it does not count."""
    if not state:
        return None
    try:
        activity = _call(state, "/api/activity")
    except (OSError, ValueError):
        return None
    return activity if isinstance(activity, dict) and "running" in activity else None


def option_args(options: dict) -> list[str]:
    port = options.get("port")
    args = ["--port", str(DEFAULT_PORT if port is None else port)]
    if options.get("quit_when_closed"):
        args.append("--quit-when-closed")
    if options.get("trust"):
        args += ["--trust", options["trust"]]
    return args


# ---- the server ----


def _log(message: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}", flush=True)


def serve(providers: dict[str, Provider], default_provider: str, trust: str, options: dict) -> int:
    """Run the server here until it is told to stop."""
    store = Store()
    app = App(providers, default_provider, store, 0, trust)
    port = options.get("port")
    token = (read_state() or {}).get("token")
    try:
        server = make_server(app, DEFAULT_PORT if port is None else port, token)
    except OSError as e:
        _log(f"error: cannot listen on port {port or DEFAULT_PORT} ({e.strerror}); is it already running?")
        return 2
    state = {"port": server.server_port, "token": server.token, "pid": os.getpid(), "options": options}
    _write_private(state_path(), json.dumps(state))
    _log(f"started on port {server.server_port}")
    watch = server.watch = Watch(server, restarts=True, log=_log)
    watch.start()

    if threading.current_thread() is threading.main_thread():

        def interrupt(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)  # logging out, or shutting down

    if options.get("quit_when_closed"):

        def quit_when_quiet():
            while True:
                time.sleep(min(5, QUIET_SECONDS / 3))
                if app.activity()["running"]:
                    server.last_seen = time.monotonic()
                elif time.monotonic() - server.last_seen > QUIET_SECONDS:
                    _log("no window open and nothing running")
                    server.shutdown()
                    return

        threading.Thread(target=quit_when_quiet, daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        replies, jobs = app.shutdown()
        server.server_close()
        _log(f"stopped ({replies} unfinished replies lost, {jobs} research jobs stopped)")
    if watch.restart:
        _become({**options, "port": state["port"]})
    return 0


def _become(options: dict) -> None:
    """Turn this process into a server running the code now on disk. It stays
    the same process, so whatever started it, such as the login, still has it."""
    sys.stdout.flush()
    os.execv(sys.executable, _launcher(["--serve", *option_args(options)]))


def start(options: dict) -> dict:
    """Start the server in the background and wait until it answers."""
    data_dir().mkdir(parents=True, exist_ok=True, mode=0o700)
    env = dict(os.environ)
    if env.get("PYTHONPATH"):  # it starts in another folder, so "src" would no longer lead anywhere
        env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(part) for part in env["PYTHONPATH"].split(os.pathsep))
    fd = os.open(log_path(), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "ab") as log:
        child = subprocess.Popen(
            [sys.executable, "-m", "private_ai", "app", "--serve", *option_args(options)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,  # it outlives the terminal or icon that started it
            cwd=str(Path.home()),
            env=env,
        )
    deadline = time.monotonic() + START_SECONDS
    while time.monotonic() < deadline:
        # Two clicks at once start two; the second cannot have the port, and both find the first.
        state = read_state()
        if alive(state) is not None:
            return state
        if child.poll() is not None:
            deadline = min(deadline, time.monotonic() + 2)
        time.sleep(0.1)
    raise AppError(f"the server did not start. Its log is {log_path()}")


def stop(state: dict | None, wait: float = 10) -> dict | None:
    """Stop the running server. Returns what it was doing, or None if it was not running."""
    activity = alive(state)
    if activity is None:
        return None
    try:
        _call(state, "/api/quit", "POST")
    except (OSError, ValueError):
        pass
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if alive(state) is None:
            return activity
        time.sleep(0.1)
    raise AppError(f"the server did not stop. It is process {state.get('pid')}")


def describe(activity: dict) -> str:
    replies = sum(1 for item in activity["running"] if item["kind"] == "conversation")
    jobs = len(activity["running"]) - replies
    parts = []
    if replies:
        parts.append("1 reply" if replies == 1 else f"{replies} replies")
    if jobs:
        parts.append("1 research job" if jobs == 1 else f"{jobs} research jobs")
    return " and ".join(parts)


# ---- the window ----


def app_browser() -> list[str] | None:
    """The command for a browser that can show a page as a window of its own."""
    if sys.platform == "darwin":
        for folder in (Path("/Applications"), Path.home() / "Applications"):
            for name in MAC_APP_BROWSERS:
                program = folder / f"{name}.app" / "Contents" / "MacOS" / name
                if program.exists():
                    return [str(program)]
        return None
    for name in LINUX_APP_BROWSERS:
        program = shutil.which(name)
        if program:
            return [program]
    for folder in FLATPAK_BINS:
        for name in FLATPAK_APP_BROWSERS:
            if (folder / name).exists():
                return [str(folder / name)]
    return None


def open_window(url: str, style: str = "auto") -> str:
    """Show the page. Returns "app" for a window of its own, "tab" for a tab in the usual browser."""
    browser = app_browser() if style != "tab" else None
    if browser:
        subprocess.Popen(
            [*browser, f"--app={url}"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return "app"
    if style == "app":
        raise AppError("no browser that can show an app window was found (Chrome, Brave, Chromium or Edge)")
    if not webbrowser.open(url):
        raise AppError(f"could not open a browser. Open this within a minute: {url}")
    return "tab"


# ---- the icon ----


def _png(size: int, pixel) -> bytes:
    """A PNG from pixel(x, y) -> (r, g, b, a), each 0..255, with x and y in 0..1."""
    rows = bytearray()
    for y in range(size):
        rows.append(0)
        for x in range(size):
            rows += bytes(pixel((x + 0.5) / size, (y + 0.5) / size))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b"")


def _box(x: float, y: float, cx: float, cy: float, half_w: float, half_h: float, radius: float) -> bool:
    """Whether (x, y) is inside a rectangle with rounded corners."""
    dx, dy = abs(x - cx) - (half_w - radius), abs(y - cy) - (half_h - radius)
    if dx <= 0 or dy <= 0:
        return max(dx, dy) <= radius
    return dx * dx + dy * dy <= radius * radius


def _icon_colour(x: float, y: float) -> tuple[int, int, int] | None:
    """The icon: a speech bubble with a keyhole in it, on a blue tile."""
    if not _box(x, y, 0.5, 0.5, 0.41, 0.41, 0.19):
        return None
    shade = 1.12 - 0.3 * y  # a little lighter at the top
    blue = tuple(min(255, int(c * shade)) for c in (0x2B, 0x5F, 0xB3))
    tail = 0.62 <= y <= 0.78 and 0.33 + (y - 0.62) * 0.1 <= x <= 0.52 - (y - 0.62) * 1.0
    if not (_box(x, y, 0.5, 0.46, 0.27, 0.2, 0.1) or tail):
        return blue
    hole = (x - 0.5) ** 2 + (y - 0.42) ** 2 <= 0.058**2
    shaft = 0.43 <= y <= 0.57 and abs(x - 0.5) <= 0.022 + (y - 0.43) * 0.17
    return blue if hole or shaft else (0xFB, 0xFB, 0xFA)


def icon_png(size: int = 256, samples: int = 3) -> bytes:
    steps = [(i + 0.5) / samples - 0.5 for i in range(samples)]

    def pixel(x: float, y: float) -> tuple[int, int, int, int]:
        hits = [c for dx in steps for dy in steps if (c := _icon_colour(x + dx / size, y + dy / size))]
        if not hits:
            return (0, 0, 0, 0)
        r, g, b = (sum(c[i] for c in hits) // len(hits) for i in range(3))
        return (r, g, b, 255 * len(hits) // (samples * samples))

    return _png(size, pixel)


def icon_icns(png: bytes) -> bytes:
    """A macOS icon file holding one 256-pixel picture."""
    entry = b"ic08" + struct.pack(">I", len(png) + 8) + png
    return b"icns" + struct.pack(">I", len(entry) + 8) + entry


# ---- installing ----


def _launcher(extra: list[str]) -> list[str]:
    return [sys.executable, "-m", "private_ai", "app", *extra]


def _launch_env() -> dict[str, str]:
    """What an icon must set for Python to find private_ai. An icon starts with
    none of a terminal's settings, so when private_ai is run from its source
    folder and not installed, the icon has to say where that folder is."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    found = subprocess.run([sys.executable, "-c", "import private_ai"], env=env, cwd="/", capture_output=True)
    return {} if found.returncode == 0 else {"PYTHONPATH": str(Path(__file__).resolve().parent.parent)}


def _desktop_exec(command: list[str]) -> str:
    def quote(arg: str) -> str:
        for char in ("\\", '"', "`", "$"):
            arg = arg.replace(char, "\\" + char)
        return '"' + arg.replace("%", "%%") + '"'

    return " ".join(quote(arg) for arg in command)


def _with_env(env: dict[str, str], command: list[str]) -> list[str]:
    return ["env", *(f"{k}={v}" for k, v in env.items()), *command] if env else command


def _linux_paths() -> dict[str, Path]:
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return {
        "entry": data / "applications" / f"{SLUG}.desktop",
        "icon": data / "icons" / "hicolor" / "256x256" / "apps" / f"{SLUG}.png",
        "login": config / "autostart" / f"{SLUG}.desktop",
    }


def _mac_paths() -> dict[str, Path]:
    return {
        "entry": Path.home() / "Applications" / f"{NAME}.app",
        "login": Path.home() / "Library" / "LaunchAgents" / f"{LOGIN_LABEL}.plist",
    }


def install(options: dict, window: str, login: bool) -> list[str]:
    """Put the icon in place. Returns lines to tell the user."""
    env = _launch_env()
    click = option_args(options) + (["--window", window] if window != "auto" else [])
    at_login = ["--serve", *option_args({**options, "quit_when_closed": False})]
    if sys.platform == "darwin":
        paths = _mac_paths()
        bundle = paths["entry"]
        (bundle / "Contents" / "MacOS").mkdir(parents=True, exist_ok=True)
        (bundle / "Contents" / "Resources").mkdir(exist_ok=True)
        info = {
            "CFBundleName": NAME,
            "CFBundleDisplayName": NAME,
            "CFBundleIdentifier": LOGIN_LABEL,
            "CFBundleExecutable": SLUG,
            "CFBundleIconFile": SLUG,
            "CFBundlePackageType": "APPL",
            "CFBundleVersion": "1",
            "CFBundleShortVersionString": "1",
            "LSUIElement": True,  # it only opens a browser window; no Dock icon of its own that never stops bouncing
        }
        if os.uname().machine == "arm64":
            # The executable is a shell script, which has no architecture of its own, so on
            # Apple Silicon macOS would run it under Rosetta and warn that it is an Intel app.
            info["LSArchitecturePriority"] = ["arm64"]
            info["LSRequiresNativeExecution"] = True
        (bundle / "Contents" / "Info.plist").write_bytes(plistlib.dumps(info))
        (bundle / "Contents" / "Resources" / f"{SLUG}.icns").write_bytes(icon_icns(icon_png()))
        script = bundle / "Contents" / "MacOS" / SLUG
        script.write_text(f"#!/bin/sh\nexec {shlex.join(_with_env(env, _launcher(click)))}\n", encoding="utf-8")
        script.chmod(0o755)
        told = [f"Installed {bundle}", "Drag it from the Applications folder in your home folder to the Dock."]
        if login:
            agent = {
                "Label": LOGIN_LABEL,
                "ProgramArguments": _launcher(at_login),
                "EnvironmentVariables": env,
                "RunAtLoad": True,
                "StandardOutPath": str(log_path()),
                "StandardErrorPath": str(log_path()),
            }
            paths["login"].parent.mkdir(parents=True, exist_ok=True)
            paths["login"].write_bytes(plistlib.dumps(agent))
            told.append(f"It will start when you log in ({paths['login']}).")
        return told

    paths = _linux_paths()
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    paths["icon"].write_bytes(icon_png())
    paths["entry"].write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={NAME}\n"
        "Comment=Personal AI assistant with local privacy enforced\n"
        f"Exec={_desktop_exec(_with_env(env, _launcher(click)))}\n"
        f"Icon={paths['icon']}\n"
        "Terminal=false\n"
        "Categories=Utility;\n"
        # An app window made by Chrome and its relatives is named after the address it shows.
        # This is what lets the dock show it under this icon and not the browser's.
        + ("StartupWMClass=127.0.0.1\n" if window != "tab" and app_browser() else "")
        + "Actions=restart;stop;\n\n"
        "[Desktop Action restart]\n"
        "Name=Restart\n"
        f"Exec={_desktop_exec(_with_env(env, _launcher(['--restart'])))}\n\n"
        "[Desktop Action stop]\n"
        "Name=Stop\n"
        f"Exec={_desktop_exec(_with_env(env, _launcher(['--stop'])))}\n",
        encoding="utf-8",
    )
    told = [f"Installed {paths['entry']}", f"Find {NAME} in your applications and pin it to the dock."]
    if login:
        paths["login"].write_text(
            "[Desktop Entry]\n"
            "Type=Application\n"
            f"Name={NAME}\n"
            f"Exec={_desktop_exec(_with_env(env, _launcher(at_login)))}\n"
            "Terminal=false\n",
            encoding="utf-8",
        )
        told.append(f"It will start when you log in ({paths['login']}).")
    return told


def uninstall() -> list[str]:
    paths = _mac_paths() if sys.platform == "darwin" else _linux_paths()
    told = []
    for path in paths.values():
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
        else:
            continue
        told.append(f"Removed {path}")
    return told or ["Nothing was installed."]


# ---- the command ----


def run(args, providers: dict[str, Provider], default_provider: str, trust: str) -> int:
    options = {"port": args.port, "quit_when_closed": args.quit_when_closed, "trust": args.trust}
    try:
        if args.serve:
            return serve(providers, default_provider, trust, options)
        if args.uninstall:
            print("\n".join(uninstall()))
            return 0
        if args.install:
            if args.login and args.quit_when_closed:
                raise AppError("--login keeps it running, so it cannot be used with --quit-when-closed")
            print("\n".join(install(options, args.window, args.login)))
            return 0

        state = read_state()
        activity = alive(state)
        if args.status:
            if activity is None:
                print("not running")
                return 1
            print(f"running on port {state['port']}, process {state.get('pid')}; busy with {describe(activity) or 'nothing'}")
            return 0
        if args.stop or args.restart:
            was = stop(state)
            if was is not None and describe(was):
                print(f"Stopped {describe(was)} that had not finished. What research gathered is saved.")
            if args.stop:
                print("Stopped." if was is not None else "It was not running.")
                return 0
            if state:  # the same options as before, unless given again
                options = {**state["options"], **{k: v for k, v in options.items() if v not in (None, False)}}
            state = start(options)
            print(f"Restarted on port {state['port']}. A page left open carries on.")
            return 0

        if activity is not None and activity.get("code") != stamp() and not activity["running"]:
            stop(state)  # it is an older version than this, and nothing is lost by replacing it
            options = {**state["options"], **{k: v for k, v in options.items() if v not in (None, False)}}
            activity = None
        if activity is None:
            state = start(options)
        ticket = _call(state, "/api/ticket", "POST")["ticket"]
        open_window(f"http://127.0.0.1:{state['port']}/?ticket={ticket}", args.window)
        return 0
    except (AppError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
