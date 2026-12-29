"""`private-ai app`: the background server, its record, the window's ticket and the installed icon."""

import json
import os
import plistlib
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import private_ai
from private_ai import desktop
from private_ai.providers import Provider
from private_ai.web import COOKIE


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def get(url, cookie=None):
    request = urllib.request.Request(url, headers={"Cookie": cookie} if cookie else {})
    try:
        with urllib.request.build_opener(NoRedirect, urllib.request.ProxyHandler({})).open(request, timeout=10) as r:
            return r.status, r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.headers


class DesktopTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        source = str(Path(private_ai.__file__).parent.parent)
        env = {
            "PRIVATE_AI_DATA": str(self.dir / "data"),
            "PRIVATE_AI_CONFIG": str(self.dir / "none.toml"),
            "XDG_DATA_HOME": str(self.dir / "share"),
            "XDG_CONFIG_HOME": str(self.dir / "config"),
            "HOME": str(self.dir / "home"),
            "PYTHONPATH": os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")])),
        }
        (self.dir / "home").mkdir()
        patch = mock.patch.dict(os.environ, env)
        patch.start()
        self.addCleanup(patch.stop)
        self.providers = {"fake": Provider(name="fake", base_url="http://127.0.0.1:9/v1", model="m")}

    def serve(self, **options):
        """The server in a thread here, on any free port."""
        options = {"port": 0, **options}
        thread = threading.Thread(target=desktop.serve, args=(self.providers, "fake", "ask", options), daemon=True)
        thread.start()
        self.addCleanup(lambda: desktop.stop(desktop.read_state()))
        deadline = time.monotonic() + 10
        while desktop.alive(desktop.read_state()) is None:
            self.assertLess(time.monotonic(), deadline, "the server did not start")
            time.sleep(0.02)
        return thread, desktop.read_state()

    def test_serve_records_itself_and_stops_when_told(self):
        thread, state = self.serve()
        self.assertEqual(state["pid"], os.getpid())
        self.assertEqual(desktop.state_path().stat().st_mode & 0o777, 0o600)
        self.assertEqual(desktop.alive(state)["running"], [])
        self.assertIsNone(desktop.alive({**state, "token": "wrong"}))
        self.assertEqual(desktop.stop(state)["running"], [])
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertIsNone(desktop.stop(state))  # not running: nothing to stop

    def test_the_secret_is_kept_across_restarts(self):
        thread, first = self.serve()
        desktop.stop(first)
        thread.join(5)
        _, second = self.serve()
        self.assertEqual(second["token"], first["token"])

    def test_a_ticket_opens_the_page_once(self):
        _, state = self.serve()
        base = f"http://127.0.0.1:{state['port']}"
        ticket = desktop._call(state, "/api/ticket", "POST")["ticket"]
        status, headers = get(f"{base}/?ticket={ticket}")
        self.assertEqual(status, 303)
        self.assertEqual(headers["Location"], "/")
        self.assertIn(f"{COOKIE}={state['token']}", headers["Set-Cookie"])
        self.assertEqual(get(f"{base}/?ticket={ticket}")[0], 403)  # used
        self.assertEqual(get(f"{base}/?ticket=made-up")[0], 403)

    def test_a_ticket_and_quitting_need_the_secret(self):
        _, state = self.serve()
        for path in ("/api/ticket", "/api/quit"):
            with self.assertRaises(urllib.error.HTTPError) as caught:
                desktop._call({**state, "token": "wrong"}, path, "POST")
            self.assertEqual(caught.exception.code, 403)
        self.assertIsNotNone(desktop.alive(state))

    def test_quits_when_no_page_is_open_and_nothing_runs(self):
        with mock.patch.object(desktop, "QUIET_SECONDS", 0.6):
            thread, state = self.serve(quit_when_closed=True)
            for _ in range(5):  # a page that keeps asking keeps it up
                time.sleep(0.3)
                self.assertIsNotNone(desktop.alive(state))
            thread.join(5)
        self.assertFalse(thread.is_alive())

    def test_stays_while_something_is_running(self):
        with mock.patch.object(desktop, "QUIET_SECONDS", 0.3):
            running = {"running": [{"kind": "research", "id": "r"}], "waiting": []}
            with mock.patch.object(desktop.App, "activity", return_value=running):
                thread, _ = self.serve(quit_when_closed=True)
                thread.join(1.5)
                self.assertTrue(thread.is_alive())
            thread.join(5)
            self.assertFalse(thread.is_alive())

    def test_without_the_option_it_stays(self):
        with mock.patch.object(desktop, "QUIET_SECONDS", 0.2):
            thread, _ = self.serve()
            thread.join(1)
            self.assertTrue(thread.is_alive())

    def test_start_restart_and_stop_as_separate_processes(self):
        with mock.patch.object(Path, "home", return_value=self.dir / "home"):
            state = desktop.start({"port": 0})
        self.addCleanup(lambda: desktop.stop(desktop.read_state()))
        self.assertNotEqual(state["pid"], os.getpid())
        args = mock.Mock(
            port=None, quit_when_closed=False, trust=None, window="auto", serve=False, install=False, uninstall=False,
            login=False, status=False, stop=False, restart=True,
        )
        with mock.patch("builtins.print"):
            self.assertEqual(desktop.run(args, self.providers, "fake", "ask"), 0)
        again = desktop.read_state()
        self.assertNotEqual(again["pid"], state["pid"])
        self.assertEqual(again["token"], state["token"])
        self.assertIsNotNone(desktop.alive(again))
        args.restart, args.stop = False, True
        with mock.patch("builtins.print"):
            self.assertEqual(desktop.run(args, self.providers, "fake", "ask"), 0)
        self.assertIsNone(desktop.alive(again))
        self.assertIn("started on port", desktop.log_path().read_text())

    def test_opening_starts_the_server_once_and_hands_the_window_a_ticket(self):
        _, state = self.serve()
        args = mock.Mock(
            port=None, quit_when_closed=False, trust=None, window="tab", serve=False, install=False, uninstall=False,
            login=False, status=False, stop=False, restart=False,
        )
        with mock.patch.object(desktop, "start") as start, mock.patch.object(desktop.webbrowser, "open") as opened:
            self.assertEqual(desktop.run(args, self.providers, "fake", "ask"), 0)
        start.assert_not_called()  # it was already running
        url = opened.call_args[0][0]
        self.assertNotIn(state["token"], url)
        self.assertEqual(get(url)[0], 303)

    def test_opening_replaces_an_older_server_unless_it_is_busy(self):
        args = mock.Mock(
            port=None, quit_when_closed=False, trust=None, window="tab", serve=False, install=False, uninstall=False,
            login=False, status=False, stop=False, restart=False,
        )
        state = {"port": 1234, "token": "t", "options": {"port": 1234, "trust": "project"}}
        job = [{"kind": "research", "id": "r"}]
        for activity, replaced in (
            ({"running": []}, True),  # from before servers said which version they are
            ({"running": [], "code": "older"}, True),
            ({"running": job, "code": "older"}, False),
            ({"running": [], "code": desktop.stamp()}, False),
        ):
            with (
                mock.patch.object(desktop, "read_state", return_value=state),
                mock.patch.object(desktop, "alive", return_value=activity),
                mock.patch.object(desktop, "stop") as stop,
                mock.patch.object(desktop, "start", return_value=state) as start,
                mock.patch.object(desktop, "_call", return_value={"ticket": "x"}),
                mock.patch.object(desktop, "open_window"),
            ):
                self.assertEqual(desktop.run(args, self.providers, "fake", "ask"), 0)
            self.assertEqual((stop.called, start.called), (replaced, replaced), activity)
            if replaced:
                self.assertEqual(start.call_args[0][0], {"port": 1234, "trust": "project"})

    def test_app_window_uses_a_browser_that_can(self):
        with mock.patch.object(desktop, "app_browser", return_value=["/x/chrome"]):
            with mock.patch.object(desktop.subprocess, "Popen") as popen:
                self.assertEqual(desktop.open_window("http://127.0.0.1:1/?ticket=t"), "app")
            self.assertEqual(popen.call_args[0][0], ["/x/chrome", "--app=http://127.0.0.1:1/?ticket=t"])
        with mock.patch.object(desktop, "app_browser", return_value=None):
            with self.assertRaises(desktop.AppError):
                desktop.open_window("http://127.0.0.1:1/", "app")

    def test_icon_is_a_picture(self):
        png = desktop.icon_png(32, 1)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        icns = desktop.icon_icns(png)
        self.assertEqual(icns[:4], b"icns")
        self.assertEqual(int.from_bytes(icns[4:8], "big"), len(icns))

    def test_install_on_linux(self):
        with mock.patch.object(desktop, "_launch_env", return_value={}), mock.patch.object(desktop, "icon_png", return_value=b"png"):
            desktop.install({"port": None, "quit_when_closed": True, "trust": None}, "auto", login=False)
            entry = (self.dir / "share/applications/private-ai.desktop").read_text()
            self.assertIn(f'Exec="{sys.executable}" "-m" "private_ai" "app" "--port" "8767" "--quit-when-closed"\n', entry)
            self.assertIn('"app" "--restart"\n', entry)
            self.assertFalse((self.dir / "config/autostart/private-ai.desktop").exists())
            desktop.install({"port": 9000, "quit_when_closed": False, "trust": "project"}, "tab", login=True)
            login = (self.dir / "config/autostart/private-ai.desktop").read_text()
            self.assertIn('"app" "--serve" "--port" "9000" "--trust" "project"\n', login)
        self.assertEqual(len(desktop.uninstall()), 3)
        self.assertEqual(desktop.uninstall(), ["Nothing was installed."])

    def test_install_on_a_mac(self):
        home = self.dir / "home"
        with (
            mock.patch.object(desktop.sys, "platform", "darwin"),
            mock.patch.object(Path, "home", return_value=home),
            mock.patch.object(desktop, "_launch_env", return_value={"PYTHONPATH": "/src dir"}),
            mock.patch.object(desktop, "icon_png", return_value=b"png"),
        ):
            desktop.install({"port": None, "quit_when_closed": False, "trust": None}, "auto", login=True)
            bundle = home / "Applications/Private AI.app/Contents"
            info = plistlib.loads((bundle / "Info.plist").read_bytes())
            script = bundle / "MacOS" / info["CFBundleExecutable"]
            self.assertTrue(os.access(script, os.X_OK))
            self.assertIn("exec env 'PYTHONPATH=/src dir' ", script.read_text())
            self.assertIn("-m private_ai app --port 8767", script.read_text())
            self.assertTrue((bundle / "Resources" / (info["CFBundleIconFile"] + ".icns")).exists())
            agent = plistlib.loads((home / "Library/LaunchAgents/private_ai.app.plist").read_bytes())
            self.assertEqual(agent["ProgramArguments"][1:], ["-m", "private_ai", "app", "--serve", "--port", "8767"])
            self.assertTrue(agent["RunAtLoad"])
            self.assertEqual(agent["EnvironmentVariables"], {"PYTHONPATH": "/src dir"})
            self.assertEqual(len(desktop.uninstall()), 2)
            self.assertFalse(bundle.exists())


if __name__ == "__main__":
    unittest.main()
