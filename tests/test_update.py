"""A running server noticing that its code has changed."""

import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import private_ai
from private_ai import desktop, update
from private_ai.providers import Provider
from private_ai.store import Store
from private_ai.web import App, make_server


def wait_for(condition, seconds=20):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = condition()
        if found:
            return found
        time.sleep(0.05)
    raise AssertionError("it did not happen in time")


class RealServerTest(unittest.TestCase):
    """A server of its own process, running a copy of the code that the test changes."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.code = root / "src" / "private_ai"
        shutil.copytree(Path(private_ai.__file__).parent, self.code, ignore=shutil.ignore_patterns("__pycache__"))
        watcher = self.code / "update.py"
        watcher.write_text(watcher.read_text().replace("CHECK_SECONDS = 5 ", "CHECK_SECONDS = 0.3 "))
        (root / "home").mkdir()
        env = {
            "PRIVATE_AI_DATA": str(root / "data"),
            "PRIVATE_AI_CONFIG": str(root / "none.toml"),
            "HOME": str(root / "home"),
            "PYTHONPATH": str(root / "src"),
        }
        patch = mock.patch.dict(os.environ, env)
        patch.start()
        self.addCleanup(patch.stop)
        self.state = desktop.start({"port": 0, "quit_when_closed": True})
        self.addCleanup(lambda: desktop.stop(desktop.read_state()))
        self.before = desktop.alive(self.state)

    def test_starts_again_as_the_new_version(self):
        with (self.code / "web_static" / "app.css").open("a") as f:
            f.write("/* new */\n")
        after = wait_for(lambda: (a := desktop.alive(self.state)) and a["code"] != self.before["code"] and a)
        self.assertEqual(after["update"], "")
        again = desktop.read_state()  # same port and secret, or alive() would not have found it
        self.assertEqual(again["pid"], self.state["pid"])
        self.assertTrue(again["options"]["quit_when_closed"])
        self.assertIn("starting again as the new version", desktop.log_path().read_text())
        self.assertIsNotNone(desktop.stop(again))
        self.assertIsNone(desktop.alive(again))  # told to stop, it stays stopped

    def test_a_version_that_does_not_start_is_left_alone(self):
        broken = self.code / "schedule.py"
        good = broken.read_text()
        broken.write_text(good + "\n<<<<<<< HEAD\n")
        wait_for(lambda: desktop.alive(self.state)["update"] == "failed")
        self.assertEqual(desktop.alive(self.state)["code"], self.before["code"])
        self.assertIn("SyntaxError", desktop.log_path().read_text())
        broken.write_text(good)
        wait_for(lambda: desktop.alive(self.state)["update"] == "")


class WatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        provider = Provider(name="fake", base_url="http://127.0.0.1:9/v1", model="m")
        with mock.patch.dict(os.environ, {"PRIVATE_AI_DATA": tmp.name}):
            self.app = App({"fake": provider}, "fake", Store())
        self.server = make_server(self.app, 0)
        self.addCleanup(self.server.server_close)
        for patch in (
            mock.patch.object(update, "CHECK_SECONDS", 0.02),
            mock.patch.object(update, "stamp", return_value="newer"),
            mock.patch.object(update, "problem_starting", return_value=""),
            mock.patch.object(self.server, "shutdown"),  # nothing is serving here
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def watch(self, **options):
        watch = self.server.watch = update.Watch(self.server, log=lambda _: None, **options)
        watch.start()
        self.addCleanup(lambda: (watch.now.set(), wait_for(lambda: watch.restart or not watch.restarts)))
        return watch

    def test_waits_for_what_is_running(self):
        self.app.jobs["r"] = mock.Mock()
        watch = self.watch(restarts=True)
        wait_for(lambda: watch.status == "waiting")
        time.sleep(0.1)
        self.assertFalse(watch.restart)
        self.app.jobs.clear()
        wait_for(lambda: watch.restart)
        with self.assertRaises(Exception) as caught, self.server.working():
            pass
        self.assertEqual(caught.exception.status, 503)  # nothing new is begun that would be cut off

    def test_waits_for_a_request_and_a_window_on_its_way(self):
        with self.server.working():
            self.assertFalse(self.server.close_to_work())
        ticket = self.server.new_ticket()
        self.assertFalse(self.server.close_to_work())
        self.server.use_ticket(ticket)
        self.assertTrue(self.server.close_to_work())

    def test_the_user_can_choose_not_to_wait(self):
        self.app.jobs["r"] = mock.Mock()
        watch = self.watch(restarts=True)
        wait_for(lambda: watch.status == "waiting")
        watch.now.set()
        wait_for(lambda: watch.restart)

    def test_in_a_terminal_it_only_says_so(self):
        watch = self.watch()
        wait_for(lambda: watch.status == "manual")
        self.assertFalse(watch.restart)


if __name__ == "__main__":
    unittest.main()
