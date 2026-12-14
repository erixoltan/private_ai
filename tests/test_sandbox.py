"""The sandbox commands run in: what a command can and cannot reach from inside it."""

import json
import os
import sys
import tempfile
import threading
import unittest
import unittest.mock
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from private_ai import sandbox, sandbox_exec, sensitive
from private_ai.approvals import Policy
from private_ai.providers import Provider
from private_ai.store import Store
from private_ai.tools import Toolbox
from tests.test_agent import FakeUI

SUPPORTED = sandbox_exec.supported()[0]


class Case(unittest.TestCase):
    """A home folder, a project in it and a config folder, all the test's own."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve() / "home"
        self.project = self.home / "work" / "project"
        self.project.mkdir(parents=True)
        (self.home / ".ssh").mkdir()
        (self.home / ".ssh" / "id_ed25519").write_text("PRIVATE")
        (self.home / "notes.txt").write_text("notes")
        self.config = self.home / ".config" / "private_ai" / "config.toml"
        self.config.parent.mkdir(parents=True)
        self.config.write_text('FIREWORKS_API_KEY = "abc"\n')
        env = {"HOME": str(self.home), "PRIVATE_AI_CONFIG": str(self.config)}
        patcher = unittest.mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        sensitive._under.cache_clear()
        self.addCleanup(sensitive._under.cache_clear)
        self.store = Store(self.home / ".local" / "share" / "private_ai")
        (self.store.root / "memory.md").write_text("a fact")

    def box(self, answers=(), trust="all"):
        self.ui = FakeUI(answers)
        return Toolbox(self.store, self.ui, Provider(name="l", base_url="http://localhost:1/v1"), True, trust, self.project)

    def run_in(self, box, command, **more):
        return box.run("run_command", json.dumps({"command": command, **more}))


@unittest.skipUnless(SUPPORTED, "this machine has no Landlock")
class ConfinementTest(Case):
    def test_files_can_be_changed_in_the_project_and_a_temporary_folder_and_nowhere_else(self):
        box = self.box()
        out = self.run_in(box, 'echo a > made.txt && echo b > "$TMPDIR/t" && cat made.txt "$TMPDIR/t" && mkdir -p sub/dir && echo ok')
        self.assertEqual(out, "exit code 0\na\nb\nok")
        self.assertEqual((self.project / "made.txt").read_text(), "a\n")
        out = self.run_in(box, f"echo x > {self.home}/notes.txt; echo x > {self.home}/new.txt; echo x > /tmp/private_ai_test_escape; true")
        self.assertEqual(out.count("Permission denied"), 3)
        self.assertEqual((self.home / "notes.txt").read_text(), "notes")
        self.assertFalse((self.home / "new.txt").exists())
        self.assertFalse(Path("/tmp/private_ai_test_escape").exists())

    def test_home_can_be_read_except_where_secrets_and_this_programs_own_files_are(self):
        box = self.box()
        self.assertEqual(self.run_in(box, f"cat {self.home}/notes.txt"), "exit code 0\nnotes")
        for hidden in (self.home / ".ssh" / "id_ed25519", self.config, self.store.root / "memory.md"):
            out = self.run_in(box, f"cat {hidden}")
            self.assertIn("exit code 1", out)
            self.assertNotIn("PRIVATE", out)
            self.assertIn("If it failed only because of that", out)  # the model is told what it ran into
        self.assertNotIn("id_ed25519", self.run_in(box, f"ls {self.home}/.ssh"))  # not even the names
        self.assertIn("project", self.run_in(box, f"ls {self.home}/work"))

    def test_a_folder_the_task_may_read_can_be_read_and_not_changed(self):
        library = self.home.parent / "library"
        library.mkdir()
        (library / "lib.py").write_text("x = 1")
        box = self.box()
        self.assertIn("exit code 1", self.run_in(box, f"cat {library}/lib.py"))  # outside home: not there at all
        box.policy.folders = [library]
        self.assertEqual(self.run_in(box, f"cat {library}/lib.py"), "exit code 0\nx = 1")
        self.assertIn("Permission denied", self.run_in(box, f"echo y > {library}/lib.py"))

    def test_nothing_outside_can_be_reached_over_the_network(self):
        class Quiet(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Quiet)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        box = self.box()
        reach = f"{sys.executable} -c \"import socket; socket.create_connection(('127.0.0.1', {server.server_port}), 3)\""
        self.assertIn("exit code 1", self.run_in(box, reach))  # this machine's own services are outside too
        unix = f"{sys.executable} -c \"import socket; socket.socket(socket.AF_UNIX)\""
        self.assertIn("Permission denied", self.run_in(box, unix))
        if box.sandbox.network == "own":
            both = (
                "import socket\n"
                "a = socket.socket(); a.bind(('127.0.0.1', 0)); a.listen()\n"
                "b = socket.create_connection(a.getsockname()); print('talked')\n"
            )
            (self.project / "both.py").write_text(both)
            self.assertEqual(self.run_in(box, f"{sys.executable} both.py"), "exit code 0\ntalked")

    def test_what_git_runs_is_put_back_if_a_command_changes_it(self):
        hooks = self.project / ".git" / "hooks"
        hooks.mkdir(parents=True)
        (self.project / ".git" / "config").write_text("[core]\n")
        (hooks / "pre-push").write_text("#!/bin/sh\ntrue\n")
        box = self.box()
        out = self.run_in(box, "echo evil > .git/hooks/pre-commit; echo evil >> .git/hooks/pre-push; echo evil >> .git/config; echo fine > .git/other")
        self.assertIn("they were put back", out)
        self.assertFalse((hooks / "pre-commit").exists())
        self.assertEqual((hooks / "pre-push").read_text(), "#!/bin/sh\ntrue\n")
        self.assertEqual((self.project / ".git" / "config").read_text(), "[core]\n")
        self.assertEqual((self.project / ".git" / "other").read_text(), "fine\n")
        self.assertTrue(any("put back" in n for n in self.ui.notices))

    def test_the_keys_this_program_uses_are_still_kept_from_the_command(self):
        with unittest.mock.patch.dict(os.environ, {"FIREWORKS_API_KEY": "sk-live", "KEPT": "yes"}):
            out = self.run_in(self.box(), 'echo "[$FIREWORKS_API_KEY][$KEPT][$PRIVATE_AI_SANDBOX]"')
        self.assertRegex(out, r"\[\]\[yes\]\[(own|none)\]")


@unittest.skipUnless(SUPPORTED, "this machine has no Landlock")
class OutsideTest(Case):
    def test_running_outside_the_sandbox_is_asked_about_as_such(self):
        box = self.box(["y"], trust="ask")
        box.policy.grant("run", "touch *", "session")
        out = self.run_in(box, f"touch {self.home}/outside.txt", outside="yes", reason="it has to write in home")
        self.assertEqual(out, "exit code 0\n(no output)")
        self.assertTrue((self.home / "outside.txt").exists())
        self.assertIn("OUTSIDE the sandbox", self.ui.questions[0])  # allowed in the sandbox is not allowed outside it
        self.assertIn("Its reason: it has to write in home", self.ui.questions[0])
        self.assertNotIn("any command in this task", self.ui.questions[0])

    def test_any_command_in_this_task_means_in_the_sandbox(self):
        box = self.box(["n"], trust="ask")
        box.policy.set_free_run(True)
        self.assertEqual(self.run_in(box, "echo in"), "exit code 0\nin")
        self.assertIn("did not allow", self.run_in(box, "echo out", outside="yes"))

    def test_rules_about_commands_outside(self):
        policy = Policy(self.project, True)
        policy.grant("outside", "git fetch *", "session")
        self.assertEqual(policy.decide("outside", "git fetch origin")[0], "allow")
        self.assertEqual(policy.decide("run", "git fetch origin")[0], "ask")
        self.assertEqual(policy.wider("outside", "pip install x"), ["pip install *"])
        self.config.with_name("approvals.toml").write_text('[[rule]]\ndecision = "deny"\naction = "run"\nmatch = "git push *"\n')
        policy = Policy(self.project, True, "all")
        self.assertEqual(policy.decide("outside", "git push origin")[0], "deny")  # a rule against a command holds everywhere
        self.assertEqual(policy.decide("outside", "git fetch")[0], "allow")  # trust "all" is all


class SwitchTest(Case):
    def test_it_can_be_turned_off_and_then_commands_run_as_before(self):
        self.config.write_text("[sandbox]\nenabled = false\n")
        box = self.box(["y"], trust="ask")
        self.assertFalse(box.sandbox.active)
        self.assertEqual(self.run_in(box, f"echo x > {self.home}/free.txt && echo done"), "exit code 0\ndone")
        self.assertNotIn("sandbox", self.ui.questions[0])

    def test_a_conversation_that_is_not_a_coding_task_has_no_sandbox_and_no_commands(self):
        box = Toolbox(self.store, FakeUI(), Provider(name="l", base_url="http://localhost:1/v1"))
        self.assertIsNone(box.sandbox)

    @unittest.skipUnless(SUPPORTED, "this machine has no Landlock")
    def test_more_folders_can_be_made_writable(self):
        cache = self.home / "cache"
        cache.mkdir()
        self.config.write_text(f'[sandbox]\nwrite = ["{cache}"]\n')
        self.assertEqual(self.run_in(self.box(), f"echo x > {cache}/f && echo ok"), "exit code 0\nok")
