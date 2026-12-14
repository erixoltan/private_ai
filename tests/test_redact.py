"""Secrets withheld from the model: what is found, and what happens to it in a conversation."""

import json
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

from private_ai import redact
from private_ai.agent import Agent
from private_ai.providers import Provider
from private_ai.store import Store
from private_ai.tools import Toolbox
from tests.test_agent import Cloud, FakeModel, FakeUI, HTTPServer

KEY = "sk-abcdefghijklmnopqrstuvwx"


class PatternTest(unittest.TestCase):
    def scrub(self, text, **kw):
        return redact.Redactor().scrub(text, **kw)

    def test_the_usual_shapes_are_found_and_the_rest_of_the_text_is_kept(self):
        for text, kind, kept in (
            (f"key is {KEY} ok", "api-key", "key is [REDACTED:api-key] ok"),
            ('db_password = "hunter2hunter"', "assignment", 'db_password = "[REDACTED:assignment]"'),
            ('{"client_secret": "abcdef123"}', "assignment", '{"client_secret": "[REDACTED:assignment]"}'),
            ("export API_KEY=abc123def", "assignment", "export API_KEY=[REDACTED:assignment]"),
            ("postgres://bob:s3cret@db/x", "url-credentials", "postgres://bob:[REDACTED:url-credentials]@db/x"),
            ("mysql --password=tiger12 x", "password-option", "mysql --password=[REDACTED:password-option] x"),
            ("AKIAABCDEFGHIJKLMNOP", "aws-key-id", "[REDACTED:aws-key-id]"),
        ):
            clean, kinds, values = self.scrub(text)
            self.assertEqual((clean, kinds), (kept, [kind]), text)
            self.assertEqual(len(values), 1)
        clean, kinds, _ = self.scrub("a\n-----BEGIN RSA PRIVATE KEY-----\nMIIE\n-----END RSA PRIVATE KEY-----\nb")
        self.assertEqual((clean, kinds), ("a\n[REDACTED:private-key]\nb", ["private-key"]))

    def test_code_that_only_names_a_secret_is_left_alone(self):
        for text in (
            "password = getpass.getpass()",
            'api_key = os.environ["KEY"]',
            "secret = settings.secret",
            "password = None",
            "secret = lambda name: name in placed",
            "def check_password(password):",
            "the password is long",
        ):
            self.assertEqual(self.scrub(text), (text, [], []), text)

    def test_scrubbing_again_changes_nothing(self):
        once = self.scrub(f'password = "hunter2hunter" and {KEY}')[0]
        self.assertEqual(self.scrub(once), (once, [], []))

    def test_every_value_goes_from_a_file_of_secrets(self):
        clean, kinds, values = self.scrub("# note\nSTRIPE=live_123\nname: bob\n", secret_file=True)
        self.assertEqual(clean, "# note\nSTRIPE=[REDACTED:secret-file]\nname: [REDACTED:secret-file]\n")
        self.assertEqual(values, ["live_123", "bob"])
        self.assertEqual(self.scrub("AAAAB3NzaC1yc2E\nmore\n", secret_file=True)[0], "[REDACTED:secret-file]")

    def test_a_value_shown_once_is_found_wherever_it_is_repeated(self):
        secrets = redact.Redactor()
        secrets.reveal(["hunter2hunter", "abc"])  # the short one would match ordinary words
        self.assertEqual(secrets.hide_revealed("say hunter2hunter, abc"), "say [REDACTED:secret], abc")
        self.assertEqual(secrets.found_in("q=hunter2hunter"), "a value that was withheld")
        self.assertIsNone(secrets.found_in("heat pumps in winter"))


class ConversationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeModel)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.provider = Provider(name="fake", base_url=f"http://127.0.0.1:{cls.server.server_port}/v1")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name).resolve()
        self.store = Store(self.dir / "data")
        FakeModel.script, FakeModel.requests = [], []
        FakeModel.side_replies, FakeModel.side_requests = [], []
        self.reveal = False
        patcher = unittest.mock.patch.object(redact, "reveal_to_local", lambda: self.reveal)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.conf = self.dir / "settings.py"
        self.conf.write_text('name = "shop"\ndb_password = "hunter2hunter"\n')

    def agent(self, ui, provider=None, conversation=None, coding=False):
        return Agent(provider or self.provider, "m", self.store, ui, conversation, coding, project=self.dir)

    def sent(self, index=-1):
        return json.dumps(FakeModel.requests[index]["messages"])

    def saved(self, agent):
        return json.dumps(self.store.load(agent.conversation["id"]))

    def test_secrets_are_withheld_from_a_cloud_model_and_from_a_local_one_alike(self):
        for provider in (Cloud(name="cloudy", base_url=self.provider.base_url), self.provider):
            self.reveal = provider.is_local and False
            FakeModel.script = [("read_file", {"path": str(self.conf)}), "Read."]
            ui = FakeUI(answers=["y"])
            agent = self.agent(ui, provider)
            agent.send(f"read it, my key is {KEY}")
            for text in (self.sent(), self.saved(agent)):
                self.assertNotIn("hunter2hunter", text)
                self.assertNotIn(KEY, text)
                self.assertIn("[REDACTED:assignment]", text)
                self.assertIn('name = \\"shop\\"', text)
            self.assertEqual([n for n in ui.notices if "secret" in n], [
                "withheld 1 secret value (api-key) from the model", "withheld 1 secret value (assignment) from the model",
            ])

    def test_the_option_never_shows_a_secret_to_a_cloud_model(self):
        self.reveal = True
        FakeModel.script = [("read_file", {"path": str(self.conf)}), "Read."]
        self.agent(FakeUI(answers=["y"]), Cloud(name="cloudy", base_url=self.provider.base_url)).send("read it")
        self.assertNotIn("hunter2hunter", self.sent())

    def test_with_the_option_a_local_model_sees_a_secret_for_one_message_only(self):
        self.reveal = True
        FakeModel.script = [
            ("read_file", {"path": str(self.conf)}),
            ("remember", {"fact": "The password is hunter2hunter"}),
            ("web_search", {"query": "is hunter2hunter a good password"}),
            "It is hunter2hunter.",
            "As I said.",
        ]
        ui = FakeUI(answers=["y"])
        agent = self.agent(ui)
        agent.send("what is the password?")
        self.assertIn("hunter2hunter", self.sent(1))  # shown while this message is answered
        self.assertIn("refused", self.sent(1))  # and the model is told the terms
        self.assertEqual(ui.shown, "It is hunter2hunter.")  # the user's own screen
        self.assertNotIn("hunter2hunter", self.saved(agent))  # never saved: not as read, not as repeated
        self.assertIn("It is [REDACTED:secret].", self.saved(agent))
        self.assertEqual(self.store.memory(), ["The password is [REDACTED:secret]"])
        self.assertIn("not sent: the query holds what looks like a secret", self.sent(3))
        self.assertEqual(len(ui.questions), 1)  # the search never got as far as asking
        agent.send("and again?")
        self.assertNotIn("hunter2hunter", self.sent())  # the next message: markers, whoever is asked
        self.assertIn("[REDACTED:assignment]", self.sent())

    def test_a_file_of_secrets_is_read_without_its_values(self):
        env = self.dir / ".env"
        env.write_text("STRIPE=live_123456\nDEBUG=1\n")
        FakeModel.script = [("read_file", {"path": str(env)}), "Read."]
        self.agent(FakeUI(answers=["y"])).send("read it")
        result = FakeModel.requests[-1]["messages"][-1]["content"]
        self.assertEqual(result, "STRIPE=[REDACTED:secret-file]\nDEBUG=[REDACTED:secret-file]\n")

    def test_a_conversation_saved_before_this_is_cleaned_when_it_is_opened(self):
        old = self.store.new_conversation()
        old["messages"] = [
            {"role": "user", "content": f"my key is {KEY}"},
            {"role": "assistant", "content": "Noted."},
        ]
        self.store.save(old)
        FakeModel.script = ["Hello again."]
        self.agent(FakeUI(), conversation=self.store.load(old["id"])).send("hi")
        self.assertNotIn(KEY, self.sent())
        self.assertNotIn(KEY, json.dumps(self.store.load(old["id"])))

    def test_memory_written_earlier_is_scanned_too(self):
        self.store.remember(f"Their key is {KEY}")
        FakeModel.script = ["Hi."]
        self.agent(FakeUI()).send("hi")
        self.assertNotIn(KEY, self.sent())


class EditTest(unittest.TestCase):
    """Changing a file around a value the model was not shown."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name).resolve()
        self.box = Toolbox(Store(self.dir / "data"), FakeUI(), Provider(name="l", base_url="http://localhost:1/v1"), True, "all", self.dir)
        self.conf = self.dir / "settings.py"
        self.conf.write_text('db_password = "hunter2hunter"\nport = 1\n')

    def call(self, name, **args):
        return self.box.run(name, json.dumps(args))

    def test_a_marker_in_an_edit_keeps_the_value_in_the_file(self):
        result = self.call(
            "edit_file", path=str(self.conf),
            old_text='db_password = "[REDACTED:assignment]"\nport = 1', new_text='DB_PASSWORD = "[REDACTED:assignment]"\nport = 2',
        )
        self.assertIn("Edited.", result)
        self.assertEqual(self.conf.read_text(), 'DB_PASSWORD = "hunter2hunter"\nport = 2\n')

    def test_a_marker_at_the_end_stands_for_the_rest_of_the_line(self):
        env = self.dir / "conf.ini"
        env.write_text("API_KEY=abc123def\nx=1\n")
        self.call("edit_file", path=str(env), old_text="API_KEY=[REDACTED:assignment]", new_text="KEY=[REDACTED:assignment]")
        self.assertEqual(env.read_text(), "KEY=abc123def\nx=1\n")

    def test_a_marker_is_never_written_in_place_of_a_value(self):
        before = self.conf.read_text()
        for result in (
            self.call("write_file", path=str(self.conf), content='db_password = "[REDACTED:assignment]"\n'),
            self.call("edit_file", path=str(self.conf), old_text="port = 1", new_text='port = 1\nkey = "[REDACTED:api-key]"'),
        ):
            self.assertIn("would destroy the real value", result)
        self.assertEqual(self.conf.read_text(), before)

    def test_a_secret_is_not_sent_to_a_search_or_a_site(self):
        self.assertIn("not sent", self.call("web_search", query=f"what is {KEY}"))
        self.assertIn("not sent", self.call("fetch_page", url=f"https://example.org/?k={KEY}"))
        self.assertIn("few words", self.call("web_search", query="word " * 60))
        self.box.model = "m"
        self.assertIn("not sent", self.call("start_research", topic=f"whose key is {KEY}"))
