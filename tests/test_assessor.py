"""What a model makes of the user's notes, and the rules it is held to. The model is a stand-in."""

import json
import threading
import time
from unittest import mock

from private_ai import assessment, assessor
from private_ai.client import ProviderError, Retention
from private_ai.providers import Provider
from tests.test_assessment import BEDROCK, CLOUD, LOCAL, Base

NOTES = "# Mine\n\n- Everything is backed up nightly to my sister's house.\n- A copy goes to Dropbox, unencrypted.\n"
BACKED_UP = {"component": "storage", "score": "availability", "level": 4, "why": "nightly", "quote": "backed up nightly to my sister's house"}


class AssessorTest(Base):
    def setUp(self):
        super().setUp()
        self.reply = self.answer()
        self.asked = []
        assessor._failed.clear()
        for patch in (
            mock.patch.object(assessor, "chat", self.chat),
            mock.patch("private_ai.agent.check_model", lambda provider, model, *a: model or provider.model),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def chat(self, provider, messages, model, **kw):
        self.asked.append((provider.name, model, messages))
        if isinstance(self.reply, Exception):
            raise self.reply
        return {"content": self.reply}

    def answer(self, *changes, other=(), issues=()):
        return "Here: " + json.dumps({"summary": "Fine.", "changes": changes, "other": other, "issues": issues})

    def read(self, *changes, provider=LOCAL, notes=NOTES, **kw):
        """Assess with these notes and this answer from the model, and return what is shown."""
        assessor.write_notes(self.store, notes)
        self.reply = self.answer(*changes, **kw)
        assessor.run_now(self.assess(provider, with_ai=False), self.store, provider, "m", {"ollama": LOCAL})
        return self.assess(provider)

    def test_notes_settle_what_the_program_could_not_see(self):
        self.assertIn("no backup found", assessment.status_line(self.assess()))
        found = self.read(BACKED_UP)
        score = found["components"]["storage"]["scores"]["availability"]
        self.assertEqual((score["level"], score["by"], score["instead_of"]), (4, "ai", 1))
        self.assertEqual(found["overall"]["availability"]["level"], 4)
        self.assertNotIn("no backup", assessment.status_line(found))  # the program's own complaint is answered
        self.assertEqual((found["ai"]["status"], found["ai"]["by"]), ("done", "m on ollama"))
        self.assertIn("your notes, read by a model", assessment.report(found))

    def test_a_change_needs_words_that_are_in_the_notes(self):
        for quote in ("backed up to the moon every night", "", "backed", None):
            with self.subTest(quote):
                self.assertEqual(self.read({**BACKED_UP, "quote": quote})["overall"]["availability"]["level"], 1)
        self.assertEqual(self.read({**BACKED_UP, "quote": "Backed up nightly, to my sister’s  house"})["overall"]["availability"]["level"], 4)

    def test_what_was_checked_can_be_lowered_but_not_raised(self):
        self.commands["lsblk"] = "part\ndisk\n"
        quote = "A copy goes to Dropbox, unencrypted"
        found = self.read(
            {"component": "storage", "score": "safety", "level": 5, "why": "x", "quote": quote},
            {"component": "storage", "score": "privacy", "level": 2, "why": "x", "quote": quote},
        )
        scores = found["components"]["storage"]["scores"]
        self.assertEqual((scores["safety"]["level"], scores["safety"]["by"]), (3, "program"))
        self.assertEqual((scores["privacy"]["level"], scores["privacy"]["by"]), (2, "ai"))

    def test_where_prompts_go_is_not_the_models_to_say_once_checked(self):
        for provider, level in ((LOCAL, 1), (BEDROCK, 5)):
            with mock.patch.object(assessment, "read_retention", lambda *x: Retention("aws_review", "account", "runtime", "r")):
                change = {"component": "model", "score": "privacy", "level": level, "why": "x", "quote": "A copy goes to Dropbox"}
                found = self.read(change, provider=provider)
            self.assertEqual(found["components"]["model"]["scores"]["privacy"]["by"], "program")

    def test_an_unknown_provider_can_be_raised_but_never_to_this_computer(self):
        other = Provider(name="x", base_url="https://far.example/v1")
        change = {"component": "model", "score": "privacy", "level": 5, "why": "x", "quote": "A copy goes to Dropbox"}
        self.assertEqual(self.read(change, provider=other)["components"]["model"]["scores"]["privacy"]["level"], 4)

    def test_other_things_and_issues(self):
        quote = "A copy goes to Dropbox"
        found = self.read(
            other=[{"label": "photos", "score": "privacy", "level": 1, "why": "x", "quote": quote}],
            issues=[
                {"score": "privacy", "severity": "harm", "text": "unencrypted copy", "fix": "encrypt it", "quote": quote},
                {"score": "safety", "severity": "harm", "text": "made up", "fix": "x", "quote": "not in there at all"},
            ],
        )
        self.assertEqual(found["overall"]["privacy"]["level"], 5)  # photos are shown, not counted
        self.assertIn("photos  (not counted: from your notes", assessment.report(found))
        self.assertEqual({i["text"]: i["severity"] for i in found["issues"] if i.get("by") == "ai"}, {"unencrypted copy": "harm", "made up": "watch"})

    def test_nothing_is_asked_without_notes(self):
        for text in (None, assessor.TEMPLATE, "# Only\n\n## headings\n<!-- never closed\nx"):
            if text:
                assessor.write_notes(self.store, text)
            self.assertEqual(self.assess()["ai"]["status"], "none")
            with self.assertRaises(assessor.AssessorError):
                assessor.run_now(self.assess(with_ai=False), self.store, LOCAL, "m", {})
        self.assertEqual(self.asked, [])

    def test_needed_again_when_the_setup_or_the_notes_change(self):
        self.assertEqual(self.read()["ai"]["status"], "done")
        self.assertEqual(self.assess(model="another:27b")["ai"]["status"], "done")
        self.assertEqual(self.assess(CLOUD)["ai"]["status"], "needed")
        self.assertEqual(self.assess(trust="all")["ai"]["status"], "needed")
        self.config.write_text('[privacy]\nbackup = "nearby"\n')
        self.assertEqual(self.assess()["ai"]["status"], "needed")
        self.config.write_text('[privacy]\nassessor = "off"\n')
        self.assertEqual(self.assess(CLOUD)["ai"]["status"], "off")
        self.assertEqual(self.assess()["ai"]["status"], "done")  # back to what was assessed: nothing to ask
        assessor.write_notes(self.store, NOTES + "- More.\n")
        self.assertEqual(self.assess()["ai"]["status"], "off")

    def test_an_old_reading_is_uncertain(self):
        self.read(BACKED_UP)
        later = time.time() + 40 * 86400
        with mock.patch.object(assessor.time, "time", lambda: later):
            self.assertIn("Availability 4/5?", assessment.status_line(self.assess()))

    def test_a_local_model_reads_the_notes_unless_the_user_says_otherwise(self):
        local = Provider(name="ollama", base_url="http://localhost:1/v1", model="here", type="ollama")
        everyone = {"ollama": local, "ollama_cloud": CLOUD}
        choose = lambda p, m, chosen={}: assessor.choose_model(p, m, everyone, chosen)  # noqa: E731
        self.assertEqual(choose(LOCAL, "in-use"), (LOCAL, "in-use"))
        self.assertEqual(choose(CLOUD, "glm"), (local, "here"))
        self.assertEqual(choose(LOCAL, "x", {"assessor": "ollama_cloud", "assessor_model": "glm"}), (CLOUD, "glm"))
        with self.assertRaisesRegex(assessor.AssessorError, "no model on this computer"):
            assessor.choose_model(CLOUD, "glm", {"ollama_cloud": CLOUD}, {})
        with self.assertRaisesRegex(assessor.AssessorError, "no model on this computer"):  # localhost is a tunnel
            choose(CLOUD, "glm", {"places": {"localhost": "company"}})

    def test_secrets_in_the_notes_are_withheld(self):
        self.read(notes=NOTES + "- key AKIAIOSFODNN7EXAMPLE and password: hunter2hunter2\n")
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", json.dumps(self.asked))

    def test_in_the_background(self):
        assessor.write_notes(self.store, NOTES)
        self.reply = ProviderError("no such model")
        done = threading.Event()
        self.assertTrue(assessor.start(self.assess(with_ai=False), self.store, LOCAL, "m", {}, done.set))
        self.assertTrue(done.wait(5))
        found = self.assess()["ai"]  # and not "needed", or it would be tried for ever
        self.assertEqual((found["status"], found["problem"]), ("failed", "no such model"))
        done.clear()
        self.reply = self.answer(BACKED_UP)
        assessor.start(self.assess(with_ai=False), self.store, LOCAL, "m", {}, done.set)
        self.assertTrue(done.wait(5))
        self.assertEqual(self.assess()["ai"]["status"], "done")

    def test_an_answer_that_is_no_answer(self):
        assessor.write_notes(self.store, NOTES)
        for self.reply in ("no idea", "{broken", "[]", '{"changes": []}'):
            with self.subTest(self.reply), self.assertRaisesRegex(assessor.AssessorError, "no usable answer"):
                assessor.run_now(self.assess(with_ai=False), self.store, LOCAL, "m", {})
        self.reply = '{"summary": "x", "changes": "none", "other": [1], "issues": [{"score": "x"}]}'
        assessor.run_now(self.assess(with_ai=False), self.store, LOCAL, "m", {})
        self.assertEqual(self.assess()["ai"]["status"], "done")
