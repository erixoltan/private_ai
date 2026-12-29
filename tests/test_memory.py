"""Topics and episode notes, against a scripted fake model."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from private_ai import memory
from private_ai.agent import Agent
from private_ai.memory import HAPPENED, IDLE_SECONDS, NOW, QUESTIONS, UNCONFIRMED, Keeper
from private_ai.providers import Provider
from private_ai.store import Store
from tests.test_agent import Cloud, FakeModel, FakeUI, HTTPServer


class MemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeModel)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{cls.server.server_port}/v1"
        cls.local, cls.cloud = Provider(name="fake", base_url=url), Cloud(name="cloud", base_url=url)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name))
        self.notes = self.store.notes
        FakeModel.script, FakeModel.requests, FakeModel.side_replies, FakeModel.side_requests = [], [], [], []

    def conversation(self, *said):
        conv = self.store.new_conversation()
        for i, text in enumerate(said):
            conv["messages"].append({"role": "assistant" if i % 2 else "user", "content": text})
        self.store.save(conv)
        return conv

    def keeper(self, provider=None):
        return Keeper(self.store, provider or self.cloud, "m", log=lambda *a, **k: None)

    def write_up(self, *replies, provider=None):
        FakeModel.side_replies = [r if isinstance(r, str) else json.dumps(r) for r in replies]
        return self.keeper(provider).run_once(time.time() + IDLE_SECONDS + 5)

    def body(self, title):
        return self.notes.find(title).body

    def section(self, title, name):
        return self.body(title).split(f"## {name}\n")[1].split("## ")[0]

    # ---- topic files ----

    def test_a_line_has_its_source_and_is_not_added_twice(self):
        self.assertTrue(self.notes.add("Nutrition", NOW, "Eats gluten-free.", "c-1"))
        self.assertFalse(self.notes.add("nutrition", NOW, "Eats gluten-free.", "c-2"))
        self.assertIn("- Eats gluten-free.  [c:c-1]", self.section("Nutrition", NOW))
        self.assertEqual(self.notes.find("Nutrition").path.stat().st_mode & 0o777, 0o600)

    def test_a_replaced_line_moves_to_what_happened_with_its_source(self):
        self.notes.add("Nutrition", NOW, "Eats muesli.", "c-1")
        self.assertTrue(self.notes.replace("Nutrition", "Eats muesli.", "Eats eggs.", "c-2"))
        self.assertNotIn("muesli", self.section("Nutrition", NOW))
        self.assertIn("Eats eggs.  [c:c-2]", self.section("Nutrition", NOW))
        self.assertIn("No longer so: Eats muesli.  [c:c-1]", self.section("Nutrition", HAPPENED))
        self.assertFalse(self.notes.replace("Nutrition", "Eats toast.", "Eats rice.", "c-3"))

    def test_a_settled_question_and_a_line_marked_once(self):
        self.notes.add("Garden", QUESTIONS, "Drip irrigation?", "c-1")
        self.assertTrue(self.notes.replace("Garden", "Drip irrigation?", "", "c-2"))
        self.assertIn("No longer an open question: Drip irrigation?", self.section("Garden", HAPPENED))
        self.notes.add("Garden", NOW, "Try Defiant.", "c-1", confirmed=False)
        self.notes.replace("Garden", f"Try Defiant. {UNCONFIRMED}", f"Try Jasper. {UNCONFIRMED}", "c-2", confirmed=False)
        self.assertEqual(self.section("Garden", NOW).count(UNCONFIRMED), 1)

    def test_what_the_user_wrote_in_the_file_stays(self):
        path = self.notes.create("Nutrition").path
        path.write_text(path.read_text() + "\n## My own part\nleave this\n")
        self.notes.add("Nutrition", QUESTIONS, "Why the flare?", "c-1")
        self.assertIn("## My own part\nleave this", path.read_text())

    def test_a_long_topic_leaves_out_its_oldest_events(self):
        for n in range(200):
            self.notes.add("Nutrition", HAPPENED, f"event number {n} " + "x" * 60, "c-1", "2026-12-01")
        self.notes.add("Nutrition", NOW, "Eats eggs.", "c-1")
        shown = self.notes.find("Nutrition").shown()
        self.assertLess(len(shown), memory.MAX_TOPIC_SHOWN + 200)
        self.assertIn("Eats eggs.", shown)
        self.assertIn("event number 199", shown)
        self.assertNotIn("event number 0 ", shown)
        self.assertIn("event number 0 ", self.body("Nutrition"))

    def test_a_title_cannot_name_a_file_elsewhere(self):
        topic = self.notes.create("../../etc/passwd")
        self.assertEqual(topic.path.parent, self.notes.topics)

    # ---- in a conversation ----

    def test_a_topic_is_shown_in_full_when_the_subject_comes_up_and_stays(self):
        self.notes.create("Nutrition", "soup, muesli, celiac disease")
        self.notes.add("Nutrition", NOW, "The soup has hemp hearts.", "c-1")
        self.notes.create("Chess", "openings")
        self.notes.add("Chess", NOW, "Plays the Dutch.", "c-1")
        FakeModel.script = ["Hello.", "It has hemp hearts.", "Yes."]
        agent = Agent(self.cloud, "m", self.store, FakeUI(), voice=True)
        for text in ("good morning", "let's go on with my nutrition protocol", "and what else?"):
            agent.send(text)
        first, second, third = (r["messages"][0]["content"] for r in FakeModel.requests)
        self.assertIn("- Nutrition: soup, muesli, celiac disease", first)
        self.assertNotIn("hemp hearts", first)
        self.assertIn("hemp hearts", second)
        self.assertIn("hemp hearts", third)
        self.assertNotIn("Plays the Dutch", third)

    def test_two_words_of_the_summary_bring_a_topic_up(self):
        self.notes.create("Nutrition", "vegetable soup, muesli, celiac disease")
        self.assertEqual(self.notes.matching("the vegetables in that soup", self.cloud), ["Nutrition"])
        self.assertEqual(self.notes.matching("soup is a funny word", self.cloud), [])

    def test_a_local_topic_does_not_reach_a_cloud_model_in_any_way(self):
        self.notes.create("Therapy", "the weekly sessions")
        self.notes.add("Therapy", NOW, "Sees Dr. Zebra.", "c-1")
        self.notes.set_privacy("Therapy", "local")
        conv = self.conversation("I saw Dr. Zebra about sleeping", "How was it?")
        self.notes.write_episode(conv, 2, "Spoke of Dr. Zebra.", [], ["Therapy"])
        for provider, seen in ((self.cloud, False), (self.local, True)):
            FakeModel.requests = []
            FakeModel.script = [("search_conversations", {"query": "zebra"}), ("open_topic", {"title": "Therapy"}), "Done."]
            Agent(provider, "m", self.store, FakeUI(), voice=True).send("tell me about therapy and the weekly sessions")
            sent = json.dumps([[m for m in r["messages"] if m["role"] != "user"] for r in FakeModel.requests])
            self.assertEqual("Zebra" in sent, seen)
            self.assertEqual("weekly sessions" in sent, seen)

    def test_a_privacy_label_that_is_not_understood_counts_as_local(self):
        path = self.notes.create("Therapy").path
        path.write_text(path.read_text().replace("privacy: any", "privacy: lokal"))
        self.assertEqual(self.notes.visible(self.cloud), [])

    def test_making_a_local_topic_public_is_asked(self):
        self.notes.set_privacy("Therapy", "local")
        FakeModel.script = [("topic_privacy", {"title": "Therapy", "privacy": "any"}), "No."]
        ui = FakeUI(["n"])
        Agent(self.cloud, "m", self.store, ui, voice=True).send("hello")
        self.assertEqual(len(ui.questions), 1)
        self.assertTrue(self.notes.find("Therapy").local)

    def test_the_user_corrects_a_topic(self):
        self.notes.add("Nutrition", NOW, "Eats muesli.", "c-1")
        FakeModel.script = [("change_topic", {"title": "Nutrition", "old": "Eats muesli.", "new": "Eats eggs."}), "Changed."]
        Agent(self.cloud, "m", self.store, FakeUI(), voice=True).send("I eat eggs now")
        self.assertIn("Eats eggs.", self.section("Nutrition", NOW))

    # ---- writing up ----

    REPLY = {
        "note": "Talked about breakfast.",
        "mentioned": ["muesli (Monday 2026-12-14)"],
        "topics": [{
            "title": "Nutrition", "summary": "breakfast, muesli",
            "add": [
                {"section": "now", "text": "Eats muesli.", "from_user": True},
                {"section": "now", "text": "Muesli is high in fibre.", "from_user": False},
                {"section": "happened", "text": "Felt ill.", "date": "2026-12-14", "from_user": True},
            ],
        }],
    }

    def test_a_quiet_conversation_is_written_up_once(self):
        conv = self.conversation("I eat muesli", "Good.")
        self.assertEqual(self.keeper().run_once(), 0)  # still going on
        self.assertEqual(self.write_up(self.REPLY), 1)
        self.assertIn(f"Eats muesli.  [c:{conv['id']}]", self.section("Nutrition", NOW))
        self.assertIn(f"Muesli is high in fibre. {UNCONFIRMED}", self.section("Nutrition", NOW))
        self.assertIn("- 2026-12-14: Felt ill.", self.section("Nutrition", HAPPENED))
        note = self.notes.episode(conv["id"])
        self.assertEqual((note["messages"], note["topics"]), (2, ["Nutrition"]))
        self.assertIn("muesli (Monday 2026-12-14)", note["text"])
        self.assertEqual(self.write_up(self.REPLY), 0)

    def test_only_what_is_new_is_written_up_when_a_conversation_goes_on(self):
        conv = self.conversation("I eat muesli", "Good.")
        self.write_up(self.REPLY)
        conv["messages"] += [{"role": "user", "content": "now eggs"}, {"role": "assistant", "content": "Fine."}]
        self.store.save(conv)
        self.assertEqual(self.write_up({"note": "Then eggs.", "topics": []}), 1)
        sent = FakeModel.side_requests[-1]["messages"][1]["content"]
        self.assertNotIn("User: I eat muesli", sent)
        self.assertIn("User: now eggs", sent)
        text = self.notes.episode(conv["id"])["text"]
        self.assertIn("Talked about breakfast.", text)
        self.assertIn("Then eggs.", text)

    def test_a_long_conversation_is_written_up_in_parts(self):
        conv = self.conversation(*["word " * 1500] * 24)
        self.write_up(*[{"note": f"Part {n}.", "topics": []} for n in range(5)])
        self.assertGreater(len(FakeModel.side_requests), 1)
        self.assertEqual(self.notes.episode(conv["id"])["messages"], 24)

    def test_an_unusable_reply_changes_nothing_and_is_not_asked_for_ever(self):
        self.conversation("I eat muesli", "Good.")
        keeper, later = self.keeper(), time.time() + IDLE_SECONDS + 5
        for _ in range(memory.TRIES + 2):
            self.assertEqual(keeper.run_once(later), 0)
        self.assertEqual(len(FakeModel.side_requests), memory.TRIES)
        self.assertEqual(self.notes.all(), [])

    def test_a_later_conversation_waits_for_one_that_failed(self):
        first, second = self.conversation("I eat muesli", "Good."), self.conversation("now eggs", "Fine.")
        self.assertEqual(self.write_up("no"), 0)
        self.assertEqual(len(FakeModel.side_requests), 1)
        self.assertEqual(self.write_up(self.REPLY, {"note": "Eggs.", "topics": []}), 2)
        said = [r["messages"][1]["content"] for r in FakeModel.side_requests]
        self.assertIn("muesli", said[1])
        self.assertIn("eggs", said[2])
        self.assertEqual([self.notes.episode(c["id"])["messages"] for c in (first, second)], [2, 2])

    def test_a_local_topic_is_not_shown_to_the_cloud_model_that_writes_up(self):
        self.notes.add("Nutrition", NOW, "A private thing.", "c-1")
        self.notes.set_privacy("Nutrition", "local")
        conv = self.conversation("I eat muesli", "Good.")
        self.write_up(self.REPLY)
        self.assertNotIn("private thing", json.dumps(FakeModel.side_requests))
        self.assertIn("Eats muesli.", self.body("Nutrition"))  # kept, unseen
        self.assertTrue(self.notes.find("Nutrition").local)
        self.assertEqual(self.notes.hidden_conversations(self.cloud), {conv["id"]})

    def with_tool(self, result):
        conv = self.conversation("hello", "early answer", "look", "about it", "I eat eggs now", "later answer")
        conv["messages"].insert(3, {"role": "tool", "tool_call_id": "c1", "content": result})
        self.store.save(conv)
        self.write_up(self.REPLY)
        return FakeModel.side_requests[-1]["messages"][1]["content"]

    def test_nothing_after_mail_was_read_is_kept_but_what_the_user_said(self):
        sent = self.with_tool("Mail found for: x. SECRET PLAN")
        for kept in ("early answer", "I eat eggs now", memory.OUTSIDE):
            self.assertIn(kept, sent)
        for left in ("SECRET PLAN", "about it", "later answer"):
            self.assertNotIn(left, sent)

    def test_only_the_answer_about_the_calendar_is_left_out(self):
        sent = self.with_tool("Google Calendar from x: Lunch with Bob")
        self.assertNotIn("Lunch", sent)
        self.assertNotIn("about it", sent)
        self.assertIn("later answer", sent)

    def test_deleting_a_conversation_deletes_its_note(self):
        conv = self.conversation("I eat muesli", "Good.")
        self.write_up(self.REPLY)
        self.store.delete(conv["id"])
        self.assertEqual(self.notes.search_episodes("breakfast", set()), [])

    # ---- projects for local models only ----

    def in_private_project(self, conv):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        project = self.store.workspaces.create("Finances", folder.name, local_only=True)
        return self.store.set_workspace(conv["id"], project["id"])

    def test_a_conversation_in_a_private_project_is_not_written_up(self):
        self.in_private_project(self.conversation("My mortgage is large.", "Noted."))
        for provider in (self.cloud, self.local):
            self.assertEqual(self.write_up({"note": "A mortgage.", "topics": []}, provider=provider), 0)
        self.assertEqual(FakeModel.side_requests, [])

    def test_a_note_made_before_the_project_was_private_is_hidden_from_the_cloud(self):
        conv = self.conversation("My mortgage is large.", "Noted.")
        self.notes.write_episode(conv, 2, "About the mortgage.", [], [])
        self.in_private_project(conv)
        for provider, found in ((self.cloud, False), (self.local, True)):
            agent = Agent(provider, "m", self.store, FakeUI())
            result = agent.toolbox.run("search_conversations", json.dumps({"query": "mortgage"}))
            self.assertEqual("About the mortgage." in result, found)
            self.assertEqual("My mortgage is large." in result, found)

    def test_what_rested_on_a_file_is_left_out(self):
        for start in ("Attached file: a.pdf", "Project file: a.txt"):
            messages = [{"role": "user", "content": "Look."}, {"role": "tool", "content": start}, {"role": "assistant", "content": "It says so."}]
            self.assertEqual(memory.from_outside(messages), {2})


if __name__ == "__main__":
    unittest.main()
