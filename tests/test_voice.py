"""The voice agent's server, driven over real HTTP against a scripted fake model."""

import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from private_ai import search, tools, voice
from private_ai.providers import Provider
from private_ai.store import Store
from private_ai.voice import VoiceApp, make_server, read_token, spoken_answer, spoken_question
from tests.test_agent import FakeModel, HTTPServer

BACKEND = search.SearchBackend("fakesearch", "searxng", "http://127.0.0.1:1")
TOKEN = "t" * 32
SEARCH_CHOICES = {"y": "yes, once", "a": "yes, all", "n": "no"}


class SpokenAnswerTest(unittest.TestCase):
    def test_plain_yes_and_no(self):
        for said in ("Yes.", "yeah, go ahead", "Sure!", "OK", "Please do."):
            self.assertEqual(spoken_answer(said, SEARCH_CHOICES), "y", said)
        for said in ("No.", "Nope", "don't", "Don’t do that", "Never mind."):
            self.assertEqual(spoken_answer(said, SEARCH_CHOICES), "n", said)

    def test_yes_to_all_only_where_offered(self):
        self.assertEqual(spoken_answer("Yes to all.", SEARCH_CHOICES), "a")
        self.assertEqual(spoken_answer("yes, and stop asking", SEARCH_CHOICES), "a")
        self.assertEqual(spoken_answer("Yes to all.", {"y": "yes", "n": "no"}), "y")

    def test_anything_else_is_not_an_answer(self):
        for said in ("", "What is the capital of France?", "yesterday I went out", "nobody knows",
                     "yes but first tell me what the weather is like in the north of Spain"):
            self.assertIsNone(spoken_answer(said, SEARCH_CHOICES), said)

    def test_a_yes_in_a_full_sentence(self):
        for said in (
            "Yes, I do want you to look at both my email and calendar.",
            "Yes, I do want you to look in my email and in my calendar and tell me what you are finding that's important",
            "Yeah sure, go ahead and search for that, I would like to know",
            "Yes, you can look at all of my mail from the last week",
        ):
            self.assertEqual(spoken_answer(said, SEARCH_CHOICES), "y", said)  # never "a"
        for said in (
            "Yeah I was thinking about what we said on the garden yesterday",
            "Yes, I do want you to search, but leave out the part about my health",
            "Yes, I want you to look at the calendar first and not the mail",
            "OK so the next thing I want to talk about is the soup",
            "Yes, please " + "and so on " * 20,
        ):
            self.assertIsNone(spoken_answer(said, SEARCH_CHOICES), said)

    def test_a_short_yes_with_a_condition_is_not_a_yes(self):
        for said in ("Yes, but not the health part", "OK, except the last one", "Sure, search for owls instead"):
            self.assertIsNone(spoken_answer(said, SEARCH_CHOICES), said)
        self.assertEqual(spoken_answer("Yes, just this once", SEARCH_CHOICES), "y")

    def test_wider_approvals_cannot_be_given_by_voice(self):
        choices = {"y": "once", "s": "session", "p": "project", "g": "always", "n": "no"}
        for said in ("yes always", "yes everywhere", "yes for the whole project"):
            self.assertEqual(spoken_answer(said, choices), "y")

    def test_question_is_made_speakable(self):
        said = spoken_question("Allow this web search?\n  red fox diet\nIt will be sent to Fake (fake.example).", SEARCH_CHOICES)
        self.assertEqual(said, "Allow this web search? red fox diet. It will be sent to Fake (fake.example). Say yes, yes to all, or no.")
        said = spoken_question("Open this?\n  https://example.org/a/long/path?x=1", {"y": "yes", "n": "no"})
        self.assertEqual(said, "Open this? a page on example.org. Say yes or no.")

    def test_a_long_question_is_cut_short_and_says_so(self):
        topic = " ".join(f"word{n}" for n in range(200))
        question = f"Start research on this topic?\n  {topic}\nUp to 9 searches will be sent to X (x.example). The queries are written by the model."
        said = spoken_question(question, {"y": "yes", "n": "no"})
        self.assertIn("word0 word1", said)
        self.assertNotIn(f"word{voice.SPOKEN_WORDS} ", said)
        self.assertIn("Up to 9 searches will be sent to X (x.example).", said)
        self.assertTrue(said.endswith("and more. Up to 9 searches will be sent to X (x.example). Say yes or no, or details to hear all of it."))
        said = spoken_question(question, {"y": "yes", "n": "no"}, full=True)
        self.assertIn("word199", said)
        self.assertIn("written by the model", said)
        self.assertTrue(said.endswith("Say yes or no."))

    def test_asking_for_the_details(self):
        for said in ("Details.", "Yes, the details please", "Read it to me", "read the whole thing"):
            self.assertTrue(voice.wants_details(said), said)
        for said in ("Yes.", "No.", "no, skip the details", "tell me about the details of the Peace of Westphalia and why it mattered"):
            self.assertFalse(voice.wants_details(said), said)


class VoiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_server = HTTPServer(("127.0.0.1", 0), FakeModel)
        threading.Thread(target=cls.model_server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.model_server.shutdown()
        cls.model_server.server_close()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.store = Store(self.dir / "data")
        provider = Provider(name="fake", base_url=f"http://127.0.0.1:{self.model_server.server_port}/v1", model="m")
        self.app = VoiceApp(provider, "m", self.store)
        self.server = make_server(self.app, 0, TOKEN)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.app.shutdown, 0.1)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        FakeModel.script, FakeModel.requests = [], []
        FakeModel.side_replies, FakeModel.side_requests = [], []
        self.searched = []
        self.search_seconds = 0.0
        patch = mock.patch.object(voice.VoiceUI, "progress_after", 0.05)
        patch.start()
        self.addCleanup(patch.stop)

        def fake_search(backend, query, count=8, timeout=20):
            self.searched.append(query)
            time.sleep(self.search_seconds)
            return [{"title": "Foxes", "url": "https://example.org/fox", "snippet": "Foxes eat voles.", "date": ""}]

        for target, name, fake in ((search, "current", lambda: BACKEND), (search, "search", fake_search)):
            patch = mock.patch.object(target, name, fake)
            patch.start()
            self.addCleanup(patch.stop)

    def request(self, path, body=None, token=TOKEN, headers=None):
        headers = {"Authorization": f"Bearer {token}", **(headers or {})}
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method="POST" if data is not None else "GET", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read()

    def say(self, text, conversation=None, note=""):
        status, body = self.request("/turn", {"conversation": conversation, "text": text, "note": note})
        self.assertEqual(status, 200, body)
        return json.loads(body)

    def events(self, conversation, start=0, until=("end", "ask", "stopped", "error")):
        """Read events as a front end does: stop listening at a question or at the end of the reply."""
        req = urllib.request.Request(
            f"{self.base}/events?conversation={conversation}&from={start}", headers={"Authorization": f"Bearer {TOKEN}"}
        )
        found = []
        with urllib.request.urlopen(req, timeout=10) as resp:
            for line in resp:
                if line.strip():
                    found.append(json.loads(line))
                    if found[-1]["type"] in until:
                        break
        return found

    def finished(self, conversation):
        turn = self.app.turns[conversation]
        deadline = time.monotonic() + 5
        while not turn.done and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(turn.done)
        return self.store.load(conversation)

    def text(self, events):
        return "".join(e["text"] for e in events if e["type"] == "text")

    # ---- who may use it ----

    def test_refused_without_the_secret_or_from_a_web_page(self):
        self.assertEqual(self.request("/health", token="wrong")[0], 403)
        self.assertEqual(self.request("/turn", {"text": "hi"}, token="")[0], 403)
        self.assertEqual(self.request("/health", headers={"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(self.request("/health", headers={"Host": "evil.example"})[0], 403)
        status, body = self.request("/health")
        self.assertEqual((status, json.loads(body)["model"]), (200, "m"))

    def test_token_file_is_made_private_and_a_public_one_is_refused(self):
        path = self.dir / "conf" / "voice.token"
        token = read_token(path)
        self.assertGreaterEqual(len(token), 24)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(read_token(path), token)
        path.chmod(0o640)  # a group may share it: that is how the front end reads it
        self.assertEqual(read_token(path), token)
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            read_token(path)

    # ---- a spoken exchange ----

    def test_reply_is_streamed_and_saved_as_a_voice_conversation(self):
        FakeModel.script = [{"thinking": "hmm", "text": "Hello there."}]
        started = self.say("hi", note="Answer in one sentence.")
        self.assertEqual((started["from"], started["answered"]), (0, None))
        events = self.events(started["conversation"])
        self.assertEqual([e["n"] for e in events], list(range(len(events))))
        self.assertEqual(self.text(events), "Hello there.")
        self.assertEqual("".join(e["text"] for e in events if e["type"] == "thinking"), "hmm")
        self.assertEqual((events[-1]["type"], events[-1]["model"]), ("end", "m"))
        saved = self.finished(started["conversation"])
        self.assertEqual(saved["mode"], "voice")
        self.assertEqual([m["content"] for m in saved["messages"]], ["hi", "Hello there."])

    def test_voice_has_no_tools_for_files_commands_or_the_browser(self):
        FakeModel.script = ["ok"]
        started = self.say("hi", note="Answer in one sentence.")
        self.events(started["conversation"])
        request = FakeModel.requests[0]
        names = {t["function"]["name"] for t in request["tools"]}
        self.assertEqual(names, set(tools.VOICE_TOOLS))
        system = request["messages"][0]["content"]
        self.assertIn("heard, never read", system)
        self.assertIn("For this message:\nAnswer in one sentence.", system)
        # and a tool the model asks for anyway is refused
        FakeModel.script = [("run_command", {"command": "id"}), "I can't do that here."]
        self.events(self.say("run id", started["conversation"])["conversation"])
        saved = self.finished(started["conversation"])
        self.assertIn("unknown tool", saved["messages"][-2]["content"])

    def test_the_note_is_for_one_message_and_is_not_saved(self):
        FakeModel.script = ["one", "two"]
        cid = self.say("hi", note="Be brief.")["conversation"]
        self.events(cid)
        self.finished(cid)
        self.events(self.say("again", cid)["conversation"])
        self.assertNotIn("Be brief.", FakeModel.requests[1]["messages"][0]["content"])
        self.assertNotIn("Be brief.", json.dumps(self.finished(cid)))

    # ---- questions asked aloud ----

    def test_search_is_asked_aloud_and_yes_lets_it_run(self):
        FakeModel.script = [("web_search", {"query": "red fox diet"}), "Foxes eat voles."]
        cid = self.say("what do foxes eat, look it up")["conversation"]
        events = self.events(cid)
        self.search_seconds = 0.3
        self.assertEqual(events[-1]["type"], "ask")
        self.assertIn("red fox diet", events[-1]["spoken"])
        self.assertTrue(events[-1]["spoken"].endswith("Say yes, yes to all, or no."))
        self.assertEqual(self.searched, [])
        answered = self.say("Yes.", cid)
        self.assertEqual((answered["answered"], answered["conversation"]), ("y", cid))
        self.assertEqual(answered["from"], events[-1]["n"] + 1)
        rest = self.events(cid, answered["from"])
        self.assertEqual(self.searched, ["red fox diet"])
        # said once, while the search runs, and not before the question
        self.assertEqual([e for e in events if e["type"] == "progress"], [])
        self.assertEqual([e["text"] for e in rest if e["type"] == "progress"], ["Searching the web."])
        self.assertEqual(self.text(rest), "Foxes eat voles.")
        saved = self.finished(cid)
        self.assertEqual([m["role"] for m in saved["messages"]], ["user", "assistant", "tool", "assistant"])

    def test_what_else_was_said_with_a_yes_reaches_the_model(self):
        FakeModel.script = [("web_search", {"query": "red fox diet"}), "Voles.", ("web_search", {"query": "owls"}), "Mice."]
        cid = self.say("what do foxes eat")["conversation"]
        self.events(cid)
        said = "Yes, I do want you to search for that and tell me which one matters most"
        self.events(cid, self.say(said, cid)["from"])
        self.assertIn(said, self.finished(cid)["messages"][2]["content"])
        self.events(self.say("and owls?", cid)["conversation"])
        self.events(cid, self.say("yes", cid)["from"])
        self.assertNotIn("the user answered", self.finished(cid)["messages"][-2]["content"])

    def test_no_refuses_the_search_and_the_reply_goes_on(self):
        FakeModel.script = [("web_search", {"query": "red fox diet"}), "I did not search."]
        cid = self.say("what do foxes eat")["conversation"]
        self.events(cid)
        answered = self.say("No, don't.", cid)
        self.assertEqual(answered["answered"], "n")
        rest = self.events(cid, answered["from"])
        self.assertEqual(self.text(rest), "I did not search.")
        self.assertEqual(self.searched, [])
        time.sleep(0.15)  # longer than the wait before a tool's line is said
        self.assertNotIn("progress", [e["type"] for e in self.events(cid, 0, until=())])
        self.assertIn("did not allow", self.finished(cid)["messages"][2]["content"])

    def test_yes_to_all_covers_later_searches_in_the_conversation(self):
        FakeModel.script = [("web_search", {"query": "one"}), "First.", ("web_search", {"query": "two"}), "Second."]
        cid = self.say("search one")["conversation"]
        self.events(cid)
        self.events(cid, self.say("yes to all", cid)["from"])
        self.finished(cid)
        events = self.events(self.say("search two", cid)["conversation"])
        self.assertEqual(events[-1]["type"], "end")  # no question this time
        self.assertEqual(self.searched, ["one", "two"])

    def test_anything_but_an_answer_withdraws_the_question_and_is_a_new_message(self):
        FakeModel.script = [("web_search", {"query": "red fox diet"}), "Paris."]
        cid = self.say("what do foxes eat")["conversation"]
        self.events(cid)
        started = self.say("Actually, what is the capital of France?", cid)
        self.assertEqual((started["answered"], started["from"]), (None, 0))
        self.assertEqual(self.text(self.events(cid)), "Paris.")
        self.assertEqual(self.searched, [])
        contents = [m["content"] for m in self.finished(cid)["messages"]]
        self.assertEqual(
            contents,
            ["what do foxes eat", "", "Error: the user did not allow this search.", voice.WITHDRAWN,
             "Actually, what is the capital of France?", "Paris."],
        )

    def test_details_reads_the_whole_question_and_leaves_it_open(self):
        query = " ".join(f"fox{n}" for n in range(30))
        FakeModel.script = [("web_search", {"query": query}), "Foxes eat voles."]
        cid = self.say("what do foxes eat")["conversation"]
        asked = self.events(cid)[-1]
        self.assertNotIn("fox29", asked["spoken"])
        again = self.say("details", cid)
        self.assertEqual((again["answered"], again["conversation"]), (None, cid))
        asked = self.events(cid, again["from"])
        self.assertEqual([e["type"] for e in asked], ["ask"])
        self.assertIn("fox29", asked[0]["spoken"])
        self.assertEqual(self.searched, [])
        answered = self.say("yes", cid)
        self.assertEqual(answered["answered"], "y")
        self.assertEqual(self.text(self.events(cid, answered["from"])), "Foxes eat voles.")
        self.assertEqual(self.searched, [query])

    def test_a_question_left_too_long_is_not_answered_by_a_late_yes(self):
        FakeModel.script = [("web_search", {"query": "red fox diet"}), "Yes what?"]
        cid = self.say("what do foxes eat")["conversation"]
        self.events(cid)
        with mock.patch.object(voice, "QUESTION_SECONDS", -1):
            started = self.say("Yes.", cid)
        self.assertIsNone(started["answered"])
        self.events(cid)
        self.assertEqual(self.searched, [])

    def test_a_question_in_another_conversation_is_withdrawn_when_the_user_moves_on(self):
        FakeModel.script = [("web_search", {"query": "red fox diet"}), "Hello."]
        first = self.say("what do foxes eat")["conversation"]
        self.events(first)
        second = self.say("yes")["conversation"]  # a new conversation: not an answer to the first
        self.assertNotEqual(first, second)
        self.assertEqual(self.text(self.events(second)), "Hello.")
        self.finished(first)
        self.assertEqual(self.searched, [])

    # ---- interrupting ----

    def test_interrupted_reply_keeps_what_was_heard(self):
        FakeModel.script = [FakeModel.SILENT, "Sorry, go on."]
        cid = self.say("tell me a long story")["conversation"]
        self.events(cid, until=("thinking",))
        status, _ = self.request("/stop", {"conversation": cid, "heard": "Once upon a time."})
        self.assertEqual(status, 200)
        self.assertEqual(self.events(cid)[-1]["type"], "stopped")
        saved = self.finished(cid)
        self.assertEqual(
            [m["content"] for m in saved["messages"]],
            ["tell me a long story", f"Once upon a time. {voice.INTERRUPTED_HERE}"],
        )
        self.events(self.say("no, a short one", cid)["conversation"])
        sent = [m["content"] for m in FakeModel.requests[-1]["messages"][1:]]
        self.assertEqual(sent[1], f"Once upon a time. {voice.INTERRUPTED_HERE}")

    def test_speaking_over_a_reply_stops_it_and_starts_the_new_message(self):
        FakeModel.script = [FakeModel.SILENT, "Paris."]
        cid = self.say("tell me a long story")["conversation"]
        self.events(cid, until=("thinking",))
        started = self.say("what is the capital of France", cid)
        self.assertEqual(self.text(self.events(started["conversation"])), "Paris.")
        self.assertEqual(len(self.finished(cid)["messages"]), 4)

    # ---- research that comes back ----

    def finished_research(self, topic, report="Heat pumps work below freezing."):
        job = self.store.new_research(topic)
        job.update(status="done", report=report, finished=time.time())
        self.store.save_research(job)
        return job["id"]

    def test_research_started_by_voice_is_announced_when_back(self):
        started_topics = []

        def research_start(topic, provider_name, model, retry=None):
            started_topics.append(topic)
            return self.finished_research(topic)

        self.app.research_start = research_start
        FakeModel.script = [("start_research", {"topic": "heat pumps in the cold"}), "I've started the research.", "They work."]
        cid = self.say("research heat pumps in the cold")["conversation"]
        asked = self.events(cid)[-1]
        self.assertTrue(asked["spoken"].endswith("Say yes or no."))
        self.events(cid, self.say("yes", cid)["from"])
        saved = self.finished(cid)
        self.assertEqual(started_topics, ["heat pumps in the cold"])
        self.assertEqual(len(self.app._pending()), 1)
        self.assertIn("when it is back", saved["messages"][2]["content"])

        status, body = self.request("/announce", {"conversation": cid, "note": "Two to four sentences."})
        announced = json.loads(body)
        self.assertEqual((status, announced["started"]), (200, True))
        self.assertEqual(self.text(self.events(cid)), "They work.")
        told = FakeModel.requests[-1]["messages"][-1]["content"]
        self.assertTrue(told.startswith(voice.AUTOMATIC))
        self.assertIn("Heat pumps work below freezing.", told)
        self.assertIn("Two to four sentences.", FakeModel.requests[-1]["messages"][0]["content"])
        self.finished(cid)
        self.assertEqual(self.app._pending(), [])
        # told once only
        self.assertFalse(json.loads(self.request("/announce", {"conversation": cid})[1])["started"])

    def test_research_that_is_back_comes_with_the_users_next_message_in_any_conversation(self):
        running = self.store.new_research("still going")
        self.store.save_research(running)
        self.app.jobs[running["id"]] = threading.Event()  # being worked on here
        failed = self.store.new_research("tides")
        failed.update(status="failed", error="no search service")
        self.store.save_research(failed)
        self.app._set_pending([self.finished_research("heat pumps"), running["id"], failed["id"], "20200101-000000-dead"])
        FakeModel.script = ["Here is what it found, and the time is noon."]
        cid = self.say("what time is it")["conversation"]  # a new conversation, not the one that asked
        self.events(cid)
        told = FakeModel.requests[-1]["messages"][-1]["content"]
        self.assertIn("Heat pumps work below freezing.", told)
        self.assertIn('"tides" did not finish: no search service', told)
        self.assertTrue(told.endswith("The user now says:\n\nwhat time is it"))
        self.assertEqual(self.app._pending(), [running["id"]])
        self.finished(cid)

    def test_nothing_to_announce(self):
        FakeModel.script = ["hello"]
        cid = self.say("hi")["conversation"]
        self.events(cid)
        self.finished(cid)
        self.assertFalse(json.loads(self.request("/announce", {"conversation": cid})[1])["started"])
        self.assertEqual(self.request("/announce", {"conversation": "nosuch"})[0], 404)
        self.assertEqual(self.request("/announce", {"conversation": "../etc"})[0], 400)


if __name__ == "__main__":
    unittest.main()
