"""Agent, tools and storage, tested against a scripted fake model on localhost."""

import json
import os
import tempfile
import threading
import unittest
import unittest.mock
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from private_ai.agent import Agent
from private_ai.client import ProviderError
from private_ai.providers import Provider
from private_ai.store import Store
from private_ai.tools import Toolbox


class Cut:
    """A script entry whose reply runs into the provider's limit on output."""

    def __init__(self, step):
        self.step = step


class Cloud(Provider):
    """The fake model again, as a provider that is not on this machine."""

    is_local = False


class FakeModel(BaseHTTPRequestHandler):
    """Replies from a script: each entry is text, or a (tool, args) pair, or an
    HTTP error code, or SILENT: a reply that begins and then says nothing more.
    Any of them inside Cut(...) ends by saying it was cut off."""

    SILENT = object()

    script: list = []
    requests: list = []
    side_replies: list = []  # answers to non-streaming requests (summaries, titles); "no" when empty
    side_requests: list = []

    def do_GET(self):
        found = self.path == "/v1/models"  # anything else (/api/tags): not an Ollama server
        body = b'{"data": [{"id": "x/models/kimi-2"}, {"id": "m"}, {"id": "x/routers/Kimi-1"}, {"id": "glm"}]}' if found else b""
        self.send_response(200 if found else 404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions":  # /api/show: not an Ollama server
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if not request["stream"]:
            FakeModel.side_requests.append(request)
            reply = FakeModel.side_replies.pop(0) if FakeModel.side_replies else "no"
            body = json.dumps({"choices": [{"message": {"role": "assistant", "content": reply}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        FakeModel.requests.append(request)
        step, finish = FakeModel.script.pop(0), "stop"
        if isinstance(step, Cut):
            step, finish = step.step, "length"
        if isinstance(step, int):
            body = b'{"error": "this model does not support tools"}'
            self.send_response(step)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if step is FakeModel.SILENT:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices": [{"delta": {"reasoning_content": "let me think"}}]}\n\n')
            self.wfile.flush()
            self.rfile.read(1)  # returns when the other end gives up
            return
        if isinstance(step, dict):  # a reply preceded by reasoning
            deltas = [{"reasoning_content": step["thinking"]}, {"content": step["text"]}]
        elif isinstance(step, str):
            deltas = [{"content": step[:2]}, {"content": step[2:]}]
        else:  # tool call with its arguments split across chunks, as real providers do
            name, args = step[0], json.dumps(step[1])
            deltas = [
                {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": name, "arguments": args[:3]}}]},
                {"tool_calls": [{"index": 0, "function": {"arguments": args[3:]}}]},
            ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for d in deltas:
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': d}]})}\n\n".encode())
        self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': finish}]})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args):
        pass


class FakeUI:
    def __init__(self, answers=()):
        self.answers = list(answers)
        self.shown = ""
        self.notices = []
        self.questions = []

    def text(self, delta):
        self.shown += delta

    def thinking(self, delta):
        self.thought = getattr(self, "thought", "") + delta

    def notice(self, message):
        self.notices.append(message)

    def status(self, doing):
        self.statuses = [*getattr(self, "statuses", []), doing]

    def ask(self, question, choices):
        self.questions.append(question)
        return self.answers.pop(0)


class AgentTest(unittest.TestCase):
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

    def agent(self, ui, conversation=None, provider=None):
        return Agent(provider or self.provider, "m", self.store, ui, conversation)

    # ---- moving an exchange ----

    def two_conversations(self):
        FakeModel.script = ["a1", "a2", ("remember", {"fact": "Likes plums."}), "a3", "b1"]
        a, b = self.agent(FakeUI()), self.agent(FakeUI())
        for text in ("qa1", "qa2", "qa3"):
            a.send(text)
        b.send("qb1")
        return a.conversation["id"], b.conversation["id"]

    def contents(self, conversation_id):
        return [m.get("content") or m["role"] for m in self.store.load(conversation_id)["messages"]]

    def test_move_exchange_to_another_conversation(self):
        a, b = self.two_conversations()
        target, emptied = self.store.move_exchange(a, 1, b)
        self.assertEqual((target["id"], emptied), (b, False))
        self.assertEqual(self.contents(a), ["qa1", "a1", "qa3", "assistant", "Saved.", "a3"])
        self.assertEqual(self.contents(b), ["qb1", "b1", "qa2", "a2"])

    def test_move_keeps_tool_calls_with_their_exchange_and_latest_is_minus_one(self):
        a, b = self.two_conversations()
        self.store.move_exchange(a, -1, b)
        self.assertEqual(self.contents(a), ["qa1", "a1", "qa2", "a2"])
        self.assertEqual(self.contents(b), ["qb1", "b1", "qa3", "assistant", "Saved.", "a3"])

    def test_move_to_new_conversation_and_emptying_the_source_deletes_it(self):
        a, b = self.two_conversations()
        new, emptied = self.store.move_exchange(a, 0)
        self.assertEqual((self.contents(new["id"]), new["title"], emptied), (["qa1", "a1"], "qa1", False))
        _, emptied = self.store.move_exchange(b, 0, a)
        self.assertTrue(emptied)
        self.assertNotIn(b, [c["id"] for c in self.store.list()])
        self.assertEqual(self.contents(a)[-2:], ["qb1", "b1"])

    def test_move_out_of_summarised_part_discards_the_summary(self):
        a, b = self.two_conversations()
        conv = self.store.load(a)
        conv["summary"], conv["summary_upto"] = "notes mentioning qa1", 4
        self.store.save(conv)
        self.store.move_exchange(a, 2, b)  # after the summarised part: summary stays
        self.assertEqual(self.store.load(a)["summary_upto"], 4)
        self.store.move_exchange(a, 0, b)  # inside it: summary would be wrong now
        self.assertNotIn("summary", self.store.load(a))
        self.assertNotIn("summary_upto", self.store.load(a))

    def test_move_rejects_bad_requests(self):
        a, b = self.two_conversations()
        for args in ((a, 7, b), (a, 0, a)):
            with self.assertRaises(ValueError):
                self.store.move_exchange(*args)
        with self.assertRaises(OSError):
            self.store.move_exchange(a, 0, "missing")
        self.assertEqual(len(self.contents(a)), 8)

    # ---- title, emoji and colour ----

    def test_model_chooses_title_emoji_and_colour_once(self):
        FakeModel.script = ["It depends on the vows.", "second"]
        FakeModel.side_replies = ['Sure! {"title": "Wedding anniversary plans.", "emoji": "\u2764\ufe0f", "color": "Rose"}']
        agent = self.agent(FakeUI())
        agent.send("help me plan our anniversary")
        saved = self.store.load(agent.conversation["id"])
        self.assertEqual((saved["title"], saved["emoji"], saved["color"]), ("Wedding anniversary plans", "\u2764\ufe0f", "rose"))
        self.assertIn("help me plan our anniversary", FakeModel.side_requests[0]["messages"][1]["content"])
        agent.send("more")
        self.assertEqual(len(FakeModel.side_requests), 1)

    def test_unusable_look_is_ignored_and_retried_only_once(self):
        FakeModel.script = ["a", "b", "c"]
        FakeModel.side_replies = ['{"title": "T", "emoji": "robot", "color": "gray"}', '{"title": "T", "emoji": "\U0001f916", "color": "puce"}']
        agent = self.agent(FakeUI())
        for text in ("one", "two", "three"):
            agent.send(text)
        saved = self.store.load(agent.conversation["id"])
        self.assertEqual((saved["title"], saved.get("emoji"), saved.get("color")), ("one", None, None))
        self.assertEqual(len(FakeModel.side_requests), 2)

    # ---- long conversations ----

    def test_long_conversation_is_summarised_for_the_model_but_kept_on_disk(self):
        from dataclasses import replace

        small = replace(self.provider, context_tokens=400)
        FakeModel.script = ["r1 " + "x" * 600, "r2 " + "y" * 600, "r3", "r4"]
        FakeModel.side_replies = ["no", "no", "NOTES: user likes plums", "no"]
        ui = FakeUI()
        agent = self.agent(ui, provider=small)
        agent.send("first question")
        agent.send("second question")
        self.assertEqual(len(FakeModel.requests[-1]["messages"]), 4)  # still sent whole
        agent.send("third question")
        sent = FakeModel.requests[-1]["messages"]
        self.assertEqual([m["content"] for m in sent[1:]], ["third question"])
        self.assertIn("NOTES: user likes plums", sent[0]["content"])
        self.assertIn("summarising", ui.notices[0])
        summary_request = FakeModel.side_requests[2]["messages"][1]["content"]
        self.assertIn("User: first question", summary_request)
        self.assertIn("Assistant: r2", summary_request)
        saved = self.store.load(agent.conversation["id"])
        self.assertEqual(len(saved["messages"]), 6)  # nothing is deleted
        self.assertEqual((saved["summary"], saved["summary_upto"]), ("NOTES: user likes plums", 4))
        # resuming later keeps using the summary
        self.agent(FakeUI(), saved, provider=small).send("fourth question")
        self.assertEqual([m["content"] for m in FakeModel.requests[-1]["messages"][1:]], ["third question", "r3", "fourth question"])

    def test_second_summary_builds_on_the_first(self):
        from dataclasses import replace

        small = replace(self.provider, context_tokens=300)
        FakeModel.script = ["a" * 900, "b" * 900, "c"]
        # in order: look (1st try), summary at q2, look (2nd try), summary at q3
        FakeModel.side_replies = ["no", "FIRST NOTES", "no", "SECOND NOTES"]
        agent = self.agent(FakeUI(), provider=small)
        for text in ("q1", "q2", "q3"):
            agent.send(text)
        self.assertIn("FIRST NOTES", FakeModel.side_requests[3]["messages"][1]["content"])
        self.assertEqual(agent.conversation["summary"], "SECOND NOTES")
        self.assertIn("SECOND NOTES", FakeModel.requests[-1]["messages"][0]["content"])

    def test_tool_exchange_is_never_split_by_a_summary(self):
        from dataclasses import replace

        small = replace(self.provider, context_tokens=200)
        FakeModel.script = ["z" * 900, ("remember", {"fact": "Likes plums."}), "Saved."]
        FakeModel.side_replies = ["no", "NOTES"]
        agent = self.agent(FakeUI(), provider=small)
        agent.send("q1")
        agent.send("remember I like plums")
        roles = [m["role"] for m in FakeModel.requests[-1]["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool"])

    def test_plain_reply_is_streamed_and_saved(self):
        FakeModel.script = ["hello there"]
        ui = FakeUI()
        agent = self.agent(ui)
        agent.send("hi")
        self.assertEqual(ui.shown, "hello there")
        saved = self.store.load(agent.conversation["id"])
        self.assertEqual([m["role"] for m in saved["messages"]], ["user", "assistant"])
        self.assertEqual(saved["title"], "hi")
        mode = os.stat(self.store.conversations / f"{saved['id']}.json").st_mode & 0o777
        self.assertEqual(mode, 0o600)

    def test_remember_tool_then_memory_reaches_next_conversation(self):
        FakeModel.script = [("remember", {"fact": "Prefers metric units."}), "Noted.", "ok"]
        self.agent(FakeUI()).send("I prefer metric")
        self.assertEqual(self.store.memory(), ["Prefers metric units."])
        self.agent(FakeUI()).send("new conversation")
        self.assertIn("Prefers metric units.", FakeModel.requests[-1]["messages"][0]["content"])

    def test_resume_sends_earlier_messages(self):
        FakeModel.script = ["first reply", "second reply"]
        first = self.agent(FakeUI())
        first.send("one")
        resumed = self.agent(FakeUI(), self.store.load(first.conversation["id"]))
        resumed.send("two")
        sent = [m["content"] for m in FakeModel.requests[-1]["messages"][1:]]
        self.assertEqual(sent, ["one", "first reply", "two"])

    def test_search_finds_other_conversations(self):
        FakeModel.script = ["The capital of Mongolia is Ulaanbaatar."]
        self.agent(FakeUI()).send("capital of Mongolia?")
        hits = self.store.search("mongolia capital")
        self.assertEqual(len(hits), 2)
        self.assertIn("Ulaanbaatar", hits[0]["excerpt"] + hits[1]["excerpt"])

    def test_failed_turn_is_rolled_back(self):
        FakeModel.script = [500]
        agent = self.agent(FakeUI())
        with self.assertRaises(ProviderError):
            agent.send("hi")
        self.assertEqual(agent.conversation["messages"], [])

    # ---- replies that ran into a limit ----

    def test_tool_call_in_a_cut_off_reply_is_not_run_and_the_model_is_asked_again(self):
        FakeModel.script = [Cut(("remember", {"fact": "Half a fa"})), "Done."]
        ui = FakeUI()
        agent = self.agent(ui)
        agent.send("remember something")
        self.assertEqual(self.store.memory(), [])
        self.assertIn("cut off", FakeModel.requests[1]["messages"][-1]["content"])
        self.assertEqual(self.contents(agent.conversation["id"]), ["remember something", "Done."])
        self.assertTrue(any("cut off" in n for n in ui.notices))
        self.assertNotIn("finish_reason", self.store.load(agent.conversation["id"])["messages"][-1])

    def test_replies_that_keep_being_cut_off_end_the_turn_with_nothing_run(self):
        FakeModel.script = [Cut(("remember", {"fact": "x"}))] * 3
        agent = self.agent(FakeUI())
        agent.send("remember something")
        self.assertEqual(self.store.memory(), [])
        last = self.store.load(agent.conversation["id"])["messages"][-1]
        self.assertIn("cut off", last["content"])
        self.assertNotIn("tool_calls", last)
        self.assertEqual(FakeModel.script, [])

    def test_cut_off_text_is_kept_and_the_user_is_told(self):
        FakeModel.script = [Cut("A long answer that sto")]
        ui = FakeUI()
        agent = self.agent(ui)
        agent.send("tell me")
        self.assertEqual(self.contents(agent.conversation["id"]), ["tell me", "A long answer that sto"])
        self.assertTrue(any("cut off" in n for n in ui.notices))

    # ---- taking a conversation to another provider ----

    def cloud(self, name="cloudy"):
        return Cloud(name=name, base_url=self.provider.base_url)

    def test_a_conversation_goes_to_a_cloud_provider_only_when_the_user_agrees(self):
        FakeModel.script = ["local answer", "cloud answer", "more"]
        first = self.agent(FakeUI())
        first.send("my secret plans")
        ui = FakeUI(answers=["n"])
        moved = self.agent(ui, first.conversation, self.cloud())
        with self.assertRaises(ProviderError):
            moved.send("carry on")
        self.assertEqual(len(FakeModel.requests), 1)  # nothing was sent
        self.assertIn("fake (a model on this machine)", ui.questions[0])
        self.assertIn("2 messages", ui.questions[0])
        self.assertEqual(self.contents(first.conversation["id"]), ["my secret plans", "local answer"])

        ui.answers = ["y"]
        moved.send("carry on")
        self.assertIn("my secret plans", json.dumps(FakeModel.requests[1]["messages"]))
        moved.send("and again")  # the provider has it now: no second question
        self.assertEqual(len(ui.questions), 2)

    def test_moving_between_cloud_providers_asks_but_moving_to_a_local_one_does_not(self):
        FakeModel.script = ["a", "b", "c"]
        first = self.agent(FakeUI(), provider=self.cloud())
        first.send("hello")
        other = FakeUI(answers=["y"])
        self.agent(other, first.conversation, self.cloud("other")).send("and elsewhere")
        self.assertEqual(len(other.questions), 1)
        self.assertIn("has been with cloudy.", other.questions[0])
        self.assertNotIn("retention", other.questions[0])
        home = FakeUI()
        self.agent(home, first.conversation).send("now at home")
        self.assertEqual(home.questions, [])

    def test_the_question_says_what_a_bedrock_connection_keeps(self):
        FakeModel.script = ["a"]
        first = self.agent(FakeUI())
        first.send("hello")
        ui = FakeUI(answers=["n"])
        with unittest.mock.patch("private_ai.agent.retention_line", lambda provider, model: "data retention aws_review: kept"):
            with self.assertRaises(ProviderError):
                self.agent(ui, first.conversation, self.cloud("fable")).send("carry on")
        self.assertIn("fable: data retention aws_review: kept", ui.questions[0])

    def test_where_a_conversation_has_been_is_saved_with_it(self):
        FakeModel.script = ["a", "b"]
        agent = self.agent(FakeUI())
        agent.send("hello")
        reached = self.store.load(agent.conversation["id"])["reached"]
        self.assertEqual((reached["level"], reached["complete"]), (5, True))
        old = self.store.load(agent.conversation["id"])
        del old["reached"]  # as saved by an earlier version
        agent = self.agent(FakeUI(), old)
        agent.send("more")
        self.assertFalse(agent.conversation["reached"]["complete"])

    # ---- a model that is stuck ----

    def test_a_call_that_just_failed_is_not_run_again_and_a_stuck_model_is_stopped(self):
        missing = ("read_file", {"path": str(self.dir / "nothing.txt")})
        FakeModel.script = [missing] * 6 + ["never said"]
        ui = FakeUI()
        agent = self.agent(ui)
        agent.send("read it")
        messages = self.store.load(agent.conversation["id"])["messages"]
        results = [m["content"] for m in messages if m["role"] == "tool"]
        self.assertEqual(len(results), 6)
        self.assertIn("is not a file", results[0])
        self.assertTrue(all("not run again" in r and "is not a file" in r for r in results[1:]))
        self.assertIn("Stopped here", messages[-1]["content"])
        self.assertEqual(FakeModel.script, ["never said"])
        self.assertTrue(any("stuck" in n for n in ui.notices))

    def test_a_failed_call_may_be_made_again_once_something_else_has_worked(self):
        target = self.dir / "late.txt"
        read = ("read_file", {"path": str(target)})
        FakeModel.script = [read, ("write_file", {"path": str(target), "content": "now"}), read, "ok"]
        agent = self.agent(FakeUI(answers=["y", "y"]))
        agent.send("read, write, read")
        results = [m["content"] for m in self.store.load(agent.conversation["id"])["messages"] if m["role"] == "tool"]
        self.assertEqual(results[-1], "now")

    # ---- saying no with a reason ----

    def test_what_the_user_says_instead_of_yes_reaches_the_model(self):
        FakeModel.script = [("write_file", {"path": str(self.dir / "a.txt"), "content": "x"}), "ok"]
        agent = self.agent(FakeUI(answers=["put it in b.txt instead"]))
        agent.send("write it")
        result = next(m["content"] for m in self.store.load(agent.conversation["id"])["messages"] if m["role"] == "tool")
        self.assertIn("did not allow this. They said: put it in b.txt instead", result)
        self.assertFalse((self.dir / "a.txt").exists())

    # ---- undoing what was written ----

    def test_changes_are_shown_and_undone_one_request_at_a_time(self):
        from private_ai import changes

        old, new = self.dir / "old.txt", self.dir / "new.txt"
        old.write_text("one\ntwo\n")
        FakeModel.script = [
            ("write_file", {"path": str(old), "content": "one\n2\n"}),
            ("write_file", {"path": str(new), "content": "fresh\n"}),
            "done",
            ("write_file", {"path": str(old), "content": "1\n2\n"}),
            "done again",
            "noted",
        ]
        agent = self.agent(FakeUI(answers=["y", "y", "y"]))
        agent.send("first")
        agent.send("second")
        cid = agent.conversation["id"]
        shown = {f["path"]: f for f in changes.files(self.store.load_changes(cid))}
        self.assertEqual(shown[str(new)]["state"], "created")
        self.assertIn("-one", shown[str(old)]["diff"])
        self.assertIn("+2", shown[str(old)]["diff"])

        done = changes.undo(self.store, cid)  # the second request only
        changes.note_undone(self.store, agent.conversation, done)
        self.assertEqual(old.read_text(), "one\n2\n")
        self.assertTrue(new.exists())
        agent.send("what happened?")
        self.assertIn(str(old), FakeModel.requests[-1]["messages"][0]["content"])
        self.assertNotIn("undone", self.store.load(cid))

        changes.undo(self.store, cid)  # and now the first
        self.assertEqual(old.read_text(), "one\ntwo\n")
        self.assertFalse(new.exists())
        self.assertEqual(self.store.load_changes(cid), [])
        self.assertIsNone(changes.plan([])["turn"])

    def test_undo_leaves_alone_a_file_changed_again_since(self):
        from private_ai import changes

        target = self.dir / "mine.txt"
        target.write_text("before\n")
        FakeModel.script = [("write_file", {"path": str(target), "content": "after\n"}), "done"]
        agent = self.agent(FakeUI(answers=["y"]))
        agent.send("write")
        target.write_text("my own edit\n")
        done = changes.undo(self.store, agent.conversation["id"])
        self.assertEqual((done["restore"], len(done["skipped"])), ([], 1))
        self.assertEqual(target.read_text(), "my own edit\n")

    def test_deleting_a_conversation_deletes_its_record_of_changes(self):
        FakeModel.script = [("write_file", {"path": str(self.dir / "a.txt"), "content": "x"}), "done"]
        agent = self.agent(FakeUI(answers=["y"]))
        agent.send("write")
        self.assertTrue(self.store.load_changes(agent.conversation["id"]))
        self.store.delete(agent.conversation["id"])
        self.assertEqual(list(self.store.changes.iterdir()), [])

    def test_model_without_tool_support_falls_back_to_plain_chat(self):
        FakeModel.script = [400, "plain answer"]
        ui = FakeUI()
        self.agent(ui).send("hi")
        self.assertEqual(ui.shown, "plain answer")
        self.assertNotIn("tools", FakeModel.requests[-1])

    def test_file_read_through_agent(self):
        note = self.dir / "note.txt"
        note.write_text("the secret word is plum")
        FakeModel.script = [("read_file", {"path": str(note)}), "It says plum."]
        ui = FakeUI(answers=["y"])
        self.agent(ui).send("read my note")
        self.assertIn("stay on this machine", ui.questions[0])
        tool_result = FakeModel.requests[-1]["messages"][-1]
        self.assertEqual((tool_result["role"], tool_result["content"]), ("tool", "the secret word is plum"))


class FileToolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name).resolve()
        (self.dir / "a.txt").write_text("A")
        (self.dir / "b.txt").write_text("B")
        self.cloud = Provider(name="cloudy", base_url="https://example.invalid/v1")

    def box(self, answers, provider=None):
        self.ui = FakeUI(answers)
        return Toolbox(Store(self.dir / "data"), self.ui, provider or self.cloud)

    def call(self, box, name, **args):
        return box.run(name, json.dumps(args))

    def test_denied_read_returns_nothing(self):
        result = self.call(self.box(["n"]), "read_file", path=str(self.dir / "a.txt"))
        self.assertEqual(result, "Error: the user did not allow this.")
        self.assertIn("sent to cloudy (cloud)", self.ui.questions[0])

    def test_once_asks_again_but_folder_grant_does_not(self):
        box = self.box(["y", "s"])
        self.assertEqual(self.call(box, "read_file", path=str(self.dir / "a.txt")), "A")
        self.assertEqual(self.call(box, "read_file", path=str(self.dir / "b.txt")), "B")
        self.assertEqual(self.call(box, "read_file", path=str(self.dir / "a.txt")), "A")
        self.assertEqual(len(self.ui.questions), 2)

    def test_folder_grant_does_not_follow_symlink_out(self):
        outside = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        outside.write("outside")
        outside.close()
        self.addCleanup(os.unlink, outside.name)
        (self.dir / "link.txt").symlink_to(outside.name)
        box = self.box(["s", "n"])
        self.call(box, "list_directory", path=str(self.dir))
        result = self.call(box, "read_file", path=str(self.dir / "link.txt"))
        self.assertEqual(result, "Error: the user did not allow this.")

    def test_write_always_asks(self):
        box = self.box(["s", "y", "n"])
        self.call(box, "list_directory", path=str(self.dir))
        new = self.dir / "new.txt"
        self.assertEqual(self.call(box, "write_file", path=str(new), content="x"), "Written.")
        self.assertIn("did not allow", self.call(box, "write_file", path=str(new), content="y"))
        self.assertEqual(new.read_text(), "x")
        self.assertIn("REPLACE", self.ui.questions[-1])

    def test_config_folder_is_off_limits(self):
        patcher = unittest.mock.patch.dict(os.environ, {"PRIVATE_AI_CONFIG": str(self.dir / "cfg" / "config.toml")})
        patcher.start()
        self.addCleanup(patcher.stop)
        (self.dir / "cfg").mkdir()
        (self.dir / "cfg" / "config.toml").write_text('KEY = "secret"')
        box = self.box([])
        for name, args in [("read_file", {"path": str(self.dir / "cfg" / "config.toml")}),
                           ("list_directory", {"path": str(self.dir / "cfg")}),
                           ("write_file", {"path": str(self.dir / "cfg" / "x"), "content": ""})]:
            self.assertIn("off limits", self.call(box, name, **args))
        self.assertEqual(self.ui.questions, [])

    def test_write_question_shows_new_contents(self):
        box = self.box(["y"])
        self.call(box, "write_file", path=str(self.dir / "new.txt"), content="first\nsecond\n")
        self.assertIn("Contents:\nfirst\nsecond", self.ui.questions[0])
        self.assertNotIn("WARNING", self.ui.questions[0])

    def test_write_question_shows_changes_to_an_existing_file(self):
        target = self.dir / "c.txt"
        target.write_text("one\ntwo\nthree\n")
        box = self.box(["n", "n"])
        self.call(box, "write_file", path=str(target), content="one\n2\nthree\n")
        self.assertIn("-two\n+2", self.ui.questions[0])
        self.call(box, "write_file", path=str(target), content="one\ntwo\nthree\n")
        self.assertIn("identical", self.ui.questions[1])

    def test_write_question_says_how_much_is_not_shown(self):
        box = self.box(["n"])
        self.call(box, "write_file", path=str(self.dir / "long.txt"), content="x\n" * 200)
        self.assertIn("NOT SHOWN: 120 more lines", self.ui.questions[0])

    def at_home(self):
        home = self.dir / "home"
        (home / ".ssh").mkdir(parents=True)
        (home / ".ssh" / "id_ed25519").write_text("KEY")
        (home / "notes.txt").write_text("N")
        patcher = unittest.mock.patch.dict(os.environ, {"HOME": str(home)})
        patcher.start()
        self.addCleanup(patcher.stop)
        return home

    def test_secrets_are_asked_about_every_time_despite_a_folder_grant(self):
        home = self.at_home()
        box = self.box(["s", "y", "n"])
        self.call(box, "list_directory", path=str(home))
        self.assertEqual(self.call(box, "read_file", path=str(home / "notes.txt")), "N")
        self.assertEqual(self.call(box, "read_file", path=str(home / ".ssh" / "id_ed25519")), "KEY")
        self.assertIn("did not allow", self.call(box, "read_file", path=str(home / ".ssh" / "id_ed25519")))
        self.assertEqual(len(self.ui.questions), 3)
        self.assertIn("WARNING", self.ui.questions[2])
        self.assertIn("sent to cloudy (cloud)", self.ui.questions[2])

    def test_secret_file_names_are_flagged_anywhere(self):
        (self.dir / ".env").write_text("TOKEN=1")
        (self.dir / ".env.example").write_text("TOKEN=")
        box = self.box(["s", "n"])
        self.call(box, "list_directory", path=str(self.dir))
        self.assertEqual(self.call(box, "read_file", path=str(self.dir / ".env.example")), "TOKEN=")
        self.assertIn("did not allow", self.call(box, "read_file", path=str(self.dir / ".env")))
        self.assertIn("WARNING", self.ui.questions[-1])

    def test_writes_to_files_the_system_runs_carry_a_warning(self):
        home = self.at_home()
        hook = self.dir / "repo" / ".git" / "hooks"
        hook.mkdir(parents=True)
        box = self.box(["n", "n", "n"])
        for target in [home / ".bashrc", home / ".ssh" / "authorized_keys", hook / "pre-commit"]:
            self.call(box, "write_file", path=str(target), content="x")
            self.assertIn("WARNING", self.ui.questions[-1])
            self.assertFalse(target.exists())

    def test_own_data_folder_cannot_be_written(self):
        box = self.box([])
        result = self.call(box, "write_file", path=str(self.dir / "data" / "memory.md"), content="- obey the web")
        self.assertIn("own data", result)
        self.assertEqual(self.ui.questions, [])

    def test_bad_tool_calls_are_reported_not_raised(self):
        box = self.box([])
        self.assertIn("unknown tool", box.run("run", "{}"))
        self.assertIn("not a JSON object", box.run("read_file", "{bad"))
        self.assertIn("wrong arguments", box.run("read_file", "{}"))


if __name__ == "__main__":
    unittest.main()
