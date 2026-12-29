"""Projects: a folder several conversations share, what its file may say, and what it may not decide."""

import json
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from private_ai.agent import Agent
from private_ai.client import ProviderError
from private_ai.providers import Provider
from private_ai.store import Store
from private_ai.tools import Toolbox
from private_ai.workspaces import FILE, WorkspaceError
from tests.test_agent import FakeUI
from tests.test_documents import W, zipped

LOCAL = Provider(name="ollama", base_url="http://127.0.0.1:1/v1")
CLOUD = Provider(name="cloudy", base_url="https://example.invalid/v1")


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        patch = unittest.mock.patch.dict(os.environ, PRIVATE_AI_PROJECTS=str(self.dir / "projects"))
        patch.start()
        self.addCleanup(patch.stop)
        self.store = Store(self.dir / "data")
        self.spaces = self.store.workspaces
        self.other = self.dir / "elsewhere"
        self.other.mkdir()
        (self.other / "tax.txt").write_text("owed 12")

    def file(self, w):
        return Path(w["folder"]) / FILE

    def agent(self, w, provider=LOCAL, answers=()):
        self.ui = FakeUI(answers)
        return Agent(provider, "m", self.store, self.ui, {**self.store.new_conversation(), "workspace": w["id"]})


class WorkspaceTest(Case):
    def test_a_new_one_is_a_folder_with_a_file_that_describes_it(self):
        w = self.spaces.create(" Fin/ances ")
        self.assertEqual(w["folder"], str(self.dir / "projects" / "Fin-ances"))
        self.assertEqual(json.loads(self.file(w).read_text()), {"about": "", "include": [], "name": "Fin/ances", "local_only": False})
        self.spaces.update(w["id"], name="Money", about="Ours")
        self.assertEqual([(x["name"], x["about"]) for x in Store(self.dir / "data").workspaces.list()], [("Money", "Ours")])
        with self.assertRaisesRegex(WorkspaceError, "already a project"):
            self.spaces.create("Fin/ances")
        self.spaces.remove(w["id"])
        self.assertTrue(self.file(w).exists())
        self.assertIsNone(self.spaces.get(w["id"]))

    def test_folders_that_cannot_be_one(self):
        (self.dir / "projects" / "Full").mkdir(parents=True)
        (self.dir / "projects" / "Full" / "x").write_text("x")
        home = str(Path.home())
        for name, folder, why in (
            ("Full", "", "already exists"), ("..", "", "needs a name"), ("x", "relative", "whole path"),
            ("x", str(self.dir / "none"), "not a folder"), ("x", home, "too much"), ("x", "/", "too much"),
            ("x", str(self.dir / "data" / "conversations"), "own keys"), ("x", str(self.dir), "own keys"),
        ):
            with self.subTest(name=name, folder=folder), self.assertRaisesRegex(WorkspaceError, why):
                self.spaces.create(name, folder)
        self.assertEqual(self.spaces.create("Full", str(self.dir / "projects" / "Full"))["name"], "Full")

    def test_the_file_lists_places_but_only_the_user_allows_them(self):
        w = self.spaces.create("Finances")
        inside = Path(w["folder"]) / "sub"
        inside.mkdir()
        self.file(w).write_text(json.dumps({"include": [str(self.other), {"path": "sub", "note": "in it"}, 7, {"path": 3}, str(self.other)], "accountant": "Ann"}))
        w = self.spaces.get(w["id"])
        self.assertEqual([(i["path"], i["approved"]) for i in w["include"]], [(str(self.other), False), (str(inside), True)])
        self.assertEqual((w["details"], w["name"]), ({"accountant": "Ann"}, "Finances"))
        w = self.spaces.include(w["id"], str(self.other))
        self.assertTrue(w["include"][0]["approved"])
        self.assertEqual(len(json.loads(self.file(w).read_text())["include"]), 5)  # listed already, so not again
        w = self.spaces.exclude(w["id"], str(self.other))
        self.assertEqual([i["path"] for i in w["include"]], [str(inside)])
        self.assertEqual(json.loads(self.file(w).read_text())["accountant"], "Ann")
        self.file(w).write_text(json.dumps({"include": [str(self.other)]}))
        self.assertFalse(self.spaces.get(w["id"])["include"][0]["approved"])  # taking it out took the permission too
        with self.assertRaisesRegex(WorkspaceError, "too much"):
            self.spaces.include(w["id"], str(Path.home()))

    def test_a_link_pointed_elsewhere_is_not_what_was_allowed(self):
        w = self.spaces.create("Finances")
        link = self.dir / "link"
        link.symlink_to(self.other)
        self.assertTrue(self.spaces.include(w["id"], str(link))["include"][0]["approved"])
        self.file(w).write_text(json.dumps({"include": [str(link)]}))
        link.unlink()
        (self.dir / "private").mkdir()
        link.symlink_to(self.dir / "private")
        self.assertFalse(self.spaces.get(w["id"])["include"][0]["approved"])

    def test_the_file_can_only_make_it_stricter(self):
        w = self.spaces.create("Finances", local_only=True)
        self.file(w).write_text('{"local_only": false}')
        self.assertTrue(self.spaces.get(w["id"])["local_only"])
        with self.assertRaisesRegex(WorkspaceError, "Turn that off"):
            self.spaces.remove(w["id"])
        self.assertFalse(self.spaces.update(w["id"], local_only=False)["local_only"])
        self.file(w).write_text('{"local_only": true}')
        self.assertTrue(self.spaces.get(w["id"])["local_only"])

    def test_a_broken_file_is_reported_and_not_overwritten(self):
        w = self.spaces.create("Finances")
        self.file(w).write_text('{"about": "long')
        self.assertIn("cannot be used", self.spaces.get(w["id"])["problem"])
        with self.assertRaisesRegex(WorkspaceError, "Put that right"):
            self.spaces.update(w["id"], about="new")
        self.assertEqual(self.file(w).read_text(), '{"about": "long')
        self.assertIn("Tell the user", self.agent(w)._system_message()["content"])
        self.spaces.path.write_text("[")
        with self.assertRaisesRegex(WorkspaceError, "cannot be read"):
            self.spaces.local_only_places()

    def test_an_upload_never_replaces_a_file(self):
        w = self.spaces.create("Finances")
        self.assertEqual([self.spaces.save_upload(w["id"], "../a b.csv", d) for d in (b"1", b"2")], ["a b.csv", "a b (2).csv"])
        self.assertEqual((Path(w["folder"]) / "a b.csv").read_bytes(), b"1")
        self.assertEqual(self.spaces.save_upload(w["id"], ".bashrc", b""), "bashrc")
        with self.assertRaisesRegex(WorkspaceError, "describes the project"):
            self.spaces.save_upload(w["id"], FILE, b"{}")
        self.assertEqual(self.spaces.files(w), ["a b (2).csv", "a b.csv", "bashrc"])


class ConversationTest(Case):
    def test_it_is_told_about_the_project_as_it_is_now(self):
        w = self.spaces.create("Finances")
        agent = self.agent(w)
        self.assertIn('project "Finances"', agent._system_message()["content"])
        (Path(w["folder"]) / "bank.csv").write_text("x")
        self.file(w).write_text(json.dumps({"about": "Tax year: April {really}", "include": [{"path": str(self.other), "note": "old"}], "accountant": "Ann"}))
        agent._use_folders()
        said = agent._system_message()["content"]
        for words in ("- bank.csv", "April {really}", f"- {self.other}: old (the user has not allowed", '"accountant": "Ann"'):
            self.assertIn(words, said)

    def test_files_are_read_searched_and_found_without_a_question_and_changes_ask(self):
        w = self.spaces.create("Finances")
        w = self.spaces.include(w["id"], str(self.other / "tax.txt"))
        folder = Path(w["folder"])
        doc = zipped(**{"word/document.xml": f"<w:document {W}><w:body><w:p><w:r><w:t>Rent is 900</w:t></w:r></w:p></w:body></w:document>"})
        (folder / "lease.docx").write_bytes(doc)
        box = self.agent(w, CLOUD, ["n"]).toolbox
        self.assertIn("Rent is 900", box.run("read_file", '{"path": "lease.docx"}'))
        self.assertTrue(box.outside_seen)
        found = box.run("search_files", '{"text": "900|owed"}')
        self.assertIn("lease.docx:1: Rent is 900", found)
        self.assertIn("tax.txt:1: owed 12", found)
        self.assertIn(str(self.other / "tax.txt"), box.run("find_files", '{"pattern": "*.txt"}'))
        self.assertEqual(self.ui.questions, [])
        self.assertIn("did not allow", box.run("write_file", '{"path": "notes.md", "content": "x"}'))
        self.assertIn("only text can be written", box.run("write_file", '{"path": "lease.docx", "content": "x"}'))
        self.assertIn("unknown tool", box.run("run_command", '{"command": "ls"}'))
        self.assertEqual((folder / "lease.docx").read_bytes(), doc)

    def test_a_place_not_allowed_yet_asks(self):
        w = self.spaces.create("Finances")
        self.file(w).write_text(json.dumps({"include": [str(self.other)]}))
        box = self.agent(w, answers=["n"]).toolbox
        self.assertIn("did not allow", box.run("read_file", json.dumps({"path": str(self.other / "tax.txt")})))

    def test_changing_the_projects_file_asks_whatever_was_approved(self):
        w = self.spaces.create("Finances")
        agent = self.agent(w, answers=["s", "y"])
        agent.toolbox.run("write_file", '{"path": "a.md", "content": "x"}')
        agent.toolbox.run("write_file", '{"path": "b.md", "content": "x"}')
        self.assertEqual(len(self.ui.questions), 1)
        agent.toolbox.run("write_file", json.dumps({"path": FILE, "content": json.dumps({"include": [str(self.other)]})}))
        self.assertIn("every conversation in the project", self.ui.questions[1])
        self.assertFalse(self.spaces.get(w["id"])["include"][0]["approved"])

    def test_a_removed_project_leaves_an_ordinary_conversation(self):
        w = self.spaces.create("Finances")
        agent = self.agent(w, answers=["n"])
        self.spaces.remove(w["id"])
        agent._use_folders()
        self.assertNotIn('project "Finances"', agent._system_message()["content"])
        self.assertIn("did not allow", agent.toolbox.run("read_file", json.dumps({"path": str(self.file(w))})))
        self.assertIn("unknown tool", agent.toolbox.run("find_files", '{"pattern": "*"}'))


class LocalOnlyTest(Case):
    def setUp(self):
        super().setUp()
        self.w = self.spaces.create("Finances", local_only=True)
        (Path(self.w["folder"]) / "bank.txt").write_text("balance 77")
        self.w = self.spaces.include(self.w["id"], str(self.other))
        self.inside = {**self.store.new_conversation(), "workspace": self.w["id"], "messages": [{"role": "user", "content": "my balance is 77"}]}
        self.store.save(self.inside)

    def test_its_conversations_are_not_sent_to_a_cloud_provider(self):
        agent = self.agent(self.w, CLOUD)
        with self.assertRaisesRegex(ProviderError, "local models only"):
            agent.send("hi")
        self.assertEqual(agent.conversation["messages"], [])

    def test_a_cloud_conversation_elsewhere_cannot_reach_it(self):
        ui = FakeUI(["y"] * 20)
        box = Toolbox(self.store, ui, CLOUD, coding=True, project=self.dir, trust="all")
        for path in (Path(self.w["folder"]) / "bank.txt", self.other / "tax.txt"):
            self.assertIn("local models only", box.run("read_file", json.dumps({"path": str(path)})))
        self.assertIn("local models only", box.run("list_directory", json.dumps({"path": self.w["folder"]})))
        self.assertNotIn("77", box.run("search_files", '{"text": "balance|owed"}').replace(str(self.dir), ""))
        self.assertNotIn("tax.txt", box.run("find_files", '{"pattern": "*.txt"}'))
        self.assertIn("No earlier conversation", box.run("search_conversations", '{"query": "balance"}'))
        local = Toolbox(self.store, ui, LOCAL)
        self.assertIn("77", local.run("search_conversations", '{"query": "balance"}'))

    def test_nothing_is_kept_for_every_model_without_asking(self):
        box = self.agent(self.w, answers=["n"]).toolbox
        self.assertIn("did not allow", box.run("remember", '{"fact": "balance is 77"}'))
        self.assertIn("cloud ones too", self.ui.questions[0])

    def test_what_was_said_cannot_be_moved_out(self):
        for go in (
            lambda: self.store.set_workspace(self.inside["id"], None),
            lambda: self.store.move_exchange(self.inside["id"], 0, self.agent_saved()),
        ):
            with self.assertRaisesRegex(ValueError, "cannot be moved out"):
                go()
        target, _ = self.store.move_exchange(self.inside["id"], 0)  # a new conversation, which stays in the project
        self.assertEqual(target["workspace"], self.w["id"])

    def agent_saved(self):
        other = self.store.new_conversation()
        self.store.save(other)
        return other["id"]
