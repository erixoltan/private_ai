"""The assessment of a setup. Nothing is asked of a real server or of this machine's own settings."""

import json
import os
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from private_ai import assessment as a
from private_ai.client import ProviderError, Retention
from private_ai.providers import Provider
from private_ai.store import Store, merge_reached

LOCAL = Provider(name="ollama", base_url="http://localhost:11434/v1", type="ollama")
CLOUD = Provider(name="ollama_cloud", base_url="https://ollama.com/v1", type="ollama_cloud", policy_url="x")
BEDROCK = Provider(name="zdr", base_url="https://bedrock-runtime.us-east-2.amazonaws.com/openai/v1", type="bedrock")
HOSTS = {"gpu": ["192.168.1.5"], "tail": ["100.100.1.1"], "ollama.com": ["34.36.133.15"], "far.example": ["34.36.133.15"]}


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.home = self.dir / "home"
        self.home.mkdir()
        self.config = self.dir / "config.toml"
        self.store = Store(self.home / "data")
        self.backend = mock.Mock(kind="searxng", base_url="http://localhost:8888", key_env=None)
        self.backend.name = "searxng"
        self.commands = {"findmnt": "/dev/sda1 ext4\n", "lsblk": "part\ncrypt\ndisk\n"}
        self.size = None
        a._retentions.clear()
        for patch in (
            mock.patch.dict(os.environ, {"PRIVATE_AI_CONFIG": str(self.config)}),
            mock.patch.object(Path, "home", lambda: self.home),
            mock.patch.object(a, "_addresses", lambda host: HOSTS.get(host, [])),
            mock.patch.object(a, "_run", lambda *command: self.run_command(*command)),
            mock.patch.object(a, "model_size", lambda *args: self.size),
            mock.patch.object(a.search, "current", lambda: self.backend),
            mock.patch.object(a.sandbox, "Sandbox", lambda path: mock.Mock(active=True)),
            mock.patch.object(a.sys, "platform", "linux"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def run_command(self, *command):
        return self.commands.get(command[-1] if command[0] == "gsettings" else command[0])

    def assess(self, provider=LOCAL, model="m:27b", **kw):
        return a.assess(provider, model, self.store, **kw)

    def privacy(self, provider, model="m"):
        return self.assess(provider, model)["components"]["model"]["scores"]["privacy"]


class ModelTest(Base):
    def test_distance_decides_for_machines_of_the_users_own(self):
        for url, level in (
            ("http://localhost:1/v1", 5),
            ("http://gpu:11434/v1", 4),
            ("http://tail:11434/v1", 4),
            ("http://far.example/v1", 2),  # unencrypted across the internet
            ("https://far.example/v1", 2),  # no one says what it does
            ("https://no-such-host/v1", 2),
        ):
            with self.subTest(url):
                self.assertEqual(self.privacy(Provider(name="x", base_url=url))["level"], level)

    def test_the_user_can_say_whose_a_host_is(self):
        self.config.write_text('[privacy.places]\n"far.example" = "my_server"\n"localhost:9000" = "company"\n')
        found = self.privacy(Provider(name="x", base_url="https://far.example/v1"))
        self.assertEqual((found["level"], found["basis"]), (4, "stated"))
        self.assertEqual(self.privacy(Provider(name="x", base_url="http://far.example/v1"))["level"], 2)  # still unencrypted
        self.assertEqual(self.privacy(Provider(name="t", base_url="http://localhost:9000/v1"))["level"], 2)  # a tunnel

    def test_terms(self):
        self.assertEqual((self.privacy(CLOUD)["level"], self.privacy(CLOUD)["basis"]), (3, "policy"))
        baseten = Provider(name="b", base_url="https://inference.baseten.co/v1", type="baseten", policy_url="x")
        self.assertEqual((self.privacy(baseten)["level"], self.privacy(baseten)["basis"]), (3, "policy"))
        elsewhere = Provider(name="o", base_url="https://far.example/v1", type="ollama_cloud", policy_url="x")
        self.assertEqual(self.privacy(elsewhere)["level"], 2)  # the company's promises are not this host's
        self.config.write_text('[privacy.terms.x]\nretention = "kept"\ntraining = "yes"\nbasis = "contract"\n')
        result = self.assess(Provider(name="x", base_url="https://far.example/v1"))
        self.assertEqual(result["overall"]["privacy"]["level"], 1)
        self.assertEqual([i["severity"] for i in result["issues"] if i["component"] == "model"], ["harm"])

    def test_bedrock_is_what_aws_reports_whatever_the_config_says(self):
        self.config.write_text(
            '[privacy.places]\n"bedrock-runtime.us-east-2.amazonaws.com" = "my_server"\n'
            '[privacy.terms.zdr]\nretention = "none"\ntraining = "no"\nbasis = "contract"\n'
        )
        for mode, level in (("none", 3), ("default", 2), ("aws_review", 2)):
            a._retentions.clear()
            with self.subTest(mode), mock.patch.object(a, "read_retention", lambda *x: Retention(mode, "account", "runtime", "r")):
                found = self.privacy(BEDROCK)
                self.assertEqual((found["level"], found["basis"]), (level, "checked"))
        a._retentions.clear()
        with mock.patch.object(a, "read_retention", side_effect=ProviderError("HTTP 403")) as asked:
            self.assertEqual((self.privacy(BEDROCK)["level"], self.privacy(BEDROCK)["basis"]), (2, "unknown"))
            self.assertEqual(asked.call_count, 1)

    def smart(self, model, provider=LOCAL):
        return self.assess(provider, model)["components"]["model"]["scores"]["smart"]["level"]

    def test_smart(self):
        for model, level in (
            ("us.anthropic.claude-fable-5-2", 5), ("x/glm-5p3-flash", 4), ("gpt-oss:120b", 4), ("qwen:27b", 3),
            ("qwen3-235b-a22b", 4), ("small:8b", 2), ("tiny:1.5b", 1), ("mystery", None),
        ):
            with self.subTest(model):
                self.assertEqual(self.smart(model), level)
        self.size = 125.1
        self.assertEqual(self.smart("mystery"), 4)
        self.config.write_text('[privacy.smart]\n"mystery" = 2\n')
        self.assertEqual(self.smart("Mystery:latest"), 2)


class StorageTest(Base):
    def storage(self):
        return self.assess()["components"]["storage"]

    def test_private_encrypted_and_without_a_backup(self):
        scores = self.storage()["scores"]
        self.assertEqual({k: s["level"] for k, s in scores.items()}, {"privacy": 5, "availability": 1, "safety": 5})
        self.commands["lsblk"] = "part\ndisk\n"
        self.assertEqual(self.storage()["scores"]["safety"]["level"], 3)
        self.config.write_text('[privacy]\ndisk_encrypted = true\nbackup = "tested"\n')
        scores = self.storage()["scores"]
        self.assertEqual((scores["safety"]["level"], scores["safety"]["basis"]), (5, "stated"))
        self.assertEqual((scores["availability"]["level"], scores["availability"]["by"]), (5, "user"))

    def test_what_cannot_be_found_out_is_unknown(self):
        self.commands.clear()
        self.assertIsNone(self.storage()["scores"]["safety"]["level"])
        overall = self.assess()["overall"]["safety"]
        self.assertEqual((overall["level"], overall["complete"]), (5, False))
        self.assertIn("Safety 5/5?", a.status_line(self.assess()))

    def nextcloud(self, folder, url):
        config = self.home / ".config/Nextcloud/nextcloud.cfg"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(f"[General]\nx=1\n\n[Accounts]\n0\\Folders\\1\\localPath={folder}/\n0\\url={url}\n0\\user=%40me\n")

    def test_a_synced_folder(self):
        self.nextcloud(self.home / "Other", "https://far.example/nc")
        self.assertEqual(self.storage()["scores"]["privacy"]["level"], 5)  # not where the files are
        self.nextcloud(self.home, "https://far.example/nc")
        scores = self.storage()["scores"]
        self.assertEqual((scores["privacy"]["level"], scores["availability"]["level"]), (2, 2))
        self.config.write_text('[privacy.places]\n"far.example" = "my_server"\n')
        self.assertEqual(self.storage()["scores"]["privacy"]["level"], 4)
        self.nextcloud(self.home, "https://gpu/nc")
        self.assertEqual(self.storage()["scores"]["privacy"]["level"], 4)

    def test_dropbox(self):
        (self.home / ".dropbox").mkdir()
        (self.home / ".dropbox/info.json").write_text(json.dumps({"personal": {"path": str(self.home)}}))
        self.assertEqual(self.storage()["scores"]["privacy"]["level"], 2)

    def test_deja_dup(self):
        def days_ago(n):
            return "'" + datetime.fromtimestamp(time.time() - n * 86400, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") + "'"

        self.commands |= {"last-backup": days_ago(2), "include-list": "['$HOME']", "exclude-list": "['$TRASH']", "backend": "'google'"}
        self.assertEqual(self.storage()["scores"]["availability"]["level"], 4)
        self.commands["backend"] = "'drive'"
        self.assertEqual(self.storage()["scores"]["availability"]["level"], 3)
        self.commands["last-backup"] = days_ago(90)
        self.assertEqual(self.storage()["scores"]["availability"]["level"], 2)
        self.commands["last-backup"] = "''"  # set up, never run
        self.assertEqual(self.storage()["scores"]["availability"]["level"], 1)
        self.commands |= {"last-backup": days_ago(2), "exclude-list": f"['{self.store.root}']"}
        self.assertEqual(self.storage()["scores"]["availability"]["level"], 1)


class WholeTest(Base):
    def conversation(self, *calls, **kw):
        conv = {**self.store.new_conversation(), "reached": {"level": 5, "label": "m on ollama", "complete": True}, **kw}
        for i, (name, result) in enumerate(calls):
            call = {"id": str(i), "function": {"name": name, "arguments": "{}"}}
            conv["messages"] += [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "tool_call_id": str(i), "content": result}]
        return conv

    def test_the_web_counts_once_it_was_used(self):
        self.assertEqual(self.assess()["overall"]["privacy"]["level"], 5)
        refused = self.conversation(("web_search", "Error: the user said no"), ("read_file", "x"))
        self.assertEqual(self.assess(conversation=refused)["overall"]["privacy"]["level"], 5)
        used = self.conversation(("web_search", "Web search results"))
        found = self.assess(conversation=used)["overall"]["privacy"]
        self.assertEqual((found["level"], found["because"]), (2, "web"))

    def test_going_back_to_a_local_model_undoes_nothing(self):
        conv = self.store.new_conversation()
        a.note_reached(conv, LOCAL, "m", earlier_messages=False)
        self.assertEqual((conv["reached"]["level"], conv["reached"]["complete"]), (5, True))
        a.note_reached(conv, CLOUD, "glm", earlier_messages=True)
        a.note_reached(conv, LOCAL, "m", earlier_messages=True)
        self.assertEqual(conv["reached"], {"level": 3, "label": "glm on ollama_cloud", "complete": True})
        conv["messages"] = [{"role": "user", "content": "x"}]
        found = self.assess(conversation=conv)["overall"]["privacy"]
        self.assertEqual((found["level"], found["because"], found["complete"]), (3, "history", True))

    def test_a_conversation_from_before_this_was_kept_is_marked_unsure(self):
        conv = self.conversation(("read_file", "x"))
        del conv["reached"]
        self.assertIn("Privacy 5/5?", a.status_line(self.assess(conversation=conv)))
        a.note_reached(conv, LOCAL, "m", earlier_messages=True)
        self.assertIn("Privacy 5/5?", a.status_line(self.assess(conversation=conv)))

    def test_moving_messages_takes_their_past_along(self):
        source = {"messages": [1], "reached": {"level": 2, "label": "x", "complete": True}}
        new = {"messages": []}
        merge_reached(new, source)
        self.assertEqual(new["reached"], source["reached"])
        old = {"messages": [1]}
        merge_reached(old, source)
        self.assertEqual((old["reached"]["level"], old["reached"]["complete"]), (2, False))
        private = {"messages": [1], "reached": {"level": 5, "label": "y", "complete": True}}
        merge_reached(private, source)
        self.assertEqual(private["reached"]["level"], 2)

    def test_permissions(self):
        for kw, level in (({}, 5), ({"trust": "project"}, 4), ({"trust": "all"}, 1), ({"free_commands": True}, 3)):
            with self.subTest(kw):
                self.assertEqual(self.assess(**kw)["components"]["actions"]["scores"]["safety"]["level"], level)

    def test_a_plugin_that_fails_is_unknown_and_stops_nothing(self):
        def broken(ctx):
            raise RuntimeError("oops")

        result = self.assess(plugins={**a.PLUGINS, "new": broken})
        self.assertIsNone(result["components"]["new"]["scores"]["privacy"]["level"])
        self.assertFalse(result["overall"]["privacy"]["complete"])

    def test_the_structure_is_saved_and_shown(self):
        result = self.assess()
        saved = self.store.root / "assessment.json"
        self.assertEqual(json.loads(saved.read_text()), result)
        self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
        self.assertEqual(a.status_line(result), "Privacy 5/5 · Safety 5/5 · Availability 1/5 ⚠ no backup found · Smart 3/5")
        self.assertIn("not counted", a.report(result))

    def test_settings_that_cannot_be_understood_are_not_half_used(self):
        for text in ('backup = "yes"', 'bakup = "none"', 'places = {x = "mine"}', "smart = {x = 9}", 'terms = {x = {training = "maybe"}}'):
            with self.subTest(text):
                self.config.write_text(f"[privacy]\n{text}\n")
                with self.assertRaises(ValueError):
                    a.settings()
                self.assertEqual(self.assess()["issues"][-1]["component"], "settings")


if __name__ == "__main__":
    unittest.main()
