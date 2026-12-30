"""Tests run against a fake provider on localhost; nothing leaves the machine."""

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from private_ai.client import ProviderError, chat, list_models, local_models
from private_ai.providers import Provider, load_providers


class FakeProvider(BaseHTTPRequestHandler):
    seen_auth = None

    def _send(self, code, payload, headers=()):
        body = json.dumps(payload).encode()
        self.send_response(code)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        FakeProvider.seen_auth = self.headers.get("Authorization")
        if self.path == "/v1/models":
            self._send(200, {"data": [{"id": "m1"}, {"id": "m2"}]})
        elif self.path == "/api/tags":
            self._send(200, {"models": [{"name": "m1"}, {"name": "m2:latest", "remote_host": "https://x"}]})
        elif self.path == "/redirect/models":
            self._send(302, {}, [("Location", f"http://127.0.0.1:{self.server.server_port}/v1/models")])
        else:
            self._send(401, {"error": "bad key"})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._send(200, {"choices": [{"message": {"role": "assistant", "content": "pong " + request["model"]}}]})

    def log_message(self, *args):
        pass


class ClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeProvider)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.root = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def provider(self, path="/v1", **kw):
        return Provider(name="fake", base_url=self.root + path, **kw)

    def test_list_models_sends_key(self):
        self.assertEqual(list_models(self.provider(api_key="secret")), ["m1", "m2"])
        self.assertEqual(FakeProvider.seen_auth, "Bearer secret")

    def test_chat(self):
        msg = chat(self.provider(model="m1"), [{"role": "user", "content": "ping"}])
        self.assertEqual(msg["content"], "pong m1")

    def test_relayed_model_refused_on_local_provider(self):
        for name in ("m2", "m2:latest"):
            with self.assertRaisesRegex(ProviderError, "is a cloud model"):
                chat(self.provider(), [], model=name)
        self.assertEqual(local_models(self.provider()), ["m1"])

    def test_chat_requires_model(self):
        with self.assertRaises(ProviderError):
            chat(self.provider(), [])

    def test_http_error_is_reported(self):
        with self.assertRaisesRegex(ProviderError, "HTTP 401"):
            list_models(self.provider(path="/nope"))

    def test_redirect_refused(self):
        with self.assertRaisesRegex(ProviderError, "refused redirect"):
            list_models(self.provider(path="/redirect", api_key="secret"))

    def test_key_not_sent_over_plain_http_to_remote_host(self):
        remote = Provider(name="r", base_url="http://example.invalid/v1", api_key="secret")
        with self.assertRaisesRegex(ProviderError, "unencrypted"):
            list_models(remote)


class ConfigTest(unittest.TestCase):
    def test_is_local(self):
        self.assertTrue(Provider("a", "http://localhost:11434/v1").is_local)
        self.assertTrue(Provider("a", "http://[::1]:8080/v1").is_local)
        self.assertFalse(Provider("a", "https://ollama.com/v1").is_local)

    def test_config_file_overrides_and_adds(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.toml"
            path.write_text(
                'FIREWORKS_API_KEY = "k"\n'
                'BEDROCK_API_KEY = "b"\n'
                '[providers.fireworks]\nmodel = "x"\n'
                '[providers.bedrock]\nregion = "eu-west-1"\n'
                '[providers.mine]\nbase_url = "http://localhost:9/v1/"\n'
            )
            providers = load_providers(path)
        self.assertEqual(providers["fireworks"].model, "x")
        if "FIREWORKS_API_KEY" not in os.environ:
            self.assertEqual(providers["fireworks"].api_key, "k")
        self.assertIn("eu-west-1", providers["bedrock"].base_url)
        if "AWS_BEARER_TOKEN_BEDROCK" not in os.environ:
            self.assertEqual(providers["bedrock"].api_key, "b")
        self.assertEqual(providers["mine"].base_url, "http://localhost:9/v1")

    def test_bedrock_model_names(self):
        from private_ai.client import bedrock_model_ids

        arn = "arn:aws:bedrock:us-east-2::foundation-model/"
        foundation = {
            "modelSummaries": [
                {"modelId": "zai.glm-5", "inferenceTypesSupported": ["ON_DEMAND"]},
                {"modelId": "zai.glm-5.3", "inferenceTypesSupported": ["INFERENCE_PROFILE"]},
            ]
        }
        profiles = {
            "inferenceProfileSummaries": [
                {"inferenceProfileId": "us.zai.glm-5.3", "models": [{"modelArn": arn + "zai.glm-5.3"}]},
                {"inferenceProfileId": "global.zai.glm-5.3", "models": [{"modelArn": arn + "zai.glm-5.3"}]},
                {"inferenceProfileId": "us.cohere.embed-v4:0", "models": [{"modelArn": arn + "cohere.embed-v4:0"}]},
            ]
        }
        # In-Region models and geographic profiles; no worldwide profiles, no non-text models.
        self.assertEqual(bedrock_model_ids(foundation, profiles), ["zai.glm-5", "us.zai.glm-5.3"])


class ConnectionsTest(unittest.TestCase):
    """Several connections to one provider, told apart by name."""

    def load(self, text, **env):
        import tempfile
        from pathlib import Path
        from unittest import mock

        clean = {k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "BASETEN_", "BEDROCK_", "FIREWORKS_", "OLLAMA_"))}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {**clean, **env}, clear=True):
            self.path = Path(d) / "config.toml"
            self.path.write_text(text)
            self.path.chmod(0o600)
            from private_ai.providers import config_warnings

            self.warnings = config_warnings(self.path)
            return load_providers(self.path)

    def test_baseten_is_built_in(self):
        p = self.load('BASETEN_API_KEY = "k"\n[providers.kimi]\ntype = "baseten"\nmodel = "moonshotai/Kimi-K3.1-Pro"\n')
        self.assertEqual((p["baseten"].base_url, p["baseten"].api_key), ("https://inference.baseten.co/v1", "k"))
        self.assertEqual((p["kimi"].base_url, p["kimi"].api_key, p["kimi"].model), (p["baseten"].base_url, "k", "moonshotai/Kimi-K3.1-Pro"))
        self.assertEqual(self.warnings, [])

    def test_two_bedrock_connections(self):
        p = self.load(
            'BEDROCK_API_KEY = "shared"\nFABLE_KEY = "two"\n'
            '[providers.zdr]\ntype = "bedrock"\napi_key = "one"\nregion = "us-east-2"\nendpoint = "runtime"\nretention = "none"\n'
            '[providers.fable]\ntype = "bedrock"\nkey_env = "FABLE_KEY"\nmodel = "us.anthropic.claude-fable-5-2"\n'
            '[providers.bedrock]\nregion = "eu-west-1"\n'
        )
        self.assertEqual((p["zdr"].name, p["zdr"].type, p["zdr"].retention), ("zdr", "bedrock", "none"))
        self.assertEqual(p["zdr"].base_url, "https://bedrock-runtime.us-east-2.amazonaws.com/openai/v1")
        self.assertEqual(p["fable"].base_url, "https://bedrock-mantle.eu-west-1.api.aws/v1")
        self.assertEqual([p[n].api_key for n in ("zdr", "fable", "bedrock")], ["one", "two", "shared"])
        self.assertIsNone(p["bedrock"].retention)
        self.assertEqual(self.warnings, [])

    def test_a_connections_own_key_is_never_replaced_by_the_shared_one(self):
        text = (
            '[providers.own]\ntype = "bedrock"\napi_key = "one"\n[providers.named]\ntype = "bedrock"\nkey_env = "NOT_SET"\n'
            '[providers.shares]\ntype = "bedrock"\n'
        )
        p = self.load(text, AWS_BEARER_TOKEN_BEDROCK="shared")
        self.assertEqual([p[n].api_key for n in ("own", "named", "shares")], ["one", None, "shared"])
        self.assertTrue(p["named"].needs_key)

    def test_any_provider_can_have_a_second_connection(self):
        p = self.load('[providers.fw2]\ntype = "fireworks"\napi_key = "k"\n[providers.far]\ntype = "ollama"\nbase_url = "http://gpu:11434/v1"\n')
        self.assertEqual(p["fw2"].base_url, p["fireworks"].base_url)
        self.assertEqual(p["fw2"].policy_url, p["fireworks"].policy_url)
        self.assertIsNone(p["far"].policy_note)  # the built-in one's says prompts stay on this machine

    def test_mistakes_are_refused(self):
        for text, why in (
            ('[providers.a]\ntype = "bedrok"', "unknown type"),
            ('[providers.a]\nmodel = "m"', "needs a type"),
            ('[providers.bedrock]\ntype = "fireworks"', "built in"),
            ('[providers.a]\ntype = "bedrock"\nendpoint = "x"', "mantle or runtime"),
            ('[providers.a]\ntype = "bedrock"\nretention = "zero"', "must be one of"),
            ('[providers.a]\ntype = "fireworks"\nretention = "none"', "only on Amazon Bedrock"),
            ('[providers.a]\ntype = "bedrock"\nbase_url = "https://proxy.example/v1"\nretention = "none"', "only on Amazon Bedrock"),
        ):
            with self.subTest(why), self.assertRaisesRegex(ValueError, why):
                self.load(text)

    def test_a_misspelt_setting_is_reported(self):
        self.load('[providers.a]\ntype = "bedrock"\nretension = "none"\n')
        self.assertIn("retension", self.warnings[0])


class RetentionTest(unittest.TestCase):
    RUNTIME = "https://bedrock-runtime.us-east-2.amazonaws.com/openai/v1"
    MANTLE = "https://bedrock-mantle.us-east-1.api.aws/v1"

    def setUp(self):
        from unittest import mock

        from private_ai import client

        self.client = client
        self.asked = []  # every request, prompts included
        client._within_limit.clear()

        def request(provider, path, body=None, timeout=30, url=None, key_header="Authorization"):
            self.asked.append(url or provider.base_url + path)
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer

        patch = mock.patch("private_ai.client._request", request)
        patch.start()
        self.addCleanup(patch.stop)

    def provider(self, url=RUNTIME, retention="none"):
        return Provider(name="b", base_url=url, api_key="k", model="m", type="bedrock", retention=retention)

    def test_runtime_reports_the_account_setting(self):
        self.answer = {"mode": "none", "updatedAt": "x"}
        found = self.client.read_retention(self.provider())
        self.assertEqual((found.mode, found.source, found.region, found.zero), ("none", "account", "us-east-2", True))
        self.assertEqual(self.asked, ["https://bedrock.us-east-2.amazonaws.com/data-retention"])
        self.answer = {"mode": "inherit", "updatedAt": None}
        found = self.client.read_retention(self.provider())
        self.assertEqual((found.mode, found.source, found.zero), ("default", "model_default", False))

    def test_mantle_reports_the_setting_for_the_model(self):
        self.answer = {"data_retention": {"mode": "default", "source": "model_default", "allowed_modes": ["default", "none"]}}
        found = self.client.read_retention(self.provider(self.MANTLE), "zai.glm:1")
        self.assertEqual((found.mode, found.zero), ("default", True))
        self.assertEqual(self.asked, ["https://bedrock-mantle.us-east-1.api.aws/v1/models/zai.glm%3A1"])
        self.answer = {"data_retention": {"mode": "default", "source": "model_default", "allowed_modes": ["default"]}}
        self.assertFalse(self.client.read_retention(self.provider(self.MANTLE)).zero)

    def test_other_providers_are_never_asked(self):
        self.assertIsNone(self.client.read_retention(Provider(name="x", base_url="https://api.fireworks.ai/v1")))
        self.assertIsNone(self.client.read_retention(self.provider("https://bedrock-runtime.us-east-2.amazonaws.com.evil.example/v1")))
        self.assertEqual(self.asked, [])

    def test_nothing_is_sent_beyond_the_limit(self):
        for limit, mode in (("none", "default"), ("none", "inherit"), ("none", "aws_review"), ("default", "aws_review"),
                            ("aws_review", "provider_data_share"), ("none", "something_new"), ("none", None)):
            with self.subTest(limit=limit, mode=mode):
                self.answer, self.asked[:] = {"mode": mode}, []
                with self.assertRaisesRegex(ProviderError, "not sent"):
                    chat(self.provider(retention=limit), [{"role": "user", "content": "private"}])
                with self.assertRaisesRegex(ProviderError, "not sent"):
                    self.client.chat_stream(self.provider(retention=limit), [{"role": "user", "content": "private"}])
                self.assertEqual(set(self.asked), {"https://bedrock.us-east-2.amazonaws.com/data-retention"})

    def test_nothing_is_sent_when_the_setting_cannot_be_read(self):
        self.answer = ProviderError("HTTP 403")
        with self.assertRaisesRegex(ProviderError, "could not be confirmed"):
            self.client.check_model(self.provider(), None)
        self.assertIn("could not be read", self.client.retention_line(self.provider()))

    def test_less_retention_than_the_limit_is_fine(self):
        self.answer = {"mode": "none"}
        self.assertEqual(self.client.check_model(self.provider(retention="aws_review"), None), "m")

    def test_the_setting_is_asked_for_again_after_a_while(self):
        from unittest import mock

        self.answer = {"mode": "none"}
        for _ in range(3):
            self.client.check_model(self.provider(), None)
        self.assertEqual(len(self.asked), 1)
        self.answer = {"mode": "aws_review"}
        with mock.patch("private_ai.client.RETENTION_SECONDS", 0), self.assertRaisesRegex(ProviderError, "'aws_review'"):
            self.client.check_model(self.provider(), None)

    def test_no_limit_no_question(self):
        self.client.check_model(self.provider(retention=None), None)
        self.assertEqual(self.asked, [])


if __name__ == "__main__":
    unittest.main()


class FakeMessages(BaseHTTPRequestHandler):
    """Anthropic's Messages protocol: refuses the reasoning request once, as an older model would."""

    requests: list = []

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeMessages.requests.append((self.path, self.headers.get("anthropic-version"), request))
        if "thinking" in request:
            body, code = json.dumps({"error": {"message": "thinking: not supported"}}).encode(), 400
        elif request.get("stream"):
            events = [
                {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
                {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Look"}},
                {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "ing."}},
                {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "t1", "name": "read", "input": {}}},
                {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"path":'}},
                {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": ' "a"}'}},
                {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
                {"type": "message_stop"},
            ]
            body, code = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode(), 200
        else:
            reply = {"content": [{"type": "text", "text": "pong"}], "stop_reason": "max_tokens"}
            body, code = json.dumps(reply).encode(), 200
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class AnthropicTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeMessages)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        from unittest import mock

        from private_ai import client

        self.real_url = client._anthropic_url
        FakeMessages.requests = []
        url = f"http://127.0.0.1:{self.server.server_port}/anthropic/v1/messages"
        patch = mock.patch("private_ai.client._anthropic_url", lambda provider, model: url)
        patch.start()
        self.addCleanup(patch.stop)
        self.provider = Provider(name="fake", base_url="http://127.0.0.1:1/v1", model="anthropic.claude-x")

    def test_only_anthropic_models_on_bedrock_use_messages(self):
        mantle = Provider(name="bedrock", base_url="https://bedrock-mantle.us-east-1.api.aws/v1")
        messages = "https://bedrock-mantle.us-east-1.api.aws/anthropic/v1/messages"
        self.assertEqual(self.real_url(mantle, "anthropic.claude-opus-5-5"), messages)
        self.assertIsNone(self.real_url(mantle, "zai.glm-5"))
        self.assertIsNone(self.real_url(self.provider, "anthropic.claude-opus-5-5"))
        runtime = Provider(name="bedrock", base_url="https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1")
        messages = "https://bedrock-runtime.us-east-1.amazonaws.com/anthropic/v1/messages"
        self.assertEqual(self.real_url(runtime, "us.anthropic.claude-fable-5-2"), messages)
        self.assertIsNone(self.real_url(runtime, "us.zai.glm-5.4"))

    def test_conversation_is_translated(self):
        from private_ai.client import anthropic_body

        tools = [{"type": "function", "function": {"name": "read", "description": "d", "parameters": {"type": "object"}}}]
        call = {"id": "t1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a"}'}}
        body = anthropic_body(
            "m",
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [call, {**call, "id": "t2"}]},
                {"role": "tool", "tool_call_id": "t1", "content": "one"},
                {"role": "tool", "tool_call_id": "t2", "content": "two"},
            ],
            tools,
            100,
        )
        self.assertEqual(body["system"], "be brief")
        self.assertEqual(body["tools"], [{"name": "read", "description": "d", "input_schema": {"type": "object"}}])
        self.assertEqual([m["role"] for m in body["messages"]], ["user", "assistant", "user"])
        self.assertEqual(body["messages"][1]["content"][0], {"type": "tool_use", "id": "t1", "name": "read", "input": {"path": "a"}})
        self.assertEqual([b["tool_use_id"] for b in body["messages"][2]["content"]], ["t1", "t2"])

    def test_chat(self):
        reply = chat(self.provider, [{"role": "user", "content": "ping"}], reasoning_effort="low")
        self.assertEqual((reply["content"], reply["finish_reason"]), ("pong", "length"))
        (path, version, first), (_, _, second) = FakeMessages.requests
        self.assertEqual((path, version), ("/anthropic/v1/messages", "2023-06-01"))
        self.assertEqual(first["output_config"], {"effort": "low"})
        self.assertNotIn("thinking", second)

    def test_stream(self):
        from private_ai.client import chat_stream

        said, thought, called = [], [], []
        reply = chat_stream(
            self.provider, [{"role": "user", "content": "go"}], on_text=said.append, on_thinking=thought.append, on_call=called.append
        )
        self.assertEqual((said, thought, called), (["Look", "ing."], ["hm"], ["read"]))
        self.assertEqual(reply["content"], "Looking.")
        self.assertEqual(reply["thinking"], "hm")
        self.assertEqual(reply["tool_calls"], [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a"}'}}])


class BedrockHintTest(unittest.TestCase):
    MANTLE = "https://bedrock-mantle.us-east-2.api.aws/v1"
    RUNTIME = "https://bedrock-runtime.us-east-2.amazonaws.com/openai/v1"
    OPUS = "anthropic.claude-opus-5-5"
    MISSING = ProviderError("HTTP 404 from x: The model does not exist")
    PROFILE = ProviderError("HTTP 400 from x: on-demand throughput isn\u2019t supported")

    def fail(self, url, error, offered, model=OPUS, stream=False):
        """The message shown when sending fails with this error; offered is what AWS then lists, or an error."""
        from unittest import mock

        from private_ai import client

        def opened(*args, **kwargs):
            raise error

        listing = {"side_effect": offered} if isinstance(offered, Exception) else {"return_value": offered}
        provider = Provider(name="work", base_url=url, api_key="k", model=model, type="bedrock")
        send = client.chat_stream if stream else client.chat
        with mock.patch("private_ai.client._open", opened), mock.patch("private_ai.client._bedrock_models", **listing) as self.listed:
            with self.assertRaises(ProviderError) as caught:
                send(provider, [{"role": "user", "content": "hi"}])
        self.assertIn(str(error), str(caught.exception))  # what AWS said is never lost
        return str(caught.exception)

    def test_a_model_only_on_runtime(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                said = self.fail(self.MANTLE, self.MISSING, ["zai.glm-5", "us." + self.OPUS], stream=stream)
                self.assertIn('set endpoint = "runtime" and model = "us.anthropic.claude-opus-5-5" under [providers.work]', said)

    def test_the_name_for_the_region_itself_comes_first(self):
        said = self.fail(self.MANTLE, self.MISSING, [self.OPUS, "eu." + self.OPUS], model="us." + self.OPUS)
        self.assertIn(f'model = "{self.OPUS}" (or eu.{self.OPUS})', said)

    def test_a_model_that_needs_a_profile(self):
        said = self.fail(self.RUNTIME, self.PROFILE, ["us." + self.OPUS])
        self.assertIn('set model = "us.anthropic.claude-opus-5-5"', said)
        self.assertNotIn("endpoint =", said)

    def test_a_model_not_offered_in_the_region(self):
        self.assertIn("Try another region", self.fail(self.MANTLE, self.MISSING, ["zai.glm-5"]))

    def test_the_list_cannot_be_read(self):
        self.assertIn('Try endpoint = "runtime"', self.fail(self.MANTLE, self.MISSING, ProviderError("HTTP 403")))
        self.assertIn(f'"us.{self.OPUS}"', self.fail(self.RUNTIME, self.PROFILE, ProviderError("HTTP 403")))

    def test_other_errors_are_left_alone(self):
        for url, error in ((self.MANTLE, "HTTP 403 from x"), (self.RUNTIME, "HTTP 400 from x: bad"), ("https://api.example/v1", "HTTP 404 from x")):
            with self.subTest(url=url, error=error):
                self.assertEqual(self.fail(url, ProviderError(error), []), error)
                self.listed.assert_not_called()


class FakeOllama(BaseHTTPRequestHandler):
    """An Ollama server, as far as this program speaks to one."""

    requests: list = []
    done: dict = {}

    def _send(self, payload, lines=False):
        body = ("".join(json.dumps(p) + "\n" for p in payload) if lines else json.dumps(payload)).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"models": [{"name": "m"}]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            return self._send({"details": {}, "model_info": {"general.architecture": "x", "x.context_length": 8192}})
        FakeOllama.requests.append((self.path, request))
        done = {"done": True, "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 5, **FakeOllama.done}
        call = {"function": {"name": "read", "arguments": {"path": "a"}}}
        if request["stream"]:
            pieces = [{"thinking": "hm"}, {"content": "Look"}, {"content": "ing."}, {"tool_calls": [call]}]
            return self._send([*({"message": p} for p in pieces), done], lines=True)
        self._send({"message": {"content": "pong", "thinking": "hm"}, **done})

    def log_message(self, *args):
        pass


class OllamaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.provider = Provider(name="ollama", base_url=f"http://127.0.0.1:{cls.server.server_port}/v1")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakeOllama.requests, FakeOllama.done = [], {}

    def test_window_is_what_is_needed_and_no_more_than_the_model_has(self):
        from dataclasses import replace

        from private_ai.client import context_window

        self.assertEqual(context_window(self.provider, "m"), 8192)
        self.assertEqual(context_window(replace(self.provider, context_tokens=3000), "m"), 4000)

    def test_a_hosted_service_is_never_taken_for_the_users_own_server(self):
        from private_ai.client import context_window

        self.assertIsNone(context_window(Provider(name="x", base_url="https://ollama.com/v1"), "m"))

    def test_stream_asks_for_the_window_and_refuses_truncation(self):
        from private_ai.client import chat_stream

        said, thought, called = [], [], []
        history = [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a"}'}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "A"},
        ]
        tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
        reply = chat_stream(self.provider, history, "m", tools, said.append, thought.append, on_call=called.append)
        (path, sent), = FakeOllama.requests
        self.assertEqual(path, "/api/chat")
        self.assertEqual((sent["options"], sent["truncate"], sent["shift"]), ({"num_ctx": 8192}, False, False))
        self.assertEqual(sent["tools"], tools)
        self.assertEqual(sent["messages"][2]["tool_calls"], [{"function": {"name": "read", "arguments": {"path": "a"}}}])
        self.assertEqual(sent["messages"][3], {"role": "tool", "content": "A", "tool_name": "read"})
        self.assertEqual((said, thought, called), (["Look", "ing."], ["hm"], ["read"]))
        self.assertEqual((reply["content"], reply["thinking"], reply["finish_reason"]), ("Looking.", "hm", "stop"))
        self.assertEqual(reply["tool_calls"][0]["function"], {"name": "read", "arguments": '{"path": "a"}'})

    def test_a_reply_that_filled_the_window_is_reported_as_cut_off(self):
        from private_ai.client import chat_stream

        for done in ({"done_reason": "length"}, {"prompt_eval_count": 8000, "eval_count": 190}):
            FakeOllama.done = done
            self.assertEqual(chat_stream(self.provider, [{"role": "user", "content": "go"}], "m")["finish_reason"], "length")

    def test_chat_uses_the_same_window(self):
        reply = chat(self.provider, [{"role": "user", "content": "ping"}], "m", max_tokens=100, reasoning_effort="low")
        (_, sent), = FakeOllama.requests
        self.assertEqual(sent["options"], {"num_ctx": 8192, "num_predict": 100})
        self.assertEqual((sent["stream"], sent["think"]), (False, "low"))
        self.assertEqual((reply["content"], reply["reasoning_content"], reply["finish_reason"]), ("pong", "hm", "stop"))
