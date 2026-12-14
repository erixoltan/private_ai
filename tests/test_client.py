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

    def test_only_anthropic_models_on_mantle_use_messages(self):
        mantle = Provider(name="bedrock", base_url="https://bedrock-mantle.us-east-1.api.aws/v1")
        messages = "https://bedrock-mantle.us-east-1.api.aws/anthropic/v1/messages"
        self.assertEqual(self.real_url(mantle, "anthropic.claude-opus-5-5"), messages)
        self.assertIsNone(self.real_url(mantle, "zai.glm-5"))
        self.assertIsNone(self.real_url(self.provider, "anthropic.claude-opus-5-5"))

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
