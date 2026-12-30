"""Minimal OpenAI-compatible HTTP client built on the standard library. Anthropic's
models on Amazon Bedrock are the one exception: they are spoken to in
Anthropic's Messages protocol and translated, so callers see no difference.

Privacy properties this module is responsible for:

* It talks only to the provider's configured base URL. Redirects are refused,
  so an API key can never be forwarded to a different host.
* API keys are sent only over HTTPS, or to this machine itself.
* A provider on this machine is only allowed to run models that really are
  local. Ollama can hold "cloud" models that it silently relays to ollama.com;
  those are refused here, so "local" always means local.
* A Bedrock connection with a "retention" limit sends no prompt unless AWS
  reports a data retention setting within that limit: see check_retention.
* Nothing is sent except what the caller passes in: no telemetry, no
  identifying headers.

An Ollama server the user runs is the other exception to the OpenAI protocol.
It is spoken to through its own API, the only one that lets the size of the
context window be set: see context_window.
"""

from __future__ import annotations

import contextlib
import functools
import http.client
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from collections.abc import Callable
from dataclasses import dataclass

from private_ai import __version__
from private_ai.providers import RETENTION_MODES, Provider, bedrock_target


class ProviderError(Exception):
    """A request to a provider failed. The message is safe to show the user."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ProviderError(f"refused redirect ({code}) to {newurl}")


_opener = urllib.request.build_opener(_NoRedirect)


@contextlib.contextmanager
def _open(
    provider, url: str, body: dict | None, timeout: float, key_header: str = "Authorization", extra: dict | None = None
):
    """Open a request and translate every failure, including ones while reading.

    provider is anything with api_key and is_local: a model provider or a search backend."""
    headers = {"Accept": "application/json", "User-Agent": f"private_ai/{__version__}", **(extra or {})}
    if provider.api_key:
        if not (url.startswith("https://") or provider.is_local):
            raise ProviderError("refusing to send an API key over unencrypted HTTP")
        headers[key_header] = f"Bearer {provider.api_key}" if key_header == "Authorization" else provider.api_key
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with _opener.open(req, timeout=timeout) as resp:
            yield resp
    except urllib.error.HTTPError as e:
        detail = e.read(2000).decode(errors="replace").strip()
        e.close()
        raise ProviderError(f"HTTP {e.code} from {url}: {detail or e.reason}") from None
    except urllib.error.URLError as e:
        raise ProviderError(f"cannot reach {url}: {e.reason}") from None
    except TimeoutError:
        raise ProviderError(f"timed out after {timeout:g}s: {url}") from None
    except json.JSONDecodeError:
        raise ProviderError(f"non-JSON response from {url}") from None
    except (ConnectionError, http.client.HTTPException) as e:
        raise ProviderError(f"connection to {url} failed: {e}") from None


def _request(
    provider,
    path: str,
    body: dict | None = None,
    timeout: float = 30,
    url: str | None = None,
    key_header: str = "Authorization",
) -> dict:
    with _open(provider, url or provider.base_url + path, body, timeout, key_header) as resp:
        return json.load(resp)


def list_models(provider: Provider, timeout: float = 30) -> list[str]:
    endpoint, region = bedrock_target(provider.base_url) or (None, None)
    if endpoint == "runtime":
        return _bedrock_models(provider, f"https://bedrock.{region}.amazonaws.com", timeout)
    data = _request(provider, "/models", timeout=timeout)
    return [m["id"] for m in data.get("data", [])]


# Amazon Bedrock's runtime endpoint (for a provider configured to use it rather
# than Mantle) has no model list; its management endpoint does.


def _bedrock_models(provider: Provider, management_url: str, timeout: float) -> list[str]:
    foundation = _request(provider, "", timeout=timeout, url=management_url + "/foundation-models?byOutputModality=TEXT")
    profiles = _request(provider, "", timeout=timeout, url=management_url + "/inference-profiles?maxResults=1000")
    return bedrock_model_ids(foundation, profiles)


def bedrock_model_ids(foundation: dict, profiles: dict) -> list[str]:
    """The names a Bedrock request can use: models that run in the account's
    own Region, then cross-Region inference profiles for text models.

    Global profiles are left out: they may process a request in any Region in
    the world. A profile tied to a geography (us., eu., ...) stays inside it.
    A global profile still works if the user types its name."""
    summaries = foundation.get("modelSummaries", [])
    ids = [m["modelId"] for m in summaries if "ON_DEMAND" in m.get("inferenceTypesSupported", [])]
    text_models = {m["modelId"] for m in summaries}
    for profile in profiles.get("inferenceProfileSummaries", []):
        name = profile["inferenceProfileId"]
        runs = {m.get("modelArn", "").rpartition("/")[2] for m in profile.get("models", [])}
        if not name.startswith("global.") and runs & text_models:
            ids.append(name)
    return ids


# Which models Bedrock offers, and under what names, differs by Region and by
# endpoint, but its errors say only that the model does not exist.


def _bedrock_hint(provider: Provider, model: str, error: str) -> str:
    """What to change in the config file when Bedrock does not know a model by
    this name here; empty for any other error. Asks AWS for the right name."""
    endpoint, region = bedrock_target(provider.base_url) or (None, None)
    unknown = endpoint == "mantle" and "HTTP 404" in error
    needs_profile = endpoint == "runtime" and "HTTP 400" in error and "on-demand throughput" in error
    if not (unknown or needs_profile):
        return ""
    plain = re.sub(r"^[a-z-]+\.(?=[a-z]+\.)", "", model)  # us.anthropic.claude-... -> anthropic.claude-...
    try:
        offered = _bedrock_models(provider, f"https://bedrock.{region}.amazonaws.com", 10)
    except ProviderError:
        names = None
    else:
        names = [m for m in offered if m == plain or m.endswith("." + plain)]
    where = f"[providers.{provider.name}] in your config file"
    setting = 'endpoint = "runtime" and ' if unknown else ""
    if names:
        others = f" (or {', '.join(names[1:])})" if names[1:] else ""
        return f'In {region} this model is on the "runtime" endpoint: set {setting}model = "{names[0]}"{others} under {where}.'
    if names is None:
        change = 'endpoint = "runtime"' if unknown else f'a model name with a geography in front, such as "us.{plain}",'
        return f"Bedrock offers different models in each Region and on each endpoint. Try {change} under {where}."
    return (
        f'The "runtime" endpoint in {region} does not list this model either, except possibly as "global.{plain}", which '
        f"may process a request in any Region in the world. Try another region under {where}."
    )


def _with_bedrock_hint(send):
    """Add _bedrock_hint to the errors of a function that sends a conversation."""

    @functools.wraps(send)
    def wrapped(provider: Provider, messages: list[dict], model: str | None = None, *args, **kwargs):
        try:
            return send(provider, messages, model, *args, **kwargs)
        except ProviderError as e:
            hint = _bedrock_hint(provider, model or provider.model or "", str(e))
            if not hint:
                raise
            raise ProviderError(f"{e}\n{hint}") from None

    return wrapped


def relayed_models(provider: Provider, timeout: float = 30) -> dict[str, str]:
    """Models on a local Ollama server that are actually run on a remote host,
    mapped to the name the remote host knows them by.

    Uses Ollama's native model list, which is the only place this is reported.
    Returns nothing for servers that are not Ollama.
    """
    url = provider.base_url.removesuffix("/v1") + "/api/tags"
    try:
        data = _request(provider, "", timeout=timeout, url=url)
    except ProviderError:
        return {}
    return {m["name"]: m.get("remote_model") or m["name"] for m in data.get("models", []) if m.get("remote_host")}


_sizes: dict[tuple[str, str], float | None] = {}  # (server, model) -> billions of parameters


def model_size(provider: Provider, model: str, timeout: float = 30) -> float | None:
    """How many billion parameters a model has, where the server says: Ollama does, the user's own or its cloud."""
    root = "https://ollama.com" if provider.base_url == "https://ollama.com/v1" else _ollama_root(provider)
    if not root:
        return None
    if (root, model) not in _sizes:
        try:
            data = _request(provider, "", {"model": model}, timeout, url=root + "/api/show")
        except ProviderError:
            return None
        details = data.get("details") if isinstance(data, dict) else None
        # "27.3B" from a server of the user's own, "744000000000" from Ollama's cloud.
        said = re.fullmatch(r"([\d.]+)\s*([MBT]?)", str((details or {}).get("parameter_size") or "").strip().upper())
        try:
            _sizes[(root, model)] = float(said[1]) * {"": 1e-9, "M": 0.001, "B": 1, "T": 1000}[said[2]] if said else None
        except ValueError:
            _sizes[(root, model)] = None
    return _sizes[(root, model)]


def _relayed_as(model: str, relayed: dict[str, str]) -> str | None:
    return relayed.get(model) or (relayed.get(f"{model}:latest") if ":" not in model else None)


def local_models(provider: Provider, timeout: float = 30) -> list[str]:
    """Like list_models, but without models a local server relays elsewhere."""
    models = list_models(provider, timeout)
    if provider.is_local:
        relayed = relayed_models(provider, timeout)
        models = [m for m in models if not _relayed_as(m, relayed)]
    return models


# ---- data retention on Amazon Bedrock ----
#
# AWS keeps the setting per account, per Region, and separately for each of the
# two endpoints. It does not belong to an API key: two keys of one account see
# the same setting in the same Region. This program sends no Bedrock project, so
# the setting in effect is the account's, else the model's default.


@dataclass(frozen=True)
class Retention:
    """What AWS reports about keeping the prompts and replies of one connection."""

    mode: str  # one of RETENTION_MODES
    source: str  # what set it: "account", "project" or "model_default"
    endpoint: str  # "runtime" or "mantle"
    region: str
    allowed: tuple[str, ...] = ()  # the modes the model can run under; empty: not reported (runtime)

    @property
    def zero(self) -> bool:
        """Nothing is kept, by AWS's account of it. A model that can run under
        "none" keeps nothing in any mode, AWS says; the mode is what a model is allowed."""
        return self.mode == "none" or "none" in self.allowed

    def describe(self) -> str:
        if self.mode == "none":
            meaning = "zero retention; models that need more are refused"
        elif self.zero:
            meaning = "AWS keeps nothing for this model in any mode, but the account does not require that"
        elif self.mode == "default":
            meaning = "the model's own policy applies" if self.allowed else "each model's own policy applies"
            meaning += "; AWS may keep prompts and replies"
        else:
            meaning = "AWS may keep prompts and replies for up to 30 days and review them"
            meaning += "" if self.allowed else ", for models that require it, such as Claude Fable"
        return f"{self.mode}: {meaning} (bedrock-{self.endpoint}, {self.region})"


def read_retention(provider: Provider, model: str | None = None, timeout: float = 30) -> Retention | None:
    """The data retention setting AWS reports, or None when this is not Amazon
    Bedrock. The request carries the API key and, on Mantle, the model's name."""
    endpoint, region = bedrock_target(provider.base_url) or (None, None)
    model = model or provider.model
    if not endpoint:
        return None
    if endpoint == "runtime":
        data = _request(provider, "", timeout=timeout, url=f"https://bedrock.{region}.amazonaws.com/data-retention")
        info = data if isinstance(data, dict) else {}
        source = "account"
    else:
        if not model:
            raise ProviderError("AWS reports data retention per model on this endpoint; choose a model")
        url = f"https://bedrock-mantle.{region}.api.aws/v1/models/{urllib.parse.quote(model, safe='')}"
        data = _request(provider, "", timeout=timeout, url=url)
        info = data.get("data_retention") if isinstance(data, dict) else None
        info = info if isinstance(info, dict) else {}
        source = str(info.get("source") or "")
    mode = info.get("mode")
    if mode == "inherit":  # never set
        mode, source = "default", "model_default"
    if mode not in RETENTION_MODES:
        raise ProviderError(f"AWS gave no data retention mode this program knows (it said: {mode!r})")
    return Retention(mode, source, endpoint, region, tuple(m for m in info.get("allowed_modes") or () if isinstance(m, str)))


def retention_line(provider: Provider, model: str | None = None, timeout: float = 10) -> str:
    """One line for the user about a Bedrock connection's data retention; empty for any other provider."""
    try:
        found = read_retention(provider, model, timeout)
    except ProviderError as e:
        return f"data retention could not be read from AWS: {e}"
    return f"data retention {found.describe()}" if found else ""


RETENTION_SECONDS = 300  # how long an answer from AWS is relied on before it is asked again
_within_limit: dict[tuple[Provider, str], float] = {}  # (connection, model) -> when AWS last confirmed it


def check_retention(provider: Provider, model: str, timeout: float = 30) -> None:
    """Raise unless AWS reports no more data retention than the user's limit
    for this connection. Called before every prompt; AWS is asked again every
    few minutes, since the setting can be changed while this program runs."""
    limit = provider.retention
    if not limit:
        return
    confirmed = _within_limit.get((provider, model))
    if confirmed is not None and time.monotonic() - confirmed < RETENTION_SECONDS:
        return
    refused = f"not sent: '{provider.name}' is limited to data retention '{limit}'"
    try:
        found = read_retention(provider, model, timeout)
    except ProviderError as e:
        raise ProviderError(f"{refused}, and the setting could not be confirmed with AWS ({e})") from None
    if found is None:
        raise ProviderError(f"{refused}, which can be confirmed only on Amazon Bedrock's own endpoints")
    if RETENTION_MODES.index(found.mode) > RETENTION_MODES.index(limit):
        raise ProviderError(
            f"{refused}, but AWS reports '{found.mode}' for bedrock-{found.endpoint} in {found.region}. Change the "
            f"setting in AWS (it is separate for each Region and endpoint), or the limit in your config file."
        )
    _within_limit[(provider, model)] = time.monotonic()


def check_model(provider: Provider, model: str | None, timeout: float = 30) -> str:
    """The model to use, after confirming that a local provider would really run it
    locally, and that a connection with a data retention limit is within it."""
    model = model or provider.model
    if not model:
        raise ProviderError(f"no model configured for provider '{provider.name}'")
    remote_name = _relayed_as(model, relayed_models(provider, timeout)) if provider.is_local else None
    if remote_name:
        raise ProviderError(
            f"'{model}' is a cloud model, but '{provider.name}' is the provider for models that run on this "
            f"machine, and it only runs those. Pick a cloud provider instead; for Ollama's cloud that is: "
            f"--provider ollama_cloud --model {remote_name}"
        )
    check_retention(provider, model, timeout)
    return model


# Amazon Bedrock serves Anthropic's models through Anthropic's own Messages
# protocol, at a different path on the same host. On the runtime endpoint they
# are named by inference profile: us.anthropic.claude-..., global.anthropic....
_ANTHROPIC_PROFILE = re.compile(r"(?:[a-z-]+\.)?anthropic\.")
_ANTHROPIC_HEADERS = {"anthropic-version": "2023-06-01"}


def _anthropic_url(provider: Provider, model: str) -> str | None:
    """Where to send a request for this model if it needs the Messages protocol."""
    endpoint, region = bedrock_target(provider.base_url) or (None, None)
    if endpoint == "mantle" and model.startswith("anthropic."):
        return f"https://bedrock-mantle.{region}.api.aws/anthropic/v1/messages"
    if endpoint == "runtime" and _ANTHROPIC_PROFILE.match(model):
        return f"https://bedrock-runtime.{region}.amazonaws.com/anthropic/v1/messages"
    return None


def anthropic_body(model: str, messages: list[dict], tools: list[dict] | None, max_tokens: int) -> dict:
    """An OpenAI-style conversation as a Messages request.

    Only text and tool calls are carried over. The model's earlier reasoning is
    never sent back: its reasoning blocks are valid only while everything before
    them is unchanged, and this program rewrites the system prompt every turn."""
    system: list[str] = []
    out: list[dict] = []

    def add(role: str, blocks: list[dict]) -> None:
        if out and out[-1]["role"] == role:
            out[-1]["content"] += blocks  # tool results for one reply must share a message
        else:
            out.append({"role": role, "content": blocks})

    for m in messages:
        content = m.get("content") or ""
        if not isinstance(content, str):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        role = m["role"]
        if role == "system" and not out:
            system.append(content)
        elif role == "tool":
            add("user", [{"type": "tool_result", "tool_use_id": m.get("tool_call_id", ""), "content": content}])
        elif role == "assistant":
            blocks: list[dict] = [{"type": "text", "text": content}] if content.strip() else []
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                try:
                    given = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    given = {}
                given = given if isinstance(given, dict) else {}
                blocks.append({"type": "tool_use", "id": call.get("id", ""), "name": fn.get("name", ""), "input": given})
            add("assistant", blocks or [{"type": "text", "text": "(no reply)"}])
        elif content.strip():  # user, or an instruction given part-way through
            add("user", [{"type": "text", "text": content}])

    body: dict = {"model": model, "max_tokens": max_tokens, "messages": out}
    if system:
        body["system"] = "\n\n".join(system)
    if tools:
        body["tools"] = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}},
            }
            for t in tools
        ]
    return body


def _anthropic_bodies(body: dict, effort: str | None = None) -> list[dict]:
    """The request to try first, then the plain one. The first asks for a
    readable summary of the model's reasoning, which older models reject."""
    asked = {**body, "thinking": {"type": "adaptive", "display": "summarized"}}
    if effort:
        asked["output_config"] = {"effort": effort}
    return [asked, body]


def _anthropic_message(blocks: list[dict], stop_reason: str | None, details: dict | None = None) -> dict:
    """Finished Messages content blocks as an OpenAI-style assistant message."""
    text = "".join(b.get("text") or "" for b in blocks if b.get("type") == "text")
    thinking = "".join(b.get("thinking") or "" for b in blocks if b.get("type") == "thinking")
    calls = [b for b in blocks if b.get("type") == "tool_use"]
    if stop_reason == "refusal" and not text.strip():
        why = (details or {}).get("explanation") or (details or {}).get("category") or "no reason given"
        raise ProviderError(f"the model declined this request ({why})")
    message: dict = {"role": "assistant", "content": text}
    if thinking:
        message["thinking"] = thinking
    if calls:
        message["tool_calls"] = [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in calls
        ]
    return message


def _anthropic_chat(provider: Provider, url: str, bodies: list[dict], timeout: float) -> dict:
    for i, body in enumerate(bodies):
        try:
            with _open(provider, url, body, timeout, extra=_ANTHROPIC_HEADERS) as resp:
                data = json.load(resp)
            break
        except ProviderError as e:
            if "HTTP 400" not in str(e) or i == len(bodies) - 1:
                raise
    try:
        blocks = [
            {**b, "arguments": json.dumps(b.get("input") or {})} if b.get("type") == "tool_use" else b
            for b in data["content"]
        ]
        message = _anthropic_message(blocks, data.get("stop_reason"), data.get("stop_details"))
    except (KeyError, TypeError):
        raise ProviderError(f"unexpected response shape: {json.dumps(data)[:300]}") from None
    reasoning = message.pop("thinking", "")
    if reasoning:
        message["reasoning_content"] = reasoning
    return {**message, "finish_reason": "length" if data.get("stop_reason") == "max_tokens" else "stop"}


def _anthropic_stream(provider: Provider, url: str, bodies: list[dict], timeout: float, on_text, on_thinking, on_call, on_open):
    blocks: dict[int, dict] = {}  # stream index -> content block being assembled
    stop_reason = None
    details = None
    for i, body in enumerate(bodies):
        try:
            with _open(provider, url, {**body, "stream": True}, timeout, extra=_ANTHROPIC_HEADERS) as resp:
                on_open(lambda: _cut(resp))
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:].strip())
                    kind = event.get("type")
                    if kind == "error":
                        raise ProviderError(f"provider error mid-stream: {json.dumps(event.get('error'))[:300]}")
                    if kind == "content_block_start":
                        start = event.get("content_block") or {}
                        block = blocks[event.get("index", 0)] = {**start, "arguments": ""}
                        if block.get("type") == "tool_use":
                            on_call(block.get("name", ""))
                        for key, tell in (("text", on_text), ("thinking", on_thinking)):
                            if block.get("type") == key and block.get(key):
                                tell(block[key])
                    elif kind == "content_block_delta":
                        block = blocks.setdefault(event.get("index", 0), {"type": "text", "text": "", "arguments": ""})
                        delta = event.get("delta") or {}
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            block["text"] = (block.get("text") or "") + delta["text"]
                            on_text(delta["text"])
                        elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                            block["thinking"] = (block.get("thinking") or "") + delta["thinking"]
                            on_thinking(delta["thinking"])
                        elif delta.get("type") == "input_json_delta":
                            block["arguments"] += delta.get("partial_json") or ""
                    elif kind == "message_delta":
                        stop_reason = (event.get("delta") or {}).get("stop_reason") or stop_reason
                        details = (event.get("delta") or {}).get("stop_details") or details
            break
        except ProviderError as e:
            if "HTTP 400" not in str(e) or i == len(bodies) - 1:
                raise
    done = [blocks[k] for k in sorted(blocks)]
    for block in done:
        if block.get("type") == "tool_use":
            block["arguments"] = block["arguments"] or json.dumps(block.get("input") or {})
    return {**_anthropic_message(done, stop_reason, details), "finish_reason": "length" if stop_reason == "max_tokens" else "stop"}


# ---- an Ollama server of the user's own ----
#
# Through its OpenAI-compatible API an Ollama server uses whatever context
# window it was started with, often a few thousand tokens, and drops the start
# of a longer prompt without saying so: the system prompt goes first, then the
# early conversation. Its own API takes the window with each request and can
# be told to refuse a prompt that does not fit, so that is the one used.

REPLY_TOKENS = 16_384  # of the window, kept free for the reply (a quarter of a small window)
_UNKNOWN = 10**9
_limits: dict[tuple[str, str], int] = {}  # (server, model) -> the model's own limit; 0: not Ollama


def reply_room(window: int) -> int:
    return min(REPLY_TOKENS, window // 4)


def _ollama_root(provider: Provider) -> str | None:
    """Where the server's own API would be, if this could be an Ollama server
    the user runs: on this machine, or reached over plain HTTP, which no hosted
    service is."""
    if provider.is_local or provider.base_url.startswith("http://"):
        return provider.base_url.removesuffix("/v1")
    return None


def context_window(provider: Provider, model: str, timeout: float = 30) -> int | None:
    """The context window, in tokens, that requests to this model ask for, or
    None when the provider is not an Ollama server of the user's own.

    It is what context_tokens needs with room for a reply, and never more than
    the model itself supports. Everything sent must fit in it: the system
    prompt, the tool descriptions, the conversation and the reply."""
    root = _ollama_root(provider)
    if not root:
        return None
    limit = _limits.get((root, model))
    if limit is None:
        try:
            data = _request(provider, "", {"model": model}, timeout, url=root + "/api/show")
        except ProviderError as e:
            if str(e).startswith(("cannot reach", "timed out", "connection to")):
                return None  # no answer for now; ask again next time
            data = None
        info = data.get("model_info") if isinstance(data, dict) else None
        if isinstance(info, dict):
            sizes = [v for k, v in info.items() if k.endswith(".context_length") and isinstance(v, int)]
            limit = max(sizes) if sizes and max(sizes) > 0 else _UNKNOWN
        else:
            limit = 0
        _limits[(root, model)] = limit
    if not limit:
        return None
    return min(limit, provider.context_tokens + min(REPLY_TOKENS, provider.context_tokens // 3))


def ollama_body(model: str, messages: list[dict], tools: list[dict] | None, window: int, max_tokens: int | None = None) -> dict:
    """An OpenAI-style conversation as a request to Ollama's own chat API."""
    names: dict[str, str] = {}  # tool call id -> tool name, which is what Ollama labels a result with
    out: list[dict] = []
    for m in messages:
        content = m.get("content") or ""
        if not isinstance(content, str):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if m["role"] == "assistant":
            calls = []
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                names[call.get("id", "")] = fn.get("name", "")
                try:
                    given = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    given = {}
                calls.append({"function": {"name": fn.get("name", ""), "arguments": given if isinstance(given, dict) else {}}})
            out.append({"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})})
        elif m["role"] == "tool":
            out.append({"role": "tool", "content": content, "tool_name": names.get(m.get("tool_call_id", ""), "")})
        else:
            out.append({"role": m["role"], "content": content})
    options: dict = {"num_ctx": window}
    if max_tokens is not None:
        options["num_predict"] = max_tokens
    # truncate and shift off: a prompt that does not fit is an error, not a prompt
    # shortened unseen, and the window is not slid along while the model writes.
    body: dict = {"model": model, "messages": out, "options": options, "truncate": False, "shift": False}
    if tools:
        body["tools"] = tools
    return body


def _ollama_message(chunks, window: int, on_text, on_thinking, on_call) -> dict:
    """The pieces of an Ollama reply (one, when it was not streamed) as an OpenAI-style message."""
    text: list[str] = []
    thinking: list[str] = []
    calls: list[dict] = []
    reason, used = None, 0
    for chunk in chunks:
        if chunk.get("error"):
            raise ProviderError(f"provider error mid-stream: {json.dumps(chunk['error'])[:300]}")
        part = chunk.get("message") or {}
        if part.get("thinking"):
            thinking.append(part["thinking"])
            on_thinking(part["thinking"])
        if part.get("content"):
            text.append(part["content"])
            on_text(part["content"])
        for call in part.get("tool_calls") or []:
            fn = call.get("function") or {}
            given = fn.get("arguments")
            on_call(fn.get("name", ""))
            calls.append(
                {
                    "id": call.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": fn.get("name", ""),
                        "arguments": given if isinstance(given, str) else json.dumps(given or {}),
                    },
                }
            )
        if chunk.get("done"):
            reason = chunk.get("done_reason")
            used = (chunk.get("prompt_eval_count") or 0) + (chunk.get("eval_count") or 0)
    message: dict = {"role": "assistant", "content": "".join(text)}
    if thinking:
        message["thinking"] = "".join(thinking)
    if calls:
        message["tool_calls"] = calls
    # Some versions slide the window anyway and still say "stop"; the counts give it away.
    message["finish_reason"] = "length" if reason == "length" or used >= window - 8 else "stop"
    return message


def _ollama_chat(provider: Provider, body: dict, window: int, timeout: float, effort: str | None) -> dict:
    url = _ollama_root(provider) + "/api/chat"
    quiet = lambda _: None  # noqa: E731
    data = None
    if effort:
        try:
            data = _request(provider, "", {**body, "stream": False, "think": effort}, timeout, url=url)
        except ProviderError as e:
            if "HTTP 400" not in str(e):
                raise
    data = data or _request(provider, "", {**body, "stream": False}, timeout, url=url)
    try:
        message = _ollama_message([data], window, quiet, quiet, quiet)
    except (AttributeError, TypeError):
        raise ProviderError(f"unexpected response shape: {json.dumps(data)[:300]}") from None
    reasoning = message.pop("thinking", "")
    if reasoning:
        message["reasoning_content"] = reasoning
    return message


def _ollama_stream(provider: Provider, body: dict, window: int, timeout: float, on_text, on_thinking, on_call, on_open) -> dict:
    with _open(provider, _ollama_root(provider) + "/api/chat", {**body, "stream": True}, timeout) as resp:
        on_open(lambda: _cut(resp))
        lines = (raw.strip() for raw in resp)
        return _ollama_message((json.loads(line) for line in lines if line), window, on_text, on_thinking, on_call)


@_with_bedrock_hint
def chat(
    provider: Provider,
    messages: list[dict],
    model: str | None = None,
    max_tokens: int | None = None,
    timeout: float = 60,
    reasoning_effort: str | None = None,
) -> dict:
    """Send a chat completion and return the assistant message dict, with the
    reason the model stopped under "finish_reason" ("length": it ran out of max_tokens).

    reasoning_effort ("low" or "high") asks a thinking model to think less or
    more. It is a request: a provider or model that rejects it is asked again without it."""
    model = check_model(provider, model, timeout)
    url = _anthropic_url(provider, model)
    if url:
        plain = anthropic_body(model, messages, None, max_tokens or 16_000)
        return _anthropic_chat(provider, url, _anthropic_bodies(plain, reasoning_effort), timeout)
    window = context_window(provider, model, timeout)
    if window:
        return _ollama_chat(provider, ollama_body(model, messages, None, window, max_tokens), window, timeout, reasoning_effort)
    body: dict = {"model": model, "messages": messages, "stream": False}
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    try:
        asked = {**body, "reasoning_effort": reasoning_effort}
        data = _request(provider, "/chat/completions", asked, timeout=timeout) if reasoning_effort else None
    except ProviderError as e:
        if "HTTP 400" not in str(e) and "HTTP 422" not in str(e):
            raise
        data = None
    data = data or _request(provider, "/chat/completions", body, timeout=timeout)
    try:
        return {**data["choices"][0]["message"], "finish_reason": data["choices"][0].get("finish_reason")}
    except (KeyError, IndexError, TypeError):
        raise ProviderError(f"unexpected response shape: {json.dumps(data)[:300]}") from None


def _cut(resp) -> None:
    """End a response another thread is reading. Closing it would not wake a
    read that is waiting; shutting the socket down does."""
    try:
        resp.fp.raw._sock.shutdown(socket.SHUT_RDWR)
    except (AttributeError, OSError):
        pass  # already over


@_with_bedrock_hint
def chat_stream(
    provider: Provider,
    messages: list[dict],
    model: str | None = None,
    tools: list[dict] | None = None,
    on_text: Callable[[str], None] = lambda delta: None,
    on_thinking: Callable[[str], None] = lambda delta: None,
    timeout: float = 600,
    on_call: Callable[[str], None] = lambda name: None,
    on_open: Callable[[Callable[[], None]], None] = lambda cut: None,
) -> dict:
    """Stream a chat completion. Calls on_text for each piece of the reply and
    on_thinking for each piece of the model's reasoning, and returns the
    complete assistant message, including any tool calls.

    Reasoning is returned under the non-standard key "thinking". It is for
    display only: remove it before sending the message back to a provider.
    So is "finish_reason", which is "length" when the reply ran into a limit
    (the provider's on output, or the context window) and is not whole: a tool
    call in such a reply may be missing part of its arguments.

    timeout is how long the provider may send nothing at all: a model writing
    a long tool call can be silent for minutes. on_call is given the name of
    each tool the model starts to call. on_open is given a function that cuts
    the connection from another thread, which ends the stream where it is;
    the caller then knows the message is not whole."""
    model = check_model(provider, model, min(timeout, 30))
    url = _anthropic_url(provider, model)
    if url:
        bodies = _anthropic_bodies(anthropic_body(model, messages, tools, 64_000))
        return _anthropic_stream(provider, url, bodies, timeout, on_text, on_thinking, on_call, on_open)
    window = context_window(provider, model, min(timeout, 30))
    if window:
        body = ollama_body(model, messages, tools, window)
        return _ollama_stream(provider, body, window, timeout, on_text, on_thinking, on_call, on_open)
    body: dict = {"model": model, "messages": messages, "stream": True}
    if tools:
        body["tools"] = tools

    text: list[str] = []
    thinking: list[str] = []
    calls: list[dict] = []
    slots: dict[int, dict] = {}  # stream index -> call being assembled
    finish = None
    with _open(provider, provider.base_url + "/chat/completions", body, timeout) as resp:
        on_open(lambda: _cut(resp))
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("error"):
                raise ProviderError(f"provider error mid-stream: {json.dumps(chunk['error'])[:300]}")
            for choice in chunk.get("choices") or []:
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(reasoning, str) and reasoning:
                    thinking.append(reasoning)
                    on_thinking(reasoning)
                if delta.get("content"):
                    text.append(delta["content"])
                    on_text(delta["content"])
                for part in delta.get("tool_calls") or []:
                    index = part.get("index", 0)
                    call = slots.get(index)
                    # Some servers reuse index 0 for every call; a new id means a new call.
                    if call is None or (part.get("id") and call["id"] and part["id"] != call["id"]):
                        call = slots[index] = {"id": "", "name": "", "arguments": ""}
                        calls.append(call)
                    fn = part.get("function") or {}
                    if fn.get("name") and not call["name"]:
                        on_call(fn["name"])
                    call["id"] = call["id"] or part.get("id") or ""
                    call["name"] += fn.get("name") or ""
                    call["arguments"] += fn.get("arguments") or ""

    message: dict = {"role": "assistant", "content": "".join(text), "finish_reason": "length" if finish == "length" else "stop"}
    if thinking:
        message["thinking"] = "".join(thinking)
    if calls:
        message["tool_calls"] = [
            {
                "id": c["id"] or f"call_{i}",
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"] or "{}"},
            }
            for i, c in enumerate(calls)
        ]
    return message
