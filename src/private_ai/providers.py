"""Provider definitions and local configuration.

Every provider is reached through the OpenAI-compatible chat completions
protocol, so one small client covers all of them and users can add any other
compatible endpoint in their config file.

Configuration lives only on this machine:

    ~/.config/private_ai/config.toml     (or $PRIVATE_AI_CONFIG)

    default_provider = "fireworks"       # used by `private-ai chat`; default is local ollama
    FIREWORKS_API_KEY = "fw_..."         # simplest: same names as the environment variables
    BEDROCK_API_KEY = "..."              # or AWS_BEARER_TOKEN_BEDROCK, the name AWS uses
    BASETEN_API_KEY = "..."

    [providers.fireworks]
    model = "accounts/fireworks/models/..."
    context_tokens = 100000              # conversation size before older parts are summarised

    [providers.bedrock]
    region = "us-east-1"                 # each Region offers different models

    [providers.my_server]                # any OpenAI-compatible endpoint
    base_url = "http://localhost:8080/v1"

There can be several connections to one provider, each with its own name, key
and settings. "type" says which built-in provider it is a connection to:

    [providers.bedrock_zdr]              # the name to use it by
    type = "bedrock"
    api_key = "..."                      # or key_env = "MY_NAME"; without either, the type's own key
    region = "us-east-2"
    endpoint = "runtime"                 # Bedrock only: "mantle" (default) or "runtime"
    retention = "none"                   # Bedrock only: the most data retention you accept
    model = "us.anthropic.claude-opus-5-5"

"retention" is a limit this program enforces: it asks AWS for the setting in
effect and sends nothing while that keeps more than the limit, or cannot be read
(see client.check_retention).

An API key in the environment (see ``key_env``) takes precedence over the file.
A provider entry may also set ``api_key`` directly. A connection with a "type"
and a key of its own uses only that one: the type's key, in the environment or
the file, never replaces it.
"""

from __future__ import annotations

import ipaddress
import os
import re
import stat
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit


# Amazon Bedrock's data retention modes, from the least kept to the most.
# "default" is each model's own policy. "aws_review" lets AWS keep prompts and
# replies for up to 30 days and review them, for the models that require it.
# "provider_data_share" is an older name AWS treats much the same.
RETENTION_MODES = ("none", "default", "aws_review", "provider_data_share")
_BEDROCK_HOST = re.compile(r"bedrock-(?:(runtime)\.([a-z0-9-]+)\.amazonaws\.com|(mantle)\.([a-z0-9-]+)\.api\.aws)")


def bedrock_target(base_url: str) -> tuple[str, str] | None:
    """("runtime" or "mantle", Region) when this is an Amazon Bedrock endpoint."""
    parts = urlsplit(base_url)
    m = _BEDROCK_HOST.fullmatch(parts.hostname or "") if parts.scheme == "https" else None
    return (m[1] or m[3], m[2] or m[4]) if m else None


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    key_env: str | None = None  # environment variable holding the API key
    key_aliases: tuple[str, ...] = ()  # other names the same key is accepted under
    api_key: str | None = None
    model: str | None = None  # None: use the first model the endpoint lists
    # How much conversation to send before the earlier part is replaced by a
    # summary. An estimate, kept well under most models' limits; it also caps
    # what each message costs.
    context_tokens: int = 48_000
    # The provider's own published data-handling policy. This program cannot
    # verify these claims; the URL is here so the user can.
    policy_url: str | None = None
    policy_note: str | None = None
    # The built-in provider this is a connection to. None: an endpoint of the user's own.
    type: str | None = None
    # Bedrock only: the most data retention the user accepts. None: no limit, only reported.
    retention: str | None = None

    @property
    def is_local(self) -> bool:
        """True when requests never leave this machine."""
        host = urlsplit(self.base_url).hostname or ""
        if host == "localhost":
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    @property
    def needs_key(self) -> bool:
        return self.key_env is not None and not self.is_local


def _bedrock_url(region: str, endpoint: str) -> str:
    """bedrock-mantle is the endpoint a Bedrock API key is made for, and lists its own
    models. bedrock-runtime is older and the only one that accepts cross-Region
    inference profiles (us.zai.glm-5.4, ...), which some models, Claude Fable 5.2
    among them, can only be used through."""
    if endpoint == "runtime":
        return f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1"
    return f"https://bedrock-mantle.{region}.api.aws/v1"


def _builtin(bedrock_region: str) -> dict[str, Provider]:
    providers = [
        Provider(
            name="ollama",
            base_url=os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434") + "/v1",
            policy_note="Local model: prompts never leave this machine.",
        ),
        Provider(
            name="ollama_cloud",
            base_url="https://ollama.com/v1",
            key_env="OLLAMA_API_KEY",
            policy_url="https://ollama.com/cloud",
            policy_note="Provider states it does not log or retain prompts or responses.",
        ),
        Provider(
            name="fireworks",
            base_url="https://api.fireworks.ai/inference/v1",
            key_env="FIREWORKS_API_KEY",
            # The model list includes routers and models an account may not be able to
            # call, so "first listed" is unreliable here.
            model="accounts/fireworks/models/glm-5p3-flash",
            policy_url="https://docs.fireworks.ai/guides/security_compliance/data_handling",
            policy_note="Provider states it does not store or train on prompts for open models.",
        ),
        Provider(
            name="baseten",
            base_url="https://inference.baseten.co/v1",  # its Model APIs: shared endpoints, open models
            key_env="BASETEN_API_KEY",
            # The list is alphabetical, so "first listed" is no one's choice. Others worth
            # naming in the config file: moonshotai/Kimi-K3.1-Pro (stronger, dearer) and
            # deepseek-ai/DeepSeek-V4.1-Flash-1214 (cheaper).
            model="zai-org/GLM-5.4",
            policy_url="https://www.baseten.co/security-practices/",
            policy_note=(
                "Provider states its Model APIs keep no prompts or responses once a reply "
                "completes, and that it does not train on them."
            ),
        ),
        Provider(
            name="bedrock",
            base_url=_bedrock_url(bedrock_region, "mantle"),
            key_env="AWS_BEARER_TOKEN_BEDROCK",  # the name AWS's own tools use
            key_aliases=("BEDROCK_API_KEY",),
            # An open-weights model: AWS keeps prompts for up to 30 days for some
            # OpenAI and Anthropic models, so "first listed" is not a safe default.
            model="zai.glm-5",
            policy_url="https://docs.aws.amazon.com/bedrock/latest/userguide/data-protection.html",
            policy_note=(
                "Provider states it does not train on prompts or share them with model makers. "
                "It may keep them up to 30 days for some OpenAI and Anthropic models."
            ),
        ),
    ]
    return {p.name: replace(p, type=p.name) for p in providers}


def config_path() -> Path:
    override = os.environ.get("PRIVATE_AI_CONFIG")
    if override:
        return Path(override)
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "private_ai" / "config.toml"


_COPIED = {"base_url", "key_env", "api_key", "model", "context_tokens", "retention"}  # settings that are fields of Provider
_OTHER_KEYS = {"type", "region", "endpoint"}


def config_warnings(path: Path | None = None) -> list[str]:
    """Problems with the config file that the user should know about."""
    path = path or config_path()
    if not path.exists():
        return []
    warnings = []
    if os.name == "posix" and path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        warnings.append(f"{path} is readable by other users; run: chmod 600 {path}")
    with path.open("rb") as f:
        settings = tomllib.load(f).get("providers", {})
    for name, entry in settings.items():
        # A misspelt "retention" or "api_key" would otherwise be a limit or a key that silently does not apply.
        unknown = sorted(entry.keys() - _COPIED - _OTHER_KEYS)
        if unknown:
            warnings.append(f"{path}: provider '{name}' has settings this program does not know: {', '.join(unknown)}")
    return warnings


def default_provider_name(path: Path | None = None) -> str:
    path = path or config_path()
    if path.exists():
        with path.open("rb") as f:
            return tomllib.load(f).get("default_provider", "ollama")
    return "ollama"


def load_providers(path: Path | None = None) -> dict[str, Provider]:
    """Built-in providers merged with the user's config file and environment."""
    path = path or config_path()
    config: dict = {}
    if path.exists():
        with path.open("rb") as f:
            config = tomllib.load(f)
    settings: dict[str, dict] = config.get("providers", {})

    region = (
        settings.get("bedrock", {}).get("region")
        or os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or "us-west-2"
    )
    builtin = _builtin(region)
    providers = dict(builtin)

    for name, entry in settings.items():
        where = f"{path}: provider '{name}'"
        kind = entry.get("type") or (name if name in builtin else None)
        if kind and kind not in builtin:
            raise ValueError(f"{where}: unknown type '{kind}'; known: {', '.join(builtin)}")
        if name in builtin and kind != name:
            raise ValueError(f"{where} is built in and cannot be of type '{kind}'; give the connection another name")
        fields = {k: entry[k] for k in _COPIED if k in entry}
        if "endpoint" in entry and (kind != "bedrock" or "base_url" in entry):
            raise ValueError(f"{where}: endpoint is for Amazon Bedrock connections without a base_url")
        if kind == "bedrock" and "base_url" not in entry:
            endpoint = entry.get("endpoint", "mantle")
            if endpoint not in ("mantle", "runtime"):
                raise ValueError(f"{where}: endpoint must be mantle or runtime")
            fields["base_url"] = _bedrock_url(entry.get("region") or region, endpoint)
        if kind:
            if name != kind and "key_env" in entry:
                fields["key_aliases"] = ()  # names for the type's own key, not for this one
            providers[name] = replace(builtin[kind], name=name, **fields)
        elif "base_url" in fields:
            providers[name] = Provider(name=name, **fields)
        else:
            raise ValueError(f"{where} needs a type ({', '.join(builtin)}) or a base_url")
        limit = entry.get("retention")
        if limit is not None:
            if limit not in RETENTION_MODES[:3]:
                raise ValueError(f"{where}: retention must be one of: {', '.join(RETENTION_MODES[:3])}")
            if not bedrock_target(providers[name].base_url):
                raise ValueError(f"{where}: retention can be checked only on Amazon Bedrock's own endpoints")

    for name, p in providers.items():  # built-in ones first, so a type's own key is known before it is shared
        own = settings.get(name, {})
        if p.type in (None, name) or "key_env" in own:
            # Key lookup order: environment, top-level NAME = "..." in the file, then api_key.
            names = ((p.key_env,) if p.key_env else ()) + p.key_aliases
            api_key = next((v for n in names for v in (os.environ.get(n), config.get(n)) if v), None) or p.api_key
        elif "api_key" in own:
            api_key = p.api_key
        else:
            api_key = providers[p.type].api_key
        p = replace(p, base_url=p.base_url.rstrip("/"), api_key=api_key)
        if p.type == "ollama" and not p.is_local:
            p = replace(p, policy_note=None)  # it says prompts stay on this machine
        providers[name] = p
    return providers
