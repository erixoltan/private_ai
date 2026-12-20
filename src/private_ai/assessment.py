"""How private, safe, available and smart the user's present setup is, as data.

assess() returns a plain JSON structure, and saves it as assessment.json in the
data folder for anything else that wants to show it. Nothing in it says how it
should look: status_line() and report() are two ways to show it, and another
(thermometers, an avatar) needs nothing but the same structure.

    {
      "schema": 1,
      "assessed": "2026-12-17T10:00:00",
      "scope": {"provider": ..., "model": ..., "conversation": ...},
      "components": {
        "model": {
          "label": "claude-opus-5-5 on bedrock_zdr",
          "active": true,                     false: shown, but not counted in "overall"
          "facts": {"place": "company", ...}, what was found; a component may have any
          "scores": {"privacy": {"level": 3, "basis": "checked", "by": "program", "why": "..."}}
        }, ...
      },
      "overall": {"privacy": {"level": 3, "because": "model", "complete": true}, ...},
      "issues": [{"component", "score", "severity": "harm" or "watch", "text", "fix"}],
      "ai": {"status": "done", "summary": ..., "by": ..., "at": ...}      see assessor.combine
    }

Levels go from 1 to 5 and more is better; LEVELS says what each one means. A
level of null means unknown. Unknown is never counted as good: "complete" is
then false, and the level shown has a question mark.

"basis" says how a level is known: checked (this program looked), contract or
policy (the provider says so, in its terms or on a web page), stated (the user
says so, in the config file), judged (an estimate) or unknown.

Each component comes from one plug-in, a function in PLUGINS that is given a
Context. A plug-in that fails is reported as unknown and stops nothing else.

The user can describe what the program cannot see in privacy.md, which a model
reads. What it made of that is added last, under its own rules: see assessor.py.

What the program cannot see can be said in the config file:

    [privacy]
    backup = "offsite"              # none, nearby, offsite, or tested (offsite, and restoring was tried)
    disk_encrypted = true

    [privacy.places]                # whose machine a host is: my_network, my_server or company
    "gpu.example.org" = "my_server" # or with a port: "localhost:9000", for a tunnel to somewhere else

    [privacy.terms.my_provider]     # what a provider you added promises
    retention = "none"              # none or kept
    training = "no"                 # no or yes
    basis = "contract"              # contract or policy

    [privacy.smart]                 # your own opinion of a model, 1 to 5
    "glm-5.4" = 5
"""

from __future__ import annotations

import configparser
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from private_ai import sandbox, search
from private_ai.client import ProviderError, Retention, model_size, read_retention
from private_ai.providers import Provider, bedrock_target, config_path
from private_ai.store import Store, _write_private

SCHEMA = 1
DIMENSIONS = ("privacy", "safety", "availability", "smart")
LEVELS = {
    "privacy": {
        5: "never leaves this computer",
        4: "stays on machines you run",
        3: "goes to a company that keeps nothing",
        2: "goes to a company that may keep it, or does not say",
        1: "goes to a company that may train on it",
    },
    "safety": {
        5: "everything that could do harm is confined or asked about",
        4: "one protection is missing",
        3: "a lost or misused computer would expose something",
        2: "much can happen without asking",
        1: "anything can happen without asking",
    },
    "availability": {
        5: "backed up elsewhere, and restoring has been tried",
        4: "backed up in another place",
        3: "one backup",
        2: "a synced copy or an old backup",
        1: "a single copy",
    },
    "smart": {
        5: "a frontier model",
        4: "a large model, beyond a 24GB GPU",
        3: "what a 24GB GPU can run",
        2: "what a small GPU can run",
        1: "what a laptop without a GPU can run",
    },
}
PLACES = ("my_network", "my_server", "company")
BACKUPS = {"none": 1, "nearby": 3, "offsite": 4, "tested": 5}
OLD_BACKUP_DAYS = 30
CACHE_SECONDS = 300
_QUICK = 8  # seconds to wait for an answer from outside


def score(level: int | None, why: str, basis: str = "checked", by: str = "program") -> dict:
    return {"level": level, "basis": basis if level else "unknown", "by": by, "why": why}


def issue(dimension: str, severity: str, text: str, fix: str) -> dict:
    """severity: "harm" for what can really hurt, "watch" for what is worth knowing."""
    return {"score": dimension, "severity": severity, "text": text, "fix": fix}


@dataclass
class Context:
    """What a plug-in may look at."""

    provider: Provider
    model: str
    store: Store
    trust: str = "ask"
    conversation: dict | None = None
    free_commands: bool = False  # the user lets this coding task run commands without asking
    settings: dict = field(default_factory=dict)  # [privacy] in the config file


# ---- settings ----


def settings(path: Path | None = None) -> dict:
    """[privacy] from the config file. Raises ValueError for one that cannot be
    understood: a claim about privacy is not to be half read."""
    path = path or config_path()
    if not path.exists():
        return {}
    with path.open("rb") as f:
        found = tomllib.load(f).get("privacy", {})

    def need(ok: bool, what: str) -> None:
        if not ok:
            raise ValueError(f"{path}: [privacy] {what}")

    need(isinstance(found, dict), "must be a section")
    unknown = sorted(found.keys() - {"backup", "disk_encrypted", "places", "terms", "smart", "assessor", "assessor_model"})
    need(not unknown, f"has settings this program does not know: {', '.join(unknown)}")
    need(found.get("backup", "none") in BACKUPS, f"backup must be one of: {', '.join(BACKUPS)}")
    need(isinstance(found.get("disk_encrypted", True), bool), "disk_encrypted must be true or false")
    for name in ("assessor", "assessor_model"):
        need(isinstance(found.get(name, ""), str), f"{name} must be text")
    for name in ("places", "terms", "smart"):
        need(isinstance(found.get(name, {}), dict), f"{name} must be a section")
    need(all(p in PLACES for p in found.get("places", {}).values()), f"places must be one of: {', '.join(PLACES)}")
    levels = found.get("smart", {}).values()
    need(all(type(v) is int and 1 <= v <= 5 for v in levels), "smart levels must be whole numbers from 1 to 5")
    for name, terms in found.get("terms", {}).items():
        allowed = {"retention": ("none", "kept"), "training": ("no", "yes"), "basis": ("contract", "policy")}
        need(isinstance(terms, dict) and not terms.keys() - allowed.keys(), f"terms.{name} can have retention, training and basis")
        for key, value in terms.items():
            need(value in allowed[key], f"terms.{name}: {key} must be one of: {', '.join(allowed[key])}")
    return found


# ---- where something is ----

_TAILNET = ipaddress.ip_network("100.64.0.0/10")  # what Tailscale and similar private networks use


def _addresses(host: str) -> list[str]:
    try:
        return [str(ipaddress.ip_address(host))]
    except ValueError:
        pass
    try:
        return [info[4][0].split("%")[0] for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]
    except OSError:
        return []


def place_of(url: str, places: dict) -> tuple[str, str]:
    """(place, basis): this_computer, my_network, my_server, company or unknown."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    stated = places.get(f"{host}:{parts.port}") or places.get(host)
    if stated and not bedrock_target(url):  # AWS is AWS, whatever the config file says
        return stated, "stated"
    if host == "localhost":
        return "this_computer", "checked"
    found = [ipaddress.ip_address(a) for a in _addresses(host)]
    if not found:
        return "unknown", "unknown"
    if all(a.is_loopback for a in found):
        return "this_computer", "checked"
    if all(a.is_loopback or a.is_private or a in _TAILNET for a in found):
        return "my_network", "checked"
    return "company", "checked"


# ---- the model ----

# What each built-in provider says about the models offered here. Read in
# November and December 2026; they can change, and this program cannot verify them.
_TERMS = {
    "ollama_cloud": {"retention": "none", "training": "no", "basis": "policy"},
    "fireworks": {"retention": "none", "training": "no", "basis": "contract"},
    "baseten": {"retention": "none", "training": "no", "basis": "policy"},  # for its Model APIs
}

# An estimate, to be overruled by [privacy.smart]. Looked up in a model's name, first match wins.
_KNOWN_MODELS = (
    (r"claude-(opus|fable|mythos)", 5),
    (r"claude-sonnet", 4),
    (r"claude-haiku", 3),
    (r"gpt-[5-9]", 5),
)
# Families of large open models, for a server that does not say how large.
_LARGE_FAMILIES = re.compile(r"glm-5|kimi-k|deepseek-v")

_retentions: dict[tuple[Provider, str], tuple[float, Retention | str]] = {}


def _retention(provider: Provider, model: str) -> Retention | str:
    """What AWS reports, or why it could not be read. Remembered for a few
    minutes; a failure for less, since the next try may work."""
    when, found = _retentions.get((provider, model), (None, ""))
    if when is None or time.monotonic() - when > (CACHE_SECONDS if isinstance(found, Retention) else 30):
        try:
            found = read_retention(provider, model, _QUICK) or "not an Amazon Bedrock endpoint"
        except ProviderError as e:
            found = str(e)
        _retentions[(provider, model)] = (time.monotonic(), found)
    return found


def model_privacy(provider: Provider, model: str, chosen: dict) -> tuple[dict, dict]:
    """(facts, score) for sending prompts to this model."""
    place, basis = place_of(provider.base_url, chosen.get("places", {}))
    facts: dict = {"place": place}
    if place == "this_computer":
        return facts, score(5, "the model runs on this computer", basis)
    encrypted = urlsplit(provider.base_url).scheme == "https"
    facts["encrypted_connection"] = encrypted
    if place == "my_network":
        why = "the model runs on a machine in your own network" + ("" if encrypted else "; the connection is not encrypted")
        return facts, score(4, why, basis)
    if not encrypted:
        return facts, score(2, "prompts cross the internet unencrypted")
    if place == "my_server":
        return facts, score(4, "the model runs on a server you run", basis)
    if bedrock_target(provider.base_url):
        found = _retention(provider, model)
        facts["training"] = "no"
        if isinstance(found, str):
            facts["retention"] = "unknown"
            return facts, score(2, f"the data retention setting could not be read from AWS ({found})", "unknown")
        facts.update(retention="none" if found.zero else "may be kept", retention_mode=found.mode, region=found.region)
        if found.zero:
            return facts, score(3, "AWS reports that it keeps nothing")
        facts["human_review"] = "possible" if found.mode in ("aws_review", "provider_data_share") else "unknown"
        reads = " and review them" if facts["human_review"] == "possible" else ""
        return facts, score(2, f"AWS may keep prompts{reads} (setting: {found.mode})")
    terms = chosen.get("terms", {}).get(provider.name)
    if not terms and provider.type and provider.policy_url:
        # A known company's terms hold only for its own address, not for wherever base_url may point instead.
        known = {"ollama_cloud": "ollama.com", "fireworks": "api.fireworks.ai", "baseten": "inference.baseten.co"}.get(provider.type)
        terms = _TERMS.get(provider.type) if urlsplit(provider.base_url).hostname == known else None
    if not terms:
        facts.update(retention="unknown", training="unknown")
        return facts, score(2, f"nothing is known about what {provider.name} does with prompts", "unknown")
    facts.update(retention=terms.get("retention", "unknown"), training=terms.get("training", "unknown"))
    basis = terms.get("basis", "stated")
    says = "in its contract terms" if basis == "contract" else "in its published policy" if basis == "policy" else "by your account"
    if facts["training"] == "yes":
        return facts, score(1, f"{provider.name} may train on prompts", basis)
    if facts["retention"] == "none" and facts["training"] == "no":
        return facts, score(3, f"{provider.name} keeps nothing and does not train on prompts, {says}", basis)
    return facts, score(2, f"{provider.name} may keep prompts", basis)


def _smart(provider: Provider, model: str, chosen: dict) -> tuple[dict, dict]:
    name = model.rsplit("/", 1)[-1]
    for pattern, level in chosen.get("smart", {}).items():
        if pattern.lower() in model.lower():
            return {}, score(level, "your own opinion, from the config file", "stated", "user")
    for pattern, level in _KNOWN_MODELS:
        if re.search(pattern, model.lower()):
            return {}, score(level, f"{LEVELS['smart'][level]}, going by its name", "judged")
    size, basis = model_size(provider, model, _QUICK), "checked"
    if not size:
        named = [float(n) for n in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)b(?![a-z0-9])", name.lower())]
        size, basis = (max(named), "judged") if named else (None, "")
    if not size and _LARGE_FAMILIES.search(model.lower()):
        return {}, score(4, f"{LEVELS['smart'][4]}, going by its name", "judged")
    if not size:
        return {}, score(None, "this model is not one the program knows; say how good you find it under [privacy.smart]")
    level = 4 if size > 45 else 3 if size > 13 else 2 if size > 4 else 1
    return {"parameters_billion": size}, score(level, f"{size:g} billion parameters: {LEVELS['smart'][level]}", "judged")


def model_plugin(ctx: Context) -> dict:
    facts, privacy = model_privacy(ctx.provider, ctx.model, ctx.settings)
    more, smart = _smart(ctx.provider, ctx.model, ctx.settings)
    facts.update(more)
    facts["needs_internet"] = facts["place"] not in ("this_computer", "my_network")
    facts["sent_with_every_message"] = ["what it remembers about you", "your schedule", "titles of your research"]
    found = []
    if privacy["level"] == 1:
        found.append(issue("privacy", "harm", "prompts may be used for training", "use another provider, or opt out of training"))
    elif facts.get("encrypted_connection") is False and facts["place"] != "my_network":
        found.append(issue("privacy", "harm", "prompts are not encrypted on the way", "reach the server over https or a VPN"))
    return {
        "label": f"{ctx.model.rsplit('/', 1)[-1]} on {ctx.provider.name}",
        "facts": facts,
        "scores": {"privacy": privacy, "smart": smart},
        "issues": found,
    }


# ---- the conversation so far ----
#
# Switching to a more private model does not take back what another one was
# sent. The agent notes in each conversation the least private place it has gone.


def note_reached(conversation: dict, provider: Provider, model: str, earlier_messages: bool) -> None:
    """Record that the conversation has been sent to this model. Called by the
    agent; must never be the reason a message fails."""
    try:
        chosen = settings()
    except (ValueError, OSError):
        chosen = {}
    _, privacy = model_privacy(provider, model, chosen)
    reached = conversation.get("reached")
    if reached is None:  # what was said before this was recorded went who knows where
        reached = {"level": 5, "label": "", "complete": not earlier_messages}
    if not reached["label"] or privacy["level"] < reached["level"]:
        reached = {**reached, "level": privacy["level"], "label": f"{model.rsplit('/', 1)[-1]} on {provider.name}"}
    conversation["reached"] = reached


def history_plugin(ctx: Context) -> dict | None:
    conv = ctx.conversation
    if not conv or not conv.get("messages"):
        return None
    reached = conv.get("reached")
    if not reached:
        why = "this conversation began before private_ai kept track of where it has been sent"
        return {"label": "earlier messages", "facts": {}, "scores": {"privacy": score(None, why)}}
    why = f"the least private model it has been sent to is {reached['label']}"
    found = {"label": "earlier messages", "facts": dict(reached), "scores": {"privacy": score(reached["level"], why)}}
    if not reached["complete"]:
        found["incomplete"] = "its first messages are from before private_ai kept track"
    return found


# ---- the web ----

_WEB_TOOLS = {"web_search", "start_research", "fetch_page", "browser_open", "browser_click", "browser_type"}


def web_plugin(ctx: Context) -> dict:
    """Nothing goes to the web until the user agrees to it, so this counts
    once this conversation has really searched or opened a page."""
    backend = search.current()
    place, basis = place_of(backend.base_url, ctx.settings.get("places", {}))
    failed, used = set(), 0
    messages = (ctx.conversation or {}).get("messages", [])
    for m in messages:
        if m["role"] == "tool" and str(m.get("content", "")).startswith(("Error:", "Not run:")):
            failed.add(m.get("tool_call_id"))
    for m in messages:
        for call in m.get("tool_calls") or []:
            used += call["function"]["name"] in _WEB_TOOLS and call.get("id") not in failed
    if backend.kind == "searxng" and place != "company":
        why = "your own search server passes queries on to public search engines, without an account"
    else:
        why = f"{backend.name} receives your queries" + (" under your account" if backend.key_env else "") + " and may keep them"
        basis = "unknown"
    if used:
        why += f"; this conversation has used the web {used} time{'s' if used > 1 else ''}"
    else:
        why += "; nothing has been sent from here, and you are asked first"
    return {
        "label": f"web search with {backend.name}",
        "active": bool(used),
        "facts": {"place": place, "uses_in_this_conversation": used},
        "scores": {"privacy": score(2, why, basis)},
    }


# ---- the files private_ai keeps ----


def _run(*command: str) -> str | None:
    if not shutil.which(command[0]):
        return None
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def synced_folders(home: Path | None = None) -> list[tuple[Path, str, str | None]]:
    """(folder, service, address of its server) for the sync programs set up on this computer."""
    home = home or Path.home()
    found: list[tuple[Path, str, str | None]] = []
    for config in (home / ".config/Nextcloud/nextcloud.cfg", home / "Library/Preferences/Nextcloud/nextcloud.cfg"):
        parser = configparser.RawConfigParser(strict=False)
        try:
            parser.read_string(config.read_text(encoding="utf-8", errors="replace"))
            accounts = dict(parser.items("Accounts"))
        except (OSError, configparser.Error):
            continue
        for key, value in accounts.items():  # 0\Folders\1\localPath, and 0\url for the account
            if key.endswith("\\localpath"):
                found.append((Path(value), "Nextcloud", accounts.get(key.split("\\", 1)[0] + "\\url")))
    try:
        info = json.loads((home / ".dropbox/info.json").read_text(encoding="utf-8"))
        found += [(Path(a["path"]), "Dropbox", None) for a in info.values() if isinstance(a, dict) and a.get("path")]
    except (OSError, ValueError, AttributeError):
        pass
    for folder, service in (
        ("Dropbox", "Dropbox"),
        ("OneDrive", "OneDrive"),
        ("Library/Mobile Documents", "iCloud"),
        ("Library/CloudStorage", "a cloud storage service"),
    ):
        if (home / folder).is_dir():
            found.append((home / folder, service, None))
    return found


def _sync_of(root: Path) -> tuple[str, str | None] | None:
    root = root.resolve()
    for folder, service, url in synced_folders():
        folder = folder.resolve()
        if root == folder or folder in root.parents:
            return service, url
    return None


def _mount(root: Path) -> tuple[str, str]:
    """(what is mounted there, the kind of file system), or blanks."""
    out = _run("findmnt", "-n", "-o", "SOURCE,FSTYPE", "-T", str(root)) if sys.platform.startswith("linux") else None
    parts = (out or "").split()
    return (parts[0].split("[")[0], parts[-1]) if len(parts) >= 2 else ("", "")


def _disk_encrypted(source: str) -> bool | None:
    if sys.platform == "darwin":
        out = _run("fdesetup", "status")
        return None if out is None else "FileVault is On" in out
    if not source.startswith("/dev/"):
        return None
    out = _run("lsblk", "-s", "-n", "-o", "TYPE", source)
    return None if not out else "crypt" in out.split()


def _deja_dup(root: Path) -> tuple[int, str] | None:
    """What the Déjà Dup backup program says, when it has made a backup that includes these files."""
    values = {}
    for key in ("last-backup", "include-list", "exclude-list", "backend"):
        out = _run("gsettings", "get", "org.gnome.DejaDup", key)
        if out is None:
            return None
        values[key] = out.strip()

    def folders(key: str) -> list[Path]:
        names = [n.replace("$HOME", str(Path.home())) for n in re.findall(r"'([^']*)'", values[key])]
        return [Path(n) for n in names if n.startswith("/")]

    def holds(key: str) -> bool:
        return any(f == root or f in root.parents for f in folders(key))

    try:
        last = datetime.fromisoformat(values["last-backup"].strip("'").replace("Z", "+00:00"))
    except ValueError:
        return None  # it has never made one
    if not holds("include-list") or holds("exclude-list"):
        return None
    days = int((time.time() - last.timestamp()) // 86400)
    if days > OLD_BACKUP_DAYS:
        return 2, f"the last Déjà Dup backup is {days} days old"
    elsewhere = values["backend"].strip("'") not in ("local", "drive")
    return (4 if elsewhere else 3), f"Déjà Dup backed up {days} days ago" + (" to another place" if elsewhere else "")


_NETWORK_DISKS = ("nfs", "cifs", "smb", "sshfs", "fuse.sshfs", "fuse.rclone", "davfs")


def storage_plugin(ctx: Context) -> dict:
    root = ctx.store.root.resolve()
    source, kind = _mount(root)
    facts: dict = {"folder": str(root)}
    found = []

    sync = _sync_of(root)
    if sync:
        service, url = sync
        facts["synced_with"] = service
        place, basis = place_of(url, ctx.settings.get("places", {})) if url else ("company", "checked")
        facts["place"] = place
        if place in PLACES[:2] or place == "this_computer":
            privacy = score(4, f"synced with {service} on a machine you run", basis)
        else:
            privacy = score(2, f"synced with {service}, where others could read them", basis)
            if url:
                fix = 'if that server is yours, say so under [privacy.places]; otherwise move the folder with PRIVATE_AI_DATA'
            else:
                fix = "move the folder out of the synced one, with PRIVATE_AI_DATA"
            found.append(issue("privacy", "watch", f"conversations are copied to {service}", fix))
    elif kind.startswith(_NETWORK_DISKS):
        facts["place"] = "network_disk"
        privacy = score(None, f"on a network disk ({kind}); whose it is, this program cannot tell")
    else:
        facts["place"] = "this_computer"
        privacy = score(5, "kept on this computer, in no synced folder this program knows of")

    said = ctx.settings.get("backup")
    if said:
        facts["backup"] = said
        availability = score(BACKUPS[said], f"{LEVELS['availability'][BACKUPS[said]]}, by your account", "stated", "user")
    else:
        made = _deja_dup(root)
        if made:
            facts["backup"] = "Déjà Dup"
            availability = score(*made)
        elif sync:
            facts["backup"] = "none found"
            availability = score(2, "synced, which is a copy but not a backup: a deletion is synced too")
        else:
            facts["backup"] = "none found"
            availability = score(1, "no backup was found", "judged")
    if availability["level"] <= 2:
        text = "no backup" if said else "backup is old" if facts["backup"] == "Déjà Dup" else "no backup found"
        fix = f'back up {root}' + ("" if said else '; if you do already, say so with backup = "..." under [privacy] in the config file')
        found.append(issue("availability", "harm" if availability["level"] == 1 else "watch", text, fix))

    encrypted = _disk_encrypted(source)
    if not encrypted and "disk_encrypted" in ctx.settings:
        encrypted, basis, by = ctx.settings["disk_encrypted"], "stated", "user"
    else:
        basis, by = "checked", "program"
    facts["disk_encrypted"] = encrypted
    readable = os.name == "posix" and bool(root.stat().st_mode & 0o077)
    facts["readable_by_other_users"] = readable
    if readable:
        safety = score(2, "other users of this computer can read them")
        found.append(issue("safety", "watch", "other users can read your conversations", f"chmod 700 {root}"))
    elif encrypted is None:
        safety = score(None, "whether the disk is encrypted could not be found out")
    elif encrypted:
        safety = score(5, "only you can read them, and the disk is encrypted", basis, by)
    else:
        safety = score(3, "the disk is not encrypted: whoever has the computer can read them", basis, by)
        fix = "encrypt the disk, or say disk_encrypted = true under [privacy] if it is in a way this program cannot see"
        found.append(issue("safety", "watch", "disk not encrypted", fix))
    return {
        "label": "files private_ai keeps",
        "facts": facts,
        "scores": {"privacy": privacy, "availability": availability, "safety": safety},
        "issues": found,
    }


# ---- what the assistant may do ----


def actions_plugin(ctx: Context) -> dict:
    box = sandbox.Sandbox(Path.cwd())
    trust = ctx.trust
    if ctx.free_commands:
        level, why = (3, "commands run without asking, in a sandbox") if box.active else (1, "any command runs without asking, unconfined")
    elif trust == "all":
        level, why = 1, "everything is allowed without asking"
    elif trust == "project":
        level, why = (4, "a project's files can be changed without asking") if box.active else (
            3, "a project's files can be changed without asking, and commands are not confined")
    else:
        level, why = (5, "you are asked first, and commands run in a sandbox") if box.active else (
            4, "you are asked first, but commands are not confined")
    found = []
    if level == 1:
        fix = "turn off commands without asking" if ctx.free_commands else "use --trust project, or ask"
        found.append(issue("safety", "harm", "nothing is asked first", fix))
    return {
        "label": "what the assistant may do",
        "facts": {"trust": trust, "sandbox": box.active, "commands_without_asking": ctx.free_commands or trust == "all"},
        "scores": {"safety": score(level, why)},
        "issues": found,
    }


PLUGINS = {
    "model": model_plugin,
    "history": history_plugin,
    "web": web_plugin,
    "storage": storage_plugin,
    "actions": actions_plugin,
}


# ---- putting it together ----


def _overall(components: dict) -> dict:
    """Each score is that of the weakest component that has it, as a chain is."""
    overall = {}
    for dimension in DIMENSIONS:
        rated = [
            (name, c["scores"][dimension]["level"])
            for name, c in components.items()
            if c["active"] and dimension in c["scores"]
        ]
        if not rated:
            continue
        known = [(name, level) for name, level in rated if level]
        weakest = min(known, key=lambda r: r[1]) if known else (rated[0][0], None)
        unsure = len(known) < len(rated) or any(
            "incomplete" in c for c in components.values() if c["active"] and dimension in c["scores"]
        )
        overall[dimension] = {"level": weakest[1], "because": weakest[0], "complete": not unsure}
    return overall


def assess(
    provider: Provider,
    model: str,
    store: Store,
    trust: str = "ask",
    conversation: dict | None = None,
    free_commands: bool = False,
    plugins: dict | None = None,
    with_ai: bool = True,
) -> dict:
    """with_ai: add what a model made of the user's notes, if one has. Without it
    nothing is saved either; that is what the model itself is given."""
    from private_ai import assessor  # which needs this module

    problem, chosen = "", {}
    try:
        chosen = settings()
    except (ValueError, OSError) as e:
        problem = str(e)
    ctx = Context(provider, model, store, trust, conversation, free_commands, chosen)
    components: dict[str, dict] = {}
    issues = [{"component": "settings", **issue("privacy", "watch", "[privacy] settings not used", problem)}] if problem else []
    for name, plugin in (plugins or PLUGINS).items():
        try:
            found = plugin(ctx)
        except Exception as e:  # a plug-in is never the reason the program stops
            found = {"label": name, "facts": {"error": str(e)}, "scores": {"privacy": score(None, f"could not be assessed: {e}")}}
        if found:
            issues += [{"component": name, **i} for i in found.pop("issues", [])]
            components[name] = {"active": True, **found}
    result = {
        "schema": SCHEMA,
        "assessed": datetime.now().isoformat(timespec="seconds"),
        "scope": {"provider": provider.name, "model": model, "conversation": (conversation or {}).get("id")},
        "components": components,
        "overall": {},
        "issues": issues,
    }
    if with_ai:
        try:
            result["ai"] = assessor.combine(result, store, chosen)
        except Exception as e:  # a damaged record, for example
            result["ai"] = {"status": "failed", "problem": str(e)}
    result["issues"].sort(key=lambda i: i["severity"] != "harm")
    result["overall"] = _overall(components)
    if not with_ai:
        return result
    try:
        _write_private(store.root / "assessment.json", json.dumps(result, indent=1, ensure_ascii=False))
    except OSError:
        pass  # the copy on disk is for other programs; this one has what it needs
    return result


# ---- showing it as text ----

_SHORT = {"model": "model", "history": "earlier messages", "web": "web", "storage": "files", "actions": "permissions"}


def status_line(result: dict) -> str:
    """The whole thing in one line, for the terminal and the head of the web page."""
    parts = []
    for dimension, found in result["overall"].items():
        level = found["level"]
        text = f"{dimension.capitalize()} {level or '?'}/5" + ("?" if level and not found["complete"] else "")
        harm = next((i["text"] for i in result["issues"] if i["severity"] == "harm" and i["score"] == dimension), None)
        if harm:
            text += f" ⚠ {harm}"
        elif level and level < 5 and dimension != "smart":
            text += f" ({_SHORT.get(found['because'], found['because'])})"
        parts.append(text)
    return " · ".join(parts)


def _source(s: dict) -> str:
    return f"your notes, read by a model on {s['assessed']}" if s["by"] == "ai" else s["basis"]


def ai_line(result: dict) -> str:
    """What is to be said about the model's part in it."""
    ai = result.get("ai") or {"status": "none", "notes": ""}
    status = ai["status"]
    if status == "done":
        return f"{ai['summary']} ({ai['by']}, {ai['at'][:10]})"
    return {
        "none": f"To add what private_ai cannot see, such as backups, describe it in {ai.get('notes')}",
        "needed": "Your notes have not been assessed for this setup yet.",
        "off": "Your notes have not been assessed for this setup; that is done only when you ask.",
        "running": "A model is reading your notes now.",
        "failed": f"Your notes could not be assessed: {ai.get('problem')}",
    }[status]


def report(result: dict) -> str:
    """Every score with its reason, for /status and private-ai status."""
    lines = [status_line(result), ""]
    for c in result["components"].values():
        lines.append(c["label"] + ("" if c["active"] else f"  (not counted: {c.get('not_counted', 'not used in this conversation')})"))
        for dimension, s in c["scores"].items():
            lines.append(f"  {dimension:<13}{s['level'] or '?'}/5  {s['why']}  [{_source(s)}]")
        if c.get("incomplete"):
            lines.append(f"  {'':<13}     {c['incomplete']}")
    if result["issues"]:
        lines.append("")
        for i in result["issues"]:
            lines.append(f"{'⚠' if i['severity'] == 'harm' else '-'} {i['text']}: {i['fix']}")
    lines += ["", ai_line(result)]
    return "\n".join(lines)
