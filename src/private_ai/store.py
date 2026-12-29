"""Everything the agent remembers, kept in plain files on this machine.

    ~/.local/share/private_ai/           (or $PRIVATE_AI_DATA)
        memory.md                        one remembered fact per line; edit freely
        conversations/<id>.json          one file per conversation
        changes/<id>.json                files the assistant changed in it, as they were (see changes.py)
        pages/<hash>.json                web pages the agent has read, with address and date
        captures/<when>-<name>.md        pages the user sent from their own browser (see web.py), as text
        attachments/<id>.json            the text of files the user attached to a conversation (see web.py)
        capture.key                      what the browser extension must show to send one
        research/<id>.json               research reports, with their notes and sources
        projects.json                    which folders are projects, and what may be read in them (see workspaces.py)
        schedule.json                    tasks and events (see schedule.py)

Files are created readable only by the user.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import secrets
import time
from pathlib import Path

from private_ai.memory import Memory
from private_ai.schedule import Schedule
from private_ai.workspaces import Workspaces


def data_dir() -> Path:
    override = os.environ.get("PRIVATE_AI_DATA")
    if override:
        return Path(override)
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "private_ai"


def _write_private(path: Path, text: str) -> None:
    """Atomic write, readable only by the user."""
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def merge_reached(target: dict, source: dict) -> None:
    """Part of source is being moved to target, which has then been wherever source has."""
    ours, theirs = target.get("reached"), source.get("reached")
    if not theirs or not ours:
        known = ours or theirs
        if known:
            # Whichever has messages and no record has been who knows where.
            blank = target if ours is None else source
            target["reached"] = {**known, "complete": known["complete"] and not blank["messages"]}
        return
    worst = min(ours, theirs, key=lambda r: r["level"])
    target["reached"] = {**worst, "complete": ours["complete"] and theirs["complete"]}


def attached_to(conversation: dict) -> list[dict]:
    """The files attached to a conversation's messages, oldest first: id, name and length of each."""
    return [a for m in conversation["messages"] for a in m.get("attachments") or []]


class Store:
    def __init__(self, root: Path | None = None):
        self.root = root or data_dir()
        self.conversations = self.root / "conversations"
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.conversations.mkdir(exist_ok=True, mode=0o700)
        self.changes = self.root / "changes"
        self.changes.mkdir(exist_ok=True, mode=0o700)
        self.pages = self.root / "pages"
        self.pages.mkdir(exist_ok=True, mode=0o700)
        self.research = self.root / "research"
        self.research.mkdir(exist_ok=True, mode=0o700)
        self.captures = self.root / "captures"
        self.captures.mkdir(exist_ok=True, mode=0o700)
        self.attachments = self.root / "attachments"
        self.attachments.mkdir(exist_ok=True, mode=0o700)
        self.capture_key_path = self.root / "capture.key"
        self.memory_path = self.root / "memory.md"
        self.workspaces = Workspaces(self.root)
        self.notes = Memory(self.root)  # topics, and a note on each conversation
        self.schedule = Schedule(self.root / "schedule.json")

    # ---- conversations ----

    def new_conversation(self) -> dict:
        now = time.time()
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
        return {
            "id": f"{stamp}-{secrets.token_hex(2)}",
            "title": "",
            "created": now,
            "updated": now,
            "messages": [],  # OpenAI chat format, so any provider can continue it
        }

    def _path(self, conversation_id: str) -> Path:
        # Ids can arrive from a URL, so never let one name a file elsewhere.
        if not re.fullmatch(r"[\w-]+", conversation_id):
            raise FileNotFoundError(conversation_id)
        return self.conversations / f"{conversation_id}.json"

    def save(self, conversation: dict, touch: bool = True) -> None:
        """touch: whether this counts as using the conversation, which puts it at the top of the list."""
        if touch:
            conversation["updated"] = time.time()
        if not conversation["title"]:
            first = next((m["content"] for m in conversation["messages"] if m["role"] == "user"), "")
            conversation["title"] = " ".join(first.split())[:60]
        _write_private(self._path(conversation["id"]), json.dumps(conversation, indent=1, ensure_ascii=False))

    def load(self, conversation_id: str) -> dict:
        return json.loads(self._path(conversation_id).read_text(encoding="utf-8"))

    def stays_private(self, conversation: dict, workspace_id: str | None) -> None:
        """Refuse to let what was said in a project for local models only out of it."""
        workspace = self.workspaces.get(conversation.get("workspace"))
        if workspace and workspace["local_only"] and workspace_id != workspace["id"]:
            raise ValueError(f"{workspace['name']} is for local models only, so what is said there cannot be moved out of it.")

    def set_workspace(self, conversation_id: str, workspace_id: str | None) -> dict:
        """Put a conversation into a project, or take it out of the one it is in."""
        conversation = self.load(conversation_id)
        if conversation.get("mode"):
            raise ValueError("a coding task or a voice conversation cannot be in a project")
        if workspace_id and self.workspaces.get(workspace_id) is None:
            raise ValueError("no such project")
        self.stays_private(conversation, workspace_id)
        conversation["workspace"] = workspace_id
        self.save(conversation, touch=False)
        return conversation

    def rename(self, conversation_id: str, title: str) -> dict:
        """Give a conversation the user's own title, which the model's choice then never replaces."""
        conversation = self.load(conversation_id)
        conversation.update(title=title, named=True)
        self.save(conversation, touch=False)
        return conversation

    def delete(self, conversation_id: str) -> None:
        path = self._path(conversation_id)
        try:
            attached = attached_to(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            attached = []
        path.unlink(missing_ok=True)
        self._changes_path(conversation_id).unlink(missing_ok=True)
        self.notes.forget_episode(conversation_id)
        # What was attached goes too, unless its message was moved to another conversation.
        used = self._attachments_used() if attached else set()
        for a in attached:
            if a["id"] not in used:
                self.delete_attachment(a["id"])

    # ---- files the user attached to a message ----
    #
    # Only the text is kept: the file itself stays where the user has it. The
    # message it came with names it, so it goes wherever that message goes.

    def _attachment_path(self, attachment_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{16}", attachment_id):
            raise FileNotFoundError(attachment_id)
        return self.attachments / f"{attachment_id}.json"

    def save_attachment(self, name: str, text: str) -> dict:
        """Keep the text of a file. Returns what a message says of it: id, name and length."""
        about = {"id": secrets.token_hex(8), "name": name, "chars": len(text)}
        whole = {**about, "added": time.time(), "text": text}
        _write_private(self._attachment_path(about["id"]), json.dumps(whole, ensure_ascii=False))
        return about

    def load_attachment(self, attachment_id: str) -> dict | None:
        try:
            return json.loads(self._attachment_path(attachment_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def delete_attachment(self, attachment_id: str) -> None:
        self._attachment_path(attachment_id).unlink(missing_ok=True)

    def _attachments_used(self) -> set[str]:
        """Every id a conversation may refer to. Looked for in the files as they
        are, so that one too damaged to be read still keeps what is its own."""
        used = set()
        for path in self.conversations.glob("*.json"):
            try:
                used |= set(re.findall(r"\b[0-9a-f]{16}\b", path.read_text(encoding="utf-8", errors="replace")))
            except FileNotFoundError:
                continue
        return used

    def attachment_used(self, attachment_id: str) -> bool:
        return attachment_id in self._attachments_used()

    def sweep_attachments(self, older_than: float = 86400) -> None:
        """Remove those that were chosen but never sent, or whose message was not saved."""
        old = [p for p in self.attachments.glob("*.json") if time.time() - p.stat().st_mtime > older_than]
        used = self._attachments_used() if old else set()
        for path in old:
            if path.stem not in used:
                path.unlink(missing_ok=True)

    # ---- what a conversation changed in the user's files (see changes.py) ----

    def _changes_path(self, conversation_id: str) -> Path:
        return self.changes / self._path(conversation_id).name

    def load_changes(self, conversation_id: str) -> list[dict]:
        try:
            entries = json.loads(self._changes_path(conversation_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return entries if isinstance(entries, list) else []

    def save_changes(self, conversation_id: str, entries: list[dict]) -> None:
        if entries:
            _write_private(self._changes_path(conversation_id), json.dumps(entries, ensure_ascii=False))
        else:
            self._changes_path(conversation_id).unlink(missing_ok=True)

    def move_exchange(self, source_id: str, number: int, target_id: str | None = None) -> tuple[dict, bool]:
        """Move one exchange (a user message and everything up to the next one)
        to the end of another conversation, or to a new one if target_id is None.

        number counts exchanges from 0; -1 is the latest. Returns the target
        conversation and whether the source, left empty, was deleted.
        """
        source = self.load(source_id)
        messages = source["messages"]
        starts = [i for i, m in enumerate(messages) if m["role"] == "user"]
        try:
            start = starts[number]
        except IndexError:
            raise ValueError("no such exchange") from None
        end = next((i for i in starts if i > start), len(messages))
        if target_id == source_id:
            raise ValueError("that is the conversation it is already in")
        target = self.load(target_id) if target_id else self.new_conversation()
        if not target_id and source.get("workspace"):
            target["workspace"] = source["workspace"]
        self.stays_private(source, target.get("workspace"))

        merge_reached(target, source)
        target["messages"] += messages[start:end]
        self.save(target)  # target first: an interruption leaves a duplicate, never a loss
        del messages[start:end]
        if start < source.get("summary_upto", 0):
            # The summary describes what just left; drop it and let it be rebuilt.
            source.pop("summary", None)
            source.pop("summary_upto", None)
        if messages:
            self.save(source)
        else:
            self.delete(source_id)
        return target, not messages

    def list(self) -> list[dict]:
        """All conversations, most recently updated first."""
        found = []
        for path in self.conversations.glob("*.json"):
            try:
                found.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue  # a damaged file should not hide the others
        return sorted(found, key=lambda c: c["updated"], reverse=True)

    def hidden_from(self, provider) -> set[str]:
        """Conversations this provider may not be shown: those that touched a private topic,
        and those in projects for local models only."""
        if provider.is_local:
            return set()
        closed = self.workspaces.local_only_ids()
        return self.notes.hidden_conversations(provider) | {c["id"] for c in self.list() if c.get("workspace") in closed}

    def search(self, query: str, exclude_id: str | None = None, limit: int = 8, hidden: set[str] = frozenset()) -> list[dict]:
        """Keyword search over what was said in earlier conversations, except the hidden ones."""
        words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
        if not words:
            return []
        hits = []
        for conv in self.list():
            if conv["id"] == exclude_id or conv["id"] in hidden:
                continue
            for m in conv["messages"]:
                content = m.get("content") or ""
                if m["role"] not in ("user", "assistant") or not content:
                    continue
                lower = content.lower()
                score = sum(w in lower for w in words)
                if score:
                    at = max(0, min(lower.find(w) for w in words if w in lower) - 150)
                    hits.append(
                        {
                            "score": score,
                            "conversation": conv["title"],
                            "date": time.strftime("%Y-%m-%d", time.localtime(conv["updated"])),
                            "role": m["role"],
                            "excerpt": content[at : at + 600],
                        }
                    )
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:limit]

    # ---- long-term memory ----

    def memory(self) -> list[str]:
        if not self.memory_path.exists():
            return []
        lines = self.memory_path.read_text(encoding="utf-8").splitlines()
        return [line.removeprefix("- ").strip() for line in lines if line.strip()]

    def remember(self, fact: str) -> None:
        fact = " ".join(fact.split())
        facts = self.memory()
        if fact and fact not in facts:
            self._write_memory(facts + [fact])

    def forget(self, text: str, exact: bool = False) -> list[str]:
        """Remove every remembered fact containing the text (or equal to it,
        with exact=True); returns what was removed."""
        facts = self.memory()
        if exact:
            removed = [f for f in facts if f == text]
        else:
            removed = [f for f in facts if text.lower() in f.lower()] if text.strip() else []
        if removed:
            self._write_memory([f for f in facts if f not in removed])
        return removed

    def _write_memory(self, facts: list[str]) -> None:
        _write_private(self.memory_path, "".join(f"- {f}\n" for f in facts))

    # ---- web pages the agent has read ----

    def _page_path(self, url: str) -> Path:
        return self.pages / (hashlib.sha256(url.encode()).hexdigest()[:20] + ".json")

    def save_page(self, url: str, title: str, text: str) -> None:
        """Keep the latest copy of a page, so it can be found and reread later."""
        page = {"url": url, "title": title, "fetched": time.time(), "text": text}
        _write_private(self._page_path(url), json.dumps(page, indent=1, ensure_ascii=False))

    def load_page(self, url: str) -> dict | None:
        try:
            return json.loads(self._page_path(url).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def search_pages(self, query: str, limit: int = 6) -> list[dict]:
        """Keyword search over saved pages: url, title, date and an excerpt around the first match."""
        words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
        hits = []
        for path in self.pages.glob("*.json") if words else []:
            try:
                page = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            lower = f"{page['title']}\n{page['text']}".lower()
            score = sum(w in lower for w in words)
            if score:
                at = max(0, min(page["text"].lower().find(w) for w in words if w in lower) - 200)
                hits.append(
                    {
                        "score": score,
                        "fetched": page["fetched"],
                        "url": page["url"],
                        "title": page["title"],
                        "date": time.strftime("%Y-%m-%d", time.localtime(page["fetched"])),
                        "excerpt": page["text"][at : at + 800],
                    }
                )
        hits.sort(key=lambda h: (h["score"], h["fetched"]), reverse=True)
        return hits[:limit]

    # ---- pages the user sent from their own browser ----
    #
    # Each is a text file a person can read, keep or delete: a few lines saying
    # what it is, a line of dashes, and the page as it was on their screen.

    def capture_key(self, create: bool = False, new: bool = False) -> str | None:
        """The secret the browser extension shows when it sends a page. There
        is none, and so nothing can be sent, until the user asks for one."""
        if not new:
            try:
                return self.capture_key_path.read_text(encoding="utf-8").strip() or None
            except OSError:
                if not create:
                    return None
        key = secrets.token_urlsafe(24)
        _write_private(self.capture_key_path, key + "\n")
        return key

    def save_capture(self, url: str, title: str, text: str, selection: bool = False) -> dict:
        """Keep a page, or the part of one the user selected. Returns it as load_capture would."""
        now = time.time()
        one_line = lambda s: " ".join(str(s).split())  # noqa: E731
        url, title = one_line(url)[:2000], one_line(title)[:300]
        text = "\n".join(line.rstrip() for line in str(text).replace("\r", "").split("\n")).strip()
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
        while any(self.captures.glob(f"{stamp}*.md")):  # two in one second
            stamp = f"{stamp[:15]}{secrets.token_hex(1)}"
        name = re.sub(r"[^a-z0-9]+", "-", f"{url.split('://')[-1].split('/')[0]} {title}".lower()).strip("-")[:60]
        head = [
            f"title: {title}",
            f"address: {url}",
            f"captured: {time.strftime('%Y-%m-%d %H:%M', time.localtime(now))}",
            f"part: {'selection' if selection else 'page'}",
        ]
        path = self.captures / (f"{stamp}-{name}.md" if name else f"{stamp}.md")
        _write_private(path, "---\n" + "\n".join(head) + "\n---\n\n" + text + "\n")
        return self._read_capture(path)

    @staticmethod
    def _read_capture(path: Path) -> dict | None:
        try:
            top, rule, text = path.read_text(encoding="utf-8").removeprefix("---\n").partition("\n---\n")
        except (OSError, ValueError):
            return None
        if not rule:
            return None
        head = {key.strip(): value.strip() for key, _, value in (line.partition(":") for line in top.splitlines())}
        text = text.strip()
        return {
            "id": "-".join(path.stem.split("-")[:2]),  # the date and time it starts with
            "path": str(path),
            "title": head.get("title", ""),
            "url": head.get("address", ""),
            "date": head.get("captured", ""),
            "selection": head.get("part") == "selection",
            "chars": len(text),
            "text": text,
        }

    def list_captures(self) -> list[dict]:
        """Every capture, newest first. A file the user has edited out of shape is passed over."""
        found = (self._read_capture(path) for path in sorted(self.captures.glob("*.md"), reverse=True))
        return [capture for capture in found if capture]

    def latest_capture(self) -> str | None:
        """When the newest capture arrived, as its file's name says, or None if there is none."""
        newest = max((path.name for path in self.captures.glob("*.md")), default="")
        try:
            return time.strftime("%Y-%m-%d %H:%M", time.strptime(newest[:15], "%Y%m%d-%H%M%S"))
        except ValueError:
            return None

    def load_capture(self, capture_id: str = "") -> dict | None:
        """One capture by its id, or the newest when none is given."""
        capture_id = capture_id.strip().strip("[]")
        if capture_id and not re.fullmatch(r"[\w-]+", capture_id):
            return None
        for path in sorted(self.captures.glob(f"{capture_id}*.md" if capture_id else "*.md"), reverse=True):
            capture = self._read_capture(path)
            if capture and (not capture_id or capture["id"] == capture_id):
                return capture
        return None

    def search_captures(self, query: str, limit: int = 8) -> list[dict]:
        """Captures that mention the query's words, best match first, each with an excerpt around the first match."""
        words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
        hits = []
        for capture in self.list_captures() if words else []:
            lower = f"{capture['title']}\n{capture['url']}\n{capture['text']}".lower()
            score = sum(w in lower for w in words)
            if score:
                text = capture.pop("text")
                at = max(0, min((text.lower().find(w) for w in words if w in text.lower()), default=0) - 200)
                hits.append({**capture, "score": score, "excerpt": text[at : at + 600]})
        hits.sort(key=lambda h: (h["score"], h["id"]), reverse=True)
        return hits[:limit]

    # ---- research reports ----

    def new_research(self, topic: str) -> dict:
        now = time.time()
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
        return {
            "id": f"{stamp}-{secrets.token_hex(2)}",
            "topic": topic,
            "status": "running",  # then done, failed or stopped; see research.status for "interrupted"
            "created": now,
            "finished": None,
            "queries": [],
            "sources": [],  # n, url, title, date, notes
            "unread": [],  # pages that refused: url, title, problem
            "log": [],
            "outline": "",  # the plan for the report: sections, points and the reasoning behind them
            "report": "",
        }

    def _research_path(self, research_id: str) -> Path:
        if not re.fullmatch(r"[\w-]+", research_id):
            raise ValueError("bad research id")
        return self.research / f"{research_id}.json"

    def save_research(self, job: dict) -> None:
        job["updated"] = time.time()
        _write_private(self._research_path(job["id"]), json.dumps(job, indent=1, ensure_ascii=False))

    def load_research(self, research_id: str) -> dict:
        return json.loads(self._research_path(research_id).read_text(encoding="utf-8"))

    def delete_research(self, research_id: str) -> None:
        self._research_path(research_id).unlink(missing_ok=True)
        self._research_path(research_id).with_suffix(".lock").unlink(missing_ok=True)

    def claim_research(self, research_id: str):
        """Mark a job as being worked on by this process. Returns something to
        close when the work ends, or None if the job is already being worked on.

        It is a lock on a file, which the system releases by itself if the
        process dies, so a job that was cut off never looks as if it is running.
        """
        handle = open(self._research_path(research_id).with_suffix(".lock"), "a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return None
        return handle

    def research_claimed(self, research_id: str) -> bool:
        """Whether some running program, this one or another, is working on the job."""
        if not self._research_path(research_id).with_suffix(".lock").exists():
            return False
        handle = self.claim_research(research_id)
        if handle is None:
            return True
        handle.close()
        return False

    def list_research(self) -> list[dict]:
        """All research jobs, newest first."""
        found = []
        for path in self.research.glob("*.json"):
            try:
                found.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return sorted(found, key=lambda j: j["created"], reverse=True)

    def search_research(self, query: str, limit: int = 2) -> list[dict]:
        """Finished reports that mention the query's words, best match first."""
        words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
        scored = []
        for job in self.list_research():
            if job["status"] != "done":
                continue
            topic, report = job["topic"].lower(), job["report"].lower()
            score = sum(3 * (w in topic) + (w in report) for w in words)
            if score:
                scored.append((score, job["created"], job))
        scored.sort(key=lambda s: s[:2], reverse=True)
        return [job for _, _, job in scored[:limit]]
