"""Local web interface.

The server exists only while `private-ai web` is running in a terminal, and it
is built so that nobody but the person who started it can use it:

* It listens on 127.0.0.1 only, never on the network.
* Every request needs a secret that is generated at startup and handed over
  through the link printed in the terminal.
* Requests naming an unexpected host, or sent by another site's page, are
  refused, so a web page open in the same browser cannot drive the agent.
* The page loads nothing from the internet, and a content security policy
  makes the browser enforce that.

There is one door besides the page's: /capture, where the browser extension
(the extension folder) hands over a page the user is looking at in their own
browser. It is shut until the user asks for a key with `private-ai extension`.

* It needs that key, which the user copies into the extension, and not the
  page's secret, which changes with every start.
* The key lets a page be handed in and nothing else: nothing can be read with
  it, and nothing is started. What is handed in is kept as a file (see
  store.py) for the assistant to read when the user asks it to.
* A web site's page cannot use it, key or no key: only a request from a
  browser extension, or from no page at all, is answered.

A file is attached to a message by choosing it in the page. A browser does not
tell a page where a file is, only what is in it, so the page hands the contents
over, to this program on the same machine. The text is taken out of them (see
documents.py) and kept for the conversation; the file itself is not copied. It
reaches a model only when the message is sent and the model reads it.

In a project (see workspaces.py) a chosen file is put in the project's folder
instead, whole, for every conversation there to read.

Work goes on in the background for as long as the server runs:

* A reply keeps being generated if the browser tab goes away, and is saved
  when it finishes. detached_timeout, if set, limits how long.
* A permission question waits for the user however long they are away. The
  page lists what is waiting (see App.activity), whichever conversation is open.
* Research runs as a job with its own saved record.

The page also shows the schedule and the reminders that have come due. A
reminder stays on the page until the user dismisses it there.

The page's own files are read when the server starts, so that page and server
are always the same version. When the code on disk has changed since, the page
says so (see update.py).
"""

from __future__ import annotations

import hmac
import json
import re
import secrets
import threading
import time
import webbrowser
from contextlib import contextmanager
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from datetime import datetime

from private_ai import assessment, assessor, changes, documents, google, redact, research, sandbox, schedule, search
from private_ai.approvals import chosen_folder, find_project
from private_ai.agent import Agent, pick_model, ready, with_attached
from private_ai.client import ProviderError, local_models, retention_line
from private_ai.providers import Provider
from private_ai.store import Store
from private_ai.tools import Stopped
from private_ai.update import Watch, stamp
from private_ai.workspaces import WorkspaceError

STATIC = Path(__file__).with_name("web_static")
STATIC_TYPES = {"index.html": "text/html", "app.js": "text/javascript", "markdown.js": "text/javascript", "app.css": "text/css"}
COOKIE = "private_ai_token"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
MAX_BODY = 1_000_000
MAX_CAPTURE_BODY = 2_000_000
MAX_CAPTURE_CHARS = 400_000  # of one page sent from the user's browser
MAX_ATTACHMENT = 30_000_000  # bytes of one file attached to a message
MAX_ATTACHMENTS = 20  # to one message
MAX_TITLE = 100
EXTENSION_ORIGINS = ("chrome-extension://", "moz-extension://")
MAX_FOLDERS = 20  # a coding task may read besides its project
MAX_FOLDER_OPTIONS = 40  # offered to complete a folder being typed


class TurnStopped(Stopped):
    """The user pressed stop, or left and the reply took too long."""


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Turn:
    """One exchange in progress: the events produced so far, and who is watching.

    Events are kept so a reloaded page can replay the turn from the start.
    """

    def __init__(self, user_text: str, start_len: int, detached_timeout: float = 0):
        self.user_text = user_text
        self.start_len = start_len  # messages in the conversation before this turn
        self.detached_timeout = detached_timeout  # seconds it may run with no page watching; 0 for no limit
        self.attached: list[dict] = []  # files that came with the message
        self.events: list[dict] = []
        self.changed = threading.Condition()
        self.done = False
        self.cancelled = False
        self.listeners = 0
        self.detached_at = time.monotonic()
        self.questions: dict[str, dict] = {}  # open permission questions: id -> answered, answer, question

    def emit(self, **event) -> None:
        with self.changed:
            self.events.append({**event, "at": time.time()})  # the page shows how long ago things happened
            self.changed.notify_all()

    def finish(self) -> None:
        with self.changed:
            self.done = True
            self.changed.notify_all()

    def attach(self) -> None:
        with self.changed:
            self.listeners += 1

    def detach(self) -> None:
        with self.changed:
            self.listeners -= 1
            self.detached_at = time.monotonic()

    def unwatched_for(self) -> float:
        with self.changed:
            return 0.0 if self.listeners else time.monotonic() - self.detached_at

    def abandoned(self) -> bool:
        return self.cancelled or bool(self.detached_timeout and self.unwatched_for() > self.detached_timeout)

    def check(self) -> None:
        if self.abandoned():
            raise TurnStopped


class WebUI:
    """Turns the agent's output into events for the page (see tools.UI)."""

    def __init__(self, turn: Turn):
        self.turn = turn
        self.doing = ""

    def status(self, doing: str) -> None:
        if doing != self.doing:
            self.doing = doing
            self.turn.emit(type="status", text=doing)

    def text(self, delta: str) -> None:
        self.turn.check()
        self.status("the model is writing its reply")
        self.turn.emit(type="text", text=delta)

    def thinking(self, delta: str) -> None:
        self.turn.check()
        self.status("the model is thinking")
        self.turn.emit(type="thinking", text=delta)

    def notice(self, message: str) -> None:
        self.turn.emit(type="notice", text=message)

    def ask(self, question: str, choices: dict[str, str]) -> str:
        question_id = secrets.token_hex(4)
        answered = threading.Event()
        self.turn.questions[question_id] = {
            "answered": answered, "answer": "n", "question": question, "choices": choices, "asked": time.monotonic(),
        }
        before = self.doing
        self.status("waiting for your answer")
        self.turn.emit(type="ask", id=question_id, question=question, choices=choices, **self.ask_extra(question, choices))
        # It waits for as long as the user is away. Only stopping the turn answers for them, with no.
        while not answered.wait(0.25):
            if self.turn.abandoned():
                break
        answer = self.turn.questions.pop(question_id)["answer"]
        self.turn.emit(type="answered", id=question_id, answer=answer)
        self.status(before or "starting")  # a question can come before anything else has been reported
        return answer


    def ask_extra(self, question: str, choices: dict[str, str]) -> dict:
        """More to send with a question, for an interface that needs it."""
        return {}


def _display(messages: list[dict], summary_upto: int = 0) -> list[dict]:
    """Saved messages as the blocks the page shows."""
    blocks = []
    for index, m in enumerate(messages):
        if index == summary_upto and index:
            blocks.append({"type": "notice", "text": "the model now sees a summary of everything above this line"})
        if m["role"] == "user":
            blocks.append({"type": "user", "text": m["content"]})
        elif m["role"] == "assistant":
            if m.get("thinking"):
                blocks.append({"type": "thinking", "text": m["thinking"]})
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for call in m.get("tool_calls") or []:
                try:
                    args = json.loads(call["function"]["arguments"])
                    detail = next((str(args[k]) for k in ("path", "query", "fact", "text") if k in args), "")
                except (ValueError, TypeError, AttributeError):
                    detail = ""
                blocks.append({"type": "notice", "text": f"{call['function']['name']}: {detail[:200]}"})
    return blocks


class App:
    """Everything the page can ask for. Independent of HTTP."""

    ui_class = WebUI

    def __init__(
        self,
        providers: dict[str, Provider],
        default_provider: str,
        store: Store,
        detached_timeout: float = 0,
        trust: str = "ask",
    ):
        self.trust = trust
        self.providers = providers
        self.default_provider = default_provider
        self.store = store
        self.store.sweep_attachments()
        self.detached_timeout = detached_timeout
        self.lock = threading.Lock()
        self.agents: dict[str, Agent] = {}  # kept so session approvals last while the server runs
        self.turns: dict[str, Turn] = {}
        self.free: set[str] = set()  # coding tasks told to run commands freely before they had an agent here
        self.jobs: dict[str, threading.Event] = {}  # research running here -> its stop signal
        # A sign-in to Google going on in the user's browser: its address, and how it ended if it failed.
        self.google_sign_in: dict = {"pending": False, "url": "", "problem": "", "cancel": threading.Event()}

    def activity(self) -> dict:
        """What is running in the background here, and what is waiting for the
        user. The page asks often, so nothing is read from disk."""
        running, waiting = [], []
        for conversation_id, turn in list(self.turns.items()):
            if turn.done:
                continue
            running.append({"kind": "conversation", "id": conversation_id})
            questions = list(turn.questions.values())
            if questions:
                conv = self.agents[conversation_id].conversation
                waiting.append(
                    {
                        "kind": "conversation",
                        "id": conversation_id,
                        "title": conv["title"] or " ".join(turn.user_text.split())[:60],
                        "emoji": conv.get("emoji"),
                        "color": conv.get("color"),
                        "question": questions[0]["question"].split("\n", 1)[0][:200],
                    }
                )
        running += [{"kind": "research", "id": research_id} for research_id in list(self.jobs)]
        return {"running": running, "waiting": waiting}

    def shutdown(self, wait: float = 3.0) -> tuple[int, int]:
        """Stop everything running here. Returns how many replies and how many
        research jobs were cut off."""
        turns = [turn for turn in self.turns.values() if not turn.done]
        for turn in turns:
            turn.cancelled = True
        stops = list(self.jobs.values())
        for stop in stops:
            stop.set()
        deadline = time.monotonic() + wait  # long enough for a job to record that it was stopped
        while self.jobs and time.monotonic() < deadline:
            time.sleep(0.05)
        return len(turns), len(stops)

    def _running(self, conversation_id: str) -> Turn | None:
        turn = self.turns.get(conversation_id)
        return turn if turn and not turn.done else None

    def state(self) -> dict:
        try:
            listed, problem = self.store.workspaces.list(), ""
        except WorkspaceError as e:
            listed, problem = [], str(e)
        return {
            "workspaces": [
                {**{k: w[k] for k in ("id", "name", "local_only", "folder")}, "asks": bool(w["problem"]) or any(not i["approved"] for i in w["include"])}
                for w in listed
            ],
            "workspaces_problem": problem,
            "default_provider": self.default_provider,
            "providers": [
                {
                    "name": p.name,
                    "type": p.type,
                    "local": p.is_local,
                    "ready": not p.needs_key or bool(p.api_key),
                    "model": p.model,
                    "policy_note": p.policy_note,
                    "policy_url": p.policy_url,
                }
                for p in self.providers.values()
            ],
            "search": self.search_state(),
            "project": str(find_project()),  # where a new coding task works unless another folder is chosen
            "projects": self._projects(),
            "trust": self.trust,
            "max_attachment": MAX_ATTACHMENT,
            "sandbox": sandbox.status(),
            "conversations": self._conversation_list(),
        }

    def _projects(self) -> list[str]:
        """Folders coding tasks have worked in before, latest first, to choose from again."""
        used = [c.get("project") for c in self.store.list() if c.get("mode") == "code"]
        return list(dict.fromkeys(p for p in [str(find_project()), *used] if p and Path(p).is_dir()))[:12]

    def folder(self, text: str) -> dict:
        """For the page's folder boxes: whether what is typed is a folder that
        can be used, and the folders that would complete it."""
        typed = Path(text.strip()).expanduser()
        options = []
        if text.strip() and typed.is_absolute():
            parent, start = (typed, "") if text.endswith("/") else (typed.parent, typed.name)
            try:
                options = sorted(
                    str(entry)
                    for entry in parent.iterdir()
                    if entry.name.startswith(start) and (start.startswith(".") or not entry.name.startswith(".")) and entry.is_dir()
                )[:MAX_FOLDER_OPTIONS]
            except OSError:
                pass
        try:
            return {"folder": str(chosen_folder(text)), "error": None, "options": options}
        except ValueError as e:
            return {"folder": None, "error": str(e), "options": options}

    def set_folders(self, conversation_id: str, names: list) -> dict:
        """Change which folders a coding task may read besides its project."""
        with self.lock:
            if self._running(conversation_id):
                raise ApiError(409, "wait until this conversation has finished answering")
            try:
                conversation = self.store.load(conversation_id)
            except (OSError, ValueError):
                raise ApiError(404, "no such conversation") from None
            if conversation.get("mode") != "code":
                raise ApiError(400, "this is not a coding task")
            conversation["folders"] = self._folders(names)
            self.store.save(conversation)
        return {"folders": conversation["folders"]}

    def file_changes(self, conversation_id: str, undo: bool = False) -> dict:
        """What the conversation changed in the user's files and what undoing
        its last request would put back; with undo, after doing that. The
        page shows the plan first, so pressing its button is the approval."""
        with self.lock:
            if undo and self._running(conversation_id):
                raise ApiError(409, "wait until this conversation has finished answering")
            try:
                conversation = self.store.load(conversation_id)
            except (OSError, ValueError):
                raise ApiError(404, "no such conversation") from None
            undone = None
            if undo:
                undone = changes.undo(self.store, conversation_id)
                changes.note_undone(self.store, conversation, undone)
            entries = self.store.load_changes(conversation_id)
        return {"files": changes.files(entries), "undo": changes.plan(entries), "undone": undone}

    def free_commands(self, conversation_id: str) -> bool:
        """Whether this coding task may run any command without asking."""
        agent = self.agents.get(conversation_id)
        return agent.toolbox.policy.free_run if agent else conversation_id in self.free

    def set_free_commands(self, conversation_id: str, on: bool) -> dict:
        """The user's own switch for it, on the page. It is kept in memory
        only, so it ends when the program does."""
        with self.lock:
            try:
                conversation = self.store.load(conversation_id)
            except (OSError, ValueError):
                raise ApiError(404, "no such conversation") from None
            if conversation.get("mode") != "code":
                raise ApiError(400, "this is not a coding task")
            agent = self.agents.get(conversation_id)
            if agent:
                agent.toolbox.policy.set_free_run(on)
            elif on:
                self.free.add(conversation_id)  # applied when the task next does something
            else:
                self.free.discard(conversation_id)
        return {"free_commands": self.free_commands(conversation_id)}

    @staticmethod
    def _folders(names) -> list[str]:
        if not isinstance(names, list) or len(names) > MAX_FOLDERS:
            raise ApiError(400, "bad list of folders")
        try:
            return list(dict.fromkeys(str(chosen_folder(str(name))) for name in names))
        except ValueError as e:
            raise ApiError(400, str(e)) from None

    def search_state(self) -> dict:
        try:
            using = search.current().name
        except ValueError:
            using = ""
        return {
            "using": using,
            "services": [
                {"name": s.name, "ready": s.ready, "local": s.is_local, "note": s.policy_note, "url": s.policy_url}
                for s in search.load_backends().values()
            ],
        }

    # ---- the Google account whose mail and calendar may be read ----

    def google_state(self) -> dict:
        problem = self.google_sign_in["problem"]
        ready = True
        try:
            google.client()
        except google.GoogleError as e:
            ready, problem = False, problem or str(e)
        return {
            "account": google.account(),
            "ready": ready,  # whether there is an OAuth client to sign in with
            "pending": self.google_sign_in["pending"],
            "url": self.google_sign_in["url"] if self.google_sign_in["pending"] else "",
            "problem": problem,
        }

    def _google_changed(self) -> None:
        """Conversations already open here get, or lose, the mail and calendar tools."""
        with self.lock:
            for agent in self.agents.values():
                agent.toolbox.refresh_tools()

    def google_connect(self, open_browser=webbrowser.open) -> dict:
        """Start a sign-in in the user's browser, which is on this machine, and return at once."""
        with self.lock:
            state = self.google_sign_in
            if state["pending"]:
                return self.google_state()
            try:
                google.client()
            except google.GoogleError as e:
                raise ApiError(400, str(e)) from None
            cancel = threading.Event()
            state.update(pending=True, url="", problem="", cancel=cancel)
        known = threading.Event()

        def run() -> None:
            problem = ""
            try:
                google.connect(
                    lambda _: None, open_browser,
                    on_url=lambda url: (state.update(url=url), known.set()), cancelled=cancel.is_set,
                )
            except ProviderError as e:
                problem = "" if cancel.is_set() else str(e)
            except Exception as e:  # a thread that died silently would leave the page waiting for ever
                problem = f"the sign-in failed: {e}"
            finally:
                with self.lock:
                    if state["cancel"] is cancel:
                        state.update(pending=False, url="", problem=problem)
                known.set()
            self._google_changed()

        threading.Thread(target=run, daemon=True).start()
        known.wait(5)
        return self.google_state()

    def google_cancel(self) -> dict:
        with self.lock:
            self.google_sign_in["cancel"].set()
            self.google_sign_in.update(pending=False, url="", problem="")
        return self.google_state()

    def google_disconnect(self) -> dict:
        self.google_cancel()
        google.disconnect()
        self._google_changed()
        return self.google_state()

    # ---- the schedule ----

    def schedule_state(self) -> dict:
        """The agenda and the reminders now due, as the page shows them."""
        now = datetime.now()

        def row(entry: dict) -> dict:
            item = entry["item"]
            return {
                "id": item["id"],
                "kind": item["kind"],
                "title": item["title"],
                "at": entry["at"],
                "when": schedule.line(entry, now).split(" — ", 1)[1].split(" · ")[0],
                "notes": item.get("notes", ""),
            }

        try:
            found = self.store.schedule.agenda(now)
            reminders = self.store.schedule.due_reminders(now)
        except schedule.ScheduleError as e:
            return {"problem": str(e), "reminders": [], "sections": []}
        headings = {"overdue": "Overdue", "today": "Today", "upcoming": "Coming up", "undated": "To do some time"}
        return {
            "problem": None,
            "reminders": [row(e) for e in reminders],
            "sections": [
                {"key": key, "heading": heading, "items": [row(e) for e in found[key]]}
                for key, heading in headings.items()
                if found[key]
            ],
        }

    def schedule_act(self, action: str, body: dict) -> dict:
        """What the page's own buttons do: mark done, remove, or dismiss a reminder."""
        try:
            if action == "done":
                self.store.schedule.done(body.get("id"), body.get("undo") is True)
            elif action == "remove":
                self.store.schedule.remove(body.get("id"))
            else:
                self.store.schedule.acknowledge(body.get("id"), str(body.get("at", "")))
        except schedule.ScheduleError as e:
            raise ApiError(400, str(e)) from None
        return self.schedule_state()

    # ---- research, which runs in the background for as long as the server does ----

    def research_list(self) -> dict:
        try:
            allows = research.describe(search.current())
        except ValueError as e:
            allows = str(e)
        return {
            "allows": allows,
            "jobs": [
                {
                    "id": j["id"],
                    "topic": j["topic"],
                    "title": j.get("title") or j["topic"],
                    "emoji": j.get("emoji"),
                    "color": j.get("color"),
                    "status": research.status(j, self.store, j["id"] in self.jobs),
                    "created": j["created"],
                    "sources": len(j["sources"]),
                    "last": j["log"][-1] if j["log"] else "",
                }
                for j in self.store.list_research()
            ],
        }

    def research_get(self, research_id: str) -> dict:
        try:
            job = self.store.load_research(research_id)
        except (OSError, ValueError):
            raise ApiError(404, "no such research") from None
        job["status"] = research.status(job, self.store, research_id in self.jobs)
        return job

    def research_start(self, topic: str, provider_name: str, model: str | None, retry: str | None = None) -> str:
        """Start a job, or with retry, write the report again for a job whose reading was done."""
        job = None
        if retry:
            job = self.research_get(retry)
            if job["status"] in ("running", "done") or not job.get("gathered"):
                raise ApiError(409, "this research cannot be retried")
            topic = job["topic"]
        topic = " ".join(topic.split())
        if not topic:
            raise ApiError(400, "empty topic")
        provider = self._provider(provider_name)
        try:
            model = pick_model(provider, model)
            backend = search.current()
        except (ProviderError, ValueError) as e:
            raise ApiError(400, str(e)) from None
        job = job or self.store.new_research(topic)
        job["status"] = "running"
        self.store.save_research(job)
        stop = threading.Event()
        self.jobs[job["id"]] = stop

        def work():
            try:
                research.Research(provider, model, self.store, backend, stop=stop).run(topic, job)
            except research.Busy:
                pass  # another program took it up first; the record is theirs to write
            except Exception as e:  # keep the server alive; the job file says what happened
                job.update(status="failed", error=f"internal error: {e!r}", finished=time.time())
                self.store.save_research(job)
            finally:
                self.jobs.pop(job["id"], None)

        threading.Thread(target=work, daemon=True).start()
        return job["id"]

    def research_stop(self, research_id: str) -> None:
        stop = self.jobs.get(research_id)
        if stop:
            stop.set()

    def research_delete(self, research_id: str) -> None:
        if research_id in self.jobs:
            raise ApiError(409, "this research is still running; stop it first")
        try:
            self.store.delete_research(research_id)
        except (OSError, ValueError):
            raise ApiError(404, "no such research") from None

    def select_search(self, name: str) -> dict:
        try:
            search.select(name)
        except ValueError as e:
            raise ApiError(400, str(e)) from None
        return self.search_state()

    def _conversation_list(self) -> list[dict]:
        saved = self.store.list()
        known = {c["id"] for c in saved}
        # A new conversation is not on disk until its first reply is complete.
        unsaved = [
            {
                "id": cid, "title": " ".join(turn.user_text.split())[:60], "updated": time.time(),
                "workspace": self.agents[cid].conversation.get("workspace"),
            }
            for cid, turn in list(self.turns.items())
            if not turn.done and cid not in known
        ]
        rows = unsaved + [
            {
                "id": c["id"],
                "title": c["title"],
                "updated": c["updated"],
                "emoji": c.get("emoji"),
                "color": c.get("color"),
                "coding": c.get("mode") == "code",
                "workspace": c.get("workspace"),
            }
            for c in saved
        ]
        return [
            {**row, "running": bool(turn), "waiting": bool(turn and turn.questions)}
            for row in rows
            for turn in [self._running(row["id"])]
        ]

    def models(self, provider_name: str) -> dict:
        provider = self._provider(provider_name)
        try:
            # By name, ignoring any path prefix, so a family (glm, kimi, ...) sits together.
            return {"models": sorted(local_models(provider), key=lambda m: (m.rsplit("/", 1)[-1].lower(), m))}
        except ProviderError as e:
            raise ApiError(502, str(e)) from None

    def retention(self, provider_name: str, model: str) -> dict:
        """What AWS reports about keeping this connection's prompts; empty text for other providers."""
        return {"text": retention_line(self._provider(provider_name), model or None)}

    def assessment(self, provider_name: str, model: str, conversation_id: str, notes: str | None = None, now: bool = False) -> dict:
        """How private, safe, available and smart this setup is. See assessment.py.

        When the user's notes have not been read for this setup, or with now, a
        model is set to reading them, and the page asks again. notes: what the
        user has written, to save first."""
        provider = self._provider(provider_name)
        model = model or provider.model
        if not model:
            raise ApiError(400, "no model chosen")
        conversation = None
        if conversation_id:
            turn = self._running(conversation_id)
            try:
                conversation = self.agents[conversation_id].conversation if turn else self.store.load(conversation_id)
            except (OSError, ValueError):
                raise ApiError(404, "no such conversation") from None
        free = bool(conversation_id) and self.free_commands(conversation_id)
        try:
            if notes is not None:
                assessor.write_notes(self.store, notes)
        except (assessor.AssessorError, OSError) as e:
            raise ApiError(400, str(e)) from None

        def assess(with_ai: bool) -> dict:
            return assessment.assess(provider, model, self.store, self.trust, conversation, free, with_ai=with_ai)

        found = assess(True)
        if found["ai"]["status"] == "needed" or now and found["ai"]["status"] != "none":
            assessor.start(assess(False), self.store, provider, model, self.providers)
            found = assess(True)
        return {
            **found,
            "line": assessment.status_line(found),
            "ai_line": assessment.ai_line(found),
            "levels": assessment.LEVELS,
            "notes": assessor.read_notes(self.store),
        }

    def _provider(self, name: str) -> Provider:
        if name not in self.providers:
            raise ApiError(400, f"unknown provider '{name}'")
        try:
            return ready(self.providers[name])
        except ProviderError as e:
            raise ApiError(400, str(e)) from None

    def conversation(self, conversation_id: str) -> dict:
        turn = self._running(conversation_id)
        if turn:  # show it as it was before the turn; the page replays the turn's events
            conv = self.agents[conversation_id].conversation
            messages = conv["messages"][: turn.start_len]
        else:
            try:
                conv = self.store.load(conversation_id)
            except (OSError, ValueError):
                raise ApiError(404, "no such conversation") from None
            messages = conv["messages"]
        return {
            "id": conv["id"],
            "title": conv["title"] or (" ".join(turn.user_text.split())[:60] if turn else ""),
            "emoji": conv.get("emoji"),
            "color": conv.get("color"),
            "provider": conv.get("provider"),
            "model": conv.get("model"),
            "project": conv.get("project") if conv.get("mode") == "code" else None,
            "folders": conv.get("folders", []) if conv.get("mode") == "code" else [],
            "workspace": conv.get("workspace"),
            "movable": not conv.get("mode"),  # into or out of a project
            "free_commands": self.free_commands(conv["id"]),
            "changes": len({entry["path"] for entry in self.store.load_changes(conv["id"])}),
            "blocks": _display(messages, conv.get("summary_upto", 0)),
            "running": bool(turn),
            "pending": turn.user_text if turn else None,
        }

    def start_turn(
        self,
        conversation_id: str | None,
        provider_name: str,
        model: str | None,
        text: str,
        coding: bool = False,
        project: str | None = None,
        folders: list | None = None,
        attachments: list | None = None,
        workspace: str | None = None,
        added: list | None = None,
    ) -> str:
        """attachments: ids of files handed over with attach(), to go with this message.
        workspace: the project a new conversation is in. added: names of files
        just put in the project's folder, which the message is to mention.
        project and folders count only when this starts a coding task: the
        folder it works in (else the one the server was started in) and the
        folders it may also read."""
        attached = self._attached(attachments or [])
        if not isinstance(added or [], list) or len(added or []) > MAX_ATTACHMENTS:
            raise ApiError(400, f"at most {MAX_ATTACHMENTS} files can go with one message")
        if added:
            names = ", ".join(" ".join(str(name).split())[:200] for name in added)
            text = f"{text.strip()}\n\n[Added to the project: {names}]".strip()
        if not text.strip() and not attached:
            raise ApiError(400, "empty message")
        chosen: tuple[Path | None, tuple[Path, ...]] = (None, ())
        if coding and not conversation_id:
            try:
                chosen = (chosen_folder(project) if project else None, tuple(Path(f) for f in self._folders(folders or [])))
            except ValueError as e:
                raise ApiError(400, str(e)) from None
        provider = self._provider(provider_name)
        try:
            model = pick_model(provider, model)
        except ProviderError as e:
            raise ApiError(400, str(e)) from None

        with self.lock:
            if conversation_id and self._running(conversation_id):
                raise ApiError(409, "this conversation is still answering")
            conversation = None
            if conversation_id:
                try:
                    conversation = self.store.load(conversation_id)  # fresh, in case the terminal added to it
                except (OSError, ValueError):
                    raise ApiError(404, "no such conversation") from None
            elif workspace and not coding:
                conversation = {**self.store.new_conversation(), "workspace": workspace}
            self._check_workspace(conversation, provider, new=not conversation_id)
            agent = self.agents.get(conversation_id) if conversation_id else None
            if agent is None or agent.provider.name != provider.name:
                # A new provider starts with no session approvals: what was approved
                # for a local model was not approved for sending to a cloud.
                agent = self.new_agent(provider, model, conversation, coding, *chosen)
                if conversation_id in self.free:
                    self.free.discard(conversation_id)
                    agent.toolbox.policy.set_free_run(True)
            else:
                agent.conversation, agent.model = conversation, model
            conversation_id = agent.conversation["id"]
            turn = Turn(with_attached(text, attached), len(agent.conversation["messages"]), self.detached_timeout)
            turn.attached = attached
            agent.ui = agent.toolbox.ui = self.ui_class(turn)
            agent.toolbox.stopped = turn.abandoned
            agent.toolbox.research_in_background = lambda topic: self.research_start(topic, provider.name, model)
            self.prepare(agent, turn)
            self.agents[conversation_id] = agent
            self.turns[conversation_id] = turn

        threading.Thread(target=self._run, args=(agent, turn, text), daemon=True).start()
        return conversation_id

    def _check_workspace(self, conversation: dict | None, provider: Provider, new: bool) -> None:
        """Said here, before the message leaves the box it was typed in. The agent checks again."""
        wanted = (conversation or {}).get("workspace")
        try:
            workspace = self.store.workspaces.get(wanted)
        except WorkspaceError as e:
            raise ApiError(400, str(e)) from None
        if new and wanted and workspace is None:
            raise ApiError(400, "that project is no longer there")
        if workspace and workspace["local_only"] and not provider.is_local:
            raise ApiError(400, f"Not sent. {workspace['name']} is for local models only: choose a local provider above, or change that in the project.")

    # ---- projects ----

    def workspace(self, workspace_id: str, action: str = "", body: dict | None = None) -> dict:
        """One project as the page shows it; with an action, after doing that."""
        store, body = self.store.workspaces, body or {}
        text = lambda key: str(body[key]) if body.get(key) is not None else None  # noqa: E731
        try:
            if action == "create":
                found = store.create(text("name") or "", text("folder") or "", body.get("local_only") is True)
            elif action == "update":
                only = body.get("local_only")
                found = store.update(workspace_id, text("name"), text("about"), only if isinstance(only, bool) else None)
            elif action == "include":
                found = store.include(workspace_id, text("path") or "", text("note") or "")
            elif action == "exclude":
                found = store.exclude(workspace_id, text("path") or "")
            elif action == "remove":
                store.remove(workspace_id)
                return {}
            else:
                found = store.get(workspace_id)
        except (WorkspaceError, OSError) as e:
            raise ApiError(400, str(e)) from None
        if found is None:
            raise ApiError(404, "no such project")
        return {**found, "files": store.files(found)}

    def add_file(self, workspace_id: str, name: str, data: bytes) -> dict:
        """Put a file the user chose into the project's folder. Any file can be
        kept there; the page is told if this is one the assistant cannot read."""
        try:
            saved = self.store.workspaces.save_upload(workspace_id, name, data)
        except (WorkspaceError, OSError) as e:
            raise ApiError(400, str(e)) from None
        try:
            documents.text_of(saved, data)
        except documents.DocumentError as e:
            return {"saved": saved, "unreadable": str(e)}
        return {"saved": saved}

    def set_workspace(self, conversation_id: str, workspace_id: str | None) -> dict:
        with self.lock:
            if self._running(conversation_id):
                raise ApiError(409, "wait until this conversation has finished answering")
            try:
                conversation = self.store.set_workspace(conversation_id, workspace_id)
            except OSError:
                raise ApiError(404, "no such conversation") from None
            except ValueError as e:
                raise ApiError(400, str(e)) from None
            self.agents.pop(conversation_id, None)  # what was approved for the session was approved elsewhere
        return {"workspace": conversation["workspace"]}

    def new_agent(self, provider: Provider, model: str, conversation: dict | None, coding: bool, *chosen) -> Agent:
        return Agent(provider, model, self.store, None, conversation, coding, self.trust, *chosen)

    def prepare(self, agent: Agent, turn: Turn) -> None:
        """Called with the lock held, just before a turn starts to run."""

    def _run(self, agent: Agent, turn: Turn, text: str) -> None:
        try:
            agent.send(text, turn.attached)
        except Stopped:
            saved = "What was done so far is saved." if agent.partial else "This exchange was not saved."
            turn.emit(type="error", text=f"Stopped. {saved}")
        except ProviderError as e:
            turn.emit(type="error", text=str(e))
        except Exception as e:  # keep the server alive and tell the user
            turn.emit(type="error", text=f"internal error: {e!r}")
        finally:
            turn.finish()

    def answer(self, conversation_id: str, question_id: str, answer: str) -> None:
        turn = self._running(conversation_id)
        question = turn.questions.get(question_id) if turn else None
        if question is None:
            raise ApiError(404, "that question is no longer open")
        question["answer"] = answer
        question["answered"].set()

    def stop(self, conversation_id: str) -> None:
        turn = self._running(conversation_id)
        if turn:
            turn.cancelled = True
            turn.emit(type="status", text="stopping")
            agent = self.agents.get(conversation_id)
            if agent:
                agent.interrupt()  # a model that is silent would otherwise be waited for

    def move(self, conversation_id: str, number: int, target_id: str | None) -> dict:
        with self.lock:
            if self._running(conversation_id) or (target_id and self._running(target_id)):
                raise ApiError(409, "wait until both conversations have finished answering")
            try:
                target, emptied = self.store.move_exchange(conversation_id, number, target_id)
            except OSError:
                raise ApiError(404, "no such conversation") from None
            except ValueError as e:
                raise ApiError(400, str(e)) from None
            if emptied:
                self.agents.pop(conversation_id, None)
                self.turns.pop(conversation_id, None)
        return {"target_id": target["id"], "source_deleted": emptied}

    def rename(self, conversation_id: str, title: str) -> dict:
        title = redact.Redactor().scrub(" ".join(title.split())[:MAX_TITLE])[0]
        if not title:
            raise ApiError(400, "a conversation needs a name")
        with self.lock:
            if self._running(conversation_id):
                raise ApiError(409, "wait until this conversation has finished answering")
            try:
                return {"title": self.store.rename(conversation_id, title)["title"]}
            except (OSError, ValueError):
                raise ApiError(404, "no such conversation") from None

    # ---- files attached to a message ----

    def attach(self, name: str, data: bytes) -> dict:
        """Take the text out of a file the user chose, and keep it until the message it is for is sent."""
        name = " ".join(re.split(r"[/\\]", name)[-1].split())[-150:] or "file"
        try:
            text = documents.text_of(name, data)
        except documents.DocumentError as e:
            raise ApiError(400, str(e)) from None
        return self.store.save_attachment(name, text)

    def detach(self, attachment_id: str) -> None:
        """The user took a file off again before sending it."""
        if self.store.attachment_used(attachment_id):
            raise ApiError(409, "that file is part of a conversation")
        try:
            self.store.delete_attachment(attachment_id)
        except OSError:
            raise ApiError(404, "no such file") from None

    def _attached(self, ids: list) -> list[dict]:
        if not isinstance(ids, list) or len(ids) > MAX_ATTACHMENTS:
            raise ApiError(400, f"at most {MAX_ATTACHMENTS} files can go with one message")
        found = [self.store.load_attachment(str(i)) for i in dict.fromkeys(map(str, ids))]
        if None in found:
            raise ApiError(400, "an attached file is no longer here; take it off and attach it again")
        return [{k: a[k] for k in ("id", "name", "chars")} for a in found]

    def delete(self, conversation_id: str) -> None:
        with self.lock:
            if self._running(conversation_id):
                raise ApiError(409, "this conversation is still answering")
            self.agents.pop(conversation_id, None)
            self.turns.pop(conversation_id, None)
            try:
                self.store.delete(conversation_id)
            except OSError:
                raise ApiError(404, "no such conversation") from None


class Handler(BaseHTTPRequestHandler):
    server_version = "private_ai"
    sys_version = ""

    @property
    def app(self) -> App:
        return self.server.app

    def log_message(self, *args):
        pass  # conversation ids are in URLs; keep them out of the terminal

    # ---- gatekeeping ----

    def _allowed(self) -> bool:
        host = self.headers.get("Host", "")
        if host.rsplit(":", 1)[0] not in LOCAL_HOSTS:
            return False  # a foreign name pointed at this machine (DNS rebinding)
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{host}":
            return False  # sent by another site's page
        cookie = SimpleCookie(self.headers.get("Cookie", "")).get(COOKIE)
        if cookie is None or not hmac.compare_digest(cookie.value, self.server.token):
            return False
        self.server.last_seen = time.monotonic()
        return True

    def _welcome(self) -> None:
        """Give the browser its cookie and send it to the page, without the secret in the address."""
        cookie = f"{COOKIE}={self.server.token}; HttpOnly; SameSite=Strict; Path=/"
        self._send(303, b"", "text/plain", {"Location": "/", "Set-Cookie": cookie})

    def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; form-action 'none'",
        )
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, status: int = 200) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def _bytes(self, limit: int) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 <= length <= limit:
            raise ApiError(413, "request too large")
        return self.rfile.read(length)

    def _body(self, limit: int = MAX_BODY) -> dict:
        try:
            data = json.loads(self._bytes(limit) or b"{}")
        except ValueError:
            raise ApiError(400, "body is not JSON") from None
        if not isinstance(data, dict):
            raise ApiError(400, "body is not a JSON object")
        return data

    def _handle(self, method: str) -> None:
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        try:
            # The link from the terminal: trade the secret for a cookie, then drop it from the URL.
            if method == "GET" and url.path == "/" and "token" in query:
                if not hmac.compare_digest(query["token"][0], self.server.token):
                    raise ApiError(403, "That link is out of date. Use the one printed in the terminal.")
                return self._welcome()
            # The link from `private-ai app`: a ticket that works once, so the lasting secret is
            # never on a command line or in the browser's history.
            if method == "GET" and url.path == "/" and "ticket" in query:
                if not self.server.use_ticket(query["ticket"][0]):
                    raise ApiError(403, "That link has been used or is out of date. Open private_ai again.")
                return self._welcome()
            if url.path == "/capture":
                return self._capture(method)
            if not self._allowed():
                raise ApiError(403, "Open the link printed in the terminal where private-ai web is running.")
            if method == "POST" and url.path == "/api/ticket":
                return self._json({"ticket": self.server.new_ticket()})
            if method == "POST" and url.path == "/api/quit":
                self._json({"ok": True})
                if self.server.watch:
                    self.server.watch.restart = False
                threading.Thread(target=self.server.shutdown, daemon=True).start()  # shutdown waits for the loop
                return
            if method == "POST" and url.path == "/api/restart":
                if not self.server.watch or self.server.watch.status != "waiting":
                    raise ApiError(409, "there is no new version waiting to start")
                self.server.watch.now.set()
                return self._json({"ok": True})
            if method == "GET":
                return self._route(method, url.path, query)
            with self.server.working():
                self._route(method, url.path, query)
        except ApiError as e:
            self._json({"error": str(e)}, e.status)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _capture(self, method: str) -> None:
        """A page handed in by the browser extension. See the top of this file for who may."""
        origin = self.headers.get("Origin") or ""
        # An extension's own pages are let read the answer. Nothing is said to any other page.
        cors = {"Access-Control-Allow-Origin": origin, "Vary": "Origin"} if origin.startswith(EXTENSION_ORIGINS) else {}
        try:
            if self.headers.get("Host", "").rsplit(":", 1)[0] not in LOCAL_HOSTS or (origin and not cors):
                raise ApiError(403, "Only the private_ai browser extension can send a page.")
            if method == "OPTIONS":  # a browser asking, before it sends, whether it may
                allow = {
                    "Access-Control-Allow-Methods": "GET, POST",
                    "Access-Control-Allow-Headers": "authorization, content-type",
                    "Access-Control-Allow-Private-Network": "true",
                    "Access-Control-Max-Age": "600",
                }
                return self._send(204, b"", "text/plain", {**cors, **allow})
            key = self.app.store.capture_key()
            given = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if not key or not hmac.compare_digest(given.encode(), key.encode()):
                raise ApiError(403, "The key was not accepted. `private-ai extension` prints the one to use.")
            if method == "GET":  # the extension checking its key
                return self._send(200, b'{"ok": true}', "application/json", cors)
            if method != "POST":
                raise ApiError(404, "not found")
            body = self._body(MAX_CAPTURE_BODY)
            text = body.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ApiError(400, "The page had no text to send.")
            address = str(body.get("url") or "")
            capture = self.app.store.save_capture(
                address if address.startswith(("http://", "https://")) else "",
                str(body.get("title") or ""),
                text[:MAX_CAPTURE_CHARS],
                body.get("selection") is True,
            )
            sent = {"ok": True, "id": capture["id"], "chars": capture["chars"], "cut": len(text) > MAX_CAPTURE_CHARS}
            self._send(200, json.dumps(sent).encode(), "application/json", cors)
        except ApiError as e:
            self._send(e.status, json.dumps({"error": str(e)}).encode(), "application/json", cors)

    def _route(self, method: str, path: str, query: dict) -> None:
        app = self.app
        static = "index.html" if path == "/" else path.lstrip("/")
        conv = re.fullmatch(r"/api/conversations/([\w-]+)(/events|/answer|/stop|/move|/folders|/commands|/changes|/undo|/title|/workspace)?", path)
        space = re.fullmatch(r"/api/workspaces/([0-9a-f]+)(/include|/exclude|/files)?", path)
        attached = re.fullmatch(r"/api/attachments/([0-9a-f]+)", path)
        job = re.fullmatch(r"/api/research/([\w-]+)(/stop)?", path)

        if method == "GET" and static in STATIC_TYPES:
            self._send(200, self.server.static[static], STATIC_TYPES[static])
        elif method == "GET" and path == "/api/state":
            self._json(app.state())
        elif method == "GET" and path == "/api/activity":
            watch = self.server.watch
            self._json({**app.activity(), "code": self.server.code, "update": watch.status if watch else ""})
        elif method == "GET" and path == "/api/models":
            self._json(app.models(query.get("provider", [""])[0]))
        elif method == "GET" and path == "/api/assessment":
            self._json(app.assessment(*(query.get(k, [""])[0] for k in ("provider", "model", "conversation"))))
        elif method == "POST" and path == "/api/assessment":
            body = self._body()
            asked = (str(body.get(k) or "") for k in ("provider", "model", "conversation"))
            self._json(app.assessment(*asked, notes=str(body.get("notes", "")), now=True))
        elif method == "GET" and path == "/api/retention":
            self._json(app.retention(query.get("provider", [""])[0], query.get("model", [""])[0]))
        elif method == "GET" and path == "/api/folder":
            self._json(app.folder(query.get("path", [""])[0]))
        elif method == "GET" and path == "/api/memory":
            self._json({"facts": app.store.memory()})
        elif method == "GET" and path == "/api/google":
            self._json(app.google_state())
        elif method == "POST" and path == "/api/google/connect":
            self._json(app.google_connect())
        elif method == "POST" and path == "/api/google/cancel":
            self._json(app.google_cancel())
        elif method == "POST" and path == "/api/google/disconnect":
            self._json(app.google_disconnect())
        elif method == "GET" and path == "/api/schedule":
            self._json(app.schedule_state())
        elif method == "POST" and path in ("/api/schedule/done", "/api/schedule/remove", "/api/schedule/seen"):
            self._json(app.schedule_act(path.rsplit("/", 1)[1], self._body()))
        elif method == "GET" and path == "/api/research":
            self._json(app.research_list())
        elif method == "POST" and path == "/api/research":
            body = self._body()
            started = app.research_start(
                str(body.get("topic", "")), str(body.get("provider", "")), body.get("model"), body.get("retry")
            )
            self._json({"id": started})
        elif job and method == "GET" and job[2] is None:
            self._json(app.research_get(job[1]))
        elif job and method == "DELETE" and job[2] is None:
            app.research_delete(job[1])
            self._json({})
        elif job and method == "POST" and job[2] == "/stop":
            app.research_stop(job[1])
            self._json({})
        elif method == "POST" and path == "/api/search":
            self._json(app.select_search(str(self._body().get("name", ""))))
        elif method == "POST" and path == "/api/memory/forget":
            app.store.forget(str(self._body().get("fact", "")), exact=True)
            self._json({"facts": app.store.memory()})
        elif method == "POST" and path == "/api/chat":
            body = self._body()
            conversation_id = app.start_turn(
                body.get("conversation_id"),
                str(body.get("provider", "")),
                body.get("model"),
                str(body.get("text", "")),
                body.get("coding") is True,
                str(body["project"]) if body.get("project") else None,
                body.get("folders"),
                body.get("attachments"),
                str(body["workspace"]) if body.get("workspace") else None,
                body.get("added"),
            )
            self._json({"conversation_id": conversation_id})
        elif method == "POST" and path == "/api/attachments":
            self._json(app.attach(query.get("name", [""])[0], self._bytes(MAX_ATTACHMENT)))
        elif attached and method == "DELETE":
            app.detach(attached[1])
            self._json({})
        elif method == "POST" and path == "/api/workspaces":
            self._json(app.workspace("", "create", self._body()))
        elif space and method == "POST" and space[2] == "/files":
            self._json(app.add_file(space[1], query.get("name", [""])[0], self._bytes(MAX_ATTACHMENT)))
        elif space and method == "POST":
            self._json(app.workspace(space[1], (space[2] or "/update")[1:], self._body()))
        elif space and method == "GET" and space[2] is None:
            self._json(app.workspace(space[1]))
        elif space and method == "DELETE" and space[2] is None:
            self._json(app.workspace(space[1], "remove"))
        elif conv and method == "POST" and conv[2] == "/workspace":
            self._json(app.set_workspace(conv[1], str(self._body().get("workspace") or "") or None))
        elif conv and method == "POST" and conv[2] == "/title":
            self._json(app.rename(conv[1], str(self._body().get("title", ""))))
        elif conv and method == "GET" and conv[2] is None:
            self._json(app.conversation(conv[1]))
        elif conv and method == "DELETE" and conv[2] is None:
            app.delete(conv[1])
            self._json({})
        elif conv and method == "GET" and conv[2] == "/events":
            self._events(app.turns.get(conv[1]))
        elif conv and method == "POST" and conv[2] == "/answer":
            body = self._body()
            app.answer(conv[1], str(body.get("id", "")), str(body.get("answer", "")))
            self._json({})
        elif conv and method == "POST" and conv[2] == "/move":
            body = self._body()
            number, target = body.get("exchange"), body.get("target")
            if type(number) is not int or number < 0 or not (target is None or isinstance(target, str)):
                raise ApiError(400, "bad request")
            self._json(app.move(conv[1], number, target))
        elif conv and method == "POST" and conv[2] == "/folders":
            self._json(app.set_folders(conv[1], self._body().get("folders")))
        elif conv and method == "GET" and conv[2] == "/changes":
            self._json(app.file_changes(conv[1]))
        elif conv and method == "POST" and conv[2] == "/undo":
            self._json(app.file_changes(conv[1], undo=True))
        elif conv and method == "POST" and conv[2] == "/commands":
            self._json(app.set_free_commands(conv[1], self._body().get("free") is True))
        elif conv and method == "POST" and conv[2] == "/stop":
            app.stop(conv[1])
            self._json({})
        else:
            raise ApiError(404, "not found")

    def _events(self, turn: Turn | None) -> None:
        """Stream a turn's events, one JSON object per line, until it is done."""
        if turn is None:
            raise ApiError(404, "nothing is running")
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        sent = 0
        turn.attach()
        try:
            while True:
                with turn.changed:
                    if sent == len(turn.events) and not turn.done:
                        turn.changed.wait(2)
                    batch, finished = turn.events[sent:], turn.done
                sent += len(batch)
                # The blank line when idle is how a closed tab gets noticed.
                data = "".join(json.dumps(e) + "\n" for e in batch) or "\n"
                self.wfile.write(data.encode())
                self.wfile.flush()
                if finished and not batch:
                    break
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            turn.detach()

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_DELETE(self):
        self._handle("DELETE")

    def do_OPTIONS(self):
        self._handle("OPTIONS")


TICKET_SECONDS = 60


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, app: App, port: int, token: str | None = None):
        super().__init__(("127.0.0.1", port), Handler)
        self.app = app
        self.token = token or secrets.token_urlsafe(24)
        self.last_seen = time.monotonic()  # when a page that holds the cookie last asked for anything
        self.tickets: dict[str, float] = {}
        self.ticket_lock = threading.Lock()
        self.code = stamp()  # which version this is
        self.static = {name: (STATIC / name).read_bytes() for name in STATIC_TYPES}
        self.watch: Watch | None = None
        self.work_lock = threading.Lock()
        self.requests = 0  # being answered now that may change something
        self.closed = False  # about to start again as a newer version

    @contextmanager
    def working(self):
        """Around a request that may change something or start work, so that a restart does not cut it off."""
        with self.work_lock:
            if self.closed:
                raise ApiError(503, "private_ai is restarting as a newer version. Try again in a few seconds.")
            self.requests += 1
        try:
            yield
        finally:
            with self.work_lock:
                self.requests -= 1

    def close_to_work(self, force: bool = False) -> bool:
        """Take on nothing more, if nothing is going on that a restart would cut off (or force)."""
        with self.ticket_lock:
            opening = any(until > time.monotonic() for until in self.tickets.values())  # a window on its way
        with self.work_lock:
            busy = self.requests or opening or self.app.activity()["running"] or self.app.google_sign_in["pending"]
            self.closed = force or not busy
            return self.closed

    def new_ticket(self) -> str:
        """A secret that opens the page once, within a minute."""
        ticket = secrets.token_urlsafe(24)
        with self.ticket_lock:
            now = time.monotonic()
            self.tickets = {t: until for t, until in self.tickets.items() if until > now}
            self.tickets[ticket] = now + TICKET_SECONDS
        return ticket

    def use_ticket(self, ticket: str) -> bool:
        with self.ticket_lock:
            until = self.tickets.pop(ticket, None)
        return until is not None and until > time.monotonic()


def make_server(app: App, port: int, token: str | None = None) -> Server:
    return Server(app, port, token)


def run_web(
    providers: dict[str, Provider], default_provider: str, port: int, detached_timeout: float, trust: str = "ask"
) -> int:
    app = App(providers, default_provider, Store(), detached_timeout, trust)
    try:
        server = make_server(app, port)
    except OSError as e:
        print(f"error: cannot listen on port {port} ({e.strerror}); try --port with another number")
        return 2
    server.watch = Watch(server)
    server.watch.start()
    print("private_ai web interface, for this machine only. Open:\n")
    print(f"  http://127.0.0.1:{server.server_port}/?token={server.token}\n")
    print("The link works only while this program is running. Press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. The web interface is no longer reachable.")
    finally:
        replies, jobs = app.shutdown()
        if replies:
            print(f"{replies} unfinished {'reply was' if replies == 1 else 'replies were'} lost.")
        if jobs:
            print(f"{jobs} research {'job was' if jobs == 1 else 'jobs were'} stopped. What was gathered is saved.")
        server.server_close()
    return 0
