"""The agent for a voice front end: words in, events out.

`private-ai voice` serves one other program on this machine, the one that
holds the microphone and the loudspeaker. That program turns speech into
text and text into speech; nothing here hears or speaks. It sends what the
user said and reads back a stream of events: pieces of the reply, the
model's reasoning, short lines saying what is being done, and questions.

* It listens on 127.0.0.1 only, and every request needs the secret in the
  token file.
* A voice conversation has no tools for files, commands or the browser
  (tools.VOICE_TOOLS): an approval given by ear cannot show what is approved.
  With a Google account connected it can read the calendar, and mail once the
  user has said yes to that in the conversation.
* A permission question is put to the user aloud, and what they say next
  answers it. Only a plain yes or no counts, and only for a few minutes.
  Anything else withdraws the question and is taken as a new message. More
  than a bare yes or no is passed on to the model, with the tool's result.
* A long question is cut short when it is said, and says so. "Details" has it
  read in full, and leaves it open.
* Research runs in the background. When a report is back the model is told
  with the user's next message, in whichever conversation that is, or at
  once if the front end asks (announce).
* A reply the user cut short is kept as far as they heard it, so the model
  does not later believe they heard the rest.
* A conversation that has been quiet for a while is written up: a note on it,
  and what it adds to the user's topics (see memory.py).

The protocol, all JSON:

    POST /turn      {conversation, text, note}  -> {conversation, from, answered}
    GET  /events?conversation=ID&from=N         -> one event per line, until the turn ends
    POST /stop      {conversation, heard}
    POST /announce  {conversation, note}        -> {started, from}
    GET  /health

Events have "n" (their place in the turn) and "type": text, thinking,
progress (a line to speak while a tool runs), notice, status, ask (with
"spoken", the question as it should be said), answered, end (the reply is
complete), stopped, error.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import stat
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from private_ai import research
from private_ai.agent import Agent, pick_model, ready
from private_ai.client import ProviderError
from private_ai.memory import Keeper
from private_ai.providers import Provider, config_path
from private_ai.store import Store, _write_private
from private_ai.tools import Stopped, report_text
from private_ai.web import LOCAL_HOSTS, MAX_BODY, ApiError, App, Turn, WebUI

QUESTION_SECONDS = 300  # how long a spoken question can still be answered
SPOKEN_WORDS = 25  # of what is being approved; a listener cannot skim, so more is only read on request
ANSWER_WORDS = 8  # an answer is short; anything longer is a new message, unless it is plainly a yes (_LONG_YES)
LONG_ANSWER_WORDS = 40
STOP_WAIT = 30  # seconds to let a stopped turn finish before a new one is refused
MAX_NOTE = 8000
MAX_HEARD = 20_000

# Said in a second voice while a tool runs, so a silence is not taken for a failure.
# Only once the tool has run this long: a permission question asked first is said
# instead, and a tool that is done at once needs no line.
PROGRESS_AFTER = 0.4
PROGRESS = {
    "web_search": "Searching the web.",
    "read_news": "Checking the news.",
    "fetch_page": "Reading a page.",
    "search_saved_pages": "Looking through pages I have read.",
    "search_conversations": "Looking through earlier conversations.",
    "find_research": "Looking through research reports.",
    "open_topic": "Looking at my notes.",
    "calendar_events": "Checking your calendar.",
    "mail_search": "Looking through your mail.",
    "mail_read": "Reading a message.",
    "schedule_list": "Checking your schedule.",
}

_YES = ("yes", "yeah", "yep", "yup", "sure", "okay", "ok", "please do", "go ahead", "do it", "go for it", "confirm")
_NO = ("no", "nope", "nah", "don't", "do not", "cancel", "never mind", "nevermind", "stop")
# People also answer in a full sentence: "Yes, I do want you to look at my email and tell me what matters". It has to
# say yes and then say to go on; "yeah I was thinking about the garden" is no answer. Nor is a yes with a condition.
_LONG_YES = re.compile(
    r"^(yes|yeah|yep|yup|sure|okay|ok)( \w+)? (please|go ahead|do (it|that|so)|that's (fine|okay|ok)|"
    r"i (do |really |definitely )?want you to|(i'd|i would) (really )?like you to|"
    r"you (can|may|should) (go|do|look|search|check|read|open|use|start|add|save|remember))\b"
)
_CONDITION = re.compile(
    r"\b(but|except|unless|instead|rather|only|just|first|before|not|don't|won't|never|wait|actually|however|different|without|if)\b"
)
_ALL = re.compile(r"\b(all|always|every|everything|whole conversation|from now on|stop asking|don't ask|do not ask)\b")
_DETAILS = re.compile(r"\b(details?|read (it|that|them|the (rest|topic|question))|(whole|full|entire) (thing|topic|question)|hear (it|the rest))\b")
_URL = re.compile(r"https?://([^/\s]+)\S*")

INTERRUPTED_HERE = "[The user interrupted here and heard nothing after this point.]"
INTERRUPTED_UNHEARD = "[The user interrupted before hearing any reply to this.]"
WITHDRAWN = "[The user was asked for permission, said something else instead, and so nothing was done.]"
AUTOMATIC = "[Automatic note, not from the user]"


def spoken_answer(text: str, choices: dict[str, str]) -> str | None:
    """What the user said, as an answer to a question: a key of choices, or
    None if it was not an answer. Only "y", "n" and "a" (the same for the rest
    of the session, where the question offers it) can be given by voice."""
    said = re.sub(r"[^\w' ]+", " ", text.lower().replace("’", "'"))
    said = " ".join(said.split())
    if not said:
        return None
    if len(said.split()) > ANSWER_WORDS:
        # Only ever a yes to this one question: "all" in a long sentence may be about something else.
        plain = len(said.split()) <= LONG_ANSWER_WORDS and _LONG_YES.search(said) and not _CONDITION.search(said)
        return "y" if plain and "y" in choices else None

    def starts(words: tuple[str, ...]) -> bool:
        return any(said == w or said.startswith(w + " ") for w in words)

    if starts(_NO):
        return "n" if "n" in choices else None
    if starts(_YES) and not re.search(r"\b(but|except|unless|instead)\b", said):
        if "a" in choices and _ALL.search(said):
            return "a"
        return "y" if "y" in choices else None
    return None


def wants_details(text: str) -> bool:
    """Whether what the user said asks to hear a shortened question in full.
    "Yes, read me the details" is not yet a yes; "no" is always a no."""
    said = " ".join(re.sub(r"[^\w' ]+", " ", text.lower().replace("’", "'")).split())
    if len(said.split()) > ANSWER_WORDS or any(said == w or said.startswith(w + " ") for w in _NO):
        return False
    return bool(_DETAILS.search(said))


def spoken_question(question: str, choices: dict[str, str], full: bool = False) -> str:
    """A permission question as it should be said aloud. What is being
    approved (the indented lines) is cut after SPOKEN_WORDS words and the
    explanation after its first sentence, unless full. "Details" is offered
    only when the first was cut: the second is the same every time. The cut is made here
    and not by the model, so what is said is always the start of what is
    really sent."""
    lines, cut = [], False
    for line in question.splitlines():
        text = _URL.sub(lambda m: f"a page on {m[1]}", line.strip())
        if not text:
            continue
        if line[0].isspace():
            words = text.split()
            if len(words) > SPOKEN_WORDS and not full:
                text, cut = " ".join(words[:SPOKEN_WORDS]).rstrip(",;:.") + ", and more.", True
        elif lines and not full:
            text = re.split(r"(?<=[.?!]) (?=[A-Z])", text, maxsplit=1)[0]
        lines.append(text if text[-1] in ".?!:" else text + ".")
    said = " ".join(lines)
    answers = "yes, yes to all, or no" if "a" in choices else "yes or no"
    return f"{said} Say {answers}{', or details to hear all of it' if cut else ''}."


def research_note(jobs: list[dict]) -> str:
    """What the model is told when research it started has come back."""
    parts = []
    for job in jobs:
        if job["status"] == "done" and job.get("report"):
            parts.append(
                f"{AUTOMATIC} The research you started for the user has finished. Tell them aloud what it found: "
                "the main findings first, then where sources disagree or something could not be confirmed. "
                "Do not read out addresses.\n\n" + report_text(job)
            )
        else:
            parts.append(
                f"{AUTOMATIC} The research you started on \"{job['topic']}\" did not finish: "
                f"{job.get('error') or job['status']}. Tell the user in one sentence. Do not start it again unless they ask."
            )
    return "\n\n".join(parts)


class VoiceUI(WebUI):
    """The agent's output as events for a front end that speaks (see tools.UI)."""

    model = ""
    progress_after = PROGRESS_AFTER
    _timer: threading.Timer | None = None

    def status(self, doing: str) -> None:
        changed = doing != self.doing
        super().status(doing)
        if not changed:
            return
        self._cancel_progress()
        if doing.startswith("using ") and doing[6:] in PROGRESS:
            self._timer = threading.Timer(self.progress_after, self._progress, [doing])
            self._timer.daemon = True
            self._timer.start()
        elif doing == "finishing":
            # The reply is complete. What follows (giving the conversation a
            # title) is not something to keep a listener waiting for.
            self.turn.emit(type="end", model=self.model)

    def _cancel_progress(self) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None

    def _progress(self, doing: str) -> None:
        if self.doing == doing and not self.turn.done:  # the tool is still running
            self.turn.emit(type="progress", text=PROGRESS[doing[6:]])

    def ask(self, question: str, choices: dict[str, str]) -> str:
        answer = super().ask(question, choices)
        if answer == "n":
            self._cancel_progress()  # the tool does not run, so there is nothing to announce
        return answer

    def ask_extra(self, question: str, choices: dict[str, str]) -> dict:
        return {"spoken": spoken_question(question, choices)}


class VoiceApp(App):
    """Voice conversations with one provider and model. Independent of HTTP."""

    ui_class = VoiceUI

    def __init__(self, provider: Provider, model: str | None, store: Store):
        super().__init__({provider.name: provider}, provider.name, store)
        self.model = model
        self.starting = threading.Lock()  # one message is taken in at a time
        self._note = ""
        # Research started by voice whose outcome the model has not been told
        # yet. Kept in a file, so a report that comes back after a restart, or
        # after its conversation has ended, still reaches the user.
        self.pending_path = store.root / "voice_research.json"

    def new_agent(self, provider: Provider, model: str, conversation: dict | None, coding: bool, *chosen) -> Agent:
        return Agent(provider, model, self.store, None, conversation, voice=True)

    def prepare(self, agent: Agent, turn: Turn) -> None:
        agent.note = self._note
        agent.ui.model = agent.model
        turn.heard = None
        turn.withdrawn = False  # stopped because a question was left unanswered
        provider, model = agent.provider, agent.model

        def start(topic: str) -> None:
            self._set_pending([*self._pending(), self.research_start(topic, provider.name, model)])

        agent.toolbox.research_in_background = start

    # ---- taking in what the user said ----

    def _question(self, turn: Turn) -> tuple[str, dict] | None:
        return next(iter(list(turn.questions.items())), None)

    def _stop_and_wait(self, conversation_id: str) -> None:
        turn = self._running(conversation_id)
        if not turn:
            return
        self.stop(conversation_id)
        deadline = time.monotonic() + STOP_WAIT
        with turn.changed:
            while not turn.done and time.monotonic() < deadline:
                turn.changed.wait(0.5)
        if not turn.done:
            raise ApiError(409, "the last reply has not stopped yet")

    def _pending(self) -> list[str]:
        try:
            found = json.loads(self.pending_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return [r for r in found if isinstance(r, str)] if isinstance(found, list) else []

    def _set_pending(self, ids: list[str]) -> None:
        _write_private(self.pending_path, json.dumps(ids))

    def _research_back(self) -> str:
        """What to tell the model about research that has ended since it was
        last told, or "" if there is none. Each outcome is told once."""
        back, waiting = [], []
        for research_id in self._pending():
            try:
                job = self.store.load_research(research_id)
            except (OSError, ValueError):
                continue  # deleted since; nothing to tell
            job["status"] = research.status(job, self.store, research_id in self.jobs)
            if job["status"] == "running":
                waiting.append(research_id)
            else:
                back.append(job)
        if not back:
            return ""
        self._set_pending(waiting)
        return research_note(back)

    def _start(self, conversation_id: str | None, text: str, note: str) -> str:
        self._note = note[:MAX_NOTE]
        return self.start_turn(conversation_id, self.default_provider, self.model, text)

    def say(self, conversation_id: str | None, text: str, note: str = "") -> dict:
        """What the user just said. It answers the question that is open, if
        it is an answer; otherwise it is a new message, and whatever was
        still running in the conversation is stopped first."""
        if not text.strip():
            raise ApiError(400, "empty message")
        with self.starting:
            turn = self._running(conversation_id) if conversation_id else None
            open_question = self._question(turn) if turn else None
            if open_question:
                question_id, question = open_question
                fresh = time.monotonic() - question["asked"] <= QUESTION_SECONDS
                if fresh and wants_details(text):
                    with turn.changed:
                        resume = len(turn.events)
                    question["asked"] = time.monotonic()
                    spoken = spoken_question(question["question"], question["choices"], full=True)
                    turn.emit(
                        type="ask", id=question_id, question=question["question"], choices=question["choices"], spoken=spoken
                    )
                    return {"conversation": conversation_id, "from": resume, "answered": None}
                answer = spoken_answer(text, question["choices"]) if fresh else None
                if answer:
                    if len(text.split()) > 3:  # it may ask for something besides; the model is told the words
                        self.agents[conversation_id].toolbox.said_in_answer = text.strip()
                    with turn.changed:
                        resume = len(turn.events)
                    self.answer(conversation_id, question_id, answer)
                    return {"conversation": conversation_id, "from": resume, "answered": answer}
            # The user has moved on: a question left open in another
            # conversation can no longer be answered.
            for other, running in list(self.turns.items()):
                if not running.done and running.questions:
                    running.withdrawn = True
                    if other != conversation_id:
                        self.stop(other)
            if conversation_id:
                self._stop_and_wait(conversation_id)
            back = self._research_back()
            if back:
                text = f"{back}\n\nThe user now says:\n\n{text}"
            return {"conversation": self._start(conversation_id, text, note), "from": 0, "answered": None}

    def announce(self, conversation_id: str, note: str = "") -> dict:
        """If research has come back and nothing is going on in this
        conversation, start a reply in it that tells the user."""
        nothing = {"started": False, "from": 0}
        if not self.starting.acquire(blocking=False):
            return nothing
        try:
            if self._running(conversation_id):
                return nothing
            try:
                self.store.load(conversation_id)
            except (OSError, ValueError):
                raise ApiError(404, "no such conversation") from None
            back = self._research_back()
            if not back:
                return nothing
            self._start(conversation_id, back, note)
            return {"started": True, "from": 0}
        finally:
            self.starting.release()

    def interrupt(self, conversation_id: str, heard: str | None = None) -> None:
        """Stop the reply. heard is as much of it as the user listened to."""
        turn = self._running(conversation_id)
        if turn:
            turn.heard = (heard or "").strip()[:MAX_HEARD]
            self.stop(conversation_id)

    def _run(self, agent: Agent, turn: Turn, text: str) -> None:
        try:
            agent.send(text)
        except Stopped:
            self._keep_interrupted(agent, turn, text)
            turn.emit(type="stopped")
        except ProviderError as e:
            turn.emit(type="error", text=str(e))
        except Exception as e:  # keep the server alive and tell the front end
            turn.emit(type="error", text=f"internal error: {e!r}")
        finally:
            turn.finish()

    def _keep_interrupted(self, agent: Agent, turn: Turn, text: str) -> None:
        """Keep an exchange that was cut short, as far as the user heard it.
        The agent drops a message that got no further than its first reply;
        a listener who interrupts usually means to correct it, and the model
        needs to know what they were correcting."""
        messages = agent.conversation["messages"]
        if turn.withdrawn:
            closing = WITHDRAWN
        else:
            closing = f"{turn.heard} {INTERRUPTED_HERE}" if turn.heard else INTERRUPTED_UNHEARD
        if agent.partial:
            messages[-1]["content"] = closing  # in place of the agent's own note that it was cut off
        else:
            messages += [{"role": "user", "content": text}, {"role": "assistant", "content": closing}]
        agent.conversation["provider"], agent.conversation["model"] = agent.provider.name, agent.model
        self.store.save(agent.conversation)


class Handler(BaseHTTPRequestHandler):
    server_version = "private_ai"
    sys_version = ""

    @property
    def app(self) -> VoiceApp:
        return self.server.app

    def log_message(self, *args):
        pass  # conversation ids are in URLs; keep them out of the log

    def _allowed(self) -> bool:
        if self.headers.get("Host", "").rsplit(":", 1)[0] not in LOCAL_HOSTS:
            return False
        if self.headers.get("Origin"):
            return False  # a web page; the front end is a program and sends none
        scheme, _, token = self.headers.get("Authorization", "").partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(token.strip().encode(), self.server.token.encode())

    def _json(self, data, status: int = 200) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise ApiError(413, "request too large")
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            raise ApiError(400, "body is not JSON") from None
        if not isinstance(data, dict):
            raise ApiError(400, "body is not a JSON object")
        return data

    @staticmethod
    def _id(value) -> str | None:
        if value is None or value == "":
            return None
        if not isinstance(value, str) or not re.fullmatch(r"[\w-]+", value):
            raise ApiError(400, "bad conversation id")
        return value

    def _handle(self, method: str) -> None:
        url = urlsplit(self.path)
        try:
            if not self._allowed():
                raise ApiError(403, "forbidden")
            self._route(method, url.path, parse_qs(url.query))
        except ApiError as e:
            self._json({"error": str(e)}, e.status)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _route(self, method: str, path: str, query: dict) -> None:
        app = self.app
        if method == "GET" and path == "/health":
            provider = app.providers[app.default_provider]
            self._json({"ok": True, "provider": provider.name, "local": provider.is_local, "model": app.model or provider.model})
        elif method == "GET" and path == "/events":
            conversation_id = self._id(query.get("conversation", [""])[0])
            try:
                start = max(0, int(query.get("from", ["0"])[0]))
            except ValueError:
                raise ApiError(400, "bad from") from None
            self._events(app.turns.get(conversation_id or ""), start)
        elif method == "POST" and path == "/turn":
            body = self._body()
            self._json(app.say(self._id(body.get("conversation")), str(body.get("text", "")), str(body.get("note") or "")))
        elif method == "POST" and path == "/announce":
            body = self._body()
            conversation_id = self._id(body.get("conversation"))
            if not conversation_id:
                raise ApiError(400, "no conversation")
            self._json(app.announce(conversation_id, str(body.get("note") or "")))
        elif method == "POST" and path == "/stop":
            body = self._body()
            conversation_id = self._id(body.get("conversation"))
            heard = body.get("heard")
            if conversation_id:
                app.interrupt(conversation_id, heard if isinstance(heard, str) else None)
            self._json({})
        else:
            raise ApiError(404, "not found")

    def _events(self, turn: Turn | None, sent: int) -> None:
        """Stream a turn's events from number `sent`, one JSON object per line, until it is done."""
        if turn is None:
            raise ApiError(404, "nothing is running")
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        turn.attach()
        try:
            while True:
                with turn.changed:
                    if sent >= len(turn.events) and not turn.done:
                        turn.changed.wait(2)
                    batch, finished = turn.events[sent:], turn.done
                data = "".join(json.dumps({**e, "n": sent + i}) + "\n" for i, e in enumerate(batch)) or "\n"
                sent += len(batch)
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


def default_token_file() -> Path:
    return config_path().with_name("voice.token")


def read_token(path: Path) -> str:
    """The secret the front end must send. Made on first use, for the owner only."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32) + "\n")
    if os.name == "posix" and path.stat().st_mode & stat.S_IRWXO:
        raise ValueError(f"{path} is readable by every user on this machine; run: chmod o-rwx {path}")
    token = path.read_text().strip()
    if len(token) < 24:
        raise ValueError(f"{path} does not hold a secret of at least 24 characters")
    return token


def make_server(app: VoiceApp, port: int, token: str) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.app = app
    server.token = token
    return server


def run_voice(providers: dict[str, Provider], provider_name: str, model: str | None, port: int, token_file: Path | None) -> int:
    token_file = token_file or default_token_file()
    try:
        provider = ready(providers[provider_name])
        model = pick_model(provider, model)
        token = read_token(token_file)
    except KeyError:
        print(f"error: unknown provider '{provider_name}'; known: {', '.join(providers)}")
        return 2
    except (ProviderError, ValueError, OSError) as e:
        print(f"error: {e}")
        return 2
    app = VoiceApp(provider, model, Store())
    try:
        server = make_server(app, port, token)
    except OSError as e:
        print(f"error: cannot listen on port {port} ({e.strerror}); try --port with another number")
        return 2
    keeper = Keeper(app.store, provider, model, busy=lambda cid: app._running(cid) is not None)
    keeper.start()
    where = "local" if provider.is_local else "cloud"
    print(f"private_ai voice agent on http://127.0.0.1:{server.server_port}, for this machine only.")
    print(f"{provider.name} ({where}) · {model}")
    print(f"The front end's secret is in {token_file}. Press Ctrl-C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        keeper.stop()
        replies, jobs = app.shutdown()
        if replies or jobs:
            print(f"{replies} unfinished replies and {jobs} research jobs were stopped.")
        server.server_close()
    return 0
