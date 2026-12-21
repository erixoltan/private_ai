"""Reading the user's Gmail and Google Calendar, and nothing else.

What this module is responsible for:

* It asks Google for two permissions, both read-only: gmail.readonly and
  calendar.readonly. Google enforces them, so nothing here, and nothing a
  model can be talked into, is able to send, delete or change anything.
* The user signs in with Google in their own browser. This program never sees
  the password: it is handed a code on a port of this machine, and exchanges
  it for a token. The token is kept beside the config file, readable only by
  the user, in the folder the assistant's file tools can never touch.
* It talks only to Google's own addresses, over HTTPS, and follows no
  redirects, so the token cannot be carried to another host.
* What it returns is text other people wrote. tools.py marks it as untrusted,
  and withholds sign-in links and one-time codes found in it (see `withhold`).

Setting up (once): in the Google Cloud console create an OAuth client of type
"Desktop app" in a project with the Gmail and Calendar APIs turned on, and
either save the file it offers for download as

    ~/.config/private_ai/google_client.json

or put the two values in the config file:

    [google]
    client_id = "....apps.googleusercontent.com"
    client_secret = "..."

Then run `private-ai google` and agree in the browser.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import os
import re
import secrets
import threading
import time
import tomllib
import urllib.error
import urllib.request
import webbrowser
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlencode, urlsplit

from private_ai import __version__
from private_ai.client import ProviderError
from private_ai.fetch import extract
from private_ai.providers import config_path

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
REVOKE_URL = "https://oauth2.googleapis.com/revoke"
GMAIL_URL = "https://gmail.googleapis.com/gmail/v1/users/me"
CALENDAR_URL = "https://www.googleapis.com/calendar/v3"
SCOPES = (
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/calendar.readonly",
)
SIGN_IN_SECONDS = 300  # how long the browser is waited for
MAX_FOUND = 25  # messages one search may return
MAX_CALENDARS = 12
MAX_EVENTS = 100  # from each calendar
MAX_BODY_BYTES = 2_000_000  # of one message part that is decoded

_ID = re.compile(r"[0-9A-Za-z_-]{1,64}")
_lock = threading.Lock()


class GoogleError(ProviderError):
    """Something about Google failed. The message is safe to show the user."""


# ---- what is on this machine ----


def client_path() -> Path:
    return config_path().parent / "google_client.json"


def token_path() -> Path:
    # Written again each time the sign-in is renewed, so a service that may not
    # write to its config folder names another place for it.
    named = os.environ.get("PRIVATE_AI_GOOGLE_TOKEN")
    return Path(named) if named else config_path().parent / "google_token.json"


def client() -> tuple[str, str]:
    """The OAuth client's id and secret, from the config file or the file Google offers for download."""
    path = config_path()
    try:
        with path.open("rb") as f:
            entry = tomllib.load(f).get("google", {})
    except OSError:
        entry = {}
    except ValueError as e:
        raise GoogleError(f"{path} could not be read: {e}") from None
    if entry.get("client_id"):
        return str(entry["client_id"]), str(entry.get("client_secret", ""))
    try:
        data = json.loads(client_path().read_text(encoding="utf-8"))
        entry = data.get("installed") or data.get("web") or data
        return str(entry["client_id"]), str(entry.get("client_secret", ""))
    except OSError:
        raise GoogleError(
            f"no Google client is set up: save the OAuth client file from the Google Cloud console as {client_path()}, "
            f"or put client_id and client_secret under [google] in {path}"
        ) from None
    except (ValueError, KeyError, TypeError, AttributeError):
        raise GoogleError(f"{client_path()} is not an OAuth client file from the Google Cloud console") from None


def _load() -> dict | None:
    try:
        token = json.loads(token_path().read_text(encoding="utf-8"))
        return token if isinstance(token, dict) and token.get("refresh_token") else None
    except (OSError, ValueError):
        return None


def _save(token: dict) -> None:
    path = token_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(token, f)
    os.replace(tmp, path)


def account() -> str | None:
    """The address of the account that is connected, or None."""
    token = _load()
    return (token.get("email") or "Google account") if token else None


# ---- talking to Google ----


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise GoogleError(f"refused redirect ({code}) to {newurl}")


_opener = urllib.request.build_opener(_NoRedirect)


def _send(url: str, form: dict | None = None, bearer: str | None = None, timeout: float = 30) -> dict:
    host = urlsplit(url).hostname or ""
    if not (url.startswith("https://") or host in ("127.0.0.1", "localhost")):
        raise GoogleError("refusing to talk to Google over unencrypted HTTP")
    headers = {"Accept": "application/json", "User-Agent": f"private_ai/{__version__}"}
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"
    data = urlencode(form).encode() if form is not None else None
    if data is not None:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    where = url.split("?")[0]
    try:
        with _opener.open(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as resp:
            body = resp.read()
            return json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as e:
        detail = e.read(4000).decode(errors="replace")
        e.close()
        try:
            problem = json.loads(detail)
            error = problem.get("error")
            said = (error.get("message") if isinstance(error, dict) else problem.get("error_description") or error) or detail
            code = error.get("status", "") if isinstance(error, dict) else str(error or "")
        except (ValueError, AttributeError):
            said, code = detail.strip()[:300], ""
        failure = GoogleError(f"Google answered {e.code} for {where}: {said or e.reason}")
        failure.status, failure.code = e.code, code
        raise failure from None
    except urllib.error.URLError as e:
        raise GoogleError(f"cannot reach {where}: {e.reason}") from None
    except TimeoutError:
        raise GoogleError(f"timed out after {timeout:g}s: {where}") from None
    except (ValueError, ConnectionError, OSError) as e:
        raise GoogleError(f"talking to {where} failed: {e}") from None


def _access() -> str:
    """A token Google accepts right now, renewed if the last one has run out."""
    with _lock:
        token = _load()
        if not token:
            raise GoogleError("no Google account is connected. The user connects one by running: private-ai google")
        if token.get("access_token") and token.get("expires", 0) > time.time() + 60:
            return token["access_token"]
        client_id, client_secret = client()
        try:
            fresh = _send(
                TOKEN_URL,
                {
                    "grant_type": "refresh_token", "refresh_token": token["refresh_token"],
                    "client_id": client_id, "client_secret": client_secret,
                },
            )
        except GoogleError as e:
            if getattr(e, "code", "") == "invalid_grant":
                raise GoogleError(
                    "the sign-in to Google has lapsed or was withdrawn. The user signs in again by running: private-ai google"
                ) from None
            raise
        token |= {"access_token": fresh["access_token"], "expires": time.time() + int(fresh.get("expires_in", 3600))}
        _save(token)
        return token["access_token"]


def _get(base: str, path: str, params: dict | list | None = None) -> dict:
    url = base + path + ("?" + urlencode(params, doseq=True) if params else "")
    try:
        return _send(url, bearer=_access())
    except GoogleError as e:
        if getattr(e, "status", 0) == 403 and "not been used" in str(e):
            raise GoogleError(f"{e}. Turn that API on for the project in the Google Cloud console.") from None
        raise


# ---- signing in ----


class _Landing(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        query = parse_qs(urlsplit(self.path).query)
        if "code" not in query and "error" not in query:
            self.send_error(404)
            return
        ok = query.get("state") == [self.server.state] and "code" in query
        if ok:
            self.server.code = query["code"][0]
        else:
            self.server.problem = query.get("error", ["the answer did not belong to this sign-in"])[0]
        words = "Connected. You can close this tab and go back to private_ai." if ok else "Not connected. Go back to private_ai to see why."
        body = f"<!doctype html><meta charset=utf-8><title>private_ai</title><p style='font:1.2em sans-serif'>{words}".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _pasted(address: str, state: str) -> str:
    """The code in the address the browser ended up at, pasted by the user."""
    query = parse_qs(urlsplit(address.strip()).query)
    if query.get("error"):
        raise GoogleError(f"Google did not grant access: {query['error'][0]}")
    if query.get("state") != [state] or not query.get("code"):
        raise GoogleError("that is not the address this sign-in ends at; copy all of it from the browser's address bar, and try again")
    return query["code"][0]


def connect(
    show=print, open_browser=webbrowser.open, wait: float = SIGN_IN_SECONDS, on_url=None, cancelled=None, paste=None
) -> str:
    """Sign in with Google in the user's browser and keep the token. Returns the account's address.

    on_url is given the address of Google's page as soon as it is known, and
    cancelled is asked now and then whether to give up: for the web page,
    which starts this in the background. paste is for a machine without a
    browser: it is called to ask for the address that the browser on another
    machine could not open at the end."""
    client_id, client_secret = client()
    server = HTTPServer(("127.0.0.1", 0), _Landing)
    server.state, server.code, server.problem = secrets.token_urlsafe(24), None, None
    verifier = secrets.token_urlsafe(64)
    redirect = f"http://127.0.0.1:{server.server_address[1]}"
    url = AUTH_URL + "?" + urlencode({
        "client_id": client_id,
        "redirect_uri": redirect,
        "response_type": "code",
        "scope": " ".join(SCOPES),
        "state": server.state,
        "code_challenge": base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode(),
        "code_challenge_method": "S256",
        "access_type": "offline",  # so that a token to renew with is given
        "prompt": "consent",
    })
    if paste:
        show(
            f"Open this address in a browser on any computer, and agree:\n\n{url}\n\n"
            f"At the end the browser fails to open a page at {redirect}. That is expected: "
            "copy the whole address from its address bar."
        )
    else:
        show(f"Opening your browser to sign in with Google. If nothing opens, go to:\n  {url}")
    try:
        if paste:
            server.code = _pasted(paste("Paste it here: "), server.state)
        if on_url:
            on_url(url)
        if not paste:
            open_browser(url)
        end = time.time() + wait
        while server.code is None and server.problem is None:
            server.timeout = max(min(end - time.time(), 0.5), 0.01)
            if time.time() >= end:
                raise GoogleError("nobody signed in within the time allowed")
            if cancelled and cancelled():
                raise GoogleError("the sign-in was cancelled")
            server.handle_request()
    finally:
        server.server_close()
    if server.problem:
        raise GoogleError(f"Google did not grant access: {server.problem}")
    token = _send(
        TOKEN_URL,
        {
            "grant_type": "authorization_code", "code": server.code, "redirect_uri": redirect,
            "client_id": client_id, "client_secret": client_secret, "code_verifier": verifier,
        },
    )
    if not token.get("refresh_token"):
        raise GoogleError("Google gave no lasting token; remove this app's access in your Google account and try again")
    granted = set(str(token.get("scope", "")).split())
    missing = [s.rsplit("/", 1)[1] for s in SCOPES if granted and s not in granted]
    with _lock:
        _save({
            "refresh_token": token["refresh_token"],
            "access_token": token.get("access_token"),
            "expires": time.time() + int(token.get("expires_in", 0)),
            "scopes": sorted(granted),
            "email": "",
        })
    email = ""
    if "gmail.readonly" not in missing:
        email = str(_get(GMAIL_URL, "/profile").get("emailAddress", ""))
        with _lock:
            _save((_load() or {}) | {"email": email})
    if missing:
        show(f"Note: you did not tick {' or '.join(missing)}, so that part will not work. Run this again to change it.")
    return email or "Google account"


def disconnect() -> bool:
    """Forget the token, and ask Google to cancel it. False if there was none."""
    with _lock:
        token = _load()
        if not token:
            return False
        try:
            _send(REVOKE_URL, {"token": token["refresh_token"]}, timeout=10)
        except GoogleError:
            pass  # forgotten here either way; the user can also remove the access in their Google account
        token_path().unlink(missing_ok=True)
        return True


# ---- what is withheld ----

_LINK = re.compile(r"https?://[^\s<>\"')\]]+")
_SIGN_IN = re.compile(
    r"(?i)reset|verif|confirm|token|passw|magic|log-?in|sign-?in|auth|activat|invit|unsubscri|recover|unlock|otp|one-?time"
)
_CODE = re.compile(
    r"(?i)(\b(?:code|passcode|pin|otp|one-time password|password)\b[^\n\d]{0,60}?)(\b\d[\d -]{2,9}\d\b|\b[A-Z0-9]{6,10}\b(?=\s|$|\.))"
)


def withhold(text: str) -> str:
    """Mail as the model may see it: without links that sign someone in or
    reset a password, and without one-time codes. Pattern matching, like
    redact.py: it finds the usual shapes and misses unusual ones."""

    def link(match: re.Match) -> str:
        url = match.group(0)
        parts = urlsplit(url)
        if _SIGN_IN.search(parts.path + "?" + parts.query):
            return f"{parts.scheme}://{parts.netloc}/[REDACTED:sign-in-link]"
        return url

    def code(match: re.Match) -> str:
        return match.group(1) + "[REDACTED:one-time-code]" if any(c.isdigit() for c in match.group(2)) else match.group(0)

    return _CODE.sub(code, _LINK.sub(link, text))


# ---- mail ----


def _checked(message_id: str) -> str:
    message_id = message_id.strip().lstrip("#")
    if not _ID.fullmatch(message_id):
        raise GoogleError("that is not the id of a message; use one from mail_search")
    return message_id


def _headers(payload: dict) -> dict[str, str]:
    return {h.get("name", "").lower(): h.get("value", "") for h in payload.get("headers", [])}


def _when(headers: dict, internal: str | None) -> str:
    try:
        moment = datetime.fromtimestamp(int(internal) / 1000) if internal else parsedate_to_datetime(headers["date"]).astimezone()
        return moment.strftime("%Y-%m-%d %H:%M")
    except (KeyError, ValueError, TypeError, OverflowError, OSError):
        return headers.get("date", "")


def _summary(message: dict) -> dict:
    headers = _headers(message.get("payload", {}))
    labels = message.get("labelIds", [])
    return {
        "id": message.get("id", ""),
        "thread": message.get("threadId", ""),
        "from": headers.get("from", ""),
        "to": headers.get("to", ""),
        "cc": headers.get("cc", ""),
        "subject": headers.get("subject", "") or "(no subject)",
        "date": _when(headers, message.get("internalDate")),
        "unread": "UNREAD" in labels,
        "sent": "SENT" in labels,
        "snippet": extract(message.get("snippet", "").encode(), "text/html")[1].strip() or message.get("snippet", ""),
    }


def search_mail(query: str, limit: int = 10) -> list[dict]:
    """Messages matching a Gmail search, newest first, without their text."""
    found = _get(GMAIL_URL, "/messages", {"q": query, "maxResults": max(1, min(limit, MAX_FOUND))}).get("messages", [])
    fields = [("format", "metadata")] + [("metadataHeaders", name) for name in ("From", "To", "Cc", "Subject", "Date")]
    return [_summary(_get(GMAIL_URL, f"/messages/{_checked(m['id'])}", fields)) for m in found]


def _decode(part: dict) -> str:
    data = part.get("body", {}).get("data", "")
    if not data or len(data) > MAX_BODY_BYTES * 4 // 3:
        return ""
    try:
        raw = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))
    except ValueError:
        return ""
    kind = next((h["value"] for h in part.get("headers", []) if h.get("name", "").lower() == "content-type"), "")
    if part.get("mimeType") == "text/html":
        return extract(raw, kind or "text/html; charset=utf-8")[1]
    charset = re.search(r"charset=\"?([\w.-]+)", kind)
    try:
        return raw.decode(charset[1] if charset else "utf-8", errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def _walk(part: dict, found: dict) -> None:
    kind = part.get("mimeType", "")
    if part.get("filename"):
        found["attachments"].append((part["filename"], kind, int(part.get("body", {}).get("size", 0))))
    elif kind in ("text/plain", "text/html"):
        found[kind].append(part)
    for inner in part.get("parts", []):
        _walk(inner, found)


def read_mail(message_id: str) -> dict:
    """One message in full: who, when, its text, and the names of what is attached."""
    message = _get(GMAIL_URL, f"/messages/{_checked(message_id)}", {"format": "full"})
    found: dict = {"text/plain": [], "text/html": [], "attachments": []}
    _walk(message.get("payload", {}), found)
    text = "\n\n".join(filter(None, (_decode(p).strip() for p in found["text/plain"])))
    if not text:
        text = "\n\n".join(filter(None, (_decode(p).strip() for p in found["text/html"])))
    return _summary(message) | {"text": text, "attachments": found["attachments"]}


# ---- the calendar ----


def _moment(value: dict) -> tuple[str, bool]:
    """(YYYY-MM-DD or YYYY-MM-DD HH:MM in this machine's time, whether it has a time)"""
    if value.get("dateTime"):
        try:
            return datetime.fromisoformat(value["dateTime"]).astimezone().strftime("%Y-%m-%d %H:%M"), True
        except ValueError:
            return value["dateTime"], True
    return value.get("date", ""), False


def events(start: date, end: date, text: str = "") -> tuple[list[dict], list[str]]:
    """What is on the user's calendars from start to end, both days included,
    in order: the calendars ticked in Google Calendar, repeats written out.
    Also returns what could not be read."""
    listed = _get(CALENDAR_URL, "/users/me/calendarList", {"maxResults": 250}).get("items", [])
    chosen = [c for c in listed if c.get("selected") or c.get("primary")][:MAX_CALENDARS]
    params = {
        "timeMin": datetime.combine(start, datetime.min.time()).astimezone().isoformat(),
        "timeMax": datetime.combine(end + timedelta(days=1), datetime.min.time()).astimezone().isoformat(),
        "singleEvents": "true",
        "orderBy": "startTime",
        "maxResults": MAX_EVENTS,
    }
    if text.strip():
        params["q"] = text.strip()
    found, problems = [], []
    for entry in chosen:
        name = entry.get("summaryOverride") or entry.get("summary") or entry.get("id", "")
        try:
            data = _get(CALENDAR_URL, f"/calendars/{quote(entry['id'], safe='')}/events", params)
        except GoogleError as e:
            problems.append(f"{name}: {e}")
            continue
        if data.get("nextPageToken"):
            problems.append(f"{name}: more than {MAX_EVENTS} events; only the first are shown, so narrow the dates")
        for item in data.get("items", []):
            if item.get("status") == "cancelled":
                continue
            begins, timed = _moment(item.get("start", {}))
            ends, _ = _moment(item.get("end", {}))
            if not timed and ends:
                # Google gives the day after the last day of something that lasts whole days.
                try:
                    ends = (date.fromisoformat(ends) - timedelta(days=1)).isoformat()
                except ValueError:
                    pass
            mine = next((a.get("responseStatus", "") for a in item.get("attendees", []) if a.get("self")), "")
            found.append({
                "title": item.get("summary", "") or "(no title)",
                "start": begins,
                "end": ends,
                "timed": timed,
                "calendar": "" if entry.get("primary") else name,
                "where": item.get("location", ""),
                "notes": extract(item.get("description", "").encode(), "text/html; charset=utf-8")[1].strip()
                if item.get("description") else "",
                "people": [a.get("displayName") or a.get("email", "") for a in item.get("attendees", []) if not a.get("self")],
                "answer": mine,
            })
    found.sort(key=lambda e: (e["start"][:10], e["timed"], e["start"]))
    return found, problems
