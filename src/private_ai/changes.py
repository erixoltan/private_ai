"""What the assistant changed in the user's files, kept so that it can be
shown and put back.

Every file written with write_file or edit_file is recorded with the text it
replaced, in changes/<conversation id>.json in the data folder. From that:

* the changes of a conversation can be shown: each file as it was before the
  conversation first touched it, against what is there now;
* the changes of the last message that made any can be undone, one message
  at a time, going further back each time.

Limits, which the interfaces say too:

* Only those two tools are recorded. What a command changed is not: git is
  the way back from that.
* Undo puts file contents back and nothing else. A file that has changed
  again since the assistant wrote it, by a command or in an editor, is left
  alone.
* A file too large to compare, or a binary one, is recorded without its
  original, so it is listed but cannot be put back.

The model is never sent any of this. The record is the user's own files'
earlier contents, so it stays in the data folder, readable only by them, and
goes when the conversation is deleted.
"""

from __future__ import annotations

import difflib
import hashlib
from pathlib import Path

from private_ai.store import Store

MAX_KEPT_CHARS = 500_000  # an original larger than this is not kept
MAX_ENTRIES = 300  # per conversation; the oldest are dropped first
MAX_DIFF_LINES = 400  # of one file, as shown


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def read(path: Path) -> tuple[bool, str | None]:
    """Whether the file is there, and its text if that can be kept."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return False, None
    except OSError:
        return True, None
    if b"\0" in data[:4096] or len(data) > MAX_KEPT_CHARS * 4:
        return True, None
    text = data.decode("utf-8", errors="replace")
    return True, text if len(text) <= MAX_KEPT_CHARS else None


def record(store: Store, conversation_id: str, turn: float, path: Path, before: tuple[bool, str | None], after: str) -> None:
    """Note one write. before is what read() said just ahead of it."""
    entries = store.load_changes(conversation_id)
    entries.append({"turn": turn, "path": str(path), "existed": before[0], "before": before[1], "after": _hash(after)})
    store.save_changes(conversation_id, entries[-MAX_ENTRIES:])


def _diff(old: str, new: str, name: str) -> str:
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), name, name, lineterm="", n=2))[2:]
    if old.endswith("\n") != new.endswith("\n"):
        lines.append("(the final line ending also changes)")
    if len(lines) > MAX_DIFF_LINES:
        lines = [*lines[:MAX_DIFF_LINES], f"[NOT SHOWN: {len(lines) - MAX_DIFF_LINES} more lines]"]
    return "\n".join(lines)


def _compare(path: str, existed: bool, before: str | None, to_now: bool = True) -> dict | None:
    """One file then and now, as {path, state, diff}; None if they are the same.
    With to_now false the comparison runs the other way, as an undo would change it."""
    there, now = read(Path(path))
    if existed and before is None:
        return {"path": path, "state": "changed; the original was too large or not text, and was not kept", "diff": ""}
    if there and now is None:
        return {"path": path, "state": "changed, and too large or not text to compare now", "diff": ""}
    if (existed, before) == (there, now):
        return None
    state = "created" if not existed else "deleted since" if not there else "changed"
    old, new = (before or "", now or "") if to_now else (now or "", before or "")
    return {"path": path, "state": state, "diff": _diff(old, new, path)}


def files(entries: list[dict], only: str | None = None) -> list[dict]:
    """Each file the conversation changed, as it was before the first change against now."""
    first: dict[str, dict] = {}
    for entry in entries:
        first.setdefault(entry["path"], entry)
    found = []
    for path, entry in first.items():
        if only is None or path == only:
            shown = _compare(path, entry["existed"], entry["before"])
            if shown:
                found.append(shown)
    return found


def plan(entries: list[dict]) -> dict:
    """What undo would do now: {turn, restore: [{path, state, diff}], skipped: [{path, why}]}.
    turn is None when there is nothing recorded to undo."""
    if not entries:
        return {"turn": None, "restore": [], "skipped": []}
    turn = max(entry["turn"] for entry in entries)
    first: dict[str, dict] = {}
    last: dict[str, dict] = {}
    for entry in entries:
        if entry["turn"] == turn:
            first.setdefault(entry["path"], entry)
            last[entry["path"]] = entry
    restore, skipped = [], []
    for path, entry in first.items():
        there, now = read(Path(path))
        if entry["existed"] and entry["before"] is None:
            skipped.append({"path": path, "why": "its original was too large or not text, and was not kept"})
        elif not there or now is None or _hash(now) != last[path]["after"]:
            skipped.append({"path": path, "why": "it has changed again since the assistant wrote it"})
        else:
            shown = _compare(path, entry["existed"], entry["before"], to_now=False)
            restore.append({
                "path": path,
                "state": "remove: the assistant created it" if not entry["existed"] else "put back",
                "diff": shown["diff"] if shown and entry["existed"] else "",
            })
    return {"turn": turn, "restore": restore, "skipped": skipped}


def undo(store: Store, conversation_id: str) -> dict:
    """Put back what the last message that changed files changed. Returns the
    plan that was carried out; its restore list may be empty. Either way that
    message's changes are no longer the next thing to undo."""
    entries = store.load_changes(conversation_id)
    done = plan(entries)
    if done["turn"] is None:
        return done
    first: dict[str, dict] = {}
    for entry in entries:
        if entry["turn"] == done["turn"]:
            first.setdefault(entry["path"], entry)
    restored = []
    for item in done["restore"]:
        entry, path = first[item["path"]], Path(item["path"])
        try:
            if entry["existed"]:
                path.write_text(entry["before"], encoding="utf-8")
            else:
                path.unlink(missing_ok=True)
            restored.append(item)
        except OSError as e:
            done["skipped"].append({"path": item["path"], "why": f"it could not be written ({e.strerror or e})"})
    done["restore"] = restored
    store.save_changes(conversation_id, [entry for entry in entries if entry["turn"] != done["turn"]])
    return done


def note_undone(store: Store, conversation: dict, done: dict) -> None:
    """Have the model told, with the next message, which files went back."""
    paths = [item["path"] for item in done["restore"]]
    if paths:
        conversation["undone"] = list(dict.fromkeys([*conversation.get("undone", []), *paths]))
        store.save(conversation)
