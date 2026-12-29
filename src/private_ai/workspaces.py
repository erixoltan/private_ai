"""Projects: a folder that several conversations share.

To the user this is a project. In the code it is a workspace, because a coding
task already has a "project", which is something else: the folder it works in.

A project is a folder with a file in it, private_ai_project.json:

    {
      "name": "Finances",
      "about": "Our household accounts. The tax year starts in April.",
      "include": [
        {"path": "/home/me/Documents/Taxes", "note": "old tax returns"},
        "/home/me/Desktop/mortgage.pdf"
      ],
      "local_only": false,
      "accountant": "Ann, ann@example.com"
    }

Every conversation in the project is told what it says, anew with each
message, and it may be edited by hand, on the page, or by the assistant when
the user approves the change. Every key is optional. Keys not known here, like
"accountant", are passed on to the model as they are and never dropped.

The file says what belongs to the project. It cannot give permission by
itself, because it lies where the assistant can propose changes to it, and
because a folder may come from someone else. So what the user decided is kept
apart, in projects.json in the assistant's own data folder:

* Which folders are projects.
* Which of the places under "include" may be read without a question. One
  added on the page is approved by that. One that got into the file any other
  way is shown on the page until the user allows it; until then, reading it
  asks, like reading any other file.
* Whether the project is for local models only. The file can turn that on, but
  only the page can turn it off.

A project for local models only is kept from cloud providers by the program:
its conversations are not sent to one, a conversation elsewhere that uses one
cannot open its files or find what was said in it. See tools.py and agent.py.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
from pathlib import Path

from private_ai.providers import config_path

FILE = "private_ai_project.json"
MAX_ABOUT = 8_000
MAX_LISTED = 60  # of the folder's files, named to the model and on the page
_KNOWN = ("name", "about", "include", "local_only")


class WorkspaceError(ValueError):
    """Something about a project that the user has to know."""


def home() -> Path:
    """Where the folders of new projects are made. Not Documents: on a Mac that
    may be copied to iCloud, and is closed to programs run in the background."""
    return Path(os.environ.get("PRIVATE_AI_PROJECTS") or Path.home() / "Private AI")


def _write(path: Path, data) -> None:
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def covers(place: Path, path: Path) -> bool:
    return place == path or place in path.parents


class Workspaces:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.path = root / "projects.json"
        self.lock = threading.RLock()

    # ---- what the user decided ----

    def _entries(self) -> list[dict]:
        try:
            entries = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(entries, list) or not all(isinstance(e["id"], str) and isinstance(e["folder"], str) for e in entries):
                raise ValueError
            return entries
        except FileNotFoundError:
            return []
        except (OSError, ValueError, KeyError, TypeError):
            # Not taken for "no projects": some may be for local models only.
            raise WorkspaceError(f"the list of projects, {self.path}, cannot be read. Repair it, or restore it from a backup.") from None

    def _entry(self, entries: list[dict], workspace_id: str) -> dict:
        entry = next((e for e in entries if e["id"] == workspace_id), None)
        if entry is None:
            raise WorkspaceError("no such project")
        return entry

    # ---- what the project's own file says ----

    @staticmethod
    def _read_file(folder: Path) -> tuple[dict, str]:
        """The file's contents, and what is wrong with it if it cannot be used."""
        file = folder / FILE
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}, "" if folder.is_dir() else f"the project's folder, {folder}, is not there"
        except (OSError, ValueError) as e:
            return {}, f"{file} cannot be used: {e}"
        return (data, "") if isinstance(data, dict) else ({}, f"{file} cannot be used: it is not a JSON object")

    def _resolved(self, folder: Path, path: str) -> Path | None:
        try:
            given = Path(path).expanduser()
            return (given if given.is_absolute() else folder / given).resolve()
        except (OSError, RuntimeError, ValueError):
            return None

    def _view(self, entry: dict) -> dict:
        folder = Path(entry["folder"])
        data, problem = self._read_file(folder)
        include, approved = [], set(entry.get("approved") or [])
        listed = data.get("include")
        for item in listed if isinstance(listed, list) else []:
            path = item.get("path") if isinstance(item, dict) else item
            place = self._resolved(folder, path) if isinstance(path, str) and path.strip() else None
            if place is None or any(i["path"] == str(place) for i in include):
                continue
            note = item.get("note") if isinstance(item, dict) else ""
            include.append({
                "path": str(place),
                "note": " ".join(str(note or "").split())[:300],
                # Something already inside the project needs no permission of its own.
                "approved": covers(folder, place) or str(place) in approved,
                "exists": place.exists(),
            })
        name = data.get("name")
        return {
            "id": entry["id"],
            "name": " ".join(name.split())[:100] if isinstance(name, str) and name.strip() else entry.get("name") or folder.name,
            "folder": str(folder),
            "file": str(folder / FILE),
            "about": data["about"][:MAX_ABOUT] if isinstance(data.get("about"), str) else "",
            "include": include,
            "details": {k: v for k, v in data.items() if k not in _KNOWN},
            "local_only": bool(entry.get("local_only")) or data.get("local_only") is True,
            "problem": problem,
        }

    def list(self) -> list[dict]:
        return sorted((self._view(e) for e in self._entries()), key=lambda w: w["name"].lower())

    def get(self, workspace_id: str | None) -> dict | None:
        """A project as it is now, or None if there is none of that id."""
        if not workspace_id:
            return None
        return next((self._view(e) for e in self._entries() if e["id"] == workspace_id), None)

    def local_only_ids(self) -> set[str]:
        return {w["id"] for w in self.list() if w["local_only"]}

    def local_only_places(self) -> list[Path]:
        """What no cloud provider may be shown."""
        places = [
            Path(place)
            for w in self.list() if w["local_only"]
            for place in (w["folder"], *(i["path"] for i in w["include"] if i["approved"]))
        ]
        # What was said there, attached, changed or noted is on record in these.
        return places + [self.root / kept for kept in ("conversations", "attachments", "changes", "memory")] if places else []

    @staticmethod
    def readable(workspace: dict) -> list[Path]:
        """The places outside the project's folder that its conversations may read."""
        return [Path(i["path"]) for i in workspace["include"] if i["approved"]]

    @staticmethod
    def files(workspace: dict) -> list[str]:
        """What is directly in the folder, by name, folders with a slash after them."""
        try:
            found = sorted(Path(workspace["folder"]).iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return []
        return [" ".join(p.name.split()) + ("/" if p.is_dir() else "") for p in found if p.name != FILE and not p.name.startswith(".")]

    # ---- changes, all of them made by the user on the page ----

    def _usable(self, place: Path) -> Path:
        """Refuse a place so wide, or so private, that nobody means to share all of it."""
        config, person = config_path().resolve().parent, Path.home().resolve()
        if covers(place, person):
            raise WorkspaceError(f"{place} is too much to share with a project; choose a folder inside it.")
        for private in (config, self.root):
            if covers(place, private) or covers(private, place):
                raise WorkspaceError(f"{place} holds private_ai's own keys or records and cannot be part of a project.")
        return place

    def create(self, name: str, folder: str = "", local_only: bool = False) -> dict:
        """folder: one that exists, to make a project of; else a new one is made, named after the project."""
        name = " ".join(name.split())[:100]
        if folder.strip():
            place = Path(folder.strip()).expanduser()
            if not place.is_absolute():
                raise WorkspaceError("give the whole path, starting with / or ~")
            place = self._usable(place.resolve())
            if not place.is_dir():
                raise WorkspaceError(f"{place} is not a folder.")
        else:
            plain = re.sub(r'[/\\:*?"<>|\0]+', "-", name).strip(" .-")
            if not plain:
                raise WorkspaceError("a project needs a name")
            place = home().expanduser().resolve() / plain
        with self.lock:
            entries = self._entries()
            if any(Path(e["folder"]) == place for e in entries):
                raise WorkspaceError(f"{place} is already a project.")
            if not folder.strip():
                if place.exists() and (not place.is_dir() or any(place.iterdir())):
                    raise WorkspaceError(f"{place} already exists. To make a project of it, give it as the existing folder.")
                self._usable(place)
                place.mkdir(parents=True, exist_ok=True, mode=0o700)
            data, problem = self._read_file(place)
            if problem:
                raise WorkspaceError(problem)
            if name or not data:  # a folder that was a project before keeps what its file says
                _write(place / FILE, {"about": "", "include": [], **data, "name": name or place.name, "local_only": local_only or data.get("local_only") is True})
            entry = {"id": secrets.token_hex(6), "folder": str(place), "name": name or place.name, "created": time.time(), "local_only": local_only, "approved": []}
            _write(self.path, [*entries, entry])
            return self._view(entry)

    def _change(self, workspace_id: str, change) -> dict:
        """change(entry, data) alters what the user decided, what the file says, or both."""
        with self.lock:
            entries = self._entries()
            entry = self._entry(entries, workspace_id)
            folder = Path(entry["folder"])
            data, problem = self._read_file(folder)
            there = folder.is_dir()  # if not, what the user decided can still be changed
            if problem and there:
                raise WorkspaceError(f"{problem}. Put that right first.")
            before = json.dumps(data)
            change(entry, data)
            if there and json.dumps(data) != before:
                _write(folder / FILE, data)
            _write(self.path, entries)
            return self._view(entry)

    def update(self, workspace_id: str, name: str | None = None, about: str | None = None, local_only: bool | None = None) -> dict:
        def change(entry: dict, data: dict) -> None:
            if name is not None:
                if not name.strip():
                    raise WorkspaceError("a project needs a name")
                data["name"] = entry["name"] = " ".join(name.split())[:100]
            if about is not None:
                if len(about) > MAX_ABOUT:
                    raise WorkspaceError(f"the description can be {MAX_ABOUT} characters at most; put more in a file in the project.")
                data["about"] = about.strip()
            if local_only is not None:
                data["local_only"] = entry["local_only"] = local_only

        return self._change(workspace_id, change)

    def include(self, workspace_id: str, path: str, note: str = "") -> dict:
        """Add a file or folder to the project, or allow one its file already lists."""
        def change(entry: dict, data: dict) -> None:
            folder = Path(entry["folder"])
            place = self._resolved(folder, path.strip()) if path.strip() else None
            if place is None or not place.exists():
                raise WorkspaceError(f"there is no file or folder {path.strip()}")
            self._usable(place)
            listed = data.get("include") if isinstance(data.get("include"), list) else []
            if not any(i["path"] == str(place) for i in self._view(entry)["include"]):
                listed = [*listed, {"path": str(place), "note": " ".join(note.split())}]
            data["include"] = listed
            entry["approved"] = list(dict.fromkeys([*(entry.get("approved") or []), str(place)]))

        return self._change(workspace_id, change)

    def exclude(self, workspace_id: str, path: str) -> dict:
        """Take a place out of the project. The place itself is not touched."""
        def change(entry: dict, data: dict) -> None:
            def same(item) -> bool:
                given = item.get("path") if isinstance(item, dict) else item
                return isinstance(given, str) and str(self._resolved(Path(entry["folder"]), given)) == path

            data["include"] = [i for i in data.get("include") or [] if not same(i)]
            entry["approved"] = [p for p in entry.get("approved") or [] if p != path]

        return self._change(workspace_id, change)

    def remove(self, workspace_id: str) -> None:
        """Forget that the folder is a project. The folder and all in it stay."""
        with self.lock:
            entries = self._entries()
            entry = self._entry(entries, workspace_id)
            if self._view(entry)["local_only"]:
                raise WorkspaceError(
                    "this project is for local models only, and its conversations would lose that. Turn that off first, if you mean to."
                )
            _write(self.path, [e for e in entries if e is not entry])

    def save_upload(self, workspace_id: str, name: str, data: bytes) -> str:
        """Put a file the user chose into the project's folder, never over another. Returns the name it got."""
        folder = Path(self._entry(self._entries(), workspace_id)["folder"])
        if not folder.is_dir():
            raise WorkspaceError(f"the project's folder, {folder}, is not there")
        name = " ".join(re.split(r"[/\\]", name)[-1].replace("\0", "").split()).lstrip(".")[-150:] or "file"
        if name.lower() == FILE:
            raise WorkspaceError(f"{FILE} describes the project itself; change it on this page or in the folder.")
        stem, ending = Path(name).stem, Path(name).suffix
        for number in range(1, 1000):
            called = name if number == 1 else f"{stem} ({number}){ending}"
            try:
                with open(folder / called, "xb") as f:
                    f.write(data)
                return called
            except FileExistsError:
                continue
        raise WorkspaceError(f"there are too many files called {name}")
