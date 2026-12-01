"""The user's schedule: tasks and events, kept in one plain file on this machine.

    ~/.local/share/private_ai/schedule.json

* A task is something to do. It stays open, and becomes overdue, until it is
  marked done. It may have no date at all.
* An event happens at a time and passes by itself.
* Dates and times are local, written "2026-12-03" (all day) or
  "2026-12-03T14:00". Nothing here knows about time zones.
* An item may repeat: daily, weekdays, weekly, monthly or yearly. Marking a
  repeating task done moves it to its next date.
* A reminder is due some minutes before an item starts ("remind"), and stays
  due until an interface has shown it and said so (acknowledge).

Every change is read-modify-write under a lock, since the terminal, the web
page and the voice service may all be running. A file that cannot be read is
never overwritten.
"""

from __future__ import annotations

import calendar
import fcntl
import json
import os
import re
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path

REPEATS = ("daily", "weekdays", "weekly", "monthly", "yearly")
DEFAULT_LEAD = 15  # minutes before a timed item that its reminder is due
EVENT_GRACE = timedelta(hours=1)  # how long after its start an event with no end is still worth a reminder
AGENDA_DAYS = 7  # how far ahead the agenda looks unless told otherwise
MAX_SECTION = 15  # items of one kind shown in the agenda given to the model
MAX_LISTED = 60

_KINDS = {
    "task": "task", "todo": "task", "to-do": "task", "reminder": "task", "deadline": "task",
    "event": "event", "appointment": "event", "meeting": "event",
}
_REPEATS = {
    "": "", "none": "", "no": "", "never": "", "once": "",
    "daily": "daily", "every day": "daily", "weekdays": "weekdays", "weekday": "weekdays",
    "every weekday": "weekdays", "weekly": "weekly", "every week": "weekly", "monthly": "monthly",
    "every month": "monthly", "yearly": "yearly", "annually": "yearly", "every year": "yearly",
}
_NONE = ("none", "no", "off", "never", "clear")
_DATE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")
_TIME = re.compile(r"(\d{1,2})(?:[:.](\d{2}))?(?::\d{2})?\s*(am|pm|a\.m\.|p\.m\.)?")
_LEAD = re.compile(r"(\d+)\s*(m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days|w|week|weeks)?")


class ScheduleError(ValueError):
    """What was asked cannot be done; the message is fit to show the user or the model."""


def _dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _timed(value: str) -> bool:
    return "T" in value


def _stamp(moment: datetime, timed: bool) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M") if timed else moment.strftime("%Y-%m-%d")


def parse_when(text: str, now: datetime, base: date | None = None) -> str:
    """A date, or a date and time, as the file keeps it. "" for none.

    Accepts 2026-12-03, 2026-12-03 14:00, 2026-12-03T14:00, today, tomorrow,
    and times such as 14:00, 2pm or 2:30 pm. A time alone is on the base day
    (today unless given)."""
    text = " ".join(str(text or "").lower().replace(",", " ").split())
    if not text or text in _NONE:
        return ""
    day, rest = base or now.date(), text
    found = _DATE.match(text)
    try:
        if found:
            day, rest = date(*(int(g) for g in found.groups())), text[found.end():]
        elif text.startswith("today"):
            day, rest = now.date(), text[5:]
        elif text.startswith("tomorrow"):
            day, rest = now.date() + timedelta(days=1), text[8:]
        rest = rest.lstrip("t ").removeprefix("at ").strip()
        if not rest:
            if not found and not text.startswith(("today", "tomorrow")):
                raise ValueError
            return day.isoformat()
        clock = _TIME.fullmatch(rest)
        if not clock:
            raise ValueError
        hour, minute, half = int(clock[1]), int(clock[2] or 0), (clock[3] or "").replace(".", "")
        if half:
            if not 1 <= hour <= 12:
                raise ValueError
            hour = hour % 12 + (12 if half == "pm" else 0)
        return _stamp(datetime(day.year, day.month, day.day, hour, minute), True)
    except ValueError:
        raise ScheduleError(
            f"'{text}' is not a date I can read. Write the date as YYYY-MM-DD, or with a time as YYYY-MM-DD HH:MM."
        ) from None


def parse_remind(text: str) -> int | None:
    """Minutes before the start that the reminder is due; None for no reminder."""
    text = str(text).strip().lower().removesuffix("before").strip()
    if text in _NONE:
        return None
    found = _LEAD.fullmatch(text)
    if not found:
        raise ScheduleError(f"'{text}' is not a reminder time I can read. Write it like: 30 minutes, 2 hours, 1 day, or none.")
    unit = (found[2] or "m")[0]
    return int(found[1]) * {"m": 1, "h": 60, "d": 1440, "w": 10080}[unit]


def _add_months(base: datetime, months: int) -> datetime:
    """The same day of a later month, or that month's last day if it is shorter."""
    month = base.month - 1 + months
    year, month = base.year + month // 12, month % 12 + 1
    return base.replace(year=year, month=month, day=min(base.day, calendar.monthrange(year, month)[1]))


def _occurrences(base: datetime, repeat: str, after: datetime):
    """Every time a repeating item happens, from the first that is not before `after`."""
    if repeat in ("daily", "weekly"):
        period = 1 if repeat == "daily" else 7
        k = max(0, (after - base).days // period)
        while True:
            moment = base + timedelta(days=k * period)
            if moment >= after:
                yield moment
            k += 1
    elif repeat == "weekdays":
        moment = base + timedelta(days=max(0, (after - base).days))
        while True:
            if moment >= after and (moment.weekday() < 5 or moment == base):
                yield moment
            moment += timedelta(days=1)
    else:
        step = 1 if repeat == "monthly" else 12
        k = 0
        while True:
            moment = _add_months(base, k * step)
            if moment >= after:
                yield moment
            k += 1


def _between(item: dict, start: datetime, end: datetime) -> list[datetime]:
    """When the item happens, from start up to but not including end."""
    base = _dt(item["when"])
    if not item.get("repeat"):
        return [base] if start <= base < end else []
    found = []
    for moment in _occurrences(base, item["repeat"], start):
        if moment >= end or len(found) >= 400:
            break
        found.append(moment)
    return found


def _over(item: dict, start: datetime, now: datetime) -> bool:
    """Whether an event that starts at `start` is already past."""
    if not _timed(item["when"]):
        last = _dt(item["end"]) if item.get("end") and not item.get("repeat") else start
        return now >= last.replace(hour=0, minute=0) + timedelta(days=1)
    if item.get("end") and not item.get("repeat"):
        return now > _dt(item["end"])
    return now > start + EVENT_GRACE


def _current(item: dict, now: datetime) -> datetime | None:
    """The occurrence a reminder would be about: a task's date, or an event's next start that is not past."""
    if not item.get("when"):
        return None
    start = _dt(item["when"])
    if item["kind"] == "task":
        return start
    if not item.get("repeat"):
        return None if _over(item, start, now) else start
    back = EVENT_GRACE if _timed(item["when"]) else timedelta(days=1)
    return next((m for m in _occurrences(start, item["repeat"], now - back) if not _over(item, m, now)), None)


def _entry(item: dict, at: str = "") -> dict:
    return {"item": item, "at": at or item.get("when", "")}


def _order(entry: dict):
    at = entry["at"]
    return (not at, at[:10], _timed(at), at, entry["item"]["id"])


# ---- how items are written out ----


def day_text(day: date | datetime, now: datetime) -> str:
    """Thu Dec 3, with the year when it is not this one."""
    text = f"{day:%a %b} {day.day}"
    return text if day.year == now.year else f"{text} {day.year}"


def when_text(at: str, now: datetime, end: str = "") -> str:
    if not at:
        return "no date"
    start = _dt(at)
    text = day_text(start, now)
    if _timed(at):
        text += f", {start:%H:%M}"
    if end:
        last = _dt(end)
        if last.date() == start.date():
            text += f"–{last:%H:%M}" if _timed(end) else ""
        else:
            text += " to " + day_text(last, now) + (f", {last:%H:%M}" if _timed(end) else "")
    return text


def line(entry: dict, now: datetime | None = None) -> str:
    """One item on one line: #12 [task] Call the dentist — Thu Dec 3, 14:00 (repeats weekly)"""
    now = now or datetime.now()
    if "item" not in entry:
        entry = _entry(entry)  # given the item itself
    item, at = entry["item"], entry["at"]
    end = item.get("end", "")
    if end and at != item.get("when"):  # a later occurrence of a repeating event: the same length, on its own day
        end = _stamp(_dt(at) + (_dt(end) - _dt(item["when"])), _timed(end))
    text = f"#{item['id']} [{item['kind']}] {item['title']} — {when_text(at, now, end)}"
    if item.get("repeat"):
        text += f" (repeats {item['repeat']})"
    if item.get("done"):
        text += f" (done {day_text(datetime.fromtimestamp(item['done']), now)})"
    if item.get("notes"):
        text += f" · {item['notes']}"
    return text


def calendar_line(now: datetime, days: int = 14) -> str:
    """The coming days with their weekdays, so that a model need not work out which date "Thursday" is."""
    names = []
    for n in range(days):
        day = now.date() + timedelta(days=n)
        names.append(f"{day:%a %b} {day.day}" + (" (today)" if n == 0 else " (tomorrow)" if n == 1 else ""))
    return ", ".join(names)


class Schedule:
    def __init__(self, path: Path):
        self.path = path

    # ---- the file ----

    def _read(self) -> dict:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {"next_id": 1, "items": []}
        try:
            data = json.loads(text)
            if not isinstance(data.get("items"), list):
                raise ValueError
            for item in data["items"]:
                item["id"], item["kind"], item["title"] = int(item["id"]), str(item["kind"]), str(item["title"])
                if item.get("when"):
                    _dt(item["when"])
                if item.get("end"):
                    _dt(item["end"])
            data["next_id"] = max([int(data.get("next_id") or 1), *(i["id"] + 1 for i in data["items"])])
        except (ValueError, KeyError, TypeError, AttributeError):
            raise ScheduleError(f"the schedule file cannot be read ({self.path}). It has been left as it is; mend or remove it.") from None
        return data

    @contextmanager
    def _edit(self):
        """Read the file, let the caller change what was read, and write it back, with other programs kept out."""
        with open(self.path.with_suffix(".lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = self._read()
            yield data
            tmp = self.path.with_name(self.path.name + ".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps(data, indent=1, ensure_ascii=False))
            os.replace(tmp, self.path)

    @staticmethod
    def _find(data: dict, item_id) -> dict:
        try:
            wanted = int(str(item_id).strip().lstrip("#"))
        except ValueError:
            wanted = None
        for item in data["items"]:
            if item["id"] == wanted:
                return item
        raise ScheduleError(f"there is no item {item_id} in the schedule. Items are named by their number, such as 12.")

    def items(self) -> list[dict]:
        return self._read()["items"]

    def get(self, item_id) -> dict:
        return self._find(self._read(), item_id)

    # ---- changes ----

    @staticmethod
    def _settle(item: dict, now: datetime) -> None:
        """Check an item that was just written, and work out what follows from its date."""
        item["title"] = " ".join(item["title"].split())
        if not item["title"]:
            raise ScheduleError("the item needs a title.")
        when, end = item.get("when", ""), item.get("end", "")
        if not when:
            if item["kind"] == "event":
                raise ScheduleError("an event needs a date. For something to do with no date, use a task.")
            if end or item.get("repeat"):
                raise ScheduleError("an item with no date cannot have an end or repeat.")
            item["remind"] = None
        if end:
            if _timed(end) != _timed(when):
                raise ScheduleError("give the start and the end both with a time, or both without.")
            if _dt(end) < _dt(when):
                raise ScheduleError("the end is before the start.")
        # A reminder whose moment has already gone would only repeat what the user has just said.
        moment = _current(item, now)
        if moment and item.get("remind") is not None and moment - timedelta(minutes=item["remind"]) <= now:
            item["reminded"] = _stamp(moment, _timed(when))
        else:
            item.pop("reminded", None)
        item["updated"] = time.time()

    def add(
        self, title: str, kind: str = "", when: str = "", end: str = "", repeat: str = "", remind: str = "",
        notes: str = "", now: datetime | None = None,
    ) -> dict:
        """Everything is given as text, as a person or a model would write it."""
        now = now or datetime.now()
        if kind.strip().lower() not in _KINDS and kind.strip():
            raise ScheduleError("kind must be task or event.")
        start = parse_when(when, now)
        item = {
            "id": 0,
            "kind": _KINDS.get(kind.strip().lower(), "task"),
            "title": title,
            "when": start,
            "end": parse_when(end, now, _dt(start).date()) if start else parse_when(end, now),
            "repeat": self._repeat(repeat),
            "remind": (0 if not _timed(start) else DEFAULT_LEAD) if not str(remind).strip() else parse_remind(remind),
            "notes": " ".join(notes.split()),
            "done": None,
            "created": time.time(),
        }
        self._settle(item, now)
        with self._edit() as data:
            item["id"] = data["next_id"]
            data["next_id"] += 1
            data["items"].append(item)
        return item

    @staticmethod
    def _repeat(text: str) -> str:
        text = " ".join(str(text).lower().split())
        if text not in _REPEATS:
            raise ScheduleError(f"repeat must be one of: {', '.join(REPEATS)}, or none.")
        return _REPEATS[text]

    def change(self, item_id, now: datetime | None = None, **fields: str) -> dict:
        """Change the fields given. An empty value leaves a field alone; "none" clears a date, end, repeat or reminder."""
        now = now or datetime.now()
        fields = {k: str(v).strip() for k, v in fields.items() if v is not None and str(v).strip()}
        unknown = set(fields) - {"title", "kind", "when", "end", "repeat", "remind", "notes"}
        if unknown:
            raise ScheduleError(f"cannot change: {', '.join(sorted(unknown))}.")
        with self._edit() as data:
            item = self._find(data, item_id)
            new = dict(item)
            if "title" in fields:
                new["title"] = fields["title"]
            if "kind" in fields:
                if fields["kind"].lower() not in _KINDS:
                    raise ScheduleError("kind must be task or event.")
                new["kind"] = _KINDS[fields["kind"].lower()]
            if "when" in fields:
                before = new.get("when", "")
                new["when"] = parse_when(fields["when"], now)
                if not new["when"]:
                    new["end"] = new["repeat"] = ""
                elif new.get("end") and before and "end" not in fields:
                    # Moved: it lasts as long as it did.
                    new["end"] = _stamp(_dt(new["when"]) + (_dt(new["end"]) - _dt(before)), _timed(new["when"]))
                if new["when"] and (new.get("remind") is None or _timed(before) != _timed(new["when"])) and "remind" not in fields:
                    new["remind"] = DEFAULT_LEAD if _timed(new["when"]) else 0
            if "end" in fields:
                new["end"] = parse_when(fields["end"], now, _dt(new["when"]).date() if new.get("when") else None)
            if "repeat" in fields:
                new["repeat"] = self._repeat(fields["repeat"])
            if "remind" in fields:
                new["remind"] = parse_remind(fields["remind"])
            if "notes" in fields:
                new["notes"] = "" if fields["notes"].lower() in _NONE else " ".join(fields["notes"].split())
            self._settle(new, now)
            item.clear()
            item.update(new)
        return item

    def done(self, item_id, undo: bool = False, now: datetime | None = None) -> dict:
        """Mark an item done, or with undo, open again. A repeating item moves to its next date instead."""
        now = now or datetime.now()
        with self._edit() as data:
            item = self._find(data, item_id)
            if undo:
                if item.get("repeat") and item.get("before_done"):
                    item["when"] = item.pop("before_done")
                    item.pop("last_done", None)
                item["done"] = None
            elif item.get("repeat") and item.get("when"):
                start = _dt(item["when"])
                later = max(start, now) + timedelta(minutes=1)
                item["before_done"], item["last_done"] = item["when"], time.time()
                item["when"] = _stamp(next(_occurrences(start, item["repeat"], later)), _timed(item["when"]))
                item.pop("reminded", None)
            else:
                item["done"] = time.time()
            item["updated"] = time.time()
        return item

    def remove(self, item_id) -> dict:
        with self._edit() as data:
            item = self._find(data, item_id)
            data["items"].remove(item)
        return item

    # ---- looking ----

    def agenda(self, now: datetime | None = None, days: int = 7) -> dict:
        """What is open: overdue tasks, today, the days after it, and tasks with no date. Each a list of
        entries {"item", "at"}, in order."""
        now = now or datetime.now()
        today = now.replace(hour=0, minute=0, second=0, microsecond=0)
        tomorrow, horizon = today + timedelta(days=1), today + timedelta(days=days + 1)
        found: dict[str, list] = {"overdue": [], "today": [], "upcoming": [], "undated": []}
        for item in self.items():
            if item.get("done"):
                continue
            when = item.get("when", "")
            if not when:
                found["undated"].append(_entry(item))
            elif item["kind"] == "task":
                start = _dt(when)
                if start < (now if _timed(when) else today):
                    found["overdue"].append(_entry(item))
                elif start < horizon:
                    found["today" if start < tomorrow else "upcoming"].append(_entry(item))
            elif not item.get("repeat") and item.get("end") and _dt(when) < today and not _over(item, _dt(when), today):
                found["today"].append(_entry(item))  # began on an earlier day and is still going on
            else:
                placed = set()  # something that repeats is listed once for today and once for what follows
                for moment in _between(item, today, horizon):
                    where = "today" if moment < tomorrow else "upcoming"
                    if where not in placed:
                        placed.add(where)
                        found[where].append(_entry(item, _stamp(moment, _timed(when))))
        for entries in found.values():
            entries.sort(key=_order)
        return found

    def find(
        self, start: str = "", end: str = "", text: str = "", include_done: bool = False, now: datetime | None = None
    ) -> list[dict]:
        """Items for a list. With no dates: everything open, each at its next date, and with include_done
        also what is done or past. With dates: what falls from start (else today) to end (else a year
        on), both days included, past events too."""
        now = now or datetime.now()
        first, last = parse_when(start, now), parse_when(end, now)
        words = [w for w in re.findall(r"\w+", text.lower())]
        entries = []
        for item in self.items():
            if item.get("done") and not include_done:
                continue
            if words and not all(w in f"{item['title']} {item.get('notes', '')}".lower() for w in words):
                continue
            when = item.get("when", "")
            if not (first or last):
                moment = _current(item, now) if when and item["kind"] == "event" else None
                if when and item["kind"] == "event" and moment is None and not include_done:
                    continue  # an event that is over
                entries.append(_entry(item, _stamp(moment, _timed(when)) if moment else when))
            elif when:
                since = _dt(first[:10]) if first else now.replace(hour=0, minute=0, second=0, microsecond=0)
                until = _dt(last[:10]) + timedelta(days=1) if last else since + timedelta(days=366)
                repeats = item.get("repeat") and item["kind"] == "event"
                moments = _between(item, since, until) if repeats else [_dt(when)] if since <= _dt(when) < until else []
                entries += [_entry(item, _stamp(m, _timed(when))) for m in moments]
        return sorted(entries, key=_order)

    # ---- reminders ----

    def due_reminders(self, now: datetime | None = None) -> list[dict]:
        """Items whose reminder time has come and that no interface has yet shown."""
        now = now or datetime.now()
        due = []
        for item in self.items():
            if item.get("done") or item.get("remind") is None:
                continue
            moment = _current(item, now)
            if moment is None:
                continue
            at = _stamp(moment, _timed(item["when"]))
            if item.get("reminded") != at and moment - timedelta(minutes=item["remind"]) <= now:
                due.append(_entry(item, at))
        return sorted(due, key=_order)

    def acknowledge(self, item_id, at: str) -> None:
        """Record that the reminder for the occurrence at `at` has been shown."""
        with self._edit() as data:
            self._find(data, item_id)["reminded"] = at


def agenda_text(schedule: Schedule, now: datetime | None = None, days: int = 7, limit: int = MAX_SECTION) -> str:
    """The agenda as text, for the model and for the terminal."""
    now = now or datetime.now()
    try:
        found = schedule.agenda(now, days)
    except ScheduleError as e:
        return f"({e})"
    headings = {
        "overdue": "Overdue:",
        "today": f"Today, {now:%A %B} {now.day}:",
        "upcoming": f"The next {days} days:",
        "undated": "To do, with no date:",
    }
    parts = []
    for key, heading in headings.items():
        entries = found[key]
        if entries:
            lines = [f"- {line(e, now)}" for e in entries[:limit]]
            if len(entries) > limit:
                lines.append(f"  (and {len(entries) - limit} more)")
            parts.append(heading + "\n" + "\n".join(lines))
    return "\n".join(parts) or "(nothing is scheduled)"
