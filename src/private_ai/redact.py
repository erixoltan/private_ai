"""Secret values are withheld from the model.

Text on its way into a conversation (what the user typed, a file that was
read, a command's output, a web page) is scanned, and what looks like a
password, key or token is replaced with a marker such as [REDACTED:api-key].
The conversation is saved in that form, so nothing saved can later carry a
secret to another provider.

With a cloud provider that is all there is to it. With a model on this
machine there is one option, off unless the config file says

    secrets_to_local_model = true

With it, the local model is shown the real values during the message in which
they came up, so that it can be told to do something with one. They are still
saved as markers, so from the next message on the model sees markers too,
whichever provider that is. What the model itself writes during that message
(its reply, the commands and files it asks for) is saved with those values
replaced, and it cannot put one in its memory, the schedule, a search or a web
page.

This is pattern matching: it finds the usual shapes of secrets and misses
unusual ones. It is not a reason to point the assistant at files of secrets.
"""

from __future__ import annotations

import re
import tomllib

from private_ai.providers import config_path

MARK = "[REDACTED:"
_MARKER = re.compile(r"\[REDACTED:[a-z-]+\]")
MIN_LITERAL = 6  # a shorter value is not searched for elsewhere: it would match ordinary words

_NAME = (
    r"[A-Za-z0-9_.-]*(?:passw(?:or)?d|passphrase|secret|api[_-]?key|access[_-]?key|"
    r"auth[_-]?token|private[_-]?key|client[_-]?secret|dbpass)[A-Za-z0-9_.-]*"
)

# (kind, pattern, the group that is the secret; 0 for the whole match)
PATTERNS: list[tuple[str, re.Pattern, int]] = [
    ("private-key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)", re.S), 0),
    ("aws-key-id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), 0),
    ("api-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"), 0),
    ("github-token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})"), 0),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), 0),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"), 0),
    ("url-credentials", re.compile(r"(?<=://)[^/\s:@'\"]+:([^/\s:@'\"]{3,})(?=@)"), 1),
    # name = "literal"   /   name: 'literal'   /   name => "literal"
    ("assignment", re.compile(r"(?i)\b" + _NAME + r"['\"]?\s*(?:=>|[:=])\s*(['\"])([^'\"\n]{6,})\1"), 2),
    # NAME=value at the start of a line (shell, .ini, .properties)
    ("assignment", re.compile(r"(?im)^\s*(?:export\s+)?" + _NAME + r"\s*=\s*([^\s'\"$#][^\s#]{5,})"), 1),
    ("password-option", re.compile(r"--password[= ](?!\$)([^\s'\"<]{3,})"), 1),
]

# An unquoted value that is plainly code rather than a secret written out:
# a call, a subscript, a dotted name, a constant, the start of an expression.
_CODE = re.compile(
    r".*[(\[{]|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+[,;]?$|(?:None|True|False|null|true|false|undefined)[,;]?$"
    r"|(?:lambda|await|yield|function|async|typeof)$"
)

# A line of a file of secrets: a name, then its value.
_ENTRY = re.compile(r"^(\s*(?:export\s+)?[\"']?[\w.-]+[\"']?\s*[=:]\s*)(\S.*)$")


def reveal_to_local() -> bool:
    """Whether the config file lets a local model see secrets for the message they came up in."""
    path = config_path()
    try:
        with path.open("rb") as f:
            return tomllib.load(f).get("secrets_to_local_model") is True
    except (OSError, ValueError):
        return False


class Redactor:
    """One conversation's view of what is secret. Values that were shown to a
    local model are remembered here, in memory only, for as long as the
    program runs, so that they can be found wherever the model repeats them."""

    def __init__(self):
        self.revealed: set[str] = set()

    def _found(self, text: str) -> list[tuple[int, int, str]]:
        """Where the secrets are: (start, end, kind), in order, none overlapping."""
        spans = []
        for kind, pattern, group in PATTERNS:
            for m in pattern.finditer(text):
                value = m.group(group)
                if MARK in value or (kind == "assignment" and group == 1 and _CODE.match(value)):
                    continue
                spans.append((m.start(group), m.end(group), kind))
        spans.sort(key=lambda s: (s[0], -s[1]))
        clear, end = [], 0
        for span in spans:
            if span[0] >= end:
                clear.append(span)
                end = span[1]
        return clear

    def scrub(self, text: str, secret_file: bool = False) -> tuple[str, list[str], list[str]]:
        """The text with secrets replaced, the kinds found, and the values themselves.
        secret_file: the text is a file that holds secrets by its name, so every value in it goes."""
        if secret_file:
            return self._scrub_file(text)
        kinds, values, out, at = [], [], [], 0
        for start, end, kind in self._found(text):
            out += [text[at:start], f"{MARK}{kind}]"]
            kinds.append(kind)
            values.append(text[start:end])
            at = end
        out.append(text[at:])
        return self.hide_revealed("".join(out)), kinds, values

    def _scrub_file(self, text: str) -> tuple[str, list[str], list[str]]:
        mark = f"{MARK}secret-file]"
        lines, values = [], []
        for line in text.split("\n"):
            m = None if line.lstrip().startswith(("#", ";", "//")) else _ENTRY.match(line)
            if m and MARK not in m.group(2):
                values.append(m.group(2).strip().strip(",").strip("\"'"))
                line = m.group(1) + mark
            lines.append(line)
        if not values and text.strip():  # no names and values: a key, a certificate, a keychain
            return mark, ["secret-file"], [text.strip()]
        return "\n".join(lines), ["secret-file"] * len(values), values

    def reveal(self, values: list[str]) -> None:
        self.revealed.update(v for v in values if len(v) >= MIN_LITERAL)

    def hide_revealed(self, text: str) -> str:
        """The text without any value that was shown to a local model, wherever it appears."""
        for value in sorted(self.revealed, key=len, reverse=True):
            if value in text:
                text = text.replace(value, f"{MARK}secret]")
        return text

    def found_in(self, text: str) -> str | None:
        """The kind of the first secret in the text, or None. For what is about to leave the machine."""
        if any(value in text for value in self.revealed):
            return "a value that was withheld"
        found = self._found(text)
        return found[0][2] if found else None


def markers(text: str) -> list[str]:
    return _MARKER.findall(text)


def loosely(old_text: str) -> re.Pattern | None:
    """old_text as a pattern in which each marker stands for whatever the file
    has there, on one line: how the model edits around a value it was not shown."""
    pieces = _MARKER.split(old_text)
    if len(pieces) < 2:
        return None
    pattern = "(.+?)".join(re.escape(p) for p in pieces)
    # A marker that ends old_text stands for the rest of its line.
    return re.compile(pattern[:-5] + "(.+)" if not pieces[-1] else pattern)


def fill(new_text: str, values: list[str]) -> str | None:
    """new_text with its markers replaced by the values they stood for in the
    text being replaced, in order. None if it has more markers than that."""
    if len(markers(new_text)) > len(values):
        return None
    left = iter(values)
    return _MARKER.sub(lambda m: next(left), new_text)
