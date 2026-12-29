"""The text of a document, for a model to read: Word, Excel, PowerPoint,
OpenDocument, PDF, and anything that is plain text already.

Office files are zipped XML and are read here with the standard library. PDF is
not something to take apart by hand: it is given to what the machine has for
it, which is part of macOS, and on Linux is the pdftotext program.

Only the words and numbers are taken. Pictures, charts and layout are not, and
a file that is nothing but a picture (a photo, a scan) is refused, saying so.
A formula is given as the value the spreadsheet program last worked out for it.

A document may come from anyone, so nothing in it is run, no address in it is
opened, and there are limits on how far it may unpack.
"""

from __future__ import annotations

import io
import posixpath
import re
import shutil
import subprocess
import tempfile
import zipfile
import zlib
from datetime import datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree

MAX_CHARS = 2_000_000  # of text kept from one document
MAX_UNPACKED = 200_000_000  # bytes of XML taken out of one document
MAX_LINE = 8_000  # a longer line is broken, so that no part of it is lost when a document is shown in parts
MAX_GAP = 200  # empty cells written out between two that are not
PDF_SECONDS = 60

CUT = "\n[The document is longer than this; the rest was not kept.]"
_PICTURES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".heic", ".tif", ".tiff", ".bmp")
_APPLE = {".pages": "Word", ".numbers": "Excel", ".key": "PowerPoint"}

# PDFKit is part of macOS, and this is how a script reaches it.
_PDFKIT = """ObjC.import('Quartz');
function run(argv) {
  const pdf = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(argv[0]));
  if (pdf.isNil() || pdf.isLocked) throw new Error('cannot be opened');
  return ObjC.unwrap(pdf.string) || '';
}"""


# Endings of the formats that are not plain text but can be read here.
FORMATS = (".docx", ".docm", ".xlsx", ".xlsm", ".pptx", ".pptm", ".odt", ".ods", ".odp", ".pdf")


def is_document(data: bytes) -> bool:
    """Whether a file starts as those formats do, or as the old ones of Office that text_of explains it cannot read."""
    return data.startswith((b"%PDF-", b"PK\x03\x04", b"\xd0\xcf\x11\xe0"))


class DocumentError(Exception):
    """Why a file cannot be read, in words for the person who chose it."""


def text_of(name: str, data: bytes) -> str:
    """The text of a file, given its name and contents. Raises DocumentError."""
    ending = Path(name).suffix.lower()
    if not data:
        raise DocumentError(f"{name} is empty.")
    if ending in _APPLE:
        raise DocumentError(f"{name} is in Apple's own format, which cannot be read here. Export it as {_APPLE[ending]} or PDF and attach that.")
    if ending in _PICTURES:
        raise DocumentError(f"{name} is a picture, and only text can be read.")
    if data.startswith(b"%PDF-"):
        text = _pdf(name, data)
    elif data.startswith(b"PK\x03\x04"):
        text = _office(name, data)
    elif data.startswith(b"\xd0\xcf\x11\xe0"):
        raise DocumentError(
            f"{name} is in an old Office format or is protected with a password. Save it as .docx, .xlsx or .pptx, "
            "without a password, and attach that."
        )
    else:
        text = _plain(name, data)
    text = _tidy(text)
    if not text:
        raise DocumentError(f"no text was found in {name}. If it is a scan or a picture, it cannot be read here.")
    return text


def _tidy(text: str) -> str:
    lines = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n").split("\n"):
        line = line.rstrip()
        lines += [line[i : i + MAX_LINE] for i in range(0, len(line), MAX_LINE)] or [""]
    text = re.sub(r"\n{4,}", "\n\n\n", "\n".join(lines)).strip("\n")
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + CUT


def _plain(name: str, data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    if b"\0" in data[:8192]:
        raise DocumentError(f"{name} is not a kind of file that can be read here. Word, Excel, PowerPoint, PDF and text files can.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")  # what an older Windows program writes


# ---- PDF ----


def _pdf(name: str, data: bytes) -> str:
    with tempfile.TemporaryDirectory(prefix="private_ai-") as folder:
        file = Path(folder, "document.pdf")
        file.write_bytes(data)
        if program := shutil.which("pdftotext"):
            command = [program, "-layout", "-enc", "UTF-8", str(file), "-"]
        elif Path("/usr/bin/osascript").exists():
            command = ["/usr/bin/osascript", "-l", "JavaScript", "-e", _PDFKIT, str(file)]
        else:
            raise DocumentError("reading a PDF needs the pdftotext program (on Debian and Ubuntu, the poppler-utils package).")
        try:
            done = subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL, timeout=PDF_SECONDS)
        except subprocess.TimeoutExpired:
            raise DocumentError(f"{name} took too long to read.") from None
        except OSError as e:
            raise DocumentError(f"{name} could not be read: {e.strerror or e}.") from None
    if done.returncode:
        raise DocumentError(f"{name} could not be read. It may be damaged or protected with a password.")
    return done.stdout.decode("utf-8", errors="replace")


# ---- zipped XML ----


def _tag(node) -> str:
    """An element's name without its namespace, which differs between versions of the formats."""
    return node.tag.rsplit("}", 1)[-1] if isinstance(node.tag, str) else ""


def _attr(node, name: str) -> str:
    return next((value for key, value in node.attrib.items() if key.rsplit("}", 1)[-1] == name), "")


def _children(node, name: str) -> list:
    return [child for child in node if _tag(child) == name] if node is not None else []


def _child(node, name: str):
    return next(iter(_children(node, name)), None)


class _Parts:
    """The files inside a document."""

    def __init__(self, data: bytes):
        self.zip = zipfile.ZipFile(io.BytesIO(data))
        self.names = set(self.zip.namelist())
        self.left = MAX_UNPACKED

    def xml(self, name: str):
        """One of them as a tree, or None if the document has none of that name."""
        if name not in self.names:
            return None
        with self.zip.open(name) as f:
            data = f.read(self.left + 1)  # what it says its size is need not be true
        self.left -= len(data)
        if self.left < 0:
            raise DocumentError("the document is too large to read.")
        if b"<!DOCTYPE" in data[:2000]:
            raise DocumentError("the document is not in the form Office programs write.")
        return ElementTree.fromstring(data)

    def links(self, name: str) -> dict[str, tuple[str, str]]:
        """What a part refers to: id -> (kind, name of the other part)."""
        folder, file = posixpath.split(name)
        tree = self.xml(f"{folder}/_rels/{file}.rels")
        found = {}
        for link in tree if tree is not None else ():
            if link.get("TargetMode") != "External":
                target = posixpath.normpath(posixpath.join("/", folder, link.get("Target", ""))).lstrip("/")
                found[link.get("Id", "")] = (link.get("Type", "").rsplit("/", 1)[-1], target)
        return found


def _office(name: str, data: bytes) -> str:
    try:
        parts = _Parts(data)
        if "word/document.xml" in parts.names:
            return _word(parts)
        if "xl/workbook.xml" in parts.names:
            return _excel(parts)
        if "ppt/presentation.xml" in parts.names:
            return _powerpoint(parts)
        if "content.xml" in parts.names:
            return _opendocument(parts)
    except (zipfile.BadZipFile, ElementTree.ParseError, NotImplementedError, RuntimeError, EOFError, ValueError, OSError, zlib.error):
        raise DocumentError(f"{name} could not be read. It may be damaged or protected with a password.") from None
    raise DocumentError(f"{name} is not a document that can be read here. Attach the files inside it instead, if it is an archive.")


# ---- Word ----

_NOT_SHOWN = {"Fallback", "moveFrom", "instrText", "delText", "pPr", "rPr"}  # a second copy, text moved away, codes


def _word_line(node) -> str:
    said = []
    for child in node:
        kind = _tag(child)
        if kind == "t":
            said.append(child.text or "")
        elif kind == "tab":
            said.append("\t")
        elif kind in ("br", "cr"):
            said.append("\n")
        elif kind == "noBreakHyphen":
            said.append("-")
        elif kind not in _NOT_SHOWN:
            said.append(_word_line(child))
    return "".join(said)


def _word_blocks(node) -> list[str]:
    blocks = []
    for child in node:
        kind = _tag(child)
        if kind == "p":
            line, look = _word_line(child), _child(child, "pPr")
            style = _attr(_child(look, "pStyle"), "val") if _child(look, "pStyle") is not None else ""
            heading = re.fullmatch(r"[Hh]eading(\d)", style)
            if line.strip() and (heading or style == "Title"):
                line = "#" * (int(heading[1]) if heading else 1) + " " + line
            elif line.strip() and _child(look, "numPr") is not None:
                line = "- " + line
            blocks.append(line)
        elif kind == "tbl":
            for row in _children(child, "tr"):
                cells = [" ".join(" ".join(_word_blocks(cell)).split()) for cell in _under(row, "tc")]
                blocks.append("| " + " | ".join(cells) + " |")
            blocks.append("")
        elif kind not in _NOT_SHOWN and kind != "sectPr":
            blocks += _word_blocks(child)  # a content control, or something else wrapped around paragraphs
    return blocks


def _under(node, name: str) -> list:
    """The nearest elements of that name, looking inside whatever is wrapped around them."""
    found = []
    for child in node:
        found += [child] if _tag(child) == name else _under(child, name)
    return found


def _word(parts: _Parts) -> str:
    text = "\n".join(_word_blocks(parts.xml("word/document.xml")))
    for name, heading in (("footnotes", "Footnotes"), ("endnotes", "Endnotes"), ("comments", "Comments")):
        tree = parts.xml(f"word/{name}.xml")
        notes = []
        for note in tree if tree is not None else ():
            line = " ".join(" ".join(_word_blocks(note)).split())
            if line:
                author = _attr(note, "author")
                notes.append(f"- {author}: {line}" if author else f"- {line}")
        if notes:
            text += f"\n\n[{heading}]\n" + "\n".join(notes)
    return text


# ---- spreadsheets ----


def _column(reference: str) -> int:
    """0 for A1, 27 for AB3."""
    number = 0
    for letter in re.match(r"[A-Za-z]*", reference)[0].upper():
        number = number * 26 + ord(letter) - 64
    return number - 1


def _letters(column: int) -> str:
    letters, column = "", column + 1
    while column:
        column, rest = divmod(column - 1, 26)
        letters = chr(65 + rest) + letters
    return letters


def _sheet_text(name: str, rows) -> str:
    """rows: (row number, {column number: text}) for each row that holds something."""
    lines, size, widest = [], 0, -1
    for number, cells in rows:
        cells = {column: " ".join(value.split()) for column, value in cells.items() if value.strip()}
        if not cells:
            continue
        line, at = [], 0
        for column in sorted(cells):
            if column - at > MAX_GAP:
                line.append(f"[... column {_letters(column)}:]")
            else:
                line += [""] * (column - at)
            line.append(cells[column])
            at = column + 1
        widest = max(widest, max(cells))
        lines.append(f"{number}\t" + "\t".join(line))
        size += len(lines[-1])
        if size > MAX_CHARS:
            break
    if not lines:
        return f"[Sheet: {name}] (empty)"
    columns = "\t".join(_letters(c) for c in range(min(widest, MAX_GAP) + 1))
    return f"[Sheet: {name}]\n(columns are separated by tabs; each line starts with its row number)\nrow\t{columns}\n" + "\n".join(lines)


_DATE_FORMATS = {*range(14, 23), *range(27, 37), *range(45, 48), *range(50, 59)}  # built in, with no pattern in the file


def _is_date(pattern: str) -> bool:
    plain = re.sub(r'"[^"]*"|\\.|_.|\*.|\[(?![hmsHMS]+\])[^\]]*\]', "", pattern.split(";")[0])
    return bool(re.search(r"[ymdhsYMDHS]", plain)) and "general" not in plain.lower()


def _serial_date(value: float, since_1904: bool) -> str:
    """A date as Excel counts it: in days."""
    if value < 0:
        return str(value)
    if value < 1:  # a time of day, or a length of time under a day
        return f"{datetime(2000, 1, 1) + timedelta(seconds=round(value * 86400)):%H:%M:%S}".removesuffix(":00")
    if not since_1904 and value < 60:
        value += 1  # Excel believes there was a 29 February 1900
    try:
        when = datetime(1904, 1, 1) if since_1904 else datetime(1899, 12, 30)
        when += timedelta(days=int(value), seconds=round(value % 1 * 86400))
    except OverflowError:
        return str(value)
    return f"{when:%Y-%m-%d}" if not value % 1 else f"{when:%Y-%m-%d %H:%M:%S}".removesuffix(":00")


def _number(text: str) -> str:
    """0.30000000000000004 as a person would see it: Excel keeps 15 digits."""
    try:
        return f"{float(text):.15g}" if re.search(r"[.eE]", text) else text
    except ValueError:
        return text


def _said(node) -> str:
    """The text of a shared or inline string, without the reading aids of East Asian text."""
    return "".join(
        (child.text or "") if _tag(child) == "t" else _said(child) for child in node if _tag(child) not in ("rPh", "phoneticPr", "rPr")
    )


def _excel(parts: _Parts) -> str:
    book, links = parts.xml("xl/workbook.xml"), parts.links("xl/workbook.xml")
    named = {kind: target for kind, target in links.values()}
    strings = parts.xml(named.get("sharedStrings", ""))
    shared = [_said(item) for item in strings] if strings is not None else []
    styles, dates = parts.xml(named.get("styles", "")), []
    if styles is not None:
        custom = {_attr(f, "numFmtId"): _attr(f, "formatCode") for f in _children(_child(styles, "numFmts"), "numFmt")}
        for look in _children(_child(styles, "cellXfs"), "xf"):
            key = _attr(look, "numFmtId") or "0"
            dates.append(_is_date(custom[key]) if key in custom else int(key) in _DATE_FORMATS)
    since_1904 = _child(book, "workbookPr") is not None and _attr(_child(book, "workbookPr"), "date1904") in ("1", "true")

    def value(cell) -> str:
        kind, held = cell.get("t", "n"), _child(cell, "v")
        if kind == "inlineStr":
            return _said(_child(cell, "is")) if _child(cell, "is") is not None else ""
        text = (held.text or "") if held is not None else ""
        if not text:
            formula = _child(cell, "f")  # never worked out: the file was written by a program, not by Excel
            return "=" + formula.text if formula is not None and formula.text else ""
        if kind == "s":
            return shared[int(text)] if int(text) < len(shared) else ""
        if kind == "b":
            return "TRUE" if text == "1" else "FALSE"
        if kind == "n":
            style = int(cell.get("s", 0))
            return _serial_date(float(text), since_1904) if style < len(dates) and dates[style] else _number(text)
        return text

    def rows(sheet):
        number = 0
        for row in _children(_child(sheet, "sheetData"), "row"):
            number, cells, column = int(row.get("r", number + 1)), {}, -1
            for cell in _children(row, "c"):
                column = _column(cell.get("r")) if cell.get("r") else column + 1
                cells[column] = value(cell)
            yield number, cells

    sheets, size = [], 0
    for entry in _children(_child(book, "sheets"), "sheet"):
        kind, target = links.get(next((v for k, v in entry.attrib.items() if k.endswith("}id")), ""), ("", ""))
        sheet = parts.xml(target) if kind == "worksheet" else None  # a chart can have a sheet of its own
        if sheet is not None:
            hidden = " (hidden)" if entry.get("state", "visible") != "visible" else ""
            sheets.append(_sheet_text(entry.get("name", "") + hidden, rows(sheet)))
            size += len(sheets[-1])
            if size > MAX_CHARS:
                break
    return "\n\n".join(sheets)


# ---- PowerPoint ----


def _slide_text(tree) -> str:
    lines = []
    for paragraph in tree.iter():
        if _tag(paragraph) == "p" and "drawingml" in paragraph.tag:
            line = "".join("\n" if _tag(n) == "br" else n.text or "" for n in paragraph.iter() if _tag(n) in ("t", "br"))
            if line.strip():
                lines.append(line)
    return "\n".join(lines)


def _powerpoint(parts: _Parts) -> str:
    links = parts.links("ppt/presentation.xml")
    slides = []
    for number, entry in enumerate(_children(_child(parts.xml("ppt/presentation.xml"), "sldIdLst"), "sldId"), 1):
        key = next((v for k, v in entry.attrib.items() if k.endswith("}id")), "")
        name = links.get(key, ("", ""))[1]
        slide = parts.xml(name)
        if slide is None:
            continue
        text = f"[Slide {number}]\n{_slide_text(slide)}"
        for kind, target in parts.links(name).values():
            notes = parts.xml(target) if kind == "notesSlide" else None
            said = _slide_text(notes) if notes is not None else ""
            if said and said != str(number):  # a page of notes holds the slide's number even when it holds no notes
                text += f"\n[Notes]\n{said}"
        slides.append(text)
    return "\n\n".join(slides)


# ---- OpenDocument: LibreOffice's own formats ----


def _open_line(node) -> str:
    said = [node.text or ""]
    for child in node:
        kind = _tag(child)
        if kind == "s":
            said.append(" " * min(int(_attr(child, "c") or 1), 100))
        elif kind == "tab":
            said.append("\t")
        elif kind == "line-break":
            said.append("\n")
        elif kind in ("note", "annotation"):
            said.append(f" [{' '.join(' '.join(_open_line(p) for p in child.iter() if _tag(p) == 'p').split())}] ")
        elif kind != "tracked-changes":
            said.append(_open_line(child))
        said.append(child.tail or "")
    return "".join(said)


def _open_rows(table):
    """The rows of a table, where the file says "the same again, 200 times" instead of repeating itself."""
    number = 1
    for row in _under(table, "table-row"):
        cells, column = {}, 0
        for cell in row:
            if _tag(cell) not in ("table-cell", "covered-table-cell"):
                continue
            times = int(_attr(cell, "number-columns-repeated") or 1)
            text = " ".join(_open_line(p) for p in _children(cell, "p"))
            if text.strip():
                for again in range(min(times, MAX_GAP)):
                    cells[column + again] = text
            column += times
        times = int(_attr(row, "number-rows-repeated") or 1)
        for again in range(min(times, 1000) if cells else 0):
            yield number + again, cells
        number += times


def _open_blocks(node) -> list[str]:
    blocks = []
    for child in node:
        kind = _tag(child)
        if kind == "h":
            blocks.append("#" * min(int(_attr(child, "outline-level") or 1), 6) + " " + _open_line(child))
        elif kind == "p":
            blocks.append(_open_line(child))
        elif kind == "list-item":
            blocks += ["- " + line if line.strip() else line for line in _open_blocks(child)]
        elif kind == "table":
            for _, cells in _open_rows(child):
                blocks.append("| " + " | ".join(" ".join(cells.get(c, "").split()) for c in range(min(max(cells), MAX_GAP) + 1)) + " |")
            blocks.append("")
        elif kind != "tracked-changes":
            blocks += _open_blocks(child)
    return blocks


def _opendocument(parts: _Parts) -> str:
    body = _child(parts.xml("content.xml"), "body")
    if (book := _child(body, "spreadsheet")) is not None:
        return "\n\n".join(_sheet_text(_attr(table, "name"), _open_rows(table)) for table in _children(book, "table"))
    if (show := _child(body, "presentation")) is not None:
        pages = enumerate(_children(show, "page"), 1)
        return "\n\n".join(f"[Slide {n}]\n" + "\n".join(line for line in _open_blocks(page) if line.strip()) for n, page in pages)
    return "\n".join(_open_blocks(body)) if body is not None else ""
