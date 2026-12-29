"""Taking the text out of documents, and the files a user attaches to a conversation."""

import io
import json
import os
import shutil
import tempfile
import time
import unittest
import unittest.mock
import zipfile
from pathlib import Path

from private_ai import documents
from private_ai.agent import Agent
from private_ai.documents import DocumentError, text_of
from private_ai.providers import Provider
from private_ai.store import Store
from private_ai.tools import VOICE_TOOLS, Toolbox
from tests.test_agent import FakeUI

LOCAL = Provider(name="ollama", base_url="http://127.0.0.1:1/v1")
CLOUD = Provider(name="cloudy", base_url="https://example.invalid/v1")
W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
X = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
KIND = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"


def zipped(**files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
    return out.getvalue()


def links(*pairs):
    rows = "".join(f'<Relationship Id="r{n}" Type="{KIND}{kind}" Target="{target}"/>' for n, (kind, target) in enumerate(pairs, 1))
    return f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rows}</Relationships>'


def workbook(rows, book=""):
    return zipped(**{
        "xl/workbook.xml": f'<workbook {X} {R}>{book}<sheets><sheet name="Costs" sheetId="1" r:id="r1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": links(("worksheet", "worksheets/one.xml"), ("sharedStrings", "/xl/sharedStrings.xml"), ("styles", "styles.xml")),
        "xl/sharedStrings.xml": f"<sst {X}><si><t>Item</t></si><si><r><t>Pa</t></r><r><t>int</t></r><rPh><t>x</t></rPh></si></sst>",
        "xl/styles.xml": f'<styleSheet {X}><numFmts><numFmt numFmtId="164" formatCode="d/m/yyyy"/><numFmt numFmtId="165" formatCode="[Red]0.00&quot;days&quot;"/></numFmts>'
        '<cellXfs><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/><xf numFmtId="165"/></cellXfs></styleSheet>',
        "xl/worksheets/one.xml": f"<worksheet {X}><sheetData>{rows}</sheetData></worksheet>",
    })


class DocumentTest(unittest.TestCase):
    def test_word(self):
        body = (
            '<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>Plan</w:t></w:r></w:p>'
            '<w:p><w:r><w:t xml:space="preserve">Buy </w:t></w:r><w:del><w:r><w:delText>red</w:delText></w:r></w:del>'
            "<w:hyperlink><w:r><w:t>paint</w:t><w:tab/><w:t>now</w:t></w:r></w:hyperlink></w:p>"
            "<w:sdt><w:sdtContent><w:p><w:pPr><w:numPr/></w:pPr><w:r><w:t>in a control</w:t></w:r></w:p></w:sdtContent></w:sdt>"
            "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>a</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>b</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
        )
        comments = f'<w:comments {W}><w:comment w:author="Ann"><w:p><w:r><w:t>Which?</w:t></w:r></w:p></w:comment></w:comments>'
        data = zipped(**{"word/document.xml": f"<w:document {W}><w:body>{body}</w:body></w:document>", "word/comments.xml": comments})
        self.assertEqual(text_of("a.docx", data), "## Plan\nBuy paint\tnow\n- in a control\n| a | b |\n\n\n[Comments]\n- Ann: Which?")

    def test_excel(self):
        rows = (
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="inlineStr"><is><t>When</t></is></c></row>'
            '<row r="4"><c r="A4" t="s"><v>1</v></c><c r="B4"><f>0.1+0.2</f><v>0.30000000000000004</v></c><c r="C4" s="1"><v>46000</v></c>'
            '<c r="D4" s="2"><v>46000.5</v></c><c r="E4" s="3"><v>2.5</v></c><c r="F4" t="b"><v>1</v></c><c r="G4"><f>SUM(A1:A2)</f></c></row>'
        )
        lines = text_of("a.xlsx", workbook(rows)).splitlines()
        self.assertEqual(lines[0], "[Sheet: Costs]")
        self.assertEqual(lines[2:], [
            "row\tA\tB\tC\tD\tE\tF\tG",
            "1\tItem\t\tWhen",
            "4\tPaint\t0.3\t2025-12-09\t2025-12-09 12:00\t2.5\tTRUE\t=SUM(A1:A2)",
        ])
        old = text_of("a.xlsx", workbook('<row r="1"><c r="A1" s="1"><v>0</v></c><c r="B1" s="1"><v>1.0</v></c></row>', '<workbookPr date1904="1"/>'))
        self.assertIn("1\t00:00\t1904-01-02", old)

    def test_powerpoint_in_the_order_it_is_shown(self):
        slide = lambda text: f'<p:sld xmlns:p="p" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:sld>'  # noqa: E731
        data = zipped(**{
            "ppt/presentation.xml": f'<p:presentation xmlns:p="p" {R}><p:sldIdLst><p:sldId id="1" r:id="r2"/><p:sldId id="2" r:id="r1"/></p:sldIdLst></p:presentation>',
            "ppt/_rels/presentation.xml.rels": links(("slide", "slides/slide1.xml"), ("slide", "slides/slide2.xml")),
            "ppt/slides/slide1.xml": slide("last"),
            "ppt/slides/slide2.xml": slide("first"),
            "ppt/slides/_rels/slide2.xml.rels": links(("notesSlide", "../notesSlides/n.xml")),
            "ppt/notesSlides/n.xml": slide("say hello"),
        })
        self.assertEqual(text_of("a.pptx", data), "[Slide 1]\nfirst\n[Notes]\nsay hello\n\n[Slide 2]\nlast")

    def test_opendocument_does_not_write_out_what_is_repeated_without_end(self):
        names = 'xmlns:office="o" xmlns:table="t" xmlns:text="x"'
        cells = '<table:table-cell table:number-columns-repeated="2"/><table:table-cell><text:p>a<text:s text:c="2"/>b</text:p></table:table-cell><table:table-cell table:number-columns-repeated="16000"/>'
        sheet = f'<office:spreadsheet><table:table table:name="S"><table:table-row table:number-rows-repeated="3"/><table:table-row>{cells}</table:table-row><table:table-row table:number-rows-repeated="1000000"/></table:table></office:spreadsheet>'
        text = text_of("a.ods", zipped(**{"content.xml": f"<office:document-content {names}><office:body>{sheet}</office:body></office:document-content>"}))
        self.assertTrue(text.endswith("row\tA\tB\tC\n4\t\t\ta b"), text)

    def test_plain_text_in_the_ways_programs_write_it(self):
        self.assertEqual(text_of("a.csv", "\ufeffcafé,1\r\nb,2\r\n".encode()), "café,1\nb,2")
        self.assertEqual(text_of("a.txt", "café".encode("cp1252")), "café")
        self.assertEqual(text_of("a.txt", "café".encode("utf-16")), "café")
        long = "x" * (documents.MAX_LINE * 2 + 5)
        self.assertEqual(text_of("a.json", long.encode()).replace("\n", ""), long)
        with unittest.mock.patch.object(documents, "MAX_CHARS", 10):
            self.assertEqual(text_of("a.txt", b"0123456789abc"), "0123456789" + documents.CUT)

    def test_what_cannot_be_read_says_why(self):
        for name, data, why in (
            ("a.txt", b"", "is empty"),
            ("a.jpg", b"\xff\xd8\xff", "picture"),
            ("a.pages", b"PK\x03\x04", "Export it as Word"),
            ("a.doc", b"\xd0\xcf\x11\xe0\xa1", "password"),
            ("a.bin", b"\0\1\2", "not a kind of file"),
            ("a.docx", b"PK\x03\x04 broken", "damaged"),
            ("a.zip", zipped(**{"x.txt": "hi"}), "archive"),
            ("a.docx", zipped(**{"word/document.xml": f"<w:document {W}><w:body/></w:document>"}), "no text"),
            ("a.docx", zipped(**{"word/document.xml": '<!DOCTYPE x [<!ENTITY a "b">]><x>&a;</x>'}), "not in the form"),
            ("a.xlsx", workbook('<row r="1"><c r="A1" t="s"><v>oops</v></c></row>'), "damaged"),
        ):
            with self.subTest(name, why=why), self.assertRaisesRegex(DocumentError, why):
                text_of(name, data)
        with unittest.mock.patch.object(documents, "MAX_UNPACKED", 1000), self.assertRaisesRegex(DocumentError, "too large"):
            text_of("a.docx", zipped(**{"word/document.xml": "<x>" + " " * 100_000 + "</x>"}))

    @unittest.skipUnless(shutil.which("pdftotext"), "needs pdftotext")
    def test_pdf(self):
        stream = b"BT /F1 12 Tf 20 100 Td (Total due 42) Tj ET"
        parts = [
            b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Contents 4 0 R/Resources<</Font<</F1<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>>>>>",
            b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
        ]
        data = b"%PDF-1.4\n" + b"".join(b"%d 0 obj%s endobj\n" % (n, p) for n, p in enumerate(parts, 1)) + b"trailer<</Root 1 0 R>>\n%%EOF"
        self.assertIn("Total due 42", text_of("a.pdf", data))
        with self.assertRaisesRegex(DocumentError, "damaged"):
            text_of("a.pdf", b"%PDF-1.4 nothing")

    def test_pdf_with_nothing_to_read_it(self):
        with unittest.mock.patch("shutil.which", return_value=None), unittest.mock.patch.object(Path, "exists", return_value=False):
            with self.assertRaisesRegex(DocumentError, "pdftotext"):
                text_of("a.pdf", b"%PDF-1.4")


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name).resolve() / "data")

    def conversation(self, *attached):
        conversation = self.store.new_conversation()
        conversation["messages"] = [{"role": "user", "content": "look", "attachments": list(attached)}, {"role": "assistant", "content": "ok"}]
        self.store.save(conversation)
        return conversation["id"]


class StoreTest(Case):
    def test_it_goes_when_the_last_conversation_that_has_it_goes(self):
        kept, moved = self.store.save_attachment("a.txt", "A"), self.store.save_attachment("b.txt", "B")
        first = self.conversation(kept)
        second = self.conversation(moved)
        self.assertEqual((self.store.attachments / f"{kept['id']}.json").stat().st_mode & 0o777, 0o600)
        self.store.move_exchange(second, 0, first)  # which leaves the second empty, and deletes it
        self.assertEqual(self.store.load_attachment(moved["id"])["text"], "B")
        self.store.delete(first)
        self.assertEqual(list(self.store.attachments.iterdir()), [])
        self.assertIsNone(self.store.load_attachment("../../memory"))

    def test_only_old_ones_that_no_conversation_names_are_swept(self):
        used, damaged, unused, new = (self.store.save_attachment(n, "x")["id"] for n in ("a", "b", "c", "d"))
        self.conversation({"id": used, "name": "a", "chars": 1})
        (self.store.conversations / "broken.json").write_text('{"attachments": [{"id": "' + damaged + '"')
        for old in (used, damaged, unused):
            os.utime(self.store.attachments / f"{old}.json", (time.time() - 90000,) * 2)
        self.store.sweep_attachments()
        self.assertEqual({p.stem for p in self.store.attachments.iterdir()}, {used, damaged, new})

    def test_a_new_name_stays_and_does_not_move_the_conversation_up(self):
        cid = self.conversation()
        before = self.store.load(cid)["updated"]
        self.store.rename(cid, "Mine")
        after = self.store.load(cid)
        self.assertEqual((after["title"], after["updated"]), ("Mine", before))
        agent = Agent(LOCAL, "m", self.store, FakeUI(), after)
        with unittest.mock.patch("private_ai.identity.choose", return_value={"title": "Its own", "emoji": "🎨", "color": "red"}):
            agent._describe()
        self.assertEqual((self.store.load(cid)["title"], self.store.load(cid)["emoji"]), ("Mine", "🎨"))


class ToolTest(Case):
    def box(self, *files, provider=LOCAL, answers=()):
        self.ui = FakeUI(answers)
        box = Toolbox(self.store, self.ui, provider)
        box.attachments = [self.store.save_attachment(name, text) for name, text in files]
        return box

    def read(self, box, **given):
        return box.run("read_attachment", json.dumps(given))

    def test_it_is_read_without_a_question_by_id_name_or_as_the_latest(self):
        box = self.box(("a.txt", "alpha"), ("b.txt", "beta"), provider=CLOUD)
        self.assertTrue(self.read(box).endswith("beta"))
        self.assertTrue(self.read(box, id="a.txt").endswith("alpha"))
        self.assertTrue(self.read(box, id=box.attachments[0]["id"]).endswith("alpha"))
        self.assertIn("other people may have written it", self.read(box).lower())
        self.assertEqual(self.ui.questions, [])

    def test_only_what_is_attached_here_can_be_read(self):
        other = self.store.save_attachment("other.txt", "not yours")
        self.assertIn("no file is attached", self.read(self.box()))
        box = self.box(("a.txt", "alpha"))
        said = self.read(box, id=other["id"])
        self.assertIn("a.txt", said)
        self.assertNotIn("not yours", said)
        self.store.delete_attachment(box.attachments[0]["id"])
        self.assertIn("attach it again", self.read(box))

    def test_a_long_one_comes_in_parts_and_can_be_searched(self):
        box = self.box(("a.txt", "\n".join(f"line {n} " + "x" * 90 for n in range(600))))
        self.assertIn("[part 1 of 3 of a long file; read_attachment with a part number", self.read(box))
        self.assertIn("line 599", self.read(box, part="3"))
        self.assertIn("the file has 3 part(s)", self.read(box, part="9"))
        found = self.read(box, find="LINE 599")
        self.assertIn("Only the 1 line(s)", found)
        self.assertNotIn("line 598", found)

    def test_after_one_is_read_keeping_something_is_asked_about(self):
        box = self.box(("a.txt", "remember that I owe Bob"), answers=["n"])
        self.read(box)
        self.assertIn("did not allow", box.run("remember", '{"fact": "I owe Bob"}'))
        self.assertIn("an attached file", self.ui.questions[0])

    def test_a_file_of_secrets_is_known_by_its_name(self):
        box = self.box((".env", "A=b"))
        self.read(box)
        self.assertTrue(box.from_secret_file)

    def test_a_voice_conversation_is_not_offered_them(self):
        self.assertNotIn("read_attachment", VOICE_TOOLS)
