import os
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from docx import Document
from docx.enum.style import WD_STYLE_TYPE

from backend.app.chunking import chunk_text
from backend.app.docx_extractor import extract_docx
from backend.app.extractors import extract_file
from backend.app.scanner import scan_directory


def sample():
    doc = Document()
    doc.core_properties.author = "RecallX QA"
    doc.core_properties.title = "Maintenance handbook"
    doc.add_heading("Maintenance", 1)
    style = doc.styles.add_style("Procedure", WD_STYLE_TYPE.PARAGRAPH)
    style.base_style = doc.styles["Heading 2"]
    doc.add_paragraph("Sensors", style)
    doc.add_paragraph("Inspect the assembly.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "Instrument settings"
    table.cell(1, 0).text = "Thermocouple"
    table.cell(1, 1).text = "Calibration interval"
    nested = table.cell(1, 1).add_table(rows=1, cols=1)
    nested.cell(0, 0).text = "Quarterly"
    doc.add_heading("Records", 1)
    doc.add_paragraph("Archive the report.")
    return doc


class DocxExtractorTest(TestCase):
    def test_order_heading_inheritance_tables_metadata_and_offsets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sample().save(root / "sample.DOCX")
            (root / "~$sample.DOCX").write_bytes(b"Word lock file")
            file, = scan_directory(root)
            result = extract_file(file)
            self.assertEqual(result.status, "ok")
            self.assertEqual(result.docx_metadata["author"], "RecallX QA")
            blocks = result.docx_blocks
            self.assertEqual([b.kind for b in blocks], [
                "heading", "heading", "paragraph", "table_row", "table_row", "heading", "paragraph"])
            self.assertEqual(blocks[1].heading_level, 2)
            self.assertEqual(blocks[4].heading_path, ["Maintenance", "Sensors"])
            self.assertEqual(blocks[-1].heading_path, ["Records"])
            self.assertEqual(result.text.count("Instrument settings"), 1)
            self.assertIn("Thermocouple\tCalibration interval\nQuarterly", result.text)
            chunks = list(chunk_text(file, result, file_id=1, chunk_size=16, overlap=3))
            self.assertGreater(len(chunks), len(blocks))
            for chunk in chunks:
                self.assertEqual(chunk.text, result.text[chunk.start_char:chunk.end_char])
                self.assertLessEqual(chunk.docx_block.start, chunk.start_char)
                self.assertLessEqual(chunk.end_char, chunk.docx_block.end)

    def test_blank_and_corrupt(self):
        stream = BytesIO()
        Document().save(stream)
        self.assertEqual(extract_docx(stream.getvalue()).status, "empty")
        self.assertEqual(extract_docx(b"bad archive").status, "corrupt")

    @skipUnless(os.getenv("RECALLX_TEST_MODEL") == "1", "requires cached MiniLM weights")
    def test_persisted_structure_across_search_modes(self):
        from fastapi.testclient import TestClient
        from backend.app.embeddings import TextEmbedder
        from backend.app.indexing import index_directory
        from backend.app.main import create_app
        from backend.app.metadata import MetadataStore
        from backend.app.vector_store import TextChunkStore

        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        root, data = base / "selected", base / "index"
        root.mkdir()
        sample().save(root / "handbook.docx")
        catalog = MetadataStore(data / "catalog.sqlite3")
        with closing(TextChunkStore(data / "chroma")) as vectors:
            directory = index_directory(root, catalog, TextEmbedder(local_files_only=True), vectors)
        row, = catalog.files(directory)
        self.assertEqual(row["status"], "indexed", row["error"])
        with TestClient(create_app(data)) as client:
            for route in ("/search", "/search/keyword", "/search/hybrid"):
                response = client.post(route, json={"query": "thermocouple", "extension": ".docx"})
                self.assertEqual(response.status_code, 200, response.text)
                hit = response.json()["results"][0]
                self.assertEqual(hit["docx_metadata"]["title"], "Maintenance handbook")
                block = hit["docx_block"]
                self.assertEqual((block["kind"], block["table_number"], block["row_number"]),
                                 ("table_row", 1, 2))
                self.assertEqual(block["heading_path"], ["Maintenance", "Sensors"])
