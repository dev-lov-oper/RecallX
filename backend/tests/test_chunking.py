from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from backend.app.chunking import chunk_text
from backend.app.extractors import ExtractionResult, extract_file
from backend.app.scanner import ScannedFile, scan_directory


class ChunkingTest(TestCase):
    file = ScannedFile(Path("project/notes.md"), Path("notes.md"), "text", ".md", 10, 42)

    def test_scan_extract_chunk_preserves_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "notes.md"
            path.write_bytes("🌱\r\n".encode() + b"a\xffb cde")
            file, = scan_directory(root)
            extracted = extract_file(file)
            chunks = list(chunk_text(file, extracted, file_id=73, chunk_size=5, overlap=2))

        self.assertEqual([(c.start_char, c.end_char) for c in chunks], [(0, 5), (3, 8), (6, 10)])
        for number, chunk in enumerate(chunks, 1):
            self.assertEqual((chunk.file_id, chunk.chunk_number), (73, number))
            self.assertEqual((chunk.file, chunk.file.path), (file, path))
            self.assertEqual((chunk.encoding, chunk.extraction_status), ("utf-8", "partial"))
            self.assertEqual(chunk.text, extracted.text[chunk.start_char:chunk.end_char])
        rebuilt = chunks[0].text + "".join(chunk.text[2:] for chunk in chunks[1:])
        self.assertEqual(rebuilt, extracted.text)

    def test_boundaries(self):
        for text, size, overlap, expected in (
            ("", 3, 1, []),
            ("a", 3, 1, ["a"]),
            ("abc", 3, 2, ["abc"]),
            ("abcde", 3, 2, ["abc", "bcd", "cde"]),
            ("abcdef", 3, 0, ["abc", "def"]),
            ("ab", 1, 0, ["a", "b"]),
        ):
            with self.subTest(text=text, size=size, overlap=overlap):
                chunks = chunk_text(self.file, ExtractionResult("ok", text),
                                    file_id="notes", chunk_size=size, overlap=overlap)
                self.assertEqual([chunk.text for chunk in chunks], expected)

    def test_non_content_results(self):
        for status in ("empty", "unreadable", "binary", "unsupported"):
            with self.subTest(status=status):
                self.assertEqual(list(chunk_text(self.file, ExtractionResult(status), file_id=1)), [])

    def test_invalid_settings(self):
        for size, overlap in ((0, 0), (3, -1), (3, 3), (3, 4), (1.5, 0), (3, True)):
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                list(chunk_text(self.file, ExtractionResult("empty"), file_id=1,
                                chunk_size=size, overlap=overlap))
