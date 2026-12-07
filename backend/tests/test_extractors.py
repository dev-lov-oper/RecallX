import codecs
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from backend.app.extractors import extract_file
from backend.app.scanner import SOURCE, TEXT, scan_directory


class ExtractorTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "selected"
        self.root.mkdir()

    def sample(self, data):
        (self.root / "sample.TXT").write_bytes(data)
        return scan_directory(self.root)[0]

    def test_all_scanner_formats_preserve_content(self):
        content = "# Notes\r\n    return 'café'\r\n"
        for extension in TEXT | SOURCE:
            (self.root / ("sample" + extension.upper())).write_bytes(content.encode())
        files = scan_directory(self.root)
        self.assertEqual(len(files), len(TEXT | SOURCE))
        for file in files:
            with self.subTest(extension=file.extension):
                result = extract_file(file)
                self.assertEqual((result.status, result.text), ("ok", content))

    def test_boms_and_malformed_input(self):
        for encoding in ("utf-8-sig", "utf-16", "utf-32"):
            with self.subTest(encoding=encoding):
                result = extract_file(self.sample("東京".encode(encoding)))
                self.assertEqual((result.status, result.text, result.encoding),
                                 ("ok", "東京", encoding))
        result = extract_file(self.sample(b"start\xffend"))
        self.assertEqual((result.status, result.text), ("partial", "start\ufffdend"))

    def test_empty_and_binary(self):
        for data in (b"", b" \r\n", codecs.BOM_UTF16_BE):
            with self.subTest(data=data):
                result = extract_file(self.sample(data))
                self.assertEqual((result.status, result.text), ("empty", ""))
        self.assertEqual(extract_file(self.sample(b"a\x00b")).status, "binary")

    def test_inaccessible_missing_and_unsupported(self):
        file = self.sample(b"hello")
        with patch("backend.app.extractors.read_regular_file", side_effect=PermissionError):
            self.assertEqual(extract_file(file).status, "unreadable")
        file.path.unlink()
        self.assertEqual(extract_file(file).status, "unreadable")
        other = replace(file, path=file.path.with_suffix(".png"))
        self.assertEqual(extract_file(other).status, "unsupported")

    def test_redirect_after_discovery(self):
        nested = self.root / "nested"
        nested.mkdir()
        (nested / "example.txt").touch()
        file, = scan_directory(self.root)
        outside = self.base / "moved"
        nested.rename(outside)
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(outside), str(nested))
        else:
            nested.symlink_to(outside, target_is_directory=True)
        self.assertEqual(extract_file(file).status, "unreadable")
