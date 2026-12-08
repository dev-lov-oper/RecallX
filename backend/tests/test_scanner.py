import os
import tempfile
from pathlib import Path
from unittest import TestCase

from backend.app.scanner import scan_directory


class ScannerTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "selected"
        self.root.mkdir()

    def write(self, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
        return path

    def test_recursive_metadata_and_exclusions(self):
        source = self.write("src/nested/app.PY")
        self.write("notes.md")
        for folder in (".hidden", ".git", ".venv", "node_modules", "build", "dist"):
            self.write(f"src/{folder}/nested/ignored.txt")
        for name in (".env", ".hidden.md", "archive.zip", "credentials.txt", "id_rsa.py"):
            self.write(name)
        (self.base / "outside.txt").touch()
        notes, code = scan_directory(self.root)
        self.assertEqual(notes.relative_path, Path("notes.md"))
        self.assertEqual(notes.kind, "text")
        self.assertEqual(code.path, source)
        self.assertEqual(code.relative_path, Path("src/nested/app.PY"))
        self.assertEqual((code.kind, code.extension, code.size_bytes), ("source", ".py", 4))
        self.assertEqual(code.modified_ns, source.stat().st_mtime_ns)

    def test_scans_supported_images(self):
        for name in ("shot.PNG", "photo.jpg", "scan.jpeg", "diagram.webp", "archive.zip"):
            self.write(name)
        scanned = scan_directory(self.root)
        self.assertEqual(
            [(item.relative_path.as_posix(), item.kind, item.extension) for item in scanned],
            [
                ("diagram.webp", "image", ".webp"),
                ("photo.jpg", "image", ".jpg"),
                ("scan.jpeg", "image", ".jpeg"),
                ("shot.PNG", "image", ".png"),
            ],
        )

    def test_root_validation(self):
        self.assertEqual(scan_directory(self.root), [])
        for path in (Path("."), self.root / "..", self.root / ".git"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                scan_directory(path)
        with self.assertRaises(FileNotFoundError):
            scan_directory(self.root / "missing")
        with self.assertRaises(NotADirectoryError):
            scan_directory(self.write("file.txt"))

    def test_redirected_directory_and_redirected_ancestor(self):
        outside = self.base / "outside"
        nested = outside / "nested"
        nested.mkdir(parents=True)
        (nested / "private.txt").touch()
        link = self.root / "redirect"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(outside), str(link))
        else:
            link.symlink_to(outside, target_is_directory=True)
        self.assertEqual(scan_directory(self.root), [])
        for path in (link, link / "nested"):
            with self.subTest(path=path), self.assertRaises(OSError):
                scan_directory(path)
