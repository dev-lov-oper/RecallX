from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.scanner import scan_directory, scan_file


class SecurityAuditTest(TestCase):
    def test_sensitive_files_and_venv_directories_are_excluded(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sensitive_paths = [
                ".env",
                ".env.local",
                "secrets.txt",
                "prod_secret.md",
                "db_credentials.txt",
                "api_key.md",
                "id_rsa.txt",
                "server.key",
                "cert.pem",
                "vault.kdbx",
                "terraform.tfstate.backup",
                "venv/helper.py",
                "site-packages/mod.py",
            ]
            for rel in sensitive_paths:
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("SECRET_VALUE=12345", encoding="utf-8")

            legit = [
                "notes.md",
                "src/password_reset.py",
            ]
            for rel in legit:
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("def reset(): return True\n", encoding="utf-8")

            discovered = {f.relative_path.as_posix() for f in scan_directory(root)}
            self.assertEqual(discovered, {"notes.md", "src/password_reset.py"})

            for rel in sensitive_paths:
                self.assertIsNone(scan_file(root, root / rel), f"Expected {rel} to be excluded")

    def test_backend_api_rejects_traversal_relative_paths_and_invalid_job_ids(self):
        with TemporaryDirectory() as tmp:
            data_dir = Path(tmp).resolve() / "data"
            with TestClient(create_app(data_dir=data_dir, enable_watcher=False)) as client:
                for endpoint in ("/projects/index", "/projects/index/async"):
                    for bad_path in ("relative/dir", "../escape", "C:relative"):
                        resp = client.post(endpoint, json={"path": bad_path})
                        self.assertEqual(resp.status_code, 422, f"{endpoint} accepted {bad_path}")

                self.assertEqual(client.get("/projects/index/jobs/bad$id!").status_code, 422)
                self.assertEqual(client.get("/files/..%5Csecret").status_code, 422)
                self.assertEqual(client.get("/files/%20").status_code, 422)

    def test_main_enforces_local_only_models(self):
        with TemporaryDirectory() as tmp:
            data_dir = Path(tmp).resolve() / "data"
            with (
                patch("backend.app.main.TextEmbedder") as text_cls,
                patch("backend.app.main.ClipEmbedder") as clip_cls,
            ):
                with TestClient(create_app(data_dir=data_dir, enable_watcher=False)) as client:
                    # Trigger lazy encoder getters via search/visual endpoints
                    client.post("/search", json={"query": "hello"})
                    client.post("/search/images", json={"query": "hello"})
                    if text_cls.called:
                        self.assertEqual(text_cls.call_args.kwargs.get("local_files_only"), True)
                    if clip_cls.called:
                        self.assertEqual(clip_cls.call_args.kwargs.get("local_files_only"), True)
