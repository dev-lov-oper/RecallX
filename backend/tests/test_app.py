from unittest import TestCase

from backend.app.main import app


class AppTest(TestCase):
    def test_openapi_schema_identifies_recallx(self) -> None:
        self.assertEqual(app.openapi()["info"]["title"], "RecallX API")
