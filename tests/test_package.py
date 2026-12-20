import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from package import BASE, DEFAULT, make_zip
from service.projects import CAMS, validate


class PackageTests(unittest.TestCase):
    def test_roundtrip(self):
        blob = make_zip(DEFAULT, "tree", "Test")
        self.assertEqual(blob, make_zip(DEFAULT, "tree", "Test"))
        meta = validate(blob)
        self.assertEqual(meta["format"], "winter-project-v2")
        self.assertEqual(meta["entry"], "agent.py:run")
        self.assertEqual(meta["cameras"], CAMS)
        self.assertEqual(meta["resources"], {"profile": "cpu-v1", "memory_mib": 3072})
        self.assertEqual(meta["weights"], [])
        with ZipFile(io.BytesIO(blob)) as z:
            self.assertEqual(set(z.namelist()), {"winter.json", "agent.py", "winter_geometry.py"})
            self.assertEqual(z.read("winter_geometry.py"), (BASE / "sdk/geometry.py").read_bytes())

    def test_multi_file(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "agent.py").write_text("raise RuntimeError('must not execute')")
            (path / "lib").mkdir()
            (path / "lib/data.txt").write_text("ok")
            (path / ".env").write_text("excluded")
            for task in ("tree", "ornaments", "snowmen"):
                meta = validate(make_zip(path, task, "Test"))
                self.assertIn("lib/data.txt", meta["files"])
                self.assertNotIn(".env", meta["files"])
            (path / "winter_geometry.py").touch()
            with self.assertRaises(ValueError):
                make_zip(path, "tree", "Test")
