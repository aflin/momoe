"""setup.source_hash leaves Python's caches out: running engine-q4's tools (Qwen4's preparation) wrote __pycache__ into
engine-q4/tools, and the next start compiled engine-q4 again.  python tools/test_setup_source_hash.py"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup  # noqa: E402


class SourceHash(unittest.TestCase):
    def test_python_caches_do_not_count(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "ROOT", Path(d)):
            (Path(d) / "eng" / "tools").mkdir(parents=True)
            (Path(d) / "eng" / "a.cu").write_text("x")
            (Path(d) / "eng" / "tools" / "t.py").write_text("y")
            before = setup.source_hash(("eng",))
            (Path(d) / "eng" / "tools" / "__pycache__").mkdir()
            (Path(d) / "eng" / "tools" / "__pycache__" / "t.cpython-312.pyc").write_bytes(b"\0\1")
            (Path(d) / "eng" / "stray.pyc").write_bytes(b"\0")
            self.assertEqual(setup.source_hash(("eng",)), before)
            (Path(d) / "eng" / "a.cu").write_text("changed")            # a real change still counts
            self.assertNotEqual(setup.source_hash(("eng",)), before)


if __name__ == "__main__":
    unittest.main()
