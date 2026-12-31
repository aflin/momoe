"""The context sizes setup offers: up to each model's own trained length (momoe options --json, Rampart Studio's list).
python tools/test_setup_context.py   (the family table is checked against the model files found on this machine)"""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402

MODEL_DIRS = [d for d in (os.environ.get("MOMOE_TEST_MODELS"), "/usr/momoe-models", "/usr2/momoe-models",
                          str(ROOT / "models"), str(ROOT / "data" / "models")) if d and Path(d).is_dir()]


class Choices(unittest.TestCase):
    def test_up_to_the_trained_length(self):
        cs = setup.ggml_context_choices(setup.trained_context("qwen4"), 65536)
        self.assertEqual((cs[-1], 262144 in cs, 65536 in cs), (1048576, True, True))

    def test_never_past_it(self):
        cs = setup.ggml_context_choices(setup.trained_context("lfm25"), 32768)
        self.assertEqual(max(cs), 131072)

    def test_a_family_not_in_the_table_is_256k(self):
        self.assertEqual(setup.trained_context("no-such-family"), 262144)

    def test_a_file_wins(self):
        with unittest.mock.patch.object(setup, "model_context_limit", return_value=524288), \
                unittest.mock.patch.object(Path, "is_file", return_value=True):
            self.assertEqual(setup.trained_context("qwen4", "/x/own.gguf"), 524288)


class Table(unittest.TestCase):
    def test_the_table_matches_the_files_here(self):
        from gguf_reader import GGUFFile
        idx = {}
        for root in MODEL_DIRS:
            for dp, _dn, fn in os.walk(root):
                for f in fn:
                    if f.endswith(".gguf"):
                        idx.setdefault(f, os.path.join(dp, f))
        checked = 0
        for family, n in setup.TRAINED_CONTEXT.items():
            for q in setup.momoe_sizes(family):
                try:
                    name = setup.momoe_files(family, q)[0][1]
                except (KeyError, SystemExit, IndexError):
                    continue
                if name in idx:
                    md = GGUFFile(idx[name]).metadata
                    with self.subTest(family=family, file=name):
                        self.assertEqual(int(md[md["general.architecture"] + ".context_length"]), n)
                    checked += 1
                    break
        if not checked:
            self.skipTest("no model files on this machine")


if __name__ == "__main__":
    import unittest.mock  # noqa: F401
    unittest.main()
