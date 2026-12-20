"""An unpacked CUDA 12 release (RELEASE.json "cuda": "12.8"): setup runs its CUDA 12 engines without --cuda, with a
strong warning on an RTX 50 card; a git checkout and the CUDA 13 release are as before.
    python tools/test_setup_release_cuda12.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup  # noqa: E402


class ReleaseCuda12(unittest.TestCase):
    def tree(self, d, cuda):
        if cuda:
            (Path(d) / setup.RELEASE_FILE).write_text(json.dumps({"cuda": cuda}))
        return mock.patch.object(setup, "ROOT", Path(d))

    def test_the_cuda_12_release(self):
        with tempfile.TemporaryDirectory() as d, self.tree(d, "12.8"):
            self.assertEqual(setup.release_cuda_major(), 12)
            tk, why = setup.cuda_choice([89])
            self.assertEqual(tk, 12)
            self.assertNotIn("WARNING", why)
            tk, why = setup.cuda_choice([120])
            self.assertEqual(tk, 12)
            self.assertIn("WARNING", why)                          # RTX 50: the strong warning
            self.assertEqual(setup.cuda_choice([89], cuda="13")[0], 13)   # --cuda still wins

    def test_no_runtime_search_in_the_oven(self):
        """A rebuild in the oven keeps an earlier build's release-stamped engines (DeepSeek's): no CUDA runtime is looked
        for there (the CUDA 12 oven has no CUDA 13 one, and RELEASE.json is not written yet)."""
        with mock.patch.object(setup, "RELEASE_BUILD", True), mock.patch.object(setup, "_RELEASE_DIRS", None), \
                mock.patch.object(setup, "pip_install", side_effect=AssertionError("pip in the oven")), \
                mock.patch.object(setup, "gpus", side_effect=AssertionError("a GPU looked for")):
            self.assertEqual(setup.release_cuda_dirs(True), [])

    def test_cuda_13_release_and_git_checkout_unchanged(self):
        for cuda in ("13.0", None):
            with tempfile.TemporaryDirectory() as d, self.tree(d, cuda):
                self.assertEqual(setup.release_cuda_major(), None if cuda is None else 13)
                self.assertEqual(setup.cuda_choice([89])[0], 13)


if __name__ == "__main__":
    unittest.main()
