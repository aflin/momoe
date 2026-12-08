"""Momoe: another install's model files (setup's data_folder / other_installs).  On Linux and macOS they are used where
they are, never moved, and the momoe* folders beside this one are not looked at (a git clone or worktree beside the
main install is not an old copy; setup run in a test clone took the main install's models before).  On Windows (a
new version unzipped beside the old one) both work as upstream Strata's.  The data folder chosen before (--data-dir)
still moves.  No GPU, no downloads: python tools/test_setup_installs.py"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup  # noqa: E402


def install(base: Path, name: str, model: str | None = None) -> Path:
    d = base / name
    (d / "models").mkdir(parents=True)
    (d / "setup.py").write_text("")
    if model:
        (d / "models" / model).mkdir()
        (d / "models" / model / "m.gguf").write_bytes(b"x")
    return d.resolve()


class Installs(unittest.TestCase):
    def run_data_folder(self, win: bool, settings: dict, root: Path, requested=None):
        with mock.patch.object(setup, "WIN", win), mock.patch.object(setup, "ROOT", root), \
                mock.patch.object(setup, "load_settings", return_value=settings), \
                mock.patch.object(setup, "save_settings"), mock.patch.object(setup, "ok"), \
                mock.patch.object(setup, "warn"), mock.patch.object(setup, "say"):
            return setup.data_folder(requested)

    def test_linux_uses_another_install_in_place(self):
        with tempfile.TemporaryDirectory() as d:
            main = install(Path(d), "momoe", "qwen4")
            clone = install(Path(d), "momoe-test")
            # setup run in the test clone: the main install is on the list
            dest, elsewhere = self.run_data_folder(False, {"installs": [str(main)]}, clone)
            self.assertEqual(dest, clone)
            self.assertIn(main, elsewhere)                               # found, used where it is
            self.assertTrue((main / "models" / "qwen4" / "m.gguf").exists())
            self.assertFalse((clone / "models" / "qwen4").exists())      # not moved

    def test_linux_ignores_folders_beside_it(self):
        with tempfile.TemporaryDirectory() as d:
            main = install(Path(d), "momoe")
            install(Path(d), "momoe-sync27-wt", "qwen4")                 # a worktree beside it, not on the list
            with mock.patch.object(setup, "WIN", False), mock.patch.object(setup, "ROOT", main):
                self.assertEqual(setup.other_installs({"installs": []}), [])

    def test_windows_still_takes_an_old_copy(self):
        with tempfile.TemporaryDirectory() as d:
            old = install(Path(d), "momoe-main", "qwen4")
            new = install(Path(d), "momoe-main (1)")
            with mock.patch.object(setup, "WIN", True), mock.patch.object(setup, "ROOT", new):
                self.assertIn(old, setup.other_installs({"installs": []}))
            with mock.patch.object(setup, "same_drive", return_value=True):
                dest, _ = self.run_data_folder(True, {"installs": [str(old)]}, new)
            self.assertTrue((new / "models" / "qwen4" / "m.gguf").exists())   # moved in, as upstream does
            self.assertFalse((old / "models" / "qwen4").exists())

    def test_a_new_data_folder_still_takes_the_old_one(self):
        with tempfile.TemporaryDirectory() as d:          # --data-dir to a new place: the one chosen before moves in
            main = install(Path(d), "momoe")
            before, new = Path(d) / "old-data", Path(d) / "new-data"
            (before / "models" / "qwen4").mkdir(parents=True)
            (before / "models" / "qwen4" / "m.gguf").write_bytes(b"x")
            with mock.patch.object(setup, "same_drive", return_value=True):
                dest, _ = self.run_data_folder(False, {"installs": [], "data_dir": str(before)}, main, str(new))
            self.assertEqual(dest, new.resolve())
            self.assertTrue((new / "models" / "qwen4" / "m.gguf").exists())
            self.assertFalse((before / "models" / "qwen4").exists())

if __name__ == "__main__":
    unittest.main()
