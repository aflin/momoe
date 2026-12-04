"""Setup writes "restore_thinking" into every config: false unless --restore-thinking on, a value already there kept;
an installed config gets it when it starts (upgrade_config); rerun_args gives the options to set a config's model up
again.  No GPU or download.  Run: python tools/test_setup_restore_thinking.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup  # noqa: E402


class RestoreThinkingKey(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        setup._restore_thinking = None

    def tearDown(self):
        setup._restore_thinking = None

    def write(self, cfg, old=None):
        p = self.dir / "m.json"
        if old is not None:
            p.write_text(json.dumps(old))
        setup.write_setup_config(p, dict(cfg))
        return json.loads(p.read_text())

    def test_default_false(self):
        self.assertIs(self.write({"model_name": "x"})["restore_thinking"], False)

    def test_option(self):
        setup._restore_thinking = True
        self.assertIs(self.write({"model_name": "x"}, old={"restore_thinking": False})["restore_thinking"], True)
        setup._restore_thinking = False
        self.assertIs(self.write({"model_name": "x"}, old={"restore_thinking": True})["restore_thinking"], False)

    def test_kept(self):                               # set by hand, setup run again without the option: kept
        self.assertIs(self.write({"model_name": "x"}, old={"restore_thinking": True})["restore_thinking"], True)

    def test_installed_config(self):                   # what --update does to an installed config
        c = {"exe": "x", "args": []}
        self.assertTrue(setup.restore_thinking_key(c))
        self.assertIs(c["restore_thinking"], False)
        self.assertFalse(setup.restore_thinking_key(c))  # already there: unchanged
        c["restore_thinking"] = True
        self.assertFalse(setup.restore_thinking_key(c))
        self.assertIs(c["restore_thinking"], True)

    def test_not_listed_as_kept(self):                 # setup's own key: not "kept from your earlier ..."
        self.assertNotIn("restore_thinking", setup.carry_over({"restore_thinking": True}, {}))

    def test_rerun_args(self):
        p = self.dir / "qwen4-128.json"
        p.write_text(json.dumps({"setup_tag": "qwen4-35b-UD-IQ3_XXS", "args": ["--ctx", "131072"]}))
        self.assertEqual(setup.rerun_args(p), ["--family", "qwen4", "--model", "UD-IQ3_XXS", "--config-name",
                                               "qwen4-128", "--context", "131072"])
        p = self.dir / "strata-ornith15-iq4_xs.json"
        p.write_text("{}")
        self.assertEqual(setup.rerun_args(p)[:4], ["--family", "ornith", "--model", "IQ4_XS"])
        p = self.dir / "mine.json"
        p.write_text(json.dumps({"setup_tag": "qwen4-35b-UD-IQ3_XXS", "byo": {"base": "qwen4"}}))
        self.assertEqual(setup.rerun_args(p), [])


if __name__ == "__main__":
    unittest.main()
