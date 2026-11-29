"""Setup's Inkling-2-Mini family: the pinned files, the version for the RAM, and the menu/flag wiring.  No GPU, no
downloads: python tools/test_setup_inkling.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup  # noqa: E402


class Inkling(unittest.TestCase):
    def test_every_version_has_a_pinned_file(self):
        fam = setup.INKLING_FAMILIES["inkling2"]
        for m in fam["models"]:
            size, sha = setup.INKLING_FILES[setup.inkling_file(m)]
            self.assertGreater(size, 8e9)
            self.assertEqual(len(sha), 64)
        self.assertIn(fam["default"], fam["models"])
        self.assertIn(setup.INKLING_REPO, setup.HF_REVISIONS)
        self.assertIn(setup.INKLING_VISION_REPO, setup.HF_REVISIONS)          # the picture reader, pinned too
        self.assertEqual(len(setup.INKLING_VISION_PIN[1]), 64)

    def test_recommended_version_by_ram(self):
        self.assertEqual(setup.inkling_recommend(64), "UD-IQ4_XS")
        self.assertEqual(setup.inkling_recommend(24), "UD-IQ4_XS")
        self.assertEqual(setup.inkling_recommend(16), "UD-IQ3_XXS")
        self.assertEqual(setup.inkling_recommend(12), "UD-Q2_K_XL")
        self.assertEqual(setup.inkling_recommend(8), "UD-Q2_K_XL")

    def test_drafting_is_opt_in(self):
        from unittest import mock
        import json, tempfile
        self.assertIn(setup.INKLING_DRAFTER_REPO, setup.HF_REVISIONS)
        self.assertEqual(setup.INKLING_DRAFTER_FILE, "dflash2.safetensors")
        self.assertEqual(len(setup.INKLING_DRAFTER_PIN[1]), 64)
        card, mac = {"index": 1}, {"metal": True}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "warn"):
            cfg = Path(d) / "strata-inkling.json"
            A = lambda draft, yes=True: mock.Mock(draft=draft, yes=yes)
            self.assertFalse(setup.inkling_drafting(A(None), card, [card], cfg))      # default: off
            self.assertTrue(setup.inkling_drafting(A("on"), card, [card], cfg))
            self.assertFalse(setup.inkling_drafting(A("on"), mac, [], cfg))           # a Mac: the engine refuses it
            cfg.write_text(json.dumps({"drafting": "dspark"}))                        # an earlier choice, kept by --yes
            self.assertTrue(setup.inkling_drafting(A(None), card, [card], cfg))
            self.assertFalse(setup.inkling_drafting(A("off"), card, [card], cfg))

    def test_flag_and_model_names(self):
        self.assertIn("UD-IQ4_XS", setup.model_choices())
        self.assertNotIn("inkling2", setup.FAMILIES)          # its own install path, not the Flash-Next one

    def test_sources_exist(self):
        for part in setup.INKLING_SOURCES:
            self.assertTrue((setup.ROOT / part).exists(), part)


if __name__ == "__main__":
    unittest.main()
