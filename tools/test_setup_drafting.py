"""tools/test_setup_drafting.py - Momoe: the drafting setup installs where the GPU shares the memory (the DGX Spark):
Qwen4-35B-A3B's MTP file with copy drafting, Qwen3.8-Flash-Next (Unsloth's, ISTA's GSQ-RCO and Swift 1.5) with the
DFlash 2 drafter and copy drafting (not the Coder: not measured);
--draft off leaves them out; their files pinned (size, SHA-256)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

SPARK = [{"index": 0, "name": "NVIDIA GB10", "vram_gb": 119.7, "arch": "121", "driver": "580", "unified": True}]


def run_setup(family, **extra):
    written = {}
    a = mock.Mock(gpu=None, gpus=None, family=family, model=None, context=None, host=None, api_key=None,
                  check=False, vision_tokens=None, gguf_dir=None, config_name=None, no_start=True, yes=True,
                  draft_vocab=None, models_dir="/m", helper_tier=False, layer_split=None, backend=None, vision="no",
                  kv=None, draft=None, draft_file=None)
    for k, v in extra.items():
        setattr(a, k, v)
    with mock.patch.object(setup, "gpus", return_value=SPARK), mock.patch.object(setup, "gpu_problem", return_value=None), \
            mock.patch.object(setup, "WIN", False), mock.patch.object(setup.sys, "platform", "linux"), \
            mock.patch.object(setup, "ram_gb", return_value=121.0), mock.patch.object(setup, "say"), \
            mock.patch.object(setup, "ok"), mock.patch.object(setup, "warn"), mock.patch.object(setup, "step"), \
            mock.patch.object(setup, "find_nvcc", return_value=("/nvcc", (13, 0))), \
            mock.patch.object(setup, "pip_install"), mock.patch.object(setup, "run"), \
            mock.patch.object(setup, "stamp_ggml_build"), \
            mock.patch.object(setup.Path, "exists", return_value=True), mock.patch.object(setup, "done", return_value=True), \
            mock.patch.object(setup, "download", side_effect=AssertionError("downloaded")), \
            mock.patch.object(setup, "verify_sha256"), mock.patch.object(setup, "check_shards"), \
            mock.patch.object(setup, "name_config", side_effect=lambda p, a: p), \
            mock.patch.object(setup, "write_setup_config", side_effect=lambda p, c: written.update(c)):
        setup.momoe_setup(a, Path("/d"), 8080, family)
    return written["args"]


class Drafting(unittest.TestCase):
    def test_files_pinned(self):
        self.assertEqual(setup.EXTRA_FILES[setup.QWEN4_MTP_FILE][:2], ("unsloth/Qwen4-35B-A3B-GGUF", 2006805984))
        self.assertEqual(setup.EXTRA_FILES[setup.FN_DFLASH_FILE][:2], ("incoai/Qwen3.8-Flash-Next-DFlash2-GGUF", 362124704))

    def test_qwen4_on_the_spark(self):
        a = run_setup("qwen4")
        self.assertEqual(a[a.index("--mtp") + 1], "1")
        self.assertTrue(a[a.index("--mtp-gguf") + 1].endswith(setup.QWEN4_MTP_FILE))
        self.assertEqual(a[a.index("--lookup") + 1], "64")
        self.assertEqual(a[a.index("--lookup-min") + 1], "12")
        a = run_setup("qwen4", draft="off")
        for flag in ("--mtp", "--mtp-gguf", "--lookup"):
            self.assertNotIn(flag, a)

    def test_flash_next_on_the_spark(self):
        a = run_setup("unsloth")
        self.assertTrue(a[a.index("--dflash") + 1].endswith(setup.FN_DFLASH_FILE))
        self.assertEqual(a[a.index("--dflash-draft") + 1], "7")
        self.assertEqual(a[a.index("--dflash-pmin") + 1], "0.5")
        self.assertIn("--lookup", a)
        self.assertNotIn("--mtp", a)
        a = run_setup("unsloth", draft="off")
        for flag in ("--dflash", "--lookup"):
            self.assertNotIn(flag, a)


    def test_gsq_rco_flash_next_and_swift_on_the_spark(self):
        for fam in ("qwen", "swift"):
            a = run_setup(fam, model="IQ3_XXS")
            self.assertTrue(a[a.index("--dflash") + 1].endswith(setup.FN_DFLASH_FILE), fam)
            self.assertEqual(a[a.index("--dflash-draft") + 1], "7")
            self.assertEqual(a[a.index("--lookup") + 1], "64")
            a = run_setup(fam, model="IQ3_XXS", draft="off")
            for flag in ("--dflash", "--lookup"):
                self.assertNotIn(flag, a)

    def test_the_coder_is_left_as_it_was(self):
        a = run_setup("coder", model="IQ1_M")
        for flag in ("--dflash", "--lookup"):
            self.assertNotIn(flag, a)


if __name__ == "__main__":
    unittest.main()
