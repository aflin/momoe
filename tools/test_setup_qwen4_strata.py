"""Momoe: Qwen4-35B-A3B on a separate NVIDIA card runs Strata's engine at its shape (q4_lite, engine/momoe-q4) from
Unsloth's GGUF; --vision yes, or a GPU sharing the system's memory, keeps momoe-cuda.  No GPU, no build, no download:
python tools/test_setup_qwen4_strata.py"""
from __future__ import annotations

import contextlib
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402


class Qwen4Strata(unittest.TestCase):
    def run_setup(self, unified=False, **extra):
        written, built = {}, []
        a = mock.Mock(gpu=None, gpus=None, family="qwen4", model="UD-Q4_K_XL", context=None, host=None, api_key=None,
                      check=False, vision_tokens=None, gguf_dir=None, config_name=None, no_start=True, yes=True,
                      draft_vocab=None, models_dir="/m", helper_tier=False, layer_split=None, backend=None, vision=None,
                      kv=None, draft=None)
        for k, v in extra.items():
            setattr(a, k, v)
        card = [{"index": 0, "name": "RTX 4070 Ti", "vram_gb": 12.0, "arch": "89", "driver": "580", "unified": unified}]
        shape = lambda archs, *r, **k: built.append(archs) or Path("/r/engine") / setup.Q4_EXE
        pats = [("gpus", dict(return_value=card)), ("gpu_problem", dict(return_value=None)), ("WIN", False),
                ("ram_gb", dict(return_value=63.0)), ("say", {}), ("ok", {}), ("warn", {}), ("step", {}),
                ("find_nvcc", dict(return_value=("/nvcc", (13, 0)))), ("pip_install", {}), ("run", {}),
                ("stamp_ggml_build", {}), ("get_llama_cpp", dict(return_value="/l")),
                ("build_q4_engine", dict(side_effect=shape)),
                ("qwen4_strata_prepare", dict(side_effect=lambda f, p: (f.with_name("t40.gguf"), p / "prof.bin"))),
                ("momoe_vision", dict(return_value=None)), ("done", dict(return_value=True)),
                ("download", dict(side_effect=AssertionError("downloaded"))), ("verify_sha256", {}), ("check_shards", {}),
                ("name_config", dict(side_effect=lambda p, a: p)),
                ("write_setup_config", dict(side_effect=lambda p, c: written.update(c)))]
        with contextlib.ExitStack() as st:
            for name, kw in pats:
                st.enter_context(mock.patch.object(setup, name, kw) if not isinstance(kw, dict)
                                 else mock.patch.object(setup, name, **kw))
            st.enter_context(mock.patch.object(setup.sys, "platform", "linux"))
            st.enter_context(mock.patch.object(setup.Path, "exists", return_value=True))
            setup.momoe_setup(a, Path("/d"), 8080, "qwen4")
        return written, built

    def test_strata_engine_on_a_card(self):
        cfg, built = self.run_setup()
        self.assertEqual(built, [[89]])
        self.assertEqual(Path(cfg["exe"]).name, setup.Q4_EXE)
        a = cfg["args"]
        d = "/m/qwen4-35b-UD-Q4_K_XL/"
        self.assertEqual(a[a.index("--native") + 1], d + "t40.gguf")
        self.assertEqual(a[a.index("--ple-gguf") + 1], d + "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")
        for opt, v in (("--spec", "2"), ("--kv", "int8"), ("--prefill", "4096"), ("--expert-cache", "auto")):
            self.assertEqual(a[a.index(opt) + 1], v)
        self.assertNotIn("--vision", a)
        self.assertNotIn("vision", cfg)
        self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")

    def test_vision_keeps_momoe_cuda(self):
        cfg, built = self.run_setup(vision="yes")
        self.assertEqual(built, [])
        self.assertEqual(Path(cfg["exe"]).name, "momoe-cuda")

    def test_shared_memory_keeps_momoe_cuda(self):
        cfg, built = self.run_setup(unified=True)
        self.assertEqual(built, [])
        self.assertEqual(Path(cfg["exe"]).name, "momoe-cuda")


class OldQwen4Config(unittest.TestCase):
    PC = [{"index": 0, "name": "RTX 3060", "unified": False}, {"index": 1, "name": "RTX 4070 Ti", "unified": False}]
    SPARK = [{"index": 0, "name": "GB10", "unified": True}]

    def note(self, cfg, cards, platform="linux"):
        with mock.patch.object(setup.sys, "platform", platform):
            return setup.qwen4_old_engine_note(cfg, cards)

    def test_warned_on_a_pc(self):
        cfg = {"model_name": "qwen4-35b-a3b-ud-q4_k_xl", "exe": "/r/build-cuda/momoe-cuda", "gpu": 1,
               "setup_tag": "qwen4-35b-UD-Q4_K_XL"}
        n = self.note(cfg, self.PC)
        self.assertIn("./momoe setup --family qwen4 --model UD-Q4_K_XL", n)

    def test_not_warned(self):
        old = {"model_name": "qwen4-35b-a3b-ud-q4_k_xl", "exe": "/r/build-cuda/momoe-cuda"}
        self.assertIsNone(self.note(old, self.SPARK))                                    # the Spark keeps momoe-cuda
        self.assertIsNone(self.note({**old, "vision": {"mmproj": "x"}}, self.PC))        # pictures keep momoe-cuda
        self.assertIsNone(self.note(old, self.PC, platform="darwin"))                     # a Mac: momoe-metal anyway
        self.assertIsNone(self.note({**old, "exe": "/r/engine/momoe-q4"}, self.PC))      # already on its engine
        self.assertIsNone(self.note({**old, "model_name": "flint-40b-a2.5b-ud-iq3_xxs"}, self.PC))


class OneCard(unittest.TestCase):
    def test_no_two_card_offer(self):                 # measured slower split across two cards
        cfg = {"exe": "/r/engine/" + setup.Q4_EXE, "args": [], "gpu": 1}
        two = [{"index": 0, "name": "RTX 3060", "vram_gb": 12.0, "arch": "86", "unified": False},
               {"index": 1, "name": "RTX 4070 Ti", "vram_gb": 12.0, "arch": "89", "unified": False}]
        with mock.patch.object(setup, "gpus", return_value=two), mock.patch.object(setup, "say"), \
                mock.patch.object(setup, "ok"), mock.patch.object(setup, "write_config"):
            got = setup.offer_together(Path("/c/qwen4-35b-ud-q4_k_xl.json"), dict(cfg), yes=True)
        self.assertEqual(got, cfg)


if __name__ == "__main__":
    unittest.main()
