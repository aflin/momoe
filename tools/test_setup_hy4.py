"""tools/test_setup_hy4.py - Momoe: Hy4-flash on the ggml engine (GGML_FAMILIES["hy4flash"], momoe_setup): Project
Maya's four sizes pinned (each its model file and the one FP8 Engram table), the server's family (arch), the card's
sampling, no drafting yet, the `hy_v4` pre-tokenizer (DeepSeek-3's), the GGUF reader's FP8 size (the shard check), and
the Hy4 dialect (serve/hy4_dialect.py: its tags read as GLM-5's, its reasoning levels)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
import strata_tokenizer  # noqa: E402

FAM = setup.GGML_FAMILIES["hy4flash"]


class Hy4Family(unittest.TestCase):
    def test_the_sizes_pinned(self):
        self.assertTrue(FAM["hf"].endswith("/resolve/" + setup.HF_REVISIONS["peasantsmith/Hy4-Flash-Maya-GGUF"] + "/"))
        self.assertEqual(list(FAM["models"]), ["Maya-XS", "Maya-S", "Maya-M", "Maya-L"])
        for q in FAM["models"]:
            model, table = setup.ggml_parts(FAM, q)
            self.assertTrue(model[0].startswith(q + "/Hy4-Flash-" + q + "-") and model[0].endswith("-00001-of-00002.gguf"))
            self.assertEqual(table[1], model[1].replace("-00001-", "-00002-"))
            self.assertEqual((table[2], table[3]), setup.HY4_TABLE[1:])     # the same table for every size
        self.assertEqual(setup.ggml_parts(FAM, "Maya-XS")[0][2], 44786173984)

    def test_the_servers_family_and_sampling(self):
        self.assertEqual(FAM["arch"], "hy_v4_flash")
        self.assertEqual(setup.BYO_BASE["hy_v4_flash"], "hy4flash")
        self.assertEqual(setup.recommended_sampling("hy4-flash-maya-xs"), {"temperature": 0.9, "top_p": 1.0})
        self.assertIn("hy4flash", setup.MOMOE_MENU)

    def test_drafting(self):
        self.assertEqual(FAM["draft_args"], ["--mtp", "2"])          # the Spark: two drafts (measured 2026-12-05)
        self.assertEqual(FAM["mac_draft_args"], ["--mtp", "1"])      # a Mac: one (two not measured there)
        self.assertTrue(FAM["draft_opt_in"] and FAM["drafter_unified_only"])
        name, sub, flag, gib = FAM["drafter"]
        self.assertEqual((name, flag), (setup.HY4_MTP_FILE, "--mtp-gguf"))
        self.assertEqual(setup.EXTRA_FILES[name][0], "AngelSlim/Hy4-flash-GGUF")
        self.assertIn("AngelSlim/Hy4-flash-GGUF", setup.HF_REVISIONS)
        a = self.run_setup(draft="on")["args"]         # a separate card: not offered (measured on the Spark only)
        self.assertNotIn("--mtp", a)
        self.assertNotIn("--mtp-gguf", a)
        spark = [{"index": 0, "name": "NVIDIA GB10", "vram_gb": 119.7, "arch": "121", "driver": "580", "unified": True}]
        a = self.run_setup(draft="on", card=spark, ram=121.0)["args"]
        self.assertEqual(a[a.index("--mtp") + 1], "2")
        self.assertIn("--mtp-gguf", a)

    def run_setup(self, card=None, ram=63.0, **extra):
        written = {}
        a = mock.Mock(gpu=None, gpus=None, family="hy4flash", model=None, context=None, host=None, api_key=None,
                      check=False, vision_tokens=None, gguf_dir=None, config_name=None, no_start=True, yes=True,
                      draft_vocab=None, models_dir="/m", helper_tier=False, layer_split=None, backend=None, vision=None,
                      kv=None, draft=None)
        for k, v in extra.items():
            setattr(a, k, v)
        card = card or [{"index": 0, "name": "RTX 4070 Ti", "vram_gb": 12.0, "arch": "89", "driver": "580", "unified": False}]
        with mock.patch.object(setup, "gpus", return_value=card), mock.patch.object(setup, "gpu_problem", return_value=None), \
                mock.patch.object(setup, "WIN", False), mock.patch.object(setup.sys, "platform", "linux"), \
                mock.patch.object(setup, "ram_gb", return_value=ram), mock.patch.object(setup, "say"), \
                mock.patch.object(setup, "ok"), mock.patch.object(setup, "warn"), mock.patch.object(setup, "step"), \
                mock.patch.object(setup, "find_nvcc", return_value=("/nvcc", (13, 0))), \
                mock.patch.object(setup, "pip_install"), mock.patch.object(setup, "run"), \
                mock.patch.object(setup, "stamp_ggml_build"), \
                mock.patch.object(setup.Path, "exists", return_value=True), mock.patch.object(setup, "done", return_value=True), \
                mock.patch.object(setup, "download", side_effect=AssertionError("downloaded")), \
                mock.patch.object(setup, "verify_sha256"), mock.patch.object(setup, "check_shards"), \
                mock.patch.object(setup, "name_config", side_effect=lambda p, a: p), \
                mock.patch.object(setup, "write_setup_config", side_effect=lambda p, c: written.update(c)):
            setup.momoe_setup(a, Path("/d"), 8080, "hy4flash")
        return written

    def test_the_config(self):
        cfg = self.run_setup()
        a = cfg["args"]
        self.assertEqual(a[a.index("-m") + 1], "/m/hy4flash-Maya-XS/Hy4-Flash-Maya-XS-IQ2_XXS-00001-of-00002.gguf")
        self.assertEqual(a[a.index("--ctx") + 1], "32768")
        self.assertEqual(a[a.index("--chunk") + 1], "4096")
        self.assertNotIn("--mtp", a)
        self.assertEqual(cfg["arch"], "hy_v4_flash")


class Hy4Sizes(unittest.TestCase):
    def test_the_rule(self):
        self.assertEqual(setup.SIZE_RULES["hy4flash"], "hy4_size")
        self.assertEqual(setup.hy4_size(121, True, 0.0), "Maya-M")           # the Spark
        self.assertEqual(setup.hy4_size(64, True, 0.0), "Maya-XS")
        self.assertEqual(setup.hy4_size(63, False, 12.0), "Maya-XS")


class Hy4MacPool(unittest.TestCase):
    """Its margin where every expert would just fit: a 64 GB Mac gets a pool (~38 GiB of Metal), larger ones none."""

    def cap(self, ram):
        raw = setup.mac_pool_gib(ram, 1e9, 6.0, 0.0, 1.0, 0.0) - FAM["mac_margin_full_gib"]
        return setup.mac_pool_gib(ram, 35.7, 6.0, 0.0, 1.0, 0.0) is None and (max(3, raw) if raw < 35.7 else None)

    def test_the_cap(self):
        self.assertEqual(FAM["mac_margin_full_gib"], 8)
        self.assertEqual(self.cap(64), 30)
        self.assertIsNone(self.cap(96))
        self.assertIsNone(self.cap(128))


class Hy4Files(unittest.TestCase):
    def test_the_tokenizer(self):
        self.assertEqual(strata_tokenizer.PRE_ALIASES["hy_v4"], "deepseek3")

    def test_fp8_rows_are_one_byte(self):
        from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES
        self.assertEqual(GGML_TYPES[43], "F8_E4M3")
        self.assertEqual(BLOCK_GEOMETRY["F8_E4M3"], (1, 1))


class Hy4Dialect(unittest.TestCase):
    def test_tags_streamed(self):
        from serve.hy4_dialect import HyTagTranslator
        text = ("<think:opensource>plan</think:opensource>Sure.<tool_calls:opensource><tool_call:opensource>get_weather"
                "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource>"
                "</tool_call:opensource></tool_calls:opensource>")
        t = HyTagTranslator()
        out = "".join(t.feed(ch) for ch in text) + t.flush()
        self.assertEqual(out, "<think>plan</think>Sure.<tool_call>get_weather<arg_key>city</arg_key>"
                              "<arg_value>Paris</arg_value></tool_call>")

    def test_other_angles_pass(self):
        from serve.hy4_dialect import HyTagTranslator
        t = HyTagTranslator()
        self.assertEqual(t.feed("a < b <tool"), "a < b ")      # "<tool" may still become a tag: held
        self.assertEqual(t.feed("s> c"), "<tools> c")
        self.assertEqual(t.flush(), "")

    def test_a_call_parsed(self):
        from serve.hy4_dialect import HyOutputParser
        tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
        p = HyOutputParser(thinking=True, tools=tools, stream_tools=True)   # (the server's form of the tools)
        evs = []
        for ch in ("think</think:opensource>Sure.<tool_calls:opensource><tool_call:opensource>get_weather"
                   "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource>"
                   "</tool_call:opensource></tool_calls:opensource>"):
            evs += p.feed(ch)
        evs += p.finish("stop")
        calls = [e for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual((calls[0].call.name, calls[0].call.arguments), ("get_weather", {"city": "Paris"}))
        self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning").strip(), "think")

    def test_levels(self):
        from serve.hy4_dialect import template_kwargs, to_hy_force
        self.assertEqual(template_kwargs({"enable_thinking": False}), {"reasoning_effort": "no_think"})
        self.assertEqual(template_kwargs({"reasoning_effort": "low"}), {"reasoning_effort": "high"})
        self.assertEqual(template_kwargs({"reasoning_effort": "xhigh"}), {"reasoning_effort": "max"})
        self.assertEqual(template_kwargs({}), {"reasoning_effort": "high"})
        self.assertEqual(to_hy_force("<tool_call>\n<function=get_weather>\n"),
                         "<tool_calls:opensource><tool_call:opensource>get_weather")


if __name__ == "__main__":
    unittest.main()
