"""tools/test_setup_gigachat4.py - Momoe: GigaChat4-37B-A4B on the ggml engine (GGML_FAMILIES["gigachat4"], momoe_setup):
each size pinned with its file's size and SHA-256 at the pinned revision (one file in a folder each), the family in the
menu and the server's family (arch), no drafting yet, its `gigachat4` pre-tokenizer, and its tool calls (｜GCML｜, read
by serve/dsml.py)."""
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

FAM = setup.GGML_FAMILIES["gigachat4"]


class GigaChat4Family(unittest.TestCase):
    def test_the_sizes_pinned(self):
        self.assertTrue(FAM["hf"].endswith("/resolve/" + setup.HF_REVISIONS["ai-sage/GigaChat4-37B-A4B-GGUF"] + "/"))
        sizes = {"Q4_K_M": 23253070016, "Q6_K": 31483633856, "Q8_0": 40737835200}
        self.assertEqual(set(FAM["models"]), set(sizes))
        for q, n in sizes.items():
            (path, local, size, sha), = setup.ggml_parts(FAM, q)
            self.assertEqual(path, f"GigaChat4-37B-A4B-{q}/GigaChat4-37B-A4B-{q}.gguf")
            self.assertEqual(local, f"GigaChat4-37B-A4B-{q}.gguf")
            self.assertEqual(size, n)
            self.assertEqual(len(sha), 64)

    def test_the_servers_family(self):
        self.assertEqual(FAM["arch"], "gigachat4")
        self.assertEqual(setup.BYO_BASE["gigachat4"], "gigachat4")
        self.assertIn("gigachat4", setup.BYO_ARCHS)

    def test_in_the_menu(self):
        self.assertIn("gigachat4", setup.MOMOE_MENU)

    def test_the_license_said(self):
        self.assertIn("Noncommercial", FAM["license"])
        self.assertIn("non-commercial", FAM["about"])

    def test_drafting_is_opt_in(self):
        self.assertEqual(FAM["draft_args"], ["--mtp", "1"])
        self.assertTrue(FAM["draft_opt_in"])
        self.assertNotIn("--mtp", self.run_setup(draft=None)["args"])          # (setup's rules: never by default)
        a = self.run_setup(draft="on")["args"]
        self.assertEqual(a[a.index("--mtp") + 1], "1")

    def run_setup(self, **extra):
        """momoe_setup up to the config on a 12 GB card (no build, no download): the config it would write."""
        written = {}
        a = mock.Mock(gpu=None, gpus=None, family="gigachat4", model=None, context=None, host=None, api_key=None,
                      check=False, vision_tokens=None, gguf_dir=None, config_name=None, no_start=True, yes=True,
                      draft_vocab=None, models_dir="/m", helper_tier=False, layer_split=None, backend=None, vision=None,
                      kv=None)
        for k, v in extra.items():
            setattr(a, k, v)
        card = [{"index": 0, "name": "RTX 4070 Ti", "vram_gb": 12.0, "arch": "89", "driver": "580", "unified": False}]
        with mock.patch.object(setup, "gpus", return_value=card), mock.patch.object(setup, "gpu_problem", return_value=None), \
                mock.patch.object(setup, "WIN", False), mock.patch.object(setup.sys, "platform", "linux"), \
                mock.patch.object(setup, "ram_gb", return_value=63.0), mock.patch.object(setup, "say"), \
                mock.patch.object(setup, "ok"), mock.patch.object(setup, "warn"), mock.patch.object(setup, "step"), \
                mock.patch.object(setup, "find_nvcc", return_value=("/nvcc", (13, 0))), \
                mock.patch.object(setup, "pip_install"), mock.patch.object(setup, "run"), \
                mock.patch.object(setup, "stamp_ggml_build"), \
                mock.patch.object(setup.Path, "exists", return_value=True), mock.patch.object(setup, "done", return_value=True), \
                mock.patch.object(setup, "download", side_effect=AssertionError("downloaded")), \
                mock.patch.object(setup, "verify_sha256"), mock.patch.object(setup, "check_shards"), \
                mock.patch.object(setup, "name_config", side_effect=lambda p, a: p), \
                mock.patch.object(setup, "write_setup_config", side_effect=lambda p, c: written.update(c)):
            setup.momoe_setup(a, Path("/d"), 8080, "gigachat4")
        return written

    def test_the_config(self):
        cfg = self.run_setup()
        a = cfg["args"]
        self.assertEqual(a[a.index("-m") + 1], "/m/gigachat4-Q4_K_M/GigaChat4-37B-A4B-Q4_K_M.gguf")
        self.assertEqual(a[a.index("--ctx") + 1], "65536")
        self.assertEqual(a[a.index("--chunk") + 1], "4096")
        self.assertNotIn("--mtp", a)                    # (drafting: --draft on only)
        self.assertNotIn("--draft-vocab", a)
        self.assertEqual(cfg["arch"], "gigachat4")
        self.assertEqual(cfg["model_name"], "gigachat4-37b-a4b-q4_k_m")


class GigaChat4Sizes(unittest.TestCase):
    def test_the_rule(self):
        self.assertEqual(setup.SIZE_RULES["gigachat4"], "gigachat4_size")
        self.assertEqual(setup.gigachat4_size(121, True, 0.0), "Q8_0")       # the Spark
        self.assertEqual(setup.gigachat4_size(64, True, 0.0), "Q4_K_M")      # the M1 Ultra
        self.assertEqual(setup.gigachat4_size(128, False, 12.0), "Q4_K_M")   # a 12 GB card, however much RAM

    def test_the_menu(self):
        a = mock.Mock(model=None, yes=False)
        with mock.patch.object(setup.sys.stdin, "isatty", return_value=True), mock.patch.object(setup, "say") as say, \
                mock.patch.object(setup, "ask", return_value="2") as ask:
            self.assertEqual(setup.ask_momoe_size(a, "gigachat4", "Q4_K_M", 63.0), "Q6_K")
        self.assertEqual(ask.call_args[0][2], "1")                           # setup's choice pre-selected
        listed = " ".join(str(c[0][0]) for c in say.call_args_list if c[0])
        self.assertIn("download 31.5 GB", listed)
        for a in (mock.Mock(model="Q8_0", yes=False), mock.Mock(model=None, yes=True)):   # --model, --yes: no question
            with mock.patch.object(setup.sys.stdin, "isatty", return_value=True), \
                    mock.patch.object(setup, "ask", side_effect=AssertionError("asked")):
                self.assertEqual(setup.ask_momoe_size(a, "gigachat4", "Q4_K_M", 63.0), "Q4_K_M")


class GigaChat4Tokenizer(unittest.TestCase):
    """llama.cpp's PR: LLAMA_VOCAB_PRE_TYPE_GIGACHAT4 is the o200k pattern, without ignore_merges, a bos added (the pack
    and the template gave llama.cpp's tokens for four prompts, 36-9,901 tokens)."""

    def test_the_pattern(self):
        self.assertIs(strata_tokenizer.PRE_PATTERNS["gigachat4"], strata_tokenizer.O200K_PATTERN)
        self.assertNotIn("gigachat4", strata_tokenizer.IGNORE_MERGES)
        self.assertIn("gigachat4", strata_tokenizer.ADD_BOS)


class GigaChat4Calls(unittest.TestCase):
    """Its chat template's call block (render_gcml_*): DSML's, the ｜GCML｜ marker, no space after it."""

    def test_a_streamed_call(self):
        from serve.dsml import DsmlTranslator
        text = ('Sure.<｜GCML｜tool_calls>\n<｜GCML｜invoke name="get_weather">\n'
                '<｜GCML｜parameter name="city" string="true">Paris</｜GCML｜parameter>\n'
                '<｜GCML｜parameter name="days" string="false">3</｜GCML｜parameter>\n'
                '</｜GCML｜invoke>\n</｜GCML｜tool_calls>')
        t = DsmlTranslator()
        out = "".join(t.feed(c) for c in text) + t.flush()
        self.assertEqual(out, "Sure.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
                              "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n")

    def test_a_forced_call(self):
        from serve.dsml import to_gcml_force
        self.assertEqual(to_gcml_force("<tool_call>\n<function=get_weather>\n"),
                         '<｜GCML｜tool_calls>\n<｜GCML｜invoke name="get_weather">\n')

    def test_a_lone_angle_is_text(self):
        from serve.dsml import DsmlTranslator
        t = DsmlTranslator()
        self.assertEqual(t.feed("a <｜GC"), "a ")       # held: it may still become a tag
        self.assertEqual(t.feed("x> b"), "<｜GCx> b")
        self.assertEqual(t.flush(), "")


if __name__ == "__main__":
    unittest.main()
