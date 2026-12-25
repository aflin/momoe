"""tools/test_setup_anywhere.py - Momoe: every GGUF family through Momoe's ggml engine (momoe_setup): momoe-metal on a
Mac, momoe-cuda on Linux; the Qwen families there too on a GPU that shares the RAM (the Spark, a Jetson).  The files
and sizes each family gets, the menu's choices, NVFP4 refused (Strata's own pack format), the routing, and a Mac's
expert pool sized to the model.

    python tools/test_setup_anywhere.py
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402


class Files(unittest.TestCase):
    def test_flash_next_shards(self):
        files = setup.momoe_files("qwen", "IQ3_XXS")
        self.assertEqual([f[1] for f in files], ["Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                                                 "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"])
        self.assertTrue(files[0][0].endswith("/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"))

    def test_ornith_pinned(self):
        (url, name, size, sha), = setup.momoe_files("ornith", setup.MAC_MODEL)
        self.assertEqual(name, "Ornith-1.5-35B-A3B-IQ4_XS.gguf")
        self.assertEqual((size, sha), setup.ORNITH_FILES[name])

    def test_ggml_family_as_before(self):
        (url, name, size, sha), = setup.momoe_files("lfm25-8b", "UD-Q4_K_XL")
        self.assertEqual(url, setup.GGML_FAMILIES["lfm25-8b"]["hf"] + name)
        self.assertEqual((size, sha), setup.LFM25_8B_FILES[name])

    def test_every_menu_family_has_sizes_and_files(self):
        for f in setup.MOMOE_MENU:
            sizes = setup.momoe_sizes(f)
            self.assertTrue(sizes, f)
            for q in sizes:
                self.assertTrue(setup.momoe_files(f, q), (f, q))


class Sizes(unittest.TestCase):
    def test_given_size_any_case(self):
        self.assertEqual(setup.momoe_size("qwen", "iq3_xxs", 64), "IQ3_XXS")
        self.assertEqual(setup.momoe_size("lfm25", "ud-q4_k_xl", 8), "UD-Q4_K_XL")

    def test_unknown_size(self):
        with self.assertRaises(SystemExit):
            setup.momoe_size("qwen", "UD-Q9_X", 64)

    def test_main_paths_recommendation(self):
        names = list(setup.momoe_sizes("qwen"))
        self.assertEqual(setup.momoe_size("qwen", None, 128), setup.recommended_size("qwen", names, 128))
        self.assertEqual(setup.momoe_size("ornith", None, 32), setup.small_size("ornith", 32))

    def test_nvfp4_not_offered(self):
        self.assertNotIn("nvfp4", setup.MOMOE_MENU)


class Menu(unittest.TestCase):
    def ask_first(self, ram):
        a = mock.Mock(family=None, yes=True)
        with mock.patch.object(setup, "say"):
            return setup.momoe_menu(a, ram)

    def test_ornith_where_it_fits(self):
        self.assertEqual(self.ask_first(64), "ornith")

    def test_lfm_on_a_small_machine(self):
        self.assertEqual(self.ask_first(8), "lfm25")              # (the 24B's UD-IQ3_XXS: measured on 8 GB)

    def test_family_not_here(self):
        a = mock.Mock(family="nvfp4", yes=True)
        with self.assertRaises(SystemExit):
            setup.momoe_menu(a, 128)


class MacPool(unittest.TestCase):
    def test_ornith_as_before(self):
        for mem in (16, 24, 28, 64):
            self.assertEqual(setup.mac_pool_gib(mem), setup.mac_pool_gib(mem, setup.MAC_EXPERTS_GIB))

    def test_a_small_model_fits(self):
        self.assertIsNone(setup.mac_pool_gib(32, 4.4, 0.6))      # LFM2.5-8B UD-Q4_K_XL
        self.assertIsNone(setup.mac_pool_gib(64, 29.9, 6.5))     # Bolt UD-Q3_K_XL on 64 GB (measured: it ran so)

    def test_large_other_weights_leave_less(self):
        # GLM-5.3-Flash UD-IQ3_XXS (9.8 GiB of other weights) on 64 GB: under Metal's 48 GiB working set (47 GiB of
        # pool beside them: a bus error on the M1 Ultra)
        self.assertEqual(setup.mac_pool_gib(64, 102, 9.8), 35)
        self.assertEqual(setup.mac_pool_gib(32, 102, 9.8), 11)

    def test_the_kv_cache_counts(self):
        # Swift / Flash-Next IQ3_XXS on 64 GB: 40 GiB of experts + 3.95 of other weights; 1.5 GiB of KV at 64K left too
        # little (Metal out of memory, measured), so every expert fits only at 32K (0.75 GiB)
        self.assertEqual(setup.mac_pool_gib(64, 39.97, 3.95, 0, 1.5), 39)
        self.assertIsNone(setup.mac_pool_gib(64, 39.97, 3.95, 0, 0.75))

    def test_what_the_other_programs_leave(self):
        # the M1 Ultra with ~46 GB available: 46 - 9.8 - 6 = 30 GiB (35 ran it out of memory)
        self.assertEqual(setup.mac_pool_gib(64, 102, 9.8, 46.0), 30)
        self.assertEqual(setup.mac_pool_gib(64, 102, 9.8, 0.0), 35)          # unknown: the memory's rule alone
        self.assertIsNone(setup.mac_pool_gib(64, 4.4, 0.6, 46.0))             # a small model still fits whole

    def test_available_from_vm_stat(self):
        out = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:  1000.\nPages active: 5.\n"
               "Pages inactive:  24.\nPages speculative: 0.\nPages purgeable: 0.\n")
        with mock.patch.object(setup.subprocess, "run", return_value=mock.Mock(stdout=out)):
            self.assertAlmostEqual(setup.mac_available_gib(), 1024 * 16384 / 2**30)

    def test_or_the_kernels_share(self):
        # the file cache in active pages: the kernel's share (memorystatus_level) counts it
        out = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:  1000.\n"
        runs = {"vm_stat": out, "kern.memorystatus_level": "72\n", "hw.memsize": str(32 * 2**30)}
        run = lambda cmd, **kw: mock.Mock(stdout=runs[cmd[-1]])
        with mock.patch.object(setup.subprocess, "run", side_effect=run):
            self.assertAlmostEqual(setup.mac_available_gib(), 0.72 * 32)


class Trash(unittest.TestCase):
    def test_a_folder_in_the_trash_is_not_an_install(self):
        # #3410 (from Strata): a momoe folder deleted with the file manager is not offered or remembered
        for p in ("/home/a/.local/share/Trash/files/momoe", "/media/x/.Trash-1000/files/momoe", "/Users/a/.Trash/momoe",
                  "C:\\$Recycle.Bin\\S-1-5\\momoe"):
            self.assertTrue(setup.in_trash(p), p)
        for p in ("/usr/local/src/momoe", "/home/a/trash/momoe", "/home/a/Trash"):
            self.assertFalse(setup.in_trash(p), p)


class MacCheck(unittest.TestCase):
    def check(self, machine, sysctl):
        """momoe_setup's Mac check up to its first stop: what it said."""
        seen = []
        run = lambda cmd, **kw: mock.Mock(stdout=sysctl.get(cmd[-1], ""), returncode=0)
        with mock.patch.object(setup.sys, "platform", "darwin"), mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup.platform, "machine", return_value=machine), \
                mock.patch.object(setup.subprocess, "run", side_effect=run), mock.patch.object(setup, "step"), \
                mock.patch.object(setup, "say", side_effect=lambda *x: seen.append(" ".join(map(str, x)))), \
                mock.patch.dict(os.environ, {"MOMOE_MAC_MEMORY_GIB": "64"}):
            with self.assertRaises(SystemExit):
                setup.momoe_setup(mock.Mock(gpu=None, gpus=None, backend=None, kv=None), Path("/d"), 8080, "zzz")
        return "\n".join(seen)

    def test_a_rosetta_python_is_named(self):              # upstream #3894: an Intel Python on an M1 says x86_64
        out = self.check("x86_64", {"machdep.cpu.brand_string": "Apple M1 Max", "hw.optional.arm64": "1"})
        self.assertIn("running through Rosetta", out)
        self.assertNotIn("needs Apple Silicon", out)

    def test_an_intel_mac_is_told(self):
        out = self.check("x86_64", {"machdep.cpu.brand_string": "Intel(R) Core(TM) i9", "hw.optional.arm64": ""})
        self.assertIn("needs Apple Silicon", out)


class Routing(unittest.TestCase):
    def run_main(self, platform, gpus, argv):
        calls = []
        with mock.patch.object(setup.sys, "platform", platform), \
                mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup, "gpus", return_value=gpus), \
                mock.patch.object(setup, "gpu_problem", return_value=None), \
                mock.patch.object(setup, "momoe_setup", side_effect=lambda *x: calls.append(x) or 0), \
                mock.patch.object(setup, "data_folder", return_value=(setup.ROOT, [])), \
                mock.patch.object(setup, "step", side_effect=SystemExit("Strata's path")), \
                mock.patch.object(setup.sys, "argv", ["setup.py", "--setup", "--yes", "--no-start"] + argv), \
                mock.patch.dict(os.environ, {"MOMOE_MAC_MEMORY_GIB": "64"}):
            try:
                setup.main()
            except SystemExit:
                pass
        return calls

    SPARK = [{"index": 0, "name": "NVIDIA GB10", "vram_gb": 119.0, "arch": "121", "driver": "580", "unified": True}]
    CARD = [{"index": 0, "name": "RTX 4070 Ti", "vram_gb": 12.0, "arch": "89", "driver": "580", "unified": False}]

    def test_a_mac_takes_any_family(self):
        calls = self.run_main("darwin", [], ["--family", "qwen"])
        self.assertEqual(len(calls), 1)

    def test_the_spark_takes_a_qwen_family(self):
        calls = self.run_main("linux", self.SPARK, ["--family", "ornith"])
        self.assertEqual(len(calls), 1)

    def test_a_card_keeps_strata_for_qwen(self):
        self.assertEqual(self.run_main("linux", self.CARD, ["--family", "ornith"]), [])

    def test_equal_cards_the_newer(self):
        two = [{"index": 0, "name": "RTX 3060", "vram_gb": 12.0, "arch": "86", "driver": "580", "unified": False},
               {"index": 1, "name": "RTX 4070 Ti", "vram_gb": 12.0, "arch": "89", "driver": "580", "unified": False}]
        seen = []
        with mock.patch.object(setup, "gpus", return_value=two), mock.patch.object(setup, "gpu_problem", return_value=None), \
                mock.patch.object(setup, "WIN", False), mock.patch.object(setup.sys, "platform", "linux"), \
                mock.patch.object(setup, "ram_gb", return_value=63.0), \
                mock.patch.object(setup, "say", side_effect=lambda *x: seen.append(" ".join(map(str, x)))), \
                mock.patch.object(setup, "momoe_menu", side_effect=SystemExit("stop")):
            with self.assertRaises(SystemExit):
                setup.momoe_setup(mock.Mock(gpu=None, gpus=None, family=None, check=False), Path("."), 8080)
        self.assertTrue(any("4070 Ti" in line for line in seen), seen)

    def test_check_only_lists_what_fits(self):
        """--check on this path: the machine and every family's size with what it needs, then out (no build, no
        download, no config)."""
        seen = []
        with mock.patch.object(setup, "gpus", return_value=self.SPARK), mock.patch.object(setup, "gpu_problem", return_value=None), \
                mock.patch.object(setup, "WIN", False), mock.patch.object(setup.sys, "platform", "linux"), \
                mock.patch.object(setup, "ram_gb", return_value=119.0), \
                mock.patch.object(setup, "say", side_effect=lambda *x: seen.append(" ".join(map(str, x)))), \
                mock.patch.object(setup, "momoe_menu", side_effect=AssertionError("asked")), \
                mock.patch.object(setup, "run", side_effect=AssertionError("built")), \
                mock.patch.object(setup, "download", side_effect=AssertionError("downloaded")):
            code = setup.momoe_setup(mock.Mock(gpu=None, gpus=None, family=None, model=None, check=True), Path("."), 8080)
        self.assertEqual(code, 0)
        self.assertTrue(any("Ornith-1.5" in line and "fits" in line for line in seen), seen)
        self.assertTrue(any("GLM-5.3" in line for line in seen), seen)

    def run_setup(self, gpus, argv_extra, family):
        """momoe_setup up to the config (no build, no download): the config it would write."""
        written = {}
        a = mock.Mock(gpu=None, gpus=None, family=family, model=None, context=None, host=None, api_key=None, check=False,
                      vision_tokens=None, gguf_dir=None,
                      config_name=None, no_start=True, yes=True, draft_vocab=None, models_dir="/m", helper_tier=False,
                      layer_split=None, backend=None, vision=None, kv=None)
        for k, v in argv_extra.items():
            setattr(a, k, v)
        with mock.patch.object(setup, "gpus", return_value=gpus), mock.patch.object(setup, "gpu_problem", return_value=None), \
                mock.patch.object(setup, "WIN", False), mock.patch.object(setup.sys, "platform", "linux"), \
                mock.patch.object(setup, "ram_gb", return_value=63.0), mock.patch.object(setup, "say"), \
                mock.patch.object(setup, "ok"), mock.patch.object(setup, "warn"), mock.patch.object(setup, "step"), \
                mock.patch.object(setup, "find_nvcc", return_value=("/nvcc", (13, 0))), \
                mock.patch.object(setup, "pip_install"), mock.patch.object(setup, "run"), \
                mock.patch.object(setup, "stamp_ggml_build"), \
                mock.patch.object(setup.Path, "exists", return_value=True), mock.patch.object(setup, "done", return_value=True), \
                mock.patch.object(setup, "verify_sha256"), mock.patch.object(setup, "check_shards"), \
                mock.patch.object(setup, "weights_gib", return_value=(100.0, 7.0)), \
                mock.patch.object(setup, "name_config", side_effect=lambda p, a: p), \
                mock.patch.object(setup, "write_setup_config", side_effect=lambda p, c: written.update(c)):
            setup.momoe_setup(a, Path("/d"), 8080, family)
        return written

    TWO = [{"index": 0, "name": "RTX 3060", "vram_gb": 12.0, "arch": "86", "driver": "580", "unified": False},
           {"index": 1, "name": "RTX 4070 Ti", "vram_gb": 12.0, "arch": "89", "driver": "580", "unified": False}]

    def test_glm_on_two_12_gb_cards_splits(self):
        cfg = self.run_setup(self.TWO, {}, "glm53")
        self.assertEqual(cfg["gpu"], [0, 1])                 # (the server stages the faster card last under "auto")
        self.assertNotIn("--helper-tier", cfg["args"])
        a = cfg["args"]                                      # (measured on an RTX 4070 Ti + RTX 3060: the 2-bit file,
        self.assertIn("UD-IQ2_XXS", a[a.index("-m") + 1])    # the pool's floor at 4 tokens, no drafting)
        self.assertEqual(cfg["env"]["MOMOE_POOL_MIN_TOKENS"], "4")
        self.assertNotIn("--mtp", a)

    def test_one_card_stays_one(self):
        self.assertEqual(self.run_setup(self.TWO, {}, "lfm25")["gpu"], 1)    # the newer of two equal cards

    def test_gpus_and_helper_tier(self):
        cfg = self.run_setup(self.TWO, {"gpus": "1,0", "helper_tier": True}, "lfm25")
        self.assertEqual(cfg["gpu"], [1, 0])
        self.assertIn("--helper-tier", cfg["args"])
        cfg = self.run_setup(self.TWO, {"gpus": "0,1", "layer_split": "18"}, "bolt")
        self.assertEqual((cfg["gpu"], cfg["layer_split"]), ([0, 1], "18"))

    def test_gguf_dir_uses_your_files(self):
        with mock.patch.object(setup, "download", side_effect=AssertionError("downloaded")), \
                mock.patch.object(setup, "verify_sha256") as verify:
            cfg = self.run_setup(self.TWO, {"gguf_dir": "/g"}, "lfm25")
        self.assertTrue(cfg["args"][cfg["args"].index("-m") + 1].startswith(str(Path("/g")) + "/"), cfg["args"])
        self.assertTrue(all(c.kwargs.get("own") for c in verify.call_args_list), verify.call_args_list)

    def test_a_card_takes_a_ggml_family(self):
        calls = self.run_main("linux", self.CARD, ["--family", "lfm25"])
        self.assertEqual(calls[0][3], "lfm25")


class MacDraft(unittest.TestCase):
    """On a Mac the Flash-Next families draft with Strata's draft layer (fetched once, packed Q2_0), held beside the
    other weights: the expert pool is that much smaller.  The families with their own MTP layer fetch nothing."""
    KV = 0.75 * 2**30 / 32768                          # Flash-Next IQ3_XXS: 0.75 GiB at 32K

    def run_setup(self, family, draft_ready, mem=32, weights=(40.0, 3.95), avail=24.0, draft_opt=None, answer=None,
                  prior=None):
        """draft_opt: --draft; answer: setup run in a terminal, this the answer to its drafting question (its question's
        default and the lines said kept in self.asked, self.said); prior: an earlier config's "draft" """
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        data = Path(tmp.name)
        draft = data / "mtp" / "mtp-q2_0.gguf"
        real_exists = Path.exists

        def exists(p):                                  # the MTP folder as it is; everything else (engine, files) there
            return real_exists(p) if str(p).startswith(str(data / "mtp")) else True

        def fake_run(cmd, **kw):                        # the packer leaves the draft layer and, last, its report
            if any(str(c).endswith("mtp_pack.py") for c in cmd):
                draft.parent.mkdir(parents=True, exist_ok=True)
                with open(draft, "wb") as f:
                    f.truncate(889017216)
                draft.with_name(draft.name + ".report.json").write_text("{}")
        if draft_ready:
            fake_run(["mtp_pack.py"])
        written, ran = {}, []
        a = mock.Mock(gpu=None, gpus=None, family=family, model=None, context=None, host=None, api_key=None, check=False,
                      vision_tokens=None, gguf_dir=None,
                      config_name=None, no_start=True, yes=True, draft_vocab=None, models_dir=str(data / "models"),
                      helper_tier=False, layer_split=None, backend=None, vision=None, kv=None, draft=draft_opt)
        if answer is not None:
            a.yes = False
        self.asked, self.said = [], []
        cfg_dir = data / "config"
        if prior:
            cfg_dir.mkdir(parents=True, exist_ok=True)
            fam = setup.GGML_FAMILIES.get(family) or setup.FAMILIES[family]
            q = setup.momoe_size(family, None, mem)
            if family in setup.SIZE_RULES:                 # (as momoe_setup: the family's rule for this machine)
                with mock.patch.object(setup.sys, "platform", "darwin"):   # (this class's setups: a Mac)
                    q = getattr(setup, setup.SIZE_RULES[family])(mem, True, 0.0)
            (cfg_dir / f"{(fam['tag'] + setup.size_of(q)).lower()}.json").write_text(json.dumps({"draft": prior}))
        def ask(q, choices, default, yes):                 # (the drafting question answered; the others: the default)
            if q.startswith("Context") and self.ctx_pick is not None:
                self.ctx_default = default
                return self.ctx_pick
            if "drafting" not in q:
                return default
            self.asked.append(default)
            return answer
        patches = [mock.patch.object(setup.sys, "platform", "darwin"), mock.patch.object(setup, "WIN", False),
                   mock.patch.object(setup, "config_dir", return_value=cfg_dir),
                   mock.patch.object(setup, "ask", side_effect=ask),
                   mock.patch.object(setup.sys.stdin, "isatty", return_value=answer is not None),
                   mock.patch.object(setup.subprocess, "run", return_value=mock.Mock(stdout="Apple M4", returncode=0)),
                   mock.patch.object(setup.platform, "machine", return_value="arm64"),
                   mock.patch.object(setup, "mac_memory_gib", return_value=mem),
                   mock.patch.object(setup, "say", side_effect=lambda *x: self.said.append(" ".join(map(str, x)))),
                   mock.patch.object(setup, "ok"), mock.patch.object(setup, "warn"),
                   mock.patch.object(setup, "step"), mock.patch.object(setup, "pip_install"),
                   mock.patch.object(setup, "run", side_effect=lambda cmd, **kw: ran.append(cmd) or fake_run(cmd)),
                   mock.patch.object(setup, "stamp_ggml_build"),          # the build is mocked: no stamp in this folder
                   mock.patch.object(setup.Path, "exists", autospec=True, side_effect=exists),
                   mock.patch.object(setup, "done", return_value=True), mock.patch.object(setup, "verify_sha256"),
                   mock.patch.object(setup, "download", side_effect=AssertionError("a download in a test")),
                   mock.patch.object(setup, "check_shards"), mock.patch.object(setup, "mtp_corrupt", return_value=False),
                   mock.patch.object(setup, "get_llama_cpp", return_value=Path("/l")),
                   mock.patch.object(setup, "weights_gib", return_value=weights),
                   mock.patch.object(setup, "kv_bytes_per_token", return_value=self.KV),
                   mock.patch.object(setup, "kv_ring_gib", return_value=0.0),
                   mock.patch.object(setup, "model_context_limit", return_value=self.LIMIT),
                   mock.patch.object(setup, "mac_available_gib", return_value=avail),
                   mock.patch.object(setup, "name_config", side_effect=lambda p, a: p),
                   mock.patch.object(setup, "write_setup_config", side_effect=lambda p, c: written.update(c))]
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            setup.momoe_setup(a, data, 8080, family)
        return written["args"], [Path(str(c[1])).name for c in ran if str(c[1]).endswith(".py")], draft   # (not the build)

    def test_flash_next_fetches_and_drafts(self):
        args, ran, draft = self.run_setup("qwen", False)
        self.assertEqual(ran, ["mtp_fetch.py", "mtp_pack.py"])
        i = args.index("--mtp-gguf")
        self.assertEqual((args[i - 2:i], args[i + 1]), (["--mtp", "3"], str(draft)))
        # the pool: the draft layer's 0.83 GiB counted with the other weights (13 GiB without it on this Mac)
        pool = int(args[args.index("--pool-gib") + 1])
        self.assertEqual(pool, setup.mac_pool_gib(32, 40.0, 3.95, 24.0, 0.75, 889017216 / 2**30))
        self.assertEqual((pool, setup.mac_pool_gib(32, 40.0, 3.95, 24.0, 0.75)), (12, 13))

    def test_every_expert_without_drafting_wins(self):
        # the M1 Ultra (64 GB, ~57 GB free), Flash-Next IQ3_XXS: every expert fits only without the draft layer, and
        # that measured faster (29.7 tok/s against 24.3 drafting from a 37 GiB pool)
        args, ran, draft = self.run_setup("qwen", True, mem=64, weights=(39.97, 3.95), avail=57.0)
        self.assertNotIn("--mtp-gguf", args)
        self.assertNotIn("--pool-gib", args)

    def test_drafting_from_a_pool_leaves_room(self):
        # Unsloth's UD-IQ4_XS on the M1 Ultra: never every expert; the draft layer and MAC_DRAFT_MARGIN_GIB leave a
        # 36 GiB pool (38 took a bus error; 36 ran: 19.0 tok/s against 12.4 without drafting from 39)
        args, ran, draft = self.run_setup("unsloth", True, mem=64, weights=(55.43, 4.98), avail=57.0)
        self.assertIn(str(draft), args)
        self.assertEqual(args[args.index("--pool-gib") + 1], "36")
        self.assertEqual(setup.mac_pool_gib(64, 55.43, 4.98, 57.0, 0.75), 39)        # (without drafting)

    def test_a_draft_layer_already_here_is_used(self):
        args, ran, draft = self.run_setup("swift", True)
        self.assertEqual(ran, [])
        self.assertIn(str(draft), args)

    def test_ornith122_drafts_only_from_a_full_pool(self):
        # Ornith-122B: --mtp 3 on the M1 Ultra (a 36 of 38.8 GiB pool: 16.4 -> 19.8 tok/s), not on the M4 Air (11 GiB
        # from 32 GB: 4.1-4.5 -> 4.0)
        w = (38.77, 7.33)
        args, _, _ = self.run_setup("ornith122", True, mem=64, weights=w, avail=60.0)
        self.assertEqual(args[args.index("--pool-gib") + 1], "36")
        self.assertEqual(args[args.index("--mtp") + 1], "3")
        args, _, _ = self.run_setup("ornith122", True, mem=32, weights=w, avail=23.0)
        self.assertIn("--pool-gib", args)
        self.assertNotIn("--mtp", args)

    def test_draft_off_and_on(self):
        # --draft off: no draft layer (nothing fetched), the family's own MTP block left out; on: kept where the rules
        # would drop it (every expert fits without it; GLM's 9% pool)
        args, ran, draft = self.run_setup("qwen", False, draft_opt="off")
        self.assertNotIn("--mtp-gguf", args)
        self.assertEqual(ran, [])
        for fam in ("unsloth", "swift", "coder"):          # (their Spark-only drafter does not hide the Mac's draft layer)
            args, ran, _ = self.run_setup(fam, False, draft_opt="off")
            self.assertNotIn("--mtp-gguf", args, fam)
            self.assertEqual(ran, [], fam)
        args, _, draft = self.run_setup("qwen", True, mem=64, weights=(39.97, 3.95), avail=57.0, draft_opt="on")
        self.assertIn(str(draft), args)
        args, _, _ = self.run_setup("glm53", True, mem=64, weights=(102.32, 9.77), avail=57.0, draft_opt="off")
        self.assertNotIn("--mtp", args)
        args, _, _ = self.run_setup("glm53", True, mem=32, weights=(102.32, 9.77), avail=23.0, draft_opt="on")
        self.assertEqual(args[args.index("--mtp") + 1], "3")

    def test_deepseek_on_a_mac(self):
        # no DSpark by default; --draft on: the drafter (7.6 GiB) held beside the model, the pool that much smaller (setup's
        # 64 GB config: 28 -> 20 GiB; measured on the M1 Ultra: chat 7.4 -> 7.75 tok/s)
        with mock.patch.object(setup, "staging_gib", return_value=3.66):
            w = (123.0, 5.74)
            args, _, _ = self.run_setup("deepseek41", True, mem=64, weights=w, avail=57.0)
            kv = self.KV * 32768 / 2**30                 # (this helper's KV cache: Flash-Next's)
            self.assertNotIn("--dspark", args)
            self.assertEqual(int(args[args.index("--pool-gib") + 1]), setup.mac_pool_gib(64, 123.0, 5.74 + 3.66, 57.0, kv) - 7)
            args, _, _ = self.run_setup("deepseek41", True, mem=64, weights=w, avail=57.0, draft_opt="on")
            self.assertTrue(args[args.index("--dspark") + 1].endswith(setup.DSV41_DSPARK))
            self.assertEqual(int(args[args.index("--pool-gib") + 1]),
                             setup.mac_pool_gib(64, 123.0, 5.74 + 3.66 + 7.6, 57.0, kv) - 7)

    ctx_pick = None
    LIMIT = 1048576                                         # GLM-5.3-Flash's trained context

    def test_context_asked_up_to_the_models_limit(self):
        # in a terminal (no --context): the context is asked; the default is the size setup picks on its own (64K
        # where every expert fits beside its KV cache), the sizes go up to the model's limit, the pick is kept
        try:
            self.ctx_pick = "1"
            args, _, _ = self.run_setup("glm53", True, mem=32, weights=(102.32, 9.77), avail=23.0, answer="n")
            said = " ".join(self.said)
            self.assertIn("This model was trained for 1,048,576 tokens", said)
            self.assertIn("1024K tokens", said)
            self.assertIn("(the model's limit)", said)
            self.assertEqual(args[args.index("--ctx") + 1], "8192")         # the first size offered
            self.ctx_pick = None
            args_yes, _, _ = self.run_setup("glm53", True, mem=32, weights=(102.32, 9.77), avail=23.0)
            self.assertNotIn("Context length", " ".join(self.said))          # --yes: not asked, as before
            self.assertEqual(args_yes[args_yes.index("--ctx") + 1], self.default_ctx("glm53"))
        finally:
            self.ctx_pick = None

    def default_ctx(self, family):
        args, _, _ = self.run_setup(family, True, mem=32, weights=(102.32, 9.77), avail=23.0)
        return args[args.index("--ctx") + 1]

    def test_context_choices(self):
        self.assertEqual(setup.ggml_context_choices(128000, 32768), [8192, 32768, 65536, 128000])   # LFM2.5-8B
        self.assertEqual(setup.ggml_context_choices(262144, 32768)[-2:], [204800, 262144])
        self.assertEqual(setup.ggml_context_choices(1048576, 65536)[-2:], [524288, 1048576])
        self.assertIn(40960, setup.ggml_context_choices(262144, 40960))   # a family's own size is offered
        self.assertEqual(setup.ggml_context_choices(0, 32768), setup.CONTEXTS)    # the file does not say

    def test_asked_with_what_the_memory_holds(self):
        # in a terminal: the question, its default the rules' choice (GLM on 32 GB: a 9% pool, so no), the answer kept
        args, _, _ = self.run_setup("glm53", True, mem=32, weights=(102.32, 9.77), avail=23.0, answer="y")
        self.assertEqual(self.asked, ["n"])
        self.assertIn("--mtp", args)
        said = " ".join(self.said)
        self.assertIn("102 GiB of experts", said)
        self.assertIn("this Mac has 32 GB", said)
        # an earlier setup run's choice: the question's default, and with --yes the choice
        self.run_setup("glm53", True, mem=32, weights=(102.32, 9.77), avail=23.0, answer="n", prior="on")
        self.assertEqual(self.asked, ["y"])
        args, _, _ = self.run_setup("glm53", True, mem=32, weights=(102.32, 9.77), avail=23.0, prior="on")
        self.assertIn("--mtp", args)

    def test_glm_drafts_only_from_a_big_enough_pool(self):
        # GLM-5.3-Flash on the M4 Air (a 9 GiB pool, 9% of its experts): 1.4 tok/s without drafting, 1.0-1.1 with; on
        # the M1 Ultra (2026-11-04, a 24-25% pool) --mtp 3 was slower too (code / medical 3.6 / 4.0 tok/s against
        # 3.7 / 4.9), and setup's pool there 8 GiB under mac_pool_gib's (Metal memory under ~40 GiB at 64K)
        w = (102.32, 9.77)
        args, _, _ = self.run_setup("glm53", True, mem=32, weights=w, avail=23.0)
        self.assertIn("--pool-gib", args)
        self.assertNotIn("--mtp", args)
        args, _, _ = self.run_setup("glm53", True, mem=64, weights=w, avail=57.0)
        pool = int(args[args.index("--pool-gib") + 1])
        self.assertEqual(pool, setup.mac_pool_gib(64, *w, 57.0, self.KV * 65536 / 2**30) - 8)
        self.assertNotIn("--mtp", args)
        args, _, _ = self.run_setup("glm53", True, mem=64, weights=w, avail=57.0, draft_opt="on")   # (asked for: kept)
        self.assertEqual(args[args.index("--mtp") + 1], "3")

    def test_own_mtp_fetches_nothing(self):
        args, ran, _ = self.run_setup("ornith", False)
        self.assertEqual(ran, [])
        self.assertNotIn("--mtp-gguf", args)


if __name__ == "__main__":
    unittest.main()
