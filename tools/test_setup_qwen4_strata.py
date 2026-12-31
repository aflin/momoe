"""Momoe: Qwen4-35B-A3B on a separate NVIDIA card runs Strata's engine at its shape (q4_lite, engine/momoe-q4) from
Unsloth's GGUF; --vision yes, or a GPU sharing the system's memory, keeps momoe-cuda.  No GPU, no build, no download:
python tools/test_setup_qwen4_strata.py"""
from __future__ import annotations

import contextlib
import tempfile
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402


class Qwen4Strata(unittest.TestCase):
    def run_setup(self, unified=False, stamp=None, release_dirs=None, **extra):
        written, built = {}, []
        eng = Path("/r/engine")
        if stamp is not None:                          # engine/BUILD-q4.json as the engine's build left it
            eng = Path(self.enterContext(tempfile.TemporaryDirectory()))
            (eng / setup.Q4_STAMP).write_text(__import__("json").dumps(stamp), encoding="utf-8")
        a = mock.Mock(gpu=None, gpus=None, family="qwen4", model="UD-Q4_K_XL", context=None, host=None, api_key=None,
                      check=False, vision_tokens=None, gguf_dir=None, config_name=None, no_start=True, yes=True,
                      draft_vocab=None, models_dir="/m", helper_tier=False, layer_split=None, backend=None, vision=None,
                      kv=None, draft=None)
        for k, v in extra.items():
            setattr(a, k, v)
        card = [{"index": 0, "name": "RTX 4070 Ti", "vram_gb": 12.0, "arch": "89", "driver": "580", "unified": unified}]
        shape = lambda archs, *r, **k: built.append(archs) or eng / setup.Q4_EXE
        pats = [("gpus", dict(return_value=card)), ("gpu_problem", dict(return_value=None)), ("WIN", False),
                ("ram_gb", dict(return_value=63.0)), ("say", {}), ("ok", {}), ("warn", {}), ("step", {}),
                ("find_nvcc", dict(return_value=("/nvcc", (13, 0)))), ("pip_install", {}), ("run", {}),
                ("stamp_ggml_build", {}), ("get_llama_cpp", dict(return_value="/l")),
                ("build_q4_engine", dict(side_effect=shape)),
                ("release_cuda_dirs", dict(return_value=release_dirs or [])),
                ("qwen4_strata_prepare", dict(side_effect=lambda f, p: (f.with_name("t40.gguf"), p / "prof.bin"))),
                ("momoe_vision", dict(return_value=None)), ("done", dict(return_value=True)),
                ("qwen4_mtp_prepare", dict(side_effect=lambda f, p: p / setup.Q4_MTP_DIR)),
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

    def test_cuda_runtime_folders(self):
        """Qwen4's config carries its engine's CUDA runtime folders, as momoe-cuda's does: a release's are the ones setup
        found (the PC's own or NVIDIA's pip packages), a local build's its toolkit's; a stamp without them adds none."""
        cfg, _ = self.run_setup(stamp={"release": True, "src": "x"}, release_dirs=["/venv/nvidia/cu12/lib"])
        self.assertEqual(cfg["lib_dirs"], ["/venv/nvidia/cu12/lib"])
        cfg, _ = self.run_setup(stamp={"source": "local", "cuda_dirs": ["/cuda/bin"]})
        self.assertEqual(cfg["lib_dirs"], ["/cuda/bin"])
        cfg, _ = self.run_setup(stamp={"source": "local"})
        self.assertNotIn("lib_dirs", cfg)

    def test_strata_engine_on_a_card(self):
        cfg, built = self.run_setup()
        self.assertEqual(built, [[89]])
        self.assertEqual(Path(cfg["exe"]).name, setup.Q4_EXE)
        a = cfg["args"]
        d = "/m/qwen4-35b-UD-Q4_K_XL/"
        self.assertEqual(a[a.index("--native") + 1], d + "t40.gguf")
        self.assertEqual(a[a.index("--ple-gguf") + 1], d + "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")
        for opt, v in (("--spec", "3"), ("--spec-min-p", "0.5"), ("--kv", "int8"), ("--prefill", "4096"), ("--expert-cache", "auto")):
            self.assertEqual(a[a.index(opt) + 1], v)
        self.assertTrue(a[a.index("--mtp") + 1].endswith(setup.Q4_MTP_DIR))   # drafting with its own draft layer
        self.assertEqual(cfg["env"]["STRATA_NATIVE_DENSE_ARENA"], "1")      # the dense projections in one slab
        self.assertNotIn("--vision", a)
        self.assertNotIn("vision", cfg)
        self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")

    def test_draft_off(self):
        cfg, built = self.run_setup(draft="off")
        a = cfg["args"]
        self.assertNotIn("--mtp", a)
        self.assertEqual(a[a.index("--spec") + 1], "2")
        self.assertEqual(cfg["draft"], "off")            # kept: a later start does not add drafting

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


class DraftUpgrade(unittest.TestCase):
    def cfg(self, d, **extra):
        first = Path(d) / "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
        first.write_bytes(b"")
        return {"exe": "/r/engine/" + setup.Q4_EXE, "gpu": 1, "args": [
            "--pack", str(Path(d) / "pack"), "--native", "t40.gguf", "--ple-gguf", str(first).replace("00001-of", "00002-of"),
            "--kv", "int8", "--spec", "2", "--max-context", "32768"], **extra}

    def test_once(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(setup, "qwen4_mtp_prepare", side_effect=lambda f, p: p / setup.Q4_MTP_DIR) as prep, \
                mock.patch.object(setup, "qwen4_strata_prepare"), mock.patch.object(setup, "ok"):
            c = self.cfg(d)
            self.assertTrue(setup.qwen4_draft_upgrade(c))
            a = c["args"]
            self.assertEqual(a[a.index("--spec") + 1], "3")
            self.assertEqual(Path(a[a.index("--mtp") + 1]), Path(d) / "pack" / setup.Q4_MTP_DIR)
            self.assertEqual(prep.call_args[0][0].name, "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf")
            self.assertFalse(setup.qwen4_draft_upgrade(c))                 # once
            self.assertEqual(a.count("--spec"), 1)

    def test_left_alone(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "qwen4_mtp_prepare") as prep, \
                mock.patch.object(setup, "qwen4_strata_prepare"):
            self.assertFalse(setup.qwen4_draft_upgrade(self.cfg(d, draft="off")))       # drafting turned off
            self.assertFalse(setup.qwen4_draft_upgrade(self.cfg(d, gpu=[1, 0])))         # two cards: not measured
            self.assertFalse(setup.qwen4_draft_upgrade(self.cfg(d, exe="/r/build-cuda/momoe-cuda")))
            prep.assert_not_called()


class DenseArena(unittest.TestCase):
    def test_added_once_and_left_alone(self):
        c = {"exe": "/r/engine/" + setup.Q4_EXE, "gpu": 1, "args": []}
        self.assertTrue(setup.qwen4_arena(c))
        self.assertEqual(c["env"], {"STRATA_NATIVE_DENSE_ARENA": "1"})
        self.assertFalse(setup.qwen4_arena(c))                                  # once
        off = {"exe": "/r/engine/" + setup.Q4_EXE, "gpu": 1, "env": {"STRATA_NATIVE_DENSE_ARENA": "0", "X": "1"}}
        self.assertFalse(setup.qwen4_arena(off))
        self.assertEqual(off["env"]["STRATA_NATIVE_DENSE_ARENA"], "0")          # the config's own value stays
        for other in ({"exe": "/r/engine/" + setup.Q4_EXE, "gpu": [1, 0]}, {"exe": "/r/build-cuda/momoe-cuda", "gpu": 1}):
            self.assertFalse(setup.qwen4_arena(other))
            self.assertNotIn("env", other)

    def test_a_new_config_has_it(self):
        with tempfile.TemporaryDirectory() as d:
            c = {"exe": "/r/engine/" + setup.Q4_EXE, "gpu": 1, "env": {"OTHER": "2"}, "args": []}
            self.assertTrue(setup.qwen4_arena(c))
            self.assertEqual(c["env"], {"OTHER": "2", "STRATA_NATIVE_DENSE_ARENA": "1"})


class PreparedStamps(unittest.TestCase):
    """The trunk view, the pack and the draft layer are made again when the model file or the tool's output version
    changes (upstream 909e30c3f / 8a25bfefd); ones made before stamps are taken once and stamped."""

    def fake_run(self, calls):
        def run(argv, quiet=False):
            tool = Path(argv[1]).name
            out = Path(argv[argv.index("--out") + 1])
            calls.append(tool)
            if tool == "qwen4_split_gguf.py":
                out.write_bytes(b"trunk of " + Path(argv[argv.index("--gguf") + 1]).read_bytes())
            elif tool == "iq_pack.py":
                (out / "tokenizer").mkdir(parents=True, exist_ok=True)
                (out / "index.txt").write_text("i")
            elif tool == "make_profile.py":
                out.write_bytes(b"p")
            elif tool == "qwen4_mtp_rt.py":
                out.mkdir(parents=True)
                (out / "mtp.bin").write_bytes(b"m")
        return run

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.first = Path(self.d.name) / "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
        self.first.write_bytes(b"GGUF one")
        self.pack = Path(self.d.name) / "pack"
        self.calls = []
        for name, kw in (("run", dict(side_effect=self.fake_run(self.calls))), ("say", {}), ("ok", {}), ("warn", {})):
            p = mock.patch.object(setup, name, **kw)
            p.start()
            self.addCleanup(p.stop)

    def prepare(self):
        setup.qwen4_strata_prepare(self.first, self.pack)
        return setup.qwen4_mtp_prepare(self.first, self.pack)

    def test_made_once_then_current(self):
        self.assertEqual(self.prepare(), self.pack / setup.Q4_MTP_DIR)
        self.assertEqual(self.calls, ["qwen4_split_gguf.py", "iq_pack.py", "make_profile.py", "qwen4_mtp_rt.py"])
        self.calls.clear()
        self.prepare()
        self.assertEqual(self.calls, [])                                        # current: nothing made again

    def test_another_model_file_makes_all_again(self):
        self.prepare()
        (self.pack / "expert-profile-40x256.bin").write_bytes(b"kept")
        self.first.write_bytes(b"GGUF two, another file")                        # e.g. a new download of the quant
        self.calls.clear()
        self.prepare()
        self.assertEqual(self.calls, ["qwen4_split_gguf.py", "iq_pack.py", "qwen4_mtp_rt.py"])
        self.assertIn(b"two", self.first.with_name("qwen4-35b-a3b-trunk40.gguf").read_bytes())
        self.assertEqual((self.pack / "expert-profile-40x256.bin").read_bytes(), b"kept")   # the pack's folder kept
        self.assertTrue((self.pack / setup.Q4_MTP_DIR / "draft_vocab.bin").exists())

    def test_a_raised_tool_version_makes_its_file_again(self):
        self.prepare()
        self.calls.clear()
        with mock.patch.dict(setup.Q4_PREP_VERSIONS, {"iq_pack": 2}):
            self.prepare()
        self.assertEqual(self.calls, ["iq_pack.py"])                             # the pack only

    def test_files_made_before_stamps_are_taken_once(self):
        self.prepare()
        for st in (self.first.with_name("qwen4-35b-a3b-trunk40.gguf.prepared.json"), self.pack / ".prepared-pack.json",
                   self.pack / setup.Q4_MTP_DIR / ".prepared.json"):
            st.unlink()
        self.calls.clear()
        self.prepare()
        self.assertEqual(self.calls, [])
        self.assertTrue((self.pack / ".prepared-pack.json").exists())             # stamped now


class PreviousPin(unittest.TestCase):
    """Unsloth's Dynamic v3.5 files (pin e1bd2361) replaced the 2026-12-04 ones: an old model file already on a disk is
    used as it is; the old MTP file is downloaded again where setup downloaded it, and kept (with --mtp 1) in a folder
    of your own."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.t = Path(self.d.name)
        self.fail_ = mock.patch.object(setup, "fail", side_effect=AssertionError("refused"))
        self.fail_.start()
        self.addCleanup(self.fail_.stop)

    def file(self, name, data: bytes, entries):
        f = self.t / name
        f.write_bytes(data)
        return f, mock.patch.dict(setup.PREVIOUS_FILES, {name: entries})

    def test_old_model_file_kept(self):
        import hashlib
        name = "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
        f, prev = self.file(name, b"old file", [(8, hashlib.sha256(b"old file").hexdigest(), "the old one")])
        with prev, mock.patch.object(setup, "say"):
            setup.verify_sha256(f, 9, "0" * 64)                     # (the current file: 9 bytes, another hash)
            self.assertTrue(f.exists())
            self.assertIsNotNone(setup.previous_version(f))
            setup.verify_sha256(f, 9, "0" * 64)                     # (checked once: the mark says so)

    def test_a_wrong_file_is_still_refused(self):
        f, prev = self.file("Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", b"damaged!", [(8, "1" * 64, "the old one")])
        with prev, mock.patch.object(setup, "say"), self.assertRaises(AssertionError):
            setup.verify_sha256(f, 9, "0" * 64)                     # (the wrong size: refused, as any such file)
        self.assertIsNone(setup.previous_version(f))

    def test_old_mtp_replaced_where_setup_downloaded_it_kept_in_your_folder(self):
        import hashlib
        h = hashlib.sha256(b"old mtp!").hexdigest()
        f, prev = self.file("mtp-Qwen4-35B-A3B-Q8_0.gguf", b"old mtp!", [(8, h, "the old layer")])
        with prev, mock.patch.object(setup, "say"):
            setup.verify_sha256(f, 8, "0" * 64, own=True)           # your own folder: used as it is
            self.assertTrue(f.exists())
            with self.assertRaises(AssertionError):
                setup.verify_sha256(f, 8, "0" * 64)                  # setup's own folder: replaced
            self.assertFalse(f.exists())

    def test_an_old_file_given_by_path_is_still_the_listed_model(self):
        # Studio's --gguf FILE of the 2026-12-04 pin (0.1.9: setup took it for an unknown qwen4exp GGUF and refused it
        # on a Mac)
        names = ["Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf"]
        self.assertEqual(setup.listed_match(names, [17214963808, 11520258240]), ("qwen4", "UD-IQ3_XXS"))
        self.assertEqual(setup.listed_match(names, [17301864544, 11520258240]), ("qwen4", "UD-IQ3_XXS"))
        self.assertIsNone(setup.listed_match(names, [17214963807, 11520258240]))

    def test_an_unmarked_old_mtp_file_is_told_by_its_hash(self):
        import hashlib
        h = hashlib.sha256(b"old mtp!").hexdigest()
        f, prev = self.file("mtp-Qwen4-35B-A3B-Q8_0.gguf", b"old mtp!", [(8, h, "the old layer")])
        with prev, mock.patch.object(setup, "say"):
            self.assertEqual(setup.previous_by_hash(f)[1], h)
            self.assertEqual(setup.previous_by_hash(f)[1], h)               # (the second time from its mark)
        (self.t / "other").mkdir()
        g = self.t / "other" / "mtp-Qwen4-35B-A3B-Q8_0.gguf"                # (another folder: no mark of the first)
        g.write_bytes(b"new mtp!")
        with mock.patch.dict(setup.PREVIOUS_FILES, {g.name: [(8, h, "the old layer")]}), mock.patch.object(setup, "say"):
            self.assertIsNone(setup.previous_by_hash(g))

    def test_the_catalog_lists_them(self):
        z = next(z for z in setup.catalog_json("qwen4", False)["families"][0]["sizes"] if z["key"] == "UD-Q4_K_XL")
        model = next(x for x in z["files"] if x["name"].endswith("-00001-of-00002.gguf"))
        self.assertEqual([(p["bytes"], p["kept"]) for p in model["previous"]], [(24719106144, True)])
        draft = next(x for x in z["files"] if x["role"] == "draft")
        self.assertFalse(draft["previous"][0]["kept"])
        self.assertEqual(setup.GGML_FAMILIES["qwen4"]["draft_args"][:2], ["--mtp", "3"])


if __name__ == "__main__":
    unittest.main()
