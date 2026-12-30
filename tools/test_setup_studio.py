"""tools/test_setup_studio.py - setup for an app that keeps its models in a folder of its own (many models side by side):
--mmproj FILE|none and --draft FILE|off beside --gguf, so nothing is guessed from the folder (another model's image
encoder or draft head); --leave-model-folder, so setup writes nothing there (the finish marks, which keep the SHA-256
results, go to <data folder>/marks/).  The default stays as it was: guessed from the folder, marks beside the files.
No network, no GPU: the GGUFs are small ones made here."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
from test_setup_byo import experts, gguf  # noqa: E402


def model(path: Path, arch="qwen4exp") -> Path:
    return gguf(path, [("general.architecture", 8, arch), (f"{arch}.block_count", 4, 2)], experts(2, 18, 18))


class Folder(unittest.TestCase):
    """A shared folder: our model, and another model's image encoder and MTP draft head beside it."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.t = Path(self.d.name)
        gen, own = self.t / "gen", self.t / "elsewhere"
        gen.mkdir()
        own.mkdir()
        self.model = model(gen / "R-IQ3_XXS.gguf")
        gguf(gen / "mmproj-Other-F16.gguf", [("general.architecture", 8, "clip")], [])
        gguf(gen / "mtp-Other-Q8_0.gguf", [("general.architecture", 8, "qwen4exp")], [])
        self.mm = gguf(own / "mmproj-R-F16.gguf", [("general.architecture", 8, "clip")], [])
        self.dr = gguf(own / "R-MTP-draft.gguf", [("general.architecture", 8, "qwen4exp")], [])
        p = mock.patch.dict(setup.OWN_FILES, clear=True)
        p.start()
        self.addCleanup(p.stop)

    def resolve(self, mmproj=None, draft=None, draft_file=None):
        a = types.SimpleNamespace(gguf=str(self.model), mmproj=mmproj, draft=draft, draft_file=draft_file)
        with mock.patch.object(setup, "say"):
            return setup.byo_resolve(a)

    def test_the_default_still_guesses_from_the_folder(self):
        r = self.resolve()
        self.assertEqual(r["mmproj"][1], "mmproj-Other-F16.gguf")    # (the reason for --mmproj in a shared folder)
        self.assertEqual(r["draft"][1], "mtp-Other-Q8_0.gguf")
        self.assertEqual(setup.OWN_FILES, {})

    def test_given_files_are_used_where_they_are(self):
        r = self.resolve(mmproj=str(self.mm), draft="on", draft_file=self.dr)
        self.assertEqual(r["mmproj"], (None, self.mm.name, self.mm.stat().st_size, None))
        self.assertEqual(r["draft"], (None, self.dr.name, self.dr.stat().st_size, None, self.dr))
        self.assertEqual(setup.OWN_FILES, {self.mm.name: self.mm, self.dr.name: self.dr})
        self.assertEqual(setup.own_file(self.t / "gen", self.mm.name), self.mm)
        self.assertEqual(setup.own_file(self.t / "gen", "x.gguf"), self.t / "gen" / "x.gguf")

    def test_none_and_off_guess_nothing(self):
        r = self.resolve(mmproj="none", draft="off")
        self.assertIsNone(r["mmproj"])
        self.assertIsNone(r["draft"])

    def test_a_given_file_must_be_a_gguf_that_exists(self):
        with mock.patch.object(setup, "fail", side_effect=SystemExit(2)) as f:
            with self.assertRaises(SystemExit):
                setup.own_input(str(self.t / "nope.gguf"), "--mmproj")
            self.assertIn("no such file", f.call_args[0][0])
            (self.t / "x.bin").write_bytes(b"x")
            with self.assertRaises(SystemExit):
                setup.own_input(str(self.t / "x.bin"), "--draft")
            self.assertIn("not a .gguf", f.call_args[0][0])
        self.assertEqual(setup.own_input(str(self.mm), "--mmproj"), self.mm.resolve())

    def test_only_with_gguf(self):
        argv = ["setup.py", "--mmproj", str(self.mm)]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                setup.main()
        self.assertIn("go with --gguf", err.getvalue())


class GgmlDrafter(unittest.TestCase):
    """--draft FILE on Momoe's ggml engine: in place of the base family's drafter file (its flag kept); a family that
    drafts with the layer inside its own file has none to replace."""

    def setUp(self):
        for p in (mock.patch.dict(setup.FAMILIES), mock.patch.dict(setup.MODELS), mock.patch.dict(setup.GGML_FAMILIES),
                  mock.patch.dict(setup.OWN_FILES, clear=True), mock.patch.object(setup, "_byo_record", None),
                  mock.patch.object(setup, "say")):
            p.start()
            self.addCleanup(p.stop)
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.dr = Path(self.d.name) / "my-drafter.gguf"
        self.dr.write_bytes(b"x" * 2048)

    def prepare(self, arch):
        r = {"where": "/gen", "label": "IQ2_XXS", "parts": [(None, "M-IQ2_XXS.gguf", 1000, None, Path("/gen/M-IQ2_XXS.gguf"))],
             "heads": [{"kv": {"general.architecture": arch}, "tensors": [], "data_start": 64}], "mmproj": None,
             "draft": (None, self.dr.name, 2048, None, self.dr), "repo": None, "commit": None}
        a = types.SimpleNamespace(gguf="x", family=None, model=None, gguf_dir=None, mmproj=None, draft="on",
                                  draft_file=self.dr)
        setup.OWN_FILES[self.dr.name] = self.dr
        with mock.patch.object(setup, "byo_resolve", return_value=r), mock.patch.object(setup, "check_companions"), \
                mock.patch.object(setup, "byo_strata_path", return_value=False), \
                mock.patch.object(setup, "byo_check", return_value={"arch": arch, "name": "M", "expert_bytes": 1e9,
                                                                    "ple": 1, "mtp": 0}):
            setup.byo_prepare(a)
        return setup.GGML_FAMILIES[setup.BYO]

    def test_in_place_of_the_familys_drafter(self):
        fam = self.prepare("hy_v4_flash")
        base = setup.GGML_FAMILIES["hy4flash"]["drafter"]
        self.assertEqual(fam["drafter"][:3], (self.dr.name, base[1], base[2]))
        self.assertEqual(setup.drafter_of(fam, setup.BYO, False, False)[0], f"your drafter file ({self.dr.name})")

    def test_a_family_without_a_drafter_file(self):
        with mock.patch.object(setup, "fail", side_effect=SystemExit(2)) as f:
            with self.assertRaises(SystemExit):
                self.prepare("glm5-next")
        self.assertIn("no separate drafter file", f.call_args[0][0])


class NoDraft(unittest.TestCase):
    """Your own GGUF on Strata's engine without a draft layer: a Qwen3.6-family file without its MTP layer (Flash-Next's
    draft layer, fetched before, is another model's: the engine refused to start), or --draft off."""

    def setUp(self):
        for p in (mock.patch.dict(setup.FAMILIES), mock.patch.dict(setup.MODELS), mock.patch.dict(setup.OWN_FILES, clear=True),
                  mock.patch.object(setup, "_byo_record", None), mock.patch.object(setup, "say")):
            p.start()
            self.addCleanup(p.stop)

    def prepare(self, arch, mtp, draft=None):
        r = {"where": "/gen", "label": "Q8_0", "parts": [(None, "M-Q8_0.gguf", 1000, None, Path("/gen/M-Q8_0.gguf"))],
             "heads": [{"kv": {"general.architecture": arch}, "tensors": [], "data_start": 64}], "mmproj": None,
             "draft": None, "repo": None, "commit": None}
        a = types.SimpleNamespace(gguf="x", family=None, model=None, gguf_dir=None, mmproj="none", draft=draft, draft_file=None)
        with mock.patch.object(setup, "byo_resolve", return_value=r), mock.patch.object(setup, "byo_strata_path", return_value=True), \
                mock.patch.object(setup, "byo_check", return_value={"arch": arch, "name": "M", "expert_bytes": 30e9, "ple": 0,
                                                                    "mtp": mtp}):
            setup.byo_prepare(a)
        return setup.FAMILIES[setup.BYO]

    def test_a_qwen36_file_without_its_mtp_layer(self):
        fam = self.prepare("qwen35moe", mtp=False)
        self.assertTrue(fam.get("no_draft"))
        self.assertFalse(fam["own_mtp"])

    def test_a_qwen36_file_with_it_drafts(self):
        fam = self.prepare("qwen35moe", mtp=True)
        self.assertFalse(fam.get("no_draft"))
        self.assertTrue(fam["own_mtp"])

    def test_draft_off_is_off(self):
        self.assertTrue(self.prepare("qwen35moe", mtp=True, draft="off").get("no_draft"))
        self.assertTrue(self.prepare("qwen4exp", mtp=False, draft="off").get("no_draft"))
        self.assertFalse(self.prepare("qwen4exp", mtp=False).get("no_draft"))


class EngineCheck(unittest.TestCase):
    """The engine's Qwen3.6 check takes a file without qwen35moe.nextn_predict_layers (no MTP layer: 0), as its layout
    reader does; the C++ guard is include/strata/artifact/gguf_reader.hpp (checked here as text, run end to end on
    firefly with such a file)."""

    def test_the_key_is_optional(self):
        src = (ROOT / "include" / "strata" / "artifact" / "gguf_reader.hpp").read_text()
        i = src.index("inline std::string check_architecture_qwen35moe")
        body = src[i:src.index("\n}\n", i)]
        keys = body[body.index("keys[] = {"):body.index("};")]
        self.assertNotIn("nextn_predict_layers", keys)
        self.assertIn("if (mtp && mtp->u >= nl->u)", body)


class Qwen4Trunk(unittest.TestCase):
    """Qwen4's trunk view (12-24 GB, a .gguf): beside the model, or with --leave-model-folder in the pack's folder."""

    def run_prepare(self, first, pack):
        def fake_run(cmd, **k):                        # the trunk view written as a stand-in; the rest not
            out = Path(cmd[cmd.index("--out") + 1])
            if out.name.endswith(".gguf.tmp"):
                out.write_bytes(b"x")
        with mock.patch.object(setup, "run", side_effect=fake_run), \
                mock.patch.object(setup, "say"), mock.patch.object(setup, "ok"), \
                mock.patch.object(setup, "prep_current", return_value=True), mock.patch.object(setup, "prep_write_stamp"):
            trunk, _ = setup.qwen4_strata_prepare(first, pack, quiet=True)
        return trunk

    def test_where_the_trunk_goes(self):
        with tempfile.TemporaryDirectory() as d:
            t = Path(d).resolve()
            gen, data = t / "gen", t / "data"
            gen.mkdir()
            (gen / "Q4.gguf").write_bytes(b"m")
            pack = data / "packs" / "q4"
            self.assertEqual(self.run_prepare(gen / "Q4.gguf", pack).parent, gen)          # the default: beside it
            with mock.patch.object(setup, "MARKS_DIR", data / "marks"), mock.patch.object(setup, "SETUP_DIRS", (data,)):
                trunk = self.run_prepare(gen / "Q4.gguf", pack)
            self.assertEqual(trunk.parent, pack)
            self.assertFalse((gen / "qwen4-35b-a3b-trunk40.gguf.tmp").exists())


class SetupJson(unittest.TestCase):
    """setup --json: stdout holds one JSON document (the result, or the error), the tools' output goes to stderr."""

    def run_setup(self, *args):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            env = {**__import__("os").environ, "HOME": d, "XDG_CONFIG_HOME": d, "APPDATA": d}
            r = subprocess.run([sys.executable, str(ROOT / "setup.py"), *args], capture_output=True, text=True, env=env,
                               timeout=120)
        return r.returncode, r.stdout

    def test_an_error_as_json(self):
        rc, out = self.run_setup("--json", "--mmproj", "/no/such.gguf")
        self.assertEqual(rc, 1)
        doc = json.loads(out)
        self.assertEqual((doc["schema"], doc["ok"]), (1, False))
        self.assertIn("no such file", doc["error"])

    def test_a_wrong_option_as_json(self):
        rc, out = self.run_setup("--json", "--no-such-option")
        self.assertEqual(rc, 2)
        self.assertFalse(json.loads(out)["ok"])

    def test_the_result_from_the_config_written(self):
        cfg = {"exe": "/x/momoe-cuda", "args": ["-m", "/g/M.gguf", "--ctx", "32768", "--mtp", "3"], "port": 8191, "gpu": 1,
               "model_name": "m", "vision": {"mmproj": "/g/mm.gguf"}}
        with mock.patch.object(setup, "_written_config", (Path("/c/studio-m.json"), cfg)), \
                mock.patch.object(setup, "JSON_WARNINGS", ["w"]):
            r = setup.json_result(0)
        self.assertEqual((r["ok"], r["config_name"], r["port"], r["gpu"], r["context"], r["images"], r["drafting"],
                          r["engine"], r["warnings"]), (True, "studio-m", 8191, 1, 32768, True, True, "momoe-cuda", ["w"]))


PC = {"os": "linux", "backend": "cuda", "unified_memory": False, "ram_gb": 62.0, "cpu": "x (AVX2)",
      "gpus": [{"index": 1, "name": "NVIDIA GeForce RTX 4070 Ti", "vram_gb": 12.0, "compute": "8.9", "unified": False}]}
SPARK = {**PC, "unified_memory": True, "ram_gb": 121.0,
         "gpus": [{"index": 0, "name": "NVIDIA GB10", "vram_gb": 119.7, "compute": "12.1", "unified": True}]}


class Catalog(unittest.TestCase):
    """momoe models --json: every family setup offers, its sizes' files as setup downloads them (repository, revision,
    path, bytes, SHA-256), setup's recommendation for this machine, the engine and the drafting it would use."""

    def doc(self, pc=PC, **kw):
        with mock.patch.object(setup, "machine", return_value=pc), mock.patch.object(setup, "release_info", return_value={}):
            return setup.catalog_json(kw.get("family"), kw.get("all_", False))

    def test_files_as_setup_downloads_them(self):
        f = self.doc(family="qwen36")["families"][0]
        z = next(z for z in f["sizes"] if z["id"] == "UD-IQ4_XS")
        model = [x for x in z["files"] if x["role"] == "model"]
        self.assertEqual(model[0]["repo"], "unsloth/Qwen3.6-35B-A3B-MTP-GGUF")
        self.assertEqual(len(model[0]["revision"]), 40)
        self.assertEqual(model[0]["bytes"], setup.momoe_files("qwen36", z["key"])[0][2])
        self.assertTrue(any(x["role"] == "mmproj" for x in z["files"]))
        self.assertEqual(sum(z["recommended"] for z in f["sizes"]), 1)

    def test_engines_and_drafting_by_machine(self):
        pc = {f["id"]: f for f in self.doc(all_=True)["families"]}
        self.assertEqual((pc["qwen"]["engine"], pc["qwen4"]["engine"], pc["gemma4"]["engine"]), ("strata", "strata-q4", "momoe-cuda"))
        self.assertTrue(pc["qwen"]["drafting"].get("from_checkpoint"))           # a PC: Strata's draft layer
        sp = {f["id"]: f for f in self.doc(SPARK, all_=True)["families"]}
        self.assertEqual(sp["qwen"]["engine"], "momoe-cuda")
        self.assertEqual((sp["qwen"]["drafting"]["kind"], sp["qwen"]["drafting"]["default_here"]), ("dflash2", "on"))
        self.assertEqual(sp["hy4flash"]["drafting"]["default_here"], "off")       # opt-in
        q4 = next(z for z in pc["qwen4"]["sizes"] if z["recommended"])
        draft = next(x for x in q4["files"] if x["role"] == "draft")
        self.assertFalse(draft["used_here"])                                     # the Spark's file, not the PC's

    def test_deepseek_lists_its_drafter_and_engram(self):
        # (its DSpark drafter was only named under "drafting", so a downloader working from "files" missed it)
        for pc, on in ((PC, False), (SPARK, True)):
            f = self.doc(pc, family="deepseek41")["families"][0]
            for z in f["sizes"]:
                draft = [x for x in z["files"] if x["role"] == "draft"]
                self.assertEqual([x["name"] for x in draft], [setup.DSV41_DSPARK])
                self.assertEqual((draft[0]["repo"], draft[0]["bytes"], draft[0]["sha256"]),
                                 ("unsloth/DeepSeek-V4.1-Flash-1017-GGUF", *setup.DSV41_ALL_FILES[setup.DSV41_DSPARK]))
                self.assertEqual(draft[0]["used_here"], on)
                table = [x for x in z["files"] if x["role"] == "table"]
                self.assertEqual([(x["name"], x["sha256"], x["flag"]) for x in table],
                                 [(setup.DSV41_ISTA_ENGRAM, setup.DSV41_ENGRAM_CONVERTED[1], "--engram")])
                self.assertEqual(len([x for x in z["files"] if x["role"] == "model"]), 5)

    def test_qwen4_with_pictures_runs_momoe_cuda_on_a_pc(self):
        f = self.doc(family="qwen4")["families"][0]
        self.assertEqual((f["engine"], f["engine_with_images"]), ("strata-q4", "momoe-cuda"))
        self.assertEqual(setup.engine_here("qwen4", PC, images=True)[0], "momoe-cuda")
        self.assertEqual(setup.engine_here("qwen4", SPARK, images=True)[0], "momoe-cuda")
        self.assertNotIn("engine_with_images", self.doc(SPARK, family="qwen4")["families"][0])   # (one engine there)

    def test_one_family_and_an_unknown_one(self):
        self.assertEqual([f["id"] for f in self.doc(family="gemma4")["families"]], ["gemma4"])
        self.assertFalse(self.doc(family="nope")["ok"])


class Inspect(unittest.TestCase):
    """momoe inspect FILE --json: architecture, whether it runs here and as what; a listed model's file recognised by
    its names and sizes; an image encoder or draft head of another width refused."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.t = Path(self.d.name)
        self.m = gguf(self.t / "M-Q8_0.gguf", [("general.architecture", 8, "qwen35moe"), ("qwen35moe.block_count", 4, 40),
                                               ("qwen35moe.embedding_length", 4, 2048)], experts(2, 8, 8))
        self.mm_ok = gguf(self.t / "mm-a.gguf", [("general.architecture", 8, "clip"), ("clip.vision.projection_dim", 4, 2048)], [])
        self.mm_bad = gguf(self.t / "mm-b.gguf", [("general.architecture", 8, "clip"), ("clip.vision.projection_dim", 4, 2560)], [])

    def inspect(self, *a):
        with mock.patch.object(setup, "machine", return_value=PC), mock.patch.object(setup, "say"):
            return setup.inspect_json(str(self.m), *a)

    def test_an_own_qwen36_file(self):
        d = self.inspect(None, None)
        self.assertEqual((d["ok"], d["arch"], d["family"], d["engine"], d["listed"], d["mtp_layers"]),
                         (True, "qwen35moe", "qwen36", "strata", None, 0))
        self.assertEqual(d["drafting"]["possible"], [])

    def test_companions(self):
        self.assertTrue(self.inspect(str(self.mm_ok), None)["images"]["mmproj"]["ok"])
        bad = self.inspect(str(self.mm_bad), None)["images"]["mmproj"]
        self.assertFalse(bad["ok"])
        self.assertIn("another model's encoder", bad["why"])

    def test_another_models_draft_layer(self):
        other = gguf(self.t / "mtp-Q4.gguf", [("general.architecture", 8, "qwen4exp"), ("general.name", 8, "Qwen4-35B-A3B"),
                                              ("qwen4exp.embedding_length", 4, 2048)], [])
        kv = {"general.architecture": "qwen35moe", "qwen35moe.embedding_length": 2048, "general.name": "Qwen3.6-35B-A3B"}
        c = setup.companion_check(str(other), kv, "draft", ["mtp (in the file)"])
        self.assertFalse(c["ok"])
        self.assertIn("qwen4exp draft layer", c["why"])
        self.assertFalse(setup.companion_check(str(other), kv, "draft", [])["ok"])           # no drafter at all
        own = gguf(self.t / "mtp-Q36.gguf", [("general.architecture", 8, "qwen35moe"), ("general.name", 8, "Qwen3.6-35B-A3B"),
                                             ("qwen35moe.embedding_length", 4, 2048)], [])
        self.assertTrue(setup.companion_check(str(own), kv, "draft", ["mtp"])["ok"])
        unknown = gguf(self.t / "mtp-x.gguf", [("general.architecture", 8, "qwen35moe")], [])
        self.assertIsNone(setup.companion_check(str(unknown), kv, "draft", ["mtp"])["ok"])  # no width: not checked

    def test_an_encoder_named_for_another_model(self):
        enc = gguf(self.t / "mm-q4.gguf", [("general.architecture", 8, "clip"), ("general.name", 8, "Qwen4-35B-A3B"),
                                           ("clip.vision.projection_dim", 4, 2048)], [])
        kv = {"general.architecture": "qwen35moe", "qwen35moe.embedding_length": 2048, "general.name": "Qwen3.6-35B-A3B"}
        c = setup.companion_check(str(enc), kv, "mmproj")
        self.assertEqual((c["ok"], c["same_model"]), (True, False))
        self.assertIn("Qwen4-35B-A3B", c["note"])

    def test_setup_refuses_another_models_draft(self):
        other = gguf(self.t / "mtp-Q4.gguf", [("general.architecture", 8, "qwen4exp"), ("qwen4exp.embedding_length", 4, 2048)], [])
        a = types.SimpleNamespace(mmproj=None, draft_file=other)
        kv = {"general.architecture": "qwen35moe", "qwen35moe.embedding_length": 2048}
        with mock.patch.object(setup, "fail", side_effect=SystemExit(2)) as f, self.assertRaises(SystemExit):
            setup.check_companions(a, kv)
        self.assertIn("qwen4exp draft layer", f.call_args[0][0])

    def test_not_a_model_momoe_runs(self):
        other = gguf(self.t / "Q.gguf", [("general.architecture", 8, "qwen2")], [])
        with mock.patch.object(setup, "machine", return_value=PC), mock.patch.object(setup, "say"):
            d = setup.inspect_json(str(other), None, None)
        self.assertEqual((d["ok"], d["runs"]), (True, False))
        self.assertIn("qwen2", d["why_not"])

    def test_a_listed_models_files(self):
        name, size = "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", setup.momoe_files("qwen36", "Qwen3.6-UD-IQ4_XS")[0][2]
        self.assertEqual(setup.listed_match([name], [size]), ("qwen36", "Qwen3.6-UD-IQ4_XS"))
        self.assertIsNone(setup.listed_match([name], [size - 1]))                # another size: not that file


class Options(unittest.TestCase):
    """momoe options --json: every option setup takes for the model, applying or not (and why) by its engine here."""

    def doc(self, pc=PC, **a):
        ns = types.SimpleNamespace(**{"gguf": None, "family": None, "model": None, "gpu": None, **a})
        ap = __import__("argparse").ArgumentParser()
        with mock.patch.object(setup, "machine", return_value=pc), mock.patch.object(setup, "release_info", return_value={}):
            return setup.options_json(ns, ap)

    def flags(self, d):
        return {o["flag"]: o for o in d["options"]}

    def test_flash_next_on_strata(self):
        o = self.flags(self.doc(family="qwen", model="IQ3_XXS"))
        self.assertTrue(o["--kv"]["applies"] and o["--tail-skip"]["applies"] and o["--low-ram"]["applies"])
        self.assertFalse(o["--layer-split"]["applies"])
        self.assertFalse(o["--draft"]["applies"])                                # Strata's engine always drafts it
        self.assertTrue(o["--draft-vocab"]["applies"])

    def test_a_ggml_family(self):
        o = self.flags(self.doc(family="glm53", model="UD-IQ2_XXS"))
        self.assertFalse(o["--kv"]["applies"])
        self.assertIn("why", o["--kv"])
        self.assertEqual(o["--draft"]["default"], "off")                         # card_no_draft on a separate card
        sp = self.flags(self.doc(SPARK, family="glm53", model="UD-IQ2_XXS"))
        self.assertEqual(sp["--draft"]["default"], "on")

    def test_every_option_listed_once(self):
        d = self.doc(family="ornith", model="IQ4_XS")
        names = [o["flag"] for o in d["options"]]
        self.assertEqual(len(names), len(set(names)))
        for f in ("--context", "--vision", "--vision-tokens", "--draft", "--parallel", "--restore-thinking"):
            self.assertIn(f, names)
        self.assertEqual(d["estimate"]["ram_gb"], setup.momoe_sizes("ornith")["Ornith-1.5-IQ4_XS"][1])

    def test_without_a_model(self):
        self.assertFalse(self.doc()["ok"])


class UpdateCheck(unittest.TestCase):
    """--update: a --gguf config made by an older setup's rules is named (it is not rewritten: its options are not in it)."""

    def test_flash_next_draft_layer_on_a_qwen36_file(self):
        with tempfile.TemporaryDirectory() as d:
            m = model(Path(d) / "M.gguf", "qwen35moe")
            cfg = {"byo": {"source": str(m)}, "args": ["--spec", "4", "--mtp", "/x/mtp/rt"]}
            with mock.patch.object(setup, "machine", return_value=PC), mock.patch.object(setup, "say"):
                self.assertIn("Flash-Next's draft layer", setup.byo_stale(cfg))
                self.assertIsNone(setup.byo_stale({**cfg, "args": ["--spec", "4"]}))
        self.assertIsNone(setup.byo_stale({"args": []}))                         # a listed model's config


class Progress(unittest.TestCase):
    def test_json_lines(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "p.jsonl"
            with mock.patch.object(setup, "PROGRESS", str(f)), mock.patch.object(setup, "_progress_at", {}), \
                    mock.patch.object(setup, "say"):
                setup.step(4, "the engine")
                setup.progress("bytes", what="x.gguf", done=1, total=10)
                setup.progress("bytes", what="x.gguf", done=2, total=10)          # (within a second: left out)
                setup.progress("bytes", what="x.gguf", done=10, total=10)         # (the end: always)
            lines = [json.loads(x) for x in f.read_text().splitlines()]
        self.assertEqual([(x["event"], x.get("step"), x.get("done")) for x in lines],
                         [("step", 4, None), ("bytes", None, 1), ("bytes", None, 10)])

    def test_nothing_without_the_option(self):
        with mock.patch.object(setup, "PROGRESS", None):
            setup.progress("step", step=1, name="x")                            # (no file, no error)


class QwenPictures(unittest.TestCase):
    """Your own Qwen3.6-family GGUF reads a picture with the family's 1,024 image tokens, as a listed one does (it
    misread a small picture's text at the default 300)."""

    def test_by_its_base(self):
        with mock.patch.object(setup, "_byo_record", {"base": "qwen36"}):
            self.assertTrue(setup.qwen35_vision("byo"))
        with mock.patch.object(setup, "_byo_record", {"base": "glm53"}):
            self.assertFalse(setup.qwen35_vision("byo"))
        with mock.patch.object(setup, "_byo_record", None):
            self.assertFalse(setup.qwen35_vision("byo"))
            self.assertTrue(setup.qwen35_vision("ornith"))
            self.assertFalse(setup.qwen35_vision("unsloth"))
            self.assertTrue(setup.qwen35_vision("qwen4"))                         # (300 tokens misread a word)


class Marks(unittest.TestCase):
    """--leave-model-folder: a file outside setup's folders gets its finish mark in <data>/marks/; setup's own files
    keep theirs beside them; without the option every mark is beside its file, as before."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.t = Path(self.d.name).resolve()
        self.data, self.app = self.t / "data", self.t / "app" / "gen"
        (self.data / "models" / "x").mkdir(parents=True)
        self.app.mkdir(parents=True)
        self.theirs = self.app / "M.gguf"
        self.theirs.write_bytes(b"m" * 64)
        self.ours = self.data / "models" / "x" / "M.gguf"
        self.ours.write_bytes(b"m" * 64)
        self.ps = [mock.patch.object(setup, "say"), mock.patch.object(setup, "warn")]
        for p in self.ps:
            p.start()
            self.addCleanup(p.stop)

    def leave(self):
        for p in (mock.patch.object(setup, "MARKS_DIR", self.data / "marks"),
                  mock.patch.object(setup, "SETUP_DIRS", (self.data, self.t / "momoe"))):
            p.start()
            self.addCleanup(p.stop)

    def test_default_beside_the_file(self):
        setup.mark(self.theirs)
        self.assertTrue((self.app / "M.gguf.done").exists())
        self.assertTrue(setup.done(self.theirs))

    def test_outside_files_marked_in_the_data_folder(self):
        self.leave()
        setup.mark(self.theirs, "sha256 abc")
        self.assertEqual(sorted(p.name for p in self.app.iterdir()), ["M.gguf"])   # nothing written beside it
        m = setup.mark_file(self.theirs)
        self.assertEqual(m.parent.parent, self.data / "marks")
        self.assertEqual(m.read_text(), "sha256 abc")
        self.assertTrue(setup.done(self.theirs))
        setup.mark(self.ours)
        self.assertTrue((self.data / "models" / "x" / "M.gguf.done").exists())     # setup's own: beside it

    def test_the_checksum_result_is_kept_there(self):
        self.leave()
        import hashlib
        sha = hashlib.sha256(self.theirs.read_bytes()).hexdigest()
        setup.verify_sha256(self.theirs, 64, sha, own=True)
        self.assertFalse((self.app / "M.gguf.done").exists())
        with mock.patch.object(setup, "_hash_file") as h:          # the second run reads the result, no hashing
            setup.verify_sha256(self.theirs, 64, sha, own=True)
        h.assert_not_called()

    def test_two_folders_with_the_same_file_name(self):
        self.leave()
        other = self.t / "app2" / "M.gguf"
        other.parent.mkdir()
        other.write_bytes(b"n")
        setup.mark(self.theirs)
        self.assertFalse(setup.done(other))
        self.assertNotEqual(setup.mark_file(self.theirs), setup.mark_file(other))


if __name__ == "__main__":
    unittest.main()
