"""Upgrades never refuse, delete or download again a model file an earlier MoMoE installed.

data/released_files.json (tools/released_files.py) holds every file any MoMoE commit pinned.  This checks, without a
GPU or a download, that the current setup still takes each of them as what it was: recognised as its listed model
(--gguf FILE, Rampart Studio's way), accepted where it lies (--gguf-dir and setup's own folders), not "repaired" into
the current file, not downloaded over; and that a config of every family is adopted as that family by a new copy.
python tools/test_setup_upgrade.py"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

RECORD = json.loads((ROOT / "data" / "released_files.json").read_text(encoding="utf-8"))["files"]


def offered_now() -> set:
    d = setup.catalog_json(None, True)
    return {(x["name"], x["bytes"], x["sha256"]) for f in d["families"] for z in f["sizes"] for x in z["files"]
            if x.get("sha256")}


def earlier() -> list:
    return [(n, v["bytes"], v["sha256"]) for n, vs in RECORD.items() for v in vs if v.get("offered_now") is False]


class Record(unittest.TestCase):
    def test_every_file_offered_now_is_in_the_record(self):
        # (a pin changed without `python tools/released_files.py`: its earlier version would not be known)
        have = {(n, v["bytes"], v["sha256"]) for n, vs in RECORD.items() for v in vs}
        missing = sorted(offered_now() - have)
        self.assertEqual(missing, [], "run: python tools/released_files.py")

    def test_every_earlier_version_is_known_to_setup(self):
        known = {(n, s, h) for n, vs in setup.PREVIOUS_FILES.items() for s, h, _ in vs}
        self.assertEqual(sorted(set(earlier()) - known), [])

    def test_a_version_offered_now_is_never_an_earlier_one(self):
        # (five families' image encoders are all mmproj-BF16.gguf: none is taken for an earlier version of another's)
        now = offered_now()
        prev = {(n, s, h) for n, vs in setup.PREVIOUS_FILES.items() for s, h, _ in vs}
        self.assertEqual(sorted(prev & now), [])


class Recognised(unittest.TestCase):
    def test_a_listed_model_at_an_earlier_version_is_still_that_model(self):
        checked = 0
        for family in dict.fromkeys([*setup.FAMILIES, *setup.GGML_FAMILIES]):
            if family == setup.BYO:
                continue
            for q in setup.momoe_sizes(family):
                try:
                    files = setup.momoe_files(family, q)
                except (KeyError, SystemExit):
                    continue
                names = [nm for _u, nm, _s, _h in files]
                for i, n in enumerate(names):
                    for s, h, _ in setup.PREVIOUS_FILES.get(n, ()):
                        sizes = [sz for _u, _n, sz, _h in files]
                        sizes[i] = s
                        with self.subTest(family=family, size=q, file=n, bytes=s):
                            hit = setup.listed_match(names, sizes)
                            self.assertIsNotNone(hit)
                            self.assertEqual(hit[1], q)
                        checked += 1
        self.assertGreaterEqual(checked, 3)               # (Qwen4's three first files of 2026-12-04, so far)

    def test_deepseek_1017_four_shard_sets(self):
        fam = setup.MULTI_FILE_FAMILIES["deepseek41"]
        for q, md in fam["models"].items():
            if not md.get("shards") or md.get("recipe") != "ista":
                continue
            with self.subTest(size=q):
                sizes = [setup.DSV41_ISTA_FILES[n][0] for n in md["shards"]]
                self.assertEqual(setup.listed_match(md["shards"], sizes), ("deepseek41", q))


class Accepted(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.t = Path(self.d.name)
        p = mock.patch.object(setup, "fail", side_effect=AssertionError("refused"))
        p.start()
        self.addCleanup(p.stop)
        for name in ("say", "warn", "ok"):
            q = mock.patch.object(setup, name)
            q.start()
            self.addCleanup(q.stop)

    def current_pin(self, name):
        for _f, _q, files in self.all_files():
            for _u, n, s, h in files:
                if n == name and s and h:
                    return s, h
        return None

    @staticmethod
    def all_files():
        for family in dict.fromkeys([*setup.FAMILIES, *setup.GGML_FAMILIES]):
            if family == setup.BYO:
                continue
            for q in setup.momoe_sizes(family):
                try:
                    yield family, q, setup.momoe_files(family, q)
                except (KeyError, SystemExit):
                    continue

    def test_an_earlier_version_with_its_mark_passes_the_current_pin(self):
        n_ok = 0
        for name, s, h in earlier():
            pin = self.current_pin(name)
            if pin is None:
                continue                                # (a file no family offers now: nothing to check it against)
            for own in (True, False):
                with self.subTest(file=name, own=own):
                    f = self.t / ("own" if own else "setup") / name
                    f.parent.mkdir(exist_ok=True)
                    f.write_bytes(b"")
                    setup.mark_file(f).write_text(f"sha256 {h}", encoding="utf-8")
                    if not own and name in setup.REPLACE_PREVIOUS:
                        self.assertIsNotNone(setup.previous_version(f))   # (replaced by fetch_extra, not refused here)
                    else:
                        setup.verify_sha256(f, *pin, own=own)
                        self.assertTrue(f.exists())
                    n_ok += 1
        self.assertGreater(n_ok, 3)

    def test_a_same_size_earlier_version_is_not_repaired(self):
        old = b"an earlier version"
        f = self.t / "x.gguf"
        f.write_bytes(old)
        prev = {"x.gguf": [(len(old), hashlib.sha256(old).hexdigest(), "the earlier one")]}
        repaired = []
        with mock.patch.dict(setup.PREVIOUS_FILES, prev):
            setup.verify_sha256(f, len(old), "0" * 64, repair=lambda: repaired.append(1))
        self.assertEqual((repaired, f.read_bytes()), ([], old))

    def test_download_does_not_overwrite_an_unmarked_earlier_version(self):
        old = b"an earlier version!"
        f = self.t / "y.gguf"
        f.write_bytes(old)
        prev = {"y.gguf": [(len(old), hashlib.sha256(old).hexdigest(), "the earlier one")]}
        with mock.patch.dict(setup.PREVIOUS_FILES, prev), mock.patch.object(setup, "_urlopen", side_effect=AssertionError("network")):
            setup.download("https://example.invalid/y.gguf", f, pin=(99, "0" * 64))
        self.assertEqual(f.read_bytes(), old)

    def test_a_file_the_pinned_revision_lost_is_not_deleted_again(self):
        f = self.t / "z.gguf"
        f.write_bytes(b"from main")
        setup.mark(f, f"sha256 {hashlib.sha256(b'from main').hexdigest()} {setup.FROM_MAIN}")
        setup.verify_sha256(f, 9, "0" * 64)
        self.assertTrue(f.exists())


class Adopted(unittest.TestCase):
    def test_every_family_config_is_adopted_as_itself(self):
        n = 0
        with tempfile.TemporaryDirectory() as d:
            for family, fam in {**setup.GGML_FAMILIES, **setup.MULTI_FILE_FAMILIES, **setup.INKLING_FAMILIES}.items():
                if family in setup.FAMILIES or not fam.get("tag"):
                    continue
                sizes = (list(setup.INKLING_FAMILIES[family]["models"]) if family in setup.INKLING_FAMILIES else
                         list(setup.momoe_sizes(family)) if family in setup.GGML_FAMILIES else list(fam["models"]))
                for q in sizes:
                    tag = fam["tag"] + setup.size_of(q)
                    p = Path(d) / f"{tag}.json"
                    p.write_text(json.dumps({"setup_tag": tag, "args": []}), encoding="utf-8")
                    with self.subTest(family=family, size=q):
                        ch = setup.choices_from_config(p)
                        self.assertEqual((ch["family"], ch["model"]), (family, q))
                    n += 1
        self.assertGreater(n, 20)

    def test_qwen4_is_not_flash_next(self):
        # (0.1.9: qwen4-35b-UD-IQ3_XXS was adopted as Flash-Next IQ3_XXS, a 75.8 GB download of another model)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            p.write_text(json.dumps({"setup_tag": "qwen4-35b-UD-IQ3_XXS", "args": []}), encoding="utf-8")
            self.assertEqual(setup.choices_from_config(p)["family"], "qwen4")


if __name__ == "__main__":
    unittest.main()
