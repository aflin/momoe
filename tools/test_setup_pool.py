"""setup --pool-gib: the user's own expert pool, kept in the config and over a later setup (an upgrade).
python tools/test_setup_pool.py"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

METAL = "/x/build-metal/momoe-metal"


def cfg(pool=8, exe=METAL):
    args = ["-m", "/m/model.gguf", "--ctx", "65536"] + (["--pool-gib", str(pool), "--nocache"] if pool else []) + ["--mtp", "1"]
    return {"exe": exe, "args": args, "model_name": "qwen4-35b-a3b-ud-iq3_xxs", "port": 8190}


class PoolGib(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.p = Path(self.d.name) / "studio-qwen4.json"
        for name in ("say", "ok", "warn"):
            m = mock.patch.object(setup, name)
            setattr(self, name, m.start())
            self.addCleanup(m.stop)

    def write(self, c, arg):
        with mock.patch.object(setup, "POOL_ARG", arg):
            setup.write_setup_config(self.p, c)
        return json.loads(self.p.read_text(encoding="utf-8"))

    @staticmethod
    def pool(c):
        a = c["args"]
        return a[a.index("--pool-gib") + 1] if "--pool-gib" in a else None

    def test_given_replaces_setups_choice(self):
        c = self.write(cfg(8), 11)
        self.assertEqual((self.pool(c), c["pool_gib"], c["args"].count("--nocache")), ("11", 11, 1))

    def test_kept_when_setup_runs_again(self):
        self.write(cfg(8), 11)
        c = self.write(cfg(5), None)                    # (an upgrade: setup chose 5 this time)
        self.assertEqual((self.pool(c), c["pool_gib"]), ("11", 11))

    def test_setup_goes_back_to_setups_choice(self):
        self.write(cfg(8), 11)
        c = self.write(cfg(5), "setup")
        self.assertEqual((self.pool(c), "pool_gib" in c), ("5", False))
        c = self.write(cfg(6), None)                    # (and stays so)
        self.assertEqual(self.pool(c), "6")

    def test_added_where_setup_chose_none(self):
        c = self.write(cfg(None), 7.5)                  # (every expert fitted: setup wrote no pool)
        self.assertEqual((self.pool(c), "--nocache" in c["args"]), ("7.5", True))
        c = self.write(cfg(None, "/x/build-cuda/momoe-cuda"), 9)
        self.assertEqual((self.pool(c), "--nocache" in c["args"]), ("9", False))

    def test_another_engine_is_left_alone(self):
        c0 = {"exe": "/x/build/strata", "args": ["-m", "/m/a.gguf"], "model_name": "qwen3-next-80b-a3b-iq3_xxs"}
        c = self.write(dict(c0, args=list(c0["args"])), 10)
        self.assertEqual(c["args"], c0["args"])
        self.assertTrue(self.warn.called)

    def test_no_option_no_change(self):
        c = self.write(cfg(8), None)
        self.assertEqual((self.pool(c), "pool_gib" in c), ("8", False))

    def test_values(self):
        self.assertEqual(setup.pool_gib_arg("10"), 10)
        self.assertEqual(setup.pool_gib_arg("7.5"), 7.5)
        self.assertEqual(setup.pool_gib_arg("Setup"), "setup")
        for bad in ("0", "-3", "ten", "auto"):
            with self.subTest(v=bad), self.assertRaises(argparse.ArgumentTypeError):
                setup.pool_gib_arg(bad)


if __name__ == "__main__":
    unittest.main()
