"""Setup's route tail skip question (--tail-skip ask|on|off): what the config's "env" gets, and the answer a setup run
again recommends.  No GPU, no downloads: python tools/test_setup_tail_skip.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup  # noqa: E402


class TailSkipEnv(unittest.TestCase):
    def test_on_leaves_the_config_as_before(self):
        self.assertEqual(setup.tail_skip_env("on", {}), {})
        self.assertEqual(setup.tail_skip_env("on", {"STRATA_HC_Q8": "1"}), {"STRATA_HC_Q8": "1"})

    def test_off_writes_zero(self):
        self.assertEqual(setup.tail_skip_env("off", {}), {"STRATA_ROUTE_TAIL_SKIP": "0"})

    def test_on_overrides_setups_own_off(self):          # Unsloth's files with every expert in RAM
        self.assertEqual(setup.tail_skip_env("on", {"STRATA_ROUTE_TAIL_SKIP": "0"}), {"STRATA_ROUTE_TAIL_SKIP": "7"})

    def test_the_env_given_is_not_changed(self):
        env = {"STRATA_ROUTE_TAIL_SKIP": "0"}
        setup.tail_skip_env("on", env)
        self.assertEqual(env, {"STRATA_ROUTE_TAIL_SKIP": "0"})


class SavedTailSkip(unittest.TestCase):
    def saved(self, cfg):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            if cfg is not None:
                p.write_text(json.dumps(cfg))
            return setup.saved_tail_skip(p)

    def test_cases(self):
        self.assertIsNone(self.saved(None))                                  # no earlier config
        self.assertIsNone(self.saved({"args": []}))                          # the default
        self.assertEqual(self.saved({"env": {"STRATA_ROUTE_TAIL_SKIP": "0"}}), "off")
        self.assertEqual(self.saved({"env": {"STRATA_ROUTE_TAIL_SKIP": "7"}}), "on")
        self.assertIsNone(self.saved({"env": None}))


if __name__ == "__main__":
    unittest.main()
