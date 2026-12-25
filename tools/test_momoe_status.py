"""tools/test_momoe_status.py - `momoe status --json`: one JSON object and nothing else on stdout, for a program that
starts and watches Momoe; stopped (exit 3, the last config), starting (no answer from /health yet) and ready (the
server's figures); the API key is never printed; the text form is unchanged."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import momoe  # noqa: E402


class StatusJson(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.t = Path(self.d.name).resolve()
        self.ps = [mock.patch.object(momoe, "ROOT", self.t), mock.patch.object(momoe, "STATE_DIR", self.t / ".momoe"),
                   mock.patch.object(momoe, "STATE", self.t / ".momoe" / "server.json")]
        for p in self.ps:
            p.start()
        (self.t / "config").mkdir()
        (self.t / ".momoe").mkdir()
        self.cfg = self.t / "config" / "strata-x.json"
        self.cfg.write_text(json.dumps({"model_name": "x-model"}))

    def tearDown(self):
        for p in self.ps:
            p.stop()
        self.d.cleanup()

    def status(self, *args, health=None, alive=True):
        out = io.StringIO()
        with mock.patch.object(momoe, "health", return_value=health), mock.patch.object(momoe, "alive", return_value=alive), \
                contextlib.redirect_stdout(out):
            rc = momoe.cmd_status(list(args))
        return rc, out.getvalue()

    def serve(self, **extra):
        momoe.STATE.write_text(json.dumps({"pid": os.getpid(), "port": 8297, "config": str(self.cfg), "host": "0.0.0.0",
                                           "model": "x-model", "log": "/tmp/x.log", "started": 1000.0, **extra}))

    def test_stopped(self):
        (self.t / ".momoe" / "last.json").write_text(json.dumps({"config": str(self.cfg)}))
        rc, out = self.status("--json")
        self.assertEqual(rc, 3)
        info = json.loads(out)
        self.assertEqual((info["running"], info["ready"], info["state"]), (False, False, "stopped"))
        self.assertEqual(info["last_config"], str(self.cfg))
        self.assertNotIn("pid", info)

    def test_starting(self):
        self.serve()
        rc, out = self.status("--json", health=None)
        self.assertEqual(rc, 0)
        info = json.loads(out)
        self.assertEqual((info["running"], info["ready"], info["state"]), (True, False, "starting"))
        self.assertEqual(info["base_url"], "http://127.0.0.1:8297")      # 0.0.0.0: reached on this PC at 127.0.0.1
        self.assertEqual(info["openai_url"], "http://127.0.0.1:8297/v1")
        self.assertNotIn("max_context", info)

    def test_ready_never_shows_the_key(self):
        self.serve(api_key="sekrit")
        rc, out = self.status("--json", health={"status": "ok", "max_context": 32768, "images": True, "api_key": True,
                                                 "loaded": True})
        self.assertEqual(rc, 0)
        self.assertNotIn("sekrit", out)
        info = json.loads(out)
        self.assertEqual(info["state"], "ready")
        self.assertEqual((info["model"], info["config_name"], info["port"]), ("x-model", "strata-x", 8297))   # (the stem, as setup --json)
        self.assertEqual((info["max_context"], info["images"], info["api_key_required"]), (32768, True, True))
        self.assertGreater(info["uptime_s"], 0)

    def test_release_version(self):
        (self.t / "RELEASE.json").write_text(json.dumps({"version": "0.1.3"}))
        info = json.loads(self.status("--json")[1])
        self.assertEqual((info["version"], info["release"]), ("0.1.3", True))
        (self.t / "RELEASE.json").unlink()
        info = json.loads(self.status("--json")[1])
        self.assertEqual((info["version"], info["release"]), (None, False))

    def test_text_form_unchanged_and_bad_option(self):
        self.serve()
        rc, out = self.status(health={"max_context": 32768})
        self.assertEqual(rc, 0)
        self.assertIn("Model:   x-model  (strata-x.json)", out)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()), \
                contextlib.redirect_stdout(io.StringIO()):
            momoe.cmd_status(["--jsn"])


class StartHelp(unittest.TestCase):
    def test_start_help_starts_nothing(self):
        out = io.StringIO()
        with mock.patch.object(momoe, "start_config", side_effect=AssertionError("started")), \
                mock.patch.object(momoe, "pick_config", side_effect=AssertionError("asked")), contextlib.redirect_stdout(out):
            self.assertEqual(momoe.cmd_start(["--help"]), 0)
            self.assertEqual(momoe.cmd_start(["swift", "-h"]), 0)
        self.assertIn("momoe start [CONFIG] [options]", out.getvalue())


if __name__ == "__main__":
    unittest.main()
