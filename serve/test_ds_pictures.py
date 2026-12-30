"""serve/ds_pictures.py: DeepSeek-V4.1-Flash-1214's pictures for strata-dsv41 (the engine's own vision tower): the span a
picture takes, the resize, the INFO line, and the DSI1 file the GENI line names.  No engine, no GPU:
PYTHONPATH=. python serve/test_ds_pictures.py"""
from __future__ import annotations

import io
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import ds_pictures as dp  # noqa: E402

TOK = 129264


def png(w, h, color=(10, 200, 30), mode="RGB"):
    from PIL import Image
    b = io.BytesIO()
    Image.new(mode, (w, h), color if mode == "RGB" else color + (0,)).save(b, "PNG")
    return b.getvalue()


class Geometry(unittest.TestCase):
    def test_span(self):
        self.assertEqual(dp.span_length(672, 672), 16 * 17 + 2)           # 48 patches a side, 16 cells, a newline each
        self.assertEqual(dp.span_length(42, 42), 1 * 2 + 2)

    def test_fit_within_the_limit(self):
        for w, h in ((4000, 3000), (100, 2000), (5000, 40)):
            fw, fh = dp.fit_size(w, h)
            self.assertEqual((fw % 42, fh % 42), (0, 0))
            self.assertLessEqual(dp.span_length(fw, fh), dp.MAX_TOKENS)
        self.assertEqual(dp.fit_size(672, 672), (672, 672))                 # (a fitting picture is kept as it is)

    def test_from_info(self):
        self.assertIsNone(dp.DsPictures.from_info({"vision": "off"}))
        self.assertIsNone(dp.DsPictures.from_info({}))
        v = dp.DsPictures.from_info({"vision": "ds4", "image_token": str(TOK), "vision_patch": "14", "vision_merge": "3",
                                     "vision_max_tokens": "512", "vision_min_pixels": "0"})
        self.assertEqual((v.image_token, v.max_tokens, v.patch, v.merge), (TOK, 512, 14, 3))


class Build(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.v = dp.DsPictures(TOK, tmp_dir=self.d.name)

    def test_two_pictures(self):
        a, b = png(672, 672), png(84, 42, mode="RGBA")
        ids = [1, 2, TOK, 3, TOK, 4]
        count, none = self.v.build(ids, [a, b], count_only=True)
        self.assertIsNone(none)
        out, path = self.v.build(ids, [a, b])
        self.assertEqual(out, count)
        n1, n2 = dp.span_length(672, 672), dp.span_length(84, 42)
        self.assertEqual(out, [1, 2] + [TOK] * n1 + [3] + [TOK] * n2 + [4])
        raw = Path(path).read_bytes()
        self.assertEqual(raw[:4], b"DSI1")
        self.assertEqual(struct.unpack_from("<i", raw, 4)[0], 2)
        start, w, h = struct.unpack_from("<qii", raw, 8)
        self.assertEqual((start, w, h), (2, 672, 672))
        off = 8 + 16 + w * h * 3
        start, w, h = struct.unpack_from("<qii", raw, off)
        self.assertEqual((start, w, h), (2 + n1 + 1, 84, 42))
        self.assertEqual(raw[off + 16:off + 19], bytes((255, 255, 255)))     # (a transparent picture: over white)
        self.assertEqual(len(raw), off + 16 + w * h * 3)
        os.unlink(path)

    def test_counts_must_match(self):
        with self.assertRaises(ValueError):
            self.v.build([1, TOK, TOK], [png(42, 42)], count_only=True)
        with self.assertRaises(ValueError):
            self.v.build([1, 2], [png(42, 42)], count_only=True)

    def test_a_picture_that_is_not_one(self):
        with self.assertRaises(ValueError):
            self.v.build([TOK], [b"not a picture"])


if __name__ == "__main__":
    unittest.main()
