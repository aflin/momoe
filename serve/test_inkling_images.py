"""Inkling-2-Mini's pictures, the server side: the picture files reach its engine as image= keys (spaces and % encoded),
only for its engine, and the size cap's default.  No GPU."""
import unittest

from serve import inkling_kind, server


class Images(unittest.TestCase):
    def test_image_keys_only_for_the_inkling_engine(self):
        s = {"temperature": 0.5, "strata_inkling_images": ["/tmp/a b%.png", "/tmp/c.jpg"]}
        keys = server.StrataEngine.sampling_keys(s, inkling=True)
        self.assertIn(" image=/tmp/a%20b%25.png", keys)
        self.assertTrue(keys.endswith(" image=/tmp/c.jpg"))
        self.assertNotIn("image=", server.StrataEngine.sampling_keys(s))

    def test_a_later_pass_keeps_the_prompt_checkpoint(self):
        # a thinking budget's wrap-up pass sends ckpt=0, so the engine keeps the checkpoint of the request's first pass
        self.assertTrue(server.StrataEngine.sampling_keys({"strata_keep_ckpt": True}, inkling=True).endswith(" ckpt=0"))
        self.assertNotIn("ckpt", server.StrataEngine.sampling_keys({}, inkling=True))
        self.assertNotIn("ckpt=0", server.StrataEngine.sampling_keys({"strata_keep_ckpt": True}))

    def test_cap_default(self):
        self.assertEqual(inkling_kind.image_cap_pixels({}, environ={}), 800_000)
        self.assertEqual(inkling_kind.image_cap_pixels({"inkling_image_max_mp": 0}, environ={}), 0)
        with self.assertRaises(ValueError):
            inkling_kind.image_cap_pixels({"inkling_image_max_mp": "big"}, environ={})


if __name__ == "__main__":
    unittest.main()
