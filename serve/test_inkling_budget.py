"""Inkling-2-Mini's thinking budget, the parser side: reasoning_now while a thinking block is open, clean only where no
tag is half read, and the wrap-up closing the block so the answer follows.  No GPU."""
import unittest

from serve import inkling_dialect, server
from serve.frontend import InklingOutputParser

M, T, X, E = inkling_dialect.MSG_MODEL, inkling_dialect.CONTENT_THINK, inkling_dialect.CONTENT_TEXT, inkling_dialect.END_MSG


class Budget(unittest.TestCase):
    def test_reasoning_now_and_clean(self):
        p = InklingOutputParser()
        p.feed(M + T + "Let me think")
        self.assertTrue(p.reasoning_now)
        self.assertTrue(p.clean)
        p.feed("<|end_mes")                               # half a tag: not a point to close at
        self.assertFalse(p.clean)

    def test_wrap_up_closes_the_thinking_and_the_answer_follows(self):
        p = InklingOutputParser()
        evs = p.feed(M + T + "Thinking about it")
        evs += p.feed(p.wrap_up)                       # (its end waits one token: think_end, not yet clean)
        self.assertFalse(p.clean)
        evs += p.feed(M + X + "The answer.")
        self.assertFalse(p.reasoning_now)
        evs += p.feed(E) + p.finish("stop")
        text = "".join(e.text for e in evs if e.kind == "content")
        thought = "".join(e.text for e in evs if e.kind == "reasoning")
        self.assertEqual(text, "The answer.")
        self.assertIn("long enough", thought)

    def test_default_budget_by_level(self):
        self.assertEqual(server.INKLING_BUDGET_BY_EFFORT["low"], 2048)
        self.assertLess(server.INKLING_REWRAP_BUDGET, server.INKLING_BUDGET_BY_EFFORT["none"])
        self.assertEqual(server.INKLING_ANSWER_OPENER, M + X)


if __name__ == "__main__":
    unittest.main()
