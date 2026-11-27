"""Inkling-2-Mini with several slots (no GPU): its engine resumes a conversation at the end of the slot's last prompt, so
the next turn goes to that slot even though the reply's hidden thinking never comes back token for token; and a pass
that continues a slot still ending (a thinking budget's wrap-up) waits for that slot instead of taking another."""
import threading
import unittest

from serve.server import StrataEngine


def engine(batch=4):
    e = object.__new__(StrataEngine)
    e.batch, e.inkling_engine = batch, True
    e.slot_order = list(range(batch))
    e.slot_busy = [False] * batch
    e.slot_held = [[] for _ in range(batch)]
    e.slot_prompt = [[] for _ in range(batch)]
    e.slot_used = [0.0] * batch
    e.slot_group = [0] * batch
    e.slot_groups, e.slot_gs = 1, 0
    e.slot_releasing, e.slot_pending = set(), {}
    e.slot_cv = threading.Condition()
    return e


class Slots(unittest.TestCase):
    def test_next_turn_goes_to_its_slot_by_the_prompt_end_checkpoint(self):
        e = engine()
        a = list(range(100, 400))
        e.slot_prompt[2], e.slot_held[2], e.slot_used[2] = a, a + [9, 9, 9], 5.0     # the reply (hidden thinking) 9 9 9
        e.slot_prompt[0], e.slot_held[0], e.slot_used[0] = [7] * 50, [7] * 60, 1.0
        nxt = a + [1, 2, 3, 4]                      # the next turn renders the reply otherwise
        self.assertEqual(e.pick_slot(nxt), 2)
        self.assertNotEqual(e.pick_slot([5, 6, 7]), 2)         # a new chat leaves it alone (an empty slot)

    def test_a_continuation_waits_for_its_releasing_slot(self):
        e = engine()
        stream = list(range(100, 300))
        e.slot_busy[1] = True
        e.slot_releasing.add(1)
        e.slot_pending[1] = stream
        self.assertIsNone(e.pick_slot(stream + [5, 6]))       # waits (None) rather than another slot
        self.assertIsNotNone(e.pick_slot([1, 2, 3]))           # anything else takes a free slot as before


    def test_strata_engine_continuations_wait_too(self):
        e = engine()
        e.inkling_engine = False
        stream = list(range(100, 300))
        e.slot_busy[3] = True
        e.slot_releasing.add(3)
        e.slot_pending[3] = stream
        self.assertIsNone(e.pick_slot(stream + [7]))


if __name__ == "__main__":
    unittest.main()
