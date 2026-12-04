"""restore_thinking: an answer a client sends back without its reasoning (Unsloth Studio) gets the server's own back.
Run: python serve/test_restore_thinking.py"""
import collections
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server  # noqa: E402
from serve.frontend import Event, ToolCall  # noqa: E402


def svc():
    s = types.SimpleNamespace(restore_thinking=True, answers_reasoning=collections.OrderedDict())
    s.remember_reasoning = types.MethodType(server.Service.remember_reasoning, s)
    s.restore_reasoning = types.MethodType(server.Service.restore_reasoning, s)
    return s


def run(s, *evs, finish="stop"):
    return list(s.remember_reasoning(iter([("event", e) for e in evs] + [("done", {"finish": finish})])))


class RestoreThinking(unittest.TestCase):
    def test_answer_key(self):
        a = server.answer_key(" hi\n", [{"function": {"name": "f", "arguments": '{"b": 1, "a": 2}'}}])
        b = server.answer_key("hi", [{"function": {"name": "f", "arguments": {"a": 2, "b": 1}}}])
        self.assertEqual(a, b)                                   # trimmed text, arguments as a string or an object
        self.assertNotEqual(a, server.answer_key("hi", []))
        self.assertEqual(server.answer_key([{"type": "text", "text": "hi"}], None), server.answer_key("hi", None))

    def test_restored(self):
        s = svc()
        out = run(s, Event("reasoning", "let me think"), Event("content", "The answer."))
        self.assertEqual(len(out), 3)                            # the events pass through unchanged
        msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "The answer."},
                {"role": "user", "content": "q2"}]
        m, kw, n = s.restore_reasoning(msgs, {"preserve_thinking": False})
        self.assertEqual(n, 1)
        self.assertEqual(m[1]["reasoning_content"], "let me think")
        self.assertIs(kw["preserve_thinking"], True)
        self.assertNotIn("reasoning_content", msgs[1])           # the request's own messages are left alone

    def test_tool_call(self):
        s = svc()
        run(s, Event("reasoning", "call it"), Event("tool_call", call=ToolCall("get", {"city": "Paris"})))
        msgs = [{"role": "assistant", "content": "", "tool_calls": [{"id": "x", "type": "function",
                 "function": {"name": "get", "arguments": '{"city":"Paris"}'}}]}]
        self.assertEqual(s.restore_reasoning(msgs, {})[2], 1)

    def test_not_restored(self):
        s = svc()
        run(s, Event("reasoning", "r"), Event("content", "A"), finish="cancel")      # a cancelled answer: not kept
        run(s, Event("content", "B"))                                                # no reasoning: nothing to keep
        msgs = [{"role": "assistant", "content": "A"}, {"role": "assistant", "content": "B"},
                {"role": "assistant", "content": "C", "reasoning_content": "own"}]
        m, kw, n = s.restore_reasoning(msgs, {"preserve_thinking": False})
        self.assertEqual((n, kw["preserve_thinking"], m[2]["reasoning_content"]), (0, False, "own"))

    def test_bounded(self):
        s = svc()
        for i in range(server.RESTORE_THINKING_KEEP + 5):
            run(s, Event("reasoning", "r"), Event("content", str(i)))
        self.assertEqual(len(s.answers_reasoning), server.RESTORE_THINKING_KEEP)


if __name__ == "__main__":
    unittest.main()
