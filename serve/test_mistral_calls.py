"""serve/test_mistral_calls.py - Mistral's (NemoChonk's) thinking and tool calls through OutputParser (MistralRewriter):
its markers rewritten into the parser's own as they arrive, whole or a few characters a delta."""
import unittest

from serve.frontend import OutputParser, UnaskedThought, mistral_call, mistral_forced, CALL_START, FUNC_START

TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                                              "days": {"type": "integer"}}}},
         {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]


def run(text, step, thinking=True, unasked=False, reason="stop"):
    p = OutputParser(thinking=thinking, tools=TOOLS, mistral=True, opened=False)
    if unasked:
        p = UnaskedThought(p)
    ev = []
    for i in range(0, len(text), step):
        ev += p.feed(text[i:i + step])
    ev += p.finish(reason)
    out = []
    for e in ev:
        if e.kind == "tool_call":
            out.append(("tool_call", e.call.name, e.call.arguments))
        elif e.kind in ("reasoning", "content"):
            if out and out[-1][0] == e.kind:
                out[-1] = (e.kind, out[-1][1] + e.text)
            else:
                out.append((e.kind, e.text))
    return out


class MistralCalls(unittest.TestCase):
    def test_thinking_then_answer(self):
        for step in (1, 3, 1000):
            self.assertEqual(run("[THINK]17 * 23 = 391[/THINK]391", step),
                             [("reasoning", "17 * 23 = 391"), ("content", "391")])

    def test_call_after_thinking(self):
        text = '[THINK]Need the weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": 3}'
        for step in (1, 4, 1000):
            out = run(text, step, reason="stop")
            self.assertEqual(out[0], ("reasoning", "Need the weather."))
            calls = [o for o in out if o[0] == "tool_call"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1], "get_weather")
            self.assertEqual(calls[0][2], {"city": "Paris", "days": 3})   # (typed by the tool's schema)

    def test_two_calls_in_a_row(self):
        text = '[TOOL_CALLS]get_weather[ARGS]{"city": "Oslo"}[TOOL_CALLS]read_file[ARGS]{"path": "a [b] {c}.txt"}'
        for step in (1, 5, 1000):
            calls = [o for o in run(text, step) if o[0] == "tool_call"]
            self.assertEqual([c[1] for c in calls], ["get_weather", "read_file"])
            self.assertEqual(calls[1][2], {"path": "a [b] {c}.txt"})  # brackets inside a JSON string are its own

    def test_unfinished_call_is_text(self):
        out = run('[TOOL_CALLS]get_weather[ARGS]{"city": "Par', 3, reason="length")
        self.assertFalse([o for o in out if o[0] == "tool_call"])
        self.assertIn("[TOOL_CALLS]get_weather", "".join(o[1] for o in out if o[0] in ("content", "reasoning")))

    def test_call_parse(self):
        got = mistral_call('get_weather[ARGS]{"city": "Rome", "days": 2} tail')
        self.assertIsNotNone(got)
        self.assertTrue(got[0].startswith(CALL_START))
        self.assertEqual('get_weather[ARGS]{"city": "Rome", "days": 2} tail'[got[1]:], " tail")
        self.assertIsNone(mistral_call('get weather[ARGS]{}'))          # a name has no spaces
        self.assertIsNone(mistral_call('get_weather[ARGS][1, 2]'))      # arguments are an object

    def test_forced(self):
        head = CALL_START + "\n" + FUNC_START
        self.assertEqual(mistral_forced(head), "[TOOL_CALLS]")
        self.assertEqual(mistral_forced(head + "get_weather>\n"), "[TOOL_CALLS]get_weather[ARGS]")


if __name__ == "__main__":
    unittest.main()
