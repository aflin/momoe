"""serve/test_stream_long_args.py - a streamed tool call keeps every parameter after a long string value.

The parser moves the consumed call text out of its buffer once it passes 4,096 characters; the start of a string value
still being streamed was then a negative index, the walk for its closing </parameter> read the wrong text, and the rest
of the call (</parameter>, the next parameters) was streamed as part of the value: write_file(content=<5,000
characters>, path=...) reached the client as {"content": "...</parameter>\\n<parameter=path>..."} (found with Rampart
Studio and Swift 1.5, 2026-12-28)."""
from __future__ import annotations

import json
import unittest

from serve import frontend as F

TOOL = {"name": "write_file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "content": {"type": "string"}}}}


def streamed(params: list, step: int) -> dict:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params)
    text = "<tool_call>\n<function=write_file>\n" + body + "</function>\n</tool_call>"
    p = F.OutputParser(thinking=False, tools=[TOOL], stream_tools=True, recover=True)
    events = []
    for i in range(0, len(text), step):
        events += p.feed(text[i:i + step]) or []
    events += p.finish() or []
    return json.loads("".join(e.text for e in events if e.kind == "tool_args"))


class LongStringThenAnotherParameter(unittest.TestCase):
    def test_every_parameter_after_a_long_value(self):
        for n in (4000, 4096, 4100, 5000, 11900):            # (the buffer is compacted from 4,096 characters)
            content = ("abcdefghi\n" * (n // 10 + 1))[:n].rstrip("\n")
            for step in (1, 4, 12, 333):
                for params in ([("content", content), ("path", "apps/game.js")],
                               [("path", "apps/game.js"), ("content", content)]):
                    with self.subTest(n=n, step=step, first=params[0][0]):
                        self.assertEqual(streamed(params, step), {"content": content, "path": "apps/game.js"})

    def test_a_long_value_with_closing_tags_in_its_text_before_the_next_parameter(self):
        content = ("x = '</para' + 'meter>'\n" * 300).rstrip("\n")   # (looks like a closer only in pieces)
        self.assertEqual(streamed([("content", content), ("path", "p")], 7), {"content": content, "path": "p"})


if __name__ == "__main__":
    unittest.main()
