"""DeepSeek-V4.1-Flash-1214's chat template and tool calls in the server (after upstream's terminal/serve/test_dsv41_1214.py,
2798a703d and 5ee12dfa0): the official template (fixtures/deepseek41-1214/chat_template.jinja) and the one ISTA-DASLab's
GGUFs carry (chat_template.ista.jinja, what setup's pack serves) render parallel calls, tool results and the reasoning effort,
and the DSML parser reads parallel calls, each with its own string flags.  No engine, no download:
PYTHONPATH=. python serve/test_dsv41_1214.py"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import dsml, frontend  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "deepseek41-1214"
TEMPLATES = {"official": FIX / "chat_template.jinja", "ista": FIX / "chat_template.ista.jinja"}


class Template1214(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tpls = {k: frontend.ChatTemplate(p) for k, p in TEMPLATES.items()}

    def test_a_v41_template(self):
        for name, tpl in self.tpls.items():
            with self.subTest(template=name):
                # (ChatTemplate.caps probes the Qwen call form only, for DeepSeek's 1017 template as for this one: informational)
                self.assertTrue(tpl.caps["supports_system_role"])
                self.assertTrue(dsml.v41_template_ok(tpl.source))

    def test_tool_result_blocks(self):
        msgs = [{"role": "user", "content": "Inspect screenshot"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "snap", "arguments": {}}}]},
                {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "Captured view"}, {"type": "image"}]}]
        for name, tpl in self.tpls.items():
            with self.subTest(template=name):
                out = tpl.render(msgs, add_generation_prompt=True)
                self.assertIn("<tool_result>Captured view\n\n<｜deepseek_image｜></tool_result>", out)
                self.assertTrue(out.endswith("<｜Assistant｜><think>"))

    def test_image_placeholder_in_text_refused(self):
        for name, tpl in self.tpls.items():
            with self.subTest(template=name), self.assertRaises(frontend.TemplateRequestError):
                tpl.render([{"role": "user", "content": [{"type": "text", "text": "bad <｜deepseek_image｜>"}]}])

    def test_effort(self):
        for name, tpl in self.tpls.items():
            with self.subTest(template=name):
                out = tpl.render([{"role": "user", "content": "hi"}], add_generation_prompt=True)
                self.assertIn("Reasoning Effort: 75", out)                      # (1214's default)
                self.assertTrue(out.endswith("<｜Assistant｜><think>"))
                out = tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="none", add_generation_prompt=True)
                self.assertTrue(out.endswith("<｜Assistant｜></think>"))
                out = tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="max", add_generation_prompt=True)
                self.assertIn("Reasoning Effort: 100", out)
                out = tpl.render([{"role": "user", "content": "hi"}], reasoning_effort=40, add_generation_prompt=True)
                self.assertIn("Reasoning Effort: 40", out)
        frontend.use_family("deepseek41")
        try:
            self.assertEqual(frontend.effort_kwargs("max"), {"reasoning_effort": "max"})
            self.assertEqual(frontend.effort_kwargs("none"), {"enable_thinking": False})
            self.assertEqual(frontend.effort_kwargs(88), {"reasoning_effort": 88})
        finally:
            frontend.use_family(None)


class ParallelCalls(unittest.TestCase):
    def test_two_tools_in_one_block(self):
        tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {
                     "city": {"type": "string"}, "days": {"type": "integer"}}}},
                 {"name": "get_time", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}]
        stream = ("Checking both.\n</think>\n<｜DSML｜ calls>\n"
                  '<｜DSML｜ invoke name="get_weather">\n'
                  '<｜DSML｜ parameter name="city" string="true">Zagreb</｜DSML｜ parameter>\n'
                  '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n'
                  "</｜DSML｜ invoke>\n"
                  '<｜DSML｜ invoke name="get_time">\n'
                  '<｜DSML｜ parameter name="tz" string="true">CET</｜DSML｜ parameter>\n'
                  "</｜DSML｜ invoke>\n</｜DSML｜ calls>")
        for step in (1, 7, len(stream)):
            with self.subTest(step=step):
                parser = dsml.DsmlOutputParser(thinking=True, tools=tools)
                events = []
                for i in range(0, len(stream), step):
                    events.extend(parser.feed(stream[i:i + step]))
                events.extend(parser.finish("stop"))
                calls = [ev.call for ev in events if ev.kind == "tool_call"]
                self.assertEqual([(c.name, c.arguments) for c in calls],
                                 [("get_weather", {"city": "Zagreb", "days": 3}), ("get_time", {"tz": "CET"})])

    def test_string_flag_belongs_to_its_own_call(self):
        # one tool taking a string key or a row number, called both ways in one block (upstream 5ee12dfa0)
        tools = [{"name": "lookup", "parameters": {"type": "object", "properties": {"id": {"type": ["string", "integer"]}}}}]
        tpl = frontend.ChatTemplate(TEMPLATES["official"])
        for values in (["123", 123], [123, "123"]):
            calls = [{"function": {"name": "lookup", "arguments": {"id": v}}} for v in values]
            out = tpl.render([{"role": "user", "content": "Look up both"}, {"role": "assistant", "content": "", "tool_calls": calls}])
            end = "</｜DSML｜ calls>"
            text = out[out.index("<｜DSML｜ calls>"):out.index(end) + len(end)]
            for chunk in (1, 7, len(text)):
                for stream in (False, True):
                    with self.subTest(values=values, chunk=chunk, stream=stream):
                        parser = dsml.DsmlOutputParser(thinking=False, tools=tools, stream_tools=stream, recover=True)
                        events = []
                        for i in range(0, len(text), chunk):
                            events.extend(parser.feed(text[i:i + chunk]))
                        events.extend(parser.finish("stop"))
                        parsed = [e.call for e in events if e.kind == "tool_call"]
                        self.assertEqual([c.arguments for c in parsed], [{"id": v} for v in values])
                        if stream:
                            for c in parsed:
                                args = "".join(e.text for e in events if e.kind == "tool_args" and e.call.id == c.id)
                                self.assertEqual(json.loads(args), c.arguments)


if __name__ == "__main__":
    unittest.main()
