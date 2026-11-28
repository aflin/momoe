"""serve/hy4_dialect.py - Hy4-flash's text (tencent/Hy4-flash's chat template) for the server.

Hy4 writes its thinking and its tool calls with GLM-5's tags, each with a `:opensource` suffix, and its calls inside a
`<tool_calls:opensource>` block:

    <think:opensource>...</think:opensource>answer
    <tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource>
    <arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource></tool_calls:opensource>

HyTagTranslator renames the tags to GLM-5's spelling as the text streams in (`</think>`, `<tool_call>`, `<arg_key>`,
...) and drops the block's wrapper, holding back only a tag that is still arriving; HyOutputParser is the server's
OutputParser with GLM-5's call rewriter behind it.  So the thinking/answer split, streaming tool arguments, tool_choice
and the recovery rules behave for Hy4 as for GLM-5.  Its reasoning levels: the template takes `high` (its default),
`max` and `no_think` only (template_kwargs).
"""
from __future__ import annotations

from serve.frontend import OutputParser

SUFFIX = ":opensource"
# the model's tags -> GLM-5's (None: dropped)
TAGS = {
    "<think" + SUFFIX + ">": "<think>", "</think" + SUFFIX + ">": "</think>",
    "<tool_calls" + SUFFIX + ">": "", "</tool_calls" + SUFFIX + ">": "",
    "<tool_call" + SUFFIX + ">": "<tool_call>", "</tool_call" + SUFFIX + ">": "</tool_call>",
    "<arg_key" + SUFFIX + ">": "<arg_key>", "</arg_key" + SUFFIX + ">": "</arg_key>",
    "<arg_value" + SUFFIX + ">": "<arg_value>", "</arg_value" + SUFFIX + ">": "</arg_value>",
}
_LONGEST = max(len(t) for t in TAGS)


class HyTagTranslator:
    """Hy4's tags -> GLM-5's, a delta at a time; everything else passes through unchanged."""

    def __init__(self):
        self.buf = ""

    @property
    def held(self) -> str:
        return self.buf

    def feed(self, delta: str) -> str:
        self.buf += delta
        return self._run(final=False)

    def flush(self) -> str:
        return self._run(final=True)

    def _run(self, final: bool) -> str:
        out: list[str] = []
        while self.buf:
            lt = self.buf.find("<")
            if lt < 0:
                out.append(self.buf)
                self.buf = ""
                break
            out.append(self.buf[:lt])
            self.buf = self.buf[lt:]
            for tag, glm in TAGS.items():
                if self.buf.startswith(tag):
                    out.append(glm)
                    self.buf = self.buf[len(tag):]
                    break
            else:
                head = self.buf[:_LONGEST]
                if not final and len(self.buf) < _LONGEST and any(t.startswith(head) for t in TAGS):
                    break                                # may still become a tag: held
                out.append("<")
                self.buf = self.buf[1:]
        return "".join(out)


class HyOutputParser(OutputParser):
    """OutputParser for Hy4-flash: its tags read as GLM-5's, its calls through GLM-5's rewriter."""

    def __init__(self, *args, **kwargs):
        kwargs["glm"] = True
        super().__init__(*args, **kwargs)
        self.hy = HyTagTranslator()

    def feed(self, delta: str):
        return super().feed(self.hy.feed(delta))

    def finish(self, reason: str | None = None):
        rest = self.hy.flush()
        out = super().feed(rest) if rest else []
        return out + super().finish(reason)

    @property
    def clean(self) -> bool:
        return super().clean and not self.hy.held


def template_kwargs(kwargs: dict) -> dict:
    """The server's thinking switches -> the template's reasoning_effort: off -> no_think, xhigh / max -> max, any
    other level -> high (the model is not made for others: Maya's model card)."""
    out = {k: v for k, v in kwargs.items() if k not in ("enable_thinking", "reasoning_effort")}
    if kwargs.get("enable_thinking") is False or kwargs.get("reasoning_effort") in ("none", "no_think"):
        out["reasoning_effort"] = "no_think"
    elif kwargs.get("reasoning_effort") in ("xhigh", "max"):
        out["reasoning_effort"] = "max"
    else:
        out["reasoning_effort"] = "high"
    return out


def to_hy_force(force: str | None) -> str | None:
    """forced_call's opening of a call in the Qwen form -> the same opening in Hy4's spelling (the model goes on from
    it: its call block, the tool's name)."""
    if not force:
        return force
    head = "<tool_calls" + SUFFIX + "><tool_call" + SUFFIX + ">"
    marker = "<function="
    at = force.find(marker)
    name = force[at + len(marker):] if at >= 0 else ""
    return head + (name[:-2] if name.endswith(">\n") else name)
