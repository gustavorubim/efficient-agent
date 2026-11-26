"""Deep Agents Code (`dcode`) extension: the token-efficiency recipe as middleware and tools.

Install: copy this folder (extension.py + efficient_deep_agent.py) to ~/.deepagents/extensions/efficient/
and start dcode with DEEPAGENTS_CODE_EXPERIMENTAL=1. See docs/1-deep-agents-code-cli.md.

What it adds to dcode:
  TrimReasoning   re-send only the last 600 characters of each past reasoning block
  StepBudget      after 25 model calls, remind the agent to finish and not polish
  ClipToolOutput  clip any tool result over 6,000 characters to its head and tail
  tools           web_search, web_fetch, read_document (set EFFICIENT_TOOLS="" to add none)

Settings (environment variables, all optional):
  EFFICIENT_TOOLS            tool packs to register: any of web,docs        (default "web,docs")
  EFFICIENT_REASONING_TAIL   characters of past reasoning to keep; "off" to re-send it all (default 600)
  EFFICIENT_SOFT_STEPS       model calls before the finish reminder          (default 25)
  EFFICIENT_MAX_OUTPUT       characters of tool output kept                  (default 6000)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langchain.agents.middleware import AgentMiddleware  # noqa: E402
from langchain_core.messages import ToolMessage  # noqa: E402

from efficient_deep_agent import StepBudget, TrimReasoning, make_tools  # noqa: E402


class ClipToolOutput(AgentMiddleware):
    """Clip long tool results to their head and tail before they enter the conversation."""

    def __init__(self, max_chars: int = 6000):
        super().__init__()
        self.max_chars = max_chars

    def _clip(self, result):
        if isinstance(result, ToolMessage) and isinstance(result.content, str) and len(result.content) > self.max_chars:
            head, tail = self.max_chars // 3, self.max_chars - self.max_chars // 3
            text = result.content
            result = result.model_copy(update={"content": (
                text[:head] + f"\n... [{len(text) - head - tail} characters clipped; narrow the command or "
                "read a smaller range to see them] ...\n" + text[-tail:])})
        return result

    def wrap_tool_call(self, request, handler):
        return self._clip(handler(request))

    async def awrap_tool_call(self, request, handler):
        return self._clip(await handler(request))


async def extension(d) -> None:
    tail = os.environ.get("EFFICIENT_REASONING_TAIL", "600")
    if tail != "off":
        d.register_middleware(TrimReasoning(int(tail)))
    d.register_middleware(StepBudget(int(os.environ.get("EFFICIENT_SOFT_STEPS", "25"))))
    d.register_middleware(ClipToolOutput(int(os.environ.get("EFFICIENT_MAX_OUTPUT", "6000"))))
    packs = tuple(p for p in os.environ.get("EFFICIENT_TOOLS", "web,docs").split(",") if p in ("web", "docs"))
    for tool in make_tools(str(d.cwd), packs):
        d.register_tool(tool)
