"""A token-efficient agent built on Google's Agent Development Kit (ADK).

The same recipe as efficient_deep_agent.py, ported to ADK. Standalone: this one
file is the whole harness. Copy it into any project.

    pip install google-adk litellm
    export OPENROUTER_API_KEY=sk-or-...
    python efficient_adk_agent.py "fix the failing test in tests/test_api.py"
    python efficient_adk_agent.py --cwd path/to/repo --model deepseek/deepseek-v4.1-flash-1017 < task.txt

or from Python:

    from efficient_adk_agent import run
    result = run("add a --json flag to cli.py", cwd="path/to/repo")
    print(result["final"], result["model_calls"])

An agent re-sends its whole conversation on every model call, so the token bill
is roughly (number of calls) x (conversation size). What this file does about it:

1. A system prompt about economy.  ADK's own identity line ("You are an agent. Your internal
                                   name is ...") is replaced, so SYSTEM_PROMPT is the whole prompt.
2. Small fixed prompt.             Four tools with one-line descriptions: execute, read_file,
                                   edit_file, write_file. Search and listing go through the shell.
3. Reasoning is trimmed.           ADK stores model reasoning as "thought" parts and re-sends all
                                   of it on every call. Only the last 600 characters of each
                                   past block are sent. See Economy._trim_thoughts.
4. Bounded tool output.            Shell output is clipped head-and-tail. Tool results are sent
                                   as plain text, not as a JSON object with escaped newlines.
5. One path convention.            File tools and the shell both use project-relative paths, and
                                   wrong guesses are resolved instead of rejected.
6. A step budget.                  After 25 model calls the agent is reminded to finish and not
                                   polish (in the request only, not in the stored history); at
                                   150 it is stopped.
7. Compaction for long sessions.   Past ~30K tokens of conversation, old tool output is cleared
                                   in one batch, keeping the latest six results.

Everything in 3, 6 and 7 happens in one `before_model_callback`, which edits the outgoing
request and leaves the ADK session untouched.

The model is reached through ADK's LiteLLM wrapper against any OpenAI-compatible
chat-completions endpoint (OpenRouter by default).

Environment (all optional except the key):
    OPENROUTER_API_KEY   API key
    AGENT_MODEL          model id            (default deepseek/deepseek-v4.1-flash-1017)
    AGENT_EFFORT         reasoning effort    (default max)
    AGENT_BASE_URL       API base URL        (default https://openrouter.ai/api/v1)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys

from google.adk.agents import LlmAgent
from google.adk.models import LlmResponse
from google.adk.models.lite_llm import LiteLlm, LiteLLMClient
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1017"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

SYSTEM_PROMPT = """\
You are an autonomous agent with a shell and file tools. Every shell command starts in the project root, and \
file tools take paths relative to it (`pkg/module.py`), so never `cd` to the root, call `pwd`, or use absolute \
paths. Finish the task yourself; do not ask questions.

Each step re-sends this whole conversation, so the number of steps and the size of what they print are the cost. \
Work economically:

- Act, don't narrate. No plans, progress notes or recaps between tool calls.
- Batch. Put every independent tool call in one turn (read several files at once, search and read together) \
and chain shell commands with && in a single call.
- Look before you read. Locate the relevant place with `grep -rn`, then read only that region with read_file \
offset/limit. Read a file whole only when it is short. Never re-read something already shown above, and do not \
re-read a file after editing it: a failed edit reports an error.
- Keep output short. Run the narrowest command that proves the point, use quiet flags, and pipe anything long \
through `tail -n 40` or `grep`. Never run a whole large test suite.
- Stay inside the project. Solve the task from the files here and your own reasoning; never search the rest \
of the machine, package caches or the internet for an existing answer, hidden tests or grading scripts, unless \
the task itself asks for outside information.
- Make the smallest change that fully solves the task. Use edit_file for changes; use write_file only for new \
files or complete rewrites, in one call.
- Decide once. When you settle a doubt or pick between two readings of the task, say which in one short line \
and move on. Do not reopen a settled point, rewrite a file you already wrote, or re-check an answer unless \
something new contradicts it.
- Verify once with the most relevant test or command, then stop. A change that fixes the reported behaviour and \
passes the nearest existing tests is done: do not look for a more elegant alternative, re-run checks, widen the \
test run, or add tests, docs or summaries that were not asked for.
- Final message: one or two sentences saying what you did.\
"""

CLEARED = "[old output cleared to save space; run the command again if you need it]"

# Directory names models tend to invent as a project root when they guess an absolute path.
_GUESSED_ROOTS = {"home", "Users", "app", "workspace", "workdir", "root", "mnt", "code", "project", "repo", "testbed"}


# --------------------------------------------------------------------------------------------
# Tools: a shell and three file tools, rooted at the project directory.
# --------------------------------------------------------------------------------------------
class Workspace:
    """The four tools, bound to one project directory."""

    def __init__(self, cwd: str, *, max_chars: int = 6000, timeout: int = 90):
        self.cwd = os.path.realpath(cwd)
        self.max_chars = max_chars
        self.timeout = timeout

    def resolve(self, key: str) -> str:
        """Accept the path forms models actually produce, so a wrong guess does not cost a turn.

        Project-relative paths are the convention; a leading "/" means the project root. The
        project's real absolute path also works, and so does an absolute path under an invented
        root (`/home/user/pkg/mod.py`): leading components are dropped until the rest names
        something that exists in the project.
        """
        root = self.cwd
        real = os.path.realpath(key) if key.startswith("/") else key
        if real == root or real.startswith(root + os.sep):
            key = real[len(root):] or "/"
        parts = [p for p in key.split("/") if p]
        if key.startswith("/") and parts and parts[0] in _GUESSED_ROOTS and not os.path.exists(os.path.join(root, parts[0])):
            for i in range(1, len(parts)):
                rest = os.path.join(root, *parts[i:])
                if os.path.exists(rest) or i == len(parts) - 1 or os.path.isdir(os.path.dirname(rest)):
                    parts = parts[i:]
                    break
        full = os.path.normpath(os.path.join(root, *parts))
        if full != root and not full.startswith(root + os.sep):
            raise ValueError(f"path is outside the project: {key}")
        return full

    def execute(self, command: str) -> str:
        """Run a shell command in the project root and return its output and exit code. Use it for searching (grep -rn, find), inspecting and testing. Output beyond a few thousand characters is clipped in the middle, so filter with grep/head/tail."""
        try:
            proc = subprocess.run(command, shell=True, cwd=self.cwd, capture_output=True, text=True,
                                  errors="replace", timeout=self.timeout, stdin=subprocess.DEVNULL)
            text, status = (proc.stdout or "") + (proc.stderr or ""), f"[exit code {proc.returncode}]"
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout or b""
            text = out.decode(errors="replace") if isinstance(out, bytes) else out
            status = f"[timed out after {self.timeout}s; run something narrower or in the background]"
        if len(text) > self.max_chars:
            head, tail = self.max_chars // 3, self.max_chars - self.max_chars // 3
            text = (text[:head] + f"\n... [{len(text) - head - tail} characters clipped; "
                    "filter the command to see them] ...\n" + text[-tail:])
        return (text.rstrip("\n") + "\n" if text.strip() else "") + status

    def read_file(self, file_path: str, offset: int = 0, limit: int = 100) -> str:
        """Read a text file. Returns up to `limit` lines starting at line `offset` (0-based). Pass limit=2000 to read a short file whole; for a long file read only the region you need."""
        try:
            path = self.resolve(file_path)
            with open(path, errors="replace") as f:
                lines = f.read().splitlines()
        except (OSError, ValueError) as exc:
            return f"Error: {exc}"
        offset, limit = max(0, int(offset)), max(1, int(limit))
        if not lines:
            return "[file is empty]"
        if offset >= len(lines):
            return f"Error: offset {offset} is past the end of the file ({len(lines)} lines)"
        chunk = lines[offset:offset + limit]
        body = "\n".join(f"{offset + i + 1:>6}\t{line[:2000]}" for i, line in enumerate(chunk))
        rest = len(lines) - offset - len(chunk)
        return body + (f"\n[{rest} more lines; continue with offset={offset + len(chunk)}]" if rest > 0 else "")

    def edit_file(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
        """Replace an exact string in a file. `old_string` must match the file text exactly (including indentation) and be unique unless replace_all is true."""
        try:
            path = self.resolve(file_path)
            with open(path) as f:
                text = f.read()
        except (OSError, ValueError) as exc:
            return f"Error: {exc}"
        count = text.count(old_string) if old_string else 0
        if count == 0:
            return f"Error: old_string not found in {file_path}"
        if count > 1 and not replace_all:
            return (f"Error: old_string appears {count} times in {file_path}; add surrounding lines to make it "
                    "unique, or pass replace_all=true")
        with open(path, "w") as f:
            f.write(text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1))
        return f"Replaced {count if replace_all else 1} occurrence(s) in {file_path}"

    def write_file(self, file_path: str, content: str) -> str:
        """Create a file or replace its entire contents."""
        try:
            path = self.resolve(file_path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(content)
        except (OSError, ValueError) as exc:
            return f"Error: {exc}"
        return f"Wrote {file_path}"

    def tools(self) -> list:
        """Plain functions for ADK (it derives each tool's schema from the signature and docstring)."""
        def execute(command: str) -> str:
            return self.execute(command)

        def read_file(file_path: str, offset: int = 0, limit: int = 100) -> str:
            return self.read_file(file_path, offset, limit)

        def edit_file(file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
            return self.edit_file(file_path, old_string, new_string, replace_all)

        def write_file(file_path: str, content: str) -> str:
            return self.write_file(file_path, content)

        for fn in (execute, read_file, edit_file, write_file):
            fn.__doc__ = getattr(Workspace, fn.__name__).__doc__
        return [execute, read_file, edit_file, write_file]


# --------------------------------------------------------------------------------------------
# The request editor: everything that shapes what is re-sent on each model call.
# --------------------------------------------------------------------------------------------
class Economy:
    """`before_model_callback` for the agent. Edits the outgoing request only; the session keeps
    the full history, so nothing here is lost to a later debugging read of the session.

    - system prompt: replaces ADK's assembled instruction (which prepends an identity line)
    - reasoning: keeps the last `reasoning_tail` characters of each past thought block
      (0 drops it, None re-sends it untouched)
    - compaction: past `compact_at` estimated tokens, blanks old tool output in one batch and
      keeps it blank afterwards, so the cached prefix changes rarely
    - step reminder after `soft_steps` model calls; a clean stop at `max_steps`
    """

    def __init__(self, system_prompt: str | None, reasoning_tail: int | None, soft_steps: int, max_steps: int,
                 compact_at: int | None, keep_results: int = 6):
        self.system_prompt = system_prompt
        self.reasoning_tail = reasoning_tail
        self.soft_steps, self.max_steps = soft_steps, max_steps
        self.compact_at, self.keep_results = compact_at, keep_results
        self.cleared: set[str] = set()   # ids of tool results already blanked
        self.model_calls = 0

    # -- reasoning ---------------------------------------------------------------------------
    def _trim_thoughts(self, content: types.Content) -> types.Content:
        thoughts = [p for p in content.parts or [] if p.thought]
        if not thoughts:
            return content
        text = "".join(p.text or "" for p in thoughts)
        rest = [p for p in content.parts if not p.thought]
        keep = self.reasoning_tail
        if keep and len(text) > keep:
            text = "[earlier reasoning trimmed] ..." + text[-keep:]
        if keep and text:
            rest.insert(0, types.Part(text=text, thought=True))
        if not rest:   # a turn that was only reasoning: keep the message well-formed
            rest = [types.Part(text="")]
        return types.Content(role=content.role, parts=rest)

    # -- compaction --------------------------------------------------------------------------
    @staticmethod
    def _size(contents) -> int:
        """Rough token count: characters / 4."""
        chars = 0
        for c in contents:
            for p in c.parts or []:
                if p.text:
                    chars += len(p.text)
                elif p.function_call:
                    chars += len(json.dumps(p.function_call.args or {}, default=str)) + 20
                elif p.function_response:
                    chars += len(_response_text(p.function_response.response))
        return chars // 4

    def _compact(self, contents: list) -> list:
        results = [(ci, pi, p.function_response) for ci, c in enumerate(contents)
                   for pi, p in enumerate(c.parts or []) if p.function_response]
        if self.compact_at and self._size(contents) > self.compact_at:
            freed, target = 0, self.compact_at // 3
            for ci, pi, fr in results[:-self.keep_results] if self.keep_results else results:
                if freed >= target:
                    break
                key = fr.id or f"{ci}:{pi}"
                if key not in self.cleared:
                    self.cleared.add(key)
                    freed += len(_response_text(fr.response)) // 4
        if not self.cleared:
            return contents
        out = list(contents)
        for ci, pi, fr in results:
            if (fr.id or f"{ci}:{pi}") in self.cleared:
                parts = list(out[ci].parts)
                parts[pi] = types.Part(function_response=types.FunctionResponse(
                    id=fr.id, name=fr.name, response={"result": CLEARED}))
                out[ci] = types.Content(role=out[ci].role, parts=parts)
        return out

    # -- the callback ------------------------------------------------------------------------
    def __call__(self, callback_context, llm_request):
        used = sum(1 for c in llm_request.contents if c.role == "model")
        if used >= self.max_steps:
            return LlmResponse(content=types.Content(role="model", parts=[types.Part(
                text=f"Stopped after {used} steps (step limit).")]))
        if self.system_prompt is not None:
            llm_request.config.system_instruction = self.system_prompt or None
        contents = list(llm_request.contents)
        if self.reasoning_tail is not None:
            contents = [self._trim_thoughts(c) if c.role == "model" else c for c in contents]
        contents = self._compact(contents)
        if used >= self.soft_steps:
            contents.append(types.Content(role="user", parts=[types.Part(text=(
                f"[budget] {used} steps used. If everything the task asked for is done and checked, give the final "
                "answer now. If parts of the task are still undone, keep going on those only: do not revisit, re-test "
                "or polish anything that is already finished."))]))
        llm_request.contents = contents
        self.model_calls += 1
        return None


class LeanWire(LiteLLMClient):
    """Last stop before the request leaves: undo two things ADK's LiteLLM adapter adds.

    ADK wraps a tool's string result as {"result": "..."} and sends that JSON, so every newline
    and quote in shell output or file text is escaped. Tool results go out as the plain string.
    Pydantic "title" entries are dropped from the tool schemas.
    """

    @staticmethod
    def _plain(messages):
        out = []
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "tool" and isinstance(m.get("content"), str):
                try:
                    obj = json.loads(m["content"])
                    if isinstance(obj, dict) and set(obj) == {"result"} and isinstance(obj["result"], str):
                        m = {**m, "content": obj["result"]}
                except ValueError:
                    pass
            out.append(m)
        return out

    @classmethod
    def _untitled(cls, node):
        if isinstance(node, dict):
            return {k: cls._untitled(v) for k, v in node.items() if not (k == "title" and isinstance(v, str))}
        if isinstance(node, list):
            return [cls._untitled(v) for v in node]
        return node

    async def acompletion(self, model, messages, tools, **kwargs):
        return await super().acompletion(model=model, messages=self._plain(messages),
                                         tools=self._untitled(tools) if tools else tools, **kwargs)

    def completion(self, model, messages, tools, stream=False, **kwargs):
        return super().completion(model=model, messages=self._plain(messages),
                                  tools=self._untitled(tools) if tools else tools, stream=stream, **kwargs)


def _response_text(response) -> str:
    if isinstance(response, dict) and set(response) == {"result"} and isinstance(response["result"], str):
        return response["result"]
    return json.dumps(response, default=str)


def build_agent(cwd: str = ".", *, model: str | None = None, effort: str | None = None,
                base_url: str | None = None, api_key: str | None = None, system_prompt: str = SYSTEM_PROMPT,
                reasoning_tail: int | None = 600, soft_steps: int = 25, max_steps: int = 150,
                compact_at: int | None = 30_000) -> LlmAgent:
    """Return an ADK LlmAgent rooted at `cwd`. Its request editor is at `agent.before_model_callback`.

    `reasoning_tail` is how many characters of each past reasoning block are re-sent: 600 by default,
    0 to drop reasoning, None to re-send it untouched (required by providers that validate earlier
    reasoning blocks, such as Anthropic models with extended thinking, and by Gemini thought signatures).
    After `soft_steps` model calls the agent is told to wrap up; at `max_steps` it is stopped.
    `compact_at` is the conversation size in tokens (estimated) at which old tool output is cleared
    (the six most recent results are kept); None never clears.
    """
    llm = LiteLlm(
        # "openai/" tells LiteLLM to speak plain chat-completions to `api_base`.
        model="openai/" + (model or os.environ.get("AGENT_MODEL", DEFAULT_MODEL)),
        api_base=base_url or os.environ.get("AGENT_BASE_URL", DEFAULT_BASE_URL),
        api_key=api_key or os.environ.get("OPENROUTER_API_KEY"),
        extra_body={"reasoning": {"effort": effort or os.environ.get("AGENT_EFFORT", "max")}},
        num_retries=3,
        llm_client=LeanWire(),
    )
    return LlmAgent(
        name="agent",
        model=llm,
        instruction=system_prompt,
        tools=Workspace(cwd).tools(),
        before_model_callback=Economy(system_prompt, reasoning_tail, soft_steps, max_steps, compact_at),
        include_contents="default",
    )


async def run_async(task: str, cwd: str = ".", **kwargs) -> dict:
    agent = build_agent(cwd, **kwargs)
    sessions = InMemorySessionService()
    session = await sessions.create_session(app_name="agent", user_id="user")
    runner = Runner(agent=agent, app_name="agent", session_service=sessions)
    final = ""
    async for event in runner.run_async(user_id="user", session_id=session.id,
                                        new_message=types.Content(role="user", parts=[types.Part(text=task)])):
        if event.is_final_response() and event.content and event.content.parts:
            final = "".join(p.text or "" for p in event.content.parts if not p.thought)
    return {"final": final, "model_calls": agent.before_model_callback.model_calls}


def run(task: str, cwd: str = ".", **kwargs) -> dict:
    """Run one task to completion. Returns {"final", "model_calls", "error"}."""
    cwd = os.path.abspath(cwd)
    previous = os.getcwd()
    os.chdir(cwd)
    summary = {"final": "", "model_calls": 0, "error": None}
    try:
        summary.update(asyncio.run(run_async(task, cwd, **kwargs)))
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        os.chdir(previous)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Token-efficient agent on Google ADK")
    ap.add_argument("task", nargs="?", help="task text; read from stdin if omitted")
    ap.add_argument("--cwd", default=".", help="project directory (default: current)")
    ap.add_argument("--model")
    ap.add_argument("--effort")
    ap.add_argument("--json", action="store_true", help="print a JSON summary instead of the final message")
    ap.add_argument("--keep-reasoning", action="store_true", help="ablation: re-send past reasoning in full")
    ap.add_argument("--drop-reasoning", action="store_true", help="ablation: re-send no past reasoning at all")
    ap.add_argument("--no-compact", action="store_true", help="ablation: never clear old tool output")
    ap.add_argument("--no-system-prompt", action="store_true", help="ablation: ADK's default instruction only")
    args = ap.parse_args()
    logging.disable(logging.WARNING)   # keep library chatter off the output
    task = args.task or sys.stdin.read()
    extra = {"reasoning_tail": None if args.keep_reasoning else 0 if args.drop_reasoning else 600}
    if args.no_compact:
        extra["compact_at"] = None
    if args.no_system_prompt:
        extra["system_prompt"] = ""
    summary = run(task, args.cwd, model=args.model, effort=args.effort, **extra)
    print(json.dumps(summary) if args.json else (summary["error"] or summary["final"]))
    return 1 if summary["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
