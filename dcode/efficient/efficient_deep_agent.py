"""A token-efficient general agent (code and knowledge work) built on LangChain Deep Agents.

Standalone: this one file is the whole harness. Copy it into any project.

    pip install deepagents langchain-openrouter
    pip install ddgs "markitdown[pdf,docx,xlsx,pptx]"     # only for --tools web / docs
    export OPENROUTER_API_KEY=sk-or-...
    python efficient_deep_agent.py "fix the failing test in tests/test_api.py"
    python efficient_deep_agent.py --tools web,docs "compare the Q3 report in reports/ with what the vendor publishes"
    python efficient_deep_agent.py --verify "pytest -q tests/test_api.py" "make the API tests pass"
    python efficient_deep_agent.py --approve ask --chat            # interactive, confirm every command
    python efficient_deep_agent.py --cwd path/to/repo --model deepseek/deepseek-v4.1-flash-1017 < task.txt

or from Python:

    from efficient_deep_agent import run, Session
    result = run("add a --json flag to cli.py", cwd="path/to/repo")
    print(result["final"], result["model_calls"])

What it changes relative to a stock `create_deep_agent(...)`, and why. An agent
re-sends its whole conversation on every model call, so the token bill is
roughly (number of calls) x (conversation size). Each change attacks one of
the two factors:

1. Reasoning is trimmed.          Stock re-sends every past reasoning block in full,
                                  forever. Only the tail of each is kept. See TrimReasoning.
2. Small fixed prompt.            Four tools with one-line descriptions instead of
                                  nine with long ones; no sub-agent tool.
3. A system prompt about economy. Stock ships none. See SYSTEM_PROMPT.
4. Bounded tool output.           Shell output is clipped head-and-tail; whole files
                                  are read in one call instead of 100 lines at a time.
5. One path convention.           File tools and the shell both use project-relative
                                  paths, and wrong guesses are resolved instead of
                                  rejected, which removes wasted "file not found" turns.
6. A step budget.                 After 25 model calls in a turn the agent is reminded to
                                  finish and not polish; at 150 it is stopped. See StepBudget.
7. Compaction for long sessions.  Past 30K tokens of conversation, old tool output is
                                  cleared in one batch, keeping the latest six results.

Beyond the four core tools (shell, read, edit, write) there are opt-in tool packs. They are
off by default because every tool definition is re-sent on every call:

    web        web_search, web_fetch     search results as title/URL/snippet; pages as plain text,
                                         only the passages matching `find`, full text spilled to a file
    docs       read_document             PDF / Word / Excel / PowerPoint / HTML as text, same spill rule
    plan       plan                      a visible checklist for multi-part work
    delegate   delegate                  a helper agent with a fresh context; only its answer comes back

plus MCP servers (`--mcp config.json`; needs langchain-mcp-adapters), and for reliability and safety:

    approvals  `--approve ask|auto|all`  see the Approvals section below
    review     `--review`                on a long turn the agent is sent back once to check its result
                                         against the task text (off by default: it costs tokens)
    verify     `--verify CMD`            a command that must exit 0 before the agent may stop
    sessions   `--chat`, `--session F`   several turns, saved and resumed, with undo of file edits
    notes      AGENTS.md in the project root is appended to the system prompt
    retries    a tool call with malformed arguments is asked for again instead of ending the run

Environment (all optional except the key):
    OPENROUTER_API_KEY   API key
    AGENT_MODEL          model id            (default deepseek/deepseek-v4.1-flash-1017)
    AGENT_EFFORT         reasoning effort    (default max)
    AGENT_BASE_URL       API base URL        (default OpenRouter)
    AGENT_TOOLS          tool packs          (default none; e.g. "web,docs")
    AGENT_APPROVE        approval mode for the command line (default auto)
    TAVILY_API_KEY / BRAVE_API_KEY   search backend for web_search (default: keyless ddgs)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import glob
import hashlib
import html.parser
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import urllib.parse
import urllib.request

from deepagents import GeneralPurposeSubagentProfile, HarnessProfile, create_deep_agent, register_harness_profile
from deepagents.backends import LocalShellBackend
from langchain.agents.middleware import (AgentMiddleware, ClearToolUsesEdit, ContextEditingMiddleware,
                                         ModelCallLimitMiddleware)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, messages_from_dict, messages_to_dict
from langchain_openrouter import ChatOpenRouter

DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1017"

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
{scope}
- Make the smallest change that fully solves the task. Use edit_file for changes; use write_file only for new \
files or complete rewrites, in one call.
- Decide once. When you settle a doubt or pick between two readings of the task, say which in one short line \
and move on. Do not reopen a settled point, rewrite a file you already wrote, or re-check an answer unless \
something new contradicts it.
- Verify once with the most relevant test or command, then stop. A change that fixes the reported behaviour and \
passes the nearest existing tests is done: do not look for a more elegant alternative, re-run checks, widen the \
test run, or add tests, docs or summaries that were not asked for.
- Final message: if the task asked a question, the answer itself, as short as is complete. Otherwise a short \
report, six lines at most: what you changed, how you checked it, and anything left undone, unchecked or \
uncertain. Say so plainly when something is not finished.\
{packs}"""

_SCOPE_LOCAL = """\
- Stay inside the project. Solve the task from the files here and your own reasoning; never search the rest \
of the machine, package caches or the internet for an existing answer, hidden tests or grading scripts, unless \
the task itself asks for outside information."""
_SCOPE_WEB = """\
- Sources. Solve the task from the files here, your own reasoning and, for outside or current facts, the web \
tools. Never search the rest of the machine or package caches, and never look for hidden tests or grading scripts."""

PACK_PROMPTS = {
    "web": """
- Web. Search only for facts you cannot know or that may have changed. One specific query beats several vague \
ones. Read the snippets first; fetch a page only when they do not settle the point, and pass `find` so only \
the relevant passages come back. Put the source URL next to each fact you take from the web.""",
    "docs": """
- Documents. Never `cat` or parse PDF, Word, Excel, PowerPoint or HTML files yourself: call read_document. \
For several files pass a glob (`contracts/*.pdf`) so all are converted in one call, then grep or script over \
the text files it reports. For one fact in one file, pass `find`. Never convert the same document twice.""",
    "plan": """
- Plan. For work with several separate parts, call plan once with the parts, and again with `done` as parts \
finish. Do not use it for single-step work.""",
    "delegate": """
- Delegate. For a self-contained side job that needs much reading but has a short answer (survey many files, \
research one question), call delegate with a complete brief: the helper starts with no context and only its \
final answer comes back. Do not delegate small jobs or edits.""",
}
PACKS = tuple(PACK_PROMPTS)


def system_prompt_for(packs=()) -> str:
    """The system prompt for a set of tool packs. Fixed text per set, so the prefix stays cacheable."""
    return SYSTEM_PROMPT.format(scope=_SCOPE_WEB if "web" in packs else _SCOPE_LOCAL,
                                packs="".join(PACK_PROMPTS[p] for p in PACKS if p in packs))


TOOL_DESCRIPTIONS = {
    "execute": "Run a shell command in the project root and return its output and exit code. "
               "Use it for searching (grep -rn, find), inspecting and testing. Output beyond a few "
               "thousand characters is clipped in the middle, so filter with grep/head/tail.",
    "read_file": "Read a text file. Returns up to `limit` lines starting at line `offset` (0-based). "
                 "Pass limit=2000 to read a short file whole; for a long file read only the region you need.",
    "edit_file": "Replace an exact string in a file. `old_string` must match the file text exactly "
                 "(including indentation) and be unique unless replace_all is true.",
    "write_file": "Create a file or replace its entire contents.",
}
KEEP_TOOLS = frozenset(TOOL_DESCRIPTIONS)
DROP_TOOLS = frozenset({"ls", "glob", "grep", "delete", "task"})


class TrimReasoning(AgentMiddleware):
    """Keep only the tail of each past reasoning block when the conversation is re-sent.

    Re-sending reasoning in full is expensive: a 15K-token burst at step 5 of a 25-step task is paid
    for 20 more times. Dropping it entirely is worse than it looks: with no trace of what it already
    concluded, the model re-derives the same doubt on every step and can flip-flop on a settled
    question (one run rewrote the same answer file seven times). The end of a reasoning block is
    where the conclusion is, so that is what is kept. `keep_chars=0` drops reasoning completely.
    """

    def __init__(self, keep_chars: int = 600):
        super().__init__()
        self.keep_chars = keep_chars

    def _trim(self, text):
        if not isinstance(text, str) or len(text) <= self.keep_chars:
            return text
        return ("[earlier reasoning trimmed] ..." + text[-self.keep_chars:]) if self.keep_chars else ""

    def _clean(self, messages):
        out = []
        for m in messages:
            if isinstance(m, AIMessage) and (m.additional_kwargs.get("reasoning_content") or
                                             m.additional_kwargs.get("reasoning_details") or isinstance(m.content, list)):
                extra = {k: v for k, v in m.additional_kwargs.items()
                         if k not in ("reasoning_content", "reasoning_details", "reasoning")}
                text = m.additional_kwargs.get("reasoning_content")
                if not text and m.additional_kwargs.get("reasoning_details"):
                    text = "".join(d.get("text") or d.get("summary") or "" for d in m.additional_kwargs["reasoning_details"]
                                   if isinstance(d, dict))
                kept = self._trim(text) if text else ""
                if kept:
                    extra["reasoning_content"] = kept
                content = m.content
                if isinstance(content, list):
                    content = [blk for blk in content
                               if not (isinstance(blk, dict) and blk.get("type") in ("reasoning", "thinking", "redacted_thinking"))]
                m = m.model_copy(update={"additional_kwargs": extra, "content": content})
            out.append(m)
        return out

    def wrap_model_call(self, request, handler):
        return handler(request.override(messages=self._clean(request.messages)))

    async def awrap_model_call(self, request, handler):
        return await handler(request.override(messages=self._clean(request.messages)))


class StepBudget(AgentMiddleware):
    """Remind the agent to finish, not polish, once it has used `soft_limit` model calls.

    Left alone, a model that already has a working answer often keeps going:
    re-testing, trying alternative fixes, widening the test run. Each of those
    steps re-sends the whole conversation. The reminder does not tell it to abandon
    unfinished work, so it is safe on long tasks. It is added to the request only,
    at the end, so the cached prefix of the conversation is untouched.
    """

    def __init__(self, soft_limit: int):
        super().__init__()
        self.soft_limit = soft_limit

    def _with_note(self, request):
        used = 0                                             # steps since the last message from outside
        for m in reversed(request.messages):
            if isinstance(m, HumanMessage):
                break
            used += isinstance(m, AIMessage)
        if used < self.soft_limit:
            return request
        note = HumanMessage(
            f"[budget] {used} steps used. If everything the task asked for is done and checked, give the final "
            "answer now. If parts of the task are still undone, keep going on those only: do not revisit, re-test "
            "or polish anything that is already finished.")
        return request.override(messages=[*request.messages, note])

    def wrap_model_call(self, request, handler):
        return handler(self._with_note(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._with_note(request))


class RetryMalformed(AgentMiddleware):
    """Ask again when the model's only tool call has arguments that are not valid JSON.

    Small models occasionally emit a truncated or doubled argument string. The framework then finds no
    runnable tool call and ends the run as if the agent had finished, with the work half done and an
    empty final message; the broken call also stays in the conversation, and the provider rejects the
    next request that carries it. Retrying the same request keeps the broken call out of the history.
    """

    def __init__(self, retries: int = 2):
        super().__init__()
        self.retries = retries

    @staticmethod
    def _broken(response) -> bool:
        messages = getattr(response, "result", None) or ([response] if isinstance(response, AIMessage) else [])
        ai = [m for m in messages if isinstance(m, AIMessage)]
        return bool(ai) and bool(ai[-1].invalid_tool_calls) and not ai[-1].tool_calls

    def wrap_model_call(self, request, handler):
        response = handler(request)
        for _ in range(self.retries):
            if not self._broken(response):
                break
            response = handler(request)
        return response

    async def awrap_model_call(self, request, handler):
        response = await handler(request)
        for _ in range(self.retries):
            if not self._broken(response):
                break
            response = await handler(request)
        return response


# --------------------------------------------------------------------------------------------
# Approvals. A tool call is classified before it runs; what happens next depends on the mode:
#   "all"   run everything without asking (unattended runs in a throwaway environment)
#   "auto"  run ordinary work without asking; ask before anything that reaches outside the project
#   "ask"   ask before every command, file change and outside call
# With nobody to ask (no terminal, no `approver`), a call that needs approval is refused and the
# agent is told so. The patterns below are a guard against accidents, not a security boundary:
# a determined command can get past a regular expression. For untrusted work use a container.
# --------------------------------------------------------------------------------------------
APPROVAL_MODES = ("ask", "auto", "all")
_SEP = r"(?:^|[;&|(`]|\$\()\s*(?:\w+=\S+\s+)*"            # start of a command inside a shell line
_RISKS = [(re.compile(rx), why) for rx, why in [
    (_SEP + r"sudo\b", "runs as administrator"),
    (_SEP + r"(?:python3?\s+-m\s+pip|pip3?|uv\s+pip|uv|npm|pnpm|yarn|brew|apt|apt-get|conda|cargo|gem|go)\s+"
            r"(?:install|add|uninstall|remove|i|get|sync|upgrade)\b", "installs or removes packages"),
    (_SEP + r"(?:curl|wget|ssh|scp|sftp|rsync|nc|ncat|telnet|ftp)\b", "uses the network"),
    (_SEP + r"git\s+(?:push|clean\b|reset\s+--hard|remote\s+(?:add|set-url))", "pushes or discards git work"),
    (_SEP + r"(?:gh|docker|kubectl|terraform|aws|gcloud|az|heroku|vercel|fly)\b", "acts on an outside system"),
    (_SEP + r"(?:kill|pkill|killall|shutdown|reboot|launchctl|crontab|systemctl|dd|mkfs\S*|diskutil)\b",
     "affects other processes or the system"),
    (r"\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b", "pipes text into a shell"),
    (r"(?:^|[\s/'\"])(?:\.ssh|\.aws|\.gnupg|\.netrc|\.npmrc|\.pypirc|id_rsa|id_ed25519|\.env)(?:[\s/'\"]|$)",
     "touches credentials"),
    (_SEP + r"(?:security|keyring|pass|op)\s", "reads a password store"),
]]
_MUTATES = re.compile(r"(?:rm|rmdir|mv|cp|ln|tee|chmod|chown|truncate|touch|mkdir|install|sed\s+-i\S*)\b")
_OUTSIDE_OK = ("/dev/null", "/dev/stdout", "/dev/stderr", "/tmp/", "/private/tmp/", "/var/folders/")


def command_risk(command: str, cwd: str) -> str | None:
    """Why a shell command should be confirmed before running, or None for ordinary project work.

    Only the command line itself is judged: the bodies of here-documents (scripts fed to an
    interpreter) are ignored, and `cd` is followed so that `cd pkg && rm ../build/x` is understood
    as staying inside the project.
    """
    line = re.sub(r"<<-?\s*(['\"]?)(\w+)\1.*?^\s*\2\s*$", " ", command, flags=re.S | re.M)   # drop heredoc bodies
    for rx, why in _RISKS:
        if rx.search(line):
            return why
    if re.search(r"\brm\b[^;&|\n]*\s(?:/|~)(?:\*|\s|$)", line):
        return "deletes outside the project"
    root = os.path.realpath(cwd)
    here = root

    def outside(token: str) -> bool:
        if token.startswith(_OUTSIDE_OK):
            return False
        real = os.path.realpath(os.path.join(here, os.path.expanduser(token)))
        return real != root and not (real + os.sep).startswith((root + os.sep, *_OUTSIDE_OK))

    for segment in re.split(r"&&|\|\||[;|\n]", line):
        words = re.sub(r"^\s*(?:\w+=\S+\s+)*", "", segment).strip()
        moved = re.match(r"cd\s+(['\"]?)([^\s'\"]+)\1\s*(?:\d?>.*)?$", words)
        if moved:
            here = os.path.realpath(os.path.join(here, os.path.expanduser(moved.group(2))))
            continue
        # a quoted string counts as a path only if it looks like one; other quoted text (sed scripts,
        # messages) is not searched for paths
        words = re.sub(r"""(['"])(.*?)\1""", lambda m: m.group(2) if re.fullmatch(r"(?:~|/|\.\.)[\w./-]*", m.group(2))
                       else " Q ", words)
        targets = re.findall(r"(?<![<\d&])\d?>{1,2}\s*([^\s&;|)]+)", words)          # redirections
        if (targets or _MUTATES.match(words)) and not (here + os.sep).startswith((root + os.sep, *_OUTSIDE_OK)):
            return "changes files outside the project (after cd)"
        if _MUTATES.match(words):
            targets += re.findall(r"""(?<![\w.$=-])(~[\w./-]*|\.\.(?:/[\w./-]*)?|/[\w./-]+)""", words)
        for token in targets:
            token = token.strip("'\"")
            if token and not token.startswith("&") and outside(token):
                return f"changes files outside the project ({token})"
    return None


def tty_approver(tool: str, detail: str, why: str) -> bool | str:
    """Ask on the terminal. Returns True, False, or "always" (stop asking about this tool for the session)."""
    try:
        with open("/dev/tty", "r+") as tty:
            tty.write(f"\n[approve?] {tool}: {detail[:400]}\n           reason: {why}\n"
                      "           [y]es / [n]o / [a]lways for this tool > ")
            tty.flush()
            answer = tty.readline().strip().lower()
    except OSError:
        return False
    return "always" if answer in ("a", "always") else answer in ("y", "yes")


class ToolGate(AgentMiddleware):
    """Approvals, progress events and an undo journal, at the one place every tool call passes through."""

    ALWAYS_FREE = frozenset({"read_file", "read_document", "plan", "delegate"})

    def __init__(self, cwd: str, backend=None, mode: str = "auto", approver=None, on_event=None):
        super().__init__()
        if mode not in APPROVAL_MODES:
            raise ValueError(f"approve must be one of {APPROVAL_MODES}")
        self.cwd, self.backend, self.mode = cwd, backend, mode
        self.approver, self.on_event = approver, on_event
        self.trusted: set = set()          # tools the user answered "always" for
        self.journal: list = []            # (absolute path, bytes before the change or None) for undo
        self.refused = 0

    def _describe(self, name: str, args: dict) -> str:
        if name == "execute":
            return str(args.get("command", ""))
        if name in ("write_file", "edit_file", "read_file"):
            return str(args.get("file_path", ""))
        return json.dumps(args, default=str)[:300]

    def _needs_approval(self, name: str, args: dict) -> str | None:
        if self.mode == "all" or name in self.ALWAYS_FREE or name in self.trusted:
            return None
        if name == "execute":
            risk = command_risk(str(args.get("command", "")), self.cwd)
            return risk or ("runs a shell command" if self.mode == "ask" else None)
        if self.mode == "ask":
            return "changes a file" if name in ("write_file", "edit_file") else "calls an outside tool"
        return None

    def _snapshot(self, name: str, args: dict):
        if name not in ("write_file", "edit_file") or self.backend is None:
            return
        try:
            path = str(self.backend._resolve_path(str(args.get("file_path", ""))))
            self.journal.append((path, open(path, "rb").read() if os.path.isfile(path) else None))
        except Exception:
            pass

    def _before(self, request):
        """Returns a refusal ToolMessage, or None to let the call run."""
        call = request.tool_call
        name, args = call["name"], call.get("args") or {}
        detail = self._describe(name, args)
        why = self._needs_approval(name, args)
        if why:
            answer = (self.approver or tty_approver)(name, detail, why)
            if answer == "always":
                self.trusted.add(name)
            if not answer:
                self.refused += 1
                if self.on_event:
                    self.on_event("refused", f"{name}: {detail[:200]}")
                return ToolMessage(
                    content=f"[not approved] This call was refused because it {why}. Do not retry it or look for "
                            "another way to do the same thing. Carry on without it, and if the task cannot be "
                            "finished without it, say so in your final message.",
                    name=name, tool_call_id=call["id"], status="error")
        if self.on_event:
            self.on_event("tool", f"{name}: {detail[:200]}")
        self._snapshot(name, args)
        return None

    def wrap_tool_call(self, request, handler):
        return self._before(request) or handler(request)

    async def awrap_tool_call(self, request, handler):
        return self._before(request) or await handler(request)

    def undo(self, mark: int = 0) -> list[str]:
        """Restore every file changed by write_file/edit_file since journal position `mark`. Shell effects stay."""
        restored = []
        while len(self.journal) > mark:
            path, before = self.journal.pop()
            if before is None:
                if os.path.isfile(path):
                    os.remove(path)
            else:
                with open(path, "wb") as f:
                    f.write(before)
            restored.append(os.path.relpath(path, self.cwd))
        return restored


# Directory names models tend to invent as a project root when they guess an absolute path.
_GUESSED_ROOTS = {"home", "Users", "app", "workspace", "workdir", "root", "mnt", "code", "project", "repo", "testbed"}


class CompactShell(LocalShellBackend):
    """Local files and shell, with command output clipped to its head and tail."""

    def __init__(self, *args, max_chars: int = 6000, **kwargs):
        super().__init__(*args, **kwargs)
        self._max_chars = max_chars

    def _resolve_path(self, key):
        """Accept the path forms models actually produce, so a wrong guess does not cost a turn.

        Project-relative paths are the convention. The project's real absolute path also works,
        and so does an absolute path under an invented root (`/home/user/pkg/mod.py`): leading
        components are dropped until the rest names something that exists in the project.
        """
        root = str(self.cwd)
        real = os.path.realpath(key) if key.startswith("/") else key
        if real == root or real.startswith(root + os.sep):
            key = real[len(root):] or "/"
        parts = [p for p in key.split("/") if p]
        if key.startswith("/") and parts and parts[0] in _GUESSED_ROOTS and not (self.cwd / parts[0]).exists():
            for i in range(1, len(parts)):
                rest = self.cwd.joinpath(*parts[i:])
                if rest.exists() or (i == len(parts) - 1) or rest.parent.is_dir():
                    key = "/".join(parts[i:])
                    break
        return super()._resolve_path(key)

    def execute(self, command, *, timeout=None):
        result = super().execute(command, timeout=timeout)
        text = result.output or ""
        if len(text) > self._max_chars:
            head, tail = self._max_chars // 3, self._max_chars - self._max_chars // 3
            result.output = (text[:head] + f"\n... [{len(text) - head - tail} characters clipped; "
                             "filter the command to see them] ...\n" + text[-tail:])
        return result


# --------------------------------------------------------------------------------------------
# Opt-in tool packs. Shared rule: return little, spill the rest to a file the shell can grep.
# --------------------------------------------------------------------------------------------
CACHE_DIR = ".agent_cache"


def _spill(cwd: str, name: str, text: str) -> str:
    """Save `text` under the project's cache directory and return its project-relative path."""
    d = os.path.join(cwd, CACHE_DIR)
    os.makedirs(d, exist_ok=True)
    exclude = os.path.join(cwd, ".git", "info", "exclude")   # keep the cache out of `git status`
    if os.path.isdir(os.path.dirname(exclude)):
        seen = open(exclude).read() if os.path.exists(exclude) else ""
        if CACHE_DIR not in seen:
            with open(exclude, "a") as f:
                f.write(f"\n{CACHE_DIR}/\n")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")[:80] or "page"
    rel = f"{CACHE_DIR}/{safe}.txt"
    with open(os.path.join(cwd, rel), "w") as f:
        f.write(text)
    return rel


def _view(text: str, saved: str, find: str = "", offset: int = 0, max_chars: int = 4000) -> str:
    """What a reading tool returns: matching passages if `find` is given, else a window of the text."""
    max_chars = max(500, min(int(max_chars), 20000))
    if find.strip():
        terms = [t for t in re.findall(r"\w+", find.lower()) if len(t) > 2] or [find.lower().strip()]
        parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(parts) < 8:                                   # no paragraph structure: fall back to lines
            parts = [p.strip() for p in text.splitlines() if p.strip()]
        scored = []
        for i, p in enumerate(parts):
            low = p.lower()
            score = sum(t in low for t in terms) + (len(terms) if find.lower().strip() in low else 0)
            if score:
                scored.append((score, i, p))
        if not scored:
            return f"[no passage mentions {find!r}; {len(text)} characters saved to {saved}]"
        keep, used = [], 0
        for score, i, p in sorted(scored, key=lambda s: (-s[0], s[1])):
            p = p if len(p) <= 1500 else p[:1500] + " ..."
            if used + len(p) > max_chars and keep:
                break
            keep.append((i, p))
            used += len(p)
        body = "\n...\n".join(p for _, p in sorted(keep))
        return f"[{len(keep)} of {len(scored)} matching passages; full text ({len(text)} characters) in {saved}]\n{body}"
    offset = max(0, int(offset))
    chunk = text[offset:offset + max_chars]
    if offset == 0 and len(text) <= max_chars:
        return chunk
    return (f"[characters {offset}-{offset + len(chunk)} of {len(text)}; full text in {saved}: grep it, or pass "
            f"`find` or `offset`]\n{chunk}")


class _HtmlText(html.parser.HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "template", "head", "nav", "footer", "aside", "form"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "table",
             "ul", "ol", "blockquote", "pre", "dt", "dd"}

    def __init__(self):
        super().__init__()
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BLOCK:
            self.out.append("\n\n" if tag != "br" and tag != "li" and tag != "tr" else "\n")
        elif tag in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def html_to_text(markup: str) -> str:
    parser = _HtmlText()
    parser.feed(markup)
    text = re.sub(r"[ \t\r\f\v]+", " ", "".join(parser.out))
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _convert_file(path: str) -> str:
    """Any supported document as text."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".html", ".htm"):
        return html_to_text(open(path, errors="replace").read())
    if ext in (".txt", ".md", ".csv", ".tsv", ".json", ".log", ".xml", ".yaml", ".yml", ""):
        return open(path, errors="replace").read()
    try:
        from markitdown import MarkItDown
    except ImportError as exc:
        raise RuntimeError('reading this file type needs: pip install "markitdown[pdf,docx,xlsx,pptx]"') from exc
    return MarkItDown().convert(path).text_content


def ddg_search(query: str, max_results: int) -> list[dict]:
    """Default search backend: the `ddgs` metasearch package, no API key. Returns [{"title", "url", "snippet"}]."""
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise RuntimeError("web_search needs: pip install ddgs (or pass your own search_fn)") from exc
    error = None
    for backend in ("auto", "bing", "duckduckgo", "brave"):   # keyless backends fail intermittently: try in turn
        try:
            hits = DDGS().text(query, max_results=max_results, backend=backend)
        except Exception as exc:
            error = exc
            continue
        if hits:
            return [{"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")} for r in hits]
    if error and "No results" not in str(error):
        raise error
    return []


def _get_json(url: str, *, headers=None, body=None) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json", **(headers or {})},
                                 data=json.dumps(body).encode() if body is not None else None)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def default_search(query: str, max_results: int) -> list[dict]:
    """Search with the first backend that has a key: Tavily (TAVILY_API_KEY), Brave (BRAVE_API_KEY), else the
    keyless `ddgs` package, which is fine for trying things out and fails too often for real use."""
    if os.environ.get("TAVILY_API_KEY"):
        data = _get_json("https://api.tavily.com/search", body={"query": query, "max_results": max_results},
                         headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"})
        return [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")}
                for r in data.get("results", [])]
    if os.environ.get("BRAVE_API_KEY"):
        data = _get_json("https://api.search.brave.com/res/v1/web/search?"
                         + urllib.parse.urlencode({"q": query, "count": max_results}),
                         headers={"X-Subscription-Token": os.environ["BRAVE_API_KEY"]})
        return [{"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("description", "")}
                for r in (data.get("web") or {}).get("results", [])]
    return ddg_search(query, max_results)


def load_mcp_tools(config, max_chars: int = 6000) -> list:
    """Tools from MCP servers, as ordinary synchronous tools. Needs: pip install langchain-mcp-adapters

    `config` is a path to (or the dict of) a file in the format the coding CLIs share:
        {"mcpServers": {"name": {"command": "npx", "args": [...], "env": {...}},
                        "other": {"url": "https://host/mcp", "headers": {...}, "tools": ["only", "these"]}}}
    `tools` is an optional allow-list per server: every tool definition is re-sent on every model call, so
    expose only what the work needs. Results are clipped to `max_chars`. Each call opens its own
    connection to the server, so servers that keep state between calls are not supported.
    """
    try:
        from langchain_core.tools import StructuredTool
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError as exc:
        raise RuntimeError("MCP servers need: pip install langchain-mcp-adapters") from exc
    if not isinstance(config, dict):
        with open(config) as f:
            config = json.load(f)
    servers = config.get("mcpServers", config)
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()

    def wait(coro, timeout):
        return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout)

    out = []
    for server, spec in servers.items():
        if "command" in spec:
            conn = {"transport": "stdio", "command": spec["command"], "args": list(spec.get("args", [])),
                    "env": {**os.environ, **spec.get("env", {})}}
        else:
            kind = spec.get("transport") or spec.get("type") or ("sse" if spec["url"].rstrip("/").endswith("/sse") else "http")
            conn = {"transport": {"http": "streamable_http"}.get(kind, kind), "url": spec["url"]}
            if spec.get("headers"):
                conn["headers"] = spec["headers"]
        allowed = spec.get("tools")
        for tool in wait(MultiServerMCPClient({server: conn}).get_tools(), 60):
            if allowed is not None and tool.name not in allowed:
                continue

            def call(_tool=tool, **kwargs) -> str:
                try:
                    result = wait(_tool.ainvoke(kwargs), 180)
                except Exception as exc:
                    return f"{_tool.name} failed: {type(exc).__name__}: {exc}"
                text = result if isinstance(result, str) else json.dumps(result, default=str)
                return text if len(text) <= max_chars else text[:max_chars] + f"\n[clipped; {len(text)} characters in all]"

            out.append(StructuredTool.from_function(func=call, name=f"{server}_{tool.name}"[:64],
                                                    description=(tool.description or tool.name)[:400],
                                                    args_schema=tool.args_schema))
    return out


def make_tools(cwd: str, packs=(), *, search_fn=None, helper=None, on_event=None) -> list:
    """The tool functions for the enabled packs. `helper(brief) -> str` runs a delegate agent."""
    tools = []

    if "plan" in packs:
        def plan(steps: list[str], done: list[int] = []) -> str:
            """Record the parts of a multi-part job (`steps`) and which are finished (`done`, 1-based)."""
            if on_event:
                on_event("plan", "\n".join(f"  [{'x' if i in done else ' '}] {s}" for i, s in enumerate(steps, 1)))
            left = [s for i, s in enumerate(steps, 1) if i not in done]
            return f"{len(steps) - len(left)} of {len(steps)} done" + (f"; next: {left[0]}" if left else "; all done")

        tools.append(plan)

    if "web" in packs:
        def web_search(query: str, max_results: int = 5) -> str:
            """Search the web. Returns numbered results: title, URL and a short snippet."""
            try:
                hits = (search_fn or default_search)(query, max(1, min(int(max_results), 10)))
            except Exception as exc:
                return f"search failed: {type(exc).__name__}: {exc}"
            if not hits:
                return "no results"
            return "\n".join(f"{i}. {h['title'][:120]}\n   {h['url']}\n   {h['snippet'][:300]}"
                             for i, h in enumerate(hits, 1))

        def web_fetch(url: str, find: str = "", offset: int = 0, max_chars: int = 4000) -> str:
            """Fetch a web page (or a PDF/Office file by URL) as plain text. Pass `find` (words or a phrase)
            to get only the passages that mention it. The full text is saved to a file you can grep."""
            if not re.match(r"https?://", url):
                return "only http(s) URLs can be fetched"
            name = re.sub(r"^https?://", "", url)[:60] + "_" + hashlib.sha1(url.encode()).hexdigest()[:6]
            saved = f"{CACHE_DIR}/{re.sub(r'[^A-Za-z0-9._-]+', '_', name).strip('_')[:80]}.txt"
            full = os.path.join(cwd, saved)
            if os.path.exists(full):                         # fetched earlier in this project
                return _view(open(full).read(), saved, find, offset, max_chars)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; agent)"})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    kind = resp.headers.get_content_type()
                    charset = resp.headers.get_content_charset() or "utf-8"
                    raw = resp.read(8_000_000)
                if kind in ("text/html", "application/xhtml+xml"):
                    text = html_to_text(raw.decode(charset, errors="replace"))
                elif kind.startswith("text/") or kind in ("application/json", "application/xml"):
                    text = raw.decode(charset, errors="replace")
                else:                                        # PDF, Office: convert through a temp file
                    ext = os.path.splitext(url.split("?")[0])[1] or {"application/pdf": ".pdf"}.get(kind, ".bin")
                    tmp = os.path.join(cwd, CACHE_DIR, "download" + ext)
                    os.makedirs(os.path.dirname(tmp), exist_ok=True)
                    with open(tmp, "wb") as f:
                        f.write(raw)
                    try:
                        text = _convert_file(tmp)
                    finally:
                        os.remove(tmp)
            except Exception as exc:
                return f"fetch failed: {type(exc).__name__}: {exc}"
            return _view(text, _spill(cwd, name, text), find, offset, max_chars)

        tools += [web_search, web_fetch]

    if "docs" in packs:
        def _as_text(rel: str):
            """(text, saved path) for one project-relative document, converting it at most once."""
            full = os.path.join(cwd, rel)
            saved = f"{CACHE_DIR}/{re.sub(r'[^A-Za-z0-9._-]+', '_', rel).strip('_')[:80]}.txt"
            cached = os.path.join(cwd, saved)
            if os.path.exists(cached) and os.path.getmtime(cached) >= os.path.getmtime(full):
                return open(cached).read(), saved
            text = _convert_file(full)
            return text, _spill(cwd, rel, text)

        def read_document(path: str, find: str = "", offset: int = 0, max_chars: int = 6000) -> str:
            """Read a PDF, Word, Excel, PowerPoint or HTML file as text. `path` may be a glob (`contracts/*.pdf`):
            every match is converted in one call and saved as a text file you can grep. Pass `find` (words or
            a phrase) to get only the passages that mention it."""
            rel = (path[len(cwd):] if path.startswith(cwd) else path).lstrip("/")
            if any(ch in rel for ch in "*?["):
                matches = sorted(m for m in glob.glob(rel, root_dir=cwd, recursive=True)
                                 if os.path.isfile(os.path.join(cwd, m)))[:300]
                if not matches:
                    return f"no file matches {path}"
                lines, budget = [], max(500, int(max_chars)) // len(matches)
                for m in matches:
                    try:
                        text, saved = _as_text(m)
                    except Exception as exc:
                        lines.append(f"## {m}: could not read ({type(exc).__name__}: {exc})")
                        continue
                    if find.strip():
                        hit = _view(text, saved, find, 0, max(200, budget))
                        hit = hit.split("\n", 1)[1] if hit.startswith("[") and "\n" in hit else ""
                        lines.append(f"## {m} -> {saved}\n{hit}" if hit else f"## {m} -> {saved} (no match)")
                    elif len(lines) < 3:
                        lines.append(f"{m} -> {saved} ({len(text)} characters)")
                if not find.strip() and len(matches) > 3:
                    lines.append(f"... and {len(matches) - 3} more, named the same way")
                return (f"[{len(matches)} files converted to text under {CACHE_DIR}/; grep those files or "
                        "process them with one script]\n" + "\n".join(lines))
            if not os.path.isfile(os.path.join(cwd, rel)):
                return f"no such file: {path}"
            try:
                text, saved = _as_text(rel)
            except Exception as exc:
                return f"could not read {path}: {type(exc).__name__}: {exc}"
            return _view(text, saved, find, offset, max_chars)

        tools.append(read_document)

    if "delegate" in packs and helper:
        def delegate(brief: str) -> str:
            """Hand a self-contained side job to a helper agent that starts with no context; returns only its
            final answer. Give it everything it needs: goal, where to look, what form the answer takes."""
            try:
                return helper(brief)[:6000]
            except Exception as exc:
                return f"helper failed: {type(exc).__name__}: {exc}"

        tools.append(delegate)
    return tools


def _project_notes(cwd: str, limit: int = 4000) -> str:
    """AGENTS.md from the project root, as extra system prompt (the convention the coding CLIs share)."""
    path = os.path.join(cwd, "AGENTS.md")
    if not os.path.isfile(path):
        return ""
    return "\n\nProject notes (AGENTS.md):\n" + open(path, errors="replace").read()[:limit]



_PROFILE = HarnessProfile(
    excluded_tools=DROP_TOOLS,
    tool_description_overrides=TOOL_DESCRIPTIONS,
    general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
)


def _usage(messages) -> dict:
    """Token totals reported by the provider for the model calls in `messages`."""
    total = {"input": 0, "output": 0, "reasoning": 0, "total": 0, "model_calls": 0}
    for m in messages:
        meta = getattr(m, "usage_metadata", None)
        if isinstance(m, AIMessage):
            total["model_calls"] += 1
        if meta:
            total["input"] += meta.get("input_tokens", 0)
            total["output"] += meta.get("output_tokens", 0)
            total["reasoning"] += (meta.get("output_token_details") or {}).get("reasoning", 0)
            total["total"] += meta.get("total_tokens", 0)
    return total


def _dump(messages) -> list:
    """Messages as plain dicts, for reading a run afterwards (see the agent-tuning skill)."""
    out = []
    for m in messages:
        row = {"role": m.type, "content": m.content if isinstance(m.content, str) else json.dumps(m.content, default=str)}
        if isinstance(m, AIMessage):
            row["reasoning_chars"] = len(m.additional_kwargs.get("reasoning_content") or "")
            row["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]
            row["usage"] = dict(m.usage_metadata or {})
        elif m.type == "tool":
            row["name"] = m.name
        out.append(row)
    return out


def build_agent(cwd: str = ".", *, model: str | None = None, effort: str | None = None,
                base_url: str | None = None, api_key: str | None = None, system_prompt: str | None = None,
                reasoning_tail: int | None = 600, lean_tools: bool = True, soft_steps: int = 25,
                max_steps: int = 150, compact_at: int | None = 30_000, tools=(), extra_tools=(),
                search_fn=None, project_notes: bool = True, skills=None, delegated: list | None = None,
                approve: str = "all", approver=None, on_event=None, mcp=None, gate: ToolGate | None = None):
    """Return a compiled Deep Agent rooted at `cwd`.

    `reasoning_tail` is how many characters of each past reasoning block are re-sent: 600 by default,
    0 to drop reasoning, None to re-send it untouched (required by providers that validate earlier
    reasoning blocks, such as Anthropic models with extended thinking).
    After `soft_steps` model calls in one turn the agent is told to wrap up; at `max_steps` it is stopped.
    `compact_at` is the conversation size in tokens at which old tool output is cleared (the six
    most recent results are kept); None never clears.
    `tools` names the opt-in packs ("web", "docs", "plan", "delegate"); `extra_tools` are your own tool
    functions (keep each docstring to a line or two: it is re-sent on every call); `mcp` is an MCP
    server config (path or dict, see load_mcp_tools). `search_fn(query, n)` replaces the search backend.
    `approve` is "all" (never ask), "auto" (ask before anything that reaches outside the project) or
    "ask" (ask before every command and change); `approver(tool, detail, why)` answers instead of the
    terminal and returns True, False or "always". `on_event(kind, text)` receives progress
    ("tool", "refused", "plan"). `system_prompt=None` builds the prompt for the enabled packs.
    `reasoning_tail`, `lean_tools` and `system_prompt=""` exist so each technique can be switched off
    to measure what it is worth. `skills` is a list of skill directories inside the project (Agent
    Skills format, e.g. ["/skills/"]). `delegated`, if given, collects helper agents' token usage.
    The agent's ToolGate (approvals, undo journal) is available afterwards as `agent.gate`.
    """
    cwd = os.path.abspath(cwd)
    packs = tuple(p.strip() for p in (tools.split(",") if isinstance(tools, str) else tools) if p.strip())
    unknown = set(packs) - set(PACKS)
    if unknown:
        raise ValueError(f"unknown tool pack(s) {sorted(unknown)}; choose from {list(PACKS)}")
    if system_prompt is None:
        system_prompt = system_prompt_for(packs)
    if system_prompt and project_notes:
        system_prompt += _project_notes(cwd)
    # virtual_mode roots file-tool paths at `cwd`, so `pkg/module.py` means the same thing to the
    # file tools as it does to the shell.
    backend = CompactShell(root_dir=cwd, virtual_mode=True, inherit_env=True, timeout=90)
    if gate is None:
        gate = ToolGate(cwd, backend, approve, approver, on_event)
    settings = dict(model=model, effort=effort, base_url=base_url, api_key=api_key, reasoning_tail=reasoning_tail,
                    lean_tools=lean_tools, compact_at=compact_at, search_fn=search_fn, project_notes=project_notes)

    def helper(brief: str) -> str:   # a delegate: same agent and approvals, fresh context, no further delegation
        sub = build_agent(cwd, **settings, tools=tuple(p for p in packs if p not in ("delegate", "plan")),
                          extra_tools=extra_tools, soft_steps=15, max_steps=40, gate=gate)
        messages = sub.invoke({"messages": [{"role": "user", "content": brief}]})["messages"]
        if delegated is not None:
            delegated.append(_usage(messages))
        last = messages[-1].content
        return last if isinstance(last, str) else json.dumps(last, default=str)

    if lean_tools:  # four short tools; False keeps Deep Agents' full default tool set and descriptions
        register_harness_profile("openrouter", _PROFILE)
    kwargs = {}
    if base_url or os.environ.get("AGENT_BASE_URL"):
        kwargs["openrouter_api_base"] = base_url or os.environ["AGENT_BASE_URL"]
    llm = ChatOpenRouter(
        model=model or os.environ.get("AGENT_MODEL", DEFAULT_MODEL),
        openrouter_api_key=api_key or os.environ.get("OPENROUTER_API_KEY"),
        reasoning={"effort": effort or os.environ.get("AGENT_EFFORT", "max")},
        max_retries=3,
        **kwargs,
    )
    middleware = [StepBudget(soft_steps), ModelCallLimitMiddleware(run_limit=max_steps, exit_behavior="end"),
                  RetryMalformed(), gate]
    if compact_at:
        # Long sessions: once the conversation passes `compact_at` tokens, blank out old tool output in
        # one large batch (rarely, because every rewrite of history costs a cache miss).
        middleware.append(ContextEditingMiddleware(edits=[ClearToolUsesEdit(
            trigger=compact_at, clear_at_least=compact_at // 3, keep=6,
            placeholder="[old output cleared to save space; run the command again if you need it]")]))
    if reasoning_tail is not None:
        middleware.insert(0, TrimReasoning(reasoning_tail))
    all_tools = [*make_tools(cwd, packs, search_fn=search_fn, helper=helper, on_event=on_event), *extra_tools,
                 *(load_mcp_tools(mcp) if mcp else [])]
    agent = create_deep_agent(model=llm, backend=backend, system_prompt=system_prompt, middleware=middleware,
                              skills=list(skills) if skills else None, tools=all_tools)
    agent.gate = gate
    return agent


REVIEW_NOTE = (
    "[review] Before this counts as finished, check it once against what was asked. Re-read the task text and "
    "every instruction file it points to (do not rely on memory), and for each explicit requirement compare "
    "your result with the literal wording: file names and formats, edge cases, empty or unusual values, and "
    "rules about which source or which case takes precedence. Fix whatever does not match and leave alone "
    "whatever does. Then give the final message.")


def _image_block(path: str) -> dict:
    kind = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        return {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{base64.b64encode(f.read()).decode()}"}}


class Session:
    """A conversation with the agent that can span several turns, be saved and resumed, and undo file edits.

        s = Session("path/to/project", tools="web", approve="auto")
        print(s.send("why does test_api fail?")["final"])
        print(s.send("fix it")["final"])
        s.undo()                       # put back the files the last turn changed

    `review_after`: when a turn took at least this many model calls, the agent is sent back once to
    check its result against the task text before the turn ends. Off (None) by default because it
    costs tokens: measured at 12, sessions of three or six assignments used about twice the tokens
    and all 20 passed every assignment, against 46 of 54 sessions without it. Turn it on for long
    unattended jobs where a missed detail is expensive.
    `verify` / `verify_rounds`: a shell command that defines "done"; see run().
    `path`: a file to load the conversation from if it exists, and save it to after every turn.
    Everything else is passed to build_agent.
    """

    def __init__(self, cwd: str = ".", *, review_after: int | None = None, verify: str | None = None,
                 verify_rounds: int = 2, path: str | None = None, **agent_kwargs):
        self.cwd = os.path.abspath(cwd)
        self.review_after, self.verify, self.verify_rounds, self.path = review_after, verify, verify_rounds, path
        self.delegated: list = []
        self.agent = build_agent(self.cwd, delegated=self.delegated, **agent_kwargs)
        self.gate: ToolGate = self.agent.gate
        self.messages: list = []
        self.interrupted = False
        self._turn_mark = 0
        if path and os.path.exists(path):
            with open(path) as f:
                self.messages = messages_from_dict(json.load(f)["messages"])

    def _invoke(self, messages: list) -> list:
        """Run the agent until it stops. Ctrl-C keeps what was completed so far."""
        try:
            for state in self.agent.stream({"messages": messages}, stream_mode="values"):
                messages = state["messages"]
        except KeyboardInterrupt:
            self.interrupted = True
        return messages

    @staticmethod
    def _calls_since(messages: list, start: int) -> int:
        return sum(1 for m in messages[start:] if isinstance(m, AIMessage))

    def send(self, text: str, images=()) -> dict:
        """One turn. Returns {"final", "model_calls", "tokens", "verified", "reviewed", "refused", "error"};
        `model_calls` and `tokens` are totals for the whole session."""
        summary = {"final": "", "model_calls": 0, "tokens": {}, "verified": None, "reviewed": False,
                   "refused": 0, "error": None}
        previous = os.getcwd()
        os.chdir(self.cwd)
        self.interrupted, self._turn_mark, refused_before = False, len(self.gate.journal), self.gate.refused
        content = [{"type": "text", "text": text}, *map(_image_block, images)] if images else text
        start = len(self.messages)
        messages = [*self.messages, HumanMessage(content)]
        try:
            messages = self._invoke(messages)
            if (self.review_after and not self.interrupted
                    and self._calls_since(messages, start) >= self.review_after):
                summary["reviewed"] = True
                messages = self._invoke([*messages, HumanMessage(REVIEW_NOTE)])
            for attempt in range(self.verify_rounds + 1):
                if not self.verify or self.interrupted:
                    break
                check = subprocess.run(self.verify, shell=True, cwd=self.cwd, capture_output=True, text=True,
                                       timeout=900)
                summary["verified"] = check.returncode == 0
                if summary["verified"] or attempt == self.verify_rounds:
                    break
                messages = self._invoke([*messages, HumanMessage(
                    f"[check failed] `{self.verify}` exited {check.returncode}. End of its output:\n"
                    f"{(check.stdout + check.stderr)[-3000:]}\nFix this, then stop.")])
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            os.chdir(previous)
        self.messages = messages
        last = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        if last is not None and len(messages) > start + 1:
            summary["final"] = last.content if isinstance(last.content, str) else json.dumps(last.content, default=str)
        if self.interrupted:
            summary["error"] = summary["error"] or "interrupted"
        summary["tokens"] = self.tokens()
        summary["model_calls"] = sum(1 for m in messages if isinstance(m, AIMessage))
        summary["refused"] = self.gate.refused - refused_before
        if self.path:
            self.save(self.path)
        return summary

    def tokens(self) -> dict:
        """What the provider billed for this session so far, helpers included."""
        usage = _usage(self.messages)
        for extra in self.delegated:
            for key in usage:
                usage[key] += extra[key]
        return usage

    def undo(self) -> list[str]:
        """Put back the files that write_file/edit_file changed in the last turn. Shell effects are not undone."""
        return self.gate.undo(self._turn_mark)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"cwd": self.cwd, "messages": messages_to_dict(self.messages)}, f)


def run(task: str, cwd: str = ".", *, transcript: str | None = None, images=(), **kwargs) -> dict:
    """Run one task to completion. Returns {"final", "model_calls", "tokens", "verified", "reviewed",
    "refused", "error"}.

    `tokens` is what the provider billed: input, output, reasoning and total, helpers included.
    `transcript` is a path to save the conversation to as readable JSON. `images` are files to show the
    model with the task (needs a model that accepts images).
    `verify` is a shell command that defines "done" (a test, a linter, a script that checks the output
    file). If it exits non-zero after the agent stops, the end of its output is handed back and the agent
    continues, up to `verify_rounds` times. `verified` is None when no check was given. Use a check whose
    output says what is wrong.
    `approve` defaults to "all" here, because nobody is watching a call from code; the command line
    defaults to "auto". Other keyword arguments are those of Session and build_agent.
    """
    try:
        session = Session(cwd, **kwargs)
    except Exception as exc:
        return {"final": "", "model_calls": 0, "tokens": {}, "verified": None, "reviewed": False, "refused": 0,
                "error": f"{type(exc).__name__}: {exc}"}
    summary = session.send(task, images)
    if transcript:
        with open(transcript, "w") as f:
            json.dump(_dump(session.messages), f, indent=1)
    return summary


def _print_event(kind: str, text: str) -> None:
    mark = {"tool": "  ·", "refused": "  ✗ refused", "plan": "  plan"}.get(kind, "  " + kind)
    print(f"{mark} {text}" if kind != "plan" else f"{mark}\n{text}", file=sys.stderr, flush=True)


def chat(session: Session) -> int:
    """A minimal interactive loop. Ctrl-C stops the current turn and keeps the conversation."""
    print("Interactive session. /undo restores files changed by the last turn, /tokens shows usage, "
          "/save FILE saves, /exit leaves.", file=sys.stderr)
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not line:
            continue
        if line in ("/exit", "/quit"):
            return 0
        if line == "/undo":
            print("restored: " + (", ".join(session.undo()) or "nothing to undo"))
        elif line == "/tokens":
            print(json.dumps(session.tokens()))
        elif line.startswith("/save "):
            session.save(line[6:].strip())
        else:
            result = session.send(line)
            print(result["final"] or "")
            if result["error"]:
                print(f"[{result['error']}]", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description="Token-efficient Deep Agents agent")
    ap.add_argument("task", nargs="?", help="task text; read from stdin if omitted")
    ap.add_argument("--cwd", default=".", help="project directory (default: current)")
    ap.add_argument("--model")
    ap.add_argument("--effort")
    ap.add_argument("--json", action="store_true", help="print a JSON summary instead of the final message")
    ap.add_argument("--tools", default=os.environ.get("AGENT_TOOLS", ""),
                    help="comma-separated tool packs: web, docs, plan, delegate (default: none)")
    ap.add_argument("--approve", choices=APPROVAL_MODES, default=os.environ.get("AGENT_APPROVE", "auto"),
                    help="ask: confirm every command and change; auto (default): confirm only what reaches "
                         "outside the project; all: never ask")
    ap.add_argument("--chat", action="store_true", help="interactive session")
    ap.add_argument("--session", help="file to resume the conversation from and save it to")
    ap.add_argument("--mcp", help="MCP server config file (mcpServers format)")
    ap.add_argument("--image", action="append", default=[], help="image file to show with the task (repeatable)")
    ap.add_argument("--verify", help="shell command that must exit 0 before the agent may stop")
    ap.add_argument("--review", action="store_true",
                    help="on turns of 12+ model calls, send the agent back once to check its work against the task")
    ap.add_argument("--skills", help="comma-separated skill directories inside the project, e.g. /skills/")
    ap.add_argument("--transcript", help="save the conversation to this JSON file")
    ap.add_argument("--quiet", action="store_true", help="do not print tool activity to stderr")
    ap.add_argument("--keep-reasoning", action="store_true", help="ablation: re-send past reasoning like stock")
    ap.add_argument("--drop-reasoning", action="store_true", help="ablation: re-send no past reasoning at all")
    ap.add_argument("--no-compact", action="store_true", help="ablation: never clear old tool output")
    ap.add_argument("--stock-tools", action="store_true", help="ablation: Deep Agents' default tools and descriptions")
    ap.add_argument("--no-system-prompt", action="store_true", help="ablation: empty system prompt like stock")
    args = ap.parse_args()
    show = not args.quiet and not args.json and (args.chat or sys.stderr.isatty())
    extra = {"reasoning_tail": None if args.keep_reasoning else 0 if args.drop_reasoning else 600,
             "lean_tools": not args.stock_tools, "tools": args.tools, "verify": args.verify,
             "skills": [x for x in (args.skills or "").split(",") if x] or None,
             "approve": args.approve, "mcp": args.mcp, "path": args.session,
             "review_after": 12 if args.review else None, "on_event": _print_event if show else None,
             "model": args.model, "effort": args.effort}
    if args.no_compact:
        extra["compact_at"] = None
    if args.no_system_prompt:
        extra["system_prompt"] = ""
    if args.chat:
        return chat(Session(args.cwd, **extra))
    task = args.task or sys.stdin.read()
    summary = run(task, args.cwd, transcript=args.transcript, images=args.image, **extra)
    print(json.dumps(summary) if args.json else (summary["error"] or summary["final"]))
    return 1 if summary["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
