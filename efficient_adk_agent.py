"""A token-efficient general agent (code and knowledge work) built on Google's Agent Development Kit (ADK).

The same recipe and features as efficient_deep_agent.py, ported to ADK. Standalone: this one file is
the whole harness. Copy it into any project.

    pip install google-adk litellm
    pip install ddgs "markitdown[pdf,docx,xlsx,pptx]"     # only for --tools web / docs
    export OPENROUTER_API_KEY=sk-or-...
    python efficient_adk_agent.py "fix the failing test in tests/test_api.py"
    python efficient_adk_agent.py --tools web,docs "compare the Q3 report in reports/ with what the vendor publishes"
    python efficient_adk_agent.py --verify "pytest -q tests/test_api.py" "make the API tests pass"
    python efficient_adk_agent.py --approve ask --chat            # interactive, confirm every command
    python efficient_adk_agent.py --cwd path/to/repo --model deepseek/deepseek-v4.1-flash-1017 < task.txt

or from Python:

    from efficient_adk_agent import run, Session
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
6. A step budget.                  After 25 model calls in a turn the agent is reminded to finish and
                                   not polish (in the request only, not in the stored history); at
                                   150 it is stopped.
7. Compaction for long sessions.   Past ~30K tokens of conversation, old tool output is cleared
                                   in one batch, keeping the latest six results.

Everything in 3, 6 and 7 happens in one `before_model_callback`, which edits the outgoing
request and leaves the ADK session untouched.

Beyond the four core tools there are opt-in tool packs, off by default because every tool
definition is re-sent on every call:

    web        web_search, web_fetch     search results as title/URL/snippet; pages as plain text,
                                         only the passages matching `find`, full text spilled to a file
    docs       read_document             PDF / Word / Excel / PowerPoint / HTML as text, same spill rule
    plan       plan                      a visible checklist for multi-part work
    delegate   delegate                  a helper agent with a fresh context; only its answer comes back

plus MCP servers (`--mcp config.json`), and for reliability and safety:

    approvals  `--approve ask|auto|all`  see the Approvals section below
    review     `--review`                on a long turn the agent is sent back once to check its result
                                         against the task text (off by default: it costs tokens)
    verify     `--verify CMD`            a command that must exit 0 before the agent may stop
    sessions   `--chat`, `--session F`   several turns, saved and resumed, with undo of file edits
    notes      AGENTS.md in the project root is appended to the system prompt

The model is reached through ADK's LiteLLM wrapper against any OpenAI-compatible
chat-completions endpoint (OpenRouter by default).

Environment (all optional except the key):
    OPENROUTER_API_KEY   API key
    AGENT_MODEL          model id            (default deepseek/deepseek-v4.1-flash-1017)
    AGENT_EFFORT         reasoning effort    (default max)
    AGENT_BASE_URL       API base URL        (default https://openrouter.ai/api/v1)
    AGENT_TOOLS          tool packs          (default none; e.g. "web,docs")
    AGENT_APPROVE        approval mode for the command line (default auto)
    TAVILY_API_KEY / BRAVE_API_KEY   search backend for web_search (default: keyless ddgs)
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import glob
import hashlib
import html.parser
import json
import logging
import mimetypes
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request

from google.adk.agents import LlmAgent
from google.adk.events import Event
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

CLEARED = "[old output cleared to save space; run the command again if you need it]"
INTERRUPTED = "[interrupted before this call finished; no result was recorded]"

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

class ToolGate:
    """Approvals, progress events and an undo journal, at the one place every tool call passes through
    (the agent's `before_tool_callback` and `after_tool_callback`)."""

    ALWAYS_FREE = frozenset({"read_file", "read_document", "plan", "delegate"})
    OWN_TOOLS = frozenset({"execute", "read_file", "edit_file", "write_file", "web_search", "web_fetch",
                           "read_document", "plan", "delegate"})

    def __init__(self, workspace: Workspace, mode: str = "all", approver=None, on_event=None):
        if mode not in APPROVAL_MODES:
            raise ValueError(f"approve must be one of {APPROVAL_MODES}")
        self.workspace, self.cwd, self.mode = workspace, workspace.cwd, mode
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
        if name not in ("write_file", "edit_file"):
            return
        try:
            path = self.workspace.resolve(str(args.get("file_path", "")))
            self.journal.append((path, open(path, "rb").read() if os.path.isfile(path) else None))
        except Exception:
            pass

    def before_tool(self, tool, args, tool_context):
        """Returns a refusal as the tool's result, or None to let the call run."""
        name, args = tool.name, args or {}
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
                return {"result": f"[not approved] This call was refused because it {why}. Do not retry it or look "
                                  "for another way to do the same thing. Carry on without it, and if the task "
                                  "cannot be finished without it, say so in your final message."}
        if self.on_event:
            self.on_event("tool", f"{name}: {detail[:200]}")
        self._snapshot(name, args)
        return None

    def after_tool(self, tool, args, tool_context, tool_response):
        """Results of tools this file does not own (MCP servers, your own tools) are flattened to text and clipped."""
        if tool.name in self.OWN_TOOLS:
            return None
        text = _response_text(tool_response)
        limit = self.workspace.max_chars
        if len(text) > limit:
            text = text[:limit] + f"\n[clipped; {len(text)} characters in all]"
        return {"result": text}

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

def load_mcp_toolsets(config) -> list:
    """ADK toolsets for MCP servers.

    `config` is a path to (or the dict of) a file in the format the coding CLIs share:
        {"mcpServers": {"name": {"command": "npx", "args": [...], "env": {...}},
                        "other": {"url": "https://host/mcp", "headers": {...}, "tools": ["only", "these"]}}}
    `tools` is an optional allow-list per server: every tool definition is re-sent on every model call, so
    expose only what the work needs. Tool names are prefixed with the server name, and results are
    flattened to text and clipped by the ToolGate.
    """
    from google.adk.tools.mcp_tool.mcp_toolset import (McpToolset, SseConnectionParams, StdioConnectionParams,
                                                       StdioServerParameters, StreamableHTTPConnectionParams)
    if not isinstance(config, dict):
        with open(config) as f:
            config = json.load(f)
    out = []
    for server, spec in config.get("mcpServers", config).items():
        if "command" in spec:
            params = StdioConnectionParams(timeout=60, server_params=StdioServerParameters(
                command=spec["command"], args=list(spec.get("args", [])), env={**os.environ, **spec.get("env", {})}))
        else:
            kind = spec.get("transport") or spec.get("type") or ("sse" if spec["url"].rstrip("/").endswith("/sse") else "http")
            cls = SseConnectionParams if kind == "sse" else StreamableHTTPConnectionParams
            params = cls(url=spec["url"], headers=spec.get("headers") or None)
        out.append(McpToolset(connection_params=params, tool_filter=spec.get("tools"), tool_name_prefix=server,
                              errlog=open(os.devnull, "w")))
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
    - step reminder after `soft_steps` model calls in the current turn; a clean stop at `max_steps`
    - a tool call left without a result (the turn was interrupted) is given a placeholder result,
      because providers reject a conversation with an unanswered call
    """

    def __init__(self, system_prompt: str | None, reasoning_tail: int | None, soft_steps: int, max_steps: int,
                 compact_at: int | None, keep_results: int = 6):
        self.system_prompt = system_prompt
        self.reasoning_tail = reasoning_tail
        self.soft_steps, self.max_steps = soft_steps, max_steps
        self.compact_at, self.keep_results = compact_at, keep_results
        self.cleared: set[str] = set()   # ids of tool results already blanked
        self.model_calls = 0
        self.gate: ToolGate | None = None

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

    # -- interrupted calls -------------------------------------------------------------------
    @staticmethod
    def _answer_dangling(contents: list) -> list:
        answered = {p.function_response.id for c in contents for p in c.parts or [] if p.function_response}
        out = []
        for i, c in enumerate(contents):
            out.append(c)
            if c.role != "model" or i == len(contents) - 1:
                continue
            missing = [p.function_call for p in c.parts or []
                       if p.function_call and p.function_call.id and p.function_call.id not in answered]
            if missing:
                out.append(types.Content(role="user", parts=[types.Part(function_response=types.FunctionResponse(
                    id=fc.id, name=fc.name, response={"result": INTERRUPTED})) for fc in missing]))
        return out

    @staticmethod
    def _steps_this_turn(contents) -> int:
        """Model calls since the last message from outside (a user text, not a tool result)."""
        used = 0
        for c in reversed(contents):
            if c.role == "model":
                used += 1
            elif any(p.text for p in c.parts or []) and not any(p.function_response for p in c.parts or []):
                break
        return used

    # -- the callback ------------------------------------------------------------------------
    def __call__(self, callback_context, llm_request):
        used = self._steps_this_turn(llm_request.contents)
        if used >= self.max_steps:
            return LlmResponse(content=types.Content(role="model", parts=[types.Part(
                text=f"Stopped after {used} steps (step limit).")]))
        if self.system_prompt is not None:
            llm_request.config.system_instruction = self.system_prompt or None
        contents = self._answer_dangling(list(llm_request.contents))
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


def _malformed_only(response) -> bool:
    """True when the model answered with tool calls and none of them has arguments that parse."""
    try:
        calls = response.choices[0].message.tool_calls or []
    except (AttributeError, IndexError, TypeError):
        return False
    if not calls:
        return False
    for call in calls:
        raw = call.function.arguments
        if not isinstance(raw, str) or not raw.strip():
            return False
        try:
            json.loads(raw)
            return False
        except ValueError:
            continue
    return True


class LeanWire(LiteLLMClient):
    """Last stop before the request leaves: undo two things ADK's LiteLLM adapter adds, and ask again
    when the answer is unusable.

    ADK wraps a tool's string result as {"result": "..."} and sends that JSON, so every newline
    and quote in shell output or file text is escaped. Tool results go out as the plain string.
    Pydantic "title" entries are dropped from the tool schemas.

    Small models occasionally emit tool arguments that are not valid JSON (truncated or doubled).
    ADK then has no runnable call and the turn ends with the work half done, so the same request
    is sent again, up to `retries` times (non-streaming calls only).
    """

    retries = 2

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
        messages, tools = self._plain(messages), self._untitled(tools) if tools else tools
        response = await super().acompletion(model=model, messages=messages, tools=tools, **kwargs)
        for _ in range(self.retries):
            if kwargs.get("stream") or not _malformed_only(response):
                break
            response = await super().acompletion(model=model, messages=messages, tools=tools, **kwargs)
        return response

    def completion(self, model, messages, tools, stream=False, **kwargs):
        return super().completion(model=model, messages=self._plain(messages),
                                  tools=self._untitled(tools) if tools else tools, stream=stream, **kwargs)


def _response_text(response) -> str:
    if isinstance(response, dict) and set(response) == {"result"} and isinstance(response["result"], str):
        return response["result"]
    if isinstance(response, dict) and isinstance(response.get("content"), list):     # an MCP tool result
        texts = [c.get("text", "") for c in response["content"] if isinstance(c, dict) and c.get("type") == "text"]
        if texts:
            return "\n".join(texts)
    return response if isinstance(response, str) else json.dumps(response, default=str)


def _project_notes(cwd: str, limit: int = 4000) -> str:
    """AGENTS.md from the project root, as extra system prompt (the convention the coding CLIs share)."""
    path = os.path.join(cwd, "AGENTS.md")
    if not os.path.isfile(path):
        return ""
    return "\n\nProject notes (AGENTS.md):\n" + open(path, errors="replace").read()[:limit]

def build_agent(cwd: str = ".", *, model: str | None = None, effort: str | None = None,
                base_url: str | None = None, api_key: str | None = None, system_prompt: str | None = None,
                reasoning_tail: int | None = 600, soft_steps: int = 25, max_steps: int = 150,
                compact_at: int | None = 30_000, tools=(), extra_tools=(), search_fn=None,
                project_notes: bool = True, delegated: list | None = None, approve: str = "all",
                approver=None, on_event=None, mcp=None, gate: ToolGate | None = None) -> LlmAgent:
    """Return an ADK LlmAgent rooted at `cwd`. Its request editor is at `agent.before_model_callback`,
    and the ToolGate (approvals, undo journal) at `agent.before_model_callback.gate`.

    `reasoning_tail` is how many characters of each past reasoning block are re-sent: 600 by default,
    0 to drop reasoning, None to re-send it untouched (required by providers that validate earlier
    reasoning blocks, such as Anthropic models with extended thinking, and by Gemini thought signatures).
    After `soft_steps` model calls in one turn the agent is told to wrap up; at `max_steps` it is stopped.
    `compact_at` is the conversation size in tokens (estimated) at which old tool output is cleared
    (the six most recent results are kept); None never clears.
    `tools` names the opt-in packs ("web", "docs", "plan", "delegate"); `extra_tools` are your own tool
    functions or ADK tools (keep each docstring to a line or two: it is re-sent on every call); `mcp` is
    an MCP server config (path or dict, see load_mcp_toolsets). `search_fn(query, n)` replaces the search
    backend. `approve` is "all" (never ask), "auto" (ask before anything that reaches outside the
    project) or "ask" (ask before every command and change); `approver(tool, detail, why)` answers
    instead of the terminal and returns True, False or "always". `on_event(kind, text)` receives progress
    ("tool", "refused", "plan"). `system_prompt=None` builds the prompt for the enabled packs;
    `system_prompt=""` leaves ADK's default instruction. `delegated`, if given, collects helper agents'
    token usage.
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
    workspace = Workspace(cwd)
    if gate is None:
        gate = ToolGate(workspace, approve, approver, on_event)
    settings = dict(model=model, effort=effort, base_url=base_url, api_key=api_key, reasoning_tail=reasoning_tail,
                    compact_at=compact_at, search_fn=search_fn, project_notes=project_notes)

    def helper(brief: str) -> str:   # a delegate: same agent and approvals, fresh context, no further delegation
        def work():
            sub = Session(cwd, review_after=None, **settings, extra_tools=extra_tools, soft_steps=15, max_steps=40,
                          tools=tuple(p for p in packs if p not in ("delegate", "plan")), gate=gate)
            try:
                result = sub.send(brief)
            finally:
                sub.close()
            if delegated is not None:
                delegated.append(result["tokens"])
            return result["final"] or result["error"] or ""
        with concurrent.futures.ThreadPoolExecutor(1) as pool:   # its own event loop, off the running one
            return pool.submit(work).result()

    llm = LiteLlm(
        # "openai/" tells LiteLLM to speak plain chat-completions to `api_base`.
        model="openai/" + (model or os.environ.get("AGENT_MODEL", DEFAULT_MODEL)),
        api_base=base_url or os.environ.get("AGENT_BASE_URL", DEFAULT_BASE_URL),
        api_key=api_key or os.environ.get("OPENROUTER_API_KEY"),
        extra_body={"reasoning": {"effort": effort or os.environ.get("AGENT_EFFORT", "max")}},
        num_retries=3,
        llm_client=LeanWire(),
    )
    economy = Economy(system_prompt, reasoning_tail, soft_steps, max_steps, compact_at)
    economy.gate = gate
    return LlmAgent(
        name="agent",
        model=llm,
        instruction=system_prompt,
        tools=[*workspace.tools(), *make_tools(cwd, packs, search_fn=search_fn, helper=helper, on_event=on_event),
               *extra_tools, *(load_mcp_toolsets(mcp) if mcp else [])],
        before_model_callback=economy,
        before_tool_callback=gate.before_tool,
        after_tool_callback=gate.after_tool,
        include_contents="default",
    )


REVIEW_NOTE = (
    "[review] Before this counts as finished, check it once against what was asked. Re-read the task text and "
    "every instruction file it points to (do not rely on memory), and for each explicit requirement compare "
    "your result with the literal wording: file names and formats, edge cases, empty or unusual values, and "
    "rules about which source or which case takes precedence. Fix whatever does not match and leave alone "
    "whatever does. Then give the final message.")

def _image_part(path: str) -> types.Part:
    with open(path, "rb") as f:
        return types.Part.from_bytes(data=f.read(), mime_type=mimetypes.guess_type(path)[0] or "image/png")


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
        self.economy: Economy = self.agent.before_model_callback
        self.gate: ToolGate = self.economy.gate
        self.interrupted = False
        self._turn_mark = 0
        self._loop = asyncio.new_event_loop()
        self._service = InMemorySessionService()
        self._session = self._loop.run_until_complete(self._service.create_session(app_name="agent", user_id="user"))
        self._runner = Runner(agent=self.agent, app_name="agent", session_service=self._service)
        if path and os.path.exists(path):
            with open(path) as f:
                saved = json.load(f)
            self.economy.cleared = set(saved.get("cleared", []))
            for row in saved["events"]:
                self._loop.run_until_complete(self._service.append_event(self._session, Event.model_validate(row)))

    # -- running -----------------------------------------------------------------------------
    async def _run(self, content: types.Content) -> str:
        final = ""
        async for event in self._runner.run_async(user_id="user", session_id=self._session.id, new_message=content):
            if event.is_final_response() and event.content and event.content.parts:
                final = "".join(p.text or "" for p in event.content.parts if not p.thought)
        return final

    def _invoke(self, content: types.Content) -> str:
        """Run the agent until it stops. Ctrl-C keeps what was completed so far."""
        task = self._loop.create_task(self._run(content))
        try:
            return self._loop.run_until_complete(task)
        except KeyboardInterrupt:
            self.interrupted = True
            task.cancel()
            try:
                self._loop.run_until_complete(task)
            except BaseException:
                pass
            return ""

    def events(self) -> list:
        """Every event of the conversation so far (ADK Event objects)."""
        return self._loop.run_until_complete(self._service.get_session(
            app_name="agent", user_id="user", session_id=self._session.id)).events

    def send(self, text: str, images=()) -> dict:
        """One turn. Returns {"final", "model_calls", "tokens", "verified", "reviewed", "refused", "error"};
        `model_calls` and `tokens` are totals for the whole session."""
        summary = {"final": "", "model_calls": 0, "tokens": {}, "verified": None, "reviewed": False,
                   "refused": 0, "error": None}
        previous = os.getcwd()
        os.chdir(self.cwd)
        self.interrupted, self._turn_mark, refused_before = False, len(self.gate.journal), self.gate.refused
        calls_before = self.economy.model_calls

        def user(message: str, *extra) -> types.Content:
            return types.Content(role="user", parts=[types.Part(text=message), *extra])

        try:
            final = self._invoke(user(text, *map(_image_part, images)))
            if (self.review_after and not self.interrupted
                    and self.economy.model_calls - calls_before >= self.review_after):
                summary["reviewed"] = True
                final = self._invoke(user(REVIEW_NOTE)) or final
            for attempt in range(self.verify_rounds + 1):
                if not self.verify or self.interrupted:
                    break
                check = subprocess.run(self.verify, shell=True, cwd=self.cwd, capture_output=True, text=True,
                                       timeout=900)
                summary["verified"] = check.returncode == 0
                if summary["verified"] or attempt == self.verify_rounds:
                    break
                final = self._invoke(user(
                    f"[check failed] `{self.verify}` exited {check.returncode}. End of its output:\n"
                    f"{(check.stdout + check.stderr)[-3000:]}\nFix this, then stop.")) or final
            summary["final"] = final
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            os.chdir(previous)
        if self.interrupted:
            summary["error"] = summary["error"] or "interrupted"
        summary["tokens"] = self.tokens()
        summary["model_calls"] = summary["tokens"]["model_calls"]
        summary["refused"] = self.gate.refused - refused_before
        if self.path:
            self.save(self.path)
        return summary

    # -- bookkeeping -------------------------------------------------------------------------
    def tokens(self) -> dict:
        """What the provider billed for this session so far, helpers included (a retried malformed
        answer is billed but not counted here)."""
        total = {"input": 0, "output": 0, "reasoning": 0, "total": 0, "model_calls": 0}
        for event in self.events():
            meta = event.usage_metadata
            if meta is None:
                continue
            total["model_calls"] += 1
            total["input"] += meta.prompt_token_count or 0
            total["output"] += meta.candidates_token_count or 0        # LiteLLM counts reasoning inside this
            total["reasoning"] += meta.thoughts_token_count or 0
            total["total"] += meta.total_token_count or 0
        for extra in self.delegated:
            for key in total:
                total[key] += extra.get(key, 0)
        return total

    def undo(self) -> list[str]:
        """Put back the files that write_file/edit_file changed in the last turn. Shell effects are not undone."""
        return self.gate.undo(self._turn_mark)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"cwd": self.cwd, "cleared": sorted(self.economy.cleared),
                       "events": [e.model_dump(mode="json", exclude_none=True) for e in self.events()]}, f)

    def transcript(self) -> list:
        """The conversation as plain dicts, for reading a run afterwards."""
        rows = []
        for event in self.events():
            parts = (event.content.parts if event.content else None) or []
            row = {"role": event.content.role if event.content else event.author,
                   "content": "".join(p.text or "" for p in parts if p.text and not p.thought),
                   "reasoning_chars": sum(len(p.text or "") for p in parts if p.thought),
                   "tool_calls": [{"name": p.function_call.name, "args": p.function_call.args}
                                  for p in parts if p.function_call],
                   "tool_results": [_response_text(p.function_response.response) for p in parts if p.function_response]}
            if event.usage_metadata:
                row["usage"] = {"input": event.usage_metadata.prompt_token_count,
                                "total": event.usage_metadata.total_token_count}
            rows.append(row)
        return rows

    def close(self) -> None:
        """Shut down MCP connections and the event loop."""
        try:
            self._loop.run_until_complete(self._runner.close())
            pending = [t for t in asyncio.all_tasks(self._loop) if not t.done()]   # LiteLLM's background logger
            for task in pending:
                task.cancel()
            self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        except Exception:
            pass
        self._loop.close()


def run(task: str, cwd: str = ".", *, transcript: str | None = None, images=(), **kwargs) -> dict:
    """Run one task to completion. Returns {"final", "model_calls", "tokens", "verified", "reviewed",
    "refused", "error"}.

    `tokens` is what the provider reported: input, output, reasoning and total, helpers included.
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
    try:
        summary = session.send(task, images)
        if transcript:
            with open(transcript, "w") as f:
                json.dump(session.transcript(), f, indent=1, default=str)
    finally:
        session.close()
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
    ap = argparse.ArgumentParser(description="Token-efficient agent on Google ADK")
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
    ap.add_argument("--transcript", help="save the conversation to this JSON file")
    ap.add_argument("--quiet", action="store_true", help="do not print tool activity to stderr")
    ap.add_argument("--keep-reasoning", action="store_true", help="ablation: re-send past reasoning in full")
    ap.add_argument("--drop-reasoning", action="store_true", help="ablation: re-send no past reasoning at all")
    ap.add_argument("--no-compact", action="store_true", help="ablation: never clear old tool output")
    ap.add_argument("--no-system-prompt", action="store_true", help="ablation: ADK's default instruction only")
    args = ap.parse_args()
    logging.disable(logging.WARNING)   # keep library chatter off the output
    show = not args.quiet and not args.json and (args.chat or sys.stderr.isatty())
    extra = {"reasoning_tail": None if args.keep_reasoning else 0 if args.drop_reasoning else 600,
             "tools": args.tools, "verify": args.verify, "approve": args.approve, "mcp": args.mcp,
             "path": args.session, "review_after": 12 if args.review else None,
             "on_event": _print_event if show else None, "model": args.model, "effort": args.effort}
    if args.no_compact:
        extra["compact_at"] = None
    if args.no_system_prompt:
        extra["system_prompt"] = ""
    if args.chat:
        session = Session(args.cwd, **extra)
        try:
            return chat(session)
        finally:
            session.close()
    task = args.task or sys.stdin.read()
    summary = run(task, args.cwd, transcript=args.transcript, images=args.image, **extra)
    print(json.dumps(summary) if args.json else (summary["error"] or summary["final"]))
    return 1 if summary["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
