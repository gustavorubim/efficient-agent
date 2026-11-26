"""A token-efficient general agent (code and knowledge work) built on LangChain Deep Agents.

Standalone: this one file is the whole harness. Copy it into any project.

    pip install deepagents langchain-openrouter
    pip install ddgs "markitdown[pdf,docx,xlsx,pptx]"     # only for --tools web / docs
    export OPENROUTER_API_KEY=sk-or-...
    python efficient_deep_agent.py "fix the failing test in tests/test_api.py"
    python efficient_deep_agent.py --tools web,docs "compare the Q3 report in reports/ with what the vendor publishes"
    python efficient_deep_agent.py --verify "pytest -q tests/test_api.py" "make the API tests pass"
    python efficient_deep_agent.py --cwd path/to/repo --model deepseek/deepseek-v4.1-flash-1017 < task.txt

or from Python:

    from efficient_deep_agent import run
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
6. A step budget.                 After 25 model calls the agent is reminded to finish
                                  and not polish; at 150 it is stopped. See StepBudget.
7. Compaction for long sessions.  Past 30K tokens of conversation, old tool output is
                                  cleared in one batch, keeping the latest six results.

Beyond the four core tools (shell, read, edit, write) there are opt-in tool packs. They are
off by default because every tool definition is re-sent on every call:

    web        web_search, web_fetch     search results as title/URL/snippet; pages as plain text,
                                         only the passages matching `find`, full text spilled to a file
    docs       read_document             PDF / Word / Excel / PowerPoint / HTML as text, same spill rule
    delegate   delegate                  a helper agent with a fresh context; only its answer comes back

and two reliability features: `verify` (a command that must exit 0 before the agent may stop; its
output is fed back on failure) and project notes (AGENTS.md in the project root is appended to the
system prompt).

Environment (all optional except the key):
    OPENROUTER_API_KEY   API key
    AGENT_MODEL          model id            (default deepseek/deepseek-v4.1-flash-1017)
    AGENT_EFFORT         reasoning effort    (default max)
    AGENT_BASE_URL       API base URL        (default OpenRouter)
    AGENT_TOOLS          tool packs          (default none; e.g. "web,docs")
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import html.parser
import json
import os
import re
import subprocess
import sys
import urllib.request

from deepagents import GeneralPurposeSubagentProfile, HarnessProfile, create_deep_agent, register_harness_profile
from deepagents.backends import LocalShellBackend
from langchain.agents.middleware import (AgentMiddleware, ClearToolUsesEdit, ContextEditingMiddleware,
                                         ModelCallLimitMiddleware)
from langchain_core.messages import AIMessage, HumanMessage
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
- Final message: if the task asked a question, the answer itself, as short as is complete; otherwise one or \
two sentences saying what you did.\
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
        used = sum(1 for m in request.messages if isinstance(m, AIMessage))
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


def make_tools(cwd: str, packs=(), *, search_fn=None, helper=None) -> list:
    """The tool functions for the enabled packs. `helper(brief) -> str` runs a delegate agent."""
    tools = []

    if "web" in packs:
        def web_search(query: str, max_results: int = 5) -> str:
            """Search the web. Returns numbered results: title, URL and a short snippet."""
            try:
                hits = (search_fn or ddg_search)(query, max(1, min(int(max_results), 10)))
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
                search_fn=None, project_notes: bool = True, skills=None, delegated: list | None = None):
    """Return a compiled Deep Agent rooted at `cwd`.

    `reasoning_tail` is how many characters of each past reasoning block are re-sent: 600 by default,
    0 to drop reasoning, None to re-send it untouched (required by providers that validate earlier
    reasoning blocks, such as Anthropic models with extended thinking).
    After `soft_steps` model calls the agent is told to wrap up; at `max_steps` it is stopped.
    `compact_at` is the conversation size in tokens at which old tool output is cleared (the six
    most recent results are kept); None never clears.
    `tools` names the opt-in packs ("web", "docs", "delegate"); `extra_tools` are your own tool
    functions (keep each docstring to a line or two: it is re-sent on every call). `search_fn(query, n)`
    replaces the DuckDuckGo search backend. `system_prompt=None` builds the prompt for the enabled
    packs. `reasoning_tail`, `lean_tools` and `system_prompt=""` exist so each technique can be
    switched off to measure what it is worth. `skills` is a list of skill directories inside the
    project (Agent Skills format, e.g. ["/skills/"]), loaded on demand by Deep Agents. `delegated`,
    if given, collects the token usage of helper agents.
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
    settings = dict(model=model, effort=effort, base_url=base_url, api_key=api_key, reasoning_tail=reasoning_tail,
                    lean_tools=lean_tools, compact_at=compact_at, search_fn=search_fn, project_notes=project_notes)

    def helper(brief: str) -> str:   # a delegate: same agent, fresh context, no further delegation
        sub = build_agent(cwd, **settings, tools=tuple(p for p in packs if p != "delegate"),
                          extra_tools=extra_tools, soft_steps=15, max_steps=40)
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
    # virtual_mode roots file-tool paths at `cwd`, so `pkg/module.py` means the same thing to the
    # file tools as it does to the shell.
    backend = CompactShell(root_dir=os.path.abspath(cwd), virtual_mode=True, inherit_env=True, timeout=90)
    middleware = [StepBudget(soft_steps), ModelCallLimitMiddleware(run_limit=max_steps, exit_behavior="end"),
                  RetryMalformed()]
    if compact_at:
        # Long sessions: once the conversation passes `compact_at` tokens, blank out old tool output in
        # one large batch (rarely, because every rewrite of history costs a cache miss).
        middleware.append(ContextEditingMiddleware(edits=[ClearToolUsesEdit(
            trigger=compact_at, clear_at_least=compact_at // 3, keep=6,
            placeholder="[old output cleared to save space; run the command again if you need it]")]))
    if reasoning_tail is not None:
        middleware.insert(0, TrimReasoning(reasoning_tail))
    return create_deep_agent(model=llm, backend=backend, system_prompt=system_prompt, middleware=middleware,
                             skills=list(skills) if skills else None,
                             tools=[*make_tools(cwd, packs, search_fn=search_fn, helper=helper), *extra_tools])


def run(task: str, cwd: str = ".", *, verify: str | None = None, verify_rounds: int = 2,
        transcript: str | None = None, **kwargs) -> dict:
    """Run one task to completion. Returns {"final", "model_calls", "tokens", "verified", "error"}.

    `tokens` is what the provider billed: input, output, reasoning and total, helpers included.
    `transcript` is a path to save the conversation to as JSON.

    `verify` is a shell command that defines "done" (a test, a linter, a script that checks the
    output file). If it exits non-zero after the agent stops, the end of its output is handed back
    and the agent continues, up to `verify_rounds` times. `verified` is None when no check was given.
    """
    cwd = os.path.abspath(cwd)
    previous = os.getcwd()
    os.chdir(cwd)
    summary = {"final": "", "model_calls": 0, "tokens": {}, "verified": None, "error": None}
    delegated: list = []
    messages = []
    try:
        agent = build_agent(cwd, delegated=delegated, **kwargs)
        messages = [HumanMessage(task)]
        for attempt in range(verify_rounds + 1):
            messages = agent.invoke({"messages": messages})["messages"]
            if not verify:
                break
            check = subprocess.run(verify, shell=True, cwd=cwd, capture_output=True, text=True, timeout=900)
            summary["verified"] = check.returncode == 0
            if summary["verified"] or attempt == verify_rounds:
                break
            messages = [*messages, HumanMessage(
                f"[check failed] `{verify}` exited {check.returncode}. End of its output:\n"
                f"{(check.stdout + check.stderr)[-3000:]}\nFix this, then stop.")]
        summary["model_calls"] = sum(1 for m in messages if m.type == "ai")
        last = messages[-1].content
        summary["final"] = last if isinstance(last, str) else json.dumps(last, default=str)
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        os.chdir(previous)
    usage = _usage(messages)
    for extra in delegated:
        for key in usage:
            usage[key] += extra[key]
    summary["tokens"] = usage
    if transcript:
        with open(transcript, "w") as f:
            json.dump(_dump(messages), f, indent=1)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Token-efficient Deep Agents agent")
    ap.add_argument("task", nargs="?", help="task text; read from stdin if omitted")
    ap.add_argument("--cwd", default=".", help="project directory (default: current)")
    ap.add_argument("--model")
    ap.add_argument("--effort")
    ap.add_argument("--json", action="store_true", help="print a JSON summary instead of the final message")
    ap.add_argument("--tools", default=os.environ.get("AGENT_TOOLS", ""),
                    help="comma-separated tool packs: web, docs, delegate (default: none)")
    ap.add_argument("--verify", help="shell command that must exit 0 before the agent may stop")
    ap.add_argument("--skills", help="comma-separated skill directories inside the project, e.g. /skills/")
    ap.add_argument("--transcript", help="save the conversation to this JSON file")
    ap.add_argument("--keep-reasoning", action="store_true", help="ablation: re-send past reasoning like stock")
    ap.add_argument("--drop-reasoning", action="store_true", help="ablation: re-send no past reasoning at all")
    ap.add_argument("--no-compact", action="store_true", help="ablation: never clear old tool output")
    ap.add_argument("--stock-tools", action="store_true", help="ablation: Deep Agents' default tools and descriptions")
    ap.add_argument("--no-system-prompt", action="store_true", help="ablation: empty system prompt like stock")
    args = ap.parse_args()
    task = args.task or sys.stdin.read()
    extra = {"reasoning_tail": None if args.keep_reasoning else 0 if args.drop_reasoning else 600,
             "lean_tools": not args.stock_tools, "tools": args.tools, "verify": args.verify,
             "transcript": args.transcript, "skills": [x for x in (args.skills or "").split(",") if x] or None}
    if args.no_compact:
        extra["compact_at"] = None
    if args.no_system_prompt:
        extra["system_prompt"] = ""
    summary = run(task, args.cwd, model=args.model, effort=args.effort, **extra)
    print(json.dumps(summary) if args.json else (summary["error"] or summary["final"]))
    return 1 if summary["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
