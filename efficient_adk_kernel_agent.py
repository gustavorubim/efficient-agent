"""A token-efficient agent on Google ADK in the Prime style: one persistent Python session.

efficient_adk_agent.py gives the model four tools (shell, read, edit, write). This file gives it one:
`python`, which runs a cell of code in a Python session that stays alive for the whole conversation,
the design of Prime Intellect's Prime Agent. Standalone: this one file is the whole harness.

    pip install google-adk litellm
    export OPENROUTER_API_KEY=sk-or-...
    python efficient_adk_kernel_agent.py "fix the failing test in tests/test_api.py"
    python efficient_adk_kernel_agent.py --cwd path/to/repo --json < task.txt

or from Python:

    from efficient_adk_kernel_agent import run
    result = run("add a --json flag to cli.py", cwd="path/to/repo")

What the style is for. An agent re-sends its whole conversation on every model call, so the bill is
roughly (number of calls) x (conversation size). The four-tool agent averages 1.1 tool calls per model
call, and its last model call only writes the report. Here:

1. One cell can do many things.   Helpers (sh, read, edit, write) are ordinary functions, so a cell can
                                  search, read, edit and test in one model call, with loops.
2. Values stay out of the context. Only what a cell prints comes back, clipped. Anything assigned to a
                                  variable is kept in the session and costs nothing until printed.
3. The check can end the run.     `check(cmd, report)` runs the final check and, if it exits 0, ends the
                                  run with the report; `done(report)` ends it directly. That saves a
                                  model call only when the check is the first verification. In the
                                  benchmark the model usually tested first, so it did in one run in five.
4. One tool definition.           The helpers are described once in the system prompt.

Measured against efficient_adk_agent.py on the same four studies (one model): the same tasks solved;
0.7x the tokens on short coding tasks; no reliable difference on hard issues, knowledge work and long
sessions; more tokens on some longer build tasks; the same or higher cost; slower. It is the third
option, not the default. docs/4-prime-style-adk.md has the numbers and when to pick it.

Kept from the four-tool agent: the economy prompt, the 600-character reasoning tail, the step reminder
(25) and limit (150), clearing of old output past ~30K tokens, the retry for malformed tool calls,
AGENTS.md loading, and approvals for shell commands.

NOT here (see efficient_adk_agent.py): tool packs, MCP, saved sessions with resume and undo, review, verify.

Safety: `--approve auto` checks the shell commands a cell runs through sh() and check(); it cannot judge
arbitrary Python (os.remove, urllib, subprocess used directly). The session runs with your permissions
and is not a sandbox. For untrusted work use a container.

Environment: OPENROUTER_API_KEY, AGENT_MODEL, AGENT_EFFORT, AGENT_BASE_URL, AGENT_APPROVE as in the other
agents, plus AGENT_PYTHON (the interpreter for the session; default: `python3` on PATH, so the session
sees the project's own packages). POSIX only.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import difflib
import json
import logging
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import traceback

DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1017"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

SYSTEM_PROMPT = """\
You are an autonomous agent. Your only tool is `python`: it runs a cell of code in one persistent Python \
session in the project root. Variables, imports and functions stay between calls. Already defined:

    sh(cmd)                        run a shell command (stopped after 90 seconds); returns its output ending in "[exit N]"
    read(path, start=1, end=None)  numbered lines of a text file (up to 16000 characters a call)
    edit(path, old, new)           replace an exact piece of text that occurs once (all=True: every match)
    write(path, text)              create or replace a file
    check(cmd, report)             run the final check; if it exits 0 the session ends with `report`
    done(report)                   end the session with `report`

You see only what a cell prints and the value of its last expression; apart from file text from read(), that \
is clipped beyond 4000 characters. A value kept in a variable costs nothing until printed. Paths are relative to the project root. Finish the task \
yourself; do not ask questions.

Each step re-sends this whole conversation, so the number of steps and the size of what they print are the \
cost. Work economically:

- Act, don't narrate. No plans, progress notes or recaps between cells.
- One cell, many actions. Search and read in the same cell, make all related edits in one cell, and edit and \
test in the same cell. Loop over files or items in code instead of spending a step on each.
- Print little, a few dozen lines at most. Filter or slice before printing (matching lines, `out[-1500:]`, \
counts and a few examples instead of whole collections). Find the place with `sh("grep -rn ...")`, then read \
only that region. Never print a large file or a whole test log, and never re-read what is already shown above.
- The session remembers. Load or parse data once, keep it in variables and reuse them in later cells; do not \
repeat imports, parsing or helper definitions.
- Run the project's code and tests with sh(...), a fresh process each time, and only the narrowest test that \
proves the point: never a whole large test suite. Do not import or run the code you are changing inside this \
session: later edits would not be seen, and a loop that never ends would block it.
- Pass code and text to edit and write as raw triple-quoted strings (r'''...''') so nothing needs escaping.
- Stay inside the project. Solve the task from the files here and your own reasoning; never search the rest \
of the machine, package caches or the internet for an existing answer, hidden tests or grading scripts, unless \
the task itself asks for outside information.
- Make the smallest change that fully solves the task.
- Decide once. When you settle a doubt or pick between two readings of the task, say which in one short line \
and move on. Do not reopen a settled point, rewrite a file you already wrote, or re-check an answer unless \
something new contradicts it.
- Verify once, then stop: end with check(cmd, report), where cmd is one short command whose output shows \
what is wrong when it fails (the relevant test, or a reproduction of the reported behaviour), in the same cell \
as your last edit when you can. Do not run that command with sh() first: a failing check prints the end of its output and the session \
continues. A change that fixes the reported behaviour and passes the nearest existing tests is done: do not look for \
a more elegant alternative, widen the test run, or add tests, docs or summaries that were not asked for. Use \
done(report) when no single command can check the result. Both end the whole session: when a task has \
several parts, test each part with sh() and call check or done only after the last part.
- The report: if the task asked a question, the answer itself, as short as is complete. Otherwise six lines \
at most: what you changed, how you checked it, and anything left undone, unchecked or uncertain."""

CLEARED = "[old output cleared to save space; print it again if you need it]"
INTERRUPTED = "[interrupted before this call finished; no result was recorded]"
FILE_CHARS = 16_000      # the most text one read() returns; printed file text is not clipped further
# Directory names models tend to invent as a project root when they guess an absolute path.
_GUESSED_ROOTS = {"home", "Users", "app", "workspace", "workdir", "root", "mnt", "code", "project", "repo", "testbed"}
REFUSED = ("[not approved] This was refused because it {why}. Do not retry it or look for another way to do "
           "the same thing. Carry on without it, and if the task cannot be finished without it, say so in "
           "your report.")

# --------------------------------------------------------------------------------------------
# Approvals for shell commands (the same classifier as efficient_adk_agent.py).
#   "all"   run everything without asking
#   "auto"  ask before a shell command that reaches outside the project
#   "ask"   ask before every cell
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


# --------------------------------------------------------------------------------------------
# The session: a child process that runs cells and keeps their variables. Standard library only,
# because it runs under the project's interpreter, not the agent's.
# --------------------------------------------------------------------------------------------
def _kernel_main(root: str, mode: str) -> int:
    """`python thisfile.py --kernel ROOT MODE`. One JSON object per line on stdin/stdout:
    in {"code": ...}; out {"ask": [command, why]} (answered with {"ok": bool}) and then
    {"out": text, "done": report or None, "ops": {...}}."""
    ctl_in, ctl_out = os.fdopen(os.dup(0)), os.fdopen(os.dup(1), "w")
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):                              # cells and their child processes never see the protocol
        os.dup2(null, fd)
    sys.stdin = open(os.devnull)
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    root = os.path.realpath(root)
    os.chdir(root)
    sys.path.insert(0, root)
    codes, changed, ops = [], [], {}

    class Done(BaseException):
        pass

    class FileText(str):
        """What read() returns. Printing it is not subject to the clip that other output gets."""

    shown = []                                        # file text printed by the current cell

    def show(*args, **kwargs):                        # the session's `print`
        if kwargs.get("file") is None:
            for i, a in enumerate(args):
                if isinstance(a, FileText):
                    shown.append(str(a))
                    args = (*args[:i], f"\x00{len(shown) - 1}\x00", *args[i + 1:])
        print(*args, **kwargs)

    def say(obj):
        ctl_out.write(json.dumps(obj) + "\n")
        ctl_out.flush()

    def count(name):
        ops[name] = ops.get(name, 0) + 1

    def path_of(path):
        """Project-relative paths are the convention. An absolute path that does not exist and starts with a
        directory models tend to invent (/app, /home/user, ...) is resolved inside the project."""
        p = os.path.expanduser(str(path))
        if not os.path.isabs(p):
            return os.path.join(root, p)
        if (os.path.realpath(p) + os.sep).startswith(root + os.sep):
            return p
        parts = [x for x in p.split("/") if x]
        if not os.path.exists(p) and parts and parts[0] in _GUESSED_ROOTS:
            for i in range(1, len(parts)):
                rest = os.path.join(root, *parts[i:])
                if os.path.exists(rest) or i == len(parts) - 1 or os.path.isdir(os.path.dirname(rest)):
                    return rest
        if mode != "all" and not p.startswith(_OUTSIDE_OK):
            raise ValueError(f"path is outside the project: {path}")
        return p

    def sh(cmd, timeout=90):
        """Run a shell command in the project root. Returns its output, ending in "[exit N]"."""
        count("sh")
        cmd, timeout = str(cmd), max(1, min(float(timeout), 240))
        why = command_risk(cmd, root) if mode == "auto" else None
        if why:
            say({"ask": [cmd, why]})
            if not json.loads(ctl_in.readline() or "{}").get("ok"):
                codes.append(126)
                return REFUSED.format(why=why) + "\n[exit 126]"
        try:
            proc = subprocess.run(cmd, shell=True, cwd=root, capture_output=True, text=True, errors="replace",
                                  timeout=timeout, stdin=subprocess.DEVNULL)
            out, code = (proc.stdout or "") + (proc.stderr or ""), proc.returncode
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout or b""
            out = (out.decode(errors="replace") if isinstance(out, bytes) else out) + f"\n[timed out after {timeout:.0f}s; run something narrower]"
            code = 124
        codes.append(code)
        return (out.rstrip("\n") + "\n" if out.strip() else "") + f"[exit {code}]"

    def read(path, start=1, end=None):
        """Numbered lines start..end (1-based, inclusive) of a text file."""
        count("read")
        with open(path_of(path), errors="replace") as f:
            lines = f.read().splitlines()
        if not lines:
            return "[file is empty]"
        start = max(1, int(start))
        end = len(lines) if end is None else min(len(lines), int(end))
        body, size = [], 0
        for i in range(start, end + 1):
            body.append(f"{i:>5}  {lines[i - 1][:2000]}")
            size += len(body[-1]) + 1
            if size > FILE_CHARS and i < end:
                return FileText("\n".join(body) + f"\n[stopped at line {i} of {len(lines)}; "
                                                    f"read({path!r}, {i + 1}, ...) for more]")
        return FileText("\n".join(body) + (f"\n[{len(lines) - end} more lines]" if end < len(lines) else ""))

    def edit(path, old, new, all=False):
        """Replace exact text in a file. `old` must occur once, unless all=True."""
        count("edit")
        full = path_of(path)
        with open(full) as f:
            text = f.read()
        n = text.count(old) if old else 0
        if n == 0:
            lines = text.splitlines()
            key = next((line for line in str(old).splitlines() if line.strip()), "")
            near = difflib.get_close_matches(key, lines, 1, 0.6) if key else []
            hint = f"; the closest line is {lines.index(near[0]) + 1}: {near[0].strip()[:160]!r}" if near else ""
            raise ValueError(f"edit: text not found in {path}{hint}")
        if n > 1 and not all:
            raise ValueError(f"edit: text occurs {n} times in {path}; include more surrounding lines or pass all=True")
        with open(full, "w") as f:
            f.write(text.replace(old, new) if all else text.replace(old, new, 1))
        changed.append(f"edit {path}")
        return f"edited {path}"

    def write(path, text):
        """Create a file or replace its contents."""
        count("write")
        full = path_of(path)
        os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
        with open(full, "w") as f:
            f.write(str(text))
        changed.append(f"write {path}")
        return f"wrote {path}"

    def done(report=""):
        """End the session with the final report."""
        count("done")
        if codes and codes[-1] != 0:
            codes.clear()
            print("[done() not accepted: the last command in this cell failed. If the work really is finished, "
                  "call done(report) again in a new cell; otherwise fix what failed.]")
            return None
        raise Done(str(report))

    def check(cmd, report, timeout=120):
        """Run the final check. Exit 0 ends the session with `report`; otherwise the end of the output is shown."""
        count("check")
        out = sh(cmd, timeout)
        if codes[-1] == 0:
            raise Done(str(report))
        print(out[-2500:])
        print("[check failed: the session continues]")

    ns = {"__name__": "__main__", "sh": sh, "read": read, "edit": edit, "write": write, "done": done, "check": check,
          "print": show}
    while True:
        try:
            line = ctl_in.readline()
        except KeyboardInterrupt:                     # a late interrupt for a cell that already finished
            continue
        if not line:
            return 0
        code = json.loads(line)["code"]
        del codes[:], changed[:], shown[:]
        ops.clear()
        report = None
        with tempfile.TemporaryFile() as buf:         # capture at file-descriptor level: child processes too
            os.dup2(buf.fileno(), 1)
            os.dup2(buf.fileno(), 2)
            try:
                tree = ast.parse(code, "<cell>")
                last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
                exec(compile(tree, "<cell>", "exec"), ns)
                if last is not None:
                    value = eval(compile(ast.Expression(last.value), "<cell>", "eval"), ns)
                    if value is not None:
                        show(value if isinstance(value, str) else repr(value))
            except Done as finished:
                report = finished.args[0] if finished.args else ""
            except KeyboardInterrupt:
                print("[interrupted: the cell ran too long]")
            except BaseException as exc:
                frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<cell>"]
                where = frames[-1].lineno if frames and not isinstance(exc, SyntaxError) else None
                print(f"{type(exc).__name__}: {exc}" + (f"  (cell line {where})" if where else ""))
                if changed:
                    print("[already applied in this cell, do not repeat: " + ", ".join(changed) + "]")
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(null, 1)
                os.dup2(null, 2)
            size = os.fstat(buf.fileno()).st_size
            buf.seek(0)
            raw = buf.read(200_000)
            if size > 400_000:
                buf.seek(size - 200_000)
                raw += b"\n...\n" + buf.read()
            else:
                raw += buf.read()
        say({"out": raw.decode(errors="replace"), "files": list(shown), "done": report, "ops": dict(ops)})


if __name__ == "__main__" and sys.argv[1:2] == ["--kernel"]:
    sys.exit(_kernel_main(sys.argv[2], sys.argv[3]))

# Everything below runs in the agent's own interpreter.
from google.adk.agents import LlmAgent  # noqa: E402
from google.adk.models import LlmResponse  # noqa: E402
from google.adk.models.lite_llm import LiteLlm, LiteLLMClient  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.adk.tools import ToolContext  # noqa: E402
from google.genai import types  # noqa: E402


class Kernel:
    """The agent's handle on the session process: sends cells, answers approval questions, clips output."""

    def __init__(self, cwd: str, mode: str = "all", approver=None, on_event=None, max_chars: int = 4000,
                 timeout: int = 300):
        if mode not in APPROVAL_MODES:
            raise ValueError(f"approve must be one of {APPROVAL_MODES}")
        self.cwd, self.mode, self.approver, self.on_event = os.path.realpath(cwd), mode, approver, on_event
        self.max_chars, self.timeout = max_chars, timeout
        self.proc = None
        self.lines: queue.Queue = queue.Queue()
        self.report = None                 # set when a cell ended the session with done() or check()
        self.cells = self.refused = 0
        self.ops: dict = {}
        self.trusted = False               # the user answered "always"

    def _start(self) -> None:
        python = (os.environ.get("AGENT_PYTHON") or shutil.which("python3") or shutil.which("python")
                  or sys.executable)
        self.proc = subprocess.Popen([python, os.path.abspath(__file__), "--kernel", self.cwd, self.mode],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, cwd=self.cwd, start_new_session=True)
        self.lines = queue.Queue()

        def pump(out=self.proc.stdout, q=self.lines):
            for line in out:
                q.put(line)
            q.put("")

        threading.Thread(target=pump, daemon=True).start()

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                pass
        self.proc = None

    def _ask(self, detail: str, why: str) -> bool:
        if self.trusted:
            return True
        answer = (self.approver or tty_approver)("python", detail, why)
        if answer == "always":
            self.trusted = True
        if not answer:
            self.refused += 1
            if self.on_event:
                self.on_event("refused", detail[:200])
        return bool(answer)

    def run(self, code: str) -> str:
        """Run one cell and return what the model should see."""
        if self.on_event:
            self.on_event("tool", "python: " + " ".join(code.split())[:160])
        if self.mode == "ask" and not self._ask(code, "runs code"):
            return REFUSED.format(why="was not approved")
        note = ""
        if self.proc is None or self.proc.poll() is not None:
            note = "[new session: earlier variables are gone]\n" if self.cells else ""
            self._start()
        self.cells += 1
        msg, interrupted = None, False
        try:
            self.proc.stdin.write(json.dumps({"code": code}) + "\n")
            self.proc.stdin.flush()
            while True:
                try:
                    line = self.lines.get(timeout=15 if interrupted else self.timeout)
                except queue.Empty:
                    if interrupted:
                        break
                    interrupted = True
                    os.killpg(self.proc.pid, signal.SIGINT)
                    continue
                if not line:
                    break
                msg = json.loads(line)
                if "ask" not in msg:
                    break
                answer = self._ask(msg["ask"][0], msg["ask"][1])
                msg = None
                self.proc.stdin.write(json.dumps({"ok": answer}) + "\n")
                self.proc.stdin.flush()
        except OSError:
            msg = None
        if msg is None:
            self.close()
            return note + "[the session stopped responding and was restarted: variables are gone]"
        for name, n in (msg.get("ops") or {}).items():
            self.ops[name] = self.ops.get(name, 0) + n
        if msg.get("done") is not None:
            self.report = msg["done"]
        files = msg.get("files") or []
        parts = re.split(r"(\x00\d+\x00)", (msg.get("out") or "").rstrip("\n"))    # odd items mark file text
        total = sum(len(p) for p in parts[::2])
        if total > self.max_chars:
            head, cut_end = self.max_chars // 3, total - (self.max_chars - self.max_chars // 3)
            pos, noted = 0, False
            for i in range(0, len(parts), 2):
                a, b = pos, pos + len(parts[i])
                pos = b
                left = parts[i][:max(0, head - a)]
                right = parts[i][max(0, cut_end - a):] if b > cut_end else ""
                if len(left) + len(right) < len(parts[i]) and not noted:
                    noted = True
                    left += f"\n... [{cut_end - head} characters clipped; print less] ...\n"
                parts[i] = left + right
        text = "".join(files[int(p.strip("\x00"))] if i % 2 and int(p.strip("\x00")) < len(files) else p
                       for i, p in enumerate(parts))
        return note + (text or ("[finished]" if self.report is not None else "[no output]"))


# --------------------------------------------------------------------------------------------
# The request editor and the wire fixes (the same as efficient_adk_agent.py).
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
        self.kernel: Kernel | None = None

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
                compact_at: int | None = 30_000, project_notes: bool = True, approve: str = "all",
                approver=None, on_event=None) -> LlmAgent:
    """Return an ADK LlmAgent rooted at `cwd`, with one tool: `python`. Its request editor is at
    `agent.before_model_callback`, and the session handle at `agent.before_model_callback.kernel`.

    `reasoning_tail`, `soft_steps`, `max_steps`, `compact_at` and `approve` mean what they mean in
    efficient_adk_agent.py. In "auto" mode only shell commands run through sh() and check() are judged.
    """
    cwd = os.path.abspath(cwd)
    if system_prompt is None:
        system_prompt = SYSTEM_PROMPT
    if system_prompt and project_notes:
        system_prompt += _project_notes(cwd)
    kernel = Kernel(cwd, approve, approver, on_event)

    def python(code: str, tool_context: ToolContext) -> str:
        """Run Python code in the persistent session. Returns what it prints and the value of its last expression."""
        out = kernel.run(code)
        if kernel.report is not None:                 # done() or a passing check(): no model call to wrap up
            tool_context.actions.skip_summarization = True
        return out

    llm = LiteLlm(
        model="openai/" + (model or os.environ.get("AGENT_MODEL", DEFAULT_MODEL)),
        api_base=base_url or os.environ.get("AGENT_BASE_URL", DEFAULT_BASE_URL),
        api_key=api_key or os.environ.get("OPENROUTER_API_KEY"),
        extra_body={"reasoning": {"effort": effort or os.environ.get("AGENT_EFFORT", "max")}},
        num_retries=3,
        llm_client=LeanWire(),
    )
    economy = Economy(system_prompt, reasoning_tail, soft_steps, max_steps, compact_at)
    economy.kernel = kernel
    return LlmAgent(name="agent", model=llm, instruction=system_prompt, tools=[python],
                    before_model_callback=economy, include_contents="default")


class Session:
    """A conversation with the agent. `send()` runs one turn; the Python session lives until `close()`."""

    def __init__(self, cwd: str = ".", **agent_kwargs):
        self.cwd = os.path.abspath(cwd)
        self.agent = build_agent(self.cwd, **agent_kwargs)
        self.economy: Economy = self.agent.before_model_callback
        self.kernel: Kernel = self.economy.kernel
        self.interrupted = False
        self._loop = asyncio.new_event_loop()
        self._service = InMemorySessionService()
        self._session = self._loop.run_until_complete(self._service.create_session(app_name="agent", user_id="user"))
        self._runner = Runner(agent=self.agent, app_name="agent", session_service=self._service)

    async def _run(self, content: types.Content) -> str:
        final = ""
        async for event in self._runner.run_async(user_id="user", session_id=self._session.id, new_message=content):
            if event.is_final_response() and event.content and event.content.parts:
                final = "".join(p.text or "" for p in event.content.parts if p.text and not p.thought)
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
        return self._loop.run_until_complete(self._service.get_session(
            app_name="agent", user_id="user", session_id=self._session.id)).events

    def send(self, text: str) -> dict:
        """One turn. Returns {"final", "model_calls", "tokens", "refused", "error", "cells", "ops",
        "finished_by"}; `finished_by` is "done" when a cell ended the turn and "message" when the model did."""
        summary = {"final": "", "model_calls": 0, "tokens": {}, "verified": None, "reviewed": False,
                   "refused": 0, "error": None, "cells": 0, "ops": {}, "finished_by": "message"}
        self.interrupted, self.kernel.report, refused_before = False, None, self.kernel.refused
        try:
            final = self._invoke(types.Content(role="user", parts=[types.Part(text=text)]))
            if self.kernel.report is not None:
                final, summary["finished_by"] = self.kernel.report, "done"
            summary["final"] = final
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
        if self.interrupted:
            summary["error"] = summary["error"] or "interrupted"
        summary["tokens"] = self.tokens()
        summary["model_calls"] = summary["tokens"]["model_calls"]
        summary["refused"] = self.kernel.refused - refused_before
        summary["cells"], summary["ops"] = self.kernel.cells, dict(self.kernel.ops)
        return summary

    def tokens(self) -> dict:
        """What the provider reported for this session so far."""
        total = {"input": 0, "output": 0, "reasoning": 0, "total": 0, "model_calls": 0}
        for event in self.events():
            meta = event.usage_metadata
            if meta is None:
                continue
            total["model_calls"] += 1
            total["input"] += meta.prompt_token_count or 0
            total["output"] += meta.candidates_token_count or 0
            total["reasoning"] += meta.thoughts_token_count or 0
            total["total"] += meta.total_token_count or 0
        return total

    def transcript(self) -> list:
        """The conversation as plain dicts, for reading a run afterwards."""
        rows = []
        for event in self.events():
            parts = (event.content.parts if event.content else None) or []
            row = {"role": event.content.role if event.content else event.author,
                   "content": "".join(p.text or "" for p in parts if p.text and not p.thought),
                   "reasoning_chars": sum(len(p.text or "") for p in parts if p.thought),
                   "cells": [(p.function_call.args or {}).get("code", "") for p in parts if p.function_call],
                   "results": [_response_text(p.function_response.response) for p in parts if p.function_response]}
            if event.usage_metadata:
                meta = event.usage_metadata
                row["usage"] = {"input": meta.prompt_token_count, "output": meta.candidates_token_count,
                                "reasoning": meta.thoughts_token_count, "total": meta.total_token_count}
            rows.append(row)
        return rows

    def close(self) -> None:
        self.kernel.close()
        try:
            self._loop.run_until_complete(self._runner.close())
            pending = [t for t in asyncio.all_tasks(self._loop) if not t.done()]
            for task in pending:
                task.cancel()
            self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        except Exception:
            pass
        self._loop.close()


def run(task: str, cwd: str = ".", *, transcript: str | None = None, **kwargs) -> dict:
    """Run one task to completion and return the summary of Session.send. `transcript` is a path to save
    the conversation to as readable JSON. Other keyword arguments are those of build_agent."""
    try:
        session = Session(cwd, **kwargs)
    except Exception as exc:
        return {"final": "", "model_calls": 0, "tokens": {}, "verified": None, "reviewed": False, "refused": 0,
                "error": f"{type(exc).__name__}: {exc}", "cells": 0, "ops": {}, "finished_by": "error"}
    try:
        summary = session.send(task)
        if transcript:
            with open(transcript, "w") as f:
                json.dump(session.transcript(), f, indent=1, default=str)
    finally:
        session.close()
    return summary


def _print_event(kind: str, text: str) -> None:
    print(f"{'  ✗ refused' if kind == 'refused' else '  ·'} {text}", file=sys.stderr, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Token-efficient agent on Google ADK, one persistent Python tool")
    ap.add_argument("task", nargs="?", help="task text; read from stdin if omitted")
    ap.add_argument("--cwd", default=".", help="project directory (default: current)")
    ap.add_argument("--model")
    ap.add_argument("--effort")
    ap.add_argument("--json", action="store_true", help="print a JSON summary instead of the final message")
    ap.add_argument("--approve", choices=APPROVAL_MODES, default=os.environ.get("AGENT_APPROVE", "auto"),
                    help="ask: confirm every cell; auto (default): confirm shell commands that reach outside "
                         "the project; all: never ask")
    ap.add_argument("--transcript", help="save the conversation to this JSON file")
    ap.add_argument("--quiet", action="store_true", help="do not print activity to stderr")
    ap.add_argument("--keep-reasoning", action="store_true", help="ablation: re-send past reasoning in full")
    ap.add_argument("--drop-reasoning", action="store_true", help="ablation: re-send no past reasoning at all")
    ap.add_argument("--no-compact", action="store_true", help="ablation: never clear old output")
    args = ap.parse_args()
    logging.disable(logging.WARNING)   # keep library chatter off the output
    show = not args.quiet and not args.json and sys.stderr.isatty()
    extra = {"reasoning_tail": None if args.keep_reasoning else 0 if args.drop_reasoning else 600,
             "approve": args.approve, "on_event": _print_event if show else None,
             "model": args.model, "effort": args.effort}
    if args.no_compact:
        extra["compact_at"] = None
    task = args.task or sys.stdin.read()
    summary = run(task, args.cwd, transcript=args.transcript, **extra)
    print(json.dumps(summary) if args.json else (summary["error"] or summary["final"]))
    return 1 if summary["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
