# 2. Building your own agent on Deep Agents

Two ways to use `efficient_deep_agent.py`: as it is, or as the starting point for an agent of your own.

## Use it as it is

```bash
pip install deepagents langchain-openrouter
pip install ddgs "markitdown[pdf,docx,xlsx,pptx]"        # only for the web / docs tool packs
export OPENROUTER_API_KEY=sk-or-...
```

```bash
python efficient_deep_agent.py "fix the failing test in tests/test_api.py"
python efficient_deep_agent.py --cwd path/to/project --tools web,docs "compare our Q3 report with the vendor's public pricing"
python efficient_deep_agent.py --verify "pytest -q tests/test_api.py" "make the API tests pass"
python efficient_deep_agent.py --json --transcript run.json < task.txt
```

```python
from efficient_deep_agent import run

out = run("Which contracts in contracts/ renew automatically? Write renewals.csv.",
          cwd="path/to/project", tools="docs", verify="python check_renewals.py")
print(out["final"], out["tokens"]["total"], out["verified"])
```

`run()` returns `final` (last message), `model_calls`, `tokens` (input, output, reasoning, total, as billed),
`verified` (None when no check was given), `reviewed`, `refused` (tool calls the approval mode turned
down) and `error`.

It runs shell commands on your machine with your permissions. The approval modes below guard against
accidents; they are not a sandbox. Use a container or a throwaway checkout for anything you do not trust.

## What is in the file

| Piece | What it does | Keep it when you build your own? |
|---|---|---|
| `SYSTEM_PROMPT`, `PACK_PROMPTS`, `system_prompt_for()` | About 300 words of working rules; one extra rule per enabled tool pack | Yes. Worth 4× tokens when removed. Rewrite the wording for your domain, keep the rules. |
| `TOOL_DESCRIPTIONS`, `DROP_TOOLS`, `_PROFILE` | Cuts Deep Agents' default tools to four with one-line descriptions, no sub-agent | Yes |
| `TrimReasoning` | Re-sends only the last 600 characters of each past reasoning block | Yes, except with providers that validate earlier thinking blocks (`reasoning_tail=None`) |
| `StepBudget` | After 25 model calls, appends a "finish what is unfinished, do not polish" note to the request | Yes |
| `CompactShell` | Local shell and files; clips output to 6,000 characters; accepts the path forms models guess | Yes, or swap for a sandbox backend |
| `RetryMalformed` | Asks again when a tool call's arguments are not valid JSON, instead of letting the run end | Yes |
| `ToolGate`, `command_risk()` | Approvals, progress events and the undo journal, in one `wrap_tool_call` | Yes if a person or anything valuable is near the machine |
| `make_tools()`, `load_mcp_tools()` | `web_search`, `web_fetch`, `read_document`, `plan`, `delegate`; tools from MCP servers | Only what your tasks need |
| `build_agent()` | Wires it together with `create_deep_agent` | Yes |
| `Session` | Several turns, save and resume, undo, the review step and the `verify` loop | Yes |
| `run()` | One task through a `Session`, plus a readable transcript | Yes |

## Recipes

### Add your own tool

A plain function with type hints and a docstring. The docstring is re-sent on every call, so one or two
lines. Return little; give the model a way to ask for less (`find`, `limit`), and save anything large to a
file under the project so the shell can search it.

```python
from efficient_deep_agent import build_agent

def crm_lookup(customer: str, fields: str = "name,plan,renewal_date") -> str:
    """Look up a customer in the CRM by name or id. `fields` is a comma-separated list of columns to return."""
    row = my_crm.find(customer)
    return "\n".join(f"{f}: {row[f]}" for f in fields.split(",")) if row else "no such customer"

agent = build_agent("path/to/project", tools="docs", extra_tools=[crm_lookup])
result = agent.invoke({"messages": [{"role": "user", "content": "Which of the customers in churn.xlsx renew this quarter?"}]})
```

If the tool needs a rule ("use crm_lookup before answering anything about a customer"), add one bullet to
the prompt:

```python
from efficient_deep_agent import system_prompt_for
prompt = system_prompt_for(("docs",)) + "\n- CRM. Look customers up with crm_lookup; never guess plan or renewal data."
agent = build_agent(".", tools="docs", extra_tools=[crm_lookup], system_prompt=prompt)
```

### Use a different search backend

`web_search` uses the keyless `ddgs` package, which is fine for light use and unreliable under load.
Pass your own function returning `[{"title", "url", "snippet"}]`:

```python
def my_search(query: str, max_results: int) -> list[dict]:
    hits = tavily.search(query, max_results=max_results)["results"]
    return [{"title": h["title"], "url": h["url"], "snippet": h["content"]} for h in hits]

agent = build_agent(".", tools="web", search_fn=my_search)
```

### Approvals

```bash
python efficient_deep_agent.py --approve auto "..."   # default on the command line
python efficient_deep_agent.py --approve ask  "..."   # confirm every command and file change
python efficient_deep_agent.py --approve all  "..."   # never ask (containers, benchmarks)
```

| Mode | Runs without asking | Asks first |
|---|---|---|
| `auto` | Reading, editing and running things inside the project; work under `/tmp` | Package installs, network commands (`curl`, `ssh`, ...), `git push` / `reset --hard` / `clean`, `sudo`, `gh` / `docker` / cloud CLIs, killing processes, credentials files, anything that writes outside the project |
| `ask` | Reading files and documents | Every shell command, file change, web or MCP call |
| `all` | Everything | Nothing |

The question appears on the terminal (yes / no / always for this tool). When there is no terminal, a
call that needs approval is refused, the agent is told to carry on without it, and `refused` counts it.
From Python the default is `all`; pass `approve=` and, to answer yourself, an `approver`:

```python
def approver(tool, detail, why):          # return True, False or "always"
    return tool != "execute" or "deploy" not in detail

run("...", approve="auto", approver=approver)
```

The classifier reads the command line only (script bodies in here-documents are ignored) and follows
`cd`. It is a list of patterns: it will miss an unusual command and occasionally stop a harmless one.

### Interactive use, resuming, undo

```bash
python efficient_deep_agent.py --chat                      # /undo  /tokens  /save FILE  /exit ; Ctrl-C stops a turn
python efficient_deep_agent.py --session work.json "look at why test_api fails"
python efficient_deep_agent.py --session work.json "fix it"          # continues the same conversation
```

```python
from efficient_deep_agent import Session
s = Session("path/to/project", approve="auto", on_event=lambda kind, text: print(kind, text))
s.send("why does test_api fail?")
s.send("fix it")
s.undo()        # puts back the files the last turn changed with write_file / edit_file
```

`undo()` does not reverse what shell commands did. The step reminder counts model calls per turn.

### MCP servers, images, a checklist

```bash
pip install langchain-mcp-adapters
python efficient_deep_agent.py --mcp servers.json "what is the status of order A17?"
python efficient_deep_agent.py --image screenshot.png "what error does this dialog show?"
python efficient_deep_agent.py --tools plan "..."
```

`servers.json` uses the `mcpServers` format of the coding CLIs, with one addition: `"tools": [...]` per
server limits which of its tools are exposed. Use it, because every tool definition is re-sent on every
call. Each call opens its own connection, so servers that keep state between calls will not work.
Images need a model that accepts them (the study model does).

### Check the work before stopping

```bash
python efficient_deep_agent.py --review < six_assignments.txt
```

On a turn of 12 or more model calls the agent is sent back once to compare its result with the task
text. In the long-session benchmark all 20 reviewed sessions passed every assignment, against 46 of 54
without it, for about double the tokens. It is off by default; on mid-sized single tasks it doubled
the cost with no measured gain. `Session(review_after=N)` sets the threshold.

### Make "done" mechanical

When there is a command that defines success, pass it. If it fails after the agent stops, the end of its
output goes back to the agent, up to `verify_rounds` times. Use a check whose output says what is
wrong: in the one benchmark of this feature the check reported only pass or fail, and the agent fixed one
failure in three with it (see RECIPE.md). `run()` returns `verified` so the caller can tell.

```python
run("Implement the parser described in SPEC.md", cwd=".", verify="pytest -q tests/", verify_rounds=2)
```

### Standing instructions for a project

Put them in `AGENTS.md` at the project root. The first 4,000 characters are appended to the system prompt.
Keep it short for the same reason as everything else.

### Another model or provider

```python
agent = build_agent(".", model="anthropic/claude-haiku-5-5", effort="low", reasoning_tail=None)
```

Any OpenAI-compatible endpoint works through `base_url=` (or `AGENT_BASE_URL`). To use a native LangChain
model class instead of OpenRouter, replace the `ChatOpenRouter(...)` construction in `build_agent` and
register the profile under that provider's name: `register_harness_profile("<provider>", _PROFILE)`.
The numbers in this package are for one small model; re-measure (the tuning skill) after a switch.

### Long sessions and several assignments

Defaults already cover this: the reminder at 25 calls does not tell the agent to stop unfinished work, the
hard stop is at 150 calls, and tool output older than the latest six results is cleared once the
conversation passes 30K tokens. For work that needs a lot of reading with a short conclusion, enable
`tools="delegate"`: a helper with a fresh context does the reading and only its answer comes back.

### Run many tasks (a "factory")

Each task gets its own working directory and its own `run()` call; nothing is shared between runs.

```python
from concurrent.futures import ThreadPoolExecutor
import shutil, subprocess, sys, json

def one(job):
    shutil.copytree("template_project", job["dir"])
    out = subprocess.run([sys.executable, "efficient_deep_agent.py", "--cwd", job["dir"], "--json",
                          "--verify", job["check"], job["task"]], capture_output=True, text=True, timeout=1800)
    return job["id"], json.loads(out.stdout.strip().splitlines()[-1])

with ThreadPoolExecutor(8) as pool:
    for job_id, result in pool.map(one, jobs):
        print(job_id, result["verified"], result["tokens"]["total"])
```

A subprocess per task gives you a timeout and keeps one crash from taking the rest down. Record
`tokens` and `verified` per task; a task that fails its check after two rounds needs a person or a better
check, not more rounds.

## Starting from scratch instead

If you would rather write your own file than edit this one, the order that matters:

1. `create_deep_agent(model=..., backend=LocalShellBackend(root_dir=cwd, virtual_mode=True), system_prompt=...)`.
2. Register a `HarnessProfile` that excludes the tools you do not want and shortens the descriptions of the
   ones you keep; disable the general-purpose sub-agent.
3. Add the economy rules as the system prompt.
4. Add middleware in this order: reasoning trim, step reminder, call limit, compaction.
5. Measure against stock on your own tasks before adding anything else (the tuning skill).

The same recipe on Google's Agent Development Kit is in `efficient_adk_agent.py`; `docs/3-adk-port.md`
lists what had to be done differently there. A one-tool variant of that agent, in the style of Prime
Agent, is in `efficient_adk_kernel_agent.py` (`docs/4-prime-style-adk.md`).
