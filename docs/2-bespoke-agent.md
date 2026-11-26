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
`verified` (None when no check was given) and `error`.

It runs shell commands on your machine with your permissions and no sandbox. Use a container or a
throwaway checkout for anything you do not trust.

## What is in the file

| Piece | What it does | Keep it when you build your own? |
|---|---|---|
| `SYSTEM_PROMPT`, `PACK_PROMPTS`, `system_prompt_for()` | About 300 words of working rules; one extra rule per enabled tool pack | Yes. Worth 4× tokens when removed. Rewrite the wording for your domain, keep the rules. |
| `TOOL_DESCRIPTIONS`, `DROP_TOOLS`, `_PROFILE` | Cuts Deep Agents' default tools to four with one-line descriptions, no sub-agent | Yes |
| `TrimReasoning` | Re-sends only the last 600 characters of each past reasoning block | Yes, except with providers that validate earlier thinking blocks (`reasoning_tail=None`) |
| `StepBudget` | After 25 model calls, appends a "finish what is unfinished, do not polish" note to the request | Yes |
| `CompactShell` | Local shell and files; clips output to 6,000 characters; accepts the path forms models guess | Yes, or swap for a sandbox backend |
| `make_tools()` | `web_search`, `web_fetch`, `read_document`, `delegate` | Only the packs your tasks need |
| `build_agent()` | Wires it together with `create_deep_agent` | Yes |
| `run()` | One task, optional `verify` command, token accounting, transcript | Yes |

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
The numbers in this package are for one small model; re-measure (guide 3, the tuning skill) after a switch.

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
lists what had to be done differently there.
