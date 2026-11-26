# 1. Using the recipe with the Deep Agents CLI (`dcode`)

LangChain's CLI is now called Deep Agents Code; the command is `dcode` (package `deepagents-code`).
This guide was written against `deepagents-code 0.1.88`. The extension API it relies on is marked
experimental by LangChain and can change.

## What carries over and what does not

`dcode` builds its own agent. You can add to it; you cannot rebuild it.

| Technique | In `dcode` | How |
|---|---|---|
| Economy rules in the system prompt | Yes, appended | `AGENTS.md` for a named agent. The built-in base prompt (about 38K characters) stays; it cannot be replaced. |
| Trim past reasoning | Yes | Extension middleware `TrimReasoning` |
| Step reminder | Yes | Extension middleware `StepBudget` |
| Clip long tool output | Yes | Extension middleware `ClipToolOutput` |
| Web search, page fetch, document reading | Yes | Extension tools `web_search`, `web_fetch`, `read_document` |
| Four tools with one-line descriptions | **No** | `dcode` sends its own 13 tool definitions (about 15K characters) on every call. Only the JavaScript interpreter can be switched off. |
| No sub-agent tool | **No** | The `task` tool cannot be disabled. `AGENTS.md` tells the agent not to use it. |
| Compaction at 30K tokens | No | `dcode` has its own summarisation (triggers around 170K tokens) and `/compact`. |

The consequence: every `dcode` call carries about 9K tokens of fixed prompt before any work, against
about 1.5K for the standalone agent. Measured on two task sets, the extension cut `dcode`'s tokens to 0.55× and
0.66× of stock `dcode` at the same pass rate (342K → 173K and 188K → 133K per task); the standalone agent
used 88K and 81K on the same tasks. The tables are in the package README. If tokens are the goal and
you do not need the terminal UI, use the standalone agent (guide 2).

## Install

```bash
curl -LsSf https://langch.in/dcode | bash        # or: uv tool install deepagents-code
dcode --install openrouter
```

The extension needs its Python dependencies inside `dcode`'s own environment. With a `uv tool` install:

```bash
uv tool install deepagents-code --with langchain-openrouter --with ddgs --with "markitdown[pdf,docx,xlsx,pptx]"
```

(`ddgs` is only needed for `web_search`, `markitdown` only for `read_document`.)

## Set up the agent

```bash
# 1. the extension: a folder holding extension.py and efficient_deep_agent.py
mkdir -p ~/.deepagents/extensions
cp -r dcode/efficient ~/.deepagents/extensions/efficient

# 2. the rules, as the instructions of a named agent called "efficient"
mkdir -p ~/.deepagents/efficient
cp dcode/AGENTS.md ~/.deepagents/efficient/AGENTS.md

# 3. optional: the tuning skill, available to that agent as /skill:agent-tuning
mkdir -p ~/.deepagents/efficient/skills
cp -r skills/agent-tuning ~/.deepagents/efficient/skills/agent-tuning
```

Merge `dcode/config.toml.example` into `~/.deepagents/config.toml`:

```toml
[models]
default = "openrouter:deepseek/deepseek-v4.1-flash-1017"

[models.providers.openrouter.params]
reasoning = { effort = "max" }
timeout = 900000            # milliseconds; the default cut off model calls that took over 10 seconds

[interpreter]
enable_interpreter = false  # see "Two things that bit us" below

[agents]
default = "efficient"

[extensions]
enabled = true

[warnings]
suppress = ["tavily"]       # the extension brings its own web_search
```

Put the key in the environment or in `~/.deepagents/.env`:

```bash
export OPENROUTER_API_KEY=sk-or-...
```

## Run

Extensions only load when the experimental flag is set:

```bash
export DEEPAGENTS_CODE_EXPERIMENTAL=1

dcode -a efficient                                           # interactive
dcode -a efficient -n "fix the failing test in tests/" -S "pytest,git,python"   # one task, then exit
dcode -a efficient -n "summarise contracts/*.pdf into terms.csv" -S all -q      # -S all: any shell command, no confirmation
```

`-n` runs without approvals and has the shell disabled unless you pass `-S`. `-S all` lets the agent run
anything with your permissions; prefer a list, or a sandbox (`--sandbox`).

Extension settings (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `EFFICIENT_TOOLS` | `web,docs` | Tool packs to register. `""` registers none; `docs` only the document reader. |
| `EFFICIENT_REASONING_TAIL` | `600` | Characters of each past reasoning block to keep. `off` re-sends all (needed for Anthropic models with extended thinking). |
| `EFFICIENT_SOFT_STEPS` | `25` | Model calls before the "finish, do not polish" reminder. |
| `EFFICIENT_MAX_OUTPUT` | `6000` | Characters of any tool result kept (head and tail). |

To check the extension loaded, ask the agent which tools it has: `read_document`, `web_search` and
`web_fetch` should be listed.

## Per-project setup instead of global

Put the same files in the repository: `.deepagents/extensions/efficient/`, `.deepagents/AGENTS.md`,
`.deepagents/skills/agent-tuning/`. Project extensions run only after you trust them: interactively
`dcode` asks; headless runs need `--trust-project-extensions`.

## Two things that bit us

Both are specific to this model and provider (DeepSeek v4.1 flash through OpenRouter on Google Vertex),
and both are fixed by the config above.

- **Calls dropped after 10 seconds.** With the default client timeout, any model call that took longer
  than about 10 seconds was cut off and retried, forever on long calls. `timeout = 900000` fixes it.
- **The `js_eval` tool stalls the model.** With `dcode`'s JavaScript interpreter tool in the request, the
  provider took 1 to 4 minutes to start answering; without it, 2 to 3 seconds. `enable_interpreter = false`
  removes the tool.

## Other `dcode` features worth knowing

- **MCP servers** add tools without code: `~/.deepagents/.mcp.json` or `<project>/.mcp.json` (same format
  as Claude Code). Use `allowedTools` to expose only the tools you need; every definition is re-sent on
  every call.
- **Skills** live in `~/.deepagents/<agent>/skills/`, `.deepagents/skills/` or `.agents/skills/`; only each
  skill's name and description are in the prompt until it is used.
- **Hooks** (`~/.deepagents/hooks.json`) can run a command on `Stop`, which is one way to enforce a
  verification step, like `--verify` in the standalone agent.
- **`--max-turns N`** is a hard stop for headless runs.

Source for the `dcode` facts here: docs.langchain.com/oss/deepagents/code (configuration, cli-reference,
config-file, extensions, providers, subagents, hooks), read on 2026-11-26.
