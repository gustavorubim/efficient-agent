# efficient-agent

A token-efficient general-purpose agent on LangChain Deep Agents, with the instructions and tools to use
it three ways and to re-tune it for new work. Everything here is self-contained: copy the folder anywhere.

| You want to | Go to |
|---|---|
| Run the agent, or build your own agent from it | `efficient_deep_agent.py`, [docs/2-bespoke-agent.md](docs/2-bespoke-agent.md) |
| Use the recipe inside the Deep Agents CLI (`dcode`) | `dcode/`, [docs/1-deep-agents-code-cli.md](docs/1-deep-agents-code-cli.md) |
| Tune the agent for a different kind of task, or have an agent tune itself | `skills/agent-tuning/` |
| Use Google's Agent Development Kit instead | `efficient_adk_agent.py`, [docs/3-adk-port.md](docs/3-adk-port.md) |
| Understand why it is built this way | [docs/RECIPE.md](docs/RECIPE.md) |

## Quick start

```bash
pip install deepagents langchain-openrouter
export OPENROUTER_API_KEY=sk-or-...
python efficient_deep_agent.py "fix the failing test in tests/test_api.py"
```

Optional tool packs, off by default because every tool definition is re-sent on every model call:

```bash
pip install ddgs "markitdown[pdf,docx,xlsx,pptx]"
python efficient_deep_agent.py --tools web,docs "which of the contracts in contracts/ renew before the vendor's next price change?"
python efficient_deep_agent.py --verify "pytest -q" "make the tests pass"
```

It runs shell commands on your machine with your permissions and no sandbox.

## What the agent can do

| Capability | How | Default |
|---|---|---|
| Run commands, read, edit and write files | `execute`, `read_file`, `edit_file`, `write_file` | on |
| Search the web, read a page | `--tools web`: `web_search`, `web_fetch` (only the passages matching `find`; full text saved to a file) | off |
| Read PDF, Word, Excel, PowerPoint, HTML | `--tools docs`: `read_document` (one file or a glob; text saved for `grep`) | off |
| Hand bulk reading to a helper with a fresh context | `--tools delegate` | off |
| Keep going until a check passes | `--verify "<command>"` | off |
| Follow project instructions | `AGENTS.md` in the project root | on |
| Load procedures on demand | `--skills /skills/` (Agent Skills format) | off |
| Your own tools | `build_agent(extra_tools=[...])` | none |
| Report what it spent | `run()` returns `tokens`; `--transcript run.json` saves every step | on |

## Measured

One model throughout: `deepseek/deepseek-v4.1-flash-1017` at max reasoning effort, through OpenRouter,
internet lookups blocked during runs. "Stock" is `create_deep_agent()` with defaults. Token differences of
tens of percent are real; pass-rate differences of a task or two are not.

**Coding, 32 tasks × 3 runs** (26 small tasks, 6 SWE-bench sympy issues)

| Agent | Solved | Tokens / task | Cost / task |
|---|---|---|---|
| Deep Agents, stock | 91/96 | 404K | $0.0192 |
| **This agent (v6 core)** | 90/96 | **68K** | **$0.0074** |
| ADK port | 93/96 | 61K | $0.0068 |
| Codex CLI | 91/96 | 159K | $0.0159 |
| omp | 92/96 | 167K | $0.0094 |
| Copilot CLI | 93/96 | 258K | $0.0178 |
| Claude Code | 92/96 | 358K | $0.0183 |

**Mixed work the agent was never tuned on, 10 tasks** (documents, SQL, invoices, logs, ledgers, git history, and four larger coding tasks)

| Agent | Solved | Tokens / task | Cost / task |
|---|---|---|---|
| Deep Agents, stock | 9/10 | 418K | $0.0261 |
| **This agent (v7, no packs)** | 20/20 | **88K** | $0.0144 |
| ADK port | 18/20 | 75K | $0.0135 |
| `dcode`, stock | 19/20 | 342K | $0.0219 |
| `dcode` + this recipe | 20/20 | 173K | $0.0158 |
| Codex CLI / omp / Copilot CLI / Claude Code | 9–10 of 10 | 234K / 254K / 416K / 434K | $0.020–$0.045 |

**Knowledge work on office files, 5 tasks × 2 runs** (PDF contracts, an Excel budget, a PowerPoint + Word + Excel board pack, Word policies with expense claims, saved HTML pages)

| Agent | Solved | Tokens / task | Cost / task |
|---|---|---|---|
| Deep Agents, stock | 10/10 | 190K | $0.0136 |
| **This agent, `--tools docs`** | 10/10 | **81K** | $0.0082 |
| This agent, no packs | 9/10 | 87K | $0.0085 |
| ADK port | 9/10 | 81K | $0.0079 |
| `dcode`, stock | 10/10 | 188K | $0.0130 |
| `dcode` + this recipe | 10/10 | 133K | $0.0094 |
| Codex CLI / omp / Copilot CLI / Claude Code | 10/10 each | 141K / 174K / 250K / 384K | $0.013–$0.027 |

**Long sessions: six unrelated assignments in one conversation, 3 runs**

| Agent | Assignments passed | Tokens / session | Cost / session |
|---|---|---|---|
| Deep Agents, stock | 18/18 | 4.6M | $0.131 |
| **This agent (v6 core)** | 17/18 | **0.88M** | **$0.060** |
| ADK port | 18/18 | 0.69M | $0.063 |
| omp | 18/18 | 2.9M | $0.137 |
| Copilot CLI | 18/18 | 3.8M | $0.208 |
| Claude Code | 18/18 | 4.0M | $0.164 |
| Codex CLI | 16/18 | 5.9M | $0.311 |

## Read these before relying on it

- **Long sessions cost a little reliability.** Across twelve multi-assignment sessions (three or six
  assignments each, with and without compaction) the agent missed one assignment in three of them, each
  time reporting it as done when a hidden test disagreed. The other
  harnesses spent three to seven times the tokens and missed almost nothing.
- **`--verify` helps only as much as the check explains.** Measured on the same long sessions with a check
  that reported nothing but which assignments pass: 46 of 48 assignments passed with it, 16 of 18 without,
  which is not a reliable difference. The check was needed in four of 16 sessions and rescued one; in two
  the agent could not find the fault from "FAIL" alone and used about double the tokens trying. Use a
  check whose output says what is wrong.
- **The document tool is a convenience, not a saving.** With Python libraries for those formats installed,
  the agent did about as well through the shell (87K tokens against 81K, inside the noise). It matters when
  those libraries are not there.
- **Web tools are tested by hand only.** The benchmark blocks the network. `web_search` uses a keyless
  backend that fails intermittently; plug in your own with `search_fn=` for real use.
- **`delegate`, skills and `AGENTS.md` loading are built and smoke-tested, not measured.**
- **Malformed tool calls are retried.** This model sometimes emits tool arguments that are not valid JSON,
  which made Deep Agents end the run early with an empty answer. The agent now asks again, up to twice.
- **One model.** Every number is from one small model. Re-measure after switching (the tuning skill does this).
- **`dcode` cannot be made as lean as the standalone agent**: its base prompt and tool definitions are fixed
  at about 9K tokens per call, against 1.5K here.

## Contents

```
efficient_deep_agent.py        the agent (version 7); standalone
efficient_adk_agent.py         the same recipe on Google ADK (core tools only)
dcode/
  efficient/extension.py       Deep Agents Code extension: middleware + tools
  efficient/efficient_deep_agent.py   copy the extension imports from
  AGENTS.md                    the working rules, as agent instructions
  config.toml.example
skills/agent-tuning/
  SKILL.md                     the tuning procedure
  scripts/tune.py              variants × tasks × trials, comparison table, transcripts
  scripts/inspect_run.py       per-step view of one run + waste patterns
  references/                  waste patterns and remedies; every parameter and when to move it
  examples/                    two tiny tasks and a variants file
docs/
  1-deep-agents-code-cli.md
  2-bespoke-agent.md
  3-adk-port.md
  RECIPE.md                    what was learned, with the measurements behind each technique
```
