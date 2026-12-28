# Efficient Agent — detailed reference

This is the detailed companion to the [repository overview](../../README.md). Run shell commands from the repository or package directory specified by each section, not from `docs/`.

Token-efficient general-purpose agents, each one standalone file, with the instructions and tools to use
them and to re-tune them for new work. Everything here is self-contained: copy the folder anywhere.

| Agent | File | Built on | What the model is given |
|---|---|---|---|
| Deep Agents agent (v8) | `efficient_deep_agent.py` | LangChain Deep Agents | Four tools: shell, read, edit, write. Opt-in tool packs. |
| ADK agent (v8) | `efficient_adk_agent.py` | Google ADK | The same four tools and the same options. |
| Prime-style ADK agent | `efficient_adk_kernel_agent.py` | Google ADK | One tool: a Python session that stays alive for the whole conversation. Fewer features. |

The first two are the default and do the same job on two frameworks. The third is an alternative that
uses fewer tokens on short coding tasks only; [docs/4-prime-style-adk.md](../docs/4-prime-style-adk.md)
says when to pick it.

| You want to | Go to |
|---|---|
| Run the agent, or build your own agent from it | `efficient_deep_agent.py`, [docs/2-bespoke-agent.md](../docs/2-bespoke-agent.md) |
| Use the recipe inside the Deep Agents CLI (`dcode`) | `dcode/`, [docs/1-deep-agents-code-cli.md](../docs/1-deep-agents-code-cli.md) |
| Tune an agent for a different kind of task, or have an agent tune itself | `skills/agent-tuning/` |
| Use Google's Agent Development Kit instead | `efficient_adk_agent.py`, [docs/3-adk-port.md](../docs/3-adk-port.md) |
| Try the one-tool, Prime-style agent | `efficient_adk_kernel_agent.py`, [docs/4-prime-style-adk.md](../docs/4-prime-style-adk.md) |
| Understand why it is built this way | [docs/RECIPE.md](../docs/RECIPE.md) |

## How it compares

On the same model and the same tasks, these agents solve about as many tasks as Codex CLI, Claude Code,
Copilot CLI, omp and stock Deep Agents, and use between a half and a fifth of the tokens.

![Eight harnesses on one model, 32 coding tasks run three times each. Every harness solved 91 to 93 of the 96 runs, and the 95% intervals all overlap. Tokens per task: 70K to 75K for the three agents of this package, 159K for Codex CLI, 167K for omp, 258K for Copilot CLI, 358K for Claude Code and 404K for stock Deep Agents.](../docs/benchmark.svg)

| Harness | Solved, three task sets together | Coding | Unseen mixed work | Office files | Six assignments in one session | Tokens per coding task |
|---|---|---|---|---|---|---|
| **Deep Agents agent (v8)** | 120 of 126: 95% (90–98) | 92 of 96 | 18 of 20 | 10 of 10 | 29 of 30 | **75K** |
| **ADK agent (v8)** | 120 of 126: 95% (90–98) | 91 of 96 | 19 of 20 | 10 of 10 | 28 of 30 | **75K** |
| **Prime-style ADK agent** | 121 of 126: 96% (91–98) | 91 of 96 | 20 of 20 | 10 of 10 | 17 of 18 | **70K** |
| Codex CLI | 110 of 116: 95% (89–98) | 91 of 96 | 9 of 10 | 10 of 10 | 16 of 18 | 159K |
| omp | 112 of 116: 97% (91–99) | 92 of 96 | 10 of 10 | 10 of 10 | 18 of 18 | 167K |
| Copilot CLI | 113 of 116: 97% (93–99) | 93 of 96 | 10 of 10 | 10 of 10 | 18 of 18 | 258K |
| Claude Code | 112 of 116: 97% (91–99) | 92 of 96 | 10 of 10 | 10 of 10 | 18 of 18 | 358K |
| Deep Agents, stock | 110 of 116: 95% (89–98) | 91 of 96 | 9 of 10 | 10 of 10 | 18 of 18 | 404K |

- **Solved** means the task's hidden or restored tests pass after the agent stops. The three task sets are
  32 coding tasks run three times, 10 mixed tasks that no agent was tuned on, and 5 office-file tasks run
  twice. The range in brackets is a 95% interval.
- **No harness is better or worse at solving.** Every pair of intervals overlaps, and on the six hard
  issues in the coding set every harness solved 13 to 15 of 18. What differs is the cost: other harnesses
  use two to five times the tokens on the coding tasks and about four to eight times on six-assignment
  sessions.
- **Long sessions are the one place these agents trail.** The two four-tool agents missed one and two
  assignments in 30, and the Prime-style agent one in 18, where four of the five other harnesses missed
  none in 18. `--review` closed that gap (30 of 30) at about double the tokens.
- **One model for every harness:** `deepseek/deepseek-v4.1-flash-1017` at max reasoning effort, through
  OpenRouter, with internet lookups blocked. The other tools are built for their vendors' models, so this
  compares harnesses on one small model, not products at their best.

Tokens, cost and earlier versions for each task set are under [Measured](#measured). The method is in
[docs/RECIPE.md](../docs/RECIPE.md).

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
python efficient_deep_agent.py --chat --approve ask          # interactive, confirm every command
python efficient_deep_agent.py --approve all --review < long_job.txt   # unattended, check work before stopping
```

It runs shell commands on your machine with your permissions. The default approval mode (`auto`) stops
for anything that reaches outside the project; that is a guard against accidents, not a sandbox.
`efficient_adk_agent.py` takes the same options.

The Prime-style agent needs the ADK packages and takes only the basic options (`--cwd`, `--json`,
`--approve`, `--transcript`, `--model`, `--effort`):

```bash
pip install google-adk litellm
python efficient_adk_kernel_agent.py "fix the failing test in tests/test_api.py"
```

## What the agent can do

This table is for the two four-tool agents. The Prime-style agent has the first row (through its one
`python` tool), approvals for the shell commands its code runs, `AGENTS.md`, several turns through
`Session`, and the token report; nothing else in the table.

| Capability | How | Default |
|---|---|---|
| Run commands, read, edit and write files | `execute`, `read_file`, `edit_file`, `write_file` | on |
| Search the web, read a page | `--tools web`: `web_search`, `web_fetch` (only the passages matching `find`; full text saved to a file) | off |
| Read PDF, Word, Excel, PowerPoint, HTML | `--tools docs`: `read_document` (one file or a glob; text saved for `grep`) | off |
| Hand bulk reading to a helper with a fresh context | `--tools delegate` | off |
| Show a checklist for multi-part work | `--tools plan` | off |
| Use tools from MCP servers | `--mcp servers.json` (`mcpServers` format, optional per-server `tools` allow-list) | off |
| Look at images | `--image file.png` (model must accept images) | off |
| Ask before risky actions | `--approve auto`: confirm installs, network, `git push`, `sudo`, credentials, writes outside the project. `ask`: confirm every command and change. `all`: never ask | `auto` on the command line, `all` from Python |
| Several turns, resume, undo | `--chat`, `--session file.json`, `Session.send()` / `.undo()` | off |
| Check work against the task before stopping | `--review` (long turns only; about double the tokens there) | off |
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
| **Deep Agents agent, v8 (current file)** | 92/96 | **75K** | **$0.0086** |
| **ADK agent, v8 (current file)** | 91/96 | **75K** | **$0.0081** |
| **Prime-style ADK agent (current file)** | 91/96 | **70K** | **$0.0078** |
| Deep Agents agent, v6 core (before the v8 features) | 90/96 | 68K | $0.0074 |
| ADK agent, v6 core | 93/96 | 61K | $0.0068 |
| Codex CLI | 91/96 | 159K | $0.0159 |
| omp | 92/96 | 167K | $0.0094 |
| Copilot CLI | 93/96 | 258K | $0.0178 |
| Claude Code | 92/96 | 358K | $0.0183 |

**Mixed work the agents were never tuned on, 10 tasks** (documents, SQL, invoices, logs, ledgers, git history, and four larger coding tasks)

| Agent | Solved | Tokens / task | Cost / task |
|---|---|---|---|
| Deep Agents, stock | 9/10 | 418K | $0.0261 |
| **Deep Agents agent, v8** | 18/20 | **96K** | $0.0149 |
| **ADK agent, v8** | 19/20 | **76K** | $0.0131 |
| **Prime-style ADK agent** | 20/20 | 110K | $0.0169 |
| Deep Agents agent, v7 / ADK agent, v6 | 20/20 / 18/20 | 88K / 75K | $0.0144 / $0.0135 |
| `dcode`, stock | 19/20 | 342K | $0.0219 |
| `dcode` + this recipe | 20/20 | 173K | $0.0158 |
| Codex CLI / omp / Copilot CLI / Claude Code | 9–10 of 10 | 234K / 254K / 416K / 434K | $0.020–$0.045 |

**Knowledge work on office files, 5 tasks × 2 runs** (PDF contracts, an Excel budget, a PowerPoint + Word + Excel board pack, Word policies with expense claims, saved HTML pages)

| Agent | Solved | Tokens / task | Cost / task |
|---|---|---|---|
| Deep Agents, stock | 10/10 | 190K | $0.0136 |
| **Deep Agents agent, v8, `--tools docs`** | 10/10 | **74K** | $0.0076 |
| **ADK agent, v8**, no packs | 10/10 | 100K | $0.0095 |
| **Prime-style ADK agent** | 10/10 | 86K | $0.0088 |
| Deep Agents agent, v7: `--tools docs` / no packs | 10/10 / 9/10 | 81K / 87K | $0.0082 / $0.0085 |
| `dcode`, stock | 10/10 | 188K | $0.0130 |
| `dcode` + this recipe | 10/10 | 133K | $0.0094 |
| Codex CLI / omp / Copilot CLI / Claude Code | 10/10 each | 141K / 174K / 250K / 384K | $0.013–$0.027 |

**Long sessions: six unrelated assignments in one conversation** (3 runs each; 5 for the v8 rows)

| Agent | Assignments passed | Tokens / session | Cost / session |
|---|---|---|---|
| Deep Agents, stock | 18/18 | 4.6M | $0.131 |
| **Deep Agents agent, v8** | 29/30 | **0.82M** | **$0.054** |
| **ADK agent, v8** | 28/30 | **0.72M** | **$0.057** |
| **Prime-style ADK agent** | 17/18 | 0.78M | $0.070 |
| Deep Agents agent, v8 with `--review` | 30/30 | 1.47M | $0.093 |
| ADK agent, v8 with `--review` | 30/30 | 1.64M | $0.166 |
| Deep Agents agent, v6 core / ADK agent, v6 core | 17/18 / 18/18 | 0.88M / 0.69M | $0.060 / $0.063 |
| omp | 18/18 | 2.9M | $0.137 |
| Copilot CLI | 18/18 | 3.8M | $0.208 |
| Claude Code | 18/18 | 4.0M | $0.164 |
| Codex CLI | 16/18 | 5.9M | $0.311 |

## Read these before relying on it

- **On long sessions, use `--review` when a missed detail is expensive.** Without it, about one
  multi-assignment session in six ends with one assignment that a hidden test rejects (46 of 54 sessions
  clean, across all versions and both frameworks), each time reported as done. With it, all 20 sessions
  were clean, at about double the tokens, which is still a third of stock Deep Agents. It is off by
  default because on mid-sized single tasks it doubles the cost for no measured gain. The review numbers
  come from a first cut whose approval gate also refused harmless commands, so their token counts are
  somewhat inflated.
- **It does not solve more than the others.** On the six hard sympy issues every harness, this one
  included, solved 13 to 15 of 18. The recipe makes work cheaper, not smarter.
- **The Prime-style agent is an alternative, not an upgrade.** Against the ADK agent it solved the same
  tasks and used 0.72× the tokens per task on the coding study (0.60–0.84), all of it on the 26 short
  tasks. On the hard issues, knowledge work and long sessions there is no reliable difference, and on
  the unseen mixed set it used more (1.12×, 0.86–1.54). It costs the same or more in dollars, it is
  slower (median 44 s against 30 s side by side), its approvals see only the shell commands its code
  runs, and it has no tool packs, MCP, saved sessions, undo, review or verify.
- **The four-tool agents do not batch tool calls** (1.1 per model call; Codex manages 1.7). A stronger
  prompt rule did not change that, and neither did sending `parallel_tool_calls`. The Prime-style agent
  does 1.5 to 1.8 operations per model call on short and mid-sized coding tasks, and 1.0 on hard issues.
- **Approvals are pattern matching, not a sandbox.** `auto` refused 7 commands in 272 benchmark runs and
  none of the tasks needed them. A determined or unusual command can get past it; for code you do not
  trust, use a container.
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
- **Built and tried by hand, not benchmarked:** `delegate`, skills, `AGENTS.md` loading, MCP (stdio servers
  only), the plan tool, image input, chat, session resume, undo and `ask` mode. **Not exercised at all:** the
  Tavily and Brave search backends, MCP over HTTP, the terminal approval prompt, Ctrl-C during a turn.
- **Malformed tool calls are retried.** This model sometimes emits tool arguments that are not valid JSON,
  which made Deep Agents end the run early with an empty answer. The agent now asks again, up to twice.
- **One model.** Every number is from one small model. Re-measure after switching (the tuning skill does this).
- **`dcode` cannot be made as lean as the standalone agent**: its base prompt and tool definitions are fixed
  at about 9K tokens per call, against 1.5K here.

## Contents

```
efficient_deep_agent.py        the agent on LangChain Deep Agents (version 8); standalone, one file
efficient_adk_agent.py         the same agent on Google ADK (version 8); standalone, one file
efficient_adk_kernel_agent.py  the ADK agent in Prime style: one persistent Python tool; standalone, one file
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
  4-prime-style-adk.md
  RECIPE.md                    what was learned, with the measurements behind each technique
  benchmark.svg                the figure in "How it compares"; it follows the reader's light or dark setting
LICENSE                        MIT
```

## License

MIT. See [LICENSE](../LICENSE).
