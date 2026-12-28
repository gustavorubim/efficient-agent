# efficient-agent

Token-efficient general-purpose agents, each one standalone file, with the instructions and tools to use
them and to re-tune them for new work. Everything here is self-contained: copy the folder anywhere.

| Agent | File | Built on | What the model is given |
|---|---|---|---|
| Deep Agents agent (v8) | `efficient_deep_agent.py` | LangChain Deep Agents | Four tools: shell, read, edit, write. Opt-in tool packs. |
| ADK agent (v8) | `efficient_adk_agent.py` | Google ADK | The same four tools and the same options. |
| Prime-style ADK agent | `efficient_adk_kernel_agent.py` | Google ADK | One tool: a Python session that stays alive for the whole conversation. Fewer features. |

The first two are the default and do the same job on two frameworks. The third is an alternative that
uses fewer tokens on short coding tasks only; [docs/4-prime-style-adk.md](docs/4-prime-style-adk.md)
says when to pick it.

| You want to | Go to |
|---|---|
| Run the agent, or build your own agent from it | `efficient_deep_agent.py`, [docs/2-bespoke-agent.md](docs/2-bespoke-agent.md) |
| Use the recipe inside the Deep Agents CLI (`dcode`) | `dcode/`, [docs/1-deep-agents-code-cli.md](docs/1-deep-agents-code-cli.md) |
| Tune an agent for a different kind of task, or have an agent tune itself | `skills/agent-tuning/` |
| Use Google's Agent Development Kit instead | `efficient_adk_agent.py`, [docs/3-adk-port.md](docs/3-adk-port.md) |
| Try the one-tool, Prime-style agent | `efficient_adk_kernel_agent.py`, [docs/4-prime-style-adk.md](docs/4-prime-style-adk.md) |
| Understand why it is built this way | [docs/RECIPE.md](docs/RECIPE.md) |


## How it compares

On the same model and the same tasks, these agents solve about as many tasks as Codex CLI, Claude Code,
Copilot CLI, omp and stock Deep Agents, and use between a half and a fifth of the tokens.

![Eight harnesses on one model, 32 coding tasks run three times each. Every harness solved 91 to 93 of the 96 runs, and the 95% intervals all overlap. Tokens per task: 70K to 75K for the three agents of this package, 159K for Codex CLI, 167K for omp, 258K for Copilot CLI, 358K for Claude Code and 404K for stock Deep Agents.](docs/benchmark.svg)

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

Tokens, cost and earlier versions for each task set are in the [detailed measurements](docs/reference.md#measured). The method is in
[docs/RECIPE.md](docs/RECIPE.md).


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
python efficient_deep_agent.py --approve ask --review < long_job.txt   # confirm commands and review work before stopping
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


## Documentation

- [Detailed capabilities, measurement tables and limitations](docs/reference.md)
- [Research recipe and benchmarks](docs/RECIPE.md)
- [Contributing and syntax checks](CONTRIBUTING.md)
- [Security and responsible use](SECURITY.md)

MIT, see [LICENSE](LICENSE).
