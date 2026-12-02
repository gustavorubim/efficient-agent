# 4. The ADK agent in Prime style: one persistent Python session

`efficient_adk_kernel_agent.py` is the third agent in this package. It is the ADK agent of guide 3 with
its four tools replaced by one, `python`, which runs a cell of code in a Python session that stays alive
for the whole conversation. That is the design of Prime Intellect's Prime Agent, and "Prime style" here
means that design and nothing more (see "What is not copied" below).

It solves the same tasks as the other two agents. It uses fewer tokens on short coding tasks and not
elsewhere, it is slower, and it has fewer features. The four-tool agents remain the default.

```bash
pip install google-adk litellm
export OPENROUTER_API_KEY=sk-or-...
python efficient_adk_kernel_agent.py "fix the failing test in tests/test_api.py"
python efficient_adk_kernel_agent.py --cwd path/to/repo --json < task.txt
python efficient_adk_kernel_agent.py --approve all --transcript run.json "add a --json flag to cli.py"
```

```python
from efficient_adk_kernel_agent import run, Session

out = run("add a --json flag to cli.py", cwd="path/to/repo")
print(out["final"], out["tokens"]["total"], out["finished_by"])

s = Session("path/to/repo")     # several turns; variables in the Python session survive between them
s.send("why does test_api fail?")
s.send("fix it")
s.close()
```

It runs code on your machine with your permissions. Read the approvals note below before pointing it
at anything you care about.

## When to pick it

| Your work | Pick |
|---|---|
| Many short coding tasks (a bug, a function, a small feature) and tokens matter most | This agent: 0.69× the tokens of the ADK agent on such tasks |
| Hard issues in a large repository, knowledge work on documents, long sessions with several assignments | Either: no reliable difference in tokens, and the four-tool agents are faster |
| Larger build-style tasks (write a pipeline, migrate many files) | A four-tool agent: this one used two to three times the tokens on two such tasks |
| You need approvals that see everything, web or document tools, MCP, saved sessions, undo, `--review` or `--verify` | A four-tool agent |
| Response time matters | A four-tool agent |
| Dollars matter more than tokens | No difference on this model, or a four-tool agent |

## How it works

| Piece | What it does |
|---|---|
| One tool, `python(code)` | The only tool definition sent to the model. The helpers below are described once, in the system prompt. |
| The session | A child process started with the first cell, in the project root. It needs only the standard library, so it runs under the project's own interpreter (`python3` from `PATH`, or `AGENT_PYTHON`) and a cell can import the project's packages. Variables, imports and functions stay until the agent exits. |
| `sh(cmd)` | Runs a shell command in a fresh process and returns its output ending in `[exit N]`. Stopped after 90 seconds (240 at most). |
| `read(path, start, end)` | Numbered lines, up to 16,000 characters a call, with a note on how to continue. |
| `edit(path, old, new)`, `write(path, text)` | Exact replacement (one match, or `all=True`) and whole-file write. A miss names the closest line. |
| `check(cmd, report)` | Runs the final check. Exit 0 ends the run with `report`; otherwise the end of the output is shown and the session continues. |
| `done(report)` | Ends the run with `report`. Refused once if the last command in that cell failed. |
| What comes back | Only what the cell prints and the value of its last expression, clipped to 4,000 characters (head and tail kept). File text from `read()` is not clipped. A value kept in a variable costs nothing. |
| Errors | One line (`Type: message (cell line N)`), plus the edits the cell had already applied, so they are not repeated. |
| A cell that runs too long | Interrupted after 300 seconds. If it does not stop, the session is restarted and the model is told its variables are gone. |
| Ending on the check | When `check` passes or `done` is called, that tool result is the last event of the turn (ADK's `skip_summarization`), and the run ends there with the report. This saves a model call only when the check is the model's first verification, which it was in about one run in five. |

The rest is the ADK agent's: the economy rules in the prompt, the 600-character reasoning tail, the
reminder at 25 model calls and the stop at 150, clearing of old output past about 30K tokens, the retry
for malformed tool calls, `AGENTS.md`, and the same environment variables (`AGENT_MODEL`, `AGENT_EFFORT`,
`AGENT_BASE_URL`, `AGENT_APPROVE`).

## Measured

Against the ADK agent (v8), same model and effort. The last column is this agent's tokens relative to
the ADK agent, paired per task, with a 95% interval. Below 1 means fewer.

| Task set | ADK agent, v8 | Prime-style ADK agent | Tokens, paired |
|---|---|---|---|
| Coding, 32 tasks × 3 | 91/96, 75K, $0.0081 | 91/96, 70K, $0.0078 | 0.72× (0.60–0.84) |
| ... the 26 short tasks in it | 77/78, 26K | 78/78, 20K | 0.69× (0.58–0.81) |
| ... the 6 sympy issues in it | 14/18, 286K | 13/18, 287K | 0.85× (0.51–1.36) |
| Mixed unseen work, 10 tasks × 2 | 19/20, 76K, $0.0131 | 20/20, 110K, $0.0169 | 1.12× (0.86–1.54) |
| Knowledge work, 5 tasks × 2 | 10/10, 100K, $0.0095 | 10/10, 86K, $0.0088 | 0.90× (0.72–1.17) |
| Three assignments in one session | 15/15, 183K, $0.018 | 9/9, 134K, $0.015 | |
| Six assignments in one session | 28/30, 0.72M, $0.057 | 17/18, 0.78M, $0.070 | |

(solved, tokens per task or per session, cost; long sessions are 5 runs for the ADK agent and 3 for this one)

Against stock Deep Agents it used 0.15× the tokens on the coding study (0.11–0.19).

- **The saving is on short coding tasks only.** It repeated when the same 26 tasks were run side by side
  (0.73×, 0.60–0.86). It comes from doing more per model call: a short task takes 4.8 model calls against
  6.2, and a call does 1.5 to 1.8 operations on short and mid-sized coding tasks, against 1.05 tool calls
  in the four-tool agent. On the sympy issues it does 1.0, which is why nothing is saved there.
- **The ending adds little.** 92 of 96 runs ended through `check`. In 70 of them the model had already run
  the test in the cell before and seen it pass, so its last call only ran the check again and delivered
  the report: that call takes the place of the report-only call and does not remove it. (An earlier
  version of this guide named the ending as one of two causes of the saving. Reading the cell before each
  final check does not support that.)
- **The unseen set is the fair test**, because the prompt was tuned on eight tasks of the coding study.
  There it used more tokens. Two build-style tasks cost two to three times as much: a long cell that
  fails is rewritten, and both versions stay in the conversation.
- **Dollars do not follow tokens on this model.** What it saves is cached input, which is nearly free.
  Reasoning and written output are what cost, and this agent writes more code. Cost was equal on three
  task sets and 1.3× on the unseen one.
- **It is slower.** Side by side on the short tasks the mean was the same (48 s against 45 s) and the
  median was 44 s against 30 s. On the unseen set it took 2.2× as long and on six-assignment sessions
  2.6×. Those two were run hours apart from the ADK runs, so part of that gap may be the provider.
- **Solve rates are the same** within what these task counts can show.

## Read these before relying on it

- **Approvals see shell commands, not Python.** `--approve auto` judges what a cell runs through `sh()`
  and `check()` with the same classifier as the other agents, and in that mode the file helpers refuse
  paths outside the project. Python in a cell can still do anything your account can (`os.remove`,
  `urllib`, `subprocess`), and nothing inspects it. `--approve ask` confirms every cell, which is the
  only mode that sees all of it. For work you do not trust, use a container.
- **No tool packs, MCP, saved sessions, undo, `--review` or `--verify`.** `Session.send()` gives several
  turns in one process; nothing is saved between processes.
- **macOS and Linux only.** It uses process groups and `/dev/tty`.
- **A cell imports the project's packages, not the agent's.** The session runs under `python3` from
  `PATH`; set `AGENT_PYTHON` to choose another interpreter.
- **Benchmarked in one mode:** approvals on `auto` with nobody to ask, one turn per run. Several turns
  through `Session`, the tuning script and the transcript reader were each run once by hand. `ask` mode
  with the terminal prompt and Ctrl-C during a turn were not exercised.
- **One model**, like every number in this package.

## What is not copied from Prime Agent

Prompts, skills and memory that the agent edits itself; sub-agents that call the agent recursively; and
the IPython kernel (the session here is a plain Python process).

## Differences from `efficient_adk_agent.py`

- Command line: `--cwd`, `--model`, `--effort`, `--json`, `--approve`, `--transcript`, `--quiet` and the
  three ablation switches (`--keep-reasoning`, `--drop-reasoning`, `--no-compact`). Nothing else.
- `build_agent()` takes `model`, `effort`, `base_url`, `api_key`, `system_prompt`, `reasoning_tail`,
  `soft_steps`, `max_steps`, `compact_at`, `project_notes`, `approve`, `approver` and `on_event`.
- `run()` and `Session.send()` return the same keys, plus `cells` (cells run), `ops` (helper calls by
  name; the command a `check` runs is counted under `sh` as well) and `finished_by` (`"done"` when a
  cell ended the turn, `"message"` when the model did). `verified` is always `None` and `reviewed`
  always `False`.
- `approve="ask"` asks once per cell, not once per command.
- The session handle is at `agent.before_model_callback.kernel`.
- Transcript rows hold `cells` and `results` where the ADK agent's hold `tool_calls` and `tool_results`.

## Tuning it

The tuning skill works on this file as on the other two:

```bash
python skills/agent-tuning/scripts/tune.py --agent efficient_adk_kernel_agent.py \
       --tasks skills/agent-tuning/examples/tasks --variants skills/agent-tuning/examples/variants.json
```

Variants are keyword arguments of `build_agent()`. The prompt is `SYSTEM_PROMPT` in the file. Three
things it took to get here, each found by reading runs:

- **A rule to print little, and a 4,000-character clip.** The first cut dumped whole collections and
  re-parsed the same data in every cell, and used more tokens than the four-tool agent.
- **File text exempt from the clip.** When the clip also cut `read()`, the model re-read files in
  pieces: 17 of 39 clipped outputs were file reads.
- **Short timeouts and "do not run the code you are changing inside the session".** The model passed
  20-minute timeouts, ran whole test suites and once started a loop that never ended.
