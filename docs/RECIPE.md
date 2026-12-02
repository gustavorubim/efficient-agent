# Recipe for a token-efficient agent

What this study learned about making an agent cheap in tokens without solving fewer tasks, and the
standalone agent that applies it: `efficient_deep_agent.py`.

All numbers are from `deepseek/deepseek-v4.1-flash-1017` at max reasoning effort with internet lookups
blocked. Differences of tens of percent in tokens are real; pass-rate differences of a task or two are not.

## The one idea

An agent re-sends its whole conversation on every model call. So

    tokens  ≈  (number of model calls)  ×  (average conversation size)

and everything below reduces one of the two factors. Stock Deep Agents is not expensive because any single
request is large (its first request is 3.2K tokens, the smallest of the harnesses compared); it is
expensive because it makes about twice as many calls as the others.

## Versions

- **v5**: economy prompt, four tools, past reasoning dropped, step reminder. The first three-trial study.
- **v6**: keeps a 600-character tail of each reasoning block, adds "decide once", a reminder that is safe
  for multi-part work, a 150-call cap and compaction. The core that all four studies measured.
- **v7** (the current file): v6 plus opt-in tool packs (web, documents, delegate), a `verify` command,
  `AGENTS.md` loading, skills, token accounting and transcripts. With no packs enabled it sends the same
  request as v6 apart from one sentence about the final message.
- **v8** (the current files, Deep Agents and ADK): v7 plus approval modes, an opt-in review step, a
  six-line final report, a retry for malformed tool calls, MCP servers, a plan tool, image input, keyed
  search backends, and sessions with resume, undo and an interactive loop. Measured on all four studies
  in its default mode (approvals on "auto" with nobody to ask, review off).
- **One-session agent** (`efficient_adk_kernel_agent.py`, ADK only): v8's rules with a single `python`
  tool, in the style of Prime Agent. An alternative for short coding tasks, not a successor. Measured on
  all four studies; see its section below.

## Results

**Main study: 32 tasks × 3 trials** (26 small coding tasks, 6 SWE-bench sympy issues)

| Harness | Solved | Tokens / task | vs stock (paired, 95% interval) | Cost / task | Calls / task |
|---|---|---|---|---|---|
| deepagents (stock) | 91/96 | 404K | 1.00× | $0.0192 | 19.2 |
| deepagents-tuned (v5) | 92/96 | 77K | 0.23× (0.19–0.28) | $0.0122 | 9.7 |
| **deepagents-tuned-v6** | 90/96 | **68K** | **0.21×** (0.16–0.26) | **$0.0074** | 8.7 |
| deepagents-adk (v6 on Google ADK) | 93/96 | 61K | 0.19× (0.14–0.25) | $0.0068 | 8.2 |
| **deepagents-v8** | 92/96 | 75K | 0.23× (0.17–0.29) | $0.0086 | 9.1 |
| **deepagents-adk-v8** | 91/96 | 75K | 0.21× (0.16–0.28) | $0.0081 | 8.8 |
| deepagents-adk-kernel (one-session ADK) | 91/96 | 70K | 0.15× (0.11–0.19) | $0.0078 | 7.8 |
| codex | 91/96 | 159K | 0.63× (0.47–0.82) | $0.0159 | 7.0 |
| omp | 92/96 | 167K | 0.61× | $0.0094 | 9.0 |
| copilot | 93/96 | 258K | 0.78× | $0.0178 | 10.6 |
| claude-code | 92/96 | 358K | 0.94× (0.74–1.15) | $0.0183 | 11.1 |

On the sympy issues alone, v6 solved 13/18 at 244K tokens and $0.022; the others solved 13–15 of 18 at
266K–1,453K and $0.026–$0.052. v6 is the first version that is cheapest in dollars as well as tokens:
v5 produced 6.3K reasoning tokens per task, v6 2.7K.

**Extended study: 10 tasks the agent was never tuned on**, half of them not coding

| Harness | Solved | Tokens / task | Cost / task |
|---|---|---|---|
| deepagents (stock) | 9/10 | 418K | $0.0261 |
| deepagents-tuned (v5), 2 trials | 20/20 | 123K | $0.0249 |
| deepagents-tuned-v6, 2 trials | 20/20 | 91K | $0.0144 |
| **deepagents-v7**, no packs, 2 trials | 20/20 | **88K** | $0.0144 |
| deepagents-adk (v6 on Google ADK), 2 trials | 18/20 | 75K | $0.0135 |
| **deepagents-v8**, 2 trials | 18/20 | 96K | $0.0149 |
| **deepagents-adk-v8**, 2 trials | 19/20 | 76K | $0.0131 |
| deepagents-adk-kernel (one-session ADK), 2 trials | 20/20 | 110K | $0.0169 |
| dcode (LangChain's CLI), 2 trials | 19/20 | 342K | $0.0219 |
| dcode + recipe extension, 2 trials | 20/20 | 173K | $0.0158 |
| codex | 9/10 | 234K | $0.0395 |
| omp | 10/10 | 254K | $0.0202 |
| copilot | 10/10 | 416K | $0.0445 |
| claude-code | 10/10 | 434K | $0.0312 |

**Knowledge-work study: 5 tasks on office files × 2 trials** (PDF contracts, an Excel budget, a board
pack across PowerPoint, Word and Excel, Word policies with a CSV of claims, saved HTML pages)

| Harness | Solved | Tokens / task | vs stock | Cost / task |
|---|---|---|---|---|
| deepagents (stock) | 10/10 | 190K | 1.00× | $0.0136 |
| deepagents-tuned-v6 | 10/10 | 88K | 0.40× | $0.0082 |
| deepagents-v7, no packs | 9/10 | 87K | 0.37× | $0.0085 |
| **deepagents-v7, docs pack** | 10/10 | **81K** | 0.38× | $0.0082 |
| deepagents-adk (v6 on Google ADK) | 9/10 | 81K | 0.39× | $0.0079 |
| **deepagents-v8, docs pack** | 10/10 | 74K | 0.36× | $0.0076 |
| **deepagents-adk-v8**, no packs | 10/10 | 100K | 0.49× | $0.0095 |
| deepagents-adk-kernel (one-session ADK) | 10/10 | 86K | 0.37× | $0.0088 |
| dcode | 10/10 | 188K | 0.93× | $0.0130 |
| dcode + recipe extension | 10/10 | 133K | 0.66× | $0.0094 |
| codex | 10/10 | 141K | 0.74× | $0.0148 |
| omp | 10/10 | 174K | 0.89× | $0.0127 |
| copilot | 10/10 | 250K | 1.24× | $0.0180 |
| claude-code | 10/10 | 384K | 1.91× | $0.0266 |

The lead is smaller here (0.4× instead of 0.2×) because these tasks are short for every harness: there
are fewer wasted steps to remove.

**Marathon: several assignments in one conversation, 3 trials**

| Harness | 3 assignments: passed / tokens | 6 assignments: passed / tokens / cost |
|---|---|---|
| deepagents (stock) | 9/9, 787K | 18/18, 4.6M, $0.131 |
| **deepagents-tuned-v6** | 8/9, 186K | 17/18, **0.88M**, **$0.060** |
| v6 without compaction | 9/9, 119K | 17/18, 0.81M, $0.059 |
| deepagents-adk (v6 on Google ADK) | 9/9, 144K | 18/18, 0.69M, $0.063 |
| **deepagents-v8**, 5 trials | 15/15, 173K | 29/30, 0.82M, $0.054 |
| **deepagents-adk-v8**, 5 trials | 15/15, 183K | 28/30, 0.72M, $0.057 |
| deepagents-adk-kernel (one-session ADK) | 9/9, 134K | 17/18, 0.78M, $0.070 |
| v8 with `--review`, 5 trials (first cut, see below) | 15/15, 501K | 30/30, 1.47M, $0.093 |
| ADK v8 with `--review`, 5 trials (first cut) | 15/15, 453K | 30/30, 1.64M, $0.166 |
| omp | 9/9, 376K | 18/18, 2.9M, $0.137 |
| copilot | 9/9, 379K | 18/18, 3.8M, $0.208 |
| claude-code | 9/9, 624K | 18/18, 4.0M, $0.164 |
| codex | 9/9, 337K | 16/18, 5.9M, $0.311 |

Two things to take from this. The token gap widens with session length (a fifth of stock on six
assignments). And the tuned agent is slightly less reliable here: in 3 of 12 sessions it reported an
assignment done that a hidden test rejected. "Verify once, then stop" buys the tokens and costs this.
Compaction made no measurable difference at this length.

**Marathon with the `verify` gate** (v7; the check runs the hidden tests on a copy of the workspace and
reports only which assignments pass, like a CI status; the other harnesses get no such signal)

| Variant | 3 assignments: sessions / assignments / tokens | 6 assignments: sessions / assignments / tokens / cost |
|---|---|---|
| v7, no gate, 3 trials | 3/3, 9/9, 158K | 1/3, 16/18, 0.89M, $0.063 |
| v7 + `verify`, 8 trials | 7/8, 22/24, 167K | 6/8, 46/48, 0.91M, $0.068 |

The gate did not close the gap. In 16 gated sessions the agent's first stop already passed in 12, so the
gate had nothing to do. It fired in four. Once it recovered the failing assignment. Twice it was told
"finance: FAIL" or "ledger: FAIL" two times running, could not find the fault from that alone, and ended
still failing after spending 1.7M and 1.1M tokens (about double a normal session). Once it could not
resume at all, which exposed a bug now fixed (see 7 below). A check that only says pass or fail is weak
feedback; a check whose output says what is wrong should do better, and that was not measured because
showing test output here would have leaked the answers. With these counts, 46/48 against 16/18 or v6's
17/18 is not a reliable difference.

**What v8 changed, measured.** The added features cost about 9% in tokens on the main study against v6
(ratio 1.09, interval 0.98–1.22; ADK 1.12, 0.96–1.31), which is not a reliable difference, and nothing
in pass rates. Three things were tried against the weaknesses the earlier studies showed:

- *Stopping on work that misses a detail.* The review step sends the agent back once, on turns of 12 or
  more model calls, to compare its result with the task text. All 20 reviewed sessions passed every
  assignment (90 of 90). Without review, across every version and both frameworks, 46 of 54 sessions
  did (and v8's defaults still missed one assignment in 3 of 20 sessions). That difference is unlikely
  to be chance. The price is about double the tokens on those sessions, and on mixed single tasks
  (202K against 96K). So it is opt-in: `--review`. Two cautions: the reviewed runs were made with an
  early version of the approval gate that also refused harmless commands, which inflates their token
  counts; and even reviewed, six assignments cost a third of stock Deep Agents (1.5M against 4.6M).
- *Batching.* A longer prompt rule about issuing several tool calls per turn did not move the ratio
  (1.04–1.21 tool calls per model call, as before; Codex manages 1.7), so the original wording was
  restored. Not solved.
- *Terse reports.* The final message is now up to six lines: what changed, how it was checked, what is
  undone or uncertain. Output grew from 4.3K to 5.2K tokens a task.

The approval gate in "auto" mode refused 4 commands in the 136 Deep Agents runs and 3 in the 136 ADK runs.
Its first version refused 151, nearly all wrongly (it read the bodies of scripts as shell commands and
mis-resolved `cd ..`); replaying those against the corrected classifier, 144 pass and the 7 still refused
did touch paths outside the project.

## Techniques, with what each is worth

Measured by switching one technique off (six small tasks × 2 runs, all solved in every variant):

| Technique | Tokens without it | What it reduces |
|---|---|---|
| 1. A short system prompt about economy | **4.0×** | calls (17.7 vs 7.8) and reasoning volume (5×) |
| 2. Four tools with one-line descriptions | 1.4× | conversation size: 1.4K vs 3.7K tokens of fixed prompt on every call |
| 3. Trimming past reasoning | no effect on small tasks; see below | conversation size on hard tasks |
| 4. A step reminder | not ablated; one hard issue went 1.67M → 327K tokens | calls after the task is already solved |
| 5. "Decide once" + reasoning tail (v6) | v5 → v6: 123K → 91K tokens, 12.8K → 5.1K reasoning (extended set) | repeated deliberation |
| 6. Clipped shell output, forgiving paths | not ablated; removed 2–3 wasted turns per run in transcripts | both |

### 1. The system prompt

Stock Deep Agents ships none. With no guidance the model takes one small step at a time, re-verifies, and
thinks at length about what to do next. About 300 words are enough. The rules, most of which appear in some
form in the efficient CLIs:

- **Act, don't narrate.** No plans or recaps between tool calls. (omp, Codex)
- **Batch.** All independent tool calls in one turn; chain shell commands with `&&`. Codex averages 1.78
  tool calls per model call and makes the fewest calls of any harness; stock Deep Agents averages 1.12.
- **Look before you read.** Search, then read only the relevant region; never re-read. (omp, Codex)
- **Keep output short.** Narrowest command, quiet flags, pipe through `tail`. (Copilot)
- **Decide once.** State a decision in one line and do not reopen it.
- **Verify once, then stop.** (omp: "run the narrowest check that exercises the change, once".)
- **Stay inside the project.** Without this the model goes looking for existing answers: on SWE-bench
  issues every CLI fetched the upstream fix from GitHub; with the network blocked the model searched the
  disk for other copies of the library, and on one task for the hidden tests.
- **Final message:** the answer if a question was asked, otherwise two sentences.

Say where the shell starts and how paths work, so the model does not spend a call on `pwd`.

The same rules transfer. Appended to LangChain's own CLI as an `AGENTS.md`, together with the reasoning
trim and step reminder as an extension, they cut `dcode`'s tokens to 0.55× and 0.66× on two task sets.
Ported to Google ADK they gave the same or slightly lower cost than on Deep Agents on all four task sets
(0.90× the tokens of v6 on the main study, interval 0.81–1.00), with no loss in tasks solved.

### 2. A small, stable tool set

Every tool definition is re-sent on every call. First-request sizes: this agent 1.5K tokens, stock Deep
Agents 3.2K, omp 8.2K, `dcode` 8.9K, Codex 9.4K, Copilot 11.6K, Claude Code 12.2K. The tuned agent keeps
four tools with one-line descriptions; search, listing and deletion go through the shell.

Extra tools are packs, off unless asked for. Each follows one rule: **return little, let the caller ask
for less, and save the rest to a file the shell can search.** `web_fetch` and `read_document` return only
the passages matching `find`, or a window, and write the full text under `.agent_cache/`.

What the document pack was worth: 87K → 81K tokens on the office-file tasks, which is inside the noise.
The model reads PDF, Excel and PowerPoint competently through Python when the libraries are installed.
A first version of the tool, without glob support, was no better than no tool at all, because the agent
called it once per file; converting many files in one call fixed that.

Keep the prefix identical across runs (no timestamps or run-specific text early) so the provider's cache
serves it.

### 3 and 5. Past reasoning: trim it, do not drop it

Stock Deep Agents, omp, Claude Code and ADK re-send every past reasoning block in full; Copilot and Codex
mostly do not. A 15K-token reasoning burst at step 5 of a 25-step task is re-sent 20 times.

Version 5 dropped past reasoning entirely. That cut tokens but had a cost that only showed on harder
tasks: with no trace of what it had already concluded, the model re-derived the same doubt on every step.
On one document task it had the right answers by step 9, then rewrote the same file seven times, flipping
one answer back and forth, and produced 71K reasoning tokens where Codex produced 10K.

Version 6 keeps the last 600 characters of each block (where the conclusion is) and adds the "decide once"
rule. Reasoning output fell by more than half on both task sets where the two were compared, and cost with it.

Providers that validate earlier reasoning blocks (Anthropic extended thinking) need `reasoning_tail=None`.

### 4. A step reminder

A model that already has a working answer often keeps going: on one sympy issue the fix was in place at
step 28 and the agent ran to step 73 re-testing it. After 25 model calls the agent is reminded to give its
answer if the work is done, and otherwise to continue only on what is unfinished; at 150 calls it is
stopped. The reminder is appended to the request only, so the cached conversation prefix is unaffected.

### 6. Bounded output, forgiving paths, compaction

- Shell output over 6,000 characters is clipped to its head and tail with a note saying how much was dropped.
- Models guess absolute paths (`/app/...`, `/home/user/...`) or copy one from `pwd`. Rejecting them costs a
  failed call, a `pwd` call and a retry; the backend resolves them to the project file instead.
- Past 30K tokens of conversation, old tool output is cleared in one batch, keeping the six latest results.
  With three trials on the marathon it neither helped nor hurt.

### 7. Reliability and safety features (v7, v8)

- **`verify`**: a command that defines "done". If it fails after the agent stops, the end of its output is
  handed back, up to two times. Measured on the marathon (table above): it recovered one of three failing
  sessions it was given a fair chance at, and cost up to double the tokens when it could not. Give it a
  check whose output explains the failure.
- **Malformed tool calls are retried.** This model occasionally emits tool arguments that are not valid
  JSON. Deep Agents then finds no runnable call and ends the run as if finished, with an empty final
  message; this happened in 1 of 28 marathon sessions and in a few earlier runs, stock agent included.
  The agent now repeats the request, up to twice.
- **`--review`**: see "What v8 changed" above. The one measure here that visibly improved long-session
  reliability, at about double the tokens.
- **Approvals** (`--approve ask|auto|all`): every tool call is classified before it runs. "auto" lets
  ordinary project work through and stops for anything that reaches outside the project (package
  installs, network commands, `git push`, `sudo`, credentials, writes outside the project); "ask"
  confirms every command and change; "all" never asks. With nobody to ask, a call that needs approval
  is refused and the agent is told to carry on without it. This is pattern matching on the command
  line, a guard against accidents, not a sandbox.
- **Sessions**: `Session.send()` for several turns, `--session FILE` to save and resume, `undo()` to put
  back files the last turn edited (shell side effects are not undone), `--chat` for an interactive loop.
- **`delegate`**: a helper agent with a fresh context for bulk reading; only its answer comes back.
- **`AGENTS.md`** in the project root is appended to the system prompt; **skills** load on demand.

## Where the tokens and the dollars go (v8, from the saved runs)

- **A few hard tasks carry the total.** On the main study the six sympy issues are two thirds of all tokens.
  The median task costs 29K tokens and the mean 75K; the four failed runs alone are 28% of the tokens.
- **On an ordinary task** the fixed prompt (system prompt and tool definitions) is a third of the input,
  and the last model call, which only writes the report, is 18–19% of all tokens (7% on the sympy issues).
- **On a hard task** old tool output dominates: results of reads are 36–42% of the final request. Replaying
  the saved conversations with clearing at 15K tokens instead of 30K, or at the first edit, removes about
  20% of the input on the sympy issues. That is a simulation; it was not run.
- **Tokens are not dollars on this model.** Cached input is 84% of the tokens and 4% of the cost; reasoning
  is 5% of the tokens and half the cost. Fewer calls save tokens and time, and very little money. By cost,
  omp ($0.0094 a task) is within 10% of v8 ($0.0086) while using 2.2 times the tokens.
- **Batching is not a request setting.** Codex sends `parallel_tool_calls: true` and averages 1.70 tool calls
  per model call; its prompt has no batching rule. Sending the same field from the ADK agent changed nothing
  (1.02 against 1.06 tool calls per model call, 26 tasks, run side by side).

## One persistent Python session: the third agent (Prime style)

`efficient_adk_kernel_agent.py` is the ADK agent rebuilt in the style of Prime Intellect's Prime Agent:
one tool, `python`, which runs cells in a session that lives for the whole conversation. `sh`, `read`, `edit`
and `write` are ordinary functions in it, and `check(cmd, report)` or `done(report)` ends the run with the
report. The prompt rules, reasoning tail, step reminder, compaction and
retry are v8's. Not ported: tool packs, MCP, sessions with undo, review, verify. Not copied from Prime Agent:
prompts, skills and memory that the agent edits itself, and recursive sub-agents.

It is published next to the two four-tool agents as a third option, with its own guide
(`4-prime-style-adk.md`). It does not replace them: the four-tool agents stay the default.

| Study | ADK v8 | One-session ADK | Tokens, paired per task |
|---|---|---|---|
| Main, 32 tasks × 3 | 91/96, 75K, $0.0081 | 91/96, 70K, $0.0078 | 0.72× (0.60–0.84) |
| of which 26 ordinary tasks | 77/78, 26K | 78/78, 20K | 0.69× (0.58–0.81) |
| of which 6 sympy issues | 14/18, 286K | 13/18, 287K | 0.85× (0.51–1.36) |
| Extended, 10 unseen tasks × 2 | 19/20, 76K, $0.0131 | 20/20, 110K, $0.0169 | 1.12× (0.86–1.54) |
| Knowledge work, 5 tasks × 2 | 10/10, 100K, $0.0095 | 10/10, 86K, $0.0088 | 0.90× (0.72–1.17) |
| Marathon, 3 assignments | 15/15, 183K, $0.018 (5 trials) | 9/9, 134K, $0.015 (3 trials) | |
| Marathon, 6 assignments | 28/30, 0.72M, $0.057 (5 trials) | 17/18, 0.78M, $0.070 (3 trials) | |

- **It saves tokens only on short coding tasks** (0.69×; 0.73× again in a side-by-side run of the same 26
  tasks). The saving comes from doing more per model call: a short task takes 4.8 model calls against 6.2,
  and a call does 1.5 to 1.8 operations on short and mid-sized coding tasks, against 1.05 tool calls in the
  four-tool agent; on the sympy issues it does 1.0. (A check counts once here. The agent's own `ops`
  record also counts the command a check runs under `sh`, which reads as 1.4–1.9.)
- **The ending saves little here.** 92 of 96 runs ended through `check`. In 70 of them the cell before had
  already run the test and seen it pass, so the last model call only ran the check again and delivered the
  report: it took the place of the report-only call instead of removing it. The ending saved a call in
  about 20 runs. (An earlier version of this section credited the ending with part of the saving. Reading
  the cell before each final check does not support that.)
- **Nothing reliable elsewhere.** Hard issues, knowledge work and six-assignment sessions show no difference,
  and on the unseen set two build-style tasks cost two to three times as much: long code cells that fail and
  are rewritten stay in the conversation, and output tokens doubled.
- **Dollars do not move**, for the reason in the section above; on the unseen set they rose 1.3×.
- **It is slower.** Run side by side on the ordinary tasks the mean is the same (48 s against 45 s) but the
  median is 44 s against 30 s. On the unseen set it took 2.2× the wall time and on six-assignment sessions
  2.6×; those two were run hours apart from the ADK v8 runs, so part of that gap may be the provider.
- **Approvals are weaker by construction.** Shell commands a cell runs through `sh()` are judged as before;
  arbitrary Python is not.
- **Solve rates are the same everywhere** within what these task counts can show.

The ending was since built for the four-tool ADK agent as an experimental option and measured. It removed
a model call in most runs but cut tokens only on small tasks that have a test suite, about 6% over the main
study, so it is not in this package.

Two earlier cuts are kept in the benchmark runs as `deepagents-adk-kernel-a` (a 4,000-character clip that
also cut file reads, so the model re-read files in pieces) and `-b` (cells and commands allowed to run for
ten minutes).

## What is not established

- **`delegate`, web tools, skills, MCP, the plan tool, image input, chat, resume, undo, "ask" mode.** Built
  and tried by hand on small cases; no benchmark numbers. The Tavily and Brave search backends, MCP over
  HTTP, the terminal approval prompt and Ctrl-C during a turn were not exercised at all.
- **Review with the corrected approval gate, or at a higher threshold** (so that it only fires on long
  sessions). The cost figures for review are from the first cut.
- **`verify` with an informative check.** Only a bare pass/fail check was measured.
- **The malformed-call retry.** Unit-tested; ten sessions ran with it without incident, but the fault is
  too rare to say it was exercised.
- **Solving more.** No version solves more of the hard sympy issues than stock (13–15 of 18 for every
  harness). The recipe makes the work cheaper, not smarter.
- **Sessions beyond about 100 model calls.**
- **Other models.** Everything here is one small model. A stronger model may need less of the prompt.
- **Not tried:** a model-controlled output cap on the shell tool (Codex); clearing old output at 15K
  tokens; an independent critic call in place of the self-review; reasoning effort below "max".

## Using it

See `2-bespoke-agent.md` (the agent as it is, or as a base for your own), `1-deep-agents-code-cli.md`
(inside LangChain's `dcode` CLI), `3-adk-port.md` (Google ADK), `4-prime-style-adk.md` (the one-session
ADK agent) and `../skills/agent-tuning/` (re-tuning for other tasks) in this package.
