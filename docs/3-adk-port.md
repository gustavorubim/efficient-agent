# 3. The same agent on Google's Agent Development Kit

`efficient_adk_agent.py` is the agent rebuilt on `google-adk`: one self-contained file with the same
prompt, tools, options and Python interface as the Deep Agents one (`run`, `Session`, `build_agent`,
and the same command line). Everything in guide 2 about approvals, sessions, undo, MCP, images, the
plan tool, `--review` and `--verify` applies here unchanged.

```bash
pip install google-adk litellm
pip install ddgs "markitdown[pdf,docx,xlsx,pptx]"     # only for --tools web / docs
export OPENROUTER_API_KEY=sk-or-...
python efficient_adk_agent.py "fix the failing test in tests/test_api.py"
python efficient_adk_agent.py --chat --approve ask
python efficient_adk_agent.py --cwd path/to/repo --json < task.txt
```

The model is reached through ADK's LiteLLM wrapper, so any OpenAI-compatible endpoint works
(`AGENT_BASE_URL`, `AGENT_MODEL`, `AGENT_EFFORT`).

A variant of this agent with one tool instead of four, a Python session that stays alive for the whole
conversation, is `efficient_adk_kernel_agent.py`. It is described in
[4-prime-style-adk.md](4-prime-style-adk.md).

## What ADK does differently, and what the file does about it

| ADK behaviour | Handling |
|---|---|
| Prepends its own identity line to the instruction | A `before_model_callback` overwrites it, so the system prompt on the wire is exactly the recipe's. |
| Ships no shell or file tools | The four tools are implemented in the file, with the same descriptions and behaviour (project-relative paths, forgiving path resolution, output clipped to 6,000 characters, 90-second timeout). |
| Sends every tool result as `{"result": "..."}` JSON, escaping each newline and quote | A small `LiteLLMClient` subclass sends the plain string, and drops the `title` entries ADK adds to tool schemas. |
| Re-sends all past reasoning | The callback trims each block to its last 600 characters. |
| No middleware stack | Reasoning trim, the step reminder (25 calls), the hard stop (150) and clearing old tool output (past about 30K tokens, keeping six) all live in the one callback, applied to the outgoing request only. |
| No token counter in the callback | Compaction estimates tokens as characters ÷ 4. |

## Measured

All four task sets, same model and effort. "v6 core" is the first port (four tools, no extras), kept
in the benchmark repository; "v8" is the file in this package, run in its default mode.

| Task set | Stock Deep Agents | Deep Agents v8 | ADK v6 core | **ADK v8** |
|---|---|---|---|---|
| Coding, 32 tasks × 3 | 91/96, 404K | 92/96, 75K | 93/96, 61K | **91/96, 75K** |
| ... the 6 sympy issues in it | 13/18, 1,453K | 14/18, 267K | 15/18, 220K | 14/18, 286K |
| Mixed unseen work, 10 tasks × 2 | 9/10, 418K | 18/20, 96K | 18/20, 75K | **19/20, 76K** |
| Knowledge work, 5 tasks × 2 | 10/10, 190K | 10/10, 74K (docs pack) | 9/10, 81K | **10/10, 100K** |
| Three assignments in one session | 9/9, 787K | 15/15, 173K | 9/9, 144K | **15/15, 183K** |
| Six assignments in one session | 18/18, 4.6M | 29/30, 0.82M | 18/18, 0.69M | **28/30, 0.72M** |
| Six assignments, `--review` | | 30/30, 1.47M | | 30/30, 1.64M |

(solved, tokens per task or per session; long sessions are 3 runs for stock and v6, 5 for v8)

v8 on ADK used 0.21× the tokens of stock Deep Agents on the coding study (0.16–0.28) and 1.12× those
of the v6 core (0.96–1.31): the added features cost little or nothing measurable. The figures in the
next paragraph are for the v6 core.

On the coding study the port used 0.19× the tokens of stock Deep Agents (95% interval 0.14–0.25) and
0.90× those of v6 (0.81–1.00), at $0.0068 a task against $0.0074. It is consistently a little cheaper
than v6 and no less reliable: every pass-rate difference here is within a task or two, which is noise.
Its three coding failures were all the same sympy issue. No run fetched an answer from outside, and none
had a model-call error.

There is no stock ADK baseline: this says the recipe carries over to ADK, not how much it saves
relative to ADK's defaults.

## Not verified

- Tried by hand on small cases, not benchmarked: the web, docs, plan and delegate packs, MCP (a stdio
  server), image input, chat, session resume, undo, `ask` mode with an approver, `--verify`.
- Checked offline only: the malformed-tool-call retry (with a faked model client), the hard stop at
  150 calls, the placeholder for calls interrupted by Ctrl-C.
- Not exercised: Ctrl-C during a live turn, the terminal approval prompt, the Tavily and Brave search
  backends, MCP over HTTP or SSE.

## Differences from the Deep Agents file

- No `skills` and no `lean_tools` switch (both are Deep Agents features).
- MCP uses ADK's own `McpToolset`, so no extra package is needed; the loader is `load_mcp_toolsets`.
- The approval gate is at `agent.before_model_callback.gate`, not `agent.gate`.
- Call `Session.close()` when you are done with a session (it shuts down MCP connections and the event
  loop). `run()` and the command line do this themselves.
- Session files hold ADK events and are not interchangeable with Deep Agents session files.
- A retried malformed answer is billed but not counted in `tokens.model_calls`.
- Compaction estimates tokens as characters ÷ 4.
- The schema clean-up removes any property literally named `title`. That is harmless for the four tools but
  matters if you add a tool with a `title` argument.
