# 3. The same recipe on Google's Agent Development Kit

`efficient_adk_agent.py` is the tuned agent (version 6: the four core tools, no tool packs) rebuilt on
`google-adk`. It is one self-contained file with the same shape as the Deep Agents one:
`build_agent(cwd, ...)`, `run(task, cwd, **kwargs)` and the same command line.

```bash
pip install google-adk litellm
export OPENROUTER_API_KEY=sk-or-...
python efficient_adk_agent.py "fix the failing test in tests/test_api.py"
python efficient_adk_agent.py --cwd path/to/repo --json < task.txt
```

The model is reached through ADK's LiteLLM wrapper, so any OpenAI-compatible endpoint works
(`AGENT_BASE_URL`, `AGENT_MODEL`, `AGENT_EFFORT`).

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

All four task sets, same model and effort, against the Deep Agents agent it was ported from (v6) and
stock Deep Agents:

| Task set | Stock Deep Agents | Tuned v6 (Deep Agents) | ADK port |
|---|---|---|---|
| Coding, 32 tasks × 3 | 91/96, 404K | 90/96, 68K | **93/96, 61K** |
| ... the 6 sympy issues in it | 13/18, 1,453K | 13/18, 244K | 15/18, 220K |
| Mixed unseen work, 10 tasks × 2 | 9/10, 418K | 20/20, 91K | 18/20, 75K |
| Knowledge work, 5 tasks × 2 | 10/10, 190K | 10/10, 88K | 9/10, 81K |
| Three assignments in one session × 3 | 9/9, 787K | 8/9, 186K | 9/9, 144K |
| Six assignments in one session × 3 | 18/18, 4.6M | 17/18, 0.88M | 18/18, 0.69M |

(solved, tokens per task or per session)

On the coding study the port used 0.19× the tokens of stock Deep Agents (95% interval 0.14–0.25) and
0.90× those of v6 (0.81–1.00), at $0.0068 a task against $0.0074. It is consistently a little cheaper
than v6 and no less reliable: every pass-rate difference here is within a task or two, which is noise.
Its three coding failures were all the same sympy issue. No run fetched an answer from outside, and none
had a model-call error.

There is no stock ADK baseline: this says the recipe carries over to ADK, not how much it saves
relative to ADK's defaults.

## Not verified

- The hard stop at 150 calls was checked offline with a synthetic conversation only. Compaction and the
  step reminder were exercised by the six-assignment sessions (34 model calls, 0.7M tokens each), but
  their separate effect was not isolated.
- Run directly against OpenRouter it was tried on one small task only; the measurements above went
  through this repository's metering proxy.
- The tool packs (web, documents, delegate), the `verify` command and token accounting from the Deep Agents
  file are not ported.
- The schema clean-up removes any property literally named `title`. That is harmless for the four tools but
  matters if you add a tool with a `title` argument.
