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

Extended task set (10 tasks, half not coding), two trials each, same model and effort:

| Agent | Solved | Tokens / task | Cost / task | Model calls / task |
|---|---|---|---|---|
| Deep Agents, tuned v6 | 20/20 | 91K | $0.0144 | 11.3 |
| ADK port | 18/20 | 75K | $0.0135 | 10.2 |

With two trials, neither the two missed tasks (both wrong answers, not crashes) nor the 18% token
difference is a reliable difference. Read it as: the recipe carries over to another framework at about the
same cost.

## Not verified

- Compaction, the step reminder and the hard stop were checked offline with synthetic conversations; no
  measured task ran long enough to trigger them.
- Run directly against OpenRouter it was tried on one small task only; the measurements above went
  through this repository's metering proxy.
- The tool packs (web, documents, delegate), the `verify` command and token accounting from the Deep Agents
  file are not ported.
- The schema clean-up removes any property literally named `title`. That is harmless for the four tools but
  matters if you add a tool with a `title` argument.
