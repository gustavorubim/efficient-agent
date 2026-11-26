# Parameters of `build_agent` / `run`

| Parameter | Default | Move it when |
|---|---|---|
| `system_prompt` | built from the enabled packs | You have a measured reason to add or remove a rule. Keep it under about 400 words. `""` = none (ablation). |
| `tools` | none | `"web"`: tasks need outside facts. `"docs"`: inputs are PDF/Office/HTML. `"delegate"`: bulk reading with short answers, long sessions. Each costs its definition on every call. |
| `extra_tools` | none | Your own functions. Short docstrings; return little; offer a filter. |
| `reasoning_tail` | 600 | Flip-flopping: raise to 1000–1500. Long reasoning re-sent on short tasks: lower. `0` drops it. `None` re-sends it all (required for providers that validate earlier thinking blocks). |
| `soft_steps` | 25 | Set near the 90th percentile of calls in solved baseline runs. Too low: nags a run that is still working. |
| `max_steps` | 150 | Safety net only. Raise for sessions with several assignments. |
| `compact_at` | 30,000 tokens | Lower if results are large and never reused; raise or `None` if the agent re-runs commands to recover cleared output. |
| `lean_tools` | True | `False` restores the framework's default tool set (ablation). |
| `verify` (run) | none | There is a command that defines "done". Removes premature stops; adds one round only on failure. |
| `verify_rounds` (run) | 2 | Rarely. More rounds means the task or the check is the problem. |
| `effort` | max | Lower it if pass rate holds: reasoning is output tokens, the expensive kind. Compare at one level only. |
| `skills` | none | Procedures the agent should load on demand rather than carry in the prompt. |
| `project_notes` | True | Reads `AGENTS.md` from the project root into the prompt (first 4,000 characters). |

Shell output clipping (`max_chars=6000` in `CompactShell`) and the per-call shell timeout (90 s) are set in
the file; change them there.
