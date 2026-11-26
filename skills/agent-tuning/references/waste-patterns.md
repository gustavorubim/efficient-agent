# Waste patterns: symptom, cause, remedy

Numbers are from the study this skill came out of (one small model, max reasoning effort). Treat them as
a guide to which remedies are worth trying first, not as predictions for another model.

| What you see in transcripts | Factor | Cause | Remedy | Measured effect |
|---|---|---|---|---|
| One small tool call per step; long reasoning about what to do next | calls | No guidance on economy | A short system prompt: act don't narrate, batch, look before reading, verify once | Removing it: 4.0× tokens |
| Plans, progress notes, recaps between tool calls | calls, size | Model narrates by default | "Act, don't narrate" | Part of the above |
| Steps continue after the task is solved (re-testing, alternative fixes, extra docs) | calls | Nothing tells it to stop | "Verify once, then stop"; a reminder after N calls (`soft_steps`) | One hard task: 1.67M → 327K |
| Same file rewritten several times; an answer flips back and forth | calls, output | Past reasoning was dropped, so each step re-derives the same doubt | Keep a tail of each reasoning block (`reasoning_tail=600`); "decide once" rule | 123K → 91K tokens, reasoning −60% |
| Every request carries thousands of tokens of tool definitions | size | Many tools, long descriptions | Fewest tools that cover the work; one-line descriptions; packs opt-in | Stock tool set: 1.4× |
| Past reasoning blocks re-sent in full on every call | size | Default behaviour of most frameworks | Trim to the tail | Matters on long tasks only |
| A tool result of tens of thousands of characters | size | Unfiltered command, whole-file read, whole web page | Clip output head+tail; `find=` on reading tools; spill full text to a file | 2–3 fewer wasted turns per run |
| Failed call, then `pwd`/`ls`, then retry | calls | Tool rejects a reasonable argument (absolute path, wrong root) | Make the tool accept what models actually send; say where the shell starts | Same |
| Agent writes its own PDF/Excel parser each run | calls | Missing capability | Add the tool (`docs` pack) | Knowledge-work suite: see README |
| Agent searches the machine or the web for an existing answer | validity | Model looks for shortcuts | "Stay inside the project" rule; block the network in evaluation | Without it, results are invalid |
| Conversation passes 30K+ tokens and keeps growing | size | Long session | Clear old tool output in one batch (`compact_at`); delegate bulk reading to a helper | Not established: test it |
| Final message restates everything done | output | Default verbosity | "Final message: the answer, or two sentences" | Small |

## Things that looked like savings and were not

- **Dropping all past reasoning.** Lower input tokens, but the model re-deliberated every step; reasoning
  output rose and cost barely moved. Keep the tail.
- **A hard step cap low enough to bite.** Saves tokens on runs that would have wandered and silently cuts
  off runs that needed the steps. Use a reminder, and a hard cap only as a safety net.
- **Telling the agent to wrap up regardless of progress.** Fine on single tasks, harmful on multi-part
  work. The reminder should say "finish what is unfinished, do not revisit what is done".
- **A to-do list tool and a sub-agent tool by default.** On tasks under about 50 calls they added
  definitions and steps and solved nothing extra.
