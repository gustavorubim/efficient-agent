---
name: agent-tuning
description: Tune an LLM agent harness (system prompt, tools, middleware, limits) for a new kind of task so it uses fewer tokens without solving fewer tasks. Use when asked to tune, optimise or adapt an agent for a task set, to find out why an agent is expensive or slow, to compare agent variants, or to self-tune. Works on the three agent files in this package (efficient_deep_agent.py, efficient_adk_agent.py, efficient_adk_kernel_agent.py) and on any agent file that exposes run(task, cwd, transcript=..., **kwargs).
---

# Agent tuning

Goal: the lowest token use per task at a pass rate no lower than where you started. Tokens, not cost or
wall time, are the target; report the other two as secondary.

An agent re-sends its whole conversation on every model call, so

    tokens ≈ (number of model calls) × (average conversation size)

Every change you try should reduce one of those two factors. If you cannot say which, do not try it.

## What you need before starting

1. **The agent file** and its API key in the environment.
2. **A task set that looks like the real work**: 6 to 12 tasks, each a folder with `task.md` (the prompt),
   an optional `workspace/` and a `check.sh` that exits 0 only when the task is solved. Format details are
   in the docstring of `scripts/tune.py`; working examples are in `examples/tasks/`.
   - A task without an automatic check cannot be tuned against. Write the check first. For open-ended
     answers, check the facts the answer must contain, not its wording.
   - Generate data rather than use public problems, or the agent can look answers up.
   - Split the set: about two thirds for tuning, one third held out. Never read held-out transcripts.
3. **A spending limit** from the user, in tokens or dollars. Estimate before each round:
   runs = variants × tasks × trials. Stop and ask when the next round would cross it.

## The loop

Do these in order. Change one thing per round.

1. **Baseline.** Two trials of the unmodified agent on the tuning tasks:

       python scripts/tune.py --agent <agent.py> --tasks <tasks> --variants <variants.json> --trials 2 --out tuning_runs

   The first entry of the variants file is the baseline (`{}` = defaults). If the baseline solves fewer
   than about 80% of the tasks, fix reliability first (step 2 on the failed runs); do not optimise tokens
   on an agent that fails.

2. **Read the most expensive runs.** `tune.py` lists them. For each:

       python scripts/inspect_run.py tuning_runs/<variant>/<task>/t1/transcript.json          # add --full for text

   It prints one line per model call and names the waste patterns it recognises. Read at least three
   transcripts yourself; the heuristics miss things. Ask of each run: at which step was the task actually
   solved, and what were the steps after that for? Which results were large and never used?

3. **Pick one cause and one remedy** from `references/waste-patterns.md`. Prefer, in this order: removing
   steps that should not exist, shrinking what every call re-sends, shrinking individual tool results.

4. **Add a variant** to the variants file (a keyword argument of `build_agent`, or a new prompt file via
   `system_prompt_file`, or a modified copy of the agent via `module`) and re-run. Existing results are
   reused, so only the new variant runs.

5. **Accept or reject.**
   - Accept only if the pass count is not lower and the paired token ratio against the baseline (last
     column) is below about 0.90. Run-to-run noise on small task sets is around ±10–15%; a 5% gain is not a
     finding. If in doubt, add a trial rather than argue.
   - A change that loses a task is rejected however many tokens it saves, unless a third trial shows the
     loss was noise.
   - Check that reasoning and output tokens did not rise while total tokens fell: output is the expensive
     kind, and a "saving" that makes the model think more can cost more.
   - An accepted variant becomes the new baseline: put it first in the variants file.

6. **Repeat from 2** until two rounds in a row produce nothing accepted.

7. **Ablate.** Switch each accepted change off on its own (one variant each). Drop any change whose removal
   costs less than about 5%: every rule and tool that stays is re-sent on every call forever.

8. **Validate on the held-out tasks**, two trials, final agent against the original. Report these numbers,
   not the tuning-set numbers. If the gain shrinks a lot, the changes were fitted to the tuning tasks:
   remove the most task-specific ones and re-validate.

9. **Write it down.** Append to `TUNING_LOG.md` next to the agent: date, model, task set, each variant
   tried with its numbers, accepted or rejected and why, and what was not tested. Then apply the accepted
   changes to the agent file itself.

## Rules that keep the result honest

- **No task-specific hints.** A prompt line may describe how to work ("search before reading"), never what
  the answer is or where it lives in these particular tasks. If a rule would be useless on a task you have
  not seen, it does not belong.
- **Same model, same reasoning effort, same provider** for every variant in a comparison.
- **Do not weaken the check** to make a variant pass, and do not let the agent see `check.sh` or expected
  answers (keep them in the task folder, outside `workspace/`).
- **Count everything.** Failed and timed-out runs stay in the averages. Never re-run a single bad run and
  keep the better one.
- **Report what was not established**: tasks not covered, single-trial results, other models.

## Tuning for a new kind of task

- Start from the defaults. Add a tool pack (`tools="web"`, `"docs"`, `"delegate"`) only if the baseline
  transcripts show the agent working around its absence, for example writing a parser for a PDF every run.
  Then measure with and without: a tool costs its definition on every call and earns it back only if it
  removes steps.
- A new tool should return little by default, accept a filter (`find=`), and save the full result to a file
  the shell can search. Keep its description to one or two lines.
- If one kind of failure repeats, prefer a mechanical fix (forgiving argument handling, a `verify` command,
  a clearer error message) over another prompt rule. Prompt rules are cheap to add and hard to prove.

## Tuning yourself

An agent can run this procedure on its own harness: the scripts need only a shell. Two extra rules apply.
Work on a copy of the agent file (`module` in the variants file) and replace the original only after step 8.
And never change the task checks, the spending limit or this procedure as part of a tuning round.

## Files

- `scripts/tune.py`: runs variants × tasks × trials, prints the comparison table, saves transcripts.
- `scripts/inspect_run.py`: per-step view of one run and a list of waste patterns.
- `references/waste-patterns.md`: symptom → cause → remedy, with what each remedy was worth when measured.
- `references/knobs.md`: every parameter of `build_agent` and when to move it.
- `examples/`: two tiny tasks and a variants file, to check the setup works before spending on real tasks.
