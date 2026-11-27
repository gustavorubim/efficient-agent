#!/usr/bin/env python3
"""Read one saved run (transcript.json) and point at where the tokens went.

    python inspect_run.py tuning_runs/baseline/some-task/t1/transcript.json [--full]

Prints one line per model call (input tokens, reasoning size, what it called, how much came back)
and then a list of waste patterns found. `--full` also prints the text of each step.

Reads the transcripts of all three agents in this package (Deep Agents, ADK, and the one-tool ADK agent,
whose calls are shown as python(<code>)).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter


def short(value, n=70) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n - 3] + "..."


def normalise(messages: list) -> tuple[list, bool]:
    """Rows written by the ADK agents (roles "model"/"user", results inside the row, `cells` for the
    one-tool agent), in the shape the Deep Agents agent writes. Also returns whether reasoning tokens
    had to be estimated from characters because the transcript does not record them."""
    if any(m.get("role") == "ai" for m in messages):
        return messages, False
    out, estimated = [], False
    for m in messages:
        if m.get("role") == "model":
            usage = m.get("usage") or {}
            spent_in, reasoning = usage.get("input") or 0, usage.get("reasoning")
            if "reasoning" not in usage:
                reasoning, estimated = m.get("reasoning_chars", 0) // 4, True
            calls = m.get("tool_calls") or [{"name": "python", "args": {"code": code}} for code in m.get("cells") or []]
            out.append({"role": "ai", "content": m.get("content") or "", "reasoning_chars": m.get("reasoning_chars", 0),
                        "tool_calls": calls,
                        "usage": {"input_tokens": spent_in,
                                  "output_tokens": usage.get("output") or max(0, (usage.get("total") or 0) - spent_in),
                                  "output_token_details": {"reasoning": reasoning or 0}}})
        for result in m.get("tool_results") or m.get("results") or []:
            out.append({"role": "tool", "content": result})
    return out, estimated


def changes_files(call: dict) -> bool:
    if call["name"] == "python":
        return bool(re.search(r"\b(?:edit|write)\(", str((call.get("args") or {}).get("code", ""))))
    return call["name"] in ("edit_file", "write_file")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    full = "--full" in sys.argv
    messages, estimated = normalise(json.load(open(sys.argv[1])))
    steps, pending = [], None
    for m in messages:
        if m["role"] == "ai":
            pending = {"calls": m.get("tool_calls") or [], "usage": m.get("usage") or {}, "text": m.get("content") or "",
                       "reasoning_chars": m.get("reasoning_chars", 0), "results": []}
            steps.append(pending)
        elif m["role"] == "tool" and pending is not None:
            pending["results"].append(m.get("content") or "")
    print(f"{'step':>4s} {'input':>8s} {'reason':>7s} {'out':>6s} {'back':>7s}  calls")
    for i, s in enumerate(steps, 1):
        u = s["usage"]
        reasoning = (u.get("output_token_details") or {}).get("reasoning", 0)
        back = sum(len(r) for r in s["results"])
        calls = "; ".join(f"{c['name']}({short(c['args'], 60)})" for c in s["calls"]) or f"[final] {short(s['text'], 90)}"
        print(f"{i:>4d} {u.get('input_tokens', 0):>8,} {reasoning:>7,} {u.get('output_tokens', 0):>6,} {back:>7,}  {calls}")
        if full:
            if s["text"].strip():
                print("       says:", short(s["text"], 400))
            for r in s["results"]:
                print("       back:", short(r, 300))

    total_in = sum(s["usage"].get("input_tokens", 0) for s in steps)
    total_out = sum(s["usage"].get("output_tokens", 0) for s in steps)
    total_reason = sum((s["usage"].get("output_token_details") or {}).get("reasoning", 0) for s in steps)
    print(f"\n{len(steps)} model calls, {total_in:,} input tokens, {total_out:,} output tokens ({total_reason:,} reasoning)")
    if estimated:
        print("(reasoning is estimated as characters / 4: this transcript does not record reasoning tokens)")
    one_tool = bool(steps) and all(c["name"] == "python" for s in steps for c in s["calls"])

    findings = []
    seen = Counter(json.dumps([c["name"], c["args"]], sort_keys=True, default=str) for s in steps for c in s["calls"])
    repeats = [(k, n) for k, n in seen.items() if n > 1]
    if repeats:
        findings.append(f"{len(repeats)} tool call(s) repeated with identical arguments, e.g. {short(repeats[0][0], 90)} x{repeats[0][1]}"
                        "  -> 'never re-read / decide once' rule, or the result was cleared too early")
    reads = Counter(str(c["args"].get("file_path") or c["args"].get("path")) for s in steps for c in s["calls"]
                    if c["name"] in ("read_file", "read_document"))
    reread = [f for f, n in reads.items() if n > 2]
    if reread:
        findings.append(f"files read 3+ times: {', '.join(reread[:4])}  -> search first, read the region once")
    writes = Counter(str(c["args"].get("file_path")) for s in steps for c in s["calls"] if c["name"] == "write_file")
    rewritten = [f for f, n in writes.items() if n > 1]
    if rewritten:
        findings.append(f"files written whole more than once: {', '.join(rewritten[:4])}  -> flip-flopping; keep a reasoning tail, 'decide once'")
    single = sum(1 for s in steps if len(s["calls"]) == 1)
    if len(steps) >= 6 and single / len(steps) > 0.8 and not one_tool:
        findings.append(f"{single}/{len(steps)} steps made a single tool call  -> strengthen the batching rule")
    big = [(i, sum(len(r) for r in s["results"])) for i, s in enumerate(steps, 1) if sum(len(r) for r in s["results"]) > 5000]
    if big:
        findings.append(f"large tool output at steps {', '.join(f'{i} ({n:,} chars)' for i, n in big[:6])}  -> narrower commands, "
                        "lower output cap, `find=` on reading tools")
    errors = [i for i, s in enumerate(steps, 1) for r in s["results"]
              if r[:200].lower().startswith(("error", "no such file")) or "not found" in r[:120].lower()]
    if errors:
        findings.append(f"failed tool calls at steps {sorted(set(errors))[:10]}  -> fix the tool or its description so the first try works")
    narr = [i for i, s in enumerate(steps, 1) if s["calls"] and len(s["text"]) > 300]
    if narr:
        findings.append(f"long narration alongside tool calls at steps {narr[:8]}  -> 'act, don't narrate'")
    if total_reason > 0.5 * max(total_out, 1) and total_reason > 8000:
        findings.append(f"reasoning is {total_reason:,} of {total_out:,} output tokens  -> look for repeated deliberation; lower effort if quality holds")
    last_change = max((i for i, s in enumerate(steps, 1) for c in s["calls"] if changes_files(c)), default=0)
    if last_change and len(steps) - last_change > 4:
        findings.append(f"{len(steps) - last_change} steps after the last file change (step {last_change})  -> 'verify once, then stop'; lower soft_steps")
    growth = [s["usage"].get("input_tokens", 0) for s in steps]
    if len(growth) > 4 and growth[-1] > 40000:
        findings.append(f"conversation reached {growth[-1]:,} input tokens  -> compaction threshold, output caps, or delegate the reading")
    print("\nwaste patterns:" if findings else "\nno waste pattern detected by the heuristics; read the steps above.")
    for f in findings:
        print("  -", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
