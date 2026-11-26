#!/usr/bin/env python3
"""Measure agent variants on a task set: pass rate, tokens, model calls.

    python tune.py --agent ../../efficient_deep_agent.py --tasks examples/tasks \
                   --variants examples/variants.json --trials 2 --out tuning_runs

Task format (one folder per task):
    <task>/task.md       the prompt given to the agent
    <task>/workspace/    starting files (optional); copied fresh for every run
    <task>/check.sh      run in the workspace copy after the agent stops; exit 0 = solved.
                         $TASK_DIR points at the task folder, for expected answers kept out of the workspace.

Variants file: {"name": {build_agent/run keyword arguments}, ...}. The first entry is the baseline.
Two extra keys are understood: "system_prompt_file" (path, relative to the variants file) and
"module" (path to a different agent file exposing run(task, cwd, **kwargs)).

Existing results are reused, so re-running after adding a variant only runs what is new.
Needs the agent's API key in the environment (OPENROUTER_API_KEY for the default agent).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _job(spec: dict) -> None:
    """Runs inside a child process: one agent run, result written to spec['result']."""
    mod_spec = importlib.util.spec_from_file_location("agent_under_test", spec["agent"])
    module = importlib.util.module_from_spec(mod_spec)
    sys.modules["agent_under_test"] = module
    mod_spec.loader.exec_module(module)
    started = time.time()
    summary = module.run(spec["prompt"], spec["workspace"], transcript=spec["transcript"], **spec["kwargs"])
    row = {"variant": spec["variant"], "task": spec["task"], "trial": spec["trial"], "wall_s": round(time.time() - started, 1),
           "error": summary.get("error"), "final": (summary.get("final") or "")[:1500], **(summary.get("tokens") or {})}
    check = subprocess.run(["bash", spec["check"]], cwd=spec["workspace"], capture_output=True, text=True, timeout=600,
                           env={**os.environ, "TASK_DIR": spec["task_dir"]})
    row["passed"] = check.returncode == 0
    row["check_output"] = (check.stdout + check.stderr)[-800:]
    Path(spec["result"]).write_text(json.dumps(row, indent=1))


def _launch(spec: dict, timeout: int) -> dict:
    result = Path(spec["result"])
    if not result.exists():
        try:
            subprocess.run([sys.executable, __file__, "--job", json.dumps(spec)], timeout=timeout,
                           capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            pass
    if result.exists():
        return json.loads(result.read_text())
    return {"variant": spec["variant"], "task": spec["task"], "trial": spec["trial"], "passed": False,
            "error": "timed out or crashed", "total": 0, "model_calls": 0, "reasoning": 0, "output": 0, "input": 0}


def _geomean_ratio(rows, variant, baseline):
    """Paired geometric-mean token ratio variant/baseline over (task, trial) cells both have."""
    base = {(r["task"], r["trial"]): r["total"] for r in rows if r["variant"] == baseline and r.get("total")}
    logs = [math.log(r["total"] / base[(r["task"], r["trial"])]) for r in rows
            if r["variant"] == variant and r.get("total") and (r["task"], r["trial"]) in base]
    return math.exp(sum(logs) / len(logs)) if logs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", help=argparse.SUPPRESS)
    ap.add_argument("--agent", help="path to the agent file (must expose run(task, cwd, transcript=..., **kwargs))")
    ap.add_argument("--tasks", help="folder of task folders")
    ap.add_argument("--variants", help="JSON file: {name: kwargs}")
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--out", default="tuning_runs")
    ap.add_argument("--only-task", action="append", help="limit to these task names (repeatable)")
    ap.add_argument("--only-variant", action="append")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=1200, help="seconds per run")
    args = ap.parse_args()
    if args.job:
        _job(json.loads(args.job))
        return 0
    if not (args.agent and args.tasks and args.variants):
        ap.error("--agent, --tasks and --variants are required")

    variants_path = Path(args.variants).resolve()
    variants = json.loads(variants_path.read_text())
    baseline = next(iter(variants))
    out = Path(args.out).resolve()
    specs = []
    for vname, kwargs in variants.items():
        if args.only_variant and vname not in args.only_variant:
            continue
        kwargs = dict(kwargs)
        agent = str((variants_path.parent / kwargs.pop("module")).resolve()) if "module" in kwargs else str(Path(args.agent).resolve())
        if "system_prompt_file" in kwargs:
            kwargs["system_prompt"] = (variants_path.parent / kwargs.pop("system_prompt_file")).read_text()
        for task_dir in sorted(p for p in Path(args.tasks).resolve().iterdir() if (p / "task.md").exists()):
            if args.only_task and task_dir.name not in args.only_task:
                continue
            for trial in range(1, args.trials + 1):
                run_dir = out / vname / task_dir.name / f"t{trial}"
                if not (run_dir / "result.json").exists():
                    shutil.rmtree(run_dir, ignore_errors=True)
                    (run_dir).mkdir(parents=True)
                    if (task_dir / "workspace").exists():
                        shutil.copytree(task_dir / "workspace", run_dir / "workspace")
                    else:
                        (run_dir / "workspace").mkdir()
                specs.append({"variant": vname, "task": task_dir.name, "trial": trial, "agent": agent, "kwargs": kwargs,
                              "prompt": (task_dir / "task.md").read_text(), "workspace": str(run_dir / "workspace"),
                              "task_dir": str(task_dir), "check": str(task_dir / "check.sh"),
                              "transcript": str(run_dir / "transcript.json"), "result": str(run_dir / "result.json")})
    with ThreadPoolExecutor(args.parallel) as pool:
        rows = list(pool.map(lambda s: _launch(s, args.timeout), specs))
    (out / "results.json").write_text(json.dumps(rows, indent=1))

    print(f"\n{'variant':24s} {'solved':>8s} {'tokens':>9s} {'calls':>6s} {'reasoning':>10s} {'output':>8s} {'vs ' + baseline:>14s}")
    for vname in variants:
        mine = [r for r in rows if r["variant"] == vname]
        if not mine:
            continue
        n = len(mine)
        mean = lambda key: sum(r.get(key) or 0 for r in mine) / n   # noqa: E731
        ratio = "" if vname == baseline else f"{_geomean_ratio(rows, vname, baseline):.2f}x"
        print(f"{vname:24s} {sum(r['passed'] for r in mine):>4d}/{n:<3d} {mean('total'):>9,.0f} {mean('model_calls'):>6.1f} "
              f"{mean('reasoning'):>10,.0f} {mean('output'):>8,.0f} {ratio:>14s}")
    failed = [r for r in rows if not r["passed"]]
    if failed:
        print("\nnot solved:")
        for r in failed:
            print(f"  {r['variant']}/{r['task']}/t{r['trial']}: {r.get('error') or r.get('check_output', '').strip()[-160:]}")
    worst = sorted(rows, key=lambda r: -(r.get("total") or 0))[:3]
    print("\nmost expensive runs (read these first):")
    for r in worst:
        print(f"  {r.get('total', 0):>9,} tokens  python scripts/inspect_run.py {out / r['variant'] / r['task'] / ('t' + str(r['trial'])) / 'transcript.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
