#!/usr/bin/env python3
"""Summarize a B50 sweep: per-task success plus the headline success rate.

Reads the per-task ``*_aggregate.json`` files the harness writes into one run
directory (one file per task, since the sweep runs a task per container) and
reports against the 50-task B50 list, so tasks that never ran are visible as
PENDING rather than silently dropped from the denominator.

Usage (from the repo root):
    python3 scripts/b50_summarize.py [RUN_DIR ...]

Several run directories may be given, oldest first: later runs win per task. B50 was
completed across two runs because the serving side shipped a task-id fix mid-sweep,
so only the correctly-mapped results from the aborted run are carried forward.

RUN_DIR defaults to the newest directory under
``vla-evaluation-harness/results/behavior1k-pi-b50-2025/`` that is not marked
``.ABORTED*``.
"""
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
RESULTS = REPO / "vla-evaluation-harness/results/behavior1k-pi-b50-2025"


def newest_run() -> pathlib.Path:
    runs = [d for d in RESULTS.iterdir() if d.is_dir() and ".ABORTED" not in d.name]
    if not runs:
        raise SystemExit(f"no run directories under {RESULTS}")
    return max(runs, key=lambda d: d.name)


def b50_tasks() -> list[str]:
    """Read B50_TASKS out of the benchmark source without importing it.

    Importing ``vla_eval.benchmarks`` drags in the full harness dependency chain
    (recording/video stack), which is not installed for the bare interpreter this
    script is meant to run under. The literal is a plain list of string literals,
    so parse it with ast instead.
    """
    import ast

    src = (REPO / "vla-evaluation-harness/src/vla_eval/benchmarks/behavior1k/benchmark.py").read_text()
    for node in ast.walk(ast.parse(src)):
        # ``B50_TASKS: list[str] = [...]`` is an AnnAssign, not an Assign.
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) else []
        )
        if any(isinstance(t, ast.Name) and t.id == "B50_TASKS" for t in targets):
            return list(ast.literal_eval(node.value))
    raise SystemExit("B50_TASKS not found in the benchmark source")


def partial_progress(run: pathlib.Path) -> dict[str, float]:
    """Per-task partial-goal progress, derived from the recorded reward trace.

    OmniGibson's BehaviorTask reward is a PotentialReward over
    ``potential = -satisfied_predicates / total_predicates`` (behavior_task.py
    ``get_potential``), so the reward summed over an episode is exactly the net
    change in the satisfied-predicate fraction — i.e. the challenge's partial
    success score for the episode. This is far more informative than the binary
    metric: it separates "made real progress but missed the goal" from "never
    satisfied a single predicate".
    """
    out: dict[str, float] = {}
    for d in (run / "episodes").glob("Behavior1KBenchmark_*"):
        files = list(d.glob("*.jsonl"))
        if not files:
            continue
        total = 0.0
        with files[0].open() as fh:
            for line in fh:
                row = json.loads(line)
                if "reward" in row:
                    total += float(row["reward"])
        out[d.name.replace("Behavior1KBenchmark_", "")] = total
    return out


def main() -> None:
    runs = [pathlib.Path(a) for a in sys.argv[1:]] or [newest_run()]
    results, progress, source = {}, {}, {}
    for run in runs:  # later runs override earlier ones per task
        for f in run.glob("*_aggregate.json"):
            data = json.loads(f.read_text())
            for task in data["tasks"]:
                for ep in task["episodes"]:
                    results[ep["task_name"]] = (
                        bool(ep["metrics"].get("success")),
                        ep["steps"],
                        ep["elapsed_sec"],
                    )
                    source[ep["task_name"]] = run.name
        progress.update(partial_progress(run))


    tasks = b50_tasks()
    done = [t for t in tasks if t in results]
    wins = [t for t in done if results[t][0]]

    for run in runs:
        n = sum(1 for v in source.values() if v == run.name)
        print(f"run: {run.name}  ({n} tasks contributed)")
    print(f"done: {len(done)}/{len(tasks)}   success: {len(wins)}")
    if done:
        rate = 100 * len(wins) / len(done)
        print(f"success rate (of completed): {rate:.1f}%")
        proj = 100 * len(wins) / len(tasks)
        print(f"success rate (of all 50, pending counted as fail): {proj:.1f}%")
        total_h = sum(results[t][2] for t in done) / 3600
        print(f"episode time so far: {total_h:.1f} h  ({total_h / len(done) * 60:.0f} min/task)")
        scored = [progress[t] for t in done if t in progress]
        if scored:
            moved = sum(1 for x in scored if abs(x) > 1e-9)
            print(f"partial goal progress: mean {sum(scored) / len(scored):+.3f}, "
                  f"{moved}/{len(scored)} tasks moved any predicate")
    print()
    for t in tasks:
        if t not in results:
            print(f"  PENDING  {t}")
            continue
        ok, steps, sec = results[t]
        prog = progress.get(t)
        prog_s = f", progress={prog:+.3f}" if prog is not None else ""
        print(f"  {'SUCCESS' if ok else 'FAIL   '}  {t}  (steps={steps}, {sec / 60:.0f} min{prog_s})")

    if wins:
        print("\nsucceeded:")
        for t in wins:
            print(f"  {t}")


main()
