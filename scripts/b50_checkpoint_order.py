#!/usr/bin/env python3
"""Print the B50 task list ordered so each server checkpoint is loaded once.

The pi solution is served multi-checkpoint: the 50 B50 tasks map onto 4 checkpoints
(~12.6 GB each) and the server swaps whenever a request needs a non-resident one.
Running the native ``B50_TASKS`` order costs 27 swaps; grouping by checkpoint costs 3.

The mapping is read from the live server's HELLO provenance (authoritative) rather
than hardcoded, so it follows the serving team's config.

Usage (from the repo root, harness venv):
    cd vla-evaluation-harness
    uv run python ../scripts/b50_checkpoint_order.py [ws://host:port] [task ...]

Passing an explicit task list restricts (and orders) just those tasks — use it for a
partial re-run so the subset is still grouped by checkpoint. ALWAYS re-derive the
order against the server you are about to run on: the task->checkpoint table lives
server-side and a serving-side fix can change it.
"""
import asyncio
import sys

from vla_eval.benchmarks.behavior1k.benchmark import B50_TASKS
from vla_eval.connection import Connection

URL = sys.argv[1] if len(sys.argv) > 1 else "ws://10.50.0.159:8001"
SUBSET = sys.argv[2:]


async def main() -> None:
    conn = Connection(URL, timeout=60.0)
    await conn.connect(benchmark="behavior1k")
    ckpts = conn.server_info["observation_params"]["provenance"]["checkpoints"]
    await conn.close()

    task_to_ckpt = {t: name for name, info in ckpts.items() for t in info["tasks"].values()}
    wanted = SUBSET or B50_TASKS
    unknown = [t for t in wanted if t not in B50_TASKS]
    if unknown:
        raise SystemExit(f"not B50 tasks: {unknown}")
    unmapped = [t for t in wanted if t not in task_to_ckpt]
    if unmapped:
        raise SystemExit(f"tasks with no checkpoint mapping: {unmapped}")

    ordered = [t for name in sorted(ckpts) for t in wanted if task_to_ckpt[t] == name]
    print(" ".join(ordered))


asyncio.run(main())
