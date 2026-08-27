#!/bin/bash
# Per-task BEHAVIOR-1K eval driver (runner box). One vla-eval invocation per task so a
# native Isaac hang costs only that task's watchdog window, with:
#   - server health gate before each task (waits instead of burning a container boot)
#   - TEARDOWN KILL: the Isaac 6.0.1 teardown hang otherwise wastes the whole watchdog
#     window (~45 min) after every single-task run. All results (recording sqlite,
#     videos, per-episode jsonl, aggregate JSON) are on disk before the merge log line
#     "Wrote aggregate:" appears — so once it does, the container and host process are
#     terminated immediately.
#   - leftover-container reaping after each task (watchdog kills can leak them)
#
# Usage (from the repo root):
#   scripts/run_pi_b1k_tasks.sh TASK [TASK ...]
# Env overrides:
#   CONFIG    client config (default configs/behavior1k/eval-pi-b50-onetask.yaml;
#             must read the task from B1K_TASK and should keep a watchdog as the
#             hang backstop — hangs never reach "Wrote aggregate:")
#   RUN_STAMP shared output stamp (default: current date-time)
#   SERVER    host:port for the health gate (default 10.50.0.171:8001)
#   IMAGE     image tag used for leftover-container reaping (default behavior1k:latest;
#             set to ...:isaac45-2025 for the legacy Isaac 4.5 / OG 3.7.2 stack)
#   LOGDIR    per-task log directory (default ./results/pi-b1k-task-logs/$RUN_STAMP)
set -u

REPO=$(cd "$(dirname "$0")/.." && pwd)
HARNESS="$REPO/vla-evaluation-harness"
IMAGE=${IMAGE:-ghcr.io/allenai/vla-evaluation-harness/behavior1k:latest}
CONFIG=${CONFIG:-"$REPO/configs/behavior1k/eval-pi-b50-onetask.yaml"}
SERVER=${SERVER:-10.50.0.171:8001}
export RUN_STAMP=${RUN_STAMP:-$(date +%Y%m%d-%H%M%S)}
LOGDIR=${LOGDIR:-"$HARNESS/results/pi-b1k-task-logs/$RUN_STAMP"}
mkdir -p "$LOGDIR"

[ $# -ge 1 ] || { echo "usage: $0 TASK [TASK ...]" >&2; exit 2; }

# Single-instance lock. Two sweeps against the same multi-checkpoint server thrash the
# ~12.6 GB checkpoint swap and time each other out; a botched launch once left an
# orphan sweep running alongside the intended one. LOCKFILE=... to opt out per-server.
LOCKFILE=${LOCKFILE:-/tmp/run_pi_b1k_tasks.$(echo "$SERVER" | tr ':/' '__').lock}
exec 9>"$LOCKFILE"
flock -n 9 || { echo "another sweep holds $LOCKFILE (server $SERVER) — refusing to start" >&2; exit 3; }

reap_containers() {
  for c in $(docker ps -q --filter ancestor="$IMAGE"); do
    echo "$(date) [$1] stopping container $c"
    docker stop "$c" > /dev/null 2>&1
  done
}

run_one() {
  local t=$1 log="$LOGDIR/$t.log"
  B1K_TASK="$t" uv run vla-eval run -c "$CONFIG" \
      --accept-license behavior-dataset-tos --gpus 0 --dev --yes > "$log" 2>&1 &
  local pid=$!
  local killed=""
  while kill -0 "$pid" 2>/dev/null; do
    if [ -z "$killed" ] && grep -q "Wrote aggregate:" "$log"; then
      killed=1
      sleep 15   # everything is already on disk; small grace for log/file flushes
      echo "$(date) [$t] aggregate written — terminating run (teardown-kill)"
      reap_containers "$t"
      ( sleep 60; kill -9 "$pid" 2>/dev/null ) &   # backstop if the host CLI lingers
    fi
    sleep 15
  done
  wait "$pid" 2>/dev/null
  return 0
}

cd "$HARNESS" || exit 1
for t in "$@"; do
  ok=0
  for i in $(seq 1 60); do
    if curl -s -m 5 "http://$SERVER/health" | grep -q '"ok"'; then ok=1; break; fi
    echo "$(date) [$t] server $SERVER down; waiting (attempt $i/60)"
    sleep 120
  done
  if [ "$ok" != 1 ]; then echo "$(date) [$t] SKIPPED: server never came back"; continue; fi

  echo "$(date) [$t] starting"
  run_one "$t"
  line=$(grep -E "ep0: (FAIL|SUCCESS|ERROR)" "$LOGDIR/$t.log" | tail -1)
  echo "$(date) [$t] done: ${line:-<no episode line>}"
  reap_containers "$t"
done

echo "==== SUMMARY ($RUN_STAMP) ===="
for t in "$@"; do
  grep -hE "ep0: (FAIL|SUCCESS|ERROR)" "$LOGDIR/$t.log" 2>/dev/null | tail -1 | sed "s/^/[$t] /" \
    || echo "[$t] no result"
done
