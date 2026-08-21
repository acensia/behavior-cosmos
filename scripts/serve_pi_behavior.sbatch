#!/usr/bin/env bash
#SBATCH --job-name=pi-behavior-serve
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=slurm-%x-%j.out

# Long-running vla-eval model server for the π0.5 b1k-solution checkpoint.
# Binds ws://0.0.0.0:8000 — point the harness at ws://<node>:8000 (the node
# name is echoed below), tunneling if evaluating from outside the cluster.
# Submit from the repo root: sbatch scripts/serve_pi_behavior.sbatch
# Override config/port with:
#   sbatch --export=ALL,CONFIG=configs/pi_behavior/behavior1k.yaml,PORT=8001 \
#     scripts/serve_pi_behavior.sbatch
# (Compute nodes are shared — port 8000 may be taken by another job/user.)
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/mnt/cepheid/users/acensia/nvidia/behavior-cosmos}"
CONFIG="${CONFIG:-configs/pi_behavior/behavior1k.yaml}"
PORT="${PORT:-8000}"
cd "$REPO_ROOT"
echo ">>> serving $CONFIG on ws://$(hostname):$PORT"
exec uv run servers/pi_behavior_server.py \
  --config "$CONFIG" --address "0.0.0.0:$PORT"
