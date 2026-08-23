# Server team — serving the π0.5 B1K solution behind vla-eval

Audience: whoever runs the **model server** (GPU box A). No simulator, no Isaac Sim here —
one GPU (≥16 GB VRAM comfortable; it's a ~3B-param JAX π0.5), a Python env, and an open
WebSocket port. See [README.md](README.md) for the overall plan and contract.

Repo layout assumed below: the `behavior-cosmos` repo root (adjust paths if serving from
a standalone checkout).

## 1. Vendor the solution repo (S1)

```bash
cd behavior-cosmos
git submodule add https://github.com/IliaLarchenko/behavior-1k-solution thirdparty/behavior-1k-solution
cd thirdparty/behavior-1k-solution
# Its nested submodules: openpi (wensi-ai fork, REQUIRED) and BEHAVIOR-1K (2025 tree,
# needed at import time by the serve script — see step 2 note).
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive
```

Pin note: solution `main` as of 2026-08 vendors `wensi-ai/openpi@behavior` (`01177e02`)
and `StanfordVL/BEHAVIOR-1K@684a8305` (the 2025-era tree).

## 2. Environment (S1)

`setup_remote.sh` assumes root (apt/sudo) — do NOT run it wholesale on a cluster. The
Python parts are enough:

```bash
cd thirdparty/behavior-1k-solution
export GIT_LFS_SKIP_SMUDGE=1
uv sync --extra dev                      # python 3.11, JAX+CUDA, openpi from ./openpi
uv pip install -e BEHAVIOR-1K/bddl
uv pip install -e "BEHAVIOR-1K/OmniGibson[eval]"
```

Why OmniGibson in a *serving* env: `scripts/serve_b1k.py` imports
`omnigibson.learning.utils.network_utils` (their WebSocket server) and
`omnigibson.learning.utils.eval_utils` (proprio index table). It does **not** boot
Isaac Sim. If `import omnigibson` misbehaves on your node anyway, those two modules are
small and self-contained — shim them the way we shim cosmos guardrails
(`servers/cosmos3_action_server_main.py` precedent).

Login node is fine for all of the above; only serving needs a GPU.

## 3. Stage checkpoints (S2)

Ungated HF repo, norm stats + FAST tokenizer bundled per checkpoint (Orbax/OCDBT format
— keep the directory structure intact):

```bash
cd behavior-cosmos
uv run --with huggingface_hub python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "IliaLarchenko/behavior_submission",
    local_dir="checkpoints/pi-behavior",
    allow_patterns=["checkpoint_1/**"],   # drop this line to fetch all 4 (full B50)
)
PY
```

Heavy files live on bulk storage (on our cluster: `/mnt/cepheid`, never `/mnt/home`).
`checkpoint_1` covers `turning_on_radio` (2025 task id 10) — enough for milestone E1.
For the full B50 sweep, fetch all four and edit the paths in
`thirdparty/behavior-1k-solution/task_checkpoint_mapping.json` to the local
`checkpoints/pi-behavior/checkpoint_{1..4}` dirs.

## 4. Standalone serve smoke (S3)

On a GPU node (our cluster: `srun -p h100 --gres=gpu:1 --cpus-per-task=8 --mem=96G`):

```bash
cd thirdparty/behavior-1k-solution
uv run scripts/serve_b1k.py \
    --task_id 10 \
    --port 8001 \
    policy:checkpoint \
    --policy.config pi_behavior_b1k_fast \
    --policy.dir ../../checkpoints/pi-behavior/checkpoint_1
```

Notes:
- The script sets `XLA_PYTHON_CLIENT_MEM_FRACTION=0.5` by default; export a different
  value before launch to change it.
- `--task_id 10` pins `turning_on_radio`; for multi-task serving omit it and pass
  `--task-checkpoint-mapping task_checkpoint_mapping.json` instead — the server then
  reads the task id from each observation and hot-swaps checkpoints.
- Smoke it by sending one fake observation (obs dict per the table in step 5) with
  `omnigibson.learning.utils.network_utils.WebsocketClientPolicy` from the same venv;
  expect a (23,) float action back.

## 5. The vla-eval wrapper — `servers/pi_behavior_server.py` (S4)

A light `PredictModelServer` (no JAX/torch deps), mirroring
`servers/cosmos3_policy_server.py`: on startup it spawns `serve_b1k.py` (step 4 command)
via the solution's venv on an internal port, then translates per request.

Per-request mapping (harness → their server):

| harness observation | their obs key |
|---|---|
| `images["head"]` | `robot_r1::robot_r1:zed_link:Camera:0::rgb` |
| `images["left_wrist"]` | `robot_r1::robot_r1:left_realsense_link:Camera:0::rgb` |
| `images["right_wrist"]` | `robot_r1::robot_r1:right_realsense_link:Camera:0::rgb` |
| `states` (61-D v3.9+ layout; 63-D = +`[sin(yaw), cos(yaw)]`, see below) | `robot_r1::proprio` (repacked, below) |
| `task_description` → 2025 task id | `task_id` = `np.array([id])` (multi-task mode only) |

Raw-resolution images are fine (their wrapper does `resize_with_pad` to 224²).

**Proprio repack** (61-D → zero-filled 256-D 2025 layout; only the six groups their
`extract_state_from_proprio` reads need filling — verified against both pinned
`eval_utils.py` versions):

| group | 61-D source (v3.9+) | 256-D target (2025) |
|---|---|---|
| `base_qvel` | `[0:3]` | `[253:256]` |
| `arm_left_qpos` | `[3:10]` | `[158:165]` |
| `gripper_left_qpos` | `[24:26]` | `[193:195]` |
| `arm_right_qpos` | `[28:35]` | `[197:204]` |
| `gripper_right_qpos` | `[49:51]` | `[232:234]` |
| `trunk_qpos` | `[53:57]` | `[236:240]` |

⚠ `base_qvel` frame — CONFIRMED mismatch, see
[issues/base-qvel-frame-mismatch.md](issues/base-qvel-frame-mismatch.md): v3.9 sends
robot-frame base_qvel (BEHAVIOR-1K `26f2c7ef7`), the 2025 model trained on odom-frame.
**Fix contract**: send `states` as **63-D** = the 61-D vector + `[sin(base_yaw),
cos(base_yaw)]` appended (the holonomic rz virtual joint's world yaw; v3.9's
`base_qpos_sin`/`base_qpos_cos` rz entries). The wrapper then restores the 2025
odom convention before the repack (`_unrotate_base_qvel`); a plain 61-D state keeps
today's robot-frame passthrough. Config arg `zero_base_qvel: true` zeroes the channel
instead (A/B sensitivity test). The frame policy used per request is in the I/O log.

Wrapper behavior:
- `chunk_size: 1`; action spec `joints / 23 / joint_positions_r1pro` (identical to
  `configs/cosmos3_policy/behavior1k*.yaml`, so the harness HELLO cross-check passes).
- `get_observation_params()` → `send_proprio: true` (and all three cameras).
- Session start → forward a `reset` to their server (their `B1KPolicyWrapper.reset()`
  clears the action buffer, stage tracker, and inpainting state — REQUIRED between
  episodes or stage/state leaks across episodes).
- `vla-eval test` stub obs (2 cams, 8-D state) → warn + substitute zeros, as in the
  cosmos3 wrapper.

Task-name → 2025 task-id map: copy the ordered 50-task list from the solution's
`src/b1k/training/data_loader.py` (index in that list = task id; `turning_on_radio`=10,
`make_microwave_popcorn`=40). Sanity-check at E1 that the served behavior matches the
task — this ordering is our reconstruction of what the 2025 evaluator sent.

⚠ **task_id routing**: a non-null `task_id` config arg OVERRIDES the per-request
derivation for EVERY request — it is a single-task debug pin, not a default. The
2026-08-22 B50 sweep (job 174759) ran with `task_id: 10` pinned, conditioning all
50 tasks as turning_on_radio; those results attribute to the pin, not the model.
Multi-task configs must set `task_id: null`. Per-request attribution is auditable
in the I/O log (`task_id` + `checkpoint_id` per predict row).

**Multi-checkpoint (full B50)**: `configs/pi_behavior/behavior1k_b50.yaml` sets
`task_checkpoint_mapping:` to `configs/pi_behavior/task_checkpoint_mapping.json`
(local-path copy of the solution's mapping — 4 checkpoints covering all 50 tasks:
checkpoint_1×20, checkpoint_2×16, checkpoint_3×13, checkpoint_4×1 =
make_microwave_popcorn). Their `CheckpointSwitcher` keeps ONE checkpoint in memory
and swaps on task change (12 GB load + JAX recompile, minutes — `request_timeout:
900`; shard task order by checkpoint group if wall-clock matters). HELLO provenance
gains `serving_mode: multi-checkpoint` + a `checkpoints` roster (path, sha256,
covered tasks per checkpoint).

Config `configs/pi_behavior/behavior1k.yaml`: `script: servers/pi_behavior_server.py`,
args = checkpoint dir, solution dir, task mapping mode, internal port.

### Policy I/O logging + provenance (results-bundle support)

Per-request policy I/O is only observable server-side, so the wrapper logs it
(`io_log_dir` arg, default `logs/pi_behavior_io/`; `""` disables). One JSONL file
per server process (`pi-io-<stamp>-job<slurm-id>.jsonl`), flushed per row:

- `server_start` — full provenance dict (below).
- `episode_start` / `episode_end` — `session_id`, `episode_id`, `eval_id` from the
  harness EPISODE_START recording info: **`episode_id` == the `eid` in the runner-side
  recording DB**, so rows join 1:1 against the client's step rows.
- `predict` — per request: `episode_id`, `step` (0-based per episode), `latency_ms`
  (inference incl. localhost WS round-trip to the JAX server), `action` (the 23-D
  R1Pro action as returned, post eval-tricks), `task_description`, resolved 2025
  `task_id`, `proprio_61` (the 61-D state exactly as received; the 256-D repack is
  deterministic from it), `base_yaw_sincos` (the appended `[sin, cos]` when the
  63-D contract is used, else `null`), `base_qvel_frame` (`odom_unrotated` /
  `robot_as_received` / `zeroed` — the frame policy actually applied),
  `image_shapes`. The *pre-trick* 30-step model chunk lives
  inside their `serve_b1k.py` process and is not visible at this boundary.

Provenance is also sent in the HELLO reply, under
`observation_params.provenance` (the orchestrator only auto-merges obs-param keys
that match benchmark `__init__` parameters, so the extra key rides through into the
client's `server_info` untouched). Fields: `checkpoint_id`, `checkpoint_path`,
`checkpoint_sha256` (manifest hash: sha256 over per-file sha256 lines, cached in a
sibling `<dir>.sha256.json`), `checkpoint_tasks` (the 2025 task ids this checkpoint
was trained on, from the solution's `task_checkpoint_mapping.json` — anything else
runs with a wrong task embedding), `serve_commit` (+`-dirty` marker),
`solution_commit`, `policy_config`, `num_steps`, `apply_eval_tricks`,
`slurm_job_id`, `host`.

Smoke: `srun ... vla-eval test -c configs/pi_behavior/behavior1k.yaml -v --timeout 2700`.

## 6. Long-lived serving (S5)

Mirror `scripts/serve_behavior1k_sft.sbatch` (bind `0.0.0.0:8000`, echo the node name):

```bash
sbatch --job-name=pi-behavior-serve \
  --export=ALL,CONFIG=configs/pi_behavior/behavior1k.yaml \
  scripts/serve_behavior1k_sft.sbatch    # or a pi_behavior copy of it
```

Hand the runner team `ws://<node>:8000`. If their box can't route to the compute node,
give them a tunnel entry point instead: `ssh -N -L 8000:<node>:8000 <login-host>` on
their side makes it `ws://localhost:8000`.

Keep-alive expectations: one eval episode can run 30–60+ min of wall clock with sparse
requests; make sure the job time limit covers the whole sweep (`3-00:00:00` precedent).
