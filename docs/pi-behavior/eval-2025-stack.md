# π0.5 B1K-solution eval on the 2025 stack (Isaac 4.5 / OmniGibson 3.7.2)

Goal: evaluate the solution model in the setting where it scored **26 % on B50** —
2025 assets + task instances, native 256-D proprio, odom-frame `base_qvel` — to
separate *2025→2026 domain shift* from *serving-path problems*. Counterpart of the
2026 runs in `results/behavior1k-pi-b50*` on the 4090 box.

Rationale and background: `docs/pi-behavior/README.md`,
`issues/base-qvel-frame-mismatch.md` (frames), `simulation.md` (runner setup).

## Machine prerequisites (why NOT the current 4090 box)

- NVIDIA **RTX** GPU (8 GB+ VRAM floor, 24 GB comfortable) with an
  **R580-branch driver**. This is the hard requirement: 595.x drivers segfault
  Isaac Sim 4.5 in `librtx.scenedb.plugin.so` (the 4090 box runs 595.84 → it
  cannot run this stack). See the harness fork's `docs/reproductions/behavior1k.md`.
- Docker + NVIDIA Container Toolkit, ~25 GB for the image, ~40 GB for assets,
  network route (or SSH tunnel) to the π server.

## 1. Get the code

Branches (several commits exist only on the 4090 box until pushed — pushing from an
authenticated machine is the intended path):

- `behavior-cosmos` @ **`feat/behavior1k-2025-stack`** — this doc + the 2025 configs
  + `scripts/run_pi_b1k_tasks.sh` (per-task driver with teardown-kill).
- `vla-evaluation-harness` fork @ **`feat/behavior1k-eval-fixes`** — must include the
  local commits `a107825` (trajectory + per-camera recording), `e393cc4`
  (record-field whitelist), `066d39e` (keep_still particle-system guard),
  `7bc4c50` (send_base_yaw). No 2025-specific code is needed: the ≤ v3.7 branches
  (eval_utils import, robot config, instance loading) are already in the fork, and on
  3.7 `PROPRIOCEPTION_INDICES` resolves to the 2025 table → the env emits the native
  256-D proprio without changes.

```bash
git clone -b feat/behavior1k-2025-stack <behavior-cosmos remote> && cd behavior-cosmos
git submodule update --init vla-evaluation-harness thirdparty/BEHAVIOR-1K
cd vla-evaluation-harness && uv sync --python 3.11 --all-extras --dev
```

(If the branches cannot be pushed, git bundles created on the 4090 box under
`~/ws_cjh/behavior-cosmos-bundles/` can be cloned from directly:
`git clone -b <branch> <path>/behavior-cosmos.bundle`.)

## 2. Build the legacy image

```bash
cd vla-evaluation-harness
docker/build.sh behavior1k --accept-license behavior1k \
    --build-arg ISAAC_SIM_VERSION=4.5.0.0 \
    --build-arg PYTHON_VERSION=3.10.14 \
    --build-arg BEHAVIOR1K_REF=v3.7.2
# Known pitfall: numba inside the image breaks on coverage 7.4.4 → pin coverage>=7.6
# (pip install in the image + docker commit, entrypoint preserved — see
# docs/behavior1k-client.md item 1 for the exact procedure).
docker tag ghcr.io/allenai/vla-evaluation-harness/behavior1k:latest \
           ghcr.io/allenai/vla-evaluation-harness/behavior1k:isaac45-2025
```

## 3. Assets (already on the 4090 box — copy, don't re-download)

The 2025 data survives on the 4090 box's cache. Assemble a **separate** 2025 cache
on the new device (root-owned files — use rsync/sudo, and keep it away from any
2026 cache):

```bash
mkdir -p ~/.cache/vla-eval-2025/assets/behavior1k
rsync -a 4090box:~/.cache/vla-eval/assets/behavior1k/behavior-1k-assets-3.7.2rc1.bak/ \
        ~/.cache/vla-eval-2025/assets/behavior1k/behavior-1k-assets/
rsync -a 4090box:~/.cache/vla-eval/assets/behavior1k/2025-challenge-task-instances \
        ~/.cache/vla-eval-2025/assets/behavior1k/
rsync -a 4090box:~/.cache/vla-eval/assets/behavior1k/omnigibson.key \
        ~/.cache/vla-eval-2025/assets/behavior1k/
export VLA_EVAL_ASSETS_CACHE=~/.cache/vla-eval-2025/assets
```

Robot assets: let the container fetch the 3.7-matched `omnigibson-robot-assets` on
first run (`--accept-license behavior-dataset-tos`) — the 4090 box's copy is the
3.9 version.

## 4. Server-side prerequisite (serving team)

The 3.7 env emits the native **256-D `robot_r1::proprio`**; the harness forwards it
verbatim (`send_proprio: true`, `send_base_yaw: false`). The wrapper must treat a
256-D state as **raw passthrough** (skip the 61→256 repack AND the yaw unrotation —
2025 base_qvel is already odom-frame, the training convention). Ask them to tag it
in the per-request I/O log (e.g. `base_qvel_frame: native_2025`) and confirm
per-request task routing stays on.

Open protocol question for them: the official 2025 challenge step horizon. The
config ships `max_steps: 3000` (parity with our 2026 runs); adjust for strict
protocol parity if the 2025 number differs.

## 5. Run

```bash
# Smoke first (short episode, verifies image/assets/256-D path end to end):
cd vla-evaluation-harness
RUN_STAMP=$(date +%Y%m%d-%H%M%S) uv run vla-eval run \
    -c ../configs/behavior1k/eval-pi-2025-smoke.yaml \
    --accept-license behavior-dataset-tos --gpus 0 --dev --yes

# Full B50 (per-task driver: hang isolation + teardown-kill + server health gate):
cd ..
CONFIG=$PWD/configs/behavior1k/eval-pi-b50-onetask-2025.yaml \
SERVER=10.50.0.171:8001 RUN_STAMP=$(date +%Y%m%d-%H%M%S) \
scripts/run_pi_b1k_tasks.sh $(python -c "
from vla_eval.benchmarks.behavior1k.benchmark import B50_TASKS; print(' '.join(B50_TASKS))")
```

Smoke checklist (first joint episode): 3 cameras present (a missing-camera warning
means 3.7 camera prim names diverged — report back, the `R1PRO_CAMERAS` map in
`benchmark.py` would need a ≤3.7 variant); server HELLO accepted; states arrive as
256-D (check the serving team's I/O log); episode steps and terminates.

## Interpretation

| 2025-stack result | Meaning |
|---|---|
| ≈ 26 % | Serving path is faithful; the 2026 zero is the 2025→2026 domain shift. |
| ≈ 0 %  | Something in the serving path (obs repack, tricks, task routing) is still off — the domain-shift conclusion is premature. |
