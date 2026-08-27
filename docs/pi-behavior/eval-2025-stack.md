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
  network route (or SSH tunnel) to the π server. Check the toolkit is really
  installed, not just referenced: a `daemon.json` can list an `nvidia` runtime
  while the binary is absent (`docker info` then shows the runtime, but
  `docker run --gpus 0 …` fails with `could not select device driver "" with
  capabilities: [[gpu]]`). Verify with `nvidia-ctk --version` and a
  `docker run --rm --gpus 0 --entrypoint nvidia-smi <image> -L`.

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

The **full** legacy combo (the torch pins are mandatory — without them the build
silently produces torch 2.7 / cu128 on Isaac 4.5; see the harness fork's
`docs/reproductions/behavior1k.md` "legacy" row):

```bash
cd vla-evaluation-harness
docker/build.sh behavior1k --accept-license behavior1k \
    --build-arg ISAAC_SIM_VERSION=4.5.0.0 \
    --build-arg PYTHON_VERSION=3.10.14 \
    --build-arg TORCH_VERSION=2.6.0 \
    --build-arg TORCHVISION_VERSION=0.21.0 \
    --build-arg TORCHAUDIO_VERSION=2.6.0 \
    --build-arg TORCH_BACKEND=cu124 \
    --build-arg BEHAVIOR1K_REF=v3.7.2
docker tag ghcr.io/allenai/vla-evaluation-harness/behavior1k:latest \
           ghcr.io/allenai/vla-evaluation-harness/behavior1k:isaac45-2025
```

`build.sh` builds the `base` image first automatically. ~23 GB, ~15 min.
`PYTHON_VERSION=3.10.14` must be exact (the 3.10.20 conda-forge rebuild is
miscompiled — see the reproductions doc).

**The coverage>=7.6 pitfall does NOT apply to this image** (verified 2026-08-24 on
maum-ai-khemoo): coverage is not installed in the legacy build at all — it entered
the 2026 image via `isaacsim-kernel`. `import omnigibson` succeeds as built, so skip
the `pip install` + `docker commit` surgery and its entrypoint-clobber risk. The
image's entrypoint is `conda run --no-capture-output -n behavior vla-eval`; the
behavior env interpreter is `/opt/conda/envs/behavior/bin/python` (3.10.14, torch
2.6.0+cu124, OmniGibson 3.7.2).

## 3. Assets (the container downloads them itself)

**No rsync from the 4090 box is needed.** `_ensure_assets` picks the legacy path
automatically: the 3.7 image has `download_2025_challenge_task_instances` and no
`download_2026_*`, so `benchmark.py` falls back to the 2025 downloader. `omnigibson.key`
is fetched too. Pre-seeding a **separate** 2025 cache (keep it away from any 2026 cache)
needs no GPU and no server, so it can run while other blockers are being cleared:

```bash
mkdir -p ~/.cache/vla-eval-2025/assets/behavior1k
docker run --rm -e LD_LIBRARY_PATH=/opt/conda/envs/behavior/lib \
  -e OMNIGIBSON_HEADLESS=1 -e OMNI_KIT_ACCEPT_EULA=YES \
  -v "$HOME/.cache/vla-eval-2025/assets/behavior1k:/app/BEHAVIOR-1K/datasets" \
  --entrypoint /opt/conda/envs/behavior/bin/python \
  ghcr.io/allenai/vla-evaluation-harness/behavior1k:isaac45-2025 -c '
from omnigibson.utils import asset_utils
asset_utils.download_omnigibson_robot_assets()
asset_utils.download_behavior_1k_assets(accept_license=True)
asset_utils.download_2025_challenge_task_instances()'
export VLA_EVAL_ASSETS_CACHE=~/.cache/vla-eval-2025/assets
```

Result: 36 GB — `behavior-1k-assets`, `2025-challenge-task-instances`,
`omnigibson-robot-assets`, `omnigibson.key` (contents root-owned, as expected).
Verified: `load_available_tasks()` returns 74 tasks and all 50 `B50_TASKS` resolve.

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

Step horizon RESOLVED (2026-08-26): the official 2025 challenge budget is
**`max_steps: 5000`**, and the 26% B50 figure was scored at it. The 2025 config now
ships 5000. Note this breaks step-budget parity with our own 2026 runs (3000) —
parity with the published number is the one that matters for the domain-shift vs
serving-path question. At the measured 0.381 s/step this is ~32 min of episode per
task, so the container watchdog was raised 2700 -> 5400 s to stop it firing on a
healthy slow task.

**Serving contract VERIFIED live (2026-08-24, `ws://10.50.0.171:8001`)** by a
synthetic-observation probe from the runner box — no sim, no GPU, seconds instead of
a 45-min episode. Connect with `vla_eval.connection.Connection(url)`,
`connect(benchmark="behavior1k")`, then `act()` with zero images + `np.zeros(256)`
as `states`. Results:

- HELLO `model_server: PiBehaviorModelServer`; `action_spec = joints/23/joint_positions_r1pro`
  (matches the configs' `action_dim: 23`).
- `observation_spec.state = {name: "raw", format: "raw", dims: 0}` -> **the 256-D raw
  passthrough is in place**; a 256-D state is accepted without error.
- Response key is **`actions`**, shape `(23,)` float32 (chunk 1/request).
  `benchmark.py:557` reads `action.get("actions", action.get("action"))` — matched.
- Provenance: `serving_mode: multi-checkpoint` with the full 50-task->checkpoint map
  (`turning_on_radio` = task 10 -> `checkpoint_1`), `apply_eval_tricks: true`,
  `zero_base_qvel: false`, `num_steps: 20`,
  `solution_commit dd1f18be` (= the `thirdparty/behavior-1k-solution` pin).

Action *values* from that probe are meaningless (zero inputs) — only the contract is.
Re-run the probe after any server restart; it is the cheapest way to catch a
regressed obs contract before burning sim time.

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
IMAGE=ghcr.io/allenai/vla-evaluation-harness/behavior1k:isaac45-2025 \
SERVER=10.50.0.171:8001 RUN_STAMP=$(date +%Y%m%d-%H%M%S) \
scripts/run_pi_b1k_tasks.sh $(python -c "
from vla_eval.benchmarks.behavior1k.benchmark import B50_TASKS; print(' '.join(B50_TASKS))")
```

`IMAGE` matters: the driver reaps leftover containers by image tag, and it defaults
to `behavior1k:latest`. Left unset on the 2025 stack it silently reaps nothing, so a
container leaks after every teardown-kill.

### Multi-checkpoint serving (serving team, 2026-08-24)

The pi solution is served **multi-checkpoint**: the 50 B50 tasks map onto 4 checkpoints
of ~12.6 GB, and the server swaps when a request needs a non-resident one.

- **Never run two clients on different checkpoints against one server.** The swap
  thrash times out both. Time-share with the 61-D v3.9 run, or ask the serving team
  for a dedicated port (they can bring one up on 8002 on request).
- **`server.timeout` must be raised.** The harness default is 30 s
  (`vla_eval/config.py:52`), but the first `act()` after a task switch pays the swap.
  Both 2025 configs now set `timeout: 300`. This bites a *single* client too — it is
  not only a concurrency issue.
- **Order tasks by checkpoint.** Native `B50_TASKS` order costs **27** swaps;
  grouping costs **3**. Generate the grouped order from the live server (the mapping
  is read from HELLO provenance, not hardcoded):

```bash
cd vla-evaluation-harness
TASKS=$(uv run python ../scripts/b50_checkpoint_order.py ws://<host>:<port>)
cd ..
CONFIG=$PWD/configs/behavior1k/eval-pi-b50-onetask-2025.yaml \
IMAGE=ghcr.io/allenai/vla-evaluation-harness/behavior1k:isaac45-2025 \
SERVER=<host>:<port> RUN_STAMP=$(date +%Y%m%d-%H%M%S) \
scripts/run_pi_b1k_tasks.sh $TASKS
```

Checkpoint split: checkpoint_1 = 20 tasks, checkpoint_2 = 16, checkpoint_3 = 13,
checkpoint_4 = 1 (`make_microwave_popcorn`).

Smoke checklist (first joint episode): 3 cameras present (a missing-camera warning
means 3.7 camera prim names diverged — report back, the `R1PRO_CAMERAS` map in
`benchmark.py` would need a ≤3.7 variant); server HELLO accepted; states arrive as
256-D (check the serving team's I/O log); episode steps and terminates.

## Interpretation

| 2025-stack result | Meaning |
|---|---|
| ≈ 26 % | Serving path is faithful; the 2026 zero is the 2025→2026 domain shift. |
| ≈ 0 %  | Something in the serving path (obs repack, tricks, task routing) is still off — the domain-shift conclusion is premature. |

## Run 20260826-002637 — ABORTED at 40/50 (serving-side task-id mapping bug)

First full B50 attempt on the 2025 stack (5000-step horizon, `public_test` instance 0,
one instance per task). Stopped at 40/50 when the serving team found their
`_TASK_2025_IDS` table was ordered differently from the pinned
`eval_utils.TASK_NAMES_TO_INDICES`: **23 of the 50 tasks were sent the wrong 2025
task id**, and 17 of those also resolved to the wrong checkpoint. Ids 15-41 (27
tasks) matched by coincidence and were served correctly.

Serving-side fix agreed: rebuild `_TASK_2025_IDS` from `TASK_NAMES_TO_INDICES` order
and assert equality against the pinned table; correct the id examples in CLAUDE.md
and `docs/pi-behavior/serving.md`.

### What the run still tells us (do not discard it)

Of the 40 completed tasks, **19 had both the correct task id and the correct
checkpoint** — and all 19 failed. Under the 26% headline that is p ~ 0.0037, so the
mapping bug is NOT a complete explanation for the zero. Remaining hypotheses to
separate on the re-run: (a) another 2025-stack fidelity gap, (b) 26% is an average
over 10 instances/task and instance 0 alone does not reproduce it, (c) the 26% was
measured under conditions that differ from this one.

The 19 clean-mapping tasks: assembling_gift_baskets, boxing_books_up_for_storage,
bringing_in_wood, bringing_water, clean_boxing_gloves, clean_up_your_desk,
clearing_food_from_table_into_fridge, collecting_childrens_toys,
getting_organized_for_work, hanging_pictures, moving_boxes_to_storage,
outfit_a_basic_toolbox, putting_shoes_on_rack, setting_the_fire,
sorting_household_items, sorting_vegetables, storing_food, tidying_bedroom,
wash_a_baseball_cap.

### Runner-side facts established by this run (all still valid)

- Server inference is live: 5000/5000 distinct actions per episode, action tracks
  the input state.
- Success detection is intact on OG 3.7.2: `BehaviorTask` registers `PredicateGoal`
  alongside `Timeout`, evaluated per step -> `info["done"]["success"]`, which is the
  exact key the harness reads. A 0% here is a real 0%, not a broken metric.
- Reward is a `PotentialReward` over the satisfied-predicate fraction, so **summed
  episode reward is the challenge's partial-success score**. It was 0.000 for every
  episode — expected, because most B50 goal predicates only flip on the terminal
  state (grasping and carrying earn nothing). `scripts/b50_summarize.py` reports it.
- Checkpoint routing fires only at group boundaries: first-step latency 15.9 s at
  both the ckpt1->ckpt2 and ckpt2->ckpt3 boundaries vs 0.24-0.58 s everywhere else.
  NOTE this proves the server used *a* table consistently — it did not prove the
  table was correct, which is exactly how the id bug survived this check.
- Behaviour is coherent, not flailing: on `turning_on_radio` the robot turns ~132 deg
  to the radio, approaches, grasps and lifts it, then carries it for the rest of the
  episode without toggling it.
- Timing: ~0.33 s/step, ~26 min per 5000-step task including boot; ~110 MB of
  artifacts per task (3 cameras x 5001 frames + 256-D proprio jsonl + sqlite).
- Instance split is correct: the benchmark defaults to
  `task_instance_mode="public_test"` and the config does not override it. Official
  protocol is 10 instances/task (500 episodes); this run used instance 0 only.

## B50 RESULT — 0/50 on the 2025 stack (runs 20260826-002637 + 20260826-211403)

Full B50 completed across two runs after the serving-side task-id fix
(`ws://10.50.0.159:8001`): 19 correctly-mapped tasks carried over from the aborted
run, 31 tasks (23 previously mismapped + 8 never reached) re-run against the fixed
server. Conditions: Isaac Sim 4.5.0.0 / OmniGibson 3.7.2, 2025 assets and task
instances, `public_test` instance 0, one instance per task, 5000-step horizon,
native 256-D proprio passthrough.

**Success: 0/50 (0.0%).** Headline for the model this reproduces is 26% on B50.

Partial goal progress (summed episode reward = net change in satisfied-predicate
fraction) was nonzero on only 6/50 tasks, mean +0.006:

    set_up_a_coffee_station_in_your_kitchen  +0.333
    putting_up_Christmas_decorations_inside  +0.222
    putting_shoes_on_rack                    +0.100
    putting_dishes_away_after_cleaning       -0.071
    sorting_household_items                  -0.125
    cleaning_up_plates_and_food              -0.143

Three of the six are NEGATIVE: the robot broke a goal predicate that held at reset.

### The task-id fix demonstrably took effect

`turning_on_radio` is the clean A/B (it was served coffee-station's id 10 /
checkpoint_1 before, and its true id 0 / checkpoint_2 after):

    metric            wrong id 10/ckpt1     correct id 0/ckpt2
    path length       5.52 m                0.74 m
    cumulative |dyaw| 9.05 rad              3.06 rad
    right gripper     0.0316                0.0001
    behaviour         approach, grasp,      turn to face the radio,
                      carry the radio       then essentially stop

The collapse is task-specific, not a checkpoint_2 problem: the next ckpt2 task,
`picking_up_trash`, went the other way (0.07 -> 4.08 m, yaw 4.56 -> 9.35). Across the
12 tasks with both runs, most got MORE active after the fix (`hiding_Easter_eggs`
15.1 -> 27.8 m; `set_up_a_coffee_station` 1.8 -> 5.7 m; `loading_the_car` yaw
18.6 -> 36.2), and three began cycling the gripper over its full 0.05 range.

### What is ruled out

Everything checkable from the runner side (see the previous section for the
evidence): server inference is live and input-tracking, success detection works on
OG 3.7.2, checkpoint routing fires exactly at group boundaries, the instance split is
the challenge's `public_test`, proprio is fully populated and matches the instance
file, and observations are no longer render-stale. Behaviour is coherent
goal-directed motion, not flailing.

### Open, in rough order of likelihood

1. **Instance count.** The official protocol is 10 instances/task (500 episodes);
   this is instance 0 only, 50 episodes. If per-task success is concentrated on
   easier instances, 26% over 500 is compatible with a low count over 50 — but 0/50
   is still p ~ 4e-7 under a uniform 26%, so this cannot be the whole story either.
2. **A remaining 2025-stack fidelity gap** not visible from the client side.
3. **The 26% was measured under conditions that differ from this one** (different
   harness, wrapper tricks applied server-side, or a different instance split).

Next probe that costs nothing: re-run a handful of tasks on instances 1-3 to see
whether success is instance-dependent before investing in the full 500-episode
protocol.
