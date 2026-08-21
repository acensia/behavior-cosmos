# Cosmos3 on BEHAVIOR-1K — evaluation pipeline spec (state as of 2026-08-18)

What the model sees, what it's told, what it outputs, and how inference is wired — for the
current evaluation of the Cosmos3-Edge policy (fine-tuned on `2026-challenge-demos`) on
BEHAVIOR-1K via vla-evaluation-harness. Machine setup and image/asset details live in
[behavior1k-client.md](behavior1k-client.md).

Code anchors: benchmark = `vla-evaluation-harness/src/vla_eval/benchmarks/behavior1k/benchmark.py`
(submodule branch `feat/behavior1k-eval-fixes` @ `48baf59` — run with `--dev` so the container
uses it); model server = `Cosmos3PolicyModelServer` on the remote machine (`ws://10.50.0.175:8000`),
not in this repo.

## Dataflow

```
OmniGibson (Isaac Sim 6.0.1, Docker, this machine)          remote server (10.50.0.175:8000)
┌───────────────────────────────────────────────┐            ┌────────────────────────────────┐
│ R1Pro robot in scene                          │            │ Cosmos3PolicyModelServer       │
│  render: head 720², wrists 480² RGB ─┐        │            │  Cosmos3-Edge checkpoint,      │
│  instruction: "turning on radio"     ├─► obs ─┼─WS/msgpack►│  fine-tuned on                 │
│  proprio: per server HELLO ─────────┘         │            │  2026-challenge-demos          │
│                                               │            │                                │
│ env.step(action) ◄── 23-D joint positions ────┼◄───────────│  chunked action prediction,    │
│  → success predicate / step cap               │            │  buffer serves 1 action/step   │
└───────────────────────────────────────────────┘            └────────────────────────────────┘
```

One observation → one 23-D action per environment step, request-response, until the task's
success predicate fires or `max_steps` is hit. Measured ~0.7–1.6 steps/s wall.

## Input perceptions (cameras)

Three RGB cameras, rendered fresh each step (`n_render_iterations=1`), sent every step:

| Obs key | OmniGibson sensor | Resolution | FOV |
|---|---|---|---|
| `head` | `robot_r1:zed_link:Camera:0` | 720×720 | horizontal_aperture 40.0 → ~99° HFOV |
| `left_wrist` | `robot_r1:left_realsense_link:Camera:0` | 480×480 | default aperture (~63° HFOV) |
| `right_wrist` | `robot_r1:right_realsense_link:Camera:0` | 480×480 | default aperture (~63° HFOV) |

- Format on the wire: HWC uint8 RGB (OmniGibson renders RGBA; the benchmark drops alpha).
  No resizing, cropping, or compression client-side — the server receives raw render pixels.
- These render settings are the **demo-parity** configuration (`demo_parity_sensors: true`,
  the benchmark default): identical to `replay_obs.py`, which produced the
  `2026-challenge-demos` the checkpoint was fine-tuned on. The stack's own `r1pro.yaml` eval
  defaults (all cameras 1080² at ~63°) are overridden — they are a visual domain the policy
  never saw and empirically drop it to 0%.
- The episode mp4 (head full-height left, wrists stacked right) is a recording artifact only —
  the server never sees the composite.

## Instruction (language)

- Field `task_description`, sent with every observation.
- Value: the task name with underscores replaced by spaces — e.g. `turning_on_radio` →
  `"turning on radio"`. Nothing else: no BDDL goal text, no scene description, no prompt
  template client-side (any prompting/tokenization is the server's business).

## Proprioception

**Server-controlled since 2026-08-18** — configs no longer hard-code `send_proprio`; the
orchestrator auto-adopts the server HELLO's `observation_params` (the orchestrator only merges
keys the config leaves unset, so a hard-coded `false` would silently override a
state-conditioned server — that's why the key was removed from all configs). Vision-only
checkpoints omit the key (proprio off); the `behavior1k_edge_state` post-train
(cosmos-framework `feat/behavior1k-edge-posttrain`) declares `send_proprio: true` and receives
proprio every step.

With `send_proprio: true` the benchmark forwards the robot's proprio
vector (`robot_r1::proprio`, float32) as obs field `states`. The robot is configured with the
full R1Pro proprio set (`PROPRIOCEPTION_INDICES["R1Pro"]`, 61-D):

| Slice | Field | Slice | Field |
|---|---|---|---|
| 0:3 | base_qvel | 28:35 | arm_right_qpos |
| 3:10 | arm_left_qpos | 35:42 | arm_right_qvel |
| 10:17 | arm_left_qvel | 42:45 | eef_right_pos |
| 17:20 | eef_left_pos | 45:49 | eef_right_quat |
| 20:24 | eef_left_quat | 49:51 | gripper_right_qpos |
| 24:26 | gripper_left_qpos | 51:53 | gripper_right_qvel |
| 26:28 | gripper_left_qvel | 53:57 | trunk_qpos |
| | | 57:61 | trunk_qvel |

If proprio is ever turned on, the server must consume exactly this layout (and normalization
becomes a new train/eval parity surface — the demos' proprio stats would apply).

## Action interface

- **23-D absolute joint positions** (`joint_positions_r1pro`), one vector per step, layout
  matching `ACTION_QPOS_INDICES["R1Pro"]`:

  ```
  base[0:3]  torso[3:7]  left_arm[7:14]  left_gripper[14:15]  right_arm[15:22]  right_gripper[22:23]
  ```

- The benchmark validates dimensionality only and passes the vector straight to
  `env.step()` — no clipping, remapping, or smoothing client-side. The base entries drive a
  velocity-controlled holonomic base (hence the pinned 250 kg base mass, below); arms/torso/
  grippers are absolute position targets.

## Inference structure

Client↔server protocol (harness WebSocket + msgpack):

1. **HELLO / spec negotiation** — at connect, benchmark and server exchange specs. The
   negotiated contract is recorded in every run's aggregate under `server_info`. Current
   server declares: action `joints` 23-D `joint_positions_r1pro`; observations image (RGB HWC
   uint8) + language. Server class: `Cosmos3PolicyModelServer`.
2. **EPISODE_START** — sent per episode with session/episode ids (also carries the recording
   DB handle; unused by this server). Servers reset per-episode state here — in particular the
   action-chunk buffer.
3. **Step loop** — `obs → action`, strictly request-response (`mode: sync`; the env blocks on
   the server every step, so server latency stretches wall time but never skips sim steps —
   there is no real-time constraint).

Server-side (structure per the harness `PredictModelServer` pattern; exact hyperparameters
live in the server code on the remote machine, not in this repo):

- The policy predicts an **action chunk** (N future actions) per forward pass; the server's
  chunk buffer returns one action per incoming observation and only runs the model again when
  the buffer empties. Net effect: **open-loop replay within a chunk, closed-loop across
  chunks** — observations arriving mid-chunk do not influence actions until the next model
  call. (The cosmos-policy convention elsewhere in this project is chunk size 16 with
  `action_ensemble: "newest"`; confirm on the server for the BEHAVIOR checkpoint.)
- Checkpoint: Cosmos3-Edge, fine-tuned on `2026-challenge-demos`. Any image preprocessing
  (resize to model resolution, normalization) and instruction encoding happen inside the
  server; the client contract is raw pixels + plain-text instruction.

## Environment conditions the policy is evaluated under

These are the current settings, chosen to match demo-collection conditions (the checkpoint's
training distribution):

| Condition | Current value | Where |
|---|---|---|
| Camera render | parity settings (table above) | `demo_parity_sensors: true` (benchmark default) |
| Task instance | **train** split (`task_instance_mode: train`) — initial object layouts the demos were recorded on. Instance id per config (parity test: instance 1 = demo ep 0 of turning_on_radio; 6-task sweep: instance 0) | config `params` |
| Base mass | `base_footprint_link.mass = 250.0`, pinned after env build (velocity-controlled base drifts otherwise) | benchmark |
| Assisted grasping | `GRASP_WINDOW` = stack default 0.3 (`grasp_window: None`) | benchmark |
| Step budget | 3000 for full-budget runs (1.5× the ~1956-step reference demo); sweep configs trade budget for coverage (see config table below) | config `params` |
| Scene load | `partial_scene_load: true` (task-relevant rooms only) | config `params` |
| Sim | OmniGibson v3.9.1 / Isaac Sim 6.0.1, headless, GPU dynamics off, transition rules on | benchmark `_init_og` |

Switching to leaderboard conditions later means `task_instance_mode: public_test` with the
official index→301..340 instance mapping — everything else stays.

## Success and metrics

- An episode ends on **binary success** — the task's BDDL goal predicate satisfied, read from
  `info["done"]["success"]` — or at the step cap. Reward is 0.0 throughout (unused).
- The challenge's primary metric, partial-credit **q_score**
  (`omnigibson.eval.utils.score_utils.compute_final_q_score`), is not wired into the harness;
  binary success under-reports policies that complete sub-goals.
- Per run (dir = `results/<variant>/$RUN_STAMP/`): aggregate JSON (`mean_success`,
  per-episode metrics, full config + negotiated `server_info`), per-episode step jsonl +
  3-camera mp4 (with a `recording:` block), and the recorder sqlite.

## Running it

```bash
cd vla-evaluation-harness
export RUN_STAMP=$(date +%Y%m%d-%H%M%S)
uv run vla-eval run -c ../configs/behavior1k/<config>.yaml \
    --accept-license behavior-dataset-tos --gpus 0 --dev --yes
```

| Config | Scope | max_steps | Video |
|---|---|---|---|
| `smoke.yaml` | 1 task × 1 ep | 300 | no |
| `eval.yaml` / `eval-parity-test.yaml` | 1 task × 1 ep, full budget | 3000 | no / yes |
| `eval-1h.yaml` / `-video` | 6 tasks × 1 ep | 300 | no / yes |
| `eval-4h.yaml` | 6 tasks × 1 ep | 2000 | no |
| `eval-6h-video.yaml` | 6 tasks × 1 ep | 1600 | yes |

Operational notes: `--dev` and `--gpus 0` always; check `http://10.50.0.175:8000/health`
first; `VLA_EVAL_WATCHDOG_TIMEOUT_S=5400` is baked into configs (watchdog is petted only at
episode boundaries); after the aggregate is written the container routinely hangs in Isaac Sim
teardown — `docker rm -f $(docker ps -q --filter name=vla-eval)` is the standard cleanup
(results are already on the host by then).

## Status (2026-08-18)

**Vision-only checkpoint (2026-08-17):** 0/1 on full-budget `turning_on_radio` (policy
navigates directly to the radio and works at it — in-distribution behavior — but never
satisfies the predicate) and 0/6 on the six-task sweep at 1600 steps (all full-cap). Run dirs:
`results/behavior1k-parity-test/…` and `results/behavior1k-6h-video/20260817-152847/`.

**State-conditioned checkpoint (2026-08-18):** cosmos-framework
`feat/behavior1k-edge-posttrain` @ `1fb1773` (`behavior1k_edge_state` recipe, server declares
`send_proprio: true`; proprio confirmed sent — `server_info.observation_params` in the
aggregate). Same conditions as above: **0/6** on the six-task sweep at 1600 steps, all
episodes full-cap. Smoke: `results/behavior1k/20260818-075012/`; sweep + per-episode video:
`results/behavior1k-6h-video/20260818-082113/`. Binary success still under-reports partial
progress — check the episode mp4s / q_score before concluding no improvement over vision-only.
