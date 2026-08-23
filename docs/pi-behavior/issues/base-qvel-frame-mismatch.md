# Issue: '26 harness ↔ '25 data — base_qvel frame mismatch

**Status**: confirmed (code + live logs), server-side fix ready, **waiting on runner side to send base yaw**
**Date**: 2026-08-23 · **Affects**: π0.5 b1k-solution serving (`servers/pi_behavior_server.py`); any 2025-trained policy evaluated on a v3.9+ harness
**Owner**: serving team (wrapper) + runner team (harness must send yaw)

## Summary

The π0.5 solution model was trained on 2025 BEHAVIOR-1K data, where the proprio
`base_qvel` is the raw holonomic virtual-joint velocity — i.e. expressed in the
**odom/world frame**. The 2026 harness runs OmniGibson v3.9+, which rotates
`base_qvel` into the **robot frame** before exposing it. The wrapper forwards the
61-D vector verbatim, so the model receives base velocity feedback rotated by the
robot's world yaw relative to its training convention. This is *not* a dimension
mapping bug — indices are correct — it is a 3-D reference-frame (axis) mismatch
on dims `[0:2]` (vx, vy); wz is frame-invariant.

The **action side is unaffected**: the holonomic base velocity command is
interpreted in the robot's local frame in *both* versions (controller code is
byte-identical), and live logs confirm commands track measured qvel regardless
of accumulated yaw.

## Evidence

### Code (both trees inspected side by side)

2025 tree (what the model trained/eval'd on) — `thirdparty/behavior-1k-solution/BEHAVIOR-1K`:

- `OmniGibson/omnigibson/robots/locomotion_robot.py:47` —
  `dic["base_qvel"] = joint_velocities[self.base_control_idx]`: raw virtual-joint
  qvel, **no rotation** → odom/world frame.
- `OmniGibson/omnigibson/controllers/holonomic_base_joint_controller.py:12` —
  "commands are ALWAYS … defined in the robot's local frame"; the velocity branch of
  `_update_goal` rotates base→canonical. **Action = robot frame** (so even the 2025
  training data has obs and action in *different* base frames).

v3.9+ (what the harness sends) — upstream `StanfordVL/BEHAVIOR-1K@main`, fix commit `26f2c7ef7`:

- `OmniGibson/omnigibson/robots/robot.py` `_get_base_qvel_for_proprioception()` —
  rotates by base world yaw into the **robot frame**
  (`[c·vx + s·vy, −s·vx + c·vy, wz]`). Controller unchanged.
- Smoking gun: upstream ships `OmniGibson/scripts/learning/update_lerobot_base_qvel.py`,
  a repair script "for LeRobot datasets generated … **before** holonomic base_qvel was
  recorded in the robot base frame" — upstream itself treats the 2025 convention as the
  old/broken one, and its correspondence check is `action[t] ≈ base_qvel[t+1]` (same
  frame after the fix).
- The 61-D `PROPRIOCEPTION_INDICES["R1Pro"]` vector contains **no yaw**
  (`eval_utils.py:117-136`; no `base_qpos`/`base_qpos_sin`/`base_qpos_cos` entries), so
  the wrapper cannot undo the rotation on its own → the harness must send yaw.

### Live logs (job 174759 B50 sweep, 132k predicts / 44 episodes)

- cmd(t) ↔ measured qvel(t+1) vx correlation while moving: **0.76 at |yaw|<30° vs 0.72
  at |yaw|>90°** — no degradation with yaw ⇒ the harness really is sending robot-frame
  qvel (matching the command frame). Had it been odom-frame, correlation would collapse
  at large yaw.
- Exposure is large: per-episode integrated yaw reaches ±5.4 rad, and nearly all base
  translation happens at |yaw|>30° from episode start (7–59 % of all steps per episode).
  Integrated yaw is relative to episode start; the world-frame initial yaw adds an
  unknown constant offset, so true exposure is at least this.

## Impact

The model's base-velocity feedback channel (256-D dims `[253:256]`) is rotated by an
episode-varying angle relative to training. Execution is healthy (the loop is
self-consistent — arguably *more* consistent than training, where obs and action frames
disagreed), so this is a distribution shift on one input channel, not a control bug.
Sensitivity of the solution model to this channel is unknown.

## Fix — extended state contract (server side READY)

The wrapper now accepts a **63-D state**: the 61-D R1Pro vector with
`[sin(base_yaw), cos(base_yaw)]` appended (base world yaw = the holonomic `rz` virtual
joint; v3.9 exposes it as `base_qpos_sin`/`base_qpos_cos`, take the rz component).

- 63-D received → wrapper restores the 2025 convention before the 256-D repack:
  `odom_vx = c·vx − s·vy`, `odom_vy = s·vx + c·vy` (exact inverse of
  `holonomic_base_qvel_to_robot_frame`; verified by 1000-case round-trip test).
  Implemented in `_unrotate_base_qvel` / `_model_frame_state`
  (`servers/pi_behavior_server.py`).
- 61-D received → unchanged passthrough (robot frame, mismatch persists), logged as
  `base_qvel_frame: "robot_as_received"`.
- A/B knob: `zero_base_qvel: true` config arg zeroes dims `[0:3]` (model sees no base
  velocity) — cheap test of the channel's sensitivity. Recorded in provenance.
- Every predict I/O-log row now records `base_yaw_sincos` and the `base_qvel_frame`
  actually used (`odom_unrotated` / `robot_as_received` / `zeroed`), so any result can
  be attributed to its frame policy after the fact.

## Action items

- [x] Wrapper: 63-D contract + unrotation + `zero_base_qvel` + logging (this repo)
- [ ] **Runner team**: benchmark sends `states` = 61-D ++ `[sin(yaw), cos(yaw)]`
      (v3.9 proprio dict already computes `base_qpos_sin/cos`; append the rz entries)
- [ ] Optional A/B: one E1 run each of `robot_as_received` vs `odom_unrotated` vs
      `zeroed` on a base-heavy task (e.g. `hiding_Easter_eggs`, 78 % base motion)
