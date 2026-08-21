# behavior-cosmos

Serve the NVIDIA **Cosmos Policy** model (NVlabs/cosmos-policy, "cosmos3 policy") behind the
**vla-evaluation-harness** model-server interface, so it can be evaluated on the harness's
benchmarks (LIBERO first; BEHAVIOR-1K is the eventual target implied by the project name).

## Layout

```
behavior-cosmos/
├── vla-evaluation-harness/   # submodule: github.com/acensia/vla-evaluation-harness (fork), branch feat/behavior1k
├── cosmos-policy/            # submodule: github.com/NVlabs/cosmos-policy
├── servers/cosmos_policy.py  # PEP 723 uv-script model server (PredictModelServer subclass)
├── configs/cosmos_policy/    # server config YAMLs (libero.yaml so far)
├── configs/behavior1k/       # benchmark client configs (eval.yaml — remote-server run)
├── thirdparty/BEHAVIOR-1K/   # submodule: github.com/StanfordVL/BEHAVIOR-1K
└── CLAUDE.md
```

## BEHAVIOR-1K client (this machine runs the benchmark; server runs remotely)

Docs: `docs/behavior1k-client.md` (machine setup, image/asset surgery) and
`docs/behavior1k-cosmos3-evaluation.md` (pipeline spec: camera/instruction/proprio inputs,
action interface, inference structure, current eval conditions and numbers).

The harness submodule checkout is **acensia/vla-evaluation-harness, branch
`feat/behavior1k-eval-fixes` @ `48baf59`** (2026-08-17 merge of `2423281` demo-parity
rendering/physics/instance fixes + `8a6ce35` og.clear + `4c2ca03` 3-camera video, all on top of
`ed7d348` "Parameterize the BEHAVIOR-1K stack versions and support the v3.9+ API") — the
user's fork adding v3.9/Isaac Sim 6.0.1 support. Based on upstream `92c165b`, 4 commits behind
upstream/main `e1ee9ad`; `acensia/main` mirrors upstream (incl. #118 worv-ai image-mirror
fallback). See the fork's `docs/reproductions/behavior1k.md` for the Isaac Sim / Python /
torch / BEHAVIOR-1K matched-combo table and `--behavior1k-src` build flow.

The local Docker image `ghcr.io/allenai/vla-evaluation-harness/behavior1k:latest` is a
**locally-built v3.9.1 / 2026-challenge stack** (Isaac Sim 6.0.1, torch 2.11); its baked-in
`benchmark.py` matches `ed7d348`, but the submodule has moved on (`8a6ce35` og.clear() between
task switches — without it every task after the first dies with "Simulator must be stopped
before loading scene!"; `4c2ca03` 3-camera composite episode video) — **always run with
`--dev`** so the container uses local `src/`. ghcr pull is
denied (license-gated) — do not delete this image; backup tag `behavior1k:pre-coverage-fix-backup`.
Two client-side fixes were applied (2026-08-13):

1. Image had numba 0.66 + coverage 7.4.4 (`coverage.types.Tracer` missing → omnigibson import
   died). Fixed by `pip install 'coverage>=7.6'` + `docker commit` (entrypoint restored manually —
   plain `docker commit` after `--entrypoint bash` clobbers it).
2. Asset cache `~/.cache/vla-eval/assets/behavior1k` held 2025 data (behavior-1k-assets 3.7.2rc1).
   v3.9.1 needs behavior-1k-assets 3.9.0 + `2026-challenge-task-instances/metadata/available_tasks.yaml`.
   Old assets kept at `behavior-1k-assets-3.7.2rc1.bak` (33G — delete to reclaim). Cache dirs are
   root-owned (written by container); mutate them via `docker run -v ...` not host mv.
   In-container python needs `LD_LIBRARY_PATH=/opt/conda/envs/behavior/lib` (libstdc++ CXXABI clash).

Client run (benchmark here, cosmos server on the other machine, port 8000 reachable):

```bash
cd vla-evaluation-harness
uv run vla-eval run -c ../configs/behavior1k/eval.yaml \
    --server-url ws://<server-host>:8000 \
    --accept-license behavior-dataset-tos --gpus 0 --yes
```

Server contract: R1Pro, 23-D absolute joint positions
(`base[0:3]+torso[3:7]+left_arm[7:14]+left_grip[14:15]+right_arm[15:22]+right_grip[22:23]`),
cameras head 720² + wrists 480² RGB. No cosmos BEHAVIOR checkpoint exists yet (post-training needed).

Decision: the server lives **out-of-tree** (here, not inside the harness submodule), with the
uv-script header pointing at both submodules via relative `path` sources. Move it in-tree on a
harness fork only if upstreaming to allenai later. Another standalone harness checkout exists at
`~/vla-evaluation-harness` — ignore it; this repo's submodule is authoritative for this project.

## How the pieces fit

- The harness spawns the server via `uv run servers/cosmos_policy.py` (config `script:` path
  resolves against **CWD** — run `vla-eval` from this repo root) and talks WebSocket+msgpack.
  See `vla-evaluation-harness/CLAUDE.md` and `CONTRIBUTING.md` ("Adding a Model Server").
- `CosmosPolicyModelServer` subclasses `PredictModelServer` with `chunk_size=16`; cosmos returns
  16-step action chunks, the harness chunk buffer serves one action per step (open-loop replay,
  matching cosmos's own `num_open_loop_steps=16`).
- Model loading uses `cosmos_policy.experiments.robot.cosmos_utils`:
  `get_model`, `load_dataset_stats`, `init_t5_text_embeddings_cache`, `get_action`.
  `PolicyEvalConfig` can't be imported (it lives in `run_libero_eval.py`, which imports the
  LIBERO simulator), so `servers/cosmos_policy.py` has a local `_CosmosCfg` mirror — keep its
  defaults in sync with `run_libero_eval.PolicyEvalConfig` if the submodule is bumped.

## Critical mapping details (LIBERO) — verify before trusting results

1. **Image flip**: harness `preprocess_libero_image` flips both axes (`img[::-1, ::-1]`);
   cosmos `get_libero_image` flips vertically only (`np.flipud`). Server undoes the horizontal
   flip (`img[:, ::-1]`, `unflip_horizontal: true`). If eval scores are near-zero, check this first.
2. **Proprio**: harness sends 8-D `[eef_pos(3), axis_angle(3), gripper_qpos(2)]`; cosmos expects
   9-D `[gripper_qpos(2), eef_pos(3), eef_quat_xyzw(4)]`. Server converts axis-angle→quat.
   Risk: harness canonicalizes quat sign (w≥0, `vla_eval/rotation.py:quat_to_axisangle`) while
   robosuite's raw quat may have either sign; cosmos normalizes proprio with dataset stats, so a
   sign flip could shift inputs. The harness LIBERO benchmark has a `quat_no_antipodal` option —
   compare a few episodes against cosmos's native eval (`run_libero_eval.py`) if success rates lag.
3. **Actions**: cosmos outputs unnormalized native LIBERO actions
   `[dxyz(3), axis-angle delta(3), gripper]`, gripper −1=open/+1=close → passthrough, no inversion
   (unlike groot which needs `invert_gripper`). Declared spec: `POSITION_DELTA / ROTATION_AA /
   GRIPPER_CLOSE_POS`.
4. **T5 embeddings**: instruction embeddings come from the checkpoint's pickle cache. Harness task
   descriptions (`task["name"]`) must match cosmos's instruction strings; a cache miss triggers an
   on-the-fly T5 encode (big download, slow first step). Warmup uses the first cached key.
5. **Resolution/JPEG**: benchmark sends 256px; cosmos resizes to 224 + JPEG-compresses inside
   `get_action` (`use_jpeg_compression=True`, `trained_with_image_aug=True`) — don't pre-resize.

## Commands

```bash
# Smoke-test the server (loads model — needs GPU + HF access):
cd vla-evaluation-harness && uv sync --python 3.11 --all-extras --dev   # once
uv run vla-eval test -c ../configs/cosmos_policy/libero.yaml            # from harness dir; or use full paths
# Real eval (from repo root so script: resolves):
#   vla-eval run with a LIBERO benchmark config + this server config; 1 episode first.
```

## Status / next steps

- [x] Repo + submodules (harness @ e1ee9ad v0.3.0-36, cosmos-policy @ 18a2acc main)
- [x] Server scaffold + LIBERO config — **not yet run**; first run will surface uv dependency
      resolution issues (cosmos-policy `cu128` extra, flash-attn no-build-isolation, torch 2.7 cu128)
- [ ] First inference smoke test (`vla-eval test`), fix env/dep fallout
- [ ] 1-episode LIBERO run, then compare success rate vs cosmos native eval (seeds 195/196/197,
      LIBERO-10: paper numbers in cosmos-policy/LIBERO.md)
- [ ] RoboCasa config (needs `secondary_image` — third camera; see `get_action`'s robocasa branch)
- [ ] BEHAVIOR-1K: client side prepared on this machine (see "BEHAVIOR-1K client" above) —
      submodules initialized, harness env synced, image fixed, v3.9 assets fetched,
      `configs/behavior1k/eval.yaml` added. Server side: no cosmos BEHAVIOR checkpoint exists —
      likely requires post-training (see nvidia-cosmos/cosmos-cookbook) before serving is
      meaningful; harness `behavior1k_baseline.py` (zero-action) is the server smoke reference.
