# BEHAVIOR-1K client setup report (2026-08-13)

This machine runs the **benchmark client** (OmniGibson/Isaac Sim in Docker, driven by
vla-evaluation-harness). The **cosmos policy model server** runs on a different machine and is
reached over WebSocket. This report records what was prepared, what broke, what was fixed, and
the decisions taken — read it before touching the Docker image or the asset cache.

## Architecture

```
this machine (client)                              other machine (server)
┌─────────────────────────────────────┐            ┌──────────────────────────┐
│ vla-eval run (host CLI)             │            │ cosmos policy server     │
│  └─ Docker: behavior1k image        │  WebSocket │  (PredictModelServer,    │
│      ├─ OmniGibson 3.9.1 /          │ ─msgpack──▶│   port 8000, 0.0.0.0)    │
│      │  Isaac Sim 6.0.1 (sim+render)│            │                          │
│      └─ vla_eval benchmark code     │            └──────────────────────────┘
│ asset cache: ~/.cache/vla-eval/     │
│   assets/behavior1k  (v3.9 data)    │
└─────────────────────────────────────┘
```

## Version decision: 2025 stack vs 2026 stack

The harness's BEHAVIOR-1K feature **officially supports the older 2025 challenge stack**:
BEHAVIOR-1K v3.7.2, **Isaac Sim 4.5.0**, torch 2.6 cu124, B50 task set. Its docs
(`configs/benchmarks/behavior1k/README.md`, `docs/reproductions/behavior1k.md`) explicitly say it
does *not* exercise the 2026 evaluator (v3.9.1, 100 tasks) — tracked upstream as
allenai/vla-evaluation-harness#113.

However, the Docker image present on this machine
(`ghcr.io/allenai/vla-evaluation-harness/behavior1k:latest`, built locally 2026-08-11 from
harness WIP commit `92c165b7b` and a local BEHAVIOR-1K tree) is a **newer 2026-stack build**:

| Component | Harness official (2025) | Local image (what we run) |
|---|---|---|
| BEHAVIOR-1K / OmniGibson | v3.7.2 | **3.9.1** |
| Isaac Sim | 4.5.0 | **6.0.1** |
| torch | 2.6.0 cu124 | **2.11.0** |
| bddl | bddl3 (3.x) | 3.7.0 |
| Task instances | `2025-challenge-task-instances` (B50) | `2026-challenge-task-instances` (100 tasks) |
| gello import path | `gello/robots/sim_robot/` | `joylo/gello/utils/` |
| Harness benchmark code in image | `0.4.1.dev22+ge1ee9adf6` (submodule) | `0.4.1.dev18+g92c165b7b` (WIP, 2026-aware) |

**Decision: stay on the local 2026 image.** Rationale:
- It was built deliberately on this machine from a WIP tree that already extends the harness
  benchmark for v3.9 (dual 2025/2026 asset markers, `download_2026_challenge_task_instances`).
- The official ghcr image cannot be pulled (`denied` — license-gated), so "just use upstream's
  image" is not available; the 2025 path would mean rebuilding from the submodule.
- The 2026 evaluator is the current challenge protocol; results will be comparable going forward.

**Update (same day): submodule switched to the fork.** The WIP work the image was built from
was published as **github.com/acensia/vla-evaluation-harness, branch `feat/behavior1k`**
(tip `ed7d348`, "Parameterize the BEHAVIOR-1K stack versions and support the v3.9+ API").
`.gitmodules` now points the `vla-evaluation-harness` submodule at that fork/branch. Facts:
- `ed7d348` sits directly on upstream `92c165b` — the exact commit the image reports
  (`0.4.1.dev18+g92c165b7b`), and the image's baked-in `benchmark.py` is **byte-identical** to
  `ed7d348`'s. The image and the submodule code now match; no `--dev`, no rebuild.
- The branch is 4 commits behind upstream `main` (`e1ee9ad`, the previous pin). None of the 4
  touch behavior1k or dependencies (no `pyproject.toml`/`uv.lock` delta, so the existing
  `uv sync` env remains valid). `acensia/main` mirrors upstream, including #118's worv-ai
  image-mirror fallback — worth rebasing `feat/behavior1k` onto it eventually.
- The fork's `docs/reproductions/behavior1k.md` documents the matched build combos
  (6.0.1/py3.12 default via `--behavior1k-src` fork checkout; upstream v3.9.1 on Isaac Sim 5.1;
  legacy 4.5.0/v3.7.2) and the runtime dual-API support (`task_instance_mode` param,
  moved import paths, r1pro.yaml robot config, lowercased tro_state keys).

**Falling back to the officially supported 2025 stack remains possible** — nothing was destroyed:

```bash
# 1. Rebuild the 2025 image from the harness submodule (~17 min, 23.5 GB), under its own tag:
cd vla-evaluation-harness && docker/build.sh behavior1k --accept-license behavior1k
# 2. Restore the 2025 assets (root-owned — mutate via container, not host mv):
docker run --rm -v "$HOME/.cache/vla-eval/assets/behavior1k:/d" --entrypoint bash \
  ghcr.io/allenai/vla-evaluation-harness/behavior1k:latest \
  -c 'mv /d/behavior-1k-assets /d/behavior-1k-assets-3.9.0 && mv /d/behavior-1k-assets-3.7.2rc1.bak /d/behavior-1k-assets'
# 3. `2025-challenge-task-instances/` is still in the cache; point the config's docker.image at the new tag.
```

## What was done (chronological)

1. **Submodules initialized**: `vla-evaluation-harness` @ e1ee9ad, `cosmos-policy` @ 18a2acc,
   `thirdparty/BEHAVIOR-1K` @ 78980ee (a v3.9-era tree — matches the image's stack, useful for
   reading `joylo/gello/utils/og_teleop_utils.py` etc. without entering the container).
2. **Harness env synced**: `cd vla-evaluation-harness && uv sync --python 3.11 --all-extras --dev`.
3. **Prerequisites verified**: Docker 29 + nvidia container runtime, RTX 4090 (24 GB),
   323 GB free disk, `uv` present.
4. **Image bug fixed — numba/coverage**: first smoke run died inside the container with
   `AttributeError: module 'coverage.types' has no attribute 'Tracer'` (numba 0.66 requires
   coverage ≥ 7.5; image had 7.4.4, pulled in by isaacsim-kernel; any `import omnigibson` →
   numba import chain died). Fix: `pip install 'coverage>=7.6'` in a container, then
   `docker commit` back to the `:latest` tag.
   - Pitfall: the first commit clobbered the entrypoint (container was started with
     `--entrypoint bash`; `docker commit` snapshots that). Recommitted with
     `--change 'ENTRYPOINT ["conda","run","--no-capture-output","-n","behavior","vla-eval"]'`
     `--change 'CMD ["run","--config","/workspace/configs/behavior1k_eval.yaml"]'`.
   - Original image preserved as tag `behavior1k:pre-coverage-fix-backup` (id `f3722462962a`).
     **Do not delete either tag** — ghcr pull is denied, this image is not recoverable from upstream.
5. **Asset cache upgraded 2025 → 2026**: after the coverage fix, the smoke test failed with
   "tasks not available in installed dataset": the image's `load_available_tasks()` reads
   `2026-challenge-task-instances/metadata/available_tasks.yaml`, but the cache
   (`~/.cache/vla-eval/assets/behavior1k`) held only 2025 data (`behavior-1k-assets` VERSION
   3.7.2rc1). The in-container `_ensure_assets` short-circuits when *either* year's marker dir
   exists, so it would never self-heal. Fix: ran the three OmniGibson downloaders manually inside
   the container with the cache mounted:
   `download_omnigibson_robot_assets(upgrade=True)`, `download_behavior_1k_assets(accept_license=True)`
   (fetches `behavior-1k-assets-3.9.0.zip` from HF `behavior-1k/zipped-datasets`),
   `download_2026_challenge_task_instances()`. Old assets kept at
   `behavior-1k-assets-3.7.2rc1.bak` (33 GB; delete to reclaim once 2026 runs are healthy).
6. **Client config added**: `configs/behavior1k/eval.yaml` (this repo) — smoke-scale
   (turning_on_radio × 1 episode, `action_dim: 23`), `server.url` placeholder for the remote
   server, same Docker env/volume incantations as upstream (VK ICD pin, headless, EULA).
7. **CLAUDE.md updated** with a condensed version of all of the above.

## How to run

```bash
# Client-side smoke (no remote server needed — harness spawns a local echo server,
# boots the sim in Docker, loads the task; ~minutes):
cd vla-evaluation-harness
uv run vla-eval test -c configs/benchmarks/behavior1k/eval.yaml

# Real run against the cosmos server on the other machine:
uv run vla-eval run -c ../configs/behavior1k/eval.yaml \
    --server-url ws://<server-host>:8000 \
    --accept-license behavior-dataset-tos --gpus 0 --yes
```

- Check the server first: `curl -fsS http://<server-host>:8000/health` must return 200
  (the server only listens after weights finish loading).
- `--gpus 0` (single GPU) is required — multi-GPU triggers Isaac Sim "Multiple ICDs" instability.
- First episode includes ~9 min sim + scene boot; budget ~50 min for one full
  `turning_on_radio` episode (upstream measured 2933 s for a 1364-step episode).
- Results land in `results/behavior1k/` (JSON per benchmark; `mean_success` is the headline
  number, but the challenge's primary metric q_score needs
  `omnigibson.learning.utils.score_utils.compute_final_q_score` post-hoc).

## Model server contract (for the cosmos side)

- Robot: **R1Pro**. Action: **23-D absolute joint positions**, layout
  `base[0:3] + torso[3:7] + left_arm[7:14] + left_gripper[14:15] + right_arm[15:22] + right_gripper[22:23]`
  (`ACTION_QPOS_INDICES["R1Pro"]`).
- Observations: head camera 720×720, left/right wrist 480×480, RGB (benchmark drops alpha);
  proprio off by default in our config (`send_proprio: false`).
- Reference zero-action server: `vla-evaluation-harness/src/vla_eval/model_servers/behavior1k_baseline.py`
  (`uv run --script ... --port 8765 --host 0.0.0.0`) — useful to validate the client end-to-end
  before the cosmos server exists.
- No cosmos BEHAVIOR-1K checkpoint exists upstream; post-training (nvidia-cosmos/cosmos-cookbook)
  is expected before results are meaningful. Success floor is 0% (zero-action), demo-replay
  ceiling is 100% on `turning_on_radio`.

## Troubleshooting notes (all hit during this setup)

| Symptom | Cause / fix |
|---|---|
| `coverage.types` has no attribute `Tracer` | numba 0.66 vs coverage 7.4.4 in image — fixed via docker commit (see above); recurs if image is rebuilt from the same Dockerfile without a coverage pin |
| `bash: run: No such file or directory` | Image entrypoint clobbered by a `docker commit` from an `--entrypoint`-overridden container — recommit with `--change ENTRYPOINT/CMD/WORKDIR` |
| "tasks not available in installed dataset" | Cache has the wrong challenge-year data for the image's OmniGibson version (2025 vs 2026 marker dirs); `_ensure_assets` won't self-heal if either marker exists |
| `libstdc++.so.6: CXXABI_1.3.15 not found` | Running bare python in the container picks system libstdc++ — set `LD_LIBRARY_PATH=/opt/conda/envs/behavior/lib` (the vla-eval entrypoint path doesn't need this) |
| `Permission denied` editing the asset cache | Cache dirs are root-owned (written by container) — do file ops via `docker run -v $HOME/.cache/vla-eval/assets/behavior1k:/d` |
| ghcr pull `denied` | Image is license-gated upstream; use the local build only, keep the backup tag |
| Segfault in omni.kit.xr at first launch | Two Vulkan ICDs visible — keep `VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json` in docker env (already in configs) |
| `isaacsim-kernel requires websockets==12.0` pip warning | Pre-existing inconsistency in the image env (harness needs newer websockets); harmless |
| `FileNotFoundError: instance N (public_test) not found` | v3.9 splits ship different instance ids per split (train: 0..N; public_test: e.g. 303-320 for turning_on_radio, under `2026-challenge-task-instances/scene_test/public/`). Set `task_instance_mode` to match `task_instance_id`. Note: the fork harness's own `configs/benchmarks/behavior1k/eval.yaml` still has `task_instance_id: 1` with the `public_test` default — fails on v3.9; fix upstream on the fork |

## Status

- [x] Submodules, harness env, prerequisites
- [x] Docker image fixed (coverage) + backup tag
- [x] Client config `configs/behavior1k/eval.yaml` + CLAUDE.md docs
- [x] v3.9 assets in cache — verified: `behavior-1k-assets/VERSION` = 3.9.0 (33 GB),
      robot assets refreshed, `2026-challenge-task-instances/metadata/available_tasks.yaml` present.
- [x] Submodule origin switched to acensia fork @ `feat/behavior1k` (`ed7d348`); image code
      confirmed byte-identical to the branch.
- [x] Client smoke **functionally verified** (2026-08-14, `vla-eval test -c ../configs/behavior1k/eval.yaml`):
      Isaac Sim 6.0.1 boots on driver 595.84, `house_double_floor_lower` loads, `turning_on_radio`
      (train split, instance 1) starts an episode against the built-in echo server (53 WS
      messages), aggregate JSON written. Caveat: the echo episode itself errors after ~50 steps
      (garbage actions) — full-episode proof comes from the baseline run below.
      **Caveat — the harness still reports ✗ "docker timeout"**: the container hangs in Isaac Sim
      teardown *after* writing results and never exits, so the smoke framework can't see success.
      Known issue to fix on the fork (see below). Boot timing on this machine: kit "app ready"
      ~71 s cold / ~8 s warm; scene+task load ~3 min; total ~5 min per container.
- [x] **End-to-end vs zero-action baseline server — PASSED** (2026-08-14, manual-container mode,
      `configs/behavior1k/smoke.yaml`, 300-step cap): full episode ran against
      `Behavior1KBaselineModelServer` on the host, clean termination at the step cap,
      aggregate JSON written (`mean_success: 0.0` = expected zero-action floor). The HELLO
      exchange recorded the negotiated contract: action `joints` 23-D `joint_positions_r1pro`;
      observations `head`/`left_wrist`/`right_wrist` RGB HWC uint8 + `language`.
      Measured throughput ~0.5–1 step/s → ~35 min per 2000-step episode, ~85 min at the
      official 5000-step cap. **The benchmark client is ready for a real model server.**
- [ ] Real run against remote model server (blocked on server machine)

## Known issues to fix on the fork (found 2026-08-14)

1. **Isaac Sim 6.0.1 teardown hang**: the benchmark container finishes its episodes, writes the
   aggregate, then hangs in kit shutdown indefinitely (`--/app/fastShutdown=True` notwithstanding —
   plausibly the same R590-era driver/shutdown pathology the fork docs mention). Consequences:
   `vla-eval test` always reports "docker timeout" even on success, and a real `vla-eval run`
   would stall at the very end (results are already safe on disk in `output_dir` by then; the
   1200 s watchdog eventually fires). Candidate fix: `os._exit(0)` (or SIGKILL self) in the
   container entry after the recorder flush + inline merge, skipping kit teardown entirely.
2. **Timed-out smoke containers leak**: on the timeout path `vla-eval test` neither stops the
   container (found one alive 13 min later holding 11.5 GB VRAM, degrading the next run) nor
   refreshes `results/smoke-logs/<name>.log` (it keeps the previous run's log, which misleads
   debugging). `docker stop` + log rewrite belong on that path.
3. **Fork's own smoke config is v3.9-incompatible**: `configs/benchmarks/behavior1k/eval.yaml`
   still has `task_instance_id: 1` with the `public_test` default → `FileNotFoundError` (instance
   1 is train-split-only; public_test ships 303-320 for turning_on_radio).
4. **Progress watchdog kills any episode longer than 1200 s** (the worst one — found 2026-08-14
   via a real zero-action episode): `watchdog.pet()` is called only at episode boundaries
   (`orchestrator.py:319`), and on timeout the watchdog `os._exit()`s the process mid-episode.
   BEHAVIOR-1K steps at ~1 Hz on this machine (952 server round-trips in ~16 min measured;
   upstream's demo replay implies the same), so every full-length episode (2000–5000 steps
   ≈ 33–80 min) is killed at ~950 steps — docker and no-docker paths alike. The earlier echo
   smoke runs dodged it only because their episodes errored out after ~50 steps.
   **Workaround**: `VLA_EVAL_WATCHDOG_TIMEOUT_S=5400` (env var, read in `cli/main.py:416`) —
   now baked into `configs/behavior1k/eval.yaml` docker env. **Proper fix on the fork**: pet the
   watchdog per step (e.g. in the sync runner loop), not per episode.

## No-docker / manual-container verification (2026-08-14)

"True" `--no-docker` (native host) was assessed and rejected: `vla-eval run --no-docker` simply
runs the benchmark in the current Python env, which for BEHAVIOR-1K means natively installing
the whole Isaac Sim 6.0.1 + OmniGibson fork stack (~20 GB, matched-combo constraints) for no
runtime gain — sim boot and CPU physics dominate identically either way.

The useful variant is **manual-container mode** — run the image yourself and invoke the
in-container entrypoint directly, with the zero-action baseline server on the host:

```bash
# host: real 23-D R1Pro zero-action server (protocol-identical to a future cosmos server)
uv run --script src/vla_eval/model_servers/behavior1k_baseline.py --port 8765 --host 0.0.0.0 &

docker run --name b1k-manual --network host --gpus '"device=0"' \
  -e NVIDIA_DRIVER_CAPABILITIES=all -e OMNIGIBSON_HEADLESS=1 -e OMNI_KIT_ACCEPT_EULA=YES \
  -e VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
  -e VLA_EVAL_WATCHDOG_TIMEOUT_S=5400 \
  -v "$HOME/.cache/vla-eval/assets/behavior1k:/app/BEHAVIOR-1K/datasets" \
  -v <repo>/configs/behavior1k:/configs:ro -v <repo>/results-nodocker:/workspace/results \
  ghcr.io/allenai/vla-evaluation-harness/behavior1k:latest \
  run --no-docker --config /configs/eval.yaml --server-url ws://127.0.0.1:8765 \
  --accept-license behavior-dataset-tos --yes
```

This bypasses the smoke framework's timeout/verdict problems entirely (results stream to the
host mount; a teardown hang is just a manual `docker stop` afterwards) and keeps a long-lived
container warm for repeat runs. It is how the watchdog bug above was isolated.
