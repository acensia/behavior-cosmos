# Runner team — B50 simulation on Isaac Sim 6.0 (vla-eval behavior1k benchmark)

Audience: whoever runs the **simulation/benchmark** side. See [README.md](README.md) for
the overall plan and [serving.md](serving.md) for the model side.

> **The runner machine already exists and is mostly prepared.** The RTX 4090 client box
> was set up on 2026-08-13/14 — see this repo's branch **`feat/behavior1k-4090`**, commit
> `fac8799`, and especially its **`docs/behavior1k-client.md`** (setup report, image
> surgery history, troubleshooting table). This doc lists only the **delta** needed for
> the π0.5 eval; the appendix covers from-scratch setup for any additional machine.

## What the 4090 box already has (per `docs/behavior1k-client.md`)

| Item | State |
|---|---|
| Docker image | local `ghcr.io/allenai/vla-evaluation-harness/behavior1k:latest` — **Isaac Sim 6.0.1 / OmniGibson 3.9.1 / 2026 stack**, built 2026-08-11 from a local 6.0.1-capable BEHAVIOR-1K tree; benchmark code byte-identical to harness `ed7d348`. Patched in place (`coverage>=7.6` via `docker commit`); backup tag `behavior1k:pre-coverage-fix-backup`. **ghcr pull is denied — never delete these tags.** |
| Assets | `~/.cache/vla-eval/assets/behavior1k`: `behavior-1k-assets` 3.9.0 (33 GB) + `2026-challenge-task-instances` (100 tasks). 2025 assets kept as `.bak`. |
| Harness | submodule → `acensia/vla-evaluation-harness@feat/behavior1k`, env synced |
| Client config | `configs/behavior1k/eval.yaml` (smoke-scale, `turning_on_radio`, train instance 1) |
| Smoke | **functionally verified** on driver 595.84: sim boots, episode runs vs echo server, aggregate JSON written. Boot ~5 min/container warm. |

Known issues already on record there (still open on the fork): Isaac 6.0.1 **teardown
hang** (results are safely on disk before it; the 1200 s watchdog fires; `vla-eval test`
misreports "docker timeout" even on success), timed-out smoke **containers leak** (stop
them or they hold ~11.5 GB VRAM), and **instance-id ↔ split pairing** (train ships ids
0..N; public_test ships e.g. 303–320 for `turning_on_radio` — mismatch = FileNotFoundError).

## Delta for the π0.5 eval

### 1. Sync branches

Reconcile `feat/behavior1k-4090` with `main` (this plan lives on `main` under
`docs/pi-behavior/`; the client config + setup report live on the 4090 branch). A merge
is the intended end state; until then, cherry-pick what you need.

### 2. Refresh the image to harness `2423281` (recommended)

The image predates one harness commit: `2423281` "behavior1k: demo-parity rendering,
physics, and instance selection" (benchmark.py +32 lines — the `grasp_window` /
`demo_parity_sensors` params). The benchmark code is **baked into the image**, so the
running container does not pick up submodule updates.

- **Option A (preferred)**: rebuild from the fork tip with the same local BEHAVIOR-1K
  tree the 2026-08-11 build used (it lives on the 4090 box):
  `docker/build.sh behavior1k --accept-license behavior1k --behavior1k-src <local tree>`.
  Re-apply the `coverage>=7.6` fix (it recurs on rebuild — pin it or re-commit), tag the
  old image before overwriting, and re-run the client smoke.
- **Option B**: keep the current image for the first π episodes — valid results, but then
  evaluate the cosmos SFT against the *same* image before comparing numbers. Whichever
  image runs, run it for **both** models.

### 3. Config for the π server

Start from the branch's `configs/behavior1k/eval.yaml`; three changes:

```yaml
server:
  url: "ws://<PI-SERVER-HOST>:8000"    # from the server team; SSH-tunnel if not routable
...
      send_proprio: true               # REQUIRED — the π model consumes the 61-D proprio
      max_steps: 3000                  # align with the cosmos eval budget (1.5× demo length)
```

Everything else (docker env/volumes, `task_instance_id: 1` + `task_instance_mode: train`,
`action_dim: 23`) stays — that instance/mode pair is the demo-parity setting the cosmos
eval uses, i.e. the apples-to-apples comparison.

### 4. Run

```bash
# Optional dry run of the full loop without the server team:
uv run --script src/vla_eval/model_servers/behavior1k_baseline.py --port 8765 --host 0.0.0.0 &
# (point a copy of the config at ws://localhost:8765)

# E1 — real episode against the π server:
cd vla-evaluation-harness
uv run vla-eval run -c ../configs/behavior1k/eval.yaml \
    --server-url ws://<pi-server-host>:8000 \
    --accept-license behavior-dataset-tos --gpus 0 --yes
```

`--gpus 0` (single GPU) is required — multi-GPU triggers Isaac Sim "Multiple ICDs"
instability. Budget ~50 min for one full `turning_on_radio` episode (~5 min boot + up to
3000 steps). If the run stalls after "results written", that's the known teardown hang —
the JSON in `output_dir` is already valid.

### 5. Scale to B50 (E2)

- Widen `tasks:` (drop the key entirely = all 50 B50 names) and raise `episodes_per_task`.
- Challenge-protocol instances: `task_instance_mode: public_test` with **per-task**
  public ids (v3.9 splits ship different id ranges per task — 303–320 for
  `turning_on_radio`; read each task's ids from
  `2026-challenge-task-instances/scene_test/public/` in the asset cache before writing
  the sweep config).
- The model server must be in multi-task mode (all 4 checkpoints +
  `task_checkpoint_mapping.json`, serving.md §3/§5) — with only `checkpoint_1` staged,
  just its 20 tasks answer meaningfully.
- 50 tasks × 10 instances ≈ 500 episodes ≈ multi-day on one 4090. Use the harness
  sharding (`scripts/run_sharded.sh` + `vla-eval merge`) if more GPUs/machines appear;
  start with `episodes_per_task: 1` on default instances (~1–2 GPU-days) for a first
  sweep.
- Headline metric: `mean_success` from the aggregate JSON; the challenge's q-score needs
  `omnigibson.learning.utils.score_utils.compute_final_q_score` post-hoc.

## Sanity flags for the first joint episode (E1)

- Robot frozen / actions rejected → action-spec mismatch: benchmark `action_dim: 23` and
  the server HELLO must agree (`joints/23/joint_positions_r1pro`).
- Base drives mirrored/rotated → the 2025↔2026 base-qvel frame change; report to the
  server team (their proprio repack has a marked suspect entry).
- Arms move but ignore the task → likely wrong task-id mapping server-side (model
  conditioned on the wrong task embedding).

---

## Appendix — from-scratch setup (only for a NEW machine)

Host: NVIDIA RTX GPU (8 GB+ VRAM floor, 24 GB comfortable), Docker + NVIDIA Container
Toolkit, ~25 GB image + ~35 GiB asset cache, network route to the model server. Driver
rule: 595.x drivers run only the Isaac 6.0.1 combo (4.5/5.1 segfault on them); R580
drivers run all combos.

```bash
git clone -b feat/behavior1k https://github.com/acensia/vla-evaluation-harness
cd vla-evaluation-harness && uv sync --python 3.11 --all-extras --dev
```

Image combos (`docker/Dockerfile.behavior1k`; details in the harness's
`docs/reproductions/behavior1k.md`):

| combo | Isaac Sim | Python | BEHAVIOR-1K source |
|---|---|---|---|
| default (our target) | 6.0.1.0 | 3.12 | 6.0.1-capable tree via `--behavior1k-src` — **copy it from the 4090 box**; stock releases whitelist only 5.1.0 |
| upstream v3.9.x | 5.1.0.0 | 3.11 | `v3.9.1`, auto-cloned |
| legacy 2025 | 4.5.0.0 | 3.10.14 | `v3.7.2`, auto-cloned |

```bash
docker/build.sh behavior1k --accept-license behavior1k --behavior1k-src /path/to/BEHAVIOR-1K-6.0.1
```

Known rebuild pitfall: `coverage>=7.6` must be pinned or patched post-build (numba 0.66
inside the image breaks on 7.4.4). Assets download on first run into
`~/.cache/vla-eval/assets/behavior1k` (override `VLA_EVAL_ASSETS_CACHE`); pass
`--accept-license behavior-dataset-tos`. Then follow the delta steps above.
