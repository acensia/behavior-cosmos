# Evaluating the π0.5 BEHAVIOR-1K solution on vla-eval (B50, Isaac Sim 6.0)

**Goal**: evaluate [IliaLarchenko/behavior-1k-solution](https://github.com/IliaLarchenko/behavior-1k-solution)
— the 1st-place solution of the 2025 BEHAVIOR Challenge (modified π0.5, 26% success on the
50-task set) — behind the vla-evaluation-harness model-server interface, against the
harness's `behavior1k` benchmark (B50 tasks) running on the Isaac Sim 6.0 stack.
This gives a strong fine-tuned π baseline next to our Cosmos 3 Edge SFT.

## Architecture / division of work

The harness decouples model and simulation entirely: they talk WebSocket + msgpack and
can run on different machines.

```
┌─ SERVER TEAM (GPU box A) ────────────────┐      ┌─ RUNNER TEAM (GPU box B) ──────────────┐
│ behavior-1k-solution policy server       │      │ vla-eval benchmark container (Docker)  │
│  (JAX π0.5, scripts/serve_b1k.py,        │      │  Isaac Sim 6.0.1 + OmniGibson          │
│   ws://127.0.0.1:8001, internal)         │      │  B50 tasks, ~35 GiB asset bundle       │
│            ▲ per-step obs/action         │      │                                        │
│ servers/pi_behavior_server.py            │◄────►│  vla-eval run -c <eval config>         │
│  (light vla-eval wrapper, translates,    │  WS  │  server.url = ws://<box A>:8000        │
│   ws://0.0.0.0:8000, exposed)            │      │                                        │
└──────────────────────────────────────────┘      └────────────────────────────────────────┘
```

- **Server team** → [`serving.md`](serving.md): stage checkpoints, set up the solution's
  env, run the vla-eval wrapper server on port 8000.
- **Runner team** → [`simulation.md`](simulation.md): build the benchmark Docker image
  (Isaac Sim 6.0.1 combo), stage the ~35 GiB BEHAVIOR asset bundle, run `vla-eval run`
  pointed at the server team's URL.

The two workstreams are independent until the final connection; the runner team can
validate their whole stack alone with the harness's built-in zero-action baseline server.

## The handoff contract

| Item | Value |
|---|---|
| Transport | vla-eval WebSocket/msgpack protocol, `ws://<server-host>:8000` |
| Action spec | `joints / 23 / joint_positions_r1pro` (absolute R1Pro joint targets), `chunk_size: 1` |
| Observations | 3 RGB cams (`head`, `left_wrist`, `right_wrist`), raw resolution OK (server resizes to 224²) |
| Proprio | **required**: benchmark must set `send_proprio: true` (61-D R1Pro vector on the v3.9+/6.0 stack) |
| Task identity | harness `task_description`; wrapper maps it to the model's 2025 task id (0–49) |
| Tasks covered | exactly the B50 set — the same 50 task names the harness benchmark enumerates |

## Model facts (verified from the solution repo)

- π0.5 with the language model replaced by **50 trainable task embeddings** — the server
  is conditioned on a 2025 task id, not text. `turning_on_radio` = task id **10**.
- 4 task-split checkpoints on HF, **ungated**, norm stats + FAST tokenizer bundled:
  [IliaLarchenko/behavior_submission](https://huggingface.co/IliaLarchenko/behavior_submission).
  A `task_checkpoint_mapping.json` lets one server hot-swap checkpoints by task id.

  | Checkpoint | Tasks | 2025 task ids |
  |---|---|---|
  | `checkpoint_1` | 20 (incl. `turning_on_radio`) | 2,3,5,6,**10**,11,13,14,15,19,23,24,25,28,29,34,42,44,47,48 |
  | `checkpoint_2` | 16 | 0,1,7,8,9,12,16,17,18,20,21,22,26,30,43,45 |
  | `checkpoint_3` | 13 | 4,27,31,32,33,35,36,37,38,39,41,46,49 |
  | `checkpoint_4` | 1 | 40 (`make_microwave_popcorn`) |

- Serving is one 23-D action per request; all rollout tricks (receding horizon 30→26+4
  inpainting, cubic-interpolation speedup, correction rules) live inside their server.
- It builds on the `wensi-ai/openpi` `behavior` fork (vendored as its submodule).

## Milestones

- [ ] **S1** (server) — vendor `thirdparty/behavior-1k-solution`, sync its env
- [ ] **S2** (server) — stage `checkpoint_1` (later all 4) from HF
- [ ] **S3** (server) — standalone serve smoke on a GPU node (`--task_id 10`)
- [ ] **S4** (server) — `servers/pi_behavior_server.py` wrapper + config; `vla-eval test` passes
- [ ] **S5** (server) — long-lived serve job, URL handed to runner team
- [x] **R1** (runner) — 6.0.1-capable BEHAVIOR-1K tree: exists on the 4090 box (used for
      the 2026-08-11 image build; branch `feat/behavior1k-4090`, `docs/behavior1k-client.md`)
- [x] **R2** (runner) — Isaac Sim 6.0.1 / OmniGibson 3.9.1 image built + patched
      (benchmark code == harness `ed7d348`; refresh to `2423281` recommended — see
      simulation.md §2)
- [x] **R3** (runner) — v3.9 assets staged (33 GB) + client smoke functionally verified
      (2026-08-14, driver 595.84); zero-action baseline run still recommended
- [ ] **E1** (both) — `turning_on_radio`, 1 episode end-to-end
- [ ] **E2** (both) — scale: full B50 sweep (sharded)

## Open items / risks

1. **Image version skew.** The 4090 box's Isaac 6.0.1 image bakes harness `ed7d348`
   benchmark code; the current harness pin is `2423281` (demo-parity rendering/physics/
   instance selection). Rebuild before the comparison runs, or evaluate BOTH models
   (π and cosmos) against the same older image — never mix (simulation.md §2). The
   6.0.1-capable BEHAVIOR-1K tree needed for a rebuild lives on the 4090 box (stock
   releases whitelist only Isaac 5.1.0). The image is locally patched and ghcr pull is
   denied — keep the backup tags.
2. **2025→2026 distribution shift.** The model was trained/tuned on the 2025 stack
   (Isaac 4.5 / v3.7.2). The v3.9+ stack changed physics details and the R1Pro
   base-qvel frame (BEHAVIOR-1K commit `26f2c7ef7`), so scores may undershoot the
   recorded 26%. If results disappoint, the harness also supports the legacy 4.5.0
   combo for a faithful reproduction — that ambiguity is diagnosable, not fatal.
3. **Network reachability.** Compute nodes are often not routable across sites; plan an
   SSH tunnel (`ssh -L 8000:<node>:8000 <login>`) if the runner box can't reach the
   serving node directly.
4. **Proprio repack.** The model consumes the 2025 raw proprio layout (~250-D); the
   wrapper reconstructs it from the harness's 61-D vector (six joint groups exist in
   both). Exact index table is pinned in `serving.md`.
