# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "vla-eval",
#     "numpy>=1.24",
#     "msgpack>=1.0",
#     "websockets>=12.0",
# ]
#
# [tool.uv.sources]
# vla-eval = { path = "../vla-evaluation-harness", editable = true }
# ///
"""π0.5 BEHAVIOR-1K solution model server for vla-evaluation-harness.

Serves IliaLarchenko/behavior-1k-solution — the 1st-place solution of the 2025
BEHAVIOR Challenge (modified π0.5: 50 task embeddings instead of language,
FAST aux loss, stage prediction) — behind the harness interface.

Two-process design, mirroring ``cosmos3_policy_server.py``:

  1. This script is a *light* vla-eval ``PredictModelServer`` (no JAX/torch).
     On startup it spawns the solution's official policy server
     (``scripts/serve_b1k.py``) inside the solution's venv (build it once:
     ``cd thirdparty/behavior-1k-solution && GIT_LFS_SKIP_SMUDGE=1 uv sync
     --extra dev && uv pip install -e BEHAVIOR-1K/bddl -e
     "BEHAVIOR-1K/OmniGibson[eval]"``).
  2. Each ``predict()`` translates one harness observation to the solution's
     2025-evaluator WebSocket contract and returns the single 23-D R1Pro
     action it answers with (``chunk_size=1`` — the receding horizon,
     inpainting, interpolation and correction tricks all live server-side).

Translation details (source of truth: the solution's
``src/b1k/shared/eval_b1k_wrapper.py`` + the 2025 BEHAVIOR-1K
``omnigibson/learning/utils/{network_utils,eval_utils}.py``):

  - **Transport**: msgpack-over-WebSocket with the openpi numpy extension;
    metadata frame on connect; ``{"reset": True}`` gets NO reply; readiness
    via ``GET /healthz`` on the same port.
  - **Images**: harness ``head``/``left_wrist``/``right_wrist`` frames map to
    the 2025 OmniGibson flattened obs keys
    (``robot_r1::robot_r1:<sensor>:Camera:0::rgb``).  Raw resolution is fine —
    their wrapper does ``resize_with_pad`` to 224² itself.
  - **Proprio**: the model reads six joint groups out of the 2025 raw 256-D
    ``robot_r1::proprio`` vector.  The harness's v3.9+ benchmark sends the
    61-D ``PROPRIOCEPTION_INDICES["R1Pro"]`` vector, so we scatter those six
    groups into a zero 256-D vector at the 2025 index slots (both tables
    verified against the respective pinned ``eval_utils.py``).
  - **Task identity**: the model is conditioned on a 2025 task id (0-49), not
    text.  The harness humanizes task names (``_`` -> `` ``), so we
    re-underscore ``task_description`` and look it up in the solution's
    ordered 50-task list.  The id is sent per-observation as ``task_id`` —
    required for their multi-checkpoint mode, harmless for single-task.
  - **Reset**: their ``B1KPolicyWrapper`` buffers actions and tracks the task
    stage across steps; ``on_episode_start`` forwards a reset frame so no
    state leaks between episodes.
"""

from __future__ import annotations

import atexit
import functools
import hashlib
import http.client
import json
import logging
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import websockets.sync.client

from vla_eval.model_servers.base import SessionContext
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.specs import IMAGE_RGB, LANGUAGE, RAW, DimSpec
from vla_eval.types import Action, Observation

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# msgpack + numpy (byte-compatible with the 2025 network_utils / openpi codec)
# ---------------------------------------------------------------------------


def _pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


_packb = functools.partial(msgpack.packb, default=_pack_array)
_unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)

# ---------------------------------------------------------------------------
# 2025-evaluator observation contract
# ---------------------------------------------------------------------------

# Harness camera name -> 2025 flattened OmniGibson obs key.
_CAMERA_OBS_KEYS = {
    "head": "robot_r1::robot_r1:zed_link:Camera:0::rgb",
    "left_wrist": "robot_r1::robot_r1:left_realsense_link:Camera:0::rgb",
    "right_wrist": "robot_r1::robot_r1:right_realsense_link:Camera:0::rgb",
}
_PROPRIO_KEY = "robot_r1::proprio"

# 61-D v3.9+ PROPRIOCEPTION_INDICES["R1Pro"] slice -> 2025 256-D slice, for the
# six groups the solution's extract_state_from_proprio reads.  Everything else
# stays zero (unused by the model).
_R1PRO_61D_DIM = 61
# Extended contract for the base-frame fix (docs/pi-behavior/issues/
# base-qvel-frame-mismatch.md): 61-D + [sin(base_yaw), cos(base_yaw)] appended.
# The yaw lets us rotate the v3.9 robot-frame base_qvel back to the 2025
# odom/world convention the model was trained on.
_R1PRO_61D_YAW_DIM = 63
_R1PRO_2025_DIM = 256
_PROPRIO_REPACK = (
    # (name, 61-D source slice, 2025 target slice)
    ("base_qvel", slice(0, 3), slice(253, 256)),
    ("arm_left_qpos", slice(3, 10), slice(158, 165)),
    ("gripper_left_qpos", slice(24, 26), slice(193, 195)),
    ("arm_right_qpos", slice(28, 35), slice(197, 204)),
    ("gripper_right_qpos", slice(49, 51), slice(232, 234)),
    ("trunk_qpos", slice(53, 57), slice(236, 240)),
)

# Ordered 2025 challenge task list — index == the model's task id.  Copied
# verbatim from the solution's src/b1k/training/data_loader.py (their training
# dataset task order); checkpoint_4's task 40 == make_microwave_popcorn matches
# their README, and the radio correction rule targets id 10.
_TASK_2025_IDS = (
    "picking_up_trash",
    "putting_away_Halloween_decorations",
    "cleaning_up_plates_and_food",
    "setting_mousetraps",
    "hiding_Easter_eggs",
    "set_up_a_coffee_station_in_your_kitchen",
    "putting_dishes_away_after_cleaning",
    "preparing_lunch_box",
    "loading_the_car",
    "carrying_in_groceries",
    "turning_on_radio",
    "picking_up_toys",
    "can_meat",
    "rearranging_kitchen_furniture",
    "putting_up_Christmas_decorations_inside",
    "bringing_in_wood",
    "moving_boxes_to_storage",
    "bringing_water",
    "tidying_bedroom",
    "outfit_a_basic_toolbox",
    "sorting_vegetables",
    "collecting_childrens_toys",
    "putting_shoes_on_rack",
    "boxing_books_up_for_storage",
    "storing_food",
    "clearing_food_from_table_into_fridge",
    "assembling_gift_baskets",
    "sorting_household_items",
    "getting_organized_for_work",
    "clean_up_your_desk",
    "setting_the_fire",
    "clean_boxing_gloves",
    "wash_a_baseball_cap",
    "wash_dog_toys",
    "hanging_pictures",
    "attach_a_camera_to_a_tripod",
    "clean_a_patio",
    "clean_a_trumpet",
    "spraying_for_bugs",
    "spraying_fruit_trees",
    "make_microwave_popcorn",
    "cook_cabbage",
    "make_pizza",
    "chop_an_onion",
    "slicing_vegetables",
    "chopping_wood",
    "canning_food",
    "cook_hot_dogs",
    "cook_bacon",
    "freeze_pies",
)


def _repack_proprio(state_61d: np.ndarray) -> np.ndarray:
    out = np.zeros(_R1PRO_2025_DIM, dtype=np.float32)
    for _, src, dst in _PROPRIO_REPACK:
        out[dst] = state_61d[src]
    return out


def _unrotate_base_qvel(state_61d: np.ndarray, yaw_sincos: np.ndarray) -> np.ndarray:
    """Rotate the v3.9 robot-frame base_qvel[0:3] back to the 2025 odom frame.

    v3.9 applies robot = R(-yaw) @ odom (``holonomic_base_qvel_to_robot_frame``);
    this is the inverse.  ``yaw_sincos`` = [sin(yaw), cos(yaw)] of the base
    world yaw (the holonomic rz virtual joint), renormalized defensively.
    """
    s, c = float(yaw_sincos[0]), float(yaw_sincos[1])
    norm = (s * s + c * c) ** 0.5
    if norm < 1e-6:
        logger.warning("Degenerate base yaw sin/cos %s; leaving base_qvel as-is", yaw_sincos)
        return state_61d
    s, c = s / norm, c / norm
    out = state_61d.copy()
    vx, vy = float(state_61d[0]), float(state_61d[1])
    out[0] = c * vx - s * vy
    out[1] = s * vx + c * vy
    return out


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------------------
# Provenance + per-request policy I/O logging (results-bundle support)
# ---------------------------------------------------------------------------


def _git_commit(repo: Path) -> str | None:
    try:
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (subprocess.SubprocessError, OSError):
        return None


def _checkpoint_sha256(checkpoint_dir: Path) -> dict[str, Any]:
    """Manifest sha256 of a checkpoint directory (order-independent identity).

    sha256 over "<file-sha256>  <relpath>" lines, sorted by relpath.  Cached in
    a sibling ``<dir>.sha256.json`` — weights are immutable, so the ~12 GB walk
    runs once per staged checkpoint.
    """
    cache = checkpoint_dir.parent / (checkpoint_dir.name + ".sha256.json")
    if cache.exists():
        return json.loads(cache.read_text())
    t0 = time.monotonic()
    files = sorted(p for p in checkpoint_dir.rglob("*") if p.is_file())
    lines, total = [], 0
    for p in files:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(16 * 1024 * 1024), b""):
                h.update(block)
        total += p.stat().st_size
        lines.append(f"{h.hexdigest()}  {p.relative_to(checkpoint_dir)}")
    manifest = {
        "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(),
        "files": len(files),
        "bytes": total,
    }
    cache.write_text(json.dumps(manifest, indent=2))
    logger.info("Hashed checkpoint %s in %.0fs: %s", checkpoint_dir.name, time.monotonic() - t0, manifest)
    return manifest


def _json_safe(obj: Any, _depth: int = 0) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist() if obj.size <= 64 else f"<ndarray {obj.dtype} {obj.shape}>"
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v, _depth + 1) for k, v in obj.items()} if _depth < 4 else "<dict>"
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v, _depth + 1) for v in obj] if _depth < 4 else "<list>"
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)[:200]


class _IoLog:
    """Append-only JSONL policy I/O log, one file per server process."""

    def __init__(self, log_dir: Path) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        job = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
        self.path = log_dir / f"pi-io-{time.strftime('%Y%m%d-%H%M%S')}-job{job}.jsonl"
        self._fh = open(self.path, "a", encoding="utf-8")
        self._lock = threading.Lock()
        logger.info("Policy I/O log: %s", self.path)

    def write(self, event: str, **fields: Any) -> None:
        row = {"event": event, "t": round(time.time(), 4), **{k: _json_safe(v) for k, v in fields.items()}}
        with self._lock:
            self._fh.write(json.dumps(row, separators=(",", ":")) + "\n")
            self._fh.flush()


class PiBehaviorModelServer(PredictModelServer):
    """π0.5 b1k-solution policy behind the harness interface."""

    def __init__(
        self,
        checkpoint_dir: str = "checkpoints/pi-behavior/checkpoint_1",
        solution_dir: str = "thirdparty/behavior-1k-solution",
        policy_config: str = "pi_behavior_b1k_fast",
        task_id: int | None = None,
        task_checkpoint_mapping: str = "",
        num_steps: int = 20,
        apply_eval_tricks: bool = True,
        xla_mem_fraction: float = 0.5,
        server_host: str = "",
        server_port: int = 0,
        startup_timeout: float = 1800.0,
        request_timeout: float = 300.0,
        warmup: bool = True,
        io_log_dir: str = "logs/pi_behavior_io",
        hash_checkpoint: bool = True,
        zero_base_qvel: bool = False,
        *,
        chunk_size: int = 1,
        action_ensemble: str = "newest",
        **kwargs: Any,
    ) -> None:
        super().__init__(chunk_size=chunk_size, action_ensemble=action_ensemble, **kwargs)
        if chunk_size != 1:
            # Their server answers one env action per request and manages its
            # own receding horizon; buffering chunks here would double-plan.
            raise ValueError("pi_behavior serving is per-step: keep chunk_size=1.")
        self.task_id = task_id
        self.request_timeout = request_timeout
        self.zero_base_qvel = zero_base_qvel
        self._proc: subprocess.Popen | None = None
        self._ws: websockets.sync.client.ClientConnection | None = None
        self._io_log = _IoLog(self._resolve(io_log_dir)) if io_log_dir else None
        self._step_idx = 0
        self._base_frame_logged: str | None = None
        self._checkpoint_id = self._resolve(checkpoint_dir).name
        # task_id -> checkpoint name, for per-request attribution in the I/O
        # log (mirrors the switcher inside their server; empty in single mode).
        self._task_to_ckpt: dict[int, str] = {}
        self._provenance = self._build_provenance(
            checkpoint_dir=self._resolve(checkpoint_dir),
            solution_dir=self._resolve(solution_dir),
            policy_config=policy_config,
            task_id=task_id,
            task_checkpoint_mapping=task_checkpoint_mapping,
            num_steps=num_steps,
            apply_eval_tricks=apply_eval_tricks,
            hash_checkpoint=hash_checkpoint,
        )
        logger.info("Provenance: %s", json.dumps(self._provenance, indent=2))
        if self._io_log:
            self._io_log.write("server_start", provenance=self._provenance)

        if server_host:
            # Externally managed serve_b1k.py (e.g. started by hand for debugging).
            self._host, self._port = server_host, server_port or 8000
        else:
            solution = self._resolve(solution_dir)
            venv_python = solution / ".venv" / "bin" / "python"
            if not venv_python.exists():
                raise RuntimeError(
                    f"behavior-1k-solution venv not found at {venv_python}.\n"
                    f"Build it once with:\n"
                    f"  cd {solution} && GIT_LFS_SKIP_SMUDGE=1 uv sync --extra dev\n"
                    f'  uv pip install -e BEHAVIOR-1K/bddl -e "BEHAVIOR-1K/OmniGibson[eval]"'
                )
            self._host, self._port = "127.0.0.1", server_port or _free_port()
            cmd = [
                str(venv_python),
                "scripts/serve_b1k.py",
                f"--port={self._port}",
                f"--num-steps={num_steps}",
                # tyro booleans are flag-style, not --flag=True
                "--apply-eval-tricks" if apply_eval_tricks else "--no-apply-eval-tricks",
            ]
            if task_id is not None:
                cmd.append(f"--task-id={task_id}")
            if task_checkpoint_mapping:
                cmd.append(f"--task-checkpoint-mapping={self._resolve(task_checkpoint_mapping)}")
            cmd += [
                "policy:checkpoint",
                f"--policy.config={policy_config}",
                f"--policy.dir={self._resolve(checkpoint_dir)}",
            ]
            env = dict(os.environ)
            env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", str(xla_mem_fraction))
            logger.info("Spawning pi-behavior server: %s", " ".join(cmd))
            self._proc = subprocess.Popen(cmd, cwd=str(solution), env=env)
            atexit.register(self._shutdown_subprocess)

        self._wait_for_server(startup_timeout)
        self._connect()
        if warmup:
            self._warmup()

    # ------------------------------------------------------------------
    # Subprocess / WebSocket plumbing
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve(path: str) -> Path:
        """Resolve a config path against CWD (the repo root when run per docs)."""
        return Path(path).expanduser().resolve()

    def _build_provenance(
        self,
        checkpoint_dir: Path,
        solution_dir: Path,
        policy_config: str,
        task_id: int | None,
        task_checkpoint_mapping: str,
        num_steps: int,
        apply_eval_tricks: bool,
        hash_checkpoint: bool,
    ) -> dict[str, Any]:
        """Checkpoint/code identity for the runner team's results bundle.

        Sent in the HELLO reply (inside ``observation_params`` — the
        orchestrator only auto-merges keys that match benchmark ``__init__``
        params, so the extra key rides along into ``server_info`` untouched)
        and written as the ``server_start`` row of the policy I/O log.
        """
        prov: dict[str, Any] = {
            "model": "IliaLarchenko/behavior-1k-solution (pi0.5, 2025 challenge winner)",
            "checkpoint_id": checkpoint_dir.name,
            "checkpoint_path": str(checkpoint_dir),
            "policy_config": policy_config,
            "task_id": task_id,
            "task_checkpoint_mapping": task_checkpoint_mapping or None,
            "num_steps": num_steps,
            "apply_eval_tricks": apply_eval_tricks,
            # Base-frame handling (docs/pi-behavior/issues/base-qvel-frame-mismatch.md):
            # per-request frame actually used is in each predict log row.
            "zero_base_qvel": self.zero_base_qvel,
            "serve_script": Path(__file__).name,
            "serve_commit": _git_commit(Path(__file__).resolve().parent.parent),
            "solution_commit": _git_commit(solution_dir),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "host": socket.gethostname(),
        }
        if hash_checkpoint and checkpoint_dir.is_dir():
            prov["checkpoint_sha256"] = _checkpoint_sha256(checkpoint_dir)
        if task_checkpoint_mapping:
            # Multi-checkpoint mode: their CheckpointSwitcher serves every task
            # from its own checkpoint; record the full roster (id + hash +
            # covered tasks per checkpoint) so any episode can be attributed.
            prov["serving_mode"] = "multi-checkpoint"
            mapping = json.loads(Path(self._resolve(task_checkpoint_mapping)).read_text())["checkpoints"]
            roster: dict[str, Any] = {}
            for name, info in mapping.items():
                ckpt_dir = Path(info["path"]).expanduser()
                entry: dict[str, Any] = {
                    "path": str(ckpt_dir),
                    # str keys: the harness unpacks HELLO msgpack with strict_map_key.
                    "tasks": {str(i): _TASK_2025_IDS[i] for i in sorted(info["tasks"])},
                }
                if hash_checkpoint and ckpt_dir.is_dir():
                    entry["sha256"] = _checkpoint_sha256(ckpt_dir)
                roster[name] = entry
                for i in info["tasks"]:
                    self._task_to_ckpt[int(i)] = name
            prov["checkpoints"] = roster
        else:
            prov["serving_mode"] = "single-checkpoint"
            # Which 2025 task ids this checkpoint was trained for (single-checkpoint
            # serving answers other tasks with the wrong task embedding).
            mapping_file = solution_dir / "task_checkpoint_mapping.json"
            try:
                mapping = json.loads(mapping_file.read_text())["checkpoints"]
                ids = sorted(mapping[checkpoint_dir.name]["tasks"])
                prov["checkpoint_tasks"] = {str(i): _TASK_2025_IDS[i] for i in ids}
            except (OSError, KeyError, ValueError):
                pass
        return prov

    def _shutdown_subprocess(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            return
        logger.info("Terminating pi-behavior server (pid %d)", self._proc.pid)
        self._proc.terminate()
        try:
            self._proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._proc.kill()

    def _wait_for_server(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        logger.info("Waiting for pi-behavior server on %s:%d (timeout %.0fs)...", self._host, self._port, timeout)
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"pi-behavior server exited with code {self._proc.returncode} during startup")
            try:
                conn = http.client.HTTPConnection(self._host, self._port, timeout=5)
                conn.request("GET", "/healthz")
                if conn.getresponse().status == 200:
                    logger.info("pi-behavior server is up")
                    return
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
            time.sleep(3.0)
        raise TimeoutError(f"pi-behavior server did not come up within {timeout:.0f}s")

    def _connect(self) -> None:
        self._ws = websockets.sync.client.connect(
            f"ws://{self._host}:{self._port}", compression=None, max_size=None
        )
        metadata = _unpackb(self._ws.recv())
        logger.info("Connected to pi-behavior server (metadata: %s)", metadata)

    def _infer(self, obs: dict[str, Any]) -> np.ndarray:
        assert self._ws is not None
        try:
            self._ws.send(_packb(obs))
            response = self._ws.recv(timeout=self.request_timeout)
        except websockets.exceptions.ConnectionClosed:
            logger.warning("pi-behavior connection lost; reconnecting...")
            self._connect()
            self._ws.send(_packb(obs))
            response = self._ws.recv(timeout=self.request_timeout)
        if isinstance(response, str):
            # Their server sends a text frame with the traceback in debug mode.
            raise RuntimeError(f"pi-behavior server error:\n{response}")
        action = np.asarray(_unpackb(response)["action"], dtype=np.float32)
        return action.reshape(-1)

    def _send_reset(self) -> None:
        # Fire-and-forget by protocol: the server consumes the reset frame and
        # sends nothing back.
        if self._ws is None:
            return
        try:
            self._ws.send(_packb({"reset": True}))
        except websockets.exceptions.ConnectionClosed:
            logger.warning("pi-behavior connection lost on reset; reconnecting...")
            self._connect()
            self._ws.send(_packb({"reset": True}))

    # ------------------------------------------------------------------
    # Observation translation
    # ------------------------------------------------------------------

    def _resolve_task_id(self, task_description: str) -> int | None:
        if self.task_id is not None:
            return self.task_id
        name = task_description.strip().replace(" ", "_")
        try:
            return _TASK_2025_IDS.index(name)
        except ValueError:
            logger.warning("Task %r not in the 2025 50-task set; sending no task_id", name)
            return None

    def _gather_images(self, images: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        values = list(images.values())
        for i, cam in enumerate(_CAMERA_OBS_KEYS):
            img = images.get(cam)
            if img is None:
                # Positional fallback keeps `vla-eval test`'s 2-camera stub obs
                # working; real benchmarks send all three named cameras.
                img = values[i] if i < len(values) else values[-1]
                logger.warning("Camera %r missing (have %s); substituting", cam, list(images))
            arr = np.asarray(img)
            if arr.dtype != np.uint8:
                arr = (arr * 255.0).round().astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
            out[_CAMERA_OBS_KEYS[cam]] = np.ascontiguousarray(arr[..., :3])
        return out

    def _gather_proprio(self, obs: Observation) -> tuple[np.ndarray, np.ndarray | None]:
        """Return (61-D state, [sin(yaw), cos(yaw)] or None if the client didn't send yaw)."""
        state = obs.get("states", obs.get("state"))
        arr = None if state is None else np.asarray(state, dtype=np.float32).flatten()
        if arr is not None and arr.size == _R1PRO_61D_YAW_DIM:
            return arr[:_R1PRO_61D_DIM], arr[_R1PRO_61D_DIM:]
        if arr is None or arr.size != _R1PRO_61D_DIM:
            # `vla-eval test`'s stub obs sends an 8-D "state"; real benchmarks
            # with send_proprio send the 61-D R1Pro vector (63-D with base yaw).
            logger.warning(
                "Proprio missing or wrong size (%s); substituting zeros(%d)",
                "absent" if arr is None else arr.size,
                _R1PRO_61D_DIM,
            )
            arr = np.zeros(_R1PRO_61D_DIM, dtype=np.float32)
        return arr, None

    def _model_frame_state(
        self, proprio_61: np.ndarray, yaw_sincos: np.ndarray | None
    ) -> tuple[np.ndarray, str]:
        """Apply the base_qvel frame policy; returns (state for the model, frame tag).

        The 2025 model was trained on odom-frame base_qvel; v3.9+ harnesses send
        robot-frame.  With yaw available we can restore the training convention
        (docs/pi-behavior/issues/base-qvel-frame-mismatch.md).
        """
        if self.zero_base_qvel:
            out = proprio_61.copy()
            out[0:3] = 0.0
            frame = "zeroed"
        elif yaw_sincos is not None:
            out = _unrotate_base_qvel(proprio_61, yaw_sincos)
            frame = "odom_unrotated"
        else:
            out = proprio_61
            frame = "robot_as_received"
        if self._base_frame_logged != frame:
            self._base_frame_logged = frame
            logger.info("base_qvel frame policy active: %s", frame)
        return out, frame

    def _build_server_obs(self, obs: Observation) -> tuple[dict[str, Any], dict[str, Any]]:
        """Translate a harness observation; also return what the I/O log records."""
        server_obs = self._gather_images(obs.get("images", {}))
        proprio_61, yaw_sincos = self._gather_proprio(obs)
        model_61, base_frame = self._model_frame_state(proprio_61, yaw_sincos)
        server_obs[_PROPRIO_KEY] = _repack_proprio(model_61)
        task_id = self._resolve_task_id(obs.get("task_description", ""))
        if task_id is not None:
            server_obs["task_id"] = np.array([task_id], dtype=np.int64)
        log_info = {
            "task_description": obs.get("task_description", ""),
            "task_id": task_id,
            "checkpoint_id": (
                self._task_to_ckpt.get(task_id, "UNMAPPED") if self._task_to_ckpt else self._checkpoint_id
            ),
            "proprio_61": proprio_61,
            "base_yaw_sincos": yaw_sincos,
            "base_qvel_frame": base_frame,
            "image_shapes": {k: list(np.asarray(v).shape) for k, v in obs.get("images", {}).items()},
        }
        return server_obs, log_info

    def _warmup(self) -> None:
        # First inference JIT-compiles the JAX policy — do it now, not on the
        # episode's first step.  Reset afterwards so no warmup state leaks into
        # the first real episode.
        logger.info("Warmup inference (JAX compile)...")
        dummy: dict[str, Any] = {
            key: np.zeros((224, 224, 3), dtype=np.uint8) for key in _CAMERA_OBS_KEYS.values()
        }
        dummy[_PROPRIO_KEY] = np.zeros(_R1PRO_2025_DIM, dtype=np.float32)
        dummy["task_id"] = np.array([self.task_id if self.task_id is not None else 10], dtype=np.int64)
        action = self._infer(dummy)
        self._send_reset()
        logger.info("Warmup complete (action shape %s)", action.shape)

    # ------------------------------------------------------------------
    # Harness interface
    # ------------------------------------------------------------------

    def get_observation_params(self) -> dict[str, Any]:
        # ``provenance`` is not a benchmark param — the orchestrator's merge
        # skips it, but it reaches the client in HELLO ``observation_params``
        # for the results bundle.
        return {"send_proprio": True, "provenance": self._provenance}

    def get_action_spec(self) -> dict[str, DimSpec]:
        return {"joints": DimSpec("joints", 23, "joint_positions_r1pro")}

    def get_observation_spec(self) -> dict[str, DimSpec]:
        return {"image": IMAGE_RGB, "state": RAW, "language": LANGUAGE}

    async def on_episode_start(self, config: dict[str, Any], ctx: SessionContext) -> None:
        await super().on_episode_start(config, ctx)
        self._send_reset()
        self._step_idx = 0
        if self._io_log:
            self._io_log.write(
                "episode_start",
                session_id=ctx.session_id,
                episode_id=ctx.episode_id,
                eval_id=ctx.eval_id,
                config=config,
            )

    async def on_episode_end(self, result: dict[str, Any], ctx: SessionContext) -> None:
        await super().on_episode_end(result, ctx)
        if self._io_log:
            self._io_log.write(
                "episode_end",
                episode_id=ctx.episode_id,
                steps=self._step_idx,
                result=result,
            )

    def predict(self, obs: Observation, ctx: SessionContext) -> Action:
        images = obs.get("images", {})
        if not images:
            raise ValueError("No images in observation")
        server_obs, log_info = self._build_server_obs(obs)
        t0 = time.perf_counter()
        action = self._infer(server_obs)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if action.size != 23:
            raise RuntimeError(f"Expected a 23-D R1Pro action, got shape {action.shape}")
        if self._io_log:
            self._io_log.write(
                "predict",
                episode_id=ctx.episode_id,
                step=self._step_idx,
                latency_ms=round(latency_ms, 2),
                action=action,
                **log_info,
            )
        self._step_idx += 1
        return {"actions": action.reshape(1, 23)}


if __name__ == "__main__":
    from vla_eval.model_servers.serve import run_server

    run_server(PiBehaviorModelServer)
