# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "vla-eval",
#     "numpy>=1.24",
#     "pillow>=9.4",
# ]
#
# [tool.uv.sources]
# vla-eval = { path = "../vla-evaluation-harness", editable = true }
# ///
"""Cosmos 3 policy model server for vla-evaluation-harness (LIBERO).

Two-process design, mirroring cosmos-framework's own eval split (their docs
keep the sim client and the model server in separate environments on purpose):

  1. This script is a *light* vla-eval ``PredictModelServer`` — no torch, no
     cosmos deps.  On startup it spawns NVIDIA cosmos-framework's official
     HTTP policy server (``cosmos_framework.scripts.action_policy_server_libero``)
     as a subprocess inside the ``cosmos-framework/.venv`` environment
     (build it once: ``cd cosmos-framework && uv sync --all-extras
     --group=cu128-train --group=policy-server``).
  2. Each ``predict()`` translates harness observations to the cosmos server's
     ``POST /predict`` contract and converts the returned action chunk back to
     the harness's LIBERO action space.

The translation replicates cosmos-framework's reference LIBERO client
(``cosmos_framework/simulation/libero/closed_loop_eval.py``) byte-for-byte:

  - **Images**: the client sends ``rotate_180``-ed sim frames; the harness's
    ``preprocess_libero_image`` already flips both axes (``img[::-1, ::-1]``),
    which IS a 180° rotation — so harness images are used as-is.  Each camera
    (agentview, wrist) is resized to ``image_size`` square and concatenated
    horizontally (``concat_view``, 256x512), then base64-PNG encoded.
  - **Prompt**: task description + the training-time concat_view sentence +
    the left/right layout sentence (``_augment_task_prompt_with_viewpoint``).
  - **No proprioception** — the LIBERO recipe conditions on images only.
  - **Actions**: the cosmos server returns a denormalized ``(chunk, 10)``
    chunk in ``frame_wise_relative`` space: ``[dpos(3), rot6d(6), gripper(1)]``.
    rot6d decodes column-wise with an SVD projection to SO(3) (matching
    ``pose_utils.convert_rotation``), giving per-step ``[dpos, axis-angle,
    gripper]`` — LIBERO's native 7-D command.  Gripper: model emits [0, 1];
    env wants [-1, 1] with negative=open -> ``-(2g - 1)`` (``zero_one`` mode;
    the harness benchmark binarizes by sign afterwards).
"""

from __future__ import annotations

import atexit
import base64
import io
import json
import logging
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from vla_eval.model_servers.base import SessionContext
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.rotation import matrix_to_quat, quat_to_axisangle
from vla_eval.specs import (
    GRIPPER_CLOSE_POS,
    IMAGE_RGB,
    LANGUAGE,
    POSITION_DELTA,
    RAW,
    ROTATION_AA,
    DimSpec,
)
from vla_eval.types import Action, Observation

logger = logging.getLogger(__name__)

# Prompt augmentation — byte-identical to cosmos-framework's
# viewpoint_utils.DEFAULT_VIEWPOINT_TEMPLATES["concat_view"] and
# closed_loop_eval._concat_view_layout_description / _CAMERA_PROMPT_NAMES.
_CONCAT_VIEW_SENTENCE = "This video contains concatenated views from multiple camera perspectives."
_CAMERA_PROMPT_NAMES = {
    "agentview": "third-person view",
    "wrist": "wrist-mounted camera",
    "head": "head-mounted camera",
    "left_wrist": "left wrist-mounted camera",
    "right_wrist": "right wrist-mounted camera",
}


# 61-D R1Pro proprio -> 23-D action-layout projection, for serving use_state
# recipes (initial-state conditioning as action row 0). Must stay byte-identical
# to Behavior1KLeRobotDataset.state_to_action_layout in the cosmos-framework
# fork. The harness's behavior1k benchmark builds its proprio vector from
# OmniGibson's PROPRIOCEPTION_INDICES["R1Pro"] — the same 61-D layout the
# 2026-challenge-demos recorded as observation.state (verified: the official
# score_utils._resolve_lerobot_state_indices reads the demos with those
# indices), so one projection serves both.
_R1PRO_STATE_DIM = 61
_R1PRO_STATE_TO_ACTION_INDEX = np.array(
    [0, 1, 2, 53, 54, 55, 56, 3, 4, 5, 6, 7, 8, 9, 24, 28, 29, 30, 31, 32, 33, 34, 50],
    dtype=np.int64,
)
_R1PRO_GRIPPER_ACTION_DIMS = (14, 22)
_R1PRO_GRIPPER_APERTURE_MAX = 0.05


def _r1pro_state_to_action_layout(state: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=np.float32)
    if state.shape[-1] != _R1PRO_STATE_DIM:
        raise ValueError(f"Expected {_R1PRO_STATE_DIM}D state, got {state.shape[-1]}D.")
    row = state[..., _R1PRO_STATE_TO_ACTION_INDEX]
    for g in _R1PRO_GRIPPER_ACTION_DIMS:
        row[..., g] = np.clip(2.0 * (row[..., g] / _R1PRO_GRIPPER_APERTURE_MAX) - 1.0, -1.0, 1.0)
    return row


def _append_prompt_sentence(prompt: str, sentence: str) -> str:
    if sentence in prompt:
        return prompt
    prompt = prompt.rstrip()
    if not prompt:
        return sentence.rstrip()
    separator = " " if prompt.endswith(".") else ". "
    return prompt + separator + sentence.rstrip()


def _layout_sentence(cameras: list[str]) -> str:
    names = [_CAMERA_PROMPT_NAMES.get(c, c) for c in cameras]
    if len(names) == 2:
        return f"The left half shows the {names[0]}; the right half shows the {names[1]}."
    layout = ", ".join(names)
    return f"The views are concatenated horizontally from left to right as: {layout}."


def _rot6d_to_matrix(v6: np.ndarray) -> np.ndarray:
    """Cosmos convention: first 3 = column 0, next 3 = column 1, col2 = cross,
    then SVD projection onto SO(3) (pose_utils.convert_rotation, rot6d branch)."""
    col0 = v6[:3]
    col1 = v6[3:6]
    col2 = np.cross(col0, col1)
    mat = np.stack((col0, col1, col2), axis=-1).astype(np.float64)
    u, _, vt = np.linalg.svd(mat)
    normalized = u @ vt
    if np.linalg.det(normalized) < 0:
        u[:, -1] *= -1.0
        normalized = u @ vt
    return normalized


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Cosmos3PolicyModelServer(PredictModelServer):
    """Cosmos 3 (cosmos-framework) LIBERO policy behind the harness interface."""

    def __init__(
        self,
        checkpoint_path: str = "checkpoints/cosmos3-libero10-paper-2k/checkpoints/iter_000001500",
        wan_vae_path: str = "checkpoints/Wan2.2_VAE.pth",
        cosmos_framework_dir: str = "cosmos-framework",
        experiment: str = "action_policy_libero_nano",
        config_file: str = "",
        action_stats_path: str = (
            "cosmos_framework/data/generator/action/normalizer_stats/"
            "libero_native_frame_wise_relative_rot6d.json"
        ),
        action_normalization: str = "quantile_rot",
        raw_action_dim: int = 10,
        action_mode: str = "libero_rot6d",
        fps: int = 20,
        num_steps: int = 30,
        guidance: float = 1.0,
        seed: int = 0,
        image_size: int = 256,
        domain_name: str = "libero",
        gripper_mode: str = "zero_one",
        format_prompt_as_json: bool | None = None,
        send_proprio: bool = False,
        cameras: list[str] | None = None,
        camera_layout: str = "horizontal",
        augment_prompt: bool = True,
        caption_style: str = "as_is",
        view_description: str = "",
        extra_env: dict[str, str] | None = None,
        server_url: str = "",
        cosmos_port: int = 0,
        startup_timeout: float = 1800.0,
        request_timeout: float = 300.0,
        warmup: bool = True,
        *,
        chunk_size: int = 16,
        action_ensemble: str = "newest",
        **kwargs: Any,
    ) -> None:
        super().__init__(chunk_size=chunk_size, action_ensemble=action_ensemble, **kwargs)
        if action_mode not in ("libero_rot6d", "joint_passthrough"):
            raise ValueError(f"Unknown action_mode={action_mode!r}. Use libero_rot6d/joint_passthrough.")
        if camera_layout not in ("horizontal", "head_top_wrists_bottom"):
            raise ValueError(
                f"Unknown camera_layout={camera_layout!r}. Use horizontal/head_top_wrists_bottom."
            )
        self.image_size = image_size
        self.domain_name = domain_name
        self.gripper_mode = gripper_mode
        self.cameras = list(cameras) if cameras else ["agentview", "wrist"]
        self.camera_layout = camera_layout
        self.augment_prompt_enabled = augment_prompt
        if caption_style not in ("as_is", "underscored"):
            raise ValueError(f"Unknown caption_style={caption_style!r}. Use as_is/underscored.")
        self.caption_style = caption_style
        if camera_layout == "head_top_wrists_bottom" and len(self.cameras) != 3:
            raise ValueError("camera_layout=head_top_wrists_bottom needs exactly 3 cameras (head, left, right).")
        self.raw_action_dim = raw_action_dim
        self.action_mode = action_mode
        self.send_proprio = send_proprio
        self.request_timeout = request_timeout
        self._proc: subprocess.Popen | None = None

        if server_url:
            self.server_url = server_url.rstrip("/")
            logger.info("Using externally managed cosmos server at %s", self.server_url)
        else:
            cosmos_dir = self._resolve(cosmos_framework_dir)
            venv_python = cosmos_dir / ".venv" / "bin" / "python"
            if not venv_python.exists():
                raise RuntimeError(
                    f"cosmos-framework venv not found at {venv_python}.\n"
                    f"Build it once with:\n"
                    f"  cd {cosmos_dir} && uv sync --all-extras "
                    f"--group=cu128-train --group=policy-server"
                )
            port = cosmos_port or _free_port()
            self.server_url = f"http://127.0.0.1:{port}"

            # Shim = action_policy_server_libero with guardrails disabled
            # (gated nvidia/Cosmos-Guardrail1 repo; see shim docstring).
            shim = Path(__file__).resolve().parent / "cosmos3_action_server_main.py"
            cmd = [
                str(venv_python),
                str(shim),
                f"--checkpoint-path={self._resolve(checkpoint_path)}",
                f"--raw-action-dim={raw_action_dim}",
                f"--action-chunk-size={chunk_size}",
                f"--fps={fps}",
                f"--num-steps={num_steps}",
                f"--guidance={guidance}",
                f"--seed={seed}",
                "--host=127.0.0.1",
                f"--port={port}",
            ]
            if action_stats_path:
                # Without stats the cosmos server returns actions un-denormalized
                # (raw model output) — what you want for zero-shot/raw checks.
                cmd.append(f"--action-normalization={action_normalization}")
                cmd.append(f"--action-stats-path={self._resolve_in(action_stats_path, cosmos_dir)}")
            if config_file:
                cmd.append(f"--config-file={self._resolve(config_file)}")
            elif experiment:
                # No experiment/config: a consolidated HF checkpoint dir supplies
                # its own config.json (CheckpointOverrides fallback).
                cmd.append(f"--experiment={experiment}")
            if wan_vae_path:
                # Registry model YAMLs set bucket_name -> Wan2pt2VAEInterface
                # prepends s3://<bucket>/ and needs object-store credentials.
                # Empty bucket_name = documented local-path mode. tyro parses
                # list[str] as one flag with N values (a repeated flag would
                # keep only the last), so pass both overrides together.
                cmd.append("--experiment-overrides")
                cmd.append(f"model.config.tokenizer.vae_path={self._resolve(wan_vae_path)}")
                cmd.append("model.config.tokenizer.bucket_name=''")
            if format_prompt_as_json is not None:
                cmd.append(f"--format-prompt-as-json={format_prompt_as_json}")

            env = dict(os.environ)
            # cosmos-framework is not pip-installed into its venv; its own docs
            # run scripts with PYTHONPATH=. from the repo root.
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{cosmos_dir}{os.pathsep}{existing_pp}" if existing_pp else str(cosmos_dir)
            # The experiment config interpolates ${oc.env:LIBERO_ROOT} for its
            # (unused at inference) dataloaders — any existing dir satisfies it.
            env.setdefault("LIBERO_ROOT", "/tmp")
            # Per-experiment env interpolations (e.g. BEHAVIOR1K_ROOT, EDGE_HF_PATH).
            # Values are paths by design; resolved against the wrapper's CWD (repo root).
            for key, value in (extra_env or {}).items():
                env[key] = str(self._resolve(str(value)))
            if view_description:
                # The shim patches ActionPromptJsonFormatter to inject this as
                # additional_view_description, reproducing the training-time
                # cinematography.framing byte-for-byte (the stock server omits it).
                env["COSMOS3_VIEW_DESCRIPTION"] = view_description

            logger.info("Spawning cosmos action server: %s", " ".join(cmd))
            self._proc = subprocess.Popen(cmd, cwd=str(cosmos_dir), env=env)
            atexit.register(self._shutdown_subprocess)

        self._wait_for_server(startup_timeout)
        if warmup:
            self._warmup()

    # ------------------------------------------------------------------
    # Subprocess / HTTP plumbing
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve(path: str) -> Path:
        """Resolve a config path against CWD (the repo root when run per docs)."""
        return Path(path).expanduser().resolve()

    @staticmethod
    def _resolve_in(path: str, base: Path) -> Path:
        p = Path(path).expanduser()
        return p.resolve() if p.is_absolute() else (base / p).resolve()

    def _shutdown_subprocess(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            return
        logger.info("Terminating cosmos action server (pid %d)", self._proc.pid)
        self._proc.terminate()
        try:
            self._proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._proc.kill()

    def _wait_for_server(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        logger.info("Waiting for cosmos action server at %s (timeout %.0fs)...", self.server_url, timeout)
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"cosmos action server exited with code {self._proc.returncode} during startup"
                )
            try:
                with urllib.request.urlopen(self.server_url + "/", timeout=5) as resp:
                    if resp.status == 200:
                        logger.info("cosmos action server is up")
                        return
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                pass
            time.sleep(3.0)
        raise TimeoutError(f"cosmos action server did not come up within {timeout:.0f}s")

    def _post_predict(
        self, image_b64: str, prompt: str, initial_state: list[float] | None = None
    ) -> list[list[float]]:
        body_dict: dict[str, Any] = {
            "image": image_b64,
            "prompt": prompt,
            "domain_name": self.domain_name,
            "image_size": self.image_size,
        }
        if initial_state is not None:
            # use_state serving: the cosmos server conditions action row 0 on this
            # raw action-layout vector ("Case B") and strips it from the output.
            body_dict["initial_state"] = initial_state
        payload = json.dumps(body_dict).encode("utf-8")
        req = urllib.request.Request(
            self.server_url + "/predict",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.request_timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        actions = body.get("action") or []
        if not actions:
            raise RuntimeError(f"cosmos action server returned no actions: {body.get('error', body)}")
        return actions

    # ------------------------------------------------------------------
    # Observation / action translation
    # ------------------------------------------------------------------

    def _gather_camera_arrays(self, images: dict[str, np.ndarray]) -> list[np.ndarray]:
        views: list[np.ndarray] = []
        values = list(images.values())
        for i, cam in enumerate(self.cameras):
            img = images.get(cam)
            if img is None:
                # Positional fallback, then last-available (keeps `vla-eval test`'s
                # 2-camera stub obs working for 3-camera configs; real benchmarks
                # send all named cameras so this never triggers there).
                img = values[i] if i < len(values) else values[-1]
                logger.warning(
                    "Camera %r missing from observation (have %s); substituting %s",
                    cam,
                    list(images),
                    f"images[{min(i, len(values) - 1)}]",
                )
            arr = np.asarray(img)
            if arr.dtype != np.uint8:
                arr = (arr * 255.0).round().astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
            views.append(arr)
        return views

    @staticmethod
    def _resize(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        pil = Image.fromarray(arr)
        if pil.size != size:
            pil = pil.resize(size, resample=Image.Resampling.BILINEAR)
        return np.asarray(pil, dtype=np.uint8)

    def _compose_views(self, views: list[np.ndarray]) -> np.ndarray:
        if self.camera_layout == "head_top_wrists_bottom":
            # Training-time BEHAVIOR-1K composite (Behavior1KLeRobotDataset):
            # head square on top at its native size, wrists at half size
            # side-by-side below -> (3H/2, W), h/w = 1.5 (the "2,3" 512x768
            # canvas at the 480 tier, zero padding). Size-agnostic: the head
            # camera's native resolution sets the scale (720 in OmniGibson).
            head, left, right = views
            side = int(head.shape[0])
            head = self._resize(head, (side, side))
            half = side // 2
            left = self._resize(left, (half, half))
            right = self._resize(right, (half, half))
            bottom = np.concatenate([left, right], axis=1)  # (H/2, W)
            return np.concatenate([head, bottom], axis=0)  # (3H/2, W)
        # horizontal: each view resized to image_size square, concatenated left-to-right.
        views = [self._resize(v, (self.image_size, self.image_size)) for v in views]
        return np.concatenate(views, axis=1) if len(views) > 1 else views[0]

    def _encode_concat_view(self, images: dict[str, np.ndarray]) -> str:
        concat = self._compose_views(self._gather_camera_arrays(images))
        buf = io.BytesIO()
        Image.fromarray(concat).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _augment_prompt(self, task_description: str) -> str:
        # caption_style=underscored: the harness humanizes BEHAVIOR-1K task names
        # (replace("_", " ")), but training captions are the raw underscored
        # tasks.parquet names — invert the transform for byte parity.
        if self.caption_style == "underscored":
            task_description = task_description.strip().replace(" ", "_")
        # augment_prompt=False: send the bare task description (training-time
        # ai_caption). Layout text then reaches the model via the JSON prompt's
        # cinematography.framing (shim-injected view_description), not the caption.
        if not self.augment_prompt_enabled or len(self.cameras) <= 1:
            return task_description
        prompt = _append_prompt_sentence(task_description, _CONCAT_VIEW_SENTENCE)
        return _append_prompt_sentence(prompt, _layout_sentence(self.cameras))

    def _chunk_to_env_actions(self, raw: list[list[float]]) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < self.raw_action_dim:
            raise ValueError(f"Expected (T, >={self.raw_action_dim}) action chunk, got {arr.shape}")
        arr = arr[:, : self.raw_action_dim]
        if self.action_mode == "joint_passthrough":
            # e.g. BEHAVIOR-1K R1Pro: 23-D absolute joint positions, no decoding.
            return np.ascontiguousarray(arr)
        out = np.zeros((arr.shape[0], 7), dtype=np.float32)
        for t in range(arr.shape[0]):
            out[t, 0:3] = arr[t, 0:3]  # frame-wise delta position, controller units
            mat = _rot6d_to_matrix(arr[t, 3:9].astype(np.float64))
            out[t, 3:6] = quat_to_axisangle(matrix_to_quat(mat))
            out[t, 6] = self._remap_gripper(float(arr[t, 9]))
        return out

    def _proprio_to_initial_state(self, obs: Observation) -> list[float]:
        """Harness proprio -> raw 23-D action-layout row for use_state serving."""
        state = obs.get("states", obs.get("state"))
        arr = None if state is None else np.asarray(state, dtype=np.float32).flatten()
        if arr is None or arr.size != _R1PRO_STATE_DIM:
            # `vla-eval test`'s stub obs sends an 8-D "state"; real benchmarks
            # with send_proprio send the 61-D R1Pro vector. Zeros keep the
            # request shape training-faithful for smoke runs.
            logger.warning(
                "Proprio missing or wrong size (%s); substituting zeros(%d)",
                "absent" if arr is None else arr.size,
                _R1PRO_STATE_DIM,
            )
            arr = np.zeros(_R1PRO_STATE_DIM, dtype=np.float32)
        return _r1pro_state_to_action_layout(arr).tolist()

    def _remap_gripper(self, g: float) -> float:
        """closed_loop_eval._remap_gripper: model raw -> LIBERO [-1,1], negative=open."""
        if self.gripper_mode == "zero_one":
            return float(np.clip(g * 2.0 - 1.0, -1.0, 1.0)) * -1.0
        if self.gripper_mode == "pm_one":
            return float(np.clip(g, -1.0, 1.0))
        if self.gripper_mode == "pm_one_flip":
            return float(np.clip(-g, -1.0, 1.0))
        raise ValueError(f"Unknown gripper_mode={self.gripper_mode!r}. Use zero_one/pm_one/pm_one_flip.")

    def _warmup(self) -> None:
        logger.info("Warmup inference...")
        if self.camera_layout == "head_top_wrists_bottom":
            side = (2 * self.image_size) // 3  # e.g. image_size=768 -> 512-wide, 768-tall composite
            dummy = np.zeros((side + side // 2, side, 3), dtype=np.uint8)
        else:
            dummy = np.zeros((self.image_size, self.image_size * max(1, len(self.cameras)), 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(dummy).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        initial_state = None
        if self.send_proprio:
            # Exercise the chunk+1 conditioned path so warmup compiles/validates
            # the same shapes real requests will use.
            initial_state = self._proprio_to_initial_state(
                {"states": np.zeros(_R1PRO_STATE_DIM, dtype=np.float32)}
            )
        self._post_predict(b64, self._augment_prompt("pick up the object"), initial_state=initial_state)
        logger.info("Warmup complete")

    # ------------------------------------------------------------------
    # Harness interface
    # ------------------------------------------------------------------

    def get_observation_params(self) -> dict[str, Any]:
        if self.action_mode == "joint_passthrough":
            return {"send_proprio": self.send_proprio}
        return {"send_wrist_image": True}

    def get_action_spec(self) -> dict[str, DimSpec]:
        if self.action_mode == "joint_passthrough":
            return {"joints": DimSpec("joints", self.raw_action_dim, "joint_positions_r1pro")}
        return {"position": POSITION_DELTA, "rotation": ROTATION_AA, "gripper": GRIPPER_CLOSE_POS}

    def get_observation_spec(self) -> dict[str, DimSpec]:
        spec: dict[str, DimSpec] = {"image": IMAGE_RGB, "language": LANGUAGE}
        if self.send_proprio:
            spec["state"] = RAW
        return spec

    def predict(self, obs: Observation, ctx: SessionContext) -> Action:
        images: dict[str, np.ndarray] = obs.get("images", {})
        if not images:
            raise ValueError("No images in observation")
        image_b64 = self._encode_concat_view(images)
        prompt = self._augment_prompt(obs.get("task_description", ""))
        initial_state = self._proprio_to_initial_state(obs) if self.send_proprio else None
        raw_chunk = self._post_predict(image_b64, prompt, initial_state=initial_state)
        return {"actions": self._chunk_to_env_actions(raw_chunk)}


if __name__ == "__main__":
    from vla_eval.model_servers.serve import run_server

    run_server(Cosmos3PolicyModelServer)
