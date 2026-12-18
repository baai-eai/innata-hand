"""Load the model at the selected inference precision."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from innata_hand.inference.dispatch import Precision, select_precision
from innata_hand.inference.torch_fp8 import FP8Unavailable, install_fp8_linears
from innata_hand.inference.windows import infer_video
from innata_hand.resources import ModelFiles, load_network, load_vae, require_mano, require_weights

if TYPE_CHECKING:
    from innata_hand.models.network import InnataHandModel

Progress = Callable[[float, str], None]


@dataclass(frozen=True)
class VideoRequest:
    source: Path
    probe: dict[str, Any]
    plan: dict[str, Any]
    limit: int
    capacity: int
    geometry_intrinsics: np.ndarray | None

    @property
    def frames(self) -> int:
        return min(self.capacity, self.limit) if self.limit else self.capacity


class InferenceEngine:
    def __init__(
        self,
        config: dict[str, Any],
        device: torch.device,
        weights_dir: Path | None,
        mano_dir: Path | None,
    ) -> None:
        self.config = config
        self.device = device
        self.weights_dir = weights_dir
        self.mano_dir = mano_dir
        self.net: InnataHandModel | None = None
        self.vae: Any = None
        self._identity: tuple[ModelFiles, Path, Precision] | None = None

    def release(self) -> None:
        self.net = self.vae = self._identity = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    def _load(
        self, files: ModelFiles, mano: Path, precision: Precision, progress: Progress
    ) -> tuple[float, float]:
        identity = (files, mano, precision)
        if self._identity == identity:
            return 0.0, 0.0
        if self.net is not None:
            self.release()

        dtype = torch.float32 if precision == "fp32" else torch.bfloat16
        started = time.perf_counter()
        progress(0.02, "加载模型")
        self.net = load_network(
            files, mano, self.device, int(self.config["cpu_threads"]), dtype=dtype
        )
        progress(0.04, "加载视频编码器")
        self.vae = load_vae(files, self.device, dtype=dtype)
        loaded = time.perf_counter()
        if precision == "fp8":
            progress(0.06, "准备 FP8 推理")
            install_fp8_linears(self.net.backbone)
        self._identity = identity
        return loaded - started, time.perf_counter() - loaded

    def _predict(
        self,
        files: ModelFiles,
        mano: Path,
        precision: Precision,
        request: VideoRequest,
        progress: Progress,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        load_seconds, prepare_seconds = self._load(files, mano, precision, progress)
        assert self.net is not None

        def track(stage: str, count: int) -> None:
            text = {
                "vae": "视频编码",
                "window": "窗口推理",
                "fusion": "融合结果",
                "transfer": "传输结果",
            }
            fraction = (
                count / request.frames if stage == "vae" else 0.5 if stage == "window" else 0.9
            )
            progress(0.12 + 0.5 * min(1, fraction), f"{text[stage]} {count}")

        arrays, metadata = infer_video(
            self.net,
            self.vae,
            request.source,
            self.device,
            request.plan,
            request.probe,
            max_frames=request.limit,
            expected_frames=request.capacity,
            progress=track,
            window_batch_size=int(self.config["window_batch_size"]),
            geometry_intrinsics=request.geometry_intrinsics,
        )
        arrays.update(faces_left=self.net.mano.left.faces, faces_right=self.net.mano.right.faces)
        metadata["timings"].update(
            load_seconds=load_seconds, prepare_warmup_seconds=prepare_seconds
        )
        return arrays, metadata

    def predict(
        self, request: VideoRequest, progress: Progress
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        mano = require_mano(self.mano_dir)
        files = require_weights(self.weights_dir)
        requested = self.config["precision"]
        allow_fp8 = self.config.get("allow_fp8", self.config.get("compile", True))
        precision, reason = select_precision(requested, self.device, allow_fp8=allow_fp8)
        fallback: Precision | None = None
        try:
            prediction = self._predict(files, mano, precision, request, progress)
        except FP8Unavailable as error:
            if precision != "fp8" or requested != "auto":
                raise
            reason = str(error)
            fallback = "bf16"
        except (RuntimeError, TypeError) as error:
            message = str(error).lower()
            unsupported_bf16 = ("bfloat16" in message or "bf16" in message) and any(
                marker in message
                for marker in ("not support", "doesn't support", "unsupported", "not implemented")
            )
            if (
                self.device.type != "mps"
                or precision != "bf16"
                or not unsupported_bf16
                or isinstance(error, torch.OutOfMemoryError)
                or "out of memory" in message
            ):
                raise
            reason = str(error).splitlines()[0]
            fallback = "fp32"

        if fallback is not None:
            precision = fallback
            progress(0.06, f"切换到 {precision.upper()} · {reason}")
            prediction = self._predict(files, mano, precision, request, progress)

        arrays, metadata = prediction
        metadata.update(
            precision=precision,
            inference_backend=f"torch_{precision}",
            precision_fallback_reason=reason,
        )
        if self.device.type == "cuda":
            metadata["gpu"] = torch.cuda.get_device_name(self.device)
        return arrays, metadata
