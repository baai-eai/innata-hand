"""Camera-space reconstruction with one serialized resident model."""

from __future__ import annotations

import json
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from innata_hand.geometry.camera import validate_intrinsics
from innata_hand.inference import PRECISIONS
from innata_hand.inference.dispatch import INFERENCE_SESSION_LOCK, device_context
from innata_hand.inference.engine import InferenceEngine, Progress, VideoRequest
from innata_hand.resources import (
    PathLike,
    choose_device,
    local_directory,
    read_config,
    require_mano,
)
from innata_hand.video.decode import count_video_frames, probe_video
from innata_hand.video.resize import resize_plan


def video_plan(size, resize_mode="center_crop", *, width=None, height=None):
    if (width is None) != (height is None):
        raise ValueError("Width and height must be supplied together")
    if width is not None and height is not None:
        return resize_plan(size, resize_mode, width=int(width), height=int(height))
    if size[0] <= size[1]:
        return resize_plan(size, "center_crop", width=480, height=480)
    return resize_plan(size, resize_mode, width=672, height=480)


def save_arrays(path, arrays):
    import zipfile

    with zipfile.ZipFile(
        path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
    ) as archive:
        for name, value in arrays.items():
            with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)


def read_arrays(path):
    with np.load(path, allow_pickle=False) as stored:
        return {name: stored[name] for name in stored.files}


def _save_metadata(folder: Path, metadata: dict[str, Any]) -> None:
    with tempfile.TemporaryDirectory(dir=folder, prefix=".metadata-") as staging:
        temporary = Path(staging) / "metadata.json"
        temporary.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", "utf-8")
        temporary.replace(folder / "metadata.json")


def _prediction_camera(metadata: dict[str, Any]) -> str:
    if metadata.get("geometry_camera_source") == "calibration":
        return "calibrated_parametric_pinhole"
    if metadata.get("postprocessing") == "global_consistency":
        return "global_postprocessed_parametric_pinhole"
    return "predicted_parametric_pinhole"


class InnataHandPredictor:
    """Reconstruct camera-space hand motion on CUDA, MPS or CPU."""

    def __init__(
        self,
        config: PathLike | None = None,
        device: str | torch.device | None = None,
        *,
        precision: str | None = None,
        weights_dir: PathLike | None = None,
        mano_dir: PathLike | None = None,
    ) -> None:
        self.config = read_config(config)
        if precision is not None:
            if precision not in PRECISIONS:
                raise ValueError(f"Precision must be one of {', '.join(PRECISIONS)}")
            self.config["precision"] = precision
        self.device = choose_device(device or self.config["device"])
        weights = local_directory(
            weights_dir, self.config, "weights_dir", "INNATA_HAND_WEIGHTS_DIR"
        )
        mano = local_directory(mano_dir, self.config, "mano_dir", "INNATA_HAND_MANO_DIR")
        self.engine = InferenceEngine(self.config, self.device, weights, mano)
        self.lock = threading.RLock()

    def unload(self) -> None:
        """Release the loaded model and rendering resources."""
        with self.lock, INFERENCE_SESSION_LOCK, device_context(self.device):
            self.engine.release()
            if self.device.type == "cuda":
                from innata_hand.render.cuda import clear_cuda_context_cache

                clear_cuda_context_cache()

    @torch.inference_mode()
    def run(
        self,
        video: PathLike,
        output_dir: PathLike,
        *,
        resize_mode: str = "center_crop",
        max_frames: int | None = None,
        overlay_mode: str = "joints",
        threshold: float = 0.5,
        intrinsics: Any = None,
        geometry_intrinsics: Any = None,
        global_correction: bool = False,
        render_overlay: bool = True,
        width: int | None = None,
        height: int | None = None,
        progress: Progress | None = None,
    ) -> dict[str, Any]:
        """Reconstruct using optional fixed K in original-video pixel coordinates."""
        geometry_intrinsics = validate_intrinsics(geometry_intrinsics)
        progress = progress or (lambda value, text: print(text, flush=True))
        with self.lock, INFERENCE_SESSION_LOCK, device_context(self.device):
            try:
                return self._run(
                    video,
                    output_dir,
                    resize_mode,
                    max_frames,
                    overlay_mode,
                    threshold,
                    intrinsics,
                    geometry_intrinsics,
                    global_correction,
                    render_overlay,
                    width,
                    height,
                    progress,
                )
            except Exception:
                self.engine.release()
                raise

    def _run(
        self,
        video,
        output_dir,
        resize_mode,
        max_frames,
        overlay_mode,
        threshold,
        intrinsics,
        geometry_intrinsics,
        global_correction,
        render_overlay,
        width,
        height,
        progress,
    ):
        import av

        from innata_hand.inference.windows import FIELDS

        video = Path(video).resolve(strict=True)
        output = Path(output_dir).resolve()
        if output.exists():
            raise FileExistsError("Output directory already exists")
        limit = int(self.config["max_frames"] if max_frames is None else max_frames)
        if (
            limit < 0
            or not 0 <= threshold <= 1
            or overlay_mode not in ("anchors", "joints", "mesh")
        ):
            raise ValueError("Invalid frame limit, threshold or overlay mode")
        k = validate_intrinsics(intrinsics)
        if global_correction and k is not None:
            raise ValueError(
                "Clear the visualization intrinsics before enabling global consistency"
            )
        probe = probe_video(video)
        plan = video_plan(probe["source_size"], resize_mode, width=width, height=height)
        geometry_canvas = (
            validate_intrinsics(np.asarray(plan["source_to_canvas"]) @ geometry_intrinsics)
            if geometry_intrinsics is not None
            else None
        )
        started = time.perf_counter()
        with av.open(str(video)) as container:
            capacity = container.streams.video[0].frames
        if not capacity:
            progress(0.005, "统计视频帧数")
            capacity = count_video_frames(video)
        total = min(capacity, limit) if limit else capacity
        if total <= 0:
            raise ValueError("No video frames")
        counted = time.perf_counter()
        request = VideoRequest(video, probe, plan, limit, capacity, geometry_canvas)
        arrays, metadata = self.engine.predict(request, progress)
        keep = set(FIELDS) | {
            "frame_indices",
            "timestamps",
            "predicted_intrinsics",
            "overlay_intrinsics",
            "predicted_camera_valid",
            "overlay_camera_valid",
            "faces_left",
            "faces_right",
        }
        arrays = {name: value for name, value in arrays.items() if name in keep}
        keys = (
            "frames",
            "size",
            "source_size",
            "fps",
            "timestamps",
            "crop_affine",
            "source_to_canvas",
            "resize_mode",
            "padding",
            "scaled_size",
            "intermediate_video",
            "truncated",
            "timings",
            "window",
            "stride",
            "windows",
            "window_batch_size",
            "vae_chunk_frames",
            "peak_allocated_bytes",
            "camera_fusion_dtype",
            "precision",
            "inference_backend",
            "gpu",
            "precision_fallback_reason",
        )
        metadata = {key: metadata[key] for key in keys if key in metadata}
        metadata.update(
            input=video.name,
            source_frames=capacity,
            device=str(self.device),
            architecture="parametric_pinhole",
            postprocessing="off",
            overlay_generated=False,
            source_coordinates="OpenCV: X right, Y down, Z forward; metres",
            threshold=threshold,
            overlay_mode=overlay_mode,
            intermediate_video=False,
            visualization_intrinsics=None,
            geometry_camera_source="calibration"
            if geometry_intrinsics is not None
            else "predicted",
            geometry_intrinsics_source=(
                geometry_intrinsics.tolist() if geometry_intrinsics is not None else None
            ),
            geometry_intrinsics_canvas=geometry_canvas.tolist()
            if geometry_canvas is not None
            else None,
            decoder_and_pnp_use_calibration=geometry_intrinsics is not None,
        )
        metadata["overlay_camera"] = _prediction_camera(metadata)
        metadata["timings"]["frame_count_seconds"] = counted - started
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".pending-", dir=output.parent) as folder:
            pending = Path(folder)
            progress(0.7, "保存预测参数")
            save_arrays(pending / "prediction.npz", arrays)
            _save_metadata(pending, metadata)
            selected = self._select(
                pending, global_correction, progress, arrays=arrays, metadata=metadata
            )
            selected_meta = json.loads((selected / "metadata.json").read_text(encoding="utf-8"))
            selected_meta["timings"]["total_seconds"] = time.perf_counter() - started
            _save_metadata(selected, selected_meta)
            relative = selected.relative_to(pending)
            pending.rename(output)
        selected = output / relative
        if render_overlay:
            try:
                self._render(video, selected, selected_meta, overlay_mode, threshold, k, progress)
                selected_meta["timings"]["total_seconds"] = time.perf_counter() - started
                _save_metadata(selected, selected_meta)
            except Exception as error:
                error.add_note(f"Prediction saved in {selected}")
                raise
        progress(1, "处理完成")
        return self._result(selected)

    def _select(
        self, root, enabled, progress, *, arrays=None, metadata: dict[str, Any] | None = None
    ):
        if not enabled:
            return root
        selected = root / "consistent"
        if (selected / "prediction.npz").exists():
            return selected
        from innata_hand.geometry.consistency import apply_global_consistency

        progress(0.72, "统一整段视频的手形和相机")
        if metadata is None:
            metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        else:
            metadata = dict(metadata, timings=dict(metadata["timings"]))
        if arrays is None:
            arrays = read_arrays(root / "prediction.npz")
        model = self.engine.net
        mano = model.mano if model is not None else None
        if mano is None:
            from innata_hand.geometry.mano import BatchedMANO

            mano = BatchedMANO(require_mano(self.engine.mano_dir)).to(self.device).eval()
        started = time.perf_counter()
        fixed_k = (
            metadata["geometry_intrinsics_source"]
            if metadata.get("geometry_camera_source") == "calibration"
            else None
        )
        updates, report = apply_global_consistency(
            arrays, metadata, mano, device=self.device, fixed_intrinsics_source=fixed_k
        )
        selected.mkdir(exist_ok=False)
        save_arrays(selected / "prediction.npz", updates)
        metadata.update(
            postprocessing="global_consistency",
            global_consistency=report,
            overlay_generated=False,
            visualization_intrinsics=None,
        )
        metadata["overlay_camera"] = _prediction_camera(metadata)
        metadata.pop("overlay_render", None)
        metadata.pop("overlay_indicators", None)
        metadata["timings"].pop("render_seconds", None)
        metadata["timings"]["global_consistency_seconds"] = time.perf_counter() - started
        _save_metadata(selected, metadata)
        return selected

    def _render(self, video, folder, metadata, mode, threshold, k, progress):
        from innata_hand.render.overlay import load_overlay_prediction, render

        arrays = load_overlay_prediction(folder / "prediction.npz")
        display_meta = dict(
            metadata,
            device=str(self.device),
            overlay_mode=mode,
            threshold=threshold,
            overlay_camera="supplied" if k is not None else _prediction_camera(metadata),
        )
        if k is not None:
            left, top, sx, sy = metadata["crop_affine"]
            transform = np.array([[sx, 0, -sx * left], [0, sy, -sy * top], [0, 0, 1.0]])
            arrays["overlay_intrinsics"] = np.broadcast_to(
                transform @ k, arrays["overlay_intrinsics"].shape
            ).copy()
            arrays["overlay_camera_valid"] = np.ones(metadata["frames"], dtype=bool)
        start = time.perf_counter()
        progress(0.8, "绘制叠加视频")
        backend = self.config["overlay_backend"]
        encoder = self.config["overlay_encoder"]
        if self.device.type != "cuda":
            if backend == "cuda" or encoder == "h264_nvenc":
                raise ValueError("CUDA rendering and NVENC require a CUDA device")
            backend = "cpu" if backend == "auto" else backend
            encoder = "libx264" if encoder == "auto" else encoder
        with tempfile.NamedTemporaryFile(
            dir=folder, suffix=".mp4", prefix=".overlay-", delete=False
        ) as stream:
            temporary = Path(stream.name)
        try:
            render(
                video,
                temporary,
                arrays,
                display_meta,
                [arrays["faces_left"], arrays["faces_right"]],
                threshold,
                mode,
                backend=backend,
                encoder=encoder,
                progress=lambda n: progress(
                    0.8 + 0.19 * n / metadata["frames"], f"绘制 {n}/{metadata['frames']}"
                ),
            )
            temporary.replace(folder / "overlay.mp4")
        finally:
            temporary.unlink(missing_ok=True)
        metadata.update(
            overlay_camera=display_meta["overlay_camera"],
            overlay_render=display_meta["overlay_render"],
            overlay_indicators=display_meta["overlay_indicators"],
            overlay_generated=True,
            overlay_mode=mode,
            threshold=threshold,
            visualization_intrinsics=k.tolist() if k is not None else None,
        )
        metadata["timings"]["render_seconds"] = time.perf_counter() - start

    @torch.inference_mode()
    def rerender(
        self,
        video,
        result_dir,
        *,
        overlay_mode="joints",
        threshold=0.5,
        intrinsics=None,
        global_correction=False,
        progress=None,
    ):
        progress = progress or (lambda value, text: None)
        k = validate_intrinsics(intrinsics)
        if not 0 <= threshold <= 1 or overlay_mode not in ("anchors", "joints", "mesh"):
            raise ValueError("Invalid render settings")
        if global_correction and k is not None:
            raise ValueError(
                "Clear the visualization intrinsics before enabling global consistency"
            )
        root = Path(result_dir).resolve()
        with self.lock, INFERENCE_SESSION_LOCK, device_context(self.device):
            selected = self._select(root, global_correction, progress)
            metadata = json.loads((selected / "metadata.json").read_text(encoding="utf-8"))
            self._render(video, selected, metadata, overlay_mode, threshold, k, progress)
            _save_metadata(selected, metadata)
        return self._result(selected)

    @staticmethod
    def _result(folder):
        return dict(
            prediction=str(folder / "prediction.npz"),
            metadata=str(folder / "metadata.json"),
            overlay=str(folder / "overlay.mp4") if (folder / "overlay.mp4").exists() else None,
            summary=json.loads((folder / "metadata.json").read_text(encoding="utf-8")),
            raw_directory=str(folder.parent if folder.name == "consistent" else folder),
        )
