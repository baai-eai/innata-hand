from __future__ import annotations

import time
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import torch

from innata_hand.geometry.camera import validate_intrinsics
from innata_hand.inference.dispatch import synchronize
from innata_hand.models.components.sequence_fusion import (
    SequenceFusion,
    latent_window,
    sequence_windows,
)
from innata_hand.video.decode import ffmpeg_frames
from innata_hand.video.encode import CHUNK_FRAMES, encode_video

WINDOW_FRAMES = 81
WINDOW_STRIDE = 40


FIELDS = (
    "global_orient",
    "hand_pose",
    "betas",
    "translation",
    "joints_3d",
    "vertices",
    "anchors_2d",
    "existence_prob",
    "visibility_prob",
)


def plan_windows(frames: int) -> list[tuple[int, int]]:
    return sequence_windows(frames, WINDOW_FRAMES, WINDOW_STRIDE)


class CameraFusion:
    def __init__(
        self, frames: int, size: tuple[int, int], device: torch.device, dtype: torch.dtype
    ) -> None:
        self.sums = torch.zeros((frames, 3, 3), device=device, dtype=dtype)
        self.weights = torch.zeros(frames, device=device, dtype=dtype)
        self.size = torch.tensor(size, device=device, dtype=dtype)
        self.steps = torch.arange(WINDOW_FRAMES, device=device)

    def add(self, first: int, count: int, fit: dict[str, torch.Tensor]) -> None:
        camera = torch.eye(3, device=self.sums.device, dtype=self.sums.dtype)
        camera[0, 0], camera[1, 1] = fit["focal"][0].to(camera.dtype) * self.size
        camera[:2, 2] = fit["center"][0].to(camera.dtype) * self.size
        steps = self.steps[:count]
        weight = torch.minimum(steps + 1, count - steps)
        self.sums[first : first + count] += camera * weight[:, None, None]
        self.weights[first : first + count] += weight

    def finish(self) -> np.ndarray:
        return (self.sums / self.weights[:, None, None]).float().cpu().numpy()


def batch_for(
    first,
    count,
    latent,
    device,
    height=480,
    width=480,
    input_buffers=None,
    *,
    geometry_intrinsics=None,
):
    selection, offset = latent_window(first, count, latent.shape[1])
    window = latent[:, selection]
    if input_buffers is not None:
        shape = tuple(window.shape)
        if shape not in input_buffers:
            input_buffers[shape] = torch.empty(shape, device=device, dtype=window.dtype)
        input_buffers[shape].copy_(window, non_blocking=True)
        window = input_buffers[shape]
    else:
        window = window.to(device).contiguous()
    batch = SimpleNamespace(
        latent_mean=window[None],
        rgb_frames=count,
        temporal_offset=torch.tensor([offset], device=device),
        image_size=torch.tensor([[height, width]], device=device),
    )
    if geometry_intrinsics is not None:
        batch.geometry_intrinsics = torch.as_tensor(
            geometry_intrinsics, device=device, dtype=torch.float32
        ).reshape(1, 3, 3)
    return batch


def combine_window_batches(batches):
    batch = SimpleNamespace(
        rgb_frames=batches[0].rgb_frames,
        **{
            name: torch.cat([getattr(batch, name) for batch in batches], 0)
            for name in ("latent_mean", "temporal_offset", "image_size")
        },
    )
    cameras = [getattr(item, "geometry_intrinsics", None) for item in batches]
    if any(k is not None for k in cameras):
        if any(k is None for k in cameras):
            raise ValueError("Window batches cannot mix predicted and calibrated cameras")
        batch.geometry_intrinsics = torch.cat([k for k in cameras if k is not None], 0)
    return batch


def prediction_item(prediction, index):

    def select(value):
        if value is None:
            return None
        if isinstance(value, dict):
            return {name: select(tensor) for name, tensor in value.items()}
        return value[index : index + 1]

    return type(prediction)(
        **{field.name: select(getattr(prediction, field.name)) for field in fields(prediction)}
    )


def window_groups(windows, latent_frames, batch_size):
    if batch_size < 1:
        raise ValueError("window_batch_size must be positive")
    pending, key = ([], None)

    for window in windows:
        selection, offset = latent_window(*window, latent_frames)
        current = (selection.stop - selection.start, offset, window[1])
        if pending and (current != key or len(pending) == batch_size):
            yield pending, len(pending)
            pending = []
        pending.append(window)
        key = current
    if pending:
        yield pending, len(pending)


def iter_window_predictions(
    net, windows, latent, device, height, width, batch_size, *, geometry_intrinsics=None
):
    buffers = {}
    if geometry_intrinsics is not None:
        geometry_intrinsics = torch.as_tensor(
            geometry_intrinsics, device=device, dtype=torch.float32
        )
    for group, size in window_groups(windows, latent.shape[1], batch_size):
        if size == 1:
            batch = batch_for(
                *group[0],
                latent,
                device,
                height,
                width,
                buffers,
                geometry_intrinsics=geometry_intrinsics,
            )
        else:
            batches = [
                batch_for(
                    *window,
                    latent,
                    device,
                    height,
                    width,
                    geometry_intrinsics=geometry_intrinsics,
                )
                for window in group
            ]
            batch = combine_window_batches(batches)
        with (
            torch.profiler.record_function("backbone_readout_pnp_mano"),
            torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=latent.dtype == torch.bfloat16
            ),
        ):
            prediction = net(batch)
        for index, window in enumerate(group):
            yield (window, prediction if size == 1 else prediction_item(prediction, index))


@torch.inference_mode()
def infer_video(
    net,
    vae,
    source,
    device,
    plan,
    probe,
    *,
    max_frames,
    expected_frames,
    progress=None,
    window_batch_size=1,
    geometry_intrinsics=None,
):
    """Infer with optional fixed pixel K in the processed canvas coordinate system."""
    geometry_intrinsics = validate_intrinsics(geometry_intrinsics)
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    metadata = {}
    width, height = plan["size"]
    latent, total = encode_video(
        vae,
        ffmpeg_frames(source, plan, metadata, max_frames, probe=probe),
        device,
        min(max_frames, expected_frames) if max_frames else expected_frames,
        progress=progress,
    )
    synchronize(device)
    encoded = time.perf_counter()
    windows = plan_windows(total)
    means = torch.stack((net.mano.left.pose_mean, net.mano.right.pose_mean))
    fusion = SequenceFusion(total, means, storage_device=device)
    camera_dtype = torch.float32 if device.type == "mps" else torch.float64
    camera = (
        CameraFusion(total, (width, height), device, camera_dtype)
        if geometry_intrinsics is None
        else None
    )
    predictions = iter_window_predictions(
        net,
        windows,
        latent,
        device,
        height,
        width,
        window_batch_size,
        geometry_intrinsics=geometry_intrinsics,
    )
    for ordinal, ((first, count), prediction) in enumerate(predictions):
        fusion.add(first, prediction)
        if camera is not None:
            camera.add(first, count, prediction.camera_fit)
        if progress and (ordinal % 10 == 0 or ordinal == len(windows) - 1):
            progress("window", ordinal + 1)
    synchronize(device)
    decoded = time.perf_counter()
    if progress:
        progress("fusion", 0)
    prediction = fusion.finish(net.mano, device, chunk_size=512)
    synchronize(device)
    fused = time.perf_counter()
    if progress:
        progress("transfer", 0)
    result = {name: getattr(prediction, name)[0].detach().float().cpu().numpy() for name in FIELDS}
    result.update(
        frame_indices=np.arange(total),
        timestamps=np.array(metadata["timestamps"]),
    )
    if camera is not None:
        intrinsics = camera.finish()
        metadata["camera_fusion_dtype"] = str(camera_dtype).removeprefix("torch.")
    else:
        assert geometry_intrinsics is not None
        intrinsics = np.broadcast_to(geometry_intrinsics.astype(np.float32), (total, 3, 3)).copy()
    result["predicted_intrinsics"] = intrinsics
    result["overlay_intrinsics"] = intrinsics.copy()
    result["predicted_camera_valid"] = np.ones(total, dtype=bool)
    result["overlay_camera_valid"] = np.ones(total, dtype=bool)
    synchronize(device)
    finished = time.perf_counter()
    for name, value in result.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite output: {name}")
    metadata.update(
        frames=total,
        size=[width, height],
        windows=windows,
        window=WINDOW_FRAMES,
        stride=WINDOW_STRIDE,
        window_batch_size=window_batch_size,
        vae_chunk_frames=CHUNK_FRAMES,
        timings=dict(
            vae_decode_preprocess_seconds=encoded - start,
            windows_seconds=decoded - encoded,
            fusion_mano_seconds=fused - decoded,
            final_cpu_transfer_seconds=finished - fused,
            inference_seconds=finished - start,
            fps=total / (finished - start),
        ),
    )
    if device.type == "cuda":
        metadata["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    metadata.update(
        geometry_camera_source="calibration" if geometry_intrinsics is not None else "predicted",
        geometry_intrinsics_canvas=(
            geometry_intrinsics.tolist() if geometry_intrinsics is not None else None
        ),
        decoder_and_pnp_use_calibration=geometry_intrinsics is not None,
    )
    return (result, metadata)
