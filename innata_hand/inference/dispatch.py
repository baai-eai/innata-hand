"""Select inference precision for the active PyTorch device."""

from __future__ import annotations

import threading
from contextlib import nullcontext
from functools import lru_cache
from typing import Literal

import torch
from torch.nn import functional as F

from innata_hand.inference.torch_fp8 import FP8Unavailable, scaled_matmul

Precision = Literal["fp8", "bf16", "fp32"]
INFERENCE_SESSION_LOCK = threading.RLock()


def device_context(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" else nullcontext()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@lru_cache(maxsize=16)
@torch.inference_mode()
def fp8_unavailable(device: torch.device) -> str | None:
    if not hasattr(torch, "_scaled_mm"):
        return "PyTorch does not expose the FP8 matmul operator"

    inputs = torch.ones((32, 32), device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    scale = torch.ones((), device=device)
    try:
        output = scaled_matmul(inputs, inputs.T, scale, scale)
        if bool(torch.all(output == 32)):
            return None
        return "PyTorch FP8 matmul probe returned an unexpected result"
    except FP8Unavailable as error:
        return str(error)


@lru_cache(maxsize=1)
@torch.inference_mode()
def mps_bf16_unavailable() -> str | None:
    device = torch.device("mps")
    try:
        volume = torch.ones((1, 1, 3, 3, 3), device=device, dtype=torch.bfloat16)
        kernel = torch.ones_like(volume, dtype=torch.float32)
        tokens = torch.ones((1, 1, 8, 8), device=device, dtype=torch.float32)
        weight = torch.ones((8, 8), device=device, dtype=torch.bfloat16)
        with torch.autocast("mps", dtype=torch.bfloat16):
            outputs = (
                F.conv3d(volume, kernel),
                F.linear(tokens, weight),
                F.scaled_dot_product_attention(tokens, tokens, tokens),
            )
        if all(x.dtype == torch.bfloat16 and bool(torch.isfinite(x).all()) for x in outputs):
            return None
    except (RuntimeError, TypeError) as error:
        if isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower():
            raise
        return f"MPS BF16 probe failed: {str(error).splitlines()[0]}"
    return "MPS BF16 probe did not produce finite BF16 outputs"


def select_precision(
    requested: str, device: torch.device, *, allow_fp8: bool
) -> tuple[Precision, str | None]:
    if requested == "fp32":
        return "fp32", None
    if not allow_fp8 and requested == "fp8":
        raise ValueError("--precision fp8 conflicts with disabled FP8 selection")
    if device.type != "cuda":
        if requested == "fp8":
            raise FP8Unavailable("FP8 inference requires CUDA")
        if device.type == "cpu":
            return "fp32", "CPU inference uses FP32" if requested == "bf16" else None
        reason = mps_bf16_unavailable()
        return ("bf16", None) if reason is None else ("fp32", reason)

    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            if requested == "fp8":
                raise FP8Unavailable(
                    "FP8 inference needs native BF16 support for the video encoder"
                )
            return "fp32", f"{device} lacks native BF16 support"
        if requested == "bf16":
            return "bf16", None
        if not allow_fp8:
            return "bf16", "FP8 selection is disabled"
        reason = fp8_unavailable(device)
    if reason is None:
        return "fp8", None
    if requested == "fp8":
        raise FP8Unavailable(reason)
    return "bf16", reason
