"""FP8 linear layers backed by PyTorch CUDA operations."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class FP8Unavailable(RuntimeError):
    """The PyTorch FP8 matmul is unavailable on this device or input shape."""


def scaled_matmul(
    left: torch.Tensor, right: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
) -> torch.Tensor:
    try:
        return torch._scaled_mm(
            left, right, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.float16
        )
    except RuntimeError as error:
        message = str(error).lower()
        unsupported = (
            "not supported",
            "not implemented",
            "compute capability",
            "only supported",
            "no kernel image",
            "cublas_status_arch_mismatch",
            "cublas_status_not_supported",
            "unsupported gpu",
        )
        if (
            not isinstance(error, torch.OutOfMemoryError)
            and "out of memory" not in message
            and any(marker in message for marker in unsupported)
        ):
            raise FP8Unavailable(str(error).splitlines()[0]) from error
        raise


class FP8Linear(nn.Module):
    weight: torch.Tensor
    weight_scale: torch.Tensor
    bias: torch.Tensor | None

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        weight = linear.weight.detach().float()
        self.register_buffer("weight_scale", weight.abs().amax().clamp_min(1e-12) / 448)
        self.register_buffer(
            "weight", (weight / self.weight_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        )
        self.register_buffer(
            "bias", None if linear.bias is None else linear.bias.detach().to(torch.bfloat16)
        )
        self.in_features, self.out_features = (linear.in_features, linear.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).contiguous()
        flat = flat.float()
        scale = flat.abs().amax().clamp_min(1e-12) / 448
        quantized = (flat / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        rows = quantized.shape[0]
        quantized = F.pad(quantized, (0, 0, 0, -rows % 16))
        with torch.autocast(x.device.type, enabled=False):
            output = scaled_matmul(
                quantized,
                self.weight.t(),
                scale,
                self.weight_scale,
            )
        output = output[:rows].to(torch.bfloat16)
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*shape[:-1], self.out_features)


def install_fp8_linears(backbone: nn.Module) -> None:
    targets = [
        (name, layer)
        for name, layer in backbone.named_modules()
        if isinstance(layer, nn.Linear)
        and name.startswith("wan.blocks.")
        and (".ffn." in name or name.rsplit(".", 1)[-1] in {"q", "k", "v", "o"})
    ]
    if not targets:
        raise ValueError("No eligible transformer linear layers found")
    for name, layer in targets:
        backbone.set_submodule(name, FP8Linear(layer))
