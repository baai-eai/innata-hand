"""Find and load model weights, configs and MANO files."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from innata_hand.inference import PRECISIONS

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

PathLike = str | Path
_REQUIRED = (
    "model.safetensors",
    "encoder.safetensors",
    "context.safetensors",
    "config/network.json",
    "config/encoder.json",
)


def read_config(path: PathLike | None = None) -> dict[str, Any]:
    config: dict[str, Any] = dict(
        device="auto",
        precision="auto",
        cpu_threads=4,
        window_batch_size=1,
        overlay_backend="auto",
        overlay_encoder="auto",
        max_frames=0,
    )
    if path is not None:
        config.update(json.loads(Path(path).read_text()))
    if config["precision"] not in PRECISIONS:
        raise ValueError(f"Precision must be one of {', '.join(PRECISIONS)}")
    if int(config["window_batch_size"]) < 1 or int(config["max_frames"]) < 0:
        raise ValueError("Invalid batch size or frame limit")
    return config


def cache_root() -> Path:
    override = os.environ.get("INNATA_HAND_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "innata-hand"


def choose_device(request: str | torch.device = "auto") -> torch.device:
    if request == "auto":
        if torch.version.cuda is not None and torch.cuda.is_available():
            return torch.device("cuda:0")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(request)
    if device.type == "cpu":
        return torch.device("cpu")
    if device.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable in this PyTorch environment")
        if device.index not in (None, 0):
            raise ValueError("MPS device index must be 0")
        return torch.device("mps")
    if device.type != "cuda":
        raise ValueError("Device must be auto, cpu, mps or cuda")
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch environment")
    index = device.index if device.index is not None else torch.cuda.current_device()
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError("CUDA device index is out of range")
    return torch.device("cuda", index)


def local_directory(
    option: PathLike | None, config: dict[str, Any], key: str, environment: str
) -> Path | None:
    value = option or config.get(key) or os.environ.get(environment)
    return Path(value).expanduser().resolve() if value else None


def require_mano(directory: Path | None) -> Path:
    names = ("MANO_LEFT.npz", "MANO_RIGHT.npz")
    missing = (
        names if directory is None else tuple(n for n in names if not (directory / n).is_file())
    )
    if missing:
        location = f" in {directory}" if directory is not None else ""
        raise FileNotFoundError(
            f"Missing MANO files{location}: {', '.join(missing)}. "
            "Use --mano-dir or INNATA_HAND_MANO_DIR to point to the directory with both NPZ files. "
            "To convert MANO files from https://mano.is.tue.mpg.de/download.php, "
            "see 'innata-hand-prepare-mano --help'."
        )
    assert directory is not None
    return directory


@dataclass(frozen=True)
class ModelFiles:
    root: Path


def require_weights(directory: Path | None) -> ModelFiles:
    if directory is None:
        raise FileNotFoundError(
            "Set --weights-dir or INNATA_HAND_WEIGHTS_DIR to the directory with the model weights and configs"
        )
    missing = [name for name in _REQUIRED if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing weights or configs in {directory}: {', '.join(missing)}")
    return ModelFiles(directory)


def load_network(
    files: ModelFiles, mano_dir: Path, device: torch.device, cpu_threads: int, *, dtype: torch.dtype
):
    from innata_hand.geometry.mano import BatchedMANO
    from innata_hand.models.components.backbone import FeatureBackbone
    from innata_hand.models.network import InnataHandModel

    torch.set_num_threads(cpu_threads)
    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    torch.set_float32_matmul_precision("highest")
    context = load_file(str(files.root / "context.safetensors"))["context"]
    if context.ndim == 2:
        context = context[None]
    backbone = FeatureBackbone(
        json.loads((files.root / "config/network.json").read_text()), context, dtype=dtype
    )
    net = InnataHandModel(backbone, BatchedMANO(mano_dir))
    state = load_file(str(files.root / "model.safetensors"))
    if any(name.startswith("mano.") for name in state):
        raise ValueError("model.safetensors contains embedded MANO tensors")
    expected_missing = {f"mano.{name}" for name in net.mano.state_dict()}
    missing, unexpected = net.load_state_dict(state, strict=False, assign=True)
    if set(missing) != expected_missing or unexpected:
        raise ValueError(
            f"Model tensors do not match the architecture. "
            f"Missing: {sorted(set(missing) - expected_missing)}. Unexpected: {sorted(unexpected)}."
        )
    del state
    net.requires_grad_(False).eval().to(
        device, dtype=torch.float32 if dtype == torch.float32 else None
    )
    freqs = net.backbone.wan.freqs
    net.backbone.wan.freqs = freqs.to(
        device=device, dtype=torch.complex64 if device.type == "mps" else freqs.dtype
    )
    net.backbone.prepare_conditioning()
    return net


def load_vae(files: ModelFiles, device: torch.device, *, dtype: torch.dtype):
    from diffusers import AutoencoderKLWan

    with torch.device("meta"):
        vae: Any = AutoencoderKLWan.from_config(
            json.loads((files.root / "config/encoder.json").read_text())
        )
    state = load_file(str(files.root / "encoder.safetensors"))
    required = {name for name in vae.state_dict() if name.startswith(("encoder.", "quant_conv."))}
    if set(state) != required:
        raise ValueError("Encoder tensors do not match the architecture")
    state = {name: value.to(dtype) for name, value in state.items()}
    vae.load_state_dict(state, strict=False, assign=True)
    vae.decoder = vae.post_quant_conv = torch.nn.Identity()
    vae._cached_conv_counts["decoder"] = 0
    vae.clear_cache()
    return vae.requires_grad_(False).eval().to(device)
