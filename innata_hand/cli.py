"""Reconstruct 3D hand motion in camera coordinates from a video."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from innata_hand.inference import PRECISIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", help="Inference device (auto, cuda:0, mps or cpu)")
    parser.add_argument("--weights-dir", type=Path, help="Directory with model weights and configs")
    parser.add_argument(
        "--mano-dir", type=Path, help="Directory with MANO_LEFT.npz and MANO_RIGHT.npz"
    )
    parser.add_argument("--precision", choices=PRECISIONS)
    parser.add_argument(
        "--resize-mode", choices=("center_crop", "long_edge_pad"), default="center_crop"
    )
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--overlay", choices=("anchors", "joints", "mesh"), default="joints")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--camera-json", type=Path, help="Overlay camera intrinsics in original-video pixels"
    )
    parser.add_argument(
        "--geometry-camera-json",
        type=Path,
        help="Fixed camera intrinsics for 3D inference, in original-video pixels",
    )
    parser.add_argument("--global-consistency", action="store_true")
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument(
        "--no-fp8", "--no-compile", action="store_true", help="Disable FP8 selection"
    )
    parser.add_argument("--window-batch-size", type=int)
    parser.add_argument(
        "--rerender", type=Path, help="Output directory from a previous inference run"
    )
    args = parser.parse_args()
    if args.rerender and args.geometry_camera_json:
        parser.error(
            "--geometry-camera-json cannot be used with --rerender. Run inference to set a new camera."
        )
    from innata_hand.pipeline import InnataHandPredictor

    predictor = InnataHandPredictor(
        args.config,
        args.device,
        precision=args.precision,
        weights_dir=args.weights_dir,
        mano_dir=args.mano_dir,
    )
    if args.no_fp8:
        predictor.config["allow_fp8"] = False
    if args.window_batch_size is not None:
        if args.window_batch_size < 1:
            parser.error("window batch size must be positive")
        predictor.config["window_batch_size"] = args.window_batch_size
    k = json.loads(args.camera_json.read_text()) if args.camera_json else None
    geometry_k = (
        json.loads(args.geometry_camera_json.read_text()) if args.geometry_camera_json else None
    )
    common: dict[str, Any] = dict(
        overlay_mode=args.overlay,
        threshold=args.threshold,
        intrinsics=k,
        global_correction=args.global_consistency,
    )
    if args.rerender:
        result = predictor.rerender(args.video, args.rerender, **common)
    else:
        output = args.output or Path.cwd() / "outputs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        result = predictor.run(
            args.video,
            output,
            resize_mode=args.resize_mode,
            max_frames=args.max_frames,
            render_overlay=not args.no_overlay,
            geometry_intrinsics=geometry_k,
            **common,
        )
    summary = result["summary"]
    print(
        json.dumps(
            {
                **{k: v for k, v in result.items() if k != "summary"},
                **{
                    key: summary[key]
                    for key in (
                        "precision",
                        "inference_backend",
                        "device",
                        "gpu",
                        "precision_fallback_reason",
                    )
                    if key in summary
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
