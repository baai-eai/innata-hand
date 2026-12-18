"""Plan a resize and its pixel-coordinate transform."""

import math

import numpy as np


def resize_plan(source_size, mode="long_edge_pad", *, long_edge=832, width=672, height=480):
    sw, sh = map(int, source_size)
    if min(sw, sh) <= 0:
        raise ValueError("Invalid video size")
    left = top = pad_x = pad_y = 0
    padding_policy = None
    if mode == "long_edge_pad":
        if long_edge < 64 or long_edge % 32:
            raise ValueError("Long edge must be a multiple of 32")
        scale = long_edge / max(sw, sh)
        rw, rh = (max(1, round(sw * scale)), max(1, round(sh * scale)))
        width, height = (math.ceil(rw / 32) * 32, math.ceil(rh / 32) * 32)
        if (width, height) == (832, 448):
            height = 480
            padding_policy = "832x448_to_832x480_border_only"
        pad_x, pad_y = ((width - rw) // 2, (height - rh) // 2)
        cw, ch = (sw, sh)
        filters = [
            f"scale={rw}:{rh}:flags=bilinear",
            "format=rgb24",
            f"pad={width}:{height}:{pad_x}:{pad_y}:color=black",
        ]
    elif mode == "center_crop":
        if width % 32 or height % 32 or min(width, height) < 64:
            raise ValueError("Canvas must be multiples of 32")
        ch, cw = (
            (sh, round(sh * width / height))
            if sw / sh > width / height
            else (round(sw * height / width), sw)
        )
        left, top = ((sw - cw) // 2, (sh - ch) // 2)
        rw, rh = (width, height)
        filters = [
            "format=rgb24",
            f"crop={cw}:{ch}:{left}:{top}:exact=1",
            f"scale={rw}:{rh}:flags=bilinear",
        ]
    else:
        raise ValueError(f"Unknown resize mode: {mode}")
    sx, sy = (rw / cw, rh / ch)
    tx, ty = (pad_x - sx * left + (sx - 1) / 2, pad_y - sy * top + (sy - 1) / 2)
    matrix = np.array([[sx, 0, tx], [0, sy, ty], [0, 0, 1.0]])
    plan = dict(
        size=[width, height],
        source_size=[sw, sh],
        resize_mode=mode,
        resized_content_size=[rw, rh],
        padding=[pad_x, pad_y, width - rw - pad_x, height - rh - pad_y],
        content_rect=[pad_x, pad_y, pad_x + rw, pad_y + rh],
        source_crop=[left, top, cw, ch],
        source_to_canvas=matrix.tolist(),
        canvas_to_source_matrix=np.linalg.inv(matrix).tolist(),
        crop_affine=[-tx / sx, -ty / sy, sx, sy],
        coordinate_convention="pixel_centers_half_pixel_resize",
        ffmpeg_filter=",".join(filters + ["setsar=1"]),
        expected_latent_grid=[height // 16, width // 16],
    )
    if padding_policy is not None:
        plan["canvas_padding_policy"] = padding_policy
    return plan
