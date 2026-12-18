"""Composite hand overlays into NV12 frames with PyTorch."""

import torch

from innata_hand.render.indicators import COLORS, JOINT_OUTLINE
from innata_hand.render.raster import OUTLINE_MASK


def _rgb_to_yuv(rgb, kr, kb, full):
    red, green, blue = rgb.float().unbind(-1)
    y = kr * red + (1.0 - kr - kb) * green + kb * blue
    u = (blue - y) / (2.0 * (1.0 - kb))
    v = (red - y) / (2.0 * (1.0 - kr))
    if full:
        return torch.stack((y, u + 128.0, v + 128.0), dim=-1)
    return torch.stack(
        (y * (219.0 / 255.0) + 16.0, u * (224.0 / 255.0) + 128.0, v * (224.0 / 255.0) + 128.0),
        dim=-1,
    )


def _mesh_alpha(raster, altitudes):
    batch, height, width, _ = raster.shape
    face_index = raster[..., 3].long() - 1
    gather_index = face_index.clamp_min(0).reshape(batch, -1, 1).expand(-1, -1, 3)
    heights = altitudes.gather(1, gather_index).reshape(batch, height, width, 3)
    b0, b1 = raster[..., :2].unbind(-1)
    edge = torch.stack((b0, b1, 1.0 - b0 - b1), dim=-1).mul(heights).amin(dim=-1)
    return torch.where(face_index < 0, 0.0, torch.where(edge <= 0.75, 130 / 255, 90 / 255))


def _encode_bytes(values):
    return (values + 0.5).floor_().clamp_(0, 255).to(torch.uint8)


def composite_nv12(
    y,
    uv,
    raster,
    altitudes,
    skeleton,
    text,
    box,
    bars,
    bar_top,
    *,
    matrix,
    full,
):
    batch, height, width = y.shape
    left, top, region_width, region_height = box
    region_width = min(region_width, width - left)
    region_height = min(region_height, height - top)
    kr, kb = (0.2126, 0.0722) if matrix == 1 else (0.299, 0.114)

    chroma = uv.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    pixels = torch.cat((y.unsqueeze(-1), chroma), dim=-1).float()
    region = pixels[:, top : top + region_height, left : left + region_width]
    masks = skeleton.unflatten(0, (batch, 2))[:, :, :region_height, :region_width]
    mesh = None
    if raster is not None:
        mesh = _mesh_alpha(raster[:, :region_height, :region_width], altitudes)
        mesh = mesh.unflatten(0, (batch, 2))

    colors = _rgb_to_yuv(torch.tensor((*COLORS, JOINT_OUTLINE), device=y.device), kr, kb, full)
    for hand in range(2):
        mask = masks[:, hand]
        color = torch.where(mask[..., None] == OUTLINE_MASK, colors[2], colors[hand])
        alpha = (mask != 0).float() if mesh is None else torch.where(mask != 0, 1.0, mesh[:, hand])
        region.lerp_(color, alpha.unsqueeze(-1))

    def blend(panel, left, top):
        panel = panel[:, max(0, -top) : height - top, : width - left]
        top = max(0, top)
        panel_height, panel_width = panel.shape[1:3]
        area = pixels[:, top : top + panel_height, left : left + panel_width]
        color = _rgb_to_yuv(panel[..., :3], kr, kb, full)
        area.lerp_(color, panel[..., 3:].float() / 255)

    blend(text, 0, 0)
    bar_width = bars.shape[3]
    if bar_top < height:
        blend(bars[:, 0], 0, bar_top)
        blend(bars[:, 1], width - bar_width, bar_top)

    y.copy_(_encode_bytes(pixels[..., 0]))
    chroma = pixels[..., 1:].unflatten(1, (-1, 2)).unflatten(3, (-1, 2)).mean(dim=(2, 4))
    uv.copy_(_encode_bytes(chroma))
