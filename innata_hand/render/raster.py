from functools import lru_cache
from math import ceil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from innata_hand.render.indicators import JOINT_OUTLINE

HAND_MASK = 1
OUTLINE_MASK = 2


@lru_cache(maxsize=24)
def label_font(width, height):
    size = max(8, round(14 * min(width, height) / 480))
    font = ImageFont.load_default(size=size)
    if isinstance(font, ImageFont.FreeTypeFont):
        setattr(font, "getmask2", lru_cache(maxsize=64)(font.getmask2))
    return font


def label_layout(title, label, font, width, height=None):
    size = getattr(font, "size", 10)
    padding = max(4, round(6 * size / 14))
    gap = max(2, round(4 * size / 14))
    line_height = sum(font.getmetrics())
    available = max(1, width - 2 * padding)

    def wrap(text):
        if font.getlength(text) <= available:
            return [text]
        lines, line = ([], "")
        for word in text.split():
            candidate = f"{line} {word}" if line else word
            if line and font.getlength(candidate) > available:
                lines.append(line)
                line = word
            else:
                line = candidate
        if line:
            lines.append(line)
        return lines

    title_lines = wrap(title)
    lines = title_lines + (wrap(label) if label is not None else [])
    panel_width = min(width, ceil(max((font.getlength(line) for line in lines))) + 2 * padding)
    panel_height = 2 * padding + len(lines) * line_height + (len(lines) - 1) * gap
    if height is not None:
        panel_height = min(height, panel_height)
    return dict(
        width=panel_width,
        height=panel_height,
        padding=padding,
        gap=gap,
        line_height=line_height,
        lines=lines,
        title_lines=len(title_lines),
    )


class RGBCanvas:
    def __init__(self, rgb):
        self.rgb = np.asarray(rgb)
        if self.rgb.ndim != 3 or self.rgb.shape[-1] != 3:
            self.rgb = np.asarray(Image.fromarray(self.rgb).convert("RGB"))
        if not self.rgb.flags.writeable:
            self.rgb = self.rgb.copy()
        self.height, self.width = self.rgb.shape[:2]

    def crop(self, box):
        left, top, right, bottom = box
        return Image.fromarray(self.rgb[top:bottom, left:right])

    def paste(self, patch, position):
        left, top = position
        self.rgb[top : top + patch.height, left : left + patch.width] = np.asarray(patch)


class PillowCanvas:
    def __init__(self, rgb):
        self.image = Image.fromarray(rgb)
        if self.image.mode != "RGB":
            self.image = self.image.convert("RGB")
        self.width, self.height = self.image.size

    @property
    def rgb(self):
        return np.asarray(self.image)

    def crop(self, box):
        return self.image.crop(box)

    def paste(self, patch, position):
        self.image.paste(patch, position)


def joint_radius(width, height):
    return max(3, round(3 * min(width, height) / 480))


def draw_skeleton_roi(canvas, uv, valid, edges, color):
    width, height = canvas.width, canvas.height
    if isinstance(canvas, PillowCanvas):
        _paint_skeleton(
            ImageDraw.Draw(canvas.image), uv, valid, edges, color, JOINT_OUTLINE, width, height
        )
        return
    points = uv[valid]
    if not len(points):
        return
    margin = joint_radius(width, height) + 1
    left = max(0, int(np.floor(points[:, 0].min())) - margin)
    top = max(0, int(np.floor(points[:, 1].min())) - margin)
    right = min(width, int(np.ceil(points[:, 0].max())) + margin + 1)
    bottom = min(height, int(np.ceil(points[:, 1].max())) + margin + 1)
    if right <= left or bottom <= top:
        return
    patch = canvas.crop((left, top, right, bottom))
    _paint_skeleton(
        ImageDraw.Draw(patch),
        uv,
        valid,
        edges,
        color,
        JOINT_OUTLINE,
        width,
        height,
        origin=(left, top),
    )
    canvas.paste(patch, (left, top))


def draw_labels_roi(canvas, title, label, font):
    if isinstance(canvas, PillowCanvas):
        _paint_labels(ImageDraw.Draw(canvas.image), title, label, font, canvas.width, canvas.height)
        return
    layout = label_layout(title, label, font, canvas.width, canvas.height)
    patch = canvas.crop((0, 0, layout["width"], layout["height"]))
    painter = ImageDraw.Draw(patch)
    _paint_labels(painter, title, label, font, canvas.width, canvas.height)
    canvas.paste(patch, (0, 0))


def _paint_skeleton(painter, uv, valid, edges, fill, outline, width, height, *, origin=(0, 0)):
    scale = min(width, height) / 480
    radius = joint_radius(width, height)
    points = uv - origin
    for a, b in edges:
        if valid[a] and valid[b]:
            painter.line(
                [tuple(points[a]), tuple(points[b])], fill=fill, width=max(1, round(2 * scale))
            )
    inside = valid & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    for x, y in points[inside]:
        painter.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=fill,
            outline=outline,
            width=max(1, round(scale)),
        )


def _paint_labels(painter, title, label, font, width, height=None):
    layout = label_layout(title, label, font, width, height)
    painter.rectangle((0, 0, layout["width"] - 1, layout["height"] - 1), fill=(12, 15, 20))
    for index, line in enumerate(layout["lines"]):
        y = layout["padding"] + index * (layout["line_height"] + layout["gap"])
        painter.text((layout["padding"], y), line, fill="white", font=font)
