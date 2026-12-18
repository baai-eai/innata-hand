import numpy as np
from PIL import Image, ImageDraw

COLORS = ((30, 235, 140), (255, 80, 175))
JOINT_OUTLINE = (18, 21, 28)


def overlay_prefix(mode: str) -> str:
    return f"{mode.title()} | Frame "


def overlay_caption(metadata, mode: str, *, camera_valid: bool) -> str:
    if mode == "anchors":
        return "Bars: hand presence"
    if not camera_valid:
        return "Camera unavailable | Bars: hand presence"
    camera = {
        "supplied": "Display calibration",
        "calibrated_parametric_pinhole": "Calibrated camera",
        "predicted_parametric_pinhole": "Predicted camera",
        "global_postprocessed_parametric_pinhole": "Shared predicted camera",
    }.get(metadata.get("overlay_camera"), "Estimated camera")
    return f"{camera} | Bars: hand presence"


def set_overlay_indicators(metadata):
    metadata["overlay_indicators"] = dict(
        hand_bar_field="existence_prob",
        hand_order=["left", "right"],
        bar_range=[0, 1],
        joint_color="hand",
        joint_marker="outlined_circle",
        prediction_modified=False,
    )


def bar_panels(probabilities, width, height, font):
    pad = max(2, round(font.size * 0.25))
    numeric = width >= 160
    pw = min(width // 4, max(12, int(np.ceil(font.getlength("100%"))) + 2 * pad))
    ph = max(16, min(height, round(height * 0.65)))
    top = (height - ph) // 2
    panels = []
    for hand, probability in enumerate(probabilities):
        image = Image.new("RGBA", (pw, ph), (12, 15, 20, 175))
        draw = ImageDraw.Draw(image)
        line = sum(font.getmetrics())
        label = "L" if hand == 0 else "R"
        draw.text(((pw - font.getlength(label)) / 2, 1), label, fill=COLORS[hand], font=font)
        y0 = min(ph - 2, line + pad)
        y1 = max(y0, ph - (line + pad if numeric else pad) - 1)
        bw = max(3, round(min(width, height) * 8 / 480))
        x0 = max(1, (pw - bw) // 2)
        x1 = min(pw - 2, x0 + bw - 1)
        draw.rectangle((x0, y0, x1, y1), fill=(65, 70, 80, 255))
        valid = np.isfinite(probability)
        value = float(np.clip(probability, 0, 1)) if valid else 0
        filled = round((y1 - y0 + 1) * value)
        if filled:
            draw.rectangle((x0, y1 - filled + 1, x1, y1), fill=(*COLORS[hand], 255))
        if numeric:
            text = f"{value:.0%}" if valid else "--"
            draw.text(
                ((pw - font.getlength(text)) / 2, ph - line - 1), text, fill="white", font=font
            )
        panels.append(np.asarray(image))
    return (np.stack(panels), top)


def draw_bars(canvas, probabilities, font):
    panels, top = bar_panels(probabilities, canvas.width, canvas.height, font)
    for hand, pixels in enumerate(panels):
        image = Image.fromarray(pixels)
        left = 0 if hand == 0 else canvas.width - image.width
        background = canvas.crop((left, top, left + image.width, top + image.height)).convert(
            "RGBA"
        )
        canvas.paste(Image.alpha_composite(background, image).convert("RGB"), (left, top))
