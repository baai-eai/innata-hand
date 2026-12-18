"""Gradio demo for hand reconstruction and overlay rendering."""

import argparse
import os
from datetime import datetime
from pathlib import Path

from innata_hand.demo_text import DEFAULT_LANGUAGE, progress_text, translate
from innata_hand.inference import PRECISIONS
from innata_hand.resources import PathLike, cache_root
from innata_hand.video.decode import probe_video

OUTPUTS = Path.cwd() / "outputs"
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("GRADIO_TEMP_DIR", str(cache_root() / "uploads"))


def build_app(
    config: PathLike | None = None,
    device: str | None = None,
    precision: str | None = None,
    *,
    weights_dir: PathLike | None = None,
    mano_dir: PathLike | None = None,
):
    import gradio as gr

    from innata_hand.pipeline import InnataHandPredictor, video_plan

    predictor = InnataHandPredictor(
        config, device, precision=precision, weights_dir=weights_dir, mano_dir=mano_dir
    )

    def layout(video, policy, language):
        if not video:
            return translate("size_empty", language)
        try:
            plan = video_plan(probe_video(video)["source_size"], policy)
            return translate("size", language).format(
                source=plan["source_size"], target=plan["size"]
            )
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(translate("error", language).format(error=error)) from error

    def status(m, language):
        if m is None:
            return ""
        if isinstance(m, str):
            return translate(m, language)
        t = m["timings"]
        text = translate("complete", language).format(
            frames=m["frames"], seconds=t["inference_seconds"], fps=t["fps"]
        )
        details = [
            f"{translate(name, language)} {t[name]:.2f}s"
            for name in (
                "load_seconds",
                "prepare_warmup_seconds",
                "render_seconds",
                "total_seconds",
            )
            if name in t
        ]
        camera = "calibrated" if m.get("geometry_camera_source") == "calibration" else "estimated"
        details.append(translate(camera, language))
        if m.get("inference_backend"):
            device = m.get("gpu") or m["device"]
            details.append(f"{m['precision'].upper()} · {m['inference_backend']} · {device}")
        if m.get("precision_fallback_reason"):
            details.append(
                translate("fallback", language).format(reason=m["precision_fallback_reason"])
            )
        return text + "\n\n" + " · ".join(details)

    def predict(
        video,
        policy,
        mode,
        threshold,
        limit,
        camera,
        correction,
        geometry_camera=None,
        language=DEFAULT_LANGUAGE,
        progress=gr.Progress(),
    ):
        if not video:
            raise gr.Error(translate("upload_first", language))
        folder = OUTPUTS / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        try:
            result = predictor.run(
                video,
                folder,
                resize_mode=policy,
                overlay_mode=mode,
                threshold=threshold,
                max_frames=int(limit),
                intrinsics=camera,
                geometry_intrinsics=geometry_camera,
                global_correction=correction,
                progress=lambda value, text: progress(value, desc=progress_text(text, language)),
            )
        except (OSError, ValueError, RuntimeError) as error:
            detail = "\n".join([str(error), *getattr(error, "__notes__", ())])
            raise gr.Error(translate("error", language).format(error=detail)) from error
        return (
            result["overlay"],
            [result["prediction"], result["metadata"], result["overlay"]],
            status(result["summary"], language),
            result["raw_directory"],
            result["summary"],
        )

    def redraw(
        video,
        folder,
        mode,
        threshold,
        camera,
        correction,
        language=DEFAULT_LANGUAGE,
        progress=gr.Progress(),
    ):
        if not folder or not video:
            raise gr.Error(translate("predict_first", language))
        try:
            result = predictor.rerender(
                video,
                folder,
                overlay_mode=mode,
                threshold=threshold,
                intrinsics=camera,
                global_correction=correction,
                progress=lambda value, text: progress(value, desc=progress_text(text, language)),
            )
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(translate("error", language).format(error=error)) from error
        return (
            result["overlay"],
            [result["prediction"], result["metadata"], result["overlay"]],
            status("redrawn", language),
            "redrawn",
        )

    def unload(language=DEFAULT_LANGUAGE):
        predictor.unload()
        return status("unloaded", language), "unloaded"

    localized = {}

    def control(component, copy_keys, *, options: tuple[str, ...] = (), **settings):
        def properties(language):
            props: dict[str, str | list[tuple[str, str]]] = {
                name: translate(key, language) for name, key in copy_keys.items()
            }
            if options:
                props["choices"] = [(translate(key, language), key) for key in options]
            return props

        widget = component(**properties(DEFAULT_LANGUAGE), **settings)
        localized[widget] = properties
        return widget

    def switch_language(language, video, policy, message):
        return (
            *(gr.update(**properties(language)) for properties in localized.values()),
            layout(video, policy, language),
            status(message, language),
        )

    with gr.Blocks(title="Innata-0-Hand") as demo:
        control(gr.Markdown, {"value": "intro"})
        language = gr.Radio(
            choices=[("English", "en"), ("简体中文", "zh-CN")],
            value=DEFAULT_LANGUAGE,
            label="Language / 语言",
        )
        with gr.Row():
            with gr.Column():
                video = control(
                    gr.File,
                    {"label": "video"},
                    file_types=[".mp4", ".mov", ".MOV", ".mkv", ".avi", ".webm", ".m4v"],
                    type="filepath",
                )
                preview = control(gr.Video, {"label": "preview"}, format="mp4", interactive=False)
            output = control(gr.Video, {"label": "output"}, interactive=False)
        with gr.Row():
            policy = control(
                gr.Radio,
                {"label": "resize"},
                options=("center_crop", "long_edge_pad"),
                value="center_crop",
            )
            mode = control(
                gr.Dropdown,
                {"label": "overlay"},
                options=("joints", "mesh", "anchors"),
                value="joints",
            )
            threshold = control(
                gr.Slider, {"label": "threshold"}, minimum=0, maximum=1, value=0.5, step=0.05
            )
        size_info = gr.Markdown(translate("size_empty", DEFAULT_LANGUAGE))
        with control(gr.Accordion, {"label": "settings"}, open=False):
            limit = control(gr.Number, {"label": "limit"}, value=0, minimum=0, precision=0)
            geometry_camera = control(
                gr.Textbox,
                {"label": "geometry_camera", "info": "geometry_help"},
                placeholder="[[fx,0,cx],[0,fy,cy],[0,0,1]]",
            )
            camera = control(
                gr.Textbox,
                {"label": "display_camera", "info": "display_help"},
                placeholder="[[fx,0,cx],[0,fy,cy],[0,0,1]]",
            )
            correction = control(
                gr.Checkbox,
                {"label": "consistency", "info": "consistency_help"},
                value=False,
            )
        with gr.Row():
            run = control(gr.Button, {"value": "predict"}, variant="primary")
            redraw_button = control(gr.Button, {"value": "redraw"})
            release = control(gr.Button, {"value": "unload"})
        info = gr.Markdown()
        downloads = control(
            gr.File, {"label": "downloads"}, file_count="multiple", interactive=False
        )
        state = gr.State(None)
        message = gr.State(None)
        language.input(
            switch_language,
            [language, video, policy, message],
            [*localized, size_info, info],
            queue=False,
            api_visibility="private",
        )
        video.change(lambda path: path, video, preview, queue=False, api_visibility="private")
        video.change(
            layout, [video, policy, language], size_info, queue=False, api_visibility="private"
        )
        video.change(lambda: None, outputs=state, queue=False, api_visibility="private")
        policy.input(
            layout, [video, policy, language], size_info, queue=False, api_visibility="private"
        )
        message.change(status, [message, language], info, queue=False, api_visibility="private")
        run.click(
            predict,
            [video, policy, mode, threshold, limit, camera, correction, geometry_camera, language],
            [output, downloads, info, state, message],
            concurrency_id="model",
            concurrency_limit=1,
            api_name="predict",
        )
        redraw_button.click(
            redraw,
            [video, state, mode, threshold, camera, correction, language],
            [output, downloads, info, message],
            concurrency_id="model",
            concurrency_limit=1,
            api_name="rerender",
        )
        release.click(
            unload,
            language,
            [info, message],
            concurrency_id="model",
            concurrency_limit=1,
            api_name="unload",
        )
    demo.queue(default_concurrency_limit=1)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", help="Inference device (auto, cuda:0, mps or cpu)")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--mano-dir", type=Path)
    parser.add_argument("--precision", choices=PRECISIONS)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    OUTPUTS.mkdir(exist_ok=True)
    build_app(
        args.config,
        args.device,
        args.precision,
        weights_dir=args.weights_dir,
        mano_dir=args.mano_dir,
    ).launch(
        share=False,
        server_name=args.host,
        server_port=args.port,
        allowed_paths=[str(OUTPUTS)],
        show_error=True,
    )


if __name__ == "__main__":
    main()
