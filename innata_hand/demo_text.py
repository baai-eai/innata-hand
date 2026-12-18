"""English and Simplified Chinese copy for the Gradio app."""

DEFAULT_LANGUAGE = "zh-CN"

COPY = {
    "intro": (
        "# Innata-0-Hand\nUpload a video to reconstruct 3D hand motion and preview the overlay.",
        "# Innata-0-Hand\n上传视频，重建双手的三维运动并预览叠加效果。",
    ),
    "video": ("Video", "视频"),
    "preview": ("Input preview", "输入预览"),
    "output": ("Reconstruction", "重建结果"),
    "resize": ("Resize mode", "缩放方式"),
    "center_crop": ("Center crop", "中心裁剪"),
    "long_edge_pad": ("Keep the full widescreen frame", "保留完整宽屏画面"),
    "overlay": ("Overlay", "叠加方式"),
    "joints": ("Joints", "关节"),
    "mesh": ("Mesh", "网格"),
    "anchors": ("2D keypoints", "二维关键点"),
    "threshold": ("Display threshold", "显示阈值"),
    "size_empty": (
        "Upload a video to see its inference resolution.",
        "上传视频后可查看推理分辨率。",
    ),
    "size": (
        "Input {source[0]}×{source[1]} · Inference {target[0]}×{target[1]}. The overlay matches the input resolution.",
        "输入 {source[0]}×{source[1]} · 推理 {target[0]}×{target[1]}。叠加视频保持原分辨率。",
    ),
    "settings": ("More settings", "更多设置"),
    "limit": ("Frame limit (0 for all frames)", "最大帧数（0 为全部）"),
    "geometry_camera": ("Inference intrinsics K", "推理相机内参 K"),
    "geometry_help": (
        "Enter K in pixels of the undistorted input video. The model estimates K if you leave this blank. Run inference again after changing K.",
        "填写去畸变后视频的相机内参（单位为像素）。留空由模型估计。修改后请重新推理。",
    ),
    "display_camera": ("Overlay intrinsics K", "叠加显示内参 K"),
    "display_help": (
        "Leave blank to use the same intrinsics as inference.",
        "留空则沿用推理时的内参。",
    ),
    "consistency": ("Global consistency", "全局一致化"),
    "consistency_help": (
        "Estimate one shape per hand and one set of camera intrinsics for the entire clip. If you supplied intrinsics for inference, they stay fixed. Clear overlay intrinsics before enabling.",
        "为左右手分别估计一套手形参数，整段视频共用一组相机内参。若已指定推理内参，则保持不变。开启前请清空叠加显示内参。",
    ),
    "predict": ("Run inference", "运行推理"),
    "redraw": ("Redraw overlay", "重绘叠加视频"),
    "unload": ("Unload model", "卸载模型"),
    "downloads": ("Download results", "下载结果"),
    "upload_first": ("Upload a video first.", "请先上传视频。"),
    "predict_first": ("Run inference first.", "请先运行推理。"),
    "error": ("Operation failed: {error}", "操作失败：{error}"),
    "redrawn": ("Overlay updated.", "叠加视频已更新。"),
    "unloaded": ("Model unloaded.", "模型已卸载。"),
    "complete": (
        "{frames} frames · Inference {seconds:.2f}s · {fps:.2f} FPS",
        "完成 {frames} 帧 · 推理 {seconds:.2f}s · {fps:.2f} FPS",
    ),
    "load_seconds": ("Load", "加载"),
    "prepare_warmup_seconds": ("Setup", "准备"),
    "render_seconds": ("Render", "绘制"),
    "total_seconds": ("Total", "总耗时"),
    "calibrated": ("Calibrated camera", "指定内参"),
    "estimated": ("Estimated intrinsics", "模型估计的内参"),
    "fallback": ("Precision fallback: {reason}", "精度回退：{reason}"),
}

PROGRESS_EN = {
    "统计视频帧数": "Counting video frames",
    "加载模型": "Loading model",
    "加载视频编码器": "Loading video encoder",
    "准备 FP8 推理": "Preparing FP8 inference",
    "切换到": "Switching to",
    "视频编码": "Encoding video",
    "窗口推理": "Processing window",
    "融合结果": "Merging windows",
    "传输结果": "Transferring results",
    "保存预测参数": "Saving predictions",
    "统一整段视频的手形和相机": "Refining hand shape and camera",
    "绘制叠加视频": "Rendering overlay",
    "绘制": "Rendering",
    "处理完成": "Done",
}


def translate(key: str, language: str) -> str:
    english, chinese = COPY[key]
    return english if language == "en" else chinese


def progress_text(message: str, language: str) -> str:
    if language != "en":
        return message
    if message in PROGRESS_EN:
        return PROGRESS_EN[message]
    prefix, padding, suffix = message.partition(" ")
    if prefix in ("融合结果", "传输结果"):
        return PROGRESS_EN[prefix]
    return f"{PROGRESS_EN.get(prefix, prefix)}{padding}{suffix}"
