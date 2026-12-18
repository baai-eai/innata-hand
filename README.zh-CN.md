# Innata-0-Hand

[English](README.md) · **简体中文**

Innata-0-Hand 是我们用于预处理 Innata-0 第一视角视频数据的三维手部重建模型。它输出相机坐标系下的双手关节和网格，以及 MANO 参数和相机内参。

[![Innata-0-Hand 和智源研究院标志，下方是 EgoDex 和 Ego4D 的演示，左边为关节叠加，右边为网格叠加](demo_data/overlay-demo.jpg)](demo_data/overlay-demo.mp4)

[播放叠加演示](demo_data/overlay-demo.mp4)

## 快速开始

请使用 Python 3.11 及以上版本、FFmpeg 5.1 及以上版本（`ffmpeg` 和 `ffprobe`），并安装适合本机的 PyTorch。程序默认优先使用 CUDA，其次是 Apple Metal（MPS），最后是 CPU。

```bash
pip install -e '.[demo]'
```

### 🤗 下载模型权重

将模型权重和配置下载到本地目录。 [Hugging Face 上的 Innata-0-Hand](https://huggingface.co/BAAI/Innata-0-Hand)

```bash
pip install -U huggingface_hub
hf download BAAI/Innata-0-Hand --local-dir ./innata-0-hand-weights
```

通过 `INNATA_HAND_WEIGHTS_DIR` 或 `--weights-dir` 指定该目录。目录需要包含 `model.safetensors`、`encoder.safetensors`、`context.safetensors`、`config/network.json` 和 `config/encoder.json`。

### 准备 MANO

下载左右手模型，再转换成 `MANO_LEFT.npz` 和 `MANO_RIGHT.npz`。 [MANO 下载](https://mano.is.tue.mpg.de/download.php) · [许可条款](THIRD_PARTY.md)

```bash
innata-hand-prepare-mano --src /path/to/mano_v1_2/models --dst /path/to/local/mano
```

已有兼容的 NPZ 文件可以直接使用。也可以用 `python innata_hand/prepare_mano.py` 运行转换脚本，只需要 Python 和 NumPy。

### 运行示例

`demo_data/` 里有 EgoDex、Ego4D 两段视频及各自的相机 JSON 文件。Ego4D 视频已去畸变，并附有对应内参。

```bash
export INNATA_HAND_WEIGHTS_DIR=./innata-0-hand-weights
export INNATA_HAND_MANO_DIR=/path/to/local/mano

for clip in egodex ego4d; do
  result_dir="outputs/demo/$clip"

  innata-hand "demo_data/$clip.mp4" \
    --geometry-camera-json "demo_data/$clip-camera.json" \
    --global-consistency --overlay joints --output "$result_dir"
  cp "$result_dir/consistent/overlay.mp4" "$result_dir/joints.mp4"

  innata-hand "demo_data/$clip.mp4" \
    --rerender "$result_dir" --global-consistency --overlay mesh
  cp "$result_dir/consistent/overlay.mp4" "$result_dir/mesh.mp4"
done
```

每个示例会生成 `joints.mp4` 和 `mesh.mp4`，分别展示关节和网格。两段视频都基于同一份细化后的预测。

网格叠加视频可以用 CPU 绘制。如需启用 CUDA 网格渲染，请在安装 PyTorch 后安装可选扩展 `nvdiffrast`。编译需要 CUDA Toolkit 和 C++ 编译器。 [NVIDIA 安装指南](https://nvlabs.github.io/nvdiffrast/#installation)

```bash
pip install setuptools wheel ninja
pip install --no-build-isolation 'git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0'
```

### Gradio

安装 `.[demo]` 并设置上面的两个环境变量后，运行以下命令。

```bash
innata-hand-demo --port 7860
```

在页面顶部选择 **简体中文**，上传视频并点击 **运行推理**。可在页面预览叠加视频，下载预测结果和元数据。 [打开应用](http://127.0.0.1:7860)

也可以用 `python -m innata_hand.demo` 启动。

### 命令行

```bash
innata-hand input.mp4 --output outputs/example
```

运行 `innata-hand --help` 查看参数。还可以用 `python -m innata_hand.cli` 调用命令行入口。

通过 `--device cuda:0`、`--device mps` 或 `--device cpu` 指定设备。可以用 `innata-hand input.mp4 --device cpu --max-frames 5` 试跑前五帧。在 MPS 或 CPU 上推理时，叠加视频都由 CPU 绘制。重绘已有结果可运行 `innata-hand input.mp4 --device cpu --rerender outputs/example --overlay mesh`。

### Python

```python
from innata_hand import InnataHandPredictor

predictor = InnataHandPredictor(
    weights_dir="/path/to/innata-0-hand-weights",
    mano_dir="/path/to/local/mano",
)
result = predictor.run("input.mp4", "outputs/example")
predictor.unload()
```

### 推理精度

| 设备 | 默认精度（`--precision auto`） |
| --- | --- |
| CUDA | 按设备支持情况依次尝试 FP8、BF16、FP32。使用 FP8 时，视频编码器以 BF16 运行。 |
| MPS | 算子支持 BF16 时用 BF16，否则用 FP32。 |
| CPU | FP32。 |

需要指定精度时，`--precision fp8` 要求使用 FP8，`--precision fp32` 强制使用 FP32，`--no-fp8` 跳过 FP8 选择。实际精度可在 `metadata.json` 或 Gradio 界面查看。

融合重叠窗口的相机内参时，CPU 和 CUDA 使用 FP64，MPS 使用 FP32。

### 视频选项和相机内参

模型按重叠的 81 帧窗口处理视频，步长为 40 帧。方形和竖屏视频默认居中裁剪至 480×480，横屏视频默认居中裁剪至 672×480。用 `--resize-mode long_edge_pad` 保留完整横屏画面，`--max-frames` 限制处理帧数，`--window-batch-size` 批量处理兼容的窗口，`--no-overlay` 跳过叠加视频渲染。

模型可以估计针孔相机的内参。若有标定结果，使用 `--geometry-camera-json camera.json`，或向 `InnataHandPredictor.run` 传入 `geometry_intrinsics`。K 是以**去畸变后输入视频的像素**为单位的固定 3×3 矩阵。JSON 可直接写成数组，也可将数组放在 `K` 或 `intrinsics` 键下。预处理裁剪、缩放或填充画面时，会用同样的半像素约定换算 K。

```json
{"K": [[500, 0, 336], [0, 500, 240], [0, 0, 1]]}
```

鱼眼或其他带镜头畸变的视频，请先去畸变，再传入处理后的视频和对应的针孔内参 `K`。程序会忽略标定 JSON 中的畸变系数。按此流程生成的叠加视频以去畸变后的画面为底图。若要叠回原片，需要按原镜头的畸变模型重新投影。

关闭全局一致化时，可用 `--camera-json` 设置叠加视频的显示内参。`--global-consistency` 为左右手分别估计一套手形参数，整段视频共用一组相机内参。若已指定推理内参，一致化时会保持该内参不变。

每次运行会写出 `prediction.npz` 和 `metadata.json`。全局一致化的结果保存在 `consistent/`。即使 `overlay.mp4` 绘制失败，预测结果也会保留。可用原视频和 `--rerender` 重绘。

三维坐标采用 OpenCV 轴向（右、下、前），单位为米，双手数据按左、右顺序存储。姿态用轴角表示，`hand_pose` 相对于 MANO 的平均姿态。若指定了推理内参，`predicted_intrinsics` 保存的是换算到预处理后图像坐标系下的内参矩阵。

叠加图中左手为绿色、右手为粉色。两侧的条形分别显示左右手的出现概率。分享含网格拓扑的预测文件前，请查阅 MANO 的许可条款。 [MANO 许可](https://mano.is.tue.mpg.de/license.html)

## 引用

[Innata-0 技术报告，第 10.1 节](https://arxiv.org/html/2611.30254v1#S10.SS1)

如果你在项目中使用了 Innata-0-Hand，欢迎引用技术报告。

```bibtex
@techreport{innata2026,
  title = {{Innata-0: A Native Embodied World System with Model-Agent Co-Design}},
  author = {{Innata Team} and Bai, Yu and Bai, Ziyi and Cai, Yuxuan and He, Chenrui and Li, Wenhao and Lin, Zhe
    and Wang, Heng and Yuan, Hai and Yu, Zhiwei and Zhang, Yuanhang and Chen, Luyou and Gao, Tiezhu and Geng, Zheng
    and Guo, Jinbang and Han, Dongxu and He, Diqi and Karlsson, B{\"o}rje F. and Li, Jintao and Li, Zhiyu
    and Linghu, Xiongkun and Liu, Guang and Liu, You and Luo, Zhen and Lyu, Mengsi and Lyu, Yufeng and Lyu, Zheng
    and Ma, Quanyue and Men, Chunlei and Ni, Ziqiang and Pan, Tengfei and Shen, Yijun and Sun, Liang and Xie, Shaoxuan
    and Yang, Xiang and Yao, Guocai and Zhang, Hongjun and Zhao, Yingli and Lin, Yonghua
    and Wang, Zhongyuan and Yang, Huan},
  institution = {Beijing Academy of Artificial Intelligence},
  year = {2026},
  month = nov,
  url = {https://baai-eai.github.io/innata-0}
}
```

## 许可

Innata-0-Hand 的原创代码和模型权重采用 Apache 2.0 许可。 [代码许可证](LICENSE) · [模型权重](https://huggingface.co/BAAI/Innata-0-Hand)

ACE-Ego-Hand 的记忆注意力代码采用 MIT 许可，来自 Wan / VideoX-Fun 的特征 Transformer 采用 Apache 2.0 许可。 [第三方许可声明](THIRD_PARTY.md)

MANO 和 SMPL-X 各有单独的许可条款。示例视频和叠加结果适用 EgoDex 与 Ego4D 的数据集条款。 [MANO](https://mano.is.tue.mpg.de/license.html) · [SMPL-X](https://github.com/vchoutas/smplx/blob/main/LICENSE) · [示例数据集](demo_data/README.md)

## 开发检查

```bash
ruff format --check
ruff check
ty check
```
