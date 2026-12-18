# Innata-0-Hand

**English** · [简体中文](README.zh-CN.md)

Innata-0-Hand is the 3D hand reconstruction model we use to preprocess egocentric video for Innata-0. It outputs joints and meshes for both hands in camera coordinates, along with MANO parameters and camera intrinsics.

[![Innata-0-Hand and the BAAI logo above EgoDex and Ego4D demos, with joints on the left and meshes on the right](demo_data/overlay-demo.jpg)](demo_data/overlay-demo.mp4)

[Play the overlay demo](demo_data/overlay-demo.mp4)

## Quick start

Use Python 3.11 or later, FFmpeg 5.1 or later (`ffmpeg` and `ffprobe`), and a PyTorch build for your system. By default, Innata-0-Hand selects CUDA, then Apple Metal (MPS), then CPU.

```bash
pip install -e '.[demo]'
```

### 🤗 Model checkpoint

Download the checkpoint to a local directory. [Innata-0-Hand on Hugging Face](https://huggingface.co/BAAI/Innata-0-Hand)

```bash
pip install -U huggingface_hub
hf download BAAI/Innata-0-Hand --local-dir ./innata-0-hand-weights
```

Point `INNATA_HAND_WEIGHTS_DIR` or `--weights-dir` at the download directory. It should contain `model.safetensors`, `encoder.safetensors`, `context.safetensors`, `config/network.json` and `config/encoder.json`.

### MANO setup

Download the left and right hand models, then convert them to `MANO_LEFT.npz` and `MANO_RIGHT.npz`. [MANO downloads](https://mano.is.tue.mpg.de/download.php) · [License terms](THIRD_PARTY.md)

```bash
innata-hand-prepare-mano --src /path/to/mano_v1_2/models --dst /path/to/local/mano
```

You can reuse a compatible NPZ pair or run the converter directly with `python innata_hand/prepare_mano.py`. The converter only needs Python and NumPy.

### Run the demo clips

The EgoDex and Ego4D clips and their camera JSON files are in `demo_data/`. The Ego4D clip is undistorted and comes with the corresponding intrinsics.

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

Each clip gets two overlay videos, `joints.mp4` and `mesh.mp4`, drawn from the same refined prediction.

Mesh overlays can run on the CPU. To enable CUDA mesh rendering, install the optional `nvdiffrast` extension after PyTorch. It requires a CUDA toolkit and a C++ compiler. [NVIDIA installation guide](https://nvlabs.github.io/nvdiffrast/#installation)

```bash
pip install setuptools wheel ninja
pip install --no-build-isolation 'git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0'
```

### Gradio

With `.[demo]` installed and the two environment variables above set, start the app.

```bash
innata-hand-demo --port 7860
```

Choose **English** from the language selector, upload a video and click **Run inference**. You can preview the overlay and download the prediction and metadata. [Open the app](http://127.0.0.1:7860)

You can also launch it with `python -m innata_hand.demo`.

### Command line

```bash
innata-hand input.mp4 --output outputs/example
```

Run `innata-hand --help` for all options. You can also invoke the CLI with `python -m innata_hand.cli`.

Pass `--device cuda:0`, `--device mps` or `--device cpu` to select a device. For a quick CPU run, use `innata-hand input.mp4 --device cpu --max-frames 5`. When inference runs on MPS or CPU, the CPU draws the overlay. To redraw a saved result, run `innata-hand input.mp4 --device cpu --rerender outputs/example --overlay mesh`.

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

### Inference precision

| Device | Default (`--precision auto`) |
| --- | --- |
| CUDA | FP8 → BF16 → FP32, depending on support. With FP8, the video encoder runs in BF16. |
| MPS | BF16 when supported, otherwise FP32. |
| CPU | FP32. |

Use `--precision fp8` to require FP8, `--precision fp32` to force FP32, or `--no-fp8` to skip FP8 selection. The actual precision appears in `metadata.json` and in Gradio.

Camera fusion across windows uses FP64 on CPU and CUDA, and FP32 on MPS.

### Video options and camera intrinsics

The model processes overlapping 81-frame windows with a stride of 40. By default, square and portrait videos are center-cropped to 480×480, and widescreen videos to 672×480. Use `--resize-mode long_edge_pad` to keep the full widescreen frame. Use `--max-frames` to limit the number of frames, `--window-batch-size` to batch compatible windows, and `--no-overlay` to skip rendering the overlay.

The model estimates pinhole camera intrinsics. To use a calibration, set `--geometry-camera-json camera.json` or pass `geometry_intrinsics` to `InnataHandPredictor.run`. Provide a fixed 3×3 matrix K in pixels of the **undistorted input video**. The JSON can be an array or an object with a `K` or `intrinsics` key. Preprocessing adjusts K for cropping, resizing and padding using the same half-pixel convention as the video frames.

```json
{"K": [[500, 0, 336], [0, 500, 240], [0, 0, 1]]}
```

For footage with fisheye or other lens distortion, undistort the video first and use the pinhole `K` for the undistorted frames. The app ignores distortion coefficients in the calibration JSON. The resulting overlay uses the undistorted frames. Drawing the overlay on the original footage requires reprojection through the original lens model.

Use `--camera-json` to set the overlay camera when global consistency is off. With `--global-consistency`, the app estimates one shape per hand and one set of camera intrinsics for the clip. Any intrinsics you supply for inference stay fixed.

The output directory contains `prediction.npz` and `metadata.json`. The refined result is saved in `consistent/` when you enable `--global-consistency`. If drawing `overlay.mp4` fails, the prediction is still saved. Keep the input video to redraw overlays with `--rerender`.

3D coordinates are in metres along OpenCV axes (right, down, forward). Hands are ordered left, then right. Poses use axis-angle, with `hand_pose` relative to MANO's mean pose. If you supply K for inference, `predicted_intrinsics` stores it in the pixel coordinates of the preprocessed frames.

The left hand appears in green and the right in pink. The side bars show each hand's presence probability. Check the MANO terms before sharing prediction archives that include mesh topology. [MANO license](https://mano.is.tue.mpg.de/license.html)

## Citation

[Innata-0: A Native Embodied World System with Model-Agent Co-Design, §10.1](https://arxiv.org/html/2611.30254v1#S10.SS1)

If you find Innata-0-Hand useful for your project, please cite the technical report:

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

## License

The original Innata-0-Hand code and model weights are licensed under Apache 2.0. [Code license](LICENSE) · [Model weights](https://huggingface.co/BAAI/Innata-0-Hand)

The memory-attention code from ACE-Ego-Hand is covered by the MIT License. The feature transformer from Wan / VideoX-Fun is covered by the Apache License 2.0. [Third-party license notices](THIRD_PARTY.md)

MANO and SMPL-X have separate licenses. The demo clips and overlays are subject to the EgoDex and Ego4D dataset terms. [MANO](https://mano.is.tue.mpg.de/license.html) · [SMPL-X](https://github.com/vchoutas/smplx/blob/main/LICENSE) · [Demo datasets](demo_data/README.md)

## Development checks

```bash
ruff format --check
ruff check
ty check
```
