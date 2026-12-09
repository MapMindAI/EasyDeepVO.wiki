# Benchmark - VGGT-μ vs DA3

Is [VGGT-μ](https://github.com/davnords/vggt-mu) ([paper](https://arxiv.org/abs/2611.36151)) a better pose source
for `da3_vo` than DA3? VGGT-μ is a 120M-parameter model that predicts relative metric poses and focal lengths for
many frames at once. It has **no depth head** (not yet published). It was run on the same four sequences,
frames and metric code as [DA3 VO Accuracy](Benchmark---DA3-VO-Accuracy) (run date 2026-12-09, vggt-mu
`bac0659`, released weights `vggtmu-v1.0`).

## Summary

- **Poses: VGGT-μ beats DA3-small at every window size, and matches `da3_base_5`.** With 5-frame windows,
  adjacent-frame rotation error is 0.43° vs 0.85° for `da3_small_5`, focal error 21% vs 39%, ATE 3.2% vs 4.7%.
  Fed the same center crop as DA3, it beats `da3_base_5` on rotation (0.27° vs 0.49°), translation direction
  (2.7° vs 2.9°) and focal (11.7% vs 12.6%), with similar ATE (3.0% vs 2.8%).
- **Speed on the GTX 1650 Ti: 2.7–13× faster per frame.** 5-frame windows cost 51 ms/frame (crop input) or
  92 ms/frame (full image), vs 245 ms for `da3_small_5` and 679 ms for `da3_base_5`. Peak memory is about 0.5 GB.
- **One forward pass over the whole sequence gives the best trajectories** (ATE 1.2–1.3% vs 2.8% for the best DA3
  chain), because nothing is chained. Cost grows quadratically: 150 frames take 14–33 s in one call, so it is an
  offline mode.
- **VGGT-μ's own `Odometry`** (keyframe blocks, tracking, iSAM2 pose graph) has good ATE on two sequences but
  large frame-to-frame rotation error on the other two (RPE 7–13°), and is the slowest mode here (206 ms/frame).
- **On CPU, DA3 is slightly faster**: 570 ms/frame for `da3_small_5` (onnxruntime) vs 720 ms for VGGT-μ (PyTorch
  eager), with the same accuracy gap as on GPU.
- **No depth**: VGGT-μ cannot replace DA3 in `da3_mvs` or for depth-ratio window chaining. In `da3_vo` it could
  supply poses and intrinsics while DA3 (or another model) supplies depth.

![Inference time per frame vs ATE and vs rotation error, DA3 and VGGT-μ on a GTX 1650 Ti](images/vggtmu_vs_da3_speed.png)

Every VGGT-μ configuration is faster than every DA3 one. On adjacent-frame rotation every VGGT-μ configuration except
the whole-sequence full-image run is also more accurate than DA3 base; on ATE only the whole-sequence runs clearly
beat it.

## Setup

| | |
| --- | --- |
| Hardware | GTX 1650 Ti (4 GB, no tensor cores), i7-10750H (12 threads) |
| DA3 | the `da3_vo` ONNX exports, onnxruntime-gpu 1.20.2 CUDA EP, fp32 (re-run for this page on the same GPU; CPU rows are the earlier onnxruntime 1.26 CPU runs) |
| VGGT-μ | PyTorch 2.5.1 eager, **fp32** (see [precision](#precision-on-this-gpu)), `predict()` with its default anisotropic pose averaging |
| Model input | DA3: 504x280 center crop of each 1000x1000 image. VGGT-μ **full**: the whole image at 256x256 (`vggtmu.load_images`). VGGT-μ **crop**: the DA3 crop resized to 256x144 |
| Frames | every 2nd frame of the `front/` camera, at most 150 per sequence (same as the main table on [DA3 VO Accuracy](Benchmark---DA3-VO-Accuracy)) |
| Ground truth | COLMAP `sparse/0` poses and intrinsics |

VGGT-μ modes:

- **windows N**: the same windows as `SequentialDA3VO` (N frames, overlap 1, stride N−1). Each window is placed on
  the shared frame. VGGT-μ's poses are metric, so windows are chained with its predicted scale instead of a depth
  ratio.
- **whole sequence**: every frame in one `predict()` call (VGGT-μ's intended use).
- **Odometry**: `vggtmu.odometry.Odometry` with default settings, frames added one at a time; `ms/frame` is total
  time ÷ frames, including the pose graph.

Metrics are those of [DA3 VO Accuracy](Benchmark---DA3-VO-Accuracy#metrics): **win rot / t-dir** are adjacent-frame
rotation / translation-direction errors inside each call (the model-quality metric), **ATE %** is after Sim(3)
alignment, **focal err** is |f − f_ref| / f_ref. All are averages over the four sequences.

## Results

![Pose and focal errors per configuration: bar = mean over 4 sequences, dots = each sequence](images/vggtmu_vs_da3_accuracy.png)

| hardware | model | frames / call | ms / call | ms / frame | ATE % | RPE rot ° | win rot ° | win t-dir ° | focal err % | depth AbsRel | GPU memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPU | da3_small_2 | 2 | 334 | 330 | 4.83 | 1.42 | 0.93 | 5.77 | 40.7 | 0.235 | 0.6 GB¹ |
| GPU | da3_small_5 | 5 | 970 | 245 | 4.67 | 1.25 | 0.85 | 6.56 | 39.4 | 0.220 | 2.1 GB¹ |
| GPU | da3_small_5_448x252 | 5 | 738 | 187 | 4.53 | 1.40 | 1.02 | 7.10 | 44.1 | 0.229 | 1.1 GB¹ |
| GPU | da3_small_10 | 10 | 2357 | 277 | 3.09 | 1.44 | 1.05 | 7.09 | 37.4 | 0.216 | 3.2 GB¹ |
| GPU | da3_base_5 | 5 | 2682 | 679 | 2.83 | 0.67 | 0.49 | 2.93 | 12.6 | 0.192 | 3.7 GB¹ |
| GPU | VGGT-μ windows 2, full | 2 | 180 | 178 | 3.39 | 0.76 | 0.53 | 4.77 | 23.8 | – | 0.5 GB |
| GPU | VGGT-μ windows 5, full | 5 | 363 | 92 | 3.24 | 0.66 | 0.43 | 4.43 | 20.8 | – | 0.5 GB |
| GPU | **VGGT-μ windows 5, crop** | 5 | 200 | **51** | 2.97 | **0.42** | **0.27** | **2.68** | **11.7** | – | 0.5 GB |
| GPU | VGGT-μ windows 10, full | 10 | 664 | 78 | 2.96 | 0.65 | 0.47 | 4.23 | 19.2 | – | 0.6 GB |
| GPU | VGGT-μ whole sequence, full | 47–150 | 19301 | 165 | **1.16** | 0.98 | 0.59² | 6.45² | 19.2 | – | 0.9–2.0 GB |
| GPU | VGGT-μ whole sequence, crop | 47–150 | 8168 | 71 | 1.34 | 0.98 | 0.44² | 5.92² | 12.4 | – | 0.7–1.3 GB |
| GPU | VGGT-μ Odometry, full | stream | – | 206 | 2.70 | 5.14 | – | – | – | – | 0.8 GB |
| CPU | da3_small_5 | 5 | 2253 | 570 | 4.73 | 1.26 | 0.89 | 6.32 | 39.0 | 0.220 | |
| CPU | da3_small_5_448x252 | 5 | 1967 | 497 | 4.15 | 1.39 | 0.97 | 6.91 | 44.0 | 0.229 | |
| CPU | VGGT-μ windows 5, full | 5 | 2845 | 720 | 3.24 | 0.66 | 0.43 | 4.44 | 20.8 | – | |

¹ DA3: GPU memory used (`nvidia-smi`, includes the onnxruntime arena). VGGT-μ: PyTorch peak allocated. Not the
same measure.
² One window per sequence, so the adjacent-frame pairs are the same as in the windowed modes.

ATE % per sequence:

| model | VID_20260904_155849_009 | VID_20260904_153909 | VID_20260902_113042_00_006 | DJI_20261026125945_0013_D |
| --- | --- | --- | --- | --- |
| da3_small_5 | 5.17 | 5.94 | 1.17 | 6.42 |
| da3_small_10 | 3.22 | 4.99 | 1.61 | 2.52 |
| da3_base_5 | 5.54 | 2.16 | 0.75 | 2.87 |
| VGGT-μ windows 5, full | 4.82 | 3.80 | 0.51 | 3.82 |
| VGGT-μ windows 5, crop | 4.01 | 3.71 | 1.25 | 2.93 |
| VGGT-μ windows 10, full | 4.49 | 3.44 | 0.40 | 3.51 |
| VGGT-μ whole sequence, full | 0.84 | 2.77 | 0.10 | 0.93 |
| VGGT-μ whole sequence, crop | 0.63 | 3.61 | 0.17 | 0.94 |
| VGGT-μ Odometry, full | 4.20 | 5.36 | 0.30 | 0.96 |

![Sim(3)-aligned trajectories per sequence: COLMAP reference, DA3 base, VGGT-μ 5-frame windows on the DA3 crop, VGGT-μ whole sequence](images/vggtmu_vs_da3_trajectories.png)

The windowed runs (DA3 and VGGT-μ alike) drift through scale errors at window hand-offs, most visibly on
`VID_20260904_155849_009`. The whole-sequence pass has no hand-offs and follows the reference closely there, but is
locally jagged on `VID_20260904_153909`, where its translation-direction error is also high (13°).

Adjacent-frame rotation / translation-direction error (°) per sequence:

| model | VID_20260904_155849_009 | VID_20260904_153909 | VID_20260902_113042_00_006 | DJI_20261026125945_0013_D |
| --- | --- | --- | --- | --- |
| da3_small_5 | 1.79 / 8.64 | 0.69 / 11.10 | 0.65 / 2.40 | 0.28 / 4.09 |
| da3_small_10 | 2.32 / 8.83 | 0.65 / 10.99 | 0.82 / 3.99 | 0.40 / 4.54 |
| da3_base_5 | 0.76 / 3.16 | 0.43 / 3.41 | 0.45 / 1.62 | 0.32 / 3.51 |
| VGGT-μ windows 5, full | 1.10 / 4.41 | 0.35 / 7.97 | 0.19 / 0.85 | 0.08 / 4.52 |
| VGGT-μ windows 5, crop | 0.47 / 1.69 | 0.29 / 4.06 | 0.23 / 0.80 | 0.09 / 4.17 |
| VGGT-μ whole sequence, full | 0.78 / 7.16 | 1.24 / 12.97 | 0.23 / 1.09 | 0.09 / 4.58 |
| VGGT-μ whole sequence, crop | 0.49 / 4.26 | 0.91 / 13.57 | 0.26 / 1.42 | 0.11 / 4.41 |

### Observations

- The crop input is both faster (fewer tokens: 16x9 vs 16x16 patches) and more accurate per window than the full
  1000x1000 image on the two hardest sequences (`VID_20260904_*`). Why was not investigated.
- DA3 small models have 57–86% focal error on the two `VID_20260904_*` sequences (`da3_base_5`: 16–20%). VGGT-μ windows 5 have 30–32% (full image)
  and 12–16% (crop).
- In the whole-sequence mode the per-frame cost grows with the sequence: 47–52 frames cost 49–117 ms/frame,
  150 frames 92–223 ms/frame.

### Precision on this GPU

`torch.cuda.is_bf16_supported()` returns True on Turing (bf16 is emulated), so VGGT-μ autocasts to bf16. The
PyTorch memory-efficient attention kernel has no bf16 path on sm75, so attention falls back to the quadratic math
kernel: even 32 frames run out of memory on 4 GB. Forcing fp16 fixes the memory but the trunk runs about 3.5×
slower than fp32 on the GTX 1650 Ti (5 frames: 1147 ms fp16 vs 320 ms fp32 forward), with identical accuracy.
All GPU rows above use fp32. On an Ampere or newer GPU the default bf16 path should be used instead.

## ONNX vs PyTorch

[`vggt_mu/`](https://github.com/MapMindAI/EasyDeepVO/tree/master/vggt_mu) exports the VGGT-μ network (encoder,
looped trunk, heads; fp32) to one ONNX file with a dynamic frame count and image size, and runs it in onnxruntime.
The pose solver stays in Python. The same windows through onnxruntime CUDA (GTX 1650 Ti), means over the four
sequences:

| Window, input | PyTorch ms/frame | onnxruntime ms/frame | ATE % | win rot ° | win t-dir ° | focal err % |
| --- | --- | --- | --- | --- | --- | --- |
| 5, full image | 91.7 | 82.1 | 3.238 / 3.237 | 0.430 / 0.430 | 4.435 / 4.434 | 20.81 / 20.81 |
| 10, full image | 78.0 | 76.1 | 2.959 / 2.961 | 0.467 / 0.467 | 4.227 / 4.226 | 19.24 / 19.24 |
| 5, crop | 50.7 | 43.9 | 2.974 / 2.974 | 0.271 / 0.272 | 2.680 / 2.679 | 11.66 / 11.66 |

Accuracy columns: PyTorch / ONNX. Network only (one window, solver excluded, one process per backend):

| Window, input | GPU PyTorch ms | GPU onnxruntime ms | CPU PyTorch ms | CPU onnxruntime ms |
| --- | --- | --- | --- | --- |
| 5, 256x256 | 321 | 303 | 4197 | 2915 |
| 5, 256x144 | 171 | 152 | 2561 | 1709 |
| 10, 256x256 | 635 | 618 | 8103 | 5990 |
| 10, 256x144 | 372 | 323 | 4939 | 3370 |

- ONNX does not slow VGGT-μ down: 3–15% faster on GPU. On CPU (6 threads) the ratio was 1.0–1.5×; CPU timings on
  this laptop vary by 20–30% between runs.
- Outputs agree with PyTorch to about 1e-6 of their magnitude on real images; the trajectories match.
- These timings used exports with a fixed shape per row; the dynamic-shape `vggt_mu/models/vggtmu.onnx` runs within
  2% of them.
- The whole-sequence mode doesn't fit in ONNX: without PyTorch's memory-efficient attention kernel, the global
  attention over N × 273 tokens needs memory quadratic in N. Keep windows to about 32 frames.

## Caveats

- VGGT-μ was timed in PyTorch eager (onnxruntime: [ONNX vs PyTorch](#onnx-vs-pytorch)); DA3 with onnxruntime CUDA. Neither used TensorRT. A TensorRT FP16 DA3 engine
  is about 2.2× faster ([Inference time](Benchmark---DA3-VO-Inference-Time)); the speed ratio on a GPU with tensor
  cores may differ.
- Different input resolutions: DA3 504x280 (patch 14), VGGT-μ 256 px (patch 16), each model's native setting.
- ATE uses a Sim(3) alignment, so the accuracy of VGGT-μ's metric scale is not measured (COLMAP units are
  arbitrary).
- Ground truth is COLMAP output; four sequences of 47–150 frames; one camera of 360° rig footage.

## Reproduce

VGGT-μ is not a dependency of this repo. It was run from a clone in a separate virtualenv (system PyTorch,
`gtsam==4.3a0` for `Odometry`, `numpy==1.26.4`) with `PYTHONPATH=vggt-mu/src`, through the script below, which
reuses `da3_vo`'s sequence loading and metrics. DA3 on GPU needs `onnxruntime-gpu` and the CUDA 12 libraries on
`LD_LIBRARY_PATH` (e.g. those of the PyTorch pip wheels under `site-packages/nvidia/*/lib`).

```bash
D=/path/to/EasyGaussianSplatting/data
SEQ="--colmap-root $D/DJI_20261026125945_0013_D --colmap-root $D/VID_20260902_113042_00_006 \
     --colmap-root $D/VID_20260904_153909 --colmap-root $D/VID_20260904_155849_009 \
     --colmap-prefix front/ --step 2 --max-frames 150"
OUT=/path/to/EasyDeepVO/output/da3_vo_benchmark_vggtmu
PYTHONPATH=vggt-mu/src python bench_vggtmu.py --amp fp32 --input native \
  --modes window_2 window_5 window_10 full odometry $SEQ --output-dir $OUT
PYTHONPATH=vggt-mu/src python bench_vggtmu.py --amp fp32 --input crop --modes window_5 full $SEQ --output-dir $OUT
PYTHONPATH=vggt-mu/src python bench_vggtmu.py --device cpu --warmup 1 --modes window_5 $SEQ --output-dir $OUT

# DA3 on the same GPU (from the EasyDeepVO root, onnxruntime-gpu installed)
python benchmark/benchmark.py --backend onnxruntime \
  --models da3_small_2 da3_small_5 da3_small_5_448x252 da3_small_10 da3_base_5 $SEQ \
  --output-dir output/da3_vo_benchmark_gpu

# VGGT-μ through onnxruntime: fixed-shape exports vggtmu_<N>_<W>x<H>.onnx in onnx/
PYTHONPATH=vggt-mu/src python bench_vggtmu.py --amp fp32 --onnx-dir onnx --input native --modes window_5 window_10 $SEQ --output-dir $OUT
PYTHONPATH=vggt-mu/src python bench_vggtmu.py --amp fp32 --onnx-dir onnx --input crop --modes window_5 $SEQ --output-dir $OUT

# charts (then copy the PNGs into this wiki's images/ folder)
python plot_vggtmu.py $SEQ --output-dir $OUT/charts
```

<details>
<summary><code>bench_vggtmu.py</code></summary>

```python
"""Benchmark VGGT-μ on the same COLMAP sequences and metrics as EasyDeepVO's benchmark/benchmark.py.

Modes:
  window_N : same windows as SequentialDA3VO (N frames, overlap 1), chained on the shared frame. VGGT-μ is
             metric, so windows are chained with its predicted scale (no depth-ratio alignment).
  full     : every frame of the sequence in one forward pass (VGGT-μ's native use).
  odometry : vggtmu.odometry.Odometry (keyframe blocks + tracking + iSAM2 pose graph).

Input: "native" = vggtmu.load_images (full 1000x1000 frame at 256x256), "crop" = the DA3 center crop
(aspect 504:280) resized to 256x144.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

EASY_DA3 = Path("/path/to/EasyDeepVO")  # EasyDeepVO checkout
sys.path.insert(0, str(EASY_DA3))

import cv2  # noqa: E402
from da3_vo.evaluation.metrics import focal_error_percent, trajectory_metrics, window_metrics  # noqa: E402
from da3_vo.evaluation.trajectory_io import save_tum_trajectory  # noqa: E402
from da3_vo.model.preprocess import center_crop_resize  # noqa: E402
from da3_vo.scripts.cli_common import add_sequence_args, load_sequences  # noqa: E402
from vggtmu import VGGTMu, load_images  # noqa: E402
from vggtmu.io import input_transform  # noqa: E402


def to_4x4(ext):
    out = np.tile(np.eye(4), (ext.shape[0], 1, 1))
    out[:, :3, :4] = ext
    return out


def load_inputs(paths, mode):
    if mode == "native":
        images = load_images(paths)
        size = cv2.imread(paths[0]).shape[1::-1]
        A = input_transform(size, tuple(images.shape[-2:]))
        to_original = [np.linalg.inv(A)] * len(paths)
        return images, to_original
    tensors, maps = [], []
    for p in paths:
        t, crop = center_crop_resize(cv2.imread(p), 256, 144)
        tensors.append(torch.from_numpy(t))
        maps.append(np.array([[crop.scale, 0, crop.x0], [0, crop.scale, crop.y0], [0, 0, 1]]))
    return torch.stack(tensors), maps


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def predict(model, images, device):
    sync(device)
    start = time.perf_counter()
    out = model.predict(images.to(device))
    sync(device)
    latency_ms = (time.perf_counter() - start) * 1000
    w2c = to_4x4(out["extrinsics"][0].double().cpu().numpy())
    w2c[:, :3, 3] *= float(out["scale"][0])
    c2w = np.linalg.inv(w2c)
    return c2w, out["intrinsics"][0].double().cpu().numpy(), latency_ms


class OnnxVGGTMu:
    """VGGTMu.predict with the network in onnxruntime (export_vggtmu_onnx.py), one session per input shape."""

    def __init__(self, onnx_dir, device):
        import onnxruntime as ort

        self.ort, self.onnx_dir, self.device, self.sessions = ort, Path(onnx_dir), device, {}
        self.provider = "CUDAExecutionProvider" if device.type == "cuda" else "CPUExecutionProvider"

    def predict(self, images):
        from vggtmu.geometry import encoding_to_camera
        from vggtmu.solver import solve

        n, _, h, w = images.shape
        if (n, h, w) not in self.sessions:
            path = self.onnx_dir / f"vggtmu_{n}_{w}x{h}.onnx"
            self.sessions[(n, h, w)] = self.ort.InferenceSession(str(path), providers=[self.provider])
        session = self.sessions[(n, h, w)]
        names = [o.name for o in session.get_outputs()]
        values = session.run(None, {"images": images[None].cpu().numpy()})
        out = {k: torch.from_numpy(v).to(self.device) for k, v in zip(names, values)}
        extrinsics, intrinsics = encoding_to_camera(solve(out, "averaging"), (h, w))
        return {"extrinsics": extrinsics, "intrinsics": intrinsics, "scale": out["log_scale"].exp()}


def window_ids(num_frames, n):
    """The windows SequentialDA3VO runs with overlap 1."""
    stride, start, windows = n - 1, 0, []
    while start + n <= num_frames:
        windows.append(list(range(start, start + n)))
        start += stride
    if windows and windows[-1][-1] < num_frames - 1:
        windows.append(list(range(num_frames - n, num_frames)))
    return windows


def run_windows(model, images, n, device):
    poses, intrinsics, records, latencies = {}, {}, [], []
    for ids in window_ids(len(images), n):
        c2w, K, ms = predict(model, images[ids], device)
        latencies.append(ms)
        records.append((ids, c2w))
        anchor = max((k for k, i in enumerate(ids) if i in poses), default=None)
        world_from_window = np.eye(4) if anchor is None else poses[ids[anchor]] @ np.linalg.inv(c2w[anchor])
        for k, i in enumerate(ids):
            if i not in poses:
                poses[i] = world_from_window @ c2w[k]
                intrinsics[i] = K[k]
    return poses, intrinsics, records, latencies


def run_full(model, images, device):
    c2w, K, ms = predict(model, images, device)
    ids = list(range(len(images)))
    return dict(zip(ids, c2w)), dict(zip(ids, K)), [(ids, c2w)], [ms]


def run_odometry(model, images, device, compile_query):
    from vggtmu.odometry import Odometry

    vo = Odometry(model, compile=compile_query)
    sync(device)
    start = time.perf_counter()
    for image in images:
        vo.add(image.to(device))
    poses = vo.finish()
    sync(device)
    total_ms = (time.perf_counter() - start) * 1000
    return dict(enumerate(np.asarray(poses, dtype=np.float64))), {}, [], [total_ms]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=["window_5", "full", "odometry"])
    parser.add_argument("--input", choices=["native", "crop"], default="native")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--no-compile", action="store_true", help="Odometry without torch.compile")
    parser.add_argument(
        "--amp", choices=["fp16", "bf16", "fp32"], default="fp16",
        help="CUDA autocast dtype. Turing reports bf16 support but SDPA has no bf16 memory-efficient kernel there",
    )
    parser.add_argument("--onnx-dir", help="Run the network from export_vggtmu_onnx.py files (window modes only)")
    parser.add_argument("--output-dir", default=str(EASY_DA3 / "output/da3_vo_benchmark_vggtmu"))
    add_sequence_args(parser)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    device = torch.device(args.device)
    import vggtmu.model

    amp = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.amp]
    vggtmu.model._amp_dtype = lambda: amp
    model = OnnxVGGTMu(args.onnx_dir, device) if args.onnx_dir else VGGTMu.from_pretrained().to(device)
    backend = "_onnx" if args.onnx_dir else ""
    sequences = load_sequences(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for mode in args.modes:
        for sequence in sequences:
            images, to_original = load_inputs(sequence.image_paths, args.input)
            warm = images[: int(mode.split("_")[1]) if mode.startswith("window") else len(images)]
            if mode == "odometry":
                if not rows or rows[-1]["mode"] != "odometry":
                    run_odometry(model, images[:40], device, not args.no_compile)  # compile + cudnn warm-up
            else:
                for _ in range(args.warmup):
                    predict(model, warm, device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()

            if mode.startswith("window"):
                n = int(mode.split("_")[1])
                poses, K, records, lat = run_windows(model, images, n, device)
            elif mode == "full":
                poses, K, records, lat = run_full(model, images, device)
            else:
                poses, K, records, lat = run_odometry(model, images, device, not args.no_compile)

            lat = np.asarray(lat)
            name = f"vggtmu_{mode}_{args.input}_{args.device}" + (f"_{args.amp}" if device.type == "cuda" else "") + backend
            tm = trajectory_metrics(poses, sequence.ref_c2w)
            wm = window_metrics(records, sequence.ref_c2w, pairs="adjacent") if records else None
            focal = focal_error_percent(
                [(to_original[i] @ K[i], sequence.ref_K[i]) for i in K if i in sequence.ref_K]
            ) if K else None
            row = {
                "model": name,
                "mode": mode,
                "sequence": sequence.name,
                "num_frames": len(sequence),
                "num_posed": len(poses),
                "num_windows": len(records) or 1,
                "frames_per_call": len(records[0][0]) if records else len(sequence),
                "latency_ms_mean": float(lat.mean()),
                "latency_ms_p90": float(np.percentile(lat, 90)),
                "infer_ms_per_frame": float(lat.sum() / len(sequence)),
                "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
                "trajectory": tm.to_dict() if tm else None,
                "window": wm.to_dict() if wm else None,
                "focal_err_percent": focal,
            }
            rows.append(row)
            save_tum_trajectory(out_dir / sequence.name / f"{name}.txt", poses)
            print(
                f"{name:40s} {sequence.name:34s} {row['infer_ms_per_frame']:8.1f} ms/frame  "
                f"ATE {tm.ate_rmse_percent if tm else float('nan'):5.2f}%  "
                f"win rot {wm.rot_err_median_deg if wm else float('nan'):.2f} "
                f"t-dir {wm.trans_dir_err_median_deg if wm else float('nan'):.2f}  focal {focal}",
                flush=True,
            )

    precision = f"_{args.amp}" if device.type == "cuda" else ""
    out = out_dir / f"results_{args.input}_{args.device}{precision}{backend}_{'_'.join(args.modes)}.json"
    out.write_text(json.dumps({"args": vars(args), "results": rows}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
```

</details>

<details>
<summary><code>plot_vggtmu.py</code></summary>

```python
"""Charts for the VGGT-μ vs DA3 wiki page (static PNGs, same style as EasyDeepVO's benchmark/plot_benchmark.py).

Writes to --output-dir:
  vggtmu_vs_da3_accuracy.png    one panel per metric: bar = mean over sequences, dots = each sequence
  vggtmu_vs_da3_speed.png       ms/frame vs ATE and vs rotation error (two panels, own y axes)
  vggtmu_vs_da3_trajectories.png  Sim(3)-aligned trajectories per sequence, top view
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EASY_DA3 = Path("/path/to/EasyDeepVO")  # EasyDeepVO checkout
sys.path.insert(0, str(EASY_DA3))
from da3_vo.evaluation.metrics import align_trajectory  # noqa: E402
from da3_vo.scripts.cli_common import add_sequence_args, load_sequences  # noqa: E402

DA3, VGGT, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
DA3_JSON = EASY_DA3 / "output/da3_vo_benchmark_gpu/results.json"
VGGT_DIR = EASY_DA3 / "output/da3_vo_benchmark_vggtmu"

# (result model name, display label, family colour); top to bottom
MODELS = [
    ("da3_small_5", "DA3 small, 5-frame windows", DA3),
    ("da3_small_10", "DA3 small, 10-frame windows", DA3),
    ("da3_base_5", "DA3 base, 5-frame windows", DA3),
    ("vggtmu_window_5_native_cuda_fp32", "VGGT-μ, 5-frame windows, full image", VGGT),
    ("vggtmu_window_5_crop_cuda_fp32", "VGGT-μ, 5-frame windows, DA3 crop", VGGT),
    ("vggtmu_window_10_native_cuda_fp32", "VGGT-μ, 10-frame windows, full image", VGGT),
    ("vggtmu_full_native_cuda_fp32", "VGGT-μ, whole sequence, full image", VGGT),
    ("vggtmu_full_crop_cuda_fp32", "VGGT-μ, whole sequence, DA3 crop", VGGT),
    ("vggtmu_odometry_native_cuda_fp32", "VGGT-μ Odometry, full image", VGGT),
]
PANELS = [
    (("window", "rot_err_median_deg"), "Adjacent-frame rotation error", "degrees (lower is better)", "{:.2f}°"),
    (("window", "trans_dir_err_median_deg"), "Adjacent-frame translation-direction error", "degrees (lower is better)", "{:.1f}°"),
    (("trajectory", "ate_rmse_percent"), "Trajectory error (ATE)", "% of path length (lower is better)", "{:.1f}%"),
    (("focal_err_percent",), "Focal length error", "% (lower is better)", "{:.0f}%"),
]
TRAJECTORIES = [  # (model, label, short label, colour)
    ("da3_base_5", "DA3 base, 5-frame windows", "DA3 base 5", DA3),
    ("vggtmu_window_5_crop_cuda_fp32", "VGGT-μ, 5-frame windows, DA3 crop", "VGGT-μ 5, crop", VGGT),
    ("vggtmu_full_native_cuda_fp32", "VGGT-μ, whole sequence, full image", "VGGT-μ whole sequence", AQUA),
]


def style(ax, grid_axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0, labelsize=9)
    (ax.xaxis if grid_axis == "x" else ax.yaxis).grid(True, color=GRID, linewidth=0.8)
    if grid_axis == "both":
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def value(row, keys):
    for key in keys:
        row = (row or {}).get(key)
    return row


def load_rows():
    rows = json.loads(DA3_JSON.read_text())["results"]
    for path in sorted(VGGT_DIR.glob("results_*.json")):
        rows += json.loads(path.read_text())["results"]
    return [r for r in rows if "error" not in r]


def family_legend(fig, y):
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (DA3, VGGT)]
    fig.legend(handles, ["DA3 (onnxruntime CUDA)", "VGGT-μ (PyTorch)"], loc="lower right", bbox_to_anchor=(0.99, y),
               ncol=2, frameon=False, fontsize=9, labelcolor=TEXT)


def plot_accuracy(rows, out):
    fig, axes = plt.subplots(1, len(PANELS), figsize=(17, 5.2), sharey=True)
    y = np.arange(len(MODELS))[::-1]
    for ax, (keys, title, unit, fmt) in zip(axes, PANELS):
        style(ax)
        means, xmax = {}, 0.0
        for (model, _, _), yi in zip(MODELS, y):
            values = [value(r, keys) for r in rows if r["model"] == model]
            values = [v for v in values if v is not None]
            if values:
                means[model] = (yi, float(np.mean(values)), values)
                xmax = max(xmax, max(values))
        xmax *= 1.18
        for (model, _, colour), yi in zip(MODELS, y):
            if model not in means:
                ax.text(xmax * 0.01, yi, "not reported", va="center", fontsize=8.5, color=TEXT_2)
                continue
            _, mean, values = means[model]
            ax.barh(yi, mean, height=0.6, color=colour, zorder=2)
            ax.scatter(values, [yi] * len(values), s=14, color="white", edgecolor=TEXT_2, linewidth=0.8, zorder=3)
            ax.text(xmax * 0.995, yi, fmt.format(mean), va="center", ha="right", fontsize=9, color=TEXT)
        ax.set_xlim(0, xmax)
        ax.set_title(title, fontsize=10.5, color=TEXT, loc="left", pad=8)
        ax.set_xlabel(unit, fontsize=9, color=TEXT_2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([label for _, label, _ in MODELS], fontsize=10, color=TEXT)
    fig.text(0.01, 0.015, "GTX 1650 Ti, fp32. Bar = mean over 4 sequences; dots = individual sequences. "
             "Right-hand numbers = bar values. VGGT-μ Odometry reports poses only.", fontsize=9, color=TEXT_2)
    family_legend(fig, 0.0)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


SPEED_LABEL_OFFSETS = {  # (panel, model) -> (dx, dy) in points, against label collisions
    (0, "vggtmu_window_5_crop_cuda_fp32"): (7, -16),
    (0, "vggtmu_window_10_native_cuda_fp32"): (7, 7),
    (0, "da3_base_5"): (-8, -3),
    (1, "vggtmu_window_10_native_cuda_fp32"): (7, 6),
    (1, "vggtmu_window_5_native_cuda_fp32"): (7, -7),
    (1, "vggtmu_full_crop_cuda_fp32"): (-8, -3),
    (1, "da3_base_5"): (-8, -3),
}


SHORT_LABELS = {
    "da3_small_5": "DA3 small 5",
    "da3_small_10": "DA3 small 10",
    "da3_base_5": "DA3 base 5",
    "vggtmu_window_5_native_cuda_fp32": "VGGT-μ 5, full",
    "vggtmu_window_5_crop_cuda_fp32": "VGGT-μ 5, crop",
    "vggtmu_window_10_native_cuda_fp32": "VGGT-μ 10, full",
    "vggtmu_full_native_cuda_fp32": "VGGT-μ whole sequence, full",
    "vggtmu_full_crop_cuda_fp32": "VGGT-μ whole sequence, crop",
    "vggtmu_odometry_native_cuda_fp32": "VGGT-μ Odometry, full",
}


def plot_speed(rows, out):
    panels = [(("trajectory", "ate_rmse_percent"), "Trajectory error (ATE), % of path length"),
              (("window", "rot_err_median_deg"), "Adjacent-frame rotation error, degrees")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    for panel, (ax, (keys, title)) in enumerate(zip(axes, panels)):
        style(ax, "both")
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_color(GRID)
        for model, label, colour in MODELS:
            rs = [r for r in rows if r["model"] == model]
            acc = [value(r, keys) for r in rs]
            if not rs or None in acc:
                continue
            x, yv = np.mean([r["infer_ms_per_frame"] for r in rs]), np.mean(acc)
            ax.scatter(x, yv, s=70, color=colour, edgecolor="white", linewidth=2, zorder=3)
            dx, dy = SPEED_LABEL_OFFSETS.get((panel, model), (7, -3))
            ax.annotate(SHORT_LABELS[model], (x, yv), xytext=(dx, dy),
                        textcoords="offset points", fontsize=8.5, color=TEXT, ha="left" if dx >= 0 else "right")
        ax.set_xscale("log")
        ax.set_xlim(35, 1100)
        ax.set_xticks([50, 100, 200, 500, 1000])
        ax.set_xticklabels(["50", "100", "200", "500", "1000"])
        ax.set_ylim(bottom=0)
        ax.set_xlabel("inference ms per frame, log scale (lower is better)", fontsize=9, color=TEXT_2)
        ax.set_title(title + " (lower is better)", fontsize=10.5, color=TEXT, loc="left", pad=8)
    fig.text(0.01, 0.012, "GTX 1650 Ti, fp32, mean over 4 sequences. Better = towards the lower left.\n5 / 10 = frames per "
             "window; full = whole 1000x1000 image, crop = the DA3 504x280 crop.", fontsize=9, color=TEXT_2)
    family_legend(fig, 0.0)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def read_tum(path):
    poses = {}
    for line in Path(path).read_text().splitlines():
        v = line.split()
        x, y, z, w = map(float, v[4:8])
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = R, list(map(float, v[1:4]))
        poses[int(v[0])] = pose
    return poses


def plot_trajectories(rows, sequences, out):
    ate = {(r["model"], r["sequence"]): value(r, ("trajectory", "ate_rmse_percent")) for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for ax, sequence in zip(axes.flat, sequences):
        ref = np.stack([sequence.ref_c2w[i][:3, 3] for i in sorted(sequence.ref_c2w)])
        centre = ref.mean(0)
        basis = np.linalg.svd(ref - centre)[2][:2]  # top view: the two main directions of motion
        project = lambda points: (points - centre) @ basis.T  # noqa: E731
        p = project(ref)
        ax.plot(p[:, 0], p[:, 1], color=TEXT_2, linewidth=2, linestyle=(0, (4, 3)), label="COLMAP reference", zorder=2)
        ax.scatter(*p[0], s=60, color=TEXT, zorder=5, marker="o")
        for model, label, _, colour in TRAJECTORIES:
            directory = DA3_JSON.parent if model.startswith("da3") else VGGT_DIR
            aligned = align_trajectory(read_tum(directory / sequence.name / f"{model}.txt"), sequence.ref_c2w)
            q = project(np.stack([aligned[i][:3, 3] for i in sorted(aligned)]))
            ax.plot(q[:, 0], q[:, 1], color=colour, linewidth=2, zorder=3, label=label)
        ax.set_aspect("equal", adjustable="datalim")
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(sequence.name.removesuffix("_front"), fontsize=10.5, color=TEXT, loc="left", pad=20)
        ax.text(0, 1.01, "ATE  " + "  ·  ".join(f"{short} {ate[(model, sequence.name)]:.1f}%"
                                               for model, _, short, _ in TRAJECTORIES),
                transform=ax.transAxes, fontsize=9, color=TEXT_2)
    fig.text(0.01, 0.01, "Top view (the two main directions of the reference motion), each estimate Sim(3)-aligned "
             "to COLMAP. Black dot = first frame. GTX 1650 Ti, fp32.", fontsize=9, color=TEXT_2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9.5, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.02, 1, 0.965))
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(EASY_DA3 / "output/da3_vo_benchmark_vggtmu/charts"))
    add_sequence_args(parser)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    plot_accuracy(rows, out / "vggtmu_vs_da3_accuracy.png")
    plot_speed(rows, out / "vggtmu_vs_da3_speed.png")
    plot_trajectories(rows, load_sequences(args), out / "vggtmu_vs_da3_trajectories.png")
    print("wrote", out)


if __name__ == "__main__":
    main()
```

</details>
