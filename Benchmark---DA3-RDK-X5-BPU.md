# Benchmark - DA3 on the RDK X5 BPU

Inference time and pose accuracy of `da3_small_5` compiled for the BPU of a D-Robotics RDK X5 (Bayes-e,
10 TOPS int8, 8 GB). Code: [`rdk/`](https://github.com/MapMindAI/EasyDA3/tree/rdk_x5/rdk) and the `rdk_bpu` backend in
`da3_vo`, [PR #6](https://github.com/MapMindAI/EasyDA3/pull/6). Run date 2026-12-04.

## Summary

- **Speed:** 4.43 s per call, **1.1 s per VO frame**, 3.8× faster than onnxruntime on the board's CPU.
- **Accuracy:** VO accuracy close to FP32 (ATE 2.2–6.3% vs 1.9–6.2%). It took three fixes: run inference through
  libdnn (hobot_dnn's Python API corrupts float32 inputs), int16 for the sensitive nodes, and splitting the
  attention probabilities so the int8-only MatMul keeps them.

## Speed

| build | ms / call | ms / VO frame |
| --- | --- | --- |
| **int16 sensitive nodes + split attention (final)** | **4,426** | **1,107** |
| all int8 (hb_mapper default) | 3,521 | 880 |
| CPU only, onnxruntime 1.22, 8× Cortex-A55 | 16,900 | 4,225 |

Measured with `hrt_model_exec perf` (1 thread); `benchmark.py --backend rdk_bpu` gives 4,416 ms including
Python. Per VO frame = ms per call ÷ (N − 1), window overlap 1. For scale: the same model on a GTX 1650 Ti takes
881 ms per call ([Inference Time](Benchmark---DA3-VO-Inference-Time)).

The model is memory-bound (compiler estimate: 17.7 GB of DDR traffic per call). The default ION pool (136 MB)
cannot load it: set ION to 512MB+1024MB+1024MB with `srpi-config` and reboot.

## Accuracy

Same 4 COLMAP sequences as [Accuracy](Benchmark---DA3-VO-Accuracy) (front camera, first 320 frames, every 2nd
frame, up to 150), overlap 1. **FP32** is the rewritten ONNX (fixed reference view 0, opset 11) in onnxruntime on
the host; the BPU columns run on the board. Window errors are medians; ATE is after Sim(3) alignment, as % of path
length.

| sequence | frames | win rot err deg FP32 / int8 / final | win t-dir err deg FP32 / int8 / final | ATE % FP32 / int8 / final |
| --- | --- | --- | --- | --- |
| DJI_20261026125945_0013_D | 47 | 0.30 / 1.17 / **0.54** | 4.14 / 14.28 / **6.54** | 5.39 / 6.12 / **2.63** |
| VID_20260902_113042_00_006 | 52 | 0.64 / 0.00 / **1.72** | 2.76 / 19.07 / **4.07** | 1.93 / 7.00 / **2.16** |
| VID_20260904_153909 | 150 | 0.74 / 2.17 / **1.44** | 10.17 / 15.17 / **11.35** | 6.15 / 8.26 / **6.29** |
| VID_20260904_155849_009 | 150 | 1.78 / 2.92 / **3.06** | 8.70 / 18.89 / **9.20** | 5.27 / 5.62 / **5.68** |

"int8" is hb_mapper's default quantization (softmax int16 only), run through libdnn. Its calibration included
these sequences; the final build's calibration uses other recordings plus the back/left views of the last two
sequences (their front views are evaluated here).

## Final quantization

Mixed int8 / int16 post-training quantization (`rdk/build_bpu_model.py`, `INT16_NAME_PARTS` via `node_info`):

| int16 on the BPU | int8 on the BPU (hb_mapper's default) |
| --- | --- |
| Softmax (hmct decomposes it: ReduceMax, exp lookup table, ReduceSum, reciprocal lookup table, Mul) | Q/K/V, projection, fc1/fc2 (Gemm as Conv) |
| LayerNorm pieces (ReduceMean, Sub, Mul, rsqrt lookup table, scale, bias) | the two attention MatMuls (QKᵀ and P @ V): int16 isn't supported there |
| residual `Add`s, layer-scale `Mul`s (`ls1` / `ls2`) | patch-embedding conv |
| GELU (lookup table) | DPT depth head convs, Resize, ConvTranspose |
| attention scaling `Mul`s | camera head (Gemm as Conv) |
| the split's `Clip` and `Sub`; its `Mul(128)` takes int16 in and outputs int8 | |

Before quantization, the ONNX rewrite splits every attention product (exact in float):

```
small = Clip(P, 0, 1/128)
large = P - small
out   = (small * 128) @ V * (1/128)  +  large @ V
```

The `Clip` must be int16, otherwise it inherits P's int8 range and the split does nothing.

- **CPU:** a few ops chosen by hb_mapper, e.g. the camera head's quaternion-to-matrix `ScatterND`s and some reshapes.
- **Inputs and outputs:** float32.
- **Calibration:** `max`, asymmetric activations, 42 windows of 5 frames.
- **Compile:** march `bayes-e`, O3; the result is a 373 MB `.bin`.

## What broke accuracy, and the fixes

1. **hobot_dnn's `pyeasy_dnn` (3.0.4) corrupts float32 inputs**: it copies only the first quarter of the input
   tensor, so frames 2–5 of each window reached the BPU as stale memory (t-dir errors 76–83°). The `rdk_bpu`
   backend now calls libdnn through a small C shim (`rdk/bpu_infer.c`).
2. **int8 LayerNorm, residual adds, layer scales, GELU, attention scaling**: kept in int16 (`node_info`). On held-out
   windows this cut the focal error from 32% to 1.4%.
3. **The X5 MatMul takes int8 only**, so the softmax output (int16) is requantized to a 1/255 step before
   `P @ V`, and most attention probabilities (~1/721 per frame, ~1/3,605 across frames) round to 0: block 0's
   attention output dropped to cosine 0.90. The ONNX rewrite splits P into `min(P, 1/128)`, rescaled to [0, 1],
   and the rest, with two int8 MatMuls (exact in float): cosine 0.9992.
4. **Calibration domain**: a drone-only calibration set gave 20°+ rotation errors on phone footage; adding phone
   recordings fixed it.

int16 and the second MatMul cost 26% latency over all-int8.

## Build

[`rdk/README.md`](https://github.com/MapMindAI/EasyDA3/blob/rdk_x5/rdk/README.md) has the steps. On a 12-core
host: calibration (40 windows, `max` asymmetric) ~8 min, O3 compile ~4.5 h. hbdk's compile cache is
`bayes`-only, so every build pays the full compile.
