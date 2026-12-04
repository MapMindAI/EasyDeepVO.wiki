# Benchmark - DA3 on the RDK X5 BPU

Inference time and pose accuracy of `da3_small_5` compiled for the BPU of a D-Robotics RDK X5 (Bayes-e,
10 TOPS int8, 8 GB). Code: [`rdk/`](https://github.com/MapMindAI/EasyDA3/tree/rdk_x5/rdk) and the `rdk_bpu` backend in
`da3_vo`, [PR #6](https://github.com/MapMindAI/EasyDA3/pull/6). Run date 2026-12-04.

## Summary

- **Speed:** 3.52 s per call, **0.88 s per VO frame**, 4.8× faster than onnxruntime on the board's CPU.
- **Accuracy:** the first int8 build (hb_mapper defaults: int8 everywhere, softmax int16) **breaks the poses**:
  translation direction errors of 76–83° are close to random. Fixing the quantization is work in progress; this
  page will be updated.

## Speed

| run | ms / call | ms / VO frame |
| --- | --- | --- |
| BPU, `hrt_model_exec perf` (1 thread, 10 frames) | **3,521** | 880 |
| BPU, `benchmark.py --backend rdk_bpu` (Python, incl. I/O) | 3,511–3,515 | 878–897 |
| hb_mapper compiler estimate | 3,303 | 826 |
| CPU only, onnxruntime 1.22, 8× Cortex-A55 | 16,900 | 4,225 |

Per VO frame = ms per call ÷ (N − 1), window overlap 1. For scale: the same model on a GTX 1650 Ti takes 881 ms
per call ([Inference Time](Benchmark---DA3-VO-Inference-Time)).

The compiler estimates 12.6 GB of DDR traffic per call; the model is memory-bound. The default ION pool (136 MB)
is too small to load it: set ION to 512MB+1024MB+1024MB with `srpi-config` and reboot.

## Accuracy

Same 4 COLMAP sequences as [Accuracy](Benchmark---DA3-VO-Accuracy) (front camera, first 320 frames, every 2nd
frame, up to 150), overlap 1. **FP32** is the rewritten ONNX (fixed reference view 0, opset 11) in onnxruntime on
the host; **BPU int8** is the compiled model on the board. Same frames, so the gap is quantization only.

| sequence | frames | win rot err deg FP32 → BPU | win t-dir err deg FP32 → BPU | ATE % FP32 → BPU | RPE rot deg FP32 → BPU |
| --- | --- | --- | --- | --- | --- |
| DJI_20261026125945_0013_D | 47 | 0.30 → 6.09 | 4.14 → 76.07 | 5.39 → 15.00 | 0.35 → 6.96 |
| VID_20260902_113042_00_006 | 52 | 0.64 → 14.79 | 2.76 → 76.19 | 1.93 → 7.95 | 0.78 → 16.75 |
| VID_20260904_153909 | 150 | 0.74 → 8.37 | 10.17 → 79.49 | 6.15 → 8.24 | 1.23 → 9.22 |
| VID_20260904_155849_009 | 150 | 1.78 → 9.51 | 8.70 → 82.93 | 5.27 → 5.60 | 2.55 → 12.92 |

Window errors are medians; ATE is after Sim(3) alignment, as % of path length.

## Build

[`rdk/README.md`](https://github.com/MapMindAI/EasyDA3/blob/rdk_x5/rdk/README.md) has the steps. On a 12-core
host: calibration (40 windows, `max` asymmetric) ~8 min, O3 compile ~4.2 h. hbdk's compile cache is
`bayes`-only, so every build pays the full compile.
