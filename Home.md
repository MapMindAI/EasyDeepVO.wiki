Benchmarks and research notes for [EasyDeepVO](https://github.com/MapMindAI/EasyDeepVO): metric visual odometry (VO) and localization with VGGT-μ, and the earlier DA3 work. Benchmarks are listed newest first, dated by their last run.

## Localization

Localizing a query image against a map, and picking the map images to do it with.

| Page | What it covers |
| --- | --- |
| 2026-12-24 · [SALAD Place Recognition](SALAD---VGGT-mu-Place-Recognition) | A SALAD retrieval head (1.26M parameters) on VGGT-μ's frozen DINOv3 encoder: training data, runs and results. With no pose prior, 65% of covered queries land within 1 m / 10°, vs 51% with VGGT-μ's class token. |
| 2026-12-17 · [VGGT-μ Precomputed Map Features](Benchmark---VGGT-mu-Precomputed-Map-Features) | Map images computed offline: groups of 4 match the normal model in 72 ms instead of 132 ms per query when a map image is nearby; features from one 500-image run fail. Includes the development roadmap. |
| 2026-12-15 · [VGGT-μ Map Frame Selection](Benchmark---VGGT-mu-Map-Frame-Selection) | Which map images to use, given a rough prior pose: the nearest ones, with 99% of office queries within 0.25 m / 2° when the map has an image nearby. A garden at night fails with every choice. |
| 2026-12-10 · [VGGT-μ Localization](Benchmark---VGGT-mu-Localization) | Localizing from retrieved map images: 22% of queries within 1 m / 10° (28% with map poses and focal lengths as input) vs 14% for a feature-matching localizer, but less precise where that localizer succeeds. |

## Visual Odometry Accuracy

Pose accuracy against COLMAP ground truth on the same four sequences.

| Page | What it covers |
| --- | --- |
| 2026-12-09 · [VGGT-μ vs DA3](Benchmark---VGGT-mu-vs-DA3) | VGGT-μ (pose only) reaches DA3-base pose accuracy at 51–92 ms/frame, but has no depth. |
| 2026-12-03 · [DA3 VO Accuracy](Benchmark---DA3-VO-Accuracy) | Five DA3 ONNX exports (small_2/5/10, base_5/10) in the DA3-only VO; `da3_base_5` is recommended. |

## Inference Speed and Edge Devices

Latency on GPU, CPU and NPU, and what each speedup costs in accuracy.

| Page | What it covers |
| --- | --- |
| 2026-12-21 · [VGGT-μ Sparse Attention on the RK3588](Benchmark---VGGT-mu-Sparse-Attention-on-RK3588) | Sparse global attention with the attention on the CPU: up to 2.2× faster per layer at 448×512 but slower at 224×256, and settings that fast lose most of the localization accuracy. Dense at 224×256 stays best. |
| 2026-12-18 · [VGGT-μ Sparse Global Attention](Benchmark---VGGT-mu-Sparse-Global-Attention) | Attending to 15% of the patches makes a 32-image window 1.21× faster on a GPU at the same VO accuracy; with 8 images or fewer it is slower. |
| 2026-12-14 · [VGGT-μ on the RK3588 NPU](Benchmark---VGGT-mu-RK3588) | VO at 807 ms per 5-frame 144×256 window (510 ms sliding with a per-frame encoder), localization at 946–1711 ms per query with 5–8 images, both with onnxruntime's accuracy. Every int8 variant broke the outputs. |
| 2026-12-09 · [DA3 on the RDK X5 BPU](Benchmark---DA3-RDK-X5-BPU) | `da3_small_5` compiled for the RDK X5 BPU: 1.1 s per VO frame with VO accuracy close to FP32. |
| 2026-12-03 · [DA3 VO Inference Time](Benchmark---DA3-VO-Inference-Time) | GPU vs CPU-only speed of the DA3 exports, and where the time goes inside `da3_base_5`. |

## Paper Survey

| Page | What it covers |
| --- | --- |
| [Feed-Forward Reconstruction (2026)](Paper-Survey---Feed-Forward-Reconstruction-2026) | The 2026 papers by category (feedforward, iterative, streaming, refinement, SLAM), what each adds, and their published accuracy with estimated (not measured) H100 time per frame. |
