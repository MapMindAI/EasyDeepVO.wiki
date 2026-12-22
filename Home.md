Welcome to the EasyDeepVO wiki!

## Benchmark

DA3 ONNX exports (small_2/5/10, base_5/10) for the DA3-only VO (`da3_vo`). Recommendation: `da3_base_5`.

- [DA3 VO Accuracy](Benchmark---DA3-VO-Accuracy): pose accuracy against COLMAP ground truth on four sequences, and the model recommendation.
- [DA3 VO Inference Time](Benchmark---DA3-VO-Inference-Time): GPU vs CPU-only speed, and where the time goes inside `da3_base_5` (dataflow, self- / cross-frame attention, MLP, heads; CPU and TensorRT).
- [DA3 on the RDK X5 BPU](Benchmark---DA3-RDK-X5-BPU): `da3_small_5` compiled for the RDK X5 BPU, 1.1 s per VO frame with VO accuracy close to FP32.
- [VGGT-μ vs DA3](Benchmark---VGGT-mu-vs-DA3): VGGT-μ (pose-only) against DA3 on the same VO benchmark: DA3-base pose accuracy at 51–92 ms/frame, but no depth.
- [VGGT-μ Localization](Benchmark---VGGT-mu-Localization): localizing query images from their retrieved map images: 22% of queries within 1 m / 10° vs 14% for a feature-matching localizer, but far less precise when that localizer succeeds.
- [VGGT-μ Map Frame Selection](Benchmark---VGGT-mu-Map-Frame-Selection): which map images to localize with, given a rough prior pose: the ones nearest to it, 99% of office queries within 0.25 m / 2° when the map has an image nearby; a garden at night fails with every choice.
- [VGGT-μ Precomputed Map Features](Benchmark---VGGT-mu-Precomputed-Map-Features): map images computed offline: groups of 4 match the normal model in 72 ms instead of 132 ms per query when a map image is nearby, features from one 500-image run fail. Includes the development roadmap.
- [VGGT-μ Sparse Global Attention](Benchmark---VGGT-mu-Sparse-Global-Attention): attending to 15% of the patches makes a 32-image window 1.21× faster at the same VO accuracy on a GPU; with 8 images or fewer it is slower, and the RK3588 gains only from a simpler version (1.15×).
- [VGGT-μ on the RK3588 NPU](Benchmark---VGGT-mu-RK3588): VO at 807 ms per 5-frame 144×256 window (510 ms sliding with a per-frame encoder), localization at 946–1711 ms per query with 5–8 images, both with onnxruntime's accuracy; every int8 variant broke the outputs.
- [VGGT-μ Sparse Attention on the RK3588](Benchmark---VGGT-mu-Sparse-Attention-on-RK3588): the full sparse global attention, with the attention in numpy on the CPU, is up to 2.2× faster per layer at 448×512 but slower at 224×256, and settings that fast lose most of the localization accuracy; dense at 224×256 stays best.

## Place Recognition

- [SALAD on VGGT-μ](SALAD---VGGT-mu-Place-Recognition): a SALAD retrieval head (1.26M parameters) on VGGT-μ's frozen DINOv3 encoder, and its training data: 2,068 places from 111 of our own COLMAP scenes plus Pittsburgh and MSLS. Results to come.

## Paper Survey

- [Feed-Forward Reconstruction (2026)](Paper-Survey---Feed-Forward-Reconstruction-2026): the 2026 papers by category (feedforward, iterative, streaming, refinement, SLAM), what each adds, and their published accuracy with estimated (not measured) H100 time per frame.
