Welcome to the EasyDeepVO wiki!

## Benchmark

DA3 ONNX exports (small_2/5/10, base_5/10) for the DA3-only VO (`da3_vo`). Recommendation: `da3_base_5`.

- [DA3 VO Accuracy](Benchmark---DA3-VO-Accuracy): pose accuracy against COLMAP ground truth on four sequences, and the model recommendation.
- [DA3 VO Inference Time](Benchmark---DA3-VO-Inference-Time): GPU vs CPU-only speed, and where the time goes inside `da3_base_5` (dataflow, self- / cross-frame attention, MLP, heads; CPU and TensorRT).
- [DA3 on the RDK X5 BPU](Benchmark---DA3-RDK-X5-BPU): `da3_small_5` compiled for the RDK X5 BPU, 1.1 s per VO frame with VO accuracy close to FP32.
- [VGGT-μ vs DA3](Benchmark---VGGT-mu-vs-DA3): VGGT-μ (pose-only) against DA3 on the same VO benchmark: DA3-base pose accuracy at 51–92 ms/frame, but no depth.
