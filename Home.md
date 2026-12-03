Welcome to the EasyDA3 wiki!

## Benchmark

DA3 ONNX exports (small_2/5/10, base_5/10) for the DA3-only VO (`da3_vo`). Recommendation: `da3_base_5`.

- [DA3 VO Accuracy](Benchmark---DA3-VO-Accuracy): pose accuracy against COLMAP ground truth on four sequences, and the model recommendation.
- [DA3 VO Inference Time](Benchmark---DA3-VO-Inference-Time): GPU vs CPU-only speed, and where the time goes inside `da3_base_5` (dataflow, self- / cross-frame attention, MLP, heads; CPU and TensorRT).
