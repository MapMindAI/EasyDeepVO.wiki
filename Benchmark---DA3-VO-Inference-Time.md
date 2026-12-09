# Benchmark - DA3 VO Inference Time

Inference time of the five DA3 ONNX exports used by `da3_vo`, on GPU and CPU only, and a breakdown of where the
time goes inside `da3_base_5` (run date 2026-12-03). Code: [`da3_vo/`](https://github.com/MapMindAI/EasyDeepVO/tree/master/da3_vo) and [`benchmark/`](https://github.com/MapMindAI/EasyDeepVO/tree/master/benchmark), added in [PR #5](https://github.com/MapMindAI/EasyDeepVO/pull/5).

## Summary

- **GPU (GTX 1650 Ti):** `da3_small_5` is the cheapest per VO frame (220 ms), `da3_base_5` costs 633 ms with
  Triton's ONNX Runtime backend and about 292 ms as a TensorRT FP16 engine. `da3_base_10` does not fit in 4 GB.
- **CPU only (i7-10750H):** everything is about 3× slower; `da3_small_5` 587 ms, `da3_base_5` 1,862 ms per frame.
- **Inside `da3_base_5`, by stage** (CPU / GPU share): (1) per-image work, patch embedding + blocks 0–4,
  26% / 35%; (2) cross-view work, blocks 5–11, 61% / 62%; (3) camera head, 0% / 0%; (4) depth head, 14% / 3%.
  Stage 1 was checked to depend only on the frame (and, for block 4, on whether it is the reference view), so
  it can run per frame as images arrive or be reused for frames shared between windows.

Model choice and pose accuracy: [Accuracy](Benchmark---DA3-VO-Accuracy).

## Speed: GPU vs CPU only

Inference time per model with the same 5 real frames, measured with [`benchmark/benchmark_latency.py`](https://github.com/MapMindAI/EasyDeepVO/blob/master/benchmark/benchmark_latency.py) (1 warm-up and
5 timed calls). **Per VO frame** = latency per call ÷ (N − 1): with window overlap 1, each call yields N − 1 new
frames.

| model | N | GPU ms / call | GPU ms / VO frame | CPU-only ms / call | CPU-only ms / VO frame | CPU ÷ GPU |
| --- | --- | --- | --- | --- | --- | --- |
| da3_small_2 | 2 | 297 | 297 | 765 ± 22 | 765 | 2.6× |
| da3_small_5 | 5 | 881 | **220** | 2,349 ± 64 | **587** | 2.7× |
| da3_small_10 | 10 | 2,161 | 240 | 7,120 ± 245 | 791 | 3.3× |
| da3_base_5 | 5 | 2,532 | 633 | 7,447 ± 479 | 1,862 | 2.9× |
| da3_base_10 | 10 | out of memory | - | 16,423 ± 852 | 1,825 | - |

- GPU: GTX 1650 Ti (4 GB) via Triton's ONNX Runtime backend (FP32 ONNX). CPU only: onnxruntime 1.26
  `CPUExecutionProvider`, Intel i7-10750H (6 cores / 12 threads), default threading.
- On this hardware the GPU is only about 3× faster than the CPU. The ranking is the same on both: `small_5` is the
  cheapest per VO frame, `base_5` costs about 3× more, and `base_10` costs the same as `base_5` per frame on CPU.
- CPU numbers are noisy on this laptop (one core is permanently busy with kernel interrupt handling and the CPU
  runs near 99 °C); the ± column is the spread over 5 calls.
- TensorRT FP16 (`trtexec`, same GPU, `da3_base_5` only): **1,169 ms / call, 292 ms / VO frame**, 2.2× faster than
  Triton's ONNX Runtime backend.

![Inference time per VO frame, GPU vs CPU only](images/da3_vo_latency.png)

## Where the time goes in `da3_base_5`

[`benchmark/profile_components.py`](https://github.com/MapMindAI/EasyDeepVO/blob/master/benchmark/profile_components.py) runs the model in onnxruntime with profiling on, or reads a TensorRT engine
profile, and assigns every kernel to a stage of the model by its ONNX node name. There are four stages:

1. **Per image**: patch embedding and blocks 0–4 of the DINOv2 backbone (ViT-B). These blocks attend only
   within a frame, so each frame could be processed on its own, and a frame's result could be kept and reused in
   the next window.
2. **Cross-view**: everything from the first cross-frame attention block (block 5) up to the heads: blocks
   5–11, building the head features, and the reference-view selection.
3. **Camera head** (`model/cam_dec`): intrinsics and extrinsics.
4. **Depth head** (`model/head`, DPT): depth and confidence.

Block types are not assumed: the attention type of each block is read from the input shape of its Q·Kᵀ product
(5 sequences of 721 tokens = within frame, 1 sequence of 3,605 tokens = across frames).

**Checked: stage 1 really is per image.** I ran the model on several 5-frame batches that all contain the same
frame and compared that frame's intermediate features. All comparisons are bit-exact:

- After patch embedding and blocks 0–3, the frame's features are identical whatever the other frames are.
- Before block 4 the model sets token 0 of each frame to a *reference* or a *non-reference* camera token. The
  reference frame is chosen from the block-2 features of all frames (an ArgMin over a score). So block 4 is per
  image *given the frame's role*: its output is identical across batches when the frame has the same role, and
  differs when the role changes.
- The reference selection itself mixes frames, so it is counted in stage 2. It is tiny (0.1 ms on the GPU).

So a frame's blocks 0–3 can always be reused, and its block 4 can be reused as long as it is not the reference in
one window and a non-reference frame in the next.

### Time per stage

CPU: onnxruntime FP32 on the i7-10750H, 10 runs. GPU: TensorRT FP16 on the GTX 1650 Ti, 21 runs.

| stage | CPU ms | CPU share | GPU ms | GPU share | inside the stage (CPU / GPU ms) |
| --- | --- | --- | --- | --- | --- |
| 1. Per image: patch embedding + blocks 0–4 | 1,985 | 25.6% | 409 | 35.0% | self-attention 969 / 171, MLP 935 / 236, norms and other 81 / 3 |
| 2. Cross-view: reference selection + blocks 5–11 | 4,704 | **60.7%** | 721 | **61.5%** | cross-frame attention 2,516 / 291, MLP 1,369 / 326, self-attention 674 / 99, norms and other 146 / 4 |
| 3. Camera head | 1.1 | 0.0% | 0.1 | 0.0% | |
| 4. Depth head (DPT) | 1,060 | 13.7% | 37 | 3.1% | |
| Other (input / output ops, reformat copies) | 0.8 | 0.0% | 4.3 | 0.4% | |
| **Total** | **7,751** | | **1,171** | | |

![Time per stage of da3_base_5, CPU and GPU](images/da3_vo_profile_stages.png)

- **The cross-view stage is about 60% of the time on both CPU and GPU.** It holds all 4 cross-frame blocks plus 3
  self-attention blocks that come after frames have mixed.
- **The per-image stage is a quarter (CPU) to a third (GPU) of the time**, about 400 ms per frame on CPU and 82 ms
  per frame on the GPU.
- **The camera head is free; the depth head is 14% on CPU but only 3% on the GPU**, because its convolutions run
  well in FP16.

What this means for `SequentialDA3VO` (N = 5, overlap 1, so 4 new frames per window):

- **Reusing the shared frame's stage 1** saves 1 of the 5 per-image passes: about 400 ms of 7,751 ms on CPU (5%)
  and 82 ms of 1,171 ms on the GPU (7%). If the shared frame changes role (reference or not), only its block 4
  has to be recomputed.
- **Running stage 1 as frames arrive** does not reduce total compute, but it takes most of the per-image work off
  the critical path. Once the last frame of a window arrives, only its own stage 1 plus stages 2–4 remain: about
  6,160 ms instead of 7,751 ms on CPU, and about 840 ms instead of 1,171 ms on the GPU.
- The cross-view stage is where a speed-up would matter most: it grows with the window size N, and its
  cross-frame attention grows with the square of N.

### Dataflow

The stages as they are wired in the `da3_base_5` ONNX graph (read from the graph, not from the paper). Times are
**CPU / GPU** ms. Block times are per block (attention + MLP + norms).

```mermaid
flowchart TD
  img["image<br/>1 × 5 × 3 × 280 × 504"] --> pe

  subgraph S1["1. Per image: 1,985 / 409 ms"]
    pe["Patch embedding: 14 × 14 conv + cls token<br/>5 frames × 721 tokens × 768<br/>0.7 / 0.7 ms"]
    pe --> b0["Blocks 0–2: self-attention<br/>407 / 81 ms each"]
    b0 --> b3["Block 3: self-attention<br/>407 / 81 ms"]
    b3 --> b4["Block 4: self-attention, RoPE from here on<br/>token 0 = reference or non-reference camera token<br/>407 / 81 ms"]
  end

  subgraph S2["2. Cross-view: 4,704 / 721 ms"]
    ref["Reference-view selection<br/>ArgMin over all frames, frames reordered<br/>0.1 ms on GPU"]
    b5["Block 5: cross-frame attention<br/>1 × 3,605 tokens<br/>838 / 120 ms"]
    b5 --> b6["Block 6: self-attention<br/>407 / 81 ms"]
    b6 --> b7["Block 7: cross-frame attention<br/>838 / 120 ms"]
    b7 --> b8["Block 8: self-attention<br/>407 / 81 ms"]
    b8 --> b9["Block 9: cross-frame attention<br/>838 / 120 ms"]
    b9 --> b10["Block 10: self-attention<br/>407 / 81 ms"]
    b10 --> b11["Block 11: cross-frame attention<br/>838 / 120 ms"]
    f1["Feature 1<br/>block 4 ‖ norm(block 5)"]
    f2["Feature 2<br/>block 6 ‖ norm(block 7)"]
    f3["Feature 3<br/>block 8 ‖ norm(block 9)"]
    f4["Feature 4<br/>block 10 ‖ norm(block 11)"]
  end

  b0 -.->|"block-2 features of all frames"| ref
  ref -.->|"order + which frame is the reference"| b3
  b4 --> b5
  b4 & b5 --> f1
  b6 & b7 --> f2
  b8 & b9 --> f3
  b10 & b11 --> f4

  subgraph S3["3. Camera head: 1.1 / 0.1 ms"]
    cam["MLP → FOV, quaternion, translation"]
  end

  subgraph S4["4. Depth head: 1,060 / 37 ms"]
    dpt["DPT: project + resize, 4 fusion stages, output convs"]
  end

  f1 & f2 & f3 & f4 --> dpt
  f4 -->|"token 0, 1,536-d"| cam
  dpt --> depth["depth, depth_conf<br/>1 × 5 × 280 × 504"]
  cam --> pose["intrinsics 1 × 5 × 3 × 3<br/>extrinsics (w2c) 1 × 5 × 3 × 4"]

  classDef self fill:#dbe9fb,stroke:#257de0,color:#191919
  classDef cross fill:#fde3d4,stroke:#f47230,color:#191919
  classDef head fill:#f2f2f2,stroke:#666666,color:#191919
  class pe,b0,b3,b4,b6,b8,b10 self
  class ref,b5,b7,b9,b11 cross
  class dpt,cam head
```

- Blue nodes work within each frame (5 sequences of 721 tokens); orange nodes combine frames. Blocks 6, 8 and 10
  attend within each frame too, but their input already mixes frames, so they belong to stage 2.
- The four features concatenate the output of a self-attention block with the normalised output of the
  cross-frame block after it (2 × 768 channels), with the frames put back in input order. The depth head uses all
  four; the camera head uses only token 0 of the last one.
- 721 tokens per frame = 20 × 36 patches + 1 cls token.

Inside one block (blocks 0–3 skip RoPE). Times are per block, CPU / GPU:

```mermaid
flowchart TD
  x["tokens in<br/>self: 5 × 721 × 768 · cross: 1 × 3,605 × 768"] --> n1["LayerNorm"]
  n1 --> qkv["QKV projection 768 → 3 × 768<br/>self 61.8 / 16.8 · cross 61.5 / 16.3"]
  qkv --> qk["Q/K norm + RoPE<br/>self 16.3 / 0.1 · cross 30.6 / 0.5"]
  qk --> sdpa["Q·Kᵀ → softmax → · V, 12 heads × 64<br/>self 90.7 / 11.1 · cross 498.5 / 50.3"]
  sdpa --> proj["Output projection 768 → 768<br/>self 22.0 / 5.5 · cross 20.4 / 5.4"]
  proj --> r1(("+ layer scale<br/>residual"))
  x --> r1
  r1 --> n2["LayerNorm"]
  n2 --> mlp["MLP: fc1 768 → 3,072, GELU, fc2 3,072 → 768<br/>self 189 / 47 · cross 197 / 47"]
  mlp --> r2(("+ layer scale<br/>residual"))
  r1 --> r2
  r2 --> y["tokens out"]

  classDef hot fill:#fde3d4,stroke:#f47230,color:#191919
  class sdpa hot
```

- Only the attention core (orange) depends on the token grouping: its cost grows with the square of the sequence
  length, so it is 5.5× more expensive in a cross-frame block on CPU and 4.5× on the GPU. Everything else costs
  about the same in both kinds of block because it is applied to each token separately.
- Not shown: reshapes and transposes (15–18 ms on CPU, under 0.3 ms on the GPU) and the norms, layer scales and
  residual adds (11–12 ms on CPU, 0.3 ms on the GPU).

### Detail: by component

The same profiles, split by kind of work instead of by stage.

| component | CPU ms | CPU share | GPU ms | GPU share |
| --- | --- | --- | --- | --- |
| Patch embedding | 0.7 | 0.0% | 0.7 | 0.1% |
| Self-attention (8 blocks) | 1,643 | 21.2% | 270 | 23.1% |
| Cross-frame attention (4 blocks) | 2,516 | **32.5%** | 291 | 24.8% |
| MLP (12 blocks) | 2,304 | 29.8% | 562 | **48.0%** |
| Norms, layer scale, residuals | 141 | 1.8% | 3 | 0.3% |
| Token reshuffle, camera token, output norms | 85 | 1.1% | 3 | 0.3% |
| Depth head (DPT) | 1,060 | 13.7% | 37 | 3.1% |
| Camera head | 1.1 | 0.0% | 0.1 | 0.0% |
| Other (input / output ops, reformat copies) | 0.8 | 0.0% | 4.3 | 0.4% |
| **Total** | **7,751** | | **1,171** | |

![Share of da3_base_5 inference time per component](images/da3_vo_profile_components.png)

Attention cost per block, by step. TensorRT runs Q·Kᵀ, softmax and attention · V as one fused kernel, so the GPU
only has the sum of the two:

| step | self-attention CPU / GPU ms per block | cross-frame CPU / GPU ms per block |
| --- | --- | --- |
| QKV projection | 61.8 / 16.8 | 61.5 / 16.3 |
| Q/K norm | 4.2 / 0.0 | 8.2 / 0.1 |
| RoPE | 12.1 / 0.1 | 22.4 / 0.4 |
| Q·Kᵀ + softmax | 73.7 / fused | **400.6** / fused |
| attention · V | 17.0 / fused | 97.9 / fused |
| Q·Kᵀ + softmax + attention · V | 90.7 / 11.1 | 498.5 / **50.3** |
| Output projection | 22.0 / 5.5 | 20.4 / 5.4 |
| Reshape / transpose / other | 14.5 / 0.1 | 18.1 / 0.2 |
| **Total** | **205 / 34** | **629 / 73** |

![Attention cost per block, self vs cross-frame (CPU)](images/da3_vo_profile_attention.png)

- **On CPU, cross-frame attention is the largest cost** (32.5%). One cross-frame attention costs about 3× a
  self-attention (629 vs 205 ms): one 3,605 × 3,605 matrix per head instead of five 721 × 721 matrices, so 5× the
  multiply-adds, and the softmax over that matrix is the largest single step.
- **On the GPU the MLP is the largest cost (48%).** The fused attention kernel does not write the attention matrix
  to memory, which removes most of the softmax cost.
- **The backbone is 86% of the time on CPU and 96.5% on the GPU.** Fewer tokens (lower resolution) would cut
  attention and MLP together; a smaller window N cuts the cross-frame share.

### How the numbers were measured

- **CPU**: onnxruntime expands some ops when it loads the model (softmax and GELU become several ops without a
  module name). Those kernels are assigned to the module of the kernel that ran just before them, so every
  millisecond is accounted for. Shares vary by at most ±1.2 percentage points across the 10 runs. Absolute times
  drift by more than 10% between invocations on this laptop (this run: 7,751 ms; an earlier one: 6,826 ms, with
  every component share within 0.5 points of this one), so compare shares rather than milliseconds.
- **GPU**: TensorRT fuses many ONNX nodes into one kernel. Built with `--profilingVerbosity=detailed`, each engine
  layer lists the ONNX nodes it came from, and a fused layer is split over the stages and components of its
  source nodes. Only 4 ms of the 1,171 ms is in layers that span more than one component (e.g. a norm fused into
  the next matmul), and 4 ms is in reformat copies with no source node. TensorRT reports one mean per layer, so
  there is no per-run spread; its total matches the measured GPU compute time (1,169 ms).

## Notes

- `da3_small_2` is the slowest per frame among the small models: with N = 2 and overlap 1, every frame is inferred
  twice.

## Caveats

- The stage and component breakdowns cover onnxruntime on CPU and TensorRT FP16 on the GPU. Triton's ONNX Runtime GPU
  backend was not profiled; its split is likely between the two.
- Latencies are ONNX Runtime on a GTX 1650 Ti. With TensorRT and a larger GPU the absolute numbers will change; the
  relative cost of the models should not change much.

## Reproduce

```bash
GRPC_PORT=8101 ./da3_vo/triton/run_triton_server.sh          # 8001 if free
D=/path/to/EasyGaussianSplatting/data
IMG=$D/VID_20260902_113042_00_006/images/front

# speed: GPU (Triton) and CPU only
python benchmark/benchmark_latency.py --backend triton --triton-url localhost:8101 --image-dir $IMG \
  --output output/da3_vo_latency/gpu.json
python benchmark/benchmark_latency.py --backend onnxruntime --ort-providers CPUExecutionProvider \
  --image-dir $IMG --output output/da3_vo_latency/cpu.json

# where the time goes in da3_base_5 (CPU)
python benchmark/profile_components.py --model da3_base_5 --providers CPUExecutionProvider \
  --image-dir $IMG --runs 10 --warmup 2 --output output/da3_vo_profile/da3_base_5_cpu.json

# where the time goes in da3_base_5 (GPU, TensorRT FP16; run trtexec inside the Triton image)
docker run --rm --gpus all -v $PWD:/repo ghcr.io/mapmindai/tritonserver_amd64:latest \
  /usr/src/tensorrt/bin/trtexec \
  --onnx=/repo/third_party/EasyTensorRT/model_repository/depthanything3_onnx/1/da3_base_5_504x280.onnx \
  --fp16 --precisionConstraints=obey --profilingVerbosity=detailed --separateProfileRun --iterations=20 \
  --exportProfile=/repo/output/da3_vo_profile/trt/profile.json --exportLayerInfo=/repo/output/da3_vo_profile/trt/layers.json
python benchmark/profile_components.py --model da3_base_5 --trt-profile output/da3_vo_profile/trt/profile.json \
  --trt-layers output/da3_vo_profile/trt/layers.json --output output/da3_vo_profile/da3_base_5_trt_fp16.json

# charts (then copy the PNGs into this wiki's images/ folder)
python benchmark/plot_benchmark.py --output-dir output/da3_vo_charts \
  --latency output/da3_vo_latency/gpu.json output/da3_vo_latency/cpu.json \
  --latency-labels "GPU: GTX 1650 Ti, Triton ONNX Runtime" "CPU only: onnxruntime, 12 threads" \
  --profiles output/da3_vo_profile/da3_base_5_cpu.json output/da3_vo_profile/da3_base_5_trt_fp16.json \
  --profile-labels "CPU: onnxruntime FP32, i7-10750H" "GPU: TensorRT FP16, GTX 1650 Ti"
```
