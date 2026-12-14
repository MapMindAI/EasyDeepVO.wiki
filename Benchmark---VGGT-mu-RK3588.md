# Benchmark - VGGT-μ on the RK3588 NPU

How fast [VGGT-μ](https://github.com/davnords/vggt-mu) (pose-only VO) runs on the RK3588 NPU, and what fp16 fixes,
graph rewrites, splitting the model and int8 quantization did to time and accuracy. Code and models: `vggt_rk3588/`
(its README has the step-by-step log).

## Summary

- **One 5-frame window at 144×256 takes 807 ms as one model, down from 1025 ms**, from exact fp16 graph rewrites.
- **Split into a per-frame encoder (68 ms per frame) and the rest (444 ms per window)**, each frame is encoded once
  as it arrives and reused by every window containing it. A sliding window with one new frame then costs about
  **510 ms**. With 5 new frames per window, the rest on core 0 and the encoder on cores 1 and 2 run at the same time:
  **632 ms per window**.
- **Accuracy is unchanged** by the rewrites and the split: over 24 held-out windows, scale error median about 1% and
  translation error median about 1.3% of travel, all within fp16 noise.
- **Every int8 variant broke the outputs** (scale error median 29% even with only the MLP matmuls in int8).
- **What is left:** the rest is mostly global attention over 805 tokens, 155 ms (13 ms × 12 loop steps on one core).

## Setup

Firefly ROC-RK3588S-PC (3 NPU cores), librknnrt 2.5.0, rknn-toolkit2 2.4.2a1 on the host, rknn-toolkit-lite2 on
the board. Windows of N = 5 frames at 144×256, no conditioning (VO). NPU and CPU governors at `performance` unless
noted (default governors are 10–15% slower and vary between sessions):

```bash
sudo sh -c 'echo performance > /sys/class/devfreq/fdab0000.npu/governor
  for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > $p/scaling_governor; done'
```

Times are medians of 20 `rknnlite` calls, input conversion included. Run dates 2026-12-10 to 2026-12-14.

## Pipeline

One window runs in three stages. In (a) each frame is processed on its own, so frames can be encoded in parallel and
their tokens buffered as they arrive. From (b) on, the frames attend to each other. The frame block also attends
within one frame, but it alternates with the global block every loop step, so it belongs to (b). The split models
are (a) for one frame, and (b) + (c).

```mermaid
flowchart LR
    subgraph A["(a) Per frame: parallel, can be buffered"]
        direction TB
        F1["frame 1<br/>3×144×256"] --> E1["patch embedding<br/>DINOv3 ViT-B, 12 blocks<br/>projection 768→384"]
        F2["frame 2"] --> E2["same encoder"]
        FN["frame N"] --> EN["same encoder"]
    end
    subgraph B["(b) Merged: frames interact, 12 loop steps"]
        direction TB
        T["17 special + 144 image<br/>tokens per frame"] --> FB["frame block<br/>attention within each frame"]
        FB --> GB["global block<br/>attention over N×161 tokens"]
        GB -->|"next step"| FB
    end
    subgraph C["(c) Pose heads"]
        direction TB
        CH["camera head<br/>per-frame pose"] --> RH["relative-pose head<br/>every frame pair"]
        CH --> SH["scale head<br/>metric scale"]
    end
    E1 --> T
    E2 --> T
    EN --> T
    GB -->|"after step 12"| CH
```

## Inference time

### One model

| Model | Default governors | `performance` |
| --- | --- | --- |
| fp16, first working export | 1190 ms | 1025 ms |
| fp16, graph rewrites | about 920 ms | **807 ms** |

The 5 frames run as one batch; RKNN splits only the convolutions across the 3 cores (attention, LayerNorm and layout
ops run on core 0), so extra cores barely help (1190 ms on 3 cores, 1232 ms on 1, before the rewrites).

### Split models

Per-frame encoder (`vggtmu_encoder_n1_144x256_fp16.rknn`, one frame in, its 144 tokens out):

| How the frames are run | Time | Per frame |
| --- | --- | --- |
| 1 frame, cores 0_1_2 | 68 ms | 68 ms |
| 1 frame, core 0 | 82 ms | 82 ms |
| 5 frames one after another, cores 0_1_2 | 372 ms | 74 ms |
| 5 frames batched in one model, cores 0_1_2 (as in the full model) | 350 ms | 70 ms |
| One context per core, 5 frames from a queue | 204 ms | 41 ms throughput |
| One context per core, 15 frames from a queue | 565 ms | 38 ms throughput, about 120 ms latency each |

Rest (`vggtmu_rest_n5_144x256_fp16.rknn`, the 5 frames' tokens in, the network outputs out):

| Setup | Time |
| --- | --- |
| Cores 0_1_2 | **444–458 ms** |
| Core 0 | 500 ms |
| Core 0, while encoders run on cores 1 and 2 (56 ms per frame there) | 632 ms |
| Cores 0_1_2, while encoders run on cores 1 and 2 | about 10 s: stalls, avoid |

Batching the frames saves almost nothing (70 vs 68–74 ms per frame); one context per core is what makes encoding
fast, at the cost of about 120 ms latency per frame (the cores share memory bandwidth).

### Streaming, per window

| Schedule | Per window |
| --- | --- |
| One model, every window from scratch | 807 ms |
| Split, 1 new frame per window (sliding window): encode it, then the rest | about 510 ms |
| Split, 5 new frames per window: encode them one context per core, then the rest | about 650 ms |
| Split, 5 new frames per window: rest on core 0 while the next window's frames are encoded on cores 1 and 2 | 632 ms |

## Where the time goes

Per-op profile (`RKNN_LOG_LEVEL=4`) of the one-model export, one profiled run. The op times add up to 773 ms of the
807 ms wall time; the rest is the input conversion and the call. The split models' times above match: 68 ms × 5
frames vs 327 ms for (a), 444 ms vs 452 ms for (b) + (c).

| Stage | First working export | Graph rewrites | Share |
| --- | --- | --- | --- |
| (a) Per frame: patch embedding, DINOv3 encoder, projection | 499 ms | **327 ms** (65 ms per frame) | 42% |
| (b) Merged: 12 × (frame block + global block) | 485 ms | **438 ms** | 56% |
| of which, frame blocks | 221 ms | 176 ms | |
| of which, global blocks | 262 ms | 261 ms | |
| (c) Pose heads: camera, relative-pose, scale | 14 ms | **14 ms** | 2% |
| Op time, total | 997 ms | 773 ms | |
| Wall time (median of 20) | 1025 ms | 807 ms | |

Op types per stage, rewritten model ((c) is under 4 ms for each):

| Stage | Attention (`exSDPAttention`) | Matmuls (`Conv`, `ConvAdd`) | LayerNorm | GELU | Split, Transpose, Reshape | Other |
| --- | --- | --- | --- | --- | --- | --- |
| (a) | 68 ms | 104 ms | 29 ms | 29 ms | 52 ms (161 before the rewrites) | 46 ms (block 0's softmax and Mul included) |
| (b) | 199 ms (global 155, frame 43) | 71 ms | 53 ms | 32 ms | 61 ms (97 before) | 22 ms |

- **The rewrites cut mostly (a):** 499 to 327 ms. Layout ops in (a) went from 161 to 52 ms: RoPE no longer needs
  reshapes and slicing, and the frames are no longer unstacked. In (b) only the frame blocks got faster (221 to
  176 ms).
- **(b) is the floor per window.** Global attention grows with the square of N × 161 tokens and runs on one core.
- **(c) is negligible.**

## Changes

### fp16 fixes (needed for correct outputs)

The RKNN model runs in fp16 (largest value 65504). Two exact fixes at export make it correct:

- **Encoder residual stream scaled by 1/8.** DINOv3's residual stream reaches 8.5e4 on a few channels. The patch
  embedding, class and storage tokens and layer scales are scaled by 1/8, and the LayerNorm eps by 1/64, so every
  LayerNorm output stays the same.
- **Overflow-safe attention in encoder block 0.** Its scores reach 7e5. They are computed divided by 64, the row
  maximum subtracted, then multiplied back before the softmax.

### Graph rewrites (speed, exact in fp32)

| Rewrite | Why | Saving |
| --- | --- | --- |
| Encoder RoPE in the channel layout: the qkv projection also outputs rotate_half(q) and rotate_half(k), with cos/sin tables tiled over the heads (cos 1, sin 0 on prefix tokens) and the attention scale folded in | q and k reach the attention layout through free reshapes, as v already did; before, each block paid about 8 ms of reshapes plus RoPE slicing | about 240 ms |
| Patch embedding on the stacked frames, as a 4×4 stride-4 space-to-depth convolution (one-hot weights), then a 4×4 stride-4 projection | RKNN ran the 16×16 stride-16 convolution at 9% MAC usage, and unstacking the frames before it was a CPU transpose | about 75 ms, measured together with block 0's RoPE in the channel layout |
| Frame block: q and k as (frames × heads, head dim, 1, tokens), the per-head qk LayerNorm over that channel axis, rotate_half as a 1×1 convolution | RKNN otherwise moved q and k through two more layouts every loop step | about 45 ms |

Every export is checked against the unmodified model in onnxruntime (largest error about 1e-4).

### Split into encoder and rest

`export_static_onnx.py --part encoder` exports (a), `--part rest` exports (b) + (c) on the encoder's tokens. In
onnxruntime, the per-frame encoder five times then the rest gives the full model's outputs exactly. The one-frame
encoder needs `convert_rknn.py --disable-rules bypass_two_transpose swap_transpose_concat` (the converter crashes
otherwise).

Tried without gain: `enable_flash_attention` (no change); computing block 0's row maximum with MaxPool on the NPU
instead of ReduceMax on the CPU (slower overall).

## Quantization (int8)

Calibration: 24 real 5-frame windows from 4 sequences. Accuracy on 24 other windows.

| Variant | Time | Scale error, median | Usable |
| --- | --- | --- | --- |
| fp16 (reference) | 821 ms | 0.95% | yes |
| Full int8 (w8a8, per-channel weights), first export | 905 ms (vs 1190 fp16) | outputs wrong | no |
| Hybrid, `auto_hybrid` (layers under cosine 0.98 kept fp16) | 820 ms (vs 853 fp16) | 432% | no |
| Hybrid, only the 80 MLP matmuls int8 (`hybrid_quantization_step1/2`) | 776 ms | 29% | no |

The fp16 reference in the MLP-only row is 821 ms in that session, against 807 ms above: run-to-run spread. int8
would also need a matmul-heavy profile to pay off; here most of the time is attention, normalization and layout ops
that int8 does not speed up.

## Accuracy

NPU outputs vs onnxruntime fp32 on 24 held-out windows (6 per sequence, 4 sequences), poses from vggt-mu's solver.
Translation error is the largest per-frame error in each window, relative to the window's travel.

| Model | Scale error median (max) | Translation error / travel, median (max) |
| --- | --- | --- |
| fp16, first working export | 0.70% (4.6%) | 1.35% (3.6%) |
| fp16, graph rewrites | 0.95% (3.5%) | 1.36% (3.2%) |
| fp16, split (encoder per frame, then rest) | 1.13% (3.6%) | 1.28% (3.1%) |
| int8, MLP matmuls only | 29% (125%) | 27% (97%) |

A single window does not separate the fp16 models: on the reference window the rewritten model's scale was off by
2.4% and the original's by 0.4%, while over 24 windows they are the same.

## Reproduce

The split models are in the repo, `vggt_rk3588/models/` (git-lfs). To rebuild and rerun, see
`vggt_rk3588/README.md`: `export_static_onnx.py --part encoder|rest` (host, vggt-mu env) → `convert_rknn.py` (host,
rknn-toolkit2) → `benchmark_split_npu.py` (board) → `compare_poses.py` (host). The one-model path uses
`export_static_onnx.py` and `benchmark_npu.py`.
