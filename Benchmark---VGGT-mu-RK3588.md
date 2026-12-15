# Benchmark - VGGT-μ on the RK3588 NPU

How fast [VGGT-μ](https://github.com/davnords/vggt-mu) runs on the RK3588 NPU, for visual odometry (VO) and for
localization against a map, and what the fp16 fixes, graph rewrites, splitting the model and int8 quantization did to
time and accuracy. Code: `vggt_rk3588/`; step-by-step log: `docs/vggt_rk3588_progress.md`.

## Contents

- [Summary](#summary)
- [Setup](#setup)
- [Pipeline](#pipeline)
- [VO: inference time](#vo-inference-time): [one model](#one-model), [split models](#split-models), [streaming, per window](#streaming-per-window)
- [Localization: inference time](#localization-inference-time)
- [Localization with a reusable map cache](#localization-with-a-reusable-map-cache): [time](#time), [accuracy](#accuracy)
- [Loop steps](#loop-steps)
- [Where the time goes](#where-the-time-goes)
- [Accuracy](#accuracy-1): [VO](#vo), [localization](#localization)
- [Changes](#changes): [fp16 fixes](#fp16-fixes-needed-for-correct-outputs), [graph rewrites](#graph-rewrites-speed-exact-in-fp32), [split into encoder and rest](#split-into-encoder-and-rest), [quantization (int8)](#quantization-int8)
- [Reproduce](#reproduce)

## Summary

- **VO, 5-frame windows at 144×256: 807 ms as one model** (from 1025 ms, through exact fp16 graph rewrites). Split
  into a per-frame encoder (68 ms per frame) and the rest (444 ms per window), a sliding window with one new frame costs
  about **510 ms**. Accuracy is unchanged: scale error median about 1% over 24 held-out windows.
- **Localization at 256×224 with map poses and focal lengths: 946 ms per query with 5 images, 1140 ms with 6,
  1440 ms with 7, 1711 ms with 8.** The map images' encoder output (168 KiB each) is computed once and buffered, so each
  query encodes only itself.
- **The NPU keeps onnxruntime's localization recall within 1 point** at every window size, over the benchmark's 4268
  queries with 5–8 images: 49.3% vs 49.8% within 0.25 m / 2°, 59.1% vs 59.0% within 1 m / 10°.
- **Localization with a reusable map cache (vggt-mu's `VGGTMu.query`): 410–560 ms per query** with 4–7 map images,
  2.3–3× faster than the full model, but less accurate: recall at 0.25 m / 2° 41.8% vs 49.8% (with the query's focal
  length). Only for a fixed set of map images: rebuilding the cache per query is slower than the full model.
- **Loop steps (8–16, default 12) trade time for accuracy linearly:** 8 steps cut the full model's localization to
  648–1173 ms (−28 to −31%) for 46.1% recall at 0.25 m / 2° (−3.7 points); 16 steps give 51.6% (+1.8) at 1193–2273 ms.
- **Every int8 variant broke the outputs** (scale error median 29% even with only the MLP matmuls in int8).
- **What is left:** global attention over all frames' tokens, on one core: 155 ms of the VO window, 677 ms of the
  7-image localization query.

## Setup

Firefly ROC-RK3588S-PC (3 NPU cores), librknnrt 2.5.0, rknn-toolkit2 2.4.2a1 on the host, rknn-toolkit-lite2 on the
board. Image sizes are height × width. NPU and CPU governors at `performance` unless noted (default governors are
10–15% slower and vary between sessions):

```bash
sudo sh -c 'echo performance > /sys/class/devfreq/fdab0000.npu/governor
  for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > $p/scaling_governor; done'
```

Times are medians of 10–20 `rknnlite` calls, input conversion included. Run dates 2026-12-10 to 2026-12-14.

| Use | Input | Conditioning | Images per call |
| --- | --- | --- | --- |
| VO | 144×256 (144 image tokens per frame) | none | 5 |
| Localization | 256×224 (224 image tokens per frame) | map images' poses and focal lengths; the query last | 5–8 |

## Pipeline

One call runs in three stages. In (a) each frame is processed on its own, so frames can be encoded in parallel and
their tokens buffered as they arrive. From (b) on, the frames attend to each other. The frame block also attends
within one frame, but it alternates with the global block every loop step, so it belongs to (b). The split models are
(a) for one frame, and (b) + (c).

```mermaid
flowchart LR
    subgraph A["(a) Per frame: parallel, can be buffered"]
        direction TB
        F1["frame 1"] --> E1["patch embedding<br/>DINOv3 ViT-B, 12 blocks<br/>projection 768→384"]
        F2["frame 2"] --> E2["same encoder"]
        FN["frame N"] --> EN["same encoder"]
    end
    subgraph B["(b) Merged: frames interact, 12 loop steps"]
        direction TB
        T["17 special + image tokens per frame<br/>(+ pose embedding, localization)"] --> FB["frame block<br/>attention within each frame"]
        FB --> GB["global block<br/>attention over all frames' tokens"]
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

For localization, the pose embedding (PoseConditioner, 2 ms in numpy) and the input of (b) (special tokens + image
tokens + pose embedding, about 1 ms) are computed on the board's CPU, so one rest model per N takes a single input.

## VO: inference time

144×256, N = 5, no conditioning.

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

## Localization: inference time

256×224, map images first and the query last, poses and focal lengths of the map images as conditioning. Real
benchmark queries, cores 0_1_2.

| Stage | N = 5 | N = 6 | N = 7 | N = 8 |
| --- | ---: | ---: | ---: | ---: |
| Encoder, 1 frame | 113 ms | 113 ms | 113 ms | 113 ms |
| Pose embedding and input of (b), numpy | 3 ms | 3 ms | 3 ms | 3 ms |
| Rest | 811 ms | 1015 ms | 1275 ms | 1576 ms |
| **Per query, map tokens buffered**: encode the query, then the rest | **946 ms** | **1140 ms** | **1440 ms** | **1711 ms** |
| Per query, all N images encoded (one context per core), then the rest | 1160 ms | 1395 ms | 2043 ms | 2100 ms |

Buffering the map tokens saves 200–600 ms per query and costs 168 KiB per map image (224 tokens × 384 fp16): the
benchmark's maps retrieve 419–1022 distinct images, 70–170 MiB. Encoding a whole map ahead runs at about 62 ms per
image with one context per core.

## Localization with a reusable map cache

vggt-mu's `VGGTMu.query` runs the map images once into a `ReferenceCache`: for each of the 12 loop steps, the global
block's keys and values, plus the camera head's. A query image then runs alone through the loop, attending to the cache;
the map images never attend to it. `export_static_onnx.py --part cache` exports the first step (the map images' input
of (b) → the cache: 35–62 MiB for 4–7 images), `--part query` the second (one image's input of (b) and the cache → its
edges to the map images). The query pose is fused from those edges as vggt-mu's odometry tracks a frame: edges with
confidence ≥ 0.9 (else the best one), each giving `map_c2w @ relative`, averaged with weights from the information
matrices. vggt-mu's solver can't take them: its rotation averaging reads only the map-to-query edges.

### Time

256×224, cores 0_1_2, the full model's rest timed in the same session.

| Stage | 4 map images (N = 5) | 5 (N = 6) | 6 (N = 7) | 7 (N = 8) |
| --- | ---: | ---: | ---: | ---: |
| Encoder, 1 image | 110 ms | 110 ms | 110 ms | 110 ms |
| Query model, cache passed in fp32 | 298 ms | 344 ms | 395 ms | 451 ms |
| Query model, cache passed in fp16 | 227 ms | 303 ms | 285 ms | 387 ms |
| **Per query, cache reused**: encode the query, then the query model | **410 ms** | **457 ms** | **509 ms** | **562 ms** |
| Cache model | 614 ms | 956 ms | 1301 ms | 1532 ms |
| Per query, cache rebuilt: cache model, encode, query model | 1056 ms | 1435 ms | 1695 ms | 2222 ms |
| Full model's rest, N = map images + 1 | 803 ms | 1013 ms | 1310 ms | 1546 ms |
| Full model per query, map tokens buffered (above) | 946 ms | 1140 ms | 1440 ms | 1711 ms |

- **The cache pays off only when reused.** The cache model writes out 33 tensors of keys and values and is as slow as
  the full model's rest with one more image. In the benchmark every query retrieves its own map images.
- **Moving the cache costs 50–110 ms per query** (fp32 vs fp16 rows). The C API's `rknn_set_io_mem` would keep it on
  the NPU between queries (not tried).

### Accuracy

All 4744 benchmark queries in PyTorch fp32 (`localization_query_accuracy.py`); the table is the 4268 with 5–8 images.
`query`: `VGGTMu.query` as upstream, so the query image gets no conditioning. `query + focal`: the query's focal length
embedding added to its input, as the full model gets it (free on the NPU: the input is summed on the host).

| Method | < 0.25 m, 2° | < 0.5 m, 5° | < 1 m, 10° | Median error |
| --- | ---: | ---: | ---: | ---: |
| Full model, benchmark solver | 49.8% | 55.1% | 59.0% | 0.25 m, 0.63° |
| Full model, its query-to-map edges fused as above | 49.6% | 55.0% | 58.8% | 0.26 m, 0.60° |
| `query` | 36.1% | 45.0% | 53.6% | 0.70 m, 1.69° |
| `query + focal` | 41.8% | 49.9% | 56.2% | 0.48 m, 1.10° |

Per number of images, recall at 0.25 m / 2° (full model / `query` / `query + focal`): N = 5 70.7 / 54.3 / 57.5%,
N = 6 56.8 / 43.5 / 49.1%, N = 7 40.5 / 26.9 / 34.1%, N = 8 27.7 / 16.7 / 22.8%.

- **Fusing the edges is not the loss:** applied to the full model's edges it stays within 3 cm (median) of the solver.
- **The loss is fine accuracy** (−8 points at 0.25 m / 2°, −3 at 1 m / 10°), likely because the map images never see
  the query. The query's focal length recovers about 40% of it.
- **The NPU matches PyTorch:** on the first 30 queries per N, with both models on the NPU, the error differs from
  PyTorch's by 1.3 cm (median; 4.9 cm p90) with the focal length, and recall is the same.

## Loop steps

VGGT-μ runs its trunk for 12 loop steps and was trained with 8 to 16. Each step count was exported with
`export_static_onnx.py --steps` and timed on the board in one session (256×224, cores 0_1_2, clocks pinned, median of 10
runs; cells vary by up to about 100 ms). Accuracy is on the 4268 benchmark queries with 5–8 images (PyTorch fp32, host).
Full model: encode the query, then the conditioned rest with the map tokens buffered. Map cache: encode the query, then
the query model, with the cache reused.

![Accuracy vs time per query, and time vs loop steps](images/vggtmu_rk3588_loop_steps.png)

| Steps | Full model, R = 4 / 5 / 6 / 7 map images | Map cache, R = 4 / 5 / 6 / 7 | Cache model, R = 4 / 7 |
| ---: | --- | --- | --- |
| 8 | 648 / 815 / 980 / 1173 ms | 314 / 345 / 378 / 412 ms | 417 / 1065 ms |
| 10 | 779 / 964 / 1183 / 1401 ms | 417 / 405 / 443 / 484 ms | 514 / 1323 ms |
| 12 | 904 / 1117 / 1422 / 1698 ms | 420 / 458 / 504 / 551 ms | 639 / 1586 ms |
| 14 | 1037 / 1285 / 1829 / 1948 ms | 456 / 583 / 569 / 626 ms | 713 / 1855 ms |
| 16 | 1193 / 1431 / 1954 / 2273 ms | 505 / 570 / 628 / 699 ms | 856 / 2112 ms |

Recall at 0.25 m, 2° / at 1 m, 10° and the median error:

| Steps | Full model, benchmark solver | `query` | `query + focal` |
| ---: | --- | --- | --- |
| 8 | 46.1% / 56.5%, 0.38 m, 0.84° | 31.7% / 51.6%, 0.85 m, 1.93° | 38.1% / 54.4%, 0.62 m, 1.34° |
| 10 | 48.1% / 57.8%, 0.31 m, 0.68° | 34.6% / 52.8%, 0.77 m, 1.74° | 40.8% / 55.6%, 0.52 m, 1.21° |
| 12 | 49.8% / 59.0%, 0.25 m, 0.63° | 36.1% / 53.6%, 0.70 m, 1.69° | 41.8% / 56.2%, 0.48 m, 1.10° |
| 14 | 50.9% / 59.8%, 0.22 m, 0.58° | 36.7% / 53.9%, 0.70 m, 1.62° | 42.4% / 56.7%, 0.45 m, 1.04° |
| 16 | 51.6% / 60.5%, 0.21 m, 0.56° | 36.9% / 54.2%, 0.67 m, 1.60° | 42.6% / 57.0%, 0.45 m, 0.99° |

Per number of images, full model at 0.25 m / 2°, steps 8 → 16: N = 5 67.6 → 71.8%, N = 6 53.8 → 58.6%, N = 7
35.9 → 42.9%, N = 8 23.8 → 29.2%.

- **Time is linear in the steps** apart from the encoder (110 ms): each step costs the full model about 70 ms at R = 4
  and 140 ms at R = 7, and the map cache's query 24–36 ms.
- **Accuracy still grows past 12 steps**, by smaller amounts: 8 → 12 adds 3.7 points at 0.25 m / 2° for the full model,
  12 → 16 adds 1.8. The query model gains less (+0.8 with the focal length, 12 → 16).
- **The step count doesn't close the gap between the two:** the full model at 8 steps (46.1%) beats the map cache at 16
  (42.6%) and costs 1.5–2.1x the time of the map cache at 12 steps.

## Where the time goes

Per-op profiles (`RKNN_LOG_LEVEL=4`), one profiled run each. Op times add up to within 5% of the wall times above.

| Stage | VO, one model, first working export | VO, one model, graph rewrites | Localization, N = 7 (split models) |
| --- | --- | --- | --- |
| (a) Per frame: patch embedding, DINOv3 encoder, projection | 499 ms | **327 ms** (65 ms per frame) | 116 ms (the query only) |
| (b) Merged: 12 × (frame block + global block) | 485 ms | **438 ms** | **1272 ms** |
| of which, frame blocks | 221 ms | 176 ms | 368 ms |
| of which, global blocks | 262 ms | 261 ms | 904 ms (attention 677) |
| (c) Pose heads: camera, relative-pose, scale | 14 ms | **14 ms** | 20 ms |
| Op time, total | 997 ms | 773 ms | 1412 ms |
| Wall time | 1025 ms | 807 ms | 1440 ms |

Op types per stage, VO rewritten model ((c) is under 4 ms for each):

| Stage | Attention (`exSDPAttention`) | Matmuls (`Conv`, `ConvAdd`) | LayerNorm | GELU | Split, Transpose, Reshape | Other |
| --- | --- | --- | --- | --- | --- | --- |
| (a) | 68 ms | 104 ms | 29 ms | 29 ms | 52 ms (161 before the rewrites) | 46 ms (block 0's softmax and Mul included) |
| (b) | 199 ms (global 155, frame 43) | 71 ms | 53 ms | 32 ms | 61 ms (97 before) | 22 ms |

- **The rewrites cut mostly (a):** 499 to 327 ms. Layout ops in (a) went from 161 to 52 ms: RoPE no longer needs
  reshapes and slicing, and the frames are no longer unstacked. In (b) only the frame blocks got faster (221 to
  176 ms).
- **(b) is the floor per call.** Global attention grows with the square of the token count (805 for VO, 1687 for the
  7-image localization query) and runs on one core: 13 ms per loop step for VO, 56 ms for localization at N = 7.
- **(c) is negligible.**

## Accuracy

### VO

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

### Localization

Every query of the [localization benchmark](Benchmark---VGGT-mu-Localization) with 5–8 images (4268 of 4744), run on
the NPU and solved by the benchmark's own `evaluate_pair` (known map poses fixed). Recall is against ground truth; the
pose difference is NPU vs onnxruntime.

| N | Queries | NPU vs onnxruntime, position median / p95 | rotation median / p95 | < 0.25 m, 2°: onnxruntime / NPU | < 1 m, 10°: onnxruntime / NPU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 888 | 0.011 / 1.03 m | 0.07 / 3.8° | 70.7% / 70.4% | 78.3% / 78.7% |
| 6 | 1346 | 0.023 / 2.04 m | 0.09 / 6.4° | 56.8% / 56.5% | 65.0% / 65.1% |
| 7 | 1315 | 0.086 / 3.93 m | 0.18 / 15.1° | 40.5% / 40.1% | 51.3% / 51.1% |
| 8 | 719 | 0.241 / 6.70 m | 0.31 / 38.3° | 27.7% / 26.7% | 38.0% / 38.2% |
| All | 4268 | 0.042 / 3.36 m | 0.11 / 12.5° | 49.8% / 49.3% | 59.0% / 59.1% |

The wide tails are on queries onnxruntime already gets wrong: 97% of the 587 queries whose NPU and onnxruntime poses
differ by more than 1 m are more than 1 m or 10° off in onnxruntime too. fp16 moves the solver's answer on
ill-conditioned queries, not on good ones.

## Changes

### fp16 fixes (needed for correct outputs)

The RKNN model runs in fp16 (largest value 65504). Two exact fixes at export make it correct:

- **Encoder residual stream scaled by 1/8.** DINOv3's residual stream reaches 8.5e4 on a few channels. The patch
  embedding, class and storage tokens and layer scales are scaled by 1/8, and the LayerNorm eps by 1/64, so every
  LayerNorm output stays the same.
- **Overflow-safe attention in encoder block 0.** Its scores reach 7e5. They are computed divided by 64, the row
  maximum subtracted, then multiplied back before the softmax.

### Graph rewrites (speed, exact in fp32)

| Rewrite | Why | Saving (VO) |
| --- | --- | --- |
| Encoder RoPE in the channel layout: the qkv projection also outputs rotate_half(q) and rotate_half(k), with cos/sin tables tiled over the heads (cos 1, sin 0 on prefix tokens) and the attention scale folded in | q and k reach the attention layout through free reshapes, as v already did; before, each block paid about 8 ms of reshapes plus RoPE slicing | about 240 ms |
| Patch embedding on the stacked frames, as a 4×4 stride-4 space-to-depth convolution (one-hot weights), then a 4×4 stride-4 projection | RKNN ran the 16×16 stride-16 convolution at 9% MAC usage, and unstacking the frames before it was a CPU transpose | about 75 ms, measured together with block 0's RoPE in the channel layout |
| Frame block: q and k as (frames × heads, head dim, 1, tokens), the per-head qk LayerNorm over that channel axis, rotate_half as a 1×1 convolution | RKNN otherwise moved q and k through two more layouts every loop step | about 45 ms |

Every export is checked against the unmodified model in onnxruntime (largest error about 1e-4 for VO, 2e-4 to 6e-4
for the localization rest models with random poses and focal lengths).

### Split into encoder and rest

`export_static_onnx.py --part encoder` exports (a), `--part rest` exports (b) + (c) on the encoder's tokens, and
`--part conditioned-rest` exports (b) + (c) on the full input of (b), with the pose embedding added on the host. In
onnxruntime, the per-frame encoder then the rest gives the full model's outputs: exactly for VO, and within 1.2e-4 of
`vggtmu.onnx` on 20 real localization queries per N. The one-frame encoder needs
`convert_rknn.py --disable-rules bypass_two_transpose swap_transpose_concat` (the converter crashes otherwise).

Tried without gain: `enable_flash_attention` (no change); computing block 0's row maximum with MaxPool on the NPU
instead of ReduceMax on the CPU (slower overall).

### Quantization (int8)

Calibration: 24 real 5-frame VO windows from 4 sequences. Accuracy on 24 other windows.

| Variant | Time | Scale error, median | Usable |
| --- | --- | --- | --- |
| fp16 (reference) | 821 ms | 0.95% | yes |
| Full int8 (w8a8, per-channel weights), first export | 905 ms (vs 1190 fp16) | outputs wrong | no |
| Hybrid, `auto_hybrid` (layers under cosine 0.98 kept fp16) | 820 ms (vs 853 fp16) | 432% | no |
| Hybrid, only the 80 MLP matmuls int8 (`hybrid_quantization_step1/2`) | 776 ms | 29% | no |

The fp16 reference in the MLP-only row is 821 ms in that session, against 807 ms above: run-to-run spread. int8
would also need a matmul-heavy profile to pay off; here most of the time is attention, normalization and layout ops
that int8 does not speed up.

## Reproduce

The repo holds no RKNN models; build them with the Docker image (`artifacts/Dockerfile`, both environments) and
`vggt_rk3588/README.md`: `export_static_onnx.py --part encoder|rest|conditioned-rest` (host, vggt-mu env) →
`convert_rknn.py` (host, rknn-toolkit2) → `benchmark_split_npu.py` (board) → `compare_poses.py` (host). The one-model
path uses `export_static_onnx.py` and `benchmark_npu.py`. The 256×224 localization models and the localization run's
scripts (query recording, the board script, the replay through `evaluate_pair`) are not in the repo. The map-cache
split: `export_static_onnx.py --part cache|query`, `benchmark_query_npu.py` (board, timing) and
`localization_query_accuracy.py` (host, accuracy); its NPU accuracy check is not in the repo.

The models, logs and results behind these tables, including the scripts not in the repo, are on the NAS in
`/mnt/car/raw/looper/benchmark/vggt_rk3588/` (the map-cache run is in `localization_query_224x256/`, the loop-step
sweep in `loop_steps_224x256/`); the test set is
`/mnt/car/raw/looper/benchmark/vggtmu_loc_20261209/`.
