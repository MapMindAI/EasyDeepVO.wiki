# Benchmark - VGGT-μ Sparse Global Attention

[VGGT-μ](https://github.com/davnords/vggt-mu)'s global attention lets every token of every image attend to every other
one, so its cost grows with the square of the number of images. [ASAP-3R](https://arxiv.org/abs/2612.14391) makes it
sparse without retraining. Does that speed VGGT-μ up, on a GPU and on the RK3588? Scripts:
`vggt_mu/benchmark_global_attention.py`, `vggt_rk3588/benchmark_sparse_attention_npu.py`
([PR #22](https://github.com/MapMindAI/EasyDeepVO/pull/22); run dates 2026-12-17 and 18, GTX 1650 Ti).

## Summary

- **GPU, 32 images at 256×256: yes, 1.21× end to end at dense-level VO accuracy** (2901 → 2397 ms), with a 15% key
  budget, 64 clusters, the filter and warm start.
- **Fewer or smaller images: no.** The same settings give 1.05× at 16 images, are slower than dense at 8 and fewer, and
  give 1.06× at 32 images of 256×144.
- **The ceiling is low.** At 32 images, global attention takes 1138 of 2901 ms; the encoder takes as long and is
  unchanged.
- **Peak memory does not drop:** dense attention already runs in a memory-efficient kernel.
- **Attention mass:** each query's top 25% of keys hold 85–88% of its weight (paper: 73–98%), the selection 80%. Two
  of the six heads are diffuse, and lose most to any sparse selection ([below](#where-the-attention-mass-is)).
- **RK3588: the method itself does not help.** Its simplest part, a fixed set of keys in the first 6 of 12 loop steps,
  gives 1.15× for localization with 7 images, encoder excluded.

## How it works

Each query attends to part of the keys (image patches), the **key budget**, a percentage of all tokens:

- **Top keys** (half the budget): queries are grouped into clusters, and each cluster keeps the keys that match it best.
- **Coverage keys** (the other half): patches spread evenly over every image, the same for all queries. They are
  weighted up to stand for the keys left out.
- The 17 special tokens of every image are always kept, on top of the budget.

**Filter:** a coverage key that would have been a top key is not weighted up. **Warm start:** each loop step starts its
clusters from those of the step before. **Coverage-only:** no top keys and no clusters.

<details>
<summary>What the filter does</summary>

Coverage keys stand for all the keys a query leaves out, so log(beta) is added to their scores: each one weighs about
beta times its own weight, beta being the number of left-out keys per coverage key. At 256×256, beta is about 6.5 at a
25% budget and about 18 at 10%.

Some coverage keys are important keys themselves: they would have been among the cluster's top keys anyway. Weighting
them up multiplies an already large weight, and at small budgets one such key can dominate the query's output.

The filter scores each cluster's coverage keys against the cluster's mean query. A coverage key that scores above the
cluster's lowest top key counts as a top key: it keeps its own weight. beta is then recomputed over the remaining
coverage keys, which take all the weighting. The official ASAP-3R code does this per query; here it runs per cluster,
which costs one more clusters × coverage keys product.

It matters at small budgets, where beta is large: at 10% and 32 clusters the direction error drops from 10.1° to 5.2°.
At 25% it changes little. Option: `filter_missed_top_keys`.

</details>

## Setup

- **Model:** PyTorch fp32, 12 loop steps. Dense attention uses PyTorch's memory-efficient kernel.
- **Accuracy:** four VO sequences, every 2nd frame, windows sharing one frame. Errors are medians per sequence, then
  averaged. Rotation and direction errors are between adjacent frames; ATE is after a similarity alignment, in % of the
  path. VGGT-μ predicts no depth.
- **Latency:** median of 7 rounds, configurations in random order, images to poses.

## Accuracy against speed

![Translation direction error against end-to-end speedup for every configuration, 32 frames at 256×256](images/vggtmu_sparse_attention_tradeoff.png)

32 images at 256×256:

| Configuration | Total (ms) | Speedup | Rotation (°) | Direction (°) | ATE (%) | Peak memory (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 2901 | 1.00× | 0.362 | 3.04 | 4.07 | 918 |
| 50% | 2877 | 1.01× | 0.360 | 3.02 | 3.95 | 1093 |
| 25% | 2501 | 1.16× | 0.419 | 3.97 | 3.66 | 983 |
| 10% | 2245 | 1.29× | 0.884 | 10.09 | 3.32 | 918 |
| 5% | 2210 | 1.31× | 6.465 | 60.50 | 6.67 | 917 |
| 25%, filter | 2497 | 1.16× | 0.358 | 3.33 | 3.89 | 986 |
| 10%, filter | 2248 | 1.29× | 0.559 | 5.15 | 3.76 | 918 |
| 5%, filter | 2163 | 1.34× | 4.557 | 47.91 | 5.49 | 918 |
| 25%, filter, warm start | 2472 | 1.17× | 0.362 | 3.09 | 3.85 | 985 |
| **15%, 64 clusters, filter, warm start** | 2397 | 1.21× | 0.363 | 2.88 | 3.86 | 949 |
| 10%, 64 clusters, filter, warm start | 2296 | 1.26× | 0.387 | 3.44 | 3.64 | 926 |
| 10%, 128 clusters, filter, warm start | 2444 | 1.19× | 0.359 | 3.04 | 3.94 | 933 |
| Coverage-only 50% | 2522 | 1.15× | 0.434 | 4.05 | 3.57 | 918 |
| Coverage-only 25% | 2268 | 1.28× | 0.970 | 11.34 | 4.56 | 918 |
| Coverage-only 50%, first 6 steps | 2712 | 1.07× | 0.376 | 3.20 | 3.59 | 918 |
| Coverage-only 25%, first 3 steps | 2746 | 1.06× | 0.343 | 3.23 | 3.73 | 918 |

Another k-means start moves the direction error by about 0.5–1° at 32 images, so differences of that size mean nothing.

- **The filter is what makes small budgets usable:** at 10% and 32 clusters, 5.2° instead of 10.1°.
- **More clusters help small budgets:** with the filter at 10%, 59.8° with 8 clusters, 5.2° with 32, 3.0° with 128.
  They cost time: 1.29× with 32, 1.18× with 128.
- **One k-means iteration instead of two** is no faster overall and slightly less accurate.
- **Without weighting** the coverage keys, 25% and 10% stay about as good; 5% gets better (29° instead of 61°) but is
  still unusable.

## Number of images

![End-to-end speedup against the number of frames per window, for three configurations at 256×256](images/vggtmu_sparse_attention_speedup.png)

End-to-end latency (ms), and speedup:

| Size | Images | Dense | 15%, 64 clusters, filter, warm start | 25%, 32 clusters, filter, warm start | Coverage-only 25%, first 3 steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256×256 | 2 | 134 | 178 (0.75×) | 160 (0.83×) | 132 (1.01×) |
| 256×256 | 4 | 295 | 341 (0.86×) | 322 (0.92×) | 293 (1.01×) |
| 256×256 | 8 | 532 | 566 (0.94×) | 548 (0.97×) | 521 (1.02×) |
| 256×256 | 16 | 1263 | 1205 (1.05×) | 1215 (1.04×) | 1222 (1.03×) |
| 256×256 | 32 | 2901 | 2397 (1.21×) | 2472 (1.17×) | 2746 (1.06×) |
| 256×144 | 2 | 97 | 171 (0.57×) | 146 (0.66×) | 97 (1.00×) |
| 256×144 | 4 | 164 | 222 (0.74×) | 193 (0.85×) | 163 (1.01×) |
| 256×144 | 8 | 331 | 386 (0.86×) | 361 (0.92×) | 330 (1.00×) |
| 256×144 | 16 | 684 | 715 (0.96×) | 698 (0.98×) | 667 (1.03×) |
| 256×144 | 32 | 1403 | 1321 (1.06×) | 1340 (1.05×) | 1362 (1.03×) |

## Where the time goes

32 images at 256×256, in ms. Timing each part waits for the GPU, which slows it down a little.

| Configuration | Encoder | Frame attention | Global attention | of which clustering | top keys | gather | sparse attention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 1130 | 186 | 1138 | – | – | – | – |
| 25%, 32 clusters | 1137 | 185 | 744 | 19 | 22 | 68 | 472 |
| 15%, 64 clusters, filter, warm start | 1132 | 185 | 641 | 17 | 28 | 95 | 324 |
| Coverage-only 25% | 1135 | 185 | 495 | – | – | – | 366 |

## Localization

Queries localized within 0.25 m / 2°, on the [Map Frame Selection](Benchmark---VGGT-mu-Map-Frame-Selection) benchmark
(`nearest_spaced`, prior 1 m and 15° off). 533 queries have a map image nearby, 178 do not.

| Configuration | 5 map images | 15 map images | 5, none nearby | 15, none nearby |
| --- | ---: | ---: | ---: | ---: |
| Dense | 60.8% | 59.3% | 15.2% | 17.4% |
| 25%, 32 clusters, filter | 59.5% | 57.0% | 14.0% | 16.3% |
| 10%, 128 clusters, filter | 58.3% | 56.3% | 14.6% | 16.3% |
| 10%, 64 clusters, filter | 55.3% | 55.3% | 11.8% | 15.7% |
| 25%, 32 clusters | 57.6% | 56.1% | 10.1% | 16.3% |
| Coverage-only 50%, first 6 steps | 60.2% | 58.9% | 10.1% | 14.6% |
| Coverage-only 25%, first 3 steps | 59.3% | 57.2% | 12.4% | 14.6% |
| Coverage-only 50%, all steps | 57.8% | 58.2% | 9.0% | 11.8% |
| Coverage-only 25%, all steps | 25.0% | 50.7% | 1.1% | 5.1% |

Every sparse setting loses a little, more when no map image is nearby. The recommended GPU setting was not run here.

## RK3588

The full method, split between NPU and CPU, across cluster counts and image sizes, with localization accuracy:
[VGGT-μ Sparse Attention on the RK3588](Benchmark---VGGT-mu-Sparse-Attention-on-RK3588).

rknn-toolkit2 2.5.0, fp16, three NPU cores, clocks pinned.

**One global attention layer**, 7 images of 256×224 (1687 tokens). A budget of 25% is 539–540 keys:

| Part | Time |
| --- | ---: |
| Dense layer | 72–87 ms |
| Coverage-only layer, 10 / 25 / 50% | 31 / 40 / 56 ms |
| Clustered attention alone, 10 / 25%, 16 equal-sized clusters | 71 / 121 ms |
| Everything in one graph (k-means, TopK, gathers, attention), 10 / 25% | 571 / 996 ms, wrong outputs |
| On the CPU: one k-means iteration, top keys, gathering keys and values | 4.5, 2, 5–8 ms |

The clustered attention spends most of its time moving inputs, transposing and reshaping, not attending. Shapes must
also be fixed, and clusters forced to equal size keep less of the attention.

**The network without its encoder**, median of three rounds:

| Coverage-only attention in | Localization, 7 images, 256×224 | VO, 5 images, 144×256 |
| --- | ---: | ---: |
| No step (dense) | 1205 ms | 399 ms |
| First 3 steps, 25% | 1088 ms (1.11×) | 381 ms (1.05×) |
| **First 6 steps, 50%** | **1050 ms (1.15×)** | 387 ms (1.03×) |
| First 6 steps, 25% | 953 ms (1.26×) | 354 ms (1.13×) |
| All steps, 50% | 934 ms (1.29×) | 346 ms (1.15×) |

VO times vary by up to 20% between rounds, so the 3–5% gains there are within the noise. Use the first 6 steps at 50%
or the first 3 at 25%: the early steps tolerate it, the late ones do not. With 8 images at 256×256, 50% in the first 6
steps gives a rotation error of 0.238° (dense: 0.218°), in the last 6 steps 0.266°. 25% in the first 6 steps is too
inaccurate (0.302°). Pose accuracy was measured in PyTorch; on the NPU only the outputs were compared with
onnxruntime's, and they differ about as much as the dense model's (2%) for localization.

## Where the attention mass is

ASAP-3R rests on the observation that each query's top 25% of keys hold 73–98% of its dense attention weight. Measured
on VGGT-μ's global attention with `vggt_mu/analyze_attention_mass.py`: dense model, 3 windows per sequence, 4
sequences, mean over queries. "Top X%" is each query's own highest-weight keys, the most any selection can keep. The
sparse selection is the module's defaults (32 clusters); coverage keys and the grid include the 17 special tokens per
frame. Mass is the raw dense weight, without log(beta).

256×256, mean over the 12 loop steps and 6 heads (% of the weight):

| Frames | Top 5% | Top 10% | Top 25% | Top 50% | Selection 5% | Selection 10% | Selection 25% | Coverage 25% | Coverage 50% | 2x2 grid | Special tokens | First frame | Own frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 61.6 | 71.7 | 85.3 | 94.6 | 42.1 | 57.8 | 79.0 | 32.6 | 57.0 | 31.0 | 8.2 | 34.7 | 31.4 |
| 8 | 63.8 | 73.4 | 86.1 | 95.0 | 43.0 | 59.0 | 79.8 | 32.3 | 56.8 | 30.7 | 7.8 | 21.9 | 20.2 |
| 16 | 65.1 | 74.5 | 87.0 | 95.5 | 44.4 | 59.6 | 80.1 | 31.9 | 56.5 | 30.3 | 7.2 | 15.2 | 13.7 |
| 32 | 66.1 | 75.4 | 87.7 | 95.8 | 44.8 | 59.7 | 80.3 | 31.6 | 56.4 | 30.0 | 6.9 | 11.9 | 9.5 |

At 256×144 the top 25% hold 84.4–87.0% and the selection at 25% 79.5–80.6%.

**Up to 256 frames.** The two longest sequences, 3 windows each, to 128 frames; 192 and 256 frames fit one window of
the longest only (256 frames, 69,888 tokens, is the most the 4 GB GPU holds in this analysis). The top keys hold
slightly more up to about 48 frames, then level off; the selection with 32 clusters stays at 80% throughout.

![Share of each query's attention weight held by its top keys, the sparse selection and a 2x2 grid, from 4 to 256 frames at 256×256](images/vggtmu_attention_mass_frames.png)

| Frames | Tokens | Top 5% | Top 10% | Top 25% | Top 50% | Selection 5% | Selection 10% | Selection 25% | 2x2 grid | Special tokens | First frame | Own frame |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1,092 | 61.9 | 72.0 | 85.5 | 94.7 | 41.8 | 57.6 | 79.0 | 30.6 | 7.7 | 34.0 | 32.4 |
| 8 | 2,184 | 64.3 | 73.8 | 86.5 | 95.2 | 43.0 | 59.1 | 80.0 | 30.5 | 7.5 | 21.8 | 20.7 |
| 16 | 4,368 | 65.6 | 74.8 | 87.1 | 95.5 | 44.6 | 59.9 | 80.4 | 30.1 | 7.1 | 14.9 | 13.8 |
| 32 | 8,736 | 66.5 | 75.8 | 88.1 | 96.0 | 44.8 | 59.7 | 80.5 | 29.8 | 6.6 | 11.5 | 9.7 |
| 48 | 13,104 | 67.0 | 76.5 | 88.8 | 96.4 | 44.8 | 59.6 | 80.6 | 29.5 | 6.3 | 10.6 | 7.9 |
| 64 | 17,472 | 67.1 | 76.6 | 88.9 | 96.4 | 44.6 | 59.1 | 80.2 | 29.3 | 6.1 | 10.0 | 6.8 |
| 96 | 26,208 | 67.5 | 76.7 | 88.7 | 96.3 | 44.9 | 59.4 | 80.2 | 29.7 | 6.3 | 9.3 | 5.7 |
| 128 | 34,944 | 67.6 | 76.9 | 89.0 | 96.4 | 44.7 | 59.2 | 80.2 | 29.4 | 6.3 | 8.6 | 4.9 |
| 192 | 52,416 | 67.6 | 76.8 | 88.8 | 96.3 | 45.5 | 59.8 | 80.4 | 29.7 | 6.2 | 7.9 | 3.5 |
| 256 | 69,888 | 67.8 | 77.0 | 89.1 | 96.4 | 45.5 | 59.6 | 80.1 | 29.4 | 6.1 | 7.4 | 3.1 |

At 256 frames the first frame's 273 tokens, 0.4% of the keys, still hold 7.4% of the weight (mostly head 2), and the
heads keep their roles: top 25% hold 98–100% in heads 0, 1 and 3, 95% in head 2, and 64% and 80% in heads 4 and 5.

Per head, 256×256, 32 frames, mean over loop steps:

| Head | Top 5% | Top 25% | Top 50% | Selection 5% | Selection 25% | First frame | Own frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 82.3 | 98.1 | 99.8 | 50.3 | 89.7 | 3.4 | 9.7 |
| 1 | 98.9 | 100.0 | 100.0 | 54.9 | 95.4 | 4.6 | 25.4 |
| 2 | 73.0 | 93.3 | 98.4 | 63.2 | 87.8 | 50.0 | 3.8 |
| 3 | 83.0 | 98.0 | 99.8 | 52.2 | 90.3 | 4.6 | 11.2 |
| 4 | 26.7 | 62.4 | 84.1 | 21.7 | 53.9 | 5.3 | 3.5 |
| 5 | 32.9 | 74.6 | 92.9 | 26.4 | 64.7 | 3.7 | 3.5 |

Per loop step, 256×256, 32 frames, mean over heads:

| Loop step | 0 | 1 | 2 | 5 | 8 | 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top 5% | 58.6 | 57.2 | 59.9 | 67.1 | 71.1 | 70.3 |
| Top 25% | 87.9 | 86.1 | 87.0 | 88.4 | 88.3 | 86.8 |
| Selection 25% | 78.0 | 76.2 | 77.0 | 80.7 | 82.8 | 81.6 |

- **The observation holds, in the middle of the paper's range:** the top 25% hold 85–89%, a little more with more
  frames up to about 48, then flat to 256 frames. Fixed key sets keep about what their share of the keys would: 30–33% at 25%.
- **The selection keeps 80% against at most 88% at 25%, but 45% against 66% at 5%**, which fits 5% breaking the poses.
- **Heads differ.** Heads 0, 1 and 3 are concentrated (head 1's top 5% hold 99%), head 2 is an anchor head with half
  its weight on the first frame, and heads 4 and 5 are diffuse: their top 50% miss 7–16%, and the selection at 25% keeps
  54–65%. Per-head budgets, or dense heads 4 and 5, are untested ideas that follow from this.
- **Later loop steps are more concentrated:** the top 5% hold 57–60% in steps 0–2 and about 71% from step 8.

## Reproduce

Commands and options: [docs/sparse_global_attention.md](https://github.com/MapMindAI/EasyDeepVO/blob/master/docs/sparse_global_attention.md).
