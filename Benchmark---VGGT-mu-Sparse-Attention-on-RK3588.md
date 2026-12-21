# VGGT-μ Sparse Global Attention on the RK3588

Does the sparse global attention ([how it works](Benchmark---VGGT-mu-Sparse-Global-Attention)) make localization
faster on the RK3588 NPU, and at what accuracy? Tested across cluster counts (8–128) and image sizes (224×256 to
448×512), with the settings chosen on the GPU: 10% key budget, the filter, sparse in all 12 loop steps, no warm start.

**Answer: not for localization.** With the attention on the CPU (the faster way), global attention gets faster from
288×320, up to 2.2× per layer at 448×512, but never at 224×256, and the settings that gain most lose most of the
accuracy. Larger images also lower dense accuracy, so dense at 224×256 (about 1 s, 60.8%) beats every sparse
configuration on both time and accuracy.

## Setup

- Board: RK3588, rknn-toolkit2 2.5.0, fp16, NPU cores 0_1_2, governors pinned to performance.
- Localization model: 6 images (5 map images and the query), known map poses and focal lengths (the conditioned rest,
  encoder excluded).
- Each loop step's global attention runs split: the NPU projects q, k and v; numpy normalizes q and k, runs k-means,
  picks the top keys and applies the filter. Then either:
  - **attention on the NPU:** numpy gathers, the NPU attends and projects the output. RKNN shapes are fixed, so each
    cluster's queries are cut into groups of ceil(N / G), 2 G groups in all, each carrying its cluster's keys;
  - **attention on the CPU:** numpy attends cluster by cluster, whatever the cluster's size, and projects the output,
    on the four Cortex-A76 cores (`taskset -c 4-7`, `OPENBLAS_NUM_THREADS=4`).
- Time: one global attention layer on the board, real frames as input; median of 3 runs of 10 (dense, attention on
  the NPU), of 10 runs (attention on the CPU). The full-model time with
  sparse attention is estimated: the dense model's measured time minus 12 × the per-layer saving.
- Accuracy: `benchmark_map_selection.py` with the same sparse settings in PyTorch on the GPU (the NPU layer matches it
  up to fp16, see [below](#npu-against-pytorch)), `nearest_spaced` with 5 map images, 7 sequence pairs, covered
  queries. 448×512 uses every 10th query (269 covered) instead of every 5th (533), so compare within that size only.

## Global attention time

One layer (ms), attention on the CPU, against the dense layer on the NPU; bold where faster:

| Image (W×H) | Tokens | Dense | 8 clusters | 16 | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 224×256 | 1,446 | 56 | 73 (0.78×) | 79 (0.72×) | 105 (0.54×) | 134 (0.42×) | 161 (0.35×) |
| 288×320 | 2,262 | 142 | **126 (1.13×)** | **136 (1.04×)** | 156 (0.91×) | 198 (0.71×) | 293 (0.48×) |
| 352×384 | 3,270 | 282 | **219 (1.29×)** | **222 (1.27×)** | **249 (1.14×)** | 305 (0.92×) | 442 (0.64×) |
| 448×512 | 5,478 | 936 | **440 (2.13×)** | **425 (2.20×)** | **474 (1.97×)** | **594 (1.58×)** | **781 (1.20×)** |

Global attention saved over the 12 loop steps at 448×512: 6.0, 6.1, 5.5, 4.1 and 1.9 s for 8 to 128 clusters, out of
11.2 s dense (the model: 12.9 s, estimated 6.7–11.0 s). At 352×384: 0.4–0.8 s for 8 to 32 clusters, out of 3.4 s.

At 224×256 the steps around the attention already cost 33 ms of the dense layer's 56: the q, k, v projection on the
NPU (21), the q and k norms (7) and the output projection (about 6); the attention itself takes 36–92 ms on the CPU.

Attention on the NPU is slower still, the attention model's input growing with 2 G × K:

![One global attention layer on the NPU against image size, dense and 8 to 128 clusters](images/vggtmu_rk3588_sparse_layer_time.png)

One layer (ms), attention on the NPU; the speedup is dense over sparse:

| Image (W×H) | Tokens | Dense | 8 clusters | 16 | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 224×256 | 1,446 | 56 | 112 (0.50×) | 148 (0.38×) | 191 (0.30×) | 302 (0.19×) | 1,222 (0.05×) |
| 288×320 | 2,262 | 142 | 157 (0.90×) | 219 (0.65×) | 290 (0.49×) | 422 (0.34×) | 1,604 (0.09×) |
| 352×384 | 3,270 | 282 | **234 (1.21×)** | 336 (0.84×) | 550 (0.51×) | 618 (0.46×) | 2,194 (0.13×) |
| 448×512 | 5,478 | 936 | **527 (1.78×)** | **592 (1.58×)** | **711 (1.32×)** | 1,048 (0.89×) | 3,425 (0.27×) |

The dense localization model (encoder excluded) takes 977, 1,977, 4,085 and 12,870 ms at the four sizes; global
attention is 69, 78, 83 and 87% of it.

Where the sparse layer's time goes, 448×512 (ms): q, k, v projection on the NPU 75; numpy (norms, k-means, top keys,
filter, gather, reorder) 81 at 8 clusters to 396 at 128; attention on the NPU 369 at 8 clusters to 2,952 at 128. Each
group carries its own copy of its cluster's keys, so the NPU's input grows with 2 G × K, and moving it dominates.

## Localization accuracy

Accuracy is the same whichever processor attends; the chart shows both times.

![Localization time on the RK3588 against accuracy, for each image size and cluster count](images/vggtmu_rk3588_sparse_localization.png)

Covered queries within 0.25 m / 2° (median translation, rotation):

| Image | Dense | 8 clusters | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- | --- | --- |
| 224×256 | **60.8%** (0.06 m, 0.49°) | 4.5% (0.91 m, 10.9°) | 29.3% (0.44 m, 1.77°) | 54.4% (0.12 m, 0.63°) | 55.3% (0.07 m, 0.57°) | 58.3% (0.07 m, 0.52°) |
| 288×320 | 59.7% (0.10 m, 0.84°) | | | | | |
| 352×384 | 54.8% (0.14 m, 1.15°) | 6.0% (0.74 m, 3.69°) | 33.8% (0.38 m, 1.79°) | | | |
| 448×512 | 44.6% (0.26 m, 1.53°) | | 26.8% (0.34 m, 2.06°) | 38.7% (0.31 m, 1.80°) | | |

Blank cells were not run: they are slower than dense on the NPU, or 8 clusters at 448×512, which already fails at the
smaller sizes.

- **Few clusters break localization at every size.** 8 clusters keep 5–6%; 16 clusters lose 20–30 points. Only 32
  clusters and more stay within 6 points of dense.
- **Larger images do not help.** Dense drops from 60.8% at 224×256 to 44.6% at 448×512; uncovered queries fall from
  15.2% to 0%.
- **The one sparse setting both faster and close to dense**, 448×512 with 32 clusters (1.76× the model with the
  attention on the CPU, −5.9 points), is still 7.5× slower and 22 points less accurate than dense at 224×256.

## NPU against PyTorch

Norm of the difference over the norm of PyTorch's output, one layer on real frames:

| Image | NPU sparse vs PyTorch sparse | NPU dense vs PyTorch dense | Dense vs sparse (PyTorch), 8 → 128 clusters |
| --- | ---: | ---: | ---: |
| 224×256 | 5.5–7.2% | 5.4% | 42 → 16% |
| 288×320 | 4.9–5.1% | 4.7% | 40 → 13% |
| 352×384 | 4.4–5.7% | 4.3% | 33 → 11% |
| 448×512 | 3.5–4.6% | 3.3% | 25 → 8% |

The NPU's sparse layer is as close to PyTorch as its dense layer, so the PyTorch accuracy holds on the board.

## Dead ends

| Tried | Result |
| --- | --- |
| Gathering keys and values on the NPU (Gather on int32 row ids) | Correct, but slower: the attention with the gather alone takes 1,058 ms at 448×512 and 64 clusters, the whole layer with a numpy gather 1,048 |
| One key set per loop step shared by all queries (the T candidates scoring highest for any cluster, plus coverage keys), one plain attention on the NPU, 224×256 | The layer only ties dense: 56.5 ms at 318 keys, 60.3 at 462, 71 at 750, against 56.4. Localization falls to 4.1% (462 keys) and 45.0% (750), against 60.8%: one key set cannot serve queries that need different keys |
| q and k LayerNorm at the end of the projection graph, or slices of one joint q, k, v projection | The NPU hangs until its 6 s timeout and resets; the norms run in numpy instead |
| k-means, TopK and gathers in one fixed-shape graph (earlier) | 571 ms per layer, wrong outputs |

## Conclusion

For localization on the RK3588, keep dense attention at 224×256. Sparse global attention saves time only where
attention is large (from 288×320, with the attention on the CPU), and too few clusters miss the keys that matter. If
larger images are needed later, 448×512 with 32 clusters and the attention on the CPU saves 43% of the model's time for
about 6 points of accuracy.

## Reproduce

```bash
# host: export the NPU parts with a PyTorch reference from real frames, then convert
python vggt_rk3588/export_sparse_attention.py --frames 6 --width 448 --height 512 --key-budget 0.1 --num-clusters 16 \
    --parts dense qkv attend --sequence data/vggt_mu_front_640x544/<sequence> --output-dir output/vggt_rk3588/sparse_attention
python vggt_rk3588/convert_rknn.py output/vggt_rk3588/sparse_attention/<model>.onnx  # each model
# board
OPENBLAS_NUM_THREADS=4 taskset -c 4-7 python vggt_rk3588/benchmark_sparse_attention_npu.py <dir>/dense_*_fp16.rknn <dir>/attend_*_fp16.rknn
# accuracy, host GPU (global_attention.yaml: mode sparse, key_budget 0.1, num_clusters G, filter_missed_top_keys true)
python vggt_mu/benchmark_map_selection.py --strategies nearest_spaced --counts 5 --width 448 --height 512 --query-step 10 \
    --global-attention global_attention.yaml --output-dir output/vggt_mu_global_attention/localization_sizes/448x512/b10fG16
```
