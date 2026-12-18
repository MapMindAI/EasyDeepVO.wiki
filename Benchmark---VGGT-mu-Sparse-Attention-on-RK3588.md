# VGGT-μ Sparse Global Attention on the RK3588

Does the sparse global attention ([how it works](Benchmark---VGGT-mu-Sparse-Global-Attention)) make localization
faster on the RK3588 NPU, and at what accuracy? Tested across cluster counts (8–128) and image sizes (224×256 to
448×512), with the settings chosen on the GPU: 10% key budget, the filter, sparse in all 12 loop steps, no warm start.

**Answer: not for localization.** Global attention gets faster only from 352×384 with few clusters (up to 1.78× per
layer at 448×512), and exactly those settings lose most of the accuracy. Larger images also lower dense accuracy, so
dense at 224×256 (about 1 s, 60.8%) beats every sparse configuration on both time and accuracy.

## Setup

- Board: RK3588, rknn-toolkit2 2.5.0, fp16, NPU cores 0_1_2, governors pinned to performance.
- Localization model: 6 images (5 map images and the query), known map poses and focal lengths (the conditioned rest,
  encoder excluded).
- Each loop step's global attention runs split: the NPU projects q, k and v; numpy normalizes q and k, runs k-means,
  picks the top keys, applies the filter and gathers; the NPU attends and projects the output. RKNN shapes are fixed, so
  each cluster's queries are cut into groups of ceil(N / G), 2 G groups in all, each carrying its cluster's keys.
- Time: one global attention layer on the board, median of 3 runs of 10, real frames as input. The full-model time with
  sparse attention is estimated: the dense model's measured time minus 12 × the per-layer saving.
- Accuracy: `benchmark_map_selection.py` with the same sparse settings in PyTorch on the GPU (the NPU layer matches it
  up to fp16, see [below](#npu-against-pytorch)), `nearest_spaced` with 5 map images, 7 sequence pairs, covered
  queries. 448×512 uses every 10th query (269 covered) instead of every 5th (533), so compare within that size only.

## Global attention time

![One global attention layer on the NPU against image size, dense and 8 to 128 clusters](images/vggtmu_rk3588_sparse_layer_time.png)

One layer (ms); the speedup is dense over sparse:

| Image (W×H) | Tokens | Dense | 8 clusters | 16 | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 224×256 | 1,446 | 56 | 112 (0.50×) | 148 (0.38×) | 191 (0.30×) | 302 (0.19×) | 1,222 (0.05×) |
| 288×320 | 2,262 | 142 | 157 (0.90×) | 219 (0.65×) | 290 (0.49×) | 422 (0.34×) | 1,604 (0.09×) |
| 352×384 | 3,270 | 282 | **234 (1.21×)** | 336 (0.84×) | 550 (0.51×) | 618 (0.46×) | 2,194 (0.13×) |
| 448×512 | 5,478 | 936 | **527 (1.78×)** | **592 (1.58×)** | **711 (1.32×)** | 1,048 (0.89×) | 3,425 (0.27×) |

Global attention time saved over the 12 loop steps, and the localization model (encoder excluded):

| Image | Dense model | Global attention share | Best sparse | Global attention saved | Model, estimated |
| --- | ---: | ---: | --- | ---: | ---: |
| 224×256 | 977 ms | 69% | none faster | – | – |
| 288×320 | 1,977 ms | 78% | none faster | – | – |
| 352×384 | 4,085 ms | 83% | 8 clusters | 0.58 s (17%) | 3,506 ms |
| 448×512 | 12,870 ms | 87% | 8 / 16 / 32 clusters | 4.9 / 4.1 / 2.7 s (44 / 37 / 24%) | 7,956 / 8,739 / 10,165 ms |

Where the sparse layer's time goes, 448×512 (ms): q, k, v projection on the NPU 75; numpy (norms, k-means, top keys,
filter, gather, reorder) 81 at 8 clusters to 396 at 128; attention on the NPU 369 at 8 clusters to 2,952 at 128. Each
group carries its own copy of its cluster's keys, so the NPU's input grows with 2 G × K, and moving it dominates.

## Localization accuracy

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
- **The one sparse setting both faster and close to dense**, 448×512 with 32 clusters (1.27× the model, −5.9 points),
  is still 10× slower and 22 points less accurate than dense at 224×256.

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
| q and k LayerNorm at the end of the projection graph, or slices of one joint q, k, v projection | The NPU hangs until its 6 s timeout and resets; the norms run in numpy instead |
| k-means, TopK and gathers in one fixed-shape graph (earlier) | 571 ms per layer, wrong outputs |

## Conclusion

For localization on the RK3588, keep dense attention at 224×256. Sparse global attention only saves time where
attention is large (from about 350×380) and the clusters few, and too few clusters miss the keys that matter. If larger
images are needed later, 448×512 with 32 clusters saves 24% of the model's time for about 6 points of accuracy.

## Reproduce

```bash
# host: export the NPU parts with a PyTorch reference from real frames, then convert
python vggt_rk3588/export_sparse_attention.py --frames 6 --width 448 --height 512 --key-budget 0.1 --num-clusters 16 \
    --parts dense qkv attend --sequence data/vggt_mu_front_640x544/<sequence> --output-dir output/vggt_rk3588/sparse_attention
python vggt_rk3588/convert_rknn.py output/vggt_rk3588/sparse_attention/<model>.onnx  # each model
# board
python vggt_rk3588/benchmark_sparse_attention_npu.py <dir>/dense_*_fp16.rknn <dir>/attend_*_fp16.rknn
# accuracy, host GPU (global_attention.yaml: mode sparse, key_budget 0.1, num_clusters G, filter_missed_top_keys true)
python vggt_mu/benchmark_map_selection.py --strategies nearest_spaced --counts 5 --width 448 --height 512 --query-step 10 \
    --global-attention global_attention.yaml --output-dir output/vggt_mu_global_attention/localization_sizes/448x512/b10fG16
```
