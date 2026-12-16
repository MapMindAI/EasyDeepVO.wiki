# Paper Survey - Feed-Forward Reconstruction (2026)

Feed-forward reconstruction models predict camera poses and scene geometry directly from images, without the feature
matching and bundle adjustment of classical SfM. This page summarizes the 2026 work: [how the methods differ](#categories),
[what each paper adds](#papers), and [how accurate and fast they are](#accuracy-and-speed). Last updated 2026-12-16.

## Summary

- **The main trend is looping: run the same weights several times instead of once.** Déjà View, Solv3R, VGGT-μ, π⁴ and
  LoopMap all do it. Compute becomes a choice at inference time, and the models can be small (117–120M parameters for
  the first three).
- **LoopMap is the most accurate on TDX, even with one iteration**: AUC@1° 31.3 at K=1, vs 22.8 for VGGT-Ω, the next
  best model listed here. K=4 gets almost all of the gain from looping (42.6, vs 42.9 at K=32).
- **At strict thresholds, classical SfM is still ahead of every other model.** GLOMAP at full resolution reaches
  AUC@1° 38.3; of the models here, only LoopMap with more than one iteration beats it.
- **For video, the fix for drift is revising the past.** LingBot-Map 2.0 does it inside the model; Map2SLAM and
  AMB3R-SLAM do it with a SLAM backend.
- **Best SLAM accuracy is slow.** LoopMap K=4 has the best mean rank here (1.78) at an estimated 500–750 ms/frame.
  AMB3R-SLAM (DA3) is next (3.89) at an estimated 30–65 ms/frame.
- **VGGT-μ is the fastest by a wide margin** (estimated 1.2–3.5 ms/frame on TDX), with pose accuracy on TDX close to
  VGGT's. It predicts no depth, and has the worst mean rank on SLAM (10.78).

## Categories

Most of these models share three parts:

1. **Encoder**: extracts visual features from each image.
2. **Aggregator**: exchanges information across views to build one consistent scene representation.
3. **Heads**: decode it into cameras, depth, point maps or Gaussians.

They differ mainly in how the aggregator runs, and in what happens after it.

![Four computation patterns: fixed-depth feedforward, iterative latent-space refinement, streaming with persistent memory, and post-refinement](images/feedforward_recon_patterns.png)

| Category | Methods (**bold**: 2026) | Core mechanism |
| --- | --- | --- |
| **Feedforward**: per-view geometry | DUSt3R, VGGT, DA3, MapAnything, π³, π³X, **VGGT-Ω**, **Flow3r**, **ARROW** | Fixed-depth multi-view aggregation |
| **Feedforward**: scene-level 3DGS | **ZipSplat**, **TokenGS** | Predict one set of Gaussians for the scene |
| **Iterative**: latent-space refinement | **Déjà View**, **Solv3R**, **VGGT-μ**, **π⁴**, **LoopMap** | Apply a weight-shared aggregator repeatedly |
| **Iterative**: output-space refinement | ReSplat | Recurrent Gaussian updates |
| **Streaming**: KV cache | StreamVGGT, MUSt3R | Reuse feature tokens of past frames |
| **Streaming**: compressed context | **LingBot-Map** | Keep compact context tokens of past frames |
| **Streaming**: recurrent memory | CUT3R, TTT3R, **HorizonStream** | Continuously update a persistent latent memory |
| **Streaming**: revisable memory | **LingBot-Map 2.0** | Reconsolidate past spatial memory |
| **Streaming**: with a SLAM backend | **Map2SLAM** | Streaming model with loop closure and a pose graph that can revise it |
| **Intermediate refinement** | **AMB3R** | Refine latent features in 3D voxel space |
| **Post-refinement** | **EPO**, **GLUEMAP** | Explicit geometric optimization |
| **Refinement**: SLAM backend | **AMB3R-SLAM** | Learned front end with a hierarchical backend that can revise it |

Iterative and streaming models both reuse weights, but for different reasons:

- **Iterative** adds compute: Zᵏ⁺¹ = G(Zᵏ, X). The images X stay the same, and each pass improves the estimate.
- **Streaming** adds observations: Mₜ = G(Mₜ₋₁, Xₜ). New frames keep arriving, and the past lives in the memory M.

## Papers

Dates are the first arXiv version unless noted.

### Feedforward

| Paper | Date | What it adds |
| --- | --- | --- |
| [Flow3r](https://flow3r-project.github.io/) | 2026-02 | A factored flow head, so that unlabeled video can supervise geometry through 2D flow |
| [TokenGS](https://arxiv.org/abs/2604.15239) | 2026-04 | Learnable Gaussian tokens, which decouple the number of Gaussians from the number of pixels |
| [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) ([paper](https://arxiv.org/abs/2605.15195)) | 2026-05 | Register attention in place of part of the global attention, a lighter dense head, and much larger-scale training |
| [ZipSplat](https://arxiv.org/abs/2606.05102) | 2026-06 | One compact Gaussian set for all input views, instead of per-pixel Gaussians |
| [ARROW](https://ifradlin.github.io/arrow) | 2026-10 | 4D: a shared scene context answers arbitrary geometry and tracking queries, independent of view order |

### Iterative

| Paper | Date | What it adds |
| --- | --- | --- |
| [Déjà View](https://research.nvidia.com/labs/dvl/projects/dvlt/) ([paper](https://arxiv.org/abs/2605.30215)) | 2026-05 | One shared block replaces the deep stack; each step is conditioned on its position in the loop |
| [Solv3R](https://ubc-vision.github.io/solv3r/) ([paper](https://arxiv.org/abs/2611.02857)) | 2026-11 | The same update at every step, with no step conditioning, so it can keep solving from any state and take in new views |
| [π⁴](https://arxiv.org/abs/2611.23144) | 2026-11 | 4D: looped geometry and motion decoders, a sparse 3D U-Net refiner, and 3D point tracking |
| [VGGT-μ](https://arxiv.org/abs/2611.36151) ([code](https://github.com/davnords/vggt-mu)) | 2026-11 | Relative pose only, in a small model, with uncertainty-aware pose averaging |
| [LoopMap](https://facebookresearch.github.io/loopmap/) ([paper](https://arxiv.org/abs/2612.10865)) | 2026-12 | Loops a whole pretrained model (VGGT-Ω), feeding the image tokens back in at every pass |

How the loops differ:

| | Déjà View | Solv3R | VGGT-μ | LoopMap |
| --- | --- | --- | --- | --- |
| What is looped | One frame + global attention block pair | One frame + global attention block pair | One frame + global attention block pair | The full VGGT-Ω aggregator |
| Parameters | 117M | 117M | 120M | 1.15B |
| Iterations | 16 (trained on 8–16) | Adaptive, at most 64 | 12 | Adaptive, or fixed K |
| Update depends on the step | Yes | No | Yes | No |
| Output | Depth, rays, cameras | Depth, rays, cameras | Relative poses, focal lengths, scale, uncertainty | Cameras, depth |

### Streaming

| Paper | Date | What it adds |
| --- | --- | --- |
| [LingBot-Map](https://github.com/Robbyant/lingbot-map) ([paper](https://arxiv.org/abs/2604.14141)) | 2026-04 | A geometric context transformer that keeps compact tokens of past frames |
| [HorizonStream](https://3dagentworld.github.io/horizonstream/) ([paper](https://arxiv.org/abs/2605.23889)) | 2026-05 | A persistent linear-attention state next to the usual local window |
| [LingBot-Map 2.0](https://github.com/Robbyant/lingbot-map-v2) | 2026-11 (code) | Reconsolidation, a loop-closing step that corrects past drift. The released weights are the streaming base model **without** it |
| [Map2SLAM](https://robbyant-research.github.io/Map2SLAM) ([paper](https://arxiv.org/abs/2611.11169)) | 2026-11 | Frozen LingBot-Map plus loop retrieval, a pose graph and dense refinement |

### Refinement

| Paper | Date | What it adds |
| --- | --- | --- |
| [AMB3R](https://github.com/HengyiWang/amb3r) ([paper](https://arxiv.org/abs/2511.20343)) | 2025-11, CVPR 2026 | A sparse 3D voxel transformer behind a pretrained VGGT |
| [GLUEMAP](https://github.com/colmap/gluemap) ([paper](https://arxiv.org/abs/2605.26103)) | CVPR 2026 | Feed-forward models solve local problems; global SfM assembles them |
| [EPO](https://arxiv.org/abs/2607.00579), [EPO Revisited](https://mattiadurso.com/epo_revisited/) | 2026-07, 2026-12 | Refine a model's cameras by aligning image edges across views, with no feature matches |
| [AMB3R-SLAM](https://arxiv.org/abs/2609.19518) | 2026-09 | A light tracking front end and a hierarchical backend, without bundle adjustment |

## Accuracy and speed

Accuracy is from the two [LoopMap](https://facebookresearch.github.io/loopmap/) benchmarks, with each model's input
resolution and an **estimated** inference time on one NVIDIA H100 added. VGGT, DA3, MapAnything, MUSt3R, π³ and π³X are
included as earlier baselines.

> **Accuracy is published; speed is estimated.** The accuracy columns are copied from the LoopMap project page
> (checked 2026-12-16). The H100 times are coarse estimates, not measurements: use them to compare orders of
> magnitude, not close calls. See [how they were estimated](#inference-time-estimates).

![TDX: pose AUC@5° vs estimated inference time per frame (100 frames), by category](images/feedforward_recon_tdx_cost_accuracy.svg)

![SLAM: mean rank over 9 datasets vs estimated inference time per frame (1,000 frames), by category](images/feedforward_recon_slam_cost_accuracy.svg)

On TDX, three models give the best accuracy for their estimated time: VGGT-μ (fastest), VGGT-Ω, and LoopMap. On SLAM
they are VGGT-μ, the two systems with a SLAM backend (Map2SLAM and AMB3R-SLAM), and LoopMap K=4. The time ranges overlap, so small
horizontal gaps mean little. LoopMap K=32 and Solv3R have no mean rank, so the SLAM chart
shows only their time, in a separate strip.

### TDX benchmark

Sets of 2–128 views from 23 datasets. Pose AUC and inliers are in %, higher is better; ATE, ray error and time are
lower is better. Time is ms/frame, averaged over a batch of 24 or 100 images. **Bold** is the best accuracy in each
column.

| Model | Category | AUC@1° ↑ | AUC@5° ↑ | AUC@30° ↑ | ATE ×100 ↓ | Ray (°) ↓ | Depth inlier ↑ | Point inlier ↑ | Input resolution | H100 est., 24 frames ↓ | H100 est., 100 frames ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| HorizonStream | Streaming | 7.1 | 25.6 | 58.5 | 18.05 | 2.64 | 30.8 | 17.5 | 518 | 40–80 | 40–80 |
| MapAnything | Feedforward | 9.3 | 33.9 | 72.0 | 8.49 | 2.44 | 31.2 | 19.5 | 518 | 12–25 | 22–40 |
| LingBot-Map 2 | Streaming | 12.9 | 42.9 | 78.1 | 6.69 | 1.82 | 35.7 | 26.0 | 512 | 25–50 | 30–60 |
| MUSt3R | Streaming | 10.1 | 38.2 | 74.8 | 7.96 | 2.27 | 33.6 | 27.3 | 512 | 110–170 | 110–200 |
| VGGT | Feedforward | 14.6 | 40.4 | 72.5 | 11.28 | 2.71 | 34.7 | 27.8 | 518 | 18–30 | 35–55 |
| VGGT-Ω¹ | Feedforward | 22.8 | 57.3 | 84.0 | 5.49 | 1.70 | 43.9 | 37.5 | 416 equiv. | 10–18 | 15–25 |
| VGGT-μ | Iterative | 13.1 | 43.4 | 74.2 | 10.76 | 2.42 | – | – | 256×256 | 1.5–3.5 | 1.2–2.2 |
| Flow3r | Feedforward | 14.1 | 46.7 | 79.7 | 6.64 | 1.89 | 40.8 | 33.5 | ~255K px | 25–45 | 45–80 |
| π³ | Feedforward | 16.3 | 48.8 | 80.0 | 6.66 | 1.93 | 43.8 | 37.3 | 255K px | 25–40 | 45–70 |
| π³X | Feedforward | 17.8 | 51.2 | 80.8 | 6.79 | 1.93 | 45.1 | 38.5 | 255K px | 25–45 | 45–80 |
| π⁴ | Iterative | 20.2 | 58.9 | 87.4 | 3.60 | 1.31 | 47.6 | 42.1 | 512 | 35–90 | 55–150 |
| Déjà View | Iterative | 19.1 | 53.6 | 81.8 | 6.81 | 2.17 | 45.5 | 38.2 | 504 | 10–20 | 18–35 |
| DA3 | Feedforward | 20.1 | 53.9 | 81.4 | 6.69 | 3.22 | 40.5 | 34.1 | 504 | 15–30 | 25–50 |
| ARROW | Feedforward | 20.6 | 57.6 | 83.5 | 6.55 | 2.78 | – | – | 504×378 | 20–55 | 35–100 |
| Solv3R | Iterative | 20.3 | 56.2 | 83.2 | 6.21 | 1.79 | 46.1 | 39.1 | 504 | 12–25 | 20–45 |
| LoopMap (K=1) | Iterative | 31.3 | 69.0 | 91.0 | 2.76 | 0.64 | 61.5 | 58.0 | 512 | 12–20 | 20–36 |
| LoopMap (K=4) | Iterative | 42.6 | 77.8 | 94.2 | 1.85 | **0.51** | 66.3 | 64.3 | 512 | 40–55 | 70–100 |
| LoopMap (K=32) | Iterative | **42.9** | **78.0** | **94.4** | **1.78** | 0.54 | **66.7** | **64.4** | 512 | 280–420 | 490–760 |

K is the number of times LoopMap runs its backbone (VGGT-Ω) over the same images.

¹ The source's "VGGT-Ω" row. It lists "VGGT-Ω (orig. release)" separately, with AUC@1° 16.1.

### SLAM benchmark

Monocular SLAM. KITTI, Oxford Spires, VBR, TUM RGB-D and Bonn are ATE; LaMAR and CroCoDL are W-AUC@10m; ETH3D and
EuRoC are AUC@5cm. Time is ms/frame, averaged over a 1,000-image reference sequence. **Bold** is the best accuracy in
each column.

| Model | Category | KITTI (m) ↓ | Oxford Spires (m) ↓ | VBR (m) ↓ | TUM RGB-D (cm) ↓ | Bonn (cm) ↓ | LaMAR ↑ | CroCoDL ↑ | ETH3D ↑ | EuRoC ↑ | Mean rank² ↓ | Input resolution | H100 est. ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| VGGT-μ | Iterative | 127.59 | 11.22 | 28.82 | 12.70 | 5.71 | 43.3 | 36.2 | 13.6 | 2.8 | 10.78 | 256×256 | 3–6 |
| Map2SLAM | Streaming | 7.47 | 2.54 | 4.55 | 3.82 | 3.87 | 64.9 | 67.5 | 22.0 | 6.9 | 6.22 | 518×154 | 25–55 |
| LingBot-Map 2 | Streaming | 18.77 | 3.58 | 16.54 | 3.69 | 3.75 | 55.3 | 65.3 | 21.4 | 5.9 | 7.67 | 512 | 30–70 |
| AMB3R-SLAM (VGGT-Ω) | Refinement | 19.24 | 1.97 | 9.22 | 4.16 | 2.08 | **88.9** | 88.3 | 31.7 | 14.7 | 5.67 | ~512 | 25–60 |
| AMB3R-SLAM (DA3) | Refinement | 13.44 | 2.43 | 7.26 | 2.29 | 1.28 | 88.2 | 90.8 | 43.9 | 20.4 | 3.89 | ~504 | 30–65 |
| HorizonStream | Streaming | 17.78 | 15.33 | 25.33 | 3.76 | 6.20 | 65.9 | 64.4 | 5.7 | 0.3 | 9.33 | 518 | 35–70 |
| π⁴ | Iterative | 153.42 | 3.27 | 27.10 | 4.03 | 4.20 | 63.8 | 86.3 | 51.0 | 24.6 | 7.00 | 512 | 120–350 |
| Solv3R | Iterative | 113.70 | – | – | 2.49 | 1.46 | – | 65.4 | – | – | – | 504 | 100–250 |
| LoopMap (K=1) | Iterative | 42.31 | 3.04 | 12.20 | 1.90 | 1.61 | 50.6 | 81.7 | 52.8 | 33.9 | (5.11) | 512 | 140–270 |
| LoopMap (K=4) | Iterative | **4.67** | **0.33** | **2.74** | **1.43** | **1.27** | 88.4 | **95.9** | **59.7** | **41.1** | **(1.78)** | 512 | 500–750 |
| LoopMap (K=32) | Iterative | – | – | – | – | – | – | – | – | – | – | 512 | 3,500–5,700 |

LoopMap K=32 has no published SLAM accuracy.

² Copied from the source, where it is computed over 12 methods, some not listed here; it was not recalculated for this
subset. Parentheses mark LoopMap variants that the source does not rank: the value is the mean rank the variant would
get if swapped in for the ranked LoopMap (adaptive), which scores 1.56.

### Inference time estimates

The times are the average processing time per input frame on a single H100 SXM. **None of them was measured for this
page.**

- **Source**: published runtimes from the original papers and third-party comparisons. Where none exist, the estimate
  comes from architecturally similar models and their relative computational complexity.
- **Other GPUs**: runtimes are scaled to the H100 by tensor compute performance, memory bandwidth and empirical
  inference efficiency.
- **Model cost**: accounts for image token count, sequence length, attention complexity and iterative refinement steps,
  at each model's default or recommended resolution.
- **Sequence length**: 24 and 100 frames for TDX, 1,000 frames for SLAM.

**Published measurements to compare with.** These use other GPUs, and mostly other resolutions, so they are not
directly comparable:

| Model | Setup | Frames | Measured ms/frame | H100 estimate above |
| --- | --- | ---: | ---: | ---: |
| [LoopMap (K=4)](https://github.com/facebookresearch/loopmap/blob/main/docs/benchmarks.md) | H200, 624×416, refinement loop only | 25 | 58 | 40–55 (24 frames) |
| | | 100 | 111 | 70–100 |
| | | 1,000 | 899 | 500–750 |
| [VGGT-μ](https://arxiv.org/html/2611.36151v1) (Table 12) | GH200, 256×256 | 100 | 1.3 | 1.2–2.2 |
| | | 1,000 | 4.6 | 3–6 |
| VGGT-Ω (same table) | GH200, 512 | 100 | 30 | 15–25 (416 equiv.) |

VGGT-μ's measured times are within the estimates. LoopMap's and VGGT-Ω's are above them, at a higher resolution.

VGGT-μ's paper (Table 1) also times several models on one GH200 with **500 frames**. This is the only like-for-like
comparison here:

| Model | Parameters | Total time (s) | ms/frame | Peak memory (GiB) |
| --- | ---: | ---: | ---: | ---: |
| VGGT-μ | 120M | 1.4 | 2.8 | 5.3 |
| Déjà View | 117M | 45.0 | 90 | 22.4 |
| VGGT-Ω (512) | 1.1B | 51.8 | 104 | 41.8 |
| DA3-Giant | 1.4B | 109.2 | 218 | 74.7 |
| π³ | 959M | 113.3 | 227 | 28.8 |
| VGGT | 1.3B | 130.1 | 260 | 48.5 |

Time per frame grows with the number of frames, so do not compare these with the 24- and 100-frame estimates.

### Reading the tables

- **Resolution**: a single number is generally the longest image side, or the prescribed width for SLAM. These are the
  models' recommended settings, and may differ from what the LoopMap authors used for the accuracy columns.
- **Selected models only**: the source also lists optimization-based pipelines (COLMAP, GLOMAP), more feed-forward and
  SLAM systems (VidMap, Xtream), and LoopMap with adaptive stopping or bundle adjustment. "Best" on this page means
  best among the rows shown.

## Related pages

Our own measurements: [VGGT-μ vs DA3](Benchmark---VGGT-mu-vs-DA3),
[VGGT-μ Localization](Benchmark---VGGT-mu-Localization), [VGGT-μ on the RK3588 NPU](Benchmark---VGGT-mu-RK3588).
