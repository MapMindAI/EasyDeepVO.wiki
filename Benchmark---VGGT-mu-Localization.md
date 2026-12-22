# Benchmark - VGGT-μ Localization

Can [VGGT-μ](https://github.com/davnords/vggt-mu) localize a query image against a map from the map images that
image retrieval returns for it? Each query goes through the ONNX model (`vggt_mu/models/vggtmu.onnx`) together with
its 2–8 retrieved map images. The map images' known poses then place the prediction in the map: rotation from their
chordal mean, translation from their camera centres, with the scale fitted to those centres. VGGT-μ's own metric
scale was about 1.5× too large indoors, so only the fitted-scale result is kept. Script:
`vggt_mu/benchmark_localization.py` (run date 2026-12-09, GTX 1650 Ti, onnxruntime-gpu 1.20.2).

The data is 2372 query frames from four query/map session pairs where a feature-matching + PnP localizer struggles:
three laps of an indoor office (`Office lap 2/3/5`) and a garden at night with no light against a daytime map
(`Garden night`). Images are 544×640 (portrait). The same retrieved map images are used for every method. Each pose
is compared with the ground truth from merging the query session into the map.

The reference poses are:

- **Localizer:** the feature-matching + PnP localizer. When it fails, the query counts as a miss.
- **Top-1:** the pose of the top-ranked retrieved map image.

## Summary

- **Giving VGGT-μ the map images' poses and focal lengths helps on every pair** (224×256): 28.0% within 1 m / 10°
  instead of 22.2%, and 16.1% within 0.25 m / 2°, ahead of the localizer's 13.0%. See
  [With map poses and focal lengths](#with-map-poses-and-focal-lengths).
- **On images only, VGGT-μ places more queries roughly right than the localizer: 22% vs 14% within 1 m / 10°.** It does so on 3 of
  the 4 pairs, mostly on frames where the localizer fails. At 0.25 m / 2° the localizer is still ahead: 13.0% vs
  11.0% for VGGT-μ at its best input size.
- **When the localizer succeeds, it is far more precise.** Its median error there is 2–13 cm, against 9–70 cm for
  VGGT-μ in the office (over 2.5 m in the garden).
- **Retrieval caps both methods.** On the two hard office laps the top-1 map image is a median 83–95° off, and
  VGGT-μ cannot recover from map images of the wrong place.
- **Input size: use (nearly) the whole image.** On these portrait images the 144×256 crop, which keeps only 66% of
  the width, is worst (18.3% within 1 m / 10°). 224×256 is best overall at about 0.47 s per query. 272×320 keeps
  the full frame unchanged and is about as good, but takes about 0.79 s.

## Model structure

VGGT-μ encodes each image, then refines all images' tokens together by running **the same two attention blocks
repeatedly** (the loop), and reads poses off the result. The image counts and sizes below are for this benchmark's
localization windows. RK3588 time and accuracy per variant: [VGGT-μ on the RK3588 NPU](Benchmark---VGGT-mu-RK3588).

### (1) Full model: all images together

```mermaid
flowchart TB
    subgraph INPUT["input: once per query"]
        direction LR
        IMG["N images<br/>R map + 1 query"] --> ENC["DINOv3 encoder<br/>+ special tokens"]
        COND["pose + focal embedding<br/>query: focal only"] --> ENC
    end
    subgraph LOOP["loop: S steps (default 12), the same two blocks every step"]
        direction LR
        FB["frame block<br/>attention within each image"] --> GB["global block<br/>attention across all N images"]
        GB -->|"next step"| FB
    end
    subgraph OUTPUT["after step S"]
        direction LR
        HEADS["camera, relative-pose<br/>and scale heads"] --> SOLVE["solver, map poses fixed<br/>→ query pose"]
    end
    INPUT --> LOOP --> OUTPUT
```

- **The loop steps reuse one pair of blocks.** Each step `i` is told its interval `(tᵢ, tᵢ₊₁)` of a path from 0 to 1
  (`linspace(0, 1, S)`), and gates its update by it. Changing S re-slices the same path finer or coarser; it adds
  no weights. Time grows linearly with S (every step attends across all N images); accuracy rises with S and
  flattens past 12.
- **Every image sees every other image** in the global block at every step, including map images seeing the query.

### (2) Map cache + query: map images once, each query alone

vggt-mu's `VGGTMu.query` splits the loop in two. The map images run the loop once and leave behind, at every step,
the global block's keys and values: the map cache. A query then runs the same loop alone, attending to that cache.

```mermaid
flowchart TB
    subgraph MAP["map side: once per set of map images"]
        direction LR
        MIN["R map images<br/>+ pose, focal"] --> MENC["DINOv3<br/>encoder"] --> MLOOP["loop, S steps<br/>across the R images"] -->|"keep keys, values<br/>at every step"| CACHE[("map cache")]
    end
    subgraph QUERY["query side: once per query"]
        direction LR
        QIN["1 query image<br/>(+ focal)"] --> QENC["DINOv3<br/>encoder"] --> QLOOP["loop, S steps<br/>step i reads cache i"] --> QHEAD["heads: R edges<br/>query → map"] --> FUSE["fuse with<br/>map poses<br/>→ query pose"]
    end
    MAP -.->|"map cache, read only"| QUERY
```

- **Information flows one way:** the query reads the map images' tokens, but the map images never see the query.
  That is why it is less accurate than the full model (41.8% vs 49.8% within 0.25 m / 2° at S = 12, with the query's
  focal length).
- **The cache has to match S:** it holds one set of keys and values per loop step, so a cache built with S steps only
  serves queries run with S steps.
- **It pays off only when the cache is reused:** a query then costs its encoder and one image's loop (420–550 ms on
  the RK3588 for 4–7 map images, against 900–1700 ms for the full model). Building the cache costs about as much as
  the full model.

### Trainable parameters per step

Both variants above use the same weights, 120.8M in total. vggt-mu trains all of them, the DINOv3 encoder included;
this benchmark uses the released weights as they are, with no fine-tuning.

| Step | Module | Trainable parameters | Share |
| --- | --- | ---: | ---: |
| Input | DINOv3 encoder (ViT-B/16) | 85,668,864 | 70.9% |
| Input | Projection to the loop width (768 → 384) | 295,296 | 0.2% |
| Input | Special tokens (camera, register) | 13,056 | < 0.1% |
| Input | Pose + focal embedding | 300,545 | 0.2% |
| Loop | Frame block, shared by all S steps | 1,858,624 | 1.5% |
| Loop | Global block, shared by all S steps | 1,858,624 | 1.5% |
| Output | Camera head (4 attention blocks) | 28,659,465 | 23.7% |
| Output | Relative-pose head | 1,793,309 | 1.5% |
| Output | Scale head | 395,777 | 0.3% |
| Output | Solver | 0 | 0% |
| **Total** | | **120,843,560** | **100%** |

The loop holds only 3.7M parameters (3.1%), whatever S is.

## With map poses and focal lengths

vggt-mu can also take known poses and focal lengths as input (`--conditioning poses+focals`). The map images' poses
(metric, recentred on their mean camera centre) and the focal lengths of all images go into the model, map images
first and the query last; the query's pose is never given. VGGT-μ then returns the query pose in the map frame
directly, with no alignment. Same data, 224×256:

![Localization recall per pair: localizer, VGGT-μ on images only, VGGT-μ with map poses and focal lengths](images/vggtmu_localization_conditioning.png)

| | Localizer | VGGT-μ, images only | VGGT-μ, poses + focal lengths |
| --- | ---: | ---: | ---: |
| All queries < 0.25 m, 2° | 13.0% | 11.0% | **16.1%** |
| All queries < 0.5 m, 5° | 14.0% | 16.4% | **22.7%** |
| All queries < 1 m, 10° | 14.2% | 22.2% | **28.0%** |
| Median rotation error | – | 10.6° | **4.7°** |
| Office lap 2, < 1 m, 10° | 4.1% | 22.1% | **31.9%** |
| Office lap 3, < 1 m, 10° | 1.3% | 15.9% | **22.9%** |
| Office lap 5, < 1 m, 10° | **79.0%** | 63.9% | 75.9% |
| Garden night, < 1 m, 10° | 6.6% | 13.9% | **15.9%** |
| Office lap 5, median error where the localizer succeeds | **0.022 m / 0.18°** | 0.090 m / 0.38° | 0.045 m / 0.22° |
| Frames the localizer failed on, fixed (< 1 m, 10°, of 2033) | – | 297 | **401** |

- The poses and focal lengths halve the error where VGGT-μ already works and fix more of the localizer's failures.
  They cost no time per query.
- They do not fix the garden: a night query against a day map, where retrieval and image matching both fail.
- The benchmark also writes, per query, the network's relative poses with confidences and covariances in the map
  frame (JSON), for fusion with other pose sources.

## All queries (images only)

Recall within each threshold, VGGT-μ with the fitted scale, by model input size:

| Input (W×H) | Image used | < 0.25 m, 2° | < 0.5 m, 5° | < 1 m, 10° | Median rotation error | Median time per query |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 144×256 | center crop, 66% of the width | 7.8% | 12.7% | 18.3% | 14.6° | 318 ms |
| 224×256 | center crop, 97% of the height | **11.0%** | **16.4%** | 22.2% | 10.6° | 472 ms |
| 272×320 | whole image, no crop | 9.5% | 15.1% | **22.4%** | **8.3°** | 790 ms |
| Localizer | | 13.0% | 14.0% | 14.2% | – | – |
| Top-1 map image | | 0.0% | 0.2% | 4.0% | 19.8° | – |

The time is one onnxruntime call on the query plus its 2–8 map images (N = 3–9), median over the queries. The pose
alignment and image loading are not included.

## Per pair (images only)

Recall within 1 m / 10°:

| Pair | Queries | Localizer | VGGT-μ 144×256 | VGGT-μ 224×256 | VGGT-μ 272×320 | Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Office lap 2 | 562 | 4.1% | 18.1% | 22.1% | 22.8% | 0.7% |
| Office lap 3 | 315 | 1.3% | 15.6% | 15.9% | 15.2% | 0.0% |
| Office lap 5 | 291 | 79.0% | 62.5% | 63.9% | 64.3% | 10.3% |
| Garden night | 1204 | 6.6% | 8.4% | 13.9% | 14.0% | 5.0% |

On the frames the localizer got right, median translation / rotation error:

| Pair | Frames | Localizer | VGGT-μ 144×256 | VGGT-μ 224×256 | VGGT-μ 272×320 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Office lap 2 | 23 | 0.079 m / 0.79° | 0.449 m / 1.18° | 0.380 m / 0.81° | 0.300 m / 1.63° |
| Office lap 3 | 4 | 0.131 m / 0.91° | 0.890 m / 2.97° | 0.705 m / 1.24° | 0.667 m / 1.58° |
| Office lap 5 | 230 | 0.022 m / 0.18° | 0.166 m / 0.87° | 0.090 m / 0.38° | 0.162 m / 0.57° |
| Garden night | 79 | 0.061 m / 0.76° | 2.042 m / 2.21° | 3.549 m / 2.53° | 2.760 m / 2.39° |

## Reproduce

```bash
export PYTHONPATH=/path/to/vggt-mu/src
for size in "144 256" "224 256" "272 320"; do
  set -- $size
  python vggt_mu/benchmark_localization.py --data-root /path/to/localization_data --width $1 --height $2 \
    --output-dir output/vggt_mu_localization/${1}x$2
done
```

With the map poses and focal lengths:

```bash
python vggt_mu/benchmark_localization.py --data-root /path/to/localization_data --width 224 --height 256 \
  --conditioning poses+focals --output-dir output/vggt_mu_localization/224x256_poses_focals
```

Each run writes a CSV per pair (per-query errors and the VGGT-μ pose, inference time), a JSON per query (the network
outputs for fusion) and `summary.md` / `summary.json`. The images-only runs above were made with an earlier version
that called the method `vggt_scaled`.
