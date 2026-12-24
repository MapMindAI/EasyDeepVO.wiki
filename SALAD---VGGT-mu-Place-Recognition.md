# SALAD - VGGT-μ Place Recognition

Image retrieval for [VGGT-μ](https://github.com/davnords/vggt-mu) localization: a [SALAD](https://github.com/serizba/salad)
head trained on top of VGGT-μ's frozen DINOv3 encoder, so one encoder pass gives both the VGGT-μ tokens and a global
descriptor for picking map frames. Code: `salad/` ([PR #23](https://github.com/MapMindAI/EasyDeepVO/pull/23)); usage
in [salad/README.md](https://github.com/MapMindAI/EasyDeepVO/blob/feature/vggtmu-salad/salad/README.md).

## Model

```
image (3, 256, 224) in [0, 1]
  └─ VGGT-μ DINOv3 ViT-B/16 (frozen)
       ├─ patch tokens (224, 768) ─ local MLP -> 64-d features, score MLP -> 32 cluster scores
       │                            Sinkhorn optimal transport (with a dustbin) -> 32 x 64 aggregated features
       └─ class token (768)       ─ global MLP -> 64-d scene token
descriptor = L2([scene token | 32 x 64 clusters]) = 2112-d
```

- **Frozen encoder.** All 120.8M VGGT-μ parameters stay fixed (DINOv3 85.7M). The patch tokens are the ones VGGT-μ
  already computes, so retrieval adds only the head: 1.26M trainable parameters, 3.2 ms per image.
- **Head.** SALAD as in the paper, checked output-for-output against the official implementation. Presets: small
  (1088-d), **medium (2112-d, used)**, large (8448-d).
- **Training recipe.** Official SALAD: Multi-Similarity loss and miner, batches of 60 places x 4 images, places of a
  batch drawn from one city (or scene), AdamW at 6e-5 with linear decay, RandAugment, bf16, 4 epochs. Images are
  center-cropped to 256x224, the crop the localization benchmark uses.

## Training dataset

Places are groups of 4 or more images of one spot. All sources are written as places manifests
(`places.json`); each scene or city is one "city" for batching, so a batch's negatives come from the same scene.

| Source | Script | Scenes / cities | Places | Images |
| --- | --- | ---: | ---: | ---: |
| **Own COLMAP reconstructions** (3DGS captures) | `prepare_colmap.py` | 111 | 2,068 | 31,262 |
| Pittsburgh 250k (train split) | `prepare_retrieval.py` | 1 | 14,484 | 87,288 |
| MSLS (train_val, all cities but cph and sf) | `prepare_retrieval.py` | 21 | 107,063 | 1,118,622 |
| **Total** | | **133** | **123,615** | **1,237,172** |

![Training images by source: MSLS 90%, Pittsburgh 7%, own COLMAP scenes 2.5%](images/salad_dataset_sources_pie.png)

MSLS dominates by image count (90%); our own scenes are 2.5% of the images and 1.7% of the places.

**COLMAP places.** Every folder with a COLMAP model (`sparse/0`) and `images/` is one scene. COLMAP has no metric
scale, so places come from shared 3D points: a seed image plus the images that see at least 10% of its points, each
at least 2 median camera steps or 30° of viewing direction from the others (no near-duplicate video frames). Images
that see 5% or more of the seed's points are kept out of later places, so places of one scene rarely overlap. Sky and
ground faces of cube-map captures (`up`, `down`) are left out. Places hold 4 to 205 images, median 9.

![COLMAP training images by collection](images/salad_colmap_dataset_pie.png)

| Collection | Scenes | Places | Images | Share of images |
| --- | ---: | ---: | ---: | ---: |
| arsession | 51 | 860 | 11,809 | 38% |
| wuxi_* (top level) | 9 | 319 | 10,144 | 32% |
| Version00 | 19 | 384 | 4,300 | 14% |
| GoPro | 17 | 249 | 2,242 | 7% |
| 2025* captures | 8 | 114 | 1,587 | 5% |
| Other | 7 | 142 | 1,180 | 4% |
| **Total** | **111** | **2,068** | **31,262** | |

**Validation:** 1000 held-out training places (internal), Pitts30k-test, and MSLS-val (cph + sf, positives within
25 m and 45°).

## Training results

### Parameters

All runs train SALAD medium (2112-d): 1,263,265 trainable parameters on 120,843,560 frozen VGGT-μ parameters. Shared
settings (`salad/config.py` defaults, `salad/configs/medium.yaml`):

| Parameter | Value |
| --- | --- |
| Input | 256 x 224, center crop |
| Batch | 60 places x 4 images (places with 4+ images, one city per batch) |
| Optimizer | AdamW, learning rate 6e-5, weight decay 9.5e-9, linear decay to 0.2 x |
| Loss | Multi-Similarity (alpha 1, beta 50, base 0), miner epsilon 0.1 |
| Augmentation | RandAugment, 3 ops, magnitude 9 |
| Precision | bf16, encoder micro-batch 32 |
| Seed | 42 |

### Runs

| Run | Training data | Cities | Places | Images | Epochs x steps | Held-out val places |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| 1 `train_20261221_115257` | GSV-Cities subset (MSLS 8 cities + Pittsburgh) | 9 | 3,330 | 113,198 | 24 x 54 | 100 |
| 2 `train_20261222_020411` | MSLS + Pittsburgh | 23 | 121,547 | 1,205,910 | 4 x 2010 | 1000 |
| 3 `train_20261222_040220` | + COLMAP scenes (benchmark scenes included) | 134 | 123,615 | 1,237,172 | 4 x 2044 | 1000 |
| 4 `train_20261222_064313` | + COLMAP, duplicate scenes removed (benchmark scenes included) | 124 | 123,486 | 1,235,445 | 4 x 2042 | 1000 |
| 5 `train_20261222_101318` | + COLMAP, benchmark sessions and their places removed | 110 | 123,244 | 1,231,761 | 4 x 2038 | 1000 |
| 6 `train_20261223_014947` | Same as run 5 (same split) | 110 | 123,244 | 1,231,761 | 20 x 2038 | 1000 |

Runs 3 and 4 saw the localization benchmark's map and query sessions, so their localization numbers are not a fair
test. Run 5 drops those 14 sessions (`python -m salad.dataset.filter_places`). Run 6 is run 5 with 20 epochs
(`--epochs 20`, so the learning rate decays over 5x as many steps); its best checkpoint (epoch 20) is the one to use.

### Validation recall@1 / @5 / @10 (last epoch)

| Run | Held-out places | Pitts30k-test | MSLS-val |
| --- | --- | --- | --- |
| 1 | 92.0 / 96.0 / 100.0 | - | - |
| 2 | 96.5 / 98.2 / 98.3 | 82.75 / 93.08 / 95.45 | 78.18 / 89.16 / 91.60 |
| 3 | 97.2 / 98.2 / 98.3 | 83.35 / 93.03 / 95.13 | 78.73 / 90.11 / 92.28 |
| 4 | 96.8 / 98.1 / 98.3 | 83.11 / 92.97 / 94.88 | 80.35 / 90.24 / 92.82 |
| 5 | 96.7 / 98.3 / 98.5 | 84.04 / 93.38 / 95.50 | 79.81 / 89.97 / 92.41 |
| 6 | 98.1 / 98.9 / 99.0 | 86.80 / 93.98 / 95.61 | 86.72 / 93.09 / 94.31 |

### Convergence

From each run's `train_log.csv` (logged every 20 steps, 1000-step moving average) and `val_log.csv`.

![Training loss and positive-negative similarity gap per step, runs 1-6](images/salad_training_loss.png)

Runs 2-6 share seed 42, so they see the same batches and their curves overlap. The loss swings once per epoch
(~2040 steps), the same in every epoch. Run 6's average loss keeps falling, from about 0.95 at epoch 4 to 0.72 at
epoch 20. The mined similarity gap levels off at about 0.12 after the first 2000 steps. Run 1 trains on a small GSV
subset, so its loss is not comparable.

![Validation R@1 per epoch, runs 2-6](images/salad_validation_recall.png)

Runs 2-5 stop at epoch 4 while Pitts30k and MSLS R@1 are still climbing. Run 6 keeps climbing until about epoch 16
and is flat after that: Pitts30k 84.04 -> 86.80 and MSLS 79.81 -> 86.72 R@1 against run 5.

![Run 1 validation recall per epoch](images/salad_run1_validation_recall.png)

Run 1 (24 short epochs) is flat at 92% R@1 from epoch 9.

### VGGT-μ localization

[Localization benchmark](Benchmark---VGGT-mu-Localization), 533 queries covered by the map, retrieval with no pose
prior; recall at <0.25 m 2°, <0.5 m 5°, <1 m 10°:

| Retrieval | <0.25 m | <0.5 m | <1 m |
| --- | ---: | ---: | ---: |
| VGGT-μ class token (baseline) | 39.2% | 46.3% | 51.2% |
| SALAD run 1 | 44.1% | 46.9% | 51.6% |
| SALAD run 2 | 54.2% | 58.2% | 60.8% |
| SALAD run 3 (leaked) | 56.1% | 57.6% | 60.8% |
| SALAD run 4 (leaked) | 57.2% | 59.5% | 62.5% |
| SALAD run 5 | 56.5% | 58.9% | 62.7% |
| **SALAD run 6** (20 epochs) | **56.7%** | **61.5%** | **65.1%** |

Run 5, trained without the benchmark sessions, is within a point of the leaked runs and 2.3 points above run 2 (one run
each, so small gaps may be noise). Run 6 matches run 5 at 0.25 m and gains 2.4-2.6 points at 0.5 m and 1 m.
Median translation error drops from 0.768 m (class token) to 0.073 m (run 6). With a 1 m / 15° pose prior all
retrieval methods land at 60-62% under 0.25 m (run 6: 59.8 / 64.2 / 68.1%; run 5: 61.2 / 66.0 / 68.1%).

On the 178 queries outside the map's coverage, run 6 is clearly ahead: 20.2 / 29.8 / 37.6% against 16.3 / 20.8 /
24.2% for run 5.
