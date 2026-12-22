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

_To be added._
