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

<details>
<summary>Places and images per scene (111 scenes)</summary>

| Collection | Scene | Places | Images |
| --- | --- | ---: | ---: |
| arsession | `arsession/2026-08-10-07-33-35_6a797d5fb3a1e5751724b911_0` | 15 | 237 |
| arsession | `arsession/2026-08-10-08-03-31_6a79844ab3a1e5751724b912_0` | 11 | 283 |
| arsession | `arsession/2026-08-11-08-51-07_6a7ae0c14b62f20cc6ae516a_0` | 13 | 238 |
| arsession | `arsession/2026-08-11-09-48-52_6a7aee264b62f20cc6ae516b_0` | 23 | 399 |
| arsession | `arsession/2026-08-12-03-36-53_6a7be0f74b62f20cc6ae516e_0` | 53 | 842 |
| arsession | `arsession/dbot_20260908T104336Z_multi` | 34 | 369 |
| arsession | `arsession/dbot_20260908T104825Z_multi` | 33 | 304 |
| arsession | `arsession/dbot_20261023T042109Z_multi` | 16 | 270 |
| arsession | `arsession/dbot_20261023T043217Z_multi` | 14 | 186 |
| arsession | `arsession/dbot_20261023T061950Z` | 13 | 208 |
| arsession | `arsession/dbot_20261023T061950Z_wrong_stereo_extrinsic` | 12 | 235 |
| arsession | `arsession/dbot_20261023T062742Z` | 11 | 198 |
| arsession | `arsession/dbot_20261023T062742Z_multi` | 30 | 366 |
| arsession | `arsession/dbot_20261023T062742Z_wrong_stereo_extrinsic` | 11 | 202 |
| arsession | `arsession/dbot_20261023T063107Z` | 8 | 199 |
| arsession | `arsession/dbot_20261023T063638Z` | 8 | 185 |
| arsession | `arsession/dbot_20261023T064356Z` | 8 | 92 |
| arsession | `arsession/dbot_20261023T064739Z` | 15 | 197 |
| arsession | `arsession/dbot_20261023T065247Z` | 13 | 193 |
| arsession | `arsession/dbot_20261023T074533Z` | 14 | 189 |
| arsession | `arsession/dbot_20261023T074533Z_wrong_stereo_extrinsic` | 15 | 238 |
| arsession | `arsession/dbot_20261023T101513Z` | 10 | 223 |
| arsession | `arsession/dbot_20261023T102335Z` | 4 | 187 |
| arsession | `arsession/dbot_20261023T102335Z_multi` | 13 | 226 |
| arsession | `arsession/dbot_20261023T102335Z_wrong_stereo_extrinsic` | 4 | 176 |
| arsession | `arsession/exhibition_hall` | 55 | 811 |
| arsession | `arsession/field_2026_10_08_14_16_56.retrieval_0` | 20 | 200 |
| arsession | `arsession/field_2026_10_08_16_02_45` | 18 | 137 |
| arsession | `arsession/field_2026_10_08_17_48_30` | 24 | 224 |
| arsession | `arsession/field_2026_10_09_09_41_05` | 5 | 44 |
| arsession | `arsession/field_2026_10_09_10_53_38` | 29 | 262 |
| arsession | `arsession/field_2026_10_09_14_15_23` | 20 | 199 |
| arsession | `arsession/field_2026_10_09_15_18_44` | 32 | 235 |
| arsession | `arsession/garden_cloudy_20260715_122519_no_light` | 21 | 273 |
| arsession | `arsession/garden_cloudy_20260715_122906_weak_light` | 23 | 271 |
| arsession | `arsession/garden_cloudy_20260715_124158_strong_light` | 22 | 256 |
| arsession | `arsession/garden_day_20260716_080819` | 19 | 342 |
| arsession | `arsession/grass_cloudy_20260715_123331_no_light` | 11 | 168 |
| arsession | `arsession/grass_cloudy_20260715_123630_weak_light` | 14 | 171 |
| arsession | `arsession/grass_cloudy_20260715_124004_strong_light` | 1 | 4 |
| arsession | `arsession/indoor-office_20260811_133205` | 9 | 159 |
| arsession | `arsession/indoor-office_20260811_133749` | 9 | 121 |
| arsession | `arsession/indoor-office_20260811_134400` | 8 | 85 |
| arsession | `arsession/indoor-office_20260811_134658` | 7 | 80 |
| arsession | `arsession/indoor-office_20260811_135008` | 9 | 98 |
| arsession | `arsession/playground_cloudy_20260715_121344_no_light` | 13 | 183 |
| arsession | `arsession/playground_cloudy_20260715_121620_weak_light` | 14 | 198 |
| arsession | `arsession/playground_cloudy_20260715_124806_strong_light` | 15 | 179 |
| arsession | `arsession/playground_day_20260701_031131_A` | 18 | 229 |
| arsession | `arsession/playground_day_20260702_072203_color` | 14 | 232 |
| arsession | `arsession/sideroad_day_20260701_032435` | 29 | 206 |
| wuxi_* (top level) | `wuxi_chongansi_complete` | 64 | 1,261 |
| wuxi_* (top level) | `wuxi_chongansi_low` | 10 | 153 |
| wuxi_* (top level) | `wuxi_donglingshuyuan` | 12 | 782 |
| wuxi_* (top level) | `wuxi_huishanguzhen_bsq` | 26 | 1,960 |
| wuxi_* (top level) | `wuxi_huishanguzhen_jcy` | 39 | 341 |
| wuxi_* (top level) | `wuxi_huishanguzhen_yyl` | 55 | 2,022 |
| wuxi_* (top level) | `wuxi_nanchangjie` | 51 | 1,406 |
| wuxi_* (top level) | `wuxi_nanchangjie_part` | 33 | 802 |
| wuxi_* (top level) | `wuxi_nanchansi` | 29 | 1,417 |
| Version00 | `Version00/JMW_apartment/dense` | 19 | 162 |
| Version00 | `Version00/JMW_apartment_2/dense` | 7 | 63 |
| Version00 | `Version00/JMW_apartment_night/dense` | 4 | 28 |
| Version00 | `Version00/JMW_night/dense` | 9 | 48 |
| Version00 | `Version00/JMW_parc/dense` | 10 | 67 |
| Version00 | `Version00/JMW_road/dense` | 7 | 45 |
| Version00 | `Version00/JMW_test_2/dense` | 24 | 305 |
| Version00 | `Version00/chuangxiangwan-202205061216-1/dense` | 36 | 219 |
| Version00 | `Version00/dji_Wanbo/dense` | 5 | 34 |
| Version00 | `Version00/dji_daxuecheng/dense` | 9 | 45 |
| Version00 | `Version00/dji_xiangjiang/dense` | 11 | 60 |
| Version00 | `Version00/nanchansi_day/dense` | 27 | 657 |
| Version00 | `Version00/nanchansi_night/dense` | 16 | 277 |
| Version00 | `Version00/nanshafish-2022041612-1/dense` | 52 | 303 |
| Version00 | `Version00/wuxi_12_day_full/dense` | 56 | 434 |
| Version00 | `Version00/wuxi_12_night_full/dense` | 58 | 1,296 |
| Version00 | `Version00/wuxi_20240907/dense` | 23 | 114 |
| Version00 | `Version00/wuxi_20241114/dense` | 7 | 92 |
| Version00 | `Version00/wuxi_boat_inside/dense` | 4 | 51 |
| GoPro | `GoPro/BridgeFengHuangnight` | 50 | 376 |
| GoPro | `GoPro/NSLivingroom_1104` | 9 | 113 |
| GoPro | `GoPro/NSOffice_1104` | 15 | 138 |
| GoPro | `GoPro/NSOffice_1104_1` | 14 | 134 |
| GoPro | `GoPro/NS_hks_260414` | 8 | 118 |
| GoPro | `GoPro/NS_hys_1104` | 13 | 88 |
| GoPro | `GoPro/NS_hys_260410` | 12 | 126 |
| GoPro | `GoPro/NanshaOffice_20250805` | 13 | 109 |
| GoPro | `GoPro/Wukongnight` | 3 | 80 |
| GoPro | `GoPro/gopro_test` | 5 | 51 |
| GoPro | `GoPro/qrcode_test/room1_test` | 15 | 128 |
| GoPro | `GoPro/qrcode_test/room2_test` | 17 | 162 |
| GoPro | `GoPro/qrcode_test/room_1` | 15 | 128 |
| GoPro | `GoPro/qrcode_test/room_2` | 17 | 165 |
| GoPro | `GoPro/qrcode_test/test` | 15 | 126 |
| GoPro | `GoPro/qrcode_test/test2` | 16 | 130 |
| GoPro | `GoPro/test` | 12 | 70 |
| 2025* captures | `2025Nanchansi/dense` | 4 | 25 |
| 2025* captures | `2025Nanchansinight/dense` | 7 | 65 |
| 2025* captures | `2025RiverDay/dense` | 8 | 60 |
| 2025* captures | `2025Rivernight/dense` | 14 | 105 |
| 2025* captures | `2025WuxiNightWhite/dense` | 13 | 317 |
| 2025* captures | `2025WuxinightRed/dense` | 5 | 306 |
| 2025* captures | `2025WuxinightRiverFull/dense` | 22 | 174 |
| 2025* captures | `2025huishanguzhennight` | 41 | 535 |
| Other | `DJI_test` | 4 | 41 |
| Other | `Guangzhou/SYU` | 62 | 351 |
| Other | `Guangzhou/SYU3` | 13 | 65 |
| Other | `JMW_test` | 6 | 95 |
| Other | `Nansha/202503jiaomen` | 12 | 186 |
| Other | `VID_20260902_113042_00_006` | 10 | 83 |
| Other | `gopro_test` | 35 | 359 |

</details>

**Validation:** 1000 held-out training places (internal), Pitts30k-test, and MSLS-val (cph + sf, positives within
25 m and 45°).

## Training results

_To be added._
