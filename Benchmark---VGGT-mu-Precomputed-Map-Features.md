# Benchmark - VGGT-μ Precomputed Map Features

[VGGT-μ](https://github.com/davnords/vggt-mu) localizes a query image by running it through the network together with a
few map images. The map images never change, so can their part be computed once, offline, leaving only a few more
steps for the query? Script: `vggt_mu/benchmark_map_features.py`
([PR #21](https://github.com/MapMindAI/EasyDeepVO/pull/21); run date 2026-12-17, GTX 1650 Ti).

## Summary

- **Yes, with small groups of map images.** Precompute each keyframe with its 3 neighbours, let the query attend to the
  stored features for 8 of the 12 loop steps, then run all 5 images together for the last 4. This localizes 64.6% of
  the queries within 0.25 m / 2° against 63.8% for the normal model (no clear difference), in 72 ms instead of 132 ms.
- **No, with features taken from one run of the whole map.** Picking 4 images out of a 500-image run and adding 4
  steps localizes nothing: the median error is 30 m.
- **The query has to take part from the first step.** Joining only for the last 4 steps localizes nothing even with
  features from a run of just the 4 images.
- **Not updating the map images at all is faster still but less accurate:** 47 ms, 56.3%.
- **With no map image nearby the group version is worse:** 5.5% against 15.4%.

## Setup

- **Model:** PyTorch fp32, 224×256 input (241 tokens of 384 values per image), 12 loop steps, map poses and all focal
  lengths given. VGGT-μ repeats the same two blocks, so an image's features after any step can be stored and resumed.
- **Map:** 500 keyframes per map, spread evenly over the poses; three maps (two of an office, one of a garden).
- **Map images per query:** 4, `nearest_spaced` from a prior 1 m and 15° off, as in
  [Map Frame Selection](Benchmark---VGGT-mu-Map-Frame-Selection). The model never gets the prior.
- **Queries:** every 10th of seven query/map pairs, 359 queries. 268 have a map image within 2 m and 45° (147 office,
  121 garden at night); the other 91, all office, are scored apart.
- **Online time:** the loop steps and the heads for one query, map features already on the GPU. The encoder and the
  pose solver are not included.

## The modified method: groups of 4

![Pipeline of the modified method with m = 4, and which images each loop step updates for every m](images/vggtmu_precomputed_map_features_pipeline.png)

- **Offline**, for each keyframe: run it with its 3 nearest spaced neighbours, given their poses and focal lengths, and
  store what the online part needs.
- **Online:** take the whole group of the keyframe nearest to the prior. The query runs the first 12 − m steps against
  the stored keys and values, then all 5 images run the last m steps together. The solver uses the known map poses.

### What m means

**m is the number of loop steps, out of 12, that all 5 images (4 map + 1 query) run together at the end.** In the
12 − m steps before, only the query is updated; it reads the stored map features, which do not change. The query always
runs all 12 steps. A smaller m is faster, because fewer steps process 5 images, but the map features adapt less to the
query.

| | Only the query updated | All 5 images updated together |
| --- | --- | --- |
| m = 8 | steps 1–4 | steps 5–12 |
| **m = 4** | steps 1–8 | steps 9–12 |
| m = 2 | steps 1–10 | steps 11–12 |
| m = 0 | steps 1–12 | none: the map is never updated |

The normal model has no stored features and no m: all 5 images run every step together. Its "8 steps" and "4 steps"
rows below are shorter loops, not values of m.

### Results

![Recall within 0.25 m / 2° against the number of joint steps, for the groups and the normal model](images/vggtmu_precomputed_map_features_accuracy.png)

Both lines are placed by their joint steps, the ones that update all 5 images. With only 4 of them the normal model
localizes 6.7% of the queries with a map image nearby; with 8 query-only steps before them (m = 4) it is 64.6%.

Map image nearby (268 queries). The difference to the normal model is in points of recall within 0.25 m / 2°, with a
95% interval from resampling blocks of consecutive queries:

| | < 0.25 m, 2° | vs normal | Office | Garden | Median error, office | Median error, garden | Online |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal model, 12 steps | 63.8% | – | 100% | 19.8% | 0.033 m / 0.28° | 0.889 m / 63.3° | 132 ms |
| Normal model, 8 steps | 59.0% | −4.9 [−8.9, −1.5] | 100% | 9.1% | 0.041 m / 0.30° | 1.069 m / 15.8° | 90 ms |
| Normal model, 4 steps | 6.7% | −57.1 [−67.4, −46.1] | 12.2% | 0% | 0.593 m / 1.29° | 0.877 m / 6.6° | 45 ms |
| Group, m = 8 (4 query only + 8 together) | 62.7% | −1.1 [−4.1, +1.5] | 99.3% | 18.2% | 0.035 m / 0.29° | 0.822 m / 6.2° | 103 ms |
| **Group, m = 4 (8 query only + 4 together)** | **64.6%** | +0.7 [−2.6, +4.1] | **100%** | 21.5% | 0.039 m / 0.34° | 0.657 m / 3.1° | **72 ms** |
| Group, m = 2 (10 query only + 2 together) | 63.4% | −0.4 [−4.1, +3.4] | 96.6% | 23.1% | 0.068 m / 0.48° | 0.634 m / 3.2° | 59 ms |
| Group, m = 0 (12 query only) | 56.3% | −7.5 [−14.1, −1.5] | 83.0% | 24.0% | 0.113 m / 0.59° | 0.631 m / 3.2° | 47 ms |

In the garden the group version has a much lower median rotation error than the normal model, at about the same recall.

No map image nearby (91 queries):

| | < 0.25 m, 2° | vs normal |
| --- | ---: | ---: |
| Normal model, 12 steps | 15.4% | – |
| Group, m = 8 | 12.1% | −3.3 [−9.7, +2.4] |
| Group, m = 4 | 5.5% | −9.9 [−18.9, −1.2] |
| Group, m = 2 | 4.4% | −11.0 [−21.7, −2.0] |
| Group, m = 0 | 0% | −15.4 [−26.6, −6.2] |

### Why fewer joint steps are faster

Every group version runs 12 steps, but the steps do not cost the same:

- **Query-only step, about 3.9 ms:** updates 1 image (241 tokens). The 4 map images are only read, through their
  stored keys and values.
- **Joint step, about 11 ms:** updates all 5 images (1,205 tokens).

![Online time per query against m: estimate from the two step costs, and measured median](images/vggtmu_precomputed_map_features_time.png)

The two costs come from the m = 0 and normal model times, each divided by 12 (the pose heads' time is spread over the
steps). They predict the other settings within 4 ms (medians over the 268 queries with a map image nearby):

| | Query-only steps | Joint steps | Estimate | Measured |
| --- | ---: | ---: | ---: | ---: |
| m = 0 | 12 | 0 | – | 47 ms |
| m = 2 | 10 | 2 | 61 ms | 59 ms |
| **m = 4** | 8 | 4 | 75 ms | **72 ms** |
| m = 8 | 4 | 8 | 104 ms | 103 ms |
| Normal model, 12 steps | 0 | 12 | – | 132 ms |

The time saved is the work on the 4 map images in the first 12 − m steps, done offline instead. A query-only step
updates 5× fewer tokens but is only about 3× faster, probably because of a fixed GPU cost per step (not profiled). The
normal model with 8 or 4 steps is faster for another reason: it runs fewer steps, all of them joint.

These times leave out the query's encoder and the pose solver, which every method needs, so the end-to-end speedup is
smaller.

### The group is not always the 4 images the query would pick

Online, the prior only selects the nearest keyframe; its stored group is then used whole. If the nearest keyframe is A,
the query gets A's group {A, B, C, D}, even when the 4 images picked for the query itself would be {A, B, E, F}. The
normal model above uses the images picked for the query, so the results already include this mismatch. With a map image
nearby, m = 4, recall within 0.25 m / 2°:

| Images in common | Queries | Normal model | Group, m = 4 |
| ---: | ---: | ---: | ---: |
| 4 of 4 | 121 (45%) | 61.2% | 61.2% |
| 3 of 4 | 110 (41%) | 60.9% | 63.6% |
| 2 of 4 | 34 (13%) | 79.4% | 76.5% |
| 1 of 4 | 3 (1%) | 100% | 100% |

The sets differ for 55% of the queries, with no clear loss. Compare within a row: each row holds different queries.

With no map image nearby, the choice of images is not the only cause of the loss: on the 10 queries where all 4 images
are the same, the normal model localizes 4 and the group version none (a small sample).

Do not combine features from different groups: each group's features depend on the images they were computed with, and
each group has its own reference frame and scale. This was not tested directly, but picking 4 images out of the
500-image run fails for a similar reason (see below).

### Storage

Calculated for fp16 and m = 4, not measured: 6.7 MB per group for the features, 3.3 GB for 500 groups. Storing
the attention keys and values instead, as the times above assume, takes 12.6 MB per group; computing them online from the
features added about 7 ms.

## What did not work

Same 268 queries, recall within 0.25 m / 2°. m is again the number of steps the map images and the query run together;
what happens before them differs per row. In the two "final features" rows the map images have already finished their
12 steps, so the m steps come on top.

| Map features from | Query joins | m | Recall | Median error |
| --- | --- | ---: | ---: | ---: |
| 500-image run | for the last m steps | 4 | 0% | 29.7 m / 113° |
| 500-image run | attends to the 4 images first, then m steps together | 8 | 0.7% | 5.5 m / 31° |
| 500-image run, plus its first image | the same | 8 | 6.7% | 2.9 m / 3.3° |
| 500-image run | from the first step | 12 | 0.4% | 3.1 m / 1.3° |
| Group of 4 | for the last m steps | 4 | 0% | 1.4 m / 8.7° |
| Group of 4 | for the last m steps | 8 | 13.8% | 0.83 m / 2.0° |
| Group of 4 | final features, schedule restarted for m steps | 8 | 10.1% | 0.91 m / 10.7° |
| Group of 4 | final features, last step repeated m times | 8 | 0% | 1.1 m / 10.3° |
| Group of 4 | runs alone first, then m steps together | 8 | 0% | 1.0 m / 11.7° |

Why the 500-image features fail:

- **They only work next to the images they were computed with.** In a separate check on 22 queries, a query attending to
  all 16 images of a 16-image map was localized 91% of the time; attending to 4 of those 16, never.
- **The pose unit grows with the map.** Poses are given relative to the run's first image, in units of the mean distance
  to it: 19–28 m for these maps, about 1 m for 4 neighbouring images. The same relative error then costs metres. Even
  a query that joins from the first step ends up 3.1 m off.

## Development roadmap

### Done

| Step | Result |
| --- | --- |
| [Localization](Benchmark---VGGT-mu-Localization) from retrieved map images | Works; giving the map poses and focal lengths helps |
| [RK3588](Benchmark---VGGT-mu-RK3588) with vggt-mu's map cache (map never updated) | 410–562 ms per query with 4–7 map images against 946–1711 ms, but less accurate |
| [Map frame selection](Benchmark---VGGT-mu-Map-Frame-Selection) | Take the images nearest to the prior, spaced; 4 are enough |
| Features of one whole-map run (this page) | Fails |
| Groups of 4, map updated in the last 4 steps (this page) | Matches the normal model with a map image nearby, 45% less online time |

### Next

Proposed order; none of it is started.

1. **Fallback when no map image is nearby.** The group version loses 10 points there. Find a signal, such as the
   model's confidence or the distance from the prior to the nearest keyframe, that tells when to run the normal model.
2. **Run the group version on the RK3588.** Export two models: the query attending to stored keys and values for 8
   steps, and the 5 images together for 4 steps. Measure both against the 946 ms of the full model with 4 map images.
3. **Reduce the stored features.** Check accuracy in fp16 and the cost of loading a group, with m = 2 and m = 4.
4. **Test more conditions:** larger prior errors, other group sizes (4 was the only one tested), 144×256 input, and
   every 5th query as in the selection benchmark.
5. **Use it in the localizer application:** build the groups when the map is built, keep the groups near the current
   pose in memory, and take the prior from odometry.
6. **Only if a whole-map run is still wanted:** fine-tune the model so that a query can join late, and so that it
   accepts map features without the rest of their run. This needs training, which this repo does not do.

## Reproduce

```bash
export PYTHONPATH=/path/to/vggt-mu/src
python vggt_mu/benchmark_map_features.py --data-root /path/to/map_selection_data
```

About 50 minutes on a GTX 1650 Ti. Writes `results.csv` (picked map images, errors and time per query and method)
and `summary.md` to `output/vggt_mu_map_features/`. The 22-query check was a one-off script, not in the repo.
