# Benchmark - VGGT-μ Map Frame Selection

[VGGT-μ](https://github.com/davnords/vggt-mu) localizes a query image together with a few map images of known pose.
Which map images should it get, if a rough pose of the query (the prior) is already known? This page compares nine
ways to pick them, on the same queries, and what the last query's image adds. Script:
`vggt_mu/benchmark_map_selection.py`, strategies: `vggt_mu/map_frame_selection.py`
([PR #20](https://github.com/MapMindAI/EasyDeepVO/pull/20); run date 2026-12-15, GTX 1650 Ti).

![Queries localized within 0.25 m and 2° per selection strategy: office and garden with a map image nearby, office without](images/vggtmu_map_frame_selection.png)

## Summary

- **Take the map images nearest to the prior.** With a map image nearby, `nearest` localizes 61.4% of the queries
  within 0.25 m / 2° (office 99.0%, garden 15.8%). `nearest_spaced` and `retrieval_near` cannot be told apart from
  it, and even random images near the prior are only 1.7 points behind.
- **Choosing by shared map points is worse:** `covisible`, `covisible_spaced`, `coverage` and `surround` are 5–12
  points behind `nearest`.
- **The prior is worth a lot.** Image similarity over the whole map (`retrieval`) is 22 points behind `nearest`.
- **With no map image nearby the order flips:** `coverage` and `surround` reach 21.9%, `nearest` 9.6%. Most of these
  queries fail whatever the choice.
- **No strategy fixes the garden at night.** With 5 map images the median rotation error stays at 55–70° for every
  strategy, worse than the 15° of the prior itself. The last query lowers it (15–59°), but recall stays below 18%.
- **Recommendation: `nearest_spaced`.** It ties with `nearest` on recall, has a lower median error in the office
  (2.8 cm vs 3.6 cm), and does better when no map image is nearby (15.2% vs 9.6%).
- **Swapping the fifth map image for the last query's image (no pose) makes little difference:** `nearest_spaced` goes
  from 60.8% to 62.3%, within the noise. It does not change which strategies are best.
- **One additional image changes little.** A sixth map image is worth at most 3 points. The last query's image without
  its pose adds 4–5 points when no map image is nearby. Giving it the pose just estimated for it costs 7–12 points in the
  garden: see [below](#one-additional-image-map-image-or-last-query).

Only one prior error (1 m / 15°) was tested, and only 4 to 6 map images. A larger prior error could change the order.

## Setup

- **Model:** the full model in PyTorch fp32, 224×256 input, 12 loop steps, with the map images' poses and all focal
  lengths given, as in [VGGT-μ Localization](Benchmark---VGGT-mu-Localization#with-map-poses-and-focal-lengths).
- **Map images per query:** 5 for every strategy, plus the query itself. The rows named *4 + last query* replace
  the fifth with the last query's image, given without a pose: the most recent one at least 0.5 m or 15° away. A sixth
  image is tested in [One additional image](#one-additional-image-map-image-or-last-query). Map
  images are picked from the whole map: 1043 images in office map A, 3492 in office map B, 1300 in the garden map.
- **Prior:** the ground-truth pose moved by exactly 1 m horizontally, in a random direction, and turned by 15° in yaw.
  It only picks the map images; the model never gets it.
- **Data:** every 5th query of seven query/map pairs, 711 queries: three laps of an indoor office against two office
  maps (A and B), and a garden at night against a daytime map. Map poses come from COLMAP, query ground truth from
  merging the query session into the map. The garden's ground truth is uncertain on some frames.
- **Map image nearby:** one within 2 m and 45° of the query's true pose. 533 queries have one; the other 178, all in
  the office, are scored apart.

The references get no prior, so they are not a like-for-like comparison:

- **Localizer:** the feature-matching + PnP localizer. When it fails, the query counts as a miss.
- **VGGT-μ, localizer's map images:** VGGT-μ on the map images (at most 8) that the localizer's own retrieval returned.

## Strategies

| Strategy | Picks |
| --- | --- |
| `random` | random images within 3 m and 60° of the prior (the control) |
| `nearest` | smallest distance to the prior, 30° counting as 1 m |
| `nearest_spaced` | the same, skipping images within 0.5 m and 15° of one already picked |
| `covisible` | most map points that the prior view should also see, from a similar direction and distance |
| `covisible_spaced` | the same, with the spacing of `nearest_spaced` |
| `coverage` | one by one, the image that adds most to the coverage of those points |
| `surround` | the most covisible image, then the ones farthest apart that still share enough points: wide baselines |
| `retrieval_near` | most similar image (DINOv3 class token) within 3 m and 60° of the prior, spaced |
| `retrieval` | most similar image in the whole map, spaced; uses no prior |

The four strategies based on shared map points (`covisible`, `covisible_spaced`, `coverage`, `surround`) use every COLMAP
point the prior view should see within 20 m, not a fixed number. The model never gets the points.

### How retrieval works

`retrieval` and `retrieval_near` compare one descriptor per image, from VGGT-μ's own encoder; there is no separate
retrieval model.

1. **Descriptor:** the class token of VGGT-μ's DINOv3 encoder on the 224×256 image, scaled to unit length.
2. **Score:** cosine similarity between the query and every map image, by brute force.
3. **Pick 5:** from the most similar down, skipping images within 0.5 m and 15° of one already picked. If fewer than 5
   are left, the skipped ones fill up.

`retrieval` searches the whole map, `retrieval_near` only the images within 3 m and 60° of the prior. Nothing checks
the retrieved images geometrically, and the class token is a general-purpose descriptor, not trained for place
recognition, so a dedicated retrieval model might do better without a prior. The localizer's map images come from its
own, separate retrieval (2–8 per query).

## Map image nearby (533 queries)

The difference to `nearest` is in points of recall within 0.25 m / 2°, with a 95% interval from resampling blocks of
consecutive queries.

| | < 0.25 m, 2° | vs `nearest` | < 0.5 m, 5° | < 1 m, 10° | Median error, office | Median error, garden |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nearest_spaced`, 4 + last query | **62.3%** | +0.9 [−0.5, +2.5] | 64.7% | 69.4% | 0.029 m / 0.26° | 1.033 m / 37.2° |
| `nearest` | 61.4% | – | 64.5% | 68.7% | 0.036 m / 0.30° | **0.838 m** / 70.1° |
| `nearest_spaced` | 60.8% | −0.6 [−2.2, +1.3] | 64.7% | 69.2% | 0.028 m / 0.27° | 0.952 m / 68.6° |
| `retrieval_near`, 4 + last query | 60.6% | −0.8 [−2.9, +1.2] | 64.4% | 67.2% | 0.030 m / 0.22° | 1.457 m / 52.2° |
| `nearest`, 4 + last query | 60.4% | −0.9 [−3.1, +1.1] | **66.4%** | **71.5%** | 0.045 m / 0.31° | 0.861 m / **15.4°** |
| `random`, 4 + last query | 60.2% | −1.1 [−3.7, +0.8] | 64.4% | 68.9% | 0.041 m / 0.31° | 1.495 m / 28.2° |
| `retrieval_near` | 59.8% | −1.5 [−3.7, +0.2] | 64.2% | 66.6% | 0.030 m / 0.23° | 1.462 m / 69.6° |
| `random` | 59.7% | −1.7 [−3.0, −0.6] | 61.9% | 66.0% | 0.038 m / 0.30° | 1.543 m / 57.3° |
| `surround` | 55.9% | −5.4 [−7.9, −3.1] | 58.7% | 61.0% | 0.056 m / 0.33° | 2.042 m / 62.0° |
| `covisible_spaced` | 55.0% | −6.4 [−9.8, −3.4] | 59.7% | 64.0% | 0.050 m / 0.28° | 1.126 m / 68.4° |
| `coverage` | 54.2% | −7.1 [−10.6, −4.0] | 59.1% | 63.6% | 0.052 m / 0.29° | 1.225 m / 56.3° |
| `surround`, 4 + last query | 53.8% | −7.5 [−10.7, −4.7] | 59.3% | 63.2% | 0.057 m / 0.33° | 2.215 m / 42.6° |
| `covisible_spaced`, 4 + last query | 53.7% | −7.7 [−11.3, −4.5] | 59.5% | 63.8% | 0.053 m / 0.28° | 1.334 m / 42.9° |
| `coverage`, 4 + last query | 52.9% | −8.4 [−11.7, −5.6] | 59.3% | 64.9% | 0.053 m / 0.29° | 1.298 m / 29.6° |
| `covisible` | 49.5% | −11.8 [−15.9, −8.2] | 58.3% | 63.8% | 0.074 m / 0.34° | 0.934 m / 69.9° |
| `covisible`, 4 + last query | 48.8% | −12.6 [−16.8, −8.8] | 58.3% | 63.6% | 0.075 m / 0.34° | 1.070 m / 23.7° |
| `retrieval`, 4 + last query | 40.0% | −21.4 [−27.3, −15.5] | 46.5% | 52.2% | 0.089 m / 0.30° | 6.443 m / 58.8° |
| `retrieval` | 39.2% | −22.1 [−27.8, −16.7] | 46.3% | 51.2% | 0.088 m / 0.32° | 6.583 m / 54.9° |
| VGGT-μ, localizer's map images | 47.1% | −14.3 [−18.5, −10.2] | 52.0% | 55.3% | 0.042 m / 0.23° | 4.785 m / 56.6° |
| Localizer | 50.8% | −10.5 [−15.2, −6.4] | 51.0% | 51.0% | **0.022 m / 0.20°** | – |

The localizer fails on more than half of the garden queries, so it has no median error there.

Against the same strategy with 5 map images, the last query makes no clear difference for `nearest_spaced` (+1.5
[−0.4, +3.3] points), `retrieval_near` (+0.8 [−0.9, +2.6]), `random` (+0.6) and `retrieval` (+0.8). In the office it
costs 2–3 points with `nearest` and the four strategies based on shared map points. For the three best strategies, 4 map
images without the last query already do as well as 5 (`nearest_spaced`: 61.9%), so the fifth image hardly matters.

Recall within 0.25 m / 2° per pair:

| | Office lap 2, map A | Office lap 2, map B | Office lap 3, map B | Office lap 5, map A | Office lap 5, map B | Garden night |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Queries | 12 | 111 | 63 | 50 | 56 | 241 |
| `nearest_spaced`, 4 + last query | 83.3% | **100.0%** | 98.4% | **100.0%** | **100.0%** | **17.8%** |
| `nearest` | 83.3% | **100.0%** | 98.4% | **100.0%** | **100.0%** | 15.8% |
| `nearest_spaced` | **91.7%** | 99.1% | 98.4% | **100.0%** | **100.0%** | 14.5% |
| `retrieval_near`, 4 + last query | 83.3% | 99.1% | **100.0%** | **100.0%** | **100.0%** | 14.1% |
| `nearest`, 4 + last query | 83.3% | 97.3% | 98.4% | 98.0% | 92.9% | 17.0% |
| `random`, 4 + last query | 83.3% | 98.2% | 98.4% | **100.0%** | **100.0%** | 14.1% |
| `retrieval_near` | 83.3% | **100.0%** | **100.0%** | **100.0%** | **100.0%** | 12.0% |
| `random` | 83.3% | 99.1% | 98.4% | **100.0%** | **100.0%** | 12.4% |
| `surround` | 41.7% | 92.8% | 92.1% | **100.0%** | **100.0%** | 10.8% |
| `covisible_spaced` | 16.7% | 91.0% | 95.2% | **100.0%** | 96.4% | 10.8% |
| `coverage` | 25.0% | 90.1% | 98.4% | 96.0% | **100.0%** | 8.3% |
| `surround`, 4 + last query | 41.7% | 87.4% | 92.1% | **100.0%** | 98.2% | 9.1% |
| `covisible_spaced`, 4 + last query | 8.3% | 86.5% | 90.5% | 98.0% | 96.4% | 12.0% |
| `coverage`, 4 + last query | 16.7% | 87.4% | 95.2% | 94.0% | 96.4% | 9.1% |
| `covisible` | 16.7% | 78.4% | 84.1% | 92.0% | 89.3% | 10.8% |
| `covisible`, 4 + last query | 16.7% | 77.5% | 82.5% | 84.0% | 83.9% | 12.9% |
| `retrieval`, 4 + last query | 25.0% | 67.6% | 69.8% | 78.0% | 55.4% | 8.7% |
| `retrieval` | 25.0% | 67.6% | 79.4% | 74.0% | 55.4% | 5.4% |
| VGGT-μ, localizer's map images | 33.3% | 80.2% | 85.7% | 80.0% | 91.1% | 5.4% |
| Localizer | 16.7% | 87.4% | 98.4% | 92.0% | 96.4% | 4.1% |

Lap 3 on map A has no query with a map image nearby.

## No map image nearby (178 queries)

Mostly laps 2 and 3 on map A, which they cross in the opposite direction.

| | < 0.25 m, 2° | < 0.5 m, 5° | < 1 m, 10° |
| --- | ---: | ---: | ---: |
| `surround`, 4 + last query | **22.5%** | 28.1% | 30.9% |
| `coverage` | 21.9% | 28.1% | 30.3% |
| `surround` | 21.9% | 27.5% | 28.1% |
| `covisible_spaced`, 4 + last query | 21.3% | **29.2%** | 29.8% |
| `covisible_spaced` | 20.2% | 27.0% | 27.5% |
| `coverage`, 4 + last query | 19.1% | **29.2%** | 30.9% |
| `retrieval_near`, 4 + last query | 19.1% | 24.2% | 28.1% |
| `nearest_spaced`, 4 + last query | 18.5% | 24.7% | 28.7% |
| `nearest_spaced` | 15.2% | 21.9% | 26.4% |
| `retrieval_near` | 14.6% | 21.9% | 27.0% |
| `covisible`, 4 + last query | 13.5% | 19.1% | 24.7% |
| `nearest`, 4 + last query | 12.9% | 20.2% | 24.2% |
| `covisible` | 11.8% | 24.2% | 29.8% |
| `retrieval` | 11.8% | 18.0% | 25.8% |
| `random`, 4 + last query | 11.2% | 20.8% | 24.2% |
| `retrieval`, 4 + last query | 11.2% | 16.3% | 24.2% |
| `random` | 10.7% | 16.3% | 22.5% |
| `nearest` | 9.6% | 15.7% | 22.5% |
| VGGT-μ, localizer's map images | 12.9% | 24.2% | **31.5%** |
| Localizer | 1.7% | 2.2% | 2.2% |

Replacing the fifth map image with the last query adds 3–5 points to `nearest`, `nearest_spaced` and `retrieval_near`
and changes the others by −3 to +2, none of it clearly more than noise (`retrieval_near`: +4.5 [−0.7, +10.2]).

## One additional image: map image or last query

The three best strategies again, on the same 711 queries, with one more image next to the 5 map images:

- **6 map images:** the strategy picks one more.
- **5 + last query, no pose:** the last query's image, with its focal length but without a pose.
- **5 + last query, estimated pose:** the same image, with the pose VGGT-μ just estimated for it in this same setup given
  as known. Every query of the session is localized in order, so errors can carry over.

The last query is the most recent one at least 0.5 m or 15° away, so that the two images are not nearly the same:
typically 2 images back in the office and 3 in the garden, about 0.7 m. That distance is measured on the ground truth,
standing in for odometry.

![Queries localized within 0.25 m and 2° with one additional image, for three strategies: office and garden with a map image nearby, office without](images/vggtmu_map_frame_selection_last_query.png)

Change in recall within 0.25 m / 2° against 5 map images, in points, with a 95% interval from resampling blocks of
consecutive queries:

| | | Office, map image nearby (292) | Garden night (241) | Office, no map image nearby (178) |
| --- | --- | ---: | ---: | ---: |
| 6 map images | `nearest` | 0.0 | −1.7 [−5.2, +1.2] | 0.0 [−1.6, +1.7] |
| | `nearest_spaced` | +0.7 [0.0, +1.7] | 0.0 [−2.2, +2.4] | +2.2 [−0.6, +5.8] |
| | `retrieval_near` | 0.0 | +2.9 [0.0, +6.6] | +2.8 [−0.5, +6.6] |
| 5 + last query, no pose | `nearest` | −1.0 [−2.7, 0.0] | +1.7 [−1.6, +4.8] | **+4.5 [+1.0, +9.8]** |
| | `nearest_spaced` | 0.0 | +2.5 [−0.8, +6.0] | +3.9 [0.0, +8.6] |
| | `retrieval_near` | 0.0 | −0.4 [−3.7, +3.0] | **+5.1 [+1.2, +9.8]** |
| 5 + last query, estimated pose | `nearest` | −0.3 [−1.6, +0.7] | **−12.0 [−19.0, −6.0]** | +3.9 [0.0, +8.3] |
| | `nearest_spaced` | 0.0 [−1.5, +1.3] | **−7.1 [−12.9, −1.7]** | −1.7 [−7.2, +3.8] |
| | `retrieval_near` | −0.7 [−2.3, 0.0] | **−6.6 [−12.9, −0.4]** | −1.7 [−5.9, +2.5] |

Bold: the interval excludes zero.

- **Office, map image nearby:** nothing to gain, 5 map images already localize 99%.
- **Last query without its pose** is the safest use of an additional image: no clear loss anywhere, and 4–5 points more
  when no map image is nearby.
- **Last query with its estimated pose** is only as good as that estimate. The model takes the pose as exact, so a wrong
  one drags the next query along. In the garden, where the result 5 queries earlier was off by more than 0.5 m or 5°,
  this setup localizes 1–4% of the queries, 5 map images alone 11–13%. Passing the pose on only when it is trusted
  (by the model's confidence, for example) was not tested.

## Reproduce

```bash
export PYTHONPATH=/path/to/vggt-mu/src
python vggt_mu/benchmark_map_selection.py --data-root /path/to/map_selection_data
```

The rows with the last query and the additional-image comparison, into their own folder:

```bash
output="--output-dir output/vggt_mu_map_selection_previous_query"
best="--strategies nearest nearest_spaced retrieval_near $output"
python vggt_mu/benchmark_map_selection.py $output --counts 4 --previous-query image
python vggt_mu/benchmark_map_selection.py $best --counts 5 --previous-query image pose
python vggt_mu/benchmark_map_selection.py $best --counts 6
```

Every run writes `results.csv` (picked map images, pose and errors per query and strategy) and `summary.md` to
its output folder, `output/vggt_mu_map_selection/` by default. The dataset layout is in the script's docstring.
