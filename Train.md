
## Prepare to train 

The update we want to make: 
* Salad retrieval.
* Handle day-night extreme environment change.
* Efficient attention and caching.

### 1. [Salad](../SALAD---VGGT-mu-Place-Recognition)

### 2. Day-night 

(1) Check if VGGT-omega could handle large light changes, if could then the VGGT-mu feature is fine, (since it is trained with VGGT-omega supervised).

2026-12-23. Pair `garden_cloudy_20260715_122519_no_light_in_C`, 127 of its 241 benchmarked queries (the Omega run was
stopped early; queries ran in a fixed random order, so they are a random sample). Every query is covered: a map frame
lies within 2 m and 45° of its true pose.

| Method | <0.25 m, 2° | <0.5 m, 5° | <1 m, 10° | Median error | Rotation error >150° |
| --- | ---: | ---: | ---: | ---: | ---: |
| VGGT-Omega, images only | 1.6% (2) | 1.6% (2) | 7.1% (9) | 6.33 m / 117.7° | 39.4% (50) |
| VGGT-μ, images only | 3.9% (5) | 9.4% (12) | 15.0% (19) | 3.43 m / 17.6° | 2.4% (3) |
| VGGT-μ, map poses and focal lengths given | 10.2% (13) | 14.2% (18) | 18.9% (24) | 3.37 m / 56.4° | 3.1% (4) |
| EdgeMap localizer | 4.7% (6) | 4.7% (6) | 4.7% (6) | no pose for most queries | – |

VGGT-Omega is less accurate than VGGT-μ on this pair. 


(2) prepare dataset for fine tune.


### 3. Efficient attention and caching

Possible updates:
* Causal Attention
* Incremental KV caching
* Grouped-query attention
* KV quantization

**Knowledge distillation from a bidirectional teacher**: 
GPT preferred approach. This is the approach used by StreamVGGT.
We retain the original bidirectional model as a teacher and train a causal student.
The teacher can see all images, but the student can only see past and current images.
The student learns to approximate these predictions despite having less information.


However, there is an important **issue** with the output head.
Original VGGT-μ predicts pairwise relative poses:

$$
T_{ij}=h(z_i,z_j)
$$

For causal inference, the natural prediction becomes:

$$
T_{t,j}=h(z_t,z_j), \quad j<t
$$

The current frame estimates its relationship with previous frames.
We should also consider **how to calculate the global scale and pose graph without using future images**.
But we can introduce the causal inference only for the last query frame input (and the optional last query frame input). 
