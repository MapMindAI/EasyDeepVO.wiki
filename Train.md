
## Prepare to train 

The update we want to make: 
* Salad retrieval.
* Handle day-night extreme environment change.
* Efficient attention and caching.

### 1. [Salad](../SALAD---VGGT-mu-Place-Recognition)

### 2. Day-night 

(1) Check if VGGT omega could handle large light changes, if could then the VGGT mu feature is fine.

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
