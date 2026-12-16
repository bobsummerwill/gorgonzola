#pragma once

/* Shared by the TP kernels and the CPU parity test. Unsigned subtraction
 * rejects IDs below first as well as those beyond the end of the shard. */
static inline unsigned int tp_expert(unsigned int id, unsigned int first, unsigned int count) {
    unsigned int e = id - first;
    return e < count ? e : ~0u;
}

/* Grouped GEMM writes only local slots. Remote slots may contain stale NaNs:
 * even multiplying them by zero would contaminate the reduction. */
static inline float tp_combine(global const float *down, global const unsigned int *ids,
                               global const float *weights, global const float *shared,
                               global const float *gate, unsigned int D, unsigned int top_k,
                               unsigned int first, unsigned int count, unsigned int t, unsigned int i) {
    unsigned long row = (unsigned long)t * D + i;
    float sum = first == 0 ? gate[t] * shared[row] : 0.0f;
    for (unsigned int k = 0; k < top_k; ++k) {
        unsigned long s = (unsigned long)t * top_k + k;
        if (tp_expert(ids[s], first, count) != ~0u)
            sum = fma(weights[s], down[s * D + i], sum);
    }
    return sum;
}
