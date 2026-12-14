#pragma once
#include "entry.h"

static inline float fast_exp(float x) {
    return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}

/* Wave32 reductions shared by decode and batched prefill. */
static inline __attribute__((always_inline)) float wave32_sum(float v) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    for (unsigned int off = 16u; off > 0u; off >>= 1u) {
        int other = __builtin_amdgcn_ds_bpermute((int)((lane ^ off) * 4u), as_int(v));
        v += as_float(other);
    }
    return v;
}

static inline __attribute__((always_inline)) float wave32_max(float v) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    for (unsigned int off = 16u; off > 0u; off >>= 1u) {
        float other = as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ off) * 4u), as_int(v)));
        v = (other > v) ? other : v;
    }
    return v;
}

/* Lanes scan strided inputs. Among equal maxima reduce the original IDs. */
static inline unsigned int wave32_winner(float value, float maximum, unsigned int id) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    unsigned int best = value == maximum ? id : ~0u;
    for (unsigned int off = 16u; off > 0u; off >>= 1u) {
        unsigned int other = (unsigned int)__builtin_amdgcn_ds_bpermute((int)((lane ^ off) * 4u), (int)best);
        if (other < best) best = other;
    }
    return best;
}

static inline float checked_inv_sum(float sum, global unsigned int *fault) {
    if (!(sum > 0.0f) || !__builtin_isfinite(sum)) {
        __atomic_fetch_or(fault, 1u, __ATOMIC_RELAXED);
        return 0.0f;
    }
    return checked_f32(1.0f / sum, fault);
}

static inline __attribute__((always_inline))
void router_topk(global const float *router_logits, global unsigned int *exp_ids,
                 global float *exp_weights, unsigned int n_exp, unsigned int top_k,
                 global unsigned int *fault) {
    unsigned int lane = __builtin_amdgcn_workitem_id_x() & 31u;
    /* Load up to 16 router logits/lane into registers (supports n_exp <= 512, 0 LDS, 0 scratch) */
    float p[16];
    float lmax = -__FLT_MAX__;
    #pragma unroll
    for (unsigned int j = 0; j < 16u; j++) {
        unsigned int idx = lane + j * 32u;
        float v = (idx < n_exp) ? checked_f32(router_logits[idx], fault) : -__FLT_MAX__;
        p[j] = v;
        if (v > lmax) lmax = v;
    }
    float gmax = wave32_max(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (unsigned int j = 0; j < 16u; j++) {
        unsigned int idx = lane + j * 32u;
        float e = (idx < n_exp) ? fast_exp(p[j] - gmax) : 0.0f;
        p[j] = e;
        lsum += e;
    }
    float inv_sum = checked_inv_sum(wave32_sum(lsum), fault);
    #pragma unroll
    for (unsigned int j = 0; j < 16u; j++) {
        /* Padding must never win a tie with underflowed expert probabilities. */
        float prob = p[j] * inv_sum;
        p[j] = lane + j * 32u < n_exp ? checked_f32(prob, fault) : -2.0f;
    }

    /* Parallel wave32 top-K in registers (supports any top_k with 0 scratch) */
    float wsum = 0.0f;
    for (unsigned int k = 0; k < top_k; k++) {
        float lv = -1.0f;
        unsigned int lj = 0u;
        #pragma unroll
        for (unsigned int j = 0; j < 16u; j++) {
            if (p[j] > lv) { lv = p[j]; lj = j; }
        }
        float gv = wave32_max(lv);
        unsigned int my_idx = lane + lj * 32u;
        unsigned int win_idx = wave32_winner(lv, gv, my_idx);
        if (my_idx == win_idx) {
            #pragma unroll
            for (unsigned int j = 0; j < 16u; j++) {
                if (j == lj) p[j] = -2.0f;
            }
        }
        if (lane == 0u) {
            exp_ids[k] = win_idx;
            exp_weights[k] = gv;
        }
        wsum += gv;
    }
    if (lane == 0u) {
        float inv_w = checked_inv_sum(wsum, fault);
        for (unsigned int k = 0; k < top_k; k++) {
            exp_weights[k] = checked_f32(exp_weights[k] * inv_w, fault);
        }
    }
}
