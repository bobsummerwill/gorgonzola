#pragma once
#include "selection.h"

/* Keep participating in all wave exchanges and work-group barriers on fault.
 * Check the actual rounded half, since a finite float can overflow to Inf. */
static inline half attention_half(float x, global unsigned int *fault) {
    half h = (half)checked_f32(x, fault);
    return (half)checked_f32((float)h, fault);
}

static inline float attention_score(float score, bool visible, global unsigned int *fault) {
    return visible ? checked_f32(score, fault) : -__FLT_MAX__;
}

static inline float attention_probability(float score, float maximum, bool visible) {
    return visible ? fast_exp(score - maximum) : 0.0f;
}

static inline float attention_sum(float sum, global unsigned int *fault) {
    if (sum > 0.0f && __builtin_isfinite(sum)) return sum;
    __atomic_fetch_or(fault, 1u, __ATOMIC_RELAXED);
    return 1.0f;
}

/* A decode wave is live iff it owns a key. An empty wave contributes no mass. */
static inline float attention_wave_scale(unsigned int wave, unsigned int length,
                                         float maximum, float row_maximum) {
    return wave < length ? fast_exp(maximum - row_maximum) : 0.0f;
}

static inline bool attention_visible(unsigned int query, unsigned int count,
                                     unsigned int position, unsigned int key) {
    return query < count && key <= position;
}
