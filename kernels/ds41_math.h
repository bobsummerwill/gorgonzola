/*
 * DeepSeek-V4.1 scalar math shared verbatim by the CPU reference
 * (src/ds41_cpu.c) and the gfx1151 kernels (kernels/ds41_ops.cl).
 * Ground truth: llama.cpp deepseek4/deepseek41 graphs (build_hc_mixes,
 * build_hc_sinkhorn, build_engram, build_moe_ffn) — see README.
 */
#pragma once
#include "ds41_quant.h"

#ifdef __OPENCL_C_VERSION__
#define DS41_EXP(x)  __builtin_expf(x)
#define DS41_SQRT(x) __builtin_sqrtf(x)
#define DS41_FABS(x) __builtin_fabsf(x)
#else
#include <math.h>
#define DS41_EXP(x)  expf(x)
#define DS41_SQRT(x) sqrtf(x)
#define DS41_FABS(x) fabsf(x)
#endif

#define DS41_HC        4    /* hyper-connection copies (asserted by the loader) */
#define DS41_HC_MIX    24   /* (2 + HC) * HC */
#define DS41_ROPE_MAX  32   /* n_rot / 2 frequency pairs */

/* llama.cpp expert_gating_func ids */
enum { DS41_GATING_SOFTMAX = 1, DS41_GATING_SIGMOID = 2, DS41_GATING_SOFTMAX_WEIGHT = 3,
       DS41_GATING_SQRT_SOFTPLUS = 4 };

GQ_INLINE float ds41_sigmoid(float x) { return 1.0f / (1.0f + DS41_EXP(-x)); }

/* ggml op_softplus. Many selected experts have exp(x) below one ulp at 1. */
GQ_INLINE float ds41_softplus(float x) {
    if (x > 20.0f) return x;
    float y = DS41_EXP(x);
#ifdef __OPENCL_C_VERSION__
    /* -nogpulib has no log1pf. Recover the rounding error of 1+y. */
    float u = 1.0f + y;
    return __builtin_logf(u) + (y - (u - 1.0f)) / u;
#else
    return log1pf(y);
#endif
}

/* Router score of one expert logit (selection adds exp_probs_b afterwards). */
GQ_INLINE float ds41_gate_score(float logit, gq_u32 func) {
    return func == DS41_GATING_SQRT_SOFTPLUS ? DS41_SQRT(ds41_softplus(logit)) : ds41_sigmoid(logit);
}

/* build_moe_ffn uses an additive epsilon for deepseek41, even for tiny sums.
 * Bias affects only the ids. Apply the optional scale after division. */
GQ_INLINE float ds41_route_weight(float score, float sum, gq_u32 norm, gq_u32 k, float scale) {
    if (norm && k > 1u) score /= sum + 1e-20f;
    return scale != 0.0f ? score * scale : score;
}

/* SwiGLU with DeepSeek-V4 clamp: silu(min(g, c)) * clamp(u, -c, c). */
GQ_INLINE float ds41_swiglu(float g, float u, float clamp) {
    if (clamp > 1e-6f) {
        g = g < clamp ? g : clamp;
        u = u < -clamp ? -clamp : (u > clamp ? clamp : u);
    }
    return g / (1.0f + DS41_EXP(-g)) * u;
}

/* Engram gate: sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)), sign(0) = +1. */
GQ_INLINE float ds41_engram_gate(float dot) {
    float a = DS41_FABS(dot);
    float mag = DS41_SQRT(a > 1e-6f ? a : 1e-6f);
    return ds41_sigmoid(dot < 0.0f ? -mag : mag);
}

/* Order-preserving float -> uint key (larger float => larger key). */
GQ_INLINE gq_u32 ds41_fkey(float f) {
    if (f == 0.0f) return 0x80000000u; /* -0 and +0 tie */
#ifdef __OPENCL_C_VERSION__
    gq_u32 u = as_uint(f);
#else
    gq_u32 u;
    memcpy(&u, &f, 4);
#endif
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/*
 * mHC mixing coefficients from the 24 raw mixes (already multiplied by the
 * RMS-normalised flattened stream):
 *   out[0..3]   pre  = sigmoid(mix*scale[0] + base) + eps
 *   out[4..7]   post = 2 * sigmoid(mix*scale[1] + base)
 *   out[8..23]  comb[dst + 4*src] = Sinkhorn(mix*scale[2] + base)
 * Sinkhorn: softmax over dst for each src, + eps, column normalisation, then
 * (iters - 1) x (row normalisation, column normalisation), each sum + eps.
 */
GQ_INLINE void ds41_hc_finish(const float mix[DS41_HC_MIX], const float scale[3],
                              const float base[DS41_HC_MIX], float eps, gq_u32 iters,
                              float out[DS41_HC_MIX]) {
    GQ_UNROLL for (gq_u32 i = 0; i < 4; ++i) {
        out[i] = ds41_sigmoid(mix[i] * scale[0] + base[i]) + eps;
        out[4 + i] = 2.0f * ds41_sigmoid(mix[4 + i] * scale[1] + base[4 + i]);
    }
    float c[16];
    GQ_UNROLL for (gq_u32 i = 0; i < 16; ++i) c[i] = mix[8 + i] * scale[2] + base[8 + i];
    /* softmax over dst (ggml row = ne0 = dst) for each src */
    GQ_UNROLL for (gq_u32 src = 0; src < 4; ++src) {
        float m = c[4 * src];
        GQ_UNROLL for (gq_u32 d = 1; d < 4; ++d) m = c[4 * src + d] > m ? c[4 * src + d] : m;
        float sum = 0.0f;
        GQ_UNROLL for (gq_u32 d = 0; d < 4; ++d) {
            c[4 * src + d] = DS41_EXP(c[4 * src + d] - m);
            sum += c[4 * src + d];
        }
        float inv = 1.0f / sum;
        GQ_UNROLL for (gq_u32 d = 0; d < 4; ++d) c[4 * src + d] = c[4 * src + d] * inv + eps;
    }
    for (gq_u32 it = 0; it < iters; ++it) {
        if (it) { /* rows: sum over dst for each src */
            GQ_UNROLL for (gq_u32 src = 0; src < 4; ++src) {
                float s = c[4 * src] + c[4 * src + 1] + c[4 * src + 2] + c[4 * src + 3] + eps;
                GQ_UNROLL for (gq_u32 d = 0; d < 4; ++d) c[4 * src + d] = c[4 * src + d] / s;
            }
        }
        /* columns: sum over src for each dst */
        GQ_UNROLL for (gq_u32 d = 0; d < 4; ++d) {
            float s = c[d] + c[4 + d] + c[8 + d] + c[12 + d] + eps;
            GQ_UNROLL for (gq_u32 src = 0; src < 4; ++src) c[4 * src + d] = c[4 * src + d] / s;
        }
    }
    GQ_UNROLL for (gq_u32 i = 0; i < 16; ++i) out[8 + i] = c[i];
}

/* Rotate one (x0, x1) pair: forward (inverse = 0) or rope_ext_back (inverse = 1). */
GQ_INLINE void ds41_rope_pair(float *x0, float *x1, float c, float s, gq_u32 inverse) {
    if (inverse) s = -s;
    float a = *x0, b = *x1;
    *x0 = a * c - b * s;
    *x1 = a * s + b * c;
}
