/*
 * GGML block decoders shared verbatim by the host C11 code and the gfx1151
 * OpenCL-C kernels (DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS weight types).
 *
 * Every weight stays in its native GGML block layout in KFD GTT. Decoding
 * works on "chunks" of 32 consecutive weights of one row: a Q8_0 block, or
 * one eighth of a 256-weight K/IQ super-block. Each decoder expands a chunk
 * through GQ_EMIT(j, value) with the exact GGML expression order, so the
 * host dequantizer is bit-exact with ggml-quants.c dequantize_row_*() and
 * the GPU dot product evaluates the very same per-weight values.
 *
 * IQ lookup grids live in one small read-only table buffer (gq_tab, built by
 * src/quant.c from src/quant_tables.h) that kernels receive by address, so the
 * code objects need no relocations and no private/scratch memory.
 */
#pragma once

#ifdef __OPENCL_C_VERSION__
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
typedef uchar  gq_u8;
typedef char   gq_i8;
typedef ushort gq_u16;
typedef uint   gq_u32;
typedef ulong  gq_u64;
#define GQ_G global
#define GQ_INLINE static inline __attribute__((always_inline))
GQ_INLINE float gq_h2f(gq_u16 h) { return (float)as_half(h); }
GQ_INLINE float gq_bf2f(gq_u16 b) { return as_float((uint)b << 16); }
GQ_INLINE gq_u16 gq_ld16(const GQ_G gq_u8 *p) { return *(const GQ_G gq_u16 *)p; }
GQ_INLINE float gq_ldf(const GQ_G gq_u8 *p) { return *(const GQ_G float *)p; }
#else
#include <stdint.h>
#include <string.h>
typedef uint8_t  gq_u8;
typedef int8_t   gq_i8;
typedef uint16_t gq_u16;
typedef uint32_t gq_u32;
typedef uint64_t gq_u64;
#define GQ_G
#define GQ_INLINE static inline
/* IEEE binary16 -> binary32, exact for normals, subnormals, Inf and NaN. */
GQ_INLINE float gq_h2f(gq_u16 h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, man = h & 0x3ffu, bits;
    if (exp == 0x1fu) bits = sign | 0x7f800000u | (man << 13);
    else if (exp) bits = sign | ((exp + 112u) << 23) | (man << 13);
    else if (!man) bits = sign;
    else {
        int e = -1;
        do { ++e; man <<= 1; } while (!(man & 0x400u));
        bits = sign | ((uint32_t)(112 - e) << 23) | ((man & 0x3ffu) << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
GQ_INLINE float gq_bf2f(gq_u16 b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
GQ_INLINE gq_u16 gq_ld16(const gq_u8 *p) { gq_u16 v; memcpy(&v, p, 2); return v; }
GQ_INLINE float gq_ldf(const gq_u8 *p) { float v; memcpy(&v, p, 4); return v; }
#endif

/* GGML type ids (ggml.h). Only these are accepted anywhere in the engine. */
enum {
    GQ_F32 = 0, GQ_F16 = 1, GQ_Q8_0 = 8, GQ_Q2_K = 10, GQ_Q5_K = 13, GQ_Q6_K = 14,
    GQ_IQ2_XXS = 16, GQ_IQ2_XS = 17, GQ_IQ3_XXS = 18, GQ_IQ1_S = 19, GQ_IQ2_S = 22, GQ_BF16 = 30
};

/* Block byte sizes (ggml-common.h static_asserts). */
enum {
    GQ_Q8_0_BYTES = 34, GQ_Q2_K_BYTES = 84, GQ_Q5_K_BYTES = 176, GQ_Q6_K_BYTES = 210,
    GQ_IQ2_XXS_BYTES = 66, GQ_IQ2_XS_BYTES = 74, GQ_IQ2_S_BYTES = 82, GQ_IQ3_XXS_BYTES = 98,
    GQ_IQ1_S_BYTES = 50
};

/* Table buffer layout in bytes. Grids keep GGML's little-endian byte order. */
enum {
    GQ_TAB_IQ2XXS = 0,       /* 256  x u64 */
    GQ_TAB_IQ2XS  = 2048,    /* 512  x u64 */
    GQ_TAB_IQ2S   = 6144,    /* 1024 x u64 */
    GQ_TAB_IQ3XXS = 14336,   /* 256  x u32 */
    GQ_TAB_IQ1S   = 15360,   /* 2048 x u64 */
    GQ_TAB_KSIGNS = 31744,   /* 128  x u8  */
    GQ_TAB_BYTES  = 31872
};

/* Byte j (0..7) of 64-bit grid entry idx at byte offset off. */
GQ_INLINE gq_u32 gq_grid8(const GQ_G gq_u32 *tab, gq_u32 off, gq_u32 idx, gq_u32 j) {
    gq_u32 w = tab[off / 4u + idx * 2u + (j >> 2)];
    return (w >> (8u * (j & 3u))) & 0xffu;
}
GQ_INLINE gq_u32 gq_grid4(const GQ_G gq_u32 *tab, gq_u32 off, gq_u32 idx, gq_u32 j) {
    return (tab[off / 4u + idx] >> (8u * j)) & 0xffu;
}
GQ_INLINE gq_u32 gq_ksigns(const GQ_G gq_u32 *tab, gq_u32 i) {
    return (tab[GQ_TAB_KSIGNS / 4u + (i >> 2)] >> (8u * (i & 3u))) & 0xffu;
}
GQ_INLINE float gq_sign(gq_u32 signs, gq_u32 j) { return (signs >> j) & 1u ? -1.f : 1.f; }

GQ_INLINE void gq_scale_min_k4(gq_u32 j, const GQ_G gq_u8 *q, gq_u32 *d, gq_u32 *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (q[j + 4] & 0xFu) | ((gq_u32)(q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((gq_u32)(q[j] >> 6) << 4);
    }
}

#define GQ_UNROLL _Pragma("GCC unroll 32")

/* ---- Chunk bodies. blk = super-block (or Q8_0 block), s = chunk 0..7. ---- */

#define GQ_BODY_Q8_0(EMIT) {                                                   \
    const float d_ = gq_h2f(gq_ld16(blk));                                     \
    GQ_UNROLL for (gq_u32 j = 0; j < 32; ++j)                                  \
        EMIT(j, (float)(gq_i8)blk[2 + j] * d_);                                \
}

#define GQ_BODY_BF16(EMIT) {                                                   \
    GQ_UNROLL for (gq_u32 j = 0; j < 32; ++j) EMIT(j, gq_bf2f(gq_ld16(blk + 2 * j))); \
}

#define GQ_BODY_F32(EMIT) {                                                    \
    GQ_UNROLL for (gq_u32 j = 0; j < 32; ++j) EMIT(j, gq_ldf(blk + 4 * j));    \
}

#define GQ_BODY_Q2_K(EMIT) {                                                   \
    const float d_ = gq_h2f(gq_ld16(blk + 80)), m_ = gq_h2f(gq_ld16(blk + 82)); \
    const gq_u32 n_ = s >> 2, sh_ = 2u * (s & 3u);                             \
    const GQ_G gq_u8 *q_ = blk + 16 + 32u * n_;                                \
    GQ_UNROLL for (gq_u32 h = 0; h < 2; ++h) {                                 \
        const gq_u32 sc_ = blk[8u * n_ + 2u * (s & 3u) + h];                   \
        const float dl_ = d_ * (float)(sc_ & 0xFu), ml_ = m_ * (float)(sc_ >> 4); \
        GQ_UNROLL for (gq_u32 l = 0; l < 16; ++l)                              \
            EMIT(16u * h + l, dl_ * (float)((q_[16u * h + l] >> sh_) & 3u) - ml_); \
    }                                                                          \
}

#define GQ_BODY_Q5_K(EMIT) {                                                   \
    const float d_ = gq_h2f(gq_ld16(blk)), m_ = gq_h2f(gq_ld16(blk + 2));      \
    const gq_u32 j64_ = s >> 1, hi_ = s & 1u;                                  \
    gq_u32 sc_, mn_;                                                           \
    gq_scale_min_k4(2u * j64_ + hi_, blk + 4, &sc_, &mn_);                     \
    const float dd_ = d_ * (float)sc_, mm_ = m_ * (float)mn_;                  \
    const gq_u32 mask_ = 1u << (2u * j64_ + hi_);                              \
    const GQ_G gq_u8 *ql_ = blk + 48 + 32u * j64_, *qh_ = blk + 16;            \
    GQ_UNROLL for (gq_u32 l = 0; l < 32; ++l) {                                \
        const gq_u32 q_ = (hi_ ? (ql_[l] >> 4) : (ql_[l] & 0xFu)) + ((qh_[l] & mask_) ? 16u : 0u); \
        EMIT(l, dd_ * (float)q_ - mm_);                                        \
    }                                                                          \
}

#define GQ_BODY_Q6_K(EMIT) {                                                   \
    const float d_ = gq_h2f(gq_ld16(blk + 208));                               \
    const gq_u32 n_ = s >> 2, qt_ = s & 3u;                                    \
    const GQ_G gq_u8 *ql_ = blk + 64u * n_ + ((qt_ & 1u) ? 32u : 0u);          \
    const GQ_G gq_u8 *qh_ = blk + 128 + 32u * n_;                              \
    const GQ_G gq_u8 *sc_ = blk + 192 + 8u * n_ + 2u * qt_;                    \
    GQ_UNROLL for (gq_u32 l = 0; l < 32; ++l) {                                \
        const gq_u32 lo_ = (qt_ & 2u) ? (ql_[l] >> 4) : (ql_[l] & 0xFu);        \
        const int q_ = (int)(lo_ | (((qh_[l] >> (2u * qt_)) & 3u) << 4)) - 32;  \
        EMIT(l, d_ * (float)(gq_i8)sc_[l / 16u] * (float)q_);                  \
    }                                                                          \
}

#define GQ_BODY_IQ2_XXS(EMIT) {                                                \
    const float d_ = gq_h2f(gq_ld16(blk));                                     \
    const GQ_G gq_u8 *q_ = blk + 2 + 8u * s;                                   \
    const gq_u32 a0_ = (gq_u32)gq_ld16(q_) | ((gq_u32)gq_ld16(q_ + 2) << 16);   \
    const gq_u32 a1_ = (gq_u32)gq_ld16(q_ + 4) | ((gq_u32)gq_ld16(q_ + 6) << 16); \
    const float db_ = d_ * (0.5f + (float)(a1_ >> 28)) * 0.25f;                \
    GQ_UNROLL for (gq_u32 l = 0; l < 4; ++l) {                                 \
        const gq_u32 g_ = (a0_ >> (8u * l)) & 0xffu;                           \
        const gq_u32 sg_ = gq_ksigns(tab, (a1_ >> (7u * l)) & 127u);           \
        GQ_UNROLL for (gq_u32 j = 0; j < 8; ++j)                               \
            EMIT(8u * l + j, db_ * (float)gq_grid8(tab, GQ_TAB_IQ2XXS, g_, j) * gq_sign(sg_, j)); \
    }                                                                          \
}

#define GQ_BODY_IQ2_XS(EMIT) {                                                 \
    const float d_ = gq_h2f(gq_ld16(blk));                                     \
    const gq_u32 sc_ = blk[66 + s];                                            \
    const float db0_ = d_ * (0.5f + (float)(sc_ & 0xFu)) * 0.25f;              \
    const float db1_ = d_ * (0.5f + (float)(sc_ >> 4)) * 0.25f;                \
    GQ_UNROLL for (gq_u32 l = 0; l < 4; ++l) {                                 \
        const gq_u32 q_ = gq_ld16(blk + 2 + 8u * s + 2u * l);                  \
        const gq_u32 sg_ = gq_ksigns(tab, q_ >> 9);                            \
        const float dl_ = l < 2 ? db0_ : db1_;                                 \
        GQ_UNROLL for (gq_u32 j = 0; j < 8; ++j)                               \
            EMIT(8u * l + j, dl_ * (float)gq_grid8(tab, GQ_TAB_IQ2XS, q_ & 511u, j) * gq_sign(sg_, j)); \
    }                                                                          \
}

#define GQ_BODY_IQ2_S(EMIT) {                                                  \
    const float d_ = gq_h2f(gq_ld16(blk));                                     \
    const gq_u32 sc_ = blk[74 + s], qh_ = blk[66 + s];                         \
    const float db0_ = d_ * (0.5f + (float)(sc_ & 0xFu)) * 0.25f;              \
    const float db1_ = d_ * (0.5f + (float)(sc_ >> 4)) * 0.25f;                \
    GQ_UNROLL for (gq_u32 l = 0; l < 4; ++l) {                                 \
        const gq_u32 g_ = blk[2 + 4u * s + l] | ((qh_ << (8u - 2u * l)) & 0x300u); \
        const gq_u32 sg_ = blk[34 + 4u * s + l];                               \
        const float dl_ = l < 2 ? db0_ : db1_;                                 \
        GQ_UNROLL for (gq_u32 j = 0; j < 8; ++j)                               \
            EMIT(8u * l + j, dl_ * (float)gq_grid8(tab, GQ_TAB_IQ2S, g_, j) * gq_sign(sg_, j)); \
    }                                                                          \
}

#define GQ_BODY_IQ3_XXS(EMIT) {                                                \
    const float d_ = gq_h2f(gq_ld16(blk));                                     \
    const GQ_G gq_u8 *ss_ = blk + 66 + 4u * s;                                 \
    const gq_u32 a_ = (gq_u32)gq_ld16(ss_) | ((gq_u32)gq_ld16(ss_ + 2) << 16);  \
    const float db_ = d_ * (0.5f + (float)(a_ >> 28)) * 0.5f;                  \
    GQ_UNROLL for (gq_u32 l = 0; l < 4; ++l) {                                 \
        const gq_u32 sg_ = gq_ksigns(tab, (a_ >> (7u * l)) & 127u);            \
        const gq_u32 g1_ = blk[2 + 8u * s + 2u * l], g2_ = blk[3 + 8u * s + 2u * l]; \
        GQ_UNROLL for (gq_u32 j = 0; j < 4; ++j) {                             \
            EMIT(8u * l + j, db_ * (float)gq_grid4(tab, GQ_TAB_IQ3XXS, g1_, j) * gq_sign(sg_, j)); \
            EMIT(8u * l + 4u + j, db_ * (float)gq_grid4(tab, GQ_TAB_IQ3XXS, g2_, j) * gq_sign(sg_, j + 4u)); \
        }                                                                      \
    }                                                                          \
}

#define GQ_BODY_IQ1_S(EMIT) {                                                  \
    const float d_ = gq_h2f(gq_ld16(blk));                                     \
    const gq_u32 qh_ = gq_ld16(blk + 34 + 2u * s);                             \
    const float dl_ = d_ * (float)(2u * ((qh_ >> 12) & 7u) + 1u);              \
    const float dt_ = (qh_ & 0x8000u) ? -0.125f : 0.125f;                      \
    GQ_UNROLL for (gq_u32 l = 0; l < 4; ++l) {                                 \
        const gq_u32 g_ = blk[2 + 4u * s + l] | (((qh_ >> (3u * l)) & 7u) << 8); \
        GQ_UNROLL for (gq_u32 j = 0; j < 8; ++j)                               \
            EMIT(8u * l + j, dl_ * ((float)(gq_i8)gq_grid8(tab, GQ_TAB_IQ1S, g_, j) + dt_)); \
    }                                                                          \
}

/* Elements per block and chunks (of 32) per block for each supported type. */
GQ_INLINE gq_u32 gq_block_elems(gq_u32 type) {
    switch (type) {
        case GQ_F32: case GQ_BF16: case GQ_Q8_0: return 32;
        case GQ_Q2_K: case GQ_Q5_K: case GQ_Q6_K: case GQ_IQ2_XXS: case GQ_IQ2_XS:
        case GQ_IQ2_S: case GQ_IQ3_XXS: case GQ_IQ1_S: return 256;
        default: return 0;
    }
}

GQ_INLINE gq_u32 gq_block_bytes(gq_u32 type) {
    switch (type) {
        case GQ_F32: return 128;
        case GQ_BF16: return 64;
        case GQ_Q8_0: return GQ_Q8_0_BYTES;
        case GQ_Q2_K: return GQ_Q2_K_BYTES;
        case GQ_Q5_K: return GQ_Q5_K_BYTES;
        case GQ_Q6_K: return GQ_Q6_K_BYTES;
        case GQ_IQ2_XXS: return GQ_IQ2_XXS_BYTES;
        case GQ_IQ2_XS: return GQ_IQ2_XS_BYTES;
        case GQ_IQ2_S: return GQ_IQ2_S_BYTES;
        case GQ_IQ3_XXS: return GQ_IQ3_XXS_BYTES;
        case GQ_IQ1_S: return GQ_IQ1_S_BYTES;
        default: return 0;
    }
}

/* Locate chunk c (32 weights) of a row: block pointer and sub-chunk index. */
#define GQ_LOCATE(TYPE_BYTES, PER_BLOCK)                                       \
    const GQ_G gq_u8 *blk = row + (gq_u64)(c / (PER_BLOCK)) * (TYPE_BYTES);    \
    const gq_u32 s = c % (PER_BLOCK); (void)s;

#define GQ_DOT_FN(name, BODY, TYPE_BYTES, PER_BLOCK)                           \
GQ_INLINE float gq_dot32_##name(const GQ_G gq_u8 *row, gq_u32 c,              \
                                const GQ_G gq_u32 *tab, const GQ_G float *x) { \
    GQ_LOCATE(TYPE_BYTES, PER_BLOCK)                                           \
    (void)tab;                                                                 \
    float acc_ = 0.0f;                                                         \
    BODY(GQ_EMIT_DOT)                                                          \
    return acc_;                                                               \
}
#define GQ_EMIT_DOT(j, v) acc_ += (v) * x[j];

GQ_DOT_FN(f32,     GQ_BODY_F32,     128, 1)
GQ_DOT_FN(bf16,    GQ_BODY_BF16,    64,  1)
GQ_DOT_FN(q8_0,    GQ_BODY_Q8_0,    GQ_Q8_0_BYTES, 1)
GQ_DOT_FN(q2_k,    GQ_BODY_Q2_K,    GQ_Q2_K_BYTES, 8)
GQ_DOT_FN(q5_k,    GQ_BODY_Q5_K,    GQ_Q5_K_BYTES, 8)
GQ_DOT_FN(q6_k,    GQ_BODY_Q6_K,    GQ_Q6_K_BYTES, 8)
GQ_DOT_FN(iq2_xxs, GQ_BODY_IQ2_XXS, GQ_IQ2_XXS_BYTES, 8)
GQ_DOT_FN(iq2_xs,  GQ_BODY_IQ2_XS,  GQ_IQ2_XS_BYTES, 8)
GQ_DOT_FN(iq2_s,   GQ_BODY_IQ2_S,   GQ_IQ2_S_BYTES, 8)
GQ_DOT_FN(iq3_xxs, GQ_BODY_IQ3_XXS, GQ_IQ3_XXS_BYTES, 8)
GQ_DOT_FN(iq1_s,   GQ_BODY_IQ1_S,   GQ_IQ1_S_BYTES, 8)

#ifndef __OPENCL_C_VERSION__
/* Host-only: expand chunk c of a row into out[0..31]. */
#define GQ_DEQ_FN(name, BODY, TYPE_BYTES, PER_BLOCK)                           \
GQ_INLINE void gq_deq32_##name(const gq_u8 *row, gq_u32 c, const gq_u32 *tab, float *out) { \
    GQ_LOCATE(TYPE_BYTES, PER_BLOCK)                                           \
    (void)tab;                                                                 \
    BODY(GQ_EMIT_DEQ)                                                          \
}
#define GQ_EMIT_DEQ(j, v) out[j] = (v);

GQ_DEQ_FN(f32,     GQ_BODY_F32,     128, 1)
GQ_DEQ_FN(bf16,    GQ_BODY_BF16,    64,  1)
GQ_DEQ_FN(q8_0,    GQ_BODY_Q8_0,    GQ_Q8_0_BYTES, 1)
GQ_DEQ_FN(q2_k,    GQ_BODY_Q2_K,    GQ_Q2_K_BYTES, 8)
GQ_DEQ_FN(q5_k,    GQ_BODY_Q5_K,    GQ_Q5_K_BYTES, 8)
GQ_DEQ_FN(q6_k,    GQ_BODY_Q6_K,    GQ_Q6_K_BYTES, 8)
GQ_DEQ_FN(iq2_xxs, GQ_BODY_IQ2_XXS, GQ_IQ2_XXS_BYTES, 8)
GQ_DEQ_FN(iq2_xs,  GQ_BODY_IQ2_XS,  GQ_IQ2_XS_BYTES, 8)
GQ_DEQ_FN(iq2_s,   GQ_BODY_IQ2_S,   GQ_IQ2_S_BYTES, 8)
GQ_DEQ_FN(iq3_xxs, GQ_BODY_IQ3_XXS, GQ_IQ3_XXS_BYTES, 8)
GQ_DEQ_FN(iq1_s,   GQ_BODY_IQ1_S,   GQ_IQ1_S_BYTES, 8)
#endif
