#include "quant.h"
#include "quant_tables.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <string.h>

static gq_u32 tables[GQ_TAB_BYTES / 4];
static pthread_once_t tables_once = PTHREAD_ONCE_INIT;

static void build_tables(void) {
    uint8_t *b = (uint8_t *)tables;
    memcpy(b + GQ_TAB_IQ2XXS, gq_iq2xxs_grid, sizeof(gq_iq2xxs_grid));
    memcpy(b + GQ_TAB_IQ2XS, gq_iq2xs_grid, sizeof(gq_iq2xs_grid));
    memcpy(b + GQ_TAB_IQ2S, gq_iq2s_grid, sizeof(gq_iq2s_grid));
    memcpy(b + GQ_TAB_IQ3XXS, gq_iq3xxs_grid, sizeof(gq_iq3xxs_grid));
    memcpy(b + GQ_TAB_IQ1S, gq_iq1s_grid, sizeof(gq_iq1s_grid));
    memcpy(b + GQ_TAB_KSIGNS, gq_ksigns_iq2xs, sizeof(gq_ksigns_iq2xs));
}

_Static_assert(GQ_TAB_IQ2XS == GQ_TAB_IQ2XXS + sizeof(gq_iq2xxs_grid), "table layout");
_Static_assert(GQ_TAB_IQ2S == GQ_TAB_IQ2XS + sizeof(gq_iq2xs_grid), "table layout");
_Static_assert(GQ_TAB_IQ3XXS == GQ_TAB_IQ2S + sizeof(gq_iq2s_grid), "table layout");
_Static_assert(GQ_TAB_IQ1S == GQ_TAB_IQ3XXS + sizeof(gq_iq3xxs_grid), "table layout");
_Static_assert(GQ_TAB_KSIGNS == GQ_TAB_IQ1S + sizeof(gq_iq1s_grid), "table layout");
_Static_assert(GQ_TAB_BYTES == GQ_TAB_KSIGNS + sizeof(gq_ksigns_iq2xs), "table layout");

const gq_u32 *gq_tables(void) {
    pthread_once(&tables_once, build_tables);
    return tables;
}

bool gq_type_supported(uint32_t type) { return gq_block_elems(type) != 0; }

const char *gq_type_name(uint32_t type) {
    switch (type) {
        case GQ_F32: return "F32";
        case GQ_BF16: return "BF16";
        case GQ_Q8_0: return "Q8_0";
        case GQ_Q2_K: return "Q2_K";
        case GQ_Q5_K: return "Q5_K";
        case GQ_Q6_K: return "Q6_K";
        case GQ_IQ2_XXS: return "IQ2_XXS";
        case GQ_IQ2_XS: return "IQ2_XS";
        case GQ_IQ2_S: return "IQ2_S";
        case GQ_IQ3_XXS: return "IQ3_XXS";
        case GQ_IQ1_S: return "IQ1_S";
        default: return "unsupported";
    }
}

size_t gq_row_bytes(uint32_t type, uint64_t K) {
    uint32_t be = gq_block_elems(type);
    if (!be || !K || K > UINT32_MAX) return 0;
    if (type == GQ_F32 || type == GQ_BF16) return (size_t)K * (type == GQ_F32 ? 4 : 2);
    if (K % be) return 0;
    return (size_t)(K / be) * gq_block_bytes(type);
}

void gq_deq_chunk(uint32_t type, const void *row, uint32_t c, float *out) {
    const gq_u32 *tab = gq_tables();
    const gq_u8 *r = row;
    switch (type) {
        case GQ_F32:     gq_deq32_f32(r, c, tab, out); break;
        case GQ_BF16:    gq_deq32_bf16(r, c, tab, out); break;
        case GQ_Q8_0:    gq_deq32_q8_0(r, c, tab, out); break;
        case GQ_Q2_K:    gq_deq32_q2_k(r, c, tab, out); break;
        case GQ_Q5_K:    gq_deq32_q5_k(r, c, tab, out); break;
        case GQ_Q6_K:    gq_deq32_q6_k(r, c, tab, out); break;
        case GQ_IQ2_XXS: gq_deq32_iq2_xxs(r, c, tab, out); break;
        case GQ_IQ2_XS:  gq_deq32_iq2_xs(r, c, tab, out); break;
        case GQ_IQ2_S:   gq_deq32_iq2_s(r, c, tab, out); break;
        case GQ_IQ3_XXS: gq_deq32_iq3_xxs(r, c, tab, out); break;
        case GQ_IQ1_S:   gq_deq32_iq1_s(r, c, tab, out); break;
        default: memset(out, 0, 32 * sizeof(float)); break;
    }
}

int gq_dequant_row(uint32_t type, const void *row, float *dst, uint32_t K) {
    if (!gq_row_bytes(type, K)) return -EINVAL;
    if (type == GQ_F32) {
        memmove(dst, row, (size_t)K * sizeof(float));
        return 0;
    }
    for (uint32_t c = 0; c < K / 32; ++c) gq_deq_chunk(type, row, c, dst + 32 * c);
    if (type == GQ_BF16)
        for (uint32_t i = K - K % 32; i < K; ++i)
            dst[i] = gq_bf2f(gq_ld16((const uint8_t *)row + 2ull * i));
    return 0;
}

float gq_dot_chunks(uint32_t type, const void *row, uint32_t c0, uint32_t c1, const float *x) {
    const gq_u32 *tab = gq_tables();
    const gq_u8 *r = row;
    float acc = 0.0f;
    for (uint32_t c = c0; c < c1; ++c) {
        const float *xc = x + 32u * (c - c0);
        switch (type) {
            case GQ_F32:     acc += gq_dot32_f32(r, c, tab, xc); break;
            case GQ_BF16:    acc += gq_dot32_bf16(r, c, tab, xc); break;
            case GQ_Q8_0:    acc += gq_dot32_q8_0(r, c, tab, xc); break;
            case GQ_Q2_K:    acc += gq_dot32_q2_k(r, c, tab, xc); break;
            case GQ_Q5_K:    acc += gq_dot32_q5_k(r, c, tab, xc); break;
            case GQ_Q6_K:    acc += gq_dot32_q6_k(r, c, tab, xc); break;
            case GQ_IQ2_XXS: acc += gq_dot32_iq2_xxs(r, c, tab, xc); break;
            case GQ_IQ2_XS:  acc += gq_dot32_iq2_xs(r, c, tab, xc); break;
            case GQ_IQ2_S:   acc += gq_dot32_iq2_s(r, c, tab, xc); break;
            case GQ_IQ3_XXS: acc += gq_dot32_iq3_xxs(r, c, tab, xc); break;
            case GQ_IQ1_S:   acc += gq_dot32_iq1_s(r, c, tab, xc); break;
            default: return NAN;
        }
    }
    return acc;
}

float gzla_fp16_to_f32(uint16_t h) { return gq_h2f(h); }
float gzla_bf16_to_f32(uint16_t b) { return gq_bf2f(b); }

uint16_t gzla_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 64u); /* quiet NaN */
    u += 0x7fffu + ((u >> 16) & 1u); /* round to nearest even (ggml_fp32_to_bf16) */
    return (uint16_t)(u >> 16);
}

uint16_t gzla_f32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u, mant = x & 0x7fffffu;
    int32_t exp = (int32_t)((x >> 23) & 0xffu);
    if (exp == 0xff) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
    exp = exp - 127 + 15;
    if (exp >= 0x1f) return (uint16_t)(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = mant >> shift, rem = mant & ((1u << shift) - 1u), mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return (uint16_t)(sign | half);
    }
    uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13), rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return (uint16_t)half;
}

static uint64_t xs64(uint64_t *s) {
    uint64_t x = *s ? *s : 0x9E3779B97F4A7C15ull;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return *s = x;
}

static float uni(uint64_t *s, float lo, float hi) {
    return lo + (hi - lo) * (float)((xs64(s) >> 40) * (1.0 / 16777216.0));
}

static void set_h(uint8_t *p, float v) {
    uint16_t h = gzla_f32_to_fp16(v);
    memcpy(p, &h, 2);
}

void gq_random_blocks(uint64_t *rng, uint32_t type, void *dst, uint64_t n_elems, float scale) {
    uint8_t *p = dst;
    if (type == GQ_F32 || type == GQ_BF16) {
        for (uint64_t i = 0; i < n_elems; ++i) {
            float v = uni(rng, -scale, scale);
            if (type == GQ_F32) memcpy(p + 4 * i, &v, 4);
            else {
                uint16_t b = gzla_f32_to_bf16(v);
                memcpy(p + 2 * i, &b, 2);
            }
        }
        return;
    }
    const uint32_t be = gq_block_elems(type), bb = gq_block_bytes(type);
    if (!be) return;
    const uint64_t nb = n_elems / be;
    for (uint64_t i = 0; i < nb * bb; ++i) p[i] = (uint8_t)xs64(rng);
    for (uint64_t i = 0; i < nb; ++i) {
        uint8_t *blk = p + i * bb;
        const float j = uni(rng, 0.6f, 1.4f);
        switch (type) {
            case GQ_Q8_0: set_h(blk, scale / 64.0f * j); break;
            case GQ_Q2_K: set_h(blk + 80, scale / 10.0f * j); set_h(blk + 82, scale / 20.0f * j); break;
            case GQ_Q5_K: set_h(blk, scale / 400.0f * j); set_h(blk + 2, scale / 400.0f * j); break;
            case GQ_Q6_K: set_h(blk + 208, scale / 800.0f * j); break;
            case GQ_IQ2_XXS: case GQ_IQ2_XS: case GQ_IQ2_S: set_h(blk, scale / 40.0f * j); break;
            case GQ_IQ3_XXS: set_h(blk, scale / 80.0f * j); break;
            case GQ_IQ1_S: set_h(blk, scale / 6.0f * j); break;
            default: break;
        }
    }
}
