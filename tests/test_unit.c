#define _GNU_SOURCE
#include <arpa/inet.h>
#include <assert.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/kfd_ioctl.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "abi_hash.h"
#include "ds41.h"
#include "ds41_fixture.h"
#include "gguf.h"
#include "hsaco.h"
#include "kfd.h"
#include "quant.h"
#include "quant_tables.h"
#include "rdma.h"
#include "server.h"
#include "../kernels/ds41_math.h"

/* ==========================================================================
 * 1. Bit-exact CPU dequantizer tests for all 10 DS4.1 quant types (+ F32)
 * ========================================================================== */

static uint16_t rd_u16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static uint32_t rd_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static void     wr_u16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }

static bool f32_bits_equal(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    return ua == ub;
}

/* Independent GGML-spec reference dequantizer (mirrors llama.cpp ggml-quants.c
 * block layouts directly, independent of kernels/ds41_quant.h macros). */
static void ref_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void ref_dequant_row(uint32_t type, const uint8_t *src, float *dst, uint32_t K) {
    switch (type) {
    case GQ_F32:
        memcpy(dst, src, (size_t)K * sizeof(float));
        return;
    case GQ_BF16:
        for (uint32_t i = 0; i < K; ++i) dst[i] = gzla_bf16_to_f32(rd_u16(src + 2u * i));
        return;
    case GQ_Q8_0:
        for (uint32_t b = 0; b < K / 32u; ++b) {
            const uint8_t *blk = src + (size_t)b * GQ_Q8_0_BYTES;
            float d = gzla_fp16_to_f32(rd_u16(blk));
            for (uint32_t j = 0; j < 32u; ++j) dst[b * 32u + j] = (float)(int8_t)blk[2u + j] * d;
        }
        return;
    case GQ_Q2_K:
        for (uint32_t b = 0; b < K / 256u; ++b) {
            const uint8_t *blk = src + (size_t)b * GQ_Q2_K_BYTES;
            const uint8_t *scales = blk;
            const uint8_t *qs = blk + 16;
            float d = gzla_fp16_to_f32(rd_u16(blk + 80));
            float mn = gzla_fp16_to_f32(rd_u16(blk + 82));
            float *y = dst + (size_t)b * 256u;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                const uint8_t *q = qs + (n / 4);
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = scales[is++];
                    float dl = d * (float)(sc & 0xFu);
                    float ml = mn * (float)(sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l] >> shift) & 3u) - ml;
                    sc = scales[is++];
                    dl = d * (float)(sc & 0xFu);
                    ml = mn * (float)(sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[16 + l] >> shift) & 3u) - ml;
                    shift += 2;
                }
            }
        }
        return;
    case GQ_Q5_K:
        for (uint32_t b = 0; b < K / 256u; ++b) {
            const uint8_t *blk = src + (size_t)b * GQ_Q5_K_BYTES;
            float d = gzla_fp16_to_f32(rd_u16(blk));
            float mn = gzla_fp16_to_f32(rd_u16(blk + 2));
            const uint8_t *scales = blk + 4;
            const uint8_t *qh = blk + 16;
            const uint8_t *ql = blk + 48;
            float *y = dst + (size_t)b * 256u;
            uint8_t u1 = 1u, u2 = 2u;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                ref_get_scale_min_k4(is + 0, scales, &sc, &m);
                float d1 = d * (float)sc, m1 = mn * (float)m;
                ref_get_scale_min_k4(is + 1, scales, &sc, &m);
                float d2 = d * (float)sc, m2 = mn * (float)m;
                for (int l = 0; l < 32; ++l)
                    *y++ = d1 * (float)((ql[l] & 0xFu) + ((qh[l] & u1) ? 16u : 0u)) - m1;
                for (int l = 0; l < 32; ++l)
                    *y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16u : 0u)) - m2;
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        return;
    case GQ_Q6_K:
        for (uint32_t b = 0; b < K / 256u; ++b) {
            const uint8_t *blk = src + (size_t)b * GQ_Q6_K_BYTES;
            const uint8_t *ql = blk;
            const uint8_t *qh = blk + 128;
            const int8_t  *sc = (const int8_t *)(blk + 192);
            float d = gzla_fp16_to_f32(rd_u16(blk + 208));
            float *y = dst + (size_t)b * 256u;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = (int)((ql[l + 0]  & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((ql[l + 0]  >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    y[l + 0]  = d * (float)sc[is + 0] * (float)q1;
                    y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                    y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                    y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
                y += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return;
    case GQ_IQ2_XXS:
        for (uint32_t b = 0; b < K / 256u; ++b) {
            const uint8_t *blk = src + (size_t)b * GQ_IQ2_XXS_BYTES;
            float d = gzla_fp16_to_f32(rd_u16(blk));
            float *y = dst + (size_t)b * 256u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t *q = blk + 2 + 8 * ib32;
                uint32_t aux0 = rd_u32(q);
                uint32_t aux1 = rd_u32(q + 4);
                float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    uint8_t idx = (uint8_t)((aux0 >> (8 * l)) & 0xffu);
                    const uint8_t *grid = (const uint8_t *)&gq_iq2xxs_grid[idx];
                    uint8_t signs = gq_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j)
                        y[8 * l + j] = db * (float)grid[j] * ((signs & gq_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
                y += 32;
            }
        }
        return;
    case GQ_IQ2_XS:
        for (uint32_t b = 0; b < K / 256u; ++b) {
            const uint8_t *blk = src + (size_t)b * GQ_IQ2_XS_BYTES;
            float d = gzla_fp16_to_f32(rd_u16(blk));
            const uint8_t *scales = blk + 66;
            float *y = dst + (size_t)b * 256u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                float db0 = d * (0.5f + (float)(scales[ib32] & 0xFu)) * 0.25f;
                float db1 = d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    uint16_t q = rd_u16(blk + 2 + 8 * ib32 + 2 * l);
                    const uint8_t *grid = (const uint8_t *)&gq_iq2xs_grid[q & 511u];
                    uint8_t signs = gq_ksigns_iq2xs[q >> 9];
                    float dl = l < 2 ? db0 : db1;
                    for (int j = 0; j < 8; ++j)
                        y[8 * l + j] = dl * (float)grid[j] * ((signs & gq_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
                y += 32;
            }
        }
        return;
    case GQ_IQ2_S:
        for (uint32_t b = 0; b < K / 256u; ++b) {
            const uint8_t *blk = src + (size_t)b * GQ_IQ2_S_BYTES;
            float d = gzla_fp16_to_f32(rd_u16(blk));
            const uint8_t *qs = blk + 2;
            const uint8_t *sg = blk + 34;
            const uint8_t *qh = blk + 66;
            const uint8_t *scales = blk + 74;
            float *y = dst + (size_t)b * 256u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                float db0 = d * (0.5f + (float)(scales[ib32] & 0xFu)) * 0.25f;
                float db1 = d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    uint32_t g = (uint32_t)qs[4 * ib32 + l] | (((uint32_t)qh[ib32] << (8 - 2 * l)) & 0x300u);
                    const uint8_t *grid = (const uint8_t *)&gq_iq2s_grid[g];
                    uint8_t signs = sg[4 * ib32 + l];
                    float dl = l < 2 ? db0 : db1;
                    for (int j = 0; j < 8; ++j)
                        y[8 * l + j] = dl * (float)grid[j] * ((signs & gq_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
                y += 32;
            }
        }
        return;
    case GQ_IQ3_XXS:
        for (uint32_t b = 0; b < K / 256u; ++b) {
            const uint8_t *blk = src + (size_t)b * GQ_IQ3_XXS_BYTES;
            float d = gzla_fp16_to_f32(rd_u16(blk));
            const uint8_t *qs = blk + 2;
            const uint8_t *ss = blk + 66;
            float *y = dst + (size_t)b * 256u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32 = rd_u32(ss + 4 * ib32);
                float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    uint8_t signs = gq_ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                    const uint8_t *g1 = (const uint8_t *)&gq_iq3xxs_grid[qs[8 * ib32 + 2 * l]];
                    const uint8_t *g2 = (const uint8_t *)&gq_iq3xxs_grid[qs[8 * ib32 + 2 * l + 1]];
                    for (int j = 0; j < 4; ++j) {
                        y[8 * l + j]     = db * (float)g1[j] * ((signs & gq_kmask_iq2xs[j]) ? -1.0f : 1.0f);
                        y[8 * l + 4 + j] = db * (float)g2[j] * ((signs & gq_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                }
                y += 32;
            }
        }
        return;
    case GQ_IQ1_S:
        for (uint32_t b = 0; b < K / 256u; ++b) {
            const uint8_t *blk = src + (size_t)b * GQ_IQ1_S_BYTES;
            float d = gzla_fp16_to_f32(rd_u16(blk));
            const uint8_t *qs = blk + 2;
            const uint8_t *qh = blk + 34;
            float *y = dst + (size_t)b * 256u;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint16_t q = rd_u16(qh + 2 * ib32);
                float dl = d * (float)(2u * ((q >> 12) & 7u) + 1u);
                float delta = (q & 0x8000u) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; ++l) {
                    uint32_t g = (uint32_t)qs[4 * ib32 + l] | (((uint32_t)(q >> (3 * l)) & 7u) << 8);
                    const int8_t *grid = (const int8_t *)&gq_iq1s_grid[g];
                    for (int j = 0; j < 8; ++j) y[8 * l + j] = dl * ((float)grid[j] + delta);
                }
                y += 32;
            }
        }
        return;
    default:
        abort();
    }
}

static void test_quant_dequant_bitexact(void) {
    /* Scalar GGML types also allow rows shorter than, or not divisible by, 32. */
    float src_tail[35], got_tail[36];
    uint16_t bf_tail[35];
    for (int i = 0; i < 35; ++i) bf_tail[i] = gzla_f32_to_bf16(src_tail[i] = (float)i + 1);
    for (int n = 3; n <= 35; n += 32) {
        memset(got_tail, 0, sizeof(got_tail));
        assert(!gq_dequant_row(GQ_F32, src_tail, got_tail, n));
        assert(!memcmp(got_tail, src_tail, n * sizeof(float)) && !got_tail[n]);
        memset(got_tail, 0, sizeof(got_tail));
        assert(!gq_dequant_row(GQ_BF16, bf_tail, got_tail, n));
        assert(!memcmp(got_tail, src_tail, n * sizeof(float)) && !got_tail[n]);
    }
    /* Scalar FP16 / BF16 edge cases: normals, subnormals, +-0, Inf, NaN, RNE. */
    assert(f32_bits_equal(gzla_fp16_to_f32(0x0000u), 0.0f));
    assert(f32_bits_equal(gzla_fp16_to_f32(0x8000u), -0.0f));
    assert(gzla_fp16_to_f32(0x3c00u) == 1.0f && gzla_fp16_to_f32(0xbc00u) == -1.0f);
    assert(gzla_fp16_to_f32(0x0001u) == ldexpf(1.0f, -24));  /* smallest subnormal */
    assert(gzla_fp16_to_f32(0x03ffu) == ldexpf(1023.0f, -24));
    assert(isinf(gzla_fp16_to_f32(0x7c00u)) && gzla_fp16_to_f32(0x7c00u) > 0.0f);
    assert(isinf(gzla_fp16_to_f32(0xfc00u)) && gzla_fp16_to_f32(0xfc00u) < 0.0f);
    assert(isnan(gzla_fp16_to_f32(0x7e00u)));
    assert(gzla_f32_to_fp16(1.0f) == 0x3c00u && gzla_f32_to_fp16(-2.0f) == 0xc000u);
    assert(gzla_f32_to_fp16(ldexpf(1.0f, -24)) == 0x0001u);
    assert(gzla_f32_to_bf16(1.5f) == 0x3fc0u && gzla_bf16_to_f32(0x3fc0u) == 1.5f);
    assert(gzla_f32_to_bf16(-0.125f) == 0xbe00u && gzla_bf16_to_f32(0xbe00u) == -0.125f);
    assert(isnan(gzla_bf16_to_f32(gzla_f32_to_bf16(NAN))));

    /* Unsupported types must be rejected everywhere. */
    const uint32_t bad_types[] = { GQ_F16, 2u /* Q4_0 */, 12u /* Q4_K */, 23u /* IQ4_XS */, 999u };
    for (size_t i = 0; i < sizeof(bad_types) / sizeof(*bad_types); ++i) {
        assert(!gq_type_supported(bad_types[i]));
        assert(gq_row_bytes(bad_types[i], 256) == 0);
        assert(ds41_gemv_kernel(bad_types[i]) == -1);
    }

    /* All 10 quantized DS4.1 weight types + F32. */
    static const struct { uint32_t type; const char *name; uint32_t be, bb; } types[] = {
        { GQ_Q8_0,    "Q8_0",     32, GQ_Q8_0_BYTES },
        { GQ_Q6_K,    "Q6_K",    256, GQ_Q6_K_BYTES },
        { GQ_Q5_K,    "Q5_K",    256, GQ_Q5_K_BYTES },
        { GQ_Q2_K,    "Q2_K",    256, GQ_Q2_K_BYTES },
        { GQ_IQ1_S,   "IQ1_S",   256, GQ_IQ1_S_BYTES },
        { GQ_IQ2_XXS, "IQ2_XXS", 256, GQ_IQ2_XXS_BYTES },
        { GQ_IQ2_XS,  "IQ2_XS",  256, GQ_IQ2_XS_BYTES },
        { GQ_IQ2_S,   "IQ2_S",   256, GQ_IQ2_S_BYTES },
        { GQ_IQ3_XXS, "IQ3_XXS", 256, GQ_IQ3_XXS_BYTES },
        { GQ_BF16,    "BF16",     32, 64 },
        { GQ_F32,     "F32",      32, 128 },
    };

    enum { K = 512 };
    uint64_t rng = 0x123456789abcdef1ull;
    float x[K], got[K], ref[K];
    for (uint32_t i = 0; i < K; ++i) x[i] = fx_uniform(&rng, -1.5f, 1.5f);

    for (size_t ti = 0; ti < sizeof(types) / sizeof(*types); ++ti) {
        uint32_t t = types[ti].type;
        assert(gq_type_supported(t));
        assert(!strcmp(gq_type_name(t), types[ti].name));
        assert(gq_block_elems(t) == types[ti].be);
        assert(gq_block_bytes(t) == types[ti].bb);
        assert(ds41_gemv_kernel(t) >= 0);
        if (t != GQ_F32 && t != GQ_BF16) {
            assert(gq_row_bytes(t, types[ti].be - 1) == 0);
            assert(gq_dequant_row(t, got, got, types[ti].be - 1) == -EINVAL);
        }
        size_t nb = gq_row_bytes(t, K);
        assert(nb == (size_t)(K / types[ti].be) * types[ti].bb);
        uint8_t *raw = malloc(nb);
        assert(raw);

        /* Pattern 0: deterministic random blocks. Pattern 1: all-0xFF payload
         * with finite negative/subnormal FP16 scales to exercise max indices & sign bits. */
        for (int pat = 0; pat < 2; ++pat) {
            if (pat == 0) {
                gq_random_blocks(&rng, t, raw, K, 1.0f);
            } else {
                memset(raw, 0xff, nb);
                if (t == GQ_F32) {
                    for (uint32_t i = 0; i < K; ++i) {
                        float v = (i & 1) ? -0.375f : 2.125f;
                        memcpy(raw + 4u * i, &v, 4);
                    }
                } else if (t == GQ_BF16) {
                    for (uint32_t i = 0; i < K; ++i) {
                        uint16_t b = (i & 1) ? 0xbf80u : 0x0080u;
                        wr_u16(raw + 2u * i, b);
                    }
                } else {
                    uint16_t d_neg = gzla_f32_to_fp16(-0.125f);
                    uint16_t d_sub = 0x0007u; /* positive FP16 subnormal */
                    for (uint32_t bi = 0; bi < K / types[ti].be; ++bi) {
                        uint8_t *blk = raw + (size_t)bi * types[ti].bb;
                        uint16_t d0 = (bi & 1) ? d_sub : d_neg;
                        uint16_t d1 = (bi & 1) ? d_neg : d_sub;
                        if (t == GQ_Q2_K) { wr_u16(blk + 80, d0); wr_u16(blk + 82, d1); }
                        else if (t == GQ_Q5_K) { wr_u16(blk + 0, d0); wr_u16(blk + 2, d1); }
                        else if (t == GQ_Q6_K) { wr_u16(blk + 208, d0); }
                        else { wr_u16(blk + 0, d0); }
                    }
                }
            }

            assert(gq_dequant_row(t, raw, got, K) == 0);
            ref_dequant_row(t, raw, ref, K);
            for (uint32_t i = 0; i < K; ++i) {
                assert(isfinite(got[i]) && isfinite(ref[i]));
                assert(f32_bits_equal(got[i], ref[i]));
            }

            /* Verify gq_dot_chunks matches chunk-summed dot product over full
             * row and over a slice crossing super-block boundaries [3..11). */
            float dot_full = gq_dot_chunks(t, raw, 0, K / 32u, x);
            float ref_full = 0.0f;
            for (uint32_t c = 0; c < K / 32u; ++c) {
                float chunk_acc = 0.0f;
                for (uint32_t j = 0; j < 32u; ++j) chunk_acc += ref[32u * c + j] * x[32u * c + j];
                ref_full += chunk_acc;
            }
            assert(fabsf(dot_full - ref_full) <= 1e-5f * (1.0f + fabsf(ref_full)));

            float dot_sub = gq_dot_chunks(t, raw, 3, 11, x + 3 * 32);
            float ref_sub = 0.0f;
            for (uint32_t c = 3; c < 11; ++c) {
                float chunk_acc = 0.0f;
                for (uint32_t j = 0; j < 32u; ++j) chunk_acc += ref[32u * c + j] * x[32u * c + j];
                ref_sub += chunk_acc;
            }
            assert(fabsf(dot_sub - ref_sub) <= 1e-5f * (1.0f + fabsf(ref_sub)));
        }
        free(raw);
    }
    printf("  [PASS] test_quant_dequant_bitexact (all 10 quant types + F32, bit-exact & dot_chunks)\n");
}

/* ==========================================================================
 * 2. mHC Sinkhorn-20 + single-pass pre/post mixing
 * ========================================================================== */

static void test_mhc_sinkhorn_and_mixing(void) {
    const float eps = 1e-6f;
    const float scale[3] = { 0.8f, 1.3f, 0.7f };
    const float mix[DS41_HC_MIX] = {
         0.4f, -0.7f,  1.2f, -0.3f,
        -0.5f,  0.9f, -1.1f,  0.2f,
         1.5f, -0.4f,  0.2f,  2.1f,
        -1.2f,  0.8f, -0.6f,  0.3f,
         0.1f,  1.9f, -2.0f,  0.7f,
        -0.9f, -0.1f,  1.4f, -1.3f,
    };
    const float base[DS41_HC_MIX] = {
        -0.2f,  0.1f, -0.4f,  0.3f,
         0.2f, -0.3f,  0.5f, -0.1f,
         0.3f, -0.2f,  0.1f, -0.5f,
        -0.1f,  0.4f, -0.3f,  0.2f,
         0.2f, -0.1f,  0.6f, -0.4f,
        -0.3f,  0.5f, -0.2f,  0.1f,
    };
    float coef[DS41_HC_MIX];
    ds41_hc_finish(mix, scale, base, eps, 20, coef);

    /* Check pre = sigmoid(mix*scale[0] + base) + eps, post = 2*sigmoid(mix*scale[1] + base). */
    for (int i = 0; i < 4; ++i) {
        float exp_pre  = 1.0f / (1.0f + expf(-(mix[i] * scale[0] + base[i]))) + eps;
        float exp_post = 2.0f / (1.0f + expf(-(mix[4 + i] * scale[1] + base[4 + i])));
        assert(fabsf(coef[i] - exp_pre) < 1e-6f && coef[i] > 0.0f);
        assert(fabsf(coef[4 + i] - exp_post) < 1e-6f && coef[4 + i] > 0.0f && coef[4 + i] < 2.0f);
    }
    /* Check 4x4 comb[dst + 4*src] is positive and doubly stochastic after Sinkhorn-20. */
    const float *comb = coef + 8;
    for (int i = 0; i < 16; ++i) assert(isfinite(comb[i]) && comb[i] > 0.0f);
    for (int src = 0; src < 4; ++src) {
        float rsum = 0.0f;
        for (int dst = 0; dst < 4; ++dst) rsum += comb[4 * src + dst];
        assert(fabsf(rsum - 1.0f) < 1e-5f);
    }
    for (int dst = 0; dst < 4; ++dst) {
        float csum = 0.0f;
        for (int src = 0; src < 4; ++src) csum += comb[4 * src + dst];
        assert(fabsf(csum - 1.0f) < 1e-5f);
    }

    /* Extreme logits must stay finite and converge to doubly stochastic. */
    float ext_mix[DS41_HC_MIX] = {0}, ext_base[DS41_HC_MIX] = {0}, ext_coef[DS41_HC_MIX];
    const float ext_scale[3] = { 1.0f, 1.0f, 1.0f };
    const float big[16] = { -15, 25, -5, 10,  20, -20, 8, -2,  -8, 12, 30, -10,  5, -12, -3, 18 };
    memcpy(ext_mix + 8, big, sizeof(big));
    ds41_hc_finish(ext_mix, ext_scale, ext_base, eps, 20, ext_coef);
    for (int dst = 0; dst < 4; ++dst) {
        float csum = 0.0f, rsum = 0.0f;
        for (int src = 0; src < 4; ++src) {
            assert(isfinite(ext_coef[8 + 4 * src + dst]) && ext_coef[8 + 4 * src + dst] >= 0.0f);
            csum += ext_coef[8 + 4 * src + dst];
            rsum += ext_coef[8 + 4 * dst + src];
        }
        assert(fabsf(csum - 1.0f) < 1e-4f);
        assert(fabsf(rsum - 1.0f) < 1e-3f);
    }

    /* Verify ds41_hc_pre and ds41_hc_post exact formulas + replicated-stream invariance. */
    enum { D = 32 };
    float x_hc[4 * D], res[4 * D], pre_out[D], branch[D];
    for (uint32_t i = 0; i < D; ++i) {
        float v = sinf((float)i * 0.3f) * 2.0f;
        for (uint32_t h = 0; h < 4; ++h) res[h * D + i] = v;
        branch[i] = 0.0f;
    }
    ds41_hc_post(x_hc, branch, res, coef, D);
    for (uint32_t dst = 0; dst < 4; ++dst)
        for (uint32_t i = 0; i < D; ++i)
            assert(fabsf(x_hc[dst * D + i] - res[i]) < 1e-4f);

    /* Single-pass mHC pre/post sequence: pre collapses x_hc, post mixes res + branch. */
    for (uint32_t h = 0; h < 4; ++h)
        for (uint32_t i = 0; i < D; ++i)
            res[h * D + i] = (float)(h + 1) * 0.25f + sinf((float)(h * D + i) * 0.13f);
    for (uint32_t i = 0; i < D; ++i) branch[i] = cosf((float)i * 0.17f);
    ds41_hc_pre(res, coef, D, pre_out);
    for (uint32_t i = 0; i < D; ++i) {
        float ref = 0.0f;
        for (uint32_t h = 0; h < 4; ++h) ref += res[h * D + i] * coef[h];
        assert(fabsf(pre_out[i] - ref) < 1e-6f);
    }
    ds41_hc_post(x_hc, branch, res, coef, D);
    for (uint32_t dst = 0; dst < 4; ++dst) {
        for (uint32_t i = 0; i < D; ++i) {
            float ref = branch[i] * coef[4 + dst];
            for (uint32_t src = 0; src < 4; ++src) ref += res[src * D + i] * comb[dst + 4 * src];
            assert(fabsf(x_hc[dst * D + i] - ref) < 1e-6f);
        }
    }
    printf("  [PASS] test_mhc_sinkhorn_and_mixing (Sinkhorn-20 doubly stochastic + pre/post)\n");
}

/* ==========================================================================
 * 3. Engram n-gram rolling hash + engram_gate math + row gather
 * ========================================================================== */

static void test_engram_hash_and_gate(void) {
    /* engram_gate: sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)), sign(0) = +1 */
    float g0 = ds41_engram_gate(0.0f);
    assert(fabsf(g0 - (1.0f / (1.0f + expf(-1e-3f)))) < 1e-7f && g0 > 0.5f);
    assert(fabsf(ds41_engram_gate(4.0f) - (1.0f / (1.0f + expf(-2.0f)))) < 1e-6f);
    assert(fabsf(ds41_engram_gate(-9.0f) - (1.0f / (1.0f + expf(3.0f)))) < 1e-6f);
    float g_neg_tiny = ds41_engram_gate(-1e-9f);
    assert(fabsf(g_neg_tiny - (1.0f / (1.0f + expf(1e-3f)))) < 1e-7f && g_neg_tiny < 0.5f);
    assert(fabsf(ds41_engram_gate(2.25f) + ds41_engram_gate(-2.25f) - 1.0f) < 1e-6f);

    /* Engram n-gram rolling XOR hash across boundary positions & dead tokens. */
    ds41_hparams_t hp = {0};
    hp.n_engram = 2;
    hp.ngram = 4;
    hp.heads_per_ngram = 2;
    hp.ple_cols = 6;
    hp.ple_dim = 256;
    const uint64_t mult[8] = {
        0x9e3779b97f4a7c15ull, 0xbf58476d1ce4e5b9ull, 0x94d049bb133111ebull, 0xd6e8feb86659fd93ull,
        0xa0761d6478bd642full, 0xe7037ed1a0b428dbull, 0x8ebc6af09c88c6e3ull, 0x589965cc75374cc3ull,
    };
    const uint32_t primes[12] = { 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79 };
    uint32_t offs[12], total_rows = 0;
    for (int i = 0; i < 12; ++i) { offs[i] = total_rows; total_rows += primes[i]; }
    memcpy(hp.ple_mult, mult, sizeof(mult));
    memcpy(hp.ple_prime, primes, sizeof(primes));
    memcpy(hp.ple_off, offs, sizeof(offs));
    int64_t tmap[16] = { 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, -1, 22, 23, 24, 25 };
    hp.token_map = tmap;
    hp.n_token_map = 16;
    hp.engram_pad = tmap[0]; /* 10 */

    int32_t out[6];
    /* pos = 0: prev unavailable -> toks = {cid(3)=13, pad=10, pad=10, pad=10} */
    int32_t prev0[3] = { 7, 8, 9 }; /* ignored at pos=0 */
    ds41_engram_hash(&hp, 0, 3, prev0, 0, out);
    uint64_t r = 13ull * mult[0];
    for (uint32_t o = 1; o < 4; ++o) {
        r ^= 10ull * mult[o];
        for (uint32_t h = 0; h < 2; ++h) {
            uint32_t col = (o - 1) * 2 + h;
            assert(out[col] == (int32_t)(r % primes[col] + offs[col]));
        }
    }

    /* pos = 5, all valid: prev = {tok(pos-1)=4, tok(pos-2)=5, tok(pos-3)=6}, module e = 1 */
    int32_t prev5[3] = { 4, 5, 6 };
    ds41_engram_hash(&hp, 1, 2, prev5, 5, out);
    r = 12ull * mult[4];
    const uint64_t expected_toks[4] = { 12, 14, 15, 16 };
    for (uint32_t o = 1; o < 4; ++o) {
        r ^= expected_toks[o] * mult[4 + o];
        for (uint32_t h = 0; h < 2; ++h) {
            uint32_t col = (o - 1) * 2 + h;
            assert(out[col] == (int32_t)(r % primes[6 + col] + offs[6 + col]));
        }
    }

    /* Dead token at prev[1] (token 11 -> -1): toks[0], toks[1] kept, toks[2..3] become pad. */
    int32_t prev_dead[3] = { 4, 11, 6 };
    ds41_engram_hash(&hp, 0, 2, prev_dead, 5, out);
    const uint64_t dead_toks[4] = { 12, 14, 10, 10 };
    r = dead_toks[0] * mult[0];
    for (uint32_t o = 1; o < 4; ++o) {
        r ^= dead_toks[o] * mult[o];
        for (uint32_t h = 0; h < 2; ++h) {
            uint32_t col = (o - 1) * 2 + h;
            assert(out[col] == (int32_t)(r % primes[col] + offs[col]));
        }
    }

    /* Dead current token (or out-of-range) blocks ALL positions to pad. */
    int32_t out_dead_cur[6], out_oob[6];
    ds41_engram_hash(&hp, 0, 11, prev5, 5, out_dead_cur);
    ds41_engram_hash(&hp, 0, 99, prev5, 5, out_oob);
    assert(!memcmp(out_dead_cur, out_oob, sizeof(out_oob)));
    r = 10ull * mult[0];
    for (uint32_t o = 1; o < 4; ++o) {
        r ^= 10ull * mult[o];
        for (uint32_t h = 0; h < 2; ++h) {
            uint32_t col = (o - 1) * 2 + h;
            assert(out_dead_cur[col] == (int32_t)(r % primes[col] + offs[col]));
        }
    }

    /* ds41_engram_rows: gather & dequantize from Q5_K table + error handling. */
    size_t row_b = gq_row_bytes(GQ_Q5_K, hp.ple_dim);
    uint8_t *ple_data = malloc(row_b * total_rows);
    assert(ple_data);
    uint64_t rng = 0xfeedfacecafebeefull;
    gq_random_blocks(&rng, GQ_Q5_K, ple_data, (uint64_t)hp.ple_dim * total_rows, 0.5f);
    ds41_wv_t ple = { .data = ple_data, .type = GQ_Q5_K, .K = hp.ple_dim, .M = total_rows,
                      .n_mat = 1, .row_bytes = row_b, .mat_bytes = row_b * total_rows };
    float *rows = malloc(ds41_engram_floats(&hp) * sizeof(float));
    float ref_row[256];
    assert(rows);
    assert(ds41_engram_rows(&hp, &ple, 2, prev5, 5, rows) == 0);
    for (uint32_t e = 0; e < hp.n_engram; ++e) {
        ds41_engram_hash(&hp, e, 2, prev5, 5, out);
        for (uint32_t c = 0; c < hp.ple_cols; ++c) {
            assert(!gq_dequant_row(GQ_Q5_K, ple_data + (size_t)out[c] * row_b, ref_row, hp.ple_dim));
            assert(!memcmp(rows + ((size_t)e * hp.ple_cols + c) * hp.ple_dim, ref_row, sizeof(ref_row)));
        }
    }
    ds41_wv_t empty_ple = {0};
    assert(ds41_engram_rows(&hp, &empty_ple, 2, prev5, 5, rows) == -ENOENT);
    ple.M = 1;
    assert(ds41_engram_rows(&hp, &ple, 2, prev5, 5, rows) == -ERANGE);
    free(rows);
    free(ple_data);
    printf("  [PASS] test_engram_hash_and_gate (rolling XOR hash, dead tokens, gate & Q5_K gather)\n");
}

/* ==========================================================================
 * 4. DS4.1 router (gating=4, bias-for-selection, un-biased norm*1.5) & SwiGLU
 * ========================================================================== */

static void test_router_and_swiglu(void) {
    /* ds41_gate_score: sqrt(softplus(x)) with x > 20 linear branch + sigmoid */
    assert(fabsf(ds41_gate_score(0.0f, DS41_GATING_SQRT_SOFTPLUS) - sqrtf(logf(2.0f))) < 1e-6f);
    assert(fabsf(ds41_gate_score(-5.0f, DS41_GATING_SQRT_SOFTPLUS) - sqrtf(logf(1.0f + expf(-5.0f)))) < 1e-6f);
    assert(fabsf(ds41_gate_score(25.0f, DS41_GATING_SQRT_SOFTPLUS) - 5.0f) < 1e-6f);
    assert(fabsf(ds41_gate_score(100.0f, DS41_GATING_SQRT_SOFTPLUS) - 10.0f) < 1e-6f);
    assert(fabsf(ds41_gate_score(0.0f, DS41_GATING_SIGMOID) - 0.5f) < 1e-6f);

    /* Bias flips selection, weights use UN-BIASED gate score normalized * 1.5 */
    ds41_hparams_t hp = {0};
    hp.n_expert = 8;
    hp.n_expert_used = 3;
    hp.gating = DS41_GATING_SQRT_SOFTPLUS;
    hp.w_norm = true;
    hp.w_scale = 1.5f;
    const float logits[8] = { 4.0f, 1.0f, -2.0f, 3.0f, 0.0f, 0.5f, 2.0f, -1.0f };
    const float bias[8]   = { -10.0f, 0.0f, 5.0f, 0.0f, -5.0f, 3.0f, -0.1f, 0.0f };
    /* Biased scores:
     *  e=2: sqrt(sp(-2)) + 5   ~ 5.356
     *  e=5: sqrt(sp(0.5)) + 3  ~ 3.987
     *  e=3: sqrt(sp(3)) + 0    ~ 1.746
     *  e=6: sqrt(sp(2)) - 0.1  ~ 1.358
     *  e=0: sqrt(sp(4)) - 10   ~ -7.995 (highest raw logit, excluded by bias!) */
    int32_t ids[3];
    float wts[3];
    ds41_route(&hp, logits, bias, ids, wts);
    assert(ids[0] == 2 && ids[1] == 5 && ids[2] == 3);
    float raw0 = ds41_gate_score(logits[2], 4);
    float raw1 = ds41_gate_score(logits[5], 4);
    float raw2 = ds41_gate_score(logits[3], 4);
    float rsum = raw0 + raw1 + raw2;
    assert(fabsf((wts[0] + wts[1] + wts[2]) - 1.5f) < 1e-6f);
    assert(fabsf(wts[0] - raw0 / rsum * 1.5f) < 1e-6f);
    assert(fabsf(wts[1] - raw1 / rsum * 1.5f) < 1e-6f);
    assert(fabsf(wts[2] - raw2 / rsum * 1.5f) < 1e-6f);

    /* Tie-breaking: lower expert IDs win. */
    const float eq_l[8] = { 1, 1, 1, 1, 1, 1, 1, 1 };
    const float eq_b[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    ds41_route(&hp, eq_l, eq_b, ids, wts);
    assert(ids[0] == 0 && ids[1] == 1 && ids[2] == 2);
    for (int j = 0; j < 3; ++j) assert(fabsf(wts[j] - 0.5f) < 1e-6f);

    /* With a naive log(1+exp(x)) all eight scores round to zero. Even with
     * log1p, clamping the denominator to FP16_MIN loses most of the mass. */
    const float small[8] = { -50, -48, -32, -24, -27, -26, -45, -46 };
    ds41_route(&hp, small, eq_b, ids, wts);
    assert(ids[0] == 3 && ids[1] == 5 && ids[2] == 4);
    double denom = 1e-20;
    for (int j = 0; j < 3; ++j) denom += sqrt(log1p(exp(small[ids[j]])));
    for (int j = 0; j < 3; ++j)
        assert(fabs(wts[j] - 1.5 * sqrt(log1p(exp(small[ids[j]]))) / denom) < 1e-6);
    assert(fabsf(ds41_route_weight(1e-20f, 2e-20f, 1, 2, 1.5f) - 0.5f) < 1e-6f);
    assert(ds41_route_weight(2, 2, 1, 1, 0) == 2);
    const float tiny_l[8] = { -100, -100, -100, -100, -100, -100, -100, -100 };
    ds41_route(&hp, tiny_l, eq_b, ids, wts);
    for (int j = 0; j < 3; ++j) assert(isfinite(wts[j]) && wts[j] >= 0.0f);

    /* Unnormalized weights (w_norm = false). */
    hp.w_norm = false;
    ds41_route(&hp, logits, bias, ids, wts);
    assert(ids[0] == 2 && fabsf(wts[0] - raw0 * 1.5f) < 1e-6f);

    /* SwiGLU with DeepSeek-V4 clamp (10.0): silu(min(g, 10)) * clamp(u, -10, 10). */
    float silu15 = 1.5f / (1.0f + expf(-1.5f));
    float silu10 = 10.0f / (1.0f + expf(-10.0f));
    float silu1  = 1.0f / (1.0f + expf(-1.0f));
    assert(fabsf(ds41_swiglu(1.5f, -2.0f, 10.0f) - silu15 * (-2.0f)) < 1e-6f);
    assert(fabsf(ds41_swiglu(50.0f, 2.0f, 10.0f) - silu10 * 2.0f) < 1e-6f);   /* g upper-clamped */
    assert(fabsf(ds41_swiglu(-50.0f, 2.0f, 10.0f)) < 1e-12f);                  /* g NOT lower-clamped */
    assert(fabsf(ds41_swiglu(1.0f, 99.0f, 10.0f) - silu1 * 10.0f) < 1e-6f);    /* u upper-clamped */
    assert(fabsf(ds41_swiglu(1.0f, -99.0f, 10.0f) - silu1 * (-10.0f)) < 1e-6f);/* u lower-clamped */
    float silu15_raw = 15.0f / (1.0f + expf(-15.0f));
    assert(fabsf(ds41_swiglu(15.0f, 20.0f, 0.0f) - silu15_raw * 20.0f) < 1e-5f);
    assert(ds41_swiglu(15, 20, 1e-6f) == ds41_swiglu(15, 20, 0));

    printf("  [PASS] test_router_and_swiglu (gating=4, un-biased norm*1.5, SwiGLU clamp=10.0)\n");
}

/* ==========================================================================
 * 5. RoPE/YaRN, top-k, compressed KV + sparse indexer + sliding window mask
 * ========================================================================== */

static void rm_tree_ds41(const char *dir) {
    char p[1024];
    for (int s = 1; s <= 3; ++s) {
        snprintf(p, sizeof(p), "%s/tiny-ds41-%05d-of-00003.gguf", dir, s);
        unlink(p);
    }
    rmdir(dir);
}

static void test_compressed_kv_indexer_and_swa(void) {
    /* (a) ds41_topk: ascending output, negative/-Inf handling, tie-breaking to lower idx. */
    const float sc[8] = { -1.0f, 2.5f, -INFINITY, 2.5f, 5.0f, 2.5f, 0.0f, -10.0f };
    int32_t sel[8];
    assert(ds41_topk(sc, 8, 0, sel) == 0);
    assert(ds41_topk(sc, 8, 3, sel) == 3);
    /* Largest is idx 4 (5.0), then ties at 2.5 -> idx 1 and idx 3 beat idx 5; ascending: 1, 3, 4. */
    assert(sel[0] == 1 && sel[1] == 3 && sel[2] == 4);
    assert(ds41_topk(sc, 8, 20, sel) == 8);
    for (int i = 0; i < 8; ++i) assert(sel[i] == i);
    assert(ds41_topk((float[]){-0.0f, 0.0f}, 2, 1, sel) == 1 && sel[0] == 0);

    /* (b) Plain RoPE vs YaRN RoPE + forward/inverse ds41_rope_pair round-trip. */
    ds41_hparams_t hp_r = {
        .n_rot = 16, .rope_base = 10000.0f, .comp_rope_base = 160000.0f,
        .yarn_factor = 16.0f, .yarn_orig_ctx = 64, .yarn_beta_fast = 32.0f,
        .yarn_beta_slow = 1.0f, .yarn_ext = 1.0f,
    };
    float cs0[16], cs_raw[16], cs_comp[16];
    ds41_rope_table(&hp_r, false, 0, cs0);
    for (int i = 0; i < 8; ++i) assert(fabsf(cs0[i] - 1.0f) < 1e-6f && fabsf(cs0[8 + i]) < 1e-6f);
    ds41_rope_table(&hp_r, false, 7, cs_raw);
    ds41_rope_table(&hp_r, true, 7, cs_comp);
    bool differs = false;
    for (int i = 0; i < 8; ++i) {
        assert(fabsf(cs_raw[i] * cs_raw[i] + cs_raw[8 + i] * cs_raw[8 + i] - 1.0f) < 1e-5f);
        assert(fabsf(cs_comp[i] * cs_comp[i] + cs_comp[8 + i] * cs_comp[8 + i] - 1.0f) < 1e-5f);
        if (fabsf(cs_raw[i] - cs_comp[i]) > 1e-3f) differs = true;
        float a = 1.25f + 0.1f * (float)i, b = -0.75f + 0.2f * (float)i;
        float a0 = a, b0 = b;
        ds41_rope_pair(&a, &b, cs_comp[i], cs_comp[8 + i], 0);
        ds41_rope_pair(&a, &b, cs_comp[i], cs_comp[8 + i], 1);
        assert(fabsf(a - a0) < 1e-5f && fabsf(b - b0) < 1e-5f);
    }
    assert(differs);
    /* GGML_ROPE_TYPE_NORMAL: table halves contain cos and sin, but the
     * rotated channels are adjacent. A round trip alone cannot catch this. */
    float rot_vec[] = {10, 20, 1, 2, 3, 4, 5, 6};
    const float cs[] = {0, -1, 0, 1, 0, -1};
    ds41_rope_normal(rot_vec + 2, cs, 6, 0);
    assert(!memcmp(rot_vec, (float[]){10, 20, -2, 1, -3, -4, 6, -5}, sizeof(rot_vec)));
    ds41_rope_normal(rot_vec + 2, cs, 6, 1);
    assert(!memcmp(rot_vec, (float[]){10, 20, 1, 2, 3, 4, 5, 6}, sizeof(rot_vec)));

    /* (c) Full tiny DS4.1 model: verify CSA (ratio=2), HCA (ratio=1), candidate blocks
     *     (cand_src=4, cand_bs=2, cand_topk=2), and sliding window (n_swa=8) over 14 tokens. */
    char dir[] = "ds41-kv-XXXXXX";
    assert(mkdtemp(dir) != NULL);
    char path[1024];
    assert(fx_write_ds41(dir, 1337, path, sizeof(path)) == 0);

    gzla_gguf_t g;
    ds41_hparams_t hp;
    ds41_shard_t sh;
    ds41_weights_t w;
    ds41_cpu_t cpu;
    assert(gzla_gguf_open(path, &g) == 0);
    assert(ds41_hparams_load(&hp, &g, false) == 0);
    assert(ds41_shard_plan(&sh, &hp, &g, 0, 1) == 0);
    assert(ds41_weights_bind(&w, &hp, &sh, &g) == 0);
    assert(ds41_cpu_init(&cpu, &hp, &w, &sh, NULL, 32) == 0);

    /* Verify topology parsed from fixture. */
    assert(hp.n_layer == FX_L && hp.n_swa == FX_SWA && hp.cand_src == 4 && hp.cand_bs == 2 && hp.cand_topk == 2);
    assert(hp.ratio[0] == 0 && hp.ratio[1] == 0 && hp.ratio[2] == 2 && hp.ratio[3] == 2 && hp.ratio[4] == 1 && hp.ratio[5] == 1);
    assert(hp.kv_src[2] == 2 && hp.kv_src[3] == 2 && hp.kv_src[4] == 4 && hp.kv_src[5] == 4);
    assert(hp.topk_src[2] == 2 && hp.topk_src[3] == 2 && hp.topk_src[4] == 4 && hp.topk_src[5] == 5);
    assert(cpu.rows[3] == NULL && cpu.sel[3] == NULL);

    float logits[FX_VOCAB];
    for (uint32_t t = 0; t < 14; ++t) {
        /* Before step t >= FX_SWA, poison the raw slot about to be overwritten (t % FX_SWA)
         * with NaN to prove the sliding window never reads expired positions. */
        if (t >= FX_SWA) {
            uint32_t slot = t % FX_SWA;
            for (uint32_t il = 0; il < FX_L; ++il)
                for (uint32_t d = 0; d < FX_HD; ++d)
                    cpu.raw[il][(size_t)slot * FX_HD + d] = NAN;
        }
        int32_t tok = (int32_t)((t * 5u + 7u) % FX_VOCAB);
        assert(ds41_cpu_forward(&cpu, tok, logits) == 0);
        for (uint32_t v = 0; v < FX_VOCAB; ++v) assert(isfinite(logits[v]));

        /* Independent CPU llama.cpp 3f4c934b95, seed 1337, weights lifted
         * with GGML to_float, F32 cache, one token per batch. Include the
         * first CSA row and first SWA wrap to catch shared CPU/GPU errors. */
        if (t == 1 || t == 8) {
            const unsigned cols[] = {0, 1, 7, 28, 42, 63};
            const float expected[][6] = {
                {-2.27914524f, 2.69770098f, -0.883825362f, 2.83290672f, 1.07909632f, 0.537231922f},
                {-2.12939715f, 2.88429642f, -1.19846463f, 2.69016981f, 1.08189476f, 0.581220806f},
            };
            for (unsigned i = 0; i < 6; ++i) assert(fabsf(logits[cols[i]] - expected[t == 8][i]) < 1e-5f);
        }

        if (t == 0) {
            /* ratio=2 has 0 visible compressed rows at pos=0; ratio=1 has 1. */
            assert(cpu.n_sel[2] == 0 && cpu.n_sel[4] == 1 && cpu.sel[4][0] == 0 && cpu.n_sel[5] == 1);
        } else if (t == 1) {
            /* ratio=2 emits its first compressed row at pos=1. */
            assert(cpu.n_sel[2] == 1 && cpu.sel[2][0] == 0);
        } else if (t == 13) {
            /* CSA layer 2: n_vis = 14/2 = 7, topk = 3 ascending in [0, 7). */
            assert(cpu.n_sel[2] == FX_IDX_TOPK);
            for (uint32_t j = 0; j < cpu.n_sel[2]; ++j) {
                assert(cpu.sel[2][j] >= 0 && cpu.sel[2][j] < 7);
                if (j) assert(cpu.sel[2][j] > cpu.sel[2][j - 1]);
            }
            /* HCA layer 4: n_vis = 14, n_blk = 7, cand_topk = 2; last block (6) always active! */
            assert(cpu.cand_active);
            uint32_t active_blocks = 0;
            for (uint32_t b = 0; b < 7; ++b) active_blocks += cpu.cand_flag[b] != 0;
            assert(active_blocks == hp.cand_topk && cpu.cand_flag[6] == 1);
            /* Layer 5 consumes layer 4's candidate mask: every selected row must lie in an active block. */
            assert(cpu.n_sel[4] == FX_IDX_TOPK && cpu.n_sel[5] == FX_IDX_TOPK);
            for (uint32_t j = 0; j < cpu.n_sel[5]; ++j) {
                int32_t idx = cpu.sel[5][j];
                assert(idx >= 0 && idx < 14);
                assert(cpu.cand_flag[(uint32_t)idx / hp.cand_bs] == 1);
                if (j) assert(idx > cpu.sel[5][j - 1]);
            }
        }
    }
    /* Overflowing max_ctx and invalid token IDs must fail cleanly. */
    assert(ds41_cpu_forward(&cpu, -1, logits) == -EINVAL);
    assert(ds41_cpu_forward(&cpu, FX_VOCAB, logits) == -EINVAL);

    ds41_cpu_free(&cpu);
    ds41_hparams_free(&hp);
    gzla_gguf_close(&g);
    rm_tree_ds41(dir);
    printf("  [PASS] test_compressed_kv_indexer_and_swa (RoPE/YaRN, CSA, HCA, cand blocks, SWA)\n");
}

/* ==========================================================================
 * 6. Full tiny-model TP=1 vs TP=2 loopback parity via ds41_fixture
 * ========================================================================== */

static int copy_file(const char *src, const char *dst) {
    FILE *in = fopen(src, "rb");
    if (!in) return -errno;
    FILE *out = fopen(dst, "wb");
    if (!out) { int e = -errno; fclose(in); return e; }
    uint8_t buf[16384];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), in)) > 0)
        if (fwrite(buf, 1, n, out) != n) { fclose(in); fclose(out); return -EIO; }
    int err = ferror(in) || fclose(out);
    fclose(in);
    return err ? -EIO : 0;
}

static int alloc_loopback_peer(char peer[32]) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -errno;
    struct sockaddr_in addr = { .sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK) };
    socklen_t len = sizeof(addr);
    if (bind(fd, (struct sockaddr *)&addr, len) || getsockname(fd, (struct sockaddr *)&addr, &len)) {
        int e = -errno;
        close(fd);
        return e;
    }
    snprintf(peer, 32, "127.0.0.1:%d", ntohs(addr.sin_port));
    close(fd);
    return 0;
}

typedef struct {
    const char     *r1_path;
    const char     *peer;
    const int32_t  *seq1;
    uint32_t        n1;
    const int32_t  *seq2;
    uint32_t        n2;
    uint64_t        expected_tag;
    float          *r1_last_engram;
    uint32_t        engram_floats;
} tp2_worker_arg_t;

static void *tp2_model_worker(void *arg) {
    tp2_worker_arg_t *a = arg;
    gzla_gguf_t g;
    ds41_hparams_t hp;
    ds41_shard_t sh;
    ds41_weights_t w;
    assert(gzla_gguf_open_ex(a->r1_path, &g, true) == 0);
    assert(g.n_missing == 1 && gzla_gguf_find(&g, "per_layer_token_embd.weight") == NULL);
    assert(ds41_hparams_load(&hp, &g, false) == 0);
    assert(ds41_geometry_tag(&hp, &g, 32) == a->expected_tag);
    assert(ds41_shard_plan(&sh, &hp, &g, 1, 2) == 0);
    assert(ds41_weights_bind(&w, &hp, &sh, &g) == 0);

    gzla_tp_config_t cfg = GZLA_TP_DEFAULTS;
    cfg.world_size = 2;
    cfg.rank = 1;
    cfg.peer = a->peer;
    cfg.transport = GZLA_TP_TCP;
    gzla_tp_t *tp = NULL;
    assert(gzla_tp_open(&tp, &cfg) == 0 && tp != NULL);
    assert(gzla_tp_agree(tp, ds41_geometry_tag(&hp, &g, 32)) == 0);

    ds41_cpu_t cpu;
    assert(ds41_cpu_init(&cpu, &hp, &w, &sh, tp, 32) == 0);
    for (uint32_t t = 0; t < a->n1; ++t) assert(ds41_cpu_forward(&cpu, a->seq1[t], NULL) == 0);
    memcpy(a->r1_last_engram, cpu.engram, a->engram_floats * sizeof(float));
    ds41_cpu_reset(&cpu);
    for (uint32_t t = 0; t < a->n2; ++t) assert(ds41_cpu_forward(&cpu, a->seq2[t], NULL) == 0);

    ds41_cpu_free(&cpu);
    /* Exercise the real command decoder, including both CPU collectives.
     * No KFD state is initialized or accessed by RESET, VERIFY, SHUTDOWN. */
    ds41_t *m = calloc(1, sizeof(*m));
    assert(m);
    m->hp = hp;
    m->sh = sh;
    m->wv = w;
    m->max_ctx = 32;
    m->tp = tp;
    assert(ds41_worker_loop(m) == 0);
    free(m);
    gzla_tp_close(tp);
    ds41_hparams_free(&hp);
    gzla_gguf_close(&g);
    return NULL;
}

static int32_t argmax_f32(const float *v, uint32_t n) {
    int32_t bi = 0;
    float bv = v[0];
    for (uint32_t i = 1; i < n; ++i) if (v[i] > bv) { bv = v[i]; bi = (int32_t)i; }
    return bi;
}

/* Mutate a single scalar in the private mapping of the synthetic fixture. */
static void reject_u32(gzla_gguf_t *g, const char *key, uint32_t replacement) {
    uint8_t *p = memmem(g->shard_bases[0], g->data_start, key, strlen(key));
    assert(p);
    p += strlen(key) + 4;
    uint32_t original;
    memcpy(&original, p, 4);
    memcpy(p, &replacement, 4);
    ds41_hparams_t hp;
    assert(ds41_hparams_load(&hp, g, false) == -EINVAL);
    memcpy(p, &original, 4);
}

static void test_ds41_loader_checks(gzla_gguf_t *g, const ds41_hparams_t *hp) {
    ds41_hparams_t other;
    ds41_shard_t sh;
    ds41_weights_t w;
    assert(!mprotect(g->shard_bases[0], g->shard_sizes[0], PROT_READ | PROT_WRITE));
    reject_u32(g, "deepseek41.attention.head_count_kv", 2);
    reject_u32(g, "deepseek41.attention.output_group_count", 0);
    reject_u32(g, "deepseek41.expert_gating_func", DS41_GATING_SIGMOID);
    reject_u32(g, "deepseek41.attention.layer_norm_rms_epsilon", 0x7fc00000u);
    reject_u32(g, "deepseek41.rope.scaling.factor", 0);
    reject_u32(g, "deepseek41.attention.indexer.top_k", UINT32_MAX);
    reject_u32(g, "deepseek41.attention.indexer.candidate_block_size", 0);
    reject_u32(g, "deepseek41.ple.heads_per_ngram", UINT32_MAX);
    const char *keys[] = {"deepseek41.ple.layers", "deepseek41.attention.kv_source_layers",
                          "deepseek41.attention.indexer.source_layers"};
    for (unsigned i = 0; i < 3; ++i) {
        gzla_gguf_array_t arr;
        assert(gzla_gguf_get_arr(g, keys[i], &arr) && arr.count >= 2 && arr.elem_type == GGUF_TYPE_UINT32);
        uint32_t orig[2], bad[2] = {i ? FX_L : 3, i ? 4 : 1};
        memcpy(orig, arr.data, sizeof(orig));
        memcpy((void *)arr.data, bad, sizeof(bad));
        assert(ds41_hparams_load(&other, g, false) == -EINVAL);
        memcpy((void *)arr.data, orig, sizeof(orig));
    }
    assert(!mprotect(g->shard_bases[0], g->shard_sizes[0], PROT_READ));
    g->n_vocab--;
    assert(ds41_hparams_load(&other, g, false) == -EINVAL);
    g->n_vocab++;
    gzla_gguf_t no_merges = *g;
    no_merges.bpe = NULL;
    assert(ds41_hparams_load(&other, &no_merges, false) == -EINVAL);
    assert(!ds41_shard_plan(&sh, hp, g, 0, 1));
    const char *norms[] = {"blk.2.attn_compressor_norm.weight", "blk.2.indexer.k_norm.weight"};
    for (unsigned i = 0; i < 2; ++i) {
        gzla_gguf_tensor_t *t = (gzla_gguf_tensor_t *)gzla_gguf_find(g, norms[i]);
        assert(t && t->type == GQ_F32);
        t->type = GQ_BF16;
        assert(ds41_weights_bind(&w, hp, &sh, g) == -EINVAL);
        t->type = GQ_F32;
    }
    gzla_gguf_tensor_t *out = (gzla_gguf_tensor_t *)gzla_gguf_find(g, "output.weight");
    out->ne[3] = 2;
    assert(ds41_weights_bind(&w, hp, &sh, g) == -EINVAL);
    out->ne[3] = 1;
    const uint64_t tag = ds41_geometry_tag(hp, g, 32);
    other = *hp;
    other.clamp_exp[1] += 0.25f;
    assert(ds41_geometry_tag(&other, g, 32) != tag);
    other = *hp;
    other.ratio[3] = 1;
    assert(ds41_geometry_tag(&other, g, 32) != tag);
    other = *hp;
    other.rms_eps *= 2;
    assert(ds41_geometry_tag(&other, g, 32) != tag);
    assert(ds41_geometry_tag(hp, g, 33) != tag);
    printf("  [PASS] test_ds41_loader_checks\n");
}

static void test_cpu_projection(void) {
    /* Large enough for the parallel branch, with a distinct Q6_K row
     * stride. Each row must match the serial kernel bit for bit. */
    enum { K = 1024, M = 1024 };
    uint64_t rng = 2371;
    size_t stride = gq_row_bytes(GQ_Q6_K, K) + 16;
    uint8_t *rows = malloc(M * stride);
    assert(rows);
    float hidden[K], logits[M];
    for (unsigned i = 0; i < K; ++i) hidden[i] = fx_uniform(&rng, -1, 1);
    for (unsigned r = 0; r < M; ++r) fx_random_blocks(&rng, GQ_Q6_K, rows + r * stride, K, 0.25f);
    ds41_weights_t w = {.output = {.data = rows, .type = GQ_Q6_K, .K = K, .M = M, .row_bytes = stride}};
    ds41_cpu_project(&w, hidden, logits);
    for (unsigned r = 0; r < M; ++r)
        assert(f32_bits_equal(logits[r], gq_dot_chunks(GQ_Q6_K, rows + r * stride, 0, K / 32, hidden)));
    free(rows);
    printf("  [PASS] test_cpu_projection\n");
}

static void test_ds41_tp1_vs_tp2_parity(void) {
    char dir0[] = "ds41-tp0-XXXXXX", dir1[] = "ds41-tp1-XXXXXX";
    assert(mkdtemp(dir0) && mkdtemp(dir1));
    char p0[1024], p1[1024], src[1100], dst[1100];
    assert(fx_write_ds41(dir0, 42, p0, sizeof(p0)) == 0);

    /* Dry-run validation for world=1 and world=2. */
    assert(ds41_dry_run(p0, 32, 1) == 0);
    assert(ds41_dry_run(p0, 32, 2) == 0);

    /* Rank-1 copy drops shard 3 (per_layer_token_embd.weight). */
    for (int s = 1; s <= 2; ++s) {
        snprintf(src, sizeof(src), "%s/tiny-ds41-%05d-of-00003.gguf", dir0, s);
        snprintf(dst, sizeof(dst), "%s/tiny-ds41-%05d-of-00003.gguf", dir1, s);
        assert(copy_file(src, dst) == 0);
    }
    snprintf(p1, sizeof(p1), "%s/tiny-ds41-00001-of-00003.gguf", dir1);

    /* Strict open on rank-1 copy must fail, and rank-0 bind without shard 3 must fail. */
    gzla_gguf_t g_miss;
    assert(gzla_gguf_open(p1, &g_miss) != 0);
    assert(gzla_gguf_open_ex(p1, &g_miss, true) == 0);
    ds41_hparams_t hp_miss;
    ds41_shard_t sh_miss;
    ds41_weights_t w_miss;
    assert(ds41_hparams_load(&hp_miss, &g_miss, false) == 0);
    assert(ds41_shard_plan(&sh_miss, &hp_miss, &g_miss, 0, 2) == 0);
    assert(ds41_weights_bind(&w_miss, &hp_miss, &sh_miss, &g_miss) == -ENOENT);
    ds41_hparams_free(&hp_miss);
    gzla_gguf_close(&g_miss);

    /* Load full model on rank 0. */
    gzla_gguf_t g0;
    ds41_hparams_t hp0;
    assert(gzla_gguf_open(p0, &g0) == 0);
    assert(ds41_hparams_load(&hp0, &g0, false) == 0);
    test_ds41_loader_checks(&g0, &hp0);
    uint64_t tag = ds41_geometry_tag(&hp0, &g0, 32);

    /* Sequence 1 crosses FX_SWA=8, ratio=2, dead engram token (FX_VOCAB-1), and cand blocks. */
    const int32_t seq1[12] = { 0, 6, 12, 18, 24, 63, 6, 12, 30, 36, 42, 18 };
    const int32_t seq2[4]  = { 0, 10, 20, 30 };

    /* --- TP=1 reference pass --- */
    ds41_shard_t sh1;
    ds41_weights_t w1;
    ds41_cpu_t cpu1;
    assert(ds41_shard_plan(&sh1, &hp0, &g0, 0, 1) == 0);
    assert(ds41_weights_bind(&w1, &hp0, &sh1, &g0) == 0);
    assert(ds41_cpu_init(&cpu1, &hp0, &w1, &sh1, NULL, 32) == 0);

    float logits1_a[12][FX_VOCAB], hidden1_a[12][FX_D];
    float logits1_b[4][FX_VOCAB],  hidden1_b[4][FX_D];
    for (uint32_t t = 0; t < 12; ++t) {
        assert(ds41_cpu_forward(&cpu1, seq1[t], logits1_a[t]) == 0);
        memcpy(hidden1_a[t], ds41_cpu_hidden(&cpu1), FX_D * sizeof(float));
    }
    ds41_cpu_reset(&cpu1);
    for (uint32_t t = 0; t < 4; ++t) {
        assert(ds41_cpu_forward(&cpu1, seq2[t], logits1_b[t]) == 0);
        memcpy(hidden1_b[t], ds41_cpu_hidden(&cpu1), FX_D * sizeof(float));
    }
    ds41_cpu_free(&cpu1);

    /* --- TP=2 loopback pass (rank 0 full shards, rank 1 missing shard 3) --- */
    char peer[32];
    assert(alloc_loopback_peer(peer) == 0);
    uint32_t ef = ds41_engram_floats(&hp0);
    float *r1_engram = calloc(ef, sizeof(float));
    assert(r1_engram);
    tp2_worker_arg_t warg = {
        .r1_path = p1, .peer = peer, .seq1 = seq1, .n1 = 12, .seq2 = seq2, .n2 = 4,
        .expected_tag = tag, .r1_last_engram = r1_engram, .engram_floats = ef,
    };
    pthread_t worker;
    assert(!pthread_create(&worker, NULL, tp2_model_worker, &warg));

    ds41_shard_t sh2;
    ds41_weights_t w2;
    assert(ds41_shard_plan(&sh2, &hp0, &g0, 0, 2) == 0);
    assert(ds41_weights_bind(&w2, &hp0, &sh2, &g0) == 0);

    gzla_tp_config_t cfg0 = GZLA_TP_DEFAULTS;
    cfg0.world_size = 2;
    cfg0.rank = 0;
    cfg0.peer = peer;
    cfg0.transport = GZLA_TP_TCP;
    gzla_tp_t *tp0 = NULL;
    assert(gzla_tp_open(&tp0, &cfg0) == 0 && tp0 != NULL);
    assert(gzla_tp_agree(tp0, tag) == 0);

    ds41_cpu_t cpu2;
    assert(ds41_cpu_init(&cpu2, &hp0, &w2, &sh2, tp0, 32) == 0);
    float logits2[FX_VOCAB];
    float max_ldiff = 0.0f, max_hdiff = 0.0f;
    for (uint32_t t = 0; t < 12; ++t) {
        assert(ds41_cpu_forward(&cpu2, seq1[t], logits2) == 0);
        assert(argmax_f32(logits2, FX_VOCAB) == argmax_f32(logits1_a[t], FX_VOCAB));
        for (uint32_t v = 0; v < FX_VOCAB; ++v) {
            float d = fabsf(logits2[v] - logits1_a[t][v]);
            if (d > max_ldiff) max_ldiff = d;
            assert(d < 1e-4f);
        }
        const float *h2 = ds41_cpu_hidden(&cpu2);
        for (uint32_t i = 0; i < FX_D; ++i) {
            float d = fabsf(h2[i] - hidden1_a[t][i]);
            if (d > max_hdiff) max_hdiff = d;
            assert(d < 1e-4f);
        }
    }
    float *r0_engram = malloc(ef * sizeof(float));
    assert(r0_engram);
    memcpy(r0_engram, cpu2.engram, ef * sizeof(float));

    ds41_cpu_reset(&cpu2);
    for (uint32_t t = 0; t < 4; ++t) {
        assert(ds41_cpu_forward(&cpu2, seq2[t], logits2) == 0);
        assert(argmax_f32(logits2, FX_VOCAB) == argmax_f32(logits1_b[t], FX_VOCAB));
        for (uint32_t v = 0; v < FX_VOCAB; ++v) assert(fabsf(logits2[v] - logits1_b[t][v]) < 1e-4f);
        const float *h2 = ds41_cpu_hidden(&cpu2);
        for (uint32_t i = 0; i < FX_D; ++i) assert(fabsf(h2[i] - hidden1_b[t][i]) < 1e-4f);
    }

    ds41_t *m = calloc(1, sizeof(*m));
    assert(m);
    m->hp = hp0;
    m->sh = sh2;
    m->wv = w2;
    m->max_ctx = 32;
    m->tp = tp0;
    double ma, mr;
    assert(!ds41_reset(m));
    assert(ds41_forward(m, -1, NULL, NULL) == -EINVAL);
    assert(ds41_prefill(m, (int32_t[]){0, FX_VOCAB}, 2, NULL, NULL) == -EINVAL && !m->pos);
    assert(ds41_verify(m, seq1, UINT32_MAX, &ma, &mr) == -EINVAL);
    assert(!ds41_verify_reference(m, seq1, 12, &logits1_a[0][0], &ma, &mr) && ma < 1e-4 && mr < 1e-4);
    assert(!ds41_reset(m));
    logits1_b[1][3] += 1.0f;
    assert(!ds41_verify_reference(m, seq2, 4, &logits1_b[0][0], &ma, &mr) && fabs(ma - 1) < 1e-4);
    assert(!gzla_tp_bcast_ctrl(tp0, GZLA_TP_SHUTDOWN, NULL, 0));
    assert(!pthread_join(worker, NULL));
    m->sh = sh1;
    m->wv = w1;
    m->tp = NULL;
    float saved = logits1_a[0][0];
    logits1_a[0][0] = INFINITY;
    assert(ds41_verify_reference(m, seq1, 1, logits1_a[0], &ma, &mr) == -ERANGE);
    logits1_a[0][0] = saved;
    float bad_row[FX_D] = {NAN};
    m->wv.output = (ds41_wv_t){.data = (uint8_t *)bad_row, .type = GQ_F32, .K = FX_D, .M = FX_VOCAB};
    assert(ds41_verify_reference(m, seq1, 1, logits1_a[0], &ma, &mr) == -ERANGE);
    free(m);
    /* Engram broadcast from rank 0 to rank 1 must be bit-exact. */
    assert(!memcmp(r0_engram, r1_engram, ef * sizeof(float)));
    free(r0_engram);
    free(r1_engram);
    ds41_cpu_free(&cpu2);
    gzla_tp_close(tp0);
    ds41_hparams_free(&hp0);
    gzla_gguf_close(&g0);
    rm_tree_ds41(dir0);
    rm_tree_ds41(dir1);
    printf("  [PASS] test_ds41_tp1_vs_tp2_parity (12+4 tok, rank-1 sans shard3, max_logit=%.2e max_hid=%.2e)\n",
           (double)max_ldiff, (double)max_hdiff);
}

/* ==========================================================================
 * 7. KFD AQL layout, faults, signal/exception/trap teardown (--wrap=ioctl)
 * ========================================================================== */

static void test_aql_packet_layout(void) {
    assert(GZLA_HSA_PKT_TYPE_INVALID == 1u);
    assert(sizeof(gzla_amd_queue_t) == 256 && _Alignof(gzla_amd_queue_t) == 64);
    assert(offsetof(gzla_amd_queue_t, queue_inactive_signal) == 0xc0);
    assert(offsetof(gzla_amd_queue_t, read_dispatch_id_field_base_byte_offset) == 0x88);
    assert(GZLA_SIGNAL_OFFSET >= sizeof(gzla_amd_queue_t) && GZLA_SIGNAL_OFFSET % 64 == 0);
    assert(sizeof(gzla_aql_dispatch_pkt_t) == 64);
    assert(sizeof(gzla_amd_signal_t) == 64);
    uint16_t h = gzla_aql_header(GZLA_HSA_PKT_TYPE_KERNEL_DISPATCH, true,
                                 GZLA_HSA_FENCE_SCOPE_SYSTEM, GZLA_HSA_FENCE_SCOPE_SYSTEM);
    assert((h & 0xFFu) == 2u);
    assert(((h >> 8) & 1u) == 1u);
    assert(((h >> 9) & 3u) == 2u);
    assert(((h >> 11) & 3u) == 2u);
    printf("  [PASS] test_aql_packet_layout\n");
}

static int submit_pkt(gzla_kfd_t *c, const void *args, size_t n, gzla_amd_signal_t *sig) {
    gzla_kernel_t k = { .kernel_object = 64, .kernarg_size = (uint32_t)n };
    return gzla_kfd_dispatch_async(c, &k, 32, 2, 1, 32, 1, 1, args, n, sig);
}

static void test_aql_faults(void) {
    gzla_aql_dispatch_pkt_t ring[4] = {0};
    gzla_amd_signal_t sig = {0};
    uint64_t rptr_val = 0, wptr_val = 0, bell = 99;
    uint8_t ka[1024] = {0}, arg = 42;
    gzla_kfd_t fresh = {
        .queue_created = true, .ring_slots = 4, .ring_buf.ptr = ring,
        .kernarg_base = ka, .kernarg_cap = sizeof(ka), .signal = &sig,
        .rptr = &rptr_val, .wptr = &wptr_val, .doorbell = &bell,
    };
    gzla_kfd_t c = fresh;
    gzla_kernel_t k = { .kernel_object = 64, .kernarg_size = 2 };
    assert(gzla_kfd_dispatch_async(&c, &k, 32, 1, 1, 32, 1, 1, &arg, 1, &sig) == -EINVAL);
    assert(c.faulted && !c.write_idx && !wptr_val && bell == 99 && !ka[0] &&
           !ring[0].header_setup && !ring[0].kernel_object && !sig.value);
    uint8_t args[40] = {0};
    const size_t bad_sizes[] = { 27, 29, 31, 33, 40 };
    k.kernarg_size = 28;
    for (unsigned i = 0; i < sizeof(bad_sizes) / sizeof(*bad_sizes); ++i) {
        c = fresh;
        assert(gzla_kfd_dispatch_async(&c, &k, 32, 1, 1, 32, 1, 1, args, bad_sizes[i], &sig) == -EINVAL);
        assert(c.faulted && !wptr_val && bell == 99 && !sig.value);
    }
    c = fresh;
    k.kernarg_size = 8;
    assert(gzla_kfd_dispatch_async(&c, &k, 32, 1, 1, 32, 1, 1, args, 32, &sig) == -EINVAL);
    c = fresh;
    assert(submit_pkt(&c, &arg, 257, NULL) == -EINVAL && c.faulted);
    assert(submit_pkt(&c, &arg, 1, &sig) == -EINVAL);
    assert(!wptr_val && bell == 99 && !ka[0] && !sig.value);
    c = fresh;
    assert(submit_pkt(&c, NULL, 1, NULL) == -EINVAL && c.faulted);
    c = fresh;
    rptr_val = 1;
    assert(submit_pkt(&c, &arg, 1, NULL) == -EIO && c.last_error == -EIO);
    rptr_val = 0;
    assert(submit_pkt(&c, NULL, 0, NULL) == -EIO && !wptr_val);
    c = fresh;
    gzla_kfd_mark_cpu_write(&c);
    assert(!submit_pkt(&c, &arg, 1, NULL) && !submit_pkt(&c, &arg, 1, NULL));
    assert(ring[0].setup == 2 && (ring[0].header & 255u) == 2u);
    assert(((ring[0].header >> 9) & 3u) == GZLA_HSA_FENCE_SCOPE_SYSTEM);
    assert(((ring[1].header >> 9) & 3u) == GZLA_HSA_FENCE_SCOPE_AGENT);
    assert(ka[0] == arg && ka[256] == arg);
    assert(!submit_pkt(&c, NULL, 0, &sig) && sig.value == 1 && wptr_val == 3 && bell == 2);
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -ETIMEDOUT);
    sig.value = 0;
    assert(submit_pkt(&c, NULL, 0, &sig) == -ETIMEDOUT && c.faulted && wptr_val == 3 && bell == 2);
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -ETIMEDOUT);
    c = fresh;
    assert(!submit_pkt(&c, &arg, 1, &sig));
    assert(((ring[0].header >> 11) & 3u) == GZLA_HSA_FENCE_SCOPE_SYSTEM);
    sig.value = 0;
    assert(!gzla_kfd_wait_signal(&c, &sig, 100));
    assert(!submit_pkt(&c, &arg, 1, NULL));
    assert(((ring[1].header >> 9) & 3u) == GZLA_HSA_FENCE_SCOPE_SYSTEM);
    c = fresh;
    for (unsigned i = 0; i < 4; ++i) {
        assert(!submit_pkt(&c, &arg, 1, NULL));
        rptr_val = i + 1;
    }
    assert(submit_pkt(&c, NULL, 0, NULL) == -EIO); /* fetched, not completed */
    c = fresh;
    c.write_idx = c.last_read = 2;
    rptr_val = 1;
    assert(submit_pkt(&c, NULL, 0, NULL) == -EIO); /* read pointer regressed */
    c = fresh;
    c.write_idx = wptr_val = 3;
    c.window_timeout_us = 10;
    rptr_val = 0;
    assert(submit_pkt(&c, NULL, 0, NULL) == -ETIMEDOUT && wptr_val == 3 && bell == 2);
    printf("  [PASS] test_aql_faults\n");
}

/* No real ioctls in the host suite. Check the state at the ioctl boundary. */
static gzla_amd_signal_t *late_signal;
static unsigned destroys, polls, poll_result;
static unsigned expected_events = 2, empty_polls;
static int poll_error, destroy_error;
static uint32_t *trap_on_poll;

int __wrap_ioctl(int fd, unsigned long op, ...) {
    assert(fd == -1);
    if (op == AMDKFD_IOC_DESTROY_QUEUE) {
        if (late_signal) assert(!__atomic_load_n(&late_signal->value, __ATOMIC_ACQUIRE));
        ++destroys;
        if (destroy_error) { errno = destroy_error; return -1; }
        return 0;
    }
    assert(op == AMDKFD_IOC_WAIT_EVENTS);
    va_list ap;
    va_start(ap, op);
    struct kfd_ioctl_wait_events_args *wait = va_arg(ap, struct kfd_ioctl_wait_events_args *);
    va_end(ap);
    struct kfd_event_data *events = (void *)(uintptr_t)wait->events_ptr;
    assert(!wait->timeout && !wait->wait_for_all && wait->num_events == expected_events);
    assert(events[0].event_id == 17 && (expected_events == 1 || events[1].event_id == 24));
    ++polls;
    if (trap_on_poll) __atomic_fetch_or(trap_on_poll, 2u, __ATOMIC_RELEASE);
    if (poll_error) {
        errno = poll_error;
        poll_error = 0;
        return -1;
    }
    wait->wait_result = empty_polls ? KFD_IOC_WAIT_RESULT_TIMEOUT : poll_result;
    if (empty_polls) --empty_polls;
    return 0;
}

static void *complete_late(void *arg) {
    gzla_amd_signal_t *sig = arg;
    usleep(20000);
    __atomic_store_n(&sig->value, 0, __ATOMIC_RELEASE);
    return NULL;
}

static void test_late_signal(void) {
    assert(!setenv("GZLA_TIMEOUT_SCALE", "2", 1));
    assert(gzla_kfd_deadline_us(1000, 8, 200) == 5200);
    assert(!setenv("GZLA_TIMEOUT_SCALE", "nan", 1));
    assert(gzla_kfd_deadline_us(1000, 1, 0) == 1000);
    unsetenv("GZLA_TIMEOUT_SCALE");
    assert(!setenv("GZLA_QUEUE_GRACE_S", "2", 1));
    gzla_amd_signal_t sig = { .value = 1 };
    uint64_t rptr_val = 1;
    gzla_kfd_t c = {
        .kfd_fd = -1, .queue_created = true, .pending = &sig,
        .write_idx = 1, .rptr = &rptr_val,
    };
    assert(gzla_kfd_wait_signal(&c, &sig, 100) == -ETIMEDOUT && c.pending == &sig);
    late_signal = &sig;
    pthread_t worker;
    assert(!pthread_create(&worker, NULL, complete_late, &sig));
    assert(!gzla_kfd_destroy_queue(&c));
    assert(!pthread_join(worker, NULL));
    assert(destroys == 1 && !c.queue_created && !c.pending && c.faulted && c.completed_idx == 1);
    late_signal = NULL;
    unsetenv("GZLA_QUEUE_GRACE_S");
    printf("  [PASS] test_late_signal\n");
}

static void test_drain_faults(void) {
    gzla_amd_signal_t sig = {0};
    uint32_t flag = 0;
    gzla_kfd_t clean = {
        .kfd_fd = -1, .fault_flag = &flag, .pending = &sig,
        .exception_count = 2, .exception_ids = { 17, 24 },
    };
    gzla_kfd_t c = clean;
    poll_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
    assert(!gzla_kfd_wait_signal(&c, &sig, 1) && polls == 1);
    c = clean;
    flag = 1;
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -EIO && c.faulted);
    flag = 0;
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -EIO && polls == 2);
    c = clean;
    poll_result = KFD_IOC_WAIT_RESULT_COMPLETE;
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -EIO && c.faulted && c.hw_exception && polls == 3);
    c = clean;
    poll_result = KFD_IOC_WAIT_RESULT_FAIL;
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -EIO && c.faulted && c.hw_exception && polls == 4);
    c = clean;
    poll_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
    flag = 2;
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -EIO && c.faulted && !c.hw_exception);
    printf("  [PASS] test_drain_faults\n");
}

static void test_exception_teardown(void) {
    gzla_amd_signal_t sig = { .value = 1 };
    gzla_kfd_t busy = {
        .kfd_fd = -1, .queue_created = true, .pending = &sig, .write_idx = 1,
        .exception_count = 1, .exception_ids = { 17 },
    };
    expected_events = 1;
    polls = destroys = 0;
    poll_error = EINTR;
    poll_result = KFD_IOC_WAIT_RESULT_COMPLETE;
    assert(!setenv("GZLA_QUEUE_GRACE_S", "1", 1));
    gzla_kfd_t c = busy;
    assert(gzla_kfd_wait_signal(&c, &sig, 1000000) == -EIO);
    assert(c.hw_exception && c.pending == &sig && polls == 2 && c.window_elapsed_us < 1000000);
    assert(!gzla_kfd_destroy_queue(&c) && !c.pending && destroys == 1 && polls == 2);
    c = busy;
    poll_error = EIO;
    assert(gzla_kfd_wait_signal(&c, &sig, 1) == -EIO && c.hw_exception);
    assert(!gzla_kfd_destroy_queue(&c) && destroys == 2 && polls == 3);
    c = busy;
    empty_polls = 1;
    assert(!gzla_kfd_destroy_queue(&c) && c.hw_exception && destroys == 3 && polls == 5);
    c = busy;
    assert(!setenv("GZLA_QUEUE_GRACE_S", "0", 1));
    assert(!gzla_kfd_destroy_queue(&c) && !c.hw_exception && destroys == 4 && polls == 5);
    assert(sig.value == 1 && !c.completed_idx);
    unsetenv("GZLA_QUEUE_GRACE_S");
    expected_events = 2;
    printf("  [PASS] test_exception_teardown\n");
}

static void test_trap_teardown(void) {
    uint32_t flag = 2;
    gzla_amd_signal_t sig = {0};
    gzla_kfd_t busy = {
        .kfd_fd = -1, .queue_created = true, .pending = &sig, .write_idx = 1,
        .fault_flag = &flag, .exception_count = 2, .exception_ids = { 17, 24 },
    };
    assert(!setenv("GZLA_QUEUE_GRACE_S", "1", 1));
    for (int pending = 0; pending <= 1; ++pending) {
        for (int event = 0; event <= 1; ++event) {
            gzla_kfd_t c = busy;
            sig.value = pending;
            flag = 2;
            polls = destroys = 0;
            poll_result = event ? KFD_IOC_WAIT_RESULT_COMPLETE : KFD_IOC_WAIT_RESULT_TIMEOUT;
            assert(gzla_kfd_wait_signal(&c, &sig, 100) == -EIO);
            assert(c.trap_fault && c.hw_exception == event && c.faulted && !!c.pending == pending);
            flag = 0;
            assert(!gzla_kfd_destroy_queue(&c) && destroys == 1 && polls == 1);
        }
    }
    poll_result = KFD_IOC_WAIT_RESULT_TIMEOUT;
    for (int during = 0; during <= 1; ++during) {
        gzla_kfd_t c = busy;
        polls = destroys = 0;
        flag = 0;
        assert(gzla_kfd_wait_signal(&c, &sig, 100) == -ETIMEDOUT);
        if (during) trap_on_poll = &flag;
        else flag = 2;
        destroy_error = EIO;
        assert(gzla_kfd_destroy_queue(&c) < 0 && c.queue_created && c.pending == &sig);
        assert(c.trap_fault && polls == 1u + (unsigned)during && destroys == 1);
        trap_on_poll = NULL;
        destroy_error = 0;
        assert(!gzla_kfd_destroy_queue(&c) && destroys == 2 && polls == 1u + (unsigned)during);
    }
    unsetenv("GZLA_QUEUE_GRACE_S");
    printf("  [PASS] test_trap_teardown (pending, retired, combined event, late trap, failed destroy)\n");
}

/* ==========================================================================
 * 8. HSACO ELF64 & kernel ABI descriptor validation
 * ========================================================================== */

static void test_bad_hsaco(void) {
    struct {
        Elf64_Ehdr e;
        Elf64_Phdr ph;
        Elf64_Shdr sh[3];
        Elf64_Sym sym[3];
        char strings[64];
        uint8_t kd[64];
        uint8_t text[260];
    } obj = {0};
    uint8_t *elf = (uint8_t *)&obj;
    Elf64_Ehdr *e = &obj.e;
    memcpy(e->e_ident, ELFMAG, SELFMAG);
    e->e_ident[EI_CLASS] = ELFCLASS64;
    e->e_ident[EI_DATA] = ELFDATA2LSB;
    e->e_ident[EI_OSABI] = 64;
    e->e_ident[EI_ABIVERSION] = 4;
    e->e_type = ET_DYN;
    e->e_machine = EM_AMDGPU;
    e->e_flags = 0x4a; /* gfx1151 */
    e->e_ehsize = sizeof(*e);
    e->e_phoff = (uint64_t)((uint8_t *)&obj.ph - elf);
    e->e_phnum = 1;
    e->e_phentsize = sizeof(obj.ph);
    e->e_shoff = (uint64_t)((uint8_t *)obj.sh - elf);
    e->e_shnum = 3;
    e->e_shentsize = sizeof(obj.sh[0]);
    obj.ph = (Elf64_Phdr){
        .p_type = PT_LOAD, .p_flags = PF_R | PF_X, .p_offset = (uint64_t)(obj.kd - elf),
        .p_vaddr = 192, .p_memsz = 324, .p_filesz = 324,
    };
    obj.sh[1] = (Elf64_Shdr){
        .sh_type = SHT_SYMTAB, .sh_offset = (uint64_t)((uint8_t *)&obj.sym - elf),
        .sh_size = sizeof(obj.sym), .sh_entsize = sizeof(obj.sym[0]), .sh_link = 2,
    };
    obj.sh[2] = (Elf64_Shdr){
        .sh_type = SHT_STRTAB, .sh_offset = (uint64_t)((uint8_t *)obj.strings - elf),
        .sh_size = sizeof(obj.strings),
    };
    obj.sym[0] = (Elf64_Sym){
        .st_value = 192, .st_name = 1, .st_shndx = 1,
        .st_info = ELF64_ST_INFO(STB_GLOBAL, STT_OBJECT), .st_size = 64,
    };
    obj.sym[1] = (Elf64_Sym){
        .st_value = 256, .st_name = 17, .st_shndx = 1,
        .st_info = ELF64_ST_INFO(STB_GLOBAL, STT_FUNC), .st_size = 4,
    };
    obj.sym[2] = obj.sym[1];
    obj.sym[2].st_name = 30;
    obj.sym[2].st_value = 512;
    memcpy(obj.strings + 1, "check_finite.kd\0check_finite\0bar", 33);
    /* Match src/kernel_abi_manifest.h entry for check_finite:
     * args=24, group=0, priv=0, properties=0x0408, rsrc1=0xe0af0000, rsrc2=0x0084, rsrc3=0x0020 */
    obj.kd[8]  = 24;   /* kernarg_size */
    obj.kd[16] = 64;   /* entry delta: 192 + 64 = 256 */
    obj.kd[44] = 0x20; /* rsrc3 */
    const uint32_t rsrc1 = 0xe0af0000u;
    memcpy(obj.kd + 48, &rsrc1, 4);
    obj.kd[52] = 0x84; /* rsrc2 */
    obj.kd[56] = 0x08; /* properties lo */
    obj.kd[57] = 0x04; /* properties hi */

#define FIND_KD() gzla_hsaco_find_kd_offset(elf, sizeof(obj), "check_finite", NULL, NULL, NULL, NULL)
    assert(FIND_KD() == 0);
    obj.kd[17] = 1; /* Aligned, executable, but points to bar. */
    assert(FIND_KD() == -5);
    obj.kd[17] = 0;
    obj.sym[0].st_size = 63;
    assert(FIND_KD() == -5);
    obj.sym[0].st_size = 64;
    obj.sym[0].st_info = ELF64_ST_INFO(STB_GLOBAL, STT_FUNC);
    assert(FIND_KD() == -5);
    obj.sym[0].st_info = ELF64_ST_INFO(STB_GLOBAL, STT_OBJECT);
    obj.sym[1].st_shndx = e->e_shnum;
    assert(FIND_KD() == -5);
    obj.sym[1].st_shndx = 1;
    obj.sym[1].st_size = 261; /* Function extends past executable segment. */
    assert(FIND_KD() == -5);
    obj.sym[1].st_size = 4;
    obj.kd[56] = 0;
    assert(FIND_KD() == -6);
    obj.kd[56] = 9;
    assert(FIND_KD() == -6);
    obj.kd[56] = 8;
    /* Every bit in RSRC3, RSRC1 and RSRC2 is bound, including reserved bits. */
    for (unsigned byte = 44; byte < 56; ++byte) {
        for (unsigned bit = 0; bit < 8; ++bit) {
            obj.kd[byte] ^= (uint8_t)(1u << bit);
            assert(FIND_KD() == -6);
            obj.kd[byte] ^= (uint8_t)(1u << bit);
        }
    }
    obj.kd[1] = 1; /* 256 bytes of unexpected fixed LDS */
    assert(FIND_KD() == -6);
    obj.kd[1] = 0;
    obj.kd[8] = 28; /* wrong kernarg size */
    assert(FIND_KD() == -6);
    obj.kd[8] = 24;
    gzla_hsaco_t mod = { .elf_copy = elf, .elf_size = sizeof(obj) };
    gzla_kernel_t k;
    assert(!gzla_hsaco_get_kernel(&mod, "check_finite", &k) && k.kernarg_size == 24);

    /* Missing or stale gzla_abi_hash must fail before GPU allocation. */
    char path[] = "test_abi_XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    gzla_kfd_t ctx = { .kfd_fd = -1 };
    assert(write(fd, elf, sizeof(obj)) == (ssize_t)sizeof(obj));
    assert(gzla_hsaco_load(&ctx, path, &mod) == -EINVAL && !mod.elf_copy);
    Elf64_Sym saved = obj.sym[0];
    strcpy(obj.strings + 40, "gzla_abi_hash");
    obj.sym[0] = (Elf64_Sym){
        .st_value = 224, .st_name = 40, .st_shndx = 1,
        .st_info = ELF64_ST_INFO(STB_GLOBAL, STT_OBJECT), .st_size = 8,
    };
    uint64_t hash = GZLA_ABI_HASH ^ 1u;
    memcpy(obj.kd + 32, &hash, 8);
    assert(pwrite(fd, elf, sizeof(obj), 0) == (ssize_t)sizeof(obj));
    assert(gzla_hsaco_load(&ctx, path, &mod) == -EINVAL && !mod.elf_copy);
    hash ^= 1u;
    memcpy(obj.kd + 32, &hash, 8);
    assert(pwrite(fd, elf, sizeof(obj), 0) == (ssize_t)sizeof(obj));
    assert(!gzla_hsaco_read(path, &mod));
    free(mod.elf_copy);
    close(fd);
    unlink(path);
    obj.sym[0] = saved;

    obj.kd[4] = 1; /* unexpected scratch */
    assert(FIND_KD() < 0);
    obj.kd[4] = 0;
    obj.ph.p_flags = PF_R;
    assert(FIND_KD() == -5);
    obj.ph.p_flags |= PF_X;
    obj.sym[0].st_value = 128;
    assert(FIND_KD() == -5);
    obj.sym[0].st_value = 192;
    obj.ph.p_filesz = 63;
    assert(FIND_KD() == -5);
    obj.ph.p_filesz = 325;
    assert(FIND_KD() < 0);
    obj.ph.p_filesz = 324;
    obj.strings[63] = 'x';
    assert(FIND_KD() < 0);
    obj.strings[63] = 0;
    e->e_phoff = UINT64_MAX - 7;
    assert(FIND_KD() < 0);
#undef FIND_KD
    printf("  [PASS] test_bad_hsaco\n");
}

/* ==========================================================================
 * 9. RDMA / TP config & loopback transport tests
 * ========================================================================== */

static void test_tp_config(void) {
    gzla_rdma_dev_t devs[4];
    assert(gzla_rdma_list_devices(devs, 4) >= 0);

    gzla_tp_config_t cfg = GZLA_TP_DEFAULTS;
    gzla_tp_t *link = NULL;
    float local[2] = { 1.0f, -2.0f };
    assert(!gzla_tp_open(&link, &cfg) && !link);
    assert(!strcmp(gzla_tp_transport(link), "local") && gzla_tp_rank(link) == 0);
    assert(!gzla_tp_agree(link, 12345));
    assert(!gzla_tp_allreduce_f32(link, local, 2) && local[0] == 1.0f && local[1] == -2.0f);
    assert(!gzla_tp_bcast_f32(link, local, 2) && local[0] == 1.0f && local[1] == -2.0f);
    assert(!gzla_tp_option(&cfg, "--tp-rank", "1") && gzla_tp_validate(&cfg));
    assert(!gzla_tp_option(&cfg, "--tp-world-size", "2") && gzla_tp_validate(&cfg));
    assert(!gzla_tp_option(&cfg, "--tp-peer", "localhost:12345"));
    assert(!gzla_tp_option(&cfg, "--tp-transport", "tcp") && !gzla_tp_validate(&cfg));
    assert(!gzla_tp_option(&cfg, "--tp-rank", "0") && gzla_tp_validate(&cfg));
    const char *bad[] = {
        ":80", "127.0.0.1", "127.0.0.1:0", "127.0.0.1:65536",
        "127.0.0.1:80x", "127.0.0.1:-2", "300.0.0.1:80",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
        cfg.peer = bad[i];
        assert(gzla_tp_validate(&cfg) == -EINVAL);
    }
    cfg.peer = "127.0.0.1:65535";
    assert(!gzla_tp_validate(&cfg));
    assert(gzla_tp_option(&cfg, "--tp-world-size", "3") == -EINVAL);
    assert(gzla_tp_option(&cfg, "--tp-rank", "2") == -EINVAL);
    assert(gzla_tp_option(&cfg, "--tp-rank", "0x") == -EINVAL);
    assert(gzla_tp_option(&cfg, "--tp-transport", "udp") == -EINVAL);
    assert(gzla_tp_option(&cfg, "--tp-gid-index", "-2") == -EINVAL);
    assert(gzla_tp_option(&cfg, "--tp-gid-index", "256") == -EINVAL);
    assert(!gzla_tp_option(&cfg, "--tp-gid-index", "-1"));
    assert(!gzla_tp_option(&cfg, "--tp-gid-index", "2") && gzla_tp_validate(&cfg));
    assert(!gzla_tp_option(&cfg, "--tp-rdma-dev", "irdma0"));
    assert(!gzla_tp_option(&cfg, "--tp-transport", "rdma"));
#ifdef GORGONZOLA_HAVE_IBVERBS
    assert(!gzla_tp_validate(&cfg));
#else
    assert(gzla_tp_validate(&cfg) == -ENOTSUP);
#endif
    printf("  [PASS] test_tp_config (CLI bounds, explicit RDMA and single-node identity)\n");
}

enum { TP_OK, TP_TAG_MISMATCH, TP_COUNT_MISMATCH, TP_OVERSIZE_CTRL, TP_DISCONNECT };
typedef struct { const char *peer; int rank, scenario; } tp_test_t;

static void *tp_thread(void *arg) {
    const tp_test_t *test = arg;
    gzla_tp_config_t cfg = GZLA_TP_DEFAULTS;
    cfg.world_size = 2;
    cfg.peer = test->peer;
    cfg.rank = test->rank;
    cfg.transport = GZLA_TP_TCP;
    gzla_tp_t *tp = NULL;
    assert(!gzla_tp_open(&tp, &cfg));
    assert(gzla_tp_rank(tp) == cfg.rank && !strcmp(gzla_tp_transport(tp), "tcp"));

    if (test->scenario == TP_TAG_MISMATCH) {
        assert(gzla_tp_agree(tp, 0x1000ull + (uint64_t)cfg.rank) == -EPROTO);
        gzla_tp_close(tp);
        return NULL;
    }
    assert(!gzla_tp_agree(tp, UINT64_C(0xdeadbeef12345678)));

    if (test->scenario == TP_COUNT_MISMATCH) {
        float x[2] = { 1, 2 };
        assert(gzla_tp_allreduce_f32(tp, x, (size_t)(1 + cfg.rank)) < 0);
        assert(gzla_tp_allreduce_f32(tp, x, 2) < 0);
        gzla_tp_close(tp);
        return NULL;
    }
    if (test->scenario == TP_OVERSIZE_CTRL || test->scenario == TP_DISCONNECT) {
        int32_t ids[2] = { 41, 42 };
        if (cfg.rank) {
            gzla_tp_cmd_t cmd;
            uint32_t n;
            int expected = test->scenario == TP_DISCONNECT ? -ECONNRESET : -EMSGSIZE;
            assert(gzla_tp_recv_ctrl(tp, &cmd, ids, 1, &n) == expected);
            assert(gzla_tp_recv_ctrl(tp, &cmd, ids, 2, &n) == expected);
        } else if (test->scenario == TP_OVERSIZE_CTRL) {
            assert(!gzla_tp_bcast_ctrl(tp, GZLA_TP_PREFILL, ids, 2));
        } else {
            assert(gzla_tp_abort(tp, -ENOMEM) == -ENOMEM);
            assert(gzla_tp_bcast_ctrl(tp, GZLA_TP_SHUTDOWN, NULL, 0) == -ENOMEM);
        }
        gzla_tp_close(tp);
        return NULL;
    }

    const size_t sizes[] = { 1, 64, 5120, 12288, (1u << 20) + 17 }; /* crosses 4 MiB CHUNK_BYTES */
    float *buf = malloc(sizes[4] * sizeof(float));
    assert(buf);
    assert(!gzla_tp_allreduce_f32(tp, NULL, 0));
    assert(gzla_tp_allreduce_f32(tp, NULL, 1) == -EINVAL);
    assert(!gzla_tp_bcast_f32(tp, NULL, 0));
    assert(gzla_tp_bcast_f32(tp, NULL, 1) == -EINVAL);
    assert(gzla_tp_bcast_ctrl(tp, GZLA_TP_FORWARD, NULL, 0) == -EINVAL);

    /* Bit-exact broadcast from rank 0 to rank 1 (as used for Engram rows). */
    for (size_t i = 0; i < 5120; ++i) buf[i] = cfg.rank ? -999.0f : sinf((float)i * 0.17f);
    assert(!gzla_tp_bcast_f32(tp, buf, 5120));
    for (size_t i = 0; i < 5120; ++i) assert(f32_bits_equal(buf[i], sinf((float)i * 0.17f)));
    buf[0] = cfg.rank ? 1.0f : -0.0f;
    assert(!gzla_tp_bcast_f32(tp, buf, 1) && f32_bits_equal(buf[0], -0.0f));

    enum { CTRL_MAX = 64 };
    const gzla_tp_cmd_t seq_cmds[] = {
        GZLA_TP_RESET, GZLA_TP_PREFILL, GZLA_TP_FORWARD, GZLA_TP_VERIFY, GZLA_TP_FORWARD, GZLA_TP_SHUTDOWN
    };
    for (size_t s = 0; s < sizeof(seq_cmds) / sizeof(*seq_cmds); ++s) {
        gzla_tp_cmd_t cmd = seq_cmds[s];
        uint32_t n = (cmd == GZLA_TP_PREFILL || cmd == GZLA_TP_VERIFY) ? 17u : (cmd == GZLA_TP_FORWARD ? 1u : 0u);
        int32_t ids[CTRL_MAX];
        if (!cfg.rank) {
            for (uint32_t i = 0; i < n; ++i) ids[i] = (int32_t)(s * 100 + i);
            assert(!gzla_tp_bcast_ctrl(tp, cmd, ids, n));
        } else {
            gzla_tp_cmd_t got;
            uint32_t received;
            assert(!gzla_tp_recv_ctrl(tp, &got, ids, CTRL_MAX, &received));
            assert(got == cmd && received == n);
            for (uint32_t i = 0; i < n; ++i) assert(ids[i] == (int32_t)(s * 100 + i));
        }
        if (!n) continue;
        for (size_t sz = 0; sz < sizeof(sizes) / sizeof(*sizes); ++sz) {
            size_t cnt = (s == 1 && sz == 4) ? sizes[4] : sizes[sz % 4];
            float base = (float)(s * 8 + sz);
            for (size_t i = 0; i < cnt; ++i)
                buf[i] = cfg.rank ? (float)(i % 257) - base : (float)(i % 101) + 2.0f * base;
            assert(!gzla_tp_allreduce_f32(tp, buf, cnt));
            for (size_t i = 0; i < cnt; ++i)
                assert(buf[i] == (float)(i % 257 + i % 101) + base);
        }
    }
    free(buf);
    gzla_tp_close(tp);
    return NULL;
}

static void test_tp_loopback(void) {
    for (int scenario = TP_OK; scenario <= TP_DISCONNECT; ++scenario) {
        char peer[32];
        assert(alloc_loopback_peer(peer) == 0);
        tp_test_t test[2] = { { peer, 0, scenario }, { peer, 1, scenario } };
        pthread_t worker;
        assert(!pthread_create(&worker, NULL, tp_thread, &test[1]));
        tp_thread(&test[0]);
        assert(!pthread_join(worker, NULL));
    }
    printf("  [PASS] test_tp_loopback (agree, bcast, ctrl, >4MiB chunked allreduce, faults)\n");
}

/* ==========================================================================
 * 10. GGUF bounds, intervals, split shards & DeepSeek-V4.1 tokenizer
 * ========================================================================== */

static void test_gguf_bounds(void) {
    const char *path = "test_bounds.gguf";
    struct { uint32_t rank, type; uint64_t k, rows, offset; } cases[] = {
        { 1, GQ_F32, 32, 0, 0 },                 /* exact fit */
        { 0, GQ_F32, 32, 0, 0 },                 /* rank 0 */
        { 1, GQ_F32, 33, 0, 0 },                 /* overflows 128-byte payload */
        { 1, GQ_F32, 1, 0, UINT64_MAX - 31 },    /* offset overflow */
        { 2, GQ_F32, UINT32_MAX, UINT32_MAX, 0 },/* dim overflow */
        { 1, GQ_Q8_0, 16, 0, 0 },                /* misaligned Q8_0 */
        { 1, GQ_Q6_K, 32, 0, 0 },                /* misaligned Q6_K */
        { 1, GQ_F16, 32, 0, 0 },                 /* unsupported F16 */
        { 1, 23, 256, 0, 0 },                    /* unsupported IQ4_XS */
        { 1, 999, 32, 0, 0 },                    /* unknown type */
    };
    for (unsigned i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        FILE *fp = fopen(path, "wb");
        assert(fp);
        uint32_t hdr[2] = { 0x46554747u, 3 };
        uint64_t counts[3] = { 1, 0, 1 };
        fwrite(hdr, sizeof(hdr), 1, fp);
        fwrite(counts, sizeof(counts), 1, fp);
        fputc('x', fp);
        fwrite(&cases[i].rank, 4, 1, fp);
        if (cases[i].rank) fwrite(&cases[i].k, 8, 1, fp);
        if (cases[i].rank == 2) fwrite(&cases[i].rows, 8, 1, fp);
        fwrite(&cases[i].type, 4, 1, fp);
        fwrite(&cases[i].offset, 8, 1, fp);
        assert(fseek(fp, ((ftell(fp) + 31) & ~31L) + 127, SEEK_SET) == 0);
        fputc(0, fp);
        fclose(fp);
        gzla_gguf_t g;
        assert((gzla_gguf_open(path, &g) == 0) == (i == 0));
        gzla_gguf_close(&g);
    }
    remove(path);
    printf("  [PASS] test_gguf_bounds\n");
}

static void test_gguf_intervals(void) {
    const char *path = "intervals.gguf";
    for (uint64_t off = 0; off <= 64; off += 32) {
        FILE *fp = fopen(path, "wb");
        assert(fp);
        uint32_t header[] = { 0x46554747u, 3 };
        uint64_t counts[] = { 2, 0 };
        fwrite(header, sizeof(header), 1, fp);
        fwrite(counts, sizeof(counts), 1, fp);
        for (int i = 0; i < 2; ++i) {
            uint64_t len = 1, elements = 16, offset = i ? 0 : off;
            uint32_t rank = 1, type = GQ_F32;
            fwrite(&len, 8, 1, fp);
            fputc('x' + i, fp);
            fwrite(&rank, 4, 1, fp);
            fwrite(&elements, 8, 1, fp);
            fwrite(&type, 4, 1, fp);
            fwrite(&offset, 8, 1, fp);
        }
        assert(!fseek(fp, ((ftell(fp) + 31) & ~31L) + 127, SEEK_SET));
        fputc(0, fp);
        fclose(fp);
        gzla_gguf_t g;
        assert((gzla_gguf_open(path, &g) == 0) == (off == 64));
        gzla_gguf_close(&g);
    }
    remove(path);
    printf("  [PASS] test_gguf_intervals\n");
}

static void test_gguf_split_and_ds41_tokens(void) {
    /* Split GGUF + duplicate rejection + DeepSeek-V4.1 control tokens. */
    fx_gguf_t *b = fx_new();
    assert(b);
    static const char *toks[] = {
        "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>",
        "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>",
        "<\xef\xbd\x9c" "User\xef\xbd\x9c>",
        "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>",
        "<think>", "</think>",
        ".", ".<", "Hello", "\xc4\xa0world", "!", "H", "e",
    };
    static const int32_t ttypes[] = { 3, 3, 3, 3, 4, 4, 1, 1, 1, 1, 1, 1, 1 };
    fx_kv_str(b, "general.architecture", "deepseek41");
    fx_kv_arr_str(b, "tokenizer.ggml.tokens", toks, sizeof(toks) / sizeof(*toks));
    fx_kv_arr_i32(b, "tokenizer.ggml.token_type", ttypes, sizeof(ttypes) / sizeof(*ttypes));
    fx_kv_u32(b, "tokenizer.ggml.bos_token_id", 0);
    fx_kv_u32(b, "tokenizer.ggml.eos_token_id", 1);
    float v0[4] = { 1.5f, 2.5f, 3.5f, 4.5f };
    float v1[4] = { -1.0f, 0.25f, 0.5f, 0.75f };
    fx_tensor(b, "t0", GQ_F32, 4, 1, 1, v0, sizeof(v0), 0);
    fx_tensor(b, "t1", GQ_F32, 4, 1, 1, v1, sizeof(v1), 1);
    assert(fx_write(b, "split_tok", 2) == 0);
    fx_free(b);

    gzla_gguf_t g;
    assert(gzla_gguf_open("split_tok-00001-of-00002.gguf", &g) == 0);
    assert(g.n_shards == 2 && g.split_count == 2 && g.n_tensors == 2);
    assert(gzla_gguf_find(&g, "t0") && ((const float *)gzla_gguf_find(&g, "t0")->data)[0] == 1.5f);
    assert(gzla_gguf_find(&g, "t1") && ((const float *)gzla_gguf_find(&g, "t1")->data)[3] == 0.75f);
    assert(gzla_gguf_is_special(&g, 0) && gzla_gguf_is_special(&g, 4) && !gzla_gguf_is_special(&g, 6));
    assert(gzla_gguf_find_token(&g, "<think>") == 4 && gzla_gguf_find_token(&g, "</think>") == 5);

    int32_t ids[16];
    const char *prompt =
        "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"
        "<\xef\xbd\x9c" "User\xef\xbd\x9c>Hello world!."
        "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c><think></think>";
    const int32_t expected[] = { 0, 2, 8, 9, 10, 6, 3, 4, 5 };
    assert(gzla_gguf_encode(&g, prompt, ids, 16) == 9);
    assert(!memcmp(ids, expected, sizeof(expected)));
    assert(gzla_gguf_encode(&g, ".<", ids, 16) == 1 && ids[0] == 7);
    ids[2] = 99;
    assert(gzla_gguf_encode(&g, "Hello world!", ids, 2) == -ENOSPC && ids[2] == 99);
    assert(gzla_gguf_encode(&g, "!", ids, 0) == -ENOSPC);
    char dec[64];
    assert(gzla_gguf_decode_token(&g, 4, dec, sizeof(dec)) == 7 && !strcmp(dec, "<think>"));
    assert(gzla_gguf_decode_token(&g, 9, dec, sizeof(dec)) == 6 && !strcmp(dec, " world"));
    gzla_gguf_close(&g);

    /* Removing shard 2: strict open fails, allow_missing succeeds with n_missing==1. */
    unlink("split_tok-00002-of-00002.gguf");
    assert(gzla_gguf_open("split_tok-00001-of-00002.gguf", &g) != 0);
    assert(gzla_gguf_open_ex("split_tok-00001-of-00002.gguf", &g, true) == 0);
    assert(g.n_missing == 1 && gzla_gguf_find(&g, "t0") && !gzla_gguf_find(&g, "t1"));
    gzla_gguf_close(&g);
    unlink("split_tok-00001-of-00002.gguf");

    /* Duplicate tensor across shards must be rejected. */
    b = fx_new();
    fx_tensor(b, "dup", GQ_F32, 4, 1, 1, v0, sizeof(v0), 0);
    fx_tensor(b, "dup", GQ_F32, 4, 1, 1, v1, sizeof(v1), 1);
    assert(fx_write(b, "split_dup", 2) == 0);
    fx_free(b);
    assert(gzla_gguf_open("split_dup-00001-of-00002.gguf", &g) != 0 && !g.tensors);
    unlink("split_dup-00001-of-00002.gguf");
    unlink("split_dup-00002-of-00002.gguf");
    printf("  [PASS] test_gguf_split_and_ds41_tokens\n");
}

/* ==========================================================================
 * 11. Server tests: HTTP framing, DeepSeek-V4.1 chat template, <think> split,
 *     stops, tokenize JSON, and logit sampling
 * ========================================================================== */

#define T_BOS  "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"
#define T_EOS  "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"
#define T_USER "<\xef\xbd\x9c" "User\xef\xbd\x9c>"
#define T_ASST "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>"
#define T_SYS "<｜System｜>"
#define T_BUDGET(n) T_SYS "Reasoning Effort: " #n " (range 1-100, the higher the value, the more thorough the reasoning)\n\n"

static void test_ds41_bpe(void) {
    const char *tokens[] = { T_BOS, T_EOS, T_USER, T_ASST, "<think>", "</think>",
        "a", "b", "c", "ab", "bc", "1", "2", "3", "4", "12", "123", "1234",
        "<", "t", "h", "i", "n", "k", ">", "Ġ", "Ġa", "aa" };
    int32_t types[sizeof(tokens) / sizeof(*tokens)];
    for (unsigned i = 0; i < sizeof(tokens) / sizeof(*tokens); ++i) types[i] = i < 4 ? 3 : i < 6 ? 4 : 1;
    const char *merges[] = {"b c", "a b", "1 2", "12 3", "123 4", "Ġ a", "a a"};
    fx_gguf_t *b = fx_new();
    fx_kv_str(b, "tokenizer.ggml.pre", "joyai-llm");
    fx_kv_arr_str(b, "tokenizer.ggml.tokens", tokens, sizeof(tokens) / sizeof(*tokens));
    fx_kv_arr_i32(b, "tokenizer.ggml.token_type", types, sizeof(types) / sizeof(*types));
    fx_kv_arr_str(b, "tokenizer.ggml.merges", merges, sizeof(merges) / sizeof(*merges));
    assert(!fx_write(b, "ranked", 1));
    fx_free(b);
    gzla_gguf_t g;
    assert(!gzla_gguf_open("ranked.gguf", &g));
    int32_t ids[128];
    assert(gzla_gguf_prompt_tokens(&g, "@0,6,10", ids, 3) == 3 && ids[2] == 10);
    assert(gzla_gguf_prompt_tokens(&g, "@0,6,10", ids, 2) == -ENOSPC);
    assert(gzla_gguf_prompt_tokens(&g, "@0,999", ids, 3) == -EINVAL);
    assert(gzla_gguf_prompt_tokens(&g, "@0,", ids, 3) == -EINVAL);
    FILE *fp = fopen("ranked.txt", "wb");
    assert(fp && fwrite("abc\0abc", 1, 7, fp) == 7 && !fclose(fp));
    assert(gzla_gguf_prompt_tokens(&g, "@file:ranked.txt", ids, 128) == -EINVAL);
    assert(!truncate("ranked.txt", 3));
    assert(gzla_gguf_prompt_tokens(&g, "@file:ranked.txt", ids, 128) == 2 && ids[0] == 6 && ids[1] == 10);
    unlink("ranked.txt");
    /* Higher-ranked bc beats ab, digits stop at triples, ties are leftmost. */
    assert(gzla_gguf_encode(&g, "abc1234 a<think>aaa", ids, 128) == 8);
    assert(!memcmp(ids, (int32_t[]){6, 10, 16, 14, 26, 4, 27, 6}, 8 * sizeof(*ids)));
    assert(gzla_gguf_encode(&g, "abc", ids, 1) == -ENOSPC);
    char long_a[130];
    memset(long_a, 'a', sizeof(long_a));
    assert(gzla_gguf_encode_text(&g, long_a, sizeof(long_a), ids, 128) == 65);
    for (int i = 0; i < 65; ++i) assert(ids[i] == 27);
    char buf[256];
    const char *body = "{\"enable_thinking\":false,\"messages\":[{\"role\":\"user\",\"content\":\"<think>\"}]}";
    assert(gzla_server_encode_chat(&g, body, buf, sizeof(buf), ids, 128) == 11);
    assert(!memcmp(ids, (int32_t[]){0, 2, 18, 19, 20, 21, 22, 23, 24, 3, 5}, 11 * sizeof(*ids)));
    assert(gzla_server_encode_chat(&g, body, buf, sizeof(buf), ids, 10) == -ENOSPC);
    gzla_gguf_close(&g);
    unlink("ranked.gguf");
    printf("  [PASS] test_ds41_bpe\n");
}

static void test_server_bad_requests(void) {
    const char *bad[] = {
        "{\"messages\":[}", "{\"stop\":[}", "{\"messages\":[{\"content\":[}]}",
        "{\"x\":]}", "{\"x\":[1,]}", "{\"x\":\"\\u0\"}", "{\"x\":1e}", "{\"x\":true",
    };
    char out[256];
    gzla_stop_list_t stops;
    for (unsigned i = 0; i < sizeof(bad) / sizeof(*bad); ++i) {
        assert(!gzla_server_build_prompt(bad[i], out, sizeof(out)));
        assert(!gzla_server_parse_stops(bad[i], &stops) && stops.count == 0);
        assert(!gzla_server_thinking_disabled(bad[i]));
    }
    size_t n;
#define LENGTH(s) gzla_server_body_length("POST / HTTP/1.1\r\nContent-Length: " s "\r\n\r\n", 100, &n)
    assert(LENGTH("100") == 0 && n == 100);
    assert(LENGTH("101") == 413 && LENGTH("184467440737095516160") == 413);
    assert(LENGTH("-1") == 400 && LENGTH("4x") == 400);
    assert(LENGTH("1\r\nContent-Length: 1") == 400);
    assert(gzla_server_body_length("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n", 100, &n) == 400);
#undef LENGTH
    /* System-only messages (no user turn) must fail. */
    assert(!gzla_server_build_prompt("{\"messages\":[{\"role\":\"system\",\"content\":\"hi\"}]}", out, sizeof(out)));
    const char *body = "{\"messages\":[{\"role\":\"u\"},{\"role\":\"v\"}]}";
    size_t prompt_len = gzla_server_build_prompt(body, out, sizeof(out));
    assert(prompt_len && strstr(out, T_ASST "<think>"));
    assert(gzla_server_build_prompt(body, out, prompt_len + 1) == prompt_len);
    assert(!gzla_server_build_prompt(body, out, prompt_len));
    assert(!gzla_server_build_prompt(body, out, 40));
    assert(!gzla_server_build_prompt(
        "{\"messages\":[{\"role\":\"u\",\"content\":\"a\\u0000b\"}]}", out, sizeof(out)));
    printf("  [PASS] test_server_bad_requests\n");
}

static void test_server_ds41_chat_template(void) {
    char out[4096];

    /* Default (thinking enabled): DeepSeek-V4.1 opens <think>. */
    const char *req_default = "{\"model\":\"ds41\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve\"}]}";
    assert(gzla_server_thinking_disabled(req_default) == false);
    assert(gzla_server_build_prompt(req_default, out, sizeof(out)) > 0);
    assert(strcmp(out, T_BOS T_BUDGET(75) T_USER "Solve" T_ASST "<think>") == 0);
    assert(gzla_server_chat_begin(out, strlen(out)) == GZLA_CHAT_PREFILLED);

    /* Top-level reasoning_effort: "off" / "none" -> closes </think>. */
    const char *req_off = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"reasoning_effort\":\"off\"}";
    assert(gzla_server_thinking_disabled(req_off) == true);
    assert(gzla_server_build_prompt(req_off, out, sizeof(out)) > 0);
    assert(strcmp(out, T_BOS T_USER "Hi" T_ASST "</think>") == 0);
    assert(gzla_server_chat_begin(out, strlen(out)) == GZLA_CHAT_START);

    assert(gzla_server_thinking_disabled(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"OK\"}],\"reasoning_effort\":\"none\"}") == true);
    assert(gzla_server_thinking_disabled(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"OK\"}],\"chat_template_kwargs\":{\"reasoning_effort\":\"off\"}}") == true);
    assert(gzla_server_thinking_disabled(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"OK\"}],\"chat_template_kwargs\":{\"enable_thinking\":false}}") == true);
    assert(gzla_server_thinking_disabled(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"OK\"}],\"chat_template_kwargs\":{\"thinking\":false}}") == true);
    assert(gzla_server_thinking_disabled(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"OK\"}],\"enable_thinking\":false}") == true);
    assert(gzla_server_thinking_disabled(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"OK\"}],\"reasoning_effort\":\"high\"}") == false);

    /* In-place system messages and replay without the leading reasoning block. */
    const char *req_multi =
        "{\"messages\":["
        "{\"role\":\"user\",\"content\":\"Q1\"},"
        "{\"role\":\"system\",\"content\":\"Sys.\"},"
        "{\"role\":\"assistant\",\"content\":\"<think>secret</think>\\n\\nA1\"},"
        "{\"role\":\"user\",\"content\":\"Q2\"}"
        "]}";
    assert(gzla_server_build_prompt(req_multi, out, sizeof(out)) > 0);
    assert(!strcmp(out, T_BOS T_BUDGET(75) T_USER "Q1" T_SYS "Sys." T_ASST "</think>A1" T_EOS T_USER "Q2" T_ASST "<think>"));
    assert(gzla_server_build_prompt(
        "{\"reasoning_effort\":\"low\",\"messages\":[{\"role\":\"system\",\"content\":\"S\"},"
        "{\"role\":\"user\",\"content\":\"A\"},{\"role\":\"user\",\"content\":\"B\"},"
        "{\"role\":\"assistant\"},{\"role\":\"user\",\"content\":\"C\"}]}", out, sizeof(out)));
    assert(!strcmp(out, T_BOS T_BUDGET(50) "S" T_USER "A\n\nB" T_ASST "</think>" T_EOS T_USER "C" T_ASST "<think>"));
    assert(gzla_server_build_prompt(
        "{\"reasoning_effort\":37,\"messages\":[{\"role\":\"user\",\"content\":\"A\"},"
        "{\"role\":\"assistant\",\"content\":\"Use </think>\"},{\"role\":\"user\",\"content\":\"B\"}]}",
        out, sizeof(out)));
    assert(!strcmp(out, T_BOS T_BUDGET(37) T_USER "A" T_ASST "</think>Use </think>" T_EOS T_USER "B" T_ASST "<think>"));
    assert(gzla_server_build_prompt(
        "{\"enable_thinking\":false,\"reasoning_effort\":\"max\",\"messages\":[{\"role\":\"system\",\"content\":\"S\"},"
        "{\"role\":\"user\",\"content\":\"A\"}]}", out, sizeof(out)));
    assert(!strcmp(out, T_BOS T_SYS "S" T_USER "A" T_ASST "</think>"));

    /* False-match defense: JSON-like text inside user content. */
    const char *req_tricky = "{\"messages\":[{\"role\":\"user\",\"content\":\"Check \\\"reasoning_effort\\\": \\\"off\\\"!\"}],\"max_tokens\":32}";
    assert(gzla_server_thinking_disabled(req_tricky) == false);
    assert(gzla_server_build_prompt(req_tricky, out, sizeof(out)) > 0);
    assert(strstr(out, "\"reasoning_effort\": \"off\"") != NULL);
    assert(strstr(out, T_ASST "<think>") != NULL);

    /* Unicode escapes + surrogate pair. */
    const char *req_uni = "{\"messages\":[{\"role\":\"user\",\"content\":\"caf\\u00e9\\u2014\\uD83D\\uDE00\"}]}";
    assert(gzla_server_build_prompt(req_uni, out, sizeof(out)) > 0);
    assert(strstr(out, "caf\xC3\xA9\xE2\x80\x94\xF0\x9F\x98\x80") != NULL);

    /* Multimodal text parts array + escaped keys + duplicate key rejection. */
    const char *req_parts = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hello \"},{\"type\":\"text\",\"text\":\"world\"}]}],\"reasoning_effort\":\"none\"}";
    assert(gzla_server_build_prompt(req_parts, out, sizeof(out)) > 0);
    assert(strcmp(out, T_BOS T_USER "hello \n\nworld" T_ASST "</think>") == 0);
    const char *escaped = "{\"mess\\u0061ges\":[{\"r\\u006fle\":\"user\",\"c\\u006fntent\":["
                          "{\"te\\u0078t\":\"hello \"},{\"text\":\"world\"}]}],"
                          "\"chat_template_\\u006bwargs\":{\"enable_\\u0074hinking\":false}}";
    assert(gzla_server_thinking_disabled(escaped));
    assert(gzla_server_build_prompt(escaped, out, sizeof(out)) > 0);
    assert(strcmp(out, T_BOS T_USER "hello \n\nworld" T_ASST "</think>") == 0);
    assert(!gzla_server_build_prompt(
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"text\":\"x\",\"te\\u0078t\":\"y\"}]}]}",
        out, sizeof(out)));
    printf("  [PASS] test_server_ds41_chat_template\n");
}

/* Width zero is one JSON response; other widths exercise SSE chunking including
 * a final flush with no new bytes. Every delta must go to the right field. */
static void check_chat_parts(gzla_chat_phase_t start, const char *raw,
                             const char *reason, const char *answer) {
    size_t n = strlen(raw);
    for (size_t width = 0; width <= n; width++) {
        gzla_chat_phase_t phase = start;
        size_t fed = 0, used = 0, nr = 0, na = 0;
        bool final;
        do {
            final = width == 0 || fed == n;
            fed = final || width > n - fed ? n : fed + width;
            gzla_chat_parts_t p;
            used += gzla_server_split_chat(&phase, raw + used, fed - used, final, &p);
            assert(used <= fed);
            assert(((unsigned char)raw[used] & 0xc0u) != 0x80u); /* UTF-8 boundary */
            if (p.reasoning_len) {
                assert(!na && nr + p.reasoning_len <= strlen(reason));
                assert(!memcmp(reason + nr, p.reasoning, p.reasoning_len));
                nr += p.reasoning_len;
            }
            if (p.content_len) {
                assert(na + p.content_len <= strlen(answer));
                assert(!memcmp(answer + na, p.content, p.content_len));
                na += p.content_len;
            }
        } while (!final);
        assert(used == n && nr == strlen(reason) && na == strlen(answer));
    }
}

static void test_server_chat_split(void) {
    const char *closed  = T_BOS T_USER "<think>" T_ASST "</think>";
    const char *prefill = T_BOS T_USER "hi" T_ASST "<think>\n";
    assert(gzla_server_chat_begin(closed, strlen(closed)) == GZLA_CHAT_START);
    assert(gzla_server_chat_begin(prefill, strlen(prefill)) == GZLA_CHAT_PREFILLED);

    check_chat_parts(GZLA_CHAT_START, "<think>Use `def biggest(nums):`.</think>\n\ndef biggest(nums):\n    return max(nums)",
                     "Use `def biggest(nums):`.", "def biggest(nums):\n    return max(nums)");
    check_chat_parts(GZLA_CHAT_START, " \n<think>\nDraft {\"a\":0}</think>\r\n\r\n{\"a\":1}",
                     "Draft {\"a\":0}", "{\"a\":1}");
    check_chat_parts(GZLA_CHAT_PREFILLED, "plan</think>\n\n  answer", "plan", "  answer");
    check_chat_parts(GZLA_CHAT_PREFILLED, "<think>\nplan</think>answer", "plan", "answer");
    check_chat_parts(GZLA_CHAT_START, "<think>\xf0\x9f\x9a\xa2</think>\xe2\x9b\xb5", "\xf0\x9f\x9a\xa2", "\xe2\x9b\xb5");
    check_chat_parts(GZLA_CHAT_PREFILLED, "</think>\n42", "", "42");
    check_chat_parts(GZLA_CHAT_START, "<think>\n\n</think>\n\n42", "", "42");
    check_chat_parts(GZLA_CHAT_START, "<think>no answer yet</thi", "no answer yet</thi", "");
    check_chat_parts(GZLA_CHAT_PREFILLED, "no answer yet", "no answer yet", "");
    check_chat_parts(GZLA_CHAT_START, "<think>plan</think>\n", "plan", "");
    check_chat_parts(GZLA_CHAT_START, "  answer", "", "  answer");
    check_chat_parts(GZLA_CHAT_START, "  <thing> <think>literal</think>", "", "  <thing> <think>literal</think>");
    check_chat_parts(GZLA_CHAT_START, " <thi", "", " <thi");
    check_chat_parts(GZLA_CHAT_CONTENT, "<think>raw</think>", "", "<think>raw</think>");
    printf("  [PASS] test_server_chat_split\n");
}

static void test_server_stops_and_sampling(void) {
    gzla_stop_list_t stops;
    assert(gzla_server_parse_stops("{\"stop\":\"\\n\\n\"}", &stops));
    assert(stops.count == 1 && stops.lens[0] == 2 && !memcmp(stops.seqs[0], "\n\n", 2));
    assert(gzla_server_parse_stops("{\"st\\u006fp\":\"\\uD83D\\uDE00\"}", &stops));
    assert(stops.count == 1 && stops.lens[0] == 4 && !memcmp(stops.seqs[0], "\xf0\x9f\x98\x80", 4));
    assert(!gzla_server_parse_stops("{\"stop\":\"x\",\"st\\u006Fp\":null}", &stops));

    assert(gzla_server_parse_stops("{\"stop\":[\"###\",\"\\nUser:\",\"END\"]}", &stops));
    assert(stops.count == 3 && stops.max_len == 6);
    size_t pos = 999;
    assert(gzla_server_check_stop("hello END and ###", 17, &stops, &pos) == true && pos == 6);

    /* Streaming holdback across multi-token split stop sequence "###". */
    const char *pieces[] = { "Hi ", "there", "##", "# ignored" };
    char pending[128], emitted[128] = {0};
    size_t pend_len = 0, emit_len = 0;
    bool stopped = false;
    for (int i = 0; i < 4; i++) {
        size_t plen = strlen(pieces[i]);
        memcpy(pending + pend_len, pieces[i], plen);
        pend_len += plen;
        size_t mpos = 0;
        if (gzla_server_check_stop(pending, pend_len, &stops, &mpos)) {
            memcpy(emitted + emit_len, pending, mpos);
            emit_len += mpos;
            emitted[emit_len] = '\0';
            stopped = true;
            break;
        }
        size_t hold = gzla_server_stop_holdback(pending, pend_len, &stops);
        size_t safe = pend_len - hold;
        if (safe > 0) {
            memcpy(emitted + emit_len, pending, safe);
            emit_len += safe;
            emitted[emit_len] = '\0';
            memmove(pending, pending + safe, hold);
            pend_len = hold;
        }
    }
    assert(stopped && strcmp(emitted, "Hi there") == 0);

    /* Tokenize JSON formatting. */
    char *empty_json = gzla_server_format_tokens_json(NULL, 0);
    assert(empty_json && !strcmp(empty_json, "{\"tokens\":[]}"));
    free(empty_json);
    int32_t sample_toks[3] = { 0, 128803, 128804 };
    char *tok_json = gzla_server_format_tokens_json(sample_toks, 3);
    assert(tok_json && !strcmp(tok_json, "{\"tokens\":[0,128803,128804]}"));
    free(tok_json);

    /* Logit sampling: greedy, temperature+top_p, and NaN/Inf rejection. */
    float logits[3] = { -2.0f, 3.0f, 3.0f };
    assert(gzla_server_sample_logits(logits, 3, 0.0f, 1.0f) == 1);
    float uniform[128] = {0};
    bool reached_tail = false;
    for (int i = 0; i < 64; ++i)
        if (gzla_server_sample_logits(uniform, 128, 1.0f, 1.0f) >= 64) reached_tail = true;
    assert(reached_tail);
    assert(gzla_server_sample_logits(logits, 3, 1.0f, 0.01f) >= 0);
    assert(gzla_server_sample_logits(logits, 0, 0.0f, 1.0f) == -EINVAL);
    assert(gzla_server_sample_logits(logits, 3, NAN, 1.0f) == -EINVAL);
    const float bad[] = { NAN, INFINITY, -INFINITY };
    for (int i = 0; i < 3; ++i) {
        logits[2] = bad[i];
        assert(gzla_server_sample_logits(logits, 3, 0.0f, 1.0f) == -EIO);
        assert(gzla_server_sample_logits(logits, 3, 1.0f, 1.0f) == -EIO);
    }
    printf("  [PASS] test_server_stops_and_sampling\n");
}

int main(void) {
    char dir[] = "/tmp/gorgonzola-unit-XXXXXX";
    int cwd = open(".", O_DIRECTORY | O_RDONLY);
    assert(cwd >= 0 && mkdtemp(dir) && !chdir(dir));
    printf("Running Gorgonzola DS4.1 C unit tests...\n");

    test_quant_dequant_bitexact();
    test_mhc_sinkhorn_and_mixing();
    test_engram_hash_and_gate();
    test_router_and_swiglu();
    test_compressed_kv_indexer_and_swa();
    test_cpu_projection();
    test_ds41_tp1_vs_tp2_parity();

    test_aql_packet_layout();
    test_aql_faults();
    test_late_signal();
    test_drain_faults();
    test_exception_teardown();
    test_trap_teardown();
    test_bad_hsaco();
    test_tp_config();
    test_tp_loopback();
    test_gguf_bounds();
    test_gguf_intervals();
    test_gguf_split_and_ds41_tokens();
    test_ds41_bpe();
    test_server_bad_requests();
    test_server_ds41_chat_template();
    test_server_chat_split();
    test_server_stops_and_sampling();

    assert(!fchdir(cwd) && !close(cwd) && !rmdir(dir));
    printf("All DS4.1 C unit tests PASSED.\n");
    return 0;
}
