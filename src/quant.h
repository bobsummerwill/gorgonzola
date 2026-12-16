#ifndef GORGONZOLA_QUANT_H
#define GORGONZOLA_QUANT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../kernels/ds41_quant.h"

/*
 * Host side of the native GGML weight formats used by
 * DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS: Q8_0, Q6_K, Q5_K, Q2_K, IQ1_S,
 * IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, BF16 and F32. All decoding goes through
 * kernels/ds41_quant.h, the same code the gfx1151 kernels execute.
 */

/* GQ_TAB_BYTES of IQ grids + sign table, 4-byte aligned (uploaded once to GTT). */
const gq_u32 *gq_tables(void);

bool        gq_type_supported(uint32_t type);
const char *gq_type_name(uint32_t type);
/* Bytes for one row of K weights; 0 if unsupported or K is not block-aligned
 * (F32 and BF16 rows may have any length; dot products need K % 32 == 0). */
size_t      gq_row_bytes(uint32_t type, uint64_t K);

/* Dequantize a full row of K weights. Returns 0, or -EINVAL. */
int   gq_dequant_row(uint32_t type, const void *row, float *dst, uint32_t K);
/* Dot product of weights [32*c0, 32*c1) of a row with x[0 .. 32*(c1-c0)). */
float gq_dot_chunks(uint32_t type, const void *row, uint32_t c0, uint32_t c1, const float *x);
/* Expand chunk c of a row into out[32]. */
void  gq_deq_chunk(uint32_t type, const void *row, uint32_t c, float *out);

/* Deterministic random blocks of a supported type with finite, modest scales
 * (|w| ~ scale); xorshift64 state in *rng. Used by self-tests and fixtures. */
void  gq_random_blocks(uint64_t *rng, uint32_t type, void *dst, uint64_t n_elems, float scale);

/* Scalar conversions. */
float    gzla_fp16_to_f32(uint16_t h);
float    gzla_bf16_to_f32(uint16_t b);
uint16_t gzla_f32_to_fp16(float f);
uint16_t gzla_f32_to_bf16(float f);

#endif /* GORGONZOLA_QUANT_H */
