#ifndef GORGONZOLA_GZLA_H
#define GORGONZOLA_GZLA_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

/*
 * Gorgonzola (.gzla) offline wave32-pre-swizzled weight format.
 *
 * Open-source, zero-lock-in counterpart to proprietary GPU-repacked formats.
 * Weights are quantized in 32-element groups (Q4_G) and swizzled across 32
 * wave lanes so that a wave32 performing GEMV issues 100% coalesced 128-byte
 * cache-line reads with zero LDS bank conflicts.
 *
 * Layout of one wave32 superblock (1024 weights = 32 lanes x 32 weights/lane):
 *   - scales[32]  : 32 x float32 (128 bytes — 1 float per lane, 128B coalesced)
 *   - quants[512] : 32 x 16 uint8 bytes (512 bytes — 1 uint4 per lane,
 *                   issued as a single coalesced 512B global_load_b128 per wave;
 *                   each byte holds 2 signed 4-bit weights [-8..+7]).
 *   Total: 640 bytes per 1024 weights = 5.0 bpw (4.0 bits weight + 1.0 bit scale).
 */

#define GZLA_MAGIC      0x314C5A47u  /* "GZL1" */
#define GZLA_VERSION    1u
#define GZLA_GROUP_SIZE 32u
#define GZLA_WAVE_SIZE  32u
#define GZLA_SUPERBLOCK_WEIGHTS (GZLA_GROUP_SIZE * GZLA_WAVE_SIZE) /* 1024 */
#define GZLA_SUPERBLOCK_BYTES   (32u * 4u + 16u * 32u)             /* 640 */

typedef enum {
    GZLA_DTYPE_F32    = 0,
    GZLA_DTYPE_BF16   = 1,
    GZLA_DTYPE_Q4_G32 = 2,  /* Wave32 pre-swizzled 4-bit symmetric */
} gzla_dtype_t;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t target_arch;   /* 395 or 495 */
    uint32_t dtype;
    uint32_t d_model;
    uint32_t d_ff;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t vocab_size;
    uint32_t n_tensors;
    uint64_t data_offset;   /* 4096-byte aligned start of tensor payload */
} gzla_header_t;

typedef struct {
    char     name[64];
    uint32_t dtype;
    uint32_t ndims;
    uint32_t shape[4];
    uint64_t offset;        /* Relative to data_offset, 64-byte aligned */
    uint64_t nbytes;
} gzla_tensor_desc_t;

/* Pack a single row of length K (must be multiple of 1024) into wave32-swizzled Q4_G32 */
void gzla_pack_q4_row(const float *src, uint8_t *dst, uint32_t K);

/* Unpack a wave32-swizzled Q4_G32 row back to FP32 (for oracle verification & tests) */
void gzla_unpack_q4_row(const uint8_t *src, float *dst, uint32_t K);

/* Pack full matrix [M x K] (K multiple of 1024) */
size_t gzla_q4_matrix_bytes(uint32_t M, uint32_t K);
void gzla_pack_q4_matrix(const float *src, uint8_t *dst, uint32_t M, uint32_t K);

/* CPU reference GEMV y[M] = W_q4[M, K] * x[K] */
void gzla_cpu_gemv_q4(const uint8_t *w_q4, const float *x, float *y, uint32_t M, uint32_t K);

/* Write / mmap-read .gzla file */
int gzla_write_single_tensor_file(const char *path, const gzla_header_t *hdr,
                                  const char *tensor_name, uint32_t M, uint32_t K,
                                  const void *data, size_t nbytes);
int gzla_read_header(const char *path, gzla_header_t *hdr_out);

#endif /* GORGONZOLA_GZLA_H */
