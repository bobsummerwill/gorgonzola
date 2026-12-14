#ifndef GORGONZOLA_GGUF_H
#define GORGONZOLA_GGUF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define GZLA_GGUF_MAX_SHARDS 16

/* GGML tensor types used in GGUF v3 */
typedef enum {
    GGML_TYPE_F32    = 0,
    GGML_TYPE_F16    = 1,
    GGML_TYPE_Q4_0   = 2,
    GGML_TYPE_Q4_1   = 3,
    GGML_TYPE_Q5_0   = 6,
    GGML_TYPE_Q5_1   = 7,
    GGML_TYPE_Q8_0   = 8,
    GGML_TYPE_Q4_K   = 12,
    GGML_TYPE_Q5_K   = 13,
    GGML_TYPE_Q6_K   = 14,
    GGML_TYPE_IQ4_NL = 20,
    GGML_TYPE_BF16   = 30,
} ggml_type_t;

typedef struct {
    char        name[128];
    uint32_t    ndims;
    uint64_t    ne[4];        /* ne[0] = inner (K), ne[1] = rows (M), ne[2] = experts */
    uint32_t    type;
    uint64_t    offset;       /* relative to data_start */
    const void *data;         /* direct pointer into mmap'd file */
    size_t      nbytes;
} gzla_gguf_tensor_t;

typedef struct {
    char     arch[64];
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t n_rot;
    uint32_t n_expert;
    uint32_t n_expert_used;
    uint32_t n_ff_exp;
    uint32_t n_ff_shexp;
    uint32_t full_attn_interval;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    uint32_t ssm_conv_kernel;
    uint32_t ssm_state_size;
    uint32_t ssm_group_count;
    uint32_t ssm_dt_rank;
    uint32_t ssm_inner_size;
    float    rms_norm_eps;
    float    rope_freq_base;

    /* PLE n-gram embedding params */
    int32_t  ple_layer;              /* -1 if none */
    uint32_t ple_ngram_size;
    uint32_t ple_heads_per_ngram;
    uint32_t ple_n_heads;
    uint32_t ple_conv_kernel;
    uint32_t ple_head_dim;
    int32_t  ple_eos_token_id;
    uint64_t ple_multipliers[8];
    uint64_t ple_head_offsets[32];
    uint64_t ple_head_vocab_sizes[32];

    /* Tokenizer */
    uint32_t vocab_size;
    int32_t  bos_token_id;
    int32_t  eos_token_id;
} gzla_qwen4_hparams_t;

typedef struct {
    int                   fd;
    void                 *map_base;
    size_t                map_size;
    uint64_t              data_start;
    uint32_t              alignment;
    uint32_t              n_shards;
    int                   shard_fds[GZLA_GGUF_MAX_SHARDS];
    void                 *shard_bases[GZLA_GGUF_MAX_SHARDS];
    size_t                shard_sizes[GZLA_GGUF_MAX_SHARDS];
    uint32_t              split_no;
    uint32_t              split_count;
    uint64_t              split_tensors_count;
    uint32_t              n_tensors;
    gzla_gguf_tensor_t   *tensors;
    gzla_qwen4_hparams_t  hp;
    struct gzla_metadata *metadata;
    size_t                metadata_cap;

    /* Vocab strings (pointing into mmap or heap) */
    uint32_t              n_vocab;
    char                **vocab_tokens;
    uint32_t             *vocab_lens;
    int32_t              *tok_ht_ids;
    uint32_t              tok_ht_mask;
    uint32_t              max_tok_len;
} gzla_gguf_t;

int  gzla_gguf_open(const char *path, gzla_gguf_t *g);
/* Draft-only parser permits absent vocabulary. Pairing must validate its IDs. */
int  gzla_gguf_open_draft(const char *path, gzla_gguf_t *g);
bool gzla_gguf_has_key(const gzla_gguf_t *g, const char *key);
bool gzla_gguf_valid_ids(const gzla_gguf_t *g, uint32_t vocab_size);
void gzla_gguf_close(gzla_gguf_t *g);
const gzla_gguf_tensor_t *gzla_gguf_find(const gzla_gguf_t *g, const char *name);

/* Scalar fp16/bf16 conversion */
float gzla_fp16_to_f32(uint16_t h);
float gzla_bf16_to_f32(uint16_t b);

/* Dequantize a single Q4_0 row of K elements to F32 */
void  gzla_dequant_q4_0_row(const void *src, float *dst, uint32_t K);
/* Dequantize a single Q4_1 row of K elements to F32 */
void  gzla_dequant_q4_1_row(const void *src, float *dst, uint32_t K);
/* Dequantize a single Q8_0 / Q5_1 / Q4_K / Q5_K / Q6_K / IQ4_NL row of K elements to F32 */
void   gzla_dequant_q8_0_row(const void *src, float *dst, uint32_t K);
void   gzla_dequant_q5_1_row(const void *src, float *dst, uint32_t K);
void   gzla_dequant_q4_k_row(const void *src, float *dst, uint32_t K);
void   gzla_dequant_q5_k_row(const void *src, float *dst, uint32_t K);
void   gzla_dequant_q6_k_row(const void *src, float *dst, uint32_t K);
void   gzla_dequant_iq4_nl_row(const void *src, float *dst, uint32_t K);
/* Generic row byte size & row dequantizer for any supported GGML type */
size_t gzla_gguf_row_bytes(uint32_t type, uint32_t K);
int    gzla_dequant_row(uint32_t type, const void *src, float *dst, uint32_t K);
/* Dequantize F16/BF16 array to F32 */
void   gzla_dequant_f16(const uint16_t *src, float *dst, size_t n);
void   gzla_dequant_bf16(const uint16_t *src, float *dst, size_t n);

/*
 * Lossless wave32-swizzled repackers (Q4_0 -> Q4_G32, Q4_1 -> Q4A_G32).
 * Layout per group-block of L lanes (L=32 if K%1024==0, L=16 if K==512, L=8 if K==256):
 *   Q4_G32  : float scales[L] + uint8 quants[L * 16]   (20 * L bytes per 32*L weights)
 *   Q4A_G32 : float scales[L] + float mins[L] + uint8 quants[L * 16] (24 * L bytes per 32*L weights)
 * Note: Q4_G32 nibbles are signed 4-bit [-8..+7]; Q4A_G32 nibbles are unsigned 4-bit [0..15].
 */
size_t gzla_repack_q4_0_bytes(uint64_t n_rows, uint32_t K);
void   gzla_repack_q4_0_to_g32(const void *src, uint8_t *dst, uint64_t n_rows, uint32_t K);

size_t gzla_repack_q4_1_bytes(uint64_t n_rows, uint32_t K);
void   gzla_repack_q4_1_to_g32a(const void *src, uint8_t *dst, uint64_t n_rows, uint32_t K);

/* Reserve vocab_lens[tok]+1 bytes. Returns decoded byte count (may include
 * NUL) or SIZE_MAX on invalid input or insufficient space. */
size_t gzla_gguf_decode_token(const gzla_gguf_t *g, int32_t tok, char *out, size_t cap);

/* Greedy longest-match / byte-fallback encoder for testing prompts */
/* Returns the count, zero for empty/unencodable input, or -ENOSPC if truncated. */
int    gzla_gguf_encode_simple(const gzla_gguf_t *g, const char *text, int32_t *out, int max_toks);
/* Exact token string lookup (for special tokens like <|im_end|>) */
int32_t gzla_gguf_find_token(const gzla_gguf_t *g, const char *piece);

#endif /* GORGONZOLA_GGUF_H */
